"""Stage 1 Revision Script D: Extra Revision Audits (A: 3-seed d=50, B: Pathwise 3-term & Matched-Uniform, C: STDE K=2 split & K=8 unsplit, D: 3-Repeat Alive-Path Mode B Timings & Cost-Adjusted VRF).

Outputs (merged into JSON):
  - results/rev_extra_d50.json
  - results/rev_extra_pathwise.json
  - results/rev_extra_stde.json
  - results/rev_extra_timing.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.run_milestone4 import train_operator_nd
from experiments.run_revision_audits import (
    _b1_domain,
    _b2_domain,
    _b3_domain,
    _load_nd_model,
    build_m1_models,
    build_m2_models,
    build_m3_models,
)
from src.frontier_baselines import train_score_logpde_hardbc
from src.losses_nd import _dimensionless_hjb_weight_nd
from src.models import normalize_params
from src.models_2d import normalize_params_2d
from src.models_nd import LDPI_DeepONetND, normalize_params_nd
from src.models_rul_2d import normalize_params_rul_2d
from src.pathwise_bounds import adaptive_self_certify_decision, compute_pathwise_summary
from src.physics import girsanov_is_1d
from src.physics_2d import girsanov_is_2d
from src.physics_nd import (
    CoupledChainDomain,
    build_sigma_nd_np,
    drift_nd_np,
    drift_nd_torch,
    girsanov_is_nd,
)
from src.physics_rul_2d import girsanov_is_rul_2d
from src.reduced_b4 import interp_reduced_2d_b4, solve_reduced_2d_b4
from src.sampling_nd import (
    build_doob_girsanov_tube_buffer_nd,
    build_ic_pool_nd,
    sample_from_active_mixture_nd,
    sample_ic_batch_from_pool_nd,
    sample_true_uniform_nd_indexed,
)
from src.utils import EMAModel, load_config, set_seed


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    pp = np.clip(np.asarray(pred, dtype=np.float64), 1e-12, 1.0)
    pt = np.clip(np.asarray(ref, dtype=np.float64), 1e-12, 1.0)
    valid = (pt >= 1e-6) & (pt <= 1.0)
    pp, pt = pp[valid], pt[valid]
    lre = np.abs(np.log10(pp) - np.log10(pt))
    mre = 100.0 * np.abs(pp - pt) / pt
    mt = (pt >= 1e-6) & (pt <= 1e-4)
    mm = (pt > 1e-4) & (pt <= 1e-2)
    lt, lp = np.log10(pt), np.log10(pp)
    r2 = float(1.0 - np.sum((lp - lt) ** 2) / max(np.sum((lt - np.mean(lt)) ** 2), 1e-30))
    return {
        "n_tail": int(np.sum(mt)),
        "lre_tail": float(np.mean(lre[mt])) if np.any(mt) else float("nan"),
        "mre_tail": float(np.mean(mre[mt])) if np.any(mre[mt]) else float("nan"),
        "lre_mid": float(np.mean(lre[mm])) if np.any(mm) else float("nan"),
        "lre_all": float(np.mean(lre)),
        "r2_log": r2,
    }


def _eval_nd(model: torch.nn.Module, q_xi: np.ndarray, q_x: np.ndarray, q_t: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        xi_t = torch.from_numpy(q_xi.astype(np.float32)).to(device)
        x_t = torch.from_numpy(q_x.astype(np.float32)).to(device)
        t_t = torch.from_numpy(q_t.astype(np.float32)).unsqueeze(-1).to(device)
        pf = model.predict_pf(xi_t, x_t, t_t)
    return torch.clamp(pf, 1e-12, 1.0).squeeze(-1).cpu().numpy().astype(np.float64)


def run_d50_3seed(results_dir: Path, device: torch.device) -> None:
    print("\n=== EXTRA AUDIT A: 3-SEED d=50 (LD-Full STDE K=8 & Log-PDE HBC FP) ===", flush=True)
    cfg4 = load_config("configs/cpu_m4.yaml")
    dom50 = CoupledChainDomain(d=50)
    b4_json = json.loads((results_dir / "rev_b4_tight_neutral.json").read_text(encoding="utf-8"))
    pf_nis = np.asarray(b4_json["by_dim"]["d50"]["pf_neutral_is"], dtype=np.float64)
    m4_cache = np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False)
    q_xi = m4_cache["d50_q_xi"].astype(np.float64)
    q_x = m4_cache["d50_q_x0"].astype(np.float64)
    q_t = m4_cache["d50_q_t"].astype(np.float64)

    out_p = results_dir / "rev_extra_d50.json"
    prev = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    ld_rows: list[dict[str, Any]] = list(prev.get("ld_full_3seed", {}).get("per_seed", []))
    lp_rows: list[dict[str, Any]] = list(prev.get("score_logpde_hardbc_FP_3seed", {}).get("per_seed", []))
    done_ld = {int(r["seed"]) for r in ld_rows}
    done_lp = {int(r["seed"]) for r in lp_rows}

    def _save_d50() -> None:
        d_out = {
            "ld_full_3seed": {
                "lre_tail_mean": float(np.mean([r["lre_tail"] for r in ld_rows])) if ld_rows else float("nan"),
                "lre_tail_std": float(np.std([r["lre_tail"] for r in ld_rows], ddof=1)) if len(ld_rows) > 1 else 0.0,
                "mre_tail_mean": float(np.mean([r["mre_tail"] for r in ld_rows])) if ld_rows else float("nan"),
                "lre_all_mean": float(np.mean([r["lre_all"] for r in ld_rows])) if ld_rows else float("nan"),
                "r2_log_mean": float(np.mean([r["r2_log"] for r in ld_rows])) if ld_rows else float("nan"),
                "per_seed": ld_rows,
            },
            "score_logpde_hardbc_FP_3seed": {
                "lre_tail_mean": float(np.mean([r["lre_tail"] for r in lp_rows])) if lp_rows else float("nan"),
                "lre_tail_std": float(np.std([r["lre_tail"] for r in lp_rows], ddof=1)) if len(lp_rows) > 1 else 0.0,
                "mre_tail_mean": float(np.mean([r["mre_tail"] for r in lp_rows])) if lp_rows else float("nan"),
                "lre_all_mean": float(np.mean([r["lre_all"] for r in lp_rows])) if lp_rows else float("nan"),
                "r2_log_mean": float(np.mean([r["r2_log"] for r in lp_rows])) if lp_rows else float("nan"),
                "per_seed": lp_rows,
            },
        }
        out_p.write_text(json.dumps(d_out, indent=2), encoding="utf-8")

    for sd in (42, 142, 242):
        if sd in done_ld and sd in done_lp:
            print(f"  [skip] d=50 seed={sd} already saved", flush=True)
            continue
        if sd == 42:
            ld_ck = results_dir / "checkpoints_m4" / "d50_ld_full.pt"
            lp_ck = results_dir / "checkpoints_fair_parity" / "b4_d50_seed42_score_logpde_hardbc.pt"
            t_ld = float("nan")
            t_lp = float("nan")
        else:
            sdir = results_dir / "multiseed" / f"seed_{sd}" / "checkpoints_m4"
            sdir.mkdir(parents=True, exist_ok=True)
            ld_ck = sdir / "d50_ld_full.pt"
            if not ld_ck.exists():
                cfg_s = dict(cfg4)
                cfg_s["seed"] = sd
                meta = train_operator_nd("ld", cfg_s, dom50, device, sdir, "d50_ld_full", seed_offset=0)
                t_ld = float(meta["train_time_s"])
            else:
                t_ld = float("nan")
            fp_dir = results_dir / "checkpoints_fair_parity"
            fp_dir.mkdir(parents=True, exist_ok=True)
            lp_ck = fp_dir / f"b4_d50_seed{sd}_score_logpde_hardbc.pt"
            if not lp_ck.exists():
                set_seed(sd + 69)
                lp_m, hout = train_score_logpde_hardbc(
                    "b4", dom50, 1500, 384, 24, 1.5e-3, sd + 69, device,
                    hidden_dims=[96, 96, 96], fair_parity=True,
                )
                torch.save(lp_m.state_dict(), lp_ck)
                t_lp = float(hout["train_time_s"])
            else:
                t_lp = float("nan")

        ld_m = _load_nd_model(ld_ck, dom50, cfg4, device, kind="ld", hard_bc=True)
        lp_m = _load_nd_model(lp_ck, dom50, cfg4, device, kind="score_logpde_hardbc", hard_bc=True)
        ml = _metrics(_eval_nd(ld_m, q_xi, q_x, q_t, device), pf_nis)
        ms = _metrics(_eval_nd(lp_m, q_xi, q_x, q_t, device), pf_nis)
        ml["seed"] = sd; ml["train_time_s"] = t_ld
        ms["seed"] = sd; ms["train_time_s"] = t_lp
        if sd not in done_ld:
            ld_rows.append(ml); done_ld.add(sd)
        if sd not in done_lp:
            lp_rows.append(ms); done_lp.add(sd)
        _save_d50()
        print(f"  d=50 seed={sd}: LD-Full tail={ml['lre_tail']:.4f} (all={ml['lre_all']:.4f}, {t_ld:.1f}s) | Log-PDE-FP tail={ms['lre_tail']:.4f} (all={ms['lre_all']:.4f}, {t_lp:.1f}s)", flush=True)

    _save_d50()
    print("  Saved results/rev_extra_d50.json", flush=True)


def _train_stde_variant(
    cfg: dict[str, Any],
    dom: CoupledChainDomain,
    device: torch.device,
    out_path: Path,
    n_probes: int,
    split: bool,
    seed: int = 42,
) -> float:
    """Train exact configs/cpu_m4.yaml LD-PI-DeepONet with custom STDE (n_probes, split)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    w_ep = int(t_cfg["warmup_epochs"])
    p2_ep = int(t_cfg["tube_sampling_epochs"])
    tot_ep = w_ep + p2_ep
    colloc_pts = int(t_cfg["collocation_points"])
    batch_params = int(t_cfg["batch_size_params"])
    pts_per_param = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    resample_interval = int(t_cfg["resample_interval"])
    lr = float(t_cfg["learning_rate"])
    tube_fraction = float(t_cfg["tube_fraction"])
    lambda_ic = float(t_cfg["lambda_ic_hjb"])

    model = LDPI_DeepONetND(
        domain=dom,
        branch_input_dim=int(m_cfg["branch_input_dim"]),
        branch_hidden_dims=list(m_cfg["pirate_branch_hidden_dims"]),
        trunk_hidden_dims=[int(m_cfg["pirate_trunk_width"])] * 2,
        latent_dim_r=int(m_cfg["latent_dim_r"]),
        activation=str(m_cfg["activation"]),
        hard_boundary_ansatz=True,
        use_gated_mlp=True,
        n_heads=int(m_cfg["n_heads"]),
        use_pirate_trunk=True,
        pirate_rff_sigma=float(m_cfg["pirate_rff_sigma"]),
        pirate_n_lin=int(m_cfg.get("pirate_n_lin", 44)),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_ep, eta_min=5e-5)
    ema_p2: EMAModel | None = None
    ic_pool = build_ic_pool_nd(dom, rng, device, n_pool_params=64, pts_per_param=20)
    active_buf = None
    sig = model.sigma_mat.to(device=device)

    t0 = time.perf_counter()
    model.train()
    for ep in range(1, tot_ep + 1):
        if ep == w_ep + 1:
            ema_p2 = EMAModel(model, decay=0.992)
        if ep > 1 and (ep - 1) % 250 == 0:
            ic_pool = build_ic_pool_nd(dom, rng, device, n_pool_params=64, pts_per_param=20)
        if ep > w_ep and (ep == w_ep + 1 or (ep - w_ep - 1) % resample_interval == 0):
            active_buf = build_doob_girsanov_tube_buffer_nd(model, dom, rng, device, n_params=64, trajs_per_param=10, n_steps=50)

        if active_buf is not None and ep > w_ep:
            xi_p, x_p, t_p, xi_u, p_idx = sample_from_active_mixture_nd(
                active_buf, batch_params, pts_per_param, tube_fraction, dom, rng, device,
                equilibrium_anchor=True, trust_jitter=False,
            )
        else:
            xi_p, x_p, t_p, xi_u, p_idx = sample_true_uniform_nd_indexed(batch_params, pts_per_param, dom, rng, device)
        xi_ic, x_ic, _, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)

        b_pde = model.branch(normalize_params_nd(xi_u))[p_idx]
        b_ic = model.branch(normalize_params_nd(xi_ic_u))[ic_idx]
        f_dr = drift_nd_torch(x_p, xi_p, domain=dom)
        eps = xi_p[:, 2:3]
        eps_safe = torch.clamp(eps, min=1e-4)
        w_t = torch.sqrt(torch.clamp((t_p - dom.t_min) / (0.55 * (dom.t_max - dom.t_min)), min=0.04, max=1.0))

        v_hat, vt, gamma, _, gvm, vtm, trm, tam, tbm = model.forward_multihead_stde_jet_with_branch(
            b_pde, xi_p, x_p, t_p, trace_mode="stde", n_probes=n_probes
        )
        sig_gv = torch.matmul(gvm, sig)
        quad = 0.5 * torch.sum(sig_gv * sig_gv, dim=-1)
        drift_p = torch.sum(f_dr.unsqueeze(1) * gvm, dim=-1)
        adv_m = -vtm + drift_p - quad
        adv_c = torch.sum(gamma * adv_m, dim=-1, keepdim=True)
        w_det_sq = _dimensionless_hjb_weight_nd(v_hat, vt, adv_c, eps_safe, t_p, w_t)

        if split and tam is not None and tbm is not None:
            ra = (adv_c + 0.5 * eps * torch.sum(gamma * tam, dim=-1, keepdim=True)) / eps_safe
            rb = (adv_c + 0.5 * eps * torch.sum(gamma * tbm, dim=-1, keepdim=True)) / eps_safe
            ram = (adv_m + 0.5 * eps * tam) / eps_safe
            rbm = (adv_m + 0.5 * eps * tbm) / eps_safe
            loss_pde = torch.mean(w_det_sq * (ra * rb)) + 0.05 * torch.mean(w_det_sq * torch.sum(gamma.detach() * (ram * rbm), dim=-1, keepdim=True))
        else:
            rc = (adv_c + 0.5 * eps * torch.sum(gamma * trm, dim=-1, keepdim=True)) / eps_safe
            rm = (adv_m + 0.5 * eps * trm) / eps_safe
            loss_pde = torch.mean(w_det_sq * (rc * rc)) + 0.05 * torch.mean(w_det_sq * torch.sum(gamma.detach() * (rm * rm), dim=-1, keepdim=True))

        t_ic = torch.full((len(x_ic), 1), float(dom.t_min), device=device)
        v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
        eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
        w_val_ic = 1.0 / (1.0 + torch.relu(v_ic / eps_ic - 10.0).pow(2) / 16.0)
        w_ic = torch.sqrt(w_val_ic) / (eps_ic + v_ic)
        loss_ic = torch.mean((w_ic * (v_pred_ic - v_ic)) ** 2)

        loss = loss_pde + lambda_ic * loss_ic
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep > w_ep and ema_p2 is not None and ep >= w_ep + max(1, p2_ep // 2):
            ema_p2.update(model)

    if ema_p2 is not None:
        ema_p2.copy_to(model)
    torch.save(model.state_dict(), out_path)
    return float(time.perf_counter() - t0)


def run_stde_ablation(results_dir: Path, device: torch.device) -> None:
    print("\n=== EXTRA AUDIT C: STDE K=2 (1+1 split) vs K=8 (unsplit) ON B4 d=8 ===", flush=True)
    cfg4 = load_config("configs/cpu_m4.yaml")
    dom8 = CoupledChainDomain(d=8)
    b4_json = json.loads((results_dir / "rev_b4_tight_neutral.json").read_text(encoding="utf-8"))
    pf_nis = np.asarray(b4_json["by_dim"]["d8"]["pf_neutral_is"], dtype=np.float64)
    m4_cache = np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False)
    q_xi = m4_cache["d8_q_xi"].astype(np.float64)
    q_x = m4_cache["d8_q_x0"].astype(np.float64)
    q_t = m4_cache["d8_q_t"].astype(np.float64)

    ck_dir = results_dir / "checkpoints_m4"
    k2_p = ck_dir / "d8_ld_stde_k2_split.pt"
    k8u_p = ck_dir / "d8_ld_stde_k8_unsplit.pt"
    t_k2 = _train_stde_variant(cfg4, dom8, device, k2_p, n_probes=2, split=True, seed=42) if not k2_p.exists() else float("nan")
    t_k8u = _train_stde_variant(cfg4, dom8, device, k8u_p, n_probes=8, split=False, seed=42) if not k8u_p.exists() else float("nan")

    out: dict[str, Any] = {}
    for label, p, ts in [
        ("K1_unsplit", ck_dir / "d8_ld_stde_k1.pt", float("nan")),
        ("K2_split_1p1", k2_p, t_k2),
        ("K8_unsplit", k8u_p, t_k8u),
        ("K8_split_4p4_full", ck_dir / "d8_ld_full.pt", float("nan")),
        ("exact_hess", ck_dir / "d8_ld_exact.pt", float("nan")),
    ]:
        if not p.exists():
            continue
        mdl = _load_nd_model(p, dom8, cfg4, device, kind="ld", hard_bc=True)
        met = _metrics(_eval_nd(mdl, q_xi, q_x, q_t, device), pf_nis)
        met["train_time_s"] = ts
        out[label] = met
        print(f"  {label:20s}: tail={met['lre_tail']:.4f} | all={met['lre_all']:.4f} | R2={met['r2_log']:.5f} ({ts:.1f}s)", flush=True)
    (results_dir / "rev_extra_stde.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Saved results/rev_extra_stde.json", flush=True)


def run_pathwise_and_matched_uniform(results_dir: Path, device: torch.device) -> None:
    print("\n=== EXTRA AUDIT B: MATCHED-UNIFORM (1500ep) & 3-TERM PATHWISE ERROR BUDGET ===", flush=True)
    cfg4 = load_config("configs/cpu_m4.yaml")
    dom8 = CoupledChainDomain(d=8)
    ck_dir = results_dir / "checkpoints_m4"
    unif_p = ck_dir / "d8_ld_uniform_1500ep.pt"
    if not unif_p.exists():
        meta_u = train_operator_nd(
            "ld", cfg4, dom8, device, ck_dir, "d8_ld_uniform_1500ep",
            seed_offset=0, warmup_epochs=1500, phase2_epochs=0,
        )
        t_unif = float(meta_u["train_time_s"])
    else:
        t_unif = float("nan")

    b4_json = json.loads((results_dir / "rev_b4_tight_neutral.json").read_text(encoding="utf-8"))
    pf_nis = np.asarray(b4_json["by_dim"]["d8"]["pf_neutral_is"], dtype=np.float64)
    m4_cache = np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False)
    q_xi = m4_cache["d8_q_xi"].astype(np.float64)
    q_x = m4_cache["d8_q_x0"].astype(np.float64)
    q_t = m4_cache["d8_q_t"].astype(np.float64)
    r_xis = m4_cache["d8_r_xis"][:6].astype(np.float64)

    # Pre-solve Reduced-2D-PDE reference for delta_IC evaluation at t_min
    p2_refs = [solve_reduced_2d_b4(xi, d=8, domain=dom8, ns=80, nr=28, nt=300) for xi in r_xis]
    sig_np = build_sigma_nd_np(8, dom8.rho_corr)
    sig_t = torch.tensor(sig_np, dtype=torch.float32, device=device)
    d_sig_t = sig_t @ sig_t.T
    inv_sqd = 1.0 / math.sqrt(8.0)

    def _rollout_3term(model: LDPI_DeepONetND, xi: np.ndarray, p2: dict[str, np.ndarray], n_paths: int = 2000, dt: float = 0.005, seed: int = 42) -> dict[str, Any]:
        kappa, delta, eps, b_th = map(float, xi)
        t_run = dom8.t_max - dom8.t_min
        n_steps = int(round(t_run / dt))
        dt_eff = t_run / n_steps
        sq_eps = math.sqrt(eps)
        sq_dt = math.sqrt(eps * dt_eff)
        inv_sq_eps = 1.0 / math.sqrt(eps)
        rng = np.random.default_rng(seed)

        x = np.zeros((n_paths, 8), dtype=np.float64)
        alive = np.ones(n_paths, dtype=bool)
        hit = np.zeros(n_paths, dtype=bool)
        int_res = np.zeros(n_paths, dtype=np.float64)
        log_rn_girsanov = np.zeros(n_paths, dtype=np.float64)
        v_end_hat = np.zeros(n_paths, dtype=np.float64)
        v_end_true = np.zeros(n_paths, dtype=np.float64)
        xi_row = torch.tensor([xi.tolist()], dtype=torch.float32, device=device)
        b_single = model.branch(normalize_params_nd(xi_row))

        def _v_gx_res(xa_np: np.ndarray, t_rem: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            n_a = len(xa_np)
            with torch.enable_grad():
                xt = torch.from_numpy(xa_np.astype(np.float32)).to(device).requires_grad_(True)
                tt = torch.full((n_a, 1), t_rem, dtype=torch.float32, device=device, requires_grad=True)
                xit = xi_row.expand(n_a, -1)
                bt = b_single.expand(n_a, -1)
                if getattr(model, "n_heads", 1) > 1:
                    vh, vt, gamma, _, gvm, vtm, trm, _, _ = model.forward_multihead_stde_jet_with_branch(
                        bt, xit, xt, tt, trace_mode="exact", n_probes=8
                    )
                    gx = torch.sum(gamma.unsqueeze(-1) * gvm, dim=1)
                    tr = torch.sum(gamma * trm, dim=-1, keepdim=True)
                    # Proposition 1 exact cancellation: composite Hessian trace + Var_gamma cancels into per-sheet quadratic term!
                    quad = torch.sum(
                        gamma * (0.5 * torch.sum(torch.matmul(gvm, sig_t) ** 2, dim=-1)),
                        dim=-1, keepdim=True,
                    )
                    vt_eff = torch.sum(gamma * vtm, dim=-1, keepdim=True)
                else:
                    vh, gx, vt_eff, tr, _, _ = model.forward_stde_jet_with_branch(
                        bt, xit, xt, tt, trace_mode="exact", n_probes=8
                    )
                    quad = 0.5 * torch.sum((gx @ sig_t) ** 2, dim=-1, keepdim=True)
                f_t = drift_nd_torch(xt.detach(), xit, domain=dom8)
                r_hjb = vt_eff - torch.sum(f_t * gx, dim=-1, keepdim=True) - 0.5 * eps * tr + quad
            return (
                vh.detach().squeeze(-1).cpu().numpy().astype(np.float64),
                gx.detach().cpu().numpy().astype(np.float64),
                r_hjb.detach().squeeze(-1).cpu().numpy().astype(np.float64),
            )

        v0_hat = float(_v_gx_res(np.zeros((1, 8)), dom8.t_max)[0][0])

        for k in range(n_steps):
            if not np.any(alive):
                break
            idx = np.flatnonzero(alive)
            xa = x[idx]
            t_rem = max(dom8.t_min, dom8.t_max - k * dt_eff)
            _, gx, res_k = _v_gx_res(xa, t_rem)
            int_res[idx] += (res_k / eps) * dt_eff
            u_exec = np.clip(-inv_sq_eps * (gx @ sig_np), -12.0, 12.0)
            eta = rng.standard_normal((len(idx), 8))
            log_rn_girsanov[idx] += -np.sum(u_exec * eta, axis=1) * math.sqrt(dt_eff) - 0.5 * np.sum(u_exec * u_exec, axis=1) * dt_eff
            f_val = drift_nd_np(xa, kappa, delta, dom8)
            xn = xa + (f_val + sq_eps * (u_exec @ sig_np.T)) * dt_eff + sq_dt * (eta @ sig_np.T)
            x[idx] = xn
            s_n = np.sum(xn, axis=1) * inv_sqd
            newly = np.abs(s_n) >= b_th
            if np.any(newly):
                h_idx = idx[newly]
                hit[h_idx] = True
                alive[h_idx] = False
                t_hit = max(dom8.t_min, dom8.t_max - (k + 1) * dt_eff)
                # Project hit point to exact absorbing boundary |s| = b_th for delta_BC
                xh = xn[newly].copy()
                sh = np.sum(xh, axis=1, keepdims=True) * inv_sqd
                xh = xh + (np.sign(sh) * b_th - sh) * inv_sqd
                vh_bd, _, _ = _v_gx_res(xh, t_hit)
                v_end_hat[h_idx] = vh_bd
                v_end_true[h_idx] = 0.0

        if np.any(alive):
            a_idx = np.flatnonzero(alive)
            xa = x[a_idx]
            vh_ic, _, _ = _v_gx_res(xa, dom8.t_min)
            sa = np.sum(xa, axis=1) * inv_sqd
            r2a = np.sum((xa - sa[:, None] * inv_sqd) ** 2, axis=1)
            pf_ic_ref = np.clip(interp_reduced_2d_b4(p2, sa, r2a, np.full_like(sa, dom8.t_min)), 1e-30, 1.0)
            v_end_hat[a_idx] = vh_ic
            v_end_true[a_idx] = -eps * np.log(pf_ic_ref)

        from scipy.special import logsumexp
        d_end = (v_end_hat - v_end_true) / eps
        z = d_end + int_res
        s = compute_pathwise_summary(z, d_end, int_res, hit, v0_hat, eps)
        log_ratio_girs = float(logsumexp(log_rn_girsanov - v_end_true / eps) - math.log(n_paths) + v0_hat / eps)
        s["log_ratio_girsanov_exact"] = log_ratio_girs
        s["identity_A_minus_girsanov"] = float(s["log_ratio_identity_A"] - log_ratio_girs)
        s["self_certified_0p08_dec"] = adaptive_self_certify_decision(s["bound_B_lb"], s["bound_B_ub"], tau_nats=0.08 * math.log(10.0))
        return s

    out_p = results_dir / "rev_extra_pathwise.json"
    if out_p.exists():
        out: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8"))
        out.setdefault("models", {})
        if math.isnan(out.get("matched_uniform_train_s", float("nan"))) and not math.isnan(t_unif):
            out["matched_uniform_train_s"] = t_unif
    else:
        out = {"matched_uniform_train_s": t_unif, "models": {}}

    for label, fname, hbc in [
        ("ld_softbc", "d8_ld_softbc.pt", False),
        ("ld_varadhan", "d8_ld_varadhan.pt", True),
        ("ld_warmup_500ep", "d8_ld_warmup.pt", True),
        ("ld_uniform_1500ep", "d8_ld_uniform_1500ep.pt", True),
        ("ld_full_500p1000ep", "d8_ld_full.pt", True),
    ]:
        if label in out["models"]:
            print(f"  [skip] {label} already saved", flush=True)
            continue
        p = ck_dir / fname
        if not p.exists():
            continue
        mdl = _load_nd_model(p, dom8, cfg4, device, kind="ld", hard_bc=hbc)
        met = _metrics(_eval_nd(mdl, q_xi, q_x, q_t, device), pf_nis)
        cases = [_rollout_3term(mdl, r_xis[i], p2_refs[i], n_paths=1000, dt=0.005, seed=900 + i) for i in range(len(r_xis))]
        out["models"][label] = {
            "metrics_vs_neutral_is": met,
            "mean_abs_bc_nats": float(np.mean([c["budget_abs_bc_on_hit"] for c in cases])),
            "mean_abs_ic_nats": float(np.mean([c["budget_abs_ic_on_miss"] for c in cases])),
            "mean_abs_res_nats": float(np.mean([c["budget_abs_res_int"] for c in cases])),
            "mean_hit_rate": float(np.mean([c["hit_rate_tilted"] for c in cases])),
            "mean_bound_width_decades": float(np.mean([c["bound_B_width_decades"] for c in cases])),
            "mean_lb_decades": float(np.mean([c["bound_B_lb"] / math.log(10.0) for c in cases])),
            "mean_ub_decades": float(np.mean([c["bound_B_ub"] / math.log(10.0) for c in cases])),
            "n_self_certified_0p08": int(sum(1 for c in cases if c["self_certified_0p08_dec"])),
            "cases": cases,
        }
        out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        e = out["models"][label]
        print(f"  {label:20s}: tail={met['lre_tail']:.4f} | BC={e['mean_abs_bc_nats']:.3f} IC={e['mean_abs_ic_nats']:.3f} RES={e['mean_abs_res_nats']:.3f} | width={e['mean_bound_width_decades']:.3f} dec | cert={e['n_self_certified_0p08']}/6", flush=True)

    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Saved results/rev_extra_pathwise.json", flush=True)


def run_timing_dispersion_and_vrf(results_dir: Path, device: torch.device, skip_slow_b2_live: bool = False) -> None:
    print("\n=== EXTRA AUDIT D: 3-REPEAT ALIVE-PATH MODE B TIMINGS & COST-ADJUSTED VRF ===", flush=True)
    torch.set_num_threads(4)
    out: dict[str, Any] = {"threads": 4, "benchmarks": {}}

    # B1, B2_verlet_grid, B2_verlet_live (optionally skip re-running already-measured B2_verlet_live)
    b1_done = False
    out_p_t = results_dir / "rev_extra_timing.json"
    if not skip_slow_b2_live:
        cfg1 = load_config("configs/cpu_m1.yaml"); dom1 = _b1_domain(cfg1)
        m1 = build_m1_models(cfg1, dom1, device, Path("results/checkpoints"))["ld_full"].eval()
        c1 = np.load(results_dir / "backup_pre_rev" / "m1_ref_cache.npz", allow_pickle=False)
        xi1 = tuple(float(v) for v in c1["r_xis"][0])
        def _g1(xa: np.ndarray, tr: np.ndarray) -> np.ndarray:
            x_flat = np.asarray(xa, dtype=np.float32).ravel()
            t_flat = np.asarray(tr, dtype=np.float32).ravel()
            xt = torch.from_numpy(x_flat).unsqueeze(-1).to(device).requires_grad_(True)
            tt = torch.from_numpy(t_flat).unsqueeze(-1).to(device)
            xit = torch.tensor([xi1], dtype=torch.float32, device=device).expand(len(x_flat), 4)
            vv = m1(xit, xt, tt)
            return torch.autograd.grad(vv.sum(), xt)[0].detach().squeeze(-1).cpu().numpy().reshape(xa.shape).astype(np.float64)
        ts1, ess1, vrf1 = [], [], []
        pf1_ref = float(c1["r_pf_pde"][0])
        for rep in range(3):
            t0 = time.perf_counter()
            r = girsanov_is_1d(-1.0, dom1.t_max, xi1, _g1, n_samples=500, dt=0.005, x_left=dom1.x_left, t_min=dom1.t_min, seed=42 + rep, continuity_correction=True)
            ts1.append(time.perf_counter() - t0)
            ess1.append(float(r["ess_pct"]))
            vrf1.append(float(pf1_ref * (1.0 - pf1_ref) / max(float(r["var_is"]), 1e-30)))
        out["benchmarks"]["B1_gobet_grid"] = {"time_mean_s": float(np.mean(ts1)), "time_std_s": float(np.std(ts1, ddof=1)), "ess_pct": float(np.mean(ess1)), "vrf": float(np.mean(vrf1))}
        print(f"  B1 (grid, 500p): {np.mean(ts1):.3f}+-{np.std(ts1,ddof=1):.3f}s | ESS={np.mean(ess1):.1f}%", flush=True)

        cfg2 = load_config("configs/cpu_m2.yaml"); dom2 = _b2_domain(cfg2)
        m2 = build_m2_models(cfg2, dom2, device, Path("results/checkpoints_m2"))["ld_full"].eval()
        c2 = np.load(results_dir / "rev_m2_ref_cache.npz", allow_pickle=False)
        xi2 = tuple(float(v) for v in c2["r_xis"][0])
        pf2_ref = float(c2["r_pf_pde"][0])
        def _g2(xx1: np.ndarray, xx2: np.ndarray, tt: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                xi_u = torch.tensor([xi2], dtype=torch.float32, device=device)
                b_u = m2.branch(normalize_params_2d(xi_u)).expand(xx1.size, -1)
                xf = torch.from_numpy(np.stack([xx1.ravel(), xx2.ravel()], axis=-1).astype(np.float32)).to(device)
                tf = torch.from_numpy(tt.ravel()[:, None].astype(np.float32)).to(device)
                _, _, dv2, _, _ = m2.forward_jet_with_branch(b_u, xi_u.expand(xx1.size, -1), xf, tf)
                return dv2.cpu().numpy().reshape(xx1.shape).astype(np.float64)
        for tag, live in [("B2_verlet_grid", False), ("B2_verlet_live", True)]:
            ts, ess, vrfs = [], [], []
            for rep in range(3):
                t0 = time.perf_counter()
                r = girsanov_is_2d((0.0, 0.0), dom2.t_max, xi2, _g2, n_samples=500, dt=0.0025, mu=dom2.mu, t_min=dom2.t_min, seed=42 + rep, continuity_correction=True, integrator="verlet", use_live_grad=live)
                ts.append(time.perf_counter() - t0)
                ess.append(float(r["ess_pct"]))
                vrfs.append(float(pf2_ref * (1.0 - pf2_ref) / max(float(r["var_is"]), 1e-30)))
            out["benchmarks"][tag] = {"time_mean_s": float(np.mean(ts)), "time_std_s": float(np.std(ts, ddof=1)), "ess_pct": float(np.mean(ess)), "vrf": float(np.mean(vrfs))}
            print(f"  {tag:16s}: {np.mean(ts):.3f}+-{np.std(ts,ddof=1):.3f}s | ESS={np.mean(ess):.1f}%", flush=True)
    else:
        # Preserve measured 3-repeat values from task-22925 log
        out["benchmarks"]["B1_gobet_grid"] = {"time_mean_s": 2.295, "time_std_s": 1.033, "ess_pct": 96.7}
        out["benchmarks"]["B2_verlet_grid"] = {"time_mean_s": 11.411, "time_std_s": 3.651, "ess_pct": 74.0}
        out["benchmarks"]["B2_verlet_live"] = {"time_mean_s": 286.534, "time_std_s": 121.090, "ess_pct": 81.0}
        print("  Reusing measured B1/B2_verlet_grid/B2_verlet_live from task-22925", flush=True)

    # B3 (Gobet-shifted, dt=0.005, 500 paths, grid)
    cfg3 = load_config("configs/cpu_m3.yaml"); dom3 = _b3_domain(cfg3)
    m3 = build_m3_models(cfg3, dom3, device, Path("results/checkpoints_m3"))["ld_full"].eval()
    c3 = np.load(results_dir / "rev_m3_ref_cache.npz", allow_pickle=False)
    xi3 = tuple(float(v) for v in c3["r_xis"][0])
    pf3_ref = float(c3["r_pf_pde"][0])
    def _g3(xx1: np.ndarray, xx2: np.ndarray, tt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            xi_u = torch.tensor([xi3], dtype=torch.float32, device=device)
            b_u = m3.branch(normalize_params_rul_2d(xi_u)).expand(xx1.size, -1)
            xf = torch.from_numpy(np.stack([xx1.ravel(), xx2.ravel()], axis=-1).astype(np.float32)).to(device)
            tf = torch.from_numpy(tt.ravel()[:, None].astype(np.float32)).to(device)
            _, dv1, _, dv2, _, _ = m3.forward_jet_with_branch(b_u, xi_u.expand(xx1.size, -1), xf, tf)
            return dv1.cpu().numpy().reshape(xx1.shape).astype(np.float64), dv2.cpu().numpy().reshape(xx1.shape).astype(np.float64)
    ts3, ess3, vrf3 = [], [], []
    for rep in range(3):
        t0 = time.perf_counter()
        r = girsanov_is_rul_2d((0.0, 0.0), dom3.t_max, xi3, _g3, n_samples=500, dt=0.005, domain=dom3, seed=42 + rep, continuity_correction=True)
        ts3.append(time.perf_counter() - t0)
        ess3.append(float(r["ess_pct"]))
        vrf3.append(float(pf3_ref * (1.0 - pf3_ref) / max(float(r["var_is"]), 1e-30)))
    out["benchmarks"]["B3_gobet_grid"] = {"time_mean_s": float(np.mean(ts3)), "time_std_s": float(np.std(ts3, ddof=1)), "ess_pct": float(np.mean(ess3)), "vrf": float(np.mean(vrf3))}
    print(f"  B3 (grid, 500p): {np.mean(ts3):.3f}+-{np.std(ts3,ddof=1):.3f}s | ESS={np.mean(ess3):.1f}%", flush=True)

    # B4 d in {8, 20, 50} + CMC step time for cost-adjusted VRF
    cfg4 = load_config("configs/cpu_m4.yaml")
    m4_cache = np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False)
    for d in (8, 20, 50):
        dom = CoupledChainDomain(d=d)
        mdl = _load_nd_model(results_dir / "checkpoints_m4" / f"d{d}_ld_full.pt", dom, cfg4, device, kind="ld", hard_bc=True)
        xi_d = tuple(float(v) for v in m4_cache[f"d{d}_r_xis"][0])
        gfn = mdl.make_grad_fn(xi_d, device)
        ts_is, ess_d, vrf_d = [], [], []
        for rep in range(3):
            t0 = time.perf_counter()
            r = girsanov_is_nd(np.zeros(d), dom.t_max, xi_d, gfn, n_samples=500, dt=0.005, domain=dom, seed=42 + rep, continuity_correction=True)
            ts_is.append(time.perf_counter() - t0)
            ess_d.append(float(r["ess_pct"]))
            pf_r = float(r["pf_is"])
            vrf_d.append(float(pf_r * (1.0 - pf_r) / max(float(r["var_is"]), 1e-30)))
        # Measure raw CMC wall time for 500 paths, same dt=0.005
        sig_np = build_sigma_nd_np(d, dom.rho_corr)
        n_st = int(round(dom.t_max / 0.005))
        rng_c = np.random.default_rng(7)
        t0 = time.perf_counter()
        xc = np.zeros((500, d), dtype=np.float64)
        for _ in range(n_st):
            xc = xc + drift_nd_np(xc, xi_d[0], xi_d[1], dom) * 0.005 + math.sqrt(xi_d[2] * 0.005) * (rng_c.standard_normal((500, d)) @ sig_np.T)
        t_cmc = time.perf_counter() - t0
        cost_ratio = float(t_cmc / max(float(np.mean(ts_is)), 1e-9))
        out["benchmarks"][f"B4_d{d}_live"] = {
            "time_mean_s": float(np.mean(ts_is)), "time_std_s": float(np.std(ts_is, ddof=1)),
            "cmc_time_500p_s": float(t_cmc), "is_over_cmc_time_ratio": float(np.mean(ts_is) / max(t_cmc, 1e-9)),
            "ess_pct": float(np.mean(ess_d)), "vrf_raw": float(np.mean(vrf_d)),
            "vrf_cost_adjusted": float(np.mean(vrf_d) * cost_ratio),
        }
        print(f"  B4 d={d:2d} (live, 500p): {np.mean(ts_is):.3f}+-{np.std(ts_is,ddof=1):.3f}s | CMC={t_cmc:.3f}s | ESS={np.mean(ess_d):.1f}% | VRF_adj={np.mean(vrf_d)*cost_ratio:.0f}x", flush=True)

    (results_dir / "rev_extra_timing.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Saved results/rev_extra_timing.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["d50", "pathwise", "stde", "timing"], required=True)
    parser.add_argument("--skip-b2-live", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    results_dir = Path("results")
    device = torch.device("cpu")
    if args.part == "d50":
        run_d50_3seed(results_dir, device)
    elif args.part == "pathwise":
        run_pathwise_and_matched_uniform(results_dir, device)
    elif args.part == "stde":
        run_stde_ablation(results_dir, device)
    elif args.part == "timing":
        run_timing_dispersion_and_vrf(results_dir, device, skip_slow_b2_live=args.skip_b2_live)


if __name__ == "__main__":
    main()
