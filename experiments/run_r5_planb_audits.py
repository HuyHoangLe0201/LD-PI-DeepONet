"""Round-5 Plan-B diagnostic, VarGrad-SOC, Fair-Parity high-d, and pinned 4-thread timing runner.

Never modifies any of the 35 original hash-locked baseline result files.
Writes strictly to results/revision_*.json (and checkpoints under results/checkpoints_fair_parity/).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import tempfile
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_revision_audits import (
    _b1_domain,
    _b2_domain,
    _b3_domain,
    _bench_spec,
    _eval_cached_fpft,
    _eval_cached_preds_full,
    _load_nd_model,
    _make_nd_grad_fn,
    build_m1_models,
    build_m2_models,
    build_m3_models,
    domain_m4_from_cfg,
    task_fair_parity_shard,
)
from src.frontier_baselines import (
    train_deepokan_hjb,
    train_piratenet_hjb_hardbc,
    train_score_logpde_hardbc,
)
from src.losses_nd import _dimensionless_hjb_weight_nd, compute_hjb_loss_nd
from src.models import LDPI_DeepONet, normalize_params, v_bm_jet
from src.models_2d import LDPI_DeepONet2D, normalize_params_2d
from src.models_nd import LDPI_DeepONetND, SingleQuery_VarGradSOC_ND, normalize_params_nd
from src.models_rul_2d import LDPI_DeepONetRUL2D, normalize_params_rul_2d
from src.physics_2d import girsanov_is_2d, polar_crank_nicolson_bke_2d
from src.physics_nd import (
    CoupledChainDomain,
    ams_nd,
    drift_nd_torch,
    girsanov_is_nd,
    sample_parameters_nd,
    subset_simulation_nd,
)
from src.sampling_nd import (
    build_ic_pool_nd,
    sample_ic_batch_from_pool_nd,
    sample_uniform_nd_stratified_indexed,
)
from src.strong_baselines import train_amortized_vargrad_soc_nd
from src.utils import load_config, set_seed


def _pin_threads(n: int = 4) -> None:
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _clustered_wilcoxon(
    pf_true: np.ndarray,
    xi_all: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute parameter-tuple clustered (and per-query) Wilcoxon tests: H1: err_a < err_b.

    When pred_a / pred_b are 2D arrays of shape (n_seeds, N), errors are computed
    as the mean of per-seed LREs (matching Tables 1--2) rather than averaging
    predicted probabilities before taking log10.
    """
    log_ref = np.log10(np.maximum(pf_true[mask], 1e-30))
    if pred_a.ndim == 2:
        ea = np.mean(np.abs(np.log10(np.maximum(pred_a[:, mask], 1e-30)) - log_ref[None, :]), axis=0)
    else:
        ea = np.abs(np.log10(np.maximum(pred_a[mask], 1e-30)) - log_ref)
    if pred_b.ndim == 2:
        eb = np.mean(np.abs(np.log10(np.maximum(pred_b[:, mask], 1e-30)) - log_ref[None, :]), axis=0)
    else:
        eb = np.abs(np.log10(np.maximum(pred_b[mask], 1e-30)) - log_ref)
    diff_q = eb - ea
    if np.allclose(diff_q, 0.0):
        return {"n_q": int(len(ea)), "n_cl": 0, "p_q_1s": 1.0, "p_q_2s": 1.0, "p_cl_1s": 1.0, "p_cl_2s": 1.0}
    pq1 = float(wilcoxon(ea, eb, alternative="less").pvalue)
    pq2 = float(wilcoxon(ea, eb, alternative="two-sided").pvalue)
    keys = [tuple(np.round(r, 8).tolist()) for r in xi_all[mask]]
    cl_a: dict[tuple[float, ...], list[float]] = {}
    cl_b: dict[tuple[float, ...], list[float]] = {}
    for k, va, vb in zip(keys, ea, eb):
        cl_a.setdefault(k, []).append(float(va))
        cl_b.setdefault(k, []).append(float(vb))
    ca = np.array([np.mean(cl_a[k]) for k in cl_a], dtype=np.float64)
    cb = np.array([np.mean(cl_b[k]) for k in cl_b], dtype=np.float64)
    if len(ca) >= 2 and not np.allclose(cb - ca, 0.0):
        pc1 = float(wilcoxon(ca, cb, alternative="less").pvalue)
        pc2 = float(wilcoxon(ca, cb, alternative="two-sided").pvalue)
    else:
        pc1, pc2 = 1.0, 1.0
    return {
        "n_q": int(len(ea)),
        "n_cl": int(len(ca)),
        "mean_err_a": float(np.mean(ea)),
        "mean_err_b": float(np.mean(eb)),
        "p_q_1s": pq1,
        "p_q_2s": pq2,
        "p_cl_1s": pc1,
        "p_cl_2s": pc2,
    }


def _make_b1_ld(cfg: dict[str, Any], device: torch.device) -> LDPI_DeepONet:
    dom = _b1_domain(cfg)
    mod = build_m1_models(cfg, dom, device, ROOT / "results/checkpoints")["ld_full"]
    assert isinstance(mod, LDPI_DeepONet)
    return mod


def _make_b2_ld(cfg: dict[str, Any], device: torch.device) -> LDPI_DeepONet2D:
    dom = _b2_domain(cfg)
    mod = build_m2_models(cfg, dom, device, ROOT / "results/checkpoints_m2")["ld_full"]
    assert isinstance(mod, LDPI_DeepONet2D)
    return mod


def _make_b3_ld(cfg: dict[str, Any], dom: Any, device: torch.device) -> LDPI_DeepONetRUL2D:
    mod = build_m3_models(cfg, dom, device, ROOT / "results/checkpoints_m3")["ld_full"]
    assert isinstance(mod, LDPI_DeepONetRUL2D)
    return mod


def _make_b4_ld(dom: CoupledChainDomain, device: torch.device) -> LDPI_DeepONetND:
    cfg4 = load_config(str(ROOT / "configs/cpu_m4.yaml"))
    ck = ROOT / f"results/checkpoints_m4/d{dom.d}_ld_full.pt"
    if ck.exists():
        mod = _load_nd_model(ck, dom, cfg4, device, kind="ld", hard_bc=True)
        assert isinstance(mod, LDPI_DeepONetND)
        return mod
    mc = cfg4["model"]
    return LDPI_DeepONetND(
        domain=dom,
        branch_hidden_dims=list(mc.get("pirate_branch_hidden_dims", [83, 83, 83])),
        trunk_hidden_dims=list(mc.get("gated_hidden_dims", [96, 96, 96])),
        latent_dim_r=int(mc.get("latent_dim_r", 64)),
        use_gated_mlp=True,
        use_pirate_trunk=bool(mc.get("use_pirate_trunk", True)),
        pirate_rff_sigma=float(mc.get("pirate_rff_sigma", 0.50)),
        pirate_n_lin=int(mc.get("pirate_trunk_width", 76)),
        n_heads=int(mc.get("n_heads", 4)),
    ).to(device)


def stage_b1_clamp_and_stats(device: torch.device) -> None:
    """Stage 2.1a: Check B1 clamped-sheet activation + exact clustered Wilcoxon stats."""
    print("=== Stage 2.1a: B1 clamp check & clustered Wilcoxon stats ===", flush=True)
    out: dict[str, Any] = {}

    cfg1 = load_config(str(ROOT / "configs/cpu_m1.yaml"))
    net = _make_b1_ld(cfg1, device)
    net.load_state_dict(torch.load(ROOT / "results/checkpoints/ld_full.pt", map_location=device, weights_only=True))
    net.eval()

    with np.load(ROOT / "results/m1_ref_cache.npz", allow_pickle=False) as ref1:
        xi_t = torch.from_numpy(ref1["q_xi"].astype(np.float32)).to(device)
        x_t = torch.from_numpy(ref1["q_x"].astype(np.float32).reshape(-1, 1)).to(device)
        t_t = torch.from_numpy(ref1["q_t"].astype(np.float32).reshape(-1, 1)).to(device)
        with torch.no_grad():
            b_out = net.branch(normalize_params(xi_t))
            v_hat, vx_new, vt_new, gamma, w_m, wx_m, _, wt_m, v_bm = net.forward_multihead_w_jet_with_branch(
                b_out, xi_t, x_t, t_t, clamp_sheets=True
            )
            v_raw_m = v_bm + w_m
            min_raw = float(torch.min(v_raw_m).item())
            n_neg_entries = int((v_raw_m <= 0.0).sum().item())
            n_neg_rows = int((v_raw_m.min(dim=-1).values <= 0.0).sum().item())
            _, vx_bm, _, vt_bm = v_bm_jet(x_t, t_t, xi_t[:, 2:3], xi_t[:, 3:4])
            vx_old = vx_bm + torch.sum(gamma * wx_m, dim=-1, keepdim=True)
            vt_old = vt_bm + torch.sum(gamma * wt_m, dim=-1, keepdim=True)
            max_dvx = float(torch.max(torch.abs(vx_new - vx_old)).item())
            max_dvt = float(torch.max(torch.abs(vt_new - vt_old)).item())
            eps = xi_t[:, 2:3]
            pf_new = torch.exp(-v_hat / eps)
            pdf_new = torch.where(v_hat > 0.0, torch.clamp(-(pf_new / eps) * vt_new, min=0.0), torch.zeros_like(v_hat))
            pdf_old = torch.where(v_hat > 0.0, torch.clamp(-(pf_new / eps) * vt_old, min=0.0), torch.zeros_like(v_hat))
            max_dpdf = float(torch.max(torch.abs(pdf_new - pdf_old)).item())

    out["b1_clamp_check"] = {
        "n_probes": int(len(xi_t)),
        "min_v_raw_m": min_raw,
        "n_neg_sheet_entries": n_neg_entries,
        "n_probes_with_any_neg_sheet": n_neg_rows,
        "max_abs_dvx": max_dvx,
        "max_abs_dvt": max_dvt,
        "max_abs_dpdf": max_dpdf,
    }
    print(f"  B1 clamp check: {out['b1_clamp_check']}", flush=True)

    # Multi-seed B1 checkpoint clamp check across seeds 42, 142, 242
    ms_clamp = {}
    for s in (42, 142, 242):
        ck_s = ROOT / f"results/multiseed/seed_{s}/checkpoints/ld_full.pt"
        if ck_s.exists():
            net.load_state_dict(torch.load(ck_s, map_location=device, weights_only=True))
            with torch.no_grad():
                b_out = net.branch(normalize_params(xi_t))
                _, _, _, _, w_m, _, _, _, v_bm = net.forward_multihead_w_jet_with_branch(
                    b_out, xi_t, x_t, t_t, clamp_sheets=True
                )
                v_raw_m = v_bm + w_m
                ms_clamp[f"seed_{s}"] = {
                    "min_v_raw_m": float(v_raw_m.min().item()),
                    "n_neg_rows": int((v_raw_m.min(dim=-1).values <= 0.0).sum().item()),
                }
    out["b1_clamp_check_multiseed"] = ms_clamp
    print(f"  B1 multi-seed clamp check: {ms_clamp}", flush=True)

    seeds = [42, 142, 242]
    m4_vs_m1: dict[str, Any] = {}
    for bench, idx_b in (("b1", 1), ("b2", 2), ("b3", 3), ("b4", 4)):
        _, _, ref_rel, _ = _bench_spec(bench)
        with np.load(ROOT / ref_rel, allow_pickle=False) as ref:
            if bench == "b4":
                pf_true = ref["d8_q_pf"].astype(np.float64)
                xi_all = ref["d8_q_xi"].astype(np.float64)
                pfx = "d8_"
            else:
                pf_true = ref["pf_true"].astype(np.float64)
                xi_all = ref["q_xi"].astype(np.float64)
                pfx = ""
        p_full_list, p_sh_list = [], []
        for s in seeds:
            np_path = ROOT / f"results/multiseed/seed_{s}/milestone{idx_b}_plot_data.npz"
            with np.load(np_path, allow_pickle=False) as z:
                p_full_list.append(z[f"{pfx}pred_ld_full"].astype(np.float64))
                p_sh_list.append(z[f"{pfx}pred_ld_single_head"].astype(np.float64))
        p_full = np.stack(p_full_list, axis=0)
        p_sh = np.stack(p_sh_list, axis=0)
        mask_all = pf_true >= 1e-6
        mask_tail = (pf_true >= 1e-6) & (pf_true < 1e-4)
        m4_vs_m1[bench] = {
            "all": _clustered_wilcoxon(pf_true, xi_all, p_full, p_sh, mask_all),
            "tail": _clustered_wilcoxon(pf_true, xi_all, p_full, p_sh, mask_tail),
        }
        print(
            f"  M=4 vs M=1 [{bench}]: tail p_cl_1s={m4_vs_m1[bench]['tail']['p_cl_1s']:.4g} "
            f"(2s={m4_vs_m1[bench]['tail']['p_cl_2s']:.4g}, p_q_1s={m4_vs_m1[bench]['tail']['p_q_1s']:.4g}, "
            f"n_cl={m4_vs_m1[bench]['tail']['n_cl']})",
            flush=True,
        )
    out["m4_vs_m1_clustered_wilcoxon"] = m4_vs_m1

    with np.load(ROOT / "results/m3_ref_cache.npz", allow_pickle=False) as ref3:
        pf3 = ref3["pf_true"].astype(np.float64)
        xi3 = ref3["q_xi"].astype(np.float64)
    p3_full = np.stack([np.load(ROOT / f"results/multiseed/seed_{s}/milestone3_plot_data.npz")["pred_ld_full"].astype(np.float64) for s in seeds], axis=0)
    p3_sc_soft = np.stack([np.load(ROOT / f"results/multiseed/seed_{s}/milestone3_plot_data.npz")["pred_score_logpde"].astype(np.float64) for s in seeds], axis=0)
    p3_sc_hbc = np.stack([np.load(ROOT / f"results/revision_fp_b3_seed{s}.npz")["pred_score_logpde_hardbc"].astype(np.float64) for s in seeds], axis=0)
    mask3_all = pf3 >= 1e-6
    mask3_tail = (pf3 >= 1e-6) & (pf3 < 1e-4)
    out["b3_strongest_baseline_wilcoxon"] = {
        "vs_score_logpde_soft": {
            "all": _clustered_wilcoxon(pf3, xi3, p3_full, p3_sc_soft, mask3_all),
            "tail": _clustered_wilcoxon(pf3, xi3, p3_full, p3_sc_soft, mask3_tail),
        },
        "vs_score_logpde_hardbc_fp": {
            "all": _clustered_wilcoxon(pf3, xi3, p3_full, p3_sc_hbc, mask3_all),
            "tail": _clustered_wilcoxon(pf3, xi3, p3_full, p3_sc_hbc, mask3_tail),
        },
    }
    print(
        f"  B3 vs score_logpde(soft): all p_cl_1s={out['b3_strongest_baseline_wilcoxon']['vs_score_logpde_soft']['all']['p_cl_1s']:.4g} "
        f"(2s={out['b3_strongest_baseline_wilcoxon']['vs_score_logpde_soft']['all']['p_cl_2s']:.4g}), "
        f"tail p_cl_1s={out['b3_strongest_baseline_wilcoxon']['vs_score_logpde_soft']['tail']['p_cl_1s']:.4g} "
        f"(2s={out['b3_strongest_baseline_wilcoxon']['vs_score_logpde_soft']['tail']['p_cl_2s']:.4g})",
        flush=True,
    )

    path = ROOT / "results/revision_r5_audits.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    prev.update(out)
    path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"  Saved {path}", flush=True)


def stage_gobet_matched(device: torch.device) -> None:
    """Stage 2.1b: Matched-dt unbridged vs bridged B2 Gobet audit + Polar CN grid refinement."""
    print("=== Stage 2.1b: Matched-dt B2 Gobet audit + Polar CN refinement ===", flush=True)
    _pin_threads(4)
    cfg = load_config(str(ROOT / "configs/cpu_m2.yaml"))
    dom = _b2_domain(cfg)
    m2 = json.loads((ROOT / "results/milestone2_metrics.json").read_text(encoding="utf-8"))
    cases_ref = m2["evaluation"]["rare_is_cases"]
    net = _make_b2_ld(cfg, device)
    net.load_state_dict(torch.load(ROOT / "results/checkpoints_m2/ld_full.pt", map_location=device, weights_only=True))
    net.eval()

    def _make_grad_x2_fn(xi_cur: tuple[float, float, float, float]):
        xi_u = torch.tensor([xi_cur], dtype=torch.float32, device=device)
        b_u = net.branch(normalize_params_2d(xi_u))

        def grad_fn(xx1: np.ndarray, xx2: np.ndarray, tt: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                b_b = b_u.expand(xx1.size, -1)
                x_flat = np.stack([xx1.ravel(), xx2.ravel()], axis=-1).astype(np.float32)
                t_flat = tt.ravel()[:, None].astype(np.float32)
                _, _, dv2, _, _ = net.forward_jet_with_branch(
                    b_b,
                    xi_u.expand(xx1.size, -1),
                    torch.from_numpy(x_flat).to(device),
                    torch.from_numpy(t_flat).to(device),
                )
                return dv2.cpu().numpy().reshape(xx1.shape).astype(np.float64)

        return grad_fn

    # Polar CN grid refinement (88x120x400 vs 112x152x500)
    cn_diffs = []
    cn_fine_map: dict[int, float] = {}
    for idx, row in enumerate(cases_ref):
        xi_cur = tuple(float(v) for v in row["xi"])
        t_cur = float(row.get("t", dom.t_max))
        pf_coarse = float(row["pf_pde"])
        sol_fine = polar_crank_nicolson_bke_2d(xi_cur, mu=dom.mu, t_max=dom.t_max, nr=112, nphi=152, nt=500)
        ti = int(np.argmin(np.abs(sol_fine["t_grid"] - t_cur)))
        pf_fine = float(sol_fine["pf_origin"][ti])
        rel_diff = (pf_fine - pf_coarse) / max(pf_coarse, 1e-30) * 100.0
        cn_fine_map[idx] = pf_fine
        cn_diffs.append({"case": idx, "xi": list(xi_cur), "t": t_cur, "pf_cn_coarse": pf_coarse, "pf_cn_fine": pf_fine, "rel_diff_pct": rel_diff})
        print(f"  B2 CN case {idx}: coarse={pf_coarse:.4e} fine={pf_fine:.4e} diff={rel_diff:+.2f}%", flush=True)

    # Matched-dt IS (both continuity_correction=False and continuity_correction=True)
    n_samples = 4000
    seed_base = int(cfg["seed"]) + 300
    dt_results: dict[str, Any] = {}
    for dt_val in (0.005, 0.0025, 0.001):
        per_case = []
        for idx, row in enumerate(cases_ref):
            xi_cur = tuple(float(v) for v in row["xi"])
            t_cur = float(row.get("t", dom.t_max))
            pf_pde = float(row["pf_pde"])
            gfn = _make_grad_x2_fn(xi_cur)
            r_no = girsanov_is_2d(
                (0.0, 0.0), t_cur, xi_cur, gfn,
                n_samples=n_samples, dt=dt_val, mu=dom.mu, t_min=dom.t_min,
                seed=seed_base + idx, continuity_correction=False,
            )
            r_yes = girsanov_is_2d(
                (0.0, 0.0), t_cur, xi_cur, gfn,
                n_samples=n_samples, dt=dt_val, mu=dom.mu, t_min=dom.t_min,
                seed=seed_base + idx, continuity_correction=True,
            )
            z_no = (float(r_no["pf_is"]) - pf_pde) / max(float(r_no["se_is"]), 1e-30)
            z_yes = (float(r_yes["pf_is"]) - pf_pde) / max(float(r_yes["se_is"]), 1e-30)
            bias_no = (float(r_no["pf_is"]) - pf_pde) / max(pf_pde, 1e-30) * 100.0
            bias_yes = (float(r_yes["pf_is"]) - pf_pde) / max(pf_pde, 1e-30) * 100.0
            per_case.append({
                "case": idx,
                "xi": list(xi_cur),
                "t": t_cur,
                "pf_pde": pf_pde,
                "pf_pde_fine": cn_fine_map[idx],
                "pf_no_bridge": float(r_no["pf_is"]),
                "se_no_bridge": float(r_no["se_is"]),
                "z_no_bridge": float(z_no),
                "bias_no_bridge_pct": float(bias_no),
                "cov95_no_bridge": bool(abs(z_no) <= 1.96),
                "pf_bridge": float(r_yes["pf_is"]),
                "se_bridge": float(r_yes["se_is"]),
                "z_bridge": float(z_yes),
                "bias_bridge_pct": float(bias_yes),
                "cov95_bridge": bool(abs(z_yes) <= 1.96),
                "ess_pct_bridge": float(r_yes["ess_pct"]),
                "vrf_bridge": float(pf_pde * (1.0 - pf_pde) / max(float(r_yes["var_is"]), 1e-30)),
            })
        key = f"dt_{dt_val:.4f}".rstrip("0")
        dt_results[key] = {
            "dt": dt_val,
            "n_samples": n_samples,
            "no_bridge_cov95": f"{sum(c['cov95_no_bridge'] for c in per_case)}/{len(per_case)}",
            "no_bridge_mean_abs_z": float(np.mean([abs(c["z_no_bridge"]) for c in per_case])),
            "no_bridge_mean_signed_bias_pct": float(np.mean([c["bias_no_bridge_pct"] for c in per_case])),
            "bridge_cov95": f"{sum(c['cov95_bridge'] for c in per_case)}/{len(per_case)}",
            "bridge_mean_abs_z": float(np.mean([abs(c["z_bridge"]) for c in per_case])),
            "bridge_mean_signed_bias_pct": float(np.mean([c["bias_bridge_pct"] for c in per_case])),
            "cases": per_case,
        }
        print(
            f"  dt={dt_val}: NO_BRIDGE cov={dt_results[key]['no_bridge_cov95']} |z|={dt_results[key]['no_bridge_mean_abs_z']:.2f} "
            f"bias={dt_results[key]['no_bridge_mean_signed_bias_pct']:+.2f}% | "
            f"BRIDGE cov={dt_results[key]['bridge_cov95']} |z|={dt_results[key]['bridge_mean_abs_z']:.2f} "
            f"bias={dt_results[key]['bridge_mean_signed_bias_pct']:+.2f}%",
            flush=True,
        )

    gb_path = ROOT / "results/revision_gobet_b1b2.json"
    gb = json.loads(gb_path.read_text(encoding="utf-8")) if gb_path.exists() else {}
    gb["b2_matched_dt_audit"] = dt_results
    gb["b2_polar_cn_refinement"] = {
        "coarse_grid": "88x120x400",
        "fine_grid": "112x152x500",
        "mean_rel_diff_pct": float(np.mean([c["rel_diff_pct"] for c in cn_diffs])),
        "max_abs_rel_diff_pct": float(np.max([abs(c["rel_diff_pct"]) for c in cn_diffs])),
        "cases": cn_diffs,
    }
    gb_path.write_text(json.dumps(gb, indent=2), encoding="utf-8")
    print(f"  Updated {gb_path}", flush=True)


def stage_stde_scaling_matched(device: torch.device) -> None:
    """Stage 2.1c: Matched-loss pinned 4-thread Table 5(d) runtime scaling."""
    print("=== Stage 2.1c: Matched-loss STDE scaling (4 threads) ===", flush=True)
    _pin_threads(4)
    rng = np.random.default_rng(123)
    rows = []
    for d in (4, 8, 10, 20, 50):
        dom = CoupledChainDomain(d=d)
        net = _make_b4_ld(dom, device)
        opt = torch.optim.Adam(net.parameters(), lr=1.5e-3)
        ic_pool = build_ic_pool_nd(dom, rng, device, n_pool_params=32, pts_per_param=16)
        b_params, pts_p, n_ic = 16, 12, 96
        xi, x, t, xi_u, p_idx = sample_uniform_nd_stratified_indexed(b_params, pts_p, dom, rng, device)
        xi_ic, x_ic, _, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)

        def _time_mode(tag: str, k_probes: int, use_autograd: bool = False) -> float:
            def _step():
                opt.zero_grad(set_to_none=True)
                if use_autograd:
                    b_p = net.branch(normalize_params_nd(xi_u))[p_idx]
                    b_ic = net.branch(normalize_params_nd(xi_ic_u))[ic_idx]
                    v_hat, gv, vt, tr = net.forward_autograd_exact_jet(b_p, xi, x, t)
                    f_d = drift_nd_torch(x, xi, domain=dom)
                    sig = net.sigma_mat.to(device=x.device, dtype=x.dtype)
                    sg = torch.matmul(gv, sig)
                    adv_m = -vt + torch.sum(f_d * gv, dim=-1, keepdim=True) - 0.5 * torch.sum(sg * sg, dim=-1, keepdim=True)
                    eps_s = torch.clamp(xi[:, 2:3], min=1e-4)
                    res = adv_m + 0.5 * xi[:, 2:3] * tr
                    w_t = torch.sqrt(torch.clamp((t - dom.t_min) / (0.55 * (dom.t_max - dom.t_min)), min=0.04, max=1.0))
                    w_det_sq = _dimensionless_hjb_weight_nd(v_hat, vt, adv_m, eps_s, t, w_t)
                    loss_pde = torch.mean(w_det_sq * (res / eps_s).pow(2))
                    t_ic = torch.full((len(x_ic), 1), float(dom.t_min), dtype=x_ic.dtype, device=device)
                    v_p_ic = net.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
                    eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
                    w_valid = 1.0 / (1.0 + torch.relu(v_ic / eps_ic - 10.0).pow(2) / 16.0)
                    loss_ic = torch.mean((torch.sqrt(w_valid) / (eps_ic + v_ic) * (v_p_ic - v_ic)) ** 2)
                    loss = loss_pde + 10.0 * loss_ic
                else:
                    loss, _ = compute_hjb_loss_nd(
                        net, xi, x, t, xi_ic, x_ic, v_ic, domain=dom, trace_mode=tag, n_probes=k_probes,
                        xi_unique=xi_u, pde_idx=p_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
                    )
                loss.backward()
                opt.step()

            for _ in range(2):
                _step()
            n_rep = 3 if (use_autograd and d >= 20) else (6 if d >= 20 else 8)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                _step()
            return (time.perf_counter() - t0) * 1000.0 / n_rep

        row = {
            "d": d,
            "autograd_exact_ms": _time_mode("autograd", d, use_autograd=True),
            "analytical_exact_ms": _time_mode("exact", d, use_autograd=False),
            "stde_k1_ms": _time_mode("stde", 1, use_autograd=False),
            "stde_k4_ms": _time_mode("stde", 4, use_autograd=False),
            "stde_k8_ms": _time_mode("stde", 8, use_autograd=False),
        }
        rows.append(row)
        print(
            f"  d={d:2d}: autograd={row['autograd_exact_ms']:.1f}ms | analyt={row['analytical_exact_ms']:.1f}ms | "
            f"K1={row['stde_k1_ms']:.1f}ms | K4={row['stde_k4_ms']:.1f}ms | K8={row['stde_k8_ms']:.1f}ms "
            f"(K8 speedup vs AG={row['autograd_exact_ms']/row['stde_k8_ms']:.2f}x)",
            flush=True,
        )

    out_p = ROOT / "results/revision_stde_scaling_matched.json"
    out_p.write_text(json.dumps({"threads": 4, "batch_params": 16, "pts_per_param": 12, "n_ic": 96, "rows": rows}, indent=2), encoding="utf-8")
    print(f"  Saved {out_p}", flush=True)


def stage_latency_and_modeb(device: torch.device) -> None:
    """Stage 2.1d: True batch=1 & batch=32 pinned 4-thread latencies + real N_is_eq timings."""
    print("=== Stage 2.1d: Pinned 4-thread batch=1/32 latency & real N_is_eq timing ===", flush=True)
    _pin_threads(4)

    lat_out: dict[str, Any] = {"threads": 4, "benchmarks": {}}
    for key in ("b1", "b2", "b3", "b4_d4", "b4_d8", "b4_d10", "b4_d20", "b4_d50"):
        if key == "b1":
            cfg = load_config(str(ROOT / "configs/cpu_m1.yaml"))
            net = _make_b1_ld(cfg, device)
            xi_1 = torch.tensor([[1.0, 1.0, 0.08, 1.0]], dtype=torch.float32, device=device)
            x_1 = torch.tensor([[-0.2]], dtype=torch.float32, device=device)
            t_1 = torch.tensor([[2.0]], dtype=torch.float32, device=device)
        elif key == "b2":
            cfg = load_config(str(ROOT / "configs/cpu_m2.yaml"))
            net = _make_b2_ld(cfg, device)
            xi_1 = torch.tensor([[0.15, 0.6, 0.05, 1.0]], dtype=torch.float32, device=device)
            x_1 = torch.zeros((1, 2), dtype=torch.float32, device=device)
            t_1 = torch.tensor([[2.5]], dtype=torch.float32, device=device)
        elif key == "b3":
            cfg = load_config(str(ROOT / "configs/cpu_m3.yaml"))
            dom = _b3_domain(cfg)
            net = _make_b3_ld(cfg, dom, device)
            xi_1 = torch.tensor([[0.10, 1.4, 0.03, 1.2]], dtype=torch.float32, device=device)
            x_1 = torch.zeros((1, 2), dtype=torch.float32, device=device)
            t_1 = torch.tensor([[3.0]], dtype=torch.float32, device=device)
        else:
            d = int(key.split("d")[1])
            dom = CoupledChainDomain(d=d)
            net = _make_b4_ld(dom, device)
            xi_1 = torch.tensor([[0.35, 0.0, 0.08, 1.08]], dtype=torch.float32, device=device)
            x_1 = torch.zeros((1, d), dtype=torch.float32, device=device)
            t_1 = torch.tensor([[1.5]], dtype=torch.float32, device=device)
        net.eval()

        xi_32 = xi_1.expand(32, -1).contiguous()
        x_32 = x_1.expand(32, -1).contiguous()
        t_32 = t_1.expand(32, -1).contiguous()
        with torch.no_grad():
            for _ in range(25):
                _ = net.predict_pf(xi_1, x_1, t_1)
                _ = net.predict_pf(xi_32, x_32, t_32)
            t0 = time.perf_counter()
            for _ in range(250):
                _ = net.predict_pf(xi_1, x_1, t_1)
            b1_ms = (time.perf_counter() - t0) * 1000.0 / 250.0
            t0 = time.perf_counter()
            for _ in range(250):
                _ = net.predict_pf(xi_32, x_32, t_32)
            b32_ms = (time.perf_counter() - t0) * 1000.0 / (250.0 * 32.0)
        lat_out["benchmarks"][key] = {"batch1_ms_per_q": b1_ms, "batch32_ms_per_q": b32_ms}
        print(f"  {key:6s}: batch=1 -> {b1_ms:.3f} ms/q | batch=32 -> {b32_ms:.4f} ms/q", flush=True)

    # Real uncontended 4-thread Mode B timings at ACTUAL N_IS_eq from revision_breakeven_synced.json
    be_prev = json.loads((ROOT / "results/revision_breakeven_synced.json").read_text(encoding="utf-8"))
    cfg4 = load_config(str(ROOT / "configs/cpu_m4.yaml"))
    dt4 = float(cfg4["evaluation"]["dt_reference"])
    real_nis: dict[str, Any] = {}
    for bkey, d in [("b4", 8), ("b4_d20", 20), ("b4_d50", 50)]:
        rec = be_prev[bkey]
        n_eq = int(math.ceil(float(rec.get("n_is_eq_median", rec.get("n_is_eq", 30)))))
        dom = domain_m4_from_cfg(cfg4, d=d)
        net = _make_b4_ld(dom, device)
        ck = ROOT / f"results/checkpoints_m4/d{d}_ld_full.pt"
        net.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
        net.eval()
        # Use first rare IS case from milestone4_metrics.json
        m4 = json.loads((ROOT / "results/milestone4_metrics.json").read_text(encoding="utf-8"))
        rc = m4["evaluation"]["d8_rare_is_cases"][0] if d == 8 else m4["evaluation"][f"d{d}_summary"]["rare_is_cases"][0]
        xi_q = tuple(float(v) for v in rc["xi"])
        t_q = float(dom.t_max)
        gfn = _make_nd_grad_fn(net, xi_q, device)
        x0 = np.zeros(d, dtype=np.float64)
        # warm-up
        _ = girsanov_is_nd(x0, t_q, xi_q, gfn, n_samples=n_eq, dt=dt4, domain=dom, seed=77, continuity_correction=True)
        ts_eq, ts_500 = [], []
        for rep in range(3):
            t0 = time.perf_counter()
            r_eq = girsanov_is_nd(x0, t_q, xi_q, gfn, n_samples=n_eq, dt=dt4, domain=dom, seed=78 + rep, continuity_correction=True)
            ts_eq.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            r_500 = girsanov_is_nd(x0, t_q, xi_q, gfn, n_samples=500, dt=dt4, domain=dom, seed=88 + rep, continuity_correction=True)
            ts_500.append(time.perf_counter() - t0)
        t_eq = float(np.median(ts_eq))
        t_500 = float(np.median(ts_500))
        lin_est = float((n_eq / 500.0) * t_500)
        real_nis[bkey] = {
            "d": d,
            "n_is_eq": n_eq,
            "dt": dt4,
            "measured_t_is_eq_s": t_eq,
            "measured_t_500_s": t_500,
            "linear_est_t_is_eq_s": lin_est,
            "overhead_factor_vs_linear": float(t_eq / max(lin_est, 1e-6)),
            "se_is_eq": float(r_eq["se_is"]),
            "se_500": float(r_500["se_is"]),
        }
        print(f"  {bkey}: N_eq={n_eq} real={t_eq:.3f}s vs lin={lin_est:.3f}s ({real_nis[bkey]['overhead_factor_vs_linear']:.2f}x) | 500={t_500:.3f}s", flush=True)

    # Real pinned 4-thread AMS vs SuS timing on B4 d=8 (across d8_rare_is_cases, exact parity with breakeven_d8)
    m4 = json.loads((ROOT / "results/milestone4_metrics.json").read_text(encoding="utf-8"))
    dom8 = domain_m4_from_cfg(cfg4, d=8)
    t_be8 = float(dom8.t_max)
    n_lvl8 = int(cfg4["evaluation"]["sus_samples_per_level"])
    p0_8 = float(cfg4["evaluation"]["sus_p0"])
    n_ams8 = int(cfg4["evaluation"].get("ams_particles", 1600))
    cases8 = m4["evaluation"]["d8_rare_is_cases"]
    _ = ams_nd(np.zeros(8), t_be8, tuple(float(v) for v in cases8[0]["xi"]), n_particles=400, discard_frac=0.15, dt=dt4, domain=dom8, seed=1)
    ams_times, sus_times = [], []
    for idx_c, rc in enumerate(cases8):
        xi_c = tuple(float(v) for v in rc["xi"])
        t0 = time.perf_counter()
        ams_res = ams_nd(np.zeros(8), t_be8, xi_c, n_particles=n_ams8, discard_frac=0.15, dt=dt4, domain=dom8, seed=42 + idx_c)
        ams_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        sus_res = subset_simulation_nd(np.zeros(8), t_be8, xi_c, n_per_level=n_lvl8, p0=p0_8, dt=dt4, domain=dom8, seed=42 + idx_c, continuity_correction=True)
        sus_times.append(time.perf_counter() - t0)
    t_ams = float(np.mean(ams_times))
    t_sus = float(np.mean(sus_times))

    lat_out["real_n_is_eq"] = real_nis
    lat_out["b4_d8_ams_vs_sus_4thread"] = {
        "n_cases": len(cases8),
        "n_ams_particles": n_ams8,
        "n_sus_per_level": n_lvl8,
        "t": t_be8,
        "dt": dt4,
        "ams_time_mean_s": t_ams,
        "ams_times_s": [float(v) for v in ams_times],
        "sus_time_mean_s": t_sus,
        "sus_times_s": [float(v) for v in sus_times],
        "ams_over_sus_ratio": float(t_ams / max(t_sus, 1e-6)),
    }
    print(f"  B4 d=8 pinned-4t ({len(cases8)} cases): AMS={t_ams:.3f}s | SuS={t_sus:.3f}s | ratio={t_ams/t_sus:.2f}x", flush=True)

    out_p = ROOT / "results/revision_r5_latency.json"
    out_p.write_text(json.dumps(lat_out, indent=2), encoding="utf-8")
    print(f"  Saved {out_p}", flush=True)


def stage_vargrad_soc(device: torch.device) -> None:
    """Stage 2.2: Fixed Nüsken-Richter (2021) Single-Query & Amortized VarGrad-SOC benchmarks."""
    print("=== Stage 2.2: Fixed Nüsken-Richter VarGrad-SOC (B4) ===", flush=True)
    _pin_threads(4)
    cfg4 = load_config(str(ROOT / "configs/cpu_m4.yaml"))
    dt4 = float(cfg4["evaluation"]["dt_reference"])
    dom8 = domain_m4_from_cfg(cfg4, d=8)
    out: dict[str, Any] = {"threads": 4, "single_query": {}, "amortized": {}}

    # 1. Single-Query VarGrad-SOC on B4 d=8 symmetric (delta=0.0) & asymmetric (delta=0.18)
    m4 = json.loads((ROOT / "results/milestone4_metrics.json").read_text(encoding="utf-8"))
    soc_cases = [
        ("symmetric_delta0", (0.35, 0.0, 0.08, 1.08)),
        ("asymmetric_delta018", (0.35, 0.18, 0.08, 1.08)),
    ]
    for tag, xi_sq in soc_cases:
        sq = SingleQuery_VarGradSOC_ND(dom8, hidden_dims=[64, 64]).to(device)
        t0 = time.perf_counter()
        hit_rate = sq.train_single_query(xi_sq, n_iters=120, batch_paths=64, n_steps=50, lr=3e-3, seed=42)
        train_s = time.perf_counter() - t0
        gfn = sq.make_grad_fn(xi_sq, device)
        t1 = time.perf_counter()
        r_is = girsanov_is_nd(np.zeros(8), dom8.t_max, xi_sq, gfn, n_samples=2000, dt=dt4, domain=dom8, seed=77, continuity_correction=True)
        eval_s = time.perf_counter() - t1
        r_sus = subset_simulation_nd(np.zeros(8), dom8.t_max, xi_sq, n_per_level=2000, p0=0.2, dt=dt4, domain=dom8, seed=77, continuity_correction=True)
        out["single_query"][tag] = {
            "xi": list(xi_sq),
            "hit_rate_train": float(hit_rate),
            "train_time_s": float(train_s),
            "eval_is_time_s": float(eval_s),
            "total_query_s": float(train_s + eval_s),
            "pf_is": float(r_is["pf_is"]),
            "se_is": float(r_is["se_is"]),
            "ess_pct": float(r_is["ess_pct"]),
            "vrf": float(r_is.get("vrf_vs_cmc", float("nan"))),
            "pf_sus": float(r_sus["pf_sus"]),
            "se_sus": float(r_sus["se_sus"]),
        }
        print(f"  SQ [{tag}]: train={train_s:.2f}s hit={hit_rate:.2f} pf_is={r_is['pf_is']:.3e}±{r_is['se_is']:.2e} ESS={r_is['ess_pct']:.2f}% vs SuS={r_sus['pf_sus']:.3e}", flush=True)

    # 2. Amortized VarGrad-SOC (B4 d=8 3-seed)
    ref8 = np.load(ROOT / "results/m4_ref_cache.npz", allow_pickle=False)
    am8_seeds = []
    for s in (42, 142, 242):
        set_seed(s)
        am, meta = train_amortized_vargrad_soc_nd(
            dom8, n_iters=240, batch_params=8, paths_per_param=16, n_steps=40, lr=1.5e-3, seed=s, device=device
        )
        met, _ = _eval_cached_preds_full(am, ref8, "b4", device)
        met.update(_eval_cached_fpft(am, ref8, "b4", dom8, device))
        met["train_time_s"] = float(meta["train_time_s"])
        met["final_hit_rate"] = float(meta["history"][-1]["hit_rate"]) if meta["history"] else 0.0
        am8_seeds.append(met)
        print(
            f"  Amort B4 d=8 seed={s}: LRE_tail={met['lre_1e-6_1e-4']:.4f} R2={met['r2_log']:.4f} "
            f"W1={met['fpft_w1_mean']:.4f} KS={met['fpft_ks_mean']:.4f} hit={met['final_hit_rate']:.2f} ({met['train_time_s']:.1f}s)",
            flush=True,
        )
    out["amortized"]["b4_d8_3seed"] = {
        "per_seed": am8_seeds,
        "lre_tail_mean": float(np.mean([m["lre_1e-6_1e-4"] for m in am8_seeds])),
        "lre_tail_std": float(np.std([m["lre_1e-6_1e-4"] for m in am8_seeds], ddof=1)),
        "mre_tail_mean": float(np.mean([m["mre_1e-6_1e-4_pct"] for m in am8_seeds])),
        "mre_tail_std": float(np.std([m["mre_1e-6_1e-4_pct"] for m in am8_seeds], ddof=1)),
        "lre_all_mean": float(np.mean([m["lre_overall"] for m in am8_seeds])),
        "lre_all_std": float(np.std([m["lre_overall"] for m in am8_seeds], ddof=1)),
        "r2_log_mean": float(np.mean([m["r2_log"] for m in am8_seeds])),
        "fpft_w1_mean": float(np.mean([m["fpft_w1_mean"] for m in am8_seeds])),
        "fpft_w1_std": float(np.std([m["fpft_w1_mean"] for m in am8_seeds], ddof=1)),
        "fpft_ks_mean": float(np.mean([m["fpft_ks_mean"] for m in am8_seeds])),
        "train_time_s_mean": float(np.mean([m["train_time_s"] for m in am8_seeds])),
    }

    # Check if high-d caches exist; if built during highd_fp, reuse them
    for d in (4, 10, 20, 50):
        dom = domain_m4_from_cfg(cfg4, d=d)
        set_seed(42)
        am, meta = train_amortized_vargrad_soc_nd(
            dom, n_iters=240, batch_params=8, paths_per_param=16, n_steps=40, lr=1.5e-3, seed=42, device=device
        )
        torch.save(am.state_dict(), ROOT / f"results/checkpoints_fair_parity/b4_d{d}_seed42_amort_vargrad.pt")
        out["amortized"][f"b4_d{d}_seed42_meta"] = {
            "train_time_s": float(meta["train_time_s"]),
            "final_hit_rate": float(meta["history"][-1]["hit_rate"]) if meta["history"] else 0.0,
        }
        print(f"  Amort B4 d={d} trained & saved: hit={out['amortized'][f'b4_d{d}_seed42_meta']['final_hit_rate']:.2f} ({meta['train_time_s']:.1f}s)", flush=True)

    exact_m4_cases = []
    for case_idx in (0, 5):
        c_raw = m4["evaluation"]["d8_rare_is_cases"][case_idx]
        xi_ex = tuple(float(v) for v in c_raw["xi"])
        sq_ex = SingleQuery_VarGradSOC_ND(dom8, hidden_dims=[64, 64]).to(device)
        t0_ex = time.perf_counter()
        hit_ex = sq_ex.train_single_query(xi_ex, n_iters=120, batch_paths=64, n_steps=50, lr=3e-3, seed=42)
        train_ex = time.perf_counter() - t0_ex
        gfn_ex = sq_ex.make_grad_fn(xi_ex, device)
        t1_ex = time.perf_counter()
        r_is_ex = girsanov_is_nd(np.zeros(8), dom8.t_max, xi_ex, gfn_ex, n_samples=500, dt=dt4, domain=dom8, seed=77, continuity_correction=True)
        eval_ex = time.perf_counter() - t1_ex
        r_sus_ex = subset_simulation_nd(np.zeros(8), dom8.t_max, xi_ex, n_per_level=2000, p0=0.2, dt=dt4, domain=dom8, seed=77, continuity_correction=True)
        exact_m4_cases.append(
            {
                "case_idx": case_idx,
                "xi": list(xi_ex),
                "hit_rate_train": float(hit_ex),
                "train_time_s": float(train_ex),
                "eval_is_time_s": float(eval_ex),
                "total_query_s": float(train_ex + eval_ex),
                "pf_is": float(r_is_ex["pf_is"]),
                "se_is": float(r_is_ex["se_is"]),
                "ess_pct": float(r_is_ex["ess_pct"]),
                "pf_sus": float(r_sus_ex["pf_sus"]),
                "se_sus": float(r_sus_ex["se_sus"]),
            }
        )
    out["single_query_exact_m4_cases"] = exact_m4_cases

    out_p = ROOT / "results/revision_vargrad_soc.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  Saved {out_p}", flush=True)


def _eval_nd_ref_arrays(
    model: torch.nn.Module,
    xi_np: np.ndarray,
    x_np: np.ndarray,
    t_np: np.ndarray,
    pf_true: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray]:
    from src.metrics import compute_tail_metrics
    model.eval()
    xi_t = torch.from_numpy(xi_np.astype(np.float32)).to(device)
    x_t = torch.from_numpy(x_np.astype(np.float32)).to(device)
    t_t = torch.from_numpy(t_np.astype(np.float32)).reshape(-1, 1).to(device)
    with torch.no_grad():
        pred = model.predict_pf(xi_t, x_t, t_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
    pf_t = pf_true.reshape(-1).astype(np.float64)
    met = compute_tail_metrics(pred, pf_t)
    return {k: float(v) for k, v in met.items()}, pred


def stage_highd_fp(device: torch.device, dims: list[int], models: list[str]) -> None:
    """Stage 2.3b: High-dimensional Fair-Parity baselines (d in {4, 10, 20, 50}, seed=42) on exact m4_ref_cache.npz probes."""
    print(f"=== Stage 2.3b: High-d Fair-Parity B4 dims={dims} models={models} ===", flush=True)
    cfg = load_config(str(ROOT / "configs/cpu_m4.yaml"))
    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    epochs = int(t_cfg["warmup_epochs"]) + int(t_cfg["tube_sampling_epochs"])
    colloc_pts = int(t_cfg["collocation_points"])
    batch_params = int(t_cfg["batch_size_params"])
    lr = float(t_cfg["learning_rate"])
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))

    out_p = ROOT / "results/revision_b4_highd_fp.json"
    data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"epochs": epochs, "seed": 42, "ref": "results/m4_ref_cache.npz", "dims": {}}

    ckpt_dir = ROOT / "results/checkpoints_fair_parity"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    m4_ref = np.load(ROOT / "results/m4_ref_cache.npz", allow_pickle=False)

    for d in dims:
        dom = domain_m4_from_cfg(cfg, d=d)
        dk = f"d{d}"
        data["dims"].setdefault(dk, {})
        xi_np = m4_ref[f"d{d}_q_xi"]
        x_np = m4_ref[f"d{d}_q_x0"]
        t_np = m4_ref[f"d{d}_q_t"]
        pf_np = m4_ref[f"d{d}_q_pf"]
        print(f"  [{dk}] exact m4_ref_cache.npz probes n={len(pf_np)}, n_tail={int(((pf_np >= 1e-6) & (pf_np < 1e-4)).sum())}", flush=True)

        # Evaluate saved LD-Full checkpoint on this exact same probe set for apples-to-apples check
        if "ld_full_seed42" not in data["dims"][dk]:
            ld_ck = ROOT / f"results/checkpoints_m4/d{d}_ld_full.pt"
            if ld_ck.exists():
                ld_m = _make_b4_ld(dom, device)
                ld_m.load_state_dict(torch.load(ld_ck, map_location=device, weights_only=True))
                ld_m.eval()
                ld_met, _ = _eval_nd_ref_arrays(ld_m, xi_np, x_np, t_np, pf_np, device)
                data["dims"][dk]["ld_full_seed42"] = ld_met
                out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
                print(f"  [{dk} ld_full_seed42] LRE_tail={ld_met['lre_1e-6_1e-4']:.4f} R2={ld_met['r2_log']:.4f}", flush=True)

        for mk in models:
            if mk in data["dims"][dk]:
                print(f"  [{dk} {mk}] cached -> LRE_tail={data['dims'][dk][mk]['lre_1e-6_1e-4']:.4f}", flush=True)
                continue
            if mk == "amort_vargrad":
                ck = ckpt_dir / f"b4_d{d}_seed42_amort_vargrad.pt"
                if not ck.exists():
                    continue
                from src.strong_baselines import Amortized_VarGradSOC_ND
                mod = Amortized_VarGradSOC_ND(dom, hidden_dims=[96, 96, 96]).to(device)
                mod.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
                mod.eval()
                met, _ = _eval_nd_ref_arrays(mod, xi_np, x_np, t_np, pf_np, device)
                data["dims"][dk][mk] = met
                out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
                print(f"  [{dk} {mk}] LRE_tail={met['lre_1e-6_1e-4']:.4f} R2={met['r2_log']:.4f}", flush=True)
                continue
            if mk == "score_logpde_hardbc":
                set_seed(42 + 69)
                mod, hout = train_score_logpde_hardbc("b4", dom, epochs, colloc_pts, batch_params, lr, 42 + 69, device, hidden_dims=gated_dims, fair_parity=True)
            elif mk == "piratenet_hjb_hardbc":
                set_seed(42 + 67)
                mod, hout = train_piratenet_hjb_hardbc("b4", dom, epochs, colloc_pts, batch_params, lr, 42 + 67, device, fair_parity=True)
            elif mk == "deepokan_hjb":
                set_seed(42 + 71)
                mod, hout = train_deepokan_hjb("b4", dom, epochs, colloc_pts, batch_params, lr, 42 + 71, device, fair_parity=True)
            else:
                continue
            torch.save(mod.state_dict(), ckpt_dir / f"b4_d{d}_seed42_{mk}.pt")
            met, _ = _eval_nd_ref_arrays(mod, xi_np, x_np, t_np, pf_np, device)
            met["train_time_s"] = float(hout["train_time_s"])
            data["dims"][dk][mk] = met
            out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"  [{dk} {mk}] LRE_tail={met['lre_1e-6_1e-4']:.4f} R2={met['r2_log']:.4f} ({met['train_time_s']:.1f}s)", flush=True)
            del mod, hout
            gc.collect()


def stage_full_train_4thread(device: torch.device, benches: list[str]) -> None:
    """Stage 2.4: True full-run uncontended 4-thread CPU training wall times (seed=42)."""
    print(f"=== Stage 2.4: True full-run 4-thread training wall time benches={benches} ===", flush=True)
    _pin_threads(4)
    out_p = ROOT / "results/revision_r5_full_train_4t.json"
    data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"threads": 4, "seed": 42, "runs": {}}

    for b in benches:
        if b == "b1":
            from experiments.run_milestone1 import train_one_model
            cfg = load_config(str(ROOT / "configs/cpu_m1.yaml"))
            dom = _b1_domain(cfg)
            tc = cfg["training"]
            with tempfile.TemporaryDirectory() as td:
                t0 = time.perf_counter()
                _ = train_one_model(
                    "ld", cfg, dom, device,
                    int(tc["collocation_points"]), int(tc["warmup_epochs"]),
                    int(tc["tube_sampling_epochs"]), int(tc["resample_interval"]),
                    float(tc["learning_rate"]), pathlib.Path(td), 0,
                )
                wall_s = time.perf_counter() - t0
        elif b == "b2":
            from experiments.run_milestone2 import train_one_model_2d
            cfg = load_config(str(ROOT / "configs/cpu_m2.yaml"))
            dom = _b2_domain(cfg)
            tc = cfg["training"]
            with tempfile.TemporaryDirectory() as td:
                t0 = time.perf_counter()
                _ = train_one_model_2d(
                    "ld", cfg, dom, device,
                    int(tc["collocation_points"]), int(tc["warmup_epochs"]),
                    int(tc["tube_sampling_epochs"]), int(tc["resample_interval"]),
                    float(tc["learning_rate"]), pathlib.Path(td), 0,
                )
                wall_s = time.perf_counter() - t0
        elif b == "b3":
            from experiments.run_milestone3 import train_one_model_rul_2d
            cfg = load_config(str(ROOT / "configs/cpu_m3.yaml"))
            dom = _b3_domain(cfg)
            tc = cfg["training"]
            with tempfile.TemporaryDirectory() as td:
                t0 = time.perf_counter()
                _ = train_one_model_rul_2d(
                    "ld", cfg, dom, device,
                    int(tc["collocation_points"]), int(tc["warmup_epochs"]),
                    int(tc["tube_sampling_epochs"]), int(tc["resample_interval"]),
                    float(tc["learning_rate"]), pathlib.Path(td), 0,
                )
                wall_s = time.perf_counter() - t0
        elif b.startswith("b4_d"):
            from experiments.run_milestone4 import train_operator_nd
            d = int(b.split("d")[1])
            cfg = load_config(str(ROOT / "configs/cpu_m4.yaml"))
            dom = domain_m4_from_cfg(cfg, d=d)
            with tempfile.TemporaryDirectory() as td:
                t0 = time.perf_counter()
                _ = train_operator_nd("ld_full", cfg, dom, device, pathlib.Path(td), "m.pt", 0)
                wall_s = time.perf_counter() - t0
        else:
            raise ValueError(f"Unknown bench {b}")

        data["runs"][b] = {"full_train_wall_s": float(wall_s), "threads": 4, "seed": 42}
        out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"  [{b}] FULL 4-thread train wall time = {wall_s:.2f} s", flush=True)


def stage_cheby_shard(device: torch.device, bench: str, seed: int, force: bool = False) -> None:
    """Race-free per-shard Fair-Parity Cheby-DeepOKAN-HJB runner."""
    out_json = ROOT / f"results/revision_fp_cheby_{bench}_seed{seed}.json"
    out_npz = ROOT / f"results/revision_fp_cheby_{bench}_seed{seed}.npz"
    ckpt_dir = ROOT / "results/checkpoints_fair_parity"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = ckpt_dir / f"{bench}_seed{seed}_cheby_deepokan_hjb.pt"
    if not force and out_json.exists() and out_npz.exists() and ckpt_p.exists():
        rec = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"[{bench.upper()} seed={seed}] Cheby cached: LRE_tail={rec['lre_1e-6_1e-4']:.4f}", flush=True)
        return
    cfg_rel, dom_fn, ref_rel, _ = _bench_spec(bench)
    cfg = load_config(str(ROOT / cfg_rel))
    domain = dom_fn(cfg)
    t_cfg = cfg["training"]
    epochs = int(t_cfg["warmup_epochs"]) + int(t_cfg["tube_sampling_epochs"])
    colloc_pts = int(t_cfg["collocation_points"])
    batch_params = int(t_cfg["batch_size_params"])
    lr = float(t_cfg["learning_rate"])
    ref = np.load(ROOT / ref_rel, allow_pickle=False)
    set_seed(seed + 71)
    ch_m, ch_out = train_deepokan_hjb(
        bench, domain, epochs, colloc_pts, batch_params, lr, seed + 71, device, fair_parity=True
    )
    ch_met, ch_preds = _eval_cached_preds_full(ch_m, ref, bench, device)
    ch_met.update(_eval_cached_fpft(ch_m, ref, bench, domain, device))
    ch_met["train_time_s"] = float(ch_out["train_time_s"])
    ch_met["bench"] = bench
    ch_met["seed"] = seed
    torch.save(ch_m.state_dict(), ckpt_p)
    out_json.write_text(json.dumps(ch_met, indent=2), encoding="utf-8")
    np.savez_compressed(out_npz, pred_cheby_deepokan_hjb=ch_preds)
    print(
        f"[{bench.upper()} seed={seed}] Cheby-DeepOKAN-HJB (FP) saved: LRE_tail={ch_met['lre_1e-6_1e-4']:.4f} "
        f"(R2={ch_met['r2_log']:.4f}, W1={ch_met['fpft_w1_mean']:.4f}, KS={ch_met['fpft_ks_mean']:.4f}, {ch_met['train_time_s']:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["clamp_stats", "gobet", "stde", "latency", "vargrad", "fp_shard", "cheby_shard", "highd_fp", "full_train"])
    ap.add_argument("--bench", default="b1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="cheby")
    ap.add_argument("--dims", default="4,10,20,50")
    ap.add_argument("--models", default="score_logpde_hardbc,piratenet_hjb_hardbc,deepokan_hjb")
    ap.add_argument("--benches", default="b1,b2,b3,b4_d8,b4_d20,b4_d50")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = torch.device("cpu")

    if args.stage == "clamp_stats":
        stage_b1_clamp_and_stats(device)
    elif args.stage == "gobet":
        stage_gobet_matched(device)
    elif args.stage == "stde":
        stage_stde_scaling_matched(device)
    elif args.stage == "latency":
        stage_latency_and_modeb(device)
    elif args.stage == "vargrad":
        stage_vargrad_soc(device)
    elif args.stage == "fp_shard":
        task_fair_parity_shard(device, args.bench, args.seed, model_which=args.model, force=args.force)
    elif args.stage == "cheby_shard":
        stage_cheby_shard(device, args.bench, args.seed, force=args.force)
    elif args.stage == "highd_fp":
        stage_highd_fp(device, [int(x) for x in args.dims.split(",") if x], [x for x in args.models.split(",") if x])
    elif args.stage == "full_train":
        stage_full_train_4thread(device, [x for x in args.benches.split(",") if x])


if __name__ == "__main__":
    main()
