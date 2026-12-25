"""Final quantitative strengthening audit for LD-PI-DeepONet (CMAME Major Revision).

Outputs results/rev_final_polish.json with five targeted diagnostics:
  1. neutral_offaxis_models: LD-Full, Log-PDE (HBC, FP), PirateNet-HJB (HBC, FP) vs neutral IS
     on B4 off-axis probes r_perp^2 in {0.25, 1.0, 2.25} for d in {8, 20, 50} (Table C.1b).
  2. tail_quantiles_and_param_split: 3-seed P95 / Max rare-tail LRE plus parameter-interior
     (||xi_tilde||_inf <= 0.70) vs near-boundary shell (||xi_tilde||_inf > 0.70) split on B1-B4.
  3. grid_convergence_order: 3-grid Richardson observed order p_obs for B2 Polar CN and
     B3 2nd-order Peaceman-Rachford ADI central differences.
  4. fpft_windows_and_channel_arrival: tertile window-integrated conditional mass errors on B1-B3
     plus zero-rollout channel-specific arrival densities on non-reducible heterogeneous B5 (d=8)
     across dominance switching delta in {-0.08, 0.0, +0.08}.
  5. b4_semigrad_kl_trajectory_and_breakeven: per-checkpoint semi-gradient PDE loss, tail LRE,
     and two-sided KL bound width Delta_KL along unbounded B4 (d=8) Phase 1 + Phase 2 training,
     plus multi-seed break-even N_query* dispersion summary.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import logsumexp

from experiments.run_rev_multichannel import _solve_b5_meanfield_2d, _train_b5_operator
from experiments.run_revision_audits import (
    _b1_domain,
    _b2_domain,
    _b3_domain,
    _load_nd_model,
    build_m1_models,
    build_m2_models,
    build_m3_models,
)
from src.losses_nd import _dimensionless_hjb_weight_nd
from src.models_nd import LDPI_DeepONetND, normalize_params_nd
from src.pathwise_bounds import adaptive_self_certify_decision, compute_pathwise_summary
from src.physics_2d import polar_crank_nicolson_bke_2d
from src.physics_b5_multichannel import B5MultiChannelDomain, b5_sigma_np, girsanov_is_b5
from src.physics_nd import (
    CoupledChainDomain,
    build_sigma_nd_np,
    drift_nd_np,
    drift_nd_torch,
)
from src.physics_rul_2d import RUL2DDomain, solve_adi_central_rul_2d
from src.reduced_b4 import interp_reduced_2d_b4, solve_reduced_2d_b4
from src.sampling_nd import (
    build_doob_girsanov_tube_buffer_nd,
    build_ic_pool_nd,
    sample_from_active_mixture_nd,
    sample_ic_batch_from_pool_nd,
    sample_true_uniform_nd_indexed,
)
from src.utils import EMAModel, load_config, set_seed


def _eval_nd_pf(
    model: torch.nn.Module,
    q_xi: np.ndarray,
    q_x: np.ndarray,
    q_t: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        xi_t = torch.from_numpy(q_xi.astype(np.float32)).to(device)
        x_t = torch.from_numpy(q_x.astype(np.float32)).to(device)
        t_t = torch.from_numpy(q_t.astype(np.float32)).unsqueeze(-1).to(device)
        if hasattr(model, "predict_pf"):
            pf = torch.clamp(model.predict_pf(xi_t, x_t, t_t), 1e-12, 1.0)
        else:
            v = model(xi_t, x_t, t_t)
            pf = torch.exp(torch.clamp(-v / torch.clamp(xi_t[:, 2:3], min=1e-6), min=-28.0, max=0.0))
    return pf.squeeze(-1).cpu().numpy().astype(np.float64)


def _eval_generic_pf(
    model: torch.nn.Module,
    q_xi: np.ndarray,
    q_x: np.ndarray,
    q_t: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        xi_t = torch.from_numpy(q_xi.astype(np.float32)).to(device)
        x_np = q_x.astype(np.float32)
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        x_t = torch.from_numpy(x_np).to(device)
        t_np = q_t.astype(np.float32)
        if t_np.ndim == 1:
            t_np = t_np[:, None]
        t_t = torch.from_numpy(t_np).to(device)
        pf = torch.clamp(model.predict_pf(xi_t, x_t, t_t), 1e-12, 1.0)
    return pf.squeeze(-1).cpu().numpy().astype(np.float64)


def _norm_lin_log(xi: np.ndarray, ranges: list[tuple[float, float, bool]]) -> np.ndarray:
    """Normalize parameter array (N, P) to [-1, 1] per axis (with optional log scale)."""
    out = np.empty_like(xi, dtype=np.float64)
    for j, (lo, hi, is_log) in enumerate(ranges):
        if is_log:
            v = np.log(np.maximum(xi[:, j], 1e-12))
            l0, l1 = math.log(lo), math.log(hi)
            out[:, j] = 2.0 * (v - l0) / max(l1 - l0, 1e-12) - 1.0
        else:
            out[:, j] = 2.0 * (xi[:, j] - lo) / max(hi - lo, 1e-12) - 1.0
    return out


def run_neutral_offaxis_models(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n=== 1. NEUTRAL OFF-AXIS MODEL COMPARISON (B4 d in {8, 20, 50}) ===", flush=True)
    cfg4 = load_config("configs/cpu_m4.yaml")
    b4_j = json.loads((results_dir / "rev_b4_tight_neutral.json").read_text(encoding="utf-8"))
    oa_ref = b4_j["offaxis_neutral"]
    xi_oa = np.array([[0.35, 0.04, 0.062, 1.12]], dtype=np.float64)
    out: dict[str, Any] = {}

    for d in (8, 20, 50):
        dom = CoupledChainDomain(d=d)
        e_perp = np.zeros(d, dtype=np.float64)
        e_perp[0] = 1.0 / math.sqrt(2.0)
        e_perp[1] = -1.0 / math.sqrt(2.0)
        cases_ref = oa_ref[f"d{d}"]

        ld_ck = results_dir / "checkpoints_m4" / f"d{d}_ld_full.pt"
        lp_ck = (
            results_dir / "checkpoints_fair_parity" / "b4_seed42_score_logpde_hardbc.pt"
            if d == 8
            else results_dir / "checkpoints_fair_parity" / f"b4_d{d}_seed42_score_logpde_hardbc.pt"
        )
        pn_ck = (
            results_dir / "checkpoints_fair_parity" / "b4_seed42_piratenet_hjb_hardbc.pt"
            if d == 8
            else results_dir / "checkpoints_fair_parity" / f"b4_d{d}_seed42_piratenet_hjb_hardbc.pt"
        )
        ld_m = _load_nd_model(ld_ck, dom, cfg4, device, kind="ld", hard_bc=True)
        lp_m = _load_nd_model(lp_ck, dom, cfg4, device, kind="score_logpde_hardbc", hard_bc=True)
        pn_m = _load_nd_model(pn_ck, dom, cfg4, device, kind="piratenet_hjb_hardbc", hard_bc=True)

        ld_3s_models = None
        lp_3s_models = None
        if d == 8:
            ld_3s_models = [ld_m]
            lp_3s_models = [lp_m]
            for sd in (142, 242):
                ld_3s_models.append(
                    _load_nd_model(
                        results_dir / "multiseed" / f"seed_{sd}" / "checkpoints_m4" / "d8_ld_full.pt",
                        dom, cfg4, device, kind="ld", hard_bc=True,
                    )
                )
                lp_3s_models.append(
                    _load_nd_model(
                        results_dir / "checkpoints_fair_parity" / f"b4_seed{sd}_score_logpde_hardbc.pt",
                        dom, cfg4, device, kind="score_logpde_hardbc", hard_bc=True,
                    )
                )

        rows = []
        for rc in cases_ref:
            r2_val = float(rc["r_perp2"])
            pf_ref = float(rc["pf_neutral_is"])
            x0 = math.sqrt(r2_val) * e_perp[None, :]
            t_q = np.array([dom.t_max], dtype=np.float64)

            p_ld = float(_eval_nd_pf(ld_m, xi_oa, x0, t_q, device)[0])
            p_lp = float(_eval_nd_pf(lp_m, xi_oa, x0, t_q, device)[0])
            p_pn = float(_eval_nd_pf(pn_m, xi_oa, x0, t_q, device)[0])

            row: dict[str, Any] = {
                "r_perp2": r2_val,
                "pf_neutral_is": pf_ref,
                "rel_se_pct": float(rc["rel_se_pct"]),
                "ess_pct": float(rc["ess_pct"]),
                "pf_1d_ou": float(rc["pf_1d_ou"]),
                "lre_1d_ou": float(rc["lre_1d_ou"]),
                "pf_ld_full": p_ld,
                "lre_ld_full": abs(math.log10(max(p_ld, 1e-12)) - math.log10(max(pf_ref, 1e-12))),
                "pf_logpde_fp": p_lp,
                "lre_logpde_fp": abs(math.log10(max(p_lp, 1e-12)) - math.log10(max(pf_ref, 1e-12))),
                "pf_piratenet_fp": p_pn,
                "lre_piratenet_fp": abs(math.log10(max(p_pn, 1e-12)) - math.log10(max(pf_ref, 1e-12))),
            }
            if ld_3s_models is not None and lp_3s_models is not None:
                ld_lres = [
                    abs(math.log10(max(float(_eval_nd_pf(m, xi_oa, x0, t_q, device)[0]), 1e-12)) - math.log10(max(pf_ref, 1e-12)))
                    for m in ld_3s_models
                ]
                lp_lres = [
                    abs(math.log10(max(float(_eval_nd_pf(m, xi_oa, x0, t_q, device)[0]), 1e-12)) - math.log10(max(pf_ref, 1e-12)))
                    for m in lp_3s_models
                ]
                row["lre_ld_full_3s_mean"] = float(np.mean(ld_lres))
                row["lre_ld_full_3s_std"] = float(np.std(ld_lres, ddof=1))
                row["lre_logpde_fp_3s_mean"] = float(np.mean(lp_lres))
                row["lre_logpde_fp_3s_std"] = float(np.std(lp_lres, ddof=1))
            rows.append(row)
        out[f"d{d}"] = rows
        print(
            f"  d={d:2d}: LD-Full={[round(r['lre_ld_full'], 4) for r in rows]} | "
            f"Log-PDE-FP={[round(r['lre_logpde_fp'], 4) for r in rows]} | "
            f"PirateNet-FP={[round(r['lre_piratenet_fp'], 4) for r in rows]} | "
            f"1D-OU={[round(r['lre_1d_ou'], 4) for r in rows]}",
            flush=True,
        )
    return out


def run_tail_quantiles_and_param_split(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n=== 2. RARE-TAIL P95/MAX & INTERIOR VS NEAR-BOUNDARY SPLIT (B1-B4) ===", flush=True)
    seeds = (42, 142, 242)
    out: dict[str, Any] = {}

    def _summarize(
        ld_preds: list[np.ndarray],
        base_preds: list[np.ndarray],
        pf_true: np.ndarray,
        xi_arr: np.ndarray,
        ranges: list[tuple[float, float, bool]],
        base_name: str,
    ) -> dict[str, Any]:
        pt = np.clip(pf_true.astype(np.float64), 1e-12, 1.0)
        lt = np.log10(pt)
        m_tail = (pt >= 1e-6) & (pt <= 1e-4)
        xi_n = _norm_lin_log(xi_arr.astype(np.float64), ranges)
        linf = np.max(np.abs(xi_n), axis=1)
        m_int = m_tail & (linf <= 0.70)
        m_bnd = m_tail & (linf > 0.70)

        def _stats(plist: list[np.ndarray]) -> dict[str, Any]:
            means, p95s, maxs, ints, bnds = [], [], [], [], []
            for p in plist:
                e = np.abs(np.log10(np.clip(p.astype(np.float64), 1e-12, 1.0)) - lt)
                et = e[m_tail]
                means.append(float(np.mean(et)))
                p95s.append(float(np.percentile(et, 95)))
                maxs.append(float(np.max(et)))
                if np.any(m_int):
                    ints.append(float(np.mean(e[m_int])))
                if np.any(m_bnd):
                    bnds.append(float(np.mean(e[m_bnd])))
            return {
                "mean_lre": float(np.mean(means)),
                "p95_lre": float(np.mean(p95s)),
                "max_lre": float(np.mean(maxs)),
                "interior_lre": float(np.mean(ints)) if ints else float("nan"),
                "boundary_lre": float(np.mean(bnds)) if bnds else float("nan"),
                "mean_std": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
            }

        res = {
            "n_tail": int(np.sum(m_tail)),
            "n_tail_interior": int(np.sum(m_int)),
            "n_tail_boundary": int(np.sum(m_bnd)),
            "strongest_baseline": base_name,
            "ld_full": _stats(ld_preds),
            "baseline": _stats(base_preds),
        }
        return res

    # B1
    cfg1 = load_config("configs/cpu_m1.yaml"); dom1 = _b1_domain(cfg1)
    c1 = np.load(results_dir / "backup_pre_rev" / "m1_ref_cache.npz", allow_pickle=False)
    r1 = [(0.8, 1.5, False), (-0.06, 0.06, False), (0.03, 0.15, True), (-0.08, 0.0, False)]
    ld1, lp1 = [], []
    for sd in seeds:
        ckd = results_dir / "checkpoints" if sd == 42 else results_dir / "multiseed" / f"seed_{sd}" / "checkpoints"
        m = build_m1_models(cfg1, dom1, device, ckd)["ld_full"].to(device).eval()
        ld1.append(_eval_generic_pf(m, c1["q_xi"], c1["q_x"], c1["q_t"], device))
        lp1.append(np.load(results_dir / f"revision_fp_b1_seed{sd}.npz", allow_pickle=False)["pred_score_logpde_hardbc"])
    out["B1"] = _summarize(ld1, lp1, c1["pf_true"], c1["q_xi"], r1, "Log-PDE (HBC, FP)")

    # B2
    cfg2 = load_config("configs/cpu_m2.yaml"); dom2 = _b2_domain(cfg2)
    c2 = np.load(results_dir / "rev_m2_ref_cache.npz", allow_pickle=False)
    r2 = [(0.18, 0.35, False), (0.10, 0.45, False), (0.035, 0.12, True), (1.05, 1.30, False)]
    ld2, pn2 = [], []
    for sd in seeds:
        ckd = results_dir / "checkpoints_m2" if sd == 42 else results_dir / "multiseed" / f"seed_{sd}" / "checkpoints_m2"
        m = build_m2_models(cfg2, dom2, device, ckd)["ld_full"].to(device).eval()
        ld2.append(_eval_generic_pf(m, c2["q_xi"], c2["q_x"], c2["q_t"], device))
        pn2.append(np.load(results_dir / f"revision_fp_b2_seed{sd}.npz", allow_pickle=False)["pred_piratenet_hjb_hardbc"])
    out["B2"] = _summarize(ld2, pn2, c2["pf_true"], c2["q_xi"], r2, "PirateNet-HJB (HBC, FP)")

    # B3
    cfg3 = load_config("configs/cpu_m3.yaml"); dom3 = _b3_domain(cfg3)
    c3 = np.load(results_dir / "rev_m3_ref_cache.npz", allow_pickle=False)
    r3 = [(0.08, 0.13, False), (1.2, 1.8, False), (0.022, 0.085, True), (1.08, 1.28, False)]
    ld3, lp3 = [], []
    for sd in seeds:
        ckd = results_dir / "checkpoints_m3" if sd == 42 else results_dir / "multiseed" / f"seed_{sd}" / "checkpoints_m3"
        m = build_m3_models(cfg3, dom3, device, ckd)["ld_full"].to(device).eval()
        ld3.append(_eval_generic_pf(m, c3["q_xi"], c3["q_x"], c3["q_t"], device))
        lp3.append(np.load(results_dir / f"revision_fp_b3_seed{sd}.npz", allow_pickle=False)["pred_score_logpde_hardbc"])
    out["B3"] = _summarize(ld3, lp3, c3["pf_true"], c3["q_xi"], r3, "Log-PDE (HBC, FP)")

    # B4 d=8
    cfg4 = load_config("configs/cpu_m4.yaml")
    dom8 = CoupledChainDomain(d=8)
    m4_cache = np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False)
    b4_j = json.loads((results_dir / "rev_b4_tight_neutral.json").read_text(encoding="utf-8"))
    pf8 = np.asarray(b4_j["by_dim"]["d8"]["pf_neutral_is"], dtype=np.float64)
    r4 = [(0.20, 0.55, False), (0.0, 0.22, False), (0.052, 0.14, True), (1.02, 1.18, False)]
    ld4, lp4 = [], []
    for sd in seeds:
        ckd = results_dir / "checkpoints_m4" if sd == 42 else results_dir / "multiseed" / f"seed_{sd}" / "checkpoints_m4"
        m = _load_nd_model(ckd / "d8_ld_full.pt", dom8, cfg4, device, kind="ld", hard_bc=True)
        ld4.append(_eval_nd_pf(m, m4_cache["d8_q_xi"], m4_cache["d8_q_x0"], m4_cache["d8_q_t"], device))
        lp4.append(np.load(results_dir / f"revision_fp_b4_seed{sd}.npz", allow_pickle=False)["pred_score_logpde_hardbc"])
    out["B4_d8"] = _summarize(ld4, lp4, pf8, m4_cache["d8_q_xi"], r4, "Log-PDE (HBC, FP)")

    # B4 d=50
    dom50 = CoupledChainDomain(d=50)
    pf50 = np.asarray(b4_j["by_dim"]["d50"]["pf_neutral_is"], dtype=np.float64)
    ld50, lp50 = [], []
    for sd in seeds:
        ld_ck = (
            results_dir / "checkpoints_m4" / "d50_ld_full.pt"
            if sd == 42
            else results_dir / "multiseed" / f"seed_{sd}" / "checkpoints_m4" / "d50_ld_full.pt"
        )
        lp_ck = results_dir / "checkpoints_fair_parity" / f"b4_d50_seed{sd}_score_logpde_hardbc.pt"
        m_ld = _load_nd_model(ld_ck, dom50, cfg4, device, kind="ld", hard_bc=True)
        m_lp = _load_nd_model(lp_ck, dom50, cfg4, device, kind="score_logpde_hardbc", hard_bc=True)
        ld50.append(_eval_nd_pf(m_ld, m4_cache["d50_q_xi"], m4_cache["d50_q_x0"], m4_cache["d50_q_t"], device))
        lp50.append(_eval_nd_pf(m_lp, m4_cache["d50_q_xi"], m4_cache["d50_q_x0"], m4_cache["d50_q_t"], device))
    out["B4_d50"] = _summarize(ld50, lp50, pf50, m4_cache["d50_q_xi"], r4, "Log-PDE (HBC, FP)")

    for k, v in out.items():
        ld, bs = v["ld_full"], v["baseline"]
        print(
            f"  {k:6s} (n_t={v['n_tail']}, int={v['n_tail_interior']}, bnd={v['n_tail_boundary']}): "
            f"LD mean/P95/max={ld['mean_lre']:.3f}/{ld['p95_lre']:.3f}/{ld['max_lre']:.3f} (int={ld['interior_lre']:.3f}, bnd={ld['boundary_lre']:.3f}) | "
            f"{v['strongest_baseline']} mean/P95/max={bs['mean_lre']:.3f}/{bs['p95_lre']:.3f}/{bs['max_lre']:.3f} (int={bs['interior_lre']:.3f}, bnd={bs['boundary_lre']:.3f})",
            flush=True,
        )
    return out


def run_grid_convergence_order() -> dict[str, Any]:
    print("\n=== 3. OBSERVED RICHARDSON GRID CONVERGENCE ORDER (B2 POLAR CN & B3 ADI) ===", flush=True)
    out: dict[str, Any] = {}

    # B2 Polar CN: canonical rare query xi = (0.22, 0.35, 0.055, 1.20), x0 = (0, 0), T = 5.0
    xi2 = (0.22, 0.35, 0.055, 1.20)
    b2_grids = [(80, 112, 400), (160, 224, 800), (240, 336, 1200)]
    b2_vals = []
    for nr, nphi, nt in b2_grids:
        t0 = time.perf_counter()
        pde = polar_crank_nicolson_bke_2d(xi2, mu=0.20, t_max=5.0, nr=nr, nphi=nphi, nt=nt)
        pv = float(pde["pf_origin"][-1])
        dt_s = time.perf_counter() - t0
        b2_vals.append({"nr": nr, "nphi": nphi, "nt": nt, "pf_origin": pv, "elapsed_s": dt_s})
        print(f"  B2 Polar CN ({nr}x{nphi}x{nt}): pf={pv:.6e} ({dt_s:.1f}s)", flush=True)
    # Non-uniform refinement ratio r1 = 2.0, r2 = 1.5 -> solve |p1-p2|/|p2-p3| = (r1^p - 1)/(1 - r2^-p)
    d12 = abs(b2_vals[0]["pf_origin"] - b2_vals[1]["pf_origin"])
    d23 = abs(b2_vals[1]["pf_origin"] - b2_vals[2]["pf_origin"])
    # Bisection for generalized Richardson order p
    def _g_ord(p: float) -> float:
        r1, r2 = 2.0, 1.5
        return (r1 ** p - 1.0) / max(1.0 - r2 ** (-p), 1e-12) - (d12 / max(d23, 1e-30))
    lo, hi = 0.05, 6.0
    if _g_ord(lo) * _g_ord(hi) < 0:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _g_ord(mid) < 0:
                lo = mid
            else:
                hi = mid
        p_b2 = 0.5 * (lo + hi)
    else:
        p_b2 = float("nan")
    rel_fine_b2 = 100.0 * d23 / max(b2_vals[2]["pf_origin"], 1e-30)
    out["B2_polar_cn"] = {
        "xi": list(xi2),
        "grids": b2_vals,
        "abs_diff_coarse_mid": d12,
        "abs_diff_mid_fine": d23,
        "fine_rel_shift_pct": rel_fine_b2,
        "observed_order_p": p_b2,
    }
    print(f"  B2 observed order p={p_b2:.2f}, fine rel shift={rel_fine_b2:.3f}%", flush=True)

    # B3 2nd-order ADI central difference: canonical rare query xi = (0.095, 1.40, 0.029, 1.22), T = 4.0
    dom3 = RUL2DDomain()
    xi3 = (0.095, 1.40, 0.029, 1.22)
    b3_grids = [(120, 91, 200), (240, 181, 400), (480, 361, 800)]
    b3_vals = []
    for nx1, nx2, nt in b3_grids:
        t0 = time.perf_counter()
        pde = solve_adi_central_rul_2d(xi3, domain=dom3, nx1=nx1, nx2=nx2, nt=nt, save_stride=nt)
        pv = float(pde["pf_nominal_full"][-1])
        dt_s = time.perf_counter() - t0
        b3_vals.append({"nx1": nx1, "nx2": nx2, "nt": nt, "pf_nominal": pv, "elapsed_s": dt_s})
        print(f"  B3 ADI-central ({nx1}x{nx2}x{nt}): pf={pv:.6e} ({dt_s:.1f}s)", flush=True)
    e12 = abs(b3_vals[0]["pf_nominal"] - b3_vals[1]["pf_nominal"])
    e23 = abs(b3_vals[1]["pf_nominal"] - b3_vals[2]["pf_nominal"])
    p_b3 = math.log2(e12 / max(e23, 1e-30)) if e23 > 0 else float("nan")
    rel_fine_b3 = 100.0 * e23 / max(b3_vals[2]["pf_nominal"], 1e-30)
    out["B3_adi_central"] = {
        "xi": list(xi3),
        "grids": b3_vals,
        "abs_diff_coarse_mid": e12,
        "abs_diff_mid_fine": e23,
        "fine_rel_shift_pct": rel_fine_b3,
        "observed_order_p": p_b3,
    }
    print(f"  B3 observed order p={p_b3:.2f}, fine rel shift={rel_fine_b3:.3f}%", flush=True)
    return out


def _weighted_ecdf_channel_metrics(
    t_grid: np.ndarray,
    surr_cdf_k: np.ndarray,
    hit_times: np.ndarray,
    hit_weights: np.ndarray,
    hit_channels: np.ndarray,
    channel_id: int,
    n_total: int,
    t_min: float,
) -> dict[str, float]:
    m = (hit_channels == channel_id) & (hit_times >= t_min) & (hit_times <= t_grid[-1])
    if int(np.sum(m)) < 5:
        return {"n_hits": int(np.sum(m)), "w1": float("nan"), "ks": float("nan"), "mass_ref": 0.0, "mass_surr": 0.0}
    ht = hit_times[m]
    hw = hit_weights[m]
    order = np.argsort(ht)
    ht_s = ht[order]
    cw_s = np.cumsum(hw[order]) / float(n_total)
    mass_ref = float(cw_s[-1])
    idx = np.searchsorted(ht_s, t_grid, side="right") - 1
    ref_raw = np.where(idx >= 0, cw_s[np.maximum(idx, 0)], 0.0)
    surr_raw = np.maximum(surr_cdf_k - surr_cdf_k[0], 0.0)
    mass_surr = float(surr_raw[-1])
    ref_cond = ref_raw / max(mass_ref, 1e-30)
    surr_cond = surr_raw / max(mass_surr, 1e-30)
    return {
        "n_hits": int(np.sum(m)),
        "w1": float(np.trapezoid(np.abs(surr_cond - ref_cond), t_grid)),
        "ks": float(np.max(np.abs(surr_cond - ref_cond))),
        "mass_ref": mass_ref,
        "mass_surr": mass_surr,
        "unnorm_mass_err_pct": float(100.0 * abs(mass_surr - mass_ref) / max(mass_ref, 1e-30)),
    }


def run_fpft_windows_and_b5_channel_arrival(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n=== 4. FPFT TERTILE WINDOW MASS ERRORS (B1-B3) & B5 CHANNEL ARRIVAL DENSITIES ===", flush=True)
    diag = json.loads((results_dir / "rev_diagnostics.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"b1_b3_windows": {}, "b5_channel_arrival": {}}

    specs = [
        ("B1", "backup_pre_rev/m1_ref_cache.npz", "configs/cpu_m1.yaml", "results/checkpoints", _b1_domain, build_m1_models),
        ("B2", "rev_m2_ref_cache.npz", "configs/cpu_m2.yaml", "results/checkpoints_m2", _b2_domain, build_m2_models),
        ("B3", "rev_m3_ref_cache.npz", "configs/cpu_m3.yaml", "results/checkpoints_m3", _b3_domain, build_m3_models),
    ]
    for b_tag, cache_name, cfg_p, ck_dir, dom_fn, bld_fn in specs:
        cache = dict(np.load(results_dir / cache_name, allow_pickle=False))
        cfg_b = load_config(cfg_p)
        dom_b = dom_fn(cfg_b)
        mdl = bld_fn(cfg_b, dom_b, device, Path(ck_dir))["ld_full"].to(device).eval()
        f_xis = cache["fpft_xi"]
        t_ev = cache["fpft_t"].astype(np.float64)
        t_ev_t = torch.from_numpy(t_ev.astype(np.float32)).to(device)
        t_edges = np.linspace(float(t_ev[0]), float(t_ev[-1]), 4)
        w_errs = [[], [], []]
        for ii, xi_row in enumerate(f_xis):
            x0_arr = np.array([float(cache["fpft_x0"][ii])], dtype=np.float32) if (b_tag == "B1" and "fpft_x0" in cache) else (np.array([-1.0], dtype=np.float32) if b_tag == "B1" else np.array([0.0, 0.0], dtype=np.float32))
            xi_t = torch.from_numpy(xi_row.astype(np.float32)).unsqueeze(0).expand(len(t_ev), -1).to(device)
            x_t = torch.from_numpy(x0_arr).unsqueeze(0).expand(len(t_ev), -1).to(device)
            tt = t_ev_t.unsqueeze(-1).clone().requires_grad_(True)
            v = mdl(xi_t, x_t, tt)
            dv_dt = torch.autograd.grad(v.sum(), tt)[0]
            eps_c = torch.clamp(xi_t[:, 2:3], min=1e-6)
            pf = torch.exp(torch.clamp(-v / eps_c, min=-28.0, max=0.0))
            f_pos = np.maximum(((-dv_dt / eps_c) * pf).detach().squeeze(-1).cpu().numpy().astype(np.float64), 0.0)
            ref_pdf = np.maximum(cache["fpft_pdfs"][ii].astype(np.float64), 0.0)
            m_p = float(np.trapezoid(f_pos, t_ev))
            m_r = float(np.trapezoid(ref_pdf, t_ev))
            if m_p <= 1e-18 or m_r <= 1e-18:
                continue
            fn_p = f_pos / m_p
            fn_r = ref_pdf / m_r
            for w in range(3):
                mw = (t_ev >= t_edges[w]) & (t_ev <= t_edges[w + 1] + 1e-12)
                w_errs[w].append(abs(float(np.trapezoid(fn_p[mw], t_ev[mw])) - float(np.trapezoid(fn_r[mw], t_ev[mw]))))
        out["b1_b3_windows"][b_tag] = {
            "n_curves": int(len(w_errs[0])),
            "peak_timing_mae_s": float(diag["fpft_density_audit"][b_tag]["peak_timing_mae"]),
            "tertile_early_mass_mae_pp": float(100.0 * np.mean(w_errs[0])),
            "tertile_mid_mass_mae_pp": float(100.0 * np.mean(w_errs[1])),
            "tertile_late_mass_mae_pp": float(100.0 * np.mean(w_errs[2])),
            "tertile_mean_mass_mae_pp": float(100.0 * np.mean([np.mean(w_errs[0]), np.mean(w_errs[1]), np.mean(w_errs[2])])),
        }
        wb = out["b1_b3_windows"][b_tag]
        print(
            f"  FPFT {b_tag}: peak_MAE={wb['peak_timing_mae_s']:.3f}s | "
            f"tertile MAE (early/mid/late)={wb['tertile_early_mass_mae_pp']:.2f}/{wb['tertile_mid_mass_mae_pp']:.2f}/{wb['tertile_late_mass_mae_pp']:.2f} pp",
            flush=True,
        )

    # B5 (d=8) channel-resolved arrival-time densities across dominance switching
    dom5 = B5MultiChannelDomain(d=8)
    mdl5, t_tr5 = _train_b5_operator(dom5, mode="cr", seed=42, epochs=1000, warmup_epochs=400, batch_xi=24, batch_pts=384, device=device)
    t_grid = np.linspace(dom5.t_min, dom5.t_max, 200, dtype=np.float64)
    half = dom5.d // 2
    inv_sqh = 1.0 / math.sqrt(half)
    b5_rows = []
    for dv in (-0.08, 0.0, 0.08):
        xi5 = (0.30, dv, 0.065, 1.15)
        pde2d = _solve_b5_meanfield_2d(xi5, dom5, ns=80, nt=360)
        s_ext = pde2d["s_ext"]; t_g = pde2d["t_grid"]
        g1_arr = pde2d["dv_ds1"]; g2_arr = pde2d["dv_ds2"]
        ds_g = float(s_ext[1] - s_ext[0]); dt_g = float(t_g[1] - t_g[0]); nt_e = len(t_g)

        def _grad_v_mf(xa: np.ndarray, t_rem: float) -> np.ndarray:
            s1 = np.clip(np.sum(xa[:, :half], axis=1) * inv_sqh, s_ext[0], s_ext[-1] - 1e-9)
            s2 = np.clip(np.sum(xa[:, half:], axis=1) * inv_sqh, s_ext[0], s_ext[-1] - 1e-9)
            f1 = (s1 - s_ext[0]) / ds_g; i1 = f1.astype(np.int64); w1 = f1 - i1
            f2 = (s2 - s_ext[0]) / ds_g; i2 = f2.astype(np.int64); w2 = f2 - i2
            ft = np.clip((t_rem - t_g[0]) / dt_g, 0.0, nt_e - 1.000001); it = int(ft); wt = ft - it
            def _bi(arr, ti):
                v0 = (1.0 - w2) * arr[ti, i1, i2] + w2 * arr[ti, i1, i2 + 1]
                v1 = (1.0 - w2) * arr[ti, i1 + 1, i2] + w2 * arr[ti, i1 + 1, i2 + 1]
                return (1.0 - w1) * v0 + w1 * v1
            dvs1 = (1.0 - wt) * _bi(g1_arr, it) + wt * _bi(g1_arr, it + 1)
            dvs2 = (1.0 - wt) * _bi(g2_arr, it) + wt * _bi(g2_arr, it + 1)
            gv = np.empty_like(xa)
            gv[:, :half] = (dvs1 * inv_sqh)[:, None]
            gv[:, half:] = (dvs2 * inv_sqh)[:, None]
            return gv

        nis = girsanov_is_b5(
            np.zeros(8), dom5.t_max, xi5, _grad_v_mf, n_samples=20000, dt=0.01,
            domain=dom5, seed=910 + int((dv + 0.1) * 100), continuity_correction=True, return_hit_times=True,
        )
        # Mode A channel-resolved CDFs and raw time derivatives at x0 = 0 (chi1 = chi2 = 0.5)
        xi_t = torch.tensor([xi5], dtype=torch.float32, device=device).expand(len(t_grid), -1)
        x0_t = torch.zeros(len(t_grid), 8, dtype=torch.float32, device=device)
        t_req = torch.from_numpy(t_grid.astype(np.float32)).unsqueeze(-1).to(device).requires_grad_(True)
        _, w1, w2, gam1 = mdl5.forward_faces(xi_t, x0_t, t_req)
        eps_c = xi_t[:, 2:3]
        p1_t = 0.5 * torch.exp(-w1 / eps_c)
        p2_t = 0.5 * torch.exp(-w2 / eps_c)
        f1_raw = torch.autograd.grad(p1_t.sum(), t_req, retain_graph=True)[0].detach().squeeze(-1).cpu().numpy().astype(np.float64)
        f2_raw = torch.autograd.grad(p2_t.sum(), t_req, retain_graph=False)[0].detach().squeeze(-1).cpu().numpy().astype(np.float64)
        p1_np = p1_t.detach().squeeze(-1).cpu().numpy().astype(np.float64)
        p2_np = p2_t.detach().squeeze(-1).cpu().numpy().astype(np.float64)
        g1_end = float(gam1[-1].detach().item())

        m1 = _weighted_ecdf_channel_metrics(t_grid, p1_np, nis["hit_times"], nis["hit_weights"], nis["hit_channels"], 1, 20000, dom5.t_min)
        m2 = _weighted_ecdf_channel_metrics(t_grid, p2_np, nis["hit_times"], nis["hit_weights"], nis["hit_channels"], 2, 20000, dom5.t_min)
        row5 = {
            "delta": dv,
            "xi": list(xi5),
            "pf_ref": float(nis["pf_is"]),
            "pf_cr": float(p1_np[-1] + p2_np[-1]),
            "face1_ref": float(nis["face1_frac"]),
            "gamma1_modeA": g1_end,
            "neg_deriv_f1_pct": float(100.0 * np.mean(f1_raw < 0.0)),
            "neg_deriv_f2_pct": float(100.0 * np.mean(f2_raw < 0.0)),
            "face1_ecdf": m1,
            "face2_ecdf": m2,
        }
        b5_rows.append(row5)
        print(
            f"  B5 ch-arrival delta={dv:+.2f}: Face1={100*row5['gamma1_modeA']:.1f}% (ref {100*row5['face1_ref']:.1f}%) | "
            f"F1 W1/KS={m1['w1']:.4f}/{m1['ks']:.4f} | F2 W1/KS={m2['w1']:.4f}/{m2['ks']:.4f} | "
            f"neg={row5['neg_deriv_f1_pct']:.1f}/{row5['neg_deriv_f2_pct']:.1f}%",
            flush=True,
        )
    out["b5_channel_arrival"] = {"train_s": t_tr5, "rows": b5_rows}
    return out


def run_b4_semigrad_kl_and_breakeven(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n=== 5. B4 (d=8) SEMI-GRADIENT & DELTA_KL TRAJECTORY + BREAK-EVEN DISPERSION ===", flush=True)
    cfg4 = load_config("configs/cpu_m4.yaml")
    dom8 = CoupledChainDomain(d=8)
    m4_cache = np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False)
    b4_j = json.loads((results_dir / "rev_b4_tight_neutral.json").read_text(encoding="utf-8"))
    pf_nis = np.asarray(b4_j["by_dim"]["d8"]["pf_neutral_is"], dtype=np.float64)
    q_xi = m4_cache["d8_q_xi"].astype(np.float64)
    q_x = m4_cache["d8_q_x0"].astype(np.float64)
    q_t = m4_cache["d8_q_t"].astype(np.float64)
    mt = (pf_nis >= 1e-6) & (pf_nis <= 1e-4)
    r_xis = m4_cache["d8_r_xis"][:6].astype(np.float64)
    p2_refs = [solve_reduced_2d_b4(xi, d=8, domain=dom8, ns=64, nr=24, nt=240) for xi in r_xis]
    sig_np = build_sigma_nd_np(8, dom8.rho_corr)
    sig_t = torch.tensor(sig_np, dtype=torch.float32, device=device)
    inv_sqd = 1.0 / math.sqrt(8.0)

    def _kl_diag(model: LDPI_DeepONetND, n_paths: int = 400, dt: float = 0.008) -> tuple[float, int]:
        widths, certs = [], 0
        for ci, xi in enumerate(r_xis):
            kappa, delta, eps, b_th = map(float, xi)
            t_run = dom8.t_max - dom8.t_min
            n_steps = int(round(t_run / dt))
            dt_eff = t_run / n_steps
            sq_eps = math.sqrt(eps)
            sq_dt = math.sqrt(eps * dt_eff)
            inv_sq_eps = 1.0 / math.sqrt(eps)
            rng_c = np.random.default_rng(1200 + ci)
            x = np.zeros((n_paths, 8), dtype=np.float64)
            alive = np.ones(n_paths, dtype=bool)
            hit = np.zeros(n_paths, dtype=bool)
            int_res = np.zeros(n_paths, dtype=np.float64)
            v_end_hat = np.zeros(n_paths, dtype=np.float64)
            v_end_true = np.zeros(n_paths, dtype=np.float64)
            xi_row = torch.tensor([xi.tolist()], dtype=torch.float32, device=device)
            b_single = model.branch(normalize_params_nd(xi_row))

            def _vgx(xa_np: np.ndarray, t_rem: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                n_a = len(xa_np)
                with torch.enable_grad():
                    xt = torch.from_numpy(xa_np.astype(np.float32)).to(device).requires_grad_(True)
                    tt = torch.full((n_a, 1), t_rem, dtype=torch.float32, device=device, requires_grad=True)
                    xit = xi_row.expand(n_a, -1)
                    bt = b_single.expand(n_a, -1)
                    vh, _, gamma, _, gvm, vtm, trm, _, _ = model.forward_multihead_stde_jet_with_branch(
                        bt, xit, xt, tt, trace_mode="exact", n_probes=8
                    )
                    gx = torch.sum(gamma.unsqueeze(-1) * gvm, dim=1)
                    tr = torch.sum(gamma * trm, dim=-1, keepdim=True)
                    quad = torch.sum(gamma * (0.5 * torch.sum(torch.matmul(gvm, sig_t) ** 2, dim=-1)), dim=-1, keepdim=True)
                    vt_eff = torch.sum(gamma * vtm, dim=-1, keepdim=True)
                    f_t = drift_nd_torch(xt.detach(), xit, domain=dom8)
                    r_hjb = vt_eff - torch.sum(f_t * gx, dim=-1, keepdim=True) - 0.5 * eps * tr + quad
                return (
                    vh.detach().squeeze(-1).cpu().numpy().astype(np.float64),
                    gx.detach().cpu().numpy().astype(np.float64),
                    r_hjb.detach().squeeze(-1).cpu().numpy().astype(np.float64),
                )

            v0_hat = float(_vgx(np.zeros((1, 8)), dom8.t_max)[0][0])
            for k in range(n_steps):
                if not np.any(alive):
                    break
                idx = np.flatnonzero(alive)
                xa = x[idx]
                t_rem = max(dom8.t_min, dom8.t_max - k * dt_eff)
                _, gx, res_k = _vgx(xa, t_rem)
                int_res[idx] += (res_k / eps) * dt_eff
                u_exec = np.clip(-inv_sq_eps * (gx @ sig_np), -12.0, 12.0)
                eta = rng_c.standard_normal((len(idx), 8))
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
                    xh = xn[newly].copy()
                    sh = np.sum(xh, axis=1, keepdims=True) * inv_sqd
                    xh = xh + (np.sign(sh) * b_th - sh) * inv_sqd
                    v_end_hat[h_idx] = _vgx(xh, t_hit)[0]
                    v_end_true[h_idx] = 0.0
            if np.any(alive):
                a_idx = np.flatnonzero(alive)
                xa = x[a_idx]
                v_end_hat[a_idx] = _vgx(xa, dom8.t_min)[0]
                sa = np.sum(xa, axis=1) * inv_sqd
                r2a = np.sum((xa - sa[:, None] * inv_sqd) ** 2, axis=1)
                pf_ic_r = np.clip(interp_reduced_2d_b4(p2_refs[ci], sa, r2a, np.full_like(sa, dom8.t_min)), 1e-30, 1.0)
                v_end_true[a_idx] = -eps * np.log(pf_ic_r)
            d_end = (v_end_hat - v_end_true) / eps
            z = d_end + int_res
            sm = compute_pathwise_summary(z, d_end, int_res, hit, v0_hat, eps)
            widths.append(float(sm["bound_B_width_decades"]))
            if adaptive_self_certify_decision(sm["bound_B_lb"], sm["bound_B_ub"], tau_nats=0.08 * math.log(10.0)):
                certs += 1
        return float(np.mean(widths)), int(certs)

    # Train exact configs/cpu_m4.yaml d=8 LD-PI-DeepONet logging checkpoints at {0, 250, 500, 750, 1000, 1250, 1500}
    set_seed(42)
    rng = np.random.default_rng(42)
    m_cfg = cfg4["model"]; t_cfg = cfg4["training"]
    w_ep = int(t_cfg["warmup_epochs"]); p2_ep = int(t_cfg["tube_sampling_epochs"]); tot_ep = w_ep + p2_ep
    colloc_pts = int(t_cfg["collocation_points"]); batch_params = int(t_cfg["batch_size_params"])
    pts_per_param = max(1, colloc_pts // batch_params); n_ic = max(batch_params, colloc_pts // 2)
    resample_interval = int(t_cfg["resample_interval"]); lr = float(t_cfg["learning_rate"])
    tube_fraction = float(t_cfg["tube_fraction"]); lambda_ic = float(t_cfg["lambda_ic_hjb"])
    n_probes = int(m_cfg.get("stde_probes", 8))

    model = LDPI_DeepONetND(
        domain=dom8,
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
    ic_pool = build_ic_pool_nd(dom8, rng, device, n_pool_params=64, pts_per_param=20)
    active_buf = None
    sig = model.sigma_mat.to(device=device)

    snap_epochs = {0, 250, 500, 750, 1000, 1250, 1500}
    traj = []
    last_pde_loss = float("nan")
    last_ic_loss = float("nan")

    def _record(ep_idx: int, pde_val: float, ic_val: float) -> None:
        model.eval()
        pr = _eval_nd_pf(model, q_xi, q_x, q_t, device)
        lre_t = float(np.mean(np.abs(np.log10(np.clip(pr[mt], 1e-12, 1.0)) - np.log10(np.clip(pf_nis[mt], 1e-12, 1.0)))))
        lre_a = float(np.mean(np.abs(np.log10(np.clip(pr, 1e-12, 1.0)) - np.log10(np.clip(pf_nis, 1e-12, 1.0)))))
        dk_w, n_cert = _kl_diag(model, n_paths=400, dt=0.008)
        traj.append({
            "epoch": ep_idx,
            "semi_grad_pde_loss": pde_val,
            "ic_loss": ic_val,
            "lre_tail": lre_t,
            "lre_all": lre_a,
            "delta_kl_decades": dk_w,
            "n_cert_0p08": n_cert,
        })
        print(f"  [traj ep={ep_idx:4d}] pde={pde_val:.4f} ic={ic_val:.4f} tail_LRE={lre_t:.4f} all_LRE={lre_a:.4f} Delta_KL={dk_w:.4f} dec (cert {n_cert}/6)", flush=True)
        model.train()

    t0 = time.perf_counter()
    _record(0, float("nan"), float("nan"))
    for ep in range(1, tot_ep + 1):
        if ep == w_ep + 1:
            ema_p2 = EMAModel(model, decay=0.992)
        if ep > 1 and (ep - 1) % 250 == 0:
            ic_pool = build_ic_pool_nd(dom8, rng, device, n_pool_params=64, pts_per_param=20)
        if ep > w_ep and (ep == w_ep + 1 or (ep - w_ep - 1) % resample_interval == 0):
            active_buf = build_doob_girsanov_tube_buffer_nd(model, dom8, rng, device, n_params=64, trajs_per_param=10, n_steps=50)

        if active_buf is not None and ep > w_ep:
            xi_p, x_p, t_p, xi_u, p_idx = sample_from_active_mixture_nd(
                active_buf, batch_params, pts_per_param, tube_fraction, dom8, rng, device,
                equilibrium_anchor=True, trust_jitter=False,
            )
        else:
            xi_p, x_p, t_p, xi_u, p_idx = sample_true_uniform_nd_indexed(batch_params, pts_per_param, dom8, rng, device)
        xi_ic, x_ic, _, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)

        b_pde = model.branch(normalize_params_nd(xi_u))[p_idx]
        b_ic = model.branch(normalize_params_nd(xi_ic_u))[ic_idx]
        f_dr = drift_nd_torch(x_p, xi_p, domain=dom8)
        eps = xi_p[:, 2:3]
        eps_safe = torch.clamp(eps, min=1e-4)
        w_t = torch.sqrt(torch.clamp((t_p - dom8.t_min) / (0.55 * (dom8.t_max - dom8.t_min)), min=0.04, max=1.0))

        v_hat, vt, gamma, _, gvm, vtm, _, tam, tbm = model.forward_multihead_stde_jet_with_branch(
            b_pde, xi_p, x_p, t_p, trace_mode="stde", n_probes=n_probes
        )
        sig_gv = torch.matmul(gvm, sig)
        quad = 0.5 * torch.sum(sig_gv * sig_gv, dim=-1)
        drift_p = torch.sum(f_dr.unsqueeze(1) * gvm, dim=-1)
        adv_m = -vtm + drift_p - quad
        adv_c = torch.sum(gamma * adv_m, dim=-1, keepdim=True)
        w_det_sq = _dimensionless_hjb_weight_nd(v_hat, vt, adv_c, eps_safe, t_p, w_t)
        assert tam is not None and tbm is not None
        ra = (adv_c + 0.5 * eps * torch.sum(gamma * tam, dim=-1, keepdim=True)) / eps_safe
        rb = (adv_c + 0.5 * eps * torch.sum(gamma * tbm, dim=-1, keepdim=True)) / eps_safe
        ram = (adv_m + 0.5 * eps * tam) / eps_safe
        rbm = (adv_m + 0.5 * eps * tbm) / eps_safe
        loss_pde = torch.mean(w_det_sq * (ra * rb)) + 0.05 * torch.mean(w_det_sq * torch.sum(gamma.detach() * (ram * rbm), dim=-1, keepdim=True))

        t_ic = torch.full((len(x_ic), 1), float(dom8.t_min), device=device)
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

        last_pde_loss = float(loss_pde.detach().item())
        last_ic_loss = float(loss_ic.detach().item())
        if ep in snap_epochs:
            _record(ep, last_pde_loss, last_ic_loss)
    if ema_p2 is not None:
        ema_p2.copy_to(model)
        _record(tot_ep + 1, last_pde_loss, last_ic_loss)
        traj[-1]["epoch_label"] = "1500_ema"

    # Break-even N_query* dispersion across seeds using revision_breakeven_synced.json
    be_j = json.loads((results_dir / "revision_breakeven_synced.json").read_text(encoding="utf-8"))
    be_disp: dict[str, Any] = {}
    for b in ("b1", "b2", "b3", "b4"):
        if b not in be_j:
            continue
        info = be_j[b]
        sus_t = float(info["sus_time_per_query_s"])
        t_by_s = info.get("ld_train_time_by_seed_s", {})
        if t_by_s:
            n_stars = {sd: float(tv) / max(sus_t, 1e-12) for sd, tv in t_by_s.items()}
            vals = list(n_stars.values())
            be_disp[b] = {
                "point_n_star": float(info["n_query_breakeven_surrogate"]),
                "train_time_by_seed_s": {k: float(v) for k, v in t_by_s.items()},
                "sus_time_per_query_s": sus_t,
                "n_star_by_seed": n_stars,
                "n_star_min": float(min(vals)),
                "n_star_max": float(max(vals)),
                "n_star_mean": float(np.mean(vals)),
                "n_star_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
            print(
                f"  Break-even {b.upper()}: point={be_disp[b]['point_n_star']:.1f} | "
                f"seed range={be_disp[b]['n_star_min']:.1f}--{be_disp[b]['n_star_max']:.1f} "
                f"(mean={be_disp[b]['n_star_mean']:.1f}+-{be_disp[b]['n_star_std']:.1f})",
                flush=True,
            )

    return {
        "train_elapsed_s": float(time.perf_counter() - t0),
        "trajectory": traj,
        "breakeven_dispersion": be_disp,
    }


def main() -> None:
    torch.set_num_threads(4)
    set_seed(42)
    results_dir = Path("results")
    device = torch.device("cpu")
    out_path = results_dir / "rev_final_polish.json"
    out: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    def _save() -> None:
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    out["neutral_offaxis_models"] = run_neutral_offaxis_models(results_dir, device)
    _save()
    out["tail_quantiles_and_param_split"] = run_tail_quantiles_and_param_split(results_dir, device)
    _save()
    out["grid_convergence_order"] = run_grid_convergence_order()
    _save()
    out["fpft_windows_and_channel_arrival"] = run_fpft_windows_and_b5_channel_arrival(results_dir, device)
    _save()
    out["b4_semigrad_kl_trajectory_and_breakeven"] = run_b4_semigrad_kl_and_breakeven(results_dir, device)
    _save()
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
