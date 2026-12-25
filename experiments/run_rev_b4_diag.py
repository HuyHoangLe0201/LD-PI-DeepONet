"""Stage 1 Revision Script B (Fixed): B4 Reduced-1D/2D, Neutral Tight IS, STDE Scaling, Pathwise Canaries & FPFT Audit.

Fixes:
  - Uses actual m4_ref_cache.npz keys (d{d}_q_xi, d{d}_q_x0, d{d}_q_t, d{d}_q_pf).
  - Loads all B4 checkpoints via _load_nd_model + configs/cpu_m4.yaml (matching dims & stems).
  - Loads B1/B2/B3 FPFT models via build_m{1,2,3}_models + configs/cpu_m{1,2,3}.yaml.
  - Adds unnormalized FPFT mass error (S5) & smoothing-free IS-weighted empirical CDF FPFT on B4 d=8.
  - Computes 3-seed d=8 metrics vs tight neutral IS + two-sided Holm-adjusted Wilcoxon tests (S15).

Outputs:
  - results/rev_b4_tight_neutral.json
  - results/rev_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.run_revision_audits import (
    _b1_domain,
    _b2_domain,
    _b3_domain,
    _load_nd_model,
    build_m1_models,
    build_m2_models,
    build_m3_models,
)
from src.models_nd import LDPI_DeepONetND, VanillaBKE_PIDeepONetND
from src.pathwise_bounds import adaptive_self_certify_decision, run_three_canary_checks_mathcheck
from src.physics_nd import CoupledChainDomain, build_sigma_nd_torch, drift_nd_torch
from src.reduced_b4 import (
    interp_reduced_1d_b4,
    interp_reduced_2d_b4,
    neutral_tight_is_b4,
    solve_reduced_1d_b4,
    solve_reduced_2d_b4,
)
from src.utils import load_config, set_seed


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running = max(running, val)
        adj[k] = running
    return adj


def _eval_b4_model_pf(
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
        elif isinstance(model, VanillaBKE_PIDeepONetND):
            pf = torch.clamp(model(xi_t, x_t, t_t), 1e-12, 1.0)
        else:
            v = model(xi_t, x_t, t_t)
            pf = torch.exp(torch.clamp(-v / torch.clamp(xi_t[:, 2:3], min=1e-6), min=-28.0, max=0.0))
    return pf.squeeze(-1).cpu().numpy().astype(np.float64)


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    pp = np.clip(np.asarray(pred, dtype=np.float64), 1e-12, 1.0)
    pt = np.clip(np.asarray(ref, dtype=np.float64), 1e-12, 1.0)
    lre = np.abs(np.log10(pp) - np.log10(pt))
    mre = 100.0 * np.abs(pp - pt) / pt
    mt = (pt >= 1e-6) & (pt <= 1e-4)
    mm = (pt > 1e-4) & (pt <= 1e-2)
    lt, lp = np.log10(pt), np.log10(pp)
    r2 = float(1.0 - np.sum((lp - lt) ** 2) / max(np.sum((lt - np.mean(lt)) ** 2), 1e-30))
    return {
        "n": int(len(pt)),
        "n_tail": int(np.sum(mt)),
        "lre_tail": float(np.mean(lre[mt])) if np.any(mt) else float("nan"),
        "mre_tail": float(np.mean(mre[mt])) if np.any(mt) else float("nan"),
        "lre_mid": float(np.mean(lre[mm])) if np.any(mm) else float("nan"),
        "lre_all": float(np.mean(lre)),
        "lre_sub1e2": float(np.mean(lre[pt <= 1e-2])) if np.any(pt <= 1e-2) else float("nan"),
        "r2_log": r2,
    }


def _multi_horizon_neutral_is(
    x0: np.ndarray,
    t_queries: np.ndarray,
    xi: np.ndarray,
    d: int,
    n_samples: int = 8000,
    dt: float = 0.005,
    seed: int = 42,
    pde_1d: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact unbiased multi-horizon neutral IS using stopped weights at hitting time tau <= t_q."""
    dom = CoupledChainDomain(d=d)
    t_max_q = float(np.max(t_queries))
    res = neutral_tight_is_b4(
        x0, t_max_q, xi, d=d, n_samples=n_samples, dt=dt, domain=dom,
        seed=seed, continuity_correction=True, pde_1d=pde_1d, return_hit_times=True,
    )
    ht = res["hit_times"]
    hw = res["hit_weights"]
    pfs = np.zeros(len(t_queries), dtype=np.float64)
    ses = np.zeros(len(t_queries), dtype=np.float64)
    for i, tq in enumerate(t_queries):
        m = ht <= (float(tq) + 1e-9)
        if np.any(m):
            wm = hw[m]
            p_hat = float(np.sum(wm) / n_samples)
            s2 = float(np.sum(wm * wm) / n_samples - p_hat * p_hat)
            pfs[i] = p_hat
            ses[i] = math.sqrt(max(s2, 0.0) / n_samples)
    return pfs, ses, float(res["ess_pct"])


def _weighted_ecdf_w1_ks(
    t_grid: np.ndarray,
    surr_cdf: np.ndarray,
    hit_times: np.ndarray,
    hit_weights: np.ndarray,
    n_total: int,
    t_min: float,
) -> dict[str, float]:
    """Smoothing-free IS-weighted empirical CDF vs surrogate conditional CDF on [t_min, T]."""
    valid_h = (hit_times >= t_min) & (hit_times <= t_grid[-1])
    if not np.any(valid_h):
        return {"w1": float("nan"), "ks": float("nan"), "mass_ref": 0.0, "mass_surr": float(surr_cdf[-1] - surr_cdf[0])}
    ht = hit_times[valid_h]
    hw = hit_weights[valid_h]
    order = np.argsort(ht)
    ht_s = ht[order]
    cw_s = np.cumsum(hw[order]) / float(n_total)
    # Unnormalized mass over [t_min, T]
    mass_ref = float(cw_s[-1])
    # Evaluate raw unnormalized empirical CDF on t_grid
    idx = np.searchsorted(ht_s, t_grid, side="right") - 1
    ref_raw = np.where(idx >= 0, cw_s[np.maximum(idx, 0)], 0.0)
    surr_raw = np.maximum(surr_cdf - surr_cdf[0], 0.0)
    mass_surr = float(surr_raw[-1])
    # Normalized conditional CDFs on [t_min, T]
    ref_cond = ref_raw / max(mass_ref, 1e-30)
    surr_cond = surr_raw / max(mass_surr, 1e-30)
    w1 = float(np.trapezoid(np.abs(surr_cond - ref_cond), t_grid))
    ks = float(np.max(np.abs(surr_cond - ref_cond)))
    unnorm_mass_err = float(abs(mass_surr - mass_ref) / max(mass_ref, 1e-30))
    return {"w1": w1, "ks": ks, "mass_ref": mass_ref, "mass_surr": mass_surr, "unnorm_mass_err": unnorm_mass_err}


def run_b4_neutral_and_reduced(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n================ B4 REDUCED-1D/2D & NEUTRAL TIGHT IS ================", flush=True)
    cfg4 = load_config("configs/cpu_m4.yaml")
    m4_cache = dict(np.load(results_dir / "backup_pre_rev" / "m4_ref_cache.npz", allow_pickle=False))

    out_path = results_dir / "rev_b4_tight_neutral.json"
    if out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"  Resuming incremental cache from {out_path} (done dims: {sorted(out.get('by_dim', {}).keys())})", flush=True)
    else:
        xi_chk = np.array([0.35, 0.02, 0.062, 1.12], dtype=np.float64)
        t_chk = np.array([1.5, 2.5], dtype=np.float64)
        p_mh, s_mh, ess_mh = _multi_horizon_neutral_is(np.zeros(8), t_chk, xi_chk, d=8, n_samples=8000, dt=0.005, seed=7)
        r_ded = neutral_tight_is_b4(np.zeros(8), 1.5, xi_chk, d=8, n_samples=8000, dt=0.005, seed=99)
        z_chk = abs(p_mh[0] - r_ded["pf_is"]) / math.sqrt(s_mh[0] ** 2 + r_ded["se_is"] ** 2 + 1e-30)
        print(f"  Multi-horizon check (T=1.5): mh={p_mh[0]:.5e}+-{s_mh[0]:.2e} vs ded={r_ded['pf_is']:.5e}+-{r_ded['se_is']:.2e} (|z|={z_chk:.2f}, ESS={ess_mh:.1f}%)", flush=True)
        out = {"multi_horizon_check_z": float(z_chk), "by_dim": {}, "d8_3seed": {}, "offaxis_neutral": {}, "d8_fpft_ecdf": {}}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    dims = [4, 8, 10, 20, 50]
    for d in dims:
        if f"d{d}" in out["by_dim"] and (d != 8 or bool(out.get("d8_3seed"))):
            print(f"  Skipping cached d={d}", flush=True)
            continue
        kx = f"d{d}_q_xi"
        if kx not in m4_cache:
            print(f"  Skipping d={d} (key {kx} missing)", flush=True)
            continue
        q_xi = m4_cache[kx].astype(np.float64)
        q_x = m4_cache[f"d{d}_q_x0"].astype(np.float64)
        q_t = m4_cache[f"d{d}_q_t"].astype(np.float64)
        pf_sus_old = m4_cache[f"d{d}_q_pf"].astype(np.float64)
        inv_sqd = 1.0 / math.sqrt(d)
        s_q = np.sum(q_x, axis=1) * inv_sqd
        r2_q = np.sum((q_x - s_q[:, None] * inv_sqd) ** 2, axis=1)

        dom = CoupledChainDomain(d=d)
        pf_1d = np.empty_like(pf_sus_old)
        pf_1d_r0 = np.empty_like(pf_sus_old)
        pf_2d = np.empty_like(pf_sus_old)
        pf_nis = np.empty_like(pf_sus_old)
        se_nis = np.empty_like(pf_sus_old)
        ess_list = []

        t0 = time.perf_counter()
        key_arr = np.hstack([q_xi, q_x])
        uniq_rows, inv_r = np.unique(key_arr, axis=0, return_inverse=True)
        for ui in range(len(uniq_rows)):
            m = inv_r == ui
            xi_u = uniq_rows[ui, :4]
            x0_u = uniq_rows[ui, 4:]
            ts_u = q_t[m]
            s_u = s_q[m]
            r2_u = r2_q[m]
            p1 = solve_reduced_1d_b4(xi_u, d=d, domain=dom, ns=300, nt=600)
            p1_0 = solve_reduced_1d_b4(xi_u, d=d, domain=dom, ns=300, nt=600, r_perp2_override=0.0, include_cubic_avg=False)
            p2 = solve_reduced_2d_b4(xi_u, d=d, domain=dom, ns=80, nr=28, nt=300)
            pf_1d[m] = interp_reduced_1d_b4(p1, s_u, ts_u)
            pf_1d_r0[m] = interp_reduced_1d_b4(p1_0, s_u, ts_u)
            pf_2d[m] = interp_reduced_2d_b4(p2, s_u, r2_u, ts_u)
            p_is_u, se_is_u, ess_u = _multi_horizon_neutral_is(
                x0_u, ts_u, xi_u, d=d, n_samples=8000, dt=0.005, seed=1000 + d * 100 + ui, pde_1d=p1
            )
            pf_nis[m] = p_is_u
            se_nis[m] = se_is_u
            ess_list.append(ess_u)

        bad_rel = (pf_nis >= 1e-6) & (se_nis / np.maximum(pf_nis, 1e-30) > 0.015)
        n_refreshed = 0
        for idx_b in np.flatnonzero(bad_rel):
            r_ded = neutral_tight_is_b4(q_x[idx_b], float(q_t[idx_b]), q_xi[idx_b], d=d, n_samples=12000, dt=0.005, seed=5000 + idx_b)
            pf_nis[idx_b] = r_ded["pf_is"]
            se_nis[idx_b] = r_ded["se_is"]
            n_refreshed += 1

        valid = (pf_nis >= 1e-6) & (pf_nis <= 1.0)
        rel_se_all = se_nis[valid] / np.maximum(pf_nis[valid], 1e-30)
        noise_floor_dec = float(0.7979 * np.mean(rel_se_all) / math.log(10.0))

        m_1d = _metrics(pf_1d[valid], pf_nis[valid])
        m_1d_r0 = _metrics(pf_1d_r0[valid], pf_nis[valid])
        m_2d = _metrics(pf_2d[valid], pf_nis[valid])
        m_sus = _metrics(pf_sus_old[valid], pf_nis[valid])

        # Re-evaluate seed=42 checkpoints via exact _load_nd_model
        ckpt_specs = [
            ("LD-Full", results_dir / "checkpoints_m4" / f"d{d}_ld_full.pt", "ld", True, None),
            ("LD-M1", results_dir / "checkpoints_m4" / f"d{d}_ld_single_head.pt", "ld", True, 1),
            ("Vanilla-BKE", results_dir / "checkpoints_m4" / f"d{d}_vanilla.pt", "bke", False, None),
            ("Log-PDE-FP", results_dir / "checkpoints_fair_parity" / f"b4_d{d}_seed42_score_logpde_hardbc.pt", "score_logpde_hardbc", True, None),
            ("PirateNet-FP", results_dir / "checkpoints_fair_parity" / f"b4_d{d}_seed42_piratenet_hjb_hardbc.pt", "piratenet_hjb_hardbc", True, None),
            ("DeepOKAN-FP", results_dir / "checkpoints_fair_parity" / f"b4_d{d}_seed42_deepokan_hjb.pt", "deepokan_hjb", True, None),
            ("Amort-VarGrad", results_dir / "checkpoints_fair_parity" / f"b4_d{d}_seed42_amort_vargrad.pt", "amortized_soc", True, None),
        ]
        if d == 8:
            ckpt_specs.extend([
                ("Log-PDE-FP", results_dir / "checkpoints_fair_parity" / "b4_seed42_score_logpde_hardbc.pt", "score_logpde_hardbc", True, None),
                ("PirateNet-FP", results_dir / "checkpoints_fair_parity" / "b4_seed42_piratenet_hjb_hardbc.pt", "piratenet_hjb_hardbc", True, None),
            ])
        ckpt_metrics: dict[str, Any] = {}
        for label, ck_p, kind, hbc, nh in ckpt_specs:
            if label in ckpt_metrics or not ck_p.exists():
                continue
            mdl = _load_nd_model(ck_p, dom, cfg4, device, kind=kind, hard_bc=hbc, n_heads_override=nh)
            pred = _eval_b4_model_pf(mdl, q_xi, q_x, q_t, device)
            ckpt_metrics[label] = _metrics(pred[valid], pf_nis[valid])

        out["by_dim"][f"d{d}"] = {
            "n_valid": int(np.sum(valid)),
            "n_refreshed": n_refreshed,
            "mean_ess_pct": float(np.mean(ess_list)),
            "mean_rel_se_pct": float(100.0 * np.mean(rel_se_all)),
            "noise_floor_decades": noise_floor_dec,
            "reduced_1d_ou": m_1d,
            "reduced_1d_r0": m_1d_r0,
            "reduced_2d_sr2": m_2d,
            "old_sus_vs_neutral_is": m_sus,
            "models_vs_neutral_is": ckpt_metrics,
            "pf_neutral_is": pf_nis.tolist(),
            "se_neutral_is": se_nis.tolist(),
            "elapsed_s": float(time.perf_counter() - t0),
        }
        print(f"  d={d:2d}: n={int(np.sum(valid))} tail={m_1d['n_tail']} | relSE={100*np.mean(rel_se_all):.2f}% (floor={noise_floor_dec:.4f}) | ESS={np.mean(ess_list):.1f}% | 1D-OU={m_1d['lre_tail']:.4f} | 2D-sr2={m_2d['lre_tail']:.4f} | SuS-old={m_sus['lre_tail']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        for lbl, cm in ckpt_metrics.items():
            print(f"    {lbl:14s}: tail={cm['lre_tail']:.4f} | all={cm['lre_all']:.4f}", flush=True)

        # Full 3-seed evaluation on d=8 + two-sided Holm-adjusted Wilcoxon tests (S15)
        if d == 8:
            mt = (pf_nis >= 1e-6) & (pf_nis <= 1e-4)
            s_dirs = [
                (42, results_dir / "checkpoints_m4"),
                (142, results_dir / "multiseed" / "seed_142" / "checkpoints_m4"),
                (242, results_dir / "multiseed" / "seed_242" / "checkpoints_m4"),
            ]
            d8_specs = [
                ("ld_full", "d8_ld_full.pt", "ld", True, None),
                ("ld_warmup", "d8_ld_warmup.pt", "ld", True, None),
                ("ld_single_head", "d8_ld_single_head.pt", "ld", True, 1),
                ("vanilla_bke", "d8_vanilla.pt", "bke", False, None),
                ("mv_deeponet", "d8_mv_deeponet.pt", "mv_deeponet", True, None),
                ("rba_bke", "d8_rba_bke.pt", "rba_bke", False, None),
                ("piratenet_bke", "d8_piratenet_bke.pt", "piratenet_bke", False, None),
                ("piratenet_hjb", "d8_piratenet_hjb.pt", "piratenet_hjb", False, None),
                ("score_logpde", "d8_score_logpde.pt", "score_logpde", False, None),
                ("hjb_donis", "d8_hjb_donis.pt", "hjb_donis", False, None),
                ("ce_hjb", "d8_ce_hjb.pt", "ce_hjb", False, None),
                ("amortized_soc", "d8_amortized_soc.pt", "amortized_soc", True, None),
                ("deepokan_hjb", "d8_deepokan_hjb.pt", "deepokan_hjb", True, None),
                ("fipinns_bke", "d8_fipinns.pt", "bke", False, None),
                ("donis_bke", "d8_donis.pt", "bke", False, None),
            ]
            agg: dict[str, list[dict[str, Any]]] = {}
            lre_ld_l, lre_m1_l, lre_lp_l, lre_pn_l = [], [], [], []
            for sd, sdir in s_dirs:
                for name, fname, kind, hbc, nh in d8_specs:
                    p = sdir / fname
                    if not p.exists():
                        continue
                    mdl = _load_nd_model(p, dom, cfg4, device, kind=kind, hard_bc=hbc, n_heads_override=nh)
                    pr = _eval_b4_model_pf(mdl, q_xi, q_x, q_t, device)
                    agg.setdefault(name, []).append(_metrics(pr[valid], pf_nis[valid]))
                    la = np.abs(np.log10(np.clip(pr, 1e-12, 1.0)) - np.log10(np.clip(pf_nis, 1e-12, 1.0)))
                    if name == "ld_full":
                        lre_ld_l.append(la)
                    elif name == "ld_single_head":
                        lre_m1_l.append(la)
                # Pre-saved Fair-Parity predictions
                fp_d = np.load(results_dir / f"revision_fp_b4_seed{sd}.npz", allow_pickle=False)
                ch_d = np.load(results_dir / f"revision_fp_cheby_b4_seed{sd}.npz", allow_pickle=False)
                for k_fp, arr in [
                    ("score_logpde_hardbc_FP", fp_d["pred_score_logpde_hardbc"]),
                    ("piratenet_hjb_hardbc_FP", fp_d["pred_piratenet_hjb_hardbc"]),
                    ("cheby_deepokan_hjb_FP", ch_d["pred_cheby_deepokan_hjb"]),
                ]:
                    agg.setdefault(k_fp, []).append(_metrics(arr[valid], pf_nis[valid]))
                    la = np.abs(np.log10(np.clip(arr, 1e-12, 1.0)) - np.log10(np.clip(pf_nis, 1e-12, 1.0)))
                    if k_fp == "score_logpde_hardbc_FP":
                        lre_lp_l.append(la)
                    elif k_fp == "piratenet_hjb_hardbc_FP":
                        lre_pn_l.append(la)

            models_3s = {}
            for name, rows in agg.items():
                models_3s[name] = {
                    "lre_tail_mean": float(np.mean([r["lre_tail"] for r in rows])),
                    "lre_tail_std": float(np.std([r["lre_tail"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
                    "mre_tail_mean": float(np.mean([r["mre_tail"] for r in rows])),
                    "lre_mid_mean": float(np.mean([r["lre_mid"] for r in rows])),
                    "lre_all_mean": float(np.mean([r["lre_all"] for r in rows])),
                    "r2_log_mean": float(np.mean([r["r2_log"] for r in rows])),
                    "per_seed": rows,
                }
            # Two-sided Holm-adjusted Wilcoxon tests (query & parameter-tuple clustered)
            uniq_xi_8, inv_xi_8 = np.unique(q_xi, axis=0, return_inverse=True)
            diff_lp = np.mean(lre_lp_l, axis=0) - np.mean(lre_ld_l, axis=0)
            diff_pn = np.mean(lre_pn_l, axis=0) - np.mean(lre_ld_l, axis=0)
            diff_m1 = np.mean(lre_m1_l, axis=0) - np.mean(lre_ld_l, axis=0)
            cl_t_lp = [np.mean(diff_lp[(inv_xi_8 == u) & mt]) for u in range(len(uniq_xi_8)) if np.any((inv_xi_8 == u) & mt)]
            cl_a_lp = [np.mean(diff_lp[(inv_xi_8 == u) & valid]) for u in range(len(uniq_xi_8)) if np.any((inv_xi_8 == u) & valid)]
            cl_t_pn = [np.mean(diff_pn[(inv_xi_8 == u) & mt]) for u in range(len(uniq_xi_8)) if np.any((inv_xi_8 == u) & mt)]
            cl_t_m1 = [np.mean(diff_m1[(inv_xi_8 == u) & mt]) for u in range(len(uniq_xi_8)) if np.any((inv_xi_8 == u) & mt)]
            raw_p = {
                "ld_vs_logpde_fp_tail_q": float(wilcoxon(diff_lp[mt], alternative="two-sided").pvalue),
                "ld_vs_logpde_fp_all_q": float(wilcoxon(diff_lp[valid], alternative="two-sided").pvalue),
                "ld_vs_logpde_fp_tail_cl": float(wilcoxon(cl_t_lp, alternative="two-sided").pvalue),
                "ld_vs_logpde_fp_all_cl": float(wilcoxon(cl_a_lp, alternative="two-sided").pvalue),
                "ld_vs_piratenet_fp_tail_cl": float(wilcoxon(cl_t_pn, alternative="two-sided").pvalue),
                "ld_vs_m1_tail_cl": float(wilcoxon(cl_t_m1, alternative="two-sided").pvalue),
            }
            out["d8_3seed"] = {
                "models": models_3s,
                "wilcoxon_two_sided_raw": raw_p,
                "wilcoxon_two_sided_holm": _holm_adjust(raw_p),
            }
            print("  B4 d=8 3-seed (vs Tight Neutral IS):", flush=True)
            for k in ["ld_full", "ld_single_head", "score_logpde_hardbc_FP", "piratenet_hjb_hardbc_FP", "cheby_deepokan_hjb_FP"]:
                e = models_3s[k]
                print(f"    {k:26s}: tail={e['lre_tail_mean']:.4f}+-{e['lre_tail_std']:.4f} | all={e['lre_all_mean']:.4f} | R2={e['r2_log_mean']:.5f}", flush=True)
            print("    Holm p:", out["d8_3seed"]["wilcoxon_two_sided_holm"], flush=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [checkpoint saved] d={d} -> {out_path}", flush=True)

    # Smoothing-free IS-weighted empirical CDF FPFT on B4 d=8 (replaces hidden Gaussian KDE - S5)
    print("  Computing smoothing-free IS-weighted empirical CDF FPFT on B4 d=8...", flush=True)
    dom8 = CoupledChainDomain(d=8)
    f_xis = m4_cache["d8_fpft_xi"].astype(np.float64)
    t_ev = m4_cache["d8_fpft_t"].astype(np.float64)
    ld8 = _load_nd_model(results_dir / "checkpoints_m4" / "d8_ld_full.pt", dom8, cfg4, device, kind="ld", hard_bc=True)
    ecdf_rows = []
    for ii, xi_r in enumerate(f_xis):
        p1 = solve_reduced_1d_b4(xi_r, d=8, domain=dom8, ns=300, nt=600)
        nis = neutral_tight_is_b4(np.zeros(8), float(t_ev[-1]), xi_r, d=8, n_samples=20000, dt=0.005, domain=dom8, seed=7000 + ii, pde_1d=p1, return_hit_times=True)
        with torch.no_grad():
            xi_t = torch.from_numpy(xi_r.astype(np.float32)).unsqueeze(0).expand(len(t_ev), -1).to(device)
            x_t = torch.zeros(len(t_ev), 8, dtype=torch.float32, device=device)
            tt = torch.from_numpy(t_ev.astype(np.float32)).unsqueeze(-1).to(device)
            pf_s = ld8.predict_pf(xi_t, x_t, tt).squeeze(-1).cpu().numpy().astype(np.float64)
        # Also audit raw negative time derivative & clamped mass excess
        tt_req = torch.from_numpy(t_ev.astype(np.float32)).unsqueeze(-1).to(device).requires_grad_(True)
        v_s = ld8(xi_t, x_t, tt_req)
        dv_dt = torch.autograd.grad(v_s.sum(), tt_req)[0]
        pf_th = torch.exp(torch.clamp(-v_s / xi_t[:, 2:3], min=-28.0, max=0.0))
        f_raw = ((-dv_dt / xi_t[:, 2:3]) * pf_th).detach().squeeze(-1).cpu().numpy().astype(np.float64)
        int_plus = float(np.trapezoid(np.maximum(f_raw, 0.0), t_ev))
        dpf = max(float(pf_s[-1] - pf_s[0]), 1e-30)
        em = _weighted_ecdf_w1_ks(t_ev, pf_s, nis["hit_times"], nis["hit_weights"], 20000, dom8.t_min)
        em["neg_deriv_pct"] = float(100.0 * np.mean(f_raw < 0.0))
        em["clamp_excess_pct"] = float(100.0 * abs(int_plus - dpf) / dpf)
        em["pre_tmin_pct"] = float(100.0 * pf_s[0] / max(pf_s[-1], 1e-30))
        em["xi"] = xi_r.tolist()
        ecdf_rows.append(em)
    out["d8_fpft_ecdf"] = {
        "n_curves": len(ecdf_rows),
        "w1_mean": float(np.nanmean([r["w1"] for r in ecdf_rows])),
        "ks_mean": float(np.nanmean([r["ks"] for r in ecdf_rows])),
        "unnorm_mass_err_pct": float(100.0 * np.nanmean([r["unnorm_mass_err"] for r in ecdf_rows])),
        "neg_deriv_pct": float(np.mean([r["neg_deriv_pct"] for r in ecdf_rows])),
        "clamp_excess_pct": float(np.mean([r["clamp_excess_pct"] for r in ecdf_rows])),
        "pre_tmin_pct": float(np.mean([r["pre_tmin_pct"] for r in ecdf_rows])),
        "rows": ecdf_rows,
    }
    print(f"  B4 d=8 eCDF FPFT: W1={out['d8_fpft_ecdf']['w1_mean']:.4f} KS={out['d8_fpft_ecdf']['ks_mean']:.4f} unnorm_err={out['d8_fpft_ecdf']['unnorm_mass_err_pct']:.2f}% neg={out['d8_fpft_ecdf']['neg_deriv_pct']:.2f}%", flush=True)

    # Off-axis audit (neutral proposal, zero self-proposal blindness)
    print("  Running neutral off-axis B4 audits (r_perp^2 in {0.25, 1.0, 2.25})...", flush=True)
    for d in [8, 20, 50]:
        dom = CoupledChainDomain(d=d)
        e_perp = np.zeros(d, dtype=np.float64)
        e_perp[0] = 1.0 / math.sqrt(2.0)
        e_perp[1] = -1.0 / math.sqrt(2.0)
        cases = []
        xi_oa = np.array([0.35, 0.04, 0.062, 1.12], dtype=np.float64)
        p1 = solve_reduced_1d_b4(xi_oa, d=d, domain=dom, ns=300, nt=600)
        for r2_val in [0.25, 1.0, 2.25]:
            x0 = math.sqrt(r2_val) * e_perp
            pf_1d_v = float(interp_reduced_1d_b4(p1, np.array([0.0]), np.array([dom.t_max]))[0])
            nis = neutral_tight_is_b4(x0, dom.t_max, xi_oa, d=d, n_samples=16000, dt=0.005, domain=dom, seed=800 + d + int(10 * r2_val), pde_1d=p1)
            cases.append({
                "r_perp2": r2_val,
                "pf_neutral_is": nis["pf_is"],
                "se_neutral_is": nis["se_is"],
                "rel_se_pct": 100.0 * nis["rel_se"],
                "ess_pct": nis["ess_pct"],
                "pf_1d_ou": pf_1d_v,
                "lre_1d_ou": abs(math.log10(max(pf_1d_v, 1e-30)) - math.log10(max(nis["pf_is"], 1e-30))),
                "pos_exit_frac": nis["pos_exit_frac"],
            })
        out["offaxis_neutral"][f"d{d}"] = cases
        print(f"    off-axis d={d:2d}: ESS={[round(c['ess_pct'],1) for c in cases]} | relSE%={[round(c['rel_se_pct'],2) for c in cases]} | 1D-OU LRE={[round(c['lre_1d_ou'],4) for c in cases]}", flush=True)

    (results_dir / "rev_b4_tight_neutral.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Saved results/rev_b4_tight_neutral.json", flush=True)
    return out


def run_stde_and_diagnostics(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n================ STDE SPLIT/PROBE/MEMORY & PATHWISE & FPFT AUDIT ================", flush=True)
    diag: dict[str, Any] = {}
    cfg4 = load_config("configs/cpu_m4.yaml")

    # 1. STDE probe count, split vs unsplit, & peak memory vs d
    stde_rows = []
    for d in [4, 8, 10, 20, 50]:
        dom = CoupledChainDomain(d=d)
        mdl = LDPI_DeepONetND(
            dom,
            branch_hidden_dims=list(cfg4["model"]["pirate_branch_hidden_dims"]),
            trunk_hidden_dims=[int(cfg4["model"]["pirate_trunk_width"])] * 2,
            latent_dim_r=int(cfg4["model"]["latent_dim_r"]),
            hard_boundary_ansatz=True,
            use_gated_mlp=True,
            n_heads=4,
            use_pirate_trunk=True,
            pirate_rff_sigma=float(cfg4["model"]["pirate_rff_sigma"]),
            pirate_n_lin=int(cfg4["model"].get("pirate_n_lin", 44)),
        ).to(device)
        n_pts = 256
        xi = torch.tensor([[0.35, 0.04, 0.065, 1.12]], device=device).expand(n_pts, 4)
        x = torch.randn(n_pts, d, device=device) * 0.25
        t = torch.rand(n_pts, 1, device=device) * 1.5 + 0.3
        b_out = mdl.branch(torch.zeros(n_pts, 4, device=device))

        for k_mode, n_p, split in [
            ("exact_jet", 0, False),
            ("K1", 1, False),
            ("K2_split", 2, True),
            ("K4_split", 4, True),
            ("K8_unsplit", 8, False),
            ("K8_split", 8, True),
            ("K16_split", 16, True),
        ]:
            if k_mode == "exact_jet" and d > 20:
                continue
            times_ms = []
            tracemalloc.start()
            for rep in range(4):
                t0 = time.perf_counter()
                mdl.zero_grad(set_to_none=True)
                b_rep = mdl.branch(torch.zeros(n_pts, 4, device=device))
                if k_mode == "exact_jet":
                    v, vt, gamma, _, gvm, vtm, trm, _, _ = mdl.forward_multihead_stde_jet_with_branch(b_rep, xi, x, t, trace_mode="exact", n_probes=d)
                else:
                    v, vt, gamma, _, gvm, vtm, trm, tam, tbm = mdl.forward_multihead_stde_jet_with_branch(b_rep, xi, x, t, trace_mode="stde", n_probes=n_p)
                f = drift_nd_torch(x, xi, dom)
                sig = mdl.sigma_mat.to(device=x.device, dtype=x.dtype)
                quad = 0.5 * torch.sum(torch.matmul(gvm, sig) ** 2, dim=-1)
                adv = -vtm + torch.sum(f.unsqueeze(1) * gvm, dim=-1) - quad
                adv_c = torch.sum(gamma * adv, dim=-1, keepdim=True)
                if split and k_mode != "exact_jet":
                    ra = adv_c + 0.5 * xi[:, 2:3] * torch.sum(gamma * tam, dim=-1, keepdim=True)
                    rb = adv_c + 0.5 * xi[:, 2:3] * torch.sum(gamma * tbm, dim=-1, keepdim=True)
                    loss = (ra * rb).mean()
                else:
                    rc = adv_c + 0.5 * xi[:, 2:3] * torch.sum(gamma * trm, dim=-1, keepdim=True)
                    loss = (rc ** 2).mean()
                loss.backward()
                if rep > 0:
                    times_ms.append(1000.0 * (time.perf_counter() - t0))
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            stde_rows.append({"d": d, "mode": k_mode, "ms_median": float(np.median(times_ms)), "peak_py_mb": float(peak_b / 1e6)})
    diag["stde_scaling_and_mem"] = stde_rows
    print("  STDE d=50:", [(r["mode"], round(r["ms_median"], 1), round(r["peak_py_mb"], 2)) for r in stde_rows if r["d"] == 50], flush=True)

    # 2. Pathwise 3-term canary checks + adaptive Mode A/B rule
    pw_can = run_three_canary_checks_mathcheck(seed=42)
    diag["pathwise_canaries"] = pw_can
    diag["adaptive_cert_demo"] = {
        k: {
            "width_decades": v["bound_B_width_decades"],
            "self_certified_at_0p10_dec": adaptive_self_certify_decision(v["bound_B_lb"], v["bound_B_ub"], tau_nats=0.10 * math.log(10.0)),
        }
        for k, v in pw_can.items()
    }

    # 3. FPFT Density Diagnostics on B1, B2, B3 via build_m{1,2,3}_models
    fpft_audit: dict[str, Any] = {}
    specs = [
        ("B1", "backup_pre_rev/m1_ref_cache.npz", "configs/cpu_m1.yaml", "results/checkpoints", _b1_domain, build_m1_models),
        ("B2", "rev_m2_ref_cache.npz", "configs/cpu_m2.yaml", "results/checkpoints_m2", _b2_domain, build_m2_models),
        ("B3", "rev_m3_ref_cache.npz", "configs/cpu_m3.yaml", "results/checkpoints_m3", _b3_domain, build_m3_models),
    ]
    for b_tag, cache_name, cfg_p, ck_dir, dom_fn, bld_fn in specs:
        c_path = results_dir / cache_name
        if not c_path.exists():
            print(f"  Skipping FPFT {b_tag} ({c_path} not ready yet)", flush=True)
            continue
        cache = dict(np.load(c_path, allow_pickle=False))
        cfg_b = load_config(cfg_p)
        dom_b = dom_fn(cfg_b)
        mdl = bld_fn(cfg_b, dom_b, device, Path(ck_dir))["ld_full"].to(device).eval()
        f_xis = cache["fpft_xi"]
        t_ev = cache["fpft_t"]
        t_ev_t = torch.from_numpy(t_ev.astype(np.float32)).to(device)
        if b_tag == "B1":
            x0_arr = np.array([-1.0], dtype=np.float32)
        else:
            x0_arr = np.array([0.0, 0.0], dtype=np.float32)

        neg_fracs, excess_rel, pre_tmin_frac, peak_errs, unnorm_mass_errs = [], [], [], [], []
        for ii, xi_row in enumerate(f_xis):
            if b_tag == "B1" and "fpft_x0" in cache:
                x0_arr = np.array([float(cache["fpft_x0"][ii])], dtype=np.float32)
            xi_t = torch.from_numpy(xi_row.astype(np.float32)).unsqueeze(0).expand(len(t_ev), -1).to(device)
            x_t = torch.from_numpy(x0_arr).unsqueeze(0).expand(len(t_ev), -1).to(device)
            tt = t_ev_t.unsqueeze(-1).clone().requires_grad_(True)
            v = mdl(xi_t, x_t, tt)
            dv_dt = torch.autograd.grad(v.sum(), tt)[0]
            pf = torch.exp(torch.clamp(-v / torch.clamp(xi_t[:, 2:3], min=1e-6), min=-28.0, max=0.0))
            f_raw = ((-dv_dt / torch.clamp(xi_t[:, 2:3], min=1e-6)) * pf).detach().squeeze(-1).cpu().numpy().astype(np.float64)
            pf_np = pf.detach().squeeze(-1).cpu().numpy().astype(np.float64)
            neg_fracs.append(float(np.mean(f_raw < 0.0)))
            int_plus = float(np.trapezoid(np.maximum(f_raw, 0.0), t_ev))
            d_pf = max(float(pf_np[-1] - pf_np[0]), 1e-30)
            excess_rel.append(abs(int_plus - d_pf) / d_pf)
            pre_tmin_frac.append(float(pf_np[0] / max(pf_np[-1], 1e-30)))
            ref_pdf = cache["fpft_pdfs"][ii].astype(np.float64)
            mass_ref = float(np.trapezoid(ref_pdf, t_ev))
            if mass_ref > 1e-12:
                unnorm_mass_errs.append(abs(int_plus - mass_ref) / mass_ref)
            peak_errs.append(abs(float(t_ev[np.argmax(np.maximum(f_raw, 0.0))]) - float(t_ev[np.argmax(ref_pdf)])))
        fpft_audit[b_tag] = {
            "n_curves": int(len(f_xis)),
            "neg_raw_deriv_pct": float(100.0 * np.mean(neg_fracs)),
            "neg_raw_deriv_max_pct": float(100.0 * np.max(neg_fracs)),
            "clamped_mass_excess_pct": float(100.0 * np.mean(excess_rel)),
            "unnorm_mass_err_pct": float(100.0 * np.mean(unnorm_mass_errs)) if unnorm_mass_errs else float("nan"),
            "pre_tmin_mass_pct": float(100.0 * np.mean(pre_tmin_frac)),
            "peak_timing_mae": float(np.mean(peak_errs)),
        }
        print(f"  FPFT {b_tag}: neg_deriv={fpft_audit[b_tag]['neg_raw_deriv_pct']:.2f}%, clamp_excess={fpft_audit[b_tag]['clamped_mass_excess_pct']:.2f}%, unnorm_mass_err={fpft_audit[b_tag]['unnorm_mass_err_pct']:.2f}%, pre_tmin={fpft_audit[b_tag]['pre_tmin_mass_pct']:.2f}%, peak_MAE={fpft_audit[b_tag]['peak_timing_mae']:.3f}", flush=True)
    diag["fpft_density_audit"] = fpft_audit

    (results_dir / "rev_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("  Saved results/rev_diagnostics.json", flush=True)
    return diag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "b4", "diag"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    set_seed(42)
    results_dir = Path("results")
    device = torch.device("cpu")
    if args.part in ("all", "b4"):
        run_b4_neutral_and_reduced(results_dir, device)
    if args.part in ("all", "diag"):
        run_stde_and_diagnostics(results_dir, device)


if __name__ == "__main__":
    main()
