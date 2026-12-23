"""Revision audit experiments for Group B (Gobet B1/B2, B4 off-axis, fair-parity baselines)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_milestone1 import (
    _build_models_for_eval as build_m1_models,
    train_one_model as train_m1_one,
)
from experiments.run_milestone2 import (
    _build_models_for_eval_2d as build_m2_models,
    train_one_model_2d as train_m2_one,
)
from experiments.run_milestone3 import (
    _build_models_for_eval_rul as build_m3_models,
    train_one_model_rul_2d as train_m3_one,
)
from experiments.run_milestone4 import (
    _domain_from_cfg as domain_m4_from_cfg,
    _load_nd_model,
    train_operator_nd as train_m4_one,
)
from src.frontier_baselines import (
    train_deepokan_hjb,
    train_piratenet_hjb_hardbc,
    train_score_logpde_hardbc,
)
from src.metrics import compute_fpft_metrics, compute_tail_metrics
from src.models import LDPI_DeepONet, normalize_params
from src.models_2d import LDPI_DeepONet2D, normalize_params_2d
from src.models_nd import LDPI_DeepONetND, normalize_params_nd
from src.models_rul_2d import normalize_params_rul_2d
from src.physics import DoubleWellDomain, girsanov_is_1d, subset_simulation_1d
from src.physics_2d import Duffing2DDomain, girsanov_is_2d, subset_simulation_2d
from src.physics_nd import CoupledChainDomain, girsanov_is_nd, subset_simulation_nd
from src.physics_rul_2d import RUL2DDomain, girsanov_is_rul_2d, subset_simulation_rul_2d
from src.utils import load_config, set_seed


def _b1_domain(cfg: dict[str, Any]) -> DoubleWellDomain:
    p = cfg["problem"]
    return DoubleWellDomain(
        x_left=float(p["safe_domain_D"][0]),
        t_min=float(p["domain_t"][0]),
        t_max=float(p["domain_t"][1]),
        alpha_range=tuple(float(v) for v in p["barrier_scale_range"]),
        eps_range=tuple(float(v) for v in p["noise_eps_range"]),
    )


def _b2_domain(cfg: dict[str, Any]) -> Duffing2DDomain:
    p = cfg["problem"]
    return Duffing2DDomain(
        zeta_range=tuple(float(v) for v in p["zeta_range"]),
        beta_range=tuple(float(v) for v in p["beta_range"]),
        eps_range=tuple(float(v) for v in p["noise_eps_range"]),
        r_range=tuple(float(v) for v in p["radius_range"]),
        mu=float(p["mu"]),
        t_min=float(p["domain_t"][0]),
        t_max=float(p["domain_t"][1]),
    )


def _run_gobet_b1(device: torch.device) -> dict[str, Any]:
    cfg = load_config(str(ROOT / "configs/cpu_m1.yaml"))
    domain = _b1_domain(cfg)
    m1_json = json.loads((ROOT / "results/milestone1_metrics.json").read_text(encoding="utf-8"))
    models = build_m1_models(cfg, domain, device, ROOT / "results/checkpoints")
    ld_full = models["ld_full"]
    assert isinstance(ld_full, LDPI_DeepONet)

    n_is = int(cfg["evaluation"]["is_verification_samples"])
    dt_ref = float(cfg["evaluation"]["dt_reference"])
    seed = int(cfg["seed"])

    cases = []
    for i, row in enumerate(m1_json["evaluation"]["rare_is_cases"]):
        rxi = tuple(float(v) for v in row["xi"])
        pf_pde = float(row["pf_pde"])

        def make_grad_fn(xi_cur: tuple[float, float, float, float]):
            def grad_fn(xx: np.ndarray, tt: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    xi_u = torch.tensor([xi_cur], dtype=torch.float32, device=device)
                    b_u = ld_full.branch(normalize_params(xi_u)).expand(xx.size, -1)
                    flat_x = torch.tensor(xx.ravel()[:, None], dtype=torch.float32, device=device)
                    flat_t = torch.tensor(tt.ravel()[:, None], dtype=torch.float32, device=device)
                    flat_xi = xi_u.expand(xx.size, -1)
                    _, dv, _, _ = ld_full.forward_jet_with_branch(b_u, flat_xi, flat_x, flat_t)
                    return dv.cpu().numpy().reshape(xx.shape).astype(np.float64)

            return grad_fn

        grad_fn = make_grad_fn(rxi)
        t0 = time.perf_counter()
        res_gobet = girsanov_is_1d(
            -1.0, domain.t_max, rxi, grad_fn,
            n_samples=n_is, dt=dt_ref, x_left=domain.x_left, t_min=domain.t_min,
            seed=seed + 200 + i, continuity_correction=True,
        )
        t_is = time.perf_counter() - t0
        cmc_var = pf_pde * (1.0 - pf_pde)
        vrf = float(cmc_var / max(float(res_gobet["var_is"]), 1e-30))
        z_old = (float(row["pf_is"]) - pf_pde) / max(float(row["se_is"]), 1e-30)
        z_new = (float(res_gobet["pf_is"]) - pf_pde) / max(float(res_gobet["se_is"]), 1e-30)
        cases.append({
            "xi": list(rxi),
            "pf_pde": pf_pde,
            "pf_sus": float(row["pf_sus"]),
            "se_sus": float(row["se_sus"]),
            "pf_is_no_gobet": float(row["pf_is"]),
            "se_is_no_gobet": float(row["se_is"]),
            "z_no_gobet": z_old,
            "pf_is_gobet": float(res_gobet["pf_is"]),
            "se_is_gobet": float(res_gobet["se_is"]),
            "z_gobet": z_new,
            "covered_95_no_gobet": bool(abs(z_old) <= 1.96),
            "covered_95_gobet": bool(abs(z_new) <= 1.96),
            "vrf_gobet": vrf,
            "ess_pct_gobet": float(res_gobet["ess_pct"]),
            "hit_rate_tilted_gobet": float(res_gobet["hit_rate_tilted"]),
            "is_time_s": t_is,
        })

    cov_old = sum(1 for c in cases if c["covered_95_no_gobet"])
    cov_new = sum(1 for c in cases if c["covered_95_gobet"])
    return {
        "benchmark": "b1",
        "dt": dt_ref,
        "n_is": n_is,
        "cases": cases,
        "coverage_no_gobet": f"{cov_old}/{len(cases)}",
        "coverage_gobet": f"{cov_new}/{len(cases)}",
        "mean_abs_z_no_gobet": float(np.mean([abs(c["z_no_gobet"]) for c in cases])),
        "mean_abs_z_gobet": float(np.mean([abs(c["z_gobet"]) for c in cases])),
        "mean_signed_rel_bias_no_gobet_pct": float(100.0 * np.mean([(c["pf_is_no_gobet"] - c["pf_pde"]) / max(c["pf_pde"], 1e-30) for c in cases])),
        "mean_signed_rel_bias_gobet_pct": float(100.0 * np.mean([(c["pf_is_gobet"] - c["pf_pde"]) / max(c["pf_pde"], 1e-30) for c in cases])),
        "vrf_median_gobet": float(np.median([c["vrf_gobet"] for c in cases])),
        "ess_mean_gobet": float(np.mean([c["ess_pct_gobet"] for c in cases])),
    }


def _run_gobet_b2(device: torch.device) -> dict[str, Any]:
    cfg = load_config(str(ROOT / "configs/cpu_m2.yaml"))
    domain = _b2_domain(cfg)
    m2_json = json.loads((ROOT / "results/milestone2_metrics.json").read_text(encoding="utf-8"))
    models = build_m2_models(cfg, domain, device, ROOT / "results/checkpoints_m2")
    ld_full = models["ld_full"]
    assert isinstance(ld_full, LDPI_DeepONet2D)

    n_is = int(cfg["evaluation"]["is_verification_samples"])
    dt_ref = float(cfg["evaluation"]["dt_reference"])
    seed = int(cfg["seed"])

    def eval_dt(dt_val: float) -> list[dict[str, Any]]:
        out = []
        for i, row in enumerate(m2_json["evaluation"]["rare_is_cases"]):
            rxi = tuple(float(v) for v in row["xi"])
            pf_pde = float(row["pf_pde"])

            def make_grad_x2_fn(xi_cur: tuple[float, float, float, float]):
                def grad_fn(xx1: np.ndarray, xx2: np.ndarray, tt: np.ndarray) -> np.ndarray:
                    with torch.no_grad():
                        xi_u = torch.tensor([xi_cur], dtype=torch.float32, device=device)
                        b_u = ld_full.branch(normalize_params_2d(xi_u)).expand(xx1.size, -1)
                        x_flat = np.stack([xx1.ravel(), xx2.ravel()], axis=-1).astype(np.float32)
                        t_flat = tt.ravel()[:, None].astype(np.float32)
                        _, _, dv2, _, _ = ld_full.forward_jet_with_branch(
                            b_u, xi_u.expand(xx1.size, -1),
                            torch.from_numpy(x_flat).to(device),
                            torch.from_numpy(t_flat).to(device),
                        )
                        return dv2.cpu().numpy().reshape(xx1.shape).astype(np.float64)

                return grad_fn

            t0 = time.perf_counter()
            res_g = girsanov_is_2d(
                (0.0, 0.0), domain.t_max, rxi, make_grad_x2_fn(rxi),
                n_samples=n_is, dt=dt_val, mu=domain.mu, t_min=domain.t_min,
                seed=seed + 300 + i, continuity_correction=True,
            )
            t_is = time.perf_counter() - t0
            cmc_var = pf_pde * (1.0 - pf_pde)
            vrf = float(cmc_var / max(float(res_g["var_is"]), 1e-30))
            z_old = (float(row["pf_is"]) - pf_pde) / max(float(row["se_is"]), 1e-30)
            z_new = (float(res_g["pf_is"]) - pf_pde) / max(float(res_g["se_is"]), 1e-30)
            out.append({
                "xi": list(rxi),
                "pf_pde": pf_pde,
                "pf_sus": float(row["pf_sus"]),
                "se_sus": float(row["se_sus"]),
                "pf_is_no_gobet": float(row["pf_is"]),
                "se_is_no_gobet": float(row["se_is"]),
                "z_no_gobet": z_old,
                "pf_is_gobet": float(res_g["pf_is"]),
                "se_is_gobet": float(res_g["se_is"]),
                "z_gobet": z_new,
                "covered_95_no_gobet": bool(abs(z_old) <= 1.96),
                "covered_95_gobet": bool(abs(z_new) <= 1.96),
                "vrf_gobet": vrf,
                "ess_pct_gobet": float(res_g["ess_pct"]),
                "hit_rate_tilted_gobet": float(res_g["hit_rate_tilted"]),
                "is_time_s": t_is,
            })
        return out

    cases_dt005 = eval_dt(dt_ref)
    max_z = max(abs(c["z_gobet"]) for c in cases_dt005)
    summary: dict[str, Any] = {
        "benchmark": "b2",
        "dt": dt_ref,
        "n_is": n_is,
        "cases": cases_dt005,
        "coverage_no_gobet": f"{sum(1 for c in cases_dt005 if c['covered_95_no_gobet'])}/{len(cases_dt005)}",
        "coverage_gobet": f"{sum(1 for c in cases_dt005 if c['covered_95_gobet'])}/{len(cases_dt005)}",
        "mean_abs_z_no_gobet": float(np.mean([abs(c["z_no_gobet"]) for c in cases_dt005])),
        "mean_abs_z_gobet": float(np.mean([abs(c["z_gobet"]) for c in cases_dt005])),
        "mean_signed_rel_bias_no_gobet_pct": float(100.0 * np.mean([(c["pf_is_no_gobet"] - c["pf_pde"]) / max(c["pf_pde"], 1e-30) for c in cases_dt005])),
        "mean_signed_rel_bias_gobet_pct": float(100.0 * np.mean([(c["pf_is_gobet"] - c["pf_pde"]) / max(c["pf_pde"], 1e-30) for c in cases_dt005])),
        "vrf_median_gobet": float(np.median([c["vrf_gobet"] for c in cases_dt005])),
        "ess_mean_gobet": float(np.mean([c["ess_pct_gobet"] for c in cases_dt005])),
    }
    if max_z > 2.5:
        cases_dt0025 = eval_dt(0.0025)
        summary["dt_halved_check"] = {
            "dt": 0.0025,
            "cases": cases_dt0025,
            "coverage_gobet": f"{sum(1 for c in cases_dt0025 if c['covered_95_gobet'])}/{len(cases_dt0025)}",
            "mean_abs_z_gobet": float(np.mean([abs(c["z_gobet"]) for c in cases_dt0025])),
            "mean_signed_rel_bias_gobet_pct": float(100.0 * np.mean([(c["pf_is_gobet"] - c["pf_pde"]) / max(c["pf_pde"], 1e-30) for c in cases_dt0025])),
            "vrf_median_gobet": float(np.median([c["vrf_gobet"] for c in cases_dt0025])),
            "ess_mean_gobet": float(np.mean([c["ess_pct_gobet"] for c in cases_dt0025])),
        }
    cases_dt001 = eval_dt(0.001)
    summary["dt_001_check"] = {
        "dt": 0.001,
        "cases": cases_dt001,
        "coverage_gobet": f"{sum(1 for c in cases_dt001 if c['covered_95_gobet'])}/{len(cases_dt001)}",
        "mean_abs_z_gobet": float(np.mean([abs(c["z_gobet"]) for c in cases_dt001])),
        "mean_signed_rel_bias_gobet_pct": float(100.0 * np.mean([(c["pf_is_gobet"] - c["pf_pde"]) / max(c["pf_pde"], 1e-30) for c in cases_dt001])),
        "vrf_median_gobet": float(np.median([c["vrf_gobet"] for c in cases_dt001])),
        "ess_mean_gobet": float(np.mean([c["ess_pct_gobet"] for c in cases_dt001])),
    }
    return summary


def task_gobet(device: torch.device) -> None:
    res = {"b1": _run_gobet_b1(device), "b2": _run_gobet_b2(device)}
    out_path = ROOT / "results/revision_gobet_b1b2.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    for bk in ("b1", "b2"):
        r = res[bk]
        print(
            f"[{bk.upper()} dt={r['dt']}] cov: {r['coverage_no_gobet']} -> {r['coverage_gobet']} | "
            f"mean|z|: {r['mean_abs_z_no_gobet']:.2f} -> {r['mean_abs_z_gobet']:.2f} | "
            f"bias: {r['mean_signed_rel_bias_no_gobet_pct']:+.2f}% -> {r['mean_signed_rel_bias_gobet_pct']:+.2f}% | "
            f"VRF_med={r['vrf_median_gobet']:.3e} | ESS={r['ess_mean_gobet']:.2f}%"
        )
        if "dt_halved_check" in r:
            rh = r["dt_halved_check"]
            print(
                f"[{bk.upper()} dt={rh['dt']}] cov: {rh['coverage_gobet']} | "
                f"mean|z|={rh['mean_abs_z_gobet']:.2f} | bias={rh['mean_signed_rel_bias_gobet_pct']:+.2f}% | "
                f"VRF_med={rh['vrf_median_gobet']:.3e} | ESS={rh['ess_mean_gobet']:.2f}%"
            )
        if "dt_001_check" in r:
            r1 = r["dt_001_check"]
            print(
                f"[{bk.upper()} dt={r1['dt']}] cov: {r1['coverage_gobet']} | "
                f"mean|z|={r1['mean_abs_z_gobet']:.2f} | bias={r1['mean_signed_rel_bias_gobet_pct']:+.2f}% | "
                f"VRF_med={r1['vrf_median_gobet']:.3e} | ESS={r1['ess_mean_gobet']:.2f}%"
            )


def _make_nd_grad_fn(model: LDPI_DeepONetND, xi_cur: tuple[float, float, float, float], device: torch.device):
    xi_u = torch.tensor([xi_cur], dtype=torch.float32, device=device)
    with torch.no_grad():
        b_u = model.branch(normalize_params_nd(xi_u))

    def grad_fn(xa: np.ndarray, t_rem: float) -> np.ndarray:
        n = xa.shape[0]
        x_t = torch.tensor(xa, dtype=torch.float32, device=device)
        t_t = torch.full((n, 1), float(t_rem), dtype=torch.float32, device=device)
        _, gv = model.grad_v_with_branch(b_u.expand(n, -1), xi_u.expand(n, -1), x_t, t_t)
        return gv.detach().cpu().numpy().astype(np.float64)

    return grad_fn


def task_b4_offaxis(device: torch.device) -> None:
    cfg = load_config(str(ROOT / "configs/cpu_m4.yaml"))
    ref_cache = np.load(ROOT / "results/m4_ref_cache.npz", allow_pickle=True)
    dt_conv = 0.005

    # 0) B4 d=8 time-step convergence audit on the 4 canonical rare IS cases
    dom8 = domain_m4_from_cfg(cfg, d=8)
    ckpt_dir = ROOT / "results/checkpoints_m4"
    fp_dir = ROOT / "results/checkpoints_fair_parity"
    ld8 = _load_nd_model(ckpt_dir / "d8_ld_full.pt", dom8, cfg, device, kind="ld", hard_bc=True)
    assert isinstance(ld8, LDPI_DeepONetND)
    m4_json = json.loads((ROOT / "results/milestone4_metrics.json").read_text(encoding="utf-8"))
    dt_conv_cases = []
    for i, rc in enumerate(m4_json["evaluation"]["d8_rare_is_cases"][:4]):
        xi_t = tuple(float(v) for v in rc["xi"])
        x0 = np.zeros(8, dtype=np.float64)
        grad_fn = _make_nd_grad_fn(ld8, xi_t, device)
        row_dt: dict[str, Any] = {"xi": list(xi_t), "t": dom8.t_max, "by_dt": {}}
        for dt_v in (0.02, 0.01, 0.005):
            r_is = girsanov_is_nd(
                x0, dom8.t_max, xi_t, grad_fn, n_samples=4000, dt=dt_v,
                domain=dom8, seed=31000 + 100 * i + int(round(1000 * dt_v)),
                continuity_correction=True,
            )
            pf_v = float(r_is["pf_is"])
            se_v = float(r_is["se_is"])
            row_dt["by_dt"][f"{dt_v:.3f}"] = {
                "pf_is": pf_v,
                "se_is": se_v,
                "rel_se_pct": 100.0 * se_v / max(pf_v, 1e-30),
                "ess_pct": float(r_is["ess_pct"]),
            }
        pf_005 = row_dt["by_dt"]["0.005"]["pf_is"]
        row_dt["rel_diff_020_vs_005_pct"] = 100.0 * (row_dt["by_dt"]["0.020"]["pf_is"] - pf_005) / max(pf_005, 1e-30)
        row_dt["rel_diff_010_vs_005_pct"] = 100.0 * (row_dt["by_dt"]["0.010"]["pf_is"] - pf_005) / max(pf_005, 1e-30)
        dt_conv_cases.append(row_dt)
    dt_convergence = {
        "n_cases": len(dt_conv_cases),
        "n_is": 4000,
        "mean_rel_diff_020_vs_005_pct": float(np.mean([c["rel_diff_020_vs_005_pct"] for c in dt_conv_cases])),
        "mean_rel_diff_010_vs_005_pct": float(np.mean([c["rel_diff_010_vs_005_pct"] for c in dt_conv_cases])),
        "cases": dt_conv_cases,
    }
    print(
        f"[B4 dt-conv] 0.020 vs 0.005: {dt_convergence['mean_rel_diff_020_vs_005_pct']:+.2f}% | "
        f"0.010 vs 0.005: {dt_convergence['mean_rel_diff_010_vs_005_pct']:+.2f}%",
        flush=True,
    )

    # 1) Off-axis generalization on d in {8, 20, 50} at converged dt = 0.005
    offaxis_results: dict[str, Any] = {}
    rng = np.random.default_rng(20261218)

    for d in (8, 20, 50):
        dom = domain_m4_from_cfg(cfg, d=d)
        ld_full = _load_nd_model(ckpt_dir / f"d{d}_ld_full.pt", dom, cfg, device, kind="ld", hard_bc=True)
        assert isinstance(ld_full, LDPI_DeepONetND)

        extras: dict[str, torch.nn.Module] = {}
        if d == 8:
            fp_sc_path = fp_dir / "b4_seed42_score_logpde_hardbc.pt"
            fp_ph_path = fp_dir / "b4_seed42_piratenet_hjb_hardbc.pt"
            if fp_sc_path.exists():
                extras["Unscaled Log-PDE (Hard-BC, FP)"] = _load_nd_model(
                    fp_sc_path, dom, cfg, device, kind="score_logpde_hardbc", hard_bc=True
                )
            if fp_ph_path.exists():
                extras["PirateNet-HJB (Hard-BC, FP)"] = _load_nd_model(
                    fp_ph_path, dom, cfg, device, kind="piratenet_hjb_hardbc", hard_bc=True
                )
            extras["Unscaled Log-PDE (Hard-BC, Pool)"] = _load_nd_model(
                ckpt_dir / "d8_score_logpde_hardbc.pt", dom, cfg, device, kind="score_logpde_hardbc", hard_bc=True
            )
            extras["PirateNet-HJB (Hard-BC, Pool)"] = _load_nd_model(
                ckpt_dir / "d8_piratenet_hjb_hardbc.pt", dom, cfg, device, kind="piratenet_hjb_hardbc", hard_bc=True
            )

        u1 = np.full(d, 1.0 / math.sqrt(d), dtype=np.float64)
        probes: list[dict[str, Any]] = []
        r_perps = [0.5, 1.0, 1.5]
        xi_pool = [
            (0.25, 0.05, 0.085, 1.12),
            (0.35, 0.10, 0.068, 1.10),
            (0.45, 0.14, 0.058, 1.08),
            (0.30, 0.00, 0.075, 1.14),
        ]
        s_fracs = [0.0, 0.20, -0.15, 0.30]
        t_vals = [2.5, 2.5, 2.2, 2.5]

        for j, r_perp in enumerate(r_perps):
            for k_idx, (xi_t, s_frac, t_val) in enumerate(zip(xi_pool, s_fracs, t_vals)):
                raw = rng.standard_normal(d)
                raw = raw - np.dot(raw, u1) * u1
                raw = raw / np.linalg.norm(raw)
                s0 = s_frac * xi_t[3]
                x0 = s0 * u1 + r_perp * raw
                r_perp_sq = float(np.sum((x0 - np.dot(x0, u1) * u1) ** 2))

                grad_fn = _make_nd_grad_fn(ld_full, xi_t, device)
                is_res = girsanov_is_nd(
                    x0, t_val, xi_t, grad_fn, n_samples=8000, dt=dt_conv,
                    domain=dom, seed=9000 + 100 * d + 10 * j + k_idx, continuity_correction=True,
                )
                pf_ref = float(is_res["pf_is"])
                se_ref = float(is_res["se_is"])
                rel_se = se_ref / max(pf_ref, 1e-30)
                if rel_se > 0.015 and pf_ref > 0.0:
                    is_res = girsanov_is_nd(
                        x0, t_val, xi_t, grad_fn, n_samples=16000, dt=dt_conv,
                        domain=dom, seed=19000 + 100 * d + 10 * j + k_idx, continuity_correction=True,
                    )
                    pf_ref = float(is_res["pf_is"])
                    se_ref = float(is_res["se_is"])
                    rel_se = se_ref / max(pf_ref, 1e-30)

                xi_t_th = torch.tensor([xi_t], dtype=torch.float32, device=device)
                x0_th = torch.tensor([x0], dtype=torch.float32, device=device)
                t_th = torch.tensor([[t_val]], dtype=torch.float32, device=device)
                with torch.no_grad():
                    pf_ld = float(ld_full.predict_pf(xi_t_th, x0_th, t_th).item())
                    extra_pfs = {
                        name: float(mod.predict_pf(xi_t_th, x0_th, t_th).item())
                        for name, mod in extras.items()
                    }
                probes.append({
                    "xi": list(xi_t),
                    "s0": float(s0),
                    "r_perp": float(r_perp),
                    "r_perp_sq": r_perp_sq,
                    "t": float(t_val),
                    "pf_is_ref": pf_ref,
                    "se_is_ref": se_ref,
                    "rel_se_ref": float(rel_se),
                    "ess_pct": float(is_res["ess_pct"]),
                    "pf_ld_full": pf_ld,
                    "extra_pfs": extra_pfs,
                })

        valid = [p for p in probes if 1e-6 <= p["pf_is_ref"] <= 0.5]
        n_tail_band = sum(1 for p in valid if 1e-6 <= p["pf_is_ref"] <= 1e-4)
        pf_refs = np.array([p["pf_is_ref"] for p in valid])
        pf_lds = np.array([p["pf_ld_full"] for p in valid])
        m_ld = compute_tail_metrics(pf_lds, pf_refs)
        summary_d: dict[str, Any] = {
            "d": d,
            "dt": dt_conv,
            "n_probes": len(valid),
            "n_tail_1e-6_1e-4": n_tail_band,
            "r_perp_sq_values": sorted({round(p["r_perp_sq"], 3) for p in valid}),
            "pf_min": float(np.min(pf_refs)),
            "pf_max": float(np.max(pf_refs)),
            "max_ref_rel_se_pct": float(100.0 * np.max([p["rel_se_ref"] for p in valid])),
            "mean_ref_rel_se_pct": float(100.0 * np.mean([p["rel_se_ref"] for p in valid])),
            "ld_full_lre": float(m_ld["lre_overall"]),
            "ld_full_mre_pct": float(m_ld["mre_overall_pct"]),
            "mean_ess_pct": float(np.mean([p["ess_pct"] for p in valid])),
            "extras": {},
            "probes": probes,
        }
        for name in extras:
            preds = np.array([p["extra_pfs"][name] for p in valid])
            m_ex = compute_tail_metrics(preds, pf_refs)
            summary_d["extras"][name] = {
                "lre": float(m_ex["lre_overall"]),
                "mre_pct": float(m_ex["mre_overall_pct"]),
            }
        offaxis_results[f"d{d}"] = summary_d
        print(
            f"[Off-axis d={d} dt={dt_conv}] n={len(valid)} (tail={n_tail_band}) | "
            f"LD LRE={m_ld['lre_overall']:.4f} ({m_ld['mre_overall_pct']:.2f}%) | ESS={summary_d['mean_ess_pct']:.1f}%",
            flush=True,
        )

    # 2) Tight IS certification at converged dt=0.005 on B4 d=8 tail probes (pf_sus <= 1e-2) across ALL 3 seeds
    seeds = [42, 142, 242]

    def _seed_ckpt_m4(s: int, fname: str) -> pathlib.Path:
        return (ckpt_dir / fname) if s == 42 else (ROOT / f"results/multiseed/seed_{s}/checkpoints_m4/{fname}")

    model_groups: dict[str, tuple[list[tuple[int, torch.nn.Module]], bool]] = {
        "LD-PI-DeepONet (Full)": (
            [(s, _load_nd_model(_seed_ckpt_m4(s, "d8_ld_full.pt"), dom8, cfg, device, kind="ld", hard_bc=True)) for s in seeds],
            False,
        ),
        "LSE M=1": (
            [(s, _load_nd_model(_seed_ckpt_m4(s, "d8_ld_single_head.pt"), dom8, cfg, device, kind="ld", hard_bc=True, n_heads_override=1)) for s in seeds],
            False,
        ),
        "LD-PI-DeepONet (Exact)": (
            [(42, _load_nd_model(ckpt_dir / "d8_ld_exact.pt", dom8, cfg, device, kind="ld", hard_bc=True))],
            True,
        ),
        "100% Tube": (
            [(42, _load_nd_model(ckpt_dir / "d8_ld_100tube.pt", dom8, cfg, device, kind="ld", hard_bc=True))],
            True,
        ),
    }
    if all((fp_dir / f"b4_seed{s}_score_logpde_hardbc.pt").exists() for s in seeds):
        model_groups["Unscaled Log-PDE (Hard-BC, FP)"] = (
            [(s, _load_nd_model(fp_dir / f"b4_seed{s}_score_logpde_hardbc.pt", dom8, cfg, device, kind="score_logpde_hardbc", hard_bc=True)) for s in seeds],
            False,
        )
    if all((fp_dir / f"b4_seed{s}_piratenet_hjb_hardbc.pt").exists() for s in seeds):
        model_groups["PirateNet-HJB (Hard-BC, FP)"] = (
            [(s, _load_nd_model(fp_dir / f"b4_seed{s}_piratenet_hjb_hardbc.pt", dom8, cfg, device, kind="piratenet_hjb_hardbc", hard_bc=True)) for s in seeds],
            False,
        )

    xi_q = ref_cache["d8_q_xi"]
    x0_q = ref_cache["d8_q_x0"]
    t_q = ref_cache["d8_q_t"]
    pf_sus_q = ref_cache["d8_q_pf"]
    se_sus_q = ref_cache["d8_q_se"]
    tail_idx = np.flatnonzero((pf_sus_q >= 1e-6) & (pf_sus_q <= 1e-2))

    tail_probes = []
    for k_i, idx in enumerate(tail_idx):
        xi_t = tuple(float(v) for v in xi_q[idx])
        x0 = x0_q[idx]
        t_val = float(t_q[idx])
        grad_fn = _make_nd_grad_fn(ld8, xi_t, device)
        is_res = girsanov_is_nd(
            x0, t_val, xi_t, grad_fn, n_samples=8000, dt=dt_conv,
            domain=dom8, seed=42000 + k_i, continuity_correction=True,
        )
        pf_is_ref = float(is_res["pf_is"])
        se_is_ref = float(is_res["se_is"])
        rel_se_is = se_is_ref / max(pf_is_ref, 1e-30)
        if rel_se_is > 0.008 and pf_is_ref > 0.0:
            is_res = girsanov_is_nd(
                x0, t_val, xi_t, grad_fn, n_samples=12000, dt=dt_conv,
                domain=dom8, seed=52000 + k_i, continuity_correction=True,
            )
            pf_is_ref = float(is_res["pf_is"])
            se_is_ref = float(is_res["se_is"])
            rel_se_is = se_is_ref / max(pf_is_ref, 1e-30)
        z_sus_vs_is = (float(pf_sus_q[idx]) - pf_is_ref) / max(math.hypot(float(se_sus_q[idx]), se_is_ref), 1e-30)

        xi_th = torch.tensor([xi_t], dtype=torch.float32, device=device)
        x0_th = torch.tensor([x0], dtype=torch.float32, device=device)
        t_th = torch.tensor([[t_val]], dtype=torch.float32, device=device)
        preds_by_seed: dict[str, dict[str, float]] = {}
        with torch.no_grad():
            for mname, (seed_mods, _) in model_groups.items():
                preds_by_seed[mname] = {
                    str(s): float(mod.predict_pf(xi_th, x0_th, t_th).item())
                    for s, mod in seed_mods
                }
        tail_probes.append({
            "idx": int(idx),
            "pf_sus": float(pf_sus_q[idx]),
            "se_sus": float(se_sus_q[idx]),
            "pf_is_ref": pf_is_ref,
            "se_is_ref": se_is_ref,
            "rel_se_is_pct": float(100.0 * rel_se_is),
            "z_sus_vs_is": float(z_sus_vs_is),
            "preds_by_seed": preds_by_seed,
        })

    is_arr = np.array([p["pf_is_ref"] for p in tail_probes])
    sus_arr = np.array([p["pf_sus"] for p in tail_probes])
    deep_mask = (is_arr >= 1e-6) & (is_arr <= 1e-4)
    tail_ranking: dict[str, Any] = {}
    for mname, (seed_mods, is_single) in model_groups.items():
        per_s_deep, per_s_all, per_s_mre_deep, per_s_mre_all, per_s_sus_deep = [], [], [], [], []
        for s, _ in seed_mods:
            p_arr = np.array([p["preds_by_seed"][mname][str(s)] for p in tail_probes])
            m_i_all = compute_tail_metrics(p_arr, is_arr)
            m_i_deep = compute_tail_metrics(p_arr[deep_mask], is_arr[deep_mask])
            m_s_deep = compute_tail_metrics(p_arr[deep_mask], sus_arr[deep_mask])
            per_s_deep.append(float(m_i_deep["lre_overall"]))
            per_s_all.append(float(m_i_all["lre_overall"]))
            per_s_mre_deep.append(float(m_i_deep["mre_overall_pct"]))
            per_s_mre_all.append(float(m_i_all["mre_overall_pct"]))
            per_s_sus_deep.append(float(m_s_deep["lre_overall"]))
        tail_ranking[mname] = {
            "single_seed": is_single,
            "seeds": [s for s, _ in seed_mods],
            "lre_deep_mean": float(np.mean(per_s_deep)),
            "lre_deep_std": float(np.std(per_s_deep, ddof=1)) if len(per_s_deep) > 1 else 0.0,
            "mre_deep_mean_pct": float(np.mean(per_s_mre_deep)),
            "lre_all_mean": float(np.mean(per_s_all)),
            "lre_all_std": float(np.std(per_s_all, ddof=1)) if len(per_s_all) > 1 else 0.0,
            "mre_all_mean_pct": float(np.mean(per_s_mre_all)),
            "lre_vs_sus_deep_mean": float(np.mean(per_s_sus_deep)),
            "per_seed_lre_deep": per_s_deep,
            "per_seed_lre_all": per_s_all,
        }

    out = {
        "dt_convergence": dt_convergence,
        "offaxis": offaxis_results,
        "d8_tight_tail_certification": {
            "dt": dt_conv,
            "n_tail": len(tail_probes),
            "n_deep_1e-6_1e-4": int(np.sum(deep_mask)),
            "mean_sus_relse_pct": float(100.0 * np.mean(se_sus_q[tail_idx] / np.maximum(pf_sus_q[tail_idx], 1e-30))),
            "mean_is_relse_pct": float(np.mean([p["rel_se_is_pct"] for p in tail_probes])),
            "max_is_relse_pct": float(np.max([p["rel_se_is_pct"] for p in tail_probes])),
            "ranking": tail_ranking,
            "probes": tail_probes,
        },
    }
    out_path = ROOT / "results/revision_b4_offaxis_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    tc = out["d8_tight_tail_certification"]
    print(
        f"[d=8 Tight Tail IS dt={dt_conv}] n={tc['n_tail']} (deep={tc['n_deep_1e-6_1e-4']}) | "
        f"SuS relSE={tc['mean_sus_relse_pct']:.2f}% -> IS relSE={tc['mean_is_relse_pct']:.2f}%"
    )
    for mname, rm in tc["ranking"].items():
        tag = "(1s)" if rm["single_seed"] else "(3s)"
        print(
            f"   {mname:32s} {tag}: deep={rm['lre_deep_mean']:.4f}+/-{rm['lre_deep_std']:.4f} "
            f"({rm['mre_deep_mean_pct']:.1f}%) | all={rm['lre_all_mean']:.4f}+/-{rm['lre_all_std']:.4f} "
            f"({rm['mre_all_mean_pct']:.1f}%)"
        )


def _b3_domain(cfg: dict[str, Any]) -> RUL2DDomain:
    p = cfg["problem"]
    return RUL2DDomain(
        c_range=(float(p["c_range"][0]), float(p["c_range"][1])),
        kappa_range=(float(p["kappa_range"][0]), float(p["kappa_range"][1])),
        eps_range=(float(p["noise_eps_range"][0]), float(p["noise_eps_range"][1])),
        l_fail_range=(float(p["l_fail_range"][0]), float(p["l_fail_range"][1])),
        x1_min=float(p["x1_min"]),
        s_max=float(p["s_max"]),
        sig1=float(p["sig1"]),
        sig2=float(p["sig2"]),
        gamma_pe=float(p["gamma_pe"]),
        eta=float(p["eta"]),
        t_min=float(p["domain_t"][0]),
        t_max=float(p["domain_t"][1]),
    )


def _eval_cached_preds_full(model: torch.nn.Module, ref: np.lib.npyio.NpzFile, bench: str, device: torch.device) -> tuple[dict[str, float], np.ndarray]:
    if bench == "b4":
        xi_np, x_np, t_np, pf_true = ref["d8_q_xi"], ref["d8_q_x0"], ref["d8_q_t"], ref["d8_q_pf"]
    else:
        xi_np, x_np, t_np, pf_true = ref["q_xi"], ref["q_x"], ref["q_t"], ref["pf_true"]
    if x_np.ndim == 1:
        x_np = x_np[:, None]
    preds: list[np.ndarray] = []
    bs = 1024
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(pf_true), bs):
            sl = slice(start, start + bs)
            xi_t = torch.tensor(xi_np[sl], dtype=torch.float32, device=device)
            x_t = torch.tensor(x_np[sl], dtype=torch.float32, device=device)
            t_t = torch.tensor(t_np[sl, None], dtype=torch.float32, device=device)
            preds.append(model.predict_pf(xi_t, x_t, t_t).squeeze(-1).cpu().numpy())
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / max(len(pf_true), 1)
    p_hat = np.concatenate(preds, axis=0)
    met = compute_tail_metrics(p_hat, pf_true)
    met["latency_ms_per_query"] = float(elapsed_ms)
    return met, p_hat


def _eval_cached_preds(model: torch.nn.Module, ref: np.lib.npyio.NpzFile, bench: str, device: torch.device) -> dict[str, float]:
    met, _ = _eval_cached_preds_full(model, ref, bench, device)
    return met


def _bench_spec(bench: str):
    cfg_map = {
        "b1": ("configs/cpu_m1.yaml", _b1_domain, "results/m1_ref_cache.npz", "results/milestone1_metrics.json"),
        "b2": ("configs/cpu_m2.yaml", _b2_domain, "results/m2_ref_cache.npz", "results/milestone2_metrics.json"),
        "b3": ("configs/cpu_m3.yaml", _b3_domain, "results/m3_ref_cache.npz", "results/milestone3_metrics.json"),
        "b4": ("configs/cpu_m4.yaml", lambda c: domain_m4_from_cfg(c, d=8), "results/m4_ref_cache.npz", "results/milestone4_metrics.json"),
    }
    return cfg_map[bench]


def _eval_cached_fpft(
    model: torch.nn.Module,
    ref: np.lib.npyio.NpzFile,
    bench: str,
    domain: Any,
    device: torch.device,
) -> dict[str, float]:
    if bench == "b4":
        f_xis, t_eval, pdfs_true = ref["d8_fpft_xi"], ref["d8_fpft_t"], ref["d8_fpft_pdfs"]
    else:
        f_xis, t_eval, pdfs_true = ref["fpft_xi"], ref["fpft_t"], ref["fpft_pdfs"]
    t_ev_th = torch.tensor(t_eval[:, None], dtype=torch.float32, device=device)
    w1_list: list[float] = []
    ks_list: list[float] = []
    valid_cnt = 0
    model.eval()
    for idx_f in range(len(f_xis)):
        xi_vec = f_xis[idx_f]
        xi_fp = torch.tensor(np.repeat(xi_vec[None, :], len(t_eval), axis=0), dtype=torch.float32, device=device)
        if bench == "b1":
            x0_val = float(ref["fpft_x0"][idx_f])
            x_fp = torch.full((len(t_eval), 1), x0_val, dtype=torch.float32, device=device)
        elif bench == "b4":
            x_fp = torch.zeros((len(t_eval), 8), dtype=torch.float32, device=device)
        else:
            x_fp = torch.zeros((len(t_eval), 2), dtype=torch.float32, device=device)
        with torch.no_grad():
            p_pdf = model.predict_fpft_pdf(xi_fp, x_fp, t_ev_th).squeeze(-1).cpu().numpy()
        fmet = compute_fpft_metrics(t_eval, p_pdf, pdfs_true[idx_f])
        if np.isnan(fmet["w1"]):
            w1_list.append(float(domain.t_max - domain.t_min))
            ks_list.append(1.0)
        else:
            valid_cnt += 1
            w1_list.append(float(fmet["w1"]))
            ks_list.append(float(fmet["ks"]))
    return {
        "fpft_w1_mean": float(np.mean(w1_list)),
        "fpft_ks_mean": float(np.mean(ks_list)),
        "fpft_valid_count": int(valid_cnt),
        "fpft_total_count": int(len(f_xis)),
    }


def task_breakeven_sync(device: torch.device) -> None:
    """Measure pinned 4-thread uncontended SuS and Mode B IS (grid_build vs rollout) wall times."""
    n_is = 500
    out: dict[str, Any] = {"threads": int(torch.get_num_threads())}

    def _finalize(
        name: str,
        train_s_uncontended: float,
        train_s_by_seed: dict[str, float],
        surr_ms: float,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        t_sus = float(np.mean([r["sus_time_s"] for r in rows]))
        t_grid = float(np.mean([r["grid_build_s"] for r in rows]))
        t_roll = float(np.mean([r["rollout_500_s"] for r in rows]))
        t_is_raw = t_grid + t_roll
        t_is_eq = float(np.mean([r["t_is_eq_s"] for r in rows]))
        n_eq_mean = float(np.mean([r["n_is_eq"] for r in rows]))
        surr_s = surr_ms / 1000.0
        return {
            "benchmark": name,
            "ld_train_time_s": train_s_uncontended,
            "ld_train_time_by_seed_s": train_s_by_seed,
            "sus_time_per_query_s": t_sus,
            "grid_build_s": t_grid,
            "rollout_500_s": t_roll,
            "is_time_per_query_s": t_is_raw,
            "n_is_eq_mean": n_eq_mean,
            "is_eq_se_time_s": t_is_eq,
            "surrogate_ms_per_query": surr_ms,
            "n_query_breakeven_surrogate": float(train_s_uncontended / (t_sus - surr_s)) if t_sus > surr_s else float("inf"),
            "n_query_breakeven_is_raw": float(train_s_uncontended / (t_sus - t_is_raw)) if t_sus > t_is_raw else float("inf"),
            "n_query_breakeven_is_eq_se": float(train_s_uncontended / (t_sus - t_is_eq)) if t_sus > t_is_eq else float("inf"),
            "cases": rows,
        }

    def _train_seeds(rel_fmt: str, key_chain: tuple[str, ...]) -> dict[str, float]:
        res_s: dict[str, float] = {}
        for s_lbl, p in [("42", ROOT / rel_fmt.format(s="42")), ("142", ROOT / f"results/multiseed/seed_142/{rel_fmt.format(s='142')}"), ("242", ROOT / f"results/multiseed/seed_242/{rel_fmt.format(s='242')}")]:
            if s_lbl == "42":
                p = ROOT / f"results/{rel_fmt.format(s='42')}"
            d_obj = json.loads(p.read_text(encoding="utf-8"))
            cur = d_obj
            for k in key_chain:
                cur = cur[k]
            res_s[s_lbl] = float(cur)
        return res_s

    def _project_train_s(fn_run, e_warm: int, e_tube: int, k_res: int) -> tuple[float, dict[str, float]]:
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            # Warmup 30 epochs (plus model init amortized negligibly across 1500-3000 ep)
            r_w30 = fn_run(30, 0, k_res, td_p)
            t_w30 = float(r_w30["train_time_s"])
            t_ep1 = t_w30 / 30.0
            # 1 warmup + 1 tube refresh + 1 phase2 step
            r_1_1 = fn_run(1, 1, k_res, td_p)
            t_1_1 = float(r_1_1["train_time_s"])
            # 1 warmup + 1 tube refresh + 31 phase2 steps
            r_1_31 = fn_run(1, 31, k_res, td_p)
            t_1_31 = float(r_1_31["train_time_s"])
            t_ep2 = max((t_1_31 - t_1_1) / 30.0, 0.0)
            t_ref = max(t_1_1 - t_ep1 - t_ep2, 0.0)
            n_ref = (e_tube + k_res - 1) // k_res
            proj = e_warm * t_ep1 + e_tube * t_ep2 + n_ref * t_ref
            return float(proj), {
                "t_ep1_s": t_ep1,
                "t_ep2_s": t_ep2,
                "t_refresh_s": t_ref,
                "n_refreshes": int(n_ref),
                "projected_total_s": float(proj),
            }

    # --- B1 ---
    cfg1 = load_config(str(ROOT / "configs/cpu_m1.yaml"))
    dom1 = _b1_domain(cfg1)
    m1 = json.loads((ROOT / "results/milestone1_metrics.json").read_text(encoding="utf-8"))
    ld1 = build_m1_models(cfg1, dom1, device, ROOT / "results/checkpoints")["ld_full"]
    assert isinstance(ld1, LDPI_DeepONet)
    rows1 = []
    dt1 = float(cfg1["evaluation"]["dt_reference"])
    for i, rc in enumerate(m1["evaluation"]["rare_is_cases"]):
        rxi = tuple(float(v) for v in rc["xi"])
        t0 = time.perf_counter()
        sus_r = subset_simulation_1d(
            -1.0, dom1.t_max, rxi,
            n_per_level=int(cfg1["evaluation"]["subset_simulation_samples_per_level"]),
            p0=float(cfg1["evaluation"]["subset_p0"]), dt=dt1, x_left=dom1.x_left,
            seed=int(cfg1["seed"]) + 100 + i,
        )
        t_sus = time.perf_counter() - t0
        # Time grid build separately
        xg = np.linspace(dom1.x_left, rxi[3], 256, dtype=np.float64)
        tg = np.linspace(dom1.t_min, dom1.t_max, 256, dtype=np.float64)
        xx, tt = np.meshgrid(xg, tg, indexing="ij")
        t0 = time.perf_counter()
        with torch.no_grad():
            xi_u = torch.tensor([rxi], dtype=torch.float32, device=device)
            b_u = ld1.branch(normalize_params(xi_u)).expand(xx.size, -1)
            _, dv, _, _ = ld1.forward_jet_with_branch(
                b_u, xi_u.expand(xx.size, -1),
                torch.tensor(xx.ravel()[:, None], dtype=torch.float32, device=device),
                torch.tensor(tt.ravel()[:, None], dtype=torch.float32, device=device),
            )
            dv_grid = dv.cpu().numpy().reshape(xx.shape).astype(np.float64)
        t_grid = time.perf_counter() - t0
        t0 = time.perf_counter()
        is_r = girsanov_is_1d(
            -1.0, dom1.t_max, rxi, None, n_samples=n_is, dt=dt1, x_left=dom1.x_left, t_min=dom1.t_min,
            seed=int(cfg1["seed"]) + 200 + i, grad_grid=(xg, tg, dv_grid), continuity_correction=True,
        )
        t_roll = time.perf_counter() - t0
        n_eq = max(30, int(math.ceil(n_is * (float(is_r["se_is"]) / max(float(sus_r["se_sus"]), 1e-30)) ** 2)))
        rows1.append({
            "xi": list(rxi), "sus_time_s": t_sus, "grid_build_s": t_grid, "rollout_500_s": t_roll,
            "se_sus": float(sus_r["se_sus"]), "se_is": float(is_r["se_is"]),
            "n_is_eq": n_eq, "t_is_eq_s": t_grid + (n_eq / n_is) * t_roll,
        })
    ts1 = _train_seeds("milestone1_metrics.json", ("training", "ld", "train_time_s"))
    t1_cfg = cfg1["training"]
    proj1, pd1 = _project_train_s(
        lambda w, p2, kr, td: train_m1_one("ld", cfg1, dom1, device, int(t1_cfg["collocation_points"]), w, p2, kr, float(t1_cfg["learning_rate"]), td, 0),
        int(t1_cfg["warmup_epochs"]), int(t1_cfg["tube_sampling_epochs"]), int(t1_cfg["resample_interval"]),
    )
    out["b1"] = {
        **_finalize(
            "B1 (1D Double-Well)", proj1, ts1,
            float(m1["evaluation"]["tail_summary"]["ld_full"]["latency_ms_per_query"]), rows1,
        ),
        "train_timing_probe": pd1,
    }
    print(f"[TIMING B1] train(4t-proj)={proj1:.1f}s (seeds={ts1}) | sus={out['b1']['sus_time_per_query_s']:.2f}s | grid={out['b1']['grid_build_s']:.2f}s + roll={out['b1']['rollout_500_s']:.2f}s | N*_surr={out['b1']['n_query_breakeven_surrogate']:.1f} | N*_IS_raw={out['b1']['n_query_breakeven_is_raw']:.1f} | N*_IS_eq={out['b1']['n_query_breakeven_is_eq_se']:.1f}", flush=True)

    # --- B2 ---
    cfg2 = load_config(str(ROOT / "configs/cpu_m2.yaml"))
    dom2 = _b2_domain(cfg2)
    m2 = json.loads((ROOT / "results/milestone2_metrics.json").read_text(encoding="utf-8"))
    ld2 = build_m2_models(cfg2, dom2, device, ROOT / "results/checkpoints_m2")["ld_full"]
    assert isinstance(ld2, LDPI_DeepONet2D)
    rows2 = []
    dt2 = float(cfg2["evaluation"]["dt_reference"])
    for i, rc in enumerate(m2["evaluation"]["rare_is_cases"]):
        rxi = tuple(float(v) for v in rc["xi"])
        t0 = time.perf_counter()
        sus_r = subset_simulation_2d(
            (0.0, 0.0), dom2.t_max, rxi,
            n_per_level=int(cfg2["evaluation"]["subset_simulation_samples_per_level"]),
            p0=float(cfg2["evaluation"]["subset_p0"]), dt=dt2, mu=dom2.mu,
            seed=int(cfg2["seed"]) + 100 + i,
        )
        t_sus = time.perf_counter() - t0
        rg = np.linspace(0.0, rxi[3], 44, dtype=np.float64)
        pg = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float64)
        tg = np.linspace(dom2.t_min, dom2.t_max, 56, dtype=np.float64)
        rrr, ppp, ttt = np.meshgrid(rg, pg, tg, indexing="ij")
        t0 = time.perf_counter()
        with torch.no_grad():
            xi_u = torch.tensor([rxi], dtype=torch.float32, device=device)
            b_u = ld2.branch(normalize_params_2d(xi_u)).expand(rrr.size, -1)
            x_flat = np.stack([(rrr * np.cos(ppp)).ravel(), (rrr * np.sin(ppp)).ravel()], axis=-1).astype(np.float32)
            t_flat = ttt.ravel()[:, None].astype(np.float32)
            _, _, dv2, _, _ = ld2.forward_jet_with_branch(
                b_u, xi_u.expand(rrr.size, -1), torch.from_numpy(x_flat).to(device), torch.from_numpy(t_flat).to(device),
            )
            dv2_grid = dv2.cpu().numpy().reshape(rrr.shape).astype(np.float64)
        t_grid = time.perf_counter() - t0
        t0 = time.perf_counter()
        is_r = girsanov_is_2d(
            (0.0, 0.0), dom2.t_max, rxi, None, n_samples=n_is, dt=dt2, mu=dom2.mu, t_min=dom2.t_min,
            seed=int(cfg2["seed"]) + 300 + i, grad_polar_grid=(rg, pg, tg, dv2_grid), continuity_correction=True,
        )
        t_roll = time.perf_counter() - t0
        n_eq = max(30, int(math.ceil(n_is * (float(is_r["se_is"]) / max(float(sus_r["se_sus"]), 1e-30)) ** 2)))
        rows2.append({
            "xi": list(rxi), "sus_time_s": t_sus, "grid_build_s": t_grid, "rollout_500_s": t_roll,
            "se_sus": float(sus_r["se_sus"]), "se_is": float(is_r["se_is"]),
            "n_is_eq": n_eq, "t_is_eq_s": t_grid + (n_eq / n_is) * t_roll,
        })
    ts2 = _train_seeds("milestone2_metrics.json", ("training", "ld", "train_time_s"))
    t2_cfg = cfg2["training"]
    proj2, pd2 = _project_train_s(
        lambda w, p2, kr, td: train_m2_one("ld", cfg2, dom2, device, int(t2_cfg["collocation_points"]), w, p2, kr, float(t2_cfg["learning_rate"]), td, 0),
        int(t2_cfg["warmup_epochs"]), int(t2_cfg["tube_sampling_epochs"]), int(t2_cfg["resample_interval"]),
    )
    out["b2"] = {
        **_finalize(
            "B2 (2D Duffing-VdP)", proj2, ts2,
            float(m2["evaluation"]["tail_summary"]["ld_full"]["latency_ms_per_query"]), rows2,
        ),
        "train_timing_probe": pd2,
    }
    print(f"[TIMING B2] train(4t-proj)={proj2:.1f}s (seeds={ts2}) | sus={out['b2']['sus_time_per_query_s']:.2f}s | grid={out['b2']['grid_build_s']:.2f}s + roll={out['b2']['rollout_500_s']:.2f}s | N*_surr={out['b2']['n_query_breakeven_surrogate']:.1f} | N*_IS_raw={out['b2']['n_query_breakeven_is_raw']:.1f} | N*_IS_eq={out['b2']['n_query_breakeven_is_eq_se']:.1f}", flush=True)

    # --- B3 ---
    cfg3 = load_config(str(ROOT / "configs/cpu_m3.yaml"))
    dom3 = _b3_domain(cfg3)
    m3 = json.loads((ROOT / "results/milestone3_metrics.json").read_text(encoding="utf-8"))
    ld3 = build_m3_models(cfg3, dom3, device, ROOT / "results/checkpoints_m3")["ld_full"]
    rows3 = []
    dt3 = float(cfg3["evaluation"]["dt_reference"])
    for i, rc in enumerate(m3["evaluation"]["rare_is_cases"]):
        rxi = tuple(float(v) for v in rc["xi"])
        t0 = time.perf_counter()
        sus_r = subset_simulation_rul_2d(
            (0.0, 0.0), dom3.t_max, rxi,
            n_per_level=int(cfg3["evaluation"]["subset_simulation_samples_per_level"]),
            p0=float(cfg3["evaluation"]["subset_p0"]), dt=dt3, domain=dom3,
            seed=int(cfg3["seed"]) + 100 + i, continuity_correction=True,
        )
        t_sus = time.perf_counter() - t0
        x1g = np.linspace(dom3.x1_min, rxi[3], 48, dtype=np.float64)
        x2g = np.linspace(-dom3.s_max, dom3.s_max, 44, dtype=np.float64)
        tg = np.linspace(dom3.t_min, dom3.t_max, 56, dtype=np.float64)
        xx1, xx2, ttt = np.meshgrid(x1g, x2g, tg, indexing="ij")
        t0 = time.perf_counter()
        with torch.no_grad():
            xi_u = torch.tensor([rxi], dtype=torch.float32, device=device)
            b_u = ld3.branch(normalize_params_rul_2d(xi_u)).expand(xx1.size, -1)
            x_flat = np.stack([xx1.ravel(), xx2.ravel()], axis=-1).astype(np.float32)
            t_flat = ttt.ravel()[:, None].astype(np.float32)
            _, dv1, _, dv2, _, _ = ld3.forward_jet_with_branch(
                b_u, xi_u.expand(xx1.size, -1), torch.from_numpy(x_flat).to(device), torch.from_numpy(t_flat).to(device),
            )
            dv1_g = dv1.cpu().numpy().reshape(xx1.shape).astype(np.float64)
            dv2_g = dv2.cpu().numpy().reshape(xx1.shape).astype(np.float64)
        t_grid = time.perf_counter() - t0
        t0 = time.perf_counter()
        is_r = girsanov_is_rul_2d(
            (0.0, 0.0), dom3.t_max, rxi, None, n_samples=n_is, dt=dt3, domain=dom3,
            seed=int(cfg3["seed"]) + 300 + i, grad_rect_grid=(x1g, x2g, tg, dv1_g, dv2_g), continuity_correction=True,
        )
        t_roll = time.perf_counter() - t0
        n_eq = max(30, int(math.ceil(n_is * (float(is_r["se_is"]) / max(float(sus_r["se_sus"]), 1e-30)) ** 2)))
        rows3.append({
            "xi": list(rxi), "sus_time_s": t_sus, "grid_build_s": t_grid, "rollout_500_s": t_roll,
            "se_sus": float(sus_r["se_sus"]), "se_is": float(is_r["se_is"]),
            "n_is_eq": n_eq, "t_is_eq_s": t_grid + (n_eq / n_is) * t_roll,
        })
    ts3 = _train_seeds("milestone3_metrics.json", ("training", "ld", "train_time_s"))
    t3_cfg = cfg3["training"]
    proj3, pd3 = _project_train_s(
        lambda w, p2, kr, td: train_m3_one("ld", cfg3, dom3, device, int(t3_cfg["collocation_points"]), w, p2, kr, float(t3_cfg["learning_rate"]), td, 0),
        int(t3_cfg["warmup_epochs"]), int(t3_cfg["tube_sampling_epochs"]), int(t3_cfg["resample_interval"]),
    )
    out["b3"] = {
        **_finalize(
            "B3 (2D RUL Paris-Erdogan)", proj3, ts3,
            float(m3["evaluation"]["tail_summary"]["ld_full"]["latency_ms_per_query"]), rows3,
        ),
        "train_timing_probe": pd3,
    }
    print(f"[TIMING B3] train(4t-proj)={proj3:.1f}s (seeds={ts3}) | sus={out['b3']['sus_time_per_query_s']:.2f}s | grid={out['b3']['grid_build_s']:.2f}s + roll={out['b3']['rollout_500_s']:.2f}s | N*_surr={out['b3']['n_query_breakeven_surrogate']:.1f} | N*_IS_raw={out['b3']['n_query_breakeven_is_raw']:.1f} | N*_IS_eq={out['b3']['n_query_breakeven_is_eq_se']:.1f}", flush=True)

    # --- B4 (d=8, 20, 50) ---
    cfg4 = load_config(str(ROOT / "configs/cpu_m4.yaml"))
    m4 = json.loads((ROOT / "results/milestone4_metrics.json").read_text(encoding="utf-8"))
    ref4 = np.load(ROOT / "results/m4_ref_cache.npz", allow_pickle=False)
    dt4 = float(cfg4["evaluation"]["dt_reference"])
    t4_cfg = cfg4["training"]
    for d, is_key, tr_key, ts_key, lat_key in [
        (8, "d8_rare_is_cases", "d8_ld_full", "d8_tail_summary", "d8_tail_summary"),
        (20, None, "d20_ld_full", "d20_summary", "d20_summary"),
        (50, None, "d50_ld_full", "d50_summary", "d50_summary"),
    ]:
        dom4 = domain_m4_from_cfg(cfg4, d=d)
        ld4 = _load_nd_model(ROOT / f"results/checkpoints_m4/d{d}_ld_full.pt", dom4, cfg4, device, kind="ld", hard_bc=True)
        assert isinstance(ld4, LDPI_DeepONetND)
        cases_src = m4["evaluation"][is_key] if is_key is not None else m4["evaluation"][ts_key]["rare_is_cases"]
        rows4 = []
        n_lvl = max(int(cfg4["evaluation"]["sus_samples_per_level"]), 5000) if d >= 20 else int(cfg4["evaluation"]["sus_samples_per_level"])
        p0_4 = float(cfg4["evaluation"]["sus_p0"])
        for i, rc in enumerate(cases_src):
            rxi = tuple(float(v) for v in rc["xi"])
            x0 = np.zeros(d, dtype=np.float64)
            t0 = time.perf_counter()
            sus_r = subset_simulation_nd(
                x0, dom4.t_max, rxi, n_per_level=n_lvl, p0=p0_4, dt=dt4, domain=dom4,
                seed=int(cfg4["seed"]) + 1000 * d + i, continuity_correction=True,
            )
            t_sus = time.perf_counter() - t0
            grad_fn = _make_nd_grad_fn(ld4, rxi, device)
            t0 = time.perf_counter()
            is_r = girsanov_is_nd(
                x0, dom4.t_max, rxi, grad_fn, n_samples=n_is, dt=dt4, domain=dom4,
                seed=int(cfg4["seed"]) + 2000 * d + i, continuity_correction=True,
            )
            t_roll = time.perf_counter() - t0
            n_eq = max(30, int(math.ceil(n_is * (float(is_r["se_is"]) / max(float(sus_r["se_sus"]), 1e-30)) ** 2)))
            rows4.append({
                "xi": list(rxi), "sus_time_s": t_sus, "grid_build_s": 0.0, "rollout_500_s": t_roll,
                "se_sus": float(sus_r["se_sus"]), "se_is": float(is_r["se_is"]),
                "n_is_eq": n_eq, "t_is_eq_s": (n_eq / n_is) * t_roll,
            })
        proj4, pd4 = _project_train_s(
            lambda w, p2, kr, td, _dom=dom4: train_m4_one("ld_full", cfg4, _dom, device, td, "tmp.pt", 0, warmup_epochs=w, phase2_epochs=p2),
            int(t4_cfg["warmup_epochs"]), int(t4_cfg["tube_sampling_epochs"]), int(t4_cfg["resample_interval"]),
        )
        if d == 8:
            ts4 = _train_seeds("milestone4_metrics.json", ("training", tr_key, "train_time_s"))
            lat_ms = float(m4["evaluation"][lat_key]["ld_full"]["latency_ms_per_query"])
            out_key = "b4"
            extra_b4 = {
                "sus_rollouts": [int(v) for v in ref4["d8_r_roll_sus"]],
                "sus_rollouts_mean": float(np.mean(ref4["d8_r_roll_sus"])),
                "ams_rollouts": [int(v) for v in ref4["d8_r_roll_ams"]],
                "ams_rollouts_mean": float(np.mean(ref4["d8_r_roll_ams"])),
                "soc_time_per_query_s": float(m4["evaluation"]["breakeven_d8"]["soc_time_per_query_s"]),
                "n_query_vs_soc_surr": float(proj4 / max(float(m4["evaluation"]["breakeven_d8"]["soc_time_per_query_s"]) - lat_ms / 1000.0, 1e-6)),
            }
        else:
            ts4 = {"42": float(m4["training"][tr_key]["train_time_s"])}
            lat_ms = float(m4["evaluation"][lat_key]["tail_summary"]["ld_full"]["latency_ms_per_query"])
            out_key = f"b4_d{d}"
            extra_b4 = {}
        out[out_key] = {
            **_finalize(f"B4 ({d}D Coupled Chain)", proj4, ts4, lat_ms, rows4),
            "train_timing_probe": pd4,
            **extra_b4,
        }
        print(f"[TIMING B4 d={d}] train(4t-proj)={proj4:.1f}s (seeds={ts4}) | sus={out[out_key]['sus_time_per_query_s']:.2f}s (n_lvl={n_lvl}) | roll={out[out_key]['rollout_500_s']:.2f}s | N*_surr={out[out_key]['n_query_breakeven_surrogate']:.1f} | N*_IS_raw={out[out_key]['n_query_breakeven_is_raw']:.1f} | N*_IS_eq={out[out_key]['n_query_breakeven_is_eq_se']:.1f}", flush=True)

    out_path = ROOT / "results/revision_breakeven_synced.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


def task_fair_parity_shard(
    device: torch.device,
    bench: str,
    seed: int,
    model_which: str = "both",
    force: bool = False,
) -> None:
    cfg_rel, dom_fn, ref_rel, _ = _bench_spec(bench)
    cfg = load_config(str(ROOT / cfg_rel))
    domain = dom_fn(cfg)
    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    epochs = int(t_cfg["warmup_epochs"]) + int(t_cfg["tube_sampling_epochs"])
    colloc_pts = int(t_cfg["collocation_points"])
    batch_params = int(t_cfg["batch_size_params"])
    lr = float(t_cfg["learning_rate"])
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
    ref = np.load(ROOT / ref_rel, allow_pickle=False)
    ckpt_dir = ROOT / "results/checkpoints_fair_parity"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if model_which == "cheby":
        out_cheby = ROOT / "results/revision_fp_cheby_diag.json"
        rec_c: dict[str, Any] = json.loads(out_cheby.read_text(encoding="utf-8")) if out_cheby.exists() else {}
        key_c = f"{bench}_seed{seed}"
        set_seed(seed + 71)
        ch_m, ch_out = train_deepokan_hjb(
            bench, domain, epochs, colloc_pts, batch_params, lr, seed + 71, device,
            fair_parity=True,
        )
        ch_met, _ = _eval_cached_preds_full(ch_m, ref, bench, device)
        ch_met.update(_eval_cached_fpft(ch_m, ref, bench, domain, device))
        ch_met["train_time_s"] = float(ch_out["train_time_s"])
        torch.save(ch_m.state_dict(), ckpt_dir / f"{bench}_seed{seed}_cheby_deepokan_hjb.pt")
        rec_c[key_c] = ch_met
        out_cheby.write_text(json.dumps(rec_c, indent=2), encoding="utf-8")
        print(
            f"[{bench.upper()} seed={seed}] Cheby-DeepOKAN-HJB (FP) saved: LRE_tail={ch_met['lre_1e-6_1e-4']:.4f} "
            f"(R2={ch_met['r2_log']:.4f}, W1={ch_met['fpft_w1_mean']:.4f}, {ch_met['train_time_s']:.1f}s)",
            flush=True,
        )
        return

    out_json = ROOT / f"results/revision_fp_{bench}_seed{seed}.json"
    out_npz = ROOT / f"results/revision_fp_{bench}_seed{seed}.npz"

    rec: dict[str, Any] = {"bench": bench, "seed": seed, "epochs": epochs}
    if out_json.exists() and not force:
        rec.update(json.loads(out_json.read_text(encoding="utf-8")))
    elif out_json.exists() and force:
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        # Preserve the other model if only running one of score/pirate
        if model_which == "score" and "piratenet_hjb_hardbc" in prev:
            rec["piratenet_hjb_hardbc"] = prev["piratenet_hjb_hardbc"]
        elif model_which == "pirate" and "score_logpde_hardbc" in prev:
            rec["score_logpde_hardbc"] = prev["score_logpde_hardbc"]

    npz_data: dict[str, np.ndarray] = {}
    if out_npz.exists():
        with np.load(out_npz, allow_pickle=False) as prev_npz:
            npz_data = {k: prev_npz[k] for k in prev_npz.files}

    def _flush() -> None:
        out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        if npz_data:
            np.savez_compressed(out_npz, **npz_data)

    sc_ckpt = ckpt_dir / f"{bench}_seed{seed}_score_logpde_hardbc.pt"
    if model_which in ("both", "score") and (
        force or not ("score_logpde_hardbc" in rec and "pred_score_logpde_hardbc" in npz_data and sc_ckpt.exists())
    ):
        set_seed(seed + 69)
        sc_m, sc_out = train_score_logpde_hardbc(
            bench, domain, epochs, colloc_pts, batch_params, lr, seed + 69, device,
            hidden_dims=gated_dims, fair_parity=True,
        )
        sc_met, sc_preds = _eval_cached_preds_full(sc_m, ref, bench, device)
        sc_met.update(_eval_cached_fpft(sc_m, ref, bench, domain, device))
        sc_met["train_time_s"] = float(sc_out["train_time_s"])
        torch.save(sc_m.state_dict(), sc_ckpt)
        rec["score_logpde_hardbc"] = sc_met
        npz_data["pred_score_logpde_hardbc"] = sc_preds
        _flush()
        print(
            f"[{bench.upper()} seed={seed}] Score-HardBC saved: LRE_tail={sc_met['lre_1e-6_1e-4']:.4f} "
            f"(R2={sc_met['r2_log']:.4f}, W1={sc_met['fpft_w1_mean']:.4f}, KS={sc_met['fpft_ks_mean']:.4f}, {sc_met['train_time_s']:.1f}s)",
            flush=True,
        )
        del sc_m, sc_out
        gc.collect()

    ph_ckpt = ckpt_dir / f"{bench}_seed{seed}_piratenet_hjb_hardbc.pt"
    if model_which in ("both", "pirate") and (
        force or not ("piratenet_hjb_hardbc" in rec and "pred_piratenet_hjb_hardbc" in npz_data and ph_ckpt.exists())
    ):
        set_seed(seed + 67)
        ph_m, ph_out = train_piratenet_hjb_hardbc(
            bench, domain, epochs, colloc_pts, batch_params, lr, seed + 67, device,
            fair_parity=True,
        )
        ph_met, ph_preds = _eval_cached_preds_full(ph_m, ref, bench, device)
        ph_met.update(_eval_cached_fpft(ph_m, ref, bench, domain, device))
        ph_met["train_time_s"] = float(ph_out["train_time_s"])
        torch.save(ph_m.state_dict(), ph_ckpt)
        rec["piratenet_hjb_hardbc"] = ph_met
        npz_data["pred_piratenet_hjb_hardbc"] = ph_preds
        _flush()
        print(
            f"[{bench.upper()} seed={seed}] PirateNet-HardBC saved: LRE_tail={ph_met['lre_1e-6_1e-4']:.4f} "
            f"(R2={ph_met['r2_log']:.4f}, W1={ph_met['fpft_w1_mean']:.4f}, KS={ph_met['fpft_ks_mean']:.4f}, {ph_met['train_time_s']:.1f}s)",
            flush=True,
        )
        del ph_m, ph_out
        gc.collect()


def task_fair_parity_agg(seeds: list[int]) -> None:
    from scipy.stats import ttest_rel, wilcoxon

    idx_map = {"b1": 1, "b2": 2, "b3": 3, "b4": 4}
    metric_keys = [
        "lre_1e-6_1e-4",
        "mre_1e-6_1e-4_pct",
        "lre_1e-4_1e-2",
        "lre_overall",
        "r2_log",
        "fpft_w1_mean",
        "fpft_ks_mean",
        "latency_ms_per_query",
        "train_time_s",
    ]
    ms = json.loads((ROOT / "results/multiseed_summary.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"seeds": seeds, "benchmarks": {}}

    for bench, idx in idx_map.items():
        pfx = "d8_" if bench == "b4" else ""
        _, _, ref_rel, _ = _bench_spec(bench)
        ref_npz = np.load(ROOT / ref_rel, allow_pickle=False)
        q_xi = np.asarray(ref_npz["d8_q_xi" if bench == "b4" else "q_xi"], dtype=np.float64)
        xi_keys = [tuple(np.round(row, 8).tolist()) for row in q_xi]
        unique_keys = sorted(set(xi_keys))
        key_to_idx = {k: [i for i, xk in enumerate(xi_keys) if xk == k] for k in unique_keys}

        per_seed_fp = [
            json.loads((ROOT / f"results/revision_fp_{bench}_seed{s}.json").read_text(encoding="utf-8"))
            for s in seeds
        ]
        per_seed_fp_npz = [
            dict(np.load(ROOT / f"results/revision_fp_{bench}_seed{s}.npz", allow_pickle=False))
            for s in seeds
        ]
        per_seed_ms_npz = [
            dict(np.load(ROOT / f"results/multiseed/seed_{s}/milestone{idx}_plot_data.npz", allow_pickle=False))
            for s in seeds
        ]

        pf_true = np.asarray(per_seed_ms_npz[0][f"{pfx}pf_true"], dtype=np.float64)
        tail_mask = (pf_true >= 1e-6) & (pf_true <= 1e-4)
        log_true = np.log10(np.clip(pf_true, 1e-12, 1.0))

        err_ld = np.mean(np.stack([
            np.abs(np.log10(np.clip(np.asarray(npz[f"{pfx}pred_ld_full"], dtype=np.float64), 1e-12, 1.0)) - log_true)
            for npz in per_seed_ms_npz
        ], axis=0), axis=0)

        methods_out: dict[str, Any] = {}
        tests_out: dict[str, Any] = {}
        for mname in ("score_logpde_hardbc", "piratenet_hjb_hardbc"):
            m_rec: dict[str, Any] = {}
            for k in metric_keys:
                vals = [float(d[mname][k]) for d in per_seed_fp]
                arr = np.asarray(vals, dtype=np.float64)
                m_rec[k] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "per_seed": vals,
                }
            methods_out[mname] = m_rec

            err_b = np.mean(np.stack([
                np.abs(np.log10(np.clip(np.asarray(npz[f"pred_{mname}"], dtype=np.float64), 1e-12, 1.0)) - log_true)
                for npz in per_seed_fp_npz
            ], axis=0), axis=0)
            w_all_gr = wilcoxon(err_b, err_ld, alternative="greater")
            w_all_two = wilcoxon(err_b, err_ld, alternative="two-sided")
            w_tail_gr = wilcoxon(err_b[tail_mask], err_ld[tail_mask], alternative="greater")
            w_tail_two = wilcoxon(err_b[tail_mask], err_ld[tail_mask], alternative="two-sided")
            t_all_gr = ttest_rel(err_b, err_ld, alternative="greater")

            # Parameter-tuple clustered paired Wilcoxon tests
            cl_all_b = np.array([np.mean(err_b[key_to_idx[k]]) for k in unique_keys], dtype=np.float64)
            cl_all_ld = np.array([np.mean(err_ld[key_to_idx[k]]) for k in unique_keys], dtype=np.float64)
            tail_clusters = [k for k in unique_keys if np.any(tail_mask[key_to_idx[k]])]
            cl_tail_b = np.array([np.mean(err_b[np.array(key_to_idx[k])[tail_mask[key_to_idx[k]]]]) for k in tail_clusters], dtype=np.float64)
            cl_tail_ld = np.array([np.mean(err_ld[np.array(key_to_idx[k])[tail_mask[key_to_idx[k]]]]) for k in tail_clusters], dtype=np.float64)
            cw_all_gr = wilcoxon(cl_all_b, cl_all_ld, alternative="greater")
            cw_all_two = wilcoxon(cl_all_b, cl_all_ld, alternative="two-sided")
            cw_tail_gr = wilcoxon(cl_tail_b, cl_tail_ld, alternative="greater")
            cw_tail_two = wilcoxon(cl_tail_b, cl_tail_ld, alternative="two-sided")

            tests_out[mname] = {
                "wilcoxon_p_all_greater": float(w_all_gr.pvalue),
                "wilcoxon_p_all_twosided": float(w_all_two.pvalue),
                "wilcoxon_p_tail_greater": float(w_tail_gr.pvalue),
                "wilcoxon_p_tail_twosided": float(w_tail_two.pvalue),
                "cluster_wilcoxon_p_all_greater": float(cw_all_gr.pvalue),
                "cluster_wilcoxon_p_all_twosided": float(cw_all_two.pvalue),
                "cluster_wilcoxon_p_tail_greater": float(cw_tail_gr.pvalue),
                "cluster_wilcoxon_p_tail_twosided": float(cw_tail_two.pvalue),
                "n_clusters_all": int(len(unique_keys)),
                "n_clusters_tail": int(len(tail_clusters)),
                "ttest_p_all_greater": float(t_all_gr.pvalue),
                "n_all": int(len(pf_true)),
                "n_tail": int(np.sum(tail_mask)),
            }

        # Recompute strongest baseline among ALL 15 baselines replacing score/pirate_hardbc with fair_parity
        ms_methods = dict(ms["benchmarks"][bench]["methods"])
        ms_methods["score_logpde_hardbc"] = methods_out["score_logpde_hardbc"]
        ms_methods["piratenet_hjb_hardbc"] = methods_out["piratenet_hjb_hardbc"]
        baselines_only = [m for m in ms_methods if m not in ("ld_full", "ld_warmup", "ld_single_head")]
        strongest_bl = min(baselines_only, key=lambda m: ms_methods[m]["lre_1e-6_1e-4"]["mean"])

        out["benchmarks"][bench] = {
            "methods": methods_out,
            "ld_full_ref": ms["benchmarks"][bench]["methods"]["ld_full"],
            "strongest_baseline_fair_parity": strongest_bl,
            "strongest_baseline_lre_tail": ms_methods[strongest_bl]["lre_1e-6_1e-4"],
            "paired_tests_vs_ld_full": tests_out,
        }
        ld_m = ms["benchmarks"][bench]["methods"]["ld_full"]["lre_1e-6_1e-4"]["mean"]
        sb_m = ms_methods[strongest_bl]["lre_1e-6_1e-4"]["mean"]
        st = tests_out.get(strongest_bl, tests_out["score_logpde_hardbc"])
        print(
            f"[{bench.upper()} 3-seed Fair-Parity] LD={ld_m:.4f} vs strongest={strongest_bl} ({sb_m:.4f}) | "
            f"cl_p_all={st['cluster_wilcoxon_p_all_greater']:.2e} (2s={st['cluster_wilcoxon_p_all_twosided']:.2e}) | "
            f"cl_p_tail={st['cluster_wilcoxon_p_tail_greater']:.2e} (2s={st['cluster_wilcoxon_p_tail_twosided']:.2e}, K_t={st['n_clusters_tail']}) | "
            f"Score={methods_out['score_logpde_hardbc']['lre_1e-6_1e-4']['mean']:.4f}+/-{methods_out['score_logpde_hardbc']['lre_1e-6_1e-4']['std']:.4f} "
            f"W1={methods_out['score_logpde_hardbc']['fpft_w1_mean']['mean']:.4f} | "
            f"Pirate={methods_out['piratenet_hjb_hardbc']['lre_1e-6_1e-4']['mean']:.4f}+/-{methods_out['piratenet_hjb_hardbc']['lre_1e-6_1e-4']['std']:.4f} "
            f"W1={methods_out['piratenet_hjb_hardbc']['fpft_w1_mean']['mean']:.4f}"
        )

    out_path = ROOT / "results/revision_fair_parity_3seed.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


def task_fair_parity(device: torch.device, benches: list[str], out_path: pathlib.Path) -> None:
    cfg_map = {
        "b1": ("configs/cpu_m1.yaml", _b1_domain, "results/m1_ref_cache.npz", "results/milestone1_metrics.json"),
        "b2": ("configs/cpu_m2.yaml", _b2_domain, "results/m2_ref_cache.npz", "results/milestone2_metrics.json"),
        "b3": ("configs/cpu_m3.yaml", _b3_domain, "results/m3_ref_cache.npz", "results/milestone3_metrics.json"),
        "b4": ("configs/cpu_m4.yaml", lambda c: domain_m4_from_cfg(c, d=8), "results/m4_ref_cache.npz", "results/milestone4_metrics.json"),
    }
    results: dict[str, Any] = {}
    for bench in benches:
        cfg_rel, dom_fn, ref_rel, met_rel = cfg_map[bench]
        cfg = load_config(str(ROOT / cfg_rel))
        domain = dom_fn(cfg)
        seed = int(cfg["seed"])
        t_cfg = cfg["training"]
        m_cfg = cfg["model"]
        epochs = int(t_cfg["warmup_epochs"]) + int(t_cfg["tube_sampling_epochs"])
        colloc_pts = int(t_cfg["collocation_points"])
        batch_params = int(t_cfg["batch_size_params"])
        lr = float(t_cfg["learning_rate"])
        gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
        ref = np.load(ROOT / ref_rel, allow_pickle=False)
        met_json = json.loads((ROOT / met_rel).read_text(encoding="utf-8"))
        saved_ts = met_json["evaluation"]["d8_tail_summary"] if bench == "b4" else met_json["evaluation"]["tail_summary"]

        set_seed(seed + 69)
        sc_m, sc_out = train_score_logpde_hardbc(
            bench, domain, epochs, colloc_pts, batch_params, lr, seed + 69, device,
            hidden_dims=gated_dims, fair_parity=True,
        )
        sc_met = _eval_cached_preds(sc_m, ref, bench, device)
        sc_met["train_time_s"] = float(sc_out["train_time_s"])

        set_seed(seed + 67)
        ph_m, ph_out = train_piratenet_hjb_hardbc(
            bench, domain, epochs, colloc_pts, batch_params, lr, seed + 67, device,
            fair_parity=True,
        )
        ph_met = _eval_cached_preds(ph_m, ref, bench, device)
        ph_met["train_time_s"] = float(ph_out["train_time_s"])

        def _extract(d: dict[str, Any]) -> dict[str, float]:
            return {
                "lre_tail": float(d.get("lre_1e-6_1e-4", float("nan"))),
                "mre_tail_pct": float(d.get("mre_1e-6_1e-4_pct", float("nan"))),
                "lre_mid": float(d.get("lre_1e-4_1e-2", float("nan"))),
                "lre_overall": float(d.get("lre_overall", float("nan"))),
                "r2_log": float(d.get("r2_log", float("nan"))),
            }

        results[bench] = {
            "seed": seed,
            "epochs": epochs,
            "saved_seed42": {
                "score_logpde_hardbc": _extract(saved_ts["score_logpde_hardbc"]),
                "piratenet_hjb_hardbc": _extract(saved_ts["piratenet_hjb_hardbc"]),
                "ld_full": _extract(saved_ts["ld_full"]),
            },
            "fair_parity": {
                "score_logpde_hardbc": {**_extract(sc_met), "train_time_s": sc_met["train_time_s"]},
                "piratenet_hjb_hardbc": {**_extract(ph_met), "train_time_s": ph_met["train_time_s"]},
            },
        }
        print(
            f"[{bench.upper()} Fair-Parity seed={seed}] "
            f"Score-HardBC: {results[bench]['saved_seed42']['score_logpde_hardbc']['lre_tail']:.4f} -> {sc_met['lre_1e-6_1e-4']:.4f} | "
            f"Pirate-HardBC: {results[bench]['saved_seed42']['piratenet_hjb_hardbc']['lre_tail']:.4f} -> {ph_met['lre_1e-6_1e-4']:.4f} | "
            f"LD-Full: {results[bench]['saved_seed42']['ld_full']['lre_tail']:.4f}"
        )
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["gobet", "b4_offaxis", "fair_parity", "breakeven_sync", "fair_parity_shard", "fair_parity_agg"])
    parser.add_argument("--benches", default="b1,b2,b3,b4")
    parser.add_argument("--bench", default="b1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="42,142,242")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--model", default="both", choices=["both", "score", "pirate", "cheby"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-file", default="results/revision_fair_parity_baselines.json")
    args = parser.parse_args()
    torch.set_num_threads(int(args.threads))
    device = torch.device("cpu")
    set_seed(42)
    if args.task == "gobet":
        task_gobet(device)
    elif args.task == "b4_offaxis":
        task_b4_offaxis(device)
    elif args.task == "breakeven_sync":
        task_breakeven_sync(device)
    elif args.task == "fair_parity_shard":
        task_fair_parity_shard(device, args.bench.strip().lower(), int(args.seed), model_which=args.model, force=bool(args.force))
    elif args.task == "fair_parity_agg":
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        task_fair_parity_agg(seeds)
    elif args.task == "fair_parity":
        benches = [b.strip().lower() for b in args.benches.split(",") if b.strip()]
        task_fair_parity(device, benches, ROOT / args.out_file)


if __name__ == "__main__":
    main()
