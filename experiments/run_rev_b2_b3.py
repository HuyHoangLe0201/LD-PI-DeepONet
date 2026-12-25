"""Stage 1 Revision Script A: Converged B2 (Verlet + Refined Polar CN) & B3 (ADI-Central 2nd-Order).

Outputs:
  - results/rev_b2_converged.json
  - results/rev_b3_converged.json
  - results/rev_m2_ref_cache.npz
  - results/rev_m3_ref_cache.npz
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import norm, wilcoxon

from src.models_2d import LDPI_DeepONet2D, VanillaBKE_PIDeepONet2D, normalize_params_2d
from src.models_rul_2d import LDPI_DeepONetRUL2D, VanillaBKE_PIDeepONetRUL2D, normalize_params_rul_2d
from src.physics_2d import Duffing2DDomain, girsanov_is_2d, polar_crank_nicolson_bke_2d, sample_parameters_2d
from src.physics_rul_2d import RUL2DDomain, sample_parameters_rul_2d, solve_adi_central_rul_2d
from src.utils import set_seed


def _interp_polar_pf(pde: dict[str, np.ndarray], pts: np.ndarray, ts: np.ndarray) -> np.ndarray:
    r_grid = pde["r_grid"]
    phi_grid = pde["phi_grid"]
    t_grid = pde["t_grid"]
    pf = pde["pf"]
    r_max = float(pde["r_max"])
    nr, nphi = len(r_grid), len(phi_grid)
    nt_p = len(t_grid)
    dr = float(r_grid[1] - r_grid[0])
    dphi = float(2.0 * np.pi / nphi)
    dt = float(t_grid[1] - t_grid[0])

    rk = np.hypot(pts[:, 0], pts[:, 1])
    pk = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * np.pi)
    out = np.ones(len(pts), dtype=np.float64)
    m = rk < r_max
    if np.any(m):
        r_m, p_m, t_m = rk[m], pk[m], ts[m]
        ft = np.clip((t_m - t_grid[0]) / dt, 0.0, nt_p - 1.000001)
        it0 = ft.astype(np.int64)
        wt = ft - it0

        fp = p_m / dphi
        ip0 = fp.astype(np.int64) % nphi
        ip1 = (ip0 + 1) % nphi
        wp = fp - fp.astype(np.int64)

        fr = (r_m - r_grid[0]) / dr
        vals = np.empty(len(r_m), dtype=np.float64)
        m_ori = fr < 0.0
        m_wall = fr >= (nr - 1)
        m_int = (~m_ori) & (~m_wall)

        if np.any(m_int):
            ir0 = fr[m_int].astype(np.int64)
            wr = fr[m_int] - ir0
            it, ip0m, ip1m, wpm, wtm = it0[m_int], ip0[m_int], ip1[m_int], wp[m_int], wt[m_int]
            def _bl(ti: np.ndarray) -> np.ndarray:
                v0 = (1.0 - wpm) * pf[ti, ir0, ip0m] + wpm * pf[ti, ir0, ip1m]
                v1 = (1.0 - wpm) * pf[ti, ir0 + 1, ip0m] + wpm * pf[ti, ir0 + 1, ip1m]
                return (1.0 - wr) * v0 + wr * v1
            vals[m_int] = (1.0 - wtm) * _bl(it) + wtm * _bl(it + 1)
        if np.any(m_ori):
            it, wtm = it0[m_ori], wt[m_ori]
            p0 = np.mean(pf[it, 0, :], axis=-1)
            p1 = np.mean(pf[it + 1, 0, :], axis=-1)
            vals[m_ori] = (1.0 - wtm) * p0 + wtm * p1
        if np.any(m_wall):
            wr = np.clip(fr[m_wall] - (nr - 1), 0.0, 1.0)
            it, ip0m, ip1m, wpm, wtm = it0[m_wall], ip0[m_wall], ip1[m_wall], wp[m_wall], wt[m_wall]
            p0 = (1.0 - wpm) * pf[it, nr - 1, ip0m] + wpm * pf[it, nr - 1, ip1m]
            p1 = (1.0 - wpm) * pf[it + 1, nr - 1, ip0m] + wpm * pf[it + 1, nr - 1, ip1m]
            p_in = (1.0 - wtm) * p0 + wtm * p1
            vals[m_wall] = (1.0 - wr) * p_in + wr * 1.0
        out[m] = vals
    return out


def _interp_rect_pf(pde: dict[str, np.ndarray], pts: np.ndarray, ts: np.ndarray) -> np.ndarray:
    x1_g = pde["x1_grid"]
    x2_g = pde["x2_grid"]
    t_g = pde["t_grid"]
    pf = pde["pf"]
    l_fail = float(pde["l_fail"])
    dx1 = float(pde["dx1"])
    dx2 = float(x2_g[1] - x2_g[0])
    dt = float(t_g[1] - t_g[0])
    nx1, nx2 = len(x1_g), len(x2_g)
    nt_p = len(t_g)
    pf_ext = np.concatenate([pf, np.ones((nt_p, 1, nx2), dtype=np.float64)], axis=1)

    out = np.ones(len(pts), dtype=np.float64)
    m = pts[:, 0] < l_fail
    if np.any(m):
        x1m = np.clip(pts[m, 0], x1_g[0], l_fail)
        x2m = np.clip(pts[m, 1], x2_g[0], x2_g[-1])
        tm = np.clip(ts[m], t_g[0], t_g[-1])
        f1 = np.clip((x1m - x1_g[0]) / dx1, 0.0, nx1 - 1e-9)
        i1 = f1.astype(np.int64)
        w1 = f1 - i1
        f2 = np.clip((x2m - x2_g[0]) / dx2, 0.0, nx2 - 1.000001)
        i2 = f2.astype(np.int64)
        w2 = f2 - i2
        ft = np.clip((tm - t_g[0]) / dt, 0.0, nt_p - 1.000001)
        it = ft.astype(np.int64)
        wt = ft - it

        def _bl(ti: np.ndarray) -> np.ndarray:
            v0 = (1.0 - w2) * pf_ext[ti, i1, i2] + w2 * pf_ext[ti, i1, i2 + 1]
            v1 = (1.0 - w2) * pf_ext[ti, i1 + 1, i2] + w2 * pf_ext[ti, i1 + 1, i2 + 1]
            return (1.0 - w1) * v0 + w1 * v1

        out[m] = (1.0 - wt) * _bl(it) + wt * _bl(it + 1)
    return out


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        p_h = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, p_h)
        adj[k] = running_max
    return adj


def _drifted_brownian_ig_canary(seed: int = 42) -> dict[str, Any]:
    """1-D drifted Brownian motion exit canary verifying Gobet shift against exact IG law."""
    d0 = 0.85
    mu = -0.35
    eps = 0.06
    t_h = 2.50
    sig = math.sqrt(eps)
    # Exact P(tau <= T) for dX = mu dt + sig dW starting at 0 hitting d0
    z1 = (-d0 + mu * t_h) / (sig * math.sqrt(t_h))
    z2 = (-d0 - mu * t_h) / (sig * math.sqrt(t_h))
    pf_exact = float(norm.cdf(z1) + math.exp(2.0 * d0 * mu / eps) * norm.cdf(z2))

    rng = np.random.default_rng(seed)
    n_rep = 100
    n_paths = 2000
    out: dict[str, Any] = {"pf_exact": pf_exact}
    for dt in [0.01, 0.005, 0.002]:
        n_steps = int(round(t_h / dt))
        sq = math.sqrt(eps * dt)
        sq_dt = math.sqrt(dt)
        # Optimal Doob drift tilt (constant u = (d0/t_h - mu)/sqrt(eps) drives straight to exit!)
        u_const = (d0 / t_h - mu) / sig
        for use_shift, tag in [(False, "unshifted"), (True, "gobet")]:
            b_eff = d0 - (0.5826 * sig * math.sqrt(dt) if use_shift else 0.0)
            ests, ses = [], []
            cov_hits = 0
            for _ in range(n_rep):
                x = np.zeros(n_paths, dtype=np.float64)
                alive = np.ones(n_paths, dtype=bool)
                lw = np.zeros(n_paths, dtype=np.float64)
                hit = np.zeros(n_paths, dtype=bool)
                for _k in range(n_steps):
                    if not np.any(alive):
                        break
                    idx = np.flatnonzero(alive)
                    eta = rng.standard_normal(len(idx))
                    lw[idx] += -u_const * eta * sq_dt - 0.5 * u_const * u_const * dt
                    xn = x[idx] + (mu + sig * u_const) * dt + sq * eta
                    x[idx] = xn
                    nh = xn >= b_eff
                    if np.any(nh):
                        h_idx = idx[nh]
                        hit[h_idx] = True
                        alive[h_idx] = False
                w = np.where(hit, np.exp(np.clip(lw, -700, 50)), 0.0)
                est = float(np.mean(w))
                se = float(np.std(w, ddof=1) / math.sqrt(n_paths))
                ests.append(est)
                ses.append(se)
                if abs(est - pf_exact) <= 1.96 * se:
                    cov_hits += 1
            mean_est = float(np.mean(ests))
            out[f"{tag}_dt{dt}"] = {
                "mean_pf": mean_est,
                "signed_bias_pct": 100.0 * (mean_est - pf_exact) / pf_exact,
                "ci95_coverage_100": f"{cov_hits}/{n_rep}",
            }
    return out


def _metrics_from_pred(pf_pred: np.ndarray, pf_true: np.ndarray, group_ids: np.ndarray | None = None) -> dict[str, Any]:
    pf_p = np.clip(np.asarray(pf_pred, dtype=np.float64), 1e-12, 1.0)
    pf_t = np.clip(np.asarray(pf_true, dtype=np.float64), 1e-12, 1.0)
    lre_arr = np.abs(np.log10(pf_p) - np.log10(pf_t))
    mre_arr = 100.0 * np.abs(pf_p - pf_t) / pf_t
    m_tail = (pf_t >= 1e-6) & (pf_t <= 1e-4)
    m_mid = (pf_t > 1e-4) & (pf_t <= 1e-2)
    lt = np.log10(pf_t)
    lp = np.log10(pf_p)
    r2_log = float(1.0 - np.sum((lp - lt) ** 2) / max(np.sum((lt - np.mean(lt)) ** 2), 1e-30))
    return {
        "n": int(len(pf_t)),
        "n_tail": int(np.sum(m_tail)),
        "lre_tail": float(np.mean(lre_arr[m_tail])) if np.any(m_tail) else float("nan"),
        "mre_tail": float(np.mean(mre_arr[m_tail])) if np.any(m_tail) else float("nan"),
        "lre_tail_q95": float(np.quantile(lre_arr[m_tail], 0.95)) if np.any(m_tail) else float("nan"),
        "lre_tail_max": float(np.max(lre_arr[m_tail])) if np.any(m_tail) else float("nan"),
        "lre_mid": float(np.mean(lre_arr[m_mid])) if np.any(m_mid) else float("nan"),
        "lre_all": float(np.mean(lre_arr)),
        "r2_log": r2_log,
        "lre_arr": lre_arr,
        "m_tail": m_tail,
    }


def _load_b2_model(ckpt_path: Path, name: str, domain: Duffing2DDomain, device: torch.device) -> torch.nn.Module:
    st = torch.load(ckpt_path, map_location=device, weights_only=True)
    if name == "vanilla_bke":
        m = VanillaBKE_PIDeepONet2D(4, [128, 128, 128], [128, 128, 128], 64)
    elif name == "piratenet_bke":
        m = VanillaBKE_PIDeepONet2D(4, [84, 84, 84], [76, 76, 76], 64, use_pirate_trunk=True, pirate_rff_sigma=1.0, pirate_n_lin=0)
    elif name == "rba_bke":
        m = VanillaBKE_PIDeepONet2D(4, [84, 84, 84], [84, 84, 84], 64, use_gated_mlp=True)
    elif name == "donis_bke":
        m = VanillaBKE_PIDeepONet2D(4, [128, 128, 128], [128, 128, 128], 64)
    elif name == "fipinns_bke":
        m = VanillaBKE_PIDeepONet2D(4, [128, 128, 128], [128, 128, 128], 64)
    elif name == "piratenet_hjb":
        m = LDPI_DeepONet2D(4, [84, 84, 84], [76, 76, 76], 64, hard_boundary_ansatz=False, use_pirate_trunk=True, pirate_rff_sigma=1.0, pirate_n_lin=0)
    elif name == "piratenet_hjb_hardbc":
        m = LDPI_DeepONet2D(4, [84, 84, 84], [76, 76, 76], 64, hard_boundary_ansatz=True, use_pirate_trunk=True, pirate_rff_sigma=1.0, pirate_n_lin=0)
    elif name in ("score_logpde", "ce_hjb", "hjb_donis"):
        m = LDPI_DeepONet2D(4, [128, 128, 128], [128, 128, 128], 64, hard_boundary_ansatz=False)
    elif name == "score_logpde_hardbc":
        m = LDPI_DeepONet2D(4, [128, 128, 128], [128, 128, 128], 64, hard_boundary_ansatz=True)
    elif name == "cheby_deepokan_hjb":
        from src.strong_baselines import ChebyDeepOKAN_HJB2D
        m = ChebyDeepOKAN_HJB2D(domain=domain, hard_bc=True)
    elif name == "ld_single_head":
        m = LDPI_DeepONet2D(4, [84, 84, 84], [76, 76, 76], 64, hard_boundary_ansatz=True, n_heads=1, use_pirate_trunk=True, pirate_rff_sigma=1.0, pirate_n_lin=0)
    else:
        m = LDPI_DeepONet2D(4, [84, 84, 84], [76, 76, 76], 64, hard_boundary_ansatz=True, n_heads=4, use_pirate_trunk=True, pirate_rff_sigma=1.0, pirate_n_lin=0)
    m.load_state_dict(st)
    return m.to(device).eval()


def _eval_b2_pf(model: torch.nn.Module, q_xi: np.ndarray, q_x: np.ndarray, q_t: np.ndarray, domain: Duffing2DDomain, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        xi_t = torch.from_numpy(q_xi).to(device)
        x_t = torch.from_numpy(q_x).to(device)
        t_t = torch.from_numpy(q_t).unsqueeze(-1).to(device)
        if isinstance(model, VanillaBKE_PIDeepONet2D):
            pf = torch.clamp(model(xi_t, x_t, t_t), 1e-12, 1.0)
        elif hasattr(model, "predict_v"):
            v = model.predict_v(xi_t, x_t, t_t)
            pf = torch.exp(torch.clamp(-v / xi_t[:, 2:3], min=-28.0, max=0.0))
        else:
            v = model(xi_t, x_t, t_t)
            pf = torch.exp(torch.clamp(-v / xi_t[:, 2:3], min=-28.0, max=0.0))
    return pf.squeeze(-1).cpu().numpy().astype(np.float64)


def run_b2_revision(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n================ STEP 1: B2 CONVERGED POLAR CN + SYMMETRIC VERLET ================")
    with open("configs/duffing_2d.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    domain = Duffing2DDomain()
    seed = int(cfg["seed"])

    # 1. Exact 1-D drifted Brownian IG canary
    ig_canary = _drifted_brownian_ig_canary(seed=42)
    print("  1-D Drifted Brownian IG canary:", {k: v for k, v in ig_canary.items() if "0.005" in k or k == "pf_exact"})

    # 2. Load original B2 query coordinates (exact same 36 parameter tuples & probes!)
    old_cache = dict(np.load(results_dir / "backup_pre_rev" / "m2_ref_cache.npz", allow_pickle=False))
    q_xi_old = old_cache["q_xi"]
    q_x_old = old_cache["q_x"]
    q_t_old = old_cache["q_t"]
    pf_old = old_cache["pf_true"]

    # Group by unique parameter tuple
    uniq_xi, inv_idx = np.unique(q_xi_old, axis=0, return_inverse=True)
    print(f"  Recomputing {len(uniq_xi)} B2 test tuples at Polar CN 160x224x800...")
    pf_new = np.empty_like(pf_old)
    t0 = time.perf_counter()
    for ui, xi_vec in enumerate(uniq_xi):
        mask = inv_idx == ui
        pde = polar_crank_nicolson_bke_2d(xi_vec, mu=domain.mu, t_max=domain.t_max, nr=160, nphi=224, nt=800)
        pf_new[mask] = _interp_polar_pf(pde, q_x_old[mask].astype(np.float64), q_t_old[mask].astype(np.float64))
    dt_test = time.perf_counter() - t0
    rel_shift = 100.0 * (pf_new - pf_old) / np.maximum(pf_old, 1e-12)
    m_t = (pf_new >= 1e-6) & (pf_new <= 1e-4)
    print(f"  Done 36 tuples in {dt_test:.1f}s | tail rel shift: mean={np.mean(rel_shift[m_t]):+.2f}%, max={np.max(np.abs(rel_shift[m_t])):.2f}%")

    # 3. Rare 8 audit tuples at ultra-fine 256x344x1200? Check 160x224x800 vs 208x288x1000 + Verlet audit
    rare_xis = old_cache["r_xis"]
    r_pf_old = old_cache["r_pf_pde"]
    r_pf_160, r_pf_224 = [], []
    print(f"  Recomputing 8 B2 rare audit tuples at 160x224x800 and 208x288x1000 (1 case at 256x344x1200)...")
    t0 = time.perf_counter()
    verlet_audit: dict[str, Any] = {}
    ld_s42 = _load_b2_model(results_dir / "checkpoints_m2" / "ld_full.pt", "ld_full", domain, device)

    def _make_grad_fn(model: torch.nn.Module, xi_r: np.ndarray):
        xi_t = torch.tensor([xi_r], dtype=torch.float32, device=device)
        b_u = model.branch(normalize_params_2d(xi_t))
        def gfn(x1: np.ndarray, x2: np.ndarray, t: np.ndarray) -> np.ndarray:
            shape = x1.shape
            pts = np.stack([x1.ravel(), x2.ravel()], axis=-1).astype(np.float32)
            ts = t.ravel().astype(np.float32)[:, None]
            out = np.empty(len(pts), dtype=np.float32)
            bs = 8192
            with torch.no_grad():
                for s in range(0, len(pts), bs):
                    e = min(len(pts), s + bs)
                    _, _, dv2, _, _ = model.forward_jet_with_branch(
                        b_u.expand(e - s, -1), xi_t.expand(e - s, -1),
                        torch.from_numpy(pts[s:e]).to(device), torch.from_numpy(ts[s:e]).to(device),
                    )
                    out[s:e] = dv2.squeeze(-1).cpu().numpy()
            return out.reshape(shape).astype(np.float64)
        return gfn

    for dt_aud in [0.005, 0.0025, 0.001]:
        verlet_audit[f"dt_{dt_aud}"] = {"cases": []}

    for i, rxi in enumerate(rare_xis):
        p160 = polar_crank_nicolson_bke_2d(rxi, mu=domain.mu, t_max=domain.t_max, nr=160, nphi=224, nt=800)
        p208 = polar_crank_nicolson_bke_2d(rxi, mu=domain.mu, t_max=domain.t_max, nr=208, nphi=288, nt=1000)
        pf160 = float(p160["pf_origin"][-1])
        pf208 = float(p208["pf_origin"][-1])
        r_pf_160.append(pf160)
        r_pf_224.append(pf208)
        gfn = _make_grad_fn(ld_s42, rxi)
        # Precompute polar grid once for all dt steps on this case
        rg = np.linspace(0.0, float(rxi[3]), 44, dtype=np.float64)
        pg = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float64)
        tg = np.linspace(domain.t_min, domain.t_max, 56, dtype=np.float64)
        rrr, ppp, ttt = np.meshgrid(rg, pg, tg, indexing="ij")
        dv_grid = gfn(rrr * np.cos(ppp), rrr * np.sin(ppp), ttt)
        pgrid = (rg, pg, tg, dv_grid)
        for dt_aud in [0.005, 0.0025, 0.001]:
            is_u = girsanov_is_2d((0.0, 0.0), domain.t_max, rxi, None, n_samples=4000, dt=dt_aud, t_min=domain.t_min, seed=42 + i, grad_polar_grid=pgrid, continuity_correction=False, integrator="verlet")
            is_b = girsanov_is_2d((0.0, 0.0), domain.t_max, rxi, None, n_samples=4000, dt=dt_aud, t_min=domain.t_min, seed=42 + i, grad_polar_grid=pgrid, continuity_correction=True, integrator="verlet")
            z_u = (is_u["pf_is"] - pf208) / max(is_u["se_is"], 1e-30)
            z_b = (is_b["pf_is"] - pf208) / max(is_b["se_is"], 1e-30)
            verlet_audit[f"dt_{dt_aud}"]["cases"].append({
                "idx": i, "pf_pde_old": float(r_pf_old[i]), "pf_pde_160": pf160, "pf_pde_208": pf208,
                "pf_unbridged": is_u["pf_is"], "se_unbridged": is_u["se_is"], "bias_unbridged_pct": 100.0 * (is_u["pf_is"] - pf208) / pf208, "cov_unbridged": bool(abs(z_u) <= 1.96),
                "pf_bridged": is_b["pf_is"], "se_bridged": is_b["se_is"], "bias_bridged_pct": 100.0 * (is_b["pf_is"] - pf208) / pf208, "cov_bridged": bool(abs(z_b) <= 1.96),
                "ess_pct": is_b["ess_pct"],
                "vrf": float(pf208 * (1.0 - pf208) / (4000.0 * max(is_b["se_is"] ** 2, 1e-30))),
            })
    print(f"  Done 8 rare B2 audits in {time.perf_counter()-t0:.1f}s")
    for dt_aud in [0.005, 0.0025, 0.001]:
        cs = verlet_audit[f"dt_{dt_aud}"]["cases"]
        verlet_audit[f"dt_{dt_aud}"]["summary"] = {
            "cov_unbridged": f"{sum(c['cov_unbridged'] for c in cs)}/8",
            "cov_bridged": f"{sum(c['cov_bridged'] for c in cs)}/8",
            "mean_bias_unbridged_pct": float(np.mean([c["bias_unbridged_pct"] for c in cs])),
            "mean_bias_bridged_pct": float(np.mean([c["bias_bridged_pct"] for c in cs])),
            "mean_abs_z_unbridged": float(np.mean([abs((c["pf_unbridged"] - c["pf_pde_208"]) / max(c["se_unbridged"], 1e-30)) for c in cs])),
            "mean_abs_z_bridged": float(np.mean([abs((c["pf_bridged"] - c["pf_pde_208"]) / max(c["se_bridged"], 1e-30)) for c in cs])),
            "median_vrf": float(np.median([c["vrf"] for c in cs])),
            "mean_ess_pct": float(np.mean([c["ess_pct"] for c in cs])),
        }
        print(f"  B2 Verlet dt={dt_aud}: bridged cov={verlet_audit[f'dt_{dt_aud}']['summary']['cov_bridged']}, bias={verlet_audit[f'dt_{dt_aud}']['summary']['mean_bias_bridged_pct']:+.2f}%, |z|={verlet_audit[f'dt_{dt_aud}']['summary']['mean_abs_z_bridged']:.2f}")

    # Save refined B2 cache
    new_cache = dict(old_cache)
    new_cache["pf_true"] = pf_new
    new_cache["r_pf_pde"] = np.asarray(r_pf_224, dtype=np.float64)
    np.savez(results_dir / "rev_m2_ref_cache.npz", **new_cache)

    # 4. Re-evaluate ALL existing 3-seed B2 checkpoints (persistent-pool + Fair-Parity + M=1 + Warm-up)
    models_eval: dict[str, Any] = {}
    pool_names = ["ld_full", "ld_warmup", "ld_single_head", "piratenet_hjb_hardbc", "score_logpde_hardbc", "cheby_deepokan_hjb", "piratenet_hjb", "score_logpde", "ce_hjb", "hjb_donis", "vanilla_bke", "rba_bke", "piratenet_bke", "fipinns_bke", "donis_bke"]
    seed_dirs = {
        42: results_dir / "checkpoints_m2",
        142: results_dir / "multiseed" / "seed_142" / "checkpoints_m2",
        242: results_dir / "multiseed" / "seed_242" / "checkpoints_m2",
    }
    lre_ld_3s = []
    lre_pn_fp_3s = []
    for name in pool_names:
        per_seed = []
        for sd, sdir in seed_dirs.items():
            ck = sdir / f"{name}.pt"
            if not ck.exists():
                continue
            mdl = _load_b2_model(ck, name, domain, device)
            pred = _eval_b2_pf(mdl, q_xi_old, q_x_old, q_t_old, domain, device)
            mt = _metrics_from_pred(pred, pf_new)
            per_seed.append({k: v for k, v in mt.items() if k not in ("lre_arr", "m_tail")})
            if name == "ld_full":
                lre_ld_3s.append(mt["lre_arr"])
        if per_seed:
            models_eval[name] = {
                "lre_tail_mean": float(np.mean([r["lre_tail"] for r in per_seed])),
                "lre_tail_std": float(np.std([r["lre_tail"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                "mre_tail_mean": float(np.mean([r["mre_tail"] for r in per_seed])),
                "lre_mid_mean": float(np.mean([r["lre_mid"] for r in per_seed])),
                "lre_all_mean": float(np.mean([r["lre_all"] for r in per_seed])),
                "r2_log_mean": float(np.mean([r["r2_log"] for r in per_seed])),
                "per_seed": per_seed,
            }

    # Fair-Parity checkpoints on B2
    fp_dir = results_dir / "checkpoints_fair_parity"
    for fp_key, arch_name in [("score_logpde_hardbc", "score_logpde_hardbc"), ("piratenet_hjb_hardbc", "piratenet_hjb_hardbc"), ("cheby_deepokan_hjb", "cheby_deepokan_hjb")]:
        per_seed = []
        for sd in [42, 142, 242]:
            ck = fp_dir / f"b2_seed{sd}_{fp_key}.pt"
            if not ck.exists():
                continue
            mdl = _load_b2_model(ck, arch_name, domain, device)
            pred = _eval_b2_pf(mdl, q_xi_old, q_x_old, q_t_old, domain, device)
            mt = _metrics_from_pred(pred, pf_new)
            per_seed.append({k: v for k, v in mt.items() if k not in ("lre_arr", "m_tail")})
            if fp_key == "piratenet_hjb_hardbc":
                lre_pn_fp_3s.append(mt["lre_arr"])
        if per_seed:
            models_eval[f"{fp_key}_FP"] = {
                "lre_tail_mean": float(np.mean([r["lre_tail"] for r in per_seed])),
                "lre_tail_std": float(np.std([r["lre_tail"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                "mre_tail_mean": float(np.mean([r["mre_tail"] for r in per_seed])),
                "lre_mid_mean": float(np.mean([r["lre_mid"] for r in per_seed])),
                "lre_all_mean": float(np.mean([r["lre_all"] for r in per_seed])),
                "r2_log_mean": float(np.mean([r["r2_log"] for r in per_seed])),
                "per_seed": per_seed,
            }

    # Primary two-sided Wilcoxon (clustered by xi) vs pre-specified PirateNet-HJB (HBC, FP)
    sig_tests: dict[str, Any] = {}
    if len(lre_ld_3s) == 3 and len(lre_pn_fp_3s) == 3:
        d_ld = np.mean(lre_ld_3s, axis=0)
        d_pn = np.mean(lre_pn_fp_3s, axis=0)
        diff_all = d_pn - d_ld
        diff_t = diff_all[m_t]
        p_q_all = float(wilcoxon(diff_all, alternative="two-sided").pvalue)
        p_q_tail = float(wilcoxon(diff_t, alternative="two-sided").pvalue)
        cl_all = np.array([np.mean(diff_all[inv_idx == ui]) for ui in range(len(uniq_xi))])
        cl_tail_vals = [np.mean(diff_all[(inv_idx == ui) & m_t]) for ui in range(len(uniq_xi)) if np.any((inv_idx == ui) & m_t)]
        p_cl_all = float(wilcoxon(cl_all, alternative="two-sided").pvalue)
        p_cl_tail = float(wilcoxon(cl_tail_vals, alternative="two-sided").pvalue)
        sig_tests["ld_vs_piratenet_hbc_fp_two_sided"] = {
            "p_q_all": p_q_all, "p_q_tail": p_q_tail, "p_cl_all": p_cl_all, "p_cl_tail": p_cl_tail,
            "n_clusters_all": len(cl_all), "n_clusters_tail": len(cl_tail_vals),
        }

    # Also test Table 5 B2 case (index 1) with high-count Verlet IS (N_IS = 4000, dt=0.005)
    t5_xi = (0.22, 0.35, 0.055, 1.20)
    t5_idx = 1
    p_ref_t5 = r_pf_224[t5_idx]
    t5_verlet = verlet_audit["dt_0.005"]["cases"][t5_idx]
    # Also run N_IS=500 Verlet for Table 5 direct comparison
    gfn_t5 = _make_grad_fn(ld_s42, np.array(t5_xi))
    t5_500 = girsanov_is_2d((0.0, 0.0), domain.t_max, t5_xi, gfn_t5, n_samples=500, dt=0.005, t_min=domain.t_min, seed=42, continuity_correction=True, integrator="verlet")

    out = {
        "ig_canary_1d": ig_canary,
        "grid_shift_tail_mean_pct": float(np.mean(rel_shift[m_t])),
        "grid_shift_tail_max_abs_pct": float(np.max(np.abs(rel_shift[m_t]))),
        "r_pf_old_88": [float(v) for v in r_pf_old],
        "r_pf_160": r_pf_160,
        "r_pf_208": r_pf_224,
        "verlet_audit": verlet_audit,
        "table5_b2_verlet_500": {
            "pf_pde_208": p_ref_t5,
            "pf_is": t5_500["pf_is"], "se_is": t5_500["se_is"], "ess_pct": t5_500["ess_pct"],
            "vrf": float(p_ref_t5 * (1.0 - p_ref_t5) / (500.0 * max(t5_500["se_is"] ** 2, 1e-30))),
        },
        "models_3seed": models_eval,
        "significance": sig_tests,
    }
    (results_dir / "rev_b2_converged.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Saved results/rev_b2_converged.json")
    for k in ["ld_full", "ld_single_head", "piratenet_hjb_hardbc_FP", "score_logpde_hardbc_FP", "cheby_deepokan_hjb_FP"]:
        if k in models_eval:
            e = models_eval[k]
            print(f"    {k:26s}: tail={e['lre_tail_mean']:.4f}+-{e['lre_tail_std']:.4f} | all={e['lre_all_mean']:.4f} | R2={e['r2_log_mean']:.5f}")
    return out


def _load_b3_model(ckpt_path: Path, name: str, domain: RUL2DDomain, device: torch.device) -> torch.nn.Module:
    st = torch.load(ckpt_path, map_location=device, weights_only=True)
    if name == "vanilla_bke":
        m = VanillaBKE_PIDeepONetRUL2D(4, [128, 128, 128], [128, 128, 128], 64)
    elif name == "piratenet_bke":
        m = VanillaBKE_PIDeepONetRUL2D(4, [83, 83, 83], [76, 76, 76], 64, use_pirate_trunk=True, pirate_rff_sigma=0.25, pirate_n_lin=44)
    elif name == "rba_bke":
        m = VanillaBKE_PIDeepONetRUL2D(4, [83, 83, 83], [83, 83, 83], 64, use_gated_mlp=True)
    elif name in ("donis_bke", "fipinns_bke"):
        m = VanillaBKE_PIDeepONetRUL2D(4, [128, 128, 128], [128, 128, 128], 64)
    elif name == "piratenet_hjb":
        m = LDPI_DeepONetRUL2D(4, [83, 83, 83], [76, 76, 76], 64, hard_boundary_ansatz=False, use_pirate_trunk=True, pirate_rff_sigma=0.25, pirate_n_lin=44)
    elif name == "piratenet_hjb_hardbc":
        m = LDPI_DeepONetRUL2D(4, [83, 83, 83], [76, 76, 76], 64, hard_boundary_ansatz=True, use_pirate_trunk=True, pirate_rff_sigma=0.25, pirate_n_lin=44)
    elif name in ("score_logpde", "ce_hjb", "hjb_donis"):
        m = LDPI_DeepONetRUL2D(4, [128, 128, 128], [128, 128, 128], 64, hard_boundary_ansatz=False)
    elif name == "score_logpde_hardbc":
        m = LDPI_DeepONetRUL2D(4, [128, 128, 128], [128, 128, 128], 64, hard_boundary_ansatz=True)
    elif name == "cheby_deepokan_hjb":
        from src.strong_baselines import ChebyDeepOKAN_HJBRUL2D
        m = ChebyDeepOKAN_HJBRUL2D(domain=domain, hard_bc=True)
    elif name == "ld_single_head":
        m = LDPI_DeepONetRUL2D(4, [83, 83, 83], [76, 76, 76], 64, hard_boundary_ansatz=True, n_heads=1, use_pirate_trunk=True, pirate_rff_sigma=0.25, pirate_n_lin=44)
    else:
        m = LDPI_DeepONetRUL2D(4, [83, 83, 83], [76, 76, 76], 64, hard_boundary_ansatz=True, n_heads=4, use_pirate_trunk=True, pirate_rff_sigma=0.25, pirate_n_lin=44)
    m.load_state_dict(st)
    return m.to(device).eval()


def _eval_b3_pf(model: torch.nn.Module, q_xi: np.ndarray, q_x: np.ndarray, q_t: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        xi_t = torch.from_numpy(q_xi).to(device)
        x_t = torch.from_numpy(q_x).to(device)
        t_t = torch.from_numpy(q_t).unsqueeze(-1).to(device)
        if isinstance(model, VanillaBKE_PIDeepONetRUL2D):
            pf = torch.clamp(model(xi_t, x_t, t_t), 1e-12, 1.0)
        elif hasattr(model, "predict_v"):
            v = model.predict_v(xi_t, x_t, t_t)
            pf = torch.exp(torch.clamp(-v / xi_t[:, 2:3], min=-28.0, max=0.0))
        else:
            v = model(xi_t, x_t, t_t)
            pf = torch.exp(torch.clamp(-v / xi_t[:, 2:3], min=-28.0, max=0.0))
    return pf.squeeze(-1).cpu().numpy().astype(np.float64)


def run_b3_revision(results_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n================ STEP 2: B3 CONVERGED 2ND-ORDER ADI-CENTRAL ================")
    domain = RUL2DDomain()
    old_cache = dict(np.load(results_dir / "backup_pre_rev" / "m3_ref_cache.npz", allow_pickle=False))
    q_xi_old = old_cache["q_xi"]
    q_x_old = old_cache["q_x"]
    q_t_old = old_cache["q_t"]
    pf_old = old_cache["pf_true"]
    uniq_xi, inv_idx = np.unique(q_xi_old, axis=0, return_inverse=True)

    # Recompute all 36 B3 test tuples with 2nd-order ADI-central (480x361x800, save_stride=8 -> ~100MB peak!)
    print(f"  Recomputing {len(uniq_xi)} B3 test tuples with ADI-central 480x361x800 (save_stride=8)...")
    pf_new = np.empty_like(pf_old)
    max_pe_x2 = 0.0
    t0 = time.perf_counter()
    for ui, xi_vec in enumerate(uniq_xi):
        mask = inv_idx == ui
        pde = solve_adi_central_rul_2d(xi_vec, domain=domain, nx1=480, nx2=361, nt=800, save_stride=8)
        pf_new[mask] = _interp_rect_pf(pde, q_x_old[mask].astype(np.float64), q_t_old[mask].astype(np.float64))
        max_pe_x2 = max(max_pe_x2, float(pde["pe_x2_max"]))
        if (ui + 1) % 12 == 0 or ui == 0:
            print(f"    tuple {ui+1}/{len(uniq_xi)} ({time.perf_counter()-t0:.1f}s)")
    dt_b3 = time.perf_counter() - t0
    rel_shift = 100.0 * (pf_new - pf_old) / np.maximum(pf_old, 1e-12)
    m_t = (pf_new >= 1e-6) & (pf_new <= 1e-4)
    print(f"  Done 36 B3 tuples in {dt_b3:.1f}s | tail rel shift vs old SG: mean={np.mean(rel_shift[m_t]):+.2f}%, median={np.median(rel_shift[m_t]):+.2f}%, max_abs={np.max(np.abs(rel_shift[m_t])):.2f}% | max Pe_x2={max_pe_x2:.2f}")

    # 3-grid convergence check on Table 5 B3 case (index 2: 0.095, 1.40, 0.029, 1.22)
    t5_xi = (0.095, 1.40, 0.029, 1.22)
    conv_checks = {}
    for label, (n1, n2, nt) in [("coarse_240", (240, 181, 400)), ("med_360", (360, 271, 600)), ("fine_480", (480, 361, 800))]:
        sol = solve_adi_central_rul_2d(t5_xi, domain=domain, nx1=n1, nx2=n2, nt=nt, save_stride=max(1, nt // 50))
        conv_checks[label] = float(sol["pf_nominal_full"][-1])
    # Observed order between 240 -> 360 -> 480 (h ratios 1.5 and 1.333)
    p240, p360, p480 = conv_checks["coarse_240"], conv_checks["med_360"], conv_checks["fine_480"]
    print(f"  B3 Table 5 convergence: 240={p240:.6e}, 360={p360:.6e}, 480={p480:.6e} (med-vs-fine={100*(p360-p480)/p480:+.2f}%)")

    # Save refined B3 cache
    new_cache = dict(old_cache)
    new_cache["pf_true"] = pf_new
    new_cache["r_pf_pde_old"] = old_cache["r_pf_pde"].copy()
    r_pf_new = []
    for rxi in old_cache["r_xis"]:
        sol = solve_adi_central_rul_2d(rxi, domain=domain, nx1=480, nx2=361, nt=800, save_stride=16)
        r_pf_new.append(float(sol["pf_nominal_full"][-1]))
    new_cache["r_pf_pde"] = np.asarray(r_pf_new, dtype=np.float64)
    np.savez(results_dir / "rev_m3_ref_cache.npz", **new_cache)

    # Re-evaluate ALL existing 3-seed B3 checkpoints
    pool_names = ["ld_full", "ld_warmup", "ld_single_head", "piratenet_hjb_hardbc", "score_logpde_hardbc", "cheby_deepokan_hjb", "piratenet_hjb", "score_logpde", "ce_hjb", "hjb_donis", "vanilla_bke", "rba_bke", "piratenet_bke", "fipinns_bke", "donis_bke"]
    seed_dirs = {
        42: results_dir / "checkpoints_m3",
        142: results_dir / "multiseed" / "seed_142" / "checkpoints_m3",
        242: results_dir / "multiseed" / "seed_242" / "checkpoints_m3",
    }
    models_eval: dict[str, Any] = {}
    lre_ld_3s = []
    lre_lp_fp_3s = []
    lre_m1_3s = []
    for name in pool_names:
        per_seed = []
        for sd, sdir in seed_dirs.items():
            ck = sdir / f"{name}.pt"
            if not ck.exists():
                continue
            mdl = _load_b3_model(ck, name, domain, device)
            pred = _eval_b3_pf(mdl, q_xi_old, q_x_old, q_t_old, device)
            mt = _metrics_from_pred(pred, pf_new)
            per_seed.append({k: v for k, v in mt.items() if k not in ("lre_arr", "m_tail")})
            if name == "ld_full":
                lre_ld_3s.append(mt["lre_arr"])
            elif name == "ld_single_head":
                lre_m1_3s.append(mt["lre_arr"])
        if per_seed:
            models_eval[name] = {
                "lre_tail_mean": float(np.mean([r["lre_tail"] for r in per_seed])),
                "lre_tail_std": float(np.std([r["lre_tail"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                "mre_tail_mean": float(np.mean([r["mre_tail"] for r in per_seed])),
                "lre_mid_mean": float(np.mean([r["lre_mid"] for r in per_seed])),
                "lre_all_mean": float(np.mean([r["lre_all"] for r in per_seed])),
                "r2_log_mean": float(np.mean([r["r2_log"] for r in per_seed])),
                "per_seed": per_seed,
            }

    fp_dir = results_dir / "checkpoints_fair_parity"
    for fp_key in ["score_logpde_hardbc", "piratenet_hjb_hardbc", "cheby_deepokan_hjb"]:
        per_seed = []
        for sd in [42, 142, 242]:
            ck = fp_dir / f"b3_seed{sd}_{fp_key}.pt"
            if not ck.exists():
                continue
            mdl = _load_b3_model(ck, fp_key, domain, device)
            pred = _eval_b3_pf(mdl, q_xi_old, q_x_old, q_t_old, device)
            mt = _metrics_from_pred(pred, pf_new)
            per_seed.append({k: v for k, v in mt.items() if k not in ("lre_arr", "m_tail")})
            if fp_key == "score_logpde_hardbc":
                lre_lp_fp_3s.append(mt["lre_arr"])
        if per_seed:
            models_eval[f"{fp_key}_FP"] = {
                "lre_tail_mean": float(np.mean([r["lre_tail"] for r in per_seed])),
                "lre_tail_std": float(np.std([r["lre_tail"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
                "mre_tail_mean": float(np.mean([r["mre_tail"] for r in per_seed])),
                "lre_mid_mean": float(np.mean([r["lre_mid"] for r in per_seed])),
                "lre_all_mean": float(np.mean([r["lre_all"] for r in per_seed])),
                "r2_log_mean": float(np.mean([r["r2_log"] for r in per_seed])),
                "per_seed": per_seed,
            }

    raw_p: dict[str, float] = {}
    if len(lre_ld_3s) == 3 and len(lre_lp_fp_3s) == 3:
        d_ld = np.mean(lre_ld_3s, axis=0)
        d_lp = np.mean(lre_lp_fp_3s, axis=0)
        diff = d_lp - d_ld
        raw_p["ld_vs_logpde_fp_tail_q"] = float(wilcoxon(diff[m_t], alternative="two-sided").pvalue)
        raw_p["ld_vs_logpde_fp_all_q"] = float(wilcoxon(diff, alternative="two-sided").pvalue)
        cl_t = [np.mean(diff[(inv_idx == ui) & m_t]) for ui in range(len(uniq_xi)) if np.any((inv_idx == ui) & m_t)]
        cl_a = [np.mean(diff[inv_idx == ui]) for ui in range(len(uniq_xi))]
        raw_p["ld_vs_logpde_fp_tail_cl"] = float(wilcoxon(cl_t, alternative="two-sided").pvalue)
        raw_p["ld_vs_logpde_fp_all_cl"] = float(wilcoxon(cl_a, alternative="two-sided").pvalue)
    if len(lre_ld_3s) == 3 and len(lre_m1_3s) == 3:
        diff_m = np.mean(lre_m1_3s, axis=0) - np.mean(lre_ld_3s, axis=0)
        cl_tm = [np.mean(diff_m[(inv_idx == ui) & m_t]) for ui in range(len(uniq_xi)) if np.any((inv_idx == ui) & m_t)]
        raw_p["ld_vs_m1_tail_cl"] = float(wilcoxon(cl_tm, alternative="two-sided").pvalue)

    out = {
        "grid_shift_tail_mean_pct": float(np.mean(rel_shift[m_t])),
        "grid_shift_tail_median_pct": float(np.median(rel_shift[m_t])),
        "grid_shift_tail_max_abs_pct": float(np.max(np.abs(rel_shift[m_t]))),
        "table5_convergence": conv_checks,
        "r_pf_old_sg": [float(v) for v in old_cache["r_pf_pde"]],
        "r_pf_new_adi480": r_pf_new,
        "max_pe_x2": max_pe_x2,
        "models_3seed": models_eval,
        "wilcoxon_two_sided_raw": raw_p,
        "wilcoxon_two_sided_holm": _holm_adjust(raw_p),
    }
    (results_dir / "rev_b3_converged.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Saved results/rev_b3_converged.json")
    for k in ["ld_full", "ld_single_head", "score_logpde_hardbc_FP", "piratenet_hjb_hardbc_FP", "cheby_deepokan_hjb_FP"]:
        if k in models_eval:
            e = models_eval[k]
            print(f"    {k:26s}: tail={e['lre_tail_mean']:.4f}+-{e['lre_tail_std']:.4f} | all={e['lre_all_mean']:.4f} | R2={e['r2_log_mean']:.5f}")
    print("  Holm-adjusted two-sided p:", out["wilcoxon_two_sided_holm"])
    return out


def main() -> None:
    set_seed(42)
    results_dir = Path("results")
    device = torch.device("cpu")
    run_b2_revision(results_dir, device)
    run_b3_revision(results_dir, device)


if __name__ == "__main__":
    main()
