"""Reduced-coordinate 1-D and 2-D PDE solvers and model-neutral tight IS for Benchmark B4.

On B4, the collective coordinate s(x) = u_1^T x obeys an almost closed scalar SDE coupled
only weakly to the transverse squared norm r_perp^2 = ||x_perp||_2^2. This module provides:
  1. solve_reduced_1d_b4: 1-D Crank-Nicolson BKE on s in [-b_th, b_th] using the stationary
     OU mean of r_perp^2 (and optional averaged per-coordinate cubic saturation).
  2. solve_reduced_2d_b4: 2-D (s, r_perp^2) moment-closed PDE solver.
  3. neutral_tight_is_b4: Full d-dimensional Gobet-shifted Girsanov IS driven solely by the
     network-independent Reduced-1D-PDE control (eliminating self-proposal blindness).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.physics_nd import CoupledChainDomain, build_sigma_nd_np, drift_nd_np


def _b4_transverse_eigen_moments(
    d: int, kappa: float, eps: float, rho_corr: float = 0.08
) -> tuple[float, float]:
    """Compute exact stationary OU mean of r_perp^2 and per-coordinate variance <x_perp,i^2>."""
    # Cyclic ring eigenvalues for k = 1, ..., d-1 (orthogonal to u_1)
    k = np.arange(1, d, dtype=np.float64)
    lam_k = 1.10 + 4.0 * kappa * (np.sin(np.pi * k / d) ** 2)
    # Sigma_{rho} eigenvalues: (1 - rho) + rho * cos(2*pi*k/d)
    sig_k = (1.0 - rho_corr) + rho_corr * np.cos(2.0 * np.pi * k / d)
    var_k = eps * (sig_k * sig_k) / (2.0 * lam_k)
    r2_mean = float(np.sum(var_k))
    xi_var = r2_mean / max(d, 1)
    return r2_mean, xi_var


def _reduced_fs(
    s: np.ndarray,
    r2: float | np.ndarray,
    delta: float,
    d: int,
    domain: CoupledChainDomain,
    xi_var: float = 0.0,
) -> np.ndarray:
    """Projected collective drift f_s(s, r2) with optional Gauss-Hermite averaged cubic term."""
    s2 = s * s
    s4 = s2 * s2
    denom = 1.0 + s2 + r2
    f_core = (
        -domain.alpha * s
        + domain.beta * s * s2 / (1.0 + s4)
        + delta * s2 / (1.0 + s2)
        - domain.mu_cpl * s * r2 / denom
    )
    if domain.eta_nl != 0.0:
        # 5-point Gauss-Hermite average of x_i^3 / (1 + x_i^2) for x_i ~ N(s/sqrt(d), xi_var)
        gh_x = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287], dtype=np.float64)
        gh_w = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324], dtype=np.float64) / math.sqrt(math.pi)
        inv_sqd = 1.0 / math.sqrt(d)
        mean_x = s * inv_sqd
        std_x = math.sqrt(max(2.0 * xi_var, 0.0))
        f_cub = np.zeros_like(s)
        for gx, gw in zip(gh_x, gh_w):
            xi = mean_x + std_x * gx
            f_cub += gw * (xi * xi * xi) / (1.0 + xi * xi)
        f_core = f_core - domain.eta_nl * math.sqrt(d) * f_cub
    return f_core


def solve_reduced_1d_b4(
    xi: tuple[float, float, float, float] | np.ndarray,
    d: int,
    domain: CoupledChainDomain | None = None,
    ns: int = 400,
    nt: int = 1000,
    r_perp2_override: float | None = None,
    include_cubic_avg: bool = True,
) -> dict[str, np.ndarray]:
    """Solve 1-D reduced absorbing BKE for B4 on s in (-b_th, b_th) via Rannacher-CN."""
    kappa, delta, eps, b_th = map(float, xi)
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    r2_mean, xi_var = _b4_transverse_eigen_moments(d, kappa, eps, dom.rho_corr)
    r2_use = r2_mean if r_perp2_override is None else float(r_perp2_override)
    xi_var_use = xi_var if include_cubic_avg else 0.0

    # Uniform interior grid strictly inside (-b_th, b_th)
    ds = 2.0 * b_th / (ns + 1)
    s_grid = -b_th + (np.arange(1, ns + 1, dtype=np.float64)) * ds
    f_s = _reduced_fs(s_grid, r2_use, delta, d, dom, xi_var=xi_var_use)
    diff = 0.5 * eps

    wp = diff / (ds * ds) + f_s / (2.0 * ds)
    wm = diff / (ds * ds) - f_s / (2.0 * ds)
    w0 = -(wp + wm)

    main_d = w0
    sub_d = wm[1:]
    sup_d = wp[:-1]
    op_l = sp.diags([sub_d, main_d, sup_d], offsets=[-1, 0, 1], format="csc")

    bc_rhs = np.zeros(ns, dtype=np.float64)
    bc_rhs[0] = wm[0]   # P(-b_th) = 1
    bc_rhs[-1] = wp[-1] # P(+b_th) = 1

    dt = dom.t_max / nt
    t_grid = np.linspace(0.0, dom.t_max, nt + 1, dtype=np.float64)
    eye = sp.eye(ns, format="csc")
    lu_cn = spla.splu(eye - 0.5 * dt * op_l)
    m_rhs = eye + 0.5 * dt * op_l

    pf_hist = np.zeros((nt + 1, ns), dtype=np.float64)
    u = np.zeros(ns, dtype=np.float64)
    u = np.clip(lu_cn.solve(u + 0.5 * dt * bc_rhs), 0.0, 1.0)
    u = np.clip(lu_cn.solve(u + 0.5 * dt * bc_rhs), 0.0, 1.0)
    pf_hist[1] = u

    for step in range(1, nt):
        u = np.clip(lu_cn.solve(m_rhs.dot(u) + dt * bc_rhs), 0.0, 1.0)
        pf_hist[step + 1] = u

    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    # Precompute dV/ds with Dirichlet boundary V(+-b_th) = 0
    s_ext = np.concatenate([[-b_th], s_grid, [b_th]])
    v_ext = np.concatenate([np.zeros((nt + 1, 1)), v_hist, np.zeros((nt + 1, 1))], axis=1)
    dv_ds = np.gradient(v_ext, s_ext, axis=1)

    return {
        "s_grid": s_grid,
        "s_ext": s_ext,
        "t_grid": t_grid,
        "pf": pf_hist,
        "v": v_hist,
        "dv_ds_ext": dv_ds,
        "r2_mean": np.float64(r2_mean),
        "xi_var": np.float64(xi_var),
        "b_th": np.float64(b_th),
    }


def interp_reduced_1d_b4(pde: dict[str, np.ndarray], s_q: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of P_f(s, t) from Reduced-1D-PDE solution."""
    b_th = float(pde["b_th"])
    s_ext = pde["s_ext"]
    t_grid = pde["t_grid"]
    pf = pde["pf"]
    nt_p, ns = pf.shape
    ds = float(s_ext[1] - s_ext[0])
    dt = float(t_grid[1] - t_grid[0])

    s_arr = np.asarray(s_q, dtype=np.float64)
    t_arr = np.asarray(t_q, dtype=np.float64)
    out = np.empty_like(s_arr, dtype=np.float64)
    hit = np.abs(s_arr) >= b_th
    out[hit] = 1.0
    m = ~hit
    if np.any(m):
        pf_ext = np.concatenate([np.ones((nt_p, 1)), pf, np.ones((nt_p, 1))], axis=1)
        fs = np.clip((s_arr[m] - s_ext[0]) / ds, 0.0, ns + 1 - 1e-9)
        is0 = fs.astype(np.int64)
        ws = fs - is0
        ft = np.clip((t_arr[m] - t_grid[0]) / dt, 0.0, nt_p - 1 - 1e-9)
        it0 = ft.astype(np.int64)
        wt = ft - it0
        v0 = (1.0 - ws) * pf_ext[it0, is0] + ws * pf_ext[it0, is0 + 1]
        v1 = (1.0 - ws) * pf_ext[it0 + 1, is0] + ws * pf_ext[it0 + 1, is0 + 1]
        out[m] = (1.0 - wt) * v0 + wt * v1
    return out


def solve_reduced_2d_b4(
    xi: tuple[float, float, float, float] | np.ndarray,
    d: int,
    domain: CoupledChainDomain | None = None,
    ns: int = 100,
    nr: int = 36,
    nt: int = 400,
) -> dict[str, np.ndarray]:
    """Solve 2-D moment-closed (s, r_perp^2) absorbing BKE for B4 via Rannacher-BDF2.

    Approximates r_perp^2 as an effective mean-reverting CIR/Gamma process matched to the
    exact ring OU stationary mean and variance:
        dr_perp^2 = 2 * lam_eff * (r2_eq(s) - r_perp^2) dt + 2 * sig_eff * sqrt(eps * r_perp^2) dB.
    """
    kappa, delta, eps, b_th = map(float, xi)
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    r2_mean, xi_var = _b4_transverse_eigen_moments(d, kappa, eps, dom.rho_corr)
    k = np.arange(1, d, dtype=np.float64)
    lam_k = 1.10 + 4.0 * kappa * (np.sin(np.pi * k / d) ** 2)
    sig_k = (1.0 - dom.rho_corr) + dom.rho_corr * np.cos(2.0 * np.pi * k / d)
    var_k = eps * (sig_k * sig_k) / (2.0 * lam_k)
    r2_std = math.sqrt(float(2.0 * np.sum(var_k * var_k)))
    # Effective 1-D CIR matching mean & variance: mean = eps*sig2*(d-1)/(2*lam), var = 2*mean^2/(d-1)
    r2_max = max(r2_mean + 5.5 * r2_std, r2_mean * 2.5, 0.5)

    # Match exact mean r2_mean and variance r2_std^2 via (lam_eff, diff_r_scale)
    lam_eff_base = float(np.mean(lam_k))
    # For dR = 2*lam*(m - R) dt + sqrt(2*a*R) dB, stationary mean = m and var = a*m/(2*lam)
    a_circ = 2.0 * lam_eff_base * (r2_std * r2_std) / max(r2_mean, 1e-12)

    ds = 2.0 * b_th / (ns + 1)
    s_grid = -b_th + np.arange(1, ns + 1, dtype=np.float64) * ds
    r_grid = np.linspace(0.0, r2_max, nr, dtype=np.float64)
    dr = r_grid[1] - r_grid[0]

    ss, rr = np.meshgrid(s_grid, r_grid, indexing="ij")
    f_s = _reduced_fs(ss, rr, delta, d, dom, xi_var=xi_var)
    diff_s = 0.5 * eps

    # Transverse damping increases with s^2/(1 + s^2 + r^2)
    lam_loc = lam_eff_base + dom.mu_cpl * (ss * ss) / (1.0 + ss * ss + rr)
    r2_eq = r2_mean * (lam_eff_base / lam_loc)
    mu_r = 2.0 * lam_loc * (r2_eq - rr)
    diff_r = a_circ * rr

    # Scharfetter-Gummel on r (degenerate at r=0) + central on s
    ws_p = diff_s / (ds * ds) + f_s / (2.0 * ds)
    ws_m = diff_s / (ds * ds) - f_s / (2.0 * ds)
    ws_0 = -(ws_p + ws_m)

    # Upwind on r where diff_r is small
    wr_p = diff_r / (dr * dr) + np.maximum(mu_r, 0.0) / dr
    wr_m = diff_r / (dr * dr) + np.maximum(-mu_r, 0.0) / dr
    wr_0 = -(wr_p + wr_m)

    n_dof = ns * nr
    idx_g = np.arange(n_dof, dtype=np.int64).reshape(ns, nr)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    bc_rhs = np.zeros(n_dof, dtype=np.float64)

    def _add(di: int, dj: int, w: np.ndarray) -> None:
        rs = idx_g.ravel()
        it = np.broadcast_to(np.arange(ns)[:, None] + di, (ns, nr))
        jt = np.broadcast_to(np.arange(nr)[None, :] + dj, (ns, nr))
        wf = w.ravel()
        me = ((it == -1) | (it == ns)).ravel()
        if np.any(me):
            bc_rhs[rs[me]] += wf[me]
        mi = ~me
        ic = np.clip(it, 0, ns - 1)
        jc = np.clip(np.where(jt == -1, 1, np.where(jt == nr, nr - 2, jt)), 0, nr - 1)
        rows.append(rs[mi])
        cols.append(idx_g[ic, jc].ravel()[mi])
        vals.append(wf[mi])

    _add(0, 0, ws_0 + wr_0)
    _add(1, 0, ws_p)
    _add(-1, 0, ws_m)
    _add(0, 1, wr_p)
    _add(0, -1, wr_m)

    op_l = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dof, n_dof),
    )
    dt = dom.t_max / nt
    t_grid = np.linspace(0.0, dom.t_max, nt + 1, dtype=np.float64)
    eye = sp.eye(n_dof, format="csc")
    lu_be = spla.splu(eye - 0.5 * dt * op_l)
    lu_bdf2 = spla.splu(eye - (2.0 / 3.0) * dt * op_l)

    pf_hist = np.zeros((nt + 1, ns, nr), dtype=np.float64)
    u_prev = np.zeros(n_dof, dtype=np.float64)
    u = np.clip(lu_be.solve(u_prev + 0.5 * dt * bc_rhs), 0.0, 1.0)
    u = np.clip(lu_be.solve(u + 0.5 * dt * bc_rhs), 0.0, 1.0)
    pf_hist[1] = u.reshape(ns, nr)

    for step in range(1, nt):
        rhs = (4.0 / 3.0) * u - (1.0 / 3.0) * u_prev + (2.0 / 3.0) * dt * bc_rhs
        u_next = np.clip(lu_bdf2.solve(rhs), 0.0, 1.0)
        u_prev, u = u, u_next
        pf_hist[step + 1] = u.reshape(ns, nr)

    return {
        "s_grid": s_grid,
        "r_grid": r_grid,
        "t_grid": t_grid,
        "b_th": np.float64(b_th),
        "r2_mean": np.float64(r2_mean),
        "pf": pf_hist,
    }


def interp_reduced_2d_b4(
    pde: dict[str, np.ndarray], s_q: np.ndarray, r2_q: np.ndarray, t_q: np.ndarray
) -> np.ndarray:
    """Trilinear interpolation of P_f(s, r_perp^2, t) from Reduced-2D-PDE solution."""
    b_th = float(pde["b_th"])
    s_grid = pde["s_grid"]
    r_grid = pde["r_grid"]
    t_grid = pde["t_grid"]
    pf = pde["pf"]
    nt_p, ns, nr = pf.shape
    ds = float(s_grid[1] - s_grid[0])
    dr = float(r_grid[1] - r_grid[0])
    dt = float(t_grid[1] - t_grid[0])

    s_ext0 = s_grid[0] - ds
    pf_ext = np.concatenate(
        [np.ones((nt_p, 1, nr)), pf, np.ones((nt_p, 1, nr))], axis=1
    )

    s_arr = np.asarray(s_q, dtype=np.float64)
    r_arr = np.asarray(r2_q, dtype=np.float64)
    t_arr = np.asarray(t_q, dtype=np.float64)
    out = np.empty_like(s_arr, dtype=np.float64)
    hit = np.abs(s_arr) >= b_th
    out[hit] = 1.0
    m = ~hit
    if np.any(m):
        fs = np.clip((s_arr[m] - s_ext0) / ds, 0.0, ns + 1 - 1e-9)
        is0 = fs.astype(np.int64)
        ws = fs - is0
        fr = np.clip((r_arr[m] - r_grid[0]) / dr, 0.0, nr - 1 - 1e-9)
        ir0 = fr.astype(np.int64)
        wr = fr - ir0
        ft = np.clip((t_arr[m] - t_grid[0]) / dt, 0.0, nt_p - 1 - 1e-9)
        it0 = ft.astype(np.int64)
        wt = ft - it0

        def _ir(it: np.ndarray, is_: np.ndarray) -> np.ndarray:
            return (1.0 - wr) * pf_ext[it, is_, ir0] + wr * pf_ext[it, is_, ir0 + 1]

        v0 = (1.0 - ws) * _ir(it0, is0) + ws * _ir(it0, is0 + 1)
        v1 = (1.0 - ws) * _ir(it0 + 1, is0) + ws * _ir(it0 + 1, is0 + 1)
        out[m] = (1.0 - wt) * v0 + wt * v1
    return out


def neutral_tight_is_b4(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    d: int,
    n_samples: int = 24000,
    dt: float = 0.005,
    domain: CoupledChainDomain | None = None,
    seed: int = 42,
    continuity_correction: bool = True,
    pde_1d: dict[str, np.ndarray] | None = None,
    return_hit_times: bool = False,
) -> dict[str, Any]:
    """Model-neutral full-d Gobet-shifted Girsanov IS driven by Reduced-1D-PDE control.

    Completely independent of any neural network, eliminating self-proposal blindness.
    Uses exact Sigma_{rho} u_1 = u_1, so u(x, t) = -eps^{-1/2} (dV_1d/ds) u_1.
    """
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    kappa, delta, eps, b_th = map(float, xi)
    if pde_1d is None:
        pde_1d = solve_reduced_1d_b4(xi, d, domain=dom, ns=400, nt=1000)

    s_ext = pde_1d["s_ext"]
    t_grid = pde_1d["t_grid"]
    dv_ds_ext = pde_1d["dv_ds_ext"]  # (nt+1, ns+2)
    nt_p, ns_p = dv_ds_ext.shape
    ds_g = float(s_ext[1] - s_ext[0])
    dt_g = float(t_grid[1] - t_grid[0])

    sig_np = build_sigma_nd_np(d, rho_corr=dom.rho_corr)
    inv_sqd = 1.0 / math.sqrt(d)
    inv_sq_eps = 1.0 / math.sqrt(eps)
    sq_eps = math.sqrt(eps)
    sq_dt = math.sqrt(dt)
    sq_eps_dt = math.sqrt(eps * dt)
    n_steps = int(round(t_horizon / dt))
    b_eff = b_th - (0.5826 * math.sqrt(eps * dt) if continuity_correction else 0.0)

    rng = np.random.default_rng(seed)
    x0_arr = np.asarray(x0, dtype=np.float64)
    if x0_arr.ndim == 1:
        x = np.broadcast_to(x0_arr[None, :], (n_samples, d)).copy()
    else:
        x = x0_arr.copy()

    s0 = np.sum(x, axis=1) * inv_sqd
    alive = np.abs(s0) < b_eff
    hit = ~alive
    hit_sign = np.where(hit, np.sign(s0), 0.0)
    hit_time = np.where(hit, 0.0, np.nan)
    log_w = np.zeros(n_samples, dtype=np.float64)
    u1_row = np.full((1, d), inv_sqd, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        xa = x[idx]
        sa = np.sum(xa, axis=1) * inv_sqd
        t_rem = max(dom.t_min * 0.25, t_horizon - k * dt)

        fs = np.clip((sa - s_ext[0]) / ds_g, 0.0, ns_p - 1.000001)
        is0 = fs.astype(np.int64)
        ws = fs - is0
        ft = np.clip((t_rem - t_grid[0]) / dt_g, 0.0, nt_p - 1.000001)
        it0 = int(ft)
        wt = ft - it0
        v0 = (1.0 - ws) * dv_ds_ext[it0, is0] + ws * dv_ds_ext[it0, is0 + 1]
        v1 = (1.0 - ws) * dv_ds_ext[it0 + 1, is0] + ws * dv_ds_ext[it0 + 1, is0 + 1]
        dv_ds = np.clip((1.0 - wt) * v0 + wt * v1, -15.0 * math.sqrt(eps), 15.0 * math.sqrt(eps))

        # u_vec = -eps^{-1/2} * dv_ds * u1 (since Sigma u1 = u1!)
        u_scalar = np.clip(-inv_sq_eps * dv_ds, -12.0, 12.0)
        eta = rng.standard_normal((len(idx), d))
        eta_s = np.sum(eta, axis=1) * inv_sqd

        log_w[idx] += -u_scalar * eta_s * sq_dt - 0.5 * (u_scalar * u_scalar) * dt
        f_drift = drift_nd_np(xa, kappa, delta, domain=dom)
        ctrl_drift = (sq_eps * u_scalar)[:, None] * u1_row
        diff_step = sq_eps_dt * (eta @ sig_np.T)
        x_next = xa + (f_drift + ctrl_drift) * dt + diff_step
        x[idx] = x_next

        s_next = np.sum(x_next, axis=1) * inv_sqd
        newly = np.abs(s_next) >= b_eff
        if np.any(newly):
            h_idx = idx[newly]
            hit[h_idx] = True
            hit_sign[h_idx] = np.sign(s_next[newly])
            hit_time[h_idx] = (k + 1) * dt
            alive[h_idx] = False

    if np.any(hit):
        lw_hit = log_w[hit]
        max_lw = float(np.max(lw_hit))
        log_pf = max_lw + math.log(float(np.mean(np.exp(lw_hit - max_lw)))) + math.log(len(lw_hit) / float(n_samples))
        pf_is = float(math.exp(min(log_pf, 50.0)))
        weights = np.where(hit, np.exp(np.clip(log_w, -700.0, 50.0)), 0.0)
        m1 = float(np.sum(np.exp(np.clip(lw_hit - max_lw, -700.0, 0.0))))
        m2 = float(np.sum(np.exp(np.clip(2.0 * (lw_hit - max_lw), -700.0, 0.0))))
        ess_pct = float(100.0 * (m1 * m1) / (n_samples * max(m2, 1e-30)))
        var_is = float(np.var(weights, ddof=1)) if n_samples > 1 else 0.0
        w_hit = weights[hit]
        pos_frac = float(np.sum(w_hit[hit_sign[hit] > 0.0]) / max(float(np.sum(w_hit)), 1e-300))
    else:
        pf_is, var_is, ess_pct, pos_frac = 0.0, 0.0, 0.0, float("nan")
        weights = np.zeros(n_samples, dtype=np.float64)

    se_is = float(math.sqrt(var_is / n_samples))
    rel_se = float(se_is / max(pf_is, 1e-300))
    out: dict[str, Any] = {
        "pf_is": pf_is,
        "se_is": se_is,
        "rel_se": rel_se,
        "ess_pct": ess_pct,
        "hit_rate_tilted": float(np.mean(hit)),
        "pos_exit_frac": pos_frac,
    }
    if return_hit_times:
        out["hit_times"] = hit_time[hit]
        out["hit_weights"] = weights[hit]
        out["hit_signs"] = hit_sign[hit]
    return out
