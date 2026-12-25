"""2D Non-Gradient Duffing-Van der Pol physics, Kolmogorov IC, polar BKE solver, SuS, and Girsanov IS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from scipy.special import logsumexp

from src.physics import _log_ndtr_torch

_THETAS_NP = np.linspace(0.0, 2.0 * np.pi, 49, endpoint=True)[:-1]
_E1_NP = np.cos(_THETAS_NP)[None, :]
_E2_NP = np.sin(_THETAS_NP)[None, :]
_THETAS_TH = torch.from_numpy(_THETAS_NP.astype(np.float32))
_E1_TH = torch.cos(_THETAS_TH)[None, :]
_E2_TH = torch.sin(_THETAS_TH)[None, :]


@dataclass(frozen=True)
class Duffing2DDomain:
    """Configuration for the 2D hypoelliptic nonlinear Duffing-Van der Pol oscillator.

    SDE (deg. noise strictly in velocity x2):
        dx1 = x2 dt
        dx2 = [-x1 - beta * x1^3 - 2 * zeta * (1 + mu * x1^2) * x2] dt + sqrt(eps) dW_t
    Safe disk: D_R = {(x1, x2) : x1^2 + x2^2 < R^2}.
    """

    zeta_range: tuple[float, float] = (0.18, 0.35)
    beta_range: tuple[float, float] = (0.10, 0.45)
    eps_range: tuple[float, float] = (0.035, 0.12)
    r_range: tuple[float, float] = (1.05, 1.30)
    mu: float = 0.20
    t_min: float = 0.25
    t_max: float = 5.0


def sample_parameters_2d(
    n: int,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    canonical_prob: float = 0.20,
) -> np.ndarray:
    """Sample 4D parameter vectors xi = (zeta, beta, eps, R) with log-uniform noise eps."""
    zeta = rng.uniform(*domain.zeta_range, size=n)
    beta = rng.uniform(*domain.beta_range, size=n)
    log_eps = rng.uniform(np.log(domain.eps_range[0]), np.log(domain.eps_range[1]), size=n)
    eps = np.exp(log_eps)
    r_max = rng.uniform(*domain.r_range, size=n)

    if canonical_prob > 0.0:
        mask = rng.random(n) < canonical_prob
        beta[mask] = 0.35
        r_max[mask] = 1.20

    return np.stack([zeta, beta, eps, r_max], axis=-1).astype(np.float32)


def drift_2d_np(
    x1: np.ndarray | float,
    x2: np.ndarray | float,
    zeta: np.ndarray | float,
    beta: np.ndarray | float,
    mu: float = 0.20,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Non-gradient Duffing-Van der Pol drift components (f1, f2)."""
    f1 = x2
    f2 = -x1 - beta * (x1**3) - 2.0 * zeta * (1.0 + mu * (x1**2)) * x2
    return f1, f2


def drift_2d_torch(x: torch.Tensor, xi: torch.Tensor, mu: float = 0.20) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch drift (f1, f2) where xi has [zeta, beta, eps, R]."""
    x1, x2 = x[:, 0:1], x[:, 1:2]
    zeta, beta = xi[:, 0:1], xi[:, 1:2]
    f1 = x2
    f2 = -x1 - beta * (x1**3) - 2.0 * zeta * (1.0 + mu * (x1 * x1)) * x2
    return f1, f2


def freidlin_wentzell_quasipotential_2d(
    x1: np.ndarray | float,
    x2: np.ndarray | float,
    zeta: np.ndarray | float,
    beta: np.ndarray | float,
) -> np.ndarray | float:
    """Exact stationary Freidlin-Wentzell quasipotential W(x1, x2) when mu = 0 (linear damping)."""
    hamiltonian = 0.5 * (x1**2) + 0.25 * beta * (x1**4) + 0.5 * (x2**2)
    return 4.0 * zeta * hamiltonian


def kolmogorov_ic_2d_torch(
    x: torch.Tensor,
    t0: float,
    xi: torch.Tensor,
    mu: float = 0.20,
    n_sub: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hypoelliptic short-time Kolmogorov Gaussian support-function IC at t0."""
    zeta, beta, eps, r_max = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3], xi[:, 3:4]
    bx1, bx2 = x[:, 0:1], x[:, 1:2]
    e1 = _E1_TH.to(device=x.device, dtype=x.dtype)
    e2 = _E2_TH.to(device=x.device, dtype=x.dtype)

    ds = t0 / float(n_sub)
    best_action = torch.full_like(bx1, 1e9)
    for k in range(1, n_sub + 1):
        f2_a = -bx1 - beta * (bx1**3) - 2.0 * zeta * (1.0 + mu * bx1 * bx1) * bx2
        nx1 = bx1 + bx2 * ds
        nx2 = bx2 + f2_a * ds
        f2_b = -nx1 - beta * (nx1**3) - 2.0 * zeta * (1.0 + mu * nx1 * nx1) * nx2
        bx1 = bx1 + 0.5 * (bx2 + nx2) * ds
        bx2 = bx2 + 0.5 * (f2_a + f2_b) * ds

        s = k * ds
        var_dir = (e1 * e1) * (s**3 / 3.0) + (e1 * e2) * (s * s) + (e2 * e2) * s
        gap = torch.clamp(r_max - (bx1 * e1 + bx2 * e2), min=0.0)
        act = (gap * gap) / (2.0 * var_dir)
        min_act, _ = torch.min(act, dim=-1, keepdim=True)
        best_action = torch.minimum(best_action, min_act)

    z = -torch.sqrt(2.0 * torch.clamp(best_action / torch.clamp(eps, min=1e-6), min=0.0))
    log_pf = torch.clamp(math.log(2.0) + _log_ndtr_torch(z), max=0.0)
    v_ic = torch.clamp(-eps * log_pf, min=0.0)
    return torch.exp(log_pf), v_ic


def kolmogorov_ic_2d_np(
    x: np.ndarray,
    t0: float,
    xi: np.ndarray,
    mu: float = 0.20,
    n_sub: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy convenience wrapper for exact short-time Kolmogorov IC."""
    x_2d = np.atleast_2d(np.asarray(x, dtype=np.float32))
    xi_2d = np.broadcast_to(np.atleast_2d(np.asarray(xi, dtype=np.float32)), (len(x_2d), 4)).copy()
    with torch.no_grad():
        pf, v = kolmogorov_ic_2d_torch(torch.from_numpy(x_2d), t0, torch.from_numpy(xi_2d), mu=mu, n_sub=n_sub)
    return pf.squeeze(-1).numpy().astype(np.float64), v.squeeze(-1).numpy().astype(np.float64)


def polar_crank_nicolson_bke_2d(
    xi: tuple[float, float, float, float] | np.ndarray,
    mu: float = 0.20,
    t_max: float = 5.0,
    nr: int = 80,
    nphi: int = 112,
    nt: int = 400,
) -> dict[str, np.ndarray]:
    """Solve 2D absorbing Backward Kolmogorov PDE on polar disk r < R via Rannacher Crank-Nicolson.

    Uses staggered radial rings r_i = (i + 0.5)*dr with dr = R / (nr + 0.5) so r_{nr} = R is the
    exact absorbing Dirichlet ring (P = 1) and r_{-1} = -0.5*dr maps antipodally across the origin.
    """
    if nphi % 2 != 0:
        raise ValueError(f"nphi ({nphi}) must be even for antipodal origin reflection.")

    zeta, beta, eps, r_max = map(float, xi)
    dr = r_max / (nr + 0.5)
    r = (np.arange(nr, dtype=np.float64) + 0.5) * dr
    dphi = 2.0 * np.pi / nphi
    phi = np.arange(nphi, dtype=np.float64) * dphi

    rr, pp = np.meshgrid(r, phi, indexing="ij")
    c, s = np.cos(pp), np.sin(pp)
    x1, x2 = rr * c, rr * s
    f1, f2 = drift_2d_np(x1, x2, zeta, beta, mu=mu)

    mu_r = c * f1 + s * f2 + 0.5 * eps * (c * c) / rr
    mu_p = (-s * f1 + c * f2) / rr - eps * s * c / (rr * rr)
    d_rr = 0.5 * eps * s * s
    d_pp = 0.5 * eps * (c * c) / (rr * rr)
    d_rp = eps * s * c / rr

    n_dof = nr * nphi
    idx_grid = np.arange(n_dof, dtype=np.int64).reshape(nr, nphi)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    bc_rhs = np.zeros(n_dof, dtype=np.float64)

    def _add_stencil(di: int, dj: int, w_mat: np.ndarray) -> None:
        r_src = idx_grid.ravel()
        i_tgt = np.broadcast_to(np.arange(nr)[:, None] + di, (nr, nphi))
        j_tgt = np.broadcast_to((np.arange(nphi)[None, :] + dj) % nphi, (nr, nphi))
        w_flat = np.broadcast_to(w_mat, (nr, nphi)).ravel()

        m_ext = (i_tgt == nr).ravel()
        if np.any(m_ext):
            bc_rhs[r_src[m_ext]] += w_flat[m_ext]

        m_ori = (i_tgt == -1).ravel()
        if np.any(m_ori):
            j_flip = (j_tgt + nphi // 2) % nphi
            c_ori = idx_grid[0, j_flip].ravel()
            rows.append(r_src[m_ori])
            cols.append(c_ori[m_ori])
            vals.append(w_flat[m_ori])

        m_int = ((i_tgt >= 0) & (i_tgt < nr)).ravel()
        if np.any(m_int):
            c_int = idx_grid[np.clip(i_tgt, 0, nr - 1), j_tgt].ravel()
            rows.append(r_src[m_int])
            cols.append(c_int[m_int])
            vals.append(w_flat[m_int])

    _add_stencil(0, 0, -2.0 * d_rr / (dr * dr) - 2.0 * d_pp / (dphi * dphi))
    _add_stencil(1, 0, mu_r / (2.0 * dr) + d_rr / (dr * dr))
    _add_stencil(-1, 0, -mu_r / (2.0 * dr) + d_rr / (dr * dr))
    _add_stencil(0, 1, mu_p / (2.0 * dphi) + d_pp / (dphi * dphi))
    _add_stencil(0, -1, -mu_p / (2.0 * dphi) + d_pp / (dphi * dphi))

    w_rp = d_rp / (4.0 * dr * dphi)
    _add_stencil(1, 1, w_rp)
    _add_stencil(1, -1, -w_rp)
    _add_stencil(-1, 1, -w_rp)
    _add_stencil(-1, -1, w_rp)

    op_l = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dof, n_dof),
    )
    dt = t_max / nt
    t_grid = np.linspace(0.0, t_max, nt + 1, dtype=np.float64)
    eye = sp.eye(n_dof, format="csc")
    lu_cn = spla.splu(eye - 0.5 * dt * op_l)
    m_rhs = eye + 0.5 * dt * op_l

    pf_hist = np.zeros((nt + 1, nr, nphi), dtype=np.float64)
    u = np.zeros(n_dof, dtype=np.float64)
    # 2 Rannacher Backward-Euler half-steps to damp Dirac boundary discontinuity at t=0
    u = np.clip(lu_cn.solve(u + 0.5 * dt * bc_rhs), 0.0, 1.0)
    u = np.clip(lu_cn.solve(u + 0.5 * dt * bc_rhs), 0.0, 1.0)
    pf_hist[1] = u.reshape(nr, nphi)

    for step in range(1, nt):
        u = np.clip(lu_cn.solve(m_rhs.dot(u) + dt * bc_rhs), 0.0, 1.0)
        pf_hist[step + 1] = u.reshape(nr, nphi)

    pf_origin = np.mean(pf_hist[:, 0, :], axis=-1)
    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    fpft_origin = np.maximum(np.gradient(pf_origin, dt), 0.0)
    return {
        "r_grid": r,
        "phi_grid": phi,
        "t_grid": t_grid,
        "r_max": np.float64(r_max),
        "pf": pf_hist,
        "pf_origin": pf_origin,
        "v": v_hist,
        "fpft_pdf_origin": fpft_origin,
    }


def interp_polar_pf_2d(
    pde_sol: dict[str, np.ndarray],
    x_pts: np.ndarray,
    t_pts: np.ndarray,
) -> np.ndarray:
    """Log-interpolated query of 2D polar PDE probability P_f(x, t) across states & times."""
    r_grid = pde_sol["r_grid"]
    phi_grid = pde_sol["phi_grid"]
    t_grid = pde_sol["t_grid"]
    pf = pde_sol["pf"]
    pf_origin = pde_sol["pf_origin"]

    dr = float(r_grid[1] - r_grid[0])
    dphi = float(phi_grid[1] - phi_grid[0])
    dt = float(t_grid[1] - t_grid[0])
    nr, nphi, nt_p1 = len(r_grid), len(phi_grid), len(t_grid)

    pts = np.atleast_2d(np.asarray(x_pts, dtype=np.float64))
    tq = np.asarray(t_pts, dtype=np.float64).ravel()
    rq = np.hypot(pts[:, 0], pts[:, 1])
    pq = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * np.pi)

    ft = np.clip(tq / dt, 0.0, nt_p1 - 1.000001)
    it = ft.astype(np.int64)
    wt = ft - it

    log_pf = np.log(np.maximum(pf, 1e-300))
    log_orig = np.log(np.maximum(pf_origin, 1e-300))

    fp = pq / dphi
    jp0 = fp.astype(np.int64) % nphi
    jp1 = (jp0 + 1) % nphi
    wp = fp - fp.astype(np.int64)

    out = np.empty(len(tq), dtype=np.float64)
    near_o = rq <= r_grid[0]
    if np.any(near_o):
        # Smooth blend between exact origin value (r=0) and inner ring (r=r_0)
        alpha_o = rq[near_o] / r_grid[0]
        lo0 = (1.0 - wt[near_o]) * log_orig[it[near_o]] + wt[near_o] * log_orig[it[near_o] + 1]
        lr0 = (1.0 - wt[near_o]) * (
            (1.0 - wp[near_o]) * log_pf[it[near_o], 0, jp0[near_o]]
            + wp[near_o] * log_pf[it[near_o], 0, jp1[near_o]]
        ) + wt[near_o] * (
            (1.0 - wp[near_o]) * log_pf[it[near_o] + 1, 0, jp0[near_o]]
            + wp[near_o] * log_pf[it[near_o] + 1, 0, jp1[near_o]]
        )
        out[near_o] = np.exp((1.0 - alpha_o) * lo0 + alpha_o * lr0)

    mid = ~near_o
    if np.any(mid):
        fr = np.clip((rq[mid] - r_grid[0]) / dr, 0.0, nr - 1.000001)
        ir = fr.astype(np.int64)
        wr = fr - ir
        itm = it[mid]
        wtm = wt[mid]
        j0, j1, wpm = jp0[mid], jp1[mid], wp[mid]

        def _at(t_i: np.ndarray, r_i: np.ndarray) -> np.ndarray:
            return (1.0 - wpm) * log_pf[t_i, r_i, j0] + wpm * log_pf[t_i, r_i, j1]

        l0 = (1.0 - wr) * _at(itm, ir) + wr * _at(itm, ir + 1)
        l1 = (1.0 - wr) * _at(itm + 1, ir) + wr * _at(itm + 1, ir + 1)
        out[mid] = np.exp((1.0 - wtm) * l0 + wtm * l1)

    return np.where(rq >= float(pde_sol["r_max"]), 1.0, np.clip(out, 0.0, 1.0))


def _rollout_2d_paths(
    x0: tuple[float, float],
    xi: tuple[float, float, float, float] | np.ndarray,
    noise_z: np.ndarray,
    dt: float,
    mu: float = 0.20,
) -> np.ndarray:
    """Vectorized semi-implicit trapezoidal rollout returning max_s ||X_s|| - R."""
    zeta, beta, eps, r_max = map(float, xi)
    n_traj, n_steps = noise_z.shape
    sqrt_eps_dt = math.sqrt(eps * dt)
    x1 = np.full(n_traj, x0[0], dtype=np.float64)
    x2 = np.full(n_traj, x0[1], dtype=np.float64)
    max_r = np.hypot(x1, x2)

    for k in range(n_steps):
        f2 = -x1 - beta * (x1**3) - 2.0 * zeta * (1.0 + mu * (x1 * x1)) * x2
        x2_new = x2 + f2 * dt + sqrt_eps_dt * noise_z[:, k]
        x1_new = x1 + 0.5 * (x2 + x2_new) * dt
        x1, x2 = x1_new, x2_new
        max_r = np.maximum(max_r, np.hypot(x1, x2))
    return max_r - r_max


def subset_simulation_2d(
    x0: tuple[float, float],
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_per_level: int = 5000,
    p0: float = 0.1,
    dt: float = 0.005,
    mu: float = 0.20,
    seed: int = 42,
    max_levels: int = 12,
) -> dict[str, float]:
    """Unbiased 2D Subset Simulation (Au & Beck, 2001) using pCN MCMC with lag autocorrelation SE."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    n_keep = max(1, int(round(p0 * n_per_level)))
    if n_per_level % n_keep != 0:
        raise ValueError(f"n_per_level ({n_per_level}) must be divisible by n_keep ({n_keep}).")
    n_chains = n_keep
    chain_len = n_per_level // n_chains
    rho = 0.8
    sqrt_1_m_rho2 = math.sqrt(1.0 - rho * rho)

    z = rng.standard_normal((n_per_level, n_steps))
    scores = _rollout_2d_paths(x0, xi, z, dt, mu=mu)

    p_est = 1.0
    cov2_sum = 0.0
    total_rollouts = n_per_level
    gamma_corr = 0.0

    for _ in range(max_levels):
        n_fail = int(np.sum(scores >= 0.0))
        if n_fail >= n_keep or n_fail == n_per_level:
            p_last = n_fail / len(scores)
            p_est *= p_last
            if 0.0 < p_last < 1.0:
                cov2_sum += (1.0 + gamma_corr) * (1.0 - p_last) / (len(scores) * p_last)
            break

        order = np.argsort(scores)[::-1]
        threshold = 0.5 * (scores[order[n_keep - 1]] + scores[order[n_keep]])
        if threshold >= 0.0:
            p_last = n_fail / len(scores)
            p_est *= p_last
            if 0.0 < p_last < 1.0:
                cov2_sum += (1.0 + gamma_corr) * (1.0 - p_last) / (len(scores) * p_last)
            break

        p_est *= p0
        cov2_sum += (1.0 + gamma_corr) * (1.0 - p0) / (n_per_level * p0)

        curr_z = z[order[:n_keep]].copy()
        curr_s = scores[order[:n_keep]].copy()
        new_z = np.empty_like(z)
        new_s = np.empty_like(scores)

        for step_m in range(chain_len):
            prop_z = rho * curr_z + sqrt_1_m_rho2 * rng.standard_normal(curr_z.shape)
            prop_s = _rollout_2d_paths(x0, xi, prop_z, dt, mu=mu)
            total_rollouts += n_chains
            accept = prop_s > threshold
            curr_z = np.where(accept[:, None], prop_z, curr_z)
            curr_s = np.where(accept, prop_s, curr_s)
            new_z[step_m * n_chains : (step_m + 1) * n_chains] = curr_z
            new_s[step_m * n_chains : (step_m + 1) * n_chains] = curr_s

        z = new_z
        scores = new_s
        if chain_len > 2:
            ord_next = np.argsort(scores)[::-1]
            thr_next = 0.5 * (scores[ord_next[n_keep - 1]] + scores[ord_next[n_keep]])
            chain_ind = (scores.reshape(chain_len, n_chains) > thr_next).astype(np.float64)
            p_hat = float(np.mean(chain_ind))
            r0 = p_hat * (1.0 - p_hat)
            if r0 > 1e-12:
                g_val = 0.0
                for lag in range(1, min(chain_len, 8)):
                    cov_k = float(np.mean((chain_ind[:-lag] - p_hat) * (chain_ind[lag:] - p_hat)))
                    g_val += 2.0 * (1.0 - lag / chain_len) * (cov_k / r0)
                gamma_corr = max(0.0, g_val)
            else:
                gamma_corr = 0.0

    se = p_est * math.sqrt(cov2_sum)
    return {
        "pf_sus": float(p_est),
        "se_sus": float(se),
        "cov_sus": float(math.sqrt(cov2_sum)),
        "total_rollouts": int(total_rollouts),
    }


def girsanov_is_2d(
    x0: tuple[float, float],
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    grad_x2_grid_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None,
    n_samples: int = 500,
    dt: float = 0.005,
    mu: float = 0.20,
    t_min: float = 0.25,
    seed: int = 42,
    nr_grid: int = 44,
    nphi_grid: int = 72,
    nt_grid: int = 56,
    grad_polar_grid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    continuity_correction: bool = True,
    integrator: str = "verlet",
    use_live_grad: bool = False,
) -> dict[str, float | np.ndarray]:
    """Certified 2D Doob-Girsanov Importance Sampling using velocity control dV/dx2.

    Supports symmetric position-velocity-position splitting ("verlet", default; eliminates
    the O(dt) anti-damping bias of semi-implicit trapezoidal stepping) and legacy
    "trapezoidal" stepping for ablation comparison. Discrete Girsanov Radon-Nikodym weights
    are accumulated strictly from the actually executed (clipped) control u_k.
    When continuity_correction=True, applies Gobet (2000) Brownian-bridge intra-step
    exit check along the local normal direction.
    """
    zeta, beta, eps, r_max = map(float, xi)
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    sqrt_dt = math.sqrt(dt)
    sqrt_eps_dt = math.sqrt(eps * dt)
    inv_sqrt_eps = 1.0 / math.sqrt(eps)

    if not use_live_grad:
        if grad_polar_grid is None:
            if grad_x2_grid_fn is None:
                raise ValueError("Provide either grad_polar_grid or grad_x2_grid_fn.")
            rg = np.linspace(0.0, r_max, nr_grid, dtype=np.float64)
            pg = np.linspace(0.0, 2.0 * np.pi, nphi_grid, endpoint=False, dtype=np.float64)
            tg = np.linspace(t_min, t_horizon, nt_grid, dtype=np.float64)
            rrr, ppp, ttt = np.meshgrid(rg, pg, tg, indexing="ij")
            dv_dx2_grid = grad_x2_grid_fn(rrr * np.cos(ppp), rrr * np.sin(ppp), ttt)
        else:
            rg, pg, tg, dv_dx2_grid = grad_polar_grid
            nr_grid, nphi_grid, nt_grid = len(rg), len(pg), len(tg)

        dr_g = float(rg[1] - rg[0])
        dphi_g = float(2.0 * np.pi / nphi_grid)
        dt_g = float(tg[1] - tg[0])
    elif grad_x2_grid_fn is None:
        raise ValueError("use_live_grad=True requires grad_x2_grid_fn(x1, x2, t).")

    x1 = np.full(n_samples, x0[0], dtype=np.float64)
    x2 = np.full(n_samples, x0[1], dtype=np.float64)
    alive = np.ones(n_samples, dtype=bool)
    hit = np.zeros(n_samples, dtype=bool)
    log_w = np.zeros(n_samples, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        x1k, x2k = x1[idx], x2[idx]
        t_rem = max(t_min, t_horizon - k * dt)
        rk = np.hypot(x1k, x2k)

        if use_live_grad:
            tk_arr = np.full_like(x1k, t_rem)
            dv_raw = np.asarray(grad_x2_grid_fn(x1k, x2k, tk_arr), dtype=np.float64).ravel()
            dv_dx2 = np.clip(dv_raw, -15.0, 15.0)
        else:
            pk = np.mod(np.arctan2(x2k, x1k), 2.0 * np.pi)

            fr = np.clip((rk - rg[0]) / dr_g, 0.0, nr_grid - 1.000001)
            ir = fr.astype(np.int64)
            wr = fr - ir

            fp = pk / dphi_g
            ip0 = fp.astype(np.int64) % nphi_grid
            ip1 = (ip0 + 1) % nphi_grid
            wp = fp - fp.astype(np.int64)

            ft = np.clip((t_rem - tg[0]) / dt_g, 0.0, nt_grid - 1.000001)
            it = int(ft)
            wt = ft - it

            def _interp_t(ti: int) -> np.ndarray:
                v00 = dv_dx2_grid[ir, ip0, ti]
                v01 = dv_dx2_grid[ir, ip1, ti]
                v10 = dv_dx2_grid[ir + 1, ip0, ti]
                v11 = dv_dx2_grid[ir + 1, ip1, ti]
                v0 = (1.0 - wp) * v00 + wp * v01
                v1 = (1.0 - wp) * v10 + wp * v11
                return (1.0 - wr) * v0 + wr * v1

            dv_dx2 = np.clip((1.0 - wt) * _interp_t(it) + wt * _interp_t(it + 1), -15.0, 15.0)

        u_k = -inv_sqrt_eps * dv_dx2
        eta = rng.standard_normal(len(idx))

        log_w[idx] += -u_k * sqrt_dt * eta - 0.5 * (u_k * u_k) * dt
        if integrator == "verlet":
            x1_star = x1k + 0.5 * dt * x2k
            a_damp = 2.0 * zeta * (1.0 + mu * (x1_star * x1_star)) * dt
            x2_next = (
                (1.0 - 0.5 * a_damp) * x2k
                - (x1_star + beta * (x1_star * x1_star * x1_star)) * dt
                - dv_dx2 * dt
                + sqrt_eps_dt * eta
            ) / (1.0 + 0.5 * a_damp)
            x1_next = x1_star + 0.5 * dt * x2_next
        elif integrator == "trapezoidal":
            f2 = -x1k - beta * (x1k**3) - 2.0 * zeta * (1.0 + mu * (x1k * x1k)) * x2k
            x2_next = x2k + (f2 - dv_dx2) * dt + sqrt_eps_dt * eta
            x1_next = x1k + 0.5 * (x2k + x2_next) * dt
        else:
            raise ValueError(f"Unknown integrator: {integrator}")

        x1[idx] = x1_next
        x2[idx] = x2_next
        r_next = np.hypot(x1_next, x2_next)
        newly_hit = r_next >= r_max
        if continuity_correction:
            surv = (~newly_hit) & (rk < r_max)
            if np.any(surv):
                sig_n = 0.5 * (
                    np.abs(x2k[surv]) / np.maximum(rk[surv], 1e-8)
                    + np.abs(x2_next[surv]) / np.maximum(r_next[surv], 1e-8)
                )
                v_n = (sig_n * sig_n) * eps * dt
                d0 = np.maximum(r_max - rk[surv], 0.0)
                d1 = np.maximum(r_max - r_next[surv], 0.0)
                p_bridge = np.where(
                    v_n > 1e-12,
                    np.exp(-2.0 * d0 * d1 / np.maximum(v_n, 1e-12)),
                    0.0,
                )
                bridge_hit = rng.random(len(sig_n)) < p_bridge
                if np.any(bridge_hit):
                    surv_idx = np.flatnonzero(surv)
                    newly_hit[surv_idx[bridge_hit]] = True
        if np.any(newly_hit):
            hit_idx = idx[newly_hit]
            hit[hit_idx] = True
            alive[hit_idx] = False

    if np.any(hit):
        lw_hit = log_w[hit]
        log_pf = float(logsumexp(lw_hit) - math.log(n_samples))
        pf_is = float(math.exp(min(log_pf, 50.0)))
        weights = np.where(hit, np.exp(np.clip(log_w, -700.0, 50.0)), 0.0)
        log_sum_w = float(logsumexp(lw_hit))
        log_sum_w2 = float(logsumexp(2.0 * lw_hit))
        ess_pct = float(100.0 * math.exp(min(50.0, 2.0 * log_sum_w - math.log(n_samples) - log_sum_w2)))
        var_is = float(np.var(weights, ddof=1)) if n_samples > 1 else 0.0
    else:
        pf_is = 0.0
        var_is = 0.0
        ess_pct = 0.0
        weights = np.zeros(n_samples, dtype=np.float64)

    se_is = float(math.sqrt(var_is / n_samples))
    ns = np.arange(1, n_samples + 1, dtype=np.float64)
    running_mean = np.cumsum(weights) / ns
    running_sq = np.cumsum(weights * weights)
    running_var = np.maximum(running_sq / ns - running_mean * running_mean, 0.0)
    running_se = np.sqrt(running_var / np.maximum(ns - 1.0, 1.0))

    return {
        "pf_is": pf_is,
        "se_is": se_is,
        "var_is": var_is,
        "ess_pct": ess_pct,
        "hit_rate_tilted": float(np.mean(hit)),
        "weights": weights,
        "running_mean": running_mean,
        "running_se": running_se,
    }
