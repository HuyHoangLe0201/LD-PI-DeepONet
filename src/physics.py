"""Physics, exact Crank-Nicolson BKE solver, analytical IG IC, Subset Simulation, and Girsanov IS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from scipy.linalg import solve_banded
from scipy.special import log_ndtr


@dataclass(frozen=True)
class DoubleWellDomain:
    """Configuration for the 1D parametric double-well Kramers escape problem."""

    x_left: float = -1.5
    t_min: float = 0.05
    t_max: float = 5.0
    alpha_range: tuple[float, float] = (0.8, 1.5)
    gamma_range: tuple[float, float] = (-0.06, 0.06)
    eps_range: tuple[float, float] = (0.03, 0.15)
    xb_range: tuple[float, float] = (-0.08, 0.0)


def sample_parameters(
    n: int,
    domain: DoubleWellDomain,
    rng: np.random.Generator,
    canonical_prob: float = 0.25,
) -> np.ndarray:
    """Sample 4D parameter vectors xi = (alpha, gamma, eps, x_b).

    Includes log-uniform epsilon sampling so small-noise rare events are well represented,
    plus a fraction of canonical (gamma=0, x_b=0) samples matching configs/default.yaml.
    """
    alpha = rng.uniform(*domain.alpha_range, size=n)
    gamma = rng.uniform(*domain.gamma_range, size=n)
    log_eps = rng.uniform(np.log(domain.eps_range[0]), np.log(domain.eps_range[1]), size=n)
    eps = np.exp(log_eps)
    xb = rng.uniform(*domain.xb_range, size=n)

    if canonical_prob > 0.0:
        mask = rng.random(n) < canonical_prob
        gamma[mask] = 0.0
        xb[mask] = 0.0

    return np.stack([alpha, gamma, eps, xb], axis=-1).astype(np.float32)


def potential_np(x: np.ndarray, alpha: np.ndarray | float, gamma: np.ndarray | float) -> np.ndarray:
    """Double-well potential U(x) = alpha * (x^4/4 - x^2/2) - gamma * x."""
    return alpha * (0.25 * x**4 - 0.5 * x**2) - gamma * x


def drift_np(x: np.ndarray, alpha: np.ndarray | float, gamma: np.ndarray | float) -> np.ndarray:
    """Drift f(x) = -U'(x) = -alpha * (x^3 - x) + gamma."""
    return -alpha * (x**3 - x) + gamma


def drift_torch(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    """Vectorized PyTorch drift f(x; xi) where xi has columns [alpha, gamma, eps, x_b]."""
    alpha = xi[:, 0:1]
    gamma = xi[:, 1:2]
    return -alpha * (x**3 - x) + gamma


def _logsumexp2_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = np.maximum(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def exact_ig_ic_1d_np(x: np.ndarray, t0: float, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-stable Inverse-Gaussian tangent-plane short-time approximation at t0.

    Uses effective boundary-directed drift v_n(x) = (U(x) - U(x_b)) / d(x), which matches
    f(x_b) near the wall and respects the barrier potential globally across D.
    Returns (Pf_IG, V_IG = -eps * log Pf_IG).
    """
    alpha = xi[..., 0]
    gamma = xi[..., 1]
    eps = xi[..., 2]
    xb = xi[..., 3]

    d = np.maximum(xb - x, 1e-9)
    vn = (potential_np(x, alpha, gamma) - potential_np(xb, alpha, gamma)) / d
    denom = np.sqrt(eps * t0)

    log_t1 = log_ndtr((-d + vn * t0) / denom)
    log_t2 = (2.0 * vn * d) / eps + log_ndtr((-d - vn * t0) / denom)
    log_pf = np.minimum(_logsumexp2_np(log_t1, log_t2), 0.0)
    v_ig = np.maximum(-eps * log_pf, 0.0)
    pf_ig = np.exp(log_pf)
    return pf_ig, v_ig


def exact_ig_ic_1d_torch(x: torch.Tensor, t0: float, xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch log-stable Inverse-Gaussian short-time IC (supports float32/float64)."""
    alpha = xi[:, 0:1]
    gamma = xi[:, 1:2]
    eps = xi[:, 2:3]
    xb = xi[:, 3:4]

    d = torch.clamp(xb - x, min=1e-7)
    u_x = alpha * (0.25 * x**4 - 0.5 * x**2) - gamma * x
    u_xb = alpha * (0.25 * xb**4 - 0.5 * xb**2) - gamma * xb
    vn = (u_x - u_xb) / d
    denom = torch.sqrt(eps * t0)

    # Use erfc-based tail for high precision even at large negative z
    z1 = (-d + vn * t0) / denom
    z2 = (-d - vn * t0) / denom
    log_p1 = _log_ndtr_torch(z1)
    log_p2 = (2.0 * vn * d) / eps + _log_ndtr_torch(z2)
    log_pf = torch.clamp(torch.logaddexp(log_p1, log_p2), max=0.0)
    v_ig = torch.clamp(-eps * log_pf, min=0.0)
    pf_ig = torch.exp(log_pf)
    return pf_ig, v_ig


def _log_ndtr_torch(z: torch.Tensor) -> torch.Tensor:
    """Asymptotically stable log Phi(z) avoiding underflow for z << -5."""
    pos_mask = z > -5.0
    z_safe = torch.where(pos_mask, z, torch.zeros_like(z))
    direct = torch.log(torch.clamp(torch.special.ndtr(z_safe), min=1e-38))
    # Asymptotic: log Phi(z) ~ -z^2/2 - log(-z) - 0.5*log(2*pi) + log(1 - 1/z^2 + 3/z^4)
    z_neg = torch.where(pos_mask, -torch.ones_like(z) * 5.0, z)
    inv_z2 = 1.0 / (z_neg * z_neg)
    asymp = (
        -0.5 * z_neg * z_neg
        - torch.log(-z_neg)
        - 0.5 * float(np.log(2.0 * np.pi))
        + torch.log(torch.clamp(1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2, min=0.1))
    )
    return torch.where(pos_mask, direct, asymp)


def crank_nicolson_bke_1d(
    xi: tuple[float, float, float, float] | np.ndarray,
    x_left: float = -1.5,
    t_max: float = 5.0,
    nx: int = 800,
    nt: int = 2000,
) -> dict[str, np.ndarray]:
    """High-precision Crank-Nicolson solver for the 1D absorbing Backward Kolmogorov PDE.

    PDE: dP/dt = f(x) dP/dx + (eps/2) d^2P/dx^2 on [x_left, x_b]
    BCs: dP/dx(x_left, t) = 0 (reflecting), P(x_b, t) = 1 (absorbing)
    IC : P(x, 0) = 0 for x in [x_left, x_b), P(x_b, 0) = 1.
    """
    alpha, gamma, eps, xb = map(float, xi)
    x_grid = np.linspace(x_left, xb, nx + 1, dtype=np.float64)  # indices 0..nx; nx is x_b
    dx = (xb - x_left) / nx
    dt = t_max / nt
    t_grid = np.linspace(0.0, t_max, nt + 1, dtype=np.float64)

    # Unknowns are indices i = 0 .. nx-1 (index nx fixed at P = 1.0)
    x_int = x_grid[:-1]
    f_val = drift_np(x_int, alpha, gamma)
    a_coef = 0.5 * eps / (dx * dx)
    b_coef = f_val / (2.0 * dx)

    # Spatial operator L on interior + Neumann ghost point P_{-1} = P_{1} at i=0
    sub = a_coef - b_coef  # multiplies P_{i-1}
    diag = -2.0 * a_coef * np.ones(nx, dtype=np.float64)
    sup = a_coef + b_coef  # multiplies P_{i+1}

    # Row 0 (x_left): (P_1 - P_{-1})/(2 dx) = 0 => P_{-1} = P_1, so P_1 gets (sub[0] + sup[0]) = 2*a_coef
    sup_row0 = 2.0 * a_coef

    # Crank-Nicolson matrices: (I - 0.5*dt*L) P^{n+1} = (I + 0.5*dt*L) P^n + dt * rhs_bc
    ab_lhs = np.zeros((3, nx), dtype=np.float64)
    # Upper diagonal (ab[0, j] = A_{j-1, j} for j >= 1)
    ab_lhs[0, 1] = -0.5 * dt * sup_row0
    ab_lhs[0, 2:] = -0.5 * dt * sup[1:-1]
    # Main diagonal
    ab_lhs[1, :] = 1.0 - 0.5 * dt * diag
    # Lower diagonal (ab[2, j] = A_{j+1, j} for j <= nx-2)
    ab_lhs[2, :-1] = -0.5 * dt * sub[1:]

    pf_hist = np.zeros((nt + 1, nx + 1), dtype=np.float64)
    pf_hist[:, -1] = 1.0
    p_curr = np.zeros(nx, dtype=np.float64)
    bc_rhs = np.zeros(nx, dtype=np.float64)
    bc_rhs[-1] = dt * sup[-1]  # 0.5*dt*sup*(1 + 1)

    for n in range(nt):
        rhs = (1.0 + 0.5 * dt * diag) * p_curr
        rhs[0] += 0.5 * dt * sup_row0 * p_curr[1]
        rhs[1:] += 0.5 * dt * sub[1:] * p_curr[:-1]
        rhs[:-1] += 0.5 * dt * np.concatenate(([0.0], sup[1:-1])) * p_curr[1:]
        rhs += bc_rhs
        p_next = solve_banded((1, 1), ab_lhs, rhs, overwrite_ab=False, overwrite_b=True)
        p_curr = np.clip(p_next, 0.0, 1.0)
        pf_hist[n + 1, :-1] = p_curr

    v_hist = -eps * np.log(np.maximum(pf_hist, 1e-300))
    fpft_pdf = np.gradient(pf_hist, dt, axis=0)
    return {
        "x_grid": x_grid,
        "t_grid": t_grid,
        "pf": pf_hist,
        "v": v_hist,
        "fpft_pdf": np.maximum(fpft_pdf, 0.0),
    }


def _rollout_1d_paths(
    x0: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    noise_z: np.ndarray,
    dt: float,
    x_left: float = -1.5,
) -> np.ndarray:
    """Vectorized Euler-Maruyama rollout returning max_s X_s - x_b over [0, T]."""
    alpha, gamma, eps, xb = map(float, xi)
    n_traj, n_steps = noise_z.shape
    sqrt_eps_dt = np.sqrt(eps * dt)
    x = np.full(n_traj, x0, dtype=np.float64)
    max_x = x.copy()

    for k in range(n_steps):
        x = x + (-alpha * (x**3 - x) + gamma) * dt + sqrt_eps_dt * noise_z[:, k]
        # Reflecting boundary at x_left
        ref = x < x_left
        if np.any(ref):
            x[ref] = x_left + np.abs(x_left - x[ref])
        max_x = np.maximum(max_x, x)
    return max_x - xb


def subset_simulation_1d(
    x0: float,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_per_level: int = 5000,
    p0: float = 0.1,
    dt: float = 0.001,
    x_left: float = -1.5,
    seed: int = 42,
    max_levels: int = 12,
) -> dict[str, float]:
    """Unbiased Subset Simulation (Au & Beck, 2001) using pCN MCMC on Brownian increments."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    n_keep = max(1, int(round(p0 * n_per_level)))
    if n_per_level % n_keep != 0:
        raise ValueError(f"n_per_level ({n_per_level}) must be divisible by n_keep ({n_keep}).")
    n_chains = n_keep
    chain_len = n_per_level // n_chains
    rho = 0.8
    sqrt_1_m_rho2 = np.sqrt(1.0 - rho * rho)

    z = rng.standard_normal((n_per_level, n_steps))
    scores = _rollout_1d_paths(x0, xi, z, dt, x_left=x_left)

    p_est = 1.0
    cov2_sum = 0.0
    total_rollouts = n_per_level
    gamma_corr = 0.0  # Au & Beck (2001) MCMC chain autocorrelation factor for levels >= 1

    for lvl in range(max_levels):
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

        # Conditional pCN MCMC regeneration from top n_keep seeds
        seeds_z = z[order[:n_keep]].copy()
        seeds_s = scores[order[:n_keep]].copy()
        new_z = np.empty_like(z)
        new_s = np.empty_like(scores)
        chain_ind = np.empty((chain_len, n_chains), dtype=np.float64)

        curr_z = seeds_z
        curr_s = seeds_s
        for step_m in range(chain_len):
            prop_z = rho * curr_z + sqrt_1_m_rho2 * rng.standard_normal(curr_z.shape)
            prop_s = _rollout_1d_paths(x0, xi, prop_z, dt, x_left=x_left)
            total_rollouts += n_chains
            accept = prop_s > threshold
            curr_z = np.where(accept[:, None], prop_z, curr_z)
            curr_s = np.where(accept, prop_s, curr_s)
            new_z[step_m * n_chains : (step_m + 1) * n_chains] = curr_z
            new_s[step_m * n_chains : (step_m + 1) * n_chains] = curr_s

        z = new_z
        scores = new_s
        # Estimate lag autocorrelation factor gamma for next conditional level (Au & Beck 2001, Eq. 25)
        if chain_len > 2:
            # Next level threshold uses top p0 fraction; estimate lag correlation across chains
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

    se = p_est * np.sqrt(cov2_sum)
    return {
        "pf_sus": float(p_est),
        "se_sus": float(se),
        "cov_sus": float(np.sqrt(cov2_sum)),
        "total_rollouts": int(total_rollouts),
    }


def girsanov_is_1d(
    x0: float,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    grad_v_grid_fn: Callable[[np.ndarray, float], np.ndarray] | None,
    n_samples: int = 500,
    dt: float = 0.001,
    x_left: float = -1.5,
    t_min: float = 0.05,
    seed: int = 42,
    nx_grid: int = 256,
    nt_grid: int = 256,
    grad_grid: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    continuity_correction: bool = True,
) -> dict[str, float | np.ndarray]:
    """Certified unbiased Girsanov Importance Sampling using learned grad_x V_hat.

    Exact Doob-Girsanov tilted SDE (with time-reversal t_rem = T - s):
        dX_tilde = [f(X_tilde) - dV_dx(X_tilde, T - s)] ds + sqrt(eps) dW_tilde
    Control u_hat = -(1 / sqrt(eps)) * dV_dx(X_tilde, T - s).
    Exact discrete Radon-Nikodym weight:
        log w = sum_{k < hit} (-u_k * sqrt(dt) * eta_k - 0.5 * u_k^2 * dt).
    Applies Gobet's continuity shift x_eff = xb - 0.5826 * sqrt(eps * dt) when
    continuity_correction=True.
    """
    alpha, gamma, eps, xb = map(float, xi)
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))
    sqrt_dt = np.sqrt(dt)
    sqrt_eps_dt = np.sqrt(eps * dt)
    inv_sqrt_eps = 1.0 / np.sqrt(eps)
    xb_eff = xb - (0.5826 * sqrt_eps_dt if continuity_correction else 0.0)

    if grad_grid is None:
        if grad_v_grid_fn is None:
            raise ValueError("Provide either grad_grid or grad_v_grid_fn.")
        xg = np.linspace(x_left, xb, nx_grid, dtype=np.float64)
        tg = np.linspace(t_min, t_horizon, nt_grid, dtype=np.float64)
        xx, tt = np.meshgrid(xg, tg, indexing="ij")
        dv_dx_grid = grad_v_grid_fn(xx, tt)
    else:
        xg, tg, dv_dx_grid = grad_grid
        nx_grid, nt_grid = len(xg), len(tg)

    dx_g = xg[1] - xg[0]
    dt_g = tg[1] - tg[0]

    x = np.full(n_samples, x0, dtype=np.float64)
    alive = np.ones(n_samples, dtype=bool)
    hit = np.zeros(n_samples, dtype=bool)
    log_w = np.zeros(n_samples, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        xk = x[idx]
        t_rem = max(t_min, t_horizon - k * dt)

        # Bilinear lookup of dV/dx on precomputed grid
        fx = np.clip((xk - x_left) / dx_g, 0.0, nx_grid - 1.000001)
        ix = fx.astype(np.int64)
        wx = fx - ix

        ft = np.clip((t_rem - tg[0]) / dt_g, 0.0, nt_grid - 1.000001)
        it = int(ft)
        wt = ft - it

        dv0 = (1.0 - wx) * dv_dx_grid[ix, it] + wx * dv_dx_grid[ix + 1, it]
        dv1 = (1.0 - wx) * dv_dx_grid[ix, it + 1] + wx * dv_dx_grid[ix + 1, it + 1]
        dv_dx = np.clip((1.0 - wt) * dv0 + wt * dv1, -15.0, 15.0)

        u_k = -inv_sqrt_eps * dv_dx
        eta = rng.standard_normal(len(idx))

        log_w[idx] += -u_k * sqrt_dt * eta - 0.5 * (u_k * u_k) * dt
        drift_tilted = (-alpha * (xk**3 - xk) + gamma) - dv_dx
        x_next = xk + drift_tilted * dt + sqrt_eps_dt * eta

        # Reflecting boundary at x_left
        ref = x_next < x_left
        if np.any(ref):
            x_next[ref] = x_left + np.abs(x_left - x_next[ref])

        x[idx] = x_next
        newly_hit = x_next >= xb_eff
        if np.any(newly_hit):
            hit_idx = idx[newly_hit]
            hit[hit_idx] = True
            alive[hit_idx] = False

    weights = np.where(hit, np.exp(np.clip(log_w, -700.0, 50.0)), 0.0)
    pf_is = float(np.mean(weights))
    var_is = float(np.var(weights, ddof=1)) if n_samples > 1 else 0.0
    se_is = float(np.sqrt(var_is / n_samples))
    sum_w = float(np.sum(weights))
    sum_w2 = float(np.sum(weights * weights))
    ess_pct = float(100.0 * (sum_w * sum_w) / (n_samples * sum_w2)) if sum_w2 > 0.0 else 0.0

    # Cumulative estimate curve for convergence plotting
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
