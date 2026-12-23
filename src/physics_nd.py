"""High-dimensional Coupled Multi-Saddle Oscillator Chain Physics, CMC, SuS, AMS, and Girsanov IS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from scipy.special import log_ndtr, ndtr

from src.physics import _log_ndtr_torch, _logsumexp2_np


@dataclass(frozen=True)
class CoupledChainDomain:
    """d-dimensional non-gradient coupled multi-saddle Kramers-Ginzburg-Landau ring.

    Safe domain: two-sided slab D = {x in R^d : |s(x)| < b_th}, where s(x) = sum(x) / sqrt(d).
    Competing absorbing exit faces sit at s(x) = +b_th (positive channel) and s(x) = -b_th.
    """

    d: int = 8
    kappa_range: tuple[float, float] = (0.20, 0.55)
    delta_range: tuple[float, float] = (0.00, 0.22)
    eps_range: tuple[float, float] = (0.052, 0.140)
    b_th_range: tuple[float, float] = (1.02, 1.18)
    alpha: float = 1.10
    beta: float = 1.65
    swirl: float = 0.20
    mu_cpl: float = 0.18
    eta_nl: float = 0.20
    rho_corr: float = 0.08
    t_min: float = 0.20
    t_max: float = 2.50


def build_sigma_nd_np(d: int, rho_corr: float = 0.08) -> np.ndarray:
    """Symmetric positive-definite ring correlation matrix Sigma with Sigma @ u1 == u1."""
    if d < 2:
        raise ValueError(f"CoupledChainDomain requires d >= 2, got {d}.")
    eye = np.eye(d, dtype=np.float64)
    sp = np.roll(eye, 1, axis=1)
    sm = np.roll(eye, -1, axis=1)
    return (1.0 - rho_corr) * eye + 0.5 * rho_corr * (sp + sm)


def build_sigma_nd_torch(
    d: int,
    rho_corr: float = 0.08,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """PyTorch symmetric ring diffusion matrix Sigma with unit normal projection Sigma @ u1 == u1."""
    sig_np = build_sigma_nd_np(d, rho_corr=rho_corr)
    return torch.tensor(sig_np, device=device, dtype=dtype)


def drift_nd_np(
    x: np.ndarray,
    kappa: np.ndarray | float,
    delta: np.ndarray | float,
    domain: CoupledChainDomain = CoupledChainDomain(),
) -> np.ndarray:
    """Linear-growth non-gradient coupled multi-saddle drift f(x; kappa, delta) for shape (..., d)."""
    d = x.shape[-1]
    inv_sqd = 1.0 / math.sqrt(d)
    s = np.sum(x, axis=-1, keepdims=True) * inv_sqd
    s2 = s * s
    x_perp = x - s * inv_sqd
    r_perp2 = np.sum(x_perp * x_perp, axis=-1, keepdims=True)

    xp = np.roll(x, -1, axis=-1)
    xm = np.roll(x, 1, axis=-1)
    kap = np.asarray(kappa, dtype=x.dtype)
    del_v = np.asarray(delta, dtype=x.dtype)
    if kap.ndim == 1:
        kap = kap[:, None]
    if del_v.ndim == 1:
        del_v = del_v[:, None]

    f_lin = -domain.alpha * x + kap * (xp - 2.0 * x + xm) + domain.swirl * (xp - xm)
    denom_cpl = 1.0 + s2 + r_perp2
    f_s = (
        domain.beta * s * s2 / (1.0 + s2 * s2)
        + del_v * s2 / (1.0 + s2)
        - domain.mu_cpl * s * r_perp2 / denom_cpl
    ) * inv_sqd
    f_nl = -domain.mu_cpl * s2 * x_perp / denom_cpl - domain.eta_nl * (x * x * x) / (1.0 + x * x)
    return f_lin + f_s + f_nl


def drift_nd_torch(
    x: torch.Tensor,
    xi: torch.Tensor,
    domain: CoupledChainDomain = CoupledChainDomain(),
) -> torch.Tensor:
    """Vectorized PyTorch drift f(x; xi) returning shape (N, d)."""
    d = x.shape[-1]
    inv_sqd = 1.0 / math.sqrt(d)
    kappa = xi[:, 0:1]
    delta = xi[:, 1:2]

    s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
    s2 = s * s
    x_perp = x - s * inv_sqd
    r_perp2 = torch.sum(x_perp * x_perp, dim=-1, keepdim=True)

    xp = torch.roll(x, -1, dims=-1)
    xm = torch.roll(x, 1, dims=-1)
    f_lin = -domain.alpha * x + kappa * (xp - 2.0 * x + xm) + domain.swirl * (xp - xm)
    denom_cpl = 1.0 + s2 + r_perp2
    f_s = (
        domain.beta * s * s2 / (1.0 + s2 * s2)
        + delta * s2 / (1.0 + s2)
        - domain.mu_cpl * s * r_perp2 / denom_cpl
    ) * inv_sqd
    f_nl = -domain.mu_cpl * s2 * x_perp / denom_cpl - domain.eta_nl * (x * x * x) / (1.0 + x * x)
    return f_lin + f_s + f_nl


def sample_parameters_nd(
    n: int,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    canonical_prob: float = 0.15,
) -> np.ndarray:
    """Sample 4D parameter matrix [kappa, delta, eps, b_th] with mixed canonical anchors."""
    kappa = rng.uniform(domain.kappa_range[0], domain.kappa_range[1], size=n)
    delta = rng.uniform(domain.delta_range[0], domain.delta_range[1], size=n)
    log_eps = rng.uniform(math.log(domain.eps_range[0]), math.log(domain.eps_range[1]), size=n)
    eps = np.exp(log_eps)
    b_th = rng.uniform(domain.b_th_range[0], domain.b_th_range[1], size=n)
    xi = np.stack([kappa, delta, eps, b_th], axis=-1).astype(np.float32)

    if canonical_prob > 0.0 and n > 0:
        n_can = max(1, int(round(canonical_prob * n)))
        # Span symmetric (delta=0) and asymmetric (delta>0) multi-saddle regimes
        xi[:n_can, 0] = rng.uniform(0.30, 0.44, size=n_can).astype(np.float32)
        half_sym = max(1, n_can // 2)
        xi[:half_sym, 1] = 0.0
        xi[half_sym:n_can, 1] = rng.uniform(0.08, 0.22, size=n_can - half_sym).astype(np.float32)
        xi[:n_can, 2] = np.exp(
            rng.uniform(math.log(0.052), math.log(0.080), size=n_can)
        ).astype(np.float32)
        xi[:n_can, 3] = rng.uniform(1.06, 1.16, size=n_can).astype(np.float32)
        rng.shuffle(xi)
    return xi


def chain_short_time_ic_nd_np(
    x: np.ndarray,
    t0: float,
    xi: np.ndarray,
    domain: CoupledChainDomain = CoupledChainDomain(),
) -> tuple[np.ndarray, np.ndarray]:
    """Two-channel tangent-plane Inverse-Gaussian short-time IC across s = +-b_th at t0."""
    x_arr = np.asarray(x, dtype=np.float64)
    xi_arr = np.asarray(xi, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[None, :]
    if xi_arr.ndim == 1:
        xi_arr = np.broadcast_to(xi_arr[None, :], (len(x_arr), 4))

    d = x_arr.shape[-1]
    inv_sqd = 1.0 / math.sqrt(d)
    kappa = xi_arr[:, 0]
    delta = xi_arr[:, 1]
    eps = np.maximum(xi_arr[:, 2], 1e-8)
    b_th = xi_arr[:, 3]

    s = np.sum(x_arr, axis=-1) * inv_sqd
    f_vec = drift_nd_np(x_arr, kappa, delta, domain=domain)
    mu_s = np.sum(f_vec, axis=-1) * inv_sqd

    # Since Sigma @ u1 == u1, normal diffusion variance across s = +-b_th is exactly eps.
    denom = np.sqrt(eps * t0)
    dp_raw = b_th - s
    dm_raw = b_th + s

    dp = np.maximum(dp_raw, 1e-10)
    lp_1 = log_ndtr((-dp + mu_s * t0) / denom)
    lp_2 = (2.0 * mu_s * dp) / eps + log_ndtr((-dp - mu_s * t0) / denom)
    log_pf_plus = np.where(dp_raw <= 1e-10, 0.0, np.minimum(_logsumexp2_np(lp_1, lp_2), 0.0))

    dm = np.maximum(dm_raw, 1e-10)
    mu_neg = -mu_s
    lm_1 = log_ndtr((-dm + mu_neg * t0) / denom)
    lm_2 = (2.0 * mu_neg * dm) / eps + log_ndtr((-dm - mu_neg * t0) / denom)
    log_pf_minus = np.where(dm_raw <= 1e-10, 0.0, np.minimum(_logsumexp2_np(lm_1, lm_2), 0.0))

    log_pf = np.minimum(_logsumexp2_np(log_pf_plus, log_pf_minus), 0.0)
    v_ic = np.maximum(-eps * log_pf, 0.0)
    pf_ic = np.exp(log_pf)
    return pf_ic, v_ic


def chain_short_time_ic_nd_torch(
    x: torch.Tensor,
    t0: float,
    xi: torch.Tensor,
    domain: CoupledChainDomain = CoupledChainDomain(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch two-channel tangent-plane Inverse-Gaussian short-time IC at t0."""
    d = x.shape[-1]
    inv_sqd = 1.0 / math.sqrt(d)
    eps = torch.clamp(xi[:, 2:3], min=1e-7)
    b_th = xi[:, 3:4]

    s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
    f_vec = drift_nd_torch(x, xi, domain=domain)
    mu_s = torch.sum(f_vec, dim=-1, keepdim=True) * inv_sqd
    denom = torch.sqrt(eps * t0)

    dp_raw = b_th - s
    dm_raw = b_th + s

    dp = torch.clamp(dp_raw, min=1e-7)
    lp_1 = _log_ndtr_torch((-dp + mu_s * t0) / denom)
    lp_2 = (2.0 * mu_s * dp) / eps + _log_ndtr_torch((-dp - mu_s * t0) / denom)
    log_pf_plus = torch.where(
        dp_raw <= 1e-7,
        torch.zeros_like(dp_raw),
        torch.clamp(torch.logaddexp(lp_1, lp_2), max=0.0),
    )

    dm = torch.clamp(dm_raw, min=1e-7)
    mu_neg = -mu_s
    lm_1 = _log_ndtr_torch((-dm + mu_neg * t0) / denom)
    lm_2 = (2.0 * mu_neg * dm) / eps + _log_ndtr_torch((-dm - mu_neg * t0) / denom)
    log_pf_minus = torch.where(
        dm_raw <= 1e-7,
        torch.zeros_like(dm_raw),
        torch.clamp(torch.logaddexp(lm_1, lm_2), max=0.0),
    )

    log_pf = torch.clamp(torch.logaddexp(log_pf_plus, log_pf_minus), max=0.0)
    v_ic = torch.clamp(-eps * log_pf, min=0.0)
    pf_ic = torch.exp(log_pf)
    return pf_ic, v_ic


def _drift_batch(
    x: torch.Tensor,
    kappa: float,
    delta: float,
    domain: CoupledChainDomain,
) -> torch.Tensor:
    """Vectorized drift for batch trajectories x (N, d)."""
    d = x.shape[1]
    inv_sqd = 1.0 / math.sqrt(d)
    s = torch.sum(x, dim=1, keepdim=True) * inv_sqd
    s2 = s * s
    x_perp = x - s * inv_sqd
    r_perp2 = torch.sum(x_perp * x_perp, dim=1, keepdim=True)

    xp = torch.roll(x, -1, dims=1)
    xm = torch.roll(x, 1, dims=1)
    f_lin = -domain.alpha * x + kappa * (xp - 2.0 * x + xm) + domain.swirl * (xp - xm)
    denom_cpl = 1.0 + s2 + r_perp2
    f_s = (
        domain.beta * s * s2 / (1.0 + s2 * s2)
        + delta * s2 / (1.0 + s2)
        - domain.mu_cpl * s * r_perp2 / denom_cpl
    ) * inv_sqd
    f_nl = -domain.mu_cpl * s2 * x_perp / denom_cpl - domain.eta_nl * (x * x * x) / (1.0 + x * x)
    return f_lin + f_s + f_nl


@torch.no_grad()
def _rollout_nd_paths_stats(
    x0: np.ndarray,
    xi: tuple[float, float, float, float] | np.ndarray,
    noise_z: np.ndarray,
    dt: float,
    domain: CoupledChainDomain,
    sigma_t: torch.Tensor,
    continuity_correction: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out n-D float32 paths via correlated Sigma returning (max|s|-b_eff, hit_sign, hit_time)."""
    kappa, delta, eps, b_th = map(float, xi)
    n_traj, n_steps, d = noise_z.shape
    inv_sqd = 1.0 / math.sqrt(d)
    b_eff = b_th - (0.5826 * math.sqrt(eps * dt) if continuity_correction else 0.0)
    sq = math.sqrt(eps * dt)

    z_t = torch.from_numpy(np.ascontiguousarray(noise_z, dtype=np.float32))
    sig32 = sigma_t.to(torch.float32)
    z_corr = torch.matmul(z_t.reshape(-1, d), sig32).reshape(n_traj, n_steps, d)

    x0_arr = np.asarray(x0, dtype=np.float32)
    if x0_arr.ndim == 1:
        x = torch.from_numpy(np.broadcast_to(x0_arr[None, :], (n_traj, d)).copy())
    else:
        x = torch.from_numpy(x0_arr.copy())

    s0 = torch.sum(x, dim=1) * inv_sqd
    max_abs = torch.abs(s0)
    hit_sign = torch.where(max_abs >= b_eff, torch.sign(s0), torch.zeros(n_traj, dtype=torch.float32))
    hit_time = torch.where(max_abs >= b_eff, torch.zeros(n_traj, dtype=torch.float32), torch.full((n_traj,), float("nan"), dtype=torch.float32))
    done = max_abs >= b_eff

    for k in range(n_steps):
        x = x + _drift_batch(x, kappa, delta, domain) * dt + sq * z_corr[:, k, :]
        s = torch.sum(x, dim=1) * inv_sqd
        abs_s = torch.abs(s)
        max_abs = torch.maximum(max_abs, abs_s)
        newly = (~done) & (abs_s >= b_eff)
        if torch.any(newly):
            hit_sign[newly] = torch.sign(s[newly])
            hit_time[newly] = (k + 1) * dt
            done[newly] = True

    return (
        (max_abs.double() - b_eff).numpy(),
        hit_sign.double().numpy(),
        hit_time.double().numpy(),
    )


def _truncated_kde_pdf(
    hit_times: np.ndarray,
    t_eval: np.ndarray,
    t_horizon: float,
    total_mass: float,
    bw: float = 0.12,
) -> np.ndarray:
    """Truncated Gaussian KDE inside [0, t_horizon] preserving exact slope at t_horizon."""
    if len(hit_times) < 2 or total_mass <= 0.0:
        return np.zeros_like(t_eval, dtype=np.float64)
    taus = np.clip(hit_times[np.isfinite(hit_times)], 1e-4, t_horizon)
    if len(taus) < 2:
        return np.zeros_like(t_eval, dtype=np.float64)
    norms = np.maximum(ndtr((t_horizon - taus) / bw) - ndtr((0.0 - taus) / bw), 1e-8)
    diff = (t_eval[:, None] - taus[None, :]) / bw
    kernels = np.exp(-0.5 * diff * diff) / (math.sqrt(2.0 * math.pi) * bw * norms[None, :])
    cond_pdf = np.mean(kernels, axis=1)
    return cond_pdf * total_mass


def crude_mc_nd(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_samples: int = 200000,
    dt: float = 0.02,
    domain: CoupledChainDomain | None = None,
    seed: int = 42,
    chunk_size: int = 25000,
    continuity_correction: bool = True,
) -> dict[str, float]:
    """Chunked Crude Monte Carlo reference estimator for d-dimensional coupled chain."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.shape[-1]
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    sig_t = build_sigma_nd_torch(d, rho_corr=dom.rho_corr, dtype=torch.float64).t().contiguous()
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))

    hits = 0
    pos_hits = 0
    done = 0
    while done < n_samples:
        cur = min(chunk_size, n_samples - done)
        z = rng.standard_normal((cur, n_steps, d))
        scores, hsign, _ = _rollout_nd_paths_stats(
            x0_arr, xi, z, dt, dom, sig_t, continuity_correction=continuity_correction
        )
        m_hit = scores >= 0.0
        hits += int(np.sum(m_hit))
        pos_hits += int(np.sum(hsign[m_hit] > 0.0))
        done += cur

    pf = hits / float(n_samples)
    se = math.sqrt(max(pf * (1.0 - pf), 0.0) / float(n_samples))
    pos_frac = float(pos_hits / hits) if hits > 0 else float("nan")
    return {
        "pf_mc": float(pf),
        "se_mc": float(se),
        "n_samples": int(n_samples),
        "pos_exit_frac": pos_frac,
    }


def subset_simulation_nd(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_per_level: int = 2500,
    p0: float = 0.20,
    dt: float = 0.02,
    domain: CoupledChainDomain | None = None,
    seed: int = 42,
    max_levels: int = 12,
    continuity_correction: bool = True,
    t_fpft_grid: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Unbiased d-dimensional Subset Simulation (Au & Beck, 2001) tracking competing saddles."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.shape[-1]
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    sig_t = build_sigma_nd_torch(d, rho_corr=dom.rho_corr, dtype=torch.float64).t().contiguous()
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_horizon / dt))

    n_keep = max(1, int(round(p0 * n_per_level)))
    if n_per_level % n_keep != 0:
        raise ValueError(f"n_per_level ({n_per_level}) must be divisible by n_keep ({n_keep}).")
    n_chains = n_keep
    chain_len = n_per_level // n_chains
    rho = 0.8
    sqrt_1_m_rho2 = math.sqrt(1.0 - rho * rho)

    z = rng.standard_normal((n_per_level, n_steps, d))
    scores, hsign, htime = _rollout_nd_paths_stats(
        x0_arr, xi, z, dt, dom, sig_t, continuity_correction=continuity_correction
    )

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
        curr_sg = hsign[order[:n_keep]].copy()
        curr_tm = htime[order[:n_keep]].copy()

        new_z = np.empty_like(z)
        new_s = np.empty_like(scores)
        new_sg = np.empty_like(hsign)
        new_tm = np.empty_like(htime)

        for step_m in range(chain_len):
            prop_z = rho * curr_z + sqrt_1_m_rho2 * rng.standard_normal(curr_z.shape)
            prop_s, prop_sg, prop_tm = _rollout_nd_paths_stats(
                x0_arr, xi, prop_z, dt, dom, sig_t, continuity_correction=continuity_correction
            )
            total_rollouts += n_chains
            accept = prop_s > threshold
            curr_z = np.where(accept[:, None, None], prop_z, curr_z)
            curr_s = np.where(accept, prop_s, curr_s)
            curr_sg = np.where(accept, prop_sg, curr_sg)
            curr_tm = np.where(accept, prop_tm, curr_tm)

            sl = slice(step_m * n_chains, (step_m + 1) * n_chains)
            new_z[sl] = curr_z
            new_s[sl] = curr_s
            new_sg[sl] = curr_sg
            new_tm[sl] = curr_tm

        z, scores, hsign, htime = new_z, new_s, new_sg, new_tm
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

    hit_mask = scores >= 0.0
    pos_frac = float(np.mean(hsign[hit_mask] > 0.0)) if np.any(hit_mask) else float("nan")
    se = p_est * math.sqrt(cov2_sum)
    out: dict[str, float | np.ndarray] = {
        "pf_sus": float(p_est),
        "se_sus": float(se),
        "cov_sus": float(math.sqrt(cov2_sum)),
        "pos_exit_frac": pos_frac,
        "total_rollouts": int(total_rollouts),
    }
    if t_fpft_grid is not None:
        out["fpft_pdf"] = _truncated_kde_pdf(htime[hit_mask], t_fpft_grid, t_horizon, p_est, bw=0.12)
    return out


@torch.no_grad()
def ams_nd(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    n_particles: int = 1600,
    discard_frac: float = 0.15,
    dt: float = 0.02,
    domain: CoupledChainDomain | None = None,
    seed: int = 42,
    max_iters: int = 250,
    continuity_correction: bool = True,
) -> dict[str, float]:
    """Unbiased Cerou-Guyader Adaptive Multilevel Splitting (AMS) on |s(X_t)|."""
    x0_arr = np.asarray(x0, dtype=np.float32)
    d = x0_arr.shape[-1]
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    sig_t = build_sigma_nd_torch(d, rho_corr=dom.rho_corr, dtype=torch.float32).t().contiguous()
    kappa, delta, eps, b_th = map(float, xi)
    rng = np.random.default_rng(seed)

    n_steps = int(round(t_horizon / dt))
    inv_sqd = 1.0 / math.sqrt(d)
    b_eff = b_th - (0.5826 * math.sqrt(eps * dt) if continuity_correction else 0.0)
    sq = math.sqrt(eps * dt)
    n_drop = max(1, int(round(discard_frac * n_particles)))

    paths = torch.zeros((n_particles, n_steps + 1, d), dtype=torch.float32)
    if x0_arr.ndim == 1:
        paths[:, 0, :] = torch.from_numpy(x0_arr)
    else:
        paths[:, 0, :] = torch.from_numpy(x0_arr[:n_particles])

    z_init = torch.from_numpy(rng.standard_normal((n_particles, n_steps, d)).astype(np.float32))
    z_corr = torch.matmul(z_init.reshape(-1, d), sig_t).reshape(n_particles, n_steps, d)
    for k in range(n_steps):
        cur = paths[:, k, :]
        paths[:, k + 1, :] = cur + _drift_batch(cur, kappa, delta, dom) * dt + sq * z_corr[:, k, :]

    s_vals = torch.sum(paths, dim=-1) * inv_sqd  # (N, n_steps+1)
    abs_s = torch.abs(s_vals)
    scores, _ = torch.max(abs_s, dim=1)  # (N,)

    p_surv = 1.0
    total_rollouts = n_particles
    for _ in range(max_iters):
        sorted_s, _ = torch.sort(scores)
        z_lvl = float(sorted_s[n_drop - 1].item())
        if z_lvl >= b_eff:
            break
        kill_mask = scores <= z_lvl
        n_kill = int(torch.sum(kill_mask).item())
        if n_kill == 0 or n_kill >= n_particles:
            break

        p_surv *= float(n_particles - n_kill) / float(n_particles)
        surv_idx = torch.nonzero(~kill_mask, as_tuple=False).squeeze(-1)
        kill_idx = torch.nonzero(kill_mask, as_tuple=False).squeeze(-1)

        pick = surv_idx[torch.from_numpy(rng.integers(0, len(surv_idx), size=n_kill))]
        exceed = abs_s[pick] > z_lvl
        k_star = torch.argmax(exceed.to(torch.int64), dim=1)

        paths[kill_idx] = paths[pick]
        min_k = int(torch.min(k_star).item())
        if min_k < n_steps:
            rem_steps = n_steps - min_k
            z_rem = torch.from_numpy(rng.standard_normal((n_kill, rem_steps, d)).astype(np.float32))
            z_rem_corr = torch.matmul(z_rem.reshape(-1, d), sig_t).reshape(n_kill, rem_steps, d)
            cur = paths[kill_idx, min_k, :].clone()
            for step_off in range(rem_steps):
                k = min_k + step_off
                active = k >= k_star
                nxt = cur + _drift_batch(cur, kappa, delta, dom) * dt + sq * z_rem_corr[:, step_off, :]
                cur = torch.where(active[:, None], nxt, paths[kill_idx, k + 1, :])
                paths[kill_idx, k + 1, :] = cur

        s_vals[kill_idx] = torch.sum(paths[kill_idx], dim=-1) * inv_sqd
        abs_s[kill_idx] = torch.abs(s_vals[kill_idx])
        scores[kill_idx], _ = torch.max(abs_s[kill_idx], dim=1)
        total_rollouts += n_kill

    hit_mask = scores >= b_eff
    n_hit = int(torch.sum(hit_mask).item())
    pf_ams = p_surv * (float(n_hit) / float(n_particles))

    if n_hit > 0:
        hit_abs = abs_s[hit_mask] >= b_eff
        k_first = torch.argmax(hit_abs.to(torch.int64), dim=1)
        hit_s = s_vals[hit_mask, k_first]
        pos_frac = float(torch.mean((hit_s > 0.0).to(torch.float64)).item())
    else:
        pos_frac = float("nan")

    return {
        "pf_ams": float(pf_ams),
        "pos_exit_frac": pos_frac,
        "total_rollouts": int(total_rollouts),
    }


def girsanov_is_nd(
    x0: np.ndarray,
    t_horizon: float,
    xi: tuple[float, float, float, float] | np.ndarray,
    grad_v_fn: Callable[[np.ndarray, float], np.ndarray],
    n_samples: int = 500,
    dt: float = 0.02,
    domain: CoupledChainDomain | None = None,
    seed: int = 42,
    continuity_correction: bool = True,
) -> dict[str, float | np.ndarray]:
    """Certified unbiased d-dimensional Girsanov IS querying neural grad_x V along alive paths."""
    x0_arr = np.asarray(x0, dtype=np.float64)
    d = x0_arr.shape[-1]
    dom = domain if domain is not None and domain.d == d else CoupledChainDomain(d=d)
    sig_np = build_sigma_nd_np(d, rho_corr=dom.rho_corr)
    kappa, delta, eps, b_th = map(float, xi)
    rng = np.random.default_rng(seed)

    n_steps = int(round(t_horizon / dt))
    sqrt_dt = math.sqrt(dt)
    sq_eps_dt = math.sqrt(eps * dt)
    inv_sq_eps = 1.0 / math.sqrt(eps)
    sq_eps = math.sqrt(eps)
    inv_sqd = 1.0 / math.sqrt(d)
    b_eff = b_th - (0.5826 * math.sqrt(eps * dt) if continuity_correction else 0.0)

    if x0_arr.ndim == 1:
        x = np.broadcast_to(x0_arr[None, :], (n_samples, d)).copy()
    else:
        x = x0_arr.copy()

    s0 = np.sum(x, axis=1) * inv_sqd
    alive = np.abs(s0) < b_eff
    hit = ~alive
    hit_sign = np.where(hit, np.sign(s0), 0.0)
    log_w = np.zeros(n_samples, dtype=np.float64)

    for k in range(n_steps):
        if not np.any(alive):
            break
        idx = np.flatnonzero(alive)
        xa = x[idx]
        t_rem = max(dom.t_min, t_horizon - k * dt)

        grad_v = np.asarray(grad_v_fn(xa, t_rem), dtype=np.float64)
        # Optimal Brownian control: u = -eps^{-1/2} Sigma^T grad_x V (row-vector product for general Sigma)
        u = np.clip(-inv_sq_eps * (grad_v @ sig_np), -12.0, 12.0)

        eta = rng.standard_normal((len(idx), d))
        log_w[idx] += -np.sum(u * eta, axis=1) * sqrt_dt - 0.5 * np.sum(u * u, axis=1) * dt

        f_drift = drift_nd_np(xa, kappa, delta, domain=dom)
        ctrl_drift = sq_eps * (u @ sig_np.T)
        diff_step = sq_eps_dt * (eta @ sig_np.T)
        x_next = xa + (f_drift + ctrl_drift) * dt + diff_step
        x[idx] = x_next

        s_next = np.sum(x_next, axis=1) * inv_sqd
        newly = np.abs(s_next) >= b_eff
        if np.any(newly):
            h_idx = idx[newly]
            hit[h_idx] = True
            hit_sign[h_idx] = np.sign(s_next[newly])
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
        pos_frac = float(np.mean(hit_sign[hit] > 0.0))
    else:
        pf_is = 0.0
        var_is = 0.0
        ess_pct = 0.0
        weights = np.zeros(n_samples, dtype=np.float64)
        pos_frac = float("nan")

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
        "pos_exit_frac": pos_frac,
        "weights": weights,
        "running_mean": running_mean,
        "running_se": running_se,
    }
