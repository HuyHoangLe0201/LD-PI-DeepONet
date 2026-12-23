"""Sampling & two-channel multi-saddle Doob-Girsanov tube strategies for n-D chains."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.models_nd import LDPI_DeepONetND, VanillaBKE_PIDeepONetND, normalize_params_nd
from src.physics_nd import (
    CoupledChainDomain,
    build_sigma_nd_torch,
    chain_short_time_ic_nd_np,
    drift_nd_torch,
    sample_parameters_nd,
)
from src.utils import filter_action_corridor, sample_multi_horizon_np


def _sample_slab_states_nd(
    b_th_arr: np.ndarray,
    d: int,
    rng: np.random.Generator,
    boundary_focus: bool = True,
) -> np.ndarray:
    """Sample points inside |s(x)| < b_th with balanced +/- boundary layers and transverse modes."""
    n = len(b_th_arr)
    inv_sqd = 1.0 / math.sqrt(d)

    s_vals = np.empty(n, dtype=np.float32)
    if boundary_focus:
        n1 = int(0.40 * n)
        n2 = int(0.35 * n)
        s_vals[:n1] = rng.uniform(-0.98 * b_th_arr[:n1], 0.98 * b_th_arr[:n1]).astype(np.float32)
        signs = np.where(rng.random(n2) < 0.5, -1.0, 1.0)
        offsets = rng.uniform(0.002, 0.26, size=n2)
        s_vals[n1 : n1 + n2] = (signs * (b_th_arr[n1 : n1 + n2] - offsets)).astype(np.float32)
        s_vals[n1 + n2 :] = np.clip(
            rng.normal(0.0, 0.30, size=n - n1 - n2),
            -0.98 * b_th_arr[n1 + n2 :],
            0.98 * b_th_arr[n1 + n2 :],
        ).astype(np.float32)
    else:
        s_vals[:] = rng.uniform(-0.98 * b_th_arr, 0.98 * b_th_arr).astype(np.float32)

    # Orthogonal Gaussian perturbation perpendicular to u1 = ones(d) / sqrt(d)
    # Match thermal shell for d > 10 so synthetic states stay physically scaled without norm inflation.
    dim_scale = 1.0 if d <= 10 else math.sqrt(10.0 / float(d))
    perp_std = np.where(rng.random(n) < 0.6, 0.18, 0.36).astype(np.float32)[:, None] * dim_scale
    g = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32) * perp_std
    g_proj = np.sum(g, axis=1, keepdims=True) * inv_sqd
    x_perp = g - g_proj * inv_sqd
    return s_vals[:, None] * inv_sqd + x_perp


def sample_boundary_points_nd(
    n_pts: int,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample symmetric absorbing boundary points on |s(x)| == b_th for soft-BC baselines."""
    xi_np = sample_parameters_nd(n_pts, domain, rng, canonical_prob=0.10)
    b_th = xi_np[:, 3:4]
    inv_sqd = 1.0 / math.sqrt(domain.d)
    signs = np.where(rng.random((n_pts, 1)) < 0.5, -1.0, 1.0).astype(np.float32)
    b_scale = 0.22 * (1.0 if domain.d <= 10 else math.sqrt(10.0 / float(domain.d)))
    g = rng.normal(0.0, b_scale, size=(n_pts, domain.d)).astype(np.float32)
    x_perp = g - (np.sum(g, axis=1, keepdims=True) * inv_sqd) * inv_sqd
    x_bc = signs * b_th * inv_sqd + x_perp
    t_bc = rng.uniform(domain.t_min, domain.t_max, size=(n_pts, 1)).astype(np.float32)
    return (
        torch.from_numpy(xi_np).to(device),
        torch.from_numpy(x_bc).to(device),
        torch.from_numpy(t_bc).to(device),
    )


def build_ic_pool_nd(
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_pool_params: int = 96,
    pts_per_param: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute pool of two-channel short-time IG targets (Pf_ic, V_ic) at t_min."""
    xi_pool = sample_parameters_nd(n_pool_params, domain, rng)
    n_tot = n_pool_params * pts_per_param
    xi_rep = np.repeat(xi_pool, pts_per_param, axis=0)
    x_np = _sample_slab_states_nd(xi_rep[:, 3], domain.d, rng, boundary_focus=True)
    pf_np, v_np = chain_short_time_ic_nd_np(x_np, domain.t_min, xi_rep, domain=domain)
    return (
        torch.from_numpy(xi_pool).to(device),
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(pf_np.astype(np.float32)[:, None]).to(device),
        torch.from_numpy(v_np.astype(np.float32)[:, None]).to(device),
    )


def sample_ic_batch_from_pool_nd(
    ic_pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_points: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice IC mini-batch returning (xi, x, pf_ic, v_ic, xi_unique, ic_idx)."""
    xi_pool, x_all, pf_all, v_all = ic_pool
    n_pool = len(xi_pool)
    pts_per = len(x_all) // n_pool
    idx = rng.integers(0, len(x_all), size=n_points, dtype=np.int64)
    p_idx_np = idx // pts_per
    idx_t = torch.from_numpy(idx).to(device)
    p_idx = torch.from_numpy(p_idx_np).to(device)
    return xi_pool[p_idx], x_all[idx_t], pf_all[idx_t], v_all[idx_t], xi_pool, p_idx


def sample_uniform_nd_stratified_indexed(
    n_params: int,
    pts_per_param: int,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample stratified n-D collocation batch returning (xi, x, t, xi_param, pde_idx)."""
    xi_param_np = sample_parameters_nd(n_params, domain, rng)
    n_tot = n_params * pts_per_param
    p_idx_np = np.repeat(np.arange(n_params, dtype=np.int64), pts_per_param)
    xi_rep = xi_param_np[p_idx_np]

    x_np = _sample_slab_states_nd(xi_rep[:, 3], domain.d, rng, boundary_focus=True)
    # Bias half toward short times to resolve sharp transition curvature
    u = rng.random((n_tot, 1))
    t_early = domain.t_min * ((domain.t_max / domain.t_min) ** (u * 0.55))
    t_unif = rng.uniform(domain.t_min, domain.t_max, size=(n_tot, 1))
    t_np = np.where(rng.random((n_tot, 1)) < 0.45, t_early, t_unif).astype(np.float32)

    return (
        torch.from_numpy(xi_rep).to(device),
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(t_np).to(device),
        torch.from_numpy(xi_param_np).to(device),
        torch.from_numpy(p_idx_np).to(device),
    )


def sample_true_uniform_nd_indexed(
    n_params: int,
    pts_per_param: int,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample genuinely uniform n-D collocation points over D x [t_min, t_max] for Phase-1 warm-up."""
    xi_param_np = sample_parameters_nd(n_params, domain, rng)
    n_tot = n_params * pts_per_param
    p_idx_np = np.repeat(np.arange(n_params, dtype=np.int64), pts_per_param)
    xi_rep = xi_param_np[p_idx_np]

    x_np = _sample_slab_states_nd(xi_rep[:, 3], domain.d, rng, boundary_focus=False)
    t_np = rng.uniform(domain.t_min, domain.t_max, size=(n_tot, 1)).astype(np.float32)

    return (
        torch.from_numpy(xi_rep).to(device),
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(t_np).to(device),
        torch.from_numpy(xi_param_np).to(device),
        torch.from_numpy(p_idx_np).to(device),
    )


def build_doob_girsanov_tube_buffer_nd(
    model: LDPI_DeepONetND,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_params: int = 80,
    trajs_per_param: int = 12,
    n_steps: int = 60,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Phase-2 d-dimensional Doob-Girsanov rare-event tube across both competing saddles."""
    model.eval()
    d = domain.d
    inv_sqd = 1.0 / math.sqrt(d)
    xi_pool_np = sample_parameters_nd(n_params, domain, rng)
    xi_pool = torch.from_numpy(xi_pool_np).to(device)
    n_traj = n_params * trajs_per_param
    traj_pidx = torch.arange(n_params, device=device).repeat_interleave(trajs_per_param)
    xi_traj = xi_pool[traj_pidx]

    b_traj = xi_traj[:, 3:4]
    eps = xi_traj[:, 2:3]
    dt = (domain.t_max - domain.t_min) / n_steps
    sq_eps_dt = torch.sqrt(eps * dt)
    sigma = build_sigma_nd_torch(d, rho_corr=domain.rho_corr, device=device, dtype=torch.float32)
    d_mat = torch.matmul(sigma, sigma.t())

    n_nom = int(round(0.50 * n_traj))
    n_orig = max(2, int(round(0.25 * n_traj)))
    b_np = xi_pool_np[traj_pidx.cpu().numpy(), 3]
    x_init = np.empty((n_traj, d), dtype=np.float32)
    # Tight origin core + equilibrium basin + broad (-0.65b, +0.65b) starts across both saddles
    dim_scale = 1.0 if d <= 10 else math.sqrt(10.0 / float(d))
    n_orig_core = n_orig // 2
    x_init[:n_orig_core] = rng.normal(0.0, 0.015 * dim_scale, size=(n_orig_core, d)).astype(np.float32)
    x_init[n_orig_core:n_orig] = rng.normal(0.0, 0.05 * dim_scale, size=(n_orig - n_orig_core, d)).astype(np.float32)
    x_init[n_orig:n_nom] = rng.normal(0.0, 0.16 * dim_scale, size=(n_nom - n_orig, d)).astype(np.float32)
    s_broad = rng.uniform(-0.65 * b_np[n_nom:], 0.65 * b_np[n_nom:]).astype(np.float32)[:, None]
    gp = rng.normal(0.0, 0.22 * dim_scale, size=(n_traj - n_nom, d)).astype(np.float32)
    x_perp = gp - (np.sum(gp, axis=1, keepdims=True) * inv_sqd) * inv_sqd
    x_init[n_nom:] = s_broad * inv_sqd + x_perp

    t_horiz_np = sample_multi_horizon_np(n_traj, domain.t_min, domain.t_max, rng)
    t_orig = np.where(
        rng.random(n_orig) < 0.30,
        float(domain.t_max),
        rng.uniform(0.50 * domain.t_max, domain.t_max, size=n_orig),
    ).astype(np.float32)
    t_horiz_np[:n_orig] = t_orig
    t_horiz = torch.from_numpy(t_horiz_np).to(device).unsqueeze(-1)

    x = torch.from_numpy(x_init).to(device)
    alive = torch.ones(n_traj, dtype=torch.bool, device=device)

    buf_pidx: list[torch.Tensor] = []
    buf_x: list[torch.Tensor] = []
    buf_t: list[torch.Tensor] = []
    buf_ratio: list[torch.Tensor] = []

    with torch.no_grad():
        b_pool = model.branch(normalize_params_nd(xi_pool))
        for step in range(n_steps):
            if not torch.any(alive):
                break
            idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
            xa = x[idx]
            pidx_a = traj_pidx[idx]
            xi_a = xi_traj[idx]
            ta = torch.clamp(t_horiz[idx] - step * dt, min=domain.t_min)

            v_a, grad_v = model.grad_v_with_branch(b_pool[pidx_a], xi_a, xa, ta)
            grad_v = torch.clamp(grad_v, -12.0, 12.0)

            eps_a = torch.clamp(xi_a[:, 2:3], min=1e-4)
            ctrl_drift = -torch.matmul(grad_v, d_mat)

            buf_pidx.append(pidx_a)
            buf_x.append(xa)
            buf_t.append(ta)
            buf_ratio.append((v_a / eps_a).squeeze(-1))

            f_drift = drift_nd_torch(xa, xi_a, domain=domain)
            noise = torch.matmul(torch.randn((len(idx), d), dtype=torch.float32, device=device), sigma.t())
            x_next = xa + (f_drift + ctrl_drift) * dt + sq_eps_dt[idx] * noise
            x[idx] = x_next

            abs_s = torch.abs(torch.sum(x_next, dim=-1, keepdim=True) * inv_sqd)
            hit = (abs_s >= b_traj[idx]).squeeze(-1)
            expired = ((t_horiz[idx] - (step + 1) * dt) < domain.t_min).squeeze(-1)
            done_mask = hit | expired
            if torch.any(done_mask):
                alive[idx[done_mask]] = False

    model.train()
    if not buf_x:
        _, x_u, t_u, xi_p, p_idx = sample_uniform_nd_stratified_indexed(
            n_params, trajs_per_param, domain, rng, device
        )
        return xi_p, p_idx, x_u, t_u

    f_pidx, f_x, f_t = filter_action_corridor(
        buf_pidx, buf_x, buf_t, buf_ratio, rng=rng
    )
    return xi_pool, f_pidx, f_x, f_t


def _eval_bke_abs_residuals_nd(
    model: VanillaBKE_PIDeepONetND,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int,
    pts_per_param: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    model.eval()
    xi, x, t, xi_param, pde_idx = sample_uniform_nd_stratified_indexed(
        n_cand_params, pts_per_param, domain, rng, device
    )
    with torch.no_grad():
        b_u = model.branch(normalize_params_nd(xi_param))
        _, grad_pf, pft, trace_est, _, _ = model.forward_stde_jet_with_branch(
            b_u[pde_idx], xi, x, t, trace_mode="stde", n_probes=4
        )
        f_drift = drift_nd_torch(x, xi, domain=domain)
        res = torch.abs(-pft + torch.sum(f_drift * grad_pf, dim=-1, keepdim=True) + 0.5 * xi[:, 2:3] * trace_est).squeeze(-1)
        res_np = np.nan_to_num(res.cpu().numpy().astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    model.train()
    return xi_param, pde_idx, x, t, res_np


def build_donis_importance_buffer_nd(
    model: VanillaBKE_PIDeepONetND,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 80,
    pts_per_param: int = 48,
    uniform_floor: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DONIS residual-proportional resampling for high-dimensional linear BKE."""
    xi_param, pde_idx, x, t, res_np = _eval_bke_abs_residuals_nd(
        model, domain, rng, device, n_cand_params, pts_per_param
    )
    probs = (1.0 - uniform_floor) * (res_np / np.sum(res_np + 1e-12)) + uniform_floor / len(res_np)
    probs /= np.sum(probs)
    n_keep = (n_cand_params * pts_per_param) // 2
    chosen = rng.choice(len(res_np), size=n_keep, replace=True, p=probs)
    idx_t = torch.from_numpy(chosen).to(device)
    return xi_param, pde_idx[idx_t], x[idx_t], t[idx_t]


def build_fipinns_importance_buffer_nd(
    model: VanillaBKE_PIDeepONetND,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 80,
    pts_per_param: int = 48,
    quantile_p: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FI-PINNs failure-informed Gaussian proposal projected in reduced (s/b_th, t) coordinates."""
    xi_param, pde_idx, x, t, res_np = _eval_bke_abs_residuals_nd(
        model, domain, rng, device, n_cand_params, pts_per_param
    )
    thr = np.quantile(res_np, 1.0 - quantile_p)
    fail_mask = res_np >= thr
    if np.sum(fail_mask) < 16:
        top_k = np.argsort(res_np)[-max(32, len(res_np) // 10) :]
        fail_mask = np.zeros_like(res_np, dtype=bool)
        fail_mask[top_k] = True

    inv_sqd = 1.0 / math.sqrt(domain.d)
    pidx_np = pde_idx.cpu().numpy()
    xi_np = xi_param.cpu().numpy()
    x_np = x.cpu().numpy()
    t_np = t.cpu().numpy()

    b_cand = xi_np[pidx_np, 3:4]
    s_norm = (np.sum(x_np[fail_mask], axis=1, keepdims=True) * inv_sqd) / b_cand[fail_mask]
    norm_pts = np.hstack([s_norm, t_np[fail_mask]])
    mu_g = np.mean(norm_pts, axis=0)
    cov_g = np.cov(norm_pts, rowvar=False) + 0.02 * np.eye(2)

    n_gen = (n_cand_params * pts_per_param) // 2
    gen_pidx = rng.integers(0, n_cand_params, size=n_gen, dtype=np.int64)
    draws = rng.multivariate_normal(mu_g, cov_g, size=n_gen * 2)
    valid = (np.abs(draws[:, 0]) < 0.99) & (draws[:, 1] >= domain.t_min) & (draws[:, 1] <= domain.t_max)
    valid_draws = draws[valid]
    if len(valid_draws) < n_gen:
        pad_n = n_gen - len(valid_draws)
        extra_x = norm_pts[rng.integers(0, len(norm_pts), size=pad_n)]
        valid_draws = np.vstack([valid_draws, extra_x]) if len(valid_draws) > 0 else extra_x
    valid_draws = valid_draws[:n_gen].astype(np.float32)

    b_gen = xi_np[gen_pidx, 3:4]
    s_out = valid_draws[:, 0:1] * b_gen
    t_out = np.clip(valid_draws[:, 1:2], domain.t_min, domain.t_max)
    b_scale = 0.22 * (1.0 if domain.d <= 10 else math.sqrt(10.0 / float(domain.d)))
    gp = rng.normal(0.0, b_scale, size=(n_gen, domain.d)).astype(np.float32)
    x_perp = gp - (np.sum(gp, axis=1, keepdims=True) * inv_sqd) * inv_sqd
    x_out = s_out * inv_sqd + x_perp

    return (
        xi_param,
        torch.from_numpy(gen_pidx).to(device),
        torch.from_numpy(x_out).to(device),
        torch.from_numpy(t_out).to(device),
    )


def sample_from_active_mixture_nd(
    buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_params: int,
    pts_per_param: int,
    active_fraction: float,
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    equilibrium_anchor: bool = False,
    trust_jitter: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix active tube/residual buffer points with fresh stratified slab samples."""
    xi_pool, buf_pidx, buf_x, buf_t = buffer
    n_total = batch_params * pts_per_param
    n_active = int(round(active_fraction * n_total))
    n_unif = n_total - n_active

    act_idx = torch.from_numpy(rng.integers(0, len(buf_x), size=n_active, dtype=np.int64)).to(device)
    act_pidx = buf_pidx[act_idx]
    act_xi = xi_pool[act_pidx]
    act_x = buf_x[act_idx]
    act_t = buf_t[act_idx]
    if trust_jitter and len(act_x) > 0:
        dt_tube = (domain.t_max - domain.t_min) / 60.0
        sig_nd = 0.12 * torch.sqrt(torch.clamp(act_xi[:, 2:3], min=1e-4) * dt_tube)
        sigma_mat = build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr, device=device, dtype=act_x.dtype)
        dx_jit = sig_nd * torch.matmul(torch.randn_like(act_x), sigma_mat.t())
        x_cand = act_x + dx_jit
        inv_sqd = 1.0 / math.sqrt(domain.d)
        abs_s = torch.abs(torch.sum(x_cand, dim=-1, keepdim=True) * inv_sqd)
        safe_b = torch.clamp(act_xi[:, 3:4] - 2e-3, min=1e-2)
        act_x = torch.where(abs_s < safe_b, x_cand, act_x)
        dt_jit = (torch.rand_like(act_t) - 0.5) * dt_tube
        act_t = torch.clamp(act_t + dt_jit, min=domain.t_min, max=domain.t_max)

    if n_unif <= 0:
        return act_xi, act_x, act_t, xi_pool, act_pidx

    xi_u, x_u, t_u, xi_u_param, u_pde_idx = sample_uniform_nd_stratified_indexed(
        batch_params, pts_per_param, domain, rng, device
    )
    if equilibrium_anchor:
        perm = torch.from_numpy(rng.permutation(len(x_u))[:n_unif]).to(device)
        x_anch = x_u[perm].clone()
        t_anch = t_u[perm].clone()
        n_eq = max(2, (2 * n_unif) // 3)
        n_eq_core = n_eq // 2
        dim_scale = 1.0 if domain.d <= 10 else math.sqrt(10.0 / float(domain.d))
        x_anch[:n_eq_core] = torch.from_numpy(
            rng.normal(0.0, 0.015 * dim_scale, size=(n_eq_core, domain.d)).astype(np.float32)
        ).to(device)
        x_anch[n_eq_core:n_eq] = torch.from_numpy(
            rng.normal(0.0, 0.07 * dim_scale, size=(n_eq - n_eq_core, domain.d)).astype(np.float32)
        ).to(device)
        t_late_unif = np.where(
            rng.random((n_eq, 1)) < 0.75,
            rng.uniform(0.45 * domain.t_max, domain.t_max, size=(n_eq, 1)),
            np.exp(rng.uniform(np.log(domain.t_min), np.log(domain.t_max), size=(n_eq, 1))),
        ).astype(np.float32)
        t_anch[:n_eq] = torch.from_numpy(t_late_unif).to(device)
        xi_sel = xi_u[perm]
        u_idx_sel = u_pde_idx[perm]
    else:
        xi_sel = xi_u[:n_unif]
        x_anch = x_u[:n_unif]
        t_anch = t_u[:n_unif]
        u_idx_sel = u_pde_idx[:n_unif]

    xi_comb = torch.cat([act_xi, xi_sel], dim=0)
    x_comb = torch.cat([act_x, x_anch], dim=0)
    t_comb = torch.cat([act_t, t_anch], dim=0)
    xi_param_comb = torch.cat([xi_pool, xi_u_param], dim=0)
    comb_idx = torch.cat([act_pidx, u_idx_sel + len(xi_pool)], dim=0)
    return xi_comb, x_comb, t_comb, xi_param_comb, comb_idx
