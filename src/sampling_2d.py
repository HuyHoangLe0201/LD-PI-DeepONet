"""2D Collocation samplers: stratified disk, FI-PINNs, DONIS residual IS, and Doob-Girsanov tube."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.models_2d import LDPI_DeepONet2D, VanillaBKE_PIDeepONet2D, normalize_params_2d
from src.physics_2d import (
    Duffing2DDomain,
    drift_2d_torch,
    kolmogorov_ic_2d_torch,
    sample_parameters_2d,
)
from src.utils import filter_action_corridor, sample_multi_horizon_np


def build_ic_pool_2d(
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_pool_params: int = 96,
    pts_per_param: int = 24,
) -> dict[str, torch.Tensor]:
    """Precompute Kolmogorov short-time IC pool on stratified disk states at t = domain.t_min."""
    xi_pool_np = sample_parameters_2d(n_pool_params, domain, rng)
    n_tot = n_pool_params * pts_per_param
    pidx_np = np.repeat(np.arange(n_pool_params, dtype=np.int64), pts_per_param)
    xi_rep_np = xi_pool_np[pidx_np]
    r_max = xi_rep_np[:, 3]

    # Emphasize outer ring r in [0.45 R, 0.995 R] where P_f(x, t0) varies most sharply
    n_bnd = n_tot // 2
    rad = np.empty(n_tot, dtype=np.float32)
    rad[:n_bnd] = r_max[:n_bnd] * (1.0 - 0.45 * rng.beta(0.6, 2.5, size=n_bnd).astype(np.float32))
    rad[n_bnd:] = r_max[n_bnd:] * np.sqrt(rng.uniform(0.0, 0.98, size=n_tot - n_bnd).astype(np.float32))
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_tot).astype(np.float32)
    x_np = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1).astype(np.float32)

    xi_pool = torch.from_numpy(xi_pool_np).to(device)
    ic_pidx = torch.from_numpy(pidx_np).to(device)
    xi_ic = torch.from_numpy(xi_rep_np).to(device)
    x_ic = torch.from_numpy(x_np).to(device)

    with torch.no_grad():
        pf_ic, v_ic = kolmogorov_ic_2d_torch(x_ic, domain.t_min, xi_ic, mu=domain.mu)

    return {
        "xi_pool": xi_pool,
        "pidx": ic_pidx,
        "xi": xi_ic,
        "x": x_ic,
        "pf": pf_ic,
        "v": v_ic,
    }


def sample_ic_batch_from_pool_2d(
    ic_pool: dict[str, torch.Tensor],
    n_ic: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a mini-batch of precomputed IC points alongside unique Branch tensor + indices."""
    idx = torch.from_numpy(rng.integers(0, len(ic_pool["x"]), size=n_ic, dtype=np.int64)).to(device)
    return (
        ic_pool["xi"][idx],
        ic_pool["x"][idx],
        ic_pool["pf"][idx],
        ic_pool["v"][idx],
        ic_pool["xi_pool"],
        ic_pool["pidx"][idx],
    )


def sample_uniform_disk_stratified_indexed(
    n_params: int,
    pts_per_param: int,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample stratified 2D disk collocation points + deduplicated parameter tensor."""
    xi_param = sample_parameters_2d(n_params, domain, rng)
    n_total = n_params * pts_per_param
    pde_idx_np = np.repeat(np.arange(n_params, dtype=np.int64), pts_per_param)
    xi_rep = xi_param[pde_idx_np]
    r_max = xi_rep[:, 3]

    # 35% boundary annulus, 35% inner attractor basin, 30% area-uniform disk
    n_bnd = int(round(0.35 * n_total))
    n_inner = int(round(0.35 * n_total))
    rad = np.empty(n_total, dtype=np.float32)
    rad[:n_bnd] = r_max[:n_bnd] * (1.0 - 0.5 * rng.beta(0.7, 2.5, size=n_bnd).astype(np.float32))
    rad[n_bnd : n_bnd + n_inner] = (
        0.60 * r_max[n_bnd : n_bnd + n_inner] * np.sqrt(rng.uniform(0.0, 1.0, size=n_inner).astype(np.float32))
    )
    rad[n_bnd + n_inner :] = (
        0.995 * r_max[n_bnd + n_inner :] * np.sqrt(rng.uniform(0.0, 1.0, size=n_total - n_bnd - n_inner).astype(np.float32))
    )
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_total).astype(np.float32)
    x = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1).astype(np.float32)

    n_logt = n_total // 4
    t = np.empty(n_total, dtype=np.float32)
    t[:n_logt] = np.exp(
        rng.uniform(np.log(domain.t_min), np.log(domain.t_max), size=n_logt)
    ).astype(np.float32)
    t[n_logt:] = rng.uniform(domain.t_min, domain.t_max, size=n_total - n_logt).astype(np.float32)

    perm = rng.permutation(n_total)
    return (
        torch.from_numpy(xi_rep[perm]).to(device),
        torch.from_numpy(x[perm]).to(device),
        torch.from_numpy(t[perm, None]).to(device),
        torch.from_numpy(xi_param).to(device),
        torch.from_numpy(pde_idx_np[perm]).to(device),
    )


def build_doob_girsanov_tube_buffer_2d(
    model: LDPI_DeepONet2D,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_params: int = 96,
    trajs_per_param: int = 16,
    n_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Phase-2 spiral rare-event tube collocation buffer via zero-autograd 2D rollouts."""
    model.eval()
    xi_pool_np = sample_parameters_2d(n_params, domain, rng)
    xi_pool = torch.from_numpy(xi_pool_np).to(device)
    n_traj = n_params * trajs_per_param
    traj_pidx = torch.arange(n_params, device=device).repeat_interleave(trajs_per_param)
    xi_traj = xi_pool[traj_pidx]

    r_traj = xi_traj[:, 3:4]
    eps = xi_traj[:, 2:3]
    dt = (domain.t_max - domain.t_min) / n_steps
    sqrt_eps_dt = torch.sqrt(eps * dt)

    # 50% near stable equilibrium (0, 0), 50% evaluation-relevant annulus [0.25R, 0.85R]
    n_orig = int(round(0.50 * n_traj))
    x_init = np.empty((n_traj, 2), dtype=np.float32)
    x_init[:n_orig] = np.clip(rng.normal(0.0, 0.14, size=(n_orig, 2)).astype(np.float32), -0.6, 0.6)
    r_np = xi_pool_np[traj_pidx.cpu().numpy(), 3]
    rad_r = r_np[n_orig:] * rng.uniform(0.25, 0.85, size=n_traj - n_orig).astype(np.float32)
    ang_r = rng.uniform(0.0, 2.0 * np.pi, size=n_traj - n_orig).astype(np.float32)
    x_init[n_orig:, 0] = rad_r * np.cos(ang_r)
    x_init[n_orig:, 1] = rad_r * np.sin(ang_r)

    x = torch.from_numpy(x_init).to(device)
    t_horiz_np = sample_multi_horizon_np(n_traj, domain.t_min, domain.t_max, rng)
    t_horiz = torch.from_numpy(t_horiz_np).to(device).unsqueeze(-1)
    alive = torch.ones(n_traj, dtype=torch.bool, device=device)

    buf_pidx: list[torch.Tensor] = []
    buf_x: list[torch.Tensor] = []
    buf_t: list[torch.Tensor] = []
    buf_ratio: list[torch.Tensor] = []

    with torch.no_grad():
        b_pool = model.branch(normalize_params_2d(xi_pool))
        for step in range(n_steps):
            if not torch.any(alive):
                break
            idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
            xa = x[idx]
            pidx_a = traj_pidx[idx]
            xi_a = xi_traj[idx]
            ta = torch.clamp(t_horiz[idx] - step * dt, min=domain.t_min)

            v_a, _, dv2, _, _ = model.forward_jet_with_branch(b_pool[pidx_a], xi_a, xa, ta)
            _, f2 = drift_2d_torch(xa, xi_a, mu=domain.mu)
            eps_a = torch.clamp(xi_a[:, 2:3], min=1e-4)
            dv_dx2 = torch.clamp(dv2, -15.0, 15.0)

            buf_pidx.append(pidx_a)
            buf_x.append(xa)
            buf_t.append(ta)
            buf_ratio.append((v_a / eps_a).squeeze(-1))

            noise = torch.randn((len(idx), 1), dtype=torch.float32, device=device)
            x2_next = xa[:, 1:2] + (f2 - dv_dx2) * dt + sqrt_eps_dt[idx] * noise
            x1_next = xa[:, 0:1] + 0.5 * (xa[:, 1:2] + x2_next) * dt
            x_next = torch.cat([x1_next, x2_next], dim=-1)

            x[idx] = x_next
            norm_sq = torch.sum(x_next * x_next, dim=-1)
            r_sq = (r_traj[idx, 0] * r_traj[idx, 0])
            hit = norm_sq >= r_sq
            expired = ((t_horiz[idx] - (step + 1) * dt) < domain.t_min).squeeze(-1)
            done_mask = hit | expired
            if torch.any(done_mask):
                alive[idx[done_mask]] = False

    model.train()
    if not buf_x:
        _, x_u, t_u, xi_p, p_idx = sample_uniform_disk_stratified_indexed(
            n_params, trajs_per_param, domain, rng, device
        )
        return xi_p, p_idx, x_u, t_u

    f_pidx, f_x, f_t = filter_action_corridor(
        buf_pidx, buf_x, buf_t, buf_ratio, rng=rng
    )
    return xi_pool, f_pidx, f_x, f_t


def _eval_bke_abs_residuals_2d(
    model: VanillaBKE_PIDeepONet2D,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int,
    pts_per_param: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    model.eval()
    xi, x, t, xi_param, pde_idx = sample_uniform_disk_stratified_indexed(
        n_cand_params, pts_per_param, domain, rng, device
    )
    with torch.no_grad():
        b_u = model.branch(normalize_params_2d(xi_param))
        _, pfx1, pfx2, pfx22, pft = model.forward_jet_with_branch(b_u[pde_idx], xi, x, t)
        f1, f2 = drift_2d_torch(x, xi, mu=domain.mu)
        res = torch.abs(-pft + f1 * pfx1 + f2 * pfx2 + 0.5 * xi[:, 2:3] * pfx22).squeeze(-1)
        res_np = np.nan_to_num(res.cpu().numpy().astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    model.train()
    return xi_param, pde_idx, x, t, res_np


def build_donis_importance_buffer_2d(
    model: VanillaBKE_PIDeepONet2D,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 96,
    pts_per_param: int = 64,
    uniform_floor: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DONIS-style residual-proportional dual importance sampling buffer for 2D BKE."""
    xi_param, pde_idx, x, t, res_np = _eval_bke_abs_residuals_2d(
        model, domain, rng, device, n_cand_params, pts_per_param
    )
    probs = (1.0 - uniform_floor) * (res_np / np.sum(res_np + 1e-12)) + uniform_floor / len(res_np)
    probs /= np.sum(probs)
    n_keep = (n_cand_params * pts_per_param) // 2
    chosen = rng.choice(len(res_np), size=n_keep, replace=True, p=probs)
    idx_t = torch.from_numpy(chosen).to(device)
    return xi_param, pde_idx[idx_t], x[idx_t], t[idx_t]


def build_fipinns_importance_buffer_2d(
    model: VanillaBKE_PIDeepONet2D,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 96,
    pts_per_param: int = 64,
    quantile_p: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FI-PINNs (arXiv:2210.00279 / 2302.01529) Failure-Informed Gaussian IS proposal.

    Identifies top-p network residual failure set Omega_F = {|R_BKE| > eps_r}, fits a truncated
    Gaussian proposal in normalized (x1/R, x2/R, t) space, and generates new samples inside D_R.
    """
    xi_param, pde_idx, x, t, res_np = _eval_bke_abs_residuals_2d(
        model, domain, rng, device, n_cand_params, pts_per_param
    )
    thr = np.quantile(res_np, 1.0 - quantile_p)
    fail_mask = res_np >= thr
    if np.sum(fail_mask) < 16:
        top_k = np.argsort(res_np)[-max(32, len(res_np) // 10) :]
        fail_mask = np.zeros_like(res_np, dtype=bool)
        fail_mask[top_k] = True

    pidx_np = pde_idx.cpu().numpy()
    xi_np = xi_param.cpu().numpy()
    x_np = x.cpu().numpy()
    t_np = t.cpu().numpy()

    r_cand = xi_np[pidx_np, 3:4]
    norm_pts = np.hstack([x_np[fail_mask] / r_cand[fail_mask], t_np[fail_mask]])
    mu_g = np.mean(norm_pts, axis=0)
    cov_g = np.cov(norm_pts, rowvar=False) + 0.02 * np.eye(3)

    n_gen = (n_cand_params * pts_per_param) // 2
    gen_pidx = rng.integers(0, n_cand_params, size=n_gen, dtype=np.int64)
    draws = rng.multivariate_normal(mu_g, cov_g, size=n_gen * 2)
    valid = (draws[:, 0] ** 2 + draws[:, 1] ** 2 < 0.99) & (draws[:, 2] >= domain.t_min) & (draws[:, 2] <= domain.t_max)
    valid_draws = draws[valid]

    if len(valid_draws) < n_gen:
        pad_n = n_gen - len(valid_draws)
        extra_x = norm_pts[rng.integers(0, len(norm_pts), size=pad_n)]
        valid_draws = np.vstack([valid_draws, extra_x]) if len(valid_draws) > 0 else extra_x
    valid_draws = valid_draws[:n_gen].astype(np.float32)

    r_gen = xi_np[gen_pidx, 3:4]
    x_out = valid_draws[:, :2] * r_gen
    t_out = np.clip(valid_draws[:, 2:3], domain.t_min, domain.t_max)

    return (
        xi_param,
        torch.from_numpy(gen_pidx).to(device),
        torch.from_numpy(x_out).to(device),
        torch.from_numpy(t_out).to(device),
    )


def sample_from_active_mixture_2d(
    buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_params: int,
    pts_per_param: int,
    active_fraction: float,
    domain: Duffing2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    equilibrium_anchor: bool = False,
    trust_jitter: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix active buffer points (default 70%) with fresh stratified uniform disk points (30%)."""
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
        dt_tube = (domain.t_max - domain.t_min) / 80.0
        sig_x = 0.10 * torch.sqrt(torch.clamp(act_xi[:, 2:3], min=1e-4) * dt_tube)
        x_cand = act_x + sig_x * torch.randn_like(act_x)
        r_max = torch.clamp(act_xi[:, 3:4] - 2e-3, min=1e-2)
        norms = torch.linalg.norm(x_cand, dim=-1, keepdim=True)
        act_x = x_cand * torch.minimum(torch.ones_like(norms), r_max / torch.clamp(norms, min=1e-6))

    xi_u, x_u, t_u, xi_u_param, u_pde_idx = sample_uniform_disk_stratified_indexed(
        batch_params, pts_per_param, domain, rng, device
    )
    x_unif = x_u[:n_unif]
    t_unif = t_u[:n_unif]
    if equilibrium_anchor and n_unif > 0:
        x_unif = x_unif.clone()
        t_unif = t_unif.clone()
        n_eq = max(1, n_unif // 3)
        r_eq = xi_u[:n_eq, 3:4].cpu().numpy() * 0.85
        x_eq = rng.normal(0.0, 0.08, size=(n_eq, 2)).astype(np.float32)
        norms = np.linalg.norm(x_eq, axis=1, keepdims=True)
        scale = np.minimum(1.0, r_eq / np.maximum(norms, 1e-6))
        x_unif[:n_eq] = torch.from_numpy((x_eq * scale).astype(np.float32)).to(device)
        t_eq = np.where(
            rng.random((n_eq, 1)) < 0.50,
            np.exp(rng.uniform(np.log(domain.t_min), np.log(domain.t_max), size=(n_eq, 1))),
            rng.uniform(domain.t_min, domain.t_max, size=(n_eq, 1)),
        ).astype(np.float32)
        t_unif[:n_eq] = torch.from_numpy(t_eq).to(device)

    offset = len(xi_pool)
    xi_unique = torch.cat([xi_pool, xi_u_param], dim=0)
    xi_mix = torch.cat([act_xi, xi_u[:n_unif]], dim=0)
    x_mix = torch.cat([act_x, x_unif], dim=0)
    t_mix = torch.cat([act_t, t_unif], dim=0)
    pde_idx = torch.cat([act_pidx, u_pde_idx[:n_unif] + offset], dim=0)

    return xi_mix, x_mix, t_mix, xi_unique, pde_idx
