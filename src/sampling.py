"""Collocation samplers: Phase-1 stratified, DONIS residual IS, and Doob-Girsanov tube sampling."""

from __future__ import annotations

import numpy as np
import torch

from src.models import LDPI_DeepONet, VanillaBKE_PIDeepONet, normalize_params
from src.physics import DoubleWellDomain, drift_torch, sample_parameters
from src.utils import filter_action_corridor, sample_multi_horizon_np


def sample_uniform_stratified_indexed(
    n_params: int,
    pts_per_param: int,
    domain: DoubleWellDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_ic: int | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Sample (xi, x, t, xi_ic, x_ic) plus unique parameter tensor and index maps."""
    xi_param = sample_parameters(n_params, domain, rng)
    n_total = n_params * pts_per_param
    if n_ic is None:
        n_ic = max(n_params, n_total // 2)

    pde_idx_np = np.repeat(np.arange(n_params, dtype=np.int64), pts_per_param)
    xi_rep = xi_param[pde_idx_np]
    xb = xi_rep[:, 3]

    # Spatial x: 30% near-boundary, 35% well-to-barrier corridor, 35% uniform
    n_bnd = int(round(0.30 * n_total))
    n_climb = int(round(0.35 * n_total))
    x = np.empty(n_total, dtype=np.float32)
    x[:n_bnd] = xb[:n_bnd] - rng.beta(0.6, 2.5, size=n_bnd).astype(np.float32) * (xb[:n_bnd] - domain.x_left)
    x[n_bnd : n_bnd + n_climb] = np.clip(
        rng.normal(-0.85, 0.35, size=n_climb).astype(np.float32),
        domain.x_left + 0.01,
        xb[n_bnd : n_bnd + n_climb] - 0.01,
    )
    x[n_bnd + n_climb :] = rng.uniform(domain.x_left, xb[n_bnd + n_climb :]).astype(np.float32)

    # Time t: 25% log-uniform [t_min, t_max] + 75% uniform [t_min, t_max] for strong Kramers coverage
    t_lo = domain.t_min
    n_logt = n_total // 4
    t = np.empty(n_total, dtype=np.float32)
    t[:n_logt] = np.exp(
        rng.uniform(np.log(t_lo), np.log(domain.t_max), size=n_logt)
    ).astype(np.float32)
    t[n_logt:] = rng.uniform(t_lo, domain.t_max, size=n_total - n_logt).astype(np.float32)

    # IC points at t = t_min reusing xi_param
    ic_idx_np = rng.integers(0, n_params, size=n_ic, dtype=np.int64)
    xi_ic = xi_param[ic_idx_np]
    xb_ic = xi_ic[:, 3]
    n_ic_half = n_ic // 2
    x_ic = np.empty(n_ic, dtype=np.float32)
    x_ic[:n_ic_half] = rng.uniform(domain.x_left, xb_ic[:n_ic_half]).astype(np.float32)
    x_ic[n_ic_half:] = xb_ic[n_ic_half:] - rng.beta(0.5, 3.0, size=n_ic - n_ic_half).astype(np.float32) * (
        xb_ic[n_ic_half:] - domain.x_left
    )

    perm = rng.permutation(n_total)
    return (
        torch.from_numpy(xi_rep[perm]).to(device),
        torch.from_numpy(x[perm, None]).to(device),
        torch.from_numpy(t[perm, None]).to(device),
        torch.from_numpy(xi_ic).to(device),
        torch.from_numpy(x_ic[:, None]).to(device),
        torch.from_numpy(xi_param).to(device),
        torch.from_numpy(pde_idx_np[perm]).to(device),
        torch.from_numpy(ic_idx_np).to(device),
    )


def sample_uniform_stratified(
    n_params: int,
    pts_per_param: int,
    domain: DoubleWellDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_ic: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience 5-tuple wrapper for uniform stratified sampling."""
    return sample_uniform_stratified_indexed(n_params, pts_per_param, domain, rng, device, n_ic=n_ic)[:5]


def build_doob_girsanov_tube_buffer(
    model: LDPI_DeepONet,
    domain: DoubleWellDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_params: int = 96,
    trajs_per_param: int = 16,
    n_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Phase-2 rare-event tube collocation buffer via zero-autograd jet rollouts.

    Returns (xi_pool, buf_param_idx, buf_x, buf_t, b_pool) for fast indexed lookup.
    """
    model.eval()
    xi_pool_np = sample_parameters(n_params, domain, rng)
    xi_pool = torch.from_numpy(xi_pool_np).to(device)
    n_traj = n_params * trajs_per_param
    traj_pidx = torch.arange(n_params, device=device).repeat_interleave(trajs_per_param)
    xi_traj = xi_pool[traj_pidx]

    xb = xi_traj[:, 3:4]
    eps = xi_traj[:, 2:3]
    dt = (domain.t_max - domain.t_min) / n_steps
    sqrt_eps_dt = torch.sqrt(eps * dt)

    half = n_traj // 2
    x_init = np.empty((n_traj, 1), dtype=np.float32)
    x_init[:half, 0] = np.clip(rng.normal(-1.0, 0.18, size=half), domain.x_left + 0.02, -0.15)
    x_init[half:, 0] = rng.uniform(domain.x_left, xb[half:, 0].cpu().numpy() - 0.01)
    x = torch.from_numpy(x_init).to(device)
    t_horiz_np = sample_multi_horizon_np(n_traj, domain.t_min, domain.t_max, rng)
    t_horiz = torch.from_numpy(t_horiz_np).to(device).unsqueeze(-1)
    alive = torch.ones(n_traj, dtype=torch.bool, device=device)

    buf_pidx: list[torch.Tensor] = []
    buf_x: list[torch.Tensor] = []
    buf_t: list[torch.Tensor] = []
    buf_ratio: list[torch.Tensor] = []
    buf_prio: list[torch.Tensor] = []

    with torch.no_grad():
        b_pool = model.branch(normalize_params(xi_pool))
        for step in range(n_steps):
            if not torch.any(alive):
                break
            idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
            x_a = x[idx]
            pidx_a = traj_pidx[idx]
            xi_a = xi_traj[idx]
            t_a = torch.clamp(t_horiz[idx] - step * dt, min=domain.t_min)

            v_a, dv_dx, d2v_dx2, dv_dt = model.forward_jet_with_branch(b_pool[pidx_a], xi_a, x_a, t_a)
            f_val = drift_torch(x_a, xi_a)
            eps_a = torch.clamp(xi_a[:, 2:3], min=1e-4)
            res_a = torch.abs(-dv_dt + f_val * dv_dx + 0.5 * eps_a * d2v_dx2 - 0.5 * (dv_dx * dv_dx))
            prio_a = (res_a / eps_a).squeeze(-1)
            dv_dx = torch.clamp(dv_dx, -15.0, 15.0)

            buf_pidx.append(pidx_a)
            buf_x.append(x_a)
            buf_t.append(t_a)
            buf_ratio.append((v_a / eps_a).squeeze(-1))
            buf_prio.append(prio_a)

            noise = torch.randn_like(x_a)
            x_next = x_a + (f_val - dv_dx) * dt + sqrt_eps_dt[idx] * noise
            ref = x_next < domain.x_left
            if torch.any(ref):
                x_next = torch.where(ref, domain.x_left + torch.abs(domain.x_left - x_next), x_next)

            x[idx] = x_next
            hit = (x_next >= xb[idx]).squeeze(-1)
            expired = ((t_horiz[idx] - (step + 1) * dt) < domain.t_min).squeeze(-1)
            done_mask = hit | expired
            if torch.any(done_mask):
                alive[idx[done_mask]] = False

    model.train()
    if not buf_x:
        xi_u, x_u, t_u, _, _, xi_p, p_idx, _ = sample_uniform_stratified_indexed(
            n_params, trajs_per_param, domain, rng, device
        )
        return xi_p, p_idx, x_u, t_u, xi_u

    f_pidx, f_x, f_t = filter_action_corridor(
        buf_pidx, buf_x, buf_t, buf_ratio, buf_priority=buf_prio, rng=rng
    )
    return xi_pool, f_pidx, f_x, f_t, xi_pool


def build_donis_importance_buffer(
    model: VanillaBKE_PIDeepONet,
    domain: DoubleWellDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 96,
    pts_per_param: int = 64,
    uniform_floor: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DONIS-style dual importance sampling buffer weighted by BKE PDE residual (zero autograd)."""
    model.eval()
    xi, x, t, _, _, xi_param, pde_idx, _ = sample_uniform_stratified_indexed(
        n_cand_params, pts_per_param, domain, rng, device
    )
    with torch.no_grad():
        b_u = model.branch(normalize_params(xi_param))
        _, dpf_dx, d2pf_dx2, dpf_dt = model.forward_jet_with_branch(
            b_u[pde_idx], xi[:, 2:3], xi[:, 3:4], x, t
        )
        eps = xi[:, 2:3]
        f_val = drift_torch(x, xi)
        res = torch.abs(-dpf_dt + f_val * dpf_dx + 0.5 * eps * d2pf_dx2).squeeze(-1)

        res_np = np.nan_to_num(res.cpu().numpy().astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
        probs = (1.0 - uniform_floor) * (res_np / np.sum(res_np + 1e-12)) + uniform_floor / len(res_np)
        probs /= np.sum(probs)

        n_keep = (n_cand_params * pts_per_param) // 2
        chosen = rng.choice(len(res_np), size=n_keep, replace=True, p=probs)
        idx_t = torch.from_numpy(chosen).to(device)

    model.train()
    return xi_param, pde_idx[idx_t], x[idx_t], t[idx_t], xi_param


def sample_from_active_mixture(
    buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_params: int,
    pts_per_param: int,
    active_fraction: float,
    domain: DoubleWellDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_ic: int | None = None,
    trust_jitter: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Mix 70% active buffer points with 30% fresh stratified uniform points + deduplicated Branch indices."""
    xi_pool, buf_pidx, buf_x, buf_t, _ = buffer
    n_total = batch_params * pts_per_param
    n_active = int(round(active_fraction * n_total))
    n_unif = n_total - n_active

    # Pick active samples and also sample fresh uniform batch
    act_idx = torch.from_numpy(rng.integers(0, len(buf_x), size=n_active)).to(device)
    act_pidx = buf_pidx[act_idx]
    act_xi = xi_pool[act_pidx]
    act_x = buf_x[act_idx]
    act_t = buf_t[act_idx]
    if trust_jitter and len(act_x) > 0:
        dt_tube = (domain.t_max - domain.t_min) / 80.0
        sig_x = 0.08 * torch.sqrt(torch.clamp(act_xi[:, 2:3], min=1e-4) * dt_tube)
        dx_jit = sig_x * torch.randn_like(act_x)
        act_x = torch.minimum(
            torch.clamp(act_x + dx_jit, min=domain.x_left + 1e-3),
            act_xi[:, 3:4] - 1e-3,
        )

    xi_u, x_u, t_u, xi_ic, x_ic, xi_u_param, u_pde_idx, u_ic_idx = sample_uniform_stratified_indexed(
        batch_params, pts_per_param, domain, rng, device, n_ic=n_ic
    )

    # Combine unique parameter pools: [xi_pool (<=96) ; xi_u_param (32)]
    offset = len(xi_pool)
    xi_unique = torch.cat([xi_pool, xi_u_param], dim=0)
    xi_mix = torch.cat([act_xi, xi_u[:n_unif]], dim=0)
    x_mix = torch.cat([act_x, x_u[:n_unif]], dim=0)
    t_mix = torch.cat([act_t, t_u[:n_unif]], dim=0)
    pde_idx = torch.cat([act_pidx, u_pde_idx[:n_unif] + offset], dim=0)
    ic_idx = u_ic_idx + offset
    return xi_mix, x_mix, t_mix, xi_ic, x_ic, xi_unique, pde_idx, ic_idx
