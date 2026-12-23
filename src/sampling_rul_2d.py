"""2D RUL Collocation samplers: stratified rectangle, FI-PINNs, DONIS, and 2-channel Doob-Girsanov tube."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.models_rul_2d import LDPI_DeepONetRUL2D, VanillaBKE_PIDeepONetRUL2D, normalize_params_rul_2d
from src.physics_rul_2d import (
    RUL2DDomain,
    drift_rul_2d_torch,
    rul_short_time_ic_2d_torch,
    sample_parameters_rul_2d,
)
from src.utils import filter_action_corridor, sample_multi_horizon_np


def build_ic_pool_rul_2d(
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_pool_params: int = 96,
    pts_per_param: int = 24,
) -> dict[str, torch.Tensor]:
    """Precompute RUL short-time Inverse-Gaussian IC pool at t = domain.t_min."""
    xi_pool_np = sample_parameters_rul_2d(n_pool_params, domain, rng)
    n_tot = n_pool_params * pts_per_param
    pidx_np = np.repeat(np.arange(n_pool_params, dtype=np.int64), pts_per_param)
    xi_rep_np = xi_pool_np[pidx_np]
    l_fail = xi_rep_np[:, 3]

    n_bnd = n_tot // 2
    x1_np = np.empty(n_tot, dtype=np.float32)
    x1_np[:n_bnd] = l_fail[:n_bnd] - rng.beta(0.6, 2.5, size=n_bnd).astype(np.float32) * (l_fail[:n_bnd] + 0.4)
    x1_np[n_bnd:] = rng.uniform(-0.4, l_fail[n_bnd:] - 0.01).astype(np.float32)
    x2_np = np.clip(rng.normal(0.0, 1.0, size=n_tot), -domain.s_max + 0.05, domain.s_max - 0.05).astype(np.float32)
    x_np = np.stack([x1_np, x2_np], axis=-1).astype(np.float32)

    xi_pool = torch.from_numpy(xi_pool_np).to(device)
    ic_pidx = torch.from_numpy(pidx_np).to(device)
    xi_ic = torch.from_numpy(xi_rep_np).to(device)
    x_ic = torch.from_numpy(x_np).to(device)

    with torch.no_grad():
        pf_ic, v_ic = rul_short_time_ic_2d_torch(x_ic, domain.t_min, xi_ic, domain=domain)

    return {
        "xi_pool": xi_pool,
        "pidx": ic_pidx,
        "xi": xi_ic,
        "x": x_ic,
        "pf": pf_ic,
        "v": v_ic,
    }


def sample_ic_batch_from_pool_rul_2d(
    ic_pool: dict[str, torch.Tensor],
    n_ic: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a mini-batch from precomputed RUL IC pool."""
    idx = torch.from_numpy(rng.integers(0, len(ic_pool["x"]), size=n_ic, dtype=np.int64)).to(device)
    return (
        ic_pool["xi"][idx],
        ic_pool["x"][idx],
        ic_pool["pf"][idx],
        ic_pool["v"][idx],
        ic_pool["xi_pool"],
        ic_pool["pidx"][idx],
    )


def sample_uniform_rul_stratified_indexed(
    n_params: int,
    pts_per_param: int,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample stratified 2D RUL collocation points across crack-growth & stress-load domain."""
    xi_param = sample_parameters_rul_2d(n_params, domain, rng)
    n_total = n_params * pts_per_param
    pde_idx_np = np.repeat(np.arange(n_params, dtype=np.int64), pts_per_param)
    xi_rep = xi_param[pde_idx_np]
    l_fail = xi_rep[:, 3]

    # 35% boundary-approach beta, 35% nominal crack-start zone [-0.35, L_fail], 30% wide [-0.8, L_fail]
    n_bnd = int(round(0.35 * n_total))
    n_nom = int(round(0.35 * n_total))
    x1 = np.empty(n_total, dtype=np.float32)
    x1[:n_bnd] = l_fail[:n_bnd] - rng.beta(0.65, 2.2, size=n_bnd).astype(np.float32) * (l_fail[:n_bnd] + 0.35)
    x1[n_bnd : n_bnd + n_nom] = rng.uniform(-0.35, l_fail[n_bnd : n_bnd + n_nom] - 0.01).astype(np.float32)
    x1[n_bnd + n_nom :] = rng.uniform(domain.x1_min * 0.8, l_fail[n_bnd + n_nom :] - 0.01).astype(np.float32)
    x2 = np.clip(rng.normal(0.0, 1.05, size=n_total), -domain.s_max + 0.05, domain.s_max - 0.05).astype(np.float32)
    x = np.stack([x1, x2], axis=-1).astype(np.float32)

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


def sample_true_uniform_rul_indexed(
    n_params: int,
    pts_per_param: int,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample genuinely uniform 2D RUL interior points over D x [t_min, t_max] for Phase-1 warm-up."""
    xi_param = sample_parameters_rul_2d(n_params, domain, rng)
    n_total = n_params * pts_per_param
    pde_idx_np = np.repeat(np.arange(n_params, dtype=np.int64), pts_per_param)
    xi_rep = xi_param[pde_idx_np]
    l_fail = xi_rep[:, 3]

    x1 = rng.uniform(domain.x1_min, l_fail - 0.01).astype(np.float32)
    x2 = rng.uniform(-domain.s_max + 0.05, domain.s_max - 0.05, size=n_total).astype(np.float32)
    x = np.stack([x1, x2], axis=-1).astype(np.float32)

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


def build_doob_girsanov_tube_buffer_rul_2d(
    model: LDPI_DeepONetRUL2D,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_params: int = 96,
    trajs_per_param: int = 16,
    n_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate Phase-2 two-channel RUL Doob-Girsanov rare-event tube collocation buffer."""
    model.eval()
    xi_pool_np = sample_parameters_rul_2d(n_params, domain, rng)
    xi_pool = torch.from_numpy(xi_pool_np).to(device)
    n_traj = n_params * trajs_per_param
    traj_pidx = torch.arange(n_params, device=device).repeat_interleave(trajs_per_param)
    xi_traj = xi_pool[traj_pidx]

    l_traj = xi_traj[:, 3:4]
    eps = xi_traj[:, 2:3]
    dt = (domain.t_max - domain.t_min) / n_steps
    sq1 = torch.sqrt(eps * dt) * domain.sig1
    sq2 = torch.sqrt(eps * dt) * domain.sig2
    s1_sq = domain.sig1 * domain.sig1
    s2_sq = domain.sig2 * domain.sig2

    n1 = int(round(0.35 * n_traj))
    n2 = int(round(0.35 * n_traj))
    n3 = n_traj - n1 - n2
    x_init = np.empty((n_traj, 2), dtype=np.float32)
    l_np = xi_pool_np[traj_pidx.cpu().numpy(), 3]
    x_init[:n1, 0] = np.clip(rng.normal(0.0, 0.16, size=n1), -0.45, 0.70 * l_np[:n1]).astype(np.float32)
    x_init[:n1, 1] = np.clip(rng.normal(0.0, 0.90, size=n1), -2.2, 2.2).astype(np.float32)
    x_init[n1 : n1 + n2, 0] = rng.uniform(0.15 * l_np[n1 : n1 + n2], 0.82 * l_np[n1 : n1 + n2]).astype(np.float32)
    x_init[n1 : n1 + n2, 1] = rng.uniform(-1.1, 1.1, size=n2).astype(np.float32)
    x_init[n1 + n2 :, 0] = rng.uniform(-0.20, 0.85 * l_np[n1 + n2 :]).astype(np.float32)
    x_init[n1 + n2 :, 1] = np.clip(rng.normal(0.0, 0.95, size=n3), -2.2, 2.2).astype(np.float32)

    t_horiz_np = sample_multi_horizon_np(n_traj, domain.t_min, domain.t_max, rng)
    t_horiz = torch.from_numpy(t_horiz_np).to(device).unsqueeze(-1)

    x = torch.from_numpy(x_init).to(device)
    alive = torch.ones(n_traj, dtype=torch.bool, device=device)

    buf_pidx: list[torch.Tensor] = []
    buf_x: list[torch.Tensor] = []
    buf_t: list[torch.Tensor] = []
    buf_ratio: list[torch.Tensor] = []
    buf_prio: list[torch.Tensor] = []

    with torch.no_grad():
        b_pool = model.branch(normalize_params_rul_2d(xi_pool))
        for step in range(n_steps):
            if not torch.any(alive):
                break
            idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
            xa = x[idx]
            pidx_a = traj_pidx[idx]
            xi_a = xi_traj[idx]
            ta = torch.clamp(t_horiz[idx] - step * dt, min=domain.t_min)

            v_a, dv1, d2v1, dv2, d2v2, dv_dt = model.forward_jet_with_branch(b_pool[pidx_a], xi_a, xa, ta)
            f1, f2 = drift_rul_2d_torch(xa, xi_a, domain=domain)
            eps_a = torch.clamp(xi_a[:, 2:3], min=1e-4)
            res_a = torch.abs(
                -dv_dt
                + f1 * dv1
                + f2 * dv2
                + 0.5 * eps_a * (s1_sq * d2v1 + s2_sq * d2v2)
                - 0.5 * (s1_sq * dv1 * dv1 + s2_sq * dv2 * dv2)
            )
            prio_a = (res_a / ((1.0 + 0.30 * v_a + 0.12 * ta * torch.abs(dv_dt)) * torch.sqrt(eps_a))).squeeze(-1)
            dv1 = torch.clamp(dv1, -15.0, 15.0)
            dv2 = torch.clamp(dv2, -15.0, 15.0)

            buf_pidx.append(pidx_a)
            buf_x.append(xa)
            buf_t.append(ta)
            buf_ratio.append((v_a / eps_a).squeeze(-1))
            buf_prio.append(prio_a)

            n1_eps = torch.randn((len(idx), 1), dtype=torch.float32, device=device)
            n2_eps = torch.randn((len(idx), 1), dtype=torch.float32, device=device)
            x1_next = xa[:, 0:1] + (f1 - s1_sq * dv1) * dt + sq1[idx] * n1_eps
            x2_next = xa[:, 1:2] + (f2 - s2_sq * dv2) * dt + sq2[idx] * n2_eps

            x1_next = torch.where(x1_next < domain.x1_min, 2.0 * domain.x1_min - x1_next, x1_next)
            x2_next = torch.where(
                x2_next < -domain.s_max,
                -2.0 * domain.s_max - x2_next,
                torch.where(x2_next > domain.s_max, 2.0 * domain.s_max - x2_next, x2_next),
            )
            x[idx] = torch.cat([x1_next, x2_next], dim=-1)
            hit = (x1_next >= l_traj[idx]).squeeze(-1)
            expired = ((t_horiz[idx] - (step + 1) * dt) < domain.t_min).squeeze(-1)
            done_mask = hit | expired
            if torch.any(done_mask):
                alive[idx[done_mask]] = False

    model.train()
    if not buf_x:
        _, x_u, t_u, xi_p, p_idx = sample_uniform_rul_stratified_indexed(
            n_params, trajs_per_param, domain, rng, device
        )
        return xi_p, p_idx, x_u, t_u

    f_pidx, f_x, f_t = filter_action_corridor(
        buf_pidx, buf_x, buf_t, buf_ratio, buf_priority=buf_prio, rng=rng
    )
    return xi_pool, f_pidx, f_x, f_t


def _eval_bke_abs_residuals_rul_2d(
    model: VanillaBKE_PIDeepONetRUL2D,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int,
    pts_per_param: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    model.eval()
    xi, x, t, xi_param, pde_idx = sample_uniform_rul_stratified_indexed(
        n_cand_params, pts_per_param, domain, rng, device
    )
    with torch.no_grad():
        b_u = model.branch(normalize_params_rul_2d(xi_param))
        _, pfx1, pfx11, pfx2, pfx22, pft = model.forward_jet_with_branch(b_u[pde_idx], xi, x, t)
        f1, f2 = drift_rul_2d_torch(x, xi, domain=domain)
        s1_sq = domain.sig1 * domain.sig1
        s2_sq = domain.sig2 * domain.sig2
        res = torch.abs(-pft + f1 * pfx1 + f2 * pfx2 + 0.5 * xi[:, 2:3] * (s1_sq * pfx11 + s2_sq * pfx22)).squeeze(-1)
        res_np = np.nan_to_num(res.cpu().numpy().astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    model.train()
    return xi_param, pde_idx, x, t, res_np


def build_donis_importance_buffer_rul_2d(
    model: VanillaBKE_PIDeepONetRUL2D,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 96,
    pts_per_param: int = 64,
    uniform_floor: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DONIS residual-proportional importance resampling for 2D RUL BKE."""
    xi_param, pde_idx, x, t, res_np = _eval_bke_abs_residuals_rul_2d(
        model, domain, rng, device, n_cand_params, pts_per_param
    )
    probs = (1.0 - uniform_floor) * (res_np / np.sum(res_np + 1e-12)) + uniform_floor / len(res_np)
    probs /= np.sum(probs)
    n_keep = (n_cand_params * pts_per_param) // 2
    chosen = rng.choice(len(res_np), size=n_keep, replace=True, p=probs)
    idx_t = torch.from_numpy(chosen).to(device)
    return xi_param, pde_idx[idx_t], x[idx_t], t[idx_t]


def build_fipinns_importance_buffer_rul_2d(
    model: VanillaBKE_PIDeepONetRUL2D,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_cand_params: int = 96,
    pts_per_param: int = 64,
    quantile_p: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FI-PINNs Failure-Informed adaptive Gaussian proposal for 2D RUL BKE."""
    xi_param, pde_idx, x, t, res_np = _eval_bke_abs_residuals_rul_2d(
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

    l_cand = xi_np[pidx_np, 3:4]
    u_x1 = (l_cand[fail_mask] - x_np[fail_mask, 0:1]) / (l_cand[fail_mask] - domain.x1_min)
    norm_pts = np.hstack([u_x1, x_np[fail_mask, 1:2], t_np[fail_mask]])
    mu_g = np.mean(norm_pts, axis=0)
    cov_g = np.cov(norm_pts, rowvar=False) + 0.02 * np.eye(3)

    n_gen = (n_cand_params * pts_per_param) // 2
    gen_pidx = rng.integers(0, n_cand_params, size=n_gen, dtype=np.int64)
    draws = rng.multivariate_normal(mu_g, cov_g, size=n_gen * 2)
    valid = (
        (draws[:, 0] > 0.005)
        & (draws[:, 0] < 0.995)
        & (np.abs(draws[:, 1]) < domain.s_max)
        & (draws[:, 2] >= domain.t_min)
        & (draws[:, 2] <= domain.t_max)
    )
    valid_draws = draws[valid]
    if len(valid_draws) < n_gen:
        pad_n = n_gen - len(valid_draws)
        extra_x = norm_pts[rng.integers(0, len(norm_pts), size=pad_n)]
        valid_draws = np.vstack([valid_draws, extra_x]) if len(valid_draws) > 0 else extra_x
    valid_draws = valid_draws[:n_gen].astype(np.float32)

    l_gen = xi_np[gen_pidx, 3:4]
    x1_out = l_gen - valid_draws[:, 0:1] * (l_gen - domain.x1_min)
    x2_out = np.clip(valid_draws[:, 1:2], -domain.s_max + 0.02, domain.s_max - 0.02)
    t_out = np.clip(valid_draws[:, 2:3], domain.t_min, domain.t_max)

    return (
        xi_param,
        torch.from_numpy(gen_pidx).to(device),
        torch.from_numpy(np.hstack([x1_out, x2_out])).to(device),
        torch.from_numpy(t_out).to(device),
    )


def sample_from_active_mixture_rul_2d(
    buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_params: int,
    pts_per_param: int,
    active_fraction: float,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    device: torch.device,
    trust_jitter: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix 70% active buffer points with 30% fresh stratified RUL domain points."""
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
        sq_ed = torch.sqrt(torch.clamp(act_xi[:, 2:3], min=1e-4) * dt_tube)
        dx1 = 0.15 * domain.sig1 * sq_ed * torch.randn((len(act_x), 1), dtype=act_x.dtype, device=device)
        dx2 = 0.15 * domain.sig2 * sq_ed * torch.randn((len(act_x), 1), dtype=act_x.dtype, device=device)
        x1_c = torch.minimum(
            torch.clamp(act_x[:, 0:1] + dx1, min=domain.x1_min + 1e-3),
            act_xi[:, 3:4] - 1e-3,
        )
        x2_c = torch.clamp(act_x[:, 1:2] + dx2, min=-domain.s_max + 1e-3, max=domain.s_max - 1e-3)
        act_x = torch.cat([x1_c, x2_c], dim=-1)
        dt_jit = (torch.rand_like(act_t) - 0.5) * dt_tube
        act_t = torch.clamp(act_t + dt_jit, min=domain.t_min, max=domain.t_max)

    xi_u, x_u, t_u, xi_u_param, u_pde_idx = sample_uniform_rul_stratified_indexed(
        batch_params, pts_per_param, domain, rng, device
    )

    offset = len(xi_pool)
    xi_unique = torch.cat([xi_pool, xi_u_param], dim=0)
    xi_mix = torch.cat([act_xi, xi_u[:n_unif]], dim=0)
    x_mix = torch.cat([act_x, x_u[:n_unif]], dim=0)
    t_mix = torch.cat([act_t, t_u[:n_unif]], dim=0)
    pde_idx = torch.cat([act_pidx, u_pde_idx[:n_unif] + offset], dim=0)

    return xi_mix, x_mix, t_mix, xi_unique, pde_idx
