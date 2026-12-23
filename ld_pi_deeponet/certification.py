"""Mode B unbiased Doob--Girsanov importance sampling with optional Gobet--Menozzi shift."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ld_pi_deeponet.operator import LDPIDeepONet
from ld_pi_deeponet.problem import FirstPassageProblem

_GOBET_BETA_HALF = 0.5825971579390107  # -zeta(1/2) / sqrt(2*pi)


@dataclass
class ISResult:
    """Unbiased Mode B importance sampling certification result."""

    pf_est: float
    se: float
    ci95: tuple[float, float]
    ess: float
    ess_pct: float
    vrf_vs_cmc: float
    hit_rate: float
    n_paths: int
    payoffs: np.ndarray


def certify_importance_sampling(
    model: LDPIDeepONet,
    problem: FirstPassageProblem,
    xi: torch.Tensor | np.ndarray,
    x0: torch.Tensor | np.ndarray,
    t_horizon: float | None = None,
    n_paths: int = 500,
    dt: float = 0.005,
    control_clip: float = 12.0,
    gobet_shift: bool = True,
    seed: int = 42,
) -> ISResult:
    """Estimate rare exit probability P_f(x0, T; xi) via unbiased Girsanov IS (Theorem 1).

    Uses exact stopped Radon--Nikodym log-weights:
        log(dP / dP_tilde) = -int_0^{tau_D} u_s^T dW_tilde_s - 0.5 * int_0^{tau_D} ||u_s||^2 ds,
    where adapted control clipping keeps the estimator strictly unbiased. Setting
    gobet_shift=True applies the Gobet--Menozzi boundary shift
    d_eff = 0.5826 * sigma_n * sqrt(eps * dt) on planar and slab absorbing walls.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    xi_1 = torch.as_tensor(xi, device=device, dtype=dtype).reshape(1, -1)
    x0_1 = torch.as_tensor(x0, device=device, dtype=dtype).reshape(1, -1)
    t_end = float(problem.t_max if t_horizon is None else t_horizon)
    dt_val = float(dt)
    n_steps = max(1, int(math.ceil(t_end / dt_val)))
    dt_actual = t_end / float(n_steps)
    sqrt_dt = math.sqrt(dt_actual)

    rng = np.random.default_rng(seed)
    q = problem.effective_noise_dim

    x = x0_1.expand(n_paths, -1).clone()
    xi_rep = xi_1.expand(n_paths, -1).contiguous()
    eps = problem.extract_eps(xi_rep)
    sqrt_eps = torch.sqrt(eps)

    log_rn = torch.zeros(n_paths, device=device, dtype=dtype)
    alive = torch.ones(n_paths, dtype=torch.bool, device=device)
    hit_flag = torch.zeros(n_paths, dtype=torch.bool, device=device)

    model.eval()
    for step in range(n_steps):
        if not bool(torch.any(alive).item()):
            break
        idx_a = torch.nonzero(alive, as_tuple=False).squeeze(-1)
        x_a = x[idx_a]
        xi_a = xi_rep[idx_a]
        t_rem = torch.full(
            (len(idx_a), 1),
            max(t_end - step * dt_actual, problem.t_min),
            device=device,
            dtype=dtype,
        )

        u_a, f_tilde_a = model.doob_control(xi_a, x_a, t_rem, clip=control_clip)
        with torch.no_grad():
            sigma_a = problem.volatility(x_a, xi_a)
            z_np = rng.standard_normal((len(idx_a), q)).astype(np.float32)
            z_a = torch.from_numpy(z_np).to(device=device, dtype=dtype)
            d_log = -(u_a * z_a).sum(dim=-1) * sqrt_dt - 0.5 * (u_a * u_a).sum(dim=-1) * dt_actual
            log_rn[idx_a] = log_rn[idx_a] + d_log

            diff_a = sqrt_eps[idx_a] * torch.einsum("ndq,nq->nd", sigma_a, z_a) * sqrt_dt
            x_next = x_a + f_tilde_a * dt_actual + diff_a
            if problem.reflect_step is not None:
                x_next = problem.reflect_step(x_next, xi_a)
            x[idx_a] = x_next

            if gobet_shift:
                psi_next = problem.boundary_factor(x_next, xi_a).squeeze(-1)
                sig_n = problem.get_normal_volatility(x_next, xi_a).squeeze(-1)
                d_eff = _GOBET_BETA_HALF * sig_n * sqrt_eps[idx_a].squeeze(-1) * sqrt_dt
                is_hit = (psi_next <= d_eff) | problem.check_absorbed(x_next, xi_a)
            else:
                is_hit = problem.check_absorbed(x_next, xi_a)

            if bool(torch.any(is_hit).item()):
                hit_idx = idx_a[is_hit]
                hit_flag[hit_idx] = True
                alive[hit_idx] = False

    payoffs_t = torch.where(
        hit_flag,
        torch.exp(torch.clamp(log_rn, max=80.0)),
        torch.zeros_like(log_rn),
    )
    payoffs = payoffs_t.detach().cpu().numpy().astype(np.float64)
    n = len(payoffs)
    pf_est = float(np.mean(payoffs))
    var_y = float(np.var(payoffs, ddof=1)) if n > 1 else 0.0
    se = math.sqrt(var_y / max(n, 1))
    ci95 = (max(0.0, pf_est - 1.96 * se), pf_est + 1.96 * se)

    s1 = float(np.sum(payoffs))
    s2 = float(np.sum(payoffs * payoffs))
    ess = (s1 * s1) / s2 if s2 > 0.0 else 0.0
    ess_pct = 100.0 * ess / max(n, 1)
    vrf_vs_cmc = (pf_est * (1.0 - pf_est)) / (n * se * se) if se > 0.0 and 0.0 < pf_est < 1.0 else float("inf")
    hit_rate = float(np.mean(hit_flag.detach().cpu().numpy()))

    return ISResult(
        pf_est=pf_est,
        se=se,
        ci95=ci95,
        ess=ess,
        ess_pct=ess_pct,
        vrf_vs_cmc=vrf_vs_cmc,
        hit_rate=hit_rate,
        n_paths=n,
        payoffs=payoffs,
    )
