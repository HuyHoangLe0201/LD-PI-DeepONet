"""Problem specification and built-in benchmark presets for LD-PI-DeepONet."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from src.physics import (
    DoubleWellDomain,
    _log_ndtr_torch,
    drift_torch,
    exact_ig_ic_1d_torch,
    sample_parameters,
)
from src.physics_2d import (
    Duffing2DDomain,
    drift_2d_torch,
    kolmogorov_ic_2d_torch,
    sample_parameters_2d,
)
from src.physics_nd import (
    CoupledChainDomain,
    build_sigma_nd_torch,
    chain_short_time_ic_nd_torch,
    drift_nd_torch,
    sample_parameters_nd,
)
from src.physics_b5_multichannel import (
    B5MultiChannelDomain,
    b5_channel_short_time_ic_torch,
    b5_drift_torch,
    b5_sigma_np,
    normalize_params_b5,
    sample_parameters_b5,
)
from src.physics_rul_2d import (
    RUL2DDomain,
    drift_rul_2d_torch,
    rul_short_time_ic_2d_torch,
    sample_parameters_rul_2d,
)

DriftFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
VolatilityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
BoundaryFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
SampleParamsFn = Callable[[int, np.random.Generator], np.ndarray]
SampleInteriorFn = Callable[[int, torch.Tensor, np.random.Generator], torch.Tensor]
ShortTimeICFn = Callable[[torch.Tensor, torch.Tensor, float], tuple[torch.Tensor, torch.Tensor]]
SlopeOffsetFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
ParamNormFn = Callable[[torch.Tensor], torch.Tensor]
AbsorbedFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
ReflectFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
NormalVolFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def inverse_gaussian_ic(
    d_n: torch.Tensor,
    v_n: torch.Tensor,
    t0: float,
    eps: torch.Tensor,
    sigma_n: torch.Tensor | float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute log-stable exact Inverse-Gaussian short-time exit probability and potential.

    Implements Eq. (7) of the manuscript:
        P_IG(d_n, v_n, t_0; sigma_n)
            = Phi((-d_n + v_n t_0) / (sigma_n sqrt(eps t_0)))
              + exp(2 d_n v_n / (sigma_n^2 eps)) * Phi((-d_n - v_n t_0) / (sigma_n sqrt(eps t_0)))
        V_IG = -eps * log(P_IG).

    Args:
        d_n: Nonnegative inward normal distance to the absorbing boundary, shape (N, 1).
        v_n: Outward normal drift velocity toward the absorbing boundary, shape (N, 1).
        t0: Regularization cutoff horizon t_min > 0.
        eps: Scalar noise intensity epsilon > 0, shape (N, 1).
        sigma_n: Boundary-normal volatility (scalar or shape (N, 1)).

    Returns:
        Tuple (pf_ig, v_ig) with shapes (N, 1), satisfying 0 <= pf_ig <= 1 and v_ig >= 0.
    """
    t_val = float(t0)
    if t_val <= 0.0:
        raise ValueError(f"Short-time horizon t0 must be positive, got {t0}.")

    eps_safe = torch.clamp(eps, min=1e-6)
    d_safe = torch.clamp(d_n, min=1e-7)
    if isinstance(sigma_n, (int, float)):
        sig_n = torch.full_like(eps_safe, float(sigma_n))
    else:
        sig_n = sigma_n.to(device=eps_safe.device, dtype=eps_safe.dtype)
    sig_safe = torch.clamp(sig_n, min=1e-6)

    denom = sig_safe * torch.sqrt(eps_safe * t_val)
    z1 = (-d_safe + v_n * t_val) / denom
    z2 = (-d_safe - v_n * t_val) / denom
    log_p1 = _log_ndtr_torch(z1)
    log_p2 = (2.0 * d_safe * v_n) / (sig_safe * sig_safe * eps_safe) + _log_ndtr_torch(z2)
    log_pf = torch.clamp(torch.logaddexp(log_p1, log_p2), max=0.0)
    v_ig = torch.clamp(-eps_safe * log_pf, min=0.0)
    pf_ig = torch.exp(log_pf)
    return pf_ig, v_ig


@dataclass
class FirstPassageProblem:
    """Specification of a parametric d-dimensional absorbing SDE first-passage problem.

    The state process evolves inside the open safe domain D according to:
        dX_s = f(X_s; xi) ds + sqrt(eps) * Sigma(X_s; xi) dW_s,
    where f maps (N, d), (N, p) -> (N, d) and Sigma maps (N, d), (N, p) -> (N, d, q).
    The smooth distance factor boundary_factor(x, xi) returns (N, 1) strictly positive on D
    and vanishing identically on the absorbing exit face.
    """

    state_dim: int
    param_dim: int
    eps_index: int
    t_min: float
    t_max: float
    drift: DriftFn
    volatility: VolatilityFn
    boundary_factor: BoundaryFn
    sample_params: SampleParamsFn
    sample_interior: SampleInteriorFn
    noise_dim: int | None = None
    short_time_ic: ShortTimeICFn | None = None
    slope_offset: SlopeOffsetFn | None = None
    param_normalizer: ParamNormFn | None = None
    is_absorbed: AbsorbedFn | None = None
    reflect_step: ReflectFn | None = None
    normal_volatility: NormalVolFn | None = None
    name: str = "custom_sde"

    @property
    def effective_noise_dim(self) -> int:
        """Dimension q of the driving Brownian motion W_s."""
        return self.state_dim if self.noise_dim is None else int(self.noise_dim)

    def extract_eps(self, xi: torch.Tensor) -> torch.Tensor:
        """Return noise intensity epsilon clamped strictly positive, shape (N, 1)."""
        return torch.clamp(xi[:, self.eps_index : self.eps_index + 1], min=1e-4)

    def normalize_params(self, xi: torch.Tensor) -> torch.Tensor:
        """Apply optional parameter normalization prior to the branch network."""
        if self.param_normalizer is not None:
            return self.param_normalizer(xi)
        return xi

    def check_absorbed(self, x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """Return boolean mask (N,) indicating states that have hit or exited the absorbing face."""
        if self.is_absorbed is not None:
            return self.is_absorbed(x, xi)
        return (self.boundary_factor(x, xi).squeeze(-1) <= 0.0)

    def get_normal_volatility(self, x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """Return boundary-normal volatility sigma_n(x; xi), shape (N, 1)."""
        if self.normal_volatility is not None:
            return self.normal_volatility(x, xi)
        sig = self.volatility(x, xi)
        if self.state_dim == 1:
            return torch.sqrt(torch.clamp((sig * sig).sum(dim=(-1, -2)), min=1e-8)).unsqueeze(-1)
        x_req = x.detach().requires_grad_(True)
        psi = self.boundary_factor(x_req, xi)
        grad_psi = torch.autograd.grad(psi.sum(), x_req, create_graph=False, allow_unused=True)[0]
        if grad_psi is None:
            return torch.ones((len(x), 1), device=x.device, dtype=x.dtype)
        n_norm = torch.clamp(torch.linalg.norm(grad_psi, dim=-1, keepdim=True), min=1e-6)
        n_in = grad_psi / n_norm
        sig_n = torch.einsum("nd,ndq->nq", n_in, sig.detach())
        return torch.sqrt(torch.clamp((sig_n * sig_n).sum(dim=-1, keepdim=True), min=1e-8))

    def default_short_time_ic(
        self,
        x: torch.Tensor,
        xi: torch.Tensor,
        t0: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate problem-specific short-time IC, or fall back to tangent-plane Inverse-Gaussian."""
        t_val = self.t_min if t0 is None else float(t0)
        if self.short_time_ic is not None:
            return self.short_time_ic(x, xi, t_val)

        x_req = x.detach().requires_grad_(True)
        psi = self.boundary_factor(x_req, xi)
        grad_psi = torch.autograd.grad(psi.sum(), x_req, create_graph=False, allow_unused=True)[0]
        d_n = psi.detach().clamp_min(1e-6)
        f_val = self.drift(x.detach(), xi).detach()
        sig = self.volatility(x.detach(), xi).detach()
        if grad_psi is not None:
            g_norm = torch.clamp(torch.linalg.norm(grad_psi, dim=-1, keepdim=True), min=1e-6)
            n_in = grad_psi.detach() / g_norm
            v_n = -(f_val * n_in).sum(dim=-1, keepdim=True)
            sig_proj = torch.einsum("nd,ndq->nq", n_in, sig)
            sig_n = torch.sqrt(torch.clamp((sig_proj * sig_proj).sum(dim=-1, keepdim=True), min=1e-8))
        else:
            v_n = torch.zeros_like(d_n)
            sig_n = torch.ones_like(d_n)
        eps = self.extract_eps(xi)
        return inverse_gaussian_ic(d_n, v_n, t_val, eps, sigma_n=sig_n)


def make_double_well_problem(
    domain: DoubleWellDomain = DoubleWellDomain(),
) -> FirstPassageProblem:
    """Construct Benchmark B1: 1D parametric double-well Kramers escape problem."""

    def _norm(xi: torch.Tensor) -> torch.Tensor:
        alpha = (xi[:, 0:1] - 1.15) / 0.35
        gamma = xi[:, 1:2] / 0.06
        log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-2.70)) / 0.80
        xb = (xi[:, 3:4] + 0.04) / 0.04
        return torch.cat([alpha, gamma, log_eps, xb], dim=-1)

    def _vol(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.ones((len(x), 1, 1), device=x.device, dtype=x.dtype)

    def _psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.clamp(xi[:, 3:4] - x, min=0.0)

    def _sample_x(n: int, xi: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        xb = xi[:, 3:4].detach().cpu().numpy()
        u = rng.random((n, 1), dtype=np.float32)
        x_np = domain.x_left + u * np.maximum(xb - domain.x_left - 1e-3, 1e-3)
        return torch.from_numpy(x_np.astype(np.float32)).to(device=xi.device, dtype=xi.dtype)

    def _ic(x: torch.Tensor, xi: torch.Tensor, t0: float) -> tuple[torch.Tensor, torch.Tensor]:
        return exact_ig_ic_1d_torch(x, t0, xi)

    def _slope(x: torch.Tensor, t: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        d = torch.clamp(xi[:, 3:4] - x, min=0.0)
        return d / (2.0 * torch.clamp(t, min=1e-4))

    def _absorbed(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return (x[:, 0] >= xi[:, 3])

    def _reflect(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        x_out = x.clone()
        left_mask = x_out[:, 0] < domain.x_left
        if torch.any(left_mask):
            x_out[left_mask, 0] = 2.0 * domain.x_left - x_out[left_mask, 0]
            x_out[left_mask, 0] = torch.clamp(x_out[left_mask, 0], min=domain.x_left)
        return x_out

    return FirstPassageProblem(
        state_dim=1,
        noise_dim=1,
        param_dim=4,
        eps_index=2,
        t_min=domain.t_min,
        t_max=domain.t_max,
        drift=drift_torch,
        volatility=_vol,
        boundary_factor=_psi,
        sample_params=lambda n, rng: sample_parameters(n, domain, rng),
        sample_interior=_sample_x,
        short_time_ic=_ic,
        slope_offset=_slope,
        param_normalizer=_norm,
        is_absorbed=_absorbed,
        reflect_step=_reflect,
        normal_volatility=lambda x, xi: torch.ones((len(x), 1), device=x.device, dtype=x.dtype),
        name="double_well_1d",
    )


def make_duffing_2d_problem(
    domain: Duffing2DDomain = Duffing2DDomain(),
) -> FirstPassageProblem:
    """Construct Benchmark B2: 2D hypoelliptic Duffing--Van der Pol oscillator."""

    def _norm(xi: torch.Tensor) -> torch.Tensor:
        zeta = (xi[:, 0:1] - 0.265) / 0.085
        beta = (xi[:, 1:2] - 0.275) / 0.175
        log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-2.74)) / 0.62
        r_max = (xi[:, 3:4] - 1.175) / 0.125
        return torch.cat([zeta, beta, log_eps, r_max], dim=-1)

    def _drift(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        f1, f2 = drift_2d_torch(x, xi, mu=domain.mu)
        return torch.cat([f1, f2], dim=-1)

    def _vol(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        sig = torch.zeros((len(x), 2, 1), device=x.device, dtype=x.dtype)
        sig[:, 1, 0] = 1.0
        return sig

    def _psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        r_max = torch.clamp(xi[:, 3:4], min=1e-2)
        r2 = (x * x).sum(dim=-1, keepdim=True)
        return torch.clamp((r_max * r_max - r2) / (2.0 * r_max), min=0.0)

    def _sample_x(n: int, xi: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        r_max = xi[:, 3:4].detach().cpu().numpy()
        rad = np.sqrt(rng.random((n, 1), dtype=np.float32)) * (r_max * 0.995)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=(n, 1)).astype(np.float32)
        x_np = np.concatenate([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
        return torch.from_numpy(x_np).to(device=xi.device, dtype=xi.dtype)

    def _ic(x: torch.Tensor, xi: torch.Tensor, t0: float) -> tuple[torch.Tensor, torch.Tensor]:
        return kolmogorov_ic_2d_torch(x, t0, xi, mu=domain.mu)

    def _slope(x: torch.Tensor, t: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        zeta = xi[:, 0:1]
        r_max = xi[:, 3:4]
        t_s = torch.clamp(t, min=1e-4)
        denom = torch.clamp(-torch.expm1(-2.0 * zeta * t_s), min=1e-4)
        return (2.0 * zeta * r_max) / denom

    def _absorbed(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.linalg.norm(x, dim=-1) >= xi[:, 3]

    return FirstPassageProblem(
        state_dim=2,
        noise_dim=1,
        param_dim=4,
        eps_index=2,
        t_min=domain.t_min,
        t_max=domain.t_max,
        drift=_drift,
        volatility=_vol,
        boundary_factor=_psi,
        sample_params=lambda n, rng: sample_parameters_2d(n, domain, rng),
        sample_interior=_sample_x,
        short_time_ic=_ic,
        slope_offset=_slope,
        param_normalizer=_norm,
        is_absorbed=_absorbed,
        normal_volatility=lambda x, xi: torch.ones((len(x), 1), device=x.device, dtype=x.dtype),
        name="duffing_2d",
    )


def make_rul_2d_problem(
    domain: RUL2DDomain = RUL2DDomain(),
) -> FirstPassageProblem:
    """Construct Benchmark B3: 2D coupled crack-load RUL problem."""

    def _norm(xi: torch.Tensor) -> torch.Tensor:
        c_val = (xi[:, 0:1] - 0.105) / 0.025
        kappa = (xi[:, 1:2] - 1.50) / 0.30
        log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-3.14)) / 0.68
        l_fail = (xi[:, 3:4] - 1.18) / 0.10
        return torch.cat([c_val, kappa, log_eps, l_fail], dim=-1)

    def _drift(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        f1, f2 = drift_rul_2d_torch(x, xi, domain=domain)
        return torch.cat([f1, f2], dim=-1)

    def _vol(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        sig = torch.zeros((len(x), 2, 2), device=x.device, dtype=x.dtype)
        sig[:, 0, 0] = domain.sig1
        sig[:, 1, 1] = domain.sig2
        return sig

    def _psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return torch.clamp(xi[:, 3:4] - x[:, 0:1], min=0.0)

    def _sample_x(n: int, xi: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        l_fail = xi[:, 3:4].detach().cpu().numpy()
        u1 = rng.random((n, 1), dtype=np.float32)
        x1 = domain.x1_min + u1 * np.maximum(l_fail - domain.x1_min - 1e-3, 1e-3)
        x2 = rng.uniform(-domain.s_max, domain.s_max, size=(n, 1)).astype(np.float32)
        return torch.from_numpy(np.concatenate([x1, x2], axis=-1)).to(device=xi.device, dtype=xi.dtype)

    def _ic(x: torch.Tensor, xi: torch.Tensor, t0: float) -> tuple[torch.Tensor, torch.Tensor]:
        return rul_short_time_ic_2d_torch(x, t0, xi, domain=domain)

    def _slope(x: torch.Tensor, t: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        d = torch.clamp(xi[:, 3:4] - x[:, 0:1], min=0.0)
        t_s = torch.clamp(t, min=1e-4)
        return d / (2.0 * (domain.sig1**2) * t_s * (1.0 + 0.35 * t_s))

    def _absorbed(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return x[:, 0] >= xi[:, 3]

    def _reflect(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        x_out = x.clone()
        x1_m = x_out[:, 0] < domain.x1_min
        if torch.any(x1_m):
            x_out[x1_m, 0] = torch.clamp(2.0 * domain.x1_min - x_out[x1_m, 0], min=domain.x1_min)
        x2_lo = x_out[:, 1] < -domain.s_max
        if torch.any(x2_lo):
            x_out[x2_lo, 1] = torch.clamp(-2.0 * domain.s_max - x_out[x2_lo, 1], min=-domain.s_max, max=domain.s_max)
        x2_hi = x_out[:, 1] > domain.s_max
        if torch.any(x2_hi):
            x_out[x2_hi, 1] = torch.clamp(2.0 * domain.s_max - x_out[x2_hi, 1], min=-domain.s_max, max=domain.s_max)
        return x_out

    return FirstPassageProblem(
        state_dim=2,
        noise_dim=2,
        param_dim=4,
        eps_index=2,
        t_min=domain.t_min,
        t_max=domain.t_max,
        drift=_drift,
        volatility=_vol,
        boundary_factor=_psi,
        sample_params=lambda n, rng: sample_parameters_rul_2d(n, domain, rng),
        sample_interior=_sample_x,
        short_time_ic=_ic,
        slope_offset=_slope,
        param_normalizer=_norm,
        is_absorbed=_absorbed,
        reflect_step=_reflect,
        normal_volatility=lambda x, xi: torch.full((len(x), 1), domain.sig1, device=x.device, dtype=x.dtype),
        name="rul_2d",
    )


def make_coupled_ring_problem(
    d: int = 8,
    domain: CoupledChainDomain | None = None,
) -> FirstPassageProblem:
    """Construct Benchmark B4: d-dimensional two-sided slab ring problem."""
    dom = CoupledChainDomain(d=int(d)) if domain is None else domain
    inv_sqd = 1.0 / math.sqrt(dom.d)
    sig_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _norm(xi: torch.Tensor) -> torch.Tensor:
        kappa = (xi[:, 0:1] - 0.375) / 0.175
        delta = (xi[:, 1:2] - 0.110) / 0.110
        log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-2.46)) / 0.50
        b_th = (xi[:, 3:4] - 1.10) / 0.08
        return torch.cat([kappa, delta, log_eps, b_th], dim=-1)

    def _vol(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        key = (x.device, x.dtype)
        if key not in sig_cache:
            sig_cache[key] = build_sigma_nd_torch(dom.d, rho_corr=dom.rho_corr, device=x.device, dtype=x.dtype)
        return sig_cache[key].unsqueeze(0).expand(len(x), -1, -1)

    def _psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        b_th = torch.clamp(xi[:, 3:4], min=1e-2)
        s = x.sum(dim=-1, keepdim=True) * inv_sqd
        return torch.clamp((b_th * b_th - s * s) / (2.0 * b_th), min=0.0)

    def _sample_x(n: int, xi: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        b_th = xi[:, 3:4].detach().cpu().numpy()
        s = rng.uniform(-0.98, 0.98, size=(n, 1)).astype(np.float32) * b_th
        perp = rng.normal(0.0, 0.35, size=(n, dom.d)).astype(np.float32)
        perp -= perp.sum(axis=-1, keepdims=True) * (1.0 / float(dom.d))
        x_np = s * inv_sqd + perp
        return torch.from_numpy(x_np).to(device=xi.device, dtype=xi.dtype)

    def _ic(x: torch.Tensor, xi: torch.Tensor, t0: float) -> tuple[torch.Tensor, torch.Tensor]:
        return chain_short_time_ic_nd_torch(x, t0, xi, domain=dom)

    def _slope(x: torch.Tensor, t: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        b_th = torch.clamp(xi[:, 3:4], min=1e-2)
        s = x.sum(dim=-1, keepdim=True) * inv_sqd
        psi = torch.clamp((b_th * b_th - s * s) / (2.0 * b_th), min=0.0)
        t_s = torch.clamp(t, min=1e-4)
        ratio = s / b_th
        return (ratio * ratio * psi) / (2.0 * t_s * (1.0 + 0.35 * t_s))

    def _absorbed(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        s_abs = torch.abs(x.sum(dim=-1) * inv_sqd)
        return s_abs >= xi[:, 3]

    return FirstPassageProblem(
        state_dim=dom.d,
        noise_dim=dom.d,
        param_dim=4,
        eps_index=2,
        t_min=dom.t_min,
        t_max=dom.t_max,
        drift=lambda x, xi: drift_nd_torch(x, xi, domain=dom),
        volatility=_vol,
        boundary_factor=_psi,
        sample_params=lambda n, rng: sample_parameters_nd(n, dom, rng),
        sample_interior=_sample_x,
        short_time_ic=_ic,
        slope_offset=_slope,
        param_normalizer=_norm,
        is_absorbed=_absorbed,
        normal_volatility=lambda x, xi: torch.ones((len(x), 1), device=x.device, dtype=x.dtype),
        name=f"coupled_ring_{dom.d}d",
    )


def make_heterogeneous_multichannel_problem(
    d: int = 8,
    domain: B5MultiChannelDomain | None = None,
) -> FirstPassageProblem:
    """Construct Benchmark B5: non-reducible heterogeneous two-group multi-channel problem."""
    dom = B5MultiChannelDomain(d=int(d)) if domain is None else domain
    half = dom.d // 2
    inv_sqh = 1.0 / math.sqrt(half)
    sig_np = b5_sigma_np(dom.d, dom.rho_corr)
    sig_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _vol(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        key = (x.device, x.dtype)
        if key not in sig_cache:
            sig_cache[key] = torch.tensor(sig_np, device=x.device, dtype=x.dtype)
        return sig_cache[key].unsqueeze(0).expand(len(x), -1, -1)

    def _psi(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        b_th = torch.clamp(xi[:, 3:4], min=1e-2)
        s1 = torch.sum(x[:, :half], dim=-1, keepdim=True) * inv_sqh
        s2 = torch.sum(x[:, half:], dim=-1, keepdim=True) * inv_sqh
        d1 = torch.clamp(b_th - s1, min=0.0)
        d2 = torch.clamp(b_th - s2, min=0.0)
        return (d1 * d2) / torch.clamp(d1 + d2, min=1e-6)

    def _sample_x(n: int, xi: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        b_th = xi[:, 3:4].detach().cpu().numpy()
        s1 = rng.uniform(-0.95, 0.95, size=(n, 1)).astype(np.float32) * b_th
        s2 = rng.uniform(-0.95, 0.95, size=(n, 1)).astype(np.float32) * b_th
        p1 = rng.normal(0.0, 0.30, size=(n, half)).astype(np.float32)
        p2 = rng.normal(0.0, 0.30, size=(n, half)).astype(np.float32)
        p1 -= p1.mean(axis=-1, keepdims=True)
        p2 -= p2.mean(axis=-1, keepdims=True)
        x_np = np.concatenate([s1 * inv_sqh + p1, s2 * inv_sqh + p2], axis=-1)
        return torch.from_numpy(x_np).to(device=xi.device, dtype=xi.dtype)

    def _ic(x: torch.Tensor, xi: torch.Tensor, t0: float) -> tuple[torch.Tensor, torch.Tensor]:
        p1, p2, _, _ = b5_channel_short_time_ic_torch(x, t0, xi, domain=dom)
        pf = torch.clamp(p1 + p2 - p1 * p2, min=1e-30, max=1.0)
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        v_ic = torch.clamp(-eps * torch.log(pf), min=0.0)
        return pf, v_ic

    def _absorbed(x: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        s1 = torch.sum(x[:, :half], dim=-1) * inv_sqh
        s2 = torch.sum(x[:, half:], dim=-1) * inv_sqh
        return (s1 >= xi[:, 3]) | (s2 >= xi[:, 3])

    return FirstPassageProblem(
        state_dim=dom.d,
        noise_dim=dom.d,
        param_dim=4,
        eps_index=2,
        t_min=dom.t_min,
        t_max=dom.t_max,
        drift=lambda x, xi: b5_drift_torch(x, xi, domain=dom),
        volatility=_vol,
        boundary_factor=_psi,
        sample_params=lambda n, rng: sample_parameters_b5(n, dom, rng),
        sample_interior=_sample_x,
        short_time_ic=_ic,
        param_normalizer=lambda xi: normalize_params_b5(xi, dom),
        is_absorbed=_absorbed,
        normal_volatility=lambda x, xi: torch.ones((len(x), 1), device=x.device, dtype=x.dtype),
        name=f"heterogeneous_multichannel_{dom.d}d",
    )
