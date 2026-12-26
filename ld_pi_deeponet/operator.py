"""Reusable multi-head hard-boundary Boltzmann LSE DeepONet operator."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ld_pi_deeponet.problem import FirstPassageProblem
from src.models import (
    GatedModMLP,
    PirateTrunk,
    build_branch_and_trunk,
    combine_lse_potentials,
    unpack_multihead_branch_output,
)


@dataclass
class OperatorConfig:
    """Architecture hyperparameters for LDPIDeepONet."""

    branch_hidden_dims: tuple[int, ...] = (83, 83, 83)
    trunk_width: int = 76
    trunk_blocks: int = 2
    latent_dim_r: int = 64
    n_heads: int = 4
    n_lin: int = 44
    rff_sigma: float = 0.50
    macro_offset: int = 0
    use_pirate_trunk: bool = True
    hard_boundary: bool = True
    activation: str = "tanh"


class LDPIDeepONet(nn.Module):
    """Multi-head Boltzmann LSE Physics-Informed DeepONet for rare-event first passage.

    Enforces exact homogeneous Dirichlet absorbing boundary conditions V_hat|_{dD} == 0
    and bounded probability 0 < P_hat_f <= 1 via hard distance factorization and
    Boltzmann log-sum-exp sheet superposition (Proposition 1). The core package exposes
    the generic ``state_dim + 5`` trunk vector; high-dimensional B4/B5 scripts append
    problem-specific collective or per-face coordinates (``d + 7`` in Appendix B.2).
    """

    def __init__(
        self,
        problem: FirstPassageProblem,
        config: OperatorConfig | None = None,
    ) -> None:
        super().__init__()
        self.problem = problem
        self.config = OperatorConfig() if config is None else config
        self.n_heads = int(self.config.n_heads)
        self.latent_dim_r = int(self.config.latent_dim_r)
        self.hard_boundary = bool(self.config.hard_boundary)
        self.use_gated_mlp = True

        trunk_in_dim = int(problem.state_dim) + 5
        trunk_hidden = [int(self.config.trunk_width)] * max(1, int(self.config.trunk_blocks))
        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim=int(problem.param_dim),
            trunk_in_dim=trunk_in_dim,
            branch_hidden_dims=list(self.config.branch_hidden_dims),
            trunk_hidden_dims=trunk_hidden,
            latent_dim_r=self.latent_dim_r,
            activation=self.config.activation,
            use_gated_mlp=True,
            n_heads=self.n_heads,
            use_pirate_trunk=self.config.use_pirate_trunk,
            pirate_rff_sigma=self.config.rff_sigma,
            pirate_n_lin=self.config.n_lin,
            macro_offset=self.config.macro_offset,
        )

    def _build_trunk_features(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        psi: torch.Tensor,
    ) -> torch.Tensor:
        eps = self.problem.extract_eps(xi)
        t_s = torch.clamp(t, min=1e-4)
        return torch.cat(
            [
                x,
                psi,
                0.25 * psi / torch.sqrt(eps),
                t_s / float(self.problem.t_max),
                (torch.log(t_s) + 0.5) / 1.5,
                float(self.problem.t_min) / t_s,
            ],
            dim=-1,
        )

    def boltzmann_sheets(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (v_hat, v_m, pi_m, gamma_m) for all M Boltzmann sheets.

        Shapes:
            v_hat: (N, 1)
            v_m: (N, M)
            pi_m: (N, M)
            gamma_m: (N, M)
        """
        eps = self.problem.extract_eps(xi)
        psi = self.problem.boundary_factor(x, xi)
        xi_norm = self.problem.normalize_params(xi)
        b_out = self.branch(xi_norm)
        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        z = self._build_trunk_features(xi, x, t, psi)
        if isinstance(self.trunk, (PirateTrunk, GatedModMLP)):
            tau = self.trunk(z, c_u, c_v)
        else:
            tau = self.trunk(z)

        g_m = torch.einsum("nmr,nr->nm", w_read, tau) + bias_m
        if self.problem.slope_offset is not None:
            s0 = self.problem.slope_offset(x, t, xi)
            g_m = g_m + s0

        raw_pos = F.softplus(g_m)
        v_m = psi * raw_pos if self.hard_boundary else raw_pos
        v_hat, gamma_m = combine_lse_potentials(v_m, log_pi, eps, clamp_min_zero=True)
        pi_m = torch.exp(log_pi)
        return v_hat, v_m, pi_m, gamma_m

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict Cole--Hopf quasi-potential V_hat(x, t; xi), shape (N, 1)."""
        v_hat, _, _, _ = self.boltzmann_sheets(xi, x, t)
        return v_hat

    def failure_probability(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Mode A fast evaluation of P_hat_f(x, t; xi) = exp(-V_hat / eps), shape (N, 1)."""
        eps = self.problem.extract_eps(xi)
        v_hat = self.forward(xi, x, t)
        return torch.clamp(torch.exp(-v_hat / eps), min=0.0, max=1.0)

    def potential_and_grad(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (V_hat, grad_x V_hat, dV_hat/dt) via exact reverse-mode differentiation."""
        with torch.enable_grad():
            x_req = x if x.requires_grad else x.detach().requires_grad_(True)
            t_req = t if t.requires_grad else t.detach().requires_grad_(True)
            v_hat = self.forward(xi, x_req, t_req)
            grad_x, dv_dt = torch.autograd.grad(
                v_hat.sum(),
                (x_req, t_req),
                create_graph=False,
                retain_graph=False,
            )
        return v_hat, grad_x, dv_dt

    def fpft_density(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        clamp_nonneg: bool = True,
    ) -> torch.Tensor:
        """Mode A continuous FPFT arrival density f_{tau_D}(t | x; xi) (Corollary 1.3)."""
        eps = self.problem.extract_eps(xi)
        v_hat, _, dv_dt = self.potential_and_grad(xi, x, t)
        pdf = -(1.0 / eps) * torch.exp(-v_hat / eps) * dv_dt
        return torch.clamp(pdf, min=0.0) if clamp_nonneg else pdf

    def doob_control(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t_rem: torch.Tensor,
        clip: float | None = 12.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Doob--Girsanov feedback control u_hat (N, q) and tilted drift f_tilde (N, d).

        Guarantees exact hypoelliptic range projection sqrt(eps) * Sigma @ u_hat in range(Sigma).
        """
        eps = self.problem.extract_eps(xi)
        _, grad_x, _ = self.potential_and_grad(xi, x, t_rem)
        with torch.no_grad():
            f_val = self.problem.drift(x, xi)
            sigma = self.problem.volatility(x, xi)
            sqrt_eps = torch.sqrt(eps)
            u_hat = -(1.0 / sqrt_eps) * torch.einsum("ndq,nd->nq", sigma, grad_x)
            if clip is not None:
                c_val = float(clip)
                u_hat = torch.clamp(u_hat, min=-c_val, max=c_val)
            drift_ctrl = sqrt_eps * torch.einsum("ndq,nq->nd", sigma, u_hat)
            f_tilde = f_val + drift_ctrl
        return u_hat.detach(), f_tilde.detach()
