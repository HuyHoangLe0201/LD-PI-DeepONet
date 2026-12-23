"""2D RUL DeepONet architectures: LDPI_DeepONetRUL2D, VanillaBKE_PIDeepONetRUL2D, and DataDriven."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import (
    MLP,
    build_branch_and_trunk,
    combine_lse_potentials,
    unpack_branch_output,
    unpack_multihead_branch_output,
)
from src.physics_rul_2d import RUL2DDomain, drift_rul_2d_np, sample_parameters_rul_2d


def normalize_params_rul_2d(xi: torch.Tensor) -> torch.Tensor:
    """Normalize 4D RUL parameter vector [c, kappa, eps, L_fail] to O(1)."""
    c_val = (xi[:, 0:1] - 0.105) / 0.025
    kappa = (xi[:, 1:2] - 1.50) / 0.30
    log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-3.15)) / 0.65
    l_fail = (xi[:, 3:4] - 1.18) / 0.10
    return torch.cat([c_val, kappa, log_eps, l_fail], dim=-1)


def _rect_rul_features_jet(
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    domain: RUL2DDomain,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return distance d = L_fail - x1 and 8D trunk features + (zx1, zx2, jx, zt)."""
    eps = torch.clamp(xi[:, 2:3], min=1e-4)
    l_fail = xi[:, 3:4]
    x1, x2 = x[:, 0:1], x[:, 1:2]
    t_s = torch.clamp(t, min=1e-4)

    d = l_fail - x1
    inv_sq = 1.0 / torch.sqrt(eps)
    zr = torch.zeros_like(x1)
    on = torch.ones_like(x1)

    z = torch.cat(
        [
            d / 1.5,
            d * inv_sq / 5.0,
            x1 / 1.25,
            x2 / domain.s_max,
            x2 * inv_sq / 8.0,
            t_s / domain.t_max,
            (torch.log(t_s) + 0.4) / 1.4,
            0.25 / t_s,
        ],
        dim=-1,
    )
    zx1 = torch.cat([-on / 1.5, -inv_sq / 5.0, on / 1.25, zr, zr, zr, zr, zr], dim=-1)
    zx2 = torch.cat([zr, zr, zr, on / domain.s_max, inv_sq / 8.0, zr, zr, zr], dim=-1)
    zt = torch.cat(
        [
            zr,
            zr,
            zr,
            zr,
            zr,
            torch.full_like(t_s, 1.0 / domain.t_max),
            1.0 / (1.4 * t_s),
            -0.25 / (t_s * t_s),
        ],
        dim=-1,
    )
    jx = torch.stack([zx1, zx2], dim=1)  # (N, 2, 8)
    dvv = torch.zeros_like(jx)  # Linear coordinates => Hessian of z vanishes identically
    return d, z, jx, dvv, zt, inv_sq


class LDPI_DeepONetRUL2D(nn.Module):
    """2D RUL Cole-Hopf Physics-Informed DeepONet with Exact Two-Channel Jet & Hard-BC Ansatz."""

    def __init__(
        self,
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
        hard_boundary_ansatz: bool = True,
        domain: RUL2DDomain = RUL2DDomain(),
        use_gated_mlp: bool = False,
        n_heads: int = 1,
        use_pirate_trunk: bool = False,
        pirate_rff_sigma: float = 1.0,
        pirate_n_lin: int = 44,
    ) -> None:
        super().__init__()
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        self.hard_boundary_ansatz = hard_boundary_ansatz
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        self.use_gated_mlp = use_gated_mlp or use_pirate_trunk
        self.n_heads = int(n_heads)
        self.use_pirate_trunk = bool(use_pirate_trunk)
        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim,
            8,
            b_hidden,
            t_hidden,
            latent_dim_r,
            activation,
            use_gated_mlp,
            n_heads=self.n_heads,
            use_pirate_trunk=self.use_pirate_trunk,
            pirate_rff_sigma=pirate_rff_sigma,
            pirate_n_lin=pirate_n_lin,
        )

    def _base_slope_terms(self, d: torch.Tensor, t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Short-time IG radial slope with smooth medium-horizon damping when use_gated_mlp=True."""
        s1_sq2 = 2.0 * (self.domain.sig1**2)
        if self.use_gated_mlp:
            t_damp = 1.0 + 0.35 * t_s
            denom = s1_sq2 * t_s * t_damp
            base = d / denom
            base_x1 = -1.0 / denom
            base_t = -base * (1.0 + 0.70 * t_s) / (t_s * t_damp)
        else:
            denom = s1_sq2 * t_s
            base = d / denom
            base_x1 = -1.0 / denom
            base_t = -d / (denom * t_s)
        return base, base_x1, base_t

    def forward_multihead_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return (V_hat, vx1_hat, vx2_hat, vt_hat, gamma, v_m, vx1_m, vx11_m, vx2_m, vx22_m, vt_m)."""
        t_s = torch.clamp(t, min=1e-4)
        d, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)

        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        gx1_m = torch.einsum("nmr,nr->nm", w_read, jh_x[:, 0, :])
        gx2_m = torch.einsum("nmr,nr->nm", w_read, jh_x[:, 1, :])
        gx11_m = torch.einsum("nmr,nr->nm", w_read, d2h[:, 0, :])
        gx22_m = torch.einsum("nmr,nr->nm", w_read, d2h[:, 1, :])
        gt_m = torch.einsum("nmr,nr->nm", w_read, ht)

        base, base_x1, base_t = self._base_slope_terms(d, t_s)
        u = base + g_m
        sp = F.softplus(u)
        sig = torch.sigmoid(u)
        sig_p = sig * (1.0 - sig)

        ux1 = base_x1 + gx1_m
        sx1 = sig * ux1
        sx11 = sig_p * (ux1 * ux1) + sig * gx11_m
        sx2 = sig * gx2_m
        sx22 = sig_p * (gx2_m * gx2_m) + sig * gx22_m
        st = sig * (base_t + gt_m)

        if self.hard_boundary_ansatz:
            v_m = d * sp
            vx1_m = -sp + d * sx1
            vx11_m = -2.0 * sx1 + d * sx11
            vx2_m = d * sx2
            vx22_m = d * sx22
            vt_m = d * st
        else:
            v_m, vx1_m, vx11_m, vx2_m, vx22_m, vt_m = sp, sx1, sx11, sx2, sx22, st

        v_hat, gamma = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        vx1_hat = torch.sum(gamma * vx1_m, dim=-1, keepdim=True)
        vx2_hat = torch.sum(gamma * vx2_m, dim=-1, keepdim=True)
        vt_hat = torch.sum(gamma * vt_m, dim=-1, keepdim=True)
        return v_hat, vx1_hat, vx2_hat, vt_hat, gamma, v_m, vx1_m, vx11_m, vx2_m, vx22_m, vt_m

    def forward_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (V_hat, dV/dx1, d^2V/dx1^2, dV/dx2, d^2V/dx2^2, dV/dt) analytically."""
        if self.n_heads > 1:
            v_hat, vx1_hat, vx2_hat, vt_hat, gamma, _, vx1_m, vx11_m, vx2_m, vx22_m, _ = (
                self.forward_multihead_jet_with_branch(b_out, xi, x, t)
            )
            eps_s = torch.clamp(xi[:, 2:3], min=1e-4)
            var1 = torch.sum(gamma * (vx1_m * vx1_m), dim=-1, keepdim=True) - vx1_hat * vx1_hat
            var2 = torch.sum(gamma * (vx2_m * vx2_m), dim=-1, keepdim=True) - vx2_hat * vx2_hat
            vx11_hat = torch.sum(gamma * vx11_m, dim=-1, keepdim=True) - var1 / eps_s
            vx22_hat = torch.sum(gamma * vx22_m, dim=-1, keepdim=True) - var2 / eps_s
            return v_hat, vx1_hat, vx11_hat, vx2_hat, vx22_hat, vt_hat
        t_s = torch.clamp(t, min=1e-4)
        d, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
        bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
        if self.use_gated_mlp:
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
        else:
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt)

        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
        gx1 = torch.sum(bv * jh_x[:, 0, :], dim=-1, keepdim=True)
        gx2 = torch.sum(bv * jh_x[:, 1, :], dim=-1, keepdim=True)
        gx11 = torch.sum(bv * d2h[:, 0, :], dim=-1, keepdim=True)
        gx22 = torch.sum(bv * d2h[:, 1, :], dim=-1, keepdim=True)
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)

        base, base_x1, base_t = self._base_slope_terms(d, t_s)

        u = base + g
        sp = F.softplus(u)
        sig = torch.sigmoid(u)
        sig_p = sig * (1.0 - sig)

        ux1 = base_x1 + gx1
        sx1 = sig * ux1
        sx11 = sig_p * (ux1 * ux1) + sig * gx11
        sx2 = sig * gx2
        sx22 = sig_p * (gx2 * gx2) + sig * gx22
        st = sig * (base_t + gt)

        if self.hard_boundary_ansatz:
            v = d * sp
            vx1 = -sp + d * sx1
            vx11 = -2.0 * sx1 + d * sx11
            vx2 = d * sx2
            vx22 = d * sx22
            vt = d * st
        else:
            v, vx1, vx11, vx2, vx22, vt = sp, sx1, sx11, sx2, sx22, st
        return v, vx1, vx11, vx2, vx22, vt

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate total V_hat >= 0 with V_hat(x1=L_fail, x2, t) == 0."""
        t_s = torch.clamp(t, min=1e-4)
        d, z, _, _, _, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
        base, _, _ = self._base_slope_terms(d, t_s)
        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            t_vec = self.trunk(z, c_u=c_u, c_v=c_v) if self.use_gated_mlp else self.trunk(z)
            g = torch.sum(bv * t_vec, dim=-1, keepdim=True) + b_bias
            sp = F.softplus(base + g)
            return d * sp if self.hard_boundary_ansatz else sp

        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        t_vec = self.trunk(z, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, t_vec) + bias_m
        sp_m = F.softplus(base + g_m)
        v_m = d * sp_m if self.hard_boundary_ansatz else sp_m
        v_hat, _ = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        return v_hat

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(normalize_params_rul_2d(xi))
        return self.forward_with_branch(b_out, xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        v_hat = self.forward(xi, x, t)
        return torch.exp(-v_hat / torch.clamp(xi[:, 2:3], min=1e-4))

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self.branch(normalize_params_rul_2d(xi))
            v_hat, _, _, _, _, vt = self.forward_jet_with_branch(b_out, xi, x, t)
            eps = torch.clamp(xi[:, 2:3], min=1e-4)
            pf = torch.exp(-v_hat / eps)
            pdf = torch.clamp(-(pf / eps) * vt, min=0.0)
            return torch.where(v_hat > 0.0, pdf, torch.zeros_like(pdf))


class VanillaBKE_PIDeepONetRUL2D(nn.Module):
    """Parameter-matched linear-domain BKE PI-DeepONet baseline for 2D RUL with Lagaris hard-BC."""

    def __init__(
        self,
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
        domain: RUL2DDomain = RUL2DDomain(),
    ) -> None:
        super().__init__()
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        self.domain = domain
        self.branch = MLP(branch_input_dim, b_hidden, latent_dim_r + 1, activation)
        self.trunk = MLP(8, t_hidden, latent_dim_r, activation)

    def _u_scale(self, xi: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = torch.clamp(xi[:, 3:4] - self.domain.x1_min, min=1e-3)
        u = (xi[:, 3:4] - x[:, 0:1]) / length
        ux1 = -1.0 / length
        return u, ux1

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_s = torch.clamp(t, min=1e-4)
        _, z, _, _, _, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
        t_vec = self.trunk(z)
        g = torch.sum(b_out[:, :-1] * t_vec, dim=-1, keepdim=True) + b_out[:, -1:]
        u, _ = self._u_scale(xi, x)
        return torch.exp(-5.0 * u) + u * g

    def forward_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact (Pf_hat, dPf/dx1, d^2Pf/dx1^2, dPf/dx2, d^2Pf/dx2^2, dPf/dt)."""
        t_s = torch.clamp(t, min=1e-4)
        _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
        h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt)

        bv = b_out[:, :-1]
        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_out[:, -1:]
        gx1 = torch.sum(bv * jh_x[:, 0, :], dim=-1, keepdim=True)
        gx2 = torch.sum(bv * jh_x[:, 1, :], dim=-1, keepdim=True)
        gx11 = torch.sum(bv * d2h[:, 0, :], dim=-1, keepdim=True)
        gx22 = torch.sum(bv * d2h[:, 1, :], dim=-1, keepdim=True)
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)

        u, ux1 = self._u_scale(xi, x)
        phi = torch.exp(-5.0 * u)
        phi_x1 = -5.0 * ux1 * phi
        phi_x11 = 25.0 * (ux1 * ux1) * phi

        pf = phi + u * g
        pf_x1 = phi_x1 + ux1 * g + u * gx1
        pf_x11 = phi_x11 + 2.0 * ux1 * gx1 + u * gx11
        pf_x2 = u * gx2
        pf_x22 = u * gx22
        pf_t = u * gt
        return pf, pf_x1, pf_x11, pf_x2, pf_x22, pf_t

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(normalize_params_rul_2d(xi))
        return self.forward_with_branch(b_out, xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(xi, x, t), 0.0, 1.0)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self.branch(normalize_params_rul_2d(xi))
            pf, _, _, _, _, pf_t = self.forward_jet_with_branch(b_out, xi, x, t)
            valid = (pf >= 0.0) & (pf <= 1.0)
            return torch.where(valid, torch.clamp(pf_t, min=0.0), torch.zeros_like(pf_t))


class DataDriven_ForwardDeepONetRUL2D(nn.Module):
    """Data-Driven Reliability DeepONet (Garg et al. 2022, arXiv:2201.13145) forward trajectory surrogate."""

    def __init__(
        self,
        n_coarse: int = 16,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
        domain: RUL2DDomain = RUL2DDomain(),
    ) -> None:
        super().__init__()
        self.n_coarse = n_coarse
        self.domain = domain
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        # Branch receives normalized (xi[4], x0[2]) + n_coarse*2 standardized Brownian increments
        self.branch = MLP(6 + 2 * n_coarse, b_hidden, latent_dim_r + 1, activation)
        self.trunk = MLP(3, t_hidden, latent_dim_r, activation)

    def _encode_branch(self, xi: torch.Tensor, x0: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        xi_n = normalize_params_rul_2d(xi)
        x0_n = torch.cat([x0[:, 0:1] / 1.25, x0[:, 1:2] / self.domain.s_max], dim=-1)
        return self.branch(torch.cat([xi_n, x0_n, dw], dim=-1))

    def _trunk_features(self, t: torch.Tensor) -> torch.Tensor:
        tn = torch.clamp(t / self.domain.t_max, min=0.0)
        return torch.cat([tn, torch.sqrt(torch.clamp(tn, min=1e-6)), torch.log(t + 0.1)], dim=-1)

    def forward_path(
        self,
        xi: torch.Tensor,
        x0: torch.Tensor,
        dw: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict sample crack path X1_hat(t; xi, x0, dW) with exact IC X1_hat(0) == x1_0."""
        b_out = self._encode_branch(xi, x0, dw)
        t_vec = self.trunk(self._trunk_features(t))
        delta = torch.sum(b_out[:, :-1] * t_vec, dim=-1, keepdim=True) + b_out[:, -1:]
        return x0[:, 0:1] + (t / self.domain.t_max) * delta

    def _eval_mc_x1_paths(
        self,
        xi_single: torch.Tensor,
        x0_single: torch.Tensor,
        dw: torch.Tensor,
        t_grid: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized forward sample paths matching forward_path exactly across time knots."""
        n_mc = len(dw)
        xi_m = xi_single[:1].expand(n_mc, -1)
        x0_m = x0_single[:1].expand(n_mc, -1)
        b_mc = self._encode_branch(xi_m, x0_m, dw)
        z_t = self.trunk(self._trunk_features(t_grid[:, None]))
        scale_t = (t_grid / self.domain.t_max)[None, :]
        deltas = b_mc[:, :-1] @ z_t.t() + b_mc[:, -1:]
        return x0_m[:, 0:1] + scale_t * deltas

    def predict_pf_mc(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_mc: int = 1500,
        n_t_grid: int = 32,
        seed: int = 0,
    ) -> torch.Tensor:
        """Estimate P_f(x0, t; xi) via Monte Carlo forward rollouts of the learned surrogate."""
        device = xi.device
        rng = np.random.default_rng(seed)
        n_q = len(xi)
        t_knots = torch.linspace(0.0, self.domain.t_max, n_t_grid + 1, device=device)[1:]

        pf_out = torch.zeros((n_q, 1), dtype=torch.float32, device=device)
        xi_np = xi.detach().cpu().numpy()
        x_np = x.detach().cpu().numpy()
        key_arr = np.round(np.hstack([xi_np, x_np]), 6)
        _, uniq_pos, inv_idx = np.unique(key_arr, axis=0, return_index=True, return_inverse=True)

        # Evaluate n_mc surrogate trajectories per unique (xi, x0) group cleanly
        with torch.no_grad():
            dw_base = torch.from_numpy(
                rng.standard_normal((n_mc, 2 * self.n_coarse)).astype(np.float32)
            ).to(device)
            p_groups = torch.zeros((len(uniq_pos), n_t_grid), dtype=torch.float32, device=device)
            for gi, u_i in enumerate(uniq_pos):
                x1_paths = self._eval_mc_x1_paths(xi[u_i : u_i + 1], x[u_i : u_i + 1], dw_base, t_knots)
                cum_max, _ = torch.cummax(x1_paths, dim=1)
                p_groups[gi] = torch.mean((cum_max >= xi[u_i, 3]).float(), dim=0)

            for qi in range(n_q):
                gi = int(inv_idx[qi])
                tq = float(t[qi, 0].item())
                k_idx = min(n_t_grid - 1, max(0, int(round(tq / (self.domain.t_max / n_t_grid))) - 1))
                pf_out[qi, 0] = p_groups[gi, k_idx]
        return pf_out

    def predict_fpft_pdf_mc(
        self,
        xi_single: torch.Tensor,
        x0_single: torch.Tensor,
        t_eval: torch.Tensor,
        n_mc: int = 1500,
        seed: int = 0,
    ) -> torch.Tensor:
        """Estimate conditional FPFT density via finite-differenced surrogate MC survival curve."""
        device = xi_single.device
        rng = np.random.default_rng(seed)
        t_flat = t_eval.reshape(-1)
        with torch.no_grad():
            dw = torch.from_numpy(rng.standard_normal((n_mc, 2 * self.n_coarse)).astype(np.float32)).to(device)
            x1_paths = self._eval_mc_x1_paths(xi_single, x0_single, dw, t_flat)
            cum_max, _ = torch.cummax(x1_paths, dim=1)
            cdf = torch.mean((cum_max >= xi_single[0, 3]).float(), dim=0).cpu().numpy()
            dt = np.diff(t_flat.cpu().numpy())
            dt_mean = float(np.mean(dt)) if len(dt) > 0 else 0.05
            pdf_np = np.maximum(np.gradient(cdf, dt_mean), 0.0).astype(np.float32)
            return torch.from_numpy(pdf_np).to(device).unsqueeze(-1)


def generate_sde_trajectory_dataset(
    n_trajs: int,
    domain: RUL2DDomain,
    rng: np.random.Generator,
    n_coarse: int = 16,
    sub_steps: int = 8,
) -> dict[str, np.ndarray]:
    """Generate supervised stochastic trajectory dataset for Data-Driven DeepONet baseline."""
    xi = sample_parameters_rul_2d(n_trajs, domain, rng, canonical_prob=0.20)
    x0 = np.empty((n_trajs, 2), dtype=np.float32)
    half = n_trajs // 2
    x0[:half, 0] = rng.uniform(-0.35, 0.55, size=half)
    x0[half:, 0] = xi[half:, 3] * rng.uniform(0.0, 0.90, size=n_trajs - half)
    x0[:, 1] = np.clip(rng.normal(0.0, 0.95, size=n_trajs), -domain.s_max + 0.1, domain.s_max - 0.1)

    n_steps = n_coarse * sub_steps
    dt = domain.t_max / n_steps
    z = rng.standard_normal((n_trajs, n_steps, 2)).astype(np.float64)

    x1 = x0[:, 0].astype(np.float64).copy()
    x2 = x0[:, 1].astype(np.float64).copy()
    c_val = xi[:, 0].astype(np.float64)
    kappa = xi[:, 1].astype(np.float64)
    eps = xi[:, 2].astype(np.float64)
    sq1 = np.sqrt(eps * dt) * domain.sig1
    sq2 = np.sqrt(eps * dt) * domain.sig2

    # Save log-crack trajectory at all n_coarse checkpoints t = (1..n_coarse)*(T/n_coarse)
    x1_knots = np.empty((n_trajs, n_coarse), dtype=np.float32)
    t_knots = np.linspace(domain.t_max / n_coarse, domain.t_max, n_coarse, dtype=np.float32)
    for k in range(n_steps):
        f1, f2 = drift_rul_2d_np(x1, x2, c_val, kappa, domain=domain)
        x1_n = x1 + f1 * dt + sq1 * z[:, k, 0]
        x2_n = x2 + f2 * dt + sq2 * z[:, k, 1]
        x1 = np.where(x1_n < domain.x1_min, 2.0 * domain.x1_min - x1_n, x1_n)
        x2 = np.where(
            x2_n < -domain.s_max,
            -2.0 * domain.s_max - x2_n,
            np.where(x2_n > domain.s_max, 2.0 * domain.s_max - x2_n, x2_n),
        )
        if (k + 1) % sub_steps == 0:
            x1_knots[:, (k + 1) // sub_steps - 1] = x1.astype(np.float32)

    dw_coarse = (z.reshape(n_trajs, n_coarse, sub_steps, 2).sum(axis=2) / np.sqrt(sub_steps)).astype(np.float32)
    dw_flat = np.concatenate([dw_coarse[:, :, 0], dw_coarse[:, :, 1]], axis=-1)
    return {
        "xi": xi,
        "x0": x0,
        "dw": dw_flat,
        "t_knots": t_knots,
        "x1_knots": x1_knots,
    }


def train_data_driven_deeponet(
    model: DataDriven_ForwardDeepONetRUL2D,
    dataset: dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    rng: np.random.Generator,
    device: torch.device,
) -> dict[str, Any]:
    """Train Data-Driven DeepONet under matched epoch and batch budget via MSE on trajectory knots."""
    xi_all = torch.from_numpy(dataset["xi"]).to(device)
    x0_all = torch.from_numpy(dataset["x0"]).to(device)
    dw_all = torch.from_numpy(dataset["dw"]).to(device)
    t_knots = torch.from_numpy(dataset["t_knots"]).to(device)
    x1_knots = torch.from_numpy(dataset["x1_knots"]).to(device)
    n_trajs, n_k = x1_knots.shape

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    model.train()

    for epoch in range(1, epochs + 1):
        tr_idx = torch.from_numpy(rng.integers(0, n_trajs, size=batch_size, dtype=np.int64)).to(device)
        k_idx = torch.from_numpy(rng.integers(0, n_k, size=batch_size, dtype=np.int64)).to(device)
        xi_b = xi_all[tr_idx]
        x0_b = x0_all[tr_idx]
        dw_b = dw_all[tr_idx]
        t_b = t_knots[k_idx, None]
        y_true = x1_knots[tr_idx, k_idx].unsqueeze(-1)

        opt.zero_grad(set_to_none=True)
        y_pred = model.forward_path(xi_b, x0_b, dw_b, t_b)
        loss = torch.mean((y_pred - y_true) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if epoch % 500 == 0 or epoch == 1 or epoch == epochs:
            elapsed = time.perf_counter() - t_start
            history.append({"epoch": epoch, "loss_total": float(loss.detach()), "elapsed_s": elapsed})

    return {"train_time_s": time.perf_counter() - t_start, "history": history}
