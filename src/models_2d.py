"""2D DeepONet architectures with directional/STDE 2nd-order jet and Hard-BC ansatzes."""

from __future__ import annotations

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


def normalize_params_2d(xi: torch.Tensor) -> torch.Tensor:
    """Normalize 4D Duffing parameter vector [zeta, beta, eps, R] to O(1)."""
    zeta = (xi[:, 0:1] - 0.265) / 0.085
    beta = (xi[:, 1:2] - 0.275) / 0.175
    log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-2.75)) / 0.65
    r_max = (xi[:, 3:4] - 1.175) / 0.125
    return torch.cat([zeta, beta, log_eps, r_max], dim=-1)


def _disk_boundary_features_jet(
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    t_scale: float = 5.0,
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
]:
    """Return smooth parabolic barrier psi(x) = (R^2 - ||x||^2)/(2R), derivatives, and 8D trunk jet."""
    eps = torch.clamp(xi[:, 2:3], min=1e-4)
    r_max = torch.clamp(xi[:, 3:4], min=1e-2)
    x1, x2 = x[:, 0:1], x[:, 1:2]
    t_s = torch.clamp(t, min=1e-4)

    psi = (r_max * r_max - x1 * x1 - x2 * x2) / (2.0 * r_max)
    psi_x1 = -x1 / r_max
    psi_x2 = -x2 / r_max
    psi_x22 = -1.0 / r_max

    inv_sq_eps = 1.0 / torch.sqrt(eps)
    inv_r = 1.0 / r_max
    zr = torch.zeros_like(x1)

    z = torch.cat(
        [
            x1 * inv_r,
            x2 * inv_r,
            psi * inv_r,
            0.25 * psi * inv_sq_eps,
            0.25 * x2 * inv_sq_eps,
            t_s / t_scale,
            (torch.log(t_s) + 0.5) / 1.5,
            0.25 / t_s,
        ],
        dim=-1,
    )
    zx1 = torch.cat(
        [inv_r, zr, psi_x1 * inv_r, 0.25 * psi_x1 * inv_sq_eps, zr, zr, zr, zr],
        dim=-1,
    )
    zx2 = torch.cat(
        [
            zr,
            inv_r,
            psi_x2 * inv_r,
            0.25 * psi_x2 * inv_sq_eps,
            0.25 * inv_sq_eps,
            zr,
            zr,
            zr,
        ],
        dim=-1,
    )
    zx22 = torch.cat(
        [zr, zr, psi_x22 * inv_r, 0.25 * psi_x22 * inv_sq_eps, zr, zr, zr, zr],
        dim=-1,
    )
    zt = torch.cat(
        [
            zr,
            zr,
            zr,
            zr,
            zr,
            torch.full_like(t_s, 1.0 / t_scale),
            1.0 / (1.5 * t_s),
            -0.25 / (t_s * t_s),
        ],
        dim=-1,
    )
    jx = torch.stack([zx1, zx2], dim=1)  # (N, 2, 8)
    dv = zx2.unsqueeze(1)  # (N, 1, 8) along e2 = (0, 1)
    dvv = zx22.unsqueeze(1)  # (N, 1, 8)
    return psi, psi_x1, psi_x2, psi_x22, z, jx, dv, dvv, zt, inv_r


class LDPI_DeepONet2D(nn.Module):
    """2D Hypoelliptic Cole-Hopf Physics-Informed DeepONet with Hard Boundary Ansatz & STDE support."""

    def __init__(
        self,
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
        hard_boundary_ansatz: bool = True,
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

    def _base_slope(self, xi: torch.Tensor, t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stationary OU quasipotential radial slope 2*zeta*R/(1 - exp(-2*zeta*t)) and d/dt."""
        zeta = torch.clamp(xi[:, 0:1], min=1e-3)
        r_max = torch.clamp(xi[:, 3:4], min=1e-2)
        e_m2zt = torch.exp(-2.0 * zeta * t_s)
        denom = torch.clamp(1.0 - e_m2zt, min=1e-4)
        base = (2.0 * zeta * r_max) / denom
        base_t = -(4.0 * zeta * zeta * r_max * e_m2zt) / (denom * denom)
        return base, base_t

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
    ]:
        """Return (V_hat, vx1_hat, vx2_hat, vt_hat, gamma, v_m, vx1_m, vx2_m, vx22_m, vt_m)."""
        t_s = torch.clamp(t, min=1e-4)
        psi, px1, px2, px22, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s)
        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)

        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        gx1_m = torch.einsum("nmr,nr->nm", w_read, jh_x[:, 0, :])
        gx2_m = torch.einsum("nmr,nr->nm", w_read, jh_x[:, 1, :])
        gx22_m = torch.einsum("nmr,nr->nm", w_read, d_x22_h[:, 0, :])
        gt_m = torch.einsum("nmr,nr->nm", w_read, ht)

        base, base_t = self._base_slope(xi, t_s)
        u_raw = base + g_m
        sp = F.softplus(u_raw)
        sig = torch.sigmoid(u_raw)
        sig_p = sig * (1.0 - sig)

        sx1 = sig * gx1_m
        sx2 = sig * gx2_m
        sx22 = sig_p * (gx2_m * gx2_m) + sig * gx22_m
        st = sig * (base_t + gt_m)

        if self.hard_boundary_ansatz:
            v_m = psi * sp
            vx1_m = px1 * sp + psi * sx1
            vx2_m = px2 * sp + psi * sx2
            vx22_m = px22 * sp + 2.0 * px2 * sx2 + psi * sx22
            vt_m = psi * st
        else:
            v_m, vx1_m, vx2_m, vx22_m, vt_m = sp, sx1, sx2, sx22, st

        v_hat, gamma = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        vx1_hat = torch.sum(gamma * vx1_m, dim=-1, keepdim=True)
        vx2_hat = torch.sum(gamma * vx2_m, dim=-1, keepdim=True)
        vt_hat = torch.sum(gamma * vt_m, dim=-1, keepdim=True)
        return v_hat, vx1_hat, vx2_hat, vt_hat, gamma, v_m, vx1_m, vx2_m, vx22_m, vt_m

    def forward_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (V_hat, dV/dx1, dV/dx2, d^2V/dx2^2, dV/dt) using exact rank-1 directional jet."""
        if self.n_heads > 1:
            v_hat, vx1_hat, vx2_hat, vt_hat, gamma, _, _, vx2_m, vx22_m, _ = self.forward_multihead_jet_with_branch(
                b_out, xi, x, t
            )
            var_x2 = torch.sum(gamma * (vx2_m * vx2_m), dim=-1, keepdim=True) - vx2_hat * vx2_hat
            vx22_hat = torch.sum(gamma * vx22_m, dim=-1, keepdim=True) - var_x2 / torch.clamp(xi[:, 2:3], min=1e-4)
            return v_hat, vx1_hat, vx2_hat, vx22_hat, vt_hat
        t_s = torch.clamp(t, min=1e-4)
        psi, px1, px2, px22, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s)
        bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
        if self.use_gated_mlp:
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
        else:
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt)

        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
        gx1 = torch.sum(bv * jh_x[:, 0, :], dim=-1, keepdim=True)
        gx2 = torch.sum(bv * jh_x[:, 1, :], dim=-1, keepdim=True)
        gx22 = torch.sum(bv * d_x22_h[:, 0, :], dim=-1, keepdim=True)
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)

        base, base_t = self._base_slope(xi, t_s)
        u_raw = base + g
        sp = F.softplus(u_raw)
        sig = torch.sigmoid(u_raw)
        sig_p = sig * (1.0 - sig)

        sx1 = sig * gx1
        sx2 = sig * gx2
        sx22 = sig_p * (gx2 * gx2) + sig * gx22
        st = sig * (base_t + gt)

        if self.hard_boundary_ansatz:
            v = psi * sp
            vx1 = px1 * sp + psi * sx1
            vx2 = px2 * sp + psi * sx2
            vx22 = px22 * sp + 2.0 * px2 * sx2 + psi * sx22
            vt = psi * st
        else:
            v, vx1, vx2, vx22, vt = sp, sx1, sx2, sx22, st
        return v, vx1, vx2, vx22, vt

    def forward_stde_trace(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        sigma_mat: torch.Tensor,
        n_probes: int = 8,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """General Hutchinson/STDE anisotropic Laplacian trace estimator Tr(Sigma Sigma^T Hess_x V_hat).

        Uses Rademacher probes eta_k in {-1, +1}^m and directional vectors v_k = Sigma @ eta_k
        so it extends seamlessly to full-rank or multi-channel diffusion (B4).
        """
        t_s = torch.clamp(t, min=1e-4)
        psi, px1, px2, _, z, jx, _, _, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s)
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        r_max = torch.clamp(xi[:, 3:4], min=1e-2)
        inv_sq_eps = 1.0 / torch.sqrt(eps)

        # sigma_mat: (m_noise, 2) or (2, m_noise); normalize to (2, m_noise)
        if sigma_mat.shape[0] != 2:
            sigma_mat = sigma_mat.t()
        m_noise = sigma_mat.shape[1]
        if rng is None:
            eta_np = np.where(np.random.default_rng(0).random((n_probes, m_noise)) < 0.5, -1.0, 1.0)
        else:
            eta_np = np.where(rng.random((n_probes, m_noise)) < 0.5, -1.0, 1.0)
        eta = torch.from_numpy(eta_np.astype(np.float32)).to(x.device)  # (K, m)
        v_dirs = eta @ sigma_mat.t()  # (K, 2): components (v1, v2)

        # Directional derivatives D_vk z = v1*zx1 + v2*zx2, and D_vk^2 z
        dv = v_dirs[None, :, 0:1] * jx[:, 0:1, :] + v_dirs[None, :, 1:2] * jx[:, 1:2, :]  # (N, K, 8)
        d_vv_psi = -(v_dirs[:, 0] ** 2 + v_dirs[:, 1] ** 2)[None, :, None] * inv_r.unsqueeze(1)  # (N, K, 1)
        zr_k = torch.zeros_like(d_vv_psi)
        dvv = torch.cat([zr_k, zr_k, d_vv_psi * inv_r.unsqueeze(1), 0.25 * d_vv_psi * inv_sq_eps.unsqueeze(1), zr_k, zr_k, zr_k, zr_k], dim=-1)

        bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
        if self.use_gated_mlp:
            h, jh_x, dh_v1, dh_v2, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
        else:
            h, jh_x, dh_v1, dh_v2, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt)
        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
        grad_g = torch.einsum("nr,ndr->nd", bv, jh_x)  # (N, 2)
        gv1 = torch.einsum("nr,nkr->nk", bv, dh_v1)  # (N, K)
        gv2 = torch.einsum("nr,nkr->nk", bv, dh_v2)  # (N, K)
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)

        base, base_t = self._base_slope(xi, t_s)
        u_raw = base + g
        sp = F.softplus(u_raw)
        sig = torch.sigmoid(u_raw)
        sig_p = sig * (1.0 - sig)

        grad_psi = torch.cat([px1, px2], dim=-1)  # (N, 2)
        grad_s = sig * grad_g
        if self.hard_boundary_ansatz:
            v = psi * sp
            grad_v = sp * grad_psi + psi * grad_s
            vt = psi * sig * (base_t + gt)

            # Directional derivative D_vk psi = v1*px1 + v2*px2
            d_v_psi = grad_psi @ v_dirs.t()  # (N, K)
            s_v1 = sig * gv1
            s_v2 = sig_p * (gv1 * gv1) + sig * gv2
            d_vv_v = d_vv_psi.squeeze(-1) * sp + 2.0 * d_v_psi * s_v1 + psi * s_v2
        else:
            v = sp
            grad_v = grad_s
            vt = sig * (base_t + gt)
            d_vv_v = sig_p * (gv1 * gv1) + sig * gv2

        trace_est = torch.mean(d_vv_v, dim=-1, keepdim=True)
        return v, grad_v, trace_est, vt

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate total potential V_hat >= 0 with V_hat(|x|=R, t) == 0."""
        t_s = torch.clamp(t, min=1e-4)
        psi, _, _, _, z, _, _, _, _, _ = _disk_boundary_features_jet(xi, x, t_s)
        base, _ = self._base_slope(xi, t_s)
        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            t_vec = self.trunk(z, c_u=c_u, c_v=c_v) if self.use_gated_mlp else self.trunk(z)
            g = torch.sum(bv * t_vec, dim=-1, keepdim=True) + b_bias
            sp = F.softplus(base + g)
            return psi * sp if self.hard_boundary_ansatz else sp

        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        t_vec = self.trunk(z, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, t_vec) + bias_m
        sp_m = F.softplus(base + g_m)
        v_m = psi * sp_m if self.hard_boundary_ansatz else sp_m
        v_hat, _ = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        return v_hat

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(normalize_params_2d(xi))
        return self.forward_with_branch(b_out, xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        v_hat = self.forward(xi, x, t)
        return torch.exp(-v_hat / torch.clamp(xi[:, 2:3], min=1e-4))

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self.branch(normalize_params_2d(xi))
            v_hat, _, _, _, vt = self.forward_jet_with_branch(b_out, xi, x, t)
            eps = torch.clamp(xi[:, 2:3], min=1e-4)
            pf = torch.exp(-v_hat / eps)
            pdf = torch.clamp(-(pf / eps) * vt, min=0.0)
            return torch.where(v_hat > 0.0, pdf, torch.zeros_like(pdf))


class VanillaBKE_PIDeepONet2D(nn.Module):
    """Fair linear-domain 2D BKE PI-DeepONet baseline with Lagaris circular hard-BC lifting.

    Pf_hat(x, t; xi) = exp(-5 * psi / R) + (psi / R) * g_Phi(x, t; xi),
    guaranteeing Pf_hat(|x|=R, t) == 1 identically.
    """

    def __init__(
        self,
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        self.branch = MLP(branch_input_dim, b_hidden, latent_dim_r + 1, activation)
        self.trunk = MLP(8, t_hidden, latent_dim_r, activation)

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_s = torch.clamp(t, min=1e-4)
        psi, _, _, _, z, _, _, _, _, inv_r = _disk_boundary_features_jet(xi, x, t_s)
        u = psi * inv_r
        t_vec = self.trunk(z)
        g = torch.sum(b_out[:, :-1] * t_vec, dim=-1, keepdim=True) + b_out[:, -1:]
        return torch.exp(-5.0 * u) + u * g

    def forward_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact (Pf_hat, dPf/dx1, dPf/dx2, d^2Pf/dx2^2, dPf/dt) via directional jet."""
        t_s = torch.clamp(t, min=1e-4)
        psi, px1, px2, px22, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s)
        h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt)

        bv = b_out[:, :-1]
        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_out[:, -1:]
        gx1 = torch.sum(bv * jh_x[:, 0, :], dim=-1, keepdim=True)
        gx2 = torch.sum(bv * jh_x[:, 1, :], dim=-1, keepdim=True)
        gx22 = torch.sum(bv * d_x22_h[:, 0, :], dim=-1, keepdim=True)
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)

        u = psi * inv_r
        ux1 = px1 * inv_r
        ux2 = px2 * inv_r
        ux22 = px22 * inv_r

        phi = torch.exp(-5.0 * u)
        phi_x1 = -5.0 * ux1 * phi
        phi_x2 = -5.0 * ux2 * phi
        phi_x22 = (-5.0 * ux22 + 25.0 * ux2 * ux2) * phi

        pf = phi + u * g
        pf_x1 = phi_x1 + ux1 * g + u * gx1
        pf_x2 = phi_x2 + ux2 * g + u * gx2
        pf_x22 = phi_x22 + ux22 * g + 2.0 * ux2 * gx2 + u * gx22
        pf_t = u * gt
        return pf, pf_x1, pf_x2, pf_x22, pf_t

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(normalize_params_2d(xi))
        return self.forward_with_branch(b_out, xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(xi, x, t), 0.0, 1.0)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self.branch(normalize_params_2d(xi))
            pf, _, _, _, pf_t = self.forward_jet_with_branch(b_out, xi, x, t)
            valid = (pf >= 0.0) & (pf <= 1.0)
            return torch.where(valid, torch.clamp(pf_t, min=0.0), torch.zeros_like(pf_t))
