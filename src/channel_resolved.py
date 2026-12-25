"""Channel-Resolved Exit-Face Mixture Operator (LD-PI-DeepONet-CR).

Fixes Math-Check M3 & M7: instead of forcing every sheet to vanish on ALL exit faces,
each absorbing face dD_k gets its own partition-of-unity weight chi_k(x) >= 0
(sum_k chi_k == 1, chi_k|_{dD_k} = 1, chi_k|_{dD_j} = 0 for j != k) and face distance
d_k(x) vanishing ONLY on dD_k:
    P_hat_k(x, t) = chi_k(x) exp(-W_k(x, t) / eps),  W_k = d_k(x) softplus(g_k + s_{0,k}) >= 0
    V_hat(x, t)   = -eps log sum_k chi_k(x) exp(-W_k(x, t) / eps)

Upgrades in Stage 1 fix:
  - Proper branch-to-trunk gate conditioning (c_u, c_v) passed to PirateTrunk.
  - Domain-matched parameter normalization preserving exact Z_2 symmetry delta -> -delta.
  - Localized face slope offset s_{0,k} preventing far-wall action explosion at t_min.
  - Fast analytical directional jets (exact trace or Rademacher-Sigma STDE) via
    PirateTrunk.stde_forward_and_adjoint_multihead (10x+ faster than Python autograd loops).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import (
    PirateTrunk,
    build_branch_and_trunk,
    unpack_branch_output,
    unpack_multihead_branch_output,
)
from src.physics_b5_multichannel import B5MultiChannelDomain, b5_sigma_np, normalize_params_b5
from src.physics_nd import CoupledChainDomain, build_sigma_nd_torch


def channel_residual_tilde(
    eps: torch.Tensor,
    chi_k: torch.Tensor,
    grad_chi_k: torch.Tensor,
    tr_d_hess_chi_k: torch.Tensor,
    f_drift: torch.Tensor,
    d_sig: torch.Tensor,
    w_t_k: torch.Tensor,
    grad_w_k: torch.Tensor,
    tr_d_hess_w_k: torch.Tensor,
) -> torch.Tensor:
    """Exact singularity-free per-channel viscous HJB operator R_tilde_k[W_k]."""
    d_grad_w = grad_w_k @ d_sig.T
    r_hjb_w = (
        w_t_k
        - torch.sum(f_drift * grad_w_k, dim=-1, keepdim=True)
        - 0.5 * eps * tr_d_hess_w_k
        + 0.5 * torch.sum(grad_w_k * d_grad_w, dim=-1, keepdim=True)
    )
    drift_diff = f_drift - d_grad_w
    cross_term = eps * torch.sum(drift_diff * grad_chi_k, dim=-1, keepdim=True)
    lap_chi_term = 0.5 * eps * eps * tr_d_hess_chi_k
    return chi_k * r_hjb_w + cross_term + lap_chi_term


def combine_channel_residuals(
    w_list: list[torch.Tensor],
    chi_list: list[torch.Tensor],
    r_tilde_list: list[torch.Tensor],
    eps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact mixture V_hat, physical exit-face responsibilities gamma_k, and composite R_HJB[V_hat]."""
    w_st = torch.stack(w_list, dim=-1)      # (N, 1, K)
    chi_st = torch.stack(chi_list, dim=-1)  # (N, 1, K)
    rt_st = torch.stack(r_tilde_list, dim=-1)

    log_e = -w_st / eps.unsqueeze(-1)
    shift = torch.max(log_e, dim=-1, keepdim=True).values
    e_sh = torch.exp(log_e - shift)
    denom = torch.clamp(torch.sum(chi_st * e_sh, dim=-1, keepdim=True), min=1e-30)

    v_hat = torch.clamp(-eps * (shift.squeeze(-1) + torch.log(denom.squeeze(-1))), min=0.0)
    gamma = (chi_st * e_sh) / denom
    w_mix = e_sh / denom
    r_comp = torch.sum(w_mix * rt_st, dim=-1)
    return v_hat, gamma.squeeze(1), r_comp


def _slab_partition_and_dist(
    s: torch.Tensor, b_th: torch.Tensor, d: int
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Linear partition chi_+- = (b_th +- s)/(2 b_th) and face distances d_+- = b_th -+ s on B4 slab."""
    del d
    d_pos = torch.clamp(b_th - s, min=0.0)
    d_neg = torch.clamp(b_th + s, min=0.0)
    inv_2b = 1.0 / (2.0 * torch.clamp(b_th, min=1e-4))
    chi_pos = torch.clamp((b_th + s) * inv_2b, 0.0, 1.0)
    chi_neg = 1.0 - chi_pos
    zeros = torch.zeros_like(s)
    return [d_pos, d_neg], [chi_pos, chi_neg], [inv_2b, -inv_2b], [zeros, zeros]


def _corner_partition_and_dist(
    s1: torch.Tensor, s2: torch.Tensor, b_th: torch.Tensor, power: int = 1
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Smooth partition of unity chi_1, chi_2 on two-face corner domain {s1 < b_th, s2 < b_th}."""
    d1 = torch.clamp(b_th - s1, min=0.0)
    d2 = torch.clamp(b_th - s2, min=0.0)
    if power == 1:
        raw_sum = d1 + d2
        den = torch.clamp(raw_sum, min=1e-8)
        chi1 = torch.where(raw_sum >= 1e-8, d2 / den, torch.full_like(d2, 0.5))
        chi2 = 1.0 - chi1
        return [d1, d2], [chi1, chi2]
    d1p, d2p = d1 * d1, d2 * d2
    den = torch.clamp(d1p + d2p, min=1e-12)
    return [d1, d2], [d2p / den, d1p / den]


def _norm_slab_params_z2(xi: torch.Tensor, dom: CoupledChainDomain) -> torch.Tensor:
    """Domain-matched parameter normalization preserving exact Z_2 symmetry under delta -> -delta."""
    k0, k1 = dom.kappa_range
    d_max = max(abs(dom.delta_range[0]), abs(dom.delta_range[1]), 1e-4)
    e0, e1 = math.log(dom.eps_range[0]), math.log(dom.eps_range[1])
    b0, b1 = dom.b_th_range
    kn = 2.0 * (xi[:, 0:1] - k0) / max(k1 - k0, 1e-6) - 1.0
    dn = xi[:, 1:2] / d_max
    en = 2.0 * (torch.log(torch.clamp(xi[:, 2:3], min=1e-6)) - e0) / max(e1 - e0, 1e-6) - 1.0
    bn = 2.0 * (xi[:, 3:4] - b0) / max(b1 - b0, 1e-6) - 1.0
    return torch.cat([kn, dn, en, bn], dim=-1)


def _localized_slope_and_derivs(
    d_k: torch.Tensor,
    b_th: torch.Tensor,
    t_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Localized face slope s0(d_k, t) = a(t) * d_k * exp(-1.5 (d_k/b_th)^2) and (ds0/dd, d2s0/dd2, ds0/dt)."""
    damp = 1.0 + 0.35 * t_s
    denom = t_s * damp
    a_val = 0.5 / denom
    a_t = -0.5 * (1.0 + 0.70 * t_s) / (denom * denom)
    r = d_k / b_th
    e = torch.exp(-1.5 * r * r)
    s0 = a_val * d_k * e
    ds0_dd = a_val * e * (1.0 - 3.0 * r * r)
    d2s0_dd2 = a_val * e * (-9.0 * r + 9.0 * r * r * r) / b_th
    ds0_dt = a_t * d_k * e
    return s0, ds0_dd, d2s0_dd2, ds0_dt


class ChannelResolvedSlabOperator(nn.Module):
    """Z_2-equivariant Channel-Resolved LD-PI-DeepONet-CR for two-sided slabs (B4 & Bistable B4).

    One shared network predicts W_+(x, t; kappa, delta); symmetry defines
        W_-(x, t; kappa, delta) := W_+(-x, t; kappa, -delta).
    Guarantees:
      - Hard absorbing BC V_hat = 0 on both s = +b_th and s = -b_th.
      - Exact 50/50 exit-face branching at delta = 0, x = 0.
      - Zero-rollout Mode A exit-face probabilities gamma_+(x, t), gamma_-(x, t).
    """

    def __init__(
        self,
        domain: CoupledChainDomain,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        pirate_rff_sigma: float = 0.50,
        pirate_n_lin: int = 44,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.d = domain.d
        self.latent_dim_r = latent_dim_r
        b_hidden = branch_hidden_dims or [83, 83, 83]
        t_hidden = trunk_hidden_dims or [76, 76, 76]
        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim=4,
            trunk_in_dim=self.d + 7,
            branch_hidden_dims=b_hidden,
            trunk_hidden_dims=t_hidden,
            latent_dim_r=latent_dim_r,
            activation="tanh",
            use_gated_mlp=True,
            n_heads=1,
            use_pirate_trunk=True,
            pirate_rff_sigma=pirate_rff_sigma,
            pirate_n_lin=pirate_n_lin,
            macro_offset=self.d,
        )
        self.register_buffer("sigma_mat", build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr))

    def _build_z_and_zt(
        self, x: torch.Tensor, t: torch.Tensor, xi: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_sqd = 1.0 / math.sqrt(self.d)
        s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
        x_perp = x - s * inv_sqd
        r_perp2 = torch.sum(x_perp * x_perp, dim=-1, keepdim=True)
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        b_th = torch.clamp(xi[:, 3:4], min=1e-4)
        inv_b = 1.0 / b_th
        inv_b2 = inv_b * inv_b
        inv_sq_eps = 1.0 / torch.sqrt(eps)
        t_s = torch.clamp(t, min=1e-4)
        c_rp = 4.0 / max(8.0, float(self.d))
        d_pos = b_th - s  # affine in x inside D so gradients are smooth everywhere
        z = torch.cat(
            [
                x * inv_b,
                0.5 * d_pos * inv_b,
                0.25 * d_pos * inv_sq_eps,
                c_rp * r_perp2 * inv_b2,
                t_s / self.domain.t_max,
                (torch.log(t_s) + 0.5) / 1.5,
                self.domain.t_min / t_s,
                s * inv_b,
            ],
            dim=-1,
        )
        zt = torch.cat(
            [
                torch.zeros(len(x), self.d + 3, device=x.device, dtype=x.dtype),
                torch.full_like(t_s, 1.0 / self.domain.t_max),
                1.0 / (1.5 * t_s),
                -self.domain.t_min / (t_s * t_s),
                torch.zeros_like(t_s),
            ],
            dim=-1,
        )
        return z, zt, s, x_perp, d_pos, inv_b, inv_b2, inv_sq_eps

    def _eval_w_plus(self, xi_f: torch.Tensor, x_f: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(_norm_slab_params_z2(xi_f, self.domain))
        w_br, b0, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        z, _, _, _, d_pos, _, _, _ = self._build_z_and_zt(x_f, t, xi_f)
        tau = self.trunk(z, c_u=c_u, c_v=c_v)
        g = torch.sum(w_br * tau, dim=-1, keepdim=True) + b0
        b_th = torch.clamp(xi_f[:, 3:4], min=1e-4)
        t_s = torch.clamp(t, min=1e-4)
        d_cl = torch.clamp(d_pos, min=0.0)
        s0, _, _, _ = _localized_slope_and_derivs(d_cl, b_th, t_s)
        return d_cl * F.softplus(g + s0)

    def forward_jet_w_plus(
        self,
        xi_f: torch.Tensor,
        x_f: torch.Tensor,
        t: torch.Tensor,
        trace_mode: str = "exact",
        n_probes: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Analytical (W_+, dW_+/dt, grad_x W_+, tr(D_Sigma Hess W_+)) without Python autograd loops."""
        assert isinstance(self.trunk, PirateTrunk)
        d = self.d
        n_pts = len(x_f)
        inv_sqd = 1.0 / math.sqrt(d)
        c_rp = 4.0 / max(8.0, float(d))
        b_th = torch.clamp(xi_f[:, 3:4], min=1e-4)
        t_s = torch.clamp(t, min=1e-4)
        z, zt, s, x_perp, d_pos, inv_b, inv_b2, inv_sq_eps = self._build_z_and_zt(x_f, t_s, xi_f)
        d_cl = torch.clamp(d_pos, min=0.0)

        sig = self.sigma_mat.to(device=x_f.device, dtype=x_f.dtype)
        if trace_mode == "exact":
            v_probes = sig.t().unsqueeze(0).expand(n_pts, d, d)
        else:
            z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x_f.device, dtype=x_f.dtype) * 2.0 - 1.0
            v_probes = torch.matmul(z_rad, sig.t())

        k_p = v_probes.shape[1]
        u1_dot_v = torch.sum(v_probes, dim=-1, keepdim=True) * inv_sqd  # (N, K, 1)
        v_norm2 = torch.sum(v_probes * v_probes, dim=-1, keepdim=True)
        xp_dot_v = torch.sum(v_probes * x_perp.unsqueeze(1), dim=-1, keepdim=True)
        ib, ib2, isq = inv_b.unsqueeze(1), inv_b2.unsqueeze(1), inv_sq_eps.unsqueeze(1)
        zr3 = torch.zeros(n_pts, k_p, 3, device=x_f.device, dtype=x_f.dtype)

        dv_z = torch.cat(
            [
                v_probes * ib,
                -0.5 * u1_dot_v * ib,
                -0.25 * u1_dot_v * isq,
                (2.0 * c_rp) * xp_dot_v * ib2,
                zr3,
                u1_dot_v * ib,
            ],
            dim=-1,
        )
        dv2_z = torch.cat(
            [
                torch.zeros(n_pts, k_p, d + 2, device=x_f.device, dtype=x_f.dtype),
                (2.0 * c_rp) * (v_norm2 - u1_dot_v * u1_dot_v) * ib2,
                zr3,
                torch.zeros_like(u1_dot_v),
            ],
            dim=-1,
        )

        b_out = self.branch(_norm_slab_params_z2(xi_f, self.domain))
        w_br, b0, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        h, d1_m, d2_m, grad_z_m, ht = self.trunk.stde_forward_and_adjoint_multihead(
            z, dv_z, dv2_z, zt, w_br.unsqueeze(1), c_u=c_u, c_v=c_v
        )
        g = torch.sum(w_br * h, dim=-1, keepdim=True) + b0
        gt = torch.sum(w_br * ht, dim=-1, keepdim=True)
        d1_g = d1_m.squeeze(-1)  # (N, K)
        d2_g = d2_m.squeeze(-1)  # (N, K)
        gz = grad_z_m.squeeze(1)  # (N, d+7)

        # Analytical chain rule grad_x g from grad_z g
        gz_x = gz[:, :d]
        gz_d1 = gz[:, d : d + 1]
        gz_d2 = gz[:, d + 1 : d + 2]
        gz_rp = gz[:, d + 2 : d + 3]
        gz_s = gz[:, d + 6 : d + 7]
        c_u1 = (gz_s * inv_b - 0.5 * gz_d1 * inv_b - 0.25 * gz_d2 * inv_sq_eps) * inv_sqd
        grad_x_g = gz_x * inv_b + c_u1 + (2.0 * c_rp * gz_rp * inv_b2) * x_perp

        # Product/chain rule on W_+ = d_pos * softplus(g + s0(d_pos, t))
        s0, ds0_dd, d2s0_dd2, ds0_dt = _localized_slope_and_derivs(d_cl, b_th, t_s)
        u = g + s0
        phi = F.softplus(u)
        sig_u = torch.sigmoid(u)
        phi_pp = sig_u * (1.0 - sig_u)

        w_pos = d_cl * phi
        wt = d_cl * sig_u * (gt + ds0_dt)
        grad_d = -inv_sqd  # scalar coefficient on ones(d)
        grad_u = grad_x_g + ds0_dd * grad_d
        grad_w = phi * grad_d + (d_cl * sig_u) * grad_u

        dd_v = -u1_dot_v.squeeze(-1)  # (N, K) directional deriv of d_pos
        d1_u = d1_g + ds0_dd * dd_v
        d2_u = d2_g + d2s0_dd2 * (dd_v * dd_v)
        d2_w = 2.0 * dd_v * sig_u * d1_u + d_cl * (phi_pp * (d1_u * d1_u) + sig_u * d2_u)
        tr_w = torch.sum(d2_w, dim=-1, keepdim=True) if trace_mode == "exact" else torch.mean(d2_w, dim=-1, keepdim=True)
        return w_pos, wt, grad_w, tr_w

    def forward_channels(
        self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (V_hat, W_pos, W_neg, gamma_pos) with exact Z_2 equivariance."""
        inv_sqd = 1.0 / math.sqrt(self.d)
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        b_th = torch.clamp(xi[:, 3:4], min=1e-4)
        s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
        _, chi_list, _, _ = _slab_partition_and_dist(s, b_th, self.d)

        wp = self._eval_w_plus(xi, x, t)
        xi_neg = xi.clone()
        xi_neg[:, 1] = -xi[:, 1]
        wm = self._eval_w_plus(xi_neg, -x, t)

        log_ep, log_em = -wp / eps, -wm / eps
        shift = torch.maximum(log_ep, log_em)
        ep = chi_list[0] * torch.exp(log_ep - shift)
        em = chi_list[1] * torch.exp(log_em - shift)
        denom = torch.clamp(ep + em, min=1e-30)
        v_hat = torch.clamp(-eps * (shift + torch.log(denom)), min=0.0)
        return v_hat, wp, wm, ep / denom


class ChannelResolvedB5Operator(nn.Module):
    """Channel-Resolved LD-PI-DeepONet-CR for B5 (non-reducible two-face domain).

    Outputs both face potentials W_1, W_2 using raw coordinates x (NO macro-RFF zeroing!)
    plus face distances d_1 = b_th - s_1, d_2 = b_th - s_2.
    """

    def __init__(
        self,
        domain: B5MultiChannelDomain,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        n_faces: int = 2,
        pirate_rff_sigma: float = 0.35,
        pirate_n_lin: int = 44,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.d = domain.d
        self.half = self.d // 2
        self.n_faces = n_faces
        self.latent_dim_r = latent_dim_r
        b_hidden = branch_hidden_dims or [84, 84, 84]
        t_hidden = trunk_hidden_dims or [76, 76, 76]
        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim=4,
            trunk_in_dim=self.d + 7,
            branch_hidden_dims=b_hidden,
            trunk_hidden_dims=t_hidden,
            latent_dim_r=latent_dim_r,
            activation="tanh",
            use_gated_mlp=True,
            n_heads=n_faces,
            use_pirate_trunk=True,
            pirate_rff_sigma=pirate_rff_sigma,
            pirate_n_lin=pirate_n_lin,
            macro_offset=0,  # CRITICAL: keep microscopic RFF active on non-reducible B5!
        )
        self.register_buffer("sigma_mat", torch.tensor(b5_sigma_np(domain.d, domain.rho_corr), dtype=torch.float32))

    def _build_z_and_zt(
        self, x: torch.Tensor, t: torch.Tensor, xi: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_sqh = 1.0 / math.sqrt(self.half)
        s1 = torch.sum(x[:, : self.half], dim=-1, keepdim=True) * inv_sqh
        s2 = torch.sum(x[:, self.half :], dim=-1, keepdim=True) * inv_sqh
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        b_th = torch.clamp(xi[:, 3:4], min=1e-4)
        inv_b = 1.0 / b_th
        inv_sq_eps = 1.0 / torch.sqrt(eps)
        d1 = torch.clamp(b_th - s1, min=0.0)
        d2 = torch.clamp(b_th - s2, min=0.0)
        t_s = torch.clamp(t, min=1e-4)
        z = torch.cat(
            [
                x * inv_b,
                d1 * inv_b,
                d2 * inv_b,
                0.25 * d1 * inv_sq_eps,
                0.25 * d2 * inv_sq_eps,
                t_s / self.domain.t_max,
                (torch.log(t_s) + 0.5) / 1.5,
                self.domain.t_min / t_s,
            ],
            dim=-1,
        )
        zt = torch.cat(
            [
                torch.zeros(len(x), self.d + 4, device=x.device, dtype=x.dtype),
                torch.full_like(t_s, 1.0 / self.domain.t_max),
                1.0 / (1.5 * t_s),
                -self.domain.t_min / (t_s * t_s),
            ],
            dim=-1,
        )
        return z, zt, d1, d2, b_th, inv_b, inv_sq_eps

    def forward_faces(
        self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (V_hat, W_1, W_2, gamma_1) on B5."""
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        b_out = self.branch(normalize_params_b5(xi, self.domain))
        w_read, bias_m, _, c_u, c_v = unpack_multihead_branch_output(b_out, self.latent_dim_r, 2, True, self.trunk)
        z, _, d1, d2, b_th, _, _ = self._build_z_and_zt(x, t, xi)
        tau = self.trunk(z, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, tau) + bias_m
        t_s = torch.clamp(t, min=1e-4)
        s0_1, _, _, _ = _localized_slope_and_derivs(d1, b_th, t_s)
        s0_2, _, _, _ = _localized_slope_and_derivs(d2, b_th, t_s)
        w1 = d1 * F.softplus(g_m[:, 0:1] + s0_1)
        w2 = d2 * F.softplus(g_m[:, 1:2] + s0_2)

        raw_sum = d1 + d2
        den = torch.clamp(raw_sum, min=1e-8)
        chi1 = torch.where(raw_sum >= 1e-8, d2 / den, torch.full_like(d2, 0.5))
        chi2 = 1.0 - chi1
        log_e1, log_e2 = -w1 / eps, -w2 / eps
        shift = torch.maximum(log_e1, log_e2)
        e1 = chi1 * torch.exp(log_e1 - shift)
        e2 = chi2 * torch.exp(log_e2 - shift)
        s_den = torch.clamp(e1 + e2, min=1e-30)
        v_hat = torch.clamp(-eps * (shift + torch.log(s_den)), min=0.0)
        return v_hat, w1, w2, e1 / s_den

    def forward_jet_faces(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        trace_mode: str = "exact",
        n_probes: int = 8,
    ) -> dict[str, torch.Tensor | None]:
        """Analytical (V_hat, W_1, W_2, dW/dt, grad_x W, tr/split_tr) for B5 without Python autograd loops."""
        assert isinstance(self.trunk, PirateTrunk)
        d, half = self.d, self.half
        n_pts = len(x)
        inv_sqh = 1.0 / math.sqrt(half)
        t_s = torch.clamp(t, min=1e-4)
        z, zt, d1, d2, b_th, inv_b, inv_sq_eps = self._build_z_and_zt(x, t_s, xi)

        sig = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        if trace_mode == "exact":
            v_probes = sig.t().unsqueeze(0).expand(n_pts, d, d)
        else:
            z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
            v_probes = torch.matmul(z_rad, sig.t())
        k_p = v_probes.shape[1]

        u1_v = torch.sum(v_probes[:, :, :half], dim=-1, keepdim=True) * inv_sqh
        u2_v = torch.sum(v_probes[:, :, half:], dim=-1, keepdim=True) * inv_sqh
        ib, isq = inv_b.unsqueeze(1), inv_sq_eps.unsqueeze(1)
        zr3 = torch.zeros(n_pts, k_p, 3, device=x.device, dtype=x.dtype)
        dv_z = torch.cat([v_probes * ib, -u1_v * ib, -u2_v * ib, -0.25 * u1_v * isq, -0.25 * u2_v * isq, zr3], dim=-1)
        dv2_z = torch.zeros_like(dv_z)

        b_out = self.branch(normalize_params_b5(xi, self.domain))
        w_read, bias_m, _, c_u, c_v = unpack_multihead_branch_output(b_out, self.latent_dim_r, 2, True, self.trunk)
        h, d1_m, d2_m, grad_z_m, ht = self.trunk.stde_forward_and_adjoint_multihead(
            z, dv_z, dv2_z, zt, w_read, c_u=c_u, c_v=c_v
        )
        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        gt_m = torch.einsum("nmr,nr->nm", w_read, ht)

        def _grad_x_from_gz(gz: torch.Tensor) -> torch.Tensor:
            out_g = gz[:, :d] * inv_b
            c1 = -(gz[:, d : d + 1] * inv_b + 0.25 * gz[:, d + 2 : d + 3] * inv_sq_eps) * inv_sqh
            c2 = -(gz[:, d + 1 : d + 2] * inv_b + 0.25 * gz[:, d + 3 : d + 4] * inv_sq_eps) * inv_sqh
            out_g = out_g.clone()
            out_g[:, :half] = out_g[:, :half] + c1
            out_g[:, half:] = out_g[:, half:] + c2
            return out_g

        def _face_ops(m_idx: int, d_k: torch.Tensor, u_v: torch.Tensor, is_first: bool):
            s0, ds0_dd, d2s0_dd2, ds0_dt = _localized_slope_and_derivs(d_k, b_th, t_s)
            u = g_m[:, m_idx : m_idx + 1] + s0
            phi = F.softplus(u)
            su = torch.sigmoid(u)
            pp = su * (1.0 - su)
            w_k = d_k * phi
            wt_k = d_k * su * (gt_m[:, m_idx : m_idx + 1] + ds0_dt)
            gx_g = _grad_x_from_gz(grad_z_m[:, m_idx, :])
            # d_k = b_th - s_k => grad d_k = -u_k
            grad_w = gx_g * (d_k * su)
            grad_w = grad_w.clone()
            sl = slice(None, half) if is_first else slice(half, None)
            grad_w[:, sl] = grad_w[:, sl] - inv_sqh * (phi + d_k * su * ds0_dd)
            dd_v = -u_v.squeeze(-1)  # (N, K)
            d1_u = d1_m[:, :, m_idx] + ds0_dd * dd_v
            d2_u = d2_m[:, :, m_idx] + d2s0_dd2 * (dd_v * dd_v)
            d2_w = 2.0 * dd_v * su * d1_u + d_k * (pp * (d1_u * d1_u) + su * d2_u)
            if trace_mode == "exact":
                return w_k, wt_k, grad_w, torch.sum(d2_w, dim=-1, keepdim=True), None, None
            hp = k_p // 2
            ta = torch.mean(d2_w[:, :hp], dim=-1, keepdim=True)
            tb = torch.mean(d2_w[:, hp:], dim=-1, keepdim=True)
            return w_k, wt_k, grad_w, 0.5 * (ta + tb), ta, tb

        w1, wt1, gw1, tr1, ta1, tb1 = _face_ops(0, d1, u1_v, True)
        w2, wt2, gw2, tr2, ta2, tb2 = _face_ops(1, d2, u2_v, False)
        eps = torch.clamp(xi[:, 2:3], min=1e-6)
        raw_sum = d1 + d2
        den = torch.clamp(raw_sum, min=1e-8)
        chi1 = torch.where(raw_sum >= 1e-8, d2 / den, torch.full_like(d2, 0.5))
        chi2 = 1.0 - chi1
        log_e1, log_e2 = -w1 / eps, -w2 / eps
        shift = torch.maximum(log_e1, log_e2)
        e1 = chi1 * torch.exp(log_e1 - shift)
        e2 = chi2 * torch.exp(log_e2 - shift)
        s_den = torch.clamp(e1 + e2, min=1e-30)
        v_hat = torch.clamp(-eps * (shift + torch.log(s_den)), min=0.0)
        return {
            "v_hat": v_hat, "w1": w1, "w2": w2,
            "wt1": wt1, "wt2": wt2, "gw1": gw1, "gw2": gw2,
            "tr1": tr1, "tr2": tr2, "ta1": ta1, "ta2": ta2, "tb1": tb1, "tb2": tb2,
            "chi1": chi1, "chi2": chi2, "d1": d1, "d2": d2, "gamma1": e1 / s_den,
        }
