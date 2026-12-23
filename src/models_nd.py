"""High-dimensional DeepONet architectures with O(1) Reverse-Adjoint + STDE Directional Jets."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import (
    GatedModMLP,
    MLP,
    PirateTrunk,
    build_branch_and_trunk,
    combine_lse_potentials,
    unpack_branch_output,
    unpack_multihead_branch_output,
)
from src.physics_nd import CoupledChainDomain, build_sigma_nd_torch, drift_nd_torch


def normalize_params_nd(xi: torch.Tensor) -> torch.Tensor:
    """Normalize 4D chain parameter vector [kappa, delta, eps, b_th] to O(1)."""
    kappa = (xi[:, 0:1] - 0.375) / 0.175
    delta = (xi[:, 1:2] - 0.110) / 0.110
    log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-2.46)) / 0.50
    b_th = (xi[:, 3:4] - 1.10) / 0.08
    return torch.cat([kappa, delta, log_eps, b_th], dim=-1)


def _slab_features_nd(
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    domain: CoupledChainDomain,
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
]:
    """Compute slab barrier psi, derivatives, trunk features z (N, d+7), and dz/dt."""
    d = domain.d
    inv_sqd = 1.0 / math.sqrt(d)
    eps = torch.clamp(xi[:, 2:3], min=1e-4)
    b_th = torch.clamp(xi[:, 3:4], min=1e-2)
    t_s = torch.clamp(t, min=1e-4)

    s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
    x_perp = x - s * inv_sqd
    r_perp2 = torch.sum(x_perp * x_perp, dim=-1, keepdim=True)

    psi = (b_th * b_th - s * s) / (2.0 * b_th)
    inv_b = 1.0 / b_th
    inv_b2 = inv_b * inv_b
    inv_sq_eps = 1.0 / torch.sqrt(eps)
    c_rp = 0.5 * (8.0 / float(max(8, d)))

    z = torch.cat(
        [
            x * inv_b,
            s * inv_b,
            psi * inv_b,
            0.25 * psi * inv_sq_eps,
            c_rp * r_perp2 * inv_b2,
            t_s / domain.t_max,
            (torch.log(t_s) + 0.5) / 1.5,
            0.20 / t_s,
        ],
        dim=-1,
    )
    zt = torch.cat(
        [
            torch.zeros(len(x), d + 4, device=x.device, dtype=x.dtype),
            torch.full_like(t_s, 1.0 / domain.t_max),
            1.0 / (1.5 * t_s),
            -0.20 / (t_s * t_s),
        ],
        dim=-1,
    )
    return s, x_perp, psi, b_th, inv_b, inv_b2, inv_sq_eps, z, zt


def _trunk_grad_x_from_grad_z(
    grad_z: torch.Tensor,
    s: torch.Tensor,
    x_perp: torch.Tensor,
    inv_b: torch.Tensor,
    inv_b2: torch.Tensor,
    inv_sq_eps: torch.Tensor,
    d: int,
) -> torch.Tensor:
    """Analytical chain rule mapping d(g)/dz (..., d+7) -> d(g)/dx (..., d)."""
    inv_sqd = 1.0 / math.sqrt(d)
    dc_rp = 8.0 / float(max(8, d))
    gz_x = grad_z[..., :d]
    gz_s = grad_z[..., d : d + 1]
    gz_psi1 = grad_z[..., d + 1 : d + 2]
    gz_psi2 = grad_z[..., d + 2 : d + 3]
    gz_rp = grad_z[..., d + 3 : d + 4]

    if grad_z.ndim == 3:
        s = s.unsqueeze(1)
        x_perp = x_perp.unsqueeze(1)
        inv_b = inv_b.unsqueeze(1)
        inv_b2 = inv_b2.unsqueeze(1)
        inv_sq_eps = inv_sq_eps.unsqueeze(1)

    coeff_u1 = gz_s * inv_b - s * (gz_psi1 * inv_b2 + 0.25 * inv_sq_eps * gz_psi2 * inv_b)
    return gz_x * inv_b + (coeff_u1 * inv_sqd) + (dc_rp * gz_rp * inv_b2) * x_perp


def _trunk_directional_inputs(
    v: torch.Tensor,
    s: torch.Tensor,
    x_perp: torch.Tensor,
    inv_b: torch.Tensor,
    inv_b2: torch.Tensor,
    inv_sq_eps: torch.Tensor,
    d: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 1st & 2nd directional derivatives of psi and features z along v (N, K, d)."""
    n_pts, k_probes, _ = v.shape
    inv_sqd = 1.0 / math.sqrt(d)
    dc_rp = 8.0 / float(max(8, d))

    u1_dot_v = torch.sum(v, dim=-1, keepdim=True) * inv_sqd  # (N, K, 1)
    v_norm2 = torch.sum(v * v, dim=-1, keepdim=True)
    xp_dot_v = torch.sum(v * x_perp.unsqueeze(1), dim=-1, keepdim=True)

    s_b = s.unsqueeze(1)
    ib = inv_b.unsqueeze(1)
    ib2 = inv_b2.unsqueeze(1)
    isq = inv_sq_eps.unsqueeze(1)

    d_psi = -s_b * ib * u1_dot_v  # (N, K, 1)
    d2_psi = -ib * (u1_dot_v * u1_dot_v)  # (N, K, 1)

    zr1 = torch.zeros_like(u1_dot_v)
    zr3 = torch.zeros(n_pts, k_probes, 3, device=v.device, dtype=v.dtype)

    dv_z = torch.cat(
        [
            v * ib,
            u1_dot_v * ib,
            d_psi * ib,
            0.25 * d_psi * isq,
            dc_rp * xp_dot_v * inv_b2.unsqueeze(1),
            zr3,
        ],
        dim=-1,
    )
    dv2_z = torch.cat(
        [
            torch.zeros(n_pts, k_probes, d, device=v.device, dtype=v.dtype),
            zr1,
            d2_psi * ib,
            0.25 * d2_psi * isq,
            dc_rp * (v_norm2 - u1_dot_v * u1_dot_v) * ib2,
            zr3,
        ],
        dim=-1,
    )
    return d_psi.squeeze(-1), d2_psi.squeeze(-1), dv_z, dv2_z, u1_dot_v, v_norm2


def _trunk_stde_forward_and_adjoint(
    trunk: MLP | GatedModMLP | PirateTrunk,
    z: torch.Tensor,
    dv_z: torch.Tensor,
    dv2_z: torch.Tensor,
    zt: torch.Tensor,
    b_vec: torch.Tensor,
    c_u: torch.Tensor | None = None,
    c_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propagate (z, t-jet, K directional 2nd-order jets) + O(1) reverse adjoint for grad_z.

    Supports standard MLP, GatedModMLP, and PirateTrunk.
    Returns (h, d1_g, d2_g, grad_z_g, ht_vec).
    """
    if isinstance(trunk, PirateTrunk):
        return trunk.stde_forward_and_adjoint(z, dv_z, dv2_z, zt, b_vec, c_u=c_u, c_v=c_v)
    if trunk.activation_name != "tanh":
        raise NotImplementedError("Analytical STDE jet requires 'tanh' trunk activation.")
    n_pts, k_probes, in_dim = dv_z.shape

    if isinstance(trunk, GatedModMLP):
        dv1_flat = dv_z.reshape(n_pts * k_probes, in_dim)
        dv2_flat = dv2_z.reshape(n_pts * k_probes, in_dim)

        def _gate_in(lin: nn.Linear, shift: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            pre = lin(z) if shift is None else lin(z) + shift
            a = torch.tanh(pre)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            zv1 = F.linear(dv1_flat, lin.weight)
            zv2 = F.linear(dv2_flat, lin.weight)
            zvt = F.linear(zt, lin.weight)
            s1k = s1.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2k = s2.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            return a, s1k * zv1, s2k * (zv1 * zv1) + s1k * zv2, s1 * zvt, s1

        h, hv1, hv2, ht, s1_0 = _gate_in(trunk.lin0, None)
        u, uv1, uv2, ut, s1_u = _gate_in(trunk.lin_u, c_u)
        v, vv1, vv2, vt, s1_v = _gate_in(trunk.lin_v, c_v)

        d0, d1, d2, dt = v - u, vv1 - uv1, vv2 - uv2, vt - ut
        d0k = d0.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
        a_cache: list[tuple[torch.Tensor, torch.Tensor]] = []

        for lin in trunk.hidden_linears:
            zh = lin(h)
            zhv1 = F.linear(hv1, lin.weight)
            zhv2 = F.linear(hv2, lin.weight)
            zht = F.linear(ht, lin.weight)
            a = torch.tanh(zh)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            a_cache.append((a, s1))
            ak = a.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s1k = s1.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2k = s2.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            av1 = s1k * zhv1
            av2 = s2k * (zhv1 * zhv1) + s1k * zhv2
            at = s1 * zht

            h = u + a * d0
            hv1 = uv1 + av1 * d0k + ak * d1
            hv2 = uv2 + av2 * d0k + 2.0 * av1 * d1 + ak * d2
            ht = ut + at * d0 + a * dt

        out = trunk.lin_out(h)
        hv1_k = F.linear(hv1, trunk.lin_out.weight).view(n_pts, k_probes, -1)
        hv2_k = F.linear(hv2, trunk.lin_out.weight).view(n_pts, k_probes, -1)
        ht_out = F.linear(ht, trunk.lin_out.weight)

        h_adj = F.linear(b_vec, trunk.lin_out.weight.t())
        u_adj = torch.zeros_like(h_adj)
        v_adj = torch.zeros_like(h_adj)
        for idx_l in range(len(trunk.hidden_linears) - 1, -1, -1):
            a_l, s1_l = a_cache[idx_l]
            u_adj = u_adj + h_adj * (1.0 - a_l)
            v_adj = v_adj + h_adj * a_l
            z_adj = (h_adj * d0) * s1_l
            h_adj = F.linear(z_adj, trunk.hidden_linears[idx_l].weight.t())

        grad_z = (
            F.linear(h_adj * s1_0, trunk.lin0.weight.t())
            + F.linear(u_adj * s1_u, trunk.lin_u.weight.t())
            + F.linear(v_adj * s1_v, trunk.lin_v.weight.t())
        )
        d1_g = torch.sum(b_vec.unsqueeze(1) * hv1_k, dim=-1)
        d2_g = torch.sum(b_vec.unsqueeze(1) * hv2_k, dim=-1)
        return out, d1_g, d2_g, grad_z, ht_out

    h = z
    hv1 = dv_z.reshape(n_pts * k_probes, in_dim)
    hv2 = dv2_z.reshape(n_pts * k_probes, in_dim)
    ht = zt

    s1_cache: list[torch.Tensor] = []
    n_layers = len(trunk.linears)
    for i, lin in enumerate(trunk.linears):
        zh = lin(h)
        zhv1 = F.linear(hv1, lin.weight)
        zhv2 = F.linear(hv2, lin.weight)
        zht = F.linear(ht, lin.weight)
        if i < n_layers - 1:
            a = torch.tanh(zh)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            s1_cache.append(s1)
            s1k = s1.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2k = s2.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            h = a
            hv1 = s1k * zhv1
            hv2 = s2k * (zhv1 * zhv1) + s1k * zhv2
            ht = s1 * zht
        else:
            h, hv1, hv2, ht = zh, zhv1, zhv2, zht

    hv1_k = hv1.view(n_pts, k_probes, -1)
    hv2_k = hv2.view(n_pts, k_probes, -1)

    # Reverse adjoint wrt z for <b_vec, h>: O(1) passes independent of d
    g_adj = b_vec
    for i in range(n_layers - 1, 0, -1):
        g_adj = F.linear(g_adj, trunk.linears[i].weight.t()) * s1_cache[i - 1]
    grad_z = F.linear(g_adj, trunk.linears[0].weight.t())

    d1_g = torch.sum(b_vec.unsqueeze(1) * hv1_k, dim=-1)
    d2_g = torch.sum(b_vec.unsqueeze(1) * hv2_k, dim=-1)
    return h, d1_g, d2_g, grad_z, ht


def _trunk_grad_forward_and_adjoint(
    trunk: MLP | GatedModMLP | PirateTrunk,
    z: torch.Tensor,
    b_vec: torch.Tensor,
    c_u: torch.Tensor | None = None,
    c_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast O(1) reverse adjoint returning (h, grad_z) without 2nd-order probe propagation."""
    if isinstance(trunk, PirateTrunk):
        return trunk.grad_forward_and_adjoint(z, b_vec, c_u=c_u, c_v=c_v)
    if trunk.activation_name != "tanh":
        raise NotImplementedError("Analytical gradient requires 'tanh' trunk activation.")
    if isinstance(trunk, GatedModMLP):
        h = torch.tanh(trunk.lin0(z))
        s1_0 = 1.0 - h * h
        zu = trunk.lin_u(z) if c_u is None else trunk.lin_u(z) + c_u
        zv = trunk.lin_v(z) if c_v is None else trunk.lin_v(z) + c_v
        u = torch.tanh(zu)
        v = torch.tanh(zv)
        s1_u, s1_v = 1.0 - u * u, 1.0 - v * v
        d0 = v - u
        a_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for lin in trunk.hidden_linears:
            a = torch.tanh(lin(h))
            a_cache.append((a, 1.0 - a * a))
            h = u + a * d0
        out = trunk.lin_out(h)
        h_adj = F.linear(b_vec, trunk.lin_out.weight.t())
        u_adj = torch.zeros_like(h_adj)
        v_adj = torch.zeros_like(h_adj)
        for idx_l in range(len(trunk.hidden_linears) - 1, -1, -1):
            a_l, s1_l = a_cache[idx_l]
            u_adj = u_adj + h_adj * (1.0 - a_l)
            v_adj = v_adj + h_adj * a_l
            h_adj = F.linear((h_adj * d0) * s1_l, trunk.hidden_linears[idx_l].weight.t())
        grad_z = (
            F.linear(h_adj * s1_0, trunk.lin0.weight.t())
            + F.linear(u_adj * s1_u, trunk.lin_u.weight.t())
            + F.linear(v_adj * s1_v, trunk.lin_v.weight.t())
        )
        return out, grad_z

    h = z
    s1_cache: list[torch.Tensor] = []
    n_layers = len(trunk.linears)
    for i, lin in enumerate(trunk.linears):
        zh = lin(h)
        if i < n_layers - 1:
            a = torch.tanh(zh)
            s1_cache.append(1.0 - a * a)
            h = a
        else:
            h = zh
    g_adj = b_vec
    for i in range(n_layers - 1, 0, -1):
        g_adj = F.linear(g_adj, trunk.linears[i].weight.t()) * s1_cache[i - 1]
    grad_z = F.linear(g_adj, trunk.linears[0].weight.t())
    return h, grad_z


def _unpack_nd_multihead(
    b_out: torch.Tensor,
    latent_dim_r: int,
    n_heads: int,
    trunk: GatedModMLP | PirateTrunk,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared-core + saddle-residual multi-head readout with bounded Eyring-Langer prefactor."""
    n_pts = len(b_out)
    w = trunk.hidden_width
    raw_bv = b_out[:, :latent_dim_r]
    bias_m = b_out[:, latent_dim_r : latent_dim_r + n_heads]
    raw_pi = b_out[:, latent_dim_r + n_heads : latent_dim_r + 2 * n_heads]
    log_pi = F.log_softmax(0.5 * torch.tanh(raw_pi), dim=-1)
    off = latent_dim_r + 2 * n_heads
    c_u = b_out[:, off : off + w]
    c_v = b_out[:, off + w : off + 2 * w]

    r_sh = (3 * latent_dim_r) // 4
    rem = latent_dim_r - r_sh
    w_read = torch.zeros(n_pts, n_heads, latent_dim_r, device=b_out.device, dtype=b_out.dtype)
    if rem >= n_heads and rem % n_heads == 0:
        r_hd = rem // n_heads
        w_read[:, :, :r_sh] = raw_bv[:, :r_sh].unsqueeze(1)
        for m in range(n_heads):
            s_idx = r_sh + m * r_hd
            e_idx = s_idx + r_hd
            w_read[:, m, s_idx:e_idx] = raw_bv[:, s_idx:e_idx]
    else:
        r_h = latent_dim_r // n_heads
        for m in range(n_heads):
            w_read[:, m, m * r_h : (m + 1) * r_h] = raw_bv[:, m * r_h : (m + 1) * r_h]
    return w_read, bias_m, log_pi, c_u, c_v


def _trunk_grad_forward_and_adjoint_multihead(
    trunk: GatedModMLP | PirateTrunk,
    z: torch.Tensor,
    w_read: torch.Tensor,
    c_u: torch.Tensor | None = None,
    c_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized O(1) reverse adjoint returning (out (N,r), grad_z_m (N,M,d+7)) for M heads."""
    if isinstance(trunk, PirateTrunk):
        return trunk.grad_forward_and_adjoint_multihead(z, w_read, c_u=c_u, c_v=c_v)
    h = torch.tanh(trunk.lin0(z))
    s1_0 = 1.0 - h * h
    zu = trunk.lin_u(z) if c_u is None else trunk.lin_u(z) + c_u
    zv = trunk.lin_v(z) if c_v is None else trunk.lin_v(z) + c_v
    u = torch.tanh(zu)
    v = torch.tanh(zv)
    s1_u, s1_v = 1.0 - u * u, 1.0 - v * v
    d0 = v - u
    a_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for lin in trunk.hidden_linears:
        a = torch.tanh(lin(h))
        a_cache.append((a, 1.0 - a * a))
        h = u + a * d0
    out = trunk.lin_out(h)

    h_adj = torch.matmul(w_read, trunk.lin_out.weight)
    u_adj = torch.zeros_like(h_adj)
    v_adj = torch.zeros_like(h_adj)
    d0_e = d0.unsqueeze(1)
    for idx_l in range(len(trunk.hidden_linears) - 1, -1, -1):
        a_l, s1_l = a_cache[idx_l]
        a_e, s1_e = a_l.unsqueeze(1), s1_l.unsqueeze(1)
        u_adj = u_adj + h_adj * (1.0 - a_e)
        v_adj = v_adj + h_adj * a_e
        h_adj = F.linear((h_adj * d0_e) * s1_e, trunk.hidden_linears[idx_l].weight.t())

    grad_z_m = (
        F.linear(h_adj * s1_0.unsqueeze(1), trunk.lin0.weight.t())
        + F.linear(u_adj * s1_u.unsqueeze(1), trunk.lin_u.weight.t())
        + F.linear(v_adj * s1_v.unsqueeze(1), trunk.lin_v.weight.t())
    )
    return out, grad_z_m


def _trunk_multihead_stde_forward_and_adjoint(
    trunk: GatedModMLP | PirateTrunk,
    z: torch.Tensor,
    dv_z: torch.Tensor,
    dv2_z: torch.Tensor,
    zt: torch.Tensor,
    w_read: torch.Tensor,
    c_u: torch.Tensor | None = None,
    c_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propagate 1 forward STDE pass + M vectorized reverse adjoints -> (out, d1_m, d2_m, grad_z_m, ht)."""
    if isinstance(trunk, PirateTrunk):
        return trunk.stde_forward_and_adjoint_multihead(z, dv_z, dv2_z, zt, w_read, c_u=c_u, c_v=c_v)
    n_pts, k_probes, in_dim = dv_z.shape
    dv1_flat = dv_z.reshape(n_pts * k_probes, in_dim)
    dv2_flat = dv2_z.reshape(n_pts * k_probes, in_dim)

    def _gate_in(lin: nn.Linear, shift: torch.Tensor | None):
        pre = lin(z) if shift is None else lin(z) + shift
        a = torch.tanh(pre)
        s1 = 1.0 - a * a
        s2 = -2.0 * a * s1
        zv1 = F.linear(dv1_flat, lin.weight)
        zv2 = F.linear(dv2_flat, lin.weight)
        zvt = F.linear(zt, lin.weight)
        s1k = s1.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
        s2k = s2.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
        return a, s1k * zv1, s2k * (zv1 * zv1) + s1k * zv2, s1 * zvt, s1

    h, hv1, hv2, ht, s1_0 = _gate_in(trunk.lin0, None)
    u, uv1, uv2, ut, s1_u = _gate_in(trunk.lin_u, c_u)
    v, vv1, vv2, vt, s1_v = _gate_in(trunk.lin_v, c_v)

    d0, d1, d2, dt = v - u, vv1 - uv1, vv2 - uv2, vt - ut
    d0k = d0.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
    a_cache: list[tuple[torch.Tensor, torch.Tensor]] = []

    for lin in trunk.hidden_linears:
        zh = lin(h)
        zhv1 = F.linear(hv1, lin.weight)
        zhv2 = F.linear(hv2, lin.weight)
        zht = F.linear(ht, lin.weight)
        a = torch.tanh(zh)
        s1 = 1.0 - a * a
        s2 = -2.0 * a * s1
        a_cache.append((a, s1))
        ak = a.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
        s1k = s1.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
        s2k = s2.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
        av1 = s1k * zhv1
        av2 = s2k * (zhv1 * zhv1) + s1k * zhv2
        at = s1 * zht

        h = u + a * d0
        hv1 = uv1 + av1 * d0k + ak * d1
        hv2 = uv2 + av2 * d0k + 2.0 * av1 * d1 + ak * d2
        ht = ut + at * d0 + a * dt

    out = trunk.lin_out(h)
    hv1_k = F.linear(hv1, trunk.lin_out.weight).view(n_pts, k_probes, -1)
    hv2_k = F.linear(hv2, trunk.lin_out.weight).view(n_pts, k_probes, -1)
    ht_out = F.linear(ht, trunk.lin_out.weight)

    h_adj = torch.matmul(w_read, trunk.lin_out.weight)
    u_adj = torch.zeros_like(h_adj)
    v_adj = torch.zeros_like(h_adj)
    d0_e = d0.unsqueeze(1)
    for idx_l in range(len(trunk.hidden_linears) - 1, -1, -1):
        a_l, s1_l = a_cache[idx_l]
        a_e, s1_e = a_l.unsqueeze(1), s1_l.unsqueeze(1)
        u_adj = u_adj + h_adj * (1.0 - a_e)
        v_adj = v_adj + h_adj * a_e
        h_adj = F.linear((h_adj * d0_e) * s1_e, trunk.hidden_linears[idx_l].weight.t())

    grad_z_m = (
        F.linear(h_adj * s1_0.unsqueeze(1), trunk.lin0.weight.t())
        + F.linear(u_adj * s1_u.unsqueeze(1), trunk.lin_u.weight.t())
        + F.linear(v_adj * s1_v.unsqueeze(1), trunk.lin_v.weight.t())
    )
    d1_m = torch.einsum("nmr,nkr->nkm", w_read, hv1_k)
    d2_m = torch.einsum("nmr,nkr->nkm", w_read, hv2_k)
    return out, d1_m, d2_m, grad_z_m, ht_out


def _trunk_t_jet(
    trunk: MLP | GatedModMLP | PirateTrunk,
    z: torch.Tensor,
    zt: torch.Tensor,
    c_u: torch.Tensor | None = None,
    c_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate (h, dh/dt) through tanh trunk without full Hessian or autograd graphs."""
    if isinstance(trunk, PirateTrunk):
        return trunk.forward_t_jet(z, zt, c_u=c_u, c_v=c_v)
    if trunk.activation_name != "tanh":
        raise NotImplementedError("Analytical t-jet requires 'tanh' trunk activation.")
    if isinstance(trunk, GatedModMLP):
        h = torch.tanh(trunk.lin0(z))
        ht = (1.0 - h * h) * F.linear(zt, trunk.lin0.weight)
        zu = trunk.lin_u(z) if c_u is None else trunk.lin_u(z) + c_u
        zv = trunk.lin_v(z) if c_v is None else trunk.lin_v(z) + c_v
        u = torch.tanh(zu)
        v = torch.tanh(zv)
        ut = (1.0 - u * u) * F.linear(zt, trunk.lin_u.weight)
        vt = (1.0 - v * v) * F.linear(zt, trunk.lin_v.weight)
        d0, dt = v - u, vt - ut
        for lin in trunk.hidden_linears:
            a = torch.tanh(lin(h))
            at = (1.0 - a * a) * F.linear(ht, lin.weight)
            h = u + a * d0
            ht = ut + at * d0 + a * dt
        return trunk.lin_out(h), F.linear(ht, trunk.lin_out.weight)

    h, ht = z, zt
    n_layers = len(trunk.linears)
    for i, lin in enumerate(trunk.linears):
        zh = lin(h)
        zht = F.linear(ht, lin.weight)
        if i < n_layers - 1:
            a = torch.tanh(zh)
            h = a
            ht = (1.0 - a * a) * zht
        else:
            h, ht = zh, zht
    return h, ht


class LDPI_DeepONetND(nn.Module):
    """High-dimensional Cole-Hopf Physics-Informed DeepONet with O(1) STDE/Exact Trace."""

    def __init__(
        self,
        domain: CoupledChainDomain = CoupledChainDomain(),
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
        self.domain = domain
        self.hard_boundary_ansatz = hard_boundary_ansatz
        self.latent_dim_r = latent_dim_r
        self.use_gated_mlp = use_gated_mlp or use_pirate_trunk
        self.n_heads = int(n_heads)
        self.use_pirate_trunk = bool(use_pirate_trunk)
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim,
            domain.d + 7,
            b_hidden,
            t_hidden,
            latent_dim_r,
            activation,
            use_gated_mlp,
            n_heads=self.n_heads,
            use_pirate_trunk=self.use_pirate_trunk,
            pirate_rff_sigma=float(pirate_rff_sigma),
            pirate_n_lin=int(pirate_n_lin),
            macro_offset=domain.d,
        )
        self.register_buffer(
            "sigma_mat",
            build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr),
        )

    def _encode_branch(self, xi: torch.Tensor) -> torch.Tensor:
        return self.branch(normalize_params_nd(xi))

    def _slab_base_coeff(self, t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Short-time Varadhan slab slope coeff a(t) so psi * a(t)*q ~ d_n^2 / (2 t) near walls."""
        if not (self.hard_boundary_ansatz and self.use_gated_mlp):
            return None, None
        damp = 1.0 + 0.35 * t_s
        denom = t_s * damp
        a_val = 0.5 / denom
        a_t = -0.5 * (1.0 + 0.70 * t_s) / (denom * denom)
        return a_val, a_t

    @staticmethod
    def _slab_boundary_q(
        s: torch.Tensor,
        psi: torch.Tensor,
        inv_b: torch.Tensor,
        inv_b2: torch.Tensor,
        d: int,
        u1_dot_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Boundary-localized factor q(s) = (s/b_th)^2 * psi (vanishes at x0=0, matches psi at |s|=b_th)."""
        s2_ib2 = (s * s) * inv_b2
        q = s2_ib2 * psi
        dq_ds = s * inv_b * (1.0 - 2.0 * s2_ib2)
        inv_sqd = 1.0 / math.sqrt(d)
        grad_q = (dq_ds * inv_sqd).expand(-1, d)
        if u1_dot_v is None:
            return q, grad_q, None, None
        d2q_ds2 = inv_b * (1.0 - 6.0 * s2_ib2)
        d_q = (dq_ds.unsqueeze(1) * u1_dot_v).squeeze(-1)
        d2_q = (d2q_ds2.unsqueeze(1) * (u1_dot_v * u1_dot_v)).squeeze(-1)
        return q, grad_q, d_q, d2_q

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate scalar V_hat(x, t; xi) with exact two-sided Hard BC V == 0 at |s| == b_th."""
        t_s = torch.clamp(t, min=1e-4)
        s, _, psi, _, inv_b, inv_b2, _, z, _ = _slab_features_nd(xi, x, t_s, self.domain)
        a_val, _ = self._slab_base_coeff(t_s)
        base = 0.0 if a_val is None else (a_val * ((s * s) * inv_b2) * psi)
        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            h = self.trunk(z, c_u=c_u, c_v=c_v) if self.use_gated_mlp else self.trunk(z)
            g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
            phi = F.softplus(base + g)
            return psi * phi if self.hard_boundary_ansatz else phi

        assert isinstance(self.trunk, (GatedModMLP, PirateTrunk))
        w_read, bias_m, log_pi, c_u, c_v = _unpack_nd_multihead(b_out, self.latent_dim_r, self.n_heads, self.trunk)
        h = self.trunk(z, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        phi_m = F.softplus(base + g_m)
        v_m = psi * phi_m if self.hard_boundary_ansatz else phi_m
        v_hat, _ = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        return v_hat

    def grad_v_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast O(1) reverse-adjoint spatial gradient returning (V_hat, grad_x V_hat)."""
        d = self.domain.d
        t_s = torch.clamp(t, min=1e-4)
        s, x_perp, psi, _, inv_b, inv_b2, inv_sq_eps, z, _ = _slab_features_nd(xi, x, t_s, self.domain)
        inv_sqd = 1.0 / math.sqrt(d)
        grad_psi = -(s * inv_b * inv_sqd).expand(-1, d)
        a_val, _ = self._slab_base_coeff(t_s)
        if a_val is None:
            base = 0.0
            grad_base = 0.0
        else:
            q, grad_q, _, _ = self._slab_boundary_q(s, psi, inv_b, inv_b2, d)
            base = a_val * q
            grad_base = a_val * grad_q

        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            h, grad_z = _trunk_grad_forward_and_adjoint(self.trunk, z, bv, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
            grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
            u = base + g
            phi = F.softplus(u)
            sig = torch.sigmoid(u)
            if not self.hard_boundary_ansatz:
                return phi, sig * grad_x_g
            v_hat = psi * phi
            grad_v = phi * grad_psi + (psi * sig) * (grad_base + grad_x_g)
            return v_hat, grad_v

        assert isinstance(self.trunk, (GatedModMLP, PirateTrunk))
        w_read, bias_m, log_pi, c_u, c_v = _unpack_nd_multihead(b_out, self.latent_dim_r, self.n_heads, self.trunk)
        h, grad_z_m = _trunk_grad_forward_and_adjoint_multihead(self.trunk, z, w_read, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        grad_x_m = _trunk_grad_x_from_grad_z(grad_z_m, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        u_m = base + g_m
        phi_m = F.softplus(u_m)
        sig_m = torch.sigmoid(u_m)
        if self.hard_boundary_ansatz:
            v_m = psi * phi_m
            grad_u_m = grad_x_m if a_val is None else (grad_base.unsqueeze(1) + grad_x_m)
            grad_v_m = phi_m.unsqueeze(-1) * grad_psi.unsqueeze(1) + (psi * sig_m).unsqueeze(-1) * grad_u_m
        else:
            v_m = phi_m
            grad_v_m = sig_m.unsqueeze(-1) * grad_x_m
        v_hat, gamma = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        grad_v = torch.sum(gamma.unsqueeze(-1) * grad_v_m, dim=1)
        return v_hat, grad_v

    def forward_multihead_stde_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        trace_mode: str = "stde",
        n_probes: int = 4,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Return (v_hat, vt_hat, gamma, grad_v_m, vt_m, tr_m, tr_a_m, tr_b_m, None) or per-head tensors.

        Returns (v_hat, vt_hat, gamma, v_m, grad_v_m, vt_m, trace_m, trace_a_m, trace_b_m).
        """
        d = self.domain.d
        n_pts = len(x)
        t_s = torch.clamp(t, min=1e-4)
        s, x_perp, psi, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        a_val, a_t = self._slab_base_coeff(t_s)

        if trace_mode == "exact":
            v_probes = sigma.t().unsqueeze(0).expand(n_pts, d, d)
        elif trace_mode == "stde":
            z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
            v_probes = torch.matmul(z_rad, sigma.t())
        else:
            raise ValueError(f"Unsupported trace_mode: {trace_mode}")

        d_psi, d2_psi, dv_z, dv2_z, u1_dot_v, _ = _trunk_directional_inputs(
            v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d
        )
        if a_val is None or a_t is None:
            base, base_t, grad_q, d_q, d2_q = 0.0, 0.0, None, None, None
        else:
            q, grad_q, d_q, d2_q = self._slab_boundary_q(s, psi, inv_b, inv_b2, d, u1_dot_v=u1_dot_v)
            base = a_val * q
            base_t = a_t * q
        assert isinstance(self.trunk, (GatedModMLP, PirateTrunk))
        w_read, bias_m, log_pi, c_u, c_v = _unpack_nd_multihead(b_out, self.latent_dim_r, self.n_heads, self.trunk)
        h, d1_m, d2_m, grad_z_m, ht = _trunk_multihead_stde_forward_and_adjoint(
            self.trunk, z, dv_z, dv2_z, zt, w_read, c_u=c_u, c_v=c_v
        )
        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        gt_m = torch.einsum("nmr,nr->nm", w_read, ht)
        grad_x_m = _trunk_grad_x_from_grad_z(grad_z_m, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)

        u_m = base + g_m
        ut_m = base_t + gt_m
        phi_m = F.softplus(u_m)
        sig_m = torch.sigmoid(u_m)
        phi_pp_m = sig_m * (1.0 - sig_m)

        if self.hard_boundary_ansatz:
            inv_sqd = 1.0 / math.sqrt(d)
            grad_psi = -(s * inv_b * inv_sqd).expand(-1, d)
            v_m = psi * phi_m
            vt_m = psi * sig_m * ut_m
            if a_val is None or grad_q is None or d_q is None or d2_q is None:
                grad_u_m = grad_x_m
                d1_u_m = d1_m
                d2_u_m = d2_m
            else:
                grad_u_m = (a_val * grad_q).unsqueeze(1) + grad_x_m
                d1_u_m = a_val.unsqueeze(-1) * d_q.unsqueeze(-1) + d1_m
                d2_u_m = a_val.unsqueeze(-1) * d2_q.unsqueeze(-1) + d2_m
            grad_v_m = phi_m.unsqueeze(-1) * grad_psi.unsqueeze(1) + (psi * sig_m).unsqueeze(-1) * grad_u_m
            d2_v_m = (
                d2_psi.unsqueeze(-1) * phi_m.unsqueeze(1)
                + 2.0 * d_psi.unsqueeze(-1) * sig_m.unsqueeze(1) * d1_u_m
                + psi.unsqueeze(-1) * (phi_pp_m.unsqueeze(1) * (d1_u_m * d1_u_m) + sig_m.unsqueeze(1) * d2_u_m)
            )
        else:
            v_m = phi_m
            vt_m = sig_m * gt_m
            grad_v_m = sig_m.unsqueeze(-1) * grad_x_m
            d2_v_m = phi_pp_m.unsqueeze(1) * (d1_m * d1_m) + sig_m.unsqueeze(1) * d2_m

        v_hat, gamma = combine_lse_potentials(v_m, log_pi, xi[:, 2:3])
        vt_hat = torch.sum(gamma * vt_m, dim=-1, keepdim=True)

        if trace_mode == "exact":
            trace_m = torch.sum(d2_v_m, dim=1)
            trace_a_m, trace_b_m = None, None
        else:
            trace_m = torch.mean(d2_v_m, dim=1)
            if d2_v_m.shape[1] >= 2:
                if d2_v_m.shape[1] % 2 != 0:
                    raise ValueError(f"Split STDE requires even n_probes >= 2, got {d2_v_m.shape[1]}.")
                half = d2_v_m.shape[1] // 2
                trace_a_m = torch.mean(d2_v_m[:, :half], dim=1)
                trace_b_m = torch.mean(d2_v_m[:, half:], dim=1)
            else:
                trace_a_m, trace_b_m = None, None

        return v_hat, vt_hat, gamma, v_m, grad_v_m, vt_m, trace_m, trace_a_m, trace_b_m

    def forward_stde_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        trace_mode: str = "stde",
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return (V_hat, grad_x V_hat, dV/dt, trace_est, trace_a, trace_b).

        - trace_mode='exact': uses K = d columns of Sigma and sums directional 2nd derivatives.
        - trace_mode='stde': uses K Rademacher-Sigma probes and averages; if K >= 2, splits into
          unbiased half-averages (trace_a, trace_b) for zero-bias double-sample HJB residuals.
        """
        if self.n_heads > 1:
            raise RuntimeError("Call forward_multihead_stde_jet_with_branch when n_heads > 1.")
        d = self.domain.d
        n_pts = len(x)
        t_s = torch.clamp(t, min=1e-4)
        s, x_perp, psi, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        a_val, a_t = self._slab_base_coeff(t_s)

        if trace_mode == "exact":
            v_probes = sigma.t().unsqueeze(0).expand(n_pts, d, d)
        elif trace_mode == "stde":
            z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
            v_probes = torch.matmul(z_rad, sigma.t())
        else:
            raise ValueError(f"Unsupported trace_mode: {trace_mode}")

        d_psi, d2_psi, dv_z, dv2_z, u1_dot_v, _ = _trunk_directional_inputs(
            v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d
        )
        if a_val is None or a_t is None:
            base, base_t, grad_q, d_q, d2_q = 0.0, 0.0, None, None, None
        else:
            q, grad_q, d_q, d2_q = self._slab_boundary_q(s, psi, inv_b, inv_b2, d, u1_dot_v=u1_dot_v)
            base = a_val * q
            base_t = a_t * q
        bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
        h, d1_g, d2_g, grad_z, ht = _trunk_stde_forward_and_adjoint(
            self.trunk, z, dv_z, dv2_z, zt, bv, c_u=c_u, c_v=c_v
        )
        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)

        u = base + g
        ut = base_t + gt
        phi = F.softplus(u)
        sig = torch.sigmoid(u)
        phi_pp = sig * (1.0 - sig)

        if self.hard_boundary_ansatz:
            inv_sqd = 1.0 / math.sqrt(d)
            grad_psi = -(s * inv_b * inv_sqd).expand(-1, d)
            v_hat = psi * phi
            vt = psi * sig * ut
            grad_u = grad_x_g if (a_val is None or grad_q is None) else (a_val * grad_q + grad_x_g)
            d1_u = d1_g if (a_val is None or d_q is None) else (a_val * d_q + d1_g)
            d2_u = d2_g if (a_val is None or d2_q is None) else (a_val * d2_q + d2_g)
            grad_v = phi * grad_psi + (psi * sig) * grad_u
            d2_v = (
                d2_psi * phi
                + 2.0 * d_psi * sig * d1_u
                + psi * (phi_pp * (d1_u * d1_u) + sig * d2_u)
            )
        else:
            v_hat = phi
            vt = sig * gt
            grad_v = sig * grad_x_g
            d2_v = phi_pp * (d1_g * d1_g) + sig * d2_g

        if trace_mode == "exact":
            trace_est = torch.sum(d2_v, dim=-1, keepdim=True)
            trace_a, trace_b = None, None
        else:
            trace_est = torch.mean(d2_v, dim=-1, keepdim=True)
            if d2_v.shape[1] >= 2:
                if d2_v.shape[1] % 2 != 0:
                    raise ValueError(f"Split STDE requires even n_probes >= 2, got {d2_v.shape[1]}.")
                half = d2_v.shape[1] // 2
                trace_a = torch.mean(d2_v[:, :half], dim=-1, keepdim=True)
                trace_b = torch.mean(d2_v[:, half:], dim=-1, keepdim=True)
            else:
                trace_a, trace_b = None, None

        return v_hat, grad_v, vt, trace_est, trace_a, trace_b

    def forward_autograd_exact_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference O(d) autograd Hessian trace for verification and scaling benchmarks."""
        d = self.domain.d
        x_req = x.detach().clone().requires_grad_(True)
        t_req = t.detach().clone().requires_grad_(True)
        v_hat = self.forward_with_branch(b_out, xi, x_req, t_req)
        grad_v, vt = torch.autograd.grad(v_hat.sum(), (x_req, t_req), create_graph=True)

        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        d_mat = sigma @ sigma.t()
        trace_est = torch.zeros_like(v_hat)
        for i in range(d):
            grad2_i = torch.autograd.grad(grad_v[:, i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            trace_est = trace_est + torch.sum(grad2_i * d_mat[i : i + 1], dim=-1, keepdim=True)
        return v_hat, grad_v, vt, trace_est

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode_branch(xi), xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        return torch.exp(-self.forward(xi, x, t) / eps)

    def forward_t_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast differentiable (V_hat, dV_hat/dt) via forward t-jet (zero STDE probes)."""
        t_s = torch.clamp(t, min=1e-4)
        s, _, psi, _, _, inv_b2, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        a_val, a_t = self._slab_base_coeff(t_s)
        q_val = ((s * s) * inv_b2) * psi
        base = 0.0 if a_val is None else (a_val * q_val)
        base_t = 0.0 if a_t is None else (a_t * q_val)
        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            h, h_t = _trunk_t_jet(self.trunk, z, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
            gt = torch.sum(bv * h_t, dim=-1, keepdim=True)
            u = base + g
            ut = base_t + gt
            phi = F.softplus(u)
            sig = torch.sigmoid(u)
            v_hat = psi * phi if self.hard_boundary_ansatz else phi
            vt = (psi * sig * ut) if self.hard_boundary_ansatz else (sig * gt)
            return v_hat, vt

        assert isinstance(self.trunk, (GatedModMLP, PirateTrunk))
        w_read, bias_m, log_pi, c_u, c_v = _unpack_nd_multihead(b_out, self.latent_dim_r, self.n_heads, self.trunk)
        h, h_t = _trunk_t_jet(self.trunk, z, zt, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        gt_m = torch.einsum("nmr,nr->nm", w_read, h_t)
        u_m = base + g_m
        ut_m = base_t + gt_m
        phi_m = F.softplus(u_m)
        sig_m = torch.sigmoid(u_m)
        v_m = psi * phi_m if self.hard_boundary_ansatz else phi_m
        vt_m = (psi * sig_m * ut_m) if self.hard_boundary_ansatz else (sig_m * gt_m)
        v_hat, gamma = combine_lse_potentials(v_m, log_pi, eps)
        vt = torch.sum(gamma * vt_m, dim=-1, keepdim=True)
        return v_hat, vt

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Continuous FPFT density p_{tau_D}(t) = -(1/eps) * Pf * dV/dt."""
        b_out = self._encode_branch(xi)
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        v_hat, vt = self.forward_t_jet_with_branch(b_out, xi, x, t)
        pf = torch.exp(-v_hat / eps)
        return torch.clamp(-pf * vt / eps, min=0.0)

    @torch.no_grad()
    def make_grad_fn(self, xi_single: tuple[float, float, float, float] | np.ndarray, device: torch.device):
        """Return vectorized grad_v_fn(x_np, t_rem) -> grad_x V_hat (N, d) for Girsanov IS."""
        xi_t = torch.tensor([list(xi_single)], dtype=torch.float32, device=device)
        b_single = self._encode_branch(xi_t)

        @torch.no_grad()
        def _grad_fn(x_np: np.ndarray, t_rem: float) -> np.ndarray:
            n_pts = len(x_np)
            x_th = torch.from_numpy(x_np.astype(np.float32)).to(device)
            t_th = torch.full((n_pts, 1), float(t_rem), dtype=torch.float32, device=device)
            _, grad_v = self.grad_v_with_branch(b_single.expand(n_pts, -1), xi_t.expand(n_pts, -1), x_th, t_th)
            return grad_v.detach().cpu().numpy()

        return _grad_fn


class VanillaBKE_PIDeepONetND(nn.Module):
    """Linear-domain BKE PI-DeepONet baseline supporting Vanilla, FI-PINNs, and DONIS."""

    def __init__(
        self,
        domain: CoupledChainDomain = CoupledChainDomain(),
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        self.use_gated_mlp = False
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        self.branch = MLP(branch_input_dim, b_hidden, latent_dim_r + 1, activation)
        self.trunk = MLP(domain.d + 7, t_hidden, latent_dim_r, activation)
        self.register_buffer(
            "sigma_mat",
            build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr),
        )

    def _encode_branch(self, xi: torch.Tensor) -> torch.Tensor:
        return self.branch(normalize_params_nd(xi))

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        _, _, _, _, _, _, _, z, _ = _slab_features_nd(xi, x, t, self.domain)
        h = self.trunk(z)
        g = torch.sum(b_out[:, :-1] * h, dim=-1, keepdim=True) + b_out[:, -1:]
        return torch.sigmoid(g)

    def forward_stde_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        trace_mode: str = "stde",
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return (Pf_hat, grad_x Pf_hat, dPf/dt, trace_est, trace_a, trace_b)."""
        d = self.domain.d
        n_pts = len(x)
        s, x_perp, _, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)

        if trace_mode == "exact":
            v_probes = sigma.t().unsqueeze(0).expand(n_pts, d, d)
        else:
            z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
            v_probes = torch.matmul(z_rad, sigma.t())

        _, _, dv_z, dv2_z, _, _ = _trunk_directional_inputs(
            v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d
        )
        bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
        h, d1_g, d2_g, grad_z, ht = _trunk_stde_forward_and_adjoint(
            self.trunk, z, dv_z, dv2_z, zt, bv, c_u=c_u, c_v=c_v
        )
        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
        gt = torch.sum(bv * ht, dim=-1, keepdim=True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)

        pf = torch.sigmoid(g)
        s1 = pf * (1.0 - pf)
        s2 = s1 * (1.0 - 2.0 * pf)

        pft = s1 * gt
        grad_pf = s1 * grad_x_g
        d2_pf = s2 * (d1_g * d1_g) + s1 * d2_g

        if trace_mode == "exact":
            trace_est = torch.sum(d2_pf, dim=-1, keepdim=True)
            return pf, grad_pf, pft, trace_est, None, None
        trace_est = torch.mean(d2_pf, dim=-1, keepdim=True)
        if d2_pf.shape[1] >= 2:
            half = d2_pf.shape[1] // 2
            trace_a = torch.mean(d2_pf[:, :half], dim=-1, keepdim=True)
            trace_b = torch.mean(d2_pf[:, half:], dim=-1, keepdim=True)
        else:
            trace_a, trace_b = None, None
        return pf, grad_pf, pft, trace_est, trace_a, trace_b

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode_branch(xi), xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward(xi, x, t)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self._encode_branch(xi)
        _, _, _, _, _, _, _, z, zt = _slab_features_nd(xi, x, t, self.domain)
        bv = b_out[:, :-1]
        h, h_t = _trunk_t_jet(self.trunk, z, zt)
        g = torch.sum(bv * h, dim=-1, keepdim=True) + b_out[:, -1:]
        gt = torch.sum(bv * h_t, dim=-1, keepdim=True)
        pf = torch.sigmoid(g)
        return torch.clamp(pf * (1.0 - pf) * gt, min=0.0)


class SingleQuery_VarGradSOC_ND(nn.Module):
    """Single-instance neural Stochastic Optimal Control / VarGrad solver (Nusken & Richter, 2021)."""

    def __init__(
        self,
        domain: CoupledChainDomain = CoupledChainDomain(),
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.domain = domain
        h_dims = hidden_dims or [64, 64]
        self.net = MLP(domain.d + 2, h_dims, 1, activation="tanh")
        self.register_buffer(
            "sigma_mat",
            build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr),
        )

    def potential(self, x: torch.Tensor, t_rem: torch.Tensor, xi_single: torch.Tensor) -> torch.Tensor:
        b_th = float(xi_single[3])
        inv_sqd = 1.0 / math.sqrt(self.domain.d)
        s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
        psi = torch.clamp((b_th * b_th - s * s) / (2.0 * b_th), min=0.0)
        inp = torch.cat([x / b_th, s / b_th, t_rem / self.domain.t_max], dim=-1)
        return psi * F.softplus(self.net(inp))

    def grad_potential(
        self,
        x: torch.Tensor,
        t_rem: torch.Tensor,
        xi_single: torch.Tensor,
        create_graph: bool = True,
    ) -> torch.Tensor:
        x_req = x if x.requires_grad else x.detach().clone().requires_grad_(True)
        v = self.potential(x_req, t_rem, xi_single)
        return torch.autograd.grad(v.sum(), x_req, create_graph=create_graph)[0]

    def train_single_query(
        self,
        xi_single: tuple[float, float, float, float] | np.ndarray,
        n_iters: int = 120,
        batch_paths: int = 64,
        n_steps: int = 50,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> float:
        """Optimize single-query control via Nüsken-Richter (2021) detached-path VarGrad."""
        device = next(self.parameters()).device
        _, _, eps, b_th = map(float, xi_single)
        xi_t = torch.tensor(xi_single, dtype=torch.float32, device=device)
        xi_batch = xi_t.unsqueeze(0).expand(batch_paths, -1)
        sigma = self.sigma_mat.to(device=device, dtype=torch.float32)

        dt = self.domain.t_max / n_steps
        sqrt_dt = math.sqrt(dt)
        sq_eps = math.sqrt(eps)
        sq_eps_dt = math.sqrt(eps * dt)
        inv_sq_eps = 1.0 / math.sqrt(eps)
        inv_sqd = 1.0 / math.sqrt(self.domain.d)
        b_eff = b_th - 0.5826 * math.sqrt(eps * dt)

        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()

        for _ in range(n_iters):
            opt.zero_grad(set_to_none=True)
            x = torch.zeros((batch_paths, self.domain.d), dtype=torch.float32, device=device)
            max_abs = torch.zeros((batch_paths,), dtype=torch.float32, device=device)
            active = torch.ones((batch_paths,), dtype=torch.bool, device=device)
            log_rn = torch.zeros((batch_paths,), dtype=torch.float32, device=device)

            eta_all = torch.from_numpy(
                rng.standard_normal((n_steps, batch_paths, self.domain.d)).astype(np.float32)
            ).to(device)
            for k in range(n_steps):
                if not torch.any(active):
                    break
                t_rem = torch.full(
                    (batch_paths, 1),
                    max(self.domain.t_min, self.domain.t_max - k * dt),
                    dtype=torch.float32,
                    device=device,
                )
                # Differentiable control u evaluated on detached trajectory X_k sampled under v = sg(u)
                grad_v = self.grad_potential(x.detach(), t_rem, xi_t, create_graph=True)
                u = torch.clamp(-inv_sq_eps * torch.matmul(grad_v, sigma), -10.0, 10.0)
                v_det = u.detach()

                act_f = active.float()
                eta_k = eta_all[k]
                # Exact Nüsken-Richter (2021) log-RN integrand along Q^v:
                # Y_v(u) = \int (u^T v - 0.5 ||u||^2) ds + \int u^T dW^v + Psi(X_tau)
                # At u = v = u*, Y_v(u) = -log(dP/dQ^{u*}) + Psi = const = V(x0, T)/eps on hitting paths.
                step_drift_rn = (torch.sum(u * v_det, dim=-1) - 0.5 * torch.sum(u * u, dim=-1)) * dt
                step_stoch_rn = torch.sum(u * eta_k, dim=-1) * sqrt_dt
                log_rn = log_rn + (step_drift_rn + step_stoch_rn) * act_f

                with torch.no_grad():
                    f_drift = drift_nd_torch(x, xi_batch, domain=self.domain)
                    x_next = (
                        x
                        + (f_drift + sq_eps * torch.matmul(v_det, sigma.t())) * dt
                        + sq_eps_dt * torch.matmul(eta_k, sigma.t())
                    )
                    x = torch.where(active[:, None], x_next, x)
                    abs_s = torch.abs(torch.sum(x, dim=-1) * inv_sqd)
                    max_abs = torch.maximum(max_abs, torch.where(active, abs_s, max_abs))
                    active = active & (abs_s < b_eff)

            deficit = F.relu(b_eff - max_abs).detach()
            psi_term = (25.0 / max(eps, 1e-3)) * (deficit * deficit)
            y_vg = log_rn + psi_term
            loss = torch.var(y_vg, unbiased=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
            opt.step()

        self.eval()
        return float(torch.mean((max_abs >= b_eff).float()).item())

    @torch.no_grad()
    def make_grad_fn(self, xi_single: tuple[float, float, float, float] | np.ndarray, device: torch.device):
        xi_t = torch.tensor(xi_single, dtype=torch.float32, device=device)

        def _grad_fn(x_np: np.ndarray, t_rem: float) -> np.ndarray:
            n_pts = len(x_np)
            x_th = torch.from_numpy(x_np.astype(np.float32)).to(device).requires_grad_(True)
            t_th = torch.full((n_pts, 1), float(t_rem), dtype=torch.float32, device=device)
            with torch.enable_grad():
                v = self.potential(x_th, t_th, xi_t)
                gv = torch.autograd.grad(v.sum(), x_th)[0]
            return gv.detach().cpu().numpy()

        return _grad_fn
