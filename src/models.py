"""Neural operator architectures with exact 2nd-order analytical jet propagation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.physics import _log_ndtr_torch


def _apply_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "tanh":
        return torch.tanh(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "silu":
        return F.silu(x)
    raise ValueError(f"Unsupported activation: {name}")


class MLP(nn.Module):
    """Fully connected network supporting both standard forward and 2nd-order jet mode."""

    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, activation: str = "tanh") -> None:
        super().__init__()
        self.activation_name = activation.lower()
        dims = [in_dim, *hidden_dims, out_dim]
        self.linears = nn.ModuleList()
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            lin = nn.Linear(d_in, d_out)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.linears.append(lin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        n_layers = len(self.linears)
        for i, lin in enumerate(self.linears):
            h = lin(h)
            if i < n_layers - 1:
                h = _apply_activation(h, self.activation_name)
        return h

    def forward_jet(
        self,
        z: torch.Tensor,
        zx: torch.Tensor,
        zxx: torch.Tensor,
        zt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propagate (h, h_x, h_xx, h_t) analytically without building 2nd-order autograd graphs."""
        if self.activation_name != "tanh":
            raise NotImplementedError("Analytical jet mode currently supports 'tanh' activations.")
        h, hx, hxx, ht = z, zx, zxx, zt
        n_layers = len(self.linears)
        for i, lin in enumerate(self.linears):
            zh = lin(h)
            zhx = F.linear(hx, lin.weight)
            zhxx = F.linear(hxx, lin.weight)
            zht = F.linear(ht, lin.weight)
            if i < n_layers - 1:
                a = torch.tanh(zh)
                s1 = 1.0 - a * a
                s2 = -2.0 * a * s1
                h = a
                hx = s1 * zhx
                hxx = s2 * (zhx * zhx) + s1 * zhxx
                ht = s1 * zht
            else:
                h, hx, hxx, ht = zh, zhx, zhxx, zht
        return h, hx, hxx, ht

    def forward_directional_jet(
        self,
        z: torch.Tensor,
        jx: torch.Tensor,
        dv: torch.Tensor,
        dvv: torch.Tensor,
        zt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Arbitrary-d 2nd-order directional jet propagating (h, J_x h, D_v h, D_vv h, h_t).

        Supports exact 1-direction rank-deficient diffusion as well as K-probe STDE/Hutchinson
        trace estimation (arXiv:2412.00088) via dv (N, K, in_dim) and dvv (N, K, in_dim).
        """
        if self.activation_name != "tanh":
            raise NotImplementedError("Analytical directional jet currently supports 'tanh' activations.")
        h, hx, hv1, hv2, ht = z, jx, dv, dvv, zt
        n_layers = len(self.linears)
        for i, lin in enumerate(self.linears):
            wt = lin.weight.t()
            zh = lin(h)
            zhx = hx @ wt
            zhv1 = hv1 @ wt
            zhv2 = hv2 @ wt
            zht = F.linear(ht, lin.weight)
            if i < n_layers - 1:
                a = torch.tanh(zh)
                s1 = 1.0 - a * a
                s2 = -2.0 * a * s1
                h = a
                hx = s1.unsqueeze(1) * zhx
                hv1 = s1.unsqueeze(1) * zhv1
                hv2 = s2.unsqueeze(1) * (zhv1 * zhv1) + s1.unsqueeze(1) * zhv2
                ht = s1 * zht
            else:
                h, hx, hv1, hv2, ht = zh, zhx, zhv1, zhv2, zht
        return h, hx, hv1, hv2, ht


class GatedModMLP(nn.Module):
    """Parameter-conditioned Gated Modified-MLP (Wang et al., 2022) with analytical 2nd-order jets."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.activation_name = activation.lower()
        if len(hidden_dims) < 2:
            raise ValueError("GatedModMLP requires at least 2 hidden layers.")
        w = int(hidden_dims[0])
        if any(int(h) != w for h in hidden_dims):
            raise ValueError("GatedModMLP requires uniform hidden widths.")
        self.hidden_width = w
        self.lin0 = nn.Linear(in_dim, w)
        self.lin_u = nn.Linear(in_dim, w)
        self.lin_v = nn.Linear(in_dim, w)
        self.hidden_linears = nn.ModuleList([nn.Linear(w, w) for _ in range(len(hidden_dims) - 1)])
        self.lin_out = nn.Linear(w, out_dim)
        for mod in [self.lin0, self.lin_u, self.lin_v, *self.hidden_linears, self.lin_out]:
            nn.init.xavier_normal_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(
        self,
        x: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = _apply_activation(self.lin0(x), self.activation_name)
        zu = self.lin_u(x) if c_u is None else self.lin_u(x) + c_u
        zv = self.lin_v(x) if c_v is None else self.lin_v(x) + c_v
        u = _apply_activation(zu, self.activation_name)
        v = _apply_activation(zv, self.activation_name)
        delta = v - u
        for lin in self.hidden_linears:
            a = _apply_activation(lin(h), self.activation_name)
            h = u + a * delta
        return self.lin_out(h)

    def _gate_jet_1d(
        self,
        z: torch.Tensor,
        zx: torch.Tensor,
        zxx: torch.Tensor,
        zt: torch.Tensor,
        lin: nn.Linear,
        shift: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = lin(z) if shift is None else lin(z) + shift
        zx_l = F.linear(zx, lin.weight)
        zxx_l = F.linear(zxx, lin.weight)
        zt_l = F.linear(zt, lin.weight)
        a = torch.tanh(pre)
        s1 = 1.0 - a * a
        s2 = -2.0 * a * s1
        return a, s1 * zx_l, s2 * (zx_l * zx_l) + s1 * zxx_l, s1 * zt_l

    def forward_jet(
        self,
        z: torch.Tensor,
        zx: torch.Tensor,
        zxx: torch.Tensor,
        zt: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Analytical (h, h_x, h_xx, h_t) through GatedModMLP without 2nd-order autograd."""
        if self.activation_name != "tanh":
            raise NotImplementedError("Analytical GatedModMLP jet requires 'tanh' activation.")
        h, hx, hxx, ht = self._gate_jet_1d(z, zx, zxx, zt, self.lin0, None)
        u, ux, uxx, ut = self._gate_jet_1d(z, zx, zxx, zt, self.lin_u, c_u)
        v, vx, vxx, vt = self._gate_jet_1d(z, zx, zxx, zt, self.lin_v, c_v)
        d0, dx, dxx, dt = v - u, vx - ux, vxx - uxx, vt - ut

        for lin in self.hidden_linears:
            zh = lin(h)
            zhx = F.linear(hx, lin.weight)
            zhxx = F.linear(hxx, lin.weight)
            zht = F.linear(ht, lin.weight)
            a = torch.tanh(zh)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            ax = s1 * zhx
            axx = s2 * (zhx * zhx) + s1 * zhxx
            at = s1 * zht

            h = u + a * d0
            hx = ux + ax * d0 + a * dx
            hxx = uxx + axx * d0 + 2.0 * ax * dx + a * dxx
            ht = ut + at * d0 + a * dt

        return (
            self.lin_out(h),
            F.linear(hx, self.lin_out.weight),
            F.linear(hxx, self.lin_out.weight),
            F.linear(ht, self.lin_out.weight),
        )

    def _gate_dir_jet(
        self,
        z: torch.Tensor,
        jx: torch.Tensor,
        dv: torch.Tensor,
        dvv: torch.Tensor,
        zt: torch.Tensor,
        lin: nn.Linear,
        shift: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wt = lin.weight.t()
        pre = lin(z) if shift is None else lin(z) + shift
        zhx = jx @ wt
        zhv1 = dv @ wt
        zhv2 = dvv @ wt
        zht = F.linear(zt, lin.weight)
        a = torch.tanh(pre)
        s1 = 1.0 - a * a
        s2 = -2.0 * a * s1
        return (
            a,
            s1.unsqueeze(1) * zhx,
            s1.unsqueeze(1) * zhv1,
            s2.unsqueeze(1) * (zhv1 * zhv1) + s1.unsqueeze(1) * zhv2,
            s1 * zht,
        )

    def forward_directional_jet(
        self,
        z: torch.Tensor,
        jx: torch.Tensor,
        dv: torch.Tensor,
        dvv: torch.Tensor,
        zt: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Arbitrary-d 2nd-order directional jet (h, J_x h, D_v h, D_vv h, h_t) through GatedModMLP."""
        if self.activation_name != "tanh":
            raise NotImplementedError("Analytical GatedModMLP directional jet requires 'tanh'.")
        h, hx, hv1, hv2, ht = self._gate_dir_jet(z, jx, dv, dvv, zt, self.lin0, None)
        u, ux, uv1, uv2, ut = self._gate_dir_jet(z, jx, dv, dvv, zt, self.lin_u, c_u)
        v, vx, vv1, vv2, vt = self._gate_dir_jet(z, jx, dv, dvv, zt, self.lin_v, c_v)

        d0 = v - u
        dx = vx - ux
        dv1 = vv1 - uv1
        dv2 = vv2 - uv2
        dt = vt - ut
        d0_e = d0.unsqueeze(1)

        for lin in self.hidden_linears:
            wt = lin.weight.t()
            zh = lin(h)
            zhx = hx @ wt
            zhv1 = hv1 @ wt
            zhv2 = hv2 @ wt
            zht = F.linear(ht, lin.weight)
            a = torch.tanh(zh)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            s1_e = s1.unsqueeze(1)
            s2_e = s2.unsqueeze(1)
            a_e = a.unsqueeze(1)

            ax = s1_e * zhx
            av1 = s1_e * zhv1
            av2 = s2_e * (zhv1 * zhv1) + s1_e * zhv2
            at = s1 * zht

            h = u + a * d0
            hx = ux + ax * d0_e + a_e * dx
            hv1 = uv1 + av1 * d0_e + a_e * dv1
            hv2 = uv2 + av2 * d0_e + 2.0 * av1 * dv1 + a_e * dv2
            ht = ut + at * d0 + a * dt

        wt_out = self.lin_out.weight.t()
        return (
            self.lin_out(h),
            hx @ wt_out,
            hv1 @ wt_out,
            hv2 @ wt_out,
            F.linear(ht, self.lin_out.weight),
        )


class PirateBlock(nn.Module):
    """Single PirateNet residual adaptive block initialized at alpha == 0."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(width, width)
        self.w2 = nn.Linear(width, width)
        nn.init.xavier_normal_(self.w1.weight)
        nn.init.zeros_(self.w1.bias)
        nn.init.xavier_normal_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)
        self.alpha = nn.Parameter(torch.zeros(1))


class PirateTrunk(nn.Module):
    """Hybrid coordinate-preserving + RFF PirateNet trunk supporting analytical 2nd-order & multi-head STDE jets."""

    def __init__(
        self,
        in_dim: int,
        width: int,
        out_dim: int,
        n_blocks: int = 2,
        sigma_ff: float = 1.0,
        n_lin: int = 0,
        macro_offset: int = 0,
    ) -> None:
        super().__init__()
        self.activation_name = "tanh"
        self.hidden_width = int(width)
        self.n_lin = int(n_lin)
        self.macro_offset = int(macro_offset)
        if self.n_lin < 0 or self.n_lin > self.hidden_width:
            raise ValueError(f"n_lin ({self.n_lin}) must be in [0, {self.hidden_width}].")
        rem = self.hidden_width - self.n_lin
        if rem % 2 != 0:
            raise ValueError(f"PirateTrunk (width - n_lin) must be even, got {rem} (width={width}, n_lin={n_lin}).")
        self.n_ff = rem // 2

        if self.n_lin > 0:
            self.lin_0: nn.Linear | None = nn.Linear(in_dim, self.n_lin)
            nn.init.xavier_uniform_(self.lin_0.weight)
            nn.init.zeros_(self.lin_0.bias)
            if 0 < self.macro_offset < in_dim:
                micro_scale = math.sqrt(8.0 / max(8.0, float(self.macro_offset)))
                with torch.no_grad():
                    self.lin_0.weight[:, : self.macro_offset].mul_(micro_scale)
        else:
            self.lin_0 = None

        if self.n_ff > 0:
            b_ff = torch.randn(self.n_ff, in_dim) * float(sigma_ff)
            if 0 < self.macro_offset < in_dim:
                b_ff[:, : self.macro_offset].zero_()
            self.register_buffer("b_ff", b_ff)
        else:
            self.register_buffer("b_ff", torch.zeros(0, in_dim))

        self.lin_u = nn.Linear(width, width)
        self.lin_v = nn.Linear(width, width)
        nn.init.xavier_normal_(self.lin_u.weight)
        nn.init.zeros_(self.lin_u.bias)
        nn.init.xavier_normal_(self.lin_v.weight)
        nn.init.zeros_(self.lin_v.bias)

        self.blocks = nn.ModuleList([PirateBlock(width) for _ in range(n_blocks)])
        self.lin_out = nn.Linear(width, out_dim)
        nn.init.xavier_normal_(self.lin_out.weight)
        nn.init.zeros_(self.lin_out.bias)

    def _rff_embed(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        parts: list[torch.Tensor] = []
        a0: torch.Tensor | None = None
        s1_0: torch.Tensor | None = None
        if self.lin_0 is not None:
            a0 = torch.tanh(self.lin_0(z))
            s1_0 = 1.0 - a0 * a0
            parts.append(a0)
        c: torch.Tensor | None = None
        s: torch.Tensor | None = None
        if self.n_ff > 0:
            q = F.linear(z, self.b_ff)
            c, s = torch.cos(q), torch.sin(q)
            parts.extend([c, s])
        return torch.cat(parts, dim=-1), a0, s1_0, c, s

    def forward(
        self,
        z: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        phi, _, _, _, _ = self._rff_embed(z)
        u = torch.tanh(self.lin_u(phi) if c_u is None else self.lin_u(phi) + c_u)
        v = torch.tanh(self.lin_v(phi) if c_v is None else self.lin_v(phi) + c_v)
        h = phi
        for blk in self.blocks:
            f = torch.tanh(blk.w1(h))
            g = f * u + (1.0 - f) * v
            h_tilde = torch.tanh(blk.w2(g))
            h = blk.alpha * h_tilde + (1.0 - blk.alpha) * h
        return self.lin_out(h)

    def forward_t_jet(
        self,
        z: torch.Tensor,
        zt: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate (h, dh/dt) through PirateTrunk cleanly."""
        phi, _, s1_0, c, s = self._rff_embed(z)
        pt_parts: list[torch.Tensor] = []
        if self.lin_0 is not None:
            assert s1_0 is not None
            pt_parts.append(s1_0 * F.linear(zt, self.lin_0.weight))
        if self.n_ff > 0:
            assert c is not None and s is not None
            qt = F.linear(zt, self.b_ff)
            pt_parts.extend([-s * qt, c * qt])
        phi_t = torch.cat(pt_parts, dim=-1)

        u = torch.tanh(self.lin_u(phi) if c_u is None else self.lin_u(phi) + c_u)
        v = torch.tanh(self.lin_v(phi) if c_v is None else self.lin_v(phi) + c_v)
        ut = (1.0 - u * u) * F.linear(phi_t, self.lin_u.weight)
        vt = (1.0 - v * v) * F.linear(phi_t, self.lin_v.weight)

        h, ht = phi, phi_t
        for blk in self.blocks:
            f = torch.tanh(blk.w1(h))
            ft = (1.0 - f * f) * F.linear(ht, blk.w1.weight)
            g = f * u + (1.0 - f) * v
            gt = ft * (u - v) + f * ut + (1.0 - f) * vt
            h_t = torch.tanh(blk.w2(g))
            h_tt = (1.0 - h_t * h_t) * F.linear(gt, blk.w2.weight)
            a = blk.alpha
            h = a * h_t + (1.0 - a) * h
            ht = a * h_tt + (1.0 - a) * ht
        return self.lin_out(h), F.linear(ht, self.lin_out.weight)

    def forward_jet(
        self,
        z: torch.Tensor,
        zx: torch.Tensor,
        zxx: torch.Tensor,
        zt: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 1D 2nd-order analytical jet (h, hx, hxx, ht) through PirateTrunk."""
        phi, a0, s1_0, c, s = self._rff_embed(z)
        px_parts: list[torch.Tensor] = []
        pxx_parts: list[torch.Tensor] = []
        pt_parts: list[torch.Tensor] = []
        if self.lin_0 is not None:
            assert a0 is not None and s1_0 is not None
            s2_0 = -2.0 * a0 * s1_0
            zx0 = F.linear(zx, self.lin_0.weight)
            zxx0 = F.linear(zxx, self.lin_0.weight)
            zt0 = F.linear(zt, self.lin_0.weight)
            px_parts.append(s1_0 * zx0)
            pxx_parts.append(s2_0 * (zx0 * zx0) + s1_0 * zxx0)
            pt_parts.append(s1_0 * zt0)
        if self.n_ff > 0:
            assert c is not None and s is not None
            qx = F.linear(zx, self.b_ff)
            qxx = F.linear(zxx, self.b_ff)
            qt = F.linear(zt, self.b_ff)
            px_parts.extend([-s * qx, c * qx])
            pxx_parts.extend([-c * (qx * qx) - s * qxx, -s * (qx * qx) + c * qxx])
            pt_parts.extend([-s * qt, c * qt])

        phi_x = torch.cat(px_parts, dim=-1)
        phi_xx = torch.cat(pxx_parts, dim=-1)
        phi_t = torch.cat(pt_parts, dim=-1)

        def _gate(lin: nn.Linear, shift: torch.Tensor | None):
            pre = lin(phi) if shift is None else lin(phi) + shift
            px = F.linear(phi_x, lin.weight)
            pxx = F.linear(phi_xx, lin.weight)
            pt = F.linear(phi_t, lin.weight)
            a = torch.tanh(pre)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            return a, s1 * px, s2 * (px * px) + s1 * pxx, s1 * pt

        u, ux, uxx, ut = _gate(self.lin_u, c_u)
        v, vx, vxx, vt = _gate(self.lin_v, c_v)
        d0, dx, dxx, dt = u - v, ux - vx, uxx - vxx, ut - vt

        h, hx, hxx, ht = phi, phi_x, phi_xx, phi_t
        for blk in self.blocks:
            zf = blk.w1(h)
            zfx = F.linear(hx, blk.w1.weight)
            zfxx = F.linear(hxx, blk.w1.weight)
            zft = F.linear(ht, blk.w1.weight)
            f = torch.tanh(zf)
            s1f = 1.0 - f * f
            s2f = -2.0 * f * s1f
            fx = s1f * zfx
            fxx = s2f * (zfx * zfx) + s1f * zfxx
            ft = s1f * zft

            g = v + f * d0
            gx = vx + fx * d0 + f * dx
            gxx = vxx + fxx * d0 + 2.0 * fx * dx + f * dxx
            gt = vt + ft * d0 + f * dt

            zh = blk.w2(g)
            zhx = F.linear(gx, blk.w2.weight)
            zhxx = F.linear(gxx, blk.w2.weight)
            zht = F.linear(gt, blk.w2.weight)
            htil = torch.tanh(zh)
            s1h = 1.0 - htil * htil
            s2h = -2.0 * htil * s1h
            hx_t = s1h * zhx
            hxx_t = s2h * (zhx * zhx) + s1h * zhxx
            ht_t = s1h * zht

            a = blk.alpha
            one_a = 1.0 - a
            h = a * htil + one_a * h
            hx = a * hx_t + one_a * hx
            hxx = a * hxx_t + one_a * hxx
            ht = a * ht_t + one_a * ht

        return (
            self.lin_out(h),
            F.linear(hx, self.lin_out.weight),
            F.linear(hxx, self.lin_out.weight),
            F.linear(ht, self.lin_out.weight),
        )

    def forward_directional_jet(
        self,
        z: torch.Tensor,
        jx: torch.Tensor,
        dv: torch.Tensor,
        dvv: torch.Tensor,
        zt: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Arbitrary-d 2nd-order directional jet through PirateTrunk."""
        phi, a0, s1_0, c, s = self._rff_embed(z)
        px_parts: list[torch.Tensor] = []
        pv1_parts: list[torch.Tensor] = []
        pv2_parts: list[torch.Tensor] = []
        pt_parts: list[torch.Tensor] = []

        if self.lin_0 is not None:
            assert a0 is not None and s1_0 is not None
            w0t = self.lin_0.weight.t()
            s2_0 = -2.0 * a0 * s1_0
            s1e_0, s2e_0 = s1_0.unsqueeze(1), s2_0.unsqueeze(1)
            zx0 = jx @ w0t
            zv1_0 = dv @ w0t
            zv2_0 = dvv @ w0t
            zt0 = F.linear(zt, self.lin_0.weight)
            px_parts.append(s1e_0 * zx0)
            pv1_parts.append(s1e_0 * zv1_0)
            pv2_parts.append(s2e_0 * (zv1_0 * zv1_0) + s1e_0 * zv2_0)
            pt_parts.append(s1_0 * zt0)
        if self.n_ff > 0:
            assert c is not None and s is not None
            wt_b = self.b_ff.t()
            ce, se = c.unsqueeze(1), s.unsqueeze(1)
            qx = jx @ wt_b
            qv1 = dv @ wt_b
            qv2 = dvv @ wt_b
            qt = F.linear(zt, self.b_ff)
            px_parts.extend([-se * qx, ce * qx])
            pv1_parts.extend([-se * qv1, ce * qv1])
            pv2_parts.extend([-ce * (qv1 * qv1) - se * qv2, -se * (qv1 * qv1) + ce * qv2])
            pt_parts.extend([-s * qt, c * qt])

        phi_x = torch.cat(px_parts, dim=-1)
        phi_v1 = torch.cat(pv1_parts, dim=-1)
        phi_v2 = torch.cat(pv2_parts, dim=-1)
        phi_t = torch.cat(pt_parts, dim=-1)

        def _gate_dir(lin: nn.Linear, shift: torch.Tensor | None):
            wt = lin.weight.t()
            pre = lin(phi) if shift is None else lin(phi) + shift
            px = phi_x @ wt
            pv1 = phi_v1 @ wt
            pv2 = phi_v2 @ wt
            pt = F.linear(phi_t, lin.weight)
            a = torch.tanh(pre)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            s1e, s2e = s1.unsqueeze(1), s2.unsqueeze(1)
            return a, s1e * px, s1e * pv1, s2e * (pv1 * pv1) + s1e * pv2, s1 * pt

        u, ux, uv1, uv2, ut = _gate_dir(self.lin_u, c_u)
        v, vx, vv1, vv2, vt = _gate_dir(self.lin_v, c_v)
        d0, dx, dv1, dv2, dt = u - v, ux - vx, uv1 - vv1, uv2 - vv2, ut - vt
        d0e = d0.unsqueeze(1)

        h, hx, hv1, hv2, ht = phi, phi_x, phi_v1, phi_v2, phi_t
        for blk in self.blocks:
            w1t = blk.w1.weight.t()
            zf = blk.w1(h)
            zfx = hx @ w1t
            zfv1 = hv1 @ w1t
            zfv2 = hv2 @ w1t
            zft = F.linear(ht, blk.w1.weight)
            f = torch.tanh(zf)
            s1f = 1.0 - f * f
            s2f = -2.0 * f * s1f
            s1fe, s2fe, fe = s1f.unsqueeze(1), s2f.unsqueeze(1), f.unsqueeze(1)
            fx = s1fe * zfx
            fv1 = s1fe * zfv1
            fv2 = s2fe * (zfv1 * zfv1) + s1fe * zfv2
            ft = s1f * zft

            g = v + f * d0
            gx = vx + fx * d0e + fe * dx
            gv1 = vv1 + fv1 * d0e + fe * dv1
            gv2 = vv2 + fv2 * d0e + 2.0 * fv1 * dv1 + fe * dv2
            gt = vt + ft * d0 + f * dt

            w2t = blk.w2.weight.t()
            zh = blk.w2(g)
            zhx = gx @ w2t
            zhv1 = gv1 @ w2t
            zhv2 = gv2 @ w2t
            zht = F.linear(gt, blk.w2.weight)
            htil = torch.tanh(zh)
            s1h = 1.0 - htil * htil
            s2h = -2.0 * htil * s1h
            s1he, s2he = s1h.unsqueeze(1), s2h.unsqueeze(1)
            hx_t = s1he * zhx
            hv1_t = s1he * zhv1
            hv2_t = s2he * (zhv1 * zhv1) + s1he * zhv2
            ht_t = s1h * zht

            a = blk.alpha
            one_a = 1.0 - a
            h = a * htil + one_a * h
            hx = a * hx_t + one_a * hx
            hv1 = a * hv1_t + one_a * hv1
            hv2 = a * hv2_t + one_a * hv2
            ht = a * ht_t + one_a * ht

        wt_out = self.lin_out.weight.t()
        return (
            self.lin_out(h),
            hx @ wt_out,
            hv1 @ wt_out,
            hv2 @ wt_out,
            F.linear(ht, self.lin_out.weight),
        )

    def _reverse_adjoint_z_multihead(
        self,
        s1_0: torch.Tensor | None,
        c: torch.Tensor | None,
        s: torch.Tensor | None,
        d0: torch.Tensor,
        s1_u: torch.Tensor,
        s1_v: torch.Tensor,
        cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        w_read: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized reverse adjoint wrt z across M readout weight vectors w_read (N, M, r)."""
        h_adj = torch.matmul(w_read, self.lin_out.weight)
        u_adj = torch.zeros_like(h_adj)
        v_adj = torch.zeros_like(h_adj)
        d0_e = d0.unsqueeze(1)
        for blk, (f, s1f, s1h) in reversed(list(zip(self.blocks, cache))):
            a = blk.alpha
            dh_t = a * h_adj
            dh_in = (1.0 - a) * h_adj
            dg = F.linear(dh_t * s1h.unsqueeze(1), blk.w2.weight.t())
            f_e = f.unsqueeze(1)
            u_adj = u_adj + dg * f_e
            v_adj = v_adj + dg * (1.0 - f_e)
            df = dg * d0_e
            h_adj = dh_in + F.linear(df * s1f.unsqueeze(1), blk.w1.weight.t())

        phi_adj = (
            h_adj
            + F.linear(u_adj * s1_u.unsqueeze(1), self.lin_u.weight.t())
            + F.linear(v_adj * s1_v.unsqueeze(1), self.lin_v.weight.t())
        )
        grad_z: torch.Tensor | None = None
        if self.lin_0 is not None:
            assert s1_0 is not None
            d_lin = phi_adj[..., : self.n_lin] * s1_0.unsqueeze(1)
            grad_z = F.linear(d_lin, self.lin_0.weight.t())
        if self.n_ff > 0:
            assert c is not None and s is not None
            dc = phi_adj[..., self.n_lin : self.n_lin + self.n_ff]
            ds = phi_adj[..., self.n_lin + self.n_ff :]
            dq = -s.unsqueeze(1) * dc + c.unsqueeze(1) * ds
            g_ff = F.linear(dq, self.b_ff.t())
            grad_z = g_ff if grad_z is None else (grad_z + g_ff)
        assert grad_z is not None
        return grad_z

    def grad_forward_and_adjoint_multihead(
        self,
        z: torch.Tensor,
        w_read: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """O(1) forward + batched reverse adjoint returning (out (N,r), grad_z_m (N,M,in_dim))."""
        phi, _, s1_0, c, s = self._rff_embed(z)
        u = torch.tanh(self.lin_u(phi) if c_u is None else self.lin_u(phi) + c_u)
        v = torch.tanh(self.lin_v(phi) if c_v is None else self.lin_v(phi) + c_v)
        s1_u, s1_v = 1.0 - u * u, 1.0 - v * v
        d0 = u - v
        h = phi
        cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            f = torch.tanh(blk.w1(h))
            s1f = 1.0 - f * f
            g = v + f * d0
            htil = torch.tanh(blk.w2(g))
            s1h = 1.0 - htil * htil
            cache.append((f, s1f, s1h))
            a = blk.alpha
            h = a * htil + (1.0 - a) * h
        out = self.lin_out(h)
        grad_z_m = self._reverse_adjoint_z_multihead(s1_0, c, s, d0, s1_u, s1_v, cache, w_read)
        return out, grad_z_m

    def grad_forward_and_adjoint(
        self,
        z: torch.Tensor,
        b_vec: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, grad_z_m = self.grad_forward_and_adjoint_multihead(z, b_vec.unsqueeze(1), c_u=c_u, c_v=c_v)
        return out, grad_z_m.squeeze(1)

    def stde_forward_and_adjoint_multihead(
        self,
        z: torch.Tensor,
        dv_z: torch.Tensor,
        dv2_z: torch.Tensor,
        zt: torch.Tensor,
        w_read: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) STDE K-probe jet + M-head reverse adjoint -> (out, d1_m, d2_m, grad_z_m, ht_out)."""
        n_pts, k_probes, in_dim = dv_z.shape
        dv1_f = dv_z.reshape(n_pts * k_probes, in_dim)
        dv2_f = dv2_z.reshape(n_pts * k_probes, in_dim)

        phi, a0, s1_0, c, s = self._rff_embed(z)
        pv1_parts: list[torch.Tensor] = []
        pv2_parts: list[torch.Tensor] = []
        pt_parts: list[torch.Tensor] = []
        if self.lin_0 is not None:
            assert a0 is not None and s1_0 is not None
            s2_0 = -2.0 * a0 * s1_0
            s1_0k = s1_0.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2_0k = s2_0.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            zv1_0 = F.linear(dv1_f, self.lin_0.weight)
            zv2_0 = F.linear(dv2_f, self.lin_0.weight)
            zt_0 = F.linear(zt, self.lin_0.weight)
            pv1_parts.append(s1_0k * zv1_0)
            pv2_parts.append(s2_0k * (zv1_0 * zv1_0) + s1_0k * zv2_0)
            pt_parts.append(s1_0 * zt_0)
        if self.n_ff > 0:
            assert c is not None and s is not None
            qv1 = F.linear(dv1_f, self.b_ff)
            qv2 = F.linear(dv2_f, self.b_ff)
            qt = F.linear(zt, self.b_ff)
            ck = c.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            sk = s.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            pv1_parts.extend([-sk * qv1, ck * qv1])
            pv2_parts.extend([-ck * (qv1 * qv1) - sk * qv2, -sk * (qv1 * qv1) + ck * qv2])
            pt_parts.extend([-s * qt, c * qt])

        phi_v1 = torch.cat(pv1_parts, dim=-1)
        phi_v2 = torch.cat(pv2_parts, dim=-1)
        phi_t = torch.cat(pt_parts, dim=-1)

        def _gate(lin: nn.Linear, shift: torch.Tensor | None):
            pre = lin(phi) if shift is None else lin(phi) + shift
            a = torch.tanh(pre)
            s1 = 1.0 - a * a
            s2 = -2.0 * a * s1
            zv1 = F.linear(phi_v1, lin.weight)
            zv2 = F.linear(phi_v2, lin.weight)
            zvt = F.linear(phi_t, lin.weight)
            s1k = s1.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2k = s2.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            return a, s1k * zv1, s2k * (zv1 * zv1) + s1k * zv2, s1 * zvt, s1

        u, uv1, uv2, ut, s1_u = _gate(self.lin_u, c_u)
        v, vv1, vv2, vt, s1_v = _gate(self.lin_v, c_v)
        d0, dv1, dv2, dt = u - v, uv1 - vv1, uv2 - vv2, ut - vt
        d0k = d0.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)

        h, hv1, hv2, ht = phi, phi_v1, phi_v2, phi_t
        cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            zf = blk.w1(h)
            zfv1 = F.linear(hv1, blk.w1.weight)
            zfv2 = F.linear(hv2, blk.w1.weight)
            zft = F.linear(ht, blk.w1.weight)
            f = torch.tanh(zf)
            s1f = 1.0 - f * f
            s2f = -2.0 * f * s1f
            fk = f.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s1fk = s1f.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2fk = s2f.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            fv1 = s1fk * zfv1
            fv2 = s2fk * (zfv1 * zfv1) + s1fk * zfv2
            ft = s1f * zft

            g = v + f * d0
            gv1 = vv1 + fv1 * d0k + fk * dv1
            gv2 = vv2 + fv2 * d0k + 2.0 * fv1 * dv1 + fk * dv2
            gt = vt + ft * d0 + f * dt

            zh = blk.w2(g)
            zhv1 = F.linear(gv1, blk.w2.weight)
            zhv2 = F.linear(gv2, blk.w2.weight)
            zht = F.linear(gt, blk.w2.weight)
            htil = torch.tanh(zh)
            s1h = 1.0 - htil * htil
            s2h = -2.0 * htil * s1h
            s1hk = s1h.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            s2hk = s2h.unsqueeze(1).expand(-1, k_probes, -1).reshape(n_pts * k_probes, -1)
            hv1_t = s1hk * zhv1
            hv2_t = s2hk * (zhv1 * zhv1) + s1hk * zhv2
            ht_t = s1h * zht

            cache.append((f, s1f, s1h))
            a = blk.alpha
            one_a = 1.0 - a
            h = a * htil + one_a * h
            hv1 = a * hv1_t + one_a * hv1
            hv2 = a * hv2_t + one_a * hv2
            ht = a * ht_t + one_a * ht

        out = self.lin_out(h)
        hv1_k = F.linear(hv1, self.lin_out.weight).view(n_pts, k_probes, -1)
        hv2_k = F.linear(hv2, self.lin_out.weight).view(n_pts, k_probes, -1)
        ht_out = F.linear(ht, self.lin_out.weight)
        grad_z_m = self._reverse_adjoint_z_multihead(s1_0, c, s, d0, s1_u, s1_v, cache, w_read)
        d1_m = torch.einsum("nmr,nkr->nkm", w_read, hv1_k)
        d2_m = torch.einsum("nmr,nkr->nkm", w_read, hv2_k)
        return out, d1_m, d2_m, grad_z_m, ht_out

    def stde_forward_and_adjoint(
        self,
        z: torch.Tensor,
        dv_z: torch.Tensor,
        dv2_z: torch.Tensor,
        zt: torch.Tensor,
        b_vec: torch.Tensor,
        c_u: torch.Tensor | None = None,
        c_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) STDE K-probe directional jet + single-head reverse adjoint wrt z for PirateTrunk."""
        out, d1_m, d2_m, grad_z_m, ht_out = self.stde_forward_and_adjoint_multihead(
            z, dv_z, dv2_z, zt, b_vec.unsqueeze(1), c_u=c_u, c_v=c_v
        )
        return out, d1_m.squeeze(-1), d2_m.squeeze(-1), grad_z_m.squeeze(1), ht_out


def build_branch_and_trunk(
    branch_input_dim: int,
    trunk_in_dim: int,
    branch_hidden_dims: list[int],
    trunk_hidden_dims: list[int],
    latent_dim_r: int,
    activation: str = "tanh",
    use_gated_mlp: bool = False,
    n_heads: int = 1,
    use_pirate_trunk: bool = False,
    pirate_rff_sigma: float = 1.0,
    pirate_n_lin: int = 44,
    macro_offset: int = 0,
) -> tuple[nn.Module, nn.Module]:
    """Build parameter-matched Branch and Trunk (MLP, GatedModMLP, or Split PirateTrunk)."""
    n_heads = int(n_heads)
    if n_heads < 1:
        raise ValueError(f"n_heads must be >= 1, got {n_heads}.")
    if n_heads > 1 and latent_dim_r % n_heads != 0:
        raise ValueError(f"latent_dim_r ({latent_dim_r}) must be divisible by n_heads ({n_heads}).")
    head_meta = 1 if n_heads == 1 else (2 * n_heads)
    if use_pirate_trunk:
        trunk = PirateTrunk(
            trunk_in_dim,
            int(trunk_hidden_dims[0]),
            latent_dim_r,
            n_blocks=2,
            sigma_ff=float(pirate_rff_sigma),
            n_lin=int(pirate_n_lin),
            macro_offset=int(macro_offset),
        )
        b_out_dim = latent_dim_r + head_meta + 2 * trunk.hidden_width
        branch = MLP(branch_input_dim, branch_hidden_dims, b_out_dim, activation)
    elif use_gated_mlp:
        trunk = GatedModMLP(trunk_in_dim, trunk_hidden_dims, latent_dim_r, activation)
        b_out_dim = latent_dim_r + head_meta + 2 * trunk.hidden_width
        branch = MLP(branch_input_dim, branch_hidden_dims, b_out_dim, activation)
    else:
        if n_heads > 1:
            raise ValueError("Multi-head LSE requires use_gated_mlp=True or use_pirate_trunk=True.")
        trunk = MLP(trunk_in_dim, trunk_hidden_dims, latent_dim_r, activation)
        branch = MLP(branch_input_dim, branch_hidden_dims, latent_dim_r + 1, activation)
    return branch, trunk


def unpack_branch_output(
    b_out: torch.Tensor,
    latent_dim_r: int,
    use_gated_mlp: bool,
    trunk: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Split single-head branch embedding into (dot_weights, scalar_bias, c_u, c_v)."""
    if use_gated_mlp or isinstance(trunk, PirateTrunk):
        assert isinstance(trunk, (GatedModMLP, PirateTrunk))
        w = trunk.hidden_width
        bv = b_out[:, :latent_dim_r]
        bias = b_out[:, latent_dim_r : latent_dim_r + 1]
        c_u = b_out[:, latent_dim_r + 1 : latent_dim_r + 1 + w]
        c_v = b_out[:, latent_dim_r + 1 + w : latent_dim_r + 1 + 2 * w]
        return bv, bias, c_u, c_v
    return b_out[:, :-1], b_out[:, -1:], None, None


def unpack_multihead_branch_output(
    b_out: torch.Tensor,
    latent_dim_r: int,
    n_heads: int,
    use_gated_mlp: bool,
    trunk: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Split multi-head branch output into shared-core + residual readout (w_read (N,M,r), bias_m, log_pi, c_u, c_v)."""
    if n_heads == 1:
        bv, bias, c_u, c_v = unpack_branch_output(b_out, latent_dim_r, use_gated_mlp, trunk)
        log_pi = torch.zeros_like(bias)
        return bv.unsqueeze(1), bias, log_pi, c_u, c_v
    assert isinstance(trunk, (GatedModMLP, PirateTrunk))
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


def combine_lse_potentials(
    v_m: torch.Tensor,
    log_pi: torch.Tensor,
    eps: torch.Tensor,
    clamp_min_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute caustic-aware LSE quasi-potential V_hat and Boltzmann weights gamma_m (N, M)."""
    eps_safe = torch.clamp(eps, min=1e-4)
    v_min = torch.min(v_m, dim=-1, keepdim=True).values
    u_shift = log_pi - (v_m - v_min) / eps_safe
    v_raw = v_min - eps_safe * torch.logsumexp(u_shift, dim=-1, keepdim=True)
    v_hat = torch.clamp(v_raw, min=0.0) if clamp_min_zero else v_raw
    gamma = F.softmax(u_shift, dim=-1)
    return v_hat, gamma


def normalize_params(xi: torch.Tensor) -> torch.Tensor:
    """Normalize 4D parameter vector [alpha, gamma, eps, x_b] to O(1) range."""
    alpha = (xi[:, 0:1] - 1.15) / 0.35
    gamma = xi[:, 1:2] / 0.06
    log_eps = (torch.log(torch.clamp(xi[:, 2:3], min=1e-4)) - (-2.70)) / 0.80
    xb = (xi[:, 3:4] + 0.04) / 0.04
    return torch.cat([alpha, gamma, log_eps, xb], dim=-1)


def dual_boundary_coord_jet(
    x: torch.Tensor,
    x_b: torch.Tensor,
    x_left: float = -1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute u(x) = d - d^2/(2L) and exact (u, u_x, u_xx, L/2)."""
    length = torch.clamp(x_b - x_left, min=1e-4)
    d = x_b - x
    u = d - 0.5 * (d * d) / length
    u_x = -(x - x_left) / length
    u_xx = -1.0 / length
    return u, u_x, u_xx, 0.5 * length


def trunk_features_jet(
    u: torch.Tensor,
    u_x: torch.Tensor,
    u_xx: torch.Tensor,
    u_max: torch.Tensor,
    t: torch.Tensor,
    eps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build smooth C^inf multiscale trunk features for linear BKE baseline."""
    t_safe = torch.clamp(t, min=1e-4)
    eps_safe = torch.clamp(eps, min=1e-4)

    inv_umax = 1.0 / u_max
    inv_sq_eps = 1.0 / torch.sqrt(eps_safe)
    inv_sq_2t = 1.0 / torch.sqrt(2.0 * t_safe)
    zeros = torch.zeros_like(u)

    z = torch.cat(
        [
            u * inv_umax,
            u * inv_sq_eps,
            u * inv_sq_2t,
            (torch.log(t_safe) + 0.70) / 1.50,
            t_safe / 5.0,
        ],
        dim=-1,
    )
    scale_x = torch.cat([inv_umax, inv_sq_eps, inv_sq_2t, zeros, zeros], dim=-1)
    zx = u_x * scale_x
    zxx = u_xx * scale_x
    zt = torch.cat(
        [
            zeros,
            zeros,
            -0.5 * u * inv_sq_2t / t_safe,
            1.0 / (1.50 * t_safe),
            torch.full_like(t_safe, 0.2),
        ],
        dim=-1,
    )
    return z, zx, zxx, zt


def v_bm_jet(
    x: torch.Tensor,
    t: torch.Tensor,
    eps: torch.Tensor,
    xb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Brownian-motion Cole-Hopf singular solution V_BM = -eps * log erfc(d / sqrt(2 eps t)).

    Satisfies -dV_BM/dt + (eps/2) d^2V_BM/dx^2 - 0.5 (dV_BM/dx)^2 == 0 identically.
    Returns (V_BM, dV_BM/dx, d^2V_BM/dx^2, dV_BM/dt).
    """
    t_s = torch.clamp(t, min=1e-4)
    d = torch.clamp(xb - x, min=0.0)
    zeta = d / torch.sqrt(eps * t_s)
    log_erfc = math.log(2.0) + _log_ndtr_torch(-zeta)
    v_bm = torch.clamp(-eps * log_erfc, min=0.0)

    small = zeta < 18.0
    zeta_s = torch.where(small, zeta, torch.zeros_like(zeta))
    mills_s = torch.exp(-0.5 * zeta_s * zeta_s - 0.5 * math.log(2.0 * math.pi) - _log_ndtr_torch(-zeta_s))
    z_l = torch.where(small, torch.full_like(zeta, 18.0), zeta)
    inv2 = 1.0 / (z_l * z_l)
    mills_l = z_l * (1.0 + inv2 - 2.0 * inv2 * inv2 + 10.0 * inv2 * inv2 * inv2)
    mills = torch.where(small, mills_s, mills_l)

    vx_bm = -torch.sqrt(eps / t_s) * mills
    vt_bm = 0.5 * (d / t_s) * vx_bm
    vxx_bm = (2.0 * vt_bm + vx_bm * vx_bm) / eps
    return v_bm, vx_bm, vxx_bm, vt_bm


class LDPI_DeepONet(nn.Module):
    """Singularity-Subtracted Cole-Hopf Physics-Informed DeepONet.

    Decomposes V_hat = V_BM(x, t; eps, x_b) + W_tilde(x, t; xi), where:
        W_tilde(x, t; xi) = (U(x_b) - U(x)) exp(-t) + (1 - exp(-2t)) d(x) g_Phi(x, t; xi).
    Satisfies V_hat(x_b, t) == 0 identically and cancels all 1/t and 1/t^2 short-time singularities.
    """

    def __init__(
        self,
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
        x_left: float = -1.5,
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
        self.x_left = x_left
        self.hard_boundary_ansatz = hard_boundary_ansatz
        self.latent_dim_r = latent_dim_r
        self.use_gated_mlp = use_gated_mlp or use_pirate_trunk
        self.n_heads = int(n_heads)
        self.use_pirate_trunk = bool(use_pirate_trunk)

        self.branch, self.trunk = build_branch_and_trunk(
            branch_input_dim,
            5,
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

    def _perturbation_features(
        self,
        eps: torch.Tensor,
        xb: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d = xb - x
        zeros = torch.zeros_like(d)
        ones_neg = -torch.ones_like(d)
        inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(eps, min=1e-4))
        t_s = torch.clamp(t, min=1e-4)

        z = torch.cat(
            [d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75],
            dim=-1,
        )
        zx = torch.cat([ones_neg / 1.5, ones_neg * inv_sq_eps / 6.0, zeros, zeros, -ones_neg / 0.75], dim=-1)
        zxx = torch.zeros_like(z)
        zt = torch.cat([zeros, zeros, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zeros], dim=-1)
        return z, zx, zxx, zt

    def _w_components(
        self,
        xi: torch.Tensor,
        x: torch.Tensor,
        t_s: torch.Tensor,
        g: torch.Tensor,
        gx: torch.Tensor,
        gxx: torch.Tensor,
        gt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha, gamma, _, xb = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3], xi[:, 3:4]
        d = xb - x
        u_x = alpha * (0.25 * x**4 - 0.5 * x**2) - gamma * x
        u_xb = alpha * (0.25 * xb**4 - 0.5 * xb**2) - gamma * xb
        w0 = u_xb - u_x
        w0_x = -alpha * (x**3 - x) + gamma
        w0_xx = -alpha * (3.0 * x**2 - 1.0)
        dec = torch.exp(-t_s)
        tau = 1.0 - torch.exp(-2.0 * t_s)
        tau_t = 2.0 * torch.exp(-2.0 * t_s)

        if self.hard_boundary_ansatz:
            dg = d * g
            dg_x = -g + d * gx
            dg_xx = -2.0 * gx + d * gxx
            dg_t = d * gt
        else:
            dg, dg_x, dg_xx, dg_t = g, gx, gxx, gt

        w = w0 * dec + tau * dg
        wx = w0_x * dec + tau * dg_x
        wxx = w0_xx * dec + tau * dg_xx
        wt = -w0 * dec + tau_t * dg + tau * dg_t
        return w, wx, wxx, wt

    def forward_w_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return effective perturbation (W_tilde, dW/dx, d^2W/dx^2, dW/dt) for 1D single or multi-head LSE."""
        t_s = torch.clamp(t, min=1e-4)
        z, zx, zxx, zt = self._perturbation_features(xi[:, 2:3], xi[:, 3:4], x, t_s)
        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            if self.use_gated_mlp:
                assert isinstance(self.trunk, (GatedModMLP, PirateTrunk))
                h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=c_u, c_v=c_v)
            else:
                h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt)
            g = torch.sum(bv * h, dim=-1, keepdim=True) + b_bias
            gx = torch.sum(bv * hx, dim=-1, keepdim=True)
            gxx = torch.sum(bv * hxx, dim=-1, keepdim=True)
            gt = torch.sum(bv * ht, dim=-1, keepdim=True)
            return self._w_components(xi, x, t_s, g, gx, gxx, gt)

        _, _, _, gamma, w_m, wx_m, wxx_m, wt_m, v_bm = self.forward_multihead_w_jet_with_branch(
            b_out, xi, x, t_s, clamp_sheets=False
        )
        v_raw_m = v_bm + w_m
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        _, log_pi, _, _ = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )[1:]
        v_mix, _ = combine_lse_potentials(v_raw_m, log_pi, eps, clamp_min_zero=False)
        w = v_mix - v_bm
        wx = torch.sum(gamma * wx_m, dim=-1, keepdim=True)
        var_w = torch.sum(gamma * (wx_m * wx_m), dim=-1, keepdim=True) - wx * wx
        wxx = torch.sum(gamma * wxx_m, dim=-1, keepdim=True) - var_w / eps
        wt = torch.sum(gamma * wt_m, dim=-1, keepdim=True)
        return w, wx, wxx, wt

    def forward_multihead_w_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        clamp_sheets: bool = True,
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
        """Return (v_hat, vx_hat, vt_hat, gamma, w_m, wx_m, wxx_m, wt_m, v_bm) across M LSE sheets."""
        t_s = torch.clamp(t, min=1e-4)
        eps, xb = xi[:, 2:3], xi[:, 3:4]
        z, zx, zxx, zt = self._perturbation_features(eps, xb, x, t_s)
        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        if self.use_gated_mlp:
            assert isinstance(self.trunk, (GatedModMLP, PirateTrunk))
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=c_u, c_v=c_v)
        else:
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt)

        g_m = torch.einsum("nmr,nr->nm", w_read, h) + bias_m
        gx_m = torch.einsum("nmr,nr->nm", w_read, hx)
        gxx_m = torch.einsum("nmr,nr->nm", w_read, hxx)
        gt_m = torch.einsum("nmr,nr->nm", w_read, ht)

        w_m, wx_m, wxx_m, wt_m = self._w_components(xi, x, t_s, g_m, gx_m, gxx_m, gt_m)
        v_bm, vx_bm, _, vt_bm = v_bm_jet(x, t_s, eps, xb)
        v_raw_m = v_bm + w_m
        if clamp_sheets:
            active_m = v_raw_m > 0.0
            v_m = torch.clamp(v_raw_m, min=0.0)
            v_hat, gamma = combine_lse_potentials(v_m, log_pi, eps)
            vx_m_tot = torch.where(active_m, vx_bm + wx_m, torch.zeros_like(wx_m))
            vt_m_tot = torch.where(active_m, vt_bm + wt_m, torch.zeros_like(wt_m))
            vx_hat = torch.sum(gamma * vx_m_tot, dim=-1, keepdim=True)
            vt_hat = torch.sum(gamma * vt_m_tot, dim=-1, keepdim=True)
        else:
            v_hat, gamma = combine_lse_potentials(v_raw_m, log_pi, eps, clamp_min_zero=False)
            vx_hat = vx_bm + torch.sum(gamma * wx_m, dim=-1, keepdim=True)
            vt_hat = vt_bm + torch.sum(gamma * wt_m, dim=-1, keepdim=True)
        return v_hat, vx_hat, vt_hat, gamma, w_m, wx_m, wxx_m, wt_m, v_bm

    def forward_jet_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return total (V_hat, dV/dx, d^2V/dx^2, dV/dt) = V_BM + W_tilde."""
        if self.n_heads == 1:
            w, wx, wxx, wt = self.forward_w_jet_with_branch(b_out, xi, x, t)
            v_bm, vx_bm, vxx_bm, vt_bm = v_bm_jet(x, t, xi[:, 2:3], xi[:, 3:4])
            v_raw = v_bm + w
            active = v_raw > 0.0
            v = torch.clamp(v_raw, min=0.0)
            zero = torch.zeros_like(v)
            return (
                v,
                torch.where(active, vx_bm + wx, zero),
                torch.where(active, vxx_bm + wxx, zero),
                torch.where(active, vt_bm + wt, zero),
            )
        v_hat, vx_hat, vt_hat, gamma, w_m, wx_m, wxx_m, _, v_bm = self.forward_multihead_w_jet_with_branch(
            b_out, xi, x, t, clamp_sheets=True
        )
        _, vx_bm, vxx_bm, _ = v_bm_jet(x, t, xi[:, 2:3], xi[:, 3:4])
        active_m = (v_bm + w_m) > 0.0
        vx_m_tot = torch.where(active_m, vx_bm + wx_m, torch.zeros_like(wx_m))
        vxx_m_tot = torch.where(active_m, vxx_bm + wxx_m, torch.zeros_like(wxx_m))
        var_tot = torch.sum(gamma * (vx_m_tot * vx_m_tot), dim=-1, keepdim=True) - vx_hat * vx_hat
        vxx_hat = torch.sum(gamma * vxx_m_tot, dim=-1, keepdim=True) - var_tot / torch.clamp(xi[:, 2:3], min=1e-4)
        return v_hat, vx_hat, vxx_hat, vt_hat

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate total quasi-potential V_hat >= 0 with V_hat(x_b, t) == 0."""
        alpha, gamma_p, eps, xb = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3], xi[:, 3:4]
        d = xb - x
        t_s = torch.clamp(t, min=1e-4)
        z, _, _, _ = self._perturbation_features(eps, xb, x, t_s)
        u_x = alpha * (0.25 * x**4 - 0.5 * x**2) - gamma_p * x
        u_xb = alpha * (0.25 * xb**4 - 0.5 * xb**2) - gamma_p * xb
        w0 = u_xb - u_x
        v_bm, _, _, _ = v_bm_jet(x, t_s, eps, xb)

        if self.n_heads == 1:
            bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, self.use_gated_mlp, self.trunk)
            t_vec = self.trunk(z, c_u=c_u, c_v=c_v) if self.use_gated_mlp else self.trunk(z)
            g = torch.sum(bv * t_vec, dim=-1, keepdim=True) + b_bias
            dg = d * g if self.hard_boundary_ansatz else g
            w = w0 * torch.exp(-t_s) + (1.0 - torch.exp(-2.0 * t_s)) * dg
            return torch.clamp(v_bm + w, min=0.0)

        w_read, bias_m, log_pi, c_u, c_v = unpack_multihead_branch_output(
            b_out, self.latent_dim_r, self.n_heads, self.use_gated_mlp, self.trunk
        )
        t_vec = self.trunk(z, c_u=c_u, c_v=c_v)
        g_m = torch.einsum("nmr,nr->nm", w_read, t_vec) + bias_m
        dg_m = d * g_m if self.hard_boundary_ansatz else g_m
        w_m = w0 * torch.exp(-t_s) + (1.0 - torch.exp(-2.0 * t_s)) * dg_m
        v_m = torch.clamp(v_bm + w_m, min=0.0)
        v_hat, _ = combine_lse_potentials(v_m, log_pi, eps)
        return v_hat

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(normalize_params(xi))
        return self.forward_with_branch(b_out, xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        v_hat = self.forward(xi, x, t)
        return torch.exp(-v_hat / xi[:, 2:3])

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self.branch(normalize_params(xi))
            eps = xi[:, 2:3]
            if self.n_heads == 1:
                w, _, _, wt = self.forward_w_jet_with_branch(b_out, xi, x, t)
                v_bm, _, _, vt_bm = v_bm_jet(x, t, eps, xi[:, 3:4])
                v_raw = v_bm + w
                pf = torch.exp(-torch.clamp(v_raw, min=0.0) / eps)
                pdf = torch.clamp(-(pf / eps) * (vt_bm + wt), min=0.0)
                return torch.where(v_raw > 0.0, pdf, torch.zeros_like(pdf))
            v_hat, _, vt_hat, _, _, _, _, _, _ = self.forward_multihead_w_jet_with_branch(b_out, xi, x, t)
            pf = torch.exp(-v_hat / eps)
            pdf = torch.clamp(-(pf / eps) * vt_hat, min=0.0)
            return torch.where(v_hat > 0.0, pdf, torch.zeros_like(pdf))


class VanillaBKE_PIDeepONet(nn.Module):
    """Fair linear-domain BKE PI-DeepONet baseline using Lagaris hard-BC lifting.

    Pf_hat(x, t; xi) = exp(-6 * u(x)) + u(x) * g(x, t; xi),
    ensuring Pf(x_b, t)=1, dPf/dx(x_left, t)=0, and unconstrained dynamic range inside D.
    """

    def __init__(
        self,
        branch_input_dim: int = 4,
        branch_hidden_dims: list[int] | None = None,
        trunk_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
        x_left: float = -1.5,
    ) -> None:
        super().__init__()
        b_hidden = branch_hidden_dims or [128, 128, 128]
        t_hidden = trunk_hidden_dims or [128, 128, 128]
        self.x_left = x_left
        self.branch = MLP(branch_input_dim, b_hidden, latent_dim_r + 1, activation)
        self.trunk = MLP(5, t_hidden, latent_dim_r, activation)

    def forward_with_branch(
        self,
        b_out: torch.Tensor,
        eps: torch.Tensor,
        xb: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        u, u_x, u_xx, u_max = dual_boundary_coord_jet(x, xb, self.x_left)
        z, _, _, _ = trunk_features_jet(u, u_x, u_xx, u_max, t, eps)
        t_vec = self.trunk(z)
        g = torch.sum(b_out[:, :-1] * t_vec, dim=-1, keepdim=True) + b_out[:, -1:]
        return torch.exp(-6.0 * u) + u * g

    def forward_jet_with_branch(
        self,
        b_out: torch.Tensor,
        eps: torch.Tensor,
        xb: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact (Pf_hat, dPf/dx, d^2Pf/dx^2, dPf/dt) via analytical 2nd-order jet."""
        u, u_x, u_xx, u_max = dual_boundary_coord_jet(x, xb, self.x_left)
        z, zx, zxx, zt = trunk_features_jet(u, u_x, u_xx, u_max, t, eps)
        h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt)

        b_vec = b_out[:, :-1]
        g = torch.sum(b_vec * h, dim=-1, keepdim=True) + b_out[:, -1:]
        g_x = torch.sum(b_vec * hx, dim=-1, keepdim=True)
        g_xx = torch.sum(b_vec * hxx, dim=-1, keepdim=True)
        g_t = torch.sum(b_vec * ht, dim=-1, keepdim=True)

        phi = torch.exp(-6.0 * u)
        phi_x = -6.0 * u_x * phi
        phi_xx = (-6.0 * u_xx + 36.0 * (u_x * u_x)) * phi

        pf = phi + u * g
        pf_x = phi_x + u_x * g + u * g_x
        pf_xx = phi_xx + u_xx * g + 2.0 * u_x * g_x + u * g_xx
        pf_t = u * g_t
        return pf, pf_x, pf_xx, pf_t

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(normalize_params(xi))
        return self.forward_with_branch(b_out, xi[:, 2:3], xi[:, 3:4], x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(xi, x, t), 0.0, 1.0)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self.branch(normalize_params(xi))
            pf, _, _, pf_t = self.forward_jet_with_branch(b_out, xi[:, 2:3], xi[:, 3:4], x, t)
            valid = (pf >= 0.0) & (pf <= 1.0)
            return torch.where(valid, torch.clamp(pf_t, min=0.0), torch.zeros_like(pf_t))
