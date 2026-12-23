"""Frontier 2024-2026 parameter-matched baselines across B1-B4.

Includes:
  1. PirateNet_BKE (Wang et al., JMLR 2024): Random Fourier features + U/V gates
     + residual adaptive blocks (alpha_l=0 init) + RBA weights on linear BKE.
  2. CE_HJB (Uribe et al., 2020 + Cole-Hopf HJB): Parameter-conditioned GatedModMLP
     in log-HJB space with adaptive Cross-Entropy Gaussian drift importance sampling.
  3. Score_LogPDE (Hu et al., 2024): Unscaled log-probability Score-PDE operator
     L_Phi <= 0 solving the exact logarithmic Kolmogorov PDE with GatedModMLP.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import (
    MLP,
    PirateBlock,
    PirateTrunk,
    build_branch_and_trunk,
    dual_boundary_coord_jet,
    trunk_features_jet,
    unpack_branch_output,
    v_bm_jet,
)
from src.models_2d import _disk_boundary_features_jet
from src.models_nd import (
    LDPI_DeepONetND,
    _slab_features_nd,
    _trunk_directional_inputs,
    _trunk_grad_x_from_grad_z,
    _trunk_stde_forward_and_adjoint,
    _trunk_t_jet,
)
from src.models_rul_2d import _rect_rul_features_jet
from src.physics import DoubleWellDomain, drift_np, drift_torch, sample_parameters
from src.physics_2d import Duffing2DDomain, drift_2d_np, drift_2d_torch, sample_parameters_2d
from src.physics_nd import CoupledChainDomain, build_sigma_nd_np, build_sigma_nd_torch, drift_nd_np, drift_nd_torch, sample_parameters_nd
from src.physics_rul_2d import RUL2DDomain, drift_rul_2d_np, drift_rul_2d_torch, sample_parameters_rul_2d
from src.strong_baselines import (
    LogHJB_DONIS,
    _draw_uniform_and_ic,
    _draw_uniform_and_ic_v,
    _norm_xi,
    _persistent_ic_pool,
    _varadhan_ic_and_bc,
)
from src.utils import EMAModel


class PirateNet_BKE(nn.Module):
    """Parameter-matched (~73k) PirateNet (Wang et al., JMLR 2024) linear-BKE DeepONet + RBA."""

    def __init__(
        self,
        bench: str,
        domain: Any,
        trunk_width: int = 76,
        branch_hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
    ) -> None:
        super().__init__()
        self.bench = bench
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        trunk_in = (getattr(domain, "d", 1) + 7) if bench == "b4" else {"b1": 5, "b2": 8, "b3": 8}[bench]
        self.trunk = PirateTrunk(trunk_in, trunk_width, latent_dim_r, n_blocks=2, sigma_ff=1.0)
        b_hidden = branch_hidden_dims or [84, 84, 84]
        self.branch = MLP(4, b_hidden, latent_dim_r + 1 + 2 * trunk_width, activation="tanh")
        if bench == "b4":
            self.register_buffer("sigma_mat", build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr))

    def _encode(self, xi: torch.Tensor) -> torch.Tensor:
        return self.branch(_norm_xi(self.bench, xi))

    def _unpack(self, b_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r = self.latent_dim_r
        w = self.trunk.hidden_width
        return b_out[:, :r], b_out[:, r : r + 1], b_out[:, r + 1 : r + 1 + w], b_out[:, r + 1 + w : r + 1 + 2 * w]

    def _eval_g(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bv, bias, cu, cv = self._unpack(b_out)
        t_s = torch.clamp(t, min=1e-4)
        if self.bench == "b1":
            u, ux, uxx, u_max = dual_boundary_coord_jet(x, xi[:, 3:4], self.domain.x_left)
            z, _, _, _ = trunk_features_jet(u, ux, uxx, u_max, t_s, xi[:, 2:3])
            lift_u = u
        elif self.bench == "b2":
            psi, _, _, _, z, _, _, _, _, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            lift_u = psi * inv_r
        elif self.bench == "b3":
            _, z, _, _, _, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            lift_u = (xi[:, 3:4] - x[:, 0:1]) / torch.clamp(xi[:, 3:4] - self.domain.x1_min, min=1e-3)
        else:
            _, _, _, _, _, _, _, z, _ = _slab_features_nd(xi, x, t_s, self.domain)
            lift_u = torch.zeros_like(t_s)
        h = self.trunk(z, c_u=cu, c_v=cv)
        g = torch.sum(bv * h, dim=-1, keepdim=True) + bias
        return g, lift_u

    def forward_with_branch(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        g, lift_u = self._eval_g(b_out, xi, x, t)
        if self.bench == "b4":
            return torch.sigmoid(g)
        c = 6.0 if self.bench == "b1" else 5.0
        return torch.exp(-c * lift_u) + lift_u * g

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode(xi), xi, x, t)

    def bke_residual_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, cu, cv = self._unpack(b_out)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            u, ux, uxx, u_max = dual_boundary_coord_jet(x, xi[:, 3:4], self.domain.x_left)
            z, zx, zxx, zt = trunk_features_jet(u, ux, uxx, u_max, t_s, eps)
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx, gxx, gt = torch.sum(bv * hx, -1, True), torch.sum(bv * hxx, -1, True), torch.sum(bv * ht, -1, True)
            phi = torch.exp(-6.0 * u)
            pf_x = -6.0 * ux * phi + ux * g + u * gx
            pf_xx = (-6.0 * uxx + 36.0 * ux * ux) * phi + uxx * g + 2.0 * ux * gx + u * gxx
            return -(u * gt) + drift_torch(x, xi) * pf_x + 0.5 * eps * pf_xx, None, None

        if self.bench == "b2":
            psi, px1, px2, px22, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            u, ux1, ux2, ux22 = psi * inv_r, px1 * inv_r, px2 * inv_r, px22 * inv_r
            phi = torch.exp(-5.0 * u)
            pf_x1 = -5.0 * ux1 * phi + ux1 * g + u * gx1
            pf_x2 = -5.0 * ux2 * phi + ux2 * g + u * gx2
            pf_x22 = (-5.0 * ux22 + 25.0 * ux2 * ux2) * phi + ux22 * g + 2.0 * ux2 * gx2 + u * gx22
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            return -(u * gt) + f1 * pf_x1 + f2 * pf_x2 + 0.5 * eps * pf_x22, None, None

        if self.bench == "b3":
            _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx11, gx22 = torch.sum(bv * d2h[:, 0, :], -1, True), torch.sum(bv * d2h[:, 1, :], -1, True)
            gt = torch.sum(bv * ht, -1, True)
            length = torch.clamp(xi[:, 3:4] - self.domain.x1_min, min=1e-3)
            u, ux1 = (xi[:, 3:4] - x[:, 0:1]) / length, -1.0 / length
            phi = torch.exp(-5.0 * u)
            pf_x1 = -5.0 * ux1 * phi + ux1 * g + u * gx1
            pf_x11 = 25.0 * ux1 * ux1 * phi + 2.0 * ux1 * gx1 + u * gx11
            f1, f2 = drift_rul_2d_torch(x, xi, domain=self.domain)
            s1_sq, s2_sq = self.domain.sig1**2, self.domain.sig2**2
            return -(u * gt) + f1 * pf_x1 + f2 * (u * gx2) + 0.5 * eps * (s1_sq * pf_x11 + s2_sq * (u * gx22)), None, None

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, _, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        _, _, dv_z, dv2_z, _, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = self.trunk.stde_forward_and_adjoint(z, dv_z, dv2_z, zt, bv, c_u=cu, c_v=cv)
        g = torch.sum(bv * h, -1, True) + bias
        gt = torch.sum(bv * ht, -1, True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        pf = torch.sigmoid(g)
        s1 = pf * (1.0 - pf)
        s2 = s1 * (1.0 - 2.0 * pf)
        d2_pf = s2 * (d1_g * d1_g) + s1 * d2_g
        half = n_probes // 2
        tr_a = torch.mean(d2_pf[:, :half], dim=-1, keepdim=True)
        tr_b = torch.mean(d2_pf[:, half:], dim=-1, keepdim=True)
        tr_all = torch.mean(d2_pf, dim=-1, keepdim=True)
        adv_t = -(s1 * gt) + torch.sum(drift_nd_torch(x, xi, domain=self.domain) * (s1 * grad_x_g), dim=-1, keepdim=True)
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(xi, x, t), 0.0, 1.0)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, cu, cv = self._unpack(b_out)
            if self.bench == "b1":
                u, ux, uxx, u_max = dual_boundary_coord_jet(x, xi[:, 3:4], self.domain.x_left)
                z, zx, zxx, zt = trunk_features_jet(u, ux, uxx, u_max, t_s, xi[:, 2:3])
                h, _, _, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=cu, c_v=cv)
                g = torch.sum(bv * h, -1, True) + bias
                pf, pf_t = torch.exp(-6.0 * u) + u * g, u * torch.sum(bv * ht, -1, True)
            elif self.bench == "b2":
                psi, _, _, _, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=cu, c_v=cv)
                u, g = psi * inv_r, torch.sum(bv * h, -1, True) + bias
                pf, pf_t = torch.exp(-5.0 * u) + u * g, u * torch.sum(bv * ht, -1, True)
            elif self.bench == "b3":
                _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=cu, c_v=cv)
                u = (xi[:, 3:4] - x[:, 0:1]) / torch.clamp(xi[:, 3:4] - self.domain.x1_min, min=1e-3)
                g = torch.sum(bv * h, -1, True) + bias
                pf, pf_t = torch.exp(-5.0 * u) + u * g, u * torch.sum(bv * ht, -1, True)
            else:
                _, _, _, _, _, _, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
                h, ht = self.trunk.forward_t_jet(z, zt, c_u=cu, c_v=cv)
                g = torch.sum(bv * h, -1, True) + bias
                pf = torch.sigmoid(g)
                pf_t = pf * (1.0 - pf) * torch.sum(bv * ht, -1, True)
            valid = (pf >= 0.0) & (pf <= 1.0)
            return torch.where(valid, torch.clamp(pf_t, min=0.0), torch.zeros_like(pf_t))


def train_piratenet_bke(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[PirateNet_BKE, dict[str, Any]]:
    """Train parameter-matched PirateNet (JMLR 2024) with RBA weights on linear BKE."""
    rng = np.random.default_rng(seed)
    model = PirateNet_BKE(bench, domain, trunk_width=76, branch_hidden_dims=[84, 84, 84]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    pool_xi_u, pool_x_list, pool_t_list, pool_pidx_list = [], [], [], []
    n_pool_blocks = max(1, 8192 // max(colloc_pts, 1))
    param_offset = 0
    for _ in range(n_pool_blocks):
        _, bx, bt, _, _, _, xi_u, p_idx, _, _ = _draw_uniform_and_ic(
            bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
        )
        pool_xi_u.append(xi_u)
        pool_pidx_list.append(p_idx + param_offset)
        pool_x_list.append(bx)
        pool_t_list.append(bt)
        param_offset += len(xi_u)
    rba_xi_pool = torch.cat(pool_xi_u, dim=0)
    rba_pidx = torch.cat(pool_pidx_list, dim=0)
    rba_x = torch.cat(pool_x_list, dim=0)
    rba_t = torch.cat(pool_t_list, dim=0)
    rba_w = torch.ones((len(rba_x), 1), dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        sel = torch.from_numpy(rng.integers(0, len(rba_x), size=colloc_pts, dtype=np.int64)).to(device)
        pidx = rba_pidx[sel]
        xi_b, xb, tb = rba_xi_pool[pidx], rba_x[sel], rba_t[sel]
        _, _, _, xi_ic, x_ic, pf_ic, _, _, xi_ic_u, ic_idx = _draw_uniform_and_ic(
            bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
        )

        opt.zero_grad(set_to_none=True)
        b_pde = model._encode(rba_xi_pool)[pidx]
        b_ic = model._encode(xi_ic_u)[ic_idx]
        res, res_a, res_b = model.bke_residual_jet(b_pde, xi_b, xb, tb, n_probes=4)

        with torch.no_grad():
            r_abs = torch.abs(res.detach())
            r_norm = r_abs / (torch.max(r_abs) + 1e-8)
            new_w = torch.clamp(0.999 * rba_w[sel] + 0.05 * r_norm, min=1.0, max=10.0)
            rba_w[sel] = new_w

        if res_a is not None and res_b is not None:
            loss_pde = torch.mean((new_w * res_a) * (new_w * res_b))
        else:
            loss_pde = torch.mean((new_w * res) ** 2)

        t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
        loss_ic = torch.mean((model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic) - pf_ic) ** 2)

        loss_bc = torch.zeros((), dtype=xb.dtype, device=device)
        if bench == "b4":
            _, (_, bc_idx, xi_bc, x_bc, t_bc) = _varadhan_ic_and_bc("b4", xi_ic, x_ic, domain.t_min, domain, rng, device)
            # Reuse fast indexed encoding on a compact unique parameter slice
            xi_bc_u = xi_ic_u
            n_u = len(xi_bc_u)
            b_idx = torch.randint(0, n_u, (len(x_ic),), device=device)
            b_bc = model._encode(xi_bc_u)[b_idx]
            loss_bc = torch.mean((model.forward_with_branch(b_bc, xi_bc_u[b_idx], x_bc, t_bc) - 1.0) ** 2)

        loss = loss_pde + 15.0 * loss_ic + 10.0 * loss_bc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": time.perf_counter() - t0})
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}



class PirateNet_HJB(PirateNet_BKE):
    """Parameter-matched (~73k) PirateNet solving Cole-Hopf viscous HJB + RBA + Soft BC."""

    def forward_with_branch(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bv, bias, cu, cv = self._unpack(b_out)
        t_s = torch.clamp(t, min=1e-4)
        if self.bench == "b1":
            d = xi[:, 3:4] - x
            inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(xi[:, 2:3], min=1e-4))
            z = torch.cat([d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75], dim=-1)
        elif self.bench == "b2":
            z = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)[4]
        elif self.bench == "b3":
            z = _rect_rul_features_jet(xi, x, t_s, self.domain)[1]
        else:
            z = _slab_features_nd(xi, x, t_s, self.domain)[7]
        h = self.trunk(z, c_u=cu, c_v=cv)
        return F.softplus(torch.sum(bv * h, dim=-1, keepdim=True) + bias)

    def hjb_residual_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute viscous HJB residual for V = softplus(g) via analytical PirateTrunk jets."""
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, cu, cv = self._unpack(b_out)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            d = xi[:, 3:4] - x
            zr, on_neg = torch.zeros_like(d), -torch.ones_like(d)
            inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(eps, min=1e-4))
            z = torch.cat([d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75], dim=-1)
            zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
            zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx, gxx, gt = torch.sum(bv * hx, -1, True), torch.sum(bv * hxx, -1, True), torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            vx, vxx, vt = sig * gx, sig * (1.0 - sig) * (gx * gx) + sig * gxx, sig * gt
            return -vt + drift_torch(x, xi) * vx + 0.5 * eps * vxx - 0.5 * (vx * vx), None, None

        if self.bench == "b2":
            _, _, _, _, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            vx1, vx2, vx22 = sig * gx1, sig * gx2, sig * (1.0 - sig) * (gx2 * gx2) + sig * gx22
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            return -(sig * gt) + f1 * vx1 + f2 * vx2 + 0.5 * eps * vx22 - 0.5 * (vx2 * vx2), None, None

        if self.bench == "b3":
            _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx11, gx22 = torch.sum(bv * d2h[:, 0, :], -1, True), torch.sum(bv * d2h[:, 1, :], -1, True)
            gt = torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            sp_p = sig * (1.0 - sig)
            vx1, vx2 = sig * gx1, sig * gx2
            vx11, vx22 = sp_p * (gx1 * gx1) + sig * gx11, sp_p * (gx2 * gx2) + sig * gx22
            f1, f2 = drift_rul_2d_torch(x, xi, domain=self.domain)
            s1_sq, s2_sq = self.domain.sig1**2, self.domain.sig2**2
            return (
                -(sig * gt) + f1 * vx1 + f2 * vx2 + 0.5 * eps * (s1_sq * vx11 + s2_sq * vx22) - 0.5 * (s1_sq * vx1 * vx1 + s2_sq * vx2 * vx2),
                None,
                None,
            )

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, _, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        _, _, dv_z, dv2_z, _, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = self.trunk.stde_forward_and_adjoint(z, dv_z, dv2_z, zt, bv, c_u=cu, c_v=cv)
        g = torch.sum(bv * h, -1, True) + bias
        gt = torch.sum(bv * ht, -1, True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        sig = torch.sigmoid(g)
        grad_v = sig * grad_x_g
        vt = sig * gt
        d2_v = sig * (1.0 - sig) * (d1_g * d1_g) + sig * d2_g
        half = n_probes // 2
        tr_a = torch.mean(d2_v[:, :half], dim=-1, keepdim=True)
        tr_b = torch.mean(d2_v[:, half:], dim=-1, keepdim=True)
        tr_all = torch.mean(d2_v, dim=-1, keepdim=True)
        sig_gv = torch.matmul(grad_v, sigma)
        quad = 0.5 * torch.sum(sig_gv * sig_gv, dim=-1, keepdim=True)
        adv_t = -vt + torch.sum(drift_nd_torch(x, xi, domain=self.domain) * grad_v, dim=-1, keepdim=True) - quad
        with torch.no_grad():
            self._last_b4_det = (F.softplus(g).detach(), vt.detach(), adv_t.detach())
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        return torch.exp(-self.forward(xi, x, t) / eps)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, cu, cv = self._unpack(b_out)
            if self.bench == "b1":
                d = xi[:, 3:4] - x
                zr, on_neg = torch.zeros_like(d), -torch.ones_like(d)
                inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(xi[:, 2:3], min=1e-4))
                z = torch.cat([d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75], dim=-1)
                zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
                zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
                h, _, _, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=cu, c_v=cv)
            elif self.bench == "b2":
                _, _, _, _, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=cu, c_v=cv)
            elif self.bench == "b3":
                _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=cu, c_v=cv)
            else:
                _, _, _, _, _, _, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
                h, ht = self.trunk.forward_t_jet(z, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            v_hat = F.softplus(g)
            vt = torch.sigmoid(g) * (torch.sum(bv * ht, -1, True))
            eps = torch.clamp(xi[:, 2:3], min=1e-4)
            return torch.clamp(-(torch.exp(-v_hat / eps) / eps) * vt, min=0.0)


def train_piratenet_hjb(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[PirateNet_HJB, dict[str, Any]]:
    """Train parameter-matched PirateNet (JMLR 2024) + RBA directly on Cole-Hopf viscous HJB."""
    rng = np.random.default_rng(seed)
    model = PirateNet_HJB(bench, domain, trunk_width=76, branch_hidden_dims=[84, 84, 84]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    pool_xi_u, pool_x_list, pool_t_list, pool_pidx_list = [], [], [], []
    n_pool_blocks = max(1, 8192 // max(colloc_pts, 1))
    param_offset = 0
    for _ in range(n_pool_blocks):
        _, bx, bt, _, _, _, xi_u, p_idx, _, _ = _draw_uniform_and_ic(
            bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
        )
        pool_xi_u.append(xi_u)
        pool_pidx_list.append(p_idx + param_offset)
        pool_x_list.append(bx)
        pool_t_list.append(bt)
        param_offset += len(xi_u)
    rba_xi_pool = torch.cat(pool_xi_u, dim=0)
    rba_pidx = torch.cat(pool_pidx_list, dim=0)
    rba_x = torch.cat(pool_x_list, dim=0)
    rba_t = torch.cat(pool_t_list, dim=0)
    rba_w = torch.ones((len(rba_x), 1), dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        sel = torch.from_numpy(rng.integers(0, len(rba_x), size=colloc_pts, dtype=np.int64)).to(device)
        pidx = rba_pidx[sel]
        xi_b, xb, tb = rba_xi_pool[pidx], rba_x[sel], rba_t[sel]
        _, _, _, xi_ic, x_ic, _, _, _, xi_ic_u, ic_idx = _draw_uniform_and_ic(
            bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
        )
        v_var, (xi_bc_u, bc_idx, xi_bc, x_bc, t_bc) = _varadhan_ic_and_bc(
            bench, xi_ic, x_ic, domain.t_min, domain, rng, device
        )

        opt.zero_grad(set_to_none=True)
        b_all = model._encode(torch.cat([rba_xi_pool, xi_ic_u, xi_bc_u], dim=0))
        b_pde = b_all[pidx]
        b_ic = b_all[len(rba_xi_pool) + ic_idx]
        b_bc = b_all[len(rba_xi_pool) + len(xi_ic_u) + bc_idx]
        res, res_a, res_b = model.hjb_residual_jet(b_pde, xi_b, xb, tb, n_probes=4)

        with torch.no_grad():
            r_abs = torch.abs(res.detach())
            r_norm = r_abs / (torch.max(r_abs) + 1e-8)
            new_w = torch.clamp(0.999 * rba_w[sel] + 0.05 * r_norm, min=1.0, max=10.0)
            rba_w[sel] = new_w

        w_t = torch.sqrt(torch.clamp(tb / domain.t_max, min=0.05))
        if res_a is not None and res_b is not None:
            r_mid = 0.5 * (res_a + res_b).detach()
            inv_sc = torch.rsqrt(1.0 + 0.05 * r_mid * r_mid)
            loss_pde = torch.mean((new_w * w_t) ** 2 * (res_a * res_b) * inv_sc)
        else:
            inv_sc = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean((new_w * w_t) ** 2 * (res * res) * inv_sc)

        t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
        v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
        w_ic = 1.0 / (1.0 + v_var)
        loss_ic = torch.mean((w_ic * (v_pred_ic - v_var)) ** 2)
        loss_bc = torch.mean(model.forward_with_branch(b_bc, xi_bc, x_bc, t_bc) ** 2)

        loss = loss_pde + 10.0 * loss_ic + 20.0 * loss_bc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": time.perf_counter() - t0})
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}



class PirateNet_HJB_HardBC(PirateNet_HJB):
    """Parameter-matched (~73k) PirateNet (JMLR 2024) + RBA + Hard-BC + IG-IC in Cole-Hopf HJB."""

    @staticmethod
    def _b1_features(eps: torch.Tensor, xb: torch.Tensor, x: torch.Tensor, t_s: torch.Tensor):
        d = xb - x
        zr, on_neg = torch.zeros_like(d), -torch.ones_like(d)
        inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(eps, min=1e-4))
        z = torch.cat([d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75], dim=-1)
        zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
        zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
        return d, z, zx, zt

    @staticmethod
    def _b1_w_terms(xi: torch.Tensor, x: torch.Tensor, t_s: torch.Tensor, g: torch.Tensor, gx: torch.Tensor | None = None, gxx: torch.Tensor | None = None, gt: torch.Tensor | None = None):
        alpha, gamma_p, _, xb = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3], xi[:, 3:4]
        d = xb - x
        u_x = alpha * (0.25 * x**4 - 0.5 * x**2) - gamma_p * x
        u_xb = alpha * (0.25 * xb**4 - 0.5 * xb**2) - gamma_p * xb
        w0 = u_xb - u_x
        dec = torch.exp(-t_s)
        tau = 1.0 - torch.exp(-2.0 * t_s)
        w = w0 * dec + tau * (d * g)
        if gx is None or gxx is None or gt is None:
            return w, None, None, None
        w0_x = -alpha * (x**3 - x) + gamma_p
        w0_xx = -alpha * (3.0 * x**2 - 1.0)
        tau_t = 2.0 * torch.exp(-2.0 * t_s)
        wx = w0_x * dec + tau * (-g + d * gx)
        wxx = w0_xx * dec + tau * (-2.0 * gx + d * gxx)
        wt = -w0 * dec + tau_t * (d * g) + tau * (d * gt)
        return w, wx, wxx, wt

    @staticmethod
    def _b2_base_slope(xi: torch.Tensor, t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zeta = torch.clamp(xi[:, 0:1], min=1e-3)
        r_max = torch.clamp(xi[:, 3:4], min=1e-2)
        e_m2zt = torch.exp(-2.0 * zeta * t_s)
        denom = torch.clamp(1.0 - e_m2zt, min=1e-4)
        base = (2.0 * zeta * r_max) / denom
        base_t = -(4.0 * zeta * zeta * r_max * e_m2zt) / (denom * denom)
        return base, base_t

    def _b3_base_slope(self, d: torch.Tensor, t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1_sq2 = 2.0 * (self.domain.sig1**2)
        t_damp = 1.0 + 0.35 * t_s
        denom = s1_sq2 * t_s * t_damp
        base = d / denom
        base_x1 = -1.0 / denom
        base_t = -base * (1.0 + 0.70 * t_s) / (t_s * t_damp)
        return base, base_x1, base_t

    @staticmethod
    def _b4_slab_coeff(t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        damp = 1.0 + 0.35 * t_s
        denom = t_s * damp
        return 0.5 / denom, -0.5 * (1.0 + 0.70 * t_s) / (denom * denom)

    def forward_with_branch(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bv, bias, cu, cv = self._unpack(b_out)
        t_s = torch.clamp(t, min=1e-4)
        eps = xi[:, 2:3]
        if self.bench == "b1":
            _, z, _, _ = self._b1_features(eps, xi[:, 3:4], x, t_s)
            g = torch.sum(bv * self.trunk(z, c_u=cu, c_v=cv), dim=-1, keepdim=True) + bias
            w, _, _, _ = self._b1_w_terms(xi, x, t_s, g)
            v_bm, _, _, _ = v_bm_jet(x, t_s, eps, xi[:, 3:4])
            return torch.clamp(v_bm + w, min=0.0)
        if self.bench == "b2":
            psi, _, _, _, z, _, _, _, _, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            g = torch.sum(bv * self.trunk(z, c_u=cu, c_v=cv), dim=-1, keepdim=True) + bias
            base, _ = self._b2_base_slope(xi, t_s)
            return psi * F.softplus(base + g)
        if self.bench == "b3":
            d, z, _, _, _, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            g = torch.sum(bv * self.trunk(z, c_u=cu, c_v=cv), dim=-1, keepdim=True) + bias
            base, _, _ = self._b3_base_slope(d, t_s)
            return d * F.softplus(base + g)
        s, _, psi, _, inv_b, inv_b2, _, z, _ = _slab_features_nd(xi, x, t_s, self.domain)
        a_val, _ = self._b4_slab_coeff(t_s)
        g = torch.sum(bv * self.trunk(z, c_u=cu, c_v=cv), dim=-1, keepdim=True) + bias
        return psi * F.softplus(a_val * ((s * s) * inv_b2) * psi + g)

    def hjb_residual_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute viscous HJB residual for hard-BC Cole-Hopf V via analytical/STDE PirateTrunk jets."""
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, cu, cv = self._unpack(b_out)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            _, z, zx, zt = self._b1_features(eps, xi[:, 3:4], x, t_s)
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx, gxx, gt = torch.sum(bv * hx, -1, True), torch.sum(bv * hxx, -1, True), torch.sum(bv * ht, -1, True)
            _, wx, wxx, wt = self._b1_w_terms(xi, x, t_s, g, gx, gxx, gt)
            _, vx_bm, _, _ = v_bm_jet(x, t_s, eps, xi[:, 3:4])
            f_val = drift_torch(x, xi)
            res = -wt + f_val * wx + vx_bm * (f_val - wx) + 0.5 * eps * wxx - 0.5 * (wx * wx)
            return res, None, None

        if self.bench == "b2":
            psi, px1, px2, px22, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            base, base_t = self._b2_base_slope(xi, t_s)
            u_raw = base + g
            sp, sig = F.softplus(u_raw), torch.sigmoid(u_raw)
            sig_p = sig * (1.0 - sig)
            sx1, sx2 = sig * gx1, sig * gx2
            sx22 = sig_p * (gx2 * gx2) + sig * gx22
            st = sig * (base_t + gt)
            vx1, vx2 = px1 * sp + psi * sx1, px2 * sp + psi * sx2
            vx22 = px22 * sp + 2.0 * px2 * sx2 + psi * sx22
            vt = psi * st
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            return -vt + f1 * vx1 + f2 * vx2 + 0.5 * eps * vx22 - 0.5 * (vx2 * vx2), None, None

        if self.bench == "b3":
            d, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=cu, c_v=cv)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx11, gx22 = torch.sum(bv * d2h[:, 0, :], -1, True), torch.sum(bv * d2h[:, 1, :], -1, True)
            gt = torch.sum(bv * ht, -1, True)
            base, base_x1, base_t = self._b3_base_slope(d, t_s)
            u_raw = base + g
            sp, sig = F.softplus(u_raw), torch.sigmoid(u_raw)
            sig_p = sig * (1.0 - sig)
            ux1 = base_x1 + gx1
            sx1, sx2 = sig * ux1, sig * gx2
            sx11 = sig_p * (ux1 * ux1) + sig * gx11
            sx22 = sig_p * (gx2 * gx2) + sig * gx22
            st = sig * (base_t + gt)
            vx1, vx11 = -sp + d * sx1, -2.0 * sx1 + d * sx11
            vx2, vx22, vt = d * sx2, d * sx22, d * st
            f1, f2 = drift_rul_2d_torch(x, xi, domain=self.domain)
            s1_sq, s2_sq = self.domain.sig1**2, self.domain.sig2**2
            return -vt + f1 * vx1 + f2 * vx2 + 0.5 * eps * (s1_sq * vx11 + s2_sq * vx22) - 0.5 * (s1_sq * vx1 * vx1 + s2_sq * vx2 * vx2), None, None

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, psi, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        d_psi, d2_psi, dv_z, dv2_z, u1_dot_v, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = self.trunk.stde_forward_and_adjoint(z, dv_z, dv2_z, zt, bv, c_u=cu, c_v=cv)
        g = torch.sum(bv * h, -1, True) + bias
        gt = torch.sum(bv * ht, -1, True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)

        a_val, a_t = self._b4_slab_coeff(t_s)
        q, grad_q, d_q, d2_q = LDPI_DeepONetND._slab_boundary_q(s, psi, inv_b, inv_b2, d, u1_dot_v=u1_dot_v)
        assert d_q is not None and d2_q is not None
        u_raw = a_val * q + g
        ut_raw = a_t * q + gt
        phi, sig = F.softplus(u_raw), torch.sigmoid(u_raw)
        phi_pp = sig * (1.0 - sig)

        inv_sqd = 1.0 / math.sqrt(d)
        grad_psi = -(s * inv_b * inv_sqd).expand(-1, d)
        grad_u = a_val * grad_q + grad_x_g
        grad_v = phi * grad_psi + (psi * sig) * grad_u
        vt = psi * sig * ut_raw

        d1_u = a_val * d_q + d1_g
        d2_u = a_val * d2_q + d2_g
        d2_v = d2_psi * phi + 2.0 * d_psi * sig * d1_u + psi * (phi_pp * (d1_u * d1_u) + sig * d2_u)

        half = n_probes // 2
        tr_a = torch.mean(d2_v[:, :half], dim=-1, keepdim=True)
        tr_b = torch.mean(d2_v[:, half:], dim=-1, keepdim=True)
        tr_all = torch.mean(d2_v, dim=-1, keepdim=True)
        sig_gv = torch.matmul(grad_v, sigma)
        quad = 0.5 * torch.sum(sig_gv * sig_gv, dim=-1, keepdim=True)
        adv_t = -vt + torch.sum(drift_nd_torch(x, xi, domain=self.domain) * grad_v, dim=-1, keepdim=True) - quad
        with torch.no_grad():
            self._last_b4_det = ((psi * phi).detach(), vt.detach(), adv_t.detach())
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, cu, cv = self._unpack(b_out)
            eps = torch.clamp(xi[:, 2:3], min=1e-4)
            if self.bench == "b1":
                _, z, zx, zt = self._b1_features(eps, xi[:, 3:4], x, t_s)
                h, _, _, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=cu, c_v=cv)
                g = torch.sum(bv * h, -1, True) + bias
                gt = torch.sum(bv * ht, -1, True)
                w, _, _, wt = self._b1_w_terms(xi, x, t_s, g, torch.zeros_like(g), torch.zeros_like(g), gt)
                v_bm, _, _, vt_bm = v_bm_jet(x, t_s, eps, xi[:, 3:4])
                v_hat = torch.clamp(v_bm + w, min=0.0)
                vt = vt_bm + wt
                pdf = torch.clamp(-(torch.exp(-v_hat / eps) / eps) * vt, min=0.0)
                return torch.where(v_hat > 0.0, pdf, torch.zeros_like(pdf))
            if self.bench == "b2":
                psi, _, _, _, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=cu, c_v=cv)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                base, base_t = self._b2_base_slope(xi, t_s)
                u_raw = base + g
                v_hat, vt = psi * F.softplus(u_raw), psi * torch.sigmoid(u_raw) * (base_t + gt)
            elif self.bench == "b3":
                d, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=cu, c_v=cv)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                base, _, base_t = self._b3_base_slope(d, t_s)
                u_raw = base + g
                v_hat, vt = d * F.softplus(u_raw), d * torch.sigmoid(u_raw) * (base_t + gt)
            else:
                s, _, psi, _, inv_b, inv_b2, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
                h, ht = self.trunk.forward_t_jet(z, zt, c_u=cu, c_v=cv)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                a_val, a_t = self._b4_slab_coeff(t_s)
                q = ((s * s) * inv_b2) * psi
                u_raw = a_val * q + g
                v_hat, vt = psi * F.softplus(u_raw), psi * torch.sigmoid(u_raw) * (a_t * q + gt)
            pdf = torch.clamp(-(torch.exp(-v_hat / eps) / eps) * vt, min=0.0)
            return torch.where(v_hat > 0.0, pdf, torch.zeros_like(pdf))


def train_piratenet_hjb_hardbc(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
    fair_parity: bool = False,
) -> tuple[PirateNet_HJB_HardBC, dict[str, Any]]:
    """Train parameter-matched PirateNet (JMLR 2024) + RBA + exact Hard-BC + IG-IC in Cole-Hopf HJB."""
    rng = np.random.default_rng(seed)
    model = PirateNet_HJB_HardBC(bench, domain, trunk_width=76, branch_hidden_dims=[84, 84, 84]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    ema = EMAModel(model, decay=0.992) if fair_parity else None

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    if not fair_parity:
        n_rba_params = min(96, 2 * batch_params)
        pts_rba = max(1, 8192 // max(n_rba_params, 1))
        _, rba_x, rba_t, _, _, _, rba_xi_pool, rba_pidx, _, _ = _draw_uniform_and_ic(
            bench, n_rba_params, pts_rba, n_ic, ic_pool, domain, rng, device
        )
        rba_w = torch.ones((len(rba_x), 1), dtype=torch.float32, device=device)

    _flog = logging.getLogger("frontier")
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    n_probes_use = 8 if (fair_parity and bench == "b4") else 4
    for ep in range(1, epochs + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        if fair_parity:
            xi_b, xb, tb, xi_ic, x_ic, pf_ic, v_ic_raw, xi_pde_u, pidx, xi_ic_u, ic_idx = _draw_uniform_and_ic_v(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            xi_encode_pde = xi_pde_u
        else:
            sel = torch.from_numpy(rng.integers(0, len(rba_x), size=colloc_pts, dtype=np.int64)).to(device)
            pidx = rba_pidx[sel]
            xi_b, xb, tb = rba_xi_pool[pidx], rba_x[sel], rba_t[sel]
            _, _, _, xi_ic, x_ic, pf_ic, _, _, xi_ic_u, ic_idx = _draw_uniform_and_ic(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            v_ic_raw = None
            xi_encode_pde = rba_xi_pool

        opt.zero_grad(set_to_none=True)
        b_all = model._encode(torch.cat([xi_encode_pde, xi_ic_u], dim=0))
        b_pde = b_all[pidx]
        b_ic = b_all[len(xi_encode_pde) + ic_idx]
        res, res_a, res_b = model.hjb_residual_jet(b_pde, xi_b, xb, tb, n_probes=n_probes_use)

        if fair_parity:
            new_w = 1.0
        else:
            with torch.no_grad():
                r_abs = torch.abs(res.detach())
                r_norm = r_abs / (torch.max(r_abs) + 1e-8)
                new_w = torch.clamp(0.999 * rba_w[sel] + 0.05 * r_norm, min=1.0, max=10.0)
                rba_w[sel] = new_w

        w_t = torch.sqrt(torch.clamp(tb / domain.t_max, min=0.05))
        if res_a is not None and res_b is not None:
            if fair_parity:
                eps_safe = torch.clamp(xi_b[:, 2:3], min=1e-4)
                with torch.no_grad():
                    b4_det = getattr(model, "_last_b4_det", None)
                    if b4_det is not None:
                        v_det, vt_det, adv_det = b4_det
                    else:
                        v_det = model.forward_with_branch(b_pde, xi_b, xb, tb)
                        vt_det = torch.zeros_like(v_det)
                        adv_det = 0.5 * (res_a + res_b).detach()
                    act_ratio = torch.abs(v_det) / eps_safe
                    scale_det = 1.0 + 0.03 * act_ratio + 0.02 * tb * (torch.abs(vt_det) / eps_safe)
                    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 28.0).pow(2) / 64.0)
                    r_adv = adv_det / (eps_safe * scale_det)
                    inv_sc = torch.rsqrt(1.0 + 0.05 * r_adv * r_adv)
                loss_pde = torch.mean(w_act * (w_t / scale_det) ** 2 * inv_sc * ((res_a / eps_safe) * (res_b / eps_safe)))
            else:
                r_mid = 0.5 * (res_a + res_b).detach()
                inv_sc = torch.rsqrt(1.0 + 0.05 * r_mid * r_mid)
                loss_pde = torch.mean((new_w * w_t) ** 2 * (res_a * res_b) * inv_sc)
        else:
            inv_sc = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean((new_w * w_t) ** 2 * (res * res) * inv_sc)

        if fair_parity and bench == "b1":
            # B1 shares the exact Brownian-bridge ansatz v_bm + w with LD-PI-DeepONet, so IC loss is redundant.
            loss_ic = torch.zeros((), dtype=xb.dtype, device=device)
        else:
            t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
            v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
            if fair_parity and v_ic_raw is not None:
                v_ig_ic = v_ic_raw
            else:
                v_ig_ic = -torch.clamp(xi_ic[:, 2:3], min=1e-4) * torch.log(torch.clamp(pf_ic, min=1e-12))
            if fair_parity and bench == "b4":
                eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
                act_ic = v_ig_ic / eps_ic
                w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
                w_ic = torch.sqrt(w_valid_ic) / (eps_ic + v_ig_ic)
            else:
                w_ic = 1.0 / (1.0 + v_ig_ic)
            loss_ic = torch.mean((w_ic * (v_pred_ic - v_ig_ic)) ** 2)

        loss_nbc = torch.zeros((), dtype=xb.dtype, device=device)
        if fair_parity and bench == "b1":
            t_bc = torch.from_numpy(
                rng.uniform(domain.t_min, domain.t_max, size=(len(x_ic), 1)).astype(np.float32)
            ).to(device)
            x_bc = torch.full_like(t_bc, float(domain.x_left))
            bv_ic, bias_ic, cu_ic, cv_ic = model._unpack(b_ic)
            _, z_bc, zx_bc, _ = model._b1_features(xi_ic[:, 2:3], xi_ic[:, 3:4], x_bc, t_bc)
            h_bc, hx_bc, _, _ = model.trunk.forward_jet(
                z_bc, zx_bc, torch.zeros_like(z_bc), torch.zeros_like(z_bc), c_u=cu_ic, c_v=cv_ic
            )
            g_bc = torch.sum(bv_ic * h_bc, -1, True) + bias_ic
            gx_bc = torch.sum(bv_ic * hx_bc, -1, True)
            _, wx_bc, _, _ = model._b1_w_terms(
                xi_ic, x_bc, t_bc, g_bc, gx_bc, torch.zeros_like(gx_bc), torch.zeros_like(gx_bc)
            )
            _, vxbm_bc, _, _ = v_bm_jet(x_bc, t_bc, xi_ic[:, 2:3], xi_ic[:, 3:4])
            w_nbc = (t_bc / (0.5 + t_bc)) * torch.clamp(0.08 / torch.clamp(xi_ic[:, 2:3], min=1e-4), min=0.60, max=2.80)
            loss_nbc = torch.mean((w_nbc * (wx_bc + vxbm_bc)) ** 2)

        loss = loss_pde + 10.0 * loss_ic + loss_nbc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ema is not None and ep > epochs // 2:
            ema.update(model)
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            el = time.perf_counter() - t0
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": el})
            if ep == 1 or ep % 1000 == 0 or ep == epochs:
                _flog.info("[PirateNet-HJB-HardBC %s] ep %d/%d | total=%.4e | %.1fs", bench, ep, epochs, float(loss.detach()), el)
    if ema is not None:
        ema.copy_to(model)
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}



def _build_ce_importance_buffer(
    bench: str,
    domain: Any,
    rng: np.random.Generator,
    device: torch.device,
    n_ce_params: int = 48,
    m_trajs: int = 16,
    n_steps: int = 40,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-Entropy adaptive Gaussian drift Importance Sampling proposal across B1-B4."""
    if bench == "b1":
        xi_pool = sample_parameters(n_ce_params, domain, rng)
        d_s = 1
        x_init = rng.normal(-0.85, 0.25, size=(n_ce_params, m_trajs, 1)).astype(np.float64)
        x_init = np.clip(x_init, domain.x_left + 0.02, xi_pool[:, 3][:, None, None] - 0.03)
    elif bench == "b2":
        xi_pool = sample_parameters_2d(n_ce_params, domain, rng)
        d_s = 2
        x_init = rng.normal(0.0, 0.22, size=(n_ce_params, m_trajs, 2)).astype(np.float64)
    elif bench == "b3":
        xi_pool = sample_parameters_rul_2d(n_ce_params, domain, rng)
        d_s = 2
        x_init = np.empty((n_ce_params, m_trajs, 2), dtype=np.float64)
        x_init[:, :, 0] = rng.uniform(-0.2, 0.4, size=(n_ce_params, m_trajs))
        x_init[:, :, 1] = rng.normal(0.0, 0.6, size=(n_ce_params, m_trajs))
    else:
        xi_pool = sample_parameters_nd(n_ce_params, domain, rng)
        d_s = domain.d
        sig_nd = build_sigma_nd_np(d_s, rho_corr=domain.rho_corr)
        inv_sqd = 1.0 / math.sqrt(d_s)
        s_init = rng.uniform(-0.4 * xi_pool[:, 3:4], 0.4 * xi_pool[:, 3:4], size=(n_ce_params, m_trajs)).astype(np.float64)
        g_scale = 0.16 * (1.0 if d_s <= 10 else math.sqrt(10.0 / float(d_s)))
        g = rng.normal(0.0, g_scale, size=(n_ce_params, m_trajs, d_s)).astype(np.float64)
        x_perp = g - (np.sum(g, axis=-1, keepdims=True) * inv_sqd) * inv_sqd
        x_init = s_init[:, :, None] * inv_sqd + x_perp

    dt = (domain.t_max - domain.t_min) / float(n_steps)
    m_noise = 1 if bench in ("b1", "b2") else d_s
    mu_ce = np.zeros((n_ce_params, m_noise), dtype=np.float64)
    eps = xi_pool[:, 2:3].astype(np.float64)
    sq_eps_dt = np.sqrt(eps[:, None, :] * dt)
    sqrt_dt = math.sqrt(dt)

    # Run 2 vectorized Cross-Entropy refinement rounds + 1 collection rollout
    buf_pidx, buf_x, buf_t = [], [], []
    n_elite = max(2, int(round(0.20 * m_trajs)))

    for ce_round in range(3):
        x = x_init.copy()
        alive = np.ones((n_ce_params, m_trajs), dtype=bool)
        min_gap = np.full((n_ce_params, m_trajs), 1e6, dtype=np.float64)
        w_sum = np.zeros((n_ce_params, m_trajs, m_noise), dtype=np.float64)
        steps_used = np.zeros((n_ce_params, m_trajs), dtype=np.float64)

        collect = ce_round == 2
        for k in range(n_steps):
            if not np.any(alive):
                break
            eta = rng.standard_normal((n_ce_params, m_trajs, m_noise))
            u_shift = mu_ce[:, None, :]
            if bench == "b1":
                f = drift_np(x[:, :, 0], xi_pool[:, 0][:, None], xi_pool[:, 1][:, None])[:, :, None]
                dx = (f + sq_eps_dt / sqrt_dt * u_shift) * dt + sq_eps_dt * eta
                x_n = np.where(alive[:, :, None], x + dx, x)
                x_n[:, :, 0] = np.where(x_n[:, :, 0] < domain.x_left, 2.0 * domain.x_left - x_n[:, :, 0], x_n[:, :, 0])
                gap = xi_pool[:, 3][:, None] - x_n[:, :, 0]
            elif bench == "b2":
                f1, f2 = drift_2d_np(x[:, :, 0], x[:, :, 1], xi_pool[:, 0][:, None], xi_pool[:, 1][:, None], mu=domain.mu)
                x2n = x[:, :, 1] + (f2 + sq_eps_dt[:, :, 0] / sqrt_dt * u_shift[:, :, 0]) * dt + sq_eps_dt[:, :, 0] * eta[:, :, 0]
                x1n = x[:, :, 0] + 0.5 * (x[:, :, 1] + x2n) * dt
                x_n = np.where(alive[:, :, None], np.stack([x1n, x2n], axis=-1), x)
                gap = xi_pool[:, 3][:, None] - np.sqrt(x_n[:, :, 0] ** 2 + x_n[:, :, 1] ** 2)
            elif bench == "b3":
                f1, f2 = drift_rul_2d_np(x[:, :, 0], x[:, :, 1], xi_pool[:, 0][:, None], xi_pool[:, 1][:, None], domain=domain)
                sig_vec = np.array([domain.sig1, domain.sig2], dtype=np.float64)
                dx = (np.stack([f1, f2], axis=-1) + (sq_eps_dt / sqrt_dt) * sig_vec * u_shift) * dt + sq_eps_dt * sig_vec * eta
                x_n = np.where(alive[:, :, None], x + dx, x)
                x_n[:, :, 0] = np.where(x_n[:, :, 0] < domain.x1_min, 2.0 * domain.x1_min - x_n[:, :, 0], x_n[:, :, 0])
                x_n[:, :, 1] = np.clip(x_n[:, :, 1], -domain.s_max, domain.s_max)
                gap = xi_pool[:, 3][:, None] - x_n[:, :, 0]
            else:
                flat_x = x.reshape(-1, d_s)
                k_rep = np.repeat(xi_pool[:, 0], m_trajs)
                d_rep = np.repeat(xi_pool[:, 1], m_trajs)
                f = drift_nd_np(flat_x, k_rep, d_rep, domain=domain).reshape(n_ce_params, m_trajs, d_s)
                dx = (f + (sq_eps_dt / sqrt_dt) * (u_shift @ sig_nd.T)) * dt + sq_eps_dt * (eta @ sig_nd.T)
                x_n = np.where(alive[:, :, None], x + dx, x)
                gap = xi_pool[:, 3][:, None] - np.abs(np.sum(x_n, axis=-1) * inv_sqd)

            if collect:
                p_i, m_i = np.nonzero(alive)
                t_val = domain.t_max - k * dt
                buf_pidx.append(p_i)
                buf_x.append(x[p_i, m_i].astype(np.float32))
                buf_t.append(np.full((len(p_i), 1), t_val, dtype=np.float32))

            w_sum += np.where(alive[:, :, None], u_shift * dt + sqrt_dt * eta, 0.0)
            steps_used += alive.astype(np.float64)
            min_gap = np.minimum(min_gap, np.where(alive, gap, min_gap))
            alive = alive & (gap > 0.0)
            x = x_n

        if not collect:
            order = np.argsort(min_gap, axis=1)[:, :n_elite]
            rows_i = np.arange(n_ce_params)[:, None]
            elite_w = w_sum[rows_i, order]
            elite_t = np.maximum(steps_used[rows_i, order] * dt, dt)[:, :, None]
            mu_raw = np.mean(elite_w / elite_t, axis=1)
            mu_ce = np.clip(0.7 * mu_raw + 0.3 * mu_ce, -4.0, 4.0)

    xi_pool_t = torch.from_numpy(xi_pool.astype(np.float32)).to(device)
    pidx_t = torch.from_numpy(np.concatenate(buf_pidx).astype(np.int64)).to(device)
    x_t = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(device)
    t_t = torch.from_numpy(np.concatenate(buf_t, axis=0)).to(device)
    return xi_pool_t, pidx_t, x_t, t_t


def train_ce_hjb(
    bench: str,
    domain: Any,
    warmup_epochs: int,
    phase2_epochs: int,
    resample_interval: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
    hidden_dims: list[int] | None = None,
) -> tuple[LogHJB_DONIS, dict[str, Any]]:
    """Train Log-HJB GatedModMLP guided by adaptive Cross-Entropy drift importance sampling."""
    rng = np.random.default_rng(seed)
    model = LogHJB_DONIS(bench, domain, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    total_ep = warmup_epochs + phase2_epochs
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=5e-5)

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)
    ce_buf: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for ep in range(1, total_ep + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)
        if ep > warmup_epochs and (ep == warmup_epochs + 1 or (ep - warmup_epochs - 1) % resample_interval == 0):
            ce_buf = _build_ce_importance_buffer(bench, domain, rng, device, n_ce_params=48, m_trajs=16, n_steps=40)

        if ep <= warmup_epochs or ce_buf is None:
            xi, x, t, xi_ic, x_ic, _, xi_u, pde_idx, xi_ic_u, ic_idx = _draw_uniform_and_ic(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
        else:
            buf_xi, buf_pidx, buf_x, buf_t = ce_buf
            n_act = int(round(0.7 * colloc_pts))
            n_unif = colloc_pts - n_act
            a_idx = torch.from_numpy(rng.integers(0, len(buf_x), size=n_act, dtype=np.int64)).to(device)
            xi_u2, x_u2, t_u2, xi_ic, x_ic, _, xi_u_p, u_pidx, xi_ic_u, ic_idx = _draw_uniform_and_ic(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            off = len(buf_xi)
            xi_u = torch.cat([buf_xi, xi_u_p], dim=0)
            xi = torch.cat([buf_xi[buf_pidx[a_idx]], xi_u2[:n_unif]], dim=0)
            x = torch.cat([buf_x[a_idx], x_u2[:n_unif]], dim=0)
            t = torch.cat([buf_t[a_idx], t_u2[:n_unif]], dim=0)
            pde_idx = torch.cat([buf_pidx[a_idx], u_pidx[:n_unif] + off], dim=0)

        v_var, (xi_bc_u, bc_idx, xi_bc, x_bc, t_bc) = _varadhan_ic_and_bc(
            bench, xi_ic, x_ic, domain.t_min, domain, rng, device
        )
        opt.zero_grad(set_to_none=True)
        b_all = model._encode(torch.cat([xi_u, xi_ic_u, xi_bc_u], dim=0))
        b_pde = b_all[pde_idx]
        b_ic = b_all[len(xi_u) + ic_idx]
        b_bc = b_all[len(xi_u) + len(xi_ic_u) + bc_idx]
        res, res_a, res_b = model.hjb_residual_jet(b_pde, xi, x, t, n_probes=4)

        w_t = torch.sqrt(torch.clamp(t / domain.t_max, min=0.05))
        if res_a is not None and res_b is not None:
            r_mid = 0.5 * (res_a + res_b).detach()
            inv_sc = torch.rsqrt(1.0 + 0.05 * r_mid * r_mid)
            loss_pde = torch.mean((w_t * w_t) * (res_a * res_b) * inv_sc)
        else:
            inv_sc = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean((w_t * w_t) * (res * res) * inv_sc)

        t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
        v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
        w_ic = 1.0 / (1.0 + v_var)
        loss_ic = torch.mean((w_ic * (v_pred_ic - v_var)) ** 2)
        loss_bc = torch.mean(model.forward_with_branch(b_bc, xi_bc, x_bc, t_bc) ** 2)

        loss = loss_pde + 10.0 * loss_ic + 20.0 * loss_bc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep == 1 or ep % 500 == 0 or ep == total_ep:
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": time.perf_counter() - t0})
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}


class Score_LogPDE(nn.Module):
    """Unscaled Score-PINN / Log-PDE operator (Hu et al., 2024) modeling L_Phi = log P_f <= 0."""

    def __init__(
        self,
        bench: str,
        domain: Any,
        hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.bench = bench
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        h_dims = hidden_dims or [96, 96, 96]
        trunk_in = (getattr(domain, "d", 1) + 7) if bench == "b4" else {"b1": 5, "b2": 8, "b3": 8}[bench]
        self.branch, self.trunk = build_branch_and_trunk(
            4, trunk_in, h_dims, h_dims, latent_dim_r, activation, use_gated_mlp=True
        )
        if bench == "b4":
            self.register_buffer("sigma_mat", build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr))

    def _encode(self, xi: torch.Tensor) -> torch.Tensor:
        return self.branch(_norm_xi(self.bench, xi))

    def _trunk_inputs(self, xi: torch.Tensor, x: torch.Tensor, t_s: torch.Tensor) -> torch.Tensor:
        if self.bench == "b1":
            d = xi[:, 3:4] - x
            inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(xi[:, 2:3], min=1e-4))
            return torch.cat(
                [d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75], dim=-1
            )
        if self.bench == "b2":
            return _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)[4]
        if self.bench == "b3":
            return _rect_rul_features_jet(xi, x, t_s, self.domain)[1]
        return _slab_features_nd(xi, x, t_s, self.domain)[7]

    def forward_with_branch(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        t_s = torch.clamp(t, min=1e-4)
        h = self.trunk(self._trunk_inputs(xi, x, t_s), c_u=c_u, c_v=c_v)
        return -F.softplus(torch.sum(bv * h, dim=-1, keepdim=True) + bias)

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode(xi), xi, x, t)

    def score_residual_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Residual for -dL/dt + f.grad(L) + 0.5*eps*(Tr(D*Hess(L)) + ||Sigma^T grad(L)||^2) == 0."""
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            d = xi[:, 3:4] - x
            zr, on_neg = torch.zeros_like(d), -torch.ones_like(d)
            inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(eps, min=1e-4))
            z = self._trunk_inputs(xi, x, t_s)
            zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
            zxx = torch.zeros_like(z)
            zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx, gxx, gt = torch.sum(bv * hx, -1, True), torch.sum(bv * hxx, -1, True), torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            sp_p = sig * (1.0 - sig)
            lx = -sig * gx
            lxx = -(sp_p * (gx * gx) + sig * gxx)
            lt = -sig * gt
            res = -lt + drift_torch(x, xi) * lx + 0.5 * eps * (lxx + lx * lx)
            return res, None, None

        if self.bench == "b2":
            _, _, _, _, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            sp_p = sig * (1.0 - sig)
            lx1, lx2 = -sig * gx1, -sig * gx2
            lx22 = -(sp_p * (gx2 * gx2) + sig * gx22)
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            res = -(-sig * gt) + f1 * lx1 + f2 * lx2 + 0.5 * eps * (lx22 + lx2 * lx2)
            return res, None, None

        if self.bench == "b3":
            _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx11, gx22 = torch.sum(bv * d2h[:, 0, :], -1, True), torch.sum(bv * d2h[:, 1, :], -1, True)
            gt = torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            sp_p = sig * (1.0 - sig)
            lx1, lx2 = -sig * gx1, -sig * gx2
            lx11, lx22 = -(sp_p * (gx1 * gx1) + sig * gx11), -(sp_p * (gx2 * gx2) + sig * gx22)
            f1, f2 = drift_rul_2d_torch(x, xi, domain=self.domain)
            s1_sq, s2_sq = self.domain.sig1**2, self.domain.sig2**2
            res = -(-sig * gt) + f1 * lx1 + f2 * lx2 + 0.5 * eps * (s1_sq * (lx11 + lx1 * lx1) + s2_sq * (lx22 + lx2 * lx2))
            return res, None, None

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, _, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        _, _, dv_z, dv2_z, _, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = _trunk_stde_forward_and_adjoint(self.trunk, z, dv_z, dv2_z, zt, bv, c_u=c_u, c_v=c_v)
        g = torch.sum(bv * h, -1, True) + bias
        gt = torch.sum(bv * ht, -1, True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        sig = torch.sigmoid(g)
        sp_p = sig * (1.0 - sig)
        grad_l = -sig * grad_x_g
        lt = -sig * gt
        d2_l = -(sp_p * (d1_g * d1_g) + sig * d2_g)
        half = n_probes // 2
        tr_a = torch.mean(d2_l[:, :half], dim=-1, keepdim=True)
        tr_b = torch.mean(d2_l[:, half:], dim=-1, keepdim=True)
        tr_all = torch.mean(d2_l, dim=-1, keepdim=True)
        sig_gl = torch.matmul(grad_l, sigma)
        quad = 0.5 * torch.sum(sig_gl * sig_gl, dim=-1, keepdim=True)
        adv_t = -lt + torch.sum(drift_nd_torch(x, xi, domain=self.domain) * grad_l, dim=-1, keepdim=True) + eps * quad
        with torch.no_grad():
            self._last_b4_det = ((-F.softplus(g)).detach(), lt.detach(), adv_t.detach())
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.clamp(self.forward(xi, x, t), max=0.0))

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
            if self.bench == "b1":
                d = xi[:, 3:4] - x
                zr, on_neg = torch.zeros_like(d), -torch.ones_like(d)
                inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(xi[:, 2:3], min=1e-4))
                z = self._trunk_inputs(xi, x, t_s)
                zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
                zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
                h, _, _, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=c_u, c_v=c_v)
            elif self.bench == "b2":
                _, _, _, _, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
            elif self.bench == "b3":
                _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
            else:
                _, _, _, _, _, _, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
                h, ht = _trunk_t_jet(self.trunk, z, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gt = torch.sum(bv * ht, -1, True)
            l_val = -F.softplus(g)
            lt = -torch.sigmoid(g) * gt
            return torch.clamp(torch.exp(l_val) * lt, min=0.0)


def train_score_logpde(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
    hidden_dims: list[int] | None = None,
) -> tuple[Score_LogPDE, dict[str, Any]]:
    """Train parameter-matched Score-LogPDE operator (Hu et al., 2024)."""
    rng = np.random.default_rng(seed)
    model = Score_LogPDE(bench, domain, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx = _draw_uniform_and_ic(
            bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
        )
        _, (xi_bc_u, bc_idx, xi_bc, x_bc, t_bc) = _varadhan_ic_and_bc(
            bench, xi_ic, x_ic, domain.t_min, domain, rng, device
        )
        opt.zero_grad(set_to_none=True)
        b_all = model._encode(torch.cat([xi_u, xi_ic_u, xi_bc_u], dim=0))
        b_pde = b_all[pde_idx]
        b_ic = b_all[len(xi_u) + ic_idx]
        b_bc = b_all[len(xi_u) + len(xi_ic_u) + bc_idx]

        res, res_a, res_b = model.score_residual_jet(b_pde, xi, x, t, n_probes=4)
        w_t = torch.sqrt(torch.clamp(t / domain.t_max, min=0.05))
        if res_a is not None and res_b is not None:
            r_mid = 0.5 * (res_a + res_b).detach()
            inv_sc = torch.rsqrt(1.0 + 0.05 * r_mid * r_mid)
            loss_pde = torch.mean((w_t * w_t) * (res_a * res_b) * inv_sc)
        else:
            inv_sc = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean((w_t * w_t) * (res * res) * inv_sc)

        t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
        log_pf_ic = torch.log(torch.clamp(pf_ic, min=1e-12))
        l_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
        if fair_parity and bench == "b4":
            act_ic = torch.abs(log_pf_ic)
            w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
            w_ic = torch.sqrt(w_valid_ic) / (1.0 + act_ic)
        else:
            w_ic = 1.0 / (1.0 + torch.abs(log_pf_ic))
        loss_ic = torch.mean((w_ic * (l_pred_ic - log_pf_ic)) ** 2)
        loss_bc = torch.mean(model.forward_with_branch(b_bc, xi_bc, x_bc, t_bc) ** 2)

        loss = loss_pde + 10.0 * loss_ic + 15.0 * loss_bc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": time.perf_counter() - t0})
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}


class Score_LogPDE_HardBC(nn.Module):
    """Score-LogPDE (Hu et al., 2024) upgraded with exact Hard-BC, short-time B4 slab base slope, and RBA [1, 10]."""

    def __init__(
        self,
        bench: str,
        domain: Any,
        hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.bench = bench
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        h_dims = hidden_dims or [96, 96, 96]
        trunk_in = (getattr(domain, "d", 1) + 7) if bench == "b4" else {"b1": 5, "b2": 8, "b3": 8}[bench]
        self.branch, self.trunk = build_branch_and_trunk(
            4, trunk_in, h_dims, h_dims, latent_dim_r, activation, use_gated_mlp=True
        )
        if bench == "b4":
            self.register_buffer("sigma_mat", build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr))

    def _encode(self, xi: torch.Tensor) -> torch.Tensor:
        return self.branch(_norm_xi(self.bench, xi))

    def _trunk_inputs(self, xi: torch.Tensor, x: torch.Tensor, t_s: torch.Tensor) -> torch.Tensor:
        if self.bench == "b1":
            d = xi[:, 3:4] - x
            inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(xi[:, 2:3], min=1e-4))
            return torch.cat(
                [d / 1.5, d * inv_sq_eps / 6.0, torch.sqrt(t_s / 5.0), t_s / 5.0, (x + 0.75) / 0.75], dim=-1
            )
        if self.bench == "b2":
            return _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)[4]
        if self.bench == "b3":
            return _rect_rul_features_jet(xi, x, t_s, self.domain)[1]
        return _slab_features_nd(xi, x, t_s, self.domain)[7]

    @staticmethod
    def _b4_slab_coeff(eps: torch.Tensor, t_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eps_s = torch.clamp(eps, min=1e-4)
        a_val, a_t = PirateNet_HJB_HardBC._b4_slab_coeff(t_s)
        return a_val / eps_s, a_t / eps_s

    def forward_with_branch(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        t_s = torch.clamp(t, min=1e-4)
        eps = xi[:, 2:3]
        g = torch.sum(bv * self.trunk(self._trunk_inputs(xi, x, t_s), c_u=c_u, c_v=c_v), dim=-1, keepdim=True) + bias
        if self.bench == "b1":
            psi_n = (xi[:, 3:4] - x) / 1.5
            return -psi_n * F.softplus(g)
        if self.bench == "b2":
            psi, _, _, _, _, _, _, _, _, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            return -(psi * inv_r) * F.softplus(g)
        if self.bench == "b3":
            d = torch.clamp(_rect_rul_features_jet(xi, x, t_s, self.domain)[0], min=0.0)
            return -(d / 1.25) * F.softplus(g)
        s, _, psi, _, _, inv_b2, _, _, _ = _slab_features_nd(xi, x, t_s, self.domain)
        a_val, _ = self._b4_slab_coeff(eps, t_s)
        return -psi * F.softplus(a_val * ((s * s) * inv_b2) * psi + g)

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode(xi), xi, x, t)

    def score_residual_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Unscaled Score-PDE residual for hard-BC L_Phi <= 0 across B1-B4."""
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            psi_n = (xi[:, 3:4] - x) / 1.5
            zr, on_neg = torch.zeros_like(psi_n), -torch.ones_like(psi_n)
            inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(eps, min=1e-4))
            z = self._trunk_inputs(xi, x, t_s)
            zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
            zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx, gxx, gt = torch.sum(bv * hx, -1, True), torch.sum(bv * hxx, -1, True), torch.sum(bv * ht, -1, True)
            sp, sig = F.softplus(g), torch.sigmoid(g)
            sig_p = sig * (1.0 - sig)
            sx = sig * gx
            sxx = sig_p * (gx * gx) + sig * gxx
            st = sig * gt
            lx = sp / 1.5 - psi_n * sx
            lxx = (2.0 / 1.5) * sx - psi_n * sxx
            lt = -psi_n * st
            return -lt + drift_torch(x, xi) * lx + 0.5 * eps * (lxx + lx * lx), None, None

        if self.bench == "b2":
            psi, px1, px2, px22, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            psi_n, pnx1, pnx2, pnx22 = psi * inv_r, px1 * inv_r, px2 * inv_r, px22 * inv_r
            sp, sig = F.softplus(g), torch.sigmoid(g)
            sig_p = sig * (1.0 - sig)
            sx1, sx2 = sig * gx1, sig * gx2
            sx22 = sig_p * (gx2 * gx2) + sig * gx22
            st = sig * gt
            lx1, lx2 = -(pnx1 * sp + psi_n * sx1), -(pnx2 * sp + psi_n * sx2)
            lx22 = -(pnx22 * sp + 2.0 * pnx2 * sx2 + psi_n * sx22)
            lt = -psi_n * st
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            return -lt + f1 * lx1 + f2 * lx2 + 0.5 * eps * (lx22 + lx2 * lx2), None, None

        if self.bench == "b3":
            d, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx11, gx22 = torch.sum(bv * d2h[:, 0, :], -1, True), torch.sum(bv * d2h[:, 1, :], -1, True)
            gt = torch.sum(bv * ht, -1, True)
            psi_n = d / 1.25
            sp, sig = F.softplus(g), torch.sigmoid(g)
            sig_p = sig * (1.0 - sig)
            sx1, sx2 = sig * gx1, sig * gx2
            sx11 = sig_p * (gx1 * gx1) + sig * gx11
            sx22 = sig_p * (gx2 * gx2) + sig * gx22
            st = sig * gt
            lx1, lx11 = sp / 1.25 - psi_n * sx1, (2.0 / 1.25) * sx1 - psi_n * sx11
            lx2, lx22, lt = -psi_n * sx2, -psi_n * sx22, -psi_n * st
            f1, f2 = drift_rul_2d_torch(x, xi, domain=self.domain)
            s1_sq, s2_sq = self.domain.sig1**2, self.domain.sig2**2
            return -lt + f1 * lx1 + f2 * lx2 + 0.5 * eps * (s1_sq * (lx11 + lx1 * lx1) + s2_sq * (lx22 + lx2 * lx2)), None, None

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, psi, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        d_psi, d2_psi, dv_z, dv2_z, u1_dot_v, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = _trunk_stde_forward_and_adjoint(self.trunk, z, dv_z, dv2_z, zt, bv, c_u=c_u, c_v=c_v)
        g = torch.sum(bv * h, -1, True) + bias
        gt = torch.sum(bv * ht, -1, True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)

        a_val, a_t = self._b4_slab_coeff(eps, t_s)
        q, grad_q, d_q, d2_q = LDPI_DeepONetND._slab_boundary_q(s, psi, inv_b, inv_b2, d, u1_dot_v=u1_dot_v)
        assert d_q is not None and d2_q is not None
        u_raw = a_val * q + g
        ut_raw = a_t * q + gt
        phi, sig = F.softplus(u_raw), torch.sigmoid(u_raw)
        phi_pp = sig * (1.0 - sig)

        inv_sqd = 1.0 / math.sqrt(d)
        grad_psi = -(s * inv_b * inv_sqd).expand(-1, d)
        grad_u = a_val * grad_q + grad_x_g
        grad_l = -(phi * grad_psi + (psi * sig) * grad_u)
        lt = -psi * sig * ut_raw

        d1_u = a_val * d_q + d1_g
        d2_u = a_val * d2_q + d2_g
        d2_l = -(d2_psi * phi + 2.0 * d_psi * sig * d1_u + psi * (phi_pp * (d1_u * d1_u) + sig * d2_u))

        half = n_probes // 2
        tr_a = torch.mean(d2_l[:, :half], dim=-1, keepdim=True)
        tr_b = torch.mean(d2_l[:, half:], dim=-1, keepdim=True)
        tr_all = torch.mean(d2_l, dim=-1, keepdim=True)
        sig_gl = torch.matmul(grad_l, sigma)
        quad = 0.5 * torch.sum(sig_gl * sig_gl, dim=-1, keepdim=True)
        adv_t = -lt + torch.sum(drift_nd_torch(x, xi, domain=self.domain) * grad_l, dim=-1, keepdim=True) + eps * quad
        with torch.no_grad():
            self._last_b4_det = ((-(psi * phi)).detach(), lt.detach(), adv_t.detach())
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.clamp(self.forward(xi, x, t), max=0.0))

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
            eps = xi[:, 2:3]
            if self.bench == "b1":
                psi_n = (xi[:, 3:4] - x) / 1.5
                zr, on_neg = torch.zeros_like(psi_n), -torch.ones_like(psi_n)
                inv_sq_eps = 1.0 / torch.sqrt(torch.clamp(eps, min=1e-4))
                z = self._trunk_inputs(xi, x, t_s)
                zx = torch.cat([on_neg / 1.5, on_neg * inv_sq_eps / 6.0, zr, zr, -on_neg / 0.75], dim=-1)
                zt = torch.cat([zr, zr, 0.5 / torch.sqrt(5.0 * t_s), torch.full_like(t_s, 0.2), zr], dim=-1)
                h, _, _, ht = self.trunk.forward_jet(z, zx, torch.zeros_like(z), zt, c_u=c_u, c_v=c_v)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                l_val, lt = -psi_n * F.softplus(g), -psi_n * torch.sigmoid(g) * gt
            elif self.bench == "b2":
                psi, _, _, _, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                psi_n = psi * inv_r
                l_val, lt = -psi_n * F.softplus(g), -psi_n * torch.sigmoid(g) * gt
            elif self.bench == "b3":
                d, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                psi_n = d / 1.25
                l_val, lt = -psi_n * F.softplus(g), -psi_n * torch.sigmoid(g) * gt
            else:
                s, _, psi, _, _, inv_b2, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
                h, ht = _trunk_t_jet(self.trunk, z, zt, c_u=c_u, c_v=c_v)
                g, gt = torch.sum(bv * h, -1, True) + bias, torch.sum(bv * ht, -1, True)
                a_val, a_t = self._b4_slab_coeff(eps, t_s)
                q = ((s * s) * inv_b2) * psi
                u_raw = a_val * q + g
                l_val, lt = -psi * F.softplus(u_raw), -psi * torch.sigmoid(u_raw) * (a_t * q + gt)
            return torch.clamp(torch.exp(torch.clamp(l_val, max=0.0)) * lt, min=0.0)


def train_score_logpde_hardbc(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
    hidden_dims: list[int] | None = None,
    fair_parity: bool = False,
) -> tuple[Score_LogPDE_HardBC, dict[str, Any]]:
    """Train parameter-matched Score-LogPDE (Hard-BC + RBA [1, 10] + IG-IC)."""
    rng = np.random.default_rng(seed)
    model = Score_LogPDE_HardBC(bench, domain, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    ema = EMAModel(model, decay=0.992) if fair_parity else None

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    if not fair_parity:
        n_rba_params = min(96, 2 * batch_params)
        pts_rba = max(1, 8192 // max(n_rba_params, 1))
        _, rba_x, rba_t, _, _, _, rba_xi_pool, rba_pidx, _, _ = _draw_uniform_and_ic(
            bench, n_rba_params, pts_rba, n_ic, ic_pool, domain, rng, device
        )
        rba_w = torch.ones((len(rba_x), 1), dtype=torch.float32, device=device)

    _flog = logging.getLogger("frontier")
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    n_probes_use = 8 if (fair_parity and bench == "b4") else 4
    for ep in range(1, epochs + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        if fair_parity:
            xi_b, xb, tb, xi_ic, x_ic, pf_ic, v_ic_raw, xi_pde_u, pidx, xi_ic_u, ic_idx = _draw_uniform_and_ic_v(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            xi_encode_pde = xi_pde_u
        else:
            sel = torch.from_numpy(rng.integers(0, len(rba_x), size=colloc_pts, dtype=np.int64)).to(device)
            pidx = rba_pidx[sel]
            xi_b, xb, tb = rba_xi_pool[pidx], rba_x[sel], rba_t[sel]
            _, _, _, xi_ic, x_ic, pf_ic, _, _, xi_ic_u, ic_idx = _draw_uniform_and_ic(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            v_ic_raw = None
            xi_encode_pde = rba_xi_pool

        opt.zero_grad(set_to_none=True)
        b_all = model._encode(torch.cat([xi_encode_pde, xi_ic_u], dim=0))
        b_pde = b_all[pidx]
        b_ic = b_all[len(xi_encode_pde) + ic_idx]
        res, res_a, res_b = model.score_residual_jet(b_pde, xi_b, xb, tb, n_probes=n_probes_use)

        if fair_parity:
            new_w = 1.0
        else:
            with torch.no_grad():
                r_abs = torch.abs(res.detach())
                r_norm = r_abs / (torch.max(r_abs) + 1e-8)
                new_w = torch.clamp(0.999 * rba_w[sel] + 0.05 * r_norm, min=1.0, max=10.0)
                rba_w[sel] = new_w

        w_t = torch.sqrt(torch.clamp(tb / domain.t_max, min=0.05))
        if res_a is not None and res_b is not None:
            if fair_parity:
                with torch.no_grad():
                    b4_det = getattr(model, "_last_b4_det", None)
                    if b4_det is not None:
                        l_det, lt_det, adv_det = b4_det
                    else:
                        l_det = model.forward_with_branch(b_pde, xi_b, xb, tb)
                        lt_det = torch.zeros_like(l_det)
                        adv_det = 0.5 * (res_a + res_b).detach()
                    act_ratio = torch.abs(l_det)
                    scale_det = 1.0 + 0.03 * act_ratio + 0.02 * tb * torch.abs(lt_det)
                    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 28.0).pow(2) / 64.0)
                    r_adv = adv_det / scale_det
                    inv_sc = torch.rsqrt(1.0 + 0.05 * r_adv * r_adv)
                loss_pde = torch.mean(w_act * (w_t / scale_det) ** 2 * inv_sc * (res_a * res_b))
            else:
                r_mid = 0.5 * (res_a + res_b).detach()
                inv_sc = torch.rsqrt(1.0 + 0.05 * r_mid * r_mid)
                loss_pde = torch.mean((new_w * w_t) ** 2 * (res_a * res_b) * inv_sc)
        else:
            inv_sc = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean((new_w * w_t) ** 2 * (res * res) * inv_sc)

        t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
        log_pf_ic = torch.log(torch.clamp(pf_ic, min=1e-12))
        l_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
        if fair_parity and bench == "b4":
            act_ic = torch.abs(log_pf_ic)
            w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
            w_ic = torch.sqrt(w_valid_ic) / (1.0 + act_ic)
        else:
            w_ic = 1.0 / (1.0 + torch.abs(log_pf_ic))
        loss_ic = torch.mean((w_ic * (l_pred_ic - log_pf_ic)) ** 2)

        loss_nbc = torch.zeros((), dtype=xb.dtype, device=device)
        if fair_parity and bench == "b1":
            t_bc = torch.from_numpy(
                rng.uniform(domain.t_min, domain.t_max, size=(len(x_ic), 1)).astype(np.float32)
            ).to(device)
            x_bc = torch.full_like(t_bc, float(domain.x_left))
            eps_bc = torch.clamp(xi_ic[:, 2:3], min=1e-4)
            bv_ic, bias_ic, c_u_ic, c_v_ic = unpack_branch_output(b_ic, model.latent_dim_r, True, model.trunk)
            psi_n_bc = (xi_ic[:, 3:4] - x_bc) / 1.5
            zr_bc, on_neg_bc = torch.zeros_like(psi_n_bc), -torch.ones_like(psi_n_bc)
            inv_sq_eps_bc = 1.0 / torch.sqrt(eps_bc)
            z_bc = model._trunk_inputs(xi_ic, x_bc, t_bc)
            zx_bc = torch.cat([on_neg_bc / 1.5, on_neg_bc * inv_sq_eps_bc / 6.0, zr_bc, zr_bc, -on_neg_bc / 0.75], dim=-1)
            h_bc, hx_bc, _, _ = model.trunk.forward_jet(
                z_bc, zx_bc, torch.zeros_like(z_bc), torch.zeros_like(z_bc), c_u=c_u_ic, c_v=c_v_ic
            )
            g_bc = torch.sum(bv_ic * h_bc, -1, True) + bias_ic
            gx_bc = torch.sum(bv_ic * hx_bc, -1, True)
            lx_bc = F.softplus(g_bc) / 1.5 - psi_n_bc * torch.sigmoid(g_bc) * gx_bc
            w_nbc = (t_bc / (0.5 + t_bc)) * torch.clamp(0.08 / eps_bc, min=0.60, max=2.80)
            loss_nbc = torch.mean((w_nbc * (-eps_bc * lx_bc)) ** 2)

        loss = loss_pde + 10.0 * loss_ic + loss_nbc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ema is not None and ep > epochs // 2:
            ema.update(model)
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            el = time.perf_counter() - t0
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": el})
            if ep == 1 or ep % 1000 == 0 or ep == epochs:
                _flog.info("[Score-LogPDE-HardBC %s] ep %d/%d | total=%.4e | %.1fs", bench, ep, epochs, float(loss.detach()), el)
    if ema is not None:
        ema.copy_to(model)
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}


class ChebyKANLayer(nn.Module):
    """Degree-4 Chebyshev Kolmogorov-Arnold Network layer (Abueidda et al., CMAME 2025) with exact 2nd-order jets."""

    def __init__(self, in_features: int, out_features: int, degree: int = 4) -> None:
        super().__init__()
        if degree != 4:
            raise ValueError(f"ChebyKANLayer analytic jet supports degree=4, got {degree}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.degree = int(degree)
        self.cheby_coeffs = nn.Parameter(torch.empty(self.out_features, self.in_features, self.degree + 1))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1.0 / math.sqrt(float(self.in_features * (self.degree + 1))))

    def _w_flat(self) -> torch.Tensor:
        return self.cheby_coeffs.reshape(self.out_features, self.in_features * (self.degree + 1))

    @staticmethod
    def _basis_012(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.tanh(0.5 * x)
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        ones = torch.ones_like(u)
        zeros = torch.zeros_like(u)
        t_val = torch.stack([ones, u, 2.0 * u2 - 1.0, 4.0 * u3 - 3.0 * u, 8.0 * u4 - 8.0 * u2 + 1.0], dim=-1)
        dt_u = torch.stack([zeros, ones, 4.0 * u, 12.0 * u2 - 3.0, 32.0 * u3 - 16.0 * u], dim=-1)
        d2t_u = torch.stack([zeros, zeros, 4.0 * ones, 24.0 * u, 96.0 * u2 - 16.0], dim=-1)
        u1 = 0.5 * (1.0 - u2)
        u_sec = -u * u1
        phi_p = dt_u * u1.unsqueeze(-1)
        phi_pp = d2t_u * (u1 * u1).unsqueeze(-1) + dt_u * u_sec.unsqueeze(-1)
        return t_val, phi_p, phi_pp, u1, u_sec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = torch.tanh(0.5 * x)
        u2 = u * u
        t_val = torch.stack(
            [torch.ones_like(u), u, 2.0 * u2 - 1.0, 4.0 * u2 * u - 3.0 * u, 8.0 * u2 * u2 - 8.0 * u2 + 1.0],
            dim=-1,
        )
        return F.linear(t_val.reshape(-1, self.in_features * 5), self._w_flat(), self.bias)

    def forward_t_jet(self, x: torch.Tensor, xt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_val, phi_p, _, _, _ = self._basis_012(x)
        wf = self._w_flat()
        y = F.linear(t_val.reshape(-1, self.in_features * 5), wf, self.bias)
        yt = F.linear((phi_p * xt.unsqueeze(-1)).reshape(-1, self.in_features * 5), wf)
        return y, yt, phi_p

    def forward_2nd_jet(
        self, x: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propagate arbitrary trailing batch shape on (x1, x2) -> (y, y1, y2)."""
        t_val, phi_p, phi_pp, _, _ = self._basis_012(x)
        wf = self._w_flat()
        y = F.linear(t_val.reshape(x.shape[0], self.in_features * 5), wf, self.bias)
        phi_p_e = phi_p.unsqueeze(1) if x1.ndim == 3 else phi_p
        phi_pp_e = phi_pp.unsqueeze(1) if x1.ndim == 3 else phi_pp
        g1 = (phi_p_e * x1.unsqueeze(-1)).reshape(-1, self.in_features * 5)
        g2 = (phi_pp_e * (x1 * x1).unsqueeze(-1) + phi_p_e * x2.unsqueeze(-1)).reshape(-1, self.in_features * 5)
        y1 = F.linear(g1, wf)
        y2 = F.linear(g2, wf)
        if x1.ndim == 3:
            y1 = y1.view(x.shape[0], x1.shape[1], self.out_features)
            y2 = y2.view(x.shape[0], x1.shape[1], self.out_features)
        return y, y1, y2


class ChebyKANNet(nn.Module):
    """Multi-layer Chebyshev KAN network (DeepOKAN backbone) supporting exact 2nd-order & O(1) STDE jets."""

    def __init__(self, in_dim: int, width: int, out_dim: int, n_kan_layers: int = 3, degree: int = 4) -> None:
        super().__init__()
        self.activation_name = "cheby_kan"
        self.hidden_width = int(width)
        dims = [in_dim] + [self.hidden_width] * n_kan_layers
        self.kan_layers = nn.ModuleList([ChebyKANLayer(dims[i], dims[i + 1], degree=degree) for i in range(n_kan_layers)])
        self.lin_out = nn.Linear(self.hidden_width, out_dim)
        nn.init.xavier_normal_(self.lin_out.weight, gain=0.25)
        nn.init.zeros_(self.lin_out.bias)

    def forward(
        self, z: torch.Tensor, c_u: torch.Tensor | None = None, c_v: torch.Tensor | None = None
    ) -> torch.Tensor:
        del c_u, c_v
        h = z
        for layer in self.kan_layers:
            h = layer(h)
        return self.lin_out(h)

    def forward_t_jet(
        self, z: torch.Tensor, zt: torch.Tensor, c_u: torch.Tensor | None = None, c_v: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del c_u, c_v
        h, ht = z, zt
        for layer in self.kan_layers:
            h, ht, _ = layer.forward_t_jet(h, ht)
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
        del c_u, c_v
        n_pts = z.shape[0]
        h, hx, hxx, ht = z, zx, zxx, zt
        for layer in self.kan_layers:
            t_val, phi_p, phi_pp, _, _ = layer._basis_012(h)
            wf = layer._w_flat()
            h_next = F.linear(t_val.reshape(n_pts, layer.in_features * 5), wf, layer.bias)
            d1_pair = torch.stack([hx, ht], dim=1)
            p1_pair = F.linear(
                (phi_p.unsqueeze(1) * d1_pair.unsqueeze(-1)).reshape(n_pts * 2, layer.in_features * 5), wf
            ).view(n_pts, 2, layer.out_features)
            g2 = (phi_pp * (hx * hx).unsqueeze(-1) + phi_p * hxx.unsqueeze(-1)).reshape(n_pts, layer.in_features * 5)
            hxx = F.linear(g2, wf)
            hx, ht = p1_pair[:, 0, :], p1_pair[:, 1, :]
            h = h_next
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
        del c_u, c_v
        h, hx, hv1, hv2, ht = z, jx, dv, dvv, zt
        n_pts = z.shape[0]
        k1, k2 = jx.shape[1], dv.shape[1]
        for layer in self.kan_layers:
            t_val, phi_p, phi_pp, _, _ = layer._basis_012(h)
            wf = layer._w_flat()
            h_next = F.linear(t_val.reshape(n_pts, layer.in_features * 5), wf, layer.bias)
            d1_all = torch.cat([hx, hv1, ht.unsqueeze(1)], dim=1)
            p1_all = F.linear(
                (phi_p.unsqueeze(1) * d1_all.unsqueeze(-1)).reshape(-1, layer.in_features * 5), wf
            ).view(n_pts, k1 + k2 + 1, layer.out_features)
            hx = p1_all[:, :k1, :]
            hv1_n = p1_all[:, k1 : k1 + k2, :]
            ht = p1_all[:, -1, :]
            hv2_n = F.linear(
                (phi_pp.unsqueeze(1) * (hv1 * hv1).unsqueeze(-1) + phi_p.unsqueeze(1) * hv2.unsqueeze(-1)).reshape(
                    -1, layer.in_features * 5
                ),
                wf,
            ).view(n_pts, k2, layer.out_features)
            h, hv1, hv2 = h_next, hv1_n, hv2_n
        wt_out = self.lin_out.weight.t()
        return self.lin_out(h), hx @ wt_out, hv1 @ wt_out, hv2 @ wt_out, F.linear(ht, self.lin_out.weight)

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
        del c_u, c_v
        n_pts, k_probes, _ = dv_z.shape
        h, hv1, hv2, ht = z, dv_z, dv2_z, zt
        phi_p_cache: list[torch.Tensor] = []
        for layer in self.kan_layers:
            t_val, phi_p, phi_pp, _, _ = layer._basis_012(h)
            phi_p_cache.append(phi_p)
            wf = layer._w_flat()
            h_next = F.linear(t_val.reshape(n_pts, layer.in_features * 5), wf, layer.bias)
            phi_p_e = phi_p.unsqueeze(1)
            phi_pp_e = phi_pp.unsqueeze(1)
            hv1_n = F.linear((phi_p_e * hv1.unsqueeze(-1)).reshape(-1, layer.in_features * 5), wf).view(
                n_pts, k_probes, layer.out_features
            )
            hv2_n = F.linear(
                (phi_pp_e * (hv1 * hv1).unsqueeze(-1) + phi_p_e * hv2.unsqueeze(-1)).reshape(-1, layer.in_features * 5),
                wf,
            ).view(n_pts, k_probes, layer.out_features)
            ht = F.linear((phi_p * ht.unsqueeze(-1)).reshape(-1, layer.in_features * 5), wf)
            h, hv1, hv2 = h_next, hv1_n, hv2_n

        out = self.lin_out(h)
        hv1_k = F.linear(hv1, self.lin_out.weight)
        hv2_k = F.linear(hv2, self.lin_out.weight)
        ht_out = F.linear(ht, self.lin_out.weight)

        g_adj = F.linear(b_vec, self.lin_out.weight.t())
        for layer, phi_p in zip(reversed(self.kan_layers), reversed(phi_p_cache)):
            w_proj = F.linear(g_adj, layer._w_flat().t()).view(n_pts, layer.in_features, 5)
            g_adj = torch.sum(w_proj * phi_p, dim=-1)

        d1_g = torch.sum(b_vec.unsqueeze(1) * hv1_k, dim=-1)
        d2_g = torch.sum(b_vec.unsqueeze(1) * hv2_k, dim=-1)
        return out, d1_g, d2_g, g_adj, ht_out


class DeepOKAN_HJB_HardBC(PirateNet_HJB_HardBC):
    """Parameter-matched (~73k) Chebyshev DeepOKAN (Abueidda et al., CMAME 2025) + Hard-BC + RBA + IG-IC."""

    def __init__(
        self,
        bench: str,
        domain: Any,
        kan_width: int = 76,
        latent_dim_r: int = 64,
        degree: int = 4,
    ) -> None:
        nn.Module.__init__(self)
        self.bench = bench
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        trunk_in = (getattr(domain, "d", 1) + 7) if bench == "b4" else {"b1": 5, "b2": 8, "b3": 8}[bench]
        self.trunk = ChebyKANNet(trunk_in, kan_width, latent_dim_r, n_kan_layers=2, degree=degree)
        self.branch = ChebyKANNet(4, kan_width, latent_dim_r + 1, n_kan_layers=2, degree=degree)
        if bench == "b4":
            self.register_buffer("sigma_mat", build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr))

    def _unpack(self, b_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        r = self.latent_dim_r
        return b_out[:, :r], b_out[:, r : r + 1], None, None


def train_deepokan_hjb(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
    fair_parity: bool = False,
) -> tuple[DeepOKAN_HJB_HardBC, dict[str, Any]]:
    """Train parameter-matched Chebyshev DeepOKAN-HJB variant (ChebyKAN + RBA + Hard-BC)."""
    rng = np.random.default_rng(seed)
    model = DeepOKAN_HJB_HardBC(bench, domain, kan_width=76, latent_dim_r=64, degree=4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=min(float(lr), 1.0e-3))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    ema = EMAModel(model, decay=0.992) if fair_parity else None

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    if not fair_parity:
        n_rba_params = min(96, 2 * batch_params)
        pts_rba = max(1, 8192 // max(n_rba_params, 1))
        _, rba_x, rba_t, _, _, _, rba_xi_pool, rba_pidx, _, _ = _draw_uniform_and_ic(
            bench, n_rba_params, pts_rba, n_ic, ic_pool, domain, rng, device
        )
        rba_w = torch.ones((len(rba_x), 1), dtype=torch.float32, device=device)

    _flog = logging.getLogger("frontier")
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    n_probes_use = 8 if (fair_parity and bench == "b4") else 4
    for ep in range(1, epochs + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        if fair_parity:
            xi_b, xb, tb, xi_ic, x_ic, pf_ic, v_ic_raw, xi_pde_u, pidx, xi_ic_u, ic_idx = _draw_uniform_and_ic_v(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            xi_encode_pde = xi_pde_u
        else:
            sel = torch.from_numpy(rng.integers(0, len(rba_x), size=colloc_pts, dtype=np.int64)).to(device)
            pidx = rba_pidx[sel]
            xi_b, xb, tb = rba_xi_pool[pidx], rba_x[sel], rba_t[sel]
            _, _, _, xi_ic, x_ic, pf_ic, _, _, xi_ic_u, ic_idx = _draw_uniform_and_ic(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
            v_ic_raw = None
            xi_encode_pde = rba_xi_pool

        opt.zero_grad(set_to_none=True)
        b_all = model._encode(torch.cat([xi_encode_pde, xi_ic_u], dim=0))
        b_pde = b_all[pidx]
        b_ic = b_all[len(xi_encode_pde) + ic_idx]
        res, res_a, res_b = model.hjb_residual_jet(b_pde, xi_b, xb, tb, n_probes=n_probes_use)

        if fair_parity:
            new_w = 1.0
        else:
            with torch.no_grad():
                r_abs = torch.abs(res.detach())
                r_norm = r_abs / (torch.max(r_abs) + 1e-8)
                new_w = torch.clamp(0.999 * rba_w[sel] + 0.05 * r_norm, min=1.0, max=10.0)
                rba_w[sel] = new_w

        w_t = torch.sqrt(torch.clamp(tb / domain.t_max, min=0.05))
        if res_a is not None and res_b is not None:
            if fair_parity:
                eps_safe = torch.clamp(xi_b[:, 2:3], min=1e-4)
                with torch.no_grad():
                    b4_det = getattr(model, "_last_b4_det", None)
                    if b4_det is not None:
                        v_det, vt_det, adv_det = b4_det
                    else:
                        v_det = model.forward_with_branch(b_pde, xi_b, xb, tb)
                        vt_det = torch.zeros_like(v_det)
                        adv_det = 0.5 * (res_a + res_b).detach()
                    act_ratio = torch.abs(v_det) / eps_safe
                    scale_det = 1.0 + 0.03 * act_ratio + 0.02 * tb * (torch.abs(vt_det) / eps_safe)
                    w_act = 1.0 / (1.0 + torch.relu(act_ratio - 28.0).pow(2) / 64.0)
                    r_adv = adv_det / (eps_safe * scale_det)
                    inv_sc = torch.rsqrt(1.0 + 0.05 * r_adv * r_adv)
                loss_pde = torch.mean(w_act * (w_t / scale_det) ** 2 * inv_sc * ((res_a / eps_safe) * (res_b / eps_safe)))
            else:
                r_mid = 0.5 * (res_a + res_b).detach()
                inv_sc = torch.rsqrt(1.0 + 0.05 * r_mid * r_mid)
                loss_pde = torch.mean((new_w * w_t) ** 2 * (res_a * res_b) * inv_sc)
        else:
            inv_sc = torch.rsqrt(1.0 + 0.05 * res.detach() * res.detach())
            loss_pde = torch.mean((new_w * w_t) ** 2 * (res * res) * inv_sc)

        if fair_parity and bench == "b1":
            loss_ic = torch.zeros((), dtype=xb.dtype, device=device)
        else:
            t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=device)
            v_pred_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
            if fair_parity and v_ic_raw is not None:
                v_ig_ic = v_ic_raw
            else:
                v_ig_ic = -torch.clamp(xi_ic[:, 2:3], min=1e-4) * torch.log(torch.clamp(pf_ic, min=1e-12))
            if fair_parity and bench == "b4":
                eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
                act_ic = v_ig_ic / eps_ic
                w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
                w_ic = torch.sqrt(w_valid_ic) / (eps_ic + v_ig_ic)
            else:
                w_ic = 1.0 / (1.0 + v_ig_ic)
            loss_ic = torch.mean((w_ic * (v_pred_ic - v_ig_ic)) ** 2)

        loss_nbc = torch.zeros((), dtype=xb.dtype, device=device)
        if fair_parity and bench == "b1":
            t_bc = torch.from_numpy(
                rng.uniform(domain.t_min, domain.t_max, size=(len(x_ic), 1)).astype(np.float32)
            ).to(device)
            x_bc = torch.full_like(t_bc, float(domain.x_left))
            bv_ic, bias_ic, cu_ic, cv_ic = model._unpack(b_ic)
            _, z_bc, zx_bc, _ = model._b1_features(xi_ic[:, 2:3], xi_ic[:, 3:4], x_bc, t_bc)
            h_bc, hx_bc, _, _ = model.trunk.forward_jet(
                z_bc, zx_bc, torch.zeros_like(z_bc), torch.zeros_like(z_bc), c_u=cu_ic, c_v=cv_ic
            )
            g_bc = torch.sum(bv_ic * h_bc, -1, True) + bias_ic
            gx_bc = torch.sum(bv_ic * hx_bc, -1, True)
            _, wx_bc, _, _ = model._b1_w_terms(
                xi_ic, x_bc, t_bc, g_bc, gx_bc, torch.zeros_like(gx_bc), torch.zeros_like(gx_bc)
            )
            _, vxbm_bc, _, _ = v_bm_jet(x_bc, t_bc, xi_ic[:, 2:3], xi_ic[:, 3:4])
            w_nbc = (t_bc / (0.5 + t_bc)) * torch.clamp(0.08 / torch.clamp(xi_ic[:, 2:3], min=1e-4), min=0.60, max=2.80)
            loss_nbc = torch.mean((w_nbc * (wx_bc + vxbm_bc)) ** 2)

        loss = loss_pde + 10.0 * loss_ic + loss_nbc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ema is not None and ep > epochs // 2:
            ema.update(model)
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            el = time.perf_counter() - t0
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": el})
            if ep == 1 or ep % 1000 == 0 or ep == epochs:
                _flog.info("[DeepOKAN-HJB %s] ep %d/%d | total=%.4e | %.1fs", bench, ep, epochs, float(loss.detach()), el)
    if ema is not None:
        ema.copy_to(model)
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}
