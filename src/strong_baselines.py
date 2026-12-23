"""Strong 2024-2026 parameter-matched baselines across B1-B4.

Includes:
  1. MV_DeepONet (Wang et al., arXiv:2609.33649): Measure-valued FPFT histogram + W2 CDF operator.
  2. RBAModMLP_BKE (Wang et al., 2022 + Anagnostopoulos et al., CMAME 2024): GatedModMLP + RBA weights.
  3. LogHJB_DONIS (Cole-Hopf log-HJB GatedModMLP + Varadhan IC + Soft BC + DONIS residual IS).
  4. Amortized_VarGradSOC_ND (Parametric relative-entropy + VarGrad SOC operator for B4).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import (
    GatedModMLP,
    build_branch_and_trunk,
    dual_boundary_coord_jet,
    normalize_params,
    trunk_features_jet,
    unpack_branch_output,
)
from src.models_2d import _disk_boundary_features_jet, normalize_params_2d
from src.models_nd import (
    _slab_features_nd,
    _trunk_grad_x_from_grad_z,
    _trunk_stde_forward_and_adjoint,
    _trunk_t_jet,
    normalize_params_nd,
)
from src.models_rul_2d import _rect_rul_features_jet, normalize_params_rul_2d
from src.physics import DoubleWellDomain, drift_np, drift_torch, sample_parameters
from src.physics_2d import Duffing2DDomain, drift_2d_np, drift_2d_torch, sample_parameters_2d
from src.physics_nd import (
    CoupledChainDomain,
    build_sigma_nd_np,
    build_sigma_nd_torch,
    drift_nd_np,
    drift_nd_torch,
    sample_parameters_nd,
)
from src.physics_rul_2d import RUL2DDomain, drift_rul_2d_np, drift_rul_2d_torch, sample_parameters_rul_2d


def _norm_xi(bench: str, xi: torch.Tensor) -> torch.Tensor:
    if bench == "b1":
        return normalize_params(xi)
    if bench == "b2":
        return normalize_params_2d(xi)
    if bench == "b3":
        return normalize_params_rul_2d(xi)
    if bench == "b4":
        return normalize_params_nd(xi)
    raise ValueError(f"Unknown bench: {bench}")


def _state_psi(bench: str, xi: torch.Tensor, x: torch.Tensor, domain: Any) -> torch.Tensor:
    if bench == "b1":
        return torch.clamp(xi[:, 3:4] - x, min=0.0) / 1.5
    if bench == "b2":
        r_max = torch.clamp(xi[:, 3:4], min=1e-2)
        return torch.clamp(r_max * r_max - torch.sum(x * x, dim=-1, keepdim=True), min=0.0) / (2.0 * r_max * r_max)
    if bench == "b3":
        return torch.clamp(xi[:, 3:4] - x[:, 0:1], min=0.0) / torch.clamp(xi[:, 3:4] - domain.x1_min, min=1e-2)
    if bench == "b4":
        inv_sqd = 1.0 / math.sqrt(domain.d)
        s = torch.sum(x, dim=-1, keepdim=True) * inv_sqd
        b_th = torch.clamp(xi[:, 3:4], min=1e-2)
        return torch.clamp(b_th * b_th - s * s, min=0.0) / (2.0 * b_th * b_th)
    raise ValueError(f"Unknown bench: {bench}")


def _mv_trunk_features(bench: str, xi: torch.Tensor, x: torch.Tensor, domain: Any) -> torch.Tensor:
    psi = _state_psi(bench, xi, x, domain)
    eps_n = torch.sqrt(torch.clamp(xi[:, 2:3], min=1e-4))
    if bench == "b1":
        return torch.cat([(x + 0.75) / 0.75, psi, psi / eps_n], dim=-1)
    if bench == "b2":
        r_max = torch.clamp(xi[:, 3:4], min=1e-2)
        return torch.cat([x / r_max, psi, psi / eps_n], dim=-1)
    if bench == "b3":
        x1_n = x[:, 0:1] / 1.25
        x2_n = x[:, 1:2] / domain.s_max
        return torch.cat([x1_n, x2_n, psi, psi / eps_n], dim=-1)
    b_th = torch.clamp(xi[:, 3:4], min=1e-2)
    s = torch.sum(x, dim=-1, keepdim=True) / math.sqrt(domain.d)
    return torch.cat([x / b_th, s / b_th, psi, psi / eps_n], dim=-1)


class MV_DeepONet(nn.Module):
    """Measure-Valued Neural Operator (Wang et al., 2026, arXiv:2609.33649) for parametric FPFT laws."""

    def __init__(
        self,
        bench: str,
        domain: Any,
        n_bins: int = 48,
        hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.bench = bench
        self.domain = domain
        self.n_bins = int(n_bins)
        h_dims = hidden_dims or [96, 96, 96]
        trunk_in = (getattr(domain, "d", 1) + 3) if bench == "b4" else {"b1": 3, "b2": 4, "b3": 4}[bench]

        self.latent_dim_r = latent_dim_r
        self.branch, self.trunk = build_branch_and_trunk(
            4, trunk_in, h_dims, h_dims, latent_dim_r, activation, use_gated_mlp=True
        )
        # Project latent basis features to (n_bins + 1) discrete FPFT + survival logits
        self.head = nn.Linear(latent_dim_r, self.n_bins + 1)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_logits(self, xi: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        b_out = self.branch(_norm_xi(self.bench, xi))
        bv, b_bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        z = _mv_trunk_features(self.bench, xi, x, self.domain)
        h = self.trunk(z, c_u=c_u, c_v=c_v)
        feat = bv * h + b_bias / float(self.latent_dim_r)
        return self.head(torch.tanh(feat))

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = F.softmax(self.forward_logits(xi, x), dim=-1)
            zeros = torch.zeros((len(probs), 1), device=probs.device, dtype=probs.dtype)
            cdf_knots = torch.cat([zeros, torch.cumsum(probs[:, :-1], dim=-1)], dim=-1)
            dt = self.domain.t_max / float(self.n_bins)
            u = torch.clamp(t[:, 0] / dt, 0.0, float(self.n_bins) - 1e-5)
            idx0 = torch.floor(u).long()
            idx1 = torch.clamp(idx0 + 1, max=self.n_bins)
            frac = u - idx0.float()
            f0 = cdf_knots[torch.arange(len(probs), device=probs.device), idx0]
            f1 = cdf_knots[torch.arange(len(probs), device=probs.device), idx1]
            pf = f0 + frac * (f1 - f0)
            return torch.clamp(pf.unsqueeze(-1), 1e-12, 1.0)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = F.softmax(self.forward_logits(xi, x), dim=-1)
            dt = self.domain.t_max / float(self.n_bins)
            u = torch.clamp(t[:, 0] / dt, 0.0, float(self.n_bins) - 1e-5)
            idx = torch.clamp(torch.floor(u).long(), 0, self.n_bins - 1)
            dens = probs[torch.arange(len(probs), device=probs.device), idx] / dt
            return torch.clamp(dens.unsqueeze(-1), min=0.0)


def generate_mv_dataset(
    bench: str,
    domain: Any,
    rng: np.random.Generator,
    n_trajs: int = 4096,
    n_bins: int = 48,
    sub_steps: int = 4,
) -> dict[str, np.ndarray]:
    """Simulate Gobet-shifted FPFT exit times across parameter & initial state tuples."""
    n_steps = n_bins * sub_steps
    dt = domain.t_max / float(n_steps)
    d = 1 if bench == "b1" else (2 if bench in ("b2", "b3") else domain.d)

    if bench == "b1":
        xi = sample_parameters(n_trajs, domain, rng)
        x = np.empty((n_trajs, 1), dtype=np.float32)
        h = n_trajs // 2
        x[:h, 0] = rng.normal(-0.8, 0.32, size=h).clip(domain.x_left, xi[:h, 3] - 0.02)
        x[h:, 0] = rng.uniform(domain.x_left, xi[h:, 3] - 0.01)
    elif bench == "b2":
        xi = sample_parameters_2d(n_trajs, domain, rng)
        rad = xi[:, 3] * np.sqrt(rng.uniform(0.0, 0.96, size=n_trajs)).astype(np.float32)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_trajs).astype(np.float32)
        x = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
    elif bench == "b3":
        xi = sample_parameters_rul_2d(n_trajs, domain, rng)
        x = np.empty((n_trajs, 2), dtype=np.float32)
        h = n_trajs // 2
        x[:h, 0] = rng.uniform(-0.35, 0.55, size=h)
        x[h:, 0] = xi[h:, 3] * rng.uniform(0.0, 0.92, size=n_trajs - h)
        x[:, 1] = np.clip(rng.normal(0.0, 0.95, size=n_trajs), -domain.s_max + 0.1, domain.s_max - 0.1)
    else:
        xi = sample_parameters_nd(n_trajs, domain, rng)
        inv_sqd = 1.0 / math.sqrt(d)
        s = rng.uniform(-0.92 * xi[:, 3], 0.92 * xi[:, 3], size=n_trajs).astype(np.float32)[:, None]
        mv_scale = 0.25 * (1.0 if d <= 10 else math.sqrt(10.0 / float(d)))
        g = rng.normal(0.0, mv_scale, size=(n_trajs, d)).astype(np.float32)
        x_perp = g - (np.sum(g, axis=1, keepdims=True) * inv_sqd) * inv_sqd
        x = s * inv_sqd + x_perp

    x0 = x.copy()
    state = x.astype(np.float64).copy()
    hit_step = np.full(n_trajs, n_bins, dtype=np.int64)
    alive = np.ones(n_trajs, dtype=bool)
    eps = xi[:, 2].astype(np.float64)
    sq_dt = np.sqrt(eps * dt)

    if bench == "b4":
        sig_nd = build_sigma_nd_np(d, rho_corr=domain.rho_corr)
        inv_sqd = 1.0 / math.sqrt(d)

    for step in range(n_steps):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        st = state[idx]
        if bench == "b1":
            f = drift_np(st[:, 0], xi[idx, 0], xi[idx, 1])
            nxt = st[:, 0] + f * dt + sq_dt[idx] * rng.standard_normal(len(idx))
            nxt = np.where(nxt < domain.x_left, 2.0 * domain.x_left - nxt, nxt)
            state[idx, 0] = nxt
            hit = nxt >= (xi[idx, 3] - 0.5826 * sq_dt[idx])
        elif bench == "b2":
            f1, f2 = drift_2d_np(st[:, 0], st[:, 1], xi[idx, 0], xi[idx, 1], mu=domain.mu)
            x2n = st[:, 1] + f2 * dt + sq_dt[idx] * rng.standard_normal(len(idx))
            x1n = st[:, 0] + 0.5 * (st[:, 1] + x2n) * dt
            state[idx, 0], state[idx, 1] = x1n, x2n
            hit = (x1n * x1n + x2n * x2n) >= (xi[idx, 3] ** 2)
        elif bench == "b3":
            f1, f2 = drift_rul_2d_np(st[:, 0], st[:, 1], xi[idx, 0], xi[idx, 1], domain=domain)
            x1n = st[:, 0] + f1 * dt + sq_dt[idx] * domain.sig1 * rng.standard_normal(len(idx))
            x2n = st[:, 1] + f2 * dt + sq_dt[idx] * domain.sig2 * rng.standard_normal(len(idx))
            x1n = np.where(x1n < domain.x1_min, 2.0 * domain.x1_min - x1n, x1n)
            x2n = np.clip(x2n, -domain.s_max, domain.s_max)
            state[idx, 0], state[idx, 1] = x1n, x2n
            hit = x1n >= (xi[idx, 3] - 0.5826 * domain.sig1 * sq_dt[idx])
        else:
            f = drift_nd_np(st, xi[idx, 0], xi[idx, 1], domain=domain)
            z = rng.standard_normal((len(idx), d)) @ sig_nd.T
            nxt = st + f * dt + sq_dt[idx, None] * z
            state[idx] = nxt
            s_val = np.abs(np.sum(nxt, axis=1) * inv_sqd)
            hit = s_val >= (xi[idx, 3] - 0.5826 * sq_dt[idx])

        if np.any(hit):
            bin_id = min(n_bins - 1, step // sub_steps)
            hit_step[idx[hit]] = bin_id
            alive[idx[hit]] = False

    return {"xi": xi, "x0": x0, "hit_bin": hit_step}


def train_mv_deeponet(
    bench: str,
    domain: Any,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    hidden_dims: list[int] | None = None,
    n_trajs: int = 4096,
) -> tuple[MV_DeepONet, dict[str, Any]]:
    """Train Measure-Valued DeepONet with NLL + 1D Wasserstein-2 CDF loss."""
    rng = np.random.default_rng(seed)
    t_gen0 = time.perf_counter()
    ds = generate_mv_dataset(bench, domain, rng, n_trajs=n_trajs)
    gen_s = time.perf_counter() - t_gen0

    model = MV_DeepONet(bench, domain, n_bins=48, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    xi_all = torch.from_numpy(ds["xi"]).to(device)
    x0_all = torch.from_numpy(ds["x0"]).to(device)
    y_all = torch.from_numpy(ds["hit_bin"]).to(device)
    bins_idx = torch.arange(model.n_bins, device=device).unsqueeze(0)

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        idx = torch.from_numpy(rng.integers(0, len(xi_all), size=batch_size, dtype=np.int64)).to(device)
        yb = y_all[idx]
        opt.zero_grad(set_to_none=True)
        logits = model.forward_logits(xi_all[idx], x0_all[idx])
        ce = F.cross_entropy(logits, yb)
        probs = F.softmax(logits, dim=-1)
        cdf_pred = torch.cumsum(probs[:, :-1], dim=-1)
        cdf_true = (yb.unsqueeze(1) <= bins_idx).float()
        w2_loss = torch.mean((cdf_pred - cdf_true) ** 2)
        loss = ce + 2.0 * w2_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": time.perf_counter() - t0})
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0 + gen_s, "history": history}


class RBAModMLP_BKE(nn.Module):
    """Parameter-matched GatedModMLP Linear-BKE DeepONet trained with Residual-Based Attention."""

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

    def _eval_g(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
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
            length = torch.clamp(xi[:, 3:4] - self.domain.x1_min, min=1e-3)
            lift_u = (xi[:, 3:4] - x[:, 0:1]) / length
        else:
            _, _, _, _, _, _, _, z, _ = _slab_features_nd(xi, x, t_s, self.domain)
            lift_u = torch.zeros_like(t_s)
        h = self.trunk(z, c_u=c_u, c_v=c_v)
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
        """Compute exact analytical linear-BKE residual (plus double-sampled pairs on B4)."""
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        assert isinstance(self.trunk, GatedModMLP)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            u, ux, uxx, u_max = dual_boundary_coord_jet(x, xi[:, 3:4], self.domain.x_left)
            z, zx, zxx, zt = trunk_features_jet(u, ux, uxx, u_max, t_s, eps)
            h, hx, hxx, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, dim=-1, keepdim=True) + bias
            gx, gxx, gt = torch.sum(bv * hx, -1, True), torch.sum(bv * hxx, -1, True), torch.sum(bv * ht, -1, True)
            phi = torch.exp(-6.0 * u)
            pf_x = -6.0 * ux * phi + ux * g + u * gx
            pf_xx = (-6.0 * uxx + 36.0 * ux * ux) * phi + uxx * g + 2.0 * ux * gx + u * gxx
            pf_t = u * gt
            res = -pf_t + drift_torch(x, xi) * pf_x + 0.5 * eps * pf_xx
            return res, None, None

        if self.bench == "b2":
            psi, px1, px2, px22, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            u, ux1, ux2, ux22 = psi * inv_r, px1 * inv_r, px2 * inv_r, px22 * inv_r
            phi = torch.exp(-5.0 * u)
            pf_x1 = -5.0 * ux1 * phi + ux1 * g + u * gx1
            pf_x2 = -5.0 * ux2 * phi + ux2 * g + u * gx2
            pf_x22 = (-5.0 * ux22 + 25.0 * ux2 * ux2) * phi + ux22 * g + 2.0 * ux2 * gx2 + u * gx22
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            res = -(u * gt) + f1 * pf_x1 + f2 * pf_x2 + 0.5 * eps * pf_x22
            return res, None, None

        if self.bench == "b3":
            _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
            h, jh_x, _, d2h, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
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
            res = -(u * gt) + f1 * pf_x1 + f2 * (u * gx2) + 0.5 * eps * (s1_sq * pf_x11 + s2_sq * (u * gx22))
            return res, None, None

        # Bench 4: d-dimensional STDE K=4 unbiased double-sampled linear BKE
        from src.models_nd import _trunk_directional_inputs

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, _, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        _, _, dv_z, dv2_z, _, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = _trunk_stde_forward_and_adjoint(
            self.trunk, z, dv_z, dv2_z, zt, bv, c_u=c_u, c_v=c_v
        )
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
        f_drift = drift_nd_torch(x, xi, domain=self.domain)
        adv_t = -(s1 * gt) + torch.sum(f_drift * (s1 * grad_x_g), dim=-1, keepdim=True)
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(xi, x, t), 0.0, 1.0)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
            assert isinstance(self.trunk, GatedModMLP)
            if self.bench == "b1":
                u, ux, uxx, u_max = dual_boundary_coord_jet(x, xi[:, 3:4], self.domain.x_left)
                z, zx, zxx, zt = trunk_features_jet(u, ux, uxx, u_max, t_s, xi[:, 2:3])
                h, _, _, ht = self.trunk.forward_jet(z, zx, zxx, zt, c_u=c_u, c_v=c_v)
                g = torch.sum(bv * h, -1, True) + bias
                pf = torch.exp(-6.0 * u) + u * g
                pf_t = u * torch.sum(bv * ht, -1, True)
            elif self.bench == "b2":
                psi, _, _, _, z, jx, dv, dvv, zt, inv_r = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
                u = psi * inv_r
                g = torch.sum(bv * h, -1, True) + bias
                pf = torch.exp(-5.0 * u) + u * g
                pf_t = u * torch.sum(bv * ht, -1, True)
            elif self.bench == "b3":
                _, z, jx, dvv, zt, _ = _rect_rul_features_jet(xi, x, t_s, self.domain)
                h, _, _, _, ht = self.trunk.forward_directional_jet(z, jx, jx, dvv, zt, c_u=c_u, c_v=c_v)
                u = (xi[:, 3:4] - x[:, 0:1]) / torch.clamp(xi[:, 3:4] - self.domain.x1_min, min=1e-3)
                g = torch.sum(bv * h, -1, True) + bias
                pf = torch.exp(-5.0 * u) + u * g
                pf_t = u * torch.sum(bv * ht, -1, True)
            else:
                _, _, _, _, _, _, _, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
                h, ht = _trunk_t_jet(self.trunk, z, zt, c_u=c_u, c_v=c_v)
                g = torch.sum(bv * h, -1, True) + bias
                pf = torch.sigmoid(g)
                pf_t = pf * (1.0 - pf) * torch.sum(bv * ht, -1, True)
            valid = (pf >= 0.0) & (pf <= 1.0)
            return torch.where(valid, torch.clamp(pf_t, min=0.0), torch.zeros_like(pf_t))


class LogHJB_DONIS(nn.Module):
    """Cole-Hopf Log-HJB GatedModMLP with Varadhan IC + Soft BC + DONIS residual importance sampling."""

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
        z = self._trunk_inputs(xi, x, t_s)
        h = self.trunk(z, c_u=c_u, c_v=c_v)
        return F.softplus(torch.sum(bv * h, dim=-1, keepdim=True) + bias)

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode(xi), xi, x, t)

    def hjb_residual_jet(
        self,
        b_out: torch.Tensor,
        xi: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        n_probes: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute soft-BC viscous HJB residual R_HJB and optional double-sampled pair on B4."""
        t_s = torch.clamp(t, min=1e-4)
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        assert isinstance(self.trunk, GatedModMLP)
        eps = xi[:, 2:3]

        if self.bench == "b1":
            d = xi[:, 3:4] - x
            zr = torch.zeros_like(d)
            on_neg = -torch.ones_like(d)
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
            vx = sig * gx
            vxx = sp_p * (gx * gx) + sig * gxx
            vt = sig * gt
            res = -vt + drift_torch(x, xi) * vx + 0.5 * eps * vxx - 0.5 * (vx * vx)
            return res, None, None

        if self.bench == "b2":
            _, _, _, _, z, jx, dv, dvv, zt, _ = _disk_boundary_features_jet(xi, x, t_s, self.domain.t_max)
            h, jh_x, _, d_x22_h, ht = self.trunk.forward_directional_jet(z, jx, dv, dvv, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            gx1, gx2 = torch.sum(bv * jh_x[:, 0, :], -1, True), torch.sum(bv * jh_x[:, 1, :], -1, True)
            gx22, gt = torch.sum(bv * d_x22_h[:, 0, :], -1, True), torch.sum(bv * ht, -1, True)
            sig = torch.sigmoid(g)
            sp_p = sig * (1.0 - sig)
            vx1, vx2 = sig * gx1, sig * gx2
            vx22 = sp_p * (gx2 * gx2) + sig * gx22
            f1, f2 = drift_2d_torch(x, xi, mu=self.domain.mu)
            res = -(sig * gt) + f1 * vx1 + f2 * vx2 + 0.5 * eps * vx22 - 0.5 * (vx2 * vx2)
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
            vx1, vx2 = sig * gx1, sig * gx2
            vx11, vx22 = sp_p * (gx1 * gx1) + sig * gx11, sp_p * (gx2 * gx2) + sig * gx22
            f1, f2 = drift_rul_2d_torch(x, xi, domain=self.domain)
            s1_sq, s2_sq = self.domain.sig1**2, self.domain.sig2**2
            res = -(sig * gt) + f1 * vx1 + f2 * vx2 + 0.5 * eps * (s1_sq * vx11 + s2_sq * vx22) - 0.5 * (s1_sq * vx1 * vx1 + s2_sq * vx2 * vx2)
            return res, None, None

        from src.models_nd import _trunk_directional_inputs

        d = self.domain.d
        n_pts = len(x)
        s, x_perp, _, _, inv_b, inv_b2, inv_sq_eps, z, zt = _slab_features_nd(xi, x, t_s, self.domain)
        sigma = self.sigma_mat.to(device=x.device, dtype=x.dtype)
        z_rad = torch.randint(0, 2, (n_pts, n_probes, d), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        v_probes = torch.matmul(z_rad, sigma.t())
        _, _, dv_z, dv2_z, _, _ = _trunk_directional_inputs(v_probes, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        h, d1_g, d2_g, grad_z, ht = _trunk_stde_forward_and_adjoint(
            self.trunk, z, dv_z, dv2_z, zt, bv, c_u=c_u, c_v=c_v
        )
        g = torch.sum(bv * h, -1, True) + bias
        gt = torch.sum(bv * ht, -1, True)
        grad_x_g = _trunk_grad_x_from_grad_z(grad_z, s, x_perp, inv_b, inv_b2, inv_sq_eps, d)
        sig = torch.sigmoid(g)
        sp_p = sig * (1.0 - sig)
        grad_v = sig * grad_x_g
        vt = sig * gt
        d2_v = sp_p * (d1_g * d1_g) + sig * d2_g
        half = n_probes // 2
        tr_a = torch.mean(d2_v[:, :half], dim=-1, keepdim=True)
        tr_b = torch.mean(d2_v[:, half:], dim=-1, keepdim=True)
        tr_all = torch.mean(d2_v, dim=-1, keepdim=True)
        sig_gv = torch.matmul(grad_v, sigma)
        quad = 0.5 * torch.sum(sig_gv * sig_gv, dim=-1, keepdim=True)
        f_drift = drift_nd_torch(x, xi, domain=self.domain)
        adv_t = -vt + torch.sum(f_drift * grad_v, dim=-1, keepdim=True) - quad
        return adv_t + 0.5 * eps * tr_all, adv_t + 0.5 * eps * tr_a, adv_t + 0.5 * eps * tr_b

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        return torch.exp(-self.forward(xi, x, t) / eps)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            t_s = torch.clamp(t, min=1e-4)
            b_out = self._encode(xi)
            bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
            assert isinstance(self.trunk, GatedModMLP)
            if self.bench == "b1":
                d = xi[:, 3:4] - x
                zr = torch.zeros_like(d)
                on_neg = -torch.ones_like(d)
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
            v_hat = F.softplus(g)
            vt = torch.sigmoid(g) * gt
            eps = torch.clamp(xi[:, 2:3], min=1e-4)
            pf = torch.exp(-v_hat / eps)
            return torch.clamp(-(pf / eps) * vt, min=0.0)


def _varadhan_ic_and_bc(
    bench: str,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    t_min: float,
    domain: Any,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute drift-free Varadhan IC V_Var = d_n^2 / (2 * sig_perp^2 * t_min) and indexed soft BC batch."""
    n_bc = len(x_ic)
    n_u = min(32, max(16, n_bc // 8))
    bc_idx = torch.from_numpy(rng.integers(0, n_u, size=n_bc, dtype=np.int64)).to(device)
    if bench == "b1":
        d_n = torch.clamp(xi_ic[:, 3:4] - x_ic, min=0.0)
        v_var = 0.5 * (d_n * d_n) / t_min
        xi_bc_u = torch.from_numpy(sample_parameters(n_u, domain, rng)).to(device)
        xi_bc = xi_bc_u[bc_idx]
        x_bc = xi_bc[:, 3:4].clone()
    elif bench == "b2":
        r = torch.clamp(xi_ic[:, 3:4], min=1e-2)
        d_n = torch.clamp(r - torch.linalg.norm(x_ic, dim=-1, keepdim=True), min=0.0)
        v_var = 0.5 * (d_n * d_n) / t_min
        xi_bc_u = torch.from_numpy(sample_parameters_2d(n_u, domain, rng)).to(device)
        xi_bc = xi_bc_u[bc_idx]
        ang = torch.from_numpy(rng.uniform(0.0, 2.0 * np.pi, size=(n_bc, 1)).astype(np.float32)).to(device)
        x_bc = xi_bc[:, 3:4] * torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
    elif bench == "b3":
        d_n = torch.clamp(xi_ic[:, 3:4] - x_ic[:, 0:1], min=0.0)
        v_var = 0.5 * (d_n * d_n) / (domain.sig1 * domain.sig1 * t_min)
        xi_bc_u = torch.from_numpy(sample_parameters_rul_2d(n_u, domain, rng)).to(device)
        xi_bc = xi_bc_u[bc_idx]
        x2_bc = torch.from_numpy(np.clip(rng.normal(0.0, 1.0, size=(n_bc, 1)), -2.5, 2.5).astype(np.float32)).to(device)
        x_bc = torch.cat([xi_bc[:, 3:4], x2_bc], dim=-1)
    else:
        inv_sqd = 1.0 / math.sqrt(domain.d)
        s = torch.sum(x_ic, dim=-1, keepdim=True) * inv_sqd
        b_th = xi_ic[:, 3:4]
        d_n = torch.clamp(torch.minimum(b_th - s, b_th + s), min=0.0)
        v_var = 0.5 * (d_n * d_n) / t_min
        xi_bc_u = torch.from_numpy(sample_parameters_nd(n_u, domain, rng, canonical_prob=0.10)).to(device)
        xi_bc = xi_bc_u[bc_idx]
        signs = np.where(rng.random((n_bc, 1)) < 0.5, -1.0, 1.0).astype(np.float32)
        b_scale = 0.22 * (1.0 if domain.d <= 10 else math.sqrt(10.0 / float(domain.d)))
        g = rng.normal(0.0, b_scale, size=(n_bc, domain.d)).astype(np.float32)
        x_perp = g - (np.sum(g, axis=1, keepdims=True) * inv_sqd) * inv_sqd
        x_bc = xi_bc[:, 3:4] * torch.from_numpy(signs).to(device) * inv_sqd + torch.from_numpy(x_perp).to(device)
    t_bc = torch.from_numpy(rng.uniform(t_min, domain.t_max, size=(n_bc, 1)).astype(np.float32)).to(device)
    return v_var, (xi_bc_u, bc_idx, xi_bc, x_bc, t_bc)


def _sample_indexed_pde_and_ic(bench: str, batch_params: int, pts_per_param: int, n_ic: int, domain: Any, rng: np.random.Generator, device: torch.device):
    if bench == "b1":
        from src.physics import exact_ig_ic_1d_torch
        from src.sampling import sample_uniform_stratified_indexed

        xi, x, t, xi_ic, x_ic, xi_u, pde_idx, ic_idx = sample_uniform_stratified_indexed(
            batch_params, pts_per_param, domain, rng, device, n_ic=n_ic
        )
        with torch.no_grad():
            pf_ic, _ = exact_ig_ic_1d_torch(x_ic, domain.t_min, xi_ic)
        return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_u, ic_idx
    if bench == "b2":
        from src.sampling_2d import build_ic_pool_2d, sample_ic_batch_from_pool_2d, sample_uniform_disk_stratified_indexed

        xi, x, t, xi_u, pde_idx = sample_uniform_disk_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
        pool = build_ic_pool_2d(domain, rng, device, n_pool_params=48, pts_per_param=16)
        xi_ic, x_ic, pf_ic, _, xi_ic_u, ic_idx = sample_ic_batch_from_pool_2d(pool, n_ic, rng, device)
        return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx
    if bench == "b3":
        from src.sampling_rul_2d import build_ic_pool_rul_2d, sample_ic_batch_from_pool_rul_2d, sample_uniform_rul_stratified_indexed

        xi, x, t, xi_u, pde_idx = sample_uniform_rul_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
        pool = build_ic_pool_rul_2d(domain, rng, device, n_pool_params=48, pts_per_param=16)
        xi_ic, x_ic, pf_ic, _, xi_ic_u, ic_idx = sample_ic_batch_from_pool_rul_2d(pool, n_ic, rng, device)
        return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx
    from src.sampling_nd import build_ic_pool_nd, sample_ic_batch_from_pool_nd, sample_uniform_nd_stratified_indexed

    xi, x, t, xi_u, pde_idx = sample_uniform_nd_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
    pool = build_ic_pool_nd(domain, rng, device, n_pool_params=48, pts_per_param=16)
    xi_ic, x_ic, pf_ic, _, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(pool, n_ic, rng, device)
    return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx


def _persistent_ic_pool(bench: str, domain: Any, rng: np.random.Generator, device: torch.device):
    if bench == "b1":
        return None
    if bench == "b2":
        from src.sampling_2d import build_ic_pool_2d

        return build_ic_pool_2d(domain, rng, device, n_pool_params=96, pts_per_param=24)
    if bench == "b3":
        from src.sampling_rul_2d import build_ic_pool_rul_2d

        return build_ic_pool_rul_2d(domain, rng, device, n_pool_params=96, pts_per_param=24)
    from src.sampling_nd import build_ic_pool_nd

    return build_ic_pool_nd(domain, rng, device, n_pool_params=96, pts_per_param=24)


def _draw_uniform_and_ic(bench: str, batch_params: int, pts_per_param: int, n_ic: int, ic_pool: Any, domain: Any, rng: np.random.Generator, device: torch.device):
    if bench == "b1":
        from src.physics import exact_ig_ic_1d_torch
        from src.sampling import sample_uniform_stratified_indexed

        xi, x, t, xi_ic, x_ic, xi_u, pde_idx, ic_idx = sample_uniform_stratified_indexed(
            batch_params, pts_per_param, domain, rng, device, n_ic=n_ic
        )
        with torch.no_grad():
            pf_ic, _ = exact_ig_ic_1d_torch(x_ic, domain.t_min, xi_ic)
        return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_u, ic_idx
    if bench == "b2":
        from src.sampling_2d import sample_ic_batch_from_pool_2d, sample_uniform_disk_stratified_indexed

        xi, x, t, xi_u, pde_idx = sample_uniform_disk_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
        xi_ic, x_ic, pf_ic, _, xi_ic_u, ic_idx = sample_ic_batch_from_pool_2d(ic_pool, n_ic, rng, device)
        return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx
    if bench == "b3":
        from src.sampling_rul_2d import sample_ic_batch_from_pool_rul_2d, sample_uniform_rul_stratified_indexed

        xi, x, t, xi_u, pde_idx = sample_uniform_rul_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
        xi_ic, x_ic, pf_ic, _, xi_ic_u, ic_idx = sample_ic_batch_from_pool_rul_2d(ic_pool, n_ic, rng, device)
        return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx
    from src.sampling_nd import sample_ic_batch_from_pool_nd, sample_uniform_nd_stratified_indexed

    xi, x, t, xi_u, pde_idx = sample_uniform_nd_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
    xi_ic, x_ic, pf_ic, _, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)
    return xi, x, t, xi_ic, x_ic, pf_ic, xi_u, pde_idx, xi_ic_u, ic_idx


def _draw_uniform_and_ic_v(bench: str, batch_params: int, pts_per_param: int, n_ic: int, ic_pool: Any, domain: Any, rng: np.random.Generator, device: torch.device):
    """Draw uniform PDE + IC batches, also returning unclipped analytical log-space V_IC."""
    if bench == "b1":
        from src.physics import exact_ig_ic_1d_torch
        from src.sampling import sample_uniform_stratified_indexed

        xi, x, t, xi_ic, x_ic, xi_u, pde_idx, ic_idx = sample_uniform_stratified_indexed(
            batch_params, pts_per_param, domain, rng, device, n_ic=n_ic
        )
        with torch.no_grad():
            pf_ic, v_ic = exact_ig_ic_1d_torch(x_ic, domain.t_min, xi_ic)
        return xi, x, t, xi_ic, x_ic, pf_ic, v_ic, xi_u, pde_idx, xi_u, ic_idx
    if bench == "b2":
        from src.sampling_2d import sample_ic_batch_from_pool_2d, sample_uniform_disk_stratified_indexed

        xi, x, t, xi_u, pde_idx = sample_uniform_disk_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
        xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_2d(ic_pool, n_ic, rng, device)
        return xi, x, t, xi_ic, x_ic, pf_ic, v_ic, xi_u, pde_idx, xi_ic_u, ic_idx
    if bench == "b3":
        from src.sampling_rul_2d import sample_ic_batch_from_pool_rul_2d, sample_uniform_rul_stratified_indexed

        xi, x, t, xi_u, pde_idx = sample_uniform_rul_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
        xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_rul_2d(ic_pool, n_ic, rng, device)
        return xi, x, t, xi_ic, x_ic, pf_ic, v_ic, xi_u, pde_idx, xi_ic_u, ic_idx
    from src.sampling_nd import sample_ic_batch_from_pool_nd, sample_uniform_nd_stratified_indexed

    xi, x, t, xi_u, pde_idx = sample_uniform_nd_stratified_indexed(batch_params, pts_per_param, domain, rng, device)
    xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)
    return xi, x, t, xi_ic, x_ic, pf_ic, v_ic, xi_u, pde_idx, xi_ic_u, ic_idx


def train_rba_modmlp_bke(
    bench: str,
    domain: Any,
    epochs: int,
    colloc_pts: int,
    batch_params: int,
    lr: float,
    seed: int,
    device: torch.device,
    hidden_dims: list[int] | None = None,
) -> tuple[RBAModMLP_BKE, dict[str, Any]]:
    """Train GatedModMLP Linear-BKE DeepONet with Residual-Based Attention (Anagnostopoulos et al., 2024)."""
    rng = np.random.default_rng(seed)
    model = RBAModMLP_BKE(bench, domain, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)

    # Persistent RBA pool (8192 stratified collocation points) with multiplicative weights lambda_i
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
        xi_b = rba_xi_pool[pidx]
        xb = rba_x[sel]
        tb = rba_t[sel]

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
            from src.sampling_nd import sample_boundary_points_nd

            xi_bc, x_bc, t_bc = sample_boundary_points_nd(n_ic, domain, rng, device)
            loss_bc = torch.mean((model(xi_bc, x_bc, t_bc) - 1.0) ** 2)

        loss = loss_pde + 15.0 * loss_ic + 10.0 * loss_bc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep == 1 or ep % 500 == 0 or ep == epochs:
            history.append({"epoch": ep, "loss_total": float(loss.detach()), "elapsed_s": time.perf_counter() - t0})
    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "history": history}


def train_loghjb_donis(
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
    """Train Soft-BC + Varadhan-IC Cole-Hopf HJB DeepONet with DONIS (IJCAI 2025) residual IS."""
    rng = np.random.default_rng(seed)
    model = LogHJB_DONIS(bench, domain, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    total_ep = warmup_epochs + phase2_epochs
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=5e-5)

    pts_per = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    ic_pool = _persistent_ic_pool(bench, domain, rng, device)
    donis_buf: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for ep in range(1, total_ep + 1):
        if ep > 1 and (ep - 1) % 250 == 0 and bench != "b1":
            ic_pool = _persistent_ic_pool(bench, domain, rng, device)

        if ep > warmup_epochs and (ep == warmup_epochs + 1 or (ep - warmup_epochs - 1) % resample_interval == 0):
            # DONIS HJB-residual dual importance resampling (uniform candidate pool weighted by |R_HJB|)
            c_xi, c_x, c_t, _, _, _, c_xi_u, c_pidx, _, _ = _draw_uniform_and_ic(
                bench, 64, 48, n_ic, ic_pool, domain, rng, device
            )
            model.eval()
            with torch.no_grad():
                b_c = model._encode(c_xi_u)[c_pidx]
                r_c, _, _ = model.hjb_residual_jet(b_c, c_xi, c_x, c_t, n_probes=4)
                res_np = np.nan_to_num(torch.abs(r_c).squeeze(-1).cpu().numpy().astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
                probs = 0.8 * (res_np / np.sum(res_np + 1e-12)) + 0.2 / len(res_np)
                probs /= np.sum(probs)
                idx_t = torch.from_numpy(rng.choice(len(res_np), size=len(res_np) // 2, replace=True, p=probs)).to(device)
                donis_buf = (c_xi_u, c_pidx[idx_t], c_x[idx_t], c_t[idx_t])
            model.train()

        if ep <= warmup_epochs or donis_buf is None:
            xi, x, t, xi_ic, x_ic, _, xi_u, pde_idx, xi_ic_u, ic_idx = _draw_uniform_and_ic(
                bench, batch_params, pts_per, n_ic, ic_pool, domain, rng, device
            )
        else:
            buf_xi, buf_pidx, buf_x, buf_t = donis_buf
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


class Amortized_VarGradSOC_ND(nn.Module):
    """Parametric amortized Stochastic Optimal Control (VarGrad) DeepONet operator for B4."""

    def __init__(
        self,
        domain: CoupledChainDomain = CoupledChainDomain(),
        hidden_dims: list[int] | None = None,
        latent_dim_r: int = 64,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.domain = domain
        self.latent_dim_r = latent_dim_r
        h_dims = hidden_dims or [96, 96, 96]
        self.branch, self.trunk = build_branch_and_trunk(
            4, domain.d + 7, h_dims, h_dims, latent_dim_r, activation, use_gated_mlp=True
        )
        self.register_buffer("sigma_mat", build_sigma_nd_torch(domain.d, rho_corr=domain.rho_corr))

    def _encode_branch(self, xi: torch.Tensor) -> torch.Tensor:
        return self.branch(normalize_params_nd(xi))

    def forward_with_branch(self, b_out: torch.Tensor, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, psi, _, _, _, _, z, _ = _slab_features_nd(xi, x, t, self.domain)
        bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
        h = self.trunk(z, c_u=c_u, c_v=c_v)
        return psi * F.softplus(torch.sum(bv * h, dim=-1, keepdim=True) + bias)

    def forward(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_branch(self._encode_branch(xi), xi, x, t)

    def predict_pf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        eps = torch.clamp(xi[:, 2:3], min=1e-4)
        return torch.exp(-self.forward(xi, x, t) / eps)

    def predict_fpft_pdf(self, xi: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b_out = self._encode_branch(xi)
            _, _, psi, _, _, _, _, z, zt = _slab_features_nd(xi, x, t, self.domain)
            bv, bias, c_u, c_v = unpack_branch_output(b_out, self.latent_dim_r, True, self.trunk)
            h, ht = _trunk_t_jet(self.trunk, z, zt, c_u=c_u, c_v=c_v)
            g = torch.sum(bv * h, -1, True) + bias
            v_hat = psi * F.softplus(g)
            vt = psi * torch.sigmoid(g) * torch.sum(bv * ht, -1, True)
            eps = torch.clamp(xi[:, 2:3], min=1e-4)
            return torch.clamp(-torch.exp(-v_hat / eps) * vt / eps, min=0.0)


def train_amortized_vargrad_soc_nd(
    domain: CoupledChainDomain,
    n_iters: int = 240,
    batch_params: int = 8,
    paths_per_param: int = 16,
    n_steps: int = 40,
    lr: float = 1.5e-3,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    hidden_dims: list[int] | None = None,
) -> tuple[Amortized_VarGradSOC_ND, dict[str, Any]]:
    """Train parametric VarGrad-SOC DeepONet via exact Nüsken-Richter (2021) detached-path VarGrad."""
    rng = np.random.default_rng(seed)
    model = Amortized_VarGradSOC_ND(domain, hidden_dims=hidden_dims or [96, 96, 96]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=5e-5)
    sigma = model.sigma_mat.to(device=device, dtype=torch.float32)

    dt = domain.t_max / float(n_steps)
    sqrt_dt = math.sqrt(dt)
    inv_sqd = 1.0 / math.sqrt(domain.d)
    b_total = batch_params * paths_per_param
    p_idx = torch.arange(batch_params, device=device).repeat_interleave(paths_per_param)

    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, float]] = []
    for it in range(1, n_iters + 1):
        xi_np = sample_parameters_nd(batch_params, domain, rng)
        xi_u = torch.from_numpy(xi_np).to(device)
        xi_b = xi_u[p_idx]
        eps_u = torch.clamp(xi_u[:, 2:3], min=1e-4)
        eps = xi_b[:, 2:3]
        sq_eps = torch.sqrt(eps)
        sq_eps_dt = torch.sqrt(eps * dt)
        inv_sq_eps = 1.0 / torch.clamp(sq_eps, min=1e-2)
        b_eff = xi_b[:, 3] - 0.5826 * torch.sqrt(eps[:, 0] * dt)

        # Shared initial state x0 WITHIN every (x0, xi) group so VarGrad variance vanishes at u = u*.
        x0_group_np = np.zeros((batch_params, domain.d), dtype=np.float32)
        half_g = batch_params // 2
        if batch_params > half_g:
            x0_group_np[half_g:] = rng.normal(0.0, 0.22, size=(batch_params - half_g, domain.d)).astype(np.float32)
        x0_group = torch.from_numpy(x0_group_np).to(device)
        x = x0_group[p_idx].clone()
        active = torch.ones((b_total,), dtype=torch.bool, device=device)
        max_abs = torch.zeros((b_total,), dtype=torch.float32, device=device)
        log_rn = torch.zeros((b_total,), dtype=torch.float32, device=device)
        log_rn_hist = torch.zeros((n_steps, b_total), dtype=torch.float32, device=device)
        x_hist = torch.zeros((n_steps, b_total, domain.d), dtype=torch.float32, device=device)
        act_hist = torch.zeros((n_steps, b_total), dtype=torch.bool, device=device)
        eta_all = torch.from_numpy(rng.standard_normal((n_steps, b_total, domain.d)).astype(np.float32)).to(device)

        opt.zero_grad(set_to_none=True)
        b_u = model._encode_branch(xi_u)
        b_branch = b_u[p_idx]
        for k in range(n_steps):
            if not torch.any(active):
                break
            x_hist[k] = x.detach()
            act_hist[k] = active
            t_rem = torch.full((b_total, 1), max(domain.t_min, domain.t_max - k * dt), dtype=torch.float32, device=device)
            x_req = x.detach().requires_grad_(True)
            v = model.forward_with_branch(b_branch, xi_b, x_req, t_rem)
            gv = torch.autograd.grad(v.sum(), x_req, create_graph=True)[0]
            u = torch.clamp(-inv_sq_eps * torch.matmul(gv, sigma), -10.0, 10.0)
            v_det = u.detach()
            act_f = active.float()
            eta_k = eta_all[k]
            # Exact Nüsken-Richter (2021) detached-path log-RN functional (stoch_int stays differentiable)
            step_drift_rn = (torch.sum(u * v_det, dim=-1) - 0.5 * torch.sum(u * u, dim=-1)) * dt
            step_stoch_rn = torch.sum(u * eta_k, dim=-1) * sqrt_dt
            log_rn = log_rn + (step_drift_rn + step_stoch_rn) * act_f
            log_rn_hist[k] = log_rn.detach()

            with torch.no_grad():
                f_d = drift_nd_torch(x, xi_b, domain=domain)
                x_next = (
                    x
                    + (f_d + sq_eps * torch.matmul(v_det, sigma.t())) * dt
                    + sq_eps_dt * torch.matmul(eta_k, sigma.t())
                )
                x = torch.where(active[:, None], x_next, x)
                abs_s = torch.abs(torch.sum(x, dim=-1) * inv_sqd)
                max_abs = torch.maximum(max_abs, torch.where(active, abs_s, max_abs))
                active = active & (abs_s < b_eff)

        hit = max_abs >= b_eff
        deficit = F.relu(b_eff - max_abs).detach()
        psi_term = (25.0 / torch.clamp(eps[:, 0], min=1e-3)) * (deficit * deficit)
        y_vg = log_rn + psi_term
        vg_g = y_vg.view(batch_params, paths_per_param)
        vargrad_loss = torch.mean(torch.var(vg_g, dim=1, unbiased=False))

        # Unbiased importance-sampled free-energy calibration for Mode A potential V(x0, T) and mid-horizons.
        log_rn_g = log_rn.detach().view(batch_params, paths_per_param)
        hit_g = hit.view(batch_params, paths_per_param)
        has_hit = torch.any(hit_g, dim=1)
        loss_cal = torch.zeros((), dtype=torch.float32, device=device)
        if torch.any(has_hit):
            masked_neg_lrn = torch.where(
                hit_g[has_hit],
                -log_rn_g[has_hit],
                torch.full_like(log_rn_g[has_hit], -1e9),
            )
            log_pf_est = torch.logsumexp(masked_neg_lrn, dim=1, keepdim=True) - math.log(float(paths_per_param))
            v_cal = -eps_u[has_hit] * log_pf_est
            t_max_u = torch.full((int(has_hit.sum().item()), 1), float(domain.t_max), dtype=torch.float32, device=device)
            v0_pred = model.forward_with_branch(b_u[has_hit], xi_u[has_hit], x0_group[has_hit], t_max_u)
            loss_cal = F.smooth_l1_loss(v0_pred / eps_u[has_hit], v_cal.detach() / eps_u[has_hit])

            k_mid = int(rng.integers(max(1, n_steps // 4), max(2, (3 * n_steps) // 4)))
            valid_mid = hit & act_hist[k_mid]
            if torch.any(valid_mid):
                rem_lrn = log_rn[valid_mid].detach() - log_rn_hist[k_mid - 1, valid_mid]
                t_mid_val = max(domain.t_min, domain.t_max - k_mid * dt)
                t_mid = torch.full((int(valid_mid.sum().item()), 1), float(t_mid_val), dtype=torch.float32, device=device)
                vm_pred = model.forward_with_branch(
                    b_branch[valid_mid], xi_b[valid_mid], x_hist[k_mid, valid_mid], t_mid
                )
                vm_tgt = torch.clamp(eps[valid_mid, 0] * rem_lrn, min=0.0).unsqueeze(-1)
                loss_cal = loss_cal + 0.25 * F.smooth_l1_loss(vm_pred / eps[valid_mid], vm_tgt / eps[valid_mid])

        loss = vargrad_loss + 1.0 * loss_cal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if it == 1 or it % max(1, n_iters // 6) == 0 or it == n_iters:
            history.append(
                {
                    "epoch": it,
                    "loss_total": float(loss.detach()),
                    "vargrad": float(vargrad_loss.detach()),
                    "loss_cal": float(loss_cal.detach()),
                    "hit_rate": float(hit.float().mean().item()),
                    "elapsed_s": time.perf_counter() - t0,
                }
            )
    model.eval()
    return model, {
        "train_time_s": time.perf_counter() - t0,
        "n_iters": int(n_iters),
        "batch_params": int(batch_params),
        "paths_per_param": int(paths_per_param),
        "n_steps": int(n_steps),
        "history": history,
    }
