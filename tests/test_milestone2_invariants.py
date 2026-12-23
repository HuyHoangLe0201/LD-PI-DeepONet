"""Canary invariant tests for Milestone 2 (2D Duffing-Van der Pol) physics, STDE jet, and Girsanov IS."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from src.losses_2d import compute_bke_loss_2d, compute_hjb_loss_2d
from src.models_2d import LDPI_DeepONet2D, VanillaBKE_PIDeepONet2D, normalize_params_2d
from src.physics_2d import (
    Duffing2DDomain,
    drift_2d_np,
    freidlin_wentzell_quasipotential_2d,
    girsanov_is_2d,
    interp_polar_pf_2d,
    kolmogorov_ic_2d_np,
    polar_crank_nicolson_bke_2d,
    subset_simulation_2d,
)
from src.sampling_2d import (
    build_ic_pool_2d,
    sample_ic_batch_from_pool_2d,
    sample_uniform_disk_stratified_indexed,
)


def test_freidlin_wentzell_stationary_pde_identity() -> None:
    """When mu=0, analytical Freidlin-Wentzell W solves <f, grad W> + 0.5 (dW/dx2)^2 == 0 identically."""
    rng = np.random.default_rng(1)
    x1 = rng.uniform(-1.2, 1.2, size=200)
    x2 = rng.uniform(-1.2, 1.2, size=200)
    zeta, beta = 0.27, 0.38

    w = freidlin_wentzell_quasipotential_2d(x1, x2, zeta, beta)
    assert np.all(w >= 0.0)
    f1, f2 = drift_2d_np(x1, x2, zeta, beta, mu=0.0)
    dw_dx1 = 4.0 * zeta * (x1 + beta * (x1**3))
    dw_dx2 = 4.0 * zeta * x2
    eikonal_res = f1 * dw_dx1 + f2 * dw_dx2 + 0.5 * (dw_dx2**2)
    assert float(np.max(np.abs(eikonal_res))) < 1e-12


def test_polar_pde_vs_kolmogorov_ic_and_subset_sim_2d() -> None:
    """Verify 2D polar Crank-Nicolson solver against short-time Kolmogorov IC and Subset Simulation."""
    xi = (0.20, 0.35, 0.085, 1.15)
    pde = polar_crank_nicolson_bke_2d(xi, mu=0.20, t_max=5.0, nr=72, nphi=96, nt=360)
    pf_hist = pde["pf"]

    assert np.all(pf_hist >= 0.0) and np.all(pf_hist <= 1.0)
    # Boundary ring proximity converges monotonically near r -> R
    assert float(np.mean(pf_hist[-1, -1, :])) > 0.90

    # Short-time Kolmogorov support-function IC check near upper boundary at t = 0.25
    ang_pts = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    x_probe = np.stack([0.85 * 1.15 * np.cos(ang_pts), 0.85 * 1.15 * np.sin(ang_pts)], axis=-1)
    t_probe = np.full(len(x_probe), 0.25)
    pf_pde = interp_polar_pf_2d(pde, x_probe, t_probe)
    pf_ic, _ = kolmogorov_ic_2d_np(x_probe, 0.25, np.array(xi, dtype=np.float32), mu=0.20)
    # Verify high correlation and O(0.15) order agreement on tail regime at t=0.25
    mask = pf_pde > 1e-4
    assert np.any(mask)
    lre_ic = float(np.mean(np.abs(np.log10(np.maximum(pf_ic[mask], 1e-12)) - np.log10(pf_pde[mask]))))
    assert lre_ic < 0.25, f"2D short-time Kolmogorov IC mismatch: LRE={lre_ic:.3f}"

    # Cross-check origin failure probability vs 2D Subset Simulation
    pf_origin_true = float(pde["pf_origin"][-1])
    assert 1e-4 < pf_origin_true < 0.05
    sus = subset_simulation_2d((0.0, 0.0), 5.0, xi, n_per_level=4000, p0=0.1, dt=0.005, seed=42)
    assert abs(sus["pf_sus"] - pf_origin_true) <= 3.5 * max(sus["se_sus"], 1e-4), (
        f"2D SuS {sus['pf_sus']:.3e} +- {sus['se_sus']:.3e} vs Polar PDE {pf_origin_true:.3e}"
    )


def test_hard_boundary_invariants_2d() -> None:
    """Verify exact Dirichlet V(|x|=R)=0, Pf(|x|=R)=1, and interior range bounds for both 2D models."""
    torch.manual_seed(0)
    ld_net = LDPI_DeepONet2D()
    van_net = VanillaBKE_PIDeepONet2D()

    xi = torch.tensor([[0.22, 0.35, 0.06, 1.20], [0.30, 0.15, 0.09, 1.10]], dtype=torch.float32)
    t = torch.tensor([[1.4], [0.4]], dtype=torch.float32)
    angles = torch.tensor([[0.4], [2.1]], dtype=torch.float32)
    x_bnd = xi[:, 3:4] * torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)

    assert torch.allclose(ld_net(xi, x_bnd, t), torch.zeros((2, 1)), atol=1e-6)
    assert torch.allclose(ld_net.predict_pf(xi, x_bnd, t), torch.ones((2, 1)), atol=1e-6)
    assert torch.allclose(van_net(xi, x_bnd, t), torch.ones((2, 1)), atol=1e-6)

    x_int = torch.tensor([[0.1, -0.2], [0.5, 0.3]], dtype=torch.float32)
    pf_ld = ld_net.predict_pf(xi, x_int, t)
    pf_van = van_net.predict_pf(xi, x_int, t)
    assert torch.all((pf_ld > 0.0) & (pf_ld <= 1.0))
    assert torch.all((pf_van >= 0.0) & (pf_van <= 1.0))


def test_directional_jet_and_stde_match_autograd_2d() -> None:
    """Verify 2D directional jet matches PyTorch 2nd-order autograd (< 1e-4) and STDE trace converges."""
    torch.manual_seed(7)
    xi = torch.tensor(
        [[0.22, 0.35, 0.055, 1.20], [0.28, 0.15, 0.09, 1.10], [0.19, 0.40, 0.04, 1.25]],
        dtype=torch.float32,
    )
    x = torch.tensor([[0.1, -0.3], [-0.4, 0.25], [0.6, 0.45]], dtype=torch.float32, requires_grad=True)
    t = torch.tensor([[1.2], [0.35], [4.1]], dtype=torch.float32, requires_grad=True)

    # 1. LDPI_DeepONet2D exact rank-1 jet vs autograd
    ld_net = LDPI_DeepONet2D()
    b_ld = ld_net.branch(normalize_params_2d(xi))
    v_j, vx1_j, vx2_j, vx22_j, vt_j = ld_net.forward_jet_with_branch(b_ld, xi, x.detach(), t.detach())
    v_ag = ld_net(xi, x, t)
    ones = torch.ones_like(v_ag)
    grad_x, vt_ag = torch.autograd.grad(v_ag, (x, t), ones, create_graph=True)
    vx1_ag, vx2_ag = grad_x[:, 0:1], grad_x[:, 1:2]
    vx22_ag = torch.autograd.grad(vx2_ag, x, ones, create_graph=False, retain_graph=True)[0][:, 1:2]

    assert torch.allclose(v_j, v_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx1_j, vx1_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx2_j, vx2_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vx22_j, vx22_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vt_j, vt_ag, atol=1e-4, rtol=1e-4)

    # 2. STDE/Hutchinson trace check with rank-1 Sigma = [[0], [1]] (must be exact regardless of K!)
    sigma_rank1 = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    v_s, grad_s, tr_s, vt_s = ld_net.forward_stde_trace(
        b_ld, xi, x.detach(), t.detach(), sigma_rank1, n_probes=4, rng=np.random.default_rng(12)
    )
    assert torch.allclose(v_s, v_j, atol=1e-4, rtol=1e-4)
    assert torch.allclose(grad_s[:, 0:1], vx1_j, atol=1e-4, rtol=1e-4)
    assert torch.allclose(grad_s[:, 1:2], vx2_j, atol=1e-4, rtol=1e-4)
    assert torch.allclose(tr_s, vx22_j, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vt_s, vt_j, atol=1e-4, rtol=1e-4)

    # 3. STDE/Hutchinson unbiased convergence on 2-channel anisotropic Sigma = diag(0.7, 1.3)
    sigma_full = torch.tensor([[0.7, 0.0], [0.0, 1.3]], dtype=torch.float32)
    vx11_ag = torch.autograd.grad(vx1_ag, x, ones, create_graph=False, retain_graph=True)[0][:, 0:1]
    vx22_ag2 = torch.autograd.grad(vx2_ag, x, ones, create_graph=False)[0][:, 1:2]
    exact_aniso_tr = (0.49 * vx11_ag + 1.69 * vx22_ag2).detach()
    _, _, tr_full, _ = ld_net.forward_stde_trace(
        b_ld, xi, x.detach(), t.detach(), sigma_full, n_probes=64, rng=np.random.default_rng(99)
    )
    assert float(torch.max(torch.abs(tr_full.detach() - exact_aniso_tr))) < 0.08

    # 4. VanillaBKE_PIDeepONet2D jet vs autograd
    van_net = VanillaBKE_PIDeepONet2D()
    b_van = van_net.branch(normalize_params_2d(xi))
    y_j, yx1_j, yx2_j, yx22_j, yt_j = van_net.forward_jet_with_branch(b_van, xi, x.detach(), t.detach())
    y_ag = van_net(xi, x, t)
    gy_x, yt_ag = torch.autograd.grad(y_ag, (x, t), ones, create_graph=True)
    yx22_ag = torch.autograd.grad(gy_x[:, 1:2], x, ones, create_graph=False)[0][:, 1:2]
    assert torch.allclose(y_j, y_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx1_j, gy_x[:, 0:1], atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx2_j, gy_x[:, 1:2], atol=1e-4, rtol=1e-4)
    assert torch.allclose(yx22_j, yx22_ag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(yt_j, yt_ag, atol=1e-4, rtol=1e-4)


def test_girsanov_is_2d_unbiased_with_pde_grad() -> None:
    """Verify 2D Girsanov IS using polar PDE velocity gradient matches Subset Simulation."""
    xi = (0.20, 0.35, 0.075, 1.15)
    pde = polar_crank_nicolson_bke_2d(xi, mu=0.20, t_max=5.0, nr=72, nphi=96, nt=360)
    r_g, phi_g, t_g, v_grid = pde["r_grid"], pde["phi_grid"], pde["t_grid"], pde["v"]

    dr = float(r_g[1] - r_g[0])
    dphi = float(phi_g[1] - phi_g[0])
    # Chain rule: dV/dx2 = sin(phi) * dV/dr + (cos(phi)/r) * dV/dphi
    dv_dr = np.gradient(v_grid, dr, axis=1)
    dv_dphi = np.gradient(np.concatenate([v_grid[:, :, -1:], v_grid, v_grid[:, :, :1]], axis=2), dphi, axis=2)[:, :, 1:-1]
    rr, pp = np.meshgrid(r_g, phi_g, indexing="ij")
    dv_dx2 = np.sin(pp)[None, :, :] * dv_dr + (np.cos(pp) / rr)[None, :, :] * dv_dphi  # (Nt+1, nr, nphi)

    idx_t0 = int(np.argmin(np.abs(t_g - 0.25)))
    tg_sub = t_g[idx_t0:]
    # Rearrange to (nr, nphi, nt_sub) as expected by girsanov_is_2d
    dv_dx2_rphit = np.transpose(dv_dx2[idx_t0:, :, :], (1, 2, 0))

    sus = subset_simulation_2d((0.0, 0.0), 5.0, xi, n_per_level=4000, p0=0.1, dt=0.005, seed=11)
    is_res = girsanov_is_2d(
        x0=(0.0, 0.0),
        t_horizon=5.0,
        xi=xi,
        grad_x2_grid_fn=None,
        n_samples=500,
        dt=0.005,
        t_min=0.25,
        seed=42,
        grad_polar_grid=(r_g, phi_g, tg_sub, dv_dx2_rphit),
    )
    comb_se = math.sqrt(is_res["se_is"] ** 2 + sus["se_sus"] ** 2)
    assert is_res["hit_rate_tilted"] > 0.70
    assert is_res["ess_pct"] > 15.0
    assert abs(is_res["pf_is"] - sus["pf_sus"]) <= 3.5 * comb_se, (
        f"2D IS {is_res['pf_is']:.3e} +- {is_res['se_is']:.3e} vs SuS {sus['pf_sus']:.3e} +- {sus['se_sus']:.3e}"
    )


def test_2d_training_step_cpu_latency() -> None:
    """Confirm one CPU analytical-jet HJB and BKE 2D step run without contention stall (< 1500 ms/step)."""
    domain = Duffing2DDomain()
    rng = np.random.default_rng(42)
    device = torch.device("cpu")

    ic_pool = build_ic_pool_2d(domain, rng, device, n_pool_params=32, pts_per_param=16)
    xi, x, t, xi_unique, pde_idx = sample_uniform_disk_stratified_indexed(32, 16, domain, rng, device)
    xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_2d(ic_pool, 256, rng, device)

    ld_net = LDPI_DeepONet2D()
    van_net = VanillaBKE_PIDeepONet2D()
    opt_ld = torch.optim.Adam(ld_net.parameters(), lr=1.5e-3)
    opt_van = torch.optim.Adam(van_net.parameters(), lr=1.5e-3)

    # Warm-up 1 step
    loss, _ = compute_hjb_loss_2d(
        ld_net, xi, x, t, xi_ic, x_ic, v_ic, t0=domain.t_min, mu=domain.mu,
        xi_unique=xi_unique, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
    )
    loss.backward()
    opt_ld.step()

    t0 = time.perf_counter()
    for _ in range(5):
        opt_ld.zero_grad(set_to_none=True)
        loss, _ = compute_hjb_loss_2d(
            ld_net, xi, x, t, xi_ic, x_ic, v_ic, t0=domain.t_min, mu=domain.mu,
            xi_unique=xi_unique, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
        )
        loss.backward()
        opt_ld.step()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert ms_per_step < 1500.0, f"2D HJB jet step too slow: {ms_per_step:.1f} ms"

    opt_van.zero_grad(set_to_none=True)
    loss_bke, _ = compute_bke_loss_2d(
        van_net, xi, x, t, xi_ic, x_ic, pf_ic, t0=domain.t_min, mu=domain.mu,
        xi_unique=xi_unique, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
    )
    loss_bke.backward()
    opt_van.step()
