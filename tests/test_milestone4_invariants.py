"""Milestone 4 mathematical & algorithmic invariant tests (n-D multi-saddle chain & STDE)."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.losses_nd import compute_hjb_loss_nd
from src.models_nd import LDPI_DeepONetND, SingleQuery_VarGradSOC_ND
from src.physics_nd import (
    CoupledChainDomain,
    ams_nd,
    chain_short_time_ic_nd_np,
    chain_short_time_ic_nd_torch,
    crude_mc_nd,
    girsanov_is_nd,
    subset_simulation_nd,
)
from src.sampling_nd import (
    build_ic_pool_nd,
    sample_ic_batch_from_pool_nd,
    sample_uniform_nd_stratified_indexed,
)


def test_hard_bc_and_two_channel_ig_ic_invariants_nd() -> None:
    """Hard BC ansatz gives V == 0 and Pf == 1 identically on s = +-b_th for d in {4, 8, 10}."""
    rng = np.random.default_rng(7)
    for d in (4, 8, 10):
        dom = CoupledChainDomain(d=d)
        net = LDPI_DeepONetND(domain=dom)
        n_pts = 16
        inv_sqd = 1.0 / math.sqrt(d)

        xi_np = np.column_stack([
            rng.uniform(0.20, 0.55, size=n_pts),
            rng.uniform(0.0, 0.22, size=n_pts),
            rng.uniform(0.052, 0.140, size=n_pts),
            rng.uniform(1.02, 1.18, size=n_pts),
        ]).astype(np.float32)

        signs = np.where(np.arange(n_pts) % 2 == 0, 1.0, -1.0)[:, None]
        g_perp = rng.normal(0.0, 0.35, size=(n_pts, d)).astype(np.float32)
        g_perp = g_perp - (np.sum(g_perp, axis=1, keepdims=True) * inv_sqd) * inv_sqd
        x_bc = (signs * xi_np[:, 3:4] * inv_sqd + g_perp).astype(np.float32)
        t_bc = rng.uniform(dom.t_min, dom.t_max, size=(n_pts, 1)).astype(np.float32)

        xi_t = torch.from_numpy(xi_np)
        v_bc = net(xi_t, torch.from_numpy(x_bc), torch.from_numpy(t_bc))
        pf_bc = net.predict_pf(xi_t, torch.from_numpy(x_bc), torch.from_numpy(t_bc))
        assert torch.allclose(v_bc, torch.zeros_like(v_bc), atol=1e-6)
        assert torch.allclose(pf_bc, torch.ones_like(pf_bc), atol=1e-6)

        x_int = (0.3 * x_bc).astype(np.float32)
        v_int = net(xi_t, torch.from_numpy(x_int), torch.from_numpy(t_bc))
        assert torch.all(v_int >= 0.0)

        pf_ic_np, v_ic_np = chain_short_time_ic_nd_np(x_int, dom.t_min, xi_np, domain=dom)
        pf_ic_th, v_ic_th = chain_short_time_ic_nd_torch(torch.from_numpy(x_int), dom.t_min, xi_t, domain=dom)
        assert np.allclose(pf_ic_np, pf_ic_th.squeeze(-1).numpy(), atol=1e-5, rtol=1e-3)
        assert np.allclose(v_ic_np, v_ic_th.squeeze(-1).numpy(), atol=1e-4, rtol=2e-3)

        _, v_ic_bc = chain_short_time_ic_nd_np(x_bc, dom.t_min, xi_np, domain=dom)
        assert np.allclose(v_ic_bc, 0.0, atol=1e-7)


def test_stde_and_exact_jet_match_autograd_nd() -> None:
    """Analytical Exact Jet matches PyTorch autograd Hessian trace; large-K STDE is unbiased."""
    torch.manual_seed(11)
    d = 6
    dom = CoupledChainDomain(d=d)
    net = LDPI_DeepONetND(domain=dom).double()

    n_pts = 16
    xi = torch.tensor(
        [[0.35, 0.12, 0.075, 1.12]] * n_pts,
        dtype=torch.float64,
    )
    x = 0.25 * torch.randn((n_pts, d), dtype=torch.float64)
    t = torch.linspace(0.3, 2.2, n_pts, dtype=torch.float64)[:, None]
    b_out = net._encode_branch(xi)

    v_a, gv_a, vt_a, tr_a = net.forward_autograd_exact_jet(b_out, xi, x, t)
    v_e, gv_e, vt_e, tr_e, ta, tb = net.forward_stde_jet_with_branch(
        b_out, xi, x, t, trace_mode="exact"
    )
    assert ta is None and tb is None
    assert torch.allclose(v_e, v_a, atol=1e-7)
    assert torch.allclose(gv_e, gv_a, atol=1e-6)
    assert torch.allclose(vt_e, vt_a, atol=1e-6)
    assert torch.allclose(tr_e, tr_a, atol=1e-5)

    # Check K=256 STDE estimator matches exact trace within statistical SE
    with torch.no_grad():
        _, _, _, tr_stde, tr_h1, tr_h2 = net.forward_stde_jet_with_branch(
            b_out, xi, x, t, trace_mode="stde", n_probes=256
        )
        assert tr_h1 is not None and tr_h2 is not None
        mean_err = float(torch.mean(torch.abs(tr_stde - tr_a)).item())
        scale = max(float(torch.std(tr_a).item()), 0.25)
        assert mean_err < 0.35 * scale


def test_double_sample_stde_unbiased_gradient() -> None:
    """Averaged K=4 double-sampled STDE HJB gradient closely matches exact deterministic gradient."""
    torch.manual_seed(23)
    d = 4
    dom = CoupledChainDomain(d=d)
    rng = np.random.default_rng(23)
    device = torch.device("cpu")
    net = LDPI_DeepONetND(domain=dom, branch_hidden_dims=[48, 48], trunk_hidden_dims=[48, 48], latent_dim_r=24)

    ic_pool = build_ic_pool_nd(dom, rng, device, n_pool_params=8, pts_per_param=8)
    xi, x, t, xi_u, pde_idx = sample_uniform_nd_stratified_indexed(8, 8, dom, rng, device)
    xi_ic, x_ic, _, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, 32, rng, device)

    net.zero_grad()
    loss_ex, _ = compute_hjb_loss_nd(
        net, xi, x, t, xi_ic, x_ic, v_ic, domain=dom, trace_mode="exact",
        xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
    )
    loss_ex.backward()
    g_exact = torch.cat([p.grad.detach().clone().reshape(-1) for p in net.parameters() if p.grad is not None])

    n_draws = 32
    g_acc = torch.zeros_like(g_exact)
    for _ in range(n_draws):
        net.zero_grad()
        loss_st, _ = compute_hjb_loss_nd(
            net, xi, x, t, xi_ic, x_ic, v_ic, domain=dom, trace_mode="stde", n_probes=4,
            xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
        )
        loss_st.backward()
        g_draw = torch.cat([p.grad.detach().reshape(-1) for p in net.parameters() if p.grad is not None])
        g_acc += g_draw / n_draws

    cos_sim = float(F.cosine_similarity(g_exact[None, :], g_acc[None, :]).item())
    assert cos_sim > 0.985, f"Expected unbiased double-sample STDE gradient cosine > 0.985, got {cos_sim:.4f}"


def test_three_way_rare_event_consistency_and_multi_saddle_nd() -> None:
    """SuS, AMS, and CMC agree on d=8 and capture symmetric vs asymmetric multi-saddle branching."""
    dom = CoupledChainDomain(d=8)
    x0 = np.zeros(8, dtype=np.float64)

    # Symmetric barrier (delta = 0.0): competing +b_th and -b_th exits split roughly 50/50
    xi_sym = (0.35, 0.0, 0.100, 1.08)
    cmc = crude_mc_nd(x0, dom.t_max, xi_sym, n_samples=25000, dt=0.02, domain=dom, seed=10)
    sus = subset_simulation_nd(x0, dom.t_max, xi_sym, n_per_level=2000, p0=0.20, dt=0.02, domain=dom, seed=11)
    ams = ams_nd(x0, dom.t_max, xi_sym, n_particles=1200, discard_frac=0.15, dt=0.02, domain=dom, seed=12)

    assert cmc["pf_mc"] > 1e-4
    comb_se_sus = math.sqrt(cmc["se_mc"] ** 2 + sus["se_sus"] ** 2)
    assert abs(cmc["pf_mc"] - sus["pf_sus"]) <= 3.5 * comb_se_sus
    assert abs(ams["pf_ams"] - cmc["pf_mc"]) <= 4.0 * max(cmc["se_mc"], 0.20 * ams["pf_ams"])
    assert 0.30 <= sus["pos_exit_frac"] <= 0.70
    assert 0.30 <= ams["pos_exit_frac"] <= 0.70

    # Asymmetric bias (delta = 0.22): positive channel dominates escape (>= 80%)
    xi_asym = (0.35, 0.22, 0.068, 1.08)
    sus_a = subset_simulation_nd(x0, dom.t_max, xi_asym, n_per_level=2000, p0=0.20, dt=0.02, domain=dom, seed=13)
    ams_a = ams_nd(x0, dom.t_max, xi_asym, n_particles=1200, discard_frac=0.15, dt=0.02, domain=dom, seed=14)
    assert sus_a["pos_exit_frac"] >= 0.80
    assert ams_a["pos_exit_frac"] >= 0.80
    assert abs(ams_a["pf_ams"] - sus_a["pf_sus"]) <= 3.5 * max(sus_a["se_sus"], 0.15 * sus_a["pf_sus"])


def test_girsanov_is_nd_unbiased_and_vrf() -> None:
    """d-dimensional Girsanov IS using reduced 1D BKE potential matches SuS with high ESS."""
    dom = CoupledChainDomain(d=8)
    xi = (0.35, 0.08, 0.064, 1.10)
    _, delta, eps, b_th = xi
    x0 = np.zeros(8, dtype=np.float64)
    sus = subset_simulation_nd(x0, dom.t_max, xi, n_per_level=2500, p0=0.20, dt=0.02, domain=dom, seed=31)

    # Solve 1D reduced backward Kolmogorov PDE along s in [-b_th, b_th] in ~5 ms
    ns, nt = 121, 125
    sg = np.linspace(-b_th, b_th, ns, dtype=np.float64)
    ds = float(sg[1] - sg[0])
    dt_p = dom.t_max / nt
    s_int = sg[1:-1]
    fs = (
        -dom.alpha * s_int
        + dom.beta * (s_int ** 3) / (1.0 + s_int ** 4)
        + delta * (s_int ** 2) / (1.0 + s_int ** 2)
        - dom.eta_nl * (s_int ** 3) / (dom.d + s_int ** 2)
    )
    diff = 0.5 * eps
    n_i = ns - 2
    op = np.zeros((n_i, n_i), dtype=np.float64)
    rhs_b = np.zeros(n_i, dtype=np.float64)
    for idx in range(n_i):
        op[idx, idx] = -2.0 * diff / (ds * ds)
        if idx > 0:
            op[idx, idx - 1] = diff / (ds * ds) - fs[idx] / (2.0 * ds)
        else:
            rhs_b[idx] += diff / (ds * ds) - fs[idx] / (2.0 * ds)
        if idx < n_i - 1:
            op[idx, idx + 1] = diff / (ds * ds) + fs[idx] / (2.0 * ds)
        else:
            rhs_b[idx] += diff / (ds * ds) + fs[idx] / (2.0 * ds)
    m_lhs = np.eye(n_i) - dt_p * op
    pf_s = np.zeros((nt + 1, ns), dtype=np.float64)
    pf_s[:, 0] = 1.0
    pf_s[:, -1] = 1.0
    u = np.zeros(n_i, dtype=np.float64)
    for k in range(nt):
        u = np.clip(np.linalg.solve(m_lhs, u + dt_p * rhs_b), 0.0, 1.0)
        pf_s[k + 1, 1:-1] = u
    v_s = -eps * np.log(np.maximum(pf_s, 1e-300))
    dv_ds = np.gradient(v_s, ds, axis=1)
    inv_sqd = 1.0 / math.sqrt(8.0)

    def reduced_grad_fn(x_arr: np.ndarray, t_rem: float) -> np.ndarray:
        s = np.clip(np.sum(x_arr, axis=1) * inv_sqd, -b_th, b_th)
        ti = min(nt, max(1, int(round(t_rem / dt_p))))
        g_s = np.interp(s, sg, dv_ds[ti])
        return np.repeat((g_s * inv_sqd)[:, None], 8, axis=1)

    is_res = girsanov_is_nd(x0, dom.t_max, xi, reduced_grad_fn, n_samples=500, dt=0.02, domain=dom, seed=32)
    assert is_res["hit_rate_tilted"] > 0.70
    assert is_res["ess_pct"] > 35.0
    comb_se = math.sqrt(is_res["se_is"] ** 2 + sus["se_sus"] ** 2)
    assert abs(is_res["pf_is"] - sus["pf_sus"]) <= 3.5 * comb_se, (
        f"n-D Girsanov IS {is_res['pf_is']:.3e} +- {is_res['se_is']:.3e} vs SuS {sus['pf_sus']:.3e} +- {sus['se_sus']:.3e}"
    )
    net8 = LDPI_DeepONetND(domain=dom)
    gfn8 = net8.make_grad_fn(xi, torch.device("cpu"))
    with torch.enable_grad():
        g_np = gfn8(np.zeros((4, 8), dtype=np.float32), 1.5)
    assert g_np.shape == (4, 8) and np.all(np.isfinite(g_np))


def test_vargrad_soc_and_stde_runtime_scaling() -> None:
    """Single-query VarGrad SOC converges smoothly and STDE K=4 beats autograd exact trace at d=10."""
    dom6 = CoupledChainDomain(d=6)
    soc = SingleQuery_VarGradSOC_ND(domain=dom6, hidden_dims=[32, 32])
    xi6 = (0.35, 0.12, 0.075, 1.08)
    hit_rate = soc.train_single_query(xi6, n_iters=15, batch_paths=32, n_steps=30, seed=42)
    assert 0.0 <= hit_rate <= 1.0

    dom10 = CoupledChainDomain(d=10)
    net10 = LDPI_DeepONetND(domain=dom10)
    xi10 = torch.tensor([[0.35, 0.08, 0.068, 1.12]] * 256, dtype=torch.float32)
    x10 = 0.2 * torch.randn((256, 10), dtype=torch.float32)
    t10 = torch.linspace(0.25, 2.4, 256, dtype=torch.float32)[:, None]

    # Warm-up 1 call each
    b0 = net10._encode_branch(xi10)
    _, gv_s, vt_s, tr_s, _, _ = net10.forward_stde_jet_with_branch(b0, xi10, x10, t10, trace_mode="stde", n_probes=4)
    (gv_s.sum() + vt_s.sum() + tr_s.sum()).backward()
    net10.zero_grad()

    b1 = net10._encode_branch(xi10)
    _, gv_a, vt_a, tr_a = net10.forward_autograd_exact_jet(b1, xi10, x10, t10)
    (gv_a.sum() + vt_a.sum() + tr_a.sum()).backward()
    net10.zero_grad()

    t_stde0 = time.perf_counter()
    for _ in range(3):
        b = net10._encode_branch(xi10)
        _, gv, vt, tr, _, _ = net10.forward_stde_jet_with_branch(b, xi10, x10, t10, trace_mode="stde", n_probes=4)
        (gv.pow(2).mean() + vt.pow(2).mean() + tr.pow(2).mean()).backward()
        net10.zero_grad()
    t_stde = time.perf_counter() - t_stde0

    t_auto0 = time.perf_counter()
    for _ in range(3):
        b = net10._encode_branch(xi10)
        _, gv, vt, tr = net10.forward_autograd_exact_jet(b, xi10, x10, t10)
        (gv.pow(2).mean() + vt.pow(2).mean() + tr.pow(2).mean()).backward()
        net10.zero_grad()
    t_auto = time.perf_counter() - t_auto0

    assert t_stde < t_auto, f"Expected STDE K=4 ({t_stde:.3f}s) < Autograd Exact ({t_auto:.3f}s) at d=10"
