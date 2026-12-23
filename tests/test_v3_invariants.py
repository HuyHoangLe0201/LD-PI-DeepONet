"""Phase 1 unit invariants for LD-PI-DeepONet v3 Multi-Head LSE and d=20/50 STDE."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
import torch

from src.models import LDPI_DeepONet, normalize_params, v_bm_jet
from src.models_2d import LDPI_DeepONet2D, normalize_params_2d
from src.models_nd import LDPI_DeepONetND, normalize_params_nd
from src.models_rul_2d import LDPI_DeepONetRUL2D, normalize_params_rul_2d
from src.physics import drift_torch
from src.physics_2d import drift_2d_torch
from src.physics_nd import CoupledChainDomain, drift_nd_torch
from src.physics_rul_2d import RUL2DDomain, drift_rul_2d_torch


def test_v3_multihead_param_count_parity() -> None:
    """Verify M=4 LSE-GatedModMLP retains compact ~71k-75k parameter count on d <= 8."""
    for mod, hi in [
        (LDPI_DeepONet(branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4), 73000),
        (LDPI_DeepONet2D(branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4), 73000),
        (LDPI_DeepONetRUL2D(branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4), 73000),
        (LDPI_DeepONetND(CoupledChainDomain(d=8), branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4), 76000),
    ]:
        n_p = sum(p.numel() for p in mod.parameters())
        assert 70000 <= n_p <= hi, f"Unexpected parameter count {n_p}"


def test_v3_multihead_hard_boundary_exactness() -> None:
    """Verify exact V_hat == 0 on absorbing boundaries for n_heads=4 across B1-B4 (including d=20, 50)."""
    torch.manual_seed(0)
    # B1
    m1 = LDPI_DeepONet(branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4)
    xi1 = torch.tensor([[1.1, 0.02, 0.05, 0.0], [1.3, -0.03, 0.08, -0.05]], dtype=torch.float32)
    x1 = xi1[:, 3:4].clone()
    t1 = torch.tensor([[0.2], [2.5]], dtype=torch.float32)
    assert torch.max(torch.abs(m1(xi1, x1, t1))).item() < 1e-7

    # B2
    m2 = LDPI_DeepONet2D(branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4)
    xi2 = torch.tensor([[0.25, 0.2, 0.05, 1.15], [0.30, 0.35, 0.08, 1.25]], dtype=torch.float32)
    ang = torch.tensor([0.7, 2.3], dtype=torch.float32)
    x2 = xi2[:, 3:4] * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    assert torch.max(torch.abs(m2(xi2, x2, t1))).item() < 1e-6

    # B3
    m3 = LDPI_DeepONetRUL2D(branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4)
    xi3 = torch.tensor([[0.10, 1.5, 0.04, 1.15], [0.12, 1.3, 0.06, 1.22]], dtype=torch.float32)
    x3 = torch.cat([xi3[:, 3:4], torch.tensor([[0.3], [-0.4]], dtype=torch.float32)], dim=-1)
    assert torch.max(torch.abs(m3(xi3, x3, t1))).item() < 1e-7

    # B4 d in {4, 8, 20, 50}
    for d in (4, 8, 20, 50):
        dom = CoupledChainDomain(d=d)
        md = LDPI_DeepONetND(dom, branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4)
        xid = torch.tensor([[0.35, 0.05, 0.06, 1.12], [0.40, 0.18, 0.08, 1.15]], dtype=torch.float32)
        inv_sqd = 1.0 / math.sqrt(d)
        g = torch.randn(2, d) * 0.1
        xp = g - (g.sum(dim=-1, keepdim=True) * inv_sqd) * inv_sqd
        signs = torch.tensor([[1.0], [-1.0]], dtype=torch.float32)
        xd = signs * xid[:, 3:4] * inv_sqd + xp
        td = torch.tensor([[0.5], [1.8]], dtype=torch.float32)
        assert torch.max(torch.abs(md(xid, xd, td))).item() < 1e-6


def test_proposition1_boltzmann_superposition_exactness_b1_b2_b3() -> None:
    """Verify R_HJB[V_hat] == sum_m gamma_m R_HJB[V_m] in float64 against exact torch.autograd on B1, B2, B3."""
    torch.manual_seed(7)
    n = 6

    # --- B1 ---
    m1 = LDPI_DeepONet(branch_hidden_dims=[32, 32], trunk_hidden_dims=[32, 32], latent_dim_r=32, use_gated_mlp=True, n_heads=4).double()
    xi1 = torch.tensor([[1.1, 0.02, 0.06, -0.02]] * n, dtype=torch.float64)
    x1 = torch.linspace(-0.65, -0.25, n, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    t1 = torch.linspace(0.3, 3.0, n, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    b1 = m1.branch(normalize_params(xi1))
    v1_auto = m1.forward_with_branch(b1, xi1, x1, t1)
    vx1_a, vt1_a = torch.autograd.grad(v1_auto.sum(), (x1, t1), create_graph=True)
    vxx1_a = torch.autograd.grad(vx1_a.sum(), x1, create_graph=False)[0]
    f1_val = drift_torch(x1, xi1)
    r1_auto = -vt1_a + f1_val * vx1_a + 0.5 * xi1[:, 2:3] * vxx1_a - 0.5 * (vx1_a * vx1_a)

    v1_mh, vx1_mh, vt1_mh, gamma1, w1_m, wx1_m, wxx1_m, wt1_m, _ = m1.forward_multihead_w_jet_with_branch(b1, xi1, x1.detach(), t1.detach())
    v_bm1, vx_bm1, _, _ = v_bm_jet(x1.detach(), t1.detach(), xi1[:, 2:3], xi1[:, 3:4])
    # Notice B1 sheets can clamp at 0 only if negative; inside D they are positive here
    assert torch.all(v_bm1 + w1_m > 0.0)
    r1_sheets = -wt1_m + f1_val.detach() * wx1_m + vx_bm1 * (f1_val.detach() - wx1_m) + 0.5 * xi1[:, 2:3] * wxx1_m - 0.5 * (wx1_m * wx1_m)
    r1_sup = torch.sum(gamma1 * r1_sheets, dim=-1, keepdim=True)
    assert torch.max(torch.abs(v1_mh - v1_auto)).item() < 1e-11
    assert torch.max(torch.abs(vx1_mh - vx1_a)).item() < 1e-10
    assert torch.max(torch.abs(vt1_mh - vt1_a)).item() < 1e-10
    assert torch.max(torch.abs(r1_sup - r1_auto)).item() < 1e-9

    # --- B2 ---
    m2 = LDPI_DeepONet2D(branch_hidden_dims=[32, 32], trunk_hidden_dims=[32, 32], latent_dim_r=32, use_gated_mlp=True, n_heads=4).double()
    xi2 = torch.tensor([[0.25, 0.2, 0.06, 1.15]] * n, dtype=torch.float64)
    x2 = (0.5 * torch.randn(n, 2, dtype=torch.float64)).requires_grad_(True)
    t2 = torch.linspace(0.4, 3.2, n, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    b2 = m2.branch(normalize_params_2d(xi2))
    v2_auto = m2.forward_with_branch(b2, xi2, x2, t2)
    gx2_a, vt2_a = torch.autograd.grad(v2_auto.sum(), (x2, t2), create_graph=True)
    vx22_a = torch.autograd.grad(gx2_a[:, 1].sum(), x2, create_graph=False)[0][:, 1:2]
    f2_1, f2_2 = drift_2d_torch(x2, xi2, mu=0.20)
    r2_auto = -vt2_a + f2_1 * gx2_a[:, 0:1] + f2_2 * gx2_a[:, 1:2] + 0.5 * xi2[:, 2:3] * vx22_a - 0.5 * gx2_a[:, 1:2].pow(2)

    v2_mh, vx2_1_mh, vx2_2_mh, vt2_mh, g2, _, vx2_1m, vx2_2m, vx2_22m, vt2_m = m2.forward_multihead_jet_with_branch(
        b2, xi2, x2.detach(), t2.detach()
    )
    r2_sheets = -vt2_m + f2_1.detach() * vx2_1m + f2_2.detach() * vx2_2m + 0.5 * xi2[:, 2:3] * vx2_22m - 0.5 * (vx2_2m * vx2_2m)
    r2_sup = torch.sum(g2 * r2_sheets, dim=-1, keepdim=True)
    assert torch.max(torch.abs(v2_mh - v2_auto)).item() < 1e-11
    assert torch.max(torch.abs(vx2_1_mh - gx2_a[:, 0:1])).item() < 1e-10
    assert torch.max(torch.abs(vx2_2_mh - gx2_a[:, 1:2])).item() < 1e-10
    assert torch.max(torch.abs(vt2_mh - vt2_a)).item() < 1e-10
    assert torch.max(torch.abs(r2_sup - r2_auto)).item() < 1e-9

    # --- B3 ---
    dom3 = RUL2DDomain()
    m3 = LDPI_DeepONetRUL2D(branch_hidden_dims=[32, 32], trunk_hidden_dims=[32, 32], latent_dim_r=32, domain=dom3, use_gated_mlp=True, n_heads=4).double()
    xi3 = torch.tensor([[0.10, 1.5, 0.05, 1.18]] * n, dtype=torch.float64)
    x3 = torch.cat([torch.linspace(0.0, 0.8, n, dtype=torch.float64).unsqueeze(-1), torch.linspace(-0.5, 0.5, n, dtype=torch.float64).unsqueeze(-1)], dim=-1).requires_grad_(True)
    t3 = torch.linspace(0.4, 3.0, n, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    b3 = m3.branch(normalize_params_rul_2d(xi3))
    v3_auto = m3.forward_with_branch(b3, xi3, x3, t3)
    gx3_a, vt3_a = torch.autograd.grad(v3_auto.sum(), (x3, t3), create_graph=True)
    vx3_11_a = torch.autograd.grad(gx3_a[:, 0].sum(), x3, create_graph=True)[0][:, 0:1]
    vx3_22_a = torch.autograd.grad(gx3_a[:, 1].sum(), x3, create_graph=False)[0][:, 1:2]
    f3_1, f3_2 = drift_rul_2d_torch(x3, xi3, domain=dom3)
    s1_sq, s2_sq = dom3.sig1**2, dom3.sig2**2
    r3_auto = -vt3_a + f3_1 * gx3_a[:, 0:1] + f3_2 * gx3_a[:, 1:2] + 0.5 * xi3[:, 2:3] * (s1_sq * vx3_11_a + s2_sq * vx3_22_a) - 0.5 * (s1_sq * gx3_a[:, 0:1].pow(2) + s2_sq * gx3_a[:, 1:2].pow(2))

    v3_mh, vx3_1_mh, vx3_2_mh, vt3_mh, g3, _, vx3_1m, vx3_11m, vx3_2m, vx3_22m, vt3_m = m3.forward_multihead_jet_with_branch(
        b3, xi3, x3.detach(), t3.detach()
    )
    r3_sheets = -vt3_m + f3_1.detach() * vx3_1m + f3_2.detach() * vx3_2m + 0.5 * xi3[:, 2:3] * (s1_sq * vx3_11m + s2_sq * vx3_22m) - 0.5 * (s1_sq * vx3_1m.pow(2) + s2_sq * vx3_2m.pow(2))
    r3_sup = torch.sum(g3 * r3_sheets, dim=-1, keepdim=True)
    assert torch.max(torch.abs(v3_mh - v3_auto)).item() < 1e-11
    assert torch.max(torch.abs(r3_sup - r3_auto)).item() < 1e-9


@pytest.mark.parametrize("d", [4, 20, 50])
def test_proposition1_nd_exact_and_stde_unbiasedness(d: int) -> None:
    """Verify multi-head Proposition 1 identity against autograd & unbiased K=4 STDE on d=4, 20, 50."""
    torch.manual_seed(13 + d)
    dom = CoupledChainDomain(d=d)
    net = LDPI_DeepONetND(
        domain=dom,
        branch_hidden_dims=[32, 32],
        trunk_hidden_dims=[32, 32],
        latent_dim_r=32,
        use_gated_mlp=True,
        n_heads=4,
    ).double()
    n = 5
    xi = torch.tensor([[0.35, 0.12, 0.06, 1.12]] * n, dtype=torch.float64)
    x = (0.15 * torch.randn(n, d, dtype=torch.float64)).requires_grad_(True)
    t = torch.linspace(0.4, 2.2, n, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    b_out = net.branch(normalize_params_nd(xi))

    # Autograd ground-truth HJB residual on LSE potential V_hat
    v_auto, gv_auto, vt_auto, tr_auto = net.forward_autograd_exact_jet(b_out, xi, x, t)
    sig = net.sigma_mat.to(dtype=torch.float64)
    f_d = drift_nd_torch(x, xi, domain=dom)
    quad_auto = 0.5 * torch.sum(torch.matmul(gv_auto, sig).pow(2), dim=-1, keepdim=True)
    r_auto = -vt_auto + torch.sum(f_d * gv_auto, dim=-1, keepdim=True) + 0.5 * xi[:, 2:3] * tr_auto - quad_auto

    # Analytical multi-head exact jet + Proposition 1 superposition
    v_mh, gv_mh = net.grad_v_with_branch(b_out, xi, x.detach(), t.detach())
    v_mh2, vt_mh, gamma, _, gv_m, vt_m, tr_m, _, _ = net.forward_multihead_stde_jet_with_branch(
        b_out, xi, x.detach(), t.detach(), trace_mode="exact"
    )
    assert torch.max(torch.abs(v_mh - v_auto)).item() < 1e-11
    assert torch.max(torch.abs(v_mh2 - v_auto)).item() < 1e-11
    assert torch.max(torch.abs(gv_mh - gv_auto)).item() < 1e-10
    assert torch.max(torch.abs(vt_mh - vt_auto)).item() < 1e-10

    sig_gv_m = torch.matmul(gv_m, sig)
    quad_m = 0.5 * torch.sum(sig_gv_m * sig_gv_m, dim=-1)
    adv_m = -vt_m + torch.sum(f_d.detach().unsqueeze(1) * gv_m, dim=-1) - quad_m
    r_sup = torch.sum(gamma * (adv_m + 0.5 * xi[:, 2:3] * tr_m), dim=-1, keepdim=True)
    assert torch.max(torch.abs(r_sup - r_auto)).item() < 1e-9

    # Unbiasedness of double-sampled STDE K=4 at high d
    if d >= 20:
        x_single = x[:1].detach()
        t_single = t[:1].detach()
        xi_single = xi[:1]
        b_single = b_out[:1]
        prods = []
        for _ in range(400):
            _, _, gm, _, gv_sm, vt_sm, _, tr_am, tr_bm = net.forward_multihead_stde_jet_with_branch(
                b_single, xi_single, x_single, t_single, trace_mode="stde", n_probes=4
            )
            sg = torch.matmul(gv_sm, sig)
            adv_sm = -vt_sm + torch.sum(f_d[:1].detach().unsqueeze(1) * gv_sm, dim=-1) - 0.5 * torch.sum(sg * sg, dim=-1)
            ac = torch.sum(gm * adv_sm, dim=-1, keepdim=True)
            ra = ac + 0.5 * xi_single[:, 2:3] * torch.sum(gm * tr_am, dim=-1, keepdim=True)
            rb = ac + 0.5 * xi_single[:, 2:3] * torch.sum(gm * tr_bm, dim=-1, keepdim=True)
            prods.append(float((ra * rb).item()))
        mean_prod = sum(prods) / len(prods)
        se_prod = math.sqrt(sum((p - mean_prod) ** 2 for p in prods) / (len(prods) * (len(prods) - 1)))
        exact_sq = float(r_auto[0, 0].pow(2).item())
        assert abs(mean_prod - exact_sq) < 3.5 * se_prod


def test_frontier_baselines_jets_and_params() -> None:
    """Verify PirateNet_BKE and Score_LogPDE analytical jets vs autograd and ~72k-75k param parity."""
    from src.frontier_baselines import PirateNet_BKE, Score_LogPDE

    torch.manual_seed(21)
    dom4 = CoupledChainDomain(d=8)
    for bench, dom, xd, xi_vals in [
        ("b1", None, 1, [1.1, 0.02, 0.06, -0.02]),
        ("b2", None, 2, [0.25, 0.2, 0.06, 1.15]),
        ("b3", RUL2DDomain(), 2, [0.10, 1.5, 0.05, 1.18]),
        ("b4", dom4, 8, [0.35, 0.12, 0.06, 1.12]),
    ]:
        if bench == "b1":
            from src.physics import DoubleWellDomain

            dom = DoubleWellDomain()
        elif bench == "b2":
            from src.physics_2d import Duffing2DDomain

            dom = Duffing2DDomain()

        pnet = PirateNet_BKE(bench, dom)
        snet = Score_LogPDE(bench, dom)
        assert 70000 <= sum(p.numel() for p in pnet.parameters()) <= 76000
        assert 70000 <= sum(p.numel() for p in snet.parameters()) <= 76000

        # Nonzero alpha check on PirateNet so both blocks are tested against autograd
        pnet = pnet.double()
        for blk in pnet.trunk.blocks:
            blk.alpha.data.fill_(0.35)
        snet = snet.double()

        x = torch.full((3, xd), 0.15, dtype=torch.float64, requires_grad=True)
        xi = torch.tensor([xi_vals] * 3, dtype=torch.float64)
        t = torch.tensor([[0.6], [1.1], [1.8]], dtype=torch.float64, requires_grad=True)

        # Verify Score_LogPDE exact residual vs autograd (diagonal/exact for b1-b3)
        if bench == "b1":
            l_a = snet(xi, x, t)
            lx_a, lt_a = torch.autograd.grad(l_a.sum(), (x, t), create_graph=True)
            lxx_a = torch.autograd.grad(lx_a.sum(), x)[0]
            r_auto = -lt_a + drift_torch(x, xi) * lx_a + 0.5 * xi[:, 2:3] * (lxx_a + lx_a * lx_a)
            r_jet, _, _ = snet.score_residual_jet(snet._encode(xi), xi, x.detach(), t.detach())
            assert torch.max(torch.abs(r_jet - r_auto)).item() < 1e-8

            pf_a = pnet(xi, x, t)
            px_a, pt_a = torch.autograd.grad(pf_a.sum(), (x, t), create_graph=True)
            pxx_a = torch.autograd.grad(px_a.sum(), x)[0]
            rp_auto = -pt_a + drift_torch(x, xi) * px_a + 0.5 * xi[:, 2:3] * pxx_a
            rp_jet, _, _ = pnet.bke_residual_jet(pnet._encode(xi), xi, x.detach(), t.detach())
            assert torch.max(torch.abs(rp_jet - rp_auto)).item() < 1e-8

        if bench == "b4":
            # Verify STDE R_A * R_B unbiasedness at non-zero alpha on PirateNet_BKE
            pf_a = pnet(xi[:1], x[:1], t[:1])
            gx_a, pt_a = torch.autograd.grad(pf_a.sum(), (x, t), create_graph=True)
            sig = pnet.sigma_mat.to(dtype=torch.float64)
            d_mat = sig @ sig.t()
            tr_a = torch.zeros_like(pf_a)
            for i in range(8):
                g2 = torch.autograd.grad(gx_a[:1, i].sum(), x, retain_graph=True)[0][:1]
                tr_a = tr_a + torch.sum(g2 * d_mat[i : i + 1], dim=-1, keepdim=True)
            exact_res = float((-pt_a[:1] + torch.sum(drift_nd_torch(x[:1], xi[:1], dom) * gx_a[:1], -1, True) + 0.5 * xi[:1, 2:3] * tr_a).item())
            bp = pnet._encode(xi[:1])
            prods = []
            for _ in range(300):
                _, ra, rb = pnet.bke_residual_jet(bp, xi[:1], x[:1].detach(), t[:1].detach(), n_probes=4)
                prods.append(float((ra * rb).item()))
            mean_p = sum(prods) / len(prods)
            se_p = math.sqrt(sum((p - mean_p) ** 2 for p in prods) / (len(prods) * (len(prods) - 1)))
            assert abs(mean_p - exact_res**2) < 3.5 * se_p


def test_piratenet_hjb_jets_and_slab_base_scaling() -> None:
    """Verify PirateNet_HJB analytical jets vs autograd on B1-B4 and LDPI_DeepONetND short-time scaling."""
    from src.frontier_baselines import PirateNet_HJB
    from src.physics import DoubleWellDomain
    from src.physics_2d import Duffing2DDomain

    torch.manual_seed(37)
    dom1 = DoubleWellDomain()
    dom2 = Duffing2DDomain()
    dom3 = RUL2DDomain()
    dom4 = CoupledChainDomain(d=8)

    for bench, dom, xd, x0_val, xi_vals in [
        ("b1", dom1, 1, -0.35, [1.1, 0.02, 0.06, -0.02]),
        ("b2", dom2, 2, 0.25, [0.25, 0.2, 0.06, 1.15]),
        ("b3", dom3, 2, 0.25, [0.10, 1.5, 0.05, 1.18]),
    ]:
        ph = PirateNet_HJB(bench, dom)
        assert 70000 <= sum(p.numel() for p in ph.parameters()) <= 76000
        ph = ph.double()
        for blk in ph.trunk.blocks:
            blk.alpha.data.fill_(0.35)
        x = torch.full((3, xd), x0_val, dtype=torch.float64, requires_grad=True)
        xi = torch.tensor([xi_vals] * 3, dtype=torch.float64)
        t = torch.tensor([[0.6], [1.1], [1.8]], dtype=torch.float64, requires_grad=True)
        v_a = ph(xi, x, t)
        vx_a, vt_a = torch.autograd.grad(v_a.sum(), (x, t), create_graph=True)
        if bench == "b1":
            vxx_a = torch.autograd.grad(vx_a.sum(), x)[0]
            r_auto = -vt_a + drift_torch(x, xi) * vx_a + 0.5 * xi[:, 2:3] * vxx_a - 0.5 * (vx_a * vx_a)
        elif bench == "b2":
            vx22_a = torch.autograd.grad(vx_a[:, 1].sum(), x)[0][:, 1:2]
            f1, f2 = drift_2d_torch(x, xi, mu=dom2.mu)
            r_auto = -vt_a + f1 * vx_a[:, 0:1] + f2 * vx_a[:, 1:2] + 0.5 * xi[:, 2:3] * vx22_a - 0.5 * vx_a[:, 1:2].pow(2)
        else:
            vx11_a = torch.autograd.grad(vx_a[:, 0].sum(), x, create_graph=True)[0][:, 0:1]
            vx22_a = torch.autograd.grad(vx_a[:, 1].sum(), x)[0][:, 1:2]
            f1, f2 = drift_rul_2d_torch(x, xi, domain=dom3)
            s1_sq, s2_sq = dom3.sig1**2, dom3.sig2**2
            r_auto = -vt_a + f1 * vx_a[:, 0:1] + f2 * vx_a[:, 1:2] + 0.5 * xi[:, 2:3] * (s1_sq * vx11_a + s2_sq * vx22_a) - 0.5 * (s1_sq * vx_a[:, 0:1].pow(2) + s2_sq * vx_a[:, 1:2].pow(2))
        r_jet, _, _ = ph.hjb_residual_jet(ph._encode(xi), xi, x.detach(), t.detach())
        assert torch.max(torch.abs(r_jet - r_auto)).item() < 1e-8

    # B4 PirateNet_HJB STDE K=4 unbiasedness + LDPI_DeepONetND short-time slab base monotonicity
    ph4 = PirateNet_HJB("b4", dom4).double()
    for blk in ph4.trunk.blocks:
        blk.alpha.data.fill_(0.35)
    x4 = torch.full((1, 8), 0.12, dtype=torch.float64, requires_grad=True)
    xi4 = torch.tensor([[0.35, 0.12, 0.06, 1.12]], dtype=torch.float64)
    t4 = torch.tensor([[1.1]], dtype=torch.float64, requires_grad=True)
    v4 = ph4(xi4, x4, t4)
    gx4, vt4 = torch.autograd.grad(v4.sum(), (x4, t4), create_graph=True)
    sig4 = ph4.sigma_mat.to(dtype=torch.float64)
    d_mat4 = sig4 @ sig4.t()
    tr4 = torch.zeros_like(v4)
    for i in range(8):
        g2 = torch.autograd.grad(gx4[0, i], x4, retain_graph=True)[0]
        tr4 = tr4 + torch.sum(g2 * d_mat4[i : i + 1], dim=-1, keepdim=True)
    quad4 = 0.5 * torch.sum(torch.matmul(gx4, sig4).pow(2), dim=-1, keepdim=True)
    exact_r4 = float((-vt4 + torch.sum(drift_nd_torch(x4, xi4, dom4) * gx4, -1, True) + 0.5 * xi4[:, 2:3] * tr4 - quad4).item())
    bph4 = ph4._encode(xi4)
    prods4 = [float((ra * rb).item()) for _, ra, rb in (ph4.hjb_residual_jet(bph4, xi4, x4.detach(), t4.detach(), n_probes=4) for _ in range(300))]
    mean4 = sum(prods4) / len(prods4)
    se4 = math.sqrt(sum((p - mean4) ** 2 for p in prods4) / (len(prods4) * (len(prods4) - 1)))
    assert abs(mean4 - exact_r4**2) < 3.5 * se4

    mnd = LDPI_DeepONetND(dom4, branch_hidden_dims=[96, 96, 96], trunk_hidden_dims=[96, 96, 96], use_gated_mlp=True, n_heads=4)
    a_short, at_short = mnd._slab_base_coeff(torch.tensor([[0.20]]))
    a_long, _ = mnd._slab_base_coeff(torch.tensor([[2.00]]))
    assert a_short is not None and at_short is not None and a_long is not None
    assert float(a_short.item()) > 4.0 * float(a_long.item()) and float(at_short.item()) < 0.0

    # Verify origin localization q(0)==0, grad_q(0)==0, and float64 t-jet + 1-head STDE exact match
    mnd1 = LDPI_DeepONetND(dom4, branch_hidden_dims=[32, 32], trunk_hidden_dims=[32, 32], latent_dim_r=32, use_gated_mlp=True, n_heads=1).double()
    x_zero = torch.zeros(1, 8, dtype=torch.float64)
    q0, gq0, _, _ = mnd1._slab_boundary_q(torch.zeros(1, 1, dtype=torch.float64), torch.tensor([[0.5]], dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64), 8)
    assert float(q0.item()) == 0.0 and float(gq0.abs().max().item()) == 0.0
    x1 = (0.25 + 0.1 * torch.randn(3, 8, dtype=torch.float64)).requires_grad_(True)
    t1 = torch.tensor([[0.4], [1.1], [2.1]], dtype=torch.float64, requires_grad=True)
    xi1 = torch.tensor([[0.35, 0.12, 0.06, 1.12]] * 3, dtype=torch.float64)
    b1 = mnd1.branch(normalize_params_nd(xi1))
    v1_auto, gv1_auto, vt1_auto, tr1_auto = mnd1.forward_autograd_exact_jet(b1, xi1, x1, t1)
    v1_ex, gv1_ex, vt1_ex, tr1_ex, _, _ = mnd1.forward_stde_jet_with_branch(b1, xi1, x1.detach(), t1.detach(), trace_mode="exact")
    v1_t, vt1_t = mnd1.forward_t_jet_with_branch(b1, xi1, x1.detach(), t1.detach())
    assert torch.max(torch.abs(v1_ex - v1_auto)).item() < 1e-11
    assert torch.max(torch.abs(gv1_ex - gv1_auto)).item() < 1e-10
    assert torch.max(torch.abs(vt1_ex - vt1_auto)).item() < 1e-10
    assert torch.max(torch.abs(tr1_ex - tr1_auto)).item() < 1e-9
    assert torch.max(torch.abs(v1_t - v1_auto)).item() < 1e-11
    assert torch.max(torch.abs(vt1_t - vt1_auto)).item() < 1e-10


def test_piratenet_hjb_hardbc_invariants() -> None:
    """Verify PirateNet_HJB_HardBC param parity, exact V|_dD == 0, and <1e-10 jets + STDE unbiasedness across B1-B4."""
    from src.frontier_baselines import PirateNet_HJB_HardBC
    from src.physics import DoubleWellDomain
    from src.physics_2d import Duffing2DDomain

    torch.manual_seed(41)
    dom1, dom2, dom3, dom4 = DoubleWellDomain(), Duffing2DDomain(), RUL2DDomain(), CoupledChainDomain(d=8)

    for bench, dom, xd, x0_val, xi_vals, xb_point in [
        ("b1", dom1, 1, -0.35, [1.1, 0.02, 0.06, -0.02], [-0.02]),
        ("b2", dom2, 2, 0.25, [0.25, 0.2, 0.06, 1.15], [1.15, 0.0]),
        ("b3", dom3, 2, 0.25, [0.10, 1.5, 0.05, 1.18], [1.18, 0.2]),
    ]:
        ph = PirateNet_HJB_HardBC(bench, dom)
        assert sum(p.numel() for p in ph.parameters()) == 73187
        ph = ph.double()
        for blk in ph.trunk.blocks:
            blk.alpha.data.fill_(0.35)

        xi_b = torch.tensor([xi_vals], dtype=torch.float64)
        xb_pt = torch.tensor([xb_point], dtype=torch.float64)
        tb_pt = torch.tensor([[1.2]], dtype=torch.float64)
        assert abs(float(ph(xi_b, xb_pt, tb_pt).item())) < 1e-14

        x = torch.full((3, xd), x0_val, dtype=torch.float64, requires_grad=True)
        xi = torch.tensor([xi_vals] * 3, dtype=torch.float64)
        t = torch.tensor([[0.6], [1.1], [1.8]], dtype=torch.float64, requires_grad=True)
        v_a = ph(xi, x, t)
        vx_a, vt_a = torch.autograd.grad(v_a.sum(), (x, t), create_graph=True)
        if bench == "b1":
            vxx_a = torch.autograd.grad(vx_a.sum(), x)[0]
            r_auto = -vt_a + drift_torch(x, xi) * vx_a + 0.5 * xi[:, 2:3] * vxx_a - 0.5 * (vx_a * vx_a)
        elif bench == "b2":
            vx22_a = torch.autograd.grad(vx_a[:, 1].sum(), x)[0][:, 1:2]
            f1, f2 = drift_2d_torch(x, xi, mu=dom2.mu)
            r_auto = -vt_a + f1 * vx_a[:, 0:1] + f2 * vx_a[:, 1:2] + 0.5 * xi[:, 2:3] * vx22_a - 0.5 * vx_a[:, 1:2].pow(2)
        else:
            vx11_a = torch.autograd.grad(vx_a[:, 0].sum(), x, create_graph=True)[0][:, 0:1]
            vx22_a = torch.autograd.grad(vx_a[:, 1].sum(), x)[0][:, 1:2]
            f1, f2 = drift_rul_2d_torch(x, xi, domain=dom3)
            s1_sq, s2_sq = dom3.sig1**2, dom3.sig2**2
            r_auto = -vt_a + f1 * vx_a[:, 0:1] + f2 * vx_a[:, 1:2] + 0.5 * xi[:, 2:3] * (s1_sq * vx11_a + s2_sq * vx22_a) - 0.5 * (s1_sq * vx_a[:, 0:1].pow(2) + s2_sq * vx_a[:, 1:2].pow(2))
        r_jet, _, _ = ph.hjb_residual_jet(ph._encode(xi), xi, x.detach(), t.detach())
        assert torch.max(torch.abs(r_jet - r_auto)).item() < 1e-10
        assert torch.max(torch.abs(ph.predict_fpft_pdf(xi, x.detach(), t.detach()) - torch.clamp(-(torch.exp(-v_a / xi[:, 2:3]) / xi[:, 2:3]) * vt_a, min=0.0))).item() < 1e-10

    ph4 = PirateNet_HJB_HardBC("b4", dom4)
    assert sum(p.numel() for p in ph4.parameters()) == 73187
    ph4 = ph4.double()
    for blk in ph4.trunk.blocks:
        blk.alpha.data.fill_(0.35)
    xi4 = torch.tensor([[0.35, 0.12, 0.06, 1.12]], dtype=torch.float64)
    x4_bc = torch.full((1, 8), 1.12 / math.sqrt(8.0), dtype=torch.float64)
    assert abs(float(ph4(xi4, x4_bc, torch.tensor([[1.1]], dtype=torch.float64)).item())) < 1e-14

    x4 = torch.full((1, 8), 0.12, dtype=torch.float64, requires_grad=True)
    t4 = torch.tensor([[1.1]], dtype=torch.float64, requires_grad=True)
    v4 = ph4(xi4, x4, t4)
    gx4, vt4 = torch.autograd.grad(v4.sum(), (x4, t4), create_graph=True)
    sig4 = ph4.sigma_mat.to(dtype=torch.float64)
    d_mat4 = sig4 @ sig4.t()
    tr4 = torch.zeros_like(v4)
    for i in range(8):
        g2 = torch.autograd.grad(gx4[0, i], x4, retain_graph=True)[0]
        tr4 = tr4 + torch.sum(g2 * d_mat4[i : i + 1], dim=-1, keepdim=True)
    quad4 = 0.5 * torch.sum(torch.matmul(gx4, sig4).pow(2), dim=-1, keepdim=True)
    exact_r4 = float((-vt4 + torch.sum(drift_nd_torch(x4, xi4, dom4) * gx4, -1, True) + 0.5 * xi4[:, 2:3] * tr4 - quad4).item())
    bph4 = ph4._encode(xi4)
    prods4 = [float((ra * rb).item()) for _, ra, rb in (ph4.hjb_residual_jet(bph4, xi4, x4.detach(), t4.detach(), n_probes=4) for _ in range(300))]
    mean4 = sum(prods4) / len(prods4)
    se4 = math.sqrt(sum((p - mean4) ** 2 for p in prods4) / (len(prods4) * (len(prods4) - 1)))
    assert abs(mean4 - exact_r4**2) < 3.5 * se4
    assert abs(float(ph4.predict_fpft_pdf(xi4, x4.detach(), t4.detach()).item()) - float(torch.clamp(-(torch.exp(-v4 / xi4[:, 2:3]) / xi4[:, 2:3]) * vt4, min=0.0).item())) < 1e-10


def test_pirate_trunk_ld_multihead_invariants() -> None:
    """Verify LDPI_DeepONet2D and LDPI_DeepONetND with v6 SplitPirateTrunk satisfy Prop. 1, Hard-BC & ~73.6k parity."""
    from src.physics_2d import Duffing2DDomain

    torch.manual_seed(53)
    dom2 = Duffing2DDomain()
    m2_full_12 = LDPI_DeepONet2D(branch_hidden_dims=[83, 83, 83], trunk_hidden_dims=[76, 76], use_pirate_trunk=True, n_heads=4, pirate_n_lin=12)
    assert 72000 <= sum(p.numel() for p in m2_full_12.parameters()) <= 75000
    m2_full = LDPI_DeepONet2D(branch_hidden_dims=[83, 83, 83], trunk_hidden_dims=[76, 76], use_pirate_trunk=True, n_heads=4)
    assert sum(p.numel() for p in m2_full.parameters()) == 73613
    m2 = m2_full.double()
    for blk in m2.trunk.blocks:
        blk.alpha.data.fill_(0.35)
    xi2 = torch.tensor([[0.25, 0.2, 0.06, 1.15]] * 4, dtype=torch.float64)
    x2_bc = torch.tensor([[1.15, 0.0], [0.0, 1.15], [-1.15, 0.0], [0.0, -1.15]], dtype=torch.float64)
    assert torch.max(torch.abs(m2(xi2, x2_bc, torch.full((4, 1), 1.2, dtype=torch.float64)))).item() < 1e-14

    x2 = (0.4 * torch.randn(4, 2, dtype=torch.float64)).requires_grad_(True)
    t2 = torch.linspace(0.4, 3.2, 4, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    b2 = m2.branch(normalize_params_2d(xi2))
    v2_auto = m2.forward_with_branch(b2, xi2, x2, t2)
    gx2, vt2 = torch.autograd.grad(v2_auto.sum(), (x2, t2), create_graph=True)
    vx22 = torch.autograd.grad(gx2[:, 1].sum(), x2, create_graph=False)[0][:, 1:2]
    f2_1, f2_2 = drift_2d_torch(x2, xi2, mu=dom2.mu)
    r2_auto = -vt2 + f2_1 * gx2[:, 0:1] + f2_2 * gx2[:, 1:2] + 0.5 * xi2[:, 2:3] * vx22 - 0.5 * gx2[:, 1:2].pow(2)
    v2_mh, vx21, vx22_mh, vt2_mh, g2, _, vx21_m, vx22_m, vx222_m, vt2_m = m2.forward_multihead_jet_with_branch(b2, xi2, x2.detach(), t2.detach())
    r2_sheets = -vt2_m + f2_1.detach() * vx21_m + f2_2.detach() * vx22_m + 0.5 * xi2[:, 2:3] * vx222_m - 0.5 * (vx22_m * vx22_m)
    assert torch.max(torch.abs(v2_mh - v2_auto)).item() < 1e-11
    assert torch.max(torch.abs(torch.sum(g2 * r2_sheets, dim=-1, keepdim=True) - r2_auto)).item() < 1e-9

    dom4 = CoupledChainDomain(d=8)
    m4_full = LDPI_DeepONetND(dom4, branch_hidden_dims=[83, 83, 83], trunk_hidden_dims=[76, 76], use_pirate_trunk=True, n_heads=4)
    assert sum(p.numel() for p in m4_full.parameters()) == 73921
    m4 = m4_full.double()
    for blk in m4.trunk.blocks:
        blk.alpha.data.fill_(0.35)
    xi4 = torch.tensor([[0.35, 0.12, 0.06, 1.12]] * 2, dtype=torch.float64)
    x4 = (0.2 + 0.1 * torch.randn(2, 8, dtype=torch.float64)).requires_grad_(True)
    t4 = torch.tensor([[0.6], [1.4]], dtype=torch.float64, requires_grad=True)
    b4 = m4._encode_branch(xi4)
    v4_auto, gv4_auto, vt4_auto, tr4_auto = m4.forward_autograd_exact_jet(b4, xi4, x4, t4)
    v4_mh, vt4_mh, g4, _, gv4_m, vt4_m, tr4_m, _, _ = m4.forward_multihead_stde_jet_with_branch(
        b4, xi4, x4.detach(), t4.detach(), trace_mode="exact"
    )
    sigma4 = m4.sigma_mat.to(dtype=torch.float64)
    gv4_mh = torch.sum(g4.unsqueeze(-1) * gv4_m, dim=1)
    assert torch.max(torch.abs(v4_mh - v4_auto)).item() < 1e-11
    assert torch.max(torch.abs(vt4_mh - vt4_auto)).item() < 1e-10
    assert torch.max(torch.abs(gv4_mh - gv4_auto)).item() < 1e-10
    f4_val = drift_nd_torch(x4.detach(), xi4, domain=dom4).unsqueeze(1)
    sig_gv4_m = torch.matmul(gv4_m, sigma4)
    r4_sheets = -vt4_m + torch.sum(f4_val * gv4_m, dim=-1) + 0.5 * xi4[:, 2:3] * tr4_m - 0.5 * torch.sum(sig_gv4_m * sig_gv4_m, dim=-1)
    sig_gv4_a = torch.matmul(gv4_auto, sigma4)
    r4_auto = -vt4_auto + torch.sum(f4_val.squeeze(1) * gv4_auto, dim=-1, keepdim=True) + 0.5 * xi4[:, 2:3] * tr4_auto - 0.5 * torch.sum(sig_gv4_a * sig_gv4_a, dim=-1, keepdim=True)
    assert torch.max(torch.abs(torch.sum(g4 * r4_sheets, dim=-1, keepdim=True) - r4_auto)).item() < 1e-9

    # Also check STDE K=4 unbiasedness & forward_grad_x exactness for PirateTrunk multihead ND
    v4_gx, gx4_fast = m4.grad_v_with_branch(b4, xi4, x4.detach(), t4.detach())
    assert torch.max(torch.abs(gx4_fast - gv4_auto)).item() < 1e-10
    prods4 = []
    for _ in range(300):
        _, vt_s, gs, _, gvs, vts, _, ta_s, tb_s = m4.forward_multihead_stde_jet_with_branch(
            b4[:1], xi4[:1], x4[:1].detach(), t4[:1].detach(), trace_mode="stde", n_probes=4
        )
        sig_s = torch.matmul(gvs, sigma4)
        adv_s = -vts + torch.sum(f4_val[:1] * gvs, dim=-1) - 0.5 * torch.sum(sig_s * sig_s, dim=-1)
        ra = torch.sum(gs * (adv_s + 0.5 * xi4[:1, 2:3] * ta_s), dim=-1)
        rb = torch.sum(gs * (adv_s + 0.5 * xi4[:1, 2:3] * tb_s), dim=-1)
        prods4.append(float((ra * rb).item()))
    mean_s = sum(prods4) / len(prods4)
    se_s = math.sqrt(sum((p - mean_s) ** 2 for p in prods4) / (len(prods4) * (len(prods4) - 1)))
    assert abs(mean_s - float(r4_auto[0].item()) ** 2) < 3.5 * se_s


def test_split_pirate_trunk_exact_jets_and_legacy_compat() -> None:
    """Verify SplitPirateTrunk analytical jets match autograd and n_lin=0 keeps legacy state_dict."""
    from src.models import LDPI_DeepONet, PirateTrunk
    from src.models_rul_2d import LDPI_DeepONetRUL2D

    torch.manual_seed(61)
    t_leg = PirateTrunk(15, 76, 64, n_blocks=2, sigma_ff=1.0, n_lin=0)
    sd_leg = t_leg.state_dict()
    assert "lin_0.weight" not in sd_leg
    assert tuple(sd_leg["b_ff"].shape) == (38, 15)

    for cls in (LDPI_DeepONet, LDPI_DeepONetRUL2D):
        m = cls(branch_hidden_dims=[83, 83, 83], trunk_hidden_dims=[76, 76], use_pirate_trunk=True, n_heads=4)
        assert 72000 <= sum(p.numel() for p in m.parameters()) <= 75000

    trunk = PirateTrunk(5, 76, 64, n_blocks=2, sigma_ff=0.5, n_lin=44).double()
    for blk in trunk.blocks:
        blk.alpha.data.fill_(0.4)
    cu = 0.1 * torch.randn(3, 76, dtype=torch.float64)
    cv = 0.1 * torch.randn(3, 76, dtype=torch.float64)
    w_read = 0.2 * torch.randn(3, 4, 64, dtype=torch.float64)

    x_s = torch.linspace(-1.1, -0.2, 3, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    t_s = torch.linspace(0.3, 2.1, 3, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    z_g = torch.cat([x_s, x_s * x_s, t_s, 1.0 / t_s, x_s + t_s], dim=-1)
    out_g = trunk(z_g, c_u=cu, c_v=cv)
    zx = torch.cat([torch.ones_like(x_s), 2.0 * x_s, torch.zeros_like(x_s), torch.zeros_like(x_s), torch.ones_like(x_s)], dim=-1).detach()
    zxx = torch.cat([torch.zeros_like(x_s), 2.0 * torch.ones_like(x_s), torch.zeros_like(x_s), torch.zeros_like(x_s), torch.zeros_like(x_s)], dim=-1).detach()
    zt = torch.cat([torch.zeros_like(t_s), torch.zeros_like(t_s), torch.ones_like(t_s), -1.0 / (t_s * t_s), torch.ones_like(t_s)], dim=-1).detach()

    out_j, hx_j, hxx_j, ht_j = trunk.forward_jet(z_g.detach(), zx, zxx, zt, c_u=cu, c_v=cv)
    _, ht_tj = trunk.forward_t_jet(z_g.detach(), zt, c_u=cu, c_v=cv)
    assert torch.max(torch.abs(ht_j - ht_tj)).item() < 1e-12
    assert torch.max(torch.abs(out_j - out_g)).item() < 1e-12

    for k_c in range(3):
        gx_k = torch.autograd.grad(out_g[:, k_c].sum(), x_s, create_graph=True)[0]
        gxx_k = torch.autograd.grad(gx_k.sum(), x_s, retain_graph=True)[0]
        gt_k = torch.autograd.grad(out_g[:, k_c].sum(), t_s, retain_graph=True)[0]
        assert torch.max(torch.abs(gx_k[:, 0] - hx_j[:, k_c])).item() < 1e-10
        assert torch.max(torch.abs(gxx_k[:, 0] - hxx_j[:, k_c])).item() < 1e-10
        assert torch.max(torch.abs(gt_k[:, 0] - ht_j[:, k_c])).item() < 1e-10

    trunk_nd = PirateTrunk(15, 76, 64, n_blocks=2, sigma_ff=0.5, n_lin=44, macro_offset=8).double()
    for blk in trunk_nd.blocks:
        blk.alpha.data.fill_(0.4)
    z15 = (0.3 * torch.randn(3, 15, dtype=torch.float64)).requires_grad_(True)
    cu15 = 0.1 * torch.randn(3, 76, dtype=torch.float64)
    cv15 = 0.1 * torch.randn(3, 76, dtype=torch.float64)
    out15_ref = trunk_nd(z15, c_u=cu15, c_v=cv15)
    out15, gz_m = trunk_nd.grad_forward_and_adjoint_multihead(z15.detach(), w_read, c_u=cu15, c_v=cv15)
    assert torch.max(torch.abs(out15 - out15_ref)).item() < 1e-12
    for m_i in range(4):
        sc_m = torch.sum(w_read[:, m_i, :] * out15_ref)
        gz_ref = torch.autograd.grad(sc_m, z15, retain_graph=True)[0]
        assert torch.max(torch.abs(gz_m[:, m_i, :] - gz_ref)).item() < 1e-10


def test_v6_new_baselines_hardbc_and_jets() -> None:
    """Verify Score_LogPDE_HardBC and DeepOKAN_HJB_HardBC exact Hard-BC, ~73k parity, and analytical/STDE jets."""
    from src.frontier_baselines import DeepOKAN_HJB_HardBC, Score_LogPDE_HardBC
    from src.physics import DoubleWellDomain, drift_torch
    from src.physics_2d import Duffing2DDomain, drift_2d_torch
    from src.physics_rul_2d import RUL2DDomain, drift_rul_2d_torch

    torch.manual_seed(77)
    domains = {
        "b1": DoubleWellDomain(),
        "b2": Duffing2DDomain(),
        "b3": RUL2DDomain(),
        "b4": CoupledChainDomain(d=8),
    }
    xis = {
        "b1": torch.tensor([[1.1, 0.02, 0.08, -0.02]] * 2, dtype=torch.float64),
        "b2": torch.tensor([[0.25, 0.25, 0.06, 1.15]] * 2, dtype=torch.float64),
        "b3": torch.tensor([[0.10, 1.4, 0.05, 1.15]] * 2, dtype=torch.float64),
        "b4": torch.tensor([[0.35, 0.12, 0.07, 1.10]] * 2, dtype=torch.float64),
    }
    x_bc = {
        "b1": torch.tensor([[-0.02], [-0.02]], dtype=torch.float64),
        "b2": torch.tensor([[1.15, 0.0], [0.0, 1.15]], dtype=torch.float64),
        "b3": torch.tensor([[1.15, 0.3], [1.15, -0.4]], dtype=torch.float64),
        "b4": torch.cat([torch.full((2, 8), 1.10 / math.sqrt(8), dtype=torch.float64)], dim=0),
    }
    x_int = {
        "b1": torch.tensor([[-0.70], [-0.55]], dtype=torch.float64),
        "b2": torch.tensor([[0.25, -0.35], [-0.4, 0.2]], dtype=torch.float64),
        "b3": torch.tensor([[0.35, 0.45], [0.7, -0.3]], dtype=torch.float64),
        "b4": 0.18 * torch.randn(2, 8, dtype=torch.float64),
    }
    t_q = torch.tensor([[0.6], [1.1]], dtype=torch.float64)

    for bench, dom in domains.items():
        sc = Score_LogPDE_HardBC(bench, dom, hidden_dims=[96, 96, 96])
        dk = DeepOKAN_HJB_HardBC(bench, dom, kan_width=76, latent_dim_r=64, degree=4)
        p_sc = sum(p.numel() for p in sc.parameters())
        p_dk = sum(p.numel() for p in dk.parameters())
        assert 70000 <= p_sc <= 77500, f"{bench} Score_LogPDE_HardBC params={p_sc}"
        assert 70000 <= p_dk <= 77500, f"{bench} DeepOKAN_HJB_HardBC params={p_dk}"

        sc = sc.double()
        dk = dk.double()
        # Hard-BC checks: L == 0 and V == 0 => P_f == 1.0
        assert torch.max(torch.abs(sc(xis[bench], x_bc[bench], t_q))).item() < 1e-13
        assert torch.max(torch.abs(dk(xis[bench], x_bc[bench], t_q))).item() < 1e-13
        assert torch.max(torch.abs(sc.predict_pf(xis[bench], x_bc[bench], t_q) - 1.0)).item() < 1e-13
        assert torch.max(torch.abs(dk.predict_pf(xis[bench], x_bc[bench], t_q) - 1.0)).item() < 1e-13

        xq = x_int[bench].clone().requires_grad_(True)
        tq = t_q.clone().requires_grad_(True)
        xiq = xis[bench]

        for name, mod, is_score in (("score_hardbc", sc, True), ("deepokan", dk, False)):
            b_out = mod._encode(xiq)
            val = mod.forward_with_branch(b_out, xiq, xq, tq)
            gx, gt = torch.autograd.grad(val.sum(), (xq, tq), create_graph=True)
            eps = xiq[:, 2:3]
            if bench == "b1":
                gxx = torch.autograd.grad(gx.sum(), xq, retain_graph=True)[0]
                f1 = drift_torch(xq, xiq)
                if is_score:
                    r_auto = -gt + f1 * gx + 0.5 * eps * (gxx + gx * gx)
                    r_an, _, _ = mod.score_residual_jet(b_out, xiq, xq.detach(), tq.detach())
                else:
                    r_auto = -gt + f1 * gx + 0.5 * eps * gxx - 0.5 * (gx * gx)
                    r_an, _, _ = mod.hjb_residual_jet(b_out, xiq, xq.detach(), tq.detach())
                assert torch.max(torch.abs(r_auto - r_an)).item() < 1e-7, f"{name} {bench} jet mismatch"
            elif bench == "b2":
                gx22 = torch.autograd.grad(gx[:, 1].sum(), xq, retain_graph=True)[0][:, 1:2]
                f1, f2 = drift_2d_torch(xq, xiq, mu=dom.mu)
                if is_score:
                    r_auto = -gt + f1 * gx[:, 0:1] + f2 * gx[:, 1:2] + 0.5 * eps * (gx22 + gx[:, 1:2] ** 2)
                    r_an, _, _ = mod.score_residual_jet(b_out, xiq, xq.detach(), tq.detach())
                else:
                    r_auto = -gt + f1 * gx[:, 0:1] + f2 * gx[:, 1:2] + 0.5 * eps * gx22 - 0.5 * (gx[:, 1:2] ** 2)
                    r_an, _, _ = mod.hjb_residual_jet(b_out, xiq, xq.detach(), tq.detach())
                assert torch.max(torch.abs(r_auto - r_an)).item() < 1e-7, f"{name} {bench} jet mismatch"
            elif bench == "b3":
                gx11 = torch.autograd.grad(gx[:, 0].sum(), xq, retain_graph=True)[0][:, 0:1]
                gx22 = torch.autograd.grad(gx[:, 1].sum(), xq, retain_graph=True)[0][:, 1:2]
                f1, f2 = drift_rul_2d_torch(xq, xiq, domain=dom)
                s1_sq, s2_sq = dom.sig1**2, dom.sig2**2
                if is_score:
                    r_auto = -gt + f1 * gx[:, 0:1] + f2 * gx[:, 1:2] + 0.5 * eps * (
                        s1_sq * (gx11 + gx[:, 0:1] ** 2) + s2_sq * (gx22 + gx[:, 1:2] ** 2)
                    )
                    r_an, _, _ = mod.score_residual_jet(b_out, xiq, xq.detach(), tq.detach())
                else:
                    r_auto = -gt + f1 * gx[:, 0:1] + f2 * gx[:, 1:2] + 0.5 * eps * (s1_sq * gx11 + s2_sq * gx22) - 0.5 * (
                        s1_sq * gx[:, 0:1] ** 2 + s2_sq * gx[:, 1:2] ** 2
                    )
                    r_an, _, _ = mod.hjb_residual_jet(b_out, xiq, xq.detach(), tq.detach())
                assert torch.max(torch.abs(r_auto - r_an)).item() < 1e-7, f"{name} {bench} jet mismatch"
            else:
                sig4 = mod.sigma_mat.to(dtype=torch.float64)
                d_mat4 = sig4 @ sig4.t()
                tr4 = torch.zeros_like(val[:1])
                for i_d in range(8):
                    g2 = torch.autograd.grad(gx[0, i_d], xq, retain_graph=True)[0][0:1]
                    tr4 = tr4 + torch.sum(g2 * d_mat4[i_d : i_d + 1], dim=-1, keepdim=True)
                sg4 = torch.matmul(gx[0:1], sig4)
                q4 = 0.5 * torch.sum(sg4 * sg4, dim=-1, keepdim=True)
                f4 = torch.sum(drift_nd_torch(xq[0:1], xiq[0:1], dom) * gx[0:1], dim=-1, keepdim=True)
                if is_score:
                    exact_r = float((-gt[0:1] + f4 + 0.5 * eps[0:1] * tr4 + eps[0:1] * q4).item())
                    fn = mod.score_residual_jet
                else:
                    exact_r = float((-gt[0:1] + f4 + 0.5 * eps[0:1] * tr4 - q4).item())
                    fn = mod.hjb_residual_jet
                prods = [
                    float((ra * rb).item())
                    for _, ra, rb in (fn(b_out[0:1], xiq[0:1], xq[0:1].detach(), tq[0:1].detach(), n_probes=4) for _ in range(250))
                ]
                mean_r = sum(prods) / len(prods)
                se_r = math.sqrt(sum((p - mean_r) ** 2 for p in prods) / (len(prods) * (len(prods) - 1)))
                assert abs(mean_r - exact_r**2) < 3.5 * se_r, f"{name} b4 STDE mismatch"
