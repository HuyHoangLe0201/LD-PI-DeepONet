"""Unit & canary tests for GatedModMLP analytical jets, O(1) reverse adjoint, EMA, and SOTA baselines."""

from __future__ import annotations

import math

import torch

from src.models import GatedModMLP, LDPI_DeepONet, VanillaBKE_PIDeepONet
from src.models_2d import LDPI_DeepONet2D
from src.models_nd import LDPI_DeepONetND, _trunk_t_jet
from src.models_rul_2d import LDPI_DeepONetRUL2D
from src.physics_nd import CoupledChainDomain
from src.utils import EMAModel


def _count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_gated_modmlp_jets_match_autograd_1d_2d_rul_nd() -> None:
    torch.manual_seed(123)

    # 1D Double-Well LDPI_DeepONet with GatedModMLP
    m1 = LDPI_DeepONet(
        branch_hidden_dims=[96, 96, 96],
        trunk_hidden_dims=[96, 96, 96],
        latent_dim_r=64,
        use_gated_mlp=True,
    )
    ref_m1 = VanillaBKE_PIDeepONet(branch_hidden_dims=[128, 128, 128], trunk_hidden_dims=[128, 128, 128], latent_dim_r=64)
    assert isinstance(m1.trunk, GatedModMLP)
    assert _count_params(m1) <= _count_params(ref_m1), f"Params too large: {_count_params(m1)} vs {_count_params(ref_m1)}"

    xi1 = torch.tensor([[1.15, 0.02, 0.06, -0.02], [0.95, -0.04, 0.08, 0.0]], dtype=torch.float32)
    x1 = torch.tensor([[-0.72], [-0.31]], dtype=torch.float32, requires_grad=True)
    t1 = torch.tensor([[1.4], [2.8]], dtype=torch.float32, requires_grad=True)
    b1 = m1.branch(torch.randn(2, 4))
    v_j, vx_j, vxx_j, vt_j = m1.forward_jet_with_branch(b1, xi1, x1, t1)
    v_a = m1.forward_with_branch(b1.detach(), xi1, x1, t1)
    vx_a, vt_a = torch.autograd.grad(v_a.sum(), (x1, t1), create_graph=True)
    vxx_a = torch.autograd.grad(vx_a.sum(), x1, create_graph=False)[0]
    assert torch.max(torch.abs(v_j - v_a)).item() < 1e-5
    assert torch.max(torch.abs(vx_j - vx_a)).item() < 2e-5
    assert torch.max(torch.abs(vxx_j - vxx_a)).item() < 5e-5
    assert torch.max(torch.abs(vt_j - vt_a)).item() < 2e-5
    # Exact boundary V(x_b) == 0
    xb1 = xi1[:, 3:4].detach()
    assert torch.max(torch.abs(m1(xi1, xb1, t1))).item() < 1e-6

    # 2D Hypoelliptic LDPI_DeepONet2D with GatedModMLP
    m2 = LDPI_DeepONet2D(
        branch_hidden_dims=[96, 96, 96],
        trunk_hidden_dims=[96, 96, 96],
        latent_dim_r=64,
        use_gated_mlp=True,
    )
    xi2 = torch.tensor([[0.25, 0.30, 0.06, 1.2], [0.20, 0.15, 0.09, 1.1]], dtype=torch.float32)
    x2 = torch.tensor([[0.25, -0.35], [-0.40, 0.50]], dtype=torch.float32, requires_grad=True)
    t2 = torch.tensor([[1.5], [3.1]], dtype=torch.float32, requires_grad=True)
    b2 = m2.branch(torch.randn(2, 4))
    v2, vx1_j, vx2_j, vx22_j, vt2_j = m2.forward_jet_with_branch(b2, xi2, x2, t2)
    v2_a = m2.forward_with_branch(b2.detach(), xi2, x2, t2)
    grad_x2, vt2_a = torch.autograd.grad(v2_a.sum(), (x2, t2), create_graph=True)
    hess_x22 = torch.autograd.grad(grad_x2[:, 1].sum(), x2, create_graph=False)[0][:, 1:2]
    assert torch.max(torch.abs(v2 - v2_a)).item() < 1e-5
    assert torch.max(torch.abs(vx1_j - grad_x2[:, 0:1])).item() < 2e-5
    assert torch.max(torch.abs(vx2_j - grad_x2[:, 1:2])).item() < 2e-5
    assert torch.max(torch.abs(vx22_j - hess_x22)).item() < 5e-5
    assert torch.max(torch.abs(vt2_j - vt2_a)).item() < 2e-5

    # 2D RUL LDPI_DeepONetRUL2D with GatedModMLP
    m3 = LDPI_DeepONetRUL2D(
        branch_hidden_dims=[96, 96, 96],
        trunk_hidden_dims=[96, 96, 96],
        latent_dim_r=64,
        use_gated_mlp=True,
    )
    xi3 = torch.tensor([[0.10, 1.4, 0.04, 1.20], [0.12, 1.6, 0.06, 1.15]], dtype=torch.float32)
    x3 = torch.tensor([[0.30, 0.45], [-0.15, -0.60]], dtype=torch.float32, requires_grad=True)
    t3 = torch.tensor([[1.2], [2.9]], dtype=torch.float32, requires_grad=True)
    b3 = m3.branch(torch.randn(2, 4))
    v3, r_vx1, r_vx11, r_vx2, r_vx22, r_vt = m3.forward_jet_with_branch(b3, xi3, x3, t3)
    v3_a = m3.forward_with_branch(b3.detach(), xi3, x3, t3)
    g3, vt3_a = torch.autograd.grad(v3_a.sum(), (x3, t3), create_graph=True)
    h3_11 = torch.autograd.grad(g3[:, 0].sum(), x3, create_graph=True)[0][:, 0:1]
    h3_22 = torch.autograd.grad(g3[:, 1].sum(), x3, create_graph=False)[0][:, 1:2]
    assert torch.max(torch.abs(v3 - v3_a)).item() < 1e-5
    assert torch.max(torch.abs(r_vx1 - g3[:, 0:1])).item() < 2e-5
    assert torch.max(torch.abs(r_vx2 - g3[:, 1:2])).item() < 2e-5
    assert torch.max(torch.abs(r_vx11 - h3_11)).item() < 5e-5
    assert torch.max(torch.abs(r_vx22 - h3_22)).item() < 5e-5
    assert torch.max(torch.abs(r_vt - vt3_a)).item() < 2e-5

    # 8D Coupled Chain LDPI_DeepONetND with GatedModMLP STDE + O(1) reverse adjoint
    dom8 = CoupledChainDomain(d=8)
    m4 = LDPI_DeepONetND(
        domain=dom8,
        branch_hidden_dims=[96, 96, 96],
        trunk_hidden_dims=[96, 96, 96],
        latent_dim_r=64,
        use_gated_mlp=True,
    )
    xi4 = torch.tensor([[0.35, 0.02, 0.08, 1.10], [0.40, 0.15, 0.10, 1.08]], dtype=torch.float32)
    x4 = torch.randn(2, 8, dtype=torch.float32) * 0.2
    t4 = torch.tensor([[1.3], [2.4]], dtype=torch.float32)
    b4 = m4._encode_branch(xi4)

    v_ex, gv_ex, vt_ex, tr_ex, _, _ = m4.forward_stde_jet_with_branch(b4, xi4, x4, t4, trace_mode="exact")
    v_ag, gv_ag, vt_ag, tr_ag = m4.forward_autograd_exact_jet(b4, xi4, x4, t4)
    _, gv_fast = m4.grad_v_with_branch(b4, xi4, x4, t4)
    assert torch.max(torch.abs(v_ex - v_ag)).item() < 1e-5
    assert torch.max(torch.abs(gv_ex - gv_ag)).item() < 2e-5
    assert torch.max(torch.abs(gv_fast - gv_ag)).item() < 2e-5
    assert torch.max(torch.abs(vt_ex - vt_ag)).item() < 2e-5
    assert torch.max(torch.abs(tr_ex - tr_ag)).item() < 5e-5

    # Check slab Hard-BC |s| == b_th
    x_bc = torch.randn(4, 8)
    xi_bc = xi4.repeat(2, 1)
    s = x_bc.sum(dim=-1, keepdim=True) / math.sqrt(8)
    x_bc = x_bc - (s - xi_bc[:, 3:4]) / math.sqrt(8)
    assert torch.max(torch.abs(m4(xi_bc, x_bc, t4.repeat(2, 1)))).item() < 1e-6


def test_ema_model_updates_and_restores() -> None:
    net = torch.nn.Linear(4, 2)
    ema = EMAModel(net, decay=0.5)
    with torch.no_grad():
        net.weight.fill_(1.0)
    ema.update(net)  # 1st update copies weight == 1.0
    with torch.no_grad():
        net.weight.fill_(3.0)
    ema.update(net)  # 0.5*1 + 0.5*3 == 2.0
    ema.copy_to(net)
    assert torch.allclose(net.weight, torch.full_like(net.weight, 2.0))


def test_strong_baselines_shapes_and_finite_outputs() -> None:
    from src.physics import DoubleWellDomain
    from src.physics_2d import Duffing2DDomain
    from src.physics_rul_2d import RUL2DDomain
    from src.strong_baselines import Amortized_VarGradSOC_ND, LogHJB_DONIS, MV_DeepONet, RBAModMLP_BKE

    torch.manual_seed(7)
    specs = [
        ("b1", DoubleWellDomain(), 1, torch.tensor([[1.1, 0.0, 0.06, -0.02], [0.9, 0.02, 0.08, 0.0]])),
        ("b2", Duffing2DDomain(), 2, torch.tensor([[0.25, 0.30, 0.06, 1.2], [0.20, 0.15, 0.09, 1.1]])),
        ("b3", RUL2DDomain(), 2, torch.tensor([[0.10, 1.4, 0.04, 1.2], [0.12, 1.6, 0.06, 1.15]])),
        ("b4", CoupledChainDomain(d=8), 8, torch.tensor([[0.35, 0.02, 0.08, 1.1], [0.40, 0.15, 0.10, 1.08]])),
    ]
    for bench, dom, d, xi in specs:
        x = torch.zeros((2, d), dtype=torch.float32) - (0.5 if d == 1 else 0.0)
        t = torch.tensor([[1.1], [2.2]], dtype=torch.float32)

        mv = MV_DeepONet(bench, dom)
        pf_mv = mv.predict_pf(xi, x, t)
        pdf_mv = mv.predict_fpft_pdf(xi, x, t)
        assert pf_mv.shape == (2, 1) and torch.all(torch.isfinite(pf_mv))
        assert torch.all((pf_mv >= 0.0) & (pf_mv <= 1.0))
        assert pdf_mv.shape == (2, 1) and torch.all(pdf_mv >= 0.0)

        rba = RBAModMLP_BKE(bench, dom)
        res_rba, r_a, r_b = rba.bke_residual_jet(rba._encode(xi), xi, x, t)
        pf_rba = rba.predict_pf(xi, x, t)
        pdf_rba = rba.predict_fpft_pdf(xi, x, t)
        assert res_rba.shape == (2, 1) and torch.all(torch.isfinite(res_rba))
        assert pf_rba.shape == (2, 1) and pdf_rba.shape == (2, 1)
        if bench == "b4":
            assert r_a is not None and r_b is not None

        hjb_d = LogHJB_DONIS(bench, dom)
        res_h, ha, hb = hjb_d.hjb_residual_jet(hjb_d._encode(xi), xi, x, t)
        pf_h = hjb_d.predict_pf(xi, x, t)
        pdf_h = hjb_d.predict_fpft_pdf(xi, x, t)
        assert res_h.shape == (2, 1) and torch.all(torch.isfinite(res_h))
        assert pf_h.shape == (2, 1) and torch.all((pf_h >= 0.0) & (pf_h <= 1.0))
        assert pdf_h.shape == (2, 1) and torch.all(pdf_h >= 0.0)
        if bench == "b4":
            assert ha is not None and hb is not None

    soc = Amortized_VarGradSOC_ND(CoupledChainDomain(d=8))
    xi8 = specs[-1][3]
    x8 = torch.zeros((2, 8), dtype=torch.float32)
    t8 = torch.tensor([[1.1], [2.2]], dtype=torch.float32)
    assert soc.predict_pf(xi8, x8, t8).shape == (2, 1)
    assert soc.predict_fpft_pdf(xi8, x8, t8).shape == (2, 1)
