"""Milestone 4: High-dimensional coupled multi-saddle chain (d in {4, 8, 10}) with STDE O(1) trace."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch

from src.losses_nd import compute_bke_loss_nd, compute_hjb_loss_nd
from src.metrics import compute_fpft_metrics, compute_tail_metrics
from src.models_nd import (
    LDPI_DeepONetND,
    SingleQuery_VarGradSOC_ND,
    VanillaBKE_PIDeepONetND,
    normalize_params_nd,
)
from src.physics_nd import (
    CoupledChainDomain,
    ams_nd,
    chain_short_time_ic_nd_np,
    crude_mc_nd,
    drift_nd_np,
    drift_nd_torch,
    girsanov_is_nd,
    sample_parameters_nd,
    subset_simulation_nd,
)
from src.sampling_nd import (
    build_donis_importance_buffer_nd,
    build_doob_girsanov_tube_buffer_nd,
    build_fipinns_importance_buffer_nd,
    build_ic_pool_nd,
    sample_boundary_points_nd,
    sample_from_active_mixture_nd,
    sample_ic_batch_from_pool_nd,
    sample_true_uniform_nd_indexed,
    sample_uniform_nd_stratified_indexed,
)
from src.frontier_baselines import (
    DeepOKAN_HJB_HardBC,
    PirateNet_BKE,
    PirateNet_HJB,
    PirateNet_HJB_HardBC,
    Score_LogPDE,
    Score_LogPDE_HardBC,
    train_ce_hjb,
    train_deepokan_hjb,
    train_piratenet_bke,
    train_piratenet_hjb,
    train_piratenet_hjb_hardbc,
    train_score_logpde,
    train_score_logpde_hardbc,
)
from src.strong_baselines import (
    Amortized_VarGradSOC_ND,
    LogHJB_DONIS,
    MV_DeepONet,
    RBAModMLP_BKE,
    train_amortized_vargrad_soc_nd,
    train_loghjb_donis,
    train_mv_deeponet,
    train_rba_modmlp_bke,
)
from src.utils import EMAModel, ensure_dir, load_config, resolve_device, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("milestone4")


def _domain_from_cfg(cfg: dict[str, Any], d: int | None = None) -> CoupledChainDomain:
    p = cfg["problem"]
    return CoupledChainDomain(
        d=int(d if d is not None else p["d"]),
        kappa_range=tuple(p["kappa_range"]),
        delta_range=tuple(p["delta_range"]),
        eps_range=tuple(p["noise_eps_range"]),
        b_th_range=tuple(p["b_th_range"]),
        alpha=float(p["alpha"]),
        beta=float(p["beta"]),
        swirl=float(p["swirl"]),
        mu_cpl=float(p["mu_cpl"]),
        eta_nl=float(p["eta_nl"]),
        rho_corr=float(p["rho_corr"]),
        t_min=float(p["domain_t"][0]),
        t_max=float(p["domain_t"][1]),
    )


def _varadhan_ic_pool(
    domain: CoupledChainDomain,
    rng: np.random.Generator,
    device: torch.device,
    n_pool_params: int = 64,
    pts_per_param: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build IC pool using drift-free Varadhan quadratic distance V_Var = d^2 / (2 * t0)."""
    xi_pool, x_all, pf_all, _ = build_ic_pool_nd(domain, rng, device, n_pool_params, pts_per_param)
    inv_sqd = 1.0 / math.sqrt(domain.d)
    p_idx = torch.arange(n_pool_params, device=device).repeat_interleave(pts_per_param)
    b_th = xi_pool[p_idx, 3:4]
    s = torch.sum(x_all, dim=-1, keepdim=True) * inv_sqd
    dist = torch.clamp(torch.minimum(b_th - s, b_th + s), min=0.0)
    v_var = 0.5 * (dist * dist) / domain.t_min
    return xi_pool, x_all, pf_all, v_var


def _compute_power_bke_loss_nd(
    model: VanillaBKE_PIDeepONetND,
    xi: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    xi_ic: torch.Tensor,
    x_ic: torch.Tensor,
    pf_true_ic: torch.Tensor,
    bc_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    domain: CoupledChainDomain,
    gamma: float = 1.0 / 3.0,
    lambda_ic: float = 15.0,
    lambda_bc: float = 10.0,
    xi_unique: torch.Tensor | None = None,
    pde_idx: torch.Tensor | None = None,
    xi_ic_unique: torch.Tensor | None = None,
    ic_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Power-transformed BKE Q = Pf^gamma (gamma=1/3) ablation loss."""
    b_pde = (
        model.branch(normalize_params_nd(xi_unique))[pde_idx]
        if xi_unique is not None and pde_idx is not None
        else model.branch(normalize_params_nd(xi))
    )
    b_ic = (
        model.branch(normalize_params_nd(xi_ic_unique))[ic_idx]
        if xi_ic_unique is not None and ic_idx is not None
        else model.branch(normalize_params_nd(xi_ic))
    )
    q_hat, grad_q, qt, tr_q, tr_a, tr_b = model.forward_stde_jet_with_branch(
        b_pde, xi, x, t, trace_mode="stde", n_probes=4
    )
    q_safe = torch.clamp(q_hat, min=1e-3)
    m_minus_1 = (1.0 / gamma) - 1.0
    sig = model.sigma_mat.to(device=x.device, dtype=x.dtype)
    sig_gq = torch.matmul(grad_q, sig)
    quad = 0.5 * torch.sum(sig_gq * sig_gq, dim=-1, keepdim=True)
    f_drift = drift_nd_torch(x, xi, domain=domain)
    eps = xi[:, 2:3]
    adv_nl = -qt + torch.sum(f_drift * grad_q, dim=-1, keepdim=True) + eps * m_minus_1 * quad / q_safe

    if tr_a is not None and tr_b is not None:
        loss_pde = torch.mean((adv_nl + 0.5 * eps * tr_a) * (adv_nl + 0.5 * eps * tr_b))
    else:
        res = adv_nl + 0.5 * eps * tr_q
        loss_pde = torch.mean(res * res)

    t_ic = torch.full((len(x_ic), 1), float(domain.t_min), dtype=x_ic.dtype, device=x_ic.device)
    q_ic = model.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
    q_true_ic = torch.clamp(pf_true_ic, min=1e-12).pow(gamma)
    loss_ic = torch.mean((q_ic - q_true_ic) ** 2)

    xi_bc, x_bc, t_bc = bc_batch
    loss_bc = torch.mean((model(xi_bc, x_bc, t_bc) - 1.0) ** 2)

    total = loss_pde + lambda_ic * loss_ic + lambda_bc * loss_bc
    return total, {"loss_total": float(total.detach()), "loss_pde": float(loss_pde.detach())}


def train_operator_nd(
    mode: str,
    cfg: dict[str, Any],
    domain: CoupledChainDomain,
    device: torch.device,
    ckpt_dir: Path,
    ckpt_name: str,
    seed_offset: int,
    warmup_epochs: int | None = None,
    phase2_epochs: int | None = None,
    resume_warmup_ckpt: Path | None = None,
    save_warmup_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Train one high-dimensional operator variant cleanly and return timing & loss history."""
    seed = int(cfg["seed"]) + seed_offset
    set_seed(seed)
    rng = np.random.default_rng(seed)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    w_ep = int(warmup_epochs if warmup_epochs is not None else t_cfg["warmup_epochs"])
    p2_ep = int(phase2_epochs if phase2_epochs is not None else t_cfg["tube_sampling_epochs"])
    tot_ep = w_ep + p2_ep
    colloc_pts = int(t_cfg["collocation_points"])
    batch_params = int(t_cfg["batch_size_params"])
    pts_per_param = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    resample_interval = int(t_cfg["resample_interval"])
    lr = float(t_cfg["learning_rate"])

    is_ld_family = mode.startswith("ld")
    use_gated = bool(m_cfg.get("use_gated_mlp", False))
    use_pirate = bool(m_cfg.get("use_pirate_trunk", False))
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
    pirate_b_dims = list(m_cfg.get("pirate_branch_hidden_dims", [84, 84, 84]))
    pirate_w = int(m_cfg.get("pirate_trunk_width", 76))
    pirate_n_lin = int(m_cfg.get("pirate_n_lin", 44))
    pirate_rff_sigma = float(m_cfg.get("pirate_rff_sigma", 1.0))
    n_heads = 1 if mode == "ld_single_head" else int(m_cfg.get("n_heads", 1))
    hard_bc = mode != "ld_softbc"
    use_varadhan = mode == "ld_varadhan"
    tube_fraction = 1.0 if mode == "ld_100tube" else float(t_cfg["tube_fraction"])
    n_probes = 1 if mode == "ld_stde_k1" else int(m_cfg["stde_probes"])
    trace_mode = "exact" if (mode == "ld_exact" or (mode != "ld_stde_k1" and domain.d < n_probes)) else "stde"
    lambda_ic = float(t_cfg["lambda_ic_hjb"]) if is_ld_family else float(t_cfg["lambda_ic_bke"])

    if is_ld_family:
        model: LDPI_DeepONetND | VanillaBKE_PIDeepONetND = LDPI_DeepONetND(
            domain=domain,
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=pirate_b_dims if use_pirate else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
            trunk_hidden_dims=[pirate_w, pirate_w] if use_pirate else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
            hard_boundary_ansatz=hard_bc,
            use_gated_mlp=use_gated,
            n_heads=n_heads,
            use_pirate_trunk=use_pirate,
            pirate_rff_sigma=pirate_rff_sigma,
            pirate_n_lin=pirate_n_lin,
        ).to(device)
    else:
        model = VanillaBKE_PIDeepONetND(
            domain=domain,
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=list(m_cfg["branch_hidden_dims"]),
            trunk_hidden_dims=list(m_cfg["trunk_hidden_dims"]),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    start_epoch = 1
    if resume_warmup_ckpt is not None and resume_warmup_ckpt.exists():
        model.load_state_dict(torch.load(resume_warmup_ckpt, map_location=device, weights_only=True))
        for pg in optimizer.param_groups:
            pg["initial_lr"] = lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=tot_ep, eta_min=5e-5, last_epoch=w_ep - 1
        )
        start_epoch = w_ep + 1
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tot_ep, eta_min=5e-5)

    ema_p1 = EMAModel(model, decay=0.992) if (is_ld_family and start_epoch <= w_ep) else None
    ema_p2: EMAModel | None = EMAModel(model, decay=0.992) if (is_ld_family and start_epoch > w_ep) else None

    ic_pool = (
        _varadhan_ic_pool(domain, rng, device, n_pool_params=64, pts_per_param=20)
        if use_varadhan
        else build_ic_pool_nd(domain, rng, device, n_pool_params=64, pts_per_param=20)
    )
    active_buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    model.train()

    for epoch in range(start_epoch, tot_ep + 1):
        if is_ld_family and epoch == w_ep + 1 and ema_p2 is None:
            ema_p2 = EMAModel(model, decay=0.992)
        if epoch > start_epoch and (epoch - 1) % 250 == 0:
            ic_pool = (
                _varadhan_ic_pool(domain, rng, device, n_pool_params=64, pts_per_param=20)
                if use_varadhan
                else build_ic_pool_nd(domain, rng, device, n_pool_params=64, pts_per_param=20)
            )

        if epoch > w_ep and (epoch == w_ep + 1 or (epoch - w_ep - 1) % resample_interval == 0):
            if is_ld_family:
                assert isinstance(model, LDPI_DeepONetND)
                active_buffer = build_doob_girsanov_tube_buffer_nd(
                    model, domain, rng, device, n_params=64, trajs_per_param=10, n_steps=50
                )
            elif mode == "donis":
                assert isinstance(model, VanillaBKE_PIDeepONetND)
                active_buffer = build_donis_importance_buffer_nd(
                    model, domain, rng, device, n_cand_params=64, pts_per_param=40
                )
            elif mode == "fipinns":
                assert isinstance(model, VanillaBKE_PIDeepONetND)
                active_buffer = build_fipinns_importance_buffer_nd(
                    model, domain, rng, device, n_cand_params=64, pts_per_param=40
                )

        optimizer.zero_grad(set_to_none=True)
        if active_buffer is not None and epoch > w_ep:
            frac = tube_fraction if is_ld_family else 0.70
            xi_pde, x_pde, t_pde, xi_u, pde_idx = sample_from_active_mixture_nd(
                active_buffer, batch_params, pts_per_param, frac, domain, rng, device,
                equilibrium_anchor=(is_ld_family and mode != "ld_100tube"),
                trust_jitter=False,
            )
        elif is_ld_family and use_gated and mode in ("ld", "ld_single_head"):
            xi_pde, x_pde, t_pde, xi_u, pde_idx = sample_true_uniform_nd_indexed(
                batch_params, pts_per_param, domain, rng, device
            )
        else:
            xi_pde, x_pde, t_pde, xi_u, pde_idx = sample_uniform_nd_stratified_indexed(
                batch_params, pts_per_param, domain, rng, device
            )

        xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)

        if is_ld_family:
            assert isinstance(model, LDPI_DeepONetND)
            bc_batch = sample_boundary_points_nd(batch_params * 4, domain, rng, device) if not hard_bc else None
            loss, stats = compute_hjb_loss_nd(
                model, xi_pde, x_pde, t_pde, xi_ic, x_ic, v_ic,
                domain=domain, lambda_ic=lambda_ic, trace_mode=trace_mode, n_probes=n_probes,
                xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
                bc_batch=bc_batch, lambda_bc=25.0,
            )
        elif mode == "power_bke":
            assert isinstance(model, VanillaBKE_PIDeepONetND)
            bc_batch = sample_boundary_points_nd(batch_params * 4, domain, rng, device)
            loss, stats = _compute_power_bke_loss_nd(
                model, xi_pde, x_pde, t_pde, xi_ic, x_ic, pf_ic, bc_batch,
                domain=domain, gamma=1.0 / 3.0, lambda_ic=lambda_ic, lambda_bc=10.0,
                xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
            )
        else:
            assert isinstance(model, VanillaBKE_PIDeepONetND)
            bc_batch = sample_boundary_points_nd(batch_params * 4, domain, rng, device)
            loss, stats = compute_bke_loss_nd(
                model, xi_pde, x_pde, t_pde, xi_ic, x_ic, pf_ic, bc_batch,
                domain=domain, lambda_ic=lambda_ic, lambda_bc=10.0, trace_mode="stde", n_probes=n_probes,
                xi_unique=xi_u, pde_idx=pde_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if is_ld_family:
            if epoch <= w_ep and ema_p1 is not None and epoch >= max(1, w_ep // 2):
                ema_p1.update(model)
            elif epoch > w_ep and ema_p2 is not None and epoch >= w_ep + max(1, p2_ep // 2):
                ema_p2.update(model)

        if epoch == w_ep and save_warmup_ckpt is not None:
            torch.save(ema_p1.state_dict_for(model) if ema_p1 is not None else model.state_dict(), save_warmup_ckpt)

        if epoch == 1 or epoch % 250 == 0 or epoch == tot_ep:
            el = time.perf_counter() - t_start
            logger.info(
                "[%s d=%d] ep %d/%d | total=%.3e pde=%.3e | %.1fs",
                ckpt_name.upper(), domain.d, epoch, tot_ep, stats["loss_total"], stats["loss_pde"], el,
            )
            history.append({"epoch": float(epoch), "elapsed_s": el, **stats})

    if is_ld_family and ema_p2 is not None:
        ema_p2.copy_to(model)
    train_s = time.perf_counter() - t_start
    n_trained_eps = max(1, tot_ep - start_epoch + 1)
    torch.save(model.state_dict(), ckpt_dir / f"{ckpt_name}.pt")
    return {
        "train_time_s": train_s,
        "sec_per_epoch": train_s / float(n_trained_eps),
        "n_epochs_run": n_trained_eps,
        "history": history,
    }


def _rare_xis_for_dim(d: int) -> list[tuple[float, float, float, float]]:
    """8 canonical multi-saddle rare-event cases (4 near-symmetric, 4 asymmetric) in [1e-6, 1e-4]."""
    return [
        # Symmetric / near-symmetric delta in [0.0, 0.04]: ~50/50 split between +b_th and -b_th
        (0.32, 0.00, 0.056, 1.12),
        (0.38, 0.00, 0.060, 1.14),
        (0.35, 0.02, 0.062, 1.13),
        (0.42, 0.03, 0.058, 1.10),
        # Asymmetric delta in [0.12, 0.22]: positive channel dominates (> 80%)
        (0.35, 0.14, 0.058, 1.12),
        (0.40, 0.18, 0.060, 1.14),
        (0.30, 0.20, 0.056, 1.11),
        (0.45, 0.22, 0.062, 1.13),
    ]


def build_or_load_reference_cache(cfg: dict[str, Any], results_dir: Path) -> dict[str, np.ndarray]:
    """Generate (incrementally) and cache deterministic unbiased SuS/AMS/CMC references across dims."""
    cache_path = results_dir / "m4_ref_cache.npz"
    out: dict[str, np.ndarray] = {}
    if cache_path.exists():
        logger.info("Loading existing reference cache from %s", cache_path)
        out = dict(np.load(cache_path, allow_pickle=False))

    eval_dims = [int(x) for x in cfg["problem"]["d_eval_dims"]]
    seed = int(cfg["seed"])
    ev = cfg["evaluation"]
    n_sus = int(ev["sus_samples_per_level"])
    n_sus_tail = int(ev.get("sus_tail_refinement_samples", 10000))
    p0_sus = float(ev["sus_p0"])
    n_ams = int(ev["ams_particles"])
    dt = float(ev["dt_reference"])

    missing_dims = [d for d in eval_dims if f"d{d}_q_pf" not in out]
    cur_tail_n = int(out["tail_refined_n"]) if "tail_refined_n" in out else 0
    if not missing_dims and "cmc_vals" in out and cur_tail_n >= n_sus_tail:
        return out

    t_all0 = time.perf_counter()

    for d in missing_dims:
        dom = _domain_from_cfg(cfg, d=d)
        rng = np.random.default_rng(seed + 4000 + d * 100)
        inv_sqd = 1.0 / math.sqrt(d)

        n_xis = 20 if d == 8 else (10 if d <= 10 else 8)
        n_sus_q = n_sus if d <= 10 else min(n_sus, 1200)
        n_ams_d = n_ams if d <= 10 else min(n_ams, 1000)
        xi_list = sample_parameters_nd(n_xis, dom, rng, canonical_prob=0.15)
        probe_specs = [
            (0.0, 2.50),
            (0.0, 1.65),
            (0.42, 2.10),
            (-0.44, 2.25),
        ]

        q_xi, q_x0, q_t, q_pf, q_se, q_sus_time = [], [], [], [], [], []
        fpft_xis, fpft_ts, fpft_pdfs = [], [], []
        t_fpft_grid = np.linspace(dom.t_min, dom.t_max, 64, dtype=np.float64)

        for i_xi, xi_vec in enumerate(xi_list):
            b_th = float(xi_vec[3])
            for frac_s, tq in probe_specs:
                x0 = np.full(d, (frac_s * b_th) * inv_sqd, dtype=np.float64)
                want_fpft = (d == 8 and frac_s == 0.0 and abs(tq - 2.50) < 1e-6 and len(fpft_xis) < 10)
                t0 = time.perf_counter()
                sus = subset_simulation_nd(
                    x0, tq, xi_vec, n_per_level=n_sus_q, p0=p0_sus, dt=dt, domain=dom,
                    seed=seed + 5000 + d * 100 + i_xi * 7 + int(round(tq * 10)),
                    t_fpft_grid=(t_fpft_grid if want_fpft else None),
                )
                dt_sus = time.perf_counter() - t0
                pf_val = float(sus["pf_sus"])
                se_val = float(sus["se_sus"])
                if 1e-6 <= pf_val <= 1.0:
                    if pf_val <= 2e-4 and n_sus_tail > n_sus_q:
                        t_ref0 = time.perf_counter()
                        sus_ref = subset_simulation_nd(
                            x0, tq, xi_vec, n_per_level=n_sus_tail, p0=p0_sus, dt=dt, domain=dom,
                            seed=seed + 9000 + d * 100 + len(q_pf),
                        )
                        dt_sus += time.perf_counter() - t_ref0
                        pf_val = float(sus_ref["pf_sus"])
                        se_val = float(sus_ref["se_sus"])
                    q_xi.append(xi_vec)
                    q_x0.append(x0.astype(np.float32))
                    q_t.append(tq)
                    q_pf.append(pf_val)
                    q_se.append(se_val)
                    q_sus_time.append(dt_sus)
                if want_fpft and "fpft_pdf" in sus and float(np.trapezoid(sus["fpft_pdf"], t_fpft_grid)) > 1e-6:
                    fpft_xis.append(xi_vec)
                    fpft_ts.append(t_fpft_grid)
                    fpft_pdfs.append(sus["fpft_pdf"])

        out[f"d{d}_q_xi"] = np.asarray(q_xi, dtype=np.float32)
        out[f"d{d}_q_x0"] = np.asarray(q_x0, dtype=np.float32)
        out[f"d{d}_q_t"] = np.asarray(q_t, dtype=np.float32)
        out[f"d{d}_q_pf"] = np.asarray(q_pf, dtype=np.float64)
        out[f"d{d}_q_se"] = np.asarray(q_se, dtype=np.float64)
        out[f"d{d}_q_sus_time"] = np.asarray(q_sus_time, dtype=np.float64)
        if fpft_xis:
            out["d8_fpft_xi"] = np.asarray(fpft_xis, dtype=np.float32)
            out["d8_fpft_t"] = np.asarray(fpft_ts[0], dtype=np.float64)
            out["d8_fpft_pdfs"] = np.asarray(fpft_pdfs, dtype=np.float64)

        # Rare-event multi-saddle certification cases (SuS + AMS)
        r_xis = _rare_xis_for_dim(d) if d == 8 else _rare_xis_for_dim(d)[:4]
        n_sus_rare = max(n_sus, 5000) if d >= 20 else n_sus
        n_ams_rare = max(n_ams, 2500) if d >= 20 else n_ams
        r_pf_sus, r_se_sus, r_pos_sus, r_t_sus, r_roll_sus = [], [], [], [], []
        r_pf_ams, r_pos_ams, r_t_ams, r_roll_ams = [], [], [], []
        x_orig = np.zeros(d, dtype=np.float64)
        for idx_r, rxi in enumerate(r_xis):
            t0 = time.perf_counter()
            s_r = subset_simulation_nd(
                x_orig, dom.t_max, rxi, n_per_level=n_sus_rare, p0=p0_sus, dt=dt, domain=dom,
                seed=seed + 7000 + d * 50 + idx_r,
            )
            r_t_sus.append(time.perf_counter() - t0)
            r_pf_sus.append(float(s_r["pf_sus"]))
            r_se_sus.append(float(s_r["se_sus"]))
            r_pos_sus.append(float(s_r["pos_exit_frac"]))
            r_roll_sus.append(int(s_r["total_rollouts"]))

            t1 = time.perf_counter()
            a_r = ams_nd(
                x_orig, dom.t_max, rxi, n_particles=n_ams_rare, discard_frac=0.15, dt=dt, domain=dom,
                seed=seed + 8000 + d * 50 + idx_r,
            )
            r_t_ams.append(time.perf_counter() - t1)
            r_pf_ams.append(float(a_r["pf_ams"]))
            r_pos_ams.append(float(a_r["pos_exit_frac"]))
            r_roll_ams.append(int(a_r["total_rollouts"]))

        out[f"d{d}_r_xis"] = np.asarray(r_xis, dtype=np.float32)
        out[f"d{d}_r_pf_sus"] = np.asarray(r_pf_sus, dtype=np.float64)
        out[f"d{d}_r_se_sus"] = np.asarray(r_se_sus, dtype=np.float64)
        out[f"d{d}_r_pos_sus"] = np.asarray(r_pos_sus, dtype=np.float64)
        out[f"d{d}_r_t_sus"] = np.asarray(r_t_sus, dtype=np.float64)
        out[f"d{d}_r_roll_sus"] = np.asarray(r_roll_sus, dtype=np.int64)
        out[f"d{d}_r_pf_ams"] = np.asarray(r_pf_ams, dtype=np.float64)
        out[f"d{d}_r_pos_ams"] = np.asarray(r_pos_ams, dtype=np.float64)
        out[f"d{d}_r_t_ams"] = np.asarray(r_t_ams, dtype=np.float64)
        out[f"d{d}_r_roll_ams"] = np.asarray(r_roll_ams, dtype=np.int64)
        logger.info("Built reference cache d=%d (%d probes, %d rare cases)", d, len(q_pf), len(r_xis))

    # 150,000-path Crude MC spot-check on canonical d=8 rare case (idx=2: Pf ~ 3e-5)
    if "cmc_vals" not in out:
        dom8 = _domain_from_cfg(cfg, d=8)
        xi_cmc = _rare_xis_for_dim(8)[2]
        t0 = time.perf_counter()
        cmc = crude_mc_nd(np.zeros(8), dom8.t_max, xi_cmc, n_samples=150000, dt=dt, domain=dom8, seed=seed + 999)
        out["cmc_xi"] = np.asarray(xi_cmc, dtype=np.float32)
        out["cmc_vals"] = np.asarray(
            [cmc["pf_mc"], cmc["se_mc"], cmc["pos_exit_frac"], float(cmc["n_samples"]), time.perf_counter() - t0],
            dtype=np.float64,
        )
    if int(out.get("tail_refined_n", np.array(0))) < n_sus_tail:
        for d in eval_dims:
            dom = _domain_from_cfg(cfg, d=d)
            q_pf_arr = out[f"d{d}_q_pf"].copy()
            q_se_arr = out[f"d{d}_q_se"].copy()
            q_t_sus_arr = out[f"d{d}_q_sus_time"].copy()
            q_x0_arr = out[f"d{d}_q_x0"]
            q_t_arr = out[f"d{d}_q_t"]
            q_xi_arr = out[f"d{d}_q_xi"]
            tail_idxs = [idx_q for idx_q in range(len(q_pf_arr)) if q_pf_arr[idx_q] <= 2e-4]
            for idx_q in tail_idxs:
                t_r0 = time.perf_counter()
                s_ref = subset_simulation_nd(
                    q_x0_arr[idx_q].astype(np.float64),
                    float(q_t_arr[idx_q]),
                    tuple(float(v) for v in q_xi_arr[idx_q]),
                    n_per_level=n_sus_tail,
                    p0=p0_sus,
                    dt=dt,
                    domain=dom,
                    seed=seed + 9000 + d * 100 + idx_q,
                )
                q_pf_arr[idx_q] = float(s_ref["pf_sus"])
                q_se_arr[idx_q] = float(s_ref["se_sus"])
                q_t_sus_arr[idx_q] = float(q_t_sus_arr[idx_q] + (time.perf_counter() - t_r0))
            out[f"d{d}_q_pf"] = q_pf_arr
            out[f"d{d}_q_se"] = q_se_arr
            out[f"d{d}_q_sus_time"] = q_t_sus_arr
            logger.info("Refined %d rare-tail SuS queries (n=%d) for d=%d", len(tail_idxs), n_sus_tail, d)
        out["tail_refined_n"] = np.asarray(n_sus_tail, dtype=np.int64)

    np.savez(cache_path, **out)
    logger.info("Saved %s in %.1fs", cache_path, time.perf_counter() - t_all0)
    return out


def measure_runtime_scaling(cfg: dict[str, Any], device: torch.device) -> list[dict[str, Any]]:
    """Measure ms/step & sec/epoch across d in {2, 4, 8, 10} for Autograd, Exact Jet, and STDE."""
    dims = [int(x) for x in cfg["problem"]["d_scaling_list"]]
    n_pts = int(cfg["training"]["collocation_points"])
    b_params = int(cfg["training"]["batch_size_params"])
    pts_p = max(1, n_pts // b_params)
    n_ic = max(b_params, n_pts // 2)
    rng = np.random.default_rng(int(cfg["seed"]) + 123)

    m_cfg = cfg["model"]
    use_gated = bool(m_cfg.get("use_gated_mlp", False))
    use_pirate = bool(m_cfg.get("use_pirate_trunk", False))
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
    pirate_b_dims = list(m_cfg.get("pirate_branch_hidden_dims", [84, 84, 84]))
    pirate_w = int(m_cfg.get("pirate_trunk_width", 76))
    pirate_rff_sigma = float(m_cfg.get("pirate_rff_sigma", 1.0))
    n_heads = int(m_cfg.get("n_heads", 1))
    rows: list[dict[str, Any]] = []
    for d in dims:
        dom = _domain_from_cfg(cfg, d=d)
        net = LDPI_DeepONetND(
            domain=dom,
            branch_hidden_dims=pirate_b_dims if use_pirate else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
            trunk_hidden_dims=[pirate_w, pirate_w] if use_pirate else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            use_gated_mlp=use_gated,
            n_heads=n_heads,
            use_pirate_trunk=use_pirate,
            pirate_rff_sigma=pirate_rff_sigma,
        ).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1.5e-3)
        ic_pool = build_ic_pool_nd(dom, rng, device, n_pool_params=32, pts_per_param=16)
        xi, x, t, xi_u, p_idx = sample_uniform_nd_stratified_indexed(b_params, pts_p, dom, rng, device)
        xi_ic, x_ic, _, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_nd(ic_pool, n_ic, rng, device)

        def _time_mode(tag: str, k_probes: int, use_autograd: bool = False) -> float:
            def _autograd_full_loss() -> torch.Tensor:
                from src.losses_nd import _dimensionless_hjb_weight_nd
                b_p = net.branch(normalize_params_nd(xi_u))[p_idx]
                b_ic = net.branch(normalize_params_nd(xi_ic_u))[ic_idx]
                v_hat, gv, vt, tr = net.forward_autograd_exact_jet(b_p, xi, x, t)
                f_d = drift_nd_torch(x, xi, domain=dom)
                sig = net.sigma_mat.to(device=x.device, dtype=x.dtype)
                sg = torch.matmul(gv, sig)
                adv_minus_t = -vt + torch.sum(f_d * gv, dim=-1, keepdim=True) - 0.5 * torch.sum(sg * sg, dim=-1, keepdim=True)
                eps_safe = torch.clamp(xi[:, 2:3], min=1e-4)
                res = adv_minus_t + 0.5 * xi[:, 2:3] * tr
                w_t = torch.sqrt(torch.clamp((t - dom.t_min) / (0.55 * (dom.t_max - dom.t_min)), min=0.04, max=1.0))
                w_det_sq = _dimensionless_hjb_weight_nd(v_hat, vt, adv_minus_t, eps_safe, t, w_t)
                loss_pde = torch.mean(w_det_sq * (res / eps_safe).pow(2))
                t_ic = torch.full((len(x_ic), 1), float(dom.t_min), dtype=x_ic.dtype, device=x_ic.device)
                v_pred_ic = net.forward_with_branch(b_ic, xi_ic, x_ic, t_ic)
                eps_ic = torch.clamp(xi_ic[:, 2:3], min=1e-4)
                act_ic = v_ic / eps_ic
                w_valid_ic = 1.0 / (1.0 + torch.relu(act_ic - 10.0).pow(2) / 16.0)
                w_ic = torch.sqrt(w_valid_ic) / (eps_ic + v_ic)
                loss_ic = torch.mean((w_ic * (v_pred_ic - v_ic)) ** 2)
                return loss_pde + 10.0 * loss_ic

            # 2 warm-up steps
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                if use_autograd:
                    loss = _autograd_full_loss()
                else:
                    loss, _ = compute_hjb_loss_nd(
                        net, xi, x, t, xi_ic, x_ic, v_ic, domain=dom, trace_mode=tag, n_probes=k_probes,
                        xi_unique=xi_u, pde_idx=p_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
                    )
                loss.backward()
                opt.step()

            n_rep = 3 if (use_autograd and d >= 20) else (8 if (use_autograd and d >= 8) else 12)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                opt.zero_grad(set_to_none=True)
                if use_autograd:
                    loss = _autograd_full_loss()
                else:
                    loss, _ = compute_hjb_loss_nd(
                        net, xi, x, t, xi_ic, x_ic, v_ic, domain=dom, trace_mode=tag, n_probes=k_probes,
                        xi_unique=xi_u, pde_idx=p_idx, xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
                    )
                loss.backward()
                opt.step()
            return (time.perf_counter() - t0) * 1000.0 / n_rep

        row = {
            "d": d,
            "autograd_exact_ms": _time_mode("autograd", d, use_autograd=True),
            "analytical_exact_ms": _time_mode("exact", d, use_autograd=False),
            "stde_k1_ms": _time_mode("stde", 1, use_autograd=False),
            "stde_k4_ms": _time_mode("stde", 4, use_autograd=False),
            "stde_k8_ms": _time_mode("stde", 8, use_autograd=False),
        }
        logger.info(
            "Scaling d=%2d | autograd=%.1fms analytical_exact=%.1fms stde_k1=%.1fms stde_k4=%.1fms stde_k8=%.1fms",
            d, row["autograd_exact_ms"], row["analytical_exact_ms"], row["stde_k1_ms"], row["stde_k4_ms"], row["stde_k8_ms"],
        )
        rows.append(row)
    return rows


def _load_nd_model(
    ckpt_path: Path,
    domain: CoupledChainDomain,
    cfg: dict[str, Any],
    device: torch.device,
    kind: str = "ld",
    hard_bc: bool = True,
    n_heads_override: int | None = None,
) -> torch.nn.Module:
    m_cfg = cfg["model"]
    use_gated = bool(m_cfg.get("use_gated_mlp", False))
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
    pirate_b_dims = list(m_cfg.get("pirate_branch_hidden_dims", [84, 84, 84]))
    pirate_w = int(m_cfg.get("pirate_trunk_width", 76))
    pirate_n_lin = int(m_cfg.get("pirate_n_lin", 44))
    pirate_rff_sigma = float(m_cfg.get("pirate_rff_sigma", 1.0))
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    has_rff = "trunk.b_ff" in state
    n_lin_st = int(state["trunk.lin_0.bias"].shape[0]) if "trunk.lin_0.bias" in state else (0 if has_rff else pirate_n_lin)
    n_heads = int(n_heads_override if n_heads_override is not None else m_cfg.get("n_heads", 1))
    if kind == "ld" and n_heads_override is None:
        b_key = "branch.lin_out.bias" if "branch.lin_out.bias" in state else "branch.linears.3.bias"
        if b_key in state:
            b_dim = int(state[b_key].shape[0])
            r_dim = int(m_cfg["latent_dim_r"])
            w_trunk = pirate_w if has_rff else (int(gated_dims[0]) if use_gated else 0)
            rem = b_dim - r_dim - 2 * w_trunk
            n_heads = 1 if rem <= 1 else max(1, rem // 2)
    if kind == "ld":
        m: torch.nn.Module = LDPI_DeepONetND(
            domain=domain,
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=pirate_b_dims if has_rff else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
            trunk_hidden_dims=[pirate_w, pirate_w] if has_rff else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
            hard_boundary_ansatz=hard_bc,
            use_gated_mlp=use_gated,
            n_heads=n_heads,
            use_pirate_trunk=has_rff,
            pirate_rff_sigma=pirate_rff_sigma,
            pirate_n_lin=n_lin_st,
        ).to(device)
    elif kind == "mv_deeponet":
        m = MV_DeepONet("b4", domain, hidden_dims=gated_dims).to(device)
    elif kind == "rba_bke":
        m = RBAModMLP_BKE("b4", domain, hidden_dims=gated_dims).to(device)
    elif kind == "piratenet_bke":
        m = PirateNet_BKE("b4", domain).to(device)
    elif kind == "piratenet_hjb":
        m = PirateNet_HJB("b4", domain).to(device)
    elif kind == "piratenet_hjb_hardbc":
        m = PirateNet_HJB_HardBC("b4", domain).to(device)
    elif kind == "score_logpde":
        m = Score_LogPDE("b4", domain, hidden_dims=gated_dims).to(device)
    elif kind == "score_logpde_hardbc":
        m = Score_LogPDE_HardBC("b4", domain, hidden_dims=gated_dims).to(device)
    elif kind == "deepokan_hjb":
        m = DeepOKAN_HJB_HardBC("b4", domain).to(device)
    elif kind in ("hjb_donis", "ce_hjb"):
        m = LogHJB_DONIS("b4", domain, hidden_dims=gated_dims).to(device)
    elif kind == "amortized_soc":
        m = Amortized_VarGradSOC_ND(domain, hidden_dims=gated_dims).to(device)
    else:
        m = VanillaBKE_PIDeepONetND(
            domain=domain,
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=list(m_cfg["branch_hidden_dims"]),
            trunk_hidden_dims=list(m_cfg["trunk_hidden_dims"]),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
        ).to(device)
    m.load_state_dict(state)
    m.eval()
    return m


def _eval_dim_models(
    d: int,
    ref_cache: dict[str, np.ndarray],
    cfg: dict[str, Any],
    ckpt_dir: Path,
    device: torch.device,
    model_specs: list[tuple[str, str, str, bool, float | None]],
) -> dict[str, Any]:
    """Evaluate list of (key, ckpt_stem, kind, hard_bc, power_gamma) on reference probes of dim d."""
    dom = _domain_from_cfg(cfg, d=d)
    xi_q = torch.tensor(ref_cache[f"d{d}_q_xi"], dtype=torch.float32, device=device)
    x0_q = torch.tensor(ref_cache[f"d{d}_q_x0"], dtype=torch.float32, device=device)
    t_q = torch.tensor(ref_cache[f"d{d}_q_t"][:, None], dtype=torch.float32, device=device)
    pf_true = ref_cache[f"d{d}_q_pf"]

    rng_bc = np.random.default_rng(int(cfg["seed"]) + 6000 + d)
    xi_bc, x_bc, t_bc = sample_boundary_points_nd(256, dom, rng_bc, device)

    results: dict[str, Any] = {}
    preds_map: dict[str, np.ndarray] = {}

    for key, stem, kind, hard_bc, gamma in model_specs:
        cpath = ckpt_dir / f"{stem}.pt"
        if not cpath.exists():
            continue
        nh_over = 1 if key == "ld_single_head" else None
        mod = _load_nd_model(cpath, dom, cfg, device, kind=kind, hard_bc=hard_bc, n_heads_override=nh_over)
        t0 = time.perf_counter()
        with torch.no_grad():
            if gamma is not None:
                p_hat = torch.clamp(mod.predict_pf(xi_q, x0_q, t_q), min=0.0, max=1.0).pow(1.0 / gamma)
            else:
                p_hat = mod.predict_pf(xi_q, x0_q, t_q)
            p_np = p_hat.squeeze(-1).cpu().numpy()
        lat_ms = (time.perf_counter() - t0) * 1000.0 / float(len(pf_true))
        preds_map[key] = p_np

        met = compute_tail_metrics(p_np, pf_true)
        met["latency_ms_per_query"] = lat_ms

        with torch.no_grad():
            if gamma is not None:
                pf_bc = torch.clamp(mod.predict_pf(xi_bc, x_bc, t_bc), min=0.0, max=1.0).pow(1.0 / gamma)
            else:
                pf_bc = mod.predict_pf(xi_bc, x_bc, t_bc)
            met["bc_err"] = float(torch.mean(torch.abs(pf_bc - 1.0)).item())

        # FPFT density check on d=8 nominal configs
        if d == 8 and "d8_fpft_xi" in ref_cache:
            f_xis = ref_cache["d8_fpft_xi"]
            t_eval = ref_cache["d8_fpft_t"]
            pdfs_true = ref_cache["d8_fpft_pdfs"]
            w1_list, ks_list, valid_cnt = [], [], 0
            x_zero = torch.zeros((len(t_eval), 8), dtype=torch.float32, device=device)
            t_ev_th = torch.tensor(t_eval[:, None], dtype=torch.float32, device=device)
            for idx_f, fx in enumerate(f_xis):
                xi_fp = torch.tensor(np.repeat(fx[None, :], len(t_eval), axis=0), dtype=torch.float32, device=device)
                with torch.no_grad():
                    if gamma is not None:
                        q_v = torch.clamp(mod.predict_pf(xi_fp, x_zero, t_ev_th), min=1e-4, max=1.0)
                        qt = mod.predict_fpft_pdf(xi_fp, x_zero, t_ev_th)
                        p_pdf = ((1.0 / gamma) * q_v.pow((1.0 / gamma) - 1.0) * qt).squeeze(-1).cpu().numpy()
                    else:
                        p_pdf = mod.predict_fpft_pdf(xi_fp, x_zero, t_ev_th).squeeze(-1).cpu().numpy()
                fmet = compute_fpft_metrics(t_eval, p_pdf, pdfs_true[idx_f])
                if np.isnan(fmet["w1"]):
                    w1_list.append(dom.t_max - dom.t_min)
                    ks_list.append(1.0)
                else:
                    valid_cnt += 1
                    w1_list.append(fmet["w1"])
                    ks_list.append(fmet["ks"])
            met["fpft_w1_mean"] = float(np.mean(w1_list))
            met["fpft_ks_mean"] = float(np.mean(ks_list))
            met["fpft_valid_count"] = valid_cnt
            met["fpft_total_count"] = len(f_xis)

        results[key] = met

    return {"metrics": results, "preds": preds_map, "pf_true": pf_true}


def _certify_rare_is_cases(
    d: int,
    ld_model: LDPI_DeepONetND,
    ref_cache: dict[str, np.ndarray],
    dom: CoupledChainDomain,
    n_is: int,
    dt: float,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run Girsanov IS across cached SuS & AMS rare-event multi-saddle test cases."""
    r_xis = ref_cache[f"d{d}_r_xis"]
    r_pf_sus = ref_cache[f"d{d}_r_pf_sus"]
    r_se_sus = ref_cache[f"d{d}_r_se_sus"]
    r_pos_sus = ref_cache[f"d{d}_r_pos_sus"]
    r_t_sus = ref_cache[f"d{d}_r_t_sus"]
    r_pf_ams = ref_cache[f"d{d}_r_pf_ams"]
    r_pos_ams = ref_cache[f"d{d}_r_pos_ams"]
    r_t_ams = ref_cache[f"d{d}_r_t_ams"]

    x0 = np.zeros(d, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for i, rxi in enumerate(r_xis):
        xi_th = torch.tensor([rxi.tolist()], dtype=torch.float32, device=device)
        x_th = torch.zeros((1, d), dtype=torch.float32, device=device)
        t_th = torch.tensor([[dom.t_max]], dtype=torch.float32, device=device)
        with torch.no_grad():
            pf_surr = float(ld_model.predict_pf(xi_th, x_th, t_th).item())

        grad_fn = ld_model.make_grad_fn(rxi, device)
        t0 = time.perf_counter()
        is_r = girsanov_is_nd(x0, dom.t_max, rxi, grad_fn, n_samples=n_is, dt=dt, domain=dom, seed=seed + i)
        t_is = time.perf_counter() - t0
        pf_ref = float(is_r["pf_is"])
        var_cmc = pf_ref * (1.0 - pf_ref)
        vrf = float(var_cmc / max(float(is_r["var_is"]), 1e-30))

        rows.append({
            "xi": [float(v) for v in rxi],
            "pf_ld_surrogate": pf_surr,
            "pf_sus": float(r_pf_sus[i]),
            "se_sus": float(r_se_sus[i]),
            "pos_exit_frac_sus": float(r_pos_sus[i]),
            "sus_time_s": float(r_t_sus[i]),
            "pf_ams": float(r_pf_ams[i]),
            "pos_exit_frac_ams": float(r_pos_ams[i]),
            "ams_time_s": float(r_t_ams[i]),
            "pf_is": pf_ref,
            "se_is": float(is_r["se_is"]),
            "vrf": vrf,
            "ess_pct": float(is_r["ess_pct"]),
            "hit_rate_tilted": float(is_r["hit_rate_tilted"]),
            "pos_exit_frac_is": float(is_r["pos_exit_frac"]),
            "is_time_s": t_is,
            "_running_mean": is_r["running_mean"],
            "_running_se": is_r["running_se"],
        })
    return rows


def run_all_evaluation(
    cfg: dict[str, Any],
    ckpt_dir: Path,
    results_dir: Path,
    train_meta: dict[str, Any],
    ref_dir: Path | None = None,
    skip_scaling: bool = False,
) -> None:
    """Evaluate all d=8 models, ablations, Single-Query SOC, d=4/10/20/50 generalization, and scaling."""
    device = resolve_device(str(cfg["device"]))
    seed = int(cfg["seed"])
    ref_cache = build_or_load_reference_cache(cfg, ref_dir or results_dir)
    n_is = int(cfg["evaluation"]["is_verification_samples"])
    dt = float(cfg["evaluation"]["dt_reference"])

    dom8 = _domain_from_cfg(cfg, d=8)
    specs_d8 = [
        ("vanilla_bke", "d8_vanilla", "bke", False, None),
        ("fipinns_bke", "d8_fipinns", "bke", False, None),
        ("donis_bke", "d8_donis", "bke", False, None),
        ("power_bke", "d8_power_bke", "bke", False, 1.0 / 3.0),
        ("mv_deeponet", "d8_mv_deeponet", "mv_deeponet", True, None),
        ("rba_bke", "d8_rba_bke", "rba_bke", False, None),
        ("piratenet_bke", "d8_piratenet_bke", "piratenet_bke", False, None),
        ("piratenet_hjb", "d8_piratenet_hjb", "piratenet_hjb", False, None),
        ("piratenet_hjb_hardbc", "d8_piratenet_hjb_hardbc", "piratenet_hjb_hardbc", True, None),
        ("score_logpde", "d8_score_logpde", "score_logpde", False, None),
        ("score_logpde_hardbc", "d8_score_logpde_hardbc", "score_logpde_hardbc", True, None),
        ("deepokan_hjb", "d8_deepokan_hjb", "deepokan_hjb", True, None),
        ("hjb_donis", "d8_hjb_donis", "hjb_donis", False, None),
        ("ce_hjb", "d8_ce_hjb", "ce_hjb", False, None),
        ("amortized_soc", "d8_amortized_soc", "amortized_soc", True, None),
        ("ld_softbc", "d8_ld_softbc", "ld", False, None),
        ("ld_varadhan", "d8_ld_varadhan", "ld", True, None),
        ("ld_100tube", "d8_ld_100tube", "ld", True, None),
        ("ld_stde_k1", "d8_ld_stde_k1", "ld", True, None),
        ("ld_exact", "d8_ld_exact", "ld", True, None),
        ("ld_single_head", "d8_ld_single_head", "ld", True, None),
        ("ld_warmup", "d8_ld_warmup", "ld", True, None),
        ("ld_full", "d8_ld_full", "ld", True, None),
    ]
    ev8 = _eval_dim_models(8, ref_cache, cfg, ckpt_dir, device, specs_d8)

    # Certified 8D Girsanov IS for LD-Full & 100%-Tube channel comparison
    ld_full_8 = _load_nd_model(ckpt_dir / "d8_ld_full.pt", dom8, cfg, device, kind="ld", hard_bc=True)
    assert isinstance(ld_full_8, LDPI_DeepONetND)
    is_cases_d8_raw = _certify_rare_is_cases(8, ld_full_8, ref_cache, dom8, n_is, dt, seed + 100, device)

    ld_100_path = ckpt_dir / "d8_ld_100tube.pt"
    if ld_100_path.exists():
        ld_100_8 = _load_nd_model(ld_100_path, dom8, cfg, device, kind="ld", hard_bc=True)
        assert isinstance(ld_100_8, LDPI_DeepONetND)
        is_cases_100 = _certify_rare_is_cases(8, ld_100_8, ref_cache, dom8, 300, dt, seed + 300, device)
        ev8["metrics"]["ld_100tube"]["ess_mean_pct"] = float(np.mean([c["ess_pct"] for c in is_cases_100]))
        ev8["metrics"]["ld_100tube"]["channel_mae_vs_sus"] = float(
            np.mean([abs(c["pos_exit_frac_is"] - c["pos_exit_frac_sus"]) for c in is_cases_100 if not np.isnan(c["pos_exit_frac_is"])])
        )
    else:
        is_cases_100 = []
    ev8["metrics"]["ld_full"]["ess_mean_pct"] = float(np.mean([c["ess_pct"] for c in is_cases_d8_raw]))
    ev8["metrics"]["ld_full"]["channel_mae_vs_sus"] = float(
        np.mean([abs(c["pos_exit_frac_is"] - c["pos_exit_frac_sus"]) for c in is_cases_d8_raw if not np.isnan(c["pos_exit_frac_is"])])
    )

    # Multi-dimension d in {4, 10, 20, 50} evaluations + IS
    dim_summaries: dict[str, Any] = {}
    extra_dims = [int(d_val) for d_val in cfg["problem"]["d_eval_dims"] if int(d_val) != 8]
    for d_sub in extra_dims:
        if not (ckpt_dir / f"d{d_sub}_ld_full.pt").exists():
            continue
        dom_s = _domain_from_cfg(cfg, d=d_sub)
        ev_s = _eval_dim_models(
            d_sub, ref_cache, cfg, ckpt_dir, device,
            [
                ("vanilla_bke", f"d{d_sub}_vanilla", "bke", False, None),
                ("mv_deeponet", f"d{d_sub}_mv_deeponet", "mv_deeponet", True, None),
                ("piratenet_bke", f"d{d_sub}_piratenet_bke", "piratenet_bke", False, None),
                ("piratenet_hjb", f"d{d_sub}_piratenet_hjb", "piratenet_hjb", False, None),
                ("piratenet_hjb_hardbc", f"d{d_sub}_piratenet_hjb_hardbc", "piratenet_hjb_hardbc", True, None),
                ("score_logpde", f"d{d_sub}_score_logpde", "score_logpde", False, None),
                ("score_logpde_hardbc", f"d{d_sub}_score_logpde_hardbc", "score_logpde_hardbc", True, None),
                ("deepokan_hjb", f"d{d_sub}_deepokan_hjb", "deepokan_hjb", True, None),
                ("hjb_donis", f"d{d_sub}_hjb_donis", "hjb_donis", False, None),
                ("ce_hjb", f"d{d_sub}_ce_hjb", "ce_hjb", False, None),
                ("ld_full", f"d{d_sub}_ld_full", "ld", True, None),
            ],
        )
        ld_s = _load_nd_model(ckpt_dir / f"d{d_sub}_ld_full.pt", dom_s, cfg, device, kind="ld", hard_bc=True)
        assert isinstance(ld_s, LDPI_DeepONetND)
        is_s = _certify_rare_is_cases(d_sub, ld_s, ref_cache, dom_s, n_is, dt, seed + d_sub * 100, device)
        dim_summaries[f"d{d_sub}"] = {
            "tail_summary": ev_s["metrics"],
            "vrf_median": float(np.median([c["vrf"] for c in is_s])),
            "ess_mean_pct": float(np.mean([c["ess_pct"] for c in is_s])),
            "rare_is_cases": [{k: v for k, v in c.items() if not k.startswith("_")} for c in is_s],
            "pf_true": ev_s["pf_true"],
            "preds": ev_s["preds"],
        }

    # Single-Query VarGrad SOC baseline on 2 canonical d=8 cases (symmetric + asymmetric)
    soc_records = []
    if not skip_scaling:
        for c_idx in (0, 5):
            rxi = ref_cache["d8_r_xis"][c_idx]
            soc = SingleQuery_VarGradSOC_ND(domain=dom8, hidden_dims=[64, 64]).to(device)
            t0 = time.perf_counter()
            hit_tr = soc.train_single_query(rxi, n_iters=100, batch_paths=48, n_steps=40, seed=seed + c_idx)
            retrain_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            is_soc = girsanov_is_nd(np.zeros(8), dom8.t_max, rxi, soc.make_grad_fn(rxi, device), n_samples=n_is, dt=dt, domain=dom8, seed=seed + 900 + c_idx)
            is_soc_s = time.perf_counter() - t1
            soc_records.append({
                "case_idx": c_idx,
                "xi": [float(v) for v in rxi],
                "train_hit_rate": hit_tr,
                "retrain_time_s": retrain_s,
                "is_time_s": is_soc_s,
                "total_single_query_s": retrain_s + is_soc_s,
                "pf_is": float(is_soc["pf_is"]),
                "se_is": float(is_soc["se_is"]),
                "ess_pct": float(is_soc["ess_pct"]),
                "pf_sus": float(ref_cache["d8_r_pf_sus"][c_idx]),
            })

    # Runtime scaling table across d in {2, 4, 8, 10, 20, 50}
    scaling_rows = [] if skip_scaling else measure_runtime_scaling(cfg, device)

    # Break-even N*_query on d=8 vs SuS and vs Single-Query VarGrad SOC
    ld_train_8s = float(train_meta.get("d8_ld", {}).get("train_time_s", 240.0))
    t_sus_mean = float(np.mean([c["sus_time_s"] for c in is_cases_d8_raw]))
    t_ams_mean = float(np.mean([c["ams_time_s"] for c in is_cases_d8_raw]))
    t_is_mean = float(np.mean([c["is_time_s"] for c in is_cases_d8_raw]))
    t_soc_mean = float(np.mean([r["total_single_query_s"] for r in soc_records])) if soc_records else 53.9
    surr_ms = float(ev8["metrics"]["ld_full"]["latency_ms_per_query"])
    se_ratios = [(c["se_is"] / max(c["se_sus"], 1e-18)) ** 2 for c in is_cases_d8_raw]
    t_is_eq_se = float(np.mean([c["is_time_s"] * r for c, r in zip(is_cases_d8_raw, se_ratios)]))

    breakeven_d8 = {
        "ld_train_time_s": ld_train_8s,
        "sus_time_per_query_s": t_sus_mean,
        "ams_time_per_query_s": t_ams_mean,
        "soc_time_per_query_s": t_soc_mean,
        "is_time_per_query_s": t_is_mean,
        "is_eq_se_time_s": t_is_eq_se,
        "surrogate_ms_per_query": surr_ms,
        "n_query_vs_sus_surr": ld_train_8s / max(t_sus_mean - surr_ms * 1e-3, 1e-6),
        "n_query_vs_sus_is_eq": ld_train_8s / max(t_sus_mean - t_is_eq_se, 1e-6),
        "n_query_vs_soc_surr": ld_train_8s / max(t_soc_mean - surr_ms * 1e-3, 1e-6),
    }

    # Save IS convergence curve from canonical case idx=2 & trajectory phase examples
    conv_case = is_cases_d8_raw[2]
    cmc_vals = ref_cache["cmc_vals"]

    # Collect multi-saddle sample trajectories (symmetric delta=0 vs asymmetric delta=0.20) under LD-Full IS
    traj_samples = {}
    for label, c_idx in (("sym", 0), ("asym", 6)):
        rxi = ref_cache["d8_r_xis"][c_idx]
        gfn = ld_full_8.make_grad_fn(rxi, device)
        sig_np = ld_full_8.sigma_mat.cpu().numpy()
        rng_t = np.random.default_rng(seed + 111 + c_idx)
        n_vis, n_st = 24, 125
        dt_v = dom8.t_max / n_st
        inv_sqd = 1.0 / math.sqrt(8.0)
        inv_sq_eps = 1.0 / math.sqrt(float(rxi[2]))
        sq_eps = math.sqrt(float(rxi[2]))
        sq_dt = math.sqrt(float(rxi[2]) * dt_v)
        xv = np.zeros((n_vis, 8), dtype=np.float64)
        s_hist = np.zeros((n_st + 1, n_vis), dtype=np.float32)
        rp_hist = np.zeros((n_st + 1, n_vis), dtype=np.float32)
        for k in range(n_st):
            gv = np.asarray(gfn(xv, max(dom8.t_min, dom8.t_max - k * dt_v)), dtype=np.float64)
            u = np.clip(-inv_sq_eps * (gv @ sig_np), -12.0, 12.0)
            eta = rng_t.standard_normal((n_vis, 8))
            xv = xv + (drift_nd_np(xv, float(rxi[0]), float(rxi[1]), dom8) + sq_eps * (u @ sig_np.T)) * dt_v + sq_dt * (eta @ sig_np.T)
            s_v = np.sum(xv, axis=1) * inv_sqd
            xp_v = xv - (s_v * inv_sqd)[:, None]
            s_hist[k + 1] = s_v
            rp_hist[k + 1] = np.linalg.norm(xp_v, axis=1)
        traj_samples[f"{label}_s_hist"] = s_hist
        traj_samples[f"{label}_rp_hist"] = rp_hist
        traj_samples[f"{label}_b_th"] = np.array([float(rxi[3])], dtype=np.float32)

    is_cases_clean = [{k: v for k, v in c.items() if not k.startswith("_")} for c in is_cases_d8_raw]

    metrics_path = results_dir / "milestone4_metrics.json"
    if skip_scaling and metrics_path.exists():
        prev_ev = json.loads(metrics_path.read_text(encoding="utf-8")).get("evaluation", {})
        if not soc_records:
            soc_records = prev_ev.get("single_query_vargrad_soc", [])
        if not scaling_rows:
            scaling_rows = prev_ev.get("stde_scaling", [])
        if soc_records:
            t_soc_mean = float(np.mean([r["total_single_query_s"] for r in soc_records]))
            breakeven_d8["soc_time_per_query_s"] = t_soc_mean
            breakeven_d8["n_query_vs_soc_surr"] = ld_train_8s / max(t_soc_mean - surr_ms * 1e-3, 1e-6)

    full_metrics = {
        "config_path": cfg.get("_config_path", ""),
        "device_used": str(device),
        "learning_rate": float(cfg["training"]["learning_rate"]),
        "collocation_points_per_step": int(cfg["training"]["collocation_points"]),
        "training": train_meta,
        "evaluation": {
            "d8_tail_summary": ev8["metrics"],
            "d8_rare_is_cases": is_cases_clean,
            "d8_vrf_median": float(np.median([c["vrf"] for c in is_cases_clean])),
            "d8_ess_mean_pct": float(np.mean([c["ess_pct"] for c in is_cases_clean])),
            "d8_cmc_spot_check": {
                "xi": [float(v) for v in ref_cache["cmc_xi"]],
                "pf_mc": float(cmc_vals[0]),
                "se_mc": float(cmc_vals[1]),
                "pos_exit_frac": float(cmc_vals[2]),
                "n_samples": int(cmc_vals[3]),
                "time_s": float(cmc_vals[4]),
            },
            "single_query_vargrad_soc": soc_records,
            **{f"{dk}_summary": {k: v for k, v in dv.items() if k not in ("preds", "pf_true")} for dk, dv in dim_summaries.items()},
            "stde_scaling": scaling_rows,
            "breakeven_d8": breakeven_d8,
        },
    }

    with (results_dir / "milestone4_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    # Save CSV comparison table
    csv_rows = []
    for key, label in [
        ("vanilla_bke", "Vanilla PI-DeepONet"),
        ("fipinns_bke", "FI-PINNs-DeepONet"),
        ("donis_bke", "DONIS"),
        ("power_bke", "Power-BKE (gamma=1/3)"),
        ("mv_deeponet", "MV-DeepONet"),
        ("rba_bke", "RBA-ModMLP BKE"),
        ("piratenet_bke", "PirateNet-BKE"),
        ("piratenet_hjb", "PirateNet-HJB"),
        ("piratenet_hjb_hardbc", "PirateNet-HJB (Hard-BC)"),
        ("score_logpde", "Score-LogPDE"),
        ("score_logpde_hardbc", "Score-LogPDE (Hard-BC)"),
        ("deepokan_hjb", "DeepOKAN-HJB (Hard-BC)"),
        ("hjb_donis", "Log-HJB + DONIS"),
        ("ce_hjb", "CE-HJB"),
        ("amortized_soc", "Amortized VarGrad-SOC"),
        ("ld_softbc", "LD (Soft BC)"),
        ("ld_varadhan", "LD (Hard + Varadhan)"),
        ("ld_100tube", "LD (100% Tube)"),
        ("ld_stde_k1", "LD (STDE K=1)"),
        ("ld_exact", "LD (Exact Hess.)"),
        ("ld_single_head", "LD-PI-DeepONet (1-Head)"),
        ("ld_warmup", "LD-PI-DeepONet (Warm-up)"),
        ("ld_full", f"LD-PI-DeepONet (Full, STDE K={cfg['training']['stde_probes']})"),
    ]:
        if key not in ev8["metrics"]:
            continue
        m = ev8["metrics"][key]
        csv_rows.append({
            "method": label,
            "lre_1e6_1e4": m["lre_1e-6_1e-4"],
            "mre_1e6_1e4_pct": m["mre_1e-6_1e-4_pct"],
            "lre_1e4_1e2": m["lre_1e-4_1e-2"],
            "lre_overall": m["lre_overall"],
            "r2_log": m["r2_log"],
            "fpft_w1": m.get("fpft_w1_mean", float("nan")),
            "fpft_ks": m.get("fpft_ks_mean", float("nan")),
            "bc_err": m.get("bc_err", 0.0),
            "latency_ms": m["latency_ms_per_query"],
        })
    with (results_dir / "milestone4_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Save plotting payload
    plot_payload: dict[str, Any] = {
        "d8_pf_true": ev8["pf_true"],
        **{f"d8_pred_{k}": v for k, v in ev8["preds"].items()},
        **{f"{dk}_pf_true": dv["pf_true"] for dk, dv in dim_summaries.items()},
        **{f"{dk}_pred_{mk}": mv for dk, dv in dim_summaries.items() for mk, mv in dv["preds"].items()},
        "conv_running_mean": conv_case["_running_mean"],
        "conv_running_se": conv_case["_running_se"],
        "conv_pf_sus": np.array([conv_case["pf_sus"]], dtype=np.float64),
        "conv_se_sus": np.array([conv_case["se_sus"]], dtype=np.float64),
        "conv_pf_ams": np.array([conv_case["pf_ams"]], dtype=np.float64),
        "chan_delta": np.array([c["xi"][1] for c in is_cases_clean], dtype=np.float64),
        "chan_pos_sus": np.array([c["pos_exit_frac_sus"] for c in is_cases_clean], dtype=np.float64),
        "chan_pos_ams": np.array([c["pos_exit_frac_ams"] for c in is_cases_clean], dtype=np.float64),
        "chan_pos_is_70_30": np.array([c["pos_exit_frac_is"] for c in is_cases_clean], dtype=np.float64),
        "chan_pos_is_100": np.array([c["pos_exit_frac_is"] for c in is_cases_100], dtype=np.float64),
        **traj_samples,
    }
    np.savez(results_dir / "milestone4_plot_data.npz", **plot_payload)
    logger.info(
        "Milestone 4 eval complete! d=8 LD-Full LRE_[1e-6,1e-4]=%.3f, VRF_med=%.0fx, ESS=%.1f%%",
        ev8["metrics"]["ld_full"]["lre_1e-6_1e-4"],
        full_metrics["evaluation"]["d8_vrf_median"],
        full_metrics["evaluation"]["d8_ess_mean_pct"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cpu_m4.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "cache", "main", "new_baselines", "frontier", "strong_all", "ablations", "ablate1", "ablate2", "dims", "dims_high", "eval"],
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--only-ld", action="store_true")
    parser.add_argument("--modes", type=str, default=None, help="Optional comma-separated d=8 modes for targeted multi-seed runs.")
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--ref-dir", type=str, default="results")
    parser.add_argument("--dims-list", type=str, default=None)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--skip-scaling", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    cfg["_config_path"] = args.config
    threads = args.cpu_threads if args.cpu_threads is not None else cfg.get("cpu_threads")
    if threads is not None and str(cfg["device"]).lower() == "cpu":
        torch.set_num_threads(int(threads))

    device = resolve_device(str(cfg["device"]))
    results_dir = ensure_dir(args.out_dir)
    ref_dir = ensure_dir(args.ref_dir)
    ckpt_dir = ensure_dir(results_dir / "checkpoints_m4")
    meta_path = results_dir / "milestone4_train_meta.json"
    train_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    def _save_meta() -> None:
        disk_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        disk_meta.update(train_meta)
        train_meta.update(disk_meta)
        meta_path.write_text(json.dumps(disk_meta, indent=2), encoding="utf-8")

    dom8 = _domain_from_cfg(cfg, d=8)
    w_ep = int(cfg["training"]["warmup_epochs"])
    p2_ep = int(cfg["training"]["tube_sampling_epochs"])
    tot_ep = w_ep + p2_ep
    resample_interval = int(cfg["training"]["resample_interval"])
    colloc_pts = int(cfg["training"]["collocation_points"])
    batch_params = int(cfg["training"]["batch_size_params"])
    lr = float(cfg["training"]["learning_rate"])
    seed = int(cfg["seed"])
    gated_dims = list(cfg["model"].get("gated_hidden_dims", [96, 96, 96]))
    stage = "eval" if args.eval_only else args.stage

    if stage in ("all", "cache"):
        build_or_load_reference_cache(cfg, ref_dir)

    if args.modes is not None and not args.eval_only and stage not in ("dims", "dims_high"):
        sel_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for idx_m, m_name in enumerate(sel_modes):
            if m_name in ("vanilla", "fipinns", "donis", "ld", "ld_single_head"):
                stem = "d8_ld_full" if m_name == "ld" else f"d8_{m_name}"
                save_w = ckpt_dir / "d8_ld_warmup.pt" if m_name == "ld" else None
                s_off = {"vanilla": 0, "fipinns": 10, "donis": 20, "ld": 40, "ld_single_head": 45}[m_name]
                out_nd = train_operator_nd(m_name, cfg, dom8, device, ckpt_dir, stem, seed_offset=s_off, save_warmup_ckpt=save_w)
                train_meta[stem] = out_nd
                if m_name == "ld":
                    train_meta["d8_ld"] = out_nd
            elif m_name == "mv_deeponet":
                mv_m, mv_out = train_mv_deeponet("b4", dom8, tot_ep, colloc_pts, lr, seed + 50, device, hidden_dims=gated_dims)
                torch.save(mv_m.state_dict(), ckpt_dir / "d8_mv_deeponet.pt")
                train_meta["d8_mv_deeponet"] = mv_out
            elif m_name == "rba_bke":
                rb_m, rb_out = train_rba_modmlp_bke("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 60, device, hidden_dims=gated_dims)
                torch.save(rb_m.state_dict(), ckpt_dir / "d8_rba_bke.pt")
                train_meta["d8_rba_bke"] = rb_out
            elif m_name == "piratenet_bke":
                pn_m, pn_out = train_piratenet_bke("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 65, device)
                torch.save(pn_m.state_dict(), ckpt_dir / "d8_piratenet_bke.pt")
                train_meta["d8_piratenet_bke"] = pn_out
            elif m_name == "piratenet_hjb":
                ph_m, ph_out = train_piratenet_hjb("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 66, device)
                torch.save(ph_m.state_dict(), ckpt_dir / "d8_piratenet_hjb.pt")
                train_meta["d8_piratenet_hjb"] = ph_out
            elif m_name == "piratenet_hjb_hardbc":
                phb_m, phb_out = train_piratenet_hjb_hardbc("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 67, device)
                torch.save(phb_m.state_dict(), ckpt_dir / "d8_piratenet_hjb_hardbc.pt")
                train_meta["d8_piratenet_hjb_hardbc"] = phb_out
            elif m_name == "score_logpde":
                sc_m, sc_out = train_score_logpde("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 68, device, hidden_dims=gated_dims)
                torch.save(sc_m.state_dict(), ckpt_dir / "d8_score_logpde.pt")
                train_meta["d8_score_logpde"] = sc_out
            elif m_name == "score_logpde_hardbc":
                sh_m, sh_out = train_score_logpde_hardbc("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 69, device, hidden_dims=gated_dims)
                torch.save(sh_m.state_dict(), ckpt_dir / "d8_score_logpde_hardbc.pt")
                train_meta["d8_score_logpde_hardbc"] = sh_out
            elif m_name == "deepokan_hjb":
                dk_m, dk_out = train_deepokan_hjb("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 72, device)
                torch.save(dk_m.state_dict(), ckpt_dir / "d8_deepokan_hjb.pt")
                train_meta["d8_deepokan_hjb"] = dk_out
            elif m_name == "hjb_donis":
                hd_m, hd_out = train_loghjb_donis("b4", dom8, w_ep, p2_ep, resample_interval, colloc_pts, batch_params, lr, seed + 70, device, hidden_dims=gated_dims)
                torch.save(hd_m.state_dict(), ckpt_dir / "d8_hjb_donis.pt")
                train_meta["d8_hjb_donis"] = hd_out
            elif m_name == "ce_hjb":
                ce_m, ce_out = train_ce_hjb("b4", dom8, w_ep, p2_ep, resample_interval, colloc_pts, batch_params, lr, seed + 75, device, hidden_dims=gated_dims)
                torch.save(ce_m.state_dict(), ckpt_dir / "d8_ce_hjb.pt")
                train_meta["d8_ce_hjb"] = ce_out
            elif m_name == "amortized_soc":
                soc_m, soc_out = train_amortized_vargrad_soc_nd(dom8, n_iters=240, batch_params=8, paths_per_param=8, n_steps=40, lr=lr, seed=seed + 80, device=device, hidden_dims=gated_dims)
                torch.save(soc_m.state_dict(), ckpt_dir / "d8_amortized_soc.pt")
                train_meta["d8_amortized_soc"] = soc_out
            _save_meta()
        if not args.no_eval:
            run_all_evaluation(cfg, ckpt_dir, results_dir, train_meta, ref_dir=ref_dir, skip_scaling=args.skip_scaling)
        return

    if stage in ("all", "main", "strong_all"):
        main_specs = [("ld", "d8_ld_full", 40)] if (args.only_ld or stage == "strong_all") else [
            ("vanilla", "d8_vanilla", 0),
            ("fipinns", "d8_fipinns", 10),
            ("donis", "d8_donis", 20),
            ("ld", "d8_ld_full", 40),
        ]
        for m_name, stem, s_off in main_specs:
            save_w = ckpt_dir / "d8_ld_warmup.pt" if m_name == "ld" else None
            out = train_operator_nd(
                m_name, cfg, dom8, device, ckpt_dir, stem, seed_offset=s_off, save_warmup_ckpt=save_w
            )
            train_meta[f"d8_{m_name}"] = out
            _save_meta()

    if stage in ("all", "new_baselines", "strong_all"):
        mv_m, mv_out = train_mv_deeponet("b4", dom8, tot_ep, colloc_pts, lr, seed + 50, device, hidden_dims=gated_dims)
        torch.save(mv_m.state_dict(), ckpt_dir / "d8_mv_deeponet.pt")
        train_meta["d8_mv_deeponet"] = mv_out
        _save_meta()

        rb_m, rb_out = train_rba_modmlp_bke("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 60, device, hidden_dims=gated_dims)
        torch.save(rb_m.state_dict(), ckpt_dir / "d8_rba_bke.pt")
        train_meta["d8_rba_bke"] = rb_out
        _save_meta()

        hd_m, hd_out = train_loghjb_donis("b4", dom8, w_ep, p2_ep, resample_interval, colloc_pts, batch_params, lr, seed + 70, device, hidden_dims=gated_dims)
        torch.save(hd_m.state_dict(), ckpt_dir / "d8_hjb_donis.pt")
        train_meta["d8_hjb_donis"] = hd_out
        _save_meta()

        soc_m, soc_out = train_amortized_vargrad_soc_nd(dom8, n_iters=240, batch_params=8, paths_per_param=8, n_steps=40, lr=lr, seed=seed + 80, device=device, hidden_dims=gated_dims)
        torch.save(soc_m.state_dict(), ckpt_dir / "d8_amortized_soc.pt")
        train_meta["d8_amortized_soc"] = soc_out
        _save_meta()

    if stage in ("all", "frontier", "strong_all"):
        pn_m, pn_out = train_piratenet_bke("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 65, device)
        torch.save(pn_m.state_dict(), ckpt_dir / "d8_piratenet_bke.pt")
        train_meta["d8_piratenet_bke"] = pn_out
        _save_meta()

        ph_m, ph_out = train_piratenet_hjb("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 66, device)
        torch.save(ph_m.state_dict(), ckpt_dir / "d8_piratenet_hjb.pt")
        train_meta["d8_piratenet_hjb"] = ph_out
        _save_meta()

        phb_m, phb_out = train_piratenet_hjb_hardbc("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 67, device)
        torch.save(phb_m.state_dict(), ckpt_dir / "d8_piratenet_hjb_hardbc.pt")
        train_meta["d8_piratenet_hjb_hardbc"] = phb_out
        _save_meta()

        sc_m, sc_out = train_score_logpde("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 68, device, hidden_dims=gated_dims)
        torch.save(sc_m.state_dict(), ckpt_dir / "d8_score_logpde.pt")
        train_meta["d8_score_logpde"] = sc_out
        _save_meta()

        sh_m, sh_out = train_score_logpde_hardbc("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 69, device, hidden_dims=gated_dims)
        torch.save(sh_m.state_dict(), ckpt_dir / "d8_score_logpde_hardbc.pt")
        train_meta["d8_score_logpde_hardbc"] = sh_out
        _save_meta()

        dk_m, dk_out = train_deepokan_hjb("b4", dom8, tot_ep, colloc_pts, batch_params, lr, seed + 72, device)
        torch.save(dk_m.state_dict(), ckpt_dir / "d8_deepokan_hjb.pt")
        train_meta["d8_deepokan_hjb"] = dk_out
        _save_meta()

        ce_m, ce_out = train_ce_hjb("b4", dom8, w_ep, p2_ep, resample_interval, colloc_pts, batch_params, lr, seed + 75, device, hidden_dims=gated_dims)
        torch.save(ce_m.state_dict(), ckpt_dir / "d8_ce_hjb.pt")
        train_meta["d8_ce_hjb"] = ce_out
        _save_meta()

        sh_out = train_operator_nd("ld_single_head", cfg, dom8, device, ckpt_dir, "d8_ld_single_head", seed_offset=45)
        train_meta["d8_ld_single_head"] = sh_out
        _save_meta()

    warmup_ckpt = ckpt_dir / "d8_ld_warmup.pt"
    if stage in ("all", "strong_all", "ablations", "ablate1"):
        for m_name, stem, s_off in [
            ("ld_100tube", "d8_ld_100tube", 50),
            ("ld_stde_k1", "d8_ld_stde_k1", 60),
            ("ld_exact", "d8_ld_exact", 70),
        ]:
            res_p = warmup_ckpt if warmup_ckpt.exists() else None
            out = train_operator_nd(
                m_name, cfg, dom8, device, ckpt_dir, stem, seed_offset=s_off,
                warmup_epochs=w_ep, phase2_epochs=p2_ep, resume_warmup_ckpt=res_p,
            )
            train_meta[stem] = out
            _save_meta()

    if stage in ("all", "strong_all", "ablations", "ablate2"):
        ab2_specs = [
            ("ld_softbc", "d8_ld_softbc", 80),
            ("ld_varadhan", "d8_ld_varadhan", 90),
        ] + ([] if (stage == "strong_all" or (ckpt_dir / "d8_power_bke.pt").exists()) else [("power_bke", "d8_power_bke", 100)])
        for m_name, stem, s_off in ab2_specs:
            out = train_operator_nd(
                m_name, cfg, dom8, device, ckpt_dir, stem, seed_offset=s_off,
                warmup_epochs=w_ep, phase2_epochs=p2_ep,
            )
            train_meta[stem] = out
            _save_meta()

    if stage in ("all", "strong_all", "dims", "dims_high"):
        if args.dims_list is not None:
            target_dims = tuple(int(x.strip()) for x in args.dims_list.split(",") if x.strip())
        else:
            target_dims = (20, 50) if stage == "dims_high" else (4, 10, 20, 50)
        dims_modes = {m.strip() for m in args.modes.split(",") if m.strip()} if args.modes else None
        for d_sub in target_dims:
            dom_s = _domain_from_cfg(cfg, d=d_sub)
            for m_name, s_off in (("vanilla", 0), ("ld", 40)):
                if dims_modes is not None and m_name not in dims_modes:
                    continue
                if (args.only_ld or stage == "strong_all") and m_name == "vanilla" and (ckpt_dir / f"d{d_sub}_vanilla.pt").exists():
                    continue
                if (args.only_ld or stage == "strong_all") and m_name == "vanilla" and d_sub <= 10:
                    continue
                stem = f"d{d_sub}_{'ld_full' if m_name == 'ld' else 'vanilla'}"
                train_meta[stem] = train_operator_nd(
                    m_name, cfg, dom_s, device, ckpt_dir, stem,
                    seed_offset=s_off + d_sub * 5, warmup_epochs=w_ep, phase2_epochs=p2_ep,
                )
                _save_meta()
            if (d_sub >= 20 or stage == "dims_high") and (dims_modes is None or "mv_deeponet" in dims_modes):
                if not (ckpt_dir / f"d{d_sub}_mv_deeponet.pt").exists():
                    mv_m, mv_out = train_mv_deeponet("b4", dom_s, tot_ep, colloc_pts, lr, seed + 50 + d_sub, device, hidden_dims=gated_dims)
                    torch.save(mv_m.state_dict(), ckpt_dir / f"d{d_sub}_mv_deeponet.pt")
                    train_meta[f"d{d_sub}_mv_deeponet"] = mv_out
            if (d_sub >= 20 or stage == "dims_high") and (dims_modes is None or "piratenet_bke" in dims_modes):
                if not (ckpt_dir / f"d{d_sub}_piratenet_bke.pt").exists():
                    pn_m, pn_out = train_piratenet_bke("b4", dom_s, tot_ep, colloc_pts, batch_params, lr, seed + 65 + d_sub, device)
                    torch.save(pn_m.state_dict(), ckpt_dir / f"d{d_sub}_piratenet_bke.pt")
                    train_meta[f"d{d_sub}_piratenet_bke"] = pn_out
            if (d_sub >= 20 or stage == "dims_high") and (dims_modes is None or "hjb_donis" in dims_modes):
                if not (ckpt_dir / f"d{d_sub}_hjb_donis.pt").exists():
                    hd_m, hd_out = train_loghjb_donis("b4", dom_s, w_ep, p2_ep, resample_interval, colloc_pts, batch_params, lr, seed + 70 + d_sub, device, hidden_dims=gated_dims)
                    torch.save(hd_m.state_dict(), ckpt_dir / f"d{d_sub}_hjb_donis.pt")
                    train_meta[f"d{d_sub}_hjb_donis"] = hd_out
            if (dims_modes is None or "score_logpde" in dims_modes) and not (ckpt_dir / f"d{d_sub}_score_logpde.pt").exists():
                sc_m, sc_out = train_score_logpde("b4", dom_s, tot_ep, colloc_pts, batch_params, lr, seed + 68 + d_sub, device, hidden_dims=gated_dims)
                torch.save(sc_m.state_dict(), ckpt_dir / f"d{d_sub}_score_logpde.pt")
                train_meta[f"d{d_sub}_score_logpde"] = sc_out
            if (dims_modes is None or "score_logpde_hardbc" in dims_modes) and not (ckpt_dir / f"d{d_sub}_score_logpde_hardbc.pt").exists():
                sh_m, sh_out = train_score_logpde_hardbc("b4", dom_s, tot_ep, colloc_pts, batch_params, lr, seed + 69 + d_sub, device, hidden_dims=gated_dims)
                torch.save(sh_m.state_dict(), ckpt_dir / f"d{d_sub}_score_logpde_hardbc.pt")
                train_meta[f"d{d_sub}_score_logpde_hardbc"] = sh_out
            if (dims_modes is None or "deepokan_hjb" in dims_modes) and not (ckpt_dir / f"d{d_sub}_deepokan_hjb.pt").exists():
                dk_m, dk_out = train_deepokan_hjb("b4", dom_s, tot_ep, colloc_pts, batch_params, lr, seed + 72 + d_sub, device)
                torch.save(dk_m.state_dict(), ckpt_dir / f"d{d_sub}_deepokan_hjb.pt")
                train_meta[f"d{d_sub}_deepokan_hjb"] = dk_out
            if (dims_modes is None or "ce_hjb" in dims_modes) and not (ckpt_dir / f"d{d_sub}_ce_hjb.pt").exists():
                ce_m, ce_out = train_ce_hjb("b4", dom_s, w_ep, p2_ep, resample_interval, colloc_pts, batch_params, lr, seed + 75 + d_sub, device, hidden_dims=gated_dims)
                torch.save(ce_m.state_dict(), ckpt_dir / f"d{d_sub}_ce_hjb.pt")
                train_meta[f"d{d_sub}_ce_hjb"] = ce_out
            if (dims_modes is None or "piratenet_hjb" in dims_modes) and not (ckpt_dir / f"d{d_sub}_piratenet_hjb.pt").exists():
                ph_m, ph_out = train_piratenet_hjb("b4", dom_s, tot_ep, colloc_pts, batch_params, lr, seed + 66 + d_sub, device)
                torch.save(ph_m.state_dict(), ckpt_dir / f"d{d_sub}_piratenet_hjb.pt")
                train_meta[f"d{d_sub}_piratenet_hjb"] = ph_out
            if (dims_modes is None or "piratenet_hjb_hardbc" in dims_modes) and not (ckpt_dir / f"d{d_sub}_piratenet_hjb_hardbc.pt").exists():
                phb_m, phb_out = train_piratenet_hjb_hardbc("b4", dom_s, tot_ep, colloc_pts, batch_params, lr, seed + 67 + d_sub, device)
                torch.save(phb_m.state_dict(), ckpt_dir / f"d{d_sub}_piratenet_hjb_hardbc.pt")
                train_meta[f"d{d_sub}_piratenet_hjb_hardbc"] = phb_out
            _save_meta()

    if not args.no_eval and stage in ("all", "frontier", "dims", "dims_high", "strong_all", "eval"):
        run_all_evaluation(cfg, ckpt_dir, results_dir, train_meta, ref_dir=ref_dir, skip_scaling=args.skip_scaling)


if __name__ == "__main__":
    main()
