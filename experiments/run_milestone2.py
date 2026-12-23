"""Milestone 2: Train Vanilla, FI-PINNs, DONIS, and LD-PI-DeepONet on 2D Duffing-Van der Pol."""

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

from src.losses_2d import compute_bke_loss_2d, compute_hjb_loss_2d
from src.metrics import compute_fpft_metrics, compute_tail_metrics
from src.models_2d import LDPI_DeepONet2D, VanillaBKE_PIDeepONet2D, normalize_params_2d
from src.physics_2d import (
    Duffing2DDomain,
    girsanov_is_2d,
    interp_polar_pf_2d,
    polar_crank_nicolson_bke_2d,
    sample_parameters_2d,
    subset_simulation_2d,
)
from src.sampling_2d import (
    build_donis_importance_buffer_2d,
    build_doob_girsanov_tube_buffer_2d,
    build_fipinns_importance_buffer_2d,
    build_ic_pool_2d,
    sample_from_active_mixture_2d,
    sample_ic_batch_from_pool_2d,
    sample_uniform_disk_stratified_indexed,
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
    LogHJB_DONIS,
    MV_DeepONet,
    RBAModMLP_BKE,
    train_loghjb_donis,
    train_mv_deeponet,
    train_rba_modmlp_bke,
)
from src.utils import EMAModel, ensure_dir, load_config, resolve_device, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("milestone2")


def train_one_model_2d(
    mode: str,
    cfg: dict[str, Any],
    domain: Duffing2DDomain,
    device: torch.device,
    colloc_pts: int,
    warmup_epochs: int,
    phase2_epochs: int,
    resample_interval: int,
    lr: float,
    ckpt_dir: Path,
    seed_offset: int,
) -> dict[str, Any]:
    """Train one 2D operator ('vanilla', 'fipinns', 'donis', or 'ld') under identical budget."""
    seed = int(cfg["seed"]) + seed_offset
    set_seed(seed)
    rng = np.random.default_rng(seed)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    total_epochs = warmup_epochs + phase2_epochs
    tube_fraction = float(t_cfg["tube_fraction"])
    batch_params = int(t_cfg["batch_size_params"])
    pts_per_param = max(1, colloc_pts // batch_params)
    n_ic = max(batch_params, colloc_pts // 2)
    lambda_hjb = float(t_cfg["lambda_ic_hjb"])
    lambda_bke = float(t_cfg["lambda_ic_bke"])

    is_ld_mode = mode in ("ld", "ld_single_head")
    if is_ld_mode:
        use_gated = bool(m_cfg.get("use_gated_mlp", False))
        use_pirate = bool(m_cfg.get("use_pirate_trunk", False))
        gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
        pirate_b_dims = list(m_cfg.get("pirate_branch_hidden_dims", [84, 84, 84]))
        pirate_w = int(m_cfg.get("pirate_trunk_width", 76))
        pirate_n_lin = int(m_cfg.get("pirate_n_lin", 44))
        n_heads = 1 if mode == "ld_single_head" else int(m_cfg.get("n_heads", 1))
        model: LDPI_DeepONet2D | VanillaBKE_PIDeepONet2D = LDPI_DeepONet2D(
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=pirate_b_dims if use_pirate else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
            trunk_hidden_dims=[pirate_w, pirate_w] if use_pirate else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
            hard_boundary_ansatz=bool(m_cfg["hard_boundary_ansatz"]),
            use_gated_mlp=use_gated,
            n_heads=n_heads,
            use_pirate_trunk=use_pirate,
            pirate_n_lin=pirate_n_lin,
        ).to(device)
    else:
        model = VanillaBKE_PIDeepONet2D(
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=list(m_cfg["branch_hidden_dims"]),
            trunk_hidden_dims=list(m_cfg["trunk_hidden_dims"]),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=5e-5)
    ema_p1 = EMAModel(model, decay=0.992) if is_ld_mode else None
    ema_p2: EMAModel | None = None

    ic_pool = build_ic_pool_2d(domain, rng, device, n_pool_params=96, pts_per_param=24)
    active_buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    last_snapshot: dict[str, np.ndarray] | None = None
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    model.train()

    for epoch in range(1, total_epochs + 1):
        if is_ld_mode and epoch == warmup_epochs + 1:
            ema_p2 = EMAModel(model, decay=0.992)
        if epoch > 1 and (epoch - 1) % 250 == 0:
            ic_pool = build_ic_pool_2d(domain, rng, device, n_pool_params=96, pts_per_param=24)

        if epoch > warmup_epochs and (epoch == warmup_epochs + 1 or (epoch - warmup_epochs - 1) % resample_interval == 0):
            if is_ld_mode:
                assert isinstance(model, LDPI_DeepONet2D)
                active_buffer = build_doob_girsanov_tube_buffer_2d(
                    model, domain, rng, device, n_params=96, trajs_per_param=16, n_steps=80
                )
            elif mode == "donis":
                assert isinstance(model, VanillaBKE_PIDeepONet2D)
                active_buffer = build_donis_importance_buffer_2d(
                    model, domain, rng, device, n_cand_params=96, pts_per_param=64
                )
            elif mode == "fipinns":
                assert isinstance(model, VanillaBKE_PIDeepONet2D)
                active_buffer = build_fipinns_importance_buffer_2d(
                    model, domain, rng, device, n_cand_params=96, pts_per_param=64
                )

            if active_buffer is not None:
                xi_pool, pidx, bx, bt = active_buffer
                n_snap = min(5000, len(bx))
                snap_idx = rng.choice(len(bx), size=n_snap, replace=False)
                bx_np = bx[snap_idx].cpu().numpy()
                last_snapshot = {
                    "xi": xi_pool[pidx[snap_idx]].cpu().numpy(),
                    "x1": bx_np[:, 0],
                    "x2": bx_np[:, 1],
                    "t": bt[snap_idx, 0].cpu().numpy(),
                }

        if epoch <= warmup_epochs or mode == "vanilla" or active_buffer is None:
            xi, x, t, xi_unique, pde_idx = sample_uniform_disk_stratified_indexed(
                batch_params, pts_per_param, domain, rng, device
            )
        else:
            xi, x, t, xi_unique, pde_idx = sample_from_active_mixture_2d(
                active_buffer, batch_params, pts_per_param, tube_fraction, domain, rng, device,
                equilibrium_anchor=is_ld_mode,
                trust_jitter=False,
            )

        xi_ic, x_ic, pf_ic, v_ic, xi_ic_u, ic_idx = sample_ic_batch_from_pool_2d(ic_pool, n_ic, rng, device)

        optimizer.zero_grad(set_to_none=True)
        if is_ld_mode:
            assert isinstance(model, LDPI_DeepONet2D)
            loss, stats = compute_hjb_loss_2d(
                model, xi, x, t, xi_ic, x_ic, v_ic, t0=domain.t_min, mu=domain.mu,
                lambda_ic=lambda_hjb, xi_unique=xi_unique, pde_idx=pde_idx,
                xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
            )
        else:
            assert isinstance(model, VanillaBKE_PIDeepONet2D)
            loss, stats = compute_bke_loss_2d(
                model, xi, x, t, xi_ic, x_ic, pf_ic, t0=domain.t_min, mu=domain.mu,
                lambda_ic=lambda_bke, xi_unique=xi_unique, pde_idx=pde_idx,
                xi_ic_unique=xi_ic_u, ic_idx=ic_idx,
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if is_ld_mode:
            if epoch <= warmup_epochs and ema_p1 is not None and epoch >= max(1, warmup_epochs // 2):
                ema_p1.update(model)
            elif epoch > warmup_epochs and ema_p2 is not None and epoch >= warmup_epochs + max(1, phase2_epochs // 2):
                ema_p2.update(model)

        if epoch == warmup_epochs and mode == "ld":
            assert ema_p1 is not None
            torch.save(ema_p1.state_dict_for(model), ckpt_dir / "ld_warmup.pt")

        if epoch % 250 == 0 or epoch == 1 or epoch == total_epochs:
            elapsed = time.perf_counter() - t_start
            logger.info(
                "[%s] ep %d/%d | total=%.4e pde=%.4e ic=%.4e | %.1fs",
                mode.upper(),
                epoch,
                total_epochs,
                stats["loss_total"],
                stats["loss_pde"],
                stats["loss_ic"],
                elapsed,
            )
            history.append({"epoch": epoch, **stats, "elapsed_s": elapsed})

    if is_ld_mode and ema_p2 is not None:
        ema_p2.copy_to(model)
    train_time_s = time.perf_counter() - t_start
    ckpt_name = {
        "vanilla": "vanilla_bke.pt",
        "fipinns": "fipinns_bke.pt",
        "donis": "donis_bke.pt",
        "ld": "ld_full.pt",
        "ld_single_head": "ld_single_head.pt",
    }[mode]
    torch.save(model.state_dict(), ckpt_dir / ckpt_name)
    return {"train_time_s": train_time_s, "history": history, "snapshot": last_snapshot}


def _build_models_for_eval_2d(
    cfg: dict[str, Any],
    domain: Duffing2DDomain,
    device: torch.device,
    ckpt_dir: Path,
) -> dict[str, torch.nn.Module]:
    m_cfg = cfg["model"]
    use_gated = bool(m_cfg.get("use_gated_mlp", False))
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
    common = dict(
        branch_input_dim=int(m_cfg["branch_input_dim"]),
        branch_hidden_dims=list(m_cfg["branch_hidden_dims"]),
        trunk_hidden_dims=list(m_cfg["trunk_hidden_dims"]),
        latent_dim_r=int(m_cfg["latent_dim_r"]),
        activation=str(m_cfg["activation"]),
    )
    n_heads = int(m_cfg.get("n_heads", 1))
    use_pirate = bool(m_cfg.get("use_pirate_trunk", False))
    pirate_b_dims = list(m_cfg.get("pirate_branch_hidden_dims", [84, 84, 84]))
    pirate_w = int(m_cfg.get("pirate_trunk_width", 76))
    pirate_n_lin = int(m_cfg.get("pirate_n_lin", 44))
    common_ld = dict(
        branch_input_dim=int(m_cfg["branch_input_dim"]),
        branch_hidden_dims=pirate_b_dims if use_pirate else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
        trunk_hidden_dims=[pirate_w, pirate_w] if use_pirate else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
        latent_dim_r=int(m_cfg["latent_dim_r"]),
        activation=str(m_cfg["activation"]),
        hard_boundary_ansatz=bool(m_cfg["hard_boundary_ansatz"]),
        use_gated_mlp=use_gated,
        n_heads=n_heads,
        use_pirate_trunk=use_pirate,
        pirate_n_lin=pirate_n_lin,
    )
    models: dict[str, torch.nn.Module] = {
        "vanilla_bke": VanillaBKE_PIDeepONet2D(**common),
        "fipinns_bke": VanillaBKE_PIDeepONet2D(**common),
        "donis_bke": VanillaBKE_PIDeepONet2D(**common),
        "ld_warmup": LDPI_DeepONet2D(**common_ld),
        "ld_full": LDPI_DeepONet2D(**common_ld),
    }
    optional: dict[str, torch.nn.Module] = {
        "mv_deeponet": MV_DeepONet("b2", domain, hidden_dims=gated_dims),
        "rba_bke": RBAModMLP_BKE("b2", domain, hidden_dims=gated_dims),
        "piratenet_bke": PirateNet_BKE("b2", domain),
        "piratenet_hjb": PirateNet_HJB("b2", domain),
        "piratenet_hjb_hardbc": PirateNet_HJB_HardBC("b2", domain),
        "score_logpde": Score_LogPDE("b2", domain, hidden_dims=gated_dims),
        "score_logpde_hardbc": Score_LogPDE_HardBC("b2", domain, hidden_dims=gated_dims),
        "deepokan_hjb": DeepOKAN_HJB_HardBC("b2", domain),
        "hjb_donis": LogHJB_DONIS("b2", domain, hidden_dims=gated_dims),
        "ce_hjb": LogHJB_DONIS("b2", domain, hidden_dims=gated_dims),
    }
    if n_heads > 1:
        optional["ld_single_head"] = LDPI_DeepONet2D(**{**common_ld, "n_heads": 1})
    for name, mod in optional.items():
        if (ckpt_dir / f"{name}.pt").exists():
            models[name] = mod
    for name, m in models.items():
        st = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=True)
        if name.startswith("ld_"):
            has_rff = "trunk.b_ff" in st
            n_lin_st = int(st["trunk.lin_0.bias"].shape[0]) if "trunk.lin_0.bias" in st else 0
            b_w_st = int(st["branch.linears.0.bias"].shape[0]) if (has_rff and "branch.linears.0.bias" in st) else pirate_b_dims[0]
            if (has_rff != use_pirate) or (has_rff and (n_lin_st != pirate_n_lin or b_w_st != pirate_b_dims[0])):
                nh_m = 1 if name == "ld_single_head" else n_heads
                m = LDPI_DeepONet2D(
                    branch_input_dim=int(m_cfg["branch_input_dim"]),
                    branch_hidden_dims=[b_w_st, b_w_st, b_w_st] if has_rff else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
                    trunk_hidden_dims=[pirate_w, pirate_w] if has_rff else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
                    latent_dim_r=int(m_cfg["latent_dim_r"]),
                    activation=str(m_cfg["activation"]),
                    hard_boundary_ansatz=bool(m_cfg["hard_boundary_ansatz"]),
                    use_gated_mlp=use_gated,
                    n_heads=nh_m,
                    use_pirate_trunk=has_rff,
                    pirate_n_lin=n_lin_st,
                )
                models[name] = m
        m.load_state_dict(st)
        m.to(device).eval()
    return models


def build_or_load_ref_cache_2d(cfg: dict[str, Any], domain: Duffing2DDomain, results_dir: Path) -> dict[str, np.ndarray]:
    """Build (once) and cache deterministic 2D polar PDE & Subset Simulation references."""
    cache_path = results_dir / "m2_ref_cache.npz"
    if cache_path.exists():
        return dict(np.load(cache_path, allow_pickle=False))

    seed = int(cfg["seed"])
    eval_rng = np.random.default_rng(seed + 2000)
    xi_test = sample_parameters_2d(36, domain, eval_rng, canonical_prob=0.20)
    probe_specs = [
        (0.0, 0.0), (0.35, 0.0), (0.35, 0.5 * math.pi), (0.55, 0.25 * math.pi),
        (0.55, 1.25 * math.pi), (0.75, 0.0), (0.75, 0.5 * math.pi), (0.75, 1.5 * math.pi),
    ]
    t_queries = np.array([0.8, 1.8, 3.2, 5.0], dtype=np.float64)
    t_eval = np.linspace(domain.t_min, domain.t_max, 120, dtype=np.float64)

    q_xi, q_x, q_t, pf_true_all = [], [], [], []
    fpft_xis, fpft_pdfs, fpft_ex_flag = [], [], []
    for xi_vec in xi_test:
        pde = polar_crank_nicolson_bke_2d(xi_vec, mu=domain.mu, t_max=domain.t_max, nr=80, nphi=112, nt=400)
        r_max = float(xi_vec[3])
        q_pts, q_ts = [], []
        for r_frac, ang in probe_specs:
            px, py = r_frac * r_max * math.cos(ang), r_frac * r_max * math.sin(ang)
            for tq in t_queries:
                q_pts.append([px, py])
                q_ts.append(tq)
        q_pts_np = np.asarray(q_pts, dtype=np.float64)
        q_ts_np = np.asarray(q_ts, dtype=np.float64)
        p_vals = interp_polar_pf_2d(pde, q_pts_np, q_ts_np)
        keep = (p_vals >= 1e-6) & (p_vals <= 1.0)
        if np.any(keep):
            for row_x, row_t, row_p in zip(q_pts_np[keep], q_ts_np[keep], p_vals[keep]):
                q_xi.append(xi_vec)
                q_x.append(row_x)
                q_t.append(row_t)
                pf_true_all.append(float(row_p))
        pf_orig_T = float(pde["pf_origin"][-1])
        if pf_orig_T >= 1e-5 and len(fpft_xis) < 15:
            fpft_xis.append(xi_vec)
            fpft_pdfs.append(np.interp(t_eval, pde["t_grid"], pde["fpft_pdf_origin"]))
            fpft_ex_flag.append(1 if (5e-4 <= pf_orig_T <= 5e-2) else 0)

    ev_cfg = cfg["evaluation"]
    n_sus = int(ev_cfg["subset_simulation_samples_per_level"])
    p0_sus = float(ev_cfg["subset_p0"])
    dt_ref = float(ev_cfg["dt_reference"])
    rare_xis = [
        (0.22, 0.35, 0.048, 1.20), (0.22, 0.35, 0.055, 1.20), (0.25, 0.35, 0.058, 1.20), (0.20, 0.30, 0.045, 1.15),
        (0.28, 0.35, 0.068, 1.18), (0.19, 0.42, 0.052, 1.24), (0.24, 0.20, 0.052, 1.16), (0.30, 0.35, 0.072, 1.20),
    ]
    r_pf_pde, r_pf_sus, r_se_sus, r_roll_sus, r_t_sus = [], [], [], [], []
    phase_x1, phase_x2, phase_vex = None, None, None
    for i, rxi in enumerate(rare_xis):
        pde_r = polar_crank_nicolson_bke_2d(rxi, mu=domain.mu, t_max=domain.t_max, nr=88, nphi=120, nt=400)
        r_pf_pde.append(float(pde_r["pf_origin"][-1]))
        t0 = time.perf_counter()
        sus = subset_simulation_2d((0.0, 0.0), domain.t_max, rxi, n_per_level=n_sus, p0=p0_sus, dt=dt_ref, mu=domain.mu, seed=seed + i)
        r_t_sus.append(time.perf_counter() - t0)
        r_pf_sus.append(sus["pf_sus"])
        r_se_sus.append(sus["se_sus"])
        r_roll_sus.append(sus["total_rollouts"])
        if i == 1:
            rg = pde_r["r_grid"]
            pg = np.concatenate([pde_r["phi_grid"], [2.0 * np.pi]])
            rr, pp = np.meshgrid(rg, pg, indexing="ij")
            phase_x1 = rr * np.cos(pp)
            phase_x2 = rr * np.sin(pp)
            phase_vex = np.concatenate([pde_r["v"][-1], pde_r["v"][-1, :, :1]], axis=1)

    out = {
        "q_xi": np.asarray(q_xi, dtype=np.float32),
        "q_x": np.asarray(q_x, dtype=np.float32),
        "q_t": np.asarray(q_t, dtype=np.float32),
        "pf_true": np.asarray(pf_true_all, dtype=np.float64),
        "fpft_xi": np.asarray(fpft_xis, dtype=np.float32),
        "fpft_t": t_eval,
        "fpft_pdfs": np.asarray(fpft_pdfs, dtype=np.float64),
        "fpft_ex_flag": np.asarray(fpft_ex_flag, dtype=np.int64),
        "r_xis": np.asarray(rare_xis, dtype=np.float32),
        "r_pf_pde": np.asarray(r_pf_pde, dtype=np.float64),
        "r_pf_sus": np.asarray(r_pf_sus, dtype=np.float64),
        "r_se_sus": np.asarray(r_se_sus, dtype=np.float64),
        "r_roll_sus": np.asarray(r_roll_sus, dtype=np.int64),
        "r_t_sus": np.asarray(r_t_sus, dtype=np.float64),
        "phase_x1": phase_x1,
        "phase_x2": phase_x2,
        "phase_v_exact": phase_vex,
    }
    np.savez(cache_path, **out)
    return out


def _sample_canonical_tilted_paths(
    ld_full: LDPI_DeepONet2D,
    xi_can: tuple[float, float, float, float],
    domain: Duffing2DDomain,
    device: torch.device,
    n_paths: int = 8,
    n_steps: int = 200,
) -> dict[str, np.ndarray]:
    """Roll out controlled spiral exit trajectories and collect canonical 2D tube cloud for Fig 2."""
    rng = np.random.default_rng(77)
    xi_t = torch.tensor([xi_can], dtype=torch.float32, device=device)
    b_u = ld_full.branch(normalize_params_2d(xi_t))
    zeta, beta, eps, r_max = xi_can
    dt = (domain.t_max - domain.t_min) / n_steps
    sq = math.sqrt(eps * dt)

    # 8 showcase exit trajectories starting near origin (0, 0)
    x = np.zeros((n_paths, 2), dtype=np.float32)
    traj_hist = np.full((n_steps + 1, n_paths, 2), np.nan, dtype=np.float32)
    traj_hist[0] = x
    alive = np.ones(n_paths, dtype=bool)
    with torch.no_grad():
        for k in range(n_steps):
            if not np.any(alive):
                break
            idx = np.flatnonzero(alive)
            xa = torch.from_numpy(x[idx]).to(device)
            ta = torch.full((len(idx), 1), max(domain.t_min, domain.t_max - k * dt), dtype=torch.float32, device=device)
            _, _, dv2, _, _ = ld_full.forward_jet_with_branch(b_u.expand(len(idx), -1), xi_t.expand(len(idx), -1), xa, ta)
            dv2_np = np.clip(dv2.squeeze(-1).cpu().numpy(), -15.0, 15.0)
            x1k, x2k = x[idx, 0], x[idx, 1]
            f2 = -x1k - beta * (x1k**3) - 2.0 * zeta * (1.0 + domain.mu * x1k * x1k) * x2k
            x2n = x2k + (f2 - dv2_np) * dt + sq * rng.standard_normal(len(idx)).astype(np.float32)
            x1n = x1k + 0.5 * (x2k + x2n) * dt
            x[idx, 0], x[idx, 1] = x1n, x2n
            traj_hist[k + 1, idx] = x[idx]
            hit = (x1n * x1n + x2n * x2n) >= (r_max * r_max)
            alive[idx[hit]] = False

    # Also roll out 200 paths on canonical config to populate clean Figure 2(c) density cloud
    n_c = 200
    xc = rng.normal(0.0, 0.12, size=(n_c, 2)).astype(np.float32)
    alive_c = np.ones(n_c, dtype=bool)
    cloud_pts = []
    with torch.no_grad():
        for k in range(80):
            if not np.any(alive_c):
                break
            idx = np.flatnonzero(alive_c)
            xa = torch.from_numpy(xc[idx]).to(device)
            ta = torch.full((len(idx), 1), max(domain.t_min, domain.t_max - k * ((domain.t_max - domain.t_min) / 80)), dtype=torch.float32, device=device)
            _, _, dv2, _, _ = ld_full.forward_jet_with_branch(b_u.expand(len(idx), -1), xi_t.expand(len(idx), -1), xa, ta)
            dv2_np = np.clip(dv2.squeeze(-1).cpu().numpy(), -15.0, 15.0)
            cloud_pts.append(xc[idx].copy())
            x1k, x2k = xc[idx, 0], xc[idx, 1]
            f2 = -x1k - beta * (x1k**3) - 2.0 * zeta * (1.0 + domain.mu * x1k * x1k) * x2k
            dt_c = (domain.t_max - domain.t_min) / 80.0
            x2n = x2k + (f2 - dv2_np) * dt_c + math.sqrt(eps * dt_c) * rng.standard_normal(len(idx)).astype(np.float32)
            x1n = x1k + 0.5 * (x2k + x2n) * dt_c
            xc[idx, 0], xc[idx, 1] = x1n, x2n
            alive_c[idx[(x1n * x1n + x2n * x2n) >= (r_max * r_max)]] = False

    return {
        "traj_hist": traj_hist,
        "tube_cloud": np.concatenate(cloud_pts, axis=0) if cloud_pts else np.zeros((1, 2), dtype=np.float32),
    }


def evaluate_all_2d(
    cfg: dict[str, Any],
    domain: Duffing2DDomain,
    device: torch.device,
    ckpt_dir: Path,
    results_dir: Path,
    ref_dir: Path | None = None,
) -> dict[str, Any]:
    """Run unseen-parameter polar PDE, FPFT, Subset Simulation, and 2D Girsanov IS evaluation."""
    models = _build_models_for_eval_2d(cfg, domain, device, ckpt_dir)
    seed = int(cfg["seed"])
    ref = build_or_load_ref_cache_2d(cfg, domain, ref_dir or results_dir)

    q_xi_all = ref["q_xi"]
    q_x_all = ref["q_x"]
    q_t_all = ref["q_t"]
    pf_true_arr = ref["pf_true"]

    preds_all: dict[str, list[float]] = {k: [] for k in models}
    latencies_ms: dict[str, list[float]] = {k: [] for k in models}

    _, idx_start, counts = np.unique(q_xi_all, axis=0, return_index=True, return_counts=True)
    order = np.argsort(idx_start)
    cur = 0
    for cnt in counts[order]:
        sl = slice(cur, cur + int(cnt))
        cur += int(cnt)
        xi_th = torch.tensor(q_xi_all[sl], dtype=torch.float32, device=device)
        x_th = torch.tensor(q_x_all[sl], dtype=torch.float32, device=device)
        t_th = torch.tensor(q_t_all[sl], dtype=torch.float32, device=device).unsqueeze(-1)
        for name, m in models.items():
            t0 = time.perf_counter()
            with torch.no_grad():
                p_hat = m.predict_pf(xi_th, x_th, t_th).squeeze(-1).cpu().numpy()
            latencies_ms[name].append((time.perf_counter() - t0) * 1000.0 / float(cnt))
            preds_all[name].extend(p_hat.tolist())

    fpft_records: dict[str, list[dict[str, float]]] = {k: [] for k in models}
    fpft_valid_counts: dict[str, int] = {k: 0 for k in models}
    fpft_total_count = len(ref["fpft_xi"])
    t_eval = ref["fpft_t"]
    saved_fpft_example: dict[str, Any] | None = None
    for idx_f in range(fpft_total_count):
        xi_vec = ref["fpft_xi"][idx_f]
        pdf_true = ref["fpft_pdfs"][idx_f]
        xi_fp = torch.tensor(np.repeat(xi_vec[None, :], len(t_eval), axis=0), dtype=torch.float32, device=device)
        x_fp = torch.zeros((len(t_eval), 2), dtype=torch.float32, device=device)
        t_fp = torch.tensor(t_eval[:, None], dtype=torch.float32, device=device)
        fpft_preds_cur: dict[str, np.ndarray] = {}
        for name, m in models.items():
            p_pdf = m.predict_fpft_pdf(xi_fp, x_fp, t_fp).squeeze(-1).detach().cpu().numpy()
            fpft_preds_cur[name] = p_pdf
            met = compute_fpft_metrics(t_eval, p_pdf, pdf_true)
            if np.isnan(met["w1"]):
                fpft_records[name].append({"w1": domain.t_max - domain.t_min, "ks": 1.0})
            else:
                fpft_valid_counts[name] += 1
                fpft_records[name].append(met)
        if saved_fpft_example is None and int(ref["fpft_ex_flag"][idx_f]) == 1:
            saved_fpft_example = {
                "xi": xi_vec, "t": t_eval, "pdf_true": pdf_true,
                **{f"pdf_{k}": v for k, v in fpft_preds_cur.items()},
            }

    tail_summary: dict[str, Any] = {}
    for name in models:
        met = compute_tail_metrics(np.asarray(preds_all[name], dtype=np.float64), pf_true_arr)
        met["latency_ms_per_query"] = float(np.mean(latencies_ms[name]))
        if fpft_records[name]:
            met["fpft_w1_mean"] = float(np.mean([r["w1"] for r in fpft_records[name]]))
            met["fpft_ks_mean"] = float(np.mean([r["ks"] for r in fpft_records[name]]))
        else:
            met["fpft_w1_mean"] = float("nan")
            met["fpft_ks_mean"] = float("nan")
        met["fpft_valid_count"] = int(fpft_valid_counts[name])
        met["fpft_total_count"] = int(fpft_total_count)
        tail_summary[name] = met

    ev_cfg = cfg["evaluation"]
    n_is = int(ev_cfg["is_verification_samples"])
    dt_ref = float(ev_cfg["dt_reference"])
    rare_xis = [tuple(float(v) for v in row) for row in ref["r_xis"]]

    ld_full = models["ld_full"]
    assert isinstance(ld_full, LDPI_DeepONet2D)
    is_table: list[dict[str, Any]] = []
    conv_curve_data: dict[str, Any] | None = None
    phase_diag_data: dict[str, Any] | None = None

    for i, rxi in enumerate(rare_xis):
        pf_pde_true = float(ref["r_pf_pde"][i])
        xi_s = torch.tensor([rxi], dtype=torch.float32, device=device)
        x_s = torch.zeros((1, 2), dtype=torch.float32, device=device)
        t_s = torch.tensor([[domain.t_max]], dtype=torch.float32, device=device)
        with torch.no_grad():
            pf_surr = float(ld_full.predict_pf(xi_s, x_s, t_s).item())

        def make_grad_x2_fn(xi_cur: tuple[float, float, float, float]):
            def grad_fn(xx1: np.ndarray, xx2: np.ndarray, tt: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    xi_u = torch.tensor([xi_cur], dtype=torch.float32, device=device)
                    b_u = ld_full.branch(normalize_params_2d(xi_u)).expand(xx1.size, -1)
                    x_flat = np.stack([xx1.ravel(), xx2.ravel()], axis=-1).astype(np.float32)
                    t_flat = tt.ravel()[:, None].astype(np.float32)
                    _, _, dv2, _, _ = ld_full.forward_jet_with_branch(
                        b_u, xi_u.expand(xx1.size, -1), torch.from_numpy(x_flat).to(device), torch.from_numpy(t_flat).to(device)
                    )
                    return dv2.cpu().numpy().reshape(xx1.shape).astype(np.float64)
            return grad_fn

        t_is0 = time.perf_counter()
        # Discrete-time Table 4 baseline (see run_revision_audits.py --task gobet for continuity-corrected Table C.1a)
        is_res = girsanov_is_2d(
            (0.0, 0.0), domain.t_max, rxi, make_grad_x2_fn(rxi),
            n_samples=n_is, dt=dt_ref, mu=domain.mu, t_min=domain.t_min, seed=seed + 300 + i,
            continuity_correction=False,
        )
        is_time = time.perf_counter() - t_is0

        cmc_var = pf_pde_true * (1.0 - pf_pde_true)
        vrf = float(cmc_var / max(is_res["var_is"], 1e-30))
        is_table.append(
            {
                "xi": list(rxi),
                "pf_pde": pf_pde_true,
                "pf_ld_surrogate": pf_surr,
                "pf_sus": float(ref["r_pf_sus"][i]),
                "se_sus": float(ref["r_se_sus"][i]),
                "sus_rollouts": int(ref["r_roll_sus"][i]),
                "sus_time_s": float(ref["r_t_sus"][i]),
                "pf_is": is_res["pf_is"],
                "se_is": is_res["se_is"],
                "vrf": vrf,
                "ess_pct": is_res["ess_pct"],
                "hit_rate_tilted": is_res["hit_rate_tilted"],
                "is_time_s": is_time,
            }
        )

        if i == 1:
            is_conv = girsanov_is_2d(
                (0.0, 0.0), domain.t_max, rxi, make_grad_x2_fn(rxi),
                n_samples=2000, dt=dt_ref, mu=domain.mu, t_min=domain.t_min, seed=seed + 1300 + i,
                continuity_correction=False,
            )
            conv_curve_data = {
                "xi": np.array(rxi),
                "pf_pde": np.array([pf_pde_true]),
                "pf_sus": np.array([float(ref["r_pf_sus"][i])]),
                "se_sus": np.array([float(ref["r_se_sus"][i])]),
                "running_mean": is_conv["running_mean"],
                "running_se": is_conv["running_se"],
            }
            x1_g = ref["phase_x1"]
            x2_g = ref["phase_x2"]
            v_ex = ref["phase_v_exact"]
            with torch.no_grad():
                xi_g = torch.tensor([rxi], dtype=torch.float32, device=device).expand(x1_g.size, -1)
                xy_g = torch.tensor(np.stack([x1_g.ravel(), x2_g.ravel()], axis=-1), dtype=torch.float32, device=device)
                t_g = torch.full((x1_g.size, 1), domain.t_max, dtype=torch.float32, device=device)
                v_pr = ld_full(xi_g, xy_g, t_g).cpu().numpy().reshape(x1_g.shape)

            tilted = _sample_canonical_tilted_paths(ld_full, rxi, domain, device)
            phase_diag_data = {
                "x1_grid": x1_g,
                "x2_grid": x2_g,
                "v_exact": v_ex,
                "v_pred": v_pr,
                **tilted,
            }

    plot_npz: dict[str, Any] = {
        "pf_true": pf_true_arr,
        **{f"pred_{k}": np.asarray(preds_all[k], dtype=np.float64) for k in models},
    }
    if conv_curve_data is not None:
        plot_npz.update({f"conv_{k}": v for k, v in conv_curve_data.items()})
    if saved_fpft_example is not None:
        plot_npz.update({f"fpft_{k}": np.asarray(v) for k, v in saved_fpft_example.items()})
    if phase_diag_data is not None:
        plot_npz.update({f"phase_{k}": np.asarray(v) for k, v in phase_diag_data.items()})
    np.savez(results_dir / "milestone2_plot_data.npz", **plot_npz)

    return {
        "tail_summary": tail_summary,
        "rare_is_cases": is_table,
        "vrf_mean": float(np.mean([r["vrf"] for r in is_table])),
        "vrf_median": float(np.median([r["vrf"] for r in is_table])),
        "ess_mean_pct": float(np.mean([r["ess_pct"] for r in is_table])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 (2D Duffing-Van der Pol) experiments.")
    parser.add_argument("--config", type=str, default="configs/cpu_m2.yaml")
    parser.add_argument("--collocation-points", type=int, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--only-ld", action="store_true")
    parser.add_argument("--modes", type=str, default="all")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--ref-dir", type=str, default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    device = resolve_device(str(cfg["device"]), cpu_threads=int(args.cpu_threads))
    p_cfg = cfg["problem"]
    domain = Duffing2DDomain(
        zeta_range=(float(p_cfg["zeta_range"][0]), float(p_cfg["zeta_range"][1])),
        beta_range=(float(p_cfg["beta_range"][0]), float(p_cfg["beta_range"][1])),
        eps_range=(float(p_cfg["noise_eps_range"][0]), float(p_cfg["noise_eps_range"][1])),
        r_range=(float(p_cfg["radius_range"][0]), float(p_cfg["radius_range"][1])),
        mu=float(p_cfg["mu"]),
        t_min=float(p_cfg["domain_t"][0]),
        t_max=float(p_cfg["domain_t"][1]),
    )

    t_cfg = cfg["training"]
    colloc_pts = args.collocation_points or int(t_cfg["collocation_points"])
    warmup_epochs = int(t_cfg["warmup_epochs"])
    phase2_epochs = int(t_cfg["tube_sampling_epochs"])
    resample_interval = int(t_cfg["resample_interval"])
    lr = float(t_cfg["learning_rate"])
    logger.info(
        "M2 Config=%s | device=%s | colloc=%d, warmup=%d, phase2=%d, resample=%d, lr=%.2e",
        args.config, device, colloc_pts, warmup_epochs, phase2_epochs, resample_interval, lr,
    )

    results_dir = ensure_dir(args.out_dir)
    ref_dir = ensure_dir(args.ref_dir)
    ckpt_dir = ensure_dir(results_dir / "checkpoints_m2")
    metrics_path = results_dir / "milestone2_metrics.json"
    snap_path = results_dir / "collocation_samples_m2.npz"

    train_meta: dict[str, Any] = {}
    if (args.only_ld or args.modes != "all") and metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            train_meta.update(json.load(f).get("training", {}))

    if not args.eval_only:
        snapshots: dict[str, np.ndarray] = {}
        if (args.only_ld or args.modes != "all") and snap_path.exists():
            old_snap = np.load(snap_path)
            for k in old_snap.files:
                if not k.startswith("ld_"):
                    snapshots[k] = old_snap[k]

        if args.only_ld:
            modes = ["ld"]
        elif args.modes == "all":
            modes = ["vanilla", "fipinns", "donis", "mv_deeponet", "rba_bke", "piratenet_bke", "piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde", "score_logpde_hardbc", "deepokan_hjb", "hjb_donis", "ce_hjb", "ld"]
        else:
            modes = [m.strip() for m in args.modes.split(",") if m.strip()]

        seed = int(cfg["seed"])
        gated_dims = list(cfg["model"].get("gated_hidden_dims", [96, 96, 96]))
        batch_params = int(t_cfg["batch_size_params"])
        total_epochs = warmup_epochs + phase2_epochs
        for idx, mode in enumerate(modes):
            if mode == "mv_deeponet":
                mv_m, mv_out = train_mv_deeponet("b2", domain, total_epochs, colloc_pts, lr, seed + 50, device, hidden_dims=gated_dims)
                torch.save(mv_m.state_dict(), ckpt_dir / "mv_deeponet.pt")
                train_meta["mv_deeponet"] = mv_out
                continue
            if mode == "rba_bke":
                rb_m, rb_out = train_rba_modmlp_bke("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 60, device, hidden_dims=gated_dims)
                torch.save(rb_m.state_dict(), ckpt_dir / "rba_bke.pt")
                train_meta["rba_bke"] = rb_out
                continue
            if mode == "piratenet_bke":
                pn_m, pn_out = train_piratenet_bke("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 65, device)
                torch.save(pn_m.state_dict(), ckpt_dir / "piratenet_bke.pt")
                train_meta["piratenet_bke"] = pn_out
                continue
            if mode == "piratenet_hjb":
                ph_m, ph_out = train_piratenet_hjb("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 66, device)
                torch.save(ph_m.state_dict(), ckpt_dir / "piratenet_hjb.pt")
                train_meta["piratenet_hjb"] = ph_out
                continue
            if mode == "piratenet_hjb_hardbc":
                phb_m, phb_out = train_piratenet_hjb_hardbc("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 67, device)
                torch.save(phb_m.state_dict(), ckpt_dir / "piratenet_hjb_hardbc.pt")
                train_meta["piratenet_hjb_hardbc"] = phb_out
                continue
            if mode == "score_logpde":
                sc_m, sc_out = train_score_logpde("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 68, device, hidden_dims=gated_dims)
                torch.save(sc_m.state_dict(), ckpt_dir / "score_logpde.pt")
                train_meta["score_logpde"] = sc_out
                continue
            if mode == "score_logpde_hardbc":
                sh_m, sh_out = train_score_logpde_hardbc("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 69, device, hidden_dims=gated_dims)
                torch.save(sh_m.state_dict(), ckpt_dir / "score_logpde_hardbc.pt")
                train_meta["score_logpde_hardbc"] = sh_out
                continue
            if mode == "deepokan_hjb":
                dk_m, dk_out = train_deepokan_hjb("b2", domain, total_epochs, colloc_pts, batch_params, lr, seed + 72, device)
                torch.save(dk_m.state_dict(), ckpt_dir / "deepokan_hjb.pt")
                train_meta["deepokan_hjb"] = dk_out
                continue
            if mode == "hjb_donis":
                hd_m, hd_out = train_loghjb_donis("b2", domain, warmup_epochs, phase2_epochs, resample_interval, colloc_pts, batch_params, lr, seed + 70, device, hidden_dims=gated_dims)
                torch.save(hd_m.state_dict(), ckpt_dir / "hjb_donis.pt")
                train_meta["hjb_donis"] = hd_out
                continue
            if mode == "ce_hjb":
                ce_m, ce_out = train_ce_hjb("b2", domain, warmup_epochs, phase2_epochs, resample_interval, colloc_pts, batch_params, lr, seed + 75, device, hidden_dims=gated_dims)
                torch.save(ce_m.state_dict(), ckpt_dir / "ce_hjb.pt")
                train_meta["ce_hjb"] = ce_out
                continue
            seed_off = 30 if mode == "ld" else (35 if mode == "ld_single_head" else idx * 10)
            out = train_one_model_2d(
                mode, cfg, domain, device, colloc_pts, warmup_epochs, phase2_epochs,
                resample_interval, lr, ckpt_dir, seed_offset=seed_off,
            )
            train_meta[mode] = {"train_time_s": out["train_time_s"], "history": out["history"]}
            if out["snapshot"] is not None:
                for sk, sv in out["snapshot"].items():
                    snapshots[f"{mode}_{sk}"] = sv
        if snapshots:
            np.savez(snap_path, **snapshots)

    eval_out = evaluate_all_2d(cfg, domain, device, ckpt_dir, results_dir, ref_dir=ref_dir)
    full_metrics = {
        "config_path": str(args.config),
        "device_used": str(device),
        "learning_rate": lr,
        "collocation_points_per_step": colloc_pts,
        "epochs_per_model": warmup_epochs + phase2_epochs,
        "training": train_meta,
        "evaluation": eval_out,
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    csv_path = results_dir / "milestone2_table.csv"
    rows = []
    for key, label in [
        ("vanilla_bke", "Vanilla PI-DeepONet"),
        ("fipinns_bke", "FI-PINNs-DeepONet"),
        ("donis_bke", "DONIS"),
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
        ("ld_single_head", "LD-PI-DeepONet (1-Head)"),
        ("ld_warmup", "LD-PI-DeepONet (Warm-up)"),
        ("ld_full", "LD-PI-DeepONet (Full)"),
    ]:
        if key not in eval_out["tail_summary"]:
            continue
        m = eval_out["tail_summary"][key]
        rows.append(
            {
                "method": label,
                "lre_1e6_1e4": m["lre_1e-6_1e-4"],
                "mre_1e6_1e4_pct": m["mre_1e-6_1e-4_pct"],
                "lre_1e4_1e2": m["lre_1e-4_1e-2"],
                "lre_overall": m["lre_overall"],
                "r2_log": m["r2_log"],
                "fpft_w1": m["fpft_w1_mean"],
                "fpft_ks": m["fpft_ks_mean"],
                "latency_ms": m["latency_ms_per_query"],
            }
        )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Milestone 2 complete! VRF median=%.1fx, ESS mean=%.1f%%", eval_out["vrf_median"], eval_out["ess_mean_pct"])


if __name__ == "__main__":
    main()
