"""Milestone 1: Train Vanilla BKE, DONIS, and LD-PI-DeepONet on 1D Double-Well Escape and evaluate."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch

from src.losses import compute_bke_loss, compute_hjb_loss
from src.metrics import compute_fpft_metrics, compute_tail_metrics
from src.models import LDPI_DeepONet, VanillaBKE_PIDeepONet, normalize_params
from src.physics import (
    DoubleWellDomain,
    crank_nicolson_bke_1d,
    girsanov_is_1d,
    sample_parameters,
    subset_simulation_1d,
)
from src.sampling import (
    build_donis_importance_buffer,
    build_doob_girsanov_tube_buffer,
    sample_from_active_mixture,
    sample_uniform_stratified_indexed,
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
logger = logging.getLogger("milestone1")


def train_one_model(
    mode: str,
    cfg: dict[str, Any],
    domain: DoubleWellDomain,
    device: torch.device,
    colloc_pts: int,
    warmup_epochs: int,
    phase2_epochs: int,
    resample_interval: int,
    lr: float,
    ckpt_dir: Path,
    seed_offset: int,
) -> dict[str, Any]:
    """Train one operator model ('vanilla', 'donis', or 'ld') under identical epoch/batch budget."""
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
    lambda_ic = float(t_cfg["lambda_ic_varadhan"])

    is_ld_mode = mode in ("ld", "ld_single_head")
    if is_ld_mode:
        use_gated = bool(m_cfg.get("use_gated_mlp", False))
        use_pirate = bool(m_cfg.get("use_pirate_trunk", False))
        gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
        pirate_b_dims = list(m_cfg.get("pirate_branch_hidden_dims", [84, 84, 84]))
        pirate_w = int(m_cfg.get("pirate_trunk_width", 76))
        pirate_n_lin = int(m_cfg.get("pirate_n_lin", 44))
        n_heads = 1 if mode == "ld_single_head" else int(m_cfg.get("n_heads", 1))
        model: LDPI_DeepONet | VanillaBKE_PIDeepONet = LDPI_DeepONet(
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=pirate_b_dims if use_pirate else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
            trunk_hidden_dims=[pirate_w, pirate_w] if use_pirate else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
            x_left=domain.x_left,
            hard_boundary_ansatz=bool(m_cfg["hard_boundary_ansatz"]),
            use_gated_mlp=use_gated,
            n_heads=n_heads,
            use_pirate_trunk=use_pirate,
            pirate_n_lin=pirate_n_lin,
        ).to(device)
    else:
        model = VanillaBKE_PIDeepONet(
            branch_input_dim=int(m_cfg["branch_input_dim"]),
            branch_hidden_dims=list(m_cfg["branch_hidden_dims"]),
            trunk_hidden_dims=list(m_cfg["trunk_hidden_dims"]),
            latent_dim_r=int(m_cfg["latent_dim_r"]),
            activation=str(m_cfg["activation"]),
            x_left=domain.x_left,
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=5e-5)
    ema_p1 = EMAModel(model, decay=0.992) if is_ld_mode else None
    ema_p2: EMAModel | None = None

    active_buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    last_snapshot: dict[str, np.ndarray] | None = None
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    model.train()

    for epoch in range(1, total_epochs + 1):
        if is_ld_mode and epoch == warmup_epochs + 1:
            ema_p2 = EMAModel(model, decay=0.992)
        if epoch > warmup_epochs and (epoch == warmup_epochs + 1 or (epoch - warmup_epochs - 1) % resample_interval == 0):
            if is_ld_mode:
                assert isinstance(model, LDPI_DeepONet)
                active_buffer = build_doob_girsanov_tube_buffer(
                    model, domain, rng, device, n_params=96, trajs_per_param=16, n_steps=80
                )
            elif mode == "donis":
                assert isinstance(model, VanillaBKE_PIDeepONet)
                active_buffer = build_donis_importance_buffer(
                    model, domain, rng, device, n_cand_params=96, pts_per_param=64
                )

            if active_buffer is not None:
                xi_pool, pidx, bx, bt, _ = active_buffer
                n_snap = min(4000, len(bx))
                snap_idx = rng.choice(len(bx), size=n_snap, replace=False)
                last_snapshot = {
                    "xi": xi_pool[pidx[snap_idx]].cpu().numpy(),
                    "x": bx[snap_idx, 0].cpu().numpy(),
                    "t": bt[snap_idx, 0].cpu().numpy(),
                }

        if epoch <= warmup_epochs or mode == "vanilla" or active_buffer is None:
            xi, x, t, xi_ic, x_ic, xi_unique, pde_idx, ic_idx = sample_uniform_stratified_indexed(
                batch_params, pts_per_param, domain, rng, device, n_ic=n_ic
            )
        else:
            xi, x, t, xi_ic, x_ic, xi_unique, pde_idx, ic_idx = sample_from_active_mixture(
                active_buffer, batch_params, pts_per_param, tube_fraction, domain, rng, device, n_ic=n_ic,
                trust_jitter=is_ld_mode,
            )

        optimizer.zero_grad(set_to_none=True)
        if is_ld_mode:
            assert isinstance(model, LDPI_DeepONet)
            t_bc = torch.from_numpy(
                rng.uniform(domain.t_min, domain.t_max, size=(len(xi_ic), 1)).astype(np.float32)
            ).to(device)
            loss, stats = compute_hjb_loss(
                model, xi, x, t, xi_ic, t_bc, x_left=domain.x_left, lambda_nbc=1.0,
                xi_unique=xi_unique, pde_idx=pde_idx, bc_idx=ic_idx,
            )
        else:
            assert isinstance(model, VanillaBKE_PIDeepONet)
            loss, stats = compute_bke_loss(
                model, xi, x, t, xi_ic, x_ic, domain.t_min, lambda_ic=lambda_ic,
                xi_unique=xi_unique, pde_idx=pde_idx, ic_idx=ic_idx,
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
        "donis": "donis_bke.pt",
        "ld": "ld_full.pt",
        "ld_single_head": "ld_single_head.pt",
    }[mode]
    torch.save(model.state_dict(), ckpt_dir / ckpt_name)
    return {"train_time_s": train_time_s, "history": history, "snapshot": last_snapshot}


def _build_models_for_eval(cfg: dict[str, Any], domain: DoubleWellDomain, device: torch.device, ckpt_dir: Path) -> dict[str, torch.nn.Module]:
    m_cfg = cfg["model"]
    use_gated = bool(m_cfg.get("use_gated_mlp", False))
    gated_dims = list(m_cfg.get("gated_hidden_dims", [96, 96, 96]))
    common = dict(
        branch_input_dim=int(m_cfg["branch_input_dim"]),
        branch_hidden_dims=list(m_cfg["branch_hidden_dims"]),
        trunk_hidden_dims=list(m_cfg["trunk_hidden_dims"]),
        latent_dim_r=int(m_cfg["latent_dim_r"]),
        activation=str(m_cfg["activation"]),
        x_left=domain.x_left,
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
        x_left=domain.x_left,
        hard_boundary_ansatz=bool(m_cfg["hard_boundary_ansatz"]),
        use_gated_mlp=use_gated,
        n_heads=n_heads,
        use_pirate_trunk=use_pirate,
        pirate_n_lin=pirate_n_lin,
    )
    models: dict[str, torch.nn.Module] = {
        "vanilla_bke": VanillaBKE_PIDeepONet(**common),
        "donis_bke": VanillaBKE_PIDeepONet(**common),
        "ld_warmup": LDPI_DeepONet(**common_ld),
        "ld_full": LDPI_DeepONet(**common_ld),
    }
    optional: dict[str, torch.nn.Module] = {
        "mv_deeponet": MV_DeepONet("b1", domain, hidden_dims=gated_dims),
        "rba_bke": RBAModMLP_BKE("b1", domain, hidden_dims=gated_dims),
        "piratenet_bke": PirateNet_BKE("b1", domain),
        "piratenet_hjb": PirateNet_HJB("b1", domain),
        "piratenet_hjb_hardbc": PirateNet_HJB_HardBC("b1", domain),
        "score_logpde": Score_LogPDE("b1", domain, hidden_dims=gated_dims),
        "score_logpde_hardbc": Score_LogPDE_HardBC("b1", domain, hidden_dims=gated_dims),
        "deepokan_hjb": DeepOKAN_HJB_HardBC("b1", domain),
        "hjb_donis": LogHJB_DONIS("b1", domain, hidden_dims=gated_dims),
        "ce_hjb": LogHJB_DONIS("b1", domain, hidden_dims=gated_dims),
    }
    if n_heads > 1:
        optional["ld_single_head"] = LDPI_DeepONet(**{**common_ld, "n_heads": 1})
    for name, mod in optional.items():
        if (ckpt_dir / f"{name}.pt").exists():
            models[name] = mod
    for name, m in models.items():
        st = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=True)
        if name.startswith("ld_"):
            has_rff = "trunk.b_ff" in st
            if has_rff != use_pirate:
                nh_m = 1 if name == "ld_single_head" else n_heads
                m = LDPI_DeepONet(
                    branch_input_dim=int(m_cfg["branch_input_dim"]),
                    branch_hidden_dims=pirate_b_dims if has_rff else (gated_dims if use_gated else list(m_cfg["branch_hidden_dims"])),
                    trunk_hidden_dims=[pirate_w, pirate_w] if has_rff else (gated_dims if use_gated else list(m_cfg["trunk_hidden_dims"])),
                    latent_dim_r=int(m_cfg["latent_dim_r"]),
                    activation=str(m_cfg["activation"]),
                    x_left=domain.x_left,
                    hard_boundary_ansatz=bool(m_cfg["hard_boundary_ansatz"]),
                    use_gated_mlp=use_gated,
                    n_heads=nh_m,
                    use_pirate_trunk=has_rff,
                )
                models[name] = m
        m.load_state_dict(st)
        m.to(device).eval()
    return models


def build_or_load_ref_cache_1d(cfg: dict[str, Any], domain: DoubleWellDomain, results_dir: Path) -> dict[str, np.ndarray]:
    """Build (once) and cache deterministic B1 Crank-Nicolson & Subset Simulation references."""
    cache_path = results_dir / "m1_ref_cache.npz"
    if cache_path.exists():
        return dict(np.load(cache_path, allow_pickle=False))

    seed = int(cfg["seed"])
    eval_rng = np.random.default_rng(seed + 1000)
    xi_test = sample_parameters(40, domain, eval_rng, canonical_prob=0.25)
    x_offsets = np.array([1.25, 1.05, 0.85, 0.65, 0.45, 0.25], dtype=np.float64)
    t_queries = np.array([0.25, 0.8, 2.0, 5.0], dtype=np.float64)
    t_eval = np.linspace(domain.t_min, domain.t_max, 120, dtype=np.float64)

    q_xi, q_x, q_t, pf_true_all = [], [], [], []
    fpft_xis, fpft_x0, fpft_pdfs, fpft_ex_flag = [], [], [], []
    for idx_xi, xi_vec in enumerate(xi_test):
        pde = crank_nicolson_bke_1d(xi_vec, x_left=domain.x_left, t_max=domain.t_max, nx=600, nt=1500)
        xg, tg, pf_g, pdf_g = pde["x_grid"], pde["t_grid"], pde["pf"], pde["fpft_pdf"]
        xb = float(xi_vec[3])
        for dx_off in x_offsets:
            xq = max(domain.x_left + 0.05, xb - dx_off)
            ix = int(np.argmin(np.abs(xg - xq)))
            for tq in t_queries:
                it = int(np.argmin(np.abs(tg - tq)))
                p_val = float(pf_g[it, ix])
                if 1e-6 <= p_val <= 1.0:
                    q_xi.append(xi_vec)
                    q_x.append(float(xg[ix]))
                    q_t.append(float(tg[it]))
                    pf_true_all.append(p_val)
        ix0 = int(np.argmin(np.abs(xg - (-1.0))))
        if float(pf_g[-1, ix0]) >= 1e-5 and idx_xi < 20:
            fpft_xis.append(xi_vec)
            fpft_x0.append(float(xg[ix0]))
            fpft_pdfs.append(np.interp(t_eval, tg, pdf_g[:, ix0]))
            fpft_ex_flag.append(1 if (5e-4 <= float(pf_g[-1, ix0]) <= 5e-2) else 0)

    ev_cfg = cfg["evaluation"]
    n_sus = int(ev_cfg["subset_simulation_samples_per_level"])
    p0_sus = float(ev_cfg["subset_p0"])
    dt_ref = float(ev_cfg["dt_reference"])
    rare_xis = [
        (1.00, 0.0, 0.036, 0.0), (1.00, 0.0, 0.040, 0.0), (1.00, 0.0, 0.045, 0.0), (1.00, 0.0, 0.050, 0.0),
        (1.15, 0.0, 0.045, 0.0), (1.30, 0.0, 0.052, 0.0), (0.95, -0.02, 0.042, 0.0), (1.05, 0.02, 0.040, -0.03),
    ]
    r_pf_pde, r_pf_sus, r_se_sus, r_roll_sus, r_t_sus = [], [], [], [], []
    vprof_x, vprof_v_exact = None, None
    t_slices = np.array([0.2, 1.0, 3.0, 5.0], dtype=np.float64)
    for i, rxi in enumerate(rare_xis):
        pde_r = crank_nicolson_bke_1d(rxi, x_left=domain.x_left, t_max=domain.t_max, nx=800, nt=2000)
        ix0 = int(np.argmin(np.abs(pde_r["x_grid"] - (-1.0))))
        r_pf_pde.append(float(pde_r["pf"][-1, ix0]))
        t0 = time.perf_counter()
        sus = subset_simulation_1d(-1.0, domain.t_max, rxi, n_per_level=n_sus, p0=p0_sus, dt=dt_ref, x_left=domain.x_left, seed=seed + i)
        r_t_sus.append(time.perf_counter() - t0)
        r_pf_sus.append(sus["pf_sus"])
        r_se_sus.append(sus["se_sus"])
        r_roll_sus.append(sus["total_rollouts"])
        if i == 1:
            vprof_x = pde_r["x_grid"][::4]
            vprof_v_exact = np.stack([pde_r["v"][int(np.argmin(np.abs(pde_r["t_grid"] - ts))), ::4] for ts in t_slices], axis=0)

    out = {
        "q_xi": np.asarray(q_xi, dtype=np.float32),
        "q_x": np.asarray(q_x, dtype=np.float32),
        "q_t": np.asarray(q_t, dtype=np.float32),
        "pf_true": np.asarray(pf_true_all, dtype=np.float64),
        "fpft_xi": np.asarray(fpft_xis, dtype=np.float32),
        "fpft_x0": np.asarray(fpft_x0, dtype=np.float64),
        "fpft_t": t_eval,
        "fpft_pdfs": np.asarray(fpft_pdfs, dtype=np.float64),
        "fpft_ex_flag": np.asarray(fpft_ex_flag, dtype=np.int64),
        "r_xis": np.asarray(rare_xis, dtype=np.float32),
        "r_pf_pde": np.asarray(r_pf_pde, dtype=np.float64),
        "r_pf_sus": np.asarray(r_pf_sus, dtype=np.float64),
        "r_se_sus": np.asarray(r_se_sus, dtype=np.float64),
        "r_roll_sus": np.asarray(r_roll_sus, dtype=np.int64),
        "r_t_sus": np.asarray(r_t_sus, dtype=np.float64),
        "vprof_x": vprof_x,
        "vprof_t": t_slices,
        "vprof_v_exact": vprof_v_exact,
    }
    np.savez(cache_path, **out)
    return out


def evaluate_all(
    cfg: dict[str, Any],
    domain: DoubleWellDomain,
    device: torch.device,
    ckpt_dir: Path,
    results_dir: Path,
    ref_dir: Path | None = None,
) -> dict[str, Any]:
    """Run comprehensive unseen-parameter PDE, FPFT, Subset Simulation, and Girsanov IS evaluation."""
    models = _build_models_for_eval(cfg, domain, device, ckpt_dir)
    seed = int(cfg["seed"])
    ref = build_or_load_ref_cache_1d(cfg, domain, ref_dir or results_dir)

    q_xi_all = ref["q_xi"]
    q_x_all = ref["q_x"]
    q_t_all = ref["q_t"]
    pf_true_arr = ref["pf_true"]

    preds_all: dict[str, list[float]] = {k: [] for k in models}
    latencies_ms: dict[str, list[float]] = {k: [] for k in models}

    # Evaluate in grouped chunks matching per-parameter latency averaging
    _, idx_start, counts = np.unique(q_xi_all, axis=0, return_index=True, return_counts=True)
    order = np.argsort(idx_start)
    cur = 0
    for cnt in counts[order]:
        sl = slice(cur, cur + int(cnt))
        cur += int(cnt)
        xi_th = torch.tensor(q_xi_all[sl], dtype=torch.float32, device=device)
        x_th = torch.tensor(q_x_all[sl], dtype=torch.float32, device=device).unsqueeze(-1)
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
        x0_val = float(ref["fpft_x0"][idx_f])
        pdf_true = ref["fpft_pdfs"][idx_f]
        xi_fp = torch.tensor(np.repeat(xi_vec[None, :], len(t_eval), axis=0), dtype=torch.float32, device=device)
        x_fp = torch.full((len(t_eval), 1), x0_val, dtype=torch.float32, device=device)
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
                "xi": xi_vec, "x0": x0_val, "t": t_eval, "pdf_true": pdf_true,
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
    assert isinstance(ld_full, LDPI_DeepONet)
    is_table: list[dict[str, Any]] = []
    conv_curve_data: dict[str, Any] | None = None
    saved_v_example: dict[str, Any] | None = None

    for i, rxi in enumerate(rare_xis):
        pf_pde_true = float(ref["r_pf_pde"][i])
        xi_s = torch.tensor([rxi], dtype=torch.float32, device=device)
        x_s = torch.tensor([[-1.0]], dtype=torch.float32, device=device)
        t_s = torch.tensor([[domain.t_max]], dtype=torch.float32, device=device)
        with torch.no_grad():
            pf_surr = float(ld_full.predict_pf(xi_s, x_s, t_s).item())

        def make_grad_fn(xi_cur: tuple[float, float, float, float]):
            def grad_fn(xx: np.ndarray, tt: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    xi_u = torch.tensor([xi_cur], dtype=torch.float32, device=device)
                    b_u = ld_full.branch(normalize_params(xi_u)).expand(xx.size, -1)
                    flat_x = torch.tensor(xx.ravel()[:, None], dtype=torch.float32, device=device)
                    flat_t = torch.tensor(tt.ravel()[:, None], dtype=torch.float32, device=device)
                    flat_xi = xi_u.expand(xx.size, -1)
                    _, dv, _, _ = ld_full.forward_jet_with_branch(b_u, flat_xi, flat_x, flat_t)
                    return dv.cpu().numpy().reshape(xx.shape).astype(np.float64)
            return grad_fn

        t_is0 = time.perf_counter()
        # Discrete-time Table 4 baseline (see run_revision_audits.py --task gobet for continuity-corrected Table C.1a)
        is_res = girsanov_is_1d(
            -1.0, domain.t_max, rxi, make_grad_fn(rxi),
            n_samples=n_is, dt=dt_ref, x_left=domain.x_left, t_min=domain.t_min, seed=seed + 200 + i,
            continuity_correction=False,
        )
        is_time = time.perf_counter() - t_is0

        cmc_var = pf_pde_true * (1.0 - pf_pde_true)
        vrf = float(cmc_var / max(is_res["var_is"], 1e-30))
        row = {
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
        is_table.append(row)

        if i == 1:
            is_conv = girsanov_is_1d(
                -1.0, domain.t_max, rxi, make_grad_fn(rxi),
                n_samples=2000, dt=dt_ref, x_left=domain.x_left, t_min=domain.t_min, seed=seed + 1200 + i,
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
            x_prof = ref["vprof_x"]
            t_slices = ref["vprof_t"]
            v_pred_slices = []
            for ts in t_slices:
                xi_p = torch.tensor(np.repeat(np.array([rxi]), len(x_prof), axis=0), dtype=torch.float32, device=device)
                x_p = torch.tensor(x_prof[:, None], dtype=torch.float32, device=device)
                t_p = torch.full((len(x_prof), 1), float(ts), dtype=torch.float32, device=device)
                with torch.no_grad():
                    v_pred_slices.append(ld_full(xi_p, x_p, t_p).squeeze(-1).cpu().numpy())
            saved_v_example = {
                "x": x_prof, "t_slices": t_slices, "v_exact": ref["vprof_v_exact"],
                "v_pred": np.stack(v_pred_slices, axis=0),
            }

    plot_npz: dict[str, Any] = {
        "pf_true": pf_true_arr,
        **{f"pred_{k}": np.asarray(preds_all[k], dtype=np.float64) for k in models},
    }
    if conv_curve_data is not None:
        plot_npz.update({f"conv_{k}": v for k, v in conv_curve_data.items()})
    if saved_fpft_example is not None:
        plot_npz.update({f"fpft_{k}": np.asarray(v) for k, v in saved_fpft_example.items()})
    if saved_v_example is not None:
        plot_npz.update({f"vprof_{k}": np.asarray(v) for k, v in saved_v_example.items()})
    np.savez(results_dir / "milestone1_plot_data.npz", **plot_npz)

    return {
        "tail_summary": tail_summary,
        "rare_is_cases": is_table,
        "vrf_mean": float(np.mean([r["vrf"] for r in is_table])),
        "vrf_median": float(np.median([r["vrf"] for r in is_table])),
        "ess_mean_pct": float(np.mean([r["ess_pct"] for r in is_table])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1 experiments.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--collocation-points", type=int, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--only-ld", action="store_true", help="Retrain only LD-PI-DeepONet, keeping Vanilla/DONIS.")
    parser.add_argument("--modes", type=str, default="all", help="Comma-separated modes to train (e.g. mv_deeponet,rba_bke,piratenet_bke,score_logpde,hjb_donis,ce_hjb,ld).")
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
    domain = DoubleWellDomain(
        x_left=float(p_cfg["safe_domain_D"][0]),
        t_min=float(p_cfg["domain_t"][0]),
        t_max=float(p_cfg["domain_t"][1]),
        eps_range=(float(p_cfg["noise_eps_range"][0]), float(p_cfg["noise_eps_range"][1])),
        alpha_range=(float(p_cfg["barrier_scale_range"][0]), float(p_cfg["barrier_scale_range"][1])),
    )

    t_cfg = cfg["training"]
    colloc_pts = args.collocation_points or int(t_cfg["collocation_points"])
    warmup_epochs = int(t_cfg["warmup_epochs"])
    phase2_epochs = int(t_cfg["tube_sampling_epochs"])
    resample_interval = int(t_cfg["resample_interval"])
    lr = float(t_cfg["learning_rate"])
    logger.info(
        "Config=%s | device=%s | colloc=%d, warmup=%d, phase2=%d, resample=%d, lr=%.2e",
        args.config, device, colloc_pts, warmup_epochs, phase2_epochs, resample_interval, lr,
    )

    results_dir = ensure_dir(args.out_dir)
    ref_dir = ensure_dir(args.ref_dir)
    ckpt_dir = ensure_dir(results_dir / "checkpoints")

    train_meta: dict[str, Any] = {}
    metrics_path = results_dir / "milestone1_metrics.json"
    if (args.only_ld or args.modes != "all") and metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            train_meta.update(json.load(f).get("training", {}))
    if not args.eval_only:
        snapshots: dict[str, np.ndarray] = {}
        snap_path = results_dir / "collocation_samples.npz"
        if (args.only_ld or args.modes != "all") and snap_path.exists():
            old_snap = np.load(snap_path)
            for k in old_snap.files:
                if not k.startswith("ld_"):
                    snapshots[k] = old_snap[k]
        if args.only_ld:
            modes = ["ld"]
        elif args.modes == "all":
            modes = ["vanilla", "donis", "mv_deeponet", "rba_bke", "piratenet_bke", "piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde", "score_logpde_hardbc", "deepokan_hjb", "hjb_donis", "ce_hjb", "ld"]
        else:
            modes = [m.strip() for m in args.modes.split(",") if m.strip()]

        seed = int(cfg["seed"])
        gated_dims = list(cfg["model"].get("gated_hidden_dims", [96, 96, 96]))
        batch_params = int(t_cfg["batch_size_params"])
        total_epochs = warmup_epochs + phase2_epochs
        for idx, mode in enumerate(modes):
            if mode == "mv_deeponet":
                mv_m, mv_out = train_mv_deeponet("b1", domain, total_epochs, colloc_pts, lr, seed + 50, device, hidden_dims=gated_dims)
                torch.save(mv_m.state_dict(), ckpt_dir / "mv_deeponet.pt")
                train_meta["mv_deeponet"] = mv_out
                continue
            if mode == "rba_bke":
                rb_m, rb_out = train_rba_modmlp_bke("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 60, device, hidden_dims=gated_dims)
                torch.save(rb_m.state_dict(), ckpt_dir / "rba_bke.pt")
                train_meta["rba_bke"] = rb_out
                continue
            if mode == "piratenet_bke":
                pn_m, pn_out = train_piratenet_bke("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 65, device)
                torch.save(pn_m.state_dict(), ckpt_dir / "piratenet_bke.pt")
                train_meta["piratenet_bke"] = pn_out
                continue
            if mode == "piratenet_hjb":
                ph_m, ph_out = train_piratenet_hjb("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 66, device)
                torch.save(ph_m.state_dict(), ckpt_dir / "piratenet_hjb.pt")
                train_meta["piratenet_hjb"] = ph_out
                continue
            if mode == "piratenet_hjb_hardbc":
                phb_m, phb_out = train_piratenet_hjb_hardbc("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 67, device)
                torch.save(phb_m.state_dict(), ckpt_dir / "piratenet_hjb_hardbc.pt")
                train_meta["piratenet_hjb_hardbc"] = phb_out
                continue
            if mode == "score_logpde":
                sc_m, sc_out = train_score_logpde("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 68, device, hidden_dims=gated_dims)
                torch.save(sc_m.state_dict(), ckpt_dir / "score_logpde.pt")
                train_meta["score_logpde"] = sc_out
                continue
            if mode == "score_logpde_hardbc":
                sh_m, sh_out = train_score_logpde_hardbc("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 69, device, hidden_dims=gated_dims)
                torch.save(sh_m.state_dict(), ckpt_dir / "score_logpde_hardbc.pt")
                train_meta["score_logpde_hardbc"] = sh_out
                continue
            if mode == "deepokan_hjb":
                dk_m, dk_out = train_deepokan_hjb("b1", domain, total_epochs, colloc_pts, batch_params, lr, seed + 72, device)
                torch.save(dk_m.state_dict(), ckpt_dir / "deepokan_hjb.pt")
                train_meta["deepokan_hjb"] = dk_out
                continue
            if mode == "hjb_donis":
                hd_m, hd_out = train_loghjb_donis("b1", domain, warmup_epochs, phase2_epochs, resample_interval, colloc_pts, batch_params, lr, seed + 70, device, hidden_dims=gated_dims)
                torch.save(hd_m.state_dict(), ckpt_dir / "hjb_donis.pt")
                train_meta["hjb_donis"] = hd_out
                continue
            if mode == "ce_hjb":
                ce_m, ce_out = train_ce_hjb("b1", domain, warmup_epochs, phase2_epochs, resample_interval, colloc_pts, batch_params, lr, seed + 75, device, hidden_dims=gated_dims)
                torch.save(ce_m.state_dict(), ckpt_dir / "ce_hjb.pt")
                train_meta["ce_hjb"] = ce_out
                continue
            seed_off = 20 if mode == "ld" else (25 if mode == "ld_single_head" else idx * 10)
            out = train_one_model(
                mode, cfg, domain, device, colloc_pts, warmup_epochs, phase2_epochs,
                resample_interval, lr, ckpt_dir, seed_offset=seed_off,
            )
            train_meta[mode] = {"train_time_s": out["train_time_s"], "history": out["history"]}
            if out["snapshot"] is not None:
                for sk, sv in out["snapshot"].items():
                    snapshots[f"{mode}_{sk}"] = sv
        if snapshots:
            np.savez(snap_path, **snapshots)

    eval_out = evaluate_all(cfg, domain, device, ckpt_dir, results_dir, ref_dir=ref_dir)

    full_metrics = {
        "config_path": str(args.config),
        "device_used": str(device),
        "learning_rate": lr,
        "collocation_points_per_step": colloc_pts,
        "epochs_per_model": warmup_epochs + phase2_epochs,
        "training": train_meta,
        "evaluation": eval_out,
    }
    with (results_dir / "milestone1_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    csv_path = results_dir / "milestone1_table.csv"
    rows = []
    for key, label in [
        ("vanilla_bke", "Vanilla PI-DeepONet"),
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

    logger.info("Milestone 1 complete! VRF median=%.1fx, ESS mean=%.1f%%", eval_out["vrf_median"], eval_out["ess_mean_pct"])


if __name__ == "__main__":
    main()
