"""Orchestrate 3-seed (42, 142, 242) deterministic benchmark evaluation & statistical aggregation."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EXPECTED_MODELS: dict[str, list[str]] = {
    "b1": ["vanilla_bke", "donis_bke", "mv_deeponet", "rba_bke", "piratenet_bke", "piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde", "score_logpde_hardbc", "deepokan_hjb", "hjb_donis", "ce_hjb", "ld_single_head", "ld_warmup", "ld_full"],
    "b2": ["vanilla_bke", "fipinns_bke", "donis_bke", "mv_deeponet", "rba_bke", "piratenet_bke", "piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde", "score_logpde_hardbc", "deepokan_hjb", "hjb_donis", "ce_hjb", "ld_single_head", "ld_warmup", "ld_full"],
    "b3": ["data_driven", "vanilla_bke", "fipinns_bke", "donis_bke", "mv_deeponet", "rba_bke", "piratenet_bke", "piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde", "score_logpde_hardbc", "deepokan_hjb", "hjb_donis", "ce_hjb", "ld_single_head", "ld_warmup", "ld_full"],
    "b4": ["vanilla_bke", "fipinns_bke", "donis_bke", "mv_deeponet", "rba_bke", "piratenet_bke", "piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde", "score_logpde_hardbc", "deepokan_hjb", "hjb_donis", "ce_hjb", "amortized_soc", "ld_single_head", "ld_warmup", "ld_full"],
}

METRIC_KEYS = [
    "lre_1e-6_1e-4",
    "mre_1e-6_1e-4_pct",
    "lre_1e-4_1e-2",
    "lre_overall",
    "r2_log",
    "fpft_w1_mean",
    "fpft_ks_mean",
    "latency_ms_per_query",
]


def _seed_dir(seed: int) -> Path:
    return Path("results") if seed == 42 else Path("results") / "multiseed" / f"seed_{seed}"


def _sync_seed42_copy() -> None:
    s42 = Path("results") / "multiseed" / "seed_42"
    s42.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 3, 4):
        for suffix in (f"milestone{k}_metrics.json", f"milestone{k}_plot_data.npz"):
            src = Path("results") / suffix
            if src.exists():
                shutil.copy2(src, s42 / suffix)


def _is_bench_done(out_dir: Path, bench: str) -> bool:
    idx = {"b1": 1, "b2": 2, "b3": 3, "b4": 4}[bench]
    mpath = out_dir / f"milestone{idx}_metrics.json"
    ppath = out_dir / f"milestone{idx}_plot_data.npz"
    if not (mpath.exists() and ppath.exists()):
        return False
    ev = json.loads(mpath.read_text(encoding="utf-8")).get("evaluation", {})
    summary = ev.get("d8_tail_summary" if bench == "b4" else "tail_summary", {})
    return all(m in summary for m in EXPECTED_MODELS[bench])


def run_seed(seed: int, cpu_threads: int, resume: bool = True) -> None:
    """Train & evaluate all benchmarks for a single seed cleanly."""
    if seed == 42:
        _sync_seed42_copy()
        return

    out_dir = _seed_dir(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("b1", [sys.executable, "experiments/run_milestone1.py", "--config", "configs/cpu_m1.yaml", "--modes", "all", "--seed", str(seed), "--out-dir", str(out_dir), "--ref-dir", "results", "--cpu-threads", str(cpu_threads)]),
        ("b2", [sys.executable, "experiments/run_milestone2.py", "--config", "configs/cpu_m2.yaml", "--modes", "all", "--seed", str(seed), "--out-dir", str(out_dir), "--ref-dir", "results", "--cpu-threads", str(cpu_threads)]),
        ("b3", [sys.executable, "experiments/run_milestone3.py", "--config", "configs/cpu_m3.yaml", "--modes", "all", "--seed", str(seed), "--out-dir", str(out_dir), "--ref-dir", "results", "--cpu-threads", str(cpu_threads)]),
        ("b4", [sys.executable, "experiments/run_milestone4.py", "--config", "configs/cpu_m4.yaml", "--modes", "vanilla,fipinns,donis,mv_deeponet,rba_bke,piratenet_bke,piratenet_hjb,piratenet_hjb_hardbc,score_logpde,score_logpde_hardbc,deepokan_hjb,hjb_donis,ce_hjb,amortized_soc,ld_single_head,ld", "--seed", str(seed), "--out-dir", str(out_dir), "--ref-dir", "results", "--skip-scaling", "--cpu-threads", str(cpu_threads)]),
    ]
    for bench, cmd in specs:
        if resume and _is_bench_done(out_dir, bench):
            print(f"[SKIP] seed={seed} bench={bench} already complete.", flush=True)
            continue
        print(f"[RUN] seed={seed} bench={bench}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


def aggregate_multiseed(seeds: list[int] = [42, 142, 242]) -> dict[str, Any]:
    """Aggregate 3-seed mean +/- SD and compute paired query-level Wilcoxon significance tests."""
    _sync_seed42_copy()
    out: dict[str, Any] = {"seeds": seeds, "benchmarks": {}}

    for bench, idx in (("b1", 1), ("b2", 2), ("b3", 3), ("b4", 4)):
        sum_key = "d8_tail_summary" if bench == "b4" else "tail_summary"
        vrf_key = "d8_vrf_median" if bench == "b4" else "vrf_median"
        ess_key = "d8_ess_mean_pct" if bench == "b4" else "ess_mean_pct"
        pfx = "d8_" if bench == "b4" else ""

        per_seed_ev = []
        per_seed_npz = []
        for s in seeds:
            sdir = _seed_dir(s)
            per_seed_ev.append(json.loads((sdir / f"milestone{idx}_metrics.json").read_text(encoding="utf-8"))["evaluation"])
            per_seed_npz.append(dict(np.load(sdir / f"milestone{idx}_plot_data.npz", allow_pickle=False)))

        methods = [m for m in EXPECTED_MODELS[bench] if all(m in ev[sum_key] for ev in per_seed_ev)]
        method_stats: dict[str, Any] = {}
        for m in methods:
            m_rec: dict[str, Any] = {}
            for k in METRIC_KEYS:
                vals = [float(ev[sum_key][m][k]) for ev in per_seed_ev if k in ev[sum_key][m]]
                if vals and not any(math.isnan(v) for v in vals):
                    arr = np.asarray(vals, dtype=np.float64)
                    m_rec[k] = {
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "per_seed": vals,
                    }
            method_stats[m] = m_rec

        # Mode B Girsanov IS stats across seeds
        vrfs = [float(ev[vrf_key]) for ev in per_seed_ev]
        esss = [float(ev[ess_key]) for ev in per_seed_ev]
        is_stats = {
            "vrf_median": {"mean": float(np.mean(vrfs)), "std": float(np.std(vrfs, ddof=1)) if len(vrfs) > 1 else 0.0, "per_seed": vrfs},
            "ess_mean_pct": {"mean": float(np.mean(esss)), "std": float(np.std(esss, ddof=1)) if len(esss) > 1 else 0.0, "per_seed": esss},
        }

        # Paired query-level statistical tests (3-seed mean |log10(P_hat) - log10(P_true)| per query)
        pf_true = np.asarray(per_seed_npz[0][f"{pfx}pf_true"], dtype=np.float64)
        tail_mask = (pf_true >= 1e-6) & (pf_true <= 1e-4)
        log_true = np.log10(np.clip(pf_true, 1e-12, 1.0))

        def _mean_query_lre(mname: str) -> np.ndarray:
            errs = []
            for npz in per_seed_npz:
                p_hat = np.asarray(npz[f"{pfx}pred_{mname}"], dtype=np.float64)
                errs.append(np.abs(np.log10(np.clip(p_hat, 1e-12, 1.0)) - log_true))
            return np.mean(np.stack(errs, axis=0), axis=0)

        err_ld = _mean_query_lre("ld_full")
        baselines_only = [m for m in methods if m not in ("ld_full", "ld_warmup", "ld_single_head")]
        strongest_bl = min(baselines_only, key=lambda m: method_stats[m]["lre_1e-6_1e-4"]["mean"])

        tests: dict[str, Any] = {}
        for m in baselines_only + [opt for opt in ("ld_warmup", "ld_single_head") if opt in methods]:
            err_b = _mean_query_lre(m)
            w_all = wilcoxon(err_b, err_ld, alternative="greater")
            t_all = ttest_rel(err_b, err_ld, alternative="greater")
            w_tail = wilcoxon(err_b[tail_mask], err_ld[tail_mask], alternative="greater")
            tests[m] = {
                "wilcoxon_p_all": float(w_all.pvalue),
                "ttest_p_all": float(t_all.pvalue),
                "wilcoxon_p_tail": float(w_tail.pvalue),
                "n_all": int(len(pf_true)),
                "n_tail": int(np.sum(tail_mask)),
            }

        out["benchmarks"][bench] = {
            "methods": method_stats,
            "is_certification": is_stats,
            "strongest_baseline": strongest_bl,
            "paired_tests_vs_ld_full": tests,
        }

        sb = strongest_bl
        ld_t = method_stats["ld_full"]["lre_1e-6_1e-4"]
        sb_t = method_stats[sb]["lre_1e-6_1e-4"]
        print(
            f"=== {bench.upper()} (3-seed) | LD-Full LRE_tail={ld_t['mean']:.4f}+/-{ld_t['std']:.4f} "
            f"vs {sb}={sb_t['mean']:.4f}+/-{sb_t['std']:.4f} | "
            f"Wilcoxon p_all={tests[sb]['wilcoxon_p_all']:.2e}, p_tail={tests[sb]['wilcoxon_p_tail']:.2e} ==="
        )

    out_path = Path("results") / "multiseed_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,142,242")
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not args.aggregate_only:
        for s in seeds:
            run_seed(s, cpu_threads=int(args.cpu_threads), resume=not args.no_resume)
    if args.aggregate_only or set([42, 142, 242]).issubset(set(seeds)):
        aggregate_multiseed([42, 142, 242])


if __name__ == "__main__":
    main()
