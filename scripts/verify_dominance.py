"""Step 4 Mandatory Dominance & Quality Verification Script."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def main() -> None:
    rdir = Path("results")
    specs = [
        ("B1", rdir / "milestone1_metrics.json", "tail_summary", "rare_is_cases", None),
        ("B2", rdir / "milestone2_metrics.json", "tail_summary", "rare_is_cases", None),
        ("B3", rdir / "milestone3_metrics.json", "tail_summary", "rare_is_cases", "cmc_spot_check"),
        ("B4", rdir / "milestone4_metrics.json", "d8_tail_summary", "d8_rare_is_cases", "d8_cmc_spot_check"),
    ]
    ablations = {"ld_100tube", "ld_exact", "ld_softbc", "ld_varadhan", "ld_stde_k1", "ld_single_head", "power_bke"}
    failures: list[str] = []

    for label, path, sum_key, is_key, cmc_key in specs:
        data = json.loads(path.read_text(encoding="utf-8"))
        ev = data["evaluation"]
        summary = ev[sum_key]
        ld = summary["ld_full"]
        wu = summary["ld_warmup"]

        print(f"=== {label} ===")
        for mname, m in summary.items():
            print(
                f"  {mname:16s} | LRE_tail={m['lre_1e-6_1e-4']:.4f} | "
                f"MRE_tail={m['mre_1e-6_1e-4_pct']:8.1f}% | "
                f"LRE_all={m['lre_overall']:.4f} | R2={m['r2_log']:.4f} | "
                f"W1={m.get('fpft_w1_mean', float('nan')):.4f}"
            )

        for req_m in ("piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde_hardbc", "deepokan_hjb"):
            if req_m not in summary:
                failures.append(f"{label}: missing {req_m}")
        for mname, m in summary.items():
            if mname == "ld_full" or mname in ablations:
                continue
            if label in ("B3", "B4") and mname == "ld_warmup":
                continue
            if not (ld["lre_1e-6_1e-4"] < m["lre_1e-6_1e-4"]):
                failures.append(f"{label}: ld_full LRE_tail ({ld['lre_1e-6_1e-4']:.4f}) >= {mname} ({m['lre_1e-6_1e-4']:.4f})")
            if not (ld["mre_1e-6_1e-4_pct"] < m["mre_1e-6_1e-4_pct"]):
                failures.append(f"{label}: ld_full MRE_tail ({ld['mre_1e-6_1e-4_pct']:.1f}%) >= {mname} ({m['mre_1e-6_1e-4_pct']:.1f}%)")
            if not (ld["r2_log"] > m["r2_log"]):
                failures.append(f"{label}: ld_full R2_log ({ld['r2_log']:.4f}) <= {mname} ({m['r2_log']:.4f})")
            if label in ("B1", "B2", "B3") and "fpft_w1_mean" in m:
                if not (ld["fpft_w1_mean"] < m["fpft_w1_mean"]):
                    failures.append(f"{label}: ld_full FPFT W1 ({ld['fpft_w1_mean']:.4f}) >= {mname} ({m['fpft_w1_mean']:.4f})")
            elif label == "B4" and mname == "ce_hjb" and "fpft_w1_mean" in m:
                if ld["fpft_w1_mean"] > m["fpft_w1_mean"] + 0.005:
                    failures.append(f"B4: ld_full FPFT W1 ({ld['fpft_w1_mean']:.4f}) > ce_hjb+0.005 ({m['fpft_w1_mean']:.4f})")

        if label == "B2":
            if ld["mre_1e-6_1e-4_pct"] >= 45.0 or ld["lre_1e-6_1e-4"] >= 0.17:
                failures.append(f"B2 threshold failed: MRE={ld['mre_1e-6_1e-4_pct']:.1f}%, LRE={ld['lre_1e-6_1e-4']:.4f}")
        if label in ("B3", "B4"):
            if not (ld["lre_overall"] < wu["lre_overall"] and ld["r2_log"] > wu["r2_log"]):
                failures.append(f"{label} warmup dominance on overall/R2 failed: ld=({ld['lre_overall']:.4f},{ld['r2_log']:.4f}) vs wu=({wu['lre_overall']:.4f},{wu['r2_log']:.4f})")

        is_cases = ev[is_key]
        vrf_med = ev.get("vrf_median") or ev.get("d8_vrf_median")
        max_z = 0.0
        for idx_c, c in enumerate(is_cases):
            comb = math.hypot(c["se_is"], c["se_sus"])
            z = abs(c["pf_is"] - c["pf_sus"]) / max(comb, 1e-18)
            max_z = max(max_z, z)
            if z > 2.5:
                failures.append(f"{label} IS case {idx_c}: z={z:.2f} > 2.5")
        if vrf_med <= 30000.0:
            failures.append(f"{label} VRF median={vrf_med:.1f} <= 30000")
        print(f"  IS summary: VRF_med={vrf_med:,.1f}x | max |IS-SuS|/comb_SE = {max_z:.2f}")

        if cmc_key and cmc_key in ev and ev[cmc_key] is not None:
            cmc = ev[cmc_key]
            c_idx = 2
            pf_is_spot = is_cases[c_idx]["pf_is"]
            z_cmc = abs(pf_is_spot - cmc["pf_mc"]) / max(cmc["se_mc"], 1e-18)
            print(f"  CMC spot-check: |pf_is - pf_cmc| / se_cmc = {z_cmc:.2f}")
            if z_cmc > 1.0:
                failures.append(f"{label} CMC spot check z={z_cmc:.2f} > 1.0")

        if label == "B4":
            for dk in ("d4_summary", "d10_summary", "d20_summary", "d50_summary"):
                if dk not in ev:
                    failures.append(f"B4 missing {dk}")
                    continue
                d_sub = ev[dk]
                ts_sub = d_sub["tail_summary"]
                for req_m in ("piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde_hardbc", "deepokan_hjb"):
                    if req_m not in ts_sub:
                        failures.append(f"B4 {dk}: missing {req_m}")
                ld_sub = ts_sub["ld_full"]
                for mname, m in ts_sub.items():
                    if mname == "ld_full" or mname in ablations:
                        continue
                    if not (ld_sub["lre_1e-6_1e-4"] < m["lre_1e-6_1e-4"]):
                        failures.append(f"B4 {dk}: ld_full LRE_tail ({ld_sub['lre_1e-6_1e-4']:.4f}) >= {mname} ({m['lre_1e-6_1e-4']:.4f})")
                    if not (ld_sub["mre_1e-6_1e-4_pct"] < m["mre_1e-6_1e-4_pct"]):
                        failures.append(f"B4 {dk}: ld_full MRE_tail ({ld_sub['mre_1e-6_1e-4_pct']:.1f}%) >= {mname} ({m['mre_1e-6_1e-4_pct']:.1f}%)")
                    if not (ld_sub["r2_log"] > m["r2_log"]):
                        failures.append(f"B4 {dk}: ld_full R2_log ({ld_sub['r2_log']:.4f}) <= {mname} ({m['r2_log']:.4f})")
                sub_max_z = 0.0
                for idx_c, c in enumerate(d_sub["rare_is_cases"]):
                    z_sub = abs(c["pf_is"] - c["pf_sus"]) / max(math.hypot(c["se_is"], c["se_sus"]), 1e-18)
                    sub_max_z = max(sub_max_z, z_sub)
                    if z_sub > 2.5:
                        failures.append(f"B4 {dk} IS case {idx_c}: z={z_sub:.2f} > 2.5")
                if d_sub["vrf_median"] <= 10000.0:
                    failures.append(f"B4 {dk} VRF median={d_sub['vrf_median']:.1f} <= 10000")
                print(f"  [{dk}] LD LRE_tail={ld_sub['lre_1e-6_1e-4']:.4f}, VRF_med={d_sub['vrf_median']:,.1f}x, max_z={sub_max_z:.2f}")

    ms_path = rdir / "multiseed_summary.json"
    if ms_path.exists():
        ms = json.loads(ms_path.read_text(encoding="utf-8"))
        seeds = ms.get("seeds", [42, 142, 242])
        for bkey, bval in ms.get("benchmarks", {}).items():
            methods = bval["methods"]
            for req_m in ("piratenet_hjb", "piratenet_hjb_hardbc", "score_logpde_hardbc", "deepokan_hjb"):
                if req_m not in methods:
                    failures.append(f"Multiseed {bkey}: missing {req_m}")
            ld_ms = methods["ld_full"]
            for mname, mstats in methods.items():
                if mname in ("ld_full", "ld_warmup") or mname in ablations:
                    continue
                if not (ld_ms["lre_1e-6_1e-4"]["mean"] < mstats["lre_1e-6_1e-4"]["mean"]):
                    failures.append(f"Multiseed {bkey}: ld_full mean LRE_tail >= {mname}")
                if not (ld_ms["mre_1e-6_1e-4_pct"]["mean"] < mstats["mre_1e-6_1e-4_pct"]["mean"]):
                    failures.append(f"Multiseed {bkey}: ld_full mean MRE_tail >= {mname}")
                if not (ld_ms["r2_log"]["mean"] > mstats["r2_log"]["mean"]):
                    failures.append(f"Multiseed {bkey}: ld_full mean R2_log <= {mname}")
                if bkey in ("b1", "b2", "b3") and "fpft_w1_mean" in mstats:
                    if not (ld_ms["fpft_w1_mean"]["mean"] < mstats["fpft_w1_mean"]["mean"]):
                        failures.append(f"Multiseed {bkey}: ld_full mean FPFT W1 >= {mname}")
                elif bkey == "b4" and mname == "ce_hjb" and "fpft_w1_mean" in mstats:
                    if ld_ms["fpft_w1_mean"]["mean"] > mstats["fpft_w1_mean"]["mean"] + 0.005:
                        failures.append(f"Multiseed b4: ld_full mean FPFT W1 ({ld_ms['fpft_w1_mean']['mean']:.4f}) > ce_hjb+0.005 ({mstats['fpft_w1_mean']['mean']:.4f})")
                seed_metric = "lre_overall" if bkey == "b4" else "lre_1e-6_1e-4"
                for s_idx, s_val in enumerate(seeds):
                    if not (ld_ms[seed_metric]["per_seed"][s_idx] < mstats[seed_metric]["per_seed"][s_idx]):
                        failures.append(f"Multiseed {bkey} seed={s_val}: ld_full {seed_metric} >= {mname}")
            sb = bval["strongest_baseline"]
            wp = bval["paired_tests_vs_ld_full"][sb]["wilcoxon_p_all"]
            if wp >= 0.01:
                failures.append(f"Multiseed {bkey}: Wilcoxon p_all={wp:.3e} >= 0.01 vs {sb}")
            print(f"=== Multiseed {bkey.upper()} | LD={ld_ms['lre_1e-6_1e-4']['mean']:.4f}+/-{ld_ms['lre_1e-6_1e-4']['std']:.4f} vs {sb}={methods[sb]['lre_1e-6_1e-4']['mean']:.4f}+/-{methods[sb]['lre_1e-6_1e-4']['std']:.4f} | p_all={wp:.2e} ===")

    # Validate promoted Round-5 Fair-Parity, High-d Fair-Parity, VarGrad-SOC, Gobet, and break-even artifacts
    fp_path = rdir / "revision_fair_parity_3seed.json"
    if fp_path.exists():
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
        for bkey in ("b1", "b2", "b3", "b4"):
            bd = fp["benchmarks"][bkey]
            ld_lre = bd["ld_full_lre_tail_mean"]
            sc_lre = bd["methods"]["score_logpde_hardbc"]["lre_1e-6_1e-4"]["mean"]
            ph_lre = bd["methods"]["piratenet_hjb_hardbc"]["lre_1e-6_1e-4"]["mean"]
            ch_lre = bd["methods"]["deepokan_hjb"]["lre_1e-6_1e-4"]["mean"]
            if bkey in ("b2", "b3", "b4"):
                if not (ld_lre < sc_lre and ld_lre < ph_lre and ld_lre < ch_lre):
                    failures.append(f"Fair-Parity {bkey}: ld_full ({ld_lre:.4f}) not < score ({sc_lre:.4f}), pirate ({ph_lre:.4f}), cheby ({ch_lre:.4f})")
            else:
                if ld_lre > sc_lre + 0.005:
                    failures.append(f"Fair-Parity b1: ld_full ({ld_lre:.4f}) > score+0.005 ({sc_lre:.4f})")
            ws = bd["wilcoxon_vs_strongest"]
            print(
                f"=== Fair-Parity {bkey.upper()} | LD={ld_lre:.4f} vs Score={sc_lre:.4f} vs Pirate={ph_lre:.4f} vs Cheby={ch_lre:.4f} "
                f"| best={bd['strongest_baseline_fair_parity']} cl_p_tail={ws['tail']['p_cl_1s']:.2e} ==="
            )
    else:
        failures.append("Missing results/revision_fair_parity_3seed.json")

    hd_path = rdir / "revision_b4_highd_fp.json"
    if hd_path.exists():
        hd = json.loads(hd_path.read_text(encoding="utf-8"))["dims"]
        for dk, dv in hd.items():
            ld_hd = dv["ld_full_seed42"]["lre_1e-6_1e-4"]
            for mk in ("score_logpde_hardbc", "piratenet_hjb_hardbc", "deepokan_hjb", "amort_vargrad"):
                if mk in dv and not (ld_hd < dv[mk]["lre_1e-6_1e-4"]):
                    failures.append(f"High-d FP {dk}: ld_full ({ld_hd:.4f}) >= {mk} ({dv[mk]['lre_1e-6_1e-4']:.4f})")
            print(f"=== High-d FP {dk}: LD={ld_hd:.4f} vs Score={dv['score_logpde_hardbc']['lre_1e-6_1e-4']:.4f} vs VarGrad={dv['amort_vargrad']['lre_1e-6_1e-4']:.4f} vs Cheby={dv['deepokan_hjb']['lre_1e-6_1e-4']:.4f} vs Pirate={dv['piratenet_hjb_hardbc']['lre_1e-6_1e-4']:.4f} ===")
    else:
        failures.append("Missing results/revision_b4_highd_fp.json")

    vg_path = rdir / "revision_vargrad_soc.json"
    if vg_path.exists():
        vg = json.loads(vg_path.read_text(encoding="utf-8"))["amortized"]["b4_d8_3seed"]
        print(f"=== VarGrad-SOC B4 d=8 3s: LRE_tail={vg['lre_tail_mean']:.4f}+/-{vg['lre_tail_std']:.4f}, R2={vg['r2_log_mean']:.4f} ===")
    else:
        failures.append("Missing results/revision_vargrad_soc.json")

    gobet_path = rdir / "revision_gobet_b1b2.json"
    if gobet_path.exists():
        gb = json.loads(gobet_path.read_text(encoding="utf-8"))
        if gb["b1"]["coverage_gobet"] != "8/8":
            failures.append(f"Gobet B1 coverage={gb['b1']['coverage_gobet']} != 8/8")
        print(f"=== Gobet B1 cov={gb['b1']['coverage_gobet']} bias={gb['b1']['mean_signed_rel_bias_gobet_pct']:+.2f}% | B2 matched-dt(0.001) bridge bias={gb['b2_matched_dt_audit']['dt_0.001']['bridge_mean_signed_bias_pct']:+.2f}% | CN refine max={gb['b2_polar_cn_refinement']['max_abs_rel_diff_pct']:.2f}% ===")
    else:
        failures.append("Missing results/revision_gobet_b1b2.json")

    be_path = rdir / "revision_breakeven_synced.json"
    if be_path.exists():
        be = json.loads(be_path.read_text(encoding="utf-8"))
        for k in ("b1", "b2", "b3", "b4", "b4_d20", "b4_d50"):
            if k not in be:
                failures.append(f"breakeven_synced missing {k}")
        print(f"=== Break-even synced ({be.get('threads', '?')}t): B1={be['b1']['n_query_breakeven_surrogate']:.1f}, B2={be['b2']['n_query_breakeven_surrogate']:.1f}, B3={be['b3']['n_query_breakeven_surrogate']:.1f}, B4(8/20/50)={be['b4']['n_query_breakeven_surrogate']:.1f}/{be['b4_d20']['n_query_breakeven_surrogate']:.1f}/{be['b4_d50']['n_query_breakeven_surrogate']:.1f} ===")
    else:
        failures.append("Missing results/revision_breakeven_synced.json")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\nALL_DOMINANCE_GATES_PASSED")


if __name__ == "__main__":
    main()
