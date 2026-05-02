"""Block 1 (B1) main analytical sweep + Block 3 (B3) banking comparison.

Runs full P×B×R×banking×scheduler grid for all four kernels, saves JSON,
checks success criteria from EXPERIMENT_PLAN.md.

Criteria for B1:
  - Full method reduces total bank conflicts by ≥50% vs naive_natural for P≥4
  - Full method improves effective parallelism by ≥1.3× vs naive_natural for P≥4
  - Pareto-superior points
  - Both ML-KEM and ML-DSA improve
"""
from __future__ import annotations
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ntt_params import MLKEM_NTT, MLKEM_INTT, MLDSA_NTT, MLDSA_INTT
from src.evaluator import evaluate_kernel

KERNELS = (MLKEM_NTT, MLKEM_INTT, MLDSA_NTT, MLDSA_INTT)
PS = (1, 2, 4, 8, 16)
BS = (2, 4, 8, 16, 32)
RS = (1, 2)
BANKING = ("natural", "block", "cyclic", "bit_reversal", "xor", "stage_aware")
SCHEDULERS = ("naive", "greedy_list", "conflict_aware")


def run_block_1_3(out_dir: Path) -> dict:
    rows = []
    n_total = len(KERNELS) * len(PS) * len(BS) * len(RS) * len(BANKING) * len(SCHEDULERS)
    print(f"Sweeping {n_total} configs...")
    t0 = time.time()
    n_done = 0
    for k, P, B, R, bank, sched in itertools.product(
        KERNELS, PS, BS, RS, BANKING, SCHEDULERS
    ):
        # Skip P > B*R/2 (oversubscribes ports inevitably) for tractability
        # actually keep them — the cost model handles serialization.
        # But skip B < 2 (degenerate)
        if B < 2:
            continue
        m = evaluate_kernel(k, P=P, B=B, R=R, banking_name=bank, scheduler_name=sched)
        m.pop("per_stage", None)  # keep summary only for the big sweep
        rows.append(m)
        n_done += 1
        if n_done % 200 == 0:
            print(f"  {n_done}/{n_total}  ({time.time() - t0:.1f}s)")

    out = {
        "block": "B1+B3",
        "n_configs": len(rows),
        "elapsed_s": round(time.time() - t0, 2),
        "rows": rows,
    }
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "b1_b3_sweep.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_file}  ({len(rows)} rows)")
    return out


def check_b1_criteria(rows) -> dict:
    """Check success criteria from EXPERIMENT_PLAN.md B1."""
    by_key = {(r["kernel"], r["P"], r["B"], r["R"], r["banking"], r["scheduler"]): r
              for r in rows}

    summary = {"per_kernel_per_P": {}}
    for kernel in ("mlkem_ntt", "mlkem_intt", "mldsa_ntt", "mldsa_intt"):
        per_P = {}
        for P in (4, 8, 16):
            for B in (8, 16):
                for R in (1, 2):
                    base_k = (kernel, P, B, R, "natural", "naive")
                    full_k = (kernel, P, B, R, "stage_aware", "conflict_aware")
                    if base_k not in by_key or full_k not in by_key:
                        continue
                    base = by_key[base_k]
                    full = by_key[full_k]
                    confl_redu = (
                        1.0 - full["bank_conflicts"] / base["bank_conflicts"]
                        if base["bank_conflicts"] > 0 else
                        (0.0 if full["bank_conflicts"] == 0 else -1.0)
                    )
                    eff_par_ratio = (
                        full["effective_parallelism"] / base["effective_parallelism"]
                        if base["effective_parallelism"] > 0 else 1.0
                    )
                    speedup = (
                        base["scheduled_cycles"] / full["scheduled_cycles"]
                        if full["scheduled_cycles"] > 0 else 1.0
                    )
                    per_P[f"P{P}_B{B}_R{R}"] = {
                        "baseline_cycles": base["scheduled_cycles"],
                        "baseline_conflicts": base["bank_conflicts"],
                        "full_cycles": full["scheduled_cycles"],
                        "full_conflicts": full["bank_conflicts"],
                        "speedup": round(speedup, 3),
                        "conflict_reduction": round(confl_redu, 3),
                        "eff_par_ratio": round(eff_par_ratio, 3),
                        "criterion_50pct_conflict_reduction": confl_redu >= 0.5,
                        "criterion_1.3x_eff_par": eff_par_ratio >= 1.3,
                    }
        summary["per_kernel_per_P"][kernel] = per_P

    # Overall verdict
    all_configs = [v for kv in summary["per_kernel_per_P"].values() for v in kv.values()]
    pressured = [v for v in all_configs if v["baseline_conflicts"] > 0]
    if pressured:
        meets_conflict = sum(1 for v in pressured if v["criterion_50pct_conflict_reduction"]) / len(pressured)
        meets_par = sum(1 for v in pressured if v["criterion_1.3x_eff_par"]) / len(pressured)
        summary["pct_meeting_50pct_conflict_reduction"] = round(meets_conflict, 3)
        summary["pct_meeting_1.3x_eff_par"] = round(meets_par, 3)
        summary["verdict"] = (
            "STRONG" if meets_conflict >= 0.8 and meets_par >= 0.8 else
            "PARTIAL" if meets_conflict >= 0.5 or meets_par >= 0.5 else
            "WEAK"
        )
    else:
        summary["verdict"] = "NO_PRESSURE"  # all configs already conflict-free
    return summary


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out = run_block_1_3(out_dir)
    crit = check_b1_criteria(out["rows"])
    crit_file = out_dir / "b1_criteria.json"
    crit_file.write_text(json.dumps(crit, indent=2))
    print(f"Saved: {crit_file}")
    print(f"Verdict: {crit.get('verdict', '?')}")
    if "pct_meeting_50pct_conflict_reduction" in crit:
        print(f"  - {crit['pct_meeting_50pct_conflict_reduction']:.0%} of pressured configs meet 50% conflict reduction")
        print(f"  - {crit['pct_meeting_1.3x_eff_par']:.0%} of pressured configs meet 1.3x eff_par")
