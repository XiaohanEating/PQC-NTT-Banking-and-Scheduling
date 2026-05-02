"""Block 2 (B2): leave-one-out ablation. Block 3 (B3): banking heatmap.

B2: ablate each component:
  S1: Full (conflict_aware + stage_aware)
  S2: -no-scheduling (naive scheduler + stage_aware banking)
  S3: -no-banking    (conflict_aware scheduler + natural banking)
  S4: -no-reorder    (greedy_list + stage_aware) — same as full mostly, but tests reorder
  S5: only natural   (naive + natural)
  S6: only cyclic    (naive + cyclic)
  S7: greedy without bank-port constraints (naive)  — same as S5 by design
  S8: random valid butterfly grouping (random reorder + greedy_list + stage_aware)

Configurations from plan: P=4 B=8 R=2, P=8 B=16 R=2, P=16 B=32 R=2.
Kernels: all four.

Success criterion (from plan):
  - Removing conflict-aware scheduling increases cycles or conflicts ≥20%
  - Removing stage-aware banking reduces eff_par ≥10% for high-P configs
  - Full method dominates random and unconstrained schedulers
"""
from __future__ import annotations
import itertools
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ntt_params import MLKEM_NTT, MLKEM_INTT, MLDSA_NTT, MLDSA_INTT, ALL_KERNELS
from src.evaluator import evaluate_kernel
from src.dependence_graph import enumerate_butterflies
from src.banking import get_banking
from src.scheduler import SCHEDULERS as SCHED_FNS, schedule_greedy_list, evaluate, latency_estimate, area_proxy

ABLATIONS = {
    "S1_full":             ("conflict_aware", "stage_aware"),
    "S2_no_scheduling":    ("naive",          "stage_aware"),
    "S3_no_banking":       ("conflict_aware", "natural"),
    "S4_greedy_no_reorder":("greedy_list",    "stage_aware"),
    "S5_natural_only":     ("naive",          "natural"),
    "S6_cyclic_only":      ("naive",          "cyclic"),
    "S7_block_only":       ("naive",          "block"),
    # S8 random handled separately
}

CONFIGS = [(4, 8, 2), (8, 16, 2), (16, 32, 2),
           (4, 8, 1), (8, 16, 1), (16, 32, 1)]  # add R=1 for ablation impact


def schedule_random_reorder(butterflies, P, bank_fn, B, R, seed=0):
    """Random valid butterfly grouping: shuffle within stage then greedy-pack."""
    rng = random.Random(seed)
    bfs = list(butterflies)
    rng.shuffle(bfs)
    return schedule_greedy_list(bfs, P, bank_fn, B, R)


def evaluate_random(kernel, P, B, R, seed):
    bank_fn = get_banking("stage_aware", kernel, B)
    stages = enumerate_butterflies(kernel)
    total_cycles = total_confl = total_acc = total_bf = 0
    for s, bfs in enumerate(stages):
        cycles = schedule_random_reorder(bfs, P, bank_fn, B, R, seed=seed + s)
        m = evaluate(cycles, bank_fn, B, R)
        total_cycles += m["scheduled_cycles"]
        total_confl += m["bank_conflicts"]
        total_acc += m["total_accesses"]
        total_bf += m["total_butterflies"]
    return {
        "kernel": kernel.name, "P": P, "B": B, "R": R,
        "banking": "stage_aware", "scheduler": f"random_{seed}",
        "scheduled_cycles": total_cycles,
        "total_butterflies": total_bf,
        "bank_conflicts": total_confl,
        "total_accesses": total_acc,
        "effective_parallelism": total_bf / total_cycles if total_cycles else 0,
        "estimated_latency": latency_estimate(total_cycles),
        "area_proxy": area_proxy(P, B, R),
    }


def run_block2(out_dir: Path) -> dict:
    rows = []
    print("Running Block 2 ablation...")
    t0 = time.time()
    for kernel in ALL_KERNELS:
        for (P, B, R) in CONFIGS:
            for tag, (sched, bank) in ABLATIONS.items():
                m = evaluate_kernel(kernel, P=P, B=B, R=R,
                                    banking_name=bank, scheduler_name=sched)
                m.pop("per_stage", None)
                m["ablation"] = tag
                rows.append(m)
            # Random ablations (3 seeds, average)
            for seed in (1, 2, 3):
                m = evaluate_random(kernel, P, B, R, seed)
                m["ablation"] = f"S8_random_seed{seed}"
                rows.append(m)
    elapsed = time.time() - t0

    out = {
        "block": "B2",
        "n_configs": len(rows),
        "elapsed_s": round(elapsed, 2),
        "rows": rows,
    }
    (out_dir / "b2_ablation.json").write_text(json.dumps(out, indent=2))
    print(f"Saved: b2_ablation.json  ({len(rows)} rows, {elapsed:.1f}s)")
    return out


def check_b2_criteria(rows) -> dict:
    """Verify ablation success criteria."""
    summary = {}
    for kernel in ("mlkem_ntt", "mlkem_intt", "mldsa_ntt", "mldsa_intt"):
        ks = {}
        for (P, B, R) in CONFIGS:
            kp = {}
            cfg_rows = [r for r in rows if r["kernel"] == kernel and r["P"] == P
                        and r["B"] == B and r["R"] == R]
            full = next(r for r in cfg_rows if r["ablation"] == "S1_full")
            kp["full_cycles"] = full["scheduled_cycles"]
            kp["full_eff_par"] = round(full["effective_parallelism"], 3)
            for tag in ABLATIONS:
                if tag == "S1_full":
                    continue
                ab = next(r for r in cfg_rows if r["ablation"] == tag)
                cyc_delta = ab["scheduled_cycles"] - full["scheduled_cycles"]
                eff_par_delta = full["effective_parallelism"] - ab["effective_parallelism"]
                kp[tag] = {
                    "cycles": ab["scheduled_cycles"],
                    "cycles_pct_increase": round(cyc_delta / max(1, full["scheduled_cycles"]) * 100, 2),
                    "eff_par": round(ab["effective_parallelism"], 3),
                    "eff_par_drop_pct": round(eff_par_delta / max(1e-9, full["effective_parallelism"]) * 100, 2),
                }
            # Random average
            random_rows = [r for r in cfg_rows if r["ablation"].startswith("S8_random")]
            if random_rows:
                avg_cyc = sum(r["scheduled_cycles"] for r in random_rows) / len(random_rows)
                avg_par = sum(r["effective_parallelism"] for r in random_rows) / len(random_rows)
                kp["S8_random_avg"] = {
                    "cycles": round(avg_cyc, 1),
                    "eff_par": round(avg_par, 3),
                    "full_dominates": avg_cyc >= full["scheduled_cycles"],
                }
            ks[f"P{P}_B{B}_R{R}"] = kp
        summary[kernel] = ks
    return summary


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    out = run_block2(out_dir)
    crit = check_b2_criteria(out["rows"])
    (out_dir / "b2_criteria.json").write_text(json.dumps(crit, indent=2))
    print("Saved: b2_criteria.json")
