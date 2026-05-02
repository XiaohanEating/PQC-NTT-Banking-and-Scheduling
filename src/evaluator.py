"""Top-level analytical evaluator that combines scheduler + banking + cost model.

evaluate_kernel(kernel, P, B, R, banking_name, scheduler_name) ->
   dict with all metrics aggregated across NTT stages.
"""
from __future__ import annotations
from typing import Dict, List

from .banking import get_banking
from .dependence_graph import enumerate_butterflies
from .ntt_params import KernelParams
from .scheduler import SCHEDULERS, evaluate, latency_estimate, area_proxy


def evaluate_kernel(
    kernel: KernelParams, P: int, B: int, R: int,
    banking_name: str, scheduler_name: str,
    arith_pipeline_depth: int = 6,
) -> Dict:
    bank_fn = get_banking(banking_name, kernel, B)
    sched_fn = SCHEDULERS[scheduler_name]
    stages_bfs = enumerate_butterflies(kernel)

    per_stage: List[Dict] = []
    total_cycles = 0
    total_conflicts = 0
    total_accesses = 0
    total_butterflies = 0

    for s, bfs in enumerate(stages_bfs):
        cycles = sched_fn(bfs, P, bank_fn, B, R)
        m = evaluate(cycles, bank_fn, B, R)
        m["stage"] = s
        m["length"] = kernel.stage_lens[s]
        per_stage.append(m)
        total_cycles += m["scheduled_cycles"]
        total_conflicts += m["bank_conflicts"]
        total_accesses += m["total_accesses"]
        total_butterflies += m["total_butterflies"]

    eff_par = total_butterflies / total_cycles if total_cycles else 0.0
    util = 1.0 - (total_conflicts / total_accesses) if total_accesses else 0.0
    return {
        "kernel": kernel.name,
        "P": P, "B": B, "R": R,
        "banking": banking_name, "scheduler": scheduler_name,
        "scheduled_cycles": total_cycles,
        "total_butterflies": total_butterflies,
        "bank_conflicts": total_conflicts,
        "total_accesses": total_accesses,
        "effective_parallelism": eff_par,
        "conflict_free_utilization": util,
        "estimated_latency": latency_estimate(total_cycles, arith_pipeline_depth),
        "area_proxy": area_proxy(P, B, R),
        "adp": (total_cycles + arith_pipeline_depth) * area_proxy(P, B, R),
        "per_stage": per_stage,
    }
