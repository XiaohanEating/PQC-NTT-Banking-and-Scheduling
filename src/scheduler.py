"""Schedulers + conflict / cost model.

A schedule for one stage is an ordered list of *cycles*; each cycle contains
up to P butterfly indices that are issued in the same cycle. Two operands
(addr_a, addr_b) of every butterfly require simultaneous access; with R ports
per bank, at most R reads/writes can land on each bank per cycle.

Schedulers
----------
- naive:      issue butterflies in their natural order, P at a time, regardless of conflicts.
- greedy_list: greedy list scheduling — at each cycle take the next P unscheduled butterflies
              that don't exceed bank-port capacity. (Conflict-aware, simple.)
- conflict_aware_grouping: PROPOSED. Pre-group butterflies by bank "color" so that
              every group of P butterflies uses 2P distinct bank-ports (when feasible),
              then issue one group per cycle.

Cost model
----------
- bank_conflicts: number of (cycle, bank) pairs where access count > R*<units in cycle>
- scheduled_cycles: total cycles for the stage
- effective_parallelism: butterflies / scheduled_cycles
- conflict_free_utilization: 1 - (conflicts / total accesses)
- estimated_latency: scheduled_cycles + arithmetic_pipeline_depth
- area_proxy: P * arith_area_per_unit + B * R * port_cost  (simple linear proxy)
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, List, Tuple

from .dependence_graph import Butterfly
from .ntt_params import KernelParams


@dataclass
class CycleStats:
    cycles: int
    conflicts: int
    accesses: int


# ---------- helpers ----------
def _bank_pressure(bf: Butterfly, bank_fn: Callable[[int, int], int]) -> Tuple[int, int]:
    return bank_fn(bf.addr_a, bf.stage), bank_fn(bf.addr_b, bf.stage)


def _cycle_feasible(
    cycle_butterflies: List[Butterfly], bf: Butterfly,
    bank_fn: Callable[[int, int], int], B: int, R: int,
) -> bool:
    """Return True if bf can be added to this cycle without exceeding R ports per bank."""
    counts = defaultdict(int)
    for x in cycle_butterflies:
        ba, bb = _bank_pressure(x, bank_fn)
        counts[ba] += 1
        counts[bb] += 1
    ba, bb = _bank_pressure(bf, bank_fn)
    counts[ba] += 1
    counts[bb] += 1
    return all(c <= R for c in counts.values())


# ---------- schedulers ----------
def schedule_naive(
    butterflies: List[Butterfly], P: int,
    bank_fn: Callable[[int, int], int], B: int, R: int,
) -> List[List[Butterfly]]:
    """Issue butterflies P at a time in natural order — ignore conflicts."""
    cycles = []
    for i in range(0, len(butterflies), P):
        cycles.append(butterflies[i:i + P])
    return cycles


def schedule_greedy_list(
    butterflies: List[Butterfly], P: int,
    bank_fn: Callable[[int, int], int], B: int, R: int,
) -> List[List[Butterfly]]:
    """Greedy: at each cycle, pick P butterflies from `remaining` that
    minimize the resulting max-bank-pressure (equivalent to minimizing the
    cycle's serialization stall ceil(max_pressure/R)).
    """
    remaining = list(butterflies)
    cycles: List[List[Butterfly]] = []
    while remaining:
        cyc: List[Butterfly] = []
        counts = defaultdict(int)
        # Greedy: at each step, scan remaining and pick the bf that keeps
        # max-pressure lowest. If many tie, prefer the earliest (stable).
        for _ in range(min(P, len(remaining))):
            best_idx = -1
            best_pressure = float("inf")
            for i, bf in enumerate(remaining):
                ba, bb = _bank_pressure(bf, bank_fn)
                # tentative pressure if we add bf
                p_a = counts[ba] + 1
                p_b = counts[bb] + (2 if ba == bb else 1)
                tentative_max = max(max(counts.values(), default=0), p_a, p_b)
                if tentative_max < best_pressure:
                    best_pressure = tentative_max
                    best_idx = i
                    if tentative_max <= 1:  # cannot improve further
                        break
            bf = remaining.pop(best_idx)
            cyc.append(bf)
            ba, bb = _bank_pressure(bf, bank_fn)
            counts[ba] += 1
            counts[bb] += 1
        cycles.append(cyc)
    return cycles


def schedule_conflict_aware(
    butterflies: List[Butterfly], P: int,
    bank_fn: Callable[[int, int], int], B: int, R: int,
) -> List[List[Butterfly]]:
    """Proposed: PRE-REORDER butterflies to interleave bank-pairs, then greedy-pack.

    Step 1: bin butterflies by canonical bank-pair (min(ba,bb), max(ba,bb)).
    Step 2: build a flat order that *round-robins* across bins so that consecutive
            butterflies tend to use disjoint banks.
    Step 3: feed this reordered list into greedy_list packing (port-budget aware).

    Net effect: when banking already separates partners, this matches greedy.
    When banking has collisions, the reorder spreads them across cycles.
    """
    bins: dict = defaultdict(list)
    for bf in butterflies:
        ba, bb = _bank_pressure(bf, bank_fn)
        key = (min(ba, bb), max(ba, bb))
        bins[key].append(bf)

    # Round-robin flatten (popping from each bin in turn)
    bin_keys = sorted(bins.keys())
    reordered: List[Butterfly] = []
    while any(bins[k] for k in bin_keys):
        for k in bin_keys:
            if bins[k]:
                reordered.append(bins[k].pop(0))

    return schedule_greedy_list(reordered, P, bank_fn, B, R)


SCHEDULERS = {
    "naive": schedule_naive,
    "greedy_list": schedule_greedy_list,
    "conflict_aware": schedule_conflict_aware,
}


# ---------- cost model ----------
def evaluate(
    cycles: List[List[Butterfly]],
    bank_fn: Callable[[int, int], int],
    B: int, R: int,
) -> dict:
    """Compute conflict and timing metrics for a schedule.

    Physical model: when an issued cycle has bank pressure > R on some bank,
    the hardware must serialize; that single issued cycle takes
    ceil(max_pressure / R) effective cycles. `bank_conflicts` is the total
    extra ports demanded across all banks/cycles.
    """
    total_conflicts = 0
    total_accesses = 0
    effective_cycles = 0
    for cyc in cycles:
        if not cyc:
            continue
        counts = defaultdict(int)
        for bf in cyc:
            ba, bb = _bank_pressure(bf, bank_fn)
            counts[ba] += 1
            counts[bb] += 1
            total_accesses += 2
        max_pressure = max(counts.values()) if counts else 0
        # extra ports demanded beyond R on every bank
        for c in counts.values():
            if c > R:
                total_conflicts += (c - R)
        # serialization stall: ceil(max_pressure / R)
        effective_cycles += -(-max_pressure // R)  # ceil div

    n_bf = sum(len(c) for c in cycles)
    issued_cycles = sum(1 for c in cycles if c)
    eff_par = n_bf / effective_cycles if effective_cycles else 0.0
    util = 1.0 - (total_conflicts / total_accesses) if total_accesses else 0.0
    return {
        "scheduled_cycles": effective_cycles,        # wall-clock with serialization
        "issued_cycles": issued_cycles,              # logical cycles emitted
        "total_butterflies": n_bf,
        "bank_conflicts": total_conflicts,
        "total_accesses": total_accesses,
        "effective_parallelism": eff_par,
        "conflict_free_utilization": util,
    }


def latency_estimate(scheduled_cycles: int, arith_pipeline_depth: int = 6) -> int:
    """Add a fixed pipeline latency tail to scheduled cycles."""
    return scheduled_cycles + arith_pipeline_depth


def area_proxy(P: int, B: int, R: int,
               area_per_butterfly: float = 1.0,
               area_per_port: float = 0.25) -> float:
    """Linear area proxy: P butterfly units + B*R memory ports."""
    return P * area_per_butterfly + B * R * area_per_port
