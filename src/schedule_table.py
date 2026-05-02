"""Build a flat HLS-friendly schedule table from (kernel, P, B, R, banking, scheduler).

Output table format: list of butterfly records, in cycle order.

Each record:
  in_bank_a, in_slot_a   # source operand A (bank index in [0,B), slot in [0,N/B))
  in_bank_b, in_slot_b   # source operand B
  out_bank_a, out_slot_a # destination of A (in next-stage layout)
  out_bank_b, out_slot_b # destination of B
  zeta                   # twiddle (the actual int value used by PQClean's fqmul)
  stage                  # for debug

Per stage we choose `bank_s(i)` from a banking strategy. The slot is computed by
rank within the same bank (so slot is always unique). `layouts[s][i] = (bank, slot)`
gives the physical placement of logical index i at the start of stage s
(equivalently, at the end of stage s-1).

For naive baseline with natural banking: bank_s(i) == i mod B for every s →
all layouts are identical → ping-pong is functionally a no-op (data still moves
to the other buffer to keep the HLS structure identical to the full kernel).

For the full method: bank_s differs across stages → ping-pong realizes per-stage
stage-aware banking via the schedule table itself, no runtime permutation needed.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, List, Tuple

from .banking import get_banking
from .dependence_graph import enumerate_butterflies
from .ntt_params import KernelParams, KYBER_ZETAS, DILITHIUM_ZETAS
from .scheduler import SCHEDULERS


@dataclass
class TableEntry:
    in_bank_a: int
    in_slot_a: int
    in_bank_b: int
    in_slot_b: int
    out_bank_a: int
    out_slot_a: int
    out_bank_b: int
    out_slot_b: int
    zeta: int
    stage: int


def _build_layouts(kernel: KernelParams, B: int,
                   bank_fn: Callable[[int, int], int]) -> List[dict]:
    """Return layouts[s] = {logical_i: (bank, slot)} for stages 0..num_stages.

    Slot is the rank of i among logical indices sharing its bank, in increasing-i order.
    For natural banking this collapses to slot = i // B.
    """
    layouts = []
    for s in range(kernel.num_stages + 1):
        # Use bank function for entry of stage s; final layout (s == num_stages)
        # uses last stage's bank fn as its "out" layout.
        s_eff = min(s, kernel.num_stages - 1)
        layout = {}
        bank_to_slot = [0] * B
        for i in range(kernel.n):
            b = bank_fn(i, s_eff)
            layout[i] = (b, bank_to_slot[b])
            bank_to_slot[b] += 1
        # Sanity: every bank holds exactly N/B elements
        assert all(c == kernel.n // B for c in bank_to_slot), \
            f"unbalanced layout at stage {s}: {bank_to_slot}"
        layouts.append(layout)
    return layouts


def _compute_alphas_per_stage(kernel: KernelParams, B: int) -> List[int]:
    """Re-derive the alphas the stage_aware planner picks, for codegen export."""
    alphas = []
    for s, length in enumerate(kernel.stage_lens):
        best = (B + 1, 0)
        for alpha in range(B):
            col = 0
            for bf in range(kernel.n // 2):
                group = bf // length
                j = group * 2 * length + (bf % length)
                a, b = j, j + length
                ba = (a + alpha * (a // length)) & (B - 1)
                bb = (b + alpha * (b // length)) & (B - 1)
                if ba == bb:
                    col += 1
            if (col, alpha) < best:
                best = (col, alpha)
        alphas.append(best[1])
    return alphas


def _zeta_for_butterfly(kernel: KernelParams, stage: int, bf_in_stage: int) -> int:
    """Twiddle value used by PQClean's NTT for this butterfly position."""
    # PQClean iterates: k starts at 1 (Kyber) or 0 (Dilithium), increments once
    # per *group* (one zeta per group of `length` butterflies).
    length = kernel.stage_lens[stage]
    group_in_stage = bf_in_stage // length
    if kernel.family == "mlkem":
        # k = (sum of groups in earlier stages) + group_in_stage + 1 (Kyber starts at k=1)
        k = 1
        for s2 in range(stage):
            k += kernel.n // (2 * kernel.stage_lens[s2])  # number of groups at stage s2
        k += group_in_stage
        return KYBER_ZETAS[k] if kernel.direction == "forward" else KYBER_ZETAS[127 - k + 1]
    else:  # mldsa
        # Dilithium: ++k before use, k starts at 0 → first zeta accessed is zetas[1]
        k = 0
        for s2 in range(stage):
            k += kernel.n // (2 * kernel.stage_lens[s2])
        k += group_in_stage + 1
        return DILITHIUM_ZETAS[k] if kernel.direction == "forward" else -DILITHIUM_ZETAS[256 - k]


def build_schedule_table(
    kernel: KernelParams, P: int, B: int, R: int,
    banking_name: str, scheduler_name: str,
) -> Tuple[List[TableEntry], dict]:
    """Build flat schedule table + metadata for HLS codegen."""
    bank_fn = get_banking(banking_name, kernel, B)
    sched_fn = SCHEDULERS[scheduler_name]
    stages_bfs = enumerate_butterflies(kernel)
    layouts = _build_layouts(kernel, B, bank_fn)

    table: List[TableEntry] = []
    issued_cycles_per_stage = []
    for s, bfs in enumerate(stages_bfs):
        cycles = sched_fn(bfs, P, bank_fn, B, R)
        issued_cycles_per_stage.append(len(cycles))
        for cyc in cycles:
            for bf in cyc:
                in_a = layouts[s][bf.addr_a]
                in_b = layouts[s][bf.addr_b]
                out_a = layouts[s + 1][bf.addr_a]
                out_b = layouts[s + 1][bf.addr_b]
                # bf_idx within stage tells us which group → which zeta
                z = _zeta_for_butterfly(kernel, s, bf.bf_idx)
                table.append(TableEntry(
                    in_bank_a=in_a[0], in_slot_a=in_a[1],
                    in_bank_b=in_b[0], in_slot_b=in_b[1],
                    out_bank_a=out_a[0], out_slot_a=out_a[1],
                    out_bank_b=out_b[0], out_slot_b=out_b[1],
                    zeta=z, stage=s,
                ))

    meta = {
        "kernel": kernel.name,
        "P": P, "B": B, "R": R,
        "banking": banking_name, "scheduler": scheduler_name,
        "table_size": len(table),
        "n_stages": kernel.num_stages,
        "stage_lens": list(kernel.stage_lens),
        "issued_cycles_per_stage": issued_cycles_per_stage,
        "input_layout": [layouts[0][i] for i in range(kernel.n)],
        "output_layout": [layouts[-1][i] for i in range(kernel.n)],
    }
    return table, meta
