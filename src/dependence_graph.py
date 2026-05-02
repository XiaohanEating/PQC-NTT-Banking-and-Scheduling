"""Dependence graph for NTT/INTT butterfly operations.

Each NTT stage performs n/2 independent butterfly operations.
Within a stage, butterflies are independent (no read-after-write across butterflies).
Between stages, butterfly outputs feed butterfly inputs at the next stage.

A single butterfly Bf at stage `s`, length `len`, group `g`, offset `j` reads
indices (g*2*len + j) and (g*2*len + j + len) and writes back to the same indices.

This module enumerates all butterflies for a given KernelParams.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

from .ntt_params import KernelParams


@dataclass(frozen=True)
class Butterfly:
    stage: int   # 0..num_stages-1
    bf_idx: int  # 0..n/2-1 within the stage
    addr_a: int  # smaller-index coefficient location
    addr_b: int  # larger-index coefficient location (addr_a + length)
    length: int  # butterfly stride at this stage


def enumerate_butterflies(params: KernelParams) -> List[List[Butterfly]]:
    """Return list-of-lists: stages[s] -> butterflies in stage s."""
    n = params.n
    stages: List[List[Butterfly]] = []
    for s, length in enumerate(params.stage_lens):
        bfs: List[Butterfly] = []
        idx = 0
        # Number of butterflies = n/2; arranged in groups of `length`,
        # with 2*length elements per group.
        start = 0
        while start < n:
            for j in range(start, start + length):
                bfs.append(Butterfly(stage=s, bf_idx=idx,
                                     addr_a=j, addr_b=j + length,
                                     length=length))
                idx += 1
            start += 2 * length
        assert len(bfs) == n // 2, (params.name, s, len(bfs))
        stages.append(bfs)
    return stages
