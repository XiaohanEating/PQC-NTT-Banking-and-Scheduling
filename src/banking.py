"""Memory banking strategies for NTT memory.

Each strategy maps an array index i in [0,n) -> bank id in [0,B).

Implemented:
  - natural:  bank(i) = i mod B
  - block:    bank(i) = i // (n//B)
  - cyclic:   bank(i) = i mod B (alias of natural — kept for completeness/clarity)
  - bit_reversal: bank(i) = bitreverse(i, log2(n)) mod B
  - xor:      bank(i) = (i ^ (i >> log2(B))) mod B  (XOR-based, classic anti-conflict mapping)
  - stage_aware: PROPOSED. For each NTT stage, choose a banking that minimizes pairwise
    bank collisions across the active butterfly partners.
    Concretely: at stage with length `len`, butterflies access pairs (j, j+len). For each
    parallel group of butterflies executed simultaneously, we want bank(j_k) and bank(j_k+len)
    all distinct (or maximally spread). We use a per-stage permutation σ_s so that
    bank_s(i) = base_bank(σ_s(i)), where base_bank is XOR or natural and σ_s is selected
    to break per-stage aliasing.

The stage-aware mapping must be *consistent* across stages for hardware feasibility, OR
the mapping is realized via a per-stage address transformation (e.g. an XOR mask
that depends on stage). We use the latter: bank(i, stage) = (i ^ mask_s) mod B
where mask_s is chosen per stage to spread accesses.
"""
from __future__ import annotations
from typing import Callable, Dict, Tuple
import math

from .ntt_params import KernelParams


def _bitreverse(i: int, bits: int) -> int:
    out = 0
    for _ in range(bits):
        out = (out << 1) | (i & 1)
        i >>= 1
    return out


def natural(n: int, B: int) -> Callable[[int, int], int]:
    return lambda i, stage: i % B


def block(n: int, B: int) -> Callable[[int, int], int]:
    block_size = max(1, n // B)
    return lambda i, stage: min(i // block_size, B - 1)


def cyclic(n: int, B: int) -> Callable[[int, int], int]:
    return lambda i, stage: i % B


def bit_reversal(n: int, B: int) -> Callable[[int, int], int]:
    bits = int(math.log2(n))
    bbits = int(math.log2(B))
    return lambda i, stage: _bitreverse(i, bits) & (B - 1)


def xor_banking(n: int, B: int) -> Callable[[int, int], int]:
    bbits = max(1, int(math.log2(B)))
    return lambda i, stage: (i ^ (i >> bbits)) & (B - 1)


def stage_aware(params: KernelParams, B: int) -> Callable[[int, int], int]:
    """Per-stage *non-linear* bank mapping that breaks partner-pair aliasing.

    Mapping: bank(i, s) = ( i + alpha_s * (i // length_s) ) mod B
    where alpha_s ∈ {1..B-1} is chosen per stage to maximize partner-pair
    bank distance and minimize collisions inside any P-butterfly group.

    For stage with butterfly length L:
      bank(j + L) - bank(j) = L + alpha_s   (mod B)
    Choose alpha_s so this is non-zero mod B. We enumerate and pick the
    alpha that minimizes total partner collisions (and tie-break by
    minimizing max-bank-pressure for a 4-butterfly stride window).
    """
    n = params.n
    plans: Dict[int, int] = {}
    for s, length in enumerate(params.stage_lens):
        best = (B + 1, 0, 0)  # (collisions, secondary, alpha)
        for alpha in range(B):
            collisions = 0
            for bf in range(n // 2):
                group = bf // length
                j = group * 2 * length + (bf % length)
                a, b = j, j + length
                ba = (a + alpha * (a // length)) & (B - 1)
                bb = (b + alpha * (b // length)) & (B - 1)
                if ba == bb:
                    collisions += 1
            # secondary: max bank pressure across consecutive 4 butterflies
            max_p = 0
            for start_bf in range(0, n // 2, 4):
                cnt = [0] * B
                for k in range(start_bf, min(start_bf + 4, n // 2)):
                    group = k // length
                    j = group * 2 * length + (k % length)
                    ba = (j + alpha * (j // length)) & (B - 1)
                    bb = ((j + length) + alpha * ((j + length) // length)) & (B - 1)
                    cnt[ba] += 1
                    cnt[bb] += 1
                if max(cnt) > max_p:
                    max_p = max(cnt)
            score = (collisions, max_p, alpha)
            if score < best:
                best = score
        plans[s] = best[2]

    def fn(i, stage):
        length = params.stage_lens[stage]
        alpha = plans[stage]
        return (i + alpha * (i // length)) & (B - 1)
    return fn


# Registry --------------------------------------------------------------------
def get_banking(name: str, params: KernelParams, B: int) -> Callable[[int, int], int]:
    name = name.lower()
    if name == "natural":
        return natural(params.n, B)
    if name == "block":
        return block(params.n, B)
    if name == "cyclic":
        return cyclic(params.n, B)
    if name == "bit_reversal":
        return bit_reversal(params.n, B)
    if name == "xor":
        return xor_banking(params.n, B)
    if name == "stage_aware":
        return stage_aware(params, B)
    raise ValueError(f"unknown banking: {name}")


BANKING_NAMES = ("natural", "block", "cyclic", "bit_reversal", "xor", "stage_aware")
