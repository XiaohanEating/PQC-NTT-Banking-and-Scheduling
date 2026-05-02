"""Reference NTT/INTT in pure Python, byte-identical to PQClean.

The PQClean code uses Montgomery arithmetic. We reproduce the exact integer
operations (no normalization) so that randomized correctness tests can compare
output arrays element-wise against the C reference.
"""
from __future__ import annotations
from .ntt_params import (
    KYBER_Q, KYBER_ZETAS, KYBER_F,
    DILITHIUM_Q, DILITHIUM_ZETAS, DILITHIUM_F,
)

# ---------------- ML-KEM (Kyber) ----------------
KYBER_QINV = 62209  # (-q^-1) mod 2^16, actually q^-1 mod 2^16 = 62209


def _kyber_montgomery_reduce(a: int) -> int:
    """int32 -> int16 in {-q+1..q-1}, congruent to a*R^{-1} mod q where R=2^16."""
    # exact replica of PQClean montgomery_reduce
    a &= 0xFFFFFFFF
    if a >= 0x80000000:
        a -= 0x100000000
    t = (a * KYBER_QINV) & 0xFFFF
    if t >= 0x8000:
        t -= 0x10000
    t = (a - t * KYBER_Q) >> 16
    # signed shift in Python: behaves correctly because a-t*q is signed
    return t


def _kyber_barrett_reduce(a: int) -> int:
    """Barrett reduction returning result in (-q/2, q/2]."""
    v = ((1 << 26) + KYBER_Q // 2) // KYBER_Q  # = 20159
    t = (v * a + (1 << 25)) >> 26
    t = a - t * KYBER_Q
    # clamp to int16
    if t > 0x7FFF: t -= 0x10000
    if t < -0x8000: t += 0x10000
    return t


def _kyber_fqmul(a: int, b: int) -> int:
    return _kyber_montgomery_reduce(a * b)


def kyber_ntt(r: list[int]) -> list[int]:
    """In-style forward NTT matching PQClean PQCLEAN_MLKEM512_CLEAN_ntt."""
    r = list(r)
    k = 1
    length = 128
    while length >= 2:
        start = 0
        while start < 256:
            zeta = KYBER_ZETAS[k]
            k += 1
            for j in range(start, start + length):
                t = _kyber_fqmul(zeta, r[j + length])
                r[j + length] = r[j] - t
                r[j] = r[j] + t
            start = start + 2 * length
        length >>= 1
    return r


def kyber_invntt(r: list[int]) -> list[int]:
    r = list(r)
    k = 127
    length = 2
    while length <= 128:
        start = 0
        while start < 256:
            zeta = KYBER_ZETAS[k]
            k -= 1
            for j in range(start, start + length):
                t = r[j]
                r[j] = _kyber_barrett_reduce(t + r[j + length])
                r[j + length] = r[j + length] - t
                r[j + length] = _kyber_fqmul(zeta, r[j + length])
            start = start + 2 * length
        length <<= 1
    for j in range(256):
        r[j] = _kyber_fqmul(r[j], KYBER_F)
    return r


# ---------------- ML-DSA (Dilithium) ----------------
DILITHIUM_QINV = 58728449  # q^-1 mod 2^32


def _dsa_montgomery_reduce(a: int) -> int:
    """int64 -> int32, congruent to a * R^{-1} mod q, R = 2^32."""
    a &= 0xFFFFFFFFFFFFFFFF
    if a >= 0x8000000000000000:
        a -= 0x10000000000000000
    t = (a * DILITHIUM_QINV) & 0xFFFFFFFF
    if t >= 0x80000000:
        t -= 0x100000000
    t = (a - t * DILITHIUM_Q) >> 32
    return t


def dilithium_ntt(a: list[int]) -> list[int]:
    a = list(a)
    k = 0
    length = 128
    while length > 0:
        start = 0
        while start < 256:
            k += 1
            zeta = DILITHIUM_ZETAS[k]
            for j in range(start, start + length):
                t = _dsa_montgomery_reduce(zeta * a[j + length])
                a[j + length] = a[j] - t
                a[j] = a[j] + t
            start = start + 2 * length
        length >>= 1
    return a


def dilithium_invntt(a: list[int]) -> list[int]:
    a = list(a)
    k = 256
    length = 1
    while length < 256:
        start = 0
        while start < 256:
            k -= 1
            zeta = -DILITHIUM_ZETAS[k]
            for j in range(start, start + length):
                t = a[j]
                a[j] = t + a[j + length]
                a[j + length] = t - a[j + length]
                a[j + length] = _dsa_montgomery_reduce(zeta * a[j + length])
            start = start + 2 * length
        length <<= 1
    for j in range(256):
        a[j] = _dsa_montgomery_reduce(DILITHIUM_F * a[j])
    return a
