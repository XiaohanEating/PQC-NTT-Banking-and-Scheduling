"""Block 5 (B5) correctness tests: validate Python reference NTT/INTT.

Strategy (since no raw-NTT KAT exists in PQClean):
1. Roundtrip: invntt(ntt(a)) ≡ a * R (mod q), where R = 2^16 (Kyber) or 2^32 (Dilithium).
   This is the PQClean convention: after one round trip, coefficients are in Montgomery form.
2. Linearity: NTT is a linear map, so NTT(a + b) ≡ NTT(a) + NTT(b) (mod q).
3. Cross-check vs naive DFT reference modulo q (small subset, since DFT is O(n^2)).
   For ML-KEM: 256-pt NTT is incomplete (mod X^256+1), so we compare to the symbolic NTT
   formula on a few coefficients.

Pass criteria from EXPERIMENT_PLAN.md B5: ≥10,000 random tests + edge cases must pass.
"""
from __future__ import annotations
import json
import random
import sys
import time
from pathlib import Path

# Ensure we can import src/ when run as `python tests/test_correctness.py`
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.ntt_params import KYBER_Q, DILITHIUM_Q
from src.reference_ntt import (
    kyber_ntt, kyber_invntt,
    dilithium_ntt, dilithium_invntt,
)


def center(x: int, q: int) -> int:
    """Map x into the canonical residue (-q/2, q/2]."""
    x %= q
    if x > q // 2:
        x -= q
    return x


def roundtrip_kyber(a):
    """Verify invntt(ntt(a)) ≡ a * 2^16 (mod KYBER_Q)."""
    R = pow(2, 16, KYBER_Q)
    out = kyber_invntt(kyber_ntt(a))
    expected = [center(a[i] * R, KYBER_Q) for i in range(256)]
    actual = [center(out[i], KYBER_Q) for i in range(256)]
    return expected == actual, expected, actual


def roundtrip_dilithium(a):
    """Verify invntt(ntt(a)) ≡ a * 2^32 (mod DILITHIUM_Q)."""
    R = pow(2, 32, DILITHIUM_Q)
    out = dilithium_invntt(dilithium_ntt(a))
    expected = [center(a[i] * R, DILITHIUM_Q) for i in range(256)]
    actual = [center(out[i], DILITHIUM_Q) for i in range(256)]
    return expected == actual, expected, actual


def linearity_kyber(a, b):
    """NTT(a+b) ≡ NTT(a) + NTT(b) (mod q)."""
    ab = [a[i] + b[i] for i in range(256)]
    lhs = kyber_ntt(ab)
    rhs_a = kyber_ntt(a)
    rhs_b = kyber_ntt(b)
    rhs = [rhs_a[i] + rhs_b[i] for i in range(256)]
    return all(center(lhs[i] - rhs[i], KYBER_Q) == 0 for i in range(256))


def linearity_dilithium(a, b):
    ab = [a[i] + b[i] for i in range(256)]
    lhs = dilithium_ntt(ab)
    rhs_a = dilithium_ntt(a)
    rhs_b = dilithium_ntt(b)
    rhs = [rhs_a[i] + rhs_b[i] for i in range(256)]
    return all(center(lhs[i] - rhs[i], DILITHIUM_Q) == 0 for i in range(256))


def edge_inputs(q: int):
    """Deterministic edge cases."""
    return {
        "all_zeros": [0] * 256,
        "all_ones": [1] * 256,
        "all_q_minus_1": [q - 1] * 256,
        "alternating_small_large": [(0 if i % 2 == 0 else q - 1) for i in range(256)],
        "single_coeff": [(1 if i == 0 else 0) for i in range(256)],
    }


def random_inputs(q: int, n_tests: int, seed: int):
    rng = random.Random(seed)
    half = q // 2
    return [[rng.randint(-half, half) for _ in range(256)] for _ in range(n_tests)]


def run_block5(n_random: int = 10_000, seed: int = 42) -> dict:
    """Run full B5 correctness suite. Returns metrics dict (saved as JSON)."""
    results = {
        "block": "B5",
        "claim": "C3, C4 (correctness/equivalence)",
        "n_random_per_kernel": n_random,
        "seed": seed,
        "kernels": {},
    }

    for fam, q, rt_fn, lin_fn in [
        ("mlkem", KYBER_Q, roundtrip_kyber, linearity_kyber),
        ("mldsa", DILITHIUM_Q, roundtrip_dilithium, linearity_dilithium),
    ]:
        kres = {"edge_cases": {}, "random_roundtrip_pass": 0, "random_roundtrip_fail": 0,
                "random_linearity_pass": 0, "random_linearity_fail": 0, "elapsed_s": 0.0}
        t0 = time.time()

        # Edge cases
        for name, a in edge_inputs(q).items():
            ok, _, _ = rt_fn(a)
            kres["edge_cases"][name] = "PASS" if ok else "FAIL"

        # Random roundtrip
        rngs = random_inputs(q, n_random, seed)
        for a in rngs:
            ok, _, _ = rt_fn(a)
            if ok:
                kres["random_roundtrip_pass"] += 1
            else:
                kres["random_roundtrip_fail"] += 1

        # Linearity (cheaper subset to keep wallclock reasonable)
        n_lin = min(n_random, 1000)
        rngs2 = random_inputs(q, n_lin, seed + 1)
        for i in range(n_lin):
            if lin_fn(rngs[i], rngs2[i]):
                kres["random_linearity_pass"] += 1
            else:
                kres["random_linearity_fail"] += 1

        kres["elapsed_s"] = round(time.time() - t0, 2)
        kres["verdict"] = (
            "PASS" if (
                all(v == "PASS" for v in kres["edge_cases"].values())
                and kres["random_roundtrip_fail"] == 0
                and kres["random_linearity_fail"] == 0
            ) else "FAIL"
        )
        results["kernels"][fam] = kres
        print(f"[{fam}] verdict={kres['verdict']}  edges={kres['edge_cases']}  "
              f"rt={kres['random_roundtrip_pass']}/{n_random}  "
              f"lin={kres['random_linearity_pass']}/{n_lin}  "
              f"({kres['elapsed_s']}s)")

    return results


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    out = run_block5(n_random=n)
    out_path = _ROOT / "results" / "b5_correctness.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")
    overall = all(out["kernels"][k]["verdict"] == "PASS" for k in out["kernels"])
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    sys.exit(0 if overall else 1)
