"""Generate HLS C++ kernels and v++ project scripts for:
  - ML-KEM INTT (naive + full)
  - ML-DSA NTT  (naive + full)
  - ML-DSA INTT (naive + full)

Uses the schedule-table approach from codegen_hls_v2.py for ML-KEM INTT,
and a schedule-table adaptation for ML-DSA (32-bit coefficients).

Output dirs:
  hls_kernels/mlkem_intt_v2/
  hls_kernels/mldsa_ntt_v2/
  hls_kernels/mldsa_intt_v2/
"""
from __future__ import annotations
import json, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ntt_params import (
    KYBER_Q, KYBER_N, KYBER_F, KYBER_ZETAS,
    DILITHIUM_Q, DILITHIUM_N, DILITHIUM_F, DILITHIUM_ZETAS,
    MLKEM_INTT, MLDSA_NTT, MLDSA_INTT,
)
from src.schedule_table import build_schedule_table

HLS_DIR = ROOT / "hls_kernels"

VPP_CFG_TEMPLATE = """\
part=xc7z020clg400-1
freqhz=100000000

[hls]
flow_target=vivado
syn.file={src_file}
syn.top={top_func}
syn.cflags=-std=c++14
"""

RUN_ALL_SH = """\
#!/usr/bin/env bash
set -e
V_PP="${{V_PP:-v++}}"
cd "$(dirname "$0")"
for variant in naive full; do
    rm -rf ${{{kernel}}}_${{{variant}}}_proj
    echo "=== Synthesizing ${{{kernel}}}_${{variant}} ==="
    "$V_PP" -c --mode hls --config ${{{kernel}}}_${{variant}}.cfg --work_dir ${{{kernel}}}_${{variant}}_proj
done
echo "=== Done ==="
"""

# ---- KYBER INTT schedule-table template (16-bit, uses forward NTT reversed) ----
KYBER_INTT_TEMPLATE = """\
// Auto-generated ML-KEM INTT (n=256, q=3329) — schedule-table {variant}
// Banking: {banking}, Scheduler: {scheduler}, P={P}, B={B}, R={R}
#include <stdint.h>
#define KYBER_N {N}
#define KYBER_Q {Q}
#define B {B}
#define SLOTS_PER_BANK ({N}/{B})

typedef struct {{
    uint8_t in_ba, in_sa, in_bb, in_sb;
    uint8_t out_ba, out_sa, out_bb, out_sb;
    int16_t zeta;    // negative zeta for INTT
}} Op;

{stage_tables}

static int16_t fqmul(int16_t a, int16_t b) {{
#pragma HLS INLINE
    int32_t prod = (int32_t)a * (int32_t)b;
    int16_t t = (int16_t)((int32_t)(int16_t)prod * (int16_t)62209);
    int16_t r = (int16_t)((prod - (int32_t)t * KYBER_Q) >> 16);
    return r;
}}

static const uint8_t in_bank[{N}]  = {{ {in_bank_str} }};
static const uint8_t in_slot[{N}]  = {{ {in_slot_str} }};
static const uint8_t out_bank[{N}] = {{ {out_bank_str} }};
static const uint8_t out_slot[{N}] = {{ {out_slot_str} }};

void kyber_intt_{variant}(int16_t r[KYBER_N]) {{
#pragma HLS ARRAY_PARTITION variable=r complete

    int16_t bufA[B][SLOTS_PER_BANK];
    int16_t bufB[B][SLOTS_PER_BANK];
#pragma HLS ARRAY_PARTITION variable=bufA complete dim=1
#pragma HLS ARRAY_PARTITION variable=bufB complete dim=1

LOAD: for (int i = 0; i < KYBER_N; i++) {{
#pragma HLS PIPELINE II=1
    bufA[in_bank[i]][in_slot[i]] = r[i];
}}

{run_stages}

    // Apply final Montgomery scale f = mont^2/128 = 1441
STORE: for (int i = 0; i < KYBER_N; i++) {{
#pragma HLS PIPELINE II=1
    r[i] = fqmul({final_buf}[out_bank[i]][out_slot[i]], (int16_t){F});
}}
}}
"""

# ---- ML-DSA NTT/INTT schedule-table template (32-bit) ----
DSA_TEMPLATE = """\
// Auto-generated {kernel_name} (n=256, q=8380417) — schedule-table {variant}
// Banking: {banking}, Scheduler: {scheduler}, P={P}, B={B}, R={R}
// 32-bit coefficients (ML-DSA)
#include <stdint.h>
#define DSA_N {N}
#define DSA_Q {Q}
#define B {B}
#define SLOTS_PER_BANK ({N}/{B})

typedef struct {{
    uint8_t in_ba, in_sa, in_bb, in_sb;
    uint8_t out_ba, out_sa, out_bb, out_sb;
    int32_t zeta;
}} Op;

{stage_tables}

static int32_t mont_reduce(int64_t a) {{
#pragma HLS INLINE
    int32_t t = (int32_t)((int64_t)(int32_t)a * (int32_t)58728449);
    int32_t r = (int32_t)((a - (int64_t)t * (int64_t)DSA_Q) >> 32);
    return r;
}}

static const uint8_t in_bank[{N}]  = {{ {in_bank_str} }};
static const uint8_t in_slot[{N}]  = {{ {in_slot_str} }};
static const uint8_t out_bank[{N}] = {{ {out_bank_str} }};
static const uint8_t out_slot[{N}] = {{ {out_slot_str} }};

void {top_func}(int32_t r[DSA_N]) {{
#pragma HLS ARRAY_PARTITION variable=r complete

    int32_t bufA[B][SLOTS_PER_BANK];
    int32_t bufB[B][SLOTS_PER_BANK];
#pragma HLS ARRAY_PARTITION variable=bufA complete dim=1
#pragma HLS ARRAY_PARTITION variable=bufB complete dim=1

LOAD: for (int i = 0; i < DSA_N; i++) {{
#pragma HLS PIPELINE II=1
    bufA[in_bank[i]][in_slot[i]] = r[i];
}}

{run_stages}

STORE: for (int i = 0; i < DSA_N; i++) {{
#pragma HLS PIPELINE II=1
    r[i] = {final_buf}[out_bank[i]][out_slot[i]];
}}
}}
"""

STAGE_LOOP_AB = """\
STAGE_{s}: {{
    static const Op* tab_{s} = stage_{s}_tab;
{dep_pragmas}
    for (int i = 0; i < {N_E}; i++) {{
#pragma HLS PIPELINE II=1
        int16_t a = bufA[tab_{s}[i].in_ba][tab_{s}[i].in_sa];
        int16_t b = bufA[tab_{s}[i].in_bb][tab_{s}[i].in_sb];
        int16_t t = fqmul(tab_{s}[i].zeta, b);
        bufB[tab_{s}[i].out_ba][tab_{s}[i].out_sa] = a + t;
        bufB[tab_{s}[i].out_bb][tab_{s}[i].out_sb] = a - t;
    }}
}}"""

STAGE_LOOP_BA = """\
STAGE_{s}: {{
    static const Op* tab_{s} = stage_{s}_tab;
{dep_pragmas}
    for (int i = 0; i < {N_E}; i++) {{
#pragma HLS PIPELINE II=1
        int16_t a = bufB[tab_{s}[i].in_ba][tab_{s}[i].in_sa];
        int16_t b = bufB[tab_{s}[i].in_bb][tab_{s}[i].in_sb];
        int16_t t = fqmul(tab_{s}[i].zeta, b);
        bufA[tab_{s}[i].out_ba][tab_{s}[i].out_sa] = a + t;
        bufA[tab_{s}[i].out_bb][tab_{s}[i].out_sb] = a - t;
    }}
}}"""

DSA_STAGE_LOOP_AB = """\
STAGE_{s}: {{
    static const Op* tab_{s} = stage_{s}_tab;
{dep_pragmas}
    for (int i = 0; i < {N_E}; i++) {{
#pragma HLS PIPELINE II=1
        int32_t a = bufA[tab_{s}[i].in_ba][tab_{s}[i].in_sa];
        int32_t b = bufA[tab_{s}[i].in_bb][tab_{s}[i].in_sb];
        int32_t t = mont_reduce((int64_t)tab_{s}[i].zeta * b);
        bufB[tab_{s}[i].out_ba][tab_{s}[i].out_sa] = a + t;
        bufB[tab_{s}[i].out_bb][tab_{s}[i].out_sb] = a - t;
    }}
}}"""

DSA_STAGE_LOOP_BA = """\
STAGE_{s}: {{
    static const Op* tab_{s} = stage_{s}_tab;
{dep_pragmas}
    for (int i = 0; i < {N_E}; i++) {{
#pragma HLS PIPELINE II=1
        int32_t a = bufB[tab_{s}[i].in_ba][tab_{s}[i].in_sa];
        int32_t b = bufB[tab_{s}[i].in_bb][tab_{s}[i].in_sb];
        int32_t t = mont_reduce((int64_t)tab_{s}[i].zeta * b);
        bufA[tab_{s}[i].out_ba][tab_{s}[i].out_sa] = a + t;
        bufA[tab_{s}[i].out_bb][tab_{s}[i].out_sb] = a - t;
    }}
}}"""

DEP_SAFE  = "#pragma HLS DEPENDENCE variable=bufA inter false\n    #pragma HLS DEPENDENCE variable=bufB inter false"
DEP_NONE  = ""

P, B, R = 4, 8, 1


def _emit_op(e) -> str:
    return (f"{{{e.in_bank_a},{e.in_slot_a},{e.in_bank_b},{e.in_slot_b},"
            f"{e.out_bank_a},{e.out_slot_a},{e.out_bank_b},{e.out_slot_b},"
            f"{e.zeta}}}")


def _build_and_emit(kernel_params, variant, banking, scheduler,
                    template, stage_loop_ab, stage_loop_ba, top_func):
    table, meta = build_schedule_table(kernel_params, P=P, B=B, R=R,
                                       banking_name=banking,
                                       scheduler_name=scheduler)
    per_stage = {s: [] for s in range(kernel_params.num_stages)}
    for e in table:
        per_stage[e.stage].append(e)

    stage_tables_str = []
    for s in range(kernel_params.num_stages):
        ops = per_stage[s]
        if not ops:
            continue
        ops_str = ",\n    ".join(_emit_op(e) for e in ops)
        stage_tables_str.append(
            f"static const Op stage_{s}_tab[{len(ops)}] = {{\n    {ops_str}\n}};")

    dep_pragmas = DEP_SAFE if variant == "full" else DEP_NONE
    run_lines = []
    for s in range(kernel_params.num_stages):
        N_E = len(per_stage[s])
        if N_E == 0:
            continue
        if s % 2 == 0:
            run_lines.append(stage_loop_ab.format(s=s, N_E=N_E, dep_pragmas=dep_pragmas))
        else:
            run_lines.append(stage_loop_ba.format(s=s, N_E=N_E, dep_pragmas=dep_pragmas))
    final_buf = "bufA" if kernel_params.num_stages % 2 == 0 else "bufB"

    in_layout  = meta["input_layout"]
    out_layout = meta["output_layout"]
    in_bank_str  = ", ".join(str(b) for b, s in in_layout)
    in_slot_str  = ", ".join(str(s) for b, s in in_layout)
    out_bank_str = ", ".join(str(b) for b, s in out_layout)
    out_slot_str = ", ".join(str(s) for b, s in out_layout)

    # build format dict
    fmt = dict(
        variant=variant, banking=banking, scheduler=scheduler,
        P=P, B=B, R=R, N=kernel_params.n, Q=kernel_params.q,
        table_size=len(table),
        stage_tables="\n\n".join(stage_tables_str),
        run_stages="\n\n".join(run_lines),
        final_buf=final_buf,
        in_bank_str=in_bank_str, in_slot_str=in_slot_str,
        out_bank_str=out_bank_str, out_slot_str=out_slot_str,
        top_func=top_func,
        kernel_name=kernel_params.name,
    )
    if kernel_params.family == "mlkem":
        fmt["F"] = KYBER_F
    return template.format(**fmt), meta


def gen_kernel_pair(kernel, out_dir, template, stage_ab, stage_ba,
                    top_prefix, cfg_label):
    """Generate naive+full pair for one kernel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"kernel": kernel.name, "variants": []}
    for variant, banking, scheduler in [
        ("naive", "natural",     "naive"),
        ("full",  "stage_aware", "conflict_aware"),
    ]:
        top_func = f"{top_prefix}_{variant}"
        src, meta = _build_and_emit(
            kernel, variant, banking, scheduler,
            template, stage_ab, stage_ba, top_func)
        src_file = f"{cfg_label}_{variant}.cpp"
        cfg_file = f"{cfg_label}_{variant}.cfg"
        (out_dir / src_file).write_text(src)
        (out_dir / cfg_file).write_text(VPP_CFG_TEMPLATE.format(
            src_file=src_file, top_func=top_func))
        info["variants"].append({
            "variant": variant,
            "config": {k: v for k, v in meta.items() if k != "table_full"},
        })
        print(f"  [{kernel.name}] {variant}: {meta['table_size']} ops, "
              f"stages={kernel.num_stages}")
    # Shell script
    sh = RUN_ALL_SH.format(kernel=cfg_label, variant="naive").replace(
        "${naive}", "naive").replace("${full}", "full")
    # Simple shell script
    sh = f"""\
#!/usr/bin/env bash
set -e
V_PP="${{V_PP:-v++}}"
cd "$(dirname "$0")"
for variant in naive full; do
    rm -rf {cfg_label}_${{variant}}_proj
    echo "=== Synthesizing {cfg_label}_${{variant}} ==="
    "$V_PP" -c --mode hls --config {cfg_label}_${{variant}}.cfg --work_dir {cfg_label}_${{variant}}_proj
done
echo "=== Done. ==="
"""
    (out_dir / "run_all_hls.sh").write_text(sh)
    (out_dir / "GENERATED_v2.json").write_text(json.dumps(info, indent=2, default=str))
    return info


if __name__ == "__main__":
    print("Generating ML-KEM INTT (16-bit, 7 stages)...")
    gen_kernel_pair(
        MLKEM_INTT,
        HLS_DIR / "mlkem_intt_v2",
        KYBER_INTT_TEMPLATE,
        STAGE_LOOP_AB, STAGE_LOOP_BA,
        "kyber_intt", "kyber_intt",
    )

    print("Generating ML-DSA NTT (32-bit, 8 stages)...")
    gen_kernel_pair(
        MLDSA_NTT,
        HLS_DIR / "mldsa_ntt_v2",
        DSA_TEMPLATE,
        DSA_STAGE_LOOP_AB, DSA_STAGE_LOOP_BA,
        "dsa_ntt", "dsa_ntt",
    )

    print("Generating ML-DSA INTT (32-bit, 8 stages)...")
    gen_kernel_pair(
        MLDSA_INTT,
        HLS_DIR / "mldsa_intt_v2",
        DSA_TEMPLATE,
        DSA_STAGE_LOOP_AB, DSA_STAGE_LOOP_BA,
        "dsa_intt", "dsa_intt",
    )

    print("\nAll kernels generated.")
    print("To synthesize (requires Vitis v++ in PATH or V_PP env var):")
    for d in ["mlkem_intt_v2", "mldsa_ntt_v2", "mldsa_intt_v2"]:
        print(f"  cd E:/PQC/hls_kernels/{d} && bash run_all_hls.sh")
