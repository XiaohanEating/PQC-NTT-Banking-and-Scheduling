"""HLS codegen v2 — flat schedule-table kernels with ping-pong banked buffers.

Emits two ML-KEM NTT variants (naive and full) sharing the same C structure,
differing only in the schedule table contents and per-stage layouts.

Each kernel:
  int16_t bufA[B][N/B], bufB[B][N/B];     // ping-pong
  #pragma HLS ARRAY_PARTITION variable=bufA complete dim=1   // each row = one BRAM/URAM
  #pragma HLS ARRAY_PARTITION variable=bufB complete dim=1

  LOAD: r[i] -> buf_input_layout[bank][slot]
  for each stage s (constant 7):
      for each butterfly entry in stage_s_table:    // PIPELINE II=1, UNROLL by P
          read 2 from buf_in (different banks => no port conflict)
          write 2 to buf_out (different banks => no port conflict)
      swap buf_in / buf_out
  STORE: buf_output_layout[bank][slot] -> r[i]
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ntt_params import (
    KYBER_Q, MLKEM_NTT, MLDSA_NTT, DILITHIUM_Q,
)
from src.schedule_table import build_schedule_table

HLS_KERNELS_DIR = Path(__file__).resolve().parent.parent / "hls_kernels"


KYBER_TEMPLATE = """\
// Auto-generated ML-KEM NTT (n=256, q=3329) — schedule-table {variant}
// Banking: {banking}, Scheduler: {scheduler}, P={P}, B={B}, R={R}
// Total schedule entries: {table_size} ({per_stage_str})
#include <stdint.h>
#define KYBER_N {N}
#define KYBER_Q {Q}
#define B {B}
#define SLOTS_PER_BANK ({N}/{B})

typedef struct {{
    uint8_t in_ba, in_sa, in_bb, in_sb;
    uint8_t out_ba, out_sa, out_bb, out_sb;
    int16_t zeta;
}} Op;

{stage_tables}

// PQClean Montgomery reduction (R = 2^16 mod q)
static int16_t fqmul(int16_t a, int16_t b) {{
#pragma HLS INLINE
    int32_t prod = (int32_t)a * (int32_t)b;
    int16_t t = (int16_t)((int32_t)(int16_t)prod * (int16_t)62209);
    int16_t r = (int16_t)((prod - (int32_t)t * KYBER_Q) >> 16);
    return r;
}}

// Per-bank load index tables (mapping logical i -> (bank, slot))
static const uint8_t in_bank_lut[{N}]  = {{ {in_bank_str}  }};
static const uint8_t in_slot_lut[{N}]  = {{ {in_slot_str}  }};
static const uint8_t out_bank_lut[{N}] = {{ {out_bank_str} }};
static const uint8_t out_slot_lut[{N}] = {{ {out_slot_str} }};

void {top_func}(int16_t r[{N}]) {{
#pragma HLS ARRAY_PARTITION variable=r cyclic factor={B}

    int16_t bufA[{B}][SLOTS_PER_BANK];
    int16_t bufB[{B}][SLOTS_PER_BANK];
#pragma HLS ARRAY_PARTITION variable=bufA complete dim=1
#pragma HLS ARRAY_PARTITION variable=bufB complete dim=1

LOAD: for (int i = 0; i < KYBER_N; i++) {{
#pragma HLS PIPELINE II=1
        bufA[in_bank_lut[i]][in_slot_lut[i]] = r[i];
    }}

{run_stages}

STORE: for (int i = 0; i < KYBER_N; i++) {{
#pragma HLS PIPELINE II=1
        r[i] = {final_buf}[out_bank_lut[i]][out_slot_lut[i]];
    }}
}}
"""


STAGE_LOOP_AB = """\
    STAGE_{s}: for (int e = 0; e < {N_E}; e++) {{
#pragma HLS PIPELINE II=1
{dep_pragmas}
        Op op = stage_{s}_tab[e];
        int16_t va = bufA[op.in_ba][op.in_sa];
        int16_t vb = bufA[op.in_bb][op.in_sb];
        int16_t t  = fqmul(op.zeta, vb);
        bufB[op.out_ba][op.out_sa] = va + t;
        bufB[op.out_bb][op.out_sb] = va - t;
    }}"""

STAGE_LOOP_BA = """\
    STAGE_{s}: for (int e = 0; e < {N_E}; e++) {{
#pragma HLS PIPELINE II=1
{dep_pragmas}
        Op op = stage_{s}_tab[e];
        int16_t va = bufB[op.in_ba][op.in_sa];
        int16_t vb = bufB[op.in_bb][op.in_sb];
        int16_t t  = fqmul(op.zeta, vb);
        bufA[op.out_ba][op.out_sa] = va + t;
        bufA[op.out_bb][op.out_sb] = va - t;
    }}"""

# Only the full method may assert dependence-false: its schedule guarantees that
# consecutive butterflies access different banks. Naive can't make this claim.
DEP_PRAGMAS_SAFE = """\
#pragma HLS DEPENDENCE variable=bufA type=inter false
#pragma HLS DEPENDENCE variable=bufB type=inter false"""
DEP_PRAGMAS_NONE = ""


def _emit_op(e):
    """Format one Op struct initializer."""
    return (f"{{{e.in_bank_a},{e.in_slot_a},{e.in_bank_b},{e.in_slot_b},"
            f"{e.out_bank_a},{e.out_slot_a},{e.out_bank_b},{e.out_slot_b},{e.zeta}}}")


def _emit_kyber_kernel(variant, banking, scheduler, P, B, R):
    table, meta = build_schedule_table(MLKEM_NTT, P, B, R, banking, scheduler)
    # Split table per stage
    per_stage = {s: [] for s in range(MLKEM_NTT.num_stages)}
    for e in table:
        per_stage[e.stage].append(e)

    # Emit each stage's table
    stage_tables_str = []
    for s in range(MLKEM_NTT.num_stages):
        ops = per_stage[s]
        ops_str = ",\n    ".join(_emit_op(e) for e in ops)
        stage_tables_str.append(
            f"static const Op stage_{s}_tab[{len(ops)}] = {{\n    {ops_str}\n}};"
        )

    # Emit run-stages section with alternating ping-pong
    dep_pragmas = DEP_PRAGMAS_SAFE if variant == "full" else DEP_PRAGMAS_NONE
    run_lines = []
    for s in range(MLKEM_NTT.num_stages):
        N_E = len(per_stage[s])
        if s % 2 == 0:
            run_lines.append(STAGE_LOOP_AB.format(s=s, N_E=N_E, dep_pragmas=dep_pragmas))
        else:
            run_lines.append(STAGE_LOOP_BA.format(s=s, N_E=N_E, dep_pragmas=dep_pragmas))
    final_buf = "bufA" if MLKEM_NTT.num_stages % 2 == 0 else "bufB"

    in_layout = meta["input_layout"]
    out_layout = meta["output_layout"]
    in_bank_str = ", ".join(str(b) for b, s in in_layout)
    in_slot_str = ", ".join(str(s) for b, s in in_layout)
    out_bank_str = ", ".join(str(b) for b, s in out_layout)
    out_slot_str = ", ".join(str(s) for b, s in out_layout)

    src = KYBER_TEMPLATE.format(
        variant=variant, banking=banking, scheduler=scheduler,
        P=P, B=B, R=R, N=MLKEM_NTT.n, Q=KYBER_Q,
        table_size=len(table),
        per_stage_str=", ".join(str(len(per_stage[s])) for s in range(MLKEM_NTT.num_stages)),
        top_func=f"kyber_ntt_{variant}",
        stage_tables="\n\n".join(stage_tables_str),
        run_stages="\n\n".join(run_lines),
        final_buf=final_buf,
        in_bank_str=in_bank_str, in_slot_str=in_slot_str,
        out_bank_str=out_bank_str, out_slot_str=out_slot_str,
    )
    return src, meta


def _vpp_cfg(top_func, src_file):
    return f"""\
part=xc7z020clg400-1
freqhz=100000000

[hls]
flow_target=vivado
syn.file={src_file}
syn.top={top_func}
syn.cflags=-std=c++14
"""


RUN_ALL = """\
#!/usr/bin/env bash
set -e
V_PP="${V_PP:-/f/AMDDesignTools/2025.2/Vitis/bin/v++.bat}"
cd "$(dirname "$0")"
for variant in naive full; do
    rm -rf kyber_ntt_${variant}_proj
    echo "=== Synthesizing kyber_ntt_${variant} ==="
    "$V_PP" -c --mode hls --config kyber_ntt_${variant}.cfg --work_dir kyber_ntt_${variant}_proj
done
echo "=== Done. Reports under */hls/syn/report/csynth.rpt ==="
"""


def main():
    out = HLS_KERNELS_DIR / "mlkem_ntt_v2"
    out.mkdir(parents=True, exist_ok=True)
    P, B, R = 4, 8, 1

    info = {"variants": []}
    for variant, banking, scheduler in [
        ("naive", "natural", "naive"),
        ("full",  "stage_aware", "conflict_aware"),
    ]:
        src, meta = _emit_kyber_kernel(variant, banking, scheduler, P, B, R)
        src_file = f"kyber_ntt_{variant}.cpp"
        (out / src_file).write_text(src)
        cfg_file = f"kyber_ntt_{variant}.cfg"
        (out / cfg_file).write_text(_vpp_cfg(f"kyber_ntt_{variant}", src_file))
        info["variants"].append({
            "variant": variant, "config": meta,
            "src_file": src_file, "cfg_file": cfg_file,
        })

    (out / "run_all_hls.sh").write_text(RUN_ALL)
    (out / "GENERATED_v2.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"Generated v2 kernels under {out}")
    for v in info["variants"]:
        m = v["config"]
        print(f"  - {v['variant']:6s}  table_size={m['table_size']}  per_stage_cycles={m['issued_cycles_per_stage']}")
    print(f"\nRun:  cd hls_kernels/mlkem_ntt_v2 && bash run_all_hls.sh")


if __name__ == "__main__":
    main()
