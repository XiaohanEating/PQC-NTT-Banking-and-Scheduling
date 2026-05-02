"""Parse all per-stage csynth reports for ML-KEM NTT v2 naive and full variants.

Extracts: latency (cycles), II achieved, II target, trip count, pipelined status,
and the memory dependency violation flag if present.
Writes results/b7_per_stage.json.
"""
import re, json, os, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORT_BASE = ROOT / "hls_kernels" / "mlkem_ntt_v2"

VARIANTS = {
    "naive": REPORT_BASE / "kyber_ntt_naive_proj" / "hls" / "syn" / "report",
    "full":  REPORT_BASE / "kyber_ntt_full_proj"  / "hls" / "syn" / "report",
}

def parse_stage_rpt(path: pathlib.Path, stage: int, variant: str) -> dict:
    text = path.read_text(errors="replace")

    # Extract overall pipeline latency from Summary table
    # "| loop pipeline stp|" row has the total
    latency_cyc = None
    m = re.search(
        r"\|\s*(\d+)\s*\|\s*\d+\s*\|.*\|\s*loop pipeline",
        text, re.IGNORECASE
    )
    if m:
        latency_cyc = int(m.group(1))

    # Extract loop detail table: STAGE_N row
    #  |- STAGE_N  | 262 | 262 |   9 |   2 |   1 | 128 | yes|
    ii_achieved = None
    ii_target   = None
    loop_latency = None
    trip_count   = None
    pipelined    = None
    loop_name_pat = rf"STAGE_{stage}\s*\|"
    m = re.search(
        loop_name_pat + r"\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(yes|no)",
        text, re.IGNORECASE
    )
    if m:
        loop_latency = int(m.group(1))
        ii_achieved  = int(m.group(4))
        ii_target    = int(m.group(5))
        trip_count   = int(m.group(6))
        pipelined    = m.group(7).lower() == "yes"

    # Check for memory dependency violation string
    has_memory_dep = "Memory Dependency" in text or "memory dependency" in text

    # Check for any violation note
    violation = None
    if has_memory_dep:
        violation = "Memory Dependency"

    # Extract estimated clock
    clock_m = re.search(r"Estimated\|\s*([\d.]+)\s*ns", text)
    est_clock_ns = float(clock_m.group(1)) if clock_m else None

    # Extract per-stage resource totals
    def parse_res(label):
        m = re.search(rf"\|Total\s*\|(\s*[\d-]+\s*)\|(\s*[\d-]+\s*)\|(\s*[\d-]+\s*)\|(\s*[\d-]+\s*)\|", text)
        if m:
            vals = [v.strip() for v in m.groups()]
            order = ["BRAM_18K", "DSP", "FF", "LUT"]
            try:
                idx = order.index(label)
                return int(vals[idx])
            except (ValueError, IndexError):
                pass
        return None

    # Simpler: just grab the Total row
    total_m = re.search(r"\|Total\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", text)
    bram = int(total_m.group(1)) if total_m else None
    dsp  = int(total_m.group(2)) if total_m else None
    ff   = int(total_m.group(3)) if total_m else None
    lut  = int(total_m.group(4)) if total_m else None

    return {
        "stage": stage,
        "variant": variant,
        "total_latency_cycles": latency_cyc,
        "loop_latency_cycles": loop_latency,
        "ii_achieved": ii_achieved,
        "ii_target": ii_target,
        "trip_count": trip_count,
        "pipelined": pipelined,
        "violation": violation,
        "est_clock_ns": est_clock_ns,
        "BRAM_18K": bram,
        "DSP": dsp,
        "FF": ff,
        "LUT": lut,
    }


results = {}
for variant, rpt_dir in VARIANTS.items():
    results[variant] = {}
    for stage in range(7):
        # filename: kyber_ntt_<variant>_Pipeline_STAGE_<s>_csynth.rpt
        fname = rpt_dir / f"kyber_ntt_{variant}_Pipeline_STAGE_{stage}_csynth.rpt"
        if fname.exists():
            parsed = parse_stage_rpt(fname, stage, variant)
            results[variant][f"stage_{stage}"] = parsed
            print(f"  {variant} Stage {stage}: latency={parsed['total_latency_cycles']} cycles, "
                  f"II={parsed['ii_achieved']}, violation={parsed['violation']}")
        else:
            print(f"  MISSING: {fname}")

# Also parse LOAD and STORE phases
for variant, rpt_dir in VARIANTS.items():
    for phase in ("LOAD", "STORE"):
        fname = rpt_dir / f"kyber_ntt_{variant}_Pipeline_{phase}_csynth.rpt"
        if fname.exists():
            text = fname.read_text(errors="replace")
            # extract total latency
            m = re.search(r"\|\s*(\d+)\s*\|\s*\d+\s*\|.*\|\s*loop pipeline", text, re.IGNORECASE)
            lat = int(m.group(1)) if m else None
            # extract II
            loop_m = re.search(
                rf"{phase}\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(yes|no)",
                text, re.IGNORECASE
            )
            ii = int(loop_m.group(4)) if loop_m else None
            results[variant][phase.lower()] = {"phase": phase, "latency_cycles": lat, "ii": ii}
            print(f"  {variant} {phase}: latency={lat} cycles, II={ii}")

# Summary table
print("\n=== Per-Stage Summary ===")
print(f"{'Stage':>6} | {'Naive cyc':>10} | {'Naive II':>9} | {'Naive viol':>12} | {'Full cyc':>9} | {'Full II':>8} | {'Full viol':>10} | {'Speedup':>8}")
print("-" * 90)
for s in range(7):
    nv = results["naive"].get(f"stage_{s}", {})
    fu = results["full"].get(f"stage_{s}", {})
    n_cyc = nv.get("total_latency_cycles", "?")
    f_cyc = fu.get("total_latency_cycles", "?")
    n_ii  = nv.get("ii_achieved", "?")
    f_ii  = fu.get("ii_achieved", "?")
    n_viol = nv.get("violation") or "none"
    f_viol = fu.get("violation") or "none"
    speedup = f"{n_cyc/f_cyc:.2f}x" if isinstance(n_cyc, int) and isinstance(f_cyc, int) and f_cyc else "?"
    print(f"  {s:>4}  | {n_cyc:>10} | {n_ii:>9} | {n_viol:>12} | {f_cyc:>9} | {f_ii:>8} | {f_viol:>10} | {speedup:>8}")

out = ROOT / "results" / "b7_per_stage.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {out}")
