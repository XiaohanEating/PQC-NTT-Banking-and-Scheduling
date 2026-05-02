"""Parse all additional HLS kernel results — handles both STAGE_N and VITIS_LOOP naming."""
import re, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
HLS_DIR = ROOT / "hls_kernels"

KERNELS = [
    ("mlkem_intt_v2", "kyber_intt",  "mlkem_intt"),
    ("mldsa_ntt_v2",  "dsa_ntt",     "mldsa_ntt"),
    ("mldsa_intt_v2", "dsa_intt",    "mldsa_intt"),
]


def parse_top_csynth(path: pathlib.Path) -> dict:
    text = path.read_text(errors="replace")
    # Total latency — first row of the latency summary table
    lat_m = re.search(r"\|\s*(\d+)\s*\|\s*\d+\s*\|.*?(?:us|ns).*?\|.*?\|.*?\|", text)
    if not lat_m:
        # alternative pattern
        lat_m = re.search(r"Latency.*?min.*?\|\s*(\d+)\s*\|", text, re.DOTALL)
    total_cycles = None
    # More reliable: look for the |   min   |   max   | pattern in latency section
    m = re.search(r"Summary:.*?\+[-+]+\+\s*\|\s*(\d+)\s*\|\s*\d+\s*\|", text, re.DOTALL)
    if m:
        total_cycles = int(m.group(1))
    if total_cycles is None:
        # Try another pattern
        m2 = re.search(r"\|\s*(\d+)\s*\|\s*\1\s*\|.*?\|\s*0\s*\|\s*0\s*\|", text)
        if m2:
            total_cycles = int(m2.group(1))

    clk_m = re.search(r"Estimated\|\s*([\d.]+)\s*ns", text)
    est_clock_ns = float(clk_m.group(1)) if clk_m else None

    res_m = re.search(
        r"\|Total\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", text)
    bram = int(res_m.group(1)) if res_m else None
    dsp  = int(res_m.group(2)) if res_m else None
    ff   = int(res_m.group(3)) if res_m else None
    lut  = int(res_m.group(4)) if res_m else None

    return {"total_latency_cycles": total_cycles,
            "total_latency_us_at_100MHz": round(total_cycles/100, 4) if total_cycles else None,
            "est_clock_ns": est_clock_ns,
            "BRAM_18K": bram, "DSP": dsp, "FF": ff, "LUT": lut}


def parse_per_stage_rpts(rpt_dir: pathlib.Path, proj_prefix: str, variant: str) -> dict:
    """Scan all VITIS_LOOP or STAGE reports and extract per-stage II."""
    # Find all stage-level reports (skip LOAD, STORE)
    stage_rpts = sorted([
        f for f in rpt_dir.glob(f"{proj_prefix}_{variant}_Pipeline_*.rpt")
        if "LOAD" not in f.name and "STORE" not in f.name
    ])
    per_stage = {}
    for i, rpt in enumerate(stage_rpts):
        text = rpt.read_text(errors="replace")
        # Extract latency
        lat_m = re.search(r"Summary:.*?\+[-+]+\+\s*\|\s*(\d+)\s*\|", text, re.DOTALL)
        cycles = int(lat_m.group(1)) if lat_m else None
        # Extract II and violation flag
        # Look for any loop entry in the table
        loop_m = re.search(
            r"\|- \w.*?\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(yes|no)",
            text, re.IGNORECASE)
        ii = int(loop_m.group(4)) if loop_m else None
        ii_target = int(loop_m.group(5)) if loop_m else None
        violation = "Memory Dependency" if "Memory Dependency" in text else None
        per_stage[f"stage_{i}"] = {
            "rpt": rpt.name,
            "cycles": cycles,
            "ii": ii,
            "ii_target": ii_target,
            "violation": violation,
        }
    return per_stage


results = {}
for (dir_name, proj_prefix, kernel_id) in KERNELS:
    results[kernel_id] = {}
    for variant in ("naive", "full"):
        rpt_dir = HLS_DIR / dir_name / f"{proj_prefix}_{variant}_proj" / "hls" / "syn" / "report"
        main_rpt = rpt_dir / f"{proj_prefix}_{variant}_csynth.rpt"
        if not main_rpt.exists():
            print(f"  MISSING: {main_rpt}")
            results[kernel_id][variant] = {"status": "missing"}
            continue
        data = parse_top_csynth(main_rpt)
        data["per_stage"] = parse_per_stage_rpts(rpt_dir, proj_prefix, variant)
        data["status"] = "done"
        results[kernel_id][variant] = data

        # Summary
        stages_ii = {k: v["ii"] for k, v in data["per_stage"].items()}
        ii2_count = sum(1 for ii in stages_ii.values() if ii == 2)
        print(f"  [{kernel_id}] {variant}: {data['total_latency_cycles']} cyc | "
              f"LUT={data['LUT']} FF={data['FF']} BRAM={data['BRAM_18K']} DSP={data['DSP']} | "
              f"Stages II=2: {ii2_count}/{len(stages_ii)}")

# Add ML-KEM NTT reference
with open(ROOT / "results" / "b4_hls_v2.json") as f:
    b4 = json.load(f)
results["mlkem_ntt"] = {
    "naive": {**b4["results"]["naive"], "status": "done"},
    "full":  {**b4["results"]["full"],  "status": "done"},
}

# Comparison table
print("\n=== Full HLS Comparison Table ===")
print(f"{'Kernel':>12} | {'Naive cyc':>10} | {'Full cyc':>9} | {'Speedup':>8} | "
      f"{'LUT↑%':>7} | {'FF↑%':>7} | {'BRAM':>5} | {'DSP':>5}")
print("-" * 80)
for kid in ["mlkem_ntt", "mlkem_intt", "mldsa_ntt", "mldsa_intt"]:
    nv = results.get(kid, {}).get("naive", {})
    fu = results.get(kid, {}).get("full", {})
    nc = nv.get("total_latency_cycles")
    fc = fu.get("total_latency_cycles")
    sp = f"{nc/fc:.2f}x" if nc and fc and fc > 0 else "?"
    n_lut = nv.get("LUT", 0) or 0
    f_lut = fu.get("LUT", 0) or 0
    n_ff  = nv.get("FF", 0) or 0
    f_ff  = fu.get("FF", 0) or 0
    lut_d = f"+{(f_lut/n_lut-1)*100:.0f}%" if n_lut and f_lut else "?"
    ff_d  = f"+{(f_ff/n_ff-1)*100:.0f}%"   if n_ff  and f_ff  else "?"
    print(f"  {kid:>10} | {str(nc or '?'):>10} | {str(fc or '?'):>9} | {sp:>8} | "
          f"{lut_d:>7} | {ff_d:>7} | {fu.get('BRAM_18K','?'):>5} | {fu.get('DSP','?'):>5}")

out = ROOT / "results" / "b8_hls_additional.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {out}")
