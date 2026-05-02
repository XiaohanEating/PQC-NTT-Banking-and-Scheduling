"""Block 6 (B6): Pareto analysis on the analytical sweep + summary CSV."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def is_dominated(p, others):
    """p = (cycles, area). p dominated if exists q with q[0]<=p[0] and q[1]<=p[1] and strict."""
    cyc, area = p
    for cyc2, area2 in others:
        if (cyc2 <= cyc and area2 <= area) and (cyc2 < cyc or area2 < area):
            return True
    return False


def pareto_front(points):
    """Return indices of Pareto-optimal points (minimize both cycles and area)."""
    front = []
    for i, p in enumerate(points):
        others = points[:i] + points[i+1:]
        if not is_dominated(p, others):
            front.append(i)
    return front


def main():
    root = Path(__file__).resolve().parent.parent
    sweep = json.load(open(root / "results" / "b1_b3_sweep.json"))
    rows = sweep["rows"]

    # Per-kernel Pareto on (scheduled_cycles, area_proxy)
    per_kernel = {}
    for k in ("mlkem_ntt", "mlkem_intt", "mldsa_ntt", "mldsa_intt"):
        kr = [r for r in rows if r["kernel"] == k]
        pts = [(r["scheduled_cycles"], r["area_proxy"]) for r in kr]
        front_idx = pareto_front(pts)
        front_rows = [kr[i] for i in front_idx]

        # Count proposed-method points on the front
        prop_on_front = sum(
            1 for r in front_rows
            if r["banking"] == "stage_aware" and r["scheduler"] == "conflict_aware"
        )
        baseline_on_front = sum(
            1 for r in front_rows
            if r["banking"] in ("natural", "block", "cyclic", "bit_reversal", "xor")
            and r["scheduler"] == "naive"
        )
        per_kernel[k] = {
            "total_configs": len(kr),
            "pareto_front_size": len(front_rows),
            "proposed_on_front": prop_on_front,
            "baseline_on_front": baseline_on_front,
            "front_examples": [
                {kk: front_rows[j][kk]
                 for kk in ("P","B","R","banking","scheduler",
                            "scheduled_cycles","bank_conflicts",
                            "effective_parallelism","area_proxy","adp")}
                for j in range(min(10, len(front_rows)))
            ],
        }

    out = {"block": "B6", "per_kernel": per_kernel}
    out_file = root / "results" / "b6_pareto.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"Saved: {out_file}")

    # Also dump CSV for inspection
    csv_file = root / "results" / "b1_b3_sweep.csv"
    with open(csv_file, "w", newline="") as f:
        w = csv.writer(f)
        keys = ["kernel","P","B","R","banking","scheduler",
                "scheduled_cycles","bank_conflicts","effective_parallelism",
                "conflict_free_utilization","estimated_latency","area_proxy","adp"]
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, "") for k in keys])
    print(f"Saved: {csv_file}")

    # Print summary
    for k, v in per_kernel.items():
        print(f"  {k}: front={v['pareto_front_size']}/{v['total_configs']}  "
              f"proposed_on_front={v['proposed_on_front']}  "
              f"baseline_naive_on_front={v['baseline_on_front']}")


if __name__ == "__main__":
    main()
