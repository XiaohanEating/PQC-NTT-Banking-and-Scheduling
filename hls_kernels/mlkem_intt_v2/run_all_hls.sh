#!/usr/bin/env bash
set -e
V_PP="${V_PP:-/f/AMDDesignTools/2025.2/Vitis/bin/v++.bat}"
cd "$(dirname "$0")"
for variant in naive full; do
    rm -rf kyber_intt_${variant}_proj
    echo "=== Synthesizing kyber_intt_${variant} ==="
    "$V_PP" -c --mode hls --config kyber_intt_${variant}.cfg --work_dir kyber_intt_${variant}_proj
done
echo "=== Done. ==="
