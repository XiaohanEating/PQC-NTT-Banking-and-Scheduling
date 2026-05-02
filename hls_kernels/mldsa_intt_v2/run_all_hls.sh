#!/usr/bin/env bash
set -e
V_PP="${V_PP:-/f/AMDDesignTools/2025.2/Vitis/bin/v++.bat}"
cd "$(dirname "$0")"
for variant in naive full; do
    rm -rf dsa_intt_${variant}_proj
    echo "=== Synthesizing dsa_intt_${variant} ==="
    "$V_PP" -c --mode hls --config dsa_intt_${variant}.cfg --work_dir dsa_intt_${variant}_proj
done
echo "=== Done. ==="
