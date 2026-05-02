#!/usr/bin/env bash
set -e
V_PP="${V_PP:-/f/AMDDesignTools/2025.2/Vitis/bin/v++.bat}"
cd "$(dirname "$0")"
for variant in naive full; do
    rm -rf dsa_ntt_${variant}_proj
    echo "=== Synthesizing dsa_ntt_${variant} ==="
    "$V_PP" -c --mode hls --config dsa_ntt_${variant}.cfg --work_dir dsa_ntt_${variant}_proj
done
echo "=== Done. ==="
