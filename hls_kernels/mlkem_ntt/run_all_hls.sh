#!/usr/bin/env bash
# Auto-generated runner for v++ --mode hls (Vitis 2024.2+).
set -e
V_PP="${V_PP:-/f/AMDDesignTools/2025.2/Vitis/bin/v++.bat}"
cd "$(dirname "$0")"

echo "=== Synthesizing kyber_ntt_naive ==="
"$V_PP" -c --mode hls --config kyber_ntt_naive.cfg --work_dir kyber_ntt_naive_proj

echo "=== Synthesizing kyber_ntt_full ==="
"$V_PP" -c --mode hls --config kyber_ntt_full.cfg --work_dir kyber_ntt_full_proj

echo "=== Done. Reports under *_proj/hls/syn/report/ ==="
