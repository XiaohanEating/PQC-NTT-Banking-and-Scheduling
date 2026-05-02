# PQC NTT Banking and Scheduling Experiments

This repository contains the source code, generated HLS kernel sources, tests, and experiment outputs used to evaluate banking and scheduling strategies for post-quantum cryptography NTT/INTT kernels.

The retained files are intended to support reproducibility of the experimental claims.

## Repository Layout

- `src/`: Python implementation of NTT parameters, banking functions, schedulers, evaluators, HLS code generators, and experiment drivers.
- `tests/`: correctness tests for the Python NTT/INTT references.
- `hls_kernels/`: generated HLS kernel source/configuration files. Vitis project build directories are ignored.
- `results/`: JSON/CSV outputs from the analytical sweeps, ablations, correctness checks, Pareto analysis, and HLS parsing.
`base_repo/` is treated as a local upstream/reference checkout and is not included by default, because it is a separate Git repository. If exact upstream sources are required, publish them as a proper submodule or document the upstream commit.

## Environment

The Python experiments require Python 3.10 or newer.

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

The analytical experiments use only Python. HLS synthesis and parsing workflows require a local AMD/Xilinx Vitis HLS installation and are environment-specific.

## Reproducing the Main Results

Run the analytical sweep and banking comparison:

```bash
python src/run_block1_3.py
```

Run the ablation study:

```bash
python src/run_block2.py
```

Run the Pareto analysis:

```bash
python src/run_pareto.py
```

Run the correctness tests:

```bash
python tests/test_correctness.py
```

For a quicker correctness smoke test, pass a smaller random-test count:

```bash
python tests/test_correctness.py 100
```

Generated outputs are written to `results/`.

