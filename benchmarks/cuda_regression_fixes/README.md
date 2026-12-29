# Verify the four performance fixes on Della

Compare baseline `640fe5c03351b54e29bd0eccd2ae4d55511200d3` against the same
commit plus the four fixes, with identical dependencies and locally built native
extensions. This tests the combined changes from Awkward PRs
[4819](https://github.com/scikit-hep/awkward/pull/4819),
[4820](https://github.com/scikit-hep/awkward/pull/4820),
[4821](https://github.com/scikit-hep/awkward/pull/4821), and
[4822](https://github.com/scikit-hep/awkward/pull/4822).
The baseline already contains the correctness fixes. Neither build changes
awkward-cpp's version (60). Exact commits are pinned in `setup.sh`.

## Prepare on Della

Fetch the verification branch in your awkward-matrix checkout on Della:

```bash
git fetch origin ianna/della-gpu-verification
git switch --track origin/ianna/della-gpu-verification
```

For a new checkout instead:

```bash
git clone --branch ianna/della-gpu-verification \
  https://github.com/ianna/awkward-matrix.git
cd awkward-matrix
```

Set `MATRIX` to that checkout and
`VERIFY_ROOT` to a **new absolute directory on your scratch filesystem**.
Do not run GPU tests on the login node.

Use a dedicated CUDA environment. The following follows Awkward's GPU CI
CUDA-12 configuration; CUDA-13 can be tested separately by changing
`cuda-version=12` to `cuda-version=13` (subject to the node's driver).
If micromamba is not installed, use your site's conda/mamba equivalent.

```bash
micromamba create -y -n awkward-pr-gpu-check -c conda-forge -c rapidsai \
  python=3.13 'numpy<2.5' 'cupy>=14' 'cccl-python>=1.3.0' \
  cuda-version=12 cxx-compiler numba-cuda \
  'numba-cuda-mlir>=0.5.2,!=0.5.3,<0.7' 'cudf>=25.02' pip
micromamba activate awkward-pr-gpu-check

export MATRIX=/absolute/path/to/awkward-matrix
export VERIFY_ROOT=/absolute/path/to/scratch/awkward-pr-gpu-check
export PY_GPU="$(command -v python)"
bash "$MATRIX/benchmarks/cuda_regression_fixes/setup.sh" \
  > awkward-gpu-setup.log 2>&1
```

The setup clones isolated trees, fetches `ianna/` branches, applies the pinned
commits to a local `ianna/della-regression-verification` branch, generates test
files/headers, and builds both versions using the same toolchain. It installs
shared test/build dependencies into the activated environment before creating
two `--system-site-packages` overlays. Do not modify the shared environment until
the comparison is finished. Review `awkward-gpu-setup.log` if setup fails.

## Submit one GPU job

Keep the same environment activated so its compiler and CUDA library paths are
inherited. The script uses one GPU on Della's `gpu` partition, constrained to
40-GB devices; add your allocation/account argument to `sbatch` if required.

```bash
JOB_ID=$(sbatch --parsable --export=ALL \
  "$MATRIX/benchmarks/cuda_regression_fixes/della.sbatch")
echo "$JOB_ID"
squeue -j "$JOB_ID"
```

The job runs, for each version, CUDA property tests, all three GPU test suites
(`tests-cuda`, `tests-cuda-kernels`, `tests-cuda-kernels-explicit`), and the new
correctness tests for the candidate. It stops on a test failure. Check `-rs`
skip reasons: optional tests may skip when their dependencies are unavailable.
Then it runs the performance comparison on the same allocated GPU, with no
parallel pytest workers contending for the device.

The GPU resource directives follow
[Della's scheduler documentation](https://researchcomputing.princeton.edu/systems/della).
The requested eight hours is a limit, not a runtime estimate. The full generated
kernel suite can take a long time. Check your allocation's limits before submission.

## What the benchmark measures

Ten workloads at **32, 1,024, and 32,768 ragged rows**. Each row contains
`row_index % 8` float64 values, including empty lists; values are deterministic.
The workloads cover:

- Python-list construction directly on CUDA, and `from_iter` followed by CUDA transfer.
- JSON and Record display from CUDA-backed arrays (includes host transfer/formatting).
- Removing named-axis metadata from CUDA arrays.
- GPU controls: `sum(axis=1)`, `sum(axis=None)`, sorting, argsorting, and flattening.

Each result is checked against its CPU equivalent before timing. These are
end-to-end **host wall times synchronized with the device**, including dispatch
and transfer where applicable. They are not CUDA-event kernel-only timings.
Timing includes releasing each output. Ten warmups exclude compilation from the
steady-state measurement; this does not measure cold-start performance.

Ten pairs of fresh processes alternate baseline/candidate order. Each process
records nine batches of ten synchronized calls per workload/size. The comparison
uses per-process medians, paired log ratios, and a reproducible paired bootstrap.
Individual loops are not treated as independent observations. Raw samples,
package inventories, GPU/runtime/driver details, and source commit IDs are saved.

A second pass records retained CuPy pool usage and reserved-memory growth after
100 calls following warmup. This can identify persistent pool growth, but **does
not measure peak GPU memory, non-CuPy allocations, or prove the absence of a
memory leak**. Both versions' pool values are in the CSV. Investigate candidate
memory growth, especially growth that increases when doubling iterations.

## Read the results

```bash
OUT="$VERIFY_ROOT/results/$JOB_ID"
cat "$OUT/exit-code.txt"
cat "$OUT/benchmark/report.md"
less "$OUT/benchmark/comparison.csv"
less "$OUT/candidate-cuda-tests.log"
```

Positive runtime change means slower. Each workload has an exploratory pointwise
95% bootstrap interval (no multiple-comparison correction):

- `within_5_percent`: upper interval bound is at most +5%.
- `regression`: lower interval bound exceeds +5%.
- `inconclusive`: the interval straddles +5%; collect more pairs before concluding.

Job exit codes: **0** means all runtime comparisons meet that threshold;
**1** can indicate a measured regression, a test failure, or another execution
error (consult the logs); **2** means at least one runtime comparison was
inconclusive. Memory is reported separately and has no automatic pass/fail gate.
No finite benchmark establishes that all GPU workloads are regression-free.

To repeat with more pairs on a fresh GPU allocation, while keeping the same
prepared trees and environment:

```bash
PAIRS=20 sbatch --export=ALL "$MATRIX/benchmarks/cuda_regression_fixes/della.sbatch"
```

The repeated job also repeats correctness tests. For just the benchmark inside
an existing GPU allocation:

```bash
"$VERIFY_ROOT/env-baseline/bin/python" \
  "$MATRIX/benchmarks/cuda_regression_fixes/compare.py" \
  --baseline-python "$VERIFY_ROOT/env-baseline/bin/python" \
  --candidate-python "$VERIFY_ROOT/env-candidate/bin/python" \
  --pairs 20 --rows 32 1024 32768 \
  --memory-iterations 200 --output "$VERIFY_ROOT/recheck-$SLURM_JOB_ID"
```

These scripts were syntax-checked and their summary logic tested locally.
Actual CUDA tests and measurements must run on Della; no GPU result is claimed here.
