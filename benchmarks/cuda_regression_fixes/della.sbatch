#!/usr/bin/env bash
#SBATCH --job-name=awkward-pr-gpu-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=awkward-gpu-check-%j.log

set -euo pipefail
: "${VERIFY_ROOT:?set VERIFY_ROOT to the prepared scratch directory}"
: "${MATRIX:?set MATRIX to the awkward-matrix checkout}"
OUT="$VERIFY_ROOT/results/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
trap 'code=$?; echo "$code" > "$OUT/exit-code.txt"' EXIT
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
# Use the same activated CUDA/CCCL environment as setup.sh. Respect the Slurm GPU mask.
nvidia-smi -q > "$OUT/nvidia-smi.txt"
for label in baseline candidate; do
  PY="$VERIFY_ROOT/env-$label/bin/python"
  "$PY" -m pip freeze > "$OUT/$label-packages.txt"
  git -C "$VERIFY_ROOT/$label" rev-parse HEAD > "$OUT/$label-commit.txt"
  "$PY" -c 'import awkward as ak, cupy as cp; print(ak.__file__); print(cp.cuda.runtime.getDeviceCount()); print(ak.to_list(ak.Array([[1, 2], []], backend="cuda")))'
  cd "$VERIFY_ROOT/$label"
  "$PY" -m pytest -q -rs tests/properties -m cuda > "$OUT/$label-properties.log" 2>&1
  # The property marker applies only to the preceding command; run ALL CUDA tests.
  "$PY" -m pytest -q -rs tests-cuda tests-cuda-kernels tests-cuda-kernels-explicit \
    --ignore=tests-cuda/test_3459_virtualarray_with_cuda.py \
    > "$OUT/$label-cuda-tests.log" 2>&1
  "$PY" -m pytest -q -rs tests-cuda/test_3459_virtualarray_with_cuda.py \
    > "$OUT/$label-virtualarray.log" 2>&1
  if [[ "$label" == candidate ]]; then
    "$PY" -m pytest -q -rs tests/test_4392_scalar_depth_checks.py \
      tests/test_4244_to_json_ascii_fast_path.py tests/test_4619_formatter_fast_paths.py \
      tests/test_4616_merge_mappings_fast_paths.py > "$OUT/correctness-fixes.log" 2>&1
  fi
done
cd "$OUT"
"$VERIFY_ROOT/env-baseline/bin/python" "$MATRIX/benchmarks/cuda_regression_fixes/compare.py" \
  --baseline-python "$VERIFY_ROOT/env-baseline/bin/python" \
  --candidate-python "$VERIFY_ROOT/env-candidate/bin/python" \
  --pairs "${PAIRS:-10}" --rows 32 1024 32768 --output "$OUT/benchmark" \
  2>&1 | tee "$OUT/benchmark.log"
