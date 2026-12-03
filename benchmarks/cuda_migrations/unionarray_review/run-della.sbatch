#!/bin/bash
#SBATCH --job-name=union-repeat
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=union-repeat-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
BASELINE=$(realpath "${1:?baseline checkout required}")
CANDIDATE=$(realpath "${2:?candidate checkout required}")
MATRIX=$(realpath "${3:?awkward-matrix checkout required}")
PY="$CONDA_PREFIX/bin/python"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT="$PWD/results/$SLURM_JOB_ID/unionarray-repeat"
mkdir -p "$OUT"
trap 'code=$?; echo "$code" > "$OUT/exit-code.txt"' EXIT
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
PYTHONPATH="$CANDIDATE/src:$CANDIDATE" "$PY" -m pytest -x -q -ra --tb=short \
  "$CANDIDATE/tests/test_4486_unionarray_compute.py" \
  "$CANDIDATE/tests-cuda/test_4486_unionarray_compute.py" \
  --junitxml="$OUT/tests.xml" 2>&1 | tee "$OUT/tests.log"
"$PY" "$MATRIX/benchmarks/cuda_migrations/unionarray_review/repeat.py" \
  --baseline "$BASELINE" --candidate "$CANDIDATE" --output "$OUT"
