#!/bin/bash
# Copyright (c) 2026, Ianna Osborne
# SPDX-License-Identifier: BSD-3-Clause
#SBATCH --job-name=spreadadvanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=spreadadvanced-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${1:?Pass the absolute environment Python path}"
BASELINE="${2:?Pass the baseline checkout}"
CANDIDATE="${3:?Pass the candidate checkout}"
export CONDA_PREFIX="$(dirname "$(dirname "$PY")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
command -v nsys
OUT="$PWD/results/${SLURM_JOB_ID:-manual}/spreadadvanced"
mkdir -p "$OUT"
trap 'rc=$?; echo "$rc" > "$OUT/exit-code.txt"' EXIT
for checkout in "$BASELINE" "$CANDIDATE"; do
    git -C "$checkout" diff --quiet HEAD
    test -f "$checkout/src/awkward/_connect/cuda/_kernel_signatures.py"
done
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" benchmarks/cuda_migrations/spreadadvanced.py \
    --baseline "$BASELINE" --candidate "$CANDIDATE" \
    --pairs 3 --samples 100 --warmup 20 --output "$OUT"
cat "$OUT/comparison.md"
