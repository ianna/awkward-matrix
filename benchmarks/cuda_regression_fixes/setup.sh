#!/usr/bin/env bash
# Run on a suitable build/login node, after activating a working GPU environment.
set -euo pipefail
: "${VERIFY_ROOT:?set VERIFY_ROOT to a new absolute scratch directory}"
PY_GPU="${PY_GPU:-$(command -v python)}"
mkdir -p "$VERIFY_ROOT"
cd "$VERIFY_ROOT"
# Refuse to reuse source trees: no accidental changes to an existing checkout.
test ! -e source
git clone https://github.com/scikit-hep/awkward.git source
cd source
git remote add ianna https://github.com/ianna/awkward.git
git fetch ianna ianna/from-iter-scalar-fast-path ianna/to-json-ascii-fast-path \
  ianna/formatter-no-cycle-fast-path ianna/merge-mappings-single-input-fast-path
BASE=640fe5c03351b54e29bd0eccd2ae4d55511200d3
git worktree add --detach "$VERIFY_ROOT/baseline" "$BASE"
git worktree add -b ianna/della-regression-verification "$VERIFY_ROOT/candidate" "$BASE"
cd "$VERIFY_ROOT/candidate"
# Pin the reviewed commits, rather than moving PR heads. No upstream changes mixed in.
git -c user.name='GPU verification' -c user.email='verification@localhost' cherry-pick \
  9d41edff3 4734311a7 5b1228585 0ebccd540
# Install shared dependencies ONCE before creating either overlay environment.
# Activate a dedicated environment: this intentionally installs test/build tools there.
"$PY_GPU" -m pip install -r "$VERIFY_ROOT/baseline/requirements-test-gpu.txt" \
  'scikit-build-core>=1.0' 'pybind11>=3' cmake ninja hatchling \
  hatch-fancy-pypi-readme packaging pandas
for label in baseline candidate; do
  cd "$VERIFY_ROOT/$label"
  git submodule update --init --recursive
  "$PY_GPU" -m venv --system-site-packages "$VERIFY_ROOT/env-$label"
  PY="$VERIFY_ROOT/env-$label/bin/python"
  "$PY" dev/copy-cpp-headers.py
  "$PY" dev/generate-kernel-signatures.py
  "$PY" dev/generate-tests.py
  CMAKE_BUILD_PARALLEL_LEVEL=4 "$PY" -m pip install --force-reinstall --no-deps --no-build-isolation ./awkward-cpp
  "$PY" -m pip install --force-reinstall --no-deps --no-build-isolation .
  "$PY" -m pip freeze > "$VERIFY_ROOT/$label-packages.txt"
  git rev-parse HEAD > "$VERIFY_ROOT/$label-commit.txt"
  "$PY" -c 'import awkward, awkward_cpp; print(awkward.__file__); print(awkward_cpp.__file__)'
done
