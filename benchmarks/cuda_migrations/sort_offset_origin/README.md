# Nonzero sort-offset correctness and completed-call overhead (#4597)

This harness was moved from
`scikit-hep/awkward:studies/sort_offset_origin/benchmark.py` at
`84328d35c045450f09e71fdb7743a7badb5f72a7`, in response to review on
[Awkward #4597](https://github.com/scikit-hep/awkward/pull/4597#discussion_r4771406619).
The GPU script is preserved without execution changes. It is benchmark code,
not part of Awkward's package or correctness implementation.

## GPU comparison

Prepare separate Awkward baseline and candidate checkouts on the login node,
using the same CUDA validation environment. Generate kernel signatures and
install each checkout editable to generate version metadata. Worker processes
select each source through PYTHONPATH. This harness measures CUDA; it uses the
same installed awkward-cpp library for both variants, and CPU reference arrays
are produced with NumPy outside timing. Do not reuse this setup for a native
CPU-kernel comparison: each CPU variant needs its own matching native build.

On a GPU allocation:

```bash
python benchmarks/cuda_migrations/sort_offset_origin/benchmark.py \
  --baseline /home/iosborne/Projects/CUDA_BENCH/sort4597-main \
  --candidate /home/iosborne/Projects/CUDA_BENCH/sort4597-pr \
  --pairs 3 --samples 100 --warmup 5 \
  --output results/sort-offset-origin
```

The paths above match the author's Della checkouts; verify both SHAs before
running. The script records them in `shas.json`. Submit using the cluster's
current GPU allocation rules; prepare/download dependencies on a login node.

Three alternating fresh-process pairs compare sort and argsort, direct kernels
and public operations, shapes 32×8 / 4096×8 / 32×4096, and origins 0 / 2.
Unprofiled completed-call timing includes completion and error draining.
Inputs, warmup and CPU parity checks are excluded. Separate `*-profile*.json`
and `.pstats` files are diagnostic only, not benchmark latencies. Direct
kernel timings must not be presented as public-analysis measurements.

The pre-fix baseline rejects valid nonzero-origin direct kernels. These are
reported as correctness differences, not speedup ratios. Assertions compare
output values and preserved prefix/tail regions. Do not change the baseline
or candidate source under running workers.

## Archived evidence

- [Della 18829284](evidence/della-18829284.md): historical overhead before the
  follow-up optimization.
- [Della 18829439](evidence/della-18829439.md): retained optimized candidate
  `fe6a32093`, measured public ratios 0.988–1.001 against baseline main.
- [CPU comparison](evidence/cpu/comparison.md),
  [separate CPU host profiles](evidence/cpu/profiles.md), raw process JSON and
  environment metadata under `evidence/cpu/`. Original absolute source paths
  in raw JSON are provenance, not required local paths.

GPU evidence was supplied by the author as job report excerpts. Original GPU
raw samples, full environment records, allocation traces and pstats remain in
Della job directories and are not claimed to be archived here. The CPU report
is a local macOS arm64 comparison with independently built native libraries;
its direct-kernel timings varied and do not prove a general speedup.

`cpu_benchmark.py` preserves the CPU worker used for the archived measurement:

```bash
PYTHONPATH=/path/to/baseline/src:/path/to/matching/native-install \
  python benchmarks/cuda_migrations/sort_offset_origin/cpu_benchmark.py \
  --output results/cpu-baseline.json
```

Run each variant in a fresh process with its matching native library and
alternate order. Add `--profile --label baseline` for a separate diagnostic
pass; profiling output is never a benchmark timing. Recorded CPU SHAs are in
the archived comparison, not inferred from the installed package version.

The unrelated cold-thread IndexedArray cache fix has been split out of #4597.
Its extraction does not change the sort algorithm measured here. All reported
measurements remain tied to their exact historical SHAs; they must not be
presented as measurements of a later refactored head.
