# Isolated spreadadvanced diagnostics

AI-assisted implementation and tests developed with OpenAI Codex.

This is a measurement follow-up to #4481, not a kernel optimization. It isolates
`awkward_ListArray_getitem_next_range_spreadadvanced` at 32:8, 4096:8 and
32:4096. Output capacity includes an untouched tail, and every timed call is
checked against the canonical non-overlapping repeat result outside timing.
Do not infer overlap correctness from this fixture; the PR contract suite covers it.

Prepare two clean source checkouts on the login node, generate their CUDA
signatures, and install matching native dependencies before submission. Nothing
is downloaded or installed in the job. By default both sources use the supplied
Python/native library; choose revisions compatible with that native package.
The Python driver additionally accepts --baseline-python and --candidate-python
for separately prepared environments. It rejects differing runtime/package/device
metadata before publishing a comparison (awkward/native versions are recorded
separately). Run on an otherwise idle GPU.

From the awkward-matrix repository on Della, with nsys on PATH:

```bash
sbatch --export=NONE benchmarks/cuda_migrations/della-spreadadvanced.sbatch \
  /home/iosborne/.conda/envs/awkward-cuda-validation/bin/python \
  /absolute/path/to/baseline /absolute/path/to/listarray
```

The job requests one GPU without an explicit partition. It sets CUDA headers to
the selected conda toolkit rather than the system toolkit. No native version
pins or source checkouts are modified.

Three fresh-process pairs alternate baseline/candidate order. Timing includes
backend wrapper/dispatch and result checking for errors, but excludes setup/JIT,
reset, CPU parity and initial/final event bookkeeping. Completed time includes
the end-event recording, stream completion and Awkward error draining. Stream
time includes submission gaps, not just device work. Raw samples are retained.

Each first-pair shape also runs three separate warmed diagnostic processes:

- cProfile `.pstats` plus largest exclusive self times: inspect `_setup`/cache
  lookup, construction, bind/clear, allocation and transform submission. Nested
  cumulative durations overlap and must not be summed. Profiles perturb timing.
- Allocation hook: request count/bytes, upstream bytes and peak observed live
  storage. These are instrumented observations, not driver allocation totals.
- Nsight: one warmed call inside `measure`, fenced inside the outer `capture`.
  SQLite and `.nsys-rep` retain kernel launch count, grid/block activity,
  CUDA API count/duration, synchronization, transfers and GPU busy time.
  No nsys installation means failure, not silently missing launch diagnostics.

Use `comparison.md` for unprofiled host/completed/stream measurements;
`reports.json`, per-process JSON, `.pstats` and Nsight exports explain costs.
Compare work-distribution/launch changes against both host and stream times
before changing production defaults. No GPU results are claimed by this change.
