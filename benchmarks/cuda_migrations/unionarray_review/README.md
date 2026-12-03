# UnionArray review-fix repeat

Compare previous #4486 head `6bd7c4d51772f908e297e04e2672331047b3dc44`
with `ab5c22551` (runtime length/tag reuse and metadata-only CCCL bindings).
This is not a main comparison. Della focused job 18909198 was reported passing
by the author; its detailed logs and exact SHA have not been archived here.

Prepare both detached Awkward worktrees on the login node, including editable
build metadata (`awkward/_version.py`) and generated CUDA signatures. Use the
same installed awkward-cpp and environment for both. Do not rebuild native
kernels or install packages inside the timed job.

From CUDA_BENCH with awkward-cuda-validation activated:

```bash
sbatch --export=ALL \
  awkward-matrix-union-repeat/benchmarks/cuda_migrations/unionarray_review/run-della.sbatch \
  unionarray-before unionarray-review awkward-matrix-union-repeat
```

The runner tests the candidate, then runs three alternating fresh-process
pairs of the six public UnionArray cases. Each process warms its workload;
completion/error draining is inside timing, inputs/reference construction and
CPU parity checks are outside. No profiling/allocation tracing/build counting
runs in these processes. Output is `results/JOBID/unionarray-repeat/`, including
raw samples, environments, pair comparisons and `comparison.md`. Nonpassing
parity or failed commands produce a nonzero exit-code.txt. Timing regressions
are reported for review, not silently turned into correctness failures.

The default cases measure warmed fixed shapes, not cold startup across varying
lengths. Native build counting and memory diagnostics remain separate passes.
AI assistance: OpenAI Codex assisted with this runner and documentation.
