# PR #4597 versus main: CPU

Main: `7058306fbb84f67883b19297fe9b0a9d40baab72`; candidate: `2b4d361fda311b717f662c78a91128e403133a9a`.

Three alternating fresh-process pairs, nine batches per process. Values are medians of process medians in microseconds. Inputs, warmup and output checks are outside timing. Direct-kernel timing includes dispatch and error checking; public timing includes result construction. Profiling runs separately. Both native libraries were built locally using the same environment. No GPU measurements.

| Case | Main µs | PR µs | PR/main |
| --- | ---: | ---: | ---: |
| public:sort:32:8:origin0 | 24.778 | 22.397 | 0.904 |
| kernel:sort:32:8:origin0 | 4.033 | 4.136 | 1.025 |
| public:argsort:32:8:origin0 | 23.877 | 23.712 | 0.993 |
| kernel:argsort:32:8:origin0 | 4.259 | 3.925 | 0.922 |
| public:sort:32:8:origin2 | 25.692 | 26.056 | 1.014 |
| kernel:sort:32:8:origin2 | rejects nonzero origin | passes | — |
| public:argsort:32:8:origin2 | 26.762 | 27.037 | 1.010 |
| kernel:argsort:32:8:origin2 | rejects nonzero origin | passes | — |
| public:sort:4096:8:origin0 | 119.750 | 120.150 | 1.003 |
| kernel:sort:4096:8:origin0 | 79.229 | 91.188 | 1.151 |
| public:argsort:4096:8:origin0 | 107.058 | 81.838 | 0.764 |
| kernel:argsort:4096:8:origin0 | 82.796 | 63.562 | 0.768 |
| public:sort:4096:8:origin2 | 125.458 | 117.175 | 0.934 |
| kernel:sort:4096:8:origin2 | rejects nonzero origin | passes | — |
| public:argsort:4096:8:origin2 | 129.729 | 96.179 | 0.741 |
| kernel:argsort:4096:8:origin2 | rejects nonzero origin | passes | — |
| public:sort:32:4096:origin0 | 3864.071 | 3923.421 | 1.015 |
| kernel:sort:32:4096:origin0 | 3841.312 | 4016.004 | 1.045 |
| public:argsort:32:4096:origin0 | 4015.483 | 3816.608 | 0.950 |
| kernel:argsort:32:4096:origin0 | 3900.179 | 3806.963 | 0.976 |
| public:sort:32:4096:origin2 | 3953.150 | 4009.817 | 1.014 |
| kernel:sort:32:4096:origin2 | rejects nonzero origin | passes | — |
| public:argsort:32:4096:origin2 | 3987.012 | 3886.858 | 0.975 |
| kernel:argsort:32:4096:origin2 | rejects nonzero origin | passes | — |
| public:is_unique:small:origin0 | 23.445 | 23.683 | 1.010 |
| public:is_unique:small:origin2 | rejects nonzero origin | passes | — |

Environment: macOS 15.7.3 arm64, Python 3.12.9, same compiler/build environment for both native libraries.

Interpretation:
- This is a correctness fix, not evidence of a general sorting speedup.
- Public sort ratios span 0.904–1.015; public argsort ratios span 0.741–1.010 in this run. Treat apparent gains cautiously.
- The normalized 4096×8 direct-sort process medians varied from 74.4–101.3 µs on main and 79.0–92.2 µs on the PR. Its aggregate 1.151 ratio is not sufficient to establish a regression.
- The nonzero-origin uniqueness reproducer passes at a median 23.313 µs on the PR; main rejects it, so no speedup ratio is meaningful.
- Separate profiles show identical public sort call counts: one sort-kernel dispatch, five index reads and three index constructions per operation. Small-case host costs are dispatch/index handling; long-row native work dominates.
- GPU profiling remains unperformed. CUDA adds origin to the existing packed metadata read and restores uncovered output prefixes; its overhead needs actual GPU measurements.
