# awkward-matrix

Cross-backend correctness and performance benchmarks for Awkward Array.

Created and maintained by Ianna Osborne. The goal is to compare Awkward revisions,
backends, hardware, and dependency versions using reproducible workloads and
explicit correctness checks.

Measurements cover host latency, CUDA event time, GPU kernel activity,
synchronization, data transfers, and temporary allocations. Reports should
preserve the source revisions and environment information needed to reproduce
results. Benchmark tooling alone does not establish a speedup or backend parity.

## CUDA benchmarks

- [Kernel migrations and completed public operations](benchmarks/cuda_migrations/README.md)
- [Selectable CPU/RawKernel/compute parity matrix](benchmarks/cuda_matrix/README.md)
- [Della workflow, startup, cache and persistent-worker harnesses](benchmarks/cuda_workflows/README.md)
- [Segment-size dispatch hints for CUDA reductions](benchmarks/cuda_segment_hints/README.md)
- [Standalone cuda.compute dispatch reproducer](reproducers/README.md)

## Explore release benchmarks in Marimo

[![Open in Marimo](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ianna/awkward-matrix/blob/main/benchmarks/highlevel/notebook.py/wasm)

Open the [Marimo notebook](benchmarks/highlevel/notebook.py) to compare runtime
and peak RSS for Awkward 2.15.0 and 2.16.0. Both releases are measured together
in CI with NumPy 2.2.6 at small (32), medium (1,024), and large (32,768) fixture
sizes. The **Saved benchmark run** selector also opens the historical comparison
across ten releases.

To run the notebook locally, install [Pixi](https://pixi.sh) and run this
command from the repository root.

```bash
pixi run --locked -e notebook notebook
```

Open the local URL printed by Marimo. The notebook loads the saved measurements
automatically. Pick a fixture size and metric to see which functions improved
or degraded between consecutive releases. Select a ranked function to see its
plots, and click a release label on either plot to open its release notes.
Use **Open measurement JSON** to explore another run.

Browse the [2.15.0 versus 2.16.0 HTML comparison](results/highlevel/2.15.0-2.16.0/comparison.html),
[download the measurement JSON](results/highlevel/2.15.0-2.16.0/measurements.json),
or inspect [all comparison rows as CSV](results/highlevel/2.15.0-2.16.0/comparisons.csv).
The [paired CI run](https://github.com/ianna/awkward-matrix/actions/runs/52284052364)
records the source revision, logs, and downloadable artifact.
The [historical comparison](results/highlevel/2.6.0-2.15.0/comparison.html) remains
available in the notebook selector.
The [benchmark instructions](benchmarks/highlevel/README.md) explain the coverage
checks, measurement method, and how to reproduce a run.

The [2.15.0 to 2.16.0 regression diagnosis](results/highlevel/profile-2.15.0-2.16.0/report.html)
includes profiling of all 25 original runtime flags, controlled experiments
attributing costs to merged PRs, and cold versus warmed RSS measurements.

## Run release benchmarks on demand

For a complete release run, select **Full Awkward release benchmarks** in
GitHub Actions and choose **Run workflow**. Enter the PyPI release, such as
`2.15.0`, and optionally a baseline release. This runs the full high-level API
inventory at small, medium, and large fixture sizes with repeated runtime and
RSS measurements. Optional dependencies and CUDA cases report their availability
in this CPU workflow.

The run summary links to an artifact containing `measurements.json`,
`comparison.html`, `comparisons.csv`, and the run log, retained for 90 days.
A baseline enables release comparisons. For a single release, the report shows
absolute measurements. Download and extract the artifact, then load its
`measurements.json` in the Marimo notebook.


In GitHub Actions, select **High-level Awkward benchmarks** and choose **Run
workflow**. The default compares Awkward 2.15.0 with the current upstream
`main` commit using five representative cases at all three fixture sizes.
Choose **full** for the complete API inventory. The run’s **Summary** page
shows coverage and changes both within and beyond ±5%. Download the linked
artifact for the complete comparisons CSV, HTML report, and notebook-ready JSON.
The [saved quick comparison](results/highlevel/main-quick/comparison.html)
shows an example of Awkward 2.15.0 against a recorded upstream commit.

Run the same comparison locally with `pixi run --locked benchmark --output
results/highlevel/new-run`. See the [benchmark instructions](benchmarks/highlevel/README.md)
for release selection and how the upstream commit is built and recorded.

## CUDA migration validation

The initial harness compares eleven CUDA migration candidates between
an Awkward baseline and candidate checkout. It includes full-buffer parity,
warmed timing, Nsight tracing, and temporary-allocation accounting. The capture
includes GPU completion while excluding the harness completion fence from
measured API counts.

```bash
python -m pip install -r requirements.txt
python benchmarks/cuda_migrations/measure.py --help
```

The measured environment also needs the matching Awkward/native checkout,
CuPy, CUDA compute dependencies, and an NVIDIA GPU. Full trace measurements
require Nsight Systems. See the [run instructions and methodology](benchmarks/cuda_migrations/README.md)
for environment setup, baseline/candidate installation, and report comparison.

The manual GPU workflow requires a self-hosted GPU runner registered to this
repository with `nsys` available. It is not automatically executable merely
because the repository exists.

## Full CUDA kernel matrix

The separate [`benchmarks/cuda_matrix`](benchmarks/cuda_matrix/README.md) harness
compares canonical CPU kernels, legacy RawKernel implementations, and candidate
cuda.compute implementations. It discovers the candidate's dispatch inventory,
imports generated fixtures, measures completed public operations, and supports
kernel/family/operation/layout/dtype selectors. Missing implementations and
coverage gaps remain explicit.

## Tests

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests
```

Native workload and integration checks additionally need a matching installed
Awkward checkout. Point them at its source tree:

```bash
AWKWARD_MATRIX_CHECKOUT=/path/to/awkward python -m pytest -q tests
```

GPU execution and published results are separate from implementation and local
tests. No performance improvement is claimed without measurements.

## Authorship

Created by Ianna Osborne for awkward-matrix, with AI assistance. Development
began on the `ianna/cuda-migration-validation` branch of her Awkward fork; these
benchmark files are maintained in this repository and are not being contributed
to Awkward. References such as #4463 refer to scikit-hep/awkward.

## License

BSD 3-Clause, copyright © 2026 Ianna Osborne. See [LICENSE](LICENSE).
