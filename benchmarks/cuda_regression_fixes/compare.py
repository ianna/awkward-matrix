"""Paired, synchronized GPU checks for Awkward PRs 4819--4822.

The controller uses only the standard library; GPU dependencies live in workers.
"""

import argparse
import csv
import importlib.metadata
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def worker(args):
    import awkward as ak
    import cupy as cp
    import numpy as np

    def sync():
        cp.cuda.runtime.deviceSynchronize()

    records = []
    for rows in args.rows:
        # Deterministic ragged input: empty through seven-element rows.
        lengths = np.arange(rows, dtype=np.int64) % 8
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        values = (np.arange(int(offsets[-1]), dtype=np.float64) % 97) / 8
        cpu = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(values)
            )
        )
        gpu = ak.to_backend(cpu, "cuda")
        data = ak.to_list(cpu)
        named_cpu = ak.with_named_axis(cpu, ("row", "item"))
        named_gpu = ak.with_named_axis(gpu, ("row", "item"))
        record_cpu = ak.zip({"x": cpu, "y": cpu + 1}, depth_limit=1)[min(7, rows - 1)]
        record_gpu = ak.to_backend(record_cpu, "cuda")
        cases = {
            "Array_python_to_cuda": (
                lambda: ak.Array(data, backend="cuda"),
                lambda: ak.Array(data),
            ),
            "from_iter_to_cuda": (
                lambda: ak.to_backend(ak.from_iter(data), "cuda"),
                lambda: ak.from_iter(data),
            ),
            "to_json_cuda": (lambda: ak.to_json(gpu), lambda: ak.to_json(cpu)),
            "Record_show_cuda": (
                lambda: record_gpu.show(stream=None),
                lambda: record_cpu.show(stream=None),
            ),
            "without_named_axis_cuda": (
                lambda: ak.without_named_axis(named_gpu),
                lambda: ak.without_named_axis(named_cpu),
            ),
            "sum_axis1": (lambda: ak.sum(gpu, axis=1), lambda: ak.sum(cpu, axis=1)),
            "sum_all": (lambda: ak.sum(gpu, axis=None), lambda: ak.sum(cpu, axis=None)),
            "sort_axis1": (lambda: ak.sort(gpu, axis=1), lambda: ak.sort(cpu, axis=1)),
            "argsort_axis1": (
                lambda: ak.argsort(gpu, axis=1),
                lambda: ak.argsort(cpu, axis=1),
            ),
            "flatten": (lambda: ak.flatten(gpu), lambda: ak.flatten(cpu)),
        }
        for name, (operation, reference) in cases.items():
            expected = reference()
            actual = operation()
            sync()
            if isinstance(expected, str):
                assert actual == expected, name
            else:
                np.testing.assert_equal(ak.to_list(actual), ak.to_list(expected))
                if isinstance(actual, ak.Array):
                    assert ak.backend(actual) == "cuda", name
            del actual
            for _ in range(args.warmup):
                result = operation()
                sync()
                del result
            samples = []
            for _ in range(args.samples):
                sync()
                start = time.perf_counter_ns()
                for _ in range(args.loops):
                    result = operation()
                    sync()
                    del result
                samples.append((time.perf_counter_ns() - start) / args.loops / 1000)
            # Retained pool bytes, NOT peak device memory or process-wide GPU RSS.
            pool = cp.get_default_memory_pool()
            sync()
            used_before, reserved_before = pool.used_bytes(), pool.total_bytes()
            for _ in range(args.memory_iterations):
                result = operation()
                sync()
                del result
            sync()
            records.append(
                {
                    "case": name,
                    "rows": rows,
                    "samples_us": samples,
                    "median_us": statistics.median(samples),
                    "pool_used_growth_bytes": pool.used_bytes() - used_before,
                    "pool_reserved_growth_bytes": pool.total_bytes() - reserved_before,
                }
            )
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    payload = {
        "records": records,
        "environment": {
            "python": sys.version,
            "awkward": ak.__version__,
            "awkward_file": ak.__file__,
            "packages": {
                d.metadata["Name"]: d.version
                for d in importlib.metadata.distributions()
            },
            "gpu": str(properties["name"]),
            "runtime": cp.cuda.runtime.runtimeGetVersion(),
            "driver": cp.cuda.runtime.driverGetVersion(),
        },
    }
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


def summarize(raw, pairs):
    rng = random.Random(4819)
    by_key = {}
    for pair in range(pairs):
        base = {(r["case"], r["rows"]): r for r in raw[f"{pair}-baseline"]["records"]}
        for candidate in raw[f"{pair}-candidate"]["records"]:
            key = candidate["case"], candidate["rows"]
            by_key.setdefault(key, []).append((base[key], candidate))
    summary = []
    for (case, rows), observations in sorted(by_key.items()):
        # Each independently launched process is one observation, not each loop.
        ratios = [math.log(c["median_us"] / b["median_us"]) for b, c in observations]
        boots = sorted(
            math.expm1(statistics.mean(rng.choices(ratios, k=pairs))) * 100
            for _ in range(10000)
        )
        low, high = boots[250], boots[9749]
        status = (
            "regression"
            if low > 5
            else "within_5_percent"
            if high <= 5
            else "inconclusive"
        )
        if pairs < 5:
            status = "inconclusive_too_few_pairs"
        summary.append(
            {
                "case": case,
                "rows": rows,
                "baseline_us": statistics.median(
                    b["median_us"] for b, c in observations
                ),
                "candidate_us": statistics.median(
                    c["median_us"] for b, c in observations
                ),
                "change_percent": math.expm1(statistics.mean(ratios)) * 100,
                "bootstrap_low_percent": low,
                "bootstrap_high_percent": high,
                "status": status,
                "baseline_max_pool_used_growth": max(
                    b["pool_used_growth_bytes"] for b, c in observations
                ),
                "candidate_max_pool_used_growth": max(
                    c["pool_used_growth_bytes"] for b, c in observations
                ),
                "baseline_max_pool_reserved_growth": max(
                    b["pool_reserved_growth_bytes"] for b, c in observations
                ),
                "candidate_max_pool_reserved_growth": max(
                    c["pool_reserved_growth_bytes"] for b, c in observations
                ),
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-python")
    parser.add_argument("--candidate-python")
    parser.add_argument("--output", required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--rows", nargs="+", type=int, default=[32, 1024, 32768])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--loops", type=int, default=10)
    parser.add_argument("--memory-iterations", type=int, default=100)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    for name in ("pairs", "warmup", "samples", "loops", "memory_iterations"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if any(n < 1 for n in args.rows):
        parser.error("rows must be positive")
    if args.worker:
        worker(args)
        return
    if not args.baseline_python or not args.candidate_python:
        parser.error("both Python environments are required")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = {}
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    # Isolate compiler caches across versions, retain each cache across pairs.
    for pair in range(args.pairs):
        order = (
            ["baseline", "candidate"] if pair % 2 == 0 else ["candidate", "baseline"]
        )
        for label in order:
            path = out / f"{pair}-{label}.json"
            env["CUPY_CACHE_DIR"] = str(out / f"cache-{label}")
            cmd = [
                getattr(args, f"{label}_python"),
                str(Path(__file__).resolve()),
                "--worker",
                "--output",
                str(path),
                "--rows",
                *map(str, args.rows),
            ]
            for flag in ("warmup", "samples", "loops", "memory_iterations"):
                cmd.extend(["--" + flag.replace("_", "-"), str(getattr(args, flag))])
            print(f"pair {pair + 1}/{args.pairs}: {label}", flush=True)
            subprocess.run(cmd, cwd=out, env=env, check=True)
            raw[f"{pair}-{label}"] = json.loads(path.read_text())
    base_packages = raw["0-baseline"]["environment"]["packages"]
    candidate_packages = raw["0-candidate"]["environment"]["packages"]
    ignored = {"awkward", "awkward-cpp"}
    if {k: v for k, v in base_packages.items() if k.lower() not in ignored} != {
        k: v for k, v in candidate_packages.items() if k.lower() not in ignored
    }:
        raise RuntimeError(
            "Dependency versions differ; raw data saved, comparison rejected"
        )
    summary = summarize(raw, args.pairs)
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines = [
        "# CUDA regression verification",
        "",
        "Positive runtime change means slower.",
        "",
        "| Operation | Rows | Change | Bootstrap 95% interval | Assessment |",
        "|---|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(
            f"| {row['case']} | {row['rows']} | {row['change_percent']:+.2f}% | "
            f"[{row['bootstrap_low_percent']:+.2f}%, {row['bootstrap_high_percent']:+.2f}%] | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "Intervals are exploratory, pointwise, and not corrected for multiple comparisons.",
            "Pool growth is retained CuPy pool memory after warmup, not peak GPU memory.",
            "Other CUDA allocators and transient peaks are not covered. See raw JSON and comparison.csv.",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(out / "report.md")
    if any(r["status"] == "regression" for r in summary):
        raise SystemExit(1)
    if any(r["status"].startswith("inconclusive") for r in summary):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
