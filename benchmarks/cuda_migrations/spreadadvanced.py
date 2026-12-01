# Copyright (c) 2026, Ianna Osborne
# SPDX-License-Identifier: BSD-3-Clause
"""Isolate warmed spreadadvanced submission and work-distribution costs."""

import argparse
import cProfile
import json
import os
import pstats
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from measure import allocation_hook, environment, nsight_metrics

NAME = "awkward_ListArray_getitem_next_range_spreadadvanced"
SHAPES = ((32, 8), (4096, 8), (32, 4096))


def fixture(rows, width):
    offsets = np.arange(rows + 1, dtype=np.int64) * width
    advanced = np.arange(rows, dtype=np.int64) + 7
    output = np.full(rows * width + 3, -123, dtype=np.int64)
    expected = output.copy()
    expected[: rows * width] = np.repeat(advanced, width)
    return output, advanced, offsets, expected


def worker(args):
    import awkward as ak
    import cupy as cp
    from awkward._backends.cupy import CupyBackend
    from awkward._connect.cuda import synchronize_cuda

    checkout = Path(args.checkout).resolve()
    if checkout / "src" not in Path(ak.__file__).resolve().parents:
        raise ValueError(f"Wrong imported checkout: {ak.__file__}")
    rows, width = args.shape
    host, advanced, offsets, expected = fixture(rows, width)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        buffers = tuple(cp.asarray(x) for x in (host, advanced, offsets))
        kernel = CupyBackend.instance()[NAME, *(x.dtype.type for x in buffers)]

        def call():
            error = kernel(*buffers, rows)
            if error is not None:
                raise AssertionError(f"Unexpected error: {error}")

        for _ in range(args.warmup):
            call()
        synchronize_cuda(stream)
        np.testing.assert_array_equal(buffers[0].get(), expected)
        report = {"environment": environment(cp, checkout), "mode": args.mode}
        if args.mode == "timing":
            samples = []
            start, end = cp.cuda.Event(), cp.cuda.Event()
            for _ in range(args.samples):
                buffers[0].fill(-123)
                stream.synchronize()
                start.record(stream)
                t0 = time.perf_counter_ns()
                call()
                t1 = time.perf_counter_ns()
                end.record(stream)
                stream.synchronize()
                synchronize_cuda(stream)
                t2 = time.perf_counter_ns()
                samples.append(
                    {
                        "host_us": (t1 - t0) / 1000,
                        "completed_us": (t2 - t0) / 1000,
                        "stream_us": cp.cuda.get_elapsed_time(start, end) * 1000,
                    }
                )
                np.testing.assert_array_equal(buffers[0].get(), expected)
            report["samples"] = samples
            report["median"] = {
                k: statistics.median(x[k] for x in samples) for k in samples[0]
            }
        elif args.mode == "profile":
            profile = cProfile.Profile()
            profile.enable()
            for _ in range(args.samples):
                call()
            profile.disable()
            stream.synchronize()
            profile.dump_stats(str(args.output) + ".pstats")
            stats = pstats.Stats(profile)
            report["exclusive_host"] = [
                {
                    "function": f"{file}:{line}:{name}",
                    "calls": value[1],
                    "self_us_per_call": value[2] * 1e6 / args.samples,
                }
                for (file, line, name), value in sorted(
                    stats.stats.items(), key=lambda x: x[1][2], reverse=True
                )[:40]
            ]
        elif args.mode == "allocation":
            hook = allocation_hook(cp)
            with hook:
                call()
            stream.synchronize()
            report["allocations"] = {
                "requests": hook.requests,
                "requested_bytes": hook.requested_bytes,
                "upstream_bytes": hook.upstream_bytes,
                "peak_live_bytes": hook.peak_live_bytes,
            }
        else:
            cp.cuda.nvtx.RangePush("capture")
            cp.cuda.nvtx.RangePush("measure")
            call()
            cp.cuda.nvtx.RangePop()
            stream.synchronize()
            cp.cuda.nvtx.RangePop()
        np.testing.assert_array_equal(buffers[0].get(), expected)
        report["parity"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for pair in range(args.pairs):
        order = (
            ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
        )
        for label in order:
            checkout = Path(getattr(args, label)).resolve()
            python = getattr(args, label + "_python") or sys.executable
            env = dict(os.environ, PYTHONPATH=str(checkout / "src"))
            for rows, width in SHAPES:
                modes = (
                    ("timing", "profile", "allocation", "trace")
                    if pair == 0
                    else ("timing",)
                )
                for mode in modes:
                    output = args.output / f"{label}-{pair}-{rows}-{width}-{mode}.json"
                    command = [
                        python,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--checkout",
                        str(checkout),
                        "--shape",
                        str(rows),
                        str(width),
                        "--mode",
                        mode,
                        "--samples",
                        str(args.samples),
                        "--warmup",
                        str(args.warmup),
                        "--output",
                        str(output),
                    ]
                    if mode == "trace":
                        trace = str(output.with_suffix(""))
                        command = [
                            "nsys",
                            "profile",
                            "--trace=cuda,nvtx",
                            "--sample=none",
                            "--cuda-memory-usage=true",
                            "--capture-range=nvtx",
                            "--nvtx-capture=capture",
                            "--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0",
                            "--capture-range-end=stop",
                            "--force-overwrite=true",
                            f"--output={trace}",
                            *command,
                        ]
                    subprocess.run(command, env=env, check=True)
                    data = json.loads(output.read_text())
                    if mode == "trace":
                        subprocess.run(
                            [
                                "nsys",
                                "export",
                                "--type=sqlite",
                                "--force-overwrite=true",
                                f"--output={trace}.sqlite",
                                f"{trace}.nsys-rep",
                            ],
                            check=True,
                        )
                        data["trace"] = nsight_metrics(trace + ".sqlite")
                        with sqlite3.connect(trace + ".sqlite") as db:
                            db.row_factory = sqlite3.Row
                            kernels = [
                                dict(row)
                                for row in db.execute(
                                    "SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"
                                )
                            ]
                        data["trace"]["kernel_launch_count"] = len(kernels)
                        data["trace"]["kernel_activity"] = kernels
                        output.write_text(json.dumps(data, indent=2) + "\n")
                    data.update(label=label, pair=pair, shape=[rows, width])
                    results.append(data)
    (args.output / "reports.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        "# Isolated spreadadvanced",
        "",
        "Unprofiled medians of process medians; alternating fresh-process pairs. "
        "JIT, resets and parity checks are outside timing. Completed includes error draining. "
        "Stream times include submission gaps. Profiles/allocation/trace passes run separately; "
        "exclusive self times avoid counting nested callers twice. No public-analysis speedup claim.",
        "",
        "| Shape | Variant | Host us | Completed us | Stream us |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for shape in SHAPES:
        reference = None
        for label in ("baseline", "candidate"):
            entries = [
                r
                for r in results
                if r["mode"] == "timing"
                and r["shape"] == list(shape)
                and r["label"] == label
            ]
            identity = [
                {
                    k: r["environment"][k]
                    for k in (
                        "device",
                        "packages",
                        "python",
                        "cuda_runtime",
                        "cuda_driver",
                    )
                }
                for r in entries
            ]
            if reference is None:
                reference = identity[0]
            if any(x != reference for x in identity):
                raise ValueError(
                    "Environment mismatch; inspect raw reports before comparing"
                )
            values = [
                statistics.median(r["median"][k] for r in entries)
                for k in ("host_us", "completed_us", "stream_us")
            ]
            lines.append(
                f"| {shape[0]}:{shape[1]} | {label} | "
                + " | ".join(f"{v:.3f}" for v in values)
                + " |"
            )
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--baseline-python")
    parser.add_argument("--candidate-python")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--checkout")
    parser.add_argument("--shape", nargs=2, type=int)
    parser.add_argument("--mode", choices=("timing", "profile", "allocation", "trace"))
    args = parser.parse_args()
    if min(args.pairs, args.samples, args.warmup) <= 0:
        parser.error("counts must be positive")
    if args.worker:
        if not (args.checkout and args.shape and args.mode):
            parser.error("worker requires checkout, shape and mode")
        worker(args)
    else:
        if not (args.baseline and args.candidate):
            parser.error("baseline and candidate required")
        run(args)


if __name__ == "__main__":
    main()
