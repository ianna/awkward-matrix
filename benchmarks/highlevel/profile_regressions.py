"""Profile release regressions and cold/warm RSS with the registered fixtures."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from functools import cache
from pathlib import Path

from .cases import CASES, Fixtures
from .measure import THREAD_ENV, environment, memory_sample

PUBLIC = ("ak.Array", "ak.from_iter", "ak.to_json")
MEMORY = (*PUBLIC, "ak.sum", "ak.min", "ak.all", "ak.ArrayBuilder.boolean")
STAGES = (
    "native.fromiter",
    "native.to_buffers",
    "forms.from_json",
    "ak.from_buffers",
    "layout.to_json",
    "json.dumps",
    "json.escape_scan",
    "ak.to_json.legacy_numeric",
)


def bind(ak, fixtures, name):
    if name == "ak.to_json.legacy_numeric":
        from awkward.operations import ak_to_json

        array = fixtures.ragged
        expected = ak.to_json(array)
        ak_to_json._dumps = legacy_dumps
        assert ak.to_json(array) == expected
        return lambda: ak.to_json(array)
    if name in CASES:
        target = ak
        for part in name.split(".")[1:]:
            target = getattr(target, part)
        return CASES[name].bind(fixtures, target)
    from awkward_cpp.lib import _ext

    if name == "native.fromiter":
        rows = fixtures.rows

        def convert():
            builder = _ext.ArrayBuilder(initial=1024, resize=8)
            builder.fromiter(rows)
            return builder

        return convert
    if name in ("native.to_buffers", "forms.from_json", "ak.from_buffers"):
        builder = _ext.ArrayBuilder(initial=1024, resize=8)
        builder.fromiter(fixtures.rows)
        if name == "native.to_buffers":
            return builder.to_buffers
        formstr, length, buffers = builder.to_buffers()
        if name == "forms.from_json":
            return lambda: ak.forms.from_json(formstr)
        form = ak.forms.from_json(formstr)
        return lambda: ak.from_buffers(form, length, buffers)
    layout = fixtures.ragged.layout
    options = dict(
        nan_string=None,
        posinf_string=None,
        neginf_string=None,
        complex_record_fields=None,
        convert_bytes=None,
        behavior=None,
    )
    if name == "layout.to_json":
        return lambda: layout.to_json(**options)
    values = layout.to_json(**options)
    dumps_options = dict(
        skipkeys=True,
        ensure_ascii=False,
        check_circular=False,
        allow_nan=False,
        indent=None,
        separators=(",", ":"),
        default=None,
        sort_keys=False,
    )
    if name == "json.dumps":
        return lambda: json.dumps(values, **dumps_options)
    from awkward.operations import ak_to_json

    encoded = json.dumps(values, **dumps_options)
    if not hasattr(ak_to_json, "_non_ascii"):
        return None
    return lambda: ak_to_json._non_ascii.sub(ak_to_json._escape_non_ascii, encoded)


def legacy_dumps(values, indent, separators, convert_other):
    return json.dumps(
        values,
        skipkeys=True,
        ensure_ascii=True,
        check_circular=False,
        allow_nan=False,
        indent=indent,
        separators=separators,
        default=convert_other,
        sort_keys=False,
    )


def mappings():
    """File-backed resident pages, sampled separately from peak RSS trials."""
    found = {}
    current = None
    for line in Path("/proc/self/smaps").read_text().splitlines():
        fields = line.split()
        if fields and "-" in fields[0]:
            current = fields[-1] if len(fields) >= 6 else None
            if current and not current.startswith("/"):
                current = None
        elif (
            current
            and fields
            and fields[0] in ("Rss:", "Private_Dirty:", "Private_Clean:")
        ):
            key = current.split("site-packages/")[-1]
            item = found.setdefault(key, {})
            field = fields[0][:-1]
            item[field] = item.get(field, 0) + int(fields[1]) * 1024
    return found


@cache
def source_hashes(file):
    if not file.endswith(".py") or not Path(file).is_file():
        return {}
    tree = ast.parse(Path(file).read_text())
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for node in functions:
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
    hashes = {}
    for node in functions:
        digest = hashlib.sha256(ast.dump(node).encode()).hexdigest()
        start = min([node.lineno, *[item.lineno for item in node.decorator_list]])
        hashes[node.lineno] = hashes[start] = digest
    return hashes


def function_hash(file, line):
    return source_hashes(file).get(line)


def baseline_definitions(ak):
    import inspect
    import textwrap
    from importlib.metadata import distribution

    return {
        "source_release": ak.__version__,
        "source_license": distribution("awkward").read_text("licenses/LICENSE"),
        "merge_mappings": textwrap.dedent(inspect.getsource(ak._layout.merge_mappings)),
        "formatter": {
            name: textwrap.dedent(
                inspect.getsource(getattr(ak.prettyprint.Formatter, name))
            )
            for name in ("_find_formatter_impl", "_format_real", "_format_complex")
        },
    }


def apply_python_patch(ak, kind, path):
    definitions = json.loads(path.read_text())
    if kind == "mappings":
        namespace = {}
        exec(definitions["merge_mappings"], ak._layout.__dict__, namespace)
        ak._layout.merge_mappings = namespace["merge_mappings"]
        assert ak._layout.merge_mappings([{"x": 1}]) == {"x": 1}
    elif kind == "formatter":
        import numpy as np

        values = [np.float64(1.5), np.float64(-3.25), np.complex128(1.5 + 2.5j)]
        before = [ak.prettyprint.Formatter()(value) for value in values]
        for name, source in definitions["formatter"].items():
            namespace = {}
            exec(source, ak.prettyprint.__dict__, namespace)
            setattr(ak.prettyprint.Formatter, name, namespace[name])
        assert [ak.prettyprint.Formatter()(value) for value in values] == before
    else:
        raise ValueError(f"Unknown diagnostic patch {kind}")


def worker(args):
    import awkward as ak

    if args.mode == "environment":
        return environment(ak)
    if args.mode == "definitions":
        return baseline_definitions(ak)
    if getattr(args, "patch_source", None):
        apply_python_patch(ak, args.patch_kind, args.patch_source)
    if args.mode == "original_timing":
        from .measure import worker as benchmark_worker

        return benchmark_worker(
            ak, args.case, args.size, "timing", args.warmups, args.iterations
        )
    with tempfile.TemporaryDirectory() as temporary:
        fixtures = Fixtures(ak, args.size, Path(temporary))

        def prepare():
            return bind(ak, fixtures, args.case)

        run = prepare()
        if run is None:
            return {"status": "absent"}
        for _ in range(args.warmups):
            result = run()
            del result
            run = prepare()
        if args.mode == "validate":
            builder = run()
            form, length, buffers = builder.to_buffers()
            # fromiter appends the entire iterable as one builder value.
            assert ak.from_buffers(form, length, buffers)[0].to_list() == fixtures.rows
            assert ak.Array(fixtures.rows).to_list() == fixtures.rows
            assert ak.from_iter(fixtures.rows).to_list() == fixtures.rows
            return {"status": "passed"}
        if args.mode == "memory":
            return memory_sample(run)
        if args.mode == "mappings":
            before = mappings()
            result = run()
            after = mappings()
            del result
            return {"before": before, "after": after}
        if args.mode in ("profile", "case_profile"):
            import cProfile
            import pstats

            profiler = cProfile.Profile()
            for _ in range(args.iterations):
                if args.mode == "case_profile":
                    run = prepare()
                profiler.enable()
                result = run()
                profiler.disable()
                del result
            profiler.dump_stats(str(args.output))
            stats = pstats.Stats(profiler)
            rows = []
            for (file, line, name), (
                primitive,
                calls,
                own,
                cumulative,
                _,
            ) in stats.stats.items():
                rows.append(
                    {
                        "file": file.split("site-packages/")[-1],
                        "line": line,
                        "function": name,
                        "source_sha256": function_hash(file, line),
                        "calls": calls,
                        "primitive_calls": primitive,
                        "self_us_per_call": own * 1e6 / args.iterations,
                        "cumulative_us_per_call": cumulative * 1e6 / args.iterations,
                    }
                )
            return sorted(rows, key=lambda row: row["self_us_per_call"], reverse=True)
        samples = []
        for _ in range(9):
            start = time.perf_counter_ns()
            for _ in range(args.iterations):
                result = run()
                del result
            samples.append((time.perf_counter_ns() - start) / args.iterations)
        return {"samples_ns": samples, "median_ns": statistics.median(samples)}


def invoke(python, case, size, mode, output, *, warmups=3, iterations=100, patch=None):
    command = [
        python,
        "-m",
        "benchmarks.highlevel.profile_regressions",
        "--worker",
        "--case",
        case,
        "--size",
        str(size),
        "--mode",
        mode,
        "--warmups",
        str(warmups),
        "--iterations",
        str(iterations),
        "--output",
        str(output),
    ]
    if patch is not None:
        command.extend(["--patch-kind", patch[0], "--patch-source", str(patch[1])])
    process = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **THREAD_ENV},
        timeout=180,
    )
    return json.loads(process.stdout)


def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "environments": [],
        "timing": [],
        "profiles": [],
        "rss": [],
        "mappings": [],
        "method": {
            "sizes": args.sizes,
            "rss_warmups": [0, 1, 10],
            "rss_fresh_processes": 5,
            "timing_fresh_processes": 5,
            "timing_batches": 9,
            "timing_warmups": 3,
        },
    }
    output = args.output / "profiles.json"

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    for python in args.python:
        report["environments"].append(
            invoke(python, "ak.Array", 32, "environment", output)
        )
    # Alternate which release runs first in each paired process trial.
    for size in args.sizes:
        iterations = 100 if size == 1024 else 15
        for case in (*PUBLIC, *STAGES):
            for trial in range(5):
                for index in (0, 1) if trial % 2 == 0 else (1, 0):
                    result = invoke(
                        args.python[index],
                        case,
                        size,
                        "timing",
                        output,
                        iterations=iterations,
                    )
                    report["timing"].append(
                        dict(
                            release=index,
                            case=case,
                            size=size,
                            trial=trial,
                            result=result,
                        )
                    )
            save()
        for index, python in enumerate(args.python):
            for case in PUBLIC:
                digest = hashlib.sha256(case.encode()).hexdigest()[:12]
                path = args.output / f"{index}-{digest}-{case}-{size}.pstats"
                result = invoke(
                    python, case, size, "profile", path, iterations=iterations
                )
                report["profiles"].append(
                    dict(release=index, case=case, size=size, result=result)
                )
        for case in MEMORY:
            for warmups in (0, 1, 10):
                for trial in range(5):
                    for index in (0, 1) if trial % 2 == 0 else (1, 0):
                        result = invoke(
                            args.python[index],
                            case,
                            size,
                            "memory",
                            output,
                            warmups=warmups,
                        )
                        report["rss"].append(
                            dict(
                                release=index,
                                case=case,
                                size=size,
                                warmups=warmups,
                                trial=trial,
                                result=result,
                            )
                        )
                if sys.platform.startswith("linux"):
                    for index, python in enumerate(args.python):
                        result = invoke(
                            python, case, size, "mappings", output, warmups=warmups
                        )
                        report["mappings"].append(
                            dict(
                                release=index,
                                case=case,
                                size=size,
                                warmups=warmups,
                                result=result,
                            )
                        )
                save()
        print(f"Saved profiles and cold/warm RSS for {size} rows", flush=True)
    return 0


def collect_remaining(args):
    args.output.mkdir(parents=True, exist_ok=True)
    table = Path("results/highlevel/2.15.0-2.16.0/comparisons.csv")
    with table.open() as stream:
        selected = [
            row["api"]
            for row in csv.DictReader(stream)
            if row["metric"] == "Runtime"
            and row["fixture_rows"] == "1024"
            and row["classification"] == "Degraded"
            and row["api"] not in PUBLIC
        ]
    report = {
        "environments": [],
        "timing": [],
        "profiles": [],
        "method": {
            "sizes": args.sizes,
            "timing_fresh_processes": 5,
            "timed_calls_per_process": 200,
            "warmups": 3,
            "case_rebound_outside_each_timed_call": True,
        },
    }
    output = args.output / "remaining.json"
    for python in args.python:
        report["environments"].append(
            invoke(python, "ak.Array", 32, "environment", output)
        )
    for size in args.sizes:
        for case in selected:
            for trial in range(5):
                for index in (0, 1) if trial % 2 == 0 else (1, 0):
                    result = invoke(
                        args.python[index],
                        case,
                        size,
                        "original_timing",
                        output,
                        iterations=200,
                    )
                    report["timing"].append(
                        dict(
                            release=index,
                            case=case,
                            size=size,
                            trial=trial,
                            result=result,
                        )
                    )
            for index, python in enumerate(args.python):
                digest = hashlib.sha256(case.encode()).hexdigest()[:12]
                path = args.output / f"remaining-{index}-{digest}-{case}-{size}.pstats"
                result = invoke(
                    python, case, size, "case_profile", path, iterations=100
                )
                report["profiles"].append(
                    dict(release=index, case=case, size=size, result=result)
                )
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Profiled {case} at {size} rows", flush=True)
    return 0


def collect_python_changes(args):
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "python-changes.json"
    definitions = invoke(args.python[0], "ak.Array", 32, "definitions", output)
    source = args.output / "python-baseline-definitions.json"
    source.write_text(json.dumps(definitions, indent=2) + "\n")
    report = {
        "measurements": [],
        "baseline_sources": source.name,
        "method": {
            "timing_fresh_processes": 5,
            "timed_calls_per_process": 200,
            "warmups": 3,
            "changes_applied_only_to_candidate": True,
        },
    }
    cases = {
        "mappings": (
            "ak.without_named_axis",
            "ak.with_named_axis",
            "ak.ravel",
            "ak.without_parameters",
        ),
        "formatter": ("ak.Record.show",),
    }
    for kind, workloads in cases.items():
        for size in args.sizes:
            for case in workloads:
                for trial in range(5):
                    for variant in (
                        ("original", "restored")
                        if trial % 2 == 0
                        else ("restored", "original")
                    ):
                        result = invoke(
                            args.python[1],
                            case,
                            size,
                            "original_timing",
                            output,
                            iterations=200,
                            patch=(kind, source) if variant == "restored" else None,
                        )
                        report["measurements"].append(
                            dict(
                                kind=kind,
                                case=case,
                                size=size,
                                variant=variant,
                                trial=trial,
                                result=result,
                            )
                        )
                output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    f"Measured {kind} restoration for {case} at {size} rows", flush=True
                )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 32768])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--remaining", action="store_true")
    parser.add_argument("--python-changes", action="store_true")
    parser.add_argument("--patch-kind")
    parser.add_argument("--patch-source", type=Path)
    parser.add_argument("--case", default="ak.Array")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--mode", default="timing")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args)))
        return 0
    if len(args.python) != 2:
        parser.error(
            "provide exactly two --python interpreters, baseline then candidate"
        )
    if args.python_changes:
        return collect_python_changes(args)
    return collect_remaining(args) if args.remaining else collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
