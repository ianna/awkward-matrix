import argparse
import cProfile
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def worker(args):
    import awkward as ak
    import awkward_cpp
    import numpy as np
    from awkward._backends.numpy import NumpyBackend

    cases = {}
    rng = np.random.default_rng(4595)
    for rows, width in ((32, 8), (4096, 8), (32, 4096)):
        for origin in (0, 2):
            data = rng.integers(0, 100000, rows * width + origin + 2, dtype=np.int64)
            offsets = np.arange(rows + 1, dtype=np.int64) * width + origin
            layout = ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(data)
            )
            reference = data[origin : origin + rows * width].reshape(rows, width)
            for op in ("sort", "argsort"):
                expected = (
                    np.sort(reference, axis=1)
                    if op == "sort"
                    else np.argsort(reference, axis=1, kind="stable")
                )
                public = getattr(ak, op)

                def call(public=public, layout=layout):
                    return public(layout)

                cases[f"public:{op}:{rows}:{width}:origin{origin}"] = (
                    call,
                    lambda out, expected=expected: np.testing.assert_array_equal(
                        np.asarray(out), expected
                    ),
                )
                output = np.full(data.size + 2, -999, dtype=np.int64)
                kernel = NumpyBackend.instance()[
                    (f"awkward_{op}", np.int64, np.int64, np.int64)
                ]

                def raw(kernel=kernel, output=output, data=data, offsets=offsets):
                    error = kernel(
                        output, data, data.size, offsets, offsets.size, True, True
                    )
                    NumpyBackend.instance().maybe_kernel_error(error)
                    return output

                oracle = output.copy()
                end = int(offsets[-1])
                if op == "sort":
                    oracle[:end] = data[:end]
                else:
                    oracle[: data.size] = np.arange(data.size)
                oracle[origin:end] = expected.ravel()
                cases[f"kernel:{op}:{rows}:{width}:origin{origin}"] = (
                    raw,
                    lambda out, oracle=oracle: np.testing.assert_array_equal(
                        out, oracle
                    ),
                )
    for origin in (0, 2):
        layout = ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([0, 3, 3, 5], dtype=np.int64) + origin),
            ak.contents.NumpyArray(np.arange(9, dtype=np.int64)),
        )
        cases[f"public:is_unique:small:origin{origin}"] = (
            lambda layout=layout: ak._do.is_unique(layout, axis=-1),
            lambda result: (
                result is True or (_ for _ in ()).throw(AssertionError(result))
            ),
        )
    results = {}
    for name, (call, check) in cases.items():
        try:
            check(call())
            for _ in range(5):
                call()
        except ValueError as exc:
            results[name] = {"error": str(exc)}
            continue
        if args.profile:
            profiler = cProfile.Profile()
            profiler.enable()
            for _ in range(100):
                call()
            profiler.disable()
            profiler.dump_stats(
                str(ROOT / f"{args.label}-{name.replace(':', '-')}.pstats")
            )
        else:
            count = 50 if ":32:8:" in name or "small" in name else 10
            samples = []
            for _ in range(9):
                start = time.perf_counter_ns()
                for _ in range(count):
                    call()
                samples.append((time.perf_counter_ns() - start) / count / 1000)
            check(call())
            results[name] = {
                "median_us": statistics.median(samples),
                "samples_us": samples,
            }
    Path(args.output).write_text(
        json.dumps(
            {"awkward": ak.__file__, "cpp": awkward_cpp.__file__, "results": results},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--label", default="worker")
    worker(parser.parse_args())
