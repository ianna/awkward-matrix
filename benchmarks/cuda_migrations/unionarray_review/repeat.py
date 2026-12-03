# Copyright (c) 2026, Ianna Osborne
# SPDX-License-Identifier: BSD-3-Clause
"""Unprofiled alternating public UnionArray comparisons in fresh processes."""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

BASELINE = "6bd7c4d51772f908e297e04e2672331047b3dc44"
CANDIDATE = "ab5c22551"


def sha(checkout):
    return subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if min(args.pairs, args.iterations, args.repeats, args.warmup) < 1:
        parser.error("counts must be positive")
    paths = {name: getattr(args, name).resolve() for name in ("baseline", "candidate")}
    shas = {name: sha(path) for name, path in paths.items()}
    if shas["baseline"] != BASELINE or not shas["candidate"].startswith(CANDIDATE):
        parser.error(f"Unexpected revisions: {shas}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "shas.json").write_text(json.dumps(shas, indent=2) + "\n")
    harness = Path(__file__).resolve().parents[1] / "public_operations.py"
    comparisons = []
    for pair in range(args.pairs):
        order = (
            ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
        )
        for name in order:
            checkout = paths[name]
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join((str(checkout / "src"), str(checkout))),
            }
            command = [
                sys.executable,
                str(harness),
                "run",
                "--suite",
                "unionarray",
                "--checkout",
                str(checkout),
                "--output",
                str(output / f"{pair}-{name}.json"),
                "--warmup",
                str(args.warmup),
                "--iterations",
                str(args.iterations),
                "--repeats",
                str(args.repeats),
            ]
            with (output / f"{pair}-{name}.log").open("w") as log:
                subprocess.run(
                    command,
                    cwd=checkout,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        prefix = output / f"pair-{pair}"
        subprocess.run(
            [
                sys.executable,
                str(harness),
                "compare",
                "--baseline",
                str(output / f"{pair}-baseline.json"),
                "--candidate",
                str(output / f"{pair}-candidate.json"),
                "--output",
                str(prefix),
            ],
            check=True,
        )
        report = json.loads(prefix.with_suffix(".json").read_text())
        comparisons.append(report)
    if not all(report["public_parity_passed"] for report in comparisons):
        raise RuntimeError("Public parity failed; inspect pair reports")
    lines = [
        "# UnionArray review fixes: completed public operations",
        "",
        f"Baseline: `{shas['baseline']}`; candidate: `{shas['candidate']}`.",
        "",
        "Unprofiled alternating fresh-process pairs (B/C, C/B, B/C by default). Inputs, CPU parity checks and JIT warmup are outside timing; public calls, result construction, completion and error draining are included. Medians of process medians; ratios are candidate/baseline. This compares the review fixes with the previous PR head, not main. No profiling or native build-count instrumentation.",
        "",
        "| Case | Baseline completed us | Candidate completed us | Ratio |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, entry in enumerate(comparisons[0]["cases"]):
        entries = [report["cases"][i] for report in comparisons]
        if any(row["case"] != entry["case"] for row in entries):
            raise ValueError("Mismatched case order")
        before, after = [
            statistics.median(row[name]["median"]["completion_us"] for row in entries)
            for name in ("baseline", "candidate")
        ]
        lines.append(
            f"| {entry['case']} | {before:.3f} | {after:.3f} | {after / before:.3f} |"
        )
    lines += [
        "",
        "All pairs passed CPU output/error parity. Raw per-process samples, environments and per-pair comparisons are retained.",
    ]
    summary = "\n".join(lines) + "\n"
    (output / "comparison.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
