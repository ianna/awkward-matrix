"""Summarize the saved 2.15/2.16 profiling and controlled experiments."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from html import escape
from pathlib import Path


def median_us(records):
    if not records:
        return None
    if "median_ns" in records[0]["result"]:
        values = [record["result"]["median_ns"] for record in records]
    else:
        values = [
            value for record in records for value in record["result"]["samples_ns"]
        ]
    return statistics.median(values) / 1000


def change(before, after):
    return (after / before - 1) * 100


def select(records, **fields):
    return [
        record
        for record in records
        if all(record[key] == value for key, value in fields.items())
    ]


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def generate(folder):
    def read(name):
        return json.loads((folder / name).read_text())

    wheels = read("profiles.json")
    remaining = read("remaining.json")
    native = read("native/native-builder.json")
    python = read("python-changes.json")
    attribution = read("merged-pr-attribution.json")
    with (folder.parent / "2.15.0-2.16.0/comparisons.csv").open() as stream:
        flagged = [
            row
            for row in csv.DictReader(stream)
            if row["metric"] == "Runtime"
            and row["fixture_rows"] == "1024"
            and row["classification"] == "Degraded"
        ]
    assert len(flagged) == 25
    assert len(remaining["timing"]) == 22 * 2 * 2 * 5
    assert len(wheels["rss"]) == 7 * 2 * 3 * 5 * 2
    assert len(native["measurements"]) == 5 * 3 * 2 * 5
    assert len(python["measurements"]) == 5 * 2 * 2 * 5
    for report in (wheels, remaining):
        a, b = report["environments"]
        assert [a["awkward"], b["awkward"]] == ["2.15.0", "2.16.0"]
        for field in ("python", "platform", "machine", "threads", "packages"):
            assert a[field] == b[field], field
    for row in remaining["timing"]:
        assert row["result"]["status"] == "measured"
        assert len(row["result"]["samples_ns"]) == 200

    assigned = {
        "ak.Array": "#4392",
        "ak.from_iter": "#4392",
        "ak.Record": "#4392, shared native conversion path",
        "ak.to_json": "#4624",
        "ak.Record.show": "#4619, partial contribution",
        "ak.without_named_axis": "#4616, partial contribution",
    }
    followup = []
    for row in sorted(flagged, key=lambda item: item["api"]):
        case = row["api"]
        report = (
            wheels if case in ("ak.Array", "ak.from_iter", "ak.to_json") else remaining
        )
        values = {}
        for size in (1024, 32768):
            before, after = [
                median_us(select(report["timing"], case=case, size=size, release=i))
                for i in (0, 1)
            ]
            values[size] = (before, after, change(before, after))
        note = assigned.get(case)
        if note is None:
            note = (
                "No >5% increase in medium retest"
                if values[1024][2] <= 5
                else "Unattributed; difference below 0.1 microsecond"
            )
        followup.append(
            {
                "api": case,
                "original_change_pct": float(row["change_pct"]),
                "baseline_us": values[1024][0],
                "candidate_us": values[1024][1],
                "medium_change_pct": values[1024][2],
                "large_change_pct": values[32768][2],
                "attribution": note,
            }
        )
    with (folder / "attribution.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=followup[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(followup)

    sections = [
        "<h1>Awkward 2.15.0 to 2.16.0 regression diagnosis</h1>",
        "<p>Linux measurements with Python 3.12 and NumPy 2.2.6. Each release pair used matching dependencies on one runner. Separate experiments used separate runners, so compare versions within each experiment.</p>",
        "<h2>Merged PR contributions</h2>",
        "<ul><li><strong>#4392</strong> added recursion bookkeeping on every value visited by the native fromiter conversion, plus a NumPy void-scalar check. Controlled native builds identify the depth check as the dominant construction cost. Record construction uses the same path.</li>",
        "<li><strong>#4624</strong> added a regular-expression scan after JSON encoding. The scan costs about 135 microseconds at 1,024 rows and 4.31 milliseconds at 32,768 rows. Restoring the previous encoding path on numeric fixtures removes the measured slowdown and preserves their exact output.</li>",
        "<li><strong>#4619</strong> replaced bound numeric formatting methods with keyword-bound functools.partial callbacks to eliminate reference cycles. Restoring the old formatter reduces typical Record.show time by about 3–4%. One medium-size restored process was substantially slower. Raw per-process samples preserve this variability. This is a partial performance attribution.</li>",
        "<li><strong>#4616</strong> replaced the single-mapping shortcut with a generator-based identity check. Restoring the earlier helper reduces without_named_axis time by about 1–5%. The contribution is smaller than the complete release difference.</li></ul>",
    ]
    sections.append(
        "<p>"
        + " · ".join(
            f'<a href="https://github.com/scikit-hep/awkward/pull/{pr["number"]}">PR #{pr["number"]}</a>'
            for pr in attribution["pull_requests"]
        )
        + "</p>"
    )
    sections += [
        "<h2>All 25 original runtime flags</h2>",
        "<p>Seventeen of the other 22 workloads fall within ±5% in the longer medium-size retest. The five remaining flags are Record, Record.show, without_named_axis, ArrayBuilder.List, and ArrayBuilder.null. The last two differ by approximately 61 and 16 nanoseconds. The null call is native and is unresolved by cProfile. The List context wrappers are unchanged. These experiments do not identify a responsible PR for either tiny difference. Flags classify observed medians using a 5% cutoff.</p>",
        table(
            [
                "API",
                "Original medium change",
                "Retest 2.15 µs",
                "Retest 2.16 µs",
                "Medium change",
                "Large change",
                "Attribution",
            ],
            [
                [
                    r["api"],
                    f"{r['original_change_pct']:+.1f}%",
                    f"{r['baseline_us']:.3f}",
                    f"{r['candidate_us']:.3f}",
                    f"{r['medium_change_pct']:+.1f}%",
                    f"{r['large_change_pct']:+.1f}%",
                    r["attribution"],
                ]
                for r in followup
            ],
        ),
    ]

    stage_rows = []
    for size in (1024, 32768):
        for case in (
            "ak.Array",
            "ak.from_iter",
            "native.fromiter",
            "native.to_buffers",
            "forms.from_json",
            "ak.from_buffers",
            "ak.to_json",
            "layout.to_json",
            "json.dumps",
            "json.escape_scan",
            "ak.to_json.legacy_numeric",
        ):
            values = [
                median_us(
                    [
                        r
                        for r in select(
                            wheels["timing"], case=case, size=size, release=i
                        )
                        if "median_ns" in r["result"]
                    ]
                )
                for i in (0, 1)
            ]
            stage_rows.append(
                [
                    case,
                    size,
                    *["—" if value is None else f"{value:.3f}" for value in values],
                    "—" if None in values else f"{change(*values):+.1f}%",
                ]
            )
    sections += [
        "<h2>Release-wheel stages</h2>",
        table(["Stage", "Rows", "2.15 µs", "2.16 µs", "Change"], stage_rows),
    ]
    native_rows = []
    for size in (1024, 32768):
        for case in ("ak.Array", "ak.from_iter", "native.fromiter"):
            values = [
                median_us(
                    select(
                        native["measurements"], case=case, size=size, variant=variant
                    )
                )
                for variant in (
                    "original",
                    "without-depth-guard",
                    "without-void-check",
                    "without-both",
                    "original-repeat",
                )
            ]
            native_rows.append([case, size, *[f"{value:.3f}" for value in values]])
    sections += [
        "<h2>Controlled native builds of 2.16.0</h2>",
        "<p>All variants use the same source checkout, compiler, build dependencies, and flags. Only the selected checks differ. Every modified build passes the finite numeric conversion assertions before timing. The original build is repeated last to check drift. These diagnostic variants omit safeguards on bounded fixtures. Production optimizations must retain recursion protection and supported scalar behavior.</p>",
        table(
            [
                "API",
                "Rows",
                "Original µs",
                "No depth check µs",
                "No void check µs",
                "Neither check µs",
                "Original repeated µs",
            ],
            native_rows,
        ),
    ]
    python_rows = []
    for size in (1024, 32768):
        for case in sorted({r["case"] for r in python["measurements"]}):
            values = [
                median_us(
                    select(
                        python["measurements"], case=case, size=size, variant=variant
                    )
                )
                for variant in ("original", "restored")
            ]
            python_rows.append(
                [
                    case,
                    size,
                    f"{values[0]:.3f}",
                    f"{values[1]:.3f}",
                    f"{change(*values):+.1f}%",
                ]
            )
    sections += [
        "<h2>Controlled Python restorations within 2.16.0</h2>",
        "<p>Exact helper definitions come from the installed 2.15.0 wheel. The candidate is measured before and after restoring the selected helpers in separate fresh processes, with order alternated by trial. Representative formatter outputs are checked. The formatter restoration reintroduces the old reference-cycle behavior.</p>",
        table(
            ["API", "Rows", "Current µs", "Earlier helper µs", "Restoration change"],
            python_rows,
        ),
    ]

    rss_rows = []
    for size in (1024, 32768):
        for case in dict.fromkeys(r["case"] for r in wheels["rss"]):
            values = [
                statistics.median(
                    r["result"]["delta_bytes"] / 1024
                    for r in select(
                        wheels["rss"], case=case, size=size, release=i, warmups=warmups
                    )
                )
                for warmups in (0, 10)
                for i in (0, 1)
            ]
            rss_rows.append([case, size, *values])
    sections += [
        "<h2>Cold and warmed incremental peak RSS</h2>",
        "<p>Each cell is the median of five fresh processes, using Linux VmHWM reset after fixture setup and any warmups. The original 124 KiB sum gap does not reproduce in this cold retest. After ten warmups both releases add zero KiB for the medium sum fixture. The approximately 100 KiB cold ArrayBuilder.boolean gap largely disappears after warmup.</p>",
        "<p>Separate smaps probes show 96 KiB of newly resident libawkward.so pages for the cold 2.16 boolean operation. The medium Array operation faults in 64 KiB in 2.15 and 112 KiB in 2.16. These file-backed pages remain resident after warmup and enter the next baseline. Warmed incremental RSS also benefits from allocator reuse. The data support first-use residency costs and do not establish a size-proportional allocation regression or identify a unique responsible PR for library-page layout.</p>",
        table(
            [
                "API",
                "Rows",
                "Cold 2.15 KiB",
                "Cold 2.16 KiB",
                "10 warmups 2.15 KiB",
                "10 warmups 2.16 KiB",
            ],
            rss_rows,
        ),
        "<h2>Methods and saved evidence</h2>",
        "<p>Stage timers and native variants use five fresh processes with nine batches per process. Each batch averages 100 calls at medium size or 15 calls at large size. Batch timers include result disposal within each iteration. Tables use the median of process medians. The remaining-function retest and Python restorations use five fresh processes with 200 individually timed calls each, rebinding stateful cases outside every timed interval. These per-call intervals exclude preparation and result disposal, matching the original benchmark boundary. Their tables use the median of all 1,000 samples. Timing has three warmups. cProfile runs separately. RSS has five independent processes per release, size, API, and warmup count (0, 1, 10). smaps has one separate probe per configuration.</p>",
        '<p><a href="attribution.csv">All flags as CSV</a> · <a href="profiles.json">Stage timing, cProfile, RSS and smaps JSON</a> · <a href="remaining.json">Remaining 22 workloads</a> · <a href="native/native-builder.json">Native controls</a> · <a href="python-changes.json">Python controls</a> · <a href="merged-pr-attribution.json">Merged PR metadata</a></p>',
        '<p>CI evidence: <a href="https://github.com/ianna/awkward-matrix/actions/runs/52521664995">successful wheel/RSS stage</a>, <a href="https://github.com/ianna/awkward-matrix/actions/runs/52523200834">successful native controls</a>, <a href="https://github.com/ianna/awkward-matrix/actions/runs/52523104656">remaining functions</a>, <a href="https://github.com/ianna/awkward-matrix/actions/runs/52524840884">Python controls</a>. The initial native setup failed and was retried with the required build backend; only the successful native control data are used here. Raw pstats files are saved alongside the JSON. remaining-profile-files.json maps archive names to filenames compatible with case-insensitive filesystems.</p>',
    ]
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Awkward regression diagnosis</title><style>body{font-family:system-ui,sans-serif;max-width:1500px;margin:32px auto;padding:0 20px;line-height:1.55;color:#20252a}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{border:1px solid #d7dce0;padding:7px;text-align:left}th{background:#eef2f5}tr:nth-child(even){background:#fafbfc}a{color:#075bb5}h2{margin-top:36px}</style><body>'
        + "\n".join(sections)
        + "</body></html>"
    )
    (folder / "report.html").write_text(document)
    print(f"Saved {folder / 'report.html'} and attribution.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)


if __name__ == "__main__":
    main()
