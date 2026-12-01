# Copyright (c) 2026, Ianna Osborne
# SPDX-License-Identifier: BSD-3-Clause
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

DIRECTORY = Path(__file__).resolve().parents[1] / "benchmarks/cuda_migrations"
for name in ("workloads", "measure", "spreadadvanced"):
    spec = importlib.util.spec_from_file_location(name, DIRECTORY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
spread = sys.modules["spreadadvanced"]


@pytest.mark.parametrize("rows,width", spread.SHAPES)
def test_fixture_tail_and_row_distribution(rows, width):
    output, advanced, offsets, expected = spread.fixture(rows, width)
    assert np.all(output == -123)
    for row in (0, rows // 2, rows - 1):
        np.testing.assert_array_equal(
            expected[offsets[row] : offsets[row + 1]], advanced[row]
        )
    np.testing.assert_array_equal(expected[-3:], [-123] * 3)


def test_driver_alternates_and_separates_diagnostics(tmp_path, monkeypatch):
    calls = []
    identity = dict.fromkeys(
        ("device", "packages", "python", "cuda_runtime", "cuda_driver"), "same"
    )

    def fake_run(command, **kwargs):
        if command[:2] == ["nsys", "export"]:
            path = next(
                x.split("=", 1)[1] for x in command if x.startswith("--output=")
            )
            with sqlite3.connect(path) as db:
                db.execute(
                    "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (gridX INTEGER, blockX INTEGER)"
                )
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (32, 128)")
            return
        mode = command[command.index("--mode") + 1]
        output = Path(command[command.index("--output") + 1])
        calls.append((output.name, mode))
        output.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "environment": identity,
                    "parity": True,
                    "median": {"host_us": 10, "completed_us": 20, "stream_us": 15},
                }
            )
        )
        assert "PYTHONPATH" in kwargs["env"]

    monkeypatch.setattr(spread.subprocess, "run", fake_run)
    monkeypatch.setattr(spread, "nsight_metrics", lambda _: {"api_calls": {}})
    spread.run(
        SimpleNamespace(
            output=tmp_path,
            pairs=2,
            samples=3,
            warmup=2,
            baseline="baseline",
            candidate="candidate",
            baseline_python=None,
            candidate_python=None,
        )
    )
    timing = [name for name, mode in calls if mode == "timing"]
    assert [x.split("-")[0] for x in timing] == (
        ["baseline"] * 3 + ["candidate"] * 6 + ["baseline"] * 3
    )
    assert sum(mode == "profile" for _, mode in calls) == 6
    data = json.loads((tmp_path / "reports.json").read_text())
    assert all(
        row["trace"]["kernel_launch_count"] == 1
        for row in data
        if row["mode"] == "trace"
    )
    assert (tmp_path / "comparison.md").is_file()
