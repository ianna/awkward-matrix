"""CPU-only checks for the GPU benchmark's comparison classifications."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gpu_compare", Path(__file__).with_name("compare.py")
)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def result(changes):
    raw = {}
    for pair, change in enumerate(changes):
        for label, value in (("baseline", 100), ("candidate", 100 + change)):
            raw[f"{pair}-{label}"] = {
                "records": [
                    {
                        "case": "sum",
                        "rows": 32,
                        "median_us": value,
                        "pool_used_growth_bytes": 0,
                        "pool_reserved_growth_bytes": 0,
                    }
                ]
            }
    return compare.summarize(raw, len(changes))[0]


def test_no_change():
    assert result([0] * 10)["status"] == "within_5_percent"


def test_slowdown():
    assert result([10] * 10)["status"] == "regression"


def test_noisy_threshold_is_inconclusive():
    assert result([0, 10] * 5)["status"] == "inconclusive"


def test_too_few_process_pairs():
    assert result([0] * 4)["status"] == "inconclusive_too_few_pairs"
