"""Attribute bounded-fixture construction costs using diagnostic native builds.

The modified builds are experiments on finite numeric fixtures. They are never
installed into a production environment or used for recursion-safety tests.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
from pathlib import Path

from .profile_regressions import invoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source / "awkward-cpp/src/python/content.cpp"
    original = source.read_text()
    guard = "  builder_fromiter_depth_guard guard;"
    void_check = (
        "else if (PyObject_TypeCheck(obj.ptr(), builder_fromiter_numpy_void()))"
    )
    assert original.count(guard) == original.count(void_check) == 1
    report = {
        "source_commit": subprocess.check_output(
            ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "compiler": subprocess.check_output(["c++", "--version"], text=True),
        "note": "Diagnostic native builds on finite numeric fixtures only.",
        "measurements": [],
    }
    output = args.output / "native-builder.json"
    variants = (
        ("original", False, False),
        ("without-depth-guard", True, False),
        ("without-void-check", False, True),
        ("without-both", True, True),
        ("original-repeat", False, False),
    )
    try:
        for name, remove_guard, remove_void in variants:
            contents = original
            if remove_guard:
                contents = contents.replace(
                    guard,
                    "  // Diagnostic bounded-fixture experiment: depth guard omitted.",
                )
            if remove_void:
                contents = contents.replace(void_check, "else if (false)")
            source.write_text(contents)
            patch = difflib.unified_diff(
                original.splitlines(True),
                contents.splitlines(True),
                fromfile="original/content.cpp",
                tofile=f"{name}/content.cpp",
            )
            (args.output / f"{name}.patch").write_text("".join(patch))
            command = [
                "uv",
                "pip",
                "install",
                "--python",
                args.python,
                "--no-build-isolation",
                "--force-reinstall",
                "--no-deps",
                str(args.source / "awkward-cpp"),
            ]
            with (args.output / f"{name}-build.log").open("w") as log:
                subprocess.run(
                    command,
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": "2"},
                )
            # Validate conversion in each modified build before timing it.
            subprocess.run(
                [
                    args.python,
                    "-c",
                    "import awkward as ak; from awkward_cpp.lib import _ext; "
                    "rows=[[float((i+j)%11) for j in range(i%5+2)] for i in range(32768)]; "
                    "b=_ext.ArrayBuilder(initial=1024,resize=8); b.fromiter(rows); "
                    "form,length,buffers=b.to_buffers(); "
                    "assert ak.from_buffers(form,length,buffers).to_list()==rows; "
                    "assert ak.Array(rows).to_list()==rows; "
                    "assert ak.from_iter(rows).to_list()==rows",
                ],
                check=True,
            )
            for size in (1024, 32768):
                for case in ("ak.Array", "ak.from_iter", "native.fromiter"):
                    for trial in range(5):
                        result = invoke(
                            args.python,
                            case,
                            size,
                            "timing",
                            output,
                            iterations=100 if size == 1024 else 15,
                        )
                        report["measurements"].append(
                            dict(
                                variant=name,
                                case=case,
                                size=size,
                                trial=trial,
                                result=result,
                            )
                        )
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Measured native builder variant {name}", flush=True)
    finally:
        source.write_text(original)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
