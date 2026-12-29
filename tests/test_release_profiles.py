import sys
from types import SimpleNamespace

from benchmarks.highlevel import profile_regressions as profiles


def test_rss_baseline_is_taken_after_warmup(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "awkward", SimpleNamespace())
    monkeypatch.setattr(profiles, "Fixtures", lambda *args: None)
    monkeypatch.setattr(profiles, "bind", lambda *args: lambda: calls.append("call"))

    def sample(run):
        assert calls == ["call"] * 3
        run()
        return {"sampled": True}

    monkeypatch.setattr(profiles, "memory_sample", sample)
    args = SimpleNamespace(mode="memory", case="ak.sum", size=32, warmups=3)
    assert profiles.worker(args) == {"sampled": True}
    assert calls == ["call"] * 4


def test_resident_mappings_combine_segments(monkeypatch):
    contents = """1000-2000 r-xp 00000000 00:00 0 /env/site-packages/awkward_cpp/lib/kernel.so
Rss:                  12 kB
Private_Clean:         8 kB
Private_Dirty:         4 kB
2000-3000 rw-p 00001000 00:00 0 /env/site-packages/awkward_cpp/lib/kernel.so
Rss:                   8 kB
Private_Clean:         4 kB
Private_Dirty:         4 kB
3000-4000 rw-p 00000000 00:00 0 [heap]
Rss:                 100 kB
"""
    monkeypatch.setattr(profiles.Path, "read_text", lambda _: contents)
    assert profiles.mappings() == {
        "awkward_cpp/lib/kernel.so": {
            "Rss": 20 * 1024,
            "Private_Clean": 12 * 1024,
            "Private_Dirty": 8 * 1024,
        }
    }


def test_function_fingerprint_ignores_locations_and_docstrings(tmp_path):
    sources = [
        'def f():\n    "old documentation"\n    return 1\n',
        '\n\ndef f():\n    "new documentation"\n    return 1\n',
        "def f():\n    return 2\n",
    ]
    hashes = []
    for i, source in enumerate(sources):
        path = tmp_path / f"source_{i}.py"
        path.write_text(source)
        hashes.append(profiles.function_hash(str(path), 3 if i == 1 else 1))
    assert hashes[0] == hashes[1]
    assert hashes[0] != hashes[2]
