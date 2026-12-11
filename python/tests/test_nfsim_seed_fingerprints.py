"""``scripts/nfsim_seed_fingerprints.py`` finds every change between two NFsim builds.

A refresh of the vendored NFsim that should change nothing is checked by
recording seed-1 fingerprints with the build before it and the build after it,
and comparing them (GH #519). The comparison is only worth something if it
reports each kind of change: a trajectory that moved, a run that now stops or
stops differently, and a model that is missing from one side. It also has to
pass two recordings of one build, and let a change named with ``--expect``
through while still listing it.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import bngsim
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "nfsim_seed_fingerprints.py"
_DATA = (bngsim_source_root() or REPO_ROOT) / "tests" / "data" / "nfsim"

if not bngsim._bngsim_core.HAS_NFSIM:
    pytest.skip("NFsim not compiled in", allow_module_level=True)

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(),
    reason="scripts/ is not in this checkout (installed package)",
)


@pytest.fixture(scope="module")
def tool() -> types.ModuleType:
    name = "_nfsim_seed_fingerprints_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[name]
        raise
    return mod


@pytest.fixture(scope="module")
def recording(tool, tmp_path_factory) -> dict:
    """One build's fingerprints of a model that runs and one that stops."""
    models = tmp_path_factory.mktemp("models")
    for name in ("simple_system.xml", "nan_rate_law.xml"):
        shutil.copy(_DATA / name, models / name)
    out = tmp_path_factory.mktemp("rec") / "rec.json"
    assert tool.main(["record", str(out), str(models), "--t-end", "5", "--n-points", "11"]) == 0
    recorded = json.loads(out.read_text())
    outcomes = sorted(m["outcome"] for m in recorded["models"].values())
    assert outcomes == ["ran", "stopped"], recorded
    return recorded


def _compare(tool, tmp_path, before: dict, after: dict, *expect: str) -> int:
    a, b = tmp_path / "before.json", tmp_path / "after.json"
    a.write_text(json.dumps(before))
    b.write_text(json.dumps(after))
    args = ["compare", str(a), str(b)]
    for e in expect:
        args += ["--expect", e]
    return tool.main(args)


def _key(recorded: dict, outcome: str) -> str:
    return next(k for k, m in recorded["models"].items() if m["outcome"] == outcome)


def test_a_second_recording_of_one_build_compares_the_same(tool, recording, tmp_path) -> None:
    again = tmp_path / "again.json"
    models = Path(_key(recording, "ran")).parent
    if not models.is_absolute():
        models = REPO_ROOT / models
    assert tool.main(["record", str(again), str(models), "--t-end", "5", "--n-points", "11"]) == 0
    assert _compare(tool, tmp_path, recording, json.loads(again.read_text())) == 0


def _moved(recording: dict) -> dict:
    after = json.loads(json.dumps(recording))
    after["models"][_key(recording, "ran")]["sha256"] = "0" * 64
    return after


def _now_stops(recording: dict) -> dict:
    after = json.loads(json.dumps(recording))
    after["models"][_key(recording, "ran")] = {"outcome": "stopped", "error": "ModelError: x"}
    return after


def _stops_differently(recording: dict) -> dict:
    after = json.loads(json.dumps(recording))
    after["models"][_key(recording, "stopped")]["error"] = "SimulationError: elsewhere"
    return after


def _now_times_out(recording: dict) -> dict:
    after = json.loads(json.dumps(recording))
    after["models"][_key(recording, "ran")] = {"outcome": "timeout"}
    return after


def _missing(recording: dict) -> dict:
    after = json.loads(json.dumps(recording))
    del after["models"][_key(recording, "ran")]
    return after


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_moved, "trajectory differs"),
        (_now_stops, "ran -> stopped"),
        (_stops_differently, "stops with a different error"),
        (_now_times_out, "ran -> timeout"),
        (_missing, "only in before.json"),
    ],
    ids=["moved", "now stops", "stops differently", "now times out", "missing"],
)
def test_each_kind_of_change_fails_unless_expected(
    tool, recording, tmp_path, capsys, change, why
) -> None:
    after = change(recording)
    assert _compare(tool, tmp_path, recording, after) == 1
    out = capsys.readouterr().out
    assert why in out

    changed = next(line for line in out.splitlines() if why in line)
    key = changed.split(":")[0].strip()
    assert _compare(tool, tmp_path, recording, after, Path(key).stem) == 0
    assert f"~ {key}: {why}" in capsys.readouterr().out


def test_a_model_too_slow_on_both_sides_is_counted_not_compared(
    tool, recording, tmp_path, capsys
) -> None:
    """A timeout's message holds the elapsed time, so it is not compared as an error."""
    slow = _now_times_out(recording)
    assert _compare(tool, tmp_path, slow, json.loads(json.dumps(slow))) == 0
    assert "1 not compared (timed out in both)" in capsys.readouterr().out


def test_a_timeout_is_recorded_without_its_elapsed_time(tool) -> None:
    fingerprint = tool.fingerprint(_DATA / "simple_system.xml", 1.0e9, 3, seed=1, timeout=1e-9)
    assert fingerprint == {"outcome": "timeout"}
