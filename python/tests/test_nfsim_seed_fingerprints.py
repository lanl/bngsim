"""``scripts/nfsim_seed_fingerprints.py`` finds every change between two NFsim builds.

A refresh of the vendored NFsim that should change nothing is checked by
recording seed-1 fingerprints with the build before it and the build after it,
and comparing them (GH #519). The comparison is only worth something if it
reports each kind of change: a trajectory that moved, a run that now stops,
crashes or stops differently, and a model that is missing from one side. It
also has to pass two recordings of one build, and let a change named with
``--expect`` through while still listing it, and only that model's.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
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
    """One build's fingerprints of a model that runs and two that stop."""
    models = tmp_path_factory.mktemp("models")
    for name in ("simple_system.xml", "nan_rate_law.xml", "malformed.xml"):
        shutil.copy(_DATA / name, models / name)
    out = tmp_path_factory.mktemp("rec") / "rec.json"
    assert tool.main(["record", str(out), str(models), "--t-end", "5", "--n-points", "11"]) == 0
    recorded = json.loads(out.read_text())
    outcomes = sorted(m["outcome"] for m in recorded["models"].values())
    assert outcomes == ["ran", "stopped", "stopped"], recorded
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


def _now_crashes(recording: dict) -> dict:
    after = json.loads(json.dumps(recording))
    after["models"][_key(recording, "ran")] = {"outcome": "crashed", "error": "exit status 1: x"}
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
        (_now_crashes, "ran -> crashed"),
        (_stops_differently, "stopped with a different error"),
        (_now_times_out, "ran -> timeout"),
        (_missing, "only in before.json"),
    ],
    ids=["moved", "now stops", "now crashes", "stops differently", "now times out", "missing"],
)
def test_each_kind_of_change_fails_unless_expected(
    tool, recording, tmp_path, capsys, change, why
) -> None:
    after = change(recording)
    assert _compare(tool, tmp_path, recording, after) == 1
    out = capsys.readouterr().out
    assert why in out

    changed = next(line for line in out.splitlines() if why in line)
    # The key is a path, with a drive colon on Windows.
    key = changed.rsplit(": ", 1)[0].strip()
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


def test_expect_excuses_the_model_it_names_and_no_other(tool, recording, tmp_path, capsys) -> None:
    """A part of a model's name, or its directory, excuses nothing."""
    after = _moved(recording)
    key = _key(recording, "ran")
    for near_miss in (Path(key).stem[:-1], Path(key).parent.name, "xml"):
        assert _compare(tool, tmp_path, recording, after, near_miss) == 1, near_miss
    assert _compare(tool, tmp_path, recording, after, Path(key).name) == 0
    capsys.readouterr()
    assert _compare(tool, tmp_path, recording, after, Path(key).stem, "no_such_model") == 0
    assert " ? --expect no_such_model names no model that changed" in capsys.readouterr().out


def test_recordings_at_two_seeds_are_not_compared(tool, recording, tmp_path) -> None:
    after = json.loads(json.dumps(recording))
    after["meta"]["seed"] = 2
    assert _compare(tool, tmp_path, recording, after) == 1


def test_a_recorded_error_does_not_say_where_the_checkout_is(tool) -> None:
    """NFsim names the file it could not read; the model's key stands in for its path.

    A fixture's key is its path in the checkout, so recordings made from two
    checkouts (main in a worktree beside the branch) still compare.
    """
    xml = _DATA / "malformed.xml"
    key = tool.model_key(xml)
    assert not Path(key).is_absolute(), key
    got = tool.fingerprint(xml, 1.0, 3, seed=1, timeout=5.0)
    assert got["outcome"] == "stopped" and key in got["error"], got
    for form in (str(xml.resolve()), xml.resolve().as_posix(), str(_DATA.resolve())):
        assert form not in got["error"]


def test_a_path_given_from_above_the_checkout_is_replaced_whole(tool, monkeypatch) -> None:
    """A model named from the checkout's parent (``bngsim/tests/...``) is named
    in NFsim's message twice: as given, and absolute in its log. The path as
    given is the tail of the absolute one, so replaced first it left the
    absolute one's head behind, in recordings whose set order put it first."""
    root = tool.BNGSIM_ROOT
    monkeypatch.chdir(root.parent)
    xml = Path(root.name) / "tests" / "data" / "nfsim" / "malformed.xml"
    key = tool.model_key(xml)
    message = f"Failed to load XML file: {xml} | reading xml file ({xml.resolve()})"
    assert tool._without_path(message, xml) == (
        f"Failed to load XML file: {key} | reading xml file ({key})"
    )


def test_a_process_nfsim_ends_is_recorded_as_crashed(tool, monkeypatch) -> None:
    """An exit() or a crash in NFsim ends the model's own process, not the recording."""
    xml = _DATA / "simple_system.xml"

    def ended(command, **kwargs):
        said = f"reading {xml}\nError: no such species\n"
        return subprocess.CompletedProcess(command, 1, stdout=said, stderr="")

    monkeypatch.setattr(tool.subprocess, "run", ended)
    got = tool.fingerprint_in_own_process(xml, 1.0, 3, seed=1, timeout=5.0)
    assert got == {"outcome": "crashed", "error": "exit status 1: Error: no such species"}


def test_a_process_past_its_budget_is_killed_and_recorded_as_a_timeout(tool, monkeypatch) -> None:
    def hung(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(tool.subprocess, "run", hung)
    got = tool.fingerprint_in_own_process(_DATA / "simple_system.xml", 1.0, 3, seed=1, timeout=5.0)
    assert got == {"outcome": "timeout"}


_BNGL = """\
setOption("SpeciesLabel", "HNauty")
begin parameters
  k 1
end parameters
begin reaction rules
  A() -> 0 k
end reaction rules
begin observables
  Molecules A_tot A()
end observables
generate_network({overwrite=>1})
# simulate({method=>"nf", t_end=>1200, n_steps=>120})
setConcentration("A()", 5)
simulate({method=>"ode", t_end=>3,
          n_steps=>3})
simulate({method=>"nf", t_end=>24*60*6, n_steps=>2*5})
begin actions
  simulate({method=>"nf", t_end=>1})
end actions
"""


def test_the_model_keeps_every_block_and_loses_every_action(tool) -> None:
    """Many corpus models put their observables after the reaction rules, with no
    ``begin model`` around the blocks; cutting at a block's end lost them."""
    kept = tool.model_only(_BNGL)
    assert "begin observables" in kept and "Molecules A_tot A()" in kept
    assert 'setOption("SpeciesLabel", "HNauty")' in kept
    for action in ("generate_network", "setConcentration", "simulate", "n_steps", "actions"):
        assert action not in kept, action


def test_the_horizon_skips_comments_and_reads_arithmetic(tool) -> None:
    assert tool.simulate_horizon(_BNGL) == (24 * 60 * 6, 10)
    assert tool.simulate_horizon('simulate({method=>"nf", t_end=>tEnd})') is None
