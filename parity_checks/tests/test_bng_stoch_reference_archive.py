"""The BNG stochastic reference archive (issue #805).

``bng_stoch_run.py --write-reference-archive`` records each job's legacy side:
the artifact BNG2.pl built and every reference ensemble the job ran, keyed by
what it was asked for. ``--reference-archive`` replays them with neither
BNG2.pl nor the legacy binary. An entry that no longer matches its job is
stale; a replay that needs an ensemble the recorded run never ran is
unreplayable; neither is compared. The end-to-end test records a few SSA jobs
(one per legacy call kind) and replays them with BNG unavailable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bng_parity"))

import bng_stoch_run as bsr  # noqa: E402

_BNG = HERE.parent / "bng_parity"


def _spec(tmp_path, **change):
    return {
        "key": "m.bngl:ssa",
        "model_id": "m.bngl",
        "track": "ssa",
        "n_rep": 10,
        "seed_base": 1,
        "nf_bscb": True,
        "inject": None,
        "archive_bng_version": bsr.bc.REFERENCE_BNG_VERSION,
        **change,
    }


def _ens(n_rep, value):
    t = np.linspace(0.0, 1.0, 5)
    return t, np.full((n_rep, 5, 2), float(value)), ["A", "B"]


def _record(tmp_path, spec, bngl="the model"):
    arch, work = tmp_path / "arch", tmp_path / "work"
    work.mkdir(exist_ok=True)
    live = bsr.Legacy(spec, bngl, record_to=arch)

    def build():
        (work / "built.net").write_text("begin parameters\nend parameters\n")
        return work / "built.net", 1.5, ""

    live.build(build, work, ".net")
    live.check_run({"t_start": 0.0, "t_end": 1.0, "n_steps": 4}, False)
    live.call("legacy:10:1", lambda: (*_ens(10, 3.0), {"ensemble_sec": 0.2}))
    live.call("roadrunner:5:10:1", lambda: None)
    with pytest.raises(OSError):
        live.call("legacy:20:11", lambda: (_ for _ in ()).throw(OSError("edgepop")))
    return arch


def test_everything_the_live_run_recorded_comes_back(tmp_path):
    spec = _spec(tmp_path)
    arch = _record(tmp_path, spec)
    replay = bsr.Legacy(spec, "the model", replay=arch)
    assert replay.stale == ""
    out = tmp_path / "replay"
    out.mkdir()
    artifact, sec, err = replay.build(lambda: pytest.fail("built again"), out, ".net")
    assert artifact.read_text().startswith("begin parameters") and (sec, err) == (1.5, "")
    replay.check_run({"t_start": 0.0, "t_end": 1.0, "n_steps": 4}, False)
    t, v, n, timing = replay.call("legacy:10:1", pytest.fail)
    np.testing.assert_array_equal(v, _ens(10, 3.0)[1])
    assert n == ["A", "B"] and timing == {
        "ensemble_sec": 0.2,
        "replayed_from_archive": True,
        "reference_version": replay.reference_version,
    }
    assert replay.call("roadrunner:5:10:1", pytest.fail) is None
    # A recorded failure is raised again under its class name, as the live one was.
    with pytest.raises(RuntimeError) as exc:
        replay.call("legacy:20:11", pytest.fail)
    assert type(exc.value).__name__ == "OSError" and str(exc.value) == "edgepop"


def test_an_ensemble_the_recorded_run_never_ran_is_unreplayable(tmp_path):
    spec = _spec(tmp_path)
    replay = bsr.Legacy(spec, "the model", replay=_record(tmp_path, spec))
    with pytest.raises(bsr.ArchiveMiss, match="legacy:70:31") as miss:
        replay.call("legacy:70:31", pytest.fail)  # an escalation rung it never reached
    res = bsr._not_from_archive(
        {"value": 0.5, "escalation": []}, replay, miss.value, "run_network"
    )
    assert (res["status"], res["reference_refusal"], res["value"]) == (
        "reference_failed",
        "archive_unreplayable",
        None,
    )
    assert "escalation" not in res
    assert res["exception"].startswith("run_network (archive): archive_unreplayable: ")
    # ...and an archive miss is never swallowed as an escalation that "aborted".
    with pytest.raises(bsr.ArchiveMiss):
        bsr._run_escalation(
            _ens(10, 1.0),
            _ens(10, 2.0),
            "diff",
            0.5,
            "",
            "ensemble_frac_pass",
            0.99,
            n_rep_base=10,
            seed_base=1,
            compare=lambda b, leg: ("diff", 0.5, "", "ensemble_frac_pass", 0.99),
            escalate=lambda d, s, r: replay.call("legacy:70:31", pytest.fail),
        )


def test_an_entry_that_no_longer_matches_its_job_is_stale(tmp_path):
    arch = _record(tmp_path, _spec(tmp_path))
    for spec, bngl, field in (
        (_spec(tmp_path), "another model", "bngl_sha256"),
        (_spec(tmp_path, inject="simulate({method=>'ssa'})"), "the model", "inject_sha256"),
        (_spec(tmp_path, n_rep=30), "the model", "n_rep"),
        (_spec(tmp_path, seed_base=2), "the model", "seed_base"),
    ):
        assert bsr.Legacy(spec, bngl, replay=arch).stale == f"the job's {field} changed"
    assert bsr.Legacy(_spec(tmp_path, key="x:ssa"), "the model", replay=arch).stale == (
        "no entry for this job"
    )
    replay = bsr.Legacy(_spec(tmp_path), "the model", replay=arch)
    with pytest.raises(bsr.ArchiveMiss, match="the run's t_end, mode changed"):
        replay.check_run({"t_start": 0.0, "t_end": 2.0, "n_steps": 4}, True)
    assert replay.refusal == "archive_stale"  # not unreplayable


def test_an_unreadable_entry_is_refused_rather_than_raised(tmp_path):
    """np.load used to raise in Legacy(), outside the worker's try, so the worker
    died and the row was EXCEPTION blamed on bngsim."""
    spec = _spec(tmp_path)
    path = bsr._archive_file(tmp_path / "arch", spec["key"])
    path.parent.mkdir()
    path.write_bytes(b"not an npz")
    replay = bsr.Legacy(spec, "the model", replay=tmp_path / "arch")
    with pytest.raises(bsr.ArchiveMiss) as miss:
        replay.build(lambda: pytest.fail("built on a replay"), tmp_path, ".net")
    res = bsr._not_from_archive({}, replay, miss.value, "run_network")
    assert res["reference_refusal"] == "archive_unreadable"
    assert res["exception"].startswith("run_network (archive): archive_unreadable: ")


def test_keys_that_sanitize_alike_get_their_own_files(tmp_path):
    assert bsr._archive_file(tmp_path, "a/b.bngl:ssa") != bsr._archive_file(
        tmp_path, "a_b.bngl:ssa"
    )


def test_a_replay_names_the_bng_version_the_entry_recorded(tmp_path):
    spec = _spec(tmp_path)
    arch = _record(tmp_path, spec)
    replay = bsr.Legacy(spec, "the model", replay=arch)
    assert replay.stale == ""
    assert replay.reference_version == bsr.bc.REFERENCE_BNG_VERSION
    *_ens, timing = replay.call("legacy:10:1", pytest.fail)
    assert timing["reference_version"] == bsr.bc.REFERENCE_BNG_VERSION
    assert timing["replayed_from_archive"] is True


@pytest.mark.parametrize("track", ["ssa", "nf"])
def test_an_entry_another_bionetgen_recorded_is_stale(tmp_path, track):
    """The identity names the BioNetGen that recorded the entry, and a replay asks
    for the nightly's (#2173). An archive recorded with the parity group's 2.9.3,
    or kept across a move of the pin, is no reference for this one."""
    arch = _record(tmp_path, _spec(tmp_path, track=track, archive_bng_version="2.9.3"))
    replay = bsr.Legacy(_spec(tmp_path, track=track), "the model", replay=arch)
    assert replay.stale == (
        "the job's reference_version changed (recorded with BioNetGen 2.9.3; the reference "
        f"is {bsr.bc.REFERENCE_BNG_VERSION})"
    )
    assert replay.refusal == "archive_stale"
    with pytest.raises(bsr.ArchiveMiss):
        replay.build(lambda: pytest.fail("built on a replay"), tmp_path, ".net")
    # The row does not claim the pinned BioNetGen for an entry it could not use.
    assert replay.reference_version is None


def test_a_replay_with_no_usable_entry_names_no_bionetgen(tmp_path):
    """A replay asks for the pinned BioNetGen, but only an entry it reads says which
    BioNetGen made the reference: with none, the row's version is None."""
    spec = _spec(tmp_path)
    assert bsr.Legacy(spec, "the model", replay=tmp_path / "empty").reference_version is None
    path = bsr._archive_file(tmp_path / "arch", spec["key"])
    path.parent.mkdir()
    path.write_bytes(b"not an npz")
    unreadable = bsr.Legacy(spec, "the model", replay=tmp_path / "arch")
    assert unreadable.refusal == "archive_unreadable"
    assert unreadable.reference_version is None


def test_a_replay_asks_for_the_pinned_bionetgen_and_a_recording_names_its_own(tmp_path):
    root = tmp_path / "BioNetGen-2.9.3"
    root.mkdir()
    (root / "VERSION").write_text("2.9.3\n")
    (root / "BNG2.pl").write_text("")
    bng2_pl = str(root / "BNG2.pl")
    assert bsr.bc.archive_reference_version(bng2_pl, replay=False) == "2.9.3"
    assert bsr.bc.archive_reference_version(None, replay=True) == bsr.bc.REFERENCE_BNG_VERSION
    assert bsr.bc.archive_reference_version(bng2_pl, replay=True) == bsr.bc.REFERENCE_BNG_VERSION


def test_the_committed_bng_archives_are_the_pinned_bionetgen_s():
    """A move of the pin without a new archive would leave every bng replay row
    archive_stale, and an archive recorded with another BioNetGen, or with none
    named, would too: the committed manifest must name the pinned one alone."""
    manifest = json.loads((HERE.parent / "nightly" / "reference_archive.json").read_text())
    bng = {
        r["id"]: r["reference_versions"]
        for r in manifest["records"]
        if r.get("reference_engine") == "bng"
    }
    assert set(bng) == {"bng_ode", "bng_ssa", "bng_nf"}
    for suite, recorded in bng.items():
        assert recorded == [bsr.bc.REFERENCE_BNG_VERSION], (suite, recorded)


def test_the_pinned_bionetgen_is_the_one_the_nightly_fetches():
    """REFERENCE_BNG_VERSION and the workflow's BNG_URL move together, or every
    replay is stale (the pin moved, the constant did not) or a stale archive
    replays (the reverse)."""
    import re

    workflow = HERE.parent.parent / ".github" / "workflows" / "nightly-parity.yml"
    urls = re.findall(r"^\s*BNG_URL:\s*(\S+)", workflow.read_text(), re.M)
    assert len(urls) == 1, urls
    ver = bsr.bc.REFERENCE_BNG_VERSION
    assert urls[0].endswith(f"/BioNetGen-{ver}/BioNetGen-{ver}-linux.tar.gz"), urls[0]


def test_a_failed_write_never_reads_as_the_legacy_run_failing(tmp_path, capsys):
    """The write used to raise out of call(), into the caller's ``except
    Exception``, which took it for the legacy ensemble failing."""
    (tmp_path / "arch").write_text("a file where the archive directory should be")
    live = bsr.Legacy(_spec(tmp_path), "the model", record_to=tmp_path / "arch")
    out = live.call("legacy:10:1", lambda: (*_ens(10, 3.0), {"ensemble_sec": 0.2}))
    np.testing.assert_array_equal(out[1], _ens(10, 3.0)[1])
    assert live.write_error
    assert "entry not written" in capsys.readouterr().err


def test_a_failure_recorded_under_a_shorter_timeout_is_unreplayable(tmp_path):
    spec = _spec(tmp_path, sub_timeout=60.0)
    arch = _record(tmp_path, spec)  # legacy:20:11 raised, under 60 s
    same = bsr.Legacy(spec, "the model", replay=arch)
    with pytest.raises(RuntimeError, match="edgepop"):
        same.call("legacy:20:11", pytest.fail)
    longer = bsr.Legacy({**spec, "sub_timeout": 600.0}, "the model", replay=arch)
    with pytest.raises(
        bsr.ArchiveMiss, match="failed under a 60s timeout, and this run allows 600s"
    ):
        longer.call("legacy:20:11", pytest.fail)
    # A result that came back is a reference whatever the timeout.
    assert longer.call("legacy:10:1", pytest.fail)[1].shape == (10, 5, 2)


def test_with_neither_flag_the_legacy_side_passes_straight_through(tmp_path):
    live = bsr.Legacy(_spec(tmp_path), "the model")
    gone = tmp_path / "removed.net"  # built, then cleaned up: never read back
    assert live.build(lambda: (gone, 1.0, ""), tmp_path, ".net") == (gone, 1.0, "")
    live.check_run({"t_start": 0.0, "t_end": 1.0, "n_steps": 4}, False)
    out = live.call("legacy:10:1", lambda: _ens(10, 3.0))
    assert out[2] == ["A", "B"] and live.arrays == {} and live.meta["calls"] == {}


def test_the_two_flags_are_exclusive():
    proc = subprocess.run(
        [
            sys.executable,
            str(_BNG / "bng_stoch_run.py"),
            "--track",
            "ssa",
            "--reference-archive",
            "a",
            "--write-reference-archive",
            "b",
        ],
        capture_output=True,
        text=True,
        cwd=_BNG,
        timeout=120,
    )
    assert proc.returncode != 0 and "--write-reference-archive records one" in proc.stderr


# A single-segment pass, a carry-over (native protocol) pass, a run_network
# failure scored against the fallback oracles, and an escalated borderline.
_MY = "original/bngl_models/my_models"
_E2E = ",".join(
    f"{_MY}/{m}.bngl"
    for m in ("ssa/PushPull", "ode/gardner2000_toggle_swtich", "ode/v18", "ssa/ExampleModel5_v2")
)


def _bng_tools() -> bool:
    """BNG2.pl and run_network of the BioNetGen the runner resolves."""
    from _core import resolve_bng

    r = resolve_bng()
    return r.ok and (r.root / "bin" / "run_network").is_file()


def _bng_is_the_pinned_one() -> bool:
    """A replay asks for the nightly's BioNetGen, so only a recording made with it
    replays (an older one is archive_stale, as the unit tests above check). The
    BioNetGen is the one the runner resolves, $BNG2_PL before $BNGPATH."""
    from _core import resolve_bng

    r = resolve_bng()
    return r.ok and bsr.versions.bng_version(str(r.bng2_pl)) == bsr.bc.REFERENCE_BNG_VERSION


def _run(tmp_path, *args, env=None):
    out = tmp_path / f"report{len(list(tmp_path.glob('report*')))}.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_BNG / "bng_stoch_run.py"),
            "--track",
            "ssa",
            "--models",
            _E2E,
            "--workers",
            "4",
            "--timeout",
            "300",
            "--out",
            str(out),
            *args,
        ],
        capture_output=True,
        text=True,
        cwd=_BNG,
        timeout=1800,
        env=env,
    )
    assert out.exists(), proc.stdout[-2000:] + proc.stderr[-2000:]
    return {r["model_id"]: r for r in json.loads(out.read_text())["results"]}


def test_a_replay_without_bng_reproduces_the_live_verdicts(tmp_path):
    pytest.importorskip("bngsim")
    if not _bng_tools() or shutil.which("perl") is None:
        pytest.skip("BioNetGen not available (set BNGPATH or BNG2_PL)")
    if not _bng_is_the_pinned_one():
        pytest.skip(f"a replayable recording needs BioNetGen {bsr.bc.REFERENCE_BNG_VERSION}")
    if not all((_BNG / "models" / m).is_file() for m in _E2E.split(",")):
        pytest.skip("BNG corpus not in this checkout")
    arch = tmp_path / "arch"
    live = _run(tmp_path, "--write-reference-archive", str(arch))
    assert len(list(arch.glob("*.npz"))) == len(live) == 4
    # Neither BNG2.pl nor run_network can be found by the replay or its workers.
    replay = _run(
        tmp_path,
        "--reference-archive",
        str(arch),
        env={**{k: v for k, v in os.environ.items() if k != "BNG2_PL"}, "BNGPATH": "/nonexistent"},
    )
    assert set(replay) == set(live)
    for model_id, row in live.items():
        got = replay[model_id]
        assert (got["outcome"], got["value"], got["comment"], got["exception"]) == (
            row["outcome"],
            row["value"],
            row["comment"],
            row["exception"],
        ), model_id
        if (row.get("timing") or {}).get("legacy"):  # absent where run_network failed
            assert got["timing"]["legacy"]["replayed_from_archive"] is True
