"""A replay judges each model over the horizon its recorded run reached (issue #1603).

On a live run the SSA screen gives each bngsim replicate ``REP_WALL_CAP`` seconds
and falls back to a shorter horizon when one takes longer, so the speed of the
runner picks the horizon. MODEL2003200001, whose replicates took 0.50-0.55 s of
the 0.6 s, read PASS on one night and ``archive_unreplayable`` on the next.

These tests play the same model on runners of different speed. ``_on_a_runner``
stands in for the wall clock: it gives a replicate a length proportional to its
horizon, and raises bngsim's own ``SimulationTimeout`` where that length is over
the cap the screen asked for. Everything else is real, with bngsim's SSA on other
seeds standing in for RoadRunner's gillespie.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import ssa_attribution as SA
import ssa_screen as SS

bngsim = pytest.importorskip("bngsim")

T_END = 20.0
# Seconds one replicate takes over the full horizon: well inside REP_WALL_CAP, just
# inside it, just past it, a runner at half that speed, and one where even a tenth
# of the horizon is past it.
SPEEDS = (0.06, 0.59, 0.61, 1.2, 12.0)


def _sbml(path: Path, species, reactions) -> str:
    libsbml = pytest.importorskip("libsbml")

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId(path.stem)
    c = m.createCompartment()
    c.setId("C")
    c.setSize(1)
    c.setConstant(True)
    for sid, ic in species:
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment("C")
        sp.setInitialAmount(ic)
        sp.setHasOnlySubstanceUnits(True)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    for rid, reactant, product, law in reactions:
        r = m.createReaction()
        r.setId(rid)
        r.setReversible(False)
        for sid, make in ((reactant, r.createReactant), (product, r.createProduct)):
            if sid:
                ref = make()
                ref.setSpecies(sid)
                ref.setStoichiometry(1)
                ref.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    path.write_text(libsbml.writeSBMLToString(doc))
    return str(path)


def _active(tmp_path) -> str:
    """Plenty of molecules at any horizon, so a shorter one is still compared."""
    return _sbml(
        tmp_path / "active.xml",
        [("A", 100.0), ("B", 0.0)],
        [("J0", "A", None, "0.1*A"), ("J1", None, "B", "5")],
    )


def _quiet(tmp_path) -> str:
    """0.4 molecules of B on average at ``T_END``, under the floor of 2, and 4 at
    ten times ``T_END``: judged over the extended horizon."""
    return _sbml(tmp_path / "quiet.xml", [("B", 0.0)], [("J0", None, "B", "0.02")])


class _Queue:
    def __init__(self):
        self.items: list = []

    def put(self, item):
        self.items.append(item)


@pytest.fixture
def screen(tmp_path, monkeypatch):
    """``screen(xml, full_sec, record_to=... | replay=...)`` -> (the worker's row, the
    horizons it ran bngsim's ensemble over). bngsim raises over ``fails_over``."""
    real = SS.rc.bn_ssa_replicates
    monkeypatch.setattr(SS, "PROBE_DIR", tmp_path / "_probe")
    monkeypatch.setattr(SS.rc, "measure_ssa_warmup", lambda **k: {})
    monkeypatch.setattr(SS.rc, "set_rr_quiet", lambda: None)
    monkeypatch.setattr(SS.versions, "roadrunner_version", lambda: "9.9.9-test")

    def rr_ssa(xml, t_start, t_end, n_points, n, seed_base):
        times, arr, names, _diag, timing = real(xml, t_start, t_end, n_points, n, seed_base + 777)
        return times, arr, names, timing

    def no_roadrunner(*args, **kwargs):
        raise AssertionError("RoadRunner was run during a replay")

    def run(xml, full_sec, *, record_to=None, replay=None, fails_over=None):
        horizons: list[float] = []

        def on_this_runner(xml_, t_start, t_end, *args, rep_timeout=None):
            horizons.append(float(t_end))
            if rep_timeout is not None and full_sec * float(t_end) / T_END > rep_timeout:
                raise bngsim.SimulationTimeout("a replicate ran past the cap")
            if float(t_end) == fails_over:
                raise bngsim.SimulationError("a broken engine")
            return real(xml_, t_start, t_end, *args)

        monkeypatch.setattr(SS.rc, "bn_ssa_replicates", on_this_runner)
        monkeypatch.setattr(SS.rc, "rr_ssa", no_roadrunner if replay else rr_ssa)
        spec = {
            "name": Path(xml).stem,
            "source": "synthetic",
            "sbml_path": xml,
            "exists": True,
            "t_end": T_END,
            "n_steps": 10,
            "effort": "low",
        }
        if record_to:
            spec["write_reference_archive"] = str(record_to)
        if replay:
            spec["reference_archive"] = str(replay)
        q = _Queue()
        SS._worker(
            spec,
            30,
            2000,
            SS.DEFAULT_MEAN_Z_TOL,
            5,
            SS.DEFAULT_MIN_MEAN_COUNT,
            SS.DEFAULT_SELF_Z_TOL,
            q,
        )
        return q.items[-1], horizons

    return run


def _verdict(row: dict) -> tuple:
    return (
        row["status"],
        row.get("partial_horizon"),
        row.get("extended_horizon"),
        row.get("n_compared"),
        row.get("max_mean_z"),
    )


@pytest.mark.parametrize("recorded_at", SPEEDS)
def test_a_replay_gives_the_recorded_verdict_at_any_speed(tmp_path, screen, recorded_at):
    xml, arch = _active(tmp_path), tmp_path / "arch"
    live, _ = screen(xml, recorded_at, record_to=arch)
    # The live run's horizon is the runner's: full under the cap, a tenth or a
    # hundredth of it past the cap.
    at = {0.06: None, 0.59: None, 0.61: T_END / 10, 1.2: T_END / 10, 12.0: T_END / 100}[
        recorded_at
    ]
    assert live.get("partial_horizon") == at
    assert live["status"] == ("pass" if at is None else "partial")
    assert live["n_compared"] > 0
    for speed in SPEEDS:
        row, horizons = screen(xml, speed, replay=arch)
        assert _verdict(row) == _verdict(live), (speed, row.get("error"))
        # bngsim runs the recorded horizon and no other.
        assert horizons == [T_END if at is None else at], speed


@pytest.mark.parametrize("speed", SPEEDS)
def test_a_replay_walks_the_recorded_extended_horizons_at_any_speed(tmp_path, screen, speed):
    xml, arch = _quiet(tmp_path), tmp_path / "arch"
    live, _ = screen(xml, 0.001, record_to=arch)
    assert (live["status"], live["extended_horizon"]) == ("extended", T_END * 10)
    row, horizons = screen(xml, speed, replay=arch)
    assert _verdict(row) == _verdict(live), row.get("error")
    assert horizons == [T_END, T_END * 10]


@pytest.mark.parametrize("speed", SPEEDS)
def test_a_model_recorded_too_quiet_stays_so_on_a_faster_runner(tmp_path, screen, speed):
    """The recorded run timed out at ten times the horizon, so the record stops at
    the full one, where nothing was above the floor."""
    xml, arch = _quiet(tmp_path), tmp_path / "arch"
    live, _ = screen(xml, 0.5, record_to=arch)
    assert (live["status"], live["n_compared"]) == ("pass", 0)
    row, horizons = screen(xml, speed, replay=arch)
    assert _verdict(row) == _verdict(live), row.get("error")
    assert horizons == [T_END]


def _change_recorded(arch: Path, name: str, horizon: float, change) -> None:
    path = SS._archive_file(arch, name)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    i = json.loads(bytes(arrays["meta"]).decode())["runs"][repr(horizon)]["index"]
    arrays[f"arr_{i}"] = change(arrays[f"arr_{i}"])
    np.savez_compressed(path, **arrays)


def test_a_recorded_partial_horizon_still_catches_a_divergence(tmp_path, screen):
    xml, arch = _active(tmp_path), tmp_path / "arch"
    live, _ = screen(xml, 1.2, record_to=arch)
    assert live["partial_pass"] is True
    _change_recorded(arch, "active", T_END / 10, lambda arr: arr * 1.5)
    row, _ = screen(xml, 0.06, replay=arch)
    assert (row["status"], row["partial_pass"]) == ("partial", False)
    assert row["z_failures"]


def test_ensembles_that_disagree_where_the_record_ends_are_not_called_quiet(tmp_path, screen):
    """A live run goes on to the next horizon when the two engines disagree over an
    extended one. The record ends at the horizon where they agreed, so a bngsim
    that no longer agrees there cannot be judged, and the row must not read as a
    pass with nothing compared."""
    xml, arch = _quiet(tmp_path), tmp_path / "arch"
    screen(xml, 0.001, record_to=arch)
    _change_recorded(arch, "quiet", T_END * 10, lambda arr: arr + 20.0)
    row, horizons = screen(xml, 0.001, replay=arch)
    assert row["status"] == "archive_unreplayable"
    assert "t=0→200" in row["error"]
    assert horizons == [T_END, T_END * 10]


def test_a_bngsim_that_fails_over_a_recorded_longer_horizon_is_an_error(tmp_path, screen):
    """It ran that horizon when it was recorded, so the row must not go back to a
    pass with nothing compared, which the nightly would list as an improvement."""
    xml, arch = _quiet(tmp_path), tmp_path / "arch"
    screen(xml, 0.001, record_to=arch)
    row, _ = screen(xml, 0.001, replay=arch, fails_over=T_END * 10)
    assert row["status"] == "error"
    assert row["error"].startswith("bngsim: SimulationError: ")
    assert SA.case_to_job_result(row).outcome == "EXCEPTION"
    # A live run tries the longer horizon only to compare more, as before.
    row, _ = screen(xml, 0.001, fails_over=T_END * 10)
    assert (row["status"], row["n_compared"]) == ("pass", 0)


def test_a_live_run_still_caps_each_replicate(tmp_path, screen):
    """Control: only a replay takes the horizon from the record."""
    xml = _active(tmp_path)
    fast, _ = screen(xml, 0.59)
    slow, horizons = screen(xml, 0.61)
    assert (fast["status"], slow["status"]) == ("pass", "partial")
    assert horizons == [T_END, T_END, T_END / 10]
