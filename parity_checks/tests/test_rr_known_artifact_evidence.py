"""The evidence behind rr_parity dispositions that used to cite notes never in this
repository, or quoted an oracle no test ran.

Six KNOWN_ARTIFACT entries, from a 2026-05-29 triage, scored their DIFF rows as
PASS on the strength of a ledger and notes under a directory that never existed
here. A PASS counts as validated, so each claim is re-derived from evidence that
runs from this repository, with an oracle that is neither bngsim nor RoadRunner's
default run:

* BIOMD0000000879 and MODEL7908934508 stay KNOWN_ARTIFACT. Each has narrow
  piecewise-in-time pulses that RoadRunner's default run steps over. RoadRunner
  run so that it cannot, at two settings that agree, is the reference: for
  MODEL7908934508 a bounded step, and for 879 a fine output grid, since a bounded
  step stalls there near some dose onsets. bngsim passes against the reference,
  and RoadRunner's own run does not.
* BIOMD0000000373, 376 and 682, long-horizon oscillators, and MODEL2310250001,
  whose isotopologue split has no unique solution once a pool's total crosses 0,
  move to NO_GROUND_TRUTH (non-scoring). For 373, 682 and the split, neither
  engine agrees with itself at any tolerance it accepts (to rtol 1e-15, or 1e-13
  for the split), so no answer over the job's horizon can be checked, and a PASS
  there checked nothing. 376's answer is known, but each engine comes near it only
  at rtol 1e-15, and both refuse 1e-16 (#2249). Since #1339 bngsim refuses MODEL2310250001's run where the glucose
  total crosses 0, and its entry names that refusal (``refused_as``).

Two more were added for #1632. BIOMD0000000627's KNOWN_ARTIFACT quoted RoadRunner
at a bounded step as its oracle (#482) without a test that ran it; it joins 879
and MODEL7908934508 below. BIOMD0000000375's TOL_OVERRIDES entry quoted the same
triage's ledger, and its claims had gone stale; the claims it makes now are
checked here.

``scipy_oracle.py`` reads none of these models (rate rules, an event, piecewise),
so it is not used. The model files are the gitignored rr_parity corpus, so those
tests skip where it is absent; the rest need neither the corpus nor an engine.
"""

from __future__ import annotations

import importlib.util
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from _core import differ, read_manifest

_RR = Path(__file__).resolve().parent.parent / "rr_parity"
_THIS = "test_rr_known_artifact_evidence.py"


def _load_rr_overrides():
    """rr_parity's overrides.py, by path: bng_parity has an ``overrides`` module too,
    and a bare import resolves to whichever directory reached ``sys.path`` first."""
    spec = importlib.util.spec_from_file_location("rr_parity_overrides_ka", _RR / "overrides.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ov = _load_rr_overrides()

# The KNOWN_ARTIFACT entries, and how the reference is run: RoadRunner
# at the suite's tolerance with its step bounded (``max_step``), or sampled on a fine
# output grid (``grid``, the spacing), which it must stop at; each setting is under
# half a pulse. ``probe`` is (species, t, the reference's value, RoadRunner's default
# value), each checked to 1%. ``max_em`` bounds bngsim's err/movement against either
# reference, and ``refs_em`` the two references' against each other.
PULSES = {
    "BIOMD0000000879:ode": {
        "how": "grid",
        "settings": (0.025, 0.01),
        "probe": ("N", 42.0, 5.11805e9, 1.1795e10),
        "max_em": 1e-6,
        "refs_em": 1e-6,
    },
    "MODEL7908934508:ode": {
        "how": "max_step",
        "settings": (0.05, 0.01),
        "probe": ("CaM4", 1.0, 6.049e-6, None),
        "max_em": 3e-3,
        "refs_em": 1e-3,
    },
    # A smooth ramp, not a pulse: f_CBF_dyn rises over t = 196..200, a second before
    # the stimulus switches on, and RoadRunner's own run steps over it.
    "BIOMD0000000627:ode": {
        "how": "max_step",
        "settings": (0.05, 0.01),
        "probe": ("species_24", 199.6, 1.9434505, 2.2084924),
        "max_em": 1e-5,
        "refs_em": 1e-5,
    },
}

# The four NO_GROUND_TRUTH entries. On 373 and 682 each engine is run at the two
# tightest tolerances it accepts on both: bngsim at rtol 1e-14 and 1e-15,
# RoadRunner at 1e-13 and 1e-14 (it fails 682 at 1e-15, and both refuse 1e-16).
# 376's runs at 1e-15 come near its solution (the next test but one), so both
# engines are run at 1e-13 and 1e-14 there. ``self_em``: the least err/movement each
# engine's two runs differ by. 376's measure 0.13 (bngsim) and 0.16 (RoadRunner), and
# 0.055 with rtol a few percent off. ``agree_rows``: the engines agree at the suite's
# tolerance over this many leading rows of the job's grid, where the trajectory is
# still pinned (about two thirds of the most that pass, for margin).
OSCILLATORS = {
    "BIOMD0000000373:ode": {"self_em": 0.5, "agree_rows": 12},
    "BIOMD0000000376:ode": {"self_em": 0.02, "agree_rows": 8},
    "BIOMD0000000682:ode": {"self_em": 0.5, "agree_rows": 300},
}
OSC_TIGHT = {
    "bngsim": ((1e-14, 1e-20), (1e-15, 1e-20)),
    "roadrunner": ((1e-13, 1e-20), (1e-14, 1e-20)),
}
# The one oscillator whose solution is known (#2249).
LATE = "BIOMD0000000376:ode"
SPLIT = "MODEL2310250001:ode"
# The gluconate isotopologues and the 6PG pair they feed: no unique solution once
# GNT_e_tot crosses 0. GAP and PYR, downstream of 6PG, move by up to 10% of their
# range and are left out of both lists.
UNSETTLED = ("GNT_e_0", "GNT_e_1", "_6PG_0", "_6PG_1")
DOWNSTREAM = ("GAP_0", "GAP_1", "PYR_0", "PYR_1")
SPLIT_TIGHT = ((1e-12, 1e-18), (1e-13, 1e-20))
# What bngsim refuses MODEL2310250001's run as, where the glucose total crosses 0,
# at every tolerance from the sweep's to the tightest.
SPLIT_REFUSALS = ((1e-6, 1e-9), (1e-9, 1e-12), *SPLIT_TIGHT)
# Where GLC_e_tot reaches 0: RoadRunner at rtol 1e-12, atol 1e-16, every 1e-4.
GLC_ZERO = 8.0986
# The TOL_OVERRIDES entry whose claims are checked here (#1632).
HELD = "BIOMD0000000375:ode"


# --------------------------------------------------------------------------- #
# The entries (no corpus needed)
# --------------------------------------------------------------------------- #
def test_no_entry_cites_a_note_that_is_not_in_this_repository():
    """The triage's notes lived under a dev/ directory this repository never had."""
    assert "dev/" not in (_RR / "overrides.py").read_text()


def test_the_entries_are_where_their_evidence_puts_them():
    assert set(PULSES) <= set(ov.KNOWN_ARTIFACT)
    assert HELD in ov.TOL_OVERRIDES
    assert set(ov.NO_GROUND_TRUTH) == {*OSCILLATORS, SPLIT}
    assert not set(ov.NO_GROUND_TRUTH) & set(ov.KNOWN_ARTIFACT)


@pytest.mark.parametrize("key", sorted({*PULSES, *OSCILLATORS, SPLIT, HELD}))
def test_each_reason_names_the_test_that_runs_its_evidence(key):
    entry = ov.KNOWN_ARTIFACT.get(key) or ov.NO_GROUND_TRUTH.get(key) or ov.TOL_OVERRIDES[key]
    assert f"parity_checks/tests/{_THIS}" in entry["reason"]


def test_a_key_in_two_reclassifiers_is_refused(monkeypatch):
    """One row, one disposition: bngsim checked and right, or no ground truth."""
    key = next(iter(PULSES))
    monkeypatch.setitem(ov.NO_GROUND_TRUTH, key, {"issue": None, "reason": "r"})
    with pytest.raises(ValueError, match="KNOWN_ARTIFACT and NO_GROUND_TRUTH"):
        ov.overrides_for(*key.split(":"))


# --------------------------------------------------------------------------- #
# Running the models
# --------------------------------------------------------------------------- #
@cache
def _jobs() -> dict:
    return {f"{j.model_id}:{j.method}": j for j in read_manifest(_RR / "ode_jobs.json")[1]}


def _model(key: str):
    job = _jobs()[key]
    path = _RR / job.model
    if not path.is_file():
        pytest.skip(f"rr_parity corpus model for {key} not present")
    for mod in ("bngsim", "roadrunner"):
        pytest.importorskip(mod)
    p = job.params
    return path.read_text(), float(p.get("initial_time", p["t_start"])), p


@cache
def _bngsim(key: str, rtol: float, atol: float):
    """bngsim as rr_run runs it."""
    import _rr_common as rc

    xml, t0, p = _model(key)
    return rc.bn_ode(xml, t0, p["t_end"], p["n_points"], rtol, atol)[:3]


@cache
def _roadrunner(key: str, rtol: float, atol: float):
    """RoadRunner as rr_run runs it."""
    import _rr_common as rc

    xml, t0, p = _model(key)
    return rc.rr_ode(xml, t0, p["t_end"], p["n_points"], rtol, atol, through_event_instants=True)[
        :3
    ]


def _suite(key: str, engine):
    import _rr_common as rc

    return engine(key, rc.DEFAULT_RTOL, rc.DEFAULT_ATOL)


@cache
def _reference(key: str, how: str, setting: float, rtol: float = 1e-9, atol: float = 1e-12):
    """RoadRunner, by default at the suite's tolerance, run so that it cannot step
    over a pulse: its step bounded by ``setting`` (``how="max_step"``), or sampled
    every ``setting`` (``how="grid"``) and thinned to the job's grid. Or run plainly
    with ``setting`` steps of budget (``how="steps"``), for a budget other than
    ``rr_ode``'s. Rows on the job's grid, with the selections
    ``rr_ode`` makes: boundary species as concentrations, and any the default
    selection drops appended."""
    import _rr_common as rc

    xml, t0, p = _model(key)  # skips first where RoadRunner or the corpus model is absent
    import roadrunner

    rc.set_rr_quiet()
    r = roadrunner.RoadRunner(xml)
    r.integrator = "cvode"
    r.integrator.relative_tolerance = rtol
    r.integrator.absolute_tolerance = atol
    r.integrator.maximum_num_steps = int(setting) if how == "steps" else 1_000_000
    boundary = list(r.model.getBoundarySpeciesIds())
    sel = [f"[{x}]" if x in boundary else x for x in r.timeCourseSelections]
    present = {x[1:-1] if x.startswith("[") else x for x in sel}
    sel.extend(f"[{x}]" for x in boundary if x not in present)
    assert sel[0] == "time"
    r.timeCourseSelections = sel
    grid = np.linspace(t0, p["t_end"], p["n_points"])
    if how in ("max_step", "steps"):
        if how == "max_step":
            r.integrator.maximum_time_step = setting
        out = np.asarray(r.simulate(t0, p["t_end"], p["n_points"]))
    else:
        every = round((grid[1] - grid[0]) / setting)
        out = np.asarray(r.simulate(t0, p["t_end"], (p["n_points"] - 1) * every + 1))[::every]
    np.testing.assert_allclose(out[:, 0], grid, rtol=0, atol=1e-9)
    names = [c[1:-1] if c.startswith("[") else c for c in sel[1:]]
    return out[:, 0], out[:, 1:], names


def _compare(a, b, *, columns=None, rows=None) -> tuple[str, float]:
    """The suite's verdict of ``a`` against ``b`` (``pass`` / ``diff``) and its
    err/movement, over all common columns and rows unless narrowed. Over all of
    them it is rr_run's own ``_compare_ode``."""
    import _rr_common as rc
    import rr_run

    ai, bi, common = rc.align_common(a[2], b[2])
    if columns is not None:
        keep = [k for k, n in enumerate(common) if n in columns]
        ai, bi = [ai[k] for k in keep], [bi[k] for k in keep]
    sl = slice(None) if rows is None else slice(0, rows)
    v = differ.deterministic_verdict(a[1][sl, ai], b[1][sl, bi], atol=rc.DEFAULT_ATOL)
    status = "pass" if v["passed"] else "diff"
    if columns is None and rows is None:
        assert rr_run._compare_ode(a, b, atol=rc.DEFAULT_ATOL)[0] == status
    return status, v["max_err_over_movement"]


def _at(run, name: str, t: float) -> float:
    return float(run[1][int(np.argmin(np.abs(run[0] - t))), run[2].index(name)])


def _worst_over_scale(a, b) -> dict[str, float]:
    """Each common column's largest |a - b|, over b's range (or a millionth of its
    peak, for a column that holds still)."""
    import _rr_common as rc

    ai, bi, common = rc.align_common(a[2], b[2])
    x, y = a[1][:, ai], b[1][:, bi]
    scale = np.maximum(np.ptp(y, axis=0), 1e-6 * np.abs(y).max(axis=0))
    return dict(zip(common, (np.abs(x - y).max(axis=0) / scale).tolist(), strict=True))


# --------------------------------------------------------------------------- #
# KNOWN_ARTIFACT: RoadRunner steps over narrow pulses, bngsim resolves them
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", sorted(PULSES))
def test_two_settings_give_one_reference(key):
    """RoadRunner at two step bounds, or two output grids, agree: the reference
    converged."""
    spec = PULSES[key]
    coarse, fine = (_reference(key, spec["how"], h) for h in spec["settings"])
    status, em = _compare(coarse, fine)
    assert status == "pass" and em <= spec["refs_em"], em
    name, t, value, _ = spec["probe"]
    assert _at(fine, name, t) == pytest.approx(value, rel=1e-2)


@pytest.mark.parametrize("key", sorted(PULSES))
def test_bngsim_passes_against_the_reference(key):
    """bngsim, run as rr_run runs it, passes against both references."""
    spec = PULSES[key]
    bn = _suite(key, _bngsim)
    for h in spec["settings"]:
        status, em = _compare(bn, _reference(key, spec["how"], h))
        assert status == "pass" and em <= spec["max_em"], (h, em)
    name, t, value, _ = spec["probe"]
    assert _at(bn, name, t) == pytest.approx(value, rel=1e-2)


@pytest.mark.parametrize("key", sorted(PULSES))
def test_roadrunner_on_its_own_steps_over_the_pulses(key):
    """RoadRunner as rr_run runs it fails against the reference, and so the row is
    a DIFF that the entry reclassifies: the outlier is RoadRunner's own run."""
    spec = PULSES[key]
    rr = _suite(key, _roadrunner)
    assert _compare(rr, _reference(key, spec["how"], spec["settings"][1]))[0] == "diff"
    assert _compare(_suite(key, _bngsim), rr)[0] == "diff"
    name, t, value, own = spec["probe"]
    if own is None:  # it misses the pulse outright: off by orders of magnitude
        assert abs(_at(rr, name, t)) < 1e-3 * value
    else:
        assert _at(rr, name, t) == pytest.approx(own, rel=1e-2)


# --------------------------------------------------------------------------- #
# NO_GROUND_TRUTH: no tolerance pins the trajectory over the job's horizon
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("engine", ["bngsim", "roadrunner"])
@pytest.mark.parametrize("key", sorted(OSCILLATORS))
def test_neither_engine_agrees_with_itself_at_the_tightest_tolerances(key, engine):
    """At the two tightest tolerances it accepts, an engine's two runs DIFF: the
    phase out to t_end is not pinned by any tolerance a double can hold. On 376, at
    the two before its last, where it comes near the solution (the next test but
    one)."""
    run = _bngsim if engine == "bngsim" else _roadrunner
    tight = OSC_TIGHT["roadrunner" if key == LATE else engine]
    status, em = _compare(*(run(key, *tol) for tol in tight))
    assert status == "diff" and em >= OSCILLATORS[key]["self_em"], em


@pytest.mark.parametrize("key", sorted(OSCILLATORS))
def test_the_oscillators_agree_where_the_trajectory_is_pinned(key):
    """At the suite's tolerance the engines agree over the leading rows; over the
    whole horizon the row is a DIFF."""
    bn, rr = _suite(key, _bngsim), _suite(key, _roadrunner)
    assert _compare(bn, rr)[0] == "diff"
    assert _compare(bn, rr, rows=OSCILLATORS[key]["agree_rows"])[0] == "pass"


@cache
def _dop853(key: str, rtol: float):
    """scipy's DOP853, an explicit Runge-Kutta method, on bngsim's right-hand side,
    restarted at each output row so that no value is interpolated."""
    integrate = pytest.importorskip("scipy.integrate")
    _, t0, p = _model(key)
    import bngsim

    model = bngsim.Model.from_sbml(str(_RR / _jobs()[key].model))
    grid = np.linspace(t0, p["t_end"], p["n_points"])
    rows = [np.asarray(model.get_state(), dtype=float)]
    for a, b in zip(grid, grid[1:], strict=False):
        r = integrate.solve_ivp(
            lambda t, y: np.asarray(model.rhs(y, t)),
            (a, b),
            rows[-1],
            method="DOP853",
            rtol=rtol,
            atol=1e-20,
            t_eval=[b],
        )
        assert r.success, r.message
        rows.append(r.y[:, -1])
    return grid, np.array(rows), list(model.species_names)


def test_376s_solution_is_neared_only_at_the_last_tolerance():
    """DOP853 at two tolerances gives one answer. Each engine comes near it at rtol
    1e-15, which is the last it accepts, and at the suite's tolerance is a DIFF, so
    there the row compares two wrong runs. RoadRunner evaluates its own right-hand
    side, so the answer is not bngsim's alone.

    At 1e-15 the bound is not the verdict's 0.01: a few percent of rtol moves either
    engine between 0.0007 and 0.0092, so another compiler could."""
    status, em = _compare(_dop853(LATE, 1e-13), _dop853(LATE, 2.5e-14))
    assert status == "pass" and em <= 3e-3, em  # measured 7.6e-4
    answer = _dop853(LATE, 2.5e-14)
    for run in (_bngsim, _roadrunner):  # measured 0.0011 and 0.0019
        em = _compare(run(LATE, 1e-15, 1e-20), answer)[1]
        assert em <= 0.03, (run.__name__, em)
        status, em = _compare(_suite(LATE, run), answer)
        assert status == "diff" and em >= 0.3, (run.__name__, em)
        with pytest.raises(Exception, match="CV_TOO_MUCH_ACC"):
            run(LATE, 1e-16, 1e-20)


def test_the_isotopic_rate_law_is_singular_where_a_total_crosses_zero():
    """Every rate is isotopic_irreversible(v, S, Stot) = v*S/Stot. Each glucose
    isotopologue is taken up at its share of the total, so its share holds and it
    reaches 0 with the total, where each rate is 0/0; past that any constant split
    solves the model. The glucose and gluconate totals pass through 0 between t = 8
    and 9 in RoadRunner, which runs on."""
    libsbml = pytest.importorskip("libsbml")
    xml, _, _ = _model(SPLIT)
    model = libsbml.readSBMLFromString(xml).getModel()
    (fd,) = [
        f for f in model.getListOfFunctionDefinitions() if f.getId() == "isotopic_irreversible"
    ]
    assert libsbml.formulaToL3String(fd.getMath()) == "lambda(v, S, Stot, v * S / Stot)"
    rules = {
        r.getVariable(): libsbml.formulaToL3String(r.getMath()) for r in model.getListOfRules()
    }
    assert rules["GLC_e_tot"] == "GLC_e_0 + GLC_e_1"
    for i in ("0", "1"):
        assert rules[f"GLC_e_{i}"] == f"-X * r1_{i}_PTS"
        law = model.getReaction(f"r1_{i}_PTS").getKineticLaw().getMath()
        assert libsbml.formulaToL3String(law) == (
            f"isotopic_irreversible(_v1_PTS, GLC_e_{i}, GLC_e_tot)"
        )
    rr = _suite(SPLIT, _roadrunner)
    for total in ("GLC_e_tot", "GNT_e_tot"):
        assert _at(rr, total, 8.0) > 0 > _at(rr, total, 9.0), total
    assert -5.0e17 < _at(rr, "GLC_e_tot", 100.0) < -4.8e17
    assert -7.5e32 < _at(rr, "GNT_e_tot", 100.0) < -7.2e32


@pytest.mark.parametrize("rtol,atol", SPLIT_REFUSALS)
def test_bngsim_refuses_the_run_where_glucose_runs_out(rtol, atol):
    """bngsim refuses the run as solver.pole_crossed on the step across the zero of
    GLC_e_tot, at every tolerance (#1339): its state is a little off the 0/0 point,
    so the rate grows without bound on the step. The entry names that refusal, so
    the row is non-scoring like the rest of the entry."""
    import re

    _model(SPLIT)  # skips first where the corpus model or an engine is absent
    from bngsim import SimulationError

    with pytest.raises(SimulationError) as info:
        _bngsim(SPLIT, rtol, atol)
    assert info.value.code == ov.NO_GROUND_TRUTH[SPLIT]["refused_as"] == "solver.pole_crossed"
    text = str(info.value)
    assert "The denominator of _v1_PTS*GLC_e_0/GLC_e_tot in 'r1_0_PTS'" in text
    start, end = map(float, re.search(r"between t=(\S+) and t=(\S+) \(", text).groups())
    assert start < GLC_ZERO < end < 8.19, (start, end)
    assert float(re.search(r"refused at t=(\S+):", text).group(1)) == end


def test_the_isotopologue_split_converges_at_no_tolerance():
    """In RoadRunner, which runs on past the zero, at rtol 1e-12 and again at 1e-13
    the gluconate split and the 6PG split it feeds move by more than a tenth of
    their range, while every column agrees through t = 8 and the 17 columns outside
    the split agree to 1e-4 of theirs."""
    a, b = (_roadrunner(SPLIT, *tol) for tol in SPLIT_TIGHT)
    worst = _worst_over_scale(a, b)
    for name in UNSETTLED:
        assert worst[name] > 0.1, (name, worst[name])
    settled = {n: w for n, w in worst.items() if n not in UNSETTLED + DOWNSTREAM}
    assert len(settled) == 17 and max(settled.values()) < 1e-4, settled
    rows_to_8 = int(np.searchsorted(a[0], 8.0)) + 1
    assert _compare(a, b, rows=rows_to_8)[0] == "pass"


def test_the_engines_agree_through_t_8():
    """Up to where the solution stops being unique, bngsim and RoadRunner pass
    against each other on every column at the suite's tolerance: bngsim run to
    t = 8 on the job's grid, against RoadRunner's rows to t = 8."""
    import _rr_common as rc

    xml, t0, p = _model(SPLIT)
    rr = _suite(SPLIT, _roadrunner)
    rows_to_8 = int(np.searchsorted(rr[0], 8.0)) + 1
    bn = rc.bn_ode(xml, t0, 8.0, rows_to_8, rc.DEFAULT_RTOL, rc.DEFAULT_ATOL)[:3]
    np.testing.assert_allclose(bn[0], rr[0][:rows_to_8], rtol=0, atol=1e-12)
    assert len(rc.align_common(bn[2], rr[2])[2]) == len(rr[2])
    assert _compare(bn, rr, rows=rows_to_8)[0] == "pass"


# --------------------------------------------------------------------------- #
# TOL_OVERRIDES: BIOMD0000000375, scored at a tolerance where both engines converge
# --------------------------------------------------------------------------- #
def test_neither_engine_has_converged_at_the_sweep_tolerance():
    """At rtol 1e-9, atol 1e-12, bngsim's run is a DIFF against its own at 1e-12, and
    against RoadRunner's: that comparison would check two unconverged runs. (How far
    each engine is off swings from 1% to 17% with the exact tolerance, with the same
    mean in both, so no one tolerance's figure is pinned here.)"""
    import _rr_common as rc

    tight = _bngsim(HELD, 1e-12, 1e-18)
    bn, rr = _suite(HELD, _bngsim), _suite(HELD, _roadrunner)
    assert _compare(bn, tight)[0] == "diff"
    assert _compare(bn, rr)[0] == "diff"
    assert (rc.DEFAULT_RTOL, rc.DEFAULT_ATOL) == (1e-9, 1e-12)


def test_bngsim_converges_at_the_overrides_tolerance():
    """bngsim at the override's 1e-11/1e-16 passes against its own run at 1e-12."""
    entry = ov.TOL_OVERRIDES[HELD]
    tight = _bngsim(HELD, 1e-12, 1e-18)
    assert _compare(_bngsim(HELD, entry["rtol"], entry["atol"]), tight)[0] == "pass"


def test_roadrunner_completes_and_agrees_at_the_overrides_tolerance():
    """At the override's tolerance RoadRunner as rr_run runs it completes and passes
    against bngsim at the same tolerance and at 1e-12, so the row is a PASS. That
    takes rr_ode's step budget: with RoadRunner's default of 20000 it raised, which
    left the row REFERENCE_FAILED until rr_ode raised the budget."""
    entry = ov.TOL_OVERRIDES[HELD]
    rr = _roadrunner(HELD, entry["rtol"], entry["atol"])
    assert _compare(_bngsim(HELD, entry["rtol"], entry["atol"]), rr)[0] == "pass"
    assert _compare(rr, _bngsim(HELD, 1e-12, 1e-18))[0] == "pass"
