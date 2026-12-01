"""``Result.check()`` (issue #1707): a run made again with one setting changed.

The README tells a user to confirm a result at a tighter tolerance or with a
second engine. ``check()`` makes that one call. These tests hold each verdict
to the rule it claims (the developer-side differential harness's, imported
from the same place), with real reruns where bngsim's own paths give the case
(a loose tolerance moves the answer) and with an injected disagreement where
they do not (bngsim's paths agree on every bundled example, so a ``diff`` from
the Jacobian or the grid has to be made to be seen).
"""

from __future__ import annotations

import copy
import json
import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import bngsim
import numpy as np
import pytest
from bngsim import Result, Simulator, UsageError, _check, examples

KEYS = [
    "check_version",
    "ok",
    "independent",
    "required",
    "required_not_passed",
    "method",
    "stochastic",
    "n_runs",
    "rtol",
    "atol",
    "drift",
    "bound",
    "converged",
    "n_not_resolved",
    "not_resolved",
    "n_between",
    "checks",
    "n_pass",
    "n_diff",
    "n_info",
    "next",
]
CHECK_KEYS = ["name", "status", "value", "worst_column", "changed", "note"]


def _run(name: str = "chain", fmt: str = "sbml", **kw) -> Result:
    opts = {"t_span": (0, 20), "n_points": 21, **kw}
    return Simulator(examples.load(name, format=fmt), method="ode").run(**opts)


def _by_name(report: dict) -> dict[str, dict]:
    return {c["name"]: c for c in report["checks"]}


def _perturbing(monkeypatch, when, factor):
    """Make Result.rerun scale the species of a rerun whose changes satisfy
    *when* by *factor*: a path that disagrees, made to order."""
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if when(changes):
            out = copy.copy(out)
            out._species = np.asarray(out._species, dtype=float) * factor
        return out

    monkeypatch.setattr(Result, "rerun", rerun)


# ─── The report's shape ──────────────────────────────────────────────────────


def test_the_default_report_has_its_keys_and_is_strict_json():
    r = _run()
    rep = r.check()
    assert list(rep)[: len(KEYS) - 3] == KEYS[:-3] and list(rep)[-3:] == KEYS[-3:]
    assert [c["name"] for c in rep["checks"]] == ["tolerance", "grid"]
    for c in rep["checks"]:
        assert list(c)[: len(CHECK_KEYS)] == CHECK_KEYS
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep
    assert rep["ok"] is True and rep["n_pass"] == 2 and rep["n_diff"] == 0
    assert (rep["rtol"], rep["atol"], rep["method"]) == (1e-8, 1e-8, "ode")
    text = str(rep)
    assert text == rep.text() and text.startswith("OK: 2 passed, 0 moved the answer")
    assert len(text.splitlines()) == 1 + 2 + 1


def test_all_runs_every_deterministic_check_in_order():
    rep = _run().check("all")
    assert [c["name"] for c in rep["checks"]] == list(_check.DETERMINISTIC)
    statuses = _by_name(rep)
    for name in ("tolerance", "grid", "jacobian"):
        assert statuses[name]["status"] == "pass", statuses[name]
    assert statuses["jacobian"]["changed"] == {"jacobian": "fd"}
    assert statuses["grid"]["changed"] == {"n_points": 161}


def test_a_check_named_runs_alone_and_unknown_names_are_refused():
    r = _run()
    assert [c["name"] for c in r.check("jacobian")["checks"]] == ["jacobian"]
    assert [c["name"] for c in r.check(["grid", "tolerance"])["checks"]] == ["tolerance", "grid"]
    with pytest.raises(UsageError, match="does not know 'tighter'"):
        r.check(["tighter"])
    for bad in ({"budget": 0}, {"budget": -1.0}, {"replicates": 1}, {"replicates": True}):
        with pytest.raises(UsageError):
            r.check(**bad)


def test_a_stack_is_refused():
    sim = Simulator(examples.load("decay"), method="ode")
    stack = sim.run_batch(t_span=(0, 1), n_points=3, params=[{"k": 1.0}, {"k": 2.0}], squeeze=True)
    with pytest.raises(UsageError, match="stack") as e:
        stack.check()
    # It says what the rows differ in, and what to do (issue #2017).
    assert "run.parameters.k" in str(e.value) and "Check each row" in str(e.value)
    assert e.value.details["rows_differ"] == stack.record["rows_differ"]


def test_a_stack_of_stochastic_runs_that_are_not_replicates_is_refused():
    # Rows at different parameters, or from different starts, are no draws of
    # one run, so their mean has no standard error to report.
    ssa = Simulator(examples.load("birth_death"), method="ssa")
    kdeg = [{"kdeg": 0.1}, {"kdeg": 0.2}]
    scan = ssa.run_batch(t_span=(0, 1), n_points=3, params=kdeg, seed=1, squeeze=True)
    with pytest.raises(UsageError, match="run.parameters.kdeg"):
        scan.check()
    first = ssa.run(t_span=(0, 1), n_points=3, seed=1)
    with pytest.warns(bngsim.LiveStartWarning):
        second = ssa.run(t_span=(0, 1), n_points=3, seed=2)
    with pytest.raises(UsageError, match="run.start"):
        Result.squeeze([first, second]).check()
    with pytest.raises(UsageError, match="seed"):
        Result.squeeze([first, first]).check()  # one draw twice
    ode = Simulator(examples.load("decay"), method="ode")
    alike = Result.squeeze([ode.run(t_span=(0, 1), n_points=3, start="initial") for _ in "ab"])
    with pytest.raises(UsageError, match="deterministic method ode"):
        alike.check()
    t = np.linspace(0, 1, 3)
    block = np.ones((2, 3, 1))
    bare = Result(_time=t, _species=block, _observables=block)
    with pytest.raises(UsageError, match="record"):
        bare.check()
    bare._record_frozen = {"run": {"method": "ssa", "seed": None}}  # an older file's
    with pytest.raises(UsageError, match="does not say how its rows were run"):
        bare.check()


# ─── A stack of replicates (issue #2017) ─────────────────────────────────────


def test_rows_from_one_start_written_two_ways_are_replicates():
    # The start is the start_state and its digest; whether set_concentration
    # or set_state wrote it is concentrations_set, which may differ between
    # draws of one run (issue #2014).
    rows = []
    for how in ("set_concentration", "set_state"):
        model = examples.load("birth_death")
        name = model.species_names[0]
        if how == "set_concentration":
            model.set_concentration(name, 40.0)
        else:
            state = model.get_state().copy()
            state[0] = 40.0
            model.set_state(state)
        sim = Simulator(model, method="ssa")
        rows.append(sim.run(t_span=(0, 1), n_points=3, seed=11 + len(rows)))
    assert [r.record["run"]["concentrations_set"] for r in rows] == [{name: 40.0}, None]
    stack = Result.squeeze(rows)
    assert "run.concentrations_set" in stack.record["rows_differ"]
    assert [c["name"] for c in stack.check()["checks"]] == ["replicates"]


def _replicates(n: int = 20, t_end: float = 10.0, seed: int = 1) -> Result:
    sim = Simulator(examples.load("birth_death"), method="ssa")
    return sim.run_replicates(n, t_span=(0, t_end), n_points=11, seed=seed, squeeze=True)


def test_a_replicate_stack_gives_each_mean_and_its_standard_error_at_each_time():
    stack = _replicates()
    rep = stack.check()
    assert list(rep)[: len(KEYS) - 3] == KEYS[:-3] and list(rep)[-3:] == KEYS[-3:]
    assert rep["n_runs"] == 20 and rep["stochastic"] is True and rep["method"] == "ssa"
    (c,) = rep["checks"]
    assert c["name"] == "replicates" and c["status"] == "info"
    assert list(c)[: len(CHECK_KEYS)] == CHECK_KEYS
    assert c["n_replicates"] == 20 and c["changed"] == {}
    assert c["time"] == [float(x) for x in stack.time]
    (col,) = c["columns"]
    assert col["name"] == "A"
    a = np.asarray(stack.observables)[:, :, 0]
    sd = a.std(axis=0, ddof=1)
    assert col["mean"] == pytest.approx(a.mean(axis=0), rel=1e-12)
    assert col["se"] == pytest.approx(sd / math.sqrt(20), rel=1e-12)
    assert col["n"] == [20] * 11
    assert (col["mean_last"], col["se_last"], col["n_last"]) == (
        col["mean"][-1],
        col["se"][-1],
        20,
    )
    assert col["sd_last"] == pytest.approx(sd[-1], rel=1e-12)
    assert col["se_last"] == pytest.approx(23.01, abs=0.01)  # the issue's number
    assert col["relative_se_last"] == pytest.approx(col["se_last"] / col["mean_last"])
    assert c["value"] == pytest.approx(col["relative_se_last"]) and c["worst_column"] == "A"
    # The means are the closed form's, within their standard errors.
    exact = examples.exact("birth_death", stack.time)["A"]
    z = (np.array(col["mean"][1:]) - exact[1:]) / np.array(col["se"][1:])
    assert np.all(np.abs(z) < 5), z
    # It judges nothing, so the report is not ok, and says what to report.
    assert rep["ok"] is False and rep["n_info"] == 1 and rep["n_pass"] == 0
    assert "standard error" in rep["next"] and "20 replicates" in rep["next"]
    assert "under 1%" in rep["next"]
    head = str(rep).splitlines()[0]
    assert head.startswith("NOT OK: 0 passed") and "1 judged nothing" in head, head
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


def test_next_says_how_many_replicates_bring_the_largest_relative_error_under_one_percent():
    stack = _replicates(n=12, t_end=0.05)  # about 50 molecules: a noisy mean
    rep = stack.check()
    (c,) = rep["checks"]
    (col,) = c["columns"]
    rel = col["relative_se_last"]
    assert rel > _check.RELATIVE_SE_TARGET == 0.01
    need = math.ceil(12 * (rel / 0.01) ** 2)
    assert f"about {need} replicates" in rep["next"], rep["next"]
    assert "A" in rep["next"]


def test_a_column_whose_mean_is_zero_has_no_relative_error():
    stack = _replicates(n=4, t_end=1.0)
    obs = np.array(stack.observables, dtype=float)
    stack._observables = np.concatenate([obs, np.zeros_like(obs), -obs], axis=2)
    stack._observable_names = ["A", "Z", "minus_A"]
    (c,) = stack.check()["checks"]
    a, z, minus = c["columns"]
    assert z["name"] == "Z" and z["mean_last"] == 0.0 and z["se_last"] == 0.0
    assert z["relative_se_last"] is None
    # A negative mean's relative error is over its size.
    assert minus["mean_last"] == -a["mean_last"] and minus["se_last"] == a["se_last"]
    assert minus["relative_se_last"] == a["relative_se_last"] > 0
    assert c["worst_column"] == "A"


def test_a_replicate_stack_with_no_columns_says_so():
    stack = _replicates(n=3, t_end=1.0)
    empty = np.zeros(np.asarray(stack.observables).shape[:2] + (0,))
    stack._observables, stack._observable_names = empty, []
    stack._species, stack._species_names = empty.copy(), []
    rep = stack.check()
    (c,) = rep["checks"]
    assert c["columns"] == [] and c["value"] is None
    assert "no observable or species column" in rep["next"]


def test_a_replicate_stack_takes_no_replicates_and_no_deterministic_check():
    stack = _replicates(n=3, t_end=1.0)
    with pytest.raises(UsageError, match="over its own rows"):
        stack.check(replicates=5)
    rep = stack.check("all")
    assert [c["name"] for c in rep["checks"]] == ["replicates"]
    (c,) = stack.check("tolerance")["checks"]
    assert c["status"] == "unsupported" and "stochastic" in c["note"]
    rep = stack.check(require=["second_engine"])
    assert rep["ok"] is False and rep["required_not_passed"] == ["second_engine"]
    assert "second_engine was required and did not pass" in rep["next"]
    with pytest.raises(UsageError, match="cannot take 'replicates'"):
        stack.check(require=["replicates"])


def test_a_point_with_one_finite_replicate_has_no_standard_error_and_says_so():
    stack = _replicates(n=3, t_end=1.0)
    obs = np.array(stack.observables, dtype=float)
    obs[1:, 5:, 0] = np.nan
    stack._observables = obs
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "degrees of freedom" warning
        rep = stack.check()
    (c,) = rep["checks"]
    (col,) = c["columns"]
    assert col["n"] == [3] * 5 + [1] * 6
    assert col["se"][5:] == [None] * 6 and None not in col["se"][:5]
    assert col["mean"][5:] == [float(x) for x in obs[0, 5:, 0]]
    assert col["sd_last"] is None and col["se_last"] is None and col["n_last"] == 1
    assert c["value"] is None and c["worst_column"] is None
    assert "two or more" in rep["next"]
    json.dumps(rep, allow_nan=False)
    # One replicate is one run, not a stack: its check reruns it at other seeds.
    one = _replicates(n=1, t_end=1.0)
    (c,) = one.check()["checks"]
    assert c["n_replicates"] == 10 and "z" in c["columns"][0]


def test_a_stack_that_counts_a_draw_twice_is_refused():
    def ensemble():
        sim = Simulator(examples.load("birth_death"), method="ssa")
        return sim.run_replicates(20, t_span=(0, 10), n_points=3, seed=1)

    with pytest.raises(UsageError, match="20 of its 40 rows repeat another row's seed"):
        Result.squeeze(ensemble() + ensemble()).check()


def test_reruns_at_other_seeds_are_checked_as_replicates():
    sim = Simulator(examples.load("birth_death"), method="ssa")
    r = sim.run(t_span=(0, 1), n_points=11, seed=1)
    stack = Result.squeeze([r] + [r.rerun(seed=k) for k in range(2, 6)])
    (c,) = stack.check()["checks"]
    assert c["status"] == "info" and c["n_replicates"] == 5
    a = np.asarray(stack.observables)[:, :, 0]
    assert c["columns"][0]["se"][1:] == pytest.approx(
        list(a.std(axis=0, ddof=1)[1:] / math.sqrt(5)), rel=1e-12
    )


def test_next_says_how_many_replicates_a_standard_error_rests_on():
    rep = _replicates(n=2, t_end=1.0).check()
    assert "over 2 replicates" in rep["next"]
    # 1/sqrt(2(n - 1)): from two replicates a standard error is good to 71%.
    assert "uncertain by about 71% of itself" in rep["next"], rep["next"]
    rep = _replicates(n=20).check()
    assert "over 20 replicates" in rep["next"] and "about 16% of itself" in rep["next"]


def test_the_count_needed_is_over_the_worst_columns_finite_replicates():
    stack = _replicates(n=12, t_end=0.05)
    obs = np.array(stack.observables, dtype=float)
    obs[:3, -1, 0] = np.nan  # A's last value is finite in 9 of the 12
    stack._observables = obs
    (c,) = stack.check()["checks"]
    (col,) = c["columns"]
    assert col["n_last"] == 9
    ok = obs[3:, -1, 0]
    assert col["se_last"] == pytest.approx(ok.std(ddof=1) / 3.0, rel=1e-12)
    need = math.ceil(9 * (col["relative_se_last"] / 0.01) ** 2)
    assert f"about {need} replicates" in stack.check()["next"]


def test_a_standard_error_that_overflows_is_none_and_said_so():
    stack = _replicates(n=4, t_end=1.0)
    obs = np.array(stack.observables, dtype=float)
    obs[:, -1, 0] = [1e200, 3e200, 1e200, 0.0]
    stack._observables = obs
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no overflow warning
        rep = stack.check()
    (col,) = rep["checks"][0]["columns"]
    assert col["se_last"] is None and col["n_last"] == 4
    assert "no standard error is a finite share of its mean" in rep["next"], rep["next"]


def test_a_replicate_stack_is_checked_from_a_file(tmp_path):
    pytest.importorskip("h5py")
    stack = _replicates(n=5, t_end=1.0)
    stack.save(tmp_path / "reps.h5")
    back = Result.load(tmp_path / "reps.h5")
    (c,) = back.check()["checks"]
    assert c["status"] == "info" and c["n_replicates"] == 5
    assert c["columns"] == stack.check()["checks"][0]["columns"]


def test_one_runs_report_has_no_n_runs_and_points_to_the_replicates():
    r = Simulator(examples.load("birth_death"), method="ssa").run(
        t_span=(0, 1), n_points=3, seed=1
    )
    rep = r.check()
    assert rep["n_runs"] is None
    assert "squeeze=True" in rep["next"]
    assert _run().check()["n_runs"] is None


def test_a_result_with_no_record_has_nothing_to_check():
    t = np.linspace(0, 1, 3)
    r = Result(_time=t, _species=np.ones((3, 1)), _observables=np.ones((3, 1)))
    rep = r.check()
    assert rep["ok"] is False
    assert {c["status"] for c in rep["checks"]} == {"unsupported"}
    assert "No check could run" in rep["next"]


def test_differences_moves_and_allowance():
    ref = np.array([[0.0, 100.0], [50.0, 10.0]])
    d, peak = _check.differences(ref, ref)
    assert d.tolist() == [0.0, 0.0] and peak.tolist() == [50.0, 100.0]
    x = ref + np.array([[0.0, 2.0], [1.0, 0.0]])
    d, peak = _check.differences(x, ref)
    assert d.tolist() == [1.0, 2.0]
    # Each column over its own peak, past its own atol.
    assert _check.moves(d, peak, np.array([0.0, 0.0])).tolist() == [1.0 / 50, 2.0 / 100]
    assert _check.moves(d, peak, np.array([0.5, 2.0])).tolist() == [0.5 / 50, 0.0]
    # A column within its atol has nothing that counts.
    assert _check.moves(np.array([1.0]), np.array([1e-9]), np.array([1e-8])).tolist() == [0.0]
    # Another shape, or a NaN on one side only, is inf.
    assert np.isinf(_check.differences(x[:1], ref)[0]).all()
    y = ref.copy()
    y[0, 0] = np.nan
    assert _check.differences(y, ref)[0].tolist()[0] == math.inf
    assert _check.differences(y, ref)[0].tolist()[1] == 0.0
    # The allowance: 1e3·(atol + rtol·peak), at most 1% of the peak (or atol),
    # or ten times the column's own move.
    peak = np.array([100.0, 100.0, 0.0])
    atol = np.array([1e-8, 1e-2, 1e-8])
    a = _check.allowance(peak, atol, 1e-8, np.zeros(3))
    # ... and never under 100 atol: the third column, at 0, is allowed 1e-6.
    assert a.tolist() == pytest.approx([1e3 * (1e-8 + 1e-6), 1.0, 1e-6])
    a = _check.allowance(peak, atol, 1e-8, np.array([1e-3, 0, 0]))
    assert a[0] == pytest.approx(1e-2)


def test_the_constants_are_the_differential_harnesss():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "parity_checks" / "differential"))
    try:
        import _differential as D
    finally:
        sys.path.pop(0)
    assert D.PATH_RTOL_FACTOR == _check.PATH_RTOL_FACTOR
    assert D.DRIFT_FACTOR == _check.DRIFT_FACTOR
    assert D.UNJUDGEABLE_DRIFT == _check.TOLERANCE_MOVE
    assert D.GRID_FACTOR == _check.GRID_FACTOR


def test_a_path_is_judged_against_the_allowance(monkeypatch):
    # At rtol = atol = 1e-8, A (peak 100) is allowed 1e3·(1e-8 + 1e-6) =
    # 1.01e-3: a path 0.5e-5 of its peak off passes, one 2e-5 off fails.
    r = _run()
    for factor, status in ((1 + 0.5e-5, "pass"), (1 + 2e-5, "diff")):
        with monkeypatch.context() as m:
            _perturbing(m, lambda c: c.get("jacobian") == "fd", factor)
            rep = r.check("jacobian")
        (c,) = rep["checks"]
        assert c["status"] == status, (factor, c)
        assert (c["margin"] <= 1.0) is (status == "pass")
        assert rep["ok"] is (status == "pass")
    assert c["worst_column"] in ("A", "B", "C")
    assert c["value"] == pytest.approx(2e-5, rel=1e-6)
    assert "Two bngsim paths disagree (jacobian)" in rep["next"]
    assert "NOT OK" in str(rep)


def test_a_path_two_percent_off_fails_even_at_a_loose_tolerance(monkeypatch):
    # At rtol = atol = 1e-3 the 1e3·(atol + rtol·peak) term is the whole peak;
    # capped at 1%, a path 1.9% off still fails, and the atol is not forgiven
    # on top of it.
    r = _run(rtol=1e-3, atol=1e-3)
    _perturbing(monkeypatch, lambda c: c.get("jacobian") == "fd", 1.019)
    (c,) = r.check("jacobian")["checks"]
    assert c["status"] == "diff", c


def test_a_run_not_converged_at_its_tolerance_judges_no_path(monkeypatch):
    # The tenfold-tighter run 1% off: the run moves past UNJUDGEABLE_DRIFT.
    r = _run()
    _perturbing(monkeypatch, lambda c: c.get("rtol") == pytest.approx(1e-9), 1.01)
    rep = r.check(["tolerance", "grid"])
    tol, grid = rep["checks"]
    assert tol["status"] == "diff" and grid["status"] == "no_base"
    assert rep["ok"] is False
    assert "moves when the tolerance is tightened" in rep["next"]


def test_a_rerun_that_raises_is_an_exception_not_a_crash(monkeypatch):
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("jacobian") == "fd":
            raise bngsim.SimulationError("CVODE failed: too much work")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = _run().check(["tolerance", "jacobian"])
    assert _by_name(rep)["jacobian"]["status"] == "exception"
    assert "SimulationError: CVODE failed" in _by_name(rep)["jacobian"]["note"]
    assert rep["ok"] is False and "raised" in rep["next"]


# ─── The tolerance check, on real reruns ─────────────────────────────────────


def test_a_loose_tolerance_moves_the_answer():
    # chain at rtol = atol = 1e-2: B moves by about 0.9% of its peak at rtol/10.
    r = _run(rtol=1e-2, atol=1e-2)
    rep = r.check("tolerance")
    (c,) = rep["checks"]
    tight = r.rerun(rtol=1e-3, atol=1e-3)
    d, peak = _check.differences(np.asarray(tight.species), np.asarray(r.species))
    # A column past the bound is read at each point on the values beside it
    # too, from the grid check's run (issue #1926): B's peak falls between two.
    fine = np.asarray(r.rerun(n_points=(len(r.time) - 1) * _check.GRID_FACTOR + 1).species)
    local = _check.local_peaks(fine, len(r.time))
    plain = _check.moves(d, peak, np.full(3, 1e-2))
    atol = np.full(3, 1e-2)
    near = _check.local_moves(np.asarray(tight.species), np.asarray(r.species), atol, peak, local)
    expected = np.where(plain > _check.TOLERANCE_MOVE, near, plain)
    assert c["value"] == pytest.approx(expected.max(), rel=1e-12)
    assert c["status"] == "diff" and c["bound"] == _check.TOLERANCE_MOVE
    assert c["worst_column"] == r.species_names[int(np.argmax(expected))]
    assert c["changed"] == {"rtol": 1e-3, "atol": 1e-3}
    assert c["value_100"] is not None
    assert rep["drift"] == pytest.approx(expected.max())
    # The default tolerances do not move it.
    assert _run().check("tolerance")["checks"][0]["status"] == "pass"


def test_a_vector_atol_is_tightened_entry_by_entry(monkeypatch):
    seen = []
    real = Result.rerun

    def rerun(self, **changes):
        seen.append(changes)
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    _run(atol=[1e-6, 1e-7, 1e-8]).check("tolerance")
    assert seen[0]["atol"] == pytest.approx([1e-7, 1e-8, 1e-9])
    assert seen[0]["rtol"] == pytest.approx(1e-9)


def test_the_grid_check_reads_a_sample_times_run_at_its_own_times():
    r = Simulator(examples.load("chain", format="sbml"), method="ode").run(
        sample_times=[0, 1, 3, 7]
    )
    (c,) = r.check("grid")["checks"]
    assert c["status"] == "pass" and c["changed"] == {"sample_times": "8x the points"}


def test_the_backend_check_runs_the_other_way():
    r = Simulator(examples.load("chain", format="sbml"), method="ode", codegen=False).run(
        t_span=(0, 5), n_points=6
    )
    (c,) = r.check("backend")["checks"]
    assert c["status"] in ("pass", "skip"), c
    if c["status"] == "pass":
        assert c["changed"] == {"codegen": True}


# ─── The second engine ───────────────────────────────────────────────────────


def test_the_second_engine_agrees_where_libroadrunner_is_installed():
    pytest.importorskip("roadrunner")
    for name in ("chain", "bolus", "schlogl"):
        (c,) = _run(name).check("second_engine")["checks"]
        assert c["status"] == "pass", (name, c)
        assert c["changed"]["engine"].startswith("libRoadRunner")


def test_the_second_engine_says_why_it_did_not_run(monkeypatch):
    (c,) = _run(fmt="net").check("second_engine")["checks"]
    assert c["status"] == "unsupported" and "'net'" in c["note"]
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "roadrunner", None)
        (c,) = _run().check("second_engine")["checks"]
    assert c["status"] == "skip" and "pip install 'bngsim[roadrunner]'" in c["note"]
    pytest.importorskip("roadrunner")
    sim = Simulator(examples.load("chain", format="sbml"), method="ode")
    sim.run(t_span=(0, 1), n_points=3)
    with pytest.warns(bngsim.LiveStartWarning):
        live = sim.run(t_span=(0, 1), n_points=3)
    (c,) = live.check("second_engine")["checks"]
    assert c["status"] == "skip" and "initial state" in c["note"]


# ─── The second engine at the run's parameters and times (issue #2014) ───────


def _sbml(tmp_path: Path, text: str) -> Path:
    """An SBML file of the Antimony model *text*."""
    antimony = pytest.importorskip("antimony")
    antimony.clearPreviousLoads()
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    path = tmp_path / "model.xml"
    path.write_text(antimony.getSBMLString(antimony.getMainModuleName()), encoding="utf-8")
    return path


def _second(r: Result) -> dict:
    (c,) = r.check(["second_engine"])["checks"]
    return c


def _runs_at_twice(monkeypatch, name: str) -> None:
    """Every run bngsim makes, the check's reruns among them, integrates at
    twice the value of parameter *name* its model holds, and records the
    value the model holds: bngsim applying another value than the one it
    reports. Its own checks agree with it; a reference given the reported
    value must not. Nothing of libRoadRunner's is changed."""
    real_run = Simulator.run

    def run(self, *a, **kw):
        model = self._model
        held = float(model.get_param(name))
        model.set_param(name, 2.0 * held)
        try:
            out = real_run(self, *a, **kw)
        finally:
            model.set_param(name, held)
        names = list(out._run_params[0])
        out._run_params = (names, [float(model.get_param(n)) for n in names])
        return out

    monkeypatch.setattr(Simulator, "run", run)


def test_the_second_engine_runs_at_the_runs_parameters_and_names_them(monkeypatch):
    # The checking guide's example: with kf moved, only bngsim-against-bngsim
    # checks ran, so a scan, a dose or a fit was never checked by another
    # engine (issue #2014).
    pytest.importorskip("roadrunner")
    m = examples.load("binding", format="sbml")
    m.set_param("kf", 0.02)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 10), n_points=21))
    assert c["status"] == "pass", c
    assert c["applied"] == {"parameters": {"kf": 0.02}, "concentrations": {}, "sample_times": None}
    assert c["note"].endswith("; libRoadRunner was given the run's kf = 0.02"), c["note"]
    # A run at the file's own parameters is given nothing.
    c = _second(_run("binding"))
    assert c["status"] == "pass"
    assert c["applied"] == {"parameters": {}, "concentrations": {}, "sample_times": None}
    assert "was given" not in c["note"]
    # A verdict that judged nothing says nothing of what the engine was given.
    m = examples.load("binding", format="sbml")
    m.set_param("kf", 0.02)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 10), n_points=11, rtol=0.1, atol=10.0))
    assert c["status"] == "no_base" and "applied" not in c and "was given" not in c["note"], c
    # What a require= caller reads of what makes the check run is file_run's.
    told = _check.WHAT_RUNS_IT["second_engine"]
    assert "sample_times" in told and "no rule and no initial assignment" in told
    # bngsim running at another kf than the record says is a diff: the
    # reference ran at the record's value.
    _runs_at_twice(monkeypatch, "kf")
    m = examples.load("binding", format="sbml")
    m.set_param("kf", 0.02)
    r = Simulator(m, method="ode").run(t_span=(0, 10), n_points=21)
    assert r.record["run"]["parameters"]["kf"] == 0.02
    by = _by_name(r.check(["tolerance", "second_engine"]))
    assert by["tolerance"]["status"] == "pass", by["tolerance"]
    c = by["second_engine"]
    assert c["status"] == "diff" and c["applied"]["parameters"] == {"kf": 0.02}, c


def test_the_second_engine_computes_what_the_file_derives_from_a_moved_parameter(tmp_path):
    # k1 sets k3 by an initial assignment, k2 sets A's start by one, and kd
    # follows k1 by a rule. libRoadRunner given k1's value alone keeps k3 at
    # what the file's k1 made it; given k1's initial value and reset, it
    # computes k3, A and kd from the run's values, as set_param has bngsim do.
    roadrunner = pytest.importorskip("roadrunner")
    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 2.5
          species A in c, B in c
          const k1 = 0.3; const k2 = 0.1
          k3 = 2*k1
          kd := k1/3
          A = 40*k2; B = 0
          J1: A -> B; k3*A
          J2: B -> ; kd*B
        end
        """,
    )
    m = bngsim.Model.load(str(path))
    m.set_param("k1", 0.5)
    m.set_param("k2", 0.2)
    r = Simulator(m, method="ode").run(t_span=(0, 4), n_points=9)
    assert m.get_param("k3") == 1.0 and r.species["A"][0] == 8.0
    c = _second(r)
    assert c["status"] == "pass", c
    assert c["applied"]["parameters"] == {"k1": 0.5, "k2": 0.2}
    # The model tells the two ways apart: set by its current value, k1 leaves
    # k3 at 0.6, and A decays visibly slower.
    rr = roadrunner.RoadRunner(str(path))
    rr.setValue("k1", 0.5)
    rr.setValue("k2", 0.2)
    rr.reset()
    naive = np.asarray(rr.simulate(0, 4, 9, ["[A]"]), dtype=float)[:, 0]
    assert rr["k3"] == pytest.approx(0.6)
    assert abs(naive[-1] - r.species["A"][-1]) > 0.1 * r.species["A"][-1]


def test_the_second_engine_is_compared_at_the_runs_sample_times(monkeypatch):
    roadrunner = pytest.importorskip("roadrunner")
    asked: list = []
    real = roadrunner.RoadRunner.simulate
    off_at: list[float] = []

    def simulate(self, *a, **kw):
        asked.append(kw.get("times"))
        out = np.array(real(self, *a, **kw), dtype=float)
        out[np.isin(out[:, 0], off_at), 1:] *= 1.01
        return out

    monkeypatch.setattr(roadrunner.RoadRunner, "simulate", simulate)
    m = examples.load("binding", format="sbml")
    m.set_param("kf", 0.02)
    r = Simulator(m, method="ode").run(t_span=(0, 10), sample_times=[0, 3, 7, 10])
    c = _second(r)
    assert c["status"] == "pass", c
    assert asked == [[0.0, 3.0, 7.0, 10.0]]
    assert c["applied"] == {
        "parameters": {"kf": 0.02},
        "concentrations": {},
        "sample_times": [0.0, 3.0, 7.0, 10.0],
    }
    assert c["note"].endswith("libRoadRunner was given the run's kf = 0.02, its 4 sample times")
    # A first sample past the start: libRoadRunner starts where the run did,
    # and that row is not compared.
    asked.clear()
    m.reset()
    r = Simulator(m, method="ode").run(t_span=(0, 10), sample_times=[3, 7, 10])
    assert list(r.time) == [3.0, 7.0, 10.0]
    c = _second(r)
    assert c["status"] == "pass" and asked == [[0.0, 3.0, 7.0, 10.0]], c
    # Each sample is judged: libRoadRunner 1% off at t = 7 alone is a diff.
    off_at.append(7.0)
    assert _second(r)["status"] == "diff"


@pytest.mark.parametrize(
    ("set_", "why"),
    [
        ("k3", "a derived parameter was pinned by set_param (k3), which the file sets"),
        ("c", "c = 2 is not the file's 2.5, and it is a compartment's size"),
        (
            "_lp_J1_kl",
            "_lp_J1_kl = 2 is not the file's 1, and it is reaction J1's local parameter",
        ),
    ],
)
def test_the_second_engine_is_not_given_what_the_file_sets_itself(tmp_path, set_, why):
    # A parameter a rule sets cannot be set at all (set_param refuses it),
    # and one a rate rule sets is a species of bngsim's.
    pytest.importorskip("roadrunner")
    import libsbml

    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 2.5
          species A in c
          k1 = 0.3
          k3 = 2*k1
          kl = 1
          A = 10
          J1: A -> ; kl*k3*A
        end
        """,
    )
    # kl made J1's local parameter, which Antimony does not write.
    doc = libsbml.readSBMLFromFile(str(path))
    model = doc.getModel()
    local = model.getReaction("J1").getKineticLaw().createLocalParameter()
    local.setId("kl"), local.setValue(1.0)
    model.removeParameter("kl")
    libsbml.writeSBMLToFile(doc, str(path))
    m = bngsim.Model.load(str(path))
    assert set_ in m.param_names
    m.set_param(set_, 2.0, force_override=True)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 4), n_points=5))
    assert c["status"] == "skip" and why in c["note"], c
    assert "applied" not in c


def test_a_global_parameter_beside_a_local_of_its_id_is_given(tmp_path):
    # J2's local k shadows the global k there; bngsim names it _lp_J2_k, and
    # the global k is the global's, given to libRoadRunner like any other.
    pytest.importorskip("roadrunner")
    import libsbml

    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 1
          species A in c, B in c
          k = 0.5
          A = 10; B = 0
          J1: A -> B; k*A
          J2: B -> ; k*B
        end
        """,
    )
    doc = libsbml.readSBMLFromFile(str(path))
    local = doc.getModel().getReaction("J2").getKineticLaw().createLocalParameter()
    local.setId("k"), local.setValue(0.2)
    libsbml.writeSBMLToFile(doc, str(path))
    model = doc.getModel()
    assert _check._not_settable(model, "k") is None
    assert _check._not_settable(model, "_lp_J2_k") == "it is reaction J2's local parameter k"
    m = bngsim.Model.load(str(path))
    assert {"k", "_lp_J2_k"} <= set(m.param_names)
    m.set_param("k", 0.7)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 4), n_points=9))
    assert c["status"] == "pass" and c["applied"]["parameters"] == {"k": 0.7}, c


def test_only_a_global_parameter_no_rule_or_assignment_sets_is_given(tmp_path):
    # The reasons a moved parameter is not given, read from the file. A
    # parameter a rule or an initial assignment sets is a derived one of
    # bngsim's, which set_param pins (or refuses), so file_run meets these
    # only on a model it reads otherwise; they hold all the same.
    import libsbml

    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 2.5
          species A in c
          k1 = 0.3
          k3 = 2*k1
          kd := k1/3
          kr = 0.2
          kr' = 0.01
          A = 10
          J1: A -> ; k3*kd*kr*A
        end
        """,
    )
    doc = libsbml.readSBMLFromFile(str(path)).getModel()
    assert _check._not_settable(doc, "k1") is None
    assert _check._not_settable(doc, "k3") == "the file sets it by an initial assignment"
    assert _check._not_settable(doc, "kd") == "the file sets it by a rule"
    assert _check._not_settable(doc, "kr") == "the file sets it by a rule"
    assert _check._not_settable(doc, "c") == "it is a compartment's size"
    assert _check._not_settable(doc, "_V0_c") == "the file has no global parameter of that id"


# ─── The second engine from a start the caller set (issue #2014) ────────────


def _starts_at_twice(monkeypatch, species: str) -> None:
    """Every run bngsim makes, the check's reruns among them, starts from
    twice the value *species* holds, and records the start, and the species
    the caller set, as the model holds them: bngsim applying another start
    than the one it reports. Its own checks agree with it; a reference given
    the reported start must not. Nothing of libRoadRunner's is changed."""
    real_run = Simulator.run

    def run(self, *a, **kw):
        model = self._model
        held = model._conc_set
        start = np.array(model.get_state(), dtype=np.float64)
        doubled = start.copy()
        doubled[model.species_names.index(species)] *= 2.0
        model._core.set_state(doubled)  # under the model's tracking
        out = real_run(self, *a, **kw)
        start.setflags(write=False)
        out._start_state, out._start_state_sha256 = start, None
        out._run_info = out._run_info._replace(
            concentrations_set=None if held is None else dict(held)
        )
        return out

    monkeypatch.setattr(Simulator, "run", run)


def test_the_second_engine_is_given_the_species_the_caller_set(monkeypatch):
    # A start set by set_concentration was a skip ("it continued another run,
    # or a species was set"): the record could not tell the two apart. Now it
    # names the species the caller set, and libRoadRunner is given them.
    pytest.importorskip("roadrunner")
    m = examples.load("binding", format="sbml")
    m.set_concentration("A", 2.5)
    r = Simulator(m, method="ode").run(t_span=(0, 10), n_points=21)
    assert r.started_from == "live" and r.record["run"]["concentrations_set"] == {"A": 2.5}
    c = _second(r)
    assert c["status"] == "pass", c
    assert c["applied"] == {"parameters": {}, "concentrations": {"A": 2.5}, "sample_times": None}
    assert c["note"].endswith("; libRoadRunner was given the run's start A = 2.5"), c["note"]
    # With a parameter and sample times besides.
    m = examples.load("binding", format="sbml")
    m.set_param("kf", 0.02)
    m.set_concentration("B", 40.0)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 10), sample_times=[0, 3, 7, 10]))
    assert c["status"] == "pass", c
    assert c["applied"] == {
        "parameters": {"kf": 0.02},
        "concentrations": {"B": 40.0},
        "sample_times": [0.0, 3.0, 7.0, 10.0],
    }
    assert c["note"].endswith(
        "libRoadRunner was given the run's kf = 0.02, start B = 40, its 4 sample times"
    ), c["note"]
    # A species set to the file's own start is no change, and none is given.
    m = examples.load("binding", format="sbml")
    m.set_concentration("A", m.get_concentration("A"))
    c = _second(Simulator(m, method="ode").run(t_span=(0, 10), n_points=21))
    assert c["status"] == "pass" and c["applied"]["concentrations"] == {}, c
    # A record whose start does not hold the value it says was set (a file
    # edited, say) is not believed.
    m = examples.load("binding", format="sbml")
    m.set_concentration("A", 2.5)
    r = Simulator(m, method="ode").run(t_span=(0, 10), n_points=21)
    r._run_info = r._run_info._replace(concentrations_set={"A": 3.0})
    c = _second(r)
    assert c["status"] == "skip", c
    assert c["note"] == "the run's start holds A = 2.5, not the 3 set_concentration gave it"
    # Nor is one whose set start carries the events' state of an earlier run.
    r._run_info = r._run_info._replace(
        concentrations_set={"A": 2.5}, start_carry=((0.0, [True], []), False)
    )
    c = _second(r)
    assert c["status"] == "skip" and "events' state an earlier run left" in c["note"], c
    # A rerun starts where the run did, and says what was set in that start.
    m = examples.load("binding", format="sbml")
    m.set_concentration("A", 2.5)
    again = Simulator(m, method="ode").run(t_span=(0, 10), n_points=21).rerun()
    assert again.record["run"]["concentrations_set"] == {"A": 2.5}
    c = _second(again)
    assert c["status"] == "pass" and c["applied"]["concentrations"] == {"A": 2.5}, c
    # bngsim starting from another value than the one it records is a diff:
    # libRoadRunner started from the recorded one.
    _starts_at_twice(monkeypatch, "A")
    m = examples.load("binding", format="sbml")
    m.set_concentration("A", 2.5)
    r = Simulator(m, method="ode").run(t_span=(0, 10), n_points=21)
    assert r.species["A"][0] == 5.0 and r.record["run"]["start_state"][0] == 2.5
    assert r.record["run"]["concentrations_set"] == {"A": 2.5}
    by = _by_name(r.check(["tolerance", "second_engine"]))
    assert by["tolerance"]["status"] == "pass", by["tolerance"]
    c = by["second_engine"]
    assert c["status"] == "diff" and c["applied"]["concentrations"] == {"A": 2.5}, c


def test_the_second_engine_gives_a_species_held_in_amounts_its_amount(tmp_path):
    # set_concentration takes a concentration. A species the file declares in
    # amounts (hasOnlySubstanceUnits), in a compartment of size 2, is given
    # libRoadRunner as twice that amount; given the value as the amount, A
    # would start at half the run's start.
    roadrunner = pytest.importorskip("roadrunner")
    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 2
          species A in c, B in c
          substanceOnly species A
          A = 100; B = 3
          k = 0.02
          J1: A + B -> ; k*A*B
        end
        """,
    )
    m = bngsim.Model.load(str(path))
    m.set_concentration("A", 7.0)
    m.set_concentration("B", 4.0)
    r = Simulator(m, method="ode").run(t_span=(0, 5), n_points=11)
    assert r.species["A"][0] == 7.0 and r.observables["A"][0] == 14.0
    c = _second(r)
    assert c["status"] == "pass", c
    assert c["applied"]["concentrations"] == {"A": 7.0, "B": 4.0}
    # The naive reading: 7 given as A's amount.
    rr = roadrunner.RoadRunner(str(path))
    rr.setValue("A", 7.0)
    rr.setValue("[B]", 4.0)
    naive = np.asarray(rr.simulate(0, 5, 11, ["[A]"]), dtype=float)[:, 0]
    assert naive[0] == 3.5
    assert np.all(np.abs(naive - r.species["A"]) > 0.1 * np.abs(r.species["A"]))


def test_the_second_engine_leaves_what_the_file_derives_from_a_set_start(tmp_path):
    # D starts at 2*B by an initial assignment. set_concentration of B moves
    # B alone in bngsim, and D starts at 6; libRoadRunner given B's initial
    # value and reset would compute D = 10 from it. Given B's value after the
    # reset, it leaves D at 6. D itself, an initial assignment's species, is
    # set as any species is.
    roadrunner = pytest.importorskip("roadrunner")
    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 1.5
          species B in c, D in c
          B = 3
          D = 2*B
          k1 = 0.3; k2 = 0.2
          J1: B -> ; k1*B
          J2: D -> ; k2*D
        end
        """,
    )
    m = bngsim.Model.load(str(path))
    m.set_concentration("B", 5.0)
    r = Simulator(m, method="ode").run(t_span=(0, 5), n_points=11)
    assert r.species["D"][0] == 6.0
    c = _second(r)
    assert c["status"] == "pass" and c["applied"]["concentrations"] == {"B": 5.0}, c
    rr = roadrunner.RoadRunner(str(path))
    rr.setValue("init([B])", 5.0)
    rr.reset()
    assert rr["[D]"] == 10.0
    m = bngsim.Model.load(str(path))
    m.set_concentration("D", 1.0)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 5), n_points=11))
    assert c["status"] == "pass" and c["applied"]["concentrations"] == {"D": 1.0}, c


def test_a_start_the_caller_did_not_set_is_still_a_skip():
    # The engine is given what the file and the caller gave, never a state
    # bngsim computed: a run that continued another, set_state and a
    # restored named snapshot keep their skip, and a species set after a run
    # is set on a state that run computed.
    pytest.importorskip("roadrunner")

    def model() -> bngsim.Model:
        return examples.load("binding", format="sbml")

    m = model()
    sim = Simulator(m, method="ode")
    sim.run(t_span=(0, 1), n_points=3)
    m.set_concentration("A", 2.5)
    after_a_run = sim.run(t_span=(0, 1), n_points=3)
    m = model()
    m.set_state(m.get_state() * 0.5)
    by_set_state = Simulator(m, method="ode").run(t_span=(0, 1), n_points=3)
    m = model()
    m.set_concentration("A", 2.5)
    m.save_concentrations("dose")
    m.reset()
    m.restore_concentrations("dose")
    restored = Simulator(m, method="ode").run(t_span=(0, 1), n_points=3)
    # Simulator.restore writes a snapshot's species through set_concentration,
    # and a snapshot may hold a state a run computed: here, saved, so that the
    # snapshot carries no mark of the run, and restored on another model.
    m = model()
    sim = Simulator(m, method="ode")
    sim.run(t_span=(0, 3), n_points=4)
    m.save_concentrations()
    snap = sim.snapshot()
    other = Simulator(model(), method="ode")
    other.restore(snap)
    from_a_snapshot = other.run(t_span=(0, 3), n_points=4)
    for r in (after_a_run, by_set_state, restored, from_a_snapshot):
        assert r.started_from == "live" and r.record["run"]["concentrations_set"] is None
        c = _second(r)
        assert c["status"] == "skip" and "continued another run, or set_state" in c["note"], c
        assert "applied" not in c
    # A record from before bngsim said which species a start set says so.
    ctx = SimpleNamespace(rec={"model": {}}, run={"started_from": "live"})
    c = _check.file_run(ctx, "second_engine", "libRoadRunner")
    assert c["status"] == "skip" and "from an earlier bngsim" in c["note"], c


def test_a_species_a_set_param_put_back_on_its_initial_condition_is_not_set(tmp_path):
    # B set to the 3 its initial assignment gives, then k0 = 2 re-doses it to
    # 4 from the file; A set afterwards. The start is the file's at k0 = 2
    # with A set: B is no longer the caller's, and the run is checked with A
    # alone given. It was a skip that blamed another run or set_state.
    pytest.importorskip("roadrunner")
    path = _sbml(
        tmp_path,
        """
        model m
          species A, B, D
          k0 = 1.5; k1 = 0.3
          A = 4; B = 2*k0; D = 0
          J1: A -> B; k1*A
          J2: B -> D; 0.05*B
        end
        """,
    )
    m = bngsim.Model.load(str(path))
    m.set_concentration("B", 3.0)
    m.set_param("k0", 2.0)
    m.set_concentration("A", 7.0)
    assert m.get_concentration("B") == 4.0
    r = Simulator(m, method="ode").run(t_span=(0, 5), n_points=11)
    assert r.record["run"]["concentrations_set"] == {"A": 7.0}
    c = _second(r)
    assert c["status"] == "pass", c
    assert c["applied"]["parameters"] == {"k0": 2.0}
    assert c["applied"]["concentrations"] == {"A": 7.0}


@pytest.mark.parametrize("t0", ["false", "true"])
def test_a_set_start_in_a_file_with_events_is_a_skip(tmp_path, t0):
    # libRoadRunner reads each trigger at the file's start when it loads the
    # file, and fires a t0=false event there, before a start can be set: with
    # B set to 5 over the file's 1, bngsim fires E1 at t = 0 (C = 10) and
    # libRoadRunner did not, a false diff. With t0=true this model agrees,
    # but libRoadRunner still holds the trigger's value at the file's start,
    # so a set start in a file with events is not given in either case.
    pytest.importorskip("roadrunner")
    path = _sbml(
        tmp_path,
        f"""
        model m
          species A, B, C
          A = 4; B = 1; C = 0
          k1 = 0.01
          J1: A -> B; k1*A
          E1: at (B > 3), t0={t0}: C = C + 10
        end
        """,
    )
    m = bngsim.Model.load(str(path))
    m.set_concentration("B", 5.0)
    r = Simulator(m, method="ode").run(t_span=(0, 2), n_points=5)
    c = _second(r)
    assert c["status"] == "skip", c
    assert c["note"] == (
        "the run's start sets B = 5 (set_concentration), and the file has events, whose "
        "triggers libRoadRunner reads at the file's start, not the run's"
    )
    # From the file's own start, the events are libRoadRunner's to run.
    r = Simulator(bngsim.Model.load(str(path)), method="ode").run(t_span=(0, 2), n_points=5)
    assert _second(r)["status"] == "pass"


def test_a_set_species_the_engine_cannot_be_given_is_a_skip_with_its_reason(tmp_path):
    import libsbml

    pytest.importorskip("roadrunner")
    path = _sbml(
        tmp_path,
        """
        model m
          compartment c = 2, v = 1
          species A in c, B in v, R in c, X in c
          kv = 1
          v = 2*kv
          A = 10; B = 5; X = 1
          R := A/2
          k = 0.1
          J1: A -> ; k*A
          J2: B -> ; k*B
        end
        """,
    )
    doc = libsbml.readSBMLFromFile(str(path)).getModel()
    doc.getSpecies("X").setConstant(True)  # which Antimony does not write
    assert _check._not_settable_species(doc, "A") is None
    assert _check._not_settable_species(doc, "k") == "the file has no species of that id"
    assert _check._not_settable_species(doc, "X") == "the file declares it constant"
    assert _check._not_settable_species(doc, "R") == "the file sets it by a rule"
    assert _check._not_settable_species(doc, "B").startswith(
        "its compartment v's size is not a constant of the file"
    )
    # So is one in a compartment the file gives no size, or a size of 0.
    w = doc.createCompartment()
    w.setId("w"), w.setConstant(True), w.setSpatialDimensions(3)
    species = doc.createSpecies()
    species.setId("W"), species.setCompartment("w"), species.setConstant(False)
    species.setHasOnlySubstanceUnits(False), species.setBoundaryCondition(False)
    assert _check._not_settable_species(doc, "W").startswith("its compartment w's size")
    w.setSize(0.0)
    assert _check._not_settable_species(doc, "W").startswith("its compartment w's size")
    w.setSize(4.0)
    assert _check._not_settable_species(doc, "W") is None
    # Or one an initial assignment sizes, given a size besides, or a rule.
    ia = doc.createInitialAssignment()
    ia.setSymbol("w"), ia.setMath(libsbml.parseL3Formula("2*kv"))
    assert _check._not_settable_species(doc, "W").startswith("its compartment w's size")
    doc.removeInitialAssignment("w")
    rule = doc.createAssignmentRule()
    rule.setVariable("w"), rule.setMath(libsbml.parseL3Formula("2*kv"))
    assert _check._not_settable_species(doc, "W").startswith("its compartment w's size")
    # So is one in a compartment an event resizes.
    event = doc.createEvent()
    event.setUseValuesFromTriggerTime(True)
    trigger = event.createTrigger()
    trigger.setMath(libsbml.parseL3Formula("time > 1"))
    trigger.setInitialValue(False), trigger.setPersistent(True)
    assignment = event.createEventAssignment()
    assignment.setVariable("c"), assignment.setMath(libsbml.parseL3Formula("3"))
    assert _check._not_settable_species(doc, "A").startswith(
        "its compartment c's size is not a constant of the file"
    )
    m = bngsim.Model.load(str(path))
    m.set_concentration("B", 1.0)
    c = _second(Simulator(m, method="ode").run(t_span=(0, 2), n_points=5))
    assert c["status"] == "skip", c
    assert c["note"].startswith(
        "the run's start sets B = 1 (set_concentration), and its compartment v's size is not "
        "a constant of the file"
    ), c["note"]
    assert "applied" not in c


# ─── What ok does not say, and require= (issue #2009) ────────────────────────


def test_an_ok_report_names_what_did_not_run_and_says_no_other_engine_did():
    # ok was True with second_engine unsupported, and next said only "No check
    # moved the answer past its bound", so a caller reading ok (or reading the
    # agent guide, which printed it) reported a run "checked against
    # libRoadRunner" that libRoadRunner never saw.
    rep = _run("binding", fmt="net").check("all")
    by = _by_name(rep)
    assert rep["ok"] is True and by["second_engine"]["status"] == "unsupported"
    assert rep["independent"] is False
    assert "Every check that ran compared bngsim with itself" in rep["next"]
    assert "second_engine did not run" in rep["next"]
    assert by["second_engine"]["note"] in rep["next"]  # and why it did not
    # A key added holds nothing another key held: the version stands (issue #2009).
    assert rep["check_version"] == _check.CHECK_VERSION == 2
    assert rep["required"] == [] and rep["required_not_passed"] == []
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


def test_a_report_with_every_check_run_says_nothing_about_what_did_not():
    rep = _run("binding", fmt="net").check(["tolerance", "grid"])
    assert rep["ok"] is True and rep["next"] == "No check moved the answer past its bound."
    assert rep["independent"] is False


def test_independent_is_true_only_where_another_engine_passed():
    pytest.importorskip("roadrunner")
    rep = _run().check("all")  # an SBML model libRoadRunner reads
    assert _by_name(rep)["second_engine"]["status"] == "pass"
    assert rep["independent"] is True and rep["ok"] is True
    assert "compared bngsim with itself" not in rep["next"]


def test_a_not_resolved_column_is_named_before_what_did_not_run():
    # Item 3 of issue #2009, as far as it is settled: a column the run does
    # not resolve is named in next ahead of the checks that did not run, since
    # it is the one a caller is about to report. (_trace_model is below: I
    # peaks within 100 atol of zero. A model loaded from text gives the second
    # engine no file to read, so that check is a skip whether or not
    # libRoadRunner is installed.)
    r = Simulator(_trace_model(1e-7), method="ode").run(t_span=(0, 30), n_points=31)
    rep = r.check(["tolerance", "grid", "second_engine"])
    assert rep["ok"] is True and "I" in rep["not_resolved"]
    assert _by_name(rep)["second_engine"]["status"] == "skip"
    assert rep["next"].index("does not resolve") < rep["next"].index("second_engine did not run")


def test_require_makes_a_report_not_ok_where_the_check_did_not_run():
    r = _run("binding", fmt="net")
    rep = r.check("all", require=["second_engine"])
    assert rep["required"] == ["second_engine"]
    assert rep["required_not_passed"] == ["second_engine"]
    assert rep["ok"] is False and rep["n_diff"] == 0  # the ask failed, not the answer
    head = str(rep).splitlines()[0]
    assert head.startswith("NOT OK:") and "1 required check(s) did not pass" in head, head
    assert "second_engine was required and did not pass" in rep["next"]
    assert "libRoadRunner reads SBML and Antimony" in rep["next"]  # the reason
    assert "it runs for an SBML or Antimony model" in rep["next"]  # what would make it run
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


def test_require_second_engine_is_ok_where_libroadrunner_agreed():
    pytest.importorskip("roadrunner")
    ok = _run().check("all", require=["second_engine"])
    assert _by_name(ok)["second_engine"]["status"] == "pass"
    assert ok["ok"] is True and ok["required_not_passed"] == []
    assert ok["next"].startswith(_check.PLAIN_NEXT) and "was required" not in ok["next"]


def test_require_runs_the_checks_it_names_and_keeps_their_order():
    r = _run("binding", fmt="net")
    rep = r.check(["tolerance"], require=["jacobian", "grid"])
    assert [c["name"] for c in rep["checks"]] == ["tolerance", "grid", "jacobian"]
    assert rep["required"] == ["grid", "jacobian"]  # the order they run in
    assert rep["required_not_passed"] == [] and rep["ok"] is True
    # One name, as checks= takes one.
    one = r.check("tolerance", require="jacobian")
    assert [c["name"] for c in one["checks"]] == ["tolerance", "jacobian"]
    assert one["ok"] is True


def test_a_required_check_that_timed_out_says_to_raise_the_budget():
    rep = _run().check(["tolerance", "jacobian"], require=["jacobian"], budget=1e-9)
    assert _by_name(rep)["jacobian"]["status"] == "timeout"
    assert rep["ok"] is False and rep["required_not_passed"] == ["jacobian"]
    assert "jacobian is timeout (the budget ran out before this check finished)" in rep["next"]
    assert rep["next"].count("pass a larger budget=") == 1
    # The tolerance check ran out too, unasked: that is said first, as a check
    # of its own that did not finish.
    assert rep["next"].startswith("The budget ran out before tolerance")
    assert rep["next"].index("tolerance") < rep["next"].index("jacobian was required")


def test_a_run_not_converged_is_said_before_the_required_check():
    # The required check is not the only thing to fix: what the report would
    # say without the ask comes first where it is trouble of its own, as a diff
    # does.
    rep = _run("binding", fmt="net", rtol=1e-2).check(["grid"], require=["second_engine"])
    assert rep["converged"] is False and rep["required_not_passed"] == ["second_engine"]
    assert rep["next"].startswith("The run is not converged at its own tolerance")
    assert "second_engine was required and did not pass" in rep["next"]


def test_a_required_check_that_raised_is_not_ok_and_next_gives_the_error(monkeypatch):
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("jacobian") == "fd":
            raise RuntimeError("no Jacobian here")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = _run().check(["tolerance", "jacobian"], require=["jacobian"])
    assert _by_name(rep)["jacobian"]["status"] == "exception"
    assert rep["ok"] is False and rep["required_not_passed"] == ["jacobian"]
    assert "no Jacobian here" in rep["next"] and "changed run raised" in rep["next"]


def test_a_required_check_with_no_base_says_to_tighten_the_tolerance():
    rep = _run("binding", fmt="net", rtol=1e-2).check(["grid"], require=["grid"])
    assert _by_name(rep)["grid"]["status"] == "no_base"
    assert rep["ok"] is False and rep["required_not_passed"] == ["grid"]
    assert "grid is no_base" in rep["next"]
    assert "rerun at a tighter rtol and atol and check that" in rep["next"]


@pytest.mark.parametrize("method", ["ssa", "ode"])
def test_require_refuses_the_replicates_check_which_never_passes(method):
    # It reports numbers and judges nothing, so no run could meet it: on a
    # stochastic run it is info, and on a deterministic one it does not apply,
    # where "it runs for a stochastic run" would send the caller to a check
    # that still cannot pass.
    kw = {"seed": 1} if method == "ssa" else {}
    r = Simulator(examples.load("birth_death"), method=method).run(t_span=(0, 1), n_points=3, **kw)
    with pytest.raises(UsageError, match="cannot take 'replicates'") as e:
        r.check(require=["replicates"])
    assert "replicates" not in e.value.details["accepted"]


def test_a_diff_comes_first_and_the_required_check_still_gets_its_reason():
    # A diff is a finding about the answer, said first; the required check
    # that did not run is said after it, so fixing the tolerance is not the
    # first a caller learns of libRoadRunner not reading the file. Without
    # tolerance in the set it reads the same.
    for checks in (None, ["grid"]):
        rep = _run("binding", fmt="net", rtol=1e-2).check(checks, require=["second_engine"])
        assert rep["ok"] is False and rep["required_not_passed"] == ["second_engine"]
        assert "second_engine was required and did not pass" in rep["next"]
        assert "libRoadRunner reads SBML and Antimony" in rep["next"]
    assert _by_name(rep)["grid"]["status"] == "no_base"
    rep = _run("binding", fmt="net", rtol=1e-2).check(require=["second_engine"])
    assert _by_name(rep)["tolerance"]["status"] == "diff"
    assert rep["next"].startswith("The answer moves when the tolerance is tightened")


def test_a_second_required_diff_is_named_after_the_first_diff_s_sentence(monkeypatch):
    # next gives the first diff's sentence; a required check that moved the
    # answer too is named after it, not dropped.
    # The grid check's run (8x the points) and the Jacobian's, both 5% off:
    # neither needs a compiler or KLU.
    _perturbing(monkeypatch, lambda c: c.get("jacobian") == "fd" or "n_points" in c, 1.05)
    rep = _run().check(["tolerance", "grid", "jacobian"], require=["jacobian"])
    by = _by_name(rep)
    assert by["grid"]["status"] == by["jacobian"]["status"] == "diff"
    assert rep["next"].startswith("Two bngsim paths disagree (grid)")
    assert "jacobian was required and moved the answer too" in rep["next"]


def test_a_required_check_that_cannot_apply_is_unsupported_though_the_budget_ran_out():
    # Not a timeout: a larger budget would not make the second engine read a
    # .net file, and next would have said to pass one.
    rep = _run("binding", fmt="net").check(require=["second_engine"], budget=1e-9)
    by = _by_name(rep)
    assert by["second_engine"]["status"] == "unsupported"
    assert by["tolerance"]["status"] == "timeout"  # which could have run
    assert "second_engine is unsupported" in rep["next"]
    assert "second_engine is timeout" not in rep["next"]


def test_a_required_check_that_is_itself_a_diff_gets_the_diff_s_sentence(monkeypatch):
    # The finding's own sentence, once, not a second "did not pass" one.
    _perturbing(monkeypatch, lambda c: c.get("jacobian") == "fd", 1.05)
    rep = _run().check(["tolerance"], require=["jacobian"])
    assert _by_name(rep)["jacobian"]["status"] == "diff"
    assert rep["required_not_passed"] == ["jacobian"] and rep["ok"] is False
    assert rep["next"].startswith("Two bngsim paths disagree (jacobian)")
    assert "was required" not in rep["next"]


def test_a_not_resolved_column_is_named_first_when_a_required_check_failed():
    # Item 3's ordering holds when require= fails as well as on an ok report.
    r = Simulator(_trace_model(1e-7), method="ode").run(t_span=(0, 30), n_points=31)
    rep = r.check(["tolerance", "grid"], require=["second_engine"])
    assert rep["ok"] is False and "I" in rep["not_resolved"]
    assert rep["next"].index("does not resolve") < rep["next"].index("was required")


def test_a_required_check_skipped_on_a_model_from_text_says_it_needs_a_file():
    # A skip, not unsupported, with or without libRoadRunner: text gives the
    # second engine no file to read.
    r = Simulator(_trace_model(1e-7), method="ode").run(t_span=(0, 30), n_points=31)
    rep = r.check(["tolerance"], require=["second_engine"])
    assert _by_name(rep)["second_engine"]["status"] == "skip"
    assert "second_engine is skip" in rep["next"]
    assert "an SBML or Antimony model loaded from a file" in rep["next"]


def test_an_sbml_run_without_libroadrunner_says_no_other_engine_ran(monkeypatch):
    # Issue #2009's second row: libRoadRunner not installed.
    monkeypatch.setitem(sys.modules, "roadrunner", None)  # import raises
    r = _run()
    rep = r.check("all")
    assert _by_name(rep)["second_engine"]["status"] == "skip"
    assert rep["ok"] is True and rep["independent"] is False
    assert "Every check that ran compared bngsim with itself" in rep["next"]
    assert "libRoadRunner is not installed" in rep["next"]
    asked = r.check("all", require=["second_engine"])
    assert asked["ok"] is False and "libRoadRunner is not installed" in asked["next"]


def test_no_base_s_remedy_defers_to_its_note_when_the_tighter_run_raised(monkeypatch):
    # no_base has two causes; the tighter run raising is no reason to tighten.
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("rtol") is not None and changes["rtol"] < self.record["run"]["rtol"]:
            raise RuntimeError("boom")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = _run().check(["grid"], require=["grid"])
    assert _by_name(rep)["grid"]["status"] == "no_base"
    assert "RuntimeError: boom" in rep["next"]
    assert "for the reason its note gives" in rep["next"]


@pytest.mark.parametrize("require", [None, ["tolerance"]])
def test_a_tighter_run_that_raised_is_not_called_a_run_not_converged(monkeypatch, require):
    # The tighter run raising says nothing of convergence; next said "not
    # converged ... rerun at a tighter rtol", on main as well, where the
    # tighter rerun is what raised.
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("rtol") is not None and changes["rtol"] < self.record["run"]["rtol"]:
            raise RuntimeError("boom")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = _run().check(["grid"] if require is None else ["tolerance", "grid"], require=require)
    assert rep["converged"] is None and rep["ok"] is False
    assert "not converged" not in rep["next"]
    assert rep["next"].startswith("The run at a tenfold tighter tolerance raised")
    if require:
        assert "tolerance was required and did not pass" in rep["next"]


def test_an_ok_report_counts_the_columns_past_those_it_names():
    rep = _check.Report(checks=[
        {"name": "sensitivity_fd", "status": "pass", "note": "",
         "not_judged": {f"p{i}": "its value is 0" for i in range(20)}, "n_columns_not_judged": 23},
    ])  # fmt: skip
    said = _check._did_not_run(rep)
    assert "did not judge p0, p1" in said and "p19 and 3 more (p0: its value is 0)" in said


@pytest.mark.parametrize("bad", ["nonsense", ["nonsense"], ["tolerance", "nope"]])
def test_require_refuses_a_name_it_does_not_know(bad):
    with pytest.raises(UsageError, match=r"check\(require=\.\.\.\) does not know") as e:
        _run().check(require=bad)
    assert e.value.code == "usage.invalid_argument"
    assert e.value.details["accepted"][0] == "tolerance"


def _sourceless() -> bngsim.Model:
    """``A -> 0`` at k = 0.5, built through the core's builder: a model whose
    record holds no source, so no rerun of a run of it can be made."""
    from bngsim._bngsim_core import ModelBuilder as CoreBuilder

    b = CoreBuilder()
    b.add_parameter("k", 0.5)
    a = b.add_species("A", 100.0)
    b.add_reaction([a], [], "elementary", "k")
    return bngsim.Model(_core=b.build())


def _budget_spent_and_not(run: Result, name: str) -> tuple[dict, dict]:
    spent = _by_name(run.check([name], budget=1e-9))[name]
    spare = _by_name(run.check([name]))[name]
    return spent, spare


@pytest.mark.parametrize(
    ("case", "name"),
    [
        ("net", "second_engine"),
        ("ssa", "tolerance"),
        ("ssa", "grid"),
        ("ode", "replicates"),
        ("steady", "grid"),
        ("fd_jacobian", "jacobian"),
        ("no_source", "grid"),
        ("no_source", "tolerance"),
        ("steady", "second_engine"),
        ("ode", "sensitivity"),
        ("ode", "sensitivity_fd"),
        ("ode", "sensitivity_second_engine"),
    ],
)
def test_a_check_that_does_not_apply_says_so_however_little_budget_is_left(case, name):
    # Its verdict is the one it gives with time to spare: a timeout would tell
    # a caller who required it to pass a larger budget, which cannot make it
    # run (issue #2009).
    if case == "net":
        run = _run("binding", fmt="net")
    elif case == "ssa":
        run = Simulator(examples.load("birth_death"), method="ssa").run(
            t_span=(0, 1), n_points=3, seed=1
        )
    elif case == "steady":
        run = _run("chain", steady_state=True, t_span=(0, 200))
    elif case == "no_source":
        run = Simulator(_sourceless(), method="ode").run(t_span=(0, 2), n_points=3)
    elif case == "fd_jacobian":
        run = Simulator(examples.load("chain", format="sbml"), method="ode", jacobian="fd").run(
            t_span=(0, 20), n_points=21
        )
    else:
        run = _run()
    spent, spare = _budget_spent_and_not(run, name)
    # A model built with no source cannot be made again: each check that
    # needed a rerun is unsupported (issue #2013). Either way, not a timeout.
    assert spare["status"] in ("skip", "unsupported"), spare
    assert (spent["status"], spent["note"]) == (spare["status"], spare["note"])


def test_a_build_without_klu_skips_the_linear_solver_check_whatever_the_budget(monkeypatch):
    # The build says KLU cannot run, without a rerun: the same skip with the
    # budget spent as with time to spare, not a timeout.
    from bngsim import _simulator

    monkeypatch.setattr(_simulator, "_HAS_KLU", False)
    run = _run()
    assert run.record["backend"]["linear_solver"] == "dense"
    spent, spare = _budget_spent_and_not(run, "linear_solver")
    assert spare["status"] == "skip" and "built without KLU" in spare["note"]
    assert (spent["status"], spent["note"]) == (spare["status"], spare["note"])


def test_a_required_check_on_a_run_that_cannot_be_made_again_is_told_so():
    # The note says why no rerun can be made; "it runs for an ODE run over two
    # or more time points" would describe the run it is.
    run = Simulator(_sourceless(), method="ode").run(t_span=(0, 2), n_points=3)
    rep = run.check(["grid"], require=["grid"])
    assert "grid is unsupported (no rerun:" in rep["next"]
    assert "it needs a run its record can make again" in rep["next"]
    assert "it runs for" not in rep["next"]


def test_a_spent_budget_stops_the_second_engine_before_it_loads_the_file(monkeypatch):
    # What the record says is said whatever the budget; reading the file and
    # loading the model again is work the budget stops.
    loads = []
    real = bngsim.Model.load

    def load(*a, **kw):
        loads.append(a)
        return real(*a, **kw)

    run = _run()
    monkeypatch.setattr(bngsim.Model, "load", staticmethod(load))
    v = _by_name(run.check(["second_engine"], budget=1e-9))["second_engine"]
    assert v["status"] in ("timeout", "skip"), v  # skip: libRoadRunner not installed
    assert loads == []


def test_a_model_file_changed_after_the_load_is_a_skip_whatever_the_budget(tmp_path):
    # The file's bytes decide it, read before the budget is tested: the same
    # skip with the budget spent as with time to spare.
    import shutil

    path = tmp_path / "chain.xml"
    shutil.copy(examples.path("chain", "sbml"), path)
    run = Simulator(bngsim.Model.load(str(path)), method="ode").run(t_span=(0, 20), n_points=21)
    path.write_text(path.read_text() + "\n<!-- changed after the load -->\n")
    spent, spare = _budget_spent_and_not(run, "second_engine")
    assert spare["status"] == "skip", spare  # changed, or libRoadRunner not installed
    assert (spent["status"], spent["note"]) == (spare["status"], spare["note"])


def test_two_required_checks_that_timed_out_say_to_raise_the_budget_once():
    rep = _run().check(["tolerance"], require=["tolerance", "jacobian"], budget=1e-9)
    assert rep["required_not_passed"] == ["tolerance", "jacobian"]
    assert rep["next"].count("pass a larger budget=") == 1
    assert "jacobian is timeout" in rep["next"]


def test_a_check_that_applies_still_times_out():
    spent, spare = _budget_spent_and_not(_run(), "jacobian")
    assert spare["status"] == "pass" and spent["status"] == "timeout"


@pytest.mark.parametrize("bad", [True, 5, [1], ["tolerance", None], {"grid": 1}])
def test_require_of_the_wrong_type_is_a_typed_refusal(bad):
    with pytest.raises(bngsim.ArgumentTypeError, match=r"check\(require=\.\.\.\) takes a check"):
        _run().check(require=bad)


def test_require_of_nothing_asks_for_nothing():
    rep = _run().check(require=[])
    assert rep["required"] == [] and rep["ok"] is True


@pytest.mark.parametrize("bad", ["all", ["all"], ["tolerance", "all"]])
def test_require_refuses_all_which_no_run_could_meet(bad):
    with pytest.raises(UsageError, match="not 'all'"):
        _run().check(require=bad)


def test_every_check_says_what_would_make_it_run():
    """next tells a caller whose require= named a check that did not run what
    would make it run, from one table: a check added without an entry there
    would have no answer to give."""
    known = (*_check.DETERMINISTIC, *_check.SENSITIVITY, *_check.STOCHASTIC)
    assert set(_check.WHAT_RUNS_IT) == set(known)
    assert all(_check.WHAT_RUNS_IT[name].strip() for name in known)
    assert not any(_check.WHAT_RUNS_IT[name].endswith(".") for name in known)
    # And a status a required check can hold, other than skip and unsupported
    # (which did not run, so WHAT_RUNS_IT answers them), diff (a finding,
    # which the report's own sentence gives) and info (the replicates check's,
    # which require= refuses), has its own line.
    ran = set(_check._STATUSES) - {"pass", "skip", "unsupported", "diff", "info"}
    assert set(_check.WHAT_TO_DO) == ran
    assert all(_check.WHAT_TO_DO[s].strip() for s in ran)


# ─── Stochastic runs ─────────────────────────────────────────────────────────


def test_replicates_give_the_mean_its_spread_and_one_draws_z():
    sim = Simulator(examples.load("birth_death"), method="ssa")
    r = sim.run(t_span=(0, 10), n_points=11, seed=4)
    rep = r.check()
    (c,) = rep["checks"]
    assert c["name"] == "replicates" and c["status"] == "info" and c["n_replicates"] == 10
    (col,) = c["columns"]
    lasts = [float(r.rerun(seed=5 + i).observables["A"][-1]) for i in range(10)]
    sd = float(np.std(lasts, ddof=1))
    assert col["mean_last"] == pytest.approx(np.mean(lasts))
    assert col["sd_last"] == pytest.approx(sd)
    assert col["se_last"] == pytest.approx(sd / math.sqrt(10))
    assert col["run_last"] == r.observables["A"][-1]
    # The run is one draw, as each rerun is: its distance from the mean of ten
    # is spread by sd·sqrt(1 + 1/10), not by the mean's standard error, over
    # which a correct run's root-mean-square distance is about sqrt(11) of them.
    assert col["z"] == pytest.approx((col["run_last"] - col["mean_last"]) / (sd * math.sqrt(1.1)))
    assert c["value"] == pytest.approx(abs(col["z"])) and c["worst_column"] == "A"
    exact = examples.exact("birth_death", np.array([10.0]))["A"][0]
    assert abs(col["mean_last"] - exact) < 5 * col["se_last"] * math.sqrt(10)
    # The deterministic checks do not apply.
    rep = r.check("all")
    assert [x["name"] for x in rep["checks"]] == ["replicates"]
    (c,) = r.check("tolerance")["checks"]
    assert c["status"] == "unsupported" and "stochastic" in c["note"]


def test_a_stochastic_runs_report_is_not_ok_as_its_check_judges_nothing():
    # The replicates check reports numbers and judges nothing. Its status was
    # "pass", so the report said "OK: 1 passed" and ok was True, which a
    # caller reading ok or the status took for a check of the run.
    sim = Simulator(examples.load("birth_death"), method="ssa")
    r = sim.run(t_span=(0, 1), n_points=3, seed=1)
    rep = r.check()
    assert rep["check_version"] == _check.CHECK_VERSION == 2
    assert [c["status"] for c in rep["checks"]] == ["info"]
    assert rep["ok"] is False and rep["n_pass"] == 0 and rep["n_diff"] == 0
    assert rep["n_info"] == 1
    assert "judges nothing" in rep["next"] and "not checked" in rep["next"]
    head = str(rep).splitlines()[0]
    assert head.startswith("NOT OK: 0 passed") and "1 judged nothing" in head, head
    json.dumps(rep, allow_nan=False)
    # Beside a check that does not apply, it is still not ok, and says why.
    rep = r.check(["replicates", "tolerance"])
    assert [(c["name"], c["status"]) for c in rep["checks"]] == [
        ("tolerance", "unsupported"),
        ("replicates", "info"),
    ]
    assert rep["ok"] is False and "judges nothing" in rep["next"]


def test_a_correct_draws_z_is_an_ordinary_one():
    # Each run is a correct draw, so its z is about a t-statistic on 9 degrees
    # of freedom: past 2.262 in 5% of runs, with a median of 0.70. Over the
    # mean's standard error, as it was, a correct run's median was about 2.2
    # and a third of runs were past 3.25 (binding at seed 1 had 8.5, where its
    # z here is 2.6). Seeds 11 apart: no rerun is shared.
    sim = Simulator(examples.load("binding"), method="ssa")
    z = []
    for b in range(200):
        r = sim.run(t_span=(0, 10), n_points=11, seed=1 + 11 * b, start="initial")
        (c,) = r.check()["checks"]
        col = next(x for x in c["columns"] if x["name"] == "A")
        assert col["z"] is not None, col
        z.append(abs(col["z"]))
    z = np.array(z)
    assert np.mean(z > 2.262) < 0.12, np.mean(z > 2.262)
    assert 0.45 < np.median(z) < 1.0, np.median(z)


# ─── What it costs, and what it leaves ───────────────────────────────────────


def test_the_session_model_is_left_alone():
    m = examples.load("chain", format="sbml")
    sim = Simulator(m, method="ode")
    r = sim.run(t_span=(0, 5), n_points=6)
    state, params = m.get_state().copy(), {p: m.get_param(p) for p in m.param_names}
    r.check("all")
    assert np.array_equal(m.get_state(), state)
    assert {p: m.get_param(p) for p in m.param_names} == params


def test_a_budget_reports_what_did_not_fit():
    r = _run()
    rep = r.check("all", budget=1e-9)
    assert [c["name"] for c in rep["checks"]] == list(_check.DETERMINISTIC)
    timed = [c for c in rep["checks"] if c["status"] == "timeout"]
    assert timed and all("budget" in c["note"] for c in timed)
    assert rep["ok"] is False


# ─── The review's cases ──────────────────────────────────────────────────────


def test_a_small_species_is_judged_on_its_own_scale(monkeypatch):
    # A at 1000 beside X at 1e-2: a path that has X 100x off must fail, though
    # X is 1e-5 of the largest value.
    m = bngsim.Model.from_antimony_string("A -> B; k*A; X -> Y; k*X; A = 1000; X = 0.01; k = 0.5")
    r = Simulator(m, method="ode").run(t_span=(0, 5), n_points=11, rtol=1e-6, atol=1e-12)
    names = r.species_names
    jx = names.index("X")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, jx] *= 100
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    (c,) = r.check("jacobian")["checks"]
    assert c["status"] == "diff" and c["worst_column"] == "X", c


def test_a_run_unconverged_in_small_units_fails_the_tolerance_check():
    # Robertson's problem at nanomolar scale, at rtol 0.1: the run is far off,
    # and its species sit under the scalar atol of 1e-8. Judged at the atol the
    # run applied to each species, the tolerance check fails.
    m = bngsim.Model.from_antimony_string(
        "y1 -> y2; 0.04*y1; y2 + y2 -> y3 + y2; 3e16*y2*y2; y2 + y3 -> y1 + y3; 1e13*y2*y3;"
        " y1 = 1e-9; y2 = 0; y3 = 0"
    )
    with pytest.warns(bngsim.AtolScaleWarning):
        r = Simulator(m, method="ode").run(t_span=(0, 40), n_points=41, rtol=0.1)
    rep = r.check()
    assert _by_name(rep)["tolerance"]["status"] == "diff", rep
    assert rep["ok"] is False


def test_a_steady_state_run_compares_where_it_stopped():
    r = Simulator(examples.load("chain", format="sbml"), method="ode").run(
        t_span=(0, 2000), n_points=21, steady_state=True
    )
    rep = r.check("all")
    by = _by_name(rep)
    assert by["grid"]["status"] == "unsupported"
    for name in ("tolerance", "jacobian"):
        assert by[name]["status"] == "pass", by[name]
    assert rep["ok"] is True


def test_a_run_on_a_difference_quotient_jacobian_skips_that_check():
    r = Simulator(examples.load("chain", format="sbml"), method="ode", jacobian="fd").run(
        t_span=(0, 20), n_points=21
    )
    assert r.record["backend"]["jacobian"] == "difference_quotient"
    (c,) = r.check("jacobian")["checks"]
    assert c["status"] == "skip"
    assert r.check(["tolerance", "jacobian"])["ok"] is True


def test_the_second_engine_runs_from_a_saved_set_and_skips_a_saved_run():
    # A species set and then saved is the initial state reset() returns to,
    # and libRoadRunner is given it, as it is a set start (issue #2014); it
    # used to be a skip. A state a run left and then saved is still one.
    pytest.importorskip("roadrunner")
    m = examples.load("chain", format="sbml")
    m.set_concentration("A", 3.0)
    m.save_concentrations()
    m.reset()
    r = Simulator(m, method="ode").run(t_span=(0, 5), n_points=6)
    assert r.started_from == "initial" and r.record["run"]["concentrations_set"] == {"A": 3.0}
    (c,) = r.check("second_engine")["checks"]
    assert c["status"] == "pass" and c["applied"]["concentrations"] == {"A": 3.0}, c
    m = examples.load("chain", format="sbml")
    Simulator(m, method="ode").run(t_span=(0, 1), n_points=3)
    m.save_concentrations()
    m.reset()
    r = Simulator(m, method="ode").run(t_span=(0, 5), n_points=6)
    assert r.started_from == "initial" and r.record["run"]["concentrations_set"] is None
    (c,) = r.check("second_engine")["checks"]
    assert c["status"] == "skip" and "file's initial state" in c["note"], c


def test_a_partial_budget_is_not_ok(monkeypatch):
    # The tolerance check finishes; the budget runs out before the grid.
    real = _check._Context.check_grid

    def slow(self):
        self.deadline = 0.0  # spent
        return real(self)

    monkeypatch.setattr(_check._Context, "check_grid", slow)
    rep = _run().check(["tolerance", "grid"], budget=60)
    assert [c["status"] for c in rep["checks"]] == ["pass", "timeout"]
    assert rep["ok"] is False and "budget ran out before grid" in rep["next"]
    with pytest.raises(UsageError):
        _run().check(budget=True)


def test_replicate_seeds_wrap_and_are_listed():
    sim = Simulator(examples.load("birth_death"), method="ssa")
    r = sim.run(t_span=(0, 1), n_points=3, seed=2**31 - 3)
    (c,) = r.check(replicates=3)["checks"]
    assert c["seeds"] == [2**31 - 2, 0, 1]
    assert "2147483646, ..., 1" in c["note"]


def test_a_steady_state_run_is_compared_by_its_last_state_alone(monkeypatch):
    # A rerun that reached the steady state in fewer output rows, at the same
    # state, agrees.
    r = Simulator(examples.load("chain", format="sbml"), method="ode").run(
        t_span=(0, 2000), n_points=21, steady_state=True
    )
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("jacobian") == "fd":
            out = copy.copy(out)
            out._species = np.asarray(out._species, dtype=float)[-1:]
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    (c,) = r.check("jacobian")["checks"]
    assert c["status"] == "pass", c


def test_a_runs_own_timeout_still_bounds_its_reruns(monkeypatch):
    seen = []
    real = Result.rerun

    def rerun(self, **changes):
        seen.append(changes.get("timeout"))
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    _run(timeout=5.0).check("tolerance", budget=600)
    assert seen and all(t is not None and t <= 5.0 for t in seen)


@pytest.mark.parametrize("off, status", [(1.05, "pass"), (1.2, "diff")])
def test_a_species_not_converged_is_judged_on_its_scatter_and_the_runs_scale(
    monkeypatch, off, status
):
    # B moves 1% at the tighter tolerance (made so): it is not converged at
    # the run's own, so it is held only to ten times that move or the run's
    # whole scale, whichever is larger. 5% off is within it; 20% is past even
    # that, a finding (#1887: left out, a path that blew up in B passed).
    r = _run()
    jb = r.species_names.index("B")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol") == pytest.approx(1e-9) or changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, jb] *= 1.01 if "rtol" in changes else off
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check(["tolerance", "jacobian"])
    tol, jac = rep["checks"]
    assert tol["status"] == "diff" and tol["worst_column"] == "B"
    assert jac["status"] == status and jac["n_not_judged"] == 1, jac
    assert "not converged at the run's tolerance, judged on the run's whole scale" in jac["note"]


def test_a_species_not_converged_that_goes_non_finite_fails_the_check(monkeypatch):
    r = _run()
    jb = r.species_names.index("B")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol") == pytest.approx(1e-9) or changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            if "rtol" in changes:
                sp[:, jb] *= 1.01
            else:
                sp[5:, jb] = np.nan
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    (_, jac) = r.check(["tolerance", "jacobian"])["checks"]
    assert jac["status"] == "diff" and jac["worst_column"] == "B", jac


def _trace_model(eps: float) -> bngsim.Model:
    # A decays into B; a slow leak at eps*A makes I, a trace species degraded
    # fast, which feeds a trace Z -> W chain.
    return bngsim.Model.from_antimony_string(
        "J1: A -> B; 0.1*A; J2: A -> A + I; eps*A; J3: I -> ; 50*I; J4: I -> Z; 1*I;"
        f" J5: Z -> W; 1*Z; J6: W -> ; 1*W; A = 100; eps = {eps}"
    )


@pytest.mark.parametrize("eps, rtol", [(1e-6, 1e-8), (1e-6, 1e-4), (1e-9, 1e-8), (1e-15, 1e-8)])
def test_trace_species_raise_no_spurious_finding(eps, rtol):
    # The review's case: trace species at tens to hundreds of atol, whose
    # solver noise read as a path disagreement or an unconverged run.
    r = Simulator(_trace_model(eps), method="ode").run(t_span=(0, 30), n_points=31, rtol=rtol)
    rep = r.check(["tolerance", "grid", "jacobian", "backend"])
    assert rep["ok"] is True, str(rep)
    assert rep["converged"] is True


def test_a_trace_species_is_counted_not_judged(monkeypatch):
    # I peaks near 2e-7, within 100 times its atol of 1e-8: not resolved by
    # the run. A path 10x off in I alone passes, and the report names I.
    r = Simulator(_trace_model(1e-7), method="ode").run(t_span=(0, 30), n_points=31)
    ji = r.species_names.index("I")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, ji] *= 10
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check("jacobian")
    (c,) = rep["checks"]
    assert c["status"] == "pass" and c["n_trace"] >= 1 and "atol of zero" in c["note"]
    assert "I" in rep["not_resolved"] and "I" in rep["next"]
    n = rep["n_not_resolved"]
    assert str(rep).startswith(f"OK: 1 passed, 0 moved the answer, {n} species not resolved")


def test_an_unconverged_run_is_not_ok_whichever_checks_ran(monkeypatch):
    # Only the jacobian check asked for, on a run whose B moves 1% when the
    # tolerance is tightened: the path passes on the other columns, but the
    # report is not ok, and says why.
    r = _run()
    jb = r.species_names.index("B")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol") == pytest.approx(1e-9):
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, jb] *= 1.01
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check("jacobian")
    assert rep["checks"][0]["status"] == "pass"
    assert rep["converged"] is False and rep["ok"] is False
    assert "not converged" in rep["next"]


def test_a_trace_species_moving_at_a_tighter_tolerance_is_not_a_finding(monkeypatch):
    # I is within 100 atol of zero: doubled in the tighter run, it is still
    # not resolved, and the tolerance check passes, naming it.
    r = Simulator(_trace_model(1e-7), method="ode").run(t_span=(0, 30), n_points=31)
    ji = r.species_names.index("I")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if "rtol" in changes:
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, ji] *= 2
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check("tolerance")
    (c,) = rep["checks"]
    assert c["status"] == "pass" and c["n_trace"] >= 1, c
    assert rep["converged"] is True and rep["ok"] is True


def test_a_small_species_the_run_resolves_is_judged_beside_a_large_pool(monkeypatch):
    # The review's case: nanomolar Robertson beside an unused pool at 1e-3. The
    # run holds y2 and y3 to their own tiny atols, so they are judged, however
    # small beside the pool: a path 100x off in y3 fails.
    m = bngsim.Model.from_antimony_string(
        "y1 -> y2; 0.04*y1; y2 + y2 -> y3 + y2; 3e16*y2*y2; y2 + y3 -> y1 + y3; 1e13*y2*y3;"
        " y1 = 1e-9; y2 = 0; y3 = 0; species ATP; ATP = 1e-3"
    )
    r = Simulator(m, method="ode").run(t_span=(0, 40), n_points=41)
    j3 = r.species_names.index("y3")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, j3] *= 100
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check("jacobian")
    assert "y3" not in rep["not_resolved"]
    assert rep["checks"][0]["status"] == "diff" and rep["checks"][0]["worst_column"] == "y3"


def test_a_species_two_hundred_atol_from_zero_is_judged(monkeypatch):
    # I peaks near 2e-6, 200 times its atol of 1e-8: resolved, so a path 10x
    # off in I alone fails.
    r = Simulator(_trace_model(1e-6), method="ode").run(t_span=(0, 30), n_points=31)
    ji = r.species_names.index("I")
    assert 100 * 1e-8 < np.asarray(r.species)[:, ji].max() < 1e3 * 1e-8
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, ji] *= 10
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check("jacobian")
    assert "I" not in rep["not_resolved"]
    assert rep["checks"][0]["status"] == "diff" and rep["checks"][0]["worst_column"] == "I"


def test_a_run_that_cannot_be_made_again_is_unsupported_not_an_exception(monkeypatch):
    # A network-free run, a stop condition: rerun() refuses by design, and a
    # check that would rerun it does not apply.
    def refuse(self, **changes):
        raise bngsim.BngsimError("a network-free run is not made again", code="rerun.unsupported")

    sim = Simulator(examples.load("birth_death"), method="ssa")
    r = sim.run(t_span=(0, 1), n_points=3, seed=1)
    monkeypatch.setattr(Result, "rerun", refuse)
    rep = r.check()
    (c,) = rep["checks"]
    assert c["status"] == "unsupported" and "no rerun" in c["note"], c
    assert rep["ok"] is False and "No check could run" in rep["next"]


def test_the_per_species_atol_is_matched_by_name_where_the_state_holds_more(tmp_path):
    # A parameter an event promotes joins the state: 3 atols for 2 species.
    # Matched by name, A keeps its own 1e-14; by length alone, every species
    # took the scalar ceiling. A saved and loaded Result has no state names:
    # its species come first, so the vector's prefix.
    import antimony

    antimony.clearPreviousLoads()
    assert (
        antimony.loadAntimonyString(
            "model m\nA = 1e-6; B = 1; k = 1; J0: A -> ; k*A; J1: B -> ; 0.1*B;"
            " E1: at time > 1: k = 2;\nend"
        )
        >= 0
    )
    path = tmp_path / "promoted.xml"
    path.write_text(antimony.getSBMLString("m"))
    r = bngsim.Simulator(bngsim.Model.load(str(path))).run(
        t_span=(0, 5), n_points=11, rtol=1e-8, atol=1e-10
    )
    per = r.record["run"]["atol"]["per_species"]
    assert len(per) == 3 and list(r.state_names) == ["A", "B", "k"]
    got = _check.column_atols(r, ["A", "B"], per, 1e-10)
    assert got.tolist() == pytest.approx([1e-14, 1e-10])
    assert _check.column_atols(r, ["B"], per, 1e-10).tolist() == pytest.approx([1e-10])
    assert _check.column_atols(r, ["A", "Q"], per, 1e-10).tolist() == pytest.approx([1e-14, 1e-10])
    assert _check.column_atols(r, ["A", "B"], None, 1e-10).tolist() == [1e-10, 1e-10]
    # no state names (a loaded or stacked Result): the prefix
    assert _check.column_atols(object(), ["A", "B"], per, 1e-10).tolist() == pytest.approx(
        [1e-14, 1e-10]
    )
    ctx = _check._Context(r, r.record, None)
    assert ctx.atols.tolist() == pytest.approx([1e-14, 1e-10])


def test_a_path_within_the_runs_spread_at_its_tolerance_is_not_a_finding(monkeypatch):
    # Issue #1887: a run whose own error is small by luck has a small drift at
    # the tighter tolerance, and a correct path that errs as a run at this
    # tolerance does read as a DIFF against it. The run at twice the tolerance
    # 1e-4 off says how far a correct run strays here: a path 2e-5 off, past
    # 1e3·(atol + rtol·peak) alone, is within ten times half that.
    r = _run()
    _perturbing(monkeypatch, lambda c: c.get("jacobian") == "fd", 1 + 2e-5)
    (c,) = r.check("jacobian")["checks"]
    assert c["status"] == "diff", c  # the tighter run's drift alone: a finding
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol") == pytest.approx(2e-8) or changes.get("jacobian") == "fd":
            f = 1 + 1e-4 if changes.get("rtol") == pytest.approx(2e-8) else 1 + 2e-5
            out = copy.copy(out)
            out._species = np.asarray(out._species, dtype=float) * f
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    (c,) = r.check("jacobian")["checks"]
    assert c["status"] == "pass", c


def test_spread_reads_half_the_move_at_twice_the_tolerance():
    tight = np.array([1e-6, 1e-3, 0.0])
    loose = np.array([1e-4, 1e-4, np.inf])
    assert _check.spread(tight, loose).tolist() == [5e-5, 1e-3, 0.0]  # inf says nothing
    assert _check.spread(tight, None) is tight
    # a looser run not converged itself widens a column by at most 1e-3 of its
    # peak: clamped, not discarded, so there is no cliff at the cap
    peak = np.array([1.0, 1.0, 1.0])
    got = _check.spread(tight, np.array([1e-2, 1e-4, 1e-4]), peak).tolist()
    assert got == pytest.approx([1e-3, 1e-3, 5e-5])
    assert _check.SPREAD_FACTOR == 2.0


def test_a_column_the_run_does_not_resolve_is_held_to_the_runs_whole_scale():
    # Column 1 peaks at 1e-8, within 100 times its atol: its allowance and its
    # scale are those of a column at the largest peak (100), so 1e-6 there is
    # 1e-8 of that scale and under 1e-3 of its allowance, not 100 of its own.
    d = np.array([0.0, 1e-6])
    peak = np.array([100.0, 1e-8])
    atol = np.array([1e-8, 1e-8])
    ratio, rel = _check.path_margins(d, peak, atol, 1e-8, np.zeros(2), np.ones(2, dtype=bool))
    assert rel[1] == pytest.approx(1e-8)
    assert ratio[1] == pytest.approx(1e-6 / 1.01e-3, rel=1e-6)


def test_a_species_at_zero_that_departs_in_a_rerun_fails_the_check(monkeypatch):
    # I sits within its atol of zero (eps = 1e-15): not resolved, and its
    # noise is no finding. A rerun on which it reaches 1.0, beside A at 100,
    # is one: the run's whole scale allows about 1e-3.
    r = Simulator(_trace_model(1e-15), method="ode").run(t_span=(0, 30), n_points=31)
    ji = r.species_names.index("I")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("jacobian") == "fd":
            out = copy.copy(out)
            sp = np.asarray(out._species, dtype=float).copy()
            sp[:, ji] = 1.0
            out._species = sp
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check("jacobian")
    (c,) = rep["checks"]
    assert "I" in rep["not_resolved"]
    assert c["status"] == "diff" and c["worst_column"] == "I", c


# ─── A column whose points fall on its zeros (issue #1926) ─────────────────

OSC = """
model osc
  J1: -> x; w*y
  J2: -> y; -w*x
  w = 3.141592653589793
  x = 1; y = 0
end
"""


def _osc(**kw) -> Result:
    # x = cos(πt), y = -sin(πt): y is 0 at every integer time.
    model = bngsim.Model.from_antimony_string(OSC)
    return Simulator(model, **kw.pop("sim", {})).run(**{"t_span": (0, 100), "n_points": 101, **kw})


def _tol(r: Result, *others: str) -> dict:
    return next(c for c in r.check(["tolerance", *others])["checks"] if c["name"] == "tolerance")


def test_a_column_sampled_at_its_zeros_is_judged_on_the_values_beside_each_point():
    # y's peak at the run's points is its integration error, and its move
    # there 0.84 of it; beside every point it reaches 1, and the run is right
    # to 2e-5 of that.
    v = _tol(_osc())
    assert v["status"] == "pass", v
    assert v["n_between"] == 1, v
    assert v["value_100"] < _check.TOLERANCE_MOVE, v
    assert "beside each point" in v["note"]


def test_the_verdict_on_such_a_column_is_the_same_beside_the_grid_check():
    r = _osc()
    alone, beside = _tol(r), _tol(r, "grid")
    for key in ("status", "value", "value_100", "n_between"):
        assert alone[key] == beside[key], (key, alone, beside)


def test_a_column_off_on_the_scale_it_moves_on_is_still_a_diff():
    # 1e-2 of y's peak between the points, added at the points: past the bound
    # on that scale too.
    r = _osc()
    out = copy.copy(r)
    x = np.asarray(r._species, dtype=float).copy()
    x[:, r.species_names.index("y")] += 1e-2
    out._species = x
    v = _tol(out)
    assert v["status"] == "diff" and v["worst_column"] == "y", v


def test_sample_times_on_the_zeros_are_judged_between_them_too():
    v = _tol(_osc(sample_times=[float(t) for t in range(101)], t_span=None, n_points=None))
    assert v["status"] == "pass" and v["n_between"] == 1, v


def test_where_the_denser_run_raises_the_peak_at_the_points_stands(monkeypatch):
    real = Result.rerun

    def rerun(self, **changes):
        if "n_points" in changes:
            from bngsim._exceptions import SimulationError

            raise SimulationError("did not converge", code="sim.failed")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _tol(_osc())
    assert v["status"] == "diff" and v["n_between"] == 0, v


SPIKE = """
model spike
  J1: -> x; w*y
  J2: -> y; -w*x
  w = 3.3
  x = 1; y = 0
  E1: at (time > 0.5): x = x*1000, y = y*1000
  E2: at (time > 0.75): x = x/1000, y = y/1000
end
"""


def test_a_spike_between_two_points_excuses_no_other_point():
    # Between t = 0 and 1 the columns are a thousand times their size at any
    # point; at every point the run is 22% off at rtol 1e-4. Judged on the
    # largest value beside each point, the points far from the spike are
    # judged on their own scale, and the run is a diff, as on main.
    model = bngsim.Model.from_antimony_string(SPIKE)
    r = Simulator(model).run(t_span=(0, 1000), n_points=1001, rtol=1e-4)
    v = _tol(r)
    assert v["status"] == "diff" and v["value"] > 0.1 and v["n_between"] == 0, v


def test_a_budget_out_before_the_denser_run_is_a_timeout(monkeypatch):
    # Without it a column past the bound cannot be told from one sampled at its
    # zeros: the check does not say "tighten the tolerance" on a guess.
    def out(self):
        raise _check._Out

    monkeypatch.setattr(_check._Context, "fine_run", out)
    v = _tol(_osc())
    assert v["status"] == "timeout" and "8x the points" in v["note"], v
    # A column near zero at its points is decided by that run too (#1974).
    v = _tol(_osc(t_span=(0, 10), n_points=11))
    assert v["status"] == "timeout" and "near zero" in v["note"], v
    # A run with neither needs it for no verdict.
    assert _tol(_osc(t_span=(0, 10), n_points=101))["status"] == "pass"


def test_a_denser_run_that_raises_is_made_once_and_named(monkeypatch):
    tried = []
    real = Result.rerun

    def rerun(self, **changes):
        if "n_points" in changes:
            tried.append(changes["n_points"])
            from bngsim._exceptions import SimulationError

            raise SimulationError("did not converge", code="sim.failed")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = _osc().check(["tolerance", "grid"])
    by = {c["name"]: c for c in rep["checks"]}
    assert len(tried) == 1, tried
    assert by["tolerance"]["status"] == "diff" and "did not converge" in by["tolerance"]["note"]
    assert by["grid"]["status"] == "exception"


def test_the_grid_check_reads_a_column_judged_beside_its_points_on_that_scale():
    rep = _osc().check(["tolerance", "grid"])
    assert all(c["status"] == "pass" for c in rep["checks"]), rep["checks"]


def test_only_the_columns_past_the_bound_are_judged_beside_their_points():
    # x is sampled at its peaks and moves 2e-5 there: its move stays the one
    # on its peak at the run's points; only y, past the bound, is rejudged.
    r = _osc()
    ctx = _check._Context(r, r.record, None)
    assert ctx._ensure_drift() is None
    d, peak = _check.differences(ctx._view(ctx.tight), ctx.x)
    plain = _check.moves(d, peak, ctx.atols)
    i = r.species_names.index("x")
    assert ctx.moved[i] == plain[i]
    assert ctx.rescaled is not None and list(ctx.rescaled) == [False, True]


def test_a_path_on_a_column_judged_beside_its_points_has_that_scale_s_allowance():
    # A difference of 3e-5 of y's amplitude: 0.54 of the allowance of y's
    # scale beside its points, 1.2 of the one its peak at the points (its
    # integration error) would give it.
    r = _osc()
    ctx = _check._Context(r, r.record, None)
    assert ctx._ensure_drift() is None
    x = np.asarray(ctx.x, dtype=float).copy()
    x[:, r.species_names.index("y")] += 3e-5
    assert ctx.compare_x("grid", x, {})["status"] == "pass"


def test_the_report_counts_columns_judged_beside_their_points_and_says_what_to_do():
    rep = _osc().check(["tolerance"])
    assert rep["ok"] and rep["n_between"] == 1, rep
    assert "rerun with more points" in rep["next"]
    assert "judged between the run's points" in str(rep)
    assert _osc(t_span=(0, 10), n_points=101).check(["tolerance"])["n_between"] == 0


# ─── A column near zero at its points, large between them (issue #1974) ────


def test_a_column_near_zero_only_at_its_points_is_resolved_and_judged():
    # At rtol 1e-8, T = 10, y's values at the integer times are within 100 of
    # its atol of zero, but it reaches 1 between them: not a column the run
    # fails to resolve, so it is judged, point by point, and passes.
    rep = _osc(t_span=(0, 10), n_points=11, rtol=1e-8).check()
    assert rep["ok"] and rep["not_resolved"] == [] and rep["n_between"] == 1, rep
    assert "stays within" not in rep["next"] and "more points" in rep["next"]


def test_an_error_main_named_not_resolved_is_now_judged(monkeypatch):
    # An oscillation of amplitude 1e-5 at an atol of 1e-8, sampled at its
    # zeros: within 100 atol at the points, 1000 atol between them. The rerun
    # at rtol/10 puts y 5e-6 (500 atol) from the run at every point: on its
    # points main named y not resolved and did not judge it; judged on the
    # values beside them, past the 100-atol band, it is the worst column.
    small = OSC.replace("x = 1; y = 0", "x = 1e-5; y = 0")
    r = Simulator(bngsim.Model.from_antimony_string(small)).run(
        t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8]
    )
    jy = r.species_names.index("y")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol") == pytest.approx(1e-9) and "n_points" not in changes:
            out = copy.copy(out)
            x = np.asarray(out._species, dtype=float).copy()
            x[:, jy] += 5e-6
            out._species = x
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    rep = r.check(["tolerance"])
    v = rep["checks"][0]
    assert v["status"] == "diff" and v["worst_column"] == "y", v
    assert "y" not in rep["not_resolved"], rep


def test_noise_inside_the_band_at_a_point_beside_a_small_pulse_is_no_finding():
    # The review's case (BIOMD0000000338 over 1000 s): a pulse about 200 atol
    # high between t = 0 and t = 1, and the run 2 and 50 atol off at t = 1,
    # right beside it, where the truth is about 0. Inside the band the run
    # does not resolve at its points: no finding, at that point or after it.
    r = Simulator(
        bngsim.Model.from_antimony_string("J1: A -> X; 20*A; J2: X -> ; 20*X; A = 1e-5; X = 0")
    ).run(t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8])
    jx = r.species_names.index("X")
    for rows, by in ((1, 2e-8), (1, 5e-7), (slice(1, None), 5e-7)):
        out = copy.copy(r)
        x = np.asarray(r._species, dtype=float).copy()
        x[rows, jx] += by
        out._species = x
        rep = out.check(["tolerance"])
        assert rep["ok"] and "X" not in rep["not_resolved"] and rep["n_between"] == 1, rep


def test_a_column_between_the_bands_at_a_loose_rtol_stays_not_resolved():
    # At rtol 0.05 a pulse about 50 atol high between t = 0 and t = 1, near
    # zero at the points, is "resolved" by the rtol share alone; within 100
    # atol everywhere, no difference at its points could ever count: it stays
    # named, not counted as judged.
    r = Simulator(
        bngsim.Model.from_antimony_string("J1: A -> X; 20*A; J2: X -> ; 20*X; A = 1.5e-6; X = 0")
    ).run(t_span=(0, 10), n_points=11, rtol=0.05, atol=[1e-8, 1e-8])
    rep = r.check(["tolerance"])
    assert "X" in rep["not_resolved"] and rep["n_between"] == 0, rep


def test_a_column_near_zero_between_its_points_too_stays_not_resolved():
    # I peaks near 2e-7 everywhere, within 100 of its atol of 1e-8: the run at
    # 8x the points shows it near zero between them too.
    r = Simulator(_trace_model(1e-7), method="ode").run(t_span=(0, 30), n_points=31)
    rep = r.check()
    assert "I" in rep["not_resolved"], rep
    assert "at the run's points and between them" in rep["next"]


def test_where_the_denser_run_is_not_made_next_says_only_what_the_points_show(monkeypatch):
    def out(self):
        raise _check._Out

    monkeypatch.setattr(_check._Context, "fine_run", out)
    # The jacobian check alone: no verdict needs that run, so the report
    # stands, and names y on what the points show, saying why that is all.
    # (Here the 8x run alone is out of budget, as no real budget makes it: it
    # shows the wording, not a state a run reaches.)
    rep = _osc(t_span=(0, 10), n_points=11, rtol=1e-8).check(["jacobian"])
    assert rep["not_resolved"] == ["y"], rep
    assert "at the run's points (the run at 8x the points" in rep["next"]
    assert "was not made: the budget ran out" in rep["next"] and "more points" in rep["next"]


def test_next_names_why_the_values_between_the_points_were_not_seen(monkeypatch):
    from bngsim._exceptions import SimulationError

    def raised(self):
        raise SimulationError("did not converge", code="sim.failed")

    monkeypatch.setattr(_check._Context, "fine_run", raised)
    rep = _osc(t_span=(0, 10), n_points=11, rtol=1e-8).check(["tolerance"])
    assert rep["not_resolved"] == ["y"], rep
    assert "raised: SimulationError" in rep["next"], rep["next"]
    assert "raised (SimulationError" in rep["checks"][0]["note"], rep["checks"][0]["note"]


def test_a_pulse_between_points_then_a_quiet_tail_judges_the_tail_by_its_floor():
    # BIOMD0000000338's VIIIa: X peaks near 0.2 between t = 0 and t = 1, then
    # decays to within a few atol of zero. The run differs from its rerun by
    # 5 atol on that tail: noise inside the 100-atol floor, not 50% of a peak
    # the points sample as noise. Judged on the values beside the points, X is
    # resolved and passes; 10% of the pulse at t = 1 is still a diff.
    r = Simulator(
        bngsim.Model.from_antimony_string("J1: A -> X; 20*A; J2: X -> ; 20*X; A = 1; X = 0")
    ).run(t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8])
    jx = r.species_names.index("X")

    def shifted(rows, by):
        out = copy.copy(r)
        x = np.asarray(r._species, dtype=float).copy()
        x[rows, jx] += by
        out._species = x
        return out

    rep = shifted(slice(2, None), 5e-8).check(["tolerance"])
    assert rep["ok"] and "X" not in rep["not_resolved"] and rep["n_between"] == 1, rep
    assert rep["checks"][0]["value_100"] <= _check.TOLERANCE_MOVE, rep
    # The path checks read X's difference on what it reaches between its
    # points, not on its noise at them.
    (grid,) = shifted(slice(2, None), 5e-8).check(["grid"])["checks"]
    assert grid["status"] == "pass" and grid["value"] < 1e-2, grid
    bad = shifted(1, 0.02).check(["tolerance"])["checks"][0]
    assert bad["status"] == "diff" and bad["worst_column"] == "X", bad


@pytest.mark.parametrize(
    ("off", "status"), [(2e-6, "diff"), (1.01e-6, "diff"), (1.0005e-6, "pass")]
)
def test_a_quiet_tail_the_rerun_puts_past_the_band_is_a_diff(monkeypatch, off, status):
    # The second review's case: X's pulse reaches 0.2 between t = 0 and t = 1;
    # the reruns put its tail 200 atol away at 9 of 11 points. Each point is
    # judged past the band over the larger of the band and what X reaches
    # beside it, so the pulse excuses no point in the tail: 101 atol is 1% of
    # the band, a diff; 100.05 atol is 5e-4 of it, a pass.
    r = Simulator(
        bngsim.Model.from_antimony_string("J1: A -> X; 20*A; J2: X -> ; 20*X; A = 1; X = 0")
    ).run(t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8])
    jx = r.species_names.index("X")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if "rtol" in changes and "n_points" not in changes:
            out = copy.copy(out)
            x = np.asarray(out._species, dtype=float).copy()
            x[2:, jx] += off
            out._species = x
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    v = r.check(["tolerance"])["checks"][0]
    assert v["status"] == status and (status == "pass" or v["worst_column"] == "X"), v


def test_a_timeout_before_the_denser_run_does_not_call_a_column_not_resolved(monkeypatch):
    def out(self):
        raise _check._Out

    monkeypatch.setattr(_check._Context, "fine_run", out)
    rep = _osc(t_span=(0, 10), n_points=11, rtol=1e-8).check(["tolerance"])
    v = rep["checks"][0]
    assert v["status"] == "timeout" and "not judged, near zero at the run's points: y" in v["note"]
    assert rep["not_resolved"] == [] and rep["n_not_resolved"] == 0 and not rep["ok"], rep
