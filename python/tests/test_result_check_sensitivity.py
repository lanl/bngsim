"""``Result.check()`` of a run's forward sensitivities (issue #1893).

``"sensitivity"`` judges the sensitivities of the tolerance check's run, a
tenth of the tolerance, series by series; ``"sensitivity_fd"`` makes a
difference quotient of runs with the sensitivities off. The oracle is a closed
form: for ``A' = -kA``, ``dA/dk = -t·A0·e^{-kt}``, ``dA/dA0 = e^{-kt}``. A
wrong sensitivity is made to order in two ways: a run whose sensitivities are
off and its reruns' are not (a solve that is not converged, which the
tolerance tier sees), and every sensitivity solve off the same way (a wrong
right-hand side or seed, which only the quotient sees, as its runs compute
no sensitivities).
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import Model, Result, Simulator, _check, _check_sensitivity, _rerun, examples

DECAY = {"k": 0.5, "A0": 100.0}


def _decay(**kw) -> Result:
    sim = Simulator(
        examples.load("decay", format="net"),
        method="ode",
        sensitivity_params=kw.pop("params", ["k", "A0"]),
        sensitivity_ic=kw.pop("ic", ["A()"]),
    )
    return sim.run(**{"t_span": (0, 10), "n_points": 11, **kw})


def _by_name(report: dict) -> dict[str, dict]:
    return {c["name"]: c for c in report["checks"]}


def _scaled(r: Result, column: int, factor: float) -> Result:
    """*r* with one parameter column of its sensitivities scaled."""
    out = copy.copy(r)
    s = np.asarray(r._sensitivities, dtype=float).copy()
    s[:, :, column] *= factor
    out._sensitivities = s
    return out


def _every_solve_off(monkeypatch, column: int, factor: float) -> None:
    """Every sensitivity solve's column *column* scaled by *factor*, as a wrong
    right-hand side or seed would make it: the run's and its reruns' alike."""
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params) > column:
            return _scaled(out, column, factor)
        return out

    monkeypatch.setattr(Simulator, "run", run)


# ─── Which checks run ────────────────────────────────────────────────────────


def test_the_closed_form_holds_and_both_tiers_pass_on_a_correct_run():
    r = _decay()
    t = np.asarray(r.time)
    s = np.asarray(r._sensitivities)
    exact_k = -t * DECAY["A0"] * np.exp(-DECAY["k"] * t)
    assert np.allclose(s[:, 0, 0], exact_k, rtol=1e-6, atol=1e-8)
    assert np.allclose(s[:, 0, 1], np.exp(-DECAY["k"] * t), rtol=1e-6, atol=1e-10)
    assert np.allclose(np.asarray(r._sensitivities_ic)[:, 0, 0], np.exp(-DECAY["k"] * t))
    rep = r.check("all")
    by = _by_name(rep)
    assert by["sensitivity"]["status"] == "pass" and by["sensitivity_fd"]["status"] == "pass"
    assert by["sensitivity"]["value"] < 1e-6
    assert by["sensitivity_fd"]["n_judged"] == 3
    assert 0.0 < by["sensitivity_fd"]["allowance"] < 0.01
    assert {c["name"] for c in by["sensitivity_fd"]["columns"]} == {"k", "A0", "A()"}
    assert rep["ok"] is True
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


def test_the_default_set_adds_both_sensitivity_tiers_for_a_sensitivity_run_only():
    assert [c["name"] for c in _decay().check()["checks"]] == [
        "tolerance",
        "grid",
        "sensitivity",
        "sensitivity_fd",
    ]
    assert _check.DEFAULT_SENSITIVITY == ("sensitivity", "sensitivity_fd")
    plain = Simulator(examples.load("decay", format="net"), method="ode").run(
        t_span=(0, 10), n_points=11
    )
    assert [c["name"] for c in plain.check()["checks"]] == ["tolerance", "grid"]
    assert [c["name"] for c in plain.check("all")["checks"]] == list(_check.DETERMINISTIC)
    rep = plain.check(["sensitivity", "sensitivity_fd"])
    assert {c["status"] for c in rep["checks"]} == {"unsupported"}
    assert "computed no sensitivities" in rep["checks"][0]["note"]


def test_all_on_a_sensitivity_run_skips_the_interpreted_backend_rather_than_raising():
    # A rerun repeats the sensitivities, which only compiled code computes: a
    # codegen=False rerun is refused, which is no finding about the run.
    by = _by_name(_decay().check("all"))
    assert list(by) == [*_check.DETERMINISTIC, *_check.SENSITIVITY]
    assert by["backend"]["status"] == "skip", by["backend"]
    assert "compiled" in by["backend"]["note"]
    # The refusal the skip stands in for: if it goes, so should the skip.
    with pytest.raises(bngsim.UsageError, match="codegen=False"):
        _decay().rerun(codegen=False)


def test_a_run_stopped_at_a_steady_state_is_not_judged():
    r = _decay(steady_state=True, t_span=(0, 200))
    rep = r.check(["sensitivity", "sensitivity_fd"])
    assert {c["status"] for c in rep["checks"]} == {"unsupported"}
    assert "steady state" in rep["checks"][0]["note"]


# ─── The quotient is in the default set (issue #2010) ────────────────────────


def test_a_column_wrong_at_every_tolerance_makes_the_default_report_not_ok(monkeypatch):
    """Issue #2010: the tolerance tier reruns the same sensitivity code, so a
    column wrong the same way at every tolerance passes it. Issue #1937's
    column of exact zeros is one; a solve zeroed in the run and in every rerun
    alike stands in for it, so this case does not go away when #1937 is fixed.
    """
    _every_solve_off(monkeypatch, 0, 0.0)  # dA/dk is exact zeros, everywhere
    r = _decay()
    assert not np.any(np.asarray(r._sensitivities)[:, :, 0])
    rep = r.check()
    by = _by_name(rep)
    assert by["sensitivity"]["status"] == "pass"  # it cannot see this
    assert by["sensitivity_fd"]["status"] == "diff"
    assert rep["ok"] is False and "sensitivity_fd" in rep["next"]
    # Which is what the default set was before: the fix is that it now runs.
    was = r.check(["tolerance", "grid", "sensitivity"])
    assert was["ok"] is True, "the old default set saw nothing wrong"
    # And a caller who requires the quotient is told so in one key.
    asked = r.check(require=["sensitivity_fd"])
    assert asked["ok"] is False and asked["required_not_passed"] == ["sensitivity_fd"]


def test_a_genuinely_zero_column_passes():
    # A parameter no reaction reads: dA/dunused is exactly 0, and the quotient
    # is 0 too. The column is judged, not passed over.
    m = Model.from_antimony_string("J1: A -> ; k*A; A = 100; k = 0.5; unused = 3")
    r = Simulator(m, method="ode", sensitivity_params=["k", "unused"]).run(
        t_span=(0, 10), n_points=11
    )
    assert not np.any(np.asarray(r._sensitivities)[:, :, 1])
    rep = r.check()
    v = _by_name(rep)["sensitivity_fd"]
    assert v["status"] == "pass" and v["n_judged"] == 2 and v["not_judged"] == {}
    assert rep["ok"] is True


def test_issue_1937s_own_model_is_judged_before_and_after_its_fix(tmp_path):
    # The model issue #2010 was filed from: A0 = 2j is ExprTk's implicit
    # product, which the sensitivity readers miss, so dAtot/dj comes back as
    # exact zeros (#1937). Written to hold either way: while #1937 is open the
    # quotient is the only check that sees the zeros; once it is fixed the
    # column is 2*exp(-t/2) and the report is ok.
    path = tmp_path / "implicit.net"
    path.write_text(
        "begin parameters\n    1 j 2.0\n    2 A0 2j\n    3 kd 0.5\nend parameters\n"
        "begin species\n    1 A() A0\nend species\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
        "begin groups\n    1 Atot 1\nend groups\n",
        encoding="utf-8",
    )
    r = Simulator(Model.from_net(path), method="ode", sensitivity_params=["j"]).run(
        sample_times=[0, 1, 2]
    )
    t = np.asarray(r.time)
    assert np.allclose(r.observables["Atot"], 4.0 * np.exp(-0.5 * t))  # the run is right
    column = np.asarray(r.sensitivities_observables)[:, 0, 0]
    rep = r.check()
    by = _by_name(rep)
    if not np.any(column):  # issue #1937, still open
        assert by["sensitivity"]["status"] == "pass"
        assert by["sensitivity_fd"]["status"] == "diff"
        assert rep["ok"] is False and "sensitivity_fd" in rep["next"]
    else:  # issue #1937 fixed: dAtot/dj is 2*exp(-t/2)
        assert np.allclose(column, 2.0 * np.exp(-0.5 * t), rtol=1e-6)
        assert rep["ok"] is True, str(rep)


def test_an_ok_report_names_the_columns_a_passing_check_did_not_judge():
    # A parameter at 0 gives the quotient no step size: its column is not
    # judged, and an ok report says so, with require= or without.
    m = Model.from_antimony_string("J1: A -> ; k*A; A = 100; k = 0.5; p0 = 0")
    r = Simulator(m, method="ode", sensitivity_params=["k", "p0"]).run(t_span=(0, 10), n_points=11)
    rep = r.check(require=["sensitivity_fd"])
    v = _by_name(rep)["sensitivity_fd"]
    assert v["status"] == "pass" and list(v["not_judged"]) == ["p0"]
    assert rep["ok"] is True
    assert "sensitivity_fd did not judge p0 (p0: its value is 0" in rep["next"]


def test_a_required_quotient_that_timed_out_is_said_before_what_did_not_run(monkeypatch):
    # The rest of the report is ok: the required sentence leads, and the
    # checks that did not run follow it, rather than a NOT OK report opening
    # with "No check moved the answer past its bound".
    real = _rerun.perturbed
    calls = []

    def perturbed(result, **kw):
        calls.append(kw)
        if len(calls) > 5:  # the base run and the first column's four
            from bngsim._exceptions import SimulationError

            raise SimulationError("timed out", code="sim.timeout")
        return real(result, **kw)

    monkeypatch.setattr(_rerun, "perturbed", perturbed)
    sim = Simulator(
        examples.load("decay", format="net"),
        method="ode",
        sensitivity_params=["k", "A0"],
        sensitivity_ic=["A()"],
    )
    rep = sim.run(t_span=(0, 10), n_points=11).check(
        ["tolerance", "second_engine"], require=["sensitivity_fd"], budget=600
    )
    assert _by_name(rep)["sensitivity_fd"]["status"] == "timeout"
    assert rep["next"].startswith("sensitivity_fd was required and did not pass")
    assert "sensitivity_fd did not reach A0, A()" in rep["next"]
    assert rep["next"].index("did not reach") < rep["next"].index("second_engine did not run")


def test_a_budget_spent_before_the_quotient_names_every_column_it_could_step():
    # The budget is gone before the quotient's first run: every column it
    # could step is not reached, and named; one at 0 is not judged, not "not
    # reached" (issue #2010).
    m = Model.from_antimony_string("J1: A -> ; k*A; A = 100; k = 0.5; p0 = 0")
    r = Simulator(m, method="ode", sensitivity_params=["k", "p0"]).run(t_span=(0, 10), n_points=11)
    rep = r.check(budget=1e-9)
    v = _by_name(rep)["sensitivity_fd"]
    assert v["status"] == "timeout"
    assert v["timed_out"] == ["k"] and v["n_timed_out"] == 1
    assert list(v["not_judged"]) == ["p0"]
    assert "sensitivity_fd did not reach k." in rep["next"]


def test_a_quotient_with_no_column_it_can_step_skips_whatever_the_budget():
    # Every value is 0: the record says no column can be stepped, so the
    # verdict is the same skip with the budget spent as with time to spare.
    m = Model.from_antimony_string("J1: A -> ; k*A; A = 100; k = 0.5; p0 = 0; q0 = 0")
    r = Simulator(m, method="ode", sensitivity_params=["p0", "q0"]).run(
        t_span=(0, 10), n_points=11
    )
    spare = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    spent = _by_name(r.check(["sensitivity_fd"], budget=1e-9))["sensitivity_fd"]
    assert spare["status"] == "skip" and spare["n_judged"] == 0
    assert list(spare["not_judged"]) == ["p0", "q0"] and spare["timed_out"] == []
    assert spent == spare
    judged = _by_name(_decay().check(["sensitivity_fd"]))["sensitivity_fd"]
    assert set(judged) <= set(spare), set(judged) - set(spare)


def test_a_check_whose_reruns_another_made_gives_its_verdict_from_them(monkeypatch):
    # The sensitivity tier reads the tolerance check's runs: once they are
    # made, a spent budget does not make it a timeout, as it costs nothing.
    real = _check._Context._left

    def left(self):
        if self.tight100 is not None:  # the tolerance check has made both runs
            raise _check._Out
        return real(self)

    monkeypatch.setattr(_check._Context, "_left", left)
    rep = _decay().check(["tolerance", "sensitivity"], budget=600)
    assert [c["status"] for c in rep["checks"]] == ["pass", "pass"]
    # And one that needs a rerun of its own still times out.
    rep = _decay().check(["tolerance", "sensitivity", "sensitivity_fd"], budget=600)
    assert _by_name(rep)["sensitivity_fd"]["status"] == "timeout"
    assert _by_name(rep)["sensitivity_fd"]["n_judged"] == 0


def test_the_columns_not_reached_are_named_behind_another_check_s_diff(monkeypatch):
    # The tolerance check moves (its run 5% off), and the quotient runs out
    # of budget after its first column: next leads with the tolerance's
    # sentence and still names the quotient's columns.
    real_rerun = Result.rerun

    def rerun(self, **changes):
        out = real_rerun(self, **changes)
        if changes.get("rtol") is not None and changes["rtol"] < self.record["run"]["rtol"]:
            out = copy.copy(out)
            out._species = np.asarray(out._species, dtype=float) * 1.05
        return out

    real = _rerun.perturbed
    calls = []

    def perturbed(result, **kw):
        calls.append(kw)
        if len(calls) > 5:  # the base run and k's four
            from bngsim._exceptions import SimulationError

            raise SimulationError("timed out", code="sim.timeout")
        return real(result, **kw)

    monkeypatch.setattr(Result, "rerun", rerun)
    monkeypatch.setattr(_rerun, "perturbed", perturbed)
    rep = _decay().check(["tolerance", "sensitivity_fd"], budget=600)
    by = _by_name(rep)
    assert by["tolerance"]["status"] == "diff"
    assert by["sensitivity_fd"]["timed_out"] == ["A0", "A()"]
    assert rep["next"].startswith("The answer moves when the tolerance is tightened")
    assert rep["next"].endswith("sensitivity_fd did not reach A0, A().")


def test_a_quotient_diff_also_names_the_columns_it_did_not_reach(monkeypatch):
    # The first column disagrees, the budget runs out after it: a diff, whose
    # sentence comes first, and the columns not reached after it.
    _every_solve_off(monkeypatch, 0, 0.0)
    r = _decay()
    real = _rerun.perturbed
    calls = []

    def perturbed(result, **kw):
        calls.append(kw)
        if len(calls) > 5:  # the base run and k's four
            from bngsim._exceptions import SimulationError

            raise SimulationError("timed out", code="sim.timeout")
        return real(result, **kw)

    monkeypatch.setattr(_rerun, "perturbed", perturbed)
    rep = r.check(["sensitivity_fd"], budget=600)
    v = rep["checks"][0]
    assert v["status"] == "diff" and v["timed_out"] == ["A0", "A()"]
    assert rep["next"].startswith("The forward sensitivities disagree with a difference quotient")
    assert "sensitivity_fd did not reach A0, A()." in rep["next"]


# ─── The tolerance tier ──────────────────────────────────────────────────────


def test_a_sensitivity_that_moves_at_the_tighter_tolerance_fails_the_tolerance_tier():
    bad = _scaled(_decay(), 0, 1.01)
    rep = bad.check(["sensitivity"])
    v = rep["checks"][0]
    assert v["status"] == "diff" and rep["ok"] is False
    assert v["worst_column"] == "dA()/dk"
    assert v["columns"][0]["name"] == "k" and v["columns"][0]["worst_species"] == "A()"
    assert v["value"] == pytest.approx(0.01 / 1.01, rel=1e-3)
    assert "sensitivities move" in rep["next"]
    # The trajectory itself is fine: the species' tolerance check passes.
    assert _by_name(bad.check(["tolerance"]))["tolerance"]["status"] == "pass"


def test_a_small_series_beside_a_large_one_is_judged_on_its_own_peak():
    # B is a thousandth of A, and both move with k: B's dB/dk off by 1% is far
    # under a thousandth of A's dA/dk, and still a finding.
    ant = """
    model two
      J1: A -> ; k*A
      J2: B -> ; k*B
      k = 0.5
      A = 1000; B = 1
    end
    """
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11
    )
    out = copy.copy(r)
    s = np.asarray(r._sensitivities, dtype=float).copy()
    s[:, 1, 0] *= 1.01
    out._sensitivities = s
    v = _by_name(out.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "diff" and v["worst_column"] == "dB/dk"
    assert np.abs(s[:, 1, 0] - r._sensitivities[:, 1, 0]).max() < 1e-4 * np.abs(s[:, 0, 0]).max()


def test_a_series_at_zero_is_named_not_resolved_and_still_judged_on_its_column():
    # C never moves with k: dC/dk is 0 throughout, which the run does not
    # resolve. Its noise is no finding; a value as large as the column's is.
    ant = """
    model nr
      J1: A -> ; k*A
      J2: -> C; kc
      k = 0.5; kc = 0
      A = 100; C = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11
    )
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "pass" and v["not_resolved"] == ["dC/dk"] and v["n_not_resolved"] == 1
    out = copy.copy(r)
    s = np.asarray(r._sensitivities, dtype=float).copy()
    s[5, 1, 0] = 0.5 * np.abs(s[:, 0, 0]).max()
    out._sensitivities = s
    v = _by_name(out.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "diff" and v["worst_column"] == "dC/dk"
    nan = copy.copy(r)
    s = np.asarray(r._sensitivities, dtype=float).copy()
    s[5, 1, 0] = np.nan
    nan._sensitivities = s
    assert _by_name(nan.check(["sensitivity"]))["sensitivity"]["status"] == "diff"


TWO = """
model two
  J1: A -> ; k*A
  J2: B -> ; k*B
  k = 0.5
  A = {a0}; B = 1
end
"""


@pytest.mark.parametrize(
    ("a0", "row", "offsets", "status", "held"),
    [
        # At A = 1e12 every entry of the k column carries the column's
        # roundoff, eps times dA/dk's peak (1.6e-4, #177): dB/dk errs by as
        # much at every tolerance, 2e-3 of its peak or 18 of that floor. A
        # floor holds it, and on its column's scale it is noise.
        (1e12, 1, {-8: 2e-3, -9: -2e-3, -10: 2e-3}, "pass", ["dB/dk"]),
        # And one that moves past the bound to rtol/100 on its own scale too:
        # read on its column, both moves are noise there.
        (1e12, 1, {-8: 3e-3, -9: -2e-3, -10: 1e-3}, "pass", ["dB/dk"]),
        # At A = 1e11 the floor is ten times smaller and the same error about
        # 180 floors: past the 100 a floor's move is within.
        (1e11, 1, {-8: 2e-3, -9: -2e-3, -10: 2e-3}, "diff", []),
        # The same error under the column's largest series is 1e5 of its
        # floor: no floor's, whatever it does with the tolerance.
        (1e12, 0, {-8: 2e-3, -9: -2e-3, -10: 2e-3}, "diff", []),
        # And at A = 1000, where dB/dk's floor is its atol, 1e5 of it too.
        (1000.0, 1, {-8: 2e-3, -9: -2e-3, -10: 2e-3}, "diff", []),
        # An error that shrinks tenfold with the tolerance is the tolerance's.
        (1e12, 1, {-8: 2e-3, -9: 2e-4, -10: 2e-5}, "diff", []),
        # One that shrinks slowly, the same way, its second move more than
        # half its first, is the tolerance's too (#1962).
        (1000.0, 1, {-8: 1e-2, -9: 6e-3, -10: 3.6e-3}, "diff", []),
        # And one that barely moves at rtol/10 and then drops, as #1962's
        # series do: its second move is larger than its first.
        (1000.0, 1, {-8: 5e-3, -9: 3e-3, -10: 2e-4}, "diff", []),
        # One the same at rtol and rtol/10, gone at rtol/100: its move at
        # rtol/10 is under the bound, its move to rtol/100 ten times it (#1967).
        (1000.0, 1, {-8: 5e-3, -9: 4.5e-3, -10: 0.0}, "diff", []),
        # The floor's size is read on the larger move: at A = 1e12 an error 9
        # floors between rtol and rtol/10 and 138 to rtol/100 is no floor's.
        (1e12, 1, {-8: 1e-2, -9: 8e-3, -10: -2e-2}, "diff", []),
        # Nor is one past the bound only at rtol/100, though within 100 floors
        # (#1967); and three runs cannot tell that from a floor's noise whose
        # sign agrees at rtol and rtol/10, which is taken for the error too.
        (1e12, 1, {-8: 5e-3, -9: 4.95e-3, -10: 0.0}, "diff", []),
        (1e12, 1, {-8: 2e-3, -9: 2e-3, -10: -2e-3}, "diff", []),
    ],
)
def test_a_series_a_floor_holds_is_named_and_judged_on_its_column(
    monkeypatch, a0, row, offsets, status, held
):
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params):
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            off = offsets[round(math.log10(kw.get("rtol", 1e-8)))]
            s[:, row, 0] += off * np.abs(s[:, row, 0]).max() * np.asarray(out.time) / 10.0
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run)
    sim = Simulator(
        Model.from_antimony_string(TWO.format(a0=a0)), method="ode", sensitivity_params=["k"]
    )
    r = sim.run(t_span=(0, 10), n_points=11, rtol=1e-8)
    by = _by_name(r.check(["sensitivity", "sensitivity_fd"]))
    v = by["sensitivity"]
    assert v["status"] == status, v
    assert v["n_floor_held"] == len(held)
    assert all(h in v["not_resolved"] for h in held)
    if held:
        assert v["value_10"] <= _check.TOLERANCE_MOVE and v["value_100"] <= _check.TOLERANCE_MOVE
    if status == "pass":
        # The quotient reads a floor-held series' move as its drift too.
        assert by["sensitivity_fd"]["status"] == "pass", by["sensitivity_fd"]


@pytest.mark.parametrize(
    ("rtol", "atol"),
    [(2e-8, 1e-8), (8e-8, 1e-8), (9.9e-8, 1e-8), (1e-7, 1e-8), (2.759e-7, 1e-8)]
    + [(2e-7, 1e-6), (6e-7, 1e-5)],
)
def test_a_series_converging_slowly_is_not_read_as_held_by_a_floor(rtol, atol):
    # Issue #1962: BIOMD0000000810's gamma_C series err by up to a few percent
    # of their peaks against a run at rtol 1e-12, and their error often barely
    # moves at rtol/10 and drops at rtol/100. The tier read their second move,
    # as large as the first or larger, as a floor's and passed the runs at the
    # first five of these. Their moves are never a floor's.
    path = Path(__file__).resolve().parents[2] / "tests" / "data" / "BIOMD0000000810.xml"
    params = ["gamma_C", "delta_Treg", "myu_TcS", "k6", "tck"]
    r = Simulator(Model.load(path), method="ode", sensitivity_params=params).run(
        t_span=(0, 500), n_points=21, rtol=rtol, atol=atol
    )
    ctx = _check._Context(r, r.record, None)
    v = _check_sensitivity.check_sensitivity(ctx)
    held = set(_check_sensitivity._named(_check_sensitivity._context(ctx), ctx.sens_drift[3]))
    assert not held & {"dType_I_T_helper_Cell_T_H1/dgamma_C", "dCytokine_IL2/dgamma_C"}, held
    # The verdict too, where the move is well past the bound whatever the step
    # sequence: 1.9% to 6.1% off in the last two, and 3 to 14 times the bound.
    # At an atol of 1e-8 the run is closer than that since issue #2484.
    if atol > 1e-8:
        assert v["status"] == "diff", v


@pytest.mark.parametrize("rtol", [6e-7, 6.006e-7])
def test_a_series_whose_error_is_flat_over_the_first_decade_is_found_at_the_second(rtol):
    # Issue #1967: here BIOMD0000000810's gamma_C series are 2% off against a
    # run at rtol 1e-12, but can move as little as 9e-5 of their peaks at
    # rtol/10: their error is about the same there. To rtol/100 they move
    # 4.6e-3 to 6.4e-3, five times the bound. (At the rtols the issue names the
    # run is no longer that far off: issue #2484.)
    path = Path(__file__).resolve().parents[2] / "tests" / "data" / "BIOMD0000000810.xml"
    params = ["gamma_C", "delta_Treg", "myu_TcS", "k6", "tck"]
    r = Simulator(Model.load(path), method="ode", sensitivity_params=params).run(
        t_span=(0, 500), n_points=21, rtol=rtol, atol=1e-6
    )
    # The two moves themselves swing with the step sequence (a 1e-6 change of
    # rtol moves value_10 fivefold); the verdict holds, and the synthetic case
    # in the floor test pins the mechanism.
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "diff", v


def test_a_budget_that_runs_out_before_rtol_100_is_a_timeout(monkeypatch):
    # Without the run at rtol/100 an error flat over the first decade is not
    # seen: the check does not pass what it could not judge.
    real = _check._Context.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < self.rtol / 50:
            raise _check._Out
        return real(self, **changes)

    monkeypatch.setattr(_check._Context, "rerun", rerun)
    rep = _decay().check(["sensitivity"])
    v = rep["checks"][0]
    assert v["status"] == "timeout" and "rtol/100" in v["note"] and rep["ok"] is False, v


def test_a_run_at_rtol_100_that_raises_leaves_the_tenfold_verdict(monkeypatch):
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < 5e-10:
            from bngsim._exceptions import SimulationError

            raise SimulationError("did not converge", code="sim.failed")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _by_name(_decay().check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "pass" and v["value_100"] is None, v
    assert "rtol/100" in v["note"] and "SimulationError" in v["note"], v


def test_a_run_at_rtol_100_that_raises_is_tried_once_in_a_check(monkeypatch):
    # The tolerance check tries it first; the sensitivity check reads why it
    # raised and does not try again.
    tried = []
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < 5e-10:
            tried.append(changes["rtol"])
            from bngsim._exceptions import SimulationError

            raise SimulationError("did not converge", code="sim.failed")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _by_name(_decay().check())["sensitivity"]
    assert len(tried) == 1, tried
    assert v["status"] == "pass" and v["value_100"] is None and "did not converge" in v["note"]


def test_a_rerun_past_the_run_s_own_timeout_is_no_budget_running_out(monkeypatch):
    # The run's own timeout is shorter than the budget: a rerun that runs past
    # it raises as the run would have, and the move at rtol/10 is judged. Only
    # where the budget is the shorter is it a timeout.
    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < 5e-10:
            from bngsim._exceptions import SimulationError

            raise SimulationError("timed out", code="sim.timeout")
        return real(self, **changes)

    monkeypatch.setattr(Result, "rerun", rerun)
    r = _decay(timeout=60.0)
    v = r.check(["sensitivity"], budget=600)["checks"][0]
    assert v["status"] == "pass" and v["value_100"] is None and "timed out" in v["note"], v
    v = r.check(["sensitivity"], budget=30)["checks"][0]
    assert v["status"] == "timeout", v


def test_the_quotient_alone_makes_no_run_at_rtol_100(monkeypatch):
    # Only the sensitivity check judges by it; the quotient reads it where the
    # tolerance check made it, so a budget it would use up costs the quotient
    # nothing.
    real = _check._Context.rerun
    tried = []

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < self.rtol / 50 and changes.get("rtol") > 1e-13:
            tried.append(changes["rtol"])
            raise _check._Out
        return real(self, **changes)

    monkeypatch.setattr(_check._Context, "rerun", rerun)
    v = _by_name(_decay().check(["sensitivity_fd"], budget=600))["sensitivity_fd"]
    assert v["status"] == "pass" and tried == [], (v, tried)


def _offsets(monkeypatch, offsets: dict[int, float], row: int = 1) -> None:
    """Each sensitivity run's series *row* off by its rtol's share in
    *offsets*, on the ramp the floor test uses."""
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params):
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            off = offsets.get(round(math.log10(kw.get("rtol", 1e-8))), 0.0)
            s[:, row, 0] += off * np.abs(s[:, row, 0]).max() * np.asarray(out.time) / 10.0
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run)


def _two(a0: float = 1000.0) -> Result:
    sim = Simulator(
        Model.from_antimony_string(TWO.format(a0=a0)), method="ode", sensitivity_params=["k"]
    )
    return sim.run(t_span=(0, 10), n_points=11, rtol=1e-8)


def test_the_quotient_s_verdict_is_the_same_alone_and_beside_the_tolerance_check(monkeypatch):
    # The quotient judges convergence by the move to rtol/10, whether or not
    # another check made the run at rtol/100.
    _offsets(monkeypatch, {-8: 2e-3, -9: 2e-3, -10: -2e-3})
    r = _two()
    alone = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    for others in (["tolerance"], ["sensitivity"], ["tolerance", "sensitivity"]):
        beside = _by_name(r.check([*others, "sensitivity_fd"]))["sensitivity_fd"]
        for key in ("status", "value", "n_not_converged"):
            assert alone[key] == beside[key], (others, key, alone, beside)


def test_the_moves_made_once_without_rtol_100_are_made_again_for_the_sensitivity_check(
    monkeypatch,
):
    # The quotient called first makes the moves without the run at rtol/100;
    # the sensitivity check then needs it, and its verdict is a fresh call's.
    _offsets(monkeypatch, {-8: 5e-3, -9: 4.5e-3, -10: 0.0})
    r = _two()
    ctx = _check._Context(r, r.record, None)
    _check_sensitivity.check_sensitivity_fd(ctx)
    assert ctx.sens_moves[1] is None
    late = _check_sensitivity.check_sensitivity(ctx)
    fresh = _check_sensitivity.check_sensitivity(_check._Context(r, r.record, None))
    assert late["status"] == fresh["status"] == "diff"
    for key in ("value", "value_10", "value_100"):
        assert late[key] == fresh[key], (key, late, fresh)


def test_a_quotient_run_past_the_run_s_own_timeout_leaves_that_column_unjudged(monkeypatch):
    from bngsim import _rerun
    from bngsim._exceptions import SimulationError

    real = _rerun.perturbed

    def perturbed(result, **changes):
        if "k" in (changes.get("parameters") or {}):
            raise SimulationError("timed out", code="sim.timeout")
        return real(result, **changes)

    monkeypatch.setattr(_rerun, "perturbed", perturbed)
    v = _by_name(_decay(timeout=60.0).check(["sensitivity_fd"], budget=600))["sensitivity_fd"]
    assert v["status"] != "exception", v
    assert "k" in v["not_judged"] and "timeout" in v["not_judged"]["k"], v
    assert v["timed_out"] == [], v


def test_the_floor_is_the_atol_the_solver_held_each_series_to():
    # atolS_ij = atol_i/max(|p_j|, 1): the k column's floor is 1e-8 (k = 0.5),
    # the A0 column's 1e-8/100, the initial amount's 1e-8.
    r = _decay()
    ctx = _check._Context(r, r.record, None)
    cols = _check_sensitivity._Columns(ctx)
    assert cols.names == ["k", "A0", "A()"]
    assert cols.atol[0] == pytest.approx([1e-8, 1e-10, 1e-8])


def test_the_share_of_the_species_is_the_solver_s():
    src = Path(__file__).resolve().parents[2] / "src" / "cvode_simulator.cpp"
    if not src.exists():
        pytest.skip("src/cvode_simulator.cpp is not in this checkout")
    found = re.search(r"kSensStateShare = ([0-9.e+-]+);", src.read_text(encoding="utf-8"))
    assert found and float(found[1]) == _check_sensitivity.STATE_SHARE


def _weak(feeds: float, **run):
    """X = 1e6 is held to rtol, and a change of q moves it by *feeds*·1e-6 of
    itself: q makes W, which feeds X beside the 1e6 k1 makes."""
    ant = f"""
    model weak
      J1: -> X; k1
      J2: X -> ; X
      J3: -> W; q - W
      J4: -> X; {feeds!r}*W
      k1 = 1e6; q = 1
      X = 1e6; W = 0
    end
    """
    sim = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["q"])
    r = sim.run(t_span=(0, 10), n_points=21, **run)
    return r, _check_sensitivity._Columns(_check._Context(r, r.record, None))


def test_a_response_under_what_the_species_is_held_to_is_not_resolved():
    """At rtol 1e-6, X is held to 1, and dX/dq is of that order or a thousandth
    of it. It is the first the run resolves; the other is named as near zero and
    not judged on its peak (issue #2484)."""
    for feeds, below in ((10.0, False), (1e-2, True)):
        r, cols = _weak(feeds, rtol=1e-6, atol=1e-9)
        i = cols.species.index("X")
        assert bool(cols.below_state[i, 0]) is below, feeds
        # It widens no allowance: the floor of both is that of the atol.
        assert cols.atol[i, 0] == pytest.approx(1e-9)
        assert r.check(["sensitivity"])["ok"] is True
    # At an rtol that holds X to less than the response, it is resolved.
    _, cols = _weak(1e-2, rtol=1e-10, atol=1e-9)
    assert not cols.below_state.any()


# ─── The difference quotient ─────────────────────────────────────────────────


@pytest.mark.parametrize(("column", "name"), [(0, "dA()/dk"), (1, "dA()/dA0")])
def test_a_wrong_solve_every_tolerance_agrees_on_is_found_by_the_quotient(
    monkeypatch, column, name
):
    # A0 sets A's initial amount: its column is all seed, e^{-kt}·dA(0)/dA0.
    r = _decay()
    _every_solve_off(monkeypatch, column, 1.01)
    bad = _scaled(r, column, 1.01)
    by = _by_name(bad.check(["sensitivity", "sensitivity_fd"]))
    assert by["sensitivity"]["status"] == "pass"
    v = by["sensitivity_fd"]
    assert v["status"] == "diff", v
    assert v["worst_column"] == name and v["margin"] > 1.0
    assert v["columns"][0]["name"] == ("k", "A0")[column]
    rep = bad.check(["sensitivity_fd"])
    assert "difference quotient" in rep["next"] and rep["ok"] is False


def test_an_initial_amount_column_off_is_found_by_the_quotient(monkeypatch):
    r = _decay()
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_ic_species):
            out = copy.copy(out)
            out._sensitivities_ic = np.asarray(out._sensitivities_ic) * 0.98
        return out

    monkeypatch.setattr(Simulator, "run", run)
    bad = copy.copy(r)
    bad._sensitivities_ic = np.asarray(r._sensitivities_ic) * 0.98
    v = _by_name(bad.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "diff" and v["worst_column"] == "dA()/dA()(0)"


def test_the_quotient_runs_compute_no_sensitivities_and_move_one_value_each(monkeypatch):
    seen = []
    real = _rerun.perturbed

    def perturbed(result, **kw):
        out = real(result, **kw)
        seen.append((kw.get("parameters"), kw.get("state"), out._sensitivity_params))
        return out

    monkeypatch.setattr(_rerun, "perturbed", perturbed)
    _decay().check(["sensitivity_fd"])
    # One base run, then four per column: k and A0 by 1e-3 and 2e-3 of
    # themselves each way, and the initial amount A(0) = 100 through the
    # start state.
    assert seen[0][:2] == (None, None)
    moved = [(p, s) for p, s, _ in seen[1:]]
    steps = (1.001, 0.999, 1.002, 0.998)
    assert moved == [
        *(({"k": 0.5 * f}, None) for f in steps),
        *(({"A0": 100.0 * f}, None) for f in steps),
        *((None, {0: 100.0 * f}) for f in steps),
    ]
    assert all(len(names) == 0 for _, _, names in seen)


def test_a_value_at_zero_is_not_judged_by_the_quotient():
    # No step size follows from 0: a step of 1e-3 in absolute terms is far past
    # a saturating response at K = 1e-6, and the quotient is then far off.
    ant = """
    model z
      J1: -> X; kb
      J2: X -> ; kd*X
      J3: -> Y; v*X/(K + X)
      kb = 0; kd = 1; v = 1; K = 1e-6
      X = 0; Y = 0
    end
    """
    r = Simulator(
        Model.from_antimony_string(ant), method="ode", sensitivity_params=["kb", "kd"],
        sensitivity_ic=["X"],
    ).run(t_span=(0, 2), n_points=11)  # fmt: skip
    v = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "pass", v
    assert set(v["not_judged"]) == {"kb", "X"}
    assert "value is 0" in v["not_judged"]["kb"]
    assert v["n_judged"] == 1


def test_a_switch_time_the_parameter_moves_is_widened_not_failed():
    # At t = ton exactly the run reports the right limit of dA/dton, and a
    # central quotient is half of it (issue #368): no finding.
    ant = """
    model sw
      J1: -> A; k1*(1 - step)
      J2: A -> ; k2*A
      step := piecewise(1, time >= ton, 0)
      k1 = 2; k2 = 0.3; ton = 4
      A = 0
    end
    """
    r = Simulator(
        Model.from_antimony_string(ant), method="ode", sensitivity_params=["k1", "k2", "ton"]
    ).run(t_span=(0, 10), n_points=11)
    s = np.asarray(r._sensitivities)[:, 0, 2]
    assert s[4] == pytest.approx(2.0, rel=1e-6)  # the right limit, at t = ton
    by = _by_name(r.check(["sensitivity", "sensitivity_fd"]))
    assert by["sensitivity"]["status"] == "pass" and by["sensitivity_fd"]["status"] == "pass"


def test_a_wrong_jump_at_a_switch_time_is_still_found_past_it(monkeypatch):
    ant = """
    model sw
      J1: -> A; k1*(1 - step)
      J2: A -> ; k2*A
      step := piecewise(1, time >= ton, 0)
      k1 = 2; k2 = 0.3; ton = 4
      A = 0
    end
    """
    r = Simulator(
        Model.from_antimony_string(ant), method="ode", sensitivity_params=["k1", "k2", "ton"]
    ).run(t_span=(0, 10), n_points=11)
    _every_solve_off(monkeypatch, 2, 1.05)
    v = _by_name(_scaled(r, 2, 1.05).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "diff" and v["worst_column"] == "dA/dton"


def test_a_switch_sampled_densely_is_widened_there_and_judged_past_it(monkeypatch):
    # 201 output points within 0.01 of ton: the quotient's Richardson term is
    # large there as well as its kink term, and the cells past the switch are
    # still judged, so a wrong dA/dton is still found.
    ant = """
    model sw
      J1: -> A; k1*(1 - step)
      J2: A -> ; k2*A
      step := piecewise(1, time >= ton, 0)
      k1 = 2; k2 = 0.3; ton = 4
      A = 0
    end
    """
    times = sorted({*np.linspace(0, 10, 11).tolist(), *np.linspace(3.99, 4.01, 201).tolist()})
    sim = Simulator(
        Model.from_antimony_string(ant), method="ode", sensitivity_params=["k1", "k2", "ton"]
    )
    r = sim.run(sample_times=times)
    assert _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]["status"] == "pass"
    _every_solve_off(monkeypatch, 2, 1.05)
    v = _by_name(_scaled(r, 2, 1.05).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "diff" and v["worst_column"] == "dA/dton", v


@pytest.mark.parametrize(
    "event", ["at (time >= t_dose): A = A + dose", "at (A < thr): B = B + dose"]
)
def test_events_whose_times_the_parameters_move_pass(event):
    ant = f"""
    model ev
      J1: A -> B; k*A
      E1: {event}
      k = 0.5; dose = 100; t_dose = 5; thr = 30
      A = 100; B = 0
    end
    """
    params = ["k", "dose", "t_dose"] if "t_dose" in event else ["k", "dose", "thr"]
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=params).run(
        t_span=(0, 10), n_points=11
    )
    by = _by_name(r.check(["sensitivity", "sensitivity_fd"]))
    assert by["sensitivity"]["status"] == "pass", by["sensitivity"]
    assert by["sensitivity_fd"]["status"] == "pass", by["sensitivity_fd"]


def test_an_initial_assignment_seed_is_checked_through_set_param(monkeypatch):
    # A = A0*s: the seed dA(0)/ds = A0 is in the run's dA/ds, and the
    # quotient's set_param of s moves A(0) by itself.
    ant = """
    model ia
      J1: A -> ; k*A
      k = 0.5; A0 = 10; s = 2
      A = A0*s
    end
    """
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["s"]).run(
        t_span=(0, 5), n_points=6
    )
    assert r.ic_sensitivity_seed == {"A": {"s": 10.0}}
    assert _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]["status"] == "pass"
    _every_solve_off(monkeypatch, 0, 0.5)  # half the seed's effect, at every tolerance
    v = _by_name(_scaled(r, 0, 0.5).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "diff" and v["worst_column"] == "dA/ds"


def test_a_loose_run_is_still_judged_by_the_quotient():
    # At rtol 1e-4 the quotient's noise floor reads the run's own drift, so it
    # still resolves the columns: a quotient that resolves nothing is vacuous.
    r = Simulator(examples.load("chain"), method="ode", sensitivity_params=["k1", "k2"]).run(
        t_span=(0, 20), n_points=21, rtol=1e-4, atol=1e-6
    )
    v = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "pass"
    assert v["n_not_resolved"] <= 1  # of 6 series (dA/dk2 is exactly 0)
    assert v["changed"]["rtol"] == _check_sensitivity.FD_RTOL_MOST


@pytest.mark.parametrize(("factor", "status"), [(1.05, "diff"), (1.002, "pass")])
def test_a_loose_run_s_wrong_column_is_found_to_its_tolerance(monkeypatch, factor, status):
    # At rtol 1e-3 two correct paths may differ by 1% of a peak: a column 5%
    # off is a finding, one 0.2% off is within what the run's tolerance allows.
    r = _decay(rtol=1e-3, atol=1e-6)
    _every_solve_off(monkeypatch, 0, factor)
    v = _by_name(_scaled(r, 0, factor).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == status, v
    assert v["allowance"] is not None and v["allowance"] <= 0.011


def test_a_refused_row_is_counted_not_judged():
    r = _decay()
    out = copy.copy(r)
    s = np.asarray(r._sensitivities, dtype=float).copy()
    s[:, 0, :] = np.nan  # the k and A0 series; the initial amount's stays
    out._sensitivities = s
    out._ar_sens_refused = frozenset({"A()"})
    # The reruns' rows are not refused, so each tier sees a row that is finite
    # where the run's is not: refused rows are left out of both.
    by = _by_name(out.check(["sensitivity", "sensitivity_fd"]))
    for name in ("sensitivity", "sensitivity_fd"):
        assert by[name]["status"] == "pass" and by[name]["n_refused"] == 2, by[name]
    out._ar_sens_refused = frozenset()
    by = _by_name(out.check(["sensitivity", "sensitivity_fd"]))
    assert by["sensitivity"]["status"] == "diff" and by["sensitivity_fd"]["status"] == "diff"


def test_a_budget_that_runs_out_names_the_columns_it_did_not_reach(monkeypatch):
    r = _decay()
    real = _rerun.perturbed
    calls = []

    def perturbed(result, **kw):
        calls.append(kw)
        if len(calls) > 5:  # the base run and k's four
            from bngsim._exceptions import SimulationError

            raise SimulationError("timed out", code="sim.timeout")
        return real(result, **kw)

    monkeypatch.setattr(_rerun, "perturbed", perturbed)
    rep = r.check(["sensitivity_fd"], budget=600)
    v = rep["checks"][0]
    assert v["status"] == "timeout" and rep["ok"] is False
    assert v["timed_out"] == ["A0", "A()"] and v["n_judged"] == 1
    assert v["n_timed_out"] == 2
    # next names them too, and require= says the report is not the one asked
    # for (issues #2009, #2010).
    assert "sensitivity_fd did not reach A0, A()" in rep["next"]
    calls.clear()
    asked = r.check(["sensitivity_fd"], require=["sensitivity_fd"], budget=600)
    assert asked["ok"] is False and asked["required_not_passed"] == ["sensitivity_fd"]
    assert "pass a larger budget=" in asked["next"]
    assert "sensitivity_fd did not reach A0, A()" in asked["next"]


@pytest.mark.parametrize(
    ("w", "t_end", "n"), [(2.0, 50.0, 501), (2.0, 200.0, 401), (math.pi, 10.0, 11)]
)
def test_an_oscillator_over_many_periods_passes_the_quotient(w, t_end, n):
    # x = cos(wt), y = -sin(wt): dx/dw = -t·sin(wt), dy/dw = -t·cos(wt). Where
    # d²Y/dw² crosses 0 the quotient still has its truncation error, which the
    # Richardson difference of its two steps measures.
    ant = f"""
    model osc
      J1: -> x; w*y
      J2: -> y; -w*x
      w = {w!r}
      x = 1; y = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["w"]).run(
        t_span=(0, t_end), n_points=n
    )
    t = np.asarray(r.time)
    s = np.asarray(r._sensitivities)[:, :, 0]
    assert np.allclose(s[:, 1], -t * np.cos(w * t), atol=1e-5 * t_end)
    v = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "pass", v


OSC = """
model osc
  J1: -> x; w*y
  J2: -> y; -w*x
  w = 2
  x = 1; y = 0
end
"""


@pytest.mark.parametrize(
    ("t_end", "n", "f", "status", "named"),
    [
        # 3% off at the end of 16 periods: within what the quotient resolves.
        (50.0, 501, 0.03, "diff", []),
        # 10% off at the end of 64 periods: the step moves the phase too far
        # for the quotient to tell, from some time on, and it says so.
        (200.0, 401, 0.1, "pass", ["dx/dw", "dy/dw"]),
        # A correct run over 500 periods, past the step's phase: no finding.
        (1600.0, 3201, 0.0, "pass", ["dx/dw", "dy/dw"]),
    ],
)
def test_a_long_oscillation_is_judged_as_far_as_the_quotient_resolves_it(
    monkeypatch, t_end, n, f, status, named
):
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params):
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            s[:, :, 0] *= (1.0 + f * (np.asarray(out.time) / t_end) ** 2)[:, None]
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run)
    r = Simulator(Model.from_antimony_string(OSC), method="ode", sensitivity_params=["w"]).run(
        t_span=(0, t_end), n_points=n, rtol=1e-10, atol=1e-12
    )
    v = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == status, v
    assert v["not_resolved"] == named
    if named == ["dx/dw", "dy/dw"]:
        assert v["allowance"] is None  # no series is resolved to claim an accuracy for
    else:
        assert 0.0 < v["allowance"] < 0.02


@pytest.mark.parametrize("factor", [0.0, 1e-6])
def test_a_column_every_solve_gives_as_zero_is_found(monkeypatch, factor):
    # A dropped seed or a lost right-hand side term reads as 0, or next to it:
    # the quotient's masks follow the quotient's scale, not the run's own.
    r = _decay()
    _every_solve_off(monkeypatch, 0, factor)
    v = _by_name(_scaled(r, 0, factor).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "diff" and v["worst_column"] == "dA()/dk", v


def test_a_series_whose_only_values_sit_on_a_switch_is_not_judged_and_says_so(monkeypatch):
    # dA/dt_dose is [0, 0, 50] at [0, 2.5, 5]: its one value is on the event
    # time, where the quotient is masked. Three times too large is then no
    # pass: nothing was compared.
    ant = """
    model bol
      J1: A -> ; k*A
      E1: at (time >= t_dose): A = A + dose
      k = 0.5; dose = 100; t_dose = 5
      A = 100
    end
    """
    sim = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["t_dose"])
    r = sim.run(sample_times=[0.0, 2.5, 5.0])
    _every_solve_off(monkeypatch, 0, 3.0)
    v = _by_name(_scaled(r, 0, 3.0).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "skip" and v["n_judged"] == 0, v
    assert "t_dose" in v["not_judged"]


@pytest.mark.parametrize(("factor", "status"), [(1.0, "pass"), (1.05, "diff")])
def test_an_event_sampled_on_its_time_is_judged_on_the_cells_past_it(monkeypatch, factor, status):
    # On t_dose the quotient of the dose's jump is about dose/(2h), no
    # derivative: it must not set the series' scale, or the five clean cells
    # past the event go unjudged.
    ant = """
    model bol
      J1: A -> ; k*A
      E1: at (time >= t_dose): A = A + dose
      k = 0.5; dose = 100; t_dose = 5
      A = 100
    end
    """
    sim = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["t_dose"])
    r = sim.run(t_span=(0, 10), n_points=11)
    _every_solve_off(monkeypatch, 0, factor)
    v = _by_name(_scaled(r, 0, factor).check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == status and v["n_judged"] == 1, v
    if status == "diff":
        assert v["worst_column"] == "dA/dt_dose"
    else:
        assert v["not_resolved"] == []


def test_a_value_every_solve_gives_as_nan_fails_the_tolerance_tier(monkeypatch):
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params):
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            s[5:, 0, 0] = np.nan
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run)
    r = _decay()
    rep = r.check()
    assert _by_name(rep)["sensitivity"]["status"] == "diff" and rep["ok"] is False
    assert _by_name(rep)["sensitivity"]["worst_column"] == "dA()/dk"


def test_a_quotient_diff_on_unconverged_series_says_to_tighten():
    r = Simulator(examples.load("chain"), method="ode", sensitivity_params=["k1", "k2"]).run(
        t_span=(0, 20), n_points=21, rtol=1e-1, atol=1e-3
    )
    rep = r.check(["sensitivity_fd"])
    v = rep["checks"][0]
    assert v["status"] == "diff" and v["diff_not_converged"] is True and v["n_not_converged"] > 0
    assert "not converged" in rep["next"] and "bug" not in rep["next"]


def test_a_late_time_error_of_a_fraction_of_a_percent_is_found(monkeypatch):
    # An error that grows as t²: 0.5% of dA/dk at t = 10, where a first-order
    # estimate of the quotient's error would be about 1%.
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params):
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            s[:, 0, 0] *= 1.0 + 0.005 * (np.asarray(out.time) / 10.0) ** 2
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run)
    r = _decay()
    v = _by_name(r.check(["sensitivity", "sensitivity_fd"]))
    assert v["sensitivity"]["status"] == "pass"
    assert v["sensitivity_fd"]["status"] == "diff" and v["sensitivity_fd"]["worst_column"] == (
        "dA()/dk"
    )


def test_an_unconverged_series_does_not_widen_its_own_quotient_check():
    # The run's dA/dk alone 1% off: the tolerance check sees it move, and the
    # quotient is not to forgive it by that move.
    by = _by_name(_scaled(_decay(), 0, 1.01).check(["sensitivity", "sensitivity_fd"]))
    assert by["sensitivity"]["status"] == "diff"
    v = by["sensitivity_fd"]
    assert v["status"] == "diff" and v["worst_column"] == "dA()/dk", v
    assert v["n_not_converged"] == 1


def test_a_derived_parameter_column_is_not_judged_by_the_quotient():
    ant = """
    model ia
      J1: A -> ; k*A
      k = 0.5; A0 = 10; s = 2
      A = A0*s
    end
    """
    r = Simulator(
        Model.from_antimony_string(ant), method="ode", sensitivity_params=["_ic_A", "k"]
    ).run(t_span=(0, 5), n_points=6)
    v = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "pass" and v["n_judged"] == 1
    assert "derived parameter" in v["not_judged"]["_ic_A"]
    assert [c["name"] for c in v["columns"]] == ["k"]


NR = """
model nr
  J1: A -> ; k*A
  J2: -> C; kc
  k = 0.5; kc = 0
  A = 100; C = 0
end
"""


@pytest.mark.parametrize(("share", "status"), [(0.5, "pass"), (1.05, "diff")])
def test_a_series_at_zero_is_judged_on_its_column_s_peak(monkeypatch, share, status):
    # dC/dk is 0 throughout and its atolS 1e-8: the tighter run reading it
    # at a share of a thousandth of its column's peak (dA/dk's) past 100 atolS
    # is within the bound on that scale, and past it at a little more.
    r = Simulator(Model.from_antimony_string(NR), method="ode", sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11
    )
    col_peak = np.abs(np.asarray(r._sensitivities)[:, 0, 0]).max()
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if "n_points" in changes:  # the grid check's run: dC/dk is 0 there too
            return out
        out = copy.copy(out)
        s = np.asarray(out._sensitivities, dtype=float).copy()
        s[5, 1, 0] = share * 1e-3 * col_peak + 100 * 1e-8
        out._sensitivities = s
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == status, v
    assert "dC/dk" in v["not_resolved"]


def test_the_quotient_names_a_series_it_does_not_resolve():
    r = Simulator(Model.from_antimony_string(NR), method="ode", sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11
    )
    v = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    assert v["status"] == "pass" and v["not_resolved"] == ["dC/dk"]


def test_a_column_s_roundoff_is_a_floor_under_its_small_entries():
    # B starts at 0 and is made from A = 1e12: dB/dk is of order 1e12, and
    # every entry of that column carries eps of it, past their atolS of 1e-8.
    ant = """
    model big
      J1: A -> B; k*A
      k = 0.5
      A = 1e12; B = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11
    )
    ctx = _check._Context(r, r.record, None)
    cols = _check_sensitivity._Columns(ctx)
    colmax = np.abs(np.asarray(r._sensitivities)[:, :, 0]).max()
    assert cols.atol[:, 0] == pytest.approx(np.finfo(float).eps * colmax)
    assert cols.atol[1, 0] > 1e-8


def test_a_budget_that_runs_out_telling_a_floor_from_the_tolerance_is_a_timeout(monkeypatch):
    # A move far past its floor is the tolerance's: no floor is told apart,
    # and the run at rtol/100 is made once, for the move to it (#1967).
    rtols: list[float] = []
    counted = Result.rerun

    def count(self, **changes):
        rtols.append(changes.get("rtol"))
        return counted(self, **changes)

    with monkeypatch.context() as m:
        m.setattr(Result, "rerun", count)
        v = _scaled(_decay(), 0, 1.01).check(["sensitivity"], budget=600)["checks"][0]
    assert v["status"] == "diff", v
    # And the grid check's run, before it, to read a series past the bound on
    # the values beside each point (issue #1926).
    assert rtols == [pytest.approx(1e-9), None, pytest.approx(1e-10)], rtols
    # dB/dk past the bound at rtol/10 by a few of its floor (the case the floor
    # test holds): the rtol/100 run that would tell a floor from the tolerance
    # runs out of budget, so the move is not reported as a diff it may not be.
    real_run = Simulator.run

    def run(self, *a, **kw):
        out = real_run(self, *a, **kw)
        if len(out._sensitivity_params):
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            off = 2e-3 * (-1) ** round(math.log10(kw.get("rtol", 1e-8)))
            s[:, 1, 0] += off * np.abs(s[:, 1, 0]).max() * np.asarray(out.time) / 10.0
            out._sensitivities = s
        return out

    real = Result.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < 5e-10:
            from bngsim._exceptions import SimulationError

            raise SimulationError("timed out", code="sim.timeout")
        return real(self, **changes)

    monkeypatch.setattr(Simulator, "run", run)
    monkeypatch.setattr(Result, "rerun", rerun)
    sim = Simulator(
        Model.from_antimony_string(TWO.format(a0=1e12)), method="ode", sensitivity_params=["k"]
    )
    rep = sim.run(t_span=(0, 10), n_points=11, rtol=1e-8).check(["sensitivity"], budget=600)
    v = rep["checks"][0]
    assert v["status"] == "timeout" and "floor" in v["note"] and rep["ok"] is False


# ─── The rerun the quotient makes ────────────────────────────────────────────


def test_perturbed_refuses_a_derived_parameter_and_records_what_it_moved():
    ant = """
    model ia
      J1: A -> ; k*A
      k = 0.5; A0 = 10; s = 2
      A = A0*s
    end
    """
    r = Simulator(Model.from_antimony_string(ant), method="ode", sensitivity_params=["s"]).run(
        t_span=(0, 5), n_points=6
    )
    derived = [n for n in r.record["run"]["parameters"] if n == "_ic_A"]
    assert derived
    with pytest.raises(bngsim.UsageError) as e:
        _rerun.perturbed(r, parameters={"_ic_A": 21.0})
    assert e.value.details["reason"] == "derived_parameter"
    again = _rerun.perturbed(r, parameters={"s": 3.0})
    assert again.record["run"]["start_state"][0] == pytest.approx(30.0)
    assert len(again._sensitivity_params) == 0 and again.notices == []
    changed = again.record["run"]["rerun_of"]["changed"]
    assert changed["parameters"] == {"s": 3.0} and changed["sensitivities"] is None


def test_the_constants_say_what_the_docs_say():
    assert _check_sensitivity.FD_STEP == 1e-3 and _check_sensitivity.FD_TIGHTER == 100.0
    assert (_check_sensitivity.FD_RTOL_LEAST, _check_sensitivity.FD_RTOL_MOST) == (1e-14, 1e-8)
    assert math.isclose(_check_sensitivity.FD_NOISE, _check.DRIFT_FACTOR)
    assert _check.SENSITIVITY == ("sensitivity", "sensitivity_fd", "sensitivity_second_engine")


def test_a_series_sampled_at_its_zeros_is_judged_on_its_peak_between_the_points():
    # Issue #1926: dx/dw = -t·sin(πt) is 0 at every integer time, so its peak
    # at the run's points is its integration error and its move 0.98 of it.
    # Between the points its peak is about 10, and the run is right to 1e-6.
    ant = """
    model osc
      J1: -> x; w*y
      J2: -> y; -w*x
      w = 3.141592653589793
      x = 1; y = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), sensitivity_params=["w"]).run(
        t_span=(0, 10), n_points=11
    )
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "pass" and v["n_between"] >= 1, v
    beside = _by_name(r.check(["tolerance", "grid", "sensitivity"]))["sensitivity"]
    assert beside["value"] == v["value"] and beside["n_between"] == v["n_between"]


def test_a_budget_out_before_the_denser_run_makes_the_sensitivity_check_a_timeout(monkeypatch):
    ant = """
    model osc
      J1: -> x; w*y
      J2: -> y; -w*x
      w = 3.141592653589793
      x = 1; y = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), sensitivity_params=["w"]).run(
        t_span=(0, 10), n_points=11
    )

    def out(self):
        raise _check._Out

    monkeypatch.setattr(_check._Context, "fine_run", out)
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "timeout" and "8x the points" in v["note"], v
    # dx/dy(0) = sin(πt), near its floor at every integer time, is decided
    # by that run too (#1974): no verdict a larger budget could change.
    r = Simulator(Model.from_antimony_string(ant), sensitivity_ic=["y"]).run(
        t_span=(0, 10), n_points=11, rtol=1e-8
    )
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "timeout" and "near its floor" in v["note"], v


def test_the_quotient_reads_a_series_judged_beside_its_points_on_that_scale():
    ant = """
    model osc
      J1: -> x; w*y
      J2: -> y; -w*x
      w = 3.141592653589793
      x = 1; y = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), sensitivity_params=["w"]).run(
        t_span=(0, 10), n_points=11
    )
    ctx = _check._Context(r, r.record, None)
    v = _check_sensitivity.check_sensitivity(ctx)
    assert v["status"] == "pass" and v["n_between"] >= 1
    cols = _check_sensitivity._context(ctx)
    peak = np.abs(cols.flat(cols.S)).max(axis=0)
    k = cols.names.index("w") + cols.species.index("x") * len(cols.names)
    # dx/dw is about 1e-6 at the points and about 10 beside them.
    assert ctx.sens_scale is not None and ctx.sens_scale[k] > 1e3 * peak[k]


def test_the_quotient_s_verdict_on_a_series_judged_beside_its_points_is_the_same_alone():
    ant = """
    model osc
      J1: -> x; w*y
      J2: -> y; -w*x
      w = 3.141592653589793
      x = 1; y = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), sensitivity_params=["w"]).run(
        t_span=(0, 10), n_points=11
    )
    alone = _by_name(r.check(["sensitivity_fd"]))["sensitivity_fd"]
    beside = _by_name(r.check(["sensitivity", "sensitivity_fd"]))["sensitivity_fd"]
    for key in ("status", "value", "n_not_converged"):
        assert alone[key] == beside[key], (key, alone, beside)


def test_a_series_near_its_floor_only_at_its_points_is_resolved_and_judged():
    # Issue #1974: dx/dy(0) = sin(πt) is 0 at every integer time, within 100
    # of its floor there; between them it reaches 1.
    ant = """
    model osc
      J1: -> x; w*y
      J2: -> y; -w*x
      w = 3.141592653589793
      x = 1; y = 0
    end
    """
    r = Simulator(Model.from_antimony_string(ant), sensitivity_ic=["y"]).run(
        t_span=(0, 10), n_points=11, rtol=1e-8
    )
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "pass" and v["not_resolved"] == [] and v["n_between"] == 1, v


def test_a_pulse_between_points_then_a_quiet_tail_judges_the_tail_by_its_floor():
    # Issue #1974, as BIOMD0000000338 showed it: dX/dk peaks near 2.6e-3
    # between t = 0 and t = 1, then stays within a few of its floor (5e-10).
    # Noise there, 5 and 40 floors, is not judged on a peak the points sample
    # as noise; 10% of the pulse at t = 1 is a diff.
    def run() -> Result:
        m = Model.from_antimony_string("J1: A -> X; k*A; J2: X -> ; 20*X; A = 1; X = 0; k = 20")
        return Simulator(m, sensitivity_params=["k"]).run(
            t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8]
        )

    r = run()
    jx = r.species_names.index("X")

    def shifted(rows, by):
        out = copy.copy(r)
        s = np.asarray(r._sensitivities, dtype=float).copy()
        s[rows, jx, 0] += by
        out._sensitivities = s
        return out

    for by in (2.5e-9, 2e-8):
        v = _by_name(shifted(slice(2, None), by).check(["sensitivity"]))["sensitivity"]
        assert v["status"] == "pass" and v["not_resolved"] == [] and v["n_between"] == 2, v
    v = _by_name(shifted(1, 2.5e-4).check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "diff" and v["worst_column"] == "dX/dk", v


def test_noise_inside_the_band_beside_a_small_pulse_is_no_finding():
    # The review's case (BIOMD0000000338 at rtol 1e-6): a series about 500 of
    # its floors (5e-10) high between t = 0 and t = 1, near its floor at the
    # points; 3 and 50 floors of noise at t = 1, right beside the pulse, are
    # inside the band the run does not resolve at its points.
    m = Model.from_antimony_string("J1: A -> X; k*A; J2: X -> ; 20*X; A = 1e-4; X = 0; k = 20")
    r = Simulator(m, sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8]
    )
    jx = r.species_names.index("X")
    for by in (1.5e-9, 2.5e-8):
        out = copy.copy(r)
        s = np.asarray(r._sensitivities, dtype=float).copy()
        s[1, jx, 0] += by
        out._sensitivities = s
        v = _by_name(out.check(["sensitivity"]))["sensitivity"]
        assert v["status"] == "pass" and v["not_resolved"] == [] and v["n_between"] == 2, v


def test_a_series_between_the_bands_at_a_loose_rtol_stays_not_resolved():
    # At rtol 0.05, dX/dk is 53 of its floors (5e-10) high between t = 0 and
    # t = 1, near its floor at the points: "resolved" by the rtol share alone,
    # but within 100 floors everywhere, no difference could ever count. It
    # stays named; dA/dk, 208 floors high there, is judged.
    m = Model.from_antimony_string("J1: A -> X; k*A; J2: X -> ; 20*X; A = 1e-5; X = 0; k = 20")
    r = Simulator(m, sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11, rtol=0.05, atol=[1e-8, 1e-8]
    )
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["not_resolved"] == ["dX/dk"] and v["n_between"] == 1, v


def test_a_quiet_tail_the_reruns_put_past_the_band_is_a_diff(monkeypatch):
    # The second review's case: dX/dk peaks at 2.6e-3 between t = 0 and 1;
    # the reruns put its tail 200 floors (5e-10) away. The pulse excuses no
    # point in the tail.
    m = Model.from_antimony_string("J1: A -> X; k*A; J2: X -> ; 20*X; A = 1; X = 0; k = 20")
    r = Simulator(m, sensitivity_params=["k"]).run(
        t_span=(0, 10), n_points=11, rtol=1e-8, atol=[1e-8, 1e-8]
    )
    jx = r.species_names.index("X")
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if "rtol" in changes and "n_points" not in changes:
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            s[2:, jx, 0] += 1e-7
            out._sensitivities = s
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _by_name(r.check(["sensitivity"]))["sensitivity"]
    assert v["status"] == "diff" and v["worst_column"] == "dX/dk", v
