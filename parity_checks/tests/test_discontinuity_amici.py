"""The discontinuity suite on AMICI (issue #2036): the arm that gives a case's
points to AMICI, the record hooks that keep a bngsim record as it was, each
point's verdict from two records, and the committed verdicts recomputed from
their own lines.

AMICI is no dependency of bngsim or of the suite, and runs in no CI leg: the
tests that build a model in AMICI skip where it does not import, and every
other test here runs without it."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import _amici as A
import _attribute as T
import _draws as D
import _draws_stats as ST
import _flipgen as G
import _sweep as S
import numpy as np
import pytest
from _case import Aligned, Offset, Sampled, SteadyState, Uniform, point
from _cases import BY_NAME

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "discontinuity"

# ── The model, as AMICI reads it ────────────────────────────────────────────

_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="m">
  <listOfFunctionDefinitions>
   <functionDefinition id="f"><math xmlns="http://www.w3.org/1998/Math/MathML">
    <lambda><bvar><ci> k </ci></bvar><apply><times/><ci> k </ci><cn> 2 </cn></apply></lambda>
   </math></functionDefinition>
  </listOfFunctionDefinitions>
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="X" name="X()" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
   <parameter id="x0" value="1" constant="true"/>
   <parameter id="k" value="0.5" constant="true"/>
   <parameter id="amt" value="0" constant="false"/>
  </listOfParameters>
  <listOfInitialAssignments>
   <initialAssignment symbol="X"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci> x0 </ci></math></initialAssignment>
  </listOfInitialAssignments>
  <listOfReactions>
   <reaction id="r" reversible="false">
    <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><apply><ci> f </ci><ci> k </ci></apply><ci> X </ci></apply></math></kineticLaw>
   </reaction>
  </listOfReactions>
  <listOfEvents>
   <event id="e" useValuesFromTriggerTime="true">
    <trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><gt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol><ci> k </ci></apply></math></trigger>
    <listOfEventAssignments><eventAssignment variable="amt"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci> X </ci></math></eventAssignment></listOfEventAssignments>
   </event>
  </listOfEvents>
 </model>
</sbml>
"""


def _ids(text):
    import libsbml

    doc = libsbml.readSBMLFromString(text)
    els = doc.getListOfAllElements()
    return {els.get(i).getId() for i in range(els.getSize()) if els.get(i).isSetId()}


def _names_in(node):
    """The names a math node reads, a function it calls among them."""
    import libsbml

    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n.isName() or n.getType() == libsbml.AST_FUNCTION:
            out.add(n.getName())
        stack.extend(n.getChild(i) for i in range(n.getNumChildren()))
    return out


def test_every_id_and_every_reference_to_it_takes_the_prefix():
    import libsbml

    text, names = A.prefixed(_SBML, "net")
    doc = libsbml.readSBMLFromString(text)
    m = doc.getModel()
    ids = _ids(text) - {"m"}
    assert ids and all(i.startswith(A.PREFIX) for i in ids)
    assert {"bs_x0", "bs_k", "bs_X", "bs_c", "bs_r", "bs_e", "bs_f", "bs_amt"} <= ids
    assert m.getInitialAssignmentBySymbol("bs_X").getMath().getName() == "bs_x0"
    law = m.getReaction("bs_r").getKineticLaw().getMath()
    assert _names_in(law) == {"bs_f", "bs_k", "bs_X"}
    assert m.getReaction("bs_r").getReactant(0).getSpecies() == "bs_X"
    assert m.getSpecies("bs_X").getCompartment() == "bs_c"
    ev = m.getEvent("bs_e")
    assert ev.getEventAssignment(0).getVariable() == "bs_amt"
    assert "bs_k" in _names_in(ev.getTrigger().getMath())
    assert _names_in(ev.getEventAssignment(0).getMath()) == {"bs_X"}
    # The function's own argument and its uses keep one name, so it still binds.
    body = m.getFunctionDefinition("bs_f").getMath()
    assert body.getChild(0).getName() == body.getChild(1).getChild(0).getName()
    assert names == {"X()": "bs_X"}


def test_a_species_is_observed_by_its_name_in_a_net_and_by_its_id_otherwise():
    assert A.prefixed(_SBML, "net")[1] == {"X()": "bs_X"}
    assert A.prefixed(_SBML, "antimony")[1] == {"X": "bs_X"}


def test_an_id_that_already_holds_a_prefixed_name_is_refused():
    text = _SBML.replace(
        '<parameter id="amt"',
        '<parameter id="bs_k" value="1" constant="true"/><parameter id="amt"',
    )
    with pytest.raises(A.CannotExpress, match="prefixed names"):
        A.prefixed(text, "net")


def test_a_net_the_converter_cannot_write_whole_is_out_without_amici():
    case = BY_NAME["table_index_function"]
    with pytest.raises(A.CannotExpress, match="net_to_sbml"):
        A.sbml_of(case)
    with pytest.raises(A.CannotExpress, match="net_to_sbml"):
        A.engine(case)
    with pytest.raises(A.CannotExpress):  # remembered, not converted again
        A.engine(case)


def test_a_net_the_converter_writes_only_in_part_is_out(monkeypatch):
    import bngsim.convert as cv

    class Out:
        dropped, lossy, output_text = [], ["a table function"], "<sbml/>"

    monkeypatch.setattr(cv, "net_to_sbml", lambda *a, **k: Out())
    with pytest.raises(A.CannotExpress, match="only in part"):
        A.sbml_of(BY_NAME["step_time"])


def test_a_case_amici_cannot_be_given_is_not_tried_again_in_one_process(monkeypatch):
    case = BY_NAME["table_index_function"]
    monkeypatch.setattr(A, "_FAILED", {})
    calls = []
    real = A.sbml_of

    def counting(c):
        calls.append(c.name)
        return real(c)

    monkeypatch.setattr(A, "sbml_of", counting)
    for _ in range(3):
        with pytest.raises(A.CannotExpress, match="net_to_sbml"):
            A.engine(case)
    assert calls == ["table_index_function"]


def test_a_records_coverage_merges_each_selection_it_runs(tmp_path):
    A.write_coverage(
        tmp_path,
        {
            "cases": {"a": {"in": True, "build_seconds": 1.0, "cached": True}},
            "points_out": {"a|x": "why"},
        },
    )
    A.write_coverage(
        tmp_path,
        {"cases": {"b": {"in": False, "why": "no"}}, "points_out": {"b|y": "case out: no"}},
    )
    cover = json.loads((tmp_path / A.COVERAGE).read_text())
    assert cover == {
        "cases": {"a": {"in": True, "build_seconds": 1.0}, "b": {"in": False, "why": "no"}},
        "points_out": {"a|x": "why", "b|y": "case out: no"},
    }


def test_a_net_and_an_antimony_case_reach_sbml():
    import libsbml

    for name in ("step_time", "event_clock_reset"):
        doc = libsbml.readSBMLFromString(A.sbml_of(BY_NAME[name]))
        assert doc.getModel() is not None and doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0


# ── Points, times and tolerances ────────────────────────────────────────────


def test_points_amici_does_not_run_are_named_by_their_kind():
    assert "steady" in A.point_out(
        BY_NAME["steady_slow_threshold"], point(1e-6, SteadyState("newton"))
    )
    case = BY_NAME["diffrax_gaussian"]
    p = next(p for p in case._product() if p.engine == "diffrax")
    assert "diffrax" in A.point_out(case, p)
    case = BY_NAME["coincident_and"]
    owed = [
        p for p in case._product() if case.reference.owed(case.values(p.row), p.sens) is not None
    ]
    assert owed and all("owes a refusal" in A.point_out(case, p) for p in owed)
    assert A.point_out(BY_NAME["step_time"], point(1e-6, Uniform(4))) is None


def test_output_times_are_the_grids_from_the_windows_start():
    window = (0.0, 30.0)
    assert A.timepoints(Uniform(4).request(window, ()), window) == [0.0, 10.0, 20.0, 30.0]
    for grid in (Aligned(4), Offset(4), Sampled(4)):
        req = grid.request(window, (25.0,))
        assert A.timepoints(req, window) == req["sample_times"]
    with pytest.raises(ValueError, match="start"):
        A.timepoints({"sample_times": [1.0, 2.0]}, window)


def test_every_column_is_held_to_the_tightest_tolerance_the_judge_applies():
    values = {"a": 2.0, "b": 0.0, "c": -0.5, "d": 25.0}
    assert A.column_atol(1e-8, ("a",), values) == 1e-8 / 2.0
    assert A.column_atol(1e-8, ("a", "d"), values) == 1e-8 / 25.0
    assert A.column_atol(1e-8, ("b",), values) == 1e-8  # the judge's rule at p = 0
    assert A.column_atol(1e-8, ("b", "c"), values) == 1e-8  # |p| = 0.5 is looser than p = 0
    assert A.column_atol(1e-8, ("a", "c"), values) == 1e-8 / 2.0


class _FakeRd:
    def __init__(self, ts, x, sx, steps):
        self.ts, self.x, self.sx = ts, x, sx
        self.numsteps = [0, steps]
        self.num_rhs_evals = [0, 2 * steps]
        self.num_err_test_fails = [0, 0]
        self.num_non_lin_solv_conv_fails = [0, 0]


def test_a_point_with_columns_runs_once_per_column_each_at_its_own_tolerance(monkeypatch):
    case = BY_NAME["step_time"]
    p = point(1e-8, Uniform(4), ("k0", "k1", "c"))
    built = types.SimpleNamespace(
        names={"T()": "bs_T", "X()": "bs_X", "Y()": "bs_Y"},
        engine=types.SimpleNamespace(state_ids=["bs_T", "bs_X", "bs_Y"]),
        free_ids=["bs_k0", "bs_k1", "bs_k_clock", "bs_c"],
    )
    monkeypatch.setattr(A, "engine", lambda c: built)
    calls = []

    def simulate(b, q, values, times, t0, atol, column, budget):
        calls.append((column, A.column_atol(atol, (column,), values) if column else None, budget))
        ts = np.asarray(times)
        n = len(calls)
        x = np.full((len(ts), 3), float(n))  # each run's states differ
        sx = np.full((len(ts), 1, 3), 10.0 * n)
        return _FakeRd(ts, x, sx, steps=n)

    monkeypatch.setattr(A, "_simulate", simulate)
    ran = A.execute(case, p, {"n_points": 4}, 1e-10)
    values = case.values(())
    assert [c for c, _, _ in calls] == ["k0", "k1", "c"]
    assert [a for _, a, _ in calls] == [1e-10 / values[q] for q in ("k0", "k1", "c")]
    budgets = [b for _, _, b in calls]
    assert case.timeout - 1 < budgets[0] <= case.timeout and budgets == sorted(
        budgets, reverse=True
    )
    assert np.all(ran.species == 1.0)  # the first run's states
    assert ran.sens.shape == (4, 3, 3) and [float(ran.sens[0, 0, j]) for j in range(3)] == [
        10.0,
        20.0,
        30.0,
    ]
    assert ran.work["n_steps"] == 1 + 2 + 3 and ran.sens_params == ["k0", "k1", "c"]
    calls.clear()
    plain = A.execute(case, point(1e-8, Uniform(4)), {"n_points": 4}, 1e-10)
    assert [c for c, _, _ in calls] == [None] and plain.sens is None


def test_the_first_failing_column_run_is_the_points_failure(monkeypatch):
    case = BY_NAME["step_time"]
    built = types.SimpleNamespace(
        names={}, engine=types.SimpleNamespace(state_ids=[]), free_ids=[]
    )
    monkeypatch.setattr(A, "engine", lambda c: built)
    seen = []

    def simulate(b, q, values, times, t0, atol, column, budget):
        seen.append(column)
        if column == "k1":
            raise A.failure(-3, "AMICI_ERR_FAILURE", [], 25.0, budget)
        return _FakeRd(
            np.asarray(times), np.zeros((len(times), 0)), np.zeros((len(times), 1, 0)), 1
        )

    monkeypatch.setattr(A, "_simulate", simulate)
    with pytest.raises(S.EngineFailure, match="CV_ERR_FAILURE"):
        A.execute(case, point(1e-8, Uniform(4), ("k0", "k1", "c")), {"n_points": 4}, 1e-10)
    assert seen == ["k0", "k1"]


def test_amicis_columns_are_put_in_bngsims_layout():
    sx = np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2)  # (time, column, state)
    out = A.unscale(sx)
    assert out.shape == (2, 2, 3)  # (time, state, column)
    assert np.array_equal(out[:, :, 1], sx[:, 1, :])


# ── Failures ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("status", "name", "errors", "outcome", "subclass", "sig"),
    [
        (-3, "AMICI_ERR_FAILURE", [], "EXCEPTION", "solver", "cverr"),
        (-4, "AMICI_CONV_FAILURE", [], "EXCEPTION", "solver", "conv"),
        (-1, "AMICI_TOO_MUCH_WORK", [], "EXCEPTION", "solver", "too_much_work"),
        (-27, "CV_TOO_CLOSE", [], "EXCEPTION", "solver", "too_close"),
        (
            -99,
            "AMICI_ERROR",
            [
                "[OTHER] AMICI simulation failed: CVODE routine reInitPostProcess failed with error code -27."
            ],
            "EXCEPTION",
            "solver",
            "too_close",
        ),
        (
            -99,
            "AMICI_ERROR",
            [
                "CVODE routine CVode returned a root after reinitialization at t=25.37. The initial step-size"
            ],
            "EXCEPTION",
            "amici:restart",
            "EXCEPTION:amici:restart",
        ),
        (-100, "AMICI_MAX_TIME_EXCEEDED", [], "TIMEOUT", None, "timeout"),
        (
            -77,
            "AMICI_SOMETHING",
            ["odd"],
            "EXCEPTION",
            "amici:AMICI_SOMETHING",
            "EXCEPTION:amici:AMICI_SOMETHING",
        ),
    ],
)
def test_a_failed_run_reads_as_bngsims_failure_of_the_same_kind(
    status, name, errors, outcome, subclass, sig
):
    e = A.failure(status, name, errors, 25.0, 20.0)
    assert isinstance(e, S.EngineFailure)
    assert (e.outcome, e.subclass) == (outcome, subclass)
    assert S._failure(e) == (outcome, subclass)
    assert ST.signature(outcome, subclass, S._first_line(e)) == sig


def test_a_status_is_named_from_amicis_statuses_not_its_other_constants():
    pytest.importorskip("amici")
    assert A.status_name(-1) == "AMICI_TOO_MUCH_WORK"  # not AMICI_PREEQUILIBRATE, also -1
    assert A.status_name(-99) == "AMICI_ERROR"
    assert A.status_name(-1000) == "AMICI_MAX_TIME_EXCEEDED"
    assert A.status_name(-27) == "CV_TOO_CLOSE"  # a raw CVODES flag
    assert A.status_name(-12345) == "-12345"


def test_a_case_amici_cannot_be_given_is_unsupported():
    e = A.CannotExpress("no")
    assert S._failure(e) == ("UNSUPPORTED", "amici:cannot_express")


# ── The hooks, and what they leave as it was ────────────────────────────────


def test_another_engine_takes_no_bngsim_options_and_only_time_courses():
    p = point(1e-6, Uniform(4))
    S.Options(engine="amici").check(p)
    with pytest.raises(ValueError, match="bngsim's solver options"):
        S.Options(sim={"jacobian": "fd"}, engine="amici").check(p)
    with pytest.raises(ValueError, match="time courses"):
        S.Options(engine="amici").check(point(1e-6, SteadyState("newton")))
    with pytest.raises(ValueError, match="time courses"):
        S.Options(engine="amici").check(point(1e-6, Uniform(4), engine="diffrax"))
    with pytest.raises(ValueError, match="not one of"):
        S.Options(engine="nope").check(p)


def test_an_amici_point_runs_through_the_arm_and_is_judged_as_bngsims(monkeypatch):
    """``execute`` hands an AMICI point to ``_amici.execute`` with the atol of
    the draw, and ``run_point`` judges what it returns by the same rule."""
    case = BY_NAME["step_time"]
    p = point(1e-8, Uniform(4))
    real = S.run_point(case, p)
    seen = {}

    def fake(c, q, request, atol):
        seen.update(atol=atol, request=request)
        return S.execute(c, S.load(c), q, request, atol)  # bngsim's own run, as AMICI's

    monkeypatch.setattr(A, "execute", fake)
    r = S.run_point(D.drawn(case, 1e-12), p, options=S.Options(engine="amici"))
    assert seen["atol"] == 1e-8 * (case.atol_ratio * (1 + 1e-12))
    assert seen["request"] == {"n_points": 4}
    assert r.outcome == real.outcome == "PASS"


def test_an_engines_failure_becomes_its_row(monkeypatch):
    case = BY_NAME["step_time"]

    def boom(*a):
        raise A.failure(-3, "AMICI_ERR_FAILURE", [], 25.0, 20.0)

    monkeypatch.setattr(A, "execute", boom)
    r = S.run_point(case, point(1e-8, Uniform(4)), options=S.Options(engine="amici"))
    assert (r.outcome, r.subclass) == ("EXCEPTION", "solver")
    assert "CV_ERR_FAILURE" in r.note


def test_the_nightlys_path_never_imports_the_arm():
    """A bngsim point, as the nightly runs it, loads no AMICI module."""
    code = (
        "import sys; sys.path[:0] = [{!r}, {!r}, {!r}]\n"
        "import _sweep as S, discontinuity_run\n"
        "from _cases import BY_NAME\n"
        "from _case import point, Uniform\n"
        "r = S.run_point(BY_NAME['step_time'], point(1e-6, Uniform(4)))\n"
        "assert r.outcome == 'PASS', r.note\n"
        "bad = sorted(m for m in sys.modules if m == '_amici' or m.startswith('amici'))\n"
        "assert not bad, bad\n"
    ).format(str(SUITE), str(SUITE.parent), str(SUITE.parent / "rr_parity"))
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]


def test_a_bngsim_records_options_are_as_before_engines():
    assert D.record_options({}) == {"sim": {}, "run": {}}
    assert D.record_options({"sim": {"jacobian": "fd"}, "run": {}}) == {
        "sim": {"jacobian": "fd"},
        "run": {},
    }
    assert D.record_options({"engine": "amici"}) == {"sim": {}, "run": {}, "engine": "amici"}
    assert D.record_options({"engine": None}) == {"sim": {}, "run": {}}


def test_a_record_holds_one_engine(tmp_path):
    head = {k: "x" for k in D.IDENTITY} | {"values": ["0x0p+0"]}
    head["options"] = D.record_options({})
    D.open_record(tmp_path, head)
    with pytest.raises(D.RecordError, match="options"):
        D.open_record(tmp_path, {**head, "options": D.record_options({"engine": "amici"})})


def test_the_arm_and_the_attribution_are_not_in_the_suites_digest():
    assert {"_amici.py", "_attribute.py", "discontinuity_amici.py"} <= D.NOT_IN_SUITE_DIGEST


def test_a_bngsim_records_build_is_bngsims():
    assert D.engine_identity(None) == D.build_identity()
    with pytest.raises(ValueError, match="no engine"):
        D.engine_identity("nope")


def test_the_cli_refuses_bngsim_options_on_amici_and_reads_a_keys_file(tmp_path):
    import discontinuity_draws as CLI

    args = type(
        "A", (), {"sim_option": [("jacobian", "fd")], "run_option": None, "engine": "amici"}
    )()
    with pytest.raises(SystemExit, match="bngsim's"):
        CLI._options(args)
    args.sim_option = None
    assert CLI._options(args) == {"sim": {}, "run": {}, "engine": "amici"}
    f = tmp_path / "k"
    f.write_text("# points\na|b\n\n c|d \n")
    assert CLI._keys_from(str(f)) == {"a|b", "c|d"}
    f.write_text("# none\n")
    with pytest.raises(SystemExit, match="lists no key"):
        CLI._keys_from(str(f))
    assert CLI._keys_from(None) is None


def test_a_job_runs_its_draws_on_the_engine_its_record_names(tmp_path, monkeypatch):
    """A job's process passes the record's engine to every draw, and writes the
    engine's build id on each line."""
    case = BY_NAME["step_time"]
    p = point(1e-6, Uniform(4))
    seen = []
    monkeypatch.setattr(S, "warm", lambda *a, **k: None)
    monkeypatch.setattr(D, "engine_identity", lambda engine: {"id": f"id-{engine}"})

    def fake(c, pts, d, options=None):
        seen.append(options)
        return [S.Row(case.row_id(()), p.method, "PASS", extra={"state_ratio": 1.0})]

    monkeypatch.setattr(D, "run_draw", fake)
    out = tmp_path / "job.jsonl"
    spec = {
        "row_id": case.row_id(()),
        "case": case.name,
        "row": [],
        "keys": [case.key(p)],
        "indices": [0],
        "ds": [(0.0).hex()],
        "options": D.record_options({"engine": "amici"}),
        "paths": D._paths(),
        "out": str(out),
    }
    D._job(spec)
    assert [o.engine for o in seen] == ["amici"] and not seen[0].sim and not seen[0].run
    assert json.loads(out.read_text())["build_id"] == "id-amici"


def test_record_on_amici_leaves_out_what_amici_is_not_given(tmp_path, monkeypatch):
    import discontinuity_draws as CLI

    calls = {}

    def restrict(rows, log=print):
        calls["rows"] = sum(len(pts) for _, _, pts in rows.values())
        keep = {rid: v for rid, v in list(rows.items())[:1]}
        return keep, {
            "cases": {"step_time": {"in": True, "build_seconds": 1.0}},
            "points_out": {"x|y": "no"},
        }

    def run_record(root, rows, set_name, indices, **kw):
        calls["options"] = kw["options"]
        calls["kept"] = len(rows)
        return {"ran": 0, "lost": 0, "seconds": 0}

    monkeypatch.setattr(A, "restrict", restrict)
    monkeypatch.setattr(D, "run_record", run_record)
    assert (
        CLI.main(
            [
                "record",
                str(tmp_path / "r"),
                "--set",
                "d0",
                "--cases",
                "step_time",
                "--engine",
                "amici",
            ]
        )
        == 0
    )
    assert calls["options"] == {"sim": {}, "run": {}, "engine": "amici"} and calls["kept"] == 1
    assert calls["rows"] == len(BY_NAME["step_time"]._product())
    cover = json.loads((tmp_path / "r" / A.COVERAGE).read_text())
    assert cover["points_out"] == {"x|y": "no"}


def test_a_selection_without_amici_is_restricted_by_point_kind_and_by_case(monkeypatch):
    rows = D.select([BY_NAME["coincident_and"], BY_NAME["table_index_function"]])
    built = []

    def coverage(cases, log=print):
        built.extend(c.name for c in cases)
        return {
            c.name: (
                {"in": True} if c.name == "coincident_and" else {"in": False, "why": "no tfun"}
            )
            for c in cases
        }

    monkeypatch.setattr(A, "coverage", coverage)
    kept, cover = A.restrict(rows, log=lambda m: None)
    case = BY_NAME["coincident_and"]
    owed = {
        case.key(p)
        for p in case._product()
        if case.reference.owed(case.values(p.row), p.sens) is not None
    }
    tfun = {
        BY_NAME["table_index_function"].key(p) for p in BY_NAME["table_index_function"]._product()
    }
    assert set(cover["points_out"]) == owed | tfun
    assert all(
        v.startswith("case out: no tfun") for k, v in cover["points_out"].items() if k in tfun
    )
    kept_keys = {case.key(p) for c, _, pts in kept.values() for p in pts}
    assert kept_keys == {case.key(p) for p in case._product()} - owed
    assert sorted(built) == ["coincident_and", "table_index_function"]


# ── Synthetic records ───────────────────────────────────────────────────────


def _record(root, case, runs, engine=None, n=10, set_name=None, suite="s", lost=()):
    """A record of ``case``'s points over n draws: ``runs[key]`` is a list of
    (outcome, subclass, ratio, note) per draw; every other point passes at a
    ratio of 1."""
    set_name = set_name or f"random:7:{n}"
    ds = D.draw_set(set_name)
    head = {
        "schema": D.SCHEMA,
        "label": engine or "bngsim",
        "set": {"name": set_name, "n": len(ds), "digest": D.set_digest(ds)},
        "values": [d.hex() for d in ds],
        "build": {"bngsim": "0"}
        if engine is None
        else {"engine": engine, "amici": "1", "bngsim": {"bngsim": "0"}},
        "build_id": engine or "b",
        "suite": suite,
        "options": D.record_options({"engine": engine}),
        "env": {},
        "judges": D._judges([case]),
        "host": {"cpu": "test"},
    }
    D.open_record(root, head)
    lists, lines = [], []
    for row in case.rows():
        keys = [case.key(p) for p in case._product(row)]
        lists.append(keys)
        for i, d in enumerate(ds):
            o, sub, sr, notes, judged = "", {}, [], {}, ""
            for j, k in enumerate(keys):
                out, s, ratio, note = runs.get(k, [("PASS", None, 1.0, "")] * len(ds))[i]
                o += D.CODE[out]
                if s:
                    sub[str(j)] = s
                if note:
                    notes[str(j)] = note
                sr.append(ratio)
                judged += "1" if out in ("PASS", "DIFF") and ratio is not None else "0"
            line = {
                "row": case.row_id(row),
                "case": case.name,
                "i": i,
                "d": d.hex(),
                "keys": D.keys_id(keys),
                "build_id": engine or "b",
                "suite": suite,
                "o": o,
                "sub": sub,
                "sr": sr,
                "cr": [None] * len(keys),
                "j": judged,
                "s": [0.001] * len(keys),
                "n": notes,
            }
            if (case.row_id(row), i) in lost:
                line = D.lost_line(
                    case.row_id(row),
                    case.name,
                    i,
                    d,
                    keys,
                    "dead",
                    {"build_id": engine or "b", "suite": suite},
                )
            lines.append(line)
    D.add_keys(root, lists)
    (root / "runs" / "x.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return root


def _wrong(col="dX()/dc", ratio=5e3):
    return (
        "DIFF",
        None,
        ratio,
        f"species 1x tol (k 1000), columns {ratio}x tol (k 1000); worst {col} at t=25: 1 vs 2, {ratio}x tol",
    )


def _cverr():
    return (
        "EXCEPTION",
        "solver",
        None,
        "SimulationError: CVODE integration failed with flag=-3 (CV_ERR_FAILURE)",
    )


def _ok():
    return ("PASS", None, 1.0, "")


@pytest.fixture
def pair(tmp_path):
    """A case's keys, and a function making a bngsim and an AMICI record of it."""
    case = BY_NAME["step_time"]
    row = case.rows()[0]
    pts = case._product(row)
    keys = [case.key(p) for p in pts]

    def make(b_runs, a_runs, **kw):
        rb = _record(tmp_path / "bn", case, b_runs, **kw)
        ra = _record(tmp_path / "am", case, a_runs, engine="amici", **kw)
        return T.attribute(rb, ra, {case.name: case})

    return case, keys, make


def test_a_point_bngsim_fails_and_amici_passes_is_bngsims_design(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({k: [_wrong()] * 10}, {})
    line = res["lines"][k]
    assert line["verdict"] == "design" and line["b"] == [10, 10] and line["a"] == [10, 0]
    assert line["bk"] == ["wrong:dX()/dc"] and line["ak"] == []


def test_a_point_amici_fails_and_bngsim_passes_is_amicis(pair):
    case, keys, make = pair
    k = keys[3]
    assert make({}, {k: [_cverr()] * 10})["lines"][k]["verdict"] == "amici"


def test_both_failing_alike_with_amici_right_on_the_controls_is_an_integrator_limit(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({k: [_wrong(ratio=4e3)] * 10}, {k: [_wrong(ratio=6e3)] * 10})
    line = res["lines"][k]
    assert line["verdict"] == "integrator"
    assert line["ctrl"][0] > 0 and line["ctrl"][1] == 0


def test_both_failing_in_different_ways_is_both(pair):
    case, keys, make = pair
    k = keys[3]
    assert make({k: [_wrong()] * 10}, {k: [_cverr()] * 10})["lines"][k]["verdict"] == "both"


def test_one_column_ten_times_worse_in_one_engine_is_not_one_limit(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({k: [_wrong(ratio=6.2e4)] * 10}, {k: [_wrong(ratio=5e3)] * 10})
    assert res["lines"][k]["verdict"] == "both"  # 12.4 times apart


def test_the_rule_is_the_comparisons():
    assert T.Q == ST.Q == 0.01
    assert T.SAME_RATIO == 10.0


def test_both_failing_where_amici_fails_the_controls_has_no_oracle(pair):
    case, keys, make = pair
    k, ctrl = keys[3], keys[2]  # the same row and grid, another tolerance
    assert T.split_key(k)[1] == T.split_key(ctrl)[1]
    res = make({k: [_wrong()] * 10}, {k: [_wrong()] * 10, ctrl: [_cverr()] * 10})
    assert res["lines"][k]["verdict"] == "no_oracle"
    assert res["lines"][ctrl]["verdict"] == "amici"


def test_a_rare_failure_on_one_side_is_rare(pair):
    case, keys, make = pair
    k = keys[3]
    assert make({k: [_wrong()] + [_ok()] * 9}, {})["lines"][k]["verdict"] == "rare"


def test_a_points_q_is_benjamini_hochbergs_over_every_point_compared(pair):
    case, keys, make = pair
    runs_b = {keys[3]: [_wrong()] * 10, keys[4]: [_wrong()] * 3 + [_ok()] * 7}
    res = make(runs_b, {})
    lines = res["lines"]
    p = {
        k: ST.fisher(x["b"][1], x["b"][0] - x["b"][1], x["a"][1], x["a"][0] - x["a"][1])
        for k, x in lines.items()
    }
    q = ST.bh(p)
    for k in (keys[3], keys[4]):
        assert lines[k]["q"] == T._sig(q[k]) != T._sig(p[k])


def test_points_neither_engine_fails_pass(pair):
    case, keys, make = pair
    res = make({}, {})
    assert {x["verdict"] for x in res["lines"].values()} == {"pass"}


def test_a_pair_of_records_must_be_bngsim_and_amici_of_one_set_and_suite(tmp_path):
    case = BY_NAME["step_time"]
    cases = {case.name: case}
    bn = _record(tmp_path / "bn", case, {})
    am = _record(tmp_path / "am", case, {}, engine="amici")
    with pytest.raises(T.PairError, match="amici engine"):
        T.attribute(bn, bn, cases)
    with pytest.raises(T.PairError, match="engine"):
        T.attribute(am, am, cases)
    other = _record(tmp_path / "am2", case, {}, engine="amici", set_name="random:8:10")
    with pytest.raises(T.PairError, match="set"):
        T.attribute(bn, other, cases)
    other = _record(tmp_path / "am3", case, {}, engine="amici", suite="t")
    with pytest.raises(T.PairError, match="suite"):
        T.attribute(bn, other, cases)


def test_records_with_lost_runs_are_refused(tmp_path):
    case = BY_NAME["step_time"]
    row = case.row_id(case.rows()[0])
    bn = _record(tmp_path / "bn", case, {}, lost={(row, 3)})
    am = _record(tmp_path / "am", case, {}, engine="amici")
    with pytest.raises(T.PairError, match="lost"):
        T.attribute(bn, am, {case.name: case})


def test_plan_sets_apart_a_point_either_engine_takes_long_on_failing_or_not():
    import discontinuity_amici as CLI

    times = {
        "a|1": [0.001, 0.002],
        "a|2": [0.001, 0.06],  # AMICI's slow failure, as on the triangles
        "a|3": [0.2, None],  # a point AMICI is not given
        "a|4": [0.0499, 0.0499],
        "a|5": [0.05, 0.001],
    }
    fast, slow = CLI.split_by_time(times)
    assert fast == {"a|1", "a|4"} and slow == {"a|2", "a|3", "a|5"}
    assert CLI.SLOW_SECONDS == 0.05
    assert CLI.split_by_time(times, 0.1) == ({"a|1", "a|2", "a|4", "a|5"}, {"a|3"})


def test_plan_times_each_point_on_both_engines_where_amici_is_given_it(monkeypatch):
    import discontinuity_amici as CLI

    case = BY_NAME["coincident_and"]
    calls = []
    monkeypatch.setattr(S, "warm", lambda *a, **k: None)
    monkeypatch.setattr(A, "engine", lambda c: None)

    def run(c, p, options=None):
        calls.append((case.key(p), None if options is None else options.engine))
        return None

    monkeypatch.setattr(S, "run_point", run)
    times = CLI._time_case("coincident_and")
    owed = {case.key(p) for p in case._product() if A.point_out(case, p) is not None}
    assert owed and set(times) == {case.key(p) for p in case._product()}
    assert all(times[k][1] is None for k in owed)
    assert all(times[k][1] is not None for k in set(times) - owed)
    assert {k for k, e in calls if e == "amici"} == set(times) - owed


def test_the_flip_table_is_never_written_from_an_amici_record(tmp_path):
    case = BY_NAME["step_time"]
    am = _record(tmp_path / "am", case, {}, engine="amici")
    g = G.generate({"runs1915": am}, dict(BY_NAME))
    assert any("amici engine, not bngsim" in p for p in g.problems)


# ── The rules on their own ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("sig", "kind"),
    [
        ("tol:dX()/dc@x", "wrong:dX()/dc"),
        ("tol:X()", "wrong:X()"),
        ("diff", "wrong:?"),
        ("short_row", "row"),
        ("late_row", "row"),
        ("cverr", "solver"),
        ("too_close", "solver"),
        ("stall", "solver"),
        ("EXCEPTION:amici:restart", "solver"),
        ("timeout", "budget"),
        ("owed_returned", "owed"),
        ("lost:dead", None),
        ("converge:DIFF", "converge:DIFF"),
    ],
)
def test_each_signature_has_its_kind(sig, kind):
    assert T.kind_of(sig) == kind


def test_the_same_way_is_a_shared_kind_and_for_a_wrong_answer_a_like_size():
    assert T.same_way(["solver"], ["solver", "wrong:X()"], None, None)
    assert T.same_way(["wrong:X()"], ["wrong:X()"], 1e3, 9e3)
    assert not T.same_way(["wrong:X()"], ["wrong:X()"], 1e3, 1.1e4)
    assert T.same_way(["wrong:X()"], ["wrong:X()"], None, 1e3)
    assert not T.same_way(["wrong:X()"], ["wrong:Y()"], 1e3, 1e3)
    assert not T.same_way([], ["solver"], None, None)


@pytest.mark.parametrize(
    ("b", "a", "q", "credible", "same", "want"),
    [
        ((10, 0), (10, 0), 1.0, True, True, "pass"),
        ((10, 10), (10, 0), 1e-4, False, False, "design"),
        ((10, 10), (10, 2), 1e-3, False, False, "design"),
        ((10, 0), (10, 10), 1e-4, True, False, "amici"),
        ((10, 3), (10, 4), 0.9, True, True, "integrator"),
        ((10, 3), (10, 4), 0.9, True, False, "both"),
        ((10, 3), (10, 4), 0.9, False, True, "no_oracle"),
        ((10, 1), (10, 0), 1.0, True, True, "rare"),
        ((10, 0), (10, 1), 1.0, False, True, "rare"),
    ],
)
def test_each_verdict(b, a, q, credible, same, want):
    assert T.verdict(b, a, q, credible, same) == want


def test_a_points_controls_are_its_row_and_grids_passing_points_else_its_rows():
    lines = {
        "c[r=1]|rtol=1e-6,grid=u4,sens=none": {"b": [1, 0]},
        "c[r=1]|rtol=1e-8,grid=u4,sens=none": {"b": [1, 1]},
        "c[r=1]|rtol=1e-6,grid=u31,sens=none": {"b": [1, 0]},
        "c[r=1]|rtol=1e-8,grid=aligned2,sens=none": {"b": [1, 1]},
        "c[r=1]|converge,grid=u4,sens=none": {"b": [1, 0]},
        "c[r=2]|rtol=1e-6,grid=u4,sens=none": {"b": [1, 1]},
    }
    ctrl = T.controls(lines)
    assert ctrl["c[r=1]|rtol=1e-8,grid=u4,sens=none"] == ["c[r=1]|rtol=1e-6,grid=u4,sens=none"]
    # A point is never its own control: u4's one passing point falls back to
    # the row's others.
    assert ctrl["c[r=1]|rtol=1e-6,grid=u4,sens=none"] == ["c[r=1]|rtol=1e-6,grid=u31,sens=none"]
    assert ctrl["c[r=1]|rtol=1e-8,grid=aligned2,sens=none"] == [
        "c[r=1]|rtol=1e-6,grid=u31,sens=none",
        "c[r=1]|rtol=1e-6,grid=u4,sens=none",
    ]
    assert ctrl["c[r=1]|converge,grid=u4,sens=none"] == ["c[r=1]|rtol=1e-6,grid=u4,sens=none"]
    assert ctrl["c[r=2]|rtol=1e-6,grid=u4,sens=none"] == []
    line = {
        "b": [10, 5],
        "a": [10, 5],
        "q": 1.0,
        "ctrl": [0, 0],
        "bk": ["solver"],
        "ak": ["solver"],
    }
    assert T.verdict_of(line) == "no_oracle"  # no control vouches for AMICI


def test_written_verdicts_read_back_and_render_the_same_report(pair, tmp_path):
    case, keys, make = pair
    res = make({keys[3]: [_wrong()] * 10}, {keys[5]: [_cverr()] * 10})
    out = tmp_path / "out"
    T.write(res, out)
    back = T.read(out)
    assert back["lines"] == res["lines"]
    assert (out / "REPORT.md").read_text() == T.report_md(back)
    assert {p.name for p in (out / "verdicts").glob("*.jsonl")} == {"step.jsonl"}


# ── The committed verdicts ──────────────────────────────────────────────────


def test_every_committed_verdict_follows_from_its_line():
    lines = T.read()["lines"]
    wrong = [k for k, x in lines.items() if T.verdict_of(x) != x["verdict"]]
    assert not wrong, wrong[:5]


def test_every_committed_lines_controls_and_q_follow_from_the_lines():
    data = T.read()
    lines = data["lines"]
    ctrl = T.controls(lines)
    bad = [
        k
        for k, x in lines.items()
        if x["ctrl"] != [len(ctrl[k]), sum(1 for c in ctrl[k] if lines[c]["a"][1])]
    ]
    assert not bad, bad[:5]
    p = {
        k: ST.fisher(x["b"][1], x["b"][0] - x["b"][1], x["a"][1], x["a"][0] - x["a"][1])
        for k, x in lines.items()
    }
    q = ST.bh(p)
    bad = [k for k, x in lines.items() if "q" in x and x["q"] != T._sig(q[k])]
    assert not bad, bad[:5]
    assert all("q" in x for x in lines.values() if x["b"][1] or x["a"][1])
    assert data["rule"] == {"q": T.Q, "same_ratio": T.SAME_RATIO}


def test_the_committed_report_is_rendered_from_the_committed_lines():
    assert (T.OUT / "REPORT.md").read_text() == T.report_md(T.read())


def test_the_committed_records_are_bngsim_and_amici_of_one_set_and_suite():
    recs = T.read()["records"]
    assert recs["amici"]["build"]["engine"] == "amici" and "engine" not in recs["bngsim"]["build"]
    assert recs["amici"]["set"] == recs["bngsim"]["set"]
    assert recs["amici"]["suite"] == recs["bngsim"]["suite"]


def test_every_case_or_point_amici_was_not_given_says_why():
    cover = T.read()["coverage"]
    assert all(c["why"] for c in cover["cases"].values() if not c["in"])
    assert all(cover["points_out"].values())
    lines = T.read()["lines"]
    assert not set(cover["points_out"]) & set(lines)


# ── With AMICI ──────────────────────────────────────────────────────────────


@pytest.fixture
def amici_cache(tmp_path, monkeypatch):
    pytest.importorskip("amici")
    monkeypatch.setattr(A, "CACHE", tmp_path / "amici")
    monkeypatch.setattr(A, "_BUILT", {})
    monkeypatch.setattr(A, "_FAILED", {})
    return tmp_path / "amici"


def test_amici_runs_a_switch_and_its_columns_as_the_reference_says(amici_cache):
    """step_time's dX/dc at its crossing, plain and with columns, in AMICI,
    with every value the suite set held to the bit."""
    case = BY_NAME["step_time"]
    opts = S.Options(engine="amici")
    for p in (point(1e-8, Aligned(31)), point(1e-8, Aligned(31), ("k0", "k1", "c"))):
        r = S.run_point(case, p, options=opts)
        assert r.outcome == "PASS", r.note
        assert r.backend == "amici"
    # The values AMICI ran with, after a run with columns: a log-scaled
    # parameter is recomputed as exp(log(v)) as AMICI runs, which is not 25.0.
    built = A.engine(case)
    held = dict(zip(built.free_ids, built.model.get_unscaled_parameters(), strict=True))
    assert all(held[A.PREFIX + k] == v for k, v in case.values(()).items())
    assert case.values(())["c"] == 25.0
    ident = A.identity()
    assert ident["engine"] == "amici" and ident["sundials"] != "?" and ident["id"]
