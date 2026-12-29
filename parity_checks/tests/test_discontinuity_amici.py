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
    case = BY_NAME["coincident_state"]
    owed = [
        p for p in case._product() if case.reference.owed(case.values(p.row), p.sens) is not None
    ]
    assert owed and all("owes a refusal" in A.point_out(case, p) for p in owed)
    case = BY_NAME["coincident_and"]
    permits = {p: case.reference.permitted(case.values(p.row), p.sens) for p in case._product()}
    sided = [p for p, permit in permits.items() if permit is not None and permit.one_sided]
    assert sided and all("one-sided" in A.point_out(case, p) for p in sided)
    ulp_off = [p for p, permit in permits.items() if permit is not None and not permit.one_sided]
    assert ulp_off and all(A.point_out(case, p) is None for p in ulp_off)
    assert A.point_out(BY_NAME["step_time"], point(1e-6, Uniform(4))) is None
    # A compiled twin repeats its ode point on another of bngsim's backends.
    case = BY_NAME["step_state"]
    twins = [p for p in case._product() if p.engine in case.axes.plain_engines]
    assert twins and all("twin" in A.point_out(case, p) for p in twins)


def test_output_times_are_the_grids_from_the_windows_start():
    window = (0.0, 30.0)
    assert A.timepoints(Uniform(4).request(window, ()), window) == [0.0, 10.0, 20.0, 30.0]
    for grid in (Aligned(4), Offset(4), Sampled(4)):
        req = grid.request(window, (25.0,))
        assert A.timepoints(req, window) == req["sample_times"]
    with pytest.raises(ValueError, match="start"):
        A.timepoints({"sample_times": [1.0, 2.0]}, window)


def test_each_columns_parameter_is_written_in_place_as_scale_times_unit_plus_shift():
    import libsbml

    text, _ = A.prefixed(_SBML, "net")
    out = A.unit_columns(text, ["k", "x0"])
    m = libsbml.readSBMLFromString(out).getModel()
    assert m.getParameter("bs_k") is None and m.getParameter("bs_x0") is None
    for q, v in (("k", 0.5), ("x0", 1.0)):
        got = [m.getParameter(f"bs_{q}{x}").getValue() for x in (A.SCALE, A.UNIT, A.SHIFT)]
        assert got == [v, 1.0, 0.0]
        assert all(m.getParameter(f"bs_{q}{x}").getConstant() for x in (A.SCALE, A.UNIT, A.SHIFT))
    # A formula that is the parameter alone, and one that reads it among others.
    ia = libsbml.formulaToL3String(m.getInitialAssignmentBySymbol("bs_X").getMath())
    assert ia == "bs_x0__s * bs_x0__u + bs_x0__z"
    law = libsbml.formulaToL3String(m.getReaction("bs_r").getKineticLaw().getMath())
    assert law == "bs_f(bs_k__s * bs_k__u + bs_k__z) * bs_X"
    trigger = libsbml.formulaToL3String(m.getEvent("bs_e").getTrigger().getMath())
    assert "bs_k__s * bs_k__u + bs_k__z" in trigger
    # The function's own argument is not a model parameter, and is left alone.
    assert (
        libsbml.formulaToL3String(m.getFunctionDefinition("bs_f").getMath()) == "lambda(k, k * 2)"
    )


def test_a_formula_still_reading_a_column_after_the_rewrite_is_refused(monkeypatch):
    import libsbml

    monkeypatch.setattr(libsbml.ASTNode, "replaceArgument", lambda self, name, arg: None)
    text, _ = A.prefixed(_SBML, "net")
    with pytest.raises(A.CannotExpress, match="still reads"):
        A.unit_columns(text, ["k"])


class _FakeModel:
    """The calls the arm makes of an AMICI model, holding values as AMICI does,
    and moving one as it runs where asked."""

    def __init__(self, free, moves=None):
        self.free = list(free)
        self.vals = dict.fromkeys(self.free, 0.0)
        self.moves = moves or {}

    def set_parameter_scale(self, scale):
        pass

    def set_free_parameter_by_id(self, pid, v):
        self.vals[pid] = float(v)

    def get_unscaled_parameters(self):
        return [self.vals[k] for k in self.free]

    def simulate(self, solver=None):
        self.vals.update(self.moves)


def test_a_value_amici_does_not_hold_to_the_bit_is_a_harness_fault():
    pytest.importorskip("amici")
    built = types.SimpleNamespace(
        columns=frozenset({"c"}), free_ids=["bs_c__s", "bs_c__u", "bs_c__z", "bs_k"]
    )
    model = _FakeModel(built.free_ids)
    A.set_parameters(model, built, {"c": 25.0, "k": 0.5})
    assert model.vals == {"bs_c__s": 25.0, "bs_c__u": 1.0, "bs_c__z": 0.0, "bs_k": 0.5}
    model.vals["bs_c__s"] = 25.0 - 3.552713678800501e-15
    with pytest.raises(RuntimeError, match="other values"):
        A.held_values(model, built.free_ids, A.held(built, {"c": 25.0, "k": 0.5}))
    A.held_values(model, built.free_ids, {"bs_k": 0.5})  # the others still hold


def test_a_value_amici_moves_as_it_runs_is_caught_after_the_run(monkeypatch):
    """execute reads the values back after the run: AMICI recomputed a
    log-scaled parameter as exp(log(v)) when it ran (#2036's first record)."""
    pytest.importorskip("amici")
    case = BY_NAME["step_time"]
    free = [
        "bs_k0__s",
        "bs_k0__u",
        "bs_k0__z",
        "bs_k1__s",
        "bs_k1__u",
        "bs_k1__z",
        "bs_k_clock",
        "bs_c__s",
        "bs_c__u",
        "bs_c__z",
    ]
    model = _FakeModel(free, moves={"bs_c__s": 25.0 - 3.552713678800501e-15})

    class _Solver:
        def __getattr__(self, name):
            return lambda *a, **k: None

    model.create_solver = _Solver
    model.set_t0 = model.set_timepoints = model.set_parameter_list = lambda *a: None
    built = types.SimpleNamespace(
        engine=types.SimpleNamespace(model=model, state_ids=[]),
        names={},
        free_ids=free,
        columns=frozenset({"c", "k0", "k1"}),
        model=model,
    )
    monkeypatch.setattr(A, "engine", lambda c: built)
    with pytest.raises(RuntimeError, match="other values"):
        A.execute(case, point(1e-8, Uniform(4)), {"n_points": 4}, 1e-10)


_STEP_FREE = [
    "bs_k0__s",
    "bs_k0__u",
    "bs_k0__z",
    "bs_k1__s",
    "bs_k1__u",
    "bs_k1__z",
    "bs_k_clock",
    "bs_c__s",
    "bs_c__u",
    "bs_c__z",
]


def _recording_engine(status):
    """step_time's engine as a fake AMICI model that records every setting
    the arm makes, and returns a run of ``status``."""
    calls = []

    class _Solver:
        def __getattr__(self, name):
            return lambda *a: calls.append((name, *a))

    class _Model(_FakeModel):
        def create_solver(self):
            return _Solver()

        def set_t0(self, t):
            calls.append(("set_t0", t))

        def set_timepoints(self, ts):
            calls.append(("set_timepoints", list(ts)))

        def set_parameter_list(self, ix):
            calls.append(("set_parameter_list", list(ix)))

        def simulate(self, solver=None):
            ts = np.linspace(5.0, 30.0, 4)
            return types.SimpleNamespace(
                status=status, ts=ts, x=np.ones((4, 1)), sx=np.ones((4, 3, 1))
            )

    model = _Model(_STEP_FREE)
    built = types.SimpleNamespace(
        engine=types.SimpleNamespace(model=model, state_ids=["bs_X"]),
        names={"X": "bs_X"},
        free_ids=_STEP_FREE,
        columns=frozenset({"c", "k0", "k1"}),
        model=model,
    )
    return built, calls


def test_execute_sets_the_solver_as_the_point_asks_from_the_windows_start(monkeypatch):
    """Each tolerance, the budget, the window's start (5 here, not 0), the
    output times and, with columns, the forward staggered method on the
    columns' unit parameters."""
    pytest.importorskip("amici")
    import dataclasses

    import amici.sim.sundials as ss

    case = dataclasses.replace(BY_NAME["step_time"], t_span=(5.0, 30.0))
    values = case.values(())
    assert all(values[q] != 0 for q in ("k0", "k1", "c"))
    built, calls = _recording_engine(0)
    monkeypatch.setattr(A, "engine", lambda c: built)
    r = A.execute(case, point(1e-8, Uniform(4), ("k0", "k1", "c")), {"n_points": 4}, 3e-11)
    assert calls == [
        ("set_t0", 5.0),
        ("set_timepoints", [5.0, 5.0 + 25.0 / 3, 5.0 + 50.0 / 3, 30.0]),
        ("set_relative_tolerance", 1e-8),
        ("set_absolute_tolerance", 3e-11),
        ("set_max_steps", A.MAX_STEPS),
        ("set_max_time", float(case.timeout)),
        ("set_parameter_list", [_STEP_FREE.index(f"bs_{q}__u") for q in ("k0", "k1", "c")]),
        ("set_sensitivity_order", ss.SensitivityOrder_first),
        ("set_sensitivity_method", ss.SensitivityMethod_forward),
        ("set_internal_sensitivity_method", ss.InternalSensitivityMethod_staggered),
        ("set_relative_tolerance_fsa", 1e-8),
        ("set_absolute_tolerance_fsa", 3e-11),
    ]
    assert r.names == ["X"] and r.sens_params == ["k0", "k1", "c"] and r.backend == "amici"
    # Each unit column is v * dx/dq, divided back by v.
    assert r.sens.shape == (4, 1, 3)
    assert np.array_equal(r.sens[0, 0], [1 / values["k0"], 1 / values["k1"], 1 / values["c"]])
    calls.clear()
    A.execute(case, point(1e-6, Uniform(4)), {"n_points": 4}, 1e-9)
    assert ("set_sensitivity_order", ss.SensitivityOrder_none) in calls
    assert not [c for c in calls if c[0] == "set_parameter_list" or c[0].endswith("_fsa")]


def test_a_run_that_stops_short_raises_amicis_failure(monkeypatch):
    pytest.importorskip("amici")
    case = BY_NAME["step_time"]
    built, _ = _recording_engine(-3)
    monkeypatch.setattr(A, "engine", lambda c: built)
    with pytest.raises(A.AmiciFailure) as e:
        A.execute(case, point(1e-8, Uniform(4)), {"n_points": 4}, 1e-10)
    assert (e.value.outcome, e.value.subclass) == ("EXCEPTION", "solver")
    assert "CV_ERR_FAILURE" in str(e.value)


def test_a_parameter_the_suite_sets_that_amici_does_not_hold_free_is_out(monkeypatch):
    import bngsim._check_amici as CA

    case = BY_NAME["step_time"]
    eng = types.SimpleNamespace(
        free_ids=[
            "bs_k0__s",
            "bs_k0__u",
            "bs_k0__z",
            "bs_k1__s",
            "bs_k1__u",
            "bs_k1__z",
            "bs_c__s",
            "bs_c__u",
            "bs_c__z",
        ],
        cached=True,
    )
    seen = []

    def build(amici, text):
        seen.append(CA.CACHE_DIR)
        return eng

    monkeypatch.setattr(CA, "_import_amici", lambda: None)
    monkeypatch.setattr(CA, "build_engine", build)
    own = CA.CACHE_DIR
    with pytest.raises(A.CannotExpress, match="k_clock"):
        A._build(case)  # k_clock is no column of step_time's, and not free here
    eng.free_ids = [*eng.free_ids, "bs_k_clock"]
    assert A._build(case).columns == frozenset({"c", "k0", "k1"})
    # Each build goes to the suite's cache, and bngsim's own check gets its
    # cache back after it, failed builds too.
    assert seen == [A.CACHE, A.CACHE] and CA.CACHE_DIR is own

    def fails(amici, text):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(CA, "build_engine", fails)
    with pytest.raises(RuntimeError, match="no compiler"):
        A._build(case)
    assert CA.CACHE_DIR is own


def test_a_column_the_model_sets_by_a_rule_or_an_event_is_refused():
    text, _ = A.prefixed(_SBML, "net")
    with pytest.raises(A.CannotExpress, match="no constant parameter"):
        A.unit_columns(text, ["amt"])  # an event sets it
    with pytest.raises(A.CannotExpress, match="no constant parameter"):
        A.unit_columns(text, ["nope"])


def test_the_row_sets_each_columns_scale_unit_and_shift_and_every_other_value_as_itself():
    built = types.SimpleNamespace(columns=frozenset({"c"}))
    assert A.held(built, {"c": 25.0, "k": 0.5}) == {
        "bs_c__s": 25.0,
        "bs_c__u": 1.0,
        "bs_c__z": 0.0,
        "bs_k": 0.5,
    }


def test_a_column_is_taken_of_the_unit_or_at_zero_of_the_shift_and_divided_back():
    values = {"a": 2.0, "b": 0.0, "c": -0.5}
    assert A.column_ids(None, ("a", "b", "c"), values) == ["bs_a__u", "bs_b__z", "bs_c__u"]
    sx = np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2)  # (time, column, state)
    out = A.unscale(sx, ("a", "b", "c"), values)
    assert out.shape == (2, 2, 3)  # (time, state, column)
    assert np.array_equal(out[:, :, 0], sx[:, 0, :] / 2.0)
    assert np.array_equal(out[:, :, 1], sx[:, 1, :])
    assert np.array_equal(out[:, :, 2], sx[:, 2, :] / -0.5)


def test_every_case_with_columns_writes_them_in_place_and_reads_back_whole():
    """The rewrite on every case's own SBML: every column's parameter gone
    from every formula, no case refused, and a case's other parameters kept."""
    import libsbml

    for case in [c for c in BY_NAME.values() if not c.steady and any(c.axes.sens)]:
        try:
            text, _ = A.prefixed(A.sbml_of(case), case.fmt)
        except A.CannotExpress:
            continue  # a case the converter cannot write
        cols = A.columns_of(case)
        out = A.unit_columns(text, cols)
        m = libsbml.readSBMLFromString(out).getModel()
        assert all(m.getParameter(A.PREFIX + q) is None for q in cols), case.name
        rest = [k for k in case.params if k not in cols]
        assert all(m.getParameter(A.PREFIX + k) is not None for k in rest), case.name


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


def test_a_keys_file_says_how_many_of_its_keys_match_no_point(tmp_path, monkeypatch, capsys):
    import discontinuity_draws as CLI

    case = BY_NAME["step_time"]
    keys = [case.key(p) for p in case._product()]
    f = tmp_path / "k"
    f.write_text(f"{keys[0]}\n{keys[1]}\nstep_time|rtol=1e-7,grid=u4,sens=none\n")
    ran = {}

    def run_record(root, rows, set_name, indices, **kw):
        ran["keys"] = {k for _, _, pts in rows.values() for k in (case.key(p) for p in pts)}
        return {"ran": 0, "lost": 0, "seconds": 0}

    monkeypatch.setattr(D, "run_record", run_record)
    args = ["record", str(tmp_path / "r"), "--set", "d0", "--cases", "step_time"]
    assert CLI.main([*args, "--keys-from", str(f)]) == 0
    assert ran["keys"] == {keys[0], keys[1]}
    assert "--keys-from: 1 of its 3 keys match no point" in capsys.readouterr().out
    f.write_text(f"{keys[0]}\n")
    assert CLI.main([*args, "--keys-from", str(f)]) == 0
    assert "match no point" not in capsys.readouterr().out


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
    sided = {
        case.key(p)
        for p in case._product()
        if (permit := case.reference.permitted(case.values(p.row), p.sens)) and permit.one_sided
    }
    tfun = {
        BY_NAME["table_index_function"].key(p) for p in BY_NAME["table_index_function"]._product()
    }
    assert sided and set(cover["points_out"]) == sided | tfun
    assert all(
        v.startswith("case out: no tfun") for k, v in cover["points_out"].items() if k in tfun
    )
    kept_keys = {case.key(p) for c, _, pts in kept.values() for p in pts}
    assert kept_keys == {case.key(p) for p in case._product()} - sided
    assert sorted(built) == ["coincident_and", "table_index_function"]


# ── Synthetic records ───────────────────────────────────────────────────────


def _record(
    root,
    case,
    runs,
    engine=None,
    n=10,
    set_name=None,
    suite="s",
    lost=(),
    only=None,
    inner=None,
    keep=None,
):
    """A record of ``case``'s points over n draws: ``runs[key]`` is a list of
    (outcome, subclass, ratio, note) per draw; every other point passes at a
    ratio of 1. ``only`` (row id to the draws it ran) runs a row on some draws
    only, and ``keep`` (key to the draws it ran) a point, as ``plan`` sends
    some of a row's points to the first draws alone; ``inner`` is the bngsim
    build an AMICI record names."""
    set_name = set_name or f"random:7:{n}"
    ds = D.draw_set(set_name)
    head = {
        "schema": D.SCHEMA,
        "label": engine or "bngsim",
        "set": {"name": set_name, "n": len(ds), "digest": D.set_digest(ds)},
        "values": [d.hex() for d in ds],
        "build": {"bngsim": "0"}
        if engine is None
        else {
            "engine": engine,
            "amici": "1",
            "bngsim": {"bngsim": "0", **({"id": inner} if inner else {})},
        },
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
        row_keys = [case.key(p) for p in case._product(row)]
        for i, d in enumerate(ds):
            if only is not None and case.row_id(row) in only and i not in only[case.row_id(row)]:
                continue
            keys = [k for k in row_keys if keep is None or k not in keep or i in keep[k]]
            lists.append(keys)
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
    n, runs, failed = line["ctrl"]
    assert n > 0 and runs == 10 * n and failed == 0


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
    assert T.RATE == 0.05 and T.CONTROL_RATE == 0.01


def test_both_failing_where_amici_fails_the_controls_has_no_oracle(pair):
    case, keys, make = pair
    k, ctrl = keys[3], keys[23]  # the same row, grid and tolerance, with columns
    assert T.split_key(k) == T.split_key(ctrl)
    res = make({k: [_wrong()] * 10}, {k: [_wrong()] * 10, ctrl: [_cverr()] * 10})
    assert res["lines"][k]["ctrl"] == [1, 10, 10]
    assert res["lines"][k]["verdict"] == "no_oracle"
    assert res["lines"][ctrl]["verdict"] == "amici"


def test_a_control_at_another_tolerance_does_not_vouch_while_one_at_the_points_does(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({k: [_wrong()] * 10}, {k: [_wrong()] * 10, keys[2]: [_cverr()] * 10})
    assert res["lines"][k]["ctrl"] == [1, 10, 0]  # keys[23] alone
    assert res["lines"][k]["verdict"] == "integrator"


def test_a_control_amici_fails_on_one_run_in_ten_does_not_vouch(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({k: [_wrong()] * 10}, {k: [_wrong()] * 10, keys[23]: [_cverr()] + [_ok()] * 9})
    assert res["lines"][k]["ctrl"] == [1, 10, 1]
    assert res["lines"][k]["verdict"] == "no_oracle"


def test_both_failing_where_bngsim_passes_nothing_else_of_the_row_has_no_control(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({kk: [_wrong()] * 10 for kk in keys}, {k: [_wrong()] * 10})
    assert res["lines"][k]["ctrl"] == [0, 0, 0]
    assert res["lines"][k]["verdict"] == "no_control"
    assert res["lines"][keys[4]]["verdict"] == "design"


def test_a_one_sided_verdict_needs_the_other_engine_to_fail_on_at_most_one_run_in_20(pair):
    case, keys, make = pair
    k = keys[3]
    res = make({k: [_wrong()] * 40}, {k: [_wrong()] * 2 + [_ok()] * 38}, n=40)
    assert res["lines"][k]["a"] == [40, 2] and res["lines"][k]["verdict"] == "design"
    res = make({k: [_wrong()] * 40}, {k: [_wrong()] * 3 + [_ok()] * 37}, n=40)
    assert res["lines"][k]["q"] < T.Q  # beyond the draws, but AMICI fails 3 of 40
    # Both fail, then: AMICI's median is a passing run's ratio, 5e3 times
    # below bngsim's, so not in the same way.
    assert res["lines"][k]["am"] == 1.0 and res["lines"][k]["verdict"] == "both"


def test_a_point_is_read_over_the_draws_both_records_ran(tmp_path):
    case = BY_NAME["step_time"]
    cases = {case.name: case}
    row = case.row_id(case.rows()[0])
    k = case.key(case._product(case.rows()[0])[3])
    other = case.key(case._product(case.rows()[1])[3])
    # bngsim fails k on draws 4 to 9 only; AMICI ran its row on draws 0 to 3.
    bn = _record(tmp_path / "bn", case, {k: [_ok()] * 4 + [_wrong()] * 6, other: [_wrong()] * 10})
    am = _record(tmp_path / "am", case, {}, engine="amici", only={row: range(4)})
    lines = T.attribute(bn, am, cases)["lines"]
    assert lines[k]["b"] == [4, 0] and lines[k]["a"] == [4, 0] and lines[k]["verdict"] == "pass"
    assert lines[other]["b"] == [10, 10] and lines[other]["verdict"] == "design"
    # A record stopped and resumed: draws 0 to 2, then 5 and 6. Both are read
    # on the first three.
    am = _record(
        tmp_path / "am2", case, {k: [_wrong()] * 10}, engine="amici", only={row: (0, 1, 2, 5, 6)}
    )
    lines = T.attribute(bn, am, cases)["lines"]
    assert lines[k]["a"] == [3, 3] and lines[k]["b"] == [3, 0]
    conv = [x for kk, x in lines.items() if "|converge," in kk and kk.startswith("step_time|")]
    assert conv and all(x["a"][0] == x["b"][0] == 3 for x in conv)
    am = _record(tmp_path / "am3", case, {}, engine="amici", only={row: range(2, 6)})
    with pytest.raises(T.PairError, match="no first draw"):
        T.attribute(bn, am, cases)


def test_a_convergence_row_is_read_on_the_draws_its_group_ran_in_both(tmp_path):
    """Two records stopped and resumed at other draws, nine runs each: the
    convergence row's counts agree, but its draws do not. Both read on the
    first draw alone, as the row's points are."""
    case = BY_NAME["step_time"]
    cases = {case.name: case}
    row = case.row_id(case.rows()[0])
    bn = _record(tmp_path / "bn", case, {}, only={row: (0, 1, *range(3, 10))})
    am = _record(tmp_path / "am", case, {}, engine="amici", only={row: (0, *range(2, 10))})
    lines = T.attribute(bn, am, cases)["lines"]
    mine = [x for k, x in lines.items() if k.startswith("step_time|")]
    conv = [x for x in mine if "|converge," in x["key"]]
    assert conv and all(x["a"][0] == x["b"][0] == 1 for x in mine)
    members = T._members(cases)
    assert all(len(members[x["key"]]) >= 2 for x in conv)


@pytest.mark.parametrize("split", ["bngsim", "amici"])
def test_a_convergence_row_runs_on_the_draws_all_its_points_ran(tmp_path, split):
    """One record runs a group's tightest point on the first 4 draws alone, as
    plan sends a slow point there: the group's convergence row ran on those 4,
    and the other record's is read on them too."""
    case = BY_NAME["step_time"]
    cases = {case.name: case}
    row = case.rows()[0]
    members = T._members(cases)
    conv = next(k for k in members if k.startswith("step_time|"))
    tight = members[conv][-1]  # the group's tightest tolerance
    kw = {"keep": {tight: range(4)}}
    bn = _record(tmp_path / "bn", case, {}, **(kw if split == "bngsim" else {}))
    am = _record(tmp_path / "am", case, {}, engine="amici", **(kw if split == "amici" else {}))
    lines = T.attribute(bn, am, cases)["lines"]
    assert lines[conv]["b"][0] == lines[conv]["a"][0] == 4
    assert lines[tight]["b"][0] == lines[tight]["a"][0] == 4
    loose = members[conv][0]
    assert lines[loose]["b"][0] == lines[loose]["a"][0] == 10
    assert case.row_id(row) == "step_time"


def test_every_point_amici_holds_no_run_of_says_why(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    cases = {case.name: case}
    row = case.rows()[0]
    keys = [case.key(p) for p in case._product(row)]
    bn = _record(tmp_path / "bn", case, {})
    am = _record(tmp_path / "am", case, {}, engine="amici", only={case.row_id(row): ()})
    (am / A.COVERAGE).write_text(
        json.dumps({"cases": {}, "points_out": {keys[0]: "owes a refusal"}})
    )
    real = A.point_out
    monkeypatch.setattr(
        A, "point_out", lambda c, p: "a steady state" if c.key(p) == keys[1] else real(c, p)
    )
    res = T.attribute(bn, am, cases)
    out = res["coverage"]["points_out"]
    assert out[keys[0]] == "owes a refusal" and out[keys[1]] == "a steady state"
    assert all(out[k] == "not run in the AMICI record" for k in keys[2:])
    assert set(keys) <= set(res["only_bngsim"]) and not set(out) & set(res["lines"])
    conv = [k for k in res["only_bngsim"] if "|converge," in k]
    assert conv and all(out[k] == T.CONVERGE_OUT for k in conv)
    assert set(res["only_bngsim"]) <= set(out)


def test_an_amici_record_of_another_bngsim_build_is_refused(tmp_path):
    case = BY_NAME["step_time"]
    cases = {case.name: case}
    bn = _record(tmp_path / "bn", case, {})
    am = _record(tmp_path / "am", case, {}, engine="amici", inner="b")
    T.attribute(bn, am, cases)  # the bngsim record's own build
    am = _record(tmp_path / "am2", case, {}, engine="amici", inner="other")
    with pytest.raises(T.PairError, match="bngsim record's"):
        T.attribute(bn, am, cases)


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
        ("moved_row", "row"),
        ("cverr", "cvode:cverr"),
        ("too_close", "cvode:too_close"),
        ("conv", "cvode:conv"),
        ("too_much_work", "cvode:too_much_work"),
        ("stall", "stall"),
        ("EXCEPTION:amici:restart", "amici:restart"),
        ("timeout", "budget"),
        ("TIMEOUT:x", "budget"),
        ("owed_returned", "owed"),
        ("lost:dead", None),
        ("converge:DIFF", "converge:DIFF"),
    ],
)
def test_each_signature_has_its_kind(sig, kind):
    assert T.kind_of(sig) == kind


def test_the_same_way_is_a_shared_kind_and_for_a_wrong_answer_a_like_size():
    assert T.same_way(["cvode:cverr"], ["cvode:cverr", "wrong:X()"], None, None)
    assert not T.same_way(["cvode:cverr"], ["cvode:too_close"], None, None)
    # bngsim's restart making no progress is not AMICI's own restart check.
    assert not T.same_way(["stall"], ["amici:restart"], None, None)
    assert T.same_way(["wrong:X()"], ["wrong:X()"], 1e3, 9e3)
    assert not T.same_way(["wrong:X()"], ["wrong:X()"], 1e3, 1.1e4)
    assert T.same_way(["wrong:X()"], ["wrong:X()"], None, 1e3)
    assert not T.same_way(["wrong:X()"], ["wrong:Y()"], 1e3, 1e3)
    assert not T.same_way([], ["cvode:cverr"], None, None)
    # A time-out on both says the case is slow for both, not one limit.
    assert not T.same_way(["budget"], ["budget"], None, None)
    assert T.same_way(["budget", "row"], ["budget", "row"], None, None)


@pytest.mark.parametrize(
    ("b", "a", "q", "credible", "controlled", "same", "want"),
    [
        ((10, 0), (10, 0), 1.0, True, True, True, "pass"),
        ((10, 10), (10, 0), 1e-4, False, False, False, "design"),
        ((480, 480), (480, 0), 0.01, False, False, False, "rare"),  # q at Q is not beyond
        ((480, 480), (480, 24), 1e-4, False, False, False, "design"),  # AMICI on 5%
        ((480, 480), (480, 25), 1e-4, True, True, True, "both"),  # rates the draws separate
        ((480, 200), (480, 210), 0.6, True, True, True, "integrator"),
        ((480, 200), (480, 210), 0.01, True, True, True, "integrator"),  # q at Q
        ((480, 480), (480, 412), 1e-4, False, True, True, "no_oracle"),
        ((480, 480), (480, 412), 1e-4, True, True, False, "both"),
        ((10, 0), (10, 10), 1e-4, True, True, False, "amici"),
        ((480, 24), (480, 480), 1e-4, False, False, False, "amici"),
        ((480, 25), (480, 480), 1e-4, False, False, False, "no_control"),
        ((10, 3), (10, 4), 0.9, True, True, True, "integrator"),
        ((10, 3), (10, 4), 0.9, True, True, False, "both"),
        ((10, 3), (10, 4), 0.9, False, True, True, "no_oracle"),
        ((10, 3), (10, 4), 0.9, False, False, True, "no_control"),
        ((10, 1), (10, 0), 1.0, True, True, True, "rare"),
        ((10, 0), (10, 1), 1.0, False, False, True, "rare"),
    ],
)
def test_each_verdict(b, a, q, credible, controlled, same, want):
    assert T.verdict(b, a, q, credible, controlled, same) == want


def test_a_points_controls_are_its_grid_and_tolerances_else_its_grids_else_its_rows():
    lines = {
        "c[r=1]|rtol=1e-6,grid=u4,sens=none": {"b": [1, 0]},
        "c[r=1]|rtol=1e-8,grid=u4,sens=c": {"b": [1, 0]},
        "c[r=1]|rtol=1e-8,grid=u4,sens=none": {"b": [1, 1]},
        "c[r=1]|rtol=1e-6,grid=u31,sens=none": {"b": [1, 0]},
        "c[r=1]|rtol=1e-8,grid=aligned2,sens=none": {"b": [1, 1]},
        "c[r=1]|converge,grid=u4,sens=none": {"b": [1, 0]},
        "c[r=2]|rtol=1e-6,grid=u4,sens=none": {"b": [1, 1]},
    }
    ctrl = T.controls(lines)
    assert ctrl["c[r=1]|rtol=1e-8,grid=u4,sens=none"] == ["c[r=1]|rtol=1e-8,grid=u4,sens=c"]
    # A point is never its own control: u4's other passing point, at another
    # tolerance, stands in.
    assert ctrl["c[r=1]|rtol=1e-6,grid=u4,sens=none"] == ["c[r=1]|rtol=1e-8,grid=u4,sens=c"]
    assert ctrl["c[r=1]|rtol=1e-8,grid=aligned2,sens=none"] == [
        "c[r=1]|rtol=1e-6,grid=u31,sens=none",
        "c[r=1]|rtol=1e-6,grid=u4,sens=none",
        "c[r=1]|rtol=1e-8,grid=u4,sens=c",
    ]
    assert ctrl["c[r=1]|converge,grid=u4,sens=none"] == [
        "c[r=1]|rtol=1e-6,grid=u4,sens=none",
        "c[r=1]|rtol=1e-8,grid=u4,sens=c",
    ]
    assert ctrl["c[r=2]|rtol=1e-6,grid=u4,sens=none"] == []
    lines = {k: {**x, "a": [10, int("sens=c" in k)]} for k, x in lines.items()}
    assert T.control_counts(lines, ctrl["c[r=1]|rtol=1e-8,grid=aligned2,sens=none"]) == [3, 30, 1]
    line = {"b": [10, 5], "a": [10, 5], "q": 1.0, "bk": ["cvode:cverr"], "ak": ["cvode:cverr"]}
    assert T.verdict_of({**line, "ctrl": [0, 0, 0]}) == "no_control"
    assert T.verdict_of({**line, "ctrl": [3, 30, 0]}) == "integrator"
    assert T.verdict_of({**line, "ctrl": [3, 1000, 10]}) == "integrator"  # 1% vouches
    assert T.verdict_of({**line, "ctrl": [3, 1000, 11]}) == "no_oracle"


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
    bad = [k for k, x in lines.items() if x["ctrl"] != T.control_counts(lines, ctrl[k])]
    assert not bad, bad[:5]
    p = {
        k: ST.fisher(x["b"][1], x["b"][0] - x["b"][1], x["a"][1], x["a"][0] - x["a"][1])
        for k, x in lines.items()
    }
    q = ST.bh(p)
    bad = [k for k, x in lines.items() if "q" in x and x["q"] != T._sig(q[k])]
    assert not bad, bad[:5]
    assert all("q" in x for x in lines.values() if x["b"][1] or x["a"][1])
    assert data["rule"] == {
        "q": T.Q,
        "same_ratio": T.SAME_RATIO,
        "rate": T.RATE,
        "control_rate": T.CONTROL_RATE,
    }


def test_no_directory_on_the_tests_path_stands_in_for_amici():
    """A directory named ``amici`` beside the harness's modules imports as a
    namespace package where AMICI is not installed, so every AMICI test of the
    session runs instead of skipping, and fails (#2038's first CI run). The
    data lives under ``amici-verdicts``, a name no ``import`` can reach."""
    import importlib.machinery

    repo = Path(__file__).resolve().parents[2]
    stand_ins = []
    for entry in sys.path:
        path = Path(entry or ".").resolve()
        if "site-packages" in path.parts or not path.is_relative_to(repo):
            continue
        if importlib.machinery.PathFinder.find_spec("amici", [str(path)]) is not None:
            stand_ins.append(str(path))
    assert not stand_ins
    assert T.OUT.name == "amici-verdicts" and (T.OUT / "REPORT.md").is_file()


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
    data = T.read()
    assert not set(cover["points_out"]) & set(data["lines"])
    missing = [k for k in data["only_bngsim"] if k not in cover["points_out"]]
    assert not missing, missing[:5]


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
    got = dict(zip(built.free_ids, built.model.get_unscaled_parameters(), strict=True))
    want = A.held(built, case.values(()))
    assert want["bs_c__s"] == 25.0 and all(got[k] == v for k, v in want.items())
    assert sorted(built.columns) == ["c", "k0", "k1"]
    ident = A.identity()
    assert ident["engine"] == "amici" and ident["sundials"] != "?" and ident["id"]
