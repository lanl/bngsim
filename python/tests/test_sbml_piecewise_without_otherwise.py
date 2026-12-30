"""An SBML ``piecewise`` with no ``otherwise`` where none of its pieces holds
(issue #2114).

SBML leaves its value undefined there. bngsim read it as 0, so a rate law or a
rule switched off with no warning: ``piecewise(2, time < 5)`` as a rate gave
A(10) = 10, where libRoadRunner stops at t = 5. The value is now NaN, through
an internal parameter, so a run that reaches such a time fails there, naming
it, and a rule that only reports reads NaN. The analytical Jacobian is kept:
the parameter's derivative is 0, where a NaN literal sent the model to finite
differences.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError
from bngsim.convert import write_bngl
from bngsim.convert._bng2 import find_bng2

pytestmark = pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML requires libsbml")

_BNG2 = find_bng2()
needs_bng2 = pytest.mark.skipif(
    _BNG2 is None or shutil.which("perl") is None, reason="BNG2.pl / perl not available"
)

NO_OTHERWISE = "piecewise(2, time < 5)"
RULE_NO_OTHERWISE = "piecewise(1, time < 5)"
# Pieces that cover every time, overlapping, which the loader does not prove.
COMPLEMENTARY = "piecewise(2, time < 5, 3, time > 4)"
RULE_COMPLEMENTARY = "piecewise(1, time < 5, 4, time > 4)"
# Pieces whose conditions are complements as written, which it does.
GE_COVERED = "piecewise(2, time < 5, 3, time >= 5)"


def _sbml(
    rate: str = NO_OTHERWISE,
    rule: str = RULE_NO_OTHERWISE,
    *,
    extra_param: str | None = None,
    function: tuple[str, str] | None = None,
    event: tuple[str, str] | None = None,
    initial: tuple[str, str] | None = None,
) -> str:
    """``-> A`` at *rate*, ``y := rule``; optionally a parameter of a given id,
    a function definition, an event ``(trigger, assigned value of y2)``, or an
    initial assignment ``(symbol, math)``."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("m")
    c = m.createCompartment()
    c.setId("c")
    c.setSize(1)
    c.setConstant(True)
    s = m.createSpecies()
    s.setId("A")
    s.setCompartment("c")
    s.setInitialConcentration(0)
    s.setHasOnlySubstanceUnits(False)
    s.setBoundaryCondition(False)
    s.setConstant(False)
    for pid, value, constant in (("y", 0.0, False), ("y2", 0.0, False), ("k", 1.0, True)):
        p = m.createParameter()
        p.setId(pid)
        p.setValue(value)
        p.setConstant(constant)
    if extra_param is not None:
        p = m.createParameter()
        p.setId(extra_param)
        p.setValue(7.0)
        p.setConstant(True)
    if function is not None:
        fd = m.createFunctionDefinition()
        fd.setId(function[0])
        fd.setMath(libsbml.parseL3Formula(function[1]))
    r = m.createReaction()
    r.setId("J0")
    r.setReversible(False)
    pr = r.createProduct()
    pr.setSpecies("A")
    pr.setStoichiometry(1)
    pr.setConstant(True)
    r.createKineticLaw().setMath(libsbml.parseL3Formula(rate))
    ar = m.createAssignmentRule()
    ar.setVariable("y")
    ar.setMath(libsbml.parseL3Formula(rule))
    if event is not None:
        e = m.createEvent()
        e.setId("E")
        e.setUseValuesFromTriggerTime(True)
        t = e.createTrigger()
        t.setMath(libsbml.parseL3Formula(event[0]))
        t.setInitialValue(False)
        t.setPersistent(True)
        a = e.createEventAssignment()
        a.setVariable("y2")
        a.setMath(libsbml.parseL3Formula(event[1]))
    if initial is not None:
        ia = m.createInitialAssignment()
        ia.setSymbol(initial[0])
        ia.setMath(libsbml.parseL3Formula(initial[1]))
    return libsbml.writeSBMLToString(doc)


def _model(**kw) -> bngsim.Model:
    return bngsim.Model.from_sbml_string(_sbml(**kw))


def _run(model: bngsim.Model, t_end: float = 10.0, **sim):
    return bngsim.Simulator(model, **sim).run(t_span=(0, t_end), n_points=3)


@pytest.mark.parametrize(
    "sim", [{}, {"jacobian": "fd"}, {"jacobian": "analytical"}, {"codegen": False}]
)
def test_a_rate_law_past_its_pieces_fails_there_and_says_what_it_reads(sim):
    # Main gave A(10) = 10: the rate read 0 from t = 5.
    with pytest.raises(SimulationError) as info:
        _run(_model(), **sim)
    message = str(info.value)
    assert info.value.code == "solver.branch_not_finite"
    assert "not finite at t = 5" in message
    assert "read _piecewise_undefined" in message
    assert "if the run reached such a time or state" in message


def test_a_nan_from_a_piece_that_holds_is_not_said_to_be_one():
    # sqrt(-1) at t = 0, where time < 5 holds: the note says what the name
    # would mean, and claims nothing.
    with pytest.raises(SimulationError) as info:
        _run(_model(rate="piecewise(sqrt(k - 2), time < 5)", rule="1"), t_end=4)
    assert "if the run reached such a time or state" in str(info.value)
    assert "the run reached such a time or state." not in str(info.value)


def test_a_rule_past_its_pieces_reads_nan_not_zero():
    # y only reports, so the run goes on; it reads NaN from t = 5, where main
    # read 0.
    r = _run(_model(rate="2"))
    y = np.asarray(r.expressions["y"]) if "y" in r.expression_names else r.observables["y"]
    assert y[0] == 1.0
    assert all(math.isnan(v) for v in y[1:])
    assert np.allclose(r.species["A"], [0.0, 10.0, 20.0])


def test_a_stochastic_run_past_its_pieces_fails_there():
    with pytest.raises(SimulationError, match=r"is nan at t = 5"):
        bngsim.Simulator(_model(), method="ssa").run(t_span=(0, 10), n_points=3, seed=1)


def test_pieces_that_cover_the_run_read_as_before():
    model = _model(rate=COMPLEMENTARY, rule=RULE_COMPLEMENTARY)
    r = _run(model)
    assert np.allclose(r.species["A"], [0.0, 10.0, 25.0])
    y = np.asarray(r.expressions["y"]) if "y" in r.expression_names else r.observables["y"]
    assert list(y) == [1.0, 4.0, 4.0]


@pytest.mark.parametrize(
    ("rate", "rule"), [(NO_OTHERWISE, RULE_NO_OTHERWISE), (COMPLEMENTARY, RULE_COMPLEMENTARY)]
)
def test_the_analytical_jacobian_is_kept(rate, rule):
    # A NaN literal is a symbolic nan the Jacobian declines; the parameter is a
    # name, whose derivative is 0.
    sim = bngsim.Simulator(_model(rate=rate, rule=rule))
    sim.run(t_span=(0, 4), n_points=3)
    assert sim.jacobian_strategy == "analytical"


def test_the_parameter_is_internal_and_only_where_a_piecewise_needs_it():
    model = _model()
    flags = dict(zip(model._core.param_names, model.param_is_internal, strict=True))
    assert flags["_piecewise_undefined"] is True
    assert "_piecewise_undefined" not in model.primary_param_names
    assert math.isnan(model.get_param("_piecewise_undefined"))
    with_otherwise = _model(rate="piecewise(2, time < 5, 0)", rule="piecewise(1, time < 5, 0)")
    assert not any(n.startswith("_piecewise_undefined") for n in with_otherwise._core.param_names)


def test_a_model_id_of_the_same_name_keeps_its_own_value():
    model = _model(extra_param="_piecewise_undefined")
    assert model.get_param("_piecewise_undefined") == 7.0
    names = list(model._core.param_names)
    assert "_piecewise_undefined_1" in names
    with pytest.raises(
        SimulationError, match=r"read _piecewise_undefined_1, the value of an SBML"
    ):
        _run(model)


def test_a_function_definition_s_piecewise_is_undefined_too():
    model = _model(rate="f(time)", function=("f", "lambda(t, piecewise(2, t < 5))"))
    with pytest.raises(SimulationError, match="none of its pieces holds"):
        _run(model)


def test_an_event_assignment_with_no_piece_that_holds_is_not_zero():
    # At t = 2 the assignment's only piece (time > 8) fails. y2, which an event
    # sets, is a state; NaN there stops the run at t = 2, where main set 0.
    model = _model(rate="2", event=("time >= 2", "piecewise(5, time > 8)"))
    with pytest.raises(SimulationError, match="not finite at t = 2.*y2 = nan"):
        bngsim.Simulator(model).run(t_span=(0, 4), n_points=3)


def test_an_initial_assignment_with_no_piece_that_holds_is_not_zero():
    # The constant fold answered 0 where no piece held; the rate k*A then ran.
    model = _model(rate="k*A", initial=("k", "piecewise(2, time > 5)"))
    with pytest.raises(SimulationError):
        _run(model, t_end=1.0)


def test_outside_a_load_the_translator_writes_a_nan_literal():
    import libsbml
    from bngsim._sbml_loader import _ast_to_exprtk_with_funcdefs

    node = libsbml.parseL3Formula("piecewise(2, time < 5)")
    assert _ast_to_exprtk_with_funcdefs(node, {}).endswith("(0.0/0.0))")


def test_the_bngl_writer_writes_the_undefined_value_inline():
    # BNG2.pl refuses 0/0 as a parameter's value but reads it in a function.
    text = write_bngl(_model(rate=COMPLEMENTARY, rule=RULE_COMPLEMENTARY))
    assert "_piecewise_undefined" not in text
    assert "(0/0)" in text


def _bng2_net(tmp_path: Path, text: str) -> str:
    d = tmp_path / "bng2"
    d.mkdir()
    (d / "m.bngl").write_text(text + "\ngenerate_network({overwrite=>1})\n")
    subprocess.run(
        [str(_BNG2), "--outdir", str(d), str(d / "m.bngl")],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    return (d / "m.net").read_text()


@needs_bng2
def test_bng2_reads_the_written_bngl_with_its_conditions_whole(tmp_path):
    # A function line written without `=` had its first `=` taken by BNG2.pl
    # as the definition's: `time() >= 5` was read as `time() > 5`, so at t = 5
    # no piece held.
    net = _bng2_net(tmp_path, write_bngl(_model(rate=GE_COVERED, rule=RULE_NO_OTHERWISE)))
    assert "(time()>=5)" in net
    assert "(0/0)" in net


@needs_bng2
def test_a_model_written_to_bngl_reads_back_and_runs_as_before(tmp_path):
    path = tmp_path / "m.bngl"
    write_bngl(_model(rate=COMPLEMENTARY, rule=RULE_COMPLEMENTARY), str(path))
    r = _run(bngsim.Model.from_bngl(str(path)))
    assert r.species.shape[0] == 3 if hasattr(r.species, "shape") else True
    assert np.allclose(np.asarray(r.observables["A"]), [0.0, 10.0, 25.0])


def test_a_load_warns_naming_each_element(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _model(function=("f", "lambda(t, piecewise(2, t < 5))"))
    text = " ".join(r.getMessage() for r in caplog.records if "no otherwise" in r.getMessage())
    for where in ("the rule of 'y'", "the rate law of reaction 'J0'", "function 'f'"):
        assert where in text
    assert "3 elements have a piecewise with no otherwise" in text


def test_a_folded_initial_assignment_warns_too(caplog):
    # Folded at load, it never reaches the translator: the warning is what
    # names it, where the run's failure cannot.
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _model(rate="1", rule="1", initial=("k", "piecewise(2, time > 5)"))
    assert any(
        "the initialAssignment of 'k'" in r.getMessage() and "no otherwise" in r.getMessage()
        for r in caplog.records
    )


def test_no_warning_where_every_piecewise_has_an_otherwise(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _model(rate="piecewise(2, time < 5, 0)", rule="piecewise(1, time < 5, 0)")
    assert not any("no otherwise" in r.getMessage() for r in caplog.records)


def test_a_full_vector_of_values_writes_back():
    # NaN != NaN: the core refused writing back the NaN the parameter holds.
    model = _model()
    model.set_params({n: model.get_param(n) for n in model.param_names})
    model.set_param("_piecewise_undefined", float("nan"))
    with pytest.raises(bngsim.UsageError, match="SBML piecewise with no otherwise"):
        model.set_param("_piecewise_undefined", 1.0)
    with pytest.raises(bngsim.UsageError, match="SBML piecewise with no otherwise"):
        model.set_params({"k": 3.0, "_piecewise_undefined": 1.0})
    assert model.get_param("k") == 1.0  # all or nothing


def test_the_sbml_writer_writes_the_piecewise_as_it_was_read():
    import libsbml
    from bngsim.convert import write_sbml

    text = write_sbml(_model())
    doc = libsbml.readSBMLFromString(text)
    m = doc.getModel()
    assert m.getParameter("_piecewise_undefined") is None
    assert libsbml.formulaToL3String(m.getRule("y").getMath()) == "piecewise(1, time < 5)"
    back = bngsim.Model.from_sbml_string(text)
    with pytest.raises(SimulationError, match="none of its pieces holds"):
        _run(back)


def test_the_net_writer_writes_the_undefined_value_inline():
    from bngsim.convert import write_net

    text = write_net(_model(rate=COMPLEMENTARY, rule=RULE_COMPLEMENTARY))
    assert "_piecewise_undefined" not in text
    assert "if((time()>4),3,(0/0))" in text


def _symbolic_initial():
    # k2's initial assignment reads k, so it is kept as an expression: a
    # parameter line, where BNG2.pl has no NaN.
    return _model(rate="k2", rule="1", extra_param="k2", initial=("k2", "piecewise(2, k < 5)"))


@pytest.mark.parametrize("writer", ["write_bngl", "write_net"])
def test_a_parameter_that_reads_the_undefined_value_is_lossy(writer):
    from bngsim import ConversionError, convert

    with pytest.raises(ConversionError, match="read an SBML piecewise with no otherwise"):
        getattr(convert, writer)(_symbolic_initial())


@needs_bng2
def test_a_parameter_that_reads_it_is_written_as_0_best_effort(tmp_path):
    from bngsim import ConversionWarning

    with pytest.warns(ConversionWarning, match="read an SBML piecewise with no otherwise"):
        text = write_bngl(_symbolic_initial(), strict=False)
    assert "(0/0)" not in [line for line in text.splitlines() if "k2" in line][0]
    _bng2_net(tmp_path, text)  # BNG2.pl reads it


@needs_bng2
def test_bng2_reads_the_written_net(tmp_path):
    from bngsim.convert import write_net

    d = tmp_path / "n"
    d.mkdir()
    write_net(_model(rate=COMPLEMENTARY, rule=RULE_COMPLEMENTARY), str(d / "m.net"))
    (d / "r.bngl").write_text(
        'readFile({file=>"m.net"})\nwriteNetwork({overwrite=>1,prefix=>"o"})\n'
    )
    subprocess.run(
        [str(_BNG2), "--outdir", str(d), str(d / "r.bngl")],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
        cwd=d,
    )
    assert "(0/0)" in (d / "o.net").read_text()


@pytest.mark.parametrize(
    "rate",
    [
        GE_COVERED,
        "piecewise(2, time < 5, 3, 5 <= time)",
        "piecewise(2, time < 5, 3, !(time < 5))",
        "piecewise(2, k == 1, 3, k != 1)",
    ],
)
def test_complementary_conditions_read_as_before_with_no_warning(rate, caplog):
    # One piece always holds: no parameter, no warning, main's expression.
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        model = _model(rate=rate, rule="1")
    assert not any(n.startswith("_piecewise_undefined") for n in model._core.param_names)
    assert not any("no otherwise" in r.getMessage() for r in caplog.records)
    j0 = next(f for f in model._core.codegen_data()["functions"] if f["name"] == "J0")
    assert j0["expression"].endswith(",0))")


@pytest.mark.parametrize("rate", ["piecewise(2, time < 5, 3, time > 5)", COMPLEMENTARY])
def test_conditions_that_are_not_complements_as_written_are_not_proved(rate):
    # A gap at t = 5, or an overlap the loader does not prove covers.
    model = _model(rate=rate, rule="1")
    assert "_piecewise_undefined" in model._core.param_names


def test_a_sensitivity_to_it_is_refused():
    with pytest.raises(bngsim.UsageError, match="SBML piecewise with no otherwise"):
        bngsim.Simulator(_model(), sensitivity_params=["_piecewise_undefined", "k"])


def test_a_covered_piecewise_with_a_nan_operand_folds_to_zero_as_before(caplog):
    # x is NaN, so neither x < 0 nor x >= 0 holds: 0, as main read it, and no
    # warning naming nothing.
    import libsbml

    doc = libsbml.readSBMLFromString(_sbml(rate="k", rule="1"))
    m = doc.getModel()
    x = m.createParameter()
    x.setId("x")
    x.setValue(float("nan"))
    x.setConstant(True)
    q = m.createParameter()
    q.setId("q")
    q.setConstant(True)
    ia = m.createInitialAssignment()
    ia.setSymbol("q")
    ia.setMath(libsbml.parseL3Formula("piecewise(1, x < 0, 2, x >= 0)"))
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        model = bngsim.Model.from_sbml_string(libsbml.writeSBMLToString(doc))
    assert model.get_param("q") == 0.0
    assert not any("no otherwise" in r.getMessage() for r in caplog.records)


def _stoichiometry_model(math: str) -> str:
    import libsbml

    doc = libsbml.readSBMLFromString(_sbml(rate="1", rule="1"))
    m = doc.getModel()
    ref = m.getReaction("J0").getProduct(0)
    ref.setId("sr")
    ref.setConstant(False)
    ia = m.createInitialAssignment()
    ia.setSymbol("sr")
    ia.setMath(libsbml.parseL3Formula(math))
    return libsbml.writeSBMLToString(doc)


def _l2_stoichiometry_math(math: str) -> str:
    import libsbml

    doc = libsbml.SBMLDocument(2, 4)
    m = doc.createModel()
    m.setId("m")
    c = m.createCompartment()
    c.setId("c")
    c.setSize(1)
    for sid, amount in (("S", 1.0), ("A", 0.0)):
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment("c")
        sp.setInitialAmount(amount)
    k = m.createParameter()
    k.setId("k")
    k.setValue(1)
    r = m.createReaction()
    r.setId("J0")
    r.setReversible(False)
    r.createReactant().setSpecies("S")
    pr = r.createProduct()
    pr.setSpecies("A")
    pr.createStoichiometryMath().setMath(libsbml.parseL3Formula(math))
    r.createKineticLaw().setMath(libsbml.parseL3Formula("k*S"))
    return libsbml.writeSBMLToString(doc)


def test_a_stoichiometry_math_is_named_by_the_warning():
    import libsbml
    from bngsim._sbml_loader import _elements_with_piecewise_without_otherwise

    doc = libsbml.readSBMLFromString(_l2_stoichiometry_math("piecewise(2, time > 5)"))
    assert _elements_with_piecewise_without_otherwise(doc.getModel()) == [
        "the stoichiometryMath of 'A' in reaction 'J0'"
    ]


@pytest.mark.previous_engine
def test_the_retry_warning_says_what_the_expressions_read(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"), pytest.raises(SimulationError):
        _run(_model())
    retry = [
        r.getMessage() for r in caplog.records if "retrying with the finite" in r.getMessage()
    ]
    assert retry and "also read _piecewise_undefined" in retry[0]


def test_a_nan_folded_at_load_writes_back_as_no_change():
    # p holds NaN (declared so) and is folded at load into a stoichiometry; a
    # write of NaN back is no change, where NaN == NaN was false and a full
    # vector of the model's values was refused.
    import libsbml

    doc = libsbml.readSBMLFromString(_stoichiometry_model("p + 1"))
    p = doc.getModel().createParameter()
    p.setId("p")
    p.setValue(float("nan"))
    p.setConstant(True)
    model = bngsim.Model.from_sbml_string(libsbml.writeSBMLToString(doc))
    assert math.isnan(model.get_param("p"))
    model.set_param("p", float("nan"))
    model.set_params({n: model.get_param(n) for n in model.param_names})


def test_an_undefined_compartment_size_falls_back_as_a_nan_one_and_is_named(caplog):
    # Main read 0. NaN reaches the fallback a NaN size takes (1.0, warned), and
    # the load names the initial assignment, which is what the size reads.
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _model(rate="1", rule="1", initial=("c", "piecewise(2, time > 5)"))
    messages = [r.getMessage() for r in caplog.records]
    assert any("the initialAssignment of 'c'" in m for m in messages)
    assert any("non-finite size" in m for m in messages)


def test_an_undefined_stoichiometry_is_named(caplog):
    # Main read 0; a NaN stoichiometry falls back to the attribute, as one
    # does on main. The load names the element.
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        bngsim.Model.from_sbml_string(_stoichiometry_model("piecewise(2, time > 5)"))
    assert any("the initialAssignment of 'sr'" in r.getMessage() for r in caplog.records)


def test_an_undefined_stoichiometry_math_is_not_read_as_0():
    # Main read 0 and loaded; NaN is refused as a stoichiometryMath with no
    # value at load.
    with pytest.raises(bngsim.ModelError, match="stoichiometryMath for 'A'"):
        bngsim.Model.from_sbml_string(_l2_stoichiometry_math("piecewise(2, k > 5)"))


@pytest.mark.parametrize(
    ("rate", "rule"),
    [
        ("floor(piecewise(time, time < 2))", "1"),
        ("floor(y)", "piecewise(time, time < 2)"),
        ("rem(y, 1) + 1", "piecewise(time, time < 2)"),
    ],
)
def test_a_step_function_over_an_undefined_value_loads(rate, rule):
    # The load's edge scan floors what it folds; NaN there is unknown, where
    # math.floor raised "cannot convert float NaN to integer".
    r = _run(_model(rate=rate, rule=rule), t_end=1.5)
    assert np.all(np.isfinite(r.species["A"]))


@pytest.mark.parametrize("call", ["quotient", "rem"])
def test_quotient_and_rem_of_an_undefined_value_fold_to_nan(call):
    # math.trunc(NaN) raised at load; the fold answers NaN, as floor does.
    model = _model(rate="1", rule="1", initial=("k", f"{call}(piecewise(5, k < 0), 2)"))
    assert math.isnan(model.get_param("k"))


def test_compute_all_sensitivities_names_the_parameter_for_what_it_is():
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bngsim.Simulator(
            _model(rate="piecewise(2, time < 50)", rule="1")
        ).compute_all_sensitivities(t_span=(0, 10), n_points=3)
    text = " ".join(str(w.message) for w in caught if "_piecewise_undefined" in str(w.message))
    assert "SBML piecewise with no otherwise" in text
    assert "compartment's size" not in text
