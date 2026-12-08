"""Forward sensitivity for model symbols named like a word the sensitivity code
reads as something else (issues #1801 and #1806).

#1801. sympy's parser writes calls into the code it evaluates: every literal
becomes ``Float('2.5')`` or ``Integer(2)``. A parameter named ``Float`` or
``Integer`` was bound under that name in the parse's local dict, so the call
resolved to the parameter's symbol and the parse raised. On main, an initial
value ``A0 = 2*Integer + 0.5*Integer`` seeded a column of exact zeros
(dA/dInteger = 0 for 2.5*exp(-0.5t)), with only a log line, and a rate law, a
derived rate constant or an observable of such a name lost the analytic
sensitivity right-hand side, while a threshold over one was refused. The parser
now writes numbers as calls of private names, so the model's symbol keeps its
own name and every shape is exact. (Aliasing the model's symbol instead, as
Python keywords are, left the alias where readers look a name up by the
model's: a review found a near-flip refusal skipped, with a column 15% off, and
clock thresholds refused. Those triggers are tests here too.)

#1806. The engine reads a model symbol named ``and``, ``or``, ``nand``, ``nor``
or ``xor`` as that symbol (issue #770), but the text scanners of the
sensitivity code read the word as a logical operator wherever it stands. On
main, an initial value or a derived rate constant over ``and`` returned a column
of exact zeros with nothing said, and a rate law or a threshold over one was
refused as a comparison outside an ``if()``. A forward-sensitivity run on such a
model is now refused up front, naming the symbol, and so is
``Model.effective_ic_sensitivity``; plain runs are unaffected, and ``not``,
``xnor``, ``mand`` and ``mor``, which the scanners read right, are not refused.

Oracles: closed forms. A decays at a constant rate, so each column is an
exponential's derivative.
"""

from __future__ import annotations

import logging
import math

import bngsim
import numpy as np
import pytest
from bngsim import SensitivityUnsupportedError

TS = [0.0, 1.0, 2.0, 4.0]
PARSER_NAMES = ["Float", "Integer", "Rational", "Symbol", "Function"]
LOGICAL_WORDS = ["and", "or", "nand", "nor", "xor"]
READ_RIGHT_WORDS = ["not", "xnor", "mand", "mor"]


def _net(tmp_path, params, species, reactions, functions=(), groups=("1 Ao 1",)):
    rows = lambda items: "\n".join(f"    {i + 1} {item}" for i, item in enumerate(items))  # noqa: E731
    text = f"begin parameters\n{rows(f'{n} {v}' for n, v in params)}\nend parameters\n"
    if functions:
        text += f"begin functions\n{rows(f'{n}() {v}' for n, v in functions)}\nend functions\n"
    text += f"begin species\n{rows(f'{n} {v}' for n, v in species)}\nend species\n"
    text += f"begin reactions\n{rows(reactions)}\nend reactions\n"
    text += "begin groups\n" + "\n".join(f"    {g}" for g in groups) + "\nend groups\n"
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _column(model, param):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=[param])
    result = sim.run(sample_times=TS, rtol=1e-10, atol=1e-12)
    return np.asarray(result.sensitivities)[:, 0, 0]


# ── The shapes, each with its closed form ───────────────────────────────────


def _ic_expression(tmp_path, name):
    """A(0) = 2*N + 0.5*N with N = 1, decaying at 0.5: dA/dN = 2.5*exp(-0.5t)."""
    model = _net(
        tmp_path,
        [(name, 1.0), ("kd", 0.5), ("A0", f"2*{name}+0.5*{name}")],
        [("A()", "A0")],
        ["1 0 kd"],
    )
    return model, name, [2.5 * math.exp(-0.5 * t) for t in TS]


def _ic_expression_no_integer(tmp_path, name):
    """A(0) = 2.5*N: only a Float literal, the issue's first spelling."""
    model = _net(
        tmp_path, [(name, 1.0), ("kd", 0.5), ("A0", f"2.5*{name}")], [("A()", "A0")], ["1 0 kd"]
    )
    return model, name, [2.5 * math.exp(-0.5 * t) for t in TS]


def _ic_expression_with_a_call(tmp_path, name):
    """A(0) = 2*N + ceil(2.5): dA/dN = 2*exp(-0.5t). sympy has no ``ceil``, so
    its parser writes the call as ``Function('ceil')(Float('2.5'))``."""
    model = _net(
        tmp_path,
        [(name, 1.0), ("kd", 0.5), ("A0", f"2*{name}+ceil(2.5)")],
        [("A()", "A0")],
        ["1 0 kd"],
    )
    return model, name, [2 * math.exp(-0.5 * t) for t in TS]


def _rate_law(tmp_path, name):
    """A' = -2*k*N*A, A(0) = 10, k = 1, N = 0.7: dA/dN = -2*k*t*A."""
    model = _net(
        tmp_path, [(name, 0.7), ("k", 1.0)], [("A()", "10")], ["1 0 f"], [("f", f"k*2*{name}")]
    )
    return model, name, [-2 * t * 10 * math.exp(-1.4 * t) for t in TS]


def _derived_rate_constant(tmp_path, name):
    """kr = 2*N, A' = -kr*A: dA/dN = -2*t*A."""
    model = _net(tmp_path, [(name, 0.7), ("kr", f"2*{name}")], [("A()", "10")], ["1 0 kr"])
    return model, name, [-2 * t * 10 * math.exp(-1.4 * t) for t in TS]


def _clock_threshold(tmp_path, name):
    """A' = -k*A once time() > 2*N, N = 0.75: dA/dN = 2*k*A past t = 1.5 (no
    output row on the crossing), 0 before."""
    model = _net(
        tmp_path,
        [(name, 0.75), ("k", 1.0)],
        [("A()", "10")],
        ["1 0 f"],
        [("f", f"if(time()>2*{name},k,0)")],
    )
    return model, name, [2 * 10 * math.exp(-(t - 1.5)) if t > 1.5 else 0.0 for t in TS]


def _observable_name(tmp_path, name):
    """An observable named N in the law 2*k/(1 + 0.5*N), N the amount of A. The
    column of k has no closed form; the same model with N renamed is its oracle."""

    def build(obs):
        return _net(
            tmp_path,
            [("k", 0.3)],
            [("A()", "10")],
            ["1 0 f"],
            [("f", f"2*k/(1+0.5*{obs})")],
            groups=(f"1 {obs} 1",),
        )

    return build(name), "k", list(_column(build("Ntwin"), "k"))


SHAPES = {
    "initial_value": _ic_expression,
    "initial_value_float_literal": _ic_expression_no_integer,
    "initial_value_with_a_call": _ic_expression_with_a_call,
    "rate_law": _rate_law,
    "derived_rate_constant": _derived_rate_constant,
    "clock_threshold": _clock_threshold,
    "observable": _observable_name,
}


# ── #1801: a symbol named like a name sympy's parser writes ─────────────────


@pytest.mark.parametrize("name", PARSER_NAMES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_symbol_named_like_a_sympy_parser_name_gets_its_exact_column(
    tmp_path, caplog, shape, name
):
    model, param, exact = SHAPES[shape](tmp_path, name)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        column = _column(model, param)
    np.testing.assert_allclose(column, exact, rtol=1e-8, atol=1e-10)
    # The analytic right-hand side and the chain rule are kept, not declined
    # with a warning and replaced by a difference quotient or a zero.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], caplog.text


def test_the_issue_1801_initial_value_reads_its_column_not_zeros(tmp_path):
    model, param, exact = _ic_expression(tmp_path, "Integer")
    column = _column(model, param)
    assert column[1] == pytest.approx(2.5 * math.exp(-0.5), rel=1e-8)
    np.testing.assert_allclose(column, exact, rtol=1e-8)


def test_an_sbml_parameter_named_integer_keeps_the_analytic_right_hand_side(tmp_path, caplog):
    """kk = 2*Integer by an assignment rule, rate kk*3*Integer*A, A(0) = 10:
    A' = -6*Integer^2*A, so dA/dInteger = -12*Integer*t*A."""
    sbml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="m">
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies><species id="A" compartment="c" initialAmount="10" hasOnlySubstanceUnits="true"
   boundaryCondition="false" constant="false"/></listOfSpecies>
  <listOfParameters>
   <parameter id="Integer" value="0.7" constant="true"/>
   <parameter id="kk" constant="false"/>
  </listOfParameters>
  <listOfRules>
   <assignmentRule variable="kk"><math xmlns="http://www.w3.org/1998/Math/MathML">
    <apply><times/><cn type="integer">2</cn><ci>Integer</ci></apply></math></assignmentRule>
  </listOfRules>
  <listOfReactions>
   <reaction id="r" reversible="false">
    <listOfReactants>
     <speciesReference species="A" stoichiometry="1" constant="true"/>
    </listOfReactants>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
     <apply><times/><ci>kk</ci><cn type="integer">3</cn><ci>Integer</ci><ci>A</ci></apply>
    </math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>"""
    path = tmp_path / "m.xml"
    path.write_text(sbml)
    model = bngsim.Model.from_sbml(str(path))
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        column = _column(model, "Integer")
    exact = [-12 * 0.7 * t * 10 * math.exp(-6 * 0.49 * t) for t in TS]
    np.testing.assert_allclose(column, exact, rtol=1e-8, atol=1e-10)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], caplog.text


# ── #1806: a symbol named like a word-form logical operator ─────────────────


@pytest.mark.parametrize("name", LOGICAL_WORDS)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_symbol_named_like_a_logical_operator_refuses_sensitivity_by_name(tmp_path, shape, name):
    model, param, _ = SHAPES[shape](tmp_path, name)
    with pytest.raises(SensitivityUnsupportedError, match="named like a logical operator") as info:
        _column(model, param)
    assert repr(name) in str(info.value)


@pytest.mark.parametrize("shape", ["initial_value", "derived_rate_constant"])
def test_the_silent_zero_shapes_of_and_are_refused_rather_than_returned(tmp_path, shape):
    # On main these came back as exact zeros with no warning or log line.
    model, param, _ = SHAPES[shape](tmp_path, "and")
    with pytest.raises(SensitivityUnsupportedError, match="parameter 'and'"):
        _column(model, param)


@pytest.mark.parametrize("name", READ_RIGHT_WORDS)
@pytest.mark.parametrize("shape", ["initial_value", "rate_law", "clock_threshold"])
def test_logical_words_the_scanners_read_right_are_not_refused(tmp_path, shape, name):
    model, param, exact = SHAPES[shape](tmp_path, name)
    np.testing.assert_allclose(_column(model, param), exact, rtol=1e-8, atol=1e-10)


def test_a_plain_run_of_a_model_with_a_parameter_named_and_is_not_refused(tmp_path):
    model, _, _ = _rate_law(tmp_path, "and")
    result = bngsim.Simulator(model, method="ode").run(sample_times=TS, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(result.species)[:, 0], [10 * math.exp(-1.4 * t) for t in TS], rtol=1e-8
    )


def test_compute_all_sensitivities_refuses_a_parameter_named_or(tmp_path):
    model, _, _ = _rate_law(tmp_path, "or")
    sim = bngsim.Simulator(model, method="ode")
    with pytest.raises(SensitivityUnsupportedError, match="parameter 'or'"):
        sim.compute_all_sensitivities(params=["k"], t_span=(0, 1), n_points=3)


def test_steady_state_sensitivities_refuse_a_parameter_named_xor(tmp_path):
    model = _net(
        tmp_path,
        [("ks", 2.0), ("xor", 0.5)],
        [("A()", "0")],
        ["0 1 ks", "1 0 xor"],
    )
    sim = bngsim.Simulator(model, method="ode")
    with pytest.raises(SensitivityUnsupportedError, match="parameter 'xor'"):
        sim.steady_state(sensitivity_params=["ks"])


def test_effective_ic_sensitivity_refuses_a_parameter_named_and(tmp_path):
    # On main this returned {} with nothing said, for {'A()': {'and': 2.5}}.
    model, _, _ = _ic_expression(tmp_path, "and")
    with pytest.raises(SensitivityUnsupportedError, match="parameter 'and'"):
        model.effective_ic_sensitivity(["and"])


@pytest.mark.parametrize("name", ["Float", "Integer"])
def test_effective_ic_sensitivity_reads_a_parameter_named_like_a_parser_name(tmp_path, name):
    model, _, _ = _ic_expression(tmp_path, name)
    assert model.effective_ic_sensitivity([name]) == {"A()": {name: pytest.approx(2.5)}}


def test_add_concentration_on_a_model_with_a_parameter_named_and_is_not_refused(tmp_path):
    # add_concentration keeps the species' seed row on a plain write, too.
    model, _, _ = _rate_law(tmp_path, "and")
    model.add_concentration("A()", 5.0)
    assert model.get_concentration("A()") == pytest.approx(15.0)


# ── Review triggers: shapes that read a name by the model's spelling ────────


def _outcome(model, param, ts, **kw):
    """The column, or the refusal's type, of a sensitivity run."""
    try:
        sim = bngsim.Simulator(model, method="ode", sensitivity_params=[param])
        return np.asarray(sim.run(sample_times=ts, **kw).sensitivities)[:, 0, 0]
    except SensitivityUnsupportedError:
        return "refused"


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return np.allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", PARSER_NAMES)
def test_a_parser_name_beside_a_max_near_its_flip_is_refused_as_its_twin_is(tmp_path, name):
    """``max(2*N, 1)`` with N = 0.52, 4% from its flip, in a law on CVODES'
    difference quotient at rtol 1e-2. The renamed twin is refused for the
    nearby flip. Aliased, the name read as state, the check was skipped and
    dA/dFloat came back -4.064 for the -4.777 central differences give."""
    law = "k*max(2*{N},1)*max(Ao-thr,0)/(Ao+1)"

    def build(n):
        return _net(
            tmp_path,
            [(n, 0.52), ("k", 1.0), ("thr", 3.0)],
            [("A()", "10")],
            ["1 0 f"],
            [("f", law.format(N=n))],
        )

    twin = _outcome(build("Ntwin"), "Ntwin", TS, rtol=1e-2, atol=1e-9)
    assert _same(_outcome(build(name), name, TS, rtol=1e-2, atol=1e-9), twin)


# libSBML's expansion of rem(time, P), as an SBML schedule arrives in ExprTk.
_REM = (
    "if(((time()<0) and (not({N}<0))) or ((not(time()<0)) and ({N}<0)),"
    "time()-{N}*ceil(time()/{N}),time()-{N}*floor(time()/{N}))"
)


@pytest.mark.parametrize(
    "law, param",
    [
        ("if(" + _REM + "<w,k,0.1*k)", "k"),
        ("if(time()>if(time()<2,2*{N},3+{N}),k,0)", "N"),
    ],
    ids=["periodic_schedule", "guarded_threshold"],
)
@pytest.mark.parametrize("name", PARSER_NAMES)
def test_a_parser_name_in_a_clock_condition_reads_as_its_twin(tmp_path, name, law, param):
    """Float and Integer were refused here on main; aliased, every name was."""

    def build(n):
        return _net(
            tmp_path,
            [(n, 0.6), ("k", 1.0), ("w", 0.3)],
            [("A()", "10")],
            ["1 0 f"],
            [("f", law.format(N=n))],
        )

    ts = [0.0, 0.5, 1.0, 2.0, 4.0]
    p_twin, p_name = ("Ntwin", name) if param == "N" else (param, param)
    twin = _outcome(build("Ntwin"), p_twin, ts, rtol=1e-10, atol=1e-12)
    assert not isinstance(twin, str)
    assert _same(_outcome(build(name), p_name, ts, rtol=1e-10, atol=1e-12), twin)


@pytest.mark.parametrize("name", PARSER_NAMES)
def test_the_conversion_validator_reads_a_parser_name(tmp_path, name):
    from bngsim.convert._validate import _symbolic_verdict

    def build(law, sub):
        d = tmp_path / sub
        d.mkdir()
        return _net(d, [(name, 0.7), ("k", 1.0)], [("A()", "10")], ["1 0 f"], [("f", law)])

    a = build(f"k*{name}/(k+Ao)", "a")
    b = build(f"{name}*k/(Ao+k)", "b")
    assert _symbolic_verdict(a, b)[0] == "equal"


def _varvol_sbml(tmp_path, name, call):
    """A compartment whose size an assignment rule moves with ``name``, plus
    ``factorial(3)`` when ``call``: a call sympy writes as ``Function(...)``."""
    term = '<apply><factorial/><cn type="integer">3</cn></apply>' if call else ""
    path = tmp_path / f"{name}_{call}.xml"
    path.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="m">
  <listOfCompartments><compartment id="c" size="1" constant="false"/></listOfCompartments>
  <listOfSpecies><species id="A" compartment="c" initialConcentration="5"
   hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
  <listOfParameters>
   <parameter id="{name}" value="0.4" constant="true"/>
   <parameter id="k" value="0.3" constant="true"/>
  </listOfParameters>
  <listOfRules>
   <assignmentRule variable="c"><math xmlns="http://www.w3.org/1998/Math/MathML">
    <apply><plus/><cn type="integer">1</cn>{term}
     <apply><times/><cn>0.5</cn><ci>{name}</ci>
      <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>
     </apply></apply></math></assignmentRule>
  </listOfRules>
  <listOfReactions>
   <reaction id="r" reversible="false">
    <listOfReactants>
     <speciesReference species="A" stoichiometry="1" constant="true"/>
    </listOfReactants>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
     <apply><times/><ci>c</ci><ci>k</ci><ci>A</ci></apply></math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>""")
    return bngsim.Model.from_sbml(str(path))


@pytest.mark.parametrize("call", [False, True])
@pytest.mark.parametrize("name", PARSER_NAMES)
def test_an_sbml_compartment_sized_by_a_parser_name_loads_and_runs_as_its_twin(
    tmp_path, name, call
):
    # On main the load itself failed, for a plain run too: for Float and
    # Integer always, for Function beside the call.
    def species(n):
        sim = bngsim.Simulator(_varvol_sbml(tmp_path, n, call), method="ode")
        return np.asarray(sim.run(sample_times=TS, rtol=1e-10, atol=1e-12).species)

    np.testing.assert_allclose(species(name), species("Ntwin"), rtol=1e-10, atol=1e-12)
