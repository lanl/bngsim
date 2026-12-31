"""A rate law too long written out declines the analytical Jacobian up front
(issue #1255).

A compartment whose size is read through a diamond of rules, ``r_i :=
sin(r_{i-1}) + cos(r_{i-2})``, gives the dilution term a rate law whose
functions, written out, are exponential in the depth, and do not collect
(issue #1124 collects ``r_{i-1} + r_{i-2}``, not this). Building the Simulator
derived, checked and printed a derivative as long: 3.1 s at 12 rules, 57 s at
18 and 110 s at 22, where ``jacobian="fd"`` built in under 10 ms. Neither the
native saturable path nor the GH #95 budget stopped it: the native path wrote
the text out, and the budget is asked only before each ``sp.diff``.

Past the inlining limit, a law that does not collect now declines (``kind
"written_out"``) from its predicted length, before the text is written, and the
model runs on the finite-difference Jacobian it would otherwise have paid for.
The decline is the attach's bet under a finite budget, and nothing else's: an
unbounded budget keeps the analytical Jacobian, and the sensitivity RHS keeps
its analytic J·yS (both lost in the first version of the fix).
"""

from __future__ import annotations

import shutil
import time

import bngsim
import numpy as np
import pytest
from bngsim import _jacobian as J
from bngsim import _saturable_jacobian as S

_M = 'xmlns="http://www.w3.org/1998/Math/MathML"'


def _ap(op, *a):
    return f"<apply><{op}/>{''.join(a)}</apply>"


def _ci(x):
    return f"<ci>{x}</ci>"


def _cn(x):
    return f"<cn>{x}</cn>"


def _dilution(n: int) -> str:
    """The issue's model: S decays in c; cv := 1 + 1e-6·r_{n-1}, a size read
    through the diamond, over a jump in S; Sn is diluted in cv."""
    bottom = (
        f"<piecewise><piece>{_ci('S')}{_ap('gt', _ci('S'), _cn(3))}</piece>"
        f"<otherwise>{_ap('times', _cn(2), _ci('S'))}</otherwise></piecewise>"
    )
    rules = [("r0", bottom), ("r1", _ap("plus", _ci("r0"), _cn(1)))]
    rules += [
        (f"r{i}", _ap("plus", _ap("sin", _ci(f"r{i - 1}")), _ap("cos", _ci(f"r{i - 2}"))))
        for i in range(2, n)
    ]
    rules.append(("cv", _ap("plus", _cn(1), _ap("times", _cn(1e-6), _ci(f"r{n - 1}")))))
    rx = "".join(
        f'<assignmentRule variable="{v}"><math {_M}>{b}</math></assignmentRule>' for v, b in rules
    )
    ps = "".join(f'<parameter id="r{i}" constant="false"/>' for i in range(n))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfCompartments><compartment id="c" size="1" constant="true"/>
<compartment id="cv" size="1" constant="false"/></listOfCompartments>
<listOfSpecies>
<species id="S" compartment="c" initialConcentration="10" hasOnlySubstanceUnits="false"
 boundaryCondition="false" constant="false"/>
<species id="Sn" compartment="cv" initialConcentration="5" hasOnlySubstanceUnits="false"
 boundaryCondition="false" constant="false"/>
</listOfSpecies>
<listOfParameters><parameter id="k" value="0.5" constant="true"/>{ps}</listOfParameters>
<listOfRules>{rx}</listOfRules>
<listOfReactions><reaction id="degS" reversible="false"><listOfReactants>
<speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw><math {_M}><apply><times/><ci>k</ci><ci>S</ci><ci>c</ci></apply></math></kineticLaw>
</reaction></listOfReactions></model></sbml>"""


def _built(n: int, **kw):
    """The model of ``n`` rules, its Simulator, and the processor time the
    Simulator took to make. Not the wall clock: a build of 0.05 s read 3.06 s
    there on a CI Mac that was busy with other work."""
    model = bngsim.Model.from_sbml_string(_dilution(n))
    t0 = time.process_time()
    sim = bngsim.Simulator(model, method="ode", **kw)
    return model, sim, time.process_time() - t0


def _y(sim):
    r = sim.run(t_span=(0.0, 4.0), n_points=9, rtol=1e-9, atol=1e-12)
    return np.asarray(r.species)


@pytest.mark.parametrize("n", [12, 18, 30, 40])
def test_the_issues_model_builds_in_milliseconds_and_runs_as_fd(n):
    """Main took 3.1 s at 12 rules and 57 s at 18 (30 was not measured; 22 took
    110 s).

    The default backend compiles the right-hand side (#2167), and the first
    build of a text compiles it and loads the library, 0.2–0.3 s here: the
    clock read 4.3 s at 30 rules on a CI Mac. The finite-difference twin is
    built first, so the clock times the derivation and not the compile. The
    twin derives nothing: a twin that did would warm the derivation's caches,
    and a model that no longer declines would build inside the limit (1.2 s at
    12 rules, 4.1 s cold).

    The decision itself is linear in the depth, 15 ms at 30 rules and 18 ms at
    40. The fold cap's first check of an inlined function (#2281) walked each
    path to a shared node, 1.6x the time a rule: 0.13 s at 30 rules, which no
    clock here would catch, and about 5 s at 40."""
    _fd_model, fd, _ = _built(n, jacobian="fd")
    model, sim, built = _built(n)
    assert built < 2.0, built
    assert model.analytical_jacobian_decline["kind"] == "written_out"
    assert "written out" in model.analytical_jacobian_status
    np.testing.assert_array_equal(_y(sim), _y(fd))


def test_the_codegen_run_builds_fast_too():
    model, sim, built = _built(18, codegen=True)
    assert built < 30.0, built  # the derivation took 57 s
    assert model.analytical_jacobian_decline["kind"] == "written_out"
    _fd_model, fd, _ = _built(18, jacobian="fd", codegen=True)
    np.testing.assert_allclose(_y(sim), _y(fd), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", [12, 30])
def test_a_declined_model_runs_as_fd(n):
    """The run of the two tests above with no clock read: sanitizers.yml
    leaves those out for their caps, and this is the declined model's solve
    under ASan and UBSan."""
    model, sim, _ = _built(n)
    assert model.analytical_jacobian_decline["kind"] == "written_out"
    _fd_model, fd, _ = _built(n, jacobian="fd")
    np.testing.assert_array_equal(_y(sim), _y(fd))


@pytest.mark.previous_engine
def test_a_law_under_the_limit_keeps_its_analytical_jacobian():
    """Control: at 10 rules the law writes out to 18 thousand characters, under
    the limit, and is derived as before."""
    model, _sim, _ = _built(10)
    assert model.analytical_jacobian_status == "complete"


def _context(n: int):
    model = bngsim.Model.from_sbml_string(_dilution(n))
    funcs = dict(zip(model._core.function_names, model._core.function_expressions, strict=True))
    return model, funcs


def test_the_length_is_asked_before_the_text_is_written(monkeypatch):
    """The attach declines without writing the law out on either derivation
    path: at 30 rules it would be tens of millions of characters."""
    monkeypatch.delenv("BNGSIM_JAC_DERIV_BUDGET_S", raising=False)
    model, funcs = _context(30)
    law = funcs["cv"]
    assert J._inlined_length(law, funcs) > 100 * J._INLINE_TEXT_LIMIT
    assert J._written_out_measure(law, funcs)[0] == J._inlined_length(law, funcs)

    def refuse(*_a, **_k):
        raise AssertionError("the law was written out")

    monkeypatch.setattr(J, "_inline_functions", refuse)
    monkeypatch.setattr(S, "_inline_functions", refuse)
    assert J.attach_functional_jacobian(model._core) is False
    assert J.last_decline()["kind"] == "written_out"


def test_a_law_that_collects_past_the_limit_is_not_declined():
    """Control: #1124's sum diamond passes the limit written out and collects;
    it gets its collected form, not a decline (its own test pins the answer)."""
    rules = {"r0": "S", "r1": "(S + 1)"}
    rules.update({f"r{i}": f"r{i - 1} + r{i - 2}" for i in range(2, 26)})
    law = "k*r25"
    assert J._inlined_length(law, rules) > J._INLINE_TEXT_LIMIT
    assert J._written_out_measure(law, rules)[0] == 0
    assert len(J._inline_functions(law, rules)) < J._INLINE_TEXT_LIMIT


@pytest.mark.parametrize("unbounded", ["env", "genome_scale"])
def test_an_unbounded_budget_keeps_the_analytical_jacobian(monkeypatch, unbounded):
    """The decline is GH #95's bet decided early, so it is placed only where that
    bet is: with no budget, by BNGSIM_JAC_DERIV_BUDGET_S=inf or because the model
    is too large for FD to be a fallback (GH #187), the law is derived as on main.
    11 rules write out to 31 thousand characters."""
    if unbounded == "env":
        monkeypatch.setenv("BNGSIM_JAC_DERIV_BUDGET_S", "inf")
    else:
        monkeypatch.delenv("BNGSIM_JAC_DERIV_BUDGET_S", raising=False)
        monkeypatch.setattr(J, "_FD_NONVIABLE_SPECIES", 1)
    model, _sim, _ = _built(11)
    assert model.analytical_jacobian_status == "complete"


def _switched_diamond(n: int) -> str:
    """S -> P at k·S·(3 + r_{n-1}), r_i := sin(r_{i-1}) + cos(r_{i-2}) from S, and
    P -> Q at k2·P once P > 2: a law past the limit beside a crossing that moves
    with k and k2."""
    rules = [("r0", _ci("S")), ("r1", _ap("plus", _ci("S"), _cn(1)))]
    rules += [
        (f"r{i}", _ap("plus", _ap("sin", _ci(f"r{i - 1}")), _ap("cos", _ci(f"r{i - 2}"))))
        for i in range(2, n)
    ]
    rx = "".join(
        f'<assignmentRule variable="{v}"><math {_M}>{b}</math></assignmentRule>' for v, b in rules
    )
    ps = "".join(f'<parameter id="r{i}" constant="false"/>' for i in range(n))
    sp = "".join(
        f'<species id="{s}" compartment="c" initialConcentration="{x0}" '
        'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
        for s, x0 in (("S", 10), ("P", 0), ("Q", 0))
    )
    law = _ap("times", _ci("k"), _ci("S"), _ci("c"), _ap("plus", _cn(3), _ci(f"r{n - 1}")))
    switched = (
        f"<piecewise><piece>{_ap('times', _ci('k2'), _ci('P'))}{_ap('gt', _ci('P'), _cn(2))}"
        f"</piece><otherwise>{_cn(0)}</otherwise></piecewise>"
    )
    rxns = "".join(
        f'<reaction id="{rid}" reversible="false"><listOfReactants><speciesReference '
        f'species="{a}" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts>'
        f'<speciesReference species="{b}" stoichiometry="1" constant="true"/></listOfProducts>'
        f"<kineticLaw><math {_M}>{kl}</math></kineticLaw></reaction>"
        for rid, a, b, kl in (
            ("mk", "S", "P", law),
            ("sw", "P", "Q", _ap("times", _ci("c"), switched)),
        )
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
<listOfSpecies>{sp}</listOfSpecies>
<listOfParameters><parameter id="k" value="0.5" constant="true"/>
<parameter id="k2" value="0.3" constant="true"/>{ps}</listOfParameters>
<listOfRules>{rx}</listOfRules>
<listOfReactions>{rxns}</listOfReactions></model></sbml>"""


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler on PATH")
def test_the_sensitivity_rhs_keeps_its_analytic_jacobian_vector_product(monkeypatch):
    """The sensitivity RHS derives J·yS through the same primitives, and there the
    derivative keeps the gradient right. Declined there, this model's crossing
    made the run refuse (SensitivityUnsupportedError) where main's analytic
    gradient matches a finite difference of the trajectory; a model with no
    crossing went onto CVODES' difference quotient."""
    monkeypatch.delenv("BNGSIM_JAC_DERIV_BUDGET_S", raising=False)
    doc = _switched_diamond(16)
    model = bngsim.Model.from_sbml_string(doc)
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "k2"])
    assert model.analytical_jacobian_decline["kind"] == "written_out"
    assert sim.has_analytic_sens_rhs
    span = {"t_span": (0.0, 4.0), "n_points": 9}
    sens = np.asarray(sim.run(**span, rtol=1e-10, atol=1e-12).sensitivities)

    def species(name: str, value: float) -> np.ndarray:
        m = bngsim.Model.from_sbml_string(doc)
        m.set_param(name, value)
        run = bngsim.Simulator(m, method="ode", jacobian="fd").run(**span, rtol=1e-12, atol=1e-14)
        return np.asarray(run.species)

    for col, (name, value) in enumerate((("k", 0.5), ("k2", 0.3))):
        h = 1e-3 * value
        fd = (species(name, value + h) - species(name, value - h)) / (2 * h)
        np.testing.assert_allclose(sens[:, :, col], fd, rtol=1e-4, atol=1e-6)


def test_the_decline_has_a_kind_a_census_can_group_by():
    assert "written_out" in J.DECLINE_KINDS
