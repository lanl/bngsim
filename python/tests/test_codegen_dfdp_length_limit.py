"""A rate law whose ∂f/∂p is too long to compile declines it (issue #2552).

The derivation budget was the only bound on the analytic sensitivity RHS. With
``BNGSIM_SENS_DERIV_BUDGET_S=inf`` BIOMD0000000385 (6 species, 4 reactions) derived
14.5 million characters for one rate law, wrote 63 MB of C, and its compile ran out
the 600 s timeout: no Simulator, where the default budget gives one on CVODES'
difference quotient. Now one law's derivatives have a length limit, the same at
every budget, and past it the model runs on the difference quotient.
"""

from __future__ import annotations

import logging
import subprocess

import bngsim
import numpy as np
import pytest
from bngsim import _codegen as cg

pytest.importorskip("sympy")

_SENS_ENV = "BNGSIM_SENS_DERIV_BUDGET_S"


@pytest.fixture(autouse=True)
def _own_cache_and_no_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv(_SENS_ENV, raising=False)


def _net(params: str, law: str) -> str:
    return f"""\
begin parameters
{params}
end parameters
begin functions
    1 rate() {law}
end functions
begin species
    1 A() 6.0
    2 B() 1.0
end species
begin reactions
    1 1 2 rate #_R1
    2 2 1 kdeg #_R2
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""


# Each parameter is a symbol of the law.
DIRECT = _net(
    "    1 kmax 3.5  # Constant\n    2 Km 4.0  # Constant\n    3 kdeg 0.2  # Constant",
    "kmax*Atot/(Km + Atot)",
)
# The law reads only a derived parameter, whose chain rule writes the same
# derivative again for each of the two primaries behind it.
DERIVED = _net(
    "    1 a 2.0  # Constant\n    2 b 3.0  # Constant\n"
    "    3 Km a*b  # ConstantExpression\n    4 kdeg 0.2  # Constant",
    "Atot/(Km + Atot)",
)

# A is held by its amount and its compartment's size is a parameter, so the law's
# ∂/∂C comes through the observable, and no symbol of the law names C.
_M = 'xmlns="http://www.w3.org/1998/Math/MathML"'
VOLUME = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
<model id="m"><listOfCompartments>
<compartment id="C" spatialDimensions="3" size="3" constant="true"/></listOfCompartments>
<listOfSpecies>
<species id="A" compartment="C" initialConcentration="6" hasOnlySubstanceUnits="true"
 boundaryCondition="false" constant="false"/>
<species id="B" compartment="C" initialConcentration="1" hasOnlySubstanceUnits="true"
 boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="Km" value="4" constant="true"/></listOfParameters>
<listOfReactions><reaction id="r" reversible="false" fast="false">
<listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/>
</listOfReactants><listOfProducts>
<speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
<kineticLaw><math {_M}><apply><divide/><apply><sin/><ci>A</ci></apply>
<apply><plus/><ci>Km</ci><ci>A</ci></apply></apply></math></kineticLaw>
</reaction></listOfReactions></model></sbml>"""


def _model(text: str, tmp_path):
    if text.startswith("<?xml"):
        return bngsim.Model.from_sbml_string(text)
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _terms(text: str, tmp_path):
    core = _model(text, tmp_path)._core
    return cg._functional_dfdp_terms(core, core.codegen_data())


@pytest.mark.parametrize("budget", [None, "inf", "1000"])
@pytest.mark.parametrize(
    ("text", "law_terms"),
    [(DIRECT, 2), (DERIVED, 3), (VOLUME, 3)],
    ids=["a parameter", "a derived parameter", "a compartment size"],
)
def test_every_derivative_of_a_law_counts(text, law_terms, budget, tmp_path, monkeypatch):
    """The limit is on all a law's derivatives together, at any budget: a limit of
    their length keeps them, and one character less declines."""
    if budget is not None:
        monkeypatch.setenv(_SENS_ENV, budget)
    terms, why = _terms(text, tmp_path)
    assert why is None
    (law,) = (t for t in terms.values() if t)
    assert len(law) == law_terms
    length = sum(len(c) for _k, c in law)

    monkeypatch.setattr(cg, "_DFDP_TEXT_LIMIT", length)
    assert _terms(text, tmp_path) == (terms, None)

    monkeypatch.setattr(cg, "_DFDP_TEXT_LIMIT", length - 1)
    declined, why = _terms(text, tmp_path)
    assert declined == {}
    assert f"its ∂f/∂p is longer than {length - 1:,} characters of C" in why


def test_a_derivative_past_the_limit_is_not_searched_for_a_joined_form(tmp_path, monkeypatch):
    """The search works on the derivative itself, so a long one would take long."""
    asked = []
    real = cg._limit_form_c
    monkeypatch.setattr(cg, "_limit_form_c", lambda *a: asked.append(1) or real(*a))
    text = _net("    1 Km 4.0  # Constant\n    2 kdeg 0.2  # Constant", "1/(1 + Km/Atot)")
    assert _terms(text, tmp_path)[1] is None
    assert asked  # the law does ask for one
    asked.clear()
    monkeypatch.setattr(cg, "_DFDP_TEXT_LIMIT", 5)
    assert _terms(text, tmp_path)[1] is not None
    assert not asked


def test_the_limit_is_between_what_runs_and_what_does_not_compile():
    """BIOMD0000000373's longest law derives to 510,706 characters by default, and runs.
    GCC took over 170 s and 10 GB on 1.9 million of BIOMD0000000385's."""
    assert 510_706 < cg._DFDP_TEXT_LIMIT < 1_900_000


def _long_law() -> str:
    """A law of 256 copies of Atot/(k0 + Atot), in sines and cosines that do not
    collect. Its derivatives are 368,958 characters."""
    params = "\n".join(f"    {i + 1} k{i} {1 + i / 10}  # Constant" for i in range(9))
    law = "Atot/(k0 + Atot)"
    for i in range(1, 9):
        law = f"(sin({law}) + k{i}*cos({law}))"
    return _net(params + "\n    10 kdeg 0.2  # Constant", f"0.01*{law}")


def _sensitivities(model, names):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=names)
    return sim, np.asarray(sim.run(t_span=(0.0, 2.0), n_points=5, rtol=1e-9).sensitivities)


def test_an_unbounded_budget_gives_a_simulator_and_right_sensitivities(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv(_SENS_ENV, "inf")
    monkeypatch.setattr(cg, "_DFDP_TEXT_LIMIT", 100_000)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        sim, sens = _sensitivities(_model(_long_law(), tmp_path), ["k0", "k8"])
    assert sim.has_analytic_sens_rhs is False
    said = "\n".join(r.getMessage() for r in caplog.records)
    assert "longer than 100,000 characters of C" in said
    assert "difference quotient" in said
    # The law is longer than a saved decline may be, and the reason is still in it, on
    # this build and on one that finds the library in the cache.
    assert len(_long_law()) > cg._SENS_DECLINE_MAX_CHARS
    again = bngsim.Simulator(
        _model(_long_law(), tmp_path), method="ode", sensitivity_params=["k0", "k8"]
    )
    for one in (sim, again):
        assert "longer than 100,000 characters of C" in one.sens_rhs_decline_reason

    def species(name: str, value: float) -> np.ndarray:
        m = _model(_long_law(), tmp_path)
        m.set_param(name, value)
        sim = bngsim.Simulator(m, method="ode", jacobian="fd")
        return np.asarray(sim.run(t_span=(0.0, 2.0), n_points=5, rtol=1e-11, atol=1e-13).species)

    for col, (name, value) in enumerate((("k0", 1.0), ("k8", 1.8))):
        h = 1e-4 * value
        fd = (species(name, value + h) - species(name, value - h)) / (2 * h)
        assert np.abs(fd).max() > 1e-4
        np.testing.assert_allclose(sens[:, :, col], fd, rtol=1e-3, atol=1e-7)


@pytest.mark.parametrize("units", [0, 2], ids=["one file", "split"])
def test_a_compile_that_times_out_says_what_would_help(units, tmp_path, monkeypatch):
    """More cores help a source that is split between them, and not one file."""

    def times_out(*args, **kwargs):
        raise subprocess.TimeoutExpired("cc", 600)

    monkeypatch.setattr(cg._toolchain, "check", lambda: (["cc"], None))
    monkeypatch.setattr(cg, "_bracket_depth_flags", lambda *a: [])
    monkeypatch.setattr(cg, "_resolve_codegen_jobs", lambda n: 2)
    monkeypatch.setattr(cg, "_run_compile", times_out)
    monkeypatch.setattr(cg, "_compile_sharded", times_out)
    source = "int f(void){return 0;}\n"
    if units:
        source = f"{cg._CHUNK_MARKER}\n{source}"
        monkeypatch.setattr(cg, "_split_sharded_source", lambda s: ("int d;", ["int u;"] * units))
    with pytest.raises(cg.CodegenBuildError, match="timed out after") as err:
        cg.compile_rhs(source, "0" * 64)
    said = str(err.value)
    assert "BNGSIM_CODEGEN_TIMEOUT" in said and "codegen=False" in said
    assert ("BNGSIM_CODEGEN_JOBS" in said) is bool(units)
    assert ("compiled as one file" in said) is not bool(units)
