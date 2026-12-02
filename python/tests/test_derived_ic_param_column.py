"""Issue #715 — a derived parameter that sets a species' initial condition gets
its own sensitivity column.

bngsim answers a requested derived parameter on its own terms: the column a
``force_override`` pin of it makes real. For ``B() Rt`` with ``Rt = 3*R0`` that
column starts at ∂B(0)/∂Rt = 1. Since issue #43 the IC seed was computed in
Python and routed only to the primaries the expression reaches, and any Python
seed replaces the C++ identity loop that used to cover the derived index, so the
Rt column started at 0: all zero when Rt only sets the IC, and only the
right-hand-side part when Rt also drives a rate. No warning.

Closed forms (linear ODEs, no bngsim code):

* ``B -> 0`` at kd = 0.5 from B(0) = Rt:  dB/dRt = e^(−kd·t), dB/dR0 = 3·e^(−kd·t).
* Nested, Rt = 2*Q and Q = 3*R0:  dB/dQ = 2·e^(−kd·t), dB/dRt = e^(−kd·t).
* ``0 -> B`` at rate Rt as well, with Rt = 1:  B = 2 − e^(−t/2) in each
  derivative, so dB/dRt = 2 − e^(−t/2).
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

T = np.array([0.0, 1.0, 2.0])
DECAY = np.exp(-0.5 * T)

DERIVED = """\
begin parameters
    1 R0  10
    2 kd  0.5
    3 Rt  3*R0
end parameters
begin species
    1 B() Rt
end species
begin reactions
    1 1 0 kd
end reactions
"""

NESTED = """\
begin parameters
    1 R0  10
    2 kd  0.5
    3 Q   3*R0
    4 Rt  2*Q
end parameters
begin species
    1 B() Rt
end species
begin reactions
    1 1 0 kd
end reactions
"""

# Rt = 1 (through R0 = 1/3) sets B(0) and is also the production rate.
PRODUCED = """\
begin parameters
    1 R0  0.3333333333333333
    2 kd  0.5
    3 Rt  3*R0
end parameters
begin species
    1 B() Rt
end species
begin reactions
    1 0 1 Rt
    2 1 0 kd
end reactions
"""


def _column(tmp_path, text, params):
    net = tmp_path / "m.net"
    net.write_text(text)
    model = bngsim.Model.from_net(net)
    run = bngsim.Simulator(model, method="ode", sensitivity_params=list(params)).run(
        sample_times=list(T), rtol=1e-11, atol=1e-13
    )
    return np.asarray(run.sensitivities)[:, 0, :]


def test_the_derived_column_starts_at_one(tmp_path):
    s = _column(tmp_path, DERIVED, ["Rt", "R0"])
    np.testing.assert_allclose(s[:, 0], DECAY, rtol=1e-8)
    np.testing.assert_allclose(s[:, 1], 3.0 * DECAY, rtol=1e-8)


def test_the_derived_column_alone(tmp_path):
    """Requested by itself, the same column: no primary row to lean on."""
    s = _column(tmp_path, DERIVED, ["Rt"])
    np.testing.assert_allclose(s[:, 0], DECAY, rtol=1e-8)


def test_every_derived_parameter_on_the_chain_gets_its_column(tmp_path):
    s = _column(tmp_path, NESTED, ["Q", "Rt", "R0"])
    np.testing.assert_allclose(s[:, 0], 2.0 * DECAY, rtol=1e-8)
    np.testing.assert_allclose(s[:, 1], DECAY, rtol=1e-8)
    np.testing.assert_allclose(s[:, 2], 6.0 * DECAY, rtol=1e-8)


def test_an_ic_parameter_that_also_drives_a_rate_carries_both_parts(tmp_path):
    """Before the fix this returned only the rate part, 2·(1 − e^(−t/2)):
    0 at t = 0 by construction and 44% low at t = 1."""
    s = _column(tmp_path, PRODUCED, ["Rt"])
    np.testing.assert_allclose(s[:, 0], 2.0 - DECAY, rtol=1e-7)


def test_the_effective_seed_reports_the_derived_row(tmp_path):
    net = tmp_path / "m.net"
    net.write_text(DERIVED)
    model = bngsim.Model.from_net(net)
    assert model.effective_ic_sensitivity(["Rt", "R0"]) == {"B()": {"R0": 3.0, "Rt": 1.0}}


def test_an_sbml_initial_assignment_gets_its_column_too(tmp_path):
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        "species S; p1 = 10; p2 = 3*p1; S = p2; kd = 0.5; J0: S -> ; kd*S"
    )
    run = bngsim.Simulator(model, method="ode", sensitivity_params=["p2"]).run(
        sample_times=list(T), rtol=1e-11, atol=1e-13
    )
    np.testing.assert_allclose(np.asarray(run.sensitivities)[:, 0, 0], DECAY, rtol=1e-8)


def test_a_user_parameter_named_like_a_carrier_keeps_its_column(tmp_path):
    """Only the loader's own ``_ic_<species>`` is a carrier. A user parameter that
    merely starts with ``_ic_`` is an ordinary derived parameter: seeded, and
    reported."""
    net = tmp_path / "m.net"
    net.write_text(DERIVED.replace("Rt", "_ic_x"))
    model = bngsim.Model.from_net(net)
    run = bngsim.Simulator(model, method="ode", sensitivity_params=["_ic_x"]).run(
        sample_times=list(T), rtol=1e-11, atol=1e-13
    )
    np.testing.assert_allclose(np.asarray(run.sensitivities)[:, 0, 0], DECAY, rtol=1e-8)
    assert bngsim.Model.from_net(net).effective_ic_sensitivity(["_ic_x"]) == {
        "B()": {"_ic_x": 1.0}
    }


def test_a_carrier_is_seeded_when_named_and_never_reported(tmp_path):
    """``S = 3*p1`` is lowered to a synthetic ``_ic_S = 3*p1`` (issue #147). A run
    that names the carrier gets its real column, e^(−kd·t); the report still
    speaks only of the symbols the model was written in."""
    pytest.importorskip("antimony")
    text = "species S; p1 = 10; S = 3*p1; kd = 0.5; J0: S -> ; kd*S"
    model = bngsim.Model.from_antimony_string(text)
    assert "_ic_S" in model.param_names
    run = bngsim.Simulator(model, method="ode", sensitivity_params=["_ic_S"]).run(
        sample_times=list(T), rtol=1e-11, atol=1e-13
    )
    np.testing.assert_allclose(np.asarray(run.sensitivities)[:, 0, 0], DECAY, rtol=1e-8)
    report = bngsim.Model.from_antimony_string(text).effective_ic_sensitivity()
    assert report == {"S": {"p1": 3.0}}


_MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">'


def _species(sid: str) -> str:
    return (
        f'<species id="{sid}" compartment="C" initialConcentration="0" '
        'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
    )


# B(0) = a*b and A(0) = 2*B*a, with a = 1.5, b = 2; A -> at k*A.
READS_ANOTHER_CARRIER = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfCompartments><compartment id="C" size="1" spatialDimensions="3" constant="true"/>
</listOfCompartments>
<listOfSpecies>{_species("A")}{_species("B")}</listOfSpecies>
<listOfParameters><parameter id="a" value="1.5" constant="true"/>
<parameter id="b" value="2" constant="true"/><parameter id="k" value="0.1" constant="true"/>
</listOfParameters>
<listOfInitialAssignments>
<initialAssignment symbol="B">{_MATH}<apply><times/><ci>a</ci><ci>b</ci></apply></math>
</initialAssignment>
<initialAssignment symbol="A">{_MATH}<apply><times/><cn>2</cn><ci>B</ci><ci>a</ci></apply></math>
</initialAssignment>
</listOfInitialAssignments>
<listOfReactions><reaction id="R" reversible="false"><listOfReactants>
<speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw>{_MATH}<apply><times/><ci>k</ci><ci>A</ci></apply></math></kineticLaw></reaction>
</listOfReactions></model></sbml>"""


def test_a_carrier_another_initial_value_reads_is_not_reported_either():
    """B's value is lowered to a carrier ``_ic_B = a*b``, and A's, which reads
    B, to ``_ic_A = 2*_ic_B*a`` (issue #147). A(0) = 2a²b, so ∂A(0)/∂a = 4ab = 12
    and ∂A(0)/∂b = 2a² = 4.5, both whole in A's row; ∂B(0)/∂a = b = 2 and
    ∂B(0)/∂b = a = 1.5. The partial through B's carrier, 2a = 3, was reported
    in A's row beside them as ``_ic_B``."""
    model = bngsim.Model.from_sbml_string(READS_ANOTHER_CARRIER)
    assert {"_ic_A", "_ic_B"} <= set(model.param_names)
    report = model.effective_ic_sensitivity(list(model.param_names))
    assert report == {
        "A": pytest.approx({"a": 12.0, "b": 4.5}, rel=1e-12),
        "B": pytest.approx({"a": 2.0, "b": 1.5}, rel=1e-12),
    }
