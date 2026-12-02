"""A name the SBML loader makes up is never an id of the file, nor another
name it made (issue #1520).

The loader holds a kinetic law's local parameter as ``_lp_<reaction>_<id>``,
an id the evaluator reserves as ``_ant_<id>``, a rate rule as ``_rhs_<id>``,
and so on. SBML lets an id be spelled like any of those, and two of them can
be spelled alike from ordinary ids, which are joined by ``_``. The two then
shared one name in the model: a rate constant read an unrelated rule's value
with no warning, or the load was refused.

Every expected value here is a closed form, written beside the model that
has it. The models are small enough to solve by hand, and none of the values
comes from a run of bngsim.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim._sbml_loader import _MadeNames, sbml_local_param_names

libsbml = pytest.importorskip("libsbml")

MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">'
CLOCK = (
    '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>'
)
TWO_PLUS_T = f"{MATH}<apply><plus/><cn>2</cn>{CLOCK}</apply></math>"

# rtol 1e-10 and atol 1e-12 on values of order 1 leave an error near 1e-9; the
# values a shared name gave were off by 2 or more.
TOL = 1e-7
# R: S -> , at C*k*S with C = 1 and k = 0.1, from [S](0) = 3.
S_AT_2 = 3.0 * math.exp(-0.1 * 2.0)


def species(sid: str, value: float, compartment: str = "C") -> str:
    return (
        f'<species id="{sid}" compartment="{compartment}" initialConcentration="{value}" '
        'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
    )


def parameter(pid: str, value: float, constant: bool = True) -> str:
    return f'<parameter id="{pid}" value="{value}" constant="{str(constant).lower()}"/>'


def times(*names: str) -> str:
    return f"{MATH}<apply><times/>{''.join(f'<ci>{n}</ci>' for n in names)}</apply></math>"


def reaction(
    rid: str,
    reactant: str,
    law: str,
    local: dict[str, float] | None = None,
    reference_id: str = "",
    stoichiometry: float = 1,
    product: str = "",
) -> str:
    ref_id = f'id="{reference_id}" ' if reference_id else ""
    locals_ = "".join(f'<localParameter id="{k}" value="{v}"/>' for k, v in (local or {}).items())
    products = (
        f'<listOfProducts><speciesReference species="{product}" stoichiometry="1" '
        'constant="true"/></listOfProducts>'
        if product
        else ""
    )
    return (
        f'<reaction id="{rid}" reversible="false"><listOfReactants>'
        f'<speciesReference {ref_id}species="{reactant}" stoichiometry="{stoichiometry}" '
        f'constant="true"/></listOfReactants>{products}<kineticLaw>{law}'
        f"<listOfLocalParameters>{locals_}</listOfLocalParameters></kineticLaw></reaction>"
    )


def document(
    *,
    compartments: str = "",
    species_: str = "",
    parameters: str = "",
    rules: str = "",
    reactions: str = "",
    functions: str = "",
    events: str = "",
    assignments: str = "",
) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfFunctionDefinitions>{functions}</listOfFunctionDefinitions>
<listOfCompartments><compartment id="C" size="1" spatialDimensions="3" constant="true"/>
{compartments}</listOfCompartments>
<listOfSpecies>{species("S", 3)}{species_}</listOfSpecies>
<listOfParameters>{parameters}</listOfParameters>
<listOfInitialAssignments>{assignments}</listOfInitialAssignments>
<listOfRules>{rules}</listOfRules>
<listOfReactions>{reactions}</listOfReactions>
<listOfEvents>{events}</listOfEvents></model></sbml>"""


R_LOCAL_K = reaction("R", "S", times("C", "k", "S"), {"k": 0.1})


def load(text: str):
    """The model, loaded with no warning."""
    doc = libsbml.readSBMLFromString(text)
    doc.checkConsistency()
    errors = [
        doc.getError(i).getMessage()
        for i in range(doc.getNumErrors())
        if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
    ]
    assert errors == [], errors  # each document is valid SBML
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return bngsim.Model.from_sbml_string(text)


def at_2(model, *names: str) -> list[float]:
    result = bngsim.Simulator(model, method="ode").run(
        t_span=(0, 2), n_points=3, rtol=1e-10, atol=1e-12, start="initial"
    )
    return [float(v) for v in result.as_roadrunner([f"[{n}]" for n in names])[-1]]


# ─── the issue's three cases ──────────────────────────────────────────────────


def test_a_species_spelled_like_a_local_parameters_name_keeps_its_own_value():
    """R's law reads its local k = 0.1, never the rule 2 + t of the species
    ``_lp_R_k``: [S](2) = 3 exp(-0.2). With the two under one name it was
    3 exp(-6) = 0.007436, the integral of 2 + t over [0, 2] being 6."""
    model = load(
        document(
            species_=species("_lp_R_k", 0),
            rules=f'<assignmentRule variable="_lp_R_k">{TWO_PLUS_T}</assignmentRule>',
            reactions=R_LOCAL_K,
        )
    )
    s, other = at_2(model, "S", "_lp_R_k")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert other == pytest.approx(4.0, abs=TOL)  # 2 + t at t = 2: the id keeps its rule
    # The id is the file's; the local parameter is the one renamed, and stays
    # a parameter of its own that can be set.
    assert model.get_param("_lp_R_k_1") == 0.1
    assert "_lp_R_k_1" in model.primary_param_names
    model.set_param("_lp_R_k_1", 0.2)
    assert at_2(model, "S")[0] == pytest.approx(3.0 * math.exp(-0.4), abs=TOL)


def test_an_id_spelled_like_a_reserved_ids_name_keeps_its_own_value():
    """The parameter ``log`` = 0.1 is held as ``_ant_log``; a species of that
    id, with the rule 2 + t, is not what R's law reads."""
    model = load(
        document(
            species_=species("_ant_log", 0),
            parameters=parameter("log", 0.1),
            rules=f'<assignmentRule variable="_ant_log">{TWO_PLUS_T}</assignmentRule>',
            reactions=reaction("R", "S", times("C", "log", "S")),
        )
    )
    s, other = at_2(model, "S", "_ant_log")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert other == pytest.approx(4.0, abs=TOL)
    assert model.get_param("_ant_log_1") == 0.1


def test_a_parameter_spelled_like_a_rate_rules_function_keeps_its_own_value():
    """R's law reads the parameter ``_rhs_X`` = 0.1, never the rate 5 of the
    rate rule on X, whose function the loader names ``_rhs_X``. It read 5:
    3 exp(-10) = 0.000136."""
    model = load(
        document(
            parameters=parameter("_rhs_X", 0.1) + parameter("X", 0, constant=False),
            rules=f'<rateRule variable="X">{MATH}<cn>5</cn></math></rateRule>',
            reactions=reaction("R", "S", times("C", "_rhs_X", "S")),
        )
    )
    s, x = at_2(model, "S", "X")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert x == pytest.approx(10.0, abs=TOL)  # X' = 5 from X(0) = 0
    assert model.get_param("_rhs_X") == 0.1


# ─── the id _lp_R_k as each kind of SBML symbol, beside R's local k ───────────

Q_DECAYS = reaction("_lp_R_k", "Q", times("C", "two", "Q"))  # Q -> at 2 Q

AS_EACH_KIND = {
    "a species an assignment rule sets": dict(
        species_=species("_lp_R_k", 0),
        rules=f'<assignmentRule variable="_lp_R_k">{TWO_PLUS_T}</assignmentRule>',
    ),
    "a second reaction": dict(
        species_=species("Q", 1), parameters=parameter("two", 2), reactions=Q_DECAYS
    ),
    "a species": dict(species_=species("_lp_R_k", 7)),
    "a constant parameter": dict(parameters=parameter("_lp_R_k", 7)),
    "a parameter an assignment rule sets": dict(
        parameters=parameter("_lp_R_k", 7, constant=False),
        rules=f'<assignmentRule variable="_lp_R_k">{TWO_PLUS_T}</assignmentRule>',
    ),
    "a parameter a rate rule moves": dict(
        parameters=parameter("_lp_R_k", 7, constant=False),
        rules=f'<rateRule variable="_lp_R_k">{MATH}<cn>5</cn></math></rateRule>',
    ),
    "a compartment": dict(
        compartments='<compartment id="_lp_R_k" size="7" spatialDimensions="3" constant="true"/>'
    ),
    "a species reference": dict(reference_id="_lp_R_k"),
    "a function definition": dict(
        functions=f'<functionDefinition id="_lp_R_k">{MATH}<lambda><bvar><ci>x</ci></bvar>'
        "<apply><times/><cn>7</cn><ci>x</ci></apply></lambda></math></functionDefinition>"
    ),
    "an event": dict(
        parameters=parameter("p", 0, constant=False),
        events=f'<event id="_lp_R_k" useValuesFromTriggerTime="true"><trigger initialValue="true" '
        f'persistent="true">{MATH}<apply><gt/>{CLOCK}<cn>1</cn></apply></math></trigger>'
        f'<listOfEventAssignments><eventAssignment variable="p">{MATH}<cn>7</cn></math>'
        "</eventAssignment></listOfEventAssignments></event>",
    ),
}


@pytest.mark.parametrize("kind", AS_EACH_KIND)
def test_the_id_of_any_symbol_may_be_spelled_like_a_local_parameters_name(kind):
    """Under SBML scoping R's law reads only its own k, whatever else the file
    calls ``_lp_R_k``: [S](2) = 3 exp(-0.2). Two of these read another value
    with no warning and six were refused."""
    parts = dict(AS_EACH_KIND[kind])
    r = reaction(
        "R", "S", times("C", "k", "S"), {"k": 0.1}, reference_id=parts.pop("reference_id", "")
    )
    parts["reactions"] = r + parts.get("reactions", "")
    model = load(document(**parts))
    assert at_2(model, "S")[0] == pytest.approx(S_AT_2, abs=TOL)
    if kind == "a second reaction":
        assert at_2(model, "Q")[0] == pytest.approx(math.exp(-4.0), abs=TOL)  # Q' = -2 Q
    # No id of the file is renamed: the local parameter is.
    local = model._sbml_record["made_names"][("lp", "R", "k")]
    assert local == "_lp_R_k_1"
    assert model.get_param(local) == 0.1
    assert model._sbml_record["made_names_suffixed"] == {"_lp_R_k_1": "_lp_R_k"}


# ─── two made names that meet, from ordinary ids ──────────────────────────────


@pytest.mark.parametrize("first", ["R", "R_f"])
def test_two_local_parameters_whose_names_meet_each_keep_their_own_rate(first):
    """Reaction R with local ``f_k`` and reaction R_f with local ``k`` both
    spell ``_lp_R_f_k``. R: S -> at 0.1 S, so [S](2) = 3 exp(-0.2); R_f: Q ->
    at 0.7 Q, so [Q](2) = 3 exp(-1.4). The load refused the pair."""
    rxns = {
        "R": reaction("R", "S", times("C", "f_k", "S"), {"f_k": 0.1}),
        "R_f": reaction("R_f", "Q", times("C", "k", "Q"), {"k": 0.7}),
    }
    order = [first, "R_f" if first == "R" else "R"]
    text = document(species_=species("Q", 3), reactions="".join(rxns[r] for r in order))
    model = load(text)
    s, q = at_2(model, "S", "Q")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert q == pytest.approx(3.0 * math.exp(-1.4), abs=TOL)
    # The first in the file has the name as its ids spell it.
    made = model._sbml_record["made_names"]
    names = {made[("lp", "R", "f_k")], made[("lp", "R_f", "k")]}
    assert names == {"_lp_R_f_k", "_lp_R_f_k_1"}
    second = order[1]
    assert made[("lp", second, "k" if second == "R_f" else "f_k")] == "_lp_R_f_k_1"
    # And the file alone tells a reader the same names.
    assert sbml_local_param_names(libsbml.readSBMLFromString(text).getModel()) == {
        key[1:]: name for key, name in made.items() if key[0] == "lp"
    }


@pytest.mark.parametrize("order", [("a_b", "a"), ("a", "a_b")])
def test_two_volume_divided_rates_whose_names_meet_each_keep_their_own_rate(order):
    """Reaction ``a_b`` in compartment ``c`` and reaction ``a`` in compartment
    ``b_c`` both spell the helper ``_vd_a_b_c``. Both rows read the body
    registered last.

    a_b: 0.5 X -> Y at k1 X c (k1 = 0.1, c = 2): [X]' = -0.05 [X], so
    [X](2) = 3 exp(-0.1), and [Y] = 2 (3 - [X]). a: 0.5 P -> Q at k2 P b_c
    (k2 = 0.7, b_c = 5): [P](2) = 3 exp(-0.7) and [Q] = 2 (3 - [P])."""
    rxns = {
        "a_b": reaction("a_b", "X", times("k1", "X", "c"), stoichiometry=0.5, product="Y"),
        "a": reaction("a", "P", times("k2", "P", "b_c"), stoichiometry=0.5, product="Q"),
    }
    text = document(
        compartments='<compartment id="c" size="2" spatialDimensions="3" constant="true"/>'
        '<compartment id="b_c" size="5" spatialDimensions="3" constant="true"/>',
        species_=species("X", 3, "c")
        + species("Y", 0, "c")
        + species("P", 3, "b_c")
        + species("Q", 0, "b_c"),
        parameters=parameter("k1", 0.1) + parameter("k2", 0.7),
        reactions="".join(rxns[r] for r in order),
    )
    model = load(text)
    x, p = 3.0 * math.exp(-0.1), 3.0 * math.exp(-0.7)
    assert at_2(model, "X", "Y", "P", "Q") == pytest.approx(
        [x, 2.0 * (3.0 - x), p, 2.0 * (3.0 - p)], abs=TOL
    )
    functions = list(model.function_names)
    assert len(functions) == len(set(functions))  # no name is listed twice


# ─── the other names the loader makes ─────────────────────────────────────────


def test_a_reaction_spelled_like_a_rate_rules_function_keeps_its_own_rate():
    """A reaction with id ``_rhs_X`` beside a rate rule on X: two functions of
    one name, with no parameter involved, and Q went negative. The reaction
    takes Q at the constant rate 2 from [Q](0) = 5, so [Q](2) = 1; X' = 5
    gives X(2) = 10."""
    model = load(
        document(
            species_=species("Q", 5),
            parameters=parameter("two", 2) + parameter("X", 0, constant=False),
            rules=f'<rateRule variable="X">{MATH}<cn>5</cn></math></rateRule>',
            reactions=R_LOCAL_K + reaction("_rhs_X", "Q", times("C", "two")),
        )
    )
    s, q, x = at_2(model, "S", "Q", "X")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert q == pytest.approx(1.0, abs=TOL)
    assert x == pytest.approx(10.0, abs=TOL)


def test_a_parameter_spelled_like_a_ruled_species_observable_loads():
    """A species an assignment rule sets is observed as ``_obs_<id>``; a
    parameter of that id, 0.1, is R's rate constant. The load failed to
    register the second."""
    model = load(
        document(
            species_=species("A", 0),
            parameters=parameter("_obs_A", 0.1),
            rules=f'<assignmentRule variable="A">{TWO_PLUS_T}</assignmentRule>',
            reactions=reaction("R", "S", times("C", "_obs_A", "S")),
        )
    )
    s, a = at_2(model, "S", "A")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert a == pytest.approx(4.0, abs=TOL)
    assert model.get_param("_obs_A") == 0.1


def test_a_species_spelled_like_an_initial_values_carrier_keeps_its_own_value():
    """U starts at a + b = 5 (an initialAssignment over two parameters, which
    the loader carries as the parameter ``_ic_U``) and decays at 0.1 U; a
    parameter of the id ``_ic_U`` is R2's rate constant 0.1 for S. Both decay
    at their own rate: [U](2) = 5 exp(-0.2), [S](2) = 3 exp(-0.2). After a is
    set to 4, a reset starts U at 4 + 3 = 7."""
    text = document(
        species_=species("U", 0),
        parameters=parameter("a", 2) + parameter("b", 3) + parameter("_ic_U", 0.1),
        assignments=f'<initialAssignment symbol="U">{MATH}<apply><plus/><ci>a</ci><ci>b</ci>'
        "</apply></math></initialAssignment>",
        reactions=reaction("R", "U", times("C", "k", "U"), {"k": 0.1})
        + reaction("R2", "S", times("C", "_ic_U", "S")),
    )
    model = load(text)
    # The carrier is seeded and never reported; the file's _ic_U is no carrier.
    assert model.effective_ic_sensitivity() == {"U": {"a": 1.0, "b": 1.0}}
    assert model._sbml_record["made_names"][("ic", "U")] == "_ic_U_1"
    u, s = at_2(model, "U", "S")
    assert u == pytest.approx(5.0 * math.exp(-0.2), abs=TOL)
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert model.get_param("_ic_U") == 0.1
    model.set_param("a", 4)
    assert at_2(model, "U")[0] == pytest.approx(7.0 * math.exp(-0.2), abs=TOL)


def test_a_parameter_spelled_like_a_dilution_term_keeps_its_own_value():
    """A is a concentration in V, whose size a rate rule grows: V' = 1 from
    V(0) = 1, so V(t) = 1 + t and A, which nothing else changes, is diluted
    to [A](2) = 6 / 3 = 2. The loader names that term ``_dil_A_V``; a
    parameter of that id, 0.1, is R's rate constant, and read the term."""
    model = load(
        document(
            compartments='<compartment id="V" size="1" spatialDimensions="3" constant="false"/>',
            species_=species("A", 6, "V"),
            parameters=parameter("_dil_A_V", 0.1),
            rules=f'<rateRule variable="V">{MATH}<cn>1</cn></math></rateRule>',
            reactions=reaction("R", "S", times("C", "_dil_A_V", "S")),
        )
    )
    s, a = at_2(model, "S", "A")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert a == pytest.approx(2.0, abs=TOL)
    assert model.get_param("_dil_A_V") == 0.1


def test_a_parameter_spelled_like_a_volume_divided_rate_keeps_its_own_value():
    """J takes Q, in a compartment D of size 2, at the constant rate ``four``
    (amount per time), so [Q]' = -4 / 2 and [Q](2) = 5 - 4 = 1. The loader
    names the divided rate ``_vd_J_unified``; a parameter of that id, 0.1, is
    R's rate constant, and read the divided rate, 2."""
    model = load(
        document(
            compartments='<compartment id="D" size="2" spatialDimensions="3" constant="true"/>',
            species_=species("Q", 5, "D"),
            parameters=parameter("_vd_J_unified", 0.1) + parameter("four", 4),
            reactions=reaction("R", "S", times("C", "_vd_J_unified", "S"))
            + reaction("J", "Q", f"{MATH}<ci>four</ci></math>"),
        )
    )
    s, q = at_2(model, "S", "Q")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert q == pytest.approx(1.0, abs=TOL)
    assert model.get_param("_vd_J_unified") == 0.1


def test_a_parameter_spelled_like_a_carrier_is_reported_as_any_other():
    """U starts at the parameter ``_ic_U`` itself, so no carrier is made, and
    d[U](0)/d(_ic_U) = 1 is a row like any parameter's (``u0`` beside it is
    the same model under another id). It was left out, taken for a carrier."""
    for pid in ("_ic_U", "u0"):
        model = load(
            document(
                species_=species("U", 0),
                parameters=parameter(pid, 5),
                assignments=f'<initialAssignment symbol="U">{MATH}<ci>{pid}</ci></math>'
                "</initialAssignment>",
                reactions=reaction("R", "U", times("C", "k", "U"), {"k": 0.1}),
            )
        )
        assert model._sbml_record["made_names"] == {("lp", "R", "k"): "_lp_R_k"}
        assert model.effective_ic_sensitivity()["U"] == {pid: 1.0}
        assert at_2(model, "U")[0] == pytest.approx(5.0 * math.exp(-0.2), abs=TOL)


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        # X = R's rate, 0.1 [S](t): at t = 2, 0.1 * 3 exp(-0.2).
        ("assignmentRule", 0.1 * S_AT_2),
        # X' = R's rate from X(0) = 0: what S lost by t = 2, 3 - 3 exp(-0.2).
        ("rateRule", 3.0 - S_AT_2),
    ],
)
def test_a_rule_that_reads_a_reaction_reads_its_own_local_parameter(rule, expected):
    """A rule that names reaction R reads R's rate, with R's local k = 0.1,
    never the parameter ``_lp_R_k`` = 5 beside it, which would give 50 times
    the rate."""
    model = load(
        document(
            species_='<species id="X" compartment="C" initialConcentration="0" '
            'hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>',
            parameters=parameter("_lp_R_k", 5),
            rules=f'<{rule} variable="X">{MATH}<ci>R</ci></math></{rule}>',
            reactions=R_LOCAL_K,
        )
    )
    s, x = at_2(model, "S", "X")
    assert s == pytest.approx(S_AT_2, abs=TOL)
    assert x == pytest.approx(expected, abs=TOL)


def test_an_initial_value_read_through_another_carrier_reads_the_one_the_load_gave():
    """B(0) = a b and A(0) = 2 B a; B's value reaches A's through B's carrier,
    which a parameter ``_ic_B`` = 100 pushes to ``_ic_B_1``. With a = 3, b = 2:
    B(0) = 6 and A(0) = 2 * 6 * 3 = 36. Read through the parameter it would be
    2 * 100 * 3 = 600."""
    model = load(
        document(
            species_=species("A", 0) + species("B", 0),
            parameters=parameter("a", 1.5) + parameter("b", 2) + parameter("_ic_B", 100),
            assignments=f'<initialAssignment symbol="B">{MATH}<apply><times/><ci>a</ci>'
            "<ci>b</ci></apply></math></initialAssignment>"
            f'<initialAssignment symbol="A">{MATH}<apply><times/><cn>2</cn><ci>B</ci>'
            "<ci>a</ci></apply></math></initialAssignment>",
            reactions=R_LOCAL_K,
        )
    )
    model.set_param("a", 3.0)
    result = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=2)
    a0, b0 = (float(v) for v in result.as_roadrunner(["[A]", "[B]"])[0])
    assert (a0, b0) == (pytest.approx(36.0, abs=TOL), pytest.approx(6.0, abs=TOL))
    assert model.get_param("_ic_B") == 100


RATE_OF = (
    '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">'
    "rateOf</csymbol>"
)


def test_a_local_parameter_frozen_behind_an_initial_value_is_named_as_the_load_gave():
    """p(0) = rateOf(S) = -k [S](0) = -0.3 reads R's local k, which the load
    freezes behind p: k is the one held as ``_lp_R_k_1``, and the parameter
    ``_lp_R_k`` beside it, which p does not read, stays settable."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the frozen parameters are said
        model = bngsim.Model.from_sbml_string(
            document(
                parameters=parameter("p", 0) + parameter("_lp_R_k", 5),
                assignments=f'<initialAssignment symbol="p">{MATH}<apply>{RATE_OF}<ci>S</ci>'
                "</apply></math></initialAssignment>",
                reactions=R_LOCAL_K,
            )
        )
    assert model.get_param("p") == pytest.approx(-0.3, abs=1e-15)
    assert set(model.frozen_params) == {"C", "_lp_R_k_1"}
    model.set_param("_lp_R_k", 1.0)
    with pytest.raises(bngsim.ParameterError, match="_lp_R_k_1"):
        model.set_param("_lp_R_k_1", 1.0)


def test_an_id_that_only_begins_like_a_local_parameters_name_is_not_frozen():
    """p(0) = 3 ``_lp_Q`` = 3 (2 + 0) = 6 reads a parameter an assignment
    rule sets, which nothing freezes. It is the file's own id and no local
    parameter's, whatever its first letters."""
    model = load(
        document(
            parameters=parameter("p", 0) + parameter("_lp_Q", 0, constant=False),
            rules=f'<assignmentRule variable="_lp_Q">{TWO_PLUS_T}</assignmentRule>',
            assignments=f'<initialAssignment symbol="p">{MATH}<apply><times/><cn>3</cn>'
            "<ci>_lp_Q</ci></apply></math></initialAssignment>",
            reactions=R_LOCAL_K,
        )
    )
    assert model.get_param("p") == 6.0
    assert list(model.frozen_params) == []


def test_a_local_parameters_display_name_is_kept_under_the_name_the_load_gave():
    local = R_LOCAL_K.replace('<localParameter id="k"', '<localParameter id="k" name="local rate"')
    model = load(
        document(
            parameters='<parameter id="_lp_R_k" name="global" value="5" constant="true"/>',
            reactions=local,
        )
    )
    assert model._sbml_record["display_names"]["parameters"] == {
        "_lp_R_k": "global",
        "_lp_R_k_1": "local rate",
    }


def test_a_renamed_species_carrier_is_not_reported():
    """A species ``log``, an evaluator's word, is held as ``_ant_log``; its
    initial value a*b is carried by ``_ic_log``, a carrier like any other:
    the row is d/da = b = 2 and d/db = a = 1.5, with no ``_ic_log`` entry."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_sbml_string(
            document(
                species_=species("log", 0),
                parameters=parameter("a", 1.5) + parameter("b", 2),
                assignments=f'<initialAssignment symbol="log">{MATH}<apply><times/>'
                "<ci>a</ci><ci>b</ci></apply></math></initialAssignment>",
                reactions=R_LOCAL_K,
            )
        )
    assert "_ant_log" in model.species_names and "_ic_log" in model.param_names
    assert model.effective_ic_sensitivity()["_ant_log"] == {"a": 2.0, "b": 1.5}


# ─── the names themselves ─────────────────────────────────────────────────────


def test_a_name_is_made_once_per_key_and_never_twice():
    made = _MadeNames({"_lp_R_k", "S"})
    assert made.name("_lp_R_k", "lp", "R", "k") == "_lp_R_k_1"  # the id keeps the name
    assert made.name("_lp_R_k", "lp", "R", "k") == "_lp_R_k_1"  # the same key, the same name
    assert made.name("_lp_R_k", "lp", "other", "key") == "_lp_R_k_2"
    assert made.name("_x", "x") == "_x"
    assert made.fresh("_x") == "_x_1"
    assert made.fresh("_x") == "_x_2"  # a new name at every call
    assert made.suffixed == {
        "_lp_R_k_1": "_lp_R_k",
        "_lp_R_k_2": "_lp_R_k",
        "_x_1": "_x",
        "_x_2": "_x",
    }
    names = list(made.given.values()) + ["_x_1", "_x_2"]
    assert len(names) == len(set(names)) and not set(names) & {"_lp_R_k", "S"}


def test_a_suffixed_name_does_not_take_an_ids_place_either():
    """``_lp_R_k`` and ``_lp_R_k_1`` are both ids of the file: the local
    parameter is ``_lp_R_k_2``."""
    model = load(
        document(
            parameters=parameter("_lp_R_k", 7) + parameter("_lp_R_k_1", 8),
            reactions=R_LOCAL_K,
        )
    )
    assert model._sbml_record["made_names"][("lp", "R", "k")] == "_lp_R_k_2"
    assert [model.get_param(n) for n in ("_lp_R_k", "_lp_R_k_1", "_lp_R_k_2")] == [7, 8, 0.1]
    assert at_2(model, "S")[0] == pytest.approx(S_AT_2, abs=TOL)


def test_a_model_none_of_whose_names_meet_has_them_as_before():
    model = load(document(parameters=parameter("log", 0.1), reactions=R_LOCAL_K))
    record = model._sbml_record
    assert record["made_names"] == {("ant", "log"): "_ant_log", ("lp", "R", "k"): "_lp_R_k"}
    assert record["made_names_suffixed"] == {}
    assert list(model.param_names) == ["C", "_ant_log", "_lp_R_k"]


def test_the_record_names_no_rename_the_model_does_not_hold():
    """R's local parameter is called ``log``, which the model holds as
    ``_lp_R_log``, beside a species ``_ant_log``. Nothing is held under an
    ``_ant_`` name made for ``log``, so the record has none and no suffix."""
    model = load(
        document(
            species_=species("_ant_log", 9),
            reactions=reaction("R", "S", times("C", "log", "S"), {"log": 0.1}),
        )
    )
    assert list(model.param_names) == ["C", "_lp_R_log"]
    assert model._sbml_record["made_names"] == {("lp", "R", "log"): "_lp_R_log"}
    assert model._sbml_record["made_names_suffixed"] == {}
    assert at_2(model, "S", "_ant_log") == pytest.approx([S_AT_2, 9.0], abs=TOL)


def _repository_sbml_files() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    found: list[Path] = []
    for folder in (
        "python/bngsim/examples",
        "parity_checks",
        "benchmarks",
        "harness",
        "tests/data",
    ):
        base = root / folder
        if base.is_dir():
            found += [
                p
                for pattern in ("*.xml", "*.sbml")
                for p in sorted(base.rglob(pattern))
                if "<sbml" in p.read_text("utf-8", "replace")[:6000]
            ]
    return found


def test_no_made_name_of_the_repositorys_models_is_changed():
    """Each SBML model the repository holds loads with every made name as its
    ids spell it: no id of any of them is spelled like a name the loader
    makes, and no two made names meet. So each is named, and runs, as it did
    before a name that is taken got a suffix. (A file the loader refuses, a
    BioNetGen XML among them, makes no names.)"""
    files = _repository_sbml_files()
    if len(files) < 20:
        pytest.skip("the repository's model files are not beside this test")
    loaded = 0
    for path in files:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = bngsim.Model.from_sbml(str(path))
        except bngsim.ModelError:
            continue
        loaded += 1
        assert model._sbml_record["made_names_suffixed"] == {}, path
        functions = list(model.function_names)
        assert len(functions) == len(set(functions)), path
    assert loaded >= 20


# ─── readers outside the load ─────────────────────────────────────────────────


def test_the_event_translation_reads_the_name_the_load_gave(tmp_path):
    """The parameter ``log`` is set to 5 at t = 1 by an event, beside a
    species of the id ``_ant_log``: the model holds ``log`` as ``_ant_log_1``,
    and that is what the translated action sets."""
    from bngsim.convert._events import sbml_events_to_protocol

    text = document(
        species_=species("_ant_log", 9),
        parameters=parameter("log", 0.1, constant=False),
        reactions=reaction("R", "S", times("C", "log", "S")),
        events=f'<event id="e" useValuesFromTriggerTime="true"><trigger initialValue="true" '
        f'persistent="true">{MATH}<apply><geq/>{CLOCK}<cn>1</cn></apply></math></trigger>'
        f'<listOfEventAssignments><eventAssignment variable="log">{MATH}<cn>5</cn></math>'
        "</eventAssignment></listOfEventAssignments></event>",
    )
    path = tmp_path / "m.xml"
    path.write_text(text)
    model = load(text)
    assert model._sbml_record["made_names"][("ant", "log")] == "_ant_log_1"
    # log = 0.1 to t = 1, then 5: [S](2) = 3 exp(-0.1) exp(-5).
    assert at_2(model, "S")[0] == pytest.approx(3.0 * math.exp(-5.1), abs=TOL)
    protocol, lossy = sbml_events_to_protocol(path, model, t_span=(0.0, 2.0), n_points=3)
    assert lossy == []
    changes = [s for s in protocol.steps if type(s).__name__ == "StateChange"]
    assert [(c.target, c.value) for c in changes] == [("_ant_log_1", 5.0)]


def test_the_event_translation_reads_a_renamed_parameter_and_a_value_over_it(tmp_path):
    """``log`` = 0.1 is the model's ``_ant_log_1``, beside a species
    ``_ant_log`` that a rule holds at 2 + t. The value the model holds for
    ``log`` is 0.1, and an event that sets S to 10 log at t = 1 sets it to 1:
    read as the species, 3 at t = 1, it was 30."""
    from bngsim.convert._events import _run_param, sbml_events_to_protocol

    text = document(
        species_=species("_ant_log", 0),
        parameters=parameter("log", 0.1),
        rules=f'<assignmentRule variable="_ant_log">{TWO_PLUS_T}</assignmentRule>',
        reactions=reaction("R", "S", times("C", "log", "S")),
        events='<event id="E" useValuesFromTriggerTime="true"><trigger initialValue="false" '
        f'persistent="true">{MATH}<apply><geq/>{CLOCK}<cn>1</cn></apply></math></trigger>'
        f'<listOfEventAssignments><eventAssignment variable="S">{MATH}<apply><times/><cn>10</cn>'
        "<ci>log</ci></apply></math></eventAssignment></listOfEventAssignments></event>",
    )
    path = tmp_path / "m.xml"
    path.write_text(text)
    model = load(text)
    assert _run_param(model, "log") == 0.1  # with no converter running, too
    protocol, lossy = sbml_events_to_protocol(path, model, t_span=(0.0, 2.0), n_points=3)
    assert lossy == []
    changes = [s for s in protocol.steps if type(s).__name__ == "StateChange"]
    assert [c.target for c in changes] == ["S"]
    assert float(changes[0].value) == pytest.approx(1.0, rel=1e-12)


def test_a_sedml_target_reads_the_name_the_load_gave_a_local_parameter(tmp_path):
    """A SED-ML change of reaction R_f's local ``k`` names the parameter the
    model loaded from the SBML holds it under, ``_lp_R_f_k_1`` here, where R's
    local ``f_k`` has ``_lp_R_f_k``."""
    from bngsim.convert._sedml import _LOCAL_NAMES, _LocalNames, _target_name

    text = document(
        species_=species("Q", 3),
        reactions=reaction("R", "S", times("C", "f_k", "S"), {"f_k": 0.1})
        + reaction("R_f", "Q", times("C", "k", "Q"), {"k": 0.7}),
    )
    path = tmp_path / "m.xml"
    path.write_text(text)
    target = (
        "/sbml:sbml/sbml:model/sbml:listOfReactions/sbml:reaction[@id='{}']/sbml:kineticLaw/"
        "sbml:listOfLocalParameters/sbml:localParameter[@id='{}']/@value"
    )
    model = load(text)
    for sbml in (path, text):
        token = _LOCAL_NAMES.set(_LocalNames(sbml))
        try:
            names = [
                _target_name(target.format(*pair))[1] for pair in (("R", "f_k"), ("R_f", "k"))
            ]
        finally:
            _LOCAL_NAMES.reset(token)
        assert names == ["_lp_R_f_k", "_lp_R_f_k_1"]
        assert [model.get_param(n) for n in names] == [0.1, 0.7]
    # With no SBML to read, the name is the one the ids spell.
    assert _target_name(target.format("R_f", "k"))[1] == "_lp_R_f_k"


LOCAL_TARGET = (
    "/sbml:sbml/sbml:model/sbml:listOfReactions/sbml:reaction[@id='{}']/sbml:kineticLaw/"
    "sbml:listOfLocalParameters/sbml:localParameter[@id='{}']/@value"
)
SBML_NS = "http://www.sbml.org/sbml/level3/version2/core"


def _sedml(reaction_id: str, local_id: str, value: float, observed: str) -> str:
    """One task on ``model.xml`` to t = 1, with one change of a local parameter."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<sedML xmlns="http://sed-ml.org/sed-ml/level1/version3" xmlns:sbml="{SBML_NS}" '
        'level="1" version="3"><listOfSimulations><uniformTimeCourse id="s" initialTime="0" '
        'outputStartTime="0" outputEndTime="1" numberOfPoints="10">'
        '<algorithm kisaoID="KISAO:0000019"/></uniformTimeCourse></listOfSimulations>'
        '<listOfModels><model id="m" language="urn:sedml:language:sbml" source="model.xml">'
        f'<listOfChanges><changeAttribute target="{LOCAL_TARGET.format(reaction_id, local_id)}" '
        f'newValue="{value}"/></listOfChanges></model></listOfModels><listOfTasks>'
        '<task id="t" modelReference="m" simulationReference="s"/></listOfTasks>'
        '<listOfDataGenerators><dataGenerator id="g"><listOfVariables><variable id="v" '
        'taskReference="t" target="/sbml:sbml/sbml:model/sbml:listOfSpecies/'
        f"sbml:species[@id='{observed}']\"/></listOfVariables>"
        f"{MATH}<ci>v</ci></math></dataGenerator></listOfDataGenerators></sedML>"
    )


def test_a_sedml_change_of_a_local_parameter_sets_it_in_the_run():
    """Beside a global ``_lp_R_k`` = 7 that nothing reads, a SED-ML change
    sets R's local k to 2: [S](1) = 3 exp(-2). Set on the global, k stayed
    0.1 and [S](1) was 3 exp(-0.1)."""
    from bngsim.convert import read_sedml_protocol

    text = document(parameters=parameter("_lp_R_k", 7), reactions=R_LOCAL_K)
    spec = read_sedml_protocol(_sedml("R", "k", 2, "S"), sbml=text)
    (run,) = bngsim.run_protocol(load(text), spec, rtol=1e-10, atol=1e-12)
    s_end = float(run.result.species[-1, run.result.species_names.index("S")])
    assert s_end == pytest.approx(3.0 * math.exp(-2.0), abs=TOL)


def test_read_sedml_names_a_local_parameter_from_the_model_file_beside_it(tmp_path):
    """``read_sedml`` is given no SBML; the document names its model's file.
    Read from a file beside the document, R's local k is ``_lp_R_k_1`` here.
    With no file to read (the document as text, a missing file, a file that
    is no UTF-8 text) the name is the one the ids spell, and nothing is
    raised."""
    from bngsim.convert import read_sedml

    sedml = tmp_path / "run.sedml"
    sedml.write_text(_sedml("R", "k", 2, "S"))
    assert read_sedml(sedml).params == {"_lp_R_k": 2.0}  # no model.xml yet
    text = document(parameters=parameter("_lp_R_k", 7), reactions=R_LOCAL_K)
    (tmp_path / "model.xml").write_text(text)
    assert read_sedml(sedml).params == {"_lp_R_k_1": 2.0}
    assert read_sedml(str(sedml)).params == {"_lp_R_k_1": 2.0}
    assert read_sedml(sedml.read_text()).params == {"_lp_R_k": 2.0}  # the text names no folder
    (tmp_path / "model.xml").write_bytes(
        text.replace("UTF-8", "ISO-8859-1").encode() + b"<!--\xe9-->"
    )
    # Valid ISO-8859-1, so read in the encoding it declares (issue #1881); a
    # file that is not text in its encoding leaves the ids' spelling.
    assert read_sedml(sedml).params == {"_lp_R_k_1": 2.0}
    (tmp_path / "model.xml").write_bytes(text.encode() + b"<!--\xe9-->")
    assert read_sedml(sedml).params == {"_lp_R_k": 2.0}


@pytest.mark.parametrize("source", ["m" * 300 + ".xml", "https://example.org/get?" + "q=1;" * 300])
def test_read_sedml_takes_a_model_source_no_file_can_have(source):
    """A source longer than a file name can be (a long URL) names no file to
    read the local names from: the change keeps the name the ids spell, and
    the source is the spec's as written. Probing it for a file raised
    OSError (File name too long)."""
    from bngsim.convert import read_sedml

    sedml = _sedml("R", "k", 2, "S").replace('source="model.xml"', f'source="{source}"')
    spec = read_sedml(sedml)
    assert spec.params == {"_lp_R_k": 2.0}
    assert spec.model_source == source


def test_a_description_writes_each_law_in_the_names_the_load_gave():
    text = document(
        species_=species("Q", 3),
        reactions=reaction("R", "S", times("C", "f_k", "S"), {"f_k": 0.1})
        + reaction("R_f", "Q", times("C", "k", "Q"), {"k": 0.7}),
    )
    model = load(text)
    from bngsim._sbml_loader import sbml_rates_in_model_names

    record = model._sbml_record
    assert sbml_rates_in_model_names(record["reactions"], record["renamed"]) == [
        "C * _lp_R_f_k * S",
        "C * _lp_R_f_k_1 * Q",
    ]
    assert np.isfinite(at_2(model, "S", "Q")).all()


def test_a_description_of_a_law_whose_local_is_a_parser_word_names_it_as_the_load_gave():
    """A local spelled like a word of the L3 parser (``pi``) is written from
    the law in model scope, with the local renamed to the name it is held
    under: ``_lp_R_pi_1``, beside the parameter ``_lp_R_pi`` = 5. R runs at
    its own pi = 0.1: [S](2) = 3 exp(-0.2)."""
    from bngsim._sbml_loader import sbml_rates_in_model_names

    model = load(
        document(
            parameters=parameter("_lp_R_pi", 5),
            reactions=reaction("R", "S", times("C", "pi", "S"), {"pi": 0.1}),
        )
    )
    record = model._sbml_record
    assert sbml_rates_in_model_names(record["reactions"], record["renamed"]) == [
        "C * _lp_R_pi_1 * S"
    ]
    assert at_2(model, "S")[0] == pytest.approx(S_AT_2, abs=TOL)


def _timed_event(eid: str, at: float, variable: str, value: float) -> str:
    id_ = f'id="{eid}" ' if eid else ""
    return (
        f'<event {id_}useValuesFromTriggerTime="true"><trigger initialValue="true" '
        f'persistent="true">{MATH}<apply><geq/>{CLOCK}<cn>{at}</cn></apply></math></trigger>'
        f'<listOfEventAssignments><eventAssignment variable="{variable}">{MATH}<cn>{value}</cn>'
        "</math></eventAssignment></listOfEventAssignments></event>"
    )


def test_an_event_with_no_id_is_not_named_like_one_that_has_it(tmp_path):
    """The loader names an event with no id ``_event_<its place>``. Here the
    first event has the id ``_event_1`` and the second, at place 1, has none:
    p is set to 5 at t = 1 by the first and q to 7 at t = 1.5 by the second,
    and the translation gives each its own change."""
    from bngsim.convert._events import sbml_events_to_protocol

    text = document(
        parameters=parameter("p", 0, constant=False) + parameter("q", 0, constant=False),
        reactions=R_LOCAL_K,
        events=_timed_event("_event_1", 1, "p", 5) + _timed_event("", 1.5, "q", 7),
    )
    path = tmp_path / "m.xml"
    path.write_text(text)
    model = load(text)
    assert [e["id"] for e in model._core.events_as_written()] == ["_event_1", "_event_1_1"]
    protocol, lossy = sbml_events_to_protocol(path, model, t_span=(0.0, 2.0), n_points=3)
    assert lossy == []
    changes = [s for s in protocol.steps if type(s).__name__ == "StateChange"]
    assert [(c.target, c.value) for c in changes] == [("p", 5.0), ("q", 7.0)]


def test_the_check_of_a_settable_parameter_reads_the_name_the_load_gave():
    """Beside a global ``_lp_R_k``, R's local k is ``_lp_R_k_1``: the global
    can be set by its id in another engine, and the local cannot."""
    from bngsim import _check

    text = document(parameters=parameter("_lp_R_k", 7), reactions=R_LOCAL_K)
    sbml_model = libsbml.readSBMLFromString(text).getModel()
    assert _check._not_settable(sbml_model, "_lp_R_k") is None
    assert _check._not_settable(sbml_model, "_lp_R_k_1") == "it is reaction R's local parameter k"


def test_another_engines_name_for_a_local_parameter_is_read_from_its_ids():
    """AMICI names R's local k ``R_k`` and a global by its id. bngsim's names
    map to those by what each is the name of: ``_lp_R_k_1`` is the local, and
    ``_lp_R_k`` here is the file's own global, not a local to strip."""
    from bngsim._check_amici import bngsim_ids

    text = document(parameters=parameter("_lp_R_k", 7), reactions=R_LOCAL_K)
    names = sbml_local_param_names(libsbml.readSBMLFromString(text).getModel())
    assert names == {("R", "k"): "_lp_R_k_1"}
    ids = {"C", "S", "R", "_lp_R_k"}
    assert bngsim_ids(["_lp_R_k_1", "_lp_R_k", "C"], names, ids) == ["R_k", "_lp_R_k", "C"]
    # A comp model's submodel local (``_lp_sub__R_k`` once flattened) is no
    # local of the file as written and no id of it: still a local's name.
    assert bngsim_ids(["_lp_sub__R_k"], names, ids) == ["sub__R_k"]
    # With no names given, the prefix alone says what is a local parameter.
    assert bngsim_ids(["_lp_R_k", "C"]) == ["R_k", "C"]
