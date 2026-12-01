"""A reaction with a non-integer stoichiometry registers its divided rate function once.

The SBML loader gives such a reaction one Functional reaction per species it changes,
each reading the law divided by that species' compartment, ``_vd_<rid>_<comp>``. It
registered that function once per species, and the builder keeps every registration,
so the name was listed (and evaluated) once per species: in ``Model.function_names``,
in a result's expressions and in the ``.net`` that ``sbml_to_net`` writes.
"""

from __future__ import annotations

import collections
import warnings

import bngsim
import pytest
from bngsim.convert import sbml_to_net

M = '<math xmlns="http://www.w3.org/1998/Math/MathML">'


def _species(sid: str, comp: str, value: float, *, amount: bool = False) -> str:
    hosu = "true" if amount else "false"
    init = f'initialAmount="{value}"' if amount else f'initialConcentration="{value}"'
    return (
        f'<species id="{sid}" compartment="{comp}" {init} hasOnlySubstanceUnits="{hosu}" '
        'boundaryCondition="false" constant="false"/>'
    )


def _ref(sid: str, stoichiometry: float) -> str:
    return f'<speciesReference species="{sid}" stoichiometry="{stoichiometry}" constant="true"/>'


def _sbml(
    compartments: str, species: str, reactants: str, products: str, law: str, rules: str = ""
) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfCompartments>{compartments}</listOfCompartments>
<listOfSpecies>{species}</listOfSpecies>
<listOfParameters><parameter id="k" value="0.1" constant="true"/></listOfParameters>
<listOfRules>{rules}</listOfRules>
<listOfReactions><reaction id="R" reversible="false">
<listOfReactants>{reactants}</listOfReactants>
<listOfProducts>{products}</listOfProducts>
<kineticLaw>{M}{law}</math></kineticLaw>
</reaction></listOfReactions></model></sbml>"""


def _compartment(cid: str, size: float, *, constant: bool = True) -> str:
    fixed = str(constant).lower()
    return f'<compartment id="{cid}" size="{size}" spatialDimensions="3" constant="{fixed}"/>'


def _issue_model(s: float) -> str:
    """The issue's model: s A + B -> C in V of size 2, law k*A*B*V."""
    return _sbml(
        _compartment("V", 2),
        _species("A", "V", 3) + _species("B", "V", 2) + _species("C", "V", 0),
        _ref("A", s) + _ref("B", 1),
        _ref("C", 1),
        "<apply><times/><ci>k</ci><ci>A</ci><ci>B</ci><ci>V</ci></apply>",
    )


def _load(text: str) -> bngsim.Model:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_sbml_string(text)


def _copies(names) -> dict[str, int]:
    return {n: c for n, c in collections.Counter(names).items() if c > 1}


def _rows(model: bngsim.Model) -> dict[str, tuple[str, float]]:
    """Each species R changes: the function its row reads, and its factor."""
    names = list(model.species_names)
    rows = {}
    for r in model._core.codegen_data()["reactions"]:
        if r["function_name"].startswith(("_vd_R_", "_vds_R_")):
            (product,) = r["products"]
            rows[names[product]] = (r["function_name"], r["stat_factor"])
    return rows


def test_the_divided_function_is_listed_once_and_the_run_is_unchanged():
    model = _load(_issue_model(0.5))
    assert list(model.function_names) == ["R", "_vd_R_V"]

    res = bngsim.Simulator(model, method="ode").run(
        t_span=(0, 5), n_points=3, rtol=1e-10, atol=1e-12
    )
    assert list(res.expression_names) == ["R", "_vd_R_V"]
    # libRoadRunner 2.9.2 on the same document (the issue's numbers).
    end = res.as_roadrunner(["[A]", "[B]", "[C]"])[-1]
    assert [float(v) for v in end] == pytest.approx([2.279531, 0.559062, 1.440938], abs=1e-6)
    # The function is the law over V: R / 2 at every row.
    ex = res.expressions
    assert list(ex[:, 1]) == pytest.approx(list(ex[:, 0] / 2.0), rel=1e-15)


def test_an_integer_stoichiometry_makes_no_divided_function():
    # The control: s = 1 takes the unified path, as before.
    assert list(_load(_issue_model(1)).function_names) == []


def test_the_net_has_one_line_for_the_divided_function(tmp_path):
    path = tmp_path / "m.xml"
    path.write_text(_issue_model(0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = sbml_to_net(path, validate=None).net_text
    block = text.split("begin functions", 1)[1].split("end functions", 1)[0]
    defined = [line.split()[1] for line in block.splitlines() if line.strip()]
    assert defined.count("_vd_R_V()") == 1, text


def test_species_in_two_compartments_keep_one_function_each():
    # 0.5 A + B -> C with A and C in V1 (size 2) and B in V2 (size 5): one function
    # per compartment, each once, each over its own compartment.
    model = _load(
        _sbml(
            _compartment("V1", 2) + _compartment("V2", 5),
            _species("A", "V1", 3) + _species("B", "V2", 2) + _species("C", "V1", 0),
            _ref("A", 0.5) + _ref("B", 1),
            _ref("C", 1),
            "<apply><times/><ci>k</ci><ci>A</ci><ci>B</ci></apply>",
        )
    )
    names = list(model.function_names)
    assert _copies(names) == {}
    assert sorted(n for n in names if n.startswith("_vd")) == ["_vd_R_V1", "_vd_R_V2"]
    # Each species' row reads its own compartment's function.
    assert _rows(model) == {
        "A": ("_vd_R_V1", -0.5),
        "B": ("_vd_R_V2", -1.0),
        "C": ("_vd_R_V1", 1.0),
    }

    res = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=2)
    ex = dict(zip(res.expression_names, res.expressions[-1], strict=True))
    assert ex["_vd_R_V1"] == pytest.approx(ex["R"] / 2.0, rel=1e-15)
    assert ex["_vd_R_V2"] == pytest.approx(ex["R"] / 5.0, rel=1e-15)


def test_a_concentration_and_an_amount_in_a_growing_compartment_keep_both_divisors():
    # In a compartment a rate rule grows, a concentration species is divided by the
    # live V and an amount-valued one by V at load: two functions, each once.
    model = _load(
        _sbml(
            _compartment("V", 2, constant=False),
            _species("A", "V", 3) + _species("B", "V", 2) + _species("D", "V", 1, amount=True),
            _ref("A", 0.5) + _ref("B", 1),
            _ref("D", 1),
            "<apply><times/><ci>k</ci><ci>A</ci><ci>B</ci></apply>",
            rules=f'<rateRule variable="V">{M}<cn>0.1</cn></math></rateRule>',
        )
    )
    names = list(model.function_names)
    assert _copies(names) == {}
    assert sorted(n for n in names if n.startswith("_vd")) == ["_vd_R_V", "_vds_R_V"]
    # The concentrations read the live V, the amount V at load.
    assert _rows(model) == {
        "A": ("_vd_R_V", -0.5),
        "B": ("_vd_R_V", -1.0),
        "D": ("_vds_R_V", 1.0),
    }
