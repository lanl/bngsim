"""A rule species in a hand-written network: the renamed kind, and the species
a reaction lists as a reactant.

No Antimony and no BNG2.pl: each model is a ``.net`` written here.

The BNGL writer names a rule species' molecule ``__ar_<rule>``, and BNG2.pl's
network then holds it as ``$__ar_S()`` beside a function or a group ``S``. A
new value for it is refused as for any rule species.

A fixed species that shares its name with a function or a group and that a
reaction lists as a reactant is another matter: that reaction's rate is taken
times the species' slot, so a write does move the run, and it is taken. No SBML
model loads to that shape; a hand-written network can have it.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest
from bngsim import ModelError

MARKED_FUNCTION = """\
begin parameters
    1 k 1
end parameters
begin species
    1 A() 100
    2 $__ar_S() 1
end species
begin functions
    1 S() k
    2 r() 0.5*S
end functions
begin reactions
    1 1 0 r
end reactions
"""

MARKED_GROUP = """\
begin parameters
    1 kf 0.5
end parameters
begin species
    1 A() 100
    2 B() 1
    3 $__ar_S() 101
end species
begin functions
    1 r() 0.005*S
end functions
begin reactions
    1 1 2 r
end reactions
begin groups
    1 S 1,2
end groups
"""

FUNCTION_REACTANT = """\
begin parameters
    1 k 1
    2 kf 0.5
end parameters
begin species
    1 A 100
    2 $S 1
end species
begin functions
    1 S() k
end functions
begin reactions
    1 1,2 2 kf
end reactions
"""

GROUP_REACTANT = """\
begin parameters
    1 kf 0.5
end parameters
begin species
    1 A 100
    2 B 1
    3 $S 1
end species
begin reactions
    1 1,3 3 kf
end reactions
begin groups
    1 S 1,2
end groups
"""


def _load(tmp_path, text):
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _a_at_one(model, method="ode"):
    kw = {"seed": 2} if method != "ode" else {}
    r = bngsim.Simulator(model, method=method).run(t_span=(0, 1), n_points=3, **kw)
    return float(r.species[-1][0])


@pytest.mark.parametrize("text", [MARKED_FUNCTION, MARKED_GROUP], ids=["function", "group"])
@pytest.mark.parametrize("spelling", ["__ar_S()", "$__ar_S()"])
def test_a_renamed_rule_species_is_refused(tmp_path, text, spelling):
    model = _load(tmp_path, text)
    name = next(n for n in model.species_names if "__ar_S" in n)
    assert name in model._ar_report_map
    assert not model._core.species_is_reactant(name)
    before = model.get_state().copy()
    with pytest.raises(ModelError) as raised:
        model.set_concentration(spelling, 55.0)
    assert raised.value.code == "species.rule_defined"
    assert raised.value.details == {"species": name}
    assert np.array_equal(model.get_state(), before)
    model.set_concentration(spelling, model.get_concentration(name))  # the value it holds


@pytest.mark.parametrize("text", [MARKED_FUNCTION, MARKED_GROUP], ids=["function", "group"])
@pytest.mark.parametrize("method", ["ode", "ssa"])
def test_a_renamed_rule_species_runs_and_is_still_refused(tmp_path, text, method):
    model = _load(tmp_path, text)
    name = next(n for n in model.species_names if "__ar_S" in n)
    assert _a_at_one(model, method) < 100.0
    with pytest.raises(ModelError):
        model.set_concentration(name, model.get_concentration(name) + 1.0)


@pytest.mark.parametrize("text", [FUNCTION_REACTANT, GROUP_REACTANT], ids=["function", "group"])
def test_a_reactant_that_shares_a_rules_name_is_written_and_moves_the_run(tmp_path, text):
    """``A + S -> S`` at kf: with S at 1, A(1) = 100 exp(-0.5); with S set to
    0 the reaction stops. The write is what the run reads, so it is taken."""
    model = _load(tmp_path, text)
    assert "S" in model._ar_report_map
    assert model._core.species_is_reactant("S")
    assert _a_at_one(model) == pytest.approx(100.0 * np.exp(-0.5), rel=1e-6)

    model = _load(tmp_path, text)
    model.set_concentration("S", 0.0)
    assert model.get_concentration("S") == 0.0
    assert _a_at_one(model) == 100.0


def test_add_concentration_follows_the_same_line(tmp_path):
    model = _load(tmp_path, FUNCTION_REACTANT)
    model.add_concentration("S", 2.0)
    assert model.get_concentration("S") == 3.0
    marked = _load(tmp_path, MARKED_FUNCTION)
    name = next(n for n in marked.species_names if "__ar_S" in n)
    with pytest.raises(ModelError):
        marked.add_concentration(name, 2.0)


def test_species_is_reactant_of_an_unknown_name_is_a_key_error(tmp_path):
    with pytest.raises(KeyError):
        _load(tmp_path, FUNCTION_REACTANT)._core.species_is_reactant("nope")


PRODUCT_ONLY = FUNCTION_REACTANT.replace("    1 1,2 2 kf\n", "    1 1 2 kf\n")


def test_a_product_is_not_a_reactant(tmp_path):
    """``A -> S``: no rate reads S's slot, so the write is refused."""
    model = _load(tmp_path, PRODUCT_ONLY)
    assert not model._core.species_is_reactant("S")
    with pytest.raises(ModelError) as raised:
        model.set_concentration("S", 0.0)
    assert raised.value.code == "species.rule_defined"


@pytest.mark.parametrize("text", [FUNCTION_REACTANT, GROUP_REACTANT], ids=["function", "group"])
def test_the_accepted_write_moves_an_ssa_run_too(tmp_path, text):
    model = _load(tmp_path, text)
    model.set_concentration("S", 0.0)
    assert _a_at_one(model, "ssa") == 100.0


# An SBML reaction's rate is its kinetic law alone; its reactant list is
# stoichiometry. A rule species with boundaryCondition="false" stays in that
# list (libSBML calls the file invalid, error 20610; from_sbml reads it), and a
# write to it moves nothing, so it is refused like any other.
_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="m">
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialConcentration="100" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
      <species id="S" compartment="c" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="S"><math xmlns="http://www.w3.org/1998/Math/MathML">RULE</math></assignmentRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="R" reversible="false" fast="false">
        <listOfReactants>
          <speciesReference species="S" stoichiometry="1" constant="true"/>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="B" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k</ci><ci>S</ci><ci>A</ci></apply>
        </math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
_SBML_RULES = {
    "function": '<apply><plus/><cn>1</cn><csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol></apply>',
    "linear": "<apply><times/><cn>2</cn><ci>A</ci></apply>",
}


@pytest.mark.parametrize("kind", sorted(_SBML_RULES))
def test_an_sbml_rule_species_left_in_a_reactant_list_is_refused(kind):
    pytest.importorskip("libsbml")
    model = bngsim.Model.from_sbml_string(_SBML.replace("RULE", _SBML_RULES[kind]))
    assert "S" in model._ar_report_map
    assert not model._core.species_is_reactant("S")
    before = model.get_state().copy()
    with pytest.raises(ModelError) as raised:
        model.set_concentration("S", 10.5)
    assert raised.value.code == "species.rule_defined"
    assert np.array_equal(model.get_state(), before)
