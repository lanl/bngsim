"""A steady-state mask that keeps an assignment-rule target (issue #2034).

A rule's target is loaded as a slot that never moves (#247), so kept alone it
tested nothing. With ``M' = k0 - k1 M`` (to 1), ``Z := 2 M`` and a fast
``W' = kw (1 - W)`` (to 1), the mask that kept only Z came back converged after
one step at Z = 3e-11 for 2, and the one that kept Z and W came back converged
at Z = 0.0705, the moment W came to rest. A kept rule target is now held at
rest by the species its rule reads, which are kept in its place: keeping Z is
the solve that keeps M.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

NS = 'xmlns="http://www.w3.org/1998/Math/MathML"'
RATE_OF = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol>'


def _reaction(rid, species, product, law):
    side = "listOfProducts" if product else "listOfReactants"
    return (
        f'<reaction id="{rid}" reversible="false"><{side}>'
        f'<speciesReference species="{species}" stoichiometry="1" constant="true"/></{side}>'
        f"<kineticLaw><math {NS}>{law}</math></kineticLaw></reaction>"
    )


def _sbml(rules: dict[str, str]) -> str:
    """M' = k0 - k1 M from 0 (M = 1 at rest, by t = 1,600 to tol), W' = kw (1 - W)
    from 0 (W = 1, by t = 0.25), and each of `rules` an assignment rule."""
    species = ["M", "W", *rules]
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="m">
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   {
        "".join(
            f'<species id="{s}" compartment="c" initialConcentration="0" '
            'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
            for s in species
        )
    }
  </listOfSpecies>
  <listOfParameters>
   <parameter id="k0" value="0.01" constant="true"/>
   <parameter id="k1" value="0.01" constant="true"/>
   <parameter id="kw" value="100" constant="true"/>
  </listOfParameters>
  <listOfRules>
   {
        "".join(
            f'<assignmentRule variable="{t}"><math {NS}>{m}</math></assignmentRule>'
            for t, m in rules.items()
        )
    }
  </listOfRules>
  <listOfReactions>
   {_reaction("R1", "M", True, "<ci>k0</ci>")}
   {_reaction("R2", "M", False, "<apply><times/><ci>k1</ci><ci>M</ci></apply>")}
   {_reaction("R3", "W", True, "<ci>kw</ci>")}
   {_reaction("R4", "W", False, "<apply><times/><ci>kw</ci><ci>W</ci></apply>")}
  </listOfReactions>
 </model>
</sbml>
"""


TWO_M = "<apply><times/><cn>2</cn><ci>M</ci></apply>"
TWO_M_SQUARED = "<apply><times/><cn>2</cn><ci>M</ci><ci>M</ci></apply>"
# The issue's two rules: Z := 2 M is carried as an observable, Z := 2 M^2 as
# a function.
RULES = [
    pytest.param(TWO_M, "observable", id="2M"),
    pytest.param(TWO_M_SQUARED, "expression", id="2M^2"),
]
CALLS = [
    pytest.param(dict(method="integration", criterion="residual"), id="integration-residual"),
    pytest.param(dict(method="integration"), id="integration-scaled"),
    pytest.param(dict(method="newton", criterion="residual"), id="newton-residual"),
    pytest.param(dict(method="newton"), id="newton-scaled"),
]


def _model(rules):
    return bngsim.Model.from_sbml_string(_sbml(rules))


def _solve(model, keep, **kwargs):
    names = list(model.species_names)
    mask = [n in keep for n in names]
    return bngsim.Simulator(model, method="ode").steady_state(mask=mask, **kwargs)


@pytest.mark.parametrize(("rule", "kind"), RULES)
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize(
    ("keep", "in_its_place"), [(("Z",), ("M",)), (("Z", "W"), ("M", "W"))], ids=["Z", "Z,W"]
)
def test_a_kept_rule_target_is_held_by_what_its_rule_reads(rule, kind, call, keep, in_its_place):
    """The issue's rows: keeping Z is the solve that keeps M, at the steady
    state, where it came back converged at Z = 3e-11 (Z kept) or 0.0705 (Z and
    W kept)."""
    model = _model({"Z": rule})
    assert model._ar_report_map["Z"][0] == kind
    ss = _solve(model, keep, **call)
    assert ss.converged
    np.testing.assert_allclose([ss["M"], ss["Z"], ss["W"]], [1.0, 2.0, 1.0], rtol=1e-5)
    as_read = _solve(_model({"Z": rule}), in_its_place, **call)
    assert ss.n_steps == as_read.n_steps
    np.testing.assert_allclose(ss.concentrations, as_read.concentrations, rtol=1e-12)
    assert list(ss.excluded_species) == list(as_read.excluded_species)


def test_the_target_itself_stays_out_of_the_solve():
    """The rule target's slot is still left out (#247): with Z kept, M is
    tested in its place and Z and W are not."""
    model = _model({"Z": TWO_M})
    names = list(model.species_names)
    ss = _solve(model, ("Z",))
    assert sorted(ss.excluded_species) == sorted([names.index("Z"), names.index("W")])
    assert ss.n_residual_species == 1


def test_a_rule_that_reads_another_rule_target_is_read_through():
    """Y := Z + 1 with Z := 2 M: keeping Y keeps M, through Z."""
    model = _model({"Z": TWO_M, "Y": "<apply><plus/><ci>Z</ci><cn>1</cn></apply>"})
    ss = _solve(model, ("Y", "W"))
    assert ss.converged
    np.testing.assert_allclose([ss["M"], ss["Z"], ss["Y"]], [1.0, 2.0, 3.0], rtol=1e-5)
    names = list(model.species_names)
    assert names.index("M") not in list(ss.excluded_species)


CHAIN_NET = """\
begin parameters
    1 k0 0.01
    2 k1 0.01
    3 kw 100
end parameters
begin species
    1 M() 0
    2 W() 0
    3 $Z 0
    4 $Y 0
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 0 2 kw
    4 2 0 kw
end reactions
begin groups
    1 Z 2*1
    2 Y 3
end groups
"""


def test_a_rule_observable_that_sums_another_rule_target_is_read_through(tmp_path):
    """A .net's rule targets are the fixed species named as an observable
    (#515): Z := 2 M, and Y the sum of Z's slot. Keeping Y keeps M, through Z;
    the SBML loader writes such a chain as a function, which the core reads
    through itself."""
    path = tmp_path / "chain.net"
    path.write_text(CHAIN_NET, encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    assert model._ar_report_map["Y"][0] == "observable"
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[n in ("Y", "W()") for n in names]
    )
    assert ss.converged
    assert names.index("M()") not in list(ss.excluded_species)
    np.testing.assert_allclose([ss["M()"], ss["Z"]], [1.0, 2.0], rtol=1e-5)


def test_a_rule_that_reads_a_rate_keeps_the_species_whose_rate_it_reads():
    """D := rateOf(M) reads M only through its rate: keeping D keeps M, and D
    comes to 0 at rest with M at 1."""
    model = _model({"D": f"<apply>{RATE_OF}<ci>M</ci></apply>"})
    names = list(model.species_names)
    assert model._core.function_species_reads[model._ar_report_map["D"][1]] == [names.index("M")]
    ss = _solve(model, ("D", "W"))
    assert ss.converged
    assert names.index("M") not in list(ss.excluded_species)
    np.testing.assert_allclose(ss["M"], 1.0, rtol=1e-5)
    assert abs(ss["D"]) < 1e-6


@pytest.mark.filterwarnings("ignore::bngsim.ConversionWarning")
def test_the_net_route_keeps_the_same_reads(tmp_path):
    """The model written out as a .net reads its rule targets back through the
    same map (#515) and the same pattern build, so the mask reads them alike."""
    from bngsim.convert import sbml_to_net

    src = tmp_path / "m.xml"
    src.write_text(_sbml({"Z": TWO_M_SQUARED}), encoding="utf-8")
    path = tmp_path / "m.net"
    sbml_to_net(src, path, validate=None)
    net = bngsim.Model.from_net(str(path))
    assert "Z" in net._ar_report_map
    ss = _solve(net, ("Z", "W"))
    assert ss.converged
    np.testing.assert_allclose([ss["M"], ss["Z"], ss["W"]], [1.0, 2.0, 1.0], rtol=1e-5)


@pytest.mark.parametrize(
    "call",
    [dict(), dict(method="newton", newton_burst=False)],
    ids=["integration", "newton-burst-free"],
)
def test_the_batch_route_reads_the_mask_alike(call):
    """steady_state_batch reads the mask as steady_state does, also burst-free,
    where it drops every $-fixed species, rule targets among them, from the
    mask before the solve."""
    model = _model({"Z": TWO_M})
    names = list(model.species_names)
    sim = bngsim.Simulator(model, method="ode")
    results = sim.steady_state_batch(
        [{"k0": 0.01}, {"k0": 0.02}], mask=[n in ("Z", "W") for n in names], **call
    )
    assert [r.converged for r in results] == [True, True]
    np.testing.assert_allclose([r["Z"] for r in results], [2.0, 4.0], rtol=1e-5)


@pytest.mark.parametrize(
    ("keep", "in_its_place"), [(("Z", "W"), ("M", "W")), (("Z",), ("M",))], ids=["Z,W", "Z"]
)
def test_the_multistart_route_reads_the_mask_alike(keep, in_its_place):
    """steady_states holds the species the mask leaves out at their start. With
    Z kept, M was held at 0, and every start came back at M = Z = 0 (Z and W
    kept), or was refused (Z alone). It now moves M as it does with M kept."""
    found = []
    for k in (keep, in_its_place):
        model = _model({"Z": TWO_M})
        names = list(model.species_names)
        roots = bngsim.Simulator(model, method="ode").steady_states(
            n_starts=5, seed=1, mask=[n in k for n in names]
        )
        found.append(np.asarray(roots.states))
    np.testing.assert_allclose(found[0], found[1], rtol=1e-9)
    names = list(_model({"Z": TWO_M}).species_names)
    np.testing.assert_allclose(
        found[0][0][[names.index("M"), names.index("Z")]], [1.0, 2.0], rtol=1e-6
    )


def _sink_model():
    """M and W as above, an accumulator A' = k0 M (made, never consumed: a pure
    sink, #74), and T := A + M."""
    text = (
        _sbml({"T": "<apply><plus/><ci>A</ci><ci>M</ci></apply>"})
        .replace(
            '<species id="W"',
            '<species id="A" compartment="c" initialConcentration="0" '
            'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
            '<species id="W"',
        )
        .replace(
            "</listOfReactions>",
            _reaction("R5", "A", True, "<apply><times/><ci>k0</ci><ci>M</ci></apply>")
            + "</listOfReactions>",
        )
    )
    return bngsim.Model.from_sbml_string(text)


def test_the_pure_sink_mask_is_the_solve_it_was():
    """mask=~model.is_pure_sink(), #74's remedy, keeps every rule target, here
    T, whose rule reads the accumulator A. A has no steady value to wait for,
    so it is not added: the solve leaves out A and T, as before."""
    model = _sink_model()
    names = list(model.species_names)
    assert bool(model.is_pure_sink()[names.index("A")])
    ss = bngsim.Simulator(model, method="ode").steady_state(mask=~model.is_pure_sink())
    assert ss.converged
    assert sorted(ss.excluded_species) == sorted([names.index("A"), names.index("T")])
    np.testing.assert_allclose(ss["M"], 1.0, rtol=1e-5)


def test_a_kept_rule_target_adds_what_it_reads_but_a_pure_sink():
    """T kept alone: M is kept in its place, A is not."""
    model = _sink_model()
    names = list(model.species_names)
    ss = _solve(model, ("T",))
    assert ss.converged
    assert names.index("M") not in list(ss.excluded_species)
    assert names.index("A") in list(ss.excluded_species)
    np.testing.assert_allclose(ss["M"], 1.0, rtol=1e-5)


def test_a_fixed_species_a_rule_reads_is_not_added():
    """Z := M + C with C boundary (fixed): C has no rate, so keeping Z keeps M
    alone, and C does not add a zero to the residual's average."""
    text = _sbml({"Z": "<apply><plus/><ci>M</ci><ci>C</ci></apply>"}).replace(
        '<species id="W"',
        '<species id="C" compartment="c" initialConcentration="3" '
        'hasOnlySubstanceUnits="false" boundaryCondition="true" constant="true"/>'
        '<species id="W"',
    )
    model = bngsim.Model.from_sbml_string(text)
    names = list(model.species_names)
    ss = _solve(model, ("Z",))
    assert ss.converged
    assert ss.n_residual_species == 1
    assert names.index("M") not in list(ss.excluded_species)
    np.testing.assert_allclose(ss["Z"], 4.0, rtol=1e-5)


def test_the_core_reports_what_each_function_reads():
    """function_species_reads: the species of the observables a function names,
    and of the functions it names, as the Jacobian's pattern reads them."""
    model = _model({"Z": TWO_M_SQUARED})
    names = list(model.species_names)
    reads = model._core.function_species_reads
    assert reads["Z"] == [names.index("M")]


@pytest.mark.parametrize("keep", [None, ("M",), ("M", "W")], ids=["no-mask", "M", "M,W"])
def test_a_mask_that_keeps_no_rule_target_is_as_before(keep):
    """Controls: no mask, or a mask that keeps no rule target, is the solve it
    was: Z left out, and nothing added."""
    model = _model({"Z": TWO_M})
    names = list(model.species_names)
    if keep is None:
        ss = bngsim.Simulator(model, method="ode").steady_state()
        expected = [names.index("Z")]
    else:
        ss = _solve(model, keep)
        expected = sorted(i for i, n in enumerate(names) if n not in keep)
    assert ss.converged
    assert sorted(ss.excluded_species) == expected
