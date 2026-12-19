"""GH #519, #1067: NFsim runs a compartment model, and refuses a parameter write
on one.

NFsim ran compartment models wrong with no error, so NfsimSession and
Simulator(method='nf') refused every model that declares compartments. The
vendored NFsim now carries upstream's fixes for every fault that refusal was
kept for: the cases GH #1067 listed (RuleWorld/nfsim#106, #108, #109, #110),
with NumberPerQuantityUnit written into the XML by BioNetGen 2.9.4
(RuleWorld/bionetgen#348), and four faults found on 1c45c85 (RuleWorld/nfsim#184
and #185, fixed in v2.0.2):

* a species-level compartment on a pattern (``@PM:L().R()``) was read as the
  compartment of every molecule, so on a complex that spans a membrane NFsim
  counted the wrong species, and a rule written with such a prefix never fired;
* species transport (``@PM:R() -> @EM:R()``) left a bound partner in the old
  compartment, and molecule transport moved a molecule bound to one in a
  compartment its new one does not touch, which BNG does not;
* NumberPerQuantityUnit multiplied zero-order synthesis, which BNG's network
  does not do;
* zero-order synthesis into two compartments ran at one compartment's volume,
  where BNG applies none.

v2.0.2 still joined two molecules whose compartments do not touch, where the
species they sat in did: a molecule in CP inside a PM complex has the species
compartment PM, which touches EC. bngsim/carry-bond-compartment-adjacency tests
the two molecules of each bond a rule makes, a moved or created one where the
rule places it (test_a_bond_joins_only_touching_compartments).

A parameter write is refused on a compartment model: BioNetGen 2.9.5 writes
each compartment's size into the XML as a number, so a write to the parameter a
size was given by would leave the size, and every volume factor NFsim takes
from it, where they were. NFsim itself refuses, at load, a binding rule that
writes no compartment unless every compartment has size 1 and
NumberPerQuantityUnit is unset or 1.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ParameterError, SimulationError
from bngsim._network_free_checks import (
    compartments,
    declared_compartments,
    refuse_nfsim_compartment_param_writes,
)

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False),
    reason="NFsim not compiled in",
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"

COMPARTMENT_MODELS = [
    "pattern_compartment_observable.xml",
    "pattern_compartment_rule.xml",
    "pattern_compartment_synthesis.xml",
    "compartment_bimolecular_size2.xml",
    "compartment_created_molecule.xml",
    "molecule_compartment_degradation.xml",
    "compartment_species_prefix.xml",
    "compartment_transport_bound.xml",
    "compartment_npqu_zero_order.xml",
    "compartment_synthesis_two_compartments.xml",
    "zero_order_switchable_rate_compartment.xml",
    "compartment_bond_adjacency.xml",
    "compartment_ring_nonadjacent.xml",
    "compartment_move_and_bind.xml",
    "compartment_create_bound.xml",
    "local_function_compartment_total.xml",
    "compartment_test/simple_compartment_system.xml",
]


def _counts(name: str, seed: int, t_end: float) -> dict[str, float]:
    with bngsim.NfsimSession(str(DATA / f"{name}.xml")) as s:
        s.initialize(seed=seed)
        if t_end:
            s.step_to(t_end)
        return dict(zip(s.get_observable_names(), s.get_observable_values(), strict=True))


@pytest.mark.parametrize("fixture", COMPARTMENT_MODELS)
def test_a_compartment_model_runs(fixture):
    xml = DATA / fixture
    assert compartments(xml)
    with bngsim.NfsimSession(str(xml)) as s:
        s.initialize(seed=1)
        s.step_to(1.0)
        assert np.all(np.isfinite(s.get_observable_values()))


def test_nfsim_runs_these_as_bng_does():
    """The vendored NFsim runs each of these models as BNG's network does (the
    fixtures' headers give both sides). On 1c45c85 it ran each one wrong:

    * L in EC bound to R on PM is a PM species. BNG counts 200 under
      ``@PM:L().R()`` and ``@PM:L()``, and 0 under ``@EC:L()``; NFsim counted
      0, 0 and 200, and ``@PM:L(r!1).R(l!1) -> ...`` never fired (LR 3.7 at
      t = 20 on BNG's network, 200 on NFsim).
    * ``@PM:R() -> @EM:R()`` takes the bound L into EN (L in EN equals R in
      EM), where NFsim left it in EC; BNG rejects ``Q()@PM -> Q()@EM`` for a Q
      bound to K in EC (Q in EM stays 0), where NFsim moved it.
    * NumberPerQuantityUnit 3 leaves zero-order synthesis at its rate (A 100 at
      t = 10), where NFsim tripled it.
    * Zero-order synthesis into EC and CP runs with no volume (C 25), where
      NFsim applied EC's, 4.

    When this fails, a refresh has brought one of those faults back."""
    prefix = _counts("compartment_species_prefix", 1, 0.0)
    assert (prefix["SLRpm"], prefix["MLpm"], prefix["SLec"]) == (200, 200, 0)

    # Counts at t = 10 or 20: the mean of three seeds, within 5 SE of BNG's
    # value, each count taken as Poisson.
    def mean(name: str, obs: str, t_end: float) -> float:
        return float(np.mean([_counts(name, seed, t_end)[obs] for seed in (1, 2, 3)]))

    assert mean("compartment_species_prefix", "LR", 20.0) == pytest.approx(
        3.7, abs=5 * math.sqrt(3.7 / 3)
    )

    for seed in (1, 2, 3):
        moved = _counts("compartment_transport_bound", seed, 20.0)
        assert moved["Len"] == moved["Rem"] > 0
        assert moved["Qem"] == 0

    for name, obs, bng in (
        ("compartment_npqu_zero_order", "Aec", 100.0),
        ("compartment_synthesis_two_compartments", "Cec", 25.0),
    ):
        assert mean(name, obs, 10.0) == pytest.approx(bng, abs=5 * math.sqrt(bng / 3))


# GH #1067's cases, each with a count on BioNetGen's network (the fixtures'
# headers give what NFsim counted before upstream's fixes), and #1062's
# function that reads a compartment's count.
NETWORK_VALUES = [
    ("pattern_compartment_rule", "Atot", 10.0, 101.4),
    ("pattern_compartment_synthesis", "compartment_preffix", 10.0, 20.0),
    ("compartment_bimolecular_size2", "AB", 1.0, 100.7),
    ("compartment_created_molecule", "C_EC", 20.0, 86.5),
    ("local_function_compartment_total", "AB", 3.0, 75.3),
]


@pytest.mark.parametrize("name, obs, t_end, bng", NETWORK_VALUES)
def test_issue_1067_cases_run_as_bng_does(name, obs, t_end, bng):
    """Before upstream's fixes NFsim gave 2 against 101, 9.6 against 20, 133.6
    against 100 and 0 against 86.5 on the first four, and #1062's function read
    a stale count (z = +39)."""
    runs = [_counts(name, seed, t_end)[obs] for seed in range(1, 11)]
    # Within 5 SE of BNG's value over 10 runs, the count taken as Poisson.
    assert float(np.mean(runs)) == pytest.approx(bng, abs=5 * math.sqrt(bng / len(runs)))


def test_a_species_level_compartment_on_an_observable_counts_that_species():
    """GH #1067: ``@EC:A()`` counts the 200 A in EC, where NFsim counted all 300."""
    at_start = _counts("pattern_compartment_observable", 1, 0.0)
    assert (at_start["Atot"], at_start["AEC"], at_start["AECp"]) == (300, 200, 200)


# Each fixture: the observables BioNetGen holds at 0 (bonds between molecules in
# compartments that do not touch), and one count with its value at t = 10 on
# BioNetGen's network (network SSA, 200 runs). NFsim v2.0.2 made those bonds in
# every run and missed the count (the fixtures' headers give both sides).
BOND_MODELS = [
    ("compartment_bond_adjacency", ("Bad1", "Bad2"), "ACec", 50.06),
    ("compartment_ring_nonadjacent", ("Bad1", "Bad2"), "ACring", 37.87),
    ("compartment_move_and_bind", ("Bad",), "ABpm", 37.85),
    ("compartment_create_bound", ("ABec",), "ABpm", 13.04),
]


@pytest.mark.parametrize("name, forbidden, obs, bng", BOND_MODELS)
def test_a_bond_joins_only_touching_compartments(name, forbidden, obs, bng):
    """A binding rule that writes no compartment for a molecule, a ring closed
    inside a complex, a rule that moves the molecule it binds, and one that
    creates it: each bond joins two molecules whose own compartments touch, as
    BioNetGen's network has it. On v2.0.2 each forbidden count was about 11 to
    23 at t = 10 in every run."""
    runs = [_counts(name, seed, 10.0) for seed in range(1, 21)]
    for run in runs:
        assert all(run[f] == 0 for f in forbidden), run
    # Within 5 SE of BNG's value over 20 runs, the count taken as Poisson.
    mean = float(np.mean([run[obs] for run in runs]))
    assert mean == pytest.approx(bng, abs=5 * math.sqrt(bng / len(runs)))


def test_a_bond_rule_that_writes_no_compartment_is_refused_unless_sizes_are_1():
    """NFsim cannot give a binding rule that writes no compartment the volume
    factor BioNetGen applies where a compartment's size is not 1, and refuses it
    at load; bngsim passes the refusal on."""
    xml = DATA / "compartment_wildcard_binding_sizes.xml"
    with (
        bngsim.NfsimSession(str(xml)) as s,
        pytest.raises(SimulationError, match="wildcard reactant compartments"),
    ):
        s.initialize(seed=1)


WRITE_REFUSED = (
    r"cannot take a new parameter value for a compartment model \(compartments "
    r"'EC', 'PM', 'CP'; parameters 'kf'\)\. BioNetGen writes each compartment's size "
    r"into the XML as a number"
)


def test_the_session_refuses_a_write_before_and_after_initialize():
    with bngsim.NfsimSession(str(DATA / "compartment_bond_adjacency.xml")) as s:
        with pytest.raises(ParameterError, match=WRITE_REFUSED):
            s.set_param("kf", 0.02)
        s.initialize(seed=1)
        s.step_to(1.0)
        with pytest.raises(ParameterError, match=WRITE_REFUSED):
            s.set_param("kf", 0.02)
        # The run goes on at the XML's values.
        s.step_to(2.0)


def test_the_simulator_refuses_a_run_with_a_changed_parameter():
    model = bngsim.Model.from_net(str(DATA / "compartment_bond_adjacency.net"))
    sim = bngsim.Simulator(
        model, method="nf", xml_path=str(DATA / "compartment_bond_adjacency.xml")
    )
    first = sim.run(t_span=(0, 1), n_points=3, seed=1)
    assert first.observables.shape[0] == 3
    model.set_param("kf", 0.02)
    with pytest.raises(ParameterError, match=WRITE_REFUSED):
        sim.run(t_span=(0, 1), n_points=3, seed=1)
    # Set back to the value at load, the run goes ahead.
    model.set_param("kf", 0.01)
    again = sim.run(t_span=(0, 1), n_points=3, seed=1)
    np.testing.assert_array_equal(again.observables, first.observables)


def test_a_model_without_compartments_still_takes_a_write():
    """Control."""
    xml = DATA / "zero_order_switchable_rate.xml"
    assert declared_compartments(xml) == []
    with bngsim.NfsimSession(str(xml)) as s:
        s.set_param("kp", 2.0)
        s.initialize(seed=1)
        s.set_param("kp", 3.0)


def test_an_xml_that_cannot_be_read_refuses_every_write(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<sbml><model>", encoding="utf-8")
    assert declared_compartments(bad) is None
    with pytest.raises(ParameterError, match=r"NFsim cannot take a new value of 'k'.*could not"):
        refuse_nfsim_compartment_param_writes(None, ["k"])
    refuse_nfsim_compartment_param_writes(None, [])
    refuse_nfsim_compartment_param_writes([], ["k"])
