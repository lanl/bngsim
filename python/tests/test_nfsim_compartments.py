"""GH #519, #1067: NFsim runs a compartment model in the shapes it runs as
BioNetGen's network does, refuses the rest, and refuses a parameter write and an
edit by species pattern on one.

NFsim ran compartment models wrong with no error, so NfsimSession and
Simulator(method='nf') refused every model that declares compartments. The
vendored NFsim now carries upstream's fixes for the cases GH #1067 listed
(RuleWorld/nfsim#106, #108, #109, #110), with NumberPerQuantityUnit written into
the XML by BioNetGen 2.9.4 (RuleWorld/bionetgen#348), and four faults found on
1c45c85 (RuleWorld/nfsim#184 and #185, fixed in v2.0.2):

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
compartment PM, which touches EC. v2.0.3 tests the two molecules of each bond a
rule makes, a moved or created one where the rule places it, and each bond a
moved molecule keeps
(test_a_bond_joins_only_touching_compartments, test_a_move_keeps_no_bond_across).

What NFsim still runs otherwise than BioNetGen is refused before NFsim loads
the model (_network_free_checks.refuse_nfsim_compartment_models; the fixtures'
headers give both sides):

* XML from a BioNetGen older than 2.9.4, which leaves NumberPerQuantityUnit out;
* species transport, which NFsim fires once for each way the pattern matches
  the species;
* MoveConnected, under which NFsim moves every molecule of the complex in the
  compartment;
* an Arrhenius rule, whose volume factor NFsim leaves out on some paths;
* a created molecule with no compartment written, bound to one with a
  compartment written or one the rule did not create, which BioNetGen rejects;
* a reactant of a rule with two or more that writes no compartment, unless
  every volume factor is 1, or only a volume where its species can be on a
  surface, unless every compartment has the same size or, beside reactants in
  volumes only, it is listed first or the volumes have one size: NFsim takes
  the factor from the compartments the pattern writes, BioNetGen from the
  reactant species;
* XML that declares compartments but that Python cannot parse, which NFsim's
  reader may take but bngsim cannot check.

A parameter write is refused on a compartment model: BioNetGen 2.9.5 writes
each compartment's size into the XML as a number, so a write to the parameter a
size was given by would leave the size, and every volume factor NFsim takes
from it, where they were. So is a session edit by species pattern, which reads
the pattern without its compartment.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ModelError, NotSupportedError, ParameterError
from bngsim._network_free_checks import (
    bionetgen_version,
    compartments,
    declared_compartments,
    nfsim_compartment_faults,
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
    "compartment_npqu_zero_order.xml",
    "compartment_npqu_bimolecular.xml",
    "compartment_synthesis_two_compartments.xml",
    "zero_order_switchable_rate_compartment.xml",
    "compartment_bond_adjacency.xml",
    "compartment_ring_nonadjacent.xml",
    "compartment_move_and_bind.xml",
    "compartment_move_keeps_bond.xml",
    "compartment_create_bound.xml",
    "compartment_crosslink_species_prefix.xml",
    "compartment_volume_partner_either.xml",
    "compartment_created_pair.xml",
    "compartment_either_listed_first.xml",
    "compartment_either_first_of_three.xml",
    "compartment_created_in_prefixed_product.xml",
    "local_function_compartment_total.xml",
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
    assert nfsim_compartment_faults(xml) == []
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
# BioNetGen's network (network SSA, 200 runs; 400 for the ring). NFsim v2.0.2
# made those bonds in every run and missed the count (the fixtures' headers give
# both sides).
BOND_MODELS = [
    ("compartment_bond_adjacency", ("Bad1", "Bad2"), "ACec", 50.06),
    ("compartment_ring_nonadjacent", ("Bad1", "Bad2"), "ACring", 39.51),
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


def test_a_move_keeps_no_bond_across():
    """``L(r!+)@EC -> L(r!+)@CP`` on an L also bound to a second L in EC would
    leave a bond between CP and EC, so BioNetGen makes no reaction for that
    species: only the 100 L of L.R move, Lcp = 100 (1 - exp(-0.2 t)), and Bad
    stays 0. NFsim v2.0.2 moved them all: Lcp 173 and Bad 86.5 at t = 10."""
    runs = [_counts("compartment_move_keeps_bond", seed, 10.0) for seed in range(1, 21)]
    assert all(run["Bad"] == 0 for run in runs), runs
    p = 1.0 - math.exp(-2.0)
    mean = float(np.mean([run["Lcp"] for run in runs]))
    # Within 5 SE of the closed form over 20 runs, each count binomial.
    assert mean == pytest.approx(100 * p, abs=5 * math.sqrt(100 * p * (1 - p) / len(runs)))


def test_a_reactant_written_with_its_species_compartment_runs_as_bng_does():
    """The control for the crosslink refused below: written with species
    compartments (``@PM:L(r) + @PM:R(l)``), the second binding takes PM's area,
    as BioNetGen's network does. Xlinked at t = 2 is 51.7 on BioNetGen's network
    (network SSA, 2,000 runs, sd 4.0); written with ``L(r)@EC``, NFsim v2.0.2
    gave 14.5."""
    runs = [
        _counts("compartment_crosslink_species_prefix", seed, 2.0)["Xlinked"]
        for seed in range(1, 21)
    ]
    assert float(np.mean(runs)) == pytest.approx(51.74, abs=5 * 4.0 / math.sqrt(len(runs)))


# Controls for the refusals below: each fixture runs, with one count on
# BioNetGen's network (network SSA, 1,000 runs) and its standard deviation.
CONTROL_VALUES = [
    # A volume reactant beside one whose species may be on a surface: BioNetGen
    # divides by the volume either way, as NFsim does.
    ("compartment_volume_partner_either", "Full", 2.0, 26.00, 3.95),
    # A created complex with no compartment written sits in the reaction's.
    ("compartment_created_pair", "Xpm", 5.0, 39.44, 6.28),
    # A reactant whose species may be on a surface, listed first beside one in
    # another volume: NFsim divides by the partner's volume, as BioNetGen does
    # (network SSA at 1,000 runs, 400 for the rule of three).
    ("compartment_either_listed_first", "Lp", 10.0, 125.97, 5.85),
    ("compartment_either_first_of_three", "Lp", 10.0, 35.17, 5.11),
    # A created molecule with no compartment of its own in a product with a
    # species compartment sits in that compartment.
    ("compartment_created_in_prefixed_product", "Mpm", 10.0, 39.32, 4.92),
    ("compartment_created_in_prefixed_product", "Ncp", 10.0, 200.03, 14.38),
]


@pytest.mark.parametrize("name, obs, t_end, bng, sd", CONTROL_VALUES)
def test_a_shape_beside_a_refused_one_runs_as_bng_does(name, obs, t_end, bng, sd):
    """Control."""
    runs = [_counts(name, seed, t_end)[obs] for seed in range(1, 21)]
    assert float(np.mean(runs)) == pytest.approx(bng, abs=5 * sd / math.sqrt(len(runs)))


def test_number_per_quantity_unit_divides_a_binding():
    """NumberPerQuantityUnit 10 in EC of size 2 divides kf by 20, as BioNetGen's
    network does: AB 60.0 at t = 0.3 (network SSA, 1,000 runs, sd 3.5). The
    same model's XML from BioNetGen 2.9.3, which leaves NumberPerQuantityUnit
    out, bound ten times too fast on NFsim (AB 93.9) and is refused below."""
    runs = [_counts("compartment_npqu_bimolecular", seed, 0.3)["AB"] for seed in range(1, 11)]
    assert float(np.mean(runs)) == pytest.approx(60.03, abs=5 * 3.47 / math.sqrt(len(runs)))


# Each fixture NFsim v2.0.2 runs otherwise than BioNetGen's network, and what
# the refusal names (the fixtures' headers give both sides).
REFUSED = [
    ("compartment_npqu_bimolecular_bng293", r"XML that BioNetGen 2\.9\.3 wrote"),
    ("compartment_test/simple_compartment_system", r"XML that BioNetGen 2\.1\.5 wrote"),
    ("compartment_species_transport_dimer", r"rule '_R1' moves a whole species"),
    ("compartment_transport_bound", r"moves a whole species"),
    ("compartment_moveconnected_span", r"rule '_R3' moves a complex with MoveConnected"),
    ("compartment_arrhenius_unwritten", r"rule '_R1' has an Arrhenius rate law"),
    (
        "compartment_created_unwritten_bound",
        r"rule '_R1' creates molecule L with no compartment written, bound to one",
    ),
    (
        "compartment_created_bound_to_created",
        r"rule '_R1' creates molecule M with no compartment written, bound to one",
    ),
    (
        "compartment_crosslink_volume_pattern",
        r"rule '_R1' writes only a volume for reactant 1, whose L can sit in a "
        r"complex on a surface",
    ),
    (
        "compartment_unwritten_member_on_surface",
        r"rule '_R1' writes only a volume for reactant 1, whose R can sit",
    ),
    (
        "compartment_created_then_moved",
        r"rule '_R3' writes only a volume for reactant 1, whose X can sit",
    ),
    (
        "compartment_created_by_prefix_then_moved",
        r"rule '_R3' writes only a volume for reactant 1, whose X can sit",
    ),
    (
        "compartment_either_two_hops",
        r"rule '_R2' writes only a volume for reactant 1, whose A can sit",
    ),
    (
        "compartment_either_repeated_site",
        r"rule '_R2' writes only a volume for reactant 1, whose L can sit",
    ),
    (
        "compartment_either_bound_wildcard",
        r"rule '_R2' writes only a volume for reactant 1, whose L can sit",
    ),
    (
        "compartment_either_beside_surface_and_volume",
        r"rule '_R2' writes only a volume for reactant 1, whose L can sit",
    ),
    (
        "compartment_either_listed_second",
        r"rule '_R2' writes only a volume for reactant 2, whose L can sit in a complex "
        r"on a surface, after a reactant in a volume of another size",
    ),
    (
        "compartment_either_listed_second_binding",
        r"rule '_R2' writes only a volume for reactant 2, whose R can sit in a complex "
        r"on a surface, after a reactant in a volume of another size",
    ),
    ("compartment_wildcard_binding_sizes", r"writes no compartment for reactant 1"),
]


@pytest.mark.parametrize("name, why", REFUSED)
def test_a_shape_nfsim_runs_otherwise_is_refused(name, why, simple_decay_net):
    """Refused before NFsim loads the model, by the session and the Simulator,
    as a ModelError that names the rule. On v2.0.2: the species transport moved
    receptor dimers at twice BNG's rate (Rem 255 against 156 at t = 10),
    MoveConnected moved both L of a complex BNG moves one of (BothCP 13.4
    against 2.9), the Arrhenius rules ran without the volume (SAB 91 against 24),
    created molecules were placed where BNG makes no reaction (Ltot 31 against
    0, Xec 19 against 0), and ten rules took EC's volume for a reactant whose
    species was on PM: Xlinked 14.5 against 51.7, LB 28.6 against 80.1, XB 9.1
    against 26.1 and 26.3, Ap and Lp 140 against 191 (through two bonds, and
    through the second of two sites), Lp 76 against 170 and 61 against 151,
    where BioNetGen divides by PM's area, and Lp 76 against 126 and BR 54
    against 70, where it divides by CP's volume."""
    xml = str(DATA / f"{name}.xml")
    with pytest.raises(ModelError, match=why):
        bngsim.NfsimSession(xml)
    model = bngsim.Model.from_net(str(simple_decay_net))
    with pytest.raises(ModelError, match=why):
        bngsim.Simulator(model, method="nf", xml_path=xml)


def test_the_version_is_read_from_bionetgens_stamp(tmp_path):
    assert bionetgen_version(DATA / "compartment_npqu_bimolecular.xml") == (2, 9, 5)
    assert bionetgen_version(DATA / "compartment_npqu_bimolecular_bng293.xml") == (2, 9, 3)
    # XML written by hand or another tool carries no stamp: not refused for it.
    assert bionetgen_version(DATA / "zero_order_switchable_rate_compartment.xml") is None
    assert bionetgen_version(tmp_path / "missing.xml") is None


def _edited(src: Path, dst: Path, edits: dict[str, str]) -> Path:
    text = src.read_text(encoding="utf-8")
    for old, new in edits.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    dst.write_text(text, encoding="utf-8")
    return dst


def test_number_per_quantity_unit_counts_as_a_volume_factor(tmp_path):
    """A reactant that writes no compartment runs only where every volume factor
    is 1: every size 1 is not enough when NumberPerQuantityUnit is 10, which
    makes every factor 1/10 (NFsim refuses that at load itself)."""
    src = DATA / "compartment_wildcard_binding_sizes.xml"
    sizes_1 = {'spatialDimensions="2" size="0.3"': 'spatialDimensions="2" size="1"'}
    unit = _edited(src, tmp_path / "unit.xml", sizes_1)
    assert nfsim_compartment_faults(unit) == []
    npqu = _edited(
        src,
        tmp_path / "npqu.xml",
        {
            **sizes_1,
            '<model id="compartment_wildcard_binding_sizes">': (
                '<model id="compartment_wildcard_binding_sizes" NumberPerQuantityUnit="10">'
            ),
        },
    )
    assert any("writes no compartment for reactant" in f for f in nfsim_compartment_faults(npqu))


def test_a_volume_reactant_runs_where_every_size_is_the_same(tmp_path):
    """Control: the refused crosslink with every compartment of size 2 runs, as
    every volume factor is then 1/2 (Xlinked 31.5 on NFsim against 31.8 on
    BioNetGen's network at t = 2, z = -0.7 over 100 runs; the ring with
    NumberPerQuantityUnit 10, ACring 14.3 against 14.5, z = -0.7)."""
    src = DATA / "compartment_crosslink_volume_pattern.xml"
    assert nfsim_compartment_faults(src) != []
    same = _edited(
        src,
        tmp_path / "same.xml",
        {
            'spatialDimensions="3" size="5"': 'spatialDimensions="3" size="2"',
            'spatialDimensions="2" size="0.5"': 'spatialDimensions="2" size="2"',
        },
    )
    assert nfsim_compartment_faults(same) == []


def test_a_reactant_listed_second_runs_where_the_volumes_have_one_size(tmp_path):
    """Control: the refused rule that lists second a reactant whose species can
    be on a surface runs where the volumes the rule writes, CP's and EC's, have
    one size, though PM's differs: NFsim's factor, 1/EC, is then BioNetGen's,
    1/CP."""
    src = DATA / "compartment_either_listed_second.xml"
    assert nfsim_compartment_faults(src) != []
    one = _edited(
        src,
        tmp_path / "one.xml",
        {
            '<compartment id="CP" spatialDimensions="3" size="2"': (
                '<compartment id="CP" spatialDimensions="3" size="5"'
            )
        },
    )
    assert nfsim_compartment_faults(one) == []


def test_a_compartments_dimension_is_read_as_nfsim_reads_it(tmp_path):
    """NFsim takes a compartment's dimensions from ``dimension`` where
    ``spatialDimensions`` is not written, so a surface written that way is
    still a surface to the refusals: the crosslink written so ran at Xlinked
    21.1 over 20 runs against 51.9 on BioNetGen's network."""
    src = DATA / "compartment_crosslink_volume_pattern.xml"
    alias = tmp_path / "alias.xml"
    alias.write_text(
        src.read_text(encoding="utf-8").replace("spatialDimensions=", "dimension="),
        encoding="utf-8",
    )
    assert nfsim_compartment_faults(alias) == nfsim_compartment_faults(src) != []


def test_compartment_xml_python_cannot_parse_is_refused(tmp_path, simple_decay_net):
    """NFsim's XML reader takes text Python's rejects, such as ``--`` inside a
    comment; such a model cannot be checked, so where its text declares
    compartments it is refused. The refused species transport written so ran
    at Rem 238 at t = 10, where BioNetGen's network gives 156."""
    src = DATA / "compartment_species_transport_dimer.xml"
    bad = _edited(src, tmp_path / "bad.xml", {"<model ": "<!-- a -- b -->\n<model "})
    with pytest.raises(ModelError, match="does not parse as XML"):
        bngsim.NfsimSession(str(bad))
    model = bngsim.Model.from_net(str(simple_decay_net))
    with pytest.raises(ModelError, match="does not parse as XML"):
        bngsim.Simulator(model, method="nf", xml_path=str(bad))


def test_xml_python_cannot_parse_without_compartments_still_runs(tmp_path):
    """Control: the same text in a model without compartments is left to
    NFsim, which reads it."""
    src = DATA / "simple_nfsim.xml"
    bad = _edited(src, tmp_path / "bad.xml", {"<model ": "<!-- a -- b -->\n<model "})
    with bngsim.NfsimSession(str(bad)) as s:
        s.initialize(seed=1)
        s.step_to(1.0)
        assert np.all(np.isfinite(s.get_observable_values()))


def test_a_model_without_compartments_is_not_checked():
    """Control: an Arrhenius rule outside a compartment model is NFsim's own
    business (refuse_nfsim_rate_laws), not this check's."""
    assert nfsim_compartment_faults(DATA / "energy_arrhenius.xml") == []


SPECIES_EDITS = [
    ("add_molecules", ("L", 5)),
    ("add_species", ("L(r,r)", 5)),
    ("remove_species", ("L(r,r)", 5)),
    ("set_species_count", ("L(r,r)", 5)),
    ("get_species_count", ("@EC::L(r,r)",)),
]


@pytest.mark.parametrize("call, args", SPECIES_EDITS)
def test_the_session_refuses_an_edit_by_species_pattern(call, args):
    """The session's species calls read the pattern without its compartment: a
    molecule they added sat in no compartment and bound nothing, and
    get_species_count("@EC::L(r)") counted every compartment. Refused; the
    molecule count still reads."""
    with bngsim.NfsimSession(str(DATA / "compartment_crosslink_species_prefix.xml")) as s:
        s.initialize(seed=1)
        with pytest.raises(NotSupportedError, match=rf"NfsimSession\.{call} cannot edit"):
            getattr(s, call)(*args)
        assert s.get_molecule_count("L") == 150
        s.step_to(0.5)


def test_a_model_without_compartments_still_takes_a_species_edit():
    """Control."""
    with bngsim.NfsimSession(str(DATA / "simple_nfsim.xml")) as s:
        s.initialize(seed=1)
        before = s.get_molecule_count("X")
        s.add_molecules("X", 3)
        assert s.get_molecule_count("X") == before + 3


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
    assert nfsim_compartment_faults(bad) == []
    with pytest.raises(ParameterError, match=r"NFsim cannot take a new value of 'k'.*could not"):
        refuse_nfsim_compartment_param_writes(None, ["k"])
    refuse_nfsim_compartment_param_writes(None, [])
    refuse_nfsim_compartment_param_writes([], ["k"])


def test_a_parameter_the_xml_has_another_number_for_offers_no_write(tmp_path):
    """NFsim takes no write here, so the refusal does not send the user to one."""
    xml = tmp_path / "edited.xml"
    text = (DATA / "compartment_bond_adjacency.xml").read_text(encoding="utf-8")
    text, edits = re.subn(r'(<Parameter id="kf"[^>]*? value=")[^"]*"', r'\g<1>0.123"', text)
    assert edits == 1
    xml.write_text(text, encoding="utf-8")
    model = bngsim.Model.from_net(str(DATA / "compartment_bond_adjacency.net"))
    sim = bngsim.Simulator(model, method="nf", xml_path=str(xml))
    with pytest.raises(
        bngsim.SimulationError, match="parameter 'kf'.*Write both files"
    ) as refused:
        sim.run(t_span=(0, 1), n_points=2, seed=1)
    assert "set_param" not in str(refused.value)
