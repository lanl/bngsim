"""Local-function tags on a molecule the rule does not change, on method="nf"
and method="rm" and their sessions.

BioNetGen's network makes one reaction for each place a rule acts (the
molecules it changes), however many ways the rest of the pattern matches
there. NFsim and RuleMonkey count each molecule a local function's tag
(``B%x``) can land on. Where the changed molecules fix the tagged one, the two
agree. Where they do not, as in ``A(b!1,s~0).B%x(a!1)`` on
``A(b!1,b!2,s~0).B(a!1).B(a!2)``, the engines act on such an A once per B:
630 / 640 (rm / nf) where the network gives 393.5, with no error. bngsim now
refuses such a rule on both engines.

NFsim keeps only a pattern's first molecule as its template, so it reads a tag
on a whole pattern (``%x:``) on that molecule: ``%x:B(a!1).A(b!1,s~0)`` ran at
633 on NFsim and 393 on RuleMonkey. NFsim also enumerates a pattern from its
first molecule that carries a tag or a change, and an unchanged tagged molecule
written there can miss changed ones: 246 where the network gives 393.5. bngsim
refuses both on NFsim alone.

RuleMonkey 3.14.0 ran a rate law of two local-function tags, ``f(x,y)`` or
``fA(x)*fB(y)``, at about half the network's rate (282.5 against 444.4), and
bngsim refused it. RuleMonkey 3.14.1 splits such a law into a factor for each
place a tag sits and runs it at the network's rate; it refuses at load a law it
cannot split (both tags in one reactant, a sum of tags in two reactants).

The fixtures are in ``tests/data/nfsim/``; their headers give the counts
measured on bngsim main. Each subsystem holds 1000 complexes at k = 1, so the
changed count at t = 0.5 is 1000 (1 - exp(-0.5)) = 393.5 with a binomial sd of
15.4 per run; the bands are 5 standard errors.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
REFUSED = DATA / "context_tag_two_molecules"
FIXED = DATA / "context_tag_fixed"
FIRST = DATA / "context_tag_first_molecule"
REWRITTEN = DATA / "context_tag_first_molecule_rewritten"
TWO_TAGS = DATA / "two_tag_function"
PRODUCT = DATA / "two_tag_function_product"
PRODUCT_REFUSED = DATA / "two_tag_function_product_refused"
SPLIT = DATA / "two_tag_function_product_split"
ONE_ARGUMENT = DATA / "function_product_one_argument"

ONCE = 1000 * (1 - math.exp(-0.5))  # 393.5
SD = math.sqrt(ONCE * math.exp(-0.5))  # one run's binomial sd, 15.4
SEEDS = (1, 2, 3)
REFUSED_RULES = [(f"R{i}", f"B{i}") for i in range(1, 9)]
FIXED_COUNTS = [
    "P1on",
    "P2on",
    "P3on",
    "P4on",
    "S5on",
    "P6on",
    "P7on",
    "P8on",
    "T9off",
    "P10on",
    "T11off",
    "Q12on",
]
FIRST_ITEMS = [
    "rule 'W1' (%x: on a pattern whose first molecule is B)",
    "rule 'W2' (A2%x, written ahead of the molecules it changes)",
    "rule 'W3' (%x: on a pattern whose first molecule is A3, written ahead of the molecules it"
    " changes)",
]
FIRST_COUNTS = ["Aon", "B2on", "B3on"]
# The bound count of two_tag_function(_product) at t = 2, from its network, and
# one run's sd, rounded up from 20 seeds on each engine (8.2 rm, 13.0 nf).
BOUND = 1000 - 1000 / (1 + 1000 * 4e-4 * 2)  # 444.4
BOUND_SD = 15.0
# two_tag_function_product_split's counts at t = 2, and one run's sd for each,
# rounded up from 20 seeds on RuleMonkey 3.14.1.
SPLIT_SD = {"AB3": 9.0, "A1B1": 6.0, "A0B0": 3.5, "AB4": 10.0, "A1B4": 9.0}
SPLIT_SEEDS = range(1, 11)


def _has(flag: str) -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(getattr(_bngsim_core, flag))
    except ImportError:
        return False


ENGINES = [
    pytest.param(
        "nf",
        "NFsim (method='nf' / 'nf_reject')",
        marks=pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in"),
        id="nf",
    ),
    pytest.param(
        "rm",
        "RuleMonkey (method='rm' / 'nf_exact')",
        marks=pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in"),
        id="rm",
    ),
]


def _simulator(stem: Path, method: str) -> bngsim.Simulator:
    model = bngsim.Model.from_net(str(stem.with_suffix(".net")))
    return bngsim.Simulator(model, method=method, xml_path=str(stem.with_suffix(".xml")))


@pytest.mark.parametrize(("method", "label"), ENGINES)
def test_a_tag_the_changed_molecules_do_not_fix_is_refused(method, label):
    """Each of R1-R8 runs at the wrong rate on main (the fixture's header): a
    tag off a doubled component, the same in a bimolecular rule, a tag joined
    by '.' alone, a doubled component one bond further on, a binding rule, a
    tripled component with one other copy listed free, the other copy bound to
    anything (!+), and the binding rule with a FunctionProduct law. The
    refusal names every rule and says what to run instead."""
    with pytest.raises(ModelError) as exc:
        _simulator(REFUSED, method)
    message = str(exc.value)
    assert message.startswith(
        f"{label} cannot run a rule whose rate law is a local function tagged on a molecule"
        " the rule does not change, where"
    )
    for rule, molecule in REFUSED_RULES:
        assert f"rule '{rule}' ({molecule}%x)" in message
    assert "first molecule" not in message
    assert message.endswith(
        "or simulate the model with method='ode' or method='ssa' on the network BNG2.pl generates."
    )


@pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in")
def test_an_nfsim_session_refuses_it():
    with pytest.raises(ModelError, match=r"NFsim .*rule 'R1' \(B1%x\)"):
        bngsim.NfsimSession(str(REFUSED.with_suffix(".xml")))


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_a_rulemonkey_session_refuses_it():
    with pytest.raises(ModelError, match=r"RuleMonkey .*rule 'R1' \(B1%x\)"):
        bngsim.RuleMonkeySession(str(REFUSED.with_suffix(".xml")))


def test_the_network_gives_one_reaction_per_place():
    """Control. The fixtures' networks give every subsystem the closed form."""
    for stem, counts in (
        (REFUSED, ["A1on", "A2on", "A3on", "A4on", "A6on", "A7on"]),
        (FIXED, FIXED_COUNTS),
        (FIRST, FIRST_COUNTS),
        (REWRITTEN, FIRST_COUNTS),
    ):
        result = bngsim.Simulator(
            bngsim.Model.from_net(str(stem.with_suffix(".net"))), method="ode"
        ).run(t_span=(0, 0.5), n_points=2)
        for name in counts:
            assert float(result.observables[name][-1]) == pytest.approx(ONCE, rel=1e-4), name


@pytest.mark.parametrize(("method", "label"), ENGINES)
def test_a_tag_the_changed_molecules_fix_runs_at_the_network_rate(method, label):
    """Control. C1-C11 run as the network does on both engines: the other copy
    of a doubled component listed free, a single component, a tag on a whole
    pattern whose first molecule the rule changes, a tag on the changed
    molecule, a tag in a catalyst the rule does not change, a tagged molecule
    that declares a component twice, a rule whose product drops the tag, a
    fixed tagged molecule listed before the changed one, the other copy of a
    doubled component in a bond the rule breaks (a whole-pattern tag, C9, and
    a molecule tag, C11), a doubled component the rule changes (C10), and a
    tagged molecule written first that holds the changed ones on a doubled
    component (C12)."""
    runs = [
        _simulator(FIXED, method).run(t_span=(0, 0.5), n_points=2, seed=seed).observables
        for seed in SEEDS
    ]
    for name in FIXED_COUNTS:
        mean = statistics.fmean(float(r[name][-1]) for r in runs)
        assert mean == pytest.approx(ONCE, abs=5 * SD / math.sqrt(len(SEEDS))), name


def test_a_pattern_that_leaves_the_other_copy_unlisted_is_reported(tmp_path):
    """C1 lists P1's other b free, which fixes the tagged Q1. With that
    component dropped from the pattern, a P1 may hold a Q1 on each b, and C1 is
    reported."""
    from bngsim._network_free_checks import context_tags_on_two_molecules

    xml = FIXED.with_suffix(".xml").read_text()
    free_b = '<Component id="RR1_RP1_M1_C2" name="b" numberOfBonds="0"/>'
    assert xml.count(free_b) == 1
    path = tmp_path / "unlisted.xml"
    path.write_text(xml.replace(free_b, ""))
    for backend in ("nfsim", "rulemonkey"):
        assert context_tags_on_two_molecules(path, backend) == [("C1", "x", "Q1", False, False)]
        assert context_tags_on_two_molecules(FIXED.with_suffix(".xml"), backend) == []


def test_a_component_of_an_undeclared_molecule_type_is_never_fixed(tmp_path):
    """C2's P2 declares c once, which fixes the tagged Q2. With P2's molecule
    type removed from the XML, the count of c is unknown, and C2 is reported
    rather than passed."""
    import re

    from bngsim._network_free_checks import context_tags_on_two_molecules

    xml = FIXED.with_suffix(".xml").read_text()
    stripped, n = re.subn(r'<MoleculeType id="P2">.*?</MoleculeType>', "", xml, flags=re.S)
    assert n == 1
    path = tmp_path / "undeclared.xml"
    path.write_text(stripped)
    for backend in ("nfsim", "rulemonkey"):
        assert context_tags_on_two_molecules(path, backend) == [("C2", "x", "Q2", False, False)]


@pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in")
def test_nfsim_refuses_a_pattern_whose_first_molecule_is_not_fixed():
    """W1 tags the whole pattern B(a!1).A(b!1,s~0), whose first molecule, B, the
    rule does not change and A does not fix. NFsim counts the tag once per B:
    633.3 on main where the network gives 393.5. W2 and W3 write an unchanged
    tagged A ahead of a D whose doubled b holds two changed B's, and NFsim
    finds one of them: 246.5 and 244.9 against 393.5. They are refused, in the
    simulator and the session, with the remedy for those shapes."""
    with pytest.raises(ModelError) as exc:
        _simulator(FIRST, "nf")
    message = str(exc.value)
    assert message.startswith(
        "NFsim (method='nf' / 'nf_reject') cannot run a rule whose rate law is a local"
        " function tagged on a molecule the rule does not change or on a whole pattern,"
    )
    for item in FIRST_ITEMS:
        assert item in message
    assert "Writing a changed molecule first does both." in message
    with pytest.raises(ModelError, match=r"rule 'W1' \(%x: on a pattern whose first molecule"):
        bngsim.NfsimSession(str(FIRST.with_suffix(".xml")))


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_rulemonkey_runs_the_first_molecule_shapes_at_the_network_rate():
    """Control. RuleMonkey counts W1-W3 once per place: they run at the
    network's rate, in the simulator and the session."""
    runs = [
        _simulator(FIRST, "rm").run(t_span=(0, 0.5), n_points=2, seed=seed).observables
        for seed in SEEDS
    ]
    for name in FIRST_COUNTS:
        mean = statistics.fmean(float(r[name][-1]) for r in runs)
        assert mean == pytest.approx(ONCE, abs=5 * SD / math.sqrt(len(SEEDS))), name
    with bngsim.RuleMonkeySession(str(FIRST.with_suffix(".xml"))) as session:
        session.initialize(seed=1)
        aon = float(session.simulate(0.0, 0.5, n_points=2).observables["Aon"][-1])
    assert aon == pytest.approx(ONCE, abs=5 * SD)


def test_a_whole_pattern_tag_is_reported_for_nfsim_alone():
    from bngsim._network_free_checks import context_tags_on_two_molecules

    xml = FIRST.with_suffix(".xml")
    assert context_tags_on_two_molecules(xml, "nfsim") == [
        ("W1", "x", "B", True, False),
        ("W2", "x", "A2", False, True),
        ("W3", "x", "A3", True, True),
    ]
    assert context_tags_on_two_molecules(xml, "rulemonkey") == []
    for backend in ("nfsim", "rulemonkey"):
        assert context_tags_on_two_molecules(REWRITTEN.with_suffix(".xml"), backend) == []


@pytest.mark.parametrize(("method", "label"), ENGINES)
def test_writing_a_changed_molecule_first_runs_at_the_network_rate(method, label):
    """Control. W1-W3 with a changed molecule written first, the rewrite the
    NFsim refusal gives, run as the network does on both engines."""
    runs = [
        _simulator(REWRITTEN, method).run(t_span=(0, 0.5), n_points=2, seed=seed).observables
        for seed in SEEDS
    ]
    for name in FIRST_COUNTS:
        mean = statistics.fmean(float(r[name][-1]) for r in runs)
        assert mean == pytest.approx(ONCE, abs=5 * SD / math.sqrt(len(SEEDS))), name


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_rulemonkey_runs_a_local_function_of_two_tags_at_the_network_rate():
    """R1's rate law, fA(x)*fB(y), is written as one local function of two tags.
    RuleMonkey 3.14.0 bound 282.5 where the network gives 444.4, and bngsim
    refused it. RuleMonkey 3.14.1 binds as the network does, in the simulator
    and the session."""
    bound = [
        float(
            _simulator(TWO_TAGS, "rm")
            .run(t_span=(0, 2), n_points=2, seed=seed)
            .observables["AB"][-1]
        )
        for seed in SEEDS
    ]
    assert statistics.fmean(bound) == pytest.approx(
        BOUND, abs=5 * BOUND_SD / math.sqrt(len(SEEDS))
    )
    with bngsim.RuleMonkeySession(str(TWO_TAGS.with_suffix(".xml"))) as session:
        session.initialize(seed=1)
        ab = float(session.simulate(0.0, 2.0, n_points=2).observables["AB"][-1])
    assert ab == pytest.approx(BOUND, abs=5 * BOUND_SD)


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_rulemonkey_runs_a_function_product_it_splits_at_the_network_rate():
    """P3 is a FunctionProduct with a factor of two tags, and P4 one whose two
    factors read the same tag. The laws weigh a pair by the states of its
    molecules, so each count is checked, not only the bound total. RuleMonkey
    3.14.0 never fired P3 and bound 74.7 through P4 where the network binds
    158.2, and bngsim refused both. RuleMonkey 3.14.1 runs both as the network
    does."""
    stem = str(SPLIT.with_suffix(""))
    network = (
        bngsim.Simulator(bngsim.Model.from_net(stem + ".net"), method="ode")
        .run(t_span=(0, 2), n_points=2)
        .observables
    )
    runs = [
        _simulator(SPLIT, "rm").run(t_span=(0, 2), n_points=2, seed=seed).observables
        for seed in SPLIT_SEEDS
    ]
    for name, sd in SPLIT_SD.items():
        mean = statistics.fmean(float(r[name][-1]) for r in runs)
        assert mean == pytest.approx(
            float(network[name][-1]), abs=5 * sd / math.sqrt(len(SPLIT_SEEDS))
        ), name


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_rulemonkey_refuses_a_rate_law_of_two_tags_it_cannot_split():
    """P1 and P2 are FunctionProducts with both tags in one reactant, and P5 a
    sum of tags in two reactants. RuleMonkey 3.14.0 ran them wrong with no
    error: 89.1 and 91.0 bound where the network binds 166.7, and P2 never
    fired. bngsim refused them itself on main, with its own message. RuleMonkey
    3.14.1 refuses each, in the simulator and the session, as a ModelError."""
    with pytest.raises(ModelError) as exc:
        _simulator(PRODUCT_REFUSED, "rm")
    for rule in ("P1", "P2", "P5"):
        assert f"({rule}) has a rate law that reads the tag" in str(exc.value), rule
    with pytest.raises(ModelError, match=r"\(P1\) has a rate law that reads the tag"):
        bngsim.RuleMonkeySession(str(PRODUCT_REFUSED.with_suffix(".xml")))


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_rulemonkey_runs_a_function_product_of_one_argument_at_the_network_rate():
    """Control. FunctionProduct("fA(x)","c()"), one argument and a global
    factor, binds as the network does on RuleMonkey (NFsim refuses it at run
    time)."""
    bound = [
        float(
            _simulator(ONE_ARGUMENT, "rm")
            .run(t_span=(0, 2), n_points=2, seed=seed)
            .observables["AB"][-1]
        )
        for seed in SEEDS
    ]
    assert statistics.fmean(bound) == pytest.approx(
        BOUND, abs=5 * BOUND_SD / math.sqrt(len(SEEDS))
    )


@pytest.mark.parametrize(("method", "label"), ENGINES)
def test_a_function_product_runs_at_the_network_rate(method, label):
    """Control. The same law written as FunctionProduct("fA(x)","fB(y)"), one
    tag in each reactant, binds as the network does on both engines."""
    bound = [
        float(
            _simulator(PRODUCT, method)
            .run(t_span=(0, 2), n_points=2, seed=seed)
            .observables["AB"][-1]
        )
        for seed in SEEDS
    ]
    assert statistics.fmean(bound) == pytest.approx(
        BOUND, abs=5 * BOUND_SD / math.sqrt(len(SEEDS))
    )
