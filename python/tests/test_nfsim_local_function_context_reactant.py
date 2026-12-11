"""Issue #1955: NFsim counts a reactant beside a local function once per match.

BNG2.pl's network counts a reactant a rule does not change once per complex.
NFsim does on an elementary rule, and on a rule whose rate is a local function
for the reactant the function is read on. The reactant beside it is counted
once per match (RuleWorld/nfsim#156), so
``%x:A(s~0) + E(d!1).E(d!1) -> A(s~1) + E(d!1).E(d!1) f(x)`` ran at 2k on
homodimers and at 3k on a ring of three under ``method="nf"``, with no error.
bngsim refuses such a rule until NFsim counts it right.

``tests/data/nfsim/local_function_context_reactant.bngl`` holds the rules that
are refused and ``..._runs.bngl`` the ones beside them that NFsim runs as the
network does. ``test_rulemonkey_context_reactant.py`` runs the refused rules on
RuleMonkey. Every pool starts at X0 = 4000 substrates with E0 = 10 catalyst
complexes and k E0 = 2.5e-4 per substrate, so the network leaves
X0 exp(-0.5) = 2426.1 at t = 2000. Each test averages three seeds; the bands
are 5 standard errors (89 substrates), and a rule at 2k leaves 1471.5, 53
standard errors below.
"""

from __future__ import annotations

import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, NfsimSession
from bngsim import _network_free_checks as checks
from bngsim._network_free_checks import local_functions_beside_a_context_reactant

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
REFUSED = DATA / "local_function_context_reactant"
RUNS = DATA / "local_function_context_reactant_runs"
# No network: BNG2.pl generates none for a FunctionProduct law.
PRODUCT_XML = DATA / "local_function_product_context_reactant.xml"

X0, RATE, T_END = 4000.0, 2.5e-4, 2000.0
SEEDS = (1, 2, 3)
SURVIVE = math.exp(-RATE * T_END)
BAND = 5 * math.sqrt(X0 * SURVIVE * (1 - SURVIVE) / len(SEEDS))

# rule -> (its pool, the matches its catalyst complex holds)
REFUSED_RULES = {
    "R_dor_sub": ("DorSub", 2),
    "R_dor_ring": ("DorRing", 3),
    "R_plus_dor": ("PlusDor", 2),
    "R_het_twice": ("HetTwice", 2),
    # One match: the pattern, F(d!+), does not say what else its complex holds.
    "R_het_part": ("HetPart", 1),
}
RUNNING_POOLS = ["Basic", "PlusEle", "DorCat", "DorAsym", "Mono", "Trans"]


def _network(base: Path) -> dict[str, float]:
    """What BNG2.pl's network leaves of each pool at T_END."""
    r = bngsim.Simulator(bngsim.Model.from_net(f"{base}.net"), method="ode").run(
        t_span=(0, T_END), n_points=2, rtol=1e-10, atol=1e-10
    )
    return {name: float(r.observables[name][-1]) for name in r.observable_names}


def _means(base: Path, method: str) -> dict[str, float]:
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        sim = bngsim.Simulator(
            bngsim.Model.from_net(f"{base}.net"), method=method, xml_path=f"{base}.xml"
        )
        r = sim.run(t_span=(0, T_END), n_points=2, seed=seed)
        for name in r.observable_names:
            runs.setdefault(name, []).append(float(r.observables[name][-1]))
    return {name: statistics.fmean(v) for name, v in runs.items()}


def test_the_network_runs_every_rule_at_k():
    """Control: the reference. BNG2.pl's network gives every refused rule and
    every running one but Trans the same rate; Trans's catalyst spends a
    moment split, and its pool is read off the network, not off exp(-0.5)."""
    refused, runs = _network(REFUSED), _network(RUNS)
    for pool, _ in REFUSED_RULES.values():
        assert refused[pool] == pytest.approx(X0 * SURVIVE, rel=1e-6), pool
    for pool in RUNNING_POOLS:
        rel = 2e-3 if pool == "Trans" else 1e-6
        assert runs[pool] == pytest.approx(X0 * SURVIVE, rel=rel), pool


def test_the_rules_are_named():
    assert local_functions_beside_a_context_reactant(f"{REFUSED}.xml") == list(REFUSED_RULES)


def test_the_rules_beside_them_are_not():
    """An elementary rate, the function read on the catalyst, a catalyst written
    as its whole complex of different types, one of a single free molecule, and
    a second reactant the rule changes."""
    assert local_functions_beside_a_context_reactant(f"{RUNS}.xml") == []


def test_a_file_that_does_not_parse_names_nothing(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<sbml><model>", encoding="utf-8")
    assert local_functions_beside_a_context_reactant(bad) == []
    assert local_functions_beside_a_context_reactant(tmp_path / "absent.xml") == []


def test_a_simulator_refuses_them():
    with pytest.raises(ModelError) as info:
        bngsim.Simulator(
            bngsim.Model.from_net(f"{REFUSED}.net"), method="nf", xml_path=f"{REFUSED}.xml"
        )
    message = str(info.value)
    assert "local functions read on one reactant beside another" in message
    for rule in REFUSED_RULES:
        assert f"'{rule}'" in message


def test_a_session_refuses_them():
    with pytest.raises(ModelError, match="beside another the rule does not change"):
        NfsimSession(f"{REFUSED}.xml")


def test_nfsim_runs_the_rules_beside_them_as_the_network_does():
    expected = _network(RUNS)
    means = _means(RUNS, "nf")
    for pool in RUNNING_POOLS:
        assert means[pool] == pytest.approx(expected[pool], abs=BAND), pool


def test_what_the_refusal_keeps_out(monkeypatch):
    """With the check lifted, NFsim runs each refused rule faster by the matches
    its catalyst complex holds: 2k on a homodimer, 3k on the ring, and k where
    the complex holds one. When this fails because the rules run at k, NFsim
    counts the reactant per complex and the refusal can go."""
    monkeypatch.setattr(checks, "local_functions_beside_a_context_reactant", lambda _: [])
    means = _means(REFUSED, "nf")
    for pool, matches in REFUSED_RULES.values():
        left = X0 * math.exp(-matches * RATE * T_END)
        q = left / X0
        band = 5 * math.sqrt(X0 * q * (1 - q) / len(SEEDS))
        assert means[pool] == pytest.approx(left, abs=band), (pool, matches)


def test_a_product_of_two_local_functions_is_named_and_refused():
    """``FunctionProduct("fa(x)","fb(y)")`` beside a third reactant, a
    homodimer the rule does not change. BNG2.pl writes its tags in
    ListOfArguments1 and ListOfArguments2."""
    assert local_functions_beside_a_context_reactant(PRODUCT_XML) == ["R_prod"]
    with pytest.raises(ModelError, match="'R_prod'"):
        NfsimSession(str(PRODUCT_XML))


def test_what_the_refusal_keeps_out_under_a_product(monkeypatch):
    """With the check lifted, the product rule runs at 2k on its homodimer:
    X0 exp(-1) = 1471.5 left, where once per complex leaves 2426.1."""
    monkeypatch.setattr(checks, "local_functions_beside_a_context_reactant", lambda _: [])
    left = []
    for seed in SEEDS:
        session = NfsimSession(str(PRODUCT_XML))
        session.initialize(seed)
        session.step_to(T_END)
        counts = dict(
            zip(session.get_observable_names(), session.get_observable_values(), strict=True)
        )
        left.append(float(counts["Prod"]))
        session.destroy()
    twice = X0 * math.exp(-2 * RATE * T_END)
    q = twice / X0
    band = 5 * math.sqrt(X0 * q * (1 - q) / len(SEEDS))
    assert statistics.fmean(left) == pytest.approx(twice, abs=band)


def _pattern(text: str, pid: str) -> str:
    """BNG2.pl's XML for a pattern such as ``F(d!1,e).G(d!1)``: ``!1`` a bond
    inside the pattern, ``!+`` and ``!?`` a site bound to anything."""
    molecules, ends = [], {}
    for m, mol in enumerate(text.split("."), start=1):
        name, _, inside = mol.rstrip(")").partition("(")
        comps = []
        for c, comp in enumerate([c for c in inside.split(",") if c], start=1):
            cname, _, bond = comp.partition("!")
            cid = f"{pid}_M{m}_C{c}"
            if bond.isdigit():
                ends.setdefault(bond, []).append(cid)
            bonds = "1" if bond.isdigit() else (bond or "0")
            comps.append(f'<Component id="{cid}" name="{cname}" numberOfBonds="{bonds}"/>')
        molecules.append(
            f'<Molecule id="{pid}_M{m}" name="{name}"><ListOfComponents>'
            + "".join(comps)
            + "</ListOfComponents></Molecule>"
        )
    bonds = "".join(
        f'<Bond id="{pid}_B{n}" site1="{a}" site2="{b}"/>' for n, (a, b) in ends.items()
    )
    return (
        f'<ReactantPattern id="{pid}"><ListOfMolecules>'
        + "".join(molecules)
        + f"</ListOfMolecules><ListOfBonds>{bonds}</ListOfBonds></ReactantPattern>"
    )


@pytest.mark.parametrize(
    ("catalyst", "species", "once"),
    [
        # The whole complex, of different types: one match.
        ("F(d!1).G(d!1)", "F(d!1).G(d!1)", True),
        ("F(d!1,e).G(d!1)", "F(d!1,e!2).G(d!1).F(d!3,e!2).G(d!3)", True),
        ("E(d)", "E(d!1).E(d!1)", True),
        # A type no bond touches is a complex of its own, written bare or not.
        ("E(s)", "E(s)", True),
        ("E()", "E(s)", True),
        # Two molecules of one type match the two ways round.
        ("E(d!1).E(d!1)", "E(d!1).E(d!1)", False),
        # A bond site left out, or bound to anything: the complex may hold more.
        ("F(d!1).G(d!1)", "F(d!1,e!2).G(d!1).F(d!3,e!2).G(d!3)", False),
        ("F(d!+)", "F(d!1).G(d!1)", False),
        ("F(d!?)", "F(d!1).G(d!1)", False),
        ("F()", "F(d!1).G(d!1)", False),
        # Two components of one name match the two ways round.
        ("F(d!1,d).G(d!1)", "F(d!1,d!2).G(d!1).G(d!2)", False),
    ],
)
def test_a_pattern_that_is_its_whole_complex_matches_once(catalyst, species, once):
    """``species`` is a complex of the model, which says which sites bond."""
    root = ET.fromstring(
        "<model>" + _pattern(species, "S1") + _pattern(catalyst, "RR1_RP2") + "</model>"
    )
    bondable, counts = checks._bondable_sites(root)
    pattern = root.findall("ReactantPattern")[1]
    assert checks._matches_a_complex_once(pattern, bondable, counts) is once
