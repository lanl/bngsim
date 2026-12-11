"""method="rm" refuses a rule RuleMonkey never fires: an unchanged reactant
whose molecules no bond of the pattern joins (issue #2290).

``A(s~0) + F().G() -> A(s~1) + F().G() k`` on complexes that hold the pattern
left 4000 of 4000 substrates on RuleMonkey 3.14.1 with no error, where
BNG2.pl's network and NFsim leave 2426.1. The same pattern runs where the rule
changes it, where a bond of the pattern joins its molecules, and as the only
reactant.

``tests/data/nfsim/rm_dot_context_reactant.bngl`` holds the rules that are
refused and ``..._runs.bngl`` the ones beside them that RuleMonkey runs as the
network does. X0 = 4000 substrates; the bands are 5 standard errors over three
seeds.
"""

from __future__ import annotations

import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, RuleMonkeySession
from bngsim import _network_free_checks as checks
from bngsim._network_free_checks import _joined_by_its_bonds, unbonded_context_reactants

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
REFUSED = DATA / "rm_dot_context_reactant"
RUNS = DATA / "rm_dot_context_reactant_runs"

X0, T_END = 4000.0, 2000.0
SEEDS = (1, 2, 3)

# rule -> its pool
REFUSED_RULES = {
    "R_dot": "Dot",
    "R_dot_first": "DotFirst",
    "R_dot_same": "DotSame",
    "R_dot_bound": "DotBound",
    "R_dot_parts": "DotParts",
    "R_dot_delete": "DotDelete",
    "R_dot_fn": "DotFn",
}
# pool -> how many of it the model starts with
RUNNING_POOLS = {"Bonded": 4000.0, "One": 4000.0, "Changed": 4000.0, "Uni": 2000.0}


def _band(start: float, left: float) -> float:
    """Five standard errors of the mean of a count of *start* that each survive
    with probability left/start."""
    q = left / start
    return 5 * math.sqrt(start * q * (1 - q) / len(SEEDS))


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
    return {name: statistics.fmean(values) for name, values in runs.items()}


def test_the_network_runs_every_rule():
    """The reference: each refused rule at k per substrate and catalyst complex,
    X0 exp(-0.5) left."""
    left = _network(REFUSED)
    for pool in REFUSED_RULES.values():
        assert left[pool] == pytest.approx(X0 * math.exp(-0.5), rel=1e-6), pool


def test_the_rules_are_named():
    assert unbonded_context_reactants(f"{REFUSED}.xml") == list(REFUSED_RULES)


def test_the_rules_beside_them_are_not():
    assert unbonded_context_reactants(f"{RUNS}.xml") == []


def test_a_file_that_does_not_parse_names_nothing(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<sbml><model>")
    assert unbonded_context_reactants(bad) == []
    assert unbonded_context_reactants(tmp_path / "absent.xml") == []


def test_a_simulator_refuses_them():
    model = bngsim.Model.from_net(f"{REFUSED}.net")
    for method in ("rm", "nf_exact"):
        with pytest.raises(ModelError) as caught:
            bngsim.Simulator(model, method=method, xml_path=f"{REFUSED}.xml")
        message = str(caught.value)
        for rule in REFUSED_RULES:
            assert f"'{rule}'" in message
        assert "F(d!1).G(d!1)" in message
        assert "method='nf'" in message


def test_a_session_refuses_them():
    with pytest.raises(ModelError, match="'R_dot'"):
        RuleMonkeySession(f"{REFUSED}.xml")


@pytest.mark.skipif(not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in")
def test_nfsim_runs_them_as_the_network_does():
    """Where the refusal sends the model."""
    expected = _network(REFUSED)
    means = _means(REFUSED, "nf")
    for pool in REFUSED_RULES.values():
        assert means[pool] == pytest.approx(expected[pool], abs=_band(X0, expected[pool])), pool


def test_rulemonkey_runs_the_rules_beside_them():
    """A bond of the pattern between the molecules, one molecule, a dot pattern
    the rule changes, and a dot pattern as the only reactant."""
    expected = _network(RUNS)
    means = _means(RUNS, "rm")
    for pool, start in RUNNING_POOLS.items():
        assert 0.05 * start < expected[pool] < 0.95 * start, pool
        assert means[pool] == pytest.approx(expected[pool], abs=_band(start, expected[pool])), pool


def test_what_the_refusal_keeps_out(monkeypatch):
    """With the check lifted, RuleMonkey fires none of the refused rules: every
    substrate is left. This fails when a vendored RuleMonkey fires them, which
    is when the refusal goes."""
    monkeypatch.setattr(checks, "unbonded_context_reactants", lambda _: [])
    session = RuleMonkeySession(f"{REFUSED}.xml")
    session.initialize(1)
    session.step_to(T_END)
    left = dict(zip(session.get_observable_names(), session.get_observable_values(), strict=True))
    session.destroy()
    for pool in REFUSED_RULES.values():
        assert left[pool] == X0, pool


def _pattern(bonds: list[tuple[str, str]], molecules: dict[str, list[str]]) -> ET.Element:
    """A ReactantPattern of *molecules* (id -> component ids) and *bonds*."""
    mols = "".join(
        f'<Molecule id="{mid}" name="M"><ListOfComponents>'
        + "".join(f'<Component id="{cid}" name="c" numberOfBonds="?"/>' for cid in comps)
        + "</ListOfComponents></Molecule>"
        for mid, comps in molecules.items()
    )
    listed = "".join(
        f'<Bond id="b{i}" site1="{a}" site2="{b}"/>' for i, (a, b) in enumerate(bonds)
    )
    return ET.fromstring(
        f'<ReactantPattern id="P"><ListOfMolecules>{mols}</ListOfMolecules>'
        f"<ListOfBonds>{listed}</ListOfBonds></ReactantPattern>"
    )


THREE = {"P_M1": ["P_M1_C1"], "P_M2": ["P_M2_C1", "P_M2_C2"], "P_M3": ["P_M3_C1"]}


@pytest.mark.parametrize(
    ("bonds", "molecules", "joined"),
    [
        ([], {"P_M1": ["P_M1_C1"]}, True),
        ([], {"P_M1": [], "P_M2": []}, False),
        ([("P_M1_C1", "P_M2_C1")], {"P_M1": ["P_M1_C1"], "P_M2": ["P_M2_C1"]}, True),
        # A chain of three, the bonds listed in either order.
        ([("P_M1_C1", "P_M2_C1"), ("P_M2_C2", "P_M3_C1")], THREE, True),
        ([("P_M2_C2", "P_M3_C1"), ("P_M1_C1", "P_M2_C1")], THREE, True),
        # Two of three bonded, the third beside them.
        ([("P_M1_C1", "P_M2_C1")], THREE, False),
        # A bond from a molecule to itself joins nothing.
        ([("P_M2_C1", "P_M2_C2")], {"P_M1": ["P_M1_C1"], "P_M2": ["P_M2_C1", "P_M2_C2"]}, False),
    ],
)
def test_a_pattern_is_joined_by_the_bonds_it_names(bonds, molecules, joined):
    assert _joined_by_its_bonds(_pattern(bonds, molecules)) is joined
