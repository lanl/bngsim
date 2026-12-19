"""Issue #1955: NFsim counted a reactant beside a local function once per match.

BNG2.pl's network counts a reactant a rule does not change once per complex.
NFsim does on an elementary rule, and on a rule whose rate is a local function
for the reactant the function is read on. On 1c45c85 the reactant beside it was
counted once per match (RuleWorld/nfsim#156), so
``%x:A(s~0) + E(d!1).E(d!1) -> A(s~1) + E(d!1).E(d!1) f(x)`` ran at 2k on
homodimers and at 3k on a ring of three under ``method="nf"``, with no error,
and bngsim refused such a rule. NFsim v2.0.2 counts it once per complex, and
the refusal is gone: these tests hold NFsim to the network on every rule it
covered.

``tests/data/nfsim/local_function_context_reactant.bngl`` holds the rules that
were refused and ``..._runs.bngl`` the ones beside them that NFsim always ran
as the network does. ``test_rulemonkey_context_reactant.py`` runs the formerly
refused rules on RuleMonkey. Every pool starts at X0 = 4000 substrates with
E0 = 10 catalyst complexes and k E0 = 2.5e-4 per substrate, so the network
leaves X0 exp(-0.5) = 2426.1 at t = 2000. Each test averages three seeds; the
bands are 5 standard errors (89 substrates), and a rule at 2k leaves 1471.5, 53
standard errors below.

NFsim v2.0.2 counted the reactant beside the function once per complex in the
rule's rate, but once per match when it drew the reactant the function is read
on, so the rule ran at the right total rate on the wrong molecules where the
function differs between them. bngsim carries a fix, and
``..._varying.bngl`` holds that case to the network.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import NfsimSession

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
FORMERLY_REFUSED = DATA / "local_function_context_reactant"
RUNS = DATA / "local_function_context_reactant_runs"
VARYING = DATA / "local_function_context_reactant_varying"
# No network: BNG2.pl generates none for a FunctionProduct law.
PRODUCT_XML = DATA / "local_function_product_context_reactant.xml"

X0, RATE, T_END = 4000.0, 2.5e-4, 2000.0
SEEDS = (1, 2, 3)
SURVIVE = math.exp(-RATE * T_END)
BAND = 5 * math.sqrt(X0 * SURVIVE * (1 - SURVIVE) / len(SEEDS))

# rule -> (its pool, the matches its catalyst complex holds)
FORMERLY_REFUSED_RULES = {
    "R_dor_sub": ("DorSub", 2),
    "R_dor_ring": ("DorRing", 3),
    "R_plus_dor": ("PlusDor", 2),
    "R_het_twice": ("HetTwice", 2),
    # One match: the pattern, F(d!+), does not say what else its complex holds.
    "R_het_part": ("HetPart", 1),
}
RUNNING_POOLS = ["Basic", "PlusEle", "DorCat", "DorAsym", "Mono", "Trans"]

# ..._varying.bngl: each pool's substrates of kinds a, b and c, at the rate
# k*w*E0 the local function gives them, with k*E0 = 2.5e-4 as above.
KINDS = {"a": (2000.0, 0.4), "b": (1200.0, 1.4), "c": (800.0, 2.9)}
VARYING_POOLS = ["Dimer", "Ring", "EFE", "Whole", "Mono"]


def _kind_band(n0: float, survive: float) -> float:
    """5 standard errors of the mean of len(SEEDS) runs."""
    return 5 * math.sqrt(n0 * survive * (1 - survive) / len(SEEDS))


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
    """Control: the reference. BNG2.pl's network gives every formerly refused
    rule and every running one but Trans the same rate; Trans's catalyst spends
    a moment split, and its pool is read off the network, not off exp(-0.5)."""
    refused, runs = _network(FORMERLY_REFUSED), _network(RUNS)
    for pool, _ in FORMERLY_REFUSED_RULES.values():
        assert refused[pool] == pytest.approx(X0 * SURVIVE, rel=1e-6), pool
    for pool in RUNNING_POOLS:
        rel = 2e-3 if pool == "Trans" else 1e-6
        assert runs[pool] == pytest.approx(X0 * SURVIVE, rel=rel), pool


def test_nfsim_runs_the_rules_beside_them_as_the_network_does():
    """An elementary rate, the function read on the catalyst, a catalyst written
    as its whole complex of different types, one of a single free molecule, and
    a second reactant the rule changes."""
    expected = _network(RUNS)
    means = _means(RUNS, "nf")
    for pool in RUNNING_POOLS:
        assert means[pool] == pytest.approx(expected[pool], abs=BAND), pool


def test_nfsim_runs_each_formerly_refused_rule_at_k():
    """NFsim runs each rule at k, as the network does. On 1c45c85 it ran each
    one faster by the matches its catalyst complex holds: 2k on a homodimer, 3k
    on the ring, and k where the complex holds one. When this fails, a refresh
    has brought that count back, and the refusal has to come back with it."""
    means = _means(FORMERLY_REFUSED, "nf")
    for pool, matches in FORMERLY_REFUSED_RULES.values():
        assert means[pool] == pytest.approx(X0 * SURVIVE, abs=BAND), (pool, matches)


def test_a_product_of_two_local_functions_runs_at_k():
    """``FunctionProduct("fa(x)","fb(y)")`` beside a third reactant, a
    homodimer the rule does not change (BNG2.pl writes its tags in
    ListOfArguments1 and ListOfArguments2). It runs at k on its homodimer,
    leaving X0 exp(-0.5) = 2426.1, where on 1c45c85 it ran at 2k and left
    1471.5."""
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
    assert statistics.fmean(left) == pytest.approx(X0 * SURVIVE, abs=BAND)


def test_the_network_runs_each_kind_at_its_own_rate():
    """Control: the reference for the next test. BNG2.pl's network keeps
    N exp(-k E0 w t) of each kind: 1637.5, 595.9 and 187.7 at t = 2000."""
    expected = _network(VARYING)
    for pool in VARYING_POOLS:
        for kind, (n0, w) in KINDS.items():
            assert expected[f"{pool}_{kind}"] == pytest.approx(
                n0 * math.exp(-RATE * w * T_END), rel=1e-6
            ), (pool, kind)


def test_nfsim_draws_each_kind_at_its_own_rate():
    """A local function that differs between substrates, read on the
    substrate, beside a catalyst whose complex holds two or three matches.
    v2.0.2 scaled the draw by the catalyst's matches where the rate counts its
    complexes, so at any moment only the first half or third of the tree that
    holds the substrates' weights could be drawn: it kept 257 to 304 of kind c
    where the network keeps 187.7 (z = +10 to +17), and 1494 to 1564 of kind a
    where the network keeps 1637.5. Mono's catalyst holds one match, and ran as
    the network does all along."""
    expected = _network(VARYING)
    means = _means(VARYING, "nf")
    for pool in VARYING_POOLS:
        for kind, (n0, w) in KINDS.items():
            name = f"{pool}_{kind}"
            band = _kind_band(n0, math.exp(-RATE * w * T_END))
            assert means[name] == pytest.approx(expected[name], abs=band), name
