"""``method="rm"`` runs a rule whose unchanged reactant is a pattern no bond
joins, as BNG2.pl's network does.

RuleMonkey 3.14.1 through 3.14.3 never fired
``A(s~0) + F().G() -> A(s~1) + F().G() k``: 4000 of 4000 substrates were left
where the network and NFsim leave 2426.1, with no error, and bngsim refused
such a rule. RuleMonkey 3.15.0 fires it once per complex that holds the
pattern, and the refusal is gone.

``tests/data/nfsim/rm_dot_context_reactant.bngl`` holds the rules that were
refused and ``..._runs.bngl`` the ones beside them that always ran. The bands
are 5 standard errors over the seeds.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, RuleMonkeySession

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
ONCE_REFUSED = DATA / "rm_dot_context_reactant"
RUNS = DATA / "rm_dot_context_reactant_runs"

X0, T_END = 4000.0, 2000.0
SEEDS = (1, 2, 3)

# pool -> how many of it the model starts with; None for a count the rule makes
ONCE_REFUSED_POOLS = dict.fromkeys(
    ["Dot", "DotFirst", "DotSame", "DotBound", "DotParts", "DotDelete", "DotFn"], X0
)
RUNNING_POOLS = {
    "Bonded": 4000.0,
    "One": 4000.0,
    "Changed": 4000.0,
    "Uni": 2000.0,
    "Only": None,
    "Deleted": 4000.0,
}


def _band(start: float | None, left: float) -> float:
    """Five standard errors of the mean of a count of *start* that each survive
    with probability left/start, or of a Poisson count of mean *left* where the
    rule makes the molecules."""
    if start is None:
        return 5 * math.sqrt(left / len(SEEDS))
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


def _session_means(base: Path) -> dict[str, float]:
    runs: dict[str, list[float]] = {}
    with RuleMonkeySession(f"{base}.xml") as session:
        for seed in SEEDS:
            session.initialize(seed=seed)
            r = session.simulate(0.0, T_END, n_points=2)
            for name in r.observable_names:
                runs.setdefault(name, []).append(float(r.observables[name][-1]))
    return {name: statistics.fmean(values) for name, values in runs.items()}


def _check(means: dict[str, float], expected: dict[str, float], pools: dict) -> None:
    assert set(pools) == set(expected)
    for pool, start in pools.items():
        if start is not None:
            assert 0.05 * start < expected[pool] < 0.95 * start, pool
        assert expected[pool] > 1000, pool
        assert means[pool] == pytest.approx(expected[pool], abs=_band(start, expected[pool])), pool


def test_the_network_runs_every_rule():
    """The reference: each once-refused rule at k per substrate and catalyst
    complex, X0 exp(-0.5) left."""
    left = _network(ONCE_REFUSED)
    for pool in ONCE_REFUSED_POOLS:
        assert left[pool] == pytest.approx(X0 * math.exp(-0.5), rel=1e-6), pool


def test_rulemonkey_runs_the_rules_it_never_fired():
    """The dot pattern second, first, of two molecules of one type, with a site
    bound to anything, of two bonded pairs, beside a reactant the rule deletes,
    and at a function rate."""
    _check(_means(ONCE_REFUSED, "rm"), _network(ONCE_REFUSED), ONCE_REFUSED_POOLS)


def test_a_session_runs_them_too():
    _check(_session_means(ONCE_REFUSED), _network(ONCE_REFUSED), ONCE_REFUSED_POOLS)


@pytest.mark.skipif(not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in")
def test_nfsim_runs_them_as_the_network_does():
    _check(_means(ONCE_REFUSED, "nf"), _network(ONCE_REFUSED), ONCE_REFUSED_POOLS)


def test_rulemonkey_runs_the_rules_beside_them():
    """A bond of the pattern between the molecules, one molecule, a dot pattern
    the rule changes, one as the only reactant (changed, and not), and one
    whose whole species the rule deletes."""
    _check(_means(RUNS, "rm"), _network(RUNS), RUNNING_POOLS)


def test_rulemonkey_refuses_three_reactants_with_a_pattern_in_pieces():
    """With three reactants RuleMonkey's own load refuses the rule, whether it
    changes the pattern or not."""
    with pytest.raises(ModelError, match="3 reactant patterns, one of them a disconnected"):
        RuleMonkeySession(str(DATA / "rm_dot_three_reactants.xml"))
