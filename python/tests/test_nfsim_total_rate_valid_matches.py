"""A TotalRate rule fires at its stated rate whenever one of its matches can fire.

A TotalRate rule states its whole propensity: the rate constant while at least
one of its matches can fire, 0 when none can. Before NFsim v2.0.2 such a rule
picked among all of its matches and dropped a pick that could not fire, so it
ran at the stated rate times the fraction of matches that could fire, with no
error (RuleWorld/nfsim#199). v2.0.2, now vendored, picks among the matches that
can fire. ``tests/data/nfsim/total_rate_valid_matches.bngl`` holds both of the
issue's cases:

``unbind`` breaks A.B dimers at a total rate of 5. Ninety of the 100 dimers are
rings that one bond cannot split into the two products ``+`` asks for, so only
the 10 linear ones can fire. Free A at t = 1 is then min(N, 10) for N Poisson
with mean 5, which is 4.98 on average. Before v2.0.2 it was 0.51.

``dimerize`` pairs C at a total rate of 1. With two C, the only pair that can
fire is the two of them, since a C may not pair with itself, so both stay free
until t with probability exp(-t): free C at t = 1 is 0.74 on average. Before
v2.0.2 it was 1.25.

Each test averages 400 seeds and allows five standard errors, from the exact
variance of the count.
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

XML = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "data"
    / "nfsim"
    / "total_rate_valid_matches.xml"
)

T_END = 1.0
SEEDS = range(1, 401)


def _capped_poisson_moments(lam: float, cap: int) -> tuple[float, float]:
    """Mean and variance of min(N, cap) for N Poisson with mean ``lam``."""
    p = [math.exp(-lam) * lam**k / math.factorial(k) for k in range(cap)]
    tail = 1.0 - sum(p)
    mean = sum(k * pk for k, pk in enumerate(p)) + cap * tail
    second = sum(k * k * pk for k, pk in enumerate(p)) + cap * cap * tail
    return mean, second - mean * mean


def _free_a_moments() -> tuple[float, float]:
    # 10 linear dimers break at a total rate of 5 until none is left
    return _capped_poisson_moments(5.0 * T_END, 10)


def _free_c_moments() -> tuple[float, float]:
    # both C stay free with probability exp(-t), else none is
    p = math.exp(-1.0 * T_END)
    return 2.0 * p, 4.0 * p * (1.0 - p)


@pytest.fixture(scope="module")
def final_counts() -> dict[str, list[float]]:
    counts: dict[str, list[float]] = {"FreeA": [], "FreeC": []}
    for seed in SEEDS:
        with NfsimSession(str(XML)) as session:
            session.initialize(seed=seed)
            result = session.simulate(0.0, T_END, 2)
            for name, values in counts.items():
                values.append(float(result.observables[name][-1]))
    return counts


@pytest.mark.parametrize(
    "observable, moments",
    [("FreeA", _free_a_moments()), ("FreeC", _free_c_moments())],
    ids=["unbind_rings_cannot_fire", "dimerize_no_self_pair"],
)
def test_the_rule_runs_at_its_stated_total_rate(final_counts, observable, moments):
    mean, variance = moments
    got = statistics.fmean(final_counts[observable])
    se = math.sqrt(variance / len(SEEDS))
    assert abs(got - mean) < 5.0 * se, (
        f"{observable} at t = {T_END:g} averaged {got:.3f} over {len(SEEDS)} seeds; "
        f"the stated total rate gives {mean:.3f} (standard error {se:.3f}). A value "
        "far below it for FreeA, or above it for FreeC, means the rule picked among "
        "matches that cannot fire and dropped those picks."
    )
