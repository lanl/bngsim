"""GH #519: a rate law that reads one local function over the complex and one on a molecule.

``%x::R(a!1).C(r!1,p~u)%y -> %x::R(a!1).C(r!1,p~P)%y f(x)*g(y)`` reads ``f``
with species scope (``%x`` tags the whole complex) and ``g`` with molecule
scope (``%y`` tags the C). NFsim keeps a function read with species scope
current on its species only when it is marked for that, and it marked the
function read at argument 0 instead (RuleWorld/nfsim#173, fixed upstream by
#174). BNG2.pl writes the rate law's arguments in no fixed order. When ``y``
came first, ``f`` was never marked, its value went stale as the R changed, and
the rule fired at a fraction of its rate with no error: about 5 of the 1000 C's
by t = 0.05, where about 106 should.

``tests/data/nfsim/local_function_mixed_scope.xml`` is upstream's fixture, with
``y`` first. Each R.C complex changes on its own: ``m`` and ``q`` flip at rate 1
each way, ``p~u`` goes to ``p~P`` at ``(1+m)(1+q)`` and back at 1. So the
expected counts are exact, from an 8-state Markov chain, and share no code with
NFsim. Each check averages ten seeds and allows 5 standard errors.
"""

from __future__ import annotations

import itertools
import math
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import NfsimSession
from scipy.linalg import expm

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
FIXTURE = DATA / "local_function_mixed_scope.xml"
SEEDS = range(1, 11)
TIMES = np.linspace(0.0, 0.5, 11)
OBSERVABLES = ("Cu", "CuR1", "Cuq1", "CuR1q1")
# NFsim binds the rate law's arguments to the function's by position, so the
# two lists are read and swapped together.
ARGUMENT_LISTS = (
    re.compile(
        r'<RateLaw id="RR1_RateLaw"[^>]*>\s*<ListOfArguments>\s*'
        r'(<Argument id="(\w+)"[^>]*/>)\s*(<Argument id="(\w+)"[^>]*/>)'
    ),
    re.compile(
        r'<Function id="_rateLaw1">\s*<ListOfArguments>\s*'
        r'(<Argument id="(\w+)"/>)\s*(<Argument id="(\w+)"/>)'
    ),
)

# A complex's state is (m, q, p), with p = 1 for P. Every complex starts at p~u,
# 250 in each of the four (m, q) states.
STATES = list(itertools.product((0, 1), repeat=3))


def _generator() -> np.ndarray:
    index = {s: i for i, s in enumerate(STATES)}
    q = np.zeros((len(STATES), len(STATES)))
    for m, qs, p in STATES:
        here = index[(m, qs, p)]
        q[here, index[(1 - m, qs, p)]] += 1.0
        q[here, index[(m, 1 - qs, p)]] += 1.0
        q[here, index[(m, qs, 1 - p)]] += (1 + m) * (1 + qs) if p == 0 else 1.0
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _in(observable: str, state: tuple[int, int, int]) -> bool:
    m, qs, p = state
    return {
        "Cu": p == 0,
        "CuR1": p == 0 and m == 1,
        "Cuq1": p == 0 and qs == 1,
        "CuR1q1": p == 0 and m == 1 and qs == 1,
    }[observable]


def _exact() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The mean of each observable at TIMES, and the variance of one run's count."""
    q = _generator()
    starts = [STATES.index((m, qs, 0)) for m in (0, 1) for qs in (0, 1)]
    mean = {o: np.zeros(len(TIMES)) for o in OBSERVABLES}
    var = {o: np.zeros(len(TIMES)) for o in OBSERVABLES}
    for k, t in enumerate(TIMES):
        p = expm(q * t)
        for start in starts:
            for o in OBSERVABLES:
                share = sum(p[start, j] for j, s in enumerate(STATES) if _in(o, s))
                mean[o][k] += 250 * share
                var[o][k] += 250 * share * (1 - share)
    return mean, var


def _nfsim_mean(xml: Path) -> dict[str, np.ndarray]:
    runs = []
    for seed in SEEDS:
        session = NfsimSession(xml)
        session.initialize(seed=seed)
        result = session.simulate(0.0, float(TIMES[-1]), len(TIMES))
        names = session.get_observable_names()
        runs.append(
            np.asarray(result.observables, dtype=float)[:, [names.index(o) for o in OBSERVABLES]]
        )
    mean = np.mean(runs, axis=0)
    return {o: mean[:, j] for j, o in enumerate(OBSERVABLES)}


def _arguments(text: str) -> tuple[str, str]:
    """The rule's two arguments in order, which the function lists the same way."""
    orders = []
    for pattern in ARGUMENT_LISTS:
        found = pattern.search(text)
        assert found, (
            f"the fixture no longer lists two arguments where {pattern.pattern[:30]} looks"
        )
        orders.append((found.group(2), found.group(4)))
    assert orders[0] == orders[1], f"the rate law lists {orders[0]} and the function {orders[1]}"
    return orders[0]


def _with_species_tag_first(tmp_path: Path) -> Path:
    text = FIXTURE.read_text()
    for pattern in ARGUMENT_LISTS:
        found = pattern.search(text)
        between = text[found.end(1) : found.start(3)]
        text = (
            text[: found.start(1)]
            + found.group(3)
            + between
            + found.group(1)
            + text[found.end(3) :]
        )
    out = tmp_path / "local_function_mixed_scope_x_first.xml"
    out.write_text(text)
    assert _arguments(text) == ("x", "y")
    return out


def test_the_fixture_lists_the_molecule_tag_first() -> None:
    # The order that went stale. A regenerated XML may list x first and pass
    # on the bug.
    assert _arguments(FIXTURE.read_text()) == ("y", "x")


@pytest.mark.parametrize("order", ["molecule tag first", "species tag first"])
def test_the_rule_fires_at_its_rate(order: str, tmp_path: Path) -> None:
    xml = FIXTURE if order == "molecule tag first" else _with_species_tag_first(tmp_path)
    mean, var = _exact()
    nfsim = _nfsim_mean(xml)
    for o in OBSERVABLES:
        se = np.sqrt(var[o] / len(SEEDS))
        se[0] = 1.0  # t = 0 is the seed, exact in every run
        z = (nfsim[o] - mean[o]) / se
        worst = int(np.argmax(np.abs(z)))
        assert abs(z[worst]) < 5, (
            f"{o} at t = {TIMES[worst]:g}: NFsim {nfsim[o][worst]:.1f} over {len(SEEDS)} seeds, "
            f"exact {mean[o][worst]:.1f} ({z[worst]:+.1f} standard errors)"
        )


def test_the_exact_rate_at_the_start_is_upstreams() -> None:
    # Upstream's fixture gives the rule's rate at the start as 2250: Cu + CuR1
    # + Cuq1 + CuR1q1 = 1000 + 500 + 500 + 250. The chain's slope agrees.
    q = _generator()
    dt = 1e-6
    p = expm(q * dt)
    starts = [STATES.index((m, qs, 0)) for m in (0, 1) for qs in (0, 1)]
    lost = sum(
        250 * (1 - sum(p[s, j] for j, st in enumerate(STATES) if st[2] == 0)) for s in starts
    )
    assert math.isclose(lost / dt, 2250, rel_tol=1e-4)
