"""GH #519: a local function read with molecule scope reaches every molecule of a complex.

NFsim refreshes local functions in two places by evaluating each one on a
single molecule of a complex: when setup ends and when a parameter changes
(``System::evaluateAllLocalFunctions``), and after a firing without complex
bookkeeping (``ReactionClass::fire``, one molecule of each connected set of
products). A function read with species scope sets its value on every molecule
of the complex that keeps it; a function read only with molecule scope set it
on that one molecule, and every other molecule kept the rates it had. NFsim
marked the function read at a rate law's argument 0 as read with species scope
whatever its scope, which hid the gap on main. Upstream's fix for the marking
(RuleWorld/nfsim#174; see ``test_nfsim_mixed_scope_rate_law.py``) would have
opened it, so bngsim carried a fix for the refresh first (upstream since
v2.0.3).

``tests/data/nfsim/local_function_molecule_scope_dimer.bngl`` tags one A of
each homodimer, at ``f(x) = k*Obs_Src*(1+3*Am1(x))``. Each dimer decays at half
the sum of ``f`` over its two A's, a constant rate for each kind of dimer, so
the expected counts are exact. With the marking fixed and the refresh not, the
second A of each dimer kept the rate computed before setup counted ``Obs_Src``,
0, and every dimer decayed at half its rate; after ``set_param('k')`` it kept
the old ``k``.

``tests/data/nfsim/local_function_molecule_scope_neighbor.bngl`` reads, on an
A, the B's bound to it, and a B that flips does not change the A. Run without
complex bookkeeping, with the marking fixed and the refresh not, the A kept its
old rate. Its network has one reactant in every reaction and each complex
changes on its own, so the network's ODE solution is the exact mean.

Each check averages ten seeds and allows 5 standard errors.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import NfsimSession

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
FIXTURE = DATA / "local_function_molecule_scope_dimer.xml"
NEIGHBOR = DATA / "local_function_molecule_scope_neighbor"
SEEDS = range(1, 11)
K, NEW_K = 0.1, 0.2
# Each dimer's count at the start and its rate as a multiple of k: half the sum
# of 1 + 3*Am1 over its two A's.
DIMERS = {"D00": (1000, 1.0), "D01": (2000, 2.5), "D11": (1000, 4.0)}


def _mean(segments: list[tuple[float, float, int]], new_k_at: float | None) -> dict:
    """The mean count of each dimer over SEEDS at the end of each segment."""
    ends = []
    for seed in SEEDS:
        session = NfsimSession(FIXTURE)
        session.initialize(seed=seed)
        names = session.get_observable_names()
        row = []
        for t0, t1, n in segments:
            if new_k_at is not None and t0 == new_k_at:
                session.set_param("k", NEW_K)
            values = np.asarray(session.simulate(t0, t1, n).observables, dtype=float)
            row.append(values[-1])
        ends.append(row)
    mean = np.mean(ends, axis=0)
    return {d: mean[:, names.index(d)] for d in DIMERS}


def _check(dimer: str, got: float, t: float, exposure: float) -> None:
    """``exposure`` is the integral of k up to t."""
    n0, multiple = DIMERS[dimer]
    share = math.exp(-multiple * exposure)
    se = math.sqrt(n0 * share * (1 - share) / len(SEEDS))
    z = (got - n0 * share) / se
    assert abs(z) < 5, (
        f"{dimer} at t = {t:g}: NFsim {got:.1f} over {len(SEEDS)} seeds, exact "
        f"{n0 * share:.1f} ({z:+.1f} standard errors)"
    )


def test_each_dimer_decays_at_its_rate_from_the_start() -> None:
    mean = _mean([(0.0, 1.0, 2), (1.0, 2.0, 2)], new_k_at=None)
    for dimer in DIMERS:
        for j, t in enumerate((1.0, 2.0)):
            _check(dimer, mean[dimer][j], t, K * t)


def test_a_new_k_reaches_both_molecules_of_each_dimer() -> None:
    mean = _mean([(0.0, 1.0, 2), (1.0, 2.0, 2)], new_k_at=1.0)
    for dimer in DIMERS:
        _check(dimer, mean[dimer][0], 1.0, K)
        _check(dimer, mean[dimer][1], 2.0, K + NEW_K)


@pytest.mark.parametrize("bookkeeping", [False, True], ids=["one-molecule refresh", "complexes"])
def test_a_neighbor_that_changes_reaches_the_molecule_that_reads_it(bookkeeping: bool) -> None:
    times = np.linspace(0.0, 1.0, 6)
    model = bngsim.Model.from_net(str(NEIGHBOR.with_suffix(".net")))
    ode = bngsim.Simulator(model, method="ode").run(t_span=(0.0, 1.0), n_points=len(times))
    exact = np.asarray(ode.observables)[:, list(ode.observable_names).index("Ac0")]
    runs = []
    for seed in SEEDS:
        session = NfsimSession(
            NEIGHBOR.with_suffix(".xml"), block_same_complex_binding=bookkeeping
        )
        session.initialize(seed=seed)
        result = session.simulate(0.0, 1.0, len(times))
        runs.append(np.asarray(result.observables)[:, session.get_observable_names().index("Ac0")])
    mean = np.mean(runs, axis=0)
    for t, got, want in zip(times[1:], mean[1:], exact[1:], strict=True):
        # Each of the 1000 A's is still at c~0 with probability want/1000, on its own.
        share = want / 1000
        z = (got - want) / math.sqrt(1000 * share * (1 - share) / len(SEEDS))
        assert abs(z) < 5, (
            f"Ac0 at t = {t:g}: NFsim {got:.1f} over {len(SEEDS)} seeds, network "
            f"{want:.1f} ({z:+.1f} standard errors)"
        )
