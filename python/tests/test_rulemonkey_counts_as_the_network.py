"""``method="rm"`` counts and fires as BioNetGen's network does, on shapes
RuleMonkey 3.14.3 ran wrong with no error and 3.15.0 runs right.

``tests/data/nfsim/rm_counts_as_the_network.bngl`` gives each shape molecule
types of its own, and its header lists what 3.14.3 gave for each: 0 for eight
of the eleven. The network's ODE is the reference. Of 400 stochastic runs of
the network, no mean is more than 2.2 standard errors from it.

``traversal_dot_far.bngl`` is there for another reason (NFsim's traversal
limit) and has a rule whose changed reactant is two molecules joined only by a
dot, six bonds apart. RuleMonkey 3.14.3 missed the flips of the far one: 22.1
phosphorylated at t = 10 for the network's 60.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
SHAPES = DATA / "rm_counts_as_the_network"
FAR = DATA / "traversal_dot_far"
T_END = 10.0
SEEDS = range(1, 21)

# observable -> the standard deviation of one run, over 400 runs of the network
# (rounded up). 0 is a count that never moves.
SHAPES_SD = {
    "Afree": 15,
    "NoR": 17,
    "AnyR": 0,
    "ZfromR": 2.3,
    "D11": 21,
    "Pchoice": 7.5,
    "Edot": 11,
    "Pdot": 5.1,
    "Hp": 0,
    "H1": 11,
    "Xleft": 9.5,
    "Wmade": 10,
}
FAR_SD = {"AP": 7, "Bt1": 7.5}


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")


def _network(stem: Path) -> dict[str, float]:
    sim = bngsim.Simulator(bngsim.Model.from_net(f"{stem}.net"), method="ode")
    r = sim.run(t_span=(0, T_END), n_points=2, rtol=1e-10, atol=1e-10)
    return {name: float(r.observables[name][-1]) for name in r.observable_names}


def _runs(stem: Path, how: str) -> list[bngsim.Result]:
    if how == "simulator":
        sim = bngsim.Simulator(
            bngsim.Model.from_net(f"{stem}.net"), method="rm", xml_path=f"{stem}.xml"
        )
        return [sim.run(t_span=(0, T_END), n_points=2, seed=seed) for seed in SEEDS]
    results = []
    with bngsim.RuleMonkeySession(f"{stem}.xml") as session:
        for seed in SEEDS:
            session.initialize(seed=seed)
            results.append(session.simulate(0.0, T_END, n_points=2))
    return results


@pytest.mark.parametrize("how", ["simulator", "session"])
@pytest.mark.parametrize(
    ("stem", "spread"), [(SHAPES, SHAPES_SD), (FAR, FAR_SD)], ids=["shapes", "dot-far"]
)
def test_the_mean_is_the_networks(stem, spread, how):
    want = _network(stem)
    assert set(want) == set(spread)
    runs = _runs(stem, how)
    for name, sd in spread.items():
        mean = statistics.fmean(float(r.observables[name][-1]) for r in runs)
        band = 5 * sd / math.sqrt(len(runs))
        assert mean == pytest.approx(want[name], abs=band or 1e-6), name
