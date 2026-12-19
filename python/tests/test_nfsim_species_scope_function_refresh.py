"""A local function read over a species follows its complex past the traversal limit.

A rule tagged on a species (``%y:Es(s~0) -> Es(s~1) fs(y)``) whose local function
counts a molecule type across the tagged molecule's complex must be evaluated
again whenever a firing changes what that complex holds. NFsim v2.0.2 did that
only when a molecule the function counts was among the firing's products, and
the products are the molecules the traversal limit reaches from the reaction
center. With the counted molecule four links down a chain from the hub, an E
that left the hub kept the hub's fast rate and an E that bound the hub kept
its slow rate; NFsim's own ``-utl 50`` gave the right numbers. bngsim carries a
fix (bngsim/carry-species-scope-refresh in ``scripts/vendor_nfsim.py``): a
firing that can join or split complexes, or add or delete a molecule, evaluates
every such function again on its product complexes.

``tests/data/nfsim/species_scope_function_beyond_traversal_limit.bngl`` holds
four independent subsystems. In each the flip rate is k (0.02 + the A in E's
complex), and one event at rate q = 1 changes that count, so the fraction of E
still in s~0 at T = 2 is the closed form ``_survival`` below:

- Es0, split: 20 Es leave their hubs (0.51, then 0.01): 20 x 0.670 = 13.39.
  v2.0.2 kept 0.51 to the end, 20 exp(-1.02) = 7.21.
- Ej0, join: one free Ej binds a hub (0.01, then 0.51): 0.589. v2.0.2 kept
  0.01 to the end, exp(-0.02) = 0.980.
- Ed0, delete, and Ea0, add: the deleted or new A is itself a product, so
  v2.0.2 got these right. Controls.

Each case runs with and without complex bookkeeping (``-bscb``), which take
different branches where the functions are evaluated. RuleMonkey, a control,
gets all four right. The means are over 200 seeds and the bands 5 standard
errors.
"""

from __future__ import annotations

import functools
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
    / "species_scope_function_beyond_traversal_limit.xml"
)
T_END = 2.0
SEEDS = range(1, 201)
K, Q = 0.5, 1.0
FAST, SLOW = K * 1.02, K * 0.02


def _survival(r1: float, r2: float) -> float:
    """Fraction still in s~0 at T_END: flip rate r1 until an event at rate Q, r2 after."""
    return math.exp(-(r1 + Q) * T_END) + Q * math.exp(-r2 * T_END) * (
        1 - math.exp(-(r1 + Q - r2) * T_END)
    ) / (r1 + Q - r2)


# observable -> (E at t = 0, the fraction left at T_END)
CASES = {
    "Es0": (20, _survival(FAST, SLOW)),
    "Ej0": (1, _survival(SLOW, FAST)),
    "Ed0": (20, _survival(FAST, SLOW)),
    "Ea0": (20, _survival(SLOW, FAST)),
}


@functools.cache
def _means(engine: str) -> dict[str, float]:
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        if engine == "rm":
            session = bngsim.RuleMonkeySession(str(XML))
        else:
            session = NfsimSession(str(XML), block_same_complex_binding=engine == "nf")
        session.initialize(seed)
        session.step_to(T_END)
        counts = dict(
            zip(session.get_observable_names(), session.get_observable_values(), strict=True)
        )
        session.destroy()
        for name in CASES:
            runs.setdefault(name, []).append(float(counts[name]))
    return {name: statistics.fmean(v) for name, v in runs.items()}


def _band(name: str) -> float:
    n0, survive = CASES[name]
    return 5 * math.sqrt(n0 * survive * (1 - survive) / len(SEEDS))


@pytest.mark.parametrize("engine", ["nf", "nf-no-bscb"])
@pytest.mark.parametrize("name", ["Es0", "Ej0"])
def test_nfsim_refreshes_a_species_scope_function_past_the_traversal_limit(
    name: str, engine: str
) -> None:
    n0, survive = CASES[name]
    assert _means(engine)[name] == pytest.approx(n0 * survive, abs=_band(name))


@pytest.mark.parametrize("engine", ["nf", "nf-no-bscb"])
@pytest.mark.parametrize("name", ["Ed0", "Ea0"])
def test_nfsim_refreshes_a_species_scope_function_on_a_deleted_or_new_molecule(
    name: str, engine: str
) -> None:
    """Control."""
    n0, survive = CASES[name]
    assert _means(engine)[name] == pytest.approx(n0 * survive, abs=_band(name))


@pytest.mark.parametrize("name", list(CASES))
def test_rulemonkey_refreshes_a_species_scope_function(name: str) -> None:
    """Control."""
    n0, survive = CASES[name]
    assert _means("rm")[name] == pytest.approx(n0 * survive, abs=_band(name))
