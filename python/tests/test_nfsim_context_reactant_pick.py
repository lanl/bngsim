"""NFsim picks a reactant the rule does not change once per complex.

BioNetGen counts a reactant pattern the rule does not change once per complex:
every match in one complex gives the same reaction. NFsim v2.0.2 counts it that
way in the rule's rate, but picked it once per match when the rule fired. The
two agree until a pick can be rejected at fire time: the pick lands on the
other reactant's own complex, or fails an include_reactants or
exclude_reactants filter. Then a complex holding more matches is picked, and
rejected, more often than its count allows, and the rule runs at the wrong
rate. bngsim carries a fix (bngsim/carry-pick-as-the-rate-counts in
``scripts/vendor_nfsim.py``) that picks once per complex in the default
reaction classes, as NFsim's RuleMonkey-compatible path already did.

``tests/data/nfsim/context_reactant_pick_once_per_complex.bngl`` holds each case
twice, under a local function (``*Fn``) and an elementary rate (``*Ele``);
v2.0.2 ran the elementary twins wrong as well. Its network would hold
2^30 species, so the expectations are closed forms, which RuleMonkey matches
(``test_rulemonkey_context_reactant.py``):

- Dimer: 30 substrates on a homodimer catalyst beside one free catalyst turn
  over at k, leaving 30 exp(-1) = 11.04 at t = 1. Picked once per match, the
  pick lands on the substrate's own complex 2 times in 3: 30 exp(-2/3) = 15.4
  left.
- Ring: 20 substrates on a ring of four catalysts beside one free catalyst,
  20 exp(-1) = 7.36. Picked once per match, 4 times in 5: 20 exp(-2/5) = 13.4
  left.
- Excl, Incl: 4000 free substrates beside 10 rings of two catalysts and 10
  rings of three, with a filter that keeps the rings of two, 4000 exp(-0.5) =
  2426.1. Picked once per match, the filter keeps 20 of 50 picks where it
  should keep 10 of 20: 4000 exp(-0.4) = 2681 left.
- Tag: the local function read on the catalyst, four rings of three with 15
  substrates each, 15 exp(-1) = 5.52 per ring. Drawn over every match in the
  tree, ring p ran slow and ring s fast: 7.5 and 3.9 left.

The means are over 60 seeds and the bands 5 standard errors.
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
    / "context_reactant_pick_once_per_complex.xml"
)
T_END = 1.0
SEEDS = range(1, 61)

# pool -> (substrates at t = 0, the fraction left at T_END)
POOLS = {
    "DimerFn": (30, math.exp(-1.0)),
    "DimerEle": (30, math.exp(-1.0)),
    "RingFn": (20, math.exp(-1.0)),
    "RingEle": (20, math.exp(-1.0)),
    "ExclFn": (4000, math.exp(-0.5)),
    "ExclEle": (4000, math.exp(-0.5)),
    "InclFn": (4000, math.exp(-0.5)),
    "InclEle": (4000, math.exp(-0.5)),
    "Tag_p": (15, math.exp(-1.0)),
    "Tag_q": (15, math.exp(-1.0)),
    "Tag_r": (15, math.exp(-1.0)),
    "Tag_s": (15, math.exp(-1.0)),
}


@functools.cache
def _means() -> dict[str, float]:
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        session = NfsimSession(str(XML))
        session.initialize(seed)
        session.step_to(T_END)
        counts = dict(
            zip(session.get_observable_names(), session.get_observable_values(), strict=True)
        )
        session.destroy()
        for pool in POOLS:
            runs.setdefault(pool, []).append(float(counts[pool]))
    return {pool: statistics.fmean(v) for pool, v in runs.items()}


@pytest.mark.parametrize("pool", list(POOLS))
def test_nfsim_runs_each_pool_at_the_rate_it_counts(pool: str) -> None:
    n0, survive = POOLS[pool]
    band = 5 * math.sqrt(n0 * survive * (1 - survive) / len(SEEDS))
    assert _means()[pool] == pytest.approx(n0 * survive, abs=band)
