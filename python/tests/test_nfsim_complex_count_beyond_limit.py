"""A per-complex count stays right when complexes split or merge past NFsim's
traversal limit.

BNG gives a reactant pattern that a rule never changes one reaction per
complex, however many of its molecules match, so ``act: R(p!+) -> R(p!+) +
Y()`` fires at k_act for each complex that holds an R. NFsim counts such a
reactant by the distinct complexes its matches sit in. After a firing it looks
for the matches the firing may have changed only within the traversal limit
less one bonds of the molecules it changed, so a split or merge farther than
that from an R left act's rate at the old count until act next fired
(RuleWorld/nfsim#116). NFsim v2.0.2 refreshes such rules after every split or
merge. bngsim carries a change that stops counts made after a refresh from
sorting the whole list again until a merge involves the matched molecule type
(``scripts/vendor_nfsim.py``); the merge case is the one that change must not
miss.

``complex_count_split_beyond_limit`` is one chain of ten P with an R at each
end, which splits in the middle at rate 100, five bonds from either R: act runs
at 0.1 until the split and at 0.2 after. ``complex_count_merge_beyond_limit`` is
two chains of five P, each with an R at one end, whose far ends bind at rate
10: act runs at 0.2 until the merge and at 0.1 after. The expected count of Y at
t = 10 is exact; Y is Poisson to within the spread of one exponential waiting
time, so its variance is its mean. Each test averages 400 seeds and allows five
standard errors. Before v2.0.2 the split gave 1.40 against 2.00 and the merge
1.41 against 1.01, more than seven standard errors off.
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

T_END = 10.0
SEEDS = range(1, 401)
K_ACT = 0.1


def _split_mean() -> float:
    # one complex until the split at rate 100, two after
    k = 100.0
    return K_ACT * (2 * T_END - (1 - math.exp(-k * T_END)) / k)


def _merge_mean() -> float:
    # two complexes until the merge at rate 10, one after
    k = 10.0
    return K_ACT * (T_END + (1 - math.exp(-k * T_END)) / k)


CASES = {
    "split": (DATA / "complex_count_split_beyond_limit.xml", _split_mean(), 3),
    "merge": (DATA / "complex_count_merge_beyond_limit.xml", _merge_mean(), 2),
}


@pytest.mark.parametrize("case", CASES)
def test_the_change_is_past_the_traversal_limit(case):
    """Five bonds lie between the bond that changes and either R; a limit of 3
    looks two bonds out, a limit of 2 one."""
    from bngsim._bngsim_core import NfsimSimulator

    xml, _, limit = CASES[case]
    assert NfsimSimulator(str(xml)).automatic_traversal_limit() == limit


@pytest.mark.parametrize("case", CASES)
def test_act_counts_the_complexes_there_are(case):
    xml, mean, _ = CASES[case]
    counts = []
    for seed in SEEDS:
        with NfsimSession(str(xml)) as nf:
            nf.initialize(seed=seed)
            counts.append(float(nf.simulate(0, T_END, n_points=2).observables["Yn"][-1]))
    band = 5 * math.sqrt(mean / len(SEEDS))
    assert statistics.fmean(counts) == pytest.approx(mean, abs=band)
