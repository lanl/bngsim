"""Issue #1730: the second solve of a burst-free Newton result that stopped short.

A Newton solve with no integration first is accepted under ``tol`` wherever
KINSOL ends. Under ``criterion="scaled"``, a result more than one tolerance
from its root (``newton_distance`` above 1) is solved once more from where it
stopped, and the second answer is kept only if it is within tolerance of its
root or nearer than the first. test_steady_states_merge_distance.py has the
start the issue reports, which the second solve puts on its root. These are the
starts where the second solve does not reach a root, on tcr_signaling.net (37
species, in the benchmark corpus): draws of ``steady_states(n_starts=60,
seed=1)`` on macOS arm64, written out so that no platform's sampler is asked.

The bounds are between what the solve returns and what it returned with the
rule under test taken out, measured by building each variant:

* draw 42, the second answer farther than the first: 338.5 tolerances from the
  root, 682.0 where the second answer is always kept;
* draw 17, a second solve with no polish: 583.6, and 611.1 where the second
  solve is KINSOL alone.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import pytest

_NETS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "models" / "net" / "curated"

_DRAW_42 = [
    0.00018874685440475403,
    1.8203521436912615e-12,
    24551.144740831376,
    5418.85544791547,
    99970.03963208741,
    180456.60936533115,
    114114.16496454844,
    1937.2379360397001,
    98062.76206396027,
    44069.09825774688,
    35498.10340037402,
    20432.7983418792,
    582.8787421798097,
    299144.14684855944,
    272.97440926060324,
    0.0003675289400809394,
    6.341196265827575e-13,
    0.18720846890482484,
    1.9424626015348886e-08,
    0.039075811637895086,
    1.811279901568601e-12,
    8.70472265849087,
    4.342930904467416e-10,
    0.9449768936593311,
    1.2710254583729756e-07,
    10.331146392264325,
    2.3675882228121724e-08,
    0.14605446653014004,
    9.393697757184776e-11,
    0.034528044428843274,
    4.8724973451888195e-08,
    0.5427678936382597,
    1.1267746313955163e-08,
    0.5440037255899368,
    6.25044370834383e-10,
    8.524959369055754,
    5.532696095428031e-10,
]

_DRAW_17 = [
    0.060669236593378285,
    1.077436082773001e-12,
    8735.00161484669,
    21235.05905438989,
    99970.29853883502,
    29020.365330709894,
    249743.89175405697,
    7066.251309313233,
    92933.74869068676,
    156.5239355522139,
    7175.443262061898,
    92668.03280238586,
    297130.44291983347,
    2407.0427527458287,
    462.51432742066913,
    0.006631791725835294,
    5.1296841490274694e-12,
    0.005187033057147406,
    1.1597639427353179e-09,
    0.23123780644341724,
    2.8280760330185333e-09,
    14.43292018993006,
    2.736993749714465e-10,
    0.017929582199693234,
    2.5683748489353114e-11,
    0.45262303721242436,
    7.217444969531751e-08,
    0.015328110049352845,
    2.3154814520786615e-08,
    1.2412450528661658,
    5.890424533667388e-11,
    0.5941766978724287,
    1.758506773054999e-08,
    9.514608517886789,
    4.123199694177769e-11,
    3.42744294414862,
    1.1742800037037059e-08,
]


def _solve(start):
    if not _NETS_DIR.is_dir():
        pytest.skip(f"benchmark net corpus not available: {_NETS_DIR}")
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(_NETS_DIR / "tcr_signaling.net")), method="ode"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (r,) = sim.steady_state_batch(
            states=[start], method="newton", newton_burst=False, certify=False
        )
    return r


def test_a_second_answer_farther_from_its_root_is_not_kept():
    r = _solve(_DRAW_42)
    assert r.converged and r.criterion == "residual"
    # Still short of a root, and reported so: converged by the residual test.
    assert 1.0 < r.newton_distance < 500.0, r.newton_distance
    # Both solves' iterations are counted, though the second's answer was not kept.
    assert r.n_steps > 200, r.n_steps


def test_the_second_solve_is_polished_as_the_first_is():
    r = _solve(_DRAW_17)
    assert r.converged and r.criterion == "residual"
    assert 1.0 < r.newton_distance < 597.0, r.newton_distance
