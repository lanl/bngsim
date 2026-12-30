"""Two instants a hair apart, one of which the run finds by integrating (issue #2060).

Where a state crosses a threshold just before or just after an event, which of the two comes first
decides the sensitivities. The held engine finds the crossing on the trajectory it integrates, so
it orders the two as that trajectory does: right where the crossing is known better than the gap,
at any tolerance, and by chance where it is not (contract D15). The engine before it refused such
a run where it could tell. The user guide's answer is a tighter tolerance, and these are the
models of that engine's tests (issues #945, #1025) run at one.

The expected values are closed forms.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

TIMES = [float(t) for t in np.linspace(0.0, 7.5, 16)]
A, Q = 2.0, 0.7

#: V = sin(t) falls through -d just after pi, where the event halves X = a*t. W gathers q*X from
#: the crossing on.
SINE = (
    "species X, W, V; X = 0; W = 0; V = 0; a = 2; q = 0.7; tau = {tau!r}\n"
    "J0: -> X; a\nJv: -> V; cos(time)\nJ2: -> W; piecewise(q*X, V <= -{d}, 0)\n"
    "E1: at (time >= tau): X = 0.5*X\n"
)
#: V = 2*t rises through c beside the event at 3.
LINE = (
    "species X, W, V; X = 0; W = 0; V = 0; a = 2; q = 0.7; tau = 3; c = {c!r}\n"
    "J0: -> X; a\nJv: -> V; 2\nJ2: -> W; piecewise(q*X, V >= c, 0)\n"
    "E1: at (time >= tau): X = 0.5*X\n"
)


def _column(text: str, rtol: float) -> np.ndarray:
    """dW/dtau at each of TIMES."""
    model = bngsim.Model.from_antimony_string(text)
    result = bngsim.Simulator(model, sensitivity_params=["tau"]).run(
        sample_times=TIMES, rtol=rtol, atol=rtol * 1e-2
    )
    return np.asarray(result.sensitivities)[:, list(result.species_names).index("W"), 0]


@pytest.mark.parametrize("d", [2e-5, 5e-6, 5e-7, 1e-8])
def test_a_state_that_crosses_just_after_the_event(d):
    """The event halves X at tau = pi, before W starts to gather at pi + asin(d), and W gathers
    while V is below -d, to 2*pi - asin(d). X there is a*(t - tau/2), so each step of tau takes
    a/2 from it: dW/dtau = -q*a/2*(pi - 2*asin(d)). With the crossing first it is about 0."""
    truth = -Q * A / 2 * (math.pi - 2 * math.asin(d))
    assert _column(SINE.format(d=d, tau=math.pi), 1e-10)[-1] == pytest.approx(truth, rel=1e-6)


@pytest.mark.parametrize("off", [-1e-6, -1e-8, 1e-8, 1e-6])
def test_a_state_that_crosses_on_either_side_of_the_event(off):
    """V crosses at 3 + off/2. W gathers q*X from there: from the event on, at a*(t - tau/2),
    where the crossing comes after it; and q*a*t between the two, where it comes before. So
    dW/dtau at t = 7.5 is -q*a/2*4.5 with the event first, and with the crossing first the
    q*a*tau/2 that the halving takes later is gathered too: -q*a/2*4.5 + q*a*tau/2."""
    truth = -Q * A / 2 * 4.5 + (Q * A * 3 / 2 if off < 0 else 0)
    assert _column(LINE.format(c=6 + off), 1e-11)[-1] == pytest.approx(truth, abs=1e-5)


def test_at_a_loose_tolerance_the_order_is_that_of_the_run():
    """Not a promise about which: at rtol 1e-4 the crossing is known to no better than 1e-4, and
    the column is one of the two orders'. It is why the guide says to tighten the tolerance."""
    got = _column(SINE.format(d=5e-7, tau=math.pi), 1e-4)[-1]
    first = -Q * A / 2 * math.pi
    assert min(abs(got - first), abs(got)) < 0.01
