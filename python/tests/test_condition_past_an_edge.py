"""A condition that is no number until its argument passes an edge (found with issue #2060).

``sqrt(A - 5) < 1`` is false while A is below 5, where the root is not a number and a comparison
with it is false, and true from A = 5 to 6. It turns at the edge with no zero of
``sqrt(A - 5) - 1``, which is all the held engine looked for: a law of the condition was 0 where
1 is exact, and with A falling through 5 it ran on at 1 for ever, with no error.

The expected values are closed forms: X' = 1 while the condition holds, so X(end) is the time it
holds for. A state rises as ``e^(k t)`` or falls as ``6 e^(-k t)``, with k = 0.1.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from scipy.special import lambertw

RISES = "species A, X; A = 1; X = 0; k = 0.1; c = 5; w = 1; J: -> A; k*A\n"
FALLS = "species A, X; A = 6; X = 0; k = 0.1; c = 5; w = 0.5; J: A -> ; k*A\n"
CLOCK = "species A, X; A = 0; X = 0; k = 0.1; c = 5; w = 1; J: -> A; 1\n"


def _between(lo: float, hi: float) -> float:
    """How long a state that rises or falls at the rate k = 0.1 is between two values."""
    return 10 * math.log(hi / lo)


#: The condition, the model beside it, and how long the condition holds for in 20.
HOLDS = {
    "a root of the time": ("sqrt(time - 5) < 1", RISES, 1.0),
    "a root of the time that ends": ("sqrt(5 - time) < 1", RISES, 1.0),
    "a logarithm of the time": ("ln(time - 5) < 2", RISES, math.exp(2)),
    "an arc cosine of the time": ("acos(time - 5) > 1", RISES, 1 + math.cos(1)),
    "a root of a cubic of the time": ("sqrt(time^3 - 1000) < 10", RISES, 1100 ** (1 / 3) - 10),
    "a power of the time a parameter sets": ("(time - 5)^w < 1", RISES, 6.0),
    "a root of a wave": (
        "sqrt(sin(time)) < 0.5",
        RISES,
        # From each zero of the sine that it rises from, and to each that it falls to.
        7 * math.asin(0.25),
    ),
    "a root the schedule has no zeros of": (
        "sqrt(time - 10)*exp(10 - time) < 0.2",
        RISES,
        # It is over 0.2 between the two roots of u e^(-2u) = 0.04.
        10 - (lambertw(-0.08, 0) - lambertw(-0.08, -1)).real / 2,
    ),
    "a logarithm of a counter clock": ("ln(A - 5) < 2", CLOCK, math.exp(2)),
    "a root of a state": ("sqrt(A - c) < w", RISES, _between(5, 6)),
    "a root of a state, reversed": ("w > sqrt(A - c)", RISES, _between(5, 6)),
    "a logarithm of a state": ("ln(A - c) < 0", RISES, _between(5, 6)),
    "a power of a state": ("(A - c)^0.5 < w", RISES, _between(5, 6)),
    "a root of a state that falls": ("sqrt(A - c) < w", FALLS, _between(5, 5.25)),
    "an arc cosine of a state": ("acos(A/c) >= 0", RISES, _between(1, 5)),
    "a whole number of a root": ("floor(sqrt(A - c)) < 1", RISES, _between(5, 6)),
    "a root beside its own guard": ("A > c && sqrt(A - c) < w", RISES, _between(5, 6)),
}


@pytest.mark.parametrize("name", HOLDS)
def test_it_holds_from_the_edge(name):
    condition, model, exact = HOLDS[name]
    assert _held_for(condition, model) == pytest.approx(exact, rel=1e-6)


def _held_for(condition: str, model: str, **values: float) -> float:
    m = bngsim.Model.from_antimony_string(f"{model}J2: -> X; piecewise(1, {condition}, 0)\n")
    for name, value in values.items():
        m.set_param(name, value)
    run = bngsim.Simulator(m, method="ode").run((0.0, 20.0), n_points=5, rtol=1e-9, atol=1e-11)
    return float(run.species["X"][-1])


@pytest.mark.parametrize(("n", "exact"), [(0.5, _between(5, 6)), (2.0, _between(4, 6))])
def test_a_power_a_parameter_sets_has_an_edge_only_where_it_is_not_whole(n, exact):
    """``(A - 5)^2`` is a number below 5 too."""
    assert _held_for("(A - c)^w < 1", RISES, w=n) == pytest.approx(exact, rel=1e-6)


def test_a_condition_inside_its_guard_starts_with_it():
    """The two conditions turn at one instant, the inner one from no number."""
    law = "piecewise(piecewise(1, ln(time - 5) < 2, 0), time > 5, 0)"
    m = bngsim.Model.from_antimony_string(f"{RISES}J2: -> X; {law}\n")
    run = bngsim.Simulator(m, method="ode").run((0.0, 20.0), n_points=5)
    assert run.species["X"][-1] == pytest.approx(math.exp(2), rel=1e-6)


@pytest.mark.parametrize("trigger", ["ln(time - 5) < 2", "ln(A - c) < 2"])
def test_an_event_fires_at_the_edge(trigger):
    """X is set to the time as the trigger comes to hold."""
    m = bngsim.Model.from_antimony_string(f"{RISES}E: at ({trigger}): X = time\n")
    run = bngsim.Simulator(m, method="ode").run((0.0, 20.0), n_points=5, rtol=1e-9, atol=1e-11)
    at = 5.0 if "time" in trigger else _between(1, 5)
    assert run.species["X"][-1] == pytest.approx(at, rel=1e-6)


@pytest.mark.parametrize(
    ("condition", "model", "exact"),
    [
        # X = ln((c + w^2)/c)/k, and with A falling the same.
        ("sqrt(A - c) < w", RISES, lambda k, c, w: math.log((c + w * w) / c) / k),
        ("sqrt(A - c) < w", FALLS, lambda k, c, w: math.log((c + w * w) / c) / k),
        ("sqrt(time - c) < w", RISES, lambda k, c, w: w * w),
    ],
    ids=["rises", "falls", "time"],
)
def test_its_columns_move_with_the_edge(condition, model, exact):
    """The engine that was the default before left the edge's part out: -179 for -18.2 in k."""
    m = bngsim.Model.from_antimony_string(f"{model}J2: -> X; piecewise(1, {condition}, 0)\n")
    names = ["k", "c", "w"]
    at = [m.get_param(n) for n in names]
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=names)
    run = sim.run((0.0, 20.0), n_points=5, rtol=1e-10, atol=1e-12)
    want = []
    for i, v in enumerate(at):
        lo, hi = ([*at[:i], v + d, *at[i + 1 :]] for d in (-1e-5, 1e-5))
        want.append((exact(*hi) - exact(*lo)) / 2e-5)
    got = np.asarray(run.sensitivities)[-1, list(run.species_names).index("X")]
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
