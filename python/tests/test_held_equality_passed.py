"""A held run that comes to a value a rate law singles out with ``==`` (#2060, contract G9).

``if(I == 4, 0, b*I)`` is 0 for the one instant at which I is 4. The state goes on through it, as
in every other solver, but where it would take an empty species below 0: ``if(X == 0, 0, k)`` is
written for X to stop there.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

END = 7.0
LAWS = {
    "growth": ("species X = 1; -> X; piecewise(0, X == 4, 0.5*X);", math.exp(0.5 * END)),
    "growth, by !=": ("species X = 1; -> X; piecewise(0.5*X, X != 4, 0);", math.exp(0.5 * END)),
    "decay": ("species X = 9; X -> ; piecewise(0, X == 4, 0.5*X);", 9 * math.exp(-0.5 * END)),
    "at a constant rate": ("species X = 1; -> X; piecewise(0, X == 4, 1.3);", 1 + 1.3 * END),
    "up through 0": ("species X = -3; -> X; piecewise(0, X == 0, 1);", 4.0),
    "beside an empty species": (
        "species X = 9; Z = 0; Z -> ; 0.5*Z; X -> ; piecewise(0, X == 4, 0.5*X);",
        9 * math.exp(-0.5 * END),
    ),
    # These stay on the value.
    "from a start on it": ("species X = 4; -> X; piecewise(0, X == 4, 1.3);", 4.0),
    "put there by an event": (
        "species X = 9; at (time >= 1): X = 4; X -> ; piecewise(0, X == 4, 0.5*X);",
        4.0,
    ),
    "a pool that runs out": ("species X = 2; X -> ; piecewise(0, X == 0, 1);", 0.0),
    "a pool that runs out into another": (
        "species X = 3; Y = 1; X -> Y; piecewise(0, X == 0, 1);",
        0.0,
    ),
}


@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
@pytest.mark.parametrize("law", LAWS)
def test_a_state_that_comes_to_a_value_singled_out(law: str, rtol: float) -> None:
    text, want = LAWS[law]
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    got = sim.run(sample_times=[0.0, END], rtol=rtol, atol=1e-3 * rtol, timeout=20)
    x = np.asarray(got.species)[-1, list(got.species_names).index("X")]
    assert x == pytest.approx(want, rel=100 * rtol, abs=1e-9)


def test_the_columns_past_it() -> None:
    """X = x0*exp(b*t) all the way: by b it is t*X, and by the value c it is 0."""
    text = "b = 0.5; c = 4; species X = 1; -> X; piecewise(0, X == c, b*X);"
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(text), switches="held", sensitivity_params=["b", "c"]
    )
    got = sim.run(sample_times=[0.0, END], rtol=1e-9, atol=1e-12, timeout=20)
    want = [END * math.exp(0.5 * END), 0.0]
    np.testing.assert_allclose(np.asarray(got.sensitivities)[-1, 0], want, rtol=1e-6, atol=1e-6)
