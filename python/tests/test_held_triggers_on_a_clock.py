"""An event whose trigger reads a clock that is a species (T' = 1), and whose crossing the schedule
does not solve for, as a square root of the clock: on the held engine it fired where the solver's
own steps ended, 3.83 for 9 below, with no error (found with issue #2489).
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

TIGHT = {"rtol": 1e-10, "atol": 1e-12}


def _run(trigger: str, columns=(), t0: float = 0.0, end: float = 20.0, other: str = "", **kwargs):
    """T is a clock that stands at ``t0`` at 0. The event writes the clock on P as it fires, and
    adds 10 to Y, which decays."""
    model = bngsim.Model.from_antimony_string(
        f"species T, Y, P; T = {t0}; Y = 1; P = 0; k = 0.1; s = 3;\n"
        f"J0: -> T; 1\nJ1: Y -> ; k*Y\n{other}"
        f"E1: at ({trigger}): P = T, Y = Y + 10\n"
    )
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=list(columns) or None)
    return sim.run(t_span=(0.0, end), n_points=int(end) + 1, **{**TIGHT, **kwargs})


#: Triggers, and the clock where each first comes to hold after 0.
FIRES = [
    ("sqrt(T) >= s", 9.0),
    ("sqrt(T) > s", 9.0),
    ("floor((T % 24)/6) >= 2", 12.0),
    ("exp((T % 24)/10) >= 3.3", 10 * math.log(3.3)),
    ("T*T >= 50 && T > 1", math.sqrt(50)),
    ("ln(1 + T) >= 2.5", math.exp(2.5) - 1),
]


@pytest.mark.parametrize("t0", [0.0, 2.5])
@pytest.mark.parametrize(("trigger", "at"), FIRES)
def test_it_fires_at_the_clocks_own_time(trigger, at, t0):
    run = _run(trigger, t0=t0)
    assert run.species["P"][-1] == pytest.approx(at, rel=1e-8)
    t = np.asarray(run.time)
    fired = at - t0
    want = np.exp(-0.1 * t) + 10 * np.exp(-0.1 * (t - fired)) * (t > fired)
    rows = t != fired  # a row on the crossing reports either side
    np.testing.assert_allclose(run.species["Y"][rows], want[rows], rtol=1e-7)


@pytest.mark.parametrize("rtol", [1e-4, 1e-10])
def test_it_fires_there_beside_a_fast_reaction_and_at_loose_tolerances(rtol):
    """The solver's steps are short for one and long for the other."""
    fast = "species F; F = 1; J2: F -> ; 50*F\n"
    run = _run("sqrt(T) >= s", other=fast, rtol=rtol, atol=rtol * 1e-2)
    assert run.species["P"][-1] == pytest.approx(9.0, rel=1e-6)


def test_its_columns_carry_the_time_it_fires():
    """It fires at s² = 9, so dY/ds = 2·s·10·k·e^(-k·(t - 9)) after it, and 0 before."""
    run = _run("sqrt(T) >= s", columns=["s"])
    t = np.asarray(run.time)
    y = list(run.species_names).index("Y")
    want = 6 * np.exp(-0.1 * (t - 9)) * (t > 9)
    rows = t != 9  # a row on the crossing reports either side
    np.testing.assert_allclose(np.asarray(run.sensitivities)[rows, y, 0], want[rows], rtol=1e-6)
