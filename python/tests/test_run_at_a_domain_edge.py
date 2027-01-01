"""A run that comes to the edge of a rate law's domain is refused, not run without end (#2550).

A' = 1 takes A to 1 at t = 1, and C' = ln(1 - A) has no value past it. The steps shrink to
3e-17, which leaves A where it is, and the clock crept on by rounding alone: one step in some
thirteen is rounded up to the next double. The check for a run that stands still asked for a
clock that does not move at all, so such a run never returned, whatever `max_steps` was.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

pytest.importorskip("antimony")

_MODEL = "model m\n species A = 0, C = 0; p = 1; J1: -> A; p; J2: -> C; {law};\nend"
# Far above what a refusal takes, 0.1 s, and what ends the run where there is none.
_TIMEOUT = 20


def _sim(law, **kwargs):
    return bngsim.Simulator(
        bngsim.Model.from_antimony_string(_MODEL.format(law=law)), method="ode", **kwargs
    )


@pytest.mark.parametrize("rtol, atol", [(1e-4, 1e-6), (1e-6, 1e-8), (1e-8, 1e-8), (1e-10, 1e-12)])
@pytest.mark.parametrize("jacobian", ["auto", "fd", "analytical"])
def test_it_is_refused_at_any_tolerance(jacobian, rtol, atol):
    with pytest.raises(bngsim.SimulationError, match=r"(ln|log)\(") as caught:
        _sim("ln(1 - A)", jacobian=jacobian, codegen=False).run(
            (0, 4), 5, rtol=rtol, atol=atol, timeout=_TIMEOUT
        )
    assert not isinstance(caught.value, bngsim.SimulationTimeout)


@pytest.mark.parametrize("max_steps", [500, 2000, 100_000])
def test_max_steps_bounds_it(max_steps):
    with pytest.raises(bngsim.SimulationError) as caught:
        _sim("ln(1 - A)", codegen=False).run((0, 4), 5, max_steps=max_steps, timeout=_TIMEOUT)
    assert not isinstance(caught.value, bngsim.SimulationTimeout)


def test_compiled_with_sensitivities():
    with pytest.raises(bngsim.SimulationError) as caught:
        _sim("ln(1 - A)", jacobian="analytical", sensitivity_params=["p"]).run(
            (0, 4), 5, timeout=_TIMEOUT
        )
    assert not isinstance(caught.value, bngsim.SimulationTimeout)


@pytest.mark.parametrize("params", [[], ["p"]], ids=["plain", "p"])
@pytest.mark.parametrize("at", [0.5, 0.9999])
def test_it_is_refused_soon_after_a_switch(at, params):
    """The solver counts its time from the switch there (#1836), and its steps do move that."""
    law = f"ln(1 - A); species W = 0; J3: -> W; piecewise(1, time > {at}, 0)"
    with pytest.raises(bngsim.SimulationError) as caught:
        _sim(law, jacobian="analytical", codegen=bool(params), sensitivity_params=params).run(
            (0, 4), 5, rtol=1e-8, atol=1e-8, timeout=_TIMEOUT
        )
    assert caught.value.code == "solver.stalled"


@pytest.mark.parametrize(
    "more",
    [
        "",
        " E: at (A > 3): C = 0;",
        " species W = 0; J3: -> W; piecewise(1, time > 0.1, 0);",
        " species W = 0; J3: -> W; piecewise(1, time > 0.9, 0);",
        " species W = 0; J3: -> W; piecewise(1, A > 0.9999, 0);",
        " species W = 0; E: at (time > 0.9): W = 1;",
    ],
    ids=["alone", "idle event", "switch", "late switch", "late state switch", "late event"],
)
@pytest.mark.parametrize("rtol, atol", [(1e-4, 1e-6), (1e-8, 1e-8)])
def test_it_is_refused_with_a_stop_condition(rtol, atol, more):
    """Such a run takes its steps one at a time, and one in thirteen moves the clock."""
    sim = _sim(f"ln(1 - A);{more}", codegen=False)
    sim.add_stop_condition("C < -50")
    with pytest.raises(bngsim.SimulationError, match=r"(ln|log)\("):
        sim.run((0, 4), 5, rtol=rtol, atol=atol, timeout=_TIMEOUT)


def test_the_message_says_how_far_the_clock_crept():
    with pytest.raises(bngsim.SimulationError, match="the rounding of its steps"):
        _sim("ln(1 - A)", jacobian="analytical", codegen=False).run((0, 4), 5, timeout=_TIMEOUT)


def test_up_to_the_edge_it_is_answered():
    """C(t) = -(1 - t) ln(1 - t) - t, short of the edge."""
    t = 0.99
    a, c = np.asarray(_sim("ln(1 - A)").run((0, t), 2, rtol=1e-10, atol=1e-12).species)[-1]
    assert a == pytest.approx(t, abs=1e-9)
    assert c == pytest.approx(-(1 - t) * np.log(1 - t) - t, abs=1e-6)


@pytest.mark.parametrize("max_steps", [86, 100, 132])
def test_a_far_clock_in_short_batches_is_answered(max_steps):
    """From t = 1e16 the doubles are 2 apart, and the first hundred steps are shorter than that."""
    src = "model m\n species A = 1, B = 0; J1: A -> B; A*(1 + 0.5*sin(time));\nend"
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(src), method="ode")
    result = sim.run((1e16, 1.5e16), 3, max_steps=max_steps, timeout=_TIMEOUT)
    assert np.asarray(result.species)[-1] == pytest.approx([0, 1], abs=1e-6)


def test_a_pole_is_named_where_the_run_gets_to_it():
    """Y falls to the pole of 0.229*X/(0.1 + Y); the clock creeps there for over 20,000 steps."""
    src = (
        "model m\n species X = 0.1, Y = 0.1; J1: X -> ; 0.35*exp(-Y);"
        " J2: X -> ; 0.229*X/(0.1+Y); J3: Y -> ; 7.016*(X/X)^0.5;\nend"
    )
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(src), method="ode", codegen=False)
    with pytest.raises(bngsim.SimulationError, match=r"J2\(\) = "):
        sim.run((0, 1), 5, timeout=_TIMEOUT)
