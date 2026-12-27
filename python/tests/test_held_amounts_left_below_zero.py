"""Held engine (``switches='held'``): an amount the solver leaves a little below 0 (#2059).

An amount that should be 0 can come out of the solver a little below it, inside its tolerance. A
power such as ``P^2.002``, or a logarithm, has no value there. Both engines take such an amount as
0 inside their steps, where the right-hand side is not finite as it stands. The held engine also
reads the right-hand side on its own at a switch or an event: to choose the side, to follow a
surface, and before it starts CVODES again. It refused the run there. BioModels' MODEL0911120000
and BIOMD0000000480 stopped that way once a fit moved a Hill exponent off 2, and MODEL9811206584,
which takes a logarithm, as published.

Here the amount `P` is put below 0 by hand, so that the tests do not depend on a rounding error.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

TIMES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
ATOL = 1e-8

# Y grows at 1 up to t1 and at 2 after it, less a rate that is 0 at P = 0 and NaN below it.
_POWER = "k*P^1.5"
_LOG = "1/(1 + exp(-log(P)))"  # P/(1 + P), written so that it is NaN below 0
_AT = {
    "a switch in time": "Y' = piecewise(2, time >= t1, 1) - {rate};",
    "a switch on the state": "X = 0; X' = 1; Y' = piecewise(2, X >= t1, 1) - {rate};",
    "an event": "g = 1; at (time >= t1): g = 2; Y' = g - {rate};",
    "an event on the state": "X = 0; X' = 1; g = 1; at (X >= t1): g = 2; Y' = g - {rate};",
}
# The same, where the rate is in what crosses the surface itself.
_CROSSING = {
    "a switch": ("X = 0; X' = 1 - {rate}; Y' = piecewise(2, X >= t1, 1);", [0, 0.5, 1, 2, 3, 5]),
    "a bend": ("X = 0; X' = 1 - {rate}; Y' = 1 + max(X - t1, 0);", [0, 0.5, 1, 1.625, 2.5, 5]),
    "an event": (
        "X = 0; X' = 1 - {rate}; g = 1; at (X >= t1): g = 2; Y' = g;",
        [0, 0.5, 1, 2, 3, 5],
    ),
    "coming to rest": (
        "X = 2; X' = piecewise(-1, X > t1, 0) - {rate}; Y' = X;",
        [0, 0.875, 1.5, 2, 2.5, 3.5],
    ),
    "a slide": (
        "X = 0; X' = piecewise(1, X < t1, -1) - {rate}; Y' = X;",
        [0, 0.125, 0.5, 1, 1.5, 2.5],
    ),
    "a slide that ends": (
        "X = 0; X' = piecewise(1, X < t1, time - 2) - {rate}; Y' = X;",
        [0, 0.125, 0.5, 1, 1.5, 8 / 3],
    ),
    "two slides at once": (
        "X = 0; X' = piecewise(1, X < t1, -1) - {rate}; "
        "W = 0; W' = piecewise(2, W < t1, -2) - {rate}; Y' = X + W;",
        [0, 0.375, 1.25, 2.25, 3.25, 5.25],
    ),
    "an event that starts on its threshold": (
        "X = 0; X' = 1 - {rate}; g = 1; at (X > 0), t0=false: g = 2; Y' = g;",
        [0, 1, 2, 3, 4, 6],
    ),
}
# What the held engine refuses with `P` at 0, so with it below 0 too, and the columns asked for.
_REFUSED = {
    "a near miss of a threshold": (
        "X = 0; X' = 2*(1 - time) - {rate}; Y' = piecewise(2, X >= t1 + 1e-9, 1);",
        ["t1"],
        "sens.refused_for_parameters",
    ),
    "a start at rest on a threshold": (
        "X = 1; a = 1; X' = a - 1 - {rate}; Y' = piecewise(2, X >= t1, 1);",
        ["a"],
        "sens.refused_for_parameters",
    ),
    "a slide, with columns": (_CROSSING["a slide"][0], ["t1"], "sens.refused_during_run"),
    "a rate that reads two slides": (
        "X = 0; X' = piecewise(1, X < t1, -1) - {rate}; "
        "W = 0; W' = piecewise(2, W < t1, -2) - {rate}; "
        "Y' = piecewise(1, X < t1, 0)*piecewise(1, W < t1, 0) - {rate};",
        None,
        "solver.slide_not_unique",
    ),
}


def _run(at, rate, below, switches, params=None, **values):
    text = "species P = 0; species Z; P -> Z; d*P; d = 0; Y = 0; t1 = 1; k = 1;" + at.format(
        rate=rate
    )
    model = bngsim.Model.from_antimony_string(text)
    for name, value in values.items():
        model.set_param(name, value)
    model.set_concentration("P", -below)
    sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
    result = sim.run(sample_times=TIMES, rtol=1e-9, atol=ATOL)
    return result, list(result.species_names).index("Y")


@pytest.mark.parametrize("below", [1e-12, 1e-5, 0.5])
@pytest.mark.parametrize("rate", [_POWER, _LOG], ids=["power", "logarithm"])
@pytest.mark.parametrize("at", _AT.values(), ids=list(_AT))
def test_an_amount_below_zero_is_taken_as_zero_at_a_restart_too(at, rate, below):
    result, y = _run(at, rate, below, "held")
    np.testing.assert_allclose(
        np.asarray(result.species)[:, y], [0.0, 0.5, 1.0, 2.0, 3.0, 5.0], atol=1e-7
    )


@pytest.mark.parametrize("below", [1e-12, 1e-5, 0.5])
@pytest.mark.parametrize("rate", [_POWER, _LOG], ids=["power", "logarithm"])
@pytest.mark.parametrize("at, exact", _CROSSING.values(), ids=list(_CROSSING))
def test_where_what_crosses_reads_the_amount_below_zero(at, exact, rate, below):
    result, y = _run(at, rate, below, "held")
    np.testing.assert_allclose(np.asarray(result.species)[:, y], exact, atol=1e-7)


@pytest.mark.parametrize(
    "crossing, dt1",
    [
        ("a switch", [0, 0, -1, -1, -1, -1]),
        ("a bend", [0, 0, 0, -0.5, -1, -2]),
        ("an event", [0, 0, -1, -1, -1, -1]),
        ("coming to rest", [0, 0, 0, 0.5, 1, 2]),
        ("an event that starts on its threshold", [0, 0, 0, 0, 0, 0]),
    ],
)
def test_sensitivities_where_what_crosses_reads_the_amount_below_zero(crossing, dt1):
    result, y = _run(_CROSSING[crossing][0], _LOG, 1e-9, "held", ["t1", "k"])
    got_dt1, dk = np.asarray(result.sensitivities)[:, y, :].T
    np.testing.assert_allclose(got_dt1, dt1, atol=1e-7)
    np.testing.assert_allclose(dk, 0.0, atol=1e-7)


def test_a_column_that_does_not_move_a_start_at_rest_is_given():
    """The one that does is refused there (_REFUSED)."""
    result, y = _run(_REFUSED["a start at rest on a threshold"][0], _LOG, 1e-9, "held", ["k"])
    np.testing.assert_allclose(np.asarray(result.species)[:, y], 2 * np.array(TIMES), atol=1e-7)
    np.testing.assert_allclose(np.asarray(result.sensitivities)[:, y, 0], 0.0, atol=1e-7)


def test_sensitivities_where_a_rate_opens_as_a_power_beside_an_amount_below_zero():
    """The columns are carried in a frame of their own there, which reads the rates too."""
    pulse = "Y' = piecewise(((time - t1)/2)^0.2, time >= t1 && time < t1 + 2, 0) - {rate};"
    result, y = _run(pulse, _LOG, 1e-9, "held", ["t1", "k"])
    dt1, dk = np.asarray(result.sensitivities)[:, y, :].T
    np.testing.assert_allclose(dt1, [0, 0, 0, -(0.25**0.2), -(0.5**0.2), 0], atol=1e-7)
    np.testing.assert_allclose(dk, 0.0, atol=1e-7)


@pytest.mark.parametrize("below", [0.0, 1e-9])
@pytest.mark.parametrize("at, params, code", _REFUSED.values(), ids=list(_REFUSED))
def test_what_is_refused_at_zero_is_refused_a_little_below_it(at, params, code, below):
    with pytest.raises(bngsim.SimulationError) as refused:
        _run(at, _LOG, below, "held", params)
    assert refused.value.code == code


@pytest.mark.parametrize("at", _AT.values(), ids=list(_AT))
def test_sensitivities_with_an_amount_below_zero(at):
    result, y = _run(at, _LOG, 1e-9, "held", ["t1", "k"])
    dt1, dk = np.asarray(result.sensitivities)[:, y, :].T
    np.testing.assert_allclose(dt1, [0.0, 0.0, -1.0, -1.0, -1.0, -1.0], atol=1e-7)
    np.testing.assert_allclose(dk, 0.0, atol=1e-7)


@pytest.mark.parametrize("at", _AT.values(), ids=list(_AT))
def test_sensitivities_where_the_solver_undershoots_zero(at):
    """`P` is used up, and the solver leaves it below 0 at the switch at some of these rates."""
    text = "species P = 100; species Z; P -> Z; d*P; d = 20; Y = 0; t1 = 1; k = 1;"
    text += at.format(rate=_POWER)
    undershot = 0
    for d in np.linspace(20.0, 60.0, 21):
        model = bngsim.Model.from_antimony_string(text)
        model.set_param("d", d)
        sim = bngsim.Simulator(
            model, method="ode", switches="held", sensitivity_params=["t1", "k"]
        )
        result = sim.run(sample_times=TIMES, rtol=1e-7, atol=ATOL)
        names = list(result.species_names)
        undershot += np.asarray(result.species)[2, names.index("P")] < 0
        dt1, dk = np.asarray(result.sensitivities)[:, names.index("Y"), :].T
        np.testing.assert_allclose(dt1, [0.0, 0.0, -1.0, -1.0, -1.0, -1.0], atol=1e-4)
        exact = -(1000.0 / (1.5 * d)) * (1 - np.exp(-1.5 * d * np.array(TIMES)))
        np.testing.assert_allclose(dk, exact, atol=1e-4)
    assert undershot > 0


@pytest.mark.parametrize(
    "rate, below",
    [("k*log(P)", 1e-9), ("k/(P + 2)", 2.0)],
    ids=["a logarithm that is infinite at 0", "at a pole"],
)
@pytest.mark.parametrize("at", _AT.values(), ids=list(_AT))
def test_a_rate_with_no_value_at_zero_or_at_a_pole_is_still_refused(at, rate, below):
    with pytest.raises(bngsim.SimulationError) as refused:
        _run(at, rate, below, "held")
    # A run with a switch reads the rates itself at the start, before CVODES does.
    first = "solver.branch_not_finite" if "piecewise" in at else "solver.failed"
    assert refused.value.code == first
