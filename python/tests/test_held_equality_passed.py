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


def _end(text: str, end: float, name: str = "X", rows: int = 2, **more) -> float:
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    got = sim.run(t_span=(0.0, end), n_points=rows, timeout=20, **more)
    return float(np.asarray(got.species)[-1, list(got.species_names).index(name)])


@pytest.mark.parametrize("rtol, atol", [(None, None), (1e-3, 1e-6), (1e-6, 1e-9), (1e-10, 1e-13)])
@pytest.mark.parametrize("rate", [0.1, 0.7, 1.0, 3.0])
@pytest.mark.parametrize("start", [0.5, 2.0, 2.3, 100.0])
def test_a_pool_stops_at_0_whatever_the_settings(start, rate, rtol, atol) -> None:
    """The crossing is found to within a little, so the pool is as far as 1e-13 off 0 there."""
    more = {} if rtol is None else {"rtol": rtol, "atol": atol}
    one = f"species X = {start}; Y = 0; X -> Y; piecewise(0, X == 0, {rate});"
    two = (
        f"species A = {start}; B = 0; A -> B; "
        f"piecewise(0, A == 0, {rate})*piecewise(1, A != 0.4, 0);"
    )
    # The pools of a sum empty together.
    both = (
        f"species X = {start}; Z = {start}; T := X + Z; X -> ; piecewise(0, T == 0, {rate});"
        f" Z -> ; piecewise(0, T == 0, {rate});"
    )
    for rows in (2, 6, 101):
        end = 2.0 * start / rate + 1.0
        assert abs(_end(one, end, rows=rows, **more)) < 1e-9
        assert _end(one, end, "Y", rows=rows, **more) == pytest.approx(start, rel=1e-9)
        assert abs(_end(two, end, "A", rows=rows, **more)) < 1e-9
        assert abs(_end(both, end, rows=rows, **more)) < 1e-9


# What can start the solver again after X has stopped at 0.
LATER = {
    "an event": "species F = 0; at (time >= 6): F = 1;",
    "a time switch": "species G = 0; -> G; piecewise(1, time > 6, 0);",
    "a state switch": "species Z = 5, G = 0; Z -> ; 0.3*Z; -> G; piecewise(1, Z < 1, 0);",
    "a dose of another": "species D = 0; D -> ; 0.5*D; at (time >= 6): D = 10;",
}


@pytest.mark.parametrize("params", [[], ["k"]], ids=["plain", "columns"])
@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
@pytest.mark.parametrize("later", LATER)
def test_a_pool_that_stopped_at_0_stays_there(later: str, rtol: float, params: list[str]) -> None:
    """X was left a rounding off 0, so that `X == 0` read false at the next restart and X went on
    down, to -4.2."""
    text = "k = 0.7; species X = 2, Y = 0; X -> Y; piecewise(0, X == 0, k); " + LATER[later]
    model = bngsim.Model.from_antimony_string(text)
    more = {"sensitivity_params": params} if params else {}
    sim = bngsim.Simulator(model, switches="held", **more)
    got = sim.run((0.0, 12.0), 5, rtol=rtol, atol=1e-3 * rtol, timeout=20)
    last = np.asarray(got.species)[-1]
    assert last[0] == 0.0
    assert last[1] == pytest.approx(2.0, rel=1e-12)
    if params:
        np.testing.assert_allclose(np.asarray(got.sensitivities)[-1, :2, 0], 0.0, atol=1e-9)


def test_a_pool_that_stopped_at_0_stays_there_in_the_next_run() -> None:
    text = "species X = 2, Y = 0; X -> Y; piecewise(0, X == 0, 0.7);"
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    sim.run((0.0, 6.0), 3, timeout=20)
    got = sim.run((6.0, 12.0), 3, timeout=20)
    np.testing.assert_allclose(np.asarray(got.species)[-1], [0.0, 2.0], atol=1e-12)


@pytest.mark.parametrize("params", [[], ["k"]], ids=["plain", "columns"])
@pytest.mark.parametrize(
    "later", ["", "species D = 0; at (time >= 4): D = 1;", "at (time >= 4): Y = 1;"]
)
@pytest.mark.parametrize("gone", ["X*Y == 0", "min(X, Y) == 0", "Y/X == 0", "Y == 0 || X == 0"])
def test_only_the_pool_that_has_emptied_stops(gone: str, later: str, params: list[str]) -> None:
    """Y empties at t = 2 and stays at 0, and X goes on. Y went on below 0, for X takes `X*Y` off
    0 where Y is a rounding off it."""
    text = f"k = 0.1; species X = 5, Y = 2; X -> ; k*X; Y -> ; piecewise(0, {gone}, 1); {later}"
    model = bngsim.Model.from_antimony_string(text)
    more = {"sensitivity_params": params} if params else {}
    sim = bngsim.Simulator(model, switches="held", **more)
    got = sim.run((0.0, 6.0), 7, rtol=1e-8, atol=1e-11, timeout=20)
    x, y = np.asarray(got.species["X"]), np.asarray(got.species["Y"])
    np.testing.assert_allclose(x, 5 * np.exp(-0.1 * np.arange(7)), rtol=1e-6)
    assert y[1] == pytest.approx(1.0, rel=1e-9)
    np.testing.assert_allclose(y[[2, 5]], 0.0, atol=1e-13)  # rows at the instant it empties
    np.testing.assert_array_equal(y[[3, 6]], 0.0)
    assert y[4] == ("Y = 1" in later)
    if params:
        slope = np.asarray(got.sensitivities)[:, 0, 0]
        np.testing.assert_allclose(slope, -np.arange(7) * x, rtol=1e-6)


@pytest.mark.parametrize("x0, a, b", [(1.0, 1.0, 1.0), (0.7, 0.9, 0.3)])
@pytest.mark.parametrize(
    "later",
    [
        "",
        "at (time >= 4): Z = Z;",
        "-> G; piecewise(1, time >= 4, 0);",
        "at (time >= 4): Y = Y + 1;",
    ],
)
@pytest.mark.parametrize(
    "gone",
    [
        "X*Y == 0",
        "X*Y <= 0",
        "!(X*Y > 0)",
        "min(X, Y) == 0",
        "X/Y == 0",
        "X == 0 || Y == 0",
        "X*Y + X == 0",
    ],
)
@pytest.mark.parametrize("own", ["X == 0", "X <= 0", "!(X > 0)", "!(X != 0)"])
def test_two_pools_stop_as_the_first_has_emptied(
    own: str, gone: str, later: str, x0: float, a: float, b: float
) -> None:
    """X empties at t = x0/a under a guard of its own, and Y -> Z stops with it. X was left a
    rounding off 0, or `X*Y` was read as it was before X stopped, so that Y went on or was taken
    for the one that had emptied."""
    text = (
        f"a = {a}; b = {b}; species X = {x0}, Y = 5, Z = 0, G = 0;"
        f"X -> ; piecewise(0, {own}, a); Y -> Z; piecewise(0, {gone}, b); {later}"
    )
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held", codegen=False)
    got = sim.run((0.0, 8.0), 5, rtol=1e-8, atol=1e-11, timeout=20)
    x, y, z = np.asarray(got.species)[-1, :3]
    assert x == 0.0
    assert z == pytest.approx(b * x0 / a, rel=1e-8)
    assert y == pytest.approx(5 - b * x0 / a + ("Y + 1" in later), rel=1e-8)


def test_a_variable_with_a_sign_passes_0() -> None:
    """What a rate rule moves can be below 0, so nothing is written for it to stop there."""
    assert _end("v = 2; v' = piecewise(0, v == 0, -1);", 5.0, "v") == pytest.approx(-3.0, rel=1e-7)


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


def test_empty_pools_cost_a_restart_little() -> None:
    """30 empty pools, each on a surface of its own, and none of them ever fills. To tell whether
    one is about to, a restart read the rates 23 times a pool where another rate is fast, and up
    to 300 times: MODEL1006230090 took 17 s in place of 1.2 s."""
    pools = "".join(
        f"species E{i} = 0; E{i} -> ; piecewise(0, E{i} == 0, 2*E{i});" for i in range(30)
    )
    text = (
        "species A = 1, B = 0, C = 0; A -> B; 1e9*A; B -> A; 1e9*B;"
        "-> C; piecewise(1, sin(time) > 0, 0);"
    )
    model = bngsim.Model.from_antimony_string(pools + text)
    sim = bngsim.Simulator(model, switches="held", codegen=False)
    core = sim._held.held.model._core
    before = core.rhs_eval_count
    got = sim.run((0.0, 60.0), 2, timeout=20)
    # sin(time) turns at 0 and 19 times after it, and is above 0 for ten halves of its period.
    assert np.asarray(got.species)[-1, -1] == pytest.approx(10 * np.pi, rel=1e-5)
    readings = core.rhs_eval_count - before
    assert readings < 10 * 30 * 20, readings
