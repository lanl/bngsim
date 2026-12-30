"""Events whose trigger steps or is flat (issue #2428 on the held engine, #1804 on the default).

``at (floor(X) >= 3)``, ``at (max(X, 3) <= 3)`` and ``at (piecewise(X, Y > 1, 0) >= 2)`` turn
true at an ordinary instant, but what they compare is flat past it, or jumps over the
threshold. The time such an event fires at moves with the parameters all the same, and it
fires once.

The previous engine took how the time moves from differences across the step, and weighed each
species by the width of its own difference: ``at (floor(X + 2*Y) >= 3)`` gave -5.03 for -5.75
and -4.57, without a word. The tests of ``engine`` run on both.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


_BOTH = pytest.mark.parametrize("engine", ["held", "live"])


def _run(
    text,
    end,
    values=None,
    params=None,
    ics=None,
    rtol=1e-10,
    engine="held",
    starts=None,
    atol=1e-13,
):
    model = bngsim.Model.from_antimony_string(text)
    for name, value in (values or {}).items():
        model.set_param(name, value)
    for name, value in (starts or {}).items():
        model.set_concentration(name, value)
    sim = bngsim.Simulator(
        model, method="ode", switches=engine, sensitivity_params=params, sensitivity_ic=ics
    )
    return sim.run(sample_times=[0.0, end], rtol=rtol, atol=atol)


def _last(result, name):
    i = list(result.species_names).index(name)
    return result.species[-1, i], result.sensitivities[-1, i, :]


# ─── How the time an event fires at moves ────────────────────────────────────

_FALLING = [
    "X <= 3",
    "max(X, 3) <= 3",
    "max(X - 3, 0) <= 0",
    "min(3 - X, 0) >= 0",
    "floor(X/3) <= 0",
    "ceil(X/3) <= 1",
    "piecewise(0, X <= 3, 1) <= 0",
]
_RISING = [
    "X >= 3",
    "min(X, 3) >= 3",
    "floor(X) >= 3",
    "floor(X) > 2",
    "ceil(X) > 3",
    "max(3 - X, 0) <= 0",
    "piecewise(1, X >= 3, 0) >= 1",
]


@_BOTH
@pytest.mark.parametrize("trigger", _FALLING + _RISING)
def test_the_time_of_an_event_on_a_flat_trigger_moves_as_its_crossing_does(trigger, engine):
    """X = X0*exp(r*t) comes to 3 at ln(3/X0)/r. The held engine gave 0 for how that time moves
    in all but the first trigger of each list, and its own time as the previous engine does."""
    x0, r = (10.0, -0.2) if trigger in _FALLING else (1.0, 0.2)
    text = (
        f"species X, S; X = {x0}; S = -1; k = 0.2\n"
        f"J0: {'X -> ' if r < 0 else '-> X'}; k*X\nE1: at ({trigger}): S = time\n"
    )
    result = _run(text, 9.0, params=["k"], ics=["X"], engine=engine)
    fired, moves = _last(result, "S")
    from_start = result.sensitivities_ic[-1, list(result.species_names).index("S"), 0]
    want = math.log(3.0 / x0) / r
    assert fired == pytest.approx(want, rel=1e-7)
    assert moves == pytest.approx([-want / 0.2], rel=1e-6)
    assert from_start == pytest.approx(-1.0 / (r * x0), rel=1e-6)


_TWO = (
    "species X, Y, S; X = 1; Y = 0.3; S = -1; k = 0.2; j = 0.31; q = 1.5\n"
    "J0: -> X; k*X\nJ1: -> Y; j*Y\nE1: at ({}): S = time\n"
)


@_BOTH
@pytest.mark.parametrize(
    "trigger",
    [
        "floor(X + 2*Y) >= 3",  # each species moves the crossing by its own share
        "floor(X/q) >= 2",  # a parameter the trigger reads
        "ceil(X*Y) >= 2",
        "piecewise(X, Y > 1, 0) >= 2",  # it jumps from 0 to 2.2 where Y passes 1
        "floor(X) + 0.1*Y >= 3",  # not flat past the step, and not what brought it there
    ],
)
def test_the_time_of_an_event_on_a_stepping_trigger_matches_finite_differences(trigger, engine):
    text = _TWO.format(trigger)
    params = {"k": 0.2, "j": 0.31, "q": 1.5}
    _, moves = _last(_run(text, 9.0, params=list(params), rtol=1e-11, engine=engine), "S")
    fd = []
    for name, value in params.items():
        h = 1e-5 * value
        up, down = (
            _run(text, 9.0, {name: value + d}, rtol=1e-11, engine=engine).species[-1]
            for d in (h, -h)
        )
        fd.append((up - down)[2] / (2.0 * h))
    assert np.max(np.abs(fd)) > 1.0
    assert moves == pytest.approx(fd, abs=2e-4, rel=1e-5)


@_BOTH
@pytest.mark.parametrize("trigger", ["floor(max(X, Y)) >= 3", "floor(max(X, Y)) + 0.001*Z >= 3"])
def test_a_step_two_things_come_to_at_once_refuses_the_columns_that_part_them(trigger, engine):
    """X and Y come to 3 together, and the event fires with the first of them. More of either
    has it fire earlier and less of it does not have it fire later, so its time has no
    derivative in either rate. It has one, 0, in a rate that moves neither."""
    text = (
        "species X, Y, Z, S; X = 1; Y = 1; Z = 1; S = -1; k = 0.2; j = 0.2; z = 0.1\n"
        f"J0: -> X; k*X\nJ1: -> Y; j*Y\nJ2: -> Z; z*Z\nE1: at ({trigger}): S = time\n"
    )
    for name in ("k", "j"):
        with pytest.raises(bngsim.SensitivityUnsupportedError, match="no derivative"):
            _run(text, 9.0, params=[name], engine=engine)
    _, moves = _last(_run(text, 9.0, params=["z"], engine=engine), "S")
    assert moves == pytest.approx([0.0])


@_BOTH
@pytest.mark.parametrize("end", [20.0, 200.0])
def test_a_species_small_beside_another_the_trigger_reads_moves_its_time(end, engine):
    """The trigger jumps where D, of 1e-6, passes 5e-7, and reads N, of 100, too. Moved by a
    share of the larger one, D did not come to its gate at all, and the time of the event
    did not move with ka in a run to 20."""
    text = (
        "species G, N, D, S; G = 1e-6; N = 100; D = 0; S = -1; ka = 0.1\n"
        "J0: G -> D; ka*G\nJ1: -> N; 0.01*N\n"
        "E1: at (piecewise(N, D > 5e-7, 0) >= 50): S = time\n"
    )
    fired, moves = _last(_run(text, end, params=["ka"], rtol=1e-11, engine=engine), "S")
    assert fired == pytest.approx(math.log(2.0) / 0.1, rel=1e-5)
    assert moves == pytest.approx([-math.log(2.0) / 0.01], rel=1e-5)


@_BOTH
def test_a_large_count_that_changes_slowly_moves_its_time(engine):
    """X comes up to 1000000 at 0.04 a unit of time, and levels off 4 above it: moved by 1e-5
    of itself, ten molecules, it does not come to the step in the run."""
    text = (
        "species X, S; X = 999999; S = -1; d = 0.01; a = 0.05\n"
        "J0: -> X; d*999999 + a - d*X\nE1: at (floor(X) >= 1000000): S = time\n"
    )
    # X = 999999 + (a/d)*(1 - exp(-d*t))
    fired, moves = _last(_run(text, 200.0, params=["a"], rtol=1e-11, engine=engine), "S")
    assert fired == pytest.approx(-math.log(1.0 - 0.01 / 0.05) / 0.01, rel=1e-3)
    assert moves == pytest.approx([-(1 / 0.05**2) / (1.0 - 0.01 / 0.05)], rel=1e-3)


@_BOTH
@pytest.mark.parametrize("start, every", [(100000.5, 2), (300000.5, 10), (3300000.5, 100)])
def test_every_nth_step_of_a_large_count_moves_its_time(start, every, engine):
    """The trigger turns again and again as the count climbs, and the first move tried takes a
    count this large past one of its turns: at every second step dS/dk came back -1.1e-7."""
    text = (
        "species X, S; X = 1; S = -1; k = 0.2; J0: -> X; k*X; "
        f"E1: at (floor(X) - {every}*floor(floor(X)/{every}) >= {every // 2}): S = time;"
    )
    steps = math.floor(start)
    comes_to = start + next(
        d - 0.5
        for d in range(1, 2 * every + 1)
        if (steps + d) % every >= every // 2 > (steps + d - 1) % every
    )
    at = math.log(comes_to / start) / 0.2
    result = _run(text, 1.5 * at, params=["k"], starts={"X": start}, engine=engine)
    fired, moves = _last(result, "S")
    assert fired == pytest.approx(at, rel=1e-3)
    assert moves[0] == pytest.approx(-at / 0.2, rel=1e-3)


@_BOTH
def test_two_things_at_once_are_not_taken_for_one_by_their_smallest_moves(engine):
    """X and Y step together beside a species near 0, whose size sets how small a move is
    tried. Moves the clock cannot show gave dS/dk = -14.23, between its two one-sided values."""
    text = (
        "species X, Y, Z, S; X = 1; Y = 1; Z = 1e-12; S = -1; k = 0.2; j = 0.2; "
        "J0: -> X; k*X; J1: -> Y; j*Y; J2: -> Z; k - 0.2; J3: Z -> ; Z; "
        "E1: at (floor(max(X, Y)) + Z >= 3): S = time;"
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="no derivative"):
        _run(text, 8.0, params=["k"], rtol=1e-11, atol=1e-8, engine=engine)


def test_a_trigger_off_for_one_instant_is_not_given_another_turns_speed():
    """At 4 and 8 the trigger stops holding and holds again in one instant, and it turns nowhere
    near: a turn far off gave dS/dk = -25.4 for 8. The column is refused."""
    text = (
        "species X, Y, S; X = 1; Y = 0.3; S = -1; k = 0.2198765583041687; j = 0.375\n"
        "J0: -> X; k*X\nJ1: -> Y; j*Y - 0.05*Y*Y\n"
        "E1: at (ceil((time%4)*X) >= 0.96): S = time*k + Y\n"
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="no derivative"):
        _run(text, 9.0, params=["k"], rtol=1e-11)


@pytest.mark.parametrize("rtol", [1e-6, 1e-11])
@pytest.mark.parametrize("trigger", ["X >= 3", "floor(X) >= 3", "steps >= 3"])
def test_a_rate_law_may_read_the_step_the_event_fires_at(trigger, rtol):
    """The state is on the step's surface as the event fires, and each column moves along it. The
    held engine took what rounding, or a speed found by moving k, left over for a move off the
    surface, and refused 56 of 80 values of k under ``floor(X) >= 3`` at rtol 1e-6."""
    rng = np.random.default_rng(5)
    for k in rng.uniform(0.1, 0.4, 25):
        text = f"""species X, S, W; X = 1; S = -1; W = 0; k = 1; steps := floor(X)
            J0: -> X; k*X; J1: -> W; 0.1*steps; E1: at ({trigger}): S = time"""
        got = _run(text, 1.5 * math.log(3) / k, {"k": k}, ["k"], rtol=rtol)
        value, moves = _last(got, "S")
        assert value == pytest.approx(math.log(3) / k, rel=1e-4)
        assert moves[0] == pytest.approx(-math.log(3) / k**2, rel=1e-3)


def _comes_to(level, start, k, a):
    """When X, growing at k - a*X from `start`, comes to `level`, and how that moves with k."""
    rest = k / a
    moves = (1.0 / (rest - start) - 1.0 / (rest - level)) / a**2
    return math.log((rest - start) / (rest - level)) / a, moves


@_BOTH
@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
def test_a_level_that_stands_on_a_step_moves_no_time(rtol, engine):
    """N is 3 for good, on the step of its own floor. The held engine tried it a tolerance to
    each side, took the event to be that uncertain, and refused every column for the event that
    W brings on far later."""
    text = """species X, N, W, S, V; X = 0.3; N = 3; W = 0; S = -1; V = 0; k = 1.3; a = 0.05
        J0: -> X; k; J1: X -> ; a*X; J2: -> W; 1 - 0.05*W
        E1: at (floor(X) >= floor(N)): S = time; E2: at (W >= 4): V = V + 1"""
    value, moves = _last(_run(text, 5.0, params=["k"], rtol=rtol, engine=engine), "S")
    at, slope = _comes_to(3.0, 0.3, 1.3, 0.05)
    assert value == pytest.approx(at, rel=20 * rtol)
    assert moves[0] == pytest.approx(slope, rel=100 * rtol)


@_BOTH
@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("over", [3e-3, 1e-4])
def test_a_trigger_that_jumps_to_just_past_its_threshold_moves_with_the_jump(over, rtol, engine):
    """What the trigger reads jumps from 0 to 2 + `over` as Y comes to 0.6, and X, which it
    then is, comes to 2 a moment before. The held engine took the event for one X brings on."""
    k, a, b = 0.9, 0.05, 0.5
    at = math.log(1.0 / 0.6) / b
    start = k / a + (2.0 + over - k / a) * math.exp(a * at)
    text = f"""species X, Y, S; X = {start!r}; Y = 1; S = -1; k = {k}; a = {a}; b = {b}
        J0: -> X; k; J1: X -> ; a*X; J2: Y -> ; b*Y
        E1: at (piecewise(X, Y < 0.6, 0) >= 2): S = time"""
    got = _run(text, 3.0, params=["k", "b"], starts={"X": start}, rtol=rtol, engine=engine)
    value, moves = _last(got, "S")
    assert value == pytest.approx(at, rel=20 * rtol)
    assert moves == pytest.approx([0.0, -at / b], rel=100 * rtol, abs=1e-9)


@_BOTH
@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
def test_a_step_of_a_rate_moves_with_every_parameter_the_rate_does(rtol, engine):
    """A trigger that reads a rate has no gradient of its own, and the held engine found one by
    a difference over the step: dS/dk was 0.19 for 2.75."""
    text = """species X, S; X = 0.3; S = -1; k = 1.3; a = 0.3; w = 2
        J0: -> X; k; J1: X -> ; a*X; E1: at (floor(rateOf(X)*w*4) <= 6): S = time"""
    value, moves = _last(_run(text, 5.0, params=["k", "w"], rtol=rtol, engine=engine), "S")
    first = 1.3 - 0.3 * 0.3
    assert value == pytest.approx(math.log(first * 8.0 / 7.0) / 0.3, rel=20 * rtol)
    assert moves == pytest.approx([1.0 / (0.3 * first), 1.0 / (0.3 * 2.0)], rel=100 * rtol)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("trigger", ["X >= 3", "floor(X) >= 3"])
def test_a_rate_that_steps_at_the_event_changes_the_column_past_it(trigger, rtol):
    """W runs at floor(X), so its column is the sum of how the times of the steps move."""
    text = f"""species X, W, S; X = 0.3; W = 0; S = -1; k = 1.3; a = 0.05
        J0: -> X; k; J1: X -> ; a*X; J2: -> W; floor(X); E1: at ({trigger}): S = time"""
    got = _run(text, 3.0, params=["k"], rtol=rtol)
    steps = [_comes_to(level, 0.3, 1.3, 0.05) for level in (1.0, 2.0, 3.0)]
    value, moves = _last(got, "W")
    assert value == pytest.approx(sum(3.0 - at for at, _ in steps), rel=20 * rtol)
    assert moves[0] == pytest.approx(-sum(slope for _, slope in steps), rel=100 * rtol)


@pytest.mark.parametrize("law", ["min(X, 3)", "max(X, 3)"])
@pytest.mark.parametrize(
    "trigger", ["ceil(X) >= 4", "piecewise(1, X > 3, 0) >= 1", "floor(X) >= 3"]
)
def test_a_rate_that_bends_at_the_event_leaves_the_column_of_its_time(trigger, law):
    """The rate bends as X comes to 3, and the event comes with it or a rounding error later.
    The two are one crossing, and which of them the run meets first changes nothing."""
    text = f"""species X, D, S, V; X = 0.3; D = 0; S = -1; V = 0; k = 1.3; a = 0.05
        J0: -> X; k; J1: X -> ; a*X; J2: -> D; {law}; E1: at ({trigger}): S = time, V = D"""
    for k in (1.05, 1.2, 1.3, 1.41, 1.55, 1.68, 1.73, 1.87, 1.94):
        for rtol in (1e-6, 1e-8, 1e-10):
            _, moves = _last(_run(text, 4.0, {"k": k}, ["k"], rtol=rtol), "S")
            slope = _comes_to(3.0, 0.3, k, 0.05)[1]
            assert moves[0] == pytest.approx(slope, rel=100 * rtol), (k, rtol)


@_BOTH
def test_a_column_with_no_derivative_leaves_the_others_theirs(engine):
    """The time of the step moves with the rate, and has no derivative in the threshold: with
    more of it the event waits for the next step."""
    text = (
        "species X, S; X = 1; S = -1; k = 0.2; th = 3\n"
        "J0: -> X; k*X\nE1: at (floor(X) >= th): S = time\n"
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="the column of th: .*no deriv"):
        _run(text, 9.0, params=["k", "th"], engine=engine)
    _, moves = _last(_run(text, 9.0, params=["k"], engine=engine), "S")
    assert moves == pytest.approx([-math.log(3.0) / 0.04], rel=1e-6)


@_BOTH
@pytest.mark.parametrize("derived", ["q2 = 2*q", "q2 := 2*q"], ids=["parameter", "rule"])
def test_a_parameter_the_trigger_reads_through_another_moves_its_time(derived, engine):
    text = (
        f"species X, S; X = 1; S = -1; k = 0.2; q = 1; {derived}\n"
        "J0: -> X; k*X\nE1: at (floor(X/q2) >= 2): S = time\n"
    )
    _, moves = _last(_run(text, 9.0, params=["k", "q"], engine=engine), "S")
    assert moves == pytest.approx([-math.log(4.0) / 0.04, 1.0 / 0.2], rel=1e-6)


@pytest.mark.parametrize("read_by", ["event", "rate"])
@pytest.mark.parametrize(
    "condition, level, moves",
    [
        ("floor(P) >= 6", lambda w: 6.0, 0.0),
        ("floor(P/w) >= 3", lambda w: 3.0 * w, 3.0),
        ("floor(2*P/w) > 5", lambda w: 3.0 * w, 3.0),
        ("max(P, 3*w) > 3*w", lambda w: 3.0 * w, 3.0),
    ],
)
def test_the_time_of_a_counters_step_moves_as_the_counter_does(read_by, condition, level, moves):
    """The step and the comparison turn at one instant, and move alike. Their two motions, a
    rounding apart, were taken for two that differ, and the columns were refused at one rate
    in four."""
    body = {
        "event": f"E1: at ({condition}): S = time",
        "rate": f"J1: -> S; piecewise(1, {condition}, 0)",
    }[read_by]
    text = f"species P, S; P = 0; S = 0; k = 1; w = 1\nJ0: -> P; k\n{body}\n"
    for k in (0.0097, 0.2926, 0.3373, 1.1232, 1.9301):
        for w in (1.0, 1.13):
            end = round(8.0 / k, 1)
            value, columns = _last(_run(text, end, {"k": k, "w": w}, ["k", "w"]), "S")
            turn = level(w) / k
            slopes = np.array([-turn / k, moves / k])
            want = (turn, slopes) if read_by == "event" else (end - turn, -slopes)
            assert value == pytest.approx(want[0], rel=1e-7)
            assert columns == pytest.approx(want[1], rel=1e-6, abs=1e-6)


_SWEPT = [
    # A trigger of X/a and Y/b, which stand in for X and Y in `turns`, and w, n and c.
    "floor(U + w*V) >= n",
    "floor(U + w*V) + 0.1*U >= n",
    "floor(U) + 0.1*V >= n",
    "ceil(U*V) >= n",
    "piecewise(1, U + w*V >= n, 0) >= 1",
    "piecewise(U, V > c, 0) >= 0.9",
    "U*V + piecewise(0, V < c, 5) >= n + 3",
    "U + piecewise(0, time < c, 10) >= 8",
    "max(U, w*V) >= n",
    "U + w*V >= n",
]


def _turns(trigger, x, y, given):
    """When `trigger` turns true for U = u*exp(k*t) and V = v*exp(j*t), to the last digits."""
    names = {"floor": math.floor, "ceil": math.ceil, "max": max, **given}
    names["piecewise"] = lambda one, holds, other: one if holds else other
    code = compile(trigger, "trigger", "eval")

    def holds(t):
        moving = {"U": x[0] * math.exp(x[1] * t), "V": y[0] * math.exp(y[1] * t), "time": t}
        return eval(code, names, moving)

    if holds(0.0):
        return None
    after = next((t for t in np.linspace(0.0, 8.0, 400) if holds(t)), None)
    if after is None:
        return None
    before = after - 8.0 / 399
    while before < (middle := 0.5 * (before + after)) < after:
        before, after = (before, middle) if holds(middle) else (middle, after)
    return after


@_BOTH
@pytest.mark.parametrize("trigger", _SWEPT)
def test_the_time_of_an_event_moves_as_the_exact_crossing_does(trigger, engine):
    """At growth rates, weights, sizes and tolerances drawn at random, against the crossing of
    the closed solution. Sizes far apart matter: a species of 1e-4 beside one of 100 was
    differenced over a quarter of itself, across more than one stair of its own floor."""
    rng = np.random.default_rng(1804)
    asked = 0
    for _ in range(40):
        a, b = (float(10.0 ** rng.integers(-6, 5)) for _ in range(2))
        k, j = (float(v) for v in rng.uniform(0.1, 0.6, 2))
        u, v = (float(z) for z in rng.uniform(0.3, 1.2, 2))
        given = {"w": float(rng.uniform(0.4, 3.0)), "n": int(rng.integers(2, 5))}
        given["c"] = float(rng.uniform(0.9, 2.0))
        rtol = float(10.0 ** rng.integers(-10, -5))
        turn = _turns(trigger, (u, k), (v, j), given)
        if turn is None:
            continue
        want, apart = [], []
        for moved in ("k", "j", "X", "Y"):
            sides = []
            for h in (1e-5, -1e-5):
                x = (u * (1 + h * (moved == "X")), k * (1 + h * (moved == "k")))
                y = (v * (1 + h * (moved == "Y")), j * (1 + h * (moved == "j")))
                sides.append(_turns(trigger, x, y, given))
            if None in sides:
                break
            up, down = (sides[0] - turn) / 1e-5, (turn - sides[1]) / 1e-5
            want.append(0.5 * (up + down))
            apart.append(abs(up - down))
        if len(want) < 4 or max(apart) > 1e-3 * max(1.0, *map(abs, want)):
            continue
        set_to = "; ".join(f"{name} = {value!r}" for name, value in given.items())
        text = (
            f"species X, Y, S; X = 1; Y = 1; S = -1; k = {k!r}; j = {j!r}; {set_to}\n"
            f"U := X/{a!r}; V := Y/{b!r}\nJ0: -> X; k*X\nJ1: -> Y; j*Y\n"
            f"E1: at ({trigger}): S = time\n"
        )
        got = _run(
            text,
            9.0,
            params=["k", "j"],
            ics=["X", "Y"],
            starts={"X": u * a, "Y": v * b},
            rtol=rtol,
            atol=1e-6 * rtol * min(a, b, 1.0),
            engine=engine,
        )
        fired, by_rate = _last(got, "S")
        by_start = got.sensitivities_ic[-1, list(got.species_names).index("S"), :]
        assert fired == pytest.approx(turn, rel=1e3 * rtol)
        # Each per relative change of what is moved.
        moves = np.concatenate([by_rate * [k, j], by_start * [u * a, v * b]])
        where = (k, j, u, v, a, b, given, rtol)
        assert moves == pytest.approx(want, abs=max(1e3 * rtol, 1e-4) * max(1.0, turn)), where
        asked += 1
    assert asked >= 15


@_BOTH
@pytest.mark.parametrize("t0", [0.1, 0.5, 1.0, 1.3, 2.7])
def test_a_trigger_a_clock_steps_moves_as_the_clock_does(t0, engine):
    """The event comes as the step does, at T0 + 1. The previous engine gave -(T0 + 1)/T0 for
    -1 below T0 = 1, and close to it above (issue #1804)."""
    text = (
        f"species B, C, D; B = 0.5; C = 0; D = 0; kr = 0.1; kd = 0.4; T0 = {t0}\n"
        "J0: -> B; kr*B\nJ1: -> C; 0.01\n"
        "E1: at (C + piecewise(0, time < T0 + 1, 5) >= T0 + 1): B = 2, D = time\n"
    )
    end = t0 + 2.0
    got = _run(text, end, params=["T0", "kr"], engine=engine)
    # B = 2*exp(kr*(end - T0 - 1))
    grown = 2.0 * math.exp(0.1 * (end - t0 - 1.0))
    value, moves = _last(got, "B")
    assert value == pytest.approx(grown, rel=1e-7)
    assert moves == pytest.approx([-0.1 * grown, (end - t0 - 1.0) * grown], rel=1e-6)
    assert _last(got, "D")[1] == pytest.approx([1.0, 0.0], abs=1e-9)


@_BOTH
@pytest.mark.parametrize(
    "one, other",
    [
        ("floor(X + 2*Y) >= 3", "X + 2*Y >= 3"),
        ("X + 2*Y >= 3", "floor(X + 2*Y) >= 3"),
        ("floor(X + 2*Y) >= 3", "ceil(X + 2*Y) > 3"),
        ("piecewise(X, Y > 1, 0) >= 1.2", "Y > 1"),
        ("floor(X + 2*Y) + 0.1*X >= 3", "piecewise(1, X + 2*Y >= 3, 0) >= 1"),
    ],
)
def test_two_events_that_cross_together_are_told_so(one, other, engine):
    """Their times are found two ways, and agree to about ten digits."""
    text = (
        "species X, Y, S, R; X = 1; Y = 0.3; S = -1; R = -1; k = 0.2; j = 0.31\n"
        f"J0: -> X; k*X\nJ1: -> Y; j*Y\nE1: at ({one}): S = time\nE2: at ({other}): R = time\n"
    )
    for j in (0.31, 0.27, 0.36, 0.415):
        got = _run(text, 9.0, {"j": j}, ["k", "j"], ics=["X", "Y"], engine=engine)
        (first, by_s), (second, by_r) = _last(got, "S"), _last(got, "R")
        assert first == pytest.approx(second, rel=1e-9)
        assert by_s == pytest.approx(by_r, rel=1e-6, abs=1e-8)
        assert np.max(np.abs(by_s)) > 1.0


@pytest.mark.parametrize("small", [1e-3, 1e-6, 1e-9])
@pytest.mark.parametrize("large", [1.0, 1e2, 1e4, 1e6])
def test_a_crossing_between_the_stairs_of_a_much_smaller_species(small, large):
    """Y brings the trigger to its threshold while X is between two of its stairs, so only j
    moves the time. The previous engine takes a difference in X over a wider step beside a
    large Y, which can reach across dozens of stairs, and the two halves of it then agree."""
    for u, k, v, j, n in ((2.2, 0.05, 1.0, 0.5, 2.7), (1.2, 0.07, 1.0, 0.6, 1.9)):
        text = (
            f"species X, Y, S; X = {u * small!r}; Y = {v * large!r}; S = -1; k = {k}; j = {j}\n"
            "J0: -> X; k*X\nJ1: -> Y; j*Y\n"
            f"E1: at (floor(X/{small!r}) + 0.1*Y/{large!r} >= {n}): S = time\n"
        )
        turn = math.log((n - math.floor(u)) / 0.1 / v) / j
        value, moves = _last(_run(text, 9.0, params=["k", "j"], atol=1e-22, engine="live"), "S")
        assert value == pytest.approx(turn, rel=1e-7)
        assert moves == pytest.approx([0.0, -turn / j], abs=1e-5 * turn / j)


@_BOTH
def test_a_step_in_a_rule_the_trigger_reads(engine):
    """Nothing in `V >= 3` itself says that V steps."""
    text = _TWO.format("V >= 3") + "\nW := X + 2*Y; V := floor(W)\n"
    ways = {"params": ["k", "j"], "ics": ["X", "Y"], "engine": engine}
    by_rule, written_out = (_run(t, 9.0, **ways) for t in (text, _TWO.format("X + 2*Y >= 3")))
    assert _last(by_rule, "S")[1] == pytest.approx(_last(written_out, "S")[1], rel=1e-7)


@pytest.mark.parametrize(
    "trigger, plain",
    [
        ("(X + 2*Y >= 3)*X >= 0.5", "X + 2*Y >= 3"),
        ("X + 2*(X + 2*Y >= 3) >= 3", "X + 2*Y >= 3"),
        ("(X + 2*Y) % 3 <= 0.5", "X + 2*Y >= 6"),
    ],
)
@_BOTH
def test_a_trigger_that_steps_with_no_function_in_it(trigger, plain, engine):
    """A condition taken as a number, or a remainder: BNGL and the ModelBuilder have both."""

    def moves(condition):
        b = bngsim.ModelBuilder()
        for name, start in (("X", 1.0), ("Y", 0.3), ("S", -1.0)):
            b.add_species(name, start)
        b.add_parameter("k", 0.2)
        b.add_parameter("j", 0.31)
        b.add_reaction([], ["X"], law="k*X")
        b.add_reaction([], ["Y"], law="j*Y")
        b.add_event(condition, {"S": "time()"}, name="E1")
        sim = bngsim.Simulator(
            b.build(), method="ode", switches=engine, sensitivity_params=["k", "j"]
        )
        return _last(sim.run(sample_times=[0.0, 6.0], rtol=1e-10, atol=1e-13), "S")[1]

    assert moves(trigger) == pytest.approx(moves(plain), rel=1e-7)


@pytest.mark.parametrize("size", [1.0, 1e9, 1e14, 1e15])
def test_a_step_of_one_beside_a_large_count_is_no_rounding(size):
    """X = size*exp(k*t) and Y = size*(0.2 + 0.5*t). The previous engine took a step of 1 for the
    rounding of a count of 1e14, and gave the time from differences across it."""
    text = (
        f"species X, Y, S; X = {size!r}; Y = {0.2 * size!r}; S = -1; k = 0.3; q = {0.5 * size!r}\n"
        "J0: -> X; k*X\nJ1: -> Y; q\n"
        f"E1: at (piecewise(1, X + 2*Y >= {3 * size!r}, 0) >= 1): S = time\n"
    )
    got = _run(text, 3.0, params=["k", "q"], atol=1e-13 * size, engine="live")
    turn, moves = _last(got, "S")
    grown = math.exp(0.3 * turn)
    assert grown + 2.0 * (0.2 + 0.5 * turn) == pytest.approx(3.0, rel=1e-8)
    speed = 0.3 * grown + 1.0
    want = [-turn * grown / speed, -2.0 * turn / speed]
    assert moves * [1.0, size] == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("small", [1e-3, 1e-7, 1e-9, 1e-11, 1e-13])
@pytest.mark.parametrize(
    "trigger, good_to",
    [
        # Smooth: the previous engine has these from differences, as for `S + R >= n`.
        ("max(S + R, 0) >= {n}", 2e-3),
        ("abs(S + R) >= {n}", 2e-3),
        ("piecewise(S + R, time > 1, 0) >= {n}", 2e-3),
        ("floor(S + R) >= {n}", 2e-5),
        ("piecewise(1, S + R >= {n}, 0) >= 1", 2e-5),
    ],
)
@_BOTH
def test_a_few_cells_beside_a_great_many_of_another_kind(trigger, good_to, small, engine):
    """S = 1e9*exp(g*t) and R = small*1e9*exp(h*t). A share of R is lost in the rounding of S + R:
    taken for a step, it sent a smooth trigger to the search, which lost it again, and the time
    moved with R by twice what it does, or not at all."""
    size, g, h = 1e9, 0.2, 0.5
    few = small * size
    text = (
        f"species S, R, T; S = {size!r}; R = {few!r}; T = -1; g = {g}; h = {h}\n"
        f"J0: -> S; g*S\nJ1: -> R; h*R\nE1: at ({trigger.format(n=2 * size)}): T = time\n"
    )
    ways = {"params": ["g", "h"], "ics": ["S", "R"], "engine": engine}
    got = _run(text, 5.0, rtol=1e-9, atol=1e-13 * few, **ways)
    turn, moves = _last(got, "T")
    many, few_then = size * math.exp(g * turn), few * math.exp(h * turn)
    assert many + few_then == pytest.approx(2 * size, rel=1e-8)
    speed = g * many + h * few_then
    want = [-turn * many / speed, -turn * few_then / speed]
    assert moves == pytest.approx(want, rel=good_to)
    i = list(got.species_names).index("T")
    want = [-math.exp(g * turn) / speed, -math.exp(h * turn) / speed]
    assert got.sensitivities_ic[-1, i, :] == pytest.approx(want, rel=good_to)


@pytest.mark.parametrize("trigger", ["max({}, 0) >= 2e9", "piecewise({}, time > 1, 0) >= 2e9"])
def test_a_smooth_trigger_in_a_call_moves_its_time_as_it_does_alone(trigger):
    """The previous engine has no need to look for a crossing where only rounding bends it."""
    text = (
        "species S, R, T; S = 1e9; R = 1e-3; T = -1; g = 0.2; h = 0.5\n"
        "J0: -> S; g*S\nJ1: -> R; h*R\nE1: at ({}): T = time\n"
    )
    in_a_call, alone = (
        _run(text.format(t), 5.0, params=["g", "h"], ics=["S", "R"], atol=1e-16, engine="live")
        for t in (trigger.format("S + R"), "S + R >= 2e9")
    )
    i = list(alone.species_names).index("T")
    for name in ("sensitivities", "sensitivities_ic"):
        one, other = (getattr(r, name)[-1, i, :] for r in (in_a_call, alone))
        assert one == pytest.approx(other, rel=1e-9)


@pytest.mark.parametrize("grows", [1.0, 1e2, 1e3, 1e5])
@pytest.mark.parametrize("few", [0.1, 0.5, 1.0, 1.2, 1.5])
@_BOTH
def test_a_few_cells_beside_a_great_many_that_hardly_grow(few, grows, engine):
    """S comes up from 1e9 by so little that its rounding is much of what moving R does to the
    time. A move too short to shift the time by one rounding of S leaves S where it is, and the
    search took the time that R alone gives: 1.6 times what it is for 1 cell and a growth of 1."""
    h, about = 0.5, 2.5
    level = 1e9 + grows * about + few * math.exp(h * about)
    text = (
        f"species S, R, T; S = 1e9; R = {few!r}; T = -1; q = {grows!r}; h = {h}\nJ0: -> S; q\n"
        f"J1: -> R; h*R\nE1: at (piecewise(1, S + R >= {level!r}, 0) >= 1): T = time\n"
    )
    got = _run(text, 5.0, params=["q", "h"], ics=["R"], rtol=1e-9, atol=1e-10, engine=engine)
    turn, moves = _last(got, "T")
    assert turn == pytest.approx(about, rel=1e-5)
    then = few * math.exp(h * turn)
    speed = grows + h * then
    assert moves == pytest.approx([-turn / speed, -turn * then / speed], rel=5e-5)
    i = list(got.species_names).index("T")
    assert got.sensitivities_ic[-1, i, :] == pytest.approx([-math.exp(h * turn) / speed], rel=5e-5)


@pytest.mark.parametrize(
    "many, few, grows, h",
    [
        (1.2e7, 9e-3, 6.0, 0.12),
        (1.2e10, 0.22, 3.8e5, 0.23),
        (2.7e8, 250.0, 72.0, 0.2),
        (4.9e9, 1.8e-2, 6.4e3, 0.35),
    ],
)
@_BOTH
def test_a_few_cells_that_count_for_a_thousandth(many, few, grows, h, engine):
    """Moving R shifts the time by some tens of roundings of S. The two sides are apart by one,
    which is no reason for a shorter move: that was 15% off for the first of these, and gave 0
    for the others, as S then stood still at both sides."""
    about = 2.0
    level = many + grows * about + 1e-3 * few * math.exp(2.0 * h * about)
    text = (
        f"species S, R, T; S = {many!r}; R = {few!r}; T = -1; q = {grows!r}; h = {h}\n"
        "J0: -> S; q\nJ1: -> R; h*R\n"
        f"E1: at (piecewise(1, S + 1e-3*R*R/{few!r} >= {level!r}, 0) >= 1): T = time\n"
    )
    got = _run(text, 3.0, ics=["R"], rtol=1e-9, atol=1e-12 * few, engine=engine)
    i = list(got.species_names).index("T")
    turn = got.species[-1, i]
    assert turn == pytest.approx(about, rel=1e-3)
    then = 1e-3 * few * math.exp(2.0 * h * turn)
    want = -2.0 * then / few / (grows + 2.0 * h * then)
    assert got.sensitivities_ic[-1, i, 0] == pytest.approx(want, rel=2e-2)


@pytest.mark.parametrize("size", [1e6, 1e9, 1e12])
@pytest.mark.parametrize("p", [1e-3, 1.0, 1e3])
@_BOTH
def test_a_small_parameter_added_to_a_great_many(p, size, engine):
    """1e-5 of p is lost beside S, as 1e-5 of a small species is: its column came out 0."""
    level = size * math.exp(0.5) + p
    text = (
        f"species S, T; S = {size!r}; T = -1; g = 0.2; p = {p!r}\nJ0: -> S; g*S\n"
        f"E1: at (piecewise(1, S + p >= {level!r}, 0) >= 1): T = time\n"
    )
    got = _run(text, 5.0, params=["p"], rtol=1e-10, atol=1e-10, engine=engine)
    turn, moves = _last(got, "T")
    assert turn == pytest.approx(2.5, rel=1e-6)
    assert moves * 0.2 * size * math.exp(0.2 * turn) == pytest.approx([-1.0], rel=5e-5)


@pytest.mark.parametrize("a, b", [(1.0, 1.0), (1e-9, 1e3), (1e-12, 1e9)])
@_BOTH
def test_a_curved_trigger_on_species_in_very_different_units(a, b, engine):
    """X/a and Y/b come out alike, so X is not lost beside Y. Moved far enough for a sum of the
    two to show it, X bends the trigger, and the time was 3e-6 off."""
    text = (
        f"species X, Y, S; X = {0.9 * a!r}; Y = {0.8 * b!r}; S = -1; k = 0.3; j = 0.21\n"
        f"U := X/{a!r}; V := Y/{b!r}\nJ0: -> X; k*X\nJ1: -> Y; j*Y\n"
        "E1: at (floor(U*U + V) >= 5): S = time\n"
    )
    got = _run(text, 4.0, params=["k", "j"], rtol=1e-12, atol=1e-15 * a, engine=engine)
    turn, moves = _last(got, "S")
    u, v = 0.9 * math.exp(0.3 * turn), 0.8 * math.exp(0.21 * turn)
    assert u * u + v == pytest.approx(5.0, rel=1e-9)
    speed = 2.0 * 0.3 * u * u + 0.21 * v
    assert moves == pytest.approx([-2.0 * turn * u * u / speed, -turn * v / speed], rel=1e-8)


@pytest.mark.parametrize("large", [1.0, 1e6, 1e9, 1e12])
@_BOTH
def test_a_large_species_that_does_not_move_costs_a_curved_trigger_nothing(large, engine):
    """N stands still and nothing is added to it, so no move of X or Y is lost beside it. A move
    of a share of N would bend the trigger: the columns came out good to 2e-6 only."""
    text = (
        f"species X, Y, N, S; X = 0.9; Y = 0.8; N = {large!r}; S = -1; k = 0.3; j = 0.21\n"
        f"J0: -> X; k*X\nJ1: -> Y; j*Y\nE1: at (floor(X*X + Y) >= 5*N/{large!r}): S = time\n"
    )
    got = _run(text, 4.0, params=["k", "j"], rtol=1e-12, atol=1e-15, engine=engine)
    turn, moves = _last(got, "S")
    u, v = 0.9 * math.exp(0.3 * turn), 0.8 * math.exp(0.21 * turn)
    assert u * u + v == pytest.approx(5.0, rel=1e-9)
    speed = 2.0 * 0.3 * u * u + 0.21 * v
    assert moves == pytest.approx([-2.0 * turn * u * u / speed, -turn * v / speed], rel=1e-8)


@pytest.mark.parametrize("large", [1e3, 1e6, 1e9, 1e12])
@pytest.mark.parametrize(
    "trigger, moves",
    [
        # Y is 2.5 all along, and half way up a stair.
        ("floor(Y) + X >= 2 + 2*{n}", 0.0),
        ("piecewise(1, X + piecewise(0, Y > 2, {n}) >= 2*{n}, 0) >= 1", 0.0),
        ("piecewise(1, X + Y - 2.5 >= 2*{n}, 0) >= 1", -1.0),
    ],
)
@_BOTH
def test_a_small_species_is_not_moved_past_its_own_steps(trigger, moves, large, engine):
    text = (
        f"species X, Y, S; X = {large!r}; Y = 2.5; S = -1; q = {0.4 * large!r}\n"
        f"J0: -> X; q\nE1: at ({trigger.format(n=large)}): S = time\n"
    )
    got = _run(text, 5.0, ics=["Y"], atol=1e-13 * large, engine=engine)
    i = list(got.species_names).index("S")
    assert got.species[-1, i] == pytest.approx(2.5, rel=1e-6)
    assert got.sensitivities_ic[-1, i, 0] * 0.4 * large == pytest.approx(moves, abs=1e-3)


@pytest.mark.parametrize("trigger", ["floor(X) >= 3", "piecewise(1, X >= 3, 0) >= 1"])
def test_a_step_one_species_alone_comes_to_keeps_its_quotient(trigger):
    """X is 3 at the crossing whatever the trigger does there, so the previous engine has no need
    to look for it again, which would cost a run that fires often several times as much."""
    got, plain = (
        _run(_TWO.format(t), 9.0, params=["k", "j"], ics=["X", "Y"], engine="live")
        for t in (trigger, "X >= 3")
    )
    assert _last(got, "S")[1] == pytest.approx(_last(plain, "S")[1], rel=1e-13)


@_BOTH
@pytest.mark.parametrize("trigger", ["floor(X) >= 3", "piecewise(1, X >= 3, 0) >= 1"])
def test_a_step_is_found_late_in_a_run(trigger, engine):
    """At a time of 1e9 one rounding of the clock takes X past the whole of its difference, and
    the trigger is flat there. The previous engine refused, as if X only touched 3."""
    begin = 1e9
    model = bngsim.Model.from_antimony_string(
        f"species X, S; X = 1; S = -1; k = 0.2; begin = {begin!r}\nJ0: -> X; k*X\n"
        f"E1: at ({trigger}): S = time - begin\n"
    )
    sim = bngsim.Simulator(model, method="ode", switches=engine, sensitivity_params=["k"])
    got = sim.run(sample_times=[begin, begin + 9.0], rtol=1e-9, atol=1e-10)
    fired, moves = _last(got, "S")
    assert fired == pytest.approx(math.log(3.0) / 0.2, rel=1e-4)
    assert moves == pytest.approx([-math.log(3.0) / 0.2**2], rel=1e-4)


@pytest.mark.parametrize("trigger, what", [("X + floor(q) >= 4", "q"), ("X + floor(Z) >= 3", "Z")])
def test_a_value_that_stands_on_a_stair_has_no_derivative_and_the_others_do(trigger, what):
    """q = 2 and Z = 1 stand where their floor steps, and nothing moves them in the run. The
    previous engine gave -625,000 for q. The held engine gives the derivative on the side they
    are on."""
    text = (
        "species X, Z, S; X = 1; Z = 1; S = -1; k = 0.2; q = 2\nJ0: -> X; k*X\n"
        f"E1: at ({trigger}): S = time\n"
    )
    asked = {"params": ["k", "q"]} if what == "q" else {"params": ["k"], "ics": ["Z"]}
    with pytest.raises(bngsim.SensitivityUnsupportedError, match=f"{what}: .* no derivative"):
        _run(text, 9.0, engine="live", **asked)
    _, moves = _last(_run(text, 9.0, params=["k"], engine="live"), "S")
    assert moves == pytest.approx([-math.log(2.0) / 0.2**2], rel=1e-7)


@_BOTH
def test_a_trigger_that_turns_a_corner_in_time_as_it_crosses(engine):
    """X = k*t comes to 2 at t = 2, where the trigger starts to climb twice as fast: it is
    reached later at the one speed and earlier at the other. A corner at t = 1 is no matter."""
    text = "species X, S; X = 0; S = -1; k = 1\nJ0: -> X; k\nE1: at ({}): S = time\n"
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="no derivative"):
        _run(text.format("X + max(0, time - 2) >= 2"), 9.0, params=["k"], engine=engine)
    got = _run(text.format("X + max(0, time - 1) >= 2"), 9.0, params=["k"], engine=engine)
    assert _last(got, "S")[1] == pytest.approx([-0.75], rel=1e-7)


def test_two_events_that_part_with_a_parameter_are_refused():
    """One of them steps as Y comes to 1 and the other as X comes to 2, at one instant here."""
    text = (
        "species X, Y, S, R; X = 1; Y = 0.5; S = -1; R = -1; k = 0.2; j = 0.2\n"
        "J0: -> X; k*X\nJ1: -> Y; j*Y\n"
        "E1: at (floor(Y) >= 1): S = time\nE2: at (floor(X) >= 2): R = time\n"
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="move differently"):
        _run(text, 9.0, params=["k", "j"], engine="live")


@pytest.mark.parametrize("rtol", [1e-4, 1e-7, 1e-10])
def test_a_step_that_is_not_at_the_crossing_leaves_the_columns_bit_for_bit(rtol):
    """The previous engine looks for the crossing only where the trigger steps at it: a step
    elsewhere costs a trigger none of its own derivative."""
    got = [
        _run(_TWO.format(t), 9.0, params=["k", "j"], ics=["X", "Y"], rtol=rtol, engine="live")
        for t in ("X + 2*Y >= 3", "X + 2*Y + piecewise(0, time < 100, 1) >= 3")
    ]
    assert np.array_equal(got[0].sensitivities, got[1].sensitivities)
    assert np.array_equal(got[0].sensitivities_ic, got[1].sensitivities_ic)


# ─── How often it fires ──────────────────────────────────────────────────────


@pytest.mark.parametrize("params", [None, ["k"]], ids=["plain", "columns"])
@pytest.mark.parametrize("trigger", ["floor(P) >= 6", "floor(P) > 5", "floor(P/2) >= 3"])
def test_an_event_on_the_steps_of_a_counter_fires_once(trigger, params):
    """P counts up at a constant rate. The trigger turns with the step of the floor and with
    the comparison, which the plan can place a rounding error apart. Planned again from the
    counter as the run integrated it, the trigger was false between the two and the event
    fired a second time, in one run of a hundred."""
    text = f"species P, N; P = 0; N = 0; k = 1\nJ0: -> P; k\nE1: at ({trigger}): N = N + 1\n"
    more = {}
    for k in (0.0141, 0.0564, 0.0853, 0.1128, 0.2189, 0.2241, 0.3887, 0.7575, 0.7828, 0.8756):
        for rtol in (1e-6, 1e-7, 1e-8):
            got = _run(text, round(7.0 / k, 1), {"k": k}, params, rtol=rtol)
            if got.species[-1, 1] != 1.0:
                more[k, rtol] = got.species[-1, 1]
    assert not more


def test_an_event_that_sets_its_counter_back_fires_at_each_step_it_comes_to_again():
    text = (
        "species P, N; P = 0; N = 0; k = 1\nJ0: -> P; k\n"
        "E1: at (floor(P) >= 6): N = N + 1, P = 0\n"
    )
    for k in (0.2189, 0.7828, 1.0, 2.2414):
        assert _run(text, 45.0 / k, {"k": k}, rtol=1e-7).species[-1, 1] == 7.0, k


@pytest.mark.parametrize("params", [None, ["d"]], ids=["plain", "columns"])
@pytest.mark.parametrize(
    "trigger", ["piecewise(X, Y < 0.6, 0) >= 2", "Y < 0.6", "floor(Y/0.6) <= 0"]
)
def test_an_event_that_turns_the_state_back_at_a_rate_laws_switch_fires_each_time(trigger, params):
    """Y falls through 0.6, where a rate law switches too, and the event lifts it by 1. The held
    engine went on with the rate law past the switch, did not see Y come down through 0.6 the
    next time, and lost that firing without a word."""
    text = f"""species X, Y, Z, N; X = 5; Y = 1; Z = 0; N = 0; d = 0.2
        J1: Y -> ; d*Y; J2: -> Z; piecewise(2, Y < 0.6, 1)
        E1: at ({trigger}): Y = Y + 1, N = N + 1"""
    first, again = math.log(1.0 / 0.6) / 0.2, math.log(1.6 / 0.6) / 0.2
    end = first + 3.5 * again
    lost = {}
    for rtol in (1e-6, 3e-6, 1e-7, 3e-7, 1e-8, 3e-8, 1e-9, 3e-9, 1e-10, 3e-10, 1e-11):
        got = _run(text, end, params=params, rtol=rtol)
        if got.species[-1, 3] != 4.0 or abs(got.species[-1, 2] - end) > 1e-4:
            lost[rtol] = got.species[-1].tolist()
    assert not lost
