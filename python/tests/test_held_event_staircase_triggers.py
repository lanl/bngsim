"""Events of the held engine whose trigger steps or is flat (issue #2428).

``at (floor(X) >= 3)``, ``at (max(X, 3) <= 3)`` and ``at (piecewise(X, Y > 1, 0) >= 2)`` turn
true at an ordinary instant, but what they compare is flat past it, or jumps over the
threshold. The time such an event fires at moves with the parameters all the same, and it
fires once.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _run(text, end, values=None, params=None, ics=None, rtol=1e-10):
    model = bngsim.Model.from_antimony_string(text)
    for name, value in (values or {}).items():
        model.set_param(name, value)
    sim = bngsim.Simulator(
        model, method="ode", switches="held", sensitivity_params=params, sensitivity_ic=ics
    )
    return sim.run(sample_times=[0.0, end], rtol=rtol, atol=1e-13)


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


@pytest.mark.parametrize("trigger", _FALLING + _RISING)
def test_the_time_of_an_event_on_a_flat_trigger_moves_as_its_crossing_does(trigger):
    """X = X0*exp(r*t) comes to 3 at ln(3/X0)/r. The held engine gave 0 for how that time moves
    in all but the first trigger of each list, and its own time as the default engine does."""
    x0, r = (10.0, -0.2) if trigger in _FALLING else (1.0, 0.2)
    text = (
        f"species X, S; X = {x0}; S = -1; k = 0.2\n"
        f"J0: {'X -> ' if r < 0 else '-> X'}; k*X\nE1: at ({trigger}): S = time\n"
    )
    result = _run(text, 9.0, params=["k"], ics=["X"])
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
def test_the_time_of_an_event_on_a_stepping_trigger_matches_finite_differences(trigger):
    text = _TWO.format(trigger)
    params = {"k": 0.2, "j": 0.31, "q": 1.5}
    _, moves = _last(_run(text, 9.0, params=list(params), rtol=1e-11), "S")
    fd = []
    for name, value in params.items():
        h = 1e-5 * value
        up, down = (_run(text, 9.0, {name: value + d}, rtol=1e-11).species[-1] for d in (h, -h))
        fd.append((up - down)[2] / (2.0 * h))
    assert np.max(np.abs(fd)) > 1.0
    assert moves == pytest.approx(fd, abs=2e-4, rel=1e-5)


@pytest.mark.parametrize("trigger", ["floor(max(X, Y)) >= 3", "floor(max(X, Y)) + 0.001*Z >= 3"])
def test_a_step_two_things_come_to_at_once_refuses_the_columns_that_part_them(trigger):
    """X and Y come to 3 together, and the event fires with the first of them. More of either
    has it fire earlier and less of it does not have it fire later, so its time has no
    derivative in either rate. It has one, 0, in a rate that moves neither."""
    text = (
        "species X, Y, Z, S; X = 1; Y = 1; Z = 1; S = -1; k = 0.2; j = 0.2; z = 0.1\n"
        f"J0: -> X; k*X\nJ1: -> Y; j*Y\nJ2: -> Z; z*Z\nE1: at ({trigger}): S = time\n"
    )
    for name in ("k", "j"):
        with pytest.raises(bngsim.SensitivityUnsupportedError, match="no derivative"):
            _run(text, 9.0, params=[name])
    _, moves = _last(_run(text, 9.0, params=["z"]), "S")
    assert moves == pytest.approx([0.0])


@pytest.mark.parametrize("end", [20.0, 200.0])
def test_a_species_small_beside_another_the_trigger_reads_moves_its_time(end):
    """The trigger jumps where D, of 1e-6, passes 5e-7, and reads N, of 100, too. Moved by a
    share of the larger one, D did not come to its gate at all, and the time of the event
    did not move with ka in a run to 20."""
    text = (
        "species G, N, D, S; G = 1e-6; N = 100; D = 0; S = -1; ka = 0.1\n"
        "J0: G -> D; ka*G\nJ1: -> N; 0.01*N\n"
        "E1: at (piecewise(N, D > 5e-7, 0) >= 50): S = time\n"
    )
    fired, moves = _last(_run(text, end, params=["ka"], rtol=1e-11), "S")
    assert fired == pytest.approx(math.log(2.0) / 0.1, rel=1e-5)
    assert moves == pytest.approx([-math.log(2.0) / 0.01], rel=1e-5)


def test_a_large_count_that_changes_slowly_moves_its_time():
    """X comes up to 1000000 at 0.04 a unit of time, and levels off 4 above it: moved by 1e-5
    of itself, ten molecules, it does not come to the step in the run."""
    text = (
        "species X, S; X = 999999; S = -1; d = 0.01; a = 0.05\n"
        "J0: -> X; d*999999 + a - d*X\nE1: at (floor(X) >= 1000000): S = time\n"
    )
    # X = 999999 + (a/d)*(1 - exp(-d*t))
    fired, moves = _last(_run(text, 200.0, params=["a"], rtol=1e-11), "S")
    assert fired == pytest.approx(-math.log(1.0 - 0.01 / 0.05) / 0.01, rel=1e-3)
    assert moves == pytest.approx([-(1 / 0.05**2) / (1.0 - 0.01 / 0.05)], rel=1e-3)


@pytest.mark.parametrize("start, every", [(100000.5, 2), (300000.5, 10), (3300000.5, 100)])
def test_every_nth_step_of_a_large_count_moves_its_time(start, every):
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
    model = bngsim.Model.from_antimony_string(text)
    model.set_concentration("X", start)
    result = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["k"]).run(
        sample_times=[0.0, 1.5 * at], rtol=1e-10, atol=1e-13
    )
    fired, moves = _last(result, "S")
    assert fired == pytest.approx(at, rel=1e-3)
    assert moves[0] == pytest.approx(-at / 0.2, rel=1e-3)


def test_two_things_at_once_are_not_taken_for_one_by_their_smallest_moves():
    """X and Y step together beside a species near 0, whose size sets how small a move is
    tried. Moves the clock cannot show gave dS/dk = -14.23, between its two one-sided values."""
    text = (
        "species X, Y, Z, S; X = 1; Y = 1; Z = 1e-12; S = -1; k = 0.2; j = 0.2; "
        "J0: -> X; k*X; J1: -> Y; j*Y; J2: -> Z; k - 0.2; J3: Z -> ; Z; "
        "E1: at (floor(max(X, Y)) + Z >= 3): S = time;"
    )
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(text),
        method="ode",
        switches="held",
        sensitivity_params=["k"],
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="no derivative"):
        sim.run(sample_times=[0.0, 8.0], rtol=1e-11, atol=1e-8)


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


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
def test_a_level_that_stands_on_a_step_moves_no_time(rtol):
    """N is 3 for good, on the step of its own floor. The held engine tried it a tolerance to
    each side, took the event to be that uncertain, and refused every column for the event that
    W brings on far later."""
    text = """species X, N, W, S, V; X = 0.3; N = 3; W = 0; S = -1; V = 0; k = 1.3; a = 0.05
        J0: -> X; k; J1: X -> ; a*X; J2: -> W; 1 - 0.05*W
        E1: at (floor(X) >= floor(N)): S = time; E2: at (W >= 4): V = V + 1"""
    value, moves = _last(_run(text, 5.0, params=["k"], rtol=rtol), "S")
    at, slope = _comes_to(3.0, 0.3, 1.3, 0.05)
    assert value == pytest.approx(at, rel=20 * rtol)
    assert moves[0] == pytest.approx(slope, rel=100 * rtol)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("over", [3e-3, 1e-4])
def test_a_trigger_that_jumps_to_just_past_its_threshold_moves_with_the_jump(over, rtol):
    """What the trigger reads jumps from 0 to 2 + `over` as Y comes to 0.6, and X, which it
    then is, comes to 2 a moment before. The held engine took the event for one X brings on."""
    k, a, b = 0.9, 0.05, 0.5
    at = math.log(1.0 / 0.6) / b
    start = k / a + (2.0 + over - k / a) * math.exp(a * at)
    text = f"""species X, Y, S; X = {start!r}; Y = 1; S = -1; k = {k}; a = {a}; b = {b}
        J0: -> X; k; J1: X -> ; a*X; J2: Y -> ; b*Y
        E1: at (piecewise(X, Y < 0.6, 0) >= 2): S = time"""
    model = bngsim.Model.from_antimony_string(text)
    model.set_concentration("X", start)
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["k", "b"])
    value, moves = _last(sim.run(sample_times=[0.0, 3.0], rtol=rtol, atol=1e-13), "S")
    assert value == pytest.approx(at, rel=20 * rtol)
    assert moves == pytest.approx([0.0, -at / b], rel=100 * rtol, abs=1e-9)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
def test_a_step_of_a_rate_moves_with_every_parameter_the_rate_does(rtol):
    """A trigger that reads a rate has no gradient of its own, and the held engine found one by
    a difference over the step: dS/dk was 0.19 for 2.75."""
    text = """species X, S; X = 0.3; S = -1; k = 1.3; a = 0.3; w = 2
        J0: -> X; k; J1: X -> ; a*X; E1: at (floor(rateOf(X)*w*4) <= 6): S = time"""
    value, moves = _last(_run(text, 5.0, params=["k", "w"], rtol=rtol), "S")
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


def test_a_column_with_no_derivative_leaves_the_others_theirs():
    """The time of the step moves with the rate, and has no derivative in the threshold: with
    more of it the event waits for the next step."""
    text = (
        "species X, S; X = 1; S = -1; k = 0.2; th = 3\n"
        "J0: -> X; k*X\nE1: at (floor(X) >= th): S = time\n"
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="the column of th: .*no deriv"):
        _run(text, 9.0, params=["k", "th"])
    _, moves = _last(_run(text, 9.0, params=["k"]), "S")
    assert moves == pytest.approx([-math.log(3.0) / 0.04], rel=1e-6)


@pytest.mark.parametrize("derived", ["q2 = 2*q", "q2 := 2*q"], ids=["parameter", "rule"])
def test_a_parameter_the_trigger_reads_through_another_moves_its_time(derived):
    text = (
        f"species X, S; X = 1; S = -1; k = 0.2; q = 1; {derived}\n"
        "J0: -> X; k*X\nE1: at (floor(X/q2) >= 2): S = time\n"
    )
    _, moves = _last(_run(text, 9.0, params=["k", "q"]), "S")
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
