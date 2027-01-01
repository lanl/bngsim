"""Switches late in a long run on the held engine (issue #1836).

CVODES adds each step to its time. Over 2^50 time units the doubles there are
a quarter apart, so the short steps it starts with after a switch were rounded
onto them or lost: a counter that switches a species on near the end of such a
run gave that species 30% off, and its sensitivity 77% off, with a tighter
tolerance making both worse. The held engine starts CVODES' time at 0 again at
each restart (``src/solver_clock.hpp``), so what is checked here is that a
switch is followed as closely late in a run as early in one:

* a species that a counter, the time or an event switches on, by its closed
  form, plain and with its sensitivity, over 2^4 to 2^50 time units and from a
  start as far out;
* a second switch that the state makes soon after, where the rate from there
  on steps, bends or is not finite at the crossing itself;
* the sensitivity of a rate that bends with an unbounded slope: its first
  moments are on the time scale of the state that crosses and not of a counter
  that is as large as the time, and the crossing's own rounding is made up for;
* two changes whose order matters are refused also where the doubles of the
  run are too far apart to tell their times apart;
* an integration that fails after a late switch says what its times count
  from;
* moving a switch a little moves the run a little, late or early: its first
  step after the switch does not follow the distance to the next row.

``n_roundoff_steps`` is 0 throughout. The closed forms are in ``u``, the time
since the late switch.
"""

from __future__ import annotations

import math
import re
import warnings

import bngsim
import numpy as np
import pytest

# The longest run whose rows a quarter apart are doubles, as the crossings are.
LONGEST = 50
K = 2.0
# When X = 1 - exp(-K u) comes to 0.5.
CROSSES = math.log(2.0) / K
ROWS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _model(text: str, **values: float) -> bngsim.Model:
    """The model with the `values` of its parameters, which libantimony would round to the 15
    digits it writes."""
    model = bngsim.Model.from_antimony_string(text)
    for name, value in values.items():
        model.set_param(name, value)
    return model


def _run(model, rows, rtol, params=None):
    """A run with no warning and no step lost to the rounding of the time."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", bngsim.RoundoffStepWarning)
        sim = bngsim.Simulator(model, "ode", sensitivity_params=params)
        res = sim.run(sample_times=rows, rtol=rtol, atol=rtol / 100, timeout=120)
    assert res.solver_stats["n_roundoff_steps"] == 0
    return res


def _of(res, name) -> np.ndarray:
    return np.asarray(res.species)[1:, list(res.species_names).index(name)]


def _column(res, name) -> np.ndarray:
    return np.asarray(res.sensitivities)[1:, list(res.species_names).index(name), 0]


SWITCHES = {
    # What switches X on `on` after 0, and the value of sigma that does.
    "a counter": ("piecewise(k*(1-X), C >= sigma, 0)", lambda on: on + 0.5),
    "the time": ("piecewise(k*(1-X), time >= sigma, 0)", lambda on: on),
}


def _late(switch: str, on: float, more: str = "") -> bngsim.Model:
    """X goes to 1 from when `switch` turns on, `on` after 0."""
    law, sigma = SWITCHES[switch]
    return _model(
        f"species C = 0.5; species X = 0; species Z = 0; k = {K}; sigma = 1;\n"
        f"R0: -> C; 1;\nR1: -> X; {law};\n{more}",
        sigma=sigma(on),
    )


@pytest.mark.parametrize("switch", SWITCHES)
@pytest.mark.parametrize("rtol", [1e-4, 1e-8, 1e-11])
def test_a_late_switch_is_followed_as_an_early_one_is(switch, rtol):
    u = np.array(ROWS)
    for power in (4, 20, 34, 46, LONGEST):
        on = 2.0**power
        rows = [0.0, *(on + u)]
        plain = _run(_late(switch, on), rows, rtol)
        cols = _run(_late(switch, on), rows, rtol, ["sigma"])
        for res in (plain, cols):
            assert _of(res, "X") == pytest.approx(-np.expm1(-K * u), rel=60 * rtol), power
            assert _of(res, "C") == pytest.approx(on + 0.5 + u, rel=1e-12), power
        want = -K * np.exp(-K * u)
        assert _column(cols, "X") == pytest.approx(want, rel=60 * rtol, abs=60 * rtol), power


def test_a_late_event_is_followed_as_an_early_one_is():
    u = np.array(ROWS)
    for power in (4, 34, LONGEST):
        on = 2.0**power
        text = f"species X = 0; k = {K}; on = 1; R1: X -> ; k*X; at (time >= on): X = 1;"
        res = _run(_model(text, on=on), [0.0, *(on + u)], 1e-9)
        assert _of(res, "X") == pytest.approx(np.exp(-K * u), rel=1e-7, abs=1e-9), power


@pytest.mark.parametrize("length", [4, 20, 34, 46, LONGEST])
def test_a_strict_event_beside_a_late_switch_takes_no_time_from_it(length):
    # `time > on` is first true a double after `on`, which is up to a quarter later here. The event
    # reads X there, and the run goes on from there with nothing of X's way left out.
    on = 2.0**length
    u = np.array(ROWS[1:])
    text = f"""
    species X = 0, Y = 0; k = {K}; on = 1;
    R1: -> X; piecewise(k*(1-X), time >= on, 0);
    E1: at (time > on): Y = X;
    """
    res = _run(_model(text, on=on), [0.0, *(on + u)], 1e-9, ["on"])
    assert _of(res, "X") == pytest.approx(-np.expm1(-K * u), rel=1e-7)
    assert _column(res, "X") == pytest.approx(-K * np.exp(-K * u), rel=1e-7, abs=1e-8)
    assert _of(res, "Y") == pytest.approx(-math.expm1(-K * np.spacing(on)), rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("start", [1e3, 1e6, 1e9])
def test_a_switch_soon_after_a_far_start(start):
    # X is switched on 8 after the start and off 2 after that, and decays.
    text = (
        f"species X = 0; k = {K}; on = 1; off = 2;\n"
        "R1: -> X; piecewise(k, time >= on && time < off, 0); R2: X -> ; k*X;"
    )
    u = np.array([8.5, 9.0, 10.0, 11.0, 12.0])
    want = np.where(
        u < 10, -np.expm1(-K * (u - 8)), -math.expm1(-K * 2) * np.exp(-K * np.maximum(u - 10, 0))
    )
    res = _run(_model(text, on=start + 8, off=start + 10), [start, *(start + u)], 1e-9, ["on"])
    assert _of(res, "X") == pytest.approx(want, rel=1e-7)
    assert _column(res, "X") == pytest.approx(-K * np.exp(-K * (u - 8)), rel=1e-7)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(("jacobian", "codegen"), [("auto", True), ("auto", False), ("fd", True)])
def test_each_jacobian_is_read_at_the_runs_time(jacobian, codegen, sparse):
    # X follows S a thousand times faster than S moves, at a rate that reads the time. With the
    # solver's own time in it that rate would be next to nothing, and no step could be longer than
    # a thousandth. The sixty that only decay make the model large enough for the sparse Jacobian
    # to be compiled.
    on = 2.0**20
    text = """
    species X = 0, S = 1; on = 1; k = 1e-3;
    R1: -> X; piecewise(k*time*(S - X), time >= on, 0);
    R2: S -> ; piecewise(0.5*S, time >= on, 0);
    """ + "".join(f"species B{i} = 1; D{i}: B{i} -> ; B{i};\n" for i in range(60))
    sim = bngsim.Simulator(
        _model(text, on=on),
        "ode",
        jacobian=jacobian,
        codegen=codegen,
        force_dense_linear_solver=not sparse,
        force_sparse_linear_solver=sparse,
    )
    u = np.array([1.0, 2.0, 4.0])
    res = sim.run(sample_times=[0.0, *(on + u)], rtol=1e-6, atol=1e-8)
    assert _of(res, "S") == pytest.approx(np.exp(-0.5 * u), rel=1e-3)
    assert _of(res, "X") == pytest.approx(np.exp(-0.5 * u), rel=2e-3)
    assert res.solver_stats["n_steps"] < 300


@pytest.mark.parametrize(("fast", "too_slow"), [(1e4, (1e-4, 1e-6)), (1e8, (1e-2,))])
@pytest.mark.parametrize(
    ("law", "of"),
    [
        ("(X-Xth)^0.5", np.sqrt),
        ("(X-Xth)^0.5/(1e-3+(X-Xth)^0.5)", lambda d: np.sqrt(d) / (1e-3 + np.sqrt(d))),
    ],
)
def test_an_unbounded_slope_beside_a_far_faster_species(law, of, fast, too_slow):
    # X rests on its threshold until `on`. The first moments past it are worked out on the time
    # scale of the fastest species, over which X moves by a few doubles or by none: where it is
    # rounded back onto the threshold the rate is the other side's, 0. That was taken for a slope
    # with a bound, and the solver went on from there by steps of 2e-17, each of them back to
    # where it began. It did so after an early switch too.
    u = np.array(ROWS)
    for on in (1e-6, 2.1, 2.0**30, 2.0**LONGEST):
        made = (
            f"species A = 1; A' = piecewise(-{fast}*A, time >= on, 0); species X = 0.5; X' = "
            "piecewise(v, time >= on, 0); species Z = 0; on = 1; v = 0.5; Xth = 0.5;\n"
            f"R2: -> Z; piecewise({law}, X > Xth, 0);"
        )
        res = _run(_model(made, on=on), [0.0, *(on + u)], 1e-8, ["Xth"])
        gone = 0.5 * ((on + u) - on)
        assert _column(res, "Z") == pytest.approx(-of(gone) / 0.5, rel=1e-5), on
        # So much slower, X moves by a few doubles, or by none, in any time that A takes: refused,
        # and at once.
        for v in too_slow:
            with pytest.raises(bngsim.SimulationError, match="column for Xth is not finite"):
                _run(_model(made, on=on, v=v), [0.0, *(on + u)], 1e-8, ["Xth"])


@pytest.mark.parametrize("fast", [0.0, 1e4])
@pytest.mark.parametrize("on", [2.1, 2.0**30])
def test_a_slope_that_turns_close_to_the_threshold(on, fast):
    # Close enough to the threshold the first power is the steeper, and its slope is of the other
    # sign. That turn is not X rounded back onto the threshold, where the slope is 0 again.
    made = (
        "species X = 0.4; X' = piecewise(0.5, time >= on, 0); species Z = 0; on = 1; Xth = 0.5;\n"
        f"species A = 1; A' = -{fast}*A;\n"
        "R2: -> Z; piecewise(1e-5*(X-Xth)^0.2 - (X-Xth)^0.9, X > Xth, 0);"
    )
    u = np.array([0.5, 1.0, 3.0])
    res = _run(_model(made, on=on), [0.0, *(on + u)], 1e-8, ["Xth"])
    gone = 0.4 + 0.5 * ((on + u) - on) - 0.5
    assert _column(res, "Z") == pytest.approx(-(1e-5 * gone**0.2 - gone**0.9) / 0.5, rel=1e-5)


@pytest.mark.parametrize("jacobian", ["auto", "fd"])
def test_a_late_slide_is_read_at_the_runs_time(jacobian):
    # X comes to 1 and is held there, pushed up by 3 and down by 1, so that a quarter of the time
    # counts for the side below it. Y follows S fast on that side alone. With the solver's own time
    # in it the push down would be next to nothing, and so would that side's part of the Jacobian.
    on = 2.0**20
    text = """
    species X = 0, Y = 0, S = 1; on = 1; per = 1;
    R1: -> X; piecewise(piecewise(3, X < 1, -time/per), time >= on, 0);
    R2: -> Y; piecewise(piecewise(1e3*(S - Y), X < 1, 0), time >= on, 0);
    R3: S -> ; piecewise(0.5*S, time >= on, 0);
    """
    u = np.array([1.0, 2.0, 4.0])
    sim = bngsim.Simulator(_model(text, on=on, per=on), "ode", jacobian=jacobian)
    res = sim.run(sample_times=[0.0, *(on + u)], rtol=1e-6, atol=1e-8)
    assert _of(res, "X") == pytest.approx(1.0, rel=1e-6)
    assert _of(res, "S") == pytest.approx(np.exp(-0.5 * u), rel=1e-4)
    # It lags S by 0.5 in 250.
    assert _of(res, "Y") == pytest.approx(np.exp(-0.5 * u), rel=5e-3)
    assert res.solver_stats["n_steps"] < 400


# ── A crossing of the state soon after ──


def _past(u, law):
    """`law` of X - 0.5, or X - 0.5 to that power, once X is past it, 0 before."""
    off = -np.expm1(-K * np.asarray(u, dtype=float)) - 0.5
    some = np.where(off > 0, off, 1.0)
    return np.where(off > 0, law(some) if callable(law) else some**law, 0.0)


def _made(u, law) -> np.ndarray:
    """Its integral to each `u`, by Gauss's rule in s, where s^6 is the time since the
    crossing: the rate there is a power of s, or a logarithm times one, and a smooth factor."""
    nodes, weights = np.polynomial.legendre.leggauss(60)
    out = []
    for end in u:
        half = 0.5 * max(end - CROSSES, 0.0) ** (1 / 6)
        s = half * (nodes + 1.0)
        # X - 0.5 is 0.5 (1 - exp(-K s^6)) there.
        rate = _past(CROSSES + s**6, law) if half > 0 else 0.0 * s
        out.append(half * np.sum(weights * 6.0 * s**5 * rate))
    return np.array(out)


@pytest.mark.parametrize("power", [0.0, 0.5, 1.5, -0.5])
@pytest.mark.parametrize("switch", SWITCHES)
def test_a_state_crossing_soon_after_a_late_switch(switch, power):
    # Z is made at (X - 0.5)^power from when X passes 0.5. With -0.5 that rate is infinite at the
    # crossing, where the finer clock puts X to the last bit.
    u = np.array(ROWS)
    made = f"R2: -> Z; piecewise((X-0.5)^({power}), X > 0.5, 0);"
    for length in (4, 20, 40, LONGEST - 2):
        on = 2.0**length
        rows = [0.0, *(on + u)]
        for params in (None,) if power < 0 else (None, ["sigma"]):
            res = _run(_late(switch, on, made), rows, 1e-9, params)
            assert _of(res, "X") == pytest.approx(-np.expm1(-K * u), rel=1e-7), length
            assert _of(res, "Z") == pytest.approx(_made(u, power), abs=3e-7), length
            if params is not None:
                # Z(u) does not change but for u, which is later by as much as sigma is.
                assert _column(res, "Z") == pytest.approx(-_past(u, power), abs=3e-7), length


@pytest.mark.parametrize(
    ("law", "of"),
    [("-ln(X-0.5)", lambda d: -np.log(d)), ("(X-0.5)*ln(X-0.5)", lambda d: d * np.log(d))],
)
def test_a_crossing_into_a_logarithm(law, of):
    # Neither rate has a value at X = 0.5. What the first grows by there, and the slope of the
    # second, is worked out from a few looks just past it. X tells those from the crossing as well
    # late as early, so they are as close: the first of them was at a part of the time, 4e-5 at
    # 1e4, over which the logarithms cost 1e-6 of Z, and from 2e4 on the run was refused.
    u = np.array(ROWS)
    for length in (1, 13, 17, 30, LONGEST - 4):
        on = 2.0**length
        # The column of the first, whose slope has no integral past the crossing, is refused here
        # at any time, with C beside X.
        for params in (None, ["sigma"]) if law.startswith("(") else (None,):
            model = _late("the time", on, f"R2: -> Z; piecewise({law}, X > 0.5, 0);")
            res = _run(model, [0.0, *(on + u)], 1e-9, params)
            assert _of(res, "Z") == pytest.approx(_made(u, of), abs=1e-7), length
            if params is not None:
                assert _column(res, "Z") == pytest.approx(-_past(u, of), abs=1e-7), length


@pytest.mark.parametrize("watched", [False, True])
@pytest.mark.parametrize("roots", ["", "R3: -> W; piecewise(1, X > 0.9, 0);"])
@pytest.mark.parametrize("on", [1.0, 1e4])
def test_steps_too_short_for_the_state_to_move_are_refused(on, roots, watched):
    # X stands 4e-15 past 0.5, where the rate of Z is 1.6e7 and falls as fast as X moves away. So
    # the first steps are of 1e-17, which add nothing to X: it stayed there, and Z went on at
    # 1.6e7 for as long as the run was let.
    model = _model(
        f"species X = {0.5 + 4e-15!r}; species Z = 0; species W = 0; on = 1;\n"
        "R1: -> X; piecewise(1, time >= on, 0);\n"
        f"R2: -> Z; piecewise((X-0.5)^(-0.5), time >= on, 0);\n{roots}",
        on=on,
    )
    sim = bngsim.Simulator(model, "ode")
    if watched:
        sim.add_stop_condition("X > 2")
    with pytest.raises(bngsim.SimulationError, match=f"(stalled|too short).* at t ?= ?{on:.0f}"):
        sim.run(sample_times=[0.0, on + 0.1, on + 1.0], rtol=1e-10, atol=1e-12, timeout=60)


@pytest.mark.parametrize(
    "beside", ["", "species A = 1; A' = -1e4*A;", "species B = 1e6; B' = 10;"]
)
@pytest.mark.parametrize("power", [0.2, 0.3, 0.5])
def test_the_columns_of_a_bend_with_an_unbounded_slope(power, beside):
    # The slope of Z's rate is infinite at the crossing. The first moments past it are worked out
    # apart, on the time scale of X: that of C, as large as the time, is far too long late in a
    # run, and that of A, which is as good as gone, far too short. And X stands a few doubles past
    # 0.5 where the run goes on, with (4e-15)^0.2, a thousandth, of the column behind it.
    u = np.array(ROWS)
    made = f"{beside}\nR2: -> Z; piecewise((X-0.5)^({power}), X > 0.5, 0);"
    for switch in SWITCHES:
        for length in (1, 11, 17, 24, 36):
            on = 2.0**length + 0.1
            model = _late(switch, on, made)
            res = _run(model, [0.0, *(on + u)], 1e-8, ["sigma"])
            got = _column(res, "Z")
            # As close as the rows are to `on` apart.
            near = 6e-6 + 20 * np.spacing(on)
            assert got == pytest.approx(-_past((on + u) - on, power), abs=near), (switch, length)


@pytest.mark.parametrize("length", [1, 24, 36])
def test_a_bend_has_nothing_behind_it(length):
    # With X and Z alone the run goes on from just past 0.5, where the column of a power this
    # small already stands at (4e-16)^0.15, 0.005. A bend steps nothing at the crossing itself, so
    # that much is not put on top of it once more.
    on = 2.0**length
    u = np.array(ROWS)
    text = f"""
    species X = 0; species Z = 0; k = {K}; on = 1;
    R1: -> X; piecewise(k*(1-X), time >= on, 0);
    R2: -> Z; piecewise((X-0.5)^0.15, X > 0.5, 0);
    """
    res = _run(_model(text, on=on), [0.0, *(on + u)], 1e-8, ["on"])
    assert _column(res, "Z") == pytest.approx(-_past(u, 0.15), abs=2e-5)


def test_a_bend_that_also_jumps_counts_what_is_behind_it_once():
    u = np.array(ROWS)
    made = "R2: -> Z; piecewise(1 + (X-0.5)^0.2, X > 0.5, 0);"
    for length in (1, 30):
        on = 2.0**length
        res = _run(_late("the time", on, made), [0.0, *(on + u)], 1e-8, ["sigma"])
        want = -_past(u, 0.2) - (u > CROSSES)
        assert _column(res, "Z") == pytest.approx(want, abs=6e-6), length


# ── What a run late in time still refuses, and says ──


# #2055's pair of crossings at one instant, one of which changes how fast the other comes: the
# order they are taken in matters to the columns of both. What makes X move is switched on late,
# and X comes to th as the time comes to sigma, `apart` of each other.
ORDER_MATTERS = """
species X = 0; species Z = 0; on = 1; sigma = 2; th = 1;
R1: -> X; piecewise(1, time >= on, 0) + piecewise(1, time >= sigma, 0);
R2: -> Z; piecewise(1, X > th, 0);
"""


@pytest.mark.parametrize("name", ["sigma", "th"])
@pytest.mark.parametrize("before", [0.0, 1e-12])
@pytest.mark.parametrize("length", [1, 20, 40, LONGEST])
def test_crossings_whose_order_matters_are_refused_late_too(length, before, name):
    # X comes to th `before` the time comes to sigma. That is far less than either is known to,
    # but late in the run it puts the two a double of the time apart.
    on = 2.0**length
    model = _model(ORDER_MATTERS, on=on, sigma=on + 1, th=1.0 - before)
    sim = bngsim.Simulator(model, "ode", sensitivity_params=[name])
    with pytest.raises(bngsim.SensitivityRefusedForParametersError):
        sim.run(sample_times=[0.0, on + 0.5, on + 2.0], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # One event doubles Y and the next adds to it.
        ("species Y = 3; E1: at (X > 0.8): Y = 2*Y; E2: at (X > 0.85): Y = Y + 1;", (7.0, 0.0)),
        # An event moves X towards what it is about to cross.
        (
            "species Y = 0; E1: at (X > 0.8): X = X + 0.02;R2: -> Y; piecewise(1, X > 0.85, 0);",
            (2.0 - math.log(0.18 / 0.2 / 0.15) / K, math.log(0.18 / 0.2 / 0.15) / K**2),
        ),
        # An event takes out what a switch has just begun to make.
        (
            "species Y = 0; R2: -> Y; piecewise(1, X > 0.8, 0); E1: at (X > 0.85): Y = 0;",
            (2.0 + math.log(0.15) / K, -math.log(0.15) / K**2),
        ),
    ],
    ids=["two events", "an event and a switch", "a switch and an event"],
)
def test_events_at_one_double_of_the_time_are_as_near_as_any(text, want):
    # X comes to 0.8 after 0.805 and to 0.85 after about 0.9, and which comes first matters to
    # Y. Over 2^46 both times have doubles of their own, 1/64 apart. Over 2^50 both are in the
    # quarter that the run calls 0.75, and a column that moves one against the other is refused.
    def run(length, params):
        on = 2.0**length
        made = (
            f"{text} species X = 0; k = {K}; on = 1; R1: -> X; piecewise(k*(1-X), time >= on, 0);"
        )
        return _run(_model(made, on=on), [0.0, on + 0.5, on + 2.0], 1e-9, params)

    for length in (4, 46):
        res = run(length, ["k"])
        assert (_of(res, "Y")[-1], _column(res, "Y")[-1]) == pytest.approx(want, abs=1e-6), length
    assert _of(run(LONGEST, ["on"]), "Y")[-1] == pytest.approx(want[0], abs=1e-6)
    with pytest.raises(bngsim.SensitivityRefusedForParametersError, match="event 'E1'"):
        run(LONGEST, ["k"])


@pytest.mark.parametrize("length", [4, 40, LONGEST])
def test_an_event_fires_again_and_again_within_one_double_of_the_time(length):
    # X comes to 1 every 0.11, and each time the event takes it back to 0 and counts. Over 2^50
    # two or three of those firings come at each double of the time.
    on = 2.0**length
    made = (
        "species X = 0, N = 0; k = 1; on = 1; R1: -> X; piecewise(k, time >= on, 0);"
        "E1: at (X > 1): X = 0, N = N + 1;"
    )
    model = _model(made, on=on, k=1 / 0.11)
    res = _run(model, [0.0, on + 1.0, on + 4.0], 1e-9, ["k"])
    assert _of(res, "N").tolist() == [9.0, 36.0]
    assert _of(res, "X") == pytest.approx([1 / 0.11 - 9, 4 / 0.11 - 36], abs=1e-6)
    assert _column(res, "X") == pytest.approx([1.0, 4.0], abs=1e-6)


@pytest.mark.parametrize("length", [4, 40, 50])
def test_an_integration_that_fails_says_what_its_times_count_from(length):
    # X' = X^2 from 1, which is infinite 1 after it is switched on.
    on = 2.0**length
    text = "species X = 1; on = 1; R1: -> X; piecewise(X^2, time >= on, 0);"
    sim = bngsim.Simulator(_model(text, on=on), "ode")
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run(sample_times=[0.0, on + 0.5, on + 2.0], rtol=1e-8, atol=1e-10)
    msg = str(info.value)
    assert "The run stood at t = " in msg, msg
    stood = float(msg.split("The run stood at t = ")[1].split(";")[0])
    assert on <= stood <= on + 1.0, msg
    assert "counted from t = " in msg, msg
    assert float(msg.split("counted from t = ")[1].split(",")[0]) == on, msg


def test_a_state_refused_below_0_is_told_the_runs_time():
    # P has come to its atol below 0 after 1, and A's law has no value further down.
    on = 2.0**20
    text = (
        "species A = 1; P = 0; P' = piecewise(-1e-10, time >= on, 0); on = 1;"
        "R1: A -> ; 0.1*A*P^0.5;"
    )
    sim = bngsim.Simulator(_model(text, on=on), "ode")
    with pytest.raises(bngsim.SimulationError, match="where the run has carried") as info:
        sim.run(sample_times=[0.0, on + 0.25, on + 20.0], rtol=1e-8, atol=1e-10, timeout=60)
    told = re.search(r" by t=([0-9.eE+-]*[0-9])", str(info.value))
    assert told is not None, str(info.value)
    # To the 9 digits it is given in.
    assert float(told.group(1)) == pytest.approx(on + 1.0, abs=5e-3), str(info.value)


# ── A run does not change by more than its switch does ──


@pytest.mark.parametrize(
    "made",
    [
        "species on = 0; R1: -> X; 2*on - 0.5*X; E: at (time >= sigma): on = 1;",
        "R1: -> X; piecewise(2, time >= sigma, 0) - 0.5*X;",
    ],
    ids=["an event", "a switch"],
)
def test_the_difference_of_two_runs_is_that_of_their_switch_times(made):
    # CVODES takes its first step after the switch from how far it is to go. Counting from 0, that
    # guess followed the distance to the next row to the last bit, and all the steps followed the
    # guess. Two runs then differed by their errors as well, and the quotient was 1e-4 to 1e-2 off
    # in one case of four. On the run's own time the distance was rounded away.
    rng = np.random.default_rng(1)
    for _ in range(60):
        sigma = float(rng.uniform(1.0, 8.0))
        points = int(rng.choice([11, 51, 101, 201]))
        ends = []
        for at in (sigma * (1 + 1e-4), sigma * (1 - 1e-4)):
            model = _model(f"species X = 0; sigma = 1; {made}", sigma=at)
            res = bngsim.Simulator(model, "ode").run(t_span=(0.0, 10.0), n_points=points)
            ends.append(_of(res, "X")[-1])
        slope = (ends[0] - ends[1]) / (2e-4 * sigma)
        want = -2 * math.exp(-0.5 * (10.0 - sigma))
        assert slope == pytest.approx(want, rel=1e-5), (sigma, points)
