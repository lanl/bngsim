"""Held engine (``switches='held'``): what it refused where the previous engine is right (#2059).

Each case below came from a run of 634 real and test models on both engines:

* two bends, such as ``max(A - 1, 0)`` and ``max(B - 1, 0)``, crossed together and moved apart by
  a parameter. A bend changes neither the flows nor another crossing, so their order does not
  matter;
* a bend that the state crosses slowly, just before a switch in time that alone moves with the
  parameter, as in BioModels' BIOMD0000000161 (#2489);
* a state that settles on, or beside, the threshold of a bend written with ``if``, as in the
  published model Lander2009. Each side of the ``if`` gives the same rate there, so there is no
  jump. Long plain runs of that model were refused as well;
* two events at one instant, the second of which reads a value the first one wrote and no
  parameter moves, as in BioModels' MODEL1108260014;
* a state that settles on an event's threshold, as in BioModels' BIOMD0000000148. The events there
  only set a flag, and the flag multiplies a rate that is 0 on the threshold, so when they fire
  makes no difference;
* a rate that starts as a small power ``w^p``, whose derivative in `p`, ``w^p * log(w)``, turns
  back to 0 only very near the threshold.

The same shapes with a jump in place of the bend, or a count in place of the flag, have no such
derivative, and are still refused.

Every expected value is a central finite difference of plain runs on the previous engine, or exact.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

TIMES = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]


def _run(text, switches, params=None, rtol=1e-9, **values):
    model = bngsim.Model.from_antimony_string(text)
    for name, value in values.items():
        model.set_param(name, value)
    sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
    return sim.run(sample_times=TIMES, rtol=rtol, atol=rtol * 1e-2)


def _by_differences(text, param, value, h=1e-5):
    """d(species)/d(param) at TIMES, by a central difference on the previous engine."""
    up, down = (_run(text, "live", rtol=1e-12, **{param: value + d}).species for d in (h, -h))
    return (np.asarray(up) - np.asarray(down)) / (2 * h)


def _column(text, param):
    return np.asarray(_run(text, "held", [param]).sensitivities)[:, :, 0]


# A and B come down through 1 together, or a moment apart, and each is in the other's rate.
_TWO_BENDS = """
species A, B, P; A = 2; B = 2 + {ahead}; P = 0; ka = 0.5; kb = 0.5; g = 1
A -> ; ka*A + {of_b}
B -> ; kb*B + {of_a}
-> P; A
"""
_WRITTEN = {
    "max": ("g*max(B - 1, 0)", "g*max(A - 1, 0)"),
    "piecewise": ("piecewise(g*(B - 1), B > 1, 0)", "piecewise(g*(A - 1), A > 1, 0)"),
}


@pytest.mark.parametrize("param, value", [("ka", 0.5), ("kb", 0.5), ("g", 1.0)])
@pytest.mark.parametrize("ahead", [0.0, 1e-9, 1e-7])
@pytest.mark.parametrize("written", _WRITTEN)
def test_two_bends_crossed_together(written, ahead, param, value):
    of_b, of_a = _WRITTEN[written]
    text = _TWO_BENDS.format(ahead=ahead, of_b=of_b, of_a=of_a)
    np.testing.assert_allclose(
        _column(text, param), _by_differences(text, param, value), atol=2e-6
    )


@pytest.mark.parametrize("param", ["ka", "kb"])
def test_two_jumps_crossed_together_in_an_undecided_order_are_still_refused(param):
    text = _TWO_BENDS.format(
        ahead=1e-9, of_b="piecewise(g, B > 1, 0)", of_a="piecewise(g, A > 1, 0)"
    )
    with pytest.raises(bngsim.SimulationError, match="cross together"):
        _column(text, param)


# X comes down through 1 at speed 1e-6, and at time w a drain of 1/2 starts. {of_x} changes
# over at 1.
_SLOW_THEN_A_SWITCH = """
species X, Y; X = 1 + {ahead}; Y = 0; k = 2; w = 0.05
X -> ; 1e-6 + piecewise(1/2, time > w, 0)
-> X; {of_x}
-> Y; X
"""


@pytest.mark.parametrize("rtol", [1e-6, 1e-8])
@pytest.mark.parametrize("ahead", [0.0, 1e-9, 4e-8])
@pytest.mark.parametrize("written", ["max(k*(1 - X), 0)", "piecewise(k*(1 - X), X < 1, 0)"])
def test_a_bend_crossed_slowly_before_a_switch_in_time(written, ahead, rtol):
    """The column in `w` is 0 up to `w`, so it does not move the bend. From there on it is
    exp(-k*(t - w)) / 2 in X, and the integral of that in Y."""
    text = _SLOW_THEN_A_SWITCH.format(ahead=ahead, of_x=written)
    since = np.asarray(TIMES) - 0.05
    x = np.where(since > 0, 0.5 * np.exp(-2 * since), 0.0)
    y = np.where(since > 0, 0.25 * (1 - np.exp(-2 * since)), 0.0)
    column = np.asarray(_run(text, "held", ["w"], rtol=rtol).sensitivities)[:, :, 0]
    np.testing.assert_allclose(column, np.stack([x, y], axis=1), atol=20 * rtol)


def test_a_jump_crossed_slowly_before_a_switch_in_time_is_still_refused():
    text = _SLOW_THEN_A_SWITCH.format(ahead=1e-9, of_x="piecewise(0, X < 1, 1e-7)")
    with pytest.raises(bngsim.SimulationError, match="cross together"):
        _run(text, "held", ["w"], rtol=1e-6)


# X settles on 1, where v is exactly 0 and P's rate, k*v on both sides, changes over.
_SETTLES = """
species X, P; X = {start}; P = 0; s = 1; k = 2; c = 20
v := 2*s/(s + X) - 1
-> X; (v + 1)*c
X -> ; X*c
-> P; {forward}
P -> ; {back}
"""
_ONE_RATE = {
    "one if": ("piecewise(k*v, v > 0, k*v*1)", "0"),
    "two ifs, one of them on at 0": ("piecewise(k*v, v >= 0, 0)", "piecewise(-k*v, v < 0, 0)"),
}
_OFF_AT_0 = {
    "two ifs, both off at 0": ("piecewise(k*v, v > 0, 0)", "piecewise(-k*v, v < 0, 0)"),
    "a jump": ("piecewise(k, v > 0, 0)", "piecewise(k, v < 0, 0)"),
}


@pytest.mark.parametrize("param, value", [("s", 1.0), ("k", 2.0)])
@pytest.mark.parametrize("start", [0.2, 1.8])
@pytest.mark.parametrize("written", _ONE_RATE)
def test_a_state_that_settles_on_the_threshold_of_a_bend(written, start, param, value):
    forward, back = _ONE_RATE[written]
    text = _SETTLES.format(start=start, forward=forward, back=back)
    np.testing.assert_allclose(
        _column(text, param), _by_differences(text, param, value), atol=2e-6
    )


@pytest.mark.parametrize("start", [0.2, 1.8])
@pytest.mark.parametrize("written", _OFF_AT_0)
def test_a_column_the_branches_at_the_threshold_would_stop_is_still_refused(written, start):
    """Where a net rate is split in two and the state settles exactly where both parts are off,
    P's column in `s` would stop there, though it goes on at k*dv/ds. The previous engine returns
    0.39 for 4.01 with no warning. The held engine has the column where it can tell beforehand that
    the two parts meet (`test_held_bends_of_one_threshold.py`), which it can not for a quotient."""
    forward, back = _OFF_AT_0[written]
    text = _SETTLES.format(start=start, forward=forward, back=back)
    with pytest.raises(bngsim.SimulationError):
        _column(text, "s")


# Lander et al. 2009, "Cell lineages and the logic of proliferative control": a tissue whose
# growth its own output holds back. It settles 2e-8 beside p = 1/2, where the two ifs change over.
_LANDER = """
species X1, X2; X1 = 79; X2 = 1; p1 = 0.942; g = 0.0449; d = 0.0138; made = 50.6
p := p1/(1 + g*X2/100)
-> X1; made + piecewise((2*p - 1)*X1, 2*p - 1 > 0, 0)
X1 -> ; piecewise((1 - 2*p)*X1^2, 2*p - 1 < 0, 0)
-> X2; 2*(1 - p)*X1
X2 -> ; d*X2^2
"""


def _lander(switches, until, params=None, rtol=1e-8):
    model = bngsim.Model.from_antimony_string(_LANDER)
    sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
    times = [0.0, 20.0, 50.0, *until]
    return sim.run(sample_times=times, rtol=rtol, atol=rtol * 1e-2)


@pytest.mark.parametrize("rtol", [1e-6, 1e-7, 1e-8, 1e-9])
def test_a_long_run_that_settles_beside_a_bend(rtol):
    """The run was refused: moved most of the way onto the threshold, the state still saw the two
    rates differ, and that was read as a jump."""
    got = np.asarray(_lander("held", [100.0, 1000.0, 10000.0], rtol=rtol).species)
    x2 = 100 * (2 * 0.942 - 1) / 0.0449
    np.testing.assert_allclose(got[-3:, 1], x2, rtol=2e-6)
    np.testing.assert_allclose(got[-3:, 0], 0.0138 * x2**2, rtol=2e-6)


@pytest.mark.parametrize("param", ["p1", "g", "d", "made"])
def test_the_columns_of_a_state_that_settles_beside_a_bend(param):
    got = np.asarray(_lander("held", [100.0], [param]).sensitivities)[:, :, 0]
    want = np.asarray(_lander("live", [100.0], [param]).sensitivities)[:, :, 0]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3)


_TWO_EVENTS = """
species X, Y, Z; X = 1; Y = {before}; Z = 0; k = 0.3; d = 0.4
X -> ; k*X
Y -> ; d*Y
E1: at (time >= 1): Y = {written}
E2: at (time >= 1), priority = -1{when}: Z = {read} + X
"""


@pytest.mark.parametrize("param, value", [("k", 0.3), ("d", 0.4)])
@pytest.mark.parametrize("read", ["max(Y, 0)", "piecewise(Y, Y > 0, 0)"])
@pytest.mark.parametrize(
    "before, written, when",
    [(0, 0, ""), (0, 0, ", fromTrigger = false"), (0, 2, "")],
    ids=["0 over 0", "0 over 0, read after", "2 over 0"],
)
def test_an_event_that_reads_what_another_wrote_at_that_instant(
    before, written, when, read, param, value
):
    text = _TWO_EVENTS.format(before=before, written=written, when=when, read=read)
    np.testing.assert_allclose(
        _column(text, param), _by_differences(text, param, value), atol=2e-6
    )


# The pulse of a gamma-shaped input: its rate starts as a small power of the time since `on`.
_POWER = """
species X, S; X = 1; S = 0; p = {p}; on = 2; D = 3; k = 0.3
-> S; 1
X -> ; k*X
-> X; piecewise(((S - on)/D)^p, S >= on, 0)
"""


@pytest.mark.parametrize("p", [0.02, 0.05, 0.1, 0.2])
def test_the_column_of_a_small_exponent(p):
    text = _POWER.format(p=p)
    np.testing.assert_allclose(_column(text, "p"), _by_differences(text, "p", p), atol=1e-5)


# X falls to q = a/b and stays there, where the solver's error alone sets the flags.
_FLAGS = """
species X, Z, N, up, dn; X = 2; Z = 1; N = 0; up = 1; dn = 0
a = 1.5; b = 1; k = 3; q := a/b
-> X; a
X -> ; b*X
-> Z; {rate}
at (X > q): up = 1
at (X <= q): up = 0{also}
at (X < q): dn = 1
at (X >= q): dn = 0
"""
_RAMP = "k*up*(X - q) + k*dn*(X - q)"
# The run is refused, and not its columns alone: what the event does is up to rounding.
_BY_ROUNDING = "come to rest on the surface.*set by rounding, not by the model"


def _settled(text, param, rtol):
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=[param])
    run = sim.run(sample_times=[0.0, 1.0, 5.0, 20.0, 100.0], rtol=rtol, atol=rtol * 1e-2)
    return np.asarray(run.sensitivities)[-1, :2, 0]


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
# At the end X = a/b and Z = 1 + k*(2 - a/b)/b.
@pytest.mark.parametrize("param, right", [("a", (1, -3)), ("b", (-1.5, 3)), ("k", (0, 0.5))])
def test_a_flag_set_where_what_it_multiplies_is_0(param, right, rtol):
    got = _settled(_FLAGS.format(rate=_RAMP, also=""), param, rtol)
    np.testing.assert_allclose(got, right, rtol=100 * rtol, atol=100 * rtol)


@pytest.mark.parametrize(
    "rate, also",
    [
        ("k*up", ""),
        (_RAMP, ", N = N + 1"),
        (_RAMP, ", Z = X + 5"),
        (_RAMP, "\nat (up < 0.5): Z = Z + 5"),
        (_RAMP, ", N = 9\nat (time > 60 + N): Z = Z + 5"),
        ("k*up*piecewise(1, time > 50, 0)", ""),
        ("k*up*Y\nspecies Y; Y = 0; at (time > 50): Y = 5", ""),
        ("k*up*(1 + tanh(time - 90))", ""),
        ("k*up*(1 + tanh(Y - 90))\nspecies Y; Y = 0; -> Y; 1", ""),
        (_RAMP, "\nat (time > 50): Z = Z + 5*up"),
    ],
    ids=[
        "the flag multiplies a rate that is not 0",
        "a count",
        "a dose",
        "a trigger reads the flag",
        "the time of a dose reads the flag",
        "what the flag multiplies is switched on later",
        "what the flag multiplies is 0 at first",
        "a smooth start at a later time",
        "a smooth start where another species gets to",
        "a dose reads the flag",
    ],
)
def test_an_event_that_does_more_than_set_a_flag_is_still_refused(rate, also):
    with pytest.raises(bngsim.SimulationError, match=_BY_ROUNDING):
        _settled(_FLAGS.format(rate=rate, also=also), "b", 1e-8)


@pytest.mark.parametrize("back", ["", "at (X > 2*q): up = 1"], ids=["never", "elsewhere"])
def test_a_flag_that_is_not_taken_back_where_it_is_set_is_still_refused(back):
    # Whether it is set at rest is up to the solver's error, and it stays so once X leaves rest.
    text = _FLAGS.format(rate="k*up*(X - q)", also="").replace("at (X > q): up = 1", back)
    with pytest.raises(bngsim.SimulationError, match=_BY_ROUNDING):
        _settled(text + "at (time > 50): X = 5\n", "b", 1e-8)
