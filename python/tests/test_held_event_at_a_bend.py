"""Held engine (``switches='held'``): an event whose trigger is on its threshold at a bend (#2428).

``w := max(0, time - T)`` is 0 up to ``T`` and rises from there, so ``at (w > 0)`` fires as ``w``
leaves 0. At ``T`` the trigger still reads false, and a root search does not see a value that was
0 all along cross it: the run reads its triggers once more just past each bend. The states are
compared with the previous engine's, and the columns with differences of plain runs.
"""

from __future__ import annotations

import warnings

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import BngsimError, SensitivityRefusedForParametersError

_BASE = "species X, Y, Z; X = {x0}; Y = 0; Z = 0; k = 0.2; T = 3; a = 3\n"
_FLOW = "J: -> X; k - 0.05*X\n"
_CLOCK = "J: -> X; 1\n"
_TAKE = "E: at ({}): Z = Z + X + 1\n"

_BENDS = {
    "max(0, time - T) > 0": ("max(0, time - T)", "w > 0"),
    "min(time, T) < time": ("min(time, T)", "w < time"),
    "max(T, time) > T": ("max(T, time)", "w > T"),
    "its square": ("max(0, time - T)^2", "w > 0"),
    "times the state": ("max(0, time - T)*X", "w > 0"),
    "beside the state": ("X + max(0, time - T)", "w > X"),
    "a piecewise": ("piecewise(time - T, time > T, 0)", "w > 0"),
}


def _run(text, params=None, switches="held", end=3.7):
    model = bngsim.Model.from_antimony_string(text)
    kw = {"sensitivity_params": params} if params else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(model, switches=switches, **kw)
        return sim.run(sample_times=[0.0, end], rtol=1e-11, atol=1e-13)


def _end(text, switches="held", end=3.7):
    return np.asarray(_run(text, switches=switches, end=end).species)[-1]


def _column(text, name):
    return np.asarray(_run(text, [name]).sensitivities)[-1, :, 0]


def _difference(text, name, value, h=1e-6):
    given = f"{name} = {value}"
    assert text.count(given + ";") + text.count(given + "\n") == 1
    up, down = (_end(text.replace(given, f"{name} = {value + by!r}")) for by in (h, -h))
    return (up - down) / (2 * h)


@pytest.mark.parametrize("in_a_flow", [False, True], ids=["read by the event", "in a flow too"])
@pytest.mark.parametrize("bend", _BENDS)
def test_an_event_that_leaves_its_threshold_at_a_bend_fires(bend, in_a_flow):
    w, trigger = _BENDS[bend]
    text = _BASE.format(x0=1) + f"w := {w}\n" + _FLOW + _TAKE.format(trigger)
    text += "JY: -> Y; w\n" if in_a_flow else ""
    assert _end(text)[2] > 2.0
    np.testing.assert_allclose(_end(text), _end(text, "live"), rtol=1e-8)
    np.testing.assert_allclose(_column(text, "k"), _difference(text, "k", 0.2), atol=1e-4)
    try:
        moved = _column(text, "T")
    except BngsimError:  # refused before the run: the trigger reads the time alone
        return
    np.testing.assert_allclose(moved, _difference(text, "T", 3), atol=1e-4)


@pytest.mark.parametrize("trigger", ["w > 0", "w != 0", "w >= 0.2", "w == 0", "w > 0 && time < 3"])
@pytest.mark.parametrize(
    "w",
    [
        "max(0, time - T)",
        "piecewise(time - T, time > T, 0)",
        "min(max(0, time - T), 1)",
        "piecewise(1 - exp(-(time - T)), time > T, 0)",
    ],
)
def test_a_bend_early_in_the_run_fires_there_alone(w, trigger):
    """With the bend in the first part of the run the trigger was read past it alone, and the
    event fired at the start as well: the schedule had no crossing at the bend, where the
    piece that rises from 0 does not hold yet."""
    text = f"T = 0.6\nw := {w}\nspecies n = 0, at_start = 0\n"
    text += f"E: at ({trigger}), t0=true: n = n + 1\n"
    for end in (0.3, 4.0):
        np.testing.assert_allclose(_end(text, end=end), _end(text, "live", end=end))


@pytest.mark.parametrize("in_a_flow", [False, True], ids=["read by the event", "in a flow too"])
def test_a_bend_on_the_start(in_a_flow):
    text = _BASE.format(x0=1).replace("T = 3", "T = 0") + "w := max(0, time - T)\n" + _FLOW
    text += _TAKE.format("w > 0") + ("JY: -> Y; w\n" if in_a_flow else "")
    assert _end(text)[2] == pytest.approx(2.0)
    np.testing.assert_allclose(_end(text), _end(text, "live"), rtol=1e-8)


@pytest.mark.parametrize("x0", ["0", "0.7", "1/3", "0.1234567"])
@pytest.mark.parametrize(
    ("w", "trigger"),
    [
        ("max(0, X - a)", "w > 0"),
        ("min(X, a)", "w < X"),
        ("piecewise(X - a, X > a, 0)", "w > 0"),
    ],
)
def test_a_bend_of_a_species_that_rises_at_a_constant_rate(w, trigger, x0):
    """The run stops at the bend at the time the schedule has it, with X on it or a rounding error
    short of it. Read again there X has not moved, so it is read as it moves on."""
    text = _BASE.format(x0=x0) + f"w := {w}\n" + _CLOCK + "JY: -> Y; 1\n"
    text += f"E: at ({trigger}): Z = Z + Y + 1\n"
    assert _end(text)[2] > 1.0
    np.testing.assert_allclose(_end(text), _end(text, "live"), rtol=1e-8)
    np.testing.assert_allclose(_column(text, "a"), [0.0, 0.0, 1.0], atol=1e-8)


def test_an_event_that_does_not_leave_its_threshold_stays_silent():
    text = _BASE.format(x0=1) + "w := max(0, floor(time) - T)\n" + _FLOW + _TAKE.format("w > 0")
    assert _end(text)[2] == 0.0
    # X is set back as it reaches `a`, so it never passes it.
    text = _BASE.format(x0=0) + "w := max(0, X - a)\n" + _CLOCK
    text += "E: at (w > 0): Z = Z + 1\nF: at (X >= a), priority = 1: X = 0\n"
    np.testing.assert_allclose(_end(text), [0.7, 0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("sets", ["P = time", "P = T"])
@pytest.mark.parametrize("trigger", ["w > 0", "w*X > 0"], ids=["on time alone", "with the state"])
def test_a_bend_that_an_event_moves_onto_its_own_time(sets, trigger):
    """The event at the bend comes of the one that set `P`, whose time T moves. `P` moves with it
    exactly, so the two events stay together and the column of T is that of both; it was 0. With
    the state in the trigger that is not worked out, and the column is refused."""
    text = "P = 9\n" + _BASE.format(x0=1) + "w := max(0, time - P)\n" + _FLOW
    text += f"F: at (time >= T): {sets}\n" + _TAKE.format(trigger)
    np.testing.assert_allclose(_end(text), _end(text, "live"), rtol=1e-8)
    np.testing.assert_allclose(_column(text, "k"), _difference(text, "k", 0.2), atol=1e-4)
    if "X" in trigger:
        with pytest.raises(SensitivityRefusedForParametersError):
            _column(text, "T")
    else:
        np.testing.assert_allclose(_column(text, "T"), _difference(text, "T", 3), atol=1e-4)


@pytest.mark.parametrize("sets", ["P = 2*T - 3", "P = 2*time - 3", "P = 1.5 + 0.5*T", "P = 3"])
def test_a_bend_that_leaves_the_event_that_set_it_is_refused(sets):
    """`P` is on the event's time, and moves at another speed: for T to one side the bend comes
    after the event, and to the other it is passed as `P` is set. The two slopes differ."""
    text = "P = 9\n" + _BASE.format(x0=1) + "w := max(0, time - P)\n" + _FLOW
    text += f"F: at (time >= T): {sets}\n" + _TAKE.format("w > 0")
    with pytest.raises(SensitivityRefusedForParametersError):
        _column(text, "T")


@pytest.mark.parametrize(
    ("trigger", "x0", "rate"),
    [
        ("X > a", 1, "k"),
        ("X >= a", 1, "k"),
        ("X < a", 1.6, "-k"),
        ("X + 0.1*time > a", 1, "k"),
        ("a < X", 1, "1.5*k - 0.05*X"),
    ],
)
def test_an_event_whose_fire_is_followed_by_a_replan_fires_once(trigger, x0, rate):
    """The event moves the clock Z that the switch reads, so the run replans and reads its
    triggers again. The state can stand a rounding error short of the threshold it has crossed:
    read as it stands there, the trigger fell, rose again and fired twice."""
    for i in range(12):
        text = (
            f"species X, Z, N; X = {x0}; Z = 0; N = 0; k = 0.2; a = {1.1 + 0.013 * i!r}\n"
            f"v := piecewise(0.5, Z >= 2.6, 1)\nJ: -> X; ({rate})*v\nJZ: -> Z; 1\n"
            f"E: at ({trigger}): Z = 0.5*Z, N = N + 1\n"
        )
        plain = _end(text)
        assert plain[2] == 1.0, f"a = {1.1 + 0.013 * i}"
        np.testing.assert_allclose(plain, _end(text, "live"), rtol=1e-7)
        with_columns = _run(text, ["k"]).species[-1]
        np.testing.assert_allclose(with_columns, plain, rtol=1e-7)


@pytest.mark.parametrize("ahead", ["5e-14", "1e-13", "1e-12", "1e-10"])
def test_a_clock_that_crosses_just_past_a_switch_fires_its_event_once(ahead):
    """C reaches its threshold a few roundings after the switch's time. Read again just past the
    switch, the event waits for that crossing: it was taken there already, and once more."""
    text = "species X, C, N; X = 1; C = 0; N = 0; k = 0.2\n"
    text += "w := piecewise(1, time > 5, 0)\nJ: X -> ; k*X*w\nJC: -> C; 1\n"
    text += f"E: at (C > {5 + float(ahead)!r}): N = N + 1\n"
    states = np.asarray(_run(text, end=5.2).species)[-1]
    assert states[2] == 1.0
    live = np.asarray(_run(text, switches="live", end=5.2).species)[-1]
    np.testing.assert_allclose(states, live, rtol=1e-8)
