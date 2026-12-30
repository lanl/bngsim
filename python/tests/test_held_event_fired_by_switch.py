"""Held engine (``switches='held'``): an event that a switch fires, and its columns (#2428).

An event's threshold may read a switch: in ``at (X > 1.1 + 0.8*w)``, where ``w`` falls from 1 to 0
at ``T``, the state is past the new threshold as soon as the switch flips, so the event fires at
``T`` and moves with it. Where the switch is strict (``time > T``) the event fires a double
later, whatever else happens at ``T`` and whichever rows are asked for. Its columns are compared
with differences of plain runs.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import SensitivityRefusedForParametersError

_BASE = "species X, Y; X = 1; Y = 0; k = 0.2; d = 0.05; T = 3; D = 1.5; thr = 1.1\n"
_FLOW = "J: -> X; k - d*X\n"
_TIME = "w := piecewise(0, time >= T, 1)\n"
_STRICT = "w := piecewise(0, time > T, 1)\n"
_STATE = "species Z; Z = 0; JZ: -> Z; X\nw := piecewise(0, Z >= T, 1)\n"
_HALVE = "E: at (X > thr + 0.8*w): X = 0.5*X\n"

_MODELS = {
    "threshold": _TIME + _FLOW + _HALVE,
    "threshold, strict": _STRICT + _FLOW + _HALVE,
    "switch in another flow": _TIME + _FLOW + "JY: -> Y; w\n" + _HALVE,
    "switch in its own flow": _TIME
    + "J: -> X; k*(1 + w) - d*X\nE: at (X > thr + 2*w): X = 0.5*X\n",
    "a dose of the time": _TIME + _FLOW + "E: at (X > thr + 0.8*w): X = X + time\n",
    "a dose of the state": _TIME + _FLOW + "JY: -> Y; w\nE: at (X > thr + 0.8*w): Y = Y + X\n",
    "through an assigned limit": _TIME
    + "lim := thr + 0.8*w\n"
    + _FLOW
    + "JY: -> Y; w\nE: at (X > lim): X = 0.5*X\n",
    "through another switch": _TIME
    + "v := piecewise(0, w > 0.5, 1)\n"
    + _FLOW
    + "E: at (X > thr + 0.8*v): X = 0.5*X\n",
    "the start of a pulse": "w := piecewise(0, time >= T && time < T + 0.4, 1)\n"
    + _FLOW
    + "JY: -> Y; w\n"
    + _HALVE,
    "a state switch": _STATE + _FLOW + _HALVE,
    "a state switch in a flow": _STATE + _FLOW + "JY: -> Y; w\n" + _HALVE,
    "a dose that reads a state switch": _STATE
    + _FLOW
    + "E: at (X > thr + 0.8*w): X = X + D*(1 + w)\n",
    "two switches that move together": _TIME
    + "v := piecewise(0, time >= 2*T/2, 1)\n"
    + _FLOW
    + "JY: -> Y; w + v\nE: at (X > thr + 0.4*w + 0.4*v): X = 0.5*X\n",
    "beside an event on the switch": _TIME
    + _FLOW
    + _HALVE
    + "F: at (time >= T), priority = 1: X = X + D\n",
    # A strict switch flips at T, `F` is due a double later, and a root search finds E past both.
    "found by a root search": _STRICT.replace("piecewise(0", "piecewise(0.1*time")
    + "v := piecewise(0, time > T + 2, 1)\nJ: -> X; k*X/(1 + X)\n"
    + "E: at (X > 0.4 + 0.8*(w + v)): X = 0.5*X\nF: at (w < 0.5): X = X*(1 + w)\n",
}
_TIGHT = {"rtol": 1e-11, "atol": 1e-13}


def _run(text: str, params: list[str] | None = None, end: float = 3.7, **tol):
    model = bngsim.Model.from_antimony_string(text)
    kw = {"sensitivity_params": params} if params else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(model, switches="held", **kw)
        return sim.run(sample_times=[0.0, end], **(tol or _TIGHT))


def _moved(text: str, name: str, by: float, end: float) -> np.ndarray:
    value = {"T": 3.0, "k": 0.2, "thr": 1.1}[name]
    old = f"{name} = {value:g};" if name != "thr" else "thr = 1.1\n"
    assert text.count(old) == 1
    return np.asarray(
        _run(text.replace(old, old.replace(f"{value:g}", repr(value + by))), end=end).species
    )[-1]


@pytest.mark.parametrize("name", ["T", "k", "thr"])
@pytest.mark.parametrize("model", _MODELS)
def test_an_event_a_switch_fires_moves_with_it(model, name):
    text = _BASE + _MODELS[model]
    end = 6.1 if model == "found by a root search" else 3.7
    h = 1e-5
    want = (_moved(text, name, h, end) - _moved(text, name, -h, end)) / (2 * h)
    got = np.asarray(_run(text, [name], end).sensitivities)[-1, :, 0]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_the_previous_engine_agrees():
    text = _BASE + _MODELS["switch in another flow"]
    live = bngsim.Simulator(
        bngsim.Model.from_antimony_string(text), sensitivity_params=["T", "k"], switches="live"
    )
    want = live.run(sample_times=[0.0, 3.7], **_TIGHT).sensitivities[-1]
    assert abs(want[0, 0]) > 0.05
    got = _run(text, ["T", "k"]).sensitivities[-1]
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)


def test_two_switches_that_both_have_to_flip_refuse_what_separates_them():
    """It fires at ``max(T, T2)``, which has no derivative where they are equal."""
    text = (
        _BASE
        + "T2 = 3\n"
        + _TIME
        + "v := piecewise(0, time >= T2, 1)\n"
        + _FLOW
        + "E: at (X > thr + 0.8*w + 0.8*v): X = 0.5*X\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError, match="at t = 3 for the column of T"):
        _run(text, ["T"])
    # A column that moves neither has its value.
    assert _run(text, ["k"]).sensitivities[-1, 0, 0] == pytest.approx(2.0329, abs=1e-3)


def test_one_of_two_switches_that_is_enough_has_the_columns_of_the_one_it_waits_for():
    """``w`` alone fires it: ``v`` flips at the same time and does not matter."""
    text = (
        _BASE
        + "T2 = 3\n"
        + _TIME
        + "v := piecewise(0, time >= T2, 1)\n"
        + _FLOW
        + "JY: -> Y; v\n"
        + _HALVE
    )
    got = np.asarray(_run(text, ["T", "T2"]).sensitivities)[-1]
    np.testing.assert_allclose(got[0], [-0.0966, 0.0], atol=1e-3)
    np.testing.assert_allclose(got[1], [0.0, 1.0], atol=1e-6)


def test_a_threshold_reached_as_a_switch_moves_it_is_refused():
    """``X`` is half a microsecond short of the higher threshold when the switch lowers it, less
    than the run can tell apart. Had it got there first, the state would have fired the event."""
    reached = 4 - 3 * math.exp(-0.15)  # X at 3
    text = (
        "species X, Y; X = 1; Y = 0; k = 0.2; T = 2.9999995\n"
        + _TIME
        + f"J: -> X; k - 0.05*X\nE: at (X >= {reached!r} - 0.8 + 0.8*w): Y = Y + X^2\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError, match="column of k"):
        _run(text, ["k"], rtol=1e-8, atol=1e-10)


# A nonlinear flow, so that the run locates the trigger's crossings and plans none.
_LOCATED = "J: -> X; k - d*X\nE: at (X > 0.4 + 2*w): Y = Y + X\n"


@pytest.mark.parametrize("rows", [[0.0, 3.7], [0.0, 3.0, 3.7]], ids=["no row at T", "a row at T"])
@pytest.mark.parametrize(
    "beside",
    [
        "",
        "species Z; JZ: -> Z; w\n",
        "species Z; JZ: -> Z; piecewise(0, time >= T, 1)\n",
        "species Z; F: at (time >= T): Z = Z + 1\n",
        "species Z; F: at (time > T): Z = Z + 1\n",
    ],
    ids=["alone", "in a flow", "another switch", "a dose at T", "a dose just after T"],
)
@pytest.mark.parametrize("switch", [_TIME, _STRICT], ids=["time >= T", "time > T"])
def test_an_event_a_switch_fires_is_not_lost(switch, beside, rows):
    """The event was skipped where the run restarted at ``T`` before reading it past the switch."""
    text = _BASE + switch + _LOCATED + beside
    model = bngsim.Model.from_antimony_string(text)
    got = bngsim.Simulator(model, switches="held").run(sample_times=rows, rtol=1e-11, atol=1e-13)
    # X = 4 - 3*exp(-0.05*t), and the event adds X(3) to Y.
    y = np.asarray(got.species)[:, 1]
    assert y[-1] == pytest.approx(4 - 3 * math.exp(-0.15), rel=1e-8)
    if len(rows) == 3:  # a row at T reads a strict switch, and its event, as they were before it
        assert (y[1] == 0.0) == (switch is _STRICT)


@pytest.mark.parametrize(
    "rows", [[0.0, 3.35], [0.0, 3.0, 3.35]], ids=["no row at T", "a row at T"]
)
def test_two_events_a_double_apart_do_not_depend_on_the_rows(rows):
    """``E1`` fires at ``T`` and raises X past what ``E0`` still asks for there."""
    text = (
        "species X; X = 1; T = 3\n"
        + _TIME
        + "v := piecewise(0, time > T, 1)\nJ: -> X; 0.2 - 0.05*X\n"
        + "E0: at (X > 1.15 + 2*(w + v)): X = X + 1.5\nE1: at (X > 1.15 + 2*w): X = X + time\n"
    )
    model = bngsim.Model.from_antimony_string(text)
    got = bngsim.Simulator(model, switches="held").run(sample_times=rows, rtol=1e-11, atol=1e-13)
    at_t = 4 - 3 * math.exp(-0.15) + 3 + 1.5  # both fire, one after the other
    assert np.asarray(got.species)[-1, 0] == pytest.approx(
        4 + (at_t - 4) * math.exp(-0.05 * 0.35), rel=1e-8
    )


@pytest.mark.parametrize("switch", [_TIME, _STRICT], ids=["time >= T", "time > T"])
def test_a_run_that_starts_on_the_switch(switch):
    """From ``T`` on, a strict switch has yet to flip and fires the event; one with ``>=`` has
    flipped, and the event starts true. A second leg fires it as one run does."""
    text = _BASE + switch + _LOCATED
    opts = {"n_points": 2, "rtol": 1e-11, "atol": 1e-13}
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    fresh = np.asarray(sim.run(t_span=(3.0, 3.7), **opts).species)[-1, 1]
    assert fresh == pytest.approx(1.0 if switch is _STRICT else 0.0, abs=1e-9)
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    sim.run(t_span=(0.0, 3.0), **opts)
    second = np.asarray(sim.run(t_span=(3.0, 3.7), **opts).species)[-1, 1]
    assert second == pytest.approx(4 - 3 * math.exp(-0.15), rel=1e-8)


@pytest.mark.parametrize("cut", [2.0, 3.0, 3.4])
@pytest.mark.parametrize("switch", [_TIME, _STRICT], ids=["time >= T", "time > T"])
def test_a_run_that_goes_on_from_the_switch_carries_its_columns(switch, cut):
    """With ``time > T`` the event fires in the second run, a double past where it starts."""
    text = _BASE + switch + _FLOW + _HALVE
    names = ["T", "k", "thr"]
    whole = _run(text, names, **_TIGHT)
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=names)
    sim.run(sample_times=[0.0, cut], start="initial", **_TIGHT)
    rest = sim.run(sample_times=[cut, 3.7], start="live", carry_sensitivities=True, **_TIGHT)
    np.testing.assert_allclose(rest.species[-1], whole.species[-1], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        rest.sensitivities[-1], whole.sensitivities[-1], rtol=1e-7, atol=1e-9
    )


@pytest.mark.parametrize("strict", [False, True], ids=["time >= T", "time > T"])
def test_a_switch_that_an_event_of_its_instant_moves_off_stays_as_the_event_left_it(strict):
    """``F`` sets ``T2`` to 10 at the switch's own time, so ``u`` keeps the value it had. The
    search for what fired ``E`` sets the switches this way and that, and puts them back."""
    text = (
        "species X, Y, Z; X = 1; Y = 0; Z = 0; T2 = 3; k = 0.2\n"
        f"u := piecewise(0, time {'>' if strict else '>='} T2, 1)\n"
        "J: -> X; k - 0.05*X\nJY: -> Y; u\n"
        "F: at (time >= 3): T2 = 10\nE: at (time > 3): Z = Z + X\n"
    )
    plain = _run(text).species[-1]
    assert plain[1] == pytest.approx(3.7)
    np.testing.assert_allclose(_run(text, ["k"]).species[-1], plain, rtol=1e-9)


@pytest.mark.parametrize(("other", "name"), [("3", "T"), ("3", "T2"), ("2.5", "T"), ("2.5", "T2")])
def test_an_event_that_reads_a_switch_on_the_state_whose_threshold_a_switch_moves(other, name):
    """``s`` turns as ``v`` flips, at ``T2``, and ``E`` with it: ``T`` does not move the event,
    though a switch crosses there at the same time."""
    text = (
        f"species X, Y, Z; X = 1; Y = 0; Z = 0; T = 3; T2 = {other}\n"
        "w := piecewise(0, time >= T, 1)\nv := piecewise(0, time >= T2, 1)\n"
        "J: -> X; 0.2 - 0.05*X\nJY: -> Y; w\n"
        "s := piecewise(1, X > 1.1 + 0.8*v, 0)\nE: at (s > 0.5): Z = Z + X\n"
    )
    value, h = (3.0 if name == "T" else float(other)), 1e-5
    given = f"{name} = {other if name == 'T2' else '3'}"
    up, down = (
        _run(text.replace(given, f"{name} = {value + by!r}")).species[-1] for by in (h, -h)
    )
    got = np.asarray(_run(text, [name]).sensitivities)[-1, :, 0]
    np.testing.assert_allclose(got, (up - down) / (2 * h), atol=1e-4)


@pytest.mark.parametrize("params", [None, ["T"]], ids=["plain", "with sensitivities"])
@pytest.mark.parametrize("switch", ["time > T", "time >= T"])
@pytest.mark.parametrize("rate", ["1e8", "1e10"])
def test_a_fast_state_beside_a_strict_switch_runs(rate, switch, params):
    """The state moves by more than the tolerance in one double of the time. The run reads its
    events once more a double past the switch, at the state it stands at, and does not refuse."""
    text = (
        f"species X, Y, Z; X = 1; Y = 0; Z = 0; T = 100; k = {rate}\n"
        f"tgt := piecewise(2, {switch}, 1)\n"
        "J: -> X; k*(tgt - X)\nJY: -> Y; 1\nE: at (Y > 150): Z = Z + X\n"
    )
    end = _run(text, params, 200.0, rtol=1e-8, atol=1e-8).species[-1]
    np.testing.assert_allclose(end, [2.0, 200.0, 2.0], rtol=1e-5)
