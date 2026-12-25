"""Held engine (``switches='held'``): an event fires once for each crossing of its threshold.

A run fires an event with the state on the event's threshold, or beside it by a rounding error.
Read off that state, the trigger can turn back and forth for as long as the state stays there:
for many steps, where it crosses slowly, and into the next run, where one ends at the crossing.
The engine fired the event each time, up to 100,000 times for one crossing of ``A*B > 1``.

The models here put the crossing at t = 2 whatever the speed ``v`` of the crossing is, beside a
fast exchange that the solver has to follow, so each event has one crossing, up or down, to fire
at. A run cut at t = 2 ends on the threshold.
"""

from __future__ import annotations

import json
import math

import bngsim
import numpy as np
import pytest

OPS = [">", ">=", "<", "<="]
AT = 2.0

#: By name: what the triggers read, and a model that takes it from 1 - v*AT through 1 at speed v.
SHAPES = {
    "total": (
        "A + B",
        "A = {rest!r}; B = 0.1;\nJ0: A -> B; k*A - 0.4*B;\nJ1: -> A; v;",
        lambda start: start - 0.1,
    ),
    "product": (
        "A*B",
        "A = {rest!r}; B = 2.5;\nB' = 1 - k*B;\nA' = (v - A*(1 - k*B))/B;",
        lambda start: start / 2.5,
    ),
    "single": (
        "A",
        "A = {rest!r}; B = 0.1;\nB' = 1 - k*B;\nA' = v*(1 + (A - 1)^2);",
        lambda start: start,
    ),
}


def _text(shape, v, tail="", delay=None, extra="", counted=True):
    reads, body, rest = SHAPES[shape]
    lines = [
        "species A, B, N0, N1, N2, N3;",
        f"v = {v!r}; k = 0.7;",
        body.format(rest=rest(1 - v * AT)),
        "N0 = 0; N1 = 0; N2 = 0; N3 = 0;",
    ]
    before = "" if delay is None else f"{delay} after "
    after = "" if delay is None else ", persistent=false"
    lines += [
        f"E{i}: at {before}({reads} {op} 1{tail}){after}: N{i} = N{i} + 1;"
        for i, op in enumerate(OPS if counted else [])
    ]
    return "\n".join([*lines, extra]) + "\n"


def _sim(text, params=None):
    model = bngsim.Model.from_antimony_string(text)
    return bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=params)


def _legs(sim, cuts, rtol=1e-8, **options):
    """The last of the runs between the times ``cuts``, each from where the one before it ended."""
    result = None
    for i, span in enumerate(zip(cuts, cuts[1:], strict=False)):
        start = {"start": "live", **options} if i else {}
        result = sim.run(t_span=span, n_points=3, rtol=rtol, atol=rtol * 1e-2, **start)
    return result


def _just_past(v):
    """When the state is 1e-14 past the threshold: rounding can have it so far off."""
    return AT + 1e-14 / abs(v)


def _fires(result):
    return [round(float(result.species[f"N{i}"][-1])) for i in range(4)]


def _once(v):
    return [1, 1, 0, 0] if v > 0 else [0, 0, 1, 1]


# ─── A slow crossing ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("cuts", [(0, 4), (0, AT, 4)], ids=["one run", "cut at the crossing"])
@pytest.mark.parametrize("tail", ["", " && B > 0.01"], ids=["alone", "with another condition"])
@pytest.mark.parametrize("v", [1e-2, -1e-2, 1e-3, -1e-3, 1e-5, -1e-5, 1e-6, -1e-6])
@pytest.mark.parametrize("shape", SHAPES)
def test_an_event_fires_once_however_slowly_the_state_crosses(shape, v, tail, cuts):
    for rtol in (1e-5, 1e-7, 1e-9):
        assert _fires(_legs(_sim(_text(shape, v, tail)), cuts, rtol)) == _once(v), rtol


@pytest.mark.parametrize("cuts", [(0, 4), (0, AT, 4)], ids=["one run", "cut at the crossing"])
@pytest.mark.parametrize("v", [1e-5, -1e-5, 1e-6, -1e-6])
def test_what_waits_on_a_slow_crossing_is_not_called_off(v, cuts):
    """``persistent=false`` drops a delayed event whose trigger is false when it falls due: here
    it turned false by rounding alone."""
    for rtol in (1e-5, 1e-7, 1e-9):
        assert _fires(_legs(_sim(_text("product", v, delay=0.5)), cuts, rtol)) == _once(v), rtol


@pytest.mark.parametrize("cuts", [(0, 4), (0, AT, 4)], ids=["one run", "cut at the crossing"])
@pytest.mark.parametrize("op", ["<", "<="])
@pytest.mark.parametrize(
    ("shape", "v", "rtol"), [("total", -1e-3, 1e-8), ("product", -1e-5, 1e-6)]
)
def test_a_slow_crossing_doses_once_in_a_run_with_columns(shape, v, rtol, op, cuts):
    """One dose of ``dose``, which then decays: the column by ``dose`` is the value for a dose of
    1. The product crosses so slowly that the solver's error moves the instant of it."""
    dosed = "species D, N; D = 0; N = 0; D' = -0.3*D; dose = 1;\n"
    dosed += f"E: at ({SHAPES[shape][0]} {op} 1): D = D + dose, N = N + 1;"
    text = _text(shape, v, extra=dosed, counted=False)
    result = _legs(_sim(text, ["dose"]), cuts, rtol, carry_sensitivities=True)
    assert float(result.species["N"][-1]) == 1
    left = float(result.species["D"][-1])
    assert 0 < left < 1
    column = np.asarray(result.sensitivities)[:, list(result.species_names).index("D"), 0]
    assert column[-1] == pytest.approx(left, rel=1e-5)


def test_a_slow_crossing_costs_few_steps_of_the_solver():
    """The state is within the solver's error of the threshold for hundreds of time units, where
    the events' residuals are read against the sides the state crossed to."""
    with_events, without = (
        _legs(_sim(_text("product", 1e-6, counted=counted)), (0, 4), 1e-6).solver_stats["n_steps"]
        for counted in (True, False)
    )
    assert with_events < 3 * without


@pytest.mark.parametrize("write", ["A = A + none", "A = A*same"])
@pytest.mark.parametrize("v", [0.1, -0.1, 1e-3, -1e-3, 1e-5, -1e-5])
def test_an_event_that_writes_what_the_state_is_leaves_the_others_to_fire_once(v, write):
    past = ">" if v > 0 else "<"
    extra = f"none = 0; same = 1;\nW: at (A {past} 1): {write};"
    for rtol in (1e-5, 1e-7, 1e-9):
        assert _fires(_legs(_sim(_text("single", v, extra=extra)), (0, 4), rtol)) == _once(v), rtol


# ─── A state that does cross again ───────────────────────────────────────────


@pytest.mark.parametrize("tail", ["", " && time > -1"], ids=["alone", "with another condition"])
@pytest.mark.parametrize("v", [0.1, -0.1, 1e-3, -1e-3])
@pytest.mark.parametrize("later", [1e-2, 0.5])
def test_a_state_that_turns_back_is_seen_to(v, tail, later):
    """An event turns the state round ``later``, 1e-5 to 0.05 past the threshold, and each event
    fires for the crossing its trigger turns true at."""
    past = ">" if v > 0 else "<"
    turn = f"T: at {later} after (A {past} 1): v = {-v!r};"
    assert _fires(_legs(_sim(_text("single", v, tail, extra=turn)), (0, 4))) == [1, 1, 1, 1]


@pytest.mark.parametrize("v", [1e-5, -1e-5, 1e-6, -1e-6])
def test_a_state_turned_round_between_two_runs_crosses_back(v):
    """The first run ends on the threshold, which the state has crossed. Turned round there, it
    crosses back at the start of the next, and each of the other two events fires."""
    sim = _sim(_text("single", v))
    ended = _legs(sim, (0, _just_past(v)))
    assert float(ended.species["A"][-1]) == pytest.approx(1, abs=2e-14)
    assert _fires(ended) == _once(v)
    sim.model.set_param("v", -v)
    result = sim.run(t_span=(_just_past(v), 4), n_points=3, rtol=1e-8, atol=1e-10, start="live")
    assert _fires(result) == [1, 1, 1, 1]


@pytest.mark.parametrize(
    ("shape", "v", "rtol"),
    [
        ("product", -3e-6, 1e-7),
        ("product", 3e-6, 1e-7),
        ("product", -1e-6, 1e-6),
        ("total", 1e-6, 1e-6),
        ("total", -1e-6, 1e-6),
    ],
)
def test_a_state_turned_round_within_the_solvers_error_of_the_threshold_crosses_once(
    shape, v, rtol
):
    """The first run ends at the crossing as far as the solver can tell: it may have fired the
    events for it, or have left that to the next. Turned round there, the state goes back over
    the threshold once, or it never comes to it, where the solver's error can still take it over
    and back."""
    sim = _sim(_text(shape, v))
    ended = _fires(_legs(sim, (0, AT), rtol))
    assert ended in (_once(v), [0, 0, 0, 0])
    sim.model.set_param("v", -v)
    result = sim.run(t_span=(AT, 4), n_points=3, rtol=rtol, atol=rtol * 1e-2, start="live")
    assert _fires(result) == [1, 1, 1, 1] or _fires(result) == ended == [0, 0, 0, 0]


# ─── From run to run ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "cuts", [(0, 1, 1.9), (0, 0.5, 1, 1.2, 1.9), (0, 1, math.nextafter(1, 2))]
)
@pytest.mark.parametrize("persistent", ["", ", persistent=false"])
@pytest.mark.parametrize("trigger", ["X*time > 1", "time - X > 0", "X*time >= 1", "time - X >= 0"])
def test_a_trigger_on_the_time_and_a_state_fires_once_in_runs_cut_at_it(trigger, persistent, cuts):
    text = f"species X, N; X = 1; N = 0; X' = 0*X;\nE: at ({trigger}){persistent}: N = N + 1;\n"
    assert float(_legs(_sim(text), cuts).species["N"][-1]) == 1


@pytest.mark.parametrize("op", OPS)
def test_a_run_the_solver_steps_past_the_end_of_leaves_the_side_it_ends_on(op):
    """Where a trigger turns false nothing fires, and the solver goes on: here past the end of
    the first run, to where the state is off the threshold that the run itself ends on."""
    text = (
        "species X, N; X = 0.99999995; N = 0; p = 1e-7;\nX' = p*(1 + (X - 1)^2);\n"
        f"E: at (X {op} 1): N = N + 1;\n"
    )
    result = _legs(_sim(text), (0, 0.5, 1))
    assert float(result.species["N"][-1]) == (1 if ">" in op else 0)


@pytest.mark.parametrize("tail", ["", " && time > -1"], ids=["alone", "with another condition"])
@pytest.mark.parametrize(
    ("start", "v", "fires"),
    [
        (0.5, 1, [1, 1, 0, 0]),
        (0.5, -1, [0, 1, 1, 0]),
        (1.5, 1, [1, 0, 0, 1]),
        (1.5, -1, [0, 0, 1, 1]),
    ],
)
def test_a_state_set_on_a_threshold_between_two_runs_is_read_as_it_stands(start, v, fires, tail):
    """``X >= 1`` holds at X = 1, also where X then falls. The last run ended off the threshold,
    so no rounding error put the state there."""
    text = f"species X, N0, N1, N2, N3; X = {start}; v = 0; X' = v - 0.001*(X - 1)^2;\n"
    text += "N0 = 0; N1 = 0; N2 = 0; N3 = 0;\n"
    text += "".join(f"E{i}: at (X {op} 1{tail}): N{i} = N{i} + 1;\n" for i, op in enumerate(OPS))
    sim = _sim(text)
    _legs(sim, (0, 1))
    sim.model.set_concentration("X", 1.0)
    sim.model.set_param("v", v)
    result = sim.run(t_span=(1, 1.3), n_points=3, rtol=1e-8, atol=1e-10, start="live")
    assert _fires(result) == fires


@pytest.mark.parametrize(("v", "fires"), [(1e-4, [2, 1, 0, 1]), (-1e-4, [0, 1, 2, 1])])
def test_a_state_set_back_onto_a_threshold_just_crossed_is_read_as_it_stands(v, fires):
    """The state has moved 1e-14 since the first run crossed. Set to 1 it is on the threshold,
    which ``>=`` and ``<=`` hold at, and which it then leaves for ``>`` or ``<`` a second time."""
    cut = AT + 1e-10
    sim = _sim(_text("single", v))
    assert _fires(_legs(sim, (0, cut))) == _once(v)
    sim.model.set_concentration("A", 1.0)
    result = sim.run(t_span=(cut, 4), n_points=3, rtol=1e-8, atol=1e-10, start="live")
    assert _fires(result) == fires


def test_a_threshold_moved_between_two_runs_is_crossed_again():
    text = _text("single", 0.1).replace(" 1);", " c);").replace(" 1):", " c):") + "c = 1;\n"
    sim = _sim(text)
    assert _fires(_legs(sim, (0, AT)))[1] == 1
    sim.model.set_param("c", 1.1)
    result = sim.run(t_span=(AT, 4), n_points=3, rtol=1e-8, atol=1e-10, start="live")
    # A is at 1.1 just before t = 3.
    assert _fires(result)[1] == 2


def test_the_side_a_run_ends_on_goes_with_the_models_event_state():
    """Through a clone, ``event_carry()`` and ``set_event_carry()``, and the record a run is done
    again from. A run that ends off every threshold leaves none."""
    text = _text("total", -1e-3)
    tol = {"rtol": 1e-9, "atol": 1e-11, "n_points": 3}
    sim = _sim(text)
    sim.run(t_span=(0, 1.5), **tol)
    assert len(sim.model._core.event_carry()) == 3
    cut = _just_past(1e-3)
    sim.run(t_span=(1.5, cut), start="live", **tol)
    carry = sim.model._core.event_carry()
    slides, sides = carry[3]
    assert slides == []
    # By event, each on its only comparison, below 0 where it does not hold.
    assert [side[:4] for side in sides] == [
        (0, 0, "", -1),
        (1, 0, "", -1),
        (2, 0, "", 1),
        (3, 0, "", 1),
    ]
    assert all(abs(residual) <= band < 1e-12 for *_, band, residual in sides)

    clone, given = sim.model.clone(), sim.model.clone()
    given._core.set_event_carry(carry)
    assert clone._core.event_carry() == given._core.event_carry() == carry
    on = sim.run(t_span=(cut, 4), start="live", **tol)
    assert _fires(on) == _once(-1)
    record = json.loads(json.dumps(on.record))
    left = record["run"]["start_carry"]["events"]["thresholds"]
    assert left == [[], [list(one) for one in sides]]
    for again in (
        *(
            bngsim.Simulator(model, method="ode", switches="held").run(
                t_span=(cut, 4), start="live", **tol
            )
            for model in (clone, given)
        ),
        on.rerun(),
    ):
        np.testing.assert_array_equal(np.asarray(again.species), np.asarray(on.species))
