"""Stop conditions and the steady-state stop on the held engine (issue #2489, contract D18).

A condition is asked of each row, of the state everything at an instant leaves, and where a
comparison starts to hold between two rows. The run ends at the first instant one holds. Each stop
is checked against its exact time, every row before it against the same run with no condition, to
the bit, and what the two engines do at one instant against the table in the contract.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim import StopConditionMet

TIGHT = {"rtol": 1e-10, "atol": 1e-12}
#: How far from its exact time a run at TIGHT may stop. The solver's error in the state puts a
#: stop about 2e-8 off, and how far depends on the last digits, so on the machine.
NEAR = 1e-7
SPAN = {"t_span": (0.0, 6.0), "n_points": 7}  # a row at every whole time


# ─── The models, and their closed forms ───────────────────────────────────────


def _net(law: str) -> str:
    """X decays from 1, and Z grows at ``law``."""
    return f"""begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
    4 x0 1
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 X() x0
    2 Z() 0
end species
begin reactions
    1 0 2 f
    2 1 0 k2
end reactions
begin groups
    1 Xobs 1
    2 Zobs 2
end groups
"""


NETS = {
    "plain": _net("k1"),
    "time": _net("if(time()<c,k1,0)"),
    "state": _net("if(Xobs>0.5,k1,0)"),
}
#: The same, with a dose of X at c, and X set to 2 where it falls to 0.5.
EVENTS = """model m
  species X, Z; X = 1; Z = 0; k1 = 2; k2 = 0.25; c = 1.5; thr = 0.5;
  J1: -> Z; k1*X;
  J2: X -> ; k2*X;
  at (time > c): X = X + 1;
  at (X < thr): X = 2;
end"""

LN2 = math.log(2.0)


def _antimony(text: str) -> bngsim.Model:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_antimony_string(text)


@pytest.fixture
def model(tmp_path):
    def make(kind: str) -> bngsim.Model:
        if kind == "events":
            return _antimony(EVENTS)
        path = tmp_path / f"{kind}.net"
        path.write_text(NETS[kind])
        return bngsim.Model.from_net(str(path))

    return make


def _sim(model, *conditions, columns=(), ic=(), switches="held") -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(
            model,
            switches=switches,
            sensitivity_params=list(columns) or None,
            sensitivity_ic=list(ic) or None,
        )
    for condition in conditions:
        sim.add_stop_condition(condition)
    return sim


def _stop(sim, **run) -> bngsim.Result:
    """The result a run cut at a stop condition gives."""
    with pytest.raises(StopConditionMet) as met:
        sim.run(**{**SPAN, **TIGHT, **run})
    return met.value.result


def _rows_before_are_those_of_the_plain_run(stopped, plain) -> None:
    n = len(stopped.time) - 1
    assert np.array_equal(stopped.time[:n], plain.time[:n])
    assert stopped.time[n - 1] < stopped.time[n] <= plain.time[n]
    for block in ("species", "observables", "expressions", "sensitivities"):
        a, b = np.asarray(getattr(stopped, block)), np.asarray(getattr(plain, block))
        if b.size:
            assert np.array_equal(a[:n], b[:n], equal_nan=True), block


def next_after(t: float) -> float:
    return math.nextafter(t, math.inf)


# ─── Where a run ends ─────────────────────────────────────────────────────────

#: The model, the condition, and the time it starts to hold.
STARTS = [
    ("plain", "Zobs >= 1.7", 0.85),
    ("plain", "Zobs > 1.7", 0.85),
    ("plain", "Xobs < 0.5", 4 * LN2),
    ("plain", "Xobs <= 0.5", 4 * LN2),
    ("plain", "Zobs - 3.3", 1.65),
    ("plain", "0.5 >= Xobs", 4 * LN2),
    ("plain", "Zobs*Xobs > 1.7 - 0.5", None),
    ("time", "Zobs >= 1.7", 0.85),
    ("time", "Xobs < 0.5", 4 * LN2),
    ("time", "Zobs > 2.9", 1.45),
    ("state", "Zobs >= 5.5", 2.75),
    ("state", "Xobs < 0.3", -4 * math.log(0.3)),
    # On the switch's own surface.
    ("state", "Xobs <= 0.5", 4 * LN2),
    ("state", "Xobs < 0.5", 4 * LN2),
    # Before the dose, and after it: X is 1.687 there, and falls to 1.2 at 2.863.
    ("events", "X < 0.75", -4 * math.log(0.75)),
    ("events", "X > 1.2", next_after(1.5)),
    ("events", "X < 1.2 and time > 1.6", 3.0),
]


@pytest.mark.parametrize("columns", [(), ("k1", "k2")])
@pytest.mark.parametrize("kind, condition, at", STARTS)
def test_a_run_ends_where_the_condition_starts_to_hold(model, kind, condition, at, columns):
    plain = _sim(model(kind), columns=columns).run(**SPAN, **TIGHT)
    sim = _sim(model(kind), condition, columns=columns)
    stopped = _stop(sim)
    assert stopped.stop_condition == condition
    if at is not None:
        assert stopped.time[-1] == pytest.approx(at, abs=NEAR)
    _rows_before_are_those_of_the_plain_run(stopped, plain)
    # The model and the clock are left there.
    assert sim.current_time == stopped.time[-1]
    np.testing.assert_array_equal(sim.model.get_state(), np.asarray(stopped.species)[-1])


@pytest.mark.parametrize("columns", [(), ("k1",)])
@pytest.mark.parametrize("kind", ["plain", "time", "state", "events"])
def test_a_time_asked_for_ends_the_run_there(model, kind, columns):
    """``t >= 2.3`` is met at 2.3 itself and ``t > 2.3`` at the next double."""
    for condition, at in (("t >= 2.3", 2.3), ("t > 2.3", next_after(2.3)), ("time > 0", 5e-324)):
        assert _stop(_sim(model(kind), condition, columns=columns)).time[-1] == at


def test_the_last_row_reads_the_condition_as_met(model):
    """Whatever the rounding of its time, the state of the last row meets the condition."""
    for threshold in np.linspace(0.31, 0.93, 40).tolist():
        for op, met in (("<", np.less), ("<=", np.less_equal)):
            stopped = _stop(_sim(model("state"), f"Xobs {op} {threshold!r}"))
            x = np.asarray(stopped.observables)[:, 0]
            assert met(x[-1], threshold) and not met(x[:-1], threshold).any()


def test_a_condition_that_holds_at_the_start_ends_the_run_there(model):
    for kind in ("plain", "time", "state", "events"):
        name = "X" if kind == "events" else "Xobs"
        stopped = _stop(_sim(model(kind), f"{name} > 0.9"))
        assert stopped.time.tolist() == [0.0]


@pytest.mark.parametrize("columns", [(), ("k1", "k2")])
@pytest.mark.parametrize("n_points", [2, 7, 61])
@pytest.mark.parametrize("kind", ["plain", "time", "state", "events"])
def test_a_condition_never_met_gives_the_run_without_it(model, kind, n_points, columns):
    x, z = ("X", "Z") if kind == "events" else ("Xobs", "Zobs")
    never = [f"{x} > 100", f"{z} < -1", "time > 100", f"{x} < 1.5 and {z} < -1", f"{z} - 1000"]
    span = {"t_span": (0.0, 6.0), "n_points": n_points, **TIGHT}
    plain = _sim(model(kind), columns=columns).run(**span)
    asked = _sim(model(kind), *never, columns=columns).run(**span)
    for block in ("time", "species", "observables", "expressions", "sensitivities"):
        a, b = np.asarray(getattr(asked, block)), np.asarray(getattr(plain, block))
        assert np.array_equal(a, b, equal_nan=True), block
    assert asked.stop_condition is None
    assert asked.solver_stats["n_steps"] == plain.solver_stats["n_steps"]


@pytest.mark.parametrize("columns", [(), ("k1", "k2")])
@pytest.mark.parametrize("span", [1e3, 1e5])
def test_asking_changes_no_step_of_a_long_stretch(model, span, columns):
    """Between a switch and a row far away the engine steps on its own, and asked for a condition
    it takes the same steps. With columns it also raises their error floors as it goes, one step
    at a time."""
    run = {"t_span": (0.0, span), "n_points": 5}
    for kind in ("plain", "time", "state"):
        plain = _sim(model(kind), columns=columns).run(**run)
        asked = _sim(model(kind), "Xobs > 5", "Zobs < -1", columns=columns).run(**run)
        assert np.array_equal(np.asarray(asked.species), np.asarray(plain.species))
        assert np.array_equal(
            np.asarray(asked.sensitivities), np.asarray(plain.sensitivities), equal_nan=True
        )
        assert asked.solver_stats["n_steps"] == plain.solver_stats["n_steps"]


@pytest.mark.parametrize("columns", [(), ("k",)])
@pytest.mark.parametrize("trigger", ["time > 5", "time >= 5"])
def test_a_condition_never_met_moves_no_row_that_an_event_falls_on(trigger, columns):
    """The event of ``time > 5`` fires one double past the row at 5, and CVODES gives that row the
    state at the event. BIOMD0000000001 and nine more of the BioModels files."""
    text = f"model m; X = 1; k = 0.3; J: X -> ; k*X; at ({trigger}): X = X + 1; end"
    span = {"t_span": (0.0, 10.0), "n_points": 11}
    plain = _sim(_antimony(text), columns=columns).run(**span)
    asked = _sim(_antimony(text), "X > 100", columns=columns).run(**span)
    for block in ("species", "sensitivities"):
        assert np.array_equal(np.asarray(getattr(asked, block)), np.asarray(getattr(plain, block)))


def test_a_condition_is_looked_for_within_a_step():
    """Rows at the ends alone: X = 1 - cos(t) rises over 1.9 at 2.69, and is back at 0 at 2 pi."""
    m = _antimony("""model m
  species X, Y; X = 0; Y = 0; X' = Y; Y' = 1 - X;
end""")
    end = 2 * math.pi
    stopped = _stop(_sim(m, "X > 1.9"), t_span=(0.0, end), n_points=2)
    assert stopped.time[-1] == pytest.approx(math.acos(-0.9), abs=NEAR)


@pytest.mark.parametrize("columns", [(), ("k",)])
def test_a_condition_that_holds_for_over_half_a_step_is_not_missed(columns):
    """X grows at 1, in steps of 10, and is within 3 of a place that 25 runs move by 10 in all."""
    m = _antimony("model m; X = 0; k = 1; J: -> X; k; end")
    for at in np.linspace(80.0, 90.0, 25):
        sim = _sim(
            m.clone(), f"(X - {at!r})*(X - {at!r}) < 9".replace("np.float64", ""), columns=columns
        )
        stopped = _stop(sim, t_span=(0.0, 200.0), n_points=2, max_step=10.0)
        assert stopped.time[-1] == pytest.approx(at - 3.0, rel=1e-9)
        assert np.asarray(stopped.species)[-1, 0] == pytest.approx(at - 3.0, rel=1e-9)


def test_a_condition_with_no_crossing_is_asked_at_the_rows_and_the_instants(model):
    """Two comparisons joined are no one crossing: asked at the rows, and at the switch at 1.5."""
    assert _stop(_sim(model("plain"), "Xobs < 0.9 and time > 0.1")).time[-1] == 1.0
    assert _stop(_sim(model("plain"), "Xobs < 0.77 and time > 1")).time[-1] == 2.0
    assert _stop(_sim(model("time"), "Xobs < 0.77 and time > 1")).time[-1] == 1.5


def test_the_first_added_names_the_stop_of_several_at_one_instant(model):
    both = _sim(model("time"), "Zobs >= 1.7", "Zobs + Zobs >= 3.4")
    other = _sim(model("time"), "Zobs + Zobs >= 3.4", "Zobs >= 1.7")
    assert _stop(both).stop_condition == "Zobs >= 1.7"
    assert _stop(other).stop_condition == "Zobs + Zobs >= 3.4"
    # And one added later that holds earlier ends the run.
    assert _stop(_sim(model("time"), "time >= 2", "Zobs >= 1.7")).stop_condition == "Zobs >= 1.7"


def test_a_callable_and_a_rules_target_are_asked_of_the_result(model):
    seen = []

    def low(result) -> bool:
        seen.append(len(result.time))
        return result.species[-1, 0] < 0.3

    assert len(_stop(_sim(model("time"), low)).time) == 7
    assert seen == [7]
    m = _antimony("""model m
  species X, R; X = 1; k = 0.25; c = 1.5; R := 2*X;
  J1: X -> ; k*X*piecewise(1, time < c, 2);
end""")
    # R falls under 1 past the switch, and the first row it is seen at is 3.
    ends = {s: _stop(_sim(m.clone(), "R < 1", switches=s)).time[-1] for s in ("live", "held")}
    assert ends == {"live": 3.0, "held": 3.0}


# ─── At the same instant as an event, a dose or a switch (contract D18) ───────


def _constant(events: str, x0: float = 0.0) -> str:
    return f"""model m
  species X, Y; X = {x0}; Y = 0; k = 1;
  J1: -> Y; k;
  {events}
end"""


SWITCH_ON_TIME = """model m
  species X; X = 0;
  J1: -> X; piecewise(1, time < 4.5, 2);
end"""
SWITCH_ON_X = """model m
  species X; X = 0;
  J1: -> X; piecewise(1, X < 4.5, 2);
end"""
RESET = """model m
  species X; X = 0;
  J1: -> X; 4;
  at (X >= 10): X = 0;
end"""

#: The model, the condition, and where each engine ends the run, with a row at every whole time;
#: None where it does not. The table of contract D18.
TABLE = {
    "a dose that stays": (_constant("at (time >= 2.5): X = 5;"), "X > 1", 3.0, 2.5),
    "a dose cleared before the next row": (
        _constant("at (time >= 2.5): X = 5; at (time >= 2.8): X = 0;"),
        "X > 1",
        None,
        2.5,
    ),
    "a time, and a switch on the time there": (SWITCH_ON_TIME, "t >= 4.5", 5.0, 4.5),
    "a state, and a switch on the state there": (SWITCH_ON_X, "X >= 4.5", 5.0, 4.5),
    "just past a time": (_constant(""), "t > 5", 5.00000000000012, next_after(5.0)),
    "an event that undoes it": (RESET, "X >= 10", None, None),
}


@pytest.mark.parametrize("case", TABLE)
@pytest.mark.parametrize("switches", ["live", "held"])
def test_the_two_engines_at_one_instant(case, switches):
    text, condition, live, held = TABLE[case]
    want = live if switches == "live" else held
    sim = _sim(_antimony(text), condition, switches=switches)
    if want is None:
        assert sim.run(**SPAN, **TIGHT).stop_condition is None
        return
    stopped = _stop(sim)
    assert stopped.time[-1] == pytest.approx(want, rel=1e-13 if switches == "live" else 1e-15)


@pytest.mark.parametrize("columns", [(), ("k",)])
def test_a_lift_and_a_set_back_at_one_instant_are_one_batch(columns):
    """The condition is asked once, of what the whole batch leaves."""
    both = "at (time >= 2.5), priority = 2: X = 5; at (time >= 2.5), priority = 1: X = 0;"
    cascade = "at (time >= 2.5): X = 5; at (X > 4): X = 0;"
    kept = "at (time >= 2.5), priority = 2: X = 0; at (time >= 2.5), priority = 1: X = 5;"
    for events in (both, cascade):
        sim = _sim(_antimony(_constant(events)), "X > 1", columns=columns)
        result = sim.run(**SPAN, **TIGHT)
        assert result.stop_condition is None and len(result.time) == 7
    stopped = _stop(_sim(_antimony(_constant(kept)), "X > 1", columns=columns))
    assert stopped.time[-1] == 2.5
    assert np.asarray(stopped.species)[-1].tolist() == pytest.approx([5.0, 2.5])


def test_a_delayed_event_and_a_timer_at_one_instant_are_one_batch():
    """The timer's acts first, the delayed one after it, and then the condition is asked."""
    late, dose = "at 1.5 after (time >= 1): X = 0;", "at (time >= 2.5): X = 5;"
    result = _sim(_antimony(_constant(late + dose)), "X > 1").run(**SPAN, **TIGHT)
    assert result.stop_condition is None and np.asarray(result.species)[-1, 0] == 0.0
    late, dose = "at 1.5 after (time >= 1): X = 5;", "at (time >= 2.5): X = 0;"
    stopped = _stop(_sim(_antimony(_constant(late + dose)), "X > 1"))
    assert stopped.time[-1] == 2.5 and np.asarray(stopped.species)[-1, 0] == 5.0


def test_an_event_and_its_strict_twin_are_two_instants():
    """``time > 2.5`` fires at the double after 2.5 (contract D17), so the state is asked first of
    what ``time >= 2.5`` leaves."""
    text = _constant("at (time >= 2.5): X = 5; at (time > 2.5): X = 0;")
    assert _stop(_sim(_antimony(text), "X > 1")).time[-1] == 2.5
    text = _constant("at (time > 2.5): X = 5;")
    assert _stop(_sim(_antimony(text), "X > 1")).time[-1] == next_after(2.5)


def test_a_time_condition_at_an_events_own_time():
    """At 5, whose row is before a strict trigger's event and after a loose one's."""
    for trigger, x_at_5 in (("time >= 5", 7.0), ("time > 5", 0.0)):
        text = _constant(f"at ({trigger}): X = 7;")
        at = _stop(_sim(_antimony(text), "t >= 5"))
        past = _stop(_sim(_antimony(text), "t > 5"))
        assert at.time[-1] == 5.0 and np.asarray(at.species)[-1, 0] == x_at_5
        assert past.time[-1] == next_after(5.0) and np.asarray(past.species)[-1, 0] == 7.0


def test_a_delayed_event_ends_the_run_when_it_acts():
    text = _constant("at 1.25 after (time >= 1): X = 5;")
    assert _stop(_sim(_antimony(text), "X > 1")).time[-1] == 2.25


def test_a_dose_between_rows_far_apart_ends_the_run_at_it(model):
    """A state-switch model with one row, at the end: no row is near the dose."""
    text = """model m
  species X, Z; X = 1; Z = 0; k = 0.25;
  J1: X -> ; k*X;
  J2: -> Z; piecewise(2, X > 0.5, 0);
  at (time >= 3.3): X = 4;
end"""
    stopped = _stop(_sim(_antimony(text), "X > 2"), n_points=2)
    assert stopped.time.tolist() == [0.0, 3.3]
    # The switch went off at 4 ln 2, and is on again at the stop.
    np.testing.assert_allclose(np.asarray(stopped.species)[-1], [4.0, 8 * LN2], rtol=1e-7)


def test_a_refused_batch_raises():
    """Two events that set each other off without end. X is 2 in the middle of it, and the
    condition is not asked there."""
    text = """model m
  species X; X = 0;
  J1: -> X; 1;
  at (X > 1): X = 0.25;
  at (X < 0.5 && time > 0.75): X = 2;
end"""
    for conditions in ((), ("X >= 2",)):
        with pytest.raises(bngsim.SimulationError) as refused:
            _sim(_antimony(text), *conditions).run(**SPAN, **TIGHT)
        assert not isinstance(refused.value, StopConditionMet)


def test_a_state_held_on_its_surface_meets_a_condition_there():
    """X climbs to 1 and stays there, its rate up below 1 and down above. Y grows meanwhile."""
    text = """model m
  species X, Y; X = 0; Y = 0;
  J1: -> X; piecewise(1, X < 1, -1);
  J2: -> Y; X;
end"""
    assert _stop(_sim(_antimony(text), "X >= 1"), n_points=2).time[-1] == pytest.approx(1.0)
    stopped = _stop(_sim(_antimony(text), "Y > 2.25"), n_points=2)
    assert stopped.time[-1] == pytest.approx(2.75, rel=1e-9)
    assert np.asarray(stopped.species)[-1, 0] == pytest.approx(1.0, rel=1e-9)


# ─── The columns at the stop, and going on from it ────────────────────────────


def test_the_columns_of_the_last_row_are_those_at_its_time(model):
    """dX/dk2 = -t X, and Z = k1 t up to the switch, which is at c or at ln(2 x0)/k2."""
    cols = ("k1", "k2", "c", "x0")
    kw = {"columns": cols, "ic": ("Z()",)}

    def last(kind, condition):
        r = _stop(_sim(model(kind), condition, **kw))
        return r.time[-1], np.asarray(r.sensitivities)[-1], np.asarray(r.sensitivities_ic)[-1]

    t, s, s_ic = last("time", "Zobs > 2.9")  # before the switch
    assert t == pytest.approx(1.45)
    x = math.exp(-0.25 * t)
    np.testing.assert_allclose(s, [[0, -t * x, 0, x], [t, 0, 0, 0]], atol=1e-7)
    np.testing.assert_allclose(s_ic, [[0], [1]], atol=1e-9)

    t, s, _ = last("time", "Xobs < 0.5")  # after it
    np.testing.assert_allclose(s, [[0, -t / 2, 0, 0.5], [1.5, 0, 2, 0]], atol=1e-7)

    t, s, _ = last("time", "t >= 1.5")  # on it: the columns of a row there
    row = _sim(model("time"), **kw).run(t_span=(0.0, 6.0), n_points=5, **TIGHT)
    np.testing.assert_allclose(s, np.asarray(row.sensitivities)[1], atol=1e-7)

    t, s, _ = last("state", "Xobs < 0.3")  # past a switch on the state
    off = 4 * LN2
    np.testing.assert_allclose(s, [[0, -t * 0.3, 0, 0.3], [off, -off * 8, 0, 8]], atol=1e-6)


@pytest.mark.parametrize("law, at_c", [("if(time()<=c,k1,0)", 2.0), ("if(time()<c,k1,0)", 0.0)])
def test_the_last_row_reads_a_switch_as_a_row_at_its_time_does(tmp_path, law, at_c):
    """A run with a row at 1.5 has the rate at 1.5 itself there, and so has one that ends there."""
    path = tmp_path / "switch.net"
    path.write_text(_net(law))
    row = _sim(bngsim.Model.from_net(str(path))).run(t_span=(0.0, 6.0), n_points=5, **TIGHT)
    stopped = _stop(_sim(bngsim.Model.from_net(str(path)), "t >= 1.5"))
    assert row.time[1] == stopped.time[-1] == 1.5
    assert np.asarray(row.expressions)[1, 0] == np.asarray(stopped.expressions)[-1, 0] == at_c


#: Where to stop: before the switch, on it, and past it.
STOPS = {
    "time": ["Zobs > 2.9", "t >= 1.5", "t > 1.5", "Xobs < 0.5"],
    "state": ["Zobs >= 5.5", "Xobs <= 0.5", "Xobs < 0.5", "Xobs < 0.3"],
    "events": ["X < 0.75", "t >= 1.5", "X > 1.2", "X < 1.2"],
}


@pytest.mark.parametrize("kind", list(STOPS))
def test_a_run_goes_on_from_a_stop(model, kind):
    """The run cut at a condition and then continued ends where the whole run does."""
    whole = _sim(model(kind)).run(**SPAN, **TIGHT)
    for condition in STOPS[kind]:
        sim = _sim(model(kind), condition)
        stopped = _stop(sim)
        sim.clear_stop_conditions()
        rest = sim.run_until(6.0, n_points=4, **TIGHT)
        assert rest.time[0] == stopped.time[-1]
        np.testing.assert_allclose(
            np.asarray(rest.species)[-1], np.asarray(whole.species)[-1], rtol=1e-7, atol=1e-7
        )


@pytest.mark.parametrize("kind", list(STOPS))
def test_the_columns_go_on_from_a_stop(model, kind):
    """A switch's jump is in the columns once, whether the run stopped before it, on it or past
    it. X is 0.5 to the last digit at some stops where `X <= 0.5` starts to hold, as the machine
    rounds it. The switch is behind the run there, but a run that starts on its threshold cannot
    tell, and refuses the column that moves X."""
    cols = ("k1", "k2", "c")
    whole = _sim(model(kind), columns=cols).run(**SPAN, **TIGHT)
    want = np.asarray(whole.sensitivities)[-1]
    for condition in STOPS[kind]:
        sim = _sim(model(kind), condition, columns=cols)
        stopped = _stop(sim)
        sim.clear_stop_conditions()
        try:
            rest = sim.run(
                t_span=(stopped.time[-1], 6.0), n_points=3, carry_sensitivities=True, **TIGHT
            )
        except bngsim.SensitivityRefusedForParametersError as refused:
            assert (kind, condition) == ("state", "Xobs <= 0.5")
            assert np.asarray(stopped.observables)[-1, 0] == 0.5
            assert "for the column of k2:" in str(refused)
            continue
        np.testing.assert_allclose(
            np.asarray(rest.sensitivities)[-1], want, rtol=2e-6, atol=2e-6, err_msg=condition
        )


# ─── Through the other calls ──────────────────────────────────────────────────


@pytest.mark.parametrize("columns", [(), ("k1", "k2")])
@pytest.mark.parametrize("n_threads", [1, 3])
@pytest.mark.parametrize("kind", ["time", "state", "events"])
def test_the_rows_of_a_batch_end_as_runs_do(model, kind, n_threads, columns):
    z = "Z" if kind == "events" else "Zobs"
    condition = f"{z} >= 2.6"
    values = [0.1, 1.0, 1.9, 2.0, 3.0]
    sim = _sim(model(kind), condition, columns=columns)
    params = [{"k1": k1} for k1 in values]
    rows = sim.run_batch(params=params, num_processors=n_threads, **SPAN, **TIGHT)
    lengths = []
    for k1, row in zip(values, rows, strict=True):
        m = model(kind)
        m.set_param("k1", k1)
        one = _sim(m, condition, columns=columns)
        try:
            alone = one.run(**SPAN, **TIGHT)
        except StopConditionMet as met:
            alone = met.result
        assert row.stop_condition == alone.stop_condition
        assert np.array_equal(row.time, alone.time)
        assert np.array_equal(np.asarray(row.species), np.asarray(alone.species))
        assert np.array_equal(np.asarray(row.sensitivities), np.asarray(alone.sensitivities))
        lengths.append(len(row.time))
    assert lengths[0] == 7 and min(lengths) < 4  # one never meets it, and some do


def test_a_rule_is_worth_what_it_is_where_the_run_ended():
    """``get_param`` of a rule's target, after a run a condition ended and after the whole one."""
    sim = _sim(_antimony("model m; A' = -0.1*A; A = 100; p := 2*time; end"), "A < 50")
    stopped = _stop(sim, t_span=(0.0, 100.0), n_points=101)
    assert stopped.time[-1] == pytest.approx(10 * LN2)
    assert sim.model.get_param("p") == 2 * stopped.time[-1]
    sim.clear_stop_conditions()
    sim.run_until(20.0)
    assert sim.model.get_param("p") == 40.0


def test_run_until_and_a_scan_end_at_the_condition(model):
    sim = _sim(model("time"), "Zobs >= 1.7")
    with pytest.raises(StopConditionMet) as met:
        sim.run_until(6.0, n_points=7, **TIGHT)
    assert met.value.result.time[-1] == pytest.approx(0.85)
    scan = _sim(model("time"), "Zobs >= 1.7").parameter_scan(
        "k1", [1.0, 2.0, 4.0], t_span=(0.0, 6.0), n_points=7, **TIGHT
    )
    np.testing.assert_allclose([r.time[-1] for r in scan], [6.0, 0.85, 0.425])


def test_sample_times_are_the_rows_a_condition_is_asked_at(model):
    """Asked from the first sample time to the last, as the previous engine asks."""
    at = [1.0, 2.0, 4.0]
    for condition in ("Zobs >= 1.7", "Zobs >= 2.5", "Xobs < 0.5", "Xobs < 0.3", "Xobs < 0.96"):
        ends = {}
        for switches in ("live", "held"):
            sim = _sim(model("plain"), condition, switches=switches)
            try:
                r = sim.run(t_span=(0.0, 6.0), sample_times=at, **TIGHT)
            except StopConditionMet as met:
                r = met.result
            ends[switches] = r.time.tolist()
        assert ends["held"] == pytest.approx(ends["live"], rel=1e-9), condition


@pytest.mark.parametrize("record", ["all", "species"])
def test_a_run_that_records_species_alone_ends_at_the_same_place(model, record):
    r = _stop(_sim(model("time"), "Zobs > 2.9"), record=record)
    assert r.time[-1] == pytest.approx(1.45)


@pytest.mark.parametrize("t0", [1e6, 1e12])
def test_a_run_that_starts_far_from_zero(model, t0):
    """On the clock asked for, whose doubles are 1.2e-4 apart at 1e12."""
    gap = math.ulp(t0)
    for kind, condition, at in (
        ("plain", "Xobs < 0.5", 4 * LN2),
        ("plain", f"t >= {t0 + 2.5!r}", 2.5),
        ("state", "Xobs < 0.5", 4 * LN2),
        ("state", "Zobs >= 5.5", 2.75),
    ):
        stopped = _stop(_sim(model(kind), condition), t_span=(t0, t0 + 6.0))
        assert abs((stopped.time[-1] - t0) - at) <= 2 * gap + NEAR, (kind, condition)
        assert np.array_equal(stopped.time[:-1], t0 + np.arange(len(stopped.time) - 1))


def test_a_stop_just_past_a_far_row_is_not_a_second_row_there():
    """Y passes 3.00001 closer to the row at 3 than half of what the doubles are apart at 1e12."""
    m = _antimony("model m; Y = 0; J: -> Y; 1; end")
    stopped = _stop(_sim(m, "Y > 3.00001"), t_span=(1e12, 1e12 + 6.0))
    gap = math.ulp(1e12)
    assert (stopped.time - 1e12).tolist() == [0.0, 1.0, 2.0, 3.0, 3.0 + gap]
    assert 3.00001 < np.asarray(stopped.species)[-1, 0] <= 3.0 + gap


def test_a_model_with_no_species_is_asked_of_its_result():
    text = """model m
  k = 2; y := k*time;
end"""
    for switches in ("live", "held"):
        sim = _sim(_antimony(text), "time >= 2.5", switches=switches)
        assert _stop(sim).time[-1] == 3.0


# ─── The steady-state stop ────────────────────────────────────────────────────

REST = """begin parameters
    1 k 1
    2 s 2
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f
    2 1 0 k
end reactions
begin groups
    1 Xobs 1
end groups
"""


@pytest.mark.parametrize("columns", [(), ("k", "s")])
@pytest.mark.parametrize("law", ["s", "if(Xobs<1,3,s)"])
def test_a_run_ends_at_a_steady_state(tmp_path, law, columns):
    """At the row the previous engine ends at, with the state and the columns at rest."""
    path = tmp_path / "rest.net"
    path.write_text(REST.format(law=law))
    ends = {}
    for switches in ("live", "held"):
        sim = _sim(bngsim.Model.from_net(str(path)), columns=columns, switches=switches)
        r = ends[switches] = sim.run(t_span=(0.0, 100.0), n_points=101, steady_state=True)
        assert r.solver_stats["steady_state_reached"]
        assert 10 < len(r.time) < 60
        assert sim.current_time == r.time[-1]
        assert np.asarray(r.species)[-1, 0] == pytest.approx(2.0, abs=1e-6)
        if columns:
            np.testing.assert_allclose(np.asarray(r.sensitivities)[-1, 0], [-2.0, 1.0], atol=1e-6)
    assert abs(len(ends["held"].time) - len(ends["live"].time)) <= 1
    whole = _sim(bngsim.Model.from_net(str(path)), columns=columns).run(
        t_span=(0.0, 100.0), n_points=101
    )
    n = len(ends["held"].time)
    assert np.array_equal(np.asarray(ends["held"].species), np.asarray(whole.species)[:n])


def test_the_steady_state_waits_for_what_can_still_move(tmp_path):
    """A model that rests and is moved again, by a switch of the clock or by an event, is run to
    the end, on both engines."""
    clock = """model m
  species X; X = 0; k = 1;
  J1: -> X; piecewise(1, time < 50, 2);
  J2: X -> ; k*X;
end"""
    event = """model m
  species X; X = 0; k = 1;
  J1: -> X; 1;
  J2: X -> ; k*X;
  at (time > 50): X = 3;
end"""
    for text in (clock, event):
        rows = []
        for switches in ("live", "held"):
            sim = _sim(_antimony(text), switches=switches)
            r = sim.run(t_span=(0.0, 100.0), n_points=101, steady_state=True)
            assert not r.solver_stats["steady_state_reached"]
            rows.append(np.asarray(r.species))
        assert len(rows[0]) == len(rows[1]) == 101
        np.testing.assert_allclose(rows[0], rows[1], atol=1e-6)


def test_a_batch_ends_each_row_at_its_steady_state(tmp_path):
    path = tmp_path / "rest.net"
    path.write_text(REST.format(law="if(Xobs<1,3,s)"))
    params = [{"k": 0.5}, {"k": 1.0}, {"k": 2.0}]
    sim = _sim(bngsim.Model.from_net(str(path)))
    rows = sim.run_batch(
        params=params, t_span=(0.0, 100.0), n_points=101, steady_state=True, num_processors=2
    )
    for given, row in zip(params, rows, strict=True):
        m = bngsim.Model.from_net(str(path))
        m.set_param("k", given["k"])
        one = _sim(m).run(t_span=(0.0, 100.0), n_points=101, steady_state=True)
        assert len(one.time) < 101
        assert np.array_equal(np.asarray(row.species), np.asarray(one.species))


@pytest.mark.parametrize("switches", ["live", "held"])
def test_the_steady_state_is_asked_before_the_conditions(tmp_path, switches):
    """At a row where both hold, as on the previous engine: the run ends at rest, and the
    condition is then found met in its result."""
    path = tmp_path / "rest.net"
    path.write_text(REST.format(law="s"))
    run = {"t_span": (0.0, 100.0), "n_points": 101, "steady_state": True}
    at = _sim(bngsim.Model.from_net(str(path)), switches=switches).run(**run).time[-1]
    condition = f"time > {at - 0.5} and Xobs > 0"
    sim = _sim(bngsim.Model.from_net(str(path)), condition, switches=switches)
    with pytest.raises(StopConditionMet) as met:
        sim.run(**run)
    result = met.value.result
    assert result.time[-1] == at
    assert result.stop_condition == condition
    assert result.solver_stats["steady_state_reached"]


@pytest.mark.parametrize("switches", ["live", "held"])
def test_a_run_that_starts_at_rest_ends_at_its_second_row(tmp_path, switches):
    """No row before the first has been compared with it."""
    path = tmp_path / "rest.net"
    path.write_text(REST.format(law="s"))
    m = bngsim.Model.from_net(str(path))
    m.set_concentration("X()", 2.0)
    r = _sim(m, switches=switches).run(t_span=(0.0, 100.0), n_points=101, steady_state=True)
    assert r.solver_stats["steady_state_reached"]
    assert r.time.tolist() == [0.0, 1.0]
