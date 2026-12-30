"""A held run places the stops of a trigger that counts from a time a fire set (#2477).

An event such as ``at (time - last >= period): last = time`` moves its own next
crossing each time it fires. The run asked for its plan again at each such fire,
which was 80% of a run of BIOMD0000000408: it ran five times slower held than on
the previous engine. The run now works out such a crossing itself
(``bngsim._held_timers``) and asks for its plan only where the crossing is too close
to another stop, or is not of that kind.

What is checked here:

- the stops the run places are the stops the plan gives. With
  ``BNGSIM_HELD_CHECK_REPLANS=1`` a run does both at each fire and compares them,
  field by field; and the rows are those of a run that asks for its plan at each
  fire, bit for bit;
- the plan the run asks for after it has placed some is the plan worked out in full;
- how many times a run asks for its plan, which is counted, not timed.

How the stops are put among the others is ``tests/test_held_parts.cpp``'s to check.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _held_replan, _held_timers
from bngsim._held_engine import HeldEngine

_ISSUE_MODEL = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "sbml_events" / "BIOMD0000000408.xml"
)

#: Models with an event of that kind, each with how many of its fires may ask for the plan. The
#: end time is 5 in each.
_MODELS = {
    # The shape of BIOMD0000000408: one event starts what another ends.
    "pulse": (
        "species X; X = 0; var last = 0; var on = 0; period = 0.3; width = 0.1\n"
        "J0: -> X; on - X\n"
        "E1: at (time - last >= period): last = time, on = 1\n"
        "E2: at (time - last >= width && time - last < period): on = 0\n",
        1,
    ),
    # A strict trigger fires a double after its crossing.
    "strict": (
        "species X; X = 0; var last = 0\n"
        "J0: -> X; 1 - X\n"
        "E1: at (time - last > 0.3): last = time, X = X + 1\n",
        1,
    ),
    # Doses at times each fire moves on by a period, until an end time.
    "doses": (
        "species X; X = 0; var next = 0.25; period = 0.4\n"
        "J0: X -> ; X\n"
        "E1: at (time >= next && time <= 4): next = next + period, X = X + 1\n",
        1,
    ),
    # Two timers, one of which sets the other back.
    "two": (
        "species X, Y; X = 0; Y = 0; var a = 0; var b = 0\n"
        "J0: X -> Y; X\n"
        "E1: at (time - a >= 0.35): a = time, X = X + 1\n"
        "E2: at (time - b > 0.83): b = time, a = time + 0.1, Y = Y/2\n",
        1,
    ),
    # Beside switches of the time in a rate law, two of them where a timer fires.
    "beside switches": (
        "species X, Y; X = 0; Y = 0; var next = 0.25\n"
        "J0: -> X; piecewise(1, time >= 1.1, 0) + piecewise(2, time > 2.5, 0) - X\n"
        "J1: -> Y; piecewise(1, time < 3, 0)\n"
        "E1: at (time >= next): next = next + 0.25, X = X + 1\n",
        10,
    ),
    # Beside an event that moves a switch, which only the plan can follow.
    "beside a moved switch": (
        "species X, Y; X = 0; Y = 0; var last = 0; var from = 1.7\n"
        "J0: -> X; 1 - X\n"
        "J1: -> Y; piecewise(1, time > from, 0)\n"
        "E1: at (time - last >= 0.3): last = time, X = X + 1\n"
        "E2: at (time >= 1.25): from = 3.33\n",
        3,
    ),
    # Two events a pulse ends with, one a double after the other. Neither moves anything.
    "twins": (
        "species X, N; X = 0; N = 0; var last = 0\n"
        "J0: -> X; 1 - X\n"
        "E1: at (time - last >= 0.3): last = time, X = X + 1\n"
        "E2: at (time - last > 0.1): X = X/2\n"
        "E3: at (time - last >= 0.1): N = N + X\n",
        1,
    ),
    # The same at an exact time, where the strict one waits for the double after the other's.
    "twins, exact": (
        "species X, N; X = 0; N = 0; var last = 0\n"
        "J0: -> X; 1 - X\n"
        "E1: at (time - last >= 0.5): last = time, X = X + 1\n"
        "E2: at (time - last > 0.125): X = X/2\n"
        "E3: at (time - last >= 0.125): N = N + X\n",
        3,
    ),
    # A fire that has the trigger cross no more.
    "ends": (
        "species X; X = 0; var last = 0; var n = 0\n"
        "J0: -> X; 1 - X\n"
        "E1: at (n < 6 && time - last >= 0.3): last = time, n = n + 1, X = X + 1\n",
        1,
    ),
    # A comparison that crosses nowhere while a parameter stands at 0.
    "guarded": (
        "species X; X = 0; var last = 0; var k = 1; var tn = 2\n"
        "J0: -> X; 1 - X\n"
        "E1: at (k*(time - last) >= 0.3): last = time, k = 1.5 - k/2, X = X + 1\n"
        "E2: at (time >= tn): k = 0, tn = tn + 1.05\n"
        "E3: at (time >= 3.5): k = 1, last = time\n",
        9,
    ),
}


def _run(text_or_model, *, t_end=5.0, times=None, params=None, **kwargs):
    model = text_or_model
    if isinstance(model, str):
        model = bngsim.Model.from_antimony_string(model)
    for name, value in (params or {}).items():
        model.set_param(name, value)
    sim = bngsim.Simulator(model, method="ode", switches="held", **kwargs)
    if times is None:
        times = np.linspace(0.0, t_end, 83)
    return sim.run(sample_times=list(times), rtol=1e-10, atol=1e-12)


def _same(a, b) -> bool:
    return np.asarray(a.species).tobytes() == np.asarray(b.species).tobytes()


@pytest.fixture
def asked(monkeypatch):
    """The times a run asked for its plan at, in a list to clear before each run."""
    monkeypatch.delenv(_held_replan.CHECK_ENV, raising=False)
    times: list[float] = []
    reschedule = HeldEngine._reschedule

    def counted(self, t_now, *args, **kwargs):
        if args[4]:  # with_future: the plan of the rest of the run
            times.append(t_now)
        return reschedule(self, t_now, *args, **kwargs)

    monkeypatch.setattr(HeldEngine, "_reschedule", counted)
    return times


def _checked(monkeypatch, asked, run) -> tuple[int, int]:
    """Has ``run()`` give the same rows with the run placing its timers and without, and in check
    mode each way. How many times each of the first two asked for its plan."""
    n = []
    rows = []
    for place in (True, False):
        with monkeypatch.context() as patch:
            patch.setattr(_held_timers, "PLACE", place)
            asked.clear()
            rows.append(run())
            n.append(len(asked))
    assert _same(*rows)
    monkeypatch.setenv(_held_replan.CHECK_ENV, "1")
    # Each fire's stops against the plan's; then, of a run that places them, the plans it asks for.
    for compare in (True, False):
        with monkeypatch.context() as patch:
            patch.setattr(_held_timers, "COMPARE", compare)
            asked.clear()
            assert _same(run(), rows[0])
            assert len(asked) >= n[0]
    monkeypatch.delenv(_held_replan.CHECK_ENV)
    return n[0], n[1]


@pytest.mark.parametrize("name", list(_MODELS))
def test_the_run_places_a_timer_where_the_plan_would(monkeypatch, asked, name):
    text, most = _MODELS[name]
    placing, asking = _checked(monkeypatch, asked, lambda: _run(text))
    assert placing <= most < asking, (placing, asking)


@pytest.mark.parametrize("name", list(_MODELS))
def test_a_timer_gives_the_rows_of_todays_engine(name):
    """Rows away from the fires, where a row at a double's distance is before one or after it."""
    times = np.linspace(0.0, 5.0, 38) + 0.0123
    held = _run(_MODELS[name][0], times=[0.0, *times])
    live = bngsim.Simulator(
        bngsim.Model.from_antimony_string(_MODELS[name][0]), method="ode", switches="live"
    ).run(sample_times=[0.0, *times], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(held.species, live.species, rtol=1e-7, atol=1e-9)


# ── Close to something else ──────────────────────────────────────────────────


def _doubles_on(t: float, k: int) -> float:
    for _ in range(abs(k)):
        t = math.nextafter(t, math.inf if k > 0 else -math.inf)
    return t


@pytest.mark.parametrize("off", [-1e-11, -1e-13, -1, 0, 1, 1e-13, 1e-11])
@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
@pytest.mark.parametrize("beside", ["switch", "event"])
def test_a_timer_that_crosses_where_something_else_does(monkeypatch, asked, beside, op, off):
    """The third fire is at 1.5, or a rounding error to one side of what else is there."""
    text = (
        "species X, Y; X = 0; Y = 0; var next = 0.5; at_ = 1.5; period = 0.5\n"
        "J0: -> X; 1 - X\n"
        "E1: at (time >= next): next = next + period, X = X + 1\n"
    ) + (
        f"J1: -> Y; piecewise(1, time {op} at_, 0)\n"
        if beside == "switch"
        else f"E2: at (time {op} at_): Y = Y + X\n"
    )
    at = _doubles_on(1.5, off) if isinstance(off, int) else 1.5 + off
    times = sorted({0.0, 1.0, 1.5, at, _doubles_on(at, 1), _doubles_on(1.5, 1), 2.0, 3.2})
    placing, asking = _checked(
        monkeypatch, asked, lambda: _run(text, times=times, params={"at_": at})
    )
    # The fire before has the plan place the one at 1.5, unless that is well away from the other.
    # Where an event may stand true after a fire, the plan is asked too.
    assert asking == 6
    if abs(at - 1.5) > 1e-12 * 1.5 and beside == "switch":
        assert placing == 1
    elif beside == "switch":
        assert placing >= 2


def test_two_thresholds_a_rounding_error_apart(monkeypatch, asked):
    """A trigger of two parts that turn within a rounding error of each other is passed over. A
    plan started between the two sees one of them alone, and had a stop there that changes nothing:
    the check took it for a difference."""
    # BIOMD0000000408 with its pulse as long as its first one.
    _checked(
        monkeypatch,
        asked,
        lambda: _run(
            bngsim.Model.from_sbml(str(_ISSUE_MODEL)),
            times=np.linspace(0.0, 1.01, 30),
            params={"time_Jhyd_step": 1.0},
        ),
    )
    text = (
        "species X, Y; X = 0; Y = 0; var last = 0; var next = 1.5; period = 1.5; stop_ = 4.5\n"
        "J0: -> X; 1 - X\n"
        "E0: at (time - last >= 0.25): last = time, X = X + 1\n"
        "E1: at (time >= next && time < stop_), priority=0: next = next + period, Y = Y + 1\n"
        "E2: at (time > 2.5): Y = Y + 1\n"
    )
    params = {"period": 1.5000000000000002, "stop_": 4.500000000000001}
    _checked(monkeypatch, asked, lambda: _run(text, params=params))


def _drawn(seed: int) -> str:
    """A model with one to three timers, whose times fall on a grid the others are on too."""
    draw = random.Random(seed)
    grid = [0.25 * k for k in range(1, 9)]
    lines = ["species X, Y; X = 0; Y = 0", "J0: -> X; 1 - 0.3*X"]
    n = draw.choice([1, 2, 3])
    for i in range(n):
        op, period = draw.choice([">", ">="]), draw.choice(grid[:4])
        other = draw.randrange(n)
        also = f", t{other} = t{other} + 0.25" if other != i and draw.random() < 0.4 else ""
        if draw.random() < 0.5:
            lines.append(f"var t{i} = 0")
            lines.append(f"E{i}: at (time - t{i} {op} {period}): t{i} = time, X = X + 1{also}")
        else:
            lines.append(f"var t{i} = {draw.choice(grid)}")
            until = f" && time < {2 + draw.choice(grid)}" if draw.random() < 0.5 else ""
            lines.append(
                f"E{i}: at (time {op} t{i}{until}), priority={draw.randrange(3)}:"
                f" t{i} = t{i} + {period}, X = X/2{also}"
            )
    if draw.random() < 0.5:
        lines.append(
            f"J1: -> Y; piecewise(1, time {draw.choice(['>', '<='])} {draw.choice(grid)}, 0)"
        )
    if draw.random() < 0.4:
        lines.append(f"E9: at (time >= {draw.choice(grid) + 0.1}): Y = Y + 1")
    return "\n".join(lines) + "\n"


def test_drawn_models(monkeypatch, asked):
    fewer = 0
    for seed in range(40):
        text = _drawn(seed)
        placing, asking = _checked(
            monkeypatch, asked, lambda text=text: _run(text, times=np.linspace(0.0, 4.0, 33))
        )
        assert placing <= asking, text
        fewer += placing < asking
    assert fewer >= 25


# ── What the run does not place ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        # A clock that counts: each plan starts from where the run has integrated it.
        "species c; c = 0; J0: -> c; 1; E1: at (c >= 0.3): c = 0\n",
        # Its crossing is no formula of the parameters.
        "var last = 0; species X; X = 0; J0: -> X; 1 - X\n"
        "E1: at (sin(time - last) >= 0.5): last = time\n",
        # The state has a say in it.
        "var last = 0; species X; X = 0; J0: -> X; 1 - X\n"
        "E1: at (time - last >= 0.3 && X > 0.1): last = time\n",
        # An event with a delay moves it, at a time the plan does not have.
        "var last = 0; species X; X = 0; J0: -> X; 1 - X\n"
        "E1: at 0.1 after (time - last >= 0.3): last = time\n",
    ],
    ids=["a clock that counts", "no formula", "the state", "a delay"],
)
def test_the_plan_places_what_the_run_cannot(monkeypatch, asked, text):
    engine = HeldEngine(bngsim.Model.from_antimony_string(text), "ode")
    assert engine._timers == []
    placing, asking = _checked(monkeypatch, asked, lambda: _run(text, t_end=2.0))
    assert placing == asking >= 2


def test_a_trigger_that_turns_true_at_the_fire_is_the_plans_to_place(monkeypatch, asked):
    """E2's trigger is false on the double E1 sets ``from`` to, and true on the next."""
    text = (
        "species X; X = 0; var from = 9; var next = 0.5\n"
        "J0: -> X; 1 - X\n"
        "E1: at (time >= next): next = next + 0.7, from = time\n"
        "E2: at (time > from): X = X + 1\n"
    )
    placing, asking = _checked(monkeypatch, asked, lambda: _run(text))
    assert placing == asking == 7


def test_a_trigger_that_reads_a_function_is_the_plans_to_place(monkeypatch, asked):
    """The run has the function at the fire, and not at the time it reads the trigger for."""
    text = (
        "species X; X = 0; var last = 0; age := time - last\n"
        "J0: -> X; 1 - X\n"
        "E1: at (age >= 0.35): last = time, X = X + 1\n"
    )
    placing, asking = _checked(monkeypatch, asked, lambda: _run(text))
    assert placing == asking >= 5


def test_a_crossing_the_schedule_does_not_have_is_the_plans_to_find(monkeypatch, asked):
    """The run reads each trigger at two times between two of its crossings, as the plan does, and
    where they differ asks for the plan, which reports a crossing it does not have."""
    text = _MODELS["pulse"][0]
    want = _run(text)
    monkeypatch.setattr(_held_timers, "_crosses_at", lambda term: "1/0")
    asked.clear()
    assert _same(_run(text), want)
    assert len(asked) >= 10


@pytest.mark.parametrize(
    "events",
    [
        # E0 sets the flag E1 waits for.
        "E0: at (go > 0), t0 = false: s1 = 1\nE1: at (s1 > 0): s2 = 1, X = 5\n",
        # And turns itself false by it.
        "E0: at (go > 0 && s1 < 1), t0 = false: s1 = 1\nE1: at (s1 > 0): s2 = 1, X = 5\n"
        "E2: at (off > 0): go = 0\n",
    ],
    ids=["stands true", "turns false"],
)
def test_events_that_wait_for_flags_alone(events):
    """No trigger or rate reads the time or a species, so a plan has nothing in it. SBML test
    suite case 01466 is one."""
    text = (
        "species X; X = 0; var s1 = 0; var s2 = 0; var go = 1; off = 0\nJ0: -> X; 1 - X\n" + events
    )
    times = [0.0, 0.5, 1.0, 2.0]
    got = np.asarray(_run(text, times=times).species)[:, 0]
    want = [1 + 4 * math.exp(-t) for t in times]
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_a_flag_set_between_two_runs():
    """The same with the flag set by hand: X jumps to 5 and then 6 as the second run starts."""
    model = bngsim.Model.from_antimony_string(
        "species X; X = 0; var s2 = 0; s1 = 0\nJ0: -> X; 1 - X\n"
        "E1: at (s1 > 0): s2 = 1, X = 5\nE2: at (s2 > 0): X = X + 1\n"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held")
    sim.run(sample_times=[0.0, 0.5], rtol=1e-10, atol=1e-12)
    model.set_param("s1", 1.0)
    res = sim.run(sample_times=[0.5, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    want = [1 + 5 * math.exp(0.5 - t) for t in (0.5, 1.0, 2.0)]
    np.testing.assert_allclose(np.asarray(res.species)[:, 0], want, rtol=1e-8)


def test_a_run_with_sensitivities_asks_for_its_plan(monkeypatch, asked):
    """Each crossing's time has a derivative there, which the plan gives with it."""
    text = _MODELS["strict"][0]
    rows = []
    for place in (True, False):
        monkeypatch.setattr(_held_timers, "PLACE", place)
        asked.clear()
        rows.append(_run(text, sensitivity_ic=["X"]))
        assert len(asked) >= 10
    assert _same(*rows)


# ── What it saves ────────────────────────────────────────────────────────────


def test_the_issue_model_asks_for_its_plan_a_few_times(monkeypatch, asked):
    """BIOMD0000000408 fires a thousand times in each unit of time. It asked for its plan at each
    fire."""

    def run(t_end):
        asked.clear()
        rows = _run(bngsim.Model.from_sbml(str(_ISSUE_MODEL)), times=np.linspace(0.0, t_end, 27))
        return rows, len(asked)

    one, n_one = run(1.0)
    two, n_two = run(2.0)
    assert max(n_one, n_two) <= 3, (n_one, n_two)
    monkeypatch.setattr(_held_timers, "PLACE", False)
    asking, n_asking = run(1.0)
    assert n_asking > 900
    assert _same(one, asking)
