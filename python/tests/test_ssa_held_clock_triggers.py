"""SSA/PSA look at a trigger that reads only the clock, through conditions whose
crossings are the run's breakpoints, only in a window that holds one.

Before each firing the loop looks at every trigger that reads the clock across
the window up to the firing's time. ``time >= 172800`` can change only at its
own crossing, which is one of the run's breakpoints, so in a window that holds
no breakpoint it is left at its recorded truth and not read. The engine decides
this per trigger: its own text must read the clock only inside resolved
conditions, what it reads through the model's definitions must hold between
breakpoints too, and it must read no state.

The oracle is the same run with nothing held: with one seed the two draw the
same numbers, so the trajectories are identical, not merely close.
"""

from __future__ import annotations

import warnings

import bngsim
import numpy as np
import pytest
from bngsim._simulator import Simulator

pytest.importorskip("antimony")

BASE = "species S = 50, N = 0; k = 3; J1: => S; k; J2: S => ; 0.05*S; "

# name: (model, the events the engine holds over t = 0 to 10)
HELD = {
    "at or after": (BASE + "E: at (time >= 5): N = N + 100;", [0]),
    "after": (BASE + "E: at (time > 5): N = N + 100;", [0]),
    "after, on an output row": (BASE + "E: at (time > 4): N = N + 100;", [0]),
    "just after the start": (BASE + "E: at (time > 0): N = N + 100;", [0]),
    "falls": (BASE + "E: at (time < 5), t0=false: N = N + 100;", [0]),
    "a window between two rows": (BASE + "E: at (time > 3 && time < 3.2): N = N + 100;", [0]),
    "two windows": (
        BASE + "E: at ((time > 3 && time < 3.2) || (time > 7 && time < 7.01)): N = N + 100;",
        [0],
    ),
    "a threshold in a parameter": (BASE + "T = 5; E: at (time >= T): N = N + 100;", [0]),
    "delayed": (BASE + "E: at 1.5 after (time >= 5): N = N + 100;", [0]),
    "not persistent": (
        BASE + "E: at 2 after (time > 3 && time < 4), persistent=false: N = N + 100;",
        [0],
    ),
    "three events": (
        BASE
        + "E1: at (time >= 2): N = N + 1; E2: at (time >= 2.5): N = N + 10; "
        + "E3: at (time > 9): N = N + 100;",
        [0, 1, 2],
    ),
    "one time, both senses": (
        BASE + "E1: at (time >= 5): N = N + 1; E2: at (time > 5): N = N * 3;",
        [0, 1],
    ),
    "changes a rate": (BASE + "E: at (time >= 5): k = 30;", [0]),
    "assigns the state": (BASE + "E: at (time >= 5): S = 0;", [0]),
    "through a step function": (
        BASE + "f := piecewise(1, time > 5, 0); E: at (f > 0.5): N = N + 100;",
        [0],
    ),
    "through two definitions": (
        BASE + "f := piecewise(1, time > 5, 0); h := 2*f; E: at (h > 0.5): N = N + 100;",
        [0],
    ),
    "beside a rate that is a step": (
        "species S = 50, N = 0; J1: => S; piecewise(10, time > 5, 1); J2: S => ; 0.05*S; "
        "E: at (time >= 7): N = N + 100;",
        [0],
    ),
    "beside a rate that is a curve": (
        "species S = 50, N = 0; J1: => S; 3 + sin(time); J2: S => ; 0.05*S; "
        "E: at (time >= 7): N = N + 100;",
        [0],
    ),
    "beside a state trigger": (
        BASE + "E1: at (time >= 5): N = N + 100; E2: at (S > 60): N = N + 1;",
        [0],
    ),
}

# Triggers that move between breakpoints, or read the state: none is held.
NOT_HELD = {
    "the state and the time": BASE + "E: at (time > 5 && S > 40): N = N + 100;",
    "the state alone": BASE + "E: at (S > 70): N = N + 100;",
    "a curve": BASE + "f := sin(time); E: at (f > 0.5): N = N + 1;",
    "a resolved condition and a curve": (
        BASE + "g := sin(time); E: at ((time > 5) && (g > 0.2)): N = N + 1;"
    ),
    "a step function and a curve": (
        BASE
        + "f := piecewise(1, time > 5, 0); g := sin(time); "
        + "E: at (f > 0.5 && g < 0): N = N + 100;"
    ),
    "the clock in arithmetic": BASE + "E: at ((time > 5) && (time*time < 60)): N = N + 1;",
    "a sawtooth": BASE + "E: at (time % 2 > 1): N = N + 1;",
    "a step call": BASE + "E: at (floor(time) > 4): N = N + 100;",
    "a threshold another event moves": (
        BASE + "T = 8; E0: at (S > 1e9): T = 4; E: at (time >= T): N = N + 100;"
    ),
}

SPANS = [((0.0, 10.0), 11), ((0.0, 4.0), 5), ((5.0, 10.0), 6), ((4.0, 10.0), 4), ((0.0, 5.0), 3)]


@pytest.fixture
def nothing_held(monkeypatch):
    """Switches the classification off: every trigger is looked at before every
    firing, as before the change."""

    def off():
        monkeypatch.setattr(
            Simulator,
            "_ssa_piecewise_constant_triggers",
            staticmethod(lambda model, t_start, t_end, conditions: []),
        )

    return off


def _run(text, span, n, method="ssa", seed=11):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bngsim.Model.from_antimony_string(text)
        kw = {"poplevel": 100} if method == "psa" else {}
        sim = bngsim.Simulator(m, method=method, **kw)
        r = sim.run(t_span=span, n_points=n, seed=seed)
        held = list(sim._sim.held_triggers())
        r2 = sim.run_until(span[1] + 3.0, n_points=4, seed=seed + 1)
    return np.asarray(r.species), np.asarray(r2.species), held


@pytest.mark.parametrize("name", list(HELD))
def test_the_engine_holds_it(name):
    text, want = HELD[name]
    assert _run(text, (0.0, 10.0), 11)[2] == want


@pytest.mark.parametrize("name", list(NOT_HELD))
def test_the_engine_does_not_hold_it(name):
    assert _run(NOT_HELD[name], (0.0, 10.0), 11)[2] == []


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("name", list(HELD) + list(NOT_HELD))
def test_the_run_is_the_one_with_nothing_held(name, method, nothing_held):
    """Over spans that start before, on and after the crossing, and the leg that
    follows each: the same trajectory, number for number."""
    text = HELD[name][0] if name in HELD else NOT_HELD[name]
    with_held = [_run(text, span, n, method) for span, n in SPANS]
    nothing_held()
    for (span, n), (a, a2, _) in zip(SPANS, with_held, strict=True):
        b, b2, held = _run(text, span, n, method)
        assert held == []
        assert np.array_equal(a, b), (name, span)
        assert np.array_equal(a2, b2), (name, span)


def test_the_events_fire():
    """Not merely the same as before: the counts the events leave."""
    for name, want in (
        ("at or after", 100.0),
        ("just after the start", 100.0),
        ("a window between two rows", 100.0),
        ("two windows", 200.0),
        ("three events", 111.0),
        ("one time, both senses", 3.0),
        ("delayed", 100.0),
        ("through a step function", 100.0),
    ):
        species, _, held = _run(HELD[name][0], (0.0, 10.0), 11)
        assert held
        assert species[-1, 1] == want, name


def test_a_run_that_starts_on_the_crossing():
    """``time > 5`` from t = 5: false at the start, true just after it. The
    start is not among the breakpoints, which are those past it."""
    species, _, held = _run(HELD["after"][0], (5.0, 10.0), 6)
    assert held == [0]
    assert species[0, 1] == 0.0
    assert species[1, 1] == 100.0


def test_far_from_the_origin(nothing_held):
    """A run that starts at t = 1e6 keeps its own clock from 0; the crossing is
    found where the model's time reaches it."""
    text = BASE + "E1: at (time > 1000005): N = N + 100; E2: at (time >= 1000007.5): N = N + 7;"
    a, a2, held = _run(text, (1e6, 1e6 + 10.0), 11)
    assert held == [0, 1]
    assert list(a[:, 1]) == [0, 0, 0, 0, 0, 0, 100, 100, 107, 107, 107]
    nothing_held()
    b, b2, _ = _run(text, (1e6, 1e6 + 10.0), 11)
    assert np.array_equal(a, b)
    assert np.array_equal(a2, b2)


def test_what_is_held_follows_the_run():
    """The classification is the run's own: a parameter set between two runs
    moves the crossing, and the next run finds it at its new time."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bngsim.Model.from_antimony_string(HELD["a threshold in a parameter"][0])
        sim = bngsim.Simulator(m, method="ssa")
        first = np.asarray(sim.run(t_span=(0, 10), n_points=11, seed=3).species)
        m.reset()
        m.set_param("T", 8.0)
        second = np.asarray(sim.run(t_span=(0, 10), n_points=11, seed=3).species)
    assert sim._sim.held_triggers() == [0]
    assert list(first[:, 1]) == [0] * 5 + [100] * 6
    assert list(second[:, 1]) == [0] * 8 + [100] * 3


def test_replicates_and_a_batch(nothing_held):
    text = HELD["three events"][0]

    def both():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = bngsim.Model.from_antimony_string(text)
            sim = bngsim.Simulator(m, method="ssa")
            reps = sim.run_replicates(6, t_span=(0, 10), n_points=5, seed=4, squeeze=True)
            batch = sim.run_batch(
                t_span=(0, 10), n_points=5, seed=5, params=[{"k": 2.0}, {"k": 3.0}, {"k": 4.0}]
            )
        return np.asarray(reps.species), np.stack([np.asarray(r.species) for r in batch])

    a = both()
    nothing_held()
    b = both()
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    assert set(a[0][:, -1, 1]) == {111.0}


def test_the_answer_is_kept_only_where_numbers_alone_place_it():
    """``time >= 5`` is placed once for a span; ``time >= T`` on every run,
    because a value of the model moves it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        literal = bngsim.Model.from_antimony_string(HELD["at or after"][0])
        by_value = bngsim.Model.from_antimony_string(HELD["a threshold in a parameter"][0])
    for m, kept in ((literal, True), (by_value, False)):
        conditions = m.time_discontinuity_conditions()
        assert Simulator._ssa_piecewise_constant_triggers(m, 0.0, 10.0, conditions) == [0]
        assert (m._ssa_trigger_held is not None) is kept
        # Another span is another answer: the one kept is the last.
        assert Simulator._ssa_piecewise_constant_triggers(m, 0.0, 20.0, conditions) == [0]
        if kept:
            assert m._ssa_trigger_held[0][:2] == (0.0, 20.0)
            assert m._ssa_trigger_held[1] == (0,)
    # A clone starts from the answer its parent holds, and neither changes it.
    assert literal.clone()._ssa_trigger_held is literal._ssa_trigger_held


def test_a_kept_answer_is_the_one_found(monkeypatch):
    """The second run of a span reads the kept answer and does not place the
    conditions again; the run is the same."""
    import bngsim._switch_sensitivity as sw

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bngsim.Model.from_antimony_string(HELD["three events"][0])
        sim = bngsim.Simulator(m, method="ssa")
        first = np.asarray(sim.run(t_span=(0, 10), n_points=11, seed=3).species)
        assert sim._sim.held_triggers() == [0, 1, 2]

        def placed_again(*args, **kwargs):
            raise AssertionError("the conditions were placed a second time")

        monkeypatch.setattr(sw, "piecewise_constant_time_functions", placed_again)
        m.reset()
        second = np.asarray(sim.run(t_span=(0, 10), n_points=11, seed=3).species)
    assert sim._sim.held_triggers() == [0, 1, 2]
    assert np.array_equal(first, second)


def test_the_core_alone_holds_nothing_it_was_not_told_of():
    """The engine never decides from the text that a condition's crossings are
    breakpoints: with no list handed to it, every trigger is looked at."""
    m = bngsim.Model.from_antimony_string(HELD["at or after"][0])
    core = bngsim._bngsim_core.SsaSimulator(m._core)
    core.set_breakpoints([5.0])
    assert core.held_triggers() == []
    core.set_piecewise_constant_triggers([0])
    assert core.held_triggers() == []  # the last run's, and none has run
