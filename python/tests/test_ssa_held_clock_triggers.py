"""SSA/PSA read a trigger that reads only the clock, through comparisons of
the clock with a threshold, ahead of the loop and not before every firing.

Before each firing the loop looked at every trigger that reads the clock across
the window up to the firing's time. ``time >= 172800`` changes only where the
clock passes its threshold, so the engine reads it ahead (at the next
breakpoint, or a thousandth of the run on where a threshold is more than a
number or a parameter) and passes the windows before that without reading it.
The engine decides this per trigger: its own text must read the clock only
inside such comparisons, what it reads through the model's definitions must hold
between breakpoints too, and it must read no state. It finds each change with
its own evaluator, and does not take the time from where the breakpoint was
placed.

The oracle is the same run with nothing held: with one seed the two draw the
same numbers, so the trajectories are identical, not merely close. The models
fire some 4,000 times a unit of time, so that most windows are shorter than the
reading ahead and are passed on it.
"""

from __future__ import annotations

import warnings

import bngsim
import numpy as np
import pytest
from bngsim._simulator import Simulator

pytest.importorskip("antimony")

BASE = "species S = 1000, N = 0; k = 2000; J1: => S; k; J2: S => ; 0.5*S; "

# name: (model, the events whose trigger the engine reads ahead over t = 0 to 10)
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
    "changes a rate": (BASE + "E: at (time >= 5): k = 3000;", [0]),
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
        "species S = 1000, N = 0; J1: => S; piecewise(3000, time > 5, 2000); J2: S => ; 0.5*S; "
        "E: at (time >= 7): N = N + 100;",
        [0],
    ),
    "beside a rate that steps on its breakpoint": (
        "species S = 1000, N = 0; J1: => S; piecewise(3000, time >= 5, 2000); J2: S => ; 0.5*S; "
        "E: at (time >= 7): N = N + 100;",
        [0],
    ),
    "a window narrower than a reading ahead": (
        BASE + "E: at (time > 3 && time < 3.002): N = N + 100;",
        [0],
    ),
    # Only the trigger the caller named: the engine does not take the form
    # from its own walk, which passes a sawtooth's text as it would a step's.
    "beside a sawtooth trigger": (
        BASE + "E1: at (time >= 5): N = N + 100; E2: at (time % 2 > 1): S = S + 1;",
        [0],
    ),
    "beside a state trigger": (
        BASE + "E1: at (time >= 5): N = N + 100; E2: at (S > 4100): N = N + 1;",
        [0],
    ),
}

# Triggers that move between breakpoints, or read the state: none is held.
NOT_HELD = {
    "the state and the time": BASE + "E: at (time > 5 && S > 3900): N = N + 100;",
    # Of the form, but a rate that reads the clock takes the loop that
    # integrates it, which has its own scan.
    "beside a rate that is a curve": (
        "species S = 1000, N = 0; J1: => S; 2000 + 500*sin(time); J2: S => ; 0.5*S; "
        "E: at (time >= 7): N = N + 100;"
    ),
    "the state alone": BASE + "E: at (S > 4150): N = N + 100;",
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
        ("a window narrower than a reading ahead", 100.0),
        ("two windows", 200.0),
        ("three events", 111.0),
        ("one time, both senses", 3.0),
        ("delayed", 100.0),
        ("through a step function", 100.0),
    ):
        species, _, held = _run(HELD[name][0], (0.0, 10.0), 11)
        assert held == HELD[name][1]
        assert species[-1, 1] == want, name


def test_a_run_that_starts_on_the_crossing():
    """``time > 5`` from t = 5: false at the start, true just after it. The
    start is not among the breakpoints, which are those past it."""
    species, _, held = _run(HELD["after"][0], (5.0, 10.0), 6)
    assert held == [0]
    assert species[0, 1] == 0.0
    assert species[1, 1] == 100.0


FAR = float(2**21)  # past 2**20 a run keeps its own clock, from 0 at its start


def test_far_from_the_origin(nothing_held):
    """The breakpoints are moved onto the run's clock and the model reads
    start + t: each crossing is found where the model's time reaches it."""
    text = BASE + (
        f"E1: at (time > {FAR + 5!r}): N = N + 100; E2: at (time >= {FAR + 7.5!r}): N = N + 7;"
    )
    a, a2, held = _run(text, (FAR, FAR + 10.0), 11)
    assert held == [0, 1]
    assert list(a[:, 1]) == [0, 0, 0, 0, 0, 0, 100, 100, 107, 107, 107]
    nothing_held()
    b, b2, _ = _run(text, (FAR, FAR + 10.0), 11)
    assert np.array_equal(a, b)
    assert np.array_equal(a2, b2)


def test_a_look_just_before_a_far_breakpoint_reads_another_time():
    """One double of the run's clock before a breakpoint is, from a far start,
    the breakpoint itself once the start is added: read there, a ``time >=``
    trigger had already changed, and every breakpoint was bisected down to
    (2.2 times the run's cost with a thousand of them). Counted as the
    readings ahead the run makes, against the same schedule from t = 0."""

    def schedule(start):
        doses = " ".join(
            f"E{i}: at (time >= {start + (i + 1) * 10.0 / 41!r}): N = N + 1;" for i in range(40)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = bngsim.Model.from_antimony_string(BASE + doses)
            sim = bngsim.Simulator(m, method="ssa")
            species = np.asarray(sim.run(t_span=(start, start + 10.0), n_points=3, seed=5).species)
        return species, list(sim._sim.held_triggers()), sim._sim.held_trigger_reads()

    near, near_held, near_reads = schedule(0.0)
    far, far_held, far_reads = schedule(FAR)
    assert near_held == far_held == list(range(40))
    assert near[-1, 1] == far[-1, 1] == 40.0
    assert near_reads > 0
    assert far_reads < 1.5 * near_reads, (far_reads, near_reads)


# Two thresholds so close that the breakpoints fold them into one, the later.
FOLDED = (
    "species S = 100000, N = 0; k = 100000.0; J1: => S; k; J2: S => ; 1*S; "
    "E: at (time > 1700000001.0 && time < 1700000001.00002): N = N + 100;"
)


def test_a_window_whose_two_breakpoints_are_folded_into_one(nothing_held):
    """Read at the one breakpoint left and half way to it the trigger is false,
    and the window before it was passed: the event never fired. The engine is
    handed every change unfolded, and stops its reading at each."""

    def runs():
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in range(4):
                m = bngsim.Model.from_antimony_string(FOLDED)
                sim = bngsim.Simulator(m, method="ssa")
                r = sim.run(t_span=(1.7e9, 1.7e9 + 2.0), n_points=5, seed=seed)
                out.append(np.asarray(r.species))
                held = list(sim._sim.held_triggers())
        return out, held

    a, held = runs()
    assert held == [0]
    assert all(species[-1, 1] == 100.0 for species in a)
    nothing_held()
    b, _ = runs()
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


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


def test_replicates_and_a_batch(nothing_held, monkeypatch):
    """A batch runs each row on an engine of its own: the engines are kept
    here as they are set up, and each is asked what it read ahead."""
    text = HELD["three events"][0]
    engines: list = []
    real = Simulator._apply_ssa_breakpoints

    def kept(sims, model, t_start, t_end):
        engines.extend(sims)
        return real(sims, model, t_start, t_end)

    monkeypatch.setattr(Simulator, "_apply_ssa_breakpoints", staticmethod(kept))

    def both():
        engines.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = bngsim.Model.from_antimony_string(text)
            sim = bngsim.Simulator(m, method="ssa")
            reps = sim.run_replicates(6, t_span=(0, 10), n_points=5, seed=4, squeeze=True)
            after_reps = len(engines)
            batch = sim.run_batch(
                t_span=(0, 10), n_points=5, seed=5, params=[{"k": 1500.0}, {"k": 2500.0}]
            )
        rows = [list(e.held_triggers()) for e in engines[after_reps:]]
        first = [list(e.held_triggers()) for e in engines[:after_reps]]
        return (
            np.asarray(reps.species),
            np.stack([np.asarray(r.species) for r in batch]),
            first,
            rows,
        )

    a = both()
    assert a[2] and all(held == [0, 1, 2] for held in a[2])
    assert a[3] and all(held == [0, 1, 2] for held in a[3])
    nothing_held()
    b = both()
    assert all(held == [] for held in b[2] + b[3])
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    assert set(a[0][:, -1, 1]) == {111.0}
    assert set(a[1][:, -1, 1]) == {111.0}


def test_a_classification_that_raises_is_not_asked_again(monkeypatch):
    """Nothing is held, and the legs that follow do not pay for the failure."""
    import bngsim._switch_sensitivity as sw

    calls = []

    def raises(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("no answer")

    monkeypatch.setattr(sw, "piecewise_constant_time_functions", raises)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bngsim.Model.from_antimony_string(HELD["a threshold in a parameter"][0])
        sim = bngsim.Simulator(m, method="ssa")
        species = np.asarray(sim.run(t_span=(0, 6), n_points=7, seed=3).species)
        assert sim._sim.held_triggers() == []
        for leg in range(6, 9):
            sim.run_until(float(leg + 1), n_points=2, seed=leg)
    assert len(calls) == 1
    assert list(species[:, 1]) == [0] * 5 + [100] * 2


def test_the_form_is_found_once_for_a_model_and_its_clones(monkeypatch):
    """Which triggers are of the form is the model's, not the run's: later
    runs, legs and a clone read the answer the first run made, whatever their
    span and whatever a parameter was set to."""
    import bngsim._switch_sensitivity as sw

    calls = []
    real = sw.piecewise_constant_time_functions

    def counted(*args, **kwargs):
        calls.append(args[1:3])
        return real(*args, **kwargs)

    monkeypatch.setattr(sw, "piecewise_constant_time_functions", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bngsim.Model.from_antimony_string(HELD["a threshold in a parameter"][0])
        sim = bngsim.Simulator(m, method="ssa")
        sim.run(t_span=(0, 2), n_points=3, seed=3)
        assert len(calls) == 1
        for leg in range(2, 8):
            sim.run_until(float(leg + 1), n_points=2, seed=leg)
        assert sim._sim.held_triggers() == [0]
        m.set_param("T", 9.0)
        sim.run_until(12.0, n_points=2, seed=1)
        clone = m.clone()
        bngsim.Simulator(clone, method="ssa").run(t_span=(0, 4), n_points=3, seed=3)
        sim.run_batch(t_span=(0, 3), n_points=3, seed=5, params=[{"k": 1000.0}, {"k": 1500.0}])
    assert len(calls) == 1
    assert clone._ssa_trigger_form is m._ssa_trigger_form


def test_the_clock_against_a_number_is_taken_as_it_stands(monkeypatch):
    """``time >= 5`` needs no placing at all: a schedule of many such events
    costs the model's first run nothing to speak of."""
    import bngsim._switch_sensitivity as sw

    def placed(*args, **kwargs):
        raise AssertionError("a condition was placed")

    monkeypatch.setattr(sw, "piecewise_constant_time_functions", placed)
    doses = " ".join(f"E{i}: at (time >= {0.5 + i}): N = N + 1;" for i in range(10))
    species, _, held = _run(BASE + doses, (0.0, 10.0), 11)
    assert held == list(range(10))
    assert list(species[:, 1]) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


# A threshold the classifier's arithmetic and the engine's round differently:
# the breakpoint is placed away from where the trigger changes.
MISPLACED = {
    "(a - b) + 5 at 1e16": (
        BASE + "a = 1e16; b = 1e16; E: at (time >= (a - b) + 5): N = N + 100;",
        {},
        (0.0, 10.0),
        11,
    ),
    "(a - b) + 5 at 1e17": (
        BASE + "a = 1e17; b = 1e17; E: at (time >= (a - b) + 5): N = N + 100;",
        {},
        (0.0, 10.0),
        11,
    ),
    "a + c - b near 1.4e9": (
        "species S = 1000, N = 0; k = 1e6; J1: => S; k; J2: S => ; 1000*S; "
        "a = 1; b = 1; c = 1; E: at (time >= a + c - b): N = N + 100;",
        {"a": 1401088086.1324146, "b": 1401088078.3625216, "c": 0.21220847702102985},
        (7.9, 8.05),
        4,
    ),
    # The breakpoint 1.2e-7 after the change, where the others have it before.
    "a + c - b near 1.7e9, placed late": (
        "species S = 1000, N = 0; k = 1e6; J1: => S; k; J2: S => ; 1000*S; "
        "a = 1; b = 1; c = 1; E: at (time >= a + c - b): N = N + 100;",
        {"a": 1693761922.5087898, "b": 1693761914.9878483, "c": 0.678965210202586},
        (8.1, 8.3),
        4,
    ),
}


@pytest.mark.parametrize("name", list(MISPLACED))
def test_a_breakpoint_placed_away_from_the_change(name, nothing_held):
    """The event fires where the engine's own trigger changes, on every seed:
    read from the breakpoint alone it was lost in some."""
    text, params, span, n = MISPLACED[name]

    def runs():
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in range(30):
                m = bngsim.Model.from_antimony_string(text)
                for key, value in params.items():
                    m.set_param(key, value)
                sim = bngsim.Simulator(m, method="ssa")
                out.append(np.asarray(sim.run(t_span=span, n_points=n, seed=seed).species))
                held = list(sim._sim.held_triggers())
        return out, held

    a, held = runs()
    assert held == [0]
    assert all(species[-1, 1] == 100.0 for species in a)
    nothing_held()
    b, _ = runs()
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("name", ["three events", "a window between two rows", "delayed"])
def test_where_every_firing_refreshes_everything(name, nothing_held, monkeypatch):
    """BNGSIM_SSA_FULL_REFRESH takes the loop's older path, on which a look
    syncs the whole state and the sweep after a firing reads every trigger."""
    monkeypatch.setenv("BNGSIM_SSA_FULL_REFRESH", "1")
    text, want = HELD[name]
    a, a2, held = _run(text, (0.0, 10.0), 11)
    assert held == want
    nothing_held()
    b, b2, _ = _run(text, (0.0, 10.0), 11)
    assert np.array_equal(a, b)
    assert np.array_equal(a2, b2)


def test_few_firings_between_changes():
    """The windows are longer than a thousandth of the run. A plain threshold is
    read as far ahead as it lies, and they are passed on that; a threshold with
    arithmetic in it is read no further than the thousandth, so nothing is
    passed on it, and the list says so."""
    sparse = "species S = 50, N = 0; J1: => S; 3; J2: S => ; 0.05*S; "
    for event, want in (
        ("E: at (time >= 5): N = N + 100;", [0]),
        ("T = 2.5; E: at (time >= 2*T): N = N + 100;", []),
    ):
        species, _, held = _run(sparse + event, (0.0, 10.0), 11)
        assert held == want
        assert list(species[:, 1]) == [0] * 5 + [100] * 6


def test_the_core_alone_holds_nothing_it_was_not_told_of():
    """The engine never decides from the text that a trigger is of the form:
    with no list handed to it every trigger is looked at, and with one it
    holds the trigger."""
    m = bngsim.Model.from_antimony_string(HELD["at or after"][0])
    core = bngsim._bngsim_core.SsaSimulator(m._core)
    spec = bngsim._bngsim_core.TimeSpec()
    spec.t_start, spec.t_end, spec.n_points = 0.0, 10.0, 11
    core.set_breakpoints([5.0])
    untold = np.asarray(core.run(spec, 3).species_data)
    assert core.held_triggers() == []
    m.reset()
    core.set_piecewise_constant_triggers([0])
    told = np.asarray(core.run(spec, 3).species_data)
    assert core.held_triggers() == [0]
    assert np.array_equal(untold, told)


@pytest.mark.parametrize("condition", ["N >= 100", "N >= 11", "time() >= 4.2"])
@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_run_ended_by_stop_if(nothing_held, condition, method):
    """A condition asked after every firing ends the run on the same firing,
    whether it holds from a held trigger's event, early or late, or from the
    clock."""
    more = {"poplevel": 100} if method == "psa" else {}

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = bngsim.Model.from_antimony_string(HELD["three events"][0])
            sim = bngsim.Simulator(m, method=method, **more)
            r = sim.run(t_span=(0, 10), n_points=11, seed=2, stop_if=condition)
        return np.asarray(r.time), np.asarray(r.species), list(sim._sim.held_triggers())

    t, species, held = run()
    assert held == [0, 1, 2]
    assert t[-1] < 10.0
    nothing_held()
    t0, species0, held0 = run()
    assert held0 == []
    assert np.array_equal(t, t0)
    assert np.array_equal(species, species0)
