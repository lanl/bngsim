"""What exact SSA skips in a model with events, and what that leaves unchanged.

Three things are done once where they were done at every firing. A trigger that
reads only the clock is read as far ahead as its next threshold, where it was
read a thousandth of the run ahead at most. After a firing only the triggers
that read the state are read again. And a compiled rate goes straight from the
library to the selection.

The oracle is the longer way round, kept behind two switches:
``BNGSIM_SSA_FULL_EVENT_CHECKS=1`` reads every trigger before and after every
firing, and ``BNGSIM_SSA_NO_RATE_TABLE=1`` sets every rate from its reaction's
record. One seed must give the same run bit for bit. The runs write a row at
every firing, whose time carries the last digit of every rate and of every
event's time, and ``held_trigger_reads`` says whether anything was read ahead,
so that a comparison which never took the shorter way fails.
"""

from __future__ import annotations

import random
import shutil
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder, TimeSpec
from bngsim._simulator import Simulator

pytest.importorskip("antimony")

FULL = "BNGSIM_SSA_FULL_EVENT_CHECKS"
NO_TABLE = "BNGSIM_SSA_NO_RATE_TABLE"
_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc") or shutil.which("cl")

# Some 400 firings a unit of time.
BUSY = "species S = 100, N = 0; k = 200; J1: => S; k; J2: S => ; 2*S; "
# Some 6 firings a unit of time.
SPARSE = "species S = 10, N = 0; k = 3; J1: => S; k; J2: S => ; 0.3*S; "


@pytest.fixture(autouse=True)
def _plain_environment(monkeypatch):
    for flag in (FULL, NO_TABLE, "BNGSIM_SSA_FULL_REFRESH", "BNGSIM_SSA_NO_CODEGEN"):
        monkeypatch.delenv(flag, raising=False)


def _model(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_antimony_string(text)


def _run(text, seed=3, span=(0.0, 10.0), n=6, codegen=None, every=1, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(text)
        sim = bngsim.Simulator(model, method="ssa", codegen=codegen)
        if every:
            options["output_step_interval"] = every
        result = sim.run(t_span=span, n_points=n, seed=seed, **options)
    return np.asarray(result.time), np.asarray(result.species), sim._sim


def _long_way(monkeypatch, *flags):
    for flag in flags or (FULL, NO_TABLE):
        monkeypatch.setenv(flag, "1")


def _same(got, want):
    assert np.array_equal(got[0], want[0])
    assert np.array_equal(got[1], want[1])


# name: (the events, whether any trigger is read ahead)
EVENTS = {
    "clock": ("E: at (time >= 5): S = S + 50, N = N + 1;", True),
    "clock, strict": ("E: at (time > 5): S = S + 50, N = N + 1;", True),
    "clock, the threshold a parameter": ("T = 5.3; E: at (T <= time): S = S + 50;", True),
    "clock, a window": ("E: at (time > 3 && time < 3.0001): S = S + 50, N = N + 1;", True),
    "clock, three of them": (
        "E1: at (time >= 2): S = 0; E2: at (time >= 2.5): S = 200; E3: at (time > 9.99): N = 7;",
        True,
    ),
    "clock, at the start": ("E: at (time > 0): S = S + 50;", True),
    "state": ("E: at (S > 110): N = N + 1, S = S - 30;", False),
    "state, two of them": (
        "E1: at (S > 110): N = N + 1; E2: at (S < 12): N = N + 100, S = S + 5;",
        False,
    ),
    "clock beside state": (
        "E1: at (time >= 5): S = S + 50; E2: at (S > 110): N = N + 1, S = S - 30;",
        True,
    ),
    "state and clock in one trigger": ("E: at (time > 5 && S > 12): N = N + 1, S = S - 3;", False),
    "clock beside a trigger of both": (
        "E1: at (time >= 5): S = S + 50; E2: at (time > 6 && S > 12): N = N + 1, S = S - 3;",
        True,
    ),
    "clock beside a curve": (
        "f := sin(time); E1: at (time >= 5): S = S + 50; E2: at (f > 0.5): N = N + 1;",
        True,
    ),
    "clock, delayed": ("E: at 1.5 after (time >= 5): S = S + 50;", True),
    "clock, delayed by the state": ("E: at S/40 after (time >= 5): S = S + 50;", True),
    "state, delayed": ("E: at 0.2 after (S > 105): N = N + 1, S = S - 30;", False),
    "clock beside a state trigger that is delayed": (
        "E1: at (time >= 5): S = S + 50; E2: at 0.2 after (S > 105): N = N + 1, S = S - 30;",
        True,
    ),
    "clock, delayed, not persistent": (
        "E: at 2 after (time > 3 && time < 4), persistent=false: S = S + 50;",
        True,
    ),
    "state, delayed, not persistent": (
        "E: at 0.05 after (S > 105), persistent=false: N = N + 1, S = S - 30;",
        False,
    ),
    "values from the trigger's time": (
        "E: at 1 after (time >= 5), fromTrigger=true: S = 2*S;",
        True,
    ),
    "values from the execution's time": (
        "E: at 1 after (time >= 5), fromTrigger=false: S = 2*S;",
        True,
    ),
    "priorities": (
        "E1: at (time >= 5), priority=1: S = S + 50; E2: at (time >= 5), priority=2: S = 2*S;",
        True,
    ),
    "priorities, tied": (
        "E1: at (time >= 5), priority=1: S = S + 50; E2: at (time >= 5), priority=1: S = 2*S;",
        True,
    ),
    "a priority that reads the state": (
        "E1: at (time >= 5), priority=S: N = 1; E2: at (time >= 5), priority=100: N = 2;",
        True,
    ),
    "one event sets off another": (
        "E1: at (time >= 5): S = 500; E2: at (S > 400): N = N + 1, S = S - 450;",
        True,
    ),
    "a rate constant is changed": ("E: at (time >= 5): k = 3*k;", True),
}


@pytest.mark.parametrize("codegen", [None, False], ids=["compiled", "interpreted"])
@pytest.mark.parametrize("base", [BUSY, SPARSE], ids=["busy", "sparse"])
@pytest.mark.parametrize("name", list(EVENTS))
def test_the_run_is_the_one_that_skips_nothing(name, base, codegen, monkeypatch):
    events, ahead = EVENTS[name]
    got = [_run(base + events, seed, codegen=codegen) for seed in (3, 4)]
    for _, _, engine in got:
        assert (engine.held_trigger_reads() > 0) == ahead
    _long_way(monkeypatch)
    for run, seed in zip(got, (3, 4), strict=True):
        want = _run(base + events, seed, codegen=codegen)
        assert want[2].held_trigger_reads() == 0
        assert want[2].held_triggers() == []
        _same(run, want)


@pytest.mark.parametrize("flags", [(FULL,), (NO_TABLE,), ("BNGSIM_SSA_FULL_REFRESH",)])
@pytest.mark.parametrize("name", ["clock beside state", "clock, delayed", "state, delayed"])
def test_each_switch_alone(name, flags, monkeypatch):
    got = _run(BUSY + EVENTS[name][0])
    _long_way(monkeypatch, *flags)
    _same(got, _run(BUSY + EVENTS[name][0]))


def _network(rng, n_species, n_reactions):
    """Reactions of every kind the loop tells apart: mass action, which the
    table holds; a function, which the library or the interpreter takes; and a
    rate that changes sign, whose reaction then runs backward."""
    lines = [f"species X{i} = {rng.randint(5, 40)};" for i in range(n_species)] + [
        "species N = 0;"
    ]
    for r in range(n_reactions):
        a, b, c = (f"X{rng.randrange(n_species)}" for _ in range(3))
        k = round(rng.uniform(0.02, 0.4), 3)
        lines.append(
            rng.choice(
                [
                    f"J{r}: {a} => {b}; {k}*{a};",
                    f"J{r}: {a} + {b} => {c}; {k / 20:.5f}*{a}*{b};",
                    f"J{r}: => {a}; {10 * k:.4f};",
                    f"J{r}: {a} => ; {k}*{a}/(1 + {b}/10);",
                    f"J{r}: {a} => {b}; {k}*({a} - {b});",
                ]
            )
        )
    return " ".join(lines)


def _some_events(rng, n_species):
    out = []
    for i in range(rng.randint(1, 5)):
        x, y = (f"X{rng.randrange(n_species)}" for _ in range(2))
        t0 = round(rng.uniform(0.0, 4.0), 2)
        t1 = round(t0 + rng.choice([1e-3, 0.02, 1.0]), 4)
        trigger = rng.choice(
            [
                f"time >= {t0}",
                f"time > {t0}",
                f"time > {t0} && time < {t1}",
                f"{x} > {rng.randint(10, 50)}",
                f"time > {t0} && {x} > {rng.randint(5, 30)}",
                f"{x} < {y}",
            ]
        )
        delay = rng.choice(["", "", f"{rng.choice([0.01, 0.4, 2.0])} after "])
        options = rng.choice(["", ", persistent=false", f", priority={rng.randint(1, 3)}"])
        out.append(
            f"E{i}: at {delay}({trigger}){options}: "
            f"{x} = {x} + {rng.randint(1, 20)}, N = N + {10**i};"
        )
    return " ".join(out)


@pytest.mark.parametrize("n_reactions", [9, 90], ids=["scanned", "summed in a tree"])
def test_random_models(n_reactions, monkeypatch):
    """Up to 64 reactions the loop scans its rates in order, above it sums them
    in a tree, whose rounding depends on the order the rates are set in."""
    rng = random.Random(n_reactions)
    texts = [_network(rng, 8, n_reactions) + _some_events(rng, 8) for _ in range(12)]
    options = {"span": (0.0, 5.0), "max_sim_steps": 4000}
    got = [_run(text, seed, **options) for seed, text in enumerate(texts)]
    assert sum(engine.held_trigger_reads() > 0 for _, _, engine in got) >= 5
    _long_way(monkeypatch)
    for seed, (run, text) in enumerate(zip(got, texts, strict=True)):
        _same(run, _run(text, seed, **options))


@pytest.mark.parametrize("n_reactions", [40, 65], ids=["scanned", "summed in a tree"])
def test_the_table_and_the_library_take_turns(n_reactions, monkeypatch):
    """Mass-action rates, which the table holds, among rates that read a
    function, which the library computes; some of either turn negative. Both
    kinds are in most firings' lists, in any order."""
    rng = random.Random(7)
    b = ModelBuilder()
    for name, value in {"k1": 0.05, "k2": 0.004, "v": 6.0, "K": 25.0, "back": -0.01}.items():
        b.add_parameter(name, value)
    s = [b.add_species(f"X{i}", float(rng.randint(5, 60))) for i in range(6)]
    b.add_observable("O", [(s[0], 1.0), (s[2], 2.0)])
    b.add_observable("P", [(s[1], 1.0)])
    b.add_function("sat", "v*O/(K+O)")
    b.add_function("inh", "k1/(1+O/K)")
    b.add_function("signed", "(O-P)/K")
    for r in range(n_reactions):
        left, right = rng.sample(s, rng.choice([1, 1, 2])), rng.sample(s, 1)
        kind, rate = rng.choice(
            [
                ("elementary", "k1" if len(left) == 1 else "k2"),
                ("elementary", "back" if r % 9 == 0 else "k2"),
                ("functional", "inh"),
            ]
        )
        if r in (3, 5):
            left, kind, rate = [], "functional", ("sat" if r == 3 else "signed")
        b.add_reaction(left, right, kind, rate)
    b.add_event("clock", "time() >= 1.5", [(s[0], "X0 + 25")])
    b.add_event("count", "X1 > 60", [(s[1], "X1 - 40")])
    model = bngsim.Model(_core=b.build())

    def run():
        out, reversed_ = [], 0
        for seed in range(6):
            model.reset()
            sim = bngsim.Simulator(model, method="ssa")
            r = sim.run(
                t_span=(0, 3), n_points=4, seed=seed, output_step_interval=1, max_sim_steps=5000
            )
            assert r.ssa_diagnostics["propensity_backend"] == ("cc" if _CC else "interpreted")
            reversed_ += r.ssa_diagnostics["n_reverse_fires"]
            out.append((np.asarray(r.time), np.asarray(r.species)))
        return out, sim._sim.rate_table_size(), reversed_

    got, held, reversed_ = run()
    assert 0 < held < n_reactions
    assert reversed_ > 0
    _long_way(monkeypatch)
    want, held, _ = run()
    assert held == 0
    for a, b_ in zip(got, want, strict=True):
        _same(a, b_)


def test_a_reading_goes_as_far_as_the_next_threshold():
    """A run of 10 that fires some 4,000 times is read ahead a few times for
    each threshold, and not some thousand times."""
    _, _, engine = _run(BUSY + EVENTS["clock, three of them"][0], every=0)
    assert engine.held_triggers() == [0, 1, 2]
    assert 0 < engine.held_trigger_reads() < 30


def test_a_run_of_few_firings_reads_ahead_at_once():
    """Between two firings a window longer than a thousandth of the run is
    looked at in steps of that; one reading ahead stands for them."""
    _, _, engine = _run(SPARSE + EVENTS["clock"][0], every=0)
    assert engine.held_triggers() == [0]
    assert 0 < engine.held_trigger_reads() < 20


# A threshold whose arithmetic cancels is placed far from where the engine reads
# it: here a - b + 5 is 5 to the engine, and 0 or 16 where the sum is taken in
# another order.
CANCELS = "a = 1e17; b = 1e17; E: at (time >= (a - b) + 5 && time < (a - b) + 5.5): N = N + 1;"


def test_a_window_placed_elsewhere_is_still_found(monkeypatch):
    """Read half way to the end and at the end the trigger is false: a reading
    ahead that went that far would lose the event. Such a trigger is read no
    further ahead than a thousandth of the run."""
    got = _run(BUSY + CANCELS, span=(0.0, 13.0))
    assert got[1][-1, 1] == 1.0
    assert got[2].held_trigger_reads() > 100
    _long_way(monkeypatch)
    _same(got, _run(BUSY + CANCELS, span=(0.0, 13.0)))


# The events, and those of them whose thresholds are plain numbers or parameters.
PLACED = {
    "a number": ("E: at (time >= 5): N = 1;", [0], [5.0]),
    "a parameter": ("T = 4.5; E: at (T < time): N = 1;", [0], [4.5]),
    "a parameter set from another": ("T0 = 2; T = 2*T0; E: at (time > T): N = 1;", [0], [4.0]),
    "a window": ("T = 3; E: at (time > T && time < 3.5): N = 1;", [0], [3.0, 3.5]),
    "arithmetic": ("T = 3; E: at (time > 2*T): N = 1;", [], []),
    "arithmetic on the clock": ("E: at (time - 2 > 3): N = 1;", [], []),
    "arithmetic in one half": ("T = 3; E: at (time > 1 && time < 2*T): N = 1;", [], []),
    "a rule": ("T0 = 2; T := 2*T0; E: at (time > T): N = 1;", [], []),
    "a step function": ("f := piecewise(1, time > 5, 0); E: at (f > 0.5): N = 1;", [], []),
    "one of two": ("E1: at (time >= 5): N = 1; E2: at (time - 1 > 5): N = 2;", [0], [5.0]),
}


@pytest.mark.parametrize("name", list(PLACED))
def test_which_thresholds_are_taken_as_they_stand(name):
    text, events, thresholds = PLACED[name]
    model = _model(BUSY + text)
    conditions = model.time_discontinuity_conditions()
    Simulator._ssa_piecewise_constant_triggers(model, 0.0, 10.0, conditions)
    got_events, got_thresholds = Simulator._ssa_placed_triggers(model, conditions)
    assert got_events == events
    assert sorted(got_thresholds) == thresholds


def test_a_trigger_that_reads_the_clock_through_a_function_is_not_taken_as_placed(monkeypatch):
    """Its own text names a plain threshold, but the function it also reads has
    another, which nobody said is a stop."""
    text = BUSY + (
        "f := piecewise(1, time > 7, 0); "
        "E: at (time > 2 && f > 0.5): N = N + 1; E2: at (time > 1): N = N + 10;"
    )
    got = _run(text)
    assert got[1][-1, 1] == 11.0
    assert got[2].held_triggers() == [0, 1]
    assert got[2].held_trigger_reads() > 100  # no further than a thousandth
    _long_way(monkeypatch)
    _same(got, _run(text))


def test_a_threshold_set_between_two_runs(monkeypatch):
    def both():
        out = []
        model = _model(BUSY + "T = 5; E: at (time >= T): N = N + 1;")
        sim = bngsim.Simulator(model, method="ssa")
        for threshold in (5.0, 8.25):
            model.reset()
            model.set_param("T", threshold)
            r = sim.run(t_span=(0, 10), n_points=3, seed=3, output_step_interval=1)
            out.append((np.asarray(r.time), np.asarray(r.species)))
            at = out[-1][0][np.flatnonzero(out[-1][1][:, 1])[0]]
            assert threshold <= at < threshold + 0.1
        return out

    got = both()
    _long_way(monkeypatch)
    for a, b in zip(got, both(), strict=True):
        _same(a, b)


@pytest.mark.parametrize("window", [(2.0003, 9.0), (2.004, 9.0), (6.0, 6.02)])
def test_a_threshold_a_stop_callback_moves(window, monkeypatch):
    """The callback sets the thresholds at the row at t = 2, where the trigger
    had been read ahead against the old ones. The event fires at the new ones,
    also where they enclose a window that no stop marks any more."""

    def run(seed):
        model = _model(BUSY + "A = 8; B = 9; E: at (time >= A && time < B): N = N + 1;")
        sim = bngsim.Simulator(model, method="ssa")
        # Hands the engine its stops, as a run does.
        Simulator._apply_ssa_breakpoints([sim._sim], model, 0.0, 10.0)

        def stop(row, t, species, observables, at_root):
            if row == 200:
                assert t == 2.0
                model._core.set_param("A", window[0])
                model._core.set_param("B", window[1])
            return False

        times = TimeSpec()
        times.t_start, times.t_end, times.n_points = 0.0, 10.0, 1001
        result = sim._sim.run(times, seed, 0.0, stop, [0, 1])
        return np.asarray(result.species_data).reshape(1001, -1), sim._sim

    got = [run(seed) for seed in range(12)]
    for species, engine in got:
        assert engine.held_trigger_reads() > 0
        assert species[-1, 1] == 1.0
        # The firing drawn before the row was asked is still the next one.
        assert 0 <= np.flatnonzero(species[:, 1])[0] / 100 - window[0] < 0.02
    _long_way(monkeypatch)
    for seed, (species, _) in enumerate(got):
        assert np.array_equal(species, run(seed)[0])


@pytest.mark.parametrize("named", [False, True], ids=["numbers", "parameters"])
def test_a_stop_condition_leaves_the_reading_ahead(named, monkeypatch):
    """A condition is asked at every row, here five between two firings, and
    sets nothing: the triggers are not read again for it."""
    times = [i / 40 + 0.0125 for i in range(40)]
    text = BUSY.replace("k = 200", "k = 20000") + "".join(
        f"T{i} = {t!r}; E{i}: at (time >= {f'T{i}' if named else t}): N = N + 1;"
        for i, t in enumerate(times)
    )

    def run(stop):
        model = _model(text)
        sim = bngsim.Simulator(model, method="ssa")
        if stop:
            sim.add_stop_condition("S > 1e9")
        result = sim.run(t_span=(0.0, 1.0), n_points=200001, seed=3)
        reads = sim._sim.held_trigger_reads()
        return np.asarray(result.time), np.asarray(result.species), reads

    with_stop, without = run(True), run(False)
    _same(with_stop, without)
    assert with_stop[1][-1, 1] == 40.0
    # A look or three for each thousandth of the run and each threshold. Read
    # again after every row, the triggers are looked at some 8,000 times.
    assert 0 < with_stop[2] < 5000
    _long_way(monkeypatch)
    _same(with_stop, run(True))


@pytest.mark.parametrize("moving", ["", " && sin(time) < 2"], ids=["read ahead", "at each firing"])
def test_a_threshold_set_between_two_firings(moving, monkeypatch):
    """The callback, asked at the first of several rows between two firings,
    sets a threshold the clock has passed: the next firing finds the event."""

    def run(seed):
        model = _model(BUSY + f"A = 8; E: at (time >= A{moving}): N = N + 1;")
        sim = bngsim.Simulator(model, method="ssa")
        Simulator._apply_ssa_breakpoints([sim._sim], model, 0.0, 10.0)

        def stop(row, t, species, observables, at_root):
            if row == 4000:
                model._core.set_param("A", 1.0)
            return False

        times = TimeSpec()
        times.t_start, times.t_end, times.n_points = 0.0, 10.0, 20001
        result = sim._sim.run(times, seed, 0.0, stop, [0, 1])
        return np.asarray(result.species_data).reshape(20001, -1)

    got = [run(seed) for seed in range(6)]
    for species in got:
        assert species[-1, 1] == 1.0
        assert 0 <= np.flatnonzero(species[:, 1])[0] - 4000 < 60
    _long_way(monkeypatch)
    for seed, species in enumerate(got):
        assert np.array_equal(species, run(seed))


def test_a_schedule_of_many_doses(monkeypatch):
    """Five hundred thresholds, one or two firings between two of them."""
    doses = " ".join(f"E{i}: at (time >= {(i + 1) / 50!r}): N = N + 1;" for i in range(500))
    text = SPARSE.replace("k = 3", "k = 30") + doses
    got = _run(text, span=(0.0, 10.5))
    assert got[1][-1, 1] == 500.0
    _long_way(monkeypatch)
    _same(got, _run(text, span=(0.0, 10.5)))


def test_far_from_the_origin(monkeypatch):
    """The run keeps its own clock there, and the thresholds are moved onto it."""
    start = float(2**21)
    text = BUSY + (
        f"T = {start + 7.5!r}; E1: at (time > {start + 5!r}): N = N + 1; E2: at (time >= T): "
        "N = N + 10;"
    )
    got = _run(text, span=(start, start + 10.0))
    assert got[1][-1, 1] == 11.0
    assert 0 < got[2].held_trigger_reads() < 30
    _long_way(monkeypatch)
    _same(got, _run(text, span=(start, start + 10.0)))


@pytest.mark.parametrize("option", ["psa", "statistics", "legs", "replicates"])
def test_other_ways_to_run(option, monkeypatch):
    """Those that compute more with a rate than its value, and those that
    start from another run's end or run many at once."""
    text = BUSY + EVENTS["clock beside a state trigger that is delayed"][0]

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = _model(text)
            if option == "psa":
                sim = bngsim.Simulator(model, method="psa", poplevel=30)
                rows = [sim.run(t_span=(0, 10), n_points=101, seed=3)]
            elif option == "statistics":
                sim = bngsim.Simulator(model, method="ssa", reaction_stats=True)
                rows = [sim.run(t_span=(0, 10), n_points=101, seed=3)]
            elif option == "legs":
                sim = bngsim.Simulator(model, method="ssa")
                rows = [sim.run(t_span=(0, 4.9), n_points=11, seed=3)]
                rows += [sim.run_until(t, n_points=11, seed=3) for t in (5.1, 5.15, 10.0)]
            else:
                sim = bngsim.Simulator(model, method="ssa")
                rows = [sim.run_replicates(5, t_span=(0, 10), n_points=101, seed=3, squeeze=True)]
        return [np.asarray(r.species) for r in rows]

    got = run()
    _long_way(monkeypatch)
    for a, b in zip(got, run(), strict=True):
        assert np.array_equal(a, b)
