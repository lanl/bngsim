"""Held engine (``switches='held'``): what a row exactly on a switch's
crossing reads of the switch (contract D1, as revised for #2056).

The held engine holds a switch's branch between crossings and takes the new
one at the crossing, so a row on the crossing read the branch past it: SBML
test suite 00936, ``S1 := piecewise(sin(10 t), time <= 2, 1)``, gave S1 = 1 at
t = 2 where ``time <= 2`` still holds and S1 is sin(20). The same for ``time >
2`` at 2, for a clock crossing, for the first row on ``time > 0`` at 0, and for
a row right after an event that moves a crossing onto its instant (``T =
time``), with or without sensitivities. A row now reads the branch the
condition as written gives at that instant, as SBML defines it and the live
engine does; the run itself, and the state and columns a row reports, are
unchanged (D1 (a)).

Expected values are closed forms and the live engine's.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import OneSidedSensitivityWarning

RTOL, ATOL = 1e-10, 1e-12


def _run(text, switches, sample_times, params=None, t_span=None):
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
    if t_span is not None:
        return sim.run(t_span=t_span, n_points=len(sample_times), rtol=RTOL, atol=ATOL)
    return sim.run(sample_times=sample_times, rtol=RTOL, atol=ATOL)


def _both(text, sample_times, params=None):
    return {sw: _run(text, sw, sample_times, params) for sw in ("held", "live")}


def _assert_same(out, sens=False, atol=1e-12):
    held, live = out["held"], out["live"]
    np.testing.assert_allclose(held.species, live.species, rtol=1e-9, atol=atol)
    if live.n_expressions:
        np.testing.assert_allclose(held.expressions, live.expressions, rtol=1e-9, atol=atol)
    if sens:
        np.testing.assert_allclose(
            held.sensitivities, live.sensitivities, rtol=1e-7, atol=1e-9, equal_nan=True
        )


# ── A row on a switch's crossing ────────────────────────────────────────────


@pytest.mark.parametrize("op, at_2", [("<=", 3.0), ("<", 1.0), (">", 1.0), (">=", 3.0)])
@pytest.mark.parametrize("sens", [False, True], ids=["plain", "sens"])
def test_a_row_on_a_time_switch_reads_the_branch_it_has_there(op, at_2, sens):
    """``S1 := piecewise(3, time op 2, 1)`` with a row at 2: S1 is 3 where
    the comparison holds at 2 (``<=``, ``>=``) and 1 where it does not (``<``,
    ``>``). The held engine read the branch past the crossing, so ``<=`` and
    ``>`` had it wrong, also in a sensitivity run."""
    text = f"species S1, X; X = 0; T = 2\nS1 := piecewise(3, time {op} T, 1)\nJ0: -> X; S1\n"
    out = {
        sw: _run(text, sw, [0.0, 1.0, 2.0, 3.0], ["T"] if sens else None)
        for sw in ("held", "live")
    }
    assert out["held"].species[2, 0] == at_2
    _assert_same(out, sens)


def test_a_parameter_rule_read_at_a_row_on_its_crossing_reads_the_branch_it_has_there():
    """``kk := piecewise(3, time > T, 1)`` drives X' and is read at the row:
    kk(2) = 1, and X(3) = 2 + 3 = 5, the sensitivities as on the live engine."""
    text = "species X; X = 0; T = 2\nkk := piecewise(3, time > T, 1)\nJ0: -> X; kk\n"
    out = _both(text, [0.0, 1.0, 2.0, 3.0], ["T"])
    names = list(out["held"].expression_names)
    assert out["held"].expressions[2, names.index("kk")] == 1.0
    assert out["held"].species[3, 0] == pytest.approx(5.0, rel=1e-9)
    _assert_same(out, sens=True)


def test_sbml_00936_a_row_on_a_closing_window_reads_the_wave():
    """The suite's 00936 in Antimony: S1 = sin(10 t) for t <= 2, then 1; an
    event 2 after each fall of S1 below 0 adds 1 to S2. At t = 2, S1 = sin(20)
    on the suite's grid (126 points on [0, 5])."""
    text = (
        "species S1, S2; S2 = 0\n"
        "S1 := piecewise(sin(time*10), time <= 2, 1)\n"
        "E0: at 2 after (S1 < 0), fromTrigger=false: S2 = S2 + 1\n"
    )
    st = list(np.linspace(0.0, 5.0, 126))
    out = {sw: _run(text, sw, st, t_span=(0.0, 5.0)) for sw in ("held", "live")}
    assert out["held"].species[50, 0] == pytest.approx(math.sin(20.0), rel=1e-12)
    assert out["held"].species[-1, 1] == 3.0
    _assert_same(out)


def test_a_row_on_a_clock_switch_reads_the_branch_it_has_there():
    """The same on a clock: ``piecewise(3, C <= 2, 1)``, C' = 1 from 0."""
    text = "species S1, C; C = 0\nJ0: -> C; 1\nS1 := piecewise(3, C <= 2, 1)\n"
    out = _both(text, [0.0, 1.0, 2.0, 3.0])
    assert out["held"].species[2, 0] == 3.0
    _assert_same(out)


@pytest.mark.parametrize("op, at_0", [(">", 1.0), ("<=", 3.0)])
@pytest.mark.parametrize("sens", [False, True], ids=["plain", "sens"])
def test_the_first_row_reads_the_branch_a_switch_has_at_the_start(op, at_0, sens):
    """``piecewise(3, time op 0, 1)`` at t = 0: the run starts on the branch
    past 0, and the first row read it. T is on the start, and its column is
    the one for T increasing (the live engine's is 0)."""
    text = f"species S1, X; X = 0; T = 0\nS1 := piecewise(3, time {op} T, 1)\nJ0: -> X; S1\n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        out = {
            sw: _run(text, sw, [0.0, 1.0, 2.0], ["T"] if sens else None) for sw in ("held", "live")
        }
    assert out["held"].species[0, 0] == at_0
    _assert_same(out)
    if sens:
        later = -2.0 if op == ">" else 2.0
        assert out["held"].sensitivities[:, 1, 0].tolist() == [0.0, later, later]


def test_a_row_that_ends_a_run_on_a_crossing_reads_the_branch_it_has_there():
    """A run that ends on ``time > 2``'s crossing ends with the row before it."""
    text = "species S1, X; X = 0\nS1 := piecewise(3, time > 2, 1)\nJ0: -> X; S1\n"
    out = _both(text, [0.0, 1.0, 2.0])
    assert out["held"].species[-1, 0] == 1.0
    _assert_same(out)


def test_an_event_that_moves_a_switch_at_its_row_leaves_the_row_on_the_new_branch():
    """``at (time >= 2): T = 5`` moves ``time > T``'s crossing from 2, where a
    row is: the row reads the switch as the event left it, before 5."""
    text = (
        "species S1, X; X = 0; T = 2\n"
        "S1 := piecewise(3, time > T, 1)\n"
        "J0: -> X; S1\n"
        "E1: at (time >= 2): T = 5\n"
    )
    out = _both(text, [0.0, 2.0, 4.0, 6.0])
    assert list(out["held"].species[:, 0]) == [1.0, 1.0, 1.0, 3.0]
    _assert_same(out)


@pytest.mark.parametrize(
    "start, cond, event, at_2",
    [
        ("T = 5", "time > T", "at (time >= 2): T = time", 1.0),
        ("T = 0.5", "time <= T", "at (time >= 2): T = time", 3.0),
        ("T = 5", "time >= T", "at (time >= 2): T = time", 3.0),
        ("T = 2.5", "time > T", "at (time >= 2): T = 1", 3.0),
    ],
    ids=["> onto", "<= onto", ">= onto", "> past"],
)
@pytest.mark.parametrize("sens", [False, True], ids=["plain", "sens"])
def test_a_row_after_an_event_that_moves_a_crossing_onto_it_reads_the_condition_there(
    start, cond, event, at_2, sens
):
    """``at (time >= 2): T = time`` puts ``time > T``'s crossing on the row at
    2, where the comparison is false: the row reads 1, and the run takes 3
    after it. The held engine read the side after the new crossing."""
    text = (
        f"species S1, X; X = 0; {start}; k = 1\n"
        f"S1 := piecewise(3, {cond}, 1)\n"
        "J0: -> X; k*S1\n"
        f"E1: {event}\n"
    )
    out = {sw: _run(text, sw, [0.0, 2.0, 3.0], ["k"] if sens else None) for sw in ("held", "live")}
    assert out["held"].species[1, 0] == at_2
    _assert_same(out, sens)


def test_a_row_on_the_end_of_a_model_written_up_to_it_reads_its_last_piece():
    """BIOMD0000000527's shape: ``piecewise(k1, time <= 1.5)``, no otherwise,
    over (0, 1.5]. The last row reads the piece ``time <= 1.5`` gives at 1.5,
    k1, where the held engine read NaN, the side past the end."""
    text = "Z = 0; k1 = 2\nw := piecewise(k1, time <= 1.5)\nJ1: -> Z; w\n"
    out = {}
    for sw in ("held", "live"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = bngsim.Model.from_antimony_string(text)
            sim = bngsim.Simulator(model, method="ode", switches=sw)
            out[sw] = sim.run(t_span=(0.0, 1.5), n_points=4, rtol=RTOL, atol=ATOL)
    names = list(out["held"].expression_names)
    w = np.asarray(out["held"].expressions)[:, names.index("w")]
    assert list(w) == [2.0, 2.0, 2.0, 2.0]
    _assert_same(out)


# ── A switch that reads one read at a row on its crossing ───────────────────


_READERS = [
    ("max", "dose := piecewise(5, time <= 2, 0.5)\nS := max(dose, X)", "S", 2, 5.0),
    (
        "threshold",
        "thr := piecewise(5, time <= 2, 0.5)\non := piecewise(1, X > thr, 0)",
        "on",
        2,
        0.0,
    ),
    (
        "chain",
        "f1 := piecewise(1, X > 50, piecewise(2, time > 2, 0))\nf2 := piecewise(3, f1 > 1.5, 4)",
        "f2",
        2,
        4.0,
    ),
    ("first row", "dose := piecewise(0.5, time > 0, 5)\nS := max(dose, X)", "S", 0, 5.0),
]


@pytest.mark.parametrize(
    "rules, read, row, want, sens",
    [
        pytest.param(r, rd, row, w, sens, id=f"{'sens' if sens else 'plain'}-{name}")
        for name, r, rd, row, w in _READERS
        for sens in (False, True)
        # The live engine refuses the columns of these two for the tie at 2,
        # where the state switch turns with the time switch, on any grid.
        if not (sens and name in ("max", "threshold"))
    ],
)
def test_a_switch_that_reads_one_on_its_crossing_reads_it_as_the_row_does(
    rules, read, row, want, sens
):
    """``S := max(dose, X)`` beside ``dose := piecewise(5, time <= 2, 0.5)``:
    the row at 2 reads dose = 5, so S = 5. The state switch was read on the
    branch past the crossing, S = max(0.5, X) = 0.82, beside dose = 5. The
    integrated species agree with the live engine's to its own error there."""
    text = f"species X, Y; X = 1; Y = 0; k = 0.1\n{rules}\nJ0: X -> ; k*X\nJ1: -> Y; {read}\n"
    out = {
        sw: _run(text, sw, [0.0, 1.0, 2.0, 3.0], ["k"] if sens else None)
        for sw in ("held", "live")
    }
    names = list(out["held"].expression_names)
    assert out["held"].expressions[row, names.index(read)] == want
    _assert_same(out, sens, atol=1e-9)


def test_a_plan_kept_for_one_grid_is_not_read_on_another():
    """The plan works out what a row on a crossing reads only at the run's
    rows: a run on a grid with no row on the crossing, then one with a row
    there, reads it there."""
    text = "species S1, X; X = 0\nS1 := piecewise(3, time > 2, 1)\nJ0: -> X; S1\n"
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ode", switches="held")
    first = sim.run(sample_times=[0.0, 1.5, 3.0], rtol=RTOL, atol=ATOL)
    assert list(first.species[:, 0]) == [1.0, 1.0, 3.0]
    model.reset()
    second = sim.run(sample_times=[0.0, 2.0, 3.0], rtol=RTOL, atol=ATOL)
    assert list(second.species[:, 0]) == [1.0, 1.0, 3.0]


@pytest.mark.parametrize("grid", ["sample_times", "n_points"])
def test_a_row_on_an_equality_on_time_reads_its_own_value(grid):
    """``S := piecewise(3, time == 2, 1)`` with a row at 2: S is 3 there. The
    touch changes no branch, so the plan had no instant for the row to read it
    at, and the row read 1."""
    text = "species X, Y; X = 1; Y = 0; k = 0.1\nS := piecewise(3, time == 2, 1)\n"
    text += "J0: X -> ; k*X\nJ1: -> Y; S\n"
    span = (0.0, 3.0) if grid == "n_points" else None
    out = {sw: _run(text, sw, [0.0, 1.0, 2.0, 3.0], t_span=span) for sw in ("held", "live")}
    names = list(out["held"].expression_names)
    assert list(out["held"].expressions[:, names.index("S")]) == [1.0, 1.0, 3.0, 1.0]
    _assert_same(out)


@pytest.mark.parametrize(
    "rules, x0, flow, read, want",
    [
        pytest.param("on := piecewise(1, X > 1, 0)", 1, "-> X; k", "on", 0.0, id="rising"),
        pytest.param("S := floor(X*15)", 1, "X -> ; k*X", "S", 15.0, id="floor-falling"),
    ],
)
def test_a_state_switch_on_its_surface_at_the_first_row_reads_it_as_written(
    rules, x0, flow, read, want
):
    """``on := piecewise(1, X > 1, 0)`` with X(0) = 1 and X rising: the run
    takes on = 1 from the start (G9), but the first row reads ``X > 1`` false
    there, on = 0, as libRoadRunner does. ``floor(15*X)`` with X falling from 1
    is 15 at the first row, not 14."""
    text = f"species X, Y; X = {x0}; Y = 0; k = 0.1\n{rules}\nJ0: {flow}\nJ1: -> Y; {read}\n"
    out = _both(text, [0.0, 1.0, 2.0, 3.0])
    names = list(out["held"].expression_names)
    assert out["held"].expressions[0, names.index(read)] == want
    _assert_same(out)


def test_a_row_where_an_event_puts_the_state_on_a_surface_reads_it_as_written():
    """``at (time >= 2): X = 1`` beside ``on := piecewise(1, X > 1, 0)``, X
    rising: the row at 2 reads ``X > 1`` false, on = 0, as libRoadRunner does;
    the run takes on = 1 past 2."""
    text = "species X, Y; X = 0.5; Y = 0; k = 0.1\non := piecewise(1, X > 1, 0)\n"
    text += "J0: -> X; k\nJ1: -> Y; on\nE1: at (time >= 2): X = 1\n"
    out = _both(text, [0.0, 1.0, 2.0, 3.0])
    names = list(out["held"].expression_names)
    assert list(out["held"].expressions[:, names.index("on")]) == [0.0, 0.0, 0.0, 1.0]
    assert out["held"].species[3, 1] == pytest.approx(1.0, rel=1e-9)
    _assert_same(out)


def test_a_state_switch_that_reads_an_output_switch_turns_with_it_in_a_model_with_events():
    """``on := piecewise(1, X > thr, 0)`` beside ``thr := piecewise(0.5, time
    >= 2, 5)``, read only by outputs, in a model with an unrelated event: at 2
    ``thr`` falls to 0.5 below X = 0.82, so on = 1 from 2 on, and ``abs(X -
    d1)`` is never negative. The event batch at 2 settled the state switches
    only for a flip the right-hand side reads, so on stayed 0 and abs() was
    -0.62 until the event at 3.5."""
    text = (
        "species X, Y; X = 1; Y = 0; k = 0.1\nthr := piecewise(0.5, time >= 2, 5)\n"
        "on := piecewise(1, X > thr, 0)\nd1 := piecewise(0.2, time >= 2, 0.9)\n"
        "S := abs(X - d1)\nJ0: X -> ; k*X\nJ1: -> Y; 0.5\nE1: at (time > 3.5): Y = 0\n"
    )
    out = _both(text, [0.0, 1.0, 2.0, 3.0, 4.0])
    names = list(out["held"].expression_names)
    assert list(out["held"].expressions[:, names.index("on")]) == [0.0, 0.0, 1.0, 1.0, 1.0]
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    exact = np.abs(np.exp(-0.1 * t) - np.where(t >= 2, 0.2, 0.9))
    np.testing.assert_allclose(out["held"].expressions[:, names.index("S")], exact, atol=1e-9)
    _assert_same(out, atol=1e-9)


def test_a_plan_kept_for_a_grid_with_a_row_on_the_crossing_serves_one_without():
    """A plan worked out with a row on the crossing reads it only where a
    row is: a run on a grid without one, on the same plan, reports the
    branch past it at the rows it has."""
    text = "species S1, X; X = 0\nS1 := piecewise(3, time > 2, 1)\nJ0: -> X; S1\n"
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ode", switches="held")
    first = sim.run(sample_times=[0.0, 2.0, 3.0], rtol=RTOL, atol=ATOL)
    assert list(first.species[:, 0]) == [1.0, 1.0, 3.0]
    model.reset()
    second = sim.run(sample_times=[0.0, 1.5, 2.5, 3.0], rtol=RTOL, atol=ATOL)
    assert list(second.species[:, 0]) == [1.0, 1.0, 3.0, 3.0]


def test_the_rows_a_run_has_are_found_as_the_core_makes_them():
    """:class:`bngsim._held_engine._Rows` tells whether a run has a row at a
    time without making the rows: every row of ``TimeSpec::output_times``
    (``_grid``) is one, and the doubles beside each are not, unless rows
    themselves."""
    from bngsim._bngsim_core import TimeSpec
    from bngsim._held_engine import _Rows
    from bngsim._simulator import _grid

    rng = np.random.default_rng(2056)
    specs = [(0.0, 7.3, 74), (0.0, 1.0, 11), (-3.0, 2.5, 2), (1e-3, 1e5, 1001)]
    specs += [
        (float(a), float(a + w), int(n))
        for a, w, n in zip(
            rng.uniform(-10, 10, 40),
            rng.uniform(1e-3, 1e3, 40),
            rng.integers(2, 500, 40),
            strict=True,
        )
    ]
    for t0, t1, n in specs:
        for sample in (False, True):
            ts = TimeSpec()
            ts.t_start, ts.t_end, ts.n_points = t0, t1, n
            if sample:
                ts.sample_times = sorted(set(rng.uniform(t0, t1, n).tolist()) | {t0, t1})
            grid = _grid(ts)
            rows = _Rows(ts)
            on = set(grid.tolist())
            for t in grid.tolist():
                assert rows(t)
                for u in (math.nextafter(t, -math.inf), math.nextafter(t, math.inf)):
                    assert rows(u) == (u in on)
            assert not rows(t0 - 1.0) and not rows(t1 + 1.0)


# ── An event on a switch's crossing (#2388) ─────────────────────────────────
#
# An event that fires on a switch's crossing reads the switch as a row there
# reads it: SBML reads an event at the time it fires, where ``time > 2`` at 2
# is false. The held engine took the side past the crossing before it fired
# the instant's events (G7 step 2), so ``at (time >= 2): Y = Y + S`` beside
# ``S := piecewise(3, time > 2, 1)`` added 3 where 1 is owed, and the same for
# what else an event reads there: its priority, its delay, a switch that
# reads the switch, and its sensitivity jump. Each case runs with a row on
# the crossing and without one, and the held engine gives the same either
# way. The values owed are the closed forms; live and libRoadRunner 2.11.0
# give them with a row on the crossing.

_ROWS = {"row on 2": [0.0, 2.0, 4.0], "no row on 2": [0.0, 1.5, 4.0]}


def _y_end(text, sample_times, params=None):
    res = _run(text, "held", sample_times, params)
    return float(res.species["Y"][-1]), res


@pytest.mark.parametrize("rows", list(_ROWS))
@pytest.mark.parametrize(
    "trigger, op, owed",
    [
        ("time >= 2", ">", 1.0),
        ("time >= 2", "<=", 3.0),
        ("time >= 2", "==", 3.0),
        ("time >= 2", ">=", 3.0),
        ("time >= 2", "<", 1.0),
        ("time > 2", ">", 3.0),
        ("time > 2", "<=", 1.0),
        ("time > 2", "==", 1.0),
        ("time > 2", ">=", 3.0),
        ("time > 2", "<", 1.0),
    ],
)
def test_an_event_on_a_time_switch_reads_the_branch_it_has_there_2388(trigger, op, owed, rows):
    """``at (time >= 2): Y = Y + S`` beside ``S := piecewise(3, time op 2,
    1)`` adds what S is at 2: 1 for ``>``, 3 for ``<=`` and ``==``, where the
    switch is on another side at 2 than past it. ``at (time > 2)`` fires a
    double past 2 and adds the side past it, for every op."""
    text = f"species Y; Y = 0\nS := piecewise(3, time {op} 2, 1)\nE1: at ({trigger}): Y = Y + S\n"
    got, _ = _y_end(text, _ROWS[rows])
    assert got == owed
    out = _both(text, _ROWS[rows])
    _assert_same(out)


@pytest.mark.parametrize("rows", list(_ROWS))
@pytest.mark.parametrize(
    "switch, trigger, owed",
    [
        ("c > 2", "time >= 2", 1.0),
        ("c <= 2", "time >= 2", 3.0),
        ("time > 2", "c >= 2", 1.0),
        ("time <= 2", "c >= 2", 3.0),
    ],
)
def test_an_event_on_a_clock_crossing_reads_the_branch_it_has_there_2388(
    switch, trigger, owed, rows
):
    """The same where the switch or the trigger is on a clock, c' = 1 from 0,
    which reaches 2 at t = 2. Without a row on 2, the live engine and
    libRoadRunner locate c's crossing a rounding past 2 and read the side
    past it; the held engine places it on 2 and reads it there, as they do
    with the row."""
    text = (
        "species Y, c; Y = 0; c = 0\nJ0: -> c; 1\n"
        f"S := piecewise(3, {switch}, 1)\nE1: at ({trigger}): Y = Y + S\n"
    )
    got, _ = _y_end(text, _ROWS[rows])
    assert got == owed


_EVENT_READERS = {
    "priority": (
        "E1: at (time >= 2), priority=S: Y = Y + 1\nE2: at (time >= 2), priority=2: Y = Y*10\n",
        1.0,
    ),
    "delay": (
        "E1: at S after (time >= 2), fromTrigger=false: Y = Y + 1\n"
        "E2: at (time >= 3.5): Y = Y*10\n",
        10.0,
    ),
    "switch on the switch": ("T := piecewise(5, S > 2, 0)\nE1: at (time >= 2): Y = Y + T\n", 0.0),
    "rate law on the switch": (
        "species Z; Z = 1\nJ1: Z -> ; S*0.1*Z\nE1: at (time >= 2): Y = Y + S\n",
        1.0,
    ),
    "delayed fire on the crossing": (
        "E1: at 1 after (time >= 1), fromTrigger=false: Y = Y + S\n",
        1.0,
    ),
    "fire delayed by a parameter on the crossing": (
        "d = 1\nE1: at d after (time >= 1), fromTrigger=false: Y = Y + S\n",
        1.0,
    ),
}


@pytest.mark.parametrize("rows", list(_ROWS))
@pytest.mark.parametrize("reader", list(_EVENT_READERS))
def test_what_else_an_event_reads_on_a_crossing_reads_the_branch_it_has_there_2388(reader, rows):
    """With ``S := piecewise(3, time > 2, 1)``, S is 1 at 2 for all an event
    there reads. Its priority: E2 (priority 2) goes before E1 (priority S =
    1), and with values from the trigger time, E1's Y = 1 is applied last.
    Its delay: S = 1 puts E1 at 3, before E2 multiplies by 10 at 3.5. A
    switch on S (``S > 2``) is 0. A rate law that reads S does not change
    what the event reads. A fire a delay puts on the crossing reads S there
    when it executes (``fromTrigger=false``): the live engine and SBML read
    1, libRoadRunner 2.11.0 the side past it. So does one a delay written
    as an expression puts there."""
    events, owed = _EVENT_READERS[reader]
    text = "species Y; Y = 0\nS := piecewise(3, time > 2, 1)\n" + events
    got, _ = _y_end(text, _ROWS[rows])
    assert got == owed


@pytest.mark.parametrize("rows", list(_ROWS))
def test_the_jump_of_an_event_on_a_crossing_reads_the_branch_it_has_there_2388(rows):
    """``at (time >= 2): Y = Y + k*S``: Y = 1 and dY/dk = S(2) = 1, where the
    held engine gave 3 for both."""
    text = (
        "species Y; Y = 0; k = 1\nS := piecewise(3, time > 2, 1)\n"
        "E1: at (time >= 2): Y = Y + k*S\n"
    )
    got, res = _y_end(text, _ROWS[rows], ["k"])
    assert got == 1.0
    assert np.asarray(res.sensitivities)[-1, 0, 0] == pytest.approx(1.0, rel=1e-9)
    out = {sw: _run(text, sw, _ROWS[rows], ["k"]) for sw in ("held", "live")}
    _assert_same(out, sens=True)


@pytest.mark.parametrize("first_row", ["row at 0", "no row at 0"])
@pytest.mark.parametrize("op, owed", [(">", 1.0), ("<=", 3.0)])
@pytest.mark.parametrize("sens", [False, True], ids=["plain", "sens"])
def test_an_event_at_the_start_reads_the_branch_a_switch_has_there_2388(op, owed, sens, first_row):
    """``at (time >= 0), t0=false: Y = Y + k*S`` fires at the start, where
    ``time > 0`` is false and ``time <= 0`` true: S is 1 and 3 there. A run
    over (0, 2] with its rows at 1 and 2 only reads the same."""
    text = (
        f"species Y; Y = 0; k = 1\nS := piecewise(3, time {op} 0, 1)\n"
        "E1: at (time >= 0), t0=false: Y = Y + k*S\n"
    )

    def run(switches):
        model = bngsim.Model.from_antimony_string(text)
        params = ["k"] if sens else None
        sim = bngsim.Simulator(model, method="ode", switches=switches, sensitivity_params=params)
        if first_row == "row at 0":
            return sim.run(sample_times=[0.0, 1.0, 2.0], rtol=RTOL, atol=ATOL)
        return sim.run(t_span=(0.0, 2.0), sample_times=[1.0, 2.0], rtol=RTOL, atol=ATOL)

    out = {sw: run(sw) for sw in ("held", "live")}
    assert float(out["held"].species["Y"][-1]) == owed
    _assert_same(out, sens)


@pytest.mark.parametrize("rows", list(_ROWS))
@pytest.mark.parametrize("from_trigger", ["true", "false"])
def test_an_event_reads_a_clock_another_event_of_its_instant_set_on_its_crossing_2388(
    from_trigger, rows
):
    """E1 (priority 2) sets the clock c to 2 at t = 2, on ``c > 2``'s
    crossing, and E2 then reads S: ``c > 2`` is false there, so S = 1. The
    held engine read the side past the crossing it had just planned."""
    text = (
        "species Y, c; Y = 0; c = 0\nJ0: -> c; 1\nS := piecewise(3, c > 2, 1)\n"
        "E1: at (time >= 2), priority=2: c = 2\n"
        f"E2: at (time >= 2), priority=1, fromTrigger={from_trigger}: Y = Y + S\n"
    )
    got, _ = _y_end(text, _ROWS[rows])
    assert got == 1.0


@pytest.mark.parametrize(
    "rows",
    [[0.0, 1.0, 2.0, 3.0, 4.0, 4.5], [0.0, 0.7, 1.7, 2.7, 3.7, 4.5]],
    ids=["rows on the crossings", "rows between them"],
)
def test_a_periodic_dose_on_a_clock_reads_the_switch_at_each_crossing_2388(rows):
    """``at (c >= 1): c = 0, Y = Y + S`` beside ``S := piecewise(3, c > 1,
    1)`` on a clock c' = 1: c = 1 at each crossing, so S = 1 and Y rises by 1
    a period, wherever the rows are. The held engine added 3 a period. The
    live engine and libRoadRunner 2.11.0 find each crossing by root finding,
    a rounding past it or not: 1, 4, 5, 8 with rows on the crossings and 3,
    6, 9, 12 without."""
    text = (
        "species Y, c; Y = 0; c = 0\nJ0: -> c; 1\nS := piecewise(3, c > 1, 1)\n"
        "E1: at (c >= 1): c = 0, Y = Y + S\n"
    )
    res = _run(text, "held", rows)
    assert [float(v) for v in res.species["Y"]] == [float(int(t)) for t in rows]


# ── The clock written without its brackets ──────────────────────────────────


@pytest.mark.parametrize("clock", ["time()", "time"])
@pytest.mark.parametrize("op, at_24", [(">=", 1.0), (">", 0.0), ("<=", 1.0), ("<", 0.0)])
def test_a_row_on_a_switch_of_a_bare_time_reads_the_branch_it_has_there(
    tmp_path, clock, op, at_24
):
    """``if(time/24 op 1, 1, 0)`` in a ``.net`` file, with a row at 24. The
    engine reads a bare ``time`` as ``time()``, but the held engine took it for
    a name of the state's and looked for the crossing, so the row at 24 read
    whichever side the search had stopped on: 0 for ``>=``. The state past the
    crossing, and its column in the switch's time, are the closed forms."""
    path = tmp_path / "bare.net"
    path.write_text(
        "begin parameters\n    1 d 24\nend parameters\n"
        f"begin functions\n    1 F() if({clock}/d{op}1,1,0)\nend functions\n"
        "begin species\n    1 A() 0\nend species\n"
        "begin reactions\n    1 0 1 F\nend reactions\n"
    )
    for params in (None, ["d"]):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(path)),
            method="ode",
            switches="held",
            sensitivity_params=params,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OneSidedSensitivityWarning)
            res = sim.run(sample_times=[0.0, 24.0, 48.0], rtol=RTOL, atol=ATOL)
        assert res.expressions[1, 0] == at_24
        assert res.species[2, 0] == pytest.approx(24.0, rel=1e-9)
    assert res.sensitivities[2, 0, 0] == pytest.approx(-1.0 if ">" in op else 1.0, rel=1e-9)
