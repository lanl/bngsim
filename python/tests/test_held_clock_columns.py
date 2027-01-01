"""Columns on a counter clock's switches, on the held engine (issue #2054).

Phase 3.7 of #1781, its second part. A counter clock follows
``T(t) = T(t_start) + k·(t - t_start)`` from where a run starts, so a crossing
on it is at ``t* = t_start + (c - T(t_start))/k`` (contract D7), and moves with
every column that moves ``c``, ``k`` or the clock's start. The schedule's
``∂t*/∂p`` holds the start fixed; the run adds ``∂t*/∂T(t_start)`` times the
clock's row of the columns it starts with, which the plan reads and the run
checks before it steps. A column that moves the edge of a power singular there
is carried across it in a frame, ``V = S + c·f``, as the previous engine carries it.
What is checked here:

* a step on a clock: the columns of its threshold, its height, the clock's
  rate and the clock's start (through ``T0`` and through the clock's own
  initial-value column) in closed form, a row on the crossing included, and
  the clock's own rows;
* a run continued with its columns carried, from before the crossing, from
  the crossing itself and from after it, is the run from the start;
* the columns at values the model has not had, one round trip at a time: a
  parameter set and set back, a reset, the clock set between runs and saved
  as the start, each against the closed form and the previous engine on one
  Simulator, so a plan kept from one run is never read where the clock starts
  elsewhere; ``rerun()``; a plan whose start rows are not the run's is a bug
  the run names;
* a pulse whose right-hand side is infinite at its start, ``s^(a-1)``, or at
  its end, ``(1 - s)^(a-1)``, on the time and on a clock: every column
  against its exact value, and the rows at the edges against the previous engine;
* a window closing as a power written as a number, ``(1 - s)^0.2``, at an end
  that rounds short of the edge, on the time and on a clock, alone and with a
  step of its own on the same double: the columns against central
  differences; and at an end that rounds past the edge, where the branch the
  model leaves is NaN, the run refused by name;
* a year selection that chooses a pulse's onset (SIR_v4's shape), each column
  alone and all four together, in closed form; and where the integrated day
  counter comes to an onset a double short of it, where the pulse is NaN, the
  run moves it onto the onset and gives the closed form, plain and with
  columns, a run that ends on the onset included, and after an event has
  written the counter or something beside it, but not where the plan's
  value is further off than one instant, nor where the side just set is
  defined at the counter as integrated;
* where the held copy reads a switch whose threshold is a parameter as a
  branch slot, the law is a plain window on each of the slot's sides, and the
  column moving its edge has a frame the previous engine has no case for: it
  refuses it, held gives it, against central differences on rows away from
  every crossing; and a step on a closing edge, which the previous engine refuses for its
  nudged probes, against the exact;
* two windows closing on one instant as singular powers, each with parameters
  of its own: a column in either's frame is refused, since no one frame takes
  both powers out of it; the columns of parameters that move neither edge are
  given, and so are the first window's where the second opens on its close as
  a regular power, against central differences;
* a law over nine branch slots (m15's ``U()·Lambda()·P()``) builds, which
  it did not, and gives its columns in closed form;
* refused as on the previous engine: a column that moves an edge with no case for it, and a
  restart too close before such an edge.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _bngsim_core as _core
from bngsim import _held_engine
from bngsim._held import held_model
from bngsim._held_plan import Planner

# The suite imports test modules by path (--import-mode=importlib), so their
# directory is not on sys.path for the sibling modules this one reuses.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_comoving_closing_edge as closing  # noqa: E402
import test_power_edge_without_a_case as no_case  # noqa: E402
import test_sens_comoving_onset as onset  # noqa: E402
from test_held_clock_switches import _load, _net, _set, _sim  # noqa: E402

TIGHT = {"rtol": 1e-10, "atol": 1e-12}
NAMES = ["c", "k1", "k_clock", "T0"]
STEP = "if(Tobs>c,k1,0)"
ROWS = {"t_span": (0.0, 8.0), "n_points": 33}


def _closed(t, *, t_s=0.0, T_s=0.5, c=10.0, k=2.0, k1=3.0, reads_T0=True) -> dict:
    """Z's columns under ``f = if(Tobs > c, k1, 0)`` from a clock at ``T_s`` at
    ``t_s`` whose own columns start at 0, but for ``T0``'s where the start reads
    it (``reads_T0``) and the clock's own initial-value column (``ic``). A row
    on the crossing reports the side after it."""
    t = np.asarray(t, dtype=float)
    on = t_s + (c - T_s) / k
    after = t >= on
    return {
        "c": np.where(after, -k1 / k, 0.0),
        "k1": np.maximum(t - on, 0.0),
        "k_clock": np.where(after, k1 * (c - T_s) / k**2, 0.0),
        "T0": np.where(after, k1 / k, 0.0) if reads_T0 else np.zeros_like(t),
        "ic": np.where(after, k1 / k, 0.0),
    }


def _away(t, *, t_s=0.0, T_s=0.5, c=10.0, k=2.0, **_kw) -> np.ndarray:
    """The rows off the crossing. The previous engine reports a row on a crossing
    as the side before it, held as the side after it (contract D1 (a))."""
    return np.abs(np.asarray(t, dtype=float) - (t_s + (c - T_s) / k)) > 1e-9


def _like_today(held, live, **kw) -> None:
    """The previous engine's columns are held's to its own tolerance, off the crossing."""
    away = _away(held.time, **kw)
    for name, got in _z_columns(live).items():
        np.testing.assert_allclose(
            got[away], _z_columns(held)[name][away], rtol=0, atol=1e-9, err_msg=name
        )


def _z_columns(res) -> dict:
    s = np.asarray(res.sensitivities)
    out = {name: s[:, 1, j] for j, name in enumerate(NAMES)}
    if res.sensitivities_ic is not None and np.asarray(res.sensitivities_ic).size:
        out["ic"] = np.asarray(res.sensitivities_ic)[:, 1, 0]
    return out


def _assert_closed(res, **kw) -> None:
    want = _closed(res.time, **kw)
    for name, got in _z_columns(res).items():
        np.testing.assert_allclose(got, want[name], rtol=0, atol=1e-11, err_msg=name)


def _columns_sim(model, switches="held"):
    return _sim(model, switches, sensitivity_params=NAMES, sensitivity_ic=["T()"])


# ── A step on a clock, in closed form ──────────────────────────────────────


def test_a_step_on_a_clock_gives_its_columns_in_closed_form(tmp_path):
    """T = 0.5 + 2t crosses c = 10 at t = 4.75, a row. Z's column in c is
    -k1/k past it, in k_clock k1·(c - T0)/k², in T0 and in T's own initial
    value k1/k; the clock's rows are those of 0.5 + 2t. The previous engine gives
    the same to its own tolerance off the crossing, whose row it reports as
    the side before it."""
    runs = {
        sw: _columns_sim(_load(tmp_path, _net(STEP), sw), sw).run(**ROWS, **TIGHT)
        for sw in ("held", "live")
    }
    held = runs["held"]
    t = np.asarray(held.time)
    assert 4.75 in t
    _assert_closed(held)
    clock = np.asarray(held.sensitivities)[:, 0, :]
    np.testing.assert_allclose(
        clock[:, [0, 1, 3]], np.tile([0.0, 0.0, 1.0], (len(t), 1)), rtol=0, atol=1e-13
    )
    np.testing.assert_allclose(clock[:, 2], t, rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(held.sensitivities_ic)[:, 0, 0], 1.0, rtol=0, atol=1e-13)
    _like_today(held, runs["live"])


@pytest.mark.parametrize("split", [2.0, 4.75, 6.0], ids=["before", "on", "after"])
def test_a_run_continued_with_its_columns_carried_is_the_run_from_the_start(tmp_path, split):
    """A run to ``split`` and one on from there with its columns carried:
    the second starts from the clock's row of the first's columns, so its
    crossing moves with k_clock as the run from 0 does, and it is that run's
    closed form."""
    model = _load(tmp_path, _net(STEP))
    sim = _sim(model, sensitivity_params=NAMES)
    sim.run(t_span=(0.0, split), n_points=5, **TIGHT)
    res = sim.run(t_span=(split, 8.0), n_points=13, carry_sensitivities=True, **TIGHT)
    want = _closed(res.time)
    for name, got in _z_columns(res).items():
        np.testing.assert_allclose(got, want[name], rtol=0, atol=1e-11, err_msg=name)
    np.testing.assert_allclose(
        np.asarray(res.sensitivities)[:, 0, 2], np.asarray(res.time), rtol=0, atol=1e-13
    )


# ── Round trips with columns ───────────────────────────────────────────────


def _both(tmp_path, steps) -> tuple[list, list]:
    """Each of ``steps`` on a held Simulator with columns and on the previous engine's, each
    on a model of its own: a step is called with the model and the Simulator
    and returns a result, or None."""
    out: dict[str, list] = {}
    for switches in ("held", "live"):
        model = _load(tmp_path, _net(STEP), switches)
        sim = _columns_sim(model, switches)
        out[switches] = [r for step in steps if (r := step(model, sim)) is not None]
    return out["held"], out["live"]


def _agree(held, live, closed_kw) -> None:
    """Each held run is its closed form, and the previous engine's is held's off the
    crossing."""
    assert len(held) == len(live) == len(closed_kw)
    for h, x, kw in zip(held, live, closed_kw, strict=True):
        _assert_closed(h, **kw)
        _like_today(h, x, **kw)


def test_a_parameter_set_and_set_back_with_columns(tmp_path):
    """c to 7.3 and k_clock to 1.7, values the model has not had, and back."""

    def run_at(c, k):
        def step(model, sim):
            _set(model, c=c, k_clock=k)
            return sim.run(**ROWS, start="initial", **TIGHT)

        return step

    held, live = _both(tmp_path, [run_at(7.3, 1.7), run_at(10.0, 2.0)])
    _agree(held, live, [{"c": 7.3, "k": 1.7}, {}])


def test_a_reset_with_columns(tmp_path):
    def run(model, sim):
        return sim.run(**ROWS, **TIGHT)

    def reset(model, sim):
        model.reset()

    held, live = _both(tmp_path, [run, reset, run])
    _agree(held, live, [{}, {}])
    first, again = (np.asarray(h.sensitivities).tobytes() for h in held)
    assert first == again


def test_the_clock_set_between_runs_moves_the_crossing_and_drops_T0(tmp_path):
    """A run from T0, then the clock set to 2.7, then the clock saved where
    it starts: the clock no longer starts at T0, so T0's column is 0, and the
    crossing's τ in k_clock reads the start the run has. One Simulator: the
    plan of the first run is not read for the others, though the third starts
    from the same state as the first."""

    def first(model, sim):
        return sim.run(**ROWS, **TIGHT)

    def set_clock(model, sim):
        model.reset()
        model.set_concentration("T()", 2.7)
        return sim.run(**ROWS, **TIGHT)

    def saved(model, sim):
        model.reset()
        model.set_concentration("T()", 0.5)
        model.save_concentrations()
        return sim.run(**ROWS, **TIGHT)

    held, live = _both(tmp_path, [first, set_clock, saved])
    _agree(held, live, [{}, {"T_s": 2.7, "reads_T0": False}, {"reads_T0": False}])


def _bytes_of(res, name) -> bytes:
    return np.asarray(getattr(res, name)).tobytes()


def test_rerun_gives_the_columns_again(tmp_path):
    model = _load(tmp_path, _net(STEP))
    sim = _columns_sim(model)
    _set(model, c=8.1, k_clock=1.7)
    first = sim.run(**ROWS, start="initial", **TIGHT)
    _set(model, c=10.0, k_clock=2.0)
    again = first.rerun()
    assert again.record["run"]["switches"] == "held"
    for name in ("sensitivities", "sensitivities_ic"):
        assert _bytes_of(again, name) == _bytes_of(first, name)
    _assert_closed(first, c=8.1, k=1.7)


def test_a_plan_whose_start_rows_are_not_the_runs_is_a_bug_the_run_names(tmp_path, monkeypatch):
    """The plan's τ on a clock crossing read the clock's start rows; the run
    checks them against the rows it seeds before it steps."""
    original = _held_engine.HeldEngine._start_columns

    def wrong(self, columns, ic, carry):
        rows = original(self, columns, ic, carry)
        return {i: tuple(v + 1.0 for v in row) for i, row in rows.items()}

    monkeypatch.setattr(_held_engine.HeldEngine, "_start_columns", wrong)
    model = _load(tmp_path, _net(STEP))
    with pytest.raises(Exception, match="this is a bug in bngsim"):
        _columns_sim(model).run(**ROWS, **TIGHT)


def test_a_carry_with_other_columns_is_refused_as_today(tmp_path):
    for switches in ("held", "live"):
        model = _load(tmp_path, _net(STEP), switches)
        _sim(model, switches, sensitivity_params=NAMES).run(t_span=(0.0, 2.0), n_points=3, **TIGHT)
        sim = _sim(model, switches, sensitivity_params=["k1", "c"])
        with pytest.raises(bngsim.SimulationError, match="no matching forward-sensitivity seed"):
            sim.run(t_span=(2.0, 8.0), n_points=3, carry_sensitivities=True, **TIGHT)


# ── Pulses whose right-hand side is infinite at an edge ───────────────────


@pytest.mark.parametrize("a", [1.1, 1.5])
@pytest.mark.parametrize("clock", ["time", "counter"])
def test_an_opening_power_gives_every_column_in_closed_form(tmp_path, clock, a):
    """``k1·s^(a-1)·(1 - s)`` from ``on``: every column, the onset's in its
    frame, against the closed form (test_sens_comoving_onset's)."""
    path = tmp_path / "pulse.net"
    template = onset.TIME_NET if clock == "time" else onset.COUNTER_NET
    path.write_text(template.format(onset=">=", a=a, height=""))
    model = bngsim.Model.from_net(str(path))
    sim = _sim(model, sensitivity_params=list(onset.PARAMS))
    res = sim.run(t_span=(0.0, 40.0), n_points=41, rtol=1e-8, atol=1e-10)
    errors = onset._worst(model, res, onset.closed_form(a, False, np.asarray(res.time)))
    assert max(errors.values()) < 1e-5, errors


@pytest.mark.parametrize("param", ["on", "D"])
@pytest.mark.parametrize("shape", ["closing", "both"])
def test_a_closing_power_gives_its_columns_exactly(tmp_path, shape, param):
    """``(1 - s)^(a-1)`` at a = 1.1 on the counter clock: the columns that move
    the close, in its frame, against the exact (test_comoving_closing_edge's),
    the rows 0.01 either side of the close included."""
    model = closing._model(tmp_path, shape, 1.1)
    res = _sim(model, sensitivity_params=[param]).run(
        sample_times=closing.T, rtol=1e-8, atol=1e-10
    )
    got = np.asarray(res.sensitivities)[:, 0, 0]
    assert closing._worst(got, closing._exact(shape, 1.1, param)) < 5e-6


EDGE_NET = """begin parameters
    1 k0    0.1
    2 k1    2.0
    3 a     {a}
    4 on    3.0
    5 D     4.0
    6 kdeg  0.3
    7 _rateLaw1 1
end parameters
begin functions
    1 s() ({clock}-on)/D
    2 prod() k0+if({clock}>=on,if({clock}<=(on+D),k1*{shape},0),0)
end functions
begin species
    1 X() 0
    2 Tc() 0
end species
begin reactions
    1 0 1 prod
    2 1 0 kdeg
    3 0 2 _rateLaw1
end reactions
begin groups
    1 t 2
end groups
"""
EDGE_SHAPES = {"opening": "(s()^(a-1))*(1-s())", "closing": "s()*((1-s())^(a-1))"}
EDGE_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]


@pytest.mark.parametrize(("shape", "a"), [("opening", 1.1), ("opening", 1.2), ("closing", 1.1)])
@pytest.mark.parametrize("clock", ["time()", "t"])
def test_the_rows_at_a_pulses_edges_are_todays(tmp_path, clock, shape, a):
    """Rows on the start (3) and the end (7) of a pulse whose right-hand side
    is infinite there, where central differences are no reference: every
    column, an initial value's included, against the previous engine at rtol 1e-12,
    and no further off at rtol 1e-8 than the previous engine's is."""
    path = tmp_path / "edge.net"
    path.write_text(EDGE_NET.format(a=a, clock=clock, shape=EDGE_SHAPES[shape]))

    def columns(switches, rtol):
        sim = _sim(
            bngsim.Model.from_net(str(path)),
            switches,
            sensitivity_params=["on", "D", "k1"],
            sensitivity_ic=["X()"],
        )
        r = sim.run(sample_times=EDGE_TIMES, rtol=rtol, atol=rtol * 1e-2, max_steps=10**6)
        return np.concatenate(
            [np.asarray(r.sensitivities)[:, 0, :], np.asarray(r.sensitivities_ic)[:, 0, :]], axis=1
        )

    ref = columns("live", 1e-12)

    def off(got):
        return np.abs(got - ref) / (1.0 + np.abs(ref))

    held, live = off(columns("held", 1e-8)), off(columns("live", 1e-8))
    assert held.max() < 1e-6
    edges = [EDGE_TIMES.index(3.0), EDGE_TIMES.index(7.0)]
    assert held[edges].max() <= 2.0 * live[edges].max() + 1e-8


#: A pulse opening as ``s^(a-1)``, whose onset's column runs in a frame, and beside it ``Z``,
#: which starts from 0 at the same onset at ``k0 + k2*sqrt(Z)``. The derivative of that by ``Z``
#: is infinite where ``Z`` is 0, so there the column of Z's initial value grows without bound.
EDGE_IC_NET = """begin parameters
    1 k1    2.0
    2 a     1.1
    3 on    3.0
    4 D     4.0
    5 k0    0.7
    6 k2    0.9
    7 _rateLaw1 1
end parameters
begin functions
    1 s() ({clock}-on)/D
    2 prod() if({clock}>=on,if({clock}<=(on+D),k1*(s()^(a-1))*(1-s()),0),0)
    3 grow() if({clock}>=on,k0+k2*(Zo^0.5),0)
end functions
begin species
    1 X() 0
    2 Tc() 0
    3 Z() 0
end species
begin reactions
    1 0 1 prod
    2 0 2 _rateLaw1
    3 0 3 grow
end reactions
begin groups
    1 t 2
    2 Zo 3
end groups
"""


@pytest.mark.parametrize("clock", ["time()", "t"])
def test_an_initial_values_column_infinite_where_a_frame_opens(tmp_path, clock):
    """Only a parameter's column enters a frame. An initial value's that is infinite at the
    same instant is left to be told as such (#2502). The previous engine refuses the run, so
    against the exact columns of ``Z' = g(Z)``: ``g(Z)/g(0)`` by Z's initial value, ``-g(Z)``
    by the onset."""
    path = tmp_path / "edge_ic.net"
    path.write_text(EDGE_IC_NET.format(clock=clock))
    sim = _sim(
        bngsim.Model.from_net(str(path)),
        "held",
        sensitivity_params=["on", "D", "k1"],
        sensitivity_ic=["Z()"],
    )
    times = np.array([0.0, 1.0, 3.0, 3.001, 3.1, 4.0, 6.5, 7.0, 8.0])
    r = sim.run(sample_times=times, rtol=1e-8, atol=1e-10, max_steps=10**6)
    z = np.asarray(r.species)[:, 2]
    after = times >= 3.0  # a row on the onset has the columns just after it (contract D1)
    rate = 0.7 + 0.9 * np.sqrt(z)
    by_ic = np.asarray(r.sensitivities_ic)[:, 2, 0]
    by_onset = np.asarray(r.sensitivities)[:, 2, 0]
    np.testing.assert_allclose(by_ic, np.where(after, rate / 0.7, 1.0), rtol=1e-5)
    np.testing.assert_allclose(by_onset, np.where(after, -rate, 0.0), rtol=1e-5)


#: A window closing as ``(1 - s)^0.2``, the power written as a number. Where it
#: is a parameter, ``(1 - s)^(a-1)``, the plan cannot tell that the law goes to
#: 0 at the edge, and takes the close for a jump.
SHORT_SHAPE = "s()*((1-s())^0.2)"
#: Away from both edges at either window below.
SHORT_TIMES = [0.0, 0.1, 0.5, 1.0, 1.5, 1.9]


def _rounds_short(tmp_path, clock, on, width, step=False) -> bngsim.Model:
    text = EDGE_NET.format(a=1.2, clock=clock, shape=SHORT_SHAPE)
    if step:
        law, last = f"k1*{SHORT_SHAPE},0),0)", "    7 _rateLaw1 1\n"
        text = text.replace(last, f"{last}    8 T2 1.0\n    9 k2 0.7\n")
        text = text.replace(law, f"{law}+if({clock}>T2,k2,0)")
    model = _load(tmp_path, text, "short")
    _set(model, on=on, D=width, **({"T2": on + width} if step else {}))
    return model


def _against_differences_short(tmp_path, clock, on, width, names, step=False) -> None:
    """X's columns in ``names`` on the held engine against central differences
    of plain runs, on rows away from both edges."""
    res = _sim(_rounds_short(tmp_path, clock, on, width, step), sensitivity_params=names).run(
        sample_times=SHORT_TIMES, rtol=1e-10, atol=1e-12
    )
    got = np.asarray(res.sensitivities)[:, 0, :]
    for j, name in enumerate(names):
        start = _rounds_short(tmp_path, clock, on, width, step).get_param(name)

        def make(value, name=name):
            model = _rounds_short(tmp_path, clock, on, width, step)
            _set(model, **{name: value})
            return model

        want = _differences(make, start, SHORT_TIMES)
        np.testing.assert_allclose(got[:, j], want, rtol=0, atol=1e-6, err_msg=name)


@pytest.mark.parametrize(("on", "width"), [(0.3, 0.6), (0.2, 0.5)])
@pytest.mark.parametrize("clock", ["time()", "t"])
def test_a_singular_close_whose_end_rounds_short_gives_its_columns(tmp_path, clock, on, width):
    """``on + D`` rounds short of the window's end in floating point: the run
    stops at that double, where the law's base ``1 - s`` is 2.2e-16 (1.1e-16),
    not 0. What the column of ``on`` or ``D`` gains over the rest of the way to
    the edge, about 1e-3, is in no step. The frame that carries the column
    across the edge has it, as ``c·(f⁻ - f⁺)``, and the column jumps by that
    there. Without it, both columns came back about 1e-3 off at every row after
    the edge, with no error; the previous engine gives them right."""
    _against_differences_short(tmp_path, clock, on, width, ["on", "D", "k1"])


@pytest.mark.parametrize("clock", ["time()", "t"])
def test_a_step_on_the_double_a_singular_close_rounds_to(tmp_path, clock):
    """A step of its own threshold ``T2`` set to that same double flips at the
    same instant. The close's jump goes only to the columns in its frame, and
    the step's only to the column of ``T2``. The previous engine refuses the columns
    of ``on`` and ``D`` for the shared instant."""
    _against_differences_short(tmp_path, clock, 0.3, 0.6, ["on", "D", "k1", "T2"], step=True)


@pytest.mark.parametrize(
    "shape", [SHORT_SHAPE, EDGE_SHAPES["closing"]], ids=["number", "parameter"]
)
@pytest.mark.parametrize(("on", "width"), [(0.1, 0.3), (0.2, 0.6)])
def test_a_singular_close_whose_end_rounds_long_is_refused_by_name(tmp_path, shape, on, width):
    """``on + D`` rounds past the window's end, so the run stops a double past
    the edge, where the branch the model leaves reads ``(1 - s)^0.2`` at
    ``1 - s = -2.2e-16``: NaN. The columns' jump there reads that branch, so
    the run is refused by name, naming the switch; it was a ValueError from
    the crossing record, with the power written as a number or as a parameter.
    The previous engine fails there too."""
    model = _load(tmp_path, EDGE_NET.format(a=1.2, clock="time()", shape=shape), "long")
    _set(model, on=on, D=width)
    sim = _sim(model, sensitivity_params=["on", "D", "k1"])
    with pytest.raises(bngsim.SimulationError, match="the model leaves there") as err:
        sim.run(sample_times=SHORT_TIMES, rtol=1e-10, atol=1e-12)
    assert err.value.code == "solver.branch_not_finite"
    # The value the inner switch leaves, inside the window: 1, not the 0 it sets.
    assert "(switch 1, compare in function 'prod', = 1)" in str(err.value)


def _seasons(tmp_path, a=1.2):
    path = tmp_path / "seasons.net"
    path.write_text(onset.SEASONS_NET.format(a=a))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


def _seasons_b(t, start, a=1.2):
    """The pulse's integral opening at ``start``, ``B`` of ``exp(k1·D·B)``."""
    return onset._pulse_terms(t, a, start)[0]


def _seasons_exact(t, a=1.2) -> dict:
    """As test_sens_comoving_onset's, onsets at 100 and 365 + 132."""
    k0, k1, D = 0.01, 0.05, onset.D
    B1, pulse1, dB1, _ = onset._pulse_terms(t, a, 100.0)
    B2, pulse2, dB2, _ = onset._pulse_terms(t, a, 497.0)
    X = np.exp(k0 * t + k1 * D * (B1 + B2))
    return {
        "k0": X * t,
        "d1": X * (-k1 * pulse1),
        "d2": X * (-k1 * pulse2),
        "a": X * (k1 * D * (dB1 + dB2)),
    }


@pytest.mark.parametrize(
    "params", [["k0"], ["d1"], ["d2"], ["a"], ["k0", "d1", "d2", "a"]], ids=lambda p: "-".join(p)
)
def test_an_onset_a_year_selection_chooses_gives_its_columns(tmp_path, params):
    """SIR_v4's shape: ``start = if(t < 365, d1, 365 + d2)`` on the day
    counter, a pulse ``s^0.2`` from it. In the held copy the selection reads a
    branch slot; each side of it is a plain onset, with a case for d1 on one
    and for d2 on the other. The column a slot's other side reads is 0 on this
    one, not ``0·∞`` at the onset (d2's at 100, d1's at 497), and ``a``'s
    ``s^0.2·ln s`` is 0 at the second onset as at the first. Alone, d1 enters
    and leaves its frame between output rows, which CVODES is never let step
    past."""
    model = _seasons(tmp_path)
    res = _sim(model, sensitivity_params=params).run(
        t_span=(0.0, 700.0), n_points=701, rtol=1e-8, atol=1e-10
    )
    exact = _seasons_exact(np.asarray(res.time))
    errors = onset._worst(model, res, {p: exact[p] for p in params}, params=tuple(params))
    assert max(errors.values()) < 1e-5, errors


# Tolerances and row counts at which the day counter comes to an onset a double
# short of it, where the pulse's s^0.2 is NaN: each was refused on macOS or on
# Linux before the run moved the counter there.
SHORT_ONSETS = [
    (1e-8, 351),
    (1e-8, 700),
    (1e-8, 701),
    (1e-8, 1401),
    (1e-7, 701),
    (1e-7, 1401),
    (3e-8, 1401),
]
SEASONS_PARAMS = [[], ["d2"], ["k0", "d1", "d2", "a"]]


def _seasons_run(tmp_path, params, rtol, n, a=1.2):
    model = _seasons(tmp_path, a)
    kw = {"sensitivity_params": params} if params else {}
    return model, _sim(model, **kw).run(
        t_span=(0.0, 700.0), n_points=n, rtol=rtol, atol=rtol / 100
    )


def _moved_values(monkeypatch, by: float) -> None:
    """Has the plan have each clock at ``by`` times where it stands, all along."""
    original = _held_engine.HeldEngine._work_out

    def moved(self, *args):
        plan = original(self, *args)
        clocks = plan.clocks
        assert clocks.species
        clocks.start = [v * by for v in clocks.start]
        clocks.rates = [r * by for r in clocks.rates]
        plan.clocks = clocks
        return plan

    monkeypatch.setattr(_held_engine.HeldEngine, "_work_out", moved)


@pytest.mark.parametrize("params", SEASONS_PARAMS, ids=lambda p: "-".join(p) or "plain")
def test_a_clock_integrated_short_of_an_onset_is_moved_onto_it(tmp_path, params):
    """The schedule has the day counter at 100 and at 497 on the instants it
    opens a pulse on (contract D7), and the branch inside the pulse is set
    there. The integrated counter can stand a double short, 496.99999999999994,
    where ``s = (t - start)/D`` is below 0 and ``s^0.2`` is NaN. The run moves
    the counter to where the schedule has it, within one instant of where it
    stood, and goes on: each run gives the closed form, its columns too, to
    within 500 times its tolerance (the most any of them is off by is about
    210 times it, X over 700 days of growth)."""
    for rtol, n in SHORT_ONSETS:
        model, res = _seasons_run(tmp_path, params, rtol, n)
        t = np.asarray(res.time)
        exact = _seasons_exact(t)
        x = np.asarray(res.species)[:, list(model.species_names).index("X()")]
        want = np.exp(0.01 * t + 0.05 * onset.D * (_seasons_b(t, 100.0) + _seasons_b(t, 497.0)))
        assert np.max(np.abs(x / want - 1.0)) < 500 * rtol, (rtol, n)
        if params:
            errors = onset._worst(model, res, {p: exact[p] for p in params}, params=tuple(params))
            assert max(errors.values()) < 500 * rtol, (rtol, n, errors)


def _seasons_unmarked(tmp_path, a=1.2):
    """A variant of ``SEASONS_NET`` whose singular power reads ``sin(s())``
    (non-polynomial in ``t``), so D8 does not clamp ``s`` past the onset and the
    branch genuinely returns NaN when the counter lands a double short,
    exercising ``land_clocks`` directly."""
    path = tmp_path / "seasons_unmarked.net"
    text = onset.SEASONS_NET.format(a=a).replace("(s()^(a-1))", "(sin(s())^(a-1))")
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


# A pulse a year as SEASONS_NET's, unmarked as _seasons_unmarked's, on a day
# counter an event writes at t = 50.25.
MOVED_SEASONS = """
species X, day; X = 1; day = 0; var u; u = 0;
a = 1.2; d1 = 100; d2 = 132; D = 20; k0 = 0.01; k1 = 0.05;
start := piecewise(d1, day < 365, 365 + d2);
s := piecewise((day - start)/D, (day > start) && (day <= start + D), 0);
k := k0 + k1*sin(s)^(a - 1)*(1 - s);
J0: -> day; 1
J1: X -> 2 X; k*X
E: at (time >= 50.25): {write};
"""
# A second counter with a switch of its own, and a write of the day before E's:
# E's plan is then the last one's changed in part.
BESIDE_ANOTHER_CLOCK = """
species hour, Y; hour = 0; Y = 0;
J2: -> hour; 1
J3: -> Y; piecewise(1, hour > 300, 0)
F: at (time >= 20.25): day = 5;
"""


@pytest.mark.parametrize(
    "write, moved, beside",
    [
        ("u = 1", 0.0, ""),
        ("day = 0", 50.25, ""),
        ("day = 30.5", 19.75, ""),
        ("day = 30.5", 19.75, BESIDE_ANOTHER_CLOCK),
    ],
    ids=["nothing", "to-0", "to-30.5", "again-beside-another"],
)
def test_a_clock_an_event_wrote_is_moved_onto_an_onset_after_it(write, moved, beside):
    """The day counter comes to an onset a double short of it after an event
    has written it too, and after one that wrote something else beside it. The
    plan of the rest gives where the counter stands at the event, and the run
    moves the counter from there: each run gives X at its end, past both
    pulses, in closed form. Where the replan's clocks are lost, or are counted
    from the run's start, or are the last replan's, runs are refused as not
    finite at an onset."""
    model = MOVED_SEASONS.format(write=write) + beside
    # The pulse's integral over s in (0, 1), with s = v^5, which is smooth.
    v, w = np.polynomial.legendre.leggauss(40)
    v = (v + 1.0) / 2.0
    pulse = np.sum(w / 2.0 * np.sin(v**5) ** 0.2 * (1.0 - v**5) * 5.0 * v**4)
    end = 700.0 + moved
    want = np.exp(0.01 * end + 2 * 0.05 * 20.0 * pulse)
    for rtol in (1e-8, 3e-8, 1e-7, 1e-6):
        for n in (351, 700, 701, 1401):
            res = _sim(bngsim.Model.from_antimony_string(model)).run(
                t_span=(0.0, end), n_points=n, rtol=rtol, atol=rtol / 100
            )
            names = list(res.species_names)
            last = np.asarray(res.species)[-1]
            assert last[names.index("day")] == pytest.approx(700.0, rel=1e-12), (rtol, n)
            assert last[names.index("X")] == pytest.approx(want, rel=500 * rtol), (rtol, n)


# A pulse on a day counter that an event sets back below 0. It opens d days
# before the counter is at 0 again.
SET_BACK = """
species X, day; X = 1; day = 100;
d = {d}; D = 40; k0 = 0.01; k1 = 0.05; b = 1.2;
s := piecewise((day + d)/D, (day > -d) && (day <= D - d), 0);
k := k0 + k1*sin(s)^b*(1 - s);
J0: -> day; 1
J1: X -> 2 X; k*X
E: at (time >= 50.25): day = -50.5;
"""


@pytest.mark.parametrize("d", [20, 17.3, 12.1])
def test_a_clock_set_back_below_0_is_moved_onto_an_onset_and_not_read_as_0(d):
    """An amount a rounding error below 0 is read as 0 where a rate has no value
    at it. A counter that stands at -d is no such amount. Where it comes to the
    onset a double short, the run moves it onto the onset, and does not read the
    pulse with the counter at 0, well inside it. X is past the pulse at the end,
    so it does not depend on d there."""
    v, w = np.polynomial.legendre.leggauss(40)
    v = (v + 1.0) / 2.0
    # The pulse's integral over s in (0, 1), with s = v^5, which is smooth.
    pulse = np.sum(w / 2.0 * np.sin(v**5) ** 1.2 * (1.0 - v**5) * 5.0 * v**4)
    want = np.exp(0.01 * 180.0 + 0.05 * 40.0 * pulse)
    model = SET_BACK.format(d=d)
    for rtol in (1e-8, 3e-8, 1e-7, 1e-6):
        for n in (351, 700, 701, 1401):
            res = _sim(
                bngsim.Model.from_antimony_string(model), sensitivity_params=["d"], jacobian="fd"
            ).run(t_span=(0.0, 180.0), n_points=n, rtol=rtol, atol=rtol / 100)
            i = list(res.species_names).index("X")
            assert np.asarray(res.species)[-1, i] == pytest.approx(want, rel=500 * rtol), (rtol, n)
            assert abs(np.asarray(res.sensitivities)[-1, i, 0]) < 1e-5 * want, (rtol, n)


def test_a_clock_further_off_than_one_instant_is_not_moved(tmp_path, monkeypatch):
    """With the plan's value of the counter at each instant 1e-6 of it past
    where the counter is (as though the run had drifted), no run moves the
    counter there: where the counter comes to an unmarked singular onset short
    of it, the run goes on from a little past the onset (#2060), or is refused
    by name. A counter moved by as much would change X by 2e-5 of itself."""

    def runs():
        for params in reversed(SEASONS_PARAMS):
            for rtol, n in SHORT_ONSETS:
                simulator = _sim(_seasons_unmarked(tmp_path), sensitivity_params=params)
                try:
                    got = simulator.run(
                        t_span=(0.0, 700.0), n_points=n, rtol=rtol, atol=rtol / 100
                    )
                except bngsim.SimulationError as err:
                    assert err.code in ("solver.branch_not_finite", "sens.refused_for_parameters")
                    yield rtol, None
                else:
                    yield rtol, np.asarray(got.species)

    as_they_are = list(runs())
    assert all(rows is not None for _, rows in as_they_are)
    _moved_values(monkeypatch, 1.0 + 1e-6)
    moved = list(runs())
    assert any(rows is not None for _, rows in moved)
    for (rtol, rows), (_, want) in zip(moved, as_they_are, strict=True):
        if rows is not None:
            # Each run's own error is about 30 times its rtol.
            np.testing.assert_allclose(rows, want, rtol=60 * rtol)


@pytest.mark.parametrize("a", [2.0, 1.2])
def test_a_clock_stands_on_its_instant(tmp_path, a):
    """At each instant the counter is put where the plan has it (D7), so a row there reads
    the day itself. The solver's own sum of its steps can come to a day a double short of it
    or past it. With ``a = 2`` the pulse opens as ``s·(1 - s)``, which has a value a double
    before its onset too, and the counter is put on it there as well (#1836)."""
    days = np.array([100.0, 120.0, 365.0, 497.0, 517.0])
    for params in ([], ["d2"]):
        for rtol, n in SHORT_ONSETS:
            kw = {"sensitivity_params": params} if params else {}
            times = np.union1d(np.linspace(0.0, 700.0, n), days)
            got = _sim(_seasons(tmp_path, a), **kw).run(
                sample_times=times, rtol=rtol, atol=rtol / 100
            )
            counter = np.asarray(got.species)[np.isin(times, days), 1]
            np.testing.assert_array_equal(counter, days, err_msg=f"{params} {rtol} {n}")


# Runs that end on an onset: (end, rtol, rows). Here, (100, 1e-7, 101),
# (100, 1e-8, 51), (100, 1e-6, 101) and (497, 3e-8, 401) bring the counter to
# their last row a double short of it.
LAST_ROW_ONSETS = [
    (100.0, 1e-7, 101),
    (100.0, 1e-7, 201),
    (100.0, 1e-8, 51),
    (100.0, 1e-8, 101),
    (100.0, 3e-8, 401),
    (100.0, 1e-6, 101),
    (497.0, 1e-7, 101),
    (497.0, 1e-8, 51),
    (497.0, 3e-8, 401),
    (497.0, 1e-6, 101),
]


def test_a_run_that_ends_on_an_onset_gives_its_last_row_on_the_side_set_there(tmp_path):
    """A run to day 100 or 497 ends on an instant: its last row reads the
    pulse as ``t > start()`` gives it there, shut, so k = k0 exactly (D1), and
    nothing is integrated after it, so the flows there are not checked (D8).
    The counter can end a rounding past the onset, where the pulse's
    ``s^(a-1)`` made k 0.0100467 of it before #2056. On ``SEASONS_NET`` D8
    now clamps the switched-bound window (#2055 comment 7), so ``k()`` is
    finite even a double short; on the unmarked singular onset
    ``_seasons_unmarked``, ``land_clocks`` moves the counter onto the onset so
    the last row is finite with ``counter >= end``."""
    for end, rtol, n in LAST_ROW_ONSETS:
        model = _seasons(tmp_path)
        res = _sim(model).run(t_span=(0.0, end), n_points=n, rtol=rtol, atol=rtol / 100)
        species = np.asarray(res.species)[-1]
        functions = np.asarray(res.expressions)[-1]
        assert np.all(np.isfinite(species)) and np.all(np.isfinite(functions)), (end, rtol, n)
        counter = species[list(model.species_names).index("counter()")]
        assert counter == pytest.approx(end, rel=1e-12), (end, rtol, n)
        k = functions[list(res.expression_names).index("k")]
        assert k == 0.01, (end, rtol, n, counter)

        um = _seasons_unmarked(tmp_path)
        res_u = _sim(um).run(t_span=(0.0, end), n_points=n, rtol=rtol, atol=rtol / 100)
        sp_u = np.asarray(res_u.species)[-1]
        fn_u = np.asarray(res_u.expressions)[-1]
        assert np.all(np.isfinite(sp_u)) and np.all(np.isfinite(fn_u)), (end, rtol, n)
        c_u = sp_u[list(um.species_names).index("counter()")]
        assert c_u >= end, (end, rtol, n, c_u)


@pytest.mark.parametrize(
    ("clocks", "named"),
    [
        ((0.0, [99], [0.0], [1.0]), "names clock species 99"),
        ((0.0, [1], [], [1.0]), "has 0 starting values and 1 rates for 1 clocks"),
        ((0.0, [1], [0.0], []), "has 1 starting values and 0 rates for 1 clocks"),
    ],
    ids=["no-such-species", "no-start", "no-rate"],
)
def test_a_plan_whose_clocks_are_not_the_models_is_a_bug_the_run_names(
    tmp_path, monkeypatch, clocks, named
):
    """The run checks the clocks its plan lists before it steps."""
    original = _held_engine.HeldEngine._work_out

    def wrong(self, *args):
        plan = original(self, *args)
        plan.clocks = _core.HeldClocks(*clocks)
        return plan

    monkeypatch.setattr(_held_engine.HeldEngine, "_work_out", wrong)
    with pytest.raises(Exception, match=named):
        _seasons_run(tmp_path, [], 1e-8, 701)


# ── Frames the held copy has where the previous engine has no case ─────────────


def _differences(make, start, times, h=1e-4):
    """dX/dparam from plain runs at rtol 1e-12 of ``make(value)``, two steps
    and extrapolated."""

    def x(value):
        run = bngsim.Simulator(make(value), method="ode", switches="live").run(
            sample_times=list(times), rtol=1e-12, atol=1e-14, timeout=120
        )
        return np.asarray(run.species)[:, 0]

    coarse = (x(start + h) - x(start - h)) / (2 * h)
    fine = (x(start + h / 2) - x(start - h / 2)) / h
    return (4 * fine - coarse) / 3


def _held_column(model, param, times):
    res = _sim(model, sensitivity_params=[param]).run(
        sample_times=list(times), rtol=1e-8, atol=1e-10, timeout=120
    )
    return np.asarray(res.sensitivities)[:, 0, 0]


def _second_window(tmp_path: Path, on: float):
    """The window of ``on``, and a second whose onset ``if(t<tsw,on,on2)+10``
    chooses (test_power_edge_without_a_case's)."""
    chosen = "(if(t<tsw,on,on2)+10)"
    text = (
        no_case._text(("closing", "on", "D", (("on2", 30.0), ("tsw", 20.0))), 1.1, on=on)
        .replace(
            "end functions",
            f"    3 s2() (t-{chosen})/D\n"
            f"    4 prod2() if(t>={chosen},if(t<=({chosen}+D),k1*s2()*((1-s2())^(a-1)),0),0)\n"
            "end functions",
        )
        .replace("end reactions", "    4 0 1 prod2\nend reactions")
    )
    return no_case._load(tmp_path, text)


SECOND_WINDOW_TIMES = [
    *(0.0, 2.0, 4.0, 5.5, 6.75, 6.99, 7.01, 10.0),
    *(12.0, 14.0, 16.5, 16.99, 17.01, 20.0),
]

HELD_FRAMES = {
    # name: (model at a value, the parameter, its value, the rows)
    "a season-chosen onset at a = 1.1": (
        lambda tmp, v: no_case._model(tmp, no_case.SEASONS, 1.1, on=v),
        "on",
        3.0,
        no_case.T,
    ),
    "a season-chosen onset at a = 1.5": (
        lambda tmp, v: no_case._model(tmp, no_case.SEASONS, 1.5, on=v),
        "on",
        3.0,
        no_case.T,
    ),
    "a season-chosen onset in a model with no case at all": (
        lambda tmp, v: no_case._model(tmp, no_case.NO_CASE_SEASONS, 1.1, on=v),
        "on",
        3.0,
        no_case.T,
    ),
    "a second window whose onset a season chooses": (
        _second_window,
        "on",
        3.0,
        SECOND_WINDOW_TIMES,
    ),
    "a base that is 0 where a parameter switches it on": (
        lambda tmp, v: no_case._switched_on(0.0, v),
        "t0",
        3.3,
        no_case.T,
    ),
}


@pytest.mark.parametrize("case", list(HELD_FRAMES))
def test_a_frame_the_held_copy_has_and_today_has_not(tmp_path, case):
    """The previous engine refuses these columns by name: the edge's time is read
    through a condition on a parameter (``t < tsw``, ``time < t0``), which no
    shift of its clock carries. The held copy reads that condition as a branch
    slot, fixed between its crossings, and on each side of it the law is a
    plain window whose column has its frame."""
    make, param, value, times = HELD_FRAMES[case]
    got = _held_column(make(tmp_path, value), param, times)
    want = _differences(lambda v: make(tmp_path, v), value, times)
    assert no_case._worst(got, want) < 5e-6


def _step_on_the_close(tmp_path, shape, tj):
    """test_comoving_closing_edge's window at a = 1.1, with ``if(t >= tj,
    1.5, 0)`` beside it."""
    text = closing.NET.replace("    8 tmid  {tmid}", f"    8 tmid  {{tmid}}\n    9 tj {tj!r}")
    text = text.format(
        a=1.1,
        close="<=",
        shape=closing.SHAPES[shape][0],
        extra="+if(t>=tj,1.5,0)",
        tmid=5.0,
        on=closing.ON,
    )
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(path)


@pytest.mark.parametrize("param", ["on", "D"])
@pytest.mark.parametrize("shape", ["closing", "both"])
def test_a_step_on_the_closing_edge_gives_the_exact_columns(tmp_path, shape, param):
    """``if(t >= tj, 1.5, 0)`` with tj on the close. The previous engine tells two
    crossings on one instant apart by nudged probes that read the closing
    power a hair from its zero, and refuses the column (issue #949). Held
    places both from the schedule and reads no nudged probe (contract G5): the
    step moves with neither parameter, and the window's exact is X's."""
    res = _sim(_step_on_the_close(tmp_path, shape, 7.0), sensitivity_params=[param]).run(
        sample_times=closing.T, rtol=1e-8, atol=1e-10
    )
    got = np.asarray(res.sensitivities)[:, 0, 0]
    assert closing._worst(got, closing._exact(shape, 1.1, param)) < 5e-6


# ── Two singular edges on one instant ──────────────────────────────────────

#: Two windows that close at t = 7 as ``(1 - s)^(a - 1)``, a = 1.1, each with
#: parameters of its own: on + D = 3 + 4 and on2 + D2 = 6 + 1.
WINDOWS = (
    "k0+if(time()>=on,if(time()<=(on+D),k1*s()*((1-s())^(a-1)),0),0)"
    "+if(time()>=on2,if(time()<=(on2+D2),k1*s2()*((1-s2())^(a-1)),0),0)"
)
TWO_EDGES = f"""begin parameters
    1 k0    0.1
    2 k1    2.0
    3 a     1.1
    4 on    3.0
    5 D     4.0
    6 kdeg  0.3
    7 on2   6.0
    8 D2    1.0
end parameters
begin functions
    1 s() (time()-on)/D
    2 s2() (time()-on2)/D2
    3 prod() {WINDOWS}
end functions
begin species
    1 X() 0.2
end species
begin reactions
    1 0 1 prod
    2 1 0 kdeg
end reactions
begin groups
    1 Xobs 1
end groups
"""
#: The second window opens at t = 7 instead, where the first closes, as
#: ``s2·(1 - s2)^(a - 1)``: a power that is regular at its opening.
OPEN_ON_CLOSE = TWO_EDGES.replace("    7 on2   6.0", "    7 on2   7.0")
#: The second window opens at t = 7 as the standard pulse ``s2^(a - 1)·(1 - s2)``
#: instead: a power singular at its opening, where the first closes.
SINGULAR_OPEN_ON_CLOSE = OPEN_ON_CLOSE.replace(
    "k1*s2()*((1-s2())^(a-1))", "k1*(s2()^(a-1))*(1-s2())"
)
#: The first window as the standard pulse, singular where it opens at t = 3
#: and regular where it closes at 7, and the second over (2, 7), singular
#: where it closes at 7: nothing crosses between 3 and 7.
RUN_ON = (
    TWO_EDGES.replace("k1*s()*((1-s())^(a-1))", "k1*(s()^(a-1))*(1-s())")
    .replace("    7 on2   6.0", "    7 on2   2.0")
    .replace("    8 D2    1.0", "    8 D2    5.0")
)
#: RUN_ON with a switch at t = 5 that only an output reads: the run does not
#: restart there, and the frame entered at 3 runs on through it to 7.
RUN_ON_PAST_AN_OUTPUT = RUN_ON.replace(
    "    8 D2    5.0\n", "    8 D2    5.0\n    9 tout  5.0\n"
).replace("    3 prod() ", "    3 outf() if(time()>tout,1,0)\n    4 prod() ")
#: RUN_ON, and RUN_ON_PAST_AN_OUTPUT, with a narrow Gaussian pulse at t = 4,
#: whose stop restarts the run and ends every frame.
RUN_ON_PAST_A_PULSE, RUN_ON_PAST_AN_OUTPUT_AND_A_PULSE = (
    text.replace(
        "end parameters", f"    {n} tp    4.0\n    {n + 1} wp    0.01\nend parameters"
    ).replace(
        "k1*s2()*((1-s2())^(a-1)),0),0)",
        "k1*s2()*((1-s2())^(a-1)),0),0)+k0*exp(-((time()-tp)/wp)^2)",
    )
    for text, n in ((RUN_ON, 9), (RUN_ON_PAST_AN_OUTPUT, 10))
)
#: OPEN_ON_CLOSE on a counter clock ``T`` made at rate 1 from 0, where the
#: generator cannot ask a power's base at a crossing.
CLOCK_OPEN_ON_CLOSE = (
    OPEN_ON_CLOSE.replace("time()", "Tobs")
    .replace("    8 D2    1.0\n", "    8 D2    1.0\n    9 kc    1.0\n")
    .replace("    1 X() 0.2\n", "    1 T() 0\n    2 X() 0.2\n")
    .replace(
        "    1 0 1 prod\n    2 1 0 kdeg\n",
        "    1 0 1 kc\n    2 0 2 prod\n    3 2 0 kdeg\n",
    )
    .replace("    1 Xobs 1\n", "    1 Tobs 1\n    2 Xobs 2\n")
)
TWO_EDGES_T = [0.0, 2.0, 2.5, 3.5, 5.0, 6.5, 6.9, 7.5, 7.9, 8.5, 10.0]


def _two_edges_x(tmp_path, text, **values) -> np.ndarray:
    model = _load(tmp_path, text, "two_edges")
    _set(model, **values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = bngsim.Simulator(model, method="ode", switches="live").run(
            sample_times=TWO_EDGES_T, rtol=1e-12, atol=1e-14
        )
    return np.asarray(res.species)[:, 0]


def _against_central_differences(tmp_path, text, names) -> None:
    """X's columns in ``names`` against central differences, on rows away
    from every crossing (3, 7, and 8 where the second window closes)."""
    model = _load(tmp_path, text, "two_edges")
    values = {name: model.get_param(name) for name in names}
    res = _sim(model, sensitivity_params=list(names)).run(
        sample_times=TWO_EDGES_T, rtol=1e-10, atol=1e-12
    )
    got = np.asarray(res.sensitivities)[:, 0, :]
    for j, name in enumerate(names):
        h = 1e-5 * values[name]
        want = (
            _two_edges_x(tmp_path, text, **{name: values[name] + h})
            - _two_edges_x(tmp_path, text, **{name: values[name] - h})
        ) / (2 * h)
        # The quotient is good to about 3e-6: its two runs' rounding, over 2h.
        np.testing.assert_allclose(got[:, j], want, rtol=0, atol=1e-5, err_msg=name)


@pytest.mark.parametrize(
    ("text", "param"),
    [
        (TWO_EDGES, "D2"),
        (TWO_EDGES, "on2"),
        (TWO_EDGES, "D"),
        (TWO_EDGES, "on"),
        (OPEN_ON_CLOSE, "on2"),
        (SINGULAR_OPEN_ON_CLOSE, "D"),
        (SINGULAR_OPEN_ON_CLOSE, "on"),
        (CLOCK_OPEN_ON_CLOSE, "D"),
        (RUN_ON, "on"),
        (RUN_ON_PAST_AN_OUTPUT, "on"),
    ],
    ids=[
        "D2",
        "on2",
        "D",
        "on",
        "opening-on2",
        "singular-opening-D",
        "singular-opening-on",
        "clock-D",
        "run-on-on",
        "run-on-past-an-output-on",
    ],
)
def test_a_frame_that_would_keep_another_windows_power_is_refused(tmp_path, text, param):
    """A column of one window's parameter is in that window's frame at t = 7,
    which takes its own power out of the column and leaves the other's in it,
    unbounded: dX/dD2 came back -0.04 for 0.38, with no error. It is refused
    by name, ahead of the run. The previous engine refuses every column in a frame
    at a closing edge that shares its instant with another switch. So is the
    column of the second window's onset where it opens on the first's close:
    its case is entered ahead of the opening, which moves at that case's rate,
    and keeps the closing power (the previous engine makes no progress there). And
    so are the closing window's columns where the second window opens on its
    close through a singular power: their frame is entered again at t = 7, and
    runs on after it with the opening power in it. On a counter clock the
    generator cannot ask a power's base at the crossing, and takes the second
    window's regular power to be at its edge there too; the previous engine
    refuses that column as well. And so is the column of a window's onset
    whose frame, entered where it opens through a singular power, runs on to
    its regular close, which it moves at its rate, where the other window
    closes through a singular power: unrefused, that run makes no progress
    short of t = 7. A switch between the two that only an output reads does
    not end that frame: unrefused, the column came back 18% off after t = 7,
    with no error."""
    sim = _sim(_load(tmp_path, text, "two_edges"), sensitivity_params=["k1", param])
    with pytest.raises(
        bngsim.SensitivityRefusedForParametersError,
        match=f"column of parameter '{param}'.*Another switch at the same time is the edge",
    ):
        sim.run(sample_times=TWO_EDGES_T, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(
    "text",
    [RUN_ON_PAST_A_PULSE, RUN_ON_PAST_AN_OUTPUT_AND_A_PULSE],
    ids=["pulse", "output-and-pulse"],
)
def test_a_pulse_between_ends_the_frame_that_would_run_on(tmp_path, text):
    """In RUN_ON, the column of ``on`` is refused: its frame from t = 3 runs on
    to t = 7. A smooth pulse's stop between restarts the run and ends that
    frame, so the column reaches t = 7 in no frame and is given, right, with
    a switch that only an output reads between too."""
    _against_central_differences(tmp_path, text, ["on", "k1"])


def test_columns_in_no_frame_beside_two_singular_edges_are_given(tmp_path):
    """k1 and a move neither edge, so no frame is entered for them, and their
    columns are right."""
    _against_central_differences(tmp_path, TWO_EDGES, ["k1", "a"])


def test_a_regular_opening_on_a_singular_close_keeps_the_frame(tmp_path):
    """Where the second window opens on the first's close, its power is
    regular there, and the first window's columns, in its frame across t = 7,
    keep nothing unbounded: they are given, and right. The previous engine refuses
    them for the shared instant."""
    _against_central_differences(tmp_path, OPEN_ON_CLOSE, ["D", "on", "k1"])


def test_a_singular_opening_on_a_singular_close_gives_the_opening_columns(tmp_path):
    """Where the second window opens on the first's close through a power
    singular there, the column of its onset enters its frame at t = 7 and runs
    in it after the instant, where the first window's closing power is off:
    the frame keeps nothing unbounded, and the column is given, and right.
    The previous engine fails it, with a right-hand side that is not finite at
    t = 7."""
    _against_central_differences(tmp_path, SINGULAR_OPEN_ON_CLOSE, ["on2", "k1"])


# ── A law over many branch slots ───────────────────────────────────────────

#: m15's law on the clock, ``U()·Lambda()·P()``: Z is made at l0·q0 while the
#: clock is in [s1, s2) and at l1·q1 while it is in [s2, s3). Its selections
#: read nine branch slots in the held copy, which cut the law into 26 cells.
MANY_SLOTS = """begin parameters
    1 T0       0.5
    2 k_clock  2
    3 s1       2.7
    4 s2       6.9
    5 s3       10.7
    6 l0       0.5
    7 l1       1.5
    8 q0       0.3
    9 q1       0.6
end parameters
begin functions
    1 U() if((Tobs>s1),1,0)
    2 Lambda() if(((Tobs>=s1)&&(Tobs<s2)),l0,if(((Tobs>=s2)&&(Tobs<s3)),l1,0))
    3 P() if(((Tobs>=s1)&&(Tobs<s2)),q0,if(((Tobs>=s2)&&(Tobs<s3)),q1,0))
    4 f() (U()*Lambda())*P()
end functions
begin species
    1 T() T0
    2 Z() 0
end species
begin reactions
    1 0 1 k_clock
    2 0 2 f
end reactions
begin groups
    1 Tobs 1
end groups
"""
MANY_SLOTS_PARAMS = ["s1", "s2", "s3", "l0", "q1", "T0"]

# The build and the run in a process of their own: before the fix the build
# never returned, and a test in this process would hold its worker with it.
_MANY_SLOTS_SCRIPT = """\
import json, sys, warnings
import bngsim
import numpy as np
warnings.simplefilter("ignore")
model = bngsim.Model.from_net(sys.argv[1])
sim = bngsim.Simulator(
    model, method="ode", switches="held", sensitivity_params=sys.argv[2].split(",")
)
res = sim.run(t_span=(0.0, 6.0), n_points=25, rtol=1e-10, atol=1e-12)
print(json.dumps({
    "analytic": sim.has_analytic_sens_rhs,
    "time": list(res.time),
    "Z": np.asarray(res.sensitivities)[:, 1, :].tolist(),
}))
"""


def _many_slots_exact(t) -> np.ndarray:
    """Z's columns in MANY_SLOTS_PARAMS' order. The clock reaches s_i at
    t_i = (s_i - T0)/k, so Z's rate steps by a = l0·q0 at t1, by b - a at t2
    and by -b at t3, with b = l1·q1."""
    k, T0, l0, l1, q0, q1 = 2.0, 0.5, 0.5, 1.5, 0.3, 0.6
    t1, t2, t3 = ((s - T0) / k for s in (2.7, 6.9, 10.7))
    a, b = l0 * q0, l1 * q1

    def past(ti: float) -> np.ndarray:
        return (t > ti).astype(float)

    return np.column_stack(
        [
            -a / k * past(t1),
            (a - b) / k * past(t2),
            b / k * past(t3),
            q0 * (np.clip(t, t1, t2) - t1),
            l1 * (np.clip(t, t2, t3) - t2),
            (a * past(t1) - (a - b) * past(t2) - b * past(t3)) / k,
        ]
    )


def test_a_law_over_many_slots_builds_and_gives_its_columns_in_closed_form(tmp_path):
    """Each cell of the slots is differentiated on its own and the cells
    joined after. Differentiating the joined law made sympy join every two
    neighbouring cells whose derivatives agree, and put the ``Or`` of their
    conditions in conjunctive normal form: this build did not return within
    90 s, and m15's and person_v1's not within 300. It takes about 0.3 s."""
    path = tmp_path / "many_slots.net"
    path.write_text(MANY_SLOTS)
    env = {**os.environ, "BNGSIM_CODEGEN_CACHE_DIR": str(tmp_path / "cache")}
    try:
        out = subprocess.run(
            [sys.executable, "-c", _MANY_SLOTS_SCRIPT, str(path), ",".join(MANY_SLOTS_PARAMS)],
            capture_output=True,
            text=True,
            timeout=60.0,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the build did not return within 60 s")
    assert out.returncode == 0, out.stderr[-4000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["analytic"]
    exact = _many_slots_exact(np.asarray(report["time"]))
    np.testing.assert_allclose(np.asarray(report["Z"]), exact, rtol=0, atol=1e-8)


# ── Refused as on the previous engine ─────────────────────────────────────────────────


def test_a_column_that_moves_an_edge_with_no_case_is_refused_as_today(tmp_path):
    """``on/(wc + wb - wa)``: the edge's time is not plain in wb, and there is
    no case for it."""
    no_case._refused(no_case._model(tmp_path, "quotient", 1.1), "wb", switches="held")


def test_a_restart_too_close_before_a_singular_edge_is_refused_as_today(tmp_path):
    """A step 1e-12 before the close: the column cannot enter its frame
    there."""
    sim = _sim(_step_on_the_close(tmp_path, "closing", 7.0 - 1e-12), sensitivity_params=["D"])
    with pytest.raises(Exception, match="before a switch time.*forcing is unbounded there"):
        sim.run(sample_times=closing.T, rtol=1e-8, atol=1e-10)


# ── Laws the held copy's own texts kept from being differentiated (issue #2059) ──

#: How many parameters pick their value by year, and the years.
_PICKS, _YEARS = 4, 5


def _picked(i: int, y: int) -> float:
    return round(1.2 + 0.1 * i + 0.15 * y, 2)


def _yearly_rate(f0, f1, f2, f3):
    top = ((f0 - 1) / (f0 * f1 - 1)) ** (1 / f0)
    at = (f2 + f3) / 10

    def curve(u):
        return f0 * f1 * u ** (f0 - 1) * (1 - u**f0) ** (f1 - 1)

    return curve(at) / curve(top)


def _yearly(tmp_path) -> bngsim.Model:
    """X' = rate(f0, f1, f2, f3) - kd·X, where each f picks one of its five parameters
    by the same chain of conditions on the time, and the rate is SIR_v4's: a curve of
    exponents f0 and f1 over its own maximum, at (f2 + f3)/10."""
    params = ["kd 0.3"] + [
        f"p{i}_{y} {_picked(i, y)!r}" for i in range(_PICKS) for y in range(_YEARS)
    ]

    def chain(i, y=0):
        if y == _YEARS - 1:
            return f"p{i}_{y}"
        return f"if(time()<{y + 1},p{i}_{y},{chain(i, y + 1)})"

    path = tmp_path / "yearly.net"
    path.write_text(
        "begin parameters\n"
        + "".join(f"  {n} {p}\n" for n, p in enumerate(params, 1))
        + "end parameters\nbegin functions\n"
        + "".join(f"  {i + 1} f{i}() {chain(i)}\n" for i in range(_PICKS))
        + "  5 top() ((f0()-1)/(f0()*f1()-1))^(1/f0())\n"
        "  6 fmax() ((f0()*f1())*(top()^(f0()-1)))*((1-(top()^f0()))^(f1()-1))\n"
        "  7 at() (f2()+f3())/10\n"
        "  8 make() (((1/fmax())*f0())*f1()*(at()^(f0()-1)))*((1-(at()^f0()))^(f1()-1))\n"
        "end functions\nbegin species\n  1 X() 0.2\nend species\n"
        "begin reactions\n  1 0 1 make\n  2 1 0 kd\nend reactions\n"
        "begin groups\n  1 Xobs 1\nend groups\n"
    )
    return bngsim.Model.from_net(str(path))


def test_functions_that_repeat_one_selection_give_their_columns(tmp_path, caplog):
    """Each function picks its year by the same four conditions. The held copy
    read a slot of its own for each copy, so the law had a case for every
    combination of years, too many to differentiate one by one, and its columns
    went to a difference quotient: SIR_v4's came back up to 2.1% off, with only
    a line in the log. X(5) is a sum over the years, and so is dX/dp. A rate's
    derivative is its imaginary part over a step of 1e-30·i."""
    names = ["p0_0", "p1_2", "p3_4", "kd"]
    kd, end = 0.3, float(_YEARS)
    rate = [_yearly_rate(*(_picked(i, y) for i in range(_PICKS))) for y in range(_YEARS)]

    def d_rate(of, y):
        moved = [_picked(i, y) + (1e-30j if i == of else 0) for i in range(_PICKS)]
        return _yearly_rate(*moved).imag / 1e-30

    # Year y feeds rate·∫ e^(-kd(end - s)) ds over [y, y + 1] into X(end).
    held = [
        (math.exp(-kd * (end - y - 1)) - math.exp(-kd * (end - y))) / kd for y in range(_YEARS)
    ]
    # And its derivative in kd.
    d_held = [
        (
            -(end - y - 1) * math.exp(-kd * (end - y - 1))
            + (end - y) * math.exp(-kd * (end - y))
            - held[y]
        )
        / kd
        for y in range(_YEARS)
    ]
    exact = [
        d_rate(0, 0) * held[0],
        d_rate(1, 2) * held[2],
        d_rate(3, 4) * held[4],
        -end * 0.2 * math.exp(-kd * end) + sum(r * d for r, d in zip(rate, d_held, strict=True)),
    ]
    with caplog.at_level(logging.INFO, logger="bngsim"):
        sim = bngsim.Simulator(_yearly(tmp_path), switches="held", sensitivity_params=names)
        res = sim.run(sample_times=[0.0, 2.5, end], rtol=1e-9, atol=1e-11, timeout=60)
    assert sim.sens_rhs_decline_reason is None
    assert "difference quotient" not in caplog.text
    np.testing.assert_allclose(np.asarray(res.sensitivities)[-1, 0], exact, rtol=1e-7)


def test_the_copies_of_one_condition_have_one_slot(tmp_path):
    """The first copy's, which the laws read for them all."""
    held = held_model(_yearly(tmp_path))
    n = _YEARS - 1
    assert len(held.slots) == n
    assert len(held.copies) == (_PICKS - 1) * n
    texts = " ".join(held.model._core.function_expressions)
    assert all(s.name in texts for s in held.slots)


#: ``S' = 1`` is a counter clock, and ``S' = k*(6 - S)`` a state, which is s at -log(1 - s/6)/k.
_COUNTED = {"time": "S' = 1", "state": "S' = 0.4*(6 - S)"}


def _counted_at(on: str, value: float) -> float:
    return value if on == "time" else -math.log(1.0 - value / 6.0) / 0.4


@pytest.mark.parametrize("on", ["time", "state"])
def test_a_condition_inside_another_law_turns_with_its_copy(on):
    """``g`` holds ``floor(S)`` as ``f`` writes it, inside a ``floor`` that no other law has. The
    copy has no slot of its own, so what turns ``f``'s has to turn ``g``'s outer one."""
    model = bngsim.Model.from_antimony_string(
        f"S = 0; P = 0; Q = 0; {_COUNTED[on]};\n"
        "f := floor(S); g := floor(floor(S)/2);\n"
        "P' = f; Q' = g;"
    )
    end = _counted_at(on, 5.5)
    sim = bngsim.Simulator(model, switches="held")
    assert len(sim._held.slots) == 2
    res = sim.run(sample_times=[0.0, end], rtol=1e-10, atol=1e-12)
    got = dict(zip(res.species_names, np.asarray(res.species)[-1], strict=True))
    turns = [_counted_at(on, float(k)) for k in range(6)] + [end]
    spans = np.diff(turns)
    assert got["P"] == pytest.approx(sum(k * w for k, w in enumerate(spans)), rel=1e-7)
    assert got["Q"] == pytest.approx(sum((k // 2) * w for k, w in enumerate(spans)), rel=1e-7)


@pytest.mark.parametrize("on", ["time()", "t"])
@pytest.mark.parametrize("inner", ["if({on}>=1.5,1,0)", "h()"])
def test_a_floor_of_a_copied_condition_turns_with_it(tmp_path, inner, on):
    """``g`` takes the ``floor`` of an ``if`` on the condition ``f`` has. The ``floor`` crosses
    nothing itself: it steps where the ``if`` in it does, which is the copy with no slot."""
    path = tmp_path / "steps.net"
    path.write_text(
        "begin parameters\n  1 k 1.0\nend parameters\nbegin functions\n"
        f"  1 f() if({on}>=1.5,2,5)\n  2 h() if({on}>=1.5,1,0)\n"
        f"  3 g() 1+floor(2.5*{inner.format(on=on)})\n"
        "end functions\nbegin species\n  1 T() 0\n  2 P() 0\n  3 Q() 0\nend species\n"
        "begin reactions\n  1 0 1 k\n  2 0 2 f\n  3 0 3 g\nend reactions\n"
        "begin groups\n  1 t 1\nend groups\n"
    )
    sim = bngsim.Simulator(bngsim.Model.from_net(str(path)), switches="held")
    assert len(sim._held.held.copies) == 1
    res = sim.run(sample_times=[0.0, 4.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(res.species)[-1], [4.0, 1.5 * 5 + 2.5 * 2, 1.5 * 1 + 2.5 * 3], rtol=1e-9
    )


def test_the_arm_of_a_copied_condition_is_read_on_its_surface_past_it():
    """Each law has its own arm under the one condition. ``g``'s has no value past the surface,
    where the run's last step before the crossing reads it: it is read on the surface there, as
    it is where ``g`` alone has the condition."""
    model = bngsim.Model.from_antimony_string(
        "S = 0; P = 0; Q = 0; S' = 0.5 + S/8;\n"
        "f := piecewise(1, S < 1, 0); g := piecewise(1 + sqrt(1 - S), S < 1, 0);\n"
        "P' = f; Q' = g*(0.5 + S/8);"
    )
    sim = bngsim.Simulator(model, switches="held")
    assert len(sim._held.slots) == 1
    res = sim.run(sample_times=[0.0, 3.0], rtol=1e-10, atol=1e-12)
    got = dict(zip(res.species_names, np.asarray(res.species)[-1], strict=True))
    assert got["P"] == pytest.approx(8 * math.log(1.25), rel=1e-7)
    assert got["Q"] == pytest.approx(1.0 + 2.0 / 3.0, rel=1e-6)


def test_a_plan_works_a_copied_condition_out_once(monkeypatch):
    """Eight laws read ``floor(time)`` and ``floor(floor(time)/24)``. BIOMD0000000412 has 54
    that do so, and a run to t = 10,000 worked out over a million crossings, 11 times as slow
    as the previous engine."""
    laws = "".join(
        f"P{i} = 0; P{i}' = {i} + floor(time) - 24*floor(floor(time)/24);" for i in range(8)
    )
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(laws), switches="held")
    counts = []
    evaluate = Planner._evaluate

    def counted(self, *args, **kwargs):
        ev = evaluate(self, *args, **kwargs)
        counts.append(len(ev.crossings))
        return ev

    monkeypatch.setattr(Planner, "_evaluate", counted)
    res = sim.run(sample_times=[0.0, 48.5], rtol=1e-9, atol=1e-11)
    assert max(counts) == 48 + 2
    phases = 2 * sum(range(24)) + 0.0
    exact = [i * 48.5 + phases for i in range(8)]
    got = dict(zip(res.species_names, np.asarray(res.species)[-1], strict=True))
    np.testing.assert_allclose([got[f"P{i}"] for i in range(8)], exact, rtol=1e-8)


@pytest.mark.parametrize("ramp_first", [True, False])
@pytest.mark.parametrize("laws", ["two", "one"])
@pytest.mark.parametrize("on", ["time", "state"])
def test_a_step_and_a_ramp_with_one_condition(on, laws, ramp_first):
    """The step jumps where the ramp only bends. With the ramp written first, the step's law read
    the ramp's slot, and its column missed the jump: 0 where 0.8 is right."""
    # X is over 1 from t = 0.8, which moves by -1.6 with g.
    at, param, start, moves = ("X", "g", 0.8, -1.6) if on == "state" else ("time", "ts", 1.0, 1.0)
    ramp, step = f"piecewise(1.3*({at} - ts), {at} > ts, 0)", f"piecewise(0.8, {at} > ts, 0.3)"
    laws_of = {"two": [f"-> P; {ramp}", f"-> Q; {step}"], "one": [f"-> Q; {ramp} + {step}"]}[laws]
    if not ramp_first:
        laws_of = laws_of[::-1] if laws == "two" else [f"-> Q; {step} + {ramp}"]
    text = "species X, P, Q; X = 0.6; P = 0; Q = 0; g = 0.5; ts = 1; -> X; g\n"
    model = bngsim.Model.from_antimony_string(text + "\n".join(laws_of))
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=[param])
    res = sim.run(sample_times=[0.0, 1.5, 3.0], rtol=1e-9, atol=1e-11)
    exact = -0.5 * moves
    if laws == "one":
        exact += 1.3 * (3**2 - start**2) / 2 if on == "state" else -1.3 * (3 - start)
    got = np.asarray(res.sensitivities)[-1, res.species_names.index("Q"), 0]
    assert got == pytest.approx(exact, rel=1e-7)


def _picked_pulse(tmp_path, on2b, a=1.1) -> bngsim.Model:
    """X' = k0 + k1·s(1 - s)^(a - 1) for s = (t - on)/D, and again for a second
    window whose onset is ``on2`` before t = 5 and ``on2b`` after."""
    path = tmp_path / f"picked_{on2b}_{a}.net"
    path.write_text(
        "begin parameters\n"
        "  1 k0 0.1\n  2 k1 2.0\n"
        f"  3 a {a}\n"
        "  4 on 3.0\n  5 D 4.0\n  6 kd 0.3\n  7 on2 1.0\n  8 D2 1.0\n"
        f"  9 on2b {on2b}\n"
        "end parameters\nbegin functions\n"
        "  1 s() (time()-on)/D\n"
        "  2 start() if(time()<5,on2,on2b)\n"
        "  3 s2() (time()-start())/D2\n"
        "  4 make() k0+if(time()>=on,if(time()<=(on+D),k1*s()*((1-s())^(a-1)),0),0)"
        "+if(time()>=start(),if(time()<=(start()+D2),k1*s2()*((1-s2())^(a-1)),0),0)\n"
        "end functions\nbegin species\n  1 X() 0.2\nend species\n"
        "begin reactions\n  1 0 1 make\n  2 1 0 kd\nend reactions\n"
        "begin groups\n  1 Xobs 1\nend groups\n"
    )
    return bngsim.Model.from_net(str(path))


@pytest.mark.parametrize("a", [1.1, 1.5])
def test_a_singular_close_of_a_pulse_whose_onset_a_switch_picks(tmp_path, a):
    """The end of the second window is ``start() + D2``, whose value a switch on
    the time picks. The held copy's guard at that end compares the time with it,
    and was refused as a crossing nothing jumps at, so the columns went to a
    difference quotient: D2's came back 0.7186 for 0.8049 at a = 1.1, with only
    a line in the log. The previous engine does not get through this run."""
    names = ["D2", "on2", "on2b", "D", "on", "a"]
    times = [0.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 10.0]

    def species(**moved):
        model = _picked_pulse(tmp_path, 5.3, a)
        for name, value in moved.items():
            model.set_param(name, value)
        run = bngsim.Simulator(model, switches="live").run(
            sample_times=times, rtol=1e-12, atol=1e-14
        )
        return np.asarray(run.species)[:, 0]

    model = _picked_pulse(tmp_path, 5.3, a)
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=names)
    res = sim.run(sample_times=times, rtol=1e-10, atol=1e-12, timeout=60)
    assert sim.sens_rhs_decline_reason is None
    for j, name in enumerate(names):
        x = model.get_param(name)
        h = 1e-5 * x
        want = (species(**{name: x + h}) - species(**{name: x - h})) / (2 * h)
        np.testing.assert_allclose(
            np.asarray(res.sensitivities)[:, 0, j], want, atol=5e-6, err_msg=name
        )


def test_two_singular_closes_at_one_time_are_refused_where_a_switch_picks_an_onset(tmp_path):
    """At on2b = 6 both windows close at t = 7, each as a singular power, and no
    one frame takes both powers out of D2's column. It was returned, wrong."""
    sim = bngsim.Simulator(
        _picked_pulse(tmp_path, 6.0), switches="held", sensitivity_params=["D2"]
    )
    with pytest.raises(bngsim.SimulationError, match="column of parameter 'D2'.*t=7"):
        sim.run(sample_times=[0.0, 7.5], rtol=1e-10, atol=1e-12, timeout=60)


@pytest.mark.parametrize("gap", [1e-8, 1e-6, 6e-6, 1e-3])
def test_another_switch_just_after_a_pulses_singular_onset_2059(gap):
    """Z' = ((t - ton)/D)^0.5 from ton on, so dZ/dton = -((t - ton)/D)^0.5, whose
    own rate is infinite at ton. A frame takes that power out of the column. The
    window past a surface was opened for the column as well, and a restart inside
    it, at the other switch, left dZ/dton off by up to 3e-4 for the rest of the
    run. The previous engine had it right."""
    ton, width = 0.45, 2.0
    model = bngsim.Model.from_antimony_string(
        f"species W, Z; W = 0; Z = 0; ton = {ton}; D = {width}\n"
        "J1: -> Z; piecewise(((time - ton)/D)^0.5, time >= ton && time <= ton + D, 0)\n"
        f"J2: -> W; piecewise(1, time >= {ton + gap!r}, 0)\n"
    )
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=["ton", "D"])
    res = sim.run(sample_times=[0.0, 1.0, 2.0], rtol=1e-8, atol=1e-10, timeout=60)
    s = (np.array([1.0, 2.0]) - ton) / width
    got = np.asarray(res.sensitivities)[1:, list(res.species_names).index("Z")]
    np.testing.assert_allclose(got[:, 0], -(s**0.5), rtol=0, atol=1e-6)
    np.testing.assert_allclose(got[:, 1], -(s**1.5) / 3, rtol=0, atol=1e-6)


def _runs_out(p: float) -> bngsim.Simulator:
    """X' = B^p while B = 1 - t/4 - Y is above 0, with Y = k*t."""
    model = bngsim.Model.from_antimony_string(
        "species Y, X; Y = 0; X = 0; k = 0.25\n"
        f"J1: -> Y; k\nJ2: -> X; piecewise((1 - time/4 - Y)^{p}, 1 - time/4 - Y > 0, 0)\n"
    )
    return bngsim.Simulator(model, switches="held", sensitivity_params=["k"])


@pytest.mark.parametrize("p", [1.1, 1.5, 2.5])
def test_a_power_that_runs_out_in_the_time_and_an_amount_has_exact_columns(p):
    """X ends at 1/((p + 1)(k + 1/4)). The held copy reads the power at 0 on its
    surface. It wrote that 0 as an expression in the time, under a test of its sign,
    and the generator took the test for a switch it could not place and left every
    column to finite differences."""
    sim = _runs_out(p)
    assert sim.has_analytic_sens_rhs
    res = sim.run(sample_times=[0.0, 1.0, 3.0], rtol=1e-9, atol=1e-11, timeout=60)
    got = np.asarray(res.sensitivities)[-1, list(res.species_names).index("X"), 0]
    assert got == pytest.approx(-1.0 / ((p + 1.0) * 0.25), rel=1e-6)


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_a_column_of_a_power_below_one_that_runs_out_is_not_guessed(p):
    """The column's rate is infinite where B runs out, and k moves that instant. By
    finite differences the column came out up to 12% off, with a line in the log."""
    with pytest.raises(bngsim.SimulationError) as err:
        _runs_out(p).run(sample_times=[0.0, 1.0, 3.0], timeout=60)
    assert err.value.code in ("solver.stalled", "sens.refused_for_parameters")
