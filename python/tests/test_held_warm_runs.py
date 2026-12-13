"""Warm runs on the held engine (issue #2059).

A fit or a sampler runs one Simulator again and again, each run at parameter
values of its own. The held engine's work before each run is made cheaper,
and nothing a run gives moves:

* a run's plan is kept, and given to a later run that reads the same: the
  same span, the same columns, the same values of the parameters the plan
  reads (its schedule's trees and its switches' probes, followed through
  derived parameters, functions and table indexes), and the same start where
  the plan reads it. A run that moves only parameters no plan reads, the
  rate constants of a fit, is given the plan kept;
* the search past a run's end for the next crossing of each switch crossing
  on the end evaluates only those switches;
* the model given's parameters are copied into the held copy by position,
  only those that differ, and a derived parameter is not written where
  writing what it reads has derived it again to the model given's value.

Each run is checked to the bit against the same run on a Simulator built for
it alone, which works its plan out, and against its closed form.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _held_engine
from bngsim._crossing_schedule import crossing_schedule

EXACT = {"rtol": 1e-12, "atol": 1e-14}
ROWS = {"t_span": (0.0, 4.0), "n_points": 9}


def _net(law: str, *, params: str = "", functions: str = "") -> str:
    return f"""begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
{params}end parameters
begin functions
    1 f() {law}
{functions}end functions
begin species
    1 X() 1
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


def _load(tmp_path: Path, text: str, name: str) -> bngsim.Model:
    path = tmp_path / f"{name}.net"
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


def _held(model: bngsim.Model, columns=()) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(
            model, method="ode", switches="held", sensitivity_params=list(columns)
        )


def _set(model: bngsim.Model, values: dict[str, float]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, value in values.items():
            model.set_param(name, value)


def _bytes(res) -> tuple[bytes, ...]:
    arrays = [res.time, res.species]
    if res.sensitivities is not None:
        arrays.append(res.sensitivities)
    return tuple(np.ascontiguousarray(a, dtype=float).tobytes() for a in arrays)


class _Runs:
    """One warm Simulator on ``text``, each run checked to the bit against
    the same run on a Simulator built for it, given every value set since
    the start in turn: a derived parameter set is pinned or derived again by
    the values at the time (issue #188)."""

    def __init__(self, tmp_path, text, columns=()):
        self.tmp_path, self.text, self.columns = tmp_path, text, columns
        self.model = _load(tmp_path, text, "warm")
        self.sim = _held(self.model, columns)
        self.values: dict[str, float] = {}
        self.settings: list[dict[str, float]] = []
        self.cold = 0

    def run(self, settings=(), **kwargs):
        settings = dict(settings)
        _set(self.model, settings)
        self.values.update(settings)
        self.settings.append(settings)
        args = {**ROWS, **EXACT, "start": "initial", **kwargs}
        res = self.sim.run(**args)
        self.cold += 1
        model = _load(self.tmp_path, self.text, f"cold{self.cold}")
        for given in self.settings:
            _set(model, given)
        assert _bytes(res) == _bytes(_held(model, self.columns).run(**args))
        return res


@pytest.fixture
def worked(monkeypatch):
    """The engines that work a plan out, once each time one does."""
    calls: list = []
    work_out = _held_engine.HeldEngine._work_out

    def counted(self, *args, **kwargs):
        calls.append(self)
        return work_out(self, *args, **kwargs)

    monkeypatch.setattr(_held_engine.HeldEngine, "_work_out", counted)
    return lambda sim: sum(e is sim._held for e in calls)


def _z(res) -> np.ndarray:
    return np.asarray(res.species)[:, 1]


def test_runs_moving_only_what_no_plan_reads_are_given_the_plan_kept(tmp_path, worked):
    """Z' = if(time() > c, k1, 0) and X' = -k2·X: the plan reads c alone.
    Runs moving k1 and k2, a fit's rate constants, are given the first run's
    plan, and each is its closed form."""
    runs = _Runs(tmp_path, _net("if(time()>c,k1,0)"))
    for settings in ({}, {"k2": 0.5}, {"k1": 3.0}, {"k1": 2.0, "k2": 0.25}, {}):
        res = runs.run(settings)
        t = np.asarray(res.time)
        k1, k2 = runs.values.get("k1", 2.0), runs.values.get("k2", 0.25)
        np.testing.assert_allclose(_z(res), k1 * np.maximum(t - 1.5, 0.0), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            np.asarray(res.species)[:, 0], np.exp(-k2 * t), rtol=1e-9, atol=1e-12
        )
    assert worked(runs.sim) == 1


# Each law's switch reads a parameter, moved by the second run from ``before``
# to ``after``, and Z is ``exact(t, value)``.
_MOVES = {
    "crossing": (
        "if(time()>c,k1,0)",
        "",
        "",
        "c",
        1.5,
        2.0,
        lambda t, c: 2.0 * np.maximum(t - c, 0),
    ),
    "derived": (
        "if(time()>d,k1,0)",
        "    4 d 2*c\n",
        "",
        "c",
        1.5,
        1.25,
        lambda t, c: 2.0 * np.maximum(t - 2 * c, 0),
    ),
    "value": (
        "kd+if(time()>c,k1,0)",
        "    4 N 10\n    5 f0 0.33\n    6 kd rint(N*f0)\n",
        "",
        "f0",
        0.33,
        0.36,
        lambda t, f0: np.rint(10 * f0) * t + 2.0 * np.maximum(t - 1.5, 0),
    ),
    "condition": (
        "if(g()>3,k1,0)+if(time()>c,k1,0)",
        "    4 N 10\n    5 f0 0.33\n",
        "    2 g() N*f0\n",
        "f0",
        0.33,
        0.25,
        lambda t, f0: 2.0 * t * (10 * f0 > 3) + 2.0 * np.maximum(t - 1.5, 0),
    ),
    "function": (
        "g()+if(time()>c,k1,0)",
        "    4 N 10\n    5 f0 0.33\n",
        "    2 g() rint(N*f0)\n",
        "f0",
        0.33,
        0.36,
        lambda t, f0: np.rint(10 * f0) * t + 2.0 * np.maximum(t - 1.5, 0),
    ),
}


@pytest.mark.parametrize("case", sorted(_MOVES))
def test_a_run_moving_a_parameter_its_plan_reads_works_its_plan_out(tmp_path, worked, case):
    """The second run moves a parameter the plan reads: the time of a
    crossing (c, read by the switch itself or through d = 2c) or the value a
    switch holds while nothing crosses (f0, in kd = rint(N·f0), a derived
    parameter or a function, or in g() = N·f0 > 3, a condition its probe
    reads through the function g). Its plan is worked out again, and Z moves
    to its closed form; the third run moves it back, and is given the first
    run's plan."""
    law, params, functions, name, before, after, exact = _MOVES[case]
    runs = _Runs(tmp_path, _net(law, params=params, functions=functions))
    for value, plans in ((before, 1), (after, 2), (before, 2)):
        res = runs.run({name: value})
        t = np.asarray(res.time)
        np.testing.assert_allclose(_z(res), exact(t, value), rtol=1e-10, atol=1e-12)
        assert worked(runs.sim) == plans


def test_a_pulse_moved_is_stopped_on_where_it_now_is(tmp_path, worked):
    """A Gaussian pulse narrower than the solver's step is stopped on at its
    centre, which no switch reads, only the schedule's stops. Moved from 25
    to 30, the plan is worked out again and the run stops on it there: Z
    takes the pulse's whole area, 0.5, in each run."""
    text = _net(
        "0.5*kx/((w/4)*sqrt(_pi))*exp(-((time()-c25)/(w/4))^2)",
        params="    4 kx 1\n    5 w 0.003\n    6 c25 25\n",
    )
    runs = _Runs(tmp_path, text)
    for centre, plans in ((25.0, 1), (30.0, 2), (25.0, 2)):
        res = runs.run({"c25": centre}, t_span=(0.0, 50.0), n_points=3, rtol=1e-10, atol=1e-12)
        assert _z(res)[-1] == pytest.approx(0.5, rel=1e-8)
        assert worked(runs.sim) == plans


def test_a_derived_parameter_pinned_where_a_plan_was_kept_has_a_plan_of_its_own(tmp_path, worked):
    """d = 2c times the switch: dZ/dc = -2·k1 from d on while d follows c,
    and 0 once set_param pins it (issue #188). d pinned at 1.6, the value it
    was derived to in a run whose plan was kept, reads the same parameter
    values as that run, but its schedule's dT/dc is 0, not 2: the plans
    kept are dropped where which derived parameters follow their
    expressions changes. d pinned and moved to 1.75 moves the crossing."""
    text = _net("if(time()>d,k1,0)", params="    4 d 2*c\n").replace("1 c 1.5", "1 c 0.8")
    runs = _Runs(tmp_path, text, columns=("c",))
    steps = (
        ({}, 1.6, 2.0),
        ({"c": 0.85}, 1.7, 2.0),
        ({"d": 1.6}, 1.6, 0.0),
        ({"d": 1.75}, 1.75, 0.0),
    )
    for settings, d, dd_dc in steps:
        res = runs.run(settings)
        assert float(runs.model.get_param("d")) == d
        t = np.asarray(res.time)
        np.testing.assert_allclose(_z(res), 2.0 * np.maximum(t - d, 0.0), rtol=1e-10, atol=1e-12)
        S = np.asarray(res.sensitivities)
        np.testing.assert_allclose(S[:, 1, 0], -2.0 * dd_dc * (t >= d), rtol=0, atol=1e-12)
    assert worked(runs.sim) == 4


def test_each_span_keeps_a_plan_of_its_own(tmp_path, worked):
    """Runs alternating between two spans are each given their span's plan.
    Eight plans are kept: a ninth span's plan takes the place of the
    oldest, whose span is worked out again."""
    runs = _Runs(tmp_path, _net("if(time()>c,k1,0)"))
    spans = [(0.0, 4.0), (0.0, 3.0)] * 2
    for span in spans:
        runs.run(t_span=span)
    assert worked(runs.sim) == 2
    more = [(0.0, 2.0 + 0.25 * i) for i in range(1, 8) if 2.0 + 0.25 * i not in (3.0, 4.0)]
    for span in more:
        runs.run(t_span=span)
    assert worked(runs.sim) == 2 + len(more) == 8
    assert len(runs.sim._held._plans) == _held_engine._PLANS_KEPT
    runs.run(t_span=(0.0, 1.5))
    runs.run(t_span=(0.0, 3.0))
    assert worked(runs.sim) == 9
    runs.run(t_span=(0.0, 4.0))
    assert worked(runs.sim) == 10


def test_a_run_from_where_the_last_ended_has_a_plan_of_its_own(tmp_path, worked):
    """Its span starts at the last run's end: (1, 2] after (0, 1] crosses at
    c = 1.5, which (0, 1] does not."""
    runs = _Runs(tmp_path, _net("if(time()>c,k1,0)"))
    first = runs.run(t_span=(0.0, 1.0), n_points=3)
    second = runs.sim.run(t_span=(1.0, 2.0), n_points=3, start="live", **EXACT)
    assert worked(runs.sim) == 2
    assert list(_z(first)) == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(_z(second), [0.0, 0.0, 1.0], rtol=1e-10, atol=1e-12)


def test_a_span_ending_where_another_ends_has_a_plan_of_its_own(tmp_path, worked):
    """(2, 4] ends where (0, 4] ends, but starts past its crossing at c =
    1.5: from the initial state there, Z = k1·(t - 2) from its first row."""
    runs = _Runs(tmp_path, _net("if(time()>c,k1,0)"))
    runs.run(t_span=(0.0, 4.0))
    res = runs.run(t_span=(2.0, 4.0), n_points=3)
    assert worked(runs.sim) == 2
    np.testing.assert_allclose(_z(res), [0.0, 2.0, 4.0], rtol=1e-10, atol=1e-12)


def test_columns_from_a_plan_kept_are_the_plan_worked_out(tmp_path, worked):
    """The plan of a run with columns holds each crossing's τ = ∂t*/∂p: Z =
    k1·(t - c)⁺, dZ/dc = -k1 after c and dZ/dk1 = (t - c)⁺. τ reads c alone:
    the run reads the jump's f⁻ - f⁺ itself. So moving k2 or k1 keeps the
    plan, and moving c works it out again."""
    runs = _Runs(tmp_path, _net("if(time()>c,k1,0)"), columns=("c", "k1"))
    steps = (({}, 1), ({"k2": 0.5}, 1), ({"k1": 3.0}, 1), ({"c": 2.0}, 2), ({"k1": 2.5}, 2))
    for settings, plans in steps:
        res = runs.run(settings)
        t = np.asarray(res.time)
        c, k1 = runs.values.get("c", 1.5), runs.values.get("k1", 2.0)
        S = np.asarray(res.sensitivities)
        np.testing.assert_allclose(S[:, 1, 0], -k1 * (t >= c), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(S[:, 1, 1], np.maximum(t - c, 0.0), rtol=1e-10, atol=1e-12)
        assert worked(runs.sim) == plans


def test_the_copy_writes_each_parameter_that_differs_once(tmp_path, monkeypatch):
    """kd = 2·k1 times the switch. k1 moved is written, and kd, derived again
    from it on both models, is not; kd pinned on the model given (issue #188)
    is written, and k1 moved under it leaves it pinned; kd written back to
    its expression's value is written, and follows k1 again. u, read by
    nothing, set to NaN is written once: the NaN both hold is not a value
    that differs. After each run both models the held run reads hold what
    the model given holds, and Z is kd·(t - c)⁺. (On main kd was written
    whenever k1 moved.)"""
    from bngsim._held import HeldModel

    written: list[str] = []
    set_param = HeldModel.set_param

    def counted(self, name, value):
        written.append(name)
        return set_param(self, name, value)

    monkeypatch.setattr(HeldModel, "set_param", counted)
    runs = _Runs(tmp_path, _net("if(time()>c,kd,0)", params="    4 kd 2*k1\n    5 u 1\n"))
    runs.run()
    steps = [
        ({"k1": 3.0}, ["k1"], 6.0),
        ({}, [], 6.0),
        ({"kd": 7.0}, ["kd"], 7.0),
        ({"k1": 4.0}, ["k1"], 7.0),
        ({"kd": 8.0}, ["kd"], 8.0),
        ({"k1": 1.0}, ["k1"], 2.0),
        ({"u": float("nan")}, ["u"], 2.0),
        ({}, [], 2.0),
    ]
    for settings, writes, kd in steps:
        written.clear()
        res = runs.run(settings)
        assert written == writes
        t = np.asarray(res.time)
        np.testing.assert_allclose(_z(res), kd * np.maximum(t - 1.5, 0.0), rtol=1e-10, atol=1e-12)
        # The parameters the model given's own: a function's slot holds what
        # its expression last gave, and the held copy's slots follow them.
        src = runs.model._core
        own = ~np.asarray(src.param_is_internal, dtype=bool)
        n = len(own)
        engine = runs.sim._held
        for core in (engine.model._core, engine.held._live):
            flags = np.asarray(core.param_is_expression[:n], dtype=bool)
            assert list(flags[own]) == list(np.asarray(src.param_is_expression, dtype=bool)[own])
            assert (
                core.get_param_values()[:n][own].tobytes() == src.get_param_values()[own].tobytes()
            )


def test_evaluating_some_switches_gives_theirs_of_the_whole_schedule(tmp_path):
    """Each switch is evaluated on its own: the crossings and the overruns
    of the budget of the switches named are those of the whole schedule."""
    model = _load(
        tmp_path,
        _net(
            "if(time()>c,k1,0)+k2*floor(time()/0.01)+k1*floor(time()/c)",
        ),
        "schedule",
    )
    schedule = crossing_schedule(model)
    whole = schedule.evaluate(model._core, 0.0, 4.0, include_non_rhs=True, stop_budget=50)
    ids = sorted({c.switch_id for c in whole.crossings} | {o.switch_id for o in whole.over_budget})
    assert len(ids) == 3
    assert [o.switch_id for o in whole.over_budget]
    for some in ([ids[0]], [ids[1], ids[2]], ids, []):
        part = schedule.evaluate(
            model._core,
            0.0,
            4.0,
            include_non_rhs=True,
            stop_budget=50,
            switch_ids=frozenset(some),
        )
        assert part.crossings == tuple(c for c in whole.crossings if c.switch_id in some)
        assert part.over_budget == tuple(o for o in whole.over_budget if o.switch_id in some)
        assert part.pulses == whole.pulses
