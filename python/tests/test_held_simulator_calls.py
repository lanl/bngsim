"""The Simulator's other calls on the held engine (issue #2489): the calls that read or change
the state, the scans, the batches, and the steady states of a batch.

``Simulator(model, switches="held")`` runs a copy of the model, so a call that wrote on the copy,
or read it between runs, would give a wrong number and no error. Each call is checked here against
a closed form, on a model with a switch on the time, one with a switch on the state and one with
events, and against the previous engine where there is no closed form.
"""

from __future__ import annotations

import contextlib
import math
import pickle
import threading
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _held_engine
from bngsim._exceptions import UsageError

TIGHT = {"rtol": 1e-10, "atol": 1e-12}
SPAN = {"t_span": (0.0, 6.0), "n_points": 13}


# ─── The models, and their closed forms ───────────────────────────────────────


def _net(law: str, params: str = "", x0: str = "x0") -> str:
    return f"""begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
    4 x0 1
{params}end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 X() {x0}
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


NETS = {"time": _net("if(time()<c,k1,0)"), "state": _net("if(Xobs>0.5,k1,0)")}

EVENTS = """model m
  species X, Z; X = 1; Z = 0; k1 = 2; k2 = 0.25; c = 1.5; thr = 0.5;
  J1: -> Z; k1*X;
  J2: X -> ; k2*X;
  at (time > c): X = X + 1;
  at (X < thr): X = 2;
end"""


def _model(kind: str, tmp_path: Path) -> bngsim.Model:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "events":
            return bngsim.Model.from_antimony_string(EVENTS)
        path = tmp_path / f"{kind}.net"
        path.write_text(NETS[kind])
        return bngsim.Model.from_net(str(path))


def _sim(model, columns=(), **kwargs) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(
            model, switches="held", sensitivity_params=list(columns) or None, **kwargs
        )


def _held(kind: str, tmp_path: Path, columns=(), **kwargs) -> bngsim.Simulator:
    return _sim(_model(kind, tmp_path), columns, **kwargs)


P0 = {"c": 1.5, "k1": 2.0, "k2": 0.25, "x0": 1.0, "thr": 0.5}


def exact(kind: str, ts, start=(1.0, 0.0), t0: float = 0.0, **p) -> np.ndarray:
    """X and Z at ``ts``, from ``start`` at ``t0``."""
    p = {**P0, **p}
    c, k1, k2, thr = p["c"], p["k1"], p["k2"], p["thr"]
    x0, z0 = start
    ts = np.asarray(ts, dtype=float)
    if kind == "time":
        z = z0 + k1 * np.clip(np.minimum(ts, c) - t0, 0.0, None)
        return np.column_stack([x0 * np.exp(-k2 * (ts - t0)), z])
    if kind == "state":
        off = t0 + (math.log(x0 / 0.5) / k2 if x0 > 0.5 else 0.0)
        z = z0 + k1 * np.clip(np.minimum(ts, off) - t0, 0.0, None)
        return np.column_stack([x0 * np.exp(-k2 * (ts - t0)), z])
    assert kind == "events"
    # From one fire to the next. Neither trigger stands true at the starts used here.
    out = np.empty((len(ts), 2))
    t, x, z = t0, x0, z0
    due = c if c > t0 else math.inf
    for i, at in enumerate(ts):
        while True:
            low = t + math.log(x / thr) / k2 if x > thr else math.inf
            nxt = min(due, low)
            if nxt >= at:  # both triggers are strict: a row on a crossing is before it
                break
            z += k1 * x * -math.expm1(-k2 * (nxt - t)) / k2
            x = x * math.exp(-k2 * (nxt - t)) + 1.0 if nxt == due else 2.0
            due = math.inf if nxt == due else due
            t = nxt
        out[i] = (
            x * math.exp(-k2 * (at - t)),
            z + k1 * x * -math.expm1(-k2 * (at - t)) / k2,
        )
    return out


def _close(result, want, tol: float = 2e-7) -> None:
    np.testing.assert_allclose(np.asarray(result.species), want, rtol=tol, atol=tol)


KINDS = ["time", "state", "events"]
kinds = pytest.mark.parametrize("kind", KINDS)


# ─── The calls that read and change the state ─────────────────────────────────


@kinds
def test_a_run_starts_from_the_state_set(kind, tmp_path):
    sim = _held(kind, tmp_path)
    sim.run(**SPAN, **TIGHT)
    sim.set_state([3.0, 1.0])
    np.testing.assert_array_equal(sim.get_state(), [3.0, 1.0])
    np.testing.assert_array_equal(sim.model.get_state(), [3.0, 1.0])
    r = sim.run(**SPAN, **TIGHT, start="live")
    _close(r, exact(kind, r.time, (3.0, 1.0)))


@kinds
def test_a_state_set_with_its_time(kind, tmp_path):
    sim = _held(kind, tmp_path)
    sim.set_state([3.0, 1.0], time=1.0)
    assert sim.current_time == 1.0
    r = sim.run_until(6.0, n_points=6, **TIGHT)
    assert r.time[0] == 1.0
    _close(r, exact(kind, r.time, (3.0, 1.0), 1.0))


@kinds
def test_the_state_read_after_a_run_is_its_last_row(kind, tmp_path):
    sim = _held(kind, tmp_path)
    r = sim.run(**SPAN, **TIGHT)
    np.testing.assert_array_equal(sim.get_state(), np.asarray(r.species)[-1])


@kinds
def test_a_step_redone_from_its_saved_state_and_time(kind, tmp_path):
    """The loop of a coupling: a step, back to its start, and the step again at another input."""
    sim = _held(kind, tmp_path)
    first = sim.run_until(1.0, n_points=2, **TIGHT)
    y = sim.get_state()
    tried = sim.run_until(2.5, n_points=4, **TIGHT)
    sim.set_state(y, time=1.0)
    again = sim.run_until(2.5, n_points=4, **TIGHT)
    np.testing.assert_array_equal(np.asarray(tried.species), np.asarray(again.species))
    sim.set_state(y)
    sim.set_time(1.0)
    sim.model.set_param("k1", 5.0)
    r = sim.run_until(6.0, n_points=6, **TIGHT)
    _close(r, exact(kind, r.time, np.asarray(first.species)[-1], 1.0, k1=5.0))


@kinds
def test_the_state_saved_is_the_one_restored(kind, tmp_path):
    sim = _held(kind, tmp_path)
    sim.set_state([3.0, 1.0])
    sim.save_concentrations()
    sim.set_state([2.0, 0.5])
    sim.save_concentrations("other")
    sim.run(**SPAN, **TIGHT, start="live")
    sim.restore_concentrations()
    np.testing.assert_array_equal(sim.get_state(), [3.0, 1.0])
    r = sim.run(**SPAN, **TIGHT)
    _close(r, exact(kind, r.time, (3.0, 1.0)))
    sim.restore_concentrations("other")
    r = sim.run(**SPAN, **TIGHT, start="live")
    _close(r, exact(kind, r.time, (2.0, 0.5)))


@kinds
def test_a_run_from_a_snapshot_is_the_run_again(kind, tmp_path):
    sim = _held(kind, tmp_path)
    sim.run_until(1.0, n_points=2, **TIGHT)
    snap = sim.snapshot()
    want = np.asarray(sim.run_until(6.0, n_points=11, **TIGHT).species)
    sim.intervene({"k1": 7.0, "c": 4.0})
    sim.set_state([9.0, 9.0])
    sim.restore(snap)
    assert sim.current_time == 1.0
    assert sim.model.get_param("k1") == 2.0
    got = sim.run_until(6.0, n_points=11, **TIGHT)
    np.testing.assert_allclose(np.asarray(got.species), want, rtol=1e-12, atol=1e-13)
    sim.restore()  # the stack's
    got = sim.run_until(6.0, n_points=11, **TIGHT)
    _close(got, exact(kind, np.r_[0.0, got.time])[1:])


@kinds
def test_legs_with_an_intervention_between_them(kind, tmp_path):
    sim = _held(kind, tmp_path)
    a = sim.run_until(1.0, n_points=3, **TIGHT)
    _close(a, exact(kind, a.time))
    sim.intervene({"k1": 5.0, "c": 3.25})
    b = sim.run_until(6.0, n_points=11, **TIGHT)
    _close(b, exact(kind, b.time, np.asarray(a.species)[-1], 1.0, k1=5.0, c=3.25))


def test_a_snapshot_keeps_the_execution_that_is_due(tmp_path):
    """The event is triggered at 1 and carried out at 3. The snapshot is taken between them."""
    text = """model m
      species X; X = 1; k = 0.5; J: X -> ; k*X;
      at 2 after (time > 1): X = X + 10;
    end"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = _sim(bngsim.Model.from_antimony_string(text))
    sim.run_until(2.0, n_points=2, **TIGHT)
    snap = sim.snapshot()
    # What the event gives X is worked out where it is triggered, from X(1) = e^-0.5.
    want = (math.exp(-0.5) + 10.0) * math.exp(-0.5)
    for _ in range(2):
        sim.run_until(4.0, n_points=2, **TIGHT)
        assert sim.get_state()[0] == pytest.approx(want, rel=1e-7)
        sim.restore(snap)


# A clock beside a fast species: where a leg ends as T comes to its threshold, at t = 10, T stands
# many roundings short of it, with the event taken. A run that goes on from there takes the event
# again unless it is told where the last one left it.
BESIDE = """model m
  species U, V, G, D, T; U = 1; V = 0; G = 2; D = 3; T = 1; w = 20; k = 0.1; due = 11;
  U' = w*V; V' = -w*U;
  J1: -> T; 1;
  J3: G -> ; 0.1*k*G;
  J2: D -> ; k*D;
  at (T >= due && G > 1): D = D + 10;
end"""


def _at_the_crossing(table: bool = False) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_antimony_string(BESIDE)
        if table:
            model.add_table_function("read_by_nothing", times=[0.0, 1.0], values=[0.0, 1.0])
        sim = _sim(model)
    sim.run_until(10.0, n_points=2, **TIGHT)
    assert sim.get_state()[3] == pytest.approx(3.0 * math.exp(-1.0) + 10.0)
    return sim


@pytest.mark.parametrize("n_since", [1, 12, 70])
def test_a_crossing_a_snapshot_stands_on_is_taken_once(n_since):
    """However many legs are run after the snapshot, a run from it does not take that crossing
    again."""
    sim = _at_the_crossing()
    start = sim.get_state()[3]
    snap = sim.snapshot()
    for t in np.linspace(10.0, 11.0, n_since + 1)[1:]:
        sim.run_until(float(t), n_points=2, **TIGHT)
    for _ in range(2):
        sim.restore(snap)
        sim.run_until(11.0, n_points=2, **TIGHT)
        assert sim.get_state()[3] == pytest.approx(start * math.exp(-0.1), rel=1e-7)


@pytest.mark.parametrize("kept", ["stack", "pickle"])
def test_a_copy_of_a_snapshot_stands_on_the_crossing_too(kept):
    """``restore()`` takes the Simulator's own copy of the last snapshot, here of a model that was
    given a table's data."""
    sim = _at_the_crossing(table=True)
    start = sim.get_state()[3]
    snap = pickle.loads(pickle.dumps(sim.snapshot()))
    sim.run_until(10.5, n_points=2, **TIGHT)
    sim.restore(snap if kept == "pickle" else None)
    sim.run_until(11.0, n_points=2, **TIGHT)
    assert sim.get_state()[3] == pytest.approx(start * math.exp(-0.1), rel=1e-7)


def test_a_crossing_set_time_goes_back_to_is_taken_once():
    """After more legs than eight."""
    sim = _at_the_crossing()
    there = sim.get_state()
    for t in np.linspace(10.0, 11.0, 13)[1:]:
        sim.run_until(float(t), n_points=2, **TIGHT)
    sim.set_state(there, time=10.0)
    sim.run_until(11.0, n_points=2, **TIGHT)
    assert sim.get_state()[3] == pytest.approx(there[3] * math.exp(-0.1), rel=1e-7)


def test_a_scan_from_a_crossing_takes_it_once_at_every_point():
    """Each point starts from the end of a leg that has just taken the event, and the leg after
    the scan goes on from there too."""
    sim = _at_the_crossing()
    start = sim.get_state()[3]
    ks = np.linspace(0.05, 0.5, 70)
    runs = sim.parameter_scan("k", list(ks), t_span=(10.0, 11.0), n_points=2, **TIGHT)
    got = [np.asarray(r.species)[-1, 3] for r in runs]
    np.testing.assert_allclose(got, start * np.exp(-ks), rtol=1e-7)
    assert sim.current_time == 10.0
    sim.run_until(11.0, n_points=2, **TIGHT)
    assert sim.get_state()[3] == pytest.approx(start * math.exp(-0.1), rel=1e-7)


def test_the_tolerance_auto_gives_is_the_live_states(tmp_path):
    sim = _held("time", tmp_path)
    sim.run(**SPAN, **TIGHT)
    sim.set_state([1e-6, 4.0])
    want = bngsim.derive_atol([1e-6, 4.0], 1e-8)
    np.testing.assert_array_equal(sim.auto_atol(), want)
    sim.set_tolerances(rtol=1e-8, atol="auto")
    np.testing.assert_array_equal(sim._atol_vec, want)


def test_a_call_refused_leaves_the_model_as_it_was(tmp_path):
    sim = _held("time", tmp_path)
    a = sim.run_until(1.0, n_points=2, **TIGHT)
    for call in (
        lambda: sim.set_state([1.0, 2.0, 3.0]),
        lambda: sim.set_state([9.0, 9.0], time=math.nan),
        lambda: sim.set_time(math.inf),
        lambda: sim.intervene({"no_such": 1.0}),
        lambda: sim.restore_concentrations("no such label"),
        lambda: sim.run_until(0.5),
        lambda: sim.parameter_scan("no_such", [1.0]),
        lambda: sim.parameter_scan("c", [1.0], reset_to="no such label"),
    ):
        # Each its own, as the previous engine raises it.
        with pytest.raises(Exception):  # noqa: B017
            call()
    assert sim.current_time == 1.0
    np.testing.assert_array_equal(sim.get_state(), np.asarray(a.species)[-1])
    r = sim.run_until(6.0, n_points=6, **TIGHT)
    _close(r, exact("time", r.time))


def test_a_run_that_fails_leaves_the_state_it_started_from(tmp_path):
    """The rate has no value past t = 3, which fails the second leg partway."""
    path = tmp_path / "nan.net"
    path.write_text(_net("if(time()<c,k1,0)+sqrt(3-time())*0"))
    sim = _sim(bngsim.Model.from_net(str(path)))
    a = sim.run_until(1.0, n_points=2, **TIGHT)
    y = np.asarray(a.species)[-1]
    with pytest.raises(bngsim.SimulationError):
        sim.run_until(6.0, n_points=6, **TIGHT)
    np.testing.assert_array_equal(sim.get_state(), y)
    assert sim.current_time == 1.0
    sim.set_state([3.0, 1.0])
    r = sim.run_until(2.5, n_points=4, **TIGHT)
    _close(r, exact("time", r.time, (3.0, 1.0), 1.0))


def test_a_rules_target_is_worth_its_value_at_the_runs_end():
    """``get_param`` of a quantity an assignment rule sets gave the value it had when the model was
    loaded, after a run on the held engine, as the run evaluates the rules of its copy."""
    model = bngsim.Model.from_antimony_string(
        "model m\n species X; X = 1; d = 0.7;\n"
        " V := 3*X; W := piecewise(5, time < 2, 7);\n J: X -> ; d*X;\nend"
    )
    sim = _sim(model)
    assert (model.get_param("V"), model.get_param("W")) == (3.0, 5.0)
    for t in (1.0, 2.0, 5.0):
        last = sim.run_until(t, **TIGHT)
        assert model.get_param("V") == 3.0 * model.get_concentration("X")
        assert model.get_param("V") == pytest.approx(3.0 * math.exp(-0.7 * t), rel=1e-7)
        assert model.get_param("W") == (5.0 if t < 2 else 7.0)
        row = dict(zip(last.expression_names, last.expressions[-1], strict=True))
        assert (row["V"], row["W"]) == (model.get_param("V"), model.get_param("W"))


def test_the_model_is_the_one_given(tmp_path):
    model = _model("time", tmp_path)
    sim = _sim(model)
    assert sim.model is model
    sim.run(**SPAN)
    assert sim.model is model
    assert "Simulator" in repr(sim)


# ─── The scans ────────────────────────────────────────────────────────────────


@kinds
def test_a_scan_of_a_parameter(kind, tmp_path):
    name, values = ("k2", [0.3, 0.5, 1.0]) if kind == "state" else ("c", [0.5, 1.5, 3.25])
    sim = _held(kind, tmp_path)
    before = sim.get_state()
    runs = sim.parameter_scan(name, values, **SPAN, **TIGHT)
    for v, r in zip(values, runs, strict=True):
        assert r.custom_attrs["scan_value"] == v
        _close(r, exact(kind, r.time, **{name: v}))
    np.testing.assert_array_equal(sim.get_state(), before)
    assert sim.model.get_param(name) == P0[name]
    assert sim.current_time == 0.0
    r = sim.run(**SPAN, **TIGHT)
    _close(r, exact(kind, r.time))


@pytest.mark.parametrize("kind", ["time", "state"])
def test_a_scan_of_an_initial_value(kind, tmp_path):
    sim = _held(kind, tmp_path)
    for v, r in zip(
        [0.75, 2.0, 4.0], sim.parameter_scan("x0", [0.75, 2.0, 4.0], **SPAN, **TIGHT), strict=True
    ):
        _close(r, exact(kind, r.time, (v, 0.0)))


@kinds
def test_a_scan_from_a_carried_state_and_from_a_saved_one(kind, tmp_path):
    sim = _held(kind, tmp_path)
    a = sim.run_until(1.0, n_points=2, **TIGHT)
    y = np.asarray(a.species)[-1]
    legs = {"t_span": (1.0, 6.0), "n_points": 6}
    for v, r in zip(
        [1.0, 3.0], sim.parameter_scan("k1", [1.0, 3.0], **legs, **TIGHT), strict=True
    ):
        _close(r, exact(kind, r.time, y, 1.0, k1=v))
    sim.set_state([3.0, 1.0])
    sim.save_concentrations("dosed")
    sim.set_state(y)
    for v, r in zip(
        [1.0, 3.0],
        sim.parameter_scan("k1", [1.0, 3.0], reset_to="dosed", **SPAN, **TIGHT),
        strict=True,
    ):
        _close(r, exact(kind, r.time, (3.0, 1.0), k1=v))
    np.testing.assert_array_equal(sim.get_state(), y)
    assert sim.current_time == 1.0


@kinds
def test_a_scan_whose_hook_doses_each_point(kind, tmp_path):
    sim = _held(kind, tmp_path)
    names = list(sim.model.species_names)
    dosed = []

    def dose(model, value):
        dosed.append(model is sim.model)
        model.set_concentration(names[0], value)

    values = [2.0, 3.0]
    runs = sim.parameter_scan("k1", values, on_point=dose, **SPAN, **TIGHT)
    assert all(dosed)
    for v, r in zip(values, runs, strict=True):
        _close(r, exact(kind, r.time, (v, 0.0), k1=v))


@kinds
def test_each_point_of_a_continuation_starts_where_the_last_ended(kind, tmp_path):
    sim = _held(kind, tmp_path)
    start = (1.0, 0.0)
    values = [1.0, 2.0, 3.0]
    legs = {"t_span": (0.0, 1.0), "n_points": 3}
    for v, r in zip(values, sim.bifurcate("k1", values, **legs, **TIGHT), strict=True):
        _close(r, exact(kind, r.time, start, k1=v))
        start = tuple(np.asarray(r.species)[-1])
    np.testing.assert_array_equal(sim.get_state(), [1.0, 0.0])


@pytest.mark.parametrize("kind", ["time", "state"])
def test_a_scan_with_columns_goes_on_from_the_carried_ones(kind, tmp_path):
    """The columns of Z from t = 0: the scan starts at 1 from the first leg's end, and its columns
    from that leg's. dX/dk2 = -t X, and of Z the switch's time moves with k2 where it is on X."""
    sim = _held(kind, tmp_path, columns=["k1", "k2"])
    sim.run_until(1.0, n_points=2, **TIGHT)
    legs = {"t_span": (1.0, 6.0), "n_points": 6}
    for call in (sim.parameter_scan, sim.bifurcate):
        for v, r in zip([1.25, 4.5], call("c", [1.25, 4.5], **legs, **TIGHT), strict=True):
            if call == sim.bifurcate and v != 1.25:
                continue  # the second point of a continuation goes on from the first's end
            t = np.asarray(r.time)
            s = np.asarray(r.sensitivities)
            np.testing.assert_allclose(s[:, 0, 1], -t * np.exp(-0.25 * t), rtol=1e-6)
            off = v if kind == "time" else math.log(2.0) / 0.25
            np.testing.assert_allclose(s[:, 1, 0], np.minimum(t, off), rtol=1e-6)
            moved = 0.0 if kind == "time" else -2.0 * math.log(2.0) / 0.25**2
            np.testing.assert_allclose(s[:, 1, 1], np.where(t >= off, moved, 0.0), atol=1e-6)


@kinds
def test_a_scan_that_fails_partway_leaves_the_model_as_it_was(kind, tmp_path):
    sim = _held(kind, tmp_path)
    a = sim.run_until(1.0, n_points=2, **TIGHT)

    def fails(model, value):
        if value == 3.0:
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        sim.parameter_scan("k1", [1.0, 3.0], on_point=fails, t_span=(1.0, 6.0), n_points=2)
    np.testing.assert_array_equal(sim.get_state(), np.asarray(a.species)[-1])
    assert (sim.current_time, sim.model.get_param("k1")) == (1.0, 2.0)
    r = sim.run_until(6.0, n_points=6, **TIGHT)
    _close(r, exact(kind, np.r_[0.0, r.time])[1:])


def test_replicates_are_refused_as_for_any_ode_model(tmp_path):
    messages = []
    for switches in ("live", "held"):
        sim = bngsim.Simulator(_model("time", tmp_path), switches=switches)
        with pytest.raises(UsageError) as e:
            sim.run_replicates(2, t_span=(0, 1), n_points=2)
        messages.append((e.value.code, str(e.value)))
    assert messages[0] == messages[1]
    assert messages[1][0] == "usage.method_unsupported"


# ─── The batches ──────────────────────────────────────────────────────────────

workers = pytest.mark.parametrize("n", [None, 4], ids=["one", "four"])


def _rows(kind: str) -> list[dict[str, float]]:
    rng = np.random.default_rng(2489)
    names = {"time": ("c", "k1", "k2", "x0"), "state": ("k1", "k2", "x0")}
    lows = {"c": 0.2, "k1": 0.5, "k2": 0.1, "x0": 0.8}
    highs = {"c": 7.0, "k1": 4.0, "k2": 0.9, "x0": 4.0}
    return [
        {n: float(rng.uniform(lows[n], highs[n])) for n in names.get(kind, ("c", "k1", "k2"))}
        for _ in range(24)
    ]


@contextlib.contextmanager
def _engines_built(monkeypatch):
    built: list[int] = []
    init = _held_engine.HeldEngine.__init__

    def counted(self, *args, **kwargs):
        built.append(1)
        init(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_held_engine.HeldEngine, "__init__", counted)
        yield built


@workers
@kinds
def test_a_batch_runs_each_row_at_its_own_values(kind, n, tmp_path, monkeypatch):
    sim = _held(kind, tmp_path)
    rows = _rows(kind)
    with _engines_built(monkeypatch) as built:
        runs = sim.run_batch(params=rows, num_processors=n, **SPAN, **TIGHT)
    assert not built  # the rows share this Simulator's analysis
    for row, r in zip(rows, runs, strict=True):
        _close(r, exact(kind, r.time, (row.get("x0", 1.0), 0.0), **row))
    # The model is as the batch found it.
    np.testing.assert_array_equal(sim.get_state(), [1.0, 0.0])
    r = sim.run(**SPAN, **TIGHT)
    _close(r, exact(kind, r.time))


@workers
@kinds
def test_a_row_is_the_run_of_its_own_to_the_bit(kind, n, tmp_path):
    """Whatever rows a worker ran before it."""
    rows = _rows(kind)
    runs = _held(kind, tmp_path).run_batch(params=rows, num_processors=n, atol="auto", **SPAN)
    alone = [_held(kind, tmp_path).run_batch(params=[row], atol="auto", **SPAN)[0] for row in rows]
    spec = bngsim.ExactAtol(1e-9)
    single = _held(kind, tmp_path).run_batch(params=rows, num_processors=n, atol=spec, **SPAN)
    for i, row in enumerate(rows):
        model = _model(kind, tmp_path)
        model.set_params(row)
        model.reset()
        own = _sim(model).run(**SPAN, atol=spec)
        np.testing.assert_array_equal(np.asarray(single[i].species), np.asarray(own.species))
        # "auto" is read from every row's start, so a row alone can be held to another tolerance.
        np.testing.assert_allclose(
            np.asarray(runs[i].species), np.asarray(alone[i].species), rtol=1e-6, atol=1e-6
        )


def _pivots_in_two_orders(tmp_path, n: int = 20) -> Path:
    """``n`` rings E -> P -> Q -> E of three species, Q turning into E at a rate of 1e14, so that
    the sparse solver starts a run in one pivot order and ends it in another."""
    pairs = []
    for i in range(n):
        e, p, q, q_next = 3 * i + 1, 3 * i + 2, 3 * i + 3, 3 * ((i + 1) % n) + 3
        pairs += [f"{e} {e},{p} k", f"{e} 0 d", f"{p} 0 d", f"{p} {p},{q} e"]
        pairs += [f"{p} {p},{q_next} e", f"{q} {e} M", f"0 {e} on"]
    path = tmp_path / "rings.net"
    path.write_text(
        "begin parameters\n    1 c 1.5\n    2 k 10\n    3 d 0.5\n    4 e 0.1\n    5 M 1e14\n"
        "end parameters\nbegin functions\n    1 on() if(time()<c,0,1)\nend functions\n"
        "begin species\n"
        + "".join(f"    {i + 1} S{i}() {1.0 if i % 3 == 0 else 0.0}\n" for i in range(3 * n))
        + "end species\nbegin reactions\n"
        + "".join(f"    {i + 1} {pair}\n" for i, pair in enumerate(pairs))
        + "end reactions\n"
    )
    return path


@pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")
@workers
def test_a_row_does_not_turn_on_the_rows_its_worker_ran_before(n, tmp_path):
    """The sparse solver went on from the pivots the last row ended with, so a row's last digits
    were those of the rows before it, which differ from call to call on several threads."""
    path = _pivots_in_two_orders(tmp_path)
    span = {"t_span": (0.0, 5.0), "n_points": 11, "atol": bngsim.ExactAtol(1e-9)}
    rows = [{}, {"c": 1.0}, {"M": 1.0, "c": 2.0}, {"c": 1.0}, {}, {"c": 2.5}]

    def batch(rows, **kwargs):
        return _sim(bngsim.Model.from_net(str(path))).run_batch(params=rows, **kwargs, **span)

    alone = [batch([row])[0] for row in rows]
    assert alone[0].solver_stats["linear_solver"] == 1  # the sparse one
    sim = _sim(bngsim.Model.from_net(str(path)))
    for order in ([0, 1, 2, 3, 4, 5], [5, 3, 1, 4, 2, 0]):
        runs = sim.run_batch(params=[rows[i] for i in order], num_processors=n, **span)
        for i, r in zip(order, runs, strict=True):
            np.testing.assert_array_equal(np.asarray(r.species), np.asarray(alone[i].species))


@workers
def test_a_row_on_a_repeating_schedule_takes_the_runs_own_steps(n):
    """The SBML loader bounds the step of a model that reads a sawtooth of the time, so that
    the previous engine steps over none of its edges. The held engine stops on each, and
    a run is given no bound; the rows of a batch were, and took more steps than the run."""
    model = bngsim.Model.from_antimony_string(
        "model m\n species X; X = 1; k = 2; d = 0.7; P = 0.5;\n"
        " phase := time/P - floor(time/P);\n J1: -> X; k*phase;\n J2: X -> ; d*X;\nend"
    )
    assert model._periodic_disc_max_step
    run = _sim(model).run(**SPAN)
    model.reset()
    for row in _sim(model).run_batch(params=[{}, {}], num_processors=n, **SPAN):
        np.testing.assert_array_equal(row.species, run.species)
        assert row.solver_stats["n_steps"] == run.solver_stats["n_steps"]
        assert row.record["run"]["max_step"] is None
    model.reset()
    (row,) = _sim(model).run_batch(params=[{}], max_step=0.01, **SPAN)
    assert row.record["run"]["max_step"] == 0.01
    # X' = 2*phase - 0.7*X, one period at a time.
    d, x, want = 0.7, 1.0, [1.0]
    for _ in range(12):  # phase rises from 0 to 1 at slope 2 over each half unit
        a = 2 * 2.0 / d  # the particular solution a*s + b, s the time into the period
        b = -a / d
        x = a * 0.5 + b + (x - b) * math.exp(-d * 0.5)
        want.append(x)
    np.testing.assert_allclose(run.species[:, 0], want, rtol=1e-6)


@workers
@pytest.mark.parametrize("kind", ["time", "state"])
def test_a_batch_with_columns(kind, n, tmp_path):
    sim = _held(kind, tmp_path, columns=["c", "k1", "k2", "x0"])
    rows = _rows(kind)[:8]
    for row, r in zip(
        rows, sim.run_batch(params=rows, num_processors=n, **SPAN, **TIGHT), strict=True
    ):
        t = np.asarray(r.time)
        p = {**P0, **row}
        off = p["c"] if kind == "time" else math.log(p["x0"] / 0.5) / p["k2"]
        after = t >= off
        s = np.asarray(r.sensitivities)
        x = p["x0"] * np.exp(-p["k2"] * t)
        np.testing.assert_allclose(s[:, 0, 2], -t * x, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s[:, 0, 3], x / p["x0"], rtol=1e-6)
        of_off = (
            [1.0, 0.0, 0.0, 0.0]
            if kind == "time"
            else [0.0, 0.0, -off / p["k2"], 1.0 / (p["x0"] * p["k2"])]
        )
        for j, d in enumerate(of_off):
            own = np.minimum(t, off) if j == 1 else 0.0
            np.testing.assert_allclose(
                s[:, 1, j], own + np.where(after, p["k1"] * d, 0.0), rtol=1e-6, atol=1e-6
            )


@workers
def test_a_row_that_pins_a_derived_parameter(n, tmp_path):
    """``kd = 2*k1`` is the rate, and a row may write it. The column of k1 is then 0 on that row,
    and the rows beside it follow k1."""
    path = tmp_path / "derived.net"
    path.write_text(_net("if(time()<c,kd,0)", params="    5 kd 2*k1\n"))
    model = bngsim.Model.from_net(str(path))
    rows = [{"k1": 1.0}, {"kd": 5.0}, {"k1": 3.0, "c": 2.25}, {"kd": 7.0, "k1": 9.0}, {}]
    rate = [2.0, 5.0, 6.0, 7.0, 4.0]
    slope = [2.0, 0.0, 2.0, 0.0, 2.0]
    offs = [1.5, 1.5, 2.25, 1.5, 1.5]
    for columns in ((), ("k1", "c")):
        sim = _sim(model, columns)
        runs = sim.run_batch(params=rows, num_processors=n, **SPAN, **TIGHT)
        for r, k, off, d in zip(runs, rate, offs, slope, strict=True):
            t = np.asarray(r.time)
            np.testing.assert_allclose(np.asarray(r.species)[:, 1], k * np.minimum(t, off))
            if columns:
                s = np.asarray(r.sensitivities)
                np.testing.assert_allclose(s[:, 1, 0], d * np.minimum(t, off), atol=1e-7)
                np.testing.assert_allclose(s[-1, 1, 1], k, rtol=1e-7)


@workers
def test_a_batch_starts_its_rows_from_the_initial_conditions(n, tmp_path):
    """And not from where the last run, or a write, left the model, which it leaves there."""
    sim = _held("time", tmp_path)
    sim.run(**SPAN, **TIGHT)
    sim.set_state([5.0, 5.0])
    with pytest.warns(UserWarning, match="starts every point from the model's initial conditions"):
        runs = sim.run_batch(params=[{"c": 2.0}, {"c": 3.0}], num_processors=n, **SPAN, **TIGHT)
    for c, r in zip((2.0, 3.0), runs, strict=True):
        _close(r, exact("time", r.time, c=c))
    np.testing.assert_array_equal(sim.get_state(), [5.0, 5.0])
    stacked = _held("time", tmp_path).run_batch(
        params=[{"c": 2.0}, {"c": 3.0}], squeeze=True, **SPAN
    )
    assert np.asarray(stacked.species).shape == (2, 13, 2)


@workers
def test_a_row_that_fails_does_not_touch_the_rows_beside_it(n, tmp_path):
    """The law has no value past t = c when k1 < 0. The batch names the row, and a batch after it
    is not moved by it."""
    path = tmp_path / "fails.net"
    path.write_text(_net("if(time()<c,k1,sqrt(k1)*0)"))
    sim = _sim(bngsim.Model.from_net(str(path)))
    with pytest.raises(bngsim.SimulationError) as e:
        sim.run_batch(params=[{"c": 2.0}, {"k1": -1.0}, {"c": 3.0}], num_processors=n, **SPAN)
    assert str(e.value).count("Batch simulation 1 failed: ") == 1
    runs = sim.run_batch(params=[{"c": 2.0}, {"c": 3.0}], num_processors=n, **SPAN, **TIGHT)
    for c, r in zip((2.0, 3.0), runs, strict=True):
        _close(r, exact("time", r.time, c=c))


@workers
def test_small_batches_one_after_another(n, tmp_path, monkeypatch):
    """As a fit makes them: the settings and the model's parameters are the call's."""
    sim = _held("time", tmp_path)
    with _engines_built(monkeypatch) as built:
        for i, k2 in enumerate((0.25, 0.5, 0.75)):
            sim.model.set_param("k2", k2)
            sim.set_tolerances(rtol=1e-6 / 10**i, atol=1e-12)
            (r,) = sim.run_batch(params=[{"c": 1.0 + i}], num_processors=n, **SPAN)
            _close(r, exact("time", r.time, k2=k2, c=1.0 + i), tol=1e-4 / 10**i)
    assert not built


def test_the_workers_are_kept_from_call_to_call(tmp_path, monkeypatch):
    """One was, and each call of several threads cloned the held copy again for the others: 4 s a
    call on BIOMD0000000628, whose rows take 5 ms."""
    sim = _held("time", tmp_path)
    made: list[int] = []
    another = _held_engine.HeldEngine.another

    def counted(self):
        made.append(1)
        return another(self)

    monkeypatch.setattr(_held_engine.HeldEngine, "another", counted)
    together = threading.Barrier(4, timeout=60)
    row = type(sim)._run_batch_row

    def all_at_once(self, *args, **kwargs):
        together.wait()
        return row(self, *args, **kwargs)

    monkeypatch.setattr(type(sim), "_run_batch_row", all_at_once)
    for _ in range(3):
        sim.run_batch(params=[{"c": 1.0 + i} for i in range(8)], num_processors=4, **SPAN)
    assert len(made) == 4
    # The sensitivities compile code of their own, for which the workers are made again, once.
    for _ in range(3):
        sim.compute_all_sensitivities(params=["c", "k1", "k2"], chunk_size=1, n_workers=3, **SPAN)
    assert len(made) <= 7


# ─── The sensitivities in chunks ──────────────────────────────────────────────


@workers
@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("kind", ["time", "state"])
def test_all_the_sensitivities(kind, size, n, tmp_path, monkeypatch):
    sim = _held(kind, tmp_path)
    sim.set_state([3.0, 0.0])
    names = ["c", "k1", "k2"]
    with _engines_built(monkeypatch) as built:
        r = sim.compute_all_sensitivities(
            params=names, chunk_size=size, n_workers=n, **SPAN, **TIGHT
        )
    assert not built
    t = np.asarray(r.time)
    _close(r, exact(kind, t, (3.0, 0.0)))
    s = np.asarray(r.sensitivities)
    off = 1.5 if kind == "time" else math.log(6.0) / 0.25
    np.testing.assert_allclose(s[:, 0, 2], -t * 3.0 * np.exp(-0.25 * t), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(s[:, 1, 1], np.minimum(t, off), rtol=1e-6)
    want = np.where(t >= off, 2.0, 0.0) if kind == "time" else np.zeros_like(t)
    np.testing.assert_allclose(s[:, 1, 0], want, atol=1e-6)
    np.testing.assert_array_equal(sim.get_state(), [3.0, 0.0])


@workers
def test_all_the_sensitivities_are_the_runs_own(n, tmp_path):
    """On the model with events, against a run over the same columns at once."""
    names = ["c", "k1", "k2", "thr"]
    span = {"t_span": (0.0, 9.0), "n_points": 19}
    want = _held("events", tmp_path, columns=names).run(**span, **TIGHT)
    sim = _held("events", tmp_path)
    sim.model.set_param("k1", 7.0)
    sim.model.set_param("k1", 2.0)
    got = sim.compute_all_sensitivities(params=names, chunk_size=1, n_workers=n, **span, **TIGHT)
    np.testing.assert_allclose(
        np.asarray(got.sensitivities), np.asarray(want.sensitivities), rtol=1e-5, atol=1e-6
    )
    assert np.abs(np.asarray(want.sensitivities)).max(axis=(0, 1)).min() > 0.1


# ─── The steady states of a batch ─────────────────────────────────────────────

#: X' = s + k x0 - k2 X, with s one of two rates by X > c: two states to rest at.
BISTABLE = """begin parameters
    1 low 1
    2 high 8
    3 c 3
    4 k2 1
    5 x0 0.5
end parameters
begin functions
    1 f() if(Xobs>c,high,low)
end functions
begin species
    1 X() x0
end species
begin reactions
    1 0 1 f
    2 1 0 k2
end reactions
begin groups
    1 Xobs 1
end groups
"""


def _bistable(tmp_path: Path) -> bngsim.Model:
    path = tmp_path / "bistable.net"
    path.write_text(BISTABLE)
    return bngsim.Model.from_net(str(path))


@workers
def test_each_entry_rests_where_its_own_start_and_values_lead(n, tmp_path, monkeypatch):
    sim = _sim(_bistable(tmp_path))
    rows = [
        {"x0": 0.5},
        {"x0": 5.0},
        {"x0": 5.0, "high": 20.0},
        {"low": 6.0},
        {"x0": 5.0, "k2": 2.0},
    ]
    #                                                     low = 6 passes 3 and goes on to 8.
    rests = [1.0, 8.0, 20.0, 8.0, 4.0]
    with _engines_built(monkeypatch) as built:
        found = sim.steady_state_batch(rows, n_workers=n)
    assert not built
    for r, want in zip(found, rests, strict=True):
        assert r.converged
        assert float(np.asarray(r.concentrations)[0]) == pytest.approx(want, rel=1e-6)
    np.testing.assert_array_equal(sim.get_state(), [0.5])
    states = [[0.1], [2.9], [3.1], [30.0]]
    found = sim.steady_state_batch(states=states, n_workers=n)
    got = [float(np.asarray(r.concentrations)[0]) for r in found]
    np.testing.assert_allclose(got, [1.0, 1.0, 8.0, 8.0], rtol=1e-6)


@workers
def test_the_steady_states_of_a_model_with_a_switch(n, tmp_path):
    roots = _sim(_bistable(tmp_path)).steady_states(n_starts=40, n_workers=n)
    np.testing.assert_allclose(np.sort(np.asarray(roots.states)[:, 0]), [1.0, 8.0], rtol=1e-6)


@workers
def test_the_steady_states_with_no_switch_are_todays(n, tmp_path):
    """The Gardner toggle: two states to rest at and the saddle between them."""
    text = """model t
      species U, V; U = 1; V = 0; a = 10; b = 10; n = 2; m = 2;
      J1: -> U; a/(1+V^n); J2: U -> ; U; J3: -> V; b/(1+U^m); J4: V -> ; V;
    end"""
    found = {}
    for switches in ("live", "held"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches=switches)
            found[switches] = np.asarray(sim.steady_states(n_starts=60, n_workers=n).states)
    assert len(found["live"]) == 3
    np.testing.assert_array_equal(found["live"], found["held"])


# ─── A model with no species ──────────────────────────────────────────────────


@workers
def test_a_model_with_no_species(n):
    model = bngsim.Model.from_antimony_string(
        "model m\n p = 1; q := piecewise(2, time > 1, 1)*p*time\nend"
    )
    sim = _sim(model)
    span = {"t_span": (0.0, 2.0), "n_points": 5}
    one = np.array([0.0, 0.5, 1.0, 3.0, 4.0])
    for p, r in zip(
        (1.0, 3.0),
        sim.run_batch(params=[{"p": 1.0}, {"p": 3.0}], num_processors=n, **span),
        strict=True,
    ):
        np.testing.assert_array_equal(r.expressions["q"], p * one)
    for p, r in zip((2.0, 5.0), sim.parameter_scan("p", [2.0, 5.0], **span), strict=True):
        np.testing.assert_array_equal(r.expressions["q"], p * one)
    assert sim.get_state().shape == (0,)
    snap = sim.snapshot()
    sim.run_until(2.0, n_points=5)
    sim.restore(snap)
    np.testing.assert_array_equal(sim.run_until(2.0, n_points=5).expressions["q"], one)


def test_an_error_about_the_simulator_calls_it_what_the_caller_built():
    sim = _sim(bngsim.Model.from_antimony_string("species A = 1; J: A -> ; k*A; k = 1"))
    with pytest.raises(AttributeError, match="^'Simulator' object has no attribute 'simulate'"):
        sim.simulate(0, 10)
    with pytest.raises(AttributeError, match="^'Simulator' object has no attribute"):
        sim.no_such_setting = 1
