"""A held Simulator of a model's clone starts from what the first one made (issue #2489).

``Simulator(model, switches="held")`` makes a held copy of the model, its crossing schedule, its
Jacobian and its compiled code. A fit clones one prepared model for every simulation, and made
all of these again each time: 1.5 s for each on BIOMD0000000628, many times what the run takes.
They are kept on the model now, and a clone has them too. What must not follow from the first
model is where it stood and what was set on it, so each run here is compared, to the last bit,
with that of a model loaded afresh, and with a closed form where there is one.
"""

from __future__ import annotations

import gc
import threading
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _held, _held_engine, _jacobian, _simulator
from bngsim._exceptions import NotSupportedError

SPAN = {"t_span": (0.0, 6.0), "n_points": 13, "rtol": 1e-10, "atol": 1e-12}

# kd follows k2 until it is set, and a table gives Z's rate beside the switch on the time.
NET = """begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
    4 kd 2*k2
    5 x0 1
end parameters
begin functions
    1 f() if(time()<c,k1,0)
    2 g() if(Xobs>0.5,kd,k2)
end functions
begin species
    1 X() x0
    2 Z() 0
end species
begin reactions
    1 0 2 f
    2 1 0 g
end reactions
begin groups
    1 Xobs 1
    2 Zobs 2
end groups
"""

EVENTS = """model m
  compartment v = 2; species X in v, Z in v; X = 1; Z = 0;
  k1 = 2; k2 = 0.25; kd = 2*k2; c = 1.5; thr = 0.5;
  J1: -> Z; v*k1*X;
  J2: X -> ; v*kd*X;
  at (time > c): X = X + 1;
  at (X < thr): X = 2;
end"""
DELAYED = EVENTS.replace("thr = 0.5;", "thr = 0.5; lag = 0.4;").replace(
    "at (X < thr)", "at lag after (X < thr)"
)

# No switch, event or table.
PLAIN = NET.replace("if(time()<c,k1,0)", "k1*exp(-c*time())").replace("if(Xobs>0.5,kd,k2)", "kd")

# An event, and no switch: its trigger is true throughout.
ALWAYS = EVENTS.replace("(time > c)", "(true), t0=false").replace("  at (X < thr): X = 2;\n", "")

KINDS = ["net", "plain", "events", "delayed"]
kinds = pytest.mark.parametrize("kind", KINDS)


def _model(kind: str, tmp_path: Path) -> bngsim.Model:
    texts = {"events": EVENTS, "delayed": DELAYED, "always": ALWAYS}
    if kind in texts:
        return bngsim.Model.from_antimony_string(texts[kind])
    path = tmp_path / "m.net"
    path.write_text(NET if kind == "net" else PLAIN)
    return bngsim.Model.from_net(str(path))


def _with_a_table(tmp_path: Path) -> bngsim.Model:
    """Z' is the table, 1 throughout."""
    (tmp_path / "f.tfun").write_text("# time f\n0 1\n6 1\n")
    path = tmp_path / "t.net"
    path.write_text(NET.replace("if(time()<c,k1,0)", "tfun('f.tfun', time)"))
    return bngsim.Model.from_net(str(path))


def _sim(model, columns=(), **kwargs) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(
            model, switches="held", sensitivity_params=list(columns) or None, **kwargs
        )


def _same(a, b) -> None:
    records = [{**x.record, "run": {**x.record["run"], "wall_time_s": 0}} for x in (a, b)]
    assert records[0] == records[1]
    np.testing.assert_array_equal(np.asarray(a.time), np.asarray(b.time))
    np.testing.assert_array_equal(np.asarray(a.species), np.asarray(b.species))
    np.testing.assert_array_equal(np.asarray(a.observables), np.asarray(b.observables))
    np.testing.assert_array_equal(np.asarray(a.expressions), np.asarray(b.expressions))
    if a.sensitivities is not None or b.sensitivities is not None:
        np.testing.assert_array_equal(np.asarray(a.sensitivities), np.asarray(b.sensitivities))


@pytest.fixture
def made(monkeypatch):
    """What has been worked out from a model's texts: each held copy, Jacobian and code."""
    calls: list[str] = []

    def counted(module, name):
        was = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            return was(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    counted(_held, "held_model")
    counted(_held_engine, "_schedule_of")
    counted(_simulator, "prepare_model_codegen_artifact")
    counted(_jacobian, "attach_functional_jacobian")
    return calls


# ─── Nothing is made twice ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kind", "columns"),
    [(k, c) for k in KINDS for c in ((), ("k1", "k2")) if not (k == "delayed" and c)],
)
def test_a_clones_simulator_makes_nothing_again(kind, columns, tmp_path, made):
    model = _model(kind, tmp_path)
    _sim(model, columns)
    assert {"held_model", "_schedule_of", "prepare_model_codegen_artifact"} <= set(made)
    made.clear()
    for of in (model.clone(), model.clone().clone(), model):
        _sim(of, columns).run(**SPAN)
    assert made == []


def test_the_code_of_a_run_with_columns_is_kept_for_the_next(tmp_path, made):
    """A plain run's code has no sensitivity right-hand side, so the first run with columns
    builds its own, and only the first."""
    model = _model("net", tmp_path)
    _sim(model)
    _sim(model, ["k1"])
    made.clear()
    _sim(model.clone(), ["k2"]).run(**SPAN)
    _sim(model.clone()).run(**SPAN)
    assert made == []


def test_a_pinned_clones_code_is_built_once(tmp_path, made):
    """The code of the sensitivities holds a derived parameter's chain rule, or does not where it
    is pinned."""
    model = _model("net", tmp_path)
    _sim(model)
    clone = model.clone()
    clone.set_param("kd", 1.1)
    made.clear()
    _sim(clone, ["k2"]).run(**SPAN)
    assert made.count("prepare_model_codegen_artifact") == 1


@pytest.mark.parametrize("codegen", [None, False])
def test_new_data_in_a_table_is_written_in_once(codegen, tmp_path, made):
    first = _with_a_table(tmp_path)
    _sim(first, codegen=codegen)
    clone = first.clone()
    clone.add_table_function("f", times=[0.0, 6.0], values=[3.0, 3.0])
    made.clear()
    _sim(clone, codegen=codegen)
    _sim(clone.clone(), codegen=codegen)
    assert made.count("held_model") == 1


# ─── A clone runs as itself ───────────────────────────────────────────────────


def _as_it_is(model) -> None:
    pass


def _values(model) -> None:
    model.set_params({"c": 2.25, "k1": 0.75, "k2": 0.4})


def _pinned(model) -> None:
    model.set_param("kd", 1.1)


def _pinned_and_freed(model) -> None:
    model.set_param("kd", 1.1)
    model.set_param("k2", 0.3)
    model.set_param("kd", 0.6)  # what its expression gives, so it follows it again


def _pinned_at_its_own_value(model) -> None:
    model.set_param("kd", 1.1)
    model.set_param("k2", 0.55)


def _state(model) -> None:
    model.set_state([3.0, 0.5])


def _saved(model) -> None:
    model.set_state([3.0, 0.5])
    model.save_concentrations()
    model.reset()


def _part_way(model) -> None:
    columns = ("k1", "k2", "c") if "lag" not in model.param_names else ()
    _sim(model, columns).run(t_span=(0.0, 1.7), n_points=4)


SET = [
    _as_it_is,
    _values,
    _pinned,
    _pinned_and_freed,
    _pinned_at_its_own_value,
    _state,
    _saved,
    _part_way,
]
settings = pytest.mark.parametrize("change", SET, ids=lambda f: f.__name__.strip("_"))


@settings
@pytest.mark.parametrize(
    ("kind", "columns"),
    [(k, c) for k in KINDS for c in ((), ("k1", "k2", "c")) if not (k == "delayed" and c)],
)
def test_a_changed_clone_runs_as_a_model_loaded_afresh(kind, change, columns, tmp_path):
    first = _model(kind, tmp_path)
    _sim(first, columns).run(**SPAN)
    first.reset()
    clone = first.clone()
    fresh = _model(kind, tmp_path)
    change(clone)
    change(fresh)
    fresh._held_kept = None  # one of the changes runs it
    span = dict(SPAN)
    if change is _part_way:
        span |= {"t_span": (1.7, 6.0), "carry_sensitivities": bool(columns)}
    _same(_sim(clone, columns).run(**span), _sim(fresh, columns).run(**span))
    np.testing.assert_array_equal(clone.get_state(), fresh.get_state())


@kinds
@settings
def test_a_clone_of_a_changed_model_runs_as_itself(kind, change, tmp_path):
    """The other way round: what was set on the first model is not on what is kept."""
    first = _model(kind, tmp_path)
    clone = first.clone()
    change(first)
    columns = ["k2"] if kind != "delayed" else []
    _sim(first, columns)
    clone._held_kept = first._held_kept  # as a clone of the first, put back as it was loaded
    _same(_sim(clone, columns).run(**SPAN), _sim(_model(kind, tmp_path), columns).run(**SPAN))


def test_the_columns_of_a_pinned_clone(tmp_path):
    """X' = -kd X down to 0.5, then -k2 X. With kd pinned, the row there still reads k2, and the
    rows before it do not; the first model's kd = 2 k2 gave both a column."""
    first = _model("net", tmp_path)
    _sim(first, ["k2"])
    clone = first.clone()
    clone.set_param("kd", 0.7)
    clone.set_param("k2", 0.3)
    r = _sim(clone, ["k2"]).run(**SPAN)
    t = np.asarray(r.time)
    crossed = np.log(2.0) / 0.7
    x = np.where(t < crossed, np.exp(-0.7 * t), 0.5 * np.exp(-0.3 * (t - crossed)))
    dx = np.where(t < crossed, 0.0, -(t - crossed) * x)
    np.testing.assert_allclose(np.asarray(r.species)[:, 0], x, atol=1e-8)
    np.testing.assert_allclose(np.asarray(r.sensitivities)[:, 0, 0], dx, atol=1e-6)


@pytest.mark.parametrize("kind", [*KINDS, "always"])
def test_a_clones_switches_are_asked_about_on_a_copy_of_its_own(kind, tmp_path):
    """The run is on the one copy, and its switches are asked about on another. A model with none
    has no use for the second, and each copy takes as long to make as a clone does."""
    first = _model(kind, tmp_path)
    _sim(first)
    held = _sim(first.clone())._held.held
    assert (held._live is held.model._core) == (kind == "plain")


def test_neither_model_moves_the_other(tmp_path):
    first = _model("events", tmp_path)
    sim = _sim(first)
    whole = sim.run(**SPAN)
    first.reset()
    clone = first.clone()
    clone.set_param("k1", 7.0)
    other = _sim(clone)
    other.run(t_span=(0.0, 2.0), n_points=3)
    _same(sim.run(**SPAN), whole)
    assert first.get_param("k1") == 2.0


def test_a_clone_with_other_data_in_a_table_reads_it(tmp_path):
    """The held copy has the table's data written into its laws."""
    first = _with_a_table(tmp_path)
    _sim(first).run(**SPAN)
    first.reset()
    clone = first.clone()
    clone.add_table_function("f", times=[0.0, 6.0], values=[3.0, 3.0])
    for model, rate in ((clone, 3.0), (first, 1.0), (clone.clone(), 3.0), (first.clone(), 1.0)):
        model.reset()
        z = np.asarray(_sim(model).run(**SPAN).species)[:, 1]
        np.testing.assert_allclose(z, rate * np.linspace(0, 6, 13), atol=1e-8)


def test_a_clone_asked_for_no_compiled_code_gets_none(tmp_path):
    first = _model("net", tmp_path)
    with_code = _sim(first)
    assert with_code._codegen_so_path or with_code._codegen_c_source
    without = _sim(first.clone(), codegen=False)
    assert not without._codegen_so_path and not without._codegen_c_source
    np.testing.assert_allclose(
        np.asarray(without.run(**SPAN).species),
        np.asarray(with_code.run(**SPAN).species),
        atol=1e-8,
    )
    again = _sim(first.clone())
    assert (again._codegen_so_path, again._codegen_c_source) == (
        with_code._codegen_so_path,
        with_code._codegen_c_source,
    )


@pytest.mark.parametrize("asked", [{"method": "ssa"}, {"jacobian": "jax"}])
def test_what_is_refused_for_a_model_is_refused_for_its_clone(asked, tmp_path):
    first = _model("net", tmp_path)
    _sim(first)
    with pytest.raises(NotSupportedError):
        _sim(first.clone(), **asked)


# ─── Threads, and memory ──────────────────────────────────────────────────────


def test_clones_on_threads_of_their_own(tmp_path):
    first = _model("events", tmp_path)
    _sim(first, ["k2"])
    ks = [0.5 + 0.25 * i for i in range(12)]

    def one(model, k):
        model.set_param("k1", k)
        return _sim(model, ["k2"]).run(**SPAN)

    want = [one(_model("events", tmp_path), k) for k in ks]
    got: list = [None] * len(ks)
    together = threading.Barrier(len(ks))

    def work(i):
        together.wait(30)
        got[i] = one(first.clone(), ks[i])

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(ks))]
    for th in threads:
        th.start()
    for th in threads:
        th.join(120)
    for a, b in zip(got, want, strict=True):
        assert a is not None
        _same(a, b)


@kinds
def test_no_simulator_runs_on_what_is_kept(kind, tmp_path):
    """A Simulator can be running on one thread while another is made of a clone."""
    first = _model(kind, tmp_path)
    sims = [_sim(first), _sim(first), _sim(first.clone())]
    cores = [c for s in sims for c in (s._held.model._core, s._held.held._live)]
    kept = first._held_kept
    assert not any(c is k for c in cores for k in (kept.model._core, kept.held._live))


def test_a_clones_plans_are_its_own(tmp_path):
    """Each run writes the plan it works out, and two can run at once."""
    first = _model("net", tmp_path)
    sim = _sim(first)
    sim.run(**SPAN)
    engine = _sim(first.clone())._held
    assert sim._held._plans
    assert not engine._plans and not first._held_kept._plans


def test_what_is_kept_holds_no_model_given(tmp_path):
    """A fit drops each clone at once. One held in a cycle would wait for the collector, which
    does not see how much memory the engine's part of a model takes."""
    import sys

    first = _model("net", tmp_path)
    core = first._core
    _sim(first).run(**SPAN)
    clone = first.clone()
    gc.collect()
    gc.disable()
    try:
        del first
        assert sys.getrefcount(core) == 2  # `core`, and the call's argument
    finally:
        gc.enable()
    _sim(clone).run(**SPAN)


def test_a_new_engine_reads_its_model_s_text_once(monkeypatch):
    """Four parts of it ask for the text, which takes 0.1 s to read on a network of 58,000
    reactions. Each model asked of is read for itself, and again once the engine is made."""
    from bngsim import _switch_table

    made = []
    whole = _switch_table._tables_called
    monkeypatch.setattr(
        _switch_table, "_tables_called", lambda text: made.append(text) or whole(text)
    )
    text = "species X = 1, Y = 0; k = 1; J: X -> Y; k*X; E: at (time >= {}): X = 2;"
    models = [bngsim.Model.from_antimony_string(text.format(at)) for at in (1, 2)]
    for model in models:
        bngsim.Simulator(model)
    assert len(made) == 4  # each model's, and its held copy's
    before = len(made)
    _switch_table.ModelText.of(models[0])
    assert len(made) == before + 1
