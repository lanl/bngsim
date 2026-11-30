"""bngsim.ModelBuilder builds a model in Python that runs like a loaded one (#1706)."""

from __future__ import annotations

import json
import subprocess
import sys

import bngsim
import numpy as np
import pytest


def _run(model, t_end=1.0, **kw):
    return bngsim.Simulator(model, **kw).run(t_span=(0, t_end), n_points=2, rtol=1e-10, atol=1e-10)


def _decay(**reaction):
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    b.add_reaction(["A"], [], **reaction)
    return b.build()


@pytest.mark.parametrize(
    ("reaction", "rate"),
    [
        ({"rate": 0.5}, 0.5),  # a number
        ({"rate": "k"}, 0.5),  # a parameter: mass action
        ({"rate": "2*k"}, 1.0),  # an expression: mass action
        ({"law": "k*A"}, 0.5),  # the whole rate
        ({"rate": np.float32(0.5)}, 0.5),  # NumPy's numbers are numbers
        ({"law": np.int64(0)}, 0.0),
    ],
)
def test_rate_and_law(reaction, rate):
    a = _run(_decay(**reaction)).observables["A"][-1]
    assert a == pytest.approx(100 * np.exp(-rate), rel=1e-7)


def test_a_rate_can_name_a_function():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.25)
    b.add_species("A", 100)
    b.add_function("twice_k", "2*k")
    b.add_reaction(["A"], [], rate="twice_k")
    assert _run(b.build()).observables["A"][-1] == pytest.approx(100 * np.exp(-0.5), rel=1e-7)


def test_a_rate_can_name_an_observable_or_a_species():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 10)
    b.add_species("E", 0.1, fixed=True)
    b.add_observable("enzyme", ["E"])
    b.add_reaction(["A"], [], rate="enzyme")  # rate constant 0.1, read from E
    b.add_reaction(["A"], [], rate="E")
    assert _run(b.build()).observables["A"][-1] == pytest.approx(10 * np.exp(-0.2), rel=1e-7)


def test_a_users_name_never_collides_with_a_hidden_one():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    b.add_function("_rate1", "1000*k")  # the builder's own first name
    b.add_reaction(["A"], [], rate="2*k")
    assert _run(b.build()).observables["A"][-1] == pytest.approx(100 * np.exp(-1), rel=1e-7)


def test_a_rate_naming_nothing_says_so():
    b = bngsim.ModelBuilder()
    b.add_species("A", 1)
    b.add_reaction(["A"], [], rate="undefined_k")
    with pytest.raises(ValueError, match="'undefined_k', which is not defined"):
        b.build()


def test_a_reactant_listed_twice_counts_twice():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.01)
    b.add_species("A", 100)
    b.add_reaction(["A", "A"], [], rate="k")  # rate k*A*A, two A per firing
    a = _run(b.build()).observables["A"][-1]
    assert a == pytest.approx(100 / (1 + 2 * 0.01 * 100), rel=1e-7)


def test_a_fixed_species_is_read_and_not_changed():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("S", 10, fixed=True)
    b.add_species("P", 0)
    b.add_reaction(["S"], ["S", "P"], rate="k")
    r = _run(b.build(), t_end=2.0)
    assert r.observables["S"][-1] == 10
    assert r.observables["P"][-1] == pytest.approx(10.0)


def test_observables_and_events():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    b.add_species("B", 0)
    b.add_observable("total", ["A", "B"])
    b.add_observable("weighted", {"A": 1, "B": 2})
    b.add_reaction(["A"], ["B"], rate="k")
    b.add_event("time() >= 1", {"A": "A + 100"}, name="dose")
    r = _run(b.build(), t_end=2.0)
    assert r.observables["total"][-1] == pytest.approx(200, rel=1e-7)
    a = (100 * np.exp(-0.5) + 100) * np.exp(-0.5)
    assert r.observables["A"][-1] == pytest.approx(a, rel=1e-6)
    assert r.observables["weighted"][-1] == pytest.approx(a + 2 * (200 - a), rel=1e-6)


def test_a_built_model_runs_every_method():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    b.add_reaction(["A"], [], rate="k")
    model = b.build()
    assert isinstance(model, bngsim.Model)
    ssa = bngsim.Simulator(model, method="ssa").run(t_span=(0, 1), n_points=2, seed=1)
    assert ssa.observables["A"][-1] < 100
    model.reset()
    sens = bngsim.Simulator(model, sensitivity_params=["k"]).run(t_span=(0, 1), n_points=2)
    assert sens.sensitivities[-1, 0, 0] == pytest.approx(-100 * np.exp(-0.5), rel=1e-5)


def test_mistakes_are_named():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 1)
    b.add_species("A", 1)
    with pytest.raises(ValueError, match="no species named 'Z'"):
        b.add_reaction(["Z"], [], rate="k")
    with pytest.raises(ValueError, match="already defined"):
        b.add_species("k", 1)
    with pytest.raises(ValueError, match="is not a name"):
        b.add_species("A()", 1)
    with pytest.raises(TypeError, match="list of species names"):
        b.add_reaction("A", [], rate="k")
    with pytest.raises(ValueError, match="rate= or law="):
        b.add_reaction(["A"], [], rate="k", law="k")
    b.build()
    with pytest.raises(RuntimeError, match="built its model"):
        b.add_parameter("k2", 1)


# ─── A built model reruns and is checked from its calls (issue #2013) ────────


def _guide_example():
    # The agent guide's builder example.
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    b.add_reaction(["A"], [], rate="k")
    return b.build()


def test_the_guides_built_model_reruns_and_its_check_is_ok():
    # check() of it was a tolerance "exception" and a grid "unsupported": a
    # rerun had no source to build the model from.
    r = bngsim.Simulator(_guide_example()).run(t_span=(0, 2), n_points=3)
    assert np.allclose(r.observables["A"], 100 * np.exp(-0.5 * r.time), rtol=1e-6)
    source = r.record["model"]
    assert source["format"] == "builder" and source["path"] is None
    assert len(source["sha256"]) == 64
    np.testing.assert_array_equal(r.rerun().observables["A"], r.observables["A"])
    rep = r.check()
    assert rep["ok"] is True, rep["next"]
    assert [c["status"] for c in rep["checks"]] == ["pass", "pass"]
    (c,) = r.check(["second_engine"])["checks"]
    assert c["status"] == "unsupported" and "built in Python with ModelBuilder" in c["note"]
    # The same calls are the same source.
    assert _guide_example()._source == r._model_info.source
    assert str(_guide_example().describe()).startswith(
        f"Model built in Python with ModelBuilder (its calls are its source, sha256 "
        f"{source['sha256'][:12]})"
    )


def test_a_saved_result_of_a_built_model_reruns_in_a_new_process(tmp_path):
    pytest.importorskip("h5py")
    r = bngsim.Simulator(_guide_example()).run(t_span=(0, 2), n_points=3)
    path = tmp_path / "decay.h5"
    r.save(path)
    code = (
        "import json, bngsim\n"
        f"r = bngsim.Result.load({str(path)!r})\n"
        "again = r.rerun()\n"
        "print(json.dumps({'A': again.observables['A'].tolist(), 'ok': r.check()['ok'],\n"
        "                  'format': r.record['model']['format']}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["format"] == "builder" and got["ok"] is True
    np.testing.assert_array_equal(got["A"], r.observables["A"])


def _with_function_observable_and_events():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.4)
    b.add_parameter("v", 3.0)
    b.add_species("A", 50)
    b.add_species("B", 0)
    b.add_species("S", 10, fixed=True)
    b.add_function("supply", "v*S/(1 + A)")
    b.add_observable("Total", {"A": 1, "B": 2})
    # A call that raises before it changes the model leaves the source whole:
    # the hidden name an event draws, and the next hidden function's after
    # it, are drawn the same way when the calls are made again.
    with pytest.raises(bngsim.InvalidModelError):
        b.add_event("time() >= 3", {"Z": "1"})
    b.add_reaction([], ["A"], law="supply")
    b.add_reaction(["A"], ["B"], rate="k")
    b.add_reaction(["B"], [], rate="0.1*k")
    b.add_event("time() >= 2", {"A": "A + 20"})
    b.add_event("time() >= 4", {"B": 0.5}, delay=0.5, name="drain")
    return b.build()


def test_a_built_model_with_a_function_an_observable_and_events_reruns_the_same():
    r = bngsim.Simulator(_with_function_observable_and_events()).run(t_span=(0, 6), n_points=61)
    t, a, b = r.time, r.observables["A"], r.observables["B"]
    np.testing.assert_allclose(r.observables["Total"], a + 2 * b, rtol=1e-12)
    # The events fired: A up by 20 at t = 2, B set to 0.5 at t = 4.5 (from
    # about 50, the row it is set at).
    i2, i45 = np.searchsorted(t, [2.0, 4.5])
    assert a[i2 + 1] - a[i2 - 1] > 15
    assert b[i45] == 0.5 and b[i45 - 1] > 40
    # The calls made again build the model the builder built, to the names it
    # gave what it hid.
    from bngsim import _model_builder

    built = _with_function_observable_and_events()
    assert str(_model_builder.replay(built._source_text).describe()) == str(built.describe())
    # The call that raised drew no name: the law hides as _rate1, the event as
    # _event3 (functions and events share one count).
    assert "_rate1 =" in str(built.describe()) and "_event3:" in str(built.describe())
    again = r.rerun()
    for name in ("A", "B", "S", "Total"):
        np.testing.assert_array_equal(again.observables[name], r.observables[name])
    rep = r.check()
    assert rep["ok"] is True, rep["next"]


def test_a_run_whose_record_holds_no_source_is_unsupported_by_every_check():
    # A builder call that raised after it had changed the model keeps no
    # source: no list of calls builds what the builder holds.
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    core = b._core

    class Failing:
        def __getattr__(self, name):
            return getattr(core, name)

        def add_reaction(self, *a, **kw):
            raise RuntimeError("the core refused it")

    b._core = Failing()
    with pytest.raises(RuntimeError):
        b.add_reaction(["A"], [], rate="2*k")  # its hidden function was added
    b._core = core
    b.add_reaction(["A"], [], rate="k")
    r = bngsim.Simulator(b.build()).run(t_span=(0, 2), n_points=3)
    assert r.record["model"]["format"] is None
    rep = r.check("all")
    statuses = {c["name"]: c["status"] for c in rep["checks"]}
    assert set(statuses.values()) == {"unsupported"}, rep["checks"]
    assert rep["ok"] is False


def test_replay_reads_only_a_builders_own_calls():
    from bngsim import _model_builder
    from bngsim._exceptions import UsageError

    for text in ("{}", "not json", '{"format": "builder", "version": 99, "calls": []}'):
        with pytest.raises(UsageError) as e:
            _model_builder.replay(text)
        assert e.value.code == "rerun.unsupported"
    bad = _model_builder.source_text([["build", [], {}]])
    with pytest.raises(UsageError, match="'build' that is not one of its own"):
        _model_builder.replay(bad)


def test_the_source_keeps_each_dict_in_the_order_it_was_given():
    # Sorted, an event's assignments and an observable's species came back in
    # another order than the builder was given them, so the calls made again
    # built another model than the run's.
    from bngsim import _model_builder

    b = bngsim.ModelBuilder()
    b.add_species("A", 5)
    b.add_species("B", 1)
    b.add_observable("W", {"B": 2, "A": 1})
    b.add_event("time() >= 1", {"B": "A", "A": "0"})
    m = b.build()
    calls = json.loads(m._source_text)["calls"]
    assert list(calls[2][1][1]) == ["B", "A"] and list(calls[3][1][1]) == ["B", "A"]
    assert "sets B, A" in str(m.describe())
    assert str(_model_builder.replay(m._source_text).describe()) == str(m.describe())


def test_a_source_that_cannot_be_written_or_read_is_no_source(monkeypatch):
    from bngsim import _model_builder
    from bngsim._exceptions import UsageError

    # A source JSON cannot hold: the model stands, with no source.
    def unwritable(calls):
        raise TypeError("not JSON serializable")

    with monkeypatch.context() as m:
        m.setattr(_model_builder, "source_text", unwritable)
        built = _guide_example()
    assert built._source is None
    assert bngsim.Simulator(built).run(t_span=(0, 1), n_points=2).record["model"]["format"] is None
    # A call entry of another shape is refused, not run.
    for calls in (
        [["add_parameter"]],
        [[1, [], {}]],
        [["add_parameter", "k", {}]],
        ["x"],
        [["add_parameter", ["k", 0.5], {"bogus": 1}]],
        [["add_parameter", ["k", "oops"], {}]],
        [["add_species", ["A", 1.0], {}], ["add_event", ["time() >= 1", ["A"]], {}]],
        [["add_species", ["A", 1.0], {}], ["add_reaction", [["A"], []], {}]],
    ):
        text = json.dumps({"format": "builder", "version": 1, "calls": calls})
        with pytest.raises(UsageError) as e:
            _model_builder.replay(text)
        assert e.value.code == "rerun.unsupported"
    # Calls each taken, a model none builds: the build is refused too.
    for calls in (
        [["add_species", ["A", 1.0], {}], ["add_reaction", [["A"], []], {"rate": "nosuch"}]],
        [["add_function", ["f", "nosuch*2"], {}]],
    ):
        text = json.dumps({"format": "builder", "version": 1, "calls": calls})
        with pytest.raises(UsageError) as e:
            _model_builder.replay(text)
        assert e.value.code == "rerun.unsupported" and e.value.details["call"] == "build"
    # Text JSON cannot read at any depth is no source either.
    with pytest.raises(UsageError) as e:
        _model_builder.replay("[" * 100_000)
    assert e.value.code == "rerun.unsupported"


def test_a_call_that_raises_before_it_changes_the_model_leaves_no_trace():
    # A name kept, or a hidden name drawn, by a call that then raised made the
    # calls made again draw other hidden names: a later parameter the user
    # named _rate1 collided on the replay, and the rerun raised.
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    with pytest.raises(ValueError):
        b.add_event("time() >= 1", {"A": "1"}, delay="soon")
    with pytest.raises(ValueError):
        b.add_parameter("_rate2", "oops")
    b.add_reaction(["A"], [], rate="2*k")  # hides as _rate1
    b.add_parameter("_rate2", 5.0)  # the name a failed call no longer holds
    model = b.build()
    assert "_rate1 = 2*k" in str(model.describe())
    r = bngsim.Simulator(model).run(t_span=(0, 2), n_points=3)
    assert np.allclose(r.observables["A"], 100 * np.exp(-1.0 * r.time), rtol=1e-6)
    np.testing.assert_array_equal(r.rerun().observables["A"], r.observables["A"])
    statuses = [c["status"] for c in r.check()["checks"]]
    assert statuses == ["pass", "pass"], statuses


@pytest.mark.parametrize(
    "call",
    [
        lambda b: b.add_function("f", 3),
        lambda b: b.add_event(5, {"A": "1"}),
        lambda b: b.add_reaction(["A"], [], rate=["k"]),
        lambda b: b.add_reaction(["A"], [], law=object()),
    ],
)
def test_an_expression_of_another_type_is_refused_before_anything_changes(call):
    # Refused inside the change, it cost the model its source, and a law
    # drew a hidden name first.
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_species("A", 100)
    with pytest.raises(bngsim.ArgumentTypeError, match="given as a string"):
        call(b)
    b.add_reaction(["A"], [], rate="2*k")
    model = b.build()
    assert model._source is not None and "_rate1 = 2*k" in str(model.describe())
