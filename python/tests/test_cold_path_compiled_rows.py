"""A compiled run records its rows with the compiled output evaluator on the
cold path too (issue #2162).

``run_warm`` reads each output row's observables and functions from the
codegen library's ``bngsim_codegen_outputs``. The cold path, which every run
of a model with an event or a discontinuity trigger takes, read them with the
interpreter's ``update_observables`` + ``evaluate_functions``, so a compiled
row cost what an interpreted one does: on BIOMD0000000575, 2.54 us warm and
6.14 us cold. The cold path now reads them from the compiled evaluator too.

``function_pass_count`` counts the model's ``evaluate_functions`` passes. A
row the interpreter records is one, a row the compiled evaluator records
none, so a compiled cold run's count no longer grows with its rows. The rows
are the compiled evaluator's: an event-free model records the same rows on
either path, and an event model's compiled rows are the interpreter's to the
tolerance the two right-hand sides agree to. ``fp := 0*(-A)`` tells the two
evaluators apart at a row: ExprTk drops a product with a literal zero and has
``0``, the compiled evaluator computes it and has ``-0``. ``order := 0.1*A*3``
is ``(0.1*A)*3`` in both.

The rest check of issue #1548 reads the model at each row. A compiled row
leaves the model as it was, so what the check's residuals read is evaluated
for it. Where that is the whole model, as a table function makes it, that
was an interpreted pass per row: there the row's values are written into the
model instead, or, where an assignment rule moved the row's state, the
compiled evaluator's at that state.
"""

from __future__ import annotations

import re

import bngsim
import numpy as np
import pytest

# A chain whose rates read assignment rules (h reads the clock), three output
# functions, an assignment-rule species Q, and an event at t = 40: every run
# takes the cold path. fp is the evaluators' fingerprint (see above).
_EVENT = """
compartment C = 1;
species A in C = 10, B in C = 0, P in C = 0, Q in C;
k1 = 0.3; k2 = 0.1; Km = 2;
R1: A -> B; k1*A/(Km + A);
R2: B -> P; k2*B*h;
h := 1 + 0.5*sin(time);
total := A + B + P;
ratio := B/(A + 0.001);
Q := 2*A + B;
fp := 0*(-A);
order := 0.1*A*3;
E1: at (time > 40): A = A + 5;
"""
# No event, and a rate law that switches on the state: a discontinuity
# trigger, and a threshold the run watches for a state come to rest on it.
_THRESHOLD = _EVENT.replace(
    "E1: at (time > 40): A = A + 5;", "R3: A -> P; piecewise(0.5, A < 4, 0)*A;"
)
# Neither: the warm path, or the cold one with BNGSIM_NO_WARM_CVODE.
_PLAIN = _EVENT.replace("E1: at (time > 40): A = A + 5;", "")

_MODELS = {"event": _EVENT, "threshold": _THRESHOLD, "plain": _PLAIN}


def _run(name, n_points, *, codegen, monkeypatch, cold=True):
    """A run of model `name` over (0, 100), and the function passes it made."""
    if cold and name == "plain":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    else:
        monkeypatch.delenv("BNGSIM_NO_WARM_CVODE", raising=False)
    model = bngsim.Model.from_antimony_string(_MODELS[name])
    sim = bngsim.Simulator(model, method="ode", codegen=codegen)
    if codegen and sim.codegen_backend == "none":
        pytest.skip("no codegen backend available in this environment")
    before = model._core.function_pass_count
    result = sim.run(t_span=(0.0, 100.0), n_points=n_points)
    return result, model._core.function_pass_count - before


@pytest.mark.parametrize("name", sorted(_MODELS))
def test_a_compiled_cold_run_makes_no_function_pass_per_row(name, monkeypatch):
    """990 rows more add no pass. On main they added one each, 990."""
    _, few = _run(name, 11, codegen=True, monkeypatch=monkeypatch)
    _, many = _run(name, 1001, codegen=True, monkeypatch=monkeypatch)
    assert many - few < 100, (few, many)


@pytest.mark.previous_engine
def test_an_interpreted_cold_run_makes_one_pass_per_row(monkeypatch):
    """The interpreter's rows are unchanged: one pass each, with the RHS's."""
    _, few = _run("event", 11, codegen=False, monkeypatch=monkeypatch)
    _, many = _run("event", 1001, codegen=False, monkeypatch=monkeypatch)
    assert many - few >= 990, (few, many)


def test_a_compiled_run_records_the_same_rows_on_either_path(monkeypatch):
    """The rows a cold run records are those run_warm records, bit for bit."""
    warm, _ = _run("plain", 1001, codegen=True, monkeypatch=monkeypatch, cold=False)
    cold, _ = _run("plain", 1001, codegen=True, monkeypatch=monkeypatch, cold=True)
    np.testing.assert_array_equal(np.asarray(cold.time), np.asarray(warm.time))
    np.testing.assert_array_equal(np.asarray(cold.species), np.asarray(warm.species))
    np.testing.assert_array_equal(np.asarray(cold.observables), np.asarray(warm.observables))
    np.testing.assert_array_equal(np.asarray(cold.expressions), np.asarray(warm.expressions))


@pytest.mark.parametrize("name", ["event", "threshold"])
def test_the_compiled_rows_are_the_interpreters(name, monkeypatch):
    compiled, _ = _run(name, 1001, codegen=True, monkeypatch=monkeypatch)
    interpreted, _ = _run(name, 1001, codegen=False, monkeypatch=monkeypatch)
    assert list(compiled.expression_names) == list(interpreted.expression_names)
    for what in ("species", "observables", "expressions"):
        np.testing.assert_allclose(
            np.asarray(getattr(compiled, what)),
            np.asarray(getattr(interpreted, what)),
            rtol=1e-9,
            atol=1e-12,
            err_msg=what,
        )


@pytest.mark.parametrize("name", ["event", "threshold"])
def test_an_assignment_rule_species_reads_its_rule_at_each_row(name, monkeypatch):
    """Q := 2*A + B, copied into the row from the compiled evaluator's value."""
    r, _ = _run(name, 1001, codegen=True, monkeypatch=monkeypatch)
    names = list(r.species_names)
    a, b, q = (np.asarray(r.species)[:, names.index(s)] for s in "ABQ")
    np.testing.assert_allclose(q, 2.0 * a + b, rtol=1e-15, atol=0.0)


def test_the_event_is_in_the_compiled_rows(monkeypatch):
    """total = A + B + P is 10 up to the event at t = 40 and 15 after it."""
    r, _ = _run("event", 101, codegen=True, monkeypatch=monkeypatch)
    t = np.asarray(r.time)
    total = np.asarray(r.expressions)[:, list(r.expression_names).index("total")]
    np.testing.assert_allclose(total[t <= 40.0], 10.0, rtol=1e-6)
    np.testing.assert_allclose(total[t > 40.0], 15.0, rtol=1e-6)


def _column(result, what, name):
    names = list(result.species_names if what == "species" else result.expression_names)
    return np.asarray(getattr(result, what))[:, names.index(name)]


@pytest.mark.parametrize("codegen", [True, False], ids=["compiled", "interpreted"])
@pytest.mark.parametrize("name", sorted(_MODELS))
def test_each_row_is_read_by_the_runs_own_evaluator(name, codegen, monkeypatch):
    """fp at each cold row is -0 in a compiled run and 0 in an interpreted one.
    Before, a compiled cold run's rows held ExprTk's."""
    r, _ = _run(name, 1001, codegen=codegen, monkeypatch=monkeypatch)
    fp = _column(r, "expressions", "fp")
    assert np.all(fp == 0.0)
    assert np.all(np.signbit(fp) == codegen)


@pytest.mark.parametrize("codegen", [True, False], ids=["compiled", "interpreted"])
@pytest.mark.parametrize("name", sorted(_MODELS))
def test_each_row_is_computed_as_written_from_its_own_state(name, codegen, monkeypatch):
    """order at each cold row is (0.1*A)*3 to the last bit, for the row's A."""
    r, _ = _run(name, 1001, codegen=codegen, monkeypatch=monkeypatch)
    a = _column(r, "species", "A")
    written, folded = (0.1 * a) * 3.0, (0.1 * 3.0) * a
    assert np.count_nonzero(written != folded) > 100  # the order shows
    np.testing.assert_array_equal(_column(r, "expressions", "order"), written)


# A table function makes a model's read plan the whole model (NetworkModel::
# read_plan), and the state switch on Aobs makes the run take the cold path
# and ask its rest check at every row. A falls from 8 to rest = 2 and crosses
# thr = 3 once, at t = ln 6.
_TFUN_NET = """begin parameters
    1 A0 8
    2 k 1
    3 rest 2
    4 thr 3
    5 kb 3
end parameters
begin functions
    1 src() k*rest
    2 tf() tfun([0,10,20,30,40,50,60,70,80,90,100],[1,2,1,2,1,2,1,2,1,2,1], time, method=>"linear")
    3 fW() if(Aobs<thr,kb,0.25*kb)*tf()
    4 rep() Aobs*tf() + Wobs
end functions
begin species
    1 A() A0
    2 W() 0
end species
begin reactions
    1 0 1 src
    2 1 0 k
    3 0 2 fW
end reactions
begin groups
    1 Aobs 1
    2 Wobs 2
end groups
"""


# The same, in Antimony, with an assignment-rule species Q and a table added
# after load, which nothing reads but which makes the read plans whole.
_TFUN_AR = """species A = 8, W = 0, Q = 0;
k = 1; rest = 2; thr = 3; kb = 3;
R1: -> A; k*rest;
R2: A -> ; k*A;
R3: -> W; piecewise(kb, A < thr, 0.25*kb);
Q := A*A;
"""


def _tfun_model(tmp_path, kind):
    if kind == "net":
        path = tmp_path / "tfun.net"
        path.write_text(_TFUN_NET)
        return bngsim.Model.from_net(str(path))
    model = bngsim.Model.from_antimony_string(_TFUN_AR)
    with pytest.warns(UserWarning):
        model.add_table_function("unread", times=[0.0, 100.0], values=[1.0, 1.0])
    return model


@pytest.mark.parametrize("kind", ["net", "assignment rule"])
def test_the_rest_check_of_a_compiled_row_makes_no_pass(tmp_path, kind):
    """990 rows more add the root function's reading at each output time
    (CVODE reads the roots there, and with a table that is the whole model),
    and nothing for the rows or their rest check. Evaluated for the rest
    check, each row added a second pass: 1,996 in all on the .net model."""
    model = _tfun_model(tmp_path, kind)
    sim = bngsim.Simulator(model, method="ode", codegen=True)
    if sim.codegen_backend == "none":
        pytest.skip("no codegen backend available in this environment")
    passes = {}
    for n_points in (11, 1001):
        model.reset()
        before = model._core.function_pass_count
        sim.run(t_span=(0.0, 100.0), n_points=n_points)
        passes[n_points] = model._core.function_pass_count - before
    assert passes[1001] - passes[11] < 1.25 * 990, passes


# Issue #1548's refusal: A relaxes onto thr = rest from above or below, and
# W's rate law jumps across it. Its residual reads an observable (Aobs), a
# table function's value besides (a whole-model read plan), or, in the
# Antimony model, A beside an assignment-rule species Q, which each row
# copies from its rule (the rest check reads the model at the state that
# copy leaves), with a table added to it or not. A table added to a loaded
# model is read by nothing, but its model's read plans are the whole model.
_RELAX_NET = """begin parameters
    1 A0 {a0!r}
    2 k 1
    3 rest 2
    4 thr 2
    5 kb 3
end parameters
begin functions
    1 src() k*rest
{functions}
end functions
begin species
    1 A() A0
    2 W() 0
end species
begin reactions
    1 0 1 src
    2 1 0 k
    3 0 2 fW
end reactions
begin groups
    1 Aobs 1
    2 Wobs 2
end groups
"""
_RELAX_FUNCTIONS = {
    "observable": "    2 fW() if(Aobs<thr,kb,0.25*kb)",
    "table function": (
        '    2 tf() tfun([0,10,20,30,40,50,60],[1,2,1,2,1,2,1], time, method=>"linear")\n'
        "    3 fW() if(Aobs<thr,kb,0.25*kb)*tf()"
    ),
}
_RELAX_AR = """species A = {a0!r}, W = 0, Q = 0;
k = 1; rest = 2; thr = 2; kb = 3;
R1: -> A; k*rest;
R2: A -> ; k*A;
R3: -> W; piecewise(kb, A < thr, 0.25*kb);
Q := A*A;
"""
REFUSED = r"At t=(\S+) the state has come to rest .*?= (\S+), within the (\S+) "


def _relax(tmp_path, kind, a0):
    if kind.startswith("assignment rule"):
        model = bngsim.Model.from_antimony_string(_RELAX_AR.format(a0=a0))
        if kind.endswith("table"):
            with pytest.warns(UserWarning):
                model.add_table_function("unread", times=[0.0, 60.0], values=[1.0, 1.0])
        return model
    path = tmp_path / "relax.net"
    path.write_text(_RELAX_NET.format(a0=a0, functions=_RELAX_FUNCTIONS[kind]))
    return bngsim.Model.from_net(str(path))


@pytest.mark.previous_engine("observable-from-below-301")
@pytest.mark.parametrize("n_points", [301, 1001])
@pytest.mark.parametrize("a0", [10.0, 0.0], ids=["from-above", "from-below"])
@pytest.mark.parametrize(
    "kind", ["observable", "table function", "assignment rule", "assignment rule and table"]
)
def test_a_compiled_row_is_refused_where_an_interpreted_row_is(tmp_path, kind, a0, n_points):
    """The rest is refused at the row where A's residual has come within the
    band, and the refusal reads that row's own residual: the compiled run is
    refused at the same row, with the same residual, as the interpreted run."""
    seen = {}
    for codegen in (True, False):
        sim = bngsim.Simulator(_relax(tmp_path, kind, a0), method="ode", codegen=codegen)
        if codegen and sim.codegen_backend == "none":
            pytest.skip("no codegen backend available in this environment")
        with pytest.raises(bngsim.SimulationError, match="come to rest") as info:
            sim.run(t_span=(0.0, 60.0), n_points=n_points, rtol=1e-8, atol=1e-8)
        found = re.search(REFUSED, str(info.value))
        assert found is not None, str(info.value)
        seen[codegen] = found.groups()
    assert seen[True] == seen[False]
    t_refused = float(seen[True][0])
    step = 60.0 / (n_points - 1)
    assert 10.0 < t_refused < 30.0
    assert abs(t_refused / step - round(t_refused / step)) < 1e-6  # on a row
