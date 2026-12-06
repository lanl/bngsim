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
tolerance the two right-hand sides agree to.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

# A chain whose rates read assignment rules (h reads the clock), two output
# functions, an assignment-rule species Q, and an event at t = 40: every run
# takes the cold path.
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
