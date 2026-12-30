"""The look inside a stretch is not taken again at each output row (issue #1958).

A run with a crossing stop (here an event on the clock, ``time >= 500``) looks
inside a step before CVODE takes it when the step would cover a quarter or more
of what is left to the stop (``changes_inside``, issues #998 and #1192). The run
asks for that look before every CVode call, so at each output row that CVODE
reached by interpolating, without a step, it asked again for the same look, from
the same history to the same end, and the look read the rate at four places and
factored ``I - dt*J`` at each one again. On BIOMD0000000571 a run of 1,001 rows
asked for 105 looks, 3 of them different, and the looks were over half of the
run. The look also read the interpreted right-hand side when the run was
compiled.

Now a look asked again with the same inputs gives the answer it gave, and in a
compiled run the look reads the compiled right-hand side, which is the one CVODE
steps with. Either way the run's results do not move: the oracle here is the
closed form, ``X(1000) = 100 e^(-0.01 * 500 - 0.02 * 500)``.

What the tests count is ``model._core.rhs_eval_count``, the interpreter's
evaluations of the right-hand side. In an interpreted run CVODE's own are among
them, ``solver_stats["n_rhs_evals"]`` of them, and the rest are the look's.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

_MODEL = """species X; X = 100; k = 0.01
J1: X -> ; k*X
E1: at (time >= 500): k = 0.02
"""
_X_END = 100.0 * math.exp(-0.01 * 500.0 - 0.02 * 500.0)


def _run(rows: int, codegen: bool):
    model = bngsim.Model.from_antimony_string(_MODEL)
    sim = bngsim.Simulator(model, method="ode", codegen=codegen)
    if codegen and sim.codegen_backend == "exprtk":
        pytest.skip("no codegen backend available on this build and host")
    model.reset()
    before = model._core.rhs_eval_count
    r = sim.run(t_span=(0.0, 1000.0), n_points=rows, rtol=1e-6, atol=1e-9)
    x_end = float(np.asarray(r.species)[-1, 0])
    assert x_end == pytest.approx(_X_END, rel=1e-4)
    return r, model._core.rhs_eval_count - before


@pytest.mark.previous_engine
def test_rows_reached_without_a_step_ask_for_no_new_look():
    """Interpreted: the look's evaluations, beyond CVODE's own, do not grow with
    the rows. With a look at each row they were 1,800 at 10,001 rows, against 35
    at 2."""
    looks = {}
    for rows in (2, 10001):
        r, interpreted = _run(rows, codegen=False)
        looks[rows] = interpreted - r.solver_stats["n_rhs_evals"]
    assert looks[2] > 0  # the run looks inside its stretches at all
    assert looks[10001] <= looks[2] + 20, looks


@pytest.mark.parametrize("rows", [2, 10001])
def test_a_compiled_run_looks_with_the_compiled_rate(rows):
    """Compiled: the look no longer reads the interpreter, so the interpreted
    evaluations are the few the event's restart reads, however many the rows.
    They were 33 at 2 rows and 1,798 at 10,001."""
    _, interpreted = _run(rows, codegen=True)
    assert interpreted <= 5
