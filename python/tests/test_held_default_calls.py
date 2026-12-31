"""What a user of the default engine gets where the engine before it had a rule of its own.

The tests of those rules are marked ``previous_engine``, as they pin how that engine works: the
code a Simulator left on its model, the step bound of a periodic schedule, the attempt made again
on another Jacobian. These ask the default engine the same questions from outside, by what a call
returns or raises (issue #2060).
"""

from __future__ import annotations

import logging
import math
import os
import sys
from fractions import Fraction
from pathlib import Path

import bngsim
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _codegen_backend import selected_codegen_backend  # noqa: E402


def _compiler() -> bool:
    from bngsim._codegen import _find_c_compiler

    try:
        _find_c_compiler()
    except Exception:
        return False
    return True


requires_cc = pytest.mark.skipif(not _compiler(), reason="no C compiler available")


def _model(text: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


# ── codegen=False beside a Simulator that compiled the same model ───────────
@requires_cc
@pytest.mark.parametrize("on", ["the model", "a clone"])
def test_codegen_false_interprets_a_model_another_simulator_compiled(data_dir: Path, on: str):
    model = bngsim.Model.from_net(str(data_dir / "derived_rate_const.net"))
    compiled = bngsim.Simulator(model, codegen=True)
    assert compiled.codegen_backend == selected_codegen_backend()
    other = model if on == "the model" else model.clone()
    interpreted = bngsim.Simulator(other, codegen=False)
    assert interpreted.codegen_backend == "exprtk"

    def rows(sim):
        return np.asarray(
            sim.run(t_span=(0, 5), n_points=11, rtol=1e-10, atol=1e-12, start="initial").species
        )

    np.testing.assert_allclose(rows(interpreted), rows(compiled), rtol=1e-7, atol=1e-12)


@requires_cc
def test_codegen_false_refuses_columns_of_a_model_another_simulator_compiled(data_dir: Path):
    model = bngsim.Model.from_net(str(data_dir / "derived_rate_const.net"))
    bngsim.Simulator(model, codegen=True, sensitivity_params=["kon"])
    with pytest.raises(ValueError, match="codegen=False was passed"):
        bngsim.Simulator(model, codegen=False, sensitivity_params=["kon"])


# ── A rerun of a periodic schedule ──────────────────────────────────────────
@pytest.mark.parametrize("max_step", [None, 0, 0.01])
def test_a_rerun_of_a_periodic_schedule_is_the_run(max_step):
    model = _model("species X = 0; J: -> X; piecewise(1, time % 1 < 0.25, 0); K: X -> ; 0.3*X;")
    first = bngsim.Simulator(model).run(t_span=(0, 3), n_points=7, max_step=max_step)
    again = first.rerun()
    assert np.array_equal(np.asarray(first.species), np.asarray(again.species))
    assert again.record["run"]["max_step"] == first.record["run"]["max_step"]


# ── A row on the time an event's trigger comes to its threshold ─────────────
@pytest.mark.parametrize("x0, threshold", [(0.1, 2.6), (3.0, 3.9), (1.0, 4.0), (1000.0, 1002.37)])
@pytest.mark.parametrize("op", [">=", ">"])
@pytest.mark.parametrize("t_end", [4.0, 8.0, 65.0, 1000.0])
def test_a_clock_trigger_fires_at_the_double_nearest_its_exact_crossing(op, x0, threshold, t_end):
    """Or at the next one, where the trigger is strict. The user guide says so ("A trigger met on
    an output row"), and that a counter's own rounding moves it by less than 1e-13 of the counter,
    never past a row on the crossing itself."""
    met = float(Fraction(threshold) - Fraction(x0))
    if op == ">":
        met = math.nextafter(met, math.inf)
    before = math.nextafter(met, 0.0)
    clock = f"species S = 3; E: at (time + {x0} {op} {threshold}): S = 1;"
    out = bngsim.Simulator(_model(clock)).run(sample_times=[0.0, before, met, t_end])
    assert list(out.species["S"]) == [3.0, 3.0, 1.0, 1.0]

    counter = f"x = {x0}; x' = 1; species S = 3; E: at (x {op} {threshold}): S = 1;"
    near = 1e-13 * threshold
    past = met if op == ">=" else met + near
    out = bngsim.Simulator(_model(counter)).run(sample_times=[0.0, met - near, past, t_end])
    assert list(out.species["S"]) == [3.0, 3.0, 1.0, 1.0]


# ── Rows with columns, beside a start or a switch ───────────────────────────
def test_a_row_a_double_after_the_start_has_the_columns_of_the_start():
    """The engine before refused it: it reads its columns from the solver's history."""
    sim = bngsim.Simulator(
        _model("species X = 1; J: X -> ; k*X; k = 1;"), sensitivity_params=["k"]
    )
    near = math.nextafter(5.0, 6.0)
    out = sim.run(sample_times=[5.0, near, 6.0])
    assert list(out.time) == [5.0, near, 6.0]
    np.testing.assert_allclose(
        np.asarray(out.sensitivities)[:, 0, 0], [0.0, 0.0, -math.exp(-1.0)], atol=1e-7
    )


@pytest.mark.parametrize("doubles, column", [(-8, 0.0), (8, math.exp(-1.0))])
def test_a_row_a_few_doubles_from_a_switch_has_its_own_time_and_column(doubles, column):
    """X decays at k1 before tau = 1 and at k2 = 2*k1 after, so dX/dtau is 0 before it and
    (k2 - k1)*X past it. The engine before gave the row before tau the time and column at tau."""
    text = "species X = 1; k1 = 1; k2 = 2; tau = 1; J: X -> ; piecewise(k1, time < tau, k2)*X;"
    at = 1.0 + doubles * math.ulp(1.0)
    out = bngsim.Simulator(_model(text), sensitivity_params=["tau"]).run(
        sample_times=[0.0, at, 2.0]
    )
    assert float(out.time[1]) == at
    assert float(np.asarray(out.sensitivities)[1, 0, 0]) == pytest.approx(column, abs=1e-6)


def test_columns_through_a_resize_after_an_assignment_at_one_instant_are_refused():
    """Not implemented: it says so, and the run without columns is right. Y is set to b*p = 2 in a
    volume of 1, which then grows to 2."""
    text = (
        "compartment Cc = 1; species X in Cc, Y in Cc; X = 0; Y = 1; p = 1; b = 2;"
        " J0: => X; p; Egrow: at (time >= 2), priority = 1: Cc = 2;"
        " Eset: at (time >= 2), priority = 2: Y = b*p"
    )
    out = bngsim.Simulator(_model(text)).run(t_span=(0, 4), n_points=5)
    assert out.as_roadrunner(selections=["[Y]"])["[Y]"][3] == pytest.approx(1.0)
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="'Egrow' resizes a compartment"):
        bngsim.Simulator(_model(text), sensitivity_params=["b"]).run(t_span=(0, 4), n_points=5)


# ── A trigger that crosses inside its own rounding ──────────────────────────
@pytest.mark.parametrize(
    "trigger", ["sin(time) + cos(time) > 1.414213562373", "sin(time) > 0.9999999999"]
)
def test_an_event_on_a_peak_in_its_own_rounding_fires_once_a_peak(trigger):
    """16 peaks in 100. The first is a sum that cancels to 1e-9 of each crossing, and the engine
    before fired it 25 times, with a warning."""
    out = bngsim.Simulator(_model(f"species n = 0; E: at {trigger}: n = n + 1;")).run(
        t_span=(0, 100), n_points=2
    )
    assert out.species["n"][-1] == 16


# ── A run that is not made again ────────────────────────────────────────────
GATED = "species A = 1, B = 0; J: A -> B; piecewise(k, time < 50, 2*k)*A; k = 0.01;"


@pytest.mark.parametrize("batch", [False, True])
def test_a_timeout_is_not_retried(batch: bool, caplog: pytest.LogCaptureFixture):
    """The budget is the user's: a run that spent it is not made again on another Jacobian."""
    model = _model(GATED)
    sim = bngsim.Simulator(model)
    start = np.array(model.get_state())
    with caplog.at_level(logging.WARNING, "bngsim"), pytest.raises(bngsim.SimulationTimeout):
        if batch:
            sim.run_batch(t_span=(0.0, 150.0), n_points=3, params=[{}], timeout=1e-9)
        else:
            sim.run(t_span=(0.0, 150.0), n_points=3, timeout=1e-9)
    assert not [r for r in caplog.records if "difference" in r.getMessage()]
    assert np.array_equal(model.get_state(), start)
