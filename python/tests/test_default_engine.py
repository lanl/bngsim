"""An ODE run is made on the held engine (issue #2060), and what goes with that.

Which engine a Simulator is on, what a run's record and a run made again from it say, what the
model given reads as after a run of its held copy, and what a refusal tells its reader. The two
models at the end gave wrong numbers on the engine that was the default before, which
``switches="live"`` still names.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import Model, NotSupportedError, SimulationError, Simulator
from bngsim._simulator import HeldSimulator

SBML = "species X; X = 1; k = 0.5; X -> ; k*X\n"
#: A step on the time, one on the state, and an event.
SWITCHED = """
species X, Y; X = 1; Y = 0; k = 0.5; t0 = 1
X -> ; k*X*piecewise(1, time >= t0, 2)
-> Y; piecewise(X, X > 0.2, 0)
E: at (time >= 3): X = X + 1
"""


def _net(folder: Path, functions: str = "1 rate() k", params: str = "1 k 0.5") -> Model:
    path = folder / "m.net"
    path.write_text(
        f"begin parameters\n    {params}\nend parameters\n"
        f"begin functions\n    {functions}\nend functions\n"
        "begin species\n    1 X() 1\nend species\n"
        "begin reactions\n    1 1 0 rate\nend reactions\n"
        "begin groups\n    1 X 1\nend groups\n"
    )
    return Model.from_net(str(path))


def _sbml(text: str = SBML) -> Model:
    return Model.from_antimony_string(text)


def _engine(result: bngsim.Result) -> str:
    return result.record["run"]["switches"]


# ── Which engine a Simulator is on ───────────────────────────────────────────


@pytest.mark.parametrize(
    "args, kw",
    [
        ((), {}),
        (("ode",), {}),
        ((), {"method": " ODE "}),
        ((), {"sensitivity_params": ["k"]}),
        ((), {"jacobian": "fd"}),
        ((), {"codegen": False}),
        ((), {"switches": None}),
        ((), {"switches": "held"}),
    ],
    ids=["nothing", "ode", "spelling", "columns", "jacobian", "interpreter", "none", "held"],
)
def test_an_ode_run_is_made_on_the_held_engine(args, kw):
    sim = Simulator(_sbml(), *args, **kw)
    assert isinstance(sim, HeldSimulator)
    assert _engine(sim.run(t_span=(0, 1), n_points=2)) == "held"


@pytest.mark.parametrize("kw", [{"switches": "live"}, {"method": "ssa"}], ids=["asked for", "ssa"])
def test_the_other_engine_runs_what_is_asked_of_it_and_the_other_methods(kw):
    sim = Simulator(_sbml(), **kw)
    assert type(sim) is Simulator
    assert _engine(sim.run(t_span=(0, 1), n_points=2)) == "live"


def test_a_jacobian_that_jax_makes_is_not_the_held_engines(tmp_path):
    """The option goes with the engine that takes it (issue #2064): it is neither refused
    where no engine is named, nor quietly run without JAX."""
    pytest.importorskip("jax")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # that it is slow
        sim = Simulator(_net(tmp_path), jacobian="jax")
        assert type(sim) is Simulator
        assert _engine(sim.run(t_span=(0, 1), n_points=2)) == "live"
    with pytest.raises(NotSupportedError, match="Leave switches out, or pass another") as e:
        Simulator(_net(tmp_path), jacobian="jax", switches="held")
    assert e.value.code == "held.not_supported"


@pytest.mark.parametrize(
    "kw, says",
    [
        ({"method": "odee"}, "Unknown method 'odee'"),
        ({"switches": "fast"}, r"switches must be one of \('held', 'live'\), got 'fast'"),
    ],
)
def test_a_name_that_is_none_is_refused_as_ever(kw, says):
    with pytest.raises(bngsim.UsageError, match=says):
        Simulator(_sbml(), **kw)


def test_a_subclass_of_simulator_runs_as_it_did():
    class Mine(Simulator):
        pass

    sim = Mine(_sbml())
    assert not isinstance(sim, HeldSimulator)
    assert _engine(sim.run(t_span=(0, 1), n_points=2)) == "live"


def test_the_rows_of_a_batch_and_of_a_scan_are_on_the_default():
    sim = Simulator(_sbml(SWITCHED))
    rows = sim.run_batch(t_span=(0, 4), n_points=5, params=[{"k": 0.4}, {"k": 0.6}])
    scan = sim.parameter_scan("k", [0.4, 0.6], t_span=(0, 4), n_points=5)
    assert [_engine(r) for r in [*rows, *scan]] == ["held"] * 4


# ── Records, and runs made again from them ───────────────────────────────────


@pytest.mark.parametrize("switches", ["held", "live"])
def test_a_run_is_made_again_on_the_engine_that_made_it(switches, tmp_path):
    first = Simulator(_net(tmp_path), switches=switches).run(t_span=(0, 5), n_points=6)
    again = first.rerun()
    assert (_engine(first), _engine(again)) == (switches, switches)
    np.testing.assert_array_equal(again.species, first.species)


def test_a_record_older_than_the_second_engine_is_run_on_the_first(tmp_path):
    from bngsim import _record

    first = Simulator(_net(tmp_path), switches="live").run(t_span=(0, 5), n_points=6)
    parts = _record.frozen_parts(first)
    del parts["run"]["switches"]
    first._record_frozen = parts
    again = first.rerun()
    assert _engine(again) == "live"
    np.testing.assert_array_equal(again.species, first.species)


def test_an_ode_run_made_again_of_another_method_takes_the_default(tmp_path):
    first = Simulator(_net(tmp_path), "ssa").run(t_span=(0, 5), n_points=6, seed=1)
    assert _engine(first.rerun(method="ode")) == "held"


def test_a_held_run_made_again_with_the_jax_jacobian_changes_engine(tmp_path):
    pytest.importorskip("jax")
    first = Simulator(_net(tmp_path)).run(t_span=(0, 5), n_points=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert _engine(first.rerun(jacobian="jax")) == "live"


# ── The model given, whose copy ran ──────────────────────────────────────────


def test_the_simulator_reports_what_loading_the_model_given_took():
    """The copy the engine runs was never read from SBML, and gave 0 for both."""
    model = _sbml(SWITCHED)
    sim = Simulator(model)
    sim.run(t_span=(0, 1), n_points=2)
    assert sim.last_libsbml_parse_sec == model.last_libsbml_parse_sec > 0
    assert sim.last_interpret_sec == model.last_interpret_sec > 0


def test_the_model_given_says_which_jacobian_its_runs_used():
    """A caller asks the model it holds, not the copy that ran."""
    model = _sbml(SWITCHED)
    assert model.analytical_jacobian_status == "pending"
    Simulator(model).run(t_span=(0, 1), n_points=2)
    assert model.analytical_jacobian_status == "complete"
    assert model.analytical_jacobian_decline is None


def test_a_run_put_on_simulator_is_the_run_of_either_engine(monkeypatch):
    """Tests of what is built on bngsim replace ``Simulator.run``."""
    asked = []
    own = Simulator.run

    def run(self, *args, **kwargs):
        asked.append(kwargs)
        return own(self, *args, **kwargs)

    monkeypatch.setattr(Simulator, "run", run)
    Simulator(_sbml()).run(t_span=(0, 1), n_points=2)
    assert asked == [{"t_span": (0, 1), "n_points": 2}]


# ── What a refusal and a note say ────────────────────────────────────────────


@pytest.mark.parametrize(
    "functions, params, says",
    [
        ("1 rate() k*(1 + if)*(time() > 1)", "1 k 0.5\n    2 if 2", "a symbol named 'if'"),
        (
            "1 g() tfun([0,1,2], [1,2,3], h)\n    2 h() g + 1\n    3 rate() g",
            "1 k 0.5",
            "the index of table function 'g', 'h', reads the table itself",
        ),
    ],
    ids=["a symbol named if", "a table that is its own index"],
)
def test_a_model_the_engine_does_not_take_is_told_the_way_back(functions, params, says, tmp_path):
    """Each was an error of the copy's own text, which no user wrote."""
    with pytest.raises(NotSupportedError) as e:
        Simulator(_net(tmp_path, functions, params))
    assert e.value.code == "held.not_supported"
    assert says in str(e.value)
    assert "Pass switches='live' to run it on the engine that was the default" in str(e.value)


def test_a_rate_that_is_no_number_is_named_as_the_model_writes_it():
    """X = 1 - t is -1 where the logarithm comes on."""
    text = "species X, Y; X = 1; Y = 0; X -> ; 1\n-> Y; piecewise(ln(X), time > 2, 1)\n"
    with pytest.raises(SimulationError) as e:
        Simulator(_sbml(text)).run(sample_times=[0, 3])
    assert e.value.code == "solver.branch_not_finite"
    said = str(e.value)
    assert re.search(r"Non-finite there: \w+\(\) = if\(\(time\(\)>2\),log\(X\),1\) -> nan", said)
    assert "write the law so it is defined there" in said
    assert "bngsim_branch" not in said


def test_the_reason_a_function_has_no_derivative_names_what_the_model_wrote():
    """The copy writes each of these as an ``if()``, and the reason said so."""
    text = (
        SBML + "of_abs := abs(X - 0.5); of_max := max(X, 0.5)\n"
        "of_if := piecewise(X, time > 1, 0); smooth := X^2\n"
    )
    why = Simulator(_sbml(text), sensitivity_params=["k"])._expression_sens_support()
    assert "abs()" in why["of_abs"]
    assert "max()" in why["of_max"]
    assert "if()" in why["of_if"]
    assert why["smooth"] is None


def test_a_law_that_has_no_derivative_is_quoted_as_the_model_writes_it(tmp_path, caplog):
    """Each of these quoted the held copy's text, ``k*if(bngsim_branch_0,1,0.3)*tgamma(X+1)``."""
    law = "k*if(X>0.5,1,0.3)*{}"
    texts = {}
    for call in ("root(X+1,3)", "tgamma(X+1)"):
        model = _net(tmp_path, f"1 rate() {law.format(call)}")
        caplog.clear()
        with caplog.at_level("INFO", logger="bngsim"):
            sim = Simulator(model, sensitivity_params=["k"])
            result = sim.run((0, 1), n_points=3)
        assert "bngsim_branch" not in caplog.text
        texts[call] = [
            sim.sens_rhs_decline_reason,
            *(n["message"] for n in result.notices if n["code"] == "sens.rhs_difference_quotient"),
            *(r.getMessage() for r in caplog.records if "difference quotient" in r.getMessage()),
        ]
        if call == "tgamma(X+1)":
            texts[call] += [model.analytical_jacobian_status]
            texts[call] += [model.analytical_jacobian_decline["reason"]]
            with pytest.raises(SimulationError) as e:
                Simulator(model, jacobian="analytical").run((0, 1), n_points=3, start="initial")
            assert "bngsim_branch" not in str(e.value)
    assert [len(t) for t in texts.values()] == [3, 5]
    for call, said in texts.items():
        for text in said:
            assert law.format(call) in text


def test_why_there_is_no_analytical_jacobian_reads_the_same_on_either_engine():
    """Where the numbers of the reason are numbers, not text, the default's raised TypeError."""
    text = "species X = 0, Y = 1; k = 1; Y -> X; k*Y; X -> ; k*sqrt(X)\n"
    said = {}
    for switches in ("held", "live"):
        model = _sbml(text)
        Simulator(model, switches=switches).run((0, 5), n_points=6)
        said[switches] = model.analytical_jacobian_decline
        assert model.describe()
    assert any(not isinstance(v, str) for v in said["held"].values())
    assert said["held"].keys() == said["live"].keys()
    assert said["held"]["reason"] == said["live"]["reason"]


def test_a_column_refused_at_a_tie_names_what_ties():
    text = (
        "species A, B; A = 1; B = 0; t0 = 2; t1 = 2; A -> ; 0.1*A\n"
        "-> B; piecewise(1, time >= t1, 0)*A^2\ndose: at (time >= t0): A = 2*A\n"
    )
    sim = Simulator(_sbml(text), sensitivity_params=["t0", "t1"])
    with pytest.raises(
        SimulationError, match="Crossing there: event 'dose'; switch 0, compare in"
    ):
        sim.run(sample_times=[0, 4])


def test_a_law_with_no_written_derivative_runs_on_the_difference_quotient_and_says_so():
    """X' = -2!*k*X: X = exp(-2*k*t), dX/dk = -2*t*exp(-2*k*t)."""
    text = "species X; X = 1; k = 0.1; X -> ; factorial(2)*k*X\n"
    result = Simulator(_sbml(text), sensitivity_params=["k"]).run(
        sample_times=[0, 4], rtol=1e-9, atol=1e-11
    )
    said = [n for n in result.notices if n["code"] == "sens.rhs_difference_quotient"]
    assert len(said) == 1
    assert "correct, but slower" in said[0]["message"]
    assert result.sensitivities[-1, 0, 0] == pytest.approx(-8 * math.exp(-0.8), rel=1e-6)


# ── A steady state past the edge of a law's domain ───────────────────────────


@pytest.mark.parametrize("switches", ["held", "live"])
def test_a_steady_state_beside_a_root_of_a_species_that_runs_out(switches):
    """P falls to 0 at t = 1 and a step takes it a hair below, where ``P^0.5`` is no number. The
    march reads such a state again with P at 0. The held engine's did not, and failed there."""
    text = "species A, P; A = 1; P = 1e-30; k = 0.3; A -> ; k*A*P^0.5\nP -> ; 1e-30\n"
    found = Simulator(_sbml(text), switches=switches).steady_state()
    assert found.converged
    np.testing.assert_allclose(found.concentrations, [1.0, 0.0], atol=1e-14)


# ── Two models the previous engine gave wrong numbers for ────────────────────


@pytest.mark.parametrize("rate", [1, 2])
def test_a_condition_that_repeats_on_a_counter_clock_of_any_rate(rate):
    """C = rate*t, and the condition holds for the first half of each 0.4 of C. At t = 3.9 that is
    C = 3.9 or 7.8, the end of a whole number of halves: Z is half of the time, and Y counts the
    10 or 20 periods begun, the first from ``time > 0.05`` on. The previous engine read the period
    as one of the time. At a rate of 2 it gave Y = 3 and Z = 0.3."""
    text = (
        f"species C, Y, Z; C = 0; Y = 0; Z = 0; k = {rate}\n"
        "-> C; k\n-> Z; piecewise(1, C - floor(C/0.4)*0.4 < 0.2, 0)\n"
        "E: at (C - floor(C/0.4)*0.4 < 0.2) && (time > 0.05): Y = Y + 1\n"
    )
    last = Simulator(_sbml(text)).run(sample_times=[0, 3.9], rtol=1e-9, atol=1e-11).species[-1]
    on = 10 * 0.2 if rate == 1 else 20 * 0.1
    np.testing.assert_allclose(last, [3.9 * rate, 10 * rate, on], rtol=1e-9)


@pytest.mark.parametrize("op", [">", ">="])
def test_a_step_at_a_time_that_an_event_stores(op):
    """The event stores the time at which X = X0 + k*t reaches a, 1.5, and Y grows at 1 from then
    on: Y(10) = 10 - (a - X0)/k, so dY/dk = (a - X0)/k^2 and dY/da = -1/k. With ``time > P`` the
    previous engine gave 0 for both."""
    text = (
        "species X, Y; X = 1; Y = 0; k = 0.2; a = 1.3; P = 1000\n"
        f"-> X; k\n-> Y; piecewise(1, time {op} P, 0)\nE: at (X >= a): P = time\n"
    )
    result = Simulator(_sbml(text), sensitivity_params=["k", "a"]).run(
        sample_times=[0, 10], rtol=1e-9, atol=1e-11
    )
    assert result.species[-1, 1] == pytest.approx(8.5, rel=1e-8)
    np.testing.assert_allclose(result.sensitivities[-1, 1], [7.5, -5.0], rtol=1e-8)
    assert math.isclose(result.sensitivities[-1, 0, 0], 10.0, rel_tol=1e-8)
