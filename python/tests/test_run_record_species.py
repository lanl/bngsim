"""``Simulator.run(record="species")`` records the time and the species alone (issue #2164).

Every output row of an ODE run evaluated every observable and every function of the
model, and the result kept them, whether or not the caller read them: on
BIOMD0000001065 (148 species, 966 functions) a compiled row cost 27 µs. A run asked
for its species alone leaves ``observables`` and ``expressions`` empty. Its species
are those of a full run, and it takes the same steps. Where the run reads the
observables or the functions itself, to report a species or to ask a stop
condition, it still evaluates them, and leaves them out of the result.
"""

from __future__ import annotations

import time
import warnings

import bngsim
import numpy as np
import pytest
from bngsim import Simulator, StopConditionMet, UsageError

from .test_ar_species_output_sensitivities import LINEAR, NONLINEAR  # S := A, S2 := A*A
from .test_result_state import SBML_PROMOTED_PARAMETER  # an event assigns k at t >= 1
from .test_sbml_variable_volume_concentration import SBML_EVENT_RESIZE, SBML_GROW, SBML_STATIC

RUN = dict(t_span=(0.0, 10.0), n_points=21, rtol=1e-8, atol=1e-10)


def _sbml(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_sbml_string(text)


def _both(model, sim=None, **kw):
    """A full run and a species-only one of *model*, each from its initial state."""
    sim = sim or Simulator(model, method="ode")
    run = {**RUN, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = sim.run(start="initial", **run)
        alone = sim.run(start="initial", record="species", **run)
    return full, alone


def _assert_species_only(full, alone):
    np.testing.assert_array_equal(alone.time, full.time)
    np.testing.assert_array_equal(alone.species, full.species)
    assert alone.species_names == full.species_names
    n = len(full.time)
    assert alone.observables.shape == (n, 0) and alone.observable_names == []
    assert alone.expressions.shape == (n, 0) and alone.expression_names == []
    assert alone.solver_stats["n_steps"] == full.solver_stats["n_steps"]
    core = alone._core
    if core is not None:  # a result a stop condition cut holds no core
        assert np.asarray(core.observable_data).shape == (n, 0)
        assert core.raw_n_expressions == 0 and list(core.raw_expression_names) == []


@pytest.mark.parametrize("codegen", [False, True], ids=["interpreted", "compiled"])
def test_a_species_only_run_keeps_the_time_and_the_species(data_dir, codegen):
    model = bngsim.Model.from_net(str(data_dir / "func_composition.net"))
    full, alone = _both(model, Simulator(model, method="ode", codegen=codegen))
    assert full.observable_names == ["A_tot", "B_tot", "C_tot"]
    assert full.expression_names == ["fRate0", "fRate_cond"]
    _assert_species_only(full, alone)
    # The model is left where a full run leaves it, functions included.
    assert model._core.get_param("fRate0") == pytest.approx(0.1 * full.species[-1, 0])


def test_the_default_records_everything(data_dir):
    model = bngsim.Model.from_net(str(data_dir / "func_composition.net"))
    sim = Simulator(model, method="ode")
    plain = sim.run(start="initial", **RUN)
    every = sim.run(start="initial", record="all", **RUN)
    for name in ("time", "species", "observables", "expressions"):
        np.testing.assert_array_equal(np.asarray(getattr(every, name)), getattr(plain, name))
    assert every.expression_names == plain.expression_names == ["fRate0", "fRate_cond"]
    assert plain.record["run"]["record"] == every.record["run"]["record"] == "all"


def _many_functions(tmp_path, n_functions=400):
    """X decays at k; a clock T counts; every function reads both."""
    lines = "".join(
        f" {i} f{i}() exp(-X_obs/(1+{i}))*cos(T_obs*{i}/7)+X_obs^2/(T_obs+{i})\n"
        for i in range(1, n_functions + 1)
    )
    path = tmp_path / "many.net"
    path.write_text(
        "begin parameters\n 1 k 0.1\n 2 kt 1\nend parameters\n"
        "begin species\n 1 X() 100\n 2 T() 0\nend species\n"
        f"begin functions\n{lines}end functions\n"
        "begin reactions\n 1 1 0 k\n 2 0 2 kt\nend reactions\n"
        "begin groups\n 1 X_obs 1\n 2 T_obs 2\nend groups\n"
    )
    return bngsim.Model.from_net(str(path))


def test_a_species_only_run_skips_the_rows_functions(tmp_path):
    """400 functions at each of 4001 rows, on a two-species model the solver
    integrates in a few hundred steps: the rows are nearly all of a full run."""
    model = _many_functions(tmp_path)
    sim = Simulator(model, method="ode", codegen=False)
    run = dict(t_span=(0.0, 50.0), n_points=4001, rtol=1e-6, atol=1e-8)

    def best(record):
        times = []
        for _ in range(3):
            began = time.perf_counter()
            sim.run(start="initial", record=record, **run)
            times.append(time.perf_counter() - began)
        return min(times)

    best("species")  # load and warm up
    full, alone = best("all"), best("species")
    assert alone < 0.5 * full, f"species alone {alone:.4f} s, everything {full:.4f} s"


@pytest.mark.parametrize("sbml", [LINEAR, NONLINEAR], ids=["S := A", "S2 := A*A"])
def test_an_assignment_rule_species_is_reported_as_a_full_run_does(sbml):
    """The rule's species is reported from the rule's observable or function
    column, so the run evaluates them still, and keeps only the species."""
    model = _sbml(sbml)
    full, alone = _both(model)
    _assert_species_only(full, alone)
    a = full.species[:, full.species_names.index("A")]
    target = full.species[:, -1]
    np.testing.assert_allclose(target, a if sbml is LINEAR else a * a, rtol=1e-12)


@pytest.mark.parametrize(
    ("sbml", "reads"),
    [
        (LINEAR, (True, False)),  # S is A's observable: the functions are skipped
        (NONLINEAR, (True, True)),  # S2 is a function's value
        (SBML_GROW, (True, True)),
        (SBML_STATIC, (False, False)),
    ],
    ids=["S := A", "S2 := A*A", "a growing compartment", "a fixed compartment"],
)
def test_what_a_species_only_run_still_evaluates(sbml, reads):
    """(observables, functions) the reported species are read through."""
    assert Simulator(_sbml(sbml), method="ode")._outputs_stamp_reads() == reads


@pytest.mark.parametrize("sbml", [SBML_GROW, SBML_EVENT_RESIZE], ids=["rate rule", "event"])
def test_a_species_in_a_resized_compartment_is_reported_as_a_full_run_does(sbml):
    """Its concentration is reported over the compartment's live size, which
    the run reads from an observable or function column."""
    model = _sbml(sbml)
    full, alone = _both(model)
    _assert_species_only(full, alone)
    s = full.species[:, full.species_names.index("S")]
    assert s[0] != s[-1]  # the size moved what is reported


def test_a_run_with_events_leaves_them_out_too(tmp_path):
    path = tmp_path / "promoted.xml"
    path.write_text(SBML_PROMOTED_PARAMETER)
    model = bngsim.Model.from_sbml(str(path))
    full, alone = _both(model)
    _assert_species_only(full, alone)
    np.testing.assert_array_equal(alone.state, full.state)  # the promoted k with it


def test_a_sensitivity_run_keeps_the_species_sensitivities():
    model = _sbml(NONLINEAR)
    sim = Simulator(model, method="ode", sensitivity_params=["k", "kd"])
    full, alone = _both(model, sim)
    _assert_species_only(full, alone)
    np.testing.assert_array_equal(alone.sensitivities, full.sensitivities)
    assert alone.sensitivity_params == ["k", "kd"]
    assert alone._observable_sensitivities.shape == (0, 0, 0)
    assert alone._expression_sensitivities.shape == (0, 0, 0)


def test_a_stop_condition_is_still_asked(data_dir):
    model = bngsim.Model.from_net(str(data_dir / "func_composition.net"))
    sim = Simulator(model, method="ode")
    sim.add_stop_condition("B_tot > 20")
    with pytest.raises(StopConditionMet) as full:
        sim.run(start="initial", **RUN)
    with pytest.raises(StopConditionMet) as alone:
        sim.run(start="initial", record="species", **RUN)
    _assert_species_only(full.value.result, alone.value.result)
    assert alone.value.result.time[-1] == full.value.result.time[-1] < RUN["t_span"][1]


def test_the_record_says_so_and_a_rerun_records_the_species_alone(data_dir):
    model = bngsim.Model.from_net(str(data_dir / "func_composition.net"))
    full, alone = _both(model)
    assert alone.record["run"]["record"] == "species"
    again = alone.rerun()
    assert again.record["run"]["record"] == "species"
    _assert_species_only(full, again)


def test_record_is_for_an_ode_run(data_dir):
    model = bngsim.Model.from_net(str(data_dir / "func_composition.net"))
    with pytest.raises(UsageError, match="record='species' is only supported for method='ode'"):
        Simulator(model, method="ssa").run(t_span=(0, 1), n_points=3, seed=1, record="species")


@pytest.mark.parametrize("record", ["observables", "Species", None, True])
def test_another_record_is_refused(data_dir, record):
    model = bngsim.Model.from_net(str(data_dir / "func_composition.net"))
    with pytest.raises(UsageError, match="record must be 'all' or 'species'"):
        Simulator(model, method="ode").run(t_span=(0, 1), n_points=3, record=record)


# ─── Issue #2197 ─────────────────────────────────────────────────────────────


def _antimony(text):
    pytest.importorskip("antimony")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_antimony_string(text)


def test_a_refused_assignment_rule_species_is_refused_on_a_species_only_run_too():
    """bngsim cannot differentiate S2's piecewise rule. A full run refuses its
    output sensitivity by name; a species-only run returned the NaN slice: the
    redirect to the rule's own column found none, and fell through to the
    species tensor's NaN row."""
    model = _antimony(
        "species A = 10, B = 0, S2; S2 := piecewise(A, A > 5, 2*A); "
        "J1: A -> ; kd*A; J2: -> B; k*S2; k = 0.3; kd = 0.5"
    )
    sim = Simulator(model, method="ode", sensitivity_params=["k", "kd"])
    messages = []
    for record in ("all", "species"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sim.run(start="initial", record=record, **RUN)
        with pytest.raises(UsageError, match="if\\(\\) conditional") as caught:
            r.output_sensitivities("species:S2")
        messages.append(str(caught.value))
    assert messages[1] == messages[0]


#: S is a sum of species, reported through an observable whose coefficients
#: carry the compartment's size: the compiled evaluator sums (3*0.3)*A where the
#: interpreter sums 3*(A*0.3).
SUM_IN_A_COMPARTMENT = """compartment c = 0.3
substanceOnly species A in c = 10, B in c = 0, S in c
S := 3*A + 7*B
J1: A -> B; kd*A
kd = 0.37"""


def test_a_compiled_species_only_run_is_bit_for_bit_a_full_run():
    """S differed from the full run's in the last bit in 169 of 401 rows: the
    species-only run summed its observable with the interpreter, the full run
    with the compiled outputs evaluator."""
    model = _antimony(SUM_IN_A_COMPARTMENT)
    sim = Simulator(model, method="ode", codegen=True)
    full, alone = _both(model, sim, n_points=401)
    _assert_species_only(full, alone)


def test_a_compiled_species_only_run_reads_a_sum_rule_without_the_functions():
    """S := X + T is reported through an observable, which a compiled run sums
    with its outputs evaluator. That evaluator computes every function beside
    the observables unless told not to; asked for the observables alone it
    skips them, as the interpreter does, and the species stay bit for bit."""
    model = _antimony(
        "compartment c = 1\nspecies X in c = 100, T in c = 0, S in c\nS := X + T\n"
        "J1: X -> ; k*X\nJ2: -> T; kt\nk = 0.1; kt = 1\n"
        + "".join(f"f{i} := exp(-X/(1+{i}))*cos(T*{i}/7)+X^2/(T+{i})\n" for i in range(1, 401))
    )
    sim = Simulator(model, method="ode", codegen=True)
    assert sim._outputs_stamp_reads() == (True, False)
    run = dict(t_span=(0.0, 50.0), n_points=4001, rtol=1e-6, atol=1e-8)

    def best(record):
        times = []
        for _ in range(3):
            began = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = sim.run(start="initial", record=record, **run)
            times.append(time.perf_counter() - began)
        return min(times), result

    best("species")  # load and warm up
    (full, everything), (alone, species) = best("all"), best("species")
    _assert_species_only(everything, species)
    assert alone < 0.5 * full, f"species alone {alone:.4f} s, everything {full:.4f} s"
