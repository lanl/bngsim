"""bngsim.pysb: PySB models run on BNGsim through PySB's Simulator interface.

The oracles are closed forms where a model has one, PySB's own simulators
(``ScipyOdeSimulator``, ``BngSimulator``) where it does not, and a run of one
row alone where the question is whether a scan gives each row its own values.

Every model here is built with ``_export=False``, so nothing reaches this
module's globals and one model cannot break another.

Skipped where PySB or BNG2.pl is missing. ``golden-verify.yml`` has both, and
fails if anything here is skipped.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import warnings

import bngsim
import numpy as np
import pytest

pytest.importorskip("pysb", reason="PySB not installed (optional; no bngsim extra brings it)")
pytest.importorskip("dateutil", reason="PySB not installed (its python-dateutil is missing)")

import sympy  # noqa: E402
from bngsim.pysb import BngsimSimulator  # noqa: E402
from pysb import (  # noqa: E402
    ANY,
    Compartment,
    Expression,
    Initial,
    Model,
    Monomer,
    MultiState,
    Observable,
    Parameter,
    Rule,
    Tag,
)
from pysb.bng import generate_equations  # noqa: E402
from pysb.core import time as pysb_time  # noqa: E402
from pysb.simulator import (  # noqa: E402
    BngSimulator,
    PopulationMap,
    ScipyOdeSimulator,
    SimulationResult,
)


@pytest.fixture(scope="module", autouse=True)
def _bng_for_pysb():
    """Point PySB at the BioNetGen bngsim finds, and skip where there is none."""
    from bngsim._bngpath import resolve_bng

    resolution = resolve_bng()
    if not bngsim.HAS_BNGL:
        pytest.skip("BNG2.pl not found; PySB generates every network with it")
    before = os.environ.get("BNGPATH")
    os.environ["BNGPATH"] = str(os.path.dirname(resolution.bng2_pl))
    yield
    if before is None:
        del os.environ["BNGPATH"]
    else:
        os.environ["BNGPATH"] = before


TIGHT = {"rtol": 1e-10, "atol": 1e-10}
TIMES = np.linspace(0, 5, 11)

network_free = pytest.mark.parametrize(
    "method",
    [
        pytest.param(
            "nf",
            marks=pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in"),
        ),
        pytest.param(
            "rm",
            marks=pytest.mark.skipif(
                not bngsim.HAS_RULEMONKEY, reason="RuleMonkey not compiled in"
            ),
        ),
    ],
)


class Builder:
    """Makes a Model's components and adds each to it, exporting none."""

    def __init__(self, name):
        self.model = Model(name, _export=False)

    def __call__(self, kind, *args, **kwargs):
        component = kind(*args, _export=False, **kwargs)
        if kind is Initial:
            self.model.add_initial(component)
        else:
            self.model.add_component(component)
        return component


def scipy_run(model, times, **kwargs):
    sim = ScipyOdeSimulator(model, times, compiler="python", integrator_options=TIGHT)
    return sim.run(**kwargs)


def values_of(result, model) -> np.ndarray:
    """Species, observables and expressions, one row each, for each run.

    By name: where a model's only expressions are local functions, PySB gives
    ``result.all`` one more column, unnamed, of memory it never set."""
    names = [f"__s{i}" for i in range(len(model.species))]
    names += [o.name for o in model.observables]
    names += [e.name for e in model.expressions_dynamic(include_local=False)]
    runs = result.all if isinstance(result.all, list) else [result.all]
    return np.array([[np.asarray(run[n], float) for n in names] for run in runs])


def assert_same(model, ours, theirs, rel=1e-6):
    a, b = values_of(ours, model), values_of(theirs, model)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=0, atol=rel * np.abs(b).max())


def turnover(A0=100.0, *, fixed=False, B0=2.0):
    """A -> B at k, B -> 0 at d, with observables of both."""
    add = Builder("turnover")
    A, B = add(Monomer, "A"), add(Monomer, "B")
    k, d = add(Parameter, "k", 0.3), add(Parameter, "d", 0.2)
    add(Rule, "make", A() >> B(), k)
    add(Rule, "lose", B() >> None, d)
    add(Initial, A(), add(Parameter, "A0", A0), fixed=fixed)
    add(Initial, B(), add(Parameter, "B0", B0))
    add(Observable, "oA", A())
    add(Observable, "oB", B())
    return add.model


def derived(scale=2.0, *, by_parameter=False):
    """A binds two B, and C is made at a rate that reads how much B is on each A.

    BioNetGen writes that local function as one number per complex, which PySB
    adds to the model as derived parameters; with *by_parameter* the numbers
    follow a parameter, and PySB adds derived expressions. No two parameters
    have one value, so a run that mixes them up gives another answer."""
    add = Builder("derived")
    A, B, C = add(Monomer, "A", ["b", "b"]), add(Monomer, "B", ["a"]), add(Monomer, "C")
    kp, km = add(Parameter, "kp", 0.1), add(Parameter, "km", 0.4)
    kd, amount = add(Parameter, "kd", 0.5), add(Parameter, "amount", scale)
    x = add(Tag, "x")
    bound = add(Observable, "AB_motif", A(b=1) % B(a=1))
    add(Observable, "oC", C())
    f = add(Expression, "f_synth", (amount if by_parameter else scale) * bound(x) ** 2)
    add(Rule, "bind", A(b=None) + B(a=None) | A(b=1) % B(a=1), kp, km)
    add(Rule, "synth", A() @ x >> A() @ x + C(), f)
    add(Rule, "deg", C() >> None, kd)
    add(Initial, A(b=MultiState(None, None)), add(Parameter, "A_0", 10.0))
    add(Initial, B(a=None), add(Parameter, "B_0", 30.0))
    return add.model


def compartments():
    """Two monomers in a membrane and a cytoplasm of different sizes."""
    add = Builder("compartments")
    A, B = add(Monomer, "A", ["b"]), add(Monomer, "B", ["b"])
    kf, kr = add(Parameter, "kf", 2.0), add(Parameter, "kr", 0.1)
    EC = add(Compartment, "EC", None, 3, add(Parameter, "V_ec", 1000.0))
    PM = add(Compartment, "PM", EC, 2, add(Parameter, "V_pm", 10.0))
    CP = add(Compartment, "CP", PM, 3, add(Parameter, "V_cp", 100.0))
    free, complex_ = A(b=None) ** PM + B(b=None) ** CP, A(b=1) ** PM % B(b=1) ** CP
    add(Rule, "bind", free | complex_, kf, kr)
    add(Initial, A(b=None) ** PM, add(Parameter, "A0", 50.0))
    add(Initial, B(b=None) ** CP, add(Parameter, "B0", 30.0), fixed=True)
    add(Observable, "bound", A(b=ANY))
    return add.model


def driven():
    """0 -> B at k*(1 + sin t), so B(t) has a closed form."""
    add = Builder("driven")
    B, k = add(Monomer, "B"), add(Parameter, "k", 3.0)
    rate = add(Expression, "rate", k * (1 + sympy.sin(pysb_time)))
    add(Rule, "make", None >> B(), rate)
    add(Initial, B(), add(Parameter, "B0", 0.0))
    add(Observable, "oB", B())
    return add.model


def driven_exact(t, k=3.0):
    t = np.asarray(t, float)
    return k * ((t - t[0]) + np.cos(t[0]) - np.cos(t))


# ─── The result, and the order of what is in it ──────────────────────────────


def test_the_flags_say_pysb_is_here():
    assert bngsim.HAS_PYSB is True
    assert bngsim.capabilities()["features"]["pysb"] is True


def test_a_run_returns_pysbs_own_result():
    model = turnover()
    result = BngsimSimulator(model, TIMES).run(**TIGHT)
    assert isinstance(result, SimulationResult)
    k, d = 0.3, 0.2
    a = 100 * np.exp(-k * TIMES)
    b = 2 * np.exp(-d * TIMES) + 100 * k / (d - k) * (np.exp(-k * TIMES) - np.exp(-d * TIMES))
    np.testing.assert_allclose(result.observables["oA"], a, rtol=1e-7)
    np.testing.assert_allclose(result.observables["oB"], b, rtol=1e-7)
    np.testing.assert_array_equal(result.tout[0], TIMES)
    np.testing.assert_array_equal(result.dataframe["oA"], result.observables["oA"])


def test_a_model_run_after_its_network_is_deleted_and_run_again():
    sim = BngsimSimulator(turnover(), TIMES)
    first, second = sim.run(), sim.run()
    np.testing.assert_array_equal(first.species, second.species)


def test_species_in_another_order_are_refused():
    model = turnover()
    generate_equations(model)
    model.species.reverse()
    with pytest.raises(bngsim.InvalidModelError, match="species 0 is B.. in the model and A"):
        BngsimSimulator(model, TIMES).run()


def test_species_of_another_network_are_refused():
    model = turnover()
    generate_equations(model)
    model.species.pop()
    with pytest.raises(bngsim.InvalidModelError, match="1 species and the network has 2"):
        BngsimSimulator(model, TIMES).run()


def test_equations_that_failed_to_load_are_not_taken_for_loaded(monkeypatch):
    """PySB fills the species before what can fail. Every observable of the next
    simulator was then 0, with no error."""
    from bngsim import pysb as module

    def leave_the_species_alone(model):
        model.reactions.clear()
        for observable in model.observables:
            observable.species, observable.coefficients = [], []

    def fails(model, path, _real=module.load_equations):
        _real(model, path)
        leave_the_species_alone(model)
        raise ValueError("part-way")

    model = turnover()
    with monkeypatch.context() as patch:
        patch.setattr(module, "load_equations", fails)
        for _ in range(2):
            with pytest.raises(ValueError, match="part-way"):
                BngsimSimulator(model, TIMES).run()
    assert BngsimSimulator(model, TIMES).run().observables["oA"][0] == 100

    leave_the_species_alone(model)  # as a simulator of PySB's does when it fails
    with pytest.raises(bngsim.InvalidModelError, match="no reactions and the network has 2"):
        BngsimSimulator(model, TIMES).run()


def test_an_observable_added_after_the_equations_were_generated_is_refused():
    model = turnover()
    generate_equations(model)
    model.add_component(Observable("late", model.monomers["A"](), _export=False))
    with pytest.raises(bngsim.InvalidModelError, match="late counts 0 species in the model and 1"):
        BngsimSimulator(model, TIMES).run()
    model.reset_equations()
    sim = BngsimSimulator(model, TIMES)
    assert sim.run().observables["late"][0] == 100

    # Or after the simulator's first run
    model.add_component(Observable("later", model.monomers["A"](), _export=False))
    with pytest.raises(bngsim.InvalidModelError, match="Observable later was added or changed"):
        sim.run()


@pytest.mark.parametrize("regenerated", [False, True])
def test_a_model_reset_after_the_simulator_was_made_is_refused(regenerated):
    """The change here keeps the species and moves only a rate."""
    model = turnover()
    sim = BngsimSimulator(model, TIMES)
    sim.run()
    model.rules["make"].rate_forward = model.parameters["d"]
    model.reset_equations()
    if regenerated:
        generate_equations(model)
    with pytest.raises(bngsim.InvalidModelError, match="Make a new BngsimSimulator"):
        sim.run()
    result = BngsimSimulator(model, TIMES).run(**TIGHT)
    np.testing.assert_allclose(result.observables["oA"], 100 * np.exp(-0.2 * TIMES), rtol=1e-7)


@pytest.mark.parametrize("num_processors", [1, 3])
def test_a_parameter_added_after_the_simulator_was_made_changes_nothing(num_processors):
    """However many threads: a worker made after it must not look for it."""
    model = turnover()
    sim = BngsimSimulator(model, TIMES)
    scan = {"k": [0.1, 0.2, 0.3]}
    before = sim.run(param_values=scan).species
    model.add_component(Parameter("extra", 5.0, _export=False))
    after = sim.run(param_values=scan, num_processors=num_processors).species
    np.testing.assert_array_equal(before, after)


def test_species_are_compared_as_patterns_not_as_text():
    """One complex has more than one spelling, and the model's may differ from
    the one BioNetGen writes now."""
    model = compartments()
    generate_equations(model)
    before = [str(s) for s in model.species]
    for species in model.species:
        species.monomer_patterns.reverse()
    assert [str(s) for s in model.species] != before
    assert_same(model, BngsimSimulator(model, TIMES).run(**TIGHT), scipy_run(model, TIMES))


# ─── Parameters ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("given_to", ["run", "constructor"])
@pytest.mark.parametrize("shape", ["dict", "array"])
@pytest.mark.parametrize("by_parameter", [False, True])
def test_a_scan_of_a_model_bionetgen_adds_parameters_to(given_to, shape, by_parameter):
    model = derived(by_parameter=by_parameter)
    names = [p.name for p in model.parameters]
    base = np.array([p.value for p in model.parameters])
    rows = np.tile(base, (3, 1))
    rows[:, names.index("km")] = [0.2, 0.4, 2.0]
    rows[:, names.index("A_0")] = [10.0, 5.0, 20.0]
    rows[:, names.index("amount")] = [2.0, 3.0, 4.0]
    given = rows if shape == "array" else {n: rows[:, i].tolist() for i, n in enumerate(names)}

    if given_to == "run":
        result = BngsimSimulator(model, TIMES).run(param_values=given, **TIGHT)
    else:
        result = BngsimSimulator(model, TIMES, param_values=given).run(**TIGHT)

    added = model._derived_expressions if by_parameter else model._derived_parameters
    assert len(added) > 0
    # Each row alone, with its values on the model, as PySB's SciPy runs it.
    for row, species in zip(rows, result.species, strict=True):
        alone = scipy_run(model, TIMES, param_values=dict(zip(names, row, strict=True)))
        np.testing.assert_allclose(species, alone.species, atol=1e-6 * np.max(species))
    np.testing.assert_array_equal(np.asarray(result.param_values)[:, : len(names)], rows)


def test_starting_states_of_a_model_bionetgen_adds_parameters_to():
    """Several starting states and one parameter set: the set is repeated for
    each, and each parameter keeps its own value."""
    model = derived()
    sim = BngsimSimulator(model, TIMES)
    states = np.array([[10.0, 30, 0, 0, 0], [5.0, 8, 1, 0, 0]])
    result = sim.run(initials=states, **TIGHT)
    for state, species in zip(states, result.species, strict=True):
        alone = scipy_run(model, TIMES, initials=state)
        np.testing.assert_allclose(species, alone.species, atol=1e-6 * np.max(species))


def test_a_constant_expression_follows_the_parameters_it_reads():
    model = turnover()
    total = Expression("total", 3 * model.parameters["k"] + model.parameters["d"], _export=False)
    model.add_component(total)
    model.rules["make"].rate_forward = total
    scan = {"k": [0.1, 0.5], "d": [0.2, 0.4]}
    result = BngsimSimulator(model, TIMES).run(param_values=scan, **TIGHT)
    for k, d, run in zip(scan["k"], scan["d"], result.observables, strict=True):
        np.testing.assert_allclose(run["oA"], 100 * np.exp(-(3 * k + d) * TIMES), rtol=1e-6)


def test_a_value_changed_on_the_model_is_used_by_the_next_run():
    model = turnover()
    sim = BngsimSimulator(model, TIMES)
    sim.run()
    model.parameters["k"].value = 0.7
    np.testing.assert_allclose(
        sim.run(**TIGHT).observables["oA"], 100 * np.exp(-0.7 * TIMES), rtol=1e-7
    )


def test_a_run_leaves_nothing_behind_for_the_next():
    sim = BngsimSimulator(turnover(), TIMES)
    before = sim.run(**TIGHT).species
    sim.run(param_values={"k": [5.0, 9.0]}, initials={sim.model.species[1]: [7.0, 8.0]})
    np.testing.assert_array_equal(sim.run(**TIGHT).species, before)


def test_the_result_does_not_depend_on_the_number_of_threads():
    sim = BngsimSimulator(derived(), TIMES)
    scan = {"km": np.linspace(0.1, 2, 24).tolist()}
    one = sim.run(param_values=scan)
    three = sim.run(param_values=scan, num_processors=3)
    np.testing.assert_array_equal(one.species, three.species)


def test_a_scan_compiles_the_model_once(monkeypatch, tmp_path):
    """The copies the threads run on carry the first one's compiled code."""
    from bngsim import _simulator

    calls = []
    real = _simulator.prepare_model_codegen_artifact

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_simulator, "prepare_model_codegen_artifact", counted)
    sim = BngsimSimulator(derived(), TIMES)
    sim.run(param_values={"km": np.linspace(0.1, 2, 12).tolist()}, num_processors=3)
    sim.run(param_values={"km": np.linspace(0.1, 2, 12).tolist()}, num_processors=3)
    assert len(calls) == 1


# ─── Compartments, fixed species, expressions, time ──────────────────────────


def test_compartments_and_a_fixed_species_match_scipy():
    model = compartments()
    scan = {"kf": [1.0, 2.0, 5.0], "A0": [50.0, 10.0, 80.0]}
    result = BngsimSimulator(model, TIMES).run(param_values=scan, **TIGHT)
    assert_same(model, result, scipy_run(model, TIMES, param_values=scan))


def test_a_compartment_size_cannot_be_scanned():
    model = compartments()
    sim = BngsimSimulator(model, TIMES)
    before = sim.run().species
    sim.run(param_values={"V_cp": [100.0, 100.0]})  # its own value is no change
    with pytest.raises(bngsim.ParameterError, match="V_cp") as caught:
        sim.run(param_values={"kf": [2.0, 9.0], "V_cp": [100.0, 200.0]})
    assert any("make a new BngsimSimulator" in note for note in caught.value.__notes__)
    # kf was written before V_cp was refused, and the next run does not have it.
    np.testing.assert_array_equal(sim.run().species, before)

    model.parameters["V_cp"].value = 200.0
    model.reset_equations()
    result = BngsimSimulator(model, TIMES).run(**TIGHT)
    assert_same(model, result, scipy_run(model, TIMES))


def test_a_fixed_species_holds_the_amount_it_is_given():
    model = turnover(A0=10.0, fixed=True)
    sim = BngsimSimulator(model, TIMES)
    A = model.monomers["A"]
    result = sim.run(initials={A(): [1.0, 4.0]}, **TIGHT)
    for amount, run in zip([1.0, 4.0], result.observables, strict=True):
        steady = amount * 0.3 / 0.2
        np.testing.assert_array_equal(run["oA"], np.full(len(TIMES), amount))
        np.testing.assert_allclose(
            run["oB"], steady + (2 - steady) * np.exp(-0.2 * TIMES), rtol=1e-7
        )
    ssa = sim.run(initials={A(): [1.0, 4.0]}, method="ssa", n_runs=5, seed=1)
    assert {run["oA"][-1] for run in ssa.observables[:5]} == {1.0}
    assert {run["oA"][-1] for run in ssa.observables[5:]} == {4.0}


@pytest.mark.parametrize(
    "times", [np.linspace(0, 7, 8), [2.0, 2.5, 4.0, 9.0], [-3.0, 0.0, 1.0]], ids=str
)
def test_a_time_dependent_rate_reads_the_time_of_tspan(times):
    result = BngsimSimulator(driven(), times).run(**TIGHT)
    np.testing.assert_allclose(result.observables["oB"], driven_exact(times), atol=1e-6)
    np.testing.assert_array_equal(result.tout[0], times)


@pytest.mark.parametrize("method", ["ssa", "rm"])
def test_a_time_dependent_rate_in_a_stochastic_run(method):
    """0 -> B at a rate that reads time is a Poisson count of the integral."""
    times = [2.0, 2.5, 4.0, 9.0]
    n = 2000
    result = BngsimSimulator(driven(), times).run(method=method, n_runs=n, seed=11)
    counts = np.array([run["oB"] for run in result.observables])[:, 1:]
    mean = driven_exact(times)[1:]
    assert np.abs((counts.mean(axis=0) - mean) / np.sqrt(mean / n)).max() < 4
    np.testing.assert_allclose(counts.var(axis=0) / mean, 1, atol=0.15)


@pytest.mark.parametrize("by_parameter", [False, True])
def test_a_local_function_matches_scipy(by_parameter):
    model = derived(by_parameter=by_parameter)
    assert_same(model, BngsimSimulator(model, TIMES).run(**TIGHT), scipy_run(model, TIMES))


# ─── Stochastic runs ─────────────────────────────────────────────────────────


def test_ssa_has_the_exact_mean_and_variance():
    """A alone is a pure death process: binomial at every time."""
    n, times = 2000, [0.0, 1.0, 3.0, 8.0]
    result = BngsimSimulator(turnover(), times).run(method="ssa", n_runs=n, seed=5)
    counts = np.array([run["oA"] for run in result.observables])[:, 1:]
    p = np.exp(-0.3 * np.array(times[1:]))
    variance = 100 * p * (1 - p)
    assert np.abs((counts.mean(axis=0) - 100 * p) / np.sqrt(variance / n)).max() < 4
    np.testing.assert_allclose(counts.var(axis=0) / variance, 1, atol=0.15)


def test_ssa_agrees_with_bngsimulator():
    """BioNetGen's runs have no seed: PySB would give each the same one, and
    every run the same trajectory. Hence the wide limit, which chance passes."""
    model, times = derived(), [0.0, 0.5, 2.0, 5.0]
    ours = BngsimSimulator(model, times).run(method="ssa", n_runs=2000, seed=3).species
    theirs = BngSimulator(model, times).run(method="ssa", n_runs=200).species
    ours, theirs = np.array(ours), np.array(theirs)
    assert ours.shape[1:] == theirs.shape[1:]
    np.testing.assert_array_equal(ours[0, 0], theirs[0, 0])
    error = np.sqrt(ours.var(axis=0) / len(ours) + theirs.var(axis=0) / len(theirs))[1:]
    gap = np.abs(ours.mean(axis=0) - theirs.mean(axis=0))[1:]
    assert (gap <= 6 * error).all()


def test_ssa_runs_are_ordered_by_parameter_set_then_repeat():
    sim = BngsimSimulator(turnover(), [0.0, 1.0, 2.0])
    result = sim.run(method="ssa", n_runs=3, seed=1, param_values={"A0": [10, 1000]})
    starts = [run["oA"][0] for run in result.observables]
    assert starts == [10, 10, 10, 1000, 1000, 1000]
    assert result.n_sims_per_parameter_set == 3
    assert result.nsims == 6


def test_a_seed_repeats_a_run_and_every_run_has_its_own_stream():
    sim = BngsimSimulator(turnover(), TIMES)
    scan = {"method": "ssa", "n_runs": 10, "param_values": {"k": [0.3, 0.3]}}
    first = np.array(sim.run(seed=7, **scan).species)
    again = np.array(sim.run(seed=7, num_processors=3, **scan).species)
    other = np.array(sim.run(seed=8, **scan).species)
    np.testing.assert_array_equal(first, again)
    # 20 runs of one parameter set, and 20 more: no two alike.
    assert len({run.tobytes() for run in np.concatenate([first, other])}) == 40


def test_a_run_without_a_seed_says_which_it_drew():
    sim = BngsimSimulator(turnover(), TIMES)
    drawn = sim.run(method="ssa", n_runs=4)
    seed = drawn.run_kwargs["seed"]
    np.testing.assert_array_equal(
        drawn.species, sim.run(method="ssa", n_runs=4, seed=seed).species
    )
    assert sim.run(method="ssa").run_kwargs["seed"] != seed


@pytest.mark.parametrize("fixed", [False, True])
def test_an_amount_that_is_not_whole_is_rounded_with_a_warning(fixed):
    model = turnover(A0=10.6, fixed=fixed)
    sim = BngsimSimulator(model, [0.0, 1.0])
    with pytest.warns(bngsim.SsaRoundingWarning, match="rounded to the nearest"):
        result = sim.run(method="ssa", seed=1)
    assert result.observables["oA"][0] == 11
    assert result.initials[0][0] == 10.6
    # As BioNetGen's own run does.
    theirs = BngSimulator(model, [0.0, 1.0]).run(method="ssa", n_runs=1)
    assert theirs.observables["oA"][0] == 11
    # An ODE run takes the amount as it is.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sim.run().observables["oA"][0] == 10.6


# ─── Network-free runs ───────────────────────────────────────────────────────


def chains(N=12.0, *, k=0.02):
    """A(l,r) joins into chains without limit, so there is no network to write."""
    add = Builder("chains")
    A = add(Monomer, "A", ["l", "r"])
    join = A(r=None) + A(l=None) >> A(r=1) % A(l=1)
    add(Rule, "join", join, add(Parameter, "k", k))
    add(Initial, A(l=None, r=None), add(Parameter, "N", N))
    add(Observable, "bonds", A(r=ANY))
    add(Observable, "units", A())
    return add.model


def chains_exact(times, N, k):
    """The mean and variance of the bonds. Of n chains, each r end can join the
    l end of the n - 1 others, so n falls by one at a rate k*n*(n - 1)."""
    from scipy.linalg import expm

    n = np.arange(N + 1)
    out = k * n * (n - 1)
    rates = np.diag(-out) + np.diag(out[1:], 1)
    bonds = N - n
    p = np.array([expm(rates * t)[:, N] for t in times])
    mean = p @ bonds
    return mean, p @ bonds**2 - mean**2


def signals(A0=40.0):
    """B binds A's two like sites, and A is switched on at a rate that reads how
    much B is on it: constant and dynamic expressions, a local function, and an
    expression that no rule reads."""
    add = Builder("signals")
    A = add(Monomer, "A", ["b", "b", "s"], {"s": ["u", "p"]})
    B = add(Monomer, "B", ["a"])
    x = add(Tag, "x")
    base, scale = add(Parameter, "base", 0.01), add(Parameter, "scale", 2.0)
    kf = add(Expression, "kf", base * scale)
    bound = add(Observable, "bound", A(b=1) % B(a=1))
    on = add(Observable, "on", A(s="p"))
    local = add(Expression, "local", add(Parameter, "kp", 0.3) * bound(x) ** 2)
    slowed = add(Expression, "slowed", add(Parameter, "kq", 0.5) / (1 + on / 10))
    add(Expression, "score", on + scale * bound)
    add(Rule, "bind", A(b=None) + B(a=None) | A(b=1) % B(a=1), kf, add(Parameter, "kr", 0.4))
    add(Rule, "switch_on", A(s="u") @ x >> A(s="p") @ x, local)
    add(Rule, "switch_off", A(s="p") >> A(s="u"), slowed)
    add(Initial, A(b=MultiState(None, None), s="u"), add(Parameter, "A0", A0))
    add(Initial, B(a=None), add(Expression, "B0", add(Parameter, "per_A", 1.5) * 40))
    return add.model


def table(result) -> np.ndarray:
    """Observables and expressions, by run and time."""
    model = result._model
    names = [o.name for o in model.observables]
    names += [e.name for e in model.expressions_dynamic(include_local=False)]
    runs = result.all if isinstance(result.all, list) else [result.all]
    return np.array([np.column_stack([run[name] for name in names]) for run in runs])


def assert_same_means(ours, theirs, limit):
    """Two sets of independent runs have means no further apart than chance
    leaves them, and equal ones where neither varies."""
    a, b = table(ours), table(theirs)
    assert a.shape[1:] == b.shape[1:]
    error = np.sqrt(a.var(axis=0) / len(a) + b.var(axis=0) / len(b))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    assert (gap <= limit * error + 1e-9).all(), (gap / np.where(error, error, 1)).max()


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a network-free run generated the network")

    monkeypatch.setattr("bngsim.pysb.generate_network", refuse)


@network_free
def test_a_model_without_an_end_to_its_network_has_the_exact_mean_and_variance(method, no_network):
    n, times = 3000, [0.0, 0.7, 2.0, 6.5]
    model = chains()
    result = BngsimSimulator(model, times).run(method=method, n_runs=n, seed=5)
    assert not model.species
    bonds = np.array([run["bonds"] for run in result.observables])
    mean, variance = chains_exact(times, 12, 0.02)
    assert (bonds[:, 0] == 0).all()
    assert np.abs((bonds.mean(axis=0) - mean)[1:] / np.sqrt(variance[1:] / n)).max() < 4
    np.testing.assert_allclose(bonds.var(axis=0)[1:] / variance[1:], 1, atol=0.15)
    assert {run["units"].tobytes() for run in result.observables} == {np.full(4, 12.0).tobytes()}
    np.testing.assert_array_equal(result.tout, [times] * n)
    with pytest.raises(ValueError, match="network-free"):
        _ = result.species


@network_free
def test_expressions_and_changed_parameters_match_ssa(method):
    """The changes reach a rate and an initial amount through expressions."""
    scan = {"scale": [2.0, 0.5], "per_A": [1.5, 3.2], "kp": [0.3, 0.05]}
    times = [0.0, 0.5, 2.0, 6.0]
    sim = BngsimSimulator(signals(), times)
    ours = sim.run(method=method, param_values=scan, n_runs=300, seed=3)
    ssa = sim.run(method="ssa", param_values=scan, n_runs=2000, seed=4)
    for which in range(2):
        rows = slice(which * 300, (which + 1) * 300), slice(which * 2000, (which + 1) * 2000)
        a, b = table(ours)[rows[0]], table(ssa)[rows[1]]
        error = np.sqrt(a.var(axis=0) / len(a) + b.var(axis=0) / len(b))
        assert (np.abs(a.mean(axis=0) - b.mean(axis=0)) <= 4.5 * error + 1e-9).all()
        bound, on, slowed, score = np.moveaxis(a, 2, 0)
        np.testing.assert_allclose(slowed, 0.5 / (1 + on / 10))
        np.testing.assert_allclose(score, on + scan["scale"][which] * bound)


@network_free
def test_a_run_uses_the_value_it_is_given_where_the_xml_rounds_to_it(method):
    """BNG2.pl writes 1/3 into the XML as 0.33333333. RuleMonkey takes that number
    for no change, and works from 1/3."""
    add = Builder("rounded")
    A, third = add(Monomer, "A"), add(Parameter, "third", 1 / 3)
    seen = add(Observable, "seen", A())
    add(Expression, "far", seen + (third - 0.25) * 1e9)
    add(Rule, "decay", A() >> None, add(Parameter, "k", 0.0))
    add(Initial, A(), add(Parameter, "A0", 10.0))
    sim = BngsimSimulator(add.model, [0.0, 1.0])
    result = sim.run(method=method, param_values={"third": 0.33333333}, seed=1)
    want = 10 + (0.33333333 - 0.25) * 1e9
    np.testing.assert_allclose(result.expressions["far"], want, rtol=0, atol=1e-3)


@network_free
def test_network_free_agrees_with_bngsimulator(method):
    """Theirs has no seed: PySB would give each run the same one."""
    model, times = derived(), np.linspace(0, 5, 6)
    ours = BngsimSimulator(model, times).run(method=method, n_runs=400, seed=3)
    theirs = BngSimulator(model, times).run(method="nf", n_runs=60)
    assert ours.observables[0].dtype == theirs.observables[0].dtype
    assert_same_means(ours, theirs, limit=6)


@network_free
def test_network_free_runs_are_ordered_and_seeded(method):
    sim = BngsimSimulator(turnover(), [2.0, 2.5, 4.0])  # from the first time, not from 0
    scan = {"method": method, "n_runs": 10, "param_values": {"A0": [40, 90]}}
    first = table(sim.run(seed=7, **scan))
    assert first[:, 0, 0].tolist() == [40] * 10 + [90] * 10
    np.testing.assert_array_equal(first, table(sim.run(seed=7, num_processors=3, **scan)))
    other = table(sim.run(seed=8, **scan))
    assert len({run.tobytes() for run in np.concatenate([first, other])}) == 40
    drawn = sim.run(method=method)
    seed = drawn.run_kwargs["seed"]
    np.testing.assert_array_equal(table(drawn), table(sim.run(method=method, seed=seed)))


@network_free
def test_initial_amounts_given_to_a_network_free_run(method, no_network):
    """Of a species the model starts with, and of two it does not start with,
    given to the constructor and to run(), whose amounts win."""
    model = derived()
    A, B, C = (model.monomers[name] for name in "ABC")
    one = A(b=MultiState(None, 1)) % B(a=1)
    sim = BngsimSimulator(model, [0.0, 1.0], initials={C(): [3, 5], B(a=None): [4, 4]})
    result = sim.run(method=method, seed=1, initials={one: [2, 8], C(): [6, 7]})
    starts = [(run["AB_motif"][0], run["oC"][0]) for run in result.observables]
    assert starts == [(2, 6), (8, 7)]
    amounts = {str(cp): list(np.broadcast_to(v, 2)) for cp, v in result.initials.items()}
    assert amounts[str(C())] == [6, 7]
    assert amounts[str(B(a=None))] == [4, 4]
    assert amounts[str(A(b=MultiState(None, None)))] == [10, 10]
    # The next run has the constructor's, for one set of amounts and two of parameters.
    sim.initials = {C(): 9}
    result = sim.run(method=method, seed=1, param_values={"B_0": [30, 0]})
    assert [run["oC"][0] for run in result.observables] == [9, 9]
    assert result.observables[1]["AB_motif"].tolist() == [0, 0]


@network_free
def test_a_network_free_run_takes_the_state_an_ode_run_ended_in(method):
    """An array, in the order of the species that run generated."""
    model = turnover()
    sim = BngsimSimulator(model, [0.0, 1.0])
    with pytest.raises(bngsim.UsageError, match="Give a dict"):
        sim.run(method=method, initials=[1, 2])
    end = sim.run(initials=[40, 0]).species[-1]
    with pytest.warns(bngsim.SsaRoundingWarning):
        result = sim.run(method=method, seed=1, initials=end)
    assert table(result)[0, 0].tolist() == [np.floor(x + 0.5) for x in end]
    assert isinstance(result.initials, dict)


def test_a_whole_state_is_not_compared_species_by_species(monkeypatch):
    """PySB compares every two of them as graphs, minutes for a few hundred."""
    from pysb.core import ComplexPattern

    add = Builder("scaffold")
    sites = ["s1", "s2", "s3", "s4", "s5"]
    S = add(Monomer, "S", sites, {site: ["u", "p"] for site in sites})
    k = add(Parameter, "k", 0.5)
    for site in sites:
        add(Rule, f"switch_{site}", S(**{site: "u"}) >> S(**{site: "p"}), k)
    add(Initial, S(**dict.fromkeys(sites, "u")), add(Parameter, "S0", 1000.0))
    add(Observable, "on", S(s1="p"))
    sim = BngsimSimulator(add.model, [0.0, 1.0])
    end = np.round(sim.run().species[-1])
    assert len(end) == 32

    calls = []
    real = ComplexPattern.is_equivalent_to
    monkeypatch.setattr(ComplexPattern, "is_equivalent_to", lambda *a: calls.append(1) or real(*a))
    result = sim.run(method="nf", initials=end, seed=1)
    assert len(calls) <= 4 * 32  # each with the model's one Initial, and not 32 * 31 / 2
    on = [i for i, cp in enumerate(add.model.species) if "s1='p'" in str(cp)]
    assert result.observables["on"][0] == end[on].sum()


@network_free
def test_a_network_free_run_uses_the_model_as_it_is(method, monkeypatch):
    """New values need no new XML, and any other change is seen without one."""
    from bngsim import pysb as module

    made = []
    monkeypatch.setattr(
        module, "_Export", lambda *a, _real=module._Export, **k: made.append(1) or _real(*a, **k)
    )
    model = turnover()
    sim = BngsimSimulator(model, [0.0, 1.0])
    for amount in (100, 7):
        model.parameters["A0"].value = amount
        assert sim.run(method=method).observables["oA"][0] == amount
    sim.run(method=method, param_values={"k": [0.1, 0.2]})
    assert len(made) == 1
    model.add_component(Parameter("C0", 5.0, _export=False))
    model.initials[1].value = model.parameters["C0"]
    assert sim.run(method=method).observables["oB"][0] == 5
    assert len(made) == 2
    # The other engine reads the same one.
    sim.run(method={"nf": "rm", "rm": "nf"}[method])
    sim.run(method=method)
    assert len(made) == 2


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
def test_a_compartment_model_runs_network_free():
    """A size too: each parameter set has an XML of its own."""
    model, times = compartments(), [0.0, 0.5, 2.0]
    scan = {"V_cp": [100.0, 25.0], "kf": [2.0, 1.0]}
    ours = BngsimSimulator(model, times).run(
        method="nf", param_values=scan, n_runs=300, seed=2, num_processors=2
    )
    for which in range(2):
        for name, value in scan.items():
            model.parameters[name].value = value[which]
        model.reset_equations()
        ssa = BngsimSimulator(model, times).run(method="ssa", n_runs=2000, seed=3)
        a, b = table(ours)[which * 300 : (which + 1) * 300], table(ssa)
        error = np.sqrt(a.var(axis=0) / len(a) + b.var(axis=0) / len(b))
        assert (np.abs(a.mean(axis=0) - b.mean(axis=0)) <= 4.5 * error).all()


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
def test_a_population_map_gives_the_exact_mean():
    """B is a count, from its initial amount on and as A turns into it."""
    model = turnover()
    model.add_component(Parameter("lump", 1e4, _export=False))
    B = model.monomers["B"]
    maps = [PopulationMap(B(), model.parameters["lump"])]
    sim = BngsimSimulator(model, [0.0, 1.0, 3.0])
    result = sim.run(method="nf", population_maps=maps, n_runs=1500, seed=4, initials={B(): 50})
    (export,) = sim._exports.values()
    assert 'population="1"' in export.path.read_text()
    counts = np.array([run["oB"] for run in result.observables])
    assert (counts[:, 0] == 50).all()
    t, k, d = np.array([1.0, 3.0]), 0.3, 0.2
    stay, made = np.exp(-d * t), k / (d - k) * (np.exp(-k * t) - np.exp(-d * t))
    mean, variance = 50 * stay + 100 * made, 50 * stay * (1 - stay) + 100 * made * (1 - made)
    # The lumping takes 1e-4 of a time unit for each B made.
    assert np.abs((counts[:, 1:].mean(axis=0) - mean) / np.sqrt(variance / 1500)).max() < 4


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
def test_initial_amounts_beside_a_population_that_starts_empty():
    """BioNetGen adds a count of 0 for C, after the species that are there."""
    add = Builder("late")
    A, B, C = add(Monomer, "A"), add(Monomer, "B"), add(Monomer, "C")
    add(Initial, A(), add(Parameter, "A0", 100.0))
    add(Initial, B(), add(Parameter, "B0", 50.0))
    add(Rule, "make", A() >> C(), add(Parameter, "k", 0.5))
    for M in (A, B, C):
        add(Observable, f"o{M.name}", M())
    maps = [PopulationMap(C(), add(Parameter, "lump", 1e4))]
    sim = BngsimSimulator(add.model, [0.0, 1.0])
    for initials, start in (({B(): 7}, (100, 7, 0)), ({B(): 7, C(): 5}, (100, 7, 5))):
        result = sim.run(method="nf", seed=1, population_maps=maps, initials=initials)
        assert tuple(result.observables[0]) == start


# ─── What is refused ─────────────────────────────────────────────────────────


def test_what_a_network_free_run_cannot_start_from_or_record_is_refused():
    model = derived()
    A, B = model.monomers["A"], model.monomers["B"]
    sim = BngsimSimulator(model, TIMES)
    with pytest.raises(bngsim.UsageError, match="not one whole species"):
        sim.run(method="nf", initials={A(b=1) % B(a=1): 3})
    with pytest.raises(bngsim.UsageError, match="negative amount for B"):
        sim.run(method="nf", initials={B(a=None): -3})
    maps = [PopulationMap(B(a=None), model.parameters["kd"])]
    for method in ("rm", "ssa"):
        with pytest.raises(bngsim.UsageError, match="population_maps is for method='nf' only"):
            sim.run(method=method, population_maps=maps)

    add = Builder("silent")
    add(Initial, add(Monomer, "A")(), add(Parameter, "A0", 5.0))
    add(Rule, "lose", add.model.monomers["A"]() >> None, add(Parameter, "k", 1.0))
    with pytest.raises(bngsim.UsageError, match="Add an Observable"):
        BngsimSimulator(add.model, TIMES).run(method="nf")


def test_amounts_for_a_model_without_an_initial_are_refused():
    """PySB leaves them out of the model it writes, and all would start at 0."""
    add = Builder("empty")
    A = add(Monomer, "A")
    add(Rule, "make", None >> A(), add(Parameter, "k", 1.0))
    add(Observable, "oA", A())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PySB's, of a model with no initial conditions
        with pytest.raises(bngsim.InvalidModelError, match="no Initial"):
            BngsimSimulator(add.model, TIMES).run(method="nf", initials={A(): 5})


@pytest.mark.parametrize(
    ("method", "code", "says"),
    [
        ("pla", "usage.not_supported", "PSA, is a different approximation"),
        ("PLA", "usage.not_supported", "PSA, is a different approximation"),
        ("psa", "usage.unknown_method", "runs 'ode', 'ssa', 'nf' and 'rm'"),
        ("euler", "usage.unknown_method", "runs 'ode', 'ssa', 'nf' and 'rm'"),
    ],
)
def test_other_methods_are_refused(method, code, says):
    with pytest.raises(bngsim.UsageError, match=says) as caught:
        BngsimSimulator(turnover(), TIMES).run(method=method)
    assert caught.value.code == code


@pytest.mark.parametrize(
    ("kwargs", "says"),
    [
        ({"tspan": [0.0, 2.0, 1.0]}, "increasing order"),
        ({"tspan": [0.0]}, "at least two times"),
        ({"n_runs": 0, "method": "ssa"}, "n_runs must be a whole number"),
        ({"n_runs": 2.5, "method": "ssa"}, "n_runs must be a whole number"),
        ({"n_runs": 3}, "repeats a stochastic run"),
        ({"num_processors": 0}, "num_processors must be a whole number"),
        ({"seed": -1, "method": "ssa"}, "seed"),
    ],
    ids=lambda v: str(v) if isinstance(v, dict) else "",
)
def test_a_call_that_cannot_mean_what_it_says_is_refused(kwargs, says):
    with pytest.raises(bngsim.UsageError, match=says):
        BngsimSimulator(turnover(), TIMES).run(**kwargs)


def test_an_unknown_argument_is_refused():
    with pytest.raises(TypeError, match="integrator_options"):
        BngsimSimulator(turnover(), TIMES).run(integrator_options={})


def test_an_amount_for_a_species_that_is_not_in_the_network_is_refused():
    """PySB would write it over the amounts of other species."""
    model = derived()
    sim = BngsimSimulator(model, TIMES)
    B = model.monomers["B"]
    with pytest.raises(bngsim.UsageError, match="not a species of the model's reaction network"):
        sim.run(initials={B(a=1) % B(a=1): 7.0})
    assert_same(model, sim.run(**TIGHT), scipy_run(model, TIMES))  # and the next run is unaffected


# ─── What BNGsim says reaches the caller ─────────────────────────────────────


@pytest.mark.parametrize("num_processors", [1, 2])
def test_a_run_that_fails_raises_bngsims_error_and_says_which(num_processors):
    sim = BngsimSimulator(turnover(), TIMES)
    with pytest.raises(bngsim.SimulationError) as caught:
        sim.run(param_values={"k": [0.3, np.nan, 0.3]}, num_processors=num_processors)
    assert caught.value.__notes__[-1] == "In simulation 1: parameter set 1, run 0."
    # The simulator is not left half set, and does not keep that call's values.
    assert sim.param_values.shape == (1, 4)
    np.testing.assert_allclose(
        sim.run(**TIGHT).observables["oA"], 100 * np.exp(-0.3 * TIMES), rtol=1e-7
    )


@network_free
@pytest.mark.parametrize("num_processors", [1, 2])
def test_a_network_free_run_that_fails_says_which(method, num_processors):
    sim = BngsimSimulator(turnover(), TIMES)
    with pytest.raises(bngsim.BngsimError) as caught:
        sim.run(
            method=method, param_values={"k": [0.3, np.nan, 0.3]}, num_processors=num_processors
        )
    assert caught.value.__notes__[-1] == "In simulation 1: parameter set 1, run 0."
    result = sim.run(method=method, seed=1)
    assert result.nsims == 1
    assert result.observables["oA"][0] == 100
    assert 0 < result.observables["oA"][-1] < 100


def test_what_an_engine_refuses_reaches_the_caller():
    with pytest.raises(bngsim.ModelError, match="cannot run a model with compartments"):
        BngsimSimulator(compartments(), TIMES).run(method="rm")
    with pytest.raises(bngsim.ModelError, match=r"functions read time\(\)"):
        BngsimSimulator(driven(), TIMES).run(method="nf")


def test_the_solver_options_reach_the_solver(monkeypatch):
    seen = []
    real = bngsim.Simulator.run

    def spied(self, *args, **kwargs):
        seen.append(kwargs)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(bngsim.Simulator, "run", spied)
    options = {"rtol": 1e-6, "atol": 1e-5, "max_steps": 700, "max_step": 0.5, "timeout": 60.0}
    sim = BngsimSimulator(turnover(), TIMES)
    sim.run(**options)
    assert options.items() <= seen[0].items()
    sim.run()  # none given: BNGsim's own defaults, not None
    assert not options.keys() & seen[1].keys()


@pytest.mark.parametrize(("method", "A0"), [("ssa", 5e7), ("nf", 2e5), ("rm", 2e5)])
def test_a_timeout_is_raised(method, A0):
    times = np.linspace(0, 100, 1001)  # NFsim looks at the clock at each
    with pytest.raises(bngsim.SimulationTimeout):
        BngsimSimulator(turnover(A0=A0), times).run(method=method, seed=1, timeout=0.05)


def test_bngsims_log_messages_are_not_hidden(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        sim = BngsimSimulator(turnover(A0=10.6), TIMES)
        with pytest.warns(bngsim.SsaRoundingWarning):
            sim.run(method="ssa", seed=1)
            sim.run(method="ssa", seed=2)
    said = [r for r in caplog.records if "non_integer_initial_population" in r.getMessage()]
    assert len(said) == 1  # once, and not again for every call


# ─── PySB's own example models ───────────────────────────────────────────────

# Each in a process of its own: some of them turn PySB's self-export off, and
# the next one imported then fails with a NameError.
_EXAMPLE = """
import importlib, json, sys, warnings
warnings.simplefilter("ignore")
import numpy as np
from bngsim.pysb import BngsimSimulator
from pysb.simulator import ScipyOdeSimulator

name, end = sys.argv[1], float(sys.argv[2])
model = importlib.import_module("pysb.examples." + name).model
times = np.linspace(0, end, 21)
options = {"rtol": 1e-10, "atol": 1e-10}
ours = np.array(BngsimSimulator(model, times).run(max_steps=100_000, **options).species)
theirs = np.array(
    ScipyOdeSimulator(
        model, times, compiler="python", integrator="lsoda",
        integrator_options={**options, "mxstep": 100_000},
    ).run().species
)
print("RESULT" + json.dumps(float(np.abs(ours - theirs).max() / np.abs(theirs).max())))
"""


@pytest.mark.parametrize(
    ("name", "end"),
    [
        ("bax_pore", 100),
        ("bngwiki_egfr_simple", 60),
        ("expression_observables", 10),
        ("fixed_initial", 10),
        ("kinase_cascade", 600),
        ("localfunc", 10),
        ("robertson", 40),
        ("synth_deg", 10),
        ("time", 10),
    ],
)
def test_a_pysb_example_matches_scipy(name, end):
    out = subprocess.run(
        [sys.executable, "-c", _EXAMPLE, name, str(end)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT")]
    assert line, out.stderr[-3000:]
    assert json.loads(line[0][len("RESULT") :]) < 1e-6
