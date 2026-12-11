"""Canonical clone() correctness tests.

This file is the load-bearing exercise of `NetworkModel::clone()`. Each
per-instance field of `NetworkModel::Impl` should be exercised by at
least one test here. **When adding a new per-instance field to `Impl`,
add a corresponding case below** — silent clone-related bugs (events
silently dropped pre-Phase-5b; species variables not rebound) are the
class of regression this file is meant to catch.

`Impl` per-instance fields covered (model_impl.hpp:68-100):
  * `species`               — `test_clone_basic_*`, every test
  * `observables`           — `test_clone_with_observable`
  * `parameters` (literal)  — every test
  * `parameters` (expression)— `test_clone_expression_parameter`
  * `functions`             — `test_clone_with_function`
  * `has_functions`         — implied by `test_clone_with_function`
  * `functions_use_time`    — `test_clone_carries_functions_use_time`
  * `current_time`          — `test_clone_current_time_independent`
  * `evaluator` (rebinding) — every test compiles expressions in clones
  * `table_functions`       — `test_clone_with_table_function`
  * `events`                — `test_clone_with_events_full_l3_flags`
  * Species variable rebind — `test_clone_event_trigger_references_species`,
                              `test_clone_skips_species_names_it_cannot_register`
  * `ic_state_dirty` +
    `pending_sens_seed`     — `test_clone_carries_pending_sensitivity_seed`
  * `baseline_sens_seed`    — `test_clone_carries_baseline_sensitivity_seed`
  * `ic_baseline_saved`     — `test_clone_carries_ic_baseline_saved`
  * `branch_params` +
    `probe_ids`             — `test_clone_carries_branch_slots_and_probes`

`SharedModelData` (model_impl.hpp:32-64) is shared via `shared_ptr<const>`
post-build; clones share the pointer, so the only correctness assertion
needed is that mutating one clone's per-instance state never reaches the
original (covered in `test_clone_mutations_independent_*`).
"""

import math

import numpy as np
import pytest
from bngsim._bngsim_core import (
    CvodeSimulator,
    ModelBuilder,
    SsaSimulator,
    TimeSpec,
)


def _ts(t_end, n_points, t_start=0.0):
    ts = TimeSpec()
    ts.t_start = t_start
    ts.t_end = t_end
    ts.n_points = n_points
    return ts


# ─── Basic state independence ────────────────────────────────────────────────


def test_clone_basic_ode_equivalence():
    """Original and clone produce identical ODE trajectories from the same
    initial state.

    Covers: species, parameters (literal), evaluator (parameter rebinding).
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.3)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    # Clone BEFORE either sim runs (each sim mutates species concentrations).
    clone = model.clone()
    r_a = CvodeSimulator(model).run(_ts(10.0, 21))
    r_b = CvodeSimulator(clone).run(_ts(10.0, 21))

    np.testing.assert_allclose(r_a.species_data, r_b.species_data, rtol=1e-12)


def test_clone_basic_ssa_equivalence_matched_seed():
    """Original and clone produce byte-identical SSA traces at matched seed.

    Covers: species, parameters, evaluator. Matched-seed determinism is the
    load-bearing invariant — any per-instance state drift would surface as a
    seed-1 trace difference.
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.3)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    clone = model.clone()
    r_a = SsaSimulator(model).run(_ts(10.0, 21), 1)
    r_b = SsaSimulator(clone).run(_ts(10.0, 21), 1)

    # Byte-identical (deterministic SSA at matched seed; no per-instance drift)
    np.testing.assert_array_equal(r_a.species_data, r_b.species_data)


# ─── Mutation independence ───────────────────────────────────────────────────


def test_clone_mutations_independent_set_param():
    """Mutating clone via set_param does not affect the original.

    Covers: parameters (deep-copy independence).
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.3)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    clone = model.clone()
    # Set the clone's k to a very different value; original should be untouched.
    clone.set_param("k", 5.0)
    assert model.get_param("k") == 0.3
    assert clone.get_param("k") == 5.0

    r_orig = CvodeSimulator(model).run(_ts(10.0, 21))
    r_clone = CvodeSimulator(clone).run(_ts(10.0, 21))

    # Original: S(10) = 100 * exp(-3) ≈ 5; clone: 100 * exp(-50) ≈ 0
    # CVODE's default atol=1e-8 floors clone's tail near atol level.
    s_orig_end = r_orig.species_data[-1, 0]
    s_clone_end = r_clone.species_data[-1, 0]
    assert s_orig_end > 1.0, f"original S(10)={s_orig_end} should still be ~5"
    assert s_clone_end < 1e-6, f"clone S(10)={s_clone_end} should be near zero (k=5)"


def test_clone_mutations_independent_species():
    """Setting concentration on the clone does not bleed through to the
    original. Covers: species (deep-copy independence).
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.0)  # no decay
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    clone = model.clone()
    clone.set_concentration("S", 999.0)

    r_orig = CvodeSimulator(model).run(_ts(1.0, 2))
    r_clone = CvodeSimulator(clone).run(_ts(1.0, 2))

    assert r_orig.species_data[0, 0] == 100.0
    assert r_clone.species_data[0, 0] == 999.0


def test_clone_mutations_on_original_dont_affect_clone():
    """Symmetry check: mutating the original after clone() does not
    affect the already-cloned instance.
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.3)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    clone = model.clone()
    # Capture clone's expected behavior FIRST. reset() before/after each run
    # so concentration leakage from one run to the next doesn't confound the
    # comparison.
    clone.reset()
    r_clone_before = CvodeSimulator(clone).run(_ts(10.0, 21))
    # Mutate the original
    model.set_param("k", 5.0)
    # Clone's parameters must be unaffected; behavior must match the pre-set run.
    assert clone.get_param("k") == 0.3
    clone.reset()
    r_clone_after = CvodeSimulator(clone).run(_ts(10.0, 21))
    np.testing.assert_allclose(r_clone_before.species_data, r_clone_after.species_data, rtol=1e-12)


# ─── Observables ─────────────────────────────────────────────────────────────


def test_clone_with_observable():
    """Observable (totalled species count) computes correctly on the clone.

    Covers: observables (deep-copy + evaluator rebinding to &obs.total).
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.0)
    s1 = b.add_species("S1", 10.0)
    s2 = b.add_species("S2", 20.0)
    b.add_observable("total", [(s1, 1.0), (s2, 1.0)])
    b.add_reaction([], [s1], "elementary", "k")  # k=0, no-op
    model = b.build()

    clone = model.clone()
    r = CvodeSimulator(clone).run(_ts(1.0, 2))
    obs_data = np.array(r.observable_data)
    assert obs_data[0, 0] == 30.0, f"clone observable={obs_data[0, 0]}, expected 30"


# ─── Expression parameters ───────────────────────────────────────────────────


def test_clone_expression_parameter():
    """Parameter whose value is computed from a string expression must be
    re-compiled in the clone's evaluator. Covers: parameters with
    `is_expression=True` + evaluator-cache string-based re-compile.
    """
    b = ModelBuilder()
    b.add_parameter("k_base", 0.5)
    # k = 2 * k_base via expression
    b.add_parameter("k", 0.0, expression="2 * k_base", is_expression=True)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    clone = model.clone()
    r_orig = CvodeSimulator(model).run(_ts(2.0, 2))
    r_clone = CvodeSimulator(clone).run(_ts(2.0, 2))

    # S(2) = 100 * exp(-2 * 2 * 0.5) = 100 * exp(-2) ≈ 13.53
    expected = 100.0 * math.exp(-2.0)
    assert abs(r_orig.species_data[-1, 0] - expected) < 0.5
    np.testing.assert_allclose(r_orig.species_data, r_clone.species_data, rtol=1e-10)


# ─── Functions ───────────────────────────────────────────────────────────────


def test_clone_with_function():
    """Function (var-param-bound expression) used in a Functional rate
    law evaluates correctly on the clone. Covers: functions, has_functions,
    function expression re-compile in cloned evaluator.

    The body of a Functional rate law is `rate_fn` (a parameter slot
    populated each step from the function's expression). The `Functional`
    rate-law type also multiplies by the species-factor, so the effective
    decay rate is rate_fn * S. Asserting clone-equals-original is the
    correctness check we care about; the absolute value is decoupled.
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.5)
    b.add_function("rate_fn", "k * 2")  # function body lands in `rate_fn` param slot
    b.add_parameter("rate_fn", 0.0)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "functional", "rate_fn")
    model = b.build()

    clone = model.clone()
    r_orig = CvodeSimulator(model).run(_ts(2.0, 2))
    r_clone = CvodeSimulator(clone).run(_ts(2.0, 2))

    # Both must agree to floating-point precision.
    np.testing.assert_allclose(r_orig.species_data, r_clone.species_data, rtol=1e-10)
    # Sanity: function evaluated correctly (S decayed)
    assert r_orig.species_data[-1, 0] < 100.0


# ─── Table functions ─────────────────────────────────────────────────────────


def test_clone_with_table_function():
    """Table functions are re-created in the clone (not just deep-copied —
    they're registered as ExprTk callables via define_function).
    Covers: table_functions, register_table_function_ on the clone.
    """
    # Build via from_net stub since add_table_function lives on the high-level
    # Model object (post-build). Use a simple .net via a fixture, or construct
    # a hand-written model. Here we rely on the C++ ModelBuilder + Model's
    # post-build add_table_function; the underlying NetworkModel.clone() is
    # what's under test.
    import bngsim

    b = ModelBuilder()
    b.add_parameter("k", 0.0)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    core = b.build()
    model = bngsim.Model(_core=core)
    # Constant tfun: scale(t) = 2 for all t. Nothing in the model reads it.
    with pytest.warns(UserWarning, match="nothing in the model reads"):
        model.add_table_function("scale", times=[0, 100], values=[2.0, 2.0])

    clone = model.clone()
    # Both should have one table function in the cloned core
    assert clone._core.n_table_functions == 1
    assert clone._core.table_function_names == ["scale"]
    # Simulating both should succeed (table function callable in clone's evaluator)
    r_orig = CvodeSimulator(model._core).run(_ts(1.0, 2))
    r_clone = CvodeSimulator(clone._core).run(_ts(1.0, 2))
    np.testing.assert_allclose(r_orig.species_data, r_clone.species_data, rtol=1e-12)


def test_clone_carries_functions_use_time():
    """The SSA's time-dependence gate survives `clone()` (issue #654).

    `functions_use_time` is decided from the expression text at build time, and
    clones are what `run_replicates` hands each worker — a flag that did not
    carry would leave every replicate running the unsub-stepped loop while the
    original reported the gate as set. Both ways in are checked: a function that
    names `time` and a function that calls a time-indexed table function, both
    plain data on the clone. A table added after build is called by nothing, so
    it sets the gate on neither (issue #772).
    """
    import bngsim

    def _decay(func_expr):
        b = ModelBuilder()
        s_idx = b.add_species("S", 100.0)
        b.add_species("P", 0.0)
        b.add_function("kf", func_expr)
        b.add_reaction([s_idx], [], "functional", "kf")
        return b.build()

    assert _decay("0.1*time()").clone().functions_use_time
    assert not _decay("0.1").clone().functions_use_time

    # A tfun the builder declares as kf's body, read on the clock, sets it.
    b = ModelBuilder()
    s_idx = b.add_species("S", 100.0)
    b.add_function("kf", "0.1")
    b.add_inline_table_function_spec("kf", [0.0, 100.0], [0.1, 0.1], "time", "linear")
    b.add_reaction([s_idx], [], "functional", "kf")
    core = b.build()
    assert core.functions_use_time
    assert core.clone().functions_use_time

    # One added post-build is called by no expression, and leaves it unset.
    core = _decay("0.1")
    model = bngsim.Model(_core=core)
    with pytest.warns(UserWarning, match="nothing in the model reads"):
        model.add_table_function("scale", times=[0, 100], values=[2.0, 2.0])
    assert not model._core.functions_use_time
    assert not model.clone()._core.functions_use_time


# ─── Events ──────────────────────────────────────────────────────────────────


def test_clone_with_events_full_l3_flags():
    """Events with the full set of L3 flags survive cloning. Covers:
    `events` deep-copy, per-event expression re-compile (trigger, priority_expr,
    delay_expr, assignment-RHS), and the SBML-L3 flag preservation.
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.0)
    s_idx = b.add_species("S", 0.0)
    b.add_event(
        "rich",
        "time() >= 1",
        [(s_idx, "100")],
        priority_expr="2 * k + 1",  # state-dependent priority
        persistent=False,
        initial_value=False,
        use_values_from_trigger_time=True,
    )
    model = b.build()

    clone = model.clone()
    r_orig = CvodeSimulator(model).run(_ts(2.0, 21))
    r_clone = CvodeSimulator(clone).run(_ts(2.0, 21))

    # Both must fire the event; S goes from 0 to 100 at t≥1
    assert r_orig.species_data[-1, 0] == 100.0
    np.testing.assert_array_equal(r_orig.species_data, r_clone.species_data)


def test_clone_event_trigger_references_species():
    """Trigger expression that references a species name compiles in the
    clone's evaluator. Covers: species variable rebinding in clone()
    (the second half of the Phase 5b clone() fix).
    """
    b = ModelBuilder()
    b.add_parameter("k", 1.0)
    s_idx = b.add_species("S", 0.0)
    b.add_reaction([], [s_idx], "elementary", "k")  # ∅ → S at rate 1
    # State-dependent trigger: when S >= 5, set S := 0
    b.add_event("threshold", "S >= 5", [(s_idx, "0")], initial_value=False)
    model = b.build()

    clone = model.clone()
    # Both must successfully compile + fire the event under SSA
    r_orig = SsaSimulator(model.clone()).run(_ts(20.0, 21), 1)
    r_clone = SsaSimulator(clone).run(_ts(20.0, 21), 1)
    # Both must keep S bounded by 5 (event re-fires)
    assert np.array(r_orig.species_data).max() <= 5.0 + 1e-9
    assert np.array(r_clone.species_data).max() <= 5.0 + 1e-9


def test_clone_skips_species_names_it_cannot_register():
    """A species name that is no symbol (a .net species `A()`) or that an
    observable already holds is left out of the evaluator, by build() and by
    clone() alike, and the rest are registered. Each used to be refused by a
    thrown and caught exception, 2 ms of a clone of a 300-species model
    (issue #919); now a refusal is a return value, and the same names are left
    out.
    """
    b = ModelBuilder()
    b.add_parameter("k", 1.0)
    a_idx = b.add_species("A()", 1.0)
    x_idx = b.add_species("X", 0.0)
    s_idx = b.add_species("S", 0.0)
    b.add_observable("X", [(x_idx, 1.0)])  # holds the name before species are registered
    b.add_reaction([a_idx], [x_idx], "elementary", "k")
    b.add_reaction([], [s_idx], "elementary", "k")
    b.add_event("threshold", "S >= 5", [(s_idx, "0")], initial_value=False)
    model = b.build()

    clone = model.clone()
    r_orig = SsaSimulator(model).run(_ts(20.0, 21), 1)  # build()'s registration
    r_clone = SsaSimulator(clone).run(_ts(20.0, 21), 1)
    np.testing.assert_array_equal(np.array(r_orig.species_data), np.array(r_clone.species_data))
    # S is registered in both, so the event that reads it fires in both.
    assert np.array(r_clone.species_data)[:, s_idx].max() <= 5.0 + 1e-9


# ─── current_time / evaluator time pointer ───────────────────────────────────


def test_clone_evaluator_time_pointer_rebound():
    """Each clone's evaluator binds `time()` to the clone's own
    `current_time` field, not the original's. The bug would manifest as
    cross-clone time interference: events with `time()` triggers in one
    model would fire based on the other's current time.

    Covers: `current_time` (per-instance), `evaluator->set_time_ptr` on
    the clone. Tested indirectly via two independent simulations whose
    event triggers reference `time()` — if the time pointer were shared,
    clone's event would fire at original's t, and vice versa.
    """
    b = ModelBuilder()
    s_idx = b.add_species("S", 0.0)
    b.add_event("at_two", "time() >= 2", [(s_idx, "100")], initial_value=False)
    model = b.build()

    clone = model.clone()
    # Run clone first, then original. Each must see its own time progression.
    r_clone = CvodeSimulator(clone).run(_ts(t_end=3.0, n_points=31))
    r_orig = CvodeSimulator(model).run(_ts(t_end=3.0, n_points=31))

    # Both must show event firing at t=2 (S goes from 0 to 100). If time
    # pointers were shared, the second simulator might see a stale time value
    # and either fire too early or too late.
    t = np.array(r_orig.time)
    idx_19 = int(np.argmin(np.abs(t - 1.9)))
    idx_21 = int(np.argmin(np.abs(t - 2.1)))
    assert r_orig.species_data[idx_19, 0] == 0.0
    assert r_orig.species_data[idx_21, 0] == 100.0
    assert r_clone.species_data[idx_19, 0] == 0.0
    assert r_clone.species_data[idx_21, 0] == 100.0


# ─── reset() interaction ─────────────────────────────────────────────────────


def test_clone_reset_independent():
    """`reset()` on the clone restores its own initial concentrations
    without touching the original. Covers: per-instance species + reset
    contract.
    """
    b = ModelBuilder()
    b.add_parameter("k", 0.0)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    # Mutate original
    model.set_concentration("S", 50.0)
    # Clone the (mutated) original
    clone = model.clone()
    assert clone.get_concentration("S") == 50.0
    # Reset clone — restores to 100 (clone's initial_conc carried from build)
    clone.reset()
    assert clone.get_concentration("S") == 100.0
    # Original still has 50
    assert model.get_concentration("S") == 50.0


# ─── Carry-over sensitivity state (GH #210, issue #81) ───────────────────────


def _seeded_model():
    """A model carrying a pending dx/dθ, as a sensitivity run's write-back leaves it."""
    b = ModelBuilder()
    b.add_parameter("k", 0.5)
    s_idx = b.add_species("S", 100.0)
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()
    model.set_pending_sensitivity_seed(np.array([[2.5]]), ["k"])
    model.ic_state_dirty = True
    return model


def test_clone_carries_pending_sensitivity_seed():
    """A clone is a faithful snapshot of the live state, so it must carry that
    state's θ-derivative and the "not fresh-start seedable" flag with it. Covers:
    `ic_state_dirty`, `pending_sens_seed` (+ names).
    """
    model = _seeded_model()
    clone = model.clone()
    assert clone.ic_state_dirty is True
    assert clone.has_pending_sensitivity_seed is True
    np.testing.assert_array_equal(clone.pending_sensitivity_seed(), np.array([[2.5]]))
    assert list(clone.pending_sensitivity_seed_param_names) == ["k"]
    # ...and the two are independent afterward.
    clone.set_pending_sensitivity_seed(np.array([[9.0]]), ["k"])
    np.testing.assert_array_equal(model.pending_sensitivity_seed(), np.array([[2.5]]))


def test_clone_carries_baseline_sensitivity_seed():
    """save_concentrations() hands the carried dx/dθ to the new IC baseline; the
    clone copies `initial_conc`, so it must copy that baseline derivative too or
    the clone's reset() would silently return to a θ-dependent IC with a
    fresh-start seed. Covers: `baseline_sens_seed` (+ names), issue #81.
    """
    model = _seeded_model()
    model.set_concentration("S", 42.0)  # a write leaves S's row of the seed unknown...
    model.set_pending_sensitivity_seed(np.array([[2.5]]), ["k"])  # ...re-arm it
    model.save_concentrations()  # baseline := 42.0, inheriting dx/dθ = 2.5
    assert model.has_baseline_sensitivity_seed is True

    clone = model.clone()
    assert clone.has_baseline_sensitivity_seed is True
    # Move off the baseline: S's row of 2.5 is now unknown (issue #2194).
    clone.set_concentration("S", 7.0)
    assert np.isnan(clone.pending_sensitivity_seed()).all()
    clone.reset()
    assert clone.get_concentration("S") == 42.0
    assert clone.ic_state_dirty is True
    np.testing.assert_array_equal(clone.pending_sensitivity_seed(), np.array([[2.5]]))


def test_clone_carries_ic_baseline_saved():
    """save_concentrations() retires the parameter-named-IC rebuild (issue #79);
    the clone copies the baseline it describes, so it must copy the retirement
    too. Otherwise a clone of a pre-equilibrated model would let the next
    set_param re-resolve a species IC over the captured state — exactly the
    silent discard the flag exists to prevent. Covers: `ic_baseline_saved`.
    """
    b = ModelBuilder()
    b.add_parameter("S0", 100.0)
    b.add_parameter("k", 0.5)
    s_idx = b.add_species("S", 100.0)
    b.add_species_param_ref(s_idx, "S0")
    b.add_reaction([s_idx], [], "elementary", "k")
    model = b.build()

    fresh = model.clone()
    assert fresh.ic_baseline_saved is False
    fresh.set_param("S0", 250.0)
    assert fresh.get_concentration("S") == 250.0

    model.set_concentration("S", 42.0)
    model.save_concentrations()  # baseline := 42.0; the declared IC no longer applies
    assert model.ic_baseline_saved is True

    saved = model.clone()
    assert saved.ic_baseline_saved is True
    saved.set_param("S0", 250.0)
    saved.reset()
    assert saved.get_concentration("S") == 42.0
    # ...and the fresh clone taken before the save is unaffected either way.
    assert fresh.ic_baseline_saved is False


# ─── Branch slots and probes (issue #2051) ──────────────────────────────────


def test_clone_carries_branch_slots_and_probes():
    """A clone of a held copy keeps its branch slots, their values and the
    texts they replace, and its probes, compiled in its own evaluator.
    Covers: branch_params, probe_ids."""
    b = ModelBuilder()
    b.add_parameter("c", 1.5)
    s_idx = b.add_species("S", 1.0)
    b.add_observable("Sobs", [(s_idx, 1.0)])
    b.add_function("rate_fn", "if(Sobs > c, 2, 0.25)")
    b.add_parameter("rate_fn", 0.0)
    b.add_reaction([], [s_idx], "functional", "rate_fn")
    core = b.build()

    held = core._held_copy(["slot0"], [("rate_fn", "if(slot0, 2, 0.25)")], [])
    held._set_branch_values([1.0])
    held._set_probes(["if(Sobs > c, 1, 0)", "Sobs - c"])
    clone = held.clone()
    assert clone._branch_values == [1.0]
    # The slot is read: S = 1 < c, but the held branch is the first.
    assert clone._eval_rhs(0.0, [1.0]) == [2.0]
    assert clone._evaluate_probes(0.0, [3.0]) == [1.0, 1.5]
    # Independent of the copy it came from.
    clone._set_branch_values([0.0])
    assert held._branch_values == [1.0]
    assert held._eval_rhs(0.0, [1.0]) == [2.0]
    assert clone._eval_rhs(0.0, [1.0]) == [0.25]
    # A plain model has neither.
    assert core.clone()._branch_values == []
