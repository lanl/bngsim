"""PSA partial-scaling diagnostics + cost/precision decision helper (GH #15).

Exercises the full path: C++ dwell-time accumulation in ssa_simulator.cpp →
pybind SsaDiagnostics fields → Result.psa_diagnostics dict → psa_cost_decision.

The reference model is a birth–death process ∅ → A (rate k), A → ∅ (rate d·A),
whose steady state is A ~ Poisson(k/d). With k/d large and N_c ≪ k/d, PSA scales
both channels by m ≈ ⌊(k/d)/N_c⌋, so the diagnostics have predictable values.
"""

import math

import bngsim
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder


def _birth_death(k: float, d: float, a0: float):
    """∅ -> A at rate k;  A -> ∅ at rate d*A.  Steady state A ~ Poisson(k/d)."""
    b = ModelBuilder()
    b.add_parameter("k", k)
    b.add_parameter("d", d)
    a = b.add_species("A", a0)
    b.add_reaction([], [a], "elementary", "k")  # reaction index 1: synthesis
    b.add_reaction([a], [], "elementary", "d")  # reaction index 2: death
    return bngsim.Model(_core=b.build())


def _psa_result(poplevel: float, *, k=2000.0, d=1.0, seed=20260716):
    model = _birth_death(k, d, k / d)
    sim = bngsim.Simulator(model, method="psa", poplevel=poplevel)
    return sim.run((0.0, 10.0), n_points=51, seed=seed)


# ─────────────────────────── diagnostics shape / activation ───────────────────


def test_psa_diagnostics_active_and_shaped():
    p = _psa_result(poplevel=100.0).psa_diagnostics
    assert p["active"] is True
    # 1-based reaction indices, parallel to every per-reaction list.
    assert p["reaction_index"] == [1, 2]
    for key in ("mbar", "qexc", "mbar_integral", "qexc_integral"):
        assert len(p[key]) == 2, key
    assert p["time"] > 0.0
    # Steady state ~2000, N_c=100 ⇒ m ≈ 20 on both channels.
    assert all(m > 5.0 for m in p["mbar"])
    assert all(q > 0.0 for q in p["qexc"])
    assert p["exact_event_integral"] > p["scaled_event_integral"] > 0.0
    assert p["speedup"] > 5.0
    # Scaling engaged: peak population crossed the 2·N_c activation threshold.
    assert p["peak_population"] >= 2 * 100.0
    assert p["activation_crossed"] is True


def test_psa_diagnostics_internal_consistency():
    p = _psa_result(poplevel=100.0).psa_diagnostics
    # ŝ is exactly the ratio of the two event integrals.
    assert math.isclose(
        p["speedup"], p["exact_event_integral"] / p["scaled_event_integral"], rel_tol=1e-12
    )
    # Averages are the integrals divided by the horizon T.
    t = p["time"]
    assert np.allclose(p["mbar"], np.array(p["mbar_integral"]) / t)
    assert np.allclose(p["qexc"], np.array(p["qexc_integral"]) / t)
    # For (near-)homogeneous scaling the measured speedup tracks the mean m̄.
    assert math.isclose(p["speedup"], float(np.mean(p["mbar"])), rel_tol=0.1)


def test_exact_ssa_leaves_psa_diagnostics_inactive():
    model = _birth_death(2000.0, 1.0, 2000.0)
    res = bngsim.Simulator(model, method="ssa").run((0.0, 10.0), n_points=51, seed=1)
    p = res.psa_diagnostics
    assert p["active"] is False
    assert p["reaction_index"] == []
    assert p["mbar"] == [] and p["qexc"] == []
    assert p["peak_population"] == 0.0
    assert p["activation_crossed"] is False
    assert math.isnan(p["speedup"])


def test_psa_with_huge_poplevel_never_scales():
    # N_c far above the population: ⌊N/N_c⌋ = 0 ⇒ m ≡ 1, so the run is pathwise
    # identical to exact SSA and the activation signal stays low.
    p = _psa_result(poplevel=1e9).psa_diagnostics
    assert p["active"] is True  # the run *used* method="psa"...
    assert all(math.isclose(m, 1.0) for m in p["mbar"])  # ...but nothing scaled
    assert all(math.isclose(q, 0.0, abs_tol=1e-9) for q in p["qexc"])
    assert math.isclose(p["speedup"], 1.0, rel_tol=1e-9)
    assert p["activation_crossed"] is False


def test_psa_instrumentation_preserves_mean():
    # Sanity: the accumulation does not perturb the trajectory — PSA mean of A
    # still matches the analytic steady state k/d = 2000.
    model = _birth_death(2000.0, 1.0, 2000.0)
    sim = bngsim.Simulator(model, method="psa", poplevel=100.0)
    a_ends = []
    for s in range(40):
        res = sim.run((0.0, 12.0), n_points=13, seed=1000 + s)
        a_ends.append(float(res.species[-1, 0]))
    mean_a = float(np.mean(a_ends))
    se = math.sqrt(2000.0 / len(a_ends))
    assert abs(mean_a - 2000.0) < 5 * se, f"PSA mean A={mean_a:.1f} vs 2000 (5·SE={5 * se:.1f})"


# ─────────────────────────── decision helper ─────────────────────────────────


def test_cost_decision_mean_rule():
    # Mean: net win iff ŝ > ρ; cost ratio ρ/ŝ.
    d = bngsim.psa_cost_decision(speedup=10.0, rho=4.0, kind="mean")
    assert d["net_win"] is True
    assert math.isclose(d["threshold"], 4.0)
    assert math.isclose(d["cost_ratio"], 0.4)
    assert bngsim.psa_cost_decision(speedup=3.0, rho=4.0, kind="mean")["net_win"] is False
    # Break-even at ŝ = ρ.
    assert math.isclose(
        bngsim.psa_cost_decision(speedup=4.0, rho=4.0, kind="mean")["cost_ratio"], 1.0
    )


def test_cost_decision_variance_rule_gaussian():
    # Gaussian variance: net win iff ŝ > ρ²; cost ratio ρ²/ŝ.
    d = bngsim.psa_cost_decision(speedup=20.0, rho=4.0, kind="variance")
    assert math.isclose(d["threshold"], 16.0)
    assert math.isclose(d["cost_ratio"], 0.8)
    assert d["net_win"] is True
    assert bngsim.psa_cost_decision(speedup=10.0, rho=4.0, kind="variance")["net_win"] is False


def test_cost_decision_variance_non_gaussian_kurtosis():
    # Non-Gaussian: the (κ_s−1)/(κ_0−1) factor multiplies ρ²/ŝ.
    d = bngsim.psa_cost_decision(
        speedup=20.0, rho=4.0, kind="variance", kappa_scaled=5.0, kappa_true=3.0
    )
    # factor = (5-1)/(3-1) = 2 ⇒ threshold = 2·16 = 32.
    assert math.isclose(d["threshold"], 32.0)
    assert math.isclose(d["cost_ratio"], 1.6)
    assert d["net_win"] is False


def test_cost_decision_ideal_homogeneous_matches_notes():
    # docs/notes.tex Cor. "Ideal homogeneous scaling": with v_s ≈ m·v0 and
    # ŝ ≈ m (so ρ = ŝ), mean cost is ≈ unchanged while variance cost ≈ ×m.
    m = 18.0
    mean = bngsim.psa_cost_decision(speedup=m, rho=m, kind="mean")
    var = bngsim.psa_cost_decision(speedup=m, rho=m, kind="variance")
    assert math.isclose(mean["cost_ratio"], 1.0)  # unchanged
    assert math.isclose(var["cost_ratio"], m)  # multiplied by ~m


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speedup": 0.0, "rho": 2.0},
        {"speedup": -1.0, "rho": 2.0},
        {"speedup": 2.0, "rho": 0.0},
        {"speedup": 2.0, "rho": -1.0},
        {"speedup": 2.0, "rho": 2.0, "kind": "bogus"},
        {"speedup": 2.0, "rho": 2.0, "kind": "variance", "kappa_scaled": 1.0},
        {"speedup": 2.0, "rho": 2.0, "kind": "variance", "kappa_true": 0.5},
    ],
)
def test_cost_decision_validation(kwargs):
    with pytest.raises(ValueError):
        bngsim.psa_cost_decision(**kwargs)


def test_cost_decision_rho_is_required():
    # ρ is not derivable from the scaled run alone, so the helper requires it.
    with pytest.raises(TypeError):
        bngsim.psa_cost_decision(10.0)  # type: ignore[call-arg]


# ─────────────────────────── a stacked batch of PSA runs ──────────────────────


def _stacked(seeds=(1, 2, 3), poplevel=100.0):
    runs = [_psa_result(poplevel=poplevel, seed=s) for s in seeds]
    return runs, bngsim.Result.squeeze(runs)


def test_a_stack_keeps_each_runs_psa_report():
    """Each run's report is kept as it was, in stacking order. The stack's own
    report read inactive, as if the batch had run exact SSA."""
    runs, stack = _stacked()
    assert stack.psa_diagnostics_per_run == [r.psa_diagnostics for r in runs]
    summary = stack.psa_diagnostics
    assert summary["active"] is True
    assert summary["peak_population"] == max(r.psa_diagnostics["peak_population"] for r in runs)
    assert summary["activation_crossed"] is True
    # The per-reaction statistics are not combined into one.
    for key in ("reaction_index", "mbar", "qexc", "mbar_integral", "qexc_integral"):
        assert summary[key] == [], key


def test_a_stacks_integrals_are_its_runs_sums():
    """Issue #1953: the stack's report was the inactive dict with ``active``
    set, so ``time`` and both integrals read 0.0 beside ``active = True``."""
    runs, stack = _stacked()
    per_run = [r.psa_diagnostics for r in runs]
    summary = stack.psa_diagnostics
    exact = math.fsum(d["exact_event_integral"] for d in per_run)
    scaled = math.fsum(d["scaled_event_integral"] for d in per_run)
    assert exact > scaled > 0.0
    assert summary["exact_event_integral"] == exact
    assert summary["scaled_event_integral"] == scaled
    assert summary["speedup"] == exact / scaled
    # Between the runs' own ratios, as a pooled ratio is.
    assert min(d["speedup"] for d in per_run) <= summary["speedup"]
    assert summary["speedup"] <= max(d["speedup"] for d in per_run)
    assert summary["time"] == 10.0 == per_run[0]["time"]


def test_run_replicates_stack_feeds_the_cost_decision():
    """The issue's own call: ``psa_cost_decision`` on an ensemble's ``speedup``
    raised UsageError ("speedup must be > 0, got nan") on every ensemble."""
    model = _birth_death(2000.0, 1.0, 2000.0)
    sim = bngsim.Simulator(model, method="psa", poplevel=100.0)
    stack = sim.run_replicates(3, seed=1, t_span=(0.0, 1.0), n_points=11, squeeze=True)
    summary = stack.psa_diagnostics
    per_run = stack.psa_diagnostics_per_run
    assert len(per_run) == 3 and all(d["active"] for d in per_run)
    assert summary["time"] == 1.0
    assert summary["exact_event_integral"] == math.fsum(d["exact_event_integral"] for d in per_run)
    assert summary["scaled_event_integral"] == math.fsum(
        d["scaled_event_integral"] for d in per_run
    )
    decision = bngsim.psa_cost_decision(summary["speedup"], 1.5)
    assert decision["speedup"] == summary["speedup"] > 1.0
    assert decision["net_win"] is True


def test_reports_that_disagree_on_the_time_give_no_one_time():
    """Result.squeeze refuses rows on different time grids, so its runs share
    their horizon; the stack's report is still not given one run's time where
    the reports it is made from (a loaded file's, say) disagree."""
    from bngsim._result import _stacked_psa_diagnostics

    one = dict(_psa_result(poplevel=100.0).psa_diagnostics)
    two = dict(one, time=2 * one["time"])
    summary = _stacked_psa_diagnostics([one, two], replicates=True)
    assert math.isnan(summary["time"])
    assert summary["exact_event_integral"] == 2 * one["exact_event_integral"]
    assert summary["speedup"] == one["speedup"]
    model = _birth_death(2000.0, 1.0, 2000.0)
    sim = bngsim.Simulator(model, method="psa", poplevel=100.0)
    runs = [sim.run((0.0, t), n_points=11, seed=7, start="initial") for t in (1.0, 2.0)]
    with pytest.raises(bngsim.UsageError, match="Cannot squeeze"):
        bngsim.Result.squeeze(runs)


def _same_report(one, two) -> bool:
    """Equal key by key, a NaN equal to a NaN."""
    return one.keys() == two.keys() and all(
        (isinstance(v, float) and math.isnan(v) and math.isnan(two[k])) or v == two[k]
        for k, v in one.items()
    )


def _not_pooled(summary, time):
    assert summary["active"] is True
    assert summary["time"] == time
    for key in ("exact_event_integral", "scaled_event_integral", "speedup"):
        assert math.isnan(summary[key]), key


def test_a_scans_stack_has_no_one_speedup():
    """Rows at different parameter values are not replicates. Pooled, the row
    with the most events decided the ratio (33.4 for rows at 16.8 and 40.8),
    and ``psa_cost_decision`` on it answered for no row."""
    model = _birth_death(2000.0, 1.0, 2000.0)
    sim = bngsim.Simulator(model, method="psa", poplevel=100.0)
    stack = sim.parameter_scan(
        "k", [500.0, 8000.0], t_span=(0.0, 1.0), n_points=11, seed=1, squeeze=True
    )
    rows = [d["speedup"] for d in stack.psa_diagnostics_per_run]
    assert len(rows) == 2 and rows[1] > 1.5 * rows[0] > 1.5
    _not_pooled(stack.psa_diagnostics, 1.0)
    assert stack.psa_diagnostics["peak_population"] == max(
        d["peak_population"] for d in stack.psa_diagnostics_per_run
    )
    with pytest.raises(bngsim.UsageError, match="psa_diagnostics_per_run"):
        bngsim.psa_cost_decision(stack.psa_diagnostics["speedup"], 20.0)
    # Each row's own still decides.
    assert bngsim.psa_cost_decision(rows[1], 20.0)["net_win"] is True
    assert bngsim.psa_cost_decision(rows[0], 20.0)["net_win"] is False


def test_a_stack_with_an_exact_ssa_row_has_no_one_speedup():
    """An exact row's events are in neither integral, so the PSA rows' ratio is
    not the stack's."""
    model = _birth_death(2000.0, 1.0, 2000.0)
    exact = bngsim.Simulator(model, method="ssa").run((0.0, 10.0), n_points=51, seed=1)
    scaled = _psa_result(poplevel=100.0, seed=2)
    summary = bngsim.Result.squeeze([exact, scaled]).psa_diagnostics
    assert exact.psa_diagnostics["active"] is False
    _not_pooled(summary, 10.0)
    assert summary["peak_population"] == scaled.psa_diagnostics["peak_population"]


def test_a_stack_that_repeats_a_seed_has_no_one_speedup():
    runs, _ = _stacked(seeds=(1, 1))
    _not_pooled(bngsim.Result.squeeze(runs).psa_diagnostics, 10.0)


def test_a_single_run_has_one_report_per_run():
    run = _psa_result(poplevel=100.0)
    assert run.psa_diagnostics_per_run == [run.psa_diagnostics]


def test_a_stack_of_exact_ssa_runs_stays_inactive():
    model = _birth_death(2000.0, 1.0, 2000.0)
    runs = [
        bngsim.Simulator(model, method="ssa").run((0.0, 1.0), n_points=3, seed=s) for s in (1, 2)
    ]
    stack = bngsim.Result.squeeze(runs)
    assert stack.psa_diagnostics["active"] is False
    assert [d["active"] for d in stack.psa_diagnostics_per_run] == [False, False]


def test_a_stack_of_stacks_keeps_every_run():
    _, stack = _stacked(seeds=(1, 2))
    more, _ = _stacked(seeds=(3,))
    nested = bngsim.Result.squeeze([stack, bngsim.Result.squeeze([*more, *more])])
    assert len(nested.psa_diagnostics_per_run) == 4
    assert nested.psa_diagnostics["active"] is True
    # And reports what the four runs stacked at once report.
    flat = bngsim.Result.squeeze(
        [bngsim.Result.squeeze([r]) for r in _stacked(seeds=(1, 2, 3, 3))[0]]
    )
    assert _same_report(nested.psa_diagnostics, flat.psa_diagnostics)


def test_a_stacks_psa_reports_survive_save_and_load(tmp_path):
    pytest.importorskip("h5py")
    _, stack = _stacked()
    path = tmp_path / "stack.h5"
    stack.save(path)
    loaded = bngsim.Result.load(path)
    assert loaded.psa_diagnostics_per_run == stack.psa_diagnostics_per_run
    assert loaded.psa_diagnostics == stack.psa_diagnostics
    assert loaded.psa_diagnostics["exact_event_integral"] > 0.0
    # And a scan's stack, which has no one speedup, loads with none.
    model = _birth_death(2000.0, 1.0, 2000.0)
    sim = bngsim.Simulator(model, method="psa", poplevel=100.0)
    scan = sim.parameter_scan(
        "k", [500.0, 8000.0], t_span=(0.0, 1.0), n_points=11, seed=1, squeeze=True
    )
    scan.save(tmp_path / "scan.h5")
    reloaded = bngsim.Result.load(tmp_path / "scan.h5")
    _not_pooled(reloaded.psa_diagnostics, 1.0)
    assert _same_report(reloaded.psa_diagnostics, scan.psa_diagnostics)


def test_a_stack_saved_with_zero_integrals_loads_with_its_runs_sums(tmp_path):
    """A file written before issue #1953 holds 0.0 for the stack's time and
    integrals beside its runs' own reports, and is read from those."""
    h5py = pytest.importorskip("h5py")
    _, stack = _stacked()
    path = tmp_path / "old_stack.h5"
    stack.save(path)
    with h5py.File(path, "r+") as f:
        attrs = f["psa_diagnostics"].attrs
        for key in ("time", "exact_event_integral", "scaled_event_integral"):
            attrs[key] = 0.0
        attrs["speedup"] = float("nan")
    loaded = bngsim.Result.load(path)
    assert loaded.psa_diagnostics == stack.psa_diagnostics
