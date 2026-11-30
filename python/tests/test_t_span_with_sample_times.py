"""``run(t_span=..., sample_times=...)``: the interval and the times reported in it (issue #2012).

Given both, ``t_span`` is the interval the run integrates and ``sample_times``
the times it reports, as SciPy's ``solve_ivp(f, t_span, y0, t_eval=...)`` has
them. The pair used to drop ``t_span`` without a word: the run started at the
first sample time from the state meant for ``t_span[0]``, so the row labeled
t = 5 held A(0), and BNGsim's own error for SciPy's ``t_eval`` suggested that
very call.

The oracles are the closed form of the bundled ``decay`` example
(A' = -k A, A0 = 100, k = 0.5) and, for the stochastic engines, the run over
the same grid with ``t_span[0]`` put first, which a run given both must
reproduce draw for draw (two legs, one to ``t_span[0]`` and one after, would
draw otherwise).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import Model, Simulator, examples

A0, K = 100.0, 0.5
TOL = {"rtol": 1e-10, "atol": 1e-12}


def _decay_from(t0: float, t) -> np.ndarray:
    """A(t) of a run that starts at A0 at time t0."""
    return A0 * np.exp(-K * (np.asarray(t, dtype=float) - t0))


def _a(result) -> np.ndarray:
    return np.asarray(result.species)[:, list(result.species_names).index("A()")]


@pytest.fixture
def decay() -> Model:
    return examples.load("decay")


@pytest.mark.parametrize(
    "t_span, sample_times",
    [
        ((0, 10), [5, 10]),  # the issue's call
        ((0, 12), [5, 10]),  # the interval past the last sample time
        ((0, 10), [0, 10]),  # both ends sampled: nothing added
        ((2, 10), [2.5, 3, 7.25]),  # neither end sampled, a start other than 0
    ],
)
def test_the_run_integrates_t_span_and_reports_at_the_sample_times(decay, t_span, sample_times):
    r = Simulator(decay).run(t_span=t_span, sample_times=sample_times, start="initial", **TOL)
    np.testing.assert_array_equal(r.time, sample_times)
    np.testing.assert_allclose(_a(r), _decay_from(t_span[0], sample_times), rtol=1e-8)


def test_sample_times_alone_still_set_the_interval(decay):
    r = Simulator(decay).run(sample_times=[5, 10], start="initial", **TOL)
    np.testing.assert_allclose(_a(r), _decay_from(5.0, [5, 10]), rtol=1e-8)


@pytest.mark.parametrize("sample_times", [[-1, 5], [5, 11]])
def test_a_sample_time_outside_t_span_is_refused(decay, sample_times):
    with pytest.raises(bngsim.UsageError, match="lies outside t_span") as e:
        Simulator(decay).run(t_span=(0, 10), sample_times=sample_times)
    assert e.value.code == "usage.conflicting_arguments"
    assert e.value.details["interval"] == [0.0, 10.0]


def test_the_t_eval_error_suggests_a_call_that_is_right(decay):
    sim = Simulator(decay)
    with pytest.raises(TypeError) as e:
        sim.run(t_span=(0, 10), t_eval=[5, 10])
    found = re.search(r"For this call: (sim\.run\(.*\))\.$", str(e.value))
    assert found, str(e.value)
    assert found.group(1) == "sim.run(t_span=(0, 10), sample_times=[5, 10])"
    r = eval(found.group(1), {"sim": sim})  # the call an agent copies
    np.testing.assert_allclose(_a(r), _decay_from(0.0, [5, 10]), rtol=1e-6)


def test_the_model_is_left_at_the_end_of_t_span(decay):
    sim = Simulator(decay)
    sim.run(t_span=(0, 12), sample_times=[5, 10], start="initial", **TOL)
    # The state and the clock are t_span[1]'s, not the last row's.
    assert sim.current_time == 12.0
    assert decay.get_concentration("A()") == pytest.approx(float(_decay_from(0.0, 12)), rel=1e-8)
    # So a run from that state that starts before 12 is the live start #1701
    # warns of; keyed on the last row's time, 10, it would not warn.
    with pytest.warns(bngsim.LiveStartWarning):
        sim.run(t_span=(10, 14), n_points=3)


def test_every_block_holds_only_the_reported_rows(decay, tmp_path):
    # The rows are dropped from the solve's core result, which the state, the
    # sensitivities and the .gdat writer read as well as the species.
    r = Simulator(decay, sensitivity_params=["k"], sensitivity_ic=["A()"]).run(
        t_span=(0, 10), sample_times=[5, 10], start="initial", **TOL
    )
    t = np.array([5.0, 10.0])
    # dA/dk = -A0 t e^(-k t) and dA/dA0 = e^(-k t), for a run from 0.
    np.testing.assert_allclose(
        np.asarray(r.sensitivities)[:, 0, 0], -A0 * t * np.exp(-K * t), rtol=1e-6
    )
    np.testing.assert_allclose(np.asarray(r.sensitivities_ic)[:, 0, 0], np.exp(-K * t), rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(r.state), np.asarray(r.species))
    gdat = tmp_path / "decay.gdat"
    r.to_gdat(gdat)
    rows = np.loadtxt(gdat, comments="#", ndmin=2)
    np.testing.assert_array_equal(rows[:, 0], t)


def test_a_steady_state_stop_ends_on_the_row_it_stopped_at(decay):
    sim = Simulator(decay)
    r = sim.run(
        t_span=(0, 1000),
        sample_times=[5, 10, 100, 500],
        steady_state=True,
        steady_state_tol=1e-6,
        start="initial",
    )
    # |dA/dt| = k A falls below 1e-6 between t = 10 (A = 0.67) and t = 100.
    assert r.solver_stats["steady_state_reached"] == 1
    np.testing.assert_array_equal(r.time, [5, 10, 100])
    np.testing.assert_allclose(_a(r)[:2], _decay_from(0.0, [5, 10]), rtol=1e-6)
    assert sim.current_time == 100.0


def test_a_steady_state_at_the_first_sample_time_leaves_that_row(decay):
    # The solve checks for a steady state from the second row of its grid on,
    # which is the first sample time once t_span[0] is put before it. At t = 40,
    # |dA/dt| = k A = 1e-7 is under the bound, and A = 2e-7 is still resolved.
    sim = Simulator(decay)
    r = sim.run(
        t_span=(0, 1000), sample_times=[40, 500], steady_state=True, steady_state_tol=1e-6,
        start="initial", **TOL,
    )  # fmt: skip
    np.testing.assert_array_equal(r.time, [40])
    np.testing.assert_allclose(_a(r), _decay_from(0.0, [40]), rtol=1e-4)
    assert sim.current_time == 40.0


def test_a_steady_state_first_met_at_t_span_end_keeps_that_row(decay):
    # No sample time is steady (|dA/dt| = 0.34 at 10), and t = 1000 is: the
    # stop comes on the row put in for t_span[1], which is the steady state
    # the result says it reached, so it stays.
    sim = Simulator(decay)
    r = sim.run(
        t_span=(0, 1000), sample_times=[5, 10], steady_state=True, steady_state_tol=1e-6,
        start="initial", **TOL,
    )  # fmt: skip
    assert r.solver_stats["steady_state_reached"] == 1
    np.testing.assert_array_equal(r.time, [5, 10, 1000])
    assert abs(_a(r)[-1]) < 1e-6
    # Not reached, the row put in for t_span[1] goes, as for any run.
    r = sim.run(
        t_span=(0, 12), sample_times=[5, 10], steady_state=True, steady_state_tol=1e-6,
        start="initial", **TOL,
    )  # fmt: skip
    assert r.solver_stats["steady_state_reached"] == 0
    np.testing.assert_array_equal(r.time, [5, 10])


def test_rerun_and_check_make_the_same_run_again(decay):
    r = Simulator(decay).run(t_span=(0, 10), sample_times=[5, 10], start="initial", **TOL)
    assert (r.record["run"]["t_start"], r.record["run"]["t_end"]) == (0.0, 10.0)
    np.testing.assert_allclose(_a(r.rerun()), _a(r), rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert r.check()["ok"]


def test_rerun_at_new_sample_times_keeps_the_runs_interval(decay):
    # rerun() keeps every setting it is not given, t_span among them, so new
    # sample times are reported from a run over the same interval. It used to
    # start at the first of them, from the state meant for 0.
    r = Simulator(decay).run(t_span=(0, 10), n_points=11, start="initial", **TOL)
    np.testing.assert_allclose(
        _a(r.rerun(sample_times=[5, 10])), _decay_from(0.0, [5, 10]), rtol=1e-8
    )


def test_rerun_at_sample_times_past_the_runs_end_runs_on_to_them(decay):
    # As a rerun at sample times always did: the interval reaches the last.
    r = Simulator(decay).run(t_span=(0, 10), n_points=11, start="initial", **TOL)
    again = r.rerun(sample_times=[0, 5, 20])
    np.testing.assert_allclose(_a(again), _decay_from(0.0, [0, 5, 20]), rtol=1e-6)
    assert again.record["run"]["t_end"] == 20.0


def test_rerun_at_earlier_sample_times_ends_at_the_last_of_them(decay):
    # Not at the recorded end: a longer solve that no row would report.
    r = Simulator(decay).run(t_span=(0, 100), n_points=11, start="initial", **TOL)
    again = r.rerun(sample_times=[0, 1, 2])
    assert (again.record["run"]["t_start"], again.record["run"]["t_end"]) == (0.0, 2.0)
    np.testing.assert_allclose(_a(again), _decay_from(0.0, [0, 1, 2]), rtol=1e-8)


def test_rerun_at_a_sample_time_before_the_runs_start_is_refused(decay):
    # The start state was recorded at t = 5; at 0 it would not be the state.
    r = Simulator(decay).run(sample_times=[5, 10], start="initial", **TOL)
    with pytest.raises(bngsim.UsageError, match="keeps the run's start, t = 5") as e:
        r.rerun(sample_times=[0, 5, 10])
    assert e.value.code == "usage.conflicting_arguments"
    # Given a t_span too, the rerun starts from that state where it says.
    again = r.rerun(t_span=(0, 10), sample_times=[0, 5, 10])
    np.testing.assert_allclose(_a(again), _decay_from(0.0, [0, 5, 10]), rtol=1e-8)


def test_the_grid_check_refines_the_interval_outside_the_sample_times(decay, monkeypatch):
    # The grid check reruns at 8x the points. A run given a t_span beside its
    # sample times integrated [0, 5] and [10, 12] too, so those are refined.
    seen = []
    rerun = bngsim.Result.rerun

    def spy(self, **changes):
        out = rerun(self, **changes)
        if "sample_times" in changes:
            seen.append((list(changes["sample_times"]), out.n_times))
        return out

    monkeypatch.setattr(bngsim.Result, "rerun", spy)
    r = Simulator(decay).run(t_span=(0, 12), sample_times=[5, 10], start="initial", **TOL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = r.check(["grid"])
    assert report["ok"], report
    ((times, n),) = seen
    assert times[0] == 0.0 and times[-1] == 12.0
    assert sum(0 < t < 5 for t in times) == 7 and sum(10 < t < 12 for t in times) == 7
    assert n == 25


@pytest.mark.parametrize("method, kwargs", [("ssa", {}), ("psa", {"poplevel": 10})])
def test_a_stochastic_run_is_the_trajectory_of_the_grid_from_t_span_start(method, kwargs):
    model = examples.load("binding")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulator(model, method=method, **kwargs)
        both = sim.run(t_span=(0, 10), sample_times=[2.5, 5, 7], start="initial", seed=3)
        grid = sim.run(sample_times=[0, 2.5, 5, 7, 10], start="initial", seed=3)
    np.testing.assert_array_equal(both.time, [2.5, 5, 7])
    np.testing.assert_array_equal(np.asarray(both.species), np.asarray(grid.species)[1:4])


def test_an_ssa_runs_reaction_statistics_keep_the_reported_rows():
    model = examples.load("binding")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Simulator(model, method="ssa", reaction_stats=True)
        both = sim.run(t_span=(0, 10), sample_times=[2.5, 5, 7], start="initial", seed=3)
        grid = sim.run(sample_times=[0, 2.5, 5, 7, 10], start="initial", seed=3)
    counts = np.asarray(both.reaction_firing_counts)
    assert counts.shape[0] == 3
    np.testing.assert_array_equal(counts, np.asarray(grid.reaction_firing_counts)[1:4])


def _has(flag: str) -> bool:
    from bngsim import _bngsim_core

    return bool(getattr(_bngsim_core, flag, False))


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(
            "nfsim",
            marks=pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in"),
        ),
        pytest.param(
            "rm",
            marks=pytest.mark.skipif(
                not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in"
            ),
        ),
    ],
)
def test_a_network_free_run_is_the_trajectory_of_the_grid_from_t_span_start(
    method, simple_decay_net: Path, nfsim_xml: Path
):
    def sim() -> Simulator:
        return Simulator(
            Model.from_net(str(simple_decay_net)), method=method, xml_path=str(nfsim_xml)
        )

    both = sim().run(t_span=(0, 10), sample_times=[2.5, 5], seed=7)
    grid = sim().run(sample_times=[0, 2.5, 5, 10], seed=7)
    np.testing.assert_array_equal(both.time, [2.5, 5])
    np.testing.assert_array_equal(np.asarray(both.observables), np.asarray(grid.observables)[1:3])
