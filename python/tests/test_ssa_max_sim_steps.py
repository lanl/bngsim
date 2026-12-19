"""``run(max_sim_steps=N)`` caps the reactions an SSA or PSA run fires (issue #2352).

BNG2.pl's ``simulate({max_sim_steps=>N})`` is ``run_network -M N``: the run
fires N reactions and quits at the last one, where it writes one more row. The
keyword does the same for ``method="ssa"`` and ``"psa"``. A run that reaches
the cap returns its result, whose ``ended_by`` reads ``"max_sim_steps"`` and
whose last row is at the last firing's time; the model is left there; and with
the same seed the rows at the grid's times are those of the run without it.

The SSA engine has three loops, and each test that counts firings runs all of
the ones its model can take:

* ``fast``: mass-action rates compiled to C, no events (the default for the
  ``.net`` models here; skipped where the build has no compiler to offer);
* ``discrete``: the same models with ``codegen=False``, and any PSA run;
* ``continuous``: a rate that reads ``time()``, or a rate rule.

Where each expected value comes from is said beside it. Counts and rows that
must be the same run are compared exactly: the cap draws nothing and reorders
nothing, so there is no rounding to allow for.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ConversionError, ConversionWarning
from bngsim._bngsim_core import TimeSpec
from bngsim.convert import parse_bngl_protocol

# 0 -> A at rate k from A = 0. Every firing adds one molecule, so after N
# firings A = N exactly, whatever the seed.
BIRTH = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 0
end species
begin reactions
    1 0 1 k
end reactions
begin groups
    1 A_tot 1
end groups
"""

# The same with a rate that reads the clock, which the continuous loop runs.
# The rate stays in [0.5, 1.5], so it never vanishes.
BIRTH_TIMED = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 0
end species
begin functions
    1 kt() k*(1+0.5*sin(time()))
end functions
begin reactions
    1 0 1 kt
end reactions
begin groups
    1 A_tot 1
end groups
"""

# A -> 0 at rate k per molecule from A = 1000.
DECAY = """begin parameters
    1 k 0.1
end parameters
begin species
    1 A() 1000
end species
begin reactions
    1 1 0 k
end reactions
begin groups
    1 A_tot 1
end groups
"""

# Two reactions that undo each other and a third species, so which reaction
# fires is a draw too: 0 -> A, A -> B, B -> 0.
CHAIN = """begin parameters
    1 kin 40.0
    2 kab 1.0
    3 kout 0.5
end parameters
begin species
    1 A() 5
    2 B() 0
end species
begin reactions
    1 0 1 kin
    2 1 2 kab
    3 2 0 kout
end reactions
begin groups
    1 A_tot 1
    2 B_tot 2
end groups
"""

# The same with the inflow reading the clock (the continuous loop).
CHAIN_TIMED = CHAIN.replace(
    "begin reactions\n    1 0 1 kin",
    "begin functions\n    1 fin() kin*(1+0.5*sin(time()))\nend functions\n"
    "begin reactions\n    1 0 1 fin",
)

NETS = {
    "birth": BIRTH,
    "birth_timed": BIRTH_TIMED,
    "decay": DECAY,
    "chain": CHAIN,
    "chain_timed": CHAIN_TIMED,
}

# loop -> (the birth model that takes it, the chain model, Simulator keywords)
LOOPS = {
    "fast": ("birth", "chain", {}),
    "discrete": ("birth", "chain", {"codegen": False}),
    "continuous": ("birth_timed", "chain_timed", {}),
}


@pytest.fixture
def nets(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name, text in NETS.items():
        path = tmp_path / f"{name}.net"
        path.write_text(text)
        out[name] = str(path)
    return out


def _sim(net: str, method: str = "ssa", **kw) -> bngsim.Simulator:
    if method == "psa":
        kw.setdefault("poplevel", 10)
    return bngsim.Simulator(bngsim.Model.from_net(net), method=method, **kw)


def _need_loop(loop: str, result: bngsim.Result) -> None:
    """Skip the ``fast`` case where the build compiled no propensities: the
    run then took the discrete loop, which its own case covers."""
    if loop == "fast" and result.ssa_diagnostics["propensity_backend"] == "interpreted":
        pytest.skip("no C compiler: the compiled fast loop did not run")


# ── A cap of N is N firings ──────────────────────────────────────────────────


@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("cap", [1, 7, 250])
def test_a_cap_of_n_ends_the_run_at_exactly_n_firings(nets, loop, cap):
    """0 -> A from A = 0 holds A = N after N firings, so a cap of N must leave
    A = N in the last row and in the model: one firing more or fewer is a
    different whole number. The span is long enough to fire about 1000."""
    birth, _, kw = LOOPS[loop]
    sim = _sim(nets[birth], **kw)
    r = sim.run(t_span=(0, 1000), n_points=1001, seed=11, max_sim_steps=cap)
    _need_loop(loop, r)
    assert r.ended_by == "max_sim_steps"
    assert r.observables["A_tot"][-1] == cap  # exact: a count of firings
    assert r.species[-1, 0] == cap
    assert r.solver_stats["n_steps"] == cap
    assert sim.model.get_state()[0] == cap


@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_firing_counts_of_a_capped_run_add_up_to_the_cap(nets, loop):
    """With reaction statistics on, the last row's cumulative firing counts are
    the firings the run made, one per reaction: their sum is the cap, on a model
    where three reactions take turns."""
    _, chain, kw = LOOPS[loop]
    r = _sim(nets[chain], reaction_stats=True, **kw).run(
        t_span=(0, 100), n_points=101, seed=5, max_sim_steps=137
    )
    _need_loop(loop, r)
    counts = r.reaction_firing_counts[-1]
    assert counts.sum() == 137  # exact: whole firings
    # A = 5 + (firings of 0 -> A) - (firings of A -> B), B likewise.
    assert r.species[-1, 0] == 5 + counts[0] - counts[1]
    assert r.species[-1, 1] == counts[1] - counts[2]


def test_a_psa_cap_counts_scaled_firings(nets):
    """In PSA a firing is a scaled firing, a leap of m = max(1, floor(A / N_c))
    molecules (Lin, Feng and Hlavacek 2019, Eq. 14). A -> 0 is the only
    reaction, so the leaps are the same for every seed: from A = 1000 with N_c
    = 100 the first removes 10 (to 990), the next eleven 9 each (990 down to
    900, then 891), and the last eight 8 each: 1000 - 10 - 99 - 64 = 827 after
    twenty scaled firings, where twenty single firings would leave 980."""
    expected = 1000
    for _ in range(20):
        expected -= max(1, expected // 100)
    assert expected == 827  # the recurrence and the sum by hand agree
    sim = _sim(nets["decay"], "psa", poplevel=100)
    r = sim.run(t_span=(0, 100), n_points=11, seed=4, max_sim_steps=20)
    assert r.ended_by == "max_sim_steps"
    assert r.solver_stats["n_steps"] == 20
    assert r.species[-1, 0] == expected  # exact: whole leaps of whole molecules


# ── The rows ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_grid_rows_are_those_of_the_run_without_the_cap(nets, loop, method):
    """With the same seed, the capped run is the uncapped one up to the firing
    it ends at: the same draws, taken in the same order. So every row but its
    last is the uncapped run's row at that grid time, to the bit, and its last
    is at a time between the two grid times around it."""
    _, chain, kw = LOOPS[loop]
    run = {"t_span": (0, 10), "n_points": 21, "seed": 9}
    plain = _sim(nets[chain], method, **kw).run(**run)
    capped = _sim(nets[chain], method, **kw).run(**run, max_sim_steps=150)
    if method == "ssa":
        _need_loop(loop, capped)
    assert plain.ended_by is None and capped.ended_by == "max_sim_steps"
    n = capped.n_times - 1  # the grid rows it holds
    assert 1 <= n < plain.n_times
    # Exact: the same arithmetic on the same draws.
    np.testing.assert_array_equal(capped.time[:n], plain.time[:n])
    np.testing.assert_array_equal(capped.species[:n], plain.species[:n])
    for name in ("A_tot", "B_tot"):
        np.testing.assert_array_equal(capped.observables[name][:n], plain.observables[name][:n])
    assert plain.time[n - 1] <= capped.time[-1] <= plain.time[n]
    # The capped run fired 150 times; the uncapped one went on.
    assert plain.solver_stats["n_steps"] > 150 == capped.solver_stats["n_steps"]


@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_last_row_is_at_the_last_firing(nets, loop):
    """The uncapped run with the same seed, on a grid of 1e-3, shows when A
    first reads 40: the 40th firing is in the grid step before that row. The
    capped run's last row must be at a time in that step. (The grid changes no
    draw: the capped run here is on a grid of 1, and both runs are checked to
    agree at the whole times.)"""
    birth, _, kw = LOOPS[loop]
    capped = _sim(nets[birth], **kw).run(t_span=(0, 100), n_points=101, seed=21, max_sim_steps=40)
    _need_loop(loop, capped)
    fine = _sim(nets[birth], **kw).run(t_span=(0, 100), n_points=100001, seed=21)
    a = fine.species[:, 0]
    first = int(np.argmax(a >= 40))
    assert a[first] == 40 and a[first - 1] == 39
    t_fire = capped.time[-1]
    assert fine.time[first - 1] < t_fire <= fine.time[first]
    assert capped.species[-1, 0] == 40
    # The same realization: the whole-time rows agree.
    n = capped.n_times - 1
    np.testing.assert_array_equal(capped.species[:n, 0], a[: 1000 * n : 1000])
    # And the rows are in time order, the last strictly inside the span.
    assert np.all(np.diff(capped.time) > 0) and t_fire < 100


def test_the_time_of_the_nth_firing_has_its_gamma_mean(nets):
    """At a constant rate k the N-th firing's time is Gamma(N, 1/k): mean N/k,
    standard deviation sqrt(N)/k. Over 400 seeds the mean of the last row's
    time is within 4 standard errors (0.25 each) of 25: a false failure once
    in about 16,000 seed sets, and the seeds are fixed. On this grid of 10, a
    last row put at the next grid time would average 30, 20 standard errors
    away."""
    cap, k, seeds = 25, 1.0, range(400)
    sim = _sim(nets["birth"], codegen=False)
    times = []
    for seed in seeds:
        sim.model.reset()
        r = sim.run(t_span=(0, 1000), n_points=101, seed=seed, max_sim_steps=cap, start="initial")
        times.append(r.time[-1])
    se = math.sqrt(cap) / k / math.sqrt(len(seeds))
    assert abs(np.mean(times) - cap / k) < 4 * se


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_cap_the_run_does_not_reach_changes_nothing(nets, loop, method):
    """A run that ends before it has fired N times is the run without the cap:
    every row, the end state and the end time, and it names nothing as having
    ended it."""
    _, chain, kw = LOOPS[loop]
    run = {"t_span": (0, 2), "n_points": 9, "seed": 2}
    plain_sim = _sim(nets[chain], method, **kw)
    plain = plain_sim.run(**run)
    sim = _sim(nets[chain], method, **kw)
    capped = sim.run(**run, max_sim_steps=10**9)
    assert capped.ended_by is None
    np.testing.assert_array_equal(capped.time, plain.time)
    np.testing.assert_array_equal(capped.species, plain.species)
    np.testing.assert_array_equal(sim.model.get_state(), plain_sim.model.get_state())
    assert sim.model._core.current_time == 2.0


def test_a_cap_met_at_the_runs_last_firing_still_names_the_cap(nets):
    """A -> 0 from 1000 with a cap of exactly the firings there are to make
    (1000) ends at the last one, as run_network quits once its count is
    reached, and not at the end of the span."""
    r = _sim(nets["decay"], codegen=False).run(
        t_span=(0, 1000), n_points=11, seed=1, max_sim_steps=1000
    )
    assert r.ended_by == "max_sim_steps"
    assert r.species[-1, 0] == 0 and r.time[-1] < 1000


# ── Where the model is left ──────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_model_is_left_where_the_run_ended(nets, loop, method):
    """The model holds the last row's state at the last row's time, and the
    Simulator's clock is there too."""
    _, chain, kw = LOOPS[loop]
    sim = _sim(nets[chain], method, **kw)
    r = sim.run(t_span=(0, 10), n_points=21, seed=9, max_sim_steps=60)
    np.testing.assert_array_equal(sim.model.get_state(), r.species[-1])
    assert sim.model._core.current_time == r.time[-1]
    assert sim.current_time == r.time[-1]
    assert r.time[-1] < 10


@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_run_continues_from_where_a_capped_run_ended(nets, loop):
    """Two capped runs in a row, the second from the first's end, fire 30 and
    then 12: the birth model then holds A = 42."""
    birth, _, kw = LOOPS[loop]
    sim = _sim(nets[birth], **kw)
    first = sim.run(t_span=(0, 1000), n_points=11, seed=3, max_sim_steps=30)
    second = sim.run(
        t_span=(first.time[-1], 1000), n_points=11, seed=4, max_sim_steps=12, start="live"
    )
    assert second.time[0] == first.time[-1]
    assert second.species[0, 0] == 30 and second.species[-1, 0] == 42
    assert second.time[-1] > first.time[-1]


# ── Events and rate rules are not firings ────────────────────────────────────


@pytest.mark.parametrize("extra", ["", "; q = 0; q' = 1"], ids=["discrete", "continuous"])
def test_an_event_is_not_a_firing_and_runs_before_the_run_ends(extra):
    """J adds one Y per firing. E1 sets Y to 100 at a time (1e-9) before any
    firing can be expected (the first waits 1/20 on average; one before 1e-9
    has probability 2e-8), and counts as none: five firings then leave Y =
    105, not 104. E2 rises when Y reaches 105, which the fifth firing does: it
    runs at that firing's time, so the last row and the model read S = 7."""
    ant = (
        f"species S = 0, Y = 0; J: => Y; 20{extra}\n"
        "E1: at (time >= 1e-9), t0=false: Y = 100\n"
        "E2: at (Y > 104.5), t0=false: S = 7\n"
    )
    model = bngsim.Model.from_antimony_string(ant)
    sim = bngsim.Simulator(model, method="ssa")
    r = sim.run(t_span=(0, 10), n_points=11, seed=6, max_sim_steps=5)
    assert r.ended_by == "max_sim_steps" and r.solver_stats["n_steps"] == 5
    y, s = (r.as_roadrunner([name])[name] for name in ("Y", "S"))
    assert y[-1] == 105 and s[-1] == 7
    assert y[0] == 0 and s[0] == 0
    state = dict(zip(model.species_names, model.get_state(), strict=True))
    assert state["Y"] == 105 and state["S"] == 7


def test_a_rate_rule_is_not_a_firing_and_is_integrated_to_the_last_firing():
    """q' = 1 from q = 0 is q = t. The cap counts J's firings alone (Y = 12),
    and the last row reads q at the last firing's time. The tolerance is the
    continuous loop's own for a rate-rule target, rtol 1e-6 and atol 1e-9 a
    step, with a factor of 100 for the steps there are."""
    model = bngsim.Model.from_antimony_string("species Y = 0; J: => Y; 20; q = 0; q' = 1\n")
    sim = bngsim.Simulator(model, method="ssa")
    r = sim.run(t_span=(0, 10), n_points=11, seed=8, max_sim_steps=12)
    assert r.ended_by == "max_sim_steps"
    rr = r.as_roadrunner(["time", "Y", "q"])
    assert rr["Y"][-1] == 12
    assert 0 < rr["time"][-1] < 10
    assert rr["q"][-1] == pytest.approx(rr["time"][-1], rel=1e-4, abs=1e-7)


# ── A run far from t = 0, and sample times ───────────────────────────────────


@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_capped_run_far_from_zero_reports_the_firing_time(nets, loop):
    """A run that starts at 1e12 counts its clock from there and reports the
    times asked for. The capped run's grid rows are still at exactly those
    times, and its last row is at the firing's time, between two of them, not
    on the grid."""
    birth, _, kw = LOOPS[loop]
    t0 = 1e12
    grid = [t0 + i for i in range(0, 101)]
    r = _sim(nets[birth], **kw).run(sample_times=grid, seed=13, max_sim_steps=30)
    _need_loop(loop, r)
    n = r.n_times - 1
    assert r.ended_by == "max_sim_steps" and r.species[-1, 0] == 30
    np.testing.assert_array_equal(r.time[:n], grid[:n])
    assert grid[n - 1] < r.time[-1] < grid[n]
    # About 30 time units in, at a rate near 1 (Gamma(30): sd 5.5).
    assert 5 < r.time[-1] - t0 < 70


def test_sample_times_inside_a_span_keep_the_capped_row(nets):
    """With ``t_span`` beside ``sample_times`` the run walks the span's ends
    too and drops those rows. A cap that ends the run between the last sample
    time (50) and the span's end (60) leaves every sample time's row and the
    firing's row, which is not the span-end row and must stay; one that ends
    it before the first sample time (20) leaves the firing's row alone."""
    samples = [20.0, 30.0, 40.0, 50.0]
    plain = _sim(nets["birth"], codegen=False).run(t_span=(0, 60), sample_times=samples, seed=17)
    at_50 = int(plain.species[-1, 0])  # firings by t = 50, of the same draws
    late = _sim(nets["birth"], codegen=False).run(
        t_span=(0, 60), sample_times=samples, seed=17, max_sim_steps=at_50 + 1
    )
    assert late.ended_by == "max_sim_steps"
    np.testing.assert_array_equal(late.time[:-1], samples)
    np.testing.assert_array_equal(late.species[:-1], plain.species)
    assert 50 < late.time[-1] < 60 and late.species[-1, 0] == at_50 + 1

    early = _sim(nets["birth"], codegen=False).run(
        t_span=(0, 60), sample_times=samples, seed=17, max_sim_steps=3
    )
    assert early.n_times == 1 and 0 < early.time[0] < 20 and early.species[0, 0] == 3


# ── What is refused ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad", [0, -1, -5, 2.5, 0.5, True, False, "5", float("nan"), float("inf"), 2**63, [3]]
)
def test_a_cap_that_is_not_a_whole_number_of_one_or_more_is_refused(nets, bad):
    """run_network reads 0 as "fire nothing" and floors a fraction; neither
    reading is taken. The refusal comes before the run: the model is as it
    was."""
    sim = _sim(nets["birth"])
    wants = "at most" if bad == 2**63 else "must be None or a whole number of firings, 1 or more"
    with pytest.raises(bngsim.UsageError, match=wants):
        sim.run(t_span=(0, 10), n_points=11, seed=1, max_sim_steps=bad)
    assert sim.model.get_state()[0] == 0 and sim.model._core.current_time == 0.0


@pytest.mark.parametrize("whole", [8, 8.0, np.int64(8), np.int32(8), np.float64(8.0)])
def test_a_whole_number_is_taken_whatever_its_type(nets, whole):
    r = _sim(nets["birth"]).run(t_span=(0, 100), n_points=11, seed=1, max_sim_steps=whole)
    assert r.species[-1, 0] == 8


def test_none_is_no_cap(nets):
    run = {"t_span": (0, 20), "n_points": 5, "seed": 7}
    plain = _sim(nets["chain"]).run(**run)
    r = _sim(nets["chain"]).run(**run, max_sim_steps=None)
    assert r.ended_by is None
    np.testing.assert_array_equal(r.species, plain.species)


def test_an_ode_run_refuses_the_cap(nets):
    sim = _sim(nets["birth"], "ode")
    with pytest.raises(ValueError, match=r"max_sim_steps is only supported for method='ssa'"):
        sim.run(t_span=(0, 10), n_points=11, max_sim_steps=5)
    assert sim.run(t_span=(0, 10), n_points=11).ended_by is None


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stop_condition_with_the_cap_is_refused(nets, method):
    """A stop condition (issue #2018) is asked at the grid's rows; with one
    registered the cap is refused, and taken again once it is cleared."""
    sim = _sim(nets["birth"], method)
    sim.add_stop_condition("A_tot > 1e9")
    with pytest.raises(ValueError, match="stop conditions are registered"):
        sim.run(t_span=(0, 10), n_points=11, seed=1, max_sim_steps=5)
    assert sim.model.get_state()[0] == 0
    sim.clear_stop_conditions()
    assert sim.run(t_span=(0, 100), n_points=11, seed=1, max_sim_steps=5).species[-1, 0] == 5


def test_the_batch_calls_refuse_the_cap_by_name(nets):
    """run_batch, run_replicates and parameter_scan do not take it yet. Each
    says so, and none offers max_steps, an ODE solver's bound, in its place."""
    sim = _sim(nets["birth"])
    calls = {
        "run_batch": lambda: sim.run_batch(
            t_span=(0, 1), n_points=3, params=[{"k": 1.0}], max_sim_steps=5
        ),
        "run_replicates": lambda: sim.run_replicates(
            2, t_span=(0, 1), n_points=3, max_sim_steps=5
        ),
        "parameter_scan": lambda: sim.parameter_scan(
            "k", par_scan_vals=[1.0], t_span=(0, 1), n_points=3, max_sim_steps=5
        ),
    }
    for name, call in calls.items():
        with pytest.raises(TypeError, match=f"{name}\\(\\) takes no max_sim_steps yet") as err:
            call()
        assert "Did you mean" not in str(err.value)
    assert sim.model.get_state()[0] == 0


# ── The engine, called directly ──────────────────────────────────────────────


def _core_times(t_end: float, n: int) -> TimeSpec:
    times = TimeSpec()
    times.t_start, times.t_end, times.n_points = 0.0, t_end, n
    return times


def test_the_engine_refuses_a_cap_below_one_and_a_cap_with_a_stop(nets):
    sim = _sim(nets["birth"], codegen=False)
    core = sim._sim
    for bad in (0, -3):
        with pytest.raises(ValueError, match="max_sim_steps must be 1 or more"):
            core.run(_core_times(10.0, 11), 1, 0.0, max_sim_steps=bad)
        with pytest.raises(ValueError, match="max_sim_steps must be 1 or more"):
            core.run_psa(_core_times(10.0, 11), 1, 10.0, 0.0, max_sim_steps=bad)
    with pytest.raises(ValueError, match="together with a stop"):
        core.run(_core_times(10.0, 11), 1, 0.0, lambda *a: False, [0], [], max_sim_steps=5)
    assert sim.model.get_state()[0] == 0


def test_a_cap_reached_past_the_grids_last_row_keeps_the_grid(nets):
    """A caller of the engine can give sample times that end before t_end. The
    continuous loop then fires on past the last row, and a cap reached there
    has no row left to write: the result keeps the grid's rows, names the cap,
    and the model holds the state after the 50th firing, at its time."""
    sim = _sim(nets["birth_timed"])
    times = TimeSpec()
    times.t_start, times.t_end = 0.0, 1000.0
    times.sample_times = [0.0, 0.001, 0.002]
    core_result = sim._sim.run(times, 5, 0.0, max_sim_steps=50)
    assert core_result.ssa_diagnostics.ended_by == "max_sim_steps"
    assert list(core_result.time) == [0.0, 0.001, 0.002]
    assert sim.model.get_state()[0] == 50
    assert 0.002 < sim.model._core.current_time < 1000.0


# ── The result's record, a saved result, a rerun ─────────────────────────────


def test_a_capped_result_keeps_what_ended_it_through_save_and_rerun(nets, tmp_path):
    pytest.importorskip("h5py")
    r = _sim(nets["chain"]).run(t_span=(0, 10), n_points=21, seed=9, max_sim_steps=150)
    assert r.record["run"]["max_sim_steps"] == 150
    assert r.summary()["ended_by"] == "max_sim_steps"
    path = tmp_path / "capped.h5"
    r.save(str(path))
    loaded = bngsim.Result.load(str(path))
    assert loaded.ended_by == "max_sim_steps"
    np.testing.assert_array_equal(loaded.time, r.time)
    # A rerun makes the run again, cap included: the same rows.
    again = r.rerun()
    assert again.ended_by == "max_sim_steps"
    np.testing.assert_array_equal(again.time, r.time)
    np.testing.assert_array_equal(again.species, r.species)
    # And an uncapped run's record says no cap was set.
    plain = _sim(nets["chain"]).run(t_span=(0, 1), n_points=3, seed=9)
    assert plain.record["run"]["max_sim_steps"] is None and plain.summary()["ended_by"] is None


def test_a_rerun_changes_the_cap_or_drops_it(nets):
    """``rerun(max_sim_steps=M)`` is the run with cap M, and ``None`` the run
    with none. In the birth model from A = 0 every firing adds one A, so a
    cap of 5 ends at A = 5; without a cap the rerun is the uncapped run of
    that seed, row for row."""
    sim = _sim(nets["birth"])
    r = sim.run(t_span=(0, 100), n_points=11, seed=1, max_sim_steps=30)
    five = r.rerun(max_sim_steps=5)
    assert five.ended_by == "max_sim_steps" and five.species[-1, 0] == 5
    assert five.record["run"]["max_sim_steps"] == 5
    free = r.rerun(max_sim_steps=None)
    plain = _sim(nets["birth"]).run(t_span=(0, 100), n_points=11, seed=1)
    assert free.ended_by is None and free.record["run"]["max_sim_steps"] is None
    np.testing.assert_array_equal(free.time, plain.time)
    np.testing.assert_array_equal(free.species, plain.species)


def test_rows_cut_from_a_capped_result_keep_what_ended_it(nets):
    """A result cut to some of its rows is of the same run, which the cap
    ended."""
    r = _sim(nets["birth"]).run(t_span=(0, 100), n_points=11, seed=1, max_sim_steps=30)
    cut = bngsim.Simulator._select_rows(r, slice(0, 2))
    assert len(cut.time) == 2 and cut.ended_by == "max_sim_steps"


def test_a_replicate_check_of_a_capped_run_says_its_rows_are_after_the_cap(nets):
    """Each rerun ends at its own last firing, so the check compares the
    rows after the cap's firings, and says so, not "at the last time"."""
    r = _sim(nets["decay"]).run(t_span=(0, 100), n_points=11, seed=1, max_sim_steps=20)
    (check,) = r.check("replicates", replicates=3)["checks"]
    note = check["note"]
    assert "after the run's max_sim_steps firings" in note and "at the last time" not in note


def test_the_reported_step_count_holds_more_than_two_to_the_31_firings():
    """``solver_stats["n_steps"]`` and ``["n_rhs_evals"]`` count an SSA run's
    firings, which go past an int32 after 2**31: the fields hold 2**40 as
    given."""
    stats = bngsim._bngsim_core.SolverStats()
    stats.n_steps = 2**40
    stats.n_rhs_evals = 2**40  # an SSA run sets it to the same count
    assert stats.n_steps == 2**40 and stats.n_rhs_evals == 2**40


# ── The BNGL protocol replay ─────────────────────────────────────────────────


def _protocol(*actions: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)
        return parse_bngl_protocol("\n".join(actions) + "\n", strict=False)


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_replay_runs_a_simulate_with_max_sim_steps(nets, method):
    """``simulate({method=>"ssa",max_sim_steps=>30})`` is the capped run: the
    birth model ends at A = 30 (for PSA at poplevel 1000, below which no leap
    is scaled), and the action after it starts from that state and time."""
    pop = ",poplevel=>1000" if method == "psa" else ""
    protocol = _protocol(
        f'simulate({{method=>"{method}",t_end=>1000,n_steps=>10,max_sim_steps=>30,seed=>3{pop}}})',
        f'simulate({{method=>"{method}",continue=>1,t_end=>1000,n_steps=>10,'
        f"max_sim_steps=>12,seed=>4{pop}}})",
    )
    out = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol)
    first, second = out[0].result, out[1].result
    assert first.ended_by == "max_sim_steps" and first.species[-1, 0] == 30
    assert second.time[0] == first.time[-1] and second.species[0, 0] == 30
    assert second.species[-1, 0] == 42
    assert out.model.get_state()[0] == 42


@pytest.mark.parametrize(
    ("value", "cap"),
    [
        ("30", 30),
        ("3e1", 30),
        ('"30"', 30),
        ("30.9", 30),
        ('"30.9"', 30),
        ('"+30"', 30),
        ('".305e2"', 30),
        ('"INT_MAX"', None),
        ('"LONG_MAX"', None),
    ],
)
def test_a_replay_reads_the_cap_as_run_network_does(nets, value, cap):
    """A number, written as a number or as text, is that cap, a fraction
    floored as run_network's ``floor(atof(value))`` floors it: 30.9 is 30.
    INT_MAX and LONG_MAX are caps a run of 40 time units at rate 1 does not
    reach."""
    protocol = _protocol(
        f'simulate({{method=>"ssa",t_end=>40,n_steps=>4,max_sim_steps=>{value},seed=>3}})'
    )
    r = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol)[0].result
    if cap is None:
        assert r.ended_by is None and r.time[-1] == 40
    else:
        assert r.ended_by == "max_sim_steps" and r.species[-1, 0] == cap


def test_a_replay_reads_infinity_as_no_cap(nets):
    """INFINITY is run_network's default, no cap: the run is the one without
    the argument, row for row."""
    model = bngsim.Model.from_net(nets["chain"])
    action = 'simulate({{method=>"ssa",t_end=>5,n_steps=>5,seed=>3{}}})'
    plain = bngsim.run_protocol(model, _protocol(action.format("")))[0].result
    capped = _protocol(action.format(',max_sim_steps=>"INFINITY"'))
    r = bngsim.run_protocol(model, capped)[0].result
    assert r.ended_by is None
    np.testing.assert_array_equal(r.species, plain.species)


@pytest.mark.parametrize(
    ("action", "why"),
    [
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>0})', "0 or less"),
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>-4})', "0 or less"),
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>0.5})', "0 or less"),
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>k})', "not a plain number"),
        # atof reads 30 of the first and 0 of the second (Arabic-Indic digits);
        # Python's float() reads 30 of the second and of 1_0 reads 10.
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>"30abc"})', "plain number"),
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>"\u0663\u0660"})', "plain"),
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>"1_0"})', "plain number"),
        ('simulate({method=>"ode",t_end=>10,n_steps=>5,max_sim_steps=>5})', "CVODE steps"),
        (
            'parameter_scan({method=>"ssa",parameter=>"k",par_min=>1,par_max=>2,n_scan_pts=>2,'
            "t_end=>10,n_steps=>5,max_sim_steps=>5})",
            "runs of a scan",
        ),
    ],
)
def test_a_replay_refuses_a_cap_it_cannot_run_before_anything_runs(nets, action, why):
    """Refused before the first step: the earlier, runnable action has not run
    (the replay works on a clone, and nothing is returned)."""
    protocol = _protocol('simulate({method=>"ssa",t_end=>1,n_steps=>1,seed=>1})', action)
    model = bngsim.Model.from_net(nets["birth"])
    with pytest.raises(ConversionError, match=why):
        bngsim.run_protocol(model, protocol)
    assert model.get_state()[0] == 0


def test_a_pla_replay_with_the_cap_is_not_told_about_cvode(nets):
    """Only an ODE run's refusal names CVODE's steps; a PLA run is refused
    as a run that is neither SSA nor PSA."""
    protocol = _protocol('simulate({method=>"pla",t_end=>10,n_steps=>5,max_sim_steps=>5})')
    with pytest.raises(ConversionError, match="only for an SSA or PSA run") as err:
        bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol)
    assert "CVODE" not in str(err.value)


def test_sedml_export_says_the_cap_is_not_in_the_algorithm(nets):
    """SED-ML has no term for the cap, so a tool that reads the document runs
    without it: the export says so, as it does for steady_state."""
    from bngsim.convert import write_sedml_protocol

    protocol = _protocol('simulate({method=>"ssa",t_end=>10,n_steps=>5,max_sim_steps=>5,seed=>1})')
    with pytest.warns(ConversionWarning, match="does not hold its max_sim_steps=>5"):
        write_sedml_protocol(protocol)
    plain = _protocol('simulate({method=>"ssa",t_end=>10,n_steps=>5,seed=>1})')
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)
        write_sedml_protocol(plain)
