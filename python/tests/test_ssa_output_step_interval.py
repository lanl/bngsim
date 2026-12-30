"""``run(output_step_interval=N)`` writes a row every N firings (issue #2352).

BNG2.pl's ``simulate({output_step_interval=>N})`` is ``run_network -I N``: the
run writes a row each time its count of firings, kept from its start, reaches
a multiple of N, at that firing's time, between the rows at the grid's times.
The keyword does the same for ``method="ssa"`` and ``"psa"``. The rows at the
grid's times are those of the run without it, with the same seed.

The SSA engine has three loops, and each test that counts firings runs all of
the ones its model can take (``LOOPS``, as in ``test_ssa_max_sim_steps``).

Where each expected value comes from is said beside it. Most are counts of
firings in models where a count fixes the state, and are compared exactly;
rows that must be the same run are compared exactly too, since writing a row
draws nothing. The BNG2.pl values are ``run_network``'s own output (BNG2.pl
2.9.3) for the models named, copied here with the action that made them.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ConversionError, ConversionWarning, UsageError
from bngsim._bngsim_core import TimeSpec
from bngsim.convert import parse_bngl_protocol

# 0 -> A at rate k from A = 0. Every firing adds one molecule, so after n
# firings A = n exactly, whatever the seed.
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

# Three reactions, so which one fires is a draw too: 0 -> A, A -> B, B -> 0.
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


def _on_grid(result: bngsim.Result, grid) -> np.ndarray:
    """Which rows are at the grid's times. Exact: a grid row reports the time
    asked for, and near time 0 no firing's time is one of these few numbers."""
    return np.isin(result.time, np.asarray(grid, dtype=float))


# ── A row every N firings ────────────────────────────────────────────────────


@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("interval", [1, 3, 7, 250])
def test_the_rows_are_after_n_2n_3n_firings(nets, loop, interval):
    """0 -> A from A = 0 holds A = n after n firings. So the rows between the
    grid's must read A = N, 2N, 3N, ... in turn, one for every multiple of N
    up to the firings the run made (the last row's A), and none else: a row
    one firing early or late reads another whole number. The span fires about
    100, so N = 250 writes none."""
    birth, _, kw = LOOPS[loop]
    grid = np.linspace(0.0, 100.0, 5)
    r = _sim(nets[birth], **kw).run(
        t_span=(0, 100), n_points=5, seed=11, output_step_interval=interval
    )
    _need_loop(loop, r)
    fired = int(r.species[-1, 0])
    assert fired == r.solver_stats["n_steps"] and 60 < fired < 150
    between = r.species[~_on_grid(r, grid), 0]
    expected = np.arange(interval, fired + 1, interval)
    np.testing.assert_array_equal(between, expected)  # exact: counts of firings
    np.testing.assert_array_equal(r.observables["A_tot"], r.species[:, 0])
    assert r.ssa_diagnostics["n_output_step_rows"] == len(expected) == fired // interval
    assert r.n_times == 5 + len(expected)
    assert r.ended_by is None
    # In time order, each firing's row strictly inside the span.
    assert np.all(np.diff(r.time) > 0)
    assert r.time[0] == 0.0 and r.time[-1] == 100.0


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("interval", [1, 5])
def test_the_grid_rows_are_those_of_the_run_without_it(nets, loop, method, interval):
    """Writing a row draws nothing and moves nothing a later draw reads, so
    with the same seed the run is the run without the argument: every row at a
    grid time to the bit, the firings it made, and the state and time the
    model is left at. Three reactions take turns, so one draw out of place
    would change the path."""
    _, chain, kw = LOOPS[loop]
    run = {"t_span": (0, 10), "n_points": 21, "seed": 9}
    grid = np.linspace(0.0, 10.0, 21)
    plain_sim = _sim(nets[chain], method, **kw)
    plain = plain_sim.run(**run)
    sim = _sim(nets[chain], method, **kw)
    r = sim.run(**run, output_step_interval=interval)
    if method == "ssa":
        _need_loop(loop, r)
    at = _on_grid(r, grid)
    assert at.sum() == 21 and r.n_times > 21
    # Exact: the same arithmetic on the same draws.
    np.testing.assert_array_equal(r.time[at], plain.time)
    np.testing.assert_array_equal(r.species[at], plain.species)
    for name in ("A_tot", "B_tot"):
        np.testing.assert_array_equal(r.observables[name][at], plain.observables[name])
    if plain.expression_names:
        np.testing.assert_array_equal(np.asarray(r.expressions)[at], np.asarray(plain.expressions))
    assert r.solver_stats["n_steps"] == plain.solver_stats["n_steps"]
    np.testing.assert_array_equal(sim.model.get_state(), plain_sim.model.get_state())
    assert sim.model._core.current_time == plain_sim.model._core.current_time == 10.0
    # And the next run from there is the same run too: the generator and the
    # event state were left as the plain run leaves them.
    nxt, plain_nxt = (
        s.run(t_span=(10, 12), n_points=5, seed=3, start="live") for s in (sim, plain_sim)
    )
    np.testing.assert_array_equal(nxt.species, plain_nxt.species)


@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_row_is_at_its_firings_time(nets, loop):
    """The run without the argument, with the same seed, on a grid of 1e-3,
    shows when A first reads 10, 20, 30, ...: the firing that made it is in
    the grid step before that row. Each row between the grid's must be at a
    time in its firing's step, and hold the state after it. (The grid changes
    no draw: both runs are checked to agree at the whole times.)"""
    birth, _, kw = LOOPS[loop]
    grid = np.arange(0.0, 101.0)
    r = _sim(nets[birth], **kw).run(
        t_span=(0, 100), n_points=101, seed=21, output_step_interval=10
    )
    _need_loop(loop, r)
    fine = _sim(nets[birth], **kw).run(t_span=(0, 100), n_points=100001, seed=21)
    a = fine.species[:, 0]
    at = _on_grid(r, grid)
    np.testing.assert_array_equal(r.species[at, 0], a[::1000])  # the same realization
    rows = np.flatnonzero(~at)
    assert len(rows) == int(a[-1]) // 10 >= 6
    for k, row in enumerate(rows, start=1):
        first = int(np.argmax(a >= 10 * k))
        assert a[first] == 10 * k and a[first - 1] == 10 * k - 1
        assert fine.time[first - 1] < r.time[row] <= fine.time[first]
        assert r.species[row, 0] == 10 * k


def test_the_time_of_the_nth_firing_has_its_gamma_mean(nets):
    """At a constant rate k the N-th firing's time is Gamma(N, 1/k): mean N/k,
    standard deviation sqrt(N)/k. Over 400 seeds the mean time of the first
    row between the grid's is within 4 standard errors (0.25 each) of 25: a
    false failure once in about 16,000 seed sets, and the seeds are fixed. On
    this grid of 10, a row put at the grid time before or after its firing
    would average about 20 or 30, 20 standard errors away."""
    interval, k, seeds = 25, 1.0, range(400)
    sim = _sim(nets["birth"], codegen=False)
    times = []
    for seed in seeds:
        r = sim.run(
            t_span=(0, 200), n_points=21, seed=seed, output_step_interval=interval, start="initial"
        )
        row = int(np.argmax(r.species[:, 0] == interval))
        assert r.time[row] % 10 != 0  # the firing's row, not a grid row
        times.append(r.time[row])
    se = math.sqrt(interval) / k / math.sqrt(len(seeds))
    assert abs(np.mean(times) - interval / k) < 4 * se


def test_the_count_is_from_the_start_of_each_run(nets):
    """BNG2.pl counts from the start of the ``simulate`` action: after a run
    to t = 10 that left A = 10, ``simulate({continue=>1,t_end=>20,n_steps=>1,
    output_step_interval=>3})`` wrote its rows at A = 13, 16 and 19
    (birth_cont.gdat: the model 0 -> A at rate 1, seed 7), three firings on
    from where it started and not at multiples of 3. Here a second run from
    where the first ended must do the same: the rows at A0 + 3, A0 + 6, ...,
    whatever A0 the first run left."""
    sim = _sim(nets["birth"], codegen=False)
    first = sim.run(t_span=(0, 10), n_points=2, seed=7)
    a0 = int(first.species[-1, 0])
    assert a0 % 3 != 0  # else the two readings could not be told apart
    second = sim.run(t_span=(10, 20), n_points=2, seed=8, output_step_interval=3, start="live")
    between = second.species[1:-1, 0]
    assert len(between) >= 2
    np.testing.assert_array_equal(between, a0 + 3 * np.arange(1, len(between) + 1))
    assert second.species[0, 0] == a0 and second.time[0] == 10.0


def test_a_psa_row_is_after_n_scaled_firings(nets):
    """In PSA a firing is a scaled firing, a leap of m = max(1, floor(A / N_c))
    molecules (Lin, Feng and Hlavacek 2019, Eq. 14). A -> 0 is the only
    reaction, so the leaps are the same for every seed. From A = 1000 with N_c
    = 100: one leap of 10 (990), eleven of 9 (down to 891), then leaps of 8.
    After 5, 10, 15 and 20 scaled firings that is 1000 - 10 - 4*9 = 954,
    954 - 5*9 = 909, 909 - 2*9 - 3*8 = 867 and 867 - 5*8 = 827; five single
    firings each would read 995, 990, 985, 980."""
    by_recurrence, a = [], 1000
    for n in range(1, 21):
        a -= max(1, a // 100)
        if n % 5 == 0:
            by_recurrence.append(a)
    assert by_recurrence == [954, 909, 867, 827]  # the recurrence and the sums by hand agree
    r = _sim(nets["decay"], "psa", poplevel=100).run(
        t_span=(0, 100), n_points=2, seed=4, output_step_interval=5, max_sim_steps=22
    )
    # 22 scaled firings: rows after 5, 10, 15, 20 and the cap's own after 22.
    assert r.ended_by == "max_sim_steps" and r.solver_stats["n_steps"] == 22
    np.testing.assert_array_equal(r.species[1:5, 0], by_recurrence)  # exact: whole leaps
    assert r.n_times == 6 and r.species[-1, 0] == 827 - 2 * 8


# ── Every block of a row ─────────────────────────────────────────────────────


@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_firing_counts_of_a_row_add_up_to_its_multiple(nets, loop):
    """With reaction statistics on, a row holds the firings made up to it, one
    count per reaction. At the k-th row between the grid's they sum to k*N,
    and in every row the species are the counts' net: A = 5 + (0 -> A) -
    (A -> B), B = (A -> B) - (B -> 0). So each row's statistics and its
    species are of one moment, the grid's rows included."""
    _, chain, kw = LOOPS[loop]
    grid = np.linspace(0.0, 10.0, 6)
    r = _sim(nets[chain], reaction_stats=True, **kw).run(
        t_span=(0, 10), n_points=6, seed=5, output_step_interval=37
    )
    _need_loop(loop, r)
    counts = r.reaction_firing_counts
    assert counts.shape == (r.n_times, 3)
    between = ~_on_grid(r, grid)
    n_rows = int(between.sum())
    assert n_rows >= 8
    np.testing.assert_array_equal(counts[between].sum(axis=1), 37 * np.arange(1, n_rows + 1))
    np.testing.assert_array_equal(r.species[:, 0], 5 + counts[:, 0] - counts[:, 1])
    np.testing.assert_array_equal(r.species[:, 1], counts[:, 1] - counts[:, 2])
    assert counts[-1].sum() == r.solver_stats["n_steps"]


@pytest.mark.parametrize("loop", ["fast", "discrete"])
def test_the_propensity_integral_of_a_row_runs_to_its_time(nets, loop):
    """0 -> A fires at the constant propensity k = 1, so its integral from the
    start to a row's time t is t. The engine sums it firing by firing; rtol
    1e-10 allows for the rounding of a hundred-odd additions (each within
    1.1e-16 relative) and nothing more: a row holding the integral to the next
    grid time would be off by a quarter of the span."""
    birth, _, kw = LOOPS[loop]
    r = _sim(nets[birth], reaction_stats=True, **kw).run(
        t_span=(0, 100), n_points=5, seed=3, output_step_interval=9
    )
    _need_loop(loop, r)
    assert r.n_times > 10
    np.testing.assert_allclose(r.reaction_propensity_integrals[:, 0], r.time, rtol=1e-10, atol=0)


@pytest.mark.parametrize("net, k", [("birth_timed", 1.0), ("chain_timed", 40.0)])
def test_a_clock_read_propensitys_integral_runs_to_the_firings_time(nets, net, k):
    """The inflow fires at k*(1 + 0.5*sin(t)), whatever the state, so its
    integral from 0 to a row's time t is k*(t + 0.5*(1 - cos(t))). The
    continuous loop integrates it by quadrature over the stretch it is in and
    banks it at each firing; a firing's row must hold the integral to its own
    time. rtol 1e-9 is for that quadrature and its sums, which agree with the
    closed form to a few 1e-15 here; an integral that leaves out or doubles the
    part of a stretch before the firing is off by 1e-3 or more."""
    grid = np.linspace(0.0, 20.0, 5)
    r = _sim(nets[net], reaction_stats=True).run(
        t_span=(0, 20), n_points=5, seed=3, output_step_interval=3
    )
    between = ~_on_grid(r, grid)
    assert between.sum() >= 5
    t = r.time
    np.testing.assert_allclose(
        r.reaction_propensity_integrals[:, 0], k * (t + 0.5 * (1 - np.cos(t))), rtol=1e-9, atol=0
    )


def test_a_function_is_read_at_the_firings_time(nets):
    """kt() = k*(1 + 0.5*sin(time())) is a column of the result. In every row
    it must be that formula at the row's own time, the rows between the grid's
    included. rtol 1e-12: the engine's sin and NumPy's may differ in the last
    bits; a value read at a neighbouring grid time (2.5 away) is off by up to
    0.5."""
    r = _sim(nets["birth_timed"]).run(t_span=(0, 20), n_points=9, seed=2, output_step_interval=2)
    assert r.n_times > 9 + 4
    kt = np.asarray(r.expressions)[:, list(r.expression_names).index("kt")]
    np.testing.assert_allclose(kt, 1.0 + 0.5 * np.sin(r.time), rtol=1e-12, atol=0)


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_row_reads_a_resized_compartment_at_its_live_size(method):
    """X is born into c one molecule a firing from 10, so after 5k firings
    the amount is 10 + 5k. c is 1 until the event at t = 0.5 makes it 4, so
    the concentration in a row is the amount before 0.5 and a quarter of it
    after: exact in binary. (PSA scales nothing here: no reactant.)"""
    pytest.importorskip("antimony")
    text = "compartment c = 1;\nspecies X in c; X = 10;\nJ: => X; 20;\nE1: at time > 0.5: c = 4;\n"
    sim_kw = {"poplevel": 100} if method == "psa" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method=method, **sim_kw)
        r = sim.run(t_span=(0, 1), n_points=3, seed=1, output_step_interval=5)
    t, amount, conc = (np.asarray(r.as_roadrunner([name])[name]) for name in ("time", "X", "[X]"))
    between = ~np.isin(t, [0.0, 0.5, 1.0])
    n_rows = int(between.sum())
    assert n_rows >= 2 and np.any(t[between] < 0.5) and np.any(t[between] > 0.5)
    np.testing.assert_array_equal(amount[between], 10 + 5 * np.arange(1, n_rows + 1))
    np.testing.assert_array_equal(conc, np.where(t <= 0.5, amount, amount / 4))


# ── Events and rate rules are not firings ────────────────────────────────────


@pytest.mark.parametrize("extra", ["", "; q = 0; q' = 1"], ids=["discrete", "continuous"])
def test_an_event_is_not_a_firing_and_runs_before_the_row(extra):
    """J adds one Y per firing. E1 sets Y to 100 at a time (1e-9) before any
    firing can be expected (the first waits 1/20 on average; one before 1e-9
    has probability 2e-8), and counts as none: the rows after 2, 4, 6 firings
    read Y = 102, 104, 106, not 101, 103, 105. E2 rises when Y reaches 104,
    which the fourth firing does: it runs at that firing's time, so that
    firing's row already reads S = 7, and the row before it S = 0."""
    pytest.importorskip("antimony")
    ant = (
        f"species S = 0, Y = 0; J: => Y; 20{extra}\n"
        "E1: at (time >= 1e-9), t0=false: Y = 100\n"
        "E2: at (Y > 103.5), t0=false: S = 7\n"
    )
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(ant), method="ssa")
    r = sim.run(t_span=(0, 10), n_points=2, seed=6, output_step_interval=2, max_sim_steps=7)
    assert r.ended_by == "max_sim_steps" and r.solver_stats["n_steps"] == 7
    y, s = (np.asarray(r.as_roadrunner([name])[name]) for name in ("Y", "S"))
    np.testing.assert_array_equal(y, [0, 102, 104, 106, 107])
    np.testing.assert_array_equal(s, [0, 0, 7, 7, 7])


def test_a_rate_rule_is_integrated_to_the_firings_time():
    """q' = 1 from q = 0 is q = t. The rows count J's firings alone (Y = 4, 8,
    12), and each reads q at its own time. The tolerance is the continuous
    loop's own for a rate-rule target, rtol 1e-6 and atol 1e-9 a step, with a
    factor of 100 for the steps there are."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string("species Y = 0; J: => Y; 20; q = 0; q' = 1\n")
    sim = bngsim.Simulator(model, method="ssa")
    r = sim.run(t_span=(0, 10), n_points=2, seed=8, output_step_interval=4, max_sim_steps=14)
    rr = r.as_roadrunner(["time", "Y", "q"])
    np.testing.assert_array_equal(rr["Y"], [0, 4, 8, 12, 14])
    assert np.all(np.diff(rr["time"]) > 0) and rr["time"][-1] < 10
    np.testing.assert_allclose(rr["q"], rr["time"], rtol=1e-4, atol=1e-7)


# ── With a cap or a condition ────────────────────────────────────────────────

# run_network's rows (BNG2.pl 2.9.3) for 0 -> A at rate 5 from A = 0, seed 7,
# t_end=>10, n_steps=>5, output_step_interval=>3 and the argument named: the
# A_tot column of f_m6.gdat, f_m7.gdat, f_s6.gdat and f_s7.gdat. Each run ended
# before the first grid time (2), so these are the start's row, the rows at the
# 3rd and 6th firing, and the row the run ended at. The firing that is both a
# multiple of 3 and the end has one row.
RUN_NETWORK_ROWS = {
    "max_sim_steps=>6": [0, 3, 6],
    "max_sim_steps=>7": [0, 3, 6, 7],
    'stop_if=>"A_tot>=6"': [0, 3, 6],
    'stop_if=>"A_tot>=7"': [0, 3, 6, 7],
}


@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize(
    "ending, ended_by, bng2",
    [
        ({"max_sim_steps": 6}, "max_sim_steps", "max_sim_steps=>6"),
        ({"max_sim_steps": 7}, "max_sim_steps", "max_sim_steps=>7"),
        ({"stop_if": "A_tot >= 6"}, "stop_if", 'stop_if=>"A_tot>=6"'),
        ({"stop_if": "A_tot >= 7"}, "stop_if", 'stop_if=>"A_tot>=7"'),
    ],
)
def test_the_firing_a_run_ends_at_has_one_row(nets, loop, ending, ended_by, bng2):
    """The rows of a run that a cap or a condition ends are run_network's: the
    multiples of 3 before the end, then the end's row, once. The grid's first
    time is far past the few firings (100, where they take about 7)."""
    birth, _, kw = LOOPS[loop]
    r = _sim(nets[birth], **kw).run(
        t_span=(0, 1000), n_points=11, seed=7, output_step_interval=3, **ending
    )
    _need_loop(loop, r)
    assert r.ended_by == ended_by and r.time[-1] < 100
    np.testing.assert_array_equal(r.species[:, 0], RUN_NETWORK_ROWS[bng2])
    assert r.ssa_diagnostics["n_output_step_rows"] == len(RUN_NETWORK_ROWS[bng2]) - 2
    assert np.all(np.diff(r.time) > 0)


@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_capped_run_keeps_its_grid_rows_and_its_last_row(nets, loop):
    """With the cap and the interval together, the rows at the grid's times
    are still those of the capped run without the interval (same seed), and
    the last row is that run's last row: the cap's firing."""
    _, chain, kw = LOOPS[loop]
    run = {"t_span": (0, 10), "n_points": 21, "seed": 9, "max_sim_steps": 150}
    capped = _sim(nets[chain], **kw).run(**run)
    r = _sim(nets[chain], **kw).run(**run, output_step_interval=4)
    _need_loop(loop, r)
    at = _on_grid(r, np.linspace(0.0, 10.0, 21))
    at[-1] = True  # the cap's row
    np.testing.assert_array_equal(r.time[at], capped.time)
    np.testing.assert_array_equal(r.species[at], capped.species)
    # 150 firings: rows after 4, 8, ..., 148; the 150th is the cap's.
    assert (~at).sum() == 37 == r.ssa_diagnostics["n_output_step_rows"]
    assert r.ended_by == "max_sim_steps"


def test_a_condition_that_holds_at_the_start_writes_the_first_row_alone(nets):
    r = _sim(nets["birth"]).run(
        t_span=(0, 100), n_points=11, seed=1, output_step_interval=1, stop_if="A_tot >= 0"
    )
    assert r.ended_by == "stop_if" and r.n_times == 1 and r.time[0] == 0.0
    assert r.ssa_diagnostics["n_output_step_rows"] == 0


# ── A run far from t = 0, and sample times ───────────────────────────────────


@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_run_far_from_zero_reports_the_firing_times(nets, loop):
    """A run that starts at 1e12 counts its clock from there and reports the
    times asked for. Its grid rows are still at exactly those times, and the
    rows between are at their firings' times: each between the grid rows
    around it, with A = 5, 10, ... as near time 0. (The doubles at 1e12 are
    1.2e-4 apart, so a firing's time can round onto a grid time; the rows are
    told apart here by their counts, and their times may be equal.)"""
    birth, _, kw = LOOPS[loop]
    t0 = 1e12
    grid = np.array([t0 + 25.0 * i for i in range(5)])
    r = _sim(nets[birth], **kw).run(sample_times=list(grid), seed=13, output_step_interval=5)
    _need_loop(loop, r)
    plain = _sim(nets[birth], **kw).run(sample_times=list(grid), seed=13)
    fired = int(plain.species[-1, 0])
    assert r.n_times == 5 + fired // 5
    assert np.all(np.diff(r.time) >= 0)
    assert r.time[0] == t0 and r.time[-1] == t0 + 100.0
    # Each multiple of 5 once, in order, among the grid's rows.
    a = r.species[:, 0]
    rows = [int(np.flatnonzero(a == 5 * k)[0]) for k in range(1, fired // 5 + 1)]
    assert rows == sorted(rows) and len(set(rows)) == len(rows)
    for row in rows:
        before = plain.time[plain.species[:, 0] < a[row]].max()
        after = plain.time[plain.species[:, 0] >= a[row]].min()
        assert before <= r.time[row] <= after
    # About 100 firings at a rate near 1 over the 100 time units.
    assert 60 < fired < 150


def test_sample_times_have_the_rows_between_them(nets):
    """Uneven sample times are the grid: their rows are the plain run's, and
    the firings' rows lie between them at A = 4, 8, ..."""
    samples = [0.0, 3.0, 4.0, 30.0, 31.0, 60.0]
    plain = _sim(nets["birth"], codegen=False).run(sample_times=samples, seed=17)
    r = _sim(nets["birth"], codegen=False).run(
        sample_times=samples, seed=17, output_step_interval=4
    )
    at = _on_grid(r, samples)
    np.testing.assert_array_equal(r.time[at], samples)
    np.testing.assert_array_equal(r.species[at], plain.species)
    fired = int(plain.species[-1, 0])
    np.testing.assert_array_equal(r.species[~at, 0], np.arange(4, fired + 1, 4))


def test_sample_times_inside_a_span_keep_every_firings_row(nets):
    """With ``t_span`` beside ``sample_times`` the run walks the span's ends
    too and drops those two rows, and only those: the rows after firings 7,
    14, ... stay, before the first sample time (20) and after the last (50)
    too. So does BNG2.pl 2.9.3 with ``output_step_interval=>5`` and
    ``sample_times=>[2,3,4]`` on 0 -> A at rate 5: it writes the rows after
    firings 5 and 10 at t = 1.268 and 1.827. The sample times' own rows are
    the plain run's."""
    samples = [20.0, 30.0, 40.0, 50.0]
    plain = _sim(nets["birth"], codegen=False).run(t_span=(0, 60), sample_times=samples, seed=17)
    sim = _sim(nets["birth"], codegen=False)
    r = sim.run(t_span=(0, 60), sample_times=samples, seed=17, output_step_interval=7)
    at = _on_grid(r, samples)
    np.testing.assert_array_equal(r.time[at], samples)
    np.testing.assert_array_equal(r.species[at], plain.species)
    fired = int(sim.model.get_state()[0])  # by the span's end, where the model is
    assert sim.current_time == 60.0
    expected = np.arange(7, fired + 1, 7)
    np.testing.assert_array_equal(r.species[~at, 0], expected)
    assert r.ssa_diagnostics["n_output_step_rows"] == len(expected)
    assert 0 < r.time[0] < 20 and 50 < r.time[-1] < 60


def test_sample_times_inside_a_span_keep_the_row_a_cap_ends_at(nets):
    """A cap that ends the run between the last sample time (50) and the
    span's end (60) leaves its row last. One that ends the run before the
    first sample time (20) leaves the firings' rows and its own."""
    samples = [20.0, 30.0, 40.0, 50.0]
    run = {"t_span": (0, 60), "sample_times": samples, "seed": 17}
    plain = _sim(nets["birth"], codegen=False).run(**run)
    # A cap two firings past a multiple of 3 that is itself past t = 50.
    cap = 3 * (int(plain.species[-1, 0]) // 3 + 1) + 2
    uncut = _sim(nets["birth"], codegen=False).run(t_span=(0, 60), n_points=2, seed=17)
    assert uncut.species[-1, 0] > cap  # the run reaches the cap before 60
    late = _sim(nets["birth"], codegen=False).run(**run, output_step_interval=3, max_sim_steps=cap)
    assert late.ended_by == "max_sim_steps"
    at = _on_grid(late, samples)
    np.testing.assert_array_equal(late.species[at], plain.species)
    np.testing.assert_array_equal(late.species[~at, 0], [*range(3, cap, 3), cap])
    assert 50 < late.time[-1] < 60

    early = _sim(nets["birth"], codegen=False).run(**run, output_step_interval=2, max_sim_steps=7)
    np.testing.assert_array_equal(early.species[:, 0], [2, 4, 6, 7])
    assert early.time[-1] < 20 and early.ssa_diagnostics["n_output_step_rows"] == 3


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_row_is_the_last_row_of_the_run_capped_at_its_firing(nets, loop, method):
    """The row after firing 13*j is, to the bit, the row ``max_sim_steps=13*j``
    ends the same seed's run at: its time, species, observables and, for an
    exact run, each reaction's firings and propensity integral."""
    _, chain, kw = LOOPS[loop]
    stats = {"reaction_stats": True} if method == "ssa" else {}
    run = {"t_span": (0, 20), "n_points": 5, "seed": 5}
    r = _sim(nets[chain], method, **kw, **stats).run(**run, output_step_interval=13)
    rows = np.flatnonzero(~_on_grid(r, np.linspace(0, 20, 5)))
    for j in (1, 2, 9):
        capped = _sim(nets[chain], method, **kw, **stats).run(**run, max_sim_steps=13 * j)
        k = rows[j - 1]
        assert r.time[k] == capped.time[-1]
        np.testing.assert_array_equal(r.species[k], capped.species[-1])
        np.testing.assert_array_equal(r.observables[k], capped.observables[-1])
        if stats:
            for name in ("reaction_firing_counts", "reaction_propensity_integrals"):
                np.testing.assert_array_equal(getattr(r, name)[k], getattr(capped, name)[-1])


def test_a_row_at_every_one_of_many_firings_is_kept(nets):
    """About 20,000 rows among a grid of 1001: A = 1, 2, 3, ... with none
    missing or out of order."""
    model = bngsim.Model.from_net(nets["birth"])
    model.set_param("k", 200.0)
    r = bngsim.Simulator(model, method="ssa").run(
        t_span=(0, 100), n_points=1001, seed=9, output_step_interval=1
    )
    at = _on_grid(r, np.linspace(0, 100, 1001))
    assert at.sum() == 1001 and (~at).sum() == r.solver_stats["n_steps"] > 19_000
    np.testing.assert_array_equal(r.species[~at, 0], np.arange(1, (~at).sum() + 1))
    assert np.all(np.diff(r.time) >= 0) and np.all(np.diff(r.species[:, 0]) >= 0)


# ── What is refused ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad", [0, -1, 2.5, True, "3", float("nan"), float("inf"), 2**63, np.float64(0.5)]
)
def test_an_interval_that_is_not_a_whole_number_of_one_or_more_is_refused(nets, bad):
    """run_network reads 0 as a step limit that never advances and floors a
    fraction; neither reading is taken. Refused before the run: the model is
    as it was."""
    sim = _sim(nets["birth"])
    with pytest.raises(UsageError, match="output_step_interval must be"):
        sim.run(t_span=(0, 10), n_points=11, seed=1, output_step_interval=bad)
    assert sim.model.get_state()[0] == 0


@pytest.mark.parametrize("whole", [4, 4.0, np.int64(4), np.int32(4), np.float64(4.0)])
def test_a_whole_number_is_taken_whatever_its_type(nets, whole):
    r = _sim(nets["birth"]).run(
        t_span=(0, 1000), n_points=2, seed=1, output_step_interval=whole, max_sim_steps=9
    )
    np.testing.assert_array_equal(r.species[:, 0], [0, 4, 8, 9])
    assert r.record["run"]["output_step_interval"] == 4


def test_none_writes_the_grids_rows_alone(nets):
    plain = _sim(nets["chain"]).run(t_span=(0, 5), n_points=11, seed=3)
    r = _sim(nets["chain"]).run(t_span=(0, 5), n_points=11, seed=3, output_step_interval=None)
    np.testing.assert_array_equal(r.time, plain.time)
    np.testing.assert_array_equal(r.species, plain.species)
    assert r.ssa_diagnostics["n_output_step_rows"] == 0
    assert r.record["run"]["output_step_interval"] is None


def test_an_ode_run_refuses_it(nets):
    sim = bngsim.Simulator(bngsim.Model.from_net(nets["decay"]), method="ode")
    with pytest.raises(UsageError, match="only supported for method='ssa' and method='psa'"):
        sim.run(t_span=(0, 10), n_points=11, output_step_interval=5)


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stop_condition_with_it_is_refused(nets, method):
    """A stop condition is asked at the grid's rows, which these are not."""
    sim = _sim(nets["decay"], method)
    sim.add_stop_condition("A_tot < 500", label="half")
    with pytest.raises(UsageError, match="refused while stop conditions are registered"):
        sim.run(t_span=(0, 100), n_points=11, seed=1, output_step_interval=5)
    assert sim.model.get_state()[0] == 1000
    sim.clear_stop_conditions()
    r = sim.run(t_span=(0, 100), n_points=11, seed=1, output_step_interval=5, max_sim_steps=11)
    assert r.n_times >= 3


def test_the_batch_calls_refuse_it_by_name(nets):
    sim = _sim(nets["birth"])
    for call, kw in (
        (sim.run_batch, {"params": [{"k": 1.0}]}),
        (sim.run_replicates, {"n_replicates": 2}),
        (sim.parameter_scan, {"parameter": "k", "par_scan_vals": [1.0, 2.0]}),
    ):
        with pytest.raises(TypeError, match="takes no output_step_interval yet"):
            call(t_span=(0, 10), n_points=11, output_step_interval=5, **kw)


# ── The engine, called directly ──────────────────────────────────────────────


def _core_times(t_end: float, n: int) -> TimeSpec:
    times = TimeSpec()
    times.t_start, times.t_end, times.n_points = 0.0, t_end, n
    return times


def test_the_engine_refuses_an_interval_below_one_and_one_with_a_stop(nets):
    sim = _sim(nets["birth"], codegen=False)
    core = sim._sim
    for bad in (0, -3):
        with pytest.raises(ValueError, match="output_step_interval must be 1 or more"):
            core.run(_core_times(10.0, 11), 1, 0.0, output_step_interval=bad)
        with pytest.raises(ValueError, match="output_step_interval must be 1 or more"):
            core.run_psa(_core_times(10.0, 11), 1, 10.0, 0.0, output_step_interval=bad)
    with pytest.raises(ValueError, match="together with a stop"):
        core.run(_core_times(10.0, 11), 1, 0.0, lambda *a: False, [0], [], output_step_interval=5)
    assert sim.model.get_state()[0] == 0


def test_the_engine_takes_the_largest_interval_and_writes_no_row(nets):
    """An interval no run reaches: the count that would be due next must not
    wrap past the largest 64-bit number."""
    sim = _sim(nets["birth"], codegen=False)
    for interval in (2**63 - 1, 2**62 + 1):
        sim.model.reset()
        r = sim._sim.run(_core_times(10.0, 11), 1, 0.0, output_step_interval=interval)
        assert r.n_times == 11 and r.ssa_diagnostics.n_output_step_rows == 0


def test_a_firing_past_the_grids_last_row_writes_none(nets):
    """A caller of the engine can give sample times that end before t_end. The
    continuous loop then fires on past the last row, where the result has no
    row left to write: it keeps the grid's rows, and the model holds the state
    at t_end, about 20 firings in."""
    sim = _sim(nets["birth_timed"])
    times = TimeSpec()
    times.t_start, times.t_end = 0.0, 20.0
    times.sample_times = [0.0, 0.001, 0.002]
    core_result = sim._sim.run(times, 5, 0.0, output_step_interval=2)
    assert list(core_result.time) == [0.0, 0.001, 0.002]
    assert core_result.ssa_diagnostics.n_output_step_rows == 0
    assert sim.model.get_state()[0] >= 6


# ── The result's record, a saved result, a rerun, the adapters ───────────────


def test_a_result_keeps_its_rows_through_save_and_rerun(nets, tmp_path):
    pytest.importorskip("h5py")
    r = _sim(nets["chain"]).run(t_span=(0, 10), n_points=21, seed=9, output_step_interval=25)
    assert r.record["run"]["output_step_interval"] == 25
    n_rows = r.ssa_diagnostics["n_output_step_rows"]
    assert n_rows == r.n_times - 21 > 5
    path = tmp_path / "rows.h5"
    r.save(str(path))
    loaded = bngsim.Result.load(str(path))
    np.testing.assert_array_equal(loaded.time, r.time)
    np.testing.assert_array_equal(loaded.species, r.species)
    assert loaded.ssa_diagnostics["n_output_step_rows"] == n_rows
    # A rerun makes the run again, rows included.
    again = r.rerun()
    np.testing.assert_array_equal(again.time, r.time)
    np.testing.assert_array_equal(again.species, r.species)
    assert again.record["run"]["output_step_interval"] == 25


def test_a_rerun_changes_the_interval_or_drops_it(nets):
    """``rerun(output_step_interval=M)`` is the run with rows every M firings,
    and ``None`` the run with the grid's rows alone: row for row the plain run
    of that seed. In the birth model the rows between the grid's read the
    multiples of M."""
    run = {"t_span": (0, 100), "n_points": 3, "seed": 1}
    r = _sim(nets["birth"]).run(**run, output_step_interval=30)
    plain = _sim(nets["birth"]).run(**run)
    fired = int(plain.species[-1, 0])
    ten = r.rerun(output_step_interval=10)
    at = _on_grid(ten, [0.0, 50.0, 100.0])
    np.testing.assert_array_equal(ten.species[~at, 0], np.arange(10, fired + 1, 10))
    assert ten.record["run"]["output_step_interval"] == 10
    free = r.rerun(output_step_interval=None)
    assert free.record["run"]["output_step_interval"] is None
    np.testing.assert_array_equal(free.time, plain.time)
    np.testing.assert_array_equal(free.species, plain.species)
    # An ODE rerun of it fires nothing and takes no interval.
    ode = r.rerun(method="ode")
    assert ode.n_times == 3 and ode.record["run"]["output_step_interval"] is None


def test_the_adapters_hold_every_row(nets):
    """The RoadRunner-style array and the xarray dataset are built from the
    result's rows, however many: their time is the result's time."""
    r = _sim(nets["chain"]).run(t_span=(0, 5), n_points=6, seed=4, output_step_interval=20)
    assert r.n_times > 6
    rr = r.as_roadrunner(["time", "A()"])
    np.testing.assert_array_equal(rr["time"], r.time)
    np.testing.assert_array_equal(rr["A()"], r.species[:, 0])
    pytest.importorskip("xarray")
    ds = r.to_xarray()
    np.testing.assert_array_equal(ds["time"].values, r.time)
    assert ds["species"].shape[0] == r.n_times


def test_a_replicate_check_compares_the_last_rows_at_the_last_time(nets):
    """Each rerun has its own rows between the grid's, and a different number
    of them; the last row of each is still the one at the span's end, which is
    what the check compares, so its figures are those of the check on the run
    without the argument (the same seed, and so the same reruns)."""
    run = {"t_span": (0, 10), "n_points": 3, "seed": 1}
    r = _sim(nets["decay"]).run(**run, output_step_interval=50)
    plain = _sim(nets["decay"]).run(**run)
    assert r.n_times > plain.n_times
    report, plain_report = (x.check("replicates", replicates=3) for x in (r, plain))
    assert "at the last time" in str(report)
    assert str(report) == str(plain_report)


def test_a_replicate_check_compares_at_the_last_sample_time(nets):
    """With the sample times ending before the span, the rows at firings go on
    after them, at each run's own times. The check still compares the runs at
    the last sample time, so its figures are those of the check on the run
    without the argument (the same seeds, and so the same rows there)."""
    run = {"t_span": (0, 10), "sample_times": [1.0, 2.0, 3.0], "seed": 1}
    r = _sim(nets["decay"]).run(**run, output_step_interval=20)
    plain = _sim(nets["decay"]).run(**run)
    assert r.time[-1] > 3.0 == plain.time[-1]
    report, plain_report = (x.check("replicates", replicates=3) for x in (r, plain))
    assert str(report) == str(plain_report)
    columns, plain_columns = (x["checks"][0]["columns"] for x in (report, plain_report))
    assert columns == plain_columns
    assert columns[0]["run_last"] == plain.observables[-1, 0]


def test_a_replicate_check_of_a_capped_run_compares_where_each_run_ended(nets):
    """A run its cap ends after the last sample time is compared there, as its
    reruns are, and not at the sample. In the birth model from A = 0 each firing
    adds one, so each run ends at A = 50 whatever its seed; at t = 2, the last
    sample, A is about 2."""
    r = _sim(nets["birth"]).run(
        t_span=(0, 1000), sample_times=[1.0, 2.0], seed=1, max_sim_steps=50, output_step_interval=7
    )
    assert r.time[-1] > 2.0
    column = r.check("replicates", replicates=3)["checks"][0]["columns"][0]
    assert (column["run_last"], column["mean_last"], column["sd_last"]) == (50, 50, 0)


def test_a_timeout_still_ends_a_run_that_writes_rows(nets, tmp_path):
    """The wall-clock budget is asked as the run goes, whatever it writes: a
    birth at rate 1e7 over 1e6 time units cannot finish in 0.2 s."""
    path = tmp_path / "busy.net"
    path.write_text(BIRTH.replace("1 k 1.0", "1 k 1e7"))
    sim = _sim(str(path), codegen=False)
    with pytest.raises(bngsim.SimulationTimeout):
        sim.run(t_span=(0, 1e6), n_points=3, seed=1, output_step_interval=1000, timeout=0.2)
    assert sim.model.get_state()[0] == 0  # the model is as it was


# ── The BNGL protocol replay ─────────────────────────────────────────────────


def _protocol(*actions: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)
        return parse_bngl_protocol("\n".join(actions) + "\n", strict=False)


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_replay_runs_a_simulate_with_output_step_interval(nets, method):
    """The action's rows are those of ``run(output_step_interval=)``: in the
    birth model A = 4, 8, ... between the grid's rows, and the next action
    starts where the run ended, at t = 50."""
    extra = ",poplevel=>50" if method == "psa" else ""
    protocol = _protocol(
        f'simulate({{method=>"ssa"{extra},t_end=>50,n_steps=>2,output_step_interval=>4,'
        'suffix=>"a"})',
        f'simulate({{method=>"ssa"{extra},continue=>1,t_end=>60,n_steps=>1,suffix=>"b"}})',
    )
    assert protocol.lossy == ()
    out = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol, seed=5)
    a, b = out["a"].result, out["b"].result
    at = _on_grid(a, [0.0, 25.0, 50.0])
    fired = int(a.species[-1, 0])
    assert fired >= 20
    np.testing.assert_array_equal(a.species[~at, 0], np.arange(4, fired + 1, 4))
    assert a.record["run"]["output_step_interval"] == 4
    assert b.time[0] == 50.0 and b.species[0, 0] == fired and b.n_times == 2


# run_network's rows (BNG2.pl 2.9.3) for 0 -> A at rate 5, seed 7, t_end=>10,
# n_steps=>5: with output_step_interval=>20 and with =>20.9, f_i20.gdat and
# f_frac.gdat are the same file, with rows at A = 20, 40 and 60 between the
# grid's. A fraction is floored.
@pytest.mark.parametrize(
    "value, interval",
    [
        ("20", 20),
        ("20.9", 20),
        ('"20.9"', 20),
        ("2.0e1", 20),
        ('"INT_MAX"', 2**31 - 1),
        ('"LONG_MAX"', 2**63 - 1),
    ],
)
def test_a_replay_reads_the_interval_as_run_network_does(nets, value, interval):
    protocol = _protocol(
        f'simulate({{method=>"ssa",t_end=>50,n_steps=>2,output_step_interval=>{value}}})'
    )
    (run,) = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol, seed=5)
    r = run.result
    assert r.record["run"]["output_step_interval"] == interval
    at = _on_grid(r, [0.0, 25.0, 50.0])
    fired = int(r.species[-1, 0])
    np.testing.assert_array_equal(r.species[~at, 0], np.arange(interval, fired + 1, interval))


def test_a_replay_reads_infinity_as_no_rows(nets):
    protocol = _protocol(
        'simulate({method=>"ssa",t_end=>50,n_steps=>2,output_step_interval=>"INFINITY"})'
    )
    (run,) = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol, seed=5)
    assert run.result.n_times == 3 and run.result.record["run"]["output_step_interval"] is None


@pytest.mark.parametrize(
    "action, why",
    [
        (
            'simulate({method=>"ssa",t_end=>10,n_steps=>2,output_step_interval=>0})',
            "step limit that never advances",
        ),
        (
            'simulate({method=>"ssa",t_end=>10,n_steps=>2,output_step_interval=>0.5})',
            "step limit that never advances",
        ),
        (
            'simulate({method=>"ssa",t_end=>10,n_steps=>2,output_step_interval=>-3})',
            "step limit that never advances",
        ),
        (
            'simulate({method=>"ssa",t_end=>10,n_steps=>2,output_step_interval=>"k"})',
            "is not a plain number",
        ),
        (
            'simulate({method=>"ode",t_end=>10,n_steps=>2,output_step_interval=>5})',
            "only for an SSA or PSA run",
        ),
        (
            'parameter_scan({method=>"ssa",parameter=>"k",par_min=>1,par_max=>2,'
            "n_scan_pts=>2,t_end=>10,n_steps=>2,output_step_interval=>5})",
            "for the runs of a scan",
        ),
    ],
)
def test_a_replay_refuses_an_interval_it_cannot_run_before_anything_runs(nets, action, why):
    model = bngsim.Model.from_net(nets["birth"])
    protocol = _protocol('simulate({method=>"ssa",t_end=>5,n_steps=>1})', action)
    with pytest.raises(ConversionError, match=why):
        bngsim.run_protocol(model, protocol, seed=1, allow_lossy=True)
    assert model.get_state()[0] == 0  # the first action did not run either


def test_a_replay_refuses_the_interval_on_a_run_whose_output_starts_late(nets):
    """A run whose output starts after it does is run in two parts, and the
    firings are counted from a run's start."""
    protocol = _protocol('simulate({method=>"ssa",t_end=>10,n_steps=>2,output_step_interval=>5})')
    (step,) = protocol.steps
    late = dataclasses.replace(protocol, steps=(dataclasses.replace(step, output_start=5.0),))
    with pytest.raises(ConversionError, match="counts a run's steps from its start"):
        bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), late, seed=1)


def test_sedml_export_says_the_interval_is_not_in_the_algorithm(nets):
    """SED-ML's algorithm has no parameter for it, so the export says it is
    not in the algorithm (the bngsim annotation carries the action)."""
    from bngsim.convert._sedml import _protocol_algorithm

    protocol = _protocol('simulate({method=>"ssa",t_end=>10,n_steps=>2,output_step_interval=>5})')
    (step,) = protocol.steps
    with pytest.warns(ConversionWarning, match="output_step_interval=>5"):
        _protocol_algorithm(step, 1)
