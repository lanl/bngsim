"""``run(stop_if=...)`` ends an SSA or PSA run where a condition holds (issue #2352).

BNG2.pl's ``simulate({stop_if=>"..."})`` is ``run_network --stop_cond``: the
condition is asked once before the first reaction fires and then after each
firing, and the run quits where it holds, writing a row there. The keyword
does the same for ``method="ssa"`` and ``"psa"``. A run the condition ends
returns its result, whose ``ended_by`` reads ``"stop_if"``; its last row is at
that firing's time (its first row is its only one where the condition held at
the start); the model is left there; and with the same seed the rows before
the end are those of the run without the condition.

The SSA engine has three loops, and each test that counts firings runs all of
the ones its model can take:

* ``fast``: mass-action rates compiled to C, no events (the default for the
  ``.net`` models here; skipped where the build has no compiler to offer);
* ``discrete``: the same models with ``codegen=False``, and any PSA run;
* ``continuous``: a rate that reads ``time()``, or a rate rule.

Where each expected value comes from is said beside it. Counts, and rows that
must be the same run, are compared exactly: asking the condition draws nothing
and reorders nothing, so there is no rounding to allow for.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ConversionError, ConversionWarning
from bngsim._bngsim_core import TimeSpec
from bngsim.convert import parse_bngl_protocol

# 0 -> A at rate k from A = 0. Every firing adds one molecule, so A counts the
# firings, whatever the seed: the first firing after which "A_tot >= N" holds
# is the Nth. `thr` is a threshold a condition can read; `twice` a function.
BIRTH = """begin parameters
    1 k 1.0
    2 thr 10
end parameters
begin species
    1 A() 0
end species
begin functions
    1 twice() 2*A_tot
end functions
begin reactions
    1 0 1 k
end reactions
begin groups
    1 A_tot 1
end groups
"""

# The same with a rate that reads the clock, which the continuous loop runs.
# The rate stays in [0.5, 1.5], so it never vanishes.
BIRTH_TIMED = BIRTH.replace(
    "    1 twice() 2*A_tot\n", "    1 twice() 2*A_tot\n    2 kt() k*(1+0.5*sin(time()))\n"
).replace("    1 0 1 k\n", "    1 0 1 kt\n")

# A -> 0 at rate k per molecule from A = 1000: A counts down by the firings.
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

# A -> 0 from A = 0: no reaction can ever fire.
DEAD = DECAY.replace("1 A() 1000", "1 A() 0")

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

# The chain with a rate that reads an observable through a function, which the
# discrete loop refreshes after each firing: asking the condition must not
# disturb what that refresh leaves.
CHAIN_FUNCTIONAL = CHAIN.replace(
    "begin reactions\n    1 0 1 kin",
    "begin functions\n    1 fin() kin/(1+B_tot/50)\nend functions\nbegin reactions\n    1 0 1 fin",
)

NETS = {
    "birth": BIRTH,
    "birth_timed": BIRTH_TIMED,
    "decay": DECAY,
    "dead": DEAD,
    "chain": CHAIN,
    "chain_timed": CHAIN_TIMED,
    "chain_functional": CHAIN_FUNCTIONAL,
}

# loop -> (the birth model that takes it, the chain model, Simulator keywords)
LOOPS = {
    "fast": ("birth", "chain", {}),
    "discrete": ("birth", "chain", {"codegen": False}),
    "continuous": ("birth_timed", "chain_timed", {}),
}

# A condition no state of these models meets: a count is never negative.
NEVER = "A_tot < 0"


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


# ── The run ends at the first firing after which the condition holds ─────────


@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("n", [1, 7, 250])
def test_a_pure_birth_run_ends_at_the_firing_that_meets_the_condition(nets, loop, n):
    """0 -> A from A = 0 holds A = N after N firings, so "A_tot >= N" first
    holds after the Nth: the run must end with A = N in its last row and in
    the model, having fired N times. Asked a firing late it would read N + 1,
    and never asked, about 1000 (the span fires that many)."""
    birth, _, kw = LOOPS[loop]
    sim = _sim(nets[birth], **kw)
    r = sim.run(t_span=(0, 1000), n_points=1001, seed=11, stop_if=f"A_tot >= {n}")
    _need_loop(loop, r)
    assert r.ended_by == "stop_if"
    assert r.observables["A_tot"][-1] == n  # exact: a count of firings
    assert r.species[-1, 0] == n
    assert r.solver_stats["n_steps"] == n
    assert sim.model.get_state()[0] == n
    # The rows before the last are at the grid's times, and the last is after
    # them, inside the span.
    assert np.all(np.diff(r.time) > 0) and 0 < r.time[-1] < 1000


@pytest.mark.parametrize("codegen", [None, False], ids=["fast", "discrete"])
def test_a_pure_death_run_ends_at_the_firing_that_meets_the_condition(nets, codegen):
    """A -> 0 from A = 1000 holds A = 1000 - N after N firings, so
    "A_tot <= 990" first holds after the tenth."""
    kw = {} if codegen is None else {"codegen": codegen}
    sim = _sim(nets["decay"], **kw)
    r = sim.run(t_span=(0, 100), n_points=101, seed=3, stop_if="A_tot <= 990")
    assert r.ended_by == "stop_if"
    assert r.species[-1, 0] == 990 and r.solver_stats["n_steps"] == 10
    assert sim.model.get_state()[0] == 990


def test_a_psa_run_asks_the_condition_after_each_scaled_firing(nets):
    """In PSA a firing is a scaled firing, a leap of m = max(1, floor(A / N_c))
    molecules (Lin, Feng and Hlavacek 2019, Eq. 14). A -> 0 is the only
    reaction, so the leaps are the same for every seed: from A = 1000 with N_c
    = 100 the first removes 10 (to 990) and the next eleven 9 each, to 981,
    972, ..., 900, 891. "A_tot < 900" first holds at 891, after twelve scaled
    firings; asked after single molecules it would have ended at 899."""
    a, firings = 1000, 0
    while not a < 900:
        a -= max(1, a // 100)
        firings += 1
    assert (a, firings) == (891, 12)  # the recurrence and the sum by hand agree
    sim = _sim(nets["decay"], "psa", poplevel=100)
    r = sim.run(t_span=(0, 100), n_points=11, seed=4, stop_if="A_tot < 900")
    assert r.ended_by == "stop_if"
    assert r.solver_stats["n_steps"] == 12
    assert r.species[-1, 0] == 891  # exact: whole leaps of whole molecules


@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_condition_reads_parameters_functions_and_the_firing_time(nets, loop):
    """The expression reads what a function of the model reads. With thr = 10
    in the model, "A_tot >= thr" ends at A = 10, "twice() >= thr" (twice is
    2*A_tot) at A = 5, and "A_tot >= thr/2 - 1" at A = 4. "time() > 0" does not
    hold at the start, where the time is 0, and holds after the first firing,
    which is at a later time: one firing."""
    birth, _, kw = LOOPS[loop]
    for text, a_end in [
        ("A_tot >= thr", 10),
        ("twice() >= thr", 5),
        ("twice >= thr", 5),
        ("A_tot >= thr/2 - 1", 4),
        ("time() > 0", 1),
        ("A_tot >= 3 && time() > 0", 3),
        ("A_tot >= 3 || A_tot >= 6", 3),
        ("if(A_tot >= 8, 1, 0)", 8),
    ]:
        r = _sim(nets[birth], **kw).run(t_span=(0, 1000), n_points=11, seed=2, stop_if=text)
        _need_loop(loop, r)
        assert r.ended_by == "stop_if", text
        assert r.species[-1, 0] == a_end, text


def test_a_parameter_changed_between_runs_is_read_at_its_new_value(nets):
    """The condition's text is compiled once in the model and kept. It reads
    the parameter, not the value it had: with thr set to 4 the same text ends
    the run at A = 4."""
    sim = _sim(nets["birth"])
    first = sim.run(t_span=(0, 1000), n_points=11, seed=2, stop_if="A_tot >= thr")
    assert first.species[-1, 0] == 10
    sim.model.set_param("thr", 4)
    second = sim.run(
        t_span=(0, 1000), n_points=11, seed=2, stop_if="A_tot >= thr", start="initial"
    )
    assert second.ended_by == "stop_if" and second.species[-1, 0] == 4


def test_a_value_that_is_not_zero_holds_a_nan_included(nets):
    """run_network ends a run where the expression's value is not zero, and a
    NaN is not zero. A count is such a value: "A_tot" holds from A = 1, and
    "A_tot - 3" at once (-3 at the start). "A_tot/A_tot - 1" is 0/0 - 1, a
    NaN, while A = 0 at the start, so it holds there and the run ends at its
    start; BNG2.pl 2.9.3 does the same with stop_if=>"0/0" on this birth model
    (only the t = 0 row in the .gdat, checked by hand). "A_tot/A_tot - 1" read
    from A = 1 on is 0 and never holds, so the same text in a run that starts
    from A = 1 goes to its end."""
    r = _sim(nets["birth"]).run(t_span=(0, 100), n_points=11, seed=2, stop_if="A_tot")
    assert r.ended_by == "stop_if" and r.species[-1, 0] == 1
    r = _sim(nets["birth"]).run(t_span=(0, 100), n_points=11, seed=2, stop_if="A_tot - 3")
    assert r.ended_by == "stop_if" and r.n_times == 1 and r.species[-1, 0] == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the evaluator may say the value is not finite
        r = _sim(nets["birth"]).run(t_span=(0, 20), n_points=11, seed=2, stop_if="A_tot/A_tot - 1")
    assert r.ended_by == "stop_if" and r.n_times == 1 and r.time[-1] == 0
    assert r.species[-1, 0] == 0
    sim = _sim(nets["birth"])
    first = sim.run(t_span=(0, 100), n_points=11, seed=2, stop_if="A_tot >= 1")
    assert first.species[-1, 0] == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = float(first.time[-1])
        r = sim.run(
            t_span=(t0, t0 + 20), n_points=11, seed=2, stop_if="A_tot/A_tot - 1", start="live"
        )
    assert r.ended_by is None and r.n_times == 11


# ── A condition that holds before the first firing ───────────────────────────


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("text", ["1", "A_tot >= 0", "time() >= 0", "k > 0"])
def test_a_condition_that_holds_at_the_start_ends_the_run_there(nets, loop, method, text):
    """Asked before the first firing, a condition that holds ends the run at
    its start: nothing fired, the result is the one row at the start time with
    the start state, and the model is still there."""
    birth, _, kw = LOOPS[loop]
    sim = _sim(nets[birth], method, **kw)
    r = sim.run(t_span=(0, 50), n_points=51, seed=7, stop_if=text)
    assert r.ended_by == "stop_if"
    assert r.n_times == 1 and r.time[0] == 0
    assert r.species[0, 0] == 0 and r.observables["A_tot"][0] == 0
    assert r.solver_stats["n_steps"] == 0
    assert sim.model.get_state()[0] == 0
    assert sim.model._core.current_time == 0


def test_a_run_that_starts_late_asks_the_condition_at_its_start_time(nets):
    """A run over (5, 50) starts at 5: "time() >= 5" holds there and ends it
    at once, and "time() > 5" does not hold until the first firing, which is
    after 5."""
    at_start = _sim(nets["birth"]).run(t_span=(5, 50), n_points=46, seed=7, stop_if="time() >= 5")
    assert at_start.ended_by == "stop_if" and at_start.n_times == 1 and at_start.time[0] == 5
    later = _sim(nets["birth"]).run(t_span=(5, 50), n_points=46, seed=7, stop_if="time() > 5")
    assert later.ended_by == "stop_if" and later.species[-1, 0] == 1 and later.time[-1] > 5


# ── A condition that never holds changes nothing ─────────────────────────────


def _assert_same_run(a: bngsim.Result, b: bngsim.Result) -> None:
    # Exact: the same arithmetic on the same draws.
    np.testing.assert_array_equal(a.time, b.time)
    np.testing.assert_array_equal(a.species, b.species)
    for name in b.observable_names:
        np.testing.assert_array_equal(a.observables[name], b.observables[name])
    np.testing.assert_array_equal(np.asarray(a.expressions), np.asarray(b.expressions))
    assert a.solver_stats["n_steps"] == b.solver_stats["n_steps"]


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize(
    ("net", "kw"),
    [
        ("chain", {}),
        ("chain", {"codegen": False}),
        ("chain_timed", {}),
        ("chain_functional", {}),
        ("chain_functional", {"codegen": False}),
        ("decay", {}),
    ],
    ids=["fast", "discrete", "continuous", "functional", "functional-interpreted", "decay"],
)
def test_a_condition_that_never_holds_gives_the_run_without_it(nets, net, kw, method):
    """Asking the condition draws no random number and moves nothing a later
    draw reads. With the same seed, a run whose condition never holds is the
    run without one, row for row and to the bit, with the same number of
    firings, and it leaves the model in the same state."""
    run = {"t_span": (0, 10), "n_points": 41, "seed": 9}
    plain_sim = _sim(nets[net], method, **kw)
    plain = plain_sim.run(**run)
    asked_sim = _sim(nets[net], method, **kw)
    asked = asked_sim.run(**run, stop_if=NEVER)
    assert plain.ended_by is None and asked.ended_by is None
    assert asked.n_times == 41 and plain.solver_stats["n_steps"] > 10
    _assert_same_run(asked, plain)
    np.testing.assert_array_equal(asked_sim.model.get_state(), plain_sim.model.get_state())
    assert asked_sim.model._core.current_time == plain_sim.model._core.current_time == 10
    # ...and the run after it is the same run too.
    _assert_same_run(
        asked_sim.run(t_span=(10, 12), n_points=5, seed=1, start="live"),
        plain_sim.run(t_span=(10, 12), n_points=5, seed=1, start="live"),
    )


@pytest.mark.parametrize("extra", ["", "; q = 0; q' = 1"], ids=["discrete", "continuous"])
def test_a_condition_that_never_holds_changes_no_run_with_events(extra):
    """The same on a model whose events fire at times and on counts, with and
    without a rate rule: the condition is asked after the events a firing
    triggers, and asking leaves them as they were."""
    ant = (
        f"species S = 0, Y = 0, Z = 30; J: => Y; 20; D: Z => ; 0.3*Z{extra}\n"
        "E1: at (time >= 0.25), t0=false: Y = 100\n"
        "E2: at (Y > 110.5), t0=false: S = S + 7, Y = 0\n"
    )
    out = []
    for stop_if in (None, "S < 0"):
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(ant), method="ssa")
        out.append(sim.run(t_span=(0, 5), n_points=51, seed=6, stop_if=stop_if))
    plain, asked = out
    assert asked.ended_by is None
    assert plain.solver_stats["n_steps"] > 50
    _assert_same_run(asked, plain)


# ── The rows ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_rows_before_the_end_are_those_of_the_run_without_the_condition(nets, loop, method):
    """With the same seed, the run a condition ends is the run without it up
    to the firing it ends at. So every row but its last is that run's row at
    the same grid time, to the bit; its last is at a time between the two grid
    times around it; and B, which the condition watches, reads below 20 in
    every row before the last and 20 or more in the last. (In PSA a leap can
    carry B past 20.)"""
    _, chain, kw = LOOPS[loop]
    run = {"t_span": (0, 10), "n_points": 201, "seed": 9}
    plain = _sim(nets[chain], method, **kw).run(**run)
    ended = _sim(nets[chain], method, **kw).run(**run, stop_if="B_tot >= 20")
    if method == "ssa":
        _need_loop(loop, ended)
    assert plain.ended_by is None and ended.ended_by == "stop_if"
    n = ended.n_times - 1  # the grid rows it holds
    assert 1 <= n < plain.n_times
    np.testing.assert_array_equal(ended.time[:n], plain.time[:n])
    np.testing.assert_array_equal(ended.species[:n], plain.species[:n])
    for name in ("A_tot", "B_tot"):
        np.testing.assert_array_equal(ended.observables[name][:n], plain.observables[name][:n])
    assert plain.time[n - 1] <= ended.time[-1] <= plain.time[n]
    b = ended.observables["B_tot"]
    assert np.all(b[:-1] < 20) and b[-1] >= 20
    if method == "ssa":
        assert b[-1] == 20  # one molecule a firing: the first count of 20
    assert plain.solver_stats["n_steps"] > ended.solver_stats["n_steps"] > 0


@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_run_ends_at_the_first_firing_that_meets_the_condition_not_a_later_one(nets, loop):
    """B goes up and down in the chain, so "the first time B reads 12" is a
    particular firing. The run without the condition, with the same seed on a
    grid of 1e-3, shows the grid step in which B first reads 12; the run with
    the condition, on a grid of 0.5, must end at a time in that step. (The
    grid changes no draw: both runs are checked to agree at the times they
    share.)"""
    _, chain, kw = LOOPS[loop]
    ended = _sim(nets[chain], **kw).run(
        t_span=(0, 10), n_points=21, seed=21, stop_if="B_tot >= 12"
    )
    _need_loop(loop, ended)
    fine = _sim(nets[chain], **kw).run(t_span=(0, 10), n_points=10001, seed=21)
    b = fine.observables["B_tot"]
    first = int(np.argmax(b >= 12))
    assert b[first] == 12 and np.all(b[:first] < 12)
    assert fine.time[first - 1] < ended.time[-1] <= fine.time[first]
    assert ended.observables["B_tot"][-1] == 12
    n = ended.n_times - 1
    np.testing.assert_array_equal(ended.species[:n], fine.species[: 500 * n : 500])


def test_the_time_of_the_stop_has_its_gamma_mean(nets):
    """The Nth firing of 0 -> A at rate k is at a Gamma(N, 1/k) time: mean
    N/k = 25 and standard deviation sqrt(N)/k = 5 for N = 25, k = 1. Over 400
    seeds the mean stop time is within 4 standard errors (4 * 5/20 = 1.0) of
    25: a false alarm about 6 times in 100,000, and a condition asked one
    firing late (mean 26) or early (24) is 4 standard errors off."""
    sim = _sim(nets["birth"])
    stops = [
        sim.run(
            t_span=(0, 1000), n_points=3, seed=1000 + s, stop_if="A_tot >= 25", start="initial"
        ).time[-1]
        for s in range(400)
    ]
    assert abs(np.mean(stops) - 25.0) < 4 * 5.0 / np.sqrt(400)
    # ...and its spread is the Gamma's: the standard deviation of a sample
    # standard deviation of 400 such draws is about 5 * 0.04; 20% is 5 of them.
    assert np.std(stops, ddof=1) == pytest.approx(5.0, rel=0.2)


# ── Between firings the condition is not asked ───────────────────────────────


def test_a_condition_that_becomes_true_while_nothing_fires_does_not_end_the_run(nets):
    """A -> 0 from A = 0 never fires. "time() > 5" does not hold at the start
    and holds from 5 on, but there is no firing to ask it after: the run goes
    to its end with every row, as run_network's does."""
    r = _sim(nets["dead"]).run(t_span=(0, 10), n_points=11, seed=1, stop_if="time() > 5")
    assert r.ended_by is None
    assert r.n_times == 11 and r.time[-1] == 10
    assert r.solver_stats["n_steps"] == 0


@pytest.mark.parametrize("extra", ["", "; q = 0; q' = 1"], ids=["discrete", "continuous"])
def test_an_event_is_not_a_firing_and_does_not_end_the_run_by_itself(extra):
    """E1 sets Y to 100 at t = 0.5, which makes "Y > 50" true; no reaction
    fires then, so the run does not end there. It ends at the first firing of
    J (=> Z at rate 2) after 0.5. The run without the condition, with the same
    seed and grid, shows the grid step in which Z first goes up after the row
    at 0.5: the run with the condition must end at a time in that step, with
    that Z, and hold every grid row before it."""
    ant = f"species Y = 0, Z = 0; J: => Z; 2{extra}\nE1: at (time >= 0.5), t0=false: Y = 100\n"
    out = []
    for stop_if in (None, "Y > 50"):
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(ant), method="ssa")
        r = sim.run(t_span=(0, 50), n_points=50001, seed=6, stop_if=stop_if)
        out.append((r, r.as_roadrunner(["time", "Y", "Z"])))
    (_, plain), (r, rr) = out
    assert r.ended_by == "stop_if"
    at_event = 500  # the row at t = 0.5 on a grid of 1e-3
    assert plain["time"][at_event] == 0.5 and plain["Y"][at_event + 1] == 100
    first = at_event + 1 + int(np.argmax(plain["Z"][at_event + 1 :] > plain["Z"][at_event]))
    assert plain["Z"][first] == plain["Z"][at_event] + 1
    assert plain["time"][first - 1] < rr["time"][-1] <= plain["time"][first]
    assert rr["time"][-1] > 0.5 and rr["Y"][-1] == 100
    assert rr["Z"][-1] == plain["Z"][first] == r.solver_stats["n_steps"]
    # Every grid row before that firing is there, those after the event, which
    # read Y = 100, included: none of them ended the run.
    assert r.n_times == first + 1
    np.testing.assert_array_equal(rr["Y"][:-1], plain["Y"][:first])
    np.testing.assert_array_equal(rr["Z"][:-1], plain["Z"][:first])


@pytest.mark.parametrize("extra", ["", "; q = 0; q' = 1"], ids=["discrete", "continuous"])
def test_the_events_a_firing_triggers_run_before_the_condition_is_asked(extra):
    """J adds one Y per firing. E2 rises when Y reaches 5, which the fifth
    firing does, and sets S to 7 at that firing's time. "S > 5" then holds at
    the fifth firing: the run ends there with Y = 5 and S = 7, not at the
    sixth, as it would were the condition asked before the event ran."""
    ant = f"species S = 0, Y = 0; J: => Y; 20{extra}\nE2: at (Y > 4.5), t0=false: S = 7\n"
    model = bngsim.Model.from_antimony_string(ant)
    sim = bngsim.Simulator(model, method="ssa")
    r = sim.run(t_span=(0, 10), n_points=11, seed=6, stop_if="S > 5")
    assert r.ended_by == "stop_if" and r.solver_stats["n_steps"] == 5
    y, s = (r.as_roadrunner([name])[name] for name in ("Y", "S"))
    assert y[-1] == 5 and s[-1] == 7
    state = dict(zip(model.species_names, model.get_state(), strict=True))
    assert state["Y"] == 5 and state["S"] == 7


def test_a_rate_rule_is_not_a_firing_and_is_read_at_the_firing_time():
    """q' = 1 from q = 0 is q = t. "q > 1" becomes true at t = 1 with no
    firing; the run ends at J's first firing after that, and the last row
    reads q at that time. J fires 20 times a unit of time, so that firing is
    within 0.5 of t = 1 but for a chance of exp(-10). The tolerance on q is
    the continuous loop's own for a rate-rule target, rtol 1e-6 and atol 1e-9
    a step, with a factor of 100 for the steps there are."""
    model = bngsim.Model.from_antimony_string("species Y = 0; J: => Y; 20; q = 0; q' = 1\n")
    sim = bngsim.Simulator(model, method="ssa")
    r = sim.run(t_span=(0, 10), n_points=11, seed=8, stop_if="q > 1")
    assert r.ended_by == "stop_if"
    rr = r.as_roadrunner(["time", "Y", "q"])
    assert 1.0 < rr["time"][-1] < 1.5
    assert rr["q"][-1] == pytest.approx(rr["time"][-1], rel=1e-4, abs=1e-7)
    assert rr["Y"][-1] == r.solver_stats["n_steps"]


# ── With max_sim_steps ───────────────────────────────────────────────────────


@pytest.mark.parametrize("loop", list(LOOPS))
def test_with_a_cap_the_run_ends_at_whichever_comes_first(nets, loop):
    """On the birth model "A_tot >= 10" holds after the tenth firing. A cap of
    5 comes first and is what ended the run (A = 5); a cap of 20 comes after
    (A = 10, the condition); and a cap of 10 is met by the same firing, which
    reads as the condition's."""
    birth, _, kw = LOOPS[loop]
    for cap, a_end, by in [(5, 5, "max_sim_steps"), (20, 10, "stop_if"), (10, 10, "stop_if")]:
        r = _sim(nets[birth], **kw).run(
            t_span=(0, 1000), n_points=11, seed=5, stop_if="A_tot >= 10", max_sim_steps=cap
        )
        _need_loop(loop, r)
        assert (r.ended_by, r.species[-1, 0], r.solver_stats["n_steps"]) == (by, a_end, a_end)


# ── The model after the run ──────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("loop", list(LOOPS))
def test_the_model_is_left_where_the_run_ended(nets, loop, method):
    """The model holds the last row's state and time, and the next run
    continues from them: its first row is the ended run's last."""
    _, chain, kw = LOOPS[loop]
    sim = _sim(nets[chain], method, **kw)
    r = sim.run(t_span=(0, 10), n_points=21, seed=9, stop_if="B_tot >= 20")
    assert r.ended_by == "stop_if"
    np.testing.assert_array_equal(sim.model.get_state(), r.species[-1])
    assert sim.model._core.current_time == r.time[-1]
    t_stop = float(r.time[-1])
    nxt = sim.run(t_span=(t_stop, t_stop + 1), n_points=3, seed=2, start="live")
    assert nxt.time[0] == t_stop
    np.testing.assert_array_equal(nxt.species[0], r.species[-1])
    assert nxt.ended_by is None and nxt.time[-1] == t_stop + 1


@pytest.mark.parametrize("loop", list(LOOPS))
def test_a_run_far_from_zero_reports_the_firing_time(nets, loop):
    """A run that starts at 1e12 counts its clock from there and reports the
    times asked for. The grid rows are still at exactly those times, and the
    last row is at the firing's time, between two of them."""
    birth, _, kw = LOOPS[loop]
    t0 = 1e12
    grid = [t0 + i for i in range(0, 101)]
    r = _sim(nets[birth], **kw).run(sample_times=grid, seed=13, stop_if="A_tot >= 30")
    _need_loop(loop, r)
    n = r.n_times - 1
    assert r.ended_by == "stop_if" and r.species[-1, 0] == 30
    np.testing.assert_array_equal(r.time[:n], grid[:n])
    assert grid[n - 1] < r.time[-1] < grid[n]


def test_sample_times_inside_a_span_keep_the_row_the_run_ended_at(nets):
    """With sample times inside a span the run starts at the span's start,
    whose row is not one of the sample times and is left out of the result. A
    run the condition ends at a firing keeps that firing's row as its last; a
    run it ends at the start keeps the start's row, the only one there is."""
    sim = _sim(nets["birth"])
    r = sim.run(
        t_span=(0, 100), sample_times=[10.0, 20.0, 30.0, 90.0], seed=3, stop_if="A_tot >= 25"
    )
    assert r.ended_by == "stop_if" and r.species[-1, 0] == 25
    assert r.time[0] == 10.0 and np.all(np.diff(r.time) > 0)
    assert set(r.time[:-1]) <= {10.0, 20.0, 30.0, 90.0}
    early = _sim(nets["birth"]).run(
        t_span=(0, 100), sample_times=[10.0, 20.0], seed=3, stop_if="A_tot >= 2"
    )
    # Two firings at rate 1 before t = 10 (but for a chance of 11*exp(-10)):
    # the only row is the firing's.
    assert early.ended_by == "stop_if" and early.n_times == 1
    assert 0 < early.time[0] < 10 and early.species[0, 0] == 2
    start = _sim(nets["birth"]).run(
        t_span=(0, 100), sample_times=[10.0, 20.0], seed=3, stop_if="A_tot >= 0"
    )
    assert start.ended_by == "stop_if" and start.n_times == 1
    assert start.time[0] == 0 and start.species[0, 0] == 0


# ── What is refused ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", ["", "   ", 0, 1, True, False, 2.5, ["A_tot > 1"], b"A_tot > 1"])
def test_a_condition_that_is_not_text_is_refused(nets, bad):
    sim = _sim(nets["birth"])
    with pytest.raises(bngsim.UsageError, match="stop_if must be None or a BNGL expression"):
        sim.run(t_span=(0, 10), n_points=11, seed=1, stop_if=bad)
    assert sim.model.get_state()[0] == 0


@pytest.mark.parametrize(
    "bad", ["Nope >= 3", "A_tot >=", "A_tot >= 3)", "A_tot => 3", "nosuch() > 1"]
)
def test_a_condition_the_model_cannot_read_is_refused_before_the_run(nets, bad):
    """A name the model does not have, or text that is not an expression, is
    refused by name before anything runs: the model is as it was, and the next
    run is the one a fresh simulator makes."""
    sim = _sim(nets["birth"])
    with pytest.raises(bngsim.UsageError, match="stop_if") as err:
        sim.run(t_span=(0, 10), n_points=11, seed=1, stop_if=bad)
    assert bad in str(err.value)
    assert sim.model.get_state()[0] == 0 and sim.model._core.current_time == 0
    after = sim.run(t_span=(0, 10), n_points=11, seed=1)
    fresh = _sim(nets["birth"]).run(t_span=(0, 10), n_points=11, seed=1)
    np.testing.assert_array_equal(after.species, fresh.species)


def test_none_is_no_condition(nets):
    plain = _sim(nets["chain"]).run(t_span=(0, 5), n_points=11, seed=4)
    none = _sim(nets["chain"]).run(t_span=(0, 5), n_points=11, seed=4, stop_if=None)
    assert none.ended_by is None
    np.testing.assert_array_equal(none.species, plain.species)


def test_an_ode_run_refuses_the_condition(nets):
    sim = bngsim.Simulator(bngsim.Model.from_net(nets["decay"]), method="ode")
    with pytest.raises(bngsim.UsageError, match="stop_if is only supported for method='ssa'"):
        sim.run(t_span=(0, 10), n_points=11, stop_if="A_tot < 500")
    # ...and the ODE run without it is unchanged: A = 1000 exp(-0.1 t), to the
    # solver's default tolerances (rtol 1e-8) with a factor of 100.
    r = sim.run(t_span=(0, 10), n_points=11)
    assert r.ended_by is None
    np.testing.assert_allclose(r.species[:, 0], 1000 * np.exp(-0.1 * r.time), rtol=1e-6)


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stop_condition_with_the_condition_is_refused(nets, method):
    """add_stop_condition (issue #2018) is asked at the grid's rows and raises;
    stop_if is asked after each firing and returns. Together they are refused
    until a later change, and the run is made once the one is cleared."""
    sim = _sim(nets["birth"], method)
    sim.add_stop_condition("A_tot > 3")
    with pytest.raises(bngsim.UsageError, match="stop_if is refused while stop conditions"):
        sim.run(t_span=(0, 100), n_points=11, seed=1, stop_if="A_tot >= 5")
    assert sim.model.get_state()[0] == 0
    sim.clear_stop_conditions()
    r = sim.run(t_span=(0, 100), n_points=11, seed=1, stop_if="A_tot >= 5")
    assert r.ended_by == "stop_if" and r.species[-1, 0] == 5 and r.stop_condition is None


# X in c, born at a constant rate (no reaction where an assignment rule sizes c,
# which the SSA gate refuses for one). Where c's size moves, the SSA state holds X's
# count over the load-time size (#741) and the rows report the count over the
# live size (#1464); a condition read from the state would end the run at a
# value the rows never show: "X >= 30" with c' = 1 ended at a reported [X] of
# 13 (the stored count over c = 1 was 30 while c had grown to 2.3).
_BIRTH = "J: => X; 20;\n"
_LIVE_SIZED = {
    "rate-rule": _BIRTH + "c' = 1;\n",
    "event": _BIRTH + "E1: at time > 0.5: c = 4;\n",
    "assignment-rule": "c := 1 + time;\n",
}


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("sizing", sorted(_LIVE_SIZED))
def test_a_compartment_whose_size_moves_refuses_the_condition(method, sizing):
    """Refused before the run, as the loader refuses every other reader of the
    stored value; the same model runs without the condition."""
    pytest.importorskip("antimony")
    text = "compartment c = 1;\nspecies X in c; X = 10;\n" + _LIVE_SIZED[sizing]
    sim_kw = {"poplevel": 100} if method == "psa" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method=method, **sim_kw)
        with pytest.raises(bngsim.UsageError, match="compartment whose size moves during the run"):
            sim.run(t_span=(0, 2), n_points=3, seed=1, stop_if="X >= 30")
        r = sim.run(t_span=(0, 2), n_points=3, seed=1)
    assert r.ended_by is None


def test_a_compartment_whose_size_holds_takes_the_condition():
    """The same model with c fixed at 1: each firing adds one to [X], so
    "X >= 30" first holds after the 20th firing, at [X] = 30 exactly."""
    pytest.importorskip("antimony")
    text = "compartment c = 1;\nspecies X in c; X = 10;\n" + _BIRTH
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ssa")
        r = sim.run(t_span=(0, 100), n_points=11, seed=1, stop_if="X >= 30")
    assert r.ended_by == "stop_if"
    assert r.species[-1, 0] == 30


def test_the_batch_calls_refuse_the_condition_by_name(nets):
    """run_batch, run_replicates and parameter_scan do not take it yet, and
    each says so."""
    sim = _sim(nets["birth"])
    calls = {
        "run_batch": lambda: sim.run_batch(
            t_span=(0, 1), n_points=3, params=[{"k": 1.0}], stop_if="A_tot >= 5"
        ),
        "run_replicates": lambda: sim.run_replicates(
            2, t_span=(0, 1), n_points=3, stop_if="A_tot >= 5"
        ),
        "parameter_scan": lambda: sim.parameter_scan(
            "k", par_scan_vals=[1.0], t_span=(0, 1), n_points=3, stop_if="A_tot >= 5"
        ),
    }
    for name, call in calls.items():
        with pytest.raises(TypeError, match=f"{name}\\(\\) takes no stop_if yet"):
            call()
    assert sim.model.get_state()[0] == 0


# ── The engine, called directly ──────────────────────────────────────────────


def _core_times(t_end: float, n: int) -> TimeSpec:
    times = TimeSpec()
    times.t_start, times.t_end, times.n_points = 0.0, t_end, n
    return times


def test_the_engine_refuses_a_blank_or_unreadable_condition_and_one_with_a_stop(nets):
    sim = _sim(nets["birth"], codegen=False)
    core = sim._sim
    for run in (
        lambda **kw: core.run(_core_times(10.0, 11), 1, 0.0, **kw),
        lambda **kw: core.run_psa(_core_times(10.0, 11), 1, 10.0, 0.0, **kw),
    ):
        with pytest.raises(ValueError, match="stop_if is empty"):
            run(stop_if=" ")
        with pytest.raises(ValueError, match="not an expression of this model"):
            run(stop_if="Nope > 1")
    with pytest.raises(ValueError, match="stop_if cannot be given together with a stop"):
        core.run(_core_times(10.0, 11), 1, 0.0, lambda *a: False, [0], [], stop_if="A_tot > 1")
    with pytest.raises(ValueError, match="not an expression of this model"):
        core.check_stop_if("Nope > 1")
    core.check_stop_if("A_tot > 1")
    assert sim.model.get_state()[0] == 0
    # The engine's own run with a condition: ten firings.
    r = core.run(_core_times(1000.0, 11), 1, 0.0, stop_if="A_tot >= 10")
    assert r.ssa_diagnostics.ended_by == "stop_if" and sim.model.get_state()[0] == 10


def test_a_condition_met_past_the_grids_last_row_keeps_the_grid(nets):
    """A caller of the engine can give sample times that end before t_end. The
    continuous loop then fires on past the last row, and a condition met there
    has no row left to write: the result keeps the grid's rows, names the
    condition, and the model holds the state after the 50th firing, at its
    time."""
    sim = _sim(nets["birth_timed"])
    times = TimeSpec()
    times.t_start, times.t_end = 0.0, 1000.0
    times.sample_times = [0.0, 0.001, 0.002]
    core_result = sim._sim.run(times, 5, 0.0, stop_if="A_tot >= 50")
    assert core_result.ssa_diagnostics.ended_by == "stop_if"
    assert list(core_result.time) == [0.0, 0.001, 0.002]
    assert sim.model.get_state()[0] == 50
    assert 0.002 < sim.model._core.current_time < 1000.0


# ── The result's record, a saved result, a rerun ─────────────────────────────


def test_an_ended_result_keeps_what_ended_it_through_save_and_rerun(nets, tmp_path):
    pytest.importorskip("h5py")
    r = _sim(nets["chain"]).run(t_span=(0, 10), n_points=21, seed=9, stop_if="B_tot >= 20")
    assert r.record["run"]["stop_if"] == "B_tot >= 20"
    assert r.summary()["ended_by"] == "stop_if"
    path = tmp_path / "ended.h5"
    r.save(str(path))
    loaded = bngsim.Result.load(str(path))
    assert loaded.ended_by == "stop_if"
    np.testing.assert_array_equal(loaded.time, r.time)
    # A rerun makes the run again, condition included: the same rows.
    again = r.rerun()
    assert again.ended_by == "stop_if"
    np.testing.assert_array_equal(again.time, r.time)
    np.testing.assert_array_equal(again.species, r.species)
    # And a run without one says none was set.
    plain = _sim(nets["chain"]).run(t_span=(0, 1), n_points=3, seed=9)
    assert plain.record["run"]["stop_if"] is None and plain.summary()["ended_by"] is None


def test_a_rerun_changes_the_condition_or_drops_it(nets):
    r = _sim(nets["birth"]).run(t_span=(0, 50), n_points=6, seed=9, stop_if="A_tot >= 10")
    assert r.species[-1, 0] == 10
    other = r.rerun(stop_if="A_tot >= 4")
    assert other.ended_by == "stop_if" and other.species[-1, 0] == 4
    dropped = r.rerun(stop_if=None)
    plain = _sim(nets["birth"]).run(t_span=(0, 50), n_points=6, seed=9)
    assert dropped.ended_by is None and dropped.time[-1] == 50
    np.testing.assert_array_equal(dropped.species, plain.species)
    # An ODE rerun asks nothing after firings: the condition is left out.
    ode = r.rerun(method="ode")
    assert ode.ended_by is None and ode.time[-1] == 50


def test_a_replicate_check_of_an_ended_run_says_where_its_rows_end(nets):
    r = _sim(nets["birth"]).run(t_span=(0, 50), n_points=6, seed=9, stop_if="A_tot >= 10")
    (check,) = r.check("replicates", replicates=3)["checks"]
    note = check["note"]
    assert "stop_if first held" in note and "at the last time" not in note


# ── The BNGL protocol replay ─────────────────────────────────────────────────


def _protocol(*actions: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)
        return parse_bngl_protocol("\n".join(actions) + "\n", strict=False)


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_replay_runs_a_simulate_with_stop_if(nets, method):
    """``simulate({method=>"ssa",stop_if=>"A_tot>=30"})`` is the run with the
    condition: the birth model ends at A = 30 (for PSA at poplevel 1000, below
    which no leap is scaled), and the action after it starts from that state
    and time."""
    pop = ",poplevel=>1000" if method == "psa" else ""
    protocol = _protocol(
        f'simulate({{method=>"{method}",t_end=>1000,n_steps=>10,stop_if=>"A_tot>=30",seed=>3{pop}}})',
        f'simulate({{method=>"{method}",continue=>1,t_end=>1000,n_steps=>10,'
        f'stop_if=>"A_tot>=42",seed=>4{pop}}})',
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)  # nothing is ignored or lost
        out = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol)
    first, second = out[0].result, out[1].result
    assert first.ended_by == "stop_if" and first.species[-1, 0] == 30
    assert second.time[0] == first.time[-1] and second.species[0, 0] == 30
    assert second.ended_by == "stop_if" and second.species[-1, 0] == 42
    assert out.model.get_state()[0] == 42


@pytest.mark.parametrize("value", ['""', "0", '"0"', "0.0", "0e0"])
def test_a_replay_reads_a_stop_if_that_is_false_in_perl_as_not_given(nets, value):
    """BNG2.pl tests ``if ($stop_if)`` before it passes the condition on: the
    empty string, the number 0 (however it is written) and the string "0" are
    false in Perl, so the run has no condition and is the run without the
    argument, row for row. With such a value ``print_on_stop`` is ignored
    too, and nothing warns."""
    model = bngsim.Model.from_net(nets["chain"])
    action = 'simulate({{method=>"ssa",t_end=>5,n_steps=>5,seed=>3{}}})'
    plain = bngsim.run_protocol(model, _protocol(action.format("")))[0].result
    for extra in (f",stop_if=>{value}", f",stop_if=>{value},print_on_stop=>0"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConversionWarning)
            r = bngsim.run_protocol(model, _protocol(action.format(extra)))[0].result
        assert r.ended_by is None and r.record["run"]["stop_if"] is None
        np.testing.assert_array_equal(r.species, plain.species)


@pytest.mark.parametrize(("value", "rows"), [('"0.0"', 6), ('"00"', 6), ("1", 1), ('"1"', 1)])
def test_a_replay_reads_a_stop_if_that_is_true_in_perl_as_the_condition(nets, value, rows):
    """The strings "0.0" and "00" are true in Perl, so BNG2.pl passes them to
    run_network as the condition, whose value, 0, never holds: the run goes to
    its end with a condition set. The number 1 is a condition that always
    holds: the run ends at its start, with one row."""
    model = bngsim.Model.from_net(nets["chain"])
    protocol = _protocol(
        f'simulate({{method=>"ssa",t_end=>5,n_steps=>5,seed=>3,stop_if=>{value}}})'
    )
    r = bngsim.run_protocol(model, protocol)[0].result
    assert r.record["run"]["stop_if"] is not None
    assert r.n_times == rows
    assert r.ended_by == ("stop_if" if rows == 1 else None)


@pytest.mark.parametrize("print_on_stop", ["1", "0", "-1", '"-1"', '"no"'])
def test_a_replay_keeps_the_stop_row_whatever_print_on_stop_says(nets, print_on_stop):
    """With a stop_if, print_on_stop is taken. BNG2.pl turns the printing of
    the stop row off in the .gdat file for some values (-1 for one); the
    result keeps the row in every case, at the firing's time with A = 30."""
    protocol = _protocol(
        'simulate({method=>"ssa",t_end=>1000,n_steps=>10,stop_if=>"A_tot>=30",seed=>3,'
        f"print_on_stop=>{print_on_stop}}})"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)
        r = bngsim.run_protocol(bngsim.Model.from_net(nets["birth"]), protocol)[0].result
    assert r.ended_by == "stop_if" and r.species[-1, 0] == 30
    assert 0 < r.time[-1] < 100  # between grid rows, not on one


def test_a_replay_ignores_print_on_stop_without_a_stop_if(nets):
    """BNG2.pl reads print_on_stop only inside ``if ($stop_if)``: alone it
    does nothing, and the replay's run is the one without it, with no warning
    that an argument was not read."""
    model = bngsim.Model.from_net(nets["chain"])
    action = 'simulate({{method=>"ssa",t_end=>5,n_steps=>5,seed=>3{}}})'
    plain = bngsim.run_protocol(model, _protocol(action.format("")))[0].result
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)
        r = bngsim.run_protocol(model, _protocol(action.format(",print_on_stop=>0")))[0].result
    assert r.ended_by is None
    np.testing.assert_array_equal(r.species, plain.species)


@pytest.mark.parametrize(
    ("action", "why"),
    [
        ('simulate({method=>"ode",t_end=>10,n_steps=>5,stop_if=>"A_tot>3"})', "CVODE step"),
        (
            'parameter_scan({method=>"ssa",parameter=>"k",par_min=>1,par_max=>2,n_scan_pts=>2,'
            't_end=>10,n_steps=>5,stop_if=>"A_tot>3"})',
            "runs of a scan",
        ),
        ('simulate({method=>"pla",t_end=>10,n_steps=>5,stop_if=>"A_tot>3"})', "SSA or PSA run"),
        ('simulate({method=>"ssa",t_end=>10,n_steps=>5,stop_if=>" "})', "blank but true in Perl"),
    ],
)
def test_a_replay_refuses_a_stop_if_it_cannot_run_before_anything_runs(nets, action, why):
    """Refused before the first step: the earlier, runnable action has not run
    (the replay works on a clone, and nothing is returned)."""
    protocol = _protocol('simulate({method=>"ssa",t_end=>1,n_steps=>1,seed=>1})', action)
    model = bngsim.Model.from_net(nets["birth"])
    with pytest.raises(ConversionError, match=why):
        bngsim.run_protocol(model, protocol)
    assert model.get_state()[0] == 0


def test_a_replay_refuses_a_stop_if_the_model_cannot_read(nets):
    """BNG2.pl refuses a condition that names what the model does not have;
    the replay does too, naming the action, and returns nothing."""
    protocol = _protocol('simulate({method=>"ssa",t_end=>10,n_steps=>5,stop_if=>"Nope>3"})')
    model = bngsim.Model.from_net(nets["birth"])
    with pytest.raises(ConversionError, match="stop_if 'Nope>3'"):
        bngsim.run_protocol(model, protocol)
    assert model.get_state()[0] == 0


def test_an_ode_replay_with_a_stop_if_false_in_perl_runs(nets):
    """A value BNG2.pl reads as not given is no condition on any run, an ODE
    run included."""
    protocol = _protocol('simulate({method=>"ode",t_end=>10,n_steps=>5,stop_if=>0})')
    r = bngsim.run_protocol(bngsim.Model.from_net(nets["decay"]), protocol)[0].result
    assert r.n_times == 6 and r.time[-1] == 10


def test_sedml_export_says_the_condition_is_not_in_the_algorithm(nets):
    """SED-ML has no term for the condition, so a tool that reads the document
    runs without it: the export says so, as it does for max_sim_steps, and
    says nothing of a value that is no condition."""
    from bngsim.convert import write_sedml_protocol

    protocol = _protocol(
        'simulate({method=>"ssa",t_end=>10,n_steps=>5,stop_if=>"A_tot>3",seed=>1})'
    )
    with pytest.warns(ConversionWarning, match="does not hold its stop_if=>A_tot>3"):
        write_sedml_protocol(protocol)
    for extra in ("", ",stop_if=>0"):
        plain = _protocol(f'simulate({{method=>"ssa",t_end=>10,n_steps=>5,seed=>1{extra}}})')
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConversionWarning)
            write_sedml_protocol(plain)
