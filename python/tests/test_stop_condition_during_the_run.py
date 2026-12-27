"""A stop condition ends the run where it holds (issue #2018).

A condition used to be asked of the result once the run had gone to its end
time. So a run that failed after the condition held failed: ``A' = A**2`` from
A = 1 passes 10 at t = 0.9 and blows up at t = 1, and with ``Atot > 10`` over
(0, 2) the run raised ``SimulationError`` at t = 1. A long span was integrated
in full, and the stop time was the first sample past the crossing.

An ODE, SSA or PSA run now asks an expression condition at each sample it
records and ends at the first one it holds at, the model left there; an ODE run
finds where a comparison starts to hold between two samples and ends at that
time. A condition never met gives the run it gave before, to the bit.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import StopConditionMet

BLOW = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 1
end species
begin reactions
    1 1,1 1,1,1 k
end reactions
begin groups
    1 Atot 1
end groups
"""

DECAY = """begin parameters
    1 k 0.1
end parameters
begin species
    1 A() 100
end species
begin reactions
    1 1 0 k
end reactions
begin groups
    1 A_tot 1
end groups
"""

# A -> 2A at rate 1 from 10: the population grows as 10 e^t, and an SSA run
# over (0, 30) takes about 10 e^30 firings.
GROW = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 10
end species
begin reactions
    1 1 1,1 k
end reactions
begin groups
    1 Atot 1
end groups
"""

# 0 -> A at rate 1: A = t exactly, which an ODE run lands on to the bit.
LINEAR = """begin parameters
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

# Lotka-Volterra around (10, 10), period about 2 pi: every unit of time costs
# steps, so a long span costs in proportion.
CYCLE = """begin parameters
    1 a 1.0
    2 b 0.1
    3 c 1.0
end parameters
begin species
    1 X() 10
    2 Y() 5
end species
begin reactions
    1 1 1,1 a
    2 1,2 2,2 b
    3 2 0 c
end reactions
begin groups
    1 Xtot 1
    2 Ytot 2
end groups
"""

# A threshold that falls past S = 1.2 closes the window S < thr() at t_close;
# Y integrates a Gaussian pulse while it is open (test_net_state_switch_stepping).
# The step that crosses t_close reads the closed side's rate, and a row inside
# it reads Y = 0 until the run re-takes the step up to the crossing.
CLOSING_PULSE = """\
begin parameters
    1 k    10.0
    2 A    0.5
    3 tp   30.05
    4 sig  0.001
    5 tz   {tz!r}
    6 wz   0.003
    7 one  1.0
end parameters
begin functions
    1 thr() 1+A*(1+tanh(-(time()-tp)/sig))/2
    2 z() exp(-((time()-tz)/wz)^2)
    3 r() if(Sobs<thr(),k,0)*z()
end functions
begin species
    1 S() 1.2
    2 Y() 0
    3 C() 30.0
end species
begin reactions
    1 0 2 r
    2 0 3 one
end reactions
begin groups
    1 Sobs 1
    2 Cobs 3
end groups
"""

# For each place a stochastic run records rows: ten molecules that die out
# (the rows after hold still), a production a breakpoint turns on at t = 20 (the
# rows before it hold still), and a decay whose rate reads the time (the
# continuous loop's rows).
EXTINCT = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 10
end species
begin reactions
    1 1 0 k
end reactions
begin groups
    1 A_tot 1
end groups
"""

SWITCHED_ON = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 0
end species
begin functions
    1 kon() if(time()>20,10,0)
end functions
begin reactions
    1 0 1 kon
end reactions
begin groups
    1 A_tot 1
end groups
"""

TIMED_DECAY = """begin parameters
    1 k 0.05
end parameters
begin species
    1 A() 100
end species
begin functions
    1 kt() k*time()
end functions
begin reactions
    1 1 0 kt
end reactions
begin groups
    1 A_tot 1
end groups
"""

HALF_AT = math.log(2.0) / 0.1  # where the decay's A_tot = 50
TENTH_AT = math.log(10.0) / 0.1  # where it is 10


@pytest.fixture
def nets(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name, text in {
        "blow": BLOW,
        "decay": DECAY,
        "grow": GROW,
        "linear": LINEAR,
        "cycle": CYCLE,
        "timed_decay": TIMED_DECAY,
    }.items():
        path = tmp_path / f"{name}.net"
        path.write_text(text)
        out[name] = str(path)
    return out


def _sim(net: str, method: str = "ode", *conditions: str, **kw) -> bngsim.Simulator:
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method=method, **kw)
    for c in conditions:
        sim.add_stop_condition(c)
    return sim


def _load_first(net: str, method: str, *conditions: str) -> None:
    """Load ``net``'s compiled library before a run under a wall-clock limit.

    A stochastic run's time limit also covers the first load of the model's
    compiled library, and macOS checks each new library on that load, one at a
    time across the machine. In a parallel suite with a cold cache, that wait
    has taken seconds (see test_stalled_state_switch_surface.py). So a short run
    of a model of its own, built from the same file, loads the library before
    the clock starts. The run under test is made as before."""
    _sim(net, method, *conditions).run(t_span=(0.0, 1e-3), n_points=2, seed=1, timeout=60.0)


def _stop(sim: bngsim.Simulator, **kw) -> StopConditionMet:
    with pytest.raises(StopConditionMet) as met:
        sim.run(**kw)
    return met.value


# ── The issue's model ────────────────────────────────────────────────────────


def test_a_blow_up_past_the_condition_stops_at_the_crossing(nets):
    """A = 1/(1 - t) is 10 at t = 0.9 and infinite at t = 1: the run ends at 0.9."""
    met = _stop(_sim(nets["blow"], "ode", "Atot > 10"), t_span=(0, 2), n_points=201)
    r = met.result
    assert r.stop_condition == "Atot > 10"
    assert r.time[-1] == pytest.approx(0.9, abs=1e-5)
    assert r.observables["Atot"][-1] > 10.0
    assert r.observables["Atot"][-1] == pytest.approx(10.0, rel=1e-5)
    # The samples before it are the grid's, to 0.89.
    np.testing.assert_array_equal(r.time[:-1], np.linspace(0, 2, 201)[:90])


@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_condition_with_no_crossing_ends_at_the_first_sample_past_it(nets, monkeypatch, warm):
    """A conjunction is not one the run can find the crossing of: it is asked at
    the samples, and A = 9.5 at t = 0.8947 ends the run at the sample t = 0.90,
    on the warm path and the cold one."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    met = _stop(_sim(nets["blow"], "ode", "Atot > 9.5 and t > 0"), t_span=(0, 2), n_points=201)
    assert met.result.time[-1] == pytest.approx(0.90, abs=1e-12)
    assert len(met.result.time) == 91


def test_a_crossing_at_a_time_ends_there_before_the_blow_up(nets):
    """t > 0.55 changes sign at 0.55 exactly, where the run lands on it and it
    does not hold yet: the run ends a few roundings past it."""
    met = _stop(_sim(nets["blow"], "ode", "t > 0.55"), t_span=(0, 2), n_points=21)
    assert 0.55 < met.result.time[-1] < 0.55 + 1e-12


# ── Where it ends ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("warm", ["1", "0"])
@pytest.mark.parametrize("n_points", [8, 21])
@pytest.mark.parametrize(
    "condition, strict",
    [("A_tot > 5", True), ("A_tot >= 5", False), ("5 < A_tot", True), ("A_tot - 5", True)],
)
def test_a_crossing_the_run_lands_on_exactly_is_still_met(
    nets, monkeypatch, condition, strict, n_points, warm
):
    """A = t exactly, so A - 5 is 0 at a root CVODE lands on, where a strict
    condition does not hold yet and no further root follows: the run ends just
    past it, a non-strict one there. It was the first sample past, 5.71 or 5.5.

    With 21 points the root is on the output at 5.0, where CVODE asked for the
    same output again returns the same root: the warm path went round that for
    ever, and the cold one skipped the root and ended at 5.5. Control. With 21
    points ``A_tot >= 5`` holds at that output, and main ended there."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    met = _stop(_sim(nets["linear"], "ode", condition), t_span=(0, 10), n_points=n_points)
    t_stop = met.result.time[-1]
    assert 5.0 <= t_stop < 5.0 + 1e-9
    a = met.result.observables["A_tot"][-1]
    assert a > 5.0 if strict else a >= 5.0


@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_crossing_on_an_output_is_taken_past_it_in_the_next_row_s_interval(
    nets, monkeypatch, warm
):
    """A - 5 is 0 at the output 5.0, where ``A_tot > 5`` does not hold yet. The
    row at 5.0 is recorded with A = 5, and the crossing belongs to the next
    row's interval: the run ends just past 5, where the condition holds. It
    ended at the next sample, 10, on main; and an earlier form of the fix
    recorded the row at 5.0 with A = 5 + 1.2e-13, the state asked past it."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    sim = _sim(nets["linear"], "ode", "A_tot > 5")
    met = _stop(sim, t_span=(0, 10), sample_times=[5.0, 10.0])
    time = met.result.time
    a = met.result.observables["A_tot"]
    assert len(time) == 2
    assert time[0] == 5.0 and a[0] == 5.0
    assert 5.0 < time[1] < 5.0 + 1e-9 and a[1] > 5.0
    assert sim.current_time == time[1]


@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_root_on_the_last_output_ends_the_run_there(nets, monkeypatch, warm):
    """A strict condition whose root is the span's last output is not met in
    the span: the run is the one without it, and it ends (the warm path went
    round the root for ever). Control. Main ran it whole."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    plain = _sim(nets["linear"]).run(t_span=(0, 5), n_points=11)
    got = _sim(nets["linear"], "ode", "A_tot > 5").run(t_span=(0, 5), n_points=11)
    assert got.stop_condition is None
    np.testing.assert_array_equal(got.time, plain.time)
    np.testing.assert_array_equal(got.species, plain.species)


@pytest.mark.parametrize("condition", ["A_tot > 5", "time > 5"])
@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_crossing_on_the_last_sample_of_a_longer_span_is_not_a_stop(
    nets, monkeypatch, warm, condition
):
    """Control. The condition starts to hold at t = 5, the last of the sample
    times, and the span goes on to 10: no reported row holds it, and the run
    is the one without it, clock at 10. An earlier form of the fix ended the
    run on a row at 5.000000000000018 the caller never asked for."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    kw = dict(t_span=(0, 10), sample_times=[1.0, 5.0])
    plain_sim = _sim(nets["linear"])
    plain = plain_sim.run(**kw)
    sim = _sim(nets["linear"], "ode", condition)
    got = sim.run(**kw)
    assert got.stop_condition is None
    np.testing.assert_array_equal(got.time, plain.time)
    np.testing.assert_array_equal(got.species, plain.species)
    assert sim.current_time == plain_sim.current_time == 10.0


# An event whose trigger is the condition's threshold, and which undoes the
# crossing: A rises at rate 1 and is reset to 0 as it passes 5, or falls and is
# refilled to 20 as it passes 5.
_RESET = """
model m
  species A, B; compartment c; c = 1; A in c; B in c;
  A = 0; B = 0; k = 1;
  J0: -> A; k;
  E1: at (A > 5): A = 0;
end
"""
_REFILL = """
model m
  species A, B; compartment c; c = 1; A in c; B in c;
  A = 10; B = 0; k = 0.2;
  J0: A -> B; k*A;
  E1: at (A < 5): A = 20;
end
"""


@pytest.mark.parametrize("n_points", [8, 11, 21])
@pytest.mark.parametrize(
    "model, condition",
    [("reset", "A > 5"), ("reset", "A >= 5"), ("refill", "A < 5"), ("refill", "A <= 5")],
)
def test_a_crossing_an_event_undoes_is_not_a_stop(model, condition, n_points):
    """Control. The condition starts to hold where the event fires, and the
    event puts it back: no row holds it, and the run is the one without it, as
    on main. An earlier form of the fix took the crossing for the stop and then
    found no row holding it: "This is a bug in bngsim". The event fires where
    CVODE finds its trigger after the stop root's return, which can move it
    within the root tolerance, so the refill's values agree to rounding."""
    pytest.importorskip("antimony")
    text = _RESET if model == "reset" else _REFILL

    def sim_of(*conditions):
        sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ode")
        for c in conditions:
            sim.add_stop_condition(c)
        return sim

    plain = sim_of().run(t_span=(0, 10), n_points=n_points)
    sim = sim_of(condition)
    got = sim.run(t_span=(0, 10), n_points=n_points)
    assert got.stop_condition is None
    np.testing.assert_array_equal(got.time, plain.time)
    np.testing.assert_allclose(got.species, plain.species, rtol=1e-12, atol=1e-12)
    assert sim.current_time == 10.0


@pytest.mark.parametrize("n_points, t_stop", [(8, 40 / 7), (11, 5.0)])
def test_a_stop_where_an_event_fires_is_asked_at_the_next_row(n_points, t_stop):
    """``A > 5`` starts to hold where the event sets B = 7. The row a stop
    there would end on holds the state after the event, which the condition
    was not asked of, so the stop is not taken there: the condition is asked at
    the next row recorded, which holds it with B = 7, as main's did. The model
    is left at that row (main left it at 10)."""
    pytest.importorskip("antimony")
    text = """
model m
  species A, B; compartment c; c = 1; A in c; B in c;
  A = 0; B = 0; k = 1;
  J0: -> A; k;
  E1: at (A > 5): B = 7;
end
"""
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ode")
    sim.add_stop_condition("A > 5")
    met = _stop(sim, t_span=(0, 10), n_points=n_points)
    assert met.result.time[-1] == pytest.approx(t_stop, abs=1e-12)
    assert met.result.species[-1][1] == 7.0
    assert met.result.species[-1][0] > 5.0
    assert sim.current_time == met.result.time[-1]


@pytest.mark.parametrize("trigger", ["time > 1", "A < 90"])
def test_a_trigger_already_true_at_the_crossing_does_not_hold_the_stop_back(trigger):
    """The event fired near t = 1 and its trigger stays true: none rises at
    the crossing of ``A < 50``, so the row there holds the condition and the
    run ends at the crossing, 6.93, with B = 7. Main ended at the sample
    after it, 7."""
    pytest.importorskip("antimony")
    text = f"""
model m
  species A, B; compartment c; c = 1; A in c; B in c;
  A = 100; B = 0; k = 0.1;
  J0: A -> ; k*A;
  E1: at ({trigger}): B = 7;
end
"""
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ode")
    sim.add_stop_condition("A < 50")
    met = _stop(sim, t_span=(0, 100), n_points=101)
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)
    assert met.result.species[-1][1] == 7.0
    assert sim.current_time == met.result.time[-1]


# A <-> B conserves A + B = 10: compared with 10, the total is met or not by
# rounding. D and E decay, so the solver keeps stepping.
_CONSERVED = """begin parameters
    1 kf 1.0
    2 kr 0.5
end parameters
begin species
    1 A() 10
    2 B() 0
    3 D() 3
    4 E() 3
end species
begin reactions
    1 1 2 kf
    2 2 1 kr
    3 3 0 kf
    4 4 0 kf
end reactions
begin groups
    1 Atot 1
    2 Btot 2
    3 Tot 1,2
end groups
"""


@pytest.mark.parametrize(
    "condition, t_end, n_points",
    [("Tot < 10", 2000, 11), ("Tot > 10", 20, 41), ("A__ + B__ < 10", 2000, 11)],
)
def test_a_total_compared_with_its_own_value_does_not_fail_the_run(
    tmp_path, condition, t_end, n_points
):
    """The total sits at 10 to rounding, so ``Tot - 10`` is 0 at and near
    roots CVODE finds: an earlier form of the fix failed the run there with
    CV_ILL_INPUT ("root found at and very near t"). Whether the condition is
    met is rounding, here as on main (which stopped ``Tot > 10`` at t = 0.5);
    where it stops, it holds at the row it stops on and the model is left
    there. Control. Main ran ``Tot < 10`` and ``A__ + B__ < 10`` whole."""
    net = tmp_path / "conserved.net"
    net.write_text(_CONSERVED)
    sim = _sim(str(net), "ode", condition)
    try:
        result = sim.run(t_span=(0, t_end), n_points=n_points)
    except StopConditionMet as met:
        result = met.result
        assert result.stop_condition == condition
        obs = result.observables
        tot = (
            obs["Tot"][-1] if "Tot" in condition else result.species[-1][0] + result.species[-1][1]
        )
        assert tot < 10 if "<" in condition else tot > 10
        assert sim.current_time == result.time[-1]
    else:
        assert sim.current_time == t_end


def test_a_long_span_met_early_costs_the_short_run(nets):
    """A Lotka-Volterra cycle over (0, 1e4) met at t = 5 takes the steps a run to
    5 takes, not the 1e4 of cycles after it."""
    short = _sim(nets["cycle"]).run(t_span=(0, 5), n_points=6)
    met = _stop(
        _sim(nets["cycle"], "ode", "t > 5"), t_span=(0, 1e4), n_points=101, max_steps=10**7
    )
    assert 5.0 < met.result.time[-1] < 5.0 + 1e-9
    steps = met.result.solver_stats["n_steps"]
    assert steps <= short.solver_stats["n_steps"] + 2


def test_the_model_and_the_clock_are_left_at_the_stop(nets):
    sim = _sim(nets["decay"], "ode", "A_tot < 50")
    met = _stop(sim, t_span=(0, 100), n_points=101)
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)
    assert sim.current_time == met.result.time[-1]
    assert sim.model.get_state()[0] == met.result.species[-1, 0]
    sim.clear_stop_conditions()
    after = sim.run_until(20.0, n_points=3)
    assert after.time[0] == met.result.time[-1]
    assert after.species[0, 0] == met.result.species[-1, 0]


@pytest.mark.parametrize(
    "net, method, warm, kw",
    [
        ("decay", "ode", "1", {}),
        ("decay", "ode", "0", {}),
        ("decay", "ssa", "1", {"seed": 3}),
        ("decay", "psa", "1", {"seed": 3}),
        ("timed_decay", "ssa", "1", {"seed": 3}),
        ("timed_decay", "psa", "1", {"seed": 3}),
    ],
)
def test_a_condition_held_at_the_start_takes_no_step(nets, monkeypatch, net, method, warm, kw):
    """A_tot < 1000 holds at t = 0: the run ends there, its one row the start,
    and the model and the clock stay where they were. The whole span was run,
    and the clock left at 100. A rate that reads the time puts a stochastic run
    on its continuous loop, which ends there too."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    extra = {"poplevel": 10} if method == "psa" else {}
    sim = _sim(nets[net], method, "A_tot < 1000", **extra)
    start = sim.model.get_state().copy()
    met = _stop(sim, t_span=(0, 100), n_points=101, **kw)
    assert list(met.result.time) == [0.0]
    assert sim.current_time == 0.0
    np.testing.assert_array_equal(sim.model.get_state(), start)


@pytest.mark.parametrize("warm", ["1", "0"])
@pytest.mark.parametrize("net, condition", [("linear", "A_tot > 0"), ("decay", "A_tot < 100")])
def test_a_strict_condition_on_its_threshold_at_the_start_ends_just_after_it(
    nets, monkeypatch, warm, net, condition
):
    """A_tot starts on the threshold, where the strict condition does not hold,
    and leaves it at once: the run ends at the crossing, within the root
    tolerance of the start, and the condition holds at the row it ends on. Main
    ended it at the first sample, t = 1."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    sim = _sim(nets[net], "ode", condition)
    met = _stop(sim, t_span=(0, 10), n_points=11)
    assert met.result.time[0] == 0.0
    assert len(met.result.time) == 2
    assert 0.0 < met.result.time[-1] < 1e-12
    a = met.result.species[-1, 0]
    assert a > 0.0 if net == "linear" else a < 100.0
    assert sim.current_time == met.result.time[-1]


@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_rule_the_model_holds_is_read_at_the_stop(monkeypatch, warm):
    """p := time, read at the crossing the run ends at, 6.93: it was read at
    the span's end, 100."""
    pytest.importorskip("antimony")
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    model = bngsim.Model.from_antimony_string("model m\n A' = -0.1*A\n A = 100\n p := time\nend\n")
    sim = bngsim.Simulator(model, method="ode")
    sim.add_stop_condition("A < 50")
    met = _stop(sim, t_span=(0, 100), n_points=101)
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)
    assert sim.model.get_param("p") == met.result.time[-1]


def test_the_first_row_any_condition_holds_at_ends_the_run(nets):
    """Row by row: A_tot < 50 is added second and holds first, so it ends the run.
    It used to be the first one added that held anywhere, A_tot < 10 at t = 24."""
    met = _stop(_sim(nets["decay"], "ode", "A_tot < 10", "A_tot < 50"), t_span=(0, 100))
    assert met.condition == "A_tot < 50"
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)


def test_where_two_hold_at_one_row_the_first_added_names_it(nets):
    """Control. Both hold first at t = 24."""
    met = _stop(
        _sim(nets["decay"], "ode", "A_tot < 10 and t > 0", "A_tot < 9.5 or A_tot < 10"),
        t_span=(0, 100),
        n_points=101,
    )
    assert met.condition == "A_tot < 10 and t > 0"
    assert met.result.time[-1] == 24.0


def test_a_callable_is_asked_of_the_result_the_run_ends_with(nets):
    """A callable added first is called with the result an expression ended,
    met at its last row, which is the expression's too: the first added names it."""
    seen = []

    def low(r):
        seen.append(float(r.time[-1]))
        return True

    sim = _sim(nets["decay"], "ode")
    sim.add_stop_condition(low, label="callable")
    sim.add_stop_condition("A_tot < 50")
    met = _stop(sim, t_span=(0, 100), n_points=101)
    assert met.condition == "callable"
    assert seen == [met.result.time[-1]]
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)


def test_sample_times_end_at_the_crossing_between_two_of_them(nets):
    """The rows reported are 5, 10 and 30; A_tot = 50 at 6.93, between 5 and 10."""
    met = _stop(
        _sim(nets["decay"], "ode", "A_tot < 50"), t_span=(0, 30), sample_times=[5.0, 10.0, 30.0]
    )
    assert met.result.time[0] == 5.0
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)
    assert len(met.result.time) == 2


def test_a_row_sample_times_do_not_report_is_not_asked(nets):
    """Control. A_tot > 50 holds from t = 0, which the run starts at but does not
    report, to 6.93; it holds at the first row reported, t = 5, and there only."""
    met = _stop(
        _sim(nets["decay"], "ode", "A_tot > 50"), t_span=(0, 30), sample_times=[5.0, 10.0, 30.0]
    )
    np.testing.assert_array_equal(met.result.time, [5.0])


@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_crossing_before_the_first_sample_time_ends_the_run_there(nets, monkeypatch, warm):
    """A_tot passes 90 at t = 1.05, before the first sample time, 5: the run
    ends at the sample, the first row it reports, and the model is left there.
    The whole span was run."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    sim = _sim(nets["decay"], "ode", "A_tot < 90")
    met = _stop(sim, t_span=(0, 10), sample_times=[5, 10])
    assert list(met.result.time) == [5.0]
    assert sim.current_time == 5.0
    assert sim.model.get_state()[0] == met.result.species[-1, 0]


@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_crossing_past_the_last_sample_time_is_not_a_stop(nets, monkeypatch, warm):
    """Control. A_tot passes 30 at t = 12.04, after the last sample time, 10,
    and before the span's end, 20: the result reports no row it holds at, and
    the run goes on to 20, where the model is left."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    sim = _sim(nets["decay"], "ode", "A_tot < 30")
    r = sim.run(t_span=(0, 20), sample_times=[0, 5, 10])
    assert list(r.time) == [0.0, 5.0, 10.0]
    assert sim.current_time == 20.0
    assert sim.model.get_state()[0] == pytest.approx(100 * math.exp(-2), rel=1e-5)


@pytest.mark.parametrize("warm", ["0", "1"])
def test_a_later_leg_ends_at_its_crossing(nets, monkeypatch, warm):
    """The second leg of run_until, on the warm path and the cold one."""
    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    sim = _sim(nets["decay"])
    sim.run_until(5.0, n_points=6)
    sim.add_stop_condition("A_tot < 10")
    with pytest.raises(StopConditionMet) as met:
        sim.run_until(100.0, n_points=96)
    assert met.value.result.time[0] == 5.0
    assert met.value.result.time[-1] == pytest.approx(TENTH_AT, rel=1e-6)
    assert sim.current_time == met.value.result.time[-1]


@pytest.mark.parametrize("condition, at", [("A_tot < 50", HALF_AT), ("t > 1000000000005.5", 6.0)])
def test_a_start_far_from_zero_ends_at_its_crossing(nets, condition, at):
    """From t = 1e12 the run keeps its own clock; the crossing is reported on the
    caller's, 1e12 + 6.93, and the clock is left there. A condition on the time
    is asked at the samples alone, and ends the run at the one past it, 6: on
    the caller's clock the time moves in steps of 1.2e-4 there, which the root
    search, on the run's, took for flat, and the run failed (CV_ILL_INPUT).
    Control. Main ended the time condition at the same sample."""
    t0 = 1e12
    sim = _sim(nets["decay"], "ode", condition)
    met = _stop(sim, t_span=(t0, t0 + 100), n_points=101)
    assert met.result.time[-1] - t0 == pytest.approx(at, abs=1e-3)
    assert sim.current_time == met.result.time[-1]


@pytest.mark.parametrize("t0", [1e9, 1e12])
@pytest.mark.parametrize("condition, rows", [("A_tot > 5", 7), ("A_tot > 0", 2)])
def test_a_root_that_rounds_onto_the_row_before_it_is_asked_at_the_next_row(
    nets, t0, condition, rows
):
    """Far from zero the run keeps its own clock, and a root lies past the row
    before it by about its root tolerance: moved back to the caller's clock, it
    rounds onto that row's time. A_tot = t crosses 5 on the sample at +5, and 0
    just past the start; each returned a second row with the time of the one
    before it (+5 twice; the start twice, with the clock left there). Such a
    root is not the stop, and the condition is asked at the next sample, +6 or
    +1, the row main stopped at. Through run_batch too."""
    kw = dict(t_span=(t0, t0 + 10), n_points=11)
    sim = _sim(nets["linear"], "ode", condition)
    met = _stop(sim, **kw)
    batch = _sim(nets["linear"], "ode", condition).run_batch(params=[{"k": 1.0}], **kw)[0]
    for r in (met.result, batch):
        assert len(r.time) == rows
        assert np.all(np.diff(r.time) > 0)
        assert r.time[-1] == t0 + (rows - 1)
        assert r.species[-1, 0] == pytest.approx(rows - 1, rel=1e-9)
    assert sim.current_time == met.result.time[-1]


def test_a_sensitivity_run_ends_at_the_crossing_with_its_sensitivity(nets):
    """dA/dk = -t A, -6.93 * 50 at the crossing."""
    met = _stop(
        _sim(nets["decay"], "ode", "A_tot < 50", sensitivity_params=["k"]),
        t_span=(0, 100),
        n_points=101,
    )
    assert met.result.time[-1] == pytest.approx(HALF_AT, rel=1e-6)
    assert met.result.sensitivities[-1].ravel()[0] == pytest.approx(-HALF_AT * 50.0, rel=1e-5)


# ── Stochastic runs ──────────────────────────────────────────────────────────


def test_an_ssa_run_past_its_condition_ends_where_it_holds(nets):
    """10 e^t passes 1e4 near t = 6.9; the run over (0, 30) used to go on to its
    timeout, ~10 e^30 firings away."""
    sim = _sim(nets["grow"], "ssa", "Atot > 1e4")
    _load_first(nets["grow"], "ssa", "Atot > 1e4")
    began = time.perf_counter()
    met = _stop(sim, t_span=(0, 30), n_points=301, seed=1, timeout=10)
    assert time.perf_counter() - began < 10
    obs = met.result.observables["Atot"]
    assert obs[-1] > 1e4 >= obs[-2]
    assert 5.0 < met.result.time[-1] < 9.0


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stochastic_run_ends_on_the_whole_runs_row_and_stays_there(nets, method):
    """The rows up to the stop are the whole run's, to the bit, and the model is
    left at the last one's state and time."""
    kw = {"poplevel": 10} if method == "psa" else {}
    run = dict(t_span=(0, 100), n_points=101, seed=7)
    full = _sim(nets["decay"], method, **kw).run(**run)
    sim = _sim(nets["decay"], method, "A_tot < 10", **kw)
    met = _stop(sim, **run)
    n = len(met.result.time)
    first = int(np.argmax(np.asarray(full.observables["A_tot"]) < 10))
    assert n == first + 1 < len(full.time)
    np.testing.assert_array_equal(met.result.species, full.species[:n])
    np.testing.assert_array_equal(met.result.time, full.time[:n])
    assert sim.current_time == met.result.time[-1]
    assert sim.model.get_state()[0] == met.result.species[-1, 0]


@pytest.mark.parametrize(
    "case, method, condition, at",
    [
        ("extinct", "ssa", "t > 50", 51.0),
        ("extinct", "psa", "t > 50", 51.0),
        ("switched_on", "ssa", "t > 5", 6.0),
        ("timed_decay", "ssa", "A_tot < 50", None),
        ("event", "ssa", "t > 5", 6.0),
    ],
)
def test_each_place_a_stochastic_run_records_a_row_asks_it(tmp_path, case, method, condition, at):
    """Rows held still after the last firing, held still before a breakpoint
    or an event, and read on the continuous loop: the run ends at the row met,
    and the model, and the clock its rules read, are left there. They were left
    at the span's end, 100, past firings the result does not show."""
    if case == "event":
        pytest.importorskip("antimony")
        model = bngsim.Model.from_antimony_string(
            "model m\n J0: A -> ; k*A\n k = 1\n A = 0\n E1: at (time > 20): A = 10\nend\n"
        )
    else:
        text = {"extinct": EXTINCT, "switched_on": SWITCHED_ON, "timed_decay": TIMED_DECAY}[case]
        path = tmp_path / f"{case}.net"
        path.write_text(text)
        model = bngsim.Model.from_net(str(path))
    sim = bngsim.Simulator(model, method=method, **({"poplevel": 10} if method == "psa" else {}))
    sim.add_stop_condition(condition)
    met = _stop(sim, t_span=(0, 100), n_points=101, seed=3)
    r = met.result
    if at is not None:
        assert r.time[-1] == at
    else:
        assert r.observables["A_tot"][-1] < 50 <= r.observables["A_tot"][-2]
    np.testing.assert_array_equal(sim.model.get_state(), r.species[-1])
    assert sim.model._core.current_time == r.time[-1]


def test_a_stopped_psa_run_banks_its_integrals_to_the_stop(tmp_path):
    """A PSA run on the continuous loop (a rate that reads the time) stopped at
    a row reports the event integrals of the run up to that row: those of a
    plain run over the same rows with the same seed. They took in the run to
    the span's end, 100."""
    path = tmp_path / "timed_decay.net"
    path.write_text(TIMED_DECAY)

    def psa():
        return bngsim.Simulator(bngsim.Model.from_net(str(path)), method="psa", poplevel=10)

    sim = psa()
    sim.add_stop_condition("A_tot < 50")
    r = _stop(sim, t_span=(0, 100), n_points=101, seed=3).result
    plain = psa().run(t_span=(0, r.time[-1]), n_points=len(r.time), seed=3)
    np.testing.assert_array_equal(r.species, plain.species)
    for key in ("exact_event_integral", "scaled_event_integral", "qexc_integral", "time"):
        assert r.psa_diagnostics[key] == pytest.approx(plain.psa_diagnostics[key], rel=1e-12)


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("condition, at", [("t > 7", 8.0), ("p < 1", 0.0)])
def test_a_rate_rule_target_is_read_at_the_stop(method, condition, at):
    """A species a rate rule moves (``p' = 1``, so p = t) on a stochastic run's
    continuous loop is left at the row the run stopped at, 8, or the start
    where the condition holds there: it was left at the span's end, 100."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        "model m\n J0: A -> ; k*A\n k = 0.1\n A = 100\n p' = 1\n p = 0\nend\n"
    )
    sim = bngsim.Simulator(model, method=method, **({"poplevel": 10} if method == "psa" else {}))
    sim.add_stop_condition(condition)
    r = _stop(sim, t_span=(0, 100), n_points=101, seed=3).result
    assert r.time[-1] == at
    assert sim.model.get_concentration("p") == pytest.approx(at, rel=1e-12, abs=0.0)
    np.testing.assert_array_equal(sim.model.get_state(), r.species[-1])


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stochastic_run_far_from_zero_reads_the_time_its_rows_report(nets, method):
    """A run from 1e12 counts its clock from there; a condition on the time is
    asked of the time the row reports, 1e12 + 51, and the model's clock is left
    there. It was left at the span's end, 1e12 + 100."""
    extra = {"poplevel": 10} if method == "psa" else {}
    sim = _sim(nets["decay"], method, "t > 1000000000050.5", **extra)
    r = _stop(sim, t_span=(1e12, 1e12 + 100), n_points=101, seed=3).result
    assert r.time[-1] == 1e12 + 51
    assert sim.model._core.current_time == r.time[-1]
    np.testing.assert_array_equal(sim.model.get_state(), r.species[-1])


def test_replicates_and_batch_rows_end_where_they_hold(nets):
    run = dict(t_span=(0, 30), n_points=301, timeout=10)
    _load_first(nets["grow"], "ssa", "Atot > 1e4")
    reps = _sim(nets["grow"], "ssa", "Atot > 1e4").run_replicates(3, seed=1, **run)
    assert all(r.stop_condition == "Atot > 1e4" and r.time[-1] < 10 for r in reps)
    reps = _sim(nets["grow"], "ssa", "Atot > 1e4").run_replicates(
        3, seed=1, num_processors=2, **run
    )
    assert all(r.stop_condition == "Atot > 1e4" and r.time[-1] < 10 for r in reps)
    rows = _sim(nets["grow"], "ssa", "Atot > 1e4").run_batch(params=[{"k": 1.0}], seed=1, **run)
    assert rows[0].stop_condition == "Atot > 1e4" and rows[0].time[-1] < 10
    rows = _sim(nets["blow"], "ode", "Atot > 10").run_batch(
        params=[{"k": 1.0}, {"k": 0.25}], t_span=(0, 2), n_points=201
    )
    assert rows[0].time[-1] == pytest.approx(0.9, abs=1e-5)
    # k = 0.25: A = 1/(1 - t/4) is 2 at t = 2, short of 10.
    assert rows[1].stop_condition is None and rows[1].time[-1] == 2.0


def test_a_parameter_scan_point_ends_at_its_crossing(nets):
    rows = _sim(nets["blow"], "ode", "Atot > 10").parameter_scan(
        "k", [1.0, 2.0], t_span=(0, 2), n_points=201
    )
    assert rows[0].time[-1] == pytest.approx(0.9, abs=1e-5)
    # k = 2: A = 1/(1 - 2t) is 10 at t = 0.45.
    assert rows[1].time[-1] == pytest.approx(0.45, abs=1e-5)


# ── A condition never met: the run it was, to the bit ────────────────────────


def _same(a, b) -> bool:
    return (
        np.array_equal(a.time, b.time)
        and np.array_equal(a.species, b.species)
        and np.array_equal(np.asarray(a.observables), np.asarray(b.observables))
    )


@pytest.mark.parametrize(
    "method, kw, run",
    [
        ("ode", {}, {}),
        ("ode", {"sensitivity_params": ["k"]}, {}),
        ("ode", {}, {"t_span": (1e12, 1e12 + 100)}),
        ("ode", {}, {"sample_times": [5.0, 10.0, 30.0]}),
        ("ssa", {}, {"seed": 3}),
        ("psa", {"poplevel": 10}, {"seed": 3}),
    ],
)
@pytest.mark.parametrize("condition", ["A_tot < -1", "A_tot > 1e9 and t > 0"])
def test_a_condition_never_met_gives_the_run_without_it(nets, method, kw, run, condition):
    """Control. Asked at every row and at no crossing, the run is the one it was."""
    run = {"t_span": (0, 100), "n_points": 101, **run}
    if "sample_times" in run:
        run["t_span"] = (0, 30)
        del run["n_points"]
    want = _sim(nets["decay"], method, **kw).run(**run)
    got = _sim(nets["decay"], method, condition, **kw).run(**run)
    assert got.stop_condition is None
    assert _same(got, want)
    if "sensitivity_params" in kw:
        np.testing.assert_array_equal(got.sensitivities, want.sensitivities)


def test_a_crossing_where_the_condition_does_not_hold_changes_nothing(nets):
    """Control. A_tot > 50 holds from the start, which sample_times does not
    report, and stops holding at 6.93: a root the run asks at, and goes on from."""
    run = {"t_span": (0, 30), "sample_times": [10.0, 20.0, 30.0]}
    want = _sim(nets["decay"]).run(**run)
    got = _sim(nets["decay"], "ode", "A_tot > 50").run(**run)
    assert got.stop_condition is None
    assert _same(got, want)


# ── What the engine asks and what the result says ────────────────────────────


def test_a_row_a_re_take_records_again_is_not_asked_before_it(tmp_path):
    """Control. A row read off a step that crossed a state switch before the
    output is recorded again once the run finds the crossing: Y reads 9e-134
    there first, and 0.0063 after. A condition that holds only on the first
    reading stopped the run on it. Such a run asks its conditions after the
    run, as main did, and gives the run without them."""
    t_close = 30.05 + 0.001 * math.atanh(0.2)
    path = tmp_path / "pulse.net"
    path.write_text(CLOSING_PULSE.format(tz=t_close + 0.0015))
    kw = {"sample_times": [30.0, t_close - 0.001, 31.0], "rtol": 1e-6, "atol": 1e-8}
    plain = bngsim.Simulator(bngsim.Model.from_net(str(path))).run(**kw)
    assert plain.species[1, 1] == pytest.approx(0.00634, rel=1e-2)
    sim = bngsim.Simulator(bngsim.Model.from_net(str(path)))
    sim.add_stop_condition("Y__ < 0.001 and time > 30.04")
    got = sim.run(**kw)
    assert got.stop_condition is None
    np.testing.assert_array_equal(got.species, plain.species)


@pytest.mark.filterwarnings("ignore:divide by zero encountered in stop condition")
@pytest.mark.parametrize("method", ["ode", "ssa", "psa"])
@pytest.mark.parametrize(
    "condition, calls",
    [
        # Decided by the engine: Python is asked only where it may hold.
        ("A_tot < 10", 1),
        ("10 > A_tot", 1),
        ("A_tot <= 10", 1),
        ("-(A_tot - 10) > 0", 1),
        ("10 - A_tot", 1),
        ("A_tot / 2 < 2**53 + 1 - 2**53 + 4", 1),
        # inf >= inf holds, and its g is inf - inf, NaN: Python decides it.
        ("A_tot / 0 >= A_tot / 0", 1),
        # Not decided by it: a conjunction and a power of a column are asked
        # of Python at every row.
        ("A_tot < 10 and t > 0", None),
        ("A_tot**2 < 100", None),
    ],
)
def test_a_condition_the_engine_can_decide_is_not_asked_of_python_at_each_row(
    nets, monkeypatch, method, condition, calls
):
    """A comparison the engine can compute as numpy does is decided there at a
    row it does not hold at, and Python is asked only at the rows it may: the
    run, and where it ends, are the ones every row asked gives."""
    from bngsim import _stop_in_run

    asked: list[int] = []
    call = _stop_in_run.InRunStops.__call__

    def counted(self, row, *a):
        asked.append(row)
        return call(self, row, *a)

    extra = {"poplevel": 10} if method == "psa" else {}
    kw = {} if method == "ode" else {"seed": 3}
    run = dict(t_span=(0, 100), n_points=101, **kw)
    with monkeypatch.context() as m:
        # Python asked at every row.
        m.setattr(_stop_in_run, "screen_program", lambda *a: None)
        reference = _stop(_sim(nets["decay"], method, condition, **extra), **run)
    monkeypatch.setattr(_stop_in_run.InRunStops, "__call__", counted)
    sim = _sim(nets["decay"], method, condition, **extra)
    met = _stop(sim, **run)
    np.testing.assert_array_equal(met.result.species, reference.result.species)
    np.testing.assert_array_equal(met.result.time, reference.result.time)
    # The run ended where the condition held, not at the end of its span
    # with the result cut after it.
    assert sim.current_time == met.result.time[-1] < 100
    n = len(met.result.time)
    if calls is None:
        assert len(asked) >= n
    else:
        # The row it holds at, and on the ODE run the root before it.
        assert 1 <= len(asked) <= calls + (method == "ode")


@pytest.mark.parametrize("method", ["ode", "ssa"])
def test_a_condition_the_engine_cannot_decide_is_asked_beside_one_it_can(nets, method):
    """A_tot < -1, which the engine decides, never holds; the conjunction
    beside it, which it cannot, holds from A_tot < 10, and ends the run there.
    The run went on to its end."""
    kw = {} if method == "ode" else {"seed": 3}
    sim = _sim(nets["decay"], method, "A_tot < -1", "A_tot < 10 and t > 0")
    met = _stop(sim, t_span=(0, 100), n_points=101, **kw)
    assert met.condition == "A_tot < 10 and t > 0"
    assert met.result.observables["A_tot"][-1] < 10 <= met.result.observables["A_tot"][-2]
    assert sim.current_time == met.result.time[-1]


@pytest.mark.parametrize("entry", ["run", "run_batch", "run_replicates"])
def test_a_stop_the_result_does_not_hold_is_a_bug_said_aloud(nets, monkeypatch, entry):
    """The engine ends a run where the check it is given says so; the result is
    then asked again. Were the two to differ, the run would end with no
    condition met: that is refused, not returned as a run that ended early."""
    from bngsim import _stop_in_run

    monkeypatch.setattr(_stop_in_run.InRunStops, "__call__", lambda self, row, *a: row == 3)
    run = dict(t_span=(0, 100), n_points=101)
    # A conjunction, which the engine asks Python of at every row.
    condition = "A_tot < 10 and t > 0"
    with pytest.raises(bngsim.BngsimError, match="none holds at any sample its result reports"):
        if entry == "run":
            _sim(nets["decay"], "ode", condition).run(**run)
        elif entry == "run_batch":
            params = [{"k": 0.1}, {"k": 0.2}]
            _sim(nets["decay"], "ode", condition).run_batch(params=params, **run)
        else:
            _sim(nets["decay"], "ssa", condition).run_replicates(2, seed=3, **run)


@pytest.mark.parametrize("method", ["ode", "ssa"])
def test_an_interrupt_in_the_check_reaches_the_caller(nets, monkeypatch, method):
    from bngsim import _stop_in_run

    def interrupt(self, row, *a):
        if row == 3:
            raise KeyboardInterrupt
        return False

    monkeypatch.setattr(_stop_in_run.InRunStops, "__call__", interrupt)
    sim = _sim(nets["decay"], method, "A_tot < 10 and t > 0")
    before = sim.model.get_state().copy()
    with pytest.raises(KeyboardInterrupt):
        sim.run(t_span=(0, 100), n_points=101, seed=1)
    assert sim.current_time == 0.0
    np.testing.assert_array_equal(sim.model.get_state(), before)


@pytest.mark.parametrize("side", [2.0, 0.5, -0.0001, float("nan")])
def test_a_stop_root_s_side_is_one_of_three(side):
    """A stop root's side says which way an exact 0 reads, +1, -1 or 0; any
    other value is refused when the roots are set, not read as a scale."""
    from bngsim._bngsim_core import SolverOptions

    with pytest.raises(ValueError, match="side is"):
        SolverOptions().set_stop_roots([([(0, 0, 1.0)], side, 1.0)])
    SolverOptions().set_stop_roots([([(0, 0, 1.0)], s, 1.0) for s in (1.0, -1.0, 0.0)])


@pytest.mark.parametrize("holds", [0.0, 2.0, float("nan")])
def test_a_stop_condition_holds_on_one_side_of_its_root(holds):
    """The sign of a root function the condition holds at is +1 or -1 (issue #2489)."""
    from bngsim._bngsim_core import SolverOptions

    with pytest.raises(ValueError, match="holds on the side"):
        SolverOptions().set_stop_roots([([(0, 0, 1.0)], 1.0, holds)])


@pytest.mark.parametrize("side", [0.0, -1.0, 1.0])
@pytest.mark.parametrize("warm", ["1", "0"])
def test_a_root_on_an_output_the_check_declines_lets_the_run_go_on(nets, monkeypatch, warm, side):
    """Through the engine's own options: g = A - 5 with A = t is 0 at the
    output 5.0, and the check says no at every row and root. Read as 0 there
    (side 0, which Python never sends), CVODE asked for the same output again
    returns the same root, and the warm path went round it for ever; it takes
    the output's row and goes on. Read on a side, the root is where g changes
    sign, at 5.0 or just past it, and the run goes on from it."""
    from bngsim._bngsim_core import CvodeSimulator, SolverOptions, TimeSpec
    from bngsim._stop_in_run import _CONST, _SPECIES, _SUB

    if warm == "0":
        monkeypatch.setenv("BNGSIM_NO_WARM_CVODE", "1")
    else:
        monkeypatch.delenv("BNGSIM_NO_WARM_CVODE", raising=False)
    asked = []

    def check(row, t, x, obs, at_root):
        asked.append((row, t, at_root))
        return False

    opts = SolverOptions()
    opts.set_stop_check(check, [0], [])
    opts.set_stop_roots([([(_SPECIES, 0, 0.0), (_CONST, 0, 5.0), (_SUB, 0, 0.0)], side, 1.0)])
    times = TimeSpec()
    times.t_start, times.t_end, times.n_points = 0.0, 10.0, 21
    model = bngsim.Model.from_net(nets["linear"])
    result = CvodeSimulator(model._core).run(times, opts)
    assert len(result.time) == 21
    roots = [(row, t) for row, t, at_root in asked if at_root]
    assert len(roots) == 1
    assert 5.0 <= roots[0][1] < 5.0 + 1e-9
