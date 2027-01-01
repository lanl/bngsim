"""A held run counts the solver's time from its start (issue #1929).

CVODE takes a stiff run's first steps far shorter than the doubles near its start
are apart: 1e-17 from ``t = 42``, where they are 7e-15 apart. Such a step moved
the state and not the clock, and the run warned ``RoundoffStepWarning`` though it
was right at its rows: 7 of 578 BioNetGen networks at their own settings did, and
so did a decay at ``k = 1e9`` from ``t = 1e6``. Counted from the start, every step
moves the clock.

A rate that reads a time too coarse for it is wrong however the solver counts, so
such a run keeps its own time, and its warning.

The oracles are closed forms.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder

STARTS = [-5e5, 42.0, 1e6]
OFFS = np.array([0.0, 1e-9, 3e-9, 1.0, 2.0])


def _decay(k: float, reads_time: bool) -> bngsim.Model:
    b = ModelBuilder()
    b.add_parameter("k", k)
    a = b.add_species("A", 1.0)
    if reads_time:
        b.add_function("f", "k + 0*time()")
        b.add_reaction([a], [], "functional", "f")
    else:
        b.add_reaction([a], [], "elementary", "k")
    return bngsim.Model(_core=b.build())


def _driven(t0: float) -> bngsim.Model:
    """A' = 1 + sin(t - t0) - A, from 0."""
    b = ModelBuilder()
    b.add_parameter("k", 1.0)
    a = b.add_species("A", 0.0)
    b.add_function("f", f"1 + sin(time() - ({t0!r}))")
    b.add_reaction([], [a], "functional", "f")
    b.add_reaction([a], [], "elementary", "k")
    return bngsim.Model(_core=b.build())


def _driven_exact(x: np.ndarray) -> np.ndarray:
    return 1 - np.exp(-x) + (np.sin(x) - np.cos(x) + np.exp(-x)) / 2


def _run(sim, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sim.run(**kw)
    warned = any(issubclass(w.category, bngsim.RoundoffStepWarning) for w in caught)
    return r, warned


@pytest.mark.parametrize("reads_time", [False, True], ids=["clock-free", "reads-time"])
@pytest.mark.parametrize("columns", [(), ("k",)], ids=["plain", "columns"])
@pytest.mark.parametrize("t0", STARTS)
def test_a_stiff_start_moves_the_clock_at_every_step(t0, columns, reads_time):
    k = 1e9
    times = t0 + OFFS
    sim = bngsim.Simulator(_decay(k, reads_time), "ode", sensitivity_params=list(columns))
    r, warned = _run(sim, sample_times=list(times), rtol=1e-8, atol=1e-10)
    assert r.solver_stats["n_roundoff_steps"] == 0
    assert not warned
    np.testing.assert_array_equal(np.asarray(r.time), times)
    # A row is at the double it names, 1e-10 or so off the offset asked for.
    x = times - t0
    exact = np.exp(-k * x)
    np.testing.assert_allclose(np.asarray(r.species)[:, 0], exact, rtol=0, atol=2e-6)
    if columns:
        np.testing.assert_allclose(
            np.asarray(r.sensitivities)[:, 0, 0], -x * exact, rtol=0, atol=1e-6 / k
        )


def test_every_leg_of_a_run_cut_in_legs_counts_from_its_start():
    sim = bngsim.Simulator(_decay(1e9, False), "ode")
    for t in (1e6, 1e6 + 1.0, 1e6 + 2.0):
        sim.model.set_concentration("A", 1.0)
        sim.set_time(t)
        r, warned = _run(sim, t_span=(t, t + 1.0), n_points=3)
        assert r.solver_stats["n_roundoff_steps"] == 0 and not warned


def test_a_rate_that_follows_a_fine_time_is_right_from_any_start():
    for t0 in STARTS:
        r, _ = _run(
            bngsim.Simulator(_driven(t0), "ode"),
            sample_times=[t0, t0 + 2.5, t0 + 5.0],
            rtol=1e-8,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            np.asarray(r.species)[:, 0], _driven_exact(np.array([0.0, 2.5, 5.0])), atol=1e-6
        )


@pytest.mark.parametrize("t0", [1e10, 1e12])
def test_a_rate_that_reads_a_coarse_time_still_warns(t0):
    """The doubles are 1.9e-6 apart at 1e10 and 1.2e-4 at 1e12, and a rate that
    follows the time gets it in steps of that: the run is off by far more than
    its tolerance, whatever the solver counts in, and has to say so."""
    r, warned = _run(
        bngsim.Simulator(_driven(t0), "ode"),
        sample_times=[t0, t0 + 2.5, t0 + 5.0],
        rtol=1e-8,
        atol=1e-10,
    )
    off = abs(np.asarray(r.species)[1:, 0] - _driven_exact(np.array([2.5, 5.0])))
    assert off.max() > 1e-6
    assert warned


def test_an_event_and_a_switch_after_such_a_start_are_where_they_were():
    """A decays at 1e9 into nothing, and B, made at rate 1 from t0 + 1 on, is
    set to 5 at t0 + 2."""
    t0 = 42.0
    b = ModelBuilder()
    b.add_parameter("k", 1e9)
    a = b.add_species("A", 1.0)
    c = b.add_species("B", 0.0)
    b.add_reaction([a], [], "elementary", "k")
    b.add_function("make", f"if(time() >= {t0 + 1!r}, 1, 0)")
    b.add_reaction([], [c], "functional", "make")
    b.add_event("set", f"time() >= {t0 + 2!r}", [(c, "5")])
    r, warned = _run(
        bngsim.Simulator(bngsim.Model(_core=b.build()), "ode"),
        sample_times=[t0, t0 + 0.5, t0 + 1.5, t0 + 3.0],
    )
    assert r.solver_stats["n_roundoff_steps"] == 0 and not warned
    np.testing.assert_allclose(np.asarray(r.species)[:, 1], [0.0, 0.0, 0.5, 6.0], atol=1e-6)


def test_a_late_start_is_as_accurate_as_one_at_0():
    for t0 in (0.0, *STARTS):
        r, _ = _run(
            bngsim.Simulator(_decay(1.0, True), "ode"),
            sample_times=[t0, t0 + 5.0],
            rtol=1e-10,
            atol=1e-12,
        )
        assert float(np.asarray(r.species)[1, 0]) == pytest.approx(math.exp(-5.0), rel=1e-7)
