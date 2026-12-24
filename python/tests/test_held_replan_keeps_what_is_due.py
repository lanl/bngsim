"""Held engine (``switches='held'``): an event does not lose what is due beside it (#2428).

An event that moves a counter has the run work out the rest of its crossings again, from the
counters as it integrated them. An integrated counter can stand a rounding error to either side of
a threshold. Past one the run had not come to yet, the new schedule took that crossing as gone by:
a switch in a rate law never turned, or an event never fired, though the event that fired had
nothing to do with either. Short of one the run had taken, it took it again: an event fired twice.

In each model event D resets the counter Q within a few doubles of the time the counter S reaches
``th``. What waits for S there must still happen, once. Expected values are counts or closed forms.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

RTOL, ATOL = 1e-10, 1e-12
K = 0.3

# S's rate, its start and its threshold. Which side of it the counter stands on follows the
# solver's steps, so a test looks at many counters at once.
_COUNTERS = [
    (0.1, 0.25, 4.0),
    (0.1, 0.7, 4.0),
    (0.11, 0.25, 3.3),
    (0.11, 0.7, 3.3),
    (0.3, 0.7, 1.7),
    (0.3, 0.0, 5.0),
    (0.6, 0.7, 3.3),
    (0.7, 0.1, 3.3),
    (0.7, 0.3, 5.0),
    (1.3, 0.1, 3.3),
]
_BESIDE = [-3, -1, 0, 1, 3]


def _model(d, more, effect="Q = 0"):
    return bngsim.Model.from_antimony_string(
        "species X, S, Q, Z, B, C, D_fires\n"
        "X = 1; S = 0; Q = 9; Z = 0; B = 0; C = 0; D_fires = 0\n"
        f"k = {K}; rate = 1; th = 3; at_time = 3\n"
        "J: X -> ; k*X\n"
        "R: -> S; rate\n"
        "R2: -> Q; 1\n"
        "q := piecewise(1, Q < 4, 0)\n"
        "A: at (q + min(X, 0) > 0.5): X = X\n"
        f"D: at ({d}), priority = 5: {effect}, D_fires = D_fires + 1\n{more}"
    )


def _doubles_from(t, n):
    for _ in range(abs(n)):
        t = math.nextafter(t, math.copysign(math.inf, n))
    return t


def _run(model, counter, n, sample_times, params=None):
    """A run of ``model`` with S this counter and D ``n`` doubles from S's crossing."""
    rate, start, th = counter
    model.set_param("rate", rate)
    model.set_param("th", th)
    model.set_param("at_time", _doubles_from((th - start) / rate, n))
    model.set_concentration("S", start)
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=params)
    return sim.run(sample_times=sample_times, rtol=RTOL, atol=ATOL)


def _turns(counter):
    rate, start, th = counter
    return (th - start) / rate


@pytest.mark.parametrize("effect", ["Q = 0", "Q = 0, X = 2"], ids=["a counter", "and a state"])
@pytest.mark.parametrize("d", ["time >= at_time", "time > at_time", "S >= th", "S > th"])
def test_what_waits_for_the_other_counter_happens_once(d, effect):
    more = (
        "w := piecewise(1, S <= th, 0)\n"
        "R3: -> Z; piecewise(1, S > th, 0)\n"
        "E: at (w < 0.5): B = B + 1\n"
        "E2: at (S >= th): C = C + 1\n"
    )
    wrong = {}
    for counter in _COUNTERS:
        for n in _BESIDE if "at_time" in d else [0]:
            t = _turns(counter)
            res = _run(_model(d, more, effect), counter, n, [0.0, t / 2, t + 1, t + 3])
            got = np.array([res.species[name] for name in ("Z", "B", "C", "D_fires")])
            want = [[0.0, 0.0, 1.0, 3.0]] + 3 * [[0.0, 0.0, 1.0, 1.0]]
            if not np.allclose(got, want, atol=1e-8):
                wrong[counter, n] = got.tolist()
    assert not wrong


@pytest.mark.parametrize("d", ["time >= at_time", "time > at_time"])
def test_an_event_taken_a_rounding_error_early_does_not_happen_again(d):
    """E's trigger can turn where D fires, off a counter a rounding error past ``th``, just before
    the schedule has S reach it. The run stops there for the rate of R3, and does not set the
    trigger back. The counts leak away at 1e-12, so they are no counters and no event moves the
    schedule."""
    more = (
        "R3: -> Z; piecewise(1, S > th, 0)\nE: at (S > th): B = B + 1\n"
        "L1: B -> ; 1e-12*B\nL2: D_fires -> ; 1e-12*D_fires\n"
    )
    wrong = {}
    for counter in _COUNTERS:
        for n in _BESIDE:
            res = _run(_model(d, more, "X = 2"), counter, n, [0.0, _turns(counter) + 1])
            got = [res.species[name][-1] for name in ("Z", "B", "D_fires")]
            if not np.allclose(got, 1.0, atol=1e-8):
                wrong[counter, n] = got
    assert not wrong


@pytest.mark.parametrize("law", ["S > th", "S >= th"])
@pytest.mark.parametrize("d", ["time >= at_time", "time > at_time"])
def test_a_switch_kept_keeps_its_derivatives(d, law):
    """Z is the integral of X = exp(-k*t) from S's crossing on, whatever D does to Q."""
    wrong = {}
    for counter in _COUNTERS:
        rate, _, _ = counter
        turns = _turns(counter)
        end = turns + 3.0
        at, last = math.exp(-K * turns), math.exp(-K * end)
        in_k = (end * last - turns * at) / K - (at - last) / K**2
        want = [in_k, at * turns / rate, -at / rate]
        for n in _BESIDE:
            model = _model(d, f"R3: -> Z; piecewise(X, {law}, 0)\n")
            res = _run(model, counter, n, [0.0, end], ["k", "rate", "th"])
            got = np.asarray(res.sensitivities)[-1, list(res.species_names).index("Z")]
            if not np.allclose(got, want, rtol=1e-6, atol=1e-9):
                wrong[counter, n] = (got.tolist(), want)
    assert not wrong


def test_the_plan_kept_between_fires_keeps_them_too(monkeypatch):
    """With each kept plan checked against one worked out in full."""
    monkeypatch.setenv("BNGSIM_HELD_CHECK_REPLANS", "1")
    more = "E: at (S >= th): C = C + 1\nP: at (Q >= 1): Q = 0, B = B + 1\n"
    for counter in _COUNTERS:
        t = _turns(counter)
        res = _run(_model("time >= at_time", more), counter, 0, [0.0, t + 3.5])
        assert res.species["C"][-1] == 1.0, counter
        assert res.species["D_fires"][-1] == 1.0, counter
