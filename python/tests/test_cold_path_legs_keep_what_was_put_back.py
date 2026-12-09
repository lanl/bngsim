"""A run_until leg on the cold path starts with what the run before it put back.

The non-finite retry (GH #135, narrowed by #1661) reads at 0 only the slots a
non-finite row reads, and puts a slot back at its value where it is more than
1e6 atols below 0 and the reading stays finite without it at 0. A slot put back
once is put back at any depth for the rest of the run, so the right-hand side
does not jump where the slot crosses that threshold.

The marks lived only in the solver's user data. A plain run (the warm path)
reuses its user data across run_until legs and kept them where a leg continues
the one before. A model with an event, roots or sensitivities runs on the cold
path, which builds new user data on every call, and each leg started with
nothing put back (issue #1826). At a loose atol, where the threshold reaches the
species' own range, that changed the answer: on #1721's model at ExactAtol(1e-4)
the threshold is V = -100, and each leg read V at 0 again, where it falls at
g E = -7, until V passed -100. Legs of 5 gave V(40) = -79.87 and legs of 1 gave
-93.56, where the one run gives -69.95.

The marks are now the trajectory's: a leg that continues one starts from what the
last run that returned left, on either path, and a run that starts afresh from
none.

Oracles: the same trajectory in one run, the same legs on the warm path, and
V's own ODE, V(t) = -70 + 9 exp(-t/10).
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

# V, written to -61 after loading, reads no other species: V' = g (E - V). S
# empties through sqrt(S) at t = 2 and then sits a hair below 0, where sqrt(S)
# is NaN; (1 + 0*V) makes that row read V too, so the retry reads V at 0 until V
# is put back.
_MODEL = """model m
  species S, V; S = 1; V = 0;
  k = 1; g = 0.1; E = -70;
  R1: S -> ; k*sqrt(S)*(1 + 0*V);
  R2: -> V; g*(E - V);
  %s
end"""
# Never fires: it only puts the run on the cold path.
_EVENT = "E1: at time > 1000: k = 1;"
_LOOSE = {"atol": bngsim.ExactAtol(1e-4), "rtol": 1e-6}
_EXACT_V40 = -70.0 + 9.0 * math.exp(-4.0)


def _model(cold):
    model = bngsim.Model.from_antimony_string(_MODEL % (_EVENT if cold else ""))
    model.set_concentration("V", -61.0)
    return model


def _v(result):
    return np.asarray(result.species, dtype=float)[:, list(result.species_names).index("V")]


def _legs(cold, step):
    sim = bngsim.Simulator(_model(cold), method="ode", jacobian="fd")
    for t in range(step, 41, step):
        result = sim.run_until(float(t), n_points=step + 1, **_LOOSE)
    return result


def _one_run(cold):
    sim = bngsim.Simulator(_model(cold), method="ode", jacobian="fd")
    return sim.run(t_span=(0, 40), n_points=41, timeout=30, **_LOOSE)


@pytest.mark.parametrize("step", [5, 1])
def test_cold_path_legs_follow_the_one_run(step):
    # Main: V(40) = -79.87 (legs of 5) and -93.56 (legs of 1) for -69.95.
    legs = _v(_legs(cold=True, step=step))[-1]
    assert legs == pytest.approx(_v(_one_run(cold=True))[-1], abs=1.0)
    assert legs == pytest.approx(_EXACT_V40, abs=2.0)


@pytest.mark.parametrize("step", [5, 1])
def test_cold_path_legs_agree_with_the_warm_paths(step):
    # The same legs on the warm path kept their marks on main, and stay within
    # 0.16 of the one run; the two paths' legs now agree to 0.03.
    cold = _v(_legs(cold=True, step=step))[-1]
    warm = _v(_legs(cold=False, step=step))[-1]
    assert cold == pytest.approx(warm, abs=0.5)


def test_a_cold_run_that_starts_afresh_starts_with_nothing_put_back():
    # What a trajectory put back is not carried into a run that starts a new one:
    # after the legs, a run from the reset state is the one run on a new
    # Simulator, to the bit.
    model = _model(cold=True)
    sim = bngsim.Simulator(model, method="ode", jacobian="fd")
    for t in range(5, 41, 5):
        sim.run_until(float(t), n_points=6, **_LOOSE)
    model.reset()
    model.set_concentration("V", -61.0)
    again = sim.run(t_span=(0, 40), n_points=41, start="live", timeout=30, **_LOOSE)
    fresh = _one_run(cold=True)
    np.testing.assert_array_equal(_v(again), _v(fresh))


@pytest.mark.parametrize("cold", [True, False], ids=["cold path", "warm path"])
def test_legs_between_interventions_follow_the_one_run(cold):
    # intervene() builds a new simulator, and what was put back went with the
    # old one: on main, legs of 1 read V(40) = -93.56 on either path.
    sim = bngsim.Simulator(_model(cold), method="ode", jacobian="fd")
    for t in range(1, 41):
        result = sim.run_until(float(t), n_points=2, **_LOOSE)
        sim.intervene({"E": -70.0})  # its own value: a new simulator, no change
    assert _v(result)[-1] == pytest.approx(_v(_one_run(cold=True))[-1], abs=1.0)


@pytest.mark.parametrize("cold", [True, False], ids=["cold path", "warm path"])
def test_legs_from_a_restored_snapshot_retrace_the_legs_after_it(cold):
    # restore() builds a new simulator too, with what was put back at the
    # snapshot. Main: V(40) = -93.56 both times on the cold path; -70.08, then
    # -70.84 after the restore, on the warm path.
    sim = bngsim.Simulator(_model(cold), method="ode", jacobian="fd")
    for t in range(1, 21):
        sim.run_until(float(t), n_points=2, **_LOOSE)
    snap = sim.snapshot()
    for t in range(21, 41):
        first = sim.run_until(float(t), n_points=2, **_LOOSE)
    sim.restore(snap)
    for t in range(21, 41):
        again = sim.run_until(float(t), n_points=2, **_LOOSE)
    assert _v(again)[-1] == pytest.approx(_v(first)[-1], abs=0.05)
    assert _v(again)[-1] == pytest.approx(_v(_one_run(cold=True))[-1], abs=1.0)
