"""``steady_state(mask=...)`` by the default criterion, where a kept species
reads a masked one through a law that is flat at the start (issue #2041).

``M' = k0 - k1 M`` from 0 and ``X' = M^n/(1 + M^n) - kd X`` from 0, with only
``X`` kept. The Newton step that says where the march stops moves ``M`` to its
rest and, where ``dX'/dM`` is 0 to rounding (``n`` > 2 at the first step's
``M = 1.5e-8``), ``X`` by nothing: the march stopped at its 2nd step, the run
test refused the state, and the solve came back unconverged at ``X = 9.9e-32``
at any ``max_time``.

A solve that stops beside a masked input its step still moves, at a state the
run test refuses, is now taken again with its stops waiting for that input.

Each expected value is a closed form: ``M* = k0/k1`` and
``X* = M*^n/(1 + M*^n)/kd``, and at a ``max_time`` ``T`` too short to rest by,
``M(T) = (k0/k1)(1 - exp(-k1 T))``.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest

# As test_steady_state_masked_inputs.py derives it: a solve stops within about
# tol/0.5 of its root and a masked input within rtol = 1e-8 of its value.
REL = 1e-6

FLAT_READ = """begin parameters
    1 k0 {k0}
    2 k1 {k1}
    3 kd 0.5
end parameters
begin functions
    1 law() Mtot^{n}/(1+Mtot^{n})
end functions
begin species
    1 M() 0
    2 X() 0
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 0 2 law
    4 2 0 kd
end reactions
begin groups
    1 Mtot 1
end groups
"""

METHODS = ["integration", "newton"]


def _sim(tmp_path: Path, n: int, k0: float = 1.0, k1: float = 1.0) -> bngsim.Simulator:
    path = tmp_path / "m.net"
    path.write_text(FLAT_READ.format(n=n, k0=k0, k1=k1), encoding="utf-8")
    return bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode")


def _x_rest(n: int, m: float = 1.0) -> float:
    return m**n / (1.0 + m**n) / 0.5


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
def test_the_kept_species_follows_its_masked_input_to_rest(tmp_path, method, n):
    # n = 1 and 2 converged before (a slope of 1, and of 3e-8, at the first
    # step); 3, 4 and 6 stopped at step 2.
    ss = _sim(tmp_path, n).steady_state(mask=["X()"], method=method)
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(_x_rest(n), rel=REL)


@pytest.mark.parametrize("method", METHODS)
def test_the_masked_solve_is_the_solve_with_no_mask(tmp_path, method):
    masked = _sim(tmp_path, 4).steady_state(mask=["X()"], method=method)
    plain = _sim(tmp_path, 4).steady_state(method=method)
    assert plain.converged and masked.converged
    np.testing.assert_allclose(masked.concentrations, plain.concentrations, rtol=REL)


@pytest.mark.parametrize("method", METHODS)
def test_a_slow_input_is_waited_for(tmp_path, method):
    # M rests at 1 a thousand times more slowly (k0 = k1 = 1e-3).
    ss = _sim(tmp_path, 4, k0=1e-3, k1=1e-3).steady_state(mask=["X()"], method=method)
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(1.0, rel=REL)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("max_time", [1.0, 5.0])
def test_a_max_time_too_short_returns_where_the_dynamics_went(tmp_path, method, max_time):
    # Unconverged, as it must be, and at the state the march reached and not
    # the one of its 2nd step (M = 1.5e-8). The integrator's rtol is 1e-8.
    ss = _sim(tmp_path, 4).steady_state(mask=["X()"], method=method, max_time=max_time)
    assert not ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0 - math.exp(-max_time), rel=REL)
    assert 0.01 < ss.concentrations[1] < 1.0


def test_the_batch_follows_each_dose(tmp_path):
    # M* = k0, so X* = k0^4/(1 + k0^4)/kd for each dose k0.
    doses = [0.5, 1.0, 2.0]
    results = _sim(tmp_path, 4).steady_state_batch([{"k0": dose} for dose in doses], mask=["X()"])
    for dose, ss in zip(doses, results, strict=True):
        assert ss.converged
        assert ss.concentrations[0] == pytest.approx(dose, rel=REL)
        assert ss.concentrations[1] == pytest.approx(_x_rest(4, dose), rel=REL)


def test_the_steps_of_the_solve_taken_first_are_counted(tmp_path):
    # The solve taken again marches from the start to rest, as the solve with
    # no mask does; the 2 steps of the one before it are in the count too.
    again = _sim(tmp_path, 4).steady_state(mask=["X()"])
    waiting_alone = _sim(tmp_path, 4).steady_state(mask=["X()"], criterion="residual")
    assert again.n_steps > waiting_alone.n_steps > 100


def test_the_sensitivity_is_refused_as_at_any_converged_state_with_a_masked_input(tmp_path):
    # dY_ss/dp holds the masked species where they are, so it is refused where
    # a kept species reads one: at n = 1, which converged before, and now at
    # n = 4 too, where the unconverged solve had come back with no columns.
    for n in (1, 4):
        path = tmp_path / f"m{n}.net"
        path.write_text(FLAT_READ.format(n=n, k0=1.0, k1=1.0), encoding="utf-8")
        sim = bngsim.Simulator(bngsim.Model.from_net(str(path)), sensitivity_params=["kd"])
        with pytest.raises(bngsim.SimulationError, match=r"leaves out M\(\)"):
            sim.steady_state(mask=["X()"], sensitivity_params=["kd"])
