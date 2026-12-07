"""A root that only a concentration below zero holds up is not a steady state.

``X' = a·Y + b·X - c·X²`` has two roots: ``X ≈ -a·Y/b``, unstable, and
``X ≈ b/c``, where a resolved run from ``X = 0`` comes to rest. With ``b``
large, BDF's long steps hold the first: the march from ``X = 0`` stepped onto
it, and so did the run test's run from it, so the solve came back converged at
``X = -1e-9``. BIOMD0000000457 at ``atol=1e-11`` did the same, with species_40
at 2.5e-7 for 2.05e-6, on a root of eigenvalue 2.1e5 that species_71 at
-2.5e-12 holds up.

A state that holds a measured concentration below zero, no deeper than a state
may hold one, is now asked again with it at zero, where that moves a rate: a
run from there must take no species further from the state than where it
starts. From ``X = 0`` the system leaves the root, and the solve is refused. A
state whose species below zero rest at zero too passes, as does one the system
rests at below zero, and a species whose rates are no number at zero is left
where it is. A root deeper below zero than that is not asked.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

# Y sets the state's scale, as the rest of a model does: a species below zero
# by no more than 1e-7 of the largest counts as nothing (ss_state_is_physical).
CAPTURE = """model capture
  species X, Y
  X = 0; Y = 1
  J0: -> X; a*Y
  J1: -> X; b*X
  J2: X -> ; c*X^2
  a = 1e-6; b = 1e3; c = 1e3
end"""

A, B, C = 1e-6, 1e3, 1e3
X_LOW = (B - np.sqrt(B * B + 4 * A * C)) / (2 * C)  # -1e-9, unstable
X_HIGH = (B + np.sqrt(B * B + 4 * A * C)) / (2 * C)  # 1, where runs rest

# N's rate reads g·N·T²/(h + T²), 0/0 at T = 0 with g = h = 0, as
# BIOMD0000000888's natural killer cell production does.
NAN_AT_ZERO = """model nan_at_zero
  species T, N
  T = 1; N = 1
  J0: T -> ; d*T
  J1: -> N; g*N*T^2/(h + T^2) - e*N + s
  d = 0.5; g = 0; h = 0; e = 1; s = 1
end"""


# Y' = -k·(Y + c): the system rests at Y = -c, below zero, and a run from
# Y = 0 goes there.
RESTS_BELOW_ZERO = """model rests_below_zero
  species Y, Z
  Y = 0; Z = 100
  J0: Y -> ; k*(Y + c)
  k = {k}; c = {c}
end"""

# The capture model beside the 0/0 rate.
CAPTURE_BESIDE_NAN = """model both
  species X, Y, T, N
  X = 0; Y = 1; T = 1; N = 1
  J0: -> X; a*Y
  J1: -> X; b*X
  J2: X -> ; c*X^2
  J3: T -> ; d*T
  J4: -> N; g*N*T^2/(h + T^2) - e*N + s
  a = 1e-6; b = 1e3; c = 1e3; d = 0.5; g = 0; h = 0; e = 1; s = 1
end"""


# N's rate is 0/0 only with both T and X at 0, and T comes first.
JOINT_NAN = """model joint
  species T, N, X, Y
  T = 1; N = 1; X = 0; Y = 1
  J0: -> X; a*Y
  J1: -> X; b*X
  J2: X -> ; c*X^2
  J3: T -> ; d*T
  J4: -> N; g*N*(T^2 + X^2)/(h + T^2 + X^2) - e*N + s
  a = 1e-6; b = 1e3; c = 1e3; d = 0.5; g = 0; h = 0; e = 1; s = 1
end"""


def _model(tmp_path, text):
    path = tmp_path / "m.ant"
    path.write_text(text)
    return bngsim.Model.load(str(path))


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_the_default_solve_is_not_converged_on_the_root_below_zero(tmp_path, method):
    # Integration came back converged at X = -1e-9 at the defaults.
    sim = bngsim.Simulator(_model(tmp_path, CAPTURE), method="ode", codegen=False)
    ss = sim.steady_state(method=method)
    if ss.converged:
        assert ss.concentrations[0] == pytest.approx(X_HIGH, rel=1e-5)


@pytest.mark.parametrize("atol", [1e-9, 1e-12, None])
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_start_on_the_root_below_zero_is_not_converged(tmp_path, method, atol):
    # Each came back converged at X = -1e-9, the Newton path's with
    # root_stability "unstable".
    sim = bngsim.Simulator(_model(tmp_path, CAPTURE), method="ode", codegen=False)
    (entry,) = sim.steady_state_batch(states=[[X_LOW, 1.0]], method=method, rtol=1e-6, atol=atol)
    assert not entry.converged
    assert entry.continued_run_distance > 1.0


@pytest.mark.parametrize("c", [1e-10, 1e-7, 1e-6])
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_state_the_system_rests_at_below_zero_is_converged(tmp_path, method, c):
    # The run from Y = 0 comes back to Y = -c: the state is where the
    # system rests, below zero or not.
    sim = bngsim.Simulator(
        _model(tmp_path, RESTS_BELOW_ZERO.format(c=c, k=1)), method="ode", codegen=False
    )
    ss = sim.steady_state(method=method, atol=1e-9)
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(-c, rel=1e-6)


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_slow_return_to_a_state_below_zero_is_converged(tmp_path, method):
    # At k = 1e-6 a run from Y = 0 is still 37% short of -c at t = 1e6, and
    # at k = 1 a run over max_time = 1 is: each heads back toward the state.
    slow = _model(tmp_path, RESTS_BELOW_ZERO.format(c=1e-7, k=1e-6))
    ss = bngsim.Simulator(slow, method="ode", codegen=False).steady_state(method=method, atol=1e-9)
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(-1e-7, rel=1e-6)
    sim = bngsim.Simulator(
        _model(tmp_path, RESTS_BELOW_ZERO.format(c=1e-7, k=1)), method="ode", codegen=False
    )
    (entry,) = sim.steady_state_batch(
        states=[[-1e-7, 100.0]], method=method, atol=1e-9, max_time=1.0
    )
    assert entry.converged


@pytest.mark.parametrize("atol", [1e-9, 1e-12])
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_the_root_runs_rest_at_is_still_converged(tmp_path, method, atol):
    sim = bngsim.Simulator(_model(tmp_path, CAPTURE), method="ode", codegen=False)
    ss = sim.steady_state(method=method, rtol=1e-6, atol=atol)
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(X_HIGH, rel=1e-5)


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_species_below_zero_that_rest_at_zero_too_stay_converged(data_dir, method):
    """Yang2008's arachidonic acid network (MODEL8236480549) as the
    differential suite asks it: the state holds nine to fifteen measured
    species below zero, x19 at -1.1e-8, and putting them at zero moves the
    rates. A run from there rests within its tolerance of where it starts."""
    model = bngsim.Model.from_sbml(str(data_dir / "MODEL8236480549.xml"))
    sim = bngsim.Simulator(model, method="ode", codegen=False)
    ss = sim.steady_state(method=method, rtol=1e-6, atol=1e-9, max_time=1e6)
    assert ss.converged
    x = np.asarray(ss.concentrations)
    assert x.min() < 0.0  # the case asked about
    assert ss.continued_run_distance <= 1.0


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_rates_that_are_no_number_at_zero_are_judged_as_before(tmp_path, method):
    # T at -5.5e-44: with T at 0, N's rate is NaN, so the state is judged by
    # the run from it alone, as it was.
    sim = bngsim.Simulator(_model(tmp_path, NAN_AT_ZERO), method="ode", codegen=False)
    (entry,) = sim.steady_state_batch(states=[[-1e-42, 1.0]], method=method, atol=1e-9)
    assert entry.converged
    assert entry.concentrations[0] < 0.0
    assert entry.concentrations[1] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("reads_x", [False, True], ids=["apart", "reads-x"])
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_rate_no_number_at_zero_does_not_hide_a_root_below_zero(tmp_path, method, reads_x):
    # T below zero, whose rate is 0/0 at T = 0, is left where it is; X on
    # its root below zero is still put at 0, and the solve is refused. So too
    # where the 0/0 row reads X.
    text = CAPTURE_BESIDE_NAN
    if reads_x:
        text = text.replace("- e*N + s", "- e*N + s*(1 + 1e-3*X)")
    sim = bngsim.Simulator(_model(tmp_path, text), method="ode", codegen=False)
    (entry,) = sim.steady_state_batch(
        states=[[X_LOW, 1.0, -1e-42, 1.0]], method=method, rtol=1e-6, atol=1e-9
    )
    assert not entry.converged


def test_a_rate_no_number_with_two_species_at_zero_keeps_the_deeper_one_there(tmp_path):
    # Putting X (at -1e-9) and T (at -1e-42) at 0 together makes N's rate 0/0.
    # X is tried at zero first, the rates stay numbers, and the solve is
    # refused; T is left where it is. (The Newton polish puts T at exactly 0,
    # where X at 0 makes the rate 0/0 by itself, so that state is judged by
    # the run from it alone.)
    sim = bngsim.Simulator(_model(tmp_path, JOINT_NAN), method="ode", codegen=False)
    (entry,) = sim.steady_state_batch(
        states=[[-1e-42, 1.0, X_LOW, 1.0]], method="integration", rtol=1e-6, atol=1e-9
    )
    assert not entry.converged


# libRoadRunner 2.11 (CVODE, rtol 1e-10, atol 1e-18) to t = 1e8, still from 1e5.
BIOMD457_SPECIES_40 = 2.051392e-06

_LINEAR_SOLVERS = [
    "dense",
    pytest.param("klu", marks=pytest.mark.skipif(not bngsim.HAS_KLU, reason="KLU not compiled")),
]


@pytest.mark.parametrize("linear_solver", _LINEAR_SOLVERS)
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_biomd0000000457_is_not_converged_on_its_root_below_zero(data_dir, method, linear_solver):
    """At rtol 1e-6 and atol 1e-11 each of these came back converged with
    species_40 at 2.54e-7, on a root with species_71 at -2.5e-12 and an
    eigenvalue of 2.1e5, and so did compiled code. From it with species_71 at
    0, libRoadRunner leaves at once for the state it rests at from the start."""
    model = bngsim.Model.from_sbml(str(data_dir / "BIOMD0000000457.xml"))
    kwargs = {"force_sparse_linear_solver": True} if linear_solver == "klu" else {}
    sim = bngsim.Simulator(model, method="ode", codegen=False, **kwargs)
    ss = sim.steady_state(method=method, rtol=1e-6, atol=1e-11)
    if ss.converged:
        x = dict(zip(ss.species_names, np.asarray(ss.concentrations), strict=True))
        assert x["species_40"] == pytest.approx(BIOMD457_SPECIES_40, rel=1e-4)
        assert min(ss.concentrations) >= -1e-11
