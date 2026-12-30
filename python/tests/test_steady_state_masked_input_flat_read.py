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
    # X is the trajectory's, and not the root for M held there (0.2754 and
    # 0.9865, for the 0.0362 and 0.7811 a run reaches).
    run = _sim(tmp_path, 4).run(t_span=(0.0, max_time), n_points=2, rtol=1e-10, atol=1e-12)
    assert ss.concentrations[1] == pytest.approx(float(run.species[-1, 1]), rel=1e-5)
    assert ss.concentrations[1] < {1.0: 0.05, 5.0: 0.8}[max_time]


def test_the_batch_follows_each_dose(tmp_path):
    # M* = k0, so X* = k0^4/(1 + k0^4)/kd for each dose k0.
    doses = [0.5, 1.0, 2.0]
    results = _sim(tmp_path, 4).steady_state_batch([{"k0": dose} for dose in doses], mask=["X()"])
    for dose, ss in zip(doses, results, strict=True):
        assert ss.converged
        assert ss.concentrations[0] == pytest.approx(dose, rel=REL)
        assert ss.concentrations[1] == pytest.approx(_x_rest(4, dose), rel=REL)


def test_the_steps_of_the_solve_taken_first_are_counted(tmp_path):
    # The solve taken again stops where every species is within its step, as
    # the solve with no mask does, after the same march; the 2 steps of the
    # solve before it are in its count as well.
    again = _sim(tmp_path, 4).steady_state(mask=["X()"])
    plain = _sim(tmp_path, 4).steady_state()
    assert again.n_steps > plain.n_steps > 100
    assert again.n_rhs_evals > plain.n_rhs_evals


_DATA = Path(__file__).resolve().parents[2] / "tests" / "data"


@pytest.mark.parametrize("method", METHODS)
def test_inputs_that_never_settle_are_given_up_on(method):
    # hawse_reduced_boolean does not come to rest, and its 16th species does
    # while the species it reads never do. The solve taken again is ended as
    # a march with no mask is, once the residual of the kept species and the
    # inputs together has ceased to fall: 11,097 steps. Read off the kept
    # residual alone it marched 12,877,347 steps of this max_time, and off
    # the inputs' at the steps the kept species pass, 1,520,864. The bound is
    # four times the steps as run.
    path = str(_DATA / "hawse_reduced_boolean.net")
    n = len(bngsim.Model.from_net(path).species_names)
    ss = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        mask=[i == 15 for i in range(n)], method=method, max_time=100.0
    )
    assert not ss.converged
    assert ss.n_steps < 45_000


@pytest.mark.previous_engine
def test_a_retry_on_difference_quotients_by_the_solve_taken_again_is_reported():
    # With only its 4th species kept, the first solve stops by its criterion
    # on the closed-form Jacobian (521 steps, unconverged). The solve taken
    # again marches on over the model's discontinuity, where the closed form
    # fails, and is retried on difference quotients, which converge. The
    # result says so, as a solve that retried at once does.
    path = str(_DATA / "ltype_calcium_discontinuous_jacobian.net")
    n = len(bngsim.Model.from_net(path).species_names)
    ss = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        mask=[i == 3 for i in range(n)], method="newton"
    )
    assert ss.converged
    assert ss.solver_jacobian_source == "finite-difference"
    assert ss.solver_jacobian_retried


def test_many_kept_species_are_not_factored_at_every_step(tmp_path):
    # In units of 1e-9 every rate is under tol, so the kept species pass at
    # every step of the march. The wait test factors a 301 by 301 Jacobian,
    # and is asked where the criterion's step is (the 1st, 2nd, 4th, ... step),
    # not at each step that passes. The masked solve is two solves and the
    # refused run test between them, 1.8 times the solve with no mask as run.
    # The bound is 6 times, in processor time.
    import time

    scale = 1e-9
    species = "".join(f"    {3 + i} K{i}() 0\n" for i in range(300))
    reactions = "".join(
        f"    {5 + 2 * i} 0 {3 + i} law\n    {6 + 2 * i} {3 + i} 0 kd\n" for i in range(300)
    )
    text = (
        FLAT_READ.format(n=4, k0=1e-3 * scale, k1=1e-3)
        .replace("    3 kd 0.5\n", f"    3 kd 0.5\n    4 s {scale}\n")
        .replace("Mtot^4/(1+Mtot^4)", "0.5*s*(Mtot/s)^4/(1+(Mtot/s)^4)")
        .replace("end species", species + "end species")
        .replace("end reactions", reactions + "end reactions")
    )
    path = tmp_path / "many.net"
    path.write_text(text, encoding="utf-8")

    def cpu(**kwargs):
        sim = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode")
        sim.steady_state(atol=1e-17, **kwargs)  # warm: the first call loads the model's code
        # Each timing is of enough solves to span 0.2 s: the processor clock
        # of Windows reads in ticks of 15.6 ms, more than one solve takes.
        best = math.inf
        for _ in range(3):
            calls = 0
            start = time.process_time()
            while (spent := time.process_time() - start) < 0.2:
                ss = sim.steady_state(atol=1e-17, **kwargs)
                calls += 1
            best = min(best, spent / calls)
        assert ss.converged
        # M* = 1e-9, and each kept species rests at 0.5 s/kd/2 = 5e-10.
        assert ss.concentrations[0] == pytest.approx(scale, rel=REL)
        assert ss.concentrations[2] == pytest.approx(0.5 * scale, rel=REL)
        return best

    masked = cpu(mask=[False] + [True] * 301)
    plain = cpu()
    assert masked < 6.0 * plain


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
