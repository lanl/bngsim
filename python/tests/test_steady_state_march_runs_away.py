"""A march that runs away returns the state it ran away from (issue #2207).

BIOMD0000000463 (Heldt 2012, influenza virus replication) comes to rest where
the infection has cleared, most of its species at 1e-60 and below. The march
there steps some of them below zero by its error, and where two species that
react with each other are both below zero their rate is positive and drains
them on: in four units of time the march ran from a residual of 4e-9 to 4.6e17,
with a species at -8.5e5. A march returned the state the residual test passed
only where it had passed one first, which is in the last digits: on the
interpreted right-hand side with the dense LU it had; compiled, and interpreted
with KLU, it had not, and the solve returned the state it ran to.

The compiled right-hand side is not what differs. It agrees with the
interpreter's to an ulp of its terms along the march, below zero too, and so
does its Jacobian; the model's rate laws are sums, products and quotients.
"""

from __future__ import annotations

import ctypes
import subprocess
import warnings

import bngsim
import numpy as np
import pytest
from bngsim import _codegen as cg


def _has_cc() -> bool:
    try:
        cg._find_c_compiler()
        return True
    except Exception:
        return False


requires_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler available")


class _CodegenUserData(ctypes.Structure):
    _fields_ = [
        ("param_values", ctypes.POINTER(ctypes.c_double)),
        ("tfun_ctx", ctypes.c_void_p),
        ("tfun_eval", ctypes.c_void_p),
    ]


def _model(data_dir):
    return bngsim.Model.from_sbml(str(data_dir / "BIOMD0000000463.xml"))


def _march_states(model):
    # The states a run from the start passes through: to the root (t ~ 900),
    # and on, as the march does, below zero (t ~ 960 to 1030).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = bngsim.Simulator(model, method="ode", codegen=False).run(
            t_span=(0, 1100), n_points=111
        )
    states = np.asarray(run.species)
    states = states[np.all(np.isfinite(states), axis=1)]
    # And each of them with its species near zero put as far below it.
    flipped = np.where(np.abs(states) < 1e-6, -np.abs(states) - 1e-12, states)
    return np.vstack([states, flipped])


@requires_cc
def test_the_compiled_rhs_and_jacobian_are_the_interpreters_along_the_march(data_dir, tmp_path):
    model = _model(data_dir)
    # The emitter writes the CSC Jacobian only where the plan routes the model
    # to the sparse solver, which a core without KLU (the plan's has_klu)
    # never does; a KLU-off build emits the dense one. A build with KLU never
    # skips.
    if not model._core.codegen_jacobian_plan()["has_klu"]:
        assert not bngsim.HAS_KLU, "the plan reads no KLU on a build with KLU"
        pytest.skip("KLU not compiled: the emitter has no CSC Jacobian branch")
    model.prepare_analytical_jacobian()
    source, _ = cg.generate_combined_from_model(model, emit_sens_rhs=False)
    assert "bngsim_codegen_jac_sparse" in source
    c_path = tmp_path / "m.c"
    so_path = tmp_path / f"m{cg._shared_lib_suffix()}"
    c_path.write_text(source)
    built = subprocess.run(
        cg._build_compile_cmd(c_path, so_path, "-O2"), capture_output=True, text=True, timeout=300
    )
    assert built.returncode == 0, built.stderr
    lib = ctypes.CDLL(str(so_path))
    for fn in (lib.bngsim_codegen_rhs, lib.bngsim_codegen_jac_sparse):
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    p = np.array([model.get_param(name) for name in model.param_names], dtype=np.float64)
    ud = _CodegenUserData(p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), None, None)

    eps = np.finfo(float).eps
    states = _march_states(model)
    worst_f = worst_j = 0.0
    for y in states:
        y = np.ascontiguousarray(y, dtype=np.float64)
        f_interp = model.rhs(y)
        f_comp = np.zeros(model.n_species)
        assert (
            lib.bngsim_codegen_rhs(0.0, y.ctypes.data, f_comp.ctypes.data, ctypes.byref(ud)) == 0
        )
        jac = model.jacobian(y, sparse=True)
        jac.sort_indices()
        j_comp = np.zeros(jac.nnz)
        assert (
            lib.bngsim_codegen_jac_sparse(0.0, y.ctypes.data, j_comp.ctypes.data, ctypes.byref(ud))
            == 0
        )
        # In ulps of the terms each derivative sums, |J|·|y|.
        terms = np.abs(jac.toarray()) @ np.abs(y)
        worst_f = max(worst_f, np.max(np.abs(f_comp - f_interp) / (eps * terms + 1e-300)))
        worst_j = max(
            worst_j, np.max(np.abs(j_comp - jac.data) / (eps * np.abs(jac.data) + 1e-300))
        )
    assert worst_f <= 16.0, f"{len(states)} states, worst {worst_f:.1f} ulps of the terms"
    assert worst_j <= 16.0, f"{len(states)} states, worst {worst_j:.1f} ulps of an entry"


@pytest.mark.parametrize("codegen", [False, True], ids=["interpreted", "compiled"])
@pytest.mark.parametrize("dense", [True, False], ids=["dense", "klu"])
def test_no_route_returns_the_state_the_march_ran_to(data_dir, codegen, dense):
    # On main: interpreted with KLU 4.1e17 at -7.9e5, compiled with the dense
    # LU 4.6e17 at -8.5e5. Each march now returns a state at the root (the
    # passed state, or the nearest one to it the march came to), whichever
    # digits decide where it runs away: with a rate constant moved by a few
    # ulps the nearest one comes to within 1e-9 to 6e-5.
    sim = bngsim.Simulator(
        _model(data_dir), method="ode", codegen=codegen, force_dense_linear_solver=dense
    )
    ss = sim.steady_state()
    assert ss.residual < 1e-4
    assert np.min(ss.concentrations) > -1e-6


# Two species drained at a constant rate, and by each other: X' = Y' = -k0 - k·X·Y.
# They come to near zero, where the residual is least (k0, a thousandth of the
# start's), and past it X·Y > 0 drains them on, to a pole. There is no root.
DRAINED_PAST_ZERO = """model drained
  X = 1; Y = 1
  J1: X -> ; k0
  J2: Y -> ; k0
  J3: X + Y -> ; k*X*Y
  k0 = 1e-3; k = 1
end"""


@pytest.mark.parametrize("method", ["integration", "newton"])
@pytest.mark.parametrize("codegen", [False, True], ids=["interpreted", "compiled"])
def test_a_march_that_runs_away_below_zero_returns_a_state_before_it(codegen, method):
    # On main: X = Y = -7.6e16 (integration) or -7.8e16 (newton), a residual of
    # 4e33, where the integrator gave up at the pole. Now the state nearest
    # zero the march came to, at a residual within twice the least (1.4e-3).
    model = bngsim.Model.from_antimony_string(DRAINED_PAST_ZERO)
    ss = bngsim.Simulator(model, method="ode", codegen=codegen).steady_state(method=method)
    assert not ss.converged
    assert ss.residual < 1.5e-3
    assert np.all(np.asarray(ss.concentrations) > -1.0)


# What is not a run-away: a species the model itself takes below zero, from
# where it was. Each of these comes back as on main.

# Only X is measured. M, which X reads, comes to 1 from 0; N, which M drains, is
# left out by the mask, and goes below zero. The kept residual is 0 at the start.
DRAINED_BY_AN_INPUT = """model mk
  X = 0; M = 0; N = 0
  J1: -> M; 1
  J2: M -> ; M
  J3: -> X; M
  J4: X -> ; X
  J5: N -> ; M
end"""


def test_a_species_the_mask_leaves_out_below_zero_is_not_a_run_away():
    model = bngsim.Model.from_antimony_string(DRAINED_BY_AN_INPUT)
    ss = bngsim.Simulator(model, method="ode", codegen=False).steady_state(mask=["X"])
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=1e-6)
    assert ss.concentrations[1] == pytest.approx(1.0, rel=1e-6)


# X grows from beside its unstable root at 0 to 1; D, at its rest at the start,
# 1 or 0, follows X to its rest at 1 - 3 = -2 or -3. The march starts nearest a
# root.
LEAVES_AN_UNSTABLE_START = """model lg
  X = 1e-12; D = {d0}
  J0: -> X; k0
  J1: -> X; k1*X
  J2: X -> ; k2*X*X
  J3: -> D; kp
  J4: D -> ; kd*D + kx*X
  k0 = 1e-8; k1 = 1; k2 = 1; kp = {kp}; kd = 1; kx = 3
end"""


@pytest.mark.parametrize("d0", [1, 0])
@pytest.mark.parametrize("criterion", ["scaled", "residual"])
def test_a_species_driven_below_zero_from_its_start_is_not_a_run_away(criterion, d0):
    # Cut off by max_time short of the steady state: the march returns where it
    # got to, as on main, and not its start.
    text = LEAVES_AN_UNSTABLE_START.format(d0=d0, kp=d0)
    model = bngsim.Model.from_antimony_string(text)
    ss = bngsim.Simulator(model, method="ode", codegen=False).steady_state(
        max_time=30, criterion=criterion
    )
    x, d = ss.concentrations
    assert x == pytest.approx(1.0, rel=1e-3)
    assert d == pytest.approx(d0 - 3.0, rel=1e-3)


def _bounded_drain(pairs):
    # X' = Y' = -k0 - k·X·Y/(1 + X·Y): past zero, drained on at a bounded rate,
    # with no pole, to -1e7 by t = 1e6.
    lines = ["model sat"]
    for i in range(pairs):
        lines += [
            f"  X{i} = 1; Y{i} = 1",
            f"  A{i}: X{i} -> ; k0",
            f"  B{i}: Y{i} -> ; k0",
            f"  C{i}: X{i} + Y{i} -> ; k*X{i}*Y{i}/(1 + X{i}*Y{i})",
        ]
    return "\n".join([*lines, "  k0 = 1e-6; k = 10", "end"])


@pytest.mark.parametrize("pairs", [1, 300], ids=["2 species", "600 species"])
def test_a_bounded_run_away_returns_the_same_state_above_512_unknowns(pairs):
    # Above 512 unknowns there is no Newton step, and a run is taken on from the
    # state before it is polished. From a state the march ran away from, that
    # run ran away again, and its end came back (a species at -1e7).
    model = bngsim.Model.from_antimony_string(_bounded_drain(pairs))
    ss = bngsim.Simulator(model, method="ode", codegen=False).steady_state()
    assert not ss.converged
    assert np.min(ss.concentrations) > -1.0
