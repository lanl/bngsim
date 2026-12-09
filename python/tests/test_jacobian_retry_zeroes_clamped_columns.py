"""A plain run's closed-form Jacobian has no slope in a slot its retry read at 0.

Where the closed-form Jacobian comes back non-finite (a fractional power of a
species a hair below 0), GH #135 fills it again at the state with that species
read at 0, and #1661 narrowed which slots that is. The flow the run integrates
there, f at the clamped state, reads such a slot at 0 under any small change of
y, so it has no slope in that slot. J at the clamped state kept one, and CVODE's
corrector matrix then disagreed with the system it solved in that column (issue
#1466). Where the slope is stiff the corrector accepted iterates that had not
converged, with no error:

- S drained at a constant cs = 1e-7 beside S -> P at k4 = 1e6, with S^1.5 in
  another law. Once S crosses 0 the flow reads S at 0 in every law, so it is
  S' = -cs and P' = 0: S(3) = -3.0e-7 and P(3) = 1. The closed form kept -k4 in
  S's column and returned S(3) = -9.5e-9 and P(3) = 1 - 2.9e-7, 30 rtols off.
- A Michaelis-Menten sink, Vmax = 1, Km = 1e-12, fed at q1 = 0.99: S falls at
  0.01, reaches 0 near t = 100 and settles at q1 Km / (Vmax - q1) = 9.9e-11.
  The closed form kept Vmax/Km = 1e12 in S's column, followed the predictor
  down, and the run was refused at a pole (Km + S = 0) the solution never nears.

The retry now zeroes those columns in a plain run, which is what the difference
quotient, stepping each slot through the flat clamp, already gave. A
forward-sensitivity run keeps J's slope there (its sensitivity RHS reads its
columns at the clamped state with the slope kept, #1298 and #1300), so its
corrector matrix stays the one that system reads.

Oracles: the closed form of the flow the run integrates, the difference quotient
on the same run, and for the sensitivity run the steady state's derivative
d/dq1 [q1 Km / (Vmax - q1)].
"""

from __future__ import annotations

import shutil

import bngsim
import bngsim._codegen as cg
import numpy as np
import pytest

_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
_HAS_KLU = getattr(bngsim, "HAS_KLU", False)

# Every route the closed-form Jacobian takes: interpreted or compiled, dense or
# KLU. Each has its own retry (cvode_analytical_dense_jac, cvode_codegen_dense_jac,
# cvode_analytical_jac, cvode_codegen_sparse_jac).
_ROUTES = [
    pytest.param({"codegen": False}, id="interpreted-dense"),
    pytest.param(
        {"codegen": True},
        id="compiled-dense",
        marks=pytest.mark.skipif(_CC is None, reason="no C compiler on PATH"),
    ),
    pytest.param(
        {"codegen": False, "force_sparse_linear_solver": True},
        id="interpreted-klu",
        marks=pytest.mark.skipif(not _HAS_KLU, reason="KLU not compiled"),
    ),
    pytest.param(
        {"codegen": True, "force_sparse_linear_solver": True},
        id="compiled-klu",
        marks=pytest.mark.skipif(not _HAS_KLU or _CC is None, reason="KLU or C compiler missing"),
    ),
]

STIFF_DRAIN = """
model fast
  species S = 1, A = 1, P = 0;
  cs = 1e-7; k = 0.1; k4 = 1e6;
  J1: S -> ; cs;
  J2: A -> ; k*A*S^1.5;
  J4: S -> P; k4*S;
end
"""

MM_SINK = """
model m
  species S = 1, A = 1, P = 0;
  k = 0.1; Vmax = 1; Km = 1e-12; q1 = 0.99;
  J0: -> S; q1;
  J2: A -> ; k*A*S^1.5;
  J4: S -> P; Vmax*S/(Km + S);
end
"""


@pytest.fixture(autouse=True)
def _cold_codegen_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cg")


def _run(text, kw, *, jacobian="analytical", t_span, n_points, rtol, atol, **sim_kw):
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(text), method="ode", jacobian=jacobian, **kw, **sim_kw
    )
    result = sim.run(t_span=t_span, n_points=n_points, rtol=rtol, atol=atol)
    # The route the run took: a compiled case that fell back to the interpreter,
    # or a KLU case on the dense solver, would test another retry.
    assert (sim.codegen_backend != "exprtk") == kw["codegen"]
    assert (result.solver_stats["linear_solver"] == 1) == kw.get(
        "force_sparse_linear_solver", False
    )
    return result


def _col(result, name):
    return np.asarray(result.species, dtype=float)[:, list(result.species_names).index(name)]


@pytest.mark.parametrize("kw", _ROUTES)
def test_a_stiff_slope_in_a_slot_read_at_0_is_not_kept(kw):
    # S decays from 1 at k4 and crosses 0 at t0 = ln(1 + k4/cs)/k4 = 3.0e-5;
    # from there the flow is S' = -cs, P' = 0, so S(3) = -cs (3 - t0).
    result = _run(STIFF_DRAIN, kw, t_span=(0, 3), n_points=4, rtol=1e-8, atol=1e-12)
    s, p = _col(result, "S"), _col(result, "P")
    assert s[-1] == pytest.approx(-1e-7 * 3.0, rel=1e-3)
    assert abs(p[-1] - 1.0) < 1e-9


@pytest.mark.parametrize("kw", _ROUTES)
def test_the_closed_form_takes_the_difference_quotients_steps(kw):
    # With J's slope kept the corrector failed 193 times and took 703 steps to
    # the difference quotient's 405 (main, interpreted dense). Its matrix now
    # agrees with the flow's, so the two take the same steps.
    closed = _run(STIFF_DRAIN, kw, t_span=(0, 3), n_points=4, rtol=1e-8, atol=1e-12)
    dq = _run(STIFF_DRAIN, kw, jacobian="fd", t_span=(0, 3), n_points=4, rtol=1e-8, atol=1e-12)
    assert closed.solver_stats["n_steps"] <= 1.2 * dq.solver_stats["n_steps"]
    np.testing.assert_allclose(_col(closed, "S"), _col(dq, "S"), rtol=1e-4, atol=1e-12)


@pytest.mark.parametrize("kw", _ROUTES)
def test_a_michaelis_menten_sink_settles_at_its_steady_state(kw):
    # Main refused this run at t = 100.9, at a pole of Vmax*S/(Km + S) the
    # solution never nears: S had followed the predictor down to -0.0093.
    result = _run(MM_SINK, kw, t_span=(0, 200), n_points=21, rtol=1e-6, atol=1e-12)
    s_star = 0.99 * 1e-12 / (1.0 - 0.99)
    s = _col(result, "S")
    np.testing.assert_allclose(s[12:], s_star, rtol=1e-4)  # t = 120 to 200
    # Mass balance: P = 1 + q1 t - S, so P(200) = 199.
    assert _col(result, "P")[-1] == pytest.approx(199.0, abs=1e-6)


@pytest.mark.skipif(_CC is None, reason="forward sensitivity needs a C compiler")
@pytest.mark.parametrize("method", ["staggered", "simultaneous"])
def test_a_sensitivity_run_keeps_its_own_corrector_matrix(method):
    # The sensitivity RHS reads its columns at the clamped state with J's slope
    # kept, so the corrector's matrix keeps it too. The column at the steady
    # state: dS*/dq1 = Km Vmax / (Vmax - q1)^2 = 1e-8.
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(MM_SINK),
        method="ode",
        jacobian="analytical",
        sensitivity_params=["q1"],
        sensitivity_method=method,
    )
    result = sim.run(t_span=(0, 200), n_points=21, rtol=1e-6, atol=1e-12)
    names = list(result.species_names)
    ds_dq1 = np.asarray(result.sensitivities)[-1, names.index("S"), 0]
    assert ds_dq1 == pytest.approx(1e-12 / (1.0 - 0.99) ** 2, rel=1e-2)
