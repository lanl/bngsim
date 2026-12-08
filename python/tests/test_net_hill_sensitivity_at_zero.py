"""A legacy ``.net`` Hill law with 1 <= h < 2 at zero substrate (issue #1825).

The loader rewrites ``Hill Vmax Kh h`` into the function
``f = Vmax*S^(h-1)/(Kh^h + S^h)`` (under its zero guard, #1497), which the
reaction multiplies by S: the law is ``R = S*f = Vmax*S^h/(Kh^h + S^h)``. Its
slope is finite at S = 0 for every h >= 1,

    dR/dS = Vmax*h*Kh^h*S^(h-1)/(Kh^h + S^h)^2  ->  Vmax/Kh at h = 1, 0 above,

but the product rule reads it as ``f + (df/dS)*S``, and df/dS holds
``(h-1)*S^(h-2)``: infinite at S = 0 for 1 < h < 2 and ``0*inf`` at h = 1. So
``(df/dS)*S`` was NaN at S = 0, in the compiled Jacobian, the J*yS half of the
compiled sensitivity RHS and the interpreted Jacobian. At h = 1 the ``df/dh``
half failed the same way: ``df/dh`` holds ``S^(h-1)*log(S)``, -inf at S = 0,
times the S = 0 factor. Every sensitivity run from S = 0 stopped at its first
step (``CV_FIRST_SRHSFUNC_ERR``), and the self-check declined the analytical
Jacobian for the whole model: a plain run used differences, ``Model.jacobian``
at S = 0 fell back to dual numbers at h = 1 and raised for 1 < h < 2, and a
steady state at S = 0 refused its sensitivities.

Where a reaction's species factor is 0 both products are now read as 0: the
derivative of ``x*g(x)`` at x = 0 is g's value there, the rate is 0 all along a
species when another reactant is 0, and the rate is 0 for every parameter. The
rule is on the product, not on the Hill law, so a hand-written law of the same
shape is read the same way, and one whose factor is not 0 is not touched.

Oracles, named at each test: the closed forms above, a central difference of
two plain runs on the difference-quotient Jacobian at tight tolerances, the
conservation law S + P = kin*t, the closed-form solution where nothing makes
S, and the implicit function theorem at a steady state.
"""

from __future__ import annotations

import contextlib
import io
import shutil

import bngsim
import numpy as np
import pytest

# The loader says it rewrote a legacy Hill token, on every load here.
pytestmark = pytest.mark.filterwarnings("ignore:Legacy/deprecated BioNetGen .net rate law token")

_CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
# The sensitivity right-hand side and its J*yS are compiled C, the code that
# failed, so a sensitivity run needs a compiler.
needs_cc = pytest.mark.skipif(_CC is None, reason="no C compiler on PATH for the codegen leg")

VMAX, KH = 1.0, 2.0

# S made at kin from S0 and turned into P by the Hill law.
NET = """begin parameters
    1 {vmax} 1
    2 Kh 2
    3 h {h}
    4 kin {kin}
    5 S0 0
end parameters
begin species
    1 S() S0
    2 P() 0
end species
begin reactions
    1 1 2 Hill {vmax} Kh h
    2 0 1 kin
end reactions
"""

# The same with S and P each drained, so that S = P = 0 is a steady state at
# kin = 0 that the Jacobian is not singular at.
STEADY = """begin parameters
    1 Vmax 1
    2 Kh 2
    3 h {h}
    4 kin 0
    5 kdeg 1
    6 kdS 0.5
end parameters
begin species
    1 S() 0
    2 P() 0
end species
begin reactions
    1 1 2 Hill Vmax Kh h
    2 0 1 kin
    3 2 0 kdeg
    4 1 0 kdS
end reactions
"""

# A hand-written law of the same defect, not the loader's: f = k*S^(a-1), times S.
POWER = """begin parameters
    1 k 1
    2 a {a}
    3 kin 1
end parameters
begin species
    1 S() 0
    2 P() 0
end species
begin functions
    1 f() k*Sobs^(a-1)
end functions
begin reactions
    1 1 2 f
    2 0 1 kin
end reactions
begin groups
    1 Sobs 1
end groups
"""

# The same law on X + Y -> P, over the reactant {z} (1 for X, 2 for Y), which
# starts at 0 and is fed at kin; the other reactant starts at 1. The rate is
# k*Z^a*W, with W the other reactant.
TWO = """begin parameters
    1 k 1
    2 a {a}
    3 kin 1
end parameters
begin species
    1 X() {x0}
    2 Y() {y0}
    3 P() 0
end species
begin functions
    1 f() k*Zobs^(a-1)
end functions
begin reactions
    1 1,2 3 f
    2 0 {z} kin
end reactions
begin groups
    1 Zobs {z}
end groups
"""

# The law on S + S -> P: f = k*S^(a-2), so the rate is k*S^a over the
# reaction's own statistical factor, and its df/dS holds S^(a-3).
DIMER = """begin parameters
    1 k 1
    2 a {a}
    3 kin 1
end parameters
begin species
    1 S() 0
    2 P() 0
end species
begin functions
    1 f() k*Sobs^(a-2)
end functions
begin reactions
    1 1,1 2 f
    2 0 1 kin
end reactions
begin groups
    1 Sobs 1
end groups
"""

# A hand-written law of the guard's shape, on a reaction whose species factor
# is not S: 1 for "0 -> P", P for "P -> S".
GUARD = """begin parameters
    1 V 3
    2 h 1
end parameters
begin species
    1 S() 0
    2 P() {p0}
end species
begin functions
    1 f() if((Sobs > 0) or (h <= 0) or (h >= 1), V*Sobs^h, 0)
end functions
begin reactions
    1 {reactants} {products} f
end reactions
begin groups
    1 Sobs 1
end groups
"""

# 1 and the two ends of the open interval, and its middle.
FAILING_H = [1.0, 1.001, 1.5, 1.999]


def _model(tmp_path, h=1.0, *, kin=1, vmax="Vmax", text=NET, **fields):
    path = tmp_path / "m.net"
    path.write_text(text.format(h=h, kin=kin, vmax=vmax, **fields), encoding="utf-8")
    return bngsim.Model.from_net(str(path))


def _run(model, t_end=5.0, n_points=2, **kw):
    # rtol 1e-12: a run's own error is then about 1e-11 of a species.
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(model, "ode", **kw)
        return sim.run(t_span=(0.0, t_end), n_points=n_points, rtol=1e-12, atol=1e-14, timeout=120)


def _central(make, base, t_end, forward=()):
    """Central difference of the end state of plain runs, by each parameter in
    ``base`` moved by 1e-4 of itself. The runs use the difference-quotient
    Jacobian, so the oracle does not read the product rule under test.

    A parameter in ``forward`` sits at the edge of where its law is a number
    at 0 (below it the law's text reads inf*0), so it is moved up only, with
    the second-order one-sided difference (-3*y(p) + 4*y(p+e) - y(p+2e))/(2e):
    its truncation is e^2/3 of a third derivative, as small as the central
    one's."""
    columns = []
    for name, value in base.items():
        step = 1e-4 * value
        moves = (0.0, 1.0, 2.0) if name in forward else (1.0, -1.0)
        ends = []
        for m in moves:
            model = make()
            model.set_param(name, value + m * step)
            ends.append(np.asarray(_run(model, t_end, jacobian="fd").species)[-1])
        if name in forward:
            columns.append((-3 * ends[0] + 4 * ends[1] - ends[2]) / (2 * step))
        else:
            columns.append((ends[0] - ends[1]) / (2 * step))
    return np.column_stack(columns)


def _slope(s, h):
    """dR/dS of R = Vmax*S^h/(Kh^h + S^h), the law itself and not the product."""
    return VMAX * h * KH**h * s ** (h - 1) / (KH**h + s**h) ** 2


# ── The Jacobian ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("h", FAILING_H)
def test_the_jacobian_at_zero_is_the_laws_slope(tmp_path, h):
    """Oracle: the closed form. dR/dS at S = 0 is Vmax/Kh = 0.5 at h = 1 and 0
    for h > 1, so the column of S is (-slope, +slope). On main the analytical
    terms read NaN there and the self-check declined them: at h = 1
    Model.jacobian fell back to dual numbers, and for 1 < h < 2 it raised.

    Exact: at S = 0 the entry is f(0) alone, 1*0^0/(2 + 0) = 0.5 at h = 1 and
    1*0/2^h = 0 above, with no rounding in either."""
    J = _model(tmp_path, h, kin=0).jacobian([0.0, 0.0])
    assert J.source == "analytical"
    slope = VMAX / KH if h == 1.0 else 0.0
    assert np.asarray(J).tolist() == [[-slope, 0.0], [slope, 0.0]]


@pytest.mark.parametrize("h", [0.5, 1.0, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("s", [1e-100, 1e-12, 0.5, 40.0])
def test_the_jacobian_above_zero_is_the_laws_slope(tmp_path, h, s):
    """Oracle: the closed form dR/dS, at states from far below any a run holds
    to past the half-saturation. The species factor is S > 0 there, so the
    product is read as it was. On main the self-check, which reads the terms
    at the loaded state S = 0, declined them for the whole model at h = 1 and
    1.5, so those entries came from dual numbers (the same numbers to 1e-14,
    measured); they now come from the analytical terms. (Not lower than
    1e-100: at h = 0.5 the slope itself, 3.5e149 at S = 1e-300, is past what
    f' = S^(h-2) can hold, on main as here.)

    rtol 1e-10: the entry is f + S*f' = f*(h - h*S^h/(Kh^h + S^h)), which
    cancels to Kh^h/(Kh^h + S^h) of its terms: 1/8001 at S = 40, h = 3, so a
    few ulp of a term is about 2e-12 of the entry. Measured 1.9e-12 there."""
    J = _model(tmp_path, h, kin=0).jacobian([s, 0.0])
    assert J.source == "analytical"
    np.testing.assert_allclose(np.asarray(J)[:, 0], [-_slope(s, h), _slope(s, h)], rtol=1e-10)


@pytest.mark.parametrize("h", [1.0, 2.0, 3.0])
def test_the_jacobian_below_zero_is_unchanged_where_the_law_is_defined(tmp_path, h):
    """A step that overshoots 0 lands at S < 0, where the law at a whole h is
    still a number and so is its slope. Oracle: the closed form dR/dS there.
    The product is taken as 0 only where the factor is exactly 0, so S < 0
    reads it as before (-0.50050038 at h = 1; the f term by itself would be
    -0.5002501).

    rtol 1e-12: no cancellation at |S| = 1e-3, a few ulp of the entry."""
    s = -1e-3
    J = _model(tmp_path, h, kin=0).jacobian([s, 0.0])
    np.testing.assert_allclose(np.asarray(J)[:, 0], [-_slope(s, h), _slope(s, h)], rtol=1e-12)


@pytest.mark.parametrize("h", [2.0, 3.0])
def test_the_jacobian_at_zero_at_h_of_2_or_more_is_unchanged(tmp_path, h):
    """Oracle: the closed form, 0 at S = 0 for h > 1. At h >= 2 f' is finite at
    0 (Vmax/Kh^2 at h = 2), so main read the entry as f + 0*f' = 0 too."""
    J = _model(tmp_path, h, kin=0).jacobian([0.0, 0.0])
    assert J.source == "analytical"
    assert np.asarray(J)[:, 0].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("h", FAILING_H)
@pytest.mark.parametrize(
    "kw",
    [
        pytest.param({"codegen": False}, id="interpreted"),
        pytest.param({"codegen": True}, id="compiled", marks=needs_cc),
    ],
)
def test_a_plain_run_from_zero_keeps_its_analytical_jacobian(tmp_path, h, kw):
    """On main jacobian="analytical" was refused from S = 0 ("not available for
    this model") and the default fell back to differences without a word.
    Oracle: the same run on differences, which main ran. 1e-9: both runs are
    at rtol 1e-12, and the Jacobian only steers Newton, so they part by the
    runs' own error, about 1e-11 of S = 2.9. Measured 2.4e-12."""
    ends = [
        np.asarray(_run(_model(tmp_path, h), jacobian=j, **kw).species)[-1]
        for j in ("analytical", "fd")
    ]
    assert np.all(np.isfinite(ends[0]))
    np.testing.assert_allclose(ends[0], ends[1], rtol=0, atol=1e-9)


# ── Forward sensitivities from S = 0 ────────────────────────────────────────


@needs_cc
@pytest.mark.parametrize("h", [*FAILING_H, 0.5, 2.0, 3.0])
def test_forward_sensitivities_from_zero_with_an_influx(tmp_path, h):
    """The issue's run: S fed at kin = 1 from 0, sensitivities of S and P at
    t = 5 to Vmax, Kh, h and kin. On main every column failed at the first
    step for 1 <= h < 2; 0.5, 2 and 3 ran there and must not change.

    Two oracles. The Hill reaction only turns S into P, and only the influx
    makes either, so S + P = kin*t: the columns sum to 0 for Vmax, Kh and h and
    to t = 5 for kin. And each column against a central difference of two
    plain runs (at h = 1 the run below it is at h < 1, where the guard reads
    the function as 0 at S = 0: the law is the same there, 0).

    1e-6 on a column: the runs are at rtol 1e-12, an error of a few 1e-11 in
    S, which the relative step of 2e-4 turns into a few 1e-7 of a column; the
    truncation is step^2/6 of a third derivative, about 1e-9. Measured 1.9e-7
    at most (h = 2 and 3, as on main). The smallest column, dS/dh at h = 1.5,
    is 0.0143, so the bound is 7e-5 of it. 1e-8 on the sums: the
    sensitivities are integrated at the run's rtol and their errors cancel in
    the sum; measured 4e-14."""
    base = {"Vmax": VMAX, "Kh": KH, "h": h, "kin": 1.0}
    result = _run(_model(tmp_path, h), sensitivity_params=list(base))
    sens = np.asarray(result.sensitivities)[-1]  # rows S, P; columns as base
    assert np.all(np.isfinite(sens))
    np.testing.assert_allclose(sens.sum(axis=0), [0.0, 0.0, 0.0, 5.0], rtol=0, atol=1e-8)
    central = _central(lambda: _model(tmp_path, h), base, 5.0)
    np.testing.assert_allclose(sens, central, rtol=0, atol=1e-6)


@needs_cc
@pytest.mark.parametrize("h", FAILING_H)
def test_s_stays_at_zero_and_the_columns_are_the_closed_form(tmp_path, h):
    """Nothing makes S, so S = P = 0 for the whole run and the product rule is
    read at S = 0 on every step, not only the first, and with yS != 0. Oracle:
    the linearization at S = 0, which is exact there. d/dt of dS/dS0 is
    -R'(0)*dS/dS0, so

        dS(t)/dS0 = exp(-Vmax*t/Kh) at h = 1 (R'(0) = Vmax/Kh), 1 for h > 1,

    and dP/dS0 is 1 less that; and the columns of Vmax, Kh and h are 0, since
    R is 0 at S = 0 whatever they are. The column of S0 at h = 1 is the one
    that reads the f term the product rule keeps: with the whole entry read as
    0 it would be 1.

    1e-9: the column is integrated at rtol 1e-12 over 4 time units; measured
    1e-11. The zero columns are exactly 0."""
    names = ["S0", "Vmax", "Kh", "h"]
    result = _run(_model(tmp_path, h, kin=0), 4.0, n_points=3, sensitivity_params=names)
    t = np.asarray(result.time)
    assert np.asarray(result.species)[:, :2].tolist() == [[0.0, 0.0]] * 3
    sens = np.asarray(result.sensitivities)  # (time, species, parameter)
    kept = np.exp(-t * VMAX / KH) if h == 1.0 else np.ones_like(t)
    np.testing.assert_allclose(sens[:, 0, 0], kept, rtol=0, atol=1e-9)
    np.testing.assert_allclose(sens[:, 1, 0], 1.0 - kept, rtol=0, atol=1e-9)
    assert np.all(sens[:, :2, 1:] == 0.0)


@needs_cc
def test_an_h_moved_into_the_interval_after_load(tmp_path):
    """The product is read at the state and the parameters the run has, not
    as they were loaded: a model loaded at h = 2 and set to 1.5 gives the
    columns of one loaded at 1.5. Oracle: that other model's run, the same
    arithmetic. 1e-10: the two runs take the same steps (measured: equal to
    the bit)."""
    moved = _model(tmp_path, 2.0)
    moved.set_param("h", 1.5)
    names = ["Vmax", "h"]
    got = np.asarray(_run(moved, sensitivity_params=names).sensitivities)[-1]
    want = np.asarray(_run(_model(tmp_path, 1.5), sensitivity_params=names).sensitivities)[-1]
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)


@needs_cc
@pytest.mark.parametrize("h", [1.0, 1.5])
def test_a_constant_named_with_a_python_keyword(tmp_path, h):
    """A law with a constant named `lambda` is differentiated by SymPy, not by
    the native path; its products are read the same way. Oracle: the same
    model with that constant named Vmax. 1e-10: the same numbers through
    another printer's order of operations, in runs that take the same steps
    (measured 2e-14)."""
    got = np.asarray(
        _run(_model(tmp_path, h, vmax="lambda"), sensitivity_params=["lambda", "h"]).sensitivities
    )[-1]
    want = np.asarray(_run(_model(tmp_path, h), sensitivity_params=["Vmax", "h"]).sensitivities)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want[-1], rtol=0, atol=1e-10)


# ── A steady state at S = 0 ─────────────────────────────────────────────────


@needs_cc
@pytest.mark.parametrize("h", [1.0, 1.5])
def test_the_steady_state_columns_at_zero(tmp_path, h):
    """S and P each drained and nothing fed: the steady state is S = P = 0, and
    its Jacobian is not singular. Oracle: the implicit function theorem on
    0 = kin - R(S) - kdS*S, 0 = R(S) - kdeg*P at S = 0,

        dS*/dkin = 1/(R'(0) + kdS),   dP*/dkin = R'(0)*dS*/dkin/kdeg,

    so (1, 0.5) at h = 1 (R'(0) = 0.5, kdS = 0.5, kdeg = 1) and (2, 0) at
    h = 1.5; and dS*/dh = dP*/dh = 0, since R(0) is 0 at every h. On main the
    matrix was NaN and the columns were refused as a singular Jacobian's.

    1e-9: a 2 x 2 solve of entries that are exact at S = 0 (measured: exact)."""
    model = _model(tmp_path, h, text=STEADY)
    with contextlib.redirect_stderr(io.StringIO()):
        found = bngsim.Simulator(model, "ode").steady_state(sensitivity_params=["kin", "h"])
    assert found.converged
    assert np.asarray(found.concentrations).tolist() == [0.0, 0.0]
    slope = VMAX / KH if h == 1.0 else 0.0
    d_s = 1.0 / (slope + 0.5)
    columns = np.asarray(found.sensitivity)  # rows S, P; columns kin, h
    assert columns.shape == (2, 2)
    np.testing.assert_allclose(columns[:, 0], [d_s, slope * d_s / 1.0], rtol=0, atol=1e-9)
    assert columns[:, 1].tolist() == [0.0, 0.0]


# ── Laws that are not the loader's ──────────────────────────────────────────


@needs_cc
@pytest.mark.parametrize("a", [1.25, 1.5, 2.5])
def test_a_hand_written_power_law_from_zero(tmp_path, a):
    """``f() = k*Sobs^(a-1)`` on ``S -> P``, so the rate is k*S^a, fed from
    S = 0. Its df/dS holds S^(a-2), infinite at 0 for a < 2, so on main the
    sensitivity run stopped at its first step there and Model.jacobian at 0
    was NaN from dual numbers; at a = 2.5 it was finite and must not change.

    Oracles: the true slope of k*S^a at 0, which is 0 for a > 1 (exact); and
    each column against a central difference of two plain runs at t = 2.
    1e-6, as in the Hill test above (measured 6.5e-8, the a column at a = 1.5)."""
    J = _model(tmp_path, text=POWER, a=a).jacobian([0.0, 0.0])
    assert J.source == "analytical"
    assert np.asarray(J).tolist() == [[0.0, 0.0], [0.0, 0.0]]
    base = {"k": 1.0, "a": a}
    sens = np.asarray(
        _run(_model(tmp_path, text=POWER, a=a), 2.0, sensitivity_params=list(base)).sensitivities
    )[-1]
    assert np.all(np.isfinite(sens))
    central = _central(lambda: _model(tmp_path, text=POWER, a=a), base, 2.0)
    np.testing.assert_allclose(sens, central, rtol=0, atol=1e-6)


@needs_cc
@pytest.mark.parametrize("a", [1.0, 1.5])
@pytest.mark.parametrize("z", [1, 2], ids=["zero X", "zero Y"])
def test_a_law_on_two_reactants_from_zero(tmp_path, z, a):
    """The power law on X + Y -> P, over the reactant Z (X or Y) that starts
    at 0 and is fed; the other, W, starts at 1. The rate is k*Z^a*W, so the
    product with the reaction's factor X*Y is 0 through Z alone, and the zero
    test must read each reactant: over Y, the zero is the second of the two.
    On main the sensitivity run stopped at its first step for both a, and
    Model.jacobian there was NaN from dual numbers at a = 1.5.

    Oracles: the closed-form Jacobian at the start, whose column of Z is
    (-k*W, -k*W, k*W) at a = 1 and 0 for a > 1, and whose column of W is
    k*Z^a = 0 (exact); and each column of the sensitivities to k, a and kin
    against a central difference of two plain runs at t = 2 (for a at 1, a
    one-sided one: below 1 the law's text reads inf*0 at Z = 0). 1e-6, as in
    the Hill test above (measured 1.7e-7, at a = 1; 2.7e-8 at a = 1.5)."""
    x0, y0 = (0.0, 1.0) if z == 1 else (1.0, 0.0)

    def make():
        return _model(tmp_path, text=TWO, a=a, z=z, x0=x0, y0=y0)

    J = make().jacobian([x0, y0, 0.0])
    assert J.source == "analytical"
    slope = 1.0 if a == 1.0 else 0.0
    want = np.zeros((3, 3))
    want[:, z - 1] = [-slope, -slope, slope]
    assert np.asarray(J).tolist() == want.tolist()
    base = {"k": 1.0, "a": a, "kin": 1.0}
    edge = ("a",) if a == 1.0 else ()
    sens = np.asarray(_run(make(), 2.0, sensitivity_params=list(base)).sensitivities)[-1]
    assert np.all(np.isfinite(sens))
    np.testing.assert_allclose(sens, _central(make, base, 2.0, edge), rtol=0, atol=1e-6)


@needs_cc
@pytest.mark.parametrize("a", [2.0, 2.5])
def test_a_dimer_law_from_zero(tmp_path, a):
    """The power law on S + S -> P, f = k*S^(a-2): the reactant factor is S
    to the power 2, and df/dS holds S^(a-3), 0*inf at S = 0 for a = 2 and
    infinite for 2 < a < 3. On main the sensitivity run stopped at its first
    step, and Model.jacobian at 0 was NaN from dual numbers at a = 2.5.

    Oracles: the slope of a rate in S^a at 0, which is 0 for a > 1 (exact);
    and each column of the sensitivities to k, a and kin against a central
    difference of two plain runs at t = 2 (for a at 2, a one-sided one: below
    2 the law's text reads inf*0 at S = 0). 1e-6, as above (measured 8.8e-8,
    at a = 2)."""

    def make():
        return _model(tmp_path, text=DIMER, a=a)

    J = make().jacobian([0.0, 0.0])
    assert J.source == "analytical"
    assert np.asarray(J).tolist() == [[0.0, 0.0], [0.0, 0.0]]
    base = {"k": 1.0, "a": a, "kin": 1.0}
    edge = ("a",) if a == 2.0 else ()
    sens = np.asarray(_run(make(), 2.0, sensitivity_params=list(base)).sensitivities)[-1]
    assert np.all(np.isfinite(sens))
    np.testing.assert_allclose(sens, _central(make, base, 2.0, edge), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("reactants", "products", "p0", "want"),
    [
        pytest.param(0, 2, 0.0, [[0.0, 0.0], [3.0, 0.0]], id="0 -> P"),
        pytest.param(2, 1, 2.0, [[6.0, 0.0], [-6.0, 0.0]], id="P -> S at P = 2"),
    ],
)
def test_a_guard_shaped_law_off_its_own_species_is_unchanged(
    tmp_path, reactants, products, p0, want
):
    """The guard's text, ``if((Sobs > 0) or ..., V*Sobs^h, 0)``, written by
    hand on a reaction whose species factor is not S (1 for 0 -> P, and P = 2
    for P -> S). The factor is not 0, so the product is read as it was. Oracle:
    the closed form at S = 0, h = 1, V = 3: df/dS = V*h*S^(h-1) = 3, times the
    factor 1 or 2, and f(0) = 0 for the column of P. Exact: a product of small
    integers. Main read these the same."""
    model = _model(tmp_path, text=GUARD, reactants=reactants, products=products, p0=p0)
    J = model.jacobian([0.0, p0])
    assert J.source == "analytical"
    assert np.asarray(J).tolist() == want
