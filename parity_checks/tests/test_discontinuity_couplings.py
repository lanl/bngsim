"""The discontinuity suite's clock couplings and multi-species residuals (issue
#1915, part 2). The couplings' rows are checked to hold u's rate at 1 and its
crossing at t = 25 while the clock's share moves; each closed form is checked
against its spec integrated branch by branch, and the residuals' columns against
finite differences of their own species."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _branchwise import Branchwise
from _cases import BY_NAME
from _cases import coupling as K
from _reference import window_peak

SPAN = (0.0, 30.0)
COUPLINGS = (
    "coupling_window",
    "coupling_triangle",
    "coupling_sawtooth",
    "coupling_gauss",
    "coupling_step",
)
RESIDUALS = ("residual_diff", "residual_product", "residual_sum", "residual_feedback")


@pytest.mark.parametrize("name", COUPLINGS)
def test_every_coupling_row_holds_the_rate_at_one_and_moves_only_the_clock_s_share(name):
    case = BY_NAME[name]
    shares = set()
    for row in case.rows():
        p = case.values(row)
        r = p["a"] - p["b"] * p["k_clock"]
        assert r == pytest.approx(1.0, rel=1e-15)
        assert p["c"] == pytest.approx(25.0, rel=1e-15)
        shares.add(round(-p["b"] * p["k_clock"] / r, 12))
    assert {-1.0, -0.01, 2.0} <= shares
    if name != "coupling_gauss":
        assert set(K.PHI) <= shares
        assert len(case.reference.crossings(case.values(()), SPAN)) >= 1


def test_a_share_names_the_row_it_builds():
    assert K.share(-1.0) == {"a": 2.0, "b": 0.5}
    assert K.share(2.0) == {"a": -1.0, "b": -1.0}
    assert K.share(0.1, k_clock=8.0) == {"a": 0.9, "b": -0.0125, "k_clock": 8.0}


def _agrees_branchwise(case, row, cols=None):
    values = case.values(tuple(sorted(row.items())))
    cf = case.reference
    cross = cf.crossings(values, SPAN)
    cols = case.axes.sens[-1] if cols is None else cols
    bw = Branchwise(case.spec, expect=len(cross))
    np.testing.assert_allclose(bw.crossings(values, SPAN), cross, rtol=1e-13)
    t = np.array(sorted(set(np.linspace(*SPAN, 31)) | {float(c) for c in cross}))
    a = bw.solve(values, SPAN, t, case.observe, cols)
    b = cf.solve(values, SPAN, t, case.observe, cols)
    wp = dict(
        zip(("species", "sens"), window_peak(cf, values, SPAN, case.observe, cols), strict=True)
    )
    for side in ("species", "species_left", "sens", "sens_left"):
        x, y = getattr(a, side).lo, getattr(b, side).lo
        peak = np.maximum(np.maximum(np.abs(x), np.abs(y)).max(axis=0), wp[side.split("_")[0]])
        np.testing.assert_array_less(np.abs(x - y).max(axis=0), 1e-12 * peak + 1e-20, err_msg=side)


#: Pulses 4 wide, as #1914's branch-by-branch rows are: a Taylor method at 30
#: digits through a pulse 0.003 wide costs gigabytes, and the closed form's
#: width is a parameter like any other.
COUPLING_ROWS = [
    (name, K.share(phi, **({} if name == "coupling_step" else {"w": 4.0}), **extra))
    for name in ("coupling_window", "coupling_triangle", "coupling_sawtooth", "coupling_step")
    for phi, extra in ((-1.0, {}), (2.0, {}), (-0.01, {}), (0.1, {"k_clock": 8.0}))
] + [("coupling_gauss", K.share(phi, w=4.0)) for phi in (-1.0, 2.0, -0.01)]


@pytest.mark.parametrize(("name", "row"), COUPLING_ROWS, ids=[f"{n}{r}" for n, r in COUPLING_ROWS])
def test_each_coupling_closed_form_agrees_with_its_spec_integrated_branch_by_branch(name, row):
    _agrees_branchwise(BY_NAME[name], row)


RESIDUAL_ROWS = [(name, dict(row)) for name in RESIDUALS for row in BY_NAME[name].rows()]


@pytest.mark.parametrize(("name", "row"), RESIDUAL_ROWS, ids=[f"{n}{r}" for n, r in RESIDUAL_ROWS])
def test_each_residual_closed_form_agrees_with_its_spec_integrated_branch_by_branch(name, row):
    _agrees_branchwise(BY_NAME[name], row)


def _times(cf, p, n=61):
    cross = np.asarray(cf.crossings(p, SPAN), float)
    t = np.linspace(*SPAN, n)
    near = np.min(np.abs(t[:, None] - cross[None, :]), axis=1)
    return t[near > 2e-3]


@pytest.mark.parametrize(("name", "row"), RESIDUAL_ROWS, ids=[f"{n}{r}" for n, r in RESIDUAL_ROWS])
def test_each_residual_column_is_the_derivative_of_its_species(name, row):
    """Central differences with a step of 1e-5 of each parameter, against each
    column's own size (to 1e-5: a sign or a factor written wrongly fails, and
    the branch-by-branch check holds the columns to 1e-12), with a floor of
    1e-12 of the species' size over the step: Y = 10 - X, and the columns of a
    species that has decayed to 1e-11 are past what a difference resolves."""
    case = BY_NAME[name]
    cf, p = case.reference, case.values(tuple(sorted(row.items())))
    t = _times(cf, p)
    x, got = cf.fn(dict(p), t, "right")
    for q in case.axes.sens[-1]:
        h = 1e-5 * abs(p[q])
        xu = cf.fn(dict(p, **{q: p[q] + h}), t, "right")[0]
        xd = cf.fn(dict(p, **{q: p[q] - h}), t, "right")[0]
        for s in x:
            fd = (np.asarray(xu[s]) - np.asarray(xd[s])) / (2 * h)
            col = np.broadcast_to(np.asarray(got[(s, q)], float), t.shape)
            floor = 1e-12 * float(np.abs(x[s]).max()) / h
            np.testing.assert_allclose(
                col, fd, rtol=0, atol=1e-5 * np.abs(fd).max() + floor, err_msg=f"d{s}/d{q}"
            )


def test_the_sum_s_crossing_is_a_root_of_the_sum():
    case = BY_NAME["residual_sum"]
    for row in case.rows():
        p = case.values(row)
        (ts,) = case.reference.crossings(p, SPAN)
        S = sum(p[f"a{i}"] * math.exp(-p[f"kd{i}"] * ts) for i in range(1, 6))
        assert pytest.approx(p["th"], rel=1e-14) == S


def test_a_residual_crossing_moves_with_every_parameter_its_surface_reads():
    """The columns of the surface's parameters are nonzero past the crossing,
    so the jump's saltation term is what each case judges."""
    for name in RESIDUALS:
        case = BY_NAME[name]
        p = case.values(())
        (ts,) = case.reference.crossings(p, SPAN)
        x, cols = case.reference.fn(p, np.asarray([ts + 1.0]), "right")
        obs = "A()" if name == "residual_feedback" else "X()"
        moved = [q for q in case.axes.sens[-1] if abs(float(cols[(obs, q)][0])) > 1e-6]
        assert len(moved) >= 3, (name, moved)


@pytest.mark.parametrize("phi", (-1.0, 2.0, -0.01, 0.3))
def test_the_coupled_step_s_columns_are_the_derivatives_of_its_species(phi):
    """level_step("coupled") at four shares, every column (a and b too), by central
    differences away from the step: #1914's test runs its time and clock spellings."""
    case = BY_NAME["coupling_step"]
    cf, p = case.reference, case.values(tuple(sorted(K.share(phi).items())))
    t = _times(cf, p)
    x, got = cf.fn(dict(p), t, "right")
    for q in ("k0", "k1", "k_clock", "c", "a", "b"):
        h = 1e-6 * max(abs(p[q]), 1e-2)
        xu = cf.fn(dict(p, **{q: p[q] + h}), t, "right")[0]
        xd = cf.fn(dict(p, **{q: p[q] - h}), t, "right")[0]
        for s in x:
            fd = (np.asarray(xu[s]) - np.asarray(xd[s])) / (2 * h)
            col = np.broadcast_to(np.asarray(got[(s, q)], float), t.shape)
            scale = float(np.abs(fd).max())
            if scale == 0:
                assert np.abs(col).max() <= 1e-12, f"d{s}/d{q} should be 0"
                continue
            np.testing.assert_allclose(col, fd, rtol=0, atol=1e-5 * scale, err_msg=f"d{s}/d{q}")
