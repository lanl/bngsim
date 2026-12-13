"""Lock the shared cross-engine comparison protocol (`_core/differ.py`).

`differ.deterministic_verdict` / `ensemble_verdict` are the verdict both parity
suites gate on (issue #69 worries about this protocol drifting), so each
contract below is anchored to an oracle, not to a frozen number:

deterministic_verdict
  * identical arrays pass with zero residual (the trivial floor)
  * a concentrated relative blow-up past the hard ceiling is a DIFF even when
    it is a vanishing fraction of cells (ceilings beat the budget)
  * a few soft cells within the fail-fraction budget are forgiven; one more
    than the budget allows is a DIFF (the budget boundary, parametrized)
  * an underflow-scale disagreement (both sides below the file-scale floor) is
    forgiven by the near-zero backstop
  * a cell where exactly one side is non-finite (NaN/inf vs a finite value) is
    an unconditional hard fail — the regression guard for the bug where the
    near-zero backstop silently forgave it — and so is a cell non-finite on
    both sides but differently (inf vs -inf, NaN vs an infinity; issue #2304)
  * both-NaN is a zero-diff pass, and so is the same signed infinity on both
    sides (issue #2304)
  * the verdict is invariant under a positive global rescaling of both inputs
    (metamorphic: the protocol is scale-aware), and `forgive_mask` only ever
    loosens (superset property)
  * a shape mismatch raises
  * the movement gate (issue #873): a frozen engine, and a 4% error on one
    species, fail where a clamped reservoir, a nearly constant one or a large
    baseline sets the scale; an engine that agrees passes in each, and so does
    0.9% of every species; a reference where nothing moves is ``no_signal``;
    the mirror image fails too (an engine that lets a clamped species drift,
    or makes one the reference never makes); the forgive mask still applies,
    and the rr/amici row comment carries the gate's numbers

ensemble_verdict
  * equal means pass; a sub-particle cell (one side floored to 0, the other a
    small nonzero with tiny SEM — the BIOMD2 class in miniature) is a DIFF
  * a difference within K SEM passes; the relative escape hatch passes a
    deterministic cell whose SEM has collapsed
  * a near-zero cell is skipped (counts as a pass)
  * one-side-NaN mean fails, both-NaN passes
  * a non-finite mean (issue #2304): the same blow-up on both sides passes its
    cell, any other fails its cell, and an infinite mean does not set the
    scale the finite cells are read against
  * the frac_pass>=0.99 gate is exact at the boundary (parametrized)
  * a shape mismatch raises
"""

from __future__ import annotations

import numpy as np
import pytest
from _core import differ


def _passed(a, b, **kw):
    v = differ.deterministic_verdict(np.asarray(a, float), np.asarray(b, float), **kw)
    return v["passed"], v


# --------------------------------------------------------------------------- #
# deterministic_verdict
# --------------------------------------------------------------------------- #
def test_identical_arrays_pass_with_zero_residual():
    """a == b ⇒ PASS, no failing cells, zero reported residual."""
    rng = np.random.default_rng(0)
    a = rng.uniform(1e-3, 10.0, size=(50, 6))
    ok, v = _passed(a, a.copy())
    assert ok
    assert v["n_fail"] == 0
    assert v["max_rel"] == 0.0 and v["max_abs"] == 0.0


def test_concentrated_relative_blowup_is_diff_despite_tiny_fraction():
    """One 20% divergence on a unit-magnitude cell is a DIFF.

    It is 1/500 of cells — far inside the fail-fraction budget — but the hard
    relative ceiling (0.05) is unconditional, so the budget cannot forgive it.
    Oracle: a concentrated real divergence must never be averaged away.
    """
    a = np.ones((100, 5))
    b = np.ones((100, 5))
    b[0, 0] = 1.2  # 16.7% relative on a magnitude-carrying cell
    ok, v = _passed(a, b)
    assert not ok
    assert v["n_hard_fail"] == 1
    assert v["max_rel"] == pytest.approx(0.2 / 1.2, rel=1e-6)


def _swinging(n_t=100, n_c=5):
    """Columns that each swing between -1 and 1. A 1% relative shift is then half
    a percent of the column's movement, inside MOVE_CEILING, so the magnitude
    gates decide; on a flat column the movement gate would (issue #873)."""
    t = np.linspace(0.0, 4.0 * np.pi, n_t)
    return np.column_stack([np.sin(t + k) for k in range(n_c)])


@pytest.mark.parametrize("n_soft", [3, 50, 300])
def test_subceiling_column_forgiven_regardless_of_count(n_soft):
    """A column whose worst divergence is a 1% relative shift (above REL_TOL=1e-4,
    below HARD_REL_CEILING=0.05) at its own peak scale never diverges past the
    ceiling, so the peak-relative significance gate forgives it OUTRIGHT — no
    matter how many of its cells trip the tight per-cell soft bar. This is the
    decayed-tail / integrator-noise class the gate was added for (rr_check forgives
    it on reldiv<0.05): an arbitrarily large fraction of sub-ceiling soft cells is
    not a divergence. (Before the gate this DIFFed once the soft fraction passed
    FAIL_FRAC_BUDGET — the behavior change this test pins.)

    The columns move (``_swinging``): a 1% blip on a column that is flat on the
    other side is a movement the other engine never made, which the movement
    gate fails whichever side it is on (issue #873)."""
    b = _swinging()
    a = b.copy()
    flat = b.reshape(-1)
    flat[:n_soft] *= 1.01  # 1% relative on a unit-magnitude column: < HARD_REL_CEILING
    ok, v = _passed(a, b)
    assert ok
    assert v["n_hard_fail"] == 0
    assert v["max_rel"] == 0.0  # nothing survives to the verdict


def test_budget_forgives_soft_cells_within_a_real_column():
    """The fail-fraction budget still forgives a few soft cells that coexist with
    a genuine (real) divergence in the same column. The column has one 10% hard
    cell (so it is a real divergence the gate does NOT forgive) plus n soft 1%
    cells. The model DIFFs either way (the hard cell), but the budget controls
    whether the soft cells are reported as forgiven vs counted — the budget
    bookkeeping the gate keeps. (On moving columns, as above; rows 12, 37 and 62
    are where column 0 is at +-1.)"""
    b = _swinging()
    a = b.copy()
    b[12, 0] *= 1.10  # hard: 9.1% of col peak > HARD_REL_CEILING → column is real
    b[37, 0] *= 1.01  # 2 soft cells (2/500 = 0.004 <= FAIL_FRAC_BUDGET)
    b[62, 0] *= 1.01
    ok, v = _passed(a, b)
    assert not ok  # the hard cell DIFFs regardless
    assert v["n_hard_fail"] == 1
    assert v["budget_forgiven"] == 2  # the 2 soft cells stay within budget


def test_near_zero_backstop_forgives_underflow_disagreement():
    """Two columns: a unit-magnitude one (sets the file scale ~1) and a column
    where both sides are ~1e-15 but differ by 2x. The tiny column is below the
    file-scale near-zero floor, so its (relatively huge) disagreement is
    underflow, not signal — forgiven. Oracle: sub-1e-12-of-scale noise is not a
    divergence."""
    a = np.array([[1.0, 1e-15], [1.0, 2e-15], [1.0, 3e-15]])
    b = np.array([[1.0, 2e-15], [1.0, 4e-15], [1.0, 6e-15]])
    ok, _ = _passed(a, b)
    assert ok


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_side_nonfinite_is_unconditional_hard_fail(bad):
    """A cell where exactly one engine produced NaN/inf while the other gave a
    finite value is an unambiguous divergence and must DIFF — regardless of
    magnitude. Regression guard: np.maximum collapses the cell's colmag to 0,
    so without an explicit guard the near-zero backstop forgives it and a real
    blow-up passes silently (the bug this test was written to catch)."""
    a = np.ones((5, 2))
    b = np.ones((5, 2))
    a[0, 0] = bad
    ok, v = _passed(a, b)
    assert not ok
    assert v["n_hard_fail"] >= 1


def test_both_nan_cell_is_a_pass():
    """Both engines NaN at the same cell ⇒ zero diff there, no fail."""
    a = np.ones((4, 2))
    b = np.ones((4, 2))
    a[1, 1] = b[1, 1] = np.nan
    ok, _ = _passed(a, b)
    assert ok


@pytest.mark.parametrize("c", [1.0, 1e3, 1e6])
def test_verdict_is_invariant_under_positive_rescaling(c):
    """Scaling both inputs by c>0 scales absd, the file scale, col_peak and
    colmag identically, so every per-cell tolerance term scales with the data:
    the pass/fail verdict is invariant. Metamorphic oracle for scale-awareness.
    Mixed case: mostly-agreeing with two 1%-soft cells and one 10%-hard cell."""
    a = np.ones((100, 5))
    b = np.ones((100, 5))
    b[0, 0] = 1.01
    b[1, 0] = 1.01
    b[2, 1] = 1.10  # hard
    base_ok, base = _passed(a, b)
    scaled_ok, scaled = _passed(c * a, c * b)
    assert scaled_ok is base_ok
    assert scaled["n_hard_fail"] == base["n_hard_fail"]


def test_decayed_tail_relative_divergence_is_forgiven():
    """A species that peaks at the file scale then decays to a tiny tail, where
    the two engines disagree RELATIVELY on that tail (per-cell reld ~0.9, hard
    under the old per-cell rule), is forgiven by the peak-relative gate:
    |a-b|/col_peak ≈ 1e-3 ≪ HARD_REL_CEILING — the tail is measured against the
    species' OWN peak, not its vanishing value. Oracle: a divergence below the
    species' dynamic range is integrator underflow, the artifact class the gate
    was added for (rr_check forgives it on reldiv<0.05)."""
    n = 50
    a = np.ones((n, 2))  # col1 = 1.0 sets the file scale; col0 peaks at 1.0
    a[10:, 0] = 1e-4  # col0 decays to a 1e-4 tail (peak stays 1.0)
    b = a.copy()
    b[10:, 0] = 1.1e-3  # tail disagrees: per-cell reld ≈ 0.91, |a-b|=1e-3=1e-3*peak
    ok, v = _passed(a, b)
    assert ok
    assert v["n_hard_fail"] == 0
    assert v["max_rel"] == 0.0


def test_significant_species_past_ceiling_still_fails():
    """A meaningful-magnitude species (signif > SIGNIF_FLOOR) that diverges past
    HARD_REL_CEILING at its own peak scale is a real divergence the gate must NOT
    forgive. col0 carries ~12% of the file scale (well above the 1e-3 floor) and
    disagrees ~17% at its peak — a hard fail, DIFF."""
    n = 50
    a = np.ones((n, 2))
    a[:, 1] = 10.0  # scale-setter: file peak = 10
    a[:, 0] = 1.0  # col0 peak ≈ 0.1*scale → signif ≈ 0.1 ≫ SIGNIF_FLOOR
    b = a.copy()
    b[5, 0] = 1.2  # 0.2/1.2 = 16.7% of col0 peak > HARD_REL_CEILING
    ok, v = _passed(a, b)
    assert not ok
    assert v["n_hard_fail"] == 1
    assert v["max_rel"] == pytest.approx(0.2 / 1.2, rel=1e-6)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_one_side_nonfinite_on_subsignificance_column_is_still_hard(bad):
    """A one-side-non-finite cell is an unconditional hard fail even when its
    column is far below the dynamic range (signif ≪ SIGNIF_FLOOR): a blow-up on
    one engine is never forgiven by the significance gate. Regression guard that
    the dynamic-range forgiveness explicitly excludes a non-finite disagreement."""
    n = 20
    a = np.ones((n, 2))
    a[:, 1] = 1e6  # scale-setter: file peak = 1e6
    a[:, 0] = 1e-3  # col0 ≈ 1e-9 of scale → sub-significant
    b = a.copy()
    b[0, 0] = bad  # one engine blows up on the sub-significance column
    ok, v = _passed(a, b)
    assert not ok
    assert v["n_hard_fail"] >= 1


def test_forgive_mask_only_loosens():
    """forgive_mask forgives cells *before* the gate/budget, so masking a genuine
    divergence can only flip DIFF→PASS, never the reverse. Here one 10% cell on a
    significant column is a real divergence (DIFF); masking it → PASS. Confirms
    omitting the mask (rr_parity passes None) is strictly tighter."""
    a = np.ones((100, 5))
    b = np.ones((100, 5))
    b[0, 0] = 1.10  # real: column diverges past HARD_REL_CEILING at its own peak
    assert not _passed(a, b)[0]  # DIFF
    mask = np.zeros((100, 5), dtype=bool)
    mask[0, 0] = True
    assert _passed(a, b, forgive_mask=mask)[0]  # forgiven → PASS


def test_deterministic_shape_mismatch_raises():
    with pytest.raises(ValueError):
        differ.deterministic_verdict(np.ones((3, 2)), np.ones((3, 3)))


# --------------------------------------------------------------------------- #
# ensemble_verdict
# --------------------------------------------------------------------------- #
def _ens(ma, sa, mb, sb):
    return differ.ensemble_verdict(
        np.asarray(ma, float),
        np.asarray(sa, float),
        np.asarray(mb, float),
        np.asarray(sb, float),
    )


def test_ensemble_equal_means_pass():
    """Identical ensemble means ⇒ every cell passes the K-sigma test."""
    rng = np.random.default_rng(1)
    m = rng.uniform(1.0, 100.0, size=(20, 4))
    s = np.full_like(m, 0.5)
    v = _ens(m, s, m.copy(), s.copy())
    assert v["passed"] and v["frac_pass"] == 1.0


def test_ensemble_sub_particle_cell_is_diff():
    """The BIOMD2 sub-particle class in miniature: bngsim floors to 0, RR keeps
    a small nonzero value with a tiny SEM. The mean difference is many SEM and
    far above the relative escape hatch, so the cell fails and frac_pass < 0.99.
    Oracle: a 0-vs-nonzero ensemble split is a genuine ensemble divergence."""
    mean_a = np.zeros((10, 3))
    mean_b = np.full((10, 3), 1e-5)
    sem = np.full((10, 3), 1e-9)
    v = _ens(mean_a, sem, mean_b, sem)
    assert not v["passed"]
    assert v["frac_pass"] == 0.0
    assert np.isinf(v["max_z"]) or v["max_z"] > 100


def test_ensemble_within_k_sigma_passes():
    """Means differing by 2 combined SEM pass at K=3. se = sqrt(sa²+sb²)."""
    mean_a = np.full((5, 2), 10.0)
    sa = sb = np.full((5, 2), 1.0)
    se = np.sqrt(sa**2 + sb**2)
    mean_b = mean_a + 2.0 * se  # 2 sigma < K=3
    v = _ens(mean_a, sa, mean_b, sb)
    assert v["passed"]


def test_ensemble_k_for_scales_with_sqrt_n():
    """Effect-size-preserving gate (GH #190): K = ENSEMBLE_K·sqrt(N/base), unchanged
    at the calibration N, 2× at 4× the replicates, sqrt(10)× at 10×."""
    assert differ.ensemble_k_for(differ.ENSEMBLE_K_BASE_N) == pytest.approx(differ.ENSEMBLE_K)
    assert differ.ensemble_k_for(4 * differ.ENSEMBLE_K_BASE_N) == pytest.approx(
        2.0 * differ.ENSEMBLE_K
    )
    assert differ.ensemble_k_for(100) == pytest.approx(
        differ.ENSEMBLE_K * (100 / differ.ENSEMBLE_K_BASE_N) ** 0.5
    )


def test_ensemble_verdict_honors_scaled_k():
    """A 5σ difference FAILS at the base K=3 but PASSES at the N=100 gate (K≈9.49):
    more replicates sharpen precision without flagging the same meaningful diff."""
    mean_a = np.full((5, 2), 10.0)
    sa = sb = np.full((5, 2), 1.0)
    se = np.sqrt(sa**2 + sb**2)
    mean_b = mean_a + 5.0 * se
    assert not differ.ensemble_verdict(mean_a, sa, mean_b, sb)["passed"]
    scaled = differ.ensemble_verdict(mean_a, sa, mean_b, sb, k=differ.ensemble_k_for(100))
    assert scaled["passed"]
    assert scaled["k"] == pytest.approx(differ.ensemble_k_for(100))


def test_ensemble_relative_escape_hatch_passes_collapsed_sem():
    """A near-deterministic cell (SEM → 0) whose means differ by < REL_TOL is
    passed by the relative escape hatch, even though the sigma test alone would
    reject any nonzero difference at zero SEM. Oracle: effectively-deterministic
    agreement should not be punished for having no sampling spread."""
    mean_a = np.full((5, 2), 1.0)
    mean_b = np.full((5, 2), 1.0 + 5e-5)  # 5e-5 < REL_TOL (1e-4)
    zero = np.zeros((5, 2))
    v = _ens(mean_a, zero, mean_b, zero)
    assert v["passed"]


def test_ensemble_near_zero_cell_is_skipped():
    """A cell where both means are below NEAR_ZERO_REL*scale is skipped (treated
    as a pass): with one O(100) cell setting the scale, an O(1e-9*scale) cell
    that disagrees does not drag frac_pass down."""
    mean_a = np.array([[100.0, 1e-8]])
    mean_b = np.array([[100.0, 5e-8]])  # tiny cell disagrees 5x, but near-zero
    sem = np.array([[1.0, 1e-12]])
    v = _ens(mean_a, sem, mean_b, sem)
    assert v["passed"] and v["frac_pass"] == 1.0


def test_ensemble_one_side_nan_fails_both_nan_passes():
    """One-side-NaN mean is a fail; both-NaN is a pass (the cells are aligned
    missing values, not a divergence)."""
    mean_a = np.array([[1.0, np.nan], [1.0, 1.0]])
    mean_b = np.array([[1.0, 2.0], [1.0, 1.0]])
    sem = np.full((2, 2), 0.1)
    assert not _ens(mean_a, sem, mean_b, sem)["passed"]
    mean_a2 = np.array([[1.0, np.nan]])
    mean_b2 = np.array([[1.0, np.nan]])
    assert _ens(mean_a2, np.full((1, 2), 0.1), mean_b2, np.full((1, 2), 0.1))["passed"]


@pytest.mark.parametrize(
    "n_fail, expect_pass",
    [
        (1, True),  # 99/100 pass = 0.99 == ENSEMBLE_PASS_FRAC → PASS
        (2, False),  # 98/100 = 0.98 < 0.99 → DIFF
    ],
)
def test_ensemble_frac_pass_gate_boundary(n_fail, expect_pass):
    """The model passes iff >= 99% of cells pass. 100 cells ⇒ the gate sits
    between 1 and 2 failing cells. Failing cells are a 0-vs-nonzero split."""
    n = 100
    mean_a = np.full((n, 1), 5.0)
    mean_b = np.full((n, 1), 5.0)
    sem = np.full((n, 1), 0.01)
    mean_b[:n_fail, 0] = 50.0  # gross, many-sigma, not near-zero, not rel-ok
    v = _ens(mean_a, sem, mean_b, sem)
    assert v["passed"] is expect_pass
    assert v["frac_pass"] == pytest.approx((n - n_fail) / n)


def test_ensemble_shape_mismatch_raises():
    with pytest.raises(ValueError):
        differ.ensemble_verdict(np.ones((3, 2)), np.ones((3, 2)), np.ones((3, 2)), np.ones((3, 3)))


# --------------------------------------------------------------------------- #
# The movement gate (issue #873)
# --------------------------------------------------------------------------- #
def _trajectory(n=121, *, reservoir=None, baseline=0.0):
    """A reference with a substrate decaying from 6e5, a product rising to it,
    and optionally a reservoir column and a large baseline under the moving ones:
    the shapes of #873's three mechanisms."""
    t = np.linspace(0.0, 3600.0, n)
    s = 6.022e5 * np.exp(-t / 900.0)
    cols = [baseline + s, baseline + (6.022e5 - s), baseline + 514.0 * (1 - np.exp(-t / 300.0))]
    if reservoir is not None:
        cols.append(reservoir(t))
    return np.column_stack(cols)


_MECHANISMS = {
    # (a) a clamped species sets the file scale (catalysis.bngl, $ATP = 6.022e8)
    "clamped": dict(reservoir=lambda t: np.full_like(t, 6.022e8)),
    # (b) a nearly constant unclamped one does (moves 1e-8 of its peak)
    "nearly-constant": dict(reservoir=lambda t: 6.022e8 * (1 - 1e-8 * t / 3600.0)),
    # (c) the moving species sit on a baseline 1e3 times what they move by:
    #     they move by 0.1% of their peak, never 5% of it
    "baseline": dict(baseline=6.022e8),
}


@pytest.mark.parametrize("shape", sorted(_MECHANISMS))
def test_a_frozen_engine_fails(shape):
    """An engine that never moves off the initial state. On catalysis.bngl the
    verdict was PASS with max_rel 0.0, 960 of 1210 cells past the per-cell
    tolerance."""
    ref = _trajectory(**_MECHANISMS[shape])
    frozen = np.tile(ref[0], (ref.shape[0], 1))
    ok, v = _passed(frozen, ref)
    assert not ok
    assert v["n_hard_fail"] > 0
    assert v["max_err_over_movement"] >= 0.5
    assert not v["no_signal"]


@pytest.mark.parametrize("shape", sorted(_MECHANISMS))
def test_a_four_percent_error_on_one_species_fails(shape):
    """One significant moving species 4% off throughout: 68% of such cases
    passed the corpus before the movement gate."""
    ref = _trajectory(**_MECHANISMS[shape])
    a = ref.copy()
    a[:, 1] = ref[:, 1] + 0.04 * (ref[:, 1] - ref[0, 1])
    assert not _passed(a, ref)[0]


@pytest.mark.parametrize("shape", sorted(_MECHANISMS))
def test_an_engine_that_agrees_passes(shape):
    """Control. 1e-6 of each column's movement, well inside the census p99
    (4.4e-5), passes in every shape."""
    ref = _trajectory(**_MECHANISMS[shape])
    span = ref.max(axis=0) - ref.min(axis=0)
    a = ref + 1e-6 * span * np.sin(np.arange(ref.shape[0]))[:, np.newaxis]
    ok, v = _passed(a, ref)
    assert ok
    assert v["max_err_over_movement"] == pytest.approx(1e-6, rel=1e-2)


def test_an_error_under_the_movement_ceiling_passes():
    """Control. Every species ×1.009 passed all 582 corpus references, and
    still does: 0.9% of a species that moves its whole peak."""
    t = np.linspace(0.0, 10.0, 101)
    ref = np.column_stack([1.0 - np.exp(-t), np.exp(-t)])
    ok, v = _passed(1.009 * ref, ref)
    assert ok
    assert v["max_err_over_movement"] < differ.MOVE_CEILING


def test_a_reference_that_does_not_move_is_no_signal():
    """Nothing moves (the 5 STATIC corpus models): a frozen engine is right,
    and the verdict says it could not have told otherwise."""
    ref = np.tile([6.022e8, 6.022e7, 6.022e5], (50, 1))
    ok, v = _passed(ref.copy(), ref)
    assert ok
    assert v["no_signal"]
    assert v["max_err_over_movement"] == 0.0


def test_the_movement_gate_is_invariant_under_positive_rescaling():
    """Metamorphic, as for the magnitude gates."""
    ref = _trajectory(**_MECHANISMS["clamped"])
    frozen = np.tile(ref[0], (ref.shape[0], 1))
    for c in (1e-6, 1.0, 1e6):
        assert not _passed(c * frozen, c * ref)[0]


def test_forgive_mask_forgives_a_movement_fail():
    """The step-shift mask still applies to cells the movement gate fails, and
    the #316 audit credits it with them.

    The reservoir at 100 keeps the 0.02 error under the absolute ceiling (1e-2 of
    the file peak) and the column under HARD_REL_CEILING, so the magnitude gates
    forgive the cell and only the movement gate fails it (2% of the range).
    Without the reservoir the cell is an absolute-ceiling breach, and the test
    would pass on main."""
    t = np.linspace(0.0, 10.0, 101)
    ref = np.column_stack([np.full_like(t, 100.0), 1.0 - np.exp(-t)])
    a = ref.copy()
    a[40, 1] += 0.02
    ok, v = _passed(a, ref)
    assert not ok
    assert v["n_hard_fail"] == 1
    mask = np.zeros(ref.shape, dtype=bool)
    mask[40, 1] = True
    ok, v = _passed(a, ref, forgive_mask=mask)
    assert ok
    assert v["passed_without_forgive"] is False
    assert v["n_forgive_rescued"] == 1


def test_an_engine_that_lets_a_clamped_species_drift_fails():
    """The mirror of a frozen engine: the reference holds the reservoir still and
    the engine lets it drift by 0.9% over the run. That is under HARD_REL_CEILING
    and the absolute ceiling, so the magnitude gates forgive it, and a gate that
    looked at the reference's movement alone would never see the column."""
    ref = _trajectory(**_MECHANISMS["clamped"])
    a = ref.copy()
    a[:, 3] *= 1.0 - 0.009 * np.linspace(0.0, 1.0, ref.shape[0])
    ok, v = _passed(a, ref)
    assert not ok
    assert v["max_err_over_movement"] >= 0.5


@pytest.mark.parametrize("shape", sorted(_MECHANISMS))
def test_an_engine_that_makes_a_species_the_reference_never_makes_fails(shape):
    """The reference never makes the last species; the engine makes 5e5 of it,
    under the significance bar of a 6e8 reservoir or baseline."""
    ref = _trajectory(**_MECHANISMS[shape])
    ref = np.column_stack([ref, np.zeros(ref.shape[0])])
    a = ref.copy()
    a[:, -1] = 5e5 * (1.0 - np.exp(-np.linspace(0.0, 12.0, ref.shape[0])))
    ok, v = _passed(a, ref)
    assert not ok
    assert v["max_err_over_movement"] >= 0.5


def test_nothing_moving_on_either_side_is_no_signal_but_still_judged():
    """``no_signal`` says the verdict could not see dynamics, not that it passed:
    two flat trajectories 10% apart still DIFF."""
    ref = np.tile([6.022e8, 6.022e5, 100.0], (50, 1))
    a = ref.copy()
    a[:, 1] *= 1.10
    ok, v = _passed(a, ref)
    assert not ok
    assert v["no_signal"]


@pytest.mark.parametrize("module", ["rr_run", "amici_run"])
def test_the_rr_and_amici_rows_carry_the_movement_numbers(module):
    """Both runners write ``differ.ode_row_comment``, so the amici rows say NO
    SIGNAL too (the matrices' humanize_comment reads it there)."""
    runner = pytest.importorskip(module)
    t = np.linspace(0.0, 10.0, 11)
    names = ["A", "B"]
    flat = np.tile([5.0, 7.0], (t.size, 1))
    comment = runner._compare_ode((t, flat, names), (t, flat.copy(), names))[2]
    assert comment.startswith("2 sp; fail 0/22 (hard 0, soft 0, forgiven 0); err/movement")
    assert "NO SIGNAL" in comment
    moving = np.column_stack([np.exp(-t), 1.0 - np.exp(-t)])
    comment = runner._compare_ode((t, moving, names), (t, moving.copy(), names))[2]
    assert "err/movement 0.0e+00" in comment
    assert "NO SIGNAL" not in comment


def _molar_trajectory(n=201):
    """BioModels in molar units: a species at 3e-5 that moves by 1e-8 sets the
    scale, and the one that moves its whole range sits at 9.3e-11, a hundred
    atol at rr_ode's 1e-12 (BIOMD0000000186 on rr_ode, in miniature)."""
    t = np.linspace(0.0, 100.0, n)
    return np.column_stack([3.1e-5 - 1e-8 * (1 - np.exp(-t / 10)), 9.3e-11 * (1 - np.exp(-t / 5))])


def test_a_few_atol_apart_cannot_fail_the_movement_gate():
    """4% of a 9.3e-11 species is 3.7e-12, 3.7 atol at 1e-12: two solvers that
    each hold their local error to atol land that far apart near zero
    (BIOMD0000000186/187 did, at 3.8 atol). Without ``atol`` the movement gate
    fails it (8 rr_ode PASSes flipped this way); with it, it passes, and the
    worst error over movement leaves the noise out."""
    ref = _molar_trajectory()
    a = ref.copy()
    a[:, 1] *= 1.04
    assert not _passed(a, ref)[0]
    ok, v = _passed(a, ref, atol=1e-12)
    assert ok
    assert v["max_err_over_movement"] < differ.MOVE_CEILING
    # Past MOVE_ATOL_FACTOR atol it is a divergence again.
    a[:, 1] = ref[:, 1] * 1.2  # 1.9e-11 apart: 19 atol
    assert not _passed(a, ref, atol=1e-12)[0]


def test_the_atol_floor_does_not_reopen_the_frozen_engine():
    """A frozen engine is off by the whole movement, which is far past atol on any
    species the solvers resolve."""
    ref = _trajectory(**_MECHANISMS["clamped"])
    frozen = np.tile(ref[0], (ref.shape[0], 1))
    ok, v = _passed(frozen, ref, atol=1e-8)
    assert not ok
    assert v["max_err_over_movement"] >= 0.5
    ref = _molar_trajectory()  # 9.3e-11 of movement: 93 atol at 1e-12
    frozen = np.tile(ref[0], (ref.shape[0], 1))
    assert not _passed(frozen, ref, atol=1e-12)[0]


# --------------------------------------------------------------------------- #
# How many columns the verdict judged (issue #1907)
# --------------------------------------------------------------------------- #
def _issue_1907_pair(small_scale=1.0, small_factor=1.0):
    """The issue's model: a species at 1e6 sets the file-wide scale, and one at 1e2
    (times ``small_scale``) is copied by the engine times ``small_factor``."""
    t = np.linspace(0.0, 100.0, 101)[:, None]
    big = 1e6 * (1.0 - np.exp(-t / 10.0))
    small = small_scale * 1e2 * (1.0 - np.exp(-t / 20.0))
    return np.hstack([big, small_factor * small]), np.hstack([big, small])


@pytest.mark.parametrize(
    "label, small_scale, small_factor, passed, judged",
    [
        # The small species peaks at 1e2*(1 - e^-5) = 99.3 (105.3 at 6% off), under
        # SIGNIF_FLOOR * 1e6*(1 - e^-10) = 1.0e3, and its range (the same 99.3 or
        # 105.3, from 0) is under 1e-3 of the large species' range (1.0e6): neither
        # gate holds it to its size, so 6% off and frozen both pass on 1 of 2.
        ("6% off", 1.0, 1.06, True, 1),
        ("never moves", 1.0, 0.0, True, 1),
        # At 1e4 times the size it peaks at 9.9e5, past the floor: judged, and 6%
        # off is past HARD_REL_CEILING (5%) of its peak, so it fails.
        ("control", 1e4, 1.06, False, 2),
    ],
)
def test_the_verdict_says_how_many_columns_it_judged(
    label, small_scale, small_factor, passed, judged
):
    """Issue #1907's reproduction: a PASS that held only the large species to its
    size says so, where before it read like one over both."""
    a, b = _issue_1907_pair(small_scale, small_factor)
    v = differ.deterministic_verdict(a, b, atol=1e-9)
    assert v["passed"] is passed
    assert v["n_cols"] == 2
    assert v["n_cols_judged"] == judged


def test_a_column_is_judged_by_its_size_or_by_its_movement():
    """Each gate counts on its own. A reservoir held at 1e6 never moves (range 0)
    but is the file-wide peak, so its size judges it; a species rising from 0 to
    1e2*(1 - e^-5) = 99.3 is under 1e-3 of that peak but is the only column that
    moves, so its range (99.3, past 1e-3 of the largest range, its own) judges it.
    Two of two, and the count is a real one: 6% off on the moving species is
    5.96 against a range of 105.3 (the engine's), 0.057 of it, past MOVE_CEILING
    (1e-2), and fails."""
    t = np.linspace(0.0, 100.0, 101)[:, None]
    reservoir = np.full_like(t, 1e6)
    rising = 1e2 * (1.0 - np.exp(-t / 20.0))
    ref = np.hstack([reservoir, rising])
    ok, v = _passed(ref.copy(), ref)
    assert ok
    assert (v["n_cols"], v["n_cols_judged"]) == (2, 2)
    ok, v = _passed(np.hstack([reservoir, 1.06 * rising]), ref)
    assert not ok
    assert (v["n_cols"], v["n_cols_judged"]) == (2, 2)


def test_the_row_comment_says_how_many_species_were_judged():
    """``ode_row_comment`` (the rr, amici and copasi rows) gives the count after
    the movement number. On the issue's 6% off: the small species fails 100 of its
    101 points (all but t = 0, where both are 0), all forgiven as under the
    floor, of 2 * 101 = 202 cells, and nothing is held to its movement."""
    a, b = _issue_1907_pair(small_factor=1.06)
    comment = differ.ode_row_comment(differ.deterministic_verdict(a, b, atol=1e-9), 2)
    assert comment == (
        "2 sp; fail 100/202 (hard 0, soft 0, forgiven 0); err/movement 0.0e+00; judged 1/2 sp"
    )


def test_the_bng_ode_comment_does_not_claim_species_it_did_not_judge(monkeypatch):
    """bng_parity's PASS comment said "across all N species" whatever the verdict
    held to its size. On the issue's 6% off it names the 1 of 2 it judged; on a
    run that judges both, it keeps the old sentence."""
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "bng_parity"))
    import bng_ode_run as bor

    a, b = _issue_1907_pair(small_factor=1.06)
    comment = bor._ode_comment(differ.deterministic_verdict(a, b, atol=1e-9), 2, multiseg=False)
    assert comment == (
        "Matches run_network within tolerance on the 1 of 2 species large enough to "
        "judge, full trajectory; the rest (1) were checked only for a non-finite value: "
        "each is under 0.001 of the largest species' peak and moves by under 0.0001 of "
        "its own peak or under 0.001 of the largest movement, or stays under the larger "
        "of 1e-12 and 1e-12 of the largest species' peak throughout; worst error 0.0e+00 "
        "of a species' movement."
    )
    a, b = _issue_1907_pair(small_scale=1e4)
    comment = bor._ode_comment(differ.deterministic_verdict(a, b, atol=1e-9), 2, multiseg=False)
    assert comment.startswith("Matches run_network within tolerance across all 2 species, ")


def _five_columns():
    """t on [0, 1], file peak 1e6, largest range 10:

    reservoir  constant 1e6  peak 1e6, the file peak: judged by size. Range 0.
    fast       10 t          peak 1e-5 of the file peak; range 10, the largest:
                             judged by movement.
    slow       t             peak 1e-6; range 1 = 0.1 of 10: judged by movement.
    creep      0.005 t       peak 5e-9; range 5e-4 of 10: neither.
    flat       constant 2    peak 2e-6; range 0: neither.

    Judged: 3 of 5, one by size alone and two by movement alone."""
    t = np.linspace(0.0, 1.0, 11)
    return np.column_stack([np.full_like(t, 1e6), 10.0 * t, t, 0.005 * t, np.full_like(t, 2.0)])


def test_the_judged_count_is_the_datas_whatever_is_forgiven():
    """The count says which columns could fail, not what was forgiven. Frozen at
    0, ``slow`` is off by its whole range (1, 0.1 of the largest) and fails; a
    mask over every cell, or an atol of 1 (so 10 atol covers every difference of
    ``slow``), forgives it. The count is 3 of 5 in all three."""
    ref = _five_columns()
    eng = ref.copy()
    eng[:, 2] = 0.0
    ok, v = _passed(eng, ref)
    assert not ok
    assert (v["n_cols_judged"], v["n_cols"]) == (3, 5)
    for kw in ({"forgive_mask": np.ones(ref.shape, bool)}, {"atol": 1.0}):
        ok, v = _passed(eng, ref, **kw)
        assert ok, kw
        assert (v["n_cols_judged"], v["n_cols"]) == (3, 5), kw


@pytest.mark.parametrize("small, judged", [(0.5, 1), (2.0, 2)])
def test_the_size_floor_brackets_the_count(small, judged):
    """Two constant columns, so nothing moves and only size can judge: the one at
    1000 (the file peak) always, the other only past SIGNIF_FLOOR of it, 1.0.
    0.5 is under it and 2.0 over it."""
    x = np.tile([1000.0, small], (5, 1))
    ok, v = _passed(x, x.copy())
    assert ok and v["no_signal"]
    assert (v["n_cols_judged"], v["n_cols"]) == (judged, 2)


@pytest.mark.parametrize("module", ["rr_run", "amici_run", "copasi_run"])
def test_each_runners_row_says_how_many_species_were_judged(module, monkeypatch):
    """The rr, AMICI and COPASI rows come from ``ode_row_comment``: on the issue's
    6% off they pass and say 1 of 2 (see
    ``test_the_verdict_says_how_many_columns_it_judged``)."""
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "copasi_parity"))
    runner = pytest.importorskip(module)
    a, b = _issue_1907_pair(small_factor=1.06)
    t = np.linspace(0.0, 100.0, 101)
    status, _value, comment = runner._compare_ode(
        (t, a, ["big", "small"]), (t, b, ["big", "small"]), atol=1e-9
    )[:3]
    assert status == "pass"
    assert "; judged 1/2 sp" in comment


def test_a_column_that_barely_moves_beside_its_own_peak_is_not_judged(monkeypatch):
    """Movement judges a column only if it moves, its range past REL_TOL (1e-4) of
    its own peak, as well as past SIGNIF_FLOOR of the largest movement. A + B <->
    C beside a pool at 1e9: C rises by 5(1 - e^-5) = 4.966, B falls by as much, and
    A, at 1e5, falls by as much too, the largest movement of all, but that is
    5.0e-5 of its own peak, so it does not move; at 1e-4 of the pool it is under
    the size floor too. The pool (size), B and C (movement) are judged: 3 of 4.
    6% off on A passes, and bng_parity's line says A moves by under 1e-4 of its
    own peak, not that it moves by under 1e-3 of the largest movement."""
    from pathlib import Path

    t = np.linspace(0.0, 1.0, 11)[:, None]
    c = 5.0 * (1.0 - np.exp(-5.0 * t))
    ref = np.hstack([np.full_like(t, 1e9), 1e5 - c, 5.0 - c + 1e-3, c])
    eng = ref.copy()
    eng[:, 1] *= 1.06
    ok, v = _passed(eng, ref)
    assert ok
    assert (v["n_cols_judged"], v["n_cols"]) == (3, 4)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "bng_parity"))
    import bng_ode_run as bor

    assert "moves by under 0.0001 of its own peak or under 0.001 of the largest" in (
        bor._ode_comment(v, 4, multiseg=False)
    )


def test_a_column_under_the_zero_floor_throughout_is_not_judged():
    """Every cell under the near-zero floor on both sides is forgiven as underflow
    and left out of the movement gate, so such a column cannot fail short of a
    non-finite disagreement, however large it is beside the file. Three species
    at 3e-13 to 5e-13 (sub-pM in molar units): the floor is max(1e-12, 1e-12 x
    5e-13) = 1e-12, over every cell. The engine frozen on one, at 0 on another and
    50% off on the third passes, judged 0 of 3; before, 3 of 3. A NaN on one side
    still fails, and that column, which can fail, is counted: 1 of 3."""
    t = np.linspace(0.0, 10.0, 21)[:, None]
    ref = np.hstack([3e-13 * np.exp(-t), 3e-13 * (1.0 - np.exp(-t)), np.full_like(t, 5e-13)])
    eng = ref.copy()
    eng[:, 0] = ref[0, 0]
    eng[:, 1] = 0.0
    eng[:, 2] *= 1.5
    ok, v = _passed(eng, ref)
    assert ok
    assert (v["n_cols_judged"], v["n_cols"]) == (0, 3)
    assert differ.ode_row_comment(v, 3).endswith("; judged 0/3 sp")
    eng[5, 1] = np.nan
    ok, v = _passed(eng, ref)
    assert not ok
    assert v["n_cols_judged"] == 1


@pytest.mark.parametrize(
    "peak, judged, passes",
    [
        # Beside a pool at 1e9 the floor is max(1e-12, 1e9 x 1e-12) = 1e-3.
        (9e-4, 1, True),  # every cell under 1e-3: underflow, so the engine at 0 passes
        (1.1e-3, 2, False),  # the late cells pass 1e-3: judged by movement, and 0 fails
    ],
)
def test_the_zero_floor_brackets_the_count(monkeypatch, peak, judged, passes):
    """A pool at 1e9 that never moves beside a species rising to `peak` (it is the
    only mover, so it is significant by movement); the engine has it at 0. The
    count goes up exactly where the error starts to fail."""
    from pathlib import Path

    t = np.linspace(0.0, 10.0, 21)[:, None]
    ref = np.hstack([np.full_like(t, 1e9), peak * (1.0 - np.exp(-t))])
    eng = ref.copy()
    eng[:, 1] = 0.0
    ok, v = _passed(eng, ref)
    assert ok is passes
    assert (v["n_cols_judged"], v["n_cols"]) == (judged, 2)
    if passes:
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "bng_parity"))
        import bng_ode_run as bor

        assert "or stays under the larger of 1e-12 and 1e-12 of the largest species' peak" in (
            bor._ode_comment(v, 2, multiseg=False)
        )


# --------------------------------------------------------------------------- #
# Non-finite cells (issue #2304)
# --------------------------------------------------------------------------- #
# The rule, from ``fingerprint.fingerprint_max_rel`` (issue #572): the same
# blow-up on both sides (both NaN, or the same signed infinity) is agreement, and
# any other cell touching a non-finite value is a divergence no tolerance covers.
_NAN, _INF = np.nan, np.inf
# The six ordered pairs non-finite on both sides that are not the same blow-up.
_TWO_SIDED = [
    (_INF, -_INF),
    (-_INF, _INF),
    (_NAN, _INF),
    (_INF, _NAN),
    (_NAN, -_INF),
    (-_INF, _NAN),
]
# The three that are.
_SAME = [(_NAN, _NAN), (_INF, _INF), (-_INF, -_INF)]


def _ids(pairs):
    return [f"{x}/{y}" for x, y in pairs]


def test_nonfinite_cells_sorts_every_pair_as_the_fingerprint_rule_does():
    """All 16 pairs of {1, NaN, inf, -inf}. Oracle 1, by hand: the three pairs on
    the diagonal other than 1/1 are the same blow-up, 1/1 is neither, and the 12
    others disagree. Oracle 2, an independent implementation: a one-stat
    fingerprint pair scores inf under ``fingerprint_max_rel`` exactly where the
    cell disagrees, and 0 elsewhere (the finite pair is equal)."""
    from _core import fingerprint

    vals = [1.0, _NAN, _INF, -_INF]
    a = np.array([[x for _ in vals] for x in vals])
    b = np.array([list(vals) for _ in vals])
    same, disagree = differ.nonfinite_cells(a, b)
    diag = np.eye(4, dtype=bool)
    finite_pair = np.zeros((4, 4), dtype=bool)
    finite_pair[0, 0] = True
    assert np.array_equal(same, diag & ~finite_pair)  # 3 cells
    assert np.array_equal(disagree, ~diag)  # 12 cells
    assert int(same.sum()) == 3 and int(disagree.sum()) == 12

    def fp(x):
        return {"n_time": 1, "vars": {"S": dict.fromkeys(("last", "min", "max", "mean"), x)}}

    for i, x in enumerate(vals):
        for j, y in enumerate(vals):
            score = fingerprint.fingerprint_max_rel(fp(x), fp(y))
            assert (score == np.inf) == bool(disagree[i, j]), (x, y)
            assert score in (0.0, np.inf)


def _pool_and_riser(pool: float = 1e3):
    """The issue's file: a pool at ``pool`` beside a species rising to 99.3 over
    11 points. Beside 1e3 the species is significant by magnitude (99.3 > 1e-3 x
    1e3); beside 1e6 it is not (99.3 < 1e-3 x 1e6 = 1e3)."""
    t = np.linspace(0.0, 1.0, 11)[:, None]
    return np.hstack([np.full_like(t, pool), 1e2 * (1.0 - np.exp(-5.0 * t))])


@pytest.mark.parametrize("pool", [1e3, 1e6])
@pytest.mark.parametrize("va, vb", _TWO_SIDED, ids=_ids(_TWO_SIDED))
def test_two_different_nonfinite_values_are_an_unconditional_hard_fail(va, vb, pool):
    """One cell non-finite on both sides, differently: a DIFF with exactly that
    one hard cell, whether or not its column is significant, and no forgive mask
    rescues it. Oracle: the fingerprint rule (two different blow-ups are a
    divergence); every other cell is identical, so the count is 1 by
    construction. Before #2304 the near-zero backstop forgave the cell, whose
    magnitude reads as 0, and the verdict passed."""
    a, b = _pool_and_riser(pool), _pool_and_riser(pool)
    a[-1, 1], b[-1, 1] = va, vb
    ok, v = _passed(a, b)
    assert not ok
    assert (v["n_hard_fail"], v["n_soft_fail"]) == (1, 0)
    assert v["max_abs"] == np.inf and v["max_rel"] == np.inf
    ok, v = _passed(a, b, forgive_mask=np.ones(a.shape, dtype=bool))
    assert not ok
    assert v["n_forgive_rescued"] == 0 and not v["passed_without_forgive"]


@pytest.mark.parametrize("va, vb", [(_INF, -_INF), (_NAN, _INF)], ids=["inf/-inf", "nan/inf"])
def test_a_column_of_different_nonfinite_values_throughout_fails_in_every_cell(va, vb):
    """A column non-finite on both sides at every point, differently. Its peak
    over finite cells is 0, so no gate holds it to a size: each of its 11 cells is
    a hard fail on the non-finite rule alone (11 by construction). The pool is
    the one column judged by size."""
    a, b = _pool_and_riser(), _pool_and_riser()
    a[:, 1], b[:, 1] = va, vb
    ok, v = _passed(a, b)
    assert not ok
    assert v["n_hard_fail"] == 11
    assert (v["n_cols_judged"], v["n_cols"]) == (1, 2)


@pytest.mark.parametrize("same", [_INF, -_INF])
def test_the_same_infinity_on_both_sides_reads_as_both_nan_does(same):
    """Metamorphic: a cell both engines report as the same blow-up carries no
    difference, whichever blow-up it is, so swapping NaN/NaN for inf/inf (or
    -inf/-inf) changes no key of the verdict.

    The file is one species at 1 against 1.001 over 40 rows: every finite cell is
    past the per-cell tolerance (1e-3 against about 1e-4) and under
    HARD_REL_CEILING of the peak (1e-3 < 0.05), so the column is not a real
    divergence and the dynamic-range gate forgives all of it: PASS, with the 39
    finite cells counted in ``n_fail``. Before #2304 an inf/inf cell had a
    difference of NaN, read as inf, which made the column a real divergence and
    failed the 39 cells beside it.

    Nor does such a cell hide a divergence beside it: a pool at 1e3 and a species
    held at 20 that the other side has at 24 in every row. 4 apart is 1/6 of the
    peak, past HARD_REL_CEILING, in a column at 2.4% of the file's peak, so each
    of the 10 finite cells is a hard fail, with the 11th NaN/NaN or the same
    infinity alike."""
    a = np.ones((40, 1))
    b = np.full((40, 1), 1.001)
    a[7, 0] = b[7, 0] = np.nan
    ok, v_nan = _passed(a, b)
    assert ok and v_nan["n_fail"] == 39
    a[7, 0] = b[7, 0] = same
    ok, v_inf = _passed(a, b)
    assert ok
    assert v_inf == v_nan

    a = np.column_stack([np.full(11, 1e3), np.full(11, 20.0)])
    b = np.column_stack([np.full(11, 1e3), np.full(11, 24.0)])
    a[7, 1] = b[7, 1] = np.nan
    ok, v_nan = _passed(a, b)
    assert not ok and v_nan["n_hard_fail"] == 10
    assert v_nan["max_rel"] == pytest.approx(4.0 / 24.0, rel=1e-12)  # exact but for rounding
    a[7, 1] = b[7, 1] = same
    ok, v_inf = _passed(a, b)
    assert not ok
    assert v_inf == v_nan


def test_a_two_sided_nonfinite_cell_counts_its_column_as_judged():
    """The count of #1907 follows the guard. Three species under the near-zero
    floor in every cell are judged 0 of 3. With inf against -inf in one cell the
    verdict fails and that column, which can fail, is counted (1 of 3), as it is
    for NaN on one side. With the same infinity on both sides nothing can fail
    and the count stays 0 of 3, as it does for NaN on both."""
    t = np.linspace(0.0, 10.0, 21)[:, None]
    ref = np.hstack([3e-13 * np.exp(-t), 3e-13 * (1.0 - np.exp(-t)), np.full_like(t, 5e-13)])
    eng = ref.copy()
    ok, v = _passed(eng, ref)
    assert ok and (v["n_cols_judged"], v["n_cols"]) == (0, 3)
    eng[5, 1], ref[5, 1] = np.inf, -np.inf
    ok, v = _passed(eng, ref)
    assert not ok
    assert (v["n_cols_judged"], v["n_cols"]) == (1, 3)
    assert differ.ode_row_comment(v, 3).endswith("; judged 1/3 sp")
    eng[5, 1] = ref[5, 1] = np.inf
    ok, v = _passed(eng, ref)
    assert ok and (v["n_cols_judged"], v["n_cols"]) == (0, 3)


def _hundred_means():
    """Means 1 to 100 in a 10 by 10 file with standard errors 0.1, and a copy
    with the first row (means 1 to 10) 2x off. The combined standard error is
    0.1 x sqrt(2) = 0.141, so the threshold is 3 x 0.141 = 0.424: the ten cells
    of that row are 1 to 10 apart and fail, and no other cell differs."""
    m = np.arange(1.0, 101.0).reshape(10, 10)
    off = m.copy()
    off[0] *= 2.0
    return m, np.full_like(m, 0.1), off


def test_an_infinite_mean_does_not_pass_the_finite_cells():
    """The issue's table. Oracle: the ten cells of the 2x row fail by hand
    (``_hundred_means``), so 90 of 100 pass and the verdict fails; an infinite
    mean elsewhere cannot change what those ten cells are. With the mean at
    [9, 9] infinite on one side that cell fails too: 89. With it infinite on both
    sides, the same infinity, it passes as it did when finite: 90. Before #2304
    the scale was inf, every finite cell read as near zero, and both passed."""
    m, s, off = _hundred_means()
    v = _ens(m, s, off, s)
    assert (v["passed"], v["n_pass"], v["n_nonfinite_diff"]) == (False, 90, 0)
    a = m.copy()
    a[9, 9] = np.inf
    v = _ens(a, s, off, s)
    assert (v["passed"], v["n_pass"], v["n_nonfinite_diff"]) == (False, 89, 1)
    v = _ens(off, s, a, s)  # whichever side blew up
    assert (v["passed"], v["n_pass"], v["n_nonfinite_diff"]) == (False, 89, 1)
    b = off.copy()
    b[9, 9] = np.inf
    v = _ens(a, s, b, s)
    assert (v["passed"], v["n_pass"], v["n_nonfinite_diff"]) == (False, 90, 0)


_ONE_SIDED = [(_NAN, 100.0), (100.0, _NAN), (_INF, 100.0), (100.0, -_INF)]


@pytest.mark.parametrize("va, vb", _ONE_SIDED + _TWO_SIDED, ids=_ids(_ONE_SIDED + _TWO_SIDED))
def test_one_nonfinite_disagreement_fails_its_cell_as_any_failing_cell_does(va, vb):
    """Cells that agree exactly but for one non-finite disagreement. Oracle: the
    count, by hand; the disagreement is one failing cell and nothing else fails.
    In 100 cells 99 pass, which meets ENSEMBLE_PASS_FRAC (0.99): the verdict
    passes, since a quantity non-finite in some replicates makes a one-sided
    non-finite mean a sampling event. In the first 50 cells 49 pass (0.98) and
    the verdict fails. Before #2304 a case with an infinity and no NaN passed
    both files, the infinite cell too, against a scale of inf; a case with a NaN
    had these verdicts and counts."""
    m, s, _ = _hundred_means()
    a, b = m.copy(), m.copy()
    a[9, 9], b[9, 9] = va, vb
    v = _ens(a, s, b, s)
    assert v["passed"]
    assert (v["n_pass"], v["n_cells"], v["n_nonfinite_diff"]) == (99, 100, 1)
    assert v["max_z"] == np.inf and v["max_abs_mean_diff"] == np.inf
    a, b, s = m[:5].copy(), m[:5].copy(), s[:5]
    a[4, 9], b[4, 9] = va, vb
    v = _ens(a, s, b, s)
    assert not v["passed"]
    assert (v["n_pass"], v["n_cells"], v["n_nonfinite_diff"]) == (49, 50, 1)


def test_the_same_nonfinite_mean_on_both_sides_passes_its_cell():
    """Every cell agrees, one of them as the same blow-up (NaN, inf or -inf on
    both sides): all 100 pass and the worst z and worst difference are 0, since
    nothing differs. Before #2304 the inf/inf cell failed on a difference of NaN
    (99 of 100); both-NaN passed then as now."""
    m, s, _ = _hundred_means()
    for va, vb in _SAME:
        a, b = m.copy(), m.copy()
        a[9, 9], b[9, 9] = va, vb
        v = _ens(a, s, b, s)
        assert v["passed"], (va, vb)
        assert (v["n_pass"], v["n_cells"]) == (100, 100), (va, vb)
        assert v["max_z"] == 0.0 and v["max_abs_mean_diff"] == 0.0, (va, vb)
        assert v["n_nonfinite_diff"] == 0


def test_a_replicate_that_blows_up_is_decided_on_its_mean_not_its_standard_error():
    """Through ``oracles.ensemble_stats``, as the runners call the verdict: a cell
    infinite in every replicate has an infinite mean and a NaN standard error
    (inf - inf). Where both engines have it the cell agrees and the file passes
    100%; where one engine holds 4 there instead it is a non-finite disagreement,
    with a worst z of inf. An infinite standard error, which makes the K-sigma
    threshold infinite, does not pass that cell either. A cell NaN in every
    replicate of both engines (NaN mean, NaN standard error) passes, as both-NaN
    always has. Oracle: the fingerprint rule, applied to the mean."""
    from _core import oracles

    rep = np.stack([np.arange(1.0, 5.0).reshape(2, 2) + d for d in (-0.1, 0.0, 0.1)])
    blown = rep.copy()
    blown[:, 1, 1] = np.inf
    mean, sem = oracles.ensemble_stats(rep)
    with np.errstate(invalid="ignore"):
        mean_x, sem_x = oracles.ensemble_stats(blown)
    assert mean_x[1, 1] == np.inf and np.isnan(sem_x[1, 1])  # the premise
    v = _ens(mean_x, sem_x, mean_x, sem_x)
    assert v["passed"] and (v["n_pass"], v["n_cells"]) == (4, 4)
    assert v["max_z"] == 0.0
    v = _ens(mean_x, sem_x, mean, sem)
    assert not v["passed"] and (v["n_pass"], v["n_nonfinite_diff"]) == (3, 1)
    assert v["max_z"] == np.inf and v["max_abs_mean_diff"] == np.inf
    sem_inf = sem.copy()
    sem_inf[1, 1] = np.inf
    v = _ens(mean_x, sem_inf, mean, sem_inf)
    assert not v["passed"] and (v["n_pass"], v["n_nonfinite_diff"]) == (3, 1)
    assert v["max_z"] == np.inf
    lost = rep.copy()
    lost[:, 1, 1] = np.nan
    mean_n, sem_n = oracles.ensemble_stats(lost)
    assert np.isnan(mean_n[1, 1]) and np.isnan(sem_n[1, 1])  # the premise
    v = _ens(mean_n, sem_n, mean_n, sem_n)
    assert v["passed"] and (v["n_pass"], v["n_cells"]) == (4, 4)
    assert v["max_z"] == 0.0


# --------------------------------------------------------------------------- #
# Issue #2304, from the pre-merge review: only the pair decides a non-finite  #
# cell, in each verdict and each runner, and real engines blow up alike.      #
# --------------------------------------------------------------------------- #
_PAIR_VALUES = {"fin": None, "nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}
_ALL_PAIRS = [(x, y) for x in _PAIR_VALUES for y in _PAIR_VALUES]


def _ieee_agree(x, y) -> bool:
    """The oracle: IEEE 754 by hand, one pair of scalars at a time, with nothing
    from ``differ``. ``None`` is "leave the finite value both sides share". Two
    engines agree on a cell iff both left it finite (the files are identical
    there), both are NaN, or both are the infinity of one sign."""
    import math

    if x is None or y is None:
        return x is None and y is None
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    return x == y


def _pool_and_species(pool, x, y, col_wide):
    """A pool beside a species rising to 99.3 over 11 points, identical on both
    sides; then the species' last cell (or its whole column) set per side."""
    t = np.linspace(0.0, 1.0, 11)
    ref = np.column_stack([np.full(11, pool), 1e2 * (1.0 - np.exp(-5.0 * t))])
    a, b = ref.copy(), ref.copy()
    where = (slice(None), 1) if col_wide else (-1, 1)
    if x is not None:
        a[where] = x
    if y is not None:
        b[where] = y
    return a, b


@pytest.mark.parametrize("xn, yn", _ALL_PAIRS, ids=[f"{x}/{y}" for x, y in _ALL_PAIRS])
@pytest.mark.parametrize("pool", [1e3, 1e6], ids=["significant", "under-the-floor"])
@pytest.mark.parametrize("col_wide", [False, True], ids=["one-cell", "whole-column"])
def test_only_the_pair_decides_a_nonfinite_cell_under_every_forgiveness(xn, yn, pool, col_wide):
    """Two files identical except for one cell (or one column) of one species,
    set to each of the 16 pairs of {left finite, NaN, inf, -inf}. Oracle:
    ``_ieee_agree``. Identical files agree, so the verdict passes exactly when the
    pair agrees, whatever else is asked of it: every cell in ``forgive_mask``, an
    ``atol`` so large the movement gate exempts every finite difference, the
    species under the significance floor (pool 1e6), the column non-finite
    throughout, and the sides swapped. Before #2304 the 6 two-sided pairs passed
    in all of these."""
    x, y = _PAIR_VALUES[xn], _PAIR_VALUES[yn]
    a, b = _pool_and_species(pool, x, y, col_wide)
    everything = np.ones(a.shape, dtype=bool)
    with np.errstate(all="ignore"):
        got = {
            "plain": differ.deterministic_verdict(a, b)["passed"],
            "forgive-all": differ.deterministic_verdict(a, b, forgive_mask=everything)["passed"],
            "atol-1e30": differ.deterministic_verdict(a, b, atol=1e30)["passed"],
            "both": differ.deterministic_verdict(a, b, forgive_mask=everything, atol=1e30)[
                "passed"
            ],
            "swapped": differ.deterministic_verdict(b, a)["passed"],
        }
    assert got == dict.fromkeys(got, _ieee_agree(x, y))


@pytest.mark.parametrize("xn, yn", _ALL_PAIRS, ids=[f"{x}/{y}" for x, y in _ALL_PAIRS])
@pytest.mark.parametrize("sem", ["0.1", "nan-where-the-mean-is", "inf-everywhere", "zero"])
def test_only_the_pair_decides_a_nonfinite_mean_in_a_file_of_400_cells(xn, yn, sem):
    """Means 1 to 400 in a 40 by 10 file, identical on both sides, one mean set
    per side. Oracle: ``_ieee_agree``; the other 399 cells are identical and pass
    on their own, so the pair's cell alone decides whether 400 or 399 pass, and
    it is a non-finite disagreement iff the pair disagrees. The standard errors
    do not decide it: 0.1 throughout, NaN where the mean is non-finite, inf
    throughout (every threshold inf), or 0 (identical cells pass on the relative
    hatch). One failing cell in 400 meets ENSEMBLE_PASS_FRAC, so every case
    passes. Before #2304 an infinite mean on either side made all 400 pass."""
    x, y = _PAIR_VALUES[xn], _PAIR_VALUES[yn]
    m = np.arange(1.0, 401.0).reshape(40, 10)
    a, b = m.copy(), m.copy()
    if x is not None:
        a[17, 4] = x
    if y is not None:
        b[17, 4] = y

    def sems(mean):
        if sem == "0.1":
            return np.full_like(mean, 0.1)
        if sem == "nan-where-the-mean-is":
            return np.where(np.isfinite(mean), 0.1, np.nan)
        if sem == "inf-everywhere":
            return np.full_like(mean, np.inf)
        return np.zeros_like(mean)

    agree = _ieee_agree(x, y)
    with np.errstate(all="ignore"):
        for v in (
            differ.ensemble_verdict(a, sems(a), b, sems(b)),
            differ.ensemble_verdict(b, sems(b), a, sems(a)),
        ):
            assert v["passed"]
            assert v["n_pass"] == (400 if agree else 399)
            assert v["n_nonfinite_diff"] == (0 if agree else 1)


@pytest.mark.parametrize("module", ["rr_run", "copasi_run", "bng_ode_run"])
@pytest.mark.parametrize("pool", [1e3, 1e6])
def test_each_ode_runner_reports_a_two_sided_nonfinite_cell_as_a_diff(module, pool, monkeypatch):
    """Each runner's own ``_compare_ode`` on the issue's file. Oracle: the
    runners' contract (non-finite output the engines disagree on is a DIFF) and
    ``_ieee_agree``; the controls, the untouched file and the same blow-up on
    both sides, pass. Before #2304 all six two-sided pairs came back "pass"
    from all three."""
    from pathlib import Path

    here = Path(__file__).resolve().parent.parent
    for sub in ("copasi_parity", "bng_parity"):
        monkeypatch.syspath_prepend(str(here / sub))
    runner = pytest.importorskip(module)
    names = ["Pool", "S"]
    t = np.linspace(0.0, 1.0, 11)
    nan, inf = float("nan"), float("inf")

    def status(x, y):
        a, b = _pool_and_species(pool, x, y, False)
        with np.errstate(all="ignore"):
            return runner._compare_ode((t, a, names), (t, b, names), atol=1e-12)[0]

    assert status(None, None) == "pass"
    for x, y in [(inf, -inf), (-inf, inf), (nan, inf), (inf, nan), (nan, -inf), (-inf, nan)]:
        assert status(x, y) == "diff", (x, y)
    for same in (nan, inf, -inf):
        assert status(same, same) == "pass", same


_MATHML = 'xmlns="http://www.w3.org/1998/Math/MathML"'
_DECAY_WITH_POLES = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="decay_with_poles">
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="X" compartment="c" initialAmount="5" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
   <species id="Yinv" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
   <species id="Ylog" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
   <species id="Ynan" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="3" constant="true"/></listOfParameters>
  <listOfRules>
   <assignmentRule variable="Yinv"><math {_MATHML}><apply><divide/><cn>1</cn><ci>X</ci></apply></math></assignmentRule>
   <assignmentRule variable="Ylog"><math {_MATHML}><apply><ln/><ci>X</ci></apply></math></assignmentRule>
   <assignmentRule variable="Ynan"><math {_MATHML}><apply><divide/><ci>X</ci><ci>X</ci></apply></math></assignmentRule>
  </listOfRules>
  <listOfReactions>
   <reaction id="deg" reversible="false" fast="false">
    <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
    <kineticLaw><math {_MATHML}><apply><times/><ci>k</ci><ci>X</ci></apply></math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>
"""


def test_bngsim_and_roadrunner_ssa_blow_up_alike_and_the_ensemble_verdict_agrees(tmp_path):
    """X -> 0 at rate 3 from 5 molecules, sampled at t = 0, 5, 10 by bngsim's SSA
    and RoadRunner's gillespie, 10 replicates each, with three species under
    assignment rules: 1/X, ln(X) and X/X. Oracle, analytic: a molecule survives
    to t = 5 with probability e^-15 (3e-7), so X is 0 in every replicate of both
    engines at t = 5 and 10, where IEEE gives 1/0 = +inf, ln 0 = -inf and
    0/0 = NaN; at t = 0, X = 5 gives 0.2, ln 5 and 1. The engines' means are
    checked against those values first, so the pass is not a pass of two wrong
    arrays; then all 12 cells must pass with no disagreement. Before #2304 the
    four infinite cells failed on a difference of NaN, 8 of 12 passing."""
    import math

    pytest.importorskip("roadrunner")
    pytest.importorskip("bngsim")
    import _rr_common as rc
    from _core import oracles

    path = tmp_path / "decay_with_poles.xml"
    path.write_text(_DECAY_WITH_POLES)
    n, seed = 10, 1
    _, bn, bn_names, *_ = rc.bn_ssa_replicates(str(path), 0.0, 10.0, 3, n, seed, rep_timeout=120)
    _, rr, rr_names, _ = rc.rr_ssa(str(path), 0.0, 10.0, 3, n, seed)
    order = ["X", "Yinv", "Ylog", "Ynan"]
    with np.errstate(all="ignore"):
        bn = np.asarray(bn, float)[:, :, [bn_names.index(s) for s in order]]
        rr = np.asarray(rr, float)[:, :, [rr_names.index(s) for s in order]]
        mean_bn, sem_bn = oracles.ensemble_stats(bn)
        mean_rr, sem_rr = oracles.ensemble_stats(rr)
    inf, nan = float("inf"), float("nan")
    expected = np.array(
        [[5.0, 0.2, math.log(5.0), 1.0], [0.0, inf, -inf, nan], [0.0, inf, -inf, nan]]
    )
    for mean in (mean_bn, mean_rr):
        # Exact: every replicate holds the same value in each cell.
        np.testing.assert_allclose(mean, expected, rtol=1e-12, atol=0.0, equal_nan=True)
    with np.errstate(all="ignore"):
        v = differ.ensemble_verdict(mean_bn, sem_bn, mean_rr, sem_rr, k=differ.ensemble_k_for(n))
    assert v["passed"] and v["n_pass"] == v["n_cells"] == 12
    assert v["n_nonfinite_diff"] == 0


def _death_ensemble(rng, n):
    """A pure death process sampled exactly, with numpy alone: 5 molecules,
    each alive until an Exp(rate 0.3) time; X(t) is the number alive on 201
    points over [0, 20]. Beside it a quantity defined only while X > 0 (X / X,
    the shape of a fraction A / (A + B)): 1 while X > 0, NaN after.
    Returns ``(n, 201, 2)``."""
    t = np.linspace(0.0, 20.0, 201)
    death = rng.exponential(1.0 / 0.3, size=(n, 5))
    x = (death[:, None, :] > t[None, :, None]).sum(axis=2).astype(float)
    return np.stack([x, np.where(x > 0, 1.0, np.nan)], axis=2)


def test_two_samples_of_one_process_pass_where_a_quantity_is_undefined_in_some_replicates():
    """20 pairs of ensembles of 1000 replicates each (the stochastic suites'
    escalation ceiling), both of each pair drawn from one generator. Oracle: the
    construction; the two ensembles of a pair sample one distribution, so at
    least 12 of the 20 must pass (X alone, the control, passes in all 20). The
    mean of X / X is NaN as soon as one replicate's X is 0, so near extinction
    one ensemble's mean is NaN while the other's is not, by sampling; each such
    cell counts as one failing cell. Failing the verdict outright on one, as the
    first version of the #2304 fix did, passed 1 of the 20; 18 pass."""
    import warnings

    from _core import oracles

    n, passed, control = 1000, 0, 0
    k = differ.ensemble_k_for(n)
    for s in range(20):
        rng = np.random.default_rng([2304, n, s])
        a, b = _death_ensemble(rng, n), _death_ensemble(rng, n)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = differ.ensemble_verdict(
                *oracles.ensemble_stats(a), *oracles.ensemble_stats(b), k=k
            )
            c = differ.ensemble_verdict(
                *oracles.ensemble_stats(a[..., :1]), *oracles.ensemble_stats(b[..., :1]), k=k
            )
        passed += bool(v["passed"])
        control += bool(c["passed"])
    assert control == 20
    assert passed >= 12, f"{passed} of 20 same-distribution pairs passed"
