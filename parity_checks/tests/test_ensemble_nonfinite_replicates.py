"""A stochastic verdict decides a cell from its replicates where some are not
finite (#2314).

A quantity not finite in some replicates (``X/X`` once ``X`` reaches 0) has a
non-finite mean as soon as one replicate is, so the mean says only whether any
replicate blew up. ``ensemble_verdict`` failed such a cell wherever the two
ensembles did not blow up in the same way, and two samples of one process were
a DIFF in most runs; ``ssa_screen._compare`` took a z of NaN from it and passed
the cell whatever the other engine held.

Both now compare the share of replicates that are NaN, ``+inf`` and ``-inf``
as two proportions, then the finite replicates' means. The oracles here are
worked by hand in each test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import ssa_screen as SS
from _core import differ, oracles

T = np.linspace(0, 20, 201)


def _death(rng, n, blow=np.nan):
    """``n`` replicates of 5 molecules that each die at rate 0.3: ``X`` and
    ``X/X`` (``blow`` once ``X`` is 0), 201 points."""
    life = rng.exponential(1 / 0.3, size=(n, 5))
    x = (life[:, None, :] > T[None, :, None]).sum(axis=2).astype(float)
    return np.stack([x, np.where(x > 0, 1.0, blow)], axis=2)


def _verdict(a, b, k=None):
    k = differ.ensemble_k_for(a.shape[0]) if k is None else k
    ma, sa, ca = oracles.ensemble_stats_finite(a)
    mb, sb, cb = oracles.ensemble_stats_finite(b)
    return differ.ensemble_verdict(ma, sa, mb, sb, k=k, counts_a=ca, counts_b=cb)


def _by_mean(a, b):
    k = differ.ensemble_k_for(a.shape[0])
    with np.errstate(invalid="ignore"):
        return differ.ensemble_verdict(*oracles.ensemble_stats(a), *oracles.ensemble_stats(b), k=k)


# --- oracles.ensemble_stats_finite -----------------------------------------


def test_finite_replicates_give_the_mean_and_standard_error_to_the_bit():
    rep = np.random.default_rng(1).poisson(7.0, size=(12, 9, 4)).astype(float)
    mean, sem, counts = oracles.ensemble_stats_finite(rep)
    want_mean, want_sem = oracles.ensemble_stats(rep)
    assert np.array_equal(mean, want_mean) and np.array_equal(sem, want_sem)
    assert counts.n == 12
    assert not counts.nan.any() and not counts.posinf.any() and not counts.neginf.any()
    assert np.array_equal(counts.finite, np.full((9, 4), 12))


def test_a_cell_is_reduced_over_its_finite_replicates_and_the_rest_are_counted():
    """By hand: 1 and 3 are finite, mean 2, std(ddof=1) sqrt(2), over sqrt(2): 1."""
    rep = np.array([[1.0, 5.0], [3.0, 5.0], [np.nan, 5.0], [np.inf, 5.0], [-np.inf, 5.0]])
    mean, sem, counts = oracles.ensemble_stats_finite(rep)
    assert mean.tolist() == [2.0, 5.0]
    assert sem[0] == pytest.approx(1.0, rel=1e-15, abs=0) and sem[1] == 0.0
    assert (counts.nan.tolist(), counts.posinf.tolist(), counts.neginf.tolist()) == (
        [1, 0],
        [1, 0],
        [1, 0],
    )
    assert counts.finite.tolist() == [2, 5]


def test_one_finite_replicate_has_no_spread_and_none_has_no_mean():
    rep = np.array([[4.0, np.nan], [np.nan, np.inf], [np.inf, np.nan]])
    mean, sem, counts = oracles.ensemble_stats_finite(rep)
    assert mean[0] == 4.0 and math.isnan(mean[1])
    assert sem.tolist() == [0.0, 0.0]
    assert counts.finite.tolist() == [1, 0]


def test_a_single_replicate_is_counted_too():
    mean, sem, counts = oracles.ensemble_stats_finite(np.array([[2.0, np.nan]]))
    assert mean[0] == 2.0 and math.isnan(mean[1]) and sem.tolist() == [0.0, 0.0]
    assert counts.n == 1 and counts.nan.tolist() == [0, 1]


# --- differ.nonfinite_share_z ----------------------------------------------


def _counts(n, nan=0, posinf=0, neginf=0):
    return oracles.NonfiniteCounts(n, np.array([nan]), np.array([posinf]), np.array([neginf]))


def test_the_share_z_is_the_pooled_two_proportion_z():
    """By hand: 10 and 30 of 100 each. Pooled share 0.2, standard error
    sqrt(0.2 * 0.8 * 0.02) = sqrt(0.0032), z = 0.2 / sqrt(0.0032)."""
    z = differ.nonfinite_share_z(_counts(100, nan=10), _counts(100, nan=30))
    assert z[0] == pytest.approx(0.2 / math.sqrt(0.0032), rel=1e-12, abs=0)
    back = differ.nonfinite_share_z(_counts(100, nan=30), _counts(100, nan=10))
    assert back[0] == z[0]


def test_unequal_ensembles_are_weighed_by_their_sizes():
    """By hand: 5 of 10 against 20 of 40: the same share, z 0. 5 of 10 against
    4 of 40: pooled 9/50, se sqrt(0.18 * 0.82 * (1/10 + 1/40))."""
    assert differ.nonfinite_share_z(_counts(10, posinf=5), _counts(40, posinf=20))[0] == 0.0
    z = differ.nonfinite_share_z(_counts(10, posinf=5), _counts(40, posinf=4))
    assert z[0] == pytest.approx(0.4 / math.sqrt(0.18 * 0.82 * 0.125), rel=1e-12, abs=0)


@pytest.mark.parametrize("kind", ["nan", "posinf", "neginf"])
def test_each_kind_is_compared_on_its_own(kind):
    """The same number of non-finite replicates, of two kinds, is not agreement.
    By hand: 5 of 10 against 0 of 10, twice: pooled 0.25, se sqrt(0.25 * 0.75 *
    0.2), z = 0.5 / sqrt(0.0375)."""
    other = {"nan": "posinf", "posinf": "neginf", "neginf": "nan"}[kind]
    z = differ.nonfinite_share_z(_counts(10, **{kind: 5}), _counts(10, **{other: 5}))
    assert z[0] == pytest.approx(0.5 / math.sqrt(0.0375), rel=1e-12, abs=0)
    assert differ.nonfinite_share_z(_counts(10, **{kind: 5}), _counts(10, **{kind: 5}))[0] == 0


@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_every_replicate_against_none_is_infinitely_far_at_any_size(n):
    """The pooled z of n against 0 of n is sqrt(2 n): 2.83 at n = 4, under a k
    of 3, and an engine wholly NaN where the other is finite would pass."""
    assert differ.nonfinite_share_z(_counts(n, nan=n), _counts(n))[0] == math.inf
    assert differ.nonfinite_share_z(_counts(n), _counts(n, neginf=n))[0] == math.inf
    assert differ.nonfinite_share_z(_counts(n, nan=n), _counts(n, nan=n))[0] == 0.0
    assert differ.nonfinite_share_z(_counts(n), _counts(n))[0] == 0.0


def test_all_but_one_against_none_is_the_pooled_z_and_not_infinite():
    """By hand: 9 of 10 against 0 of 10: pooled 0.45, z = 0.9 / sqrt(0.45 *
    0.55 * 0.2)."""
    z = differ.nonfinite_share_z(_counts(10, nan=9), _counts(10))
    assert z[0] == pytest.approx(0.9 / math.sqrt(0.0495), rel=1e-12, abs=0)


def test_counts_of_two_shapes_are_refused():
    a = oracles.NonfiniteCounts(3, np.zeros(2, int), np.zeros(2, int), np.zeros(2, int))
    b = oracles.NonfiniteCounts(3, np.zeros(3, int), np.zeros(3, int), np.zeros(3, int))
    with pytest.raises(ValueError, match="count shape mismatch"):
        differ.nonfinite_share_z(a, b)


# --- differ.ensemble_verdict with the counts -------------------------------


@pytest.mark.parametrize("blow", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("n", [30, 100, 300])
def test_two_samples_of_one_process_agree_on_a_ratio_that_blows_up(n, blow):
    """The issue's table: by the means, most of 20 pairs of one generator's
    ensembles are a DIFF; by the replicates, none is. Control: the same pairs
    judged by their means."""
    rng = np.random.default_rng(2314)
    pairs = [(_death(rng, n, blow), _death(rng, n, blow)) for _ in range(20)]
    assert sum(not _verdict(a, b)["passed"] for a, b in pairs) == 0
    assert sum(not _by_mean(a, b)["passed"] for a, b in pairs) >= 5


def test_an_engine_that_blows_up_where_the_other_does_not_is_a_diff():
    """40 of 100 replicates NaN on one side in 3 of 100 cells, none on the
    other: z = 0.4 / sqrt(0.2 * 0.8 * 0.02) = 7.07 against a k of 3. 97 of 100
    cells pass, under ENSEMBLE_PASS_FRAC."""
    rng = np.random.default_rng(3)
    a = rng.poisson(50.0, size=(100, 10, 10)).astype(float)
    b = rng.poisson(50.0, size=(100, 10, 10)).astype(float)
    assert _verdict(a, b, k=3.0)["passed"]
    a[:40, 2, :3] = np.nan
    v = _verdict(a, b, k=3.0)
    assert not v["passed"] and v["n_nonfinite_diff"] == 3 and v["n_pass"] == 97
    assert v["max_z"] == pytest.approx(0.4 / math.sqrt(0.0032), rel=1e-12, abs=0)
    assert v == {**_verdict(b, a, k=3.0)}


def test_too_few_blown_replicates_to_tell_apart_pass():
    """1 of 100 against 0 of 100: z = 0.01 / sqrt(0.005 * 0.995 * 0.02) = 1.0."""
    rng = np.random.default_rng(4)
    a = rng.poisson(50.0, size=(100, 10, 10)).astype(float)
    b = rng.poisson(50.0, size=(100, 10, 10)).astype(float)
    a[0, 2, :] = np.inf
    v = _verdict(a, b, k=3.0)
    assert v["passed"] and v["n_nonfinite_diff"] == 0


def test_equal_shares_do_not_hide_finite_replicates_that_differ():
    """Half of each side is NaN in every cell, and the finite halves are 10 and
    20 with no spread: no cell passes, and none is a non-finite disagreement."""
    a = np.full((20, 4, 3), 10.0)
    b = np.full((20, 4, 3), 20.0)
    a[:10] = np.nan
    b[10:] = np.nan
    v = _verdict(a, b)
    assert not v["passed"] and v["n_pass"] == 0 and v["n_nonfinite_diff"] == 0
    assert v["max_abs_mean_diff"] == 10.0
    b[:10] = 10.0
    assert _verdict(a, b)["n_pass"] == 12


@pytest.mark.parametrize("finite, tested", [(1, False), (2, False), (9, False), (10, True)])
def test_a_cell_with_too_few_finite_replicates_is_not_tested_on_its_means(finite, tested):
    """Under ENSEMBLE_K_BASE_N (10) finite replicates on a side, the means are
    not compared: 10 against 20 with no spread passes there, and fails from 10
    up. One finite draw against another had a standard error of 0 and failed."""
    a = np.full((40, 2, 2), 5.0)
    b = np.full((40, 2, 2), 5.0)
    a[:, 1, 1] = [10.0] * finite + [np.nan] * (40 - finite)
    b[:, 1, 1] = [np.nan] * (40 - finite) + [20.0] * finite
    v = _verdict(a, b)
    assert v["n_nonfinite_diff"] == 0 and v["n_pass"] == (3 if tested else 4)
    b[:10, 1, 1] = 20.0  # the other side alone has enough
    assert _verdict(a, b, k=100.0)["n_pass"] == (3 if tested else 4)
    assert _verdict(b, a, k=100.0)["n_pass"] == (3 if tested else 4)


@pytest.mark.parametrize("n", [30, 100, 1000])
def test_a_blow_up_in_most_replicates_against_none_fails_at_any_size(n):
    """The share bar is ENSEMBLE_SHARE_K, not the k scaled by sqrt(n / 10): the
    z of 60% against none is sqrt(n) * 0.6 / sqrt(0.3 * 0.7 * 2) = 0.93 sqrt(n),
    and the scaled k is 0.95 sqrt(n), over it at every n."""
    rng = np.random.default_rng(6)
    a = rng.poisson(50.0, size=(n, 10, 4)).astype(float)
    b = rng.poisson(50.0, size=(n, 10, 4)).astype(float)
    k = differ.ensemble_k_for(n)
    assert n * 0.36 / 0.42 < k * k
    for value in (np.nan, np.inf, -np.inf):
        blown = a.copy()
        blown[: (6 * n) // 10, :, 0] = value
        v = _verdict(blown, b)
        assert not v["passed"] and v["n_nonfinite_diff"] == 10
        assert v == _verdict(b, blown)


def test_the_share_bar_at_100_replicates_is_15_against_none():
    """By hand: 15 of 100 against 0: pooled 0.075, z = 0.15 / sqrt(0.075 *
    0.925 * 0.02) = 4.03, over ENSEMBLE_SHARE_K = 4. 14: z = 3.88, under."""
    a = np.full((100, 2, 2), 5.0)
    b = np.full((100, 2, 2), 5.0)
    a[:14, 1, 1] = np.nan
    assert _verdict(a, b)["n_nonfinite_diff"] == 0
    a[:15, 1, 1] = np.nan
    v = _verdict(a, b)
    assert v["n_nonfinite_diff"] == 1 and v["n_pass"] == 3
    assert differ.ENSEMBLE_SHARE_K == 4.0


def test_a_small_ensemble_keeps_its_own_smaller_k_for_the_shares():
    """4 of 5 against 0 of 5: z = 0.8 / sqrt(0.4 * 0.6 * 0.4) = 2.58, over
    ensemble_k_for(5) = 2.12 and under ENSEMBLE_SHARE_K."""
    a = np.full((5, 2, 2), 5.0)
    b = np.full((5, 2, 2), 5.0)
    a[:4, 1, 1] = np.nan
    assert _verdict(a, b)["n_nonfinite_diff"] == 1
    assert _verdict(a, b, k=3.0)["n_nonfinite_diff"] == 0


def test_a_cell_is_held_to_the_k_of_its_finite_replicates():
    """1,000 replicates, k = 30; all but 20 are NaN on both sides of one
    observable, Poisson(50) against Poisson(100) in the rest. By hand: se about
    sqrt(50/20 + 100/20) = 2.7, z about 18: under 30, over 30 * sqrt(20/1000) =
    4.2, the k of an ensemble of 20."""
    rng = np.random.default_rng(8)
    a = rng.poisson(50.0, size=(1000, 10, 2)).astype(float)
    b = rng.poisson(50.0, size=(1000, 10, 2)).astype(float)
    b[:, :, 1] = rng.poisson(100.0, size=(1000, 10))
    a[20:, :, 1] = np.nan
    b[20:, :, 1] = np.nan
    v = _verdict(a, b)
    assert v["k"] == pytest.approx(30.0) and 10 < v["max_z"] < 30
    assert not v["passed"] and v["n_pass"] == 10 and v["n_nonfinite_diff"] == 0


@pytest.mark.parametrize("n", [30, 100])
def test_two_samples_of_one_process_agree_on_a_ratio_whose_finite_values_vary(n):
    """``Y/X`` with Y Poisson(50): its finite replicates have spread, and where
    few are left the means are a few draws each. 20 pairs of one generator's
    ensembles; by the means most are a DIFF."""
    rng = np.random.default_rng(2314)

    def ensemble():
        x = _death(rng, n)[:, :, 0]
        y = rng.poisson(50.0, size=x.shape).astype(float)
        with np.errstate(divide="ignore"):
            return np.stack([x, y, y / x], axis=2)

    pairs = [(ensemble(), ensemble()) for _ in range(20)]
    assert sum(not _verdict(a, b)["passed"] for a, b in pairs) == 0
    assert sum(not _by_mean(a, b)["passed"] for a, b in pairs) >= 3


def test_a_cell_with_no_finite_replicate_on_either_side_passes():
    a = np.full((6, 3, 2), 5.0)
    b = np.full((6, 3, 2), 5.0)
    a[:, 1, 0] = np.nan
    b[:, 1, 0] = np.nan
    v = _verdict(a, b)
    assert v["passed"] and v["n_pass"] == 6 and v["max_z"] == 0.0
    assert v["max_abs_mean_diff"] == 0.0


def test_a_cell_wholly_non_finite_on_one_side_fails_at_any_size():
    """#2304's case, kept: with 4 replicates the pooled z is 2.83, under the k
    of 3 it would be judged against."""
    a = np.full((4, 5, 4), 5.0)
    b = np.full((4, 5, 4), 5.0)
    a[:, 1, 0] = np.nan
    v = _verdict(a, b, k=3.0)
    assert v["n_nonfinite_diff"] == 1 and v["n_pass"] == 19 and v["max_z"] == math.inf
    assert not v["passed"]


def test_an_infinite_replicate_does_not_set_the_scale_of_the_finite_cells():
    """The near-zero skip is against the largest finite mean. Cells of 1 against
    2 with no spread fail, whatever the +inf replicates of another cell."""
    a = np.full((20, 2, 2), 1.0)
    b = np.full((20, 2, 2), 2.0)
    a[:3, 0, 0] = np.inf
    b[:3, 0, 0] = np.inf
    v = _verdict(a, b)
    assert v["n_pass"] == 0 and v["n_nonfinite_diff"] == 0


def test_finite_ensembles_are_judged_as_without_the_counts():
    rng = np.random.default_rng(5)
    for shift in (0.0, 0.5, 5.0):
        a = rng.poisson(20.0, size=(30, 12, 5)).astype(float)
        b = rng.poisson(20.0 + shift, size=(30, 12, 5)).astype(float)
        assert _verdict(a, b) == _by_mean(a, b)


def test_the_counts_of_one_ensemble_alone_are_refused():
    a = np.ones((3, 2, 2))
    mean, sem, counts = oracles.ensemble_stats_finite(a)
    with pytest.raises(ValueError, match="one ensemble and not of the other"):
        differ.ensemble_verdict(mean, sem, mean, sem, counts_a=counts)
    with pytest.raises(ValueError, match="one ensemble and not of the other"):
        differ.ensemble_verdict(mean, sem, mean, sem, counts_b=counts)
    _, _, wide = oracles.ensemble_stats_finite(np.ones((3, 2, 3)))
    with pytest.raises(ValueError, match="count/mean shape mismatch"):
        differ.ensemble_verdict(mean, sem, mean, sem, counts_a=wide, counts_b=wide)


# --- ssa_screen._compare ----------------------------------------------------


def _screen(bn, rr, tol=3.0, **kw):
    t = np.arange(bn.shape[1], dtype=float)
    names = [f"S{i}" for i in range(bn.shape[2])]
    return SS._compare(t, bn, names, t, rr, names, tol, 50, **kw)


def _poisson_pair(seed=7, n=10):
    rng = np.random.default_rng(seed)
    means = rng.uniform(20, 200, size=(1, 13, 10))
    return (
        rng.poisson(np.broadcast_to(means, (n, 13, 10))).astype(float),
        rng.poisson(np.broadcast_to(means, (n, 13, 10))).astype(float),
    )


def test_the_z_gate_fails_a_cell_wholly_non_finite_in_one_engine():
    """It passed, with a z of NaN. Control: the ensembles before the edit."""
    bn, rr = _poisson_pair()
    clean = _screen(bn, rr, tol=6.0)
    assert clean["status"] == "pass" and clean["n_nonfinite_cells"] == 0
    for value in (np.nan, np.inf, -np.inf):
        for side in (0, 1):
            pair = [bn.copy(), rr.copy()]
            pair[side][:, 5, 3] = value
            res = _screen(*pair, tol=6.0)
            assert res["status"] == "fail" and res["n_z_failures"] == 1
            assert res["max_mean_z"] == math.inf and res["n_nonfinite_cells"] == 1
            f = res["z_failures"][0]
            assert f["nonfinite"] and (f["t"], f["species"]) == (5.0, "S3")
            counts = [f["bn_nonfinite"], f["rr_nonfinite"]]
            assert sum(counts[side]) == 10 and sum(counts[1 - side]) == 0


def test_the_z_gate_fails_on_shares_that_differ_and_passes_those_that_do_not():
    """8 of 10 against 0 of 10: z = 0.8 / sqrt(0.4 * 0.6 * 0.2) = 3.65. 1 of 10
    against 0: z = 0.1 / sqrt(0.05 * 0.95 * 0.2) = 1.03."""
    bn, rr = _poisson_pair(seed=16)
    base = _screen(bn, rr, tol=3.5)["max_mean_z"]
    assert base < 3.5
    eight = bn.copy()
    eight[:8, 5, 3] = np.nan
    res = _screen(eight, rr, tol=3.5)
    assert res["status"] == "fail" and res["z_failures"][0]["nonfinite"]
    assert res["z_failures"][0]["bn_nonfinite"] == [8, 0, 0]
    assert res["max_mean_z"] == pytest.approx(0.8 / math.sqrt(0.048), rel=1e-12, abs=0)
    one = bn.copy()
    one[0, 5, 3] = np.inf
    res = _screen(one, rr, tol=3.5)
    assert res["status"] == "pass" and res["n_nonfinite_cells"] == 1
    assert res["n_compared"] == 120


def test_the_z_gate_tests_the_finite_replicates_where_the_shares_agree():
    """Half of each engine's 60 replicates are NaN in one cell; the finite
    halves are 100 and 200 with no spread, and the cell fails on its means. By
    hand: se floored at 1e-9, z = 100 / 1e-9."""
    bn = np.full((60, 3, 2), 100.0)
    rr = np.full((60, 3, 2), 100.0)
    bn[:30, 1, 0] = np.nan
    rr[30:, 1, 0] = np.nan
    assert _screen(bn, rr)["status"] == "pass"
    rr[:30, 1, 0] = 200.0
    res = _screen(bn, rr)
    assert res["status"] == "fail" and res["n_z_failures"] == 1
    f = res["z_failures"][0]
    assert "nonfinite" not in f and (f["bn_mu"], f["rr_mu"]) == (100.0, 200.0)
    assert f["mean_z"] == pytest.approx(1e11, rel=1e-9, abs=0)


def test_the_z_gate_weighs_each_side_by_its_finite_replicates():
    """8 of 40 replicates are NaN on each side, so the shares agree. By hand:
    12, 16 sixteen times has mean 14 and variance 128/31; 10, 14, 12, 12 eight
    times has mean 12 and variance 64/31; se = sqrt((128/31 + 64/31) / 32) =
    sqrt(6/31), z = 2 / sqrt(6/31) = 4.55. Over all 40 replicates the se is
    another. The tolerance of 5 is scaled to 5 * sqrt(32/40) = 4.47, the
    tolerance of an ensemble of 32, so the cell fails; unscaled it passed."""
    bn = np.full((40, 2, 1), 500.0)
    rr = np.full((40, 2, 1), 500.0)
    bn[:, 1, 0] = [12.0, 16.0] * 16 + [np.nan] * 8
    rr[:, 1, 0] = [np.nan] * 8 + [10.0, 14.0, 12.0, 12.0] * 8
    res = _screen(bn, rr, tol=5.0)
    assert res["n_z_failures"] == 1 and "nonfinite" not in res["z_failures"][0]
    assert res["z_failures"][0]["mean_z"] == pytest.approx(2 / math.sqrt(6 / 31), rel=1e-12, abs=0)
    assert _screen(bn, rr, tol=5.1)["status"] == "pass"


@pytest.mark.parametrize("finite, tested", [(1, False), (29, False), (30, True)])
def test_the_z_gate_leaves_a_cell_with_too_few_finite_replicates_untested(finite, tested):
    """Under 30 finite replicates on a side (the size the tolerance was
    calibrated at) the means are not z-tested: 48 against 53 with no spread
    passes there and fails from 30 up. The cell still counts as compared."""
    bn = np.full((100, 2, 1), 500.0)
    rr = np.full((100, 2, 1), 500.0)
    bn[:, 1, 0] = [48.0] * finite + [np.nan] * (100 - finite)
    rr[:, 1, 0] = [np.nan] * (100 - finite) + [53.0] * finite
    res = _screen(bn, rr, tol=SS.DEFAULT_MEAN_Z_TOL)
    assert res["status"] == ("fail" if tested else "pass")
    assert res["n_compared"] == 1 and res["n_nonfinite_cells"] == 1


def test_the_z_gate_holds_the_shares_to_the_unscaled_tolerance():
    """At 100 replicates the tolerance is 9.13 = 5 * sqrt(100/30). By hand: 55
    of 100 against none is z = 0.55 / sqrt(0.275 * 0.725 * 0.02) = 8.71, under
    it and over 5. 20 against none: z = 0.2 / sqrt(0.1 * 0.9 * 0.02) = 4.71."""
    rng = np.random.default_rng(9)
    bn = rng.poisson(80.0, size=(100, 4, 2)).astype(float)
    rr = rng.poisson(80.0, size=(100, 4, 2)).astype(float)
    assert _screen(bn, rr, tol=SS.DEFAULT_MEAN_Z_TOL)["status"] == "pass"
    blown = bn.copy()
    blown[:55, 2, 1] = np.nan
    res = _screen(blown, rr, tol=SS.DEFAULT_MEAN_Z_TOL)
    assert res["status"] == "fail" and res["z_failures"][0]["nonfinite"]
    assert res["max_mean_z"] == pytest.approx(
        0.55 / math.sqrt(0.275 * 0.725 * 0.02), rel=1e-12, abs=0
    )
    blown = bn.copy()
    blown[:20, 2, 1] = np.nan
    assert _screen(blown, rr, tol=SS.DEFAULT_MEAN_Z_TOL)["status"] == "pass"


def test_the_z_gate_does_not_skip_a_blown_cell_for_its_low_count():
    """A cell under the count floor is skipped; one wholly NaN in an engine has
    a count of NaN, which is not under any floor and was not over one either."""
    bn = np.full((5, 3, 2), 0.1)
    rr = np.full((5, 3, 2), 0.1)
    skipped = _screen(bn, rr, min_mean_count=1.0)
    assert skipped["n_compared"] == 0 and skipped["n_skipped_lowcount"] == 4
    bn[:, 2, 1] = np.nan
    res = _screen(bn, rr, min_mean_count=1.0)
    assert res["status"] == "fail" and res["n_skipped_lowcount"] == 3
    both = rr.copy()
    both[:, 2, 1] = np.nan
    res = _screen(bn, both, min_mean_count=1.0)
    assert res["status"] == "pass" and res["n_compared"] == 1


def test_the_z_gate_reads_finite_ensembles_as_before():
    """Oracle: the formula written out, for every cell."""
    bn, rr = _poisson_pair(seed=11)
    res = _screen(bn, rr, tol=1.5)
    n = bn.shape[0]
    se = np.sqrt(np.maximum(bn.var(axis=0, ddof=1) / n + rr.var(axis=0, ddof=1) / n, 1e-18))
    z = (np.abs(bn.mean(axis=0) - rr.mean(axis=0)) / np.maximum(se, 1e-9))[1:]
    assert res["max_mean_z"] == pytest.approx(float(z.max()), rel=1e-12, abs=0)
    assert res["n_z_failures"] == int((z > 1.5).sum()) > 0
    assert res["n_compared"] == 120 and res["n_nonfinite_cells"] == 0


# --- from the look at the review's fixes -----------------------------------


@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_a_small_ensemble_with_every_replicate_finite_is_tested_as_before(n):
    """The too-few-finite rule is for cells with a non-finite replicate. 10
    against 20 with no spread fails at any size, with the counts or without."""
    a, b = np.full((n, 2, 2), 10.0), np.full((n, 2, 2), 20.0)
    v = _verdict(a, b)
    assert v["n_pass"] == 0 and v == _by_mean(a, b)


def test_ensembles_of_two_sizes_scale_k_by_the_smaller():
    """100 replicates against 20, half of each NaN in one cell, k = 9: 10
    finite on the side with fewer, so the cell's k is 9 * sqrt(10/20) = 6.4,
    not 9 * sqrt(10/100) = 2.8. By hand: 10, 12 twenty-five times has mean 11
    and variance 50/49; 11.5, 13.5 five times has mean 12.5 and variance 10/9;
    se = sqrt(1/49 + 1/9), z = 1.5 / se = 4.14: passes. 14, 16: z = 11.0."""
    a = np.full((100, 2, 1), 5.0)
    b = np.full((20, 2, 1), 5.0)
    a[:, 1, 0] = [10.0, 12.0] * 25 + [np.nan] * 50
    b[:, 1, 0] = [11.5, 13.5] * 5 + [np.nan] * 10
    v = _verdict(a, b, k=9.0)
    assert v["n_pass"] == 2 and v["n_nonfinite_diff"] == 0
    assert v["max_z"] == pytest.approx(1.5 / math.sqrt(1 / 49 + 1 / 9), rel=1e-12, abs=0)
    b[:, 1, 0] = [14.0, 16.0] * 5 + [np.nan] * 10
    assert _verdict(a, b, k=9.0)["n_pass"] == 1


def test_the_z_gate_needs_enough_finite_replicates_on_both_sides():
    """29 finite in bngsim against 100 in RoadRunner: untested, though one side
    has enough. 30 against 100: tested, and 48 against 53 fails."""
    bn = np.full((100, 2, 1), 500.0)
    rr = np.full((100, 2, 1), 500.0)
    rr[:, 1, 0] = 53.0
    bn[:, 1, 0] = [48.0] * 29 + [np.nan] * 71
    assert _screen(bn, rr, tol=1e6)["status"] == "pass"
    assert _screen(rr, bn, tol=1e6)["status"] == "pass"
    bn[:, 1, 0] = [48.0] * 30 + [np.nan] * 70
    assert _screen(bn, rr, tol=1e6, min_mean_count=0.0)["n_z_failures"] == 1
    assert _screen(rr, bn, tol=1e6)["n_z_failures"] == 1


def test_the_z_gate_scales_its_tolerance_by_the_side_with_fewer():
    """60 of 100 replicates are NaN on each side. By hand: bngsim 10, 12 twenty
    times, RoadRunner 11, 13 twenty times: means 11 and 12, each variance
    40/39, se = sqrt(2 * (40/39) / 40) = sqrt(2/39), z = 4.42. The tolerance
    6.5 scaled to 40 of 100 is 4.11, and the cell fails; 7.0 scaled is 4.43."""
    bn = np.full((100, 2, 1), 500.0)
    rr = np.full((100, 2, 1), 500.0)
    bn[:, 1, 0] = [10.0, 12.0] * 20 + [np.nan] * 60
    rr[:, 1, 0] = [np.nan] * 60 + [11.0, 13.0] * 20
    res = _screen(bn, rr, tol=6.5)
    assert res["n_z_failures"] == 1
    assert res["z_failures"][0]["mean_z"] == pytest.approx(1 / math.sqrt(2 / 39), rel=1e-12, abs=0)
    assert _screen(bn, rr, tol=7.0)["status"] == "pass"
    # 40 finite against 50 (the shares: z 1.4). By hand: 11, 13 twenty-five
    # times has variance 50/49, se = sqrt(1/39 + 1/49), z = 4.66. A tolerance of
    # 7 scaled to the 40 is 4.43, to the 50 is 4.95.
    rr[:, 1, 0] = [np.nan] * 50 + [11.0, 13.0] * 25
    for pair in ((bn, rr), (rr, bn)):
        res = _screen(*pair, tol=7.0)
        assert res["n_z_failures"] == 1
        assert res["z_failures"][0]["mean_z"] == pytest.approx(
            1 / math.sqrt(1 / 39 + 1 / 49), rel=1e-12, abs=0
        )


def test_the_z_gate_on_one_replicate_reads_as_it_did():
    """One replicate has no variance (NaN at ddof=1), and no cell fails for it:
    a variance of 0 in its place failed every cell that differed."""
    rng = np.random.default_rng(12)
    bn = rng.poisson(80.0, size=(1, 4, 3)).astype(float)
    rr = rng.poisson(80.0, size=(1, 4, 3)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"), pytest.warns(RuntimeWarning):
        res = _screen(bn, rr)
    assert res["status"] == "pass" and res["max_mean_z"] == 0.0
