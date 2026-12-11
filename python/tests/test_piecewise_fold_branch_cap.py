"""A condition over a sum of many ``if()``s builds and runs (issue #2281).

sympy's ``piecewise_fold`` folds a sum or a product of ``Piecewise`` terms into
one ``Piecewise`` over every combination of their branches. BIOMD0000000988
(Westerhoff 2020) counts its lockdowns as a sum of 52 ``if(time > k*d, 1, 0)``
and reads the count in a condition, so the fold has 2^52 branches, and
``Simulator(model)`` never returned: the analytical Jacobian's parse folds the
condition (``_piecewise_of_if``), and the clock-threshold solve
(``_clock_affine_threshold``) and the periodic shape (``_periodic_shape``) fold
what they read; the other clock solves simplify too. Each now counts the
branches first, with :func:`bngsim._jacobian.piecewise_fold_branches`, and
declines its sympy form past a cap sized to the site's cost per branch.

These tests cover:

- the count is never below what the fold builds, drops combinations that
  cannot hold together as the fold does, and stops past its limit;
- each site declines past its cap and still folds under it, and the affine
  clock solve declines a step in the clock before it simplifies, not the clock
  in a branch's value;
- a model with a 40-term count in a condition builds and runs to the analytic
  answer, in a child process with a time limit so a regression fails, not hangs.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
import sympy as sp
from bngsim import _jacobian as J
from bngsim import _switch_sensitivity as S
from sympy.functions.elementary.piecewise import piecewise_fold

t, x, y = sp.symbols("t x y")


def _step(k):
    return sp.Piecewise((1, t > k), (0, True))


def _count_sum(n):
    return sp.Add(*[_step(k) for k in range(n)], evaluate=False)


@pytest.mark.parametrize(
    "expr",
    [
        _count_sum(1),
        _count_sum(3),
        _count_sum(6),
        _step(1) * sp.Piecewise((x, x > 0), (y, x < -1), (2, True)),
        sp.Piecewise((1, x < 1), (sp.Piecewise((2, x < 2), (3, True)), True)),
        sp.sin(_count_sum(2)) + _step(5),
        sp.Piecewise((_count_sum(2), x > 0), (_count_sum(3), True)),
    ],
    ids=["sum1", "sum3", "sum6", "product", "nested", "call", "branches-of-sums"],
)
def test_the_count_bounds_the_fold(expr):
    """Never fewer than the fold builds, and not far above it."""
    built = piecewise_fold(expr)
    size = len(built.args) if isinstance(built, sp.Piecewise) else 1
    count = J.piecewise_fold_branches(expr, limit=10**6)
    assert size <= count <= 2 * size


def test_terms_on_one_condition_count_as_one():
    # Seven rates switched on at one time fold to 2 branches, not 2^7: sympy
    # drops the combinations whose conditions contradict each other.
    T = sp.Symbol("T")
    expr = sp.Add(*[sp.Piecewise((sp.Symbol(f"k{i}"), t > T), (0, True)) for i in range(7)])
    assert len(piecewise_fold(expr).args) == 2
    assert J.piecewise_fold_branches(expr) == 2


def test_the_count_stops_past_its_limit():
    # Westerhoff's shape: steps at k*d, which nothing can order, so none drop.
    d = sp.Symbol("d")
    expr = sp.Add(*[sp.Piecewise((1, t > k * d), (0, True)) for k in range(52)])
    assert J.piecewise_fold_branches(expr) == J.PIECEWISE_FOLD_MAX_BRANCHES + 1
    assert J.piecewise_fold_branches(expr, limit=10) == 11


def test_the_default_limit_is_read_at_the_call(monkeypatch):
    monkeypatch.setattr(J, "PIECEWISE_FOLD_MAX_BRANCHES", 8)
    assert J.piecewise_fold_branches(_count_sum(4)) == 9
    monkeypatch.setattr(J, "PIECEWISE_FOLD_MAX_BRANCHES", 1000)
    assert J.piecewise_fold_branches(_count_sum(4)) == 16


def test_the_cap_is_a_branch_count_not_a_term_count():
    # A chain nested 63 deep folds to 64 branches, the cap; 64 deep is past it.
    # A sum of 6 two-way terms is 64 too, and of 7 is past it.
    def chain(n):
        expr = sp.Integer(0)
        for k in range(n):
            expr = sp.Piecewise((k + 1, t < k), (expr, True))
        return expr

    cap = J.PIECEWISE_FOLD_MAX_BRANCHES
    assert cap == 64
    assert J.piecewise_fold_branches(chain(63)) == cap
    assert J.piecewise_fold_branches(chain(64)) == cap + 1
    assert J.piecewise_fold_branches(_count_sum(6)) == cap
    assert J.piecewise_fold_branches(_count_sum(7)) == cap + 1


def test_a_chain_deeper_than_the_recursion_limit_is_counted():
    n = 2 * sys.getrecursionlimit()
    expr = sp.Integer(0)
    for k in range(n):
        expr = sp.Piecewise((k + 1, t < k), (expr, True), evaluate=False)
        hash(expr)  # as sympy's own construction does; a cold hash recurses
    assert J.piecewise_fold_branches(expr) == J.PIECEWISE_FOLD_MAX_BRANCHES + 1


# ─── the sites ─────────────────────────────────────────────────────────────
#
# A past-the-cap case is small enough that main gives its answer within seconds,
# so a lost guard fails these tests, and does not hang them.


def _law(n):
    count = " + ".join(f"if(T > {k}, 1, 0)" for k in range(n))
    return f"if(({count}) > 5, 2, 1)"


def test_the_jacobian_parse_declines_a_fold_past_the_cap():
    from bngsim._expr_sympy import parse_to_sympy

    assert parse_to_sympy(_law(6)) is not None  # 64 branches: folded as before
    assert parse_to_sympy(_law(7)) is None


def test_the_jacobian_parse_raises_no_sympy_form_past_the_cap(monkeypatch):
    from bngsim._expr_sympy import NoSymPyForm

    build = J._piecewise_of_if(sp)
    monkeypatch.setattr(J, "PIECEWISE_FOLD_MAX_BRANCHES", 4)
    assert isinstance(build((2, _count_sum(2) > 1), (1, True)), sp.Piecewise)  # 4 branches
    with pytest.raises(NoSymPyForm, match="branches"):
        build((2, _count_sum(3) > 1), (1, True))  # 8 branches


def _spy(monkeypatch, name):
    seen = []
    real = getattr(sp, name)
    monkeypatch.setattr(sp, name, lambda e, *a, **k: seen.append(e) or real(e, *a, **k))
    return seen


def test_the_clock_solve_declines_a_step_in_the_clock_before_simplifying(monkeypatch):
    # BIOMD0000000988's shape: the clock less a count of steps in the clock.
    # Not affine in the clock, so main declined it too, after a simplify that
    # took 1.7 s at 4 steps and 146 s at 9.
    steps = "+".join(f"if(((time()-T0)>({k}.0*d)),1.0,0.0)" for k in range(4))
    atom = f"(((time()-((({steps}))*d))-(np*pd)))<(T0-(d*(1.0-f)))"
    simplified = _spy(monkeypatch, "simplify")
    assert S._clock_affine_threshold(atom, {"time()"}) is None
    assert simplified == []


def test_the_clock_solve_keeps_the_clock_in_a_branch_value():
    # Not a step: the condition does not read the clock, and main solved it.
    got = S._clock_affine_threshold("if(u > 0, time() - tau, time()) > T0", {"time()"})
    assert got == ("time()", "Piecewise((T0 + tau, u > 0), (T0, True))")


def _param_count(n):
    return "(" + " + ".join(f"if(p > {k}, 1, 0)" for k in range(n)) + ")"


def test_the_clock_solves_decline_a_simplify_past_their_cap(monkeypatch):
    assert J.PIECEWISE_SIMPLIFY_MAX_BRANCHES == 16
    simplified = _spy(monkeypatch, "simplify")
    # 4 if()s are 16 branches, solved as before; 5 are 32, declined unsimplified.
    for solve, atom in [
        (S._clock_affine_threshold, "time() > {}"),
        (S._clock_monomial_threshold, "time()*time() > {}"),
        (S._clock_quadratic_thresholds, "time()*time() + time() > {}"),
        (S._clock_periodic_schedule, "time()-P*floor(time()/P) >= {}"),
    ]:
        before = len(simplified)
        assert solve(atom.format(_param_count(4)), {"time()"}) is not None, solve.__name__
        assert len(simplified) > before
        before = len(simplified)
        assert solve(atom.format(_param_count(5)), {"time()"}) is None, solve.__name__
        assert len(simplified) == before, solve.__name__


def test_the_periodic_shape_declines_a_fold_past_its_cap(monkeypatch):
    assert J.PIECEWISE_SHAPE_MAX_BRANCHES == 256
    scope = type("Scope", (), {"values": [], "param_idx": {}})()

    def residual(n):
        return "(" + " + ".join(f"if(time <= {k}, 1, 0)" for k in range(n)) + ") - 3"

    folds = _spy(monkeypatch, "piecewise_fold")
    assert S._periodic_shape(residual(3), {}, {}, scope) is not None
    assert len(folds) == 1  # under the cap the fold still runs
    assert S._periodic_shape(residual(9), {}, {}, scope) is None  # 512 branches
    assert len(folds) == 1


# ─── a model ───────────────────────────────────────────────────────────────

_CHILD = textwrap.dedent(
    """
    import sys, tempfile, os
    import bngsim

    count = " + ".join(f"if(time() > {k}, 1, 0)" for k in range(40))
    net = f'''begin parameters
        1 A0 0
    end parameters
    begin functions
        1 n_lock() {count}
        2 r() if(n_lock() > 5 && Atot < 1000, 2, 1)
    end functions
    begin species
        1 A() A0
    end species
    begin reactions
        1 0 1 r
    end reactions
    begin groups
        1 Atot 1
    end groups
    '''
    path = os.path.join(tempfile.mkdtemp(), "count40.net")
    open(path, "w").write(net)
    sim = bngsim.Simulator(bngsim.Model.from_net(path))
    r = sim.run(t_span=(0, 10), n_points=11, rtol=1e-10, atol=1e-12)
    print(repr(float(r.species["A()"][-1])), repr(float(r.species["A()"][5])))
    """
)


def test_a_count_of_forty_ifs_in_a_condition_builds_and_runs():
    # n_lock() > 5 holds from t = 5 on (k = 0..5 have passed), so A' = 1 then 2:
    # A(5) = 5 and A(10) = 5 + 2*5 = 15.
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    end, mid = (float(v) for v in proc.stdout.split()[-2:])
    assert end == pytest.approx(15.0, rel=1e-6, abs=0)
    assert mid == pytest.approx(5.0, rel=1e-6, abs=0)
