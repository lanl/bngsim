"""The switch table lists every comparison and kink of a model (issue #1922).

``bngsim._switch_table`` reads a model's expressions off the expression tree
and lists one switch per comparison or kink, with its condition as a root
function, its sides, its kind (a jump or a bend), what it reads, and contract
D8's marks. Nothing reads the table yet; phase 3 of #1781 does. What is
checked here:

* each construct gives the switches, residuals and kinds its definition says,
  and a comparison is a bend exactly where the ``if`` it decides is continuous
  across its surface;
* what a switch reads (parameters, time, a counter clock, state) follows
  functions and observables, and the clocks are contract D7's;
* the D8 marks fall on the branches that feed a restricted operation an
  argument that vanishes on the surface, and nowhere else;
* switches in event expressions and algebraic equations are listed where they
  are, and deep trees and cycles of functions are read without recursion;
* on the models the repository holds, the table holds every switch the previous engine's
  code handles, and the discontinuity suite's declared switches, as
  ``parity_checks/switch_table/oracle.py`` checks over the larger corpora.
"""

from __future__ import annotations

import functools
import importlib.util
import operator
import sys
import time
from pathlib import Path

import pytest
from bngsim._expr_tree import AlgebraicEquation, ExpressionSyntaxError, parse, to_exprtk
from bngsim._switch_table import (
    KINDS,
    READS,
    SURFACES,
    Event,
    ModelText,
    Reaction,
    TableSpec,
    read_switches,
    switch_table,
)

# X (0) is consumed by a reaction, so it is state; Y (1) is made at a rate that
# reads X, so it is state too.
_SPECIES = ("X", "Y")
_PARAMETERS = ("c", "d", "k", "n")
_X_TO_Y = Reaction((0,), (1,), "elementary", ("k",))


def _text(*functions: str, unread: tuple[int, ...] = (), **kw) -> ModelText:
    """A model whose functions ``f0``, ``f1``, ... are the texts given, each
    read by a reaction's rate unless its index is in ``unread``."""
    fns = tuple((f"f{i}", t) for i, t in enumerate(functions))
    reactions = (
        _X_TO_Y,
        *(
            Reaction((0,), (1,), "functional", (name,))
            for i, (name, _) in enumerate(fns)
            if i not in unread
        ),
    )
    kw.setdefault("parameters", tuple((p, "") for p in _PARAMETERS))
    kw.setdefault("species", _SPECIES)
    kw.setdefault("reactions", reactions)
    return ModelText(functions=fns, **kw)


def _table(*functions: str, **kw):
    return read_switches(_text(*functions, **kw))


def _one(*functions: str, **kw):
    (s,) = _table(*functions, **kw)
    return s


def _residual(s) -> str:
    return to_exprtk(s.residual)


def _same(a: str, b: str) -> bool:
    """Two texts are one tree."""
    symbols = {"X", "Y", *_PARAMETERS}
    return to_exprtk(parse(a, symbols=symbols)) == to_exprtk(parse(b, symbols=symbols))


# ─── Constructs and kinds ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "construct", "holds", "residual", "kind"),
    [
        ("if(X > c, 1, 0)", "compare", ">", "X-c", "jump"),
        ("if(X >= c, 1, 0)", "compare", ">=", "X-c", "jump"),
        ("if(X < c, 1, 0)", "compare", ">", "c-X", "jump"),
        ("if(X <= c, 1, 0)", "compare", ">=", "c-X", "jump"),
        ("if(X == c, 1, 0)", "compare", "==", "X-c", "jump"),
        ("if(X != c, 1, 0)", "compare", "!=", "X-c", "jump"),
        ("if(0 < X, 1, 0)", "compare", ">", "X", "jump"),
        ("if(X > 0, 1, 0)", "compare", ">", "X", "jump"),
        ("if(0 > X, 1, 0)", "compare", ">", "-X", "jump"),
        ("if(X, 1, 2)", "truth", "!=", "X", "jump"),
        ("max(X, c)", "max", ">=", "X-c", "bend"),
        ("min(X, c)", "min", ">=", "c-X", "bend"),
        ("abs(X - c)", "abs", ">=", "X-c", "bend"),
        ("sgn(X - c)", "sgn", ">", "X-c", "jump"),
        ("sign(X - c)", "sign", ">", "X-c", "jump"),
        ("floor(X)", "floor", "", "X", "jump"),
        ("ceil(X)", "ceil", "", "X", "jump"),
        ("trunc(X)", "trunc", "", "X", "jump"),
        ("frac(X)", "frac", "", "X", "jump"),
        ("round(X)", "round", "", "X", "jump"),
        ("rint(X)", "rint", "", "X", "jump"),
        ("roundn(X, 2)", "roundn", "", "X*10^2", "jump"),
        ("X % c", "mod", "", "X/c", "jump"),
        ("mod(X, c)", "mod", "", "X/c", "jump"),
        ("equal(X, c)", "equal", "==", "X-c", "jump"),
        ("not_equal(X, c)", "not_equal", "!=", "X-c", "jump"),
    ],
)
def test_each_construct_is_one_switch_with_its_residual_and_kind(
    text, construct, holds, residual, kind
):
    s = _one(text)
    assert (s.construct, s.holds, s.kind) == (construct, holds, kind)
    assert _same(_residual(s), residual), _residual(s)
    assert s.kind in KINDS and s.reads in READS and s.surfaces in SURFACES
    assert (s.where, s.owner, s.part) == ("function", "f0", 0)
    assert s.in_rhs


@pytest.mark.parametrize(
    ("construct", "surfaces"),
    [("floor", "integers"), ("ceil", "integers"), ("round", "half-integers"), ("abs", "zero")],
)
def test_a_step_function_has_a_surface_at_each_integer_or_half_integer(construct, surfaces):
    assert _one(f"{construct}(X)").surfaces == surfaces


def test_a_comparison_and_a_kink_have_their_two_sides():
    cmp_ = _one("if(X > c, 2, 3)")
    assert [to_exprtk(n) for n in cmp_.sides] == ["1", "0"]
    mx = _one("max(X, c)")
    assert [to_exprtk(n) for n in mx.sides] == ["X", "c"]
    ab = _one("abs(X - c)")
    assert _same(to_exprtk(ab.sides[0]), "X-c") and _same(to_exprtk(ab.sides[1]), "-(X-c)")
    assert _one("floor(X)").sides is None


def test_an_n_ary_max_is_a_left_fold_with_a_switch_per_argument_after_the_first():
    a, b = _table("max(X, Y, c)")
    assert (a.part, b.part) == (0, 1)
    assert _same(_residual(a), "X-Y")
    assert _same(_residual(b), "max(X, Y)-c")
    assert a.kind == b.kind == "bend"
    lo, hi = _table("min(X, Y, c)")
    assert _same(_residual(lo), "Y-X") and _same(_residual(hi), "c-min(X, Y)")


def test_clamp_iclamp_and_inrange_have_a_switch_per_bound():
    lo, hi = _table("clamp(c, X, d)")
    assert [(s.part, s.holds) for s in (lo, hi)] == [(0, ">="), (1, ">=")]
    assert _same(_residual(lo), "X-c") and _same(_residual(hi), "d-X")
    # With d below c, clamp gives c below X = c and d above it; at X = d it
    # gives c on both sides. Its bounds must be shown in order for a bend.
    assert (lo.kind, hi.kind) == ("jump", "bend")
    for text in ("clamp(0, X, 1)", "clamp(c, X, c + 1)", "clamp(0, X, exp(k))", "clamp(c, X, c)"):
        assert [s.kind for s in _table(text)] == ["bend", "bend"], text
    # iclamp is continuous at either bound, and jumps from lo to hi at their
    # midpoint.
    parts = _table("iclamp(c, X, d)")
    assert [(s.part, s.holds, s.kind) for s in parts] == [
        (0, ">", "bend"),
        (1, ">", "bend"),
        (2, ">=", "jump"),
    ]
    assert _same(_residual(parts[2]), "c+d-2*X")
    a, b = _table("inrange(c, X, d)")
    assert (a.construct, a.kind, b.kind) == ("inrange", "jump", "jump")


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        # ExprTk's max and min drop an argument after the first that is not a
        # number (max(a, NaN) is a), so where the residual stops being one
        # the kink may change side: max(-c, sqrt(X - k)) is -c below k and 0
        # at it. Its sides must meet at that edge.
        ("max(0, sqrt(X - k))", ["bend"]),
        ("max(0 - c, sqrt(X - k))", ["jump"]),
        ("min(c, sqrt(X - k))", ["jump"]),
        # Four arguments are taken in pairs, max(max(a, b), max(c, d)), which
        # drops d with c.
        ("max(0 - c, 0 - c, sqrt(X - k), c)", ["bend", "jump", "jump"]),
        # clamp drops a bound that is not a number, and iclamp gives the other
        # bound for it.
        ("clamp(sqrt(X - k), X, d)", ["jump", "bend"]),
        # The bound above is 1 or more, or no number, so the one below meets X
        # at 0 either way.
        ("clamp(0, X, sqrt(Y - k) + 1)", ["bend", "jump"]),
        ("iclamp(sqrt(X - k), X, d)", ["jump", "bend", "jump"]),
        # logn(x, b) is log(x)/log(b): not a number below b = 0, and 0 just
        # above it.
        ("max(0 - c, logn(2, X - k))", ["jump"]),
        ("min(c, logn(2, X - k))", ["jump"]),
        # abs passes a value that is not a number on.
        ("abs(sqrt(X - k))", ["bend"]),
        ("abs(sqrt(X - k) - c)", ["bend"]),
        # Each changes side across atan2's cut, where the value jumps.
        ("abs(atan2(X - c, -1) - d)", ["jump"]),
        ("max(atan2(X - c, -1), d)", ["jump"]),
        # Each changes side where its residual changes sign through a pole,
        # and its value jumps there: max(-c, tanh(1/(X - k))) is -c below k
        # and 1 above, clamp(0, 1/(X - k), 1) is 0 below k and 1 above, and
        # tanh(max(0, 1/(X - k))) is 0 below k and 1 above.
        ("max(0 - c, tanh(1/(X - k)))", ["jump"]),
        ("max(0 - c, atan(1/(X - k)))", ["jump"]),
        ("clamp(0, 1/(X - k), 1)", ["jump", "jump"]),
        ("tanh(max(0, 1/(X - k)))", ["jump"]),
        ("max(0, k*X/(c + X) - d)", ["jump"]),
        ("max(0, k*X/(1 + exp(X)) - d)", ["bend"]),
        # Values are read as real numbers, not as doubles: past X = 709.78,
        # exp(X)/(1 + exp(X)) is inf/inf, which max drops, so the engine's
        # value falls from 1 to c there. Past X = 745, exp(0 - X) is 0, and
        # the quotient below is 0/0. The docs say so.
        ("max(c, exp(X)/(1 + exp(X)))", ["bend"]),
        ("max(c, exp(0 - X)/exp(0 - X))", ["bend"]),
    ],
)
def test_a_kink_may_change_side_where_its_residual_stops_being_a_number(text, kinds):
    assert [s.kind for s in _table(text)] == kinds


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        # Continuous: the branches differ by a multiple of the residual, or by
        # terms that each hold a positive power of it.
        ("if(X > c, X - c, 0)", "bend"),
        ("if(X > c, X, c)", "bend"),
        ("if(X > c, k*(X - c), 0)", "bend"),
        ("if(X > c, (X - c)^2, 0)", "bend"),
        ("if(X > c, (X - c)^1.5, 0)", "bend"),
        ("if(X > c, (X - c)*exp(Y), 0)", "bend"),
        ("if(2*X > c, X - c/2, 0)", "bend"),
        ("if(X > c, X^2, c^2)", "bend"),
        ("if(X > c, 0, c - X)", "bend"),
        ("if(c > X, X - c, 0)", "bend"),
        ("if(X/k > c, X - c*k, 0)", "bend"),
        # Solved for a power of a name, or of a sum. A fractional power is not
        # a number below 0, where the comparison is false, so the branches
        # must meet there too.
        ("if(X^0.5 > c, X^0.5*(X^0.5 - c), 0)", "bend"),
        ("if(X^(2.0/3.0) > c, k*X^(4.0/3.0) - k*c*X^(2.0/3.0), 0)", "bend"),
        (
            "if(1 - k*(c + X)^(2.0/3.0) > d, (c + X)^(2.0/3.0)*(1 - k*(c + X)^(2.0/3.0) - d), 0)",
            "bend",
        ),
        ("if(X^0.5 > c, X - c, 0)", "jump"),
        # Where they do not, the if jumps at the edge for some value of the
        # parameters: at X = 0 for c < 0, from 0 to -c.
        ("if(X^0.5 > c, X^0.5 - c, 0)", "jump"),
        ("if(X^(2.0/3.0) > c, k*X^(4.0/3.0) - k*c^2, 0)", "jump"),
        ("if(1 - k*(c + X)^(2.0/3.0) > d, 1 - k*(c + X)^(2.0/3.0) - d, 0)", "jump"),
        ("if(sqrt(X - k) < c, c - sqrt(X - k), 0)", "jump"),
        ("if(sqrt(X - k) > -c, sqrt(X - k) + c, 0)", "jump"),
        ("if((X^3)^(1.0/3.0) > c, (X^3)^(1.0/3.0) - c, 0)", "jump"),
        ("if(acos(X) > -c, acos(X) + c, 0)", "jump"),
        ("if(asin(X) > c, asin(X) - c, 0)", "jump"),
        ("if(sqrt(X)*Y > 0, sqrt(X)*Y, 0)", "bend"),
        # An argument shown not 0 anywhere has no edge to cross.
        ("if(sqrt(1 + exp(X)) > c, sqrt(1 + exp(X)) - c, 0)", "bend"),
        ("if((X - c)^1.5 > 0, (X - c)^1.5, 0)", "bend"),
        # atan2 jumps across its cut, which no switch holds: from pi to -pi
        # where its first argument changes sign and its second is negative.
        ("if(atan2(X - c, -1) > d, atan2(X - c, -1) - d, 0)", "jump"),
        ("if(atan2(X - c, -1) > d, Y, Y)", "bend"),
        # A residual solved only where the solved form's divisor is not 0 on
        # it: (X - c)*(Y + 1), written out, is 0 at Y = -1 too, whatever X is.
        ("if(X*Y + X > c*Y + c, X - c, 0)", "jump"),
        # A negative power of the factor solved for: 1/X - 1 is 1/c - 1 there.
        ("if(X > c, 1/X - 1, 0)", "jump"),
        # A multiple of a residual not solved for any name (X^2 + X).
        ("if(X^2 + X > c, (X^2 + X - c)*Y, 0)", "bend"),
        # A power of the residual itself, 0 on each of its parts.
        ("if(X*Y > c*Y, (X*Y - c*Y)^1.5, 0)", "bend"),
        # pow is ^.
        ("if(X > c, pow(X - c, 1.5), 0)", "bend"),
        ("if(X > c, (X - c)*pow(X - c, 2), 0)", "bend"),
        ("if(X > c, (X - c)*pow(X - c, n), 0)", "jump"),
        # A jump: the branches differ on the surface, or by a negative power of
        # the residual.
        ("if(X > c, X, d)", "jump"),
        ("if(X > c, 1, 0)", "jump"),
        ("if(X > c, 1/(X - c), 0)", "jump"),
        ("if(X > c, X - d, 0)", "jump"),
        ("if(X > c, Y - c, 0)", "jump"),
        # Continuous only where a parameter is above 1: listed as a jump, the
        # conservative reading.
        ("if(X > c, (X - c)^(n - 1), 0)", "jump"),
        # A divisor 0 on the surface too: the branch tends to a value other
        # than 0 there (X/(X*Y + X) is 1/(Y + 1)).
        ("if(X > 0, X/(X*Y + X), 0)", "jump"),
        ("if(X > 0, X/(X + X^2), 0)", "jump"),
        ("if(X > 0, X/sin(X), 0)", "jump"),
        ("if(X > 0, X/(exp(X) - 1), 0)", "jump"),
        ("if(X > c, (X - c)/sin(X - c), 0)", "jump"),
        ("if(X > c, (X - c)/(X^2 - c^2), 0)", "jump"),
        ("if(time() > c, (time() - c)/sin(time() - c), 0)", "jump"),
        ("if(time() > c, (time() - c)/(time()^2 - c^2), 0)", "jump"),
        ("if(X > c, (X - c)^1.5/(X - c)^2, 0)", "jump"),
        # A factor not finite on the surface: (X - c)*cot(X - c) tends to 1.
        ("if(X > 0, X*exp(1/X), 0)", "jump"),
        ("if(X > c, (X - c)*cot(X - c), 0)", "jump"),
        # A divisor shown not 0 on the surface, and a factor shown finite.
        ("if(X > c, (X - c)/Y, 0)", "bend"),
        ("if(X > c, (X - c)/(X - c + 1), 0)", "bend"),
        # A divisor 0 on the surface only where a state or the parameters take
        # one value: c*Y + 1 at Y = -1/c, 2*c at c = 0, k at k = 0, c - d at
        # c = d, k*Y at Y = 0, c*Y + k at Y = -k/c. There the branch is 0/0,
        # a singularity of the model, and a bend makes no promise; at every
        # other value it is continuous across the surface.
        ("if(X > c, (X - c)/(X*Y + 1), 0)", "bend"),
        ("if(X > c, (X - c)/(X^2 + 1), 0)", "bend"),
        ("if(X > c, (X - c)/(k + X - c), 0)", "bend"),
        ("if(X > c, (X - c)/(X - d), 0)", "bend"),
        ("if(X > c, (X - c)/(k*Y + X - c), 0)", "bend"),
        ("if(Y > d, 1 - d/Y, 0)", "bend"),
        ("if(X > c, (X - c)/(X*Y + k), 0)", "bend"),
        ("if(X > c, (X - c)/(Y^2 + k), 0)", "bend"),
        ("if(X > c, (X - c)/(1 + exp(-X)), 0)", "bend"),
        ("if(X > c, (X - c)/max(Y, 0.01), 0)", "bend"),
        ("if(time() < c + d, k*((time() - c)/d)^(n - 1)*(1 - (time() - c)/d), 0)", "bend"),
        ("if(X > c, (X - c)/exp(Y), 0)", "bend"),
        ("if(X/c > 1, X - c, 0)", "bend"),
        # A threshold that is a root of parameters, and a residual scaled by
        # a number, a parameter or a factor not 0: each is a multiple of it.
        ("if(X > sqrt(k), X - sqrt(k), 0)", "bend"),
        ("if(X > sqrt(c - d), X - sqrt(c - d), 0)", "bend"),
        ("if(X > c, (2*X - 2*c)^0.5, 0)", "bend"),
        ("if(k*X - k*c > 0, (k*X - k*c)^0.5, 0)", "bend"),
        ("if(k*(X - c) > 0, (k*(X - c))^0.5, 0)", "bend"),
        ("if(exp(Y)*(X - c) > 0, (exp(Y)*(X - c))^0.5, 0)", "bend"),
        # A divisor that is 0 over a region (a step, a clamp, a choice) is not
        # read as a free factor, 0 only on a set of measure zero.
        ("if(X > c, (X - c)/max(Y - d, 0), 0)", "jump"),
        ("if(X > c, (X - c)/floor(Y), 0)", "jump"),
        ("if(X > c, (X - c)/if(Y > d, 1, 0), 0)", "jump"),
        # So is a factor that is infinite over a region, though it reads
        # nothing the surface reads: log(0) for every Y below d.
        ("if(X > c, (X - c)*log(max(Y - d, 0)), 0)", "jump"),
        ("if(X > c, (X - c)*log(Y), 0)", "bend"),
        # root(x, n) is x^(1/n): its pole is at n = 0.
        ("if(X > c, (X - c)*root(Y, X - c), 0)", "jump"),
        # A built-in whose value on the surface its argument shows.
        ("if(X > c, sin(X - c)*Y, 0)", "bend"),
        ("if(X > c, exp(X - c) - 1, 0)", "bend"),
        ("if(X > c, log(X/c), 0)", "bend"),
        ("if(X > c, cos(X - c) - 1, 0)", "bend"),
        ("if(X > c, sin(X) - sin(c), 0)", "jump"),
        # A residual that changes sign through a pole switches there too: 1 -
        # c/X at X = 0, where X - c is -c; X/Y - c at Y = 0, where X - c*Y is
        # X and X/Y - c not finite; (X - c)/sin(X - c)^2 at X = c itself.
        ("if(1 - c/X > 0, X - c, 0)", "jump"),
        ("if(1 - c/X > 0, X*(X - c), 0)", "bend"),
        ("if(X/Y > c, X/Y - c, 0)", "jump"),
        ("if(X/Y > c, X - c*Y, 0)", "jump"),
        ("if(X/Y > c, Y*(X - c*Y), 0)", "bend"),
        ("if((X - c)/sin(X - c)^2 > 0, (X - c)/sin(X - c)^2, 0)", "jump"),
        ("if(log(X) > c, log(X) - c, 0)", "jump"),
        # A residual that is a product is 0 where either factor is: the
        # branches must differ by 0 on each.
        ("if(X*Y > 0, X, 0)", "jump"),
        ("if(X*Y > c*Y, X - c, 0)", "jump"),
        ("if(X*Y > 0, X*Y, 0)", "bend"),
        ("if(X*Y > c*Y, (X - c)*Y, 0)", "bend"),
        # A square root of a square is a magnitude, not the name.
        ("if(X > c, sqrt(X^2) - c, 0)", "jump"),
        ("if(X > c, (X^2)^0.5 - c, 0)", "jump"),
        ("if(X > c, (X^4)^0.5 - c^2, 0)", "bend"),
        # Where c < 0, |c| on one side and c on the other.
        ("if(X > c, sqrt(X^2), X)", "jump"),
        ("if(X > c, (X^2)^0.5, X)", "jump"),
        # Powers whose sum is 0 up to rounding: X^0 is 1.
        ("if(X > 0, X^0.1*X^0.2/X^0.3, 0)", "jump"),
        ("if(X > c, (X - c)^0.1*(X - c)^0.2/(X - c)^0.3, 0)", "jump"),
        # A divisor that is 0 on the surface however it is written: on X = c,
        # (X/c)^k is 1^k, which is 1, so this branch is c/k beside the surface
        # and 0 on the other side. The algebra reads (X/c)^k as a factor of its
        # own; the value worked out at drawn values of c, k and X shows it is
        # 0 there, and so do the others.
        ("if(X > c, (X - c)/((X/c)^k - 1), 0)", "jump"),
        ("if(X > c, (X - c)/(k^(X - c) - 1), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt(X^2) - c), 0)", "jump"),
        ("if(X > c, (X - c)/(X/(k + X) - c/(k + c)), 0)", "jump"),
        ("if(X > c, log(X/c)/((X/c)^k - 1), 0)", "jump"),
        ("if(X > c, (X - c)/(1 - (c/X)^k), 0)", "jump"),
        ("if(X > c, (X - c)/(1/(k + X) - 1/(k + c)), 0)", "jump"),
        ("if(X > c, (X - c)/(1/(1 + (c/X)^k) - 0.5), 0)", "jump"),
        ("if(X > c, (X - c)/(X^2/(k^2 + X^2) - c^2/(k^2 + c^2)), 0)", "jump"),
        ("if(time() > c, (time() - c)/((time()/c)^k - 1), 0)", "jump"),
        # Where it is not 0: (X/c)^k + 1 is 2 on X = c.
        ("if(X > c, (X - c)/((X/c)^k + 1), 0)", "bend"),
        ("if(X > c, (X - c)/(X/(k + X) + c/(k + c)), 0)", "bend"),
    ],
)
def test_a_comparison_is_a_bend_exactly_where_the_if_it_decides_is_continuous(text, kind):
    # The comparison is the first switch; a max in a branch is one of its own.
    assert _table(text)[0].kind == kind


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        # A and B are both species 0, and Xo is X: a second name for what
        # the surface reads is no free factor.
        ("if(A > c, (A - c)/(B - c), 0)", "jump"),
        ("if(Xo > c, (Xo - c)/(X - c), 0)", "jump"),
        ("if(A + B > c, (A - B)/(A - B + Y), 0)", "jump"),
        # T is X + Y: tied to the sum of two names, not to either.
        ("if(T > c, (T - c)/(Xo + Yo - c), 0)", "jump"),
        ("if(Xo + Yo > c, (Xo + Yo - c)/(T - c), 0)", "jump"),
        ("if(Xo > c, (Xo - c)/(T - c), 0)", "bend"),
        ("if(Xo > c, (Xo - c)/(Yo - c), 0)", "bend"),
        # Two names other than the surface's, tied to each other.
        ("if(Yo > c, (Yo - c)/(A - B + X - c), 0)", "jump"),
    ],
)
def test_names_for_the_same_species_are_not_read_as_free(text, kind):
    observables = (
        ("A", ((0, 1.0),)),
        ("B", ((0, 1.0),)),
        ("Xo", ((0, 1.0),)),
        ("Yo", ((1, 1.0),)),
        ("T", ((0, 1.0), (1, 1.0))),
    )
    assert _table(text, observables=observables)[0].kind == kind


def test_a_comparison_that_decides_no_if_is_a_jump():
    # Its value, 1 or 0, is what the expression reads.
    assert _one("k*(X > c)").kind == "jump"


def test_a_value_read_as_a_truth_value_is_a_switch_but_a_comparison_is_not_two():
    s = _one("if(X > c, 1, 0)")
    assert s.construct == "compare"
    t = _one("if(X - c, 1, 0)")
    assert (t.construct, t.holds) == ("truth", "!=")
    # A truth-valued built-in is its own switch only.
    assert [s.construct for s in _table("if(equal(X, c), 1, 0)")] == ["equal"]


def test_both_comparisons_of_a_logical_condition_are_switches():
    a, b = _table("if(X > c && Y < d, 1, 0)")
    assert _same(_residual(a), "X-c") and _same(_residual(b), "d-Y")


# ─── Surfaces ─────────────────────────────────────────────────────────────────


def test_switches_that_cross_together_share_a_surface():
    table = _table(
        "if(X > c, 1, 0)",
        "if(c >= X, 2, 3)",
        "if(2*X > 2*c, 4, 5)",
        "if(k*X > k*c, 6, 7)",
        "if(X > d, 8, 9)",
        "floor(X)",
        "floor(X)",
        "floor(2*X)",
    )
    assert [s.surface for s in table] == [0, 0, 0, 0, 4, 5, 5, 7]


# ─── What a switch reads ──────────────────────────────────────────────────────

# C (2) is made at the constant rate k and nothing consumes it: a counter
# clock.
_CLOCK = dict(
    species=("X", "Y", "C"),
    reactions=(
        _X_TO_Y,
        Reaction((), (2,), "elementary", ("k",)),
        Reaction((0,), (1,), "functional", ("f0",)),
    ),
    observables=(("C_obs", ((2, 1.0),)), ("XC", ((0, 1.0), (2, 1.0)))),
)


@pytest.mark.parametrize(
    ("text", "reads"),
    [
        ("if(c > d, 1, 0)", "parameter"),
        ("if(time() > c, 1, 0)", "time"),
        ("if(C > c, 1, 0)", "clock"),
        ("if(C_obs > c, 1, 0)", "clock"),
        ("if(C + time() > c, 1, 0)", "clock"),
        ("if(X > c, 1, 0)", "state"),
        ("if(XC > c, 1, 0)", "state"),
        ("if(C + X > c, 1, 0)", "state"),
    ],
)
def test_what_a_condition_reads(text, reads):
    s = _one(text, **_CLOCK)
    assert s.reads == reads
    if reads == "clock":
        assert s.clocks == frozenset({2})


def test_what_a_condition_reads_follows_functions_and_derived_parameters():
    table = _table(
        "X*k",
        "time()*k",
        "if(f0 > c, 1, 0)",
        "if(f1 > c, 1, 0)",
        "if(p > c, 1, 0)",
        parameters=(*((p, "") for p in _PARAMETERS), ("p", "c*d")),
    )
    assert [s.reads for s in table] == ["state", "time", "parameter"]
    assert table[0].names == frozenset({"X", "k", "c"})
    assert table[2].names == frozenset({"c", "d"})


def test_a_delayed_value_is_marked_through_functions():
    s = _one("if(delay(X, 1) > c, 1, 0)")
    assert s.delayed
    table = _table("delay(X, k)", "if(f0 > c, 1, 0)")
    assert [s.delayed for s in table] == [True]
    assert not _one("if(X > c, 1, 0)").delayed


def test_a_name_an_observable_and_a_species_share_is_the_observables():
    # The engine binds a name to a parameter, else an observable, else a
    # species. T the species is a clock (made at k, never consumed); T the
    # observable counts X, which is state.
    s = _one(
        "if(T > c, 1, 0)",
        species=("X", "Y", "T"),
        reactions=(
            _X_TO_Y,
            Reaction((), (2,), "elementary", ("k",)),
            Reaction((0,), (1,), "functional", ("f0",)),
        ),
        observables=(("T", ((0, 1.0),)),),
    )
    assert (s.reads, s.clocks) == ("state", frozenset())
    # Nor is a species made at a rate that reads T a clock: T is X.
    clocks = _clocks(
        species=("X", "Y", "T", "Z"),
        parameters=(("k", ""),),
        functions=(("r", "k*T"),),
        reactions=(_X_TO_Y, Reaction((), (3,), "functional", ("r",), whole_flux=True)),
        observables=(("T", ((0, 1.0),)),),
    )
    assert set(clocks) == {"T"}


def test_a_name_no_one_declares_is_read_as_state_and_reported():
    table = _table("if(W > c, 1, 0)")
    assert table[0].reads == "state"
    assert table.unresolved == frozenset({"W"})


def test_a_bare_time_is_the_clock_unless_the_model_has_a_symbol_of_that_name():
    """ExprTk calls a function of no arguments without its brackets, so the
    engine reads a bare ``time`` as ``time()``, and the table reads it so too:
    in a function, a derived parameter and each formula of an event. It is no
    part of a longer name, and a model's own parameter or observable of that
    name is what the bare word reads (#776)."""
    from bngsim._bngsim_core import ModelBuilder

    def text(own=None):
        b = ModelBuilder()
        b.add_parameter("k", 2.0)
        b.add_parameter("x2time", 1.0)
        b.add_parameter("time_", 1.0)
        x = b.add_species("X", 5.0)
        if own == "parameter":
            b.add_parameter("time", 7.0)
        if own == "observable":
            b.add_observable("time", [(x, 1.0)])
        b.add_function("f", "if(time/k>=1,x2time*time_,2time+1.5e1time+time ())")
        b.add_event("e", "time>k", [(x, "k*time")], delay_expr="0.1*time", priority_expr="time")
        core = b.build()
        return core, ModelText.of(core)

    core, read = text()
    assert dict(read.functions)["f"] == (
        "if(time()/k>=1,x2time*time_,2time()+1.5e1time()+time ())"
    )
    (e,) = read.events
    assert (e.trigger, e.assignments, e.delay, e.priority) == (
        "time()>k",
        ((0, "k*time()"),),
        "0.1*time()",
        "time()",
    )
    # What the engine makes of it: 2*0.5 + 15*0.5 + 0.5 before 2, and 1 after.
    assert core._eval_functions(0.5, [5.0])["f"] == 9.0
    assert core._eval_functions(3.0, [5.0])["f"] == 1.0
    table = read_switches(read)
    assert {s.reads for s in table} == {"time"} and table.unresolved == frozenset()
    for own, value in (("parameter", 1.0), ("observable", 1.0)):
        core, read = text(own)
        assert dict(read.functions)["f"].startswith("if(time/k>=1,")
        assert core._eval_functions(0.5, [5.0])["f"] == value
        assert "time" not in {s.reads for s in read_switches(read)}


def test_a_cycle_of_functions_is_read_as_state_without_recursing():
    table = _table("f1 + 1", "f0 + 1", "if(f0 > c, 1, 0)", "if(f3 > c, 1, 0)")
    assert [s.reads for s in table] == ["state", "state"]


def test_a_function_the_tree_cannot_read_raises_rather_than_hide_its_switches():
    # ExprTk has no function named xor: it is an operator only.
    with pytest.raises(ExpressionSyntaxError):
        _table("if(xor(X > c, Y > d), 1, 0)")
    with pytest.raises(ExpressionSyntaxError):
        _table("X", parameters=(*((p, "") for p in _PARAMETERS), ("p", "if(X > , 1, 0)")))


# ─── Clocks (contract D7) ─────────────────────────────────────────────────────


def _clocks(**kw):
    return {c.name: c for c in read_switches(ModelText(**kw)).clocks}


def test_a_species_made_at_a_constant_rate_and_never_consumed_is_a_clock():
    clocks = _clocks(parameters=(("k", ""),), functions=(("f0", "X"),), **_CLOCK)
    assert set(clocks) == {"C"}
    c = clocks["C"]
    assert (c.species, c.made, c.event_set, c.observables) == (2, True, False, ("C_obs",))


def test_a_species_nothing_changes_is_a_clock_at_rate_0_and_an_event_may_set_it():
    clocks = _clocks(
        species=("X", "Y", "Z"),
        parameters=(("k", ""),),
        reactions=(_X_TO_Y,),
        events=(Event("e", "time() > 1", assignments=((2, "5"),)),),
    )
    assert set(clocks) == {"Z"}
    assert (clocks["Z"].made, clocks["Z"].event_set) == (False, True)


def test_what_a_name_reads_is_read_again_once_the_clocks_are_known():
    # Y's rate reads f0 while the clocks are being found, before C is known to
    # be one; the switch that reads f0 reads the clock all the same.
    s = _one(
        "2*C",
        "if(f0 > c, 1, 0)",
        species=("X", "Y", "C"),
        reactions=(
            Reaction((), (2,), "elementary", ("k",)),
            Reaction((), (1,), "functional", ("f0",)),
        ),
    )
    assert (s.reads, s.clocks) == ("clock", frozenset({2}))


def test_a_rate_reading_a_clock_at_rate_0_is_constant():
    # Z is held between events; C is made at k*Z, a constant rate.
    clocks = _clocks(
        species=("X", "Y", "Z", "C"),
        parameters=(("k", ""),),
        functions=(("r", "k*Z"),),
        reactions=(_X_TO_Y, Reaction((), (3,), "functional", ("r",), whole_flux=True)),
    )
    assert set(clocks) == {"Z", "C"}
    assert clocks["C"].made and not clocks["Z"].made


@pytest.mark.parametrize(
    ("functions", "reactions", "extra"),
    [
        # Consumed.
        (
            (),
            (Reaction((), (2,), "elementary", ("k",)), Reaction((2,), (), "elementary", ("k",))),
            {},
        ),
        # Made at a rate that reads time, or state.
        ((("r", "k*time()"),), (Reaction((), (2,), "functional", ("r",), whole_flux=True),), {}),
        ((("r", "k*X"),), (Reaction((), (2,), "functional", ("r",), whole_flux=True),), {}),
        # Made at a rate the engine multiplies by a reactant.
        ((), (Reaction((0,), (0, 2), "elementary", ("k",)),), {}),
        # Michaelis-Menten.
        ((), (Reaction((), (2,), "mm", ("k",)),), {}),
        # In a compartment whose size moves.
        ((), (Reaction((), (2,), "elementary", ("k",)),), {"live_volume": frozenset({2})}),
    ],
)
def test_what_is_no_clock(functions, reactions, extra):
    clocks = _clocks(
        species=("X", "Y", "C"),
        parameters=(("k", ""),),
        functions=functions,
        reactions=(_X_TO_Y, *reactions),
        **extra,
    )
    assert "C" not in clocks


def test_a_fixed_species_is_a_clock_at_rate_0():
    clocks = _clocks(
        species=("X", "Y"),
        parameters=(("k", ""),),
        reactions=(_X_TO_Y,),
        fixed=frozenset({0}),
    )
    assert "X" in clocks and not clocks["X"].made


# ─── Where a switch is ────────────────────────────────────────────────────────


def test_switches_in_events_and_algebraic_equations_are_listed_where_they_are():
    table = _table(
        "if(X > c, 1, 0)",
        events=(
            Event(
                "e",
                trigger="time() > c",
                assignments=((0, "if(X > d, 1, 0)"),),
                delay="max(X, c)",
                priority="abs(X)",
            ),
        ),
        algebraic=(
            "if(Y > c, Y - c, 0) - X",
            AlgebraicEquation(parse("floor(Y) - X", symbols={"X", "Y"})),
        ),
    )
    assert [(s.where, s.owner) for s in table] == [
        ("function", "f0"),
        ("event trigger", "e"),
        ("event delay", "e"),
        ("event priority", "e"),
        ("event assignment", "e[0]"),
        ("algebraic", "algebraic 0"),
        ("algebraic", "algebraic 1"),
    ]
    # An algebraic equation is part of the system the run solves.
    assert [s.in_rhs for s in table] == [True] + [False] * 4 + [True] * 2
    assert table[5].kind == "bend"


def test_a_switch_no_rate_law_reads_is_listed_and_says_so():
    a, b = _table("if(X > c, 1, 0)", "if(X > d, 1, 0)", unread=(1,))
    assert (a.in_rhs, b.in_rhs) == (True, False)


def test_a_switch_knows_its_path_in_its_expression():
    a, b = _table("k*if(X > c, 1, if(Y > d, 2, 3))")
    assert a.path == (1, 0)
    assert b.path == (1, 2, 0)


def test_table_functions_have_a_surface_at_each_knot():
    tables = (
        TableSpec("s", None, "step", (0.0, 1.0, 2.0)),
        TableSpec("l", None, "linear", (0.0, 5.0)),
        TableSpec("x", "X", "linear", (1.0, 2.0)),
    )
    step, linear, at_x = _table("tfun_s()", "tfun_l()", "tfun_x()", tables=tables)
    assert (step.construct, step.surfaces, step.knots, step.kind) == (
        "table",
        "knots",
        (0.0, 1.0, 2.0),
        "jump",
    )
    assert (linear.kind, linear.reads, at_x.reads) == ("bend", "time", "state")
    inline_step, inline = _table(
        'tfun([0, 1, 2], [0, 1, 0], time(), method=>"step")', "tfun([0, 3], [1, 2], X)"
    )
    assert (inline_step.kind, inline_step.knots, inline_step.reads) == (
        "jump",
        (0.0, 1.0, 2.0),
        "time",
    )
    assert (inline.kind, inline.knots, inline.reads) == ("bend", (0.0, 3.0), "state")


# ─── Contract D8's marks ──────────────────────────────────────────────────────


def _marks(*functions: str, **kw):
    table = _table(*functions, **kw)
    return table, {(m.switch, m.side, m.op, m.on_surface) for m in table.marks}


def test_a_table_s_marks_come_in_a_fixed_order():
    # The operations under a branch are found as a set, whose order changes
    # from run to run; the marks are sorted.
    table = _table(
        "if(X > c, sqrt(X - c) + log(X - c) + k/(X - c) + log2(X - c), sqrt(c - X) + k/(X - c))"
    )
    keys = [(m.switch, m.side, m.op, m.owner, m.text, m.on_surface) for m in table.marks]
    assert len(keys) > 3 and keys == sorted(keys)


@pytest.mark.parametrize(
    "text",
    [
        "abs(X - c)/(X - c)",
        "max(0, X - c)/(X - c)",
        "if(X > c, X - c, 0)/(X - c)",
        "abs(X - c) + 1/(X - c)",
    ],
)
def test_a_division_the_switch_does_not_reach_is_not_its_mark(text):
    # Each is not finite on X = c whichever side is taken: the divisor is 0
    # there without the switch. Each is a jump, as sgn(X - c) is, and is not
    # marked. (X - c)/abs(X - c), whose divisor is the kink's side, is marked
    # on both.
    table, marks = _marks(text)
    assert marks == set()
    assert [s.kind for s in table] == ["jump"]
    assert _marks("(X - c)/abs(X - c)")[1] == {(0, 0, "/", True), (0, 1, "/", True)}


@pytest.mark.parametrize(
    ("functions", "kinds"),
    [
        # A switch whose own value is continuous is a jump where what reads
        # it is not: abs(X - c)/(X - c) is -1 below c and 1 above.
        (["abs(X - c)/(X - c)"], ["jump"]),
        (["max(0, X - c)/(X - c)"], ["jump"]),
        (["if(X > c, X - c, 0)/(X - c)"], ["jump"]),
        (["(X - c)/abs(X - c)"], ["jump"]),
        (["min(0, X - c)*exp(1/(X - c))"], ["jump"]),
        (["clamp(0, X - c, 1)/(X - c)"], ["jump", "bend"]),
        (["iclamp(0, X - c, 1)/(X - c)"], ["jump", "bend", "jump"]),
        (["max(0 - d, 0, X - c)/(X - c)"], ["bend", "jump"]),
        (["max(0, X)/X"], ["jump"]),
        # In a function it reads, and through a chain of them.
        (["abs(X - c)", "f0/(X - c)"], ["jump"]),
        (["max(0, X - c)", "f0 + 1", "f1*k/(X - c)"], ["jump"]),
        (["if(X > c, X - c, 0)", "log(f0 + X - c)"], ["jump"]),
        # Finite on the surface: X is c there, and k + X is k + c.
        (["max(0, X - c)/X"], ["bend"]),
        (["max(0, X - c)*Y/(k + X)"], ["bend"]),
        (["abs(X - c)", "f0*Y/(k + X)"], ["bend"]),
        (["max(0, X - c)/(X - c + 1)"], ["bend"]),
        (["max(0, X - c)*Y/(1 + X - c + Y^2)"], ["bend"]),
        (["if(X > c, X - c, 0)*exp(Y)/Y"], ["bend"]),
        # Another switched node in it is read as finite where each of its
        # values is: where Y > d, the product is 0 below c and 1 above.
        (["max(0, X - c)*if(Y > d, 1, 2)"], ["bend", "jump"]),
        (["max(0, X - c)*if(Y > d, 1/(X - c), 0)"], ["jump", "jump"]),
        # Not shown finite, though not shown infinite: tan(pi/2) is about
        # 1.6e16, so where Y > d the product is 0 below c and -1 above. In a
        # subtree kept whole, too.
        (["max(0, X - c)*if(Y > d, tan(X - c + 1.5707963267948966), 0)"], ["jump", "jump"]),
        (
            ["max(0, X - c)*log(2 + if(Y > d, tan(X - c + 1.5707963267948966), 0))"],
            ["jump", "jump"],
        ),
        # A bend held in another switch's branch or argument, which is one
        # factor of what holds that switch, is read there too.
        (["if(Y > d, abs(X - c)/(X - c), 0)"], ["jump", "jump"]),
        (["if(Y > d, k, abs(X - c)/(X - c))"], ["jump", "jump"]),
        (["max(Y - d, abs(X - c)/(X - c))"], ["jump", "jump"]),
        (["if(Y > d, abs(X - c), 0)/(X - c)"], ["jump", "jump"]),
        (["if(Y > d, max(0, X - c), 0)"], ["jump", "bend"]),
        # A term that does not hold the node is the same on both sides, but
        # one infinite on the surface is the right-hand side's jump there.
        (["max(0, X - c) + k/Y"], ["bend"]),
        (["log(max(c, X)) + k/Y"], ["bend"]),
        (["if(X > c, X - c, 0) + 1/(X - c)"], ["jump"]),
        (["max(0, X - c) + atan((X - c)/(X - c))"], ["jump"]),
        # exp(-1/(X - c)^2) is 0 at X = c, not 0/0: its 1/0 is infinite.
        (["max(0, X - c) + exp(0 - 1/(X - c)^2)"], ["bend"]),
        # What is infinite on the surface inside the node is its marks'.
        (["if(X > c, X - c + 1/(X - c), 1/(X - c))"], ["bend"]),
        # Continuous as a function of the node's value: the node is c on
        # the surface from either side, and log(c), Y/c, 1/(1 - 0) are
        # finite there. A pole of tan is not shown away.
        (["log(max(c, X))"], ["bend"]),
        (["log(max(1e-15, X))"], ["bend"]),
        (["Y/max(c, X)"], ["bend"]),
        (["Y/(1 + max(0, X - c))"], ["bend"]),
        (["1/(1 - max(0, X - c))"], ["bend"]),
        (["log(if(X > c, X, c))"], ["bend"]),
        (["tan(max(c, X))"], ["jump"]),
        # A root is finite where its argument is 0, whatever that argument
        # holds: ml_kmeans reads a clamped exponent through one.
        (["sqrt(1/(1 + exp(min(50, X)))^2 + 1e-4)"], ["bend"]),
        # X/X is read as 1, but is not a number at X = 0: X/abs(X) is -1
        # below 0 and 1 above.
        (["X/max(X, 0 - X)"], ["jump"]),
        # A power above 0 of what is 0 on the surface is 0 there.
        (["abs(X - c)^1.5"], ["bend"]),
        (["abs(X)^1.5"], ["bend"]),
        # A power that is a number at or above 0 is finite wherever its base
        # is; one a parameter sets may be below 0, infinite where its base
        # is 0, as it is below c here.
        (["(max(0, X - c)^2)^0.75"], ["bend"]),
        (["pow(max(0, X - c)^2, 0.75)"], ["bend"]),
        (["max(0, X - c)*(Y - Y)^0"], ["bend"]),
        (["max(0, X - c)^k"], ["jump"]),
        # A built-in of a number is that number: log(10) is no factor that
        # may be 0, but sin(0) is 0.
        (["max(0, X - c)/log(10)"], ["bend"]),
        (["max(0, X - c)/ln(10)"], ["bend"]),
        (["max(0, X - c)/sin(0)"], ["jump"]),
        # The node's value is read as itself, not as either side, so a side
        # that folds a term away keeps it: this is 0 below c, but near 1
        # just above it, as (X - c)/(exp(X - c) - 1) is.
        (["max(0, X - c)/(exp(X - c) - 1)"], ["jump"]),
        # The value is finite on the surface only where a side is: here both
        # sides are infinite there, 0 below c after the exp, infinite above.
        (["exp(if(X > c, X - c + 1/(X - c), 1/(X - c)))"], ["jump"]),
        # A term that does not hold the value is the same on both sides, and
        # need not be shown finite: tan(X) is tan(c) on the surface, finite
        # but where c is a pole of tan, a set of measure zero.
        (["tan(X) + max(0, X - c)^2/(k^2 + max(0, X - c)^2)"], ["bend", "bend"]),
        # A quantity that holds the value is not 0 where a side put in shows
        # it so: in a power of a sum, 1/(2 - 0) is 1/2.
        (["log(1/(2 - max(0, X - c)))"], ["bend"]),
        # A copy of the node is the same value, and changes side with it.
        (["max(0, X - c)^2/(k^2 + max(0, X - c)^2)"], ["bend", "bend"]),
        (["max(0, X - c)/(1 - max(0, X - c))"], ["bend", "bend"]),
        (["max(0, X - c)/max(0, X - c)"], ["jump", "jump"]),
        # A copy is found through a function the expression reads, and each
        # copy is put in with the side, inside a subtree kept whole too:
        # exp(0) - 2 is -1.
        (["max(0, X - c)", "Y*max(0, X - c)/(1 - f0)"], ["bend", "bend"]),
        (["max(0, X - c)/(exp(max(0, X - c)) - 2)"], ["bend", "bend"]),
        # One that differs only in its residual is another value: where c - d
        # is 1, the divisor is 0 at X = c.
        (["max(0, X - c)/(1 - max(0, X - d))"], ["jump", "bend"]),
        # A divisor that is 0 on the surface however it is written, as in an
        # if's branch: (X/c)^k - 1 is 1^k - 1 on X = c.
        (["max(0, X - c)/((X/c)^k - 1)"], ["jump"]),
        (["if(X > c, X - c, 0)*Y/((X/c)^k - 1)"], ["jump"]),
        # A divisor that holds the node is read with the node's value on the
        # surface put in, as a max is continuous: 1 - 0 is 1.
        (["max(0, X - c)*Y/(k + max(0, X - c))"], ["bend", "bend"]),
    ],
)
def test_a_bend_is_a_jump_where_what_reads_it_jumps(functions, kinds):
    assert [s.kind for s in _table(*functions)] == kinds


@pytest.mark.parametrize(
    ("functions", "kinds"),
    [
        # A bend is held on its side for a while past its surface, and a
        # jump's condition that reads it with it: if(max(X - c, 0) > 0, 1,
        # 0) is 0 below c and 1 above, but stays 0 while the max is held at
        # 0. The condition is 0 on the surface from either side.
        (["if(max(X - c, 0) > 0, 1, 0)"], ["jump", "jump"]),
        (["max(X - c, 0)", "if(f0 > 0, 1, 0)"], ["jump", "jump"]),
        (["if(max(X - c, 0) > 0 && Y > d, 1, 0)"], ["jump", "jump", "jump"]),
        (["if(max(X - c, 0), 1, 0)"], ["jump", "jump"]),
        (["if(equal(max(X - c, 0), 0), 1, 0)"], ["jump", "jump"]),
        (["inrange(0, max(X - c, 0), 1)"], ["jump", "jump", "jump"]),
        # -d on the surface, 0 only where d is: there abs(X - c) > 0 is false
        # on the surface and true beside it, a coincidence the table does
        # not read.
        (["if(abs(X - c) > d, 1, 0)"], ["jump", "bend"]),
        # Shown not 0 on the surface with either side, so the condition keeps
        # its side near it.
        (["if(abs(X - c) + 1 + exp(Y) > 0, 1, 0)"], ["jump", "bend"]),
        (["if(X > c, 1, 0) + if(max(X - c, 0) + 1 > 0, Y, 0)"], ["jump", "jump", "bend"]),
        # A condition is read as what holds the bend, too: abs(X - c)/(X - c)
        # is -1 below c and 1 above, and is not 0 on either side.
        (["if(abs(X - c)/(X - c) > 0, 1, 0)"], ["jump", "jump"]),
        # On a part of the surface: (X - c)*Y is 0 where Y is too, and there
        # the condition is Y, 0. On X = c, Y + k*Y is 0 only where Y is, or
        # where k is -1.
        (["if(max((X - c)*Y, 0) + Y > 0, 1, 0)"], ["jump", "jump"]),
        (["if(max(X - c, 0) + Y + k*Y > 0, 1, 0)"], ["jump", "bend"]),
        # A bend made a jump here is a jump whose own residual is read in
        # turn: the outer max is one, as the condition may be 0 where it
        # changes side, and its residual is 0 on all of X = c with the inner
        # max on either side. It comes first, so only reading again finds it.
        (
            ["max(max(X - c, 0), (X - c)*Y)", "if(1 + (X - c)*f0 > 0, 1, 0)"],
            ["jump", "jump", "jump"],
        ),
        # A bend that reads parameters alone changes side only between runs.
        (["if(max(c, 0) > X, 1, 0)"], ["jump", "bend"]),
        # Integers, and a table's knots, are not read: ceil(max(0, X - c)) is
        # 0 on the surface, an integer, and 0.5 is no knot of the table, but
        # either may be.
        (["ceil(max(0, X - c))"], ["jump", "jump"]),
        (["floor(max(0, X - c) + 0.5)"], ["jump", "jump"]),
        (["mod(max(0, X - c), 2)"], ["jump", "jump"]),
        (["max(0, X - c)", 'tfun([0, 1], [0, 2], f0, method=>"step")'], ["jump", "jump"]),
        # A bend's condition, or a linear table's index, that reads a bend
        # changes side, or crosses a knot, where its value says, whichever
        # side is held: its own sides meet there.
        (["if(max(X - c, 0) > d, max(X - c, 0) - d, 0)"], ["bend", "bend", "bend"]),
        (["max(0, X - c)", 'tfun([0, 1], [0, 2], f0, method=>"linear")'], ["bend", "bend"]),
        (["if(Y > d, 1, 0)*max(0, X - c)"], ["jump", "bend"]),
    ],
)
def test_a_bend_a_jump_s_condition_reads_is_a_jump_where_the_condition_may_change_side(
    functions, kinds
):
    assert [s.kind for s in _table(*functions)] == kinds


@pytest.mark.parametrize(
    ("index", "kind"),
    [
        ("X - c", "bend"),
        ("1/(1 + exp(X))", "bend"),
        # The index jumps through a pole, from one end of the table to the
        # other: 1/(X - c) at X = c, X/Y at Y = 0, tan(X) at pi/2.
        ("1/(X - c)", "jump"),
        ("X/Y", "jump"),
        ("tan(X)", "jump"),
        # Not a number below c.
        ("sqrt(X - c)", "jump"),
    ],
)
def test_a_linear_table_is_a_jump_where_its_index_may_jump(index, kind):
    (s,) = _table(index, 'tfun([-1, 1], [0, 2], f0, method=>"linear")')
    assert (s.construct, s.kind) == ("table", kind)


_KNOTS = 'tfun([-1, 0, 1], [0, 0, 2], X, method=>"linear")'


@pytest.mark.parametrize(
    ("functions", "kinds"),
    [
        # A linear table is continuous at a knot, but what takes its slope
        # there is not: this is 0 below 0 and 2 above, as abs(X)/X is -1
        # and 1. Read through a function as well.
        ([f"{_KNOTS}/X"], {"table": "jump"}),
        ([_KNOTS, "f0/X"], {"table": "jump"}),
        ([_KNOTS, "(f0 - 0)/(X - 0)"], {"table": "jump"}),
        (['tfun([1, 2, 3], [0, 0, 2], X, method=>"linear")/(X - 2)'], {"table": "jump"}),
        # As beside a bend, a term without the table that is infinite on a
        # knot makes the rate jump there.
        ([f"{_KNOTS} + 1/X"], {"table": "jump"}),
        # A table read at a parameter changes segment only between runs.
        (['X*tfun([-1, 0, 1], [0, 0, 2], k, method=>"linear")'], {"table": "bend"}),
        (
            ['if(tfun([-1, 0, 1], [0, 0, 2], k, method=>"linear") > -1, 1, 0)'],
            {"table": "bend", "compare": "jump"},
        ),
        # What is continuous in the table's value is no jump: the value is
        # 0 at the knot, so 1 + it is not 0 there.
        ([f"k*{_KNOTS}"], {"table": "bend"}),
        ([f"1/(1 + {_KNOTS})"], {"table": "bend"}),
        ([f"{_KNOTS}/(X - 5)"], {"table": "bend"}),
        # A table changes sign only where it is 0 at a knot, takes a sign its
        # neighbour does not, or crosses 0 between two: this one at 0, 1/3
        # and 1, where d + X is not 0.
        (['tfun([0, 1, 2], [-1, 2, 3], X, method=>"linear")/(d + X)'], {"table": "bend"}),
        # A log of a table that is 0 at a knot is not finite there.
        (['log(tfun([-1, 0, 1], [1, 0, 2], X, method=>"linear"))'], {"table": "jump"}),
        (['log(tfun([-1, 0, 1], [1, 1, 2], X, method=>"linear"))'], {"table": "bend"}),
        # A jump's condition that reads the table is read at its knots, as
        # one that reads a bend is: held on its segment at 0 past the knot
        # at 0, the table keeps this condition false.
        ([f"if({_KNOTS} > 0, 1, 0)"], {"table": "jump", "compare": "jump"}),
        ([f"if({_KNOTS} > -1, 1, 0)"], {"table": "bend", "compare": "jump"}),
    ],
)
def test_what_reads_a_linear_table_is_read_at_its_knots(functions, kinds):
    assert {s.construct: s.kind for s in _table(*functions)} == kinds


def test_a_model_table_is_read_at_its_knots_by_the_values_given():
    given = (TableSpec("t", "X", "linear", (-1.0, 0.0, 1.0), (0.0, 0.0, 2.0)),)
    bare = (TableSpec("t", "X", "linear", (-1.0, 0.0, 1.0)),)
    assert [s.kind for s in _table("tfun_t()/X", tables=given)] == ["jump"]
    assert [s.kind for s in _table("1/(1 + tfun_t())", tables=given)] == ["bend"]
    # Without values, the table's own value is not shown not to be -1.
    assert [s.kind for s in _table("1/(1 + tfun_t())", tables=bare)] == ["jump"]
    assert [s.kind for s in _table("k*tfun_t()", tables=bare)] == ["bend"]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        # A quantity of parameters alone is read as neither 0 nor infinite,
        # but for one that holds a step, a clamp or a choice: max(0, d) is 0
        # wherever d is below 0, a region, not a set of measure zero.
        ("if(X > c, (X - c)/max(0, d), 0)", "jump"),
        ("if(X > c, (X - c)/if(d > 0, d, 0), 0)", "jump"),
        ("if(X > c, (X - c)/floor(d), 0)", "jump"),
        # abs, a root of a square and hypot are kinks, not analytic, so no
        # drawn value shows them not 0: abs(k - 3) - k + 3 is 0 wherever k is
        # above 3, however it is written.
        ("if(X > c, (X - c)/(abs(k - 3) - k + 3), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt((k - 3)^2) - k + 3), 0)", "jump"),
        ("if(X > c, (X - c)/(((k - 3)^2)^0.5 - k + 3), 0)", "jump"),
        ("if(X > c, (X - c)/(hypot(k - 3, 0) - k + 3), 0)", "jump"),
        # Kinks the algebra cannot see: exp(0.5*log(k^2)) is abs(k), so this
        # divisor is 0 wherever k is below 0, which a draw below 0 shows;
        # 100*k - 2 + 0.01/k is (sqrt(100*k) - sqrt(0.01/k))^2, so the next
        # is 0 wherever k is between 0 and 0.01, where no draw falls.
        ("if(X > c, (X - c)/(exp(0.5*log(k^2)) + k), 0)", "jump"),
        (
            "if(X > c, (X - c)/(sqrt(100*k - 2 + 0.01/k) + sqrt(100*k) - sqrt(0.01/k)), 0)",
            "jump",
        ),
        # 0 for every k, read as two factors; and 0 wherever it is a number,
        # which no draw is: what no draw reads is not shown not 0.
        ("if(X > c, (X - c)/(exp(k)*exp(0 - k) - 1), 0)", "jump"),
        ("if(X > c, (X - c)/(exp(log(0.1 - k^2)) - 0.1 + k^2), 0)", "jump"),
        # A built-in with a branch point drops a sign where its argument
        # touches the point without crossing it, which the algebra does not
        # see: each divisor is 0 wherever k is above 3 (for acos, from -10 to
        # -10 + pi), where no draw falls.
        ("if(X > c, (X - c)/(exp(0.5*log((k - 3)^2)) - k + 3), 0)", "jump"),
        (
            "if(X > c, (X - c)/(sqrt(exp(2*k) - 2*exp(3)*exp(k) + exp(6)) - exp(k) + exp(3)), 0)",
            "jump",
        ),
        ("if(X > c, (X - c)/(acosh(cosh(k - 3)) - k + 3), 0)", "jump"),
        ("if(X > c, (X - c)/(acos(cos(k + 10)) - k - 10), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt(2 - 2*cos(k - 3)) - 2*sin((k - 3)/2)), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt(cosh(2*k - 6) - 1) - sqrt(2)*sinh(k - 3)), 0)", "jump"),
        ("if(X > c, (X - c)/(atan(1/(k - 3)) + atan(k - 3) - 1.5707963267948966), 0)", "jump"),
        ("if(X > c, (X - c)/(atan2(k - 3, -1) + atan(k - 3) - 3.141592653589793), 0)", "jump"),
        # The same through each built-in's own branch point: logn's base is
        # (k - 3)^2, log1p's argument touches -1, asin's touches 1 (0 from 2.1
        # to 3.5), tan's pole passes infinity (0 from 3*pi/2 to 5*pi/2), and
        # 1/(d*n) passes it wherever d*n is below 0.
        ("if(X > c, (X - c)/(exp(1/logn(7.38905609893065, (k - 3)^2)) - k + 3), 0)", "jump"),
        (
            "if(X > c, (X - c)/(exp(0.5*log1p(-1/cosh(k - 3)))"
            " - 1.4142135623730951*sinh((k - 3)/2)/sqrt(cosh(k - 3))), 0)",
            "jump",
        ),
        (
            "if(X > c, (X - c)/(asin(1 - (k - 2.1)^2)"
            " + 2*asin((k - 2.1)/sqrt(2)) - 1.5707963267948966), 0)",
            "jump",
        ),
        ("if(X > c, (X - c)/(atan(tan(k)) - k + 6.283185307179586), 0)", "jump"),
        ("if(X > c, (X - c)/(atan(1/(d*n)) + atan(d*n) + 1.5707963267948966), 0)", "jump"),
        # A root of an even power of a sum, or of a sum that is a square,
        # drops its sign as abs does: 0 wherever k is above 3.
        ("if(X > c, (X - c)/(sqrt((k - 3)^-2) - 1/(k - 3)), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt(1/(k^2 - 6*k + 9)) - 1/(k - 3)), 0)", "jump"),
        # And a square the algebra does not see is held over a region where
        # its root is: 1/(k - 1) + k - 3 is (k - 2)^2/(k - 1), so this
        # divisor is 0 wherever k is above 2.
        ("if(X > c, (X - c)/(sqrt(1/(k - 1) + k - 3) - (k - 2)/sqrt(k - 1)), 0)", "jump"),
        # So is a square in a subtree kept whole, or in a power of a sum:
        # log(exp(u)) is u, so each is 0 wherever k is above 3.
        ("if(X > c, (X - c)/(sqrt(log(exp((k - 3)^2))) - k + 3), 0)", "jump"),
        ("if(X > c, (X - c)/(exp(-0.5*log(1/(k^2 - 6*k + 9))) - k + 3), 0)", "jump"),
        # And a root of a sum times a factor to an even power is the factor's
        # abs times the root of the rest: 0 wherever k is below 0.
        ("if(X > c, (X - c)/(sqrt(k^2 + k^2*n^2) + k*sqrt(1 + n^2)), 0)", "jump"),
        # A root of a sum, or of a product of factors of either sign, is a
        # number on pieces that meet only where it is 0, and a draw on one
        # speaks for none of the others. Each is 0 on one piece: where k and
        # n are above 3; where k and d are below 0; where k is above 0 and d
        # below; where c is below 0 and d*n is too; where k and d are above 0
        # and n and c below.
        (
            "if(X > c, (X - c)/(sqrt((k - 3)*(n - 3)) - (k - 3)*sqrt((n - 3)/(k - 3))), 0)",
            "jump",
        ),
        ("if(X > c, (X - c)/(sqrt(k*d) + k*sqrt(d/k)), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt(-k*d) - k*sqrt(-d/k)), 0)", "jump"),
        ("if(X > c, (X - c)/(sqrt(c*d*n) + c*sqrt(d*n/c)), 0)", "jump"),
        (
            "if(X > c, (X - c)/(sqrt(k*d) + sqrt(n*c) - k*sqrt(d/k) + n*sqrt(c/n)), 0)",
            "jump",
        ),
        # A factor to an odd power below 0 takes its sign as one above 0 does:
        # 0 where k and d are below 0.
        ("if(X > c, (X - c)/(sqrt(1/(k*d)) + k*sqrt(1/(k^3*d))), 0)", "jump"),
        # A root of a factor to an even power drops its sign, as abs does, so
        # it is not drawn: this is 0 wherever c is below 0 and d above, which
        # none of the first four draws reaches.
        ("if(X > c, (X - c)/(sqrt(c^2*d) + c*sqrt(d)), 0)", "jump"),
        # A product is 0 where any of its factors is.
        ("if(X > c, (X - c)/(abs(k)*abs(abs(k - 3) - k + 3)), 0)", "jump"),
        ("if(X > c, (X - c)/(abs(k)*sin(exp(k)*exp(0 - k) - 1)), 0)", "jump"),
        # Each is 0 only where its argument is: k is 0 only at a value.
        ("if(X > c, (X - c)/abs(k), 0)", "bend"),
        ("if(X > c, (X - c)/(abs(k)*d), 0)", "bend"),
        ("if(X > c, (X - c)/sqrt(k^2), 0)", "bend"),
        ("if(X > c, (X - c)/hypot(k, d), 0)", "bend"),
        ("if(X > c, (X - c)/(1 + abs(k - 3)), 0)", "bend"),
        ("if(X > c, (X - c)/sqrt(1 + k^2), 0)", "bend"),
        # Each built-in is analytic where it is a number: its argument
        # crosses its branch point, or is shown not to reach it.
        ("if(X > c, (X - c)/(sqrt(k) - d), 0)", "bend"),
        ("if(X > c, (X - c)/(log(k) - d), 0)", "bend"),
        ("if(X > c, (X - c)/(log(1 + exp(k)) - d), 0)", "bend"),
        ("if(X > c, (X - c)/(sqrt(k*exp(d)) - n), 0)", "bend"),
        ("if(X > c, (X - c)/(atan(k) - d), 0)", "bend"),
        ("if(X > c, (X - c)/(atan(exp(-k)) - d), 0)", "bend"),
        # One shown above 0 is not 0 anywhere.
        ("if(X > c, (X - c)/max(1, d), 0)", "bend"),
        ("if(X > c, (X - c)/d, 0)", "bend"),
    ],
)
def test_a_quantity_of_parameters_that_steps_may_be_0_over_a_region(text, kind):
    assert _table(text)[0].kind == kind


@pytest.mark.parametrize(
    ("functions", "unread", "kinds"),
    [
        # A pole of what a run moves that changes sign on the bend's surface,
        # taken in on its way to the right-hand side: tanh(1/(X - c)) is -1
        # below c and 1 above, so the bend on X = c is a jump. In any form of
        # the pole, and of the surface.
        (["if(X > c, X - c, 0) + tanh(1/(X - c))"], (), ["jump"]),
        (["if(sinh(X - c) > 0, sinh(X - c), 0) + tanh(1/(X - c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan(Y/(X - c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + 1/(1 + exp(1/(c - X)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + exp(-exp(1/(X - c)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + min(1, exp(1/(X - c)))"], (), ["jump", "jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^(-3))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(pow(X - c, -1))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(cot(X - c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(X*Y - c*Y))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(X^2 - c^2))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/sin(X - c))"], (), ["jump"]),
        # In another rate, through a function, and beside a loud one: the run
        # need not meet the point where the loud one is not finite.
        (["if(X > c, X - c, 0)", "tanh(Y/(X - c))"], (), ["jump"]),
        (["1/(X - c)", "if(X > c, X - c, 0) + tanh(f0)"], (0,), ["jump"]),
        (["1/(X - c)", "if(X > c, X - c, 0) + tanh(1/(X - c)) + f0"], (0,), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(X - c)) + 1/(X - c)"], (), ["jump"]),
        # A table holds its end values past its knots: finite on both sides.
        (
            ["1/(X - c)", 'tfun([-1, 1], [0, 2], f0, method=>"linear")', "if(X > c, X - c, 0)"],
            (0,),
            ["jump", "jump"],
        ),
        (
            ["1/(X - c)", 'tfun([-1, 1], [0, 2], f0, method=>"linear")', "if(Y > d, Y - d, 0)"],
            (0,),
            ["jump", "bend"],
        ),
        # A step on another surface is no step on this one: it meets X = c
        # only where Y is d.
        (["if(X > c, X - c, 0) + tanh(1/(Y - d))"], (), ["bend"]),
        (["if(Y > d, Y - d, 0) + tanh((Y - d)/(X - c))"], (), ["bend"]),
        # Infinite with one sign on both sides, or not a number on one: an
        # even power, a log, a power that is not whole.
        (["if(X > c, X - c, 0) + exp(-1/(X - c)^2)"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^(-2))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh(log(X - c))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^(-1.5))"], (), ["bend"]),
        # A divisor of parameters alone between its own switches changes
        # sign only where they jump. Its sides are read: f0 - X is 0 where X
        # is k or n, not c, and f0 where X is c on one side.
        (["if(time() > d, k, n)", "if(X > c, X - c, 0) + tanh(1/f0)"], (0,), ["jump", "bend"]),
        (
            ["if(time() > d, k, n)", "if(X > c, X - c, 0) + tanh(1/(f0 - c))"],
            (0,),
            ["jump", "bend"],
        ),
        (
            ["if(time() > d, k, n)", "if(X > c, X - c, 0) + tanh(1/(f0 - X))"],
            (0,),
            ["jump", "bend"],
        ),
        (["if(time() > d, k, X - c)", "if(X > c, X - c, 0) + tanh(1/f0)"], (0,), ["jump", "jump"]),
        # A pole of parameters alone is a singularity of the model, which the
        # table does not read: tanh((X - c)/k) steps at X = c only where k is
        # 0, as each of the next does.
        (["if(X > c, X - c, 0) + tanh((X - c)/k)"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*cot(k))"], (), ["bend"]),
        (["if(X > c, 1 - exp(-(X - c)/k), 0)"], (), ["bend"]),
        (["exp(min(1, (X - c)/k))"], (), ["bend"]),
        # A pole in a choice's side: 1/max(X - c, -1) is 1/(X - c) beside X =
        # c, and 1/max(X - c, 1) has none.
        (["if(X > c, X - c, 0) + tanh(1/max(X - c, -1))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + tanh(1/max(X - c, 1))"], (), ["bend", "bend"]),
        # 1 - abs(X - c) is 1 - (X - c) or 1 + (X - c): 0 where X is c + 1
        # or c - 1.
        (["if(X > c - 1, X - c + 1, 0) + tanh(1/(1 - abs(X - c)))"], (), ["jump", "bend"]),
        (["if(X > c + 1, X - c - 1, 0) + tanh(1/(1 - abs(X - c)))"], (), ["jump", "bend"]),
        # Below 0 wherever it is finite, as 1 + exp(X) is above it.
        (["max(0, X - Y) + tanh(1/(-1 - exp(X)))"], (), ["bend"]),
        # A divisor that holds the bend's own node is read with the node's
        # value, the same from either side on the surface: 1 + max(0, X - c)
        # is 1 on X = c, and exp(max(0, X - c)) - 2 is -1.
        (["max(0, X - c) + tanh(1/(1 + max(0, X - c)))"], (), ["bend", "bend"]),
        (["max(0, X - c) + tanh(1/(exp(max(0, X - c)) - 2))"], (), ["bend", "bend"]),
        (["max(0, X - c) + Y/(1 + max(0, Y - d))"], (), ["bend", "bend"]),
        # On X = Y, where X is no value of parameters alone: exp(0) - 2.
        (["max(0, X - Y) + tanh(1/(exp(max(0, X - Y)) - 2))"], (), ["bend", "bend"]),
        # Steps written with no comparison and no pole that changes sign: a
        # quotient by what is never below 0 (x/sqrt(x^2) is -1 below 0 and 1
        # above), in any spelling of the root; atan2 across its cut, and at
        # its origin where its first argument is 0 there too.
        (["max(0, X - c) + (X - c)/sqrt((X - c)^2)"], (), ["jump"]),
        (["max(0, X - c) + (X - c)/((X - c)^2)^0.5"], (), ["jump"]),
        (["max(0, X - c) + (X - c)/root((X - c)^2, 2)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2(X - c, -1)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2(0, X - c)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2((X - c)^2, X - c)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2(1, X - c)"], (), ["bend"]),
        (["if(X > c, X - c, 0) + atan2(Y, X - c)"], (), ["bend"]),
        (["if(X > c, X - c, 0) + atan2(X - c, exp(X))"], (), ["bend"]),
        # ... and at its origin where its second argument, above 0 wherever it
        # is finite, tends to 0: atan2(X - c, exp(-1/(X - c)^2)) is -pi/2
        # below c and pi/2 above, and exp(-1/(abs(k) - k)) is 0 for each k
        # above 0.
        (["if(X > c, X - c, 0) + atan2(X - c, exp(-1/(X - c)^2))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2(X - c, sqrt(exp(-1/(X - c)^2)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2(X - c, exp(log((X - c)^2)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2(X - c, exp(-1/(abs(k) - k)))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + atan2(X - c, exp(log(max(0, Y - d))))"], (), ["jump", "jump"]),
        (
            ["if(time() > c, time() - c, 0) + atan2(time() - c, exp(-1/(time() - c)^2))"],
            (),
            ["jump"],
        ),
        (["if(X > c, X - c, 0) + atan2(X - c, cosh(Y))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + atan2(X - c, exp(k))"], (), ["bend"]),
        # A step read only as a condition moves the side of the comparison
        # that reads it; the if it decides is read by its branches.
        (["if(X > c, X - c, 0) + if(tanh(1/(X - c)) > 0, Y, Y)"], (), ["bend", "bend"]),
        # On X = c each function of X is read at c: exp(X - c) - 1 is 0 there,
        # X^k - c^k is too, and exp(X) is exp(c/2) where 2*X is c. A delay
        # reads X before, not at c.
        (["if(X > c, X - c, 0) + tanh(1/(exp(X - c) - 1))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(X^k - c^k))"], (), ["jump"]),
        (["if(2*X > c, 2*X - c, 0) + tanh(1/(exp(X) - exp(c/2)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(delay(X, d) - c))"], (), ["jump"]),
        # A function the model does not define may read X as it likes.
        (["if(X > c, X - c, 0) + tanh(1/g(X))"], (), ["jump"]),
        # A pole that reaches the right-hand side is a singularity of the
        # model, whatever writes it: the run is not finite beside X = c.
        (["(X - c)^(-1)", "if(X > c, X - c, 0)"], (), ["bend"]),
        (["cot(X - c)", "if(X > c, X - c, 0)"], (), ["bend"]),
        # sign(X - d)/X: infinite at 0, where its numerator is d, but -1/d
        # below d and 1/d above, where its numerator is 0 with its divisor.
        (["sqrt((X - d)^2)/(X^2 - d*X)", "if(X > d, X - d, 0)"], (), ["jump"]),
        # On X = c the divisor is k, k + (X - c) or k + 1, through both
        # choices, and none is 0 there; each choice is a jump of its own.
        (
            ["if(X > c, X - c, 0) + tanh(1/(k + if(X < c, 0, if(X < d, X - c, 1))))"],
            (),
            ["bend", "jump", "jump"],
        ),
        # A pole on X = c however it is written: 1^k - 1, exp(c)*exp(-c) - 1
        # and log(c) + log(1/c) are 0 there, which the drawn values show.
        (["if(X > c, X - c, 0) + tanh(1/(k^(X - c) - 1))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/((X/c)^k - 1))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(sqrt(X^2) - c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(exp(X)*exp(-c) - 1))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(log(X) + log(1/c)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(1/(exp(-X) - 1/exp(c)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + atan2((X/c)^k - 1, -1)"], (), ["jump"]),
        # A function of a number within its rounding of 0 may be 0: the
        # double nearest pi is not pi, so sin of it is 1e-16, but sin of what
        # a run moves through pi is 0 there.
        (["if(X > 0.5, X - 0.5, 0) + tanh(1/cos(3.141592653589793*X))"], (), ["jump"]),
        (["if(X > 3.141592653589793, X - 3.141592653589793, 0) + tanh(1/sin(X))"], (), ["jump"]),
        # tan's poles are where cos is 0, and tgamma's at each whole number
        # not above 0: here at X = c + 2, c + 1, c and below, but not at c
        # when shifted by a half.
        (["if(X > c, X - c, 0) + tanh(tan(X - c + 1.5707963267948966))"], (), ["jump"]),
        (["tanh(sec(X - c + 1.5707963267948966))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["tanh(tgamma(X - c - 2))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["tanh(tgamma(X - c + 0.5))", "if(X > c, X - c, 0)"], (), ["bend"]),
        # A sign written as a product, a factor's sign surfaces where the rest
        # is not finite: (X - c)*((X - c)^2)^(-0.5) is -1 below c and 1 above.
        (["if(X > c, X - c, 0) + (X - c)*((X - c)^2)^(-0.5)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + (X - c)*sqrt((X - c)^2)^(-1)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + (X - c)/exp(0.5*log((X - c)^2))"], (), ["jump"]),
        (["tanh((X - c)*(X - c)^(-2))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["(X - c)*pow((X - c)^2, -0.5)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["max(X, Y)", "(X - Y)*((X - Y)^2)^(-0.5)"], (), ["jump"]),
        # A pole times a factor that is 0 on its surface is finite beside it,
        # no singularity of the model, and steps there.
        (["(1/(X - c))*sqrt((X - c)^2)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["mul(1/(X - c), sqrt((X - c)^2))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["(X - c)^(-1)*sqrt((X - c)^2)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["(1/(X - c))*sqrt(1 - cos(X - c))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["(Y/(X - c))*hypot(X - c, 0)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["csc(X - c)*sqrt((X - c)^2)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["1/(X - c)", "if(X > c, X - c, 0) + f0*sqrt((X - c)^2)"], (0,), ["jump"]),
        # A divisor 0 over a region of what a run moves, or of the
        # parameters: (X - c)/0 is infinite with X - c's sign there.
        (["if(X > c, X - c, 0) + tanh((X - c)/max(Y - d, 0))"], (), ["jump", "jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)/if(Y > d, Y - d, 0))"], (), ["jump", "jump"]),
        (["tanh((X - c)/max(k, 0))", "if(X > c, X - c, 0)"], (), ["bend", "jump"]),
        (["tanh((X - c)/floor(k))", "if(X > c, X - c, 0)"], (), ["jump", "jump"]),
        (["tanh((X - c)/(k > n))", "if(X > c, X - c, 0)"], (), ["jump", "jump"]),
        (["tanh((X - c)/if(k > n, k, 0))", "if(X > c, X - c, 0)"], (), ["jump", "jump"]),
        # The rest of a product is all its other factors: where Y is above
        # n, the last is not finite on X = c.
        (
            ["if(X > c, X - c, 0) + mul(X - c, if(Y > d, 1, 2), if(Y > n, 1/sqrt((X - c)^2), 1))"],
            (),
            ["jump", "jump", "jump"],
        ),
        # Each bend is read against the steps: here the second.
        (["if(X > c, X - c, 0) + if(Y > d, Y - d, 0) + tanh(1/(Y - d))"], (), ["bend", "jump"]),
        # A table changes sign between two knots of opposite signs, at 0.5
        # here, and at a knot where it takes a sign its neighbour does not.
        (
            ['if(X > 0.5, X - 0.5, 0) + tanh(1/tfun([0, 1], [-1, 1], X, method=>"linear"))'],
            (),
            ["jump", "jump"],
        ),
        (
            ['if(X > 1, X - 1, 0) + tanh(1/tfun([0, 1, 2], [-1, 1, 2], X, method=>"step"))'],
            (),
            ["jump", "jump"],
        ),
        (["tanh((X - c)/(abs(k - 3) - k + 3))", "if(X > c, X - c, 0)"], (), ["bend", "jump"]),
        (["tanh((X - c)/(sqrt((k - 3)^2) - k + 3))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)/(((k - 3)^2)^0.5 - k + 3))"], (), ["jump"]),
        (["tanh((X - c)/(hypot(k - 3, 0) - k + 3))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["if(time() > c, time() - c, 0) + tanh(1/(exp(k*time()) - exp(k*c)))"], (), ["jump"]),
        # logn(x, b) is log(x)/log(b), infinite with each sign on either side
        # of b = 1; root(x, d) is x to the power 1/d, infinite on one side of
        # d = 0 and 0 on the other.
        (["if(X > c, X - c, 0) + tanh(logn(k, X/c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(logn(k, X - c + 1))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(root(k, X - c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + 1/(1 + root(k, X - c))"], (), ["jump"]),
        # Where x is 1 on d's surface the step is finite, and still a step:
        # root(1 + abs(X - c), X - c) is 1/e below c and e above, and
        # logn(1 + abs(X - c), X/c) is -c below c and c above.
        (["root(1 + abs(X - c), X - c)", "if(X > c, X - c, 0)"], (), ["jump", "jump"]),
        (["logn(1 + abs(X - c), X/c)", "if(X > c, X - c, 0)"], (), ["jump", "jump"]),
        # A power below 0 however its exponent is written: -cos(0) and -(k/k)
        # are -1, and a run that crosses (X - c)^(-k), or (X - c)^k, with
        # finite values on both sides has a whole k.
        (["if(X > c, X - c, 0) + tanh((X - c)^(-cos(0)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^(-(k/k)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(pow(X - c, -k))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^k)"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh(root(X - c, -k))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^(-2*cos(0)))"], (), ["bend"]),
        # An exponent shown above 0, or worked out as 0, makes no pole.
        (["if(X > c, X - c, 0) + tanh((X - c)^exp(k))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)^(k - k))"], (), ["bend"]),
        # A base 0, or infinite, over a region, to a power that changes sign:
        # 0 to a power below 0 is infinite, and to one above it 0. A base of
        # parameters is 0 nowhere but at one value.
        (["if(X > c, X - c, 0) + tanh(max(0, Y - d)^(X - c))"], (), ["jump", "jump"]),
        (["if(X > c, X - c, 0) + 1/(1 + max(0, k)^(X - c))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + 1/(1 + (Y > d)^(X - c))"], (), ["jump", "jump"]),
        (["if(X > c, X - c, 0) + tanh(0^(X - c))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh((1/max(0, k))^(X - c))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + tanh(k^(X - c))"], (), ["bend"]),
        # A pole a run crosses with finite values on either side, and a
        # bend's there: asinh of a pole grows as its log, and 1/root(X - c, 3)
        # as a cube root. A pole the run cannot cross is the model's
        # singularity, as each of the last three is.
        (["asinh(1/(X - c))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["1/root(X - c, 3)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["root(X - c, -3)", "if(X > c, X - c, 0)"], (), ["jump"]),
        # A degree that is no number may be -3; a root in a function is read.
        (["root(X - c, -k)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["root(X - c, 3)", "1/f0", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["sinh(1/(X - c))", "if(X > c, X - c, 0)"], (), ["bend"]),
        (["root(k, X - c)", "if(X > c, X - c, 0)"], (), ["bend"]),
        (["logn(k, X/c)", "if(X > c, X - c, 0)"], (), ["bend"]),
        # A factor free of the surface that is infinite over a region: abs(k)
        # - k is 0 for each k above 0, and abs(Y) - Y for each Y above 0, so
        # each product is -inf below c and inf above, as the quotient is.
        (["if(X > c, X - c, 0) + tanh((X - c)*(1/(abs(k) - k)))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*(1/(sqrt(k^2) - k)))"], (), ["jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*log(abs(Y) - Y))"], (), ["jump", "jump"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*cot(abs(k) - k))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*tgamma(abs(k) - k))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*atanh(1 - abs(k) + k))"], (), ["jump", "bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*sqrt(1 + 1/(abs(k) - k)))"], (), ["jump", "bend"]),
        # ... and ones infinite only at single values, as cot(k) is.
        (["if(X > c, X - c, 0) + tanh((X - c)*log(Y))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*tgamma(k))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*atanh(k))"], (), ["bend"]),
        (["if(X > c, X - c, 0) + tanh((X - c)*(1/abs(k)))"], (), ["bend", "bend"]),
        # A pole of cot and its kin that a run crosses: cot(root(X - c, 3)) is
        # -1000 a billionth below c and 1000 above.
        (["cot(root(X - c, 3))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["tgamma(root(X - c, 3))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["tan(root(X - c, 3) + 1.5707963267948966)", "if(X > c, X - c, 0)"], (), ["jump"]),
        # Poles a sum's other term cancels: each sum is -1 below c and 1 above,
        # and the log is asinh(1/(X - c)) written out.
        (["(1 + hypot(X - c, 0))/(X - c) - 1/(X - c)", "if(X > c, X - c, 0)"], (), ["jump"]),
        (["log(1/(X - c) + hypot(1, 1/(X - c)))", "if(X > c, X - c, 0)"], (), ["jump"]),
        (
            ["sum(1/(X - c), 0 - exp(hypot(X - c, 0))/(X - c))", "if(X > c, X - c, 0)"],
            (),
            ["jump"],
        ),
        (["1/(X - c) + log(Y)", "if(X > c, X - c, 0)"], (), ["bend"]),
        (["1/(X - c) - 1/(Y - d)", "if(X > c, X - c, 0)"], (), ["bend"]),
    ],
)
def test_a_bend_is_a_jump_where_a_step_lies_on_its_surface(functions, unread, kinds):
    assert [s.kind for s in _table(*functions, unread=unread)] == kinds


@pytest.mark.parametrize(
    ("rate", "kinds"),
    [
        ("if(X > c, X - c, 0) + tfun_t()", ["jump", "jump"]),
        ("if(Y > d, Y - d, 0) + tfun_t()", ["bend", "jump"]),
    ],
)
def test_a_model_table_whose_index_has_a_pole_steps_where_it_changes_sign(rate, kinds):
    # The index 1/(X - c) is -inf below c and +inf above, and the table holds
    # its two end values: a step at X = c.
    tables = (TableSpec("t", "f0", "linear", (-1.0, 1.0)),)
    assert [s.kind for s in _table("1/(X - c)", rate, unread=(0,), tables=tables)] == kinds


def test_a_pole_a_run_crosses_behind_a_table_s_index_makes_a_bend_a_jump():
    # Between its knots the table is its index, so 1/t is 1/root(X - c, 3):
    # -1000 a billionth below c and 1000 above. With X - c as the index, the
    # pole stops a run.
    tables = (TableSpec("t", "f2", "linear", (-1.0, 1.0), (-1.0, 1.0)),)
    for index, kind in (("root(X - c, 3)", "jump"), ("X - c", "bend")):
        table = _table("if(X > c, X - c, 0)", "1/tfun_t()", index, unread=(2,), tables=tables)
        assert [s.kind for s in table if s.owner == "f0"] == [kind]


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("max(X, X)", ["bend"]),
        ("abs(X - X)", ["bend"]),
        ("min(Y, Y)", ["bend"]),
        ("clamp(X, X, X)", ["bend", "bend"]),
        ("if((X - c) > (X - c), X - c, X - c)", ["bend"]),
    ],
)
def test_a_switch_whose_residual_is_0_everywhere_is_read(text, kinds):
    # It never changes side, and once raised from an empty polynomial.
    assert [s.kind for s in _table(text)] == kinds


# Continuous across X = c: a step or a pole on a surface that X = c meets only
# where Y takes one value is no step on X = c, as a run crosses X = c there
# only by chance.
@pytest.mark.parametrize(
    "rate",
    [
        "max(0, X - c)/k",
        "if(X > c, (X - c)/k, 0)",
        "if(X > c, tanh(1/k)*(X - c), 0)",
        "if(X > c, X - c, 0) + tanh((Y - d)/k)",
        "if(X > c, (X - c)*Y/(k + Y), 0)",
        "max(0, X - c)*exp(-Y/k)",
        "if(X > c, (X - c)/(1 + ((X - c)/k)*(1 - exp(-(X - c)/k))), X - c)",
        "if(X > c, X - c, 0) + exp(k)",
        "max(0, X - c)*k",
        "if(X > c, X - c, 0)*(1 + Y)",
        "max(0, X - c)/(1 + Y^2)",
        "if(X > c, (X - c)^2, 0)/(k^2 + 1)",
        "if(X > c, X - c, 0)*Y/(k + Y)",
        # A negative power in a divisor is a factor: (X - c) over (Y + k)^(-1)
        # is (X - c)*(Y + k).
        "if(X > c, 1 - exp(-(X - c)/((Y + k)^(-1))), 0)",
        # tanh steps where k*Y + n changes sign, at one value of Y.
        "if(X > c, X - c, 0)*tanh(1/(k*Y + n))",
        # Not finite where Y is -1.
        "if(X > c, (X - c)^2/((1 + Y)^n), 0)",
        # Time moves: it is d on X = c only where a run crosses X = c at d.
        "if(X > c, (X - c)/(X - c + time() - d), 0)",
        # 0 times the tanh is 0.
        "if(X > c, tanh((X - c)^2/k)*(0*Y), 0)",
        # A step on a surface that reads nothing X = c reads, however it is
        # written: Y + sqrt(Y^2 + d) is 0 only where d is 0 or Y meets it, and
        # k plus a ramp in time held between two choices only at one time.
        "if(X > c, X - c, 0) + tanh(1/(Y + sqrt(Y^2 + d)))",
        "if(X > c, X - c, 0) + tanh(1/(k + if(time() < d, 0, if(time() < n, time() - d, 1))))",
        # On X = c, X^k + d is c^k + d, a quantity of parameters alone, and
        # exp(X - c) - d is 1 - d; X^k + Y^k - d is 0 there only where Y^k
        # is d - c^k.
        "if(X > c, X - c, 0) + tanh(1/(X^k + d))",
        "if(X > c, X - c, 0) + tanh(1/(exp(X - c) - d))",
        "if(X > c, X - c, 0) + tanh(1/(X^k + Y^k - d))",
        # A product of factors finite everywhere adds no step, nor does a
        # quotient whose divisor is not 0 where its numerator changes sign:
        # d + X is d on X = 0, and X + Y is Y there.
        "if(X > c, X - c, 0) + k*X*Y",
        "if(X > c, X - c, 0) + k*X/(d + X)",
        "if(X > c, X - c, 0) + X*Y/(X + Y)",
        "if(X > c, X - c, 0) + (X - d)*(Y - n)/(k + X*Y)",
        # On X = c, (X/c)^k + 1 is 2.
        "if(X > c, X - c, 0) + tanh(1/((X/c)^k + 1))",
    ],
)
def test_a_bend_stays_a_bend_where_nothing_steps_on_its_surface(rate):
    on_x = [s for s in _table(rate) if s.reads == "state" and "Y" not in _residual(s)]
    assert on_x
    assert all(s.kind == "bend" for s in on_x), [(_residual(s), s.kind) for s in on_x]


@pytest.mark.parametrize(
    "rate",
    [
        # tanh(1/(X - k)) steps where X is k, which a run reaches at c + d or
        # c - d only by chance.
        "if((time() - c)^2 > d, (time() - c)^2 - d, 0) + tanh(1/(X - k))",
        # On time() = c, exp(-k*time()) - d is exp(-k*c) - d.
        "if(time() > c, time() - c, 0) + tanh(1/(exp(-k*time()) - d))",
    ],
)
def test_a_bend_in_time_stays_a_bend_where_nothing_steps_on_its_surface(rate):
    table = _table(rate)
    on_time = [s for s in table if s.reads == "time"]
    assert on_time
    assert all(s.kind == "bend" for s in on_time), [(_residual(s), s.kind) for s in table]


@pytest.mark.parametrize(
    ("functions", "kinds"),
    [
        # A power whose exponent is no number changes sign only where its
        # base does: max(X, Y)^k does not on X = Y, where max(X, Y) is X.
        (["max(X, Y)^k/(1 - Y)"], ["bend"]),
        # A function's sign is its body's: (X - c)^2*Y changes sign only
        # where Y does, and 1 - Y is 1 there.
        (["if(X > c, X - c, 0) + f1/(1 - Y)", "(X - c)^2*Y*exp(X)^k"], ["bend"]),
        # A divisor that reads a choice is read with each of its sides: on
        # X = c, d - f0 is d from either side.
        (["if(X > c, (c - X)*Y, 0)", "k*(0 - f0)/(d - f0)"], ["bend"]),
        (
            ["if(X > c, X - c, 0) + k*(0 - f1)/(d - f1)", "if(X > c, X - c, 0)"],
            ["bend", "bend"],
        ),
    ],
)
def test_a_bend_stays_a_bend_where_what_may_step_is_shown_not_to(functions, kinds):
    assert [s.kind for s in _table(*functions)] == kinds


def test_a_quantity_four_draws_cannot_read_is_drawn_again():
    # (-c)^n is a number only where c is below 0, and log(d) only where d is
    # above 0, which no one of the first four draws has; a later draw does,
    # and 1 + k*... is not 0 there, as it is not in general.
    import bngsim._switch_table as st

    model = st._Model(_text("X"))
    symbols = frozenset({"X", "Y", *_PARAMETERS})
    assert st._drawn_nonzero(model.poly(parse("1 + k*(-c)^n*log(d)", symbols=symbols)), model)
    # Drawn again only until one reads it: 0 where it is a number is 0.
    assert not st._drawn_nonzero(
        model.poly(parse("exp(log(-c) + log(d)) + c*d", symbols=symbols)), model
    )


def test_the_sign_of_a_function_is_read_through_its_body():
    import bngsim._expr_tree as et
    import bngsim._switch_table as st

    model = st._Model(_text("(X - c)^2*Y"))
    surfaces = [z for z, _ in st._sign_surfaces(et.Sym("f0"), model)]
    assert surfaces == [model.poly(parse("Y", symbols=frozenset({"Y"})))]


def test_a_bend_is_a_jump_once_the_step_readings_run_out(monkeypatch):
    # Two steps that read X, at X = d and at X = n, each read against X = c:
    # with a reading for each, the bend stays a bend; with one, the second
    # step is not read, and the bend is a jump, a restart, never a step missed.
    import bngsim._switch_table as st

    rate = "if(X > c, X - c, 0) + tanh(1/(X - d)) + tanh(1/(X - n))"
    monkeypatch.setattr(st, "_MAX_STEP_PROOFS", 2)
    assert [s.kind for s in _table(rate)] == ["bend"]
    monkeypatch.setattr(st, "_MAX_STEP_PROOFS", 1)
    assert [s.kind for s in _table(rate)] == ["jump"]


@pytest.mark.parametrize(
    "rate",
    [
        "max(X, c)*2^2000",
        "if(X > c, X - c, 0) + tanh((X - c)/1e-320)",
        "max(X, c)*10^400",
        "X^(1e400) + abs(X - c)",
        "max(0, X - c)/(2^(-2000))",
        "iclamp(10^(-400), X, c)",
        "(2^(-2000))^X + abs(X - c)",
    ],
)
def test_a_number_past_a_double_s_range_is_read_without_raising(rate):
    assert _table(rate)


def test_sqrt_of_abs_marks_both_sides():
    # BIOMD0000000373's sqrt(abs(x)): either sign of x, held past 0, is a
    # square root of a negative number.
    table, marks = _marks("sqrt(abs(X - c))")
    assert marks == {(0, 0, "sqrt", False), (0, 1, "sqrt", False)}
    assert table[0].not_finite_past == frozenset({0, 1})
    assert not table[0].not_finite_on_surface


@pytest.mark.parametrize(
    ("text", "marks"),
    [
        ("if(X > c, sqrt(X - c), 0)", {(0, 0, "sqrt", False)}),
        ("if(X < c, sqrt(c - X), 0)", {(0, 0, "sqrt", False)}),
        ("if(X < 0, sqrt(-X), 0)", {(0, 0, "sqrt", False)}),
        # Past the surface every factor is read as finite: cot(X) is cot(c)
        # on it, and past it (X - c)*cot(X) changes sign.
        ("if(X > c, sqrt((X - c)*cot(X)), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, 0, sqrt(c - X))", {(0, 1, "sqrt", False)}),
        ("if(not(X > c), 0, sqrt(X - c))", {(0, 0, "sqrt", False)}),
        # Under xor, either side of X > c may take either branch.
        (
            "if((X > c) xor (Y > d), sqrt(X - c), 0)",
            {(0, 0, "sqrt", False), (0, 1, "sqrt", False)},
        ),
        # A parameter in a one-term residual is no 0 a run reaches.
        ("if(k*X > 0, sqrt(X), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, log(X - c), 0)", {(0, 0, "log", False), (0, 0, "log", True)}),
        ("if(X > c, 1/(X - c), 0)", {(0, 0, "/", True)}),
        ("if(X > c, (X - c)^0.5, 0)", {(0, 0, "^", False)}),
        ("if(X > 0, X^n, 0)", {(0, 0, "^", False)}),
        ("if(X > c, k*sqrt(2*X - 2*c), 0)", {(0, 0, "sqrt", False)}),
        ("sqrt(max(X, c) - c)", {(0, 0, "sqrt", False)}),
        ("acos(min(X, 1))", {(0, 0, "acos", False)}),
        # An argument 0 on the surface but no multiple of the residual.
        ("if(X > c, sqrt((X - c)/Y), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt(X^2 - c^2), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt((X - c)*(X + c)), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt((X - c)/(X + c)), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, log(X^2 - c^2), 0)", {(0, 0, "log", False), (0, 0, "log", True)}),
        ("if(X > 0, 1/(X*Y + X), 0)", {(0, 0, "/", True)}),
        # An argument 0 on the surface by a built-in's value there.
        ("if(X > c, sqrt(sin(X - c)), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt(tanh(X - c)*Y), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt(log(X/c)), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt(exp(X - c) - 1), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, sqrt(1 - cos(X - c)), 0)", {(0, 0, "sqrt", False)}),
        ("if(X > c, log(exp(X - c) - 1), 0)", {(0, 0, "log", False), (0, 0, "log", True)}),
        ("if(X > c, 1/sin(X - c), 0)", {(0, 0, "/", True)}),
        # A residual that is a product: 0 where either factor is.
        ("if(X*Y > 0, sqrt(X), 0)", {(0, 0, "sqrt", False)}),
        # A kink to a power; two kinks on one surface, put on the same side;
        # a clamp, at its lower bound.
        ("sqrt(abs(X)^3)", {(0, 0, "sqrt", False), (0, 1, "sqrt", False)}),
        (
            "sqrt(abs(X) + abs(X))",
            {(k, side, "sqrt", False) for k in (0, 1) for side in (0, 1)},
        ),
        ("sqrt(clamp(0, X, 5))", {(0, 0, "sqrt", False)}),
        # An if inside the operation: each side's branch put in its place.
        ("sqrt(if(X > c, X - c, 0))", {(0, 0, "sqrt", False)}),
        ("sqrt(if(X > c, X - c, c - X))", {(0, 0, "sqrt", False), (0, 1, "sqrt", False)}),
        # Nothing to mark: the argument does not vanish on the surface, or
        # the switch reads parameters only.
        ("if(X > c, sqrt(X), 0)", set()),
        ("if(X > c, X^2, 0)", set()),
        ("if(c > d, sqrt(c - d), 0)", set()),
        ("sqrt(abs(c - d))", set()),
        ("sqrt(abs(X - c) + 1)", set()),
        ("if(X > c, 1/(X - d), 0)", set()),
        ("sqrt(abs(X) - abs(X))", set()),
        ("sqrt(clamp(1, X, 5))", set()),
        ("if(X > c, sqrt(cos(X - c)), 0)", set()),
        ("if(X > c, sqrt(sin(X - d)), 0)", set()),
    ],
)
def test_a_branch_is_marked_where_it_feeds_a_restricted_operation_its_residual(text, marks):
    assert _marks(text)[1] == marks


def test_a_mark_on_the_surface_is_shown_not_read_loosely():
    # 1/(X - c) is not finite at X = c, and 1/(1/(X - c)) is 0 there.
    table = _table("if(X > c, 1/(1/(X - c)) + 1/(X - c), 0)")
    assert {(m.text, m.on_surface) for m in table.marks} == {("1/(X-c)", True)}


@pytest.mark.parametrize(
    ("text", "marks"),
    [
        # An operation not finite on the surface marks its branch there only
        # where its value reaches the branch's: in a divisor, or under exp,
        # atan or an if, it may not.
        ("if(X > 0, k/(1 + c/X), 0)", set()),
        ("if(X > 0, exp(-1/X), 0)", set()),
        ("if(X > c, atan(1/(X - c)), 0)", set()),
        ("if(X > c, 1/(1/(X - c)), 0)", set()),
        ("if(X > 0, if(Y > 0, 1/X, 0), 0)", set()),
        ("if(X > 0, 1 - exp(c/X), 1)", set()),
        # A negative power of an infinite value is 0, and one a parameter
        # sets may be negative. A past mark still holds: past X = 0, 1/X is
        # negative, and a power that may not be whole of it is not a number.
        ("if(X > c, (1/(X - c))^(-1), 0)", set()),
        ("if(X > c, pow(1/(X - c), -1), 0)", set()),
        ("if(X > 0, (1/X)^k, 0)", {(0, 0, "^", False)}),
        ("if(X > 0, exp(log(X)), 0)", {(0, 0, "log", False)}),
        # Through a sum, a product, a numerator, a positive power and the
        # built-ins that keep an infinite value one, it does.
        ("if(X > 0, Y/X, 0)", {(0, 0, "/", True)}),
        ("if(X > 0, 1/X + 1, 0)", {(0, 0, "/", True)}),
        ("if(X > 0, k*log(X), 0)", {(0, 0, "log", False), (0, 0, "log", True)}),
        ("if(X > 0, -(1/X)^2, 0)", {(0, 0, "/", True)}),
        ("if(X > 0, abs(sin(1/X)), 0)", {(0, 0, "/", True)}),
        ("if(X > 0, sqrt(1/X), 0)", {(0, 0, "/", True), (0, 0, "sqrt", False)}),
        # A function the branch reads counts as written there.
        ("if(X > 0, f1 + 1, 0)", {(0, 0, "/", True)}),
        # An operation on a kink's value marks it where its value reaches the
        # expression's.
        ("Y/abs(X)", {(0, 0, "/", True), (0, 1, "/", True)}),
        ("k/(1 + c/abs(X))", set()),
        ("exp(-c/abs(X))", set()),
        ("k*log(max(X, 0))", {(0, 0, "log", False), (0, 0, "log", True)}),
        ("exp(log(max(X, 0)))", {(0, 0, "log", False)}),
        # A division whose numerator is 0 on the surface too is 0/0 there,
        # not a number, and a NaN passes on through exp, atan and a divisor.
        # MODEL1006230121 writes x's sign this way inside an exp.
        ("exp(-X/abs(X)*c*X^2)", {(0, 0, "/", True), (0, 1, "/", True)}),
        ("if(X > c, atan((X - c)/(X - c)), 0)", {(0, 0, "/", True)}),
        ("if(X > c, exp(-(X - c)/(X - c)), 0)", {(0, 0, "/", True)}),
        ("if(X > c, k/(1 + (X - c)/(X - c)), 0)", {(0, 0, "/", True)}),
        # Not through a comparison or an inner if's branch, which need not
        # pass a NaN on, or sgn, which gives 0 for one; nor where the
        # numerator is 0 only on a part of the surface its divisor is not 0
        # on: at X = 0, Y/X is infinite.
        ("if(X > c, if((X - c)/(X - c) > d, 1, 0), 0)", set()),
        ("if(X > c, if(Y > d, (X - c)/(X - c), 1), 0)", set()),
        ("if(X > c, sgn((X - c)/(X - c)), 0)", set()),
        ("if(X*Y > 0, atan(Y/X), 0)", set()),
        # ExprTk's compiler reads 0*e, e*0 and 0/e as 0 where e is a name, a
        # function or most larger trees: 0/X is 0 at X = 0. A past mark is
        # read loosely, and stays. It does not fold a 0 beside an operation on
        # two names or numbers, nor beside some larger trees (0*(1/X) and
        # (0*(c*X))/X are NaN at X = 0), and the pass drops that mark too: a
        # mark missed.
        ("if(X > 0, 0/X, 1)", set()),
        ("if(X > 0, (1 - 1)/X, 1)", set()),
        ("if(X > 0, k + log(X)*0, 1)", {(0, 0, "log", False)}),
        ("if(X > 0, 0*k*Y/X, 1)", set()),
        ("if(X > 0, -(0*Y)/X, 1)", set()),
        ("if(X > 0, log2(1)*Y/X, 1)", set()),
        ("if(X > 0, 0*(1/X), 1)", set()),
        ("if(X > 0, (0*(c*X))/X, 1)", set()),
        ("if(X > 0, (0*(sin(Y)*2))/X, 1)", set()),
        ("if(X > c, k + 0/((X - c)/(X - c)), 1)", set()),
        ("if(X > 0, (0*X + Y)/X, 1)", {(0, 0, "/", True)}),
        # It works out every node that reads no name, keeps only the branch
        # of an if a number decides, and reads e^0 as 1: each of these is 0
        # at X = 0 in the engine.
        ("if(X > 0, sgn(0)/X, 1)", set()),
        ("if(X > 0, max(0, 0 - 1)/X, 1)", set()),
        ("if(X > 0, (4 % 2)/X, 1)", set()),
        ("if(X > 0, mod(4, 2)/X, 1)", set()),
        ("if(X > 0, (0 > 1)/X, 1)", set()),
        ("if(X > 0, (0 and 1)/X, 1)", set()),
        ("if(X > 0, atan2(0, 1)/X, 1)", set()),
        ("if(X > 0, if(1 > 0, 0, 1)/X, 1)", set()),
        ("if(X > 0, if(1 > 0, 0, X)/X, 1)", set()),
        ("if(X > 0, (X^0 - 1)/X, 1)", set()),
        ("if(X > 0, (pow(X, 0) - 1)/X, 1)", set()),
        ("if(X > 0, log2(1)/(X/X*erf(0) + erf(0)), 1)", set()),
        ("if(X > 0, log(X)*sgn(0), 1)", {(0, 0, "log", False)}),
        ("if(X > 0, if(sgn(0) < 1, 0, Y)/X, 1)", set()),
        # 0/0 and 0 times 1/0 are NaN, which an if reads as true.
        ("if(X > 0, if(0/0, 0, X)/X, 1)", set()),
        ("if(X > 0, if(0*(1/0), 0, X)/X, 1)", set()),
        # X/0 is NaN to ExprTk's compiler, and its short-circuit & and | are
        # 0 and 1 where a side decides them.
        ("if(X > 0, if(X/(1 - 1), 0, X)/X, 1)", set()),
        ("if(X > 0, if(X/sgn(0), 0, X)/X, 1)", set()),
        ("if(X > 0, (0 & X)/X, 1)", set()),
        ("if(X > 0, (sgn(0) & X)/X, 1)", set()),
        ("if(X > 0, if(1 | X, 0, X)/X, 1)", set()),
        ("if(X > 0, if(X | 2, 0, X)/X, 1)", set()),
        ("if(X > 0, (1 & X)*Y/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, X^0*Y/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, (0/X + 1)*Y/X, 1)", {(0, 0, "/", True)}),
        # A power of a number below 0 that may not be whole is not a number
        # (Python's is complex): read as one that may be 0.
        ("if(X > 0, (0 - 1)^0.5*log(X), 1)", {(0, 0, "log", False)}),
        ("if(X > 0, (X^sgn(0) - 1)/X, 1)", {(0, 0, "^", False)}),
        # And these are not a number at X = 0.
        ("if(X > 0, max(0, 1)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, (1 > 0)*Y/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, (1 or 0)*Y/X, 1)", {(0, 0, "/", True)}),
        # The engine's own functions, and a model's, are functions with side
        # effects to ExprTk, which it never works out: ln(1)/X is 0/0 at
        # X = 0.
        ("if(X > 0, ln(1)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, round(0.2)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, sign(0)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, g(2)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, if(1 > 0, Y, 0)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, if(X > c, 0, 0)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, (0 and X)/X, 1)", {(0, 0, "/", True)}),
        ("if(X > 0, min(0, Y)/X, 1)", {(0, 0, "/", True)}),
        # logn(x, b) is infinite at b = 1, and not a number below b = 0.
        ("if(X > 0, logn(2, X + 1), 1)", {(0, 0, "logn", True)}),
        ("if(X > c, logn(2, X - c), 1)", {(0, 0, "logn", False)}),
    ],
)
def test_a_mark_on_the_surface_is_of_the_branch_s_value(text, marks):
    texts = [text] if "f1" not in text else [text, "Y/X"]
    assert _marks(*texts)[1] == marks


@pytest.mark.parametrize(
    ("text", "marks"),
    [
        # MODEL0847999575's ICamax, a flux through a channel: X/(exp(X) - 1)
        # holds the factor X, but tends to 1 at X = 0, so X = 0 is no part
        # of its surface, and the division there is no mark on it.
        ("if(X/(exp(X) - 1) >= 0, 0, X/(exp(X) - 1))", set()),
        ("if(X*Y/(exp(X) - 1) > 0, 1/(exp(X) - 1), 0)", set()),
        # Where the other factor is finite, the part is one.
        ("if(X*Y/(exp(Y) + 1) > 0, 1/(exp(X) - 1), 0)", {(0, 0, "/", True)}),
        ("if(X/(exp(Y) - 1) > 0, 1/(exp(X) - 1), 0)", {(0, 0, "/", True)}),
    ],
)
def test_a_mark_on_the_surface_is_on_a_part_shown_to_be_one(text, marks):
    assert _marks(text)[1] == marks


def test_a_mark_follows_a_function_a_branch_reads():
    table = _table("sqrt(X - c)", "if(X > c, f0, 0)")
    (m,) = table.marks
    assert (m.switch, m.side, m.op, m.owner, m.text, m.on_surface) == (
        0,
        0,
        "sqrt",
        "f0",
        "sqrt(X-c)",
        False,
    )
    assert table[0].not_finite_past == frozenset({0})


# ─── Depth ────────────────────────────────────────────────────────────────────


def test_a_deep_tree_is_read_without_recursing():
    # Deeper than Python's recursion limit.
    depth = 3 * sys.getrecursionlimit()
    nested = "if(X > c, 0, " * depth + "1" + ")" * depth
    table = _table(nested, "if(" + "(" * depth + "X" + ")" * depth + " > c, 1, 0)")
    assert len(table) == depth + 1
    assert table[0].path == (0,)
    assert table[depth - 1].path == (2,) * (depth - 1) + (0,)
    assert len({s.surface for s in table}) == 1


def test_a_long_chain_of_functions_is_read_without_recursing():
    n = 3000
    chain = ["X", *(f"f{i} + 1" for i in range(n - 1)), f"if(f{n - 1} > c, 1, 0)"]
    table = _table(*chain)
    (s,) = table
    assert s.reads == "state" and "X" in s.names


@pytest.mark.parametrize(
    ("top", "link", "leaf"),
    [
        ("if(X > c, X - c, 0) + f1", "f{}/(1 + f{})", "X"),
        ("if(X > c, X - c, 0) + f1", "f{}/(k + f{})", "X"),
        ("if(X > c, X - c, 0) + f1", "tanh(1/f{}) + 1/f{}", "X - c"),
        ("f1", "max(f{}, 0) + f{}", "X"),
    ],
)
def test_a_chain_of_functions_each_read_twice_is_read_in_time(top, link, leaf):
    # Each function reads the next twice, so the expression, written out,
    # doubles with each: 2^40 terms. Read once per function, it takes under a
    # second on a laptop and a few on CI's Macs; read as written out, it would
    # never end. The bound is for that, not for a runner's speed.
    n = 40
    chain = [top, *(link.format(i + 2, i + 2) for i in range(n - 1)), leaf]
    start = time.perf_counter()
    assert _table(*chain)
    assert time.perf_counter() - start < 30.0


def test_keys_are_equal_where_their_terms_are_and_put_in_one_order():
    # Keys are told apart and ordered by a digest of their terms (_Key): keys
    # equal as tuples must stay equal, with one hash, however their numbers
    # are written, and the order must be one order, whatever order the keys
    # come in. A chain of keys deeper than Python's recursion limit gets its
    # digest too.
    from bngsim._switch_table import _Key

    x, y = ("s", "X"), ("s", "Y")

    def key(*terms):
        return _Key(terms)

    def nested(inner):
        return key((((("p", inner, 1), -1.0), (x, 1.0)), 2.0))

    pairs = [
        (key((((x, 1.0),), 2.0)), key((((x, 1),), 2))),
        (key((((x, 1.0),), 0.0)), key((((x, 1.0),), -0.0))),
        (nested(key((((y, 2.0),), 1.0))), nested(key((((y, 2),), 1)))),
    ]
    for a, b in pairs:
        # Written with operator, so that the linter turns no comparison into another.
        assert a is not b and operator.eq(a, b) and not operator.ne(a, b)
        assert hash(a) == hash(b)
        assert not a < b and not b < a and a <= b and b >= a

    keys = [
        key((((x, 1.0),), 2.0)),
        key((((x, 1.0),), 3.0)),
        key((((x, 2.0),), 2.0)),
        key((((y, 1.0),), 2.0)),
        nested(key((((y, 2.0),), 1.0))),
        nested(key((((y, 2.0),), 0.5))),
    ]
    assert len(set(keys)) == len(keys)
    assert all(a != b for i, a in enumerate(keys) for b in keys[i + 1 :])
    for a in keys:
        for b in keys:
            assert (a < b) == (b > a) and (a <= b) == (not b < a)
            assert (a < b) + (b < a) == (a is not b)
    order = sorted(keys)
    for k in range(len(keys)):
        assert sorted(keys[k:] + keys[:k]) == order
        assert sorted(reversed(keys[k:] + keys[:k])) == order
    # A NaN is not equal to itself unless it is one object, so keys that hold
    # two NaNs are no more equal than the tuples are, though their digests are.
    a, b = key((((x, 1.0),), float("nan"))), key((((x, 1.0),), float("nan")))
    assert operator.ne(a, b) and operator.ne(tuple(a), tuple(b))
    # Against a plain tuple, a key is a tuple: () sorts first.
    assert operator.lt((), keys[0]) and operator.gt(keys[0], ()) and operator.ne(keys[0], ())

    deep = key((((x, 1.0),), 1.0))
    for _ in range(3 * sys.getrecursionlimit()):
        deep = nested(deep)
    assert deep != nested(key((((x, 1.0),), 1.0)))


# ─── The models here ──────────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _net_corpus  # noqa: E402

# The source checkout, through the rig (#578): under run_tests.sh this file
# runs from a copy in a temporary directory.
_REPO = _net_corpus.ROOT


@functools.cache
def _oracle():
    path = _REPO / "parity_checks" / "switch_table" / "oracle.py"
    spec = importlib.util.spec_from_file_location("switch_table_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


@pytest.mark.filterwarnings("ignore:Legacy/deprecated BioNetGen")
def test_a_loaded_model_is_read_through_its_core():
    import bngsim

    model = bngsim.Model.load(str(_REPO / "tests" / "data" / "hill_rewrite.net"))
    table = switch_table(model)
    assert switch_table(model._core).switches[0].residual == table.switches[0].residual
    marked = {(m.switch, m.side, m.op, m.on_surface) for m in table.marks}
    assert marked == {(0, 0, "^", False)}
    assert {m.text.split("^")[1] for m in table.marks} == {"n", "(n-1)"}
    # A table's values at its knots come with it.
    wrapped = bngsim.Model.load(str(_REPO / "tests" / "data" / "wrap_single.net"))
    tables = ModelText.of(wrapped).tables
    assert [(t.xs, t.ys) for t in tables] == [((0.0, 1.0, 2.0), (1.0, 2.0, 4.0))]


def test_the_oracle_reads_a_far_change_centered_only_where_the_signs_hold():
    """The oracle reads a crossing's far change over the wide bracket and
    over one as wide centered on the near bracket, where the residual has
    the near ends' signs at its ends, so the centered one holds the same
    crossing: ``x`` does, and ``x*x``, above 0 at both, does not."""
    probe = object.__new__(_oracle()._KindProbe)
    probe.value = lambda point, x, g: g(x)
    lo, hi = (-1e-9, -1e-9), (1e-9, 1e-9)
    wide = ((-1e-9, -1e-9), (1.0, 1.0))
    assert probe.far(None, lo, hi, wide, lambda x: x) == [
        (-1e-9, 1.0),
        pytest.approx((-0.5, 0.5)),
    ]
    assert probe.far(None, lo, hi, wide, lambda x: x * x) == [(-1e-9, 1.0)]


def test_the_discontinuity_suite_declares_every_switch_the_table_holds():
    assert _oracle().suite() == 0


def _is_sbml(path: Path) -> bool:
    """SBML, not the BioNetGen XML NFsim reads, whose root is also <sbml>."""
    data = path.read_bytes()
    return b"<sbml" in data and b"ListOfMoleculeTypes" not in data


# The .net files git tracks (CI has those alone), and the SBML tests/data and
# the examples hold.
_MODELS = sorted(
    str(p.relative_to(_REPO))
    for p in [
        *_net_corpus.TRACKED,
        *filter(_is_sbml, (_REPO / "tests" / "data").rglob("*.xml")),
        *(_REPO / "python" / "bngsim" / "examples" / "models").glob("*.sbml"),
    ]
)


def test_the_corpus_here_is_large_enough_to_mean_something():
    assert sum(p.endswith(".net") for p in _MODELS) >= 150
    assert sum(not p.endswith(".net") for p in _MODELS) >= 20


@pytest.mark.parametrize("model", _MODELS)
def test_the_table_holds_every_switch_todays_code_handles(model):
    """Each of the previous engine's root conditions and stops, read back, is a switch of
    the table; each switch of the table that the previous engine has no surface for has a
    reason (it reads parameters only, no rate law reads it, it sits inside
    another switch's residual, ...); and the engine finds no reading, clock or
    kind wrong: no residual moves where its reading says it cannot, each clock
    moves at one rate, no bend's ``if`` jumps, and each of the previous engine's unit-rate
    counters is a clock."""
    row = _oracle().check_one(_REPO / model)
    for key in ("load_error", "table_error", "today_error"):
        assert key not in row, row[key]
    assert not row["today_only"], row["today_only"]
    assert not row["today_unread"], row["today_unread"]
    unexplained = [h for h in row["here_only"] if h["why"] == "unexplained"]
    assert not unexplained, unexplained
    for key in ("reads_wrong", "clocks_wrong", "kinds_wrong", "today_clocks_missed"):
        assert not row[key], row[key]


# A jump and two bends on a species (the residual of one changes sign at a
# pole too, where Xo^2 = k, which no float lands on exactly), a jump at a
# time, a species made at a rate that reads another (no clock), and one made
# at rate 1 (a clock, and one of the previous engine's unit-rate counters).
_DOCTORED_NET = """\
begin parameters
    1 c  0.5
    2 k  2.0
    3 one  1.0
    4 big  1000
end parameters
begin functions
    1 jump() if(Xo>c,1,0)
    2 bend() if(Xo>c,Xo-c,0)
    3 later() if(time()>c,1,0)
    4 fed() k*Xo
    5 polar() if(Xo/(Xo*Xo-k)>0,Xo*(Xo*Xo-k),0)
    6 pole() if(Xo/(Xo*Xo-k)>0,Xo,0)
    7 both() if(Xo>c&&Yo>big,1,0)
    8 part() if(Xo*(Yo-c)>0,Xo,0)
    9 stair() if(floor(Xo)>c,floor(Xo)-c,0)
    10 grow() k*Wo
    11 eq() if(equal(Xo,k),1,0)
    12 twice() if((Xo-one)*(Xo-big)>0,Xo-one,0)
    13 atzero() if(1-c/Xo>0,Xo-c,0)
    14 atk() if(1/(Xo-k)>0,1,0)
    15 held() if(1-c/Xo>0,Xo*(Xo-c),0)
    16 ratio() if(Xo>c,Xo-c,0)/(Xo-c)
    17 inner() if(Xo>one,Xo-one,0)
    18 outer() inner()/(Xo-one)
    19 nested() if(Yo>big,if(Xo>c,Xo-c,0)/(Xo-c),0)
end functions
begin species
    1 X() 1
    2 Y() 1
    3 Z() 0
    4 W() 0
    5 V() 0
end species
begin reactions
    1 1 2 jump #_R1
    2 1 2 bend #_R2
    3 2 1 later #_R3
    4 0 3 fed #_R4
    5 0 4 one #_R5
    6 1 2 polar #_R6
    7 1 2 pole #_R7
    8 1 2 both #_R8
    9 1 2 part #_R9
    10 1 2 stair #_R10
    11 0 5 grow #_R11
    12 1 2 eq #_R12
    13 1 2 twice #_R13
    14 1 2 atzero #_R14
    15 1 2 atk #_R15
    16 1 2 held #_R16
end reactions
begin groups
    1 Xo  1
    2 Yo  2
    3 Wo  4
end groups
"""


# U is a clock made at the rate H holds, and H starts at 1 and no reaction
# changes it: U runs at rate 1.
_HELD_RATE_NET = """\
begin parameters
    1 c  0.5
end parameters
begin functions
    1 rate() Ho
    2 late() if(Uo>c,1,0)
end functions
begin species
    1 H() 1
    2 U() 0
    3 X() 1
end species
begin reactions
    1 0 2 rate #_R1
    2 3 0 late #_R2
end reactions
begin groups
    1 Ho  1
    2 Uo  2
end groups
"""


def test_a_clock_s_rate_is_read_at_the_model_s_own_state(tmp_path):
    # The engine checks move every species, H among them, so U's rate at
    # those states is not the model's.
    path = tmp_path / "held_rate.net"
    path.write_text(_HELD_RATE_NET)
    row = _oracle().check_one(path)
    assert not row.get("clocks_wrong")
    assert row["clock_classes"]
    assert all(k.endswith("| rate 1") for k in row["clock_classes"]), row["clock_classes"]


def test_the_corpus_walk_skips_a_runs_directory_only_below_the_one_given(tmp_path):
    import argparse

    root = tmp_path / "runs" / "corpus"
    (root / "a").mkdir(parents=True)
    (root / "runs").mkdir()
    (root / "a" / "kept.net").write_text("kept")
    (root / "runs" / "output.net").write_text("output")
    files = _oracle()._files(argparse.Namespace(net=[str(root)], sbml=None))
    assert [p.name for p in files] == ["kept.net"]


def test_the_engine_checks_catch_a_table_doctored_wrong(tmp_path):
    """A positive control for the oracle's engine checks. Each of these is
    found: a jump listed as a bend, where the residual changes sign through a
    zero, through a pole (at a value no float holds, at 0, and at a
    parameter's value, where the probe's points land), on one part of a
    surface of two, at a line's
    second crossing past a first where it is continuous, or where another
    part of the condition hides the jump at the probe's point, and an
    equality's; a bend whose `if` is continuous but an expression that reads
    it jumps, in it, through a function, or in a branch of another switch's
    `if`; a switch on a
    species or on time listed as reading parameters only (or one on a
    species as reading time or a clock); a species whose rate reads state,
    or a clock that grows, listed as a clock; a clock a reaction makes listed
    as one at rate 0; and a unit-rate counter of the previous engine's left out of the
    clocks. The table as the pass builds it is caught by none: bends
    continuous through a zero and a pole of their residual, and one whose
    residual only jumps (at the floor's surface, which is the floor's), are
    not."""
    import dataclasses

    import bngsim
    from bngsim import _switch_table as st
    from bngsim._switch_sensitivity import switch_condition_scope

    path = tmp_path / "doctored.net"
    path.write_text(_DOCTORED_NET)
    model = bngsim.Model.from_net(str(path))
    text = st.ModelText.of(model)
    table = st.read_switches(text)
    trees = {(w, o): t for w, o, t in st._expressions(st._Model(text))}
    compares = {
        (s.owner, st.to_exprtk(s.residual)): s
        for s in table
        if s.construct in ("compare", "equal")
    }
    assert {k: (s.kind, s.reads) for k, s in compares.items()} == {
        ("jump", "Xo-c"): ("jump", "state"),
        ("bend", "Xo-c"): ("bend", "state"),
        ("later", "time()-c"): ("jump", "time"),
        ("polar", "Xo/(Xo*Xo-k)"): ("bend", "state"),
        ("pole", "Xo/(Xo*Xo-k)"): ("jump", "state"),
        ("both", "Xo-c"): ("jump", "state"),
        ("both", "Yo-big"): ("jump", "state"),
        ("part", "Xo*(Yo-c)"): ("jump", "state"),
        ("stair", "floor(Xo)-c"): ("bend", "state"),
        ("eq", "Xo-k"): ("jump", "state"),
        ("twice", "(Xo-one)*(Xo-big)"): ("jump", "state"),
        ("atzero", "1-c/Xo"): ("jump", "state"),
        ("atk", "1/(Xo-k)"): ("jump", "state"),
        ("held", "1-c/Xo"): ("bend", "state"),
        ("ratio", "Xo-c"): ("jump", "state"),
        ("inner", "Xo-one"): ("jump", "state"),
        ("nested", "Yo-big"): ("jump", "state"),
        ("nested", "Xo-c"): ("jump", "state"),
    }
    assert [(c.name, c.made) for c in table.clocks] == [("W()", True)]

    def view(**changes):
        switches = tuple(
            dataclasses.replace(s, **changes[key])
            if (key := f"{s.owner}:{st.to_exprtk(s.residual)}") in changes
            else s
            for s in table
        )
        clocks = changes.get("clocks", table.clocks)
        doctored = dataclasses.replace(table, switches=switches, clocks=clocks)
        return _oracle()._engine_checks(model, text, doctored, trees, b"doctored")

    clean = view()
    assert not clean["reads_wrong"] and not clean["clocks_wrong"] and not clean["kinds_wrong"]
    bends = {k: v for k, v in clean["kinds"].items() if k.startswith("bend")}
    assert bends == {"bend: continuous": 3, "bend: unchecked": 1}
    # The bend at Xo = c shares its surface with jumps, so the rate check
    # sets those crossings aside rather than blame the bend for them.
    assert not clean["rates_wrong"] and clean["rates_beside_a_jump"] > 0

    for key in (
        "jump:Xo-c",
        "pole:Xo/(Xo*Xo-k)",
        "both:Xo-c",
        "part:Xo*(Yo-c)",
        "eq:Xo-k",
        "twice:(Xo-one)*(Xo-big)",
        "atzero:1-c/Xo",
        "atk:1/(Xo-k)",
        "ratio:Xo-c",
        "inner:Xo-one",
        "nested:Xo-c",
    ):
        wrong = view(**{key: {"kind": "bend"}})["kinds_wrong"]
        owner, residual = key.split(":", 1)
        assert [w["switch"] for w in wrong] == [
            repr(dataclasses.replace(compares[(owner, residual)], kind="bend"))
        ], key

    wrong = view(**{"jump:Xo-c": {"reads": "parameter"}, "later:time()-c": {"reads": "parameter"}})
    assert sorted((w["reads"], tuple(w["moved_by"])) for w in wrong["reads_wrong"]) == [
        ("parameter", ("other species", "species")),
        ("parameter", ("time",)),
    ]
    assert view(**{"jump:Xo-c": {"reads": "time"}})["reads_wrong"]
    assert view(**{"jump:Xo-c": {"reads": "clock"}})["reads_wrong"]

    (w,) = table.clocks
    z = st.Clock(species=2, name="Z()", observables=(), made=True, event_set=False)
    v = st.Clock(species=4, name="V()", observables=(), made=True, event_set=False)
    wrong = view(clocks=(w, z, v))["clocks_wrong"]
    assert [x["name"] for x in wrong] == ["Z()", "V()"]
    wrong = view(clocks=(dataclasses.replace(w, made=False),))["clocks_wrong"]
    assert [(x["name"], x["made"]) for x in wrong] == [("W()", False)]

    missed = _oracle()._today_clocks_missed
    assert missed(model, table, switch_condition_scope) == []
    no_clocks = dataclasses.replace(table, clocks=())
    assert missed(model, no_clocks, switch_condition_scope) == [
        {"name": "W()", "species": 3},
        {"name": "Wo", "species": 3},
    ]


# Each switch on a surface of its own, so no bend's crossing is beside a
# listed jump's.
_RATES_NET = """\
begin parameters
    1 c  0.5
    2 k  2.0
    3 a  1.0
    4 b  1.0
    5 d  3.0
end parameters
begin functions
    1 bend() if(Xo>c,Xo-c,0)
    2 sgnx() abs(Xo-k)/(Xo-k)
    3 flat() if(Xo>d,Xo-d+a,b)
    4 mx() max(0,Xo-c)*Yo
end functions
begin species
    1 X() 1
    2 Y() 1
end species
begin reactions
    1 1 2 bend #_R1
    2 1 2 sgnx #_R2
    3 1 2 flat #_R3
    4 2 1 mx #_R4
end reactions
begin groups
    1 Xo  1
    2 Yo  2
end groups
"""


def test_the_rate_check_catches_a_bend_whose_right_hand_side_jumps(tmp_path):
    """The oracle's rate check reads the engine's whole right-hand side across
    each listed bend, at the model's parameters and at drawn ones: the
    contract's own quantity. A step listed as a bend is caught where its
    rate jumps at the model's values (``abs(X - k)/(X - k)``), and one
    whose branches meet only at the model's values (``a == b``) is caught at
    the draws, as a kind holds for every value of the parameters. The table
    as the pass builds it is caught by neither."""
    import dataclasses

    import bngsim
    from bngsim import _switch_table as st

    path = tmp_path / "rates.net"
    path.write_text(_RATES_NET)
    model = bngsim.Model.from_net(str(path))
    text = st.ModelText.of(model)
    table = st.read_switches(text)
    trees = {(w, o): t for w, o, t in st._expressions(st._Model(text))}
    assert [(s.owner, s.kind) for s in table] == [
        ("bend", "bend"),
        ("sgnx", "jump"),
        ("flat", "jump"),
        ("mx", "bend"),
    ]

    def view(owner=None):
        switches = tuple(
            dataclasses.replace(s, kind="bend") if s.owner == owner else s for s in table
        )
        doctored = dataclasses.replace(table, switches=switches)
        return _oracle()._engine_checks(model, text, doctored, trees, b"rates")

    clean = view()
    assert clean["rates_wrong"] == [] and clean["rates_beside_a_jump"] == 0
    assert clean["rates"] == {"model: continuous": 2, "drawn: continuous": 4}

    def caught(owner):
        return sorted({w["parameters"].split()[0] for w in view(owner)["rates_wrong"]})

    assert caught("sgnx") == ["draw", "model"]
    assert caught("flat") == ["draw"]
    # The kind probe reads the switch's own value at the model's parameters
    # only, so the flat step's doctoring is the rate check's alone to catch.
    assert view("flat")["kinds_wrong"] == []


def test_the_rate_check_keeps_a_bend_s_worst_crossing(tmp_path, monkeypatch):
    """A bend is read at every crossing the walks find, and one jump among
    them is a jump, whatever the crossings before it read."""
    import bngsim
    from bngsim import _switch_table as st

    path = tmp_path / "rates.net"
    path.write_text(_RATES_NET)
    model = bngsim.Model.from_net(str(path))
    text = st.ModelText.of(model)
    table = st.read_switches(text)
    trees = {(w, o): t for w, o, t in st._expressions(st._Model(text))}
    oracle = _oracle()
    monkeypatch.setattr(
        oracle._RateProbe, "walk", lambda self, point, walk, texts: iter(["continuous", "jump"])
    )
    got = oracle._engine_checks(model, text, table, trees, b"rates")
    assert sorted({w["switch"].split(",")[1] for w in got["rates_wrong"]}) == [
        " function 'bend'",
        " function 'mx'",
    ]


def test_a_deep_chain_of_derived_parameters_is_read_once_per_link(tmp_path, monkeypatch):
    """Each derived parameter reads the one before it three times, so written
    out the top one is ``3**levels`` copies of the ``min`` at the bottom, and
    the table once took each of them on its own: a run of a corpus model
    (``synthesis_v3.bngl``) on the held engine did not return. The work per
    link is counted, and stopped past ten times what the chain needs."""
    import bngsim
    from bngsim import _switch_table as st

    counts: list[int] = []
    put_side = st._put_side

    def counted(*args):
        counts[-1] += 1
        assert counts[-1] < 20_000, "each copy of a link is read on its own"
        return put_side(*args)

    monkeypatch.setattr(st, "_put_side", counted)
    for levels in (6, 12):
        chain = ["k 0.4", "h 0.6", "d0 min(k, h)"]
        chain += [f"d{i + 1} d{i}*(1 + d{i})/(d{i} + 2)" for i in range(levels)]
        lines = [f"{i} {text}" for i, text in enumerate(chain, 1)]
        path = tmp_path / f"chain{levels}.net"
        path.write_text(
            "begin parameters\n" + "\n".join(lines) + "\nend parameters\n"
            "begin species\n1 X() 0\n2 E() 1\nend species\n"
            f"begin functions\n1 r() d{levels}\nend functions\n"
            "begin reactions\n1 0 1 r\n2 1 0 k\nend reactions\n"
        )
        counts.append(0)
        table = st.read_switches(st.ModelText.of(bngsim.Model.from_net(str(path))))
        assert [s.kind for s in table] == ["bend"]
    assert 0 < counts[1] < 5 * counts[0]
