"""GH #556 — an n-ary ``max``/``min`` must reach the generated C as binary calls.

ExprTk's ``max`` and ``min`` take any number of arguments; C's ``fmax`` and
``fmin`` take exactly two. The identifier pass renamed ``max`` to ``fmax`` and
left the arguments alone, so ``max(A,2,3)`` became ``fmax(obs_A,2.0,3.0)``, which
the compiler rejects ("too many arguments to function call, expected 2, have
3"). A model loaded through the sympy round trip never showed this, because that
emitter already folds an n-ary call. A ``.net`` function body keeps the call as
written, so an explicit ``codegen=True`` run and every forward sensitivity run of
such a model failed to build while the interpreted run was fine.

The fix nests the call into binary calls, grouped as ExprTk groups it:
``max(a,b,c)`` becomes ``bngsim_max(bngsim_max(a, b), c)``. Four and five
arguments are not a left fold in ExprTk: it pairs the first four,
``max(max(a,b),max(c,d))``, which differs from the fold when an argument is NaN
(issue #1507; test_codegen_minmax_nan.py). The C printer of the expression tree
does the nesting since #1919 (``bngsim._expr_c``).

ExprTk also accepts a one-argument call and returns the argument; ``fmax(a)``
does not compile, so ``max(a)`` becomes ``(a)``. The zero-argument form, which
ExprTk rejects, the tree refuses too, and codegen declines.
"""

from __future__ import annotations

import contextlib
import io

import bngsim
import numpy as np
import pytest
from bngsim._codegen import CodegenDeclined, _c_names, _expr_to_c, _rate_law_c

NET = """begin parameters
    1 k       0.1  # Constant
    2 n       2.5  # Constant
end parameters
begin functions
    1 law() {body}
end functions
begin species
    1 A() {a0}
end species
begin reactions
    1 1 0 law #_R1
end reactions
begin groups
    1 A                    1
end groups
"""


def _model(tmp_path, body: str, a0: float = 5.0):
    p = tmp_path / "m.net"
    p.write_text(NET.format(body=body, a0=a0))
    with contextlib.redirect_stderr(io.StringIO()):
        return bngsim.Model.from_net(str(p))


def _run(tmp_path, body: str, a0: float = 5.0, codegen: bool = False, t_end: float = 20.0):
    m = _model(tmp_path, body, a0)
    with contextlib.redirect_stderr(io.StringIO()):
        return bngsim.Simulator(m, method="ode", codegen=codegen).run(
            t_span=(0.0, t_end), n_points=21
        )


# ── The printer ──────────────────────────────────────────────────────────────


def _c(expr: str) -> str:
    """The C for ``expr``, each name read as itself."""
    names = ("a", "b", "c", "d", "e", "f", "k", "maxval")
    return _rate_law_c(expr, _c_names({n: n for n in names}, {}, {}, {}))


@pytest.mark.parametrize(
    "expr, expect",
    [
        ("max(a,b,c)", "bngsim_max(bngsim_max(a, b), c)"),
        ("min(a,b,c)", "bngsim_min(bngsim_min(a, b), c)"),
        # ExprTk's process_4 and process_5 pair the first four (issue #1507);
        # six or more are a left fold again.
        ("max(a,b,c,d)", "bngsim_max(bngsim_max(a, b), bngsim_max(c, d))"),
        ("min(a,b,c,d,e)", "bngsim_min(bngsim_min(bngsim_min(a, b), bngsim_min(c, d)), e)"),
        (
            "max(a,b,c,d,e,f)",
            "bngsim_max(bngsim_max(bngsim_max(bngsim_max(bngsim_max(a, b), c), d), e), f)",
        ),
        ("max(a, b, c)", "bngsim_max(bngsim_max(a, b), c)"),
        # an n-ary call inside another n-ary one
        ("max(a,min(b,c,d),e)", "bngsim_max(bngsim_max(a, bngsim_min(bngsim_min(b, c), d)), e)"),
        # ...and inside a binary one
        ("max(a,min(b,c,d))", "bngsim_max(a, bngsim_min(bngsim_min(b, c), d))"),
        # ...and inside the other engine calls
        ("sum(max(a,b,c))", "((bngsim_max(bngsim_max(a, b), c)))"),
        # arguments that are expressions, with commas of their own
        ("max(a+b, pow(b,c), 2)", "bngsim_max(bngsim_max(a+b, pow(b, c)), 2.0)"),
    ],
)
def test_an_n_ary_call_nests_as_exprtk_groups_it(expr, expect):
    assert _c(expr) == expect


@pytest.mark.parametrize(
    "expr, expect",
    [
        ("max(a,b)", "bngsim_max(a, b)"),
        ("min(a,b)", "bngsim_min(a, b)"),
        # spacing inside a binary call does not matter
        ("max (a, b)", "bngsim_max(a, b)"),
        ("min( a ,b )", "bngsim_min(a, b)"),
        ("max(a,min(b,c))", "bngsim_max(a, bngsim_min(b, c))"),
        # a name that merely ends in one
        ("k*maxval", "k*maxval"),
    ],
)
def test_a_binary_call_is_one_call(expr, expect):
    assert _c(expr) == expect


def test_the_issue_expression_translates_to_binary_c():
    out = _expr_to_c("max(a,b,c)", ["a", "b", "c"], [], [], [])
    assert out == "bngsim_max(bngsim_max(p[0], p[1]), p[2])"
    out = _expr_to_c("min(a,b,c)", ["a", "b", "c"], [], [], [])
    assert out == "bngsim_min(bngsim_min(p[0], p[1]), p[2])"


@pytest.mark.parametrize(
    "expr, expect",
    [
        ("max(a)", "(a)"),
        ("min(a)", "(a)"),
        ("max( a+b )", "(a+b)"),
        # inside an n-ary call, and holding one
        ("max(min(a),b,c)", "bngsim_max(bngsim_max((a), b), c)"),
        ("min(max(a,b,c))", "(bngsim_max(bngsim_max(a, b), c))"),
        # a comparison is a double where nothing converts it (#1495)
        ("max(a>b)/max(c>d)", "(((a>b) ? 1.0 : 0.0))/(((c>d) ? 1.0 : 0.0))"),
    ],
)
def test_a_one_argument_call_returns_its_argument(expr, expect):
    """ExprTk's max(a)/min(a) is a; fmax/fmin would refuse a single argument."""
    assert _c(expr) == expect


def test_a_zero_argument_call_declines():
    """ExprTk rejects max(), so no accepted model carries one."""
    with pytest.raises(CodegenDeclined, match="max"):
        _c("max()")


def test_a_name_that_merely_ends_in_max_is_not_max():
    """``vmax`` is no engine function and no name of the model's."""
    with pytest.raises(CodegenDeclined, match="vmax"):
        _c("vmax(a,b,c)")


def test_a_one_argument_call_translates_to_c():
    assert _expr_to_c("max(a)", ["a"], [], [], []) == "(p[0])"


def test_a_deep_nest_prints_without_recursion():
    """The tree is printed by a fold, not a recursion, so a nest deeper than
    Python's stack prints, and its cost grows with its size."""
    expr = "a"
    for _ in range(5000):
        expr = f"max(a,{expr})"
    out = _c(expr)
    assert out.count("bngsim_max(") == 5000


# ── The models build, and compute what the interpreter computes ──────────────

# A starts at 5 and decays through every threshold below, so each case switches
# which argument wins at least once over the window.
CASES = [
    "k*max(A,2,3)",
    "k*min(A,2,3)",
    "k*A*min(A,4,3.5,n)",
    "k*max(1,min(A,4,3))",
    "k*A*max(min(A,4,3),n,1)",
    # one argument: ExprTk returns it, and it must compile
    "k*max(A)",
    "k*A*min(max(A),n,1)",
]


@pytest.mark.parametrize("body", CASES)
def test_the_compiled_path_matches_the_interpreter(tmp_path, body):
    interpreted = np.asarray(_run(tmp_path, body, codegen=False).species)[:, 0]
    compiled = np.asarray(_run(tmp_path, body, codegen=True).species)[:, 0]
    # Same reduction in the same order, so this is an equality, not a tolerance.
    assert compiled == pytest.approx(interpreted, rel=0, abs=0)
    # ...and the model went somewhere, so the equality is not two flat lines.
    assert interpreted[-1] < interpreted[0]


def test_it_matches_the_nested_spelling(tmp_path):
    """The n-ary call and the nested form the loader writes are the same model."""
    nary = np.asarray(_run(tmp_path, "k*A*min(A,4,3.5,n)", codegen=True).species)[:, 0]
    nested = np.asarray(_run(tmp_path, "k*A*min(min(min(A,4),3.5),n)", codegen=True).species)[:, 0]
    assert nary == pytest.approx(nested, rel=0, abs=0)
