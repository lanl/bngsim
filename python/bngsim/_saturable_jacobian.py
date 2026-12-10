"""Native, **SymPy-free** closed-form differentiation of saturable rate laws
(GH #151).

The GH #76 analytical Jacobian differentiates Functional rate laws with SymPy
(``bngsim._jacobian.differentiate_rate_law`` → ``sympy_to_exprtk`` /
``sympy_to_c``). SymPy is correct but slow: a model with many saturable
Functional reactions can blow the per-build derivation budget (#95), and because
``NetworkModel::analytical_jacobian_complete()`` is all-or-nothing, a single
un-derived reaction discards the whole model's closed-form Jacobian.

Saturable kinetics are a small, fixed algebraic family — Hill terms, rational /
saturation terms (the legacy ``Sat``/``Hill`` ``.net`` tokens, #48), basal +
regulated production, and products / shared-denominator sums of those over
several regulators. Every member is built from ``+ - * / ^`` (and a handful of
unary functions) over species and parameters, with the Hill exponents and
half-saturation constants being *parameters* (constant w.r.t. species). Their
derivatives therefore have simple closed forms (sum / product / quotient / power
/ chain rule) that can be emitted directly, with no CAS in the loop.

This module is that direct path. It:

1. **tokenizes + parses** an (already function-inlined) ExprTk rate-law string
   into a tiny arithmetic AST — only ``+ - * / ^``, unary ``±``, parentheses,
   ``time()``, and the unary functions ``exp``/``log``/``ln``/``sqrt`` plus
   two-arg ``pow``. Anything else (``if(``, comparisons, logical operators,
   an un-whitelisted function, an un-inlined user call) makes parsing fail;
2. **differentiates** the AST in closed form w.r.t. a single named variable,
   treating every other identifier as constant; and
3. **emits** the derivative as an ExprTk string *or* a C (``math.h``) string,
   reusing the same power-emission idioms as the SymPy emitters.

Robustness contract (identical to ``bngsim._jacobian``): every entry point
returns ``None`` (never raises, never a wrong derivative) when an expression
falls outside the recognized family. The caller then drops to the SymPy path,
and failing that to the finite-difference Jacobian — so the native path is a
strict speedup where it engages and byte-identical to before where it does not.

The whole module imports no SymPy. ``bngsim._jacobian`` tries it first and only
imports SymPy for the genuine fallback, so a model whose Functional rate laws
are entirely within this family obtains a complete analytical Jacobian with zero
SymPy invocations — even with SymPy uninstalled.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet

# Reuse the function-inliner and keyword set from the SymPy path. These are
# pure-Python (no SymPy at import); the time placeholder must match so the
# codegen C resolver maps it to the time variable identically for both paths.
from bngsim._codegen import _PY_KEYWORD_PARAM_NAMES
from bngsim._expr_c import NoCForm, to_c
from bngsim._expr_tree import (
    Arith,
    Compare,
    ExpressionSyntaxError,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    Time,
)
from bngsim._expr_tree import (
    parse as _parse_expr_tree,
)
from bngsim._expr_tree import (
    to_exprtk as _tree_to_exprtk,
)
from bngsim._jacobian import _TIME_SYM, _inline_functions

# Unary functions whose derivative is known and emittable. ``ln`` canonicalizes
# to ``log`` (natural log in both ExprTk and C). Anything not here fails parsing
# → SymPy fallback.
_UNARY_FUNCS = {"exp", "log", "ln", "sqrt"}
_CANONICAL_FUNC = {"exp": "exp", "log": "log", "ln": "log", "sqrt": "sqrt"}


class _NativeError(Exception):
    """Internal: the expression is outside the recognized saturable family
    (unparseable, an un-whitelisted construct, or an unresolvable symbol).
    Caught at every public boundary and converted to a ``None`` return."""


# ─── AST ────────────────────────────────────────────────────────────────────
#
# Tagged tuples, immutable and cheap to hash/compare:
#   ('num', float)            numeric literal
#   ('var', name)             identifier — a state observable or a constant param
#   ('time',)                 time()
#   ('neg', a)                unary minus
#   ('+'|'-'|'*'|'/'|'^', a, b)   binary op
#   ('call', name, (arg,))    exp/log/sqrt (canonical name)
#   ('guard', s, h, a)        if((s > 0) or (h <= 0) or (h >= 1), a, 0) — the
#                             zero guard the .net loader writes around its Hill
#                             body (#1497)

_ZERO = ("num", 0.0)
_ONE = ("num", 1.0)


def _num(x: float):
    return ("num", float(x))


def _is_num(n) -> bool:
    return n[0] == "num"


def _is_zero(n) -> bool:
    return n[0] == "num" and n[1] == 0.0


def _is_one(n) -> bool:
    return n[0] == "num" and n[1] == 1.0


# Smart constructors: fold constants and collapse identities so differentiation
# does not build a tree full of ``0 +``, ``1 *`` and ``x - 0`` that would bloat
# the emitted string. Each returns a normalized AST node.


def _mk_neg(a):
    if _is_zero(a):
        return _ZERO
    if _is_num(a):
        return _num(-a[1])
    if a[0] == "neg":
        return a[1]
    return ("neg", a)


def _mk_add(a, b):
    if _is_zero(a):
        return b
    if _is_zero(b):
        return a
    if _is_num(a) and _is_num(b):
        return _num(a[1] + b[1])
    # a + (-b) → a - b
    if b[0] == "neg":
        return _mk_sub(a, b[1])
    if a[0] == "neg":
        return _mk_sub(b, a[1])
    return ("+", a, b)


def _mk_sub(a, b):
    if _is_zero(b):
        return a
    if _is_zero(a):
        return _mk_neg(b)
    if _is_num(a) and _is_num(b):
        return _num(a[1] - b[1])
    if b[0] == "neg":  # a - (-b) → a + b
        return _mk_add(a, b[1])
    return ("-", a, b)


def _mk_mul(a, b):
    if _is_zero(a) or _is_zero(b):
        return _ZERO
    if _is_one(a):
        return b
    if _is_one(b):
        return a
    if _is_num(a) and _is_num(b):
        return _num(a[1] * b[1])
    return ("*", a, b)


def _mk_div(a, b):
    if _is_zero(a):
        return _ZERO
    if _is_one(b):
        return a
    if _is_num(a) and _is_num(b) and b[1] != 0.0:
        return _num(a[1] / b[1])
    return ("/", a, b)


def _mk_pow(a, b):
    if _is_zero(b):
        return _ONE
    if _is_one(b):
        return a
    if _is_num(a) and _is_num(b):
        try:
            v = a[1] ** b[1]
        except (ValueError, OverflowError, ZeroDivisionError):
            return ("^", a, b)
        if v == v and v not in (float("inf"), float("-inf")):
            return _num(v)
    return ("^", a, b)


def _mk_call(name: str, arg):
    return ("call", name, (arg,))


# ─── Parse from the one expression tree (#2047) ───────────────────────────────


def _is_num_val(node: Node, value: float) -> bool:
    return isinstance(node, Num) and node.value == value


def _match_hill_guard_parts(node: If) -> tuple[str, Node, Node]:
    """Match ``if((s > 0) or (h <= 0) or (h >= 1), a, 0)``, the guard the
    ``.net`` loader writes around its Hill body (#1497; also with ``||`` for
    ``or`` as ``write_net`` writes it), and no other ``if``.

    Returns ``(state_name, exponent_node, body_node)`` so :func:`_from_expr_tree`
    can convert the subtrees iteratively."""
    if not _is_num_val(node.otherwise, 0.0):
        raise _NativeError("unsupported if() else branch")
    cond = node.cond
    if not (
        isinstance(cond, Logic)
        and cond.op == "or"
        and isinstance(cond.left, Logic)
        and cond.left.op == "or"
    ):
        raise _NativeError("unsupported if() condition")
    c1, c2, c3 = cond.left.left, cond.left.right, cond.right
    if not (
        isinstance(c1, Compare)
        and c1.op == ">"
        and isinstance(c1.left, Sym)
        and _is_num_val(c1.right, 0.0)
    ):
        raise _NativeError("unsupported if() state guard")
    if not (
        isinstance(c2, Compare)
        and c2.op == "<="
        and _is_num_val(c2.right, 0.0)
        and isinstance(c3, Compare)
        and c3.op == ">="
        and _is_num_val(c3.right, 1.0)
        and c2.left == c3.left
    ):
        raise _NativeError("unsupported if() exponent bounds")
    return c1.left.name, c2.left, node.then


def _from_expr_tree(root: Node):
    """Iteratively convert a :class:`bngsim._expr_tree.Node` into this module's
    arithmetic AST, raising :class:`_NativeError` for any construct outside the
    saturable family."""
    results: list = []
    stack: list[tuple[Node, bool, object]] = [(root, False, None)]
    while stack:
        node, expanded, meta = stack.pop()
        if not expanded:
            if isinstance(node, Num):
                results.append(_num(node.value))
            elif isinstance(node, Sym):
                results.append(("var", node.name))
            elif isinstance(node, Time):
                results.append(("time",))
            elif isinstance(node, Neg):
                stack.append((node, True, "neg"))
                stack.append((node.operand, False, None))
            elif isinstance(node, Arith):
                if node.op not in ("+", "-", "*", "/", "^"):
                    raise _NativeError(f"unsupported operator {node.op!r}")
                stack.append((node, True, node.op))
                stack.append((node.right, False, None))
                stack.append((node.left, False, None))
            elif isinstance(node, Func):
                if node.name in _UNARY_FUNCS and len(node.args) == 1:
                    stack.append((node, True, ("call", _CANONICAL_FUNC[node.name])))
                    stack.append((node.args[0], False, None))
                elif node.name == "pow" and len(node.args) == 2:
                    stack.append((node, True, "^"))
                    stack.append((node.args[1], False, None))
                    stack.append((node.args[0], False, None))
                else:
                    raise _NativeError(f"unsupported call {node.name}({len(node.args)} args)")
            elif isinstance(node, If):
                state_name, exp_node, then_node = _match_hill_guard_parts(node)
                stack.append((node, True, ("guard", state_name)))
                stack.append((then_node, False, None))
                stack.append((exp_node, False, None))
            else:
                raise _NativeError(f"unsupported node {type(node).__name__}")
            continue

        if meta == "neg":
            results.append(_mk_neg(results.pop()))
        elif meta == "+":
            right = results.pop()
            results.append(_mk_add(results.pop(), right))
        elif meta == "-":
            right = results.pop()
            results.append(_mk_sub(results.pop(), right))
        elif meta == "*":
            right = results.pop()
            results.append(_mk_mul(results.pop(), right))
        elif meta == "/":
            right = results.pop()
            results.append(_mk_div(results.pop(), right))
        elif meta == "^":
            right = results.pop()
            results.append(_mk_pow(results.pop(), right))
        elif isinstance(meta, tuple) and meta[0] == "call":
            results.append(_mk_call(meta[1], results.pop()))
        elif isinstance(meta, tuple) and meta[0] == "guard":
            then_ast = results.pop()
            exp_ast = results.pop()
            results.append(("guard", ("var", meta[1]), exp_ast, then_ast))
        else:
            raise _NativeError(f"unexpected tag {meta!r}")
    return results[0]


class _EitherSymbols:
    __slots__ = ("_a", "_b")

    def __init__(self, a, b) -> None:
        self._a = a
        self._b = b

    def __contains__(self, item: object) -> bool:
        return item in self._a or item in self._b


def _parse(expr: str, symbols=None):
    try:
        tree = _parse_expr_tree(expr, symbols=symbols)
    except ExpressionSyntaxError as exc:
        raise _NativeError(str(exc)) from exc
    return _from_expr_tree(tree)


# ─── Closed-form differentiation ────────────────────────────────────────────────


def _diff(node, target: str):
    """∂node/∂target in closed form. ``target`` is the only non-constant
    identifier; every other ``('var', …)`` and ``('time',)`` is constant."""
    tag = node[0]
    if tag == "num" or tag == "time":
        return _ZERO
    if tag == "var":
        return _ONE if node[1] == target else _ZERO
    if tag == "neg":
        return _mk_neg(_diff(node[1], target))
    if tag == "+":
        return _mk_add(_diff(node[1], target), _diff(node[2], target))
    if tag == "-":
        return _mk_sub(_diff(node[1], target), _diff(node[2], target))
    if tag == "*":
        a, b = node[1], node[2]
        return _mk_add(_mk_mul(_diff(a, target), b), _mk_mul(a, _diff(b, target)))
    if tag == "/":
        a, b = node[1], node[2]
        da, db = _diff(a, target), _diff(b, target)
        # Numerically stable quotient derivative: da/b − (a/b)·(db/b).
        # Mathematically identical to (da·b − a·db)/b², but every intermediate
        # stays at result scale instead of result×b². The naive numerator
        # overflows to ±inf (→ nan) for saturable terms like u/(1+u) whose u can
        # be astronomically large at extreme states — e.g. a Hill term in
        # conc/volume with a very small compartment volume. The stable form never
        # forms that product.
        if _is_zero(db):  # b constant: (a/b)' = da/b
            return _mk_div(da, b)
        a_over_b = _mk_div(a, b)
        if _is_zero(da):  # a constant: (a/b)' = −(a/b)·(db/b)
            return _mk_neg(_mk_mul(a_over_b, _mk_div(db, b)))
        return _mk_sub(_mk_div(da, b), _mk_mul(a_over_b, _mk_div(db, b)))
    if tag == "^":
        return _diff_pow(node[1], node[2], target)
    if tag == "call":
        return _diff_call(node, target)
    if tag == "guard":
        d = _diff(node[3], target)
        return _ZERO if _is_zero(d) else ("guard", node[1], node[2], d)
    raise _NativeError(f"cannot differentiate {tag!r}")


def _diff_pow(base, exp, target: str):
    da = _diff(base, target)
    de = _diff(exp, target)
    de_zero = _is_zero(de)
    da_zero = _is_zero(da)
    if de_zero and da_zero:
        return _ZERO
    if de_zero:
        # d/dx base^exp = exp · base^(exp−1) · d(base)/dx   (exp constant).
        # Emits a MULTIPLY (base^(exp−1)), never base^exp / base — so it cannot
        # produce a removable x^n/x → 0/0 the way the SymPy path's raw output can
        # (which is why no _remove_removable_power_denominators rewrite is needed).
        new_exp = _mk_sub(exp, _ONE)
        return _mk_mul(_mk_mul(exp, _mk_pow(base, new_exp)), da)
    if da_zero:
        # d/dx a^exp = a^exp · ln(a) · d(exp)/dx   (base constant: a^x exponential).
        return _mk_mul(_mk_mul(_mk_pow(base, exp), _mk_call("log", base)), de)
    # General base^exp with the SAME state variable in BOTH base and exponent
    # (e.g. A^A). The closed form base^exp·(de·ln(base) + exp·da/base) divides by
    # the base AND takes ln(base) — both singular at base=0 (a removable 0/0 of the
    # x^x kind). This is outside the saturable family and SymPy simplifies it
    # better (e.g. A/A → 1), so defer it rather than emit the fragile form.
    raise _NativeError("general power: state in both base and exponent")


def _diff_call(node, target: str):
    name, arg = node[1], node[2][0]
    da = _diff(arg, target)
    if _is_zero(da):
        return _ZERO
    if name == "exp":
        return _mk_mul(_mk_call("exp", arg), da)
    if name == "log":  # natural log: d/dx log(a) = da/a
        return _mk_div(da, arg)
    if name == "sqrt":  # d/dx sqrt(a) = da / (2·sqrt(a))
        return _mk_div(da, _mk_mul(_num(2.0), _mk_call("sqrt", arg)))
    raise _NativeError(f"cannot differentiate call {name}")


# ─── Helpers over the AST ───────────────────────────────────────────────────────


def _var_names(node, out: set[str]):
    tag = node[0]
    if tag == "var":
        out.add(node[1])
    elif tag == "neg":
        _var_names(node[1], out)
    elif tag in ("+", "-", "*", "/", "^"):
        _var_names(node[1], out)
        _var_names(node[2], out)
    elif tag == "call":
        _var_names(node[2][0], out)
    elif tag == "guard":
        for part in node[1:]:
            _var_names(part, out)
    # num / time carry no variable names
    return out


def _takes_log_of_state(node, state_names: AbstractSet[str]) -> bool:
    """True if the rate law takes a logarithm of something the state can move.

    GH #336. Such a law is outside this module's family, and the reason is the
    one thing this path cannot do: guard a removable singularity. Differentiating
    ``S^n·ln(S)`` term by term gives ``(n·S^(n-1))·ln(S) + S^n·(1/S)`` — the
    honest product and chain rules, and both halves are ``0·∞`` at ``S = 0``
    where the derivative's own limit is ``0``. #310 and #317 removed exactly that
    NaN, but they did it inside the SymPy emitters
    (``_guard_exponent_log_at_zero``, reached from ``sympy_to_exprtk`` /
    ``sympy_to_c``), which this module bypasses by construction — so a
    log-bearing law reaching here was silently reintroducing the NaN that guard
    exists to remove, in the Jacobian and in the ``J·yS`` half of the analytic
    sensitivity RHS that shares the same builder.

    Deferring is the whole fix: SymPy's ``x^n/x → x^(n-1)`` rewrite and the
    zero-base guard both then apply, which is the pre-#151 behaviour for these
    laws. It costs derivation budget (#95) only where a logarithm of a state
    variable actually appears — 2.1% of corpus rate laws mention a logarithm at
    all — and nothing else changes: an expression with no such logarithm never
    reaches this test's ``True`` branch and is emitted byte-identically.

    A logarithm of a *constant* argument (``ln(KM)``, or the ``ln(base)`` that
    :func:`_diff_pow` synthesizes for a constant-base exponential ``a^x``) is not
    state-dependent, has no singularity the state can reach, and stays native.
    """
    tag = node[0]
    if tag == "call":
        if node[1] == "log" and (_var_names(node[2][0], set()) & state_names):
            return True
        return _takes_log_of_state(node[2][0], state_names)
    if tag == "neg":
        return _takes_log_of_state(node[1], state_names)
    if tag in ("+", "-", "*", "/", "^"):
        return _takes_log_of_state(node[1], state_names) or _takes_log_of_state(
            node[2], state_names
        )
    if tag == "guard":
        return any(_takes_log_of_state(part, state_names) for part in node[1:])
    return False


def _synthesizes_log_of_state(node, state_names: AbstractSet[str]) -> bool:
    """True if differentiating ``node`` would synthesize ``log`` of a state.

    GH #574. :func:`_takes_log_of_state` reads the law as written, and a power
    is written without one: ``k*A^B`` mentions no logarithm at all, so the guard
    above passes it through. The logarithm appears during differentiation.
    :func:`_diff_pow`'s constant-base branch emits ``base^exp · ln(base) ·
    d(exp)`` whenever the base does not move with the target — and "does not
    move with *this* target" is not "is a constant". Differentiating ``A^B``
    with respect to ``B`` takes that branch with ``A``, a state variable, as the
    base, and writes ``ln(A)``.

    That is the very singularity #336 defers for: at ``A = 0`` the emitted
    ``pow(A, B) * log(A)`` is ``0 · -inf``, a NaN where the derivative's limit is
    a finite ``0``, and ``A = 0`` is an ordinary initial condition rather than a
    corner. The NaN then spreads through the Jacobian and through the ``J·yS``
    half of the analytic sensitivity RHS built from it. SymPy's emitters guard
    exactly this (``_guard_exponent_log_at_zero``, #310/#317), so the law is
    deferred to them and comes back as
    ``((A == 0.0) && (B > 0.0)) ? 0.0 : pow(A, B)*log(A)``.

    The test is the shape that reaches that branch: a power with a state
    variable in the exponent AND a state variable in the base. A constant base
    (``2^n``, ``KM^h``) keeps its native ``ln(base)``, which is a number with no
    singularity the state can reach — the case the docstring above describes,
    and the one this does not touch.
    """
    tag = node[0]
    if tag == "^":
        base, exp = node[1], node[2]
        if (_var_names(base, set()) & state_names) and (_var_names(exp, set()) & state_names):
            return True
    if tag == "call":
        return _synthesizes_log_of_state(node[2][0], state_names)
    if tag == "neg":
        return _synthesizes_log_of_state(node[1], state_names)
    if tag in ("+", "-", "*", "/", "^"):
        return _synthesizes_log_of_state(node[1], state_names) or _synthesizes_log_of_state(
            node[2], state_names
        )
    if tag == "guard":
        return any(_synthesizes_log_of_state(part, state_names) for part in node[1:])
    return False


def _contains(node, target) -> bool:
    """True if ``target`` occurs anywhere in ``node``."""
    if node == target:
        return True
    tag = node[0]
    if tag == "neg":
        return _contains(node[1], target)
    if tag in ("+", "-", "*", "/", "^"):
        return _contains(node[1], target) or _contains(node[2], target)
    if tag == "call":
        return _contains(node[2][0], target)
    if tag == "guard":
        return any(_contains(part, target) for part in node[1:])
    return False


def _without_factor(node, factor):
    """``node`` with one multiplicative occurrence of ``factor`` divided out, or
    ``None`` when ``factor`` is not a factor of ``node``.

    Only the shapes a product can wear here are walked — a bare match, a unary
    minus, either operand of a ``*``, and the numerator of a ``/``. Anything
    else (a sum, a power, a call argument) is not a factor of the whole, and
    saying so is what keeps the caller's rewrite an identity.
    """
    if node == factor:
        return _ONE
    tag = node[0]
    if tag == "neg":
        inner = _without_factor(node[1], factor)
        return None if inner is None else _mk_neg(inner)
    if tag == "*":
        left = _without_factor(node[1], factor)
        if left is not None:
            return _mk_mul(left, node[2])
        right = _without_factor(node[2], factor)
        return None if right is None else _mk_mul(node[1], right)
    if tag == "/":
        numer = _without_factor(node[1], factor)
        return None if numer is None else _mk_div(numer, node[2])
    return None


def _shaved_power_factor(node, base, exponent):
    """The factor of ``node`` that is ``base`` raised to ``exponent`` short by a
    numeric constant, as ``(factor, shift)`` with ``factor == base^(exponent −
    shift)`` — or ``None`` (GH #402).

    This is what :func:`_without_factor` cannot find and what the quotient rule
    always leaves: differentiating ``S^n`` gives ``n·S^(n-1)``, so the numerator
    over a ``K^n + S^n`` is one power short of the summand rather than equal to
    it, and ``S^(n-1)`` overflows in the same band ``S^n`` does. Walks the same
    multiplicative shapes ``_without_factor`` does, for the same reason: anything
    else is not a factor of the whole.

    ``|shift| ≤ 1`` bounds what the caller may print. The rewrite spells the
    leftover as ``base^shift``, and a first power of the base is a quantity the
    solver already holds, where ``base^2`` would be a fresh way to overflow.
    """
    tag = node[0]
    if tag == "^" and node[1] == base:
        shift = _numeric_exponent_shift(node[2], exponent)
        return None if shift is None else (node, shift)
    if tag == "neg":
        return _shaved_power_factor(node[1], base, exponent)
    if tag == "*":
        return _shaved_power_factor(node[1], base, exponent) or _shaved_power_factor(
            node[2], base, exponent
        )
    if tag == "/":
        return _shaved_power_factor(node[1], base, exponent)
    return None


def _numeric_exponent_shift(found, exponent):
    """``v`` when ``found`` is the expression ``exponent − v`` for a number ``v``
    with ``0 < |v| ≤ 1``, else ``None``. A shift of zero is left to
    :func:`_without_factor`, which matches the whole factor and needs no leftover
    placed."""
    if found[0] == "-" and found[1] == exponent and _is_num(found[2]):
        v = found[2][1]
    elif found[0] == "+" and found[1] == exponent and _is_num(found[2]):
        v = -found[2][1]
    else:
        return None
    return v if 0 < abs(v) <= 1 else None


def _reciprocal_without_overflow(node):
    """``1/node`` written so that it underflows where ``node`` overflows, or
    ``None`` for a shape that has no such spelling.

    An exponential and a power are the two factors of a saturating term that can
    reach ``inf``, and both invert into their own kind: ``exp(w) → exp(−w)`` and
    ``x^n → x^(−n)``. Nothing else qualifies, and a caller that gets ``None``
    leaves its term alone."""
    if node[0] == "call" and node[1] == "exp":
        return _mk_call("exp", _mk_neg(node[2][0]))
    if node[0] == "^":
        return _mk_pow(node[1], _mk_neg(node[2]))
    return None


def _numeric_coefficient(node):
    """``(c, f)`` for a summand written ``c·f`` with ``c`` a nonzero numeric node,
    or ``(1, node)`` when it carries none (issue #549).

    A denominator summand can be spelled with a constant on it — ``1 + 5·exp(w)``
    — and that constant hides the ``exp`` from
    :func:`_reciprocal_without_overflow`, which is what the whole rewrite turns
    on. The sympy twin reaches the same shape by a different road: there sympy
    *folds* a numeric part of the exponent into a factor out front, so it arrives
    even for a law that wrote no coefficient at all.

    Only a number is peeled off. A symbolic coefficient is a value the original
    expression is perfectly happy at, zero included, and dividing through by it
    would trade a NaN at one argument for a division by zero at another.
    """
    if node[0] == "*":
        if _is_num(node[1]) and node[1][1] != 0.0:
            return node[1], node[2]
        if _is_num(node[2]) and node[2][1] != 0.0:
            return node[2], node[1]
    return _ONE, node


def rewrite_saturating_ratio(node):
    """Divide ``f·M / (a + f)`` through by ``f``, for ``f`` an ``exp(w)`` or a
    power ``x^n`` (GH #388, GH #393).

    The native mirror of ``bngsim._jacobian._rewrite_saturating_ratio``, and it
    is needed for the same reason GH #336 had to defer log-of-state laws from
    this module: the SymPy rewrite lives in ``sympy_to_c`` / ``sympy_to_exprtk``,
    which this path bypasses by construction, so a saturating term differentiated
    here kept the form that evaluates ``inf/inf`` = NaN.

    ``d/dS [v/(1 + exp(w(S)))]`` comes out of :func:`_diff` as
    ``−(v/(1 + exp w))·((exp w·w′)/(1 + exp w))`` — two separate divisions, one
    of which carries ``exp(w)`` in its numerator, and it is that one that is
    ``inf/inf`` once ``|w| > 709``. ``d/dS [v·S^n/(K^n + S^n)]`` comes out with
    ``S^n/(K^n + S^n)`` standing alone in the same way, and is ``inf/inf`` once
    ``S^n`` overflows — a Hill exponent of 10 needs only ``S > 1e31`` for that,
    and a concentration divided by a small compartment volume gets there.
    Rewriting either to ``M/(a·f⁻¹ + 1)`` is an identity wherever ``f`` is finite
    and nonzero, and leaves both factors bounded, so the product is the true
    limit instead of a NaN.

    Deferring the whole family to SymPy the way GH #336 did would also work and
    is a much bigger hammer: an exponential or a power of a state variable is
    what this module exists for, where a *logarithm* of one is 2.1% of corpus
    rate laws.

    The summand may carry a numeric coefficient — ``1 + 5·exp(w)`` — which hid
    the ``exp`` from the match until issue #549. See :func:`_numeric_coefficient`
    for what is peeled off and the loop below for what pays for it. The sympy
    twin reaches that shape far more often, because sympy folds a constant in the
    exponent into one; here it takes a law that wrote the coefficient itself.
    """
    tag = node[0]
    if tag == "neg":
        return _mk_neg(rewrite_saturating_ratio(node[1]))
    if tag == "call":
        return _mk_call(node[1], rewrite_saturating_ratio(node[2][0]))
    if tag == "guard":
        # Inside, the body reads as it did unguarded, so it is rewritten as it was.
        return ("guard", node[1], node[2], rewrite_saturating_ratio(node[3]))
    if tag not in ("+", "-", "*", "/", "^"):
        return node

    left = rewrite_saturating_ratio(node[1])
    right = rewrite_saturating_ratio(node[2])
    if tag != "/" or right[0] != "+":
        return (tag, left, right)

    for summand, rest in ((right[1], right[2]), (right[2], right[1])):
        # ``c·f`` divides through exactly as ``f`` does, against ``rest/c`` and
        # with the quotient scaled by ``1/c``, because ``rest + c·f`` is
        # ``c·(rest/c + f)`` — an identity for any nonzero ``c`` (issue #549). It
        # moves no pole: the denominator still vanishes where it did. The smart
        # constructors fold ``c = 1`` away, so a summand with no coefficient
        # emits the text it always did, character for character.
        coeff, saturating = _numeric_coefficient(summand)
        recip = _reciprocal_without_overflow(saturating)
        if recip is None:
            continue
        if _contains(rest, saturating):
            continue  # dividing through would trade one overflow for another
        rest = _mk_div(rest, coeff)
        numer = _without_factor(left, saturating)
        if numer is not None:
            return _mk_div(_mk_div(numer, coeff), _mk_add(_mk_mul(rest, recip), _ONE))
        if saturating[0] != "^":
            continue
        shaved = _shaved_power_factor(left, saturating[1], saturating[2])
        if shaved is None:
            continue
        factor, shift = shaved
        numer = _without_factor(left, factor)
        if numer is None:
            continue
        # ``M·b^(e−v)/(rest + b^e) == M/(b^v + rest·b^(v−e))`` — the same divide
        # through, with the shortfall ``v`` carried into both summands so no
        # power of the base is left standing outside the division to be ``inf``
        # beside a ``0`` (GH #402).
        base = saturating[1]
        return _mk_div(
            _mk_div(numer, coeff),
            _mk_add(
                _mk_pow(base, _num(shift)),
                _mk_mul(rest, _mk_pow(base, _mk_sub(_num(shift), saturating[2]))),
            ),
        )
    return (tag, left, right)


# ─── Emitters (through the expression tree, #2047) ───────────────────────────


def to_expr_tree(root) -> Node:
    """Iteratively convert a saturable AST ``root`` into a
    :class:`bngsim._expr_tree.Node`.

    Once in the tree, ExprTk text is printed by :func:`bngsim._expr_tree.to_exprtk`
    and C by :func:`bngsim._expr_c.to_c` (which handles integer-power
    multiplication #1802 and the Hill guard's ternary directly on the tree).
    Raises :class:`_NativeError` on a non-finite literal."""
    results: list[Node] = []
    stack: list[tuple[tuple, bool, object]] = [(root, False, None)]
    while stack:
        node, expanded, meta = stack.pop()
        if not expanded:
            tag = node[0]
            if tag == "num":
                x = float(node[1])
                if not math.isfinite(x):
                    raise _NativeError(f"non-finite literal {x!r}")
                s = repr(x)
                results.append(Neg(Num(s[1:])) if s.startswith("-") else Num(s))
            elif tag == "var":
                results.append(Sym(node[1]))
            elif tag == "time":
                results.append(Time())
            elif tag == "neg":
                stack.append((node, True, "neg"))
                stack.append((node[1], False, None))
            elif tag in ("+", "-", "*", "/"):
                stack.append((node, True, tag))
                stack.append((node[2], False, None))
                stack.append((node[1], False, None))
            elif tag == "^":
                b, e = node[1], node[2]
                if _is_num(e):
                    if e[1] == -1.0:
                        stack.append((node, True, "recip"))
                        stack.append((b, False, None))
                        continue
                    if e[1] == 0.5:
                        stack.append((node, True, "sqrt"))
                        stack.append((b, False, None))
                        continue
                    if e[1] == -0.5:
                        stack.append((node, True, "rsqrt"))
                        stack.append((b, False, None))
                        continue
                stack.append((node, True, "^"))
                stack.append((e, False, None))
                stack.append((b, False, None))
            elif tag == "call":
                stack.append((node, True, ("call", node[1])))
                stack.append((node[2][0], False, None))
            elif tag == "guard":
                stack.append((node, True, "guard"))
                stack.append((node[3], False, None))
                stack.append((node[2], False, None))
                stack.append((node[1], False, None))
            else:
                raise _NativeError(f"cannot convert {tag!r}")
            continue

        if meta == "neg":
            results.append(Neg(results.pop()))
        elif isinstance(meta, str) and meta in ("+", "-", "*", "/", "^"):
            right = results.pop()
            results.append(Arith(meta, results.pop(), right))
        elif meta == "recip":
            results.append(Arith("/", Num("1.0"), results.pop()))
        elif meta == "sqrt":
            results.append(Func("sqrt", (results.pop(),)))
        elif meta == "rsqrt":
            results.append(Arith("/", Num("1.0"), Func("sqrt", (results.pop(),))))
        elif isinstance(meta, tuple) and meta[0] == "call":
            results.append(Func(meta[1], (results.pop(),)))
        elif meta == "guard":
            a_t = results.pop()
            h_t = results.pop()
            s_t = results.pop()
            cond = Logic(
                "or",
                Logic("or", Compare(">", s_t, Num("0")), Compare("<=", h_t, Num("0"))),
                Compare(">=", h_t, Num("1")),
            )
            results.append(If(cond, a_t, Num("0")))
        else:
            raise _NativeError(f"cannot convert {meta!r}")
    return results[0]


class _CallableRefs(Mapping[str, str]):
    __slots__ = ("_resolve",)

    def __init__(self, resolve: Callable[[str], str | None]) -> None:
        self._resolve = resolve

    def get(self, key: str, default=None):
        val = self._resolve(key)
        return default if val is None else val

    def __getitem__(self, key: str) -> str:
        val = self._resolve(key)
        if val is None:
            raise KeyError(key)
        return val

    def __iter__(self):  # pragma: no cover
        return iter(())

    def __len__(self) -> int:  # pragma: no cover
        return 0


def emit_exprtk(node) -> str | None:
    """Emit ``node`` as an ExprTk string through :func:`to_expr_tree` and
    :func:`bngsim._expr_tree.to_exprtk`, or ``None`` if a non-finite literal
    slipped through (a degenerate derivative → defer to FD).

    The overflow rewrite is applied here rather than in ``_diff`` so that both
    emitters print the same arithmetic, mirroring where the SymPy path applies
    its own (GH #388, GH #393)."""
    try:
        return _tree_to_exprtk(to_expr_tree(rewrite_saturating_ratio(node)))
    except (_NativeError, RecursionError):
        return None


def emit_c(node, resolve_symbol) -> str | None:
    """Emit ``node`` as C (``math.h``) source through :func:`to_expr_tree` and
    :func:`bngsim._expr_c.to_c`, or ``None`` on an unresolvable symbol /
    non-finite literal."""
    try:
        tree = to_expr_tree(rewrite_saturating_ratio(node))
        return to_c(
            tree,
            _CallableRefs(resolve_symbol),
            time_ref=resolve_symbol(_TIME_SYM),
            bare_time_is_clock=False,
        )
    except (_NativeError, NoCForm, RecursionError):
        return None


# ─── Public differentiation API (mirrors bngsim._jacobian signatures) ──────────


def differentiate_rate_law_native(
    rate_expr: str,
    func_map: dict[str, str],
    observable_names: AbstractSet[str],
    constant_names: set[str],
):
    """Native counterpart of ``bngsim._jacobian.differentiate_rate_law``.

    Differentiate ``rate_expr`` w.r.t. each observable it depends on, in closed
    form and with no SymPy. Returns ``{observable_name: ast_node}`` for every
    non-zero partial (``{}`` for a constant-rate law — a *success*, zero column),
    or ``None`` when the expression is outside the recognized saturable family
    (then the caller falls back to the SymPy path)."""
    inlined = _inline_functions(rate_expr, func_map)
    if inlined is None:
        return None
    try:
        node = _parse(inlined, symbols=_EitherSymbols(observable_names, constant_names))
    except (_NativeError, RecursionError):
        return None

    try:
        names: set[str] = _var_names(node, set())
    except RecursionError:
        return None
    # Keyword-named identifiers (``lambda`` etc.) are aliased only by the SymPy
    # parser; defer them so the C resolver's aliased keying still matches.
    if any(name in _PY_KEYWORD_PARAM_NAMES for name in names):
        return None
    # Per-name membership instead of ``observable_names | constant_names``: on a
    # large model that union is ~10^5 elements and was rebuilt per reaction. An
    # unknown / un-inlined / possibly-state symbol surviving here means the closed
    # form cannot be guaranteed, so defer.
    for nm in names:
        if nm not in observable_names and nm not in constant_names:
            return None

    state_names = names & observable_names
    try:
        # GH #336: a logarithm of a state variable carries a removable singularity
        # that only the SymPy emitters' guard takes out. See _takes_log_of_state.
        if _takes_log_of_state(node, state_names):
            return None
        # GH #574: the same singularity, in a law that does not mention a logarithm
        # — differentiating a state-in-both power synthesizes one. See
        # _synthesizes_log_of_state.
        if _synthesizes_log_of_state(node, state_names):
            return None

        # Differentiate only the observables that actually appear (scanning all of
        # ``observable_names`` was O(n_obs) per reaction). Sorted so the emitted
        # ExprTk/C derivative ordering is deterministic regardless of set hash-seed
        # (codegen output is cached and byte-determinism-checked); ordering never
        # affects the numerical result.
        result: dict = {}
        for obs in sorted(state_names):
            deriv = _diff(node, obs)
            if _is_zero(deriv):
                continue
            result[obs] = deriv
    except (_NativeError, RecursionError):
        # A construct the closed-form differentiator declines (e.g. a general
        # power with the state in both base and exponent) or a deeply nested
        # tree → defer to SymPy.
        return None
    return result


def build_per_species_native(
    rate_expr: str,
    func_map: dict[str, str],
    obs_groups: dict[str, list],
    species_amount: dict[int, tuple],
    constant_names: set[str],
    species_volume_sym: dict[int, str] | None = None,
):
    """Native counterpart of ``bngsim._jacobian.build_per_species_sympy``.

    Chain-rule ``∂rate/∂obs_k`` through each observable's species group into one
    per-species AST derivative:

        ∂rate/∂x_j = Σ_k (∂rate/∂obs_k) · factor_{k→j} · (V_j if amount-valued)

    Returns ``[(species_idx0, ast_node)]`` or ``None``. ``[]`` is a *success*
    (constant-rate ⇒ zero column), distinct from ``None`` (not in the family).

    ``species_volume_sym`` (issue #170 stage 2) carries V_j as a ``('var', name)``
    node instead of folding it into the coefficient, for the species whose
    compartment size is writable — see the twin's docstring for why a fold there is
    a wrong sensitivity rather than a slow one. The node is built as
    ``(factor · V_j) · dexpr``, keeping the association the fold had."""
    import math

    # ``obs_groups.keys()`` is set-like (supports ``in`` and ``&``); passing it
    # avoids materializing a fresh ~n_obs set on every reaction.
    dd = differentiate_rate_law_native(rate_expr, func_map, obs_groups.keys(), constant_names)
    if dd is None:
        return None

    vol_sym = species_volume_sym or {}
    per_species: dict = {}
    for obs_name, dexpr in dd.items():
        for sp_idx, factor in obs_groups[obs_name]:
            amount_valued, vol = species_amount.get(sp_idx, (False, 1.0))
            vname = vol_sym.get(sp_idx) if amount_valued else None
            if vname:
                if float(factor) == 0.0:
                    continue
                term = _mk_mul(_mk_mul(_num(float(factor)), ("var", vname)), dexpr)
                per_species[sp_idx] = _mk_add(per_species.get(sp_idx, _ZERO), term)
                continue
            coeff = float(factor) * (float(vol) if amount_valued else 1.0)
            if not math.isfinite(coeff):
                return None  # degenerate chain-rule factor → defer whole model to FD
            if coeff == 0.0:
                continue
            term = _mk_mul(_num(coeff), dexpr)
            per_species[sp_idx] = _mk_add(per_species.get(sp_idx, _ZERO), term)

    out = []
    for sp_idx in sorted(per_species):  # deterministic species order for codegen
        expr = per_species[sp_idx]
        if _is_zero(expr):
            continue
        out.append((sp_idx, expr))
    return out
