"""The expression tree printed as C (issue #1919, phase 2.2 of #1781).

The generated right-hand side reads every rate law through this printer: the
text is read once into the tree (:func:`bngsim._expr_tree.parse`, given the
model's scalars), and :func:`to_c` prints the tree. It replaces a string
translator that rewrote the text in a dozen passes (implicit products,
ExprTk's operator spellings, ``%``, ``if()``, the engine's functions, integer
literals, names, ``^``, comparisons read as numbers), each with its own reading
of ExprTk's grammar.

**What the C computes is what ExprTk computes, operation for operation,** but
where ExprTk rewrites the arithmetic itself when it parses: it folds a literal
zero operand away (``0*x`` is 0 whatever ``x`` is), where the C computes it
(#1514); and it regroups, ``(a/b)/c`` as ``a/(b*c)`` and about a hundred rules
more (#2169). The C computes the text as written there, as the C before this
printer did. One rewrite the C does follow: ExprTk raises to a constant integer
power by repeated multiplication, and so does the C (#1802).
The tree is ExprTk's reading of the text, and the C is written so that a C
compiler reads the same tree:

* brackets go where C's levels need them. C's arithmetic levels are ExprTk's,
  and a comparison or a logical operator under another is always bracketed,
  since C puts ``==`` and ``!=`` below the other four comparisons where ExprTk
  has one level for all six (#734);
* a power is ``pow()``, but where ExprTk multiplies: an exponent that folds
  to an integer of at most 60 either way, over a base that is not a constant,
  is ``bngsim_ipow()``, which multiplies in ExprTk's ``fast_exp`` order, and
  ``1.0 / bngsim_ipow()`` for a negative one, and ``x^0`` is ``1.0``. Which
  exponents fold, and to what, :func:`folded_value` says, as ExprTk folds them
  when it parses (#1802). ``%`` is ``fmod()`` (ExprTk's ``e_mod`` is
  ``std::fmod``), and a conditional is C's ``?:``, a chain of them in one
  bracket however long the chain (#1814);
* every literal is a double: an integer literal gets ``.0``, since C divides
  two integer literals as integers and ExprTk never does;
* a comparison's result, and ``&&``'s and ``||``'s, is an int in C and a double
  in ExprTk. Where arithmetic reads one, it is written ``((...) ? 1.0 : 0.0)``,
  or ``(A>t)/(B>t)`` would divide as ints and ``-(A>t)`` would lose the sign of
  a zero (#1495). A truth value read as one (a condition, an operand of a
  comparison or a logical operator) or passed to a function, which takes a
  double, needs no such form;
* each of the engine's functions is written as the engine computes it, from
  ExprTk's ``*_impl`` or bngsim's ``src/expression.cpp``, and the generated
  source's prelude defines the ones C has no function for, or has with other
  arithmetic (``bngsim_max``, ``bngsim_abs``, ``bngsim_mratio``...).

The generated C builds with ``-ffp-contract=off``, as the engine does, so the
compiled and interpreted right-hand sides agree to the bit, but for the
rewrites above.

**Names.** What a name is, the model decides: :func:`to_c` is given the C
reference of every name the C may read (``p[3]``, ``obs[1]``, ``func[0]``, a
table's ``data->tfun_eval(...)``), and a bare ``time`` that the model does not
declare is the clock, as in the engine. A name the map does not hold, a call
with arguments to a function the model defines, an inline table function and a
delay have no C here: :class:`NoCForm` names each, and the caller declines the
model to the interpreted engine. So do ``xor``, ``nand``, ``nor``, ``xnor``,
``true`` and ``false``, which the string translator before this printer had no
C for either: this printer compiles the models it compiled.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

from ._expr_tree import (
    CONSTANTS,
    AlgebraicEquation,
    Arith,
    Call,
    Compare,
    Const,
    Delay,
    ExpressionSyntaxError,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
    fold,
    parse,
)

__all__ = [
    "C_FUNCTIONS",
    "NoCForm",
    "folded_text_value",
    "folded_value",
    "int_power",
    "int_power_c",
    "ipow",
    "to_c",
]


class NoCForm(ValueError):
    """A part of a tree this printer has no C for. ``what`` names it, as a
    message puts it after "no C for", and ``why`` says why."""

    def __init__(self, what: str, why: str) -> None:
        self.what = what
        self.why = why
        super().__init__(f"no C for {what}: {why}")


# ─── The engine's functions ───────────────────────────────────────────────────

# ExprTk's constants, as exprtk.hpp spells them (numeric::constant), so the C
# compiler rounds the same decimal to the same double the C++ one did.
_LOG2 = "0.69314718055994530941723212145817656807550013436026"
_SQRT2 = "1.41421356237309504880168872420969807856967187537695"
_PI_180 = "0.01745329251994329576923690768488612713442871888542"
_180_PI = "57.29577951308232087679815481410517033240547246656443"

# The <math.h> functions whose ExprTk function of the same name is the same
# call (``std::fn`` in exprtk.hpp, or the adapter in src/expression.cpp for
# round and tgamma).
_SAME_CALL = frozenset(
    {
        "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "ceil", "cos",
        "cosh", "erf", "erfc", "exp", "expm1", "floor", "log", "log10", "log1p",
        "pow", "round", "sin", "sinh", "sqrt", "tan", "tanh", "tgamma", "trunc",
    }
)  # fmt: skip

# Functions C has under another name, or the prelude defines: the engine's
# max/min are std::max/std::min, not fmax/fmin, which disagree with it on a NaN
# argument (#660); ExprTk's abs, frac, root, sinc... are transcribed from its
# *_impl (#1212; abs since #1919, as fabs(-0.0) is +0.0 where ExprTk's abs keeps
# the sign); mratio is expr_compat::mratio (#451).
_RENAMED = {
    "ln": "log",
    "abs": "bngsim_abs",
    "max": "bngsim_max",
    "min": "bngsim_min",
    "mratio": "bngsim_mratio",
    "frac": "bngsim_frac",
    "inrange": "bngsim_inrange",
    "iclamp": "bngsim_iclamp",
    "roundn": "bngsim_roundn",
    "root": "bngsim_root",
    "sinc": "bngsim_sinc",
    "equal": "bngsim_equal",
    "not_equal": "bngsim_not_equal",
    "hypot": "bngsim_hypot",
}

# Functions written as one C expression, each argument read once: ``{0}`` and
# ``{1}`` are the arguments, read as numbers.
_ONE_LINE = {
    "logn": "(log({0}) / log({1}))",
    "log2": f"(log({{0}}) / {_LOG2})",
    "cot": "(1.0 / tan({0}))",
    "sec": "(1.0 / cos({0}))",
    "csc": "(1.0 / sin({0}))",
    "ncdf": f"(0.5 * erfc(-(({{0}}) / {_SQRT2})))",
    "deg2rad": f"(({{0}}) * {_PI_180})",
    "rad2deg": f"(({{0}}) * {_180_PI})",
    "deg2grad": "(({0}) * (10.0 / 9.0))",
    "grad2deg": "(({0}) * (9.0 / 10.0))",
    # expr_compat::rint: BNG's floor(x + 0.5), not C's rint or round, which
    # round a half otherwise (#771).
    "rint": "floor(({0}) + 0.5)",
    # ExprTk's e_mod is std::fmod: truncated, the sign following the first
    # argument.
    "mod": "fmod(({0}), ({1}))",
}

# Functions written as C that only tests its arguments, so a truth value
# passes as it is: not (ExprTk's notl_impl, 0 for a nonzero argument, a NaN
# included, #1506), sign (SignFunction and ExprTk's sgn_impl), and mand and
# mor (vararg_mand_op and vararg_mor_op, tested in order as && and || test).
_TESTS = frozenset(("not", "sign", "sgn", "mand", "mor"))

#: Every built-in function :func:`to_c` writes, by its ExprTk name.
C_FUNCTIONS = frozenset(
    _SAME_CALL | _RENAMED.keys() | _ONE_LINE.keys() | _TESTS | {"clamp", "avg", "sum", "mul"}
)


def _function(name: str, args: list[str], nodes: tuple[Node, ...]) -> str:
    """The C for the built-in function ``name`` of the printed ``args``."""
    if name in ("max", "min"):
        return _min_max(_RENAMED[name], args, nodes)
    if name in _SAME_CALL or name in _RENAMED:
        return _RENAMED.get(name, name) + "(" + ", ".join(args) + ")"
    if name in _TESTS:
        if name == "not":
            return f"((({args[0]}) != 0.0) ? 0.0 : 1.0)"
        if name in ("sign", "sgn"):
            x = args[0]
            return f"((({x}) > 0.0) ? 1.0 : ((({x}) < 0.0) ? -1.0 : 0.0))"
        joined = (" && " if name == "mand" else " || ").join(f"(({a}) != 0.0)" for a in args)
        return f"(({joined}) ? 1.0 : 0.0)"
    # Everything below reads its arguments as numbers.
    args = [_number(n, a) for n, a in zip(nodes, args, strict=True)]
    if name in _ONE_LINE:
        return _ONE_LINE[name].format(*args)
    if name == "clamp":
        # ExprTk's e_clamp tests x < lo, then x > hi, so with the bounds
        # crossed a low x gives lo and a high one hi, which no fmin/fmax pair
        # reproduces.
        lo, x, hi = args
        return f"((({x}) < ({lo})) ? ({lo}) : ((({x}) > ({hi})) ? ({hi}) : ({x})))"
    if name in ("avg", "sum", "mul"):
        # Left to right, as ExprTk's vararg ops go, and avg divides once at
        # the end.
        joined = (" * " if name == "mul" else " + ").join(f"({a})" for a in args)
        return f"(({joined}) / {len(args)}.0)" if name == "avg" else f"({joined})"
    raise NoCForm(f"{name!r}", "it is a function of the engine's that codegen has no C for")


def _min_max(c_name: str, args: list[str], nodes: tuple[Node, ...]) -> str:
    """ExprTk's variadic max or min as nested binary calls, grouped as
    vararg_max_op and vararg_min_op group them: one argument is itself, two
    are one call, four and five are paired (``process_4``, ``process_5``), and
    three, and six or more, are a left fold. The grouping shows only where an
    argument is NaN, since std::max keeps its first argument unless the second
    compares greater (#1507)."""
    n = len(args)
    if n == 1:
        # Itself, and a double: no call converts it.
        return "(" + _number(nodes[0], args[0]) + ")"
    if n in (4, 5):
        paired = f"{c_name}({c_name}({args[0]}, {args[1]}), {c_name}({args[2]}, {args[3]}))"
        return paired if n == 4 else f"{c_name}({paired}, {args[4]})"
    folded = args[0]
    for a in args[1:]:
        folded = f"{c_name}({folded}, {a})"
    return folded


# ─── Integer powers (#1802) ───────────────────────────────────────────────────

# ExprTk raises to a power by repeated multiplication where the exponent is a
# constant integer of at most 60 either way and the base is not a constant
# (exprtk.hpp's cardinal_pow_optimisable and is_constpow_operation, and
# synthesize_voc_expression for a variable base): x^n is fast_exp<n>(x), x^-n is
# 1/fast_exp<n>(x), and x^0 is the literal 1. ``^`` and ``pow(x, n)`` alike,
# since both are its e_pow. A constant base is folded with std::pow when ExprTk
# parses, and any other exponent is std::pow too.
_INT_POWER_MAX = 60


def int_power(exponent: float) -> int | None:
    """The integer ExprTk raises a base that is not a constant to by repeated
    multiplication, where the exponent folds to ``exponent``, or None where it
    calls std::pow: an integer of at most 60 either way. -0.0 is 0."""
    if not math.isfinite(exponent) or math.fmod(exponent, 1.0) != 0.0:
        return None
    if abs(exponent) > _INT_POWER_MAX:
        return None
    return int(exponent)


def ipow(v: float, n: int) -> float:
    """``bngsim_ipow(v, n)``, in Python: ExprTk's fast_exp<n>(v) for n of 1 to
    60, the same multiplications in the same order. For a test that reads the
    C a printer emits as Python."""
    if n == 1:
        return v
    if n == 2:
        return v * v
    if n == 3:
        return v * v * v
    if n in (4, 5, 8, 9):
        v2 = v * v
        vk = v2 * v2
        if n in (8, 9):
            vk = vk * vk
        return vk * v if n in (5, 9) else vk
    if n in (6, 7):
        vk = v * v * v
        return (vk * vk) * v if n == 7 else vk * vk
    if n == 10:
        v2 = v * v
        vk = (v2 * v2) * v
        return vk * vk
    out = 1.0
    while n:
        if n % 2 == 1:
            out *= v
            n -= 1
        v *= v
        n //= 2
    return out


def int_power_c(base: str, n: int) -> str:
    """The C for ``base`` raised to ``n``, an :func:`int_power`, as ExprTk
    computes it: ``bngsim_ipow`` (the generated source's prelude) multiplies in
    fast_exp's order, ``1.0 / bngsim_ipow`` is ipowinv's, and 0 is ExprTk's
    literal 1, whatever the base."""
    if n == 0:
        return "1.0"
    if n > 0:
        return f"bngsim_ipow({base}, {n})"
    return f"(1.0 / bngsim_ipow({base}, {-n}))"


# ─── The values ExprTk folds ──────────────────────────────────────────────────

# Which power the C writes turns on the value ExprTk folds the exponent to when
# it parses. A node of constants folds to a literal, as ExprTk's
# synthesize_expression, conditional and vararg_function fold one, but for a
# call to a function the engine registers itself (src/expression.cpp: an
# exprtk::ifunction, which has side effects unless it says otherwise, so ExprTk
# never folds it). Two of its other folds are kept here, as they reach an
# exponent: x^0 is 1 whatever x is, and a short-circuit & with a constant 0
# operand is 0, | with a constant non-zero one 1 (synthesize_shortcircuit_
# expression). So are its folds of a constant zero times or over a name, a call
# and the other nodes _zero_folds_over names (#1514): 0*y+1.1 is the constant
# 1.1 to ExprTk, raised with std::pow, and x^(0*y+3) is x^3. The C still
# computes the zero as written (#1514); only the power follows ExprTk. Past
# those ExprTk's forms of three and four operands decide, and an exponent or a
# base that only one of them would fold stays as it was.
_ENGINE_FUNCTIONS = frozenset(("ln", "rint", "round", "sign", "tgamma", "mratio"))


def _ieee_div(a: float, b: float) -> float:
    if b == 0.0:
        if a != a or a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _libm(
    fn: Callable[..., float], *, pole: float | None = None, odd: bool = False
) -> Callable[..., float]:
    """``fn`` from Python's math (which calls the C library's), with C's answer
    where Python raises: -inf at a logarithm's ``pole``, NaN for a domain
    error, and an infinity for an overflow, with the argument's sign if ``fn``
    is ``odd``."""

    def f(*args: float) -> float:
        if pole is not None and args[0] == pole:
            return -math.inf
        try:
            return float(fn(*args))
        except ValueError:
            return math.nan
        except OverflowError:
            return math.copysign(math.inf, args[0]) if odd else math.inf

    return f


def _atanh(v: float) -> float:
    return math.copysign(math.inf, v) if abs(v) == 1.0 else _libm(math.atanh)(v)


_log = _libm(math.log, pole=0.0)


def _whole(fn: Callable[[float], float]) -> Callable[[float], float]:
    """floor, ceil or trunc as C's: an infinity or a NaN left as it is, and a
    zero with the argument's sign (Python's give an int)."""

    def f(v: float) -> float:
        if not math.isfinite(v):
            return v
        r = float(fn(v))
        return math.copysign(r, v) if r == 0.0 else r

    return f


def _c_pow(a: float, b: float) -> float:
    odd = math.isfinite(b) and math.fmod(b, 2.0) in (1.0, -1.0)
    if a == 0.0 and b < 0.0:
        # C's pole: +-inf, which Python's pow refuses.
        return math.copysign(math.inf, a) if odd else math.inf
    try:
        return math.pow(a, b)
    except ValueError:
        return math.nan
    except OverflowError:
        # An infinity, negative for a negative base to an odd power:
        # (-1e200)^3 is -inf, as C's pow and ExprTk's fold have it.
        return -math.inf if a < 0.0 and odd else math.inf


def _roundn(v: float, n: float) -> float | None:
    if not math.isfinite(n) or not -(2.0**31) <= math.floor(n) < 2.0**31:
        # (int)floor(n) is undefined in C, and machines differ: 0 digits on
        # x86-64, 16 on arm64 for a large n. No value is claimed.
        return None
    p = 10.0 ** max(0, min(16, int(math.floor(n))))
    if v < 0.0:
        return _whole(math.ceil)((v * p) - 0.5) / p
    return _whole(math.floor)((v * p) + 0.5) / p


def _root(v: float, n: float) -> float:
    if v < 0.0:
        # fmod of an infinite n is NaN, as C's is: root(-8, 1/0) is -1.
        odd = n == _whole(math.trunc)(n) and _libm(math.fmod)(n, 2.0) != 0.0
        return -_c_pow(-v, _ieee_div(1.0, n)) if odd else math.nan
    return _c_pow(v, _ieee_div(1.0, n))


def _fmax(a: float, b: float) -> float:
    return b if a < b else a  # std::max: a unless b compares greater


def _fmin(a: float, b: float) -> float:
    return b if b < a else a


def _min_max_value(pair: Callable[[float, float], float], args: list[float]) -> float:
    """vararg_max_op or vararg_min_op, grouped as :func:`_min_max` writes it."""
    n = len(args)
    if n in (4, 5):
        v = pair(pair(args[0], args[1]), pair(args[2], args[3]))
        return v if n == 4 else pair(v, args[4])
    v = args[0]
    for a in args[1:]:
        v = pair(v, a)
    return v


def _equal(a: float, b: float, equal: bool) -> float:
    """bngsim_equal (``equal``) or bngsim_not_equal: each tests its own way, so
    a NaN makes both 0."""
    scale = _fmax(1.0, _fmax(abs(a), abs(b)))
    if equal:
        return 1.0 if abs(a - b) <= (scale * 1e-10) else 0.0
    return 1.0 if abs(a - b) > (scale * 1e-10) else 0.0


def _true(v: float) -> bool:
    return v != 0.0  # a NaN is true, as ExprTk's is_true has it


def _sum(args: list[float]) -> float:
    total = args[0]
    for a in args[1:]:
        total += a
    return total


def _product(args: list[float]) -> float:
    total = args[0]
    for a in args[1:]:
        total *= a
    return total


# Each ExprTk function's value, as the C this printer writes for it computes it
# (and so ExprTk, which the tests hold that C to).
_FOLD: dict[str, Callable[[list[float]], float | None]] = {
    **{
        name: (lambda fn: lambda a: fn(*a))(_libm(getattr(math, name)))
        for name in (
            "acos", "acosh", "asin", "asinh", "atan", "atan2", "cos", "cosh", "erf",
            "erfc", "exp", "expm1", "sin", "sqrt", "tan", "tanh",
        )
    },
    "atanh": lambda a: _atanh(a[0]),
    "sinh": lambda a: _libm(math.sinh, odd=True)(a[0]),
    "log": lambda a: _log(a[0]),
    "log10": lambda a: _libm(math.log10, pole=0.0)(a[0]),
    "log1p": lambda a: _libm(math.log1p, pole=-1.0)(a[0]),
    "ceil": lambda a: _whole(math.ceil)(a[0]),
    "floor": lambda a: _whole(math.floor)(a[0]),
    "trunc": lambda a: _whole(math.trunc)(a[0]),
    "pow": lambda a: _c_pow(a[0], a[1]),
    "abs": lambda a: -a[0] if a[0] < 0.0 else a[0],
    "max": lambda a: _min_max_value(_fmax, a),
    "min": lambda a: _min_max_value(_fmin, a),
    "frac": lambda a: a[0] - _whole(math.trunc)(a[0]),
    "inrange": lambda a: 0.0 if a[1] < a[0] or a[1] > a[2] else 1.0,
    "iclamp": lambda a: (
        a[1] if a[1] <= a[0] or a[1] >= a[2] else (a[0] if 2.0 * a[1] <= a[2] + a[0] else a[2])
    ),
    "roundn": lambda a: _roundn(a[0], a[1]),
    "root": lambda a: _root(a[0], a[1]),
    "sinc": lambda a: (
        _ieee_div(_libm(math.sin)(a[0]), a[0]) if abs(a[0]) >= 2.220446049250313e-16 else 1.0
    ),
    "equal": lambda a: _equal(a[0], a[1], True),
    "not_equal": lambda a: _equal(a[0], a[1], False),
    "hypot": lambda a: _libm(math.sqrt)((a[0] * a[0]) + (a[1] * a[1])),
    "logn": lambda a: _ieee_div(_log(a[0]), _log(a[1])),
    "log2": lambda a: _log(a[0]) / float(_LOG2),
    "cot": lambda a: _ieee_div(1.0, _libm(math.tan)(a[0])),
    "sec": lambda a: _ieee_div(1.0, _libm(math.cos)(a[0])),
    "csc": lambda a: _ieee_div(1.0, _libm(math.sin)(a[0])),
    "ncdf": lambda a: 0.5 * _libm(math.erfc)(-(a[0] / float(_SQRT2))),
    "deg2rad": lambda a: a[0] * float(_PI_180),
    "rad2deg": lambda a: a[0] * float(_180_PI),
    "deg2grad": lambda a: a[0] * (10.0 / 9.0),
    "grad2deg": lambda a: a[0] * (9.0 / 10.0),
    "mod": lambda a: _libm(math.fmod)(a[0], a[1]),
    "not": lambda a: 0.0 if _true(a[0]) else 1.0,
    "sgn": lambda a: 1.0 if a[0] > 0.0 else (-1.0 if a[0] < 0.0 else 0.0),
    "mand": lambda a: 1.0 if all(_true(v) for v in a) else 0.0,
    "mor": lambda a: 1.0 if any(_true(v) for v in a) else 0.0,
    "clamp": lambda a: a[0] if a[1] < a[0] else (a[2] if a[1] > a[2] else a[1]),
    "avg": lambda a: _sum(a) / float(len(a)),
    "sum": _sum,
    "mul": _product,
}  # fmt: skip

_ARITH_FOLD: dict[str, Callable[[float, float], float]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _ieee_div,
    "%": lambda a, b: _libm(math.fmod)(a, b),
    "^": _c_pow,
}

_COMPARE_FOLD: dict[str, Callable[[float, float], bool]] = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}

_LOGIC_FOLD: dict[str, Callable[[bool, bool], bool]] = {
    "and": lambda a, b: a and b,
    "&": lambda a, b: a and b,
    "or": lambda a, b: a or b,
    "|": lambda a, b: a or b,
    "nand": lambda a, b: not (a and b),
    "nor": lambda a, b: not (a or b),
    "xor": lambda a, b: a != b,
    "xnor": lambda a, b: a == b,
}


def _power_folds(base: float | None, exponent: float | None) -> float | None:
    if exponent is None:
        return None
    if base is None:
        # x^0 is ExprTk's literal 1; x^n for any other n is not a constant.
        return 1.0 if int_power(exponent) == 0 else None
    return _c_pow(base, exponent)


def _zero_folds_over(x: Node) -> bool:
    """Whether ExprTk folds a constant zero times ``x``, ``x`` times it, zero
    over ``x`` or ``x`` over it, where ``x`` is not a constant: where it reads
    ``x`` as a variable or as a node of its own, a call, the clock, a negation,
    a conditional, or a power it multiplies out (synthesize_cov_expression,
    synthesize_cob_expression and their twins). Not where ``x`` is one of its
    nodes of a name and a name or a constant, ``y+1`` or ``y<z`` or ``y^2``
    (which is ``y*y``): those it takes into a form of three operands first, and
    computes the zero. Past those, ExprTk's forms of three and four operands
    decide (``0*(y+1+z)`` folds, ``0*(y*2*3)`` does not), and this claims no
    fold."""
    x = _as_exprtk_keeps(x)
    if isinstance(x, (Sym, Time, Call, Neg, If)):
        return True
    if isinstance(x, Func) and x.name not in ("pow", "mod"):
        return True
    if isinstance(x, Arith) and x.op == "^":
        base, exponent = x.left, x.right
    elif isinstance(x, Func) and x.name == "pow":
        base, exponent = x.args
    else:
        return _bare_name(x)
    value = folded_value(exponent)
    n = None if value is None else int_power(value)
    if n is None:
        return False  # std::pow over a name, or a node ExprTk keeps whole
    if isinstance(base, Sym):
        return n != 2  # y^1 is y, y^2 is y*y, y^n else multiplies
    return folded_value(base) is None


# The functions of any number of arguments that ExprTk reduces to their one
# argument when they have one (vararg_function's single-branch case).
_ONE_ARGUMENT_IS_THE_ARGUMENT = frozenset(("avg", "max", "min", "mul", "sum"))


def _as_exprtk_keeps(x: Node) -> Node:
    """The node ExprTk keeps for ``x``, which is not a constant: the branch an
    ``if`` with a constant condition takes, the argument of ``max(x)`` and its
    kin, ``x`` for ``-(-x)``."""
    while True:
        if isinstance(x, If):
            cond = folded_value(x.cond)
            if cond is None:
                return x
            x = x.then if _true(cond) else x.otherwise
        elif isinstance(x, Neg) and isinstance(x.operand, Neg):
            x = x.operand.operand
        elif isinstance(x, Func) and x.name in _ONE_ARGUMENT_IS_THE_ARGUMENT and len(x.args) == 1:
            x = x.args[0]
        else:
            return x


def _bare_name(x: Node) -> bool:
    """Whether ExprTk leaves ``x`` as the name alone: ``y+0``, ``0+y``,
    ``1*y``, ``y*1`` and ``y/1`` (synthesize_voc_expression and
    synthesize_cov_expression)."""
    if not isinstance(x, Arith) or x.op not in ("+", "*", "/"):
        return False
    unit = 0.0 if x.op == "+" else 1.0
    if isinstance(x.left, Sym) and folded_value(x.right) == unit:
        return True
    return x.op != "/" and isinstance(x.right, Sym) and folded_value(x.left) == unit


def _zero_fold(n: Arith, left: float | None, right: float | None) -> float | None:
    """What ExprTk folds ``n``, a product or a quotient with a constant zero on
    one side and no constant on the other, to when it parses it (#1514): 0 for
    ``0*x``, ``x*0`` and ``0/x``, NaN for ``x/0``, or None where it computes
    it (:func:`_zero_folds_over`)."""
    if n.op not in ("*", "/"):
        return None
    if left == 0.0 and right is None and _zero_folds_over(n.right):
        return 0.0
    if right == 0.0 and left is None and _zero_folds_over(n.left):
        return 0.0 if n.op == "*" else math.nan
    return None


def _folds_to(n: Node, values: list[float | None]) -> float | None:
    """The double ExprTk folds ``n`` to when it parses it, given what each of
    its children folds to (None for a child that is not a constant), or None
    where ``n`` is not a constant."""
    if isinstance(n, (Num, Const)):
        return n.value
    if isinstance(n, Neg):
        return None if values[0] is None else -values[0]
    if isinstance(n, Arith):
        left, right = values
        if n.op == "^":
            return _power_folds(left, right)
        if left is None or right is None:
            return _zero_fold(n, left, right)
        return _ARITH_FOLD[n.op](left, right)
    if isinstance(n, Compare):
        left, right = values
        if left is None or right is None:
            return None
        return 1.0 if _COMPARE_FOLD[n.op](left, right) else 0.0
    if isinstance(n, Logic):
        left, right = values
        if n.op in ("&", "|"):
            # A constant operand that decides a short-circuit decides it,
            # whatever the other is.
            decides = (lambda v: not _true(v)) if n.op == "&" else _true
            if any(v is not None and decides(v) for v in values):
                return 0.0 if n.op == "&" else 1.0
        if left is None or right is None:
            return None
        return 1.0 if _LOGIC_FOLD[n.op](_true(left), _true(right)) else 0.0
    if isinstance(n, If):
        cond, then, otherwise = values
        if cond is None:
            return None
        return then if _true(cond) else otherwise
    if isinstance(n, Func):
        if n.name == "pow":
            return _power_folds(values[0], values[1])
        if n.name in _ENGINE_FUNCTIONS or any(v is None for v in values):
            return None
        return _FOLD[n.name](values)  # type: ignore[arg-type]
    return None  # a name, the clock, a call, a table function, a delay


def folded_value(node: Node) -> float | None:
    """The double ExprTk folds ``node`` to when it parses it, or None where it
    is not a constant to ExprTk (it reads a name, the clock or a call, or a
    function the engine registers)."""
    return fold(node, _folds_to)  # type: ignore[return-value]


def folded_text_value(text: str) -> float | None:
    """:func:`folded_value` of ExprTk text: what a derivative printer's ExprTk
    twin hands the engine as a power's exponent, which the printer's C must
    raise to as ExprTk does. None where ExprTk folds it to no constant, or
    where the tree does not read it."""
    try:
        return folded_value(parse(text))
    except (ExpressionSyntaxError, ArithmeticError, ValueError):
        return None


# ─── Operators ────────────────────────────────────────────────────────────────

# The level at which C reads each printed operator, where a node's printed text
# is an operator's left operand at the top; anything that prints as one unit
# (a name, a literal, a call, ``pow()``, ``fmod()``, a bracketed form) is _ATOM.
_ATOM = 100
_C_LEVEL = {"||": 1, "&&": 3, "cmp": 5, "+": 7, "-": 7, "*": 10, "/": 10, "neg": 11}

_C_LOGIC = {"and": "&&", "&": "&&", "or": "||", "|": "||"}


def _level(n: Node) -> int:
    if isinstance(n, Arith):
        return _C_LEVEL.get(n.op, _ATOM)  # '^' and '%' print as calls
    if isinstance(n, Neg):
        return _C_LEVEL["neg"]
    if isinstance(n, Compare):
        return _C_LEVEL["cmp"]
    if isinstance(n, Logic) and n.op in _C_LOGIC:
        return _C_LEVEL[_C_LOGIC[n.op]]
    return _ATOM


def _int_valued(n: Node) -> bool:
    """Whether C computes ``n`` as an int, 1 or 0."""
    return isinstance(n, Compare) or (isinstance(n, Logic) and n.op in _C_LOGIC)


def _number(n: Node, text: str) -> str:
    """``text``, the C for ``n``, where arithmetic reads it: an int-valued
    result written as the double ExprTk computes (#1495)."""
    return "((" + text + ") ? 1.0 : 0.0)" if _int_valued(n) else text


def _operand(n: Node, text: str, bracket: bool) -> str:
    """An operand read as a number (of arithmetic, or a branch of ``?:``):
    written as a double (:func:`_number`), or else bracketed if ``bracket``."""
    if _int_valued(n):
        return _number(n, text)
    return "(" + text + ")" if bracket else text


def _truth(n: Node, text: str) -> str:
    """An operand of a comparison or a logical operator: bracketed if it is a
    comparison or a logical operator itself, whose levels C and ExprTk do not
    share."""
    return "(" + text + ")" if isinstance(n, (Compare, Logic)) else text


def _if_chain(n: If, kids: list[str]) -> str:
    """``((c) ? (t) : (f))``, with an ``if()`` that is all of the false branch
    written as the next link of one chain, ``((c1) ? (t1) : (c2) ? (t2) :
    (f))``, which C reads as it reads the nested form, since ``?:`` groups from
    the right, at one bracket depth however long the chain: a table of values
    over time can be hundreds of links (#1814), and clang refuses 256 levels of
    brackets. The false branch's C already is such a chain, so it is joined
    rather than bracketed again."""
    cond, then, other = kids
    head = f"({cond}) ? {_operand(n.then, then, True)} : "
    if isinstance(n.otherwise, If):
        # other is '(' + links + ')': this link goes in front of them.
        return "(" + head + other[1:]
    return "(" + head + _operand(n.otherwise, other, True) + ")"


# ─── The printer ──────────────────────────────────────────────────────────────

_NOT_A_NAME = (
    "it is not a name of the model, a function the generated C defines, or a <math.h> "
    "function that means what the engine's does"
)


def to_c(node: Node | AlgebraicEquation, refs: Mapping[str, str]) -> str:
    """C for ``node``, a double-valued expression.

    ``refs`` maps each name the C may read to its C reference: a :class:`Sym`
    and a :class:`Call` with no arguments (a symbol written ``f()``, or a
    table's ``tfun_<name>()``) are looked up there, and a bare ``time`` it does
    not hold is the clock, ``t``. Raises :class:`NoCForm` for a name it does
    not hold, a call with arguments to a function the model defines, ``xor``,
    ``nand``, ``nor``, ``xnor``, ``true``, ``false``, an inline table function,
    a delay and an algebraic equation."""
    if isinstance(node, AlgebraicEquation):
        raise NoCForm("an algebraic equation", "no engine solves one")

    def name_ref(name: str) -> str:
        ref = refs.get(name)
        if ref is not None:
            return ref
        if name == "time":
            return "t"
        raise NoCForm(repr(name), _NOT_A_NAME)

    def power(base: str, base_value: float | None, exponent: str, value: float | None) -> str:
        # ExprTk's multiplication where the base is not a constant and the
        # exponent folds to an integer of at most 60 either way (#1802).
        if base_value is None and value is not None:
            n = int_power(value)
            if n is not None:
                return int_power_c(base, n)
        return f"pow({base}, {exponent})"

    def combine(n: Node, kids: list[str], values: list[float | None]) -> str:
        if isinstance(n, Num):
            # A bare integer gets '.0'; any other literal is a double as written.
            return n.text + ".0" if n.text.isdigit() else n.text
        if isinstance(n, Sym):
            return name_ref(n.name)
        if isinstance(n, Arith):
            left, right = kids
            if n.op == "^":
                return power(left, values[0], right, values[1])
            if n.op == "%":
                return f"fmod(({left}), ({right}))"
            lv = _C_LEVEL[n.op]
            left = _operand(n.left, left, _level(n.left) < lv)
            right = _operand(n.right, right, _level(n.right) <= lv)
            # 'a--b' is C's decrement.
            if right.startswith("-") and n.op == "-":
                right = "(" + right + ")"
            return left + n.op + right
        if isinstance(n, Neg):
            (text,) = kids
            return "-" + _operand(n.operand, text, _level(n.operand) != _ATOM)
        if isinstance(n, If):
            return _if_chain(n, kids)
        if isinstance(n, Func):
            if n.name == "pow":
                return power(kids[0], values[0], kids[1], values[1])
            return _function(n.name, kids, n.args)
        if isinstance(n, Compare):
            return _truth(n.left, kids[0]) + n.op + _truth(n.right, kids[1])
        if isinstance(n, Logic):
            if n.op not in _C_LOGIC:
                # xor, nand, nor, xnor: no C yet, as before the tree.
                raise NoCForm(repr(n.op), _NOT_A_NAME)
            op = _C_LOGIC[n.op]
            left, right = kids
            # A chain of one operator to the left reads as written.
            if not (isinstance(n.left, Logic) and _C_LOGIC.get(n.left.op) == op):
                left = _truth(n.left, left)
            return left + op + _truth(n.right, right)
        if isinstance(n, Const):
            if n.name == "_pi":
                return "M_PI"
            if n.name == "_e":
                return "M_E"
            if n.name in ("true", "false"):
                # No C yet, as before the tree.
                raise NoCForm(repr(n.name), _NOT_A_NAME)
            # The rest have no <math.h> macro: their value, which repr() gives
            # back as the same double.
            return repr(CONSTANTS[n.name])
        if isinstance(n, Time):
            return "t"
        if isinstance(n, Call):
            if n.args:
                raise NoCForm(
                    repr(n.name),
                    "it is a call with arguments, and the generated C defines no function "
                    "of the model's",
                )
            return name_ref(n.name)
        if isinstance(n, TableFunction):
            raise NoCForm(
                "a table function written inline",
                "the engine's loader hands the generated C each table as a call of its own",
            )
        if isinstance(n, Delay):
            raise NoCForm("delay()", "no engine evaluates a delayed value")
        raise TypeError(f"not a node of the expression tree: {n!r}")

    def both(n: Node, kids: list[tuple[str, float | None]]) -> tuple[str, float | None]:
        # Each node's C, and the value ExprTk folds it to: a power reads its
        # operands' to choose its C.
        values = [v for _, v in kids]
        try:
            value = _folds_to(n, values)
        except (ArithmeticError, ValueError):
            # A fold this module gets wrong costs a power its last bit at
            # most, never the model its C (test_expr_c holds folded_value,
            # which does raise, to the engine).
            value = None
        return combine(n, [c for c, _ in kids], values), value

    return fold(node, both)[0]  # type: ignore[index]
