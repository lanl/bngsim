"""The expression tree printed as C (issue #1919, phase 2.2 of #1781).

The generated right-hand side reads every rate law through this printer: the
text is read once into the tree (:func:`bngsim._expr_tree.parse`, given the
model's scalars), and :func:`to_c` prints the tree. It replaces a string
translator that rewrote the text in a dozen passes (implicit products,
ExprTk's operator spellings, ``%``, ``if()``, the engine's functions, integer
literals, names, ``^``, comparisons read as numbers), each with its own reading
of ExprTk's grammar.

**What the C computes is what ExprTk computes, operation for operation,** but
where ExprTk rewrites the arithmetic itself when it parses: it regroups,
``(a/b)/c`` as ``a/(b*c)`` and about a hundred rules more (#2169). The C
computes the text as written there, as the C before this printer did. One
rewrite the C does follow: ExprTk raises to a constant integer power by
repeated multiplication, and so does the C (#1802). A constant zero operand
both compute: stock ExprTk folds ``0*x`` to 0 whatever ``x`` is, and the
vendored copy carries a patch that computes it, NaN at an infinite ``x``
(#1514, ``scripts/exprtk_vendor_patches/``).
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
import re
from collections.abc import Callable, Collection, Mapping
from typing import NamedTuple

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
    "NAN_TO_A_NUMBER",
    "Folded",
    "NoCForm",
    "finite_through",
    "folded",
    "folded_text_value",
    "folded_value",
    "int_power",
    "int_power_c",
    "ipow",
    "multiplied_power",
    "sympy_drops_a_nan",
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
# expression). A constant zero times or over a node that is no constant it
# computes, as the vendored copy's patch has it (#1514): 0*y+3 is no constant,
# and x^(0*y+3) is raised with std::pow.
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


class Folded(NamedTuple):
    """What ExprTk makes of a node when it parses it, as far as the power
    choice needs to know: ``kind`` is

    - ``"constant"``: ExprTk folds it to a literal, ``value`` (None where this
      module does not know the double: ``roundn`` past an ``int`` of digits);
    - ``"other"``: no constant, a node ExprTk computes: a name, a call, the
      clock, and any node that reads one of them, ``0*y`` among them (#1514);
      and a node this cannot tell ExprTk folds to a constant (a power to a
      constant of no known value, which is 1 if that is 0)."""

    kind: str
    value: float | None = None


_OTHER = Folded("other")
_CONSTANT_OF_NO_KNOWN_VALUE = Folded("constant")


def _constant(value: float | None) -> Folded:
    return Folded("constant", value)


def _power(base: Folded, exponent: Folded) -> Folded:
    if exponent.kind != "constant":
        # 1^y is no constant to ExprTk either: it reads a name.
        return _OTHER
    if base.kind == "constant":
        if base.value is None or exponent.value is None:
            return _CONSTANT_OF_NO_KNOWN_VALUE
        return _constant(_c_pow(base.value, exponent.value))
    if exponent.value is None:
        return _OTHER  # 1 if the exponent is 0
    if int_power(exponent.value) == 0:
        return _constant(1.0)  # ExprTk's literal 1, whatever the base
    return _OTHER  # std::pow, or ExprTk's multiplication of a node it computes


def _arith(op: str, left: Folded, right: Folded) -> Folded:
    if left.kind == "constant" and right.kind == "constant":
        if left.value is None or right.value is None:
            return _CONSTANT_OF_NO_KNOWN_VALUE
        return _constant(_ARITH_FOLD[op](left.value, right.value))
    # A constant beside a node ExprTk computes is computed with it, a zero too
    # (#1514): what ExprTk leaves of y*1 or y+0 is a node it computes as well.
    return _OTHER


def _no_fold_unless_constant(kids: list[Folded], value: Callable[[list[float]], float]) -> Folded:
    """A node ExprTk folds where every operand is a constant, to ``value`` of
    their doubles, and computes where any one is not."""
    if all(k.kind == "constant" for k in kids):
        doubles = [k.value for k in kids if k.value is not None]
        if len(doubles) < len(kids):
            return _CONSTANT_OF_NO_KNOWN_VALUE
        return _constant(value(doubles))
    return _OTHER


# The functions of any number of arguments that ExprTk reduces to their one
# argument when they have one (vararg_function's single-branch case).
_ONE_ARGUMENT_IS_THE_ARGUMENT = frozenset(("avg", "max", "min", "mul", "sum"))


def _folded(n: Node, kids: list[Folded]) -> Folded:
    """What ExprTk makes of ``n`` when it parses it (:class:`Folded`), given
    what it makes of each of its children: one step of :func:`folded`."""
    if isinstance(n, (Num, Const)):
        return _constant(n.value)
    if isinstance(n, (Sym, Time, Call)):
        return _OTHER  # a name, the clock and a call
    if isinstance(n, Neg):
        (x,) = kids
        if x.kind == "constant":
            return _constant(None if x.value is None else -x.value)
        return x
    if isinstance(n, Arith):
        if n.op == "^":
            return _power(kids[0], kids[1])
        return _arith(n.op, kids[0], kids[1])
    if isinstance(n, Compare):
        compare = _COMPARE_FOLD[n.op]
        return _no_fold_unless_constant(kids, lambda v: 1.0 if compare(v[0], v[1]) else 0.0)
    if isinstance(n, Logic):
        if n.op in ("&", "|"):
            # A constant operand that decides a short-circuit decides it,
            # whatever the other is (synthesize_shortcircuit_expression).
            decides = (lambda v: not _true(v)) if n.op == "&" else _true
            if any(k.value is not None and decides(k.value) for k in kids):
                return _constant(0.0 if n.op == "&" else 1.0)
            if any(k.kind == "constant" and k.value is None for k in kids) and not all(
                k.kind == "constant" for k in kids
            ):
                return _OTHER  # it may decide it
        logic = _LOGIC_FOLD[n.op]
        return _no_fold_unless_constant(
            kids, lambda v: 1.0 if logic(_true(v[0]), _true(v[1])) else 0.0
        )
    if isinstance(n, If):
        cond, then, otherwise = kids
        if cond.kind == "constant" and cond.value is not None:
            return then if _true(cond.value) else otherwise
        return _OTHER
    if isinstance(n, Func):
        if n.name == "pow":
            return _power(kids[0], kids[1])
        if n.name == "mod":
            return _arith("%", kids[0], kids[1])
        if n.name in _ONE_ARGUMENT_IS_THE_ARGUMENT and len(kids) == 1:
            return kids[0]
        if n.name in _ENGINE_FUNCTIONS:
            return _OTHER  # a call ExprTk never folds
        if all(k.kind == "constant" for k in kids):
            if any(k.value is None for k in kids):
                return _CONSTANT_OF_NO_KNOWN_VALUE
            value = _FOLD[n.name]([k.value for k in kids])  # type: ignore[misc]
            return _CONSTANT_OF_NO_KNOWN_VALUE if value is None else _constant(value)
        return _OTHER
    return _OTHER  # a table function, a delay


def _folded_or_constant(n: Node, kids: list[Folded]) -> Folded:
    """:func:`_folded`, but a constant whose fold raises here is a constant
    of no known value: ExprTk folds it, to a double this does not compute."""
    try:
        return _folded(n, kids)
    except (ArithmeticError, ValueError):
        return _CONSTANT_OF_NO_KNOWN_VALUE


def folded(node: Node) -> Folded:
    """What ExprTk makes of ``node`` when it parses it (:class:`Folded`), each
    node folded once, from the leaves up."""
    return fold(node, _folded_or_constant)  # type: ignore[return-value]


def folded_value(node: Node) -> float | None:
    """The double ExprTk folds ``node`` to when it parses it, or None where it
    is no constant to ExprTk (it reads a name, the clock or a call, or a
    function the engine registers), or where this cannot tell. Raises where
    this module's fold of a constant does, as the tests that hold it to the
    engine want."""
    f: Folded = fold(node, _folded)  # type: ignore[assignment]
    return f.value if f.kind == "constant" else None


def multiplied_power(base: Folded, exponent: Folded) -> int | None:
    """The n ExprTk raises ``base`` to ``exponent`` by, multiplying it out
    (:func:`int_power_c`), or None where it raises with std::pow: where the
    exponent folds to an integer of at most 60 either way and the base to no
    constant."""
    if base.kind == "constant" or exponent.kind != "constant" or exponent.value is None:
        return None
    return int_power(exponent.value)


def folded_text_value(text: str) -> float | None:
    """:func:`folded_value` of ExprTk text: what a derivative printer's ExprTk
    twin hands the engine as a power's exponent, which the printer's C must
    raise to as ExprTk does. None where ExprTk folds it to no constant, where
    this cannot tell, or where the tree does not read it."""
    try:
        f = folded(parse(text))
    except (ExpressionSyntaxError, ArithmeticError, ValueError):
        return None
    return f.value if f.kind == "constant" else None


# ─── Where sympy folds away what the engine computes ─────────────────────────

# The engine's functions whose value may be a number with a NaN among their
# arguments, as measured on the engine: max(2, NaN) is 2, sgn(NaN) is 0,
# pow(NaN, 0) and root(1, NaN) are 1, inrange(-1, -1, NaN) is 1.
NAN_TO_A_NUMBER = frozenset(
    (
        "clamp", "equal", "iclamp", "inrange", "mand", "max", "min", "mor", "not",
        "not_equal", "pow", "root", "roundn", "sgn", "sign", "sinc",
    )
)  # fmt: skip


# A text a node that reads a NaN as a number may be in: no law without one of
# these needs the tree read.
_READS_NAN_TEXT = re.compile(
    r"[<>=!&|]|\b(?:if|and|or|xor|nand|nor|" + "|".join(sorted(NAN_TO_A_NUMBER)) + r")\b"
)


def _zero(f: Folded) -> bool:
    # A constant of no known value may be 0.
    return f.kind == "constant" and (f.value is None or f.value == 0.0)


def _finite_constant(f: Folded) -> bool:
    return f.kind == "constant" and f.value is not None and math.isfinite(f.value)


def _at_least_0(f: Folded) -> bool:
    return f.kind == "constant" and f.value is not None and f.value >= 0.0


def _names_of_a_finite_form(n: Node) -> set[str] | None:
    """The names ``n`` reads, where ``n`` is a number that is finite wherever
    they all are, or None where it may not be: the clock, a finite literal or
    named constant, a name, and a sum, a difference, a product or a negation
    of such numbers, or one to a whole power of 0 or more (#1514). Not a
    quotient (``1/k`` is inf at k = 0), a root, nor a call (``exp(k)``). A sum
    or a product of finite numbers past 1.8e308 is inf, which no model meant
    to run reaches."""
    names: set[str] = set()
    stack = [n]
    while stack:
        n = stack.pop()
        if isinstance(n, Neg):
            stack.append(n.operand)
        elif isinstance(n, Arith) and n.op in ("+", "-", "*"):
            stack.extend((n.left, n.right))
        elif (isinstance(n, Arith) and n.op == "^") or (
            isinstance(n, Func) and n.name == "pow" and len(n.args) == 2
        ):
            base, exponent = n.children
            power = folded_value(exponent)
            if power is None or not (power >= 0.0 and power.is_integer()):
                return None
            stack.append(base)
        elif isinstance(n, Sym):
            names.add(n.name)
        elif isinstance(n, (Num, Const)):
            if not math.isfinite(n.value):
                return None
        elif not isinstance(n, Time):
            return None
    return names


def _finite(n: Node, finite: Collection[str]) -> bool:
    """Whether ``n`` is a number that is finite wherever a run computes it,
    built of the clock, finite constants and the names ``finite`` holds
    (:func:`_names_of_a_finite_form`)."""
    names = _names_of_a_finite_form(n)
    return names is not None and all(name in finite for name in names)


def finite_through(finite: Collection[str], definitions: Mapping[str, str]) -> frozenset[str]:
    """``finite`` and each name of ``definitions`` whose text is a number that
    is finite wherever those are (:func:`_names_of_a_finite_form`), through
    any chain of them: ``kz`` of ``kz = 2*kx``, where ``kx`` is finite, and
    ``ky = kz + 1`` after it. Not a name a quotient or a call defines, one on
    a cycle, nor one whose text does not parse (#1514)."""
    out = set(finite)
    waiting: dict[str, set[str]] = {}
    readers: dict[str, list[str]] = {}
    ready: list[str] = []
    for name, text in definitions.items():
        if name in out:
            continue
        try:
            names = _names_of_a_finite_form(parse(text))
        except (ExpressionSyntaxError, ArithmeticError, ValueError):
            continue
        if names is None:
            continue
        pending = {m for m in names if m not in out}
        if not pending:
            ready.append(name)
            continue
        waiting[name] = pending
        for m in pending:
            readers.setdefault(m, []).append(name)
    while ready:
        name = ready.pop()
        out.add(name)
        for reader in readers.pop(name, ()):
            pending = waiting[reader]
            pending.discard(name)
            if not pending:
                del waiting[reader]
                ready.append(reader)
    return frozenset(out)


def sympy_drops_a_nan(text: str, finite: Collection[str] = frozenset()) -> bool:
    """Whether a sympy parse of ``text`` (``parse_expr`` with ``evaluate=True``)
    may read a value of the law other than the engine's, where the engine
    reads what a constant 0 operand makes of it as a number.

    sympy reads ``0*x`` and ``0/x`` as 0 whatever ``x`` is; the engine
    computes them as C does (#1514): NaN where ``x`` is infinite or NaN, and
    ``0/0`` is NaN. In the value of a rate a NaN is a NaN either way, and the
    run stops at it. But a comparison, a logical operator, an ``if``'s
    condition and the functions of :data:`NAN_TO_A_NUMBER` but ``pow`` read a
    NaN as a number: ``if(0*k1/k3 < 1, k1, k5)`` is k5 at k3 = 0, where sympy
    read k1, and a derivative of it was k1's branch's. (A power reads one too,
    ``NaN^0`` and ``1^NaN`` are 1, but sympy's ``0^0`` and ``1^0`` are 1 as
    well.)

    And sympy reads a quotient by what it reads as 0, and 0 to a power that
    may be negative, as complex infinity (``zoo``), which is no IEEE number:
    the engine's ``x/0`` is ±inf, and ``exp(-1/0)`` and ``0.5^(1/0)`` are 0
    to it, where sympy's are nan.

    sympy keeps ``0^e`` as written where ``e`` reads a name, and the engine
    computes it as C does; what sympy makes of ``0^(-b)``, ``zoo**b``, the
    parse declines itself (:func:`bngsim._jacobian._exprtk_to_sympy`).

    ``finite`` names the law's names that hold a finite number wherever a run
    computes it, the species, the observables and the model's parameters (a
    derived one only where its expression is finite wherever those are,
    :func:`finite_through`): a 0 times one of them, or times the clock, or
    times a sum, a product or a whole power of 0 or more of such numbers, is
    0 to the engine as to sympy, and is read as a written 0. A 0 over one is
    not: it is 0/0 where the name is 0. A derived parameter ``k1/k3`` is not
    one: it is inf at k3 = 0, which is the case this check is for.

    True where a node that reads a NaN as a number, a quotient's divisor, or
    the base of a power to a constant exponent below 0, holds a product or a
    quotient one operand of which folds to a constant 0 (:func:`folded`) and
    the other to no finite constant; and where such a divisor or base folds
    to a constant 0 itself. False where the tree does not read the text."""
    # A product needs no `*`: ExprTk reads `0 k`, `0k` and `(0)(k)` as 0*k.
    if not ("/" in text or "^" in text or "pow" in text or _READS_NAN_TEXT.search(text)):
        return False
    try:
        tree = parse(text)
    except ExpressionSyntaxError:
        return False

    class _Found(Exception):
        pass

    def step(n: Node, kids: list[tuple[Folded, bool]]) -> tuple[Folded, bool]:
        # What ExprTk makes of n, and whether n holds a zero sympy folds
        # that no node reading it otherwise than the engine reads yet.
        views = [v for v, _ in kids]
        holds = [h for _, h in kids]
        power = (isinstance(n, Arith) and n.op == "^") or (
            isinstance(n, Func) and n.name == "pow" and len(kids) == 2
        )
        if isinstance(n, If):
            reads_nan = [True, False, False]  # the condition, not the branches
        elif isinstance(n, Arith) and n.op == "/":
            reads_nan = [False, True]  # 1/0 is zoo to sympy
        elif power:
            # 0^-1 is zoo to sympy; 0^b it keeps as written.
            reads_nan = [views[1].kind == "constant" and not _at_least_0(views[1]), False]
        elif isinstance(n, (Compare, Logic)) or (
            isinstance(n, Func) and n.name in NAN_TO_A_NUMBER
        ):
            reads_nan = [True] * len(kids)
        else:
            reads_nan = [False] * len(kids)
        # A zoo reader's own operand: a divisor or a base that is a constant 0.
        if (isinstance(n, Arith) and n.op == "/" and _zero(views[1])) or (
            power and reads_nan[0] and _zero(views[0])
        ):
            raise _Found
        if any(h and r for h, r in zip(holds, reads_nan, strict=True)):
            raise _Found
        view = _folded_or_constant(n, views)
        if isinstance(n, Arith) and n.op == "*":
            pairs = ((views[0], views[1], n.right), (views[1], views[0], n.left))
            if any(_zero(z) and _finite(other, finite) for z, _, other in pairs):
                # 0 to the engine as to sympy: read as a written 0.
                return _constant(0.0), any(holds)
            mine = any(_zero(z) and not _finite_constant(v) for z, v, _ in pairs)
        else:
            mine = isinstance(n, Arith) and n.op == "/" and _zero(views[0])
            mine = mine and not _finite_constant(views[1])
        return view, mine or any(h for h, r in zip(holds, reads_nan, strict=True) if not r)

    try:
        fold(tree, step)
    except _Found:
        return True
    except (ArithmeticError, ValueError):
        return False
    return False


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

    def power(base: str, base_folded: Folded, exponent: str, exponent_folded: Folded) -> str:
        # ExprTk's multiplication where the base is not a constant and the
        # exponent folds to an integer of at most 60 either way (#1802).
        n = multiplied_power(base_folded, exponent_folded)
        if n is not None:
            return int_power_c(base, n)
        return f"pow({base}, {exponent})"

    def combine(n: Node, kids: list[str], views: list[Folded]) -> str:
        if isinstance(n, Num):
            # A bare integer gets '.0'; any other literal is a double as written.
            return n.text + ".0" if n.text.isdigit() else n.text
        if isinstance(n, Sym):
            return name_ref(n.name)
        if isinstance(n, Arith):
            left, right = kids
            if n.op == "^":
                return power(left, views[0], right, views[1])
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
                return power(kids[0], views[0], kids[1], views[1])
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

    def both(n: Node, kids: list[tuple[str, Folded]]) -> tuple[str, Folded]:
        # Each node's C, and what ExprTk makes of it (one fold per node): a
        # power reads its operands' to choose its C. A constant whose fold
        # raises here is one of no known value, raised with pow() as ExprTk
        # raises a constant, so a fold this module gets wrong costs a power
        # its last bit at most, never the model its C.
        views = [v for _, v in kids]
        return combine(n, [c for c, _ in kids], views), _folded_or_constant(n, views)

    return fold(node, both)[0]  # type: ignore[index]
