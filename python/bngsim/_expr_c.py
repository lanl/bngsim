"""The expression tree printed as C (issue #1919, phase 2.2 of #1781).

The generated right-hand side reads every rate law through this printer: the
text is read once into the tree (:func:`bngsim._expr_tree.parse`, given the
model's scalars), and :func:`to_c` prints the tree. It replaces a string
translator that rewrote the text in a dozen passes (implicit products,
ExprTk's operator spellings, ``%``, ``if()``, the engine's functions, integer
literals, names, ``^``, comparisons read as numbers), each with its own reading
of ExprTk's grammar.

**What the C computes is what ExprTk computes, operation for operation,** but
where ExprTk rewrites the arithmetic itself when it parses: it raises to a
constant integer power by repeated multiplication, where the C calls ``pow()``
(#1802); it folds a literal zero operand away (``0*x`` is 0 whatever ``x``
is), where the C computes it (#1514); and it regroups, ``(a/b)/c`` as
``a/(b*c)`` and about a hundred rules more (#2169). The C computes the text as
written, as the C before this printer did.
The tree is ExprTk's reading of the text, and the C is written so that a C
compiler reads the same tree:

* brackets go where C's levels need them. C's arithmetic levels are ExprTk's,
  and a comparison or a logical operator under another is always bracketed,
  since C puts ``==`` and ``!=`` below the other four comparisons where ExprTk
  has one level for all six (#734);
* a power is ``pow()``, ``%`` is ``fmod()`` (ExprTk's ``e_mod`` is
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

from collections.abc import Mapping

from ._expr_tree import (
    CONSTANTS,
    AlgebraicEquation,
    Arith,
    Call,
    Compare,
    Const,
    Delay,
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
)

__all__ = ["C_FUNCTIONS", "NoCForm", "to_c"]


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

    def combine(n: Node, kids: list[str]) -> str:
        if isinstance(n, Num):
            # A bare integer gets '.0'; any other literal is a double as written.
            return n.text + ".0" if n.text.isdigit() else n.text
        if isinstance(n, Sym):
            return name_ref(n.name)
        if isinstance(n, Arith):
            left, right = kids
            if n.op == "^":
                return f"pow({left}, {right})"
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

    return fold(node, combine)  # type: ignore[return-value]
