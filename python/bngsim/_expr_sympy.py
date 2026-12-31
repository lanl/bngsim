"""Translate between the expression tree (``bngsim._expr_tree``) and SymPy
(issue #2047, phase 2.6 of #1781).

Two directions, both iterative (explicit stacks, no Python recursion, so
340-link ``if()`` chains and 20,000-term sums never touch the recursion limit):

* :func:`to_sympy` / :func:`parse_to_sympy`: ``Node`` → SymPy, replacing the
  string preprocessors (``_preprocess_exprtk``, ``_exprtk_to_sympy``,
  ``_translate_bngl_if_to_piecewise``, ``_rewrite_logicals``,
  ``_coerce_booleans_used_as_numbers``, ``_preprocess_derived_expr`` and
  ``sympy_parse``). Every expression enters SymPy from the one reading of
  ExprTk text (:func:`bngsim._expr_tree.parse`).
* :func:`from_sympy`: SymPy → ``Node``, replacing ``sympy_to_exprtk`` and
  ``sympy_to_c``. Once in the tree, derivatives are printed for the interpreter
  by :func:`bngsim._expr_tree.to_exprtk` (#1921) and for compiled C by
  :func:`bngsim._expr_c.to_c` (#1919), so integer powers (#1802), flat ``?:``
  chains (#1814), ``bngsim_abs`` (#1919) and ``bngsim_max``/``bngsim_min``
  (#660) all come from the tree's single printers.

SymPy stays a lazy import: importing this module imports no SymPy, so the
native saturable path and SymPy-free installs pay nothing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Container, Mapping
from types import MappingProxyType
from typing import Any

from ._expr_c import NoCForm, to_c
from ._expr_tree import (
    _REFUSED_WORDS,
    BUILTIN_FUNCTIONS,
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
    to_exprtk,
)

__all__ = [
    "DERIVATIVE_C_CALLS",
    "EXPRTK_TO_SYMPY_FUNC",
    "SYMPY_FUNC_TO_C",
    "SYMPY_FUNC_TO_EXPRTK",
    "TIME_SYM",
    "NoSymPyForm",
    "NoTreeForm",
    "emit_sympy_c",
    "emit_sympy_exprtk",
    "from_sympy",
    "parse_to_sympy",
    "to_sympy",
]


class NoSymPyForm(ValueError):
    """A node of the expression tree that has no SymPy translation here."""


class NoTreeForm(ValueError):
    """A SymPy expression that has no representation in the expression tree
    for the requested target."""


#: Placeholder symbol standing in for ExprTk ``time()`` while an expression
#: lives in SymPy. Constant w.r.t. species; :func:`from_sympy` maps it back to
#: :class:`bngsim._expr_tree.Time`.
TIME_SYM = "_bngsim_time_csymbol"

#: ExprTk built-in function names recognized by the rate-law differentiators
#: and sensitivity call-head gate (``_codegen._exprtk_call_heads``).
#: ``log10`` and ``log2`` map to ``None`` here because rate-law translation
#: expands them to ``(1.0/log(10))*log(x)`` and ``(1.0/log(2))*log(x)``.
EXPRTK_TO_SYMPY_FUNC: Mapping[str, str | None] = MappingProxyType(
    {
        "exp": "exp",
        "log": "log",
        "ln": "log",
        "log10": None,
        "log2": None,
        "sqrt": "sqrt",
        "abs": "Abs",
        "sign": "sign",
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "asin": "asin",
        "acos": "acos",
        "atan": "atan",
        "sinh": "sinh",
        "cosh": "cosh",
        "tanh": "tanh",
        "min": "Min",
        "max": "Max",
        "floor": "floor",
        "ceil": "ceiling",
    }
)

# SymPy direct built-in functions that ``parse_expr`` resolved from SymPy's own
# global namespace even when ``closed_forms=False``.
_SYMPY_DIRECT_FUNCS: Mapping[str, str] = MappingProxyType(
    {
        "exp": "exp",
        "log": "log",
        "ln": "log",
        "sqrt": "sqrt",
        "abs": "Abs",
        "sign": "sign",
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "asin": "asin",
        "acos": "acos",
        "atan": "atan",
        "atan2": "atan2",
        "sinh": "sinh",
        "cosh": "cosh",
        "tanh": "tanh",
        "asinh": "asinh",
        "acosh": "acosh",
        "atanh": "atanh",
        "cot": "cot",
        "sec": "sec",
        "csc": "csc",
        "erf": "erf",
        "erfc": "erfc",
        "sinc": "sinc",
        "floor": "floor",
        "ceil": "ceiling",
        "min": "Min",
        "max": "Max",
        "root": "root",
    }
)

#: SymPy function / lattice class names that the ExprTk derivative target
#: represents in the expression tree (class name → ``Func.name``).
SYMPY_FUNC_TO_EXPRTK: Mapping[str, str] = MappingProxyType(
    {
        "exp": "exp",
        "log": "log",
        "sqrt": "sqrt",
        "Abs": "abs",
        "sign": "sign",
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "asin": "asin",
        "acos": "acos",
        "atan": "atan",
        "sinh": "sinh",
        "cosh": "cosh",
        "tanh": "tanh",
        "Min": "min",
        "Max": "max",
        "floor": "floor",
        "ceiling": "ceil",
        "hypot": "hypot",
        "mratio": "mratio",
    }
)

#: SymPy function / lattice class names that the C derivative target represents
#: in the expression tree (class name → ``Func.name`` or ``Call.name``).
#: ``mratio_dz`` is C-only (emitted as ``Call("mratio_dz", ...)`` →
#: ``bngsim_mratio_dz(...)`` in :func:`bngsim._expr_c.to_c`).
SYMPY_FUNC_TO_C: Mapping[str, str] = MappingProxyType(
    {
        **SYMPY_FUNC_TO_EXPRTK,
        "asinh": "asinh",
        "acosh": "acosh",
        "atanh": "atanh",
        "erf": "erf",
        "erfc": "erfc",
        "log1p": "log1p",
        "expm1": "expm1",
        "mratio_dz": "mratio_dz",
    }
)

#: C helper names for derivative-only :class:`bngsim._expr_tree.Call` nodes
#: passed as ``calls=`` to :func:`bngsim._expr_c.to_c`.
DERIVATIVE_C_CALLS: Mapping[str, str] = MappingProxyType({"mratio_dz": "bngsim_mratio_dz"})


# ─── Node → SymPy ─────────────────────────────────────────────────────────────


def _default_keyword_alias(name: str) -> str:
    from bngsim._codegen import _PY_KEYWORD_PARAM_NAMES, _alias_keyword_param

    return _alias_keyword_param(name) if name in _PY_KEYWORD_PARAM_NAMES else name


def _unalias_keyword_name(name: str) -> str:
    from bngsim._codegen import _PY_KEYWORD_PARAM_NAMES, _alias_keyword_param

    prefix = _alias_keyword_param("")
    if name.startswith(prefix):
        stem = name[len(prefix) :]
        if stem in _PY_KEYWORD_PARAM_NAMES:
            return stem
    return name


def to_sympy(
    node: Node | AlgebraicEquation,
    *,
    bends: bool = False,
    closed_forms: bool = False,
    derived: bool = False,
    clock_mode: bool = False,
    symbol_alias: Callable[[str], str] | Mapping[str, str] | None = None,
    time_expr: Any = None,
    mod_func: Any = None,
):
    """Convert an expression tree ``node`` into a SymPy expression.

    Iterative (via :func:`bngsim._expr_tree.fold`), so deeply nested ``if()``
    chains and long sums never recurse in Python.

    Parameters
    ----------
    node : Node
        The expression tree to translate.
    bends : bool
        Bind ``clamp`` to the ``clampval`` twin of ``_jacobian._kink_bindings``
        (issue #1227), for callers that differentiate bends.
    closed_forms : bool
        Expand ExprTk's smooth closed-form calls (``sum``, ``avg``, ``mul``,
        ``logn``, ``log1p``, ``expm1``, ``hypot``, ``asinh``, ``acosh``,
        ``atanh``, ``cot``, ``sec``, ``csc``, ``erf``, ``erfc``, ``ncdf``,
        ``deg2rad``, ``rad2deg``, ``deg2grad``, ``grad2deg``; issues #1214,
        #1531 and #2081).
    derived : bool
        Derived-parameter mode (``_codegen._prepare_derived_expr``): implies
        ``closed_forms=True``, binds ``log10``/``log2`` to SymPy's
        ``codegen.cfunctions`` classes, binds ``clamp`` to its ``Piecewise``
        form, binds ``rint``/``mod``/``frac`` to the engine's rounding classes
        (#1800), and reads ``%`` as ``_bngsim_fmod``.
    clock_mode : bool
        Clock-threshold solver mode (``_switch_sensitivity._parse_clock_expr``):
        reads ``%`` as SymPy ``Mod``, ``sum``/``avg``/``mul`` as closed forms,
        ``round`` as C's ``round`` (#684), ``ceil`` as an undefined call (the
        caller rewrites ``ceil`` → ``ceiling`` where it wants SymPy's), and
        ``time()`` as ``Function('time')()``.
    symbol_alias : callable or mapping, optional
        Maps a tree :class:`Sym` name to its SymPy :class:`sympy.Symbol` name.
        Defaults to Python-keyword aliasing (``_alias_keyword_param``).
    time_expr : SymPy object, optional
        What :class:`Time` translates to. Defaults to ``Symbol(TIME_SYM)``
        (or ``Function('time')()`` in ``derived`` / ``clock_mode``).
    mod_func : callable, optional
        What ``%`` (and ``mod()`` in rate-law mode) translates to.
    """
    if isinstance(node, AlgebraicEquation):
        raise NoSymPyForm("an algebraic equation has no scalar SymPy expression")
    if not isinstance(node, Node):
        raise TypeError(f"not a node of the expression tree: {node!r}")

    import sympy as sp
    from sympy.core.relational import Relational
    from sympy.logic.boolalg import BooleanAtom, BooleanFunction

    from bngsim._codegen import builtin_constant_bindings, engine_rounding_bindings
    from bngsim._jacobian import (
        _fmod_as_mod,
        _kink_bindings,
        _piecewise_of_if,
        _truth_comparisons,
        builtin_shadow_bindings,
        engine_sympy_bindings,
        exprtk_closed_form_bindings,
    )

    truth_types = (Relational, BooleanAtom, BooleanFunction)
    const_bindings = builtin_constant_bindings(sp)
    shadow_bindings = builtin_shadow_bindings(sp)
    engine_bindings = engine_sympy_bindings(sp)
    piecewise_fn = _piecewise_of_if(sp)
    truth_cmp = _truth_comparisons(sp)
    closed_bindings = (
        exprtk_closed_form_bindings(sp) if (closed_forms or derived or clock_mode) else None
    )
    rounding_bindings = engine_rounding_bindings() if derived else None
    clampval_cls = _kink_bindings(sp)["clampval"] if bends else None

    if time_expr is None:
        time_expr = sp.Function("time")() if derived or clock_mode else sp.Symbol(TIME_SYM)

    if mod_func is None:
        if clock_mode:
            mod_func = sp.Mod
        elif derived:
            assert rounding_bindings is not None
            mod_func = rounding_bindings["mod"]
        else:
            mod_func = _fmod_as_mod(sp)

    if symbol_alias is None:
        alias_fn: Callable[[str], str] = _default_keyword_alias
    elif callable(symbol_alias):
        alias_fn = symbol_alias
    else:
        mapping = symbol_alias
        alias_fn = lambda name: mapping.get(name, name)  # noqa: E731

    def as_number(x):
        """ExprTk reads a truth value used in arithmetic as 1 or 0 (#824)."""
        if isinstance(x, truth_types):
            if x is sp.true:
                return sp.Integer(1)
            if x is sp.false:
                return sp.Integer(0)
            return sp.Piecewise((sp.Integer(1), x), (sp.Integer(0), True))
        return x

    def as_truth(x):
        """Convert a numeric value used as a condition / logical operand.

        A name read as a truth is a number, true where it is not 0, as ExprTk
        reads it: ``Ne(x, 0)``. Never the bare ``Symbol``, which SymPy takes for
        a Boolean variable and folds wrong (issue #2054): a ``Piecewise`` in a
        condition is rewritten to ``ITE`` through each of its conditions'
        ``as_set()``, which for a symbol is every real, so
        ``Eq(if(b, u, v), 0)`` there keeps ``u`` and drops ``v``."""
        if isinstance(x, sp.Symbol):
            return sp.Ne(x, 0)
        if isinstance(x, truth_types):
            return x
        if isinstance(x, sp.Piecewise):
            return x  # _piecewise_of_if converts Piecewise conditions (#540)
        if getattr(x, "is_Number", False) and getattr(x, "is_finite", False):
            # Use ``is_zero`` rather than ``!= 0`` because SymPy's
            # ``Float("0.0") != 0`` is True (structural inequality).
            return sp.false if x.is_zero else sp.true
        raise NoSymPyForm(f"non-boolean expression used as condition: {x!r}")

    def compare(op: str, left, right):
        lt = isinstance(left, truth_types)
        rt = isinstance(right, truth_types)
        if op in ("==", "!="):
            if lt and rt:
                return truth_cmp["Eq"](left, right) if op == "==" else truth_cmp["Ne"](left, right)
            if lt != rt:
                truth_side, num_side = (left, right) if lt else (right, left)
                if getattr(num_side, "is_Number", False) and getattr(num_side, "is_finite", False):
                    if (num_side - 1).is_zero:
                        return truth_side if op == "==" else sp.Not(truth_side)
                    if num_side.is_zero:
                        return sp.Not(truth_side) if op == "==" else truth_side
                left, right = as_number(left), as_number(right)
            return sp.Eq(left, right) if op == "==" else sp.Ne(left, right)
        left, right = as_number(left), as_number(right)
        if op == "<":
            return sp.Lt(left, right)
        if op == "<=":
            return sp.Le(left, right)
        if op == ">":
            return sp.Gt(left, right)
        if op == ">=":
            return sp.Ge(left, right)
        raise NoSymPyForm(f"unsupported comparison {op!r}")

    def call_builtin(name: str, args: list):
        if name == "not":
            return sp.Not(args[0])
        num_args = [as_number(a) for a in args]
        if name == "pow":
            return num_args[0] ** num_args[1]
        if name == "mod":
            if clock_mode:
                return sp.Function("mod")(num_args[0], num_args[1])
            return mod_func(num_args[0], num_args[1])
        if name == "round":
            return shadow_bindings["round"](num_args[0])
        if name == "mratio":
            return engine_bindings["mratio"](*num_args)
        if name == "clamp":
            if bends:
                assert clampval_cls is not None
                return clampval_cls(*num_args)
            if derived:
                assert closed_bindings is not None
                return closed_bindings["clamp"](*num_args)
            return sp.Function("clamp")(*num_args)
        if name == "log10":
            if derived:
                assert closed_bindings is not None
                return closed_bindings["log10"](num_args[0])
            if clock_mode:
                return sp.Function("log10")(num_args[0])
            return (sp.Float(1.0) / sp.log(10)) * sp.log(num_args[0])
        if name == "log2":
            if derived:
                assert closed_bindings is not None
                return closed_bindings["log2"](num_args[0])
            if clock_mode:
                return sp.Function("log2")(num_args[0])
            return (sp.Float(1.0) / sp.log(2)) * sp.log(num_args[0])
        if derived:
            assert rounding_bindings is not None
            if name in ("rint", "frac"):
                return rounding_bindings[name](*num_args)
        if clock_mode:
            if name in ("sum", "avg", "mul"):
                assert closed_bindings is not None
                return closed_bindings[name](*num_args)
            if name == "ceil":
                return sp.Function("ceil")(num_args[0])
            if name in ("floor", "ceiling"):
                return getattr(sp, name)(*num_args)
            if name in _SYMPY_DIRECT_FUNCS:
                return getattr(sp, _SYMPY_DIRECT_FUNCS[name])(*num_args)
            return sp.Function(name)(*num_args)
        if (
            (closed_forms or derived)
            and closed_bindings is not None
            and name in closed_bindings
            and name != "clamp"
        ):
            return closed_bindings[name](*num_args)
        if name == "sum":
            # Without closed_forms, sum() was Python's builtin and declined.
            raise NoSymPyForm("sum() requires closed_forms=True")
        if name == "trunc":
            raise NoSymPyForm("trunc() has no SymPy form")
        if name in _SYMPY_DIRECT_FUNCS:
            return getattr(sp, _SYMPY_DIRECT_FUNCS[name])(*num_args)
        # Unmapped ExprTk built-in (equal, frac, iclamp, inrange, mand, mor,
        # not_equal, rint, roundn, sgn, tgamma, etc.): AppliedUndef so callers'
        # emittability / derivative checks handle it uniformly.
        return sp.Function(name)(*num_args)

    def combine(n: Node, kids: list):
        if isinstance(n, Num):
            return sp.Integer(int(n.text)) if n.text.isdigit() else sp.Float(n.text)
        if isinstance(n, Sym):
            return sp.Symbol(alias_fn(n.name))
        if isinstance(n, Time):
            return time_expr
        if isinstance(n, Const):
            if n.name in const_bindings:
                return const_bindings[n.name]
            # ExprTk's ``true`` / ``false``: declined in C too (NoCForm).
            raise NoSymPyForm(f"constant {n.name!r} is not supported in SymPy translation")
        if isinstance(n, Neg):
            return -as_number(kids[0])
        if isinstance(n, Arith):
            left, right = as_number(kids[0]), as_number(kids[1])
            if n.op == "+":
                return left + right
            if n.op == "-":
                return left - right
            if n.op == "*":
                return left * right
            if n.op == "/":
                return left / right
            if n.op == "^":
                return left**right
            if n.op == "%":
                return mod_func(left, right)
            raise NoSymPyForm(f"unsupported operator {n.op!r}")
        if isinstance(n, Compare):
            return compare(n.op, kids[0], kids[1])
        if isinstance(n, Logic):
            if n.op in ("and", "&"):
                return sp.And(as_truth(kids[0]), as_truth(kids[1]))
            if n.op in ("or", "|"):
                return sp.Or(as_truth(kids[0]), as_truth(kids[1]))
            # xor, nand, nor, xnor: declined here so Xor never reaches SymPy
            # (issue #464; test_emitter_target_acceptance pins this).
            raise NoSymPyForm(f"logical operator {n.op!r} is not supported in SymPy translation")
        if isinstance(n, If):
            cond, then_val, else_val = kids
            # Keep right-nested Piecewise structure (issue #1814: a flat
            # Piecewise is not the same thing to SymPy).
            if isinstance(cond, sp.Piecewise):
                return piecewise_fn((as_number(then_val), cond), (as_number(else_val), True))
            return piecewise_fn((as_number(then_val), as_truth(cond)), (as_number(else_val), True))
        if isinstance(n, Func):
            return call_builtin(n.name, kids)
        if isinstance(n, Call):
            if not n.args:
                # Zero-argument scalar reference (issue #28, #659: Atot(), t(),
                # tfun_<name>()).
                return sp.Symbol(alias_fn(n.name))
            if (derived or clock_mode) and n.name == "ceiling" and len(n.args) == 1:
                return sp.ceiling(as_number(kids[0]))
            if derived or clock_mode:
                return sp.Function(n.name)(*(as_number(a) for a in kids))
            raise NoSymPyForm(f"unknown function call {n.name}({len(n.args)} args)")
        if isinstance(n, (TableFunction, Delay)):
            raise NoSymPyForm(f"{type(n).__name__} is not supported in SymPy translation")
        raise TypeError(f"not a node of the expression tree: {n!r}")

    return fold(node, combine)


_BARE_IDENT_RE = re.compile(r"\b([A-Za-z_]\w*)\b")
_BOOL_CONST_SYMBOLS = frozenset({"true", "false"})


class _UnionSymbols:
    """Zero-copy membership union over two ``Container[str]`` objects."""

    __slots__ = ("_a", "_b")

    def __init__(self, a: Container[str], b: Container[str]) -> None:
        self._a = a
        self._b = b

    def __contains__(self, item: object) -> bool:
        return item in self._a or item in self._b


class _AliasedSymbols:
    """Zero-copy ``symbols`` view over a keyword-aliased mapping (such as
    ``scope.c_ref``, which keys Python keywords under ``_BNG_KW_<kw>``)."""

    __slots__ = ("_mapping",)

    def __init__(self, mapping: Container[str]) -> None:
        self._mapping = mapping

    def __contains__(self, item: object) -> bool:
        if item in self._mapping:
            return True
        if isinstance(item, str):
            aliased = _default_keyword_alias(item)
            if aliased != item and aliased in self._mapping:
                return True
        return False


def _bare_builtin_names(text: str) -> frozenset[str]:
    """ExprTk built-in function names (and ``if``) that appear in ``text`` only
    as bare identifiers (never followed by ``(``), so callers without the full
    model symbol table can still parse a scalar/observable named ``round``,
    ``mod``, ``frac``, ``rint``, or ``if`` as a symbol rather than a syntax
    error."""
    bare: set[str] = set()
    called: set[str] = set()
    n = len(text)
    for m in _BARE_IDENT_RE.finditer(text):
        name = m.group(1)
        if name not in BUILTIN_FUNCTIONS and name != "if":
            continue
        i = m.end()
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i < n and text[i] == "(":
            called.add(name)
        else:
            bare.add(name)
    return frozenset(bare - called)


def _bare_scalar_refused_words(text: str) -> frozenset[str]:
    """ExprTk statement/operator keywords (``const``, ``var``, ``switch``,
    ``case``, ``default``, ``null``, …) that appear in ``text`` solely in
    scalar-identifier positions — never adjacent to an operand without an
    operator and never followed by ``(``, ``{``, or ``:`` — so callers without
    the model symbol table (``_smooth_pulses``, ``_parameter_kinks``,
    ``_parse_clock_expr``, ``_syntax_tree``) still accept model parameters with
    those names while rejecting real ExprTk statements (``var x := 1``,
    ``a shl 2``, ``switch { ... }``)."""
    scalar: set[str] = set()
    syntax: set[str] = set()
    n = len(text)
    for m in _BARE_IDENT_RE.finditer(text):
        name = m.group(1)
        if name not in _REFUSED_WORDS:
            continue
        left = m.start() - 1
        while left >= 0 and text[left] in " \t\r\n":
            left -= 1
        right = m.end()
        while right < n and text[right] in " \t\r\n":
            right += 1
        prev_is_operand = left >= 0 and (text[left].isalnum() or text[left] in "_)]}")
        next_is_syntax = right < n and (text[right].isalnum() or text[right] in "_({:")
        if prev_is_operand or next_is_syntax:
            syntax.add(name)
        else:
            scalar.add(name)
    return frozenset(scalar - syntax)


def parse_for_sympy(text: str, symbols: Container[str] | None = None) -> Node:
    """Parse ExprTk ``text`` to a tree, falling back when an ExprTk built-in
    name or statement keyword appears solely as a bare scalar identifier so
    callers without the full model symbol table see it as a symbol."""
    try:
        return parse(text, symbols=symbols)
    except ExpressionSyntaxError as exc:
        msg = str(exc)
        if "without its arguments" not in msg and "is not part of a rate law" not in msg:
            raise
        rescued = _bare_builtin_names(text) | _bare_scalar_refused_words(text)
        if not rescued:
            raise
        combined: Container[str] = rescued if symbols is None else _UnionSymbols(symbols, rescued)
        return parse(text, symbols=combined)


def parse_to_sympy(
    text: str,
    *,
    symbols: Container[str] | None = None,
    bends: bool = False,
    closed_forms: bool = False,
    derived: bool = False,
    clock_mode: bool = False,
    symbol_alias: Callable[[str], str] | Mapping[str, str] | None = None,
    time_expr: Any = None,
    mod_func: Any = None,
):
    """Parse ExprTk ``text`` through :func:`bngsim._expr_tree.parse` and
    convert to SymPy via :func:`to_sympy`, returning ``None`` on any syntax,
    translation, or SymPy evaluation failure."""
    try:
        import sympy as sp  # noqa: F401
    except ImportError:
        return None
    try:
        tree = parse_for_sympy(text, symbols=symbols)
        return to_sympy(
            tree,
            bends=bends,
            closed_forms=closed_forms,
            derived=derived,
            clock_mode=clock_mode,
            symbol_alias=symbol_alias,
            time_expr=time_expr,
            mod_func=mod_func,
        )
    except Exception:  # noqa: BLE001 - robustness contract: decline on any parse/SymPy failure
        return None


# ─── SymPy → Node ─────────────────────────────────────────────────────────────


def _float_node(v: float) -> Node:
    if not math.isfinite(v):
        raise NoTreeForm(f"non-finite double literal {v!r}")
    s = repr(v)
    if s.startswith("-"):
        return Neg(Num(s[1:]))
    return Num(s)


def _int_fits_double(n: int) -> bool:
    try:
        return math.isfinite(float(n))
    except OverflowError:
        return False


def _int_node(n: int) -> Node:
    try:
        v = float(n)
    except OverflowError as exc:
        raise NoTreeForm(f"integer literal overflows double: {n}") from exc
    if not math.isfinite(v):
        raise NoTreeForm(f"integer literal overflows double: {n}")
    if n < 0:
        return Neg(Num(str(-n)))
    return Num(str(n))


def _rational_node(p: int, q: int) -> Node:
    # q > 0 in SymPy Rationals.
    try:
        pf, qf = float(p), float(q)
    except OverflowError:
        pf = qf = math.inf
    if not (math.isfinite(pf) and math.isfinite(qf)):
        try:
            ratio = p / q
        except OverflowError as exc:
            raise NoTreeForm(f"rational literal overflows double: {p}/{q}") from exc
        return _float_node(ratio)
    if p < 0:
        return Arith("/", Neg(Num(str(-p))), Num(str(q)))
    return Arith("/", Num(str(p)), Num(str(q)))


def _negate_product(node: Node) -> Node:
    """Negate a product/quotient node by pushing ``Neg`` to its leftmost factor
    where it avoids redundant outer brackets (e.g. ``-2*x`` instead of
    ``-(2*x)``), while staying bit-identical in IEEE 754."""
    if isinstance(node, Neg):
        return node.operand
    return Neg(node)


def _fold_mul_nodes(factors: list[Node], *, negate: bool) -> Node:
    if not factors:
        return Neg(Num("1")) if negate else Num("1")
    acc = _negate_product(factors[0]) if negate else factors[0]
    for f in factors[1:]:
        acc = Arith("*", acc, f)
    return acc


def from_sympy(
    expr,
    *,
    target: str = "c",
    rewrites: bool = True,
) -> Node:
    """Convert a SymPy expression into an expression tree :class:`Node`.

    Iterative (explicit stack, no Python recursion). Orders ``Add``, ``Mul``,
    ``And``, ``Or``, ``Min`` and ``Max`` via :mod:`bngsim._term_order`, so the
    resulting tree (and everything printed from it) is independent of
    ``PYTHONHASHSEED`` (#550).

    Parameters
    ----------
    expr : SymPy Basic
        The SymPy expression to convert.
    target : ``"exprtk"`` or ``"c"``
        Which target's function table to admit. ``"c"`` additionally admits
        ``asinh``, ``acosh``, ``atanh``, ``erf``, ``erfc``, ``log1p``,
        ``expm1`` and ``mratio_dz`` (the last as ``Call("mratio_dz", ...)``).
    rewrites : bool
        Apply the derivative rewrites (``_jacobian._emitter_rewrites``) before
        converting. Pass ``False`` when round-tripping an un-differentiated
        rate law (e.g. ``_compact_inlined``).

    Raises :class:`NoTreeForm` for any construct the target cannot represent
    (non-finite atoms, unevaluated ``Derivative``, unmapped functions or
    boolean/lattice operations).
    """
    if target not in ("exprtk", "c"):
        raise ValueError(f"target must be 'exprtk' or 'c', not {target!r}")

    import sympy as sp
    from sympy.core.function import _coeff_isneg
    from sympy.core.operations import LatticeOp
    from sympy.core.relational import Relational
    from sympy.logic.boolalg import ITE, BooleanFalse, BooleanFunction, BooleanTrue

    from bngsim._jacobian import (
        _emitter_rewrites,
        _folds_nonfinite,
        _is_emittable,
        _normalize_booleans,
    )
    from bngsim._term_order import ordered_args, ordered_factors, ordered_terms

    if rewrites:
        expr = _normalize_booleans(expr)
        if not _is_emittable(expr):
            raise NoTreeForm(f"expression is not emittable: {expr!r}")
        try:
            expr = _emitter_rewrites(expr)
        except Exception as exc:
            raise NoTreeForm(f"emitter rewrites failed: {exc}") from exc
        if _folds_nonfinite(expr):
            raise NoTreeForm("expression folds to a non-finite atom")

    func_table = SYMPY_FUNC_TO_EXPRTK if target == "exprtk" else SYMPY_FUNC_TO_C

    # Explicit post-order stack: each entry is either
    #   (sympy_node, False, None)             — unexpanded node
    #   (sympy_node, True, metadata)          — combine already-converted children
    results: list[Node] = []
    stack: list[tuple[Any, bool, Any]] = [(expr, False, None)]

    while stack:
        node, expanded, meta = stack.pop()

        if not expanded:
            # ── Leaves ──────────────────────────────────────────────────
            if isinstance(node, sp.Integer):
                results.append(_int_node(int(node)))
                continue
            if isinstance(node, sp.Float):
                results.append(_float_node(float(node)))
                continue
            if isinstance(node, sp.Rational):
                results.append(_rational_node(int(node.p), int(node.q)))
                continue
            if node is sp.S.Pi:
                results.append(Const("_pi"))
                continue
            if node is sp.S.Exp1:
                results.append(Func("exp", (Num("1"),)))
                continue
            if isinstance(node, BooleanTrue) or node is True:
                results.append(Num("1"))
                continue
            if isinstance(node, BooleanFalse) or node is False:
                results.append(Num("0"))
                continue
            if isinstance(node, sp.Symbol):
                if node.name == TIME_SYM:
                    results.append(Time())
                elif node.name in CONSTANTS and node.name.startswith("_"):
                    results.append(Const(node.name))
                else:
                    results.append(Sym(_unalias_keyword_name(node.name)))
                continue
            if node in (sp.zoo, sp.oo, -sp.oo, sp.nan):
                raise NoTreeForm(f"non-finite singleton {node!r}")
            if isinstance(node, sp.Derivative):
                raise NoTreeForm("unevaluated Derivative")

            # ── Compound nodes ──────────────────────────────────────────
            if isinstance(node, sp.Add):
                terms = ordered_terms(node)
                # Keep sign of each term after the first so Add prints as
                # a - b rather than a + (-b).
                items: list[tuple[bool, Any]] = []
                for idx, t in enumerate(terms):
                    if idx > 0 and _coeff_isneg(t):
                        items.append((True, -t))
                    else:
                        items.append((False, t))
                stack.append((node, True, ("add", [neg for neg, _ in items])))
                for _, child in reversed(items):
                    stack.append((child, False, None))
                continue

            if isinstance(node, sp.Mul):
                unevaluated = any(a.is_Number for a in node.args[1:]) or (
                    bool(node.args) and node.args[0] == sp.S.One
                )
                if unevaluated:
                    negate = False
                    pos = node
                    factors = list(pos.args)
                else:
                    c, _ = node.as_coeff_Mul()
                    negate = bool(c.is_negative)
                    pos = -node if negate else node
                    if not isinstance(pos, sp.Mul):
                        # e.g. Mul(-1, x) -> pos is x
                        stack.append((node, True, ("neg",)))
                        stack.append((pos, False, None))
                        continue
                    factors = ordered_factors(pos)
                numer: list[Any] = []
                denom: list[Any] = []
                for f in factors:
                    if (
                        not unevaluated
                        and isinstance(f, sp.Rational)
                        and f.q != 1
                        and _int_fits_double(int(f.p))
                        and _int_fits_double(int(f.q))
                    ):
                        if f.p != 1:
                            numer.append(sp.Integer(f.p))
                        denom.append(sp.Integer(f.q))
                    elif isinstance(f, sp.Pow) and _coeff_isneg(f.exp):
                        pos_exp = -f.exp
                        denom.append(f.base if pos_exp == 1 else sp.Pow(f.base, pos_exp))
                    elif (
                        not unevaluated
                        and f == sp.S.One
                        and len(factors) > 1
                        and not isinstance(f, sp.Float)
                    ):
                        continue
                    else:
                        numer.append(f)
                stack.append((node, True, ("mul", negate, len(numer), len(denom))))
                for child in reversed(denom):
                    stack.append((child, False, None))
                for child in reversed(numer):
                    stack.append((child, False, None))
                continue

            if isinstance(node, sp.Pow):
                b, e = node.base, node.exp
                if b is sp.S.Exp1:
                    stack.append((node, True, ("func", "exp", 1)))
                    stack.append((e, False, None))
                    continue
                if e == sp.S.Half:
                    stack.append((node, True, ("func", "sqrt", 1)))
                    stack.append((b, False, None))
                    continue
                if e == -sp.S.Half:
                    stack.append((node, True, ("rsqrt",)))
                    stack.append((b, False, None))
                    continue
                if e == -sp.S.One:
                    stack.append((node, True, ("recip",)))
                    stack.append((b, False, None))
                    continue
                stack.append((node, True, ("pow",)))
                stack.append((e, False, None))
                stack.append((b, False, None))
                continue

            if isinstance(node, sp.Piecewise):
                # Flatten right-nested Piecewise in the True branch into one
                # sequence of (cond, val) pairs + final else_val; reconstructed
                # as right-nested If nodes (which _expr_c._if_chain emits as
                # one flat ?: chain of depth 1, #1814).
                args = list(node.args)
                pieces: list[tuple[Any, Any]] = []
                else_val: Any = sp.Float(0.0)
                i = 0
                while i < len(args):
                    val, cond = args[i]
                    i += 1
                    if cond is True or (hasattr(cond, "is_Boolean") and cond == True):  # noqa: E712
                        if isinstance(val, sp.Piecewise):
                            args, i = list(val.args), 0
                            continue
                        else_val = val
                        break
                    pieces.append((cond, val))
                stack.append((node, True, ("piecewise", len(pieces))))
                stack.append((else_val, False, None))
                for cond, val in reversed(pieces):
                    stack.append((val, False, None))
                    stack.append((cond, False, None))
                continue

            if isinstance(node, Relational):
                stack.append((node, True, ("compare", node.rel_op)))
                stack.append((node.rhs, False, None))
                stack.append((node.lhs, False, None))
                continue

            if isinstance(node, (sp.And, sp.Or)):
                op = "and" if isinstance(node, sp.And) else "or"
                args = ordered_args(node.args)
                stack.append((node, True, ("logic", op, len(args))))
                for a in reversed(args):
                    stack.append((a, False, None))
                continue

            if isinstance(node, sp.Not):
                stack.append((node, True, ("func", "not", 1)))
                stack.append((node.args[0], False, None))
                continue

            if isinstance(node, ITE):
                c_arg, t_arg, f_arg = node.args
                rewritten = sp.Or(sp.And(c_arg, t_arg), sp.And(sp.Not(c_arg), f_arg))
                stack.append((rewritten, False, None))
                continue

            if isinstance(node, BooleanFunction):
                raise NoTreeForm(f"boolean node {type(node).__name__} has no tree form")

            if type(node) in (sp.Min, sp.Max):
                fn = "min" if type(node) is sp.Min else "max"
                args = ordered_args(node.args)
                stack.append((node, True, ("minmax", fn, len(args))))
                for a in reversed(args):
                    stack.append((a, False, None))
                continue

            if isinstance(node, LatticeOp):
                raise NoTreeForm(f"lattice operation {type(node).__name__} has no tree form")

            if isinstance(node, sp.Function):
                name = type(node).__name__
                mapped = func_table.get(name)
                if mapped is None:
                    raise NoTreeForm(f"function {name!r} has no {target} form")
                kind = "call" if mapped == "mratio_dz" else "func"
                stack.append((node, True, (kind, mapped, len(node.args))))
                for a in reversed(node.args):
                    stack.append((a, False, None))
                continue

            raise NoTreeForm(f"unsupported SymPy node {type(node).__name__}: {node!r}")

        # ── Combine converted children ──────────────────────────────────
        tag = meta[0]
        if tag == "neg":
            child = results.pop()
            results.append(_negate_product(child))
        elif tag == "add":
            signs: list[bool] = meta[1]
            n_terms = len(signs)
            done = results[len(results) - n_terms :]
            del results[len(results) - n_terms :]
            acc = done[0]
            for is_neg, term in zip(signs[1:], done[1:], strict=True):
                acc = Arith("-" if is_neg else "+", acc, term)
            results.append(acc)
        elif tag == "mul":
            _, negate, n_num, n_den = meta
            total = n_num + n_den
            done = results[len(results) - total :]
            del results[len(results) - total :]
            num_nodes = done[:n_num]
            den_nodes = done[n_num:]
            num_node = _fold_mul_nodes(num_nodes, negate=negate)
            if not den_nodes:
                results.append(num_node)
            else:
                den_node = _fold_mul_nodes(den_nodes, negate=False)
                results.append(Arith("/", num_node, den_node))
        elif tag == "pow":
            e_node = results.pop()
            b_node = results.pop()
            results.append(Arith("^", b_node, e_node))
        elif tag == "recip":
            b_node = results.pop()
            results.append(Arith("/", Num("1.0"), b_node))
        elif tag == "rsqrt":
            b_node = results.pop()
            results.append(Arith("/", Num("1.0"), Func("sqrt", (b_node,))))
        elif tag == "piecewise":
            n_pieces = meta[1]
            total = 2 * n_pieces + 1
            done = results[len(results) - total :]
            del results[len(results) - total :]
            acc = done[-1]
            for idx in range(n_pieces - 1, -1, -1):
                c_node = done[2 * idx]
                v_node = done[2 * idx + 1]
                acc = If(c_node, v_node, acc)
            results.append(acc)
        elif tag == "compare":
            rhs = results.pop()
            lhs = results.pop()
            results.append(Compare(meta[1], lhs, rhs))
        elif tag == "logic":
            _, op, n_args = meta
            done = results[len(results) - n_args :]
            del results[len(results) - n_args :]
            acc = done[0]
            for a in done[1:]:
                acc = Logic(op, acc, a)
            results.append(acc)
        elif tag == "minmax":
            _, fn, n_args = meta
            done = results[len(results) - n_args :]
            del results[len(results) - n_args :]
            acc = done[0]
            for a in done[1:]:
                acc = Func(fn, (acc, a))
            results.append(acc)
        elif tag == "func":
            _, fn, n_args = meta
            done = results[len(results) - n_args :]
            del results[len(results) - n_args :]
            results.append(Func(fn, tuple(done)))
        elif tag == "call":
            _, fn, n_args = meta
            done = results[len(results) - n_args :]
            del results[len(results) - n_args :]
            results.append(Call(fn, tuple(done)))
        else:  # pragma: no cover - defensive
            raise AssertionError(f"unknown combine tag {tag!r}")

    return results[0]


# ─── Convenience emitters (SymPy → tree → ExprTk / C) ─────────────────────────


class _ResolverRefs(Mapping[str, str]):
    """Read-only mapping view over a ``resolve_symbol(name) -> str | None``
    callback, for :func:`bngsim._expr_c.to_c`.

    A caller whose callback was keyed by Python-keyword-aliased names (the
    legacy ``_jacobian`` convention) is also matched via the keyword alias if
    the unaliased name is absent."""

    __slots__ = ("_resolve",)

    def __init__(self, resolve: Callable[[str], str | None]) -> None:
        self._resolve = resolve

    def get(self, key: str, default: Any = None) -> Any:
        val = self._resolve(key)
        if val is not None:
            return val
        aliased = _default_keyword_alias(key)
        if aliased != key:
            val = self._resolve(aliased)
            if val is not None:
                return val
        return default

    def __getitem__(self, key: str) -> str:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __iter__(self):  # pragma: no cover - to_c only calls .get()
        return iter(())

    def __len__(self) -> int:  # pragma: no cover
        return 0


def emit_sympy_exprtk(expr, *, rewrites: bool = True) -> str | None:
    """Emit a SymPy expression as ExprTk text via :func:`from_sympy` and
    :func:`bngsim._expr_tree.to_exprtk`, or ``None`` if it cannot be
    represented."""
    try:
        tree = from_sympy(expr, target="exprtk", rewrites=rewrites)
        return to_exprtk(tree)
    except Exception:  # noqa: BLE001 - fail-safe contract (FD fallback)
        return None


def emit_sympy_c(
    expr,
    refs: Mapping[str, str] | Callable[[str], str | None],
    *,
    rewrites: bool = True,
) -> str | None:
    """Emit a SymPy expression as C via :func:`from_sympy` and
    :func:`bngsim._expr_c.to_c`, or ``None`` if it cannot be represented."""
    try:
        tree = from_sympy(expr, target="c", rewrites=rewrites)
        if callable(refs):
            time_ref = refs(TIME_SYM)
            mapping: Mapping[str, str] = _ResolverRefs(refs)
        else:
            time_ref = refs.get(TIME_SYM, "t")
            mapping = _ResolverRefs(refs.get)
        return to_c(
            tree,
            mapping,
            calls=DERIVATIVE_C_CALLS,
            time_ref=time_ref,
            bare_time_is_clock=False,
        )
    except (NoTreeForm, NoCForm, ExpressionSyntaxError, Exception):  # noqa: BLE001
        return None
