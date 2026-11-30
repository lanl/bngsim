"""One representation of a rate law: a tree, one parser, and a printer back to
ExprTk text (issue #1918, phase 2.1 of #1781).

Rate-law text is read today by a string translator per backend: the generated
C, JAX, SymPy, the saturable Jacobian and the interpreter (ExprTk) each have
their own grammar, and they have disagreed (#579 counted six). This module is
the one reading the later phases move them onto. Nothing reads the tree yet:
#1919 (generated C), #1920 (JAX), #1921 (the interpreter) and #2047 (SymPy)
do, and #1922's switch table is a pass over it.

**What it reads.** The text the engine's ExprTk compiles: a rate law, a
function body, a derived parameter or an event condition, as the loaders hand
it to the engine, and the ``tfun(...)`` form a ``.net`` functions block writes.
The tree is ExprTk's own reading of that text, not a cleaned-up one, because
the text has to mean the same thing to every backend that later prints it:

* the precedence and associativity of ExprTk's parser (``exprtk.hpp``'s
  ``parse_expression``): ``or``, ``xor``, ``nor`` and ``xnor`` bind loosest,
  then ``and`` and ``nand``, then all six comparisons on one level, then
  ``+ -``, then ``* / %``, then ``^``, which is right-associative. Each binary
  level but ``^`` is left-associative, so ``a < b < c`` is ``(a < b) < c`` and
  ``a == b < 1`` is ``(a == b) < 1`` (#734);
* a unary minus takes the power to its right and nothing looser: ``-x^2`` is
  ``-(x^2)``, ``-a*b`` is ``(-a)*b`` and ``2^-x^2`` is ``2^(-(x^2))``. A unary
  plus is no operation, and the tree does not keep it;
* the lexer's joins: ``- -`` reads as ``+``, and ``+ -`` and ``- +`` as ``-``,
  whatever the white space between them (BNG2.pl writes ``time()--10``);
  ``< =``, ``> =``, ``= =`` and ``! =`` join the same way; a lone ``=`` is
  ``==`` and ``<>`` is ``!=``;
* its implicit products: ``2x``, ``2(x)``, ``x 2``, ``(x)y`` and ``(a)(b)`` are
  products, as ExprTk's commutative inserter and its bracket handling make them;
* ``(``, ``[`` and ``{`` all group, and ``c ? a : b`` is ``if(c, a, b)``;
* ``&&`` and ``||`` (BNG2.pl's spelling, which the engine turns into ``and``
  and ``or`` before ExprTk sees it) are ``and`` and ``or``. ExprTk's ``&`` and
  ``|`` are its short-circuit ``and`` and ``or``, kept apart: the value is the
  same, but ExprTk folds constants through the two differently, and a zero can
  come out with the other sign (``150 % (b | 2) * k`` is ``0`` at ``k = -2``,
  and ``150 % (b || 2) * k`` is ``-0``).

Text the engine compiles but that is no rate law is refused by name with an
:class:`ExpressionSyntaxError`: ExprTk's assignments (``:=``, ``+=``, ``<=>``,
``swap``), statements (``;``, ``var``, loops, ``switch``, ``return``), its
string operators (``in``, ``like``, ``ilike``) and its comments.

**The nodes.** One class per kind: a literal (:class:`Num`, which keeps the
text it was written as, so a printer can reproduce it), a named constant
(:class:`Const`), a model symbol (:class:`Sym`), the clock (:class:`Time`),
negation (:class:`Neg`), arithmetic (:class:`Arith`), a comparison
(:class:`Compare`), a logical operator (:class:`Logic`), the conditional
(:class:`If`), a built-in function (:class:`Func`, one class keyed by the
closed table :data:`BUILTIN_FUNCTIONS`, so ``max`` and ``min`` are n-ary and
``abs``, ``floor``, ``ln``, ``log`` and ``log10`` are each a name an emitter
dispatches on), a call to a function the model defines (:class:`Call`), a
table function in its ``.net`` form (:class:`TableFunction`), and a delayed
value (:class:`Delay`). Beside the expressions, :class:`AlgebraicEquation`
holds a constraint ``0 = g``.

``delay(x, tau)`` and algebraic equations are here for later solvers (#525,
#505; #2032, #2033). No engine runs them: ExprTk refuses ``delay`` as an
undefined name, and an emitter refuses either by name until a solver exists.

**What it does not decide.** What a name means is the model's business, not
the text's: ``x`` may be a parameter, a species' observable or a function's
value, ``x()`` is the same scalar written as a call (the engine drops the
brackets) or a zero-argument function such as a table function's
``tfun_<name>()``, and a bare ``time`` is a model's symbol where one is
declared and the clock's function otherwise. The tree keeps each as written. A
name that ExprTk reserves as an operator (``and``, ``or``, ``xor``, ``not``,
...) is a model symbol where the model declares one by that name, as the
engine reads it; pass such names as ``declared``.

**Where it lives.** In Python. Every backend phase 2 moves onto the tree but
the interpreter is a printer written in Python: the generated C, JAX, SymPy,
and #1922's pass, whose table phase 3 hands the engine as data. The
interpreter stays ExprTk, reading text this module printed (#1921), so the
interpreted and compiled right-hand sides keep agreeing to the bit and ExprTk
keeps its instrumented ``ln`` and its dual-number twin. A tree in C++ with a
Python view would make each emitter cross into C++ for every node, put each
grammar change behind a rebuild, and give the interpreter a second evaluator to
keep bit-identical with ExprTk and the generated C. ``docs/development/
expression-tree.md`` has the longer account.

**Depth.** BNG2.pl nests ``if`` hundreds deep and a sum of thousands of terms is
as deep as it is long, so nothing here recurses once per level of the tree:
the parser recurses once per bracket, and the printer, equality, hashing and
:func:`walk` use explicit stacks.
"""

from __future__ import annotations

import math
import re
import struct
import sys
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "AlgebraicEquation",
    "Arith",
    "BUILTIN_FUNCTIONS",
    "CONSTANTS",
    "Call",
    "Compare",
    "Const",
    "Delay",
    "ExpressionSyntaxError",
    "Func",
    "If",
    "Logic",
    "Neg",
    "Node",
    "Num",
    "Sym",
    "TableFunction",
    "Time",
    "parse",
    "to_exprtk",
    "walk",
]


class ExpressionSyntaxError(ValueError):
    """Text the tree cannot read: a syntax error, or ExprTk text that is no
    rate law (an assignment, a statement, a string operator), refused by
    name. ``position`` is the offset in ``text`` the reading stopped at."""

    def __init__(self, text: str, position: int, reason: str) -> None:
        self.text = text
        self.position = position
        self.reason = reason
        super().__init__(f"{reason} at offset {position} of {text!r}")


# ─── Tables ───────────────────────────────────────────────────────────────────

#: Every built-in function a rate law can call, with its least and greatest
#: number of arguments (``None``: any number from the least). ExprTk's own
#: (``exprtk.hpp``'s ``base_function_list`` and ``not``) and bngsim's
#: (``ln``, ``rint``, ``round``, ``sign``, ``tgamma`` and ``mratio``,
#: registered in ``src/expression.cpp``). ``time`` is :class:`Time`.
BUILTIN_FUNCTIONS: Mapping[str, tuple[int, int | None]] = MappingProxyType(
    {
        **{
            name: (1, 1)
            for name in (
                "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh",
                "ceil", "cos", "cosh", "cot", "csc", "deg2grad", "deg2rad",
                "erf", "erfc", "exp", "expm1", "floor", "frac", "grad2deg",
                "ln", "log", "log10", "log1p", "log2", "ncdf", "not",
                "rad2deg", "rint", "round", "sec", "sgn", "sign", "sin",
                "sinc", "sinh", "sqrt", "tan", "tanh", "tgamma", "trunc",
            )
        },
        **{
            name: (2, 2)
            for name in (
                "atan2", "equal", "hypot", "logn", "mod", "not_equal", "pow",
                "root", "roundn",
            )
        },
        **{name: (3, 3) for name in ("clamp", "iclamp", "inrange", "mratio")},
        **{name: (1, None) for name in ("avg", "mand", "max", "min", "mor", "mul", "sum")},
    }
)  # fmt: skip

#: The named constants: ExprTk's ``true`` and ``false``, and the seven the
#: engine registers (``src/expression.cpp``'s ``init_builtins``).
CONSTANTS: Mapping[str, float] = MappingProxyType(
    {
        "true": 1.0,
        "false": 0.0,
        "_pi": 3.14159265358979323846,
        "_e": 2.71828182845904523536,
        "_NA": 6.02214076e23,
        "_kB": 1.380649e-23,
        "_R": 8.314462618153241,
        "_h": 6.62607015e-34,
        "_F": 96485.33212331002,
    }
)

# ExprTk's reserved words (``exprtk.hpp``'s ``reserved_words``): its
# commutative inserter never multiplies one, and none is a name a rate law
# can read unless the model declares it. ``&`` and ``|`` are on the list too,
# and are operators below.
_RESERVED_WORDS = frozenset(
    [
        "assert",
        "break",
        "case",
        "continue",
        "const",
        "default",
        "false",
        "for",
        "if",
        "else",
        "ilike",
        "in",
        "like",
        "and",
        "nand",
        "nor",
        "not",
        "null",
        "or",
        "repeat",
        "return",
        "shl",
        "shr",
        "swap",
        "switch",
        "true",
        "until",
        "var",
        "while",
        "xnor",
        "xor",
    ]
)

# Words that are refused wherever they stand, with what they are.
_REFUSED_WORDS = {
    "assert": "ExprTk's assert statement",
    "break": "ExprTk's break statement",
    "case": "ExprTk's switch statement",
    "continue": "ExprTk's continue statement",
    "const": "ExprTk's const declaration",
    "default": "ExprTk's switch statement",
    "else": "ExprTk's if-else statement",
    "for": "ExprTk's for loop",
    "ilike": "ExprTk's string operator 'ilike'",
    "in": "ExprTk's string operator 'in'",
    "like": "ExprTk's string operator 'like'",
    "null": "ExprTk's null statement",
    "repeat": "ExprTk's repeat loop",
    "return": "ExprTk's return statement",
    "shl": "ExprTk's shift operator 'shl'",
    "shr": "ExprTk's shift operator 'shr'",
    "swap": "ExprTk's swap, an assignment",
    "switch": "ExprTk's switch statement",
    "until": "ExprTk's repeat loop",
    "var": "ExprTk's variable declaration",
    "while": "ExprTk's while loop",
}

# (left, right) precedence of each binary operator, as ``parse_expression``
# sets them: an operator is taken where its left precedence is at least the
# level being parsed, and its right operand is parsed at its right precedence.
_BINARY = {
    "or": (1, 2), "|": (1, 2), "nor": (1, 2), "xor": (1, 2), "xnor": (1, 2),
    "and": (3, 4), "&": (3, 4), "nand": (3, 4),
    "<": (5, 6), "<=": (5, 6), ">": (5, 6), ">=": (5, 6), "==": (5, 6), "!=": (5, 6),
    "+": (7, 8), "-": (7, 8),
    "*": (10, 11), "/": (10, 11), "%": (10, 11),
    "^": (12, 12),
}  # fmt: skip

# What each spelling of an operator token reads as.
_OPERATOR_SPELLING = {
    "&&": "and", "and": "and", "&": "&", "nand": "nand",
    "||": "or", "or": "or", "|": "|", "nor": "nor", "xor": "xor", "xnor": "xnor",
    "=": "==", "==": "==", "<>": "!=", "!=": "!=",
    "<": "<", "<=": "<=", ">": ">", ">=": ">=",
    "+": "+", "-": "-", "*": "*", "/": "/", "%": "%", "^": "^",
}  # fmt: skip
_LOGIC_WORDS = frozenset(("and", "nand", "or", "nor", "xor", "xnor"))
_LOGIC = _LOGIC_WORDS | {"&", "|"}
_COMPARISONS = frozenset(("<", "<=", ">", ">=", "==", "!="))
_ARITHMETIC = frozenset(("+", "-", "*", "/", "%", "^"))

# What a literal's text and a name may be: one token of ExprTk's lexer each,
# a number without its sign, and a name with a '.' only between two of its
# characters.
_NUMBER_TEXT = re.compile(r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_NAME_TEXT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")

# The precedence a printed node has, for its parent to decide on brackets: a
# binary node has its operator's left precedence, a negation 11 (its operand
# reaches over ``^`` only), and anything that prints as one unit 100.
_ATOM = 100
_NEG_LEVEL = 11


# ─── Nodes ────────────────────────────────────────────────────────────────────


class Node:
    """A node of the tree. Equality and hashing are structural and do not
    recurse, so a tree as deep as the text is long can be compared."""

    __slots__ = ()

    @property
    def children(self) -> tuple[Node, ...]:
        return ()

    def _key(self) -> tuple:
        """Everything but the children that makes this node what it is."""
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Node):
            return NotImplemented
        return _same_tree(self, other)

    def __hash__(self) -> int:
        return _tree_hash(self)


@dataclass(frozen=True, slots=True, eq=False)
class Num(Node):
    """A number literal, kept as written (``1``, ``2.0``, ``1e-3``, ``.5``): its
    value is the double the text rounds to, as both ExprTk (after the engine's
    ``exact_literals``) and a C compiler read it."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not _NUMBER_TEXT.fullmatch(self.text):
            raise ValueError(f"{self.text!r} is not a number literal (a sign is a Neg)")

    @property
    def value(self) -> float:
        return float(self.text)

    def _key(self) -> tuple:
        return (self.text,)


@dataclass(frozen=True, slots=True, eq=False)
class Const(Node):
    """A named constant: ``true``, ``false``, or one of the engine's ``_pi``,
    ``_e``, ``_NA``, ``_kB``, ``_R``, ``_h`` and ``_F``."""

    name: str

    def __post_init__(self) -> None:
        if self.name not in CONSTANTS:
            raise ValueError(f"{self.name!r} is not a named constant")

    @property
    def value(self) -> float:
        return CONSTANTS[self.name]

    def _key(self) -> tuple:
        return (self.name,)


@dataclass(frozen=True, slots=True, eq=False)
class Sym(Node):
    """A name the model resolves: a parameter, an observable, a species, a
    function's value, a rule's variable."""

    name: str

    def __post_init__(self) -> None:
        _check_name(self.name)

    def _key(self) -> tuple:
        return (self.name,)


@dataclass(frozen=True, slots=True, eq=False)
class Time(Node):
    """``time()``, the clock."""

    def _key(self) -> tuple:
        return ()


@dataclass(frozen=True, slots=True, eq=False)
class Neg(Node):
    """Unary minus."""

    operand: Node

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.operand,)

    def _key(self) -> tuple:
        return ()


@dataclass(frozen=True, slots=True, eq=False)
class Arith(Node):
    """A binary arithmetic operator: ``+ - * / % ^``. ``%`` is ExprTk's, C's
    ``fmod``; ``^`` is the power."""

    op: str
    left: Node
    right: Node

    def __post_init__(self) -> None:
        if self.op not in _ARITHMETIC:
            raise ValueError(f"{self.op!r} is not an arithmetic operator")

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)

    def _key(self) -> tuple:
        return (self.op,)


@dataclass(frozen=True, slots=True, eq=False)
class Compare(Node):
    """A comparison, 1 where it holds and 0 where it does not: ``< <= > >= ==
    !=``. ``=`` and ``<>`` are read as ``==`` and ``!=``."""

    op: str
    left: Node
    right: Node

    def __post_init__(self) -> None:
        if self.op not in _COMPARISONS:
            raise ValueError(f"{self.op!r} is not a comparison")

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)

    def _key(self) -> tuple:
        return (self.op,)


@dataclass(frozen=True, slots=True, eq=False)
class Logic(Node):
    """A logical operator, ``and``, ``or``, ``xor``, ``nand``, ``nor`` or
    ``xnor``, or ExprTk's short-circuit ``&`` and ``|``: 1 or 0, an operand
    being true where it is not 0."""

    op: str
    left: Node
    right: Node

    def __post_init__(self) -> None:
        if self.op not in _LOGIC:
            raise ValueError(f"{self.op!r} is not a logical operator")

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)

    def _key(self) -> tuple:
        return (self.op,)


@dataclass(frozen=True, slots=True, eq=False)
class If(Node):
    """``if(cond, then, otherwise)``: ``then`` where ``cond`` is not 0."""

    cond: Node
    then: Node
    otherwise: Node

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.cond, self.then, self.otherwise)

    def _key(self) -> tuple:
        return ()


@dataclass(frozen=True, slots=True, eq=False)
class Func(Node):
    """A call to a built-in function, one of :data:`BUILTIN_FUNCTIONS`."""

    name: str
    args: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_args(self.args)
        arity = BUILTIN_FUNCTIONS.get(self.name)
        if arity is None:
            raise ValueError(f"{self.name!r} is not a built-in function")
        least, most = arity
        if len(self.args) < least or (most is not None and len(self.args) > most):
            raise ValueError(f"{self.name}() takes {_arity_words(arity)}, not {len(self.args)}")

    @property
    def children(self) -> tuple[Node, ...]:
        return self.args

    def _key(self) -> tuple:
        return (self.name, len(self.args))


@dataclass(frozen=True, slots=True, eq=False)
class Call(Node):
    """A call to a function the model defines, or one it registers (a table
    function's ``tfun_<name>()``). ``name()`` with no arguments may also be a
    scalar written as a call, which the engine reads as the scalar."""

    name: str
    args: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_name(self.name)
        _check_args(self.args)

    @property
    def children(self) -> tuple[Node, ...]:
        return self.args

    def _key(self) -> tuple:
        return (self.name, len(self.args))


@dataclass(frozen=True, slots=True, eq=False)
class Delay(Node):
    """``delay(expr, lag)``: ``expr``'s value ``lag`` ago. No engine evaluates
    one yet (#525, #505)."""

    expr: Node
    lag: Node

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.expr, self.lag)

    def _key(self) -> tuple:
        return ()


@dataclass(frozen=True, slots=True, eq=False)
class TableFunction(Node):
    """A table function as a ``.net`` functions block writes it:
    ``tfun([x0, ...], [y0, ...], index)`` with its data inline, or
    ``tfun('file.tfun', index)``, either with an optional
    ``method=>"step"``. The engine's loader reads it into a table and hands
    ExprTk a call ``tfun_<name>()`` in its place.

    ``xs`` and ``ys`` keep each number as written (with its sign), ``file`` is
    the file name, ``index`` the name the table is read at as written
    (:class:`Sym`, :class:`Call` with no arguments, or :class:`Time`; ``None``
    where the text names none, which reads the clock), and ``method`` the
    interpolation as written (``None`` where the text names none, which is
    linear)."""

    index: Node | None
    file: str | None = None
    xs: tuple[str, ...] = ()
    ys: tuple[str, ...] = ()
    method: str | None = None

    def __post_init__(self) -> None:
        if (self.file is None) == (not self.xs):
            raise ValueError("a table function has a file or inline data, and not both")
        if len(self.xs) != len(self.ys):
            raise ValueError("a table function's xs and ys are of different lengths")

    @property
    def children(self) -> tuple[Node, ...]:
        return () if self.index is None else (self.index,)

    def _key(self) -> tuple:
        return (self.index is None, self.file, self.xs, self.ys, self.method)


@dataclass(frozen=True, slots=True)
class AlgebraicEquation:
    """An algebraic constraint ``0 = residual``, beside the rate laws rather
    than inside one: SBML's ``AlgebraicRule``, or an identity of an S-system or
    GMA recast. No engine solves one yet (#2032, #2033)."""

    residual: Node


def _check_name(name: object) -> None:
    if not isinstance(name, str) or not _NAME_TEXT.fullmatch(name):
        raise ValueError(f"{name!r} is not a name ExprTk reads as one")


def _check_args(args: object) -> None:
    if not isinstance(args, tuple) or not all(isinstance(a, Node) for a in args):
        raise TypeError("a call's arguments are a tuple of nodes")


def _arity_words(arity: tuple[int, int | None]) -> str:
    least, most = arity
    if most is None:
        return f"at least {least} argument{'s' if least != 1 else ''}"
    if least == most:
        return f"{least} argument{'s' if least != 1 else ''}"
    return f"{least} to {most} arguments"


# ─── Walking without recursion ────────────────────────────────────────────────


def walk(node: Node) -> Iterator[Node]:
    """Every node of the tree, parents before children, left to right."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def _fold(node: Node, combine: Callable[[Node, list], object]) -> object:
    """``combine(n, [results of n's children])`` for every node, children
    first, without recursion."""
    results: list = []
    stack: list[tuple[Node, bool]] = [(node, False)]
    while stack:
        n, expanded = stack.pop()
        kids = n.children
        if expanded or not kids:
            if kids:
                done = results[len(results) - len(kids) :]
                del results[len(results) - len(kids) :]
            else:
                done = []
            results.append(combine(n, done))
        else:
            stack.append((n, True))
            stack.extend((k, False) for k in reversed(kids))
    return results[0]


def _same_tree(a: Node, b: Node) -> bool:
    stack = [(a, b)]
    while stack:
        x, y = stack.pop()
        if x is y:
            continue
        if type(x) is not type(y) or x._key() != y._key():
            return False
        kx, ky = x.children, y.children
        if len(kx) != len(ky):
            return False
        stack.extend(zip(kx, ky, strict=True))
    return True


def _tree_hash(node: Node) -> int:
    return _fold(node, lambda n, kids: hash((type(n).__name__, n._key(), *kids)))  # type: ignore[return-value]


# ─── Lexer ────────────────────────────────────────────────────────────────────

# Token kinds.
_NUM, _ID, _STR, _OP, _EOF = "num", "id", "str", "op", "eof"

_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = frozenset(_OPEN.values())

# Two tokens ExprTk's operator joiner makes one of (``exprtk.hpp``'s
# ``operator_joiner::join``), however much white space is between them. The
# assignments are joined so that they can be refused by name.
_JOINS = {
    (":", "="): ":=", ("+", "="): "+=", ("-", "="): "-=", ("*", "="): "*=",
    ("/", "="): "/=", ("%", "="): "%=", (">", "="): ">=", ("<", "="): "<=",
    ("=", "="): "==", ("!", "="): "!=", ("<", ">"): "<>", ("<=", ">"): "<=>",
    ("+", "-"): "-", ("-", "+"): "-", ("-", "-"): "+",
}  # fmt: skip

_TWO_CHARACTER_OPERATORS = frozenset(
    ("<=", ">=", "<>", "!=", "==", ":=", "<<", ">>", "+=", "-=", "*=", "/=", "%=")
)

_REFUSED_OPERATORS = {
    ":=": "ExprTk's assignment ':='",
    "+=": "ExprTk's assignment '+='",
    "-=": "ExprTk's assignment '-='",
    "*=": "ExprTk's assignment '*='",
    "/=": "ExprTk's assignment '/='",
    "%=": "ExprTk's assignment '%='",
    "<=>": "ExprTk's swap '<=>', an assignment",
    "<<": "ExprTk's shift operator '<<'",
    ">>": "ExprTk's shift operator '>>'",
    ";": "a statement separator ';'",
    "~": "ExprTk's multi-statement block '~'",
    "!": "'!', which is not an ExprTk operator (write not(x))",
    "$": "ExprTk's special function '$'",
    "#": "a comment",
    "'": "a string, which only a table function takes",
    '"': "a string, which only a table function takes",
}


@dataclass(frozen=True, slots=True)
class _Tok:
    kind: str
    value: str
    pos: int


def _is_letter(c: str) -> bool:
    return ("a" <= c <= "z") or ("A" <= c <= "Z")


def _is_digit(c: str) -> bool:
    return "0" <= c <= "9"


def _is_word_char(c: str) -> bool:
    return _is_letter(c) or _is_digit(c) or c == "_"


def _scan(text: str) -> list[_Tok]:
    """Raw tokens: numbers, names, strings, and single-character operators
    (``&&`` and ``||`` excepted, which are one token where their characters
    touch, as the engine's text replacement finds them)."""
    toks: list[_Tok] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n\f\v":
            i += 1
            continue
        start = i
        if _is_digit(c) or (c == "." and i + 1 < n and _is_digit(text[i + 1])):
            # ExprTk's scan_number: digits and one dot, then an exponent
            # whose 'e' must be followed by a sign or a digit.
            dot = exp = False
            while i < n:
                ch = text[i]
                if ch == ".":
                    if dot or exp:
                        raise ExpressionSyntaxError(text, start, "a malformed number")
                    dot = True
                    i += 1
                elif ch in "eE":
                    if exp:
                        raise ExpressionSyntaxError(text, start, "a malformed number")
                    j = i + 1
                    if j < n and text[j] in "+-":
                        j += 1
                    if j >= n or not _is_digit(text[j]):
                        raise ExpressionSyntaxError(text, start, "a malformed number")
                    exp = True
                    i = j
                elif _is_digit(ch):
                    i += 1
                else:
                    break
            toks.append(_Tok(_NUM, text[start:i], start))
            continue
        if _is_letter(c) or c == "_":
            # ExprTk's scan_symbol, with a leading '_' (the engine's _pi and
            # the like): letters, digits, '_', and a '.' between two of them.
            i += 1
            while i < n:
                ch = text[i]
                if _is_word_char(ch) or ch == "." and i + 1 < n and _is_word_char(text[i + 1]):
                    i += 1
                else:
                    break
            toks.append(_Tok(_ID, text[start:i], start))
            continue
        if c in "'\"":
            j = text.find(c, i + 1)
            if j < 0:
                raise ExpressionSyntaxError(text, start, "a string that is never closed")
            toks.append(_Tok(_STR, text[i + 1 : j], start))
            i = j + 1
            continue
        if text.startswith(("&&", "||"), i):
            toks.append(_Tok(_OP, text[i : i + 2], start))
            i += 2
            continue
        if text.startswith(("//", "/*"), i):
            raise ExpressionSyntaxError(text, start, "a comment, which is no part of a rate law")
        # ExprTk's scan_operator reads these as one token where their
        # characters touch; the joiner below joins them across white space.
        if text.startswith("<=>", i):
            toks.append(_Tok(_OP, "<=>", start))
            i += 3
            continue
        if text[i : i + 2] in _TWO_CHARACTER_OPERATORS:
            toks.append(_Tok(_OP, text[i : i + 2], start))
            i += 2
            continue
        if c in "+-*/%^<>=!(),[]{}?:&|;~$#":
            toks.append(_Tok(_OP, c, start))
            i += 1
            continue
        raise ExpressionSyntaxError(text, start, f"the character {c!r}")
    return toks


def _join(toks: list[_Tok]) -> list[_Tok]:
    """ExprTk's operator joiner, one pass, as ``token_joiner::process_stride_2``
    makes it: a pair that joins is replaced, and the scan moves on past it, so
    ``- - -`` is ``+ -``."""
    out: list[_Tok] = []
    i, n = 0, len(toks)
    while i < n:
        if i + 1 < n:
            a, b = toks[i], toks[i + 1]
            if a.kind == _OP and b.kind == _OP and (a.value, b.value) in _JOINS:
                out.append(_Tok(_OP, _JOINS[(a.value, b.value)], a.pos))
                i += 2
                continue
        out.append(toks[i])
        i += 1
    return out


def _insert_products(toks: list[_Tok], declared: AbstractSet[str]) -> list[_Tok]:
    """ExprTk's implicit products: a ``*`` between a number and a name or an
    opening bracket, a name and a number, a closing bracket and a number or a
    name, two names, and two bracketed groups. A reserved word (``and``,
    ``if``, ...) is never multiplied, unless the model declares it."""

    def word(t: _Tok) -> bool:
        return t.kind == _ID and (t.value not in _RESERVED_WORDS or t.value in declared)

    out: list[_Tok] = []
    for t in toks:
        if out:
            p = out[-1]
            close = p.kind == _OP and p.value in _CLOSE
            if (
                (p.kind == _NUM and (word(t) or (t.kind == _OP and t.value in _OPEN)))
                or (word(p) and (t.kind == _NUM or word(t)))
                or (close and (t.kind == _NUM or word(t) or (t.kind == _OP and t.value in _OPEN)))
            ):
                out.append(_Tok(_OP, "*", t.pos))
        out.append(t)
    return out


# ─── Parser ───────────────────────────────────────────────────────────────────

# The parser recurses a few frames per bracket, per '^' and '?' (each of which
# takes its right side whole), and per sign. Python's limit is raised for the
# parse only where a text nests deeper than the limit allows, as BNG2.pl's
# nested if() do: the engine sets ExprTk's own stack depth to 4096 for them
# (expression.cpp's configure_parser).
_FRAMES_PER_LEVEL = 8


@contextmanager
def _recursion_for(toks: list[_Tok]) -> Iterator[None]:
    depth = deepest = 0
    chained = 0
    for t in toks:
        if t.kind == _OP:
            if t.value in _OPEN:
                depth += 1
                deepest = max(deepest, depth)
            elif t.value in _CLOSE:
                depth -= 1
            elif t.value in ("^", "?", "-", "+"):
                chained += 1
    need = (deepest + chained + 4) * _FRAMES_PER_LEVEL + 200
    old = sys.getrecursionlimit()
    if need > old:
        sys.setrecursionlimit(need)
    try:
        yield
    finally:
        if need > old:
            sys.setrecursionlimit(old)


class _Parser:
    def __init__(self, text: str, toks: list[_Tok], declared: AbstractSet[str]) -> None:
        self.text = text
        self.toks = toks
        self.declared = declared
        self.i = 0
        self.end = _Tok(_EOF, "", len(text))

    # Tokens.

    def peek(self, k: int = 0) -> _Tok:
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else self.end

    def take(self) -> _Tok:
        t = self.peek()
        self.i += 1
        return t

    def is_op(self, value: str, k: int = 0) -> bool:
        t = self.peek(k)
        return t.kind == _OP and t.value == value

    def expect(self, value: str) -> _Tok:
        t = self.peek()
        if not (t.kind == _OP and t.value == value):
            raise self.error(t, f"'{value}' expected, not {self.describe(t)}")
        return self.take()

    def describe(self, t: _Tok) -> str:
        if t.kind == _EOF:
            return "the end of the text"
        if t.kind == _STR:
            return f"the string {t.value!r}"
        return f"'{t.value}'"

    def error(self, t: _Tok, reason: str) -> ExpressionSyntaxError:
        return ExpressionSyntaxError(self.text, t.pos, reason)

    def refuse_if_refused(self, t: _Tok) -> None:
        if t.kind == _OP and t.value in _REFUSED_OPERATORS:
            raise self.error(t, f"{_REFUSED_OPERATORS[t.value]} is not part of a rate law")
        if t.kind == _ID and t.value in _REFUSED_WORDS and t.value not in self.declared:
            raise self.error(t, f"{_REFUSED_WORDS[t.value]} is not part of a rate law")

    def binary_operator(self, t: _Tok) -> str | None:
        """The operator ``t`` is where an operator may stand, or None."""
        if t.kind == _OP:
            return _OPERATOR_SPELLING.get(t.value)
        # A declared name never stands here: the commutative inserter has put
        # a '*' before it, as before any name that follows an operand.
        if t.kind == _ID and t.value in _LOGIC_WORDS:
            return t.value
        return None

    # Grammar.

    def parse(self) -> Node:
        node = self.expression()
        t = self.peek()
        if t.kind != _EOF:
            self.refuse_if_refused(t)
            raise self.error(t, f"{self.describe(t)} where the text should end")
        return node

    def expression(self) -> Node:
        """A whole expression: ExprTk's ``parse_expression`` at its lowest
        level, where a ternary may follow."""
        cond = self.climb(0)
        if self.is_op("?"):
            self.take()
            then = self.expression()
            self.expect(":")
            otherwise = self.expression()
            return If(cond, then, otherwise)
        return cond

    def climb(self, level: int) -> Node:
        node = self.unary()
        while True:
            t = self.peek()
            op = self.binary_operator(t)
            if op is None:
                self.refuse_if_refused(t)
                return node
            left, right = _BINARY[op]
            if left < level:
                return node
            self.take()
            rhs = self.climb(right)
            if op in _ARITHMETIC:
                node = Arith(op, node, rhs)
            elif op in _COMPARISONS:
                node = Compare(op, node, rhs)
            else:
                node = Logic(op, node, rhs)

    def unary(self) -> Node:
        t = self.peek()
        if t.kind == _OP and t.value == "-":
            # parse_branch: '-' then parse_expression(e_level11), which takes
            # a power and nothing looser.
            self.take()
            return Neg(self.climb(_NEG_LEVEL))
        if t.kind == _OP and t.value == "+":
            # '+' then parse_expression(e_level13): an operand alone.
            self.take()
            return self.climb(13)
        return self.primary()

    def primary(self) -> Node:
        t = self.take()
        if t.kind == _NUM:
            return Num(t.value)
        if t.kind == _OP and t.value in _OPEN:
            node = self.expression()
            self.expect(_OPEN[t.value])
            return node
        if t.kind == _ID:
            return self.name(t)
        self.refuse_if_refused(t)
        if t.kind == _STR:
            raise self.error(t, "a string, which only a table function takes")
        raise self.error(t, f"an operand expected, not {self.describe(t)}")

    def name(self, t: _Tok) -> Node:
        name = t.value
        call = self.is_op("(")
        if name in self.declared:
            return Call(name, self.arguments()) if call else Sym(name)
        self.refuse_if_refused(t)
        if name in CONSTANTS and not call:
            return Const(name)
        if name in _LOGIC_WORDS:
            raise self.error(t, f"the operator '{name}' where an operand should be")
        if name == "if":
            if not call:
                raise self.error(t, "if without its arguments")
            return self.conditional(t)
        if name == "tfun" and call:
            return self.table_function()
        if name == "time" and call:
            args = self.arguments()
            if args:
                raise self.error(t, "time() takes no arguments")
            return Time()
        if name == "delay" and call:
            args = self.arguments()
            if not args:
                # A model function named delay, called as .net files call one.
                return Call(name, ())
            if len(args) != 2:
                raise self.error(t, f"delay() takes 2 arguments, not {len(args)}")
            return Delay(*args)
        if name in BUILTIN_FUNCTIONS:
            if not call:
                raise self.error(t, f"the function {name} without its arguments")
            args = self.arguments()
            least, most = BUILTIN_FUNCTIONS[name]
            if len(args) < least or (most is not None and len(args) > most):
                raise self.error(
                    t,
                    f"{name}() takes {_arity_words(BUILTIN_FUNCTIONS[name])}, not {len(args)}",
                )
            return Func(name, args)
        if name in _RESERVED_WORDS:
            # not, true or false where the grammar has no place for them.
            raise self.error(t, f"the reserved word '{name}' where an operand should be")
        if call:
            return Call(name, self.arguments())
        return Sym(name)

    def arguments(self) -> tuple[Node, ...]:
        self.expect("(")
        if self.is_op(")"):
            self.take()
            return ()
        args = [self.expression()]
        while self.is_op(","):
            self.take()
            args.append(self.expression())
        self.expect(")")
        return tuple(args)

    def conditional(self, t: _Tok) -> Node:
        args = self.arguments()
        if len(args) == 1:
            # 'if (c) x; else y;', ExprTk's statement form.
            raise self.error(t, "ExprTk's if statement is not part of a rate law")
        if len(args) != 3:
            raise self.error(t, f"if() takes 3 arguments, not {len(args)}")
        return If(*args)

    # The table function's own grammar, as net_file_loader.cpp's
    # parse_tfun_expression reads it.

    def table_function(self) -> TableFunction:
        self.expect("(")
        file: str | None = None
        xs: tuple[str, ...] = ()
        ys: tuple[str, ...] = ()
        if self.peek().kind == _STR:
            file = self.take().value
        elif self.is_op("["):
            xs = self.table_data()
            self.expect(",")
            ys = self.table_data()
            if not xs or not ys:
                raise self.error(self.peek(), "a table function with no data")
            if len(xs) != len(ys):
                raise self.error(self.peek(), "a table function whose xs and ys differ in length")
        else:
            raise self.error(self.peek(), "a table function's data or file expected")
        index: Node | None = None
        method: str | None = None
        if self.is_op(","):
            self.take()
            if self.method_option():
                method = self.table_method()
            else:
                index = self.table_index()
                if self.is_op(","):
                    self.take()
                    if not self.method_option():
                        raise self.error(self.peek(), 'method=>"..." expected')
                    method = self.table_method()
        self.expect(")")
        return TableFunction(index=index, file=file, xs=xs, ys=ys, method=method)

    def table_data(self) -> tuple[str, ...]:
        self.expect("[")
        values: list[str] = []
        while not self.is_op("]"):
            sign = ""
            if self.peek().kind == _OP and self.peek().value in "+-":
                sign = "-" if self.take().value == "-" else ""
            t = self.take()
            if t.kind != _NUM:
                raise self.error(
                    t, f"a number expected in a table function's data, not {self.describe(t)}"
                )
            values.append(sign + t.value)
            if self.is_op(","):
                self.take()
            elif not self.is_op("]"):
                raise self.error(
                    self.peek(), f"',' or ']' expected, not {self.describe(self.peek())}"
                )
        self.take()
        return tuple(values)

    def method_option(self) -> bool:
        return (
            self.peek().kind == _ID
            and self.peek().value == "method"
            and self.is_op("=", 1)
            and self.is_op(">", 2)
        )

    def table_method(self) -> str:
        self.take()
        self.take()
        self.take()
        t = self.take()
        if t.kind != _STR:
            raise self.error(t, f"the method's name in quotes expected, not {self.describe(t)}")
        return t.value

    def table_index(self) -> Node:
        t = self.take()
        if t.kind != _ID:
            raise self.error(t, f"a table function's index expected, not {self.describe(t)}")
        if self.is_op("("):
            self.take()
            self.expect(")")
            return Time() if t.value == "time" else Call(t.value, ())
        return Sym(t.value)


def parse(text: str, *, declared: AbstractSet[str] = frozenset()) -> Node:
    """Read ExprTk rate-law text into a tree.

    ``declared`` names the model's own symbols that ExprTk would otherwise
    read as one of its words: a model with a parameter named ``and`` reads
    ``k*and`` as a product, as the engine does. It changes nothing for any
    other name.

    Raises :class:`ExpressionSyntaxError` for text that is not a rate law.
    """
    if not isinstance(text, str):
        raise TypeError(f"parse() reads a str, not {type(text).__name__}")
    toks = _scan(text)
    # ExprTk inserts its implicit products before it joins operators, and
    # neither step makes a token the other acts on.
    toks = _join(_insert_products(toks, declared))
    with _recursion_for(toks):
        return _Parser(text, toks, declared).parse()


# ─── Printer ──────────────────────────────────────────────────────────────────

_PRINTED_LOGIC = {
    "and": "&&", "or": "||", "&": "&", "|": "|",
    "xor": " xor ", "nand": " nand ", "nor": " nor ", "xnor": " xnor ",
}  # fmt: skip


def _level(n: Node) -> int:
    if isinstance(n, (Arith, Compare, Logic)):
        return _BINARY[n.op][0]
    if isinstance(n, Neg):
        return _NEG_LEVEL
    return _ATOM


def _bracket(text: str) -> str:
    return "(" + text + ")"


def _print_node(n: Node, kids: list[str]) -> str:
    if isinstance(n, Num):
        return n.text
    if isinstance(n, (Const, Sym)):
        return n.name
    if isinstance(n, Time):
        return "time()"
    if isinstance(n, Neg):
        # The operand reaches over a power and nothing looser. A negation
        # under it is bracketed too (its level is 11), so the text never holds
        # '--', which ExprTk would join into '+'.
        text = kids[0]
        if _level(n.operand) < 12:
            text = _bracket(text)
        return "-" + text
    if isinstance(n, Arith):
        left, right = kids
        lv = _BINARY[n.op][0]
        if n.op == "^":
            # Right-associative: the base is an operand alone.
            if _level(n.left) <= 12:
                left = _bracket(left)
            if _level(n.right) < 12:
                right = _bracket(right)
        else:
            if _level(n.left) < lv:
                left = _bracket(left)
            if _level(n.right) <= lv:
                right = _bracket(right)
        # A right operand that starts with a sign is bracketed: ExprTk joins
        # 'a--b' into 'a+b', and 'a*-b' reads less well than 'a*(-b)'.
        if right.startswith("-"):
            right = _bracket(right)
        return left + n.op + right
    if isinstance(n, (Compare, Logic)):
        left, right = kids
        lv = _BINARY[n.op][0]
        # A comparison or a logical operator under another is bracketed,
        # but for a chain of one 'and' or one 'or' to the left, so that
        # no reader (and no C printer, #734) has to know ExprTk's levels.
        if isinstance(n.left, (Compare, Logic)):
            if not (isinstance(n, Logic) and isinstance(n.left, Logic) and n.left.op == n.op):
                left = _bracket(left)
        elif _level(n.left) < lv:
            left = _bracket(left)
        if isinstance(n.right, (Compare, Logic)) or _level(n.right) <= lv or right.startswith("-"):
            right = _bracket(right)
        op = n.op if isinstance(n, Compare) else _PRINTED_LOGIC[n.op]
        return left + op + right
    if isinstance(n, If):
        return "if(" + ",".join(kids) + ")"
    if isinstance(n, (Func, Call)):
        return n.name + "(" + ",".join(kids) + ")"
    if isinstance(n, Delay):
        return "delay(" + ",".join(kids) + ")"
    if isinstance(n, TableFunction):
        parts = []
        if n.file is not None:
            quote = "'" if "'" not in n.file else '"'
            parts.append(quote + n.file + quote)
        else:
            parts.append("[" + ",".join(n.xs) + "]")
            parts.append("[" + ",".join(n.ys) + "]")
        if n.index is not None:
            parts.append(kids[0])
        if n.method is not None:
            quote = '"' if '"' not in n.method else "'"
            parts.append("method=>" + quote + n.method + quote)
        return "tfun(" + ",".join(parts) + ")"
    raise TypeError(f"not a node of the expression tree: {n!r}")


def to_exprtk(node: Node | AlgebraicEquation) -> str:
    """ExprTk text for ``node``, which :func:`parse` reads back as the same
    tree. Brackets go where ExprTk's levels need them, and around a comparison
    or a logical operator inside another; ``and`` and ``or`` are written ``&&``
    and ``||``, which no model symbol can take (expressions.md). An
    algebraic equation prints as its residual."""
    if isinstance(node, AlgebraicEquation):
        node = node.residual
    if not isinstance(node, Node):
        raise TypeError(f"not a node of the expression tree: {node!r}")
    return _fold(node, _print_node)  # type: ignore[return-value]


# ─── Value equality, bit for bit ──────────────────────────────────────────────


def same_double(a: float, b: float) -> bool:
    """Whether two doubles are the same bits, any NaN matching any NaN: the
    test the round trip's values are held to."""
    if math.isnan(a) and math.isnan(b):
        return True
    return struct.pack("<d", a) == struct.pack("<d", b)
