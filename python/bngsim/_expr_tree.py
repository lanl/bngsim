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

**Names.** What a name is, the model decides, and three readings of a text
turn on it, as the engine reads it: a model's symbol named as one of ExprTk's
words (``and``, ``exp``) is the symbol; a symbol before a bracket is a product
(``k(3)`` is ``k*3``, ExprTk's ``post_variable_process``), but ``k()`` is the
symbol, the engine dropping the brackets; and ``time()`` is the clock while a
bare ``time`` is a symbol. A symbol the engine registers under another key
(``time``, or a name ExprTk reserves) is renamed only at a word boundary, so
written against a number's digit it is ExprTk's own word: ``2time`` is twice
the clock. Pass the model's scalars as ``symbols`` to
:func:`parse`; without them every ``name(...)`` is a call. Past those three the
tree keeps a name as written, for a pass with the model in hand: ``x`` may be a
parameter, an observable or a function's value, and ``f()`` a scalar or a
registered function such as a table function's ``tfun_<name>()``.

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
as deep as it is long, so nothing here recurses: the parser, the printer,
equality, hashing and :func:`walk` all keep explicit stacks, and Python's
recursion limit is never touched. Hashing walks the whole tree on each call.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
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
    "fold",
    "fold_shared",
    "parse",
    "same_double",
    "to_exprtk",
    "walk",
    "walk_shared",
]


class ExpressionSyntaxError(ValueError):
    """Text the tree cannot read: a syntax error, or ExprTk text that is no
    rate law (an assignment, a statement, a string operator), refused by
    name. ``position`` is the offset in ``text`` the reading stopped at;
    ``call`` the name called, where a bracket after a call is refused."""

    def __init__(self, text: str, position: int, reason: str, call: str | None = None) -> None:
        self.text = text
        self.position = position
        self.reason = reason
        self.call = call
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
    symbol written as a call, which the engine reads as the symbol. A name the
    parser reads otherwise when called (``time``, ``tfun``, ``if``, a
    built-in function, ``delay`` with arguments) is a call only with no
    arguments, and ``time()`` never: it is :class:`Time`."""

    name: str
    args: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_name(self.name)
        _check_args(self.args)
        if self.name == "time" or (
            self.args
            and (
                self.name in _RESERVED_WORDS
                or self.name in BUILTIN_FUNCTIONS
                or self.name in ("delay", "tfun")
            )
        ):
            raise ValueError(f"{self.name}(...) is not a call of a model's function")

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
        for v in self.xs + self.ys:
            if not isinstance(v, str) or not _NUMBER_TEXT.fullmatch(v.removeprefix("-")):
                raise ValueError(f"{v!r} is not a number a table function's data holds")
        for text in (self.file, self.method):
            if text is not None and ("'" in text and '"' in text):
                raise ValueError(f"{text!r} holds both quotes, and no quote can enclose it")
        if not (
            self.index is None
            or isinstance(self.index, (Sym, Time))
            or (isinstance(self.index, Call) and not self.index.args)
        ):
            raise ValueError("a table function's index is a name, a name(), or time()")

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


def fold(node: Node, combine: Callable[[Node, list], object]) -> object:
    """``combine(n, [results of n's children])`` for every node, children
    first, without recursion: how a printer walks the tree (the ExprTk text
    here, the C in ``_expr_c``)."""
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


def with_children(n: Node, kids: Sequence[Node]) -> Node:
    """``n`` with ``kids`` in place of its children."""
    if not kids:
        return n
    if isinstance(n, Neg):
        return Neg(kids[0])
    if isinstance(n, Arith):
        return Arith(n.op, kids[0], kids[1])
    if isinstance(n, Compare):
        return Compare(n.op, kids[0], kids[1])
    if isinstance(n, Logic):
        return Logic(n.op, kids[0], kids[1])
    if isinstance(n, If):
        return If(kids[0], kids[1], kids[2])
    if isinstance(n, Func):
        return Func(n.name, tuple(kids))
    if isinstance(n, Call):
        return Call(n.name, tuple(kids))
    if isinstance(n, Delay):
        return Delay(kids[0], kids[1])
    if isinstance(n, TableFunction):
        return TableFunction(kids[0], n.file, n.xs, n.ys, n.method)
    raise TypeError(f"no children to put in a {type(n).__name__}")


def walk_shared(node: Node) -> Iterator[Node]:
    """Every node once, in no set order, however many places a tree made by substitution has
    it in: a tree whose parts share theirs can have more places than could be walked."""
    stack, seen = [node], {id(node)}
    while stack:
        n = stack.pop()
        yield n
        for k in n.children:
            if id(k) not in seen:
                seen.add(id(k))
                stack.append(k)


def fold_shared(node: Node, combine: Callable[[Node, list], object]) -> object:
    """:func:`fold`, with each node combined once, however many places it has in the tree:
    ``combine`` reads nothing but its arguments."""
    done: dict[int, object] = {}
    stack = [node]
    while stack:
        n = stack[-1]
        if id(n) in done:
            stack.pop()
            continue
        kids = n.children
        left = [k for k in kids if id(k) not in done]
        if left:
            stack.extend(reversed(left))
        else:
            stack.pop()
            done[id(n)] = combine(n, [done[id(k)] for k in kids])
    return done[id(node)]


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
    return fold(node, lambda n, kids: hash((type(n).__name__, n._key(), *kids)))  # type: ignore[return-value]


# ─── Lexer ────────────────────────────────────────────────────────────────────

# Token kinds.
_NUM, _ID, _STR, _OP, _EOF = "num", "id", "str", "op", "eof"

_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = frozenset(_OPEN.values())

# ExprTk's is_whitespace.
_WHITE_SPACE = frozenset(" \t\r\n\f\v\b")

# Two tokens ExprTk's operator joiner makes one of (``exprtk.hpp``'s
# ``operator_joiner::join``), however much white space is between them. It
# compares token types, and '=' and '==' are one type (e_eq), so both are
# spelled '=' here: 'a < == b' is 'a <= b'. The assignments are joined so that
# they can be refused by name.
_JOINS = {
    (":", "="): ":=", ("+", "="): "+=", ("-", "="): "-=", ("*", "="): "*=",
    ("/", "="): "/=", ("%", "="): "%=", (">", "="): ">=", ("<", "="): "<=",
    ("=", "="): "==", ("!", "="): "!=", ("<", ">"): "<>", ("<=", ">"): "<=>",
    ("+", "-"): "-", ("-", "+"): "-", ("-", "-"): "+",
}  # fmt: skip
_JOIN_TYPE = {"==": "="}

_ENGINE_CONSTANTS = frozenset(name for name in CONSTANTS if name.startswith("_"))
# What the engine registers them under: '_pi' is renamed 'u_pi'.
_CONSTANT_KEYS = frozenset("u_" + name[1:] for name in _ENGINE_CONSTANTS)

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
    """Raw tokens: numbers, names, strings, and operators, as ExprTk's
    lexer cuts them (``&&`` and ``||`` too, where their characters touch, as
    the engine's text replacement finds them)."""
    toks: list[_Tok] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in _WHITE_SPACE:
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
            if c == "_" and i > 0 and _is_digit(text[i - 1]):
                # The engine renames _pi to u_pi only after no letter, digit
                # or '_' ('3._pi' is renamed), and ExprTk takes no name that
                # starts with '_'.
                raise ExpressionSyntaxError(
                    text, start, "a name starting with '_' written against a number"
                )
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
            if a.kind == _OP and b.kind == _OP:
                key = (_JOIN_TYPE.get(a.value, a.value), _JOIN_TYPE.get(b.value, b.value))
                if key in _JOINS:
                    out.append(_Tok(_OP, _JOINS[key], a.pos))
                    i += 2
                    continue
        out.append(toks[i])
        i += 1
    return out


def _reserved_name(name: str) -> bool:
    """A name the engine reserves (``expr_compat::is_exprtk_reserved``):
    ExprTk's keywords and built-in functions, bngsim's own functions, and the
    names its constants are registered under (``u_pi``, ...). It renames a
    model symbol so named, and refuses one called as a function."""
    return name in _RESERVED_WORDS or name in BUILTIN_FUNCTIONS or name in _CONSTANT_KEYS


def _glued_word(text: str, t: _Tok, symbols: Container[str]) -> bool:
    """Whether ``t`` is a symbol of the model that ExprTk reads as its own word
    there, not as the symbol: one the engine registers under another key (a
    name ExprTk reserves, or ``time``), written against the digit of a number
    before it. The engine renames such a symbol only at a word boundary
    (``expression.cpp``'s ``remap_expression``), so ``2time`` is twice the
    clock and ``2 time`` twice the symbol, and ``2sin`` reads ExprTk's ``sin``."""
    return (
        t.kind == _ID
        and t.pos > 0
        and _is_digit(text[t.pos - 1])
        and t.value in symbols
        and (t.value == "time" or _reserved_name(t.value))
    )


def _strips(text: str, toks: list[_Tok], i: int) -> bool:
    """Whether the engine drops the empty brackets after the name at ``i``
    (``expression.cpp``'s ``strip_empty_parens``): a symbol of the model,
    written ``name()`` with nothing between the three, after no letter, digit
    or '_'. Never ``time()``, the clock's call."""
    t = toks[i]
    if i + 2 >= len(toks) or t.value == "time":
        return False
    a, b = toks[i + 1], toks[i + 2]
    return (
        a.kind == _OP
        and a.value == "("
        and a.pos == t.pos + len(t.value)
        and b.kind == _OP
        and b.value == ")"
        and b.pos == a.pos + 1
        and (t.pos == 0 or not _is_word_char(text[t.pos - 1]))
    )


class _Either:
    """Membership in either of two sets, without copying either."""

    __slots__ = ("a", "b")

    def __init__(self, a: Container[str], b: Container[str]) -> None:
        self.a = a
        self.b = b

    def __contains__(self, x: object) -> bool:
        return x in self.a or x in self.b


def _insert_products(
    text: str, toks: list[_Tok], symbols: Container[str], *, known: bool
) -> list[_Tok]:
    """ExprTk's implicit products, a ``*`` where its commutative inserter and
    its parser put one: between a number and a name or an opening bracket, a
    name and a number or a name, a closing bracket and a number or a name, and
    two bracketed groups (``post_bracket_process``); and after a model's
    symbol, before a bracket (``post_variable_process``), where ``k(3)`` is
    ``k*3``. A reserved word (``and``, ``if``, ...) is never multiplied, unless
    it is a symbol of the model. The bracket of a call is no group: what
    follows it is the parser's to refuse. ``known`` says whether the model's
    symbols were given at all."""

    def word(t: _Tok) -> bool:
        return t.kind == _ID and (
            t.value not in _RESERVED_WORDS
            or (t.value in symbols and not _glued_word(text, t, symbols))
        )

    def scalar_before(i: int) -> bool:
        """A symbol at ``i`` the engine multiplies by the bracket after it: a
        constant's key read as the constant (``2u_pi(3)``, ``_glued_word``)
        too."""
        t = toks[i]
        if _glued_word(text, t, symbols):
            return t.value in _CONSTANT_KEYS
        return (
            t.kind == _ID
            and t.value in symbols
            and t.value != "time"
            and not _reserved_name(t.value)
            and not _strips(text, toks, i)
        )

    out: list[_Tok] = []
    # Each open bracket: its kind ("group", "call", or "stripped", a call the
    # engine drops), the call's name, and where it stands in ``out``.
    stack: list[tuple[str, str, int]] = []
    closed = ""
    closed_empty_call = False
    for i, t in enumerate(toks):
        is_open = t.kind == _OP and t.value in _OPEN
        if out:
            p = out[-1]
            after_close = p.kind == _OP and p.value in _CLOSE
            if after_close and closed_empty_call and t.kind in (_ID, _NUM) and t.pos == p.pos + 1:
                # 'x()k': the engine drops the brackets of a symbol's 'x()'
                # and reads the name 'xk'. Without the model's symbols, any
                # empty call may be a symbol's.
                raise ExpressionSyntaxError(
                    text,
                    t.pos,
                    "a name or number written against an empty call, which the engine "
                    "can read as one name with it",
                )
            if (
                (p.kind == _NUM and (word(t) or is_open))
                or (word(p) and (t.kind == _NUM or word(t)))
                or (word(p) and is_open and t.value != "(")
                or (is_open and t.value == "(" and i > 0 and scalar_before(i - 1))
                or (after_close and (t.kind == _NUM or word(t)))
                or (after_close and is_open and closed in ("group", "stripped"))
            ):
                out.append(_Tok(_OP, "*", t.pos))
        if is_open:
            head = out[-1] if out else None
            if (
                t.value == "("
                and head is not None
                and head.kind == _ID
                and (head.value not in _LOGIC_WORDS or head.value in symbols)
            ):
                # A call's bracket; after 'and', 'or' and the like, a group.
                name = head.value
                stripped = name in symbols and _strips(text, toks, i - 1)
                stack.append(("stripped" if stripped else "call", name, len(out)))
            else:
                stack.append(("group", "", len(out)))
        elif t.kind == _OP and t.value in _CLOSE:
            closed, name, at = stack.pop() if stack else ("", "", -1)
            closed_empty_call = (
                (closed == "stripped" or (closed == "call" and not known))
                and at == len(out) - 1
                and name != "time"
            )
        out.append(t)
    return out


# ─── Parser ───────────────────────────────────────────────────────────────────
#
# Operator precedence by explicit stacks, so that no text, however deep, runs
# Python's own stack: a frame per bracket, argument list and ternary branch
# being read, each holding its operands and its pending operators. An operator
# is pending with its right precedence; one with left precedence L arriving
# first reduces every pending operator whose right precedence is above L,
# which is ExprTk's parse_expression, where the right operand of an operator of
# right precedence R takes every operator of left precedence R or more.

_TOP, _GROUP, _ARGS, _THEN, _ELSE = "top", "group", "args", "then", "else"


class _Frame:
    __slots__ = ("args", "close", "cond", "head", "kind", "operands", "ops", "then", "want")

    def __init__(self, kind: str, close: str = "", head: _Tok | None = None) -> None:
        self.kind = kind
        self.close = close
        self.head = head
        self.cond: Node | None = None
        self.then: Node | None = None
        self.operands: list[Node] = []
        # (right precedence, operator, its token): "-" and "+" before an
        # operand are "neg" and "pos".
        self.ops: list[tuple[int, str, _Tok]] = []
        self.args: list[Node] = []
        self.want = True  # an operand next, not an operator


def _reduce(f: _Frame) -> None:
    _, op, _tok = f.ops.pop()
    if op == "neg":
        f.operands.append(Neg(f.operands.pop()))
    elif op == "pos":
        pass
    else:
        right = f.operands.pop()
        left = f.operands.pop()
        if op in _ARITHMETIC:
            f.operands.append(Arith(op, left, right))
        elif op in _COMPARISONS:
            f.operands.append(Compare(op, left, right))
        else:
            f.operands.append(Logic(op, left, right))


def _finish(f: _Frame) -> Node:
    while f.ops:
        _reduce(f)
    (node,) = f.operands
    f.operands.clear()
    return node


class _Parser:
    def __init__(self, text: str, toks: list[_Tok], symbols: Container[str]) -> None:
        self.text = text
        self.toks = toks
        self.symbols = symbols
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
        if t.kind == _ID and t.value in _REFUSED_WORDS and t.value not in self.symbols:
            raise self.error(t, f"{_REFUSED_WORDS[t.value]} is not part of a rate law")

    def binary_operator(self, t: _Tok) -> str | None:
        """The operator ``t`` is where an operator may stand, or None. A
        symbol of the model never stands here: the product inserter has put a
        '*' before it, as before any name that follows an operand."""
        if t.kind == _OP:
            return _OPERATOR_SPELLING.get(t.value)
        if t.kind == _ID and t.value in _LOGIC_WORDS:
            return t.value
        return None

    # Grammar.

    def parse(self) -> Node:
        frames = [_Frame(_TOP)]
        while True:
            f = frames[-1]
            t = self.peek()
            if f.want:
                self.operand(frames, f, t)
                continue
            op = self.binary_operator(t)
            if op is not None:
                self.take()
                left, right = _BINARY[op]
                while f.ops and f.ops[-1][0] > left:
                    _reduce(f)
                f.ops.append((right, op, t))
                f.want = True
                continue
            if t.kind == _OP and t.value == "?":
                # ExprTk's ternary, at the lowest level of what is being read.
                self.take()
                then = _Frame(_THEN)
                then.cond = _finish(f)
                frames.append(then)
                continue
            if f.kind == _THEN:
                if not self.is_op(":"):
                    self.refuse_if_refused(t)
                    raise self.error(t, f"':' expected, not {self.describe(t)}")
                self.take()
                frames.pop()
                otherwise = _Frame(_ELSE)
                otherwise.cond, otherwise.then = f.cond, _finish(f)
                frames.append(otherwise)
                continue
            if f.kind == _ELSE:
                # Ends where the text can go no further; what ends it is the
                # enclosing frame's to read.
                frames.pop()
                assert f.cond is not None and f.then is not None
                self.place(frames[-1], If(f.cond, f.then, _finish(f)))
                continue
            if f.kind == _GROUP:
                if not self.is_op(f.close):
                    self.refuse_if_refused(t)
                    raise self.error(t, f"'{f.close}' expected, not {self.describe(t)}")
                self.take()
                frames.pop()
                self.place(frames[-1], _finish(f))
                continue
            if f.kind == _ARGS:
                if self.is_op(","):
                    self.take()
                    f.args.append(_finish(f))
                    f.want = True
                    continue
                if not self.is_op(")"):
                    self.refuse_if_refused(t)
                    raise self.error(t, f"',' or ')' expected, not {self.describe(t)}")
                self.take()
                f.args.append(_finish(f))
                frames.pop()
                assert f.head is not None
                self.place(frames[-1], self.called(f.head, tuple(f.args)))
                continue
            if t.kind != _EOF:
                self.refuse_if_refused(t)
                raise self.error(t, f"{self.describe(t)} where the text should end")
            return _finish(f)

    def place(self, f: _Frame, node: Node) -> None:
        f.operands.append(node)
        f.want = False

    def operand(self, frames: list[_Frame], f: _Frame, t: _Tok) -> None:
        if t.kind == _OP and t.value == "-":
            # parse_branch: '-' then parse_expression(e_level11), which takes
            # a power and nothing looser.
            self.take()
            f.ops.append((_NEG_LEVEL, "neg", t))
            return
        if t.kind == _OP and t.value == "+":
            # '+' then parse_expression(e_level13): an operand alone.
            self.take()
            f.ops.append((13, "pos", t))
            return
        if t.kind == _NUM:
            self.take()
            self.place(f, Num(t.value))
            return
        if t.kind == _OP and t.value in _OPEN:
            self.take()
            frames.append(_Frame(_GROUP, close=_OPEN[t.value]))
            return
        if t.kind == _ID:
            self.take()
            node = self.name(t)
            if isinstance(node, _Frame):
                frames.append(node)
            else:
                self.place(f, node)
            return
        self.refuse_if_refused(t)
        if t.kind == _STR:
            raise self.error(t, "a string, which only a table function takes")
        raise self.error(t, f"an operand expected, not {self.describe(t)}")

    def name(self, t: _Tok) -> Node | _Frame:
        name = t.value
        call = self.is_op("(")
        if name in _ENGINE_CONSTANTS:
            # The engine's constants: no model can declare one, and '_pi()' is
            # the constant, the engine dropping the brackets.
            if call:
                if not _strips(self.text, self.toks, self.i - 1):
                    raise self.error(t, f"the constant {name} called as a function")
                self.take()
                self.take()
            return Const(name)
        if call and name == "time":
            # The clock, even in a model with a symbol named time (#776).
            self.take()
            if not self.is_op(")"):
                raise self.error(t, "time() takes no arguments")
            self.take()
            return self.after_call(t, Time())
        if call and name == "tfun" and name not in self.symbols:
            return self.after_call(t, self.table_function())
        glued = _glued_word(self.text, t, self.symbols)
        if glued:
            # ExprTk's own word, not the model's symbol (_glued_word): the
            # clock, a constant's key, or a built-in function called, which
            # the reading below takes. Any other is a word with no place here.
            if name == "time" and not call:
                return Time()
            if name in _CONSTANT_KEYS and not call:
                return Const("_" + name[2:])
            if not (call and (name in BUILTIN_FUNCTIONS or name in ("if", "not"))):
                raise self.error(
                    t,
                    f"the name {name!r} written against a number, which the engine reads "
                    "as ExprTk's own word there, not as the model's symbol",
                )
        if name in self.symbols and not glued:
            if not call:
                return Sym(name)
            # The product inserter put a '*' between a symbol and a bracket,
            # unless the engine drops the brackets ('x()', the symbol) or the
            # symbol has a name ExprTk reserves.
            if _strips(self.text, self.toks, self.i - 1):
                self.take()
                self.take()
                return Call(name, ())
            raise self.error(
                t, f"the model's symbol {name!r} called as a function, which the engine refuses"
            )
        if not glued:
            self.refuse_if_refused(t)
        if name in CONSTANTS and not call:
            return Const(name)
        if name in _LOGIC_WORDS:
            raise self.error(t, f"the operator '{name}' where an operand should be")
        if name in BUILTIN_FUNCTIONS and not call:
            raise self.error(t, f"the function {name} without its arguments")
        if name in _RESERVED_WORDS and name not in ("if", "not"):
            # true or false called, or a word the grammar has no place for.
            raise self.error(t, f"the reserved word '{name}' where an operand should be")
        if name == "if" and not call:
            raise self.error(t, "if without its arguments")
        if not call:
            return Sym(name)
        self.take()
        if self.is_op(")"):
            self.take()
            return self.called(t, ())
        return _Frame(_ARGS, head=t)

    def called(self, head: _Tok, args: tuple[Node, ...]) -> Node:
        name = head.value
        if name == "if":
            if len(args) == 1:
                # 'if (c) x; else y;', ExprTk's statement form.
                raise self.error(head, "ExprTk's if statement is not part of a rate law")
            if len(args) != 3:
                raise self.error(head, f"if() takes 3 arguments, not {len(args)}")
            node: Node = If(*args)
        elif name == "delay" and args:
            if len(args) != 2:
                raise self.error(head, f"delay() takes 2 arguments, not {len(args)}")
            node = Delay(*args)
        elif name in BUILTIN_FUNCTIONS:
            least, most = BUILTIN_FUNCTIONS[name]
            if len(args) < least or (most is not None and len(args) > most):
                raise self.error(
                    head,
                    f"{name}() takes {_arity_words(BUILTIN_FUNCTIONS[name])}, not {len(args)}",
                )
            node = Func(name, args)
        else:
            # A function the model defines, or 'delay()', one so named.
            node = Call(name, args)
        return self.after_call(head, node)

    def after_call(self, head: _Tok, node: Node) -> Node:
        t = self.peek()
        if t.kind == _OP and t.value in _OPEN:
            # expression.cpp's call_before_bracket (#1415): ExprTk would keep
            # only what the bracket holds.
            call = self.text[head.pos : t.pos].rstrip()
            raise ExpressionSyntaxError(
                self.text,
                t.pos,
                f"a bracket right after the call to {head.value}: the call '{call}' is not "
                "multiplied by the bracket after it. ExprTk reads the bracket as a second "
                "statement, and the value would be that statement's alone, which drops the "
                "call and everything before it. BioNetGen rejects it as a syntax error. "
                f"Write the product with '*': '{call}*(...)'",
                call=head.value,
            )
        return node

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
        try:
            return TableFunction(index=index, file=file, xs=xs, ys=ys, method=method)
        except ValueError as e:
            raise self.error(self.peek(), str(e)) from None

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


def parse(text: str, *, symbols: Container[str] | None = None) -> Node:
    """Read ExprTk rate-law text into a tree.

    ``symbols`` names the model's scalars (parameters, observables, the
    values of its functions), for the three places where the engine's reading
    of a text turns on them:

    * a symbol ExprTk would read as one of its words is the symbol: in a model
      with a parameter named ``and``, ``k*and`` is a product;
    * a symbol before a bracket is multiplied by it, ``k(3)`` being ``k*3``,
      except written ``k()``, which is the symbol; and a symbol whose name
      ExprTk reserves (``exp``, ``max``, ``if``) cannot be called;
    * ``time()`` is the clock, and a bare ``time`` is the model's symbol.

    The parser only asks whether a name is among them, so any container
    does, and it is not copied: the interpreter's printer passes a view of
    the engine's own names (:mod:`bngsim._expr_engine`).

    Without them (``None``, which is not the empty set of a model that has
    none) every ``name(...)`` is a call, every word ExprTk reserves is
    ExprTk's, and an empty call written against a name or a number (``f()k``)
    is refused, since ``f`` may be a symbol whose brackets the engine drops.
    The engine's constants (``_pi`` and the rest) are always the constants.

    Raises :class:`ExpressionSyntaxError` for text that is not a rate law.
    """
    if not isinstance(text, str):
        raise TypeError(f"parse() reads a str, not {type(text).__name__}")
    toks = _scan(text)
    # ExprTk inserts its implicit products before it joins operators, and
    # neither step makes a token the other acts on.
    # The engine's constants are scalars of every model: '_pi(2)' is '_pi*2'.
    known: Container[str] = symbols if symbols is not None else frozenset()
    # Neither a copy of the symbols nor 'known | _ENGINE_CONSTANTS': codegen
    # parses every function body of a model against one set of symbols, which
    # a genome-scale model holds hundreds of thousands of, and a copy per body
    # was quadratic (the translator's GH #161).
    scalars = _Either(known, _ENGINE_CONSTANTS)
    toks = _join(_insert_products(text, toks, scalars, known=symbols is not None))
    return _Parser(text, toks, known).parse()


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


def _print_node(n: Node, kids: list[str], logic: Mapping[str, str] = _PRINTED_LOGIC) -> str:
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
        op = n.op if isinstance(n, Compare) else logic[n.op]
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


def _print_bracketed(n: Node, kids: list[str]) -> str:
    if isinstance(n, Neg):
        return "(-" + kids[0] + ")"
    if isinstance(n, (Arith, Compare)):
        return "(" + kids[0] + n.op + kids[1] + ")"
    if isinstance(n, Logic):
        return "(" + kids[0] + _PRINTED_LOGIC[n.op] + kids[1] + ")"
    return _print_node(n, kids)


def to_exprtk(node: Node | AlgebraicEquation, *, bracket_all: bool = False) -> str:
    """ExprTk text for ``node``. Brackets go where ExprTk's levels need them,
    and around a comparison or a logical operator inside another; ``and`` and
    ``or`` are written ``&&`` and ``||``, which no model symbol can take
    (expressions.md). An algebraic equation prints as its residual.

    :func:`parse` reads the text back as the same tree, given as ``symbols``
    the names of the tree's :class:`Sym` nodes that ExprTk would read as its
    own (``and``, ``exp``, ``true``) and no other, where none of them is also a
    name the tree calls (a :class:`Func`'s, ``if``) or writes as an operator:
    a model with a symbol named ``xor``, ``nand``, ``nor`` or ``xnor`` reads
    that operator, printed as the word, as the symbol, and a :class:`Call`
    with arguments to one of its symbols as a product.

    ``bracket_all`` brackets every operator, so that the text's shape does not
    rest on the precedence table the parser and this printer share: the tests'
    second reading of a tree."""
    if isinstance(node, AlgebraicEquation):
        node = node.residual
    if not isinstance(node, Node):
        raise TypeError(f"not a node of the expression tree: {node!r}")
    return fold(node, _print_bracketed if bracket_all else _print_node)  # type: ignore[return-value]


# ─── Value equality, bit for bit ──────────────────────────────────────────────


def same_double(a: float, b: float) -> bool:
    """Whether two doubles are the same bits, any NaN matching any NaN: the
    test the round trip's values are held to."""
    if math.isnan(a) and math.isnan(b):
        return True
    return struct.pack("<d", a) == struct.pack("<d", b)
