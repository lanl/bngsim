"""The quotients of a model's right-hand side that a run can step across a
pole of (issue #1339).

A rate law with a denominator over the state, ``k*X/(1 + X)``, has a pole
where the denominator is 0. A trajectory carried to it ends there: the
derivative is unbounded, and the solution does not go on. CVODE need not land
on the pole to pass it. Its steps straddle it, from a state where ``1 + X`` is
small and positive to one where it is negative, where the law is finite again
and of the other sign, and from there the run follows a branch of the ODE the
solution never reaches. Nothing it evaluates is non-finite, so nothing that
waits for a non-finite value (the GH #135 clamp, #1354's refusal at a pole a
run lands on) sees it, and the run returned X = -6.5e16, or +2.0e26, with no
error.

This module lists, for the engine, each quotient ``N/D`` that the right-hand
side evaluates and whose denominator reads the state, with the rate laws that
read it. The engine watches the sign of each ``D`` at the end of each step
CVODE accepts. Where ``D`` changes sign, it finds where on the step ``D`` is 0
and asks whether a rate law that reads the quotient grows without bound as the
state nears that point. If one does, a pole lay on the trajectory, and the run
is refused there. If none does, the zero is no pole of the right-hand side
and the run goes on: a numerator that is 0 there too, as in a gating rate
``(V + 55)/(1 - exp(-(V + 55)/10))``; a factor outside the quotient that is,
as in ``k*S*(1 - P/(S*Keq))``; a quotient inside a denominator, as in
``1/(1 + (K/S)^2)``, where the law tends to 0.

**What is a quotient.** ``a / b``, and a power ``b^e`` or ``pow(b, e)`` whose
exponent reads no state and is a negative odd integer at the model's values,
read as ``1 / b^-e``: an even one keeps its sign across ``b = 0``, and a
fractional one has no value below it, which the engine's non-finite handling
already refuses. The exponent is read once, where the quotients are listed (a
model's first ODE run, or ``Model.prepare_pole_guards``): a ``set_param`` that
makes it odd later leaves that power unwatched. Functions are followed to their
bodies, through any number of other functions.

**A quotient in a branch** of an ``if`` (a ``piecewise``) is listed with the
conditions it is read under (issue #2248), where each is a truth the engine's
programs say: a comparison of two values (``< <= > >= == !=``) or an ``and``,
``or`` or ``not`` of those. Its denominator's zero is a pole only where the branch is
the one taken. The rate law is read with that ``if`` as written, and under a
gate on each factor beside the quotient that holds an ``if`` or a comparison
(``(time < 5)*k*X/(1 + X)``), so it grows without bound there only then; and
the numerator the engine is given is 0 wherever a condition fails, for where
it reads the numerator in a rate's place. A condition that turns exactly where the denominator is 0
(``if(X > -1, k*X/(1 + X), 0)``) leaves a run that the other branch holds at
the pole unrefused. Not listed: a quotient under a value read as a truth
(``if(X, a, b)``); one inside a condition, a comparison or a logical operator;
one whose denominator has an ``if`` or a comparison in it that the state or the
time decides, which jumps where the engine looks for a zero by a change of
sign; and, where a chain of
functions each read the next in both branches of an ``if``, those past the
first _MAX_REACHED ways a rate reaches them.

**On the held engine** (issue #2060) a rate law is read in the held copy
(``bngsim._held``), where each comparison is a branch slot: a parameter that is
1 or 0, and changes only at a crossing, where the run starts again and the
watch with it. A slot is a truth as its comparison is, and ``if(X, a, b)`` has
one too. A denominator with an ``if`` or a ``max`` in it jumps nowhere between
two crossings, so it is watched there.

**What the engine reads.** Each ``N`` and ``D`` is a program for a stack
machine over the state, the observables, the parameters (their values at
each evaluation, so a ``set_param`` between runs moves them) and the time,
and the operations ``+ - * / ^``, negation, ``exp``, ``ln``/``log``, ``sqrt``,
``abs``, ``sin``, ``cos``, ``min`` and ``max``, and in a rate law the orderings,
``and``, ``or``, ``not`` and ``if``. The time is read where the
state is: at the end of each step, and at each point on a step where the
engine looks for a denominator's zero, as far along the step's time as along
its state. ``1/(2 - time*X)`` is watched as ``1/(2 - T*X)`` over a clock
species ``T`` with ``T' = 1`` is. A quotient whose ``N`` or ``D`` reads
anything else (a table function, a rate ``rate_of__X``, a function with
arguments) is not listed, nor is one whose ``D`` reads no state: a pole in
the time alone, ``1/(time - 5)``, is not watched. Neither is a
Michaelis-Menten rate law's own quotient: its free substrate is no
expression a model writes. A rate law is read the same way; one that reads an
``if`` or a comparison, or a function that is no operation above (a stimulus,
a time course by ``tanh``, a table function) is read without each term and
factor that reads no listed quotient, which is finite where a denominator is 0
(``_Model.rate_program``).

**What it costs.** A quotient the engine can show keeps its sign wherever
every species it reads is at or above 0 (``Km + S``, ``1 + X``, with ``Km > 0``)
is not evaluated while they are; only a species a step takes below 0 arms it.
Others (``K - S``) are evaluated at a step that leaves a box about an earlier
state that they are shown to keep their sign in, and at each step where none
is shown. A denominator that reads the time has the time in its box, which a
run leaves as it goes on: it is read more often than one over the state alone.
The engine decides which is which at the start of each run, from the
parameters' values then (cvode_simulator.cpp, ``pole_watch_prime``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from bngsim._expr_tree import (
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
    with_children,
)

# The operations of a guard's program, as include/bngsim/types.hpp
# PoleGuardOp::Kind numbers them.
(
    _CONST,
    _OBSERVABLE,
    _SPECIES,
    _PARAM,
    _ADD,
    _SUB,
    _MUL,
    _DIV,
    _POW,
    _NEG,
    _EXP,
    _LOG,
    _SQRT,
    _ABS,
    _MIN,
    _MAX,
    _TIME,
    _SIN,
    _COS,
    _GT,
    _GE,
    _GATE,
) = range(22)

_BINARY = {"+": _ADD, "-": _SUB, "*": _MUL, "/": _DIV, "^": _POW}
_UNARY = {
    "exp": _EXP,
    "ln": _LOG,
    "log": _LOG,
    "sqrt": _SQRT,
    "abs": _ABS,
    "sin": _SIN,
    "cos": _COS,
}
_ONE_OPERAND = frozenset((_NEG, *_UNARY.values()))
_FOLDED = {"min": _MIN, "max": _MAX}

# Comparisons as the two the engine has: (operation, whether the sides swap).
_COMPARE = {">": (_GT, False), ">=": (_GE, False), "<": (_GT, True), "<=": (_GE, True)}
_EQUALITY = ("==", "!=")
_AND = ("and", "&")
_OR = ("or", "|")
_ONE = ((_CONST, 0, 1.0),)

# A program longer than this is not listed: a chain of functions each reading
# the next twice writes out to 2^depth operations.
_MAX_PROGRAM = 4096

# The ways one rate reaches its functions inside a branch, each a function
# under one set of conditions, that are followed: an ``if`` in each of a chain
# of functions doubles them, and each is a guard that carries the rate. Past
# this many the rest are not listed. A function read under no condition is
# always followed.
_MAX_REACHED = 64

# Built-ins whose arguments decide a truth, not a value the rate is
# continuous in, and are not walked for quotients, as a condition is not.
_TRUTH_FUNCTIONS = frozenset(("not", "equal", "not_equal", "inrange", "mand", "mor"))


Program = tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class PoleGuard:
    """One quotient: where it was found (``owner``, the function it is in as
    the refusal names it: ``'R1'``, or ``the rate rule for 'X'``), its text
    and its denominator's, its two programs, each a tuple of
    ``(kind, index, value)`` operations, and the rate of each reaction or
    rate rule that reads it as a program (``_Model.rate_program``; ``()``
    for one that is no program)."""

    owner: str
    text: str
    denominator_text: str
    numerator: Program
    denominator: Program
    rates: tuple[Program, ...] = ()

    def as_spec(self) -> tuple:
        """The form ``NetworkModel.set_pole_guards`` takes."""
        return (
            list(self.numerator),
            list(self.denominator),
            self.owner,
            self.text,
            self.denominator_text,
            [list(r) for r in self.rates],
        )


_DROPPED = object()  # _Model._reading: no program, and no watched quotient read


class _Model:
    """The names a model's expressions read, as the engine resolves them:
    a function's value over an observable's, over a parameter's (codegen's
    order, ``_codegen._c_names``)."""

    def __init__(self, data: Mapping, branches: Mapping[str, Node] | None = None) -> None:
        #: What each branch slot of a held copy stands for (pole_guards).
        self.branches = dict(branches or {})
        self.functions = {f["name"]: f["expression"] for f in data["functions"]}
        self.observables = {o["name"]: i for i, o in enumerate(data["observables"])}
        self.parameters = {p["name"]: i for i, p in enumerate(data["parameters"])}
        self.values = {p["name"]: float(p["value"]) for p in data["parameters"]}
        self.scalars = frozenset(
            [*self.parameters, *self.observables, *self.functions]
            + [s["name"] for s in data["species"]]
        )
        self._trees: dict[str, Node | None] = {}
        self._programs: dict[str, tuple | None] = {}
        self._compiling: set[str] = set()

    def tree(self, name: str) -> Node | None:
        """The parsed body of function ``name``; None where it does not parse."""
        if name not in self._trees:
            try:
                self._trees[name] = parse(self.functions[name], symbols=self.scalars)
            except (ExpressionSyntaxError, ValueError, TypeError):
                self._trees[name] = None
        return self._trees[name]

    def function_named(self, n: Node) -> str | None:
        """The function ``n`` reads, where it is a name of one (``f`` or ``f()``)."""
        if isinstance(n, Sym) and n.name in self.functions:
            return n.name
        if isinstance(n, Call) and not n.args and n.name in self.functions:
            return n.name
        return None

    def function_program(self, name: str) -> tuple | None:
        """Function ``name``'s body as a program; None where it is no program."""
        if name in self._programs:
            return self._programs[name]
        if name in self._compiling:
            return None  # a cycle: no model the engine runs has one
        tree = self.tree(name)
        self._compiling.add(name)
        try:
            program = None if tree is None else self.program(tree)
        finally:
            self._compiling.discard(name)
        self._programs[name] = program
        return program

    def program(self, node: Node) -> tuple | None:
        """``node`` as a program over the state, the observables, the
        parameters and the time, functions written out; None where it reads
        anything else or writes out past _MAX_PROGRAM."""

        def combine(n: Node, kids: list) -> tuple | None:
            if any(k is None for k in kids):
                return None
            fn = self.function_named(n)
            if fn is not None:
                return self.function_program(fn)
            if isinstance(n, Num):
                return ((_CONST, 0, n.value),)
            if isinstance(n, Const):
                return ((_CONST, 0, n.value),)
            if isinstance(n, Time) or (
                isinstance(n, Sym) and n.name == "time" and n.name not in self.scalars
            ):
                return ((_TIME, 0, 0.0),)
            if isinstance(n, Sym):
                if n.name in self.observables:
                    return ((_OBSERVABLE, self.observables[n.name], 0.0),)
                if n.name in self.parameters:
                    return ((_PARAM, self.parameters[n.name], 0.0),)
                return None
            if isinstance(n, Neg):
                out = kids[0] + ((_NEG, 0, 0.0),)
            elif isinstance(n, Arith) and n.op in _BINARY:
                out = kids[0] + kids[1] + ((_BINARY[n.op], 0, 0.0),)
            elif isinstance(n, Func) and n.name in _UNARY:
                out = kids[0] + ((_UNARY[n.name], 0, 0.0),)
            elif isinstance(n, Func) and n.name == "pow":
                out = kids[0] + kids[1] + ((_POW, 0, 0.0),)
            elif isinstance(n, Func) and n.name in _FOLDED:
                op = ((_FOLDED[n.name], 0, 0.0),)
                out = kids[0]
                for k in kids[1:]:
                    out = out + k + op
            elif not self.is_truth(n) and not (isinstance(n, If) and self.is_truth(n.cond)):
                return None
            elif isinstance(n, Compare) and n.op in _EQUALITY:
                # Equal is at or above both ways (the engine compares the two
                # doubles, as these do).
                ge = ((_GE, 0, 0.0),)
                out = kids[0] + kids[1] + ge + kids[1] + kids[0] + ge + ((_MUL, 0, 0.0),)
                if n.op == "!=":
                    out = _not(out)
            elif isinstance(n, Compare):
                kind, swap = _COMPARE[n.op]
                a, b = (kids[1], kids[0]) if swap else (kids[0], kids[1])
                out = a + b + ((kind, 0, 0.0),)
            elif isinstance(n, Logic):
                # Of two truths, each 1 or 0: both is their product, either
                # their larger.
                out = kids[0] + kids[1] + ((_MUL if n.op in _AND else _MAX, 0, 0.0),)
            elif isinstance(n, Func):
                out = _not(kids[0])
            else:
                # if(c, a, b): a where c holds and b where it does not, the
                # branch not taken left unread (PoleGuardOp::Gate).
                gate = ((_GATE, 0, 0.0),)
                out = kids[0] + kids[1] + gate + _not(kids[0]) + kids[2] + gate + ((_ADD, 0, 0.0),)
            return out if len(out) <= _MAX_PROGRAM else None

        try:
            return fold(node, combine)  # type: ignore[return-value]
        except RecursionError:
            return None

    def watches(self, node: Node) -> bool:
        """Whether ``node`` reads, anywhere in it (functions written out), a
        quotient whose denominator is a program that reads the state. One whose
        denominator also reads the time, ``sin`` or ``cos`` counts where a
        guard is listed for it (_quotients): outside a comparison, a logical
        operator and an ``if`` whose condition is no truth the engine reads.
        Inside one it does not: no guard is listed for it, and counted, it kept
        the rest of the rate from being read, where that part is otherwise
        dropped as a stimulus is. Nor does one whose denominator has an ``if``
        in it, though a guard may be listed for it (_plain), for the same
        reason."""
        stack: list[tuple[Node, bool]] = [(node, False)]
        seen: set[tuple[str, bool]] = set()
        while stack:
            n, unlisted = stack.pop()
            fn = self.function_named(n)
            if fn is not None:
                if (fn, unlisted) not in seen:
                    seen.add((fn, unlisted))
                    tree = self.tree(fn)
                    if tree is None:
                        return True  # unread: count it as one
                    stack.append((tree, unlisted))
                continue
            denominator = None
            if isinstance(n, Arith) and n.op == "/":
                denominator = n.right
            elif (isinstance(n, Arith) and n.op == "^") or (
                isinstance(n, Func) and n.name == "pow"
            ):
                base, exponent = n.children
                if _odd_negative_integer(self.constant(exponent)):
                    denominator = base
            if denominator is not None:
                d = self.program(denominator)
                if (
                    d is not None
                    and not _decides(d)
                    and _reads_state(d)
                    and not (unlisted and _reads_clock(d))
                ):
                    return True
            if isinstance(n, If) and not unlisted and self._truth(n.cond) is not None:
                stack.append((n.cond, True))
                stack.extend(((n.then, False), (n.otherwise, False)))
                continue
            inside = (
                unlisted
                or isinstance(n, (If, Compare, Logic, TableFunction, Delay))
                or (isinstance(n, Func) and n.name in _TRUTH_FUNCTIONS)
            )
            stack.extend((child, inside) for child in n.children)
        return False

    def _truth(self, cond: Node) -> tuple | None:
        """An ``if``'s condition as a program that is 1 or 0; None where it is
        no truth the engine reads (is_truth) or no program."""
        return self.program(cond) if self.is_truth(cond) else None

    def is_truth(self, n: Node) -> bool:
        """Whether ``n`` is a truth the engine's program can say, 1 or 0: a
        comparison of two values, a held copy's branch slot that stands for
        one, and ``and``, ``or`` and ``not`` of those. A value read as a truth
        (``if(X, a, b)``) is not."""
        stack = [n]
        while stack:
            m = stack.pop()
            if isinstance(m, Compare) and (m.op in _COMPARE or m.op in _EQUALITY):
                continue
            if isinstance(m, Sym) and isinstance(self.branches.get(m.name), Compare):
                continue
            if isinstance(m, Logic) and m.op in _AND + _OR:
                stack.extend(m.children)
            elif isinstance(m, Func) and m.name == "not" and len(m.args) == 1:
                stack.append(m.args[0])
            else:
                return False
        return True

    def text(self, node: Node) -> str:
        """``node`` as a refusal names it: with what each branch slot stands
        for in its place."""
        if not self.branches:
            return to_exprtk(node)

        def put(n: Node, kids: list) -> Node:
            if isinstance(n, Sym):
                return self.branches.get(n.name, n)
            return with_children(n, kids)

        return to_exprtk(fold(node, put))  # type: ignore[arg-type]

    def rate_program(self, node: Node) -> tuple | None:
        """A rate ``node`` as the engine reads it for a pole: its program
        where that is continuous in what it reads; otherwise the program of
        what is left of it once each term and factor that reads no watched
        quotient and is no such program is dropped (a stimulus
        ``piecewise(8, time < 40, 5)``, a time course ``1 + 0.5*tanh(time)``).
        Those are finite where a quotient's denominator is 0, so the rest grows
        without bound there where the rate does; and a stimulus that jumps
        beside the zero, left in, is a rate that neither grows nor holds. An
        ``if`` that holds a watched quotient is read as written. Where what is
        left is too long (two long tables beside a quotient), it is read with
        no gate for a dropped factor (_joined). None where a watched quotient
        is read in some other way that is no program."""
        out = self._reading(node)
        if not isinstance(out, tuple) or len(out) > _MAX_PROGRAM:
            out = self._reading(node, lean=True)
        return out if isinstance(out, tuple) and len(out) <= _MAX_PROGRAM else None

    def _reading(self, node: Node, lean: bool = False) -> tuple | object | None:
        """rate_program's program for ``node``, _DROPPED where it reads no
        watched quotient and is no program continuous in what it reads;
        ``lean``, with no gate for a factor so dropped (_joined)."""
        program = self.program(node)
        if program is not None and _plain(program):
            return program
        if not self.watches(node):
            return _DROPPED
        fn = self.function_named(node)
        if fn is not None:
            tree = self.tree(fn)
            if tree is None or fn in self._compiling:
                return None
            self._compiling.add(fn)
            try:
                return self._reading(tree, lean)
            finally:
                self._compiling.discard(fn)
        if isinstance(node, Neg):
            inner = self._reading(node.operand, lean)
            return inner + ((_NEG, 0, 0.0),) if isinstance(inner, tuple) else None
        if isinstance(node, Arith) and node.op in ("+", "-"):
            return self._joined(node, ("+", "-"), _ADD, _SUB, lean)
        if isinstance(node, Arith) and node.op in ("*", "/"):
            return self._joined(node, ("*", "/"), _MUL, _DIV, lean)
        return program  # an ``if`` that holds the quotient, as written

    def _joined(
        self, node: Node, ops: tuple[str, str], join: int, inverse: int, lean: bool = False
    ) -> tuple | None:
        """A sum (``ops`` ``+ -``) or a product (``* /``) at ``node``, read
        term by term (rate_program), the terms that are _DROPPED left out.

        A factor of a product that holds an ``if`` or a comparison and no
        watched quotient is not left out altogether: it may be 0, and the
        product with it (``(time < 5)*k*X/(1 + X)`` past t = 5, a clamp
        ``piecewise(X, X > 0, 0)/(Km + X)`` below 0), where the rest growing
        without bound is no pole of the rate. What is left is read under a gate
        on it (PoleGuardOp::Gate): 0 where the factor is 0, and without its
        size, which may jump, where it is not."""
        terms: list[tuple[Node, bool]] = []
        todo: list[tuple[Node, bool]] = [(node, False)]
        while todo:
            n, inverted = todo.pop()
            if isinstance(n, Arith) and n.op in ops:
                todo.append((n.right, inverted != (n.op == ops[1])))
                todo.append((n.left, inverted))
            else:
                terms.append((n, inverted))
        out: tuple = ()
        gates: list[tuple] = []
        for n, inverted in terms:
            program = self._reading(n, lean)
            if program is None:
                return None
            if program is _DROPPED:
                factor = None if lean or inverted or join != _MUL else self.program(n)
                if factor is not None and not _plain(factor):
                    gates.append(factor)
                continue
            assert isinstance(program, tuple)
            if not out:
                if not inverted:
                    out = program
                elif join == _ADD:
                    out = program + ((_NEG, 0, 0.0),)
                else:
                    out = ((_CONST, 0, 1.0),) + program + ((_DIV, 0, 0.0),)
            else:
                out = out + program + ((inverse if inverted else join, 0, 0.0),)
            if len(out) > _MAX_PROGRAM:
                return None
        if out:
            for factor in gates:
                out = factor + out + ((_GATE, 0, 0.0),)
                if len(out) > _MAX_PROGRAM:
                    return None
        return out or None

    def constant(self, node: Node) -> float | None:
        """``node``'s value where it reads parameters and numbers alone."""

        def combine(n: Node, kids: list) -> float | None:
            if any(k is None for k in kids):
                return None
            try:
                if isinstance(n, (Num, Const)):
                    return n.value
                if isinstance(n, Sym):
                    if n.name in self.functions or n.name in self.observables:
                        return None
                    return self.values.get(n.name)
                if isinstance(n, Neg):
                    return -kids[0]
                if isinstance(n, Arith) and n.op in ("+", "-", "*", "/"):
                    a, b = kids
                    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[n.op]
            except (ArithmeticError, ValueError):
                return None
            return None

        return fold(node, combine)  # type: ignore[return-value]


def _not(truth: tuple) -> tuple:
    return _ONE + truth + ((_SUB, 0, 0.0),)


def _decides(program: tuple) -> bool:
    """Whether a program has a comparison or an ``if`` in it."""
    return any(op[0] in (_GT, _GE, _GATE) for op in program)


def _plain(program: tuple) -> bool:
    """Whether a program is continuous in what it reads: every comparison and
    every ``if`` in it is decided by numbers and parameters alone, a held
    copy's branch slots among them, which stand still between two restarts. A
    denominator's zero is looked for by its sign, which a jump changes with no
    zero."""
    if not _decides(program):
        return True
    moves: list[bool] = []  # of each value on the stack, whether it does in a run
    for kind, _, _ in program:
        if kind in (_CONST, _PARAM):
            moves.append(False)
        elif kind in (_OBSERVABLE, _SPECIES, _TIME):
            moves.append(True)
        elif kind not in _ONE_OPERAND:
            b = moves.pop()
            a = moves.pop()
            if a and kind == _GATE or (a or b) and kind in (_GT, _GE):
                return False
            moves.append(a or b)
    return True


def _odd_negative_integer(x: float | None) -> bool:
    return x is not None and math.isfinite(x) and x < 0 and x == int(x) and int(x) % 2 != 0


# The truths a quotient is read under, each a program that is 1 or 0: the
# conditions of the ``if`` branches it is in, outermost first. None hold it
# back where the tuple is empty.
Conditions = tuple[tuple, ...]


def _quotients(
    tree: Node, model: _Model
) -> tuple[list[tuple[Node, Node, Conditions]], list[tuple[str, Conditions]]]:
    """The quotients ``(N, D)`` a body evaluates and the functions it reads
    (followed by the caller), each with the conditions it is read under: those
    of the ``if`` branches it is in. An ``if`` whose condition is no truth the
    engine reads is not walked, nor is a condition, a comparison or a logical
    operator."""
    found: list[tuple[Node, Node, Conditions]] = []
    reads: list[tuple[str, Conditions]] = []
    stack: list[tuple[Node, Conditions]] = [(tree, ())]
    while stack:
        n, under = stack.pop()
        if isinstance(n, If):
            truth = model._truth(n.cond)
            if truth is not None:
                stack.append((n.then, (*under, truth)))
                stack.append((n.otherwise, (*under, _not(truth))))
            continue
        if isinstance(n, (Compare, Logic, TableFunction, Delay)):
            continue
        if isinstance(n, Func) and n.name in _TRUTH_FUNCTIONS:
            continue
        fn = model.function_named(n)
        if fn is not None:
            reads.append((fn, under))
            continue
        if isinstance(n, Arith) and n.op == "/":
            found.append((n.left, n.right, under))
        elif (isinstance(n, Arith) and n.op == "^") or (isinstance(n, Func) and n.name == "pow"):
            base, exponent = n.children
            e = model.constant(exponent)
            if _odd_negative_integer(e):
                found.append((Num("1"), base, under))
        stack.extend((child, under) for child in n.children)
    return found, reads


def _gated(numerator: tuple, under: Conditions) -> tuple | None:
    """A numerator as the engine reads it for a quotient read under ``under``:
    0 wherever one of them fails, so that the quotient's denominator crossing
    0 there is no pole. None where it writes out past _MAX_PROGRAM."""
    if not under:
        return numerator
    out = under[0]
    for truth in under[1:]:
        out = out + truth + ((_MUL, 0, 0.0),)
    out = out + numerator + ((_GATE, 0, 0.0),)
    return out if len(out) <= _MAX_PROGRAM else None


def _reads_state(program: tuple) -> bool:
    return any(op[0] in (_OBSERVABLE, _SPECIES) for op in program)


def _reads_clock(program: tuple) -> bool:
    """Whether a program reads the time, or ``sin`` or ``cos``."""
    return any(op[0] in (_TIME, _SIN, _COS) for op in program)


def _owner(name: str) -> str:
    """The function a quotient is in, as the refusal names it: a rate rule's
    function is the loader's ``_rhs_<species>``."""
    if name.startswith("_rhs_") and len(name) > 5:
        return f"the rate rule for '{name[5:]}'"
    return f"'{name}'"


def _rate(model: _Model, reaction: Mapping) -> Program:
    """A reaction's rate as the right-hand side reads it, a program: its
    function (as _Model.rate_program reads it), times its reactants where the
    reaction multiplies them in (the BNGL convention); ``()`` where it is no
    program."""
    tree = model.tree(reaction["function_name"])
    program = None if tree is None else model.rate_program(tree)
    if program is None:
        return ()
    if reaction.get("apply_species_factor"):
        for s in reaction.get("reactants", ()):
            program = program + ((_SPECIES, int(s), 0.0), (_MUL, 0, 0.0))
    return program if len(program) <= _MAX_PROGRAM else ()


def pole_guards(core, branches: Mapping[str, Node] | None = None) -> list[PoleGuard]:
    """The quotients the right-hand side of a loaded model (its core) can be
    carried across a pole of, as the engine watches them.

    ``branches``, for a held copy (:mod:`bngsim._held`): what each of its
    branch slots stands for, by the parameter's name, a comparison where the
    slot holds 1 or 0."""
    data = core.codegen_data()
    model = _Model(data, branches)
    reactions = [
        r
        for r in data["reactions"]
        if r.get("type") == "functional" and r.get("function_name") in model.functions
    ]
    # Each function a rate reads, through any others, under each set of
    # conditions it is reached by, with the reactions whose rates read it so,
    # in the order first reached.
    bodies: dict[str, tuple | None] = {}
    readers: dict[tuple[str, Conditions], list[int]] = {}
    for i, reaction in enumerate(reactions):
        todo: list[tuple[str, Conditions]] = [(reaction["function_name"], ())]
        seen: set[tuple[str, Conditions]] = set()
        conditional = 0
        while todo:
            reached = todo.pop()
            if reached in seen or (reached[1] and conditional >= _MAX_REACHED):
                continue
            seen.add(reached)
            conditional += bool(reached[1])
            readers.setdefault(reached, []).append(i)
            name, under = reached
            if name not in bodies:
                tree = model.tree(name)
                bodies[name] = None if tree is None else _quotients(tree, model)
            body = bodies[name]
            if body is not None:
                todo.extend((fn, (*under, *more)) for fn, more in body[1])
    rates: dict[int, Program] = {}
    found: dict[tuple, dict] = {}
    for (name, under), readers_of in readers.items():
        body = bodies[name]
        if body is None:
            continue
        for numerator, denominator, more in body[0]:
            d = model.program(denominator)
            if d is None or not _reads_state(d) or not _plain(d):
                continue
            n = model.program(numerator)
            if n is None:
                continue
            n = _gated(n, (*under, *more))
            if n is None:
                continue
            guard = found.setdefault(
                (n, d),
                {
                    "owner": _owner(name),
                    "text": model.text(Arith("/", numerator, denominator)),
                    "denominator_text": model.text(denominator),
                    "numerator": n,
                    "denominator": d,
                    "rates": {},  # in the order first read, each once
                },
            )
            for i in readers_of:
                if i not in rates:
                    rates[i] = _rate(model, reactions[i])
                guard["rates"].setdefault(rates[i], None)
    return [PoleGuard(**{**g, "rates": tuple(g["rates"])}) for g in found.values()]
