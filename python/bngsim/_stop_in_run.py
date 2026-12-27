"""Stop conditions asked during an ODE run, at the rows it records and at their
crossings (issue #2018).

A stop condition used to be asked of the result once the run had gone to its
end time, so a run that failed after the condition held failed, and a long
span was paid for in full. Here an expression condition is asked by the engine
at each row it records, and the run ends at the first row one holds at. One of
the form ``lhs > rhs`` (or ``>=``, ``<``, ``<=``), or a number that is met where
it is > 0, over the observables, the species, the time and arithmetic, is also
a root function for CVODE: where it changes sign the condition is asked again,
and met there, the run ends with a row at that time.

What the engine asks is a stop. What the result says stopped it is decided
after the run, by :meth:`Simulator._stopped`, from the rows the result reports,
as it always was; this is where the run ends, not what it returns. A condition
is asked here only where the values it reads at a row are the ones the result
reports there: a species whose reported column is remapped after the solve (an
assignment-rule target, a species in a compartment whose size moves) is not,
and a condition that reads one is asked of the result alone.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from bngsim._model import Model

# The operations of a stop root's program, as include/bngsim/types.hpp
# StopRootOp::Kind numbers them.
_CONST, _OBSERVABLE, _SPECIES, _TIME, _ADD, _SUB, _MUL, _DIV, _POW, _NEG = range(10)

_BINARY = {ast.Add: _ADD, ast.Sub: _SUB, ast.Mult: _MUL, ast.Div: _DIV, ast.Pow: _POW}
_ORDERS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)

# The report maps whose species are reported at something other than the
# state entry the run holds (Simulator._stamp), or whose amount is read
# through one; a condition reading one of these species is not asked during
# the run. Each is keyed by the species' name.
_REMAPPING_MAPS = (
    "_ar_report_map",
    "_varvol_conc_map",
    "_varvol_amount_map",
    "_varvol_ar_conc_map",
    "_varvol_ar_amount_map",
    "_varvol_target_amount_map",
    "_varvol_event_resize_map",
)


def remapped_species(model: Model) -> frozenset[str]:
    """The species of *model* whose reported column a run's report remaps."""
    names: set[str] = set()
    for attr in _REMAPPING_MAPS:
        names.update(getattr(model, attr, None) or ())
    return frozenset(names)


_PY_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


def _constant(node: ast.AST) -> int | float | None:
    """The value of *node* where it is arithmetic over real constants alone,
    as Python reckons it in the condition (its ints exact); None where it is
    not, or the arithmetic fails."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return None
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _constant(node.operand)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.BinOp) and type(node.op) in _PY_BINARY:
        a, b = _constant(node.left), _constant(node.right)
        if a is None or b is None:
            return None
        try:
            v = _PY_BINARY[type(node.op)](a, b)
        except (ArithmeticError, ValueError):
            return None
        return v if isinstance(v, (int, float)) else None
    return None


def _program(node: ast.AST, columns: dict[str, tuple[int, int]], out: list) -> bool:
    """Append *node*'s value as stack operations to *out*; False where it is
    not arithmetic over the columns and real constants.

    A part that reads no column is folded to the one number it is, as Python
    computes it there and numpy then takes it (``float()``): ``2**53 + 1 -
    2**53`` is 1, which a double at each step would make 0."""
    if not any(isinstance(n, ast.Name) for n in ast.walk(node)):
        value = _constant(node)
        if value is None:
            return False
        try:
            out.append((_CONST, 0, float(value)))
        except OverflowError:
            return False
        return True
    if isinstance(node, ast.Name):
        column = columns.get(node.id)
        if column is None:
            return False
        out.append((column[0], column[1], 0.0))
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if not _program(node.operand, columns, out):
            return False
        if isinstance(node.op, ast.USub):
            out.append((_NEG, 0, 0.0))
        return True
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        if not (_program(node.left, columns, out) and _program(node.right, columns, out)):
            return False
        out.append((_BINARY[type(node.op)], 0, 0.0))
        return True
    return False


def root_program(
    tree: ast.Expression, columns: dict[str, tuple[int, int]]
) -> tuple[list, float, float] | None:
    """``(program, side, holds)``: the program for g, a function that changes sign
    where the condition *tree* starts to hold, ``lhs - rhs`` for ``lhs OP rhs``
    with OP one of ``<``, ``<=``, ``>``, ``>=``, and the value itself for one
    that is a number; and the side, +1 or -1, a g of exactly 0 is read on: the
    one the condition is on at equality (``>=`` met, so +1; ``>`` not, so -1;
    ``<=`` met, so -1; ``<`` not, so +1; a number is met where it is > 0, so
    -1); and the sign, +1 or -1, of a g the condition holds at. The engine then
    finds a root where the condition already holds, and no g parked at 0. None
    where the condition is neither, or reads something other than *columns*
    (name -> (operation, index)) and real constants. A root of g is only where
    to ask: the condition decides there. The held engine looks for no root: it
    asks the condition at each place on the solver's steps where g has the sign
    it holds at."""
    body = tree.body
    out: list = []
    if isinstance(body, ast.Compare):
        if len(body.ops) != 1 or not isinstance(body.ops[0], _ORDERS):
            return None
        if not (_program(body.left, columns, out) and _program(body.comparators[0], columns, out)):
            return None
        out.append((_SUB, 0, 0.0))
        op = body.ops[0]
        side = 1.0 if isinstance(op, (ast.GtE, ast.Lt)) else -1.0
        return out, side, (1.0 if isinstance(op, (ast.Gt, ast.GtE)) else -1.0)
    return (out, -1.0, 1.0) if _program(body, columns, out) else None


def screen_program(
    tree: ast.Expression, columns: dict[str, tuple[int, int]]
) -> tuple[list, bool] | None:
    """The condition *tree* as the engine can decide it without Python:
    ``(program, strict)``, for a g the condition holds exactly where g > 0
    (strict) or g >= 0, wherever g is not NaN (where it is, Python decides).
    ``lhs - rhs`` for ``>`` and ``>=``, its negation for ``<`` and ``<=``, the
    value itself for a number. The program does the arithmetic the
    condition's own evaluation does, in its order, on the values it reads, so
    g is the double numpy computes; and ``lhs - rhs``, rounded, has the sign
    of the exact difference, infinities included (``inf - inf``, whose
    comparison it cannot tell, is NaN). None where the condition is neither,
    or raises a column to a power (which one platform's numpy and its C++
    need not round alike)."""
    body = tree.body
    out: list = []
    if isinstance(body, ast.Compare):
        if len(body.ops) != 1 or not isinstance(body.ops[0], _ORDERS):
            return None
        if not (_program(body.left, columns, out) and _program(body.comparators[0], columns, out)):
            return None
        out.append((_SUB, 0, 0.0))
        op = body.ops[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            out.append((_NEG, 0, 0.0))
        strict = isinstance(op, (ast.Lt, ast.Gt))
    elif _program(body, columns, out):
        strict = True
    else:
        return None
    if any(kind == _POW for kind, _, _ in out):
        return None
    return out, strict


class InRunStops:
    """The engine's stop check: whether any of the conditions holds at a row.

    *conditions* are ``(code, observable reads, species reads)``: each read a
    ``(name, position)`` in the observable or state values the engine hands
    over, as :meth:`_ExpressionStopCondition.check` binds them at a sample. The
    rows asked are ``first <= row < end``, those a result reports; a root
    stands in for its row and is asked only where the row before it is one of
    them too.

    An error a condition meets here is not raised: the condition is read as
    not met at that row, and the result's own check, which reads the same row,
    raises it as it always has. An interrupt is raised.

    *screens*, where every condition has one (:func:`screen_program`), are read
    by the engine's side of the check before it calls this one: a row at which
    each is on its side that does not hold is not met, and Python is not asked
    there.
    """

    def __init__(
        self,
        conditions: Sequence[tuple[Any, Sequence[tuple[str, int]], Sequence[tuple[str, int]]]],
        first: int,
        end: int,
        screens: Sequence[tuple[list, bool]] = (),
    ) -> None:
        self._conditions = list(conditions)
        self._first = first
        self._end = end
        self.screens = list(screens)

    def __call__(
        self, row: int, t: float, state: np.ndarray, observables: np.ndarray, at_root: bool
    ) -> bool:
        if not (self._first <= row < self._end) or (at_root and row - 1 < self._first):
            return False
        tv = np.float64(t)
        with np.errstate(all="ignore"):
            for code, obs_reads, species_reads in self._conditions:
                ns: dict[str, Any] = {"__builtins__": {}, "time": tv, "t": tv}
                for name, k in obs_reads:
                    ns[name] = observables[k]
                for name, k in species_reads:
                    ns[name] = state[k]
                try:
                    val = eval(code, ns)  # noqa: S307
                except Exception:
                    continue
                if isinstance(val, (bool, np.bool_)):
                    if val:
                        return True
                elif isinstance(val, (int, float, np.integer, np.floating)) and val > 0:
                    return True
        return False


def in_run_stops(
    conditions: Sequence[Any],
    model: Model,
    *,
    first: int,
    end: int,
    roots: bool,
) -> tuple[InRunStops, list[int], list[int], list[tuple[list, float, float]]] | None:
    """The stop check for a run of *model* reporting rows ``first <= row <
    end``, the state and observable columns it reads, and the stop roots
    (none unless *roots*); None where no condition can be asked during it.

    *conditions* are the Simulator's, in the order added; the expression
    conditions whose every name is a column the result reports, the time, or
    one the expression binds itself, are asked."""
    from bngsim._simulator import _ExpressionStopCondition, _species_identifier

    core = model._core
    raw_species = list(core.species_names)
    raw_obs = list(core.observable_names)
    remapped = remapped_species(model)
    # What a sample binds, in the order check() binds it: the time, then the
    # observables, then the species, so that a later one shadows an earlier.
    readable: dict[str, tuple[str, int]] = {"t": ("time", 0), "time": ("time", 0)}
    for j in core.public_observable_indices:
        readable[raw_obs[j]] = ("observable", j)
    for i in core.reported_species_indices:
        name = raw_species[i]
        readable[_species_identifier(name)] = (
            ("remapped", i) if name in remapped else ("species", i)
        )

    species_cols: list[int] = []
    obs_cols: list[int] = []
    asked: list = []
    programs: list[tuple[list, float, float]] = []
    screens: list[tuple[list, bool]] | None = []
    for sc in conditions:
        if not isinstance(sc, _ExpressionStopCondition):
            continue
        reads = {name: readable[name] for name in sc._names if name in readable}
        free = sc._names - sc._binds
        if any(name not in reads for name in free) or any(
            kind == "remapped" for kind, _ in reads.values()
        ):
            continue
        obs_reads: list[tuple[str, int]] = []
        species_reads: list[tuple[str, int]] = []
        columns: dict[str, tuple[int, int]] = {}
        for name, (kind, j) in reads.items():
            if kind == "observable":
                obs_reads.append((name, len(obs_cols)))
                obs_cols.append(j)
                columns[name] = (_OBSERVABLE, j)
            elif kind == "species":
                species_reads.append((name, len(species_cols)))
                species_cols.append(j)
                columns[name] = (_SPECIES, j)
            elif kind == "time":
                columns[name] = (_TIME, 0)
        asked.append((sc._code, obs_reads, species_reads))
        if screens is not None:
            screen = screen_program(sc._tree, columns)
            # One condition the engine cannot decide asks Python at each row.
            screens = None if screen is None else [*screens, screen]
        if roots:
            # A name the expression binds itself (a lambda's, a
            # comprehension's, a walrus's) is never read by a root: a program
            # is arithmetic alone, which binds nothing.
            program = root_program(sc._tree, columns)
            if program is not None:
                programs.append(program)
    if not asked:
        return None
    return InRunStops(asked, first, end, screens or ()), species_cols, obs_cols, programs
