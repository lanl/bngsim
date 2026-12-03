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


def _program(node: ast.AST, columns: dict[str, tuple[int, int]], out: list) -> bool:
    """Append *node*'s value as stack operations to *out*; False where it is
    not arithmetic over the columns and real constants."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return False
        out.append((_CONST, 0, float(node.value)))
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


def root_program(tree: ast.Expression, columns: dict[str, tuple[int, int]]) -> list | None:
    """The program for g, a function that changes sign where the condition
    *tree* starts to hold: ``lhs - rhs`` for ``lhs OP rhs`` with OP one of
    ``<``, ``<=``, ``>``, ``>=``, and the value itself for one that is a number.
    None where the condition is neither, or reads something other than
    *columns* (name -> (operation, index)) and real constants. A root of g is
    only where to ask: the condition decides there."""
    body = tree.body
    out: list = []
    if isinstance(body, ast.Compare):
        if len(body.ops) != 1 or not isinstance(body.ops[0], _ORDERS):
            return None
        if not (_program(body.left, columns, out) and _program(body.comparators[0], columns, out)):
            return None
        out.append((_SUB, 0, 0.0))
        return out
    return out if _program(body, columns, out) else None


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
    """

    def __init__(
        self,
        conditions: Sequence[tuple[Any, Sequence[tuple[str, int]], Sequence[tuple[str, int]]]],
        first: int,
        end: int,
    ) -> None:
        self._conditions = list(conditions)
        self._first = first
        self._end = end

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
) -> tuple[InRunStops, list[int], list[int], list[list]] | None:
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
    programs: list[list] = []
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
            else:
                columns[name] = (_TIME, 0)
        asked.append((sc._code, obs_reads, species_reads))
        if roots and not (sc._names & sc._binds):
            program = root_program(sc._tree, columns)
            if program is not None:
                programs.append(program)
    if not asked:
        return None
    return InRunStops(asked, first, end), species_cols, obs_cols, programs
