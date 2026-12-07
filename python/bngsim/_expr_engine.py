"""The text the interpreter's ExprTk compiles, printed from the expression tree
(issue #1921, phase 2.4 of #1781).

The engine does not read rate-law text itself. ``ExprTkEvaluator::compile()``
hands every text it is given to :func:`engine_text`, with a view of the names
the evaluator holds, and compiles what comes back as it is. So ExprTk parses
only text the tree printed (#1918's decision), and a text the tree refuses is
refused at load, naming the text: ``x()k``, which the engine used to read as
the one name ``xk``; ``k true`` and ``k if(c,a,b)``, which ExprTk read as two
statements and kept the second.

What the print differs from :func:`bngsim._expr_tree.to_exprtk` in is what the
engine's symbol table needs, where the engine used to rewrite the text before
ExprTk saw it:

* a name is written as the key it is registered under: ``_pi`` as ``u_pi``,
  and a model's symbol named as one of ExprTk's words (``const``) as
  ``r_const``;
* a scalar written as a call, ``obs()``, is written as the name alone;
* ``and`` and ``or`` are ExprTk's words, not ``&&`` and ``||``;
* a number literal ExprTk would read off by a unit in the last place is spelled
  so that it reads as the double ``strtod`` gives, as the generated C does
  (``expr_compat::exact_literals``).

Everything else is :func:`~bngsim._expr_tree.to_exprtk`'s: the tree is
ExprTk's own reading of the text, and the printer keeps every bracket that
changes the order of the operations, so ExprTk computes what it computed from
the text before (``parity_checks/expr_tree/interpreter.py`` checks that over
the corpora).

``names`` is anything that answers ``name in names`` (whether the model has a
scalar so named), ``names.key(name)`` (its symbol-table key) and
``names.is_function(name)`` (whether a function is registered so named): the
engine passes ``_bngsim_core._ExpressionNames``, valid during the call.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from bngsim._expr_tree import (
    _PRINTED_LOGIC,
    BUILTIN_FUNCTIONS,
    Call,
    Const,
    ExpressionSyntaxError,
    Node,
    Num,
    Sym,
    Time,
    _print_node,
    fold,
    parse,
)

__all__ = ["engine_text", "to_engine"]


class Names(Protocol):
    """The names an evaluator holds."""

    def __contains__(self, name: object) -> bool: ...

    def key(self, name: str) -> str: ...

    def is_function(self, name: str) -> bool: ...


#: The calls the grammar knows besides the built-in functions.
_CALLS = frozenset(("if", "time", "not"))

#: ``and`` and ``or`` as ExprTk's words, with the spaces a word needs.
_ENGINE_LOGIC = {**_PRINTED_LOGIC, "and": " and ", "or": " or "}


@lru_cache(maxsize=1 << 16)
def _literal(text: str) -> str:
    from bngsim._bngsim_core import _exprtk_literal

    return _exprtk_literal(text)


def to_engine(node: Node, names: Names) -> str:
    """The text ExprTk compiles for ``node``, in a model whose names are
    ``names``."""

    def combine(n: Node, kids: list[str]) -> str:
        if isinstance(n, Num):
            return _literal(n.text)
        if isinstance(n, (Sym, Const)):
            # 'true' and 'false' are their own keys; '_pi' is 'u_pi'.
            return names.key(n.name)
        if isinstance(n, Call) and not n.args and n.name in names:
            # 'obs()', a scalar the engine reads bare.
            return names.key(n.name)
        if isinstance(n, Time):
            return "time()"
        return _print_node(n, kids, _ENGINE_LOGIC)

    return fold(node, combine)  # type: ignore[return-value]


def engine_text(text: str, names: Names) -> str:
    """The text ExprTk compiles for the rate-law text ``text``: read by the
    tree with ``names`` as the model's scalars, and printed by
    :func:`to_engine`. Raises :class:`~bngsim._expr_tree.ExpressionSyntaxError`
    for text that is no rate law."""
    try:
        tree = parse(text, symbols=names)
    except ExpressionSyntaxError as e:
        if (
            e.call is not None
            and e.call not in BUILTIN_FUNCTIONS
            and e.call not in _CALLS
            and not names.is_function(e.call)
        ):
            # A bracket after a call to a name no function has: say so,
            # rather than advise a product that fails the same way.
            raise ExpressionSyntaxError(
                text, e.position, f"the name {e.call!r} is called, and no function has it"
            ) from None
        raise
    return to_engine(tree, names)
