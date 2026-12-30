"""What a guarded term comes to where its guard's quantity reaches 0 (issue #2060).

A rate such as ``if(N > 0, b*S*I/N, 0)`` divides by what is 0 on the guard's own
surface, so contract D8 marks its branch not finite there. But a population's
parts are at most the population: with ``S`` and ``I`` in ``N``, ``S*I/N`` goes
to 0 with ``N``, as ``N*ln(K/N)`` does, and ``I/N`` stays between 0 and 1. Such
a branch can be held up to its surface, where one that is ``1/N`` or ``ln(N)`` cannot.
:func:`quiet_parts` finds the parts of a branch that are so.

It bounds each quantity by powers of ``z``, the distance to the surface, which
is a sum of species (or of names of them) with weights above 0: for a quantity
``q`` it finds ``lo`` and ``hi`` with ``c*z^hi <= |q| <= C*z^lo`` as ``z`` goes
to 0, either ``None`` where it is not known. A species is read as an amount,
not below 0, and a parameter that weighs one as above 0. A logarithm of a
quantity bounded on both sides grows slower than any power, so it counts as a
power just below 0 (:data:`_LOG`). A part with ``lo`` above 0 goes to 0; one
with ``lo`` at 0 stays bounded; any other is left marked, and the run refused.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from ._expr_tree import Arith, Func, If, Node, to_exprtk

if TYPE_CHECKING:
    from ._switch_table import _Model, _Poly

#: ``c*z^hi <= |q| <= C*z^lo``.
_Order = tuple[float | None, float | None]

_UNKNOWN: _Order = (None, None)
_FREE: _Order = (0.0, 0.0)
# The power a logarithm counts as, and the one a positive power that a
# parameter sets does: above any few logarithms.
_LOG = -1e-6
_SOME = 1e-3

_LOGS = frozenset(("ln", "log", "log10", "log2"))
# Near an argument of 0, as the argument; elsewhere finite.
_LIKE_ARGUMENT = frozenset(
    ("asinh", "atan", "erf", "expm1", "log1p", "sin", "sinh", "tan", "tanh")
)
# Finite, and not 0, near an argument that is.
_LIKE_ONE = frozenset(("cos", "cosh", "exp"))


class QuietParts(NamedTuple):
    """The parts of a branch that hold what is not finite on its surface, as
    written: those that go to 0 there, those that stay bounded, and the
    functions to open to reach them."""

    zero: frozenset[str]
    bounded: frozenset[str]
    opened: frozenset[str]


def quiet_parts(
    branch: Node,
    owner: str,
    marked: Callable[[Node, str], bool | None],
    body: Callable[[Node], tuple[Node, str] | None],
    near: Nearing,
) -> QuietParts | None:
    """The parts of ``branch`` that hold every operation marked not finite on
    its surface, each one going to 0 there or staying bounded; ``None`` where
    some operation is in no such part. The largest parts that go to 0 are
    taken, and the smallest that are bounded.

    ``marked(node, owner)`` is ``None`` where no marked operation is reached
    from ``node``, and otherwise whether ``node`` is one itself; ``body(node)``
    is the function a name stands for, with its name."""
    zero: set[str] = set()
    bounded: set[str] = set()
    opened: set[str] = set()
    # Children first, without recursing: whether each node's marked
    # operations are all in quiet parts.
    done: list[bool] = []
    stack: list[tuple[Node, str, int, float]] = [(branch, owner, -1, 0.0)]
    while stack:
        n, own, count, lo = stack.pop()
        if count < 0:
            here = marked(n, own)
            if here is None:
                done.append(True)
                continue
            order = near.order(near.model.poly(n))[0]
            if order is not None and order > 0:
                zero.add(to_exprtk(n))
                done.append(True)
                continue
            lo = -1.0 if order is None else order
            if here:
                if lo == 0:
                    bounded.add(to_exprtk(n))
                done.append(lo == 0)
                continue
            inside = body(n)
            kids = [(c, own) for c in n.children] if inside is None else [inside]
            stack.append((n, own, len(kids), lo))
            stack.extend((c, o, -1, 0.0) for c, o in reversed(kids))
            continue
        ok = all(done[len(done) - count :])
        del done[len(done) - count :]
        if not ok and lo == 0:
            bounded.add(to_exprtk(n))
            ok = True
        elif ok and (inside := body(n)) is not None:
            opened.add(inside[1])
        done.append(ok)
    return QuietParts(frozenset(zero), frozenset(bounded), frozenset(opened)) if done[0] else None


class Nearing:
    """The order of quantities as ``z`` goes to 0 from above."""

    def __init__(self, z: _Poly, model: _Model) -> None:
        self.model = model
        self.powers = _powers(z, model)
        self.leaves = frozenset(self.powers)
        self._memo: dict[tuple, _Order] = {}

    def fades(self, p: _Poly, factors: float, counts: Callable[[tuple], bool]) -> bool:
        """Whether each term of ``p`` that ``counts``, times ``factors`` powers
        of ``z``, goes to 0 as ``z`` does, or faster (or slower by a few
        logarithms)."""
        for m in p:
            if counts(m):
                moving = tuple((f, e) for f, e in m if not self.model.is_constant(f))
                lo = self._term(moving)[0]
                if lo is None or lo + factors < 1 - _SOME:
                    return False
        return True

    def order(self, p: _Poly) -> _Order:
        """The order of a polynomial: of its terms, or of the one that leads."""
        if not p:
            return (float("inf"), None)
        terms: list[tuple[_Order, tuple, bool]] = []
        for m, c in p.items():
            moving = tuple((f, e) for f, e in m if not self.model.is_constant(f))
            terms.append((self._term(moving), moving, c > 0))
        los = [lo for (lo, _), _, _ in terms]
        if any(lo is None for lo in los):
            return (None, self._floor(terms))
        lo = min(x for x in los if x is not None)
        lead = [(t, m) for t, m, _ in terms if t[0] == lo]
        if lead[0][0][1] == lo and all(m == lead[0][1] for _, m in lead):
            return (lo, lo)
        return (lo, self._floor(terms))

    def _floor(self, terms: list[tuple[_Order, tuple, bool]]) -> float | None:
        """``hi`` of a sum of terms none of which takes from another: at least
        each of them, and at least ``z^k`` where each of its species is there to
        the power ``k`` or a lower one, as in ``S*S + 2*S*I + I*I``."""
        if len({up for _, _, up in terms}) > 1:
            return None
        if not all(self._not_negative(f) for _, m, _ in terms for f, _ in m):
            return None
        found = [hi for (_, hi), _, _ in terms if hi is not None]
        alone: dict[tuple, float] = {}  # by species, the power of ``z`` it is to its own
        for _, m, _ in terms:
            if len(m) == 1 and m[0][1] > 0:
                for x, w in (self.model.linear_form(m[0][0]) or {}).items():
                    if w > 0 and x in self.leaves:
                        k = m[0][1] * self.powers[x]
                        alone[x] = min(alone.get(x, k), k)
        if alone and self.leaves == alone.keys():
            found.append(max(alone.values()))
        return min(found, default=None)

    def _term(self, factors: tuple) -> _Order:
        lo: float | None = 0.0
        hi: float | None = 0.0
        for f, e in factors:
            a, b = self._factor(f)
            if e < 0:
                a, b = b, a
            lo = None if lo is None or a is None else lo + a * e
            hi = None if hi is None or b is None else hi + b * e
        return (lo, hi)

    def _factor(self, f: tuple) -> _Order:
        hit = self._memo.get(f)
        if hit is None:
            self._memo[f] = _UNKNOWN  # while it is open
            hit = self._memo[f] = self._find(f)
        return hit

    def _find(self, f: tuple) -> _Order:
        form = self.model.linear_form(f)
        if form is not None:
            return self._name(form)
        support = self.model.support(f)
        if "*" not in support and not support & self.leaves:
            return _FREE
        if f[0] == "p":
            return self.order(dict(f[1]))
        if f[0] == "a":
            return self._atom(*self.model.atom_info(f))
        return _UNKNOWN

    def _name(self, form: dict) -> _Order:
        """A sum of species: each of ``z``'s is at most ``z``'s power, and
        together they are at least it. One that is none of ``z``'s is read as
        free of it, and so as not 0."""
        species = {s for s, w in form.items() if w}
        if any(w < 0 for w in form.values()):
            return _UNKNOWN if species & self.leaves else _FREE
        powers = [self.powers.get(s, 0.0) for s in species]
        if self.leaves <= species:
            return (min(powers), max(powers))
        return (min(powers, default=0.0), None if species <= self.leaves else 0.0)

    def _atom(self, node: Node, kids: list[_Poly]) -> _Order:
        if isinstance(node, If):
            return (_least([self.order(k)[0] for k in kids[1:]]), None)
        orders = [self.order(k) for k in kids]
        if (isinstance(node, Arith) and node.op == "^") or (
            isinstance(node, Func) and node.name == "pow" and len(kids) == 2
        ):
            return self._power(orders[0], kids[1])
        if not isinstance(node, Func) or not orders:
            return _UNKNOWN
        lo, hi = orders[0]
        if node.name in ("max", "min"):
            return (_least([a for a, _ in orders]), None)
        if len(orders) != 1:
            return _UNKNOWN
        if node.name == "abs":
            return (lo, hi)
        if node.name == "sqrt":
            return (None if lo is None else lo / 2, None if hi is None else hi / 2)
        if node.name in _LOGS and lo is not None and hi is not None:
            return _FREE if lo == hi == 0 else (_LOG, 0.0)
        if lo is None or lo < 0:
            return _UNKNOWN
        if node.name in _LIKE_ONE:
            return _FREE
        if node.name in _LIKE_ARGUMENT:
            return (lo, hi if lo > 0 else None)
        return _UNKNOWN

    def _power(self, base: _Order, e: _Poly) -> _Order:
        """A power that is no number: one a parameter sets, read as above 0
        where its terms are."""
        lo, hi = base
        if base == _FREE:
            return _FREE
        if lo is None or lo < 0 or not e:
            return _UNKNOWN
        if any(c <= 0 or not all(self.model.is_constant(f) for f, _ in m) for m, c in e.items()):
            return _UNKNOWN
        least = max(e.get((), 0.0), _SOME)
        return (lo * least, None)

    def _not_negative(self, f: tuple) -> bool:
        """Whether a factor is read as not below 0: an amount, or a power or a
        built-in that is not."""
        form = self.model.linear_form(f)
        if form is not None:
            return all(w >= 0 and s[0] == "x" for s, w in form.items())
        if f[0] == "p":
            return all(
                c > 0 and all(self.model.is_constant(h) or self._not_negative(h) for h, _ in m)
                for m, c in f[1]
            )
        return self.model.positive(f)


def _least(orders: list[float | None]) -> float | None:
    known = [x for x in orders if x is not None]
    return min(known) if known and len(known) == len(orders) else None


def _powers(z: _Poly, model: _Model) -> dict[tuple, float]:
    """For each species ``z`` is a sum of, the power of ``z`` it is at most.
    Empty where ``z`` is no such sum: a term that takes from it, a number, or
    a product of two that move. Time counts alone, where it is all ``z`` is."""
    out: dict[tuple, float] = {}
    for m, c in z.items():
        moving = [(f, e) for f, e in m if not model.is_constant(f)]
        if c <= 0 or len(moving) != 1:
            return {}
        ((f, e),) = moving
        form = model.linear_form(f)
        if e <= 0 or not form or any(w < 0 for w in form.values()):
            return {}
        if any(s[0] == "t" for s in form) and len(z) > 1:
            return {}
        for s, w in form.items():
            if w:
                out[s] = max(out.get(s, 0.0), 1.0 / e)
    return out
