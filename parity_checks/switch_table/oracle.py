#!/usr/bin/env python3
"""The switch table against what today's code handles, over the corpora (#1922).

For each model file it builds :func:`bngsim._switch_table.switch_table` and
compares its surfaces with the ones today's engine stops or roots at:

* :meth:`bngsim.Model.time_discontinuity_conditions`, the stops a run places
  (with the SBML loader's registered roots among them);
* :meth:`bngsim.Model.state_switch_root_conditions`, the state roots a plain
  run gives CVODE;
* every event's trigger, which the engine roots on as a whole;
* :meth:`bngsim.Model.table_function_breaks`, the knots of a table read at
  time, or at a unit-rate counter, that a run stops at.

Today's lists hold texts, some rewritten: a ``floor(u)`` as
``sin(pi*(u))<0``, a ``round`` as the ``cos`` form, a ``mod(a, b)`` as
``sin(pi*(a)/(b))<0``, ``min`` and ``max`` as each pair of their arguments, a
kink inside a comparison as its edges (each ``abs(u)`` as ``u`` and ``-u``).
Each text is read back to the surfaces it stands for, and a surface is keyed by
its residual up to a factor of a number and parameters, functions followed. A
switch of the table matches today's code where one of its keys is one of
today's: the key of its own residual, or, where the residual holds a kink, of
one of its edges.

A switch found only in an event's trigger is counted apart: today roots on the
trigger as a whole, and the pass's own walk finds the switches in it, so that
is no match with today's code.

The keys are the pass's own polynomials, so the read-back shows that no
surface of today's is missing, not that a residual is right. The engine checks
that. It binds every name and refreshes the observables and functions at a
state as a run does, and at three random states and times it is asked:

* whether a switch's residual moves where its reading says it cannot: a
  ``parameter`` switch when the species or the time move, a ``time`` switch
  when the species move, a ``clock`` switch when the other species move;
* whether each clock's rate, with the other species and the time moved, is
  one number, and 0 for a clock no reaction makes;
* whether a comparison listed as a bend decides an ``if`` that jumps: the walk
  looks for the surface along time, each clock, all species together and a few
  species alone, brackets it to rounding, and compares the ``if``'s value
  across the narrow bracket with its value across a wide one.

And every one of today's unit-rate counters must be one of the table's clocks.
These share nothing with the pass but its parser and its residuals.

A row says what matched, every switch the table has that today's code does
not (each with the reason the summary sorts it by), every surface today's code
has that the table does not, what each matched switch reads beside the list
today's code puts it on, what the engine found against the pass, and every D8
mark.

Each model runs in its own process, with a time limit, so a slow or crashing
load costs one row. ``--summary`` prints the totals, every difference by
reason, and every mark.

Usage::

    python parity_checks/switch_table/oracle.py --out runs/switch_table.jsonl \\
        --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models \\
        --net parity_checks --sbml parity_checks/rr_parity/models \\
        --sbml benchmarks/suites/biomodels/data/sbml_downloads --sbml tests/data \\
        --workers 6
    python parity_checks/switch_table/oracle.py --summary runs/switch_table.jsonl
    python parity_checks/switch_table/oracle.py --suite
"""

from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
# A row keeps at most this many examples of each kind of difference.
_KEEP = 40


# ─── Keys ─────────────────────────────────────────────────────────────────────


def _exact_key(g: dict) -> tuple:
    """A key for the surfaces at each integer of ``g``, which a factor moves:
    ``g`` itself, up to its sign."""
    if not g:
        return ()
    items = sorted(g.items())
    sign = 1.0 if min(g.items())[1] > 0 else -1.0
    return tuple((m, float(f"{sign * c:.12g}")) for m, c in items)


class _Keys:
    """Surface keys in one model's terms."""

    def __init__(self, st, text):
        self.st = st
        self.model = st._Model(text)
        st._recognize_clocks(self.model)
        self.constant = self.model.constant

    def poly(self, tree, switched=None) -> dict:
        return self.model.poly(tree, switched)

    def kinks(self, tree) -> list:
        """The kinks (``abs``, ``max``, ``min``, ``clamp``) in ``tree`` and in
        the functions and derived parameters it reads, each with its sides."""
        st = self.st
        out = []
        seen: set[str] = set()
        todo = [tree]
        while todo:
            for n in st._walk(todo.pop()):
                if isinstance(n, st.Func) and n.name == "abs" and len(n.args) == 1:
                    out.append((n, (n.args[0], st.Neg(n.args[0]))))
                elif isinstance(n, st.Func) and n.name in ("max", "min", "clamp"):
                    out.append((n, tuple(n.args)))
                elif st._is_name(n) and n.name not in seen and self.model.has_body(n.name):
                    seen.add(n.name)
                    body = self.model.body(n.name)
                    if body is not None:
                        todo.append(body)
        return out

    def zero(self, g: dict) -> tuple:
        return ("zero", self.st._poly_key(g, self.constant))

    def residual_keys(self, tree, surfaces="zero", knots=()) -> set:
        """The key of a residual's own surfaces, and of each edge where it
        holds a kink (``abs``, ``max``, ``min``): the residual with the kink
        put as each of its sides, every combination up to 16."""
        st = self.st
        kinks = self.kinks(tree)
        variants = [self.poly(tree)]
        if kinks and math.prod(len(s) for _, s in kinks) <= 16:
            switched = {id(n): ("k", i) for i, (n, _) in enumerate(kinks)}
            g = self.poly(tree, switched)
            variants = [g]
            for i, (_, sides) in enumerate(kinks):
                nxt = []
                for v in variants:
                    for side in sides:
                        sub = st._substitute(v, ("k", i), self.poly(side, switched))
                        if sub is not None:
                            nxt.append(sub)
                variants = nxt or variants
            variants.append(self.poly(tree))
        out = set()
        for v in variants:
            if surfaces == "zero":
                out.add(self.zero(v))
            else:
                out.add((surfaces, _exact_key(v), tuple(knots)))
        return out

    def switch_keys(self, s) -> set:
        keys = self.residual_keys(s.residual, s.surfaces, s.knots)
        if s.construct == "table":
            # Today stops at a table's knots by what it is read at.
            index = s.residual
            if isinstance(index, self.st.Time):
                keys.add(("table", "time"))
            elif getattr(index, "name", None):
                keys.add(("table", index.name))
        return keys

    def today_keys(self, text: str) -> tuple[set, str]:
        """The keys of one of today's entries, and how it was read: a
        comparison (``compare``), one of today's rewritten step forms
        (``step``), or a call whose every switch is a stop (``call``)."""
        st = self.st
        tree = self.model.parse(text)
        compares = []
        stack = [tree]
        while stack:
            n = stack.pop()
            if isinstance(n, st.Logic):
                stack.extend(n.children)
            elif isinstance(n, st.Compare):
                compares.append(n)
        if not compares:
            keys = set()
            for site in st._sites(tree, "today", "today", self.model):
                keys |= self.residual_keys(site.residual, site.surfaces, site.knots)
            return keys, "call"
        keys = set()
        how = "compare"
        for c in compares:
            step = self._step_form(c)
            if step is not None:
                keys.add(step)
                how = "step"
            else:
                keys |= self.residual_keys(st._minus(c.left, c.right))
        return keys, how

    def _step_form(self, c) -> tuple | None:
        """Today's ``sin(pi*(u))<0`` (each integer of u) or ``cos(pi*(u))<0``
        (each half-integer), read back: exactly the text
        ``_switch_sensitivity._turn_atoms`` writes, pi as
        ``repr(math.pi)`` leading the product, so that a model's own
        ``sin(100*t) > 0`` is read as the comparison it is."""
        st = self.st
        side = c.left
        if not (
            c.op == "<"
            and isinstance(c.right, st.Num)
            and c.right.value == 0
            and isinstance(side, st.Func)
            and side.name in ("sin", "cos")
            and len(side.args) == 1
        ):
            return None
        lead = side.args[0]
        while isinstance(lead, st.Arith) and lead.op in ("*", "/"):
            lead = lead.left
        if not (isinstance(lead, st.Num) and lead.text == repr(math.pi)):
            return None
        arg = self.poly(side.args[0])
        scaled = {m: v / math.pi for m, v in arg.items()}
        surfaces = "integers" if side.name == "sin" else "half-integers"
        return (surfaces, _exact_key(scaled), ())


# ─── One model, in its own process ────────────────────────────────────────────


@contextlib.contextmanager
def _quiet_fd2():
    """The engine's warnings go to file descriptor 2 from C++."""
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _load(path: Path):
    import bngsim

    # The loaders' warnings (a rewritten rate law, a unit) are no part of a row.
    with (
        _quiet_fd2(),
        contextlib.redirect_stderr(open(os.devnull, "w")),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        if path.suffix == ".net":
            return bngsim.Model.from_net(str(path))
        return bngsim.Model.from_sbml(str(path))


#: The calls whose every argument is part of the residual of a switch of
#: theirs: a switch in any argument is inside that residual.
_RESIDUAL_CALLS = frozenset(
    ("floor", "ceil", "trunc", "frac", "round", "rint", "mod", "abs", "max", "min", "sgn",
     "sign", "roundn", "clamp", "iclamp", "inrange", "equal", "not_equal")
)  # fmt: skip


def _nested(s, tree, st) -> bool:
    """Whether a switch sits inside another switch's residual: a proper
    ancestor on its path is a comparison, a call of
    :data:`_RESIDUAL_CALLS`, a ``%``, or a value read as a truth value that
    is a switch of its own. Today's code writes the outer condition with the
    inner switch in it, and lists no surface of the inner one's."""
    node = tree
    parent = None
    for k, i in enumerate(s.path):
        if (
            isinstance(node, st.Compare)
            or (isinstance(node, st.Func) and node.name in _RESIDUAL_CALLS)
            or (isinstance(node, st.Arith) and node.op == "%")
            or (
                parent is not None
                and st._read_as_truth(parent, s.path[k - 1])
                and st._needs_truth_switch(node)
            )
        ):
            return True
        parent, node = node, node.children[i]
    return False


def _reason(s, trees, st) -> str:
    """Why a switch of the table has no surface in today's lists."""
    if s.where in ("event assignment", "event delay", "event priority"):
        return "event expression, read only when its event fires"
    if s.where == "algebraic":
        return "algebraic equation"
    if s.reads == "parameter":
        return "reads parameters only: no crossing in a run"
    if s.construct == "truth":
        return "a value read as a truth value (true where not 0)"
    if s.holds in ("==", "!="):
        return "an equality"
    if not s.in_rhs and s.where != "event trigger":
        return "in an expression no rate law reads"
    if s.construct == "table":
        if isinstance(s.residual, st.Time):
            return "a table read at time whose knots today skips: samples of a smooth signal"
        return "a table read at what is not a unit-rate counter: no stop today (#1657)"
    if _nested(s, trees[(s.where, s.owner)], st):
        return "inside another switch's residual"
    return "unexplained"


# ─── The engine's view: what a switch reads, its clocks, its kind ─────────────
#
# The keys above are the pass's own (its polynomials, its key), so a wrong
# residual both sides share would match itself. These checks share nothing
# with the pass but its parser and its residual: the engine binds each name
# of an expression and refreshes each observable and function at a state, as
# a run does, and the probe asks what moves.

#: A value is unmoved where it is the same float. An ``if``'s change in value
#: across a surface shrinks where it falls by this factor from a bracket a
#: millionth as wide as the first to one at rounding.
_SHRINK = 1e-4


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


class _Probe:
    """Values of expressions as the engine computes them, at states and
    times the probe picks.

    ``core.compute_derivs(t, y)`` refreshes the observables and functions at
    ``(t, y)``, as a step of a run does; ``core.evaluate_over_times`` then
    reads an expression with the engine's own names and those values. Three
    bases are drawn from the model's state, each species moved by a random
    factor and offset, so that a value at 0 is not 0."""

    def __init__(self, model, table, seed: int):
        import numpy as np

        self.np = np
        self.core = model._core
        self.y0 = np.asarray(model.get_state(), dtype=float)
        y0 = np.abs(self.y0)
        self.n = len(y0)
        self.clock_idx = np.array(sorted(c.species for c in table.clocks), dtype=int)
        self.is_clock = np.zeros(self.n, dtype=bool)
        self.is_clock[self.clock_idx] = True
        self.rng = np.random.default_rng(seed)
        top = float(np.max(y0)) if self.n and np.max(y0) > 0 else 1.0
        self.scale = top
        self.bases = [(self.draw(y0), t) for t in (0.0, 0.73, 11.9)]
        self.evaluations = 0

    def draw(self, y, which=None):
        """``y`` with the species ``which`` selects (all where ``None``)
        moved by a random factor and offset."""
        np = self.np
        moved = np.abs(y) * np.exp(self.rng.normal(0.0, 0.4, self.n)) + self.scale * (
            self.rng.uniform(0.05, 0.25, self.n)
        )
        return moved if which is None else np.where(which, moved, y)

    def at(self, y, t: float):
        """Refresh at ``(t, y)``; the derivatives, or ``None`` where the
        engine refuses the state."""
        np = self.np
        try:
            with np.errstate(all="ignore"):
                return np.asarray(self.core.compute_derivs(float(t), y), dtype=float)
        except Exception:  # noqa: BLE001 - a state the engine refuses is no answer
            return None

    def value(self, text: str, t: float) -> float | None:
        """``text`` at the last refreshed point, or ``None`` where the engine
        cannot compile it."""
        self.evaluations += 1
        try:
            return float(self.core.evaluate_over_times(text, [float(t)], 0.0)[0])
        except Exception:  # noqa: BLE001 - a text the engine cannot read is unchecked
            return None


def _check_reads(probe: _Probe, table, st) -> dict:
    """Each switch's ``reads`` against what moves its residual.

    At each base, four points: the base; every species moved; every species
    but the clocks moved; the time moved. A switch that reads parameters only
    moves at none of them; one that reads time, at none where the species
    alone move; one that reads clocks, at none where only other species move.
    A residual that moves where its reading says it cannot reads something
    the reading misses. A switch that reads state has nothing to check; the
    share of them that moves says the probe sees what a run reads."""
    texts = {}
    for s in table:
        if s.surfaces == "zero" or s.construct in ("mod", "table"):
            texts.setdefault(s.id, st.to_exprtk(s.residual))
    distinct = sorted(set(texts.values()))
    values: dict[str, list[dict[str, float | None]]] = {x: [] for x in distinct}
    nonclock = ~probe.is_clock
    for y, t in probe.bases:
        points = {
            "base": (y, t),
            "species": (probe.draw(y), t),
            "other species": (probe.draw(y, nonclock), t),
            "time": (y, t + 1.37 + 0.41 * t),
        }
        got: dict[str, dict[str, float | None]] = {x: {} for x in distinct}
        for label, (yy, tt) in points.items():
            ok = probe.at(yy, tt) is not None
            for x in distinct:
                got[x][label] = probe.value(x, tt) if ok else None
        for x in distinct:
            values[x].append(got[x])
    may_not_move = {
        "parameter": ("species", "other species", "time"),
        "time": ("species", "other species"),
        "clock": ("other species",),
        "state": (),
    }
    wrong, checked, unchecked, state_moved, state_still = [], 0, 0, 0, 0
    for s in table:
        x = texts.get(s.id)
        if x is None:
            continue
        seen = [v for v in values[x] if v["base"] is not None and math.isfinite(v["base"])]
        if not seen:
            unchecked += 1
            continue
        moved = sorted(
            {
                label
                for v in seen
                for label in ("species", "other species", "time")
                if v[label] is not None and not _same(v[label], v["base"])
            }
        )
        if s.reads == "state":
            state_moved += bool(moved)
            state_still += not moved
            continue
        checked += 1
        bad = [m for m in moved if m in may_not_move[s.reads]]
        if bad:
            wrong.append({"switch": repr(s), "reads": s.reads, "moved_by": bad})
    return {
        "reads_wrong": wrong,
        "reads_checked": checked,
        "reads_unchecked": unchecked,
        "state_moved": state_moved,
        "state_still": state_still,
    }


def _check_clocks(probe: _Probe, table) -> dict:
    """Each clock's rate against the engine's right-hand side: at each base,
    the clocks at rate 0 held and every other species (the clocks a reaction
    makes among them) and the time moved, a clock's derivative is one number,
    and 0 for one no reaction makes. A rate that reads a made clock, which
    grows, is not one number. ``clock_rates`` holds the rate each clock
    checked runs at at the model's own state and time 0, by species."""
    wrong, checked = [], 0
    found: dict[int, float] = {}
    if not len(table.clocks):
        return {"clocks_wrong": wrong, "clocks_checked": 0, "clock_rates": found}
    np = probe.np
    # The rate each clock runs at in the model, at its own state: at the
    # bases below, the clocks at rate 0 are moved too.
    own = probe.at(probe.y0, 0.0)
    moved = np.ones(probe.n, dtype=bool)
    moved[[c.species for c in table.clocks if not c.made]] = False
    rates: dict[int, list[list[float]]] = {c.species: [] for c in table.clocks}
    for y, t in probe.bases:
        per = [probe.at(probe.draw(y, moved), t + dt) for dt in (0.0, 2.9, 31.0 + 5 * t)]
        if any(d is None for d in per):
            continue
        for c in table.clocks:
            rates[c.species].append([float(d[c.species]) for d in per])
    for c in table.clocks:
        runs = [r for r in rates[c.species] if all(math.isfinite(v) for v in r)]
        if not runs:
            continue
        checked += 1
        if own is not None and math.isfinite(own[c.species]):
            found[c.species] = float(own[c.species])
        size = max(abs(v) for r in runs for v in r)
        varies = any(max(r) - min(r) > 1e-9 * size for r in runs)
        held_moves = not c.made and size != 0.0
        if varies or held_moves:
            wrong.append(
                {
                    "species": c.species,
                    "name": c.name,
                    "made": c.made,
                    "rates": [[float(f"{v:.6g}") for v in r] for r in runs],
                }
            )
    return {"clocks_wrong": wrong, "clocks_checked": checked, "clock_rates": found}


def _deciding_if(tree, path, st):
    """The ``if`` whose condition the node at ``path`` decides, through
    logical operators and ``not``, ``mand`` and ``mor``; ``None`` where there
    is none."""
    chain = []
    node = tree
    for i in path:
        chain.append((node, i))
        node = node.children[i]
    for parent, i in reversed(chain):
        if isinstance(parent, st.Logic) or (
            isinstance(parent, st.Func) and parent.name in ("not", "mand", "mor")
        ):
            continue
        return parent if isinstance(parent, st.If) and i == 0 else None
    return None


def _grid(lo: int, hi: int) -> list[float]:
    """Half-decades from 10**lo to 10**hi, off the round numbers a model's
    thresholds sit at, either sign, and 0: a surface may sit where no run
    goes, and the kind is claimed there too."""
    up = [1.0137 * 10 ** (k / 2) for k in range(2 * lo, 2 * hi + 1)]
    return [-v for v in reversed(up)] + [0.0] + up


class _KindProbe:
    """Whether the ``if`` a comparison decides is continuous across the
    comparison's surface, at the model's parameters.

    It walks lines through state and time (the time; each clock the
    condition reads; every species but the clocks scaled together; each
    species of the observables it reads) until the residual changes sign
    between two points, bisects to rounding, and asks whether the change is
    a zero (the residual shrinks with the bracket) or a pole (it grows), not
    a jump of the residual itself. There it reads the ``if``'s two branches at the same points, on either side: their
    difference shrinks with the bracket where the ``if`` is continuous, and
    stays where it jumps. Reading the branches, not the ``if``, sees a jump
    that another part of the condition hides at the probe's point
    (``if(X > c && Y > d, ...)`` with Y below d). A bend's readers are read
    there too: each expression that holds the ``if``, in it or through a
    function it reads, and holds no switch listed as a jump, must not jump
    either (``if(X > c, X - c, 0)/(X - c)`` is 0 below c and 1 above)."""

    _RANK = {None: 0, "continuous": 1, "unclear": 2, "jump": 3}

    def __init__(self, probe: _Probe, text, st):
        self.probe = probe
        self.st = st
        self.species = {name: i for i, name in enumerate(text.species)}
        self.observables = dict(text.observables)

    def lines(self, s, y, t):
        """Each line as ``(label, point, walk)``: ``point(v)`` is the state
        and time at ``v``, and ``walk`` the values of ``v`` to try."""
        np = self.probe.np

        def setting(i):
            def point(v):
                yy = y.copy()
                yy[i] = v
                return yy, t

            return point

        if s.reads in ("time", "clock", "state"):
            yield "time", (lambda v: (y, v)), _grid(-3, 7)
        for i in sorted(s.clocks):
            yield f"clock {i}", setting(i), _grid(-3, 7)
        if s.reads == "state":
            nonclock = ~self.probe.is_clock
            yield "species", (lambda v: (np.where(nonclock, y * v, y), t)), _grid(-4, 4)
            idx: set[int] = set()
            for name in sorted(s.names):
                if name in self.observables:
                    idx.update(j for j, _ in self.observables[name])
                elif name in self.species:
                    idx.add(self.species[name])
            for i in sorted(idx)[:6]:
                yield f"species {i}", setting(i), _grid(-8, 8)

    def value(self, point, v, text) -> float | None:
        y, t = point(v)
        if self.probe.at(y, t) is None:
            return None
        x = self.probe.value(text, t)
        return x if x is not None and math.isfinite(x) else None

    def check(self, s, node, every: bool, readers=()) -> tuple[str, str]:
        """``(verdict, line)``: ``continuous``, ``jump``, ``unclear`` (the
        change shrinks, but slower than a continuous one with a slope), or
        ``unchecked`` (no sign change found that is a zero or a pole). With ``every``,
        each sign change on each line is read, and the worst verdict kept: a
        surface of several parts (``X*(Y - d) > 0``) is read on each part a
        line crosses. A part no line crosses is not read."""
        st = self.st
        texts = (
            st.to_exprtk(s.residual),
            st.to_exprtk(node.then),
            st.to_exprtk(node.otherwise),
            tuple(readers),
        )
        worst, where = None, ""
        for y, t in self.probe.bases:
            for label, point, walk in self.lines(s, y, t):
                for verdict in self.walk(point, walk, texts):
                    if not every:
                        return verdict, label
                    if self._RANK[verdict] > self._RANK[worst]:
                        worst, where = verdict, label
                    if worst == "jump":
                        return worst, where
        return (worst or "unchecked"), where

    def walk(self, point, walk, texts):
        """The verdict at each sign change of the residual along ``walk``. A
        point where the residual is not finite is stepped over: the grid holds
        0, and a pole at 0 (``1 - c/X``) is a sign change to read."""
        g = texts[0]
        prev = None
        for x in walk:
            gx = self.value(point, x, g)
            if gx is None:
                continue
            if gx == 0.0:
                continue
            if prev is not None and (prev[1] > 0) != (gx > 0):
                verdict = self.bracket(point, prev, (x, gx), texts)
                if verdict is not None:
                    yield verdict
            prev = (x, gx)

    def narrow(self, point, lo, hi, g):
        """Bisect a sign change of ``g`` to rounding: ``(near, wide)``, the
        bracket there and one a millionth as wide as the first, or ``None``
        where the residual jumps there or the values give out. A point where
        the residual is exactly 0, or not finite, is stepped around, not
        stopped at: a branch may be 0/0 on the surface itself, and a midpoint
        may land on a pole (at 0, or at a parameter's value)."""
        width = abs(hi[0] - lo[0])
        wide = None
        for _ in range(80):
            if wide is None and abs(hi[0] - lo[0]) <= 1e-6 * width:
                wide = (lo, hi)
            mid = gm = None
            for f in (0.5, 0.382, 0.618, 0.25, 0.75):
                x = lo[0] + f * (hi[0] - lo[0])
                if x in (lo[0], hi[0]):
                    break
                gx = self.value(point, x, g)
                if gx is not None and gx != 0.0:
                    mid, gm = x, gx
                    break
            if mid is None or gm is None:
                break  # lo and hi are the points beside it
            if (gm > 0) == (lo[1] > 0):
                lo = (mid, gm)
            else:
                hi = (mid, gm)
        if wide is None:
            return None
        # A zero shrinks with the bracket, and a pole grows; the switch's
        # surface holds both, and the if switches at each. A residual that
        # does neither jumps there, at another switch's surface (a floor in
        # it), which is that switch's to read.
        g_near = max(abs(lo[1]), abs(hi[1]))
        g_far = max(abs(wide[0][1]), abs(wide[1][1]))
        if 1e-3 * g_far < g_near < 1e3 * g_far:
            return None
        return (lo, hi), wide

    def far(self, point, lo, hi, wide, g) -> list[tuple[float, float]]:
        """The brackets a far reading is made at: ``wide``, and one as wide
        centered on the near one ``(lo, hi)``, where the residual ``g`` has
        the near ends' signs at its ends. A change is read at its largest
        over the two. The bisection may leave the near bracket at the edge
        of the wide one, and that end at the base the line starts from, a
        point no less special than a draw: with every species 0 there, a
        rate 0 at both ends of ``wide`` by coincidence would read a change
        that shrinks as a jump. The centered one alone would read ``abs(X -
        c)`` the same at both its ends."""
        out = [(wide[0][0], wide[1][0])]
        half = 0.5 * abs(wide[1][0] - wide[0][0])
        mid = 0.5 * (lo[0] + hi[0])
        step = half if hi[0] > lo[0] else -half
        a, b = mid - step, mid + step
        ga, gb = self.value(point, a, g), self.value(point, b, g)
        if ga is None or gb is None or ga == 0.0 or gb == 0.0:
            return out
        if (ga > 0) == (lo[1] > 0) and (gb > 0) == (hi[1] > 0):
            out.append((a, b))
        return out

    def bracket(self, point, lo, hi, texts) -> str | None:
        """The verdict at a sign change, bisected to rounding, or ``None``
        where :meth:`narrow` gives none."""
        g, then, otherwise, readers = texts
        got = self.narrow(point, lo, hi, g)
        if got is None:
            return None
        (lo, hi), wide = got
        fars = self.far(point, lo, hi, wide, g)

        def apart(x):
            """The branches at ``x``, and how far apart they are; ``None``
            where either is not finite there (a branch may be read only on
            its own side, as ``sqrt(X - c)``)."""
            a, b = self.value(point, x, then), self.value(point, x, otherwise)
            return None if a is None or b is None else (abs(a - b), max(abs(a), abs(b)))

        near = [d for d in (apart(lo[0]), apart(hi[0])) if d is not None]
        far = [d for d in (apart(x) for pair in fars for x in pair) if d is not None]
        if not near or not far:
            return None
        verdict = _shrinks(near, far)
        # Each reader at the same points, as it is: its value must not jump
        # where the if's does not. One not finite beside the surface is not
        # read.
        for text in readers:
            if verdict == "jump":
                break
            ends = [self.value(point, x, text) for x in (lo[0], hi[0])]
            far_ends = [(self.value(point, x, text), self.value(point, y, text)) for x, y in fars]
            far_ends = [(u, v) for u, v in far_ends if u is not None and v is not None]
            if any(v is None for v in ends) or not far_ends:
                continue
            a, b = ends
            mine = _shrinks(
                [(abs(a - b), max(abs(a), abs(b)))], [(abs(u - v), 0.0) for u, v in far_ends]
            )
            if _VERDICT_RANK[mine] > _VERDICT_RANK[verdict]:
                verdict = mine
        return verdict


_VERDICT_RANK = {"continuous": 0, "unclear": 1, "jump": 2}


def _shrinks(near, far) -> str:
    """Whether a difference read beside a surface, as ``(difference,
    size)`` at the bracket's two ends, shrinks with the bracket from
    ``far``, read at brackets a million times as wide
    (:meth:`_KindProbe.far`), at its largest there."""
    d_near = max(d for d, _ in near)
    d_far = max(d for d, _ in far)
    size = max(v for _, v in near)
    if d_near == 0.0 or d_near <= _SHRINK * d_far or d_near <= 1e-9 * size:
        return "continuous"
    if d_near >= 0.5 * d_far:
        return "jump"
    return "unclear"


# The constructs whose kind is read from the ``if`` they decide.
_DECIDING = ("compare", "truth", "inrange", "equal", "not_equal")


# The kinks whose arguments are read as expressions of their own, as an
# ``if``'s branches are.
_KINKS = ("abs", "max", "min", "clamp", "iclamp")


class _Readers:
    """The expressions that hold a switch, in them or through the functions
    and derived parameters they read, as the engine's text: each a function,
    a derived parameter or an algebraic equation that holds no switch the
    table lists as a jump, and each branch of an ``if`` and argument of a
    kink in one that holds none either. A switch held in another's branch
    is one the pass reads there too: ``if(Y > d, if(X > c, X - c, 0)/(X - c),
    0)`` jumps at X = c where Y > d. Names are followed as written, apart
    from the pass's reading of them."""

    def __init__(self, table, trees, st):
        self.st = st
        self.trees = trees
        self.bodies = {o for (w, o) in trees if w in ("function", "parameter")}
        self.where = {o: w for (w, o) in trees if w in ("function", "parameter")}
        self.reads = {key: self._names(tree) for key, tree in trees.items()}
        self.reach: dict = {}
        self.owners = collections.defaultdict(list)
        for o in table:
            self.owners[(o.where, o.owner)].append(o)

    def _names(self, tree) -> frozenset[str]:
        st = self.st
        return frozenset(
            n.name for n in st._walk(tree) if st._is_name(n) and n.name in self.bodies
        )

    def _closure(self, names) -> frozenset[str]:
        seen: set[str] = set()
        todo = list(names)
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                todo.extend(self.reads[(self.where[name], name)])
        return frozenset(seen)

    def _reach(self, key) -> frozenset[str]:
        if key not in self.reach:
            self.reach[key] = self._closure(self.reads[key])
        return self.reach[key]

    def _all_bends(self, key, prefix, names) -> bool:
        held = [o for o in self.owners[key] if o.path[: len(prefix)] == prefix]
        for name in names:
            held.extend(self.owners[(self.where[name], name)])
        return all(o.kind == "bend" for o in held)

    def _branches(self, tree):
        """``(path, subtree)`` for each branch of an ``if`` and argument of a
        kink in ``tree``."""
        st = self.st
        stack = [(tree, ())]
        while stack:
            node, path = stack.pop()
            kids = node.children
            if isinstance(node, st.If):
                yield from ((path + (i,), kids[i]) for i in (1, 2))
            elif isinstance(node, st.Func) and node.name in _KINKS:
                yield from ((path + (i,), k) for i, k in enumerate(kids))
            stack.extend((k, path + (i,)) for i, k in enumerate(kids))

    def of(self, s) -> list[str]:
        out: list[str] = []
        named = s.where in ("function", "parameter")
        for key, tree in self.trees.items():
            if key[0] not in ("function", "parameter", "algebraic"):
                continue
            names = self._reach(key)
            if key != (s.where, s.owner) and not (named and s.owner in names):
                continue
            if self._all_bends(key, (), names):
                out.append(self.st.to_exprtk(tree))
                continue
            for path, sub in self._branches(tree):
                inner = self._closure(self._names(sub))
                mine = key == (s.where, s.owner) and s.path[: len(path)] == path
                if not (mine or (named and s.owner in inner)):
                    continue
                if self._all_bends(key, path, inner):
                    out.append(self.st.to_exprtk(sub))
        return list(dict.fromkeys(out))


def _check_kinds(probe: _Probe, text, table, trees, st) -> dict:
    """Each comparison's kind against the engine's values across its surface.

    A bend says the ``if`` it decides is continuous across the surface for
    every value of the parameters, so a jump at the model's own is a bend
    misread; every sign change the walks find is read. A jump is the safe
    reading; how many of those are continuous at the model's parameters is
    counted (the pass cannot show they are for every value), up to 40 a
    model, each at the first sign change found."""
    kp = _KindProbe(probe, text, st)
    rd = _Readers(table, trees, st)
    wrong: list[dict] = []
    counts = collections.Counter()
    jumps_probed = 0
    for s in table:
        if s.construct not in _DECIDING or s.reads == "parameter":
            continue
        node = _deciding_if(trees[(s.where, s.owner)], s.path, st)
        if node is None:
            continue
        if s.kind == "jump":
            if jumps_probed >= 40:
                continue
            jumps_probed += 1
        readers = rd.of(s) if s.kind == "bend" else ()
        verdict, line = kp.check(s, node, every=s.kind == "bend", readers=readers)
        counts[f"{s.kind}: {verdict}"] += 1
        if s.kind == "bend" and verdict == "jump":
            wrong.append({"switch": repr(s), "line": line})
    return {"kinds_wrong": wrong, "kinds": dict(counts)}


def _position(x: float, surfaces: str, knots) -> int:
    """Which side of a switch's surfaces a residual's value is on: its sign,
    the integer below it, the nearest integer, or the knots below it."""
    if surfaces == "zero":
        return (x > 0) - (x < 0)
    if surfaces == "integers":
        return math.floor(x)
    if surfaces == "half-integers":
        return math.floor(x + 0.5)
    return bisect.bisect_right(knots, x)


class _RateProbe(_KindProbe):
    """Whether the right-hand side, all of it, is continuous across a
    switch's surface: the contract's own reading of a bend (a jump is
    "where the right-hand side jumps"), read with no help from the pass. It
    walks the kind probe's lines to each sign change of the residual,
    bisects it to rounding, and reads every species' derivative on either
    side: each one's change must shrink with the bracket. A crossing where a
    switch the table lists as a jump changes side too (a surface the two
    share, or a floor in the residual) is that jump's, and is not read; nor
    is one where a jump's residual is read on one side only."""

    def __init__(self, probe: _Probe, text, st, table):
        super().__init__(probe, text, st)
        self.jumps = list(
            dict.fromkeys(
                (st.to_exprtk(s.residual), s.surfaces, tuple(s.knots))
                for s in table
                if s.kind == "jump" and s.reads != "parameter"
            )
        )
        self.beside_a_jump = 0

    def positions(self, point, x) -> list | None:
        y, t = point(x)
        if self.probe.at(y, t) is None:
            return None
        out = []
        for text, surfaces, knots in self.jumps:
            v = self.probe.value(text, t)
            out.append(
                None if v is None or not math.isfinite(v) else _position(v, surfaces, knots)
            )
        return out

    def bracket(self, point, lo, hi, texts) -> str | None:
        got = self.narrow(point, lo, hi, texts[0])
        if got is None:
            return None
        (lo, hi), wide = got
        if self.jumps:
            a, b = self.positions(point, lo[0]), self.positions(point, hi[0])
            if a is None or b is None:
                return None  # the right-hand side is not read there
            if a != b:
                self.beside_a_jump += 1
                return None
        np = self.probe.np
        fars = self.far(point, lo, hi, wide, texts[0])
        ends = [self.probe.at(*point(x)) for x in (lo[0], hi[0])]
        far_ends = [(self.probe.at(*point(x)), self.probe.at(*point(y))) for x, y in fars]
        if any(e is None for e in ends) or any(u is None or v is None for u, v in far_ends):
            return None
        a, b = ends
        finite = np.isfinite(a) & np.isfinite(b)
        for u, v in far_ends:
            finite &= np.isfinite(u) & np.isfinite(v)
        if not finite.any():
            return None
        worst = "continuous"
        for i in np.flatnonzero(finite):
            near = [(abs(a[i] - b[i]), max(abs(a[i]), abs(b[i])))]
            verdict = _shrinks(near, [(abs(u[i] - v[i]), 0.0) for u, v in far_ends])
            if _VERDICT_RANK[verdict] > _VERDICT_RANK[worst]:
                worst = verdict
        return worst


#: How many times the rate check draws the parameters anew, each moved by a
#: random factor.
_PARAMETER_DRAWS = 2

#: The rate check's draws at special values, after those: each parameter 0
#: or moved, one in two; and each -1, 0 or 1. A bend whose sides part only
#: where parameters are 0, equal or opposite (``max(0, X - c)/(k + X)`` at k
#: = -c, ``(X - c)/(X + c)`` at c = 0) is found at these, as a draw at
#: random never lands on such a value.
_SPECIAL_DRAWS = ("zeros", "lattice")


def _drawn(v: float, k: int, rng) -> float:
    """A parameter's value at the rate check's draw ``k`` (from 0), its
    value in the model ``v``."""
    special = k - _PARAMETER_DRAWS
    if special >= 0 and _SPECIAL_DRAWS[special] == "lattice":
        return float(rng.choice((-1.0, 0.0, 1.0)))
    if special >= 0 and rng.random() < 0.5:
        return 0.0
    return v * math.exp(rng.normal(0.0, 0.5)) if v != 0 else rng.uniform(0.05, 0.25)


def _check_rates(model, probe: _Probe, text, table, st, seed: int) -> dict:
    """Each switch the table lists as a bend, that the system reads and that
    a run can cross, against the right-hand side across its surface
    (:class:`_RateProbe`): at the model's parameters, and at
    :data:`_PARAMETER_DRAWS` draws of them, each parameter that is not
    derived moved by a random factor (one at 0 to a small number), and at
    the :data:`_SPECIAL_DRAWS`, in a clone. A bend is continuous for every
    value of the parameters, so a jump at any of them is a bend misread;
    one that is a bend only at the model's own values (``if(X > c, X - c +
    a, b)`` with a = b) is found at the draws. A parameter the engine will
    not write is left as it is."""
    bends = [
        s
        for s in table
        if s.kind == "bend" and s.reads != "parameter" and s.in_rhs and s.surfaces == "zero"
    ]
    out: dict = {"rates_wrong": [], "rates": {}, "rates_beside_a_jump": 0}
    if not bends:
        return out
    counts = collections.Counter()
    np = probe.np
    rng = np.random.default_rng(seed + 1)
    names = [n for n, body in text.parameters if body == ""]
    draws: list[tuple[str, _Probe]] = [("model", probe)]
    for k in range(_PARAMETER_DRAWS + len(_SPECIAL_DRAWS)):
        try:
            twin = model.clone()
        except Exception:  # noqa: BLE001 - a model the engine cannot copy is read at its own
            break
        for n in names:
            try:
                twin.set_param(n, float(_drawn(twin.get_param(n), k, rng)))
            except Exception:  # noqa: BLE001 - a parameter the engine will not write stays
                continue
        label = f"draw {k + 1}" if k < _PARAMETER_DRAWS else _SPECIAL_DRAWS[k - _PARAMETER_DRAWS]
        draws.append((label, _Probe(twin, table, seed + 2 + k)))
    for label, p in draws:
        rp = _RateProbe(p, text, st, table)
        for s in bends:
            verdict = "unchecked"
            line = ""
            for y, t in p.bases:
                for name, point, walk in rp.lines(s, y, t):
                    for v in rp.walk(point, walk, (st.to_exprtk(s.residual),)):
                        if verdict == "unchecked" or _VERDICT_RANK[v] > _VERDICT_RANK[verdict]:
                            verdict, line = v, name
                    if verdict == "jump":
                        break
                if verdict == "jump":
                    break
            counts[f"{'model' if label == 'model' else 'drawn'}: {verdict}"] += 1
            if verdict == "jump":
                out["rates_wrong"].append({"switch": repr(s), "line": line, "parameters": label})
        out["rates_beside_a_jump"] += rp.beside_a_jump
    out["rates"] = dict(counts)
    return out


def _engine_checks(model, text, table, trees, salt: bytes) -> dict:
    """What a switch reads, the clocks and the kinds, against the engine,
    with a seed drawn from ``salt`` (the model's file) so a rerun repeats."""
    from bngsim import _switch_table as st

    seed = int.from_bytes(hashlib.sha256(salt).digest()[:4], "little")
    out: dict = {}
    with _quiet_fd2():
        probe = _Probe(model, table, seed)
        out.update(_check_reads(probe, table, st))
        out.update(_check_clocks(probe, table))
        out.update(_check_kinds(probe, text, table, trees, st))
        out.update(_check_rates(model, probe, text, table, st, seed))
    out["probe_evaluations"] = probe.evaluations
    return out


def _rate_class(rates: list[float | None]) -> str:
    """The rate the clocks a switch reads were found at: 0, 1, another, or
    unchecked where the engine gave none."""
    if any(r is None for r in rates):
        return "rate unchecked"
    if all(r == 0.0 for r in rates):
        return "rate 0"
    if all(abs(r - 1.0) <= 1e-12 for r in rates):
        return "rate 1"
    return "another rate"


def _today_clocks_missed(model, table, switch_condition_scope) -> list[dict]:
    """Today's unit-rate counters that the table has no clock for: D7's
    clocks hold every one of today's."""
    try:
        today = switch_condition_scope(model._core).clocks
    except Exception as e:  # noqa: BLE001
        return [{"error": f"{type(e).__name__}: {str(e)[:200]}"}]
    mine = {c.species for c in table.clocks}
    return [{"name": n, "species": i} for n, i in sorted(today.items()) if i not in mine]


def check_one(path: Path) -> dict:
    from bngsim import _switch_table as st
    from bngsim._expr_tree import ExpressionSyntaxError
    from bngsim._switch_sensitivity import switch_condition_scope

    row: dict = {"file": str(path), "kind": path.suffix.lstrip(".")}
    try:
        model = _load(path)
    except Exception as e:  # noqa: BLE001 - a load the engine refuses is a row
        row["load_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
        return row

    t0 = time.perf_counter()
    try:
        text = st.ModelText.of(model)
        table = st.read_switches(text)
    except Exception as e:  # noqa: BLE001 - a table the pass cannot build is a row
        row["table_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return row
    row["seconds_table"] = round(time.perf_counter() - t0, 3)
    keys = _Keys(st, text)

    # Today's lists.
    today: list[tuple[str, str]] = []
    with _quiet_fd2():
        try:
            time_list = list(model.time_discontinuity_conditions())
            state_list = list(model.state_switch_root_conditions())
        except Exception as e:  # noqa: BLE001
            row["today_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            time_list, state_list = [], []
    registered = set(getattr(model, "_time_disc_conditions", ()) or ())
    for c in time_list:
        today.append(("registered" if c in registered else "time", c))
    for c in state_list:
        today.append(("state", c))
    today_keys: list[tuple[str, str, set, str]] = []
    unread: list[dict] = []
    for source, c in today:
        try:
            k, how = keys.today_keys(c)
        except ExpressionSyntaxError as e:
            unread.append({"source": source, "text": c[:300], "error": str(e)[:200]})
            continue
        today_keys.append((source, c, k, how))
    # A table's knots, where today stops at them: a table read at time, or
    # at an observable that is a unit-rate counter (table_function_stops).
    with _quiet_fd2():
        try:
            breaks = model.table_function_breaks()
            counters = set(switch_condition_scope(model._core).clocks) if breaks else set()
        except Exception as e:  # noqa: BLE001
            row["today_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            breaks, counters = [], set()
    for kind, obs_idx, _, _ in breaks:
        index = "time" if kind == "time" else text.observables[obs_idx][0]
        if index == "time" or index in counters:
            today_keys.append(("table", f"table read at {index}", {("table", index)}, "table"))
    event_keys: set = set()
    for e in text.events:
        if e.trigger:
            for site in st._sites(keys.model.parse(e.trigger), "event", e.id, keys.model):
                event_keys |= keys.residual_keys(site.residual, site.surfaces, site.knots)

    listed = set().union(*(k for _, _, k, _ in today_keys))
    trees = {(where, owner): tree for where, owner, tree in st._expressions(st._Model(text))}

    switch_keys = [keys.switch_keys(s) for s in table]
    all_here = set().union(*switch_keys) if switch_keys else set()

    reasons = collections.Counter()
    here_only: list[dict] = []
    classes = collections.Counter()
    clock_matched: list[tuple] = []
    matched = matched_trigger = 0
    for s, k in zip(table, switch_keys, strict=True):
        if k & listed:
            # On one of today's lists: what the switch reads beside where
            # today puts it. The probe below checks the reading.
            matched += 1
            lists = sorted({src for src, _, tk, _ in today_keys if tk & k})
            classes[f"{s.reads} | {'+'.join(lists)}"] += 1
            if s.reads == "clock":
                clock_matched.append((s, "+".join(lists)))
            continue
        if k & event_keys:
            # In an event's trigger, which today roots on as a whole: the
            # trigger's switches are found by the pass's own walk, so this is
            # no match with today's code.
            matched_trigger += 1
            continue
        why = _reason(s, trees, st)
        reasons[why] += 1
        if len(here_only) < _KEEP or why == "unexplained":
            here_only.append({"switch": repr(s), "why": why})
    today_only = [
        {"source": src, "text": c[:300], "read_as": how}
        for src, c, k, how in today_keys
        if not (k & all_here)
    ]
    t1 = time.perf_counter()
    engine = _engine_checks(model, text, table, trees, path.read_bytes())
    rates = engine.pop("clock_rates", {})
    row.update(engine)
    # Each clock switch on today's lists by the rate its clocks were found at,
    # and whether an event sets one.
    event_set = {c.species for c in table.clocks if c.event_set}
    clock_classes = collections.Counter(
        f"{lists} | {_rate_class([rates.get(i) for i in sorted(s.clocks)])}"
        + (", set by an event" if event_set & set(s.clocks) else "")
        for s, lists in clock_matched
    )
    row["today_clocks_missed"] = _today_clocks_missed(model, table, switch_condition_scope)
    row["seconds_probe"] = round(time.perf_counter() - t1, 3)
    row.update(
        n_switches=len(table),
        n_surfaces=len({s.surface for s in table}),
        by_reads=dict(collections.Counter(s.reads for s in table)),
        by_kind=dict(collections.Counter(s.kind for s in table)),
        by_where=dict(collections.Counter(s.where for s in table)),
        n_clocks=len(table.clocks),
        n_clocks_made=sum(c.made for c in table.clocks),
        n_delayed=sum(s.delayed for s in table),
        n_today=len(today),
        n_events=len(text.events),
        matched=matched,
        matched_trigger=matched_trigger,
        here_only_reasons=dict(reasons),
        here_only=here_only,
        today_only=today_only,
        today_unread=unread,
        classes=dict(classes),
        clock_classes=dict(clock_classes),
        marks=[
            {
                "switch": repr(table[m.switch]),
                "side": m.side,
                "op": m.op,
                "owner": m.owner,
                "text": m.text[:200],
                "on_surface": m.on_surface,
            }
            for m in table.marks
        ],
        unresolved=sorted(table.unresolved),
    )
    return row


# ─── The suite's declarations ─────────────────────────────────────────────────

#: The cases whose declarations the table does not match, each with what the
#: table has and why. The suite declares a case's surfaces as a run meets
#: them; the table lists one switch per comparison or kink, and a switch's
#: surface is the zero set of its residual, which can have more than one part.
_SUITE_KNOWN: dict[str, tuple[dict[tuple[str, str], int], str]] = {
    "table_index_function": (
        {("time", "jump"): 1},
        "one table, one switch: its knots are its surfaces, two of them changing its value",
    ),
    "triangle_time": (
        {("time", "bend"): 2},
        "max(0, 1 - abs(u)): the abs is one surface, the max's residual has two zeros",
    ),
    "triangle_clock": ({("state", "bend"): 2}, "as triangle_time, at a clock"),
    "clock_triangle_weak": ({("state", "bend"): 2}, "as triangle_time, at a clock"),
    "coupling_triangle": ({("state", "bend"): 2}, "as triangle_time, at a clock"),
    "event_unlisted_value": (
        {("state", "jump"): 2, ("time", "jump"): 2},
        "y is a clock at rate 0 that an event sets, which the table reads as a clock "
        "and this check folds to state; the floor inside the comparison is a switch "
        "of its own; the two triggers are switches too",
    ),
    "event_double_apart": (
        {("time", "jump"): 3},
        "time()==0.3 and time()>=0.3 share one surface",
    ),
    "event_trigger_step": (
        {("state", "jump"): 1, ("time", "jump"): 1},
        "the trigger holds an if over time, a switch of its own",
    ),
    "counter_onset_sbml": (
        {("state", "jump"): 1, ("state", "bend"): 1},
        "the onset is continuous only where a parameter is above 1, so it is listed as a jump",
    ),
    "mod_state": (
        {("state", "jump"): 2},
        "the mod's jumps at integers are inside the comparison, a switch of their own",
    ),
}


def suite() -> int:
    """The table against each discontinuity-suite case's declared switches:
    one per surface, its kind, and what it reads. The suite declares every
    clock switch ``state``, so this check folds the table's ``clock`` into
    ``state`` and compares the counts of ``(reads, kind)`` per case, not
    switch by switch; the engine checks below and in each corpus row tell a
    clock from state, and a bend from a jump, switch by switch.

    Prints every case that differs, and returns how many differ other than
    as :data:`_SUITE_KNOWN` says, with every case where the engine checks
    find a reading, a clock or a kind wrong."""
    sys.path.insert(0, str(_REPO / "parity_checks" / "discontinuity"))
    import _cases  # noqa: PLC0415
    import _sweep  # noqa: PLC0415
    from bngsim import _switch_table as st

    differ = known = 0
    kinds = collections.Counter()
    for case in _cases.CASES:
        with _quiet_fd2():
            model = _sweep.load(case)
            text = st.ModelText.of(model)
            table = st.read_switches(text)
        trees = {(w, o): t for w, o, t in st._expressions(st._Model(text))}
        engine = _engine_checks(model, text, table, trees, case.name.encode())
        kinds.update(engine["kinds"])
        wrong = (
            engine["reads_wrong"]
            + engine["clocks_wrong"]
            + engine["kinds_wrong"]
            + engine["rates_wrong"]
        )
        if wrong:
            differ += 1
            print(f"{case.name}: the engine disagrees: {wrong}")
        # One entry per surface the right-hand side or an event trigger has:
        # a jump where any switch on it jumps.
        surfaces: dict[int, tuple[str, str]] = {}
        for s in table:
            if not (s.in_rhs or s.where == "event trigger"):
                continue
            reads = "state" if s.reads == "clock" else s.reads
            kind = surfaces.get(s.surface, (reads, s.kind))[1]
            surfaces[s.surface] = (reads, "jump" if "jump" in (kind, s.kind) else "bend")
        got = collections.Counter(surfaces.values())
        want = collections.Counter((w.reads, w.effect) for w in case.switches)
        if got == want:
            continue
        expected, why = _SUITE_KNOWN.get(case.name, (None, ""))
        if got == collections.Counter(expected or {}):
            known += 1
            print(f"{case.name}: declared {dict(want)}, table {dict(got)}: known, {why}")
            continue
        differ += 1
        print(f"{case.name}: declared {dict(want)}, table {dict(got)}: NOT KNOWN")
        for s in table:
            print(f"    {s!r}{'' if s.in_rhs else '  (no rate law reads it)'}")
    print(f"engine's kinds: {dict(sorted(kinds.items()))}")
    print(f"{len(_cases.CASES)} cases: {known} differ as known, {differ} otherwise")
    return differ


# ─── The sweep ────────────────────────────────────────────────────────────────


def _is_sbml(path: Path) -> bool:
    """SBML, not the BioNetGen XML NFsim reads, whose root is also <sbml>."""
    data = path.read_bytes()
    return b"<sbml" in data and b"ListOfMoleculeTypes" not in data


# Directories whose files are not models to read: the discontinuity suite's
# (``--suite`` reads those), and a suite's ``runs``, its own output, which
# git ignores (bng_parity writes a copy of each network it runs there).
_SKIP_DIRS = frozenset(("discontinuity", "runs"))


def _files(args) -> list[Path]:
    """The files under the directories given, once each by content."""
    found: list[Path] = []

    def under(d: str, pattern: str) -> list[Path]:
        """The files under ``d``, but for those in a skipped directory
        below it: a directory given is read whatever its own path holds."""
        root = Path(d).expanduser()
        return sorted(
            p for p in root.rglob(pattern) if not _SKIP_DIRS & set(p.relative_to(root).parts[:-1])
        )

    for d in args.net or ():
        found += under(d, "*.net")
    for d in args.sbml or ():
        found += [p for p in under(d, "*.xml") if _is_sbml(p)]
    files: list[Path] = []
    digests: set[str] = set()
    for p in found:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest not in digests:
            digests.add(digest)
            files.append(p)
    return files


def _run_child(path: Path, timeout: float) -> dict:
    cmd = [sys.executable, __file__, "--one", str(path)]
    t0 = time.monotonic()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"file": str(path), "error": f"timed out after {timeout:.0f} s"}
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-3:]
        return {"file": str(path), "error": f"exit {done.returncode}: {' | '.join(tail)[:500]}"}
    row = json.loads(done.stdout.strip().splitlines()[-1])
    row["seconds"] = round(time.monotonic() - t0, 2)
    return row


def sweep(args) -> None:
    files = _files(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out.exists() and args.resume:
        seen = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    todo = [p for p in files if str(p) not in seen]
    print(f"{len(files)} files, {len(todo)} to run", file=sys.stderr)
    with open(out, "a") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_run_child, p, args.timeout): p for p in todo}
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", file=sys.stderr)


def summary(path: str, show: int) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    built = [r for r in rows if "n_switches" in r]
    print(
        f"files: {len(rows)}; tables built: {len(built)}; load refused: "
        f"{sum('load_error' in r for r in rows)}; table errors: "
        f"{sum('table_error' in r for r in rows)}; today's lists failed: "
        f"{sum('today_error' in r for r in rows)}; child errors: "
        f"{sum('error' in r for r in rows)}"
    )
    with_switches = [r for r in built if r["n_switches"]]
    total = collections.Counter()
    for key in (
        "by_reads",
        "by_kind",
        "by_where",
        "here_only_reasons",
        "classes",
        "clock_classes",
    ):
        c = collections.Counter()
        for r in built:
            c.update(r.get(key, {}))
        total[key] = sum(c.values())
        print(f"{key}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    print(
        f"models with switches: {len(with_switches)}; switches: "
        f"{sum(r['n_switches'] for r in built)}; surfaces: "
        f"{sum(r['n_surfaces'] for r in built)}; on today's lists: "
        f"{sum(r['matched'] for r in built)}; in an event's trigger only: "
        f"{sum(r.get('matched_trigger', 0) for r in built)}; clocks: "
        f"{sum(r['n_clocks'] for r in built)} "
        f"({sum(r['n_clocks_made'] for r in built)} made by a reaction); switches reading a "
        f"delayed value: {sum(r['n_delayed'] for r in built)}"
    )
    print(
        f"today's entries: {sum(r['n_today'] for r in built)}; not in the table: "
        f"{sum(len(r['today_only']) for r in built)}; not read back: "
        f"{sum(len(r['today_unread']) for r in built)}"
    )
    kinds = collections.Counter()
    rates = collections.Counter()
    for r in built:
        kinds.update(r.get("kinds", {}))
        rates.update(r.get("rates", {}))
    print(
        "the engine's view: reads checked "
        f"{sum(r.get('reads_checked', 0) for r in built)} (unchecked "
        f"{sum(r.get('reads_unchecked', 0) for r in built)}), wrong "
        f"{sum(len(r.get('reads_wrong', ())) for r in built)}; state switches that moved "
        f"{sum(r.get('state_moved', 0) for r in built)} of "
        f"{sum(r.get('state_moved', 0) + r.get('state_still', 0) for r in built)}; "
        f"clocks checked {sum(r.get('clocks_checked', 0) for r in built)}, wrong "
        f"{sum(len(r.get('clocks_wrong', ())) for r in built)}; kinds wrong "
        f"{sum(len(r.get('kinds_wrong', ())) for r in built)}; bends whose rates jump "
        f"{sum(len(r.get('rates_wrong', ())) for r in built)}; today's counters with no "
        f"clock {sum(len(r.get('today_clocks_missed', ())) for r in built)}"
    )
    print(
        "kind (the table's: the engine's): "
        + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    )
    print(
        "the rates across each bend (parameters: the engine's): "
        + ", ".join(f"{k} {v}" for k, v in sorted(rates.items()))
        + f"; crossings beside a jump, not read: "
        f"{sum(r.get('rates_beside_a_jump', 0) for r in built)}"
    )
    slow = sorted(built, key=lambda r: -r.get("seconds_table", 0))[:5]
    print(
        "slowest tables: "
        + ", ".join(f"{Path(r['file']).name} {r['seconds_table']} s" for r in slow)
    )
    names = collections.Counter(n for r in built for n in r.get("unresolved", ()))
    if names:
        print(f"unresolved names: {dict(names.most_common(20))}")
    probe = sorted(built, key=lambda r: -r.get("seconds_probe", 0))[:5]
    print(
        "slowest engine checks: "
        + ", ".join(f"{Path(r['file']).name} {r.get('seconds_probe')} s" for r in probe)
    )
    print("\n## The engine disagrees")
    for r in built:
        for key in (
            "reads_wrong",
            "clocks_wrong",
            "kinds_wrong",
            "rates_wrong",
            "today_clocks_missed",
        ):
            for d in r.get(key, ()):
                print(json.dumps({"file": r["file"], "check": key, **d})[:600])
    print("\n## Today's, not the table's")
    for r in built:
        for d in r["today_only"] + r["today_unread"]:
            print(json.dumps({"file": r["file"], **d})[:600])
    print("\n## The table's, not today's: unexplained")
    for r in built:
        for d in r["here_only"]:
            if d["why"] == "unexplained":
                print(json.dumps({"file": r["file"], **d})[:600])
    print(f"\n## The table's, not today's: up to {show} of each reason")
    shown = collections.Counter()
    for r in built:
        for d in r["here_only"]:
            if d["why"] != "unexplained" and shown[d["why"]] < show:
                shown[d["why"]] += 1
                print(json.dumps({"file": r["file"], **d})[:600])
    print("\n## D8 marks")
    for r in built:
        for m in r["marks"]:
            print(json.dumps({"file": r["file"], **m})[:600])
    print("\n## Errors")
    for r in rows:
        for k in ("error", "table_error", "today_error"):
            if k in r:
                print(json.dumps({"file": r["file"], k: r[k]})[:600])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--net", action="append", help="a directory of .net files (recursive)")
    ap.add_argument("--sbml", action="append", help="a directory of SBML .xml files (recursive)")
    ap.add_argument("--out", help="the JSON-lines file to append rows to")
    ap.add_argument("--resume", action="store_true", help="skip files --out already has")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per model")
    ap.add_argument("--summary", help="print the totals of a JSON-lines file")
    ap.add_argument("--show", type=int, default=5, help="examples of each reason --summary shows")
    ap.add_argument("--suite", action="store_true", help="check the suite's declared switches")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(check_one(Path(args.one))))
    elif args.summary:
        summary(args.summary, args.show)
    elif args.suite:
        sys.exit(1 if suite() else 0)
    elif args.out:
        sweep(args)
    else:
        ap.error("give --out with --net/--sbml, --summary, or --suite")


if __name__ == "__main__":
    main()
