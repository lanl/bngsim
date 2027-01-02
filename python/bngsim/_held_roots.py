"""The surfaces a held run finds as it goes (issue #2055).

A switch on the state, or on a time no formula gives, has no crossing the
schedule can place, so the run finds it: each step looks for a sign change of
the switch's residual. This module works out what the run needs for that, once
per model: the surfaces with their exact partials, the slots read off each,
the slots that follow from other slots alone, the triggers of the events the
run finds in the same way, and how large the terms of each flow are.

It reads the held copy's texts as trees and writes trees back as text. It uses
no SymPy. ``docs/development/held-engine.md`` says how the run uses them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, NamedTuple, TypeVar

from ._bngsim_core import (
    HeldComparison,
    HeldDependent,
    HeldEventMeta,
    HeldEventRead,
    HeldEventRoot,
    HeldHolds,
    HeldParamPartial,
    HeldPartial,
    HeldRefusal,
    HeldRoot,
    HeldRootSlot,
    HeldSurfaceKind,
)
from ._crossing_schedule import (
    _ONE,
    _ZERO,
    _add,
    _contains_time,
    _div,
    _is_num,
    _mul,
    _normalize_node,
    _num,
    _sub,
    _subst,
    _try_diff,
)
from ._expr_tree import (
    Arith,
    Call,
    Compare,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
    parse,
    to_exprtk,
)
from ._held import _VALUED, _rebuild, _with_children, table_breaks, table_piece
from ._switch_table import _RATE_OF_PREFIX, ModelText

#: A partial by a parameter: its text, or ``None`` where it is 0 or not known; and whether it is
#: exact.
Partial = tuple["str | None", bool]


@dataclass(frozen=True)
class PlainTables:
    """What a plain run of a model with no event watches, and the slots it leaves to its rows.

    A switch that only outputs read turns nothing the run integrates, and a row reads it by its
    condition at the row's state (contract D17). Searching each step for where it turns took longer
    than the steps of a small model (issue #2551)."""

    roots: tuple
    dependents: tuple
    refusals: tuple
    #: The slots read at the rows, each after those it reads.
    at_rows: tuple


@dataclass(frozen=True)
class RootTables:
    """What :func:`root_tables` works out for a model."""

    roots: tuple = ()
    dependents: tuple = ()
    refusals: tuple = ()
    flow_scales: tuple = ()
    rooted_slots: frozenset[int] = frozenset()
    #: The partial of a root's residual by a parameter, from the root's index and the name.
    root_partial: Callable[[int, str], Partial] | None = None
    event_roots: tuple = ()
    event_meta: tuple = ()
    #: By switch, the events whose triggers read it.
    switch_to_events: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    #: By switch, for the comparisons of a counter clock in triggers: whether the trigger holds at
    #: the crossing itself, where the comparison turns it (``_Events._note_threshold``).
    holds_at_crossing: Mapping[int, bool] = field(default_factory=dict)
    #: By switch, for the comparisons of a counter clock that crosses its threshold with no jump:
    #: whether the comparison is true at the crossing itself (``q >= c``, not ``q > c``).
    true_on_threshold: Mapping[int, bool] = field(default_factory=dict)
    #: The equalities of the time in triggers that the schedule has no instants of, by event.
    equalities_not_placed: tuple[tuple[int, Any], ...] = ()
    has_scheduled_events: bool = False
    any_event_moves_schedule: bool = False
    #: The same as ``root_partial`` for ``event_roots``.
    event_root_partial: Callable[[int, str], Partial] | None = None
    #: The surfaces of the jump switches the events read (:func:`_event_reads`).
    event_reads: tuple = ()
    #: These tables as a plain run takes them, where it leaves slots to its rows.
    plain: PlainTables | None = None

    @property
    def finds_surfaces(self) -> bool:
        """Whether a run has a slot to read off a surface as it goes."""
        return bool(self.roots or self.dependents)

    def roots_for(self, columns: Sequence[str]) -> list:
        """The roots of a run with the parameter columns ``columns``."""
        return _with_partials(self.roots, columns, self.root_partial)

    def fill(self, plan, columns: Sequence[str], *, plain: bool = False) -> None:
        """Gives a run's ``plan`` what it needs of these tables, with the partials by the
        parameters of ``columns``. ``plain``: it has no columns, and rows to read."""
        if plain and self.plain is not None:
            plan.roots = _with_partials(self.plain.roots, (), None)
            plan.dependents = list(self.plain.dependents)
            plan.at_rows = list(self.plain.at_rows)
            plan.flow_scales = list(self.flow_scales) if self.plain.roots else []
            plan.refusals = list(self.plain.refusals)
            return
        if self.finds_surfaces:
            plan.roots = self.roots_for(columns)
            plan.dependents = list(self.dependents)
            plan.flow_scales = list(self.flow_scales)
        if self.event_roots:
            plan.event_roots = _with_partials(self.event_roots, columns, self.event_root_partial)
        if self.event_meta:
            plan.event_meta = list(self.event_meta)
        if self.event_reads:
            plan.event_reads = list(self.event_reads)
        if self.refusals:
            plan.refusals = list(self.refusals)


def root_tables(core, held, schedule, slots_of) -> RootTables:
    """The tables of the model of ``core``, whose held copy is ``held`` and whose crossing
    schedule is ``schedule``. ``slots_of``: by switch, the slots its crossing can change."""
    refusals = _refusals(held)
    time_roots = {sw.switch_id for sw in schedule.switches if sw.form == "root_on_t"}
    rooted: set[int] = set()
    for sid in {s.id for s in held.table if s.reads == "state"} | time_roots:
        rooted.update(slots_of.get(sid, ()))
    counted = [
        s for s in held.table if s.clocks and s.construct == "compare" and s.holds in (">", ">=")
    ]
    if not rooted and not core.n_events and not counted:
        return RootTables(refusals=refusals)

    names = _Names(core, held)
    partials = _Partials(names)
    surfaces, probes = _surfaces(held, sorted(rooted), names, partials)
    reads = _SlotReads(names, held.slots, probes)
    roots = _roots(surfaces, reads)
    watched = {gp.species for root in roots for gp in root.gx}
    dependents = _dependents(probes, held, names, reads)
    plain = None
    if not core.n_events:
        plain = _plain_tables(held, surfaces, roots, probes, dependents, refusals, names, reads)
    events = _Events(schedule, held, slots_of, rooted, time_roots, names, partials, reads)
    events.work_out(core.n_events)
    return RootTables(
        roots=roots,
        dependents=dependents,
        refusals=refusals,
        flow_scales=_flow_scales(names, watched) if watched else (),
        rooted_slots=frozenset(rooted),
        root_partial=_ByParameter([s.node for s in surfaces], partials),
        event_roots=tuple(events.roots),
        event_meta=tuple(events.meta),
        switch_to_events=events.of_switch,
        holds_at_crossing=events.holds_at_crossing,
        true_on_threshold={
            s.id: s.holds == ">=" for s in counted if events.cannot_jump(s.residual)
        },
        equalities_not_placed=tuple(events.equalities_not_placed),
        has_scheduled_events=events.any_scheduled,
        any_event_moves_schedule=any(meta.moves_schedule for meta in events.meta),
        event_root_partial=(_ByParameter(events.residuals, partials) if events.roots else None),
        event_reads=_event_reads(held, surfaces, roots, names, partials, reads),
        plain=plain,
    )


#: What a root has whatever the run's columns are.
_PLAIN = {
    HeldRoot: (
        "residual_expr",
        "gt_expr",
        "gx",
        "surface_kind",
        "knots",
        "slots",
        "reads_slots",
        "reads_state",
        "has_jump",
        "fades",
        "grad_complete",
    ),
    HeldEventRoot: (
        "event_idx",
        "residual_expr",
        "gt_expr",
        "gx",
        "has_residual",
        "has_steps",
        "comparisons",
        "around",
        "reads_state",
        "grad_complete",
        "is_equality",
    ),
}


def _with_partials(roots, columns: Sequence[str], partial_of) -> list:
    """``roots``, or where a run has parameter columns a copy of each with its partials by them.
    A root with a column whose partial is not known has none, and ``gp_complete`` is false. So
    has an event's root that has no residual."""
    if not columns:
        return list(roots)
    out = []
    for i, root in enumerate(roots):
        own = type(root)()
        for name in _PLAIN[type(root)]:
            setattr(own, name, getattr(root, name))
        out.append(own)
        gp = []
        own.gp_complete = getattr(root, "has_residual", True)
        for j, param in enumerate(columns if own.gp_complete else ()):
            text, exact = partial_of(i, param)
            if not exact:
                own.gp_complete = False
                break
            if text is not None:
                gp.append(HeldParamPartial(j, text))
        own.gp = gp if own.gp_complete else []
    return out


def reads_any(switches, readers) -> list[int]:
    """Each of ``readers``, which gives what reads each switch by its id, that
    reads one of ``switches``, in order."""
    return sorted({r for sid in switches for r in readers.get(sid, ())})


def walk_once(tree):
    """Every node of ``tree``, a subtree it holds more than once read once:
    an inlined tree shares its subtrees, and is walked in time linear in its
    nodes."""
    seen: set[int] = set()
    stack = [tree]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(node.children)


def _refusals(held) -> tuple:
    """The branches that are undefined on their own surface (contract D8), of the rooted switches
    and of the scheduled ones."""
    out = []
    for ref in held.refusals:
        s = held.table[ref.switch]
        hr = HeldRefusal()
        hr.switch_id = ref.switch
        hr.slot = ref.slot
        hr.side = ref.side
        hr.on_surface = ref.on_surface
        hr.holds = HeldHolds.Ge if ref.holds == ">=" else HeldHolds.Gt
        hr.residual_expr = to_exprtk(held.held_residuals.get(s.id, s.residual))
        hr.owner = ref.owner
        hr.op_text = ref.text
        out.append(hr)
    return tuple(out)


K = TypeVar("K")
V = TypeVar("V")


class _Once(Generic[K, V]):
    """What ``work_out`` gives for a key, worked out once. Those of ``reads(key)``, which it asks
    for, are worked out before it, so a long chain of rules takes no deep recursion. ``in_a_loop``
    gives the value of a key that is asked for while it is worked out itself."""

    def __init__(
        self,
        work_out: Callable[[K], V],
        reads: Callable[[K], Iterable[K]],
        in_a_loop: Callable[[], V],
    ) -> None:
        self._work_out = work_out
        self._reads = reads
        self._in_a_loop = in_a_loop
        self._known: dict[K, V] = {}
        self._open: set[K] = set()

    def __call__(self, key: K) -> V:
        if key not in self._known:
            if key in self._open:
                return self._in_a_loop()
            self._work_out_with_reads(key)
        return self._known[key]

    def _work_out_with_reads(self, key: K) -> None:
        todo = [(key, False)]
        try:
            while todo:
                k, reads_known = todo.pop()
                if reads_known:
                    self._known[k] = self._work_out(k)
                    self._open.discard(k)
                elif k not in self._known and k not in self._open:
                    self._open.add(k)
                    todo.append((k, True))
                    todo.extend((inner, False) for inner in self._reads(k))
        except BaseException:
            self._open.clear()
            raise


# ── Names ────────────────────────────────────────────────────────────────


def _names_in(node: Node) -> set[str]:
    """The names ``node`` reads."""
    return {
        n.name
        for n in walk_once(node)
        if isinstance(n, Sym) or (isinstance(n, Call) and not n.args)
    }


class _Names:
    """What each name in the held copy's expressions stands for."""

    def __init__(self, core, held) -> None:
        text = self.text = ModelText.of(held.model._core)
        self.source = ModelText.of(core)
        self.data = core.codegen_data()
        self.source_params = [p["name"] for p in self.data["parameters"]]
        self.params = frozenset(n for n, _ in text.parameters)
        self.functions = frozenset(n for n, _ in text.functions)
        observables = frozenset(n for n, _ in text.observables)
        self.symbols = self.params | observables | self.functions
        self.tables = {
            name: t
            for of in (self.source, text)
            for t in of.tables
            for name in (f"tfun_{t.name}", t.name)
        }
        #: The functions' and the derived parameters' expressions.
        self.bodies = {n: parse(e, symbols=self.symbols) for n, e in text.functions if e}
        self.derived = {
            n: parse(e, symbols=self.symbols)
            for n, e in text.parameters
            if e and n not in self.bodies
        }
        #: The derived parameters that follow their expressions as the model stands.
        self.attached = {
            n: self.derived[n]
            for n, follows in zip(self.source_params, core.param_is_expression, strict=False)
            if follows and n in self.derived
        }
        #: The parameters that a function or an expression sets.
        self.moving = self.functions | self.derived.keys()
        self.observable_names = observables
        self._read_volumes()
        self._read_observables()
        self.species = {
            n: i
            for i, n in enumerate(text.species)
            if n not in self.params and n not in observables and n not in self.functions
        }
        self._followed: _Once[str, set[str]] = _Once(self._follow, self.rules_in, set)
        self._on_time = _Once(self._reads_time_through, self.rules_in, lambda: False)

    def moves_with_species_alone(self, node: Node) -> bool:
        """Whether no instant of a run changes ``node`` but by what it does to the species: it
        calls nothing, and each parameter it reads is a number of the model's own."""
        fixed = {*self.source_params, *self.observable_names, *self.species}
        return not any(
            isinstance(n, Func)
            or (isinstance(n, Sym) and (n.name not in fixed or n.name in self.moving))
            for n in walk_once(node)
        )

    def _read_volumes(self) -> None:
        """By species: ``volumes``, the compartment's volume, ``None`` where it is 1; and
        ``amounts_in``, the volume an amount-valued species is an amount in, ``None`` for
        another."""
        self.volumes: list[Node | None] = []
        self.amounts_in: list[Node | None] = []
        for sp in self.data["species"]:
            at = int(sp.get("volume_param_idx0", -1))
            factor = float(sp.get("volume_factor", 1.0))
            volume: Node | None = None
            if at >= 0:
                volume = Sym(self.source_params[at])
            elif factor != 1.0:
                volume = _num(factor)
            self.volumes.append(volume)
            amount = bool(sp.get("amount_valued", False))
            self.amounts_in.append(None if not amount else _num(1.0) if volume is None else volume)

    def _read_observables(self) -> None:
        """``observables``: each one's species, with the weight of each. ``observable_of``: by
        species, the first observable of it alone, and its weight."""
        self.observables: dict[str, list[tuple[int, Node]]] = {}
        self.observable_of: dict[int, tuple[str, Node]] = {}
        for name, entries in self.text.observables:
            weighted = []
            for i, multiple in entries:
                weight = _num(float(multiple))
                volume = self.amount_in(i)
                weighted.append((i, weight if volume is None else _mul(weight, volume)))
            self.observables[name] = weighted
            if len(weighted) == 1 and name not in self.params:
                i, weight = weighted[0]
                self.observable_of.setdefault(i, (name, weight))

    def amount_in(self, i: int) -> Node | None:
        return self.amounts_in[i] if i < len(self.amounts_in) else None

    def body(self, name: str) -> Node | None:
        """The expression of a function or a derived parameter; ``None`` for another name."""
        return self.bodies.get(name) or self.derived.get(name)

    def rules_in(self, name: str) -> list[str]:
        """The functions and derived parameters the expression of ``name`` reads."""
        body = self.body(name)
        return [] if body is None else [n for n in _names_in(body) if self.body(n) is not None]

    def _follow(self, name: str) -> set[str]:
        out = {name}
        body = self.body(name)
        if body is not None:
            for inner in _names_in(body):
                out.update(self._followed(inner))
        return out

    def followed(self, node: Node) -> set[str]:
        """The names ``node`` reads, and those they read through functions and derived
        parameters."""
        out: set[str] = set()
        for name in _names_in(node):
            out.update(self._followed(name))
        return out

    def _reads_time_through(self, name: str) -> bool:
        body = self.body(name)
        return body is not None and self.reads_time(body)

    def reads_time(self, node: Node) -> bool:
        """Whether ``node`` reads the time, itself or through a name."""
        return _contains_time(node) or any(self._on_time(name) for name in _names_in(node))

    def external(self, name: str) -> bool:
        """Whether ``name`` is neither a parameter nor a function: it stands for the state, or
        for something of the solver's (SBML's ``rateOf``)."""
        return name not in self.params and name not in self.functions


# ── Partials ─────────────────────────────────────────────────────────────


class Gradient(NamedTuple):
    """The partials of an expression, by species and by the time."""

    by_species: dict[int, Node]
    by_time: Node


class _Partials:
    """Exact partials of the held copy's expressions, through its functions, its observables and
    its derived parameters. An expression with a part that has none (``tgamma(X)``, SBML's
    ``rateOf(S)``) has ``None``: the run then takes the partial by a difference, and never one
    that leaves the part out."""

    def __init__(self, names: _Names) -> None:
        self._names = names
        self._of_function = _Once(
            lambda name: self.gradient(names.bodies[name]),
            lambda name: [n for n in names.rules_in(name) if n in names.bodies],
            lambda: None,
        )
        self._of_rule = _Once(
            self._rule_by_parameter,
            lambda key: [(n, key[1]) for n in names.rules_in(key[0]) if self._is_rule(n)],
            lambda: None,
        )

    def _is_rule(self, name: str) -> bool:
        return name in self._names.bodies or name in self._names.attached

    def gradient(self, raw: Node) -> Gradient | None:
        node = _normalize_node(raw)
        by_time = self._explicit_time(node)
        if by_time is None:
            return None
        by_species: dict[int, Node] = {}
        for name in sorted(_names_in(node)):
            inner = self._inner(name)
            if inner is None:
                return None
            of_species, of_time = inner
            if not of_species and _is_num(of_time, 0.0):
                continue
            outer = _try_diff(node, name)
            if outer is None:
                return None
            if _is_num(outer, 0.0):
                continue
            for i, partial in of_species:
                term = _mul(outer, partial)
                if not _is_num(term, 0.0):
                    by_species[i] = _add(by_species[i], term) if i in by_species else term
            if not _is_num(of_time, 0.0):
                by_time = _add(by_time, _mul(outer, of_time))
        return Gradient({i: e for i, e in by_species.items() if not _is_num(e, 0.0)}, by_time)

    def _explicit_time(self, node: Node) -> Node | None:
        """The partial by the time as ``node`` itself reads it."""
        if not _contains_time(node):
            return _ZERO
        name = "__bngsim_held_time__"
        while name in self._names.symbols:
            name += "_"
        partial = _try_diff(_subst(node, {}, time_repl=Sym(name)), name)
        return None if partial is None else _subst(partial, {name: Time()})

    def _inner(self, name: str) -> tuple[Iterable[tuple[int, Node]], Node] | None:
        """The partials of what ``name`` stands for."""
        names = self._names
        if name in names.bodies:
            found = self._of_function(name)
            return None if found is None else (list(found.by_species.items()), found.by_time)
        if name in names.observables:
            return names.observables[name], _ZERO
        if name in names.species:
            return [(names.species[name], _ONE)], _ZERO
        return None if names.external(name) else ((), _ZERO)

    def by_parameter(self, raw: Node, param: str) -> Node | None:
        """The partial of ``raw`` by the parameter ``param``."""
        node = _normalize_node(raw)
        total: Node = _ZERO
        for name in sorted(_names_in(node)):
            inner = _ONE if name == param else self._inner_by_parameter(name, param)
            if inner is None:
                return None
            if _is_num(inner, 0.0):
                continue
            outer = _try_diff(node, name)
            if outer is None:
                return None
            if not _is_num(outer, 0.0):
                total = _add(total, _mul(outer, inner))
        return _normalize_node(total)

    def _inner_by_parameter(self, name: str, param: str) -> Node | None:
        names = self._names
        if self._is_rule(name):
            return self._of_rule((name, param))
        if name in names.observables:
            return self._observable_by_parameter(name, param)
        return None if names.external(name) and name not in names.species else _ZERO

    def _rule_by_parameter(self, key: tuple[str, str]) -> Node | None:
        name, param = key
        names = self._names
        return self.by_parameter(names.bodies.get(name) or names.attached[name], param)

    def _observable_by_parameter(self, name: str, param: str) -> Node | None:
        """An observable of amounts moves with the volumes they are amounts in. ``None`` where
        ``param`` moves the volume of one of several species."""
        volumes = [self._names.amount_in(i) for i, _ in self._names.observables[name]]
        for volume in volumes:
            if volume is None:
                continue
            moved = self.by_parameter(volume, param)
            if moved is None:
                return None
            if not _is_num(moved, 0.0):
                return _mul(_div(Sym(name), volume), moved) if len(volumes) == 1 else None
        return _ZERO


class _ByParameter:
    """The partials of ``nodes`` by the parameters, each worked out where a run first asks for it.
    A node of ``None`` has none."""

    def __init__(self, nodes: Sequence[Node | None], partials: _Partials) -> None:
        self._nodes = nodes
        self._partials = partials
        self._known: dict[tuple[int, str], Partial] = {}

    def __call__(self, i: int, param: str) -> Partial:
        key = (i, param)
        if key not in self._known:
            self._known[key] = self._work_out(self._nodes[i], param)
        return self._known[key]

    def _work_out(self, node: Node | None, param: str) -> Partial:
        partial = None if node is None else self._partials.by_parameter(node, param)
        if partial is None:
            return None, False
        if _is_num(partial, 0.0):
            return None, True
        return to_exprtk(partial), True


# ── Surfaces ─────────────────────────────────────────────────────────────

_COMPARISONS = {
    ">": HeldHolds.Gt,
    ">=": HeldHolds.Ge,
    "==": HeldHolds.Eq,
    "!=": HeldHolds.Ne,
}
#: The constructs read off the sign of their residual, by the comparison the table gives.
_BY_SIGN = frozenset(("max", "min", "abs", "clamp", "inrange", "iclamp"))
#: The others: where they step, and how a slot is read there.
_BY_CONSTRUCT = {
    "equal": (HeldSurfaceKind.Zero, HeldHolds.Eq),
    "not_equal": (HeldSurfaceKind.Zero, HeldHolds.Ne),
    "truth": (HeldSurfaceKind.Zero, HeldHolds.Ne),
    "sgn": (HeldSurfaceKind.Zero, HeldHolds.Sgn),
    "sign": (HeldSurfaceKind.Zero, HeldHolds.Sgn),
    "floor": (HeldSurfaceKind.Floor, HeldHolds.Gt),
    "ceil": (HeldSurfaceKind.Ceil, HeldHolds.Gt),
    "trunc": (HeldSurfaceKind.Trunc, HeldHolds.Gt),
    "frac": (HeldSurfaceKind.Trunc, HeldHolds.Gt),
    "mod": (HeldSurfaceKind.Trunc, HeldHolds.Gt),
    "round": (HeldSurfaceKind.HalfIntegers, HeldHolds.Gt),
    "rint": (HeldSurfaceKind.HalfIntegers, HeldHolds.Gt),
    "roundn": (HeldSurfaceKind.HalfIntegers, HeldHolds.Gt),
    "table": (HeldSurfaceKind.Knots, HeldHolds.Gt),
}


def _kind_and_side(s) -> tuple[Any, Any]:
    """Where the switch ``s`` steps in its residual, and how its slot is read there."""
    if s.construct == "compare":
        return HeldSurfaceKind.Zero, _COMPARISONS[s.holds]
    if s.construct in _BY_SIGN:
        return HeldSurfaceKind.Zero, HeldHolds.Ge if s.holds == ">=" else HeldHolds.Gt
    return _BY_CONSTRUCT.get(s.construct, (HeldSurfaceKind.Zero, HeldHolds.Gt))


def _knots(s, tables) -> list[float]:
    """The knots a table breaks at."""
    if s.construct != "table":
        return []
    xs = s.node.xs if isinstance(s.node, TableFunction) else tables[s.node.name].xs
    return [float(xs[j]) for j in table_breaks(s.node, tables)]


def _round_scale(s, residual: Node) -> str:
    """The text of ``roundn``'s scale, empty for another construct."""
    if s.construct != "roundn":
        return ""
    return to_exprtk(residual.right) if isinstance(residual, Arith) else "1"


@dataclass
class _Surface:
    """A residual the run watches, with the slots read off it."""

    node: Node
    text: str
    kind: Any
    knots: list[float]
    gradient: Gradient | None
    reads_state: bool
    has_jump: bool = False
    fades: bool = False
    slots: list = field(default_factory=list)

    def partials(self) -> tuple[list, str]:
        """The partials by species and by the time, for the run."""
        if self.gradient is None:
            return [], "0"
        by_species = [
            HeldPartial(i, to_exprtk(e)) for i, e in sorted(self.gradient.by_species.items())
        ]
        return by_species, _text_or_zero(self.gradient.by_time)


def _text_or_zero(node: Node) -> str:
    return "0" if _is_num(node, 0.0) else to_exprtk(node)


def _canonical_zero(residual: Node) -> tuple[Node, int]:
    """``residual``, or its negative, whichever a residual and its negative share, and the sign
    between the two: ``X - a`` and ``a - X`` are one surface."""
    sign = 1
    node = residual
    while isinstance(node, Neg):
        node = node.operand
        sign = -sign
    if isinstance(node, Arith) and node.op == "-" and to_exprtk(node.left) < to_exprtk(node.right):
        return Arith("-", node.right, node.left), -sign
    return node, sign


def _surfaces(
    held, rooted: Sequence[int], names: _Names, partials: _Partials
) -> tuple[list[_Surface], dict[int, tuple[bool, Node]]]:
    """The surfaces of the slots ``rooted``, in the order of their first slots. And the slots
    among them that read neither the state nor the time, but other slots or parameters alone: by
    slot, whether the right-hand side reads it, and what it reads."""
    found: dict[tuple, _Surface] = {}
    probes: dict[int, tuple[bool, Node]] = {}
    for k in rooted:
        s = held.table[held.slots[k].switch]
        residual = held.held_residuals.get(s.id, s.residual)
        gradient = partials.gradient(residual)
        # A switch on `v := rateOf(X)` or on `tgamma(X)` has no partial, but moves with the state.
        external = any(names.external(name) for name in names.followed(residual))
        if not (gradient and gradient.by_species) and not external:
            on_time = gradient is not None and not _is_num(gradient.by_time, 0.0)
            if not on_time and not names.reads_time(residual):
                probes[k] = (bool(s.in_rhs), _probe(s, residual, held, names))
                continue
        surface, sign = _surface_of(found, s, residual, gradient, external, names, partials)
        fades = held.table.fading.get(s.id, 0) if surface.gradient is not None else 0
        surface.fades = fades != 0
        _add_slot(surface, k, s, residual, sign, fades)
    return list(found.values()), probes


def _surface_of(
    found: dict[tuple, _Surface], s, residual, gradient, external, names: _Names, partials
) -> tuple[_Surface, int]:
    """The surface of the switch ``s`` in ``found``, added where it is not there yet, and the sign
    of its residual to the switch's."""
    kind, _ = _kind_and_side(s)
    knots = _knots(s, names.tables)
    node, sign = residual, 1
    if kind == HeldSurfaceKind.Zero:
        node, sign = _canonical_zero(residual)
    text = to_exprtk(node)
    key = (kind, tuple(knots), text)
    if key not in found:
        if sign == -1 and gradient is not None:
            gradient = partials.gradient(node)
        found[key] = _Surface(
            node=node,
            text=text,
            kind=kind,
            knots=knots,
            gradient=gradient,
            reads_state=external or bool(gradient and gradient.by_species),
        )
    return found[key], sign


def _add_slot(surface: _Surface, k: int, s, residual, sign: int, fades: int) -> None:
    jumps = s.kind == "jump"
    surface.has_jump = surface.has_jump or jumps
    slot = HeldRootSlot()
    slot.slot = k
    slot.switch_id = s.id
    slot.in_rhs = bool(s.in_rhs)
    slot.is_jump = jumps
    slot.sign = sign
    slot.surface_kind, slot.holds = _kind_and_side(s)
    if fades and slot.holds in (HeldHolds.Eq, HeldHolds.Ne):
        # A sum of amounts is 0 where it is not above 0.
        slot.sign, slot.holds = (
            (fades * sign, HeldHolds.Gt)
            if slot.holds == HeldHolds.Ne
            else (-fades * sign, HeldHolds.Ge)
        )
    slot.is_rint = s.construct == "rint"
    slot.roundn_scale_expr = _round_scale(s, residual)
    slot.knots = list(surface.knots)
    surface.slots.append(slot)


def _probe(s, residual: Node, held, names: _Names) -> Node:
    """What the slot of the switch ``s`` holds, as an expression of its residual."""
    c = s.construct
    if s.id in held.held_probes:
        return held.held_probes[s.id]
    if c == "compare" or c in _BY_SIGN:
        return If(Compare(s.holds, residual, _ZERO), _ONE, _ZERO)
    if c == "truth":
        return If(Compare("!=", residual, _ZERO), _ONE, _ZERO)
    if c in ("floor", "ceil", "trunc", "round", "rint", "sgn", "sign"):
        return Func(c, (residual,))
    if c == "frac":
        return Func("trunc", (residual,))
    if c == "roundn":
        scale = residual.right if isinstance(residual, Arith) else _ONE
        return Arith("/", Func("round", (residual,)), scale)
    if c == "table":
        return table_piece(s.node, residual, names.tables)
    return If(Compare(">", residual, _ZERO), _ONE, _ZERO)


def _roots(surfaces: list[_Surface], reads: _SlotReads) -> tuple:
    """The surfaces as the run takes them."""
    direct = [reads.in_residual(s.node) for s in surfaces]
    of_slot = {rs.slot: d for s, d in zip(surfaces, direct, strict=True) for rs in s.slots}
    out = []
    for s, own in zip(surfaces, direct, strict=True):
        root = HeldRoot()
        root.residual_expr = s.text
        root.gx, root.gt_expr = s.partials()
        root.surface_kind = s.kind
        root.knots = s.knots
        root.reads_state = s.reads_state
        root.has_jump = s.has_jump
        root.fades = s.fades
        root.grad_complete = s.gradient is not None
        for rs in s.slots:
            rs.affects = sorted(reads.moves.get(rs.slot, ()))
        root.slots = s.slots
        root.reads_slots = sorted(_closure(own, of_slot) - {rs.slot for rs in s.slots})
        out.append(root)
    return tuple(out)


def _closure(start: Iterable[int], after: Mapping[int, Iterable[int]]) -> set[int]:
    found: set[int] = set()
    todo = list(start)
    while todo:
        k = todo.pop()
        if k not in found:
            found.add(k)
            todo.extend(after.get(k, ()))
    return found


# ── What reads the slots ─────────────────────────────────────────────────


def _net_changes(rxn) -> dict[int, int]:
    """By species, how many ``rxn`` makes less how many it takes, where that is not 0."""
    net: dict[int, int] = {}
    for i in rxn.products:
        net[i] = net.get(i, 0) + 1
    for i in rxn.reactants:
        net[i] = net.get(i, 0) - 1
    return {i: change for i, change in net.items() if change != 0}


class _SlotReads:
    """Which slots each name reads, and which species each slot moves (contract G9, D16)."""

    def __init__(self, names: _Names, slots, probes: Mapping[int, tuple[bool, Node]]) -> None:
        self.index = {slot.name: k for k, slot in enumerate(slots)}
        self._names = names
        self._bodies = {**names.bodies, **names.derived}
        self._bodies.update({slots[k].name: node for k, (_, node) in probes.items()})
        self._of: _Once[str, set[int]] = _Once(self._read_by, self._rules_in, set)
        self.moves: dict[int, set[int]] = {}
        for rxn in names.text.reactions:
            changed = _net_changes(rxn)
            if changed:
                for k in {k for name in rxn.rate for k in self._of(name)}:
                    self.moves.setdefault(k, set()).update(changed)

    def _rules_in(self, name: str) -> list[str]:
        body = self._bodies.get(name)
        return [] if body is None else [n for n in _names_in(body) if n in self._bodies]

    def _read_by(self, name: str) -> set[int]:
        found = {self.index[name]} if name in self.index else set()
        body = self._bodies.get(name)
        if body is not None:
            for inner in _names_in(body):
                if inner in self.index:
                    found.add(self.index[inner])
                if inner in self._bodies:
                    found.update(self._of(inner))
        return found

    def in_residual(self, node: Node) -> set[int]:
        """The slots ``node`` reads. A rate of change (SBML's ``rateOf``) reads every slot a rate
        law does."""
        found: set[int] = set()
        for name in _names_in(node):
            found |= self._of(name)
        if any(name.startswith(_RATE_OF_PREFIX) for name in self._names.followed(node)):
            found.update(self.moves)
        return found


def _dependents(
    probes: Mapping[int, tuple[bool, Node]], held, names: _Names, reads: _SlotReads
) -> tuple:
    """The slots of ``probes`` as the run takes them, each after those it reads."""
    order: list[int] = []
    visited: set[int] = set()

    def visit(k: int) -> None:
        if k in visited:
            return
        visited.add(k)
        for name in sorted(names.followed(probes[k][1])):
            other = reads.index.get(name)
            if other is not None and other in probes:
                visit(other)
        order.append(k)

    for k in sorted(probes):
        visit(k)
    out = []
    for k in order:
        in_rhs, node = probes[k]
        d = HeldDependent()
        d.slot = k
        d.in_rhs = in_rhs
        d.probe_expr = to_exprtk(node)
        out.append(d)
    return tuple(out)


def _plain_tables(
    held, surfaces: list[_Surface], roots, probes, dependents, refusals, names, reads
) -> PlainTables | None:
    """The tables of a plain run that leaves to its rows the surfaces whose slots only outputs
    read, and the slots that read those; ``None`` where there is no such surface. The sum of
    amounts that ``fades`` stays watched: its condition as written is not how a run reads it.

    ``None`` too where the run can slide along a surface that stays: an output reads a switch of
    the surface by the share of the time on each side (contract G8), and so one that is the same
    written another way, or reads such a switch."""
    left = [not s.fades and not any(rs.in_rhs for rs in s.slots) for s in surfaces]
    if not any(left):
        return None
    read_at_rows = {k: p for k, p in probes.items() if not p[0]}
    stay = [s for s, leave in zip(surfaces, left, strict=True) if not leave]
    if any(s.reads_state and s.has_jump for s in stay):
        return None
    for surface, leave in zip(surfaces, left, strict=True):
        for rs in surface.slots if leave else ():
            s = held.table[rs.switch_id]
            residual = held.held_residuals.get(s.id, s.residual)
            read_at_rows[rs.slot] = (False, _probe(s, residual, held, names))
    return PlainTables(
        roots=tuple(r for r, leave in zip(roots, left, strict=True) if not leave),
        dependents=tuple(d for d in dependents if d.slot not in read_at_rows),
        refusals=tuple(r for r in refusals if r.slot not in read_at_rows),
        at_rows=_dependents(read_at_rows, held, names, reads),
    )


# ── The size of a flow's terms ───────────────────────────────────────────


def _flow_scales(names: _Names, watched: set[int]) -> tuple:
    """By species of ``watched``, the sum of the sizes of the terms of its flow, where a rate law
    is a sum (``k1 - k2*X``): what the flow is rounded to where the terms cancel."""
    totals: dict[int, Node] = {}
    for r, rxn in enumerate(names.text.reactions):
        if rxn.rate_law != "functional" or not rxn.rate:
            continue
        net = {i: change for i, change in _net_changes(rxn).items() if i in watched}
        if not net:
            continue
        data = names.data["reactions"][r] if r < len(names.data["reactions"]) else {}
        size = _size_of_rate(names, rxn, data)
        if size is None:
            continue
        for i, change in net.items():
            term = size if abs(change) == 1 else Arith("*", _num(float(abs(change))), size)
            volume = names.volumes[i] if i < len(names.volumes) else None
            if volume is not None and data.get("per_species_volume_scaling", False):
                term = Arith("/", term, Func("abs", (volume,)))
            totals[i] = Arith("+", totals[i], term) if i in totals else term
    return tuple(HeldPartial(i, to_exprtk(node)) for i, node in sorted(totals.items()))


def _size_of_rate(names: _Names, rxn, data) -> Node | None:
    """The sum of the sizes of the terms of ``rxn``'s rate, ``None`` where it is one term."""
    body = names.bodies.get(rxn.rate[0])
    if body is None:
        return None
    size, is_sum = _sizes(names, body, frozenset({rxn.rate[0]}))
    if not is_sum:
        return None
    if rxn.whole_flux or not rxn.reactants:
        return size
    # The rate is the law times the reactants' concentrations.
    for i in rxn.reactants:
        if i not in names.observable_of:
            return None
        name, weight = names.observable_of[i]
        factor: Node = Func("abs", (Sym(name),))
        if not _is_num(weight, 1.0):
            factor = Arith("/", factor, Func("abs", (weight,)))
        size = Arith("*", size, factor)
    factor_of_rate = float(data.get("stat_factor", 1.0))
    return size if factor_of_rate == 1.0 else Arith("*", _num(abs(factor_of_rate)), size)


def _sizes(names: _Names, node: Node, seen: frozenset[str]) -> tuple[Node, bool]:
    """The sum of the sizes of ``node``'s terms, and whether it has more than one. The functions
    it calls are read through, but for those of ``seen``."""
    if isinstance(node, Neg):
        return _sizes(names, node.operand, seen)
    if isinstance(node, Sym) or (isinstance(node, Call) and not node.args):
        if node.name in names.bodies and node.name not in seen:
            return _sizes(names, names.bodies[node.name], seen | {node.name})
    elif isinstance(node, If):
        then, sum_then = _sizes(names, node.then, seen)
        otherwise, sum_otherwise = _sizes(names, node.otherwise, seen)
        if sum_then or sum_otherwise:
            return If(node.cond, then, otherwise), True
    elif isinstance(node, Arith) and node.op in ("+", "-"):
        terms = [_sizes(names, term, seen)[0] for term in _terms(node)]
        total = terms[0]
        for term in terms[1:]:
            total = Arith("+", total, term)
        return total, len(terms) >= 2
    elif isinstance(node, Arith) and node.op == "*":
        left, sum_left = _sizes(names, node.left, seen)
        right, sum_right = _sizes(names, node.right, seen)
        if sum_left or sum_right:
            return Arith("*", left, right), True
    elif isinstance(node, Arith) and node.op == "/":
        above, sum_above = _sizes(names, node.left, seen)
        if sum_above:
            return Arith("/", above, Func("abs", (node.right,))), True
    return Func("abs", (node,)), False


def _terms(node: Node) -> list[Node]:
    """The terms of a sum, in order, without their signs."""
    out: list[Node] = []
    stack = [node]
    while stack:
        term = stack.pop()
        if isinstance(term, Neg):
            stack.append(term.operand)
        elif isinstance(term, Arith) and term.op in ("+", "-"):
            stack.extend((term.right, term.left))
        else:
            out.append(term)
    return out


# ── Events ───────────────────────────────────────────────────────────────


class _Events:
    """The events' triggers (issue #2056): those the run finds, with their residuals; what each
    event moves of the schedule; and which events read each switch."""

    def __init__(
        self, schedule, held, slots_of, rooted, time_roots, names: _Names, partials, reads
    ) -> None:
        self._schedule = schedule
        self._table = held.table
        self._slots_of = slots_of
        self._rooted = rooted
        self._time_roots = time_roots
        self._names = names
        self._partials: _Partials = partials
        self._slot_index = reads.index
        self.roots: list[Any] = []
        self.residuals: list[Node | None] = []
        self.meta: list[Any] = []
        self.of_switch: dict[int, tuple[int, ...]] = {}
        self.holds_at_crossing: dict[int, bool] = {}
        self.equalities_not_placed: list[tuple[int, Any]] = []
        self.any_scheduled = False

    def work_out(self, n_events: int) -> None:
        if not n_events:
            return
        events = self._names.source.events
        switches = self._switches_of(events)
        for ei, ev in enumerate(events):
            trigger = parse(ev.trigger, symbols=self._names.symbols) if ev.trigger else None
            is_found = self._is_found(trigger, switches[ei])
            if is_found and trigger is not None:
                self._add_root(ei, trigger, switches[ei])
            for s in switches[ei]:
                if s.reads == "clock" and trigger is not None:
                    self._note_threshold(trigger, s)
                if (
                    s.id in self._time_roots
                    and s.holds == "=="
                    and self._runs_with_time(s.residual)
                ):
                    self.equalities_not_placed.append((ei, s))
            self.meta.append(self._moves(ei, switches[ei], is_found))

    def _switches_of(self, events) -> list[list[Any]]:
        """Each event's switches. Two events can share a name, and so their switches."""
        by_name: dict[str, list[int]] = {}
        for ei, ev in enumerate(events):
            by_name.setdefault(ev.id or f"event {ei}", []).append(ei)
        out: list[list[Any]] = [[] for _ in events]
        for s in self._table:
            readers = tuple(by_name.get(s.owner, ())) if s.where == "event trigger" else ()
            if not readers:
                continue
            self.of_switch[s.id] = readers
            for ei in readers:
                out[ei].append(s)
            scheduled = self._schedule.by_switch.get(s.id)
            if scheduled is not None and scheduled.form not in ("constant", "root_on_t"):
                self.any_scheduled = True
        return out

    def _note_threshold(self, trigger: Node, s) -> None:
        """Notes in ``holds_at_crossing`` what ``trigger`` holds on the threshold of ``s``, a
        switch of it. A ``>=`` holds there and a ``>`` does not, and each ``not`` over it turns
        that about. Not known are one under anything but ``and``, ``or`` and ``not``, which the
        trigger may turn with or against, and one that can jump over its threshold (``floor(T) >
        2.5``, ``1/T > 0``)."""
        if s.construct != "compare" or s.holds not in (">", ">=") or len(self.of_switch[s.id]) > 1:
            return
        holds, node = s.holds == ">=", trigger
        for k in s.path:
            if isinstance(node, Func) and node.name == "not":
                holds = not holds
            elif not (isinstance(node, Logic) and node.op in ("and", "or")):
                return
            node = node.children[k]
        if self.cannot_jump(s.residual):
            self.holds_at_crossing[s.id] = holds

    def _runs_with_time(self, node: Node) -> bool:
        """Whether ``node``, which reads the time or a clock, moves with it between its steps, as
        `time - floor(time)` does and `floor(time/2)` does not."""
        names = self._names
        if isinstance(node, (Sym, Call)) and not node.children:
            body = names.body(node.name)
            if body is not None:
                return self._runs_with_time(body)
            return node.name in names.observables or node.name in names.species
        if isinstance(node, (Compare, Logic)) or (isinstance(node, Func) and node.name in _VALUED):
            return False
        return isinstance(node, Time) or any(self._runs_with_time(kid) for kid in node.children)

    def cannot_jump(self, node: Node) -> bool:
        """Whether ``node``, which reads clocks, adds and multiplies them and divides by constants
        alone."""
        names = self._names
        if isinstance(node, (Sym, Call)) and not node.children:
            body = names.body(node.name)
            return node.name not in names.tables if body is None else self.cannot_jump(body)
        if isinstance(node, Arith) and node.op == "/":
            by = node.right
            constant = names.followed(by) <= names.params - names.bodies.keys()
            return constant and not names.reads_time(by) and self.cannot_jump(node.left)
        if isinstance(node, Neg) or (isinstance(node, Arith) and node.op in ("+", "-", "*")):
            return all(self.cannot_jump(kid) for kid in node.children)
        return isinstance(node, (Num, Time))

    def _is_found(self, trigger: Node | None, switches) -> bool:
        """Whether the run finds the crossings of ``trigger``, for the schedule cannot place
        them."""
        if self._reads_state(trigger, switches) or any(s.id in self._time_roots for s in switches):
            return True
        # A trigger that reads the time with no switch of its own (`at (sin(time))`).
        return (
            trigger is not None
            and not switches
            and self._names.reads_time(trigger)
            and not any(name in self._slot_index for name in self._names.followed(trigger))
        )

    def _reads_state(self, trigger: Node | None, switches) -> bool:
        return any(s.reads == "state" for s in switches) or (
            trigger is not None
            and any(self._is_state(name) for name in self._names.followed(trigger))
        )

    def _reads_a_clock(self, trigger: Node) -> bool:
        """Whether ``trigger`` reads a counter clock, which is a species: its value at a time is
        the state's there."""
        names = self._names
        return any(
            name in names.observables or name in names.species or name in names.tables
            for name in names.followed(trigger)
        )

    def _is_state(self, name: str) -> bool:
        """Whether ``name`` moves with the state: more than a counter clock does."""
        names = self._names
        if self._slot_index.get(name) in self._rooted:
            return True
        if name in names.observables or name in names.species:
            return self._moves_off_clocks(name)
        if name in names.tables:
            index = names.tables[name].index
            return index is not None and self._moves_off_clocks(index)
        return names.external(name)

    def _moves_off_clocks(self, name: str) -> bool:
        """Whether ``name`` is an observable or a species that is no counter clock's."""
        names = self._names
        clocks = self._schedule.clocks
        if name in names.observables and any(i not in clocks for i, _ in names.observables[name]):
            return True
        return name in names.species and names.species[name] not in clocks

    def _add_root(self, ei: int, trigger: Node, switches) -> None:
        residual = _event_residual(trigger)
        root = HeldEventRoot()
        root.event_idx = ei
        root.reads_state = self._reads_state(trigger, switches) or self._reads_a_clock(trigger)
        root.is_equality = False
        root.has_residual = residual is not None
        root.has_steps = any(s.kind == "jump" and s.path for s in switches)
        root.grad_complete = False
        if residual is None:
            root.gp_complete = False
            root.around, root.comparisons = self._comparisons_of_state(ei)
        else:
            assert isinstance(trigger, Compare)
            gradient = self._partials.gradient(residual)
            root.residual_expr = to_exprtk(residual)
            root.gt_expr = "0"
            if gradient is not None:
                root.grad_complete = True
                root.gt_expr = _text_or_zero(gradient.by_time)
                root.gx = [
                    HeldPartial(i, to_exprtk(e)) for i, e in sorted(gradient.by_species.items())
                ]
            root.around = ["", ""]
            root.comparisons = [_held_comparison(trigger, root)]
        self.roots.append(root)
        self.residuals.append(residual)

    def _comparisons_of_state(self, ei: int) -> tuple[list[str], list[Any]]:
        """The comparisons of the state in the held copy's trigger of event ``ei``, none within
        another, and its text before, between and after them (#2057). One whose residual has no
        known partials is left in the text: no run can tell on which side of it the state goes."""
        names = self._names
        tree = parse(names.text.events[ei].trigger, symbols=names.symbols)
        mark = "__bngsim_held_comparison__"
        while any(mark in name for name in names.symbols):
            mark += "_"
        found: dict[int, HeldComparison] = {}
        todo: list[Node] = [tree]
        while todo:
            node = todo.pop()
            comparison = self._comparison(node) if isinstance(node, Compare) else None
            if comparison is None:
                todo.extend(node.children)
            else:
                found[id(node)] = comparison
        in_order: list[HeldComparison] = []

        def visit(node: Node, _path, kids: list[Node], ancestors) -> Node:
            if id(node) not in found or any(id(a) in found for a in ancestors):
                return _with_children(node, kids)
            in_order.append(found[id(node)])
            return Sym(mark)

        text = to_exprtk(_rebuild(tree, visit))
        return text.split(mark), in_order

    def _comparison(self, node: Compare) -> HeldComparison | None:
        residual = _event_residual(node) or _sub(node.left, node.right)
        gradient = self._partials.gradient(residual)
        if gradient is None or not gradient.by_species:
            return None
        of = HeldEventRoot()
        of.residual_expr = to_exprtk(residual)
        of.gt_expr = _text_or_zero(gradient.by_time)
        of.gx = [HeldPartial(i, to_exprtk(e)) for i, e in sorted(gradient.by_species.items())]
        return _held_comparison(node, of)

    def _moves(self, ei: int, switches, is_found: bool):
        """What event ``ei`` moves of the schedule."""
        moves = self._schedule.event_moves
        em = moves[ei] if ei < len(moves) else None
        moved = em.switches if em is not None else ()
        meta = HeldEventMeta()
        # A value nothing scheduled reads, as of a parameter only a rate law reads, leaves the plan
        # as it is (#2435), but where a clock counts: the plan then goes on from where the run has
        # integrated that clock.
        counts = any(clock.made for clock in self._schedule.clocks.values())
        meta.moves_schedule = em is not None and bool(
            em.switches or em.pulses or (counts and em.clocks)
        )
        meta.is_scheduled = not is_found
        meta.moved_slots = [k for k in reads_any(moved, self._slots_of) if k not in self._rooted]
        meta.moved_triggers = reads_any(moved, self.of_switch)
        meta.clocks = sorted(frozenset().union(*(s.clocks for s in switches)))
        holds = {self.holds_at_crossing.get(s.id) for s in switches if s.clocks}
        meta.holds_on_threshold = holds.pop() if len(holds) == 1 else None
        if meta.moves_schedule:
            meta.gives_back = [
                sp
                for sp, text in self._names.source.events[ei].assignments
                if self._gives_back(parse(text, symbols=self._names.symbols), sp)
            ]
        return meta

    def _gives_back(self, value: Node, sp: int) -> bool:
        """Whether ``value``, assigned to species ``sp``, is what it holds, or can be: ``S``, or
        ``if(X > 5, 0, S)``."""
        if isinstance(value, If):
            return self._gives_back(value.then, sp) or self._gives_back(value.otherwise, sp)
        if sp not in self._names.observable_of:
            return False
        name, weight = self._names.observable_of[sp]
        held: Node = Sym(name) if _is_num(weight, 1.0) else Arith("/", Sym(name), weight)
        return to_exprtk(value) == to_exprtk(held)


def _event_reads(
    held, surfaces, roots: Sequence, names: _Names, partials: _Partials, reads: _SlotReads
) -> tuple:
    """The surfaces of the jump switches on the state that the events read, with the events that
    read each: in the functions they call, where the run has a slot for the switch, and in their
    own trigger, delay, priority and assignments, which the held copy keeps as the model has them.
    Left out is one whose partials are not known, or that compares a ``floor`` or the like: how
    near it the state is cannot be told."""
    if not names.text.events:
        return ()
    found: dict[str, HeldEventRead] = {}
    triggers: list[Node] = []

    def add(like, root: int, event: int, in_trigger: bool) -> None:
        text = like.residual_expr
        if text not in found:
            new = found[text] = HeldEventRead()
            new.residual_expr, new.gt_expr, new.gx, new.root = text, like.gt_expr, like.gx, root
            new.has_fixed_rest = names.moves_with_species_alone(parse(text, symbols=names.symbols))
        read = found[text]
        read.events = sorted({*read.events, event})
        if in_trigger and event not in read.triggers:
            read.triggers = sorted({*read.triggers, event})
            slots = {rs.slot for rs in roots[root].slots} if root >= 0 else set()
            gates = _gates(triggers[event], read, slots, jumps, names, reads)
            read.is_read_again = read.is_read_again or gates is None
            read.gates = list(dict.fromkeys([*read.gates, *(gates or ())]))

    def steps(node: Node) -> bool:
        bodies = (names.body(name) for name in names.followed(node))
        return any(
            isinstance(n, Func) and n.name in _VALUED
            for tree in (node, *(b for b in bodies if b is not None))
            for n in walk_once(tree)
        )

    jumps = {
        rs.slot: r
        for r, root in enumerate(roots)
        if root.surface_kind == HeldSurfaceKind.Zero and root.reads_state and root.grad_complete
        for rs in root.slots
        if rs.is_jump and not steps(surfaces[r].node)
    }
    by_label: dict[str, list[int]] = {}
    for ei, ev in enumerate(names.text.events):
        own = [ev.trigger, ev.delay, ev.priority, *(text for _, text in ev.assignments)]
        slots = [
            reads.in_residual(parse(text, symbols=names.symbols)) if text else set()
            for text in own
        ]
        triggers.append(parse(ev.trigger, symbols=names.symbols))
        for r in sorted({jumps[k] for k in set().union(*slots) if k in jumps}):
            add(roots[r], r, ei, any(jumps.get(k) == r for k in slots[0]))
        label = ev.id or f"event {ei}"
        for owner in (label, *(f"{label}[{j}]" for j in range(len(ev.assignments)))):
            by_label.setdefault(owner, []).append(ei)
    of_text = {roots[r].residual_expr: r for r in jumps.values()}
    for s in held.table:
        if not (s.where.startswith("event ") and s.kind == "jump" and s.surfaces == "zero"):
            continue
        node, _ = _canonical_zero(held.held_residuals.get(s.id, s.residual))
        gradient = partials.gradient(node) if s.reads == "state" and not steps(node) else None
        if gradient is None or not gradient.by_species:
            continue
        like = HeldEventRead()
        like.residual_expr, like.gt_expr = to_exprtk(node), _text_or_zero(gradient.by_time)
        like.gx = [HeldPartial(i, to_exprtk(e)) for i, e in sorted(gradient.by_species.items())]
        for ei in by_label.get(s.owner, ()):
            add(like, of_text.get(like.residual_expr, -1), ei, s.where == "event trigger")
    return tuple(found.values())


def _gates(
    trigger: Node, surface: HeldEventRead, slots: set[int], jumps, names: _Names, reads: _SlotReads
) -> list[str] | None:
    """While the state rests on ``surface``, whether ``trigger`` holds on a side of it changes only
    where one of these changes sign: the residuals of its other comparisons, and the slots it reads
    for one. ``None`` where that is not known. ``slots`` are the surface's own."""
    out: list[str] = []
    todo, seen = [trigger], set()
    while todo:
        node = todo.pop()
        if isinstance(node, Compare):
            gate = _gate(node, surface, slots, names, reads)
            if gate is None:
                return None
            out.extend(gate)
        elif isinstance(node, Sym) or (isinstance(node, Call) and not node.args):
            body = names.body(node.name)
            if node.name in reads.index:
                k = reads.index[node.name]
                if k not in slots and k not in jumps:
                    return None
                out.extend([] if k in slots else [node.name])
            elif body is not None:
                if node.name not in seen:
                    todo.append(body)
                seen.add(node.name)
            elif names.external(node.name):
                return None
        elif isinstance(node, (Num, Neg, Arith, Logic, Func, If)):
            todo.extend(node.children)
        else:
            return None
    return out


def _gate(
    node: Compare, surface: HeldEventRead, slots: set[int], names: _Names, reads: _SlotReads
) -> list[str] | None:
    """What ``_gates`` has of the comparison ``node``."""
    text = to_exprtk(_canonical_zero(_sub(node.left, node.right))[0])
    if text == surface.residual_expr:
        return []
    read = names.followed(node)
    if any(name.startswith(_RATE_OF_PREFIX) for name in read):
        return None
    inside = [node.left, node.right, *(b for b in map(names.body, read) if b is not None)]
    if not reads.in_residual(node) & slots and not any(
        isinstance(n, Compare) for tree in inside for n in walk_once(tree)
    ):
        return [text]
    # It reads a switch that the two sides may have otherwise.
    if surface.gt_expr != "0" or len(surface.gx) != 1 or names.reads_time(node):
        return None
    of = surface.gx[0].species
    alone = reads.in_residual(node) <= slots and all(
        names.species.get(name) == of or [i for i, _ in names.observables.get(name, ())] == [of]
        for name in read
        if names.external(name)
    )
    return [] if alone else None


def _held_comparison(node: Compare, of: HeldEventRoot) -> HeldComparison:
    """The comparison ``node``, with the residual that ``of`` has: that of an inequality is above
    0 where it holds (``_event_residual``)."""
    out = HeldComparison()
    out.text = to_exprtk(node)
    out.residual_expr, out.gt_expr, out.gx = of.residual_expr, of.gt_expr, of.gx
    out.holds_below = node.op == "!="
    out.holds_on = node.op in (">=", "<=", "==")
    out.holds_above = node.op != "=="
    return out


def _event_residual(trigger: Node) -> Node | None:
    """What a trigger's crossing is the zero of: the difference of the two sides of a bare
    inequality. ``None`` for another trigger, which the run reads itself, as the default engine
    does (model.cpp declines a residual for a logical word too). An equality of integrated state
    (``x == 2``) is one of those: it almost never holds at a double, and the events guide says
    that it does not fire where x passes 2, as it would off a residual."""
    if isinstance(trigger, Compare):
        if trigger.op in (">", ">="):
            return _sub(trigger.left, trigger.right)
        if trigger.op in ("<", "<="):
            return _sub(trigger.right, trigger.left)
    return None
