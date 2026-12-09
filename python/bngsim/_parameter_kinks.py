"""A sensitivity parameter that sits on a kink of a rate law (issue #1332).

``abs``, ``min``, ``max``, ``clamp`` and ``if()`` bend or switch where their
argument crosses a value. A rate law whose bend reads parameters only, and whose
parameters put it exactly there, has no derivative in a parameter that moves
the bend: ``10*abs(q) + s`` at q = 0 has slopes -10 and +10 in q, and
``10*min(q, 1) + s`` at q = 1 has 10 and 0. The compiled ``∂f/∂p`` differentiates
each branch and takes ``sign(0) = 0`` and the average at a tie, so a forward
sensitivity there came back 0 for a slope of +-47.62 at the steady state, and
23.81 for 47.62 or 0, with no error. Such a column is refused.

Only a bend over parameters alone is judged here, where the parameters' values
decide it before the run. A bend over the state is a crossing in time, which the
sensitivity envelope already locates or refuses (issues #146, #414, #938, #960).

Whether the values sit on a bend is asked exactly, in double precision, as the
engine evaluates them: a bend an ulp away is the one-sided derivative of the
function the engine computes, and is left alone. Whether the law has a
derivative there is asked of the whole law, read with each side of the bend put
in for it, and not of the bend alone: ``10*abs(q)*q`` at q = 0 is smooth, and so
is a law whose ``abs`` sits in a branch the present values do not take.

A bend written in a derived parameter is judged in that parameter, written
out in what it is built from, and not in each law that reads it (issue #1530):
a law written out in every derived parameter it reaches can be too long to
parse. So a law that reads one where it cancels or is gated off is refused too,
which is loud; and one too long written out is refused on the bend without
asking whether the law has a derivative there.

An ``if()`` on its switch is judged for a steady state only, whose policy is to
refuse where the two sides differ (issue #1330). There the compiled ``∂f/∂p`` is
the derivative of the branch taken, one side's, and a time course returns it,
as AMICI does (issue #382).
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Sequence
from typing import Any

# sympy's names for the calls a description prints, back as a law writes them.
_AS_WRITTEN = {"Abs": "abs", "Min": "min", "Max": "max", "clampval": "clamp"}
_SYMPY_CALL = re.compile(r"\b(Abs|Min|Max|clampval)\(")


def _shape(core) -> tuple:
    """What the check reads of a model but its parameters' values: the laws,
    the functions they call, the parameters and how the derived ones are
    written, and which parameters are a reaction's rate constant or a species'
    initial amount. One hashable value, for :func:`_reading` to keep its work
    by (issue #2224)."""
    data = core.codegen_data()
    reactions: list[tuple] = []
    for rxn in data["reactions"]:
        if rxn.get("type") != "functional":
            reactions.append(("k", tuple(rxn.get("rate_param_indices") or ())))
        else:
            fname = rxn.get("function_name")
            reactions.append(("f", fname, None if fname else rxn.get("rate_expression") or ""))
    return (
        tuple(core.param_names),
        tuple(core.param_is_expression),
        tuple(core.param_expressions),
        tuple(reactions),
        tuple(dict(core.functional_jacobian_context()["function_map"]).items()),
        tuple(entry.get("name", "") for entry in data["species"]),
        tuple((s_idx, k) for s_idx, k in core.species_ic_param_refs),
    )


def _rate_law_texts(
    names, reactions, functions, species, ic_refs
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(where, text)`` of each functional rate law, with function references
    inlined, as the switch scanners read it; and ``(where, name)`` of each
    parameter the model takes as a value of its own: an elementary or MM
    reaction's rate constant, and a species' initial amount. BNG2.pl writes an
    inline BNGL rate law such as ``0 -> X() 10*min(q,1)+s`` as a derived
    ``_rateLaw1`` on an elementary reaction (issue #1530). The arguments are
    :func:`_shape`'s."""
    from bngsim._jacobian import _inline_functions
    from bngsim._switch_sensitivity import _scan_function_map, _spell_mod

    func_map = _scan_function_map({"function_map": dict(functions)})
    laws: list[tuple[str, str]] = []
    roots: list[tuple[str, str]] = []
    for i, (kind, *rxn) in enumerate(reactions):
        if kind != "f":
            for k in rxn[0]:
                if 0 <= k < len(names):
                    roots.append((f"reaction {i + 1} (rate constant {names[k]})", names[k]))
            continue
        fname, expr = rxn
        body = func_map.get(fname) if fname else _spell_mod(expr)
        if not body:
            continue
        where = f"reaction {i + 1}" + (f" ({fname})" if fname else "")
        laws.append((where, _inline_functions(body, func_map) or body))
    for s_idx, k in ic_refs:
        if 0 <= k < len(names) and 0 <= s_idx < len(species):
            roots.append((f"the initial amount of {species[s_idx]} ({names[k]})", names[k]))
    return laws, roots


# The guard the `.net` loader writes around every Hill body (issue #1636),
# `if((s > 0) or (h <= 0) or (h >= 1), V * (s ^ (h - 1)) / ((K ^ h) + (s ^ h)), 0)`,
# also as `write_net` writes it back, with `||` and no spaces.
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_OR = r"(?:\bor\b|\|\|)"


def _any_spacing(pattern: str) -> str:
    """*pattern*, written with one space between its tokens, as a pattern that
    takes any spacing between them."""
    return r"\s*".join(["", *pattern.split(" "), ""])


_HILL_GUARD = re.compile(
    _any_spacing(
        rf"if \( \( (?P<s>{_NAME}) > 0 \) {_OR} \( (?P<h>{_NAME}) <= 0 \) {_OR} "
        rf"\( (?P=h) >= 1 \) , "
        rf"(?P<body>{_NAME} \* \( (?P=s) \^ \( (?P=h) - 1 \) \) / "
        rf"\( \( {_NAME} \^ (?P=h) \) \+ \( (?P=s) \^ (?P=h) \) \)) , 0 \)"
    )
)


def _without_hill_guard(text: str) -> str:
    """The body of a law that is the `.net` loader's guarded Hill function, and
    any other *text* as it is.

    The guard's ``h <= 0`` and ``h >= 1`` are comparisons over a parameter
    alone, and an h of exactly 1 or 0 sits on one. That is no kink of the law:
    the reaction multiplies the function by s, and for s > 0 the guard is true
    on both sides of the switch, while at s = 0 and h = 1 the rate is 0 on both.
    Before issue #1636 an h of 1 or more at load had the bare body, and
    ``steady_state(sensitivity_params=["h"])`` at h = 1 returned its column;
    read with the guard, it was refused as on a kink. The body has no bend, so
    it is not parsed either: with the guard, 300 Hill laws cost 40 ms of every
    sensitivity run."""
    m = _HILL_GUARD.fullmatch(text)
    return m.group("body").strip() if m else text


#: Past this many characters, a derived parameter written out in what it is
#: built from is read as it is written instead: sympy's parse of it does not
#: finish. One in a corpus model reached 41,048 from 41 (`synthesis_v3.bngl`).
_DERIVED_TEXT_LIMIT = 5_000


def _derived_bends(laws, roots, derived, has_bend) -> list[tuple[str, str]]:
    """``(where, name)`` of each derived parameter that bends in its own
    expression and that a rate law, a rate constant or an initial amount
    reaches, through any chain of derived parameters (issue #1530): each once,
    at the first place that reaches it. A bend is judged where it is written,
    in a parameter written out in what it is built from, and not in each law
    that reads it: a law written out in every derived parameter it reaches can
    be too long to parse, and one shared by many reactions was judged as many
    times."""
    from bngsim._jacobian import _IDENT_RE

    own = set(roots)
    first: dict[str, str] = {}
    for where, text in [*laws, *roots]:
        stack = [n for n in _IDENT_RE.findall(text) if n in derived]
        while stack:
            n = stack.pop()
            if n in first:
                continue
            first[n] = where if (where, n) in own else f"{where}, through {n}"
            stack.extend(m for m in _IDENT_RE.findall(derived[n]) if m in derived)
    return [(w, n) for n, w in first.items() if has_bend(derived[n])]


# As many laws as `_parsed` keeps would be more than a model has with a bend in
# it; what an entry holds is the law's own nodes and a line of text a bend.
_BENDS_KEPT = 1024


@functools.lru_cache(maxsize=_BENDS_KEPT)
def _bends(law) -> tuple[tuple[str, Any, Any, tuple, frozenset], ...]:
    """:func:`_bend_points` of *law*, kept by the law, with the symbols each
    bend's switch reads: none of it moves with the parameters' values, and a
    sensitivity run asked it again of every law on every run (issue #2224:
    15 of 46 ms a run on Giordano 2020, whose bends all read the clock and were
    dropped once described)."""
    import sympy as sp

    out = []
    for construct, at, node, sides in _bend_points(law, sp):
        pool = sides if at is None else [at]
        free = frozenset().union(*(e.free_symbols for e in pool))
        out.append((construct, at, node, tuple(sides), free))
    return tuple(out)


@functools.lru_cache(maxsize=_BENDS_KEPT)
def _law_symbols(law) -> frozenset:
    """*law*'s free symbols, kept: sympy walks the tree for them on each ask."""
    return frozenset(law.free_symbols)


def _bend_points(expr, sp) -> list[tuple[str, Any, Any, list[Any]]]:
    """``(construct, at, node, sides)`` for each bend of *expr*: ``at`` is the
    quantity that is 0 on it, and ``sides`` what *node* is on either side of it,
    to be put in for *node* to read the law there: ``±u`` for ``abs(u)``, the
    two values of ``clamp`` at an edge, and true and false for a comparison of
    an ``if()`` condition. A ``min`` / ``max`` has no ``at``: its ``sides`` are
    its arguments, of which the tied ones are the caller's to find."""
    from bngsim._jacobian import _kink_bindings

    clampval = _kink_bindings(sp)["clampval"]
    found: list[tuple[str, Any, Any, list[Any]]] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, sp.Abs):
            u = node.args[0]
            found.append((f"abs({u})", u, node, [u, -u]))
        elif isinstance(node, (sp.Max, sp.Min)):
            found.append(
                (f"{type(node).__name__.lower()}{node.args}", None, node, list(node.args))
            )
        elif type(node) is clampval:
            lo, x, hi = node.args
            found.append((f"clamp({lo}, {x}, {hi})", x - lo, node, [lo, x]))
            found.append((f"clamp({lo}, {x}, {hi})", x - hi, node, [x, hi]))
        elif isinstance(node, sp.Piecewise):
            for value, cond in node.args:
                for rel in cond.atoms(sp.core.relational.Relational):
                    found.append((f"if({rel}, ...)", rel.lhs - rel.rhs, rel, [sp.true, sp.false]))
                stack.append(value)
            continue
        stack.extend(node.args)
    return found


@functools.lru_cache(maxsize=4096)
def _parsed(text: str, finite: frozenset[str] = frozenset()):
    """The sympy parse of a rate law's text, kept: a batch asks each row's
    clone, whose laws read the same. Read with ExprTk's other calls as their
    closed forms, as the sensitivity RHS reads it: ``10*sum(abs(q), s)`` at
    q = 0 is on the bend ``10*(abs(q) + s)`` is on (issue #1803). *finite*
    names what the law reads as a finite number (issue #1514): without it, a 0
    times a name under a bend, such as ``min(q + 0*s, 1)``, does not parse, and
    the law goes unjudged."""
    from bngsim._jacobian import _exprtk_to_sympy

    return _exprtk_to_sympy(text, bends=True, closed_forms=True, finite=finite)


def _clamp(lo, x, hi):
    """ExprTk's ``e_clamp``, for the parse's ``clampval``: ``lo`` where x < lo,
    else ``hi`` where x > hi, else ``x``."""
    return lo if x < lo else (hi if x > hi else x)


def _values(exprs, subs, sp) -> list[float]:
    """*exprs* at the parameter values *subs*, in double precision. Each Float is
    printed as the double it holds: sympy's own printer writes 15 digits, and
    ``q/3.0 - 1`` at q = 3, which the engine reads 0, read -1e-15."""
    from bngsim._switch_sensitivity import _double_printer

    # The settings lambdify gives a printer it makes itself, which one handed to
    # it does not get: `exp`, not `math.exp`, which its namespace has no `math`
    # for, and an unknown call by name, for the namespace to find `clampval`.
    printer = _double_printer()(
        {"fully_qualified_modules": False, "inline": True, "allow_unknown_functions": True}
    )
    # `mod` is the engine's fmod: a law's `%` and `mod()` reach here as that
    # call wherever an operand is not a number (issue #1815).
    f = sp.lambdify(
        list(subs),
        list(exprs),
        modules=[{"clampval": _clamp, "mod": math.fmod}, "math"],
        printer=printer,
    )
    return [float(v) for v in f(*subs.values())]


# The models whose reading is kept, and for each the groups of parameters asked
# about (the primaries together, each derived parameter alone) whose laws are.
# Few models: an entry holds its key, the model as written, which is 7 MB for a
# network of 58,000 reactions.
_READINGS_KEPT = 4
_GROUPS_KEPT = 64


class _Reading:
    """What :func:`parameters_on_a_kink` works out of a model's :func:`_shape`:
    which laws and derived parameters hold a bend, and each as it is parsed.
    None of it reads a parameter's value."""

    __slots__ = ("all_names", "derived", "laws", "derived_laws", "spelled", "_texts", "_finite")

    def __init__(self, shape: tuple) -> None:
        from bngsim._codegen import (
            _PY_KEYWORD_PARAM_NAMES,
            _alias_keyword_param,
            _products_written_out,
        )
        from bngsim._jacobian import has_condition_construct
        from bngsim._switch_sensitivity import _BEND_CALL

        names, is_expression, expressions, reactions, functions, species, ic_refs = shape
        self.all_names = names
        # The derived parameters as switch_condition_scope reads them, without its
        # probe of the right-hand side for the clocks.
        scalars = set(names)
        self.derived = {
            n: _products_written_out(e, scalars)
            for n, is_e, e in zip(names, is_expression, expressions, strict=True)
            if is_e and e
        }

        def has_bend(text: str) -> bool:
            return bool(_BEND_CALL.search(text) or has_condition_construct(text))

        # A rate law with no bend and no condition has nothing to sit on, and is not parsed.
        texts, roots = _rate_law_texts(names, reactions, functions, species, ic_refs)
        texts = [(w, _without_hill_guard(t)) for w, t in texts]
        self.laws = [(w, t) for w, t in texts if has_bend(t)]
        self.derived_laws = _derived_bends(texts, roots, self.derived, has_bend)
        # The parser spells a parameter named after a Python keyword (`lambda`) by
        # an alias, and the laws' symbols are read back through it.
        self.spelled = {
            (_alias_keyword_param(n) if n in _PY_KEYWORD_PARAM_NAMES else n): n for n in names
        }
        self._texts: dict[str | None, list[tuple[str, str, bool]]] = {}
        self._finite: dict[tuple, frozenset[str]] = {}

    def texts(self, kept: str | None) -> list[tuple[str, str, bool]]:
        """``(where, text, as_written)`` of each law and derived parameter with
        a bend, for the group that asks about the derived parameter *kept* (or
        about primaries, ``None``): *text* is what to parse, with every derived
        parameter but *kept* written out. ``as_written`` marks a derived
        parameter too long for that, to be read over the derived parameters it
        names (:func:`_kinks`' ``reach``)."""
        got = self._texts.get(kept)
        if got is None:
            from bngsim._codegen import _inline_derived_param_refs

            exprs = (
                self.derived
                if kept is None
                else {k: v for k, v in self.derived.items() if k != kept}
            )
            capped = set(self.derived_laws)
            got = []
            for where, text in [*self.laws, *self.derived_laws]:
                full = _inline_derived_param_refs(text, exprs) or text
                if (where, text) in capped and len(full) > _DERIVED_TEXT_LIMIT:
                    got.append((where, self.derived[text], True))
                else:
                    got.append((where, full, False))
            if len(self._texts) >= _GROUPS_KEPT:
                self._texts.clear()
            self._texts[kept] = got
        return got

    def finite(self, core, values: dict[str, float]) -> frozenset[str]:
        """What a law reads as a finite number, so that a 0 times one is 0 to
        the parse as to the engine (issue #1514): the species, the observables,
        and the parameters :func:`bngsim._jacobian.finite_parameter_names`
        admits. A derived parameter k1/k3 is not. Kept by which values are not
        finite and what the shape does not hold, so a run does not parse the
        derived parameters again, and the parse of a law is found by the same
        set each time."""
        key = (
            frozenset(n for n, v in values.items() if not math.isfinite(v)),
            tuple(core.param_is_internal),
            tuple(core.observable_names),
        )
        got = self._finite.get(key)
        if got is None:
            from bngsim._jacobian import finite_parameter_names

            got = (
                finite_parameter_names(core, self.all_names)
                | frozenset(core.observable_names)
                | frozenset(core.species_names)
            )
            if len(self._finite) >= _GROUPS_KEPT:
                self._finite.clear()
            self._finite[key] = got
        return got


@functools.lru_cache(maxsize=_READINGS_KEPT)
def _reading(shape: tuple) -> _Reading:
    """The :class:`_Reading` of a model's :func:`_shape`, kept by it: a
    sensitivity run asks before every run, and a batch of every row's clone,
    and the laws read the same each time (issue #2224: 4 ms a run on Smith
    2013, in writing its 113 derived parameters and 254 laws out again)."""
    return _Reading(shape)


def parameters_on_a_kink(
    core, param_names: Sequence[str], *, conditions: bool = True
) -> list[str]:
    """Each of *param_names* that a rate law bends at, at the model's present
    values: one line per (parameter, bend), for the refusal to list.

    ``conditions=False`` leaves out the comparisons of ``if()``. There the
    compiled ``∂f/∂p`` is the derivative of the branch taken, one side's, and a
    time course returns it, as AMICI does (issue #382: ``ANPKNS = 0`` under
    ``ANPKNS > 0``); ``abs``, ``min``, ``max`` and ``clamp`` give neither side's.
    A steady state is refused on either (issue #1330).

    What does not move with the values (the laws, their bends, how each is
    parsed) is worked out once for a model as it is written, and a call
    evaluates the bends that read parameters alone (issue #2224)."""
    names = list(dict.fromkeys(param_names))
    if not names:
        return []
    shape = _shape(core)
    try:
        hash(shape)
    except TypeError:
        # A function body that is not text has no hash: read without keeping.
        read = _Reading(shape)
    else:
        read = _reading(shape)
    if not read.laws and not read.derived_laws:
        return []
    try:
        import sympy as sp
    except ImportError:
        return []

    derived, spelled = read.derived, read.spelled
    values = {n: float(core.get_param(n)) for n in read.all_names}
    asked = [p for p in names if p in values]
    finite = read.finite(core, values)
    # Every derived parameter but the one asked about is inlined, so a bend
    # written over a derived parameter is attributed to what it is built from,
    # and the one asked about keeps its name (issue #475): one reading of the
    # laws for all the primaries, and one more per derived parameter asked about.
    groups: list[tuple[set[str], str | None]] = [({p for p in asked if p not in derived}, None)]
    groups += [({p}, p) for p in asked if p in derived]
    # Built for this call, as its memo is filled: kept with the reading, a
    # thread of a batch read another's half-filled entry and missed a kink.
    reach = _reach(derived)
    out: list[str] = []
    for group, kept in groups:
        if not group:
            continue
        for where, text, as_written in read.texts(kept):
            law = _parsed(text, finite)
            if law is None:
                continue
            # A derived parameter too long to parse written out is read as it
            # is written, over the derived parameters it names, whose values
            # the engine has: on a bend that a parameter asked about moves
            # through them, it is refused without asking whether the law has a
            # derivative there, which needs the long text.
            found = _kinks(
                law,
                group,
                spelled,
                values,
                sp,
                conditions,
                reach=reach if as_written else None,
            )
            for p, bend in found:
                out.append(f"{p!r} in {where}: {bend}")
    return out


def _reach(derived: dict[str, str]):
    """``reach(name)``: *name* and every parameter its value is built from,
    through any chain of the derived parameters *derived*."""
    from bngsim._jacobian import _IDENT_RE

    memo: dict[str, frozenset] = {}

    def reach(name: str) -> frozenset:
        got = memo.get(name)
        if got is None:
            memo[name] = frozenset({name})  # a cycle stops here
            out = {name}
            if name in derived:
                for m in set(_IDENT_RE.findall(derived[name])):
                    out |= reach(m)
            got = memo[name] = frozenset(out)
        return got

    return reach


def _kinks(law, asked, spelled, values, sp, conditions, *, reach=None) -> list[tuple[str, str]]:
    """``(parameter, description)`` for each bend of *law* that the present
    values sit on, that a parameter of *asked* moves, and where the law's two
    sides differ in that parameter. A bend that reads anything but parameters
    (the state, the clock) is a crossing in time, and is not judged here.

    With ``reach`` (see :func:`_reach`), *law* is read over derived parameters
    it has not written out: a parameter of *asked* moves a bend through what it
    reaches, and a bend the values sit on is reported without the sides being
    compared, which would need the law written out."""

    def moved(p: str) -> set[str]:
        return set(reach(p) if reach else {p}) & set(asked)

    params = {s: spelled[s.name] for s in _law_symbols(law) if s.name in spelled}
    if not any(moved(p) for p in params.values()):
        return []
    out: list[tuple[str, str]] = []
    for construct, at, node, sides, free in _bends(law):
        if not conditions and isinstance(node, sp.core.relational.Relational):
            continue
        if not free <= params.keys():
            continue
        movers = sorted((s for s in free if moved(params[s])), key=str)
        if not movers:
            continue
        pool = sides if at is None else [at]
        try:
            got = _values(pool, {s: values[params[s]] for s in free}, sp)
        except Exception:
            # A call this cannot evaluate (an engine function): not judged.
            continue
        if at is None:
            # min / max: a tie of the extreme argument.
            extreme = max(got) if construct.startswith("max") else min(got)
            on = [a for a, v in zip(sides, got, strict=True) if v == extreme]
            if len(on) < 2:
                continue
            bend = f"{construct}, whose arguments {on} tie at {extreme:g}"
        else:
            if got[0] != 0.0:
                continue
            on = list(sides)
            bend = None
        if reach is not None:
            line = bend or f"{construct}, on its switch"
            line += (
                " (the sides were not compared: written out, the law that reads it is too"
                " long to parse)"
            )
            for p in sorted(set().union(*(moved(params[s]) for s in movers))):
                out.append((p, _as_written(line, params)))
            continue
        for s in movers:
            p = params[s]
            if _sides_differ(law, node, on, s, params, values, sp):
                line = bend or f"{construct}, on its switch at {p} = {values[p]:g}"
                out.append((p, _as_written(line, params)))
    return out


def _as_written(text: str, params) -> str:
    """*text* with sympy's call names and the parser's keyword aliases
    (``_BNG_KW_lambda``) spelled as the law writes them."""
    text = _SYMPY_CALL.sub(lambda m: _AS_WRITTEN[m.group(1)] + "(", text)
    for s, p in params.items():
        if s.name != p:
            text = re.sub(rf"\b{re.escape(s.name)}\b", p, text)
    return text


def _sides_differ(law, node, sides, sym, params, values, sp) -> bool:
    """Whether *law*, read with each of *sides* put in for *node*, differs in
    slope in *sym* at the parameters' present values, or for a comparison of an
    ``if()``, in value. What else the law reads (the state) is left a symbol, so
    the sides agree only where they agree for every state. A difference this
    cannot finish counts as one: the values are on the bend.

    It is read over real symbols, because over the parser's plain ones ``d|u|``
    is ``re()`` / ``im()`` and a ``Derivative`` that nothing evaluates:
    ``abs(abs(q) - 1)`` at q = 1 raised from the printer rather than being
    refused. Only here, where the values are on a bend: made real, a law costs
    as much again as its parse."""
    jumps = isinstance(node, sp.core.relational.Relational)
    try:
        real = {s: sp.Symbol(s.name, real=True) for s in law.free_symbols}
        law, node, sym = law.xreplace(real), node.xreplace(real), real[sym]
        if not law.has(node):
            # Read over real symbols, the law took the bend into something else.
            return True
        subs = {real[s]: sp.Float(values[p]) for s, p in params.items()}
        first, *others = (law.xreplace({node: side.xreplace(real)}) for side in sides)
        for other in others:
            gaps = [sp.diff(first, sym) - sp.diff(other, sym)]
            if jumps:
                gaps.append(first - other)
            if any(sp.expand(gap.xreplace(subs)) != 0 for gap in gaps):
                return True
    except Exception:
        return True
    return False
