"""Stops on a smooth bump of the clock in a rate law (issue #1286).

A rate law shaped as a narrow smooth bump of a clock, a Gaussian
``exp(-((T - c)/s)^2)`` or a ``1/cosh((T - c)/s)^2``, underflows to exactly 0
away from it: ``exp(-10^4)`` is 0 in doubles. From the start of the run to the
bump, the right-hand side is then exactly what it would be with no bump, CVODE's
error estimate is 0, and its step grows until one step spans the bump. Y came
back 0 for 2.212 at every tolerance, on dense output points and in sensitivity
runs alike, with no word. A corner or a condition gets a stop (#714, #1068,
#1127); a smooth bump has neither, so nothing marked where it was.

This finds such bumps in the text and places a stop at each one's centre. A
step that would have spanned the bump ends on its peak instead, where the
rate is largest, so the error test sees the bump and shrinks the step onto it,
and the run restarts there with a small step for the fall. Stops four widths
either side as well were measured no more accurate, on a Gaussian of widths
0.005 to 10, two bumps in one run, and a run that starts on a bump's rise, at
rtol 1e-6 and 1e-12 (within the tolerance of a max_step reference throughout),
and were two restarts more. A stop costs a restart and changes nothing else,
so a bump found where none matters (wide, or never reached) costs only that.

A bump centred past the end of the run with its rise inside the run gets a stop
at the end instead. The step that reaches the last output is taken past it and
read back, and taken over the rise and the peak it read 0 at both ends: with the
centre a width past t = 30, Y(30) was 0 for 0.386.

Recognized, after the run's parameter values are put in:

- ``exp(q)`` with ``q`` a quadratic in one clock with a negative leading
  coefficient (a Gaussian, at any scale and offset), also spelled ``_e^q`` or
  ``pow(_e, q)``;
- ``cosh(u)`` and ``tanh(u)`` with ``u`` affine in one clock (sech², spelled
  ``1/cosh(u)^2`` or ``1 - tanh(u)^2``, whose tanh saturates to exactly 1; a
  tanh step is one stop's worth of restarts more). ExprTk has no ``sech``.

A clock is literal ``time()``, or an observable whose species all change at a
constant rate on two probes of the right-hand side (a counter fed at
``k_clock``, at any rate; not a feed that reads the state). Its value at ``t``
is read from the run's start and that rate, which holds until an event assigns
the counter: a counter an event resets has its bump stopped on where it first
reaches it, and a warning says the passes after a reset are not.
"""

from __future__ import annotations

import contextlib
import functools
import math
import re
import weakref
from typing import Any

from bngsim import _notices

# A rate law with none of these spells no bump, and is not parsed. `_e^q` and
# `pow(_e, q)` are parsed as exp(q).
_BUMP_CALL = re.compile(r"(?<![A-Za-z0-9_.])(?:(?:exp|cosh|tanh)\s*\(|_e\s*\^|pow\s*\(\s*_e\s*,)")
# The clock as the parse reads it: `time()` and no other spelling (`t()` is a
# name in the model, #659).
_TIME_CALL = re.compile(r"(?<![A-Za-z0-9_.])time\s*\(\s*\)")
_NAME = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_]*")
# How far from its centre, in widths, a bump is still more than a rounding of
# its peak: exp(-6^2) is 2.3e-16 of it, and sech² and 1 - tanh² fall as
# 4·e^(-2u), 1.2e-16 at u = 19. A bump centred past the end of the run by less
# than this has its rise inside the run.
_REACH_EXP = 6.0
_REACH_HYPERBOLIC = 19.0


@functools.lru_cache(maxsize=4096)
def _parsed(text: str, finite: frozenset[str] = frozenset()):
    """The sympy parse of a rate law, with ExprTk's other calls as their closed
    forms. Without them, a train of bumps written ``sum(exp(...), exp(...))``
    ran Python's ``sum``, which raised, so none of its bumps had a stop, and Y
    came back 0 for 8.3 where ``exp(...) + exp(...)`` is right (issue #1803).
    *finite* names what the law reads as a finite number (issue #1514):
    without it, a 0 times a name under a reader, such as ``if(0*kx > 1, 0, 1)``
    beside the bump, does not parse, and the bump goes unseen."""
    from bngsim._jacobian import _exprtk_to_sympy

    return _exprtk_to_sympy(text, closed_forms=True, finite=finite)


def _counter_clocks(core, t_start: float, spelled) -> dict[str, tuple[float, float, bool]]:
    """Observable name, as *spelled* in a parse -> ``(value at t_start, rate,
    whether an event assigns one of its species)`` for each observable all of
    whose species change at one constant rate, read from two probes of the
    right-hand side at shifted states and times."""
    import numpy as np

    from bngsim._codegen import _amount_volume_factors

    data = core.codegen_data()
    try:
        conc = np.asarray(core.get_state(), dtype=float)
        d1 = np.asarray(core._eval_rhs(float(t_start), conc))
        d2 = np.asarray(core._eval_rhs(float(t_start) + 1.0, conc + 1.0))
    except Exception:  # pragma: no cover - defensive
        return {}
    constant = {i for i in range(len(d1)) if d1[i] == d2[i] and np.isfinite(d1[i])}
    # An observable reads an amount-valued (SBML substance-units) species as its
    # stored value times its compartment's size (GH #75). A counter so declared
    # in a compartment of size 2 moves at twice its stored rate, and read at the
    # stored one its bump's stop came at twice the bump's time.
    factor, live = _amount_volume_factors(data["species"])
    names = list(core.param_names)
    factor.update({i: float(core.get_param(names[k])) for i, k in live.items()})
    assigned = set(core.event_assigned_species)
    out: dict[str, tuple[float, float, bool]] = {}
    for obs in data["observables"]:
        entries = [(si, w * factor.get(si, 1.0)) for si, w in obs.get("entries") or []]
        if not entries or not all(si in constant for si, _w in entries):
            continue
        rate = sum(w * float(d1[si]) for si, w in entries)
        if rate == 0.0 or not math.isfinite(rate):
            continue
        out[spelled(obs["name"])] = (
            sum(w * float(conc[si]) for si, w in entries),
            rate,
            any(si in assigned for si, _w in entries),
        )
    return out


def _value_calls(expr, sp) -> list[Any]:
    """The ``exp``/``cosh``/``tanh`` calls of *expr* that are part of
    its value, not of a condition. A bump inside a condition (``if(exp(...) >
    0.5, ...)``, a threshold written with ``tanh``) is a crossing, which the
    condition scan places or declines (#904, #1068); a stop here would change
    what that scan decided."""
    calls: list[Any] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, (sp.exp, sp.cosh, sp.tanh)):
            calls.append(node)
        if isinstance(node, sp.Piecewise):
            stack.extend(value for value, _cond in node.args)
        elif isinstance(node, (sp.core.relational.Relational, sp.logic.boolalg.Boolean)):
            continue
        else:
            stack.extend(node.args)
    return calls


def _bumps(expr, sp) -> list[tuple[str, float, float, float]]:
    """``(symbol, centre, width, reach)`` in the symbol's units, for each bump
    of *expr* in one symbol. The reach is how far from the centre the bump is
    more than a rounding of its peak."""
    found: list[tuple[str, float, float, float]] = []
    for node in _value_calls(expr, sp):
        arg = node.args[0]
        if len(arg.free_symbols) != 1:
            continue
        (sym,) = arg.free_symbols
        try:
            poly = sp.Poly(sp.expand(arg), sym)
            coeffs = [float(c) for c in poly.all_coeffs()]
        except (sp.polys.polyerrors.BasePolynomialError, TypeError, ValueError):
            # Not a polynomial in it, or one with a coefficient that is no real
            # number: a width of 0 at a scan point puts zoo in the argument, and
            # raised out of the whole model's stops, every run.
            continue
        if isinstance(node, sp.exp):
            if poly.degree() != 2 or not coeffs[0] < 0.0:
                continue
            a, b = coeffs[0], coeffs[1]
            centre, width, reach = -b / (2.0 * a), 1.0 / math.sqrt(-a), _REACH_EXP
        else:
            if poly.degree() != 1 or coeffs[0] == 0.0:
                continue
            a, b = coeffs
            centre, width, reach = -b / a, 1.0 / abs(a), _REACH_HYPERBOLIC
        if math.isfinite(centre) and math.isfinite(width) and width > 0.0:
            found.append((sym.name, centre, width, reach * width))
    return found


# The stops each model was asked for, by everything else they read: a run, a
# scan point or a fit evaluation at the same values asks again for nothing. Kept
# per model, whose rate laws and reactions are its core's for its life: two
# models with the same functions, values and state are not one model. Keyed on
# those alone, a model whose counter is fed at 1 was handed the stop of one fed
# at 2, at half its bump's time, and stepped over the bump.
_STOPS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_STOPS_MOST = 64
# Each model's function texts, or None where none spells a bump call, read once
# per model for the same reason (issue #2165). Read on every run, they were
# copied out of the core and scanned again, to find no pulse in most models.
# None as well, once it is known, where no bump call's argument can be a bump of
# a clock at any values (issue #2211).
_TEXTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Each model's stops, where it may have some, keyed on what they read: the names
# of the parameters the rate laws that spell a bump call read, or None where a
# counter clock may be among what they read, which keys them on every parameter
# and species (issue #2211). Of the model's structure, so kept for its life too.
_KEYED_ON: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# What _what_the_stops_read says of a model with no bump.
_NO_BUMP = object()


def _bump_texts(core) -> tuple[str, ...] | None:
    """The function texts of *core*, or None if none spells a bump call (or,
    once that is known, if none can be a bump of a clock)."""
    try:
        return _TEXTS[core]
    except (KeyError, TypeError):  # TypeError: a core that takes no weak reference
        pass
    raw = tuple(core.function_expressions)
    texts = raw if any(_BUMP_CALL.search(t) for t in raw) else None
    with contextlib.suppress(TypeError):
        _TEXTS[core] = texts
    return texts


def smooth_pulse_stops(core, t_start: float, t_end: float) -> list[Any]:
    """The stops in ``(t_start, t_end]`` for the smooth bumps of the clock in
    the rate laws, as crossing stops on literal time."""
    # The raw texts first: a model none of whose functions spells one of these
    # calls has no bump, and is answered without the inlined context, which
    # runs to tens of thousands of entries on a large model.
    raw = _bump_texts(core)
    if raw is None:
        return []
    read = _keyed_on(core, raw)
    if read is _NO_BUMP:
        return []
    if read is None:
        key: tuple = (
            tuple(float(core.get_param(n)) for n in core.param_names),
            tuple(float(x) for x in core.get_state()),
            float(t_start),
            float(t_end),
        )
    else:
        # Literal time is the only clock: the state is not read, and only the
        # parameters those rate laws read are (issue #2211). A scan or a fit
        # over another parameter, or a carried run, asks again for nothing.
        key = (tuple(float(core.get_param(n)) for n in read), float(t_start), float(t_end))
    asked: dict[tuple, list[Any]] = {}
    with contextlib.suppress(TypeError):  # a core that takes no weak reference
        asked = _STOPS.setdefault(core, asked)
    stops = asked.get(key)
    if stops is None:
        stops = _resolve(core, float(t_start), float(t_end), raw)
        if len(asked) >= _STOPS_MOST:
            asked.clear()
        asked[key] = stops
    return list(stops)


def hand_on(parent, child) -> None:
    """Give *child*, a clone of *parent*'s core, what is known of *parent*'s
    function texts: the clone's are the same (issue #2211). A ``run_batch`` row
    and a sensitivity chunk each run on a new clone, and read and scanned every
    text again. Worked out on *parent* first where it never ran, so that every
    clone of it after this one is handed it too: from the structure alone, with
    no probe of the right-hand side."""
    try:
        raw = _bump_texts(parent)
        if raw is not None:
            _keyed_on(parent, raw)
    except Exception:  # noqa: BLE001 - a clone is made whatever this can read
        return
    for kept in (_TEXTS, _KEYED_ON):
        with contextlib.suppress(KeyError, TypeError):
            kept[child] = kept[parent]


def _keyed_on(core, raw: tuple[str, ...]):
    """:func:`_what_the_stops_read` of *core*, worked out once per model. A
    model with no bump is answered from :data:`_TEXTS` after that."""
    try:
        return _KEYED_ON[core]
    except (KeyError, TypeError):
        pass
    try:
        read = _what_the_stops_read(core, raw)
    except Exception:  # noqa: BLE001 - nothing read from the structure: key on everything
        read = None
    with contextlib.suppress(TypeError):
        _KEYED_ON[core] = read
        if read is _NO_BUMP:
            _TEXTS[core] = None
    return read


def _names_in(text: str) -> set[str]:
    """Every name in *text* as ExprTk's lexer splits it from a number before
    it: `2kd` reads `kd`."""
    from bngsim._codegen import _EXPRTK_TOKEN_RE

    return {
        part
        for m in _EXPRTK_TOKEN_RE.finditer(text)
        if m.lastgroup == "sym"
        for part in m.group().split(".")
    }


def _what_the_stops_read(core, raw: tuple[str, ...]):
    """What *core*'s stops can depend on, from its structure alone (issue
    #2211): :data:`_NO_BUMP` where no parameter values make any bump call's
    argument a bump of a clock, a tuple of parameter names where the rate laws
    that spell one read literal time and parameters only, and None otherwise.

    Each step answers for every value the parameters and the state can take,
    so that the answer holds for the model's life:

    - A derived parameter is a number of the others. Where one is defined over
      anything else, nothing is read from the structure.
    - :func:`_a_clock_in_a_bump` reads the state only through which observables
      are counters, and more counters can only make it true. False with every
      observable a counter, it is false whatever the state; the same answer
      with none is the answer for every state.
    - Putting numbers in for parameters can lower the degree of a polynomial
      but not raise it, nor make one of what is not. ``exp(q)`` with ``q`` of
      degree below 2 in every symbol that is no parameter, and ``cosh(u)`` or
      ``tanh(u)`` with ``u`` of degree 0, is no bump at any values: a decay,
      ``exp(-kd*time())``, never is.
    - The state is never put in, so a species outside a call's argument
      (``k*S*exp(-((time()-c)/s)^2)``) moves no stop. A call whose argument
      reads anything but the parameters and literal time may be a bump of a
      counter, whose rate any parameter can move: such a model is keyed on
      everything.
    """
    names = list(core.param_names)
    params = set(names)
    exprs = {n: e for n, e in zip(names, core.param_expressions, strict=True) if e}
    observables = set(core.observable_names)
    state = observables | set(core.species_names)
    beyond = state | set(core.function_names) | {"time"}
    if any(_names_in(e) & beyond for e in exprs.values()):
        return None
    if not _clock_in_a_bump_given(core, raw, observables):
        return _NO_BUMP
    if not _clock_in_a_bump_given(core, raw, set()):
        return None  # read through a counter, which the state decides
    texts = _bump_flats(core)
    if not texts:
        return _NO_BUMP
    try:
        import sympy as sp
    except ImportError:  # pragma: no cover
        return None
    parse, spelled = _bump_parser(core)
    spelled_params = {spelled(n) for n in names}
    parsed = [parse(text) for text in texts]
    if None in parsed:
        # A law not parsed now may be once a derived parameter it reads is
        # written over, which leaves its name in place of its expression.
        return None
    if not any(_may_be_a_bump(expr, spelled_params, sp) for expr in parsed):
        return _NO_BUMP
    from bngsim._jacobian import _TIME_SYM

    if any(
        sym.name not in spelled_params and sym.name != _TIME_SYM
        for expr in parsed
        for node in _value_calls(expr, sp)
        for sym in node.args[0].free_symbols
    ):
        return None
    read = set().union(*(_names_in(text) for text in texts))
    todo, found = list(read & params), set()
    while todo:
        name = todo.pop()
        if name not in found:
            found.add(name)
            todo.extend(_names_in(exprs.get(name, "")) & params)
    return tuple(sorted(found))


def _may_be_a_bump(expr, params: set[str], sp) -> bool:
    """Whether some values of *params* make a call of *expr* a bump: the
    structural half of :func:`_bumps`."""
    for node in _value_calls(expr, sp):
        arg = node.args[0]
        least = 2 if isinstance(node, sp.exp) else 1
        for sym in arg.free_symbols:
            if sym.name in params:
                continue
            try:
                if sp.Poly(sp.expand(arg), sym).degree() >= least:
                    return True
            except Exception:  # noqa: BLE001 - not a polynomial in it: values may make it one
                return True
    return False


def _call_arguments(text: str):
    """The text of each bump call's argument in *text*: what a balanced
    ``exp(``, ``cosh(`` or ``tanh(`` holds, the exponent of ``pow(_e, q)``, and
    all that follows ``_e^``."""
    for m in _BUMP_CALL.finditer(text):
        if m.group(0).startswith("_e"):
            yield text[m.end() :]
            continue
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        yield text[m.end() : i]


def _a_clock_in_a_bump(core, t_start: float, raw: tuple[str, ...]) -> bool:
    """Whether a bump call's argument can be a function of a clock alone, read
    from the function texts before anything is inlined or parsed.

    A bump's argument has the clock as its one symbol once the parameter values
    are put in. One that reaches no clock, through the functions and derived
    parameters it names, is no bump; nor is one that reaches a species or an
    observable that is no clock, which stays a second symbol. Most `exp` calls
    in rate laws are one or the other (a Boltzmann factor, a rate of a
    voltage), and inlining and parsing every rate law that holds one took over
    7 minutes a run on MODEL1006230090, whose 22 are all of them."""
    clocks = set(_counter_clocks(core, t_start, lambda name: name))
    return _clock_in_a_bump_given(core, raw, clocks)


def _clock_in_a_bump_given(core, raw: tuple[str, ...], clocks: set[str]) -> bool:
    """:func:`_a_clock_in_a_bump` with the observables *clocks* the counters."""
    state = (set(core.observable_names) | set(core.species_names)) - clocks
    defs = dict(zip(core.function_names, raw, strict=True))
    for name, is_expr, expr in zip(
        core.param_names, core.param_is_expression, core.param_expressions, strict=True
    ):
        if is_expr and expr:
            defs.setdefault(name, expr)

    def reads(text: str) -> tuple[bool, bool, set[str]]:
        names = set(_NAME.findall(text))
        clock = bool(_TIME_CALL.search(text) or names & clocks)
        return clock, bool(names & state), names & defs.keys()

    direct = {name: reads(text) for name, text in defs.items()}
    reach = {name: [clock, other] for name, (clock, other, _named) in direct.items()}
    grew = True
    while grew:
        grew = False
        for name, (_clock, _other, named) in direct.items():
            for k in (0, 1):
                if not reach[name][k] and any(reach[n][k] for n in named):
                    reach[name][k] = grew = True
    for text in raw:
        for arg in _call_arguments(text):
            clock, other, named = reads(arg)
            if (clock or any(reach[n][0] for n in named)) and not (
                other or any(reach[n][1] for n in named)
            ):
                return True
    return False


def _bump_flats(core) -> list[str]:
    """The rate laws, their functions written out, that spell a bump call."""
    from bngsim._switch_sensitivity import _rate_law_flat_parts, _write_flats

    made = _rate_law_flat_parts(core)
    return [t for t in _write_flats(core, made)[: made[1]] if _BUMP_CALL.search(t)]


def _bump_parser(core):
    """``(parse, spelled)``: the parse of a rate law's text, with the derived
    parameters and the products ExprTk reads written out, and a parameter's
    name as that parse spells it."""
    from bngsim._codegen import (
        _PY_KEYWORD_PARAM_NAMES,
        _alias_keyword_param,
        _inline_derived_param_refs,
        _products_written_out,
    )
    from bngsim._jacobian import finite_parameter_names

    def spelled(name: str) -> str:
        """*name* as the parse spells it: a Python keyword is aliased (GH #108),
        and a width named `lambda` was left in the argument unread."""
        return _alias_keyword_param(name) if name in _PY_KEYWORD_PARAM_NAMES else name

    names = list(core.param_names)
    # With the products ExprTk reads written out: `c = j(2)` inlined as it
    # was written parsed as a call, and the pulse on it had no centre.
    scalars = set(names)
    derived = {
        n: _products_written_out(e, scalars)
        for n, is_expr, e in zip(
            names, core.param_is_expression, core.param_expressions, strict=True
        )
        if is_expr and e
    }

    # What the written-out law reads as a finite number: the derived
    # parameters are written out of it, and what is left of the parameters
    # holds a finite number (issue #1514).
    finite = (
        finite_parameter_names(core, names)
        | frozenset(core.observable_names)
        | frozenset(core.species_names)
    )

    def parse(text: str):
        # The law's own products too, with the names: `time() - j(2)`.
        return _parsed(
            _inline_derived_param_refs(_products_written_out(text, scalars), derived), finite
        )

    return parse, spelled


def _resolve(core, t_start: float, t_end: float, raw: tuple[str, ...]) -> list[Any]:
    if not _a_clock_in_a_bump(core, t_start, raw):
        return []
    texts = _bump_flats(core)
    if not texts:
        return []
    try:
        import sympy as sp
    except ImportError:  # pragma: no cover
        return []
    from bngsim._jacobian import _TIME_SYM
    from bngsim._switch_sensitivity import CrossingStop

    parse, spelled = _bump_parser(core)
    values = {spelled(n): float(core.get_param(n)) for n in core.param_names}
    bumps: list[tuple[str, float, float, float]] = []
    for text in texts:
        expr = parse(text)
        if expr is None:
            continue
        subs = {s: values[s.name] for s in expr.free_symbols if s.name in values}
        bumps.extend(_bumps(expr.subs(subs) if subs else expr, sp))
    counters = (
        _counter_clocks(core, t_start, spelled)
        if any(bump[0] != _TIME_SYM for bump in bumps)
        else {}
    )
    times: set[float] = set()
    for sym, centre, width, reach in bumps:
        if sym == _TIME_SYM:
            when, span = centre, reach
        elif sym in counters:
            v0, rate, reset = counters[sym]
            when, span = t_start + (centre - v0) / rate, reach / abs(rate)
            if reset:
                _notices.warn(
                    f"A smooth bump of {sym} at {sym} = {centre:g} is stopped on "
                    f"where {sym} first reaches it, from its value at the start of "
                    f"the run and its rate; an event assigns {sym}, and a pass "
                    "through the bump after that is not stopped on and may be "
                    "stepped over. Pass max_step no larger than the "
                    f"bump's width in time, {width / abs(rate):g}.",
                    code="smooth_pulse.event_reset",
                    stacklevel=2,
                )
        else:
            continue
        if not math.isfinite(when):
            continue
        if t_start < when <= t_end:
            times.add(when)
        elif t_end < when < t_end + span:
            times.add(t_end)
    return [CrossingStop(t, -1, 0.0) for t in sorted(times)]


def apart_from(pulses: list[Any], stops: list[Any], floor: float) -> list[Any]:
    """Those of *pulses* not on the instant of one of *stops* (time-ordered).

    A bump needs a step to end on its instant, not on any particular double,
    and a stop already there is one. Merged as the later of two on literal time,
    a bump centred on a switch took the switch's stop off the double before its
    flip (#1226): Y(20) was 10.0005 for 10 at rtol 1e-2."""
    import bisect

    from bngsim._switch_sensitivity import _same_instant

    times = [stop.time for stop in stops]

    def on_one(t: float) -> bool:
        i = bisect.bisect_left(times, t)
        return any(_same_instant(t, times[j], floor) for j in (i - 1, i) if 0 <= j < len(times))

    return [pulse for pulse in pulses if not on_one(pulse.time)]
