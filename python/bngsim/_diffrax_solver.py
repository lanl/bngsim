"""bngsim._diffrax_solver — Diffrax ODE solver (pure JAX, no CVODE).

Runs the entire ODE solve in JAX/XLA — RHS, Jacobian (AD), and the
adaptive stepper are all JIT-compiled into a single fused computation.
No Python↔C++ boundary crossings during the solve.

Uses Kvaerno5 (5th-order implicit Runge-Kutta, L-stable) for stiff
biochemical systems, with PID step size control.

The RHS, the parameter values and the initial state all come from the built
model (issue #803 step 4). They used to be re-read from the ``.net`` text by
codegen's private parser: a synthesis reaction's rate was multiplied by the last
species, a model without observables crashed, and an initial concentration
written as an expression was looked up as a parameter name.

A rate law that switches on the clock, ``if(time() > t*, ...)``, jumps there.
Stepped across, such a jump cost several times CVODE's error, and at a tight
tolerance the whole step budget (issue #865). So the run is split at the times
the model's crossing schedule places (:mod:`bngsim._crossing_schedule`), and each
piece holds its side of every switch throughout: it integrates the model's held
copy (:mod:`bngsim._held`), whose rate laws read a branch in place of each
comparison (issue #2058). The run also stops at the centre of a narrow smooth
pulse of the clock, which it would step over (issue #1795). A switch on the
model's state, whose times are not known before the run, is refused, as events
are.

Optional dependency: ``pip install diffrax``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from bngsim._jax_rhs import (
    _as_model,
    check_rhs_against_engine,
    generate_jax_rhs,
    jax_available,
)

# ─── Availability check ────────────────────────────────────────────

_DIFFRAX_AVAILABLE: bool | None = None

# A piece of a split run shorter than this, times the run's span, is narrow: one
# Kvaerno5 fails on is solved again with Tsit5 (issue #865).
_NARROW = 1e-3


def diffrax_available() -> bool:
    """Check if diffrax is importable (cached)."""
    global _DIFFRAX_AVAILABLE
    if _DIFFRAX_AVAILABLE is None:
        if not jax_available():
            _DIFFRAX_AVAILABLE = False
        else:
            try:
                import diffrax  # noqa: F401

                _DIFFRAX_AVAILABLE = True
            except ImportError:
                _DIFFRAX_AVAILABLE = False
    return _DIFFRAX_AVAILABLE


# ─── Diffrax solver ─────────────────────────────────────────────────


def _use_ode(message: str) -> ValueError:
    """A refusal that tells the caller to run with ``method='ode'``: a
    :class:`~bngsim.UsageError` (a ``ValueError``, as it was raised before it
    had a type; issue #1702)."""
    from bngsim._error_codes import use_method
    from bngsim._exceptions import UsageError

    return UsageError(message, code="usage.method_unsupported", remedies=[use_method("ode")])


def run_diffrax(
    model,
    param_dict: dict[str, float] | None = None,
    t_start: float = 0.0,
    t_end: float = 100.0,
    n_points: int = 101,
    rtol: float = 1e-8,
    atol: float = 1e-8,
    max_steps: int = 100000,
) -> dict:
    """Run an ODE simulation using Diffrax (pure JAX).

    Parameters
    ----------
    model : Model or str
        The built model, or a ``.net`` path loaded with ``Model.from_net``.
    param_dict : dict[str, float], optional
        Parameter overrides, applied with ``set_param`` to a clone of the model,
        so derived parameters and parameter-valued initial conditions follow.
        Every other parameter keeps the model's value. Naming a derived
        parameter pins it at the value given. The primary parameters are applied
        first and the derived ones after, whatever the order of the keys, so a
        dict naming every parameter -- this function's contract before issue
        #803 -- runs on exactly those values.
    t_start, t_end : float
        Time interval.
    n_points : int
        Number of output time points.
    rtol, atol : float
        Solver tolerances.
    max_steps : int
        Maximum internal solver steps: of the run, or, for a run split at its
        switches and pulses, of each piece. ``n_steps`` counts them all.

    Returns
    -------
    dict
        Keys: 'time' (n_points,), 'species' (n_points, n_sp),
        'species_names' list[str], 'n_steps' int.

    Raises
    ------
    ValueError
        If the model has events, or a rate law that switches on the model's
        state, neither of which this solver implements; if its switches on the
        clock cannot all be placed (see :func:`_pieces`); or if it has a
        construct the JAX RHS does not implement or misdescribes (see
        :func:`bngsim._jax_rhs.check_rhs_against_engine`).
    """
    if not diffrax_available():
        from bngsim._error_codes import install
        from bngsim._exceptions import DependencyError

        raise DependencyError(
            "Diffrax is required for method='diffrax'. Install with: pip install diffrax",
            remedies=[install("diffrax")],
        )

    import diffrax
    import jax
    import jax.numpy as jnp

    # A clone, put back to its initial state: the run starts from the initial
    # state (get_initial_state below), and its switch times have to be of that
    # state too. A counter clock's crossing is placed from the counter's present
    # value, which a run on the model before this one has moved, and then no
    # switch was found and the run stepped across it (issue #865).
    model = _as_model(model).clone()
    model.reset()
    if param_dict:
        derived = {
            n for n, e in zip(model.param_names, model.param_is_expression, strict=True) if e
        }
        # Primaries first: a derived parameter set before one of its inputs would
        # be recomputed over (set_param re-derives), and a key order would decide.
        ordered = sorted(param_dict.items(), key=lambda kv: kv[0] in derived)
        for name, value in ordered:
            model.set_param(name, value)
    if model.n_events:
        # A compartment size that jumps keeps the amounts in it through an event
        # the loader adds (issue #1054), which is no event of the model's own.
        jumps = list(model._core.event_size_jump_compartments)
        n_own = sum(1 for comp in jumps if not comp)
        has = (
            f"this model has {n_own}"
            if n_own
            else "this model keeps the amounts in compartment "
            f"{', '.join(sorted(set(jumps)))} across a jump of its size with one"
        )
        raise _use_ode(
            f"run_diffrax does not implement events, and {has}; use Simulator(method='ode')."
        )
    # A step or bend call over state is one of these since issue #1068: a pulse
    # written as `max(0, 1 - abs(u)/w)` is stepped over where nothing roots it.
    # At this run's parameter values: a condition they decide, such as the
    # `.net` loader's Hill guard at h = 2, switches nothing (issue #1636).
    state_switches = _on_the_state(model, model._state_switch_roots_at_run_values())
    if state_switches:
        raise _use_ode(
            "run_diffrax does not integrate a rate law that switches on the model's state, "
            "with a comparison or a step or bend call such as floor(), max() or abs(), "
            "whose switch times are not known before the run, and this model has "
            f"{state_switches}; use Simulator(method='ode')."
        )
    model, pieces = _pieces(model, float(t_start), float(t_end))
    from bngsim._exceptions import UsageError

    try:
        rhs = generate_jax_rhs(model)
    except UsageError as e:
        # The JAX RHS's refusals name jacobian='auto', which run_diffrax does
        # not take; here the way on is the engine's own integrator.
        if any(r.get("argument") == "jacobian" for r in e.remedies):
            raise _use_ode(str(e)) from None
        raise
    core = model._core
    span = float(t_end) - float(t_start)
    # The parameters in the model's order, derived ones at their evaluated values
    # -- the array the RHS indexes. A held copy's branches are parameters of it, so
    # each piece has an array of its own.
    checked = [float(t_start) + f * span for f in (0.0, 0.37, 0.81, 1.0)]
    params = []
    for piece in pieces:
        if piece.branches is not None:
            core._set_branch_values(piece.branches)
        params.append(jnp.array([core.get_param(n) for n in core.param_names], dtype=jnp.float64))
        to = [t for t in checked if min(piece[:2]) <= t <= max(piece[:2])]
        if to:
            check_rhs_against_engine(model, rhs, times=to)

    # The model's own initial state.
    y0 = jnp.array(np.asarray(core.get_initial_state()), dtype=jnp.float64)
    sp_names = list(model.species_names)

    # Output times
    ts = jnp.linspace(t_start, t_end, n_points)
    out_ts = np.asarray(ts)

    stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
    term = diffrax.ODETerm(lambda t, y, args: rhs(y, t, args))

    # Issue #865. The run is split at the times its rate laws switch at and at its
    # smooth pulses (_pieces). Each piece reads the branches it holds, in every
    # stage of every step (Kvaerno5 reads one at 1.23 steps, past the end of the
    # step, and in a piece's last step past the switch), so that its rate laws have
    # no jump in it and it ends on the switch itself. One compiled solve per solver
    # serves every piece: its bounds, start state, branches and output times are
    # arguments, the output times padded with the piece's end, the last of which is
    # the state the next piece starts from.
    #
    # Kvaerno5's Newton iteration reads roundoff as divergence on a step a few
    # hundred floats long, as a piece can be (a switch 1e-12 before t_end), and the
    # solve turned its steps down until they ran out. Such a solve gives up at the
    # least step here, and a narrow piece it gives up on is solved again with Tsit5,
    # which has no Newton iteration. Tsit5's step is bound by stiffness, so a piece
    # that is not narrow is refused instead. A run with one piece keeps the
    # controller it was given, and raises what diffrax raises.
    def _compiled(solver, controller, throw):
        @jax.jit
        def _solve(a, b, y_a, seg_ts, params):
            sol = diffrax.diffeqsolve(
                term,
                solver,
                t0=a,
                t1=b,
                dt0=jnp.minimum((b - a) / 100.0, 0.01),
                y0=y_a,
                args=params,
                saveat=diffrax.SaveAt(ts=seg_ts),
                stepsize_controller=controller,
                max_steps=max_steps,
                throw=throw,
            )
            # The least step is checked on the step proposed after one is
            # accepted. A solve whose last accepted step lands on b, as short as a
            # step clipped to b can be, comes back dt_min_reached with every
            # point saved; one that stopped short of b leaves inf in sol.ts.
            done = (sol.result == diffrax.RESULTS.successful) | (
                (sol.result == diffrax.RESULTS.dt_min_reached) & (sol.ts[-1] == b)
            )
            return sol.ys, sol.stats["num_steps"], done

        return _solve

    split = len(pieces) > 1
    if split:
        # The least step: 128 floats of the run's time, the step below which a
        # step is roundoff.
        dtmin = (
            128.0
            * np.finfo(np.float64).eps
            * max(abs(float(t_start)), abs(float(t_end)), abs(span))
        )
        # A solve that would need a shorter step gives up. Made to take the least
        # step whatever its error estimate (force_dtmin), Kvaerno5 crawled to
        # max_steps on a short piece, and brought a stiff transient at t ~ 1e6,
        # where the least step is 3e-8, back negative with nothing said.
        controller = diffrax.PIDController(rtol=rtol, atol=atol, dtmin=dtmin, force_dtmin=False)
        solves = [
            _compiled(s(), controller, throw=False) for s in (diffrax.Kvaerno5, diffrax.Tsit5)
        ]
    else:
        solves = [_compiled(diffrax.Kvaerno5(), stepsize_controller, throw=True)]

    species_out = np.empty((n_points, len(sp_names)), dtype=np.float64)
    y_a = y0
    n_steps = 0
    for piece, p in zip(pieces, params, strict=True):
        a, b = piece.start, piece.end
        # A piece reports the output times up to its end, the first also t_start:
        # one on a switch is the piece's before it, as the state does not jump there,
        # only its derivative. A run of one piece, forward or backward, reports them
        # all.
        mine = np.arange(n_points)
        if split:
            past = (out_ts > a) if b > a else (out_ts < a)
            upto = (out_ts <= b) if b > a else (out_ts >= b)
            mine = np.flatnonzero((past | (piece is pieces[0])) & (upto | (piece is pieces[-1])))
        seg_ts = np.full(n_points + 1, b)
        seg_ts[: mine.size] = np.clip(out_ts[mine], min(a, b), max(a, b))
        narrow = split and abs(b - a) < _NARROW * abs(span)
        for solve in solves if narrow else solves[:1]:
            ys, n, ok = solve(
                jnp.float64(a), jnp.float64(b), y_a, jnp.asarray(seg_ts, dtype=jnp.float64), p
            )
            n_steps += int(n)
            if ok or not split:
                break
        else:
            raise _use_ode(
                f"run_diffrax could not integrate the run from {a!r} to {b!r}, next to a "
                f"switch or a pulse, within max_steps={max_steps} and with no step shorter "
                f"than {dtmin:.3g}; use Simulator(method='ode')."
            )
        ys = np.asarray(ys)
        species_out[mine] = ys[: mine.size]
        y_a = jnp.asarray(ys[-1])

    return {
        "time": np.asarray(ts),
        "species": species_out,
        "species_names": sp_names,
        "n_steps": n_steps,
    }


class _Piece(NamedTuple):
    """A stretch of a run on which no rate law switches."""

    start: float
    end: float
    #: The value of each branch of the held copy there; None on the model itself.
    branches: list[float] | None = None


def _on_the_state(model, conditions: tuple[str, ...]) -> list[str]:
    """Those of *conditions*, as :meth:`bngsim.Model.state_switch_root_conditions` writes
    them, that read more than clocks and parameters. It lists a counter that does not go
    up by 1 per unit of time with the state, and the schedule places its crossings too."""
    if not conditions:
        return []
    from bngsim._crossing_schedule import crossing_schedule
    from bngsim._jacobian import _IDENT_CALL_RE, _IDENT_RE
    from bngsim._switch_table import ModelText

    text = ModelText.of(model)
    clocks = crossing_schedule(model).clocks
    known = {name for name, _ in text.parameters} - {name for name, _ in text.functions}
    known.update(name for i, name in enumerate(text.species) if i in clocks)
    known.update(name for name, parts in text.observables if all(i in clocks for i, _ in parts))
    return [
        c
        for c in conditions
        if not known.union(_IDENT_CALL_RE.findall(c)).issuperset(_IDENT_RE.findall(c))
    ]


def _pieces(model, t_start: float, t_end: float) -> tuple[Any, list[_Piece]]:
    """The model a run integrates, and the pieces of it: split where a rate law of
    *model* switches on the clock, and at the centre of each smooth pulse of the
    clock in one, as the model's crossing schedule places them (#2050).

    Where a rate law switches on the clock, literal time or a counter, the model
    integrated is the held copy of *model*, and each piece holds the branches its
    switches take within it. A switch only a reporting function reads
    changes an output, not the trajectory, which is all run_diffrax returns, and
    splits nothing: a split there cost a model whose rate laws never switch hundreds
    of steps, and changed its answer.

    A switch whose crossings the schedule cannot place before the run, or that
    crosses more often than a run may stop, is refused by name: a run that stepped
    across it would be the wrong one #865 returned. So is a run backward in time
    across a switch, or on a model with a switch on a counter clock, whose crossings
    are placed forward.

    A condition on the state that switches nothing on the way is read as the model
    reads it, in a held copy too: an equality, as in ``if(X == 0, 0, a/X)``, which
    a state passes in an instant, or one the parameters decide
    (:meth:`bngsim.Model._state_switch_roots_at_run_values`). Any other is refused."""
    from bngsim._crossing_schedule import crossing_schedule
    from bngsim._expr_tree import to_exprtk
    from bngsim._held import HeldCopyError, held_model
    from bngsim._held_plan import _probe_reader, read_points
    from bngsim._switch_sensitivity import (
        _PLAIN_INSTANT_FLOOR,
        _RUN_STOP_BUDGET,
        _same_instant,
    )

    schedule = crossing_schedule(model)
    switches = {s.id: s for s in schedule.table if s.in_rhs}

    def named(ids) -> str:
        found = {(to_exprtk(switches[i].node), switches[i].owner) for i in ids}
        return "; ".join(f"{text} in {owner!r}" for text, owner in sorted(found))

    of_the_state = {i for i, s in switches.items() if s.reads == "state"}
    crossed = [i for i in of_the_state if switches[i].holds not in ("==", "!=")]
    # A loader that registers a condition on the state with those on the clock leaves
    # it out of the ones a run roots on.
    if crossed and (
        not _on_the_state(model, model.state_switch_root_conditions())
        or _on_the_state(model, model.time_discontinuity_conditions())
    ):
        raise _use_ode(
            "run_diffrax does not integrate a rate law that switches on the model's state, "
            f"whose switch times are not known before the run, and this model has "
            f"{named(crossed)}; use Simulator(method='ode')."
        )
    on_the_clock = [i for i, s in switches.items() if s.reads in ("time", "clock")]
    backward = t_end < t_start
    lo, hi = min(t_start, t_end), max(t_start, t_end)
    if backward and any(switches[i].reads == "clock" for i in on_the_clock):
        raise _use_ode(
            "run_diffrax cannot run backward in time on a model that switches on a "
            "counter clock, whose crossings are placed forward; use "
            "Simulator(method='ode') or run forward."
        )
    found = schedule.evaluate(model, lo, hi, t_ref=t_start, include_triggers=False)
    if found.root_on_t:
        raise _use_ode(
            "run_diffrax cannot place the times these conditions switch at: "
            f"{named(found.root_on_t)}; use Simulator(method='ode')."
        )
    pulses = sorted({o.owner for o in found.over_budget if o.switch_id is None})
    if pulses:
        raise _use_ode(
            "run_diffrax cannot stop at every pulse of this model, which has more of them than a "
            f"run may stop at: those of {', '.join(map(repr, pulses))}; use "
            "Simulator(method='ode')."
        )
    often = {o.switch_id for o in found.over_budget}
    if len(found.crossings) > _RUN_STOP_BUDGET:
        often.update(c.switch_id for c in found.crossings)
    if often:
        raise _use_ode(
            "run_diffrax cannot stop at every switch of this model, which switches more often "
            f"than a run may stop: {named(often)}; use Simulator(method='ode')."
        )
    crossings = sorted({float(c.time) for c in found.crossings if lo < c.time < hi})
    if backward and crossings:
        raise _use_ode(
            "run_diffrax cannot run backward in time across a switch on the clock, and this "
            f"run crosses {crossings}; use Simulator(method='ode') or run forward."
        )
    stops = {float(t) for t in found.pulses if lo < t < hi}
    edges = [t_start]
    for t in sorted(stops.union(crossings), reverse=backward):
        # Crossings within the ODE path's one instant are one.
        if not _same_instant(edges[-1], t, _PLAIN_INSTANT_FLOOR):
            edges.append(t)
    if len(edges) > 1 and _same_instant(edges[-1], t_end, _PLAIN_INSTANT_FLOOR):
        edges.pop()
    edges.append(t_end)
    spans = list(zip(edges, edges[1:], strict=False))
    if not on_the_clock:
        return model, [_Piece(a, b) for a, b in spans]

    try:
        held = held_model(model, as_written=of_the_state)
    except HeldCopyError as e:
        raise _use_ode(
            f"run_diffrax cannot hold the switches of this model's rate laws ({e}); "
            "use Simulator(method='ode')."
        ) from e
    y = np.asarray(model._core.get_initial_state(), dtype=float)
    rates = schedule.clock_rates(model, t_start)

    def at(t: float) -> list[float]:
        there = y.copy()
        for i, rate in rates.items():
            there[i] += rate * (t - t_start)
        return there.tolist()

    probe = _probe_reader(held._live, at)
    pieces = []
    for a, b in spans:
        # Each switch reads the time and the clocks alone, and crosses nowhere within
        # the piece, so its side at one time is its side throughout. The exceptions are
        # an equality, `t == 2`, which holds at 2 alone, and a comparison that rounds onto
        # its threshold, as `exp(-t) > 0` does late in a run: read_points avoids both.
        branches = []
        for k in range(len(held.slots)):
            points = read_points(min(a, b), max(a, b), held.edges.get(k, ()), probe, lambda: stops)
            branches.append(probe(points[0] if points else a, k))  # none: no time lies inside
        pieces.append(_Piece(a, b, branches))
    return held.model, pieces
