"""Shared validation for the output times a run is asked for.

Two forms of the same question reach every backend: an explicit ``sample_times``
list and a uniform ``t_span`` / ``n_points`` grid. Each is checked here, once,
so every entry point that takes one refuses the same requests in the same
words.

:func:`normalize_sample_times` began as the session validator (GH #184): the
stateful network-free sessions (:class:`bngsim.NfsimSession`,
:class:`bngsim.RuleMonkeySession`) accept an explicit ``sample_times`` list so a
host can record observables at a dataset's exact time points instead of a
uniform grid, and routing both through one validator keeps NFsim and RuleMonkey
interchangeable. :meth:`bngsim.Simulator.run` uses it too (issue #1504): it
used to sort and count the list itself and never asked whether the times were
finite, so ``sample_times=[0, 5, inf]`` sent CVODE toward a target it could
never reach, and the run spun inside one CVode call that ``timeout=`` cannot
interrupt.

:func:`validate_time_span` is the same check for a uniform grid, used by
``run``, ``run_batch``, ``run_replicates``, ``parameter_scan`` and
``compute_all_sensitivities`` (issue #1523: the last checked neither the span
nor the count, and ``n_points=0`` there killed the interpreter).

:func:`sample_grid` and :func:`drop_added_rows` are the two forms together
(issue #2012): an interval and the times to report in it, as SciPy's
``t_span`` and ``t_eval`` are. ``run``, ``NfsimSession.simulate`` and
``RuleMonkeySession.simulate`` take both, and each used to drop the interval
without a word and start at the first sample time. ``compute_all_sensitivities``
takes both too (issue #2100), and gives every chunk the one grid.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable
from typing import Any


def normalize_sample_times(sample_times: Iterable[float]) -> list[float]:
    """Validate and sort an explicit output-time list.

    Parameters
    ----------
    sample_times : iterable of float
        The requested output instants (typically a dataset's independent
        variable). Treated as absolute times; the first element is the
        segment start.

    Returns
    -------
    list[float]
        The same instants as ``float``, sorted ascending.

    Raises
    ------
    ValueError
        If fewer than two points are supplied, or any point is not finite.
    """
    times = [float(t) for t in sample_times]
    if len(times) < 2:
        from bngsim._exceptions import UsageError

        raise UsageError(f"sample_times must contain at least 2 points, got {len(times)}")
    # Checked on the list as given, ahead of the sort: sorted() does not order
    # a list that holds a NaN, so the sorted list's ends say nothing about it.
    bad = [t for t in times if not math.isfinite(t)]
    if bad:
        from bngsim._exceptions import UsageError

        raise UsageError(f"sample_times must all be finite, got {bad[0]}")
    return sorted(times)


def validate_time_span(t_span: tuple[float, float], n_points: int) -> tuple[float, float, int]:
    """Validate a uniform output grid: ``n_points`` times from ``t_start`` to ``t_end``.

    Parameters
    ----------
    t_span : tuple[float, float]
        ``(t_start, t_end)``.
    n_points : int
        Number of output points, both ends included.

    Returns
    -------
    tuple[float, float, int]
        ``(t_start, t_end, n_points)``, the times as ``float``.

    Raises
    ------
    ValueError
        If either end is not finite, if ``t_end <= t_start``, or if
        ``n_points < 2``.
    """
    if isinstance(t_span, numbers.Real):
        from bngsim._exceptions import ArgumentTypeError

        raise ArgumentTypeError(_number_for_t_span(t_span, n_points))
    t_start, t_end = (float(t) for t in t_span)
    # Ahead of the order test: a NaN fails every comparison, so
    # `t_end <= t_start` is false for it and for inf alike, and both used to
    # pass through to the solver (issue #1504).
    if not (math.isfinite(t_start) and math.isfinite(t_end)):
        from bngsim._exceptions import UsageError

        raise UsageError(f"t_span must be finite, got ({t_start}, {t_end})")
    if t_end <= t_start:
        from bngsim._exceptions import UsageError

        raise UsageError(f"t_end ({t_end}) must be > t_start ({t_start})")
    if n_points < 2:
        from bngsim._exceptions import UsageError

        raise UsageError(f"n_points ({n_points}) must be >= 2")
    return t_start, t_end, n_points


def _number_for_t_span(t: Any, n_points: object) -> str:
    """The error for a number given as ``t_span``.

    ``run(10)``, and ``run(0, 10)`` with RoadRunner's ``simulate(start, end)``
    in mind, used to fail with "'int' object is not iterable" (issue #1700).
    The second reads as ``t_span=0, n_points=10``: two numbers in order are
    offered as the span, and one number alone as the end of a span from 0.
    ``n_points`` is taken as the caller's only when it is not run()'s default,
    101, which no caller wrote. Which positional argument comes next depends
    on the call (``run_replicates`` takes ``n_replicates`` first), so the
    message does not say.
    """
    text = f"t_span is the interval as one (t_start, t_end) tuple, got the number {t!r}"
    given = (
        isinstance(n_points, numbers.Real) and not isinstance(n_points, bool) and n_points != 101
    )
    if given and float(n_points) > t:  # type: ignore[arg-type]
        start, end = t, n_points
    elif t > 0:
        start, end = 0, t
    else:
        return text + "."
    return text + f": a run from {start!r} to {end!r} is t_span=({start!r}, {end!r})."


#: The interval :meth:`bngsim.Simulator.run` and
#: :meth:`bngsim.Simulator.compute_all_sensitivities` use when given none. The
#: keyword's default is ``None`` (issues #2012, #2100), so that a ``t_span`` the
#: caller passed beside ``sample_times`` can be told from this one, which they
#: did not.
DEFAULT_T_SPAN: tuple[float, float] = (0.0, 100.0)


def sample_grid(
    times: list[float], t_start: float | None, t_end: float | None, *, span: str
) -> tuple[list[float], int, int]:
    """The grid a run walks to report at *times* over ``[t_start, t_end]`` (issue #2012).

    *times* is :func:`normalize_sample_times`'s list. An end given as ``None``
    is the sample times' own, so with neither the grid is *times* and the run
    starts at the first sample time, as a run given only ``sample_times`` always
    has. A start before the first sample time is put first in the grid, and an
    end after the last is put last, so that one solve integrates the whole
    interval: ``run(t_span=(0, 10), sample_times=[5, 10])`` integrates from 0,
    as SciPy's ``solve_ivp(f, (0, 10), y0, t_eval=[5, 10])`` does, where it
    used to start at 5 from the state meant for 0.

    Returns ``(grid, lead, trail)``: ``lead`` and ``trail`` (each 0 or 1) say
    whether the start and the end were put in, and :func:`drop_added_rows`
    takes their rows out of the run's result. *span* names the interval as the
    caller gave it, for the refusal of a sample time outside it.

    Raises
    ------
    UsageError
        If an end is not finite, or a sample time lies outside the interval.
    """
    from bngsim._exceptions import UsageError

    lo = times[0] if t_start is None else require_finite_time("t_start", t_start)
    hi = times[-1] if t_end is None else require_finite_time("t_end", t_end)
    outside = [t for t in times if not lo <= t <= hi]
    if outside:
        raise UsageError(
            f"sample time {outside[0]!r} lies outside {span}: the run integrates over "
            "that interval and reports at the sample times, so each must lie in it. "
            "Widen the interval, or leave it out and the sample times set it.",
            code="usage.conflicting_arguments",
            details={"interval": [lo, hi], "outside": outside[:10], "n_outside": len(outside)},
        )
    lead = int(lo < times[0])
    trail = int(hi > times[-1])
    return [lo] * lead + times + [hi] * trail, lead, trail


def segment_text(t_start: float | None, t_end: float | None) -> str:
    """A session segment's interval as its caller gave it, for
    :func:`sample_grid`'s refusal: ``"the segment t_start=0.0 and t_end=10.0
    give"``."""
    given = [f"{n}={v!r}" for n, v in (("t_start", t_start), ("t_end", t_end)) if v is not None]
    return f"the segment {' and '.join(given)} give{'s' if len(given) == 1 else ''}"


def drop_added_rows(core: Any, n_grid: int, lead: int, trail: int) -> None:
    """Take the rows :func:`sample_grid` put in the grid out of the core result
    *core* of a run over that grid, in place, through every block it holds.

    The start's row is always there, since every backend records its first
    row. The end's is there only where the run reached it: a steady-state stop
    (``run(steady_state=True)``) ends the result at the row it stopped on,
    which is never the first (the solve checks for a steady state from the
    second row on). A stop on the end's own row truncates nothing, so a result
    that still holds every row of the grid and says the steady state was
    reached stopped there: that row is the steady state, and it stays.

    Nor is it there where a cap on an SSA or PSA run's firings ended the run
    (``run(max_sim_steps=)``, issue #2352): the result's last row is then the
    one at the last firing's time, and it stays, however many rows there
    are. The same holds where the run's ``stop_if`` ended it at a firing; where
    it held before the first firing, the result is the start's row alone, and
    that row stays though the grid added it: it is where the run ended.

    The rows a run wrote at firings (``run(output_step_interval=)``, issue
    #2352) stay, before the first sample time and after the last too, as in
    BNG2.pl's ``sample_times`` run. They lie between the grid's rows, so the
    start's row is still the first and the end's the last."""
    if not (lead or trail):
        return
    n = int(core.n_times)
    n_walked = n_grid + int(getattr(core.ssa_diagnostics, "n_output_step_rows", 0))
    stopped = bool(getattr(core.solver_stats, "steady_state_reached", False)) or bool(
        getattr(core.ssa_diagnostics, "ended_by", "")
    )
    end = n - 1 if trail and n == n_walked and not stopped else n
    first = min(lead, end)
    if first == end and end > 0 and getattr(core.ssa_diagnostics, "ended_by", "") == "stop_if":
        first = end - 1
    core.keep_rows(first, end)


def require_finite_time(name: str, t: float) -> float:
    """``t`` as a float, or ``ValueError`` naming ``name`` unless it is finite."""
    value = float(t)
    if not math.isfinite(value):
        from bngsim._exceptions import UsageError

        raise UsageError(f"{name} must be finite, got {value}")
    return value
