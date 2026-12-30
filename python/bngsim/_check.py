"""A one-call check of a run (issue #1707).

:meth:`bngsim.Result.check` makes the run a result records again with one
setting changed (:meth:`Result.rerun`, issue #1703) and says whether the answer
moved. Each rerun starts from the state the run started from, on a fresh model,
so a check costs the session nothing and compares like with like.

Every comparison is made column by column (species), each on its own scale, so
a species at 1e-3 beside one at 1e3 is judged as carefully as the large one,
and each column's absolute floor is the atol the run applied to that species:

- the *tolerance* check makes the run at a tenth of its ``rtol`` and atol. A
  column's *move* is its largest difference from the run, past its atol, over
  its peak; the check fails where a column moves by more than
  :data:`TOLERANCE_MOVE` (0.1% of its peak), which says the run is not
  converged at its own tolerance. That move is also the run's *drift*;
- every other check (a *path*) is judged column by column against the
  allowance ``max(min(PATH_RTOL_FACTOR·(atol_j + rtol·peak_j),
  max(PATH_CEILING·peak_j, atol_j)), PATH_ATOL_FACTOR·atol_j,
  DRIFT_FACTOR·d_j)``, where ``d_j`` is how far the column itself moves at the
  tighter tolerance, or half how far at twice the tolerance, whichever is
  larger (:func:`spread`): two correct paths each err by about the tolerance, scaled
  by the problem's conditioning, which the drift measures, and never by more
  than 1% of the column's peak for the tolerance alone, unless the column is
  within ``PATH_ATOL_FACTOR`` atol of zero, which resolves it no better;
- a column whose peak is within :data:`TRACE_ATOLS` times its atol, where the
  atol and not rtol holds it (``atol_j > rtol·peak_j``), at the run's points
  and between them on the grid check's run, is not resolved by the run, and
  the report names it. Such a column is judged on the run's whole scale
  alone: against the allowance of a column at the largest peak and atol, with
  the largest drift, so its solver noise is no finding, and a path on which
  it departs from zero as far as the run's own species are large is one
  (issue #1887). One within that band only at its points, and past it between
  them, is resolved: each point is judged past the band, over the larger of
  the band and what the column reaches beside the point (issue #1974);
- a column that is not converged at the run's own tolerance (its move past
  :data:`TOLERANCE_MOVE`) is judged on the run's whole scale, as one not
  resolved is: a path on which it blows up still fails. Where no column is
  converged, the verdict is ``no_base``, and a report on a run that is not
  converged is never ok.

The constants are the developer-side differential harness's
(``parity_checks/differential``, issue #1257). Its comparison is over the whole
trajectory at once, against the largest value of any species, which a column
far smaller than the largest cannot fail; this one is per column.

A run that computed forward sensitivities gets checks of them too
(:data:`SENSITIVITY`, in :mod:`bngsim._check_sensitivity` and
:mod:`bngsim._check_amici`, issues #1893 and #1923), each judged series by
series on the same rules: the tolerance check's run's sensitivities, a
difference quotient, and AMICI's, where it is installed.

Verdicts: ``pass``, ``diff``, ``skip`` (with the reason), ``unsupported`` (the
check does not apply to this run), ``exception`` (the changed run raised),
``no_base`` (no column is converged enough to judge a path against),
``timeout`` (the ``budget`` ran out) and ``info`` (the check reports numbers and
judges nothing: the replicates check of a stochastic run, which neither passes
nor fails, so a report whose only check it is, is never ok).

A stochastic answer is a mean over replicates, so a stack of replicates of one
stochastic run (``run_replicates(..., squeeze=True)``: rows whose seeds all
differ, and that differ in nothing else that changes a draw,
:func:`bngsim._record.replicates`) is checked as one: its
replicates check makes no rerun, and gives each observable's mean over the rows
and the mean's standard error at each output time (issue #2017). Any other
stack is refused: the mean of a scan's rows estimates nothing of one run.

``ok`` says that nothing which ran moved the answer, not that every check ran:
a ``skip`` or an ``unsupported`` check leaves it True. So a report that is ok
with a check that did not run names that check and its reason in ``next``, and
``independent`` says whether another simulator checked the run at all
(:data:`INDEPENDENT`; every other check compares bngsim with itself). A caller
who needs more than that passes ``require=``: those checks are run, the report
is ok only where every one of them passed, and ``next`` says why each did not
and what would make it run (:data:`WHAT_RUNS_IT`, issue #2009).
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bngsim import _record
from bngsim._exceptions import RoundoffStepWarning, UsageError

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bngsim._result import Result

#: Incremented by a change that removes or renames a key, or changes what one
#: holds. A key added is no change of version. 2: the replicates check's status
#: is ``info``, not ``pass`` (so a stochastic run's report is not ok), and its
#: ``z`` is in a single draw's standard deviations, not the mean's standard error.
CHECK_VERSION = 2

#: How many times the run's tolerance two correct paths may differ by: their
#: errors are each about the tolerance, scaled by the problem's conditioning,
#: which a tolerance does not bound.
PATH_RTOL_FACTOR = 1e3
#: And how many times past a column's own move at a tenfold tighter tolerance.
DRIFT_FACTOR = 10.0
#: A path's allowance reads a column's drift as the larger of its move at the
#: tenfold tighter tolerance and its move at this many times the tolerance,
#: over this factor: how far a correct run strays at the run's tolerance, which
#: one tighter run measures only from the run's own error, small by luck as
#: often as not. MODEL1912090001's x15_PI34P2 at rtol 1e-6 erred by 9.5e-5 of
#: its peak, and by 1.0e-3 at half the tolerance and 9.6e-4 at twice it; a
#: compiled run at 1.6e-3 was another correct run, not a finding (issue #1887).
SPREAD_FACTOR = 2.0
#: A column that moves by more than this share of its peak at a tenfold tighter
#: tolerance is not converged at the run's own (the harness's
#: ``UNJUDGEABLE_DRIFT``): the tolerance check fails, and no path is judged on
#: that column.
TOLERANCE_MOVE = 1e-3
#: The most the tolerance alone may forgive a path, as a share of a column's
#: peak. At an rtol of 1e-8 the first term is 1e-5 and this never bites; at a
#: caller's rtol of 1e-3 the first term alone is the whole peak.
PATH_CEILING = 1e-2
#: But a path may always differ by this many times a column's atol: a column
#: whose peak is within a few hundred atol of zero is resolved to no better.
PATH_ATOL_FACTOR = 100.0
#: A column whose peak is within this many times the atol the run applied to
#: it, where that atol (not rtol) holds it, is not resolved by the run: its
#: values are within the solver's absolute error of zero. No check judges it,
#: and the report names it. A column within it at the run's points but past it
#: between them (on the grid check's run) is resolved, and a difference at its
#: points counts only past this many atol (issue #1974).
TRACE_ATOLS = 100.0
#: How many such columns a report names.
MAX_NAMED = 20
#: The grid check's output points, as a multiple of the run's intervals.
GRID_FACTOR = 8
#: How many reruns the replicates check makes of a stochastic run.
DEFAULT_REPLICATES = 10
#: The share of its mean under which the check of a stack of replicates says a
#: mean's standard error is, or how many replicates would bring it there
#: (issue #2017).
RELATIVE_SE_TARGET = 0.01

#: The checks, in the order they run; ``tolerance`` first, as the others are
#: judged against its drift.
DETERMINISTIC = ("tolerance", "grid", "jacobian", "linear_solver", "backend", "second_engine")
STOCHASTIC = ("replicates",)
#: The checks of a run's forward sensitivities (issue #1893), all of which
#: ``"all"`` runs for a run that computed them; :data:`DEFAULT_SENSITIVITY`
#: names the two the default runs. ``sensitivity`` judges the tolerance
#: check's run; ``sensitivity_fd`` makes a difference quotient;
#: ``sensitivity_second_engine`` makes the run in AMICI, where it is installed
#: (issue #1923, :mod:`bngsim._check_amici`).
SENSITIVITY = ("sensitivity", "sensitivity_fd", "sensitivity_second_engine")
#: What ``checks=None`` runs: the cheap checks that catch the common case, and
#: of a run that computed sensitivities, :data:`DEFAULT_SENSITIVITY` too.
DEFAULT_DETERMINISTIC = ("tolerance", "grid")
DEFAULT_STOCHASTIC = ("replicates",)
#: The sensitivity checks a run that computed them gets by default. The
#: quotient is in it (issue #2010): the tolerance tier reruns the same
#: sensitivity code at a tighter tolerance, so a column wrong the same way at
#: every tolerance passes it, and the quotient is the one default check that
#: differentiates the trajectories instead. It costs four runs per column and
#: one more, which ``budget=`` bounds.
DEFAULT_SENSITIVITY = ("sensitivity", "sensitivity_fd")

#: The checks that compare bngsim with another simulator. A report is
#: ``independent`` only where one of them passed: every other check compares
#: bngsim with itself (issue #2009).
INDEPENDENT = ("second_engine", "sensitivity_second_engine")

#: What each check needs of a run to run at all, as ``next`` says it to a
#: caller whose ``require=`` named a check that did not run (issue #2009).
#: Every name in :data:`DETERMINISTIC`, :data:`SENSITIVITY` and
#: :data:`STOCHASTIC` has an entry, which a test pins, so a check added there
#: says what would make it run.
WHAT_RUNS_IT = {
    "tolerance": "an ODE run whose record gives the rtol and atol it ran at",
    "grid": "an ODE run over two or more time points that did not stop at a steady state",
    "jacobian": "an ODE run that did not already use a difference-quotient Jacobian",
    "linear_solver": "an ODE run whose record says which linear solver ran, where the other "
    "one can run the model (KLU needs the model's sparse Jacobian pattern, and a build with "
    "KLU in it)",
    "backend": "an ODE run with both paths here: a C compiler for the compiled one, and no "
    "forward sensitivities, which only compiled code computes",
    "second_engine": "an SBML or Antimony model loaded from a file, unchanged since its "
    "load, run over a time span (t_span or sample_times) from its initial state or from it "
    "with species set by set_concentration (not from where another run ended, a set_state "
    "or a restored named snapshot), each parameter the run changed a global parameter of "
    "the file that no rule and no initial assignment sets, each species set one the file "
    "does not declare constant and no rule sets, in a compartment of constant size, of a "
    "file with no events, with libRoadRunner installed (pip install 'bngsim[roadrunner]')",
    "sensitivity": "an ODE run that computed forward sensitivities (Simulator("
    "sensitivity_params=...) or sensitivity_ic=...) and did not stop at a steady state",
    "sensitivity_fd": "an ODE run that computed forward sensitivities and did not stop at a "
    "steady state, with a column it can step: a primary parameter or initial amount whose "
    "value is not 0 (a derived parameter's column is a partial derivative no set_param "
    "moves), and a budget that reaches it, at four runs per column and one more",
    "sensitivity_second_engine": "a sensitivity run second_engine could make again from the "
    "file, of a model with no event and no switch in its math, with AMICI installed (pip "
    "install amici)",
    "replicates": "a stochastic run (method='ssa' or 'psa') whose record gives its seed, or a "
    "stack of a stochastic run's replicates (run_replicates(..., squeeze=True))",
}

#: What to do about a required check that ran and still did not pass, by its
#: status (issue #2009). A ``skip`` or an ``unsupported`` check did not run, and
#: takes :data:`WHAT_RUNS_IT` instead. A ``diff`` is a finding, which the
#: report's own sentence gives whether the check was required or not, and
#: ``info`` is the replicates check's alone, which ``require=`` refuses.
WHAT_TO_DO = {
    "timeout": "pass a larger budget=",
    "exception": "its note says what the changed run raised",
    "no_base": "it had nothing to judge the run against, for the reason its note gives",
}

_STATUSES = ("pass", "diff", "skip", "unsupported", "exception", "no_base", "timeout", "info")
_NOT_OK = ("diff", "exception", "timeout")
#: A check that reports and judges nothing: neither a pass nor a failure, so it
#: does not make a report ok.
INFO = "info"


def column_atols(
    result: Result, names: list[str], per_species: Any, scalar: float | None
) -> NDArray[np.float64]:
    """Each of *names*' atol as the run applied it. The per-species vector runs
    over the run's state (:attr:`Result.state_names`), which holds more than
    the species where an event or a rule promotes a parameter into it
    (BIOMD0000000001: 12 species, 20 entries), so it is matched by name. A
    Result with no state names (loaded, stacked) has its species first and the
    promoted entries after them, so the vector's first ``len(names)``. A
    column the vector does not cover takes the scalar, the run's ceiling."""
    n = len(names)
    fill = float(scalar) if scalar is not None else 0.0
    if per_species is None:
        return np.full(n, fill)
    per = [float(a) for a in per_species]
    try:
        state = list(result.state_names)
    except Exception:  # noqa: BLE001 - a loaded or stacked Result holds none
        state = []
    if len(state) == len(per):
        index = {name: i for i, name in enumerate(state)}
        return np.asarray([per[index[c]] if c in index else fill for c in names], dtype=float)
    if len(per) >= n:
        return np.asarray(per[:n], dtype=float)
    return np.full(n, fill)


def differences(
    x: NDArray[np.float64], ref: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per column: the largest ``|x - ref|`` over time (``inf`` where the two
    are not finite at the same cells), and the reference's peak ``|ref|``.
    Arrays of another shape are ``inf`` everywhere."""
    x, ref = np.asarray(x, dtype=float), np.asarray(ref, dtype=float)
    n = ref.shape[-1] if ref.ndim == 2 else 0
    fin = np.isfinite(ref)
    peak = np.where(fin, np.abs(ref), 0.0).max(axis=0) if ref.size else np.zeros(n)
    if x.shape != ref.shape:
        return np.full(n, np.inf), peak
    same = (np.isfinite(x) == fin).all(axis=0)
    d = (
        np.where(fin & np.isfinite(x), np.abs(x - ref), 0.0).max(axis=0)
        if ref.size
        else np.zeros(n)
    )
    return np.where(same, d, np.inf), peak


def moves(
    d: NDArray[np.float64], peak: NDArray[np.float64], atol: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each column's difference past its atol, over its peak; 0 for a column
    whose peak is within its atol (nothing in it can count)."""
    over = np.maximum(d - atol, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(peak > atol, over / np.where(peak > 0, peak, 1.0), 0.0)
    return np.where(np.isinf(d), np.inf, rel)


def local_peaks(fine: NDArray[np.float64], n_points: int) -> NDArray[np.float64] | None:
    """Per point of a run of *n_points*, per column: the largest ``|value|``
    that *fine*, the run at :data:`GRID_FACTOR` times the points (the run's
    own among them), reaches over the intervals beside that point; None where
    *fine* is not such a run. A point on a column's zero has the column's
    amplitude beside it; a point far from a spike between two others does not
    (issue #1926)."""
    a = np.asarray(fine, dtype=float)
    g, n = GRID_FACTOR, n_points - 1
    if a.ndim != 2 or n < 1 or a.shape[0] != n * g + 1:
        return None
    a = np.where(np.isfinite(a), np.abs(a), 0.0)
    inside = np.maximum(a[: n * g].reshape(n, g, a.shape[1]).max(axis=1), a[g::g])
    none = np.zeros((1, a.shape[1]))
    out: NDArray[np.float64] = np.maximum(np.vstack([none, inside]), np.vstack([inside, none]))
    return out


def local_moves(
    x: NDArray[np.float64],
    ref: NDArray[np.float64],
    atol: NDArray[np.float64],
    peak: NDArray[np.float64],
    local: NDArray[np.float64],
    near: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Per column: its largest difference of *x* from *ref* past its atol, at
    each point over the larger of the column's *peak* and its :func:`local_peaks`
    there; ``inf`` where the two are not finite at the same cells.

    A column of *near* (one whose peak at the run's points is within
    :data:`TRACE_ATOLS` atol of zero, resolved only by what it reaches between
    them, issue #1974) has every value at the points within the band the run
    does not resolve: at each point its difference counts only past that many
    atol, over the larger of that band and what the column reaches beside the
    point. Noise at a few atol beside a transient between two points, or in
    the tail after it, is no finding; a rerun that leaves the band at a point
    is one, judged there, so a spike between two points excuses no other."""
    x, ref = np.asarray(x, dtype=float), np.asarray(ref, dtype=float)
    fx, fr = np.isfinite(x), np.isfinite(ref)
    d = np.where(fx & fr, np.abs(x - ref), 0.0)
    scale = np.maximum(np.asarray(peak, dtype=float)[None, :], local)
    over = np.maximum(d - atol, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(scale > atol, over / np.where(scale > 0, scale, 1.0), 0.0)
        if near is not None and np.any(near):
            floor = TRACE_ATOLS * np.broadcast_to(np.asarray(atol, dtype=float), scale.shape[1:])
            band = np.maximum(local, floor[None, :])
            far = np.maximum(d - floor[None, :], 0.0) / np.where(band > 0, band, 1.0)
            rel = np.where(near[None, :], far, rel)
    out: NDArray[np.float64] = np.where(
        (fx != fr).any(axis=0), np.inf, rel.max(axis=0) if rel.size else 0.0
    )
    return out


def allowance(
    peak: NDArray[np.float64], atol: NDArray[np.float64], rtol: float, drift: NDArray[np.float64]
) -> NDArray[np.float64]:
    """How far two correct paths may be apart in each column: see the module
    docstring."""
    by_tol = np.minimum(
        PATH_RTOL_FACTOR * (atol + rtol * peak), np.maximum(PATH_CEILING * peak, atol)
    )
    return np.maximum(np.maximum(by_tol, PATH_ATOL_FACTOR * atol), DRIFT_FACTOR * drift)


def resolved(
    peak: NDArray[np.float64], atol: NDArray[np.float64], rtol: float
) -> NDArray[np.bool_]:
    """The columns the run resolves: not within :data:`TRACE_ATOLS` of their
    atol of zero where that atol, not rtol, holds them (a column at 0 with an
    atol of 0 resolves nothing either)."""
    return ~((peak <= TRACE_ATOLS * atol) & ((atol > rtol * peak) | (peak == 0)))


def spread(
    tight: NDArray[np.float64],
    loose: NDArray[np.float64] | None,
    peak: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Each column's drift for a path's allowance: its move at the tighter
    tolerance, or its move at :data:`SPREAD_FACTOR` times the tolerance over
    that factor, whichever is larger (*loose* None where that run failed).
    The looser run widens a column only where its move is finite, and by at
    most :data:`TOLERANCE_MOVE` of the column's *peak*: a looser run that
    blows up says nothing of a correct run's scatter, and one not converged
    itself would forgive any path."""
    if loose is None:
        return tight
    half = np.asarray(loose, dtype=float) / SPREAD_FACTOR
    ok = np.isfinite(half)
    half = np.where(ok, half, 0.0)
    if peak is not None:
        half = np.minimum(half, TOLERANCE_MOVE * np.asarray(peak, dtype=float))
    return np.maximum(tight, half)


def path_margins(
    d: NDArray[np.float64],
    peak: NDArray[np.float64],
    atol: NDArray[np.float64],
    rtol: float,
    drift: NDArray[np.float64],
    judged: NDArray[np.bool_],
    own: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per column: its difference *d* over its allowance, and over its scale,
    each 0 where *judged* is False. A column in *own* (default: those the run
    resolves, :func:`resolved`) is held to its own allowance and peak. Any
    other, one the run does not resolve or one not converged at its
    tolerance, is held to the run's whole scale as well: the larger of its own
    allowance and that of a column at the largest peak and atol with the
    largest drift of an *own* column, read on the largest peak. Within its
    atols, or its own scatter, it is noise; past the run's scale it is a
    finding, and so is a value non-finite where the reference's is not.
    Shared by :meth:`bngsim.Result.check` and the developer-side differential
    harness, so a verdict means one thing in both (issue #1887)."""
    mine = resolved(peak, atol, rtol) if own is None else np.asarray(own, dtype=bool)
    allow = allowance(peak, atol, rtol, drift)
    scale = peak
    other = ~mine
    if other.any() and peak.size:
        keep = np.isfinite(drift) & mine
        dmax = float(drift[keep].max()) if keep.any() else 0.0
        largest = float(peak.max())
        whole = allowance(
            np.array([largest]), np.array([float(atol.max())]), rtol, np.array([dmax])
        )[0]
        allow = np.where(other, np.maximum(allow, whole), allow)
        scale = np.where(other, largest, peak)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            allow > 0, d / np.where(allow > 0, allow, 1.0), np.where(d > 0, np.inf, 0.0)
        )
        rel = np.where(scale > atol, d / np.where(scale > 0, scale, 1.0), 0.0)
    ratio = np.where(judged, np.nan_to_num(ratio, nan=np.inf), 0.0)
    return ratio, np.where(judged, rel, 0.0)


def _num(x: Any) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


class Report(dict):  # type: ignore[type-arg]
    """:meth:`Result.check`'s dict, whose ``str()`` is its plain-text form.

    It is a ``dict`` in every other way: ``json.dumps(report, allow_nan=False)``
    writes it.
    """

    __slots__ = ()

    def __str__(self) -> str:
        return text(self)

    def text(self) -> str:
        """The plain-text form, as ``str()`` gives it."""
        return text(self)


class _Out(Exception):
    """The budget ran out before a check could start or finish."""


def check(
    result: Result,
    *,
    checks: Any = None,
    require: Any = None,
    budget: float | None = None,
    replicates: int | None = None,
) -> Report:
    """:meth:`Result.check`."""
    stack = result._species.ndim == 3
    if stack:
        is_replicates, why = _record.replicates(result)
        if is_replicates is not True:
            raise UsageError(
                "Result.check() checks one run, or a stack of replicates of one stochastic "
                f"run (run_replicates(..., squeeze=True)). This stack is neither: {why}. "
                "Check each row (the list run_batch or run_replicates returns without "
                "squeeze=True).",
                code="usage.invalid_argument",
                details={"reason": why, "rows_differ": result.record["rows_differ"]},
            )
        if replicates is not None:
            raise UsageError(
                "check(replicates=...) is how many times the check makes one stochastic run "
                "again; a stack of replicates is checked over its own rows, so it takes none.",
                code="usage.invalid_argument",
                details={"replicates": repr(replicates)},
            )
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int | float) or not budget > 0
    ):
        raise UsageError(f"check(budget=...) takes seconds > 0 or None, got {budget!r}")
    if replicates is None:
        replicates = DEFAULT_REPLICATES
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 2:
        raise UsageError(
            f"check(replicates=...) takes a whole number of 2 or more, got {replicates!r}"
        )
    rec = result.record
    run = rec.get("run")
    method = None if run is None else run.get("method")
    stochastic = None if method is None else method in _record.STOCHASTIC
    known = DETERMINISTIC + SENSITIVITY + STOCHASTIC
    from bngsim import _check_sensitivity

    sens = not stochastic and not stack and _check_sensitivity.present(result)
    if checks is None:
        names = list(DEFAULT_STOCHASTIC if stochastic else DEFAULT_DETERMINISTIC)
        names += list(DEFAULT_SENSITIVITY) if sens else []
    elif checks == "all":
        names = list(STOCHASTIC if stochastic else DETERMINISTIC)
        names += list(SENSITIVITY) if sens else []
    else:
        names = [checks] if isinstance(checks, str) else list(checks)
        bad = [n for n in names if n not in known]
        if bad:
            raise UsageError(
                f"check(checks=...) does not know {bad[0]!r}: it takes None (the default "
                f"set), 'all', or names from {', '.join(known)}.",
                code="usage.invalid_argument",
                details={"checks": bad, "accepted": list(known)},
            )
        names = list(dict.fromkeys(names))
    required = _required(require, known)
    # require= adds its checks to the ones asked for (issue #2009).
    names += [n for n in required if n not in names]
    deadline = None if budget is None else time.monotonic() + float(budget)

    out = Report()
    out["check_version"] = CHECK_VERSION
    out["ok"] = False
    out["independent"] = False
    out["required"] = required
    out["required_not_passed"] = []
    out["method"] = method
    out["stochastic"] = stochastic
    out["n_runs"] = int(result._species.shape[0]) if stack else None
    out["rtol"] = None
    out["atol"] = None
    out["drift"] = None
    out["bound"] = None
    out["converged"] = None
    out["n_not_resolved"] = None
    out["not_resolved"] = []
    out["n_between"] = 0
    out["checks"] = []

    roundoff = any(n.code == "solver.roundoff_steps" for n in result._notices)
    if stack:
        # A stack of replicates (issue #2017): nothing is made again.
        for name in [n for n in known if n in names]:
            if name == "replicates":
                out["checks"].append(_ensemble(result))
            else:
                note = f"a {method} run is stochastic: see replicates"
                out["checks"].append(_verdict(name, "unsupported", note=note))
        return _finish(out, roundoff)
    if run is None:
        for name in names:
            out["checks"].append(
                _verdict(name, "unsupported", note="the result records no run to make again")
            )
        return _finish(out, roundoff)

    ctx = _Context(result, rec, deadline)
    out["rtol"] = ctx.rtol
    out["atol"] = ctx.atol
    order = [n for n in known if n in names]
    for name in order:
        v = ctx.run_check(name, replicates)
        out["checks"].append(v)
    if ctx.moved is not None and ctx.moved.size:
        out["drift"] = _num(ctx.moved.max())
        out["converged"] = bool(ctx.moved.max() <= TOLERANCE_MOVE)
        trace = [n for n, keep in zip(ctx.names, ctx.relevant, strict=True) if not keep]
        if ctx.fine_needed and any(
            c["name"] == "tolerance" and c["status"] == "timeout" for c in out["checks"]
        ):
            # The budget ran out before the run that tells a column near zero
            # only at its points from one near zero between them too: the
            # tolerance check is a timeout, and its note names them as not
            # judged, not as not resolved.
            trace = []
        out["n_not_resolved"] = len(trace)
        out["not_resolved"] = trace[:MAX_NAMED]
    # The columns and series judged on the values beside their points (issue
    # #1926), counted where a pass would otherwise say nothing of them.
    out["n_between"] = ctx.n_between + ctx.sens_between
    out["bound"] = TOLERANCE_MOVE
    return _finish(out, roundoff, unseen=ctx.between_unseen())


def _required(require: Any, known: tuple[str, ...]) -> list[str]:
    """``require=``'s checks, in the order they run (issue #2009): the report
    is ok only where every one of them passed. ``replicates`` is refused, as it
    judges nothing and so never passes, and ``"all"``, as it would require
    checks a run cannot have."""
    if require is None:
        return []
    takes = [n for n in known if n != "replicates"]
    given: list[Any] | None
    if isinstance(require, str):
        given = [require]
    else:
        try:
            given = None if isinstance(require, dict) else list(require)
        except TypeError:
            given = None
        if given is None or not all(isinstance(n, str) for n in given):
            from bngsim._exceptions import ArgumentTypeError

            raise ArgumentTypeError(
                f"check(require=...) takes a check name or a list of them, got {require!r}",
                details={"require": repr(require), "accepted": takes},
            )
    names: list[str] = list(given)
    if "replicates" in names:
        raise UsageError(
            "check(require=...) cannot take 'replicates': it reports numbers and judges "
            "nothing, so no report passes it. A stochastic answer is a mean over replicates, "
            "checked against a closed form or another simulator.",
            code="usage.invalid_argument",
            details={"require": ["replicates"], "accepted": takes},
        )
    if "all" in names:
        raise UsageError(
            "check(require=...) takes the names of the checks the report must have passed, "
            f"not 'all' (which would require checks a run cannot have): {', '.join(takes)}.",
            code="usage.invalid_argument",
            details={"require": ["all"], "accepted": takes},
        )
    bad = [n for n in names if n not in known]
    if bad:
        raise UsageError(
            f"check(require=...) does not know {bad[0]!r}: it takes names from "
            f"{', '.join(takes)}.",
            code="usage.invalid_argument",
            details={"require": bad, "accepted": takes},
        )
    return [n for n in known if n in names]


def _ok_alone(out: Report) -> bool:
    """Whether the report is ok on its checks alone, before ``require=``: a
    check passed, none moved the answer, raised or ran out of budget, and the
    run is converged."""
    statuses = [c["status"] for c in out["checks"]]
    return (
        bool(statuses)
        and "pass" in statuses
        and not any(s in _NOT_OK for s in statuses)
        and out.get("converged") is not False
    )


def _finish(out: Report, roundoff: bool = False, *, unseen: str | None = None) -> Report:
    statuses = [c["status"] for c in out["checks"]]
    by = {c["name"]: c["status"] for c in out["checks"]}
    # Only another simulator's agreement makes a run checked independently:
    # every other check compares bngsim with itself (issue #2009).
    out["independent"] = any(by.get(n) == "pass" for n in INDEPENDENT)
    out["required_not_passed"] = [n for n in out["required"] if by.get(n) != "pass"]
    out["ok"] = _ok_alone(out) and not out["required_not_passed"]
    out["n_pass"] = statuses.count("pass")
    out["n_diff"] = statuses.count("diff")
    out["n_info"] = statuses.count(INFO)
    out["next"] = _next(out, roundoff, unseen=unseen)
    return out


#: The next step for a run that took steps too small to move its clock
#: (issue #1837) and moves with the tolerance: a tighter one makes it worse.
ROUNDOFF_NEXT = (
    "The answer moves with the tolerance, and the run took steps too small to move "
    "its clock (its notice solver.roundoff_steps), which a tighter tolerance makes "
    "worse: read the rows from the time the notice names on as suspect, and run "
    "nearer t = 0 where the model allows it."
)


def _next(out: Report, roundoff: bool = False, *, unseen: str | None = None) -> str:
    """What to do next. *roundoff*: the run took steps where t + h == t.

    A required check that did not pass and is no diff is said after any
    trouble the other checks find (a diff, a run not converged, a check that
    raised or ran out of budget), and otherwise first, after only a column
    not resolved (issue #2009's item 3) and before what did not run. A
    required check that is a diff is a finding, which the report's own
    sentence gives where it is the first diff, and is named after it where it
    is not. So no ``require=`` hides a finding, and no finding hides why a
    required check did not pass (issue #2009)."""
    required = out.get("required_not_passed") or []
    status = {c["name"]: c["status"] for c in out["checks"]}
    first_diff = next((c["name"] for c in out["checks"] if c["status"] == "diff"), None)
    also = [n for n in required if status.get(n) == "diff" and n != first_diff]
    moved = ""
    if also:
        one = len(also) == 1
        moved = (
            f" {', '.join(also)} {'was' if one else 'were'} required and moved the answer "
            f"too: read {'its note' if one else 'their notes'}."
        )
    missing = [n for n in required if status.get(n) != "diff"]
    if not missing:
        return _with_not_reached(out, _next_alone(out, roundoff, unseen=unseen) + moved)
    gone = set(missing)
    rest = Report(out)
    rest["checks"] = [c for c in out["checks"] if c["name"] not in gone]
    rest["required_not_passed"] = []
    rest["ok"] = _ok_alone(rest)
    trouble = rest.get("converged") is False or any(
        c["status"] in (*_NOT_OK, "no_base", INFO) for c in rest["checks"]
    )
    if trouble:
        lead = _next_alone(rest, roundoff, unseen=unseen) + moved
        asked = _required_next(out, missing, budget_said="pass a larger budget=" in lead)
        said = lead + " " + asked
    elif not rest["ok"]:
        # Nothing else ran to say anything of: the required checks are all.
        said = _required_next(out, missing)
    else:
        asked = _required_next(out, missing)
        lead, tail = _ok_next(rest, unseen)
        said = asked + tail if lead == PLAIN_NEXT else lead + " " + asked + tail
    return _with_not_reached(out, said)


def _with_not_reached(out: Report, said: str) -> str:
    """*said*, and the columns a timed-out check did not reach where it does
    not name them already: a diff elsewhere leads ``next``, and the quotient's
    columns are still named (issue #2010)."""
    timed = [c for c in out["checks"] if c["status"] in ("timeout", "diff")]
    extra = _not_reached([c for c in timed if _not_reached([c]).strip() not in said])
    return said + extra


#: What ``next`` says of a report on which nothing moved the answer, and
#: nothing more is to be said.
PLAIN_NEXT = "No check moved the answer past its bound."


def _next_alone(out: Report, roundoff: bool = False, *, unseen: str | None = None) -> str:
    """What the report's checks say to do next, ``require=`` aside."""
    diffs = [c for c in out["checks"] if c["status"] == "diff"]
    if diffs and diffs[0]["name"] == "tolerance":
        if roundoff:
            return ROUNDOFF_NEXT
        return (
            "The answer moves when the tolerance is tightened: rerun at a tighter rtol and "
            "atol (result.rerun(rtol=..., atol=...)) until it does not, and report that run."
        )
    if diffs and diffs[0]["name"] == "sensitivity":
        return (
            "The sensitivities move when the tolerance is tightened: rerun at a tighter rtol "
            "and atol (result.rerun(rtol=..., atol=...)) until they do not, and report that "
            "run's sensitivities."
        )
    if diffs and diffs[0]["name"] == "sensitivity_fd" and diffs[0].get("diff_not_converged"):
        return (
            "The sensitivities that disagree with a difference quotient are not converged at "
            "the run's tolerance: rerun at a tighter rtol and atol (result.rerun(rtol=..., "
            "atol=...)) and check that run's sensitivities."
        ) + _not_reached(diffs[:1])
    if diffs and diffs[0]["name"] == "sensitivity_fd":
        return (
            "The forward sensitivities disagree with a difference quotient of the trajectories "
            "(sensitivity_fd): on a model bngsim accepts, that is a bug worth reporting at "
            "https://github.com/lanl/bngsim/issues, with json.dumps(report), result.record and "
            "the model file. Do not report those sensitivities."
        ) + _not_reached(diffs[:1])
    if diffs and diffs[0]["name"] == "sensitivity_second_engine":
        if diffs[0].get("diff_not_converged"):
            return (
                "What disagrees with AMICI is not converged at the run's tolerance, and agrees "
                "better at a tenth of it: rerun at a tighter rtol and atol "
                "(result.rerun(rtol=..., atol=...)) and check that run."
            )
        d0 = diffs[0]
        if d0.get("confirmed_tighter"):
            # What holds a decade tighter, not all that disagreed at the run's.
            held = d0.get("confirmed_in") or []
            sens, states = "sensitivities" in held, "states" in held
        else:
            margin = d0.get("margin")
            sens, states = margin is None or margin > 1.0, bool(d0.get("state_diff"))
        what = (
            "trajectory and forward sensitivities"
            if sens and states
            else ("trajectory" if states else "forward sensitivities")
        )
        if diffs[0].get("confirmed_tighter") is None:
            return (
                f"bngsim and AMICI disagree on this model's {what} at the run's tolerance, and a "
                "tighter comparison did not settle whose it is: rerun at a tighter rtol and atol "
                "(result.rerun(rtol=..., atol=...)) and check that run; if they still disagree, "
                "report it at https://github.com/lanl/bngsim/issues with json.dumps(report) and "
                "the model file."
            )
        pinned = (diffs[0].get("engine") or {}).get("pinned")
        if pinned is None:
            caveat = (
                "Whether this AMICI is the commit bngsim's AMICI parity suite pins cannot be "
                "told (its install records no commit), and some AMICI releases misread models; "
                "check with that commit before reporting. "
            )
        elif not pinned:
            caveat = (
                "This AMICI is not the commit bngsim's AMICI parity suite pins, and some AMICI "
                "releases misread models; check with that commit before reporting. "
            )
        else:
            caveat = ""
        return (
            f"bngsim and AMICI disagree on this model's {what}, and still do a decade tighter: "
            "one of them reads the model differently, or computes its sensitivities wrong. "
            + caveat
            + "Report it at https://github.com/lanl/bngsim/issues with json.dumps(report) and the "
            "model file, and do not report those sensitivities."
        )
    if diffs and diffs[0]["name"] == "second_engine":
        return (
            "bngsim and libRoadRunner disagree on this model: one of them reads it "
            "differently. Report it at https://github.com/lanl/bngsim/issues with "
            "json.dumps(report) and the model file."
        )
    if diffs:
        return (
            f"Two bngsim paths disagree ({diffs[0]['name']}): on a model bngsim accepts, that "
            "is a bug worth reporting at https://github.com/lanl/bngsim/issues, with "
            "json.dumps(report), result.record and the model file. Do not report the "
            "number as resolved."
        )
    timed = [c for c in out["checks"] if c["status"] == "timeout"]
    if timed:
        names = ", ".join(c["name"] for c in timed)
        return (
            f"The budget ran out before {names}: the result is not checked until "
            "they run; pass a larger budget=." + _not_reached(timed)
        )
    if any(c["status"] == "exception" for c in out["checks"]):
        return "A changed run raised: read its note before relying on the result."
    if any(c["status"] == "no_base" for c in out["checks"]) or out.get("converged") is False:
        if out.get("converged") is None:
            # No drift: the run at a tenfold tighter tolerance raised, which
            # says nothing of whether the run is converged.
            return (
                "The run at a tenfold tighter tolerance raised, so no path could be judged "
                "against it: read the checks' notes before relying on the result."
            )
        if roundoff:
            return ROUNDOFF_NEXT
        return (
            "The run is not converged at its own tolerance, so no path could be judged: "
            "rerun at a tighter rtol and atol and check that."
        )
    info = [c for c in out["checks"] if c["name"] == "replicates" and c["status"] == INFO]
    if info and out.get("n_runs") is not None:
        return _ensemble_next(info[0])
    if info:
        return (
            "The replicates check judges nothing, so this run is not checked: a stochastic "
            "run is one draw. Report the mean over replicates with its standard error, not "
            "this trajectory: check() of run_replicates(n, ..., squeeze=True) gives both at "
            "each output time. Check that mean against a closed form or another simulator, "
            "allowing for its standard error."
        )
    if not out["ok"]:
        return "No check could run on this result: see each check's note."
    lead, tail = _ok_next(out, unseen)
    return lead + tail


def _ok_next(out: Report, unseen: str | None) -> tuple[str, str]:
    """An ok report's ``next``, in two parts: its lead (that nothing moved the
    answer, and any column the run does not resolve) and what follows it (the
    columns judged between the points, and what did not run)."""
    between = ""
    if out.get("n_between"):
        n = out["n_between"]
        between = (
            f" {n} column(s) were judged on the values the run reaches between its points, "
            "which the points miss (a zero crossing, or a transient between two points): "
            "their values at the points alone moved past the bound or stayed near zero. "
            "To see those values, rerun with more points and check that."
        )
    trace = out.get("not_resolved") or []
    if trace:
        more = out["n_not_resolved"] - len(trace)
        names = ", ".join(trace) + (f" and {more} more" if more > 0 else "")
        one = out["n_not_resolved"] == 1
        it, its = ("it", "its") if one else ("them", "their")
        # Near zero between the points too where the grid check's run looked;
        # where it did not, only the points are known, and why (issue #1974).
        if unseen is None:
            where = (
                f"{'stays' if one else 'stay'} within {TRACE_ATOLS:g} times {its} atol of "
                "zero, at the run's points and between them"
            )
            todo = f"rerun with an atol well below {it} (result.rerun(atol=...))"
        elif not unseen.startswith("the run at"):
            # A steady state, or a single point: there is nothing between.
            where = (
                f"{'is' if one else 'are'} within {TRACE_ATOLS:g} times {its} atol of zero "
                f"({unseen})"
            )
            todo = f"rerun with an atol well below {it} (result.rerun(atol=...))"
        else:
            where = (
                f"{'is' if one else 'are'} within {TRACE_ATOLS:g} times {its} atol of zero at "
                f"the run's points ({unseen})"
            )
            todo = (
                f"rerun with an atol well below {it} (result.rerun(atol=...)), or, to see "
                f"{its} values between the points, with more points"
            )
        return (
            f"No check moved the answer past its bound, but {names} {where}, which the run "
            f"does not resolve, and {'was' if one else 'were'} judged only against the run's "
            f"largest values: to report {it}, {todo}, and check that.",
            between + _did_not_run(out),
        )
    return PLAIN_NEXT, between + _did_not_run(out)


def _not_reached(timed: list[dict[str, Any]]) -> str:
    """The columns a timed-out check did not reach, as ``next`` names them: the
    difference quotient's, which stops at a column and names the rest
    (issue #2010)."""
    said = []
    for c in timed:
        shown = list(c.get("timed_out") or [])
        if not shown:
            continue
        more = int(c.get("n_timed_out") or len(shown)) - len(shown)
        names = ", ".join(shown) + (f" and {more} more" if more > 0 else "")
        said.append(f"{c['name']} did not reach {names}")
    return f" {'; '.join(said)}." if said else ""


def _did_not_run(out: Report) -> str:
    """The checks that did not run, with their reasons, and whether another
    simulator checked the run: what an ok report's ``next`` adds, since ``ok``
    says only that nothing which ran moved the answer (issue #2009)."""
    gone = [c for c in out["checks"] if c["status"] in ("skip", "unsupported")]
    # A sensitivity check that passed may still have left columns out (a value
    # at 0, a derived parameter; AMICI's initial amounts): those have no
    # checked value, whatever require= asked for.
    partly = [c for c in out["checks"] if c["status"] == "pass" and c.get("not_judged")]
    if not gone and not partly:
        return ""
    parts = [f"{c['name']} did not run" + (f" ({c['note']})" if c["note"] else "") for c in gone]
    for c in partly:
        left = dict(c["not_judged"])
        first, why = next(iter(left.items()))
        more = int(c.get("n_columns_not_judged") or len(left)) - len(left)
        names = ", ".join(left) + (f" and {more} more" if more > 0 else "")
        parts.append(f"{c['name']} did not judge {names} ({first}: {why})")
    said = "; ".join(parts)
    passed = {c["name"] for c in out["checks"] if c["status"] == "pass"}
    indep = [n for n in INDEPENDENT if n in passed]
    if indep:
        return f" {' and '.join(indep)} compared the model with another simulator, and {said}."
    return f" Every check that ran compared bngsim with itself: {said}."


def _required_next(out: Report, names: list[str], *, budget_said: bool = False) -> str:
    """Why each of the required checks *names* did not pass, and what would
    make it run (issue #2009). *budget_said*: the sentence before this one
    already says to pass a larger budget, so a timeout does not say it again."""
    by = {c["name"]: c for c in out["checks"]}
    said = []
    for name in names:
        c = by.get(name) or {}
        status = str(c.get("status") or "not run")
        note = str(c.get("note") or "")
        tail = ""
        if status == "timeout" and c.get("timed_out") is not None:
            # The quotient's note tells what it did reach, which is not the
            # reason it did not pass; the columns it did not are (issue #2010).
            note, tail = "the budget ran out before it finished", _not_reached([c])
        if status == "timeout" and budget_said:
            said.append(f"{name} is timeout ({note})." + tail)
            continue
        if status == "timeout":
            budget_said = True
        if note.startswith("no rerun:"):
            # Nothing about this run would make it run: no rerun of it can be
            # made, which the note says (a model built in Python, a stack, ...).
            what = "it needs a run its record can make again, and this one is not"
        else:
            what = WHAT_TO_DO.get(status) or f"it runs for {WHAT_RUNS_IT[name]}"
        said.append(f"{name} is {status}" + (f" ({note})" if note else "") + f"; {what}." + tail)
    one = len(said) == 1
    return f"{', '.join(names)} {'was' if one else 'were'} required and did not pass. " + " ".join(
        said
    )


def _verdict(
    name: str,
    status: str,
    value: float | None = None,
    note: str = "",
    *,
    worst: str | None = None,
    changed: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assert status in _STATUSES, status
    v: dict[str, Any] = {
        "name": name,
        "status": status,
        "value": _num(value),
        "worst_column": worst,
        "changed": changed or {},
        "note": note,
    }
    if extra:
        v.update(extra)
    return v


def _ensemble(result: Result) -> dict[str, Any]:
    """The replicates check of a stack of replicates (issue #2017): at each
    output time, each observable's (else each species') mean over the rows
    whose value there is finite, ``n`` of them, and the mean's standard error,
    ``sd/sqrt(n)`` with ``sd`` the sample standard deviation (``None`` where
    ``n`` is under 2). Its value is the largest standard error at the last
    time as a share of its mean, of the columns whose mean there is not 0."""
    names = list(result._observable_names)
    block = np.asarray(result._observables, dtype=np.float64)
    if not names:
        names, block = list(result._species_names), np.asarray(result._species, dtype=np.float64)
    n_rows = int(block.shape[0])
    finite = np.isfinite(block)
    count = finite.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        mean = np.where(finite, block, 0.0).sum(axis=0) / count
        dev = np.where(finite, block - mean, 0.0)
        sd = np.sqrt((dev * dev).sum(axis=0) / np.maximum(count - 1, 1))
        se = sd / np.sqrt(count)
    sd = np.where(count >= 2, sd, np.nan)
    se = np.where(count >= 2, se, np.nan)
    cols: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        m, e = _num(mean[-1, j]), _num(se[-1, j])
        rel = None if m is None or e is None or m == 0.0 else _num(e / abs(m))
        cols.append(
            {
                "name": name,
                "mean": [_num(x) for x in mean[:, j]],
                "se": [_num(x) for x in se[:, j]],
                "n": [int(x) for x in count[:, j]],
                "mean_last": m,
                "sd_last": _num(sd[-1, j]),
                "se_last": e,
                "n_last": int(count[-1, j]),
                "relative_se_last": rel,
            }
        )
    ranked = [c for c in cols if c["relative_se_last"] is not None]
    worst = max(ranked, key=lambda c: c["relative_se_last"]) if ranked else None
    note = (
        f"the stack's {n_rows} replicates, rows whose seeds all differ: at each output time "
        "each observable's mean over them and the mean's standard error, sd/sqrt(n) "
        "(None where fewer than 2 are finite); it reports, and judges nothing"
    )
    return _verdict(
        "replicates",
        INFO,
        None if worst is None else worst["relative_se_last"],
        note,
        worst=None if worst is None else worst["name"],
        extra={
            "n_replicates": n_rows,
            "seeds": None,
            "time": [float(t) for t in np.asarray(result._time, dtype=np.float64)],
            "columns": cols,
        },
    )


def _ensemble_next(c: dict[str, Any]) -> str:
    """What to do with a stack of replicates' report: report each mean with
    its standard error and the number of replicates, and how many replicates
    would bring the largest standard error at the last time under
    :data:`RELATIVE_SE_TARGET` of its mean. A standard error from ``n``
    replicates is itself an estimate, good to about ``1/sqrt(2(n - 1))`` of
    itself, which it says too."""
    n = c["n_replicates"]
    cols = c["columns"]
    if not cols:
        return (
            f"The replicates check judges nothing, and the stack's {n} replicates have no "
            "observable or species column to report."
        )
    target = f"{RELATIVE_SE_TARGET:.0%}"
    said = (
        f"The replicates check judges nothing: it gives each observable's mean over the "
        f"stack's {n} replicates, and the mean's standard error, at each output time. Report "
        "a mean with its standard error and the number of replicates, and check it against a "
        "closed form or another simulator, allowing for that standard error."
    )
    rel = c["value"]
    if rel is None:
        if all(col["n_last"] < 2 for col in cols):
            return said + (
                " At the last time no mean has a standard error: that takes two or more "
                "finite replicates."
            )
        with_se = [col for col in cols if col["se_last"] is not None]
        if with_se and all(col["mean_last"] == 0.0 for col in with_se):
            return (
                said + " At the last time every mean is 0, so none has a relative standard error."
            )
        return said + " At the last time no standard error is a finite share of its mean."
    worst = next(col for col in cols if col["name"] == c["worst_column"])
    n_last = worst["n_last"]
    rough = (
        f" A standard error from {n_last} replicates is itself uncertain by about "
        f"{1.0 / math.sqrt(2.0 * (n_last - 1)):.0%} of itself."
    )
    if rel == 0.0:
        return said + (
            f" At the last time the {n_last} replicates agree in every column whose mean is not "
            "0, so each standard error there is 0."
        )
    share = f"{rel:.2%}" if rel < 0.1 else f"{rel:.0%}"
    lead = (
        f" At the last time the largest standard error is {share} of its mean "
        f"({c['worst_column']}, over {n_last} replicates)"
    )
    if rel <= RELATIVE_SE_TARGET:
        return said + lead + f", under {target}." + rough
    need = math.ceil(n_last * (rel / RELATIVE_SE_TARGET) ** 2)
    return (
        said
        + lead
        + (
            f": about {need} replicates would bring it under {target} (a standard error falls as "
            "one over the square root of their number)."
        )
        + rough
    )


class _Context:
    """The run a result records, and what its checks share: the tolerances, the
    columns' atols and the drift."""

    def __init__(self, result: Result, rec: dict[str, Any], deadline: float | None) -> None:
        self.result = result
        self.rec = rec
        self.run = rec["run"]
        self.deadline = deadline
        self.method = self.run.get("method")
        self.stochastic = self.method in _record.STOCHASTIC
        self.steady = bool(self.run.get("steady_state"))
        self.names = list(result._species_names)
        self.x = self._view(result)
        atol = self.run.get("atol") or {}
        self.rtol: float | None = self.run.get("rtol")
        per = atol.get("per_species")
        self.per_species = None if per is None else [float(a) for a in per]
        self.atol: float | None = atol.get("scalar")
        n = len(self.names)
        self.atols = column_atols(result, self.names, self.per_species, self.atol)
        self.drift_abs: NDArray[np.float64] | None = None
        self.spread_abs: NDArray[np.float64] | None = None
        self.moved: NDArray[np.float64] | None = None
        self.relevant: NDArray[np.bool_] = np.ones(n, dtype=bool)
        self.tol_error = ""
        # The tighter and looser runs, kept for the sensitivity checks, which
        # judge their sensitivities (issue #1893).
        self.tight: Result | None = None
        self.tight100: Result | None = None
        # Why the hundredfold run could not be made, where it raised.
        self.tight100_error = ""
        # The grid check's run at GRID_FACTOR times the points, made once: also
        # where a column that moves past the bound on its peak at the run's
        # points is judged on its peak between them (issue #1926).
        self.fine: Result | None = None
        self.fine_exc: BaseException | None = None
        # Whether its values did not line up with the run's points.
        self.fine_mismatch = False
        # Whether a column past the bound needed it when the budget ran out
        # (the tolerance check is then a timeout), and whether the columns
        # near zero at the run's points were looked at between them.
        self.fine_needed = False
        self.between_checked = False
        # Whether the budget ran out before that run, where a column needed it.
        self.fine_out = False
        # The species' local_peaks, where made; which columns were judged on
        # them (those past the bound on their peak at the run's points); how
        # many of those it then passed; and each column's peak as the path
        # checks read it (a column it passed, on the scale it moves on at
        # every point).
        self.local: NDArray[np.float64] | None = None
        self.near: NDArray[np.bool_] | None = None
        self.rescaled: NDArray[np.bool_] | None = None
        self.n_between = 0
        self.scale: NDArray[np.float64] | None = None
        self.shown: NDArray[np.float64] | None = None
        # The same for the sensitivity series (issue #1926).
        self.sens_local: Any = None
        self.sens_between = 0
        self.sens_scale: NDArray[np.float64] | None = None
        self.sens_fine_out = False
        self.loose: Result | None = None
        # The sensitivity checks' columns and their drift, made once; and each
        # series' move to the tenfold and the hundredfold runs (issue #1967).
        self.sens_columns: Any = None
        self.sens_drift: Any = None
        self.sens_moves: Any = None
        # Whether the budget ran out before the hundredfold run the sensitivity
        # check judges by (its verdict is then a timeout).
        self.sens_100_out = False

    def _view(self, result: Result) -> NDArray[np.float64]:
        """What is compared of *result*: its species, or of a run that stopped
        at a steady state, the state it stopped at."""
        x = np.asarray(result._species, dtype=float)
        return x[-1:] if self.steady else x

    # --- running ---------------------------------------------------------

    def _left(self) -> float | None:
        if self.deadline is None:
            return None
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise _Out
        return left

    def _budget_bound(self, changes: dict[str, Any]) -> bool:
        """Set the rerun's timeout to the budget left (or the run's own, where
        that is shorter); whether the budget is the limit it runs to."""
        left = self._left()
        if left is None:
            return False
        own = self.run.get("timeout")
        if own is not None and float(own) < left:
            changes["timeout"] = float(own)
            return False
        changes["timeout"] = left
        return True

    def _refusal(self) -> None:
        """Raise what any rerun of this run raises, whatever the budget: the
        record alone decides it (a model built in Python, a stack, no run),
        so a check that cannot run says why, not that the budget ran out."""
        from bngsim import _rerun

        _rerun._check_refusals(self.result, self.rec)

    def rerun(self, **changes: Any) -> Result:
        self._refusal()
        bound = self._budget_bound(changes)
        try:
            with warnings.catch_warnings():
                # A rerun's steps where t + h == t are the check's to judge, not
                # the caller's to be warned of: on a run that took them, every
                # rerun takes more (issue #1837). They stay on its notices.
                warnings.simplefilter("ignore", RoundoffStepWarning)
                return self.result.rerun(**changes)
        except Exception as e:
            # Past the run's own timeout, a rerun raises as the run would have:
            # the budget did not run out (issue #1967's review).
            if bound and _timed_out(e):
                raise _Out from e
            raise

    def perturbed(self, **changes: Any) -> Result:
        """:func:`bngsim._rerun.perturbed`, within the budget as :meth:`rerun`."""
        from bngsim import _rerun

        self._refusal()
        bound = self._budget_bound(changes)
        try:
            return _rerun.perturbed(self.result, **changes)
        except Exception as e:
            if bound and _timed_out(e):
                raise _Out from e
            raise

    def run_check(self, name: str, replicates: int) -> dict[str, Any]:
        # The budget is not tested here but at each rerun (and before another
        # engine starts): a check that does not apply to the run says so, as
        # it would with time to spare, rather than time out, which would tell
        # a caller who required it to pass a larger budget that cannot make it
        # run (issue #2009).
        fn = getattr(self, f"check_{name}")
        try:
            return fn() if name != "replicates" else fn(replicates)
        except _Out:
            return _verdict(name, "timeout", note="the budget ran out before this check finished")
        except Exception as e:  # noqa: BLE001 - a check that raises is a finding
            if getattr(e, "code", None) in _REFUSED:
                # The run cannot be made again from its record (a network-free
                # run, a stop condition, ...): the check does not apply.
                return _verdict(name, "unsupported", note=f"no rerun: {_first_line(e)}")
            return _verdict(name, "exception", note=f"{type(e).__name__}: {_first_line(e)}")

    # --- the reference ---------------------------------------------------

    def _deterministic(self, name: str) -> dict[str, Any] | None:
        if self.stochastic:
            return _verdict(
                name, "unsupported", note=f"a {self.method} run is stochastic: see replicates"
            )
        if self.method != "ode":
            return _verdict(name, "unsupported", note=f"the run's method is {self.method!r}")
        if self.rtol is None or self.atol is None:
            return _verdict(name, "unsupported", note="the record gives no rtol or atol")
        return None

    def _tighter(self, by: float) -> dict[str, Any]:
        assert self.rtol is not None and self.atol is not None
        if self.per_species is not None:
            atol: Any = [a / by for a in self.per_species]
        else:
            atol = float(self.atol) / by
        return {"rtol": float(self.rtol) / by, "atol": atol}

    def _ensure_drift(self) -> str | None:
        """Each column's move at a tenfold tighter tolerance, made once; the
        reason there is none, or None."""
        if self.drift_abs is None and not self.tol_error:
            try:
                tight = self.rerun(**self._tighter(10.0))
            except _Out:
                raise
            except Exception as e:  # noqa: BLE001 - recorded on every check's note
                if getattr(e, "code", None) in _REFUSED:
                    # No rerun of the run can be made: each check that needed
                    # one is unsupported (run_check), not an exception or a
                    # check with no base (issue #2013).
                    raise
                self.tol_error = f"{type(e).__name__}: {_first_line(e)}"
                return self.tol_error
            self.tight = tight
            d, peak = differences(self._view(tight), self.x)
            self.drift_abs = d
            # Not resolved: within TRACE_ATOLS atol of zero, where the atol,
            # not rtol, holds the column (a loose rtol makes every atol a
            # large share of its species, and those columns are resolved to
            # that share, which the tolerance check judges).
            rtol = float(self.rtol or 0.0)
            self.relevant = resolved(peak, self.atols, rtol)
            self.moved = np.where(self.relevant, moves(d, peak, self.atols), 0.0)
            self.scale = peak
            over = self.relevant & (self.moved > TOLERANCE_MOVE)
            near_zero = ~self.relevant
            if over.any() or near_zero.any():
                # A column whose points all fall on or near its zeros has a
                # peak there about its integration error (issue #1926). Past
                # the bound on it, or within TRACE_ATOLS atol of zero at the
                # points while larger between them (issue #1974), it is judged
                # point by point on the largest value it reaches beside each
                # point too, so a spike between two points excuses only those
                # two. A column near zero between its points as well is the
                # one not resolved.
                local = self.local_between(self._view, self.x.shape)
                if local is not None:
                    self.between_checked = True
                    # Past TRACE_ATOLS atol between the points (which a loose
                    # rtol's share alone does not make it).
                    top = local.max(axis=0)
                    larger = near_zero & (top > TRACE_ATOLS * self.atols)
                    self.relevant = self.relevant | larger
                    judged = over | larger
                    self.local, self.rescaled, self.near = local, judged, larger
                    m = local_moves(
                        self._view(tight), self.x, self.atols, peak, local, near=larger
                    )
                    self.moved = np.where(judged, m, self.moved)
                    passed = judged & (self.moved <= TOLERANCE_MOVE)
                    self.n_between = int(passed.sum())
                    self.scale = np.where(passed, np.maximum(peak, local.min(axis=0)), peak)
                    # A path's value for a column resolved only between its
                    # points reads its largest value there, not its noise at
                    # the points (its allowance stays as the scale sets it).
                    self.shown = np.where(passed & larger, top, 0.0)
                elif self.fine_out:
                    # A column past the bound, or near zero at the points,
                    # whose verdict the run at GRID_FACTOR times the points
                    # decides: the tolerance check is a timeout, not a verdict
                    # a larger budget could change.
                    self.fine_needed = True
        return self.tol_error or None

    def _unjudged(self) -> str:
        """The columns near zero at the run's points that the tolerance check
        could not tell resolved or not, as its timeout note names them."""
        names = [n for n, keep in zip(self.names, self.relevant, strict=True) if not keep]
        if not names:
            return ""
        more = len(names) - MAX_NAMED
        shown = ", ".join(names[:MAX_NAMED]) + (f" and {more} more" if more > 0 else "")
        return f"; not judged, near zero at the run's points: {shown}"

    def between_unseen(self) -> str | None:
        """None where the grid check's run showed the values between the run's
        points; else why it did not, as the report says it."""
        if self.between_checked:
            return None
        if self.steady:
            return "the run is at a steady state"
        if np.asarray(self.result._time).size < 2:
            return "the run has a single point"
        run = f"the run at {GRID_FACTOR}x the points, which shows the values between them,"
        if self.fine_exc is not None:
            return f"{run} raised: {type(self.fine_exc).__name__}: {_first_line(self.fine_exc)}"
        if self.fine_mismatch:
            return f"{run} did not line up with the run's points"
        if self.fine_out:
            return f"{run} was not made: the budget ran out"
        return f"{run} was not made"

    def fine_run(self) -> Result:
        """The grid check's run, at :data:`GRID_FACTOR` times the points (the
        run's own among them), made once; raises as the rerun does, and where
        it raised, raises that again rather than run it twice."""
        if self.fine_exc is not None:
            raise self.fine_exc
        if self.fine is None:
            inner: slice | None = None
            if self.run.get("sample_times") is not None:
                t = np.asarray(self.result._time, dtype=float)
                # Issue #2012: a run given a t_span beside its sample times also
                # integrated before the first of them and after the last. Those
                # stretches are refined like the rest, and cut from the finer
                # run after, which then holds the run's rows and those between.
                t0, t1 = float(self.run["t_start"]), float(self.run["t_end"])
                lead, trail = bool(t0 < t[0]), bool(t1 > t[-1])
                knots = np.concatenate([[t0] if lead else [], t, [t1] if trail else []])
                pieces = [
                    np.linspace(a, b, GRID_FACTOR + 1)[:-1]
                    for a, b in zip(knots[:-1], knots[1:], strict=True)
                ]
                fine = np.concatenate([*pieces, knots[-1:]])
                changes: dict[str, Any] = {"sample_times": [float(v) for v in fine]}
                if lead or trail:
                    first = GRID_FACTOR if lead else 0
                    inner = slice(first, first + (t.size - 1) * GRID_FACTOR + 1)
            else:
                changes = {"n_points": (int(self.run["n_points"]) - 1) * GRID_FACTOR + 1}
            try:
                again = self.rerun(**changes)
            except _Out:
                raise
            except Exception as e:
                self.fine_exc = e
                raise
            if inner is not None:
                from bngsim._simulator import Simulator

                again = Simulator._select_rows(again, inner)
            self.fine = again
        return self.fine

    def local_between(self, view: Any, shape: tuple[int, ...]) -> NDArray[np.float64] | None:
        """:func:`local_peaks` of the array *view* reads of :meth:`fine_run`,
        of the run's *shape*; None where there is none: a run at a steady
        state or with fewer than two points, a fine run that raised (its error
        kept on ``fine_exc``), or the budget out before it (``fine_out``)."""
        if self.steady or np.asarray(self.result._time).size < 2:
            return None
        try:
            fine = self.fine_run()
        except _Out:
            self.fine_out = True
            return None
        except Exception as e:  # noqa: BLE001 - the peak at the run's points stands
            self.fine_exc = e
            return None
        try:
            local = local_peaks(np.asarray(view(fine), dtype=float), shape[0])
        except ValueError:
            local = None
        if local is None or local.shape != tuple(shape):
            self.fine_mismatch = True
            return None
        return local

    def _ensure_spread(self) -> NDArray[np.float64]:
        """The drift a path's allowance reads (:func:`spread`), made once; the
        tighter run's alone where the looser one raises."""
        assert self.drift_abs is not None
        if self.spread_abs is None:
            try:
                loose = self.rerun(**self._tighter(1.0 / SPREAD_FACTOR))
            except _Out:
                raise
            except Exception:  # noqa: BLE001 - the tighter run's drift stands
                self.spread_abs = self.drift_abs
            else:
                self.loose = loose
                d, peak = differences(self._view(loose), self.x)
                if self.scale is not None and self.scale.shape == peak.shape:
                    peak = np.maximum(peak, self.scale)
                self.spread_abs = spread(self.drift_abs, d, peak)
        return self.spread_abs

    def _worst(self, score: NDArray[np.float64]) -> str | None:
        if not score.size or not (score > 0).any():
            return None
        j = int(np.argmax(np.where(np.isnan(score), np.inf, score)))
        return self.names[j] if j < len(self.names) else None

    def compare(self, name: str, again: Result, changed: dict[str, Any]) -> dict[str, Any]:
        return self.compare_x(name, self._view(again), changed)

    def compare_x(
        self, name: str, x: NDArray[np.float64], changed: dict[str, Any]
    ) -> dict[str, Any]:
        err = self._ensure_drift()
        if err:
            return _verdict(
                name,
                "no_base",
                note=f"the run at a tenfold tighter tolerance raised ({err})",
                changed=changed,
            )
        assert self.drift_abs is not None and self.moved is not None and self.rtol is not None
        converged = self.relevant & (self.moved <= TOLERANCE_MOVE)
        if not converged.any():
            return _verdict(
                name,
                "no_base",
                note=f"no column is converged at the run's tolerance (each moves past "
                f"{TOLERANCE_MOVE:g} of its peak at a tenfold tighter one): no path is judged",
                changed=changed,
            )
        # Every column: a converged one on its own allowance, any other (not
        # resolved, or not converged at the run's tolerance) on the run's
        # whole scale too, so that a path on which it blows up still fails.
        judged = np.ones(converged.shape, dtype=bool)
        d, peak = differences(x, self.x)
        if self.scale is not None and self.scale.shape == peak.shape:
            # A column judged on the values beside each point (issue #1926)
            # is held to the allowance of the scale it moves on there.
            peak = np.maximum(peak, self.scale)
        ratio, rel = path_margins(
            d, peak, self.atols, float(self.rtol), self._ensure_spread(), judged, own=converged
        )
        if self.shown is not None and self.shown.shape == d.shape:
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(self.shown > 0, d / np.where(self.shown > 0, self.shown, 1.0), rel)
        worst = self._worst(ratio)
        margin = float(ratio.max()) if ratio.size else 0.0
        value = float(rel.max()) if rel.size else 0.0
        status = "pass" if margin <= 1.0 else "diff"
        n_out = int((self.relevant & ~converged).sum())
        note = (
            f"{value:.2e} of a column's peak at most; the largest difference is "
            f"{margin:.2g} of its allowance"
        )
        if n_out:
            note += (
                f"; {n_out} column(s) not converged at the run's tolerance, judged on the "
                f"run's whole scale"
            )
        n_trace = int((~self.relevant).sum())
        if n_trace:
            note += (
                f"; {n_trace} column(s) within {TRACE_ATOLS:g} atol of zero, judged on the "
                f"run's whole scale"
            )
        return _verdict(
            name,
            status,
            value,
            note,
            worst=worst,
            changed=changed,
            extra={
                "margin": _num(margin),
                "n_not_judged": n_out,
                "n_trace": int((~self.relevant).sum()),
            },
        )

    # --- the checks ------------------------------------------------------

    def check_tolerance(self) -> dict[str, Any]:
        skip = self._deterministic("tolerance")
        if skip:
            return skip
        changed = self._tighter(10.0)
        err = self._ensure_drift()
        if err:
            return _verdict(
                "tolerance",
                "exception",
                note=f"the run at a tenfold tighter tolerance raised: {err}",
                changed=changed,
            )
        assert self.moved is not None
        if self.fine_needed:
            return _verdict(
                "tolerance",
                "timeout",
                note=f"the budget ran out before the run at {GRID_FACTOR}x the points, which "
                "judges a column past the bound, or near zero, at the run's points on the values "
                "beside each of them" + self._unjudged(),
                changed=changed,
            )
        moved = float(self.moved.max()) if self.moved.size else 0.0
        extra: dict[str, Any] = {
            "bound": TOLERANCE_MOVE,
            "value_100": None,
            "n_trace": int((~self.relevant).sum()),
        }
        # A hundredfold tighter too, where the budget allows: whether the
        # answer keeps moving, or has stopped.
        try:
            tighter = self.rerun(**self._tighter(100.0))
            self.tight100 = tighter
            d, peak = differences(self._view(tighter), self.x)
            m100 = np.where(self.relevant, moves(d, peak, self.atols), 0.0)
            if self.local is not None and self.rescaled is not None:
                m100 = np.where(
                    self.rescaled,
                    local_moves(
                        self._view(tighter), self.x, self.atols, peak, self.local, near=self.near
                    ),
                    m100,
                )
            extra["value_100"] = _num(m100.max()) if m100.size else 0.0
        except _Out:
            pass
        except Exception as e:  # noqa: BLE001 - the tenfold run decides; this one adds
            self.tight100_error = f"{type(e).__name__}: {_first_line(e)}"
        status = "pass" if moved <= TOLERANCE_MOVE else "diff"
        note = (
            f"the answer moves by {moved:.2e} of a column's peak at rtol/10 and atol/10 "
            f"(bound {TOLERANCE_MOVE:g})"
        )
        if extra["value_100"] is not None:
            note += f", by {extra['value_100']:.2e} at rtol/100"
        if extra["n_trace"]:
            note += (
                f"; {extra['n_trace']} column(s) within {TRACE_ATOLS:g} atol of zero not judged"
            )
        extra["n_between"] = self.n_between
        if self.n_between:
            note += (
                f"; {self.n_between} column(s) past the bound or near zero at the run's points, "
                f"within it on the values beside each point ({GRID_FACTOR}x the points)"
            )
        past = bool((self.moved > TOLERANCE_MOVE).any() or extra["n_trace"])
        if self.local is None and past and (self.fine_exc is not None or self.fine_mismatch):
            why = (
                f"raised ({type(self.fine_exc).__name__}: {_first_line(self.fine_exc)})"
                if self.fine_exc is not None
                else "did not line up with the run's points"
            )
            note += (
                f"; the run at {GRID_FACTOR}x the points {why}, so a column past the bound, or "
                "near zero, is judged on its peak at the run's points alone"
            )
        worst = self._worst(self.moved)
        return _verdict(
            "tolerance", status, moved, note, worst=worst, changed=changed, extra=extra
        )

    def check_grid(self) -> dict[str, Any]:
        skip = self._deterministic("grid")
        if skip:
            return skip
        if self.steady:
            return _verdict("grid", "unsupported", note="the run stopped at a steady state")
        t = np.asarray(self.result._time, dtype=float)
        if t.size < 2:
            return _verdict("grid", "unsupported", note="the run has fewer than two time points")
        if self.run.get("sample_times") is not None:
            changed: dict[str, Any] = {"sample_times": f"{GRID_FACTOR}x the points"}
        else:
            changed = {"n_points": (int(self.run["n_points"]) - 1) * GRID_FACTOR + 1}
        again = self.fine_run()
        x = np.asarray(again._species, dtype=float)[::GRID_FACTOR]
        return self.compare_x("grid", x, changed)

    def check_jacobian(self) -> dict[str, Any]:
        skip = self._deterministic("jacobian")
        if skip:
            return skip
        backend = self.rec.get("backend") or {}
        if backend.get("jacobian") in ("fd", "difference_quotient") or backend.get(
            "jacobian_retried"
        ):
            return _verdict(
                "jacobian", "skip", note="the run already used a difference-quotient Jacobian"
            )
        changed = {"jacobian": "fd"}
        return self.compare("jacobian", self.rerun(jacobian="fd"), changed)

    def check_linear_solver(self) -> dict[str, Any]:
        skip = self._deterministic("linear_solver")
        if skip:
            return skip
        used = (self.rec.get("backend") or {}).get("linear_solver")
        if used is None:
            return _verdict(
                "linear_solver", "unsupported", note="the record does not say which solver ran"
            )
        other = "dense" if used == "klu" else "klu"
        changed = {"linear_solver": other}
        from bngsim._simulator import _HAS_KLU

        if other == "klu" and (
            not _HAS_KLU or (self.rec.get("backend") or {}).get("jacobian") == "jax"
        ):
            # What KLU cannot run, the build and the record say without a run:
            # the same skip whatever budget is left (issue #2009).
            return _verdict(
                "linear_solver",
                "skip",
                note=f"KLU cannot run here, so there is no other solver to compare: "
                f"{_no_klu(self.result, self.rec)}",
                changed=changed,
            )
        from bngsim._exceptions import SparseJacobianUnavailableError

        try:
            with warnings.catch_warnings():
                # A solver that did not run is this check's skip, said once.
                warnings.filterwarnings(
                    "ignore",
                    message=r"This rerun ran other code than the run it repeats: "
                    r"linear_solver '\w+' for 'klu' asked;",
                )
                again = self.rerun(linear_solver=other)
        except SparseJacobianUnavailableError as e:
            return _verdict(
                "linear_solver",
                "skip",
                note="KLU cannot run this model: it gives no sparse Jacobian to factorize "
                f"({type(e).__name__})",
                changed=changed,
            )
        ran = (again.record.get("backend") or {}).get("linear_solver")
        if (ran == "klu") != (other == "klu"):
            return _verdict(
                "linear_solver",
                "skip",
                note=f"linear_solver={other!r} ran {ran!r}: {_no_klu(self.result, self.rec)}",
                changed=changed,
            )
        return self.compare("linear_solver", again, changed)

    def check_backend(self) -> dict[str, Any]:
        skip = self._deterministic("backend")
        if skip:
            return skip
        rhs = (self.rec.get("backend") or {}).get("rhs")
        from bngsim import _check_sensitivity

        if rhs != "interpreted" and _check_sensitivity.present(self.result):
            # A rerun repeats the run's sensitivities, which only compiled
            # code computes: codegen=False is refused, not a finding.
            return _verdict(
                "backend",
                "skip",
                note="a sensitivity run has only the compiled path: forward sensitivities "
                "need compiled code",
            )
        if rhs == "interpreted":
            from bngsim._exceptions import CodegenToolchainError

            changed: dict[str, Any] = {"codegen": True}
            try:
                again = self.rerun(codegen=True)
            except CodegenToolchainError as e:
                return _verdict("backend", "skip", note=f"no compiled path here: {_first_line(e)}")
            used = (again.record.get("backend") or {}).get("rhs")
            if used == "interpreted":
                return _verdict(
                    "backend",
                    "skip",
                    note="codegen=True ran interpreted: no compiled path to compare",
                )
        else:
            changed = {"codegen": False}
            again = self.rerun(codegen=False)
        return self.compare("backend", again, changed)

    def check_second_engine(self) -> dict[str, Any]:
        skip = self._deterministic("second_engine")
        if skip:
            return skip
        return _second_engine(self)

    def check_sensitivity(self) -> dict[str, Any]:
        from bngsim import _check_sensitivity

        return _check_sensitivity.check_sensitivity(self)

    def check_sensitivity_fd(self) -> dict[str, Any]:
        from bngsim import _check_sensitivity

        return _check_sensitivity.check_sensitivity_fd(self)

    def check_sensitivity_second_engine(self) -> dict[str, Any]:
        from bngsim import _check_amici

        return _check_amici.check(self)

    def _last_asked(self, result: Result) -> int:
        """The row of *result*, this run or a rerun of it, at the last time the
        run was asked for. It is the last row, except where the sample times end
        before the span: a run given ``output_step_interval`` goes on writing
        rows at its firings after them, at times that differ from seed to seed
        (issue #2352). One a cap or a ``stop_if`` ended is read where it
        ended."""
        times = self.run.get("sample_times")
        if self.run.get("output_step_interval") is None or not times or result._ended_by:
            return -1
        at = np.flatnonzero(np.asarray(result._time, dtype=float) == float(times[-1]))
        return int(at[-1]) if at.size else -1

    def check_replicates(self, n: int) -> dict[str, Any]:
        if not self.stochastic:
            return _verdict("replicates", "unsupported", note="the run is deterministic")
        seed = self.run.get("seed")
        if seed is None:
            return _verdict("replicates", "unsupported", note="the record gives no seed")
        obs = np.asarray(self.result._observables, dtype=float)
        names = list(self.result._observable_names)
        if not names:
            obs, names = self.x, self.names
        last = np.empty((n, len(names)))
        seeds = [(int(seed) + 1 + i) % (2**31 - 1) for i in range(n)]
        for i, s in enumerate(seeds):
            again = self.rerun(seed=s)
            block = again._observables if self.result._observable_names else again._species
            last[i] = np.asarray(block, dtype=float)[self._last_asked(again)]
        mean = last.mean(axis=0)
        sd = last.std(axis=0, ddof=1)
        se = sd / math.sqrt(n)
        mine = obs[self._last_asked(self.result)]
        # The run is one draw, as each rerun is: its distance from the reruns'
        # mean is spread by one draw's variance and the mean's, sd²·(1 + 1/n),
        # and not by the mean's alone. Over the standard error, a correct
        # run's root-mean-square distance is about sqrt(n + 1) of them.
        spread = sd * math.sqrt(1.0 + 1.0 / n)
        z = np.where(spread > 0, (mine - mean) / np.where(spread > 0, spread, 1.0), np.nan)
        cols = [
            {
                "name": names[j],
                "run_last": _num(mine[j]),
                "mean_last": _num(mean[j]),
                "sd_last": _num(sd[j]),
                "se_last": _num(se[j]),
                "z": _num(z[j]),
            }
            for j in range(len(names))
        ]
        absz = np.where(np.isfinite(z), np.abs(z), -1.0)
        worst = int(np.argmax(absz)) if len(names) and (absz >= 0).any() else None
        # A capped run and its reruns each end at their own last firing (issue
        # #2352): their last rows are after the same number of firings, not at
        # one time.
        # One a stop_if ends, and its reruns, each end where the condition
        # first holds for them.
        at_last = {
            "max_sim_steps": "at the last row, after the run's max_sim_steps firings, each",
            "stop_if": "at the last row, where each run's stop_if first held or it ended, each",
        }.get(self.result._ended_by or "", "at the last time each")
        note = (
            f"{n} reruns at seeds {seeds[0]}, ..., {seeds[-1]}: {at_last} "
            "observable's mean over them, their standard deviation and the mean's standard "
            "error, and how far this run is from the mean in standard deviations of one "
            f"draw, sd*sqrt(1 + 1/{n}) (None where they all agree); it reports, and judges "
            "nothing"
        )
        return _verdict(
            "replicates",
            INFO,
            None if worst is None else float(absz[worst]),
            note,
            worst=None if worst is None else names[worst],
            changed={"seed": f"{n} others"},
            extra={"n_replicates": n, "seeds": seeds, "columns": cols},
        )


#: The codes of a rerun's refusal: the record cannot promise the same run.
_REFUSED = ("rerun.unsupported", "rerun.not_recorded")

#: A model file whose bytes are not the ones its run's model was loaded from.
FILE_CHANGED = "the model file changed after the run's model was loaded from it"


class FileRun:
    """How another engine makes a run again from its model file (issue
    #2014): the run's parameters that are not the file's, by the file's ids,
    which the engine sets through its own API; the species whose start the
    caller set with ``set_concentration`` to other than the file's, with the
    concentration each was given, which the engine sets in its start as the
    quantity it holds the species as; and the run's output times where it was
    given ``sample_times``. :func:`file_run` makes one."""

    def __init__(
        self,
        parameters: dict[str, float],
        times: list[float] | None,
        starts: dict[str, float] | None = None,
    ) -> None:
        self.parameters = parameters
        self.times = times
        self.starts = dict(starts or {})

    def applied(self) -> dict[str, Any]:
        """The verdict's ``applied``: what the engine was given beyond the file."""
        return {
            "parameters": dict(self.parameters),
            "concentrations": dict(self.starts),
            "sample_times": self.times,
        }

    def stamp(self, v: dict[str, Any], engine: str) -> dict[str, Any]:
        """*v* with ``applied`` and its note's clause where the engine's run
        was judged (``pass`` or ``diff``); a verdict it gave none (a skip, an
        engine that could not run) says nothing of values it never ran at."""
        if v.get("status") in ("pass", "diff"):
            v["applied"] = self.applied()
            v["note"] += self.said(engine)
        return v

    def said(self, engine: str) -> str:
        """The note's clause on what *engine* was given, or ``""``."""
        parts = [f"{p} = {v:g}" for p, v in self.parameters.items()]
        parts += [f"start {s} = {v:g}" for s, v in self.starts.items()]
        if self.times is not None:
            parts.append(f"its {len(self.times)} sample times")
        if not parts:
            return ""
        return f"; {engine} was given the run's " + ", ".join(parts)


def _not_a_file(engine: str, fmt: Any) -> str:
    """Why *engine*, which reads SBML and Antimony, cannot read a model of
    format *fmt*."""
    if fmt == "builder":
        return (
            f"the model was built in Python with ModelBuilder, so there is no file for "
            f"{engine} to read"
        )
    return f"{engine} reads SBML and Antimony; this model is {fmt!r}"


def _not_settable(
    model: Any, pid: str, local_names: dict[tuple[str, str], str] | None = None
) -> str | None:
    """Why the parameter *pid* of a run cannot be set by its id in another
    engine reading the libSBML *model*, or None where it can: a global
    parameter of the file that no rule and no initial assignment sets.
    *local_names* is the model's ``sbml_local_param_names``, for a caller that
    asks about many parameters of one model."""
    from bngsim._check_amici import LOCAL_PREFIX
    from bngsim._sbml_loader import sbml_local_param_names

    # A plain id is the global's where the file has one (bngsim names a local
    # parameter of the same id _lp_<reaction>_<id>, or that with a suffix where
    # the file has an id spelled so: the name its load made is a local's).
    if local_names is None:
        local_names = sbml_local_param_names(model)
    plain = model.getParameter(pid) is not None or model.getCompartment(pid) is not None
    for r in model.getListOfReactions():
        if not r.isSetKineticLaw():
            continue
        law = r.getKineticLaw()
        for q in list(law.getListOfLocalParameters()) + list(law.getListOfParameters()):
            made = local_names.get(
                (r.getId(), q.getId()), f"{LOCAL_PREFIX}{r.getId()}_{q.getId()}"
            )
            ids = [made] + ([] if plain else [q.getId()])
            if pid in ids:
                return f"it is reaction {r.getId()}'s local parameter {q.getId()}"
    if model.getCompartment(pid) is not None:
        return "it is a compartment's size"
    if model.getParameter(pid) is None:
        return "the file has no global parameter of that id"
    if model.getInitialAssignmentBySymbol(pid) is not None:
        return "the file sets it by an initial assignment"
    if model.getRuleByVariable(pid) is not None:
        return "the file sets it by a rule"
    return None


def _not_settable_species(model: Any, sid: str) -> str | None:
    """Why the species *sid*, whose start a run set with ``set_concentration``,
    cannot be given that start by its id in another engine reading the
    libSBML *model*, or None where it can (issue #2014): a species of the file
    that it does not declare constant and that no rule sets, in a compartment
    whose size the file gives as a constant, set by no rule, initial
    assignment or event, so that the concentration bngsim holds is the one
    the engine reads at the start, whether the file holds the species as an
    amount or a concentration."""
    species = model.getSpecies(sid)
    if species is None:
        return "the file has no species of that id"
    if species.getConstant():
        return "the file declares it constant"
    if model.getRuleByVariable(sid) is not None:
        return "the file sets it by a rule"
    cid = species.getCompartment()
    comp = model.getCompartment(cid)
    sized = comp is not None and comp.isSetSize() and comp.getConstant()
    if sized:
        size = float(comp.getSize())
        sized = math.isfinite(size) and size > 0.0
    moved = (
        model.getRuleByVariable(cid) is not None
        or model.getInitialAssignmentBySymbol(cid) is not None
        or any(
            ea.getVariable() == cid
            for ev in model.getListOfEvents()
            for ea in ev.getListOfEventAssignments()
        )
    )
    if not sized or moved:
        return (
            f"its compartment {cid}'s size is not a constant of the file (declared constant, "
            "given, and set by no rule, initial assignment or event)"
        )
    return None


def file_run(ctx: _Context, name: str, engine: str) -> FileRun | dict[str, Any]:
    """How another *engine* makes the run again from the model file alone, or
    the check *name*'s skip verdict where it cannot. It can where the run
    started from the model's initial state, of a model unchanged since its
    load, from a file whose bytes are still the ones it was loaded from (the
    record's sha256), over a time span (``t_span`` or ``sample_times``, not a
    steady state), with no derived parameter pinned, and where each of the
    run's parameters is the file's or one the engine is given: a global
    parameter of the file that no rule and no initial assignment sets (issue
    #2014). A parameter that follows one of those through an expression
    follows it in both engines, and the run must have started from the
    initial state the file gives at the run's parameters, but for the species
    the caller set with ``set_concentration`` (the record's
    ``concentrations_set``), each of which the engine is given where it can
    be (:func:`_not_settable_species`). A start written any other way (the
    end of another run, ``set_state``, a restored named snapshot) is a skip:
    the engine is given only what the file and the caller gave, never a state
    bngsim computed. Shared by
    :func:`_second_engine` and the AMICI check (:mod:`bngsim._check_amici`),
    whose runs read the file and nothing the session did to the model."""
    import hashlib

    model = ctx.rec.get("model") or {}
    # The species the caller set in the start (issue #2014); a record that
    # holds none, of a start from the initial state, has none set.
    set_by_caller = ctx.run.get("concentrations_set")
    if set_by_caller is None and ctx.run.get("started_from") != "initial":
        how = (
            "it continued another run, or set_state or a restored snapshot wrote its start"
            if "concentrations_set" in ctx.run
            else "its record, from an earlier bngsim, does not say how its start was set"
        )
        return _verdict(
            name,
            "skip",
            note="the run did not start from the model's initial state with only "
            f"set_concentration's changes ({how}): {engine} is given the run's parameters, the "
            "species set by set_concentration and its sample times, not a state bngsim computed",
        )
    set_by_caller = dict(set_by_caller or {})
    carried = (ctx.run.get("start_carry") or {}).get("events")
    if set_by_caller and carried is not None:
        return _verdict(
            name,
            "skip",
            note="the run's start, with species set by set_concentration, carries the events' "
            f"state an earlier run left, which {engine} cannot be given",
        )
    if model.get("edits"):
        return _verdict(name, "skip", note="the model was changed after its load")
    if ctx.run.get("steady_state"):
        return _verdict(name, "skip", note=f"a steady-state run is not made again in {engine}")
    pinned = ctx.run.get("parameters_pinned")
    if pinned:
        return _verdict(
            name,
            "skip",
            note=f"a derived parameter was pinned by set_param ({', '.join(pinned)}), which the "
            f"file sets by a rule or an initial assignment that {engine} would follow",
        )
    path = model.get("path")
    if not path:
        return _verdict(
            name, "skip", note="the record names no model file (a model loaded from text)"
        )
    sha256 = model.get("sha256")
    if sha256:
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            return _verdict(
                name, "skip", note=f"the model file could not be read again: {_first_line(e)}"
            )
        if hashlib.sha256(data).hexdigest() != sha256:
            return _verdict(name, "skip", note=FILE_CHANGED)
    # What the record and the file's bytes say is said above, whatever the
    # budget; loading the model again is work, which a spent budget stops.
    ctx._left()
    import bngsim
    from bngsim._exceptions import ConversionWarning

    # In the conventions the run's load followed, whatever BNGSIM_SBML_TEST_SUITE
    # says now, as a rerun loads (issue #2196): avogadro read the other way
    # gives another start, and the check skipped saying the run had not started
    # from the file's.
    fmt = model.get("format")
    suite = bool(model.get("sbml_test_suite"))
    try:
        with warnings.catch_warnings():
            # The run's own load warned of what the file's reading leaves out.
            warnings.simplefilter("ignore", ConversionWarning)
            if fmt == "sbml":
                fresh = bngsim.Model.from_sbml(path, sbml_test_suite=suite)
            elif fmt == "antimony":
                fresh = bngsim.Model.from_antimony(path, sbml_test_suite=suite)
            else:
                fresh = bngsim.Model.load(path)
    except Exception as e:  # noqa: BLE001
        return _verdict(
            name, "skip", note=f"the model file could not be read again: {_first_line(e)}"
        )
    held = ctx.run.get("parameters") or {}

    def differs(p: str) -> tuple[float, float] | None:
        if p not in held or held[p] is None:
            return None
        a, b = float(held[p]), float(fresh.get_param(p))
        return None if a == b or (math.isnan(a) and math.isnan(b)) else (a, b)

    primary = set(fresh.primary_param_names)
    moved = {p: ab for p in fresh.param_names if p in primary for ab in [differs(p)] if ab}
    given: dict[str, float] = {}
    doc: Any = None

    def file_doc() -> Any:
        """The file's libSBML model, read once; a str where it cannot be."""
        nonlocal doc
        if doc is None:
            from bngsim._check_amici import _sbml_text

            sbml, why = _sbml_text(str(path), str(model.get("format")), sha256)
            if sbml is None:
                doc = why
            else:
                import libsbml

                doc = libsbml.readSBMLFromString(sbml).getModel()
        return doc

    if moved:
        if isinstance(file_doc(), str):
            return _verdict(name, "skip", note=doc)
        from bngsim._sbml_loader import sbml_local_param_names

        local_names = sbml_local_param_names(doc)  # once, not per parameter
        for p, (a, b) in moved.items():
            why_not = _not_settable(doc, p, local_names)
            if why_not:
                return _verdict(
                    name,
                    "skip",
                    note=f"the run's parameter {p} = {a:g} is not the file's {b:g}, and "
                    f"{why_not}, so {engine} is not given it",
                )
            fresh.set_param(p, a)
            given[p] = a
    for p in fresh.param_names:
        ab = differs(p)
        if ab:
            return _verdict(
                name,
                "skip",
                note=f"the run's parameter {p} = {ab[0]:g} is not the {ab[1]:g} the file gives it "
                "at the run's parameters",
            )
    start = ctx.run.get("start_state")
    own = np.asarray(fresh.get_state(), dtype=float)
    if start is None or len(start) != own.size:
        return _verdict(
            name,
            "skip",
            note="the run did not start from the file's initial state at its parameters",
        )
    start = np.asarray(start, dtype=float)
    index = {s: i for i, s in enumerate(fresh.species_names)}
    free = np.ones(own.shape, dtype=bool)
    starts: dict[str, float] = {}
    for s, v in set_by_caller.items():
        i = index.get(s)
        if i is None:
            return _verdict(
                name,
                "skip",
                note=f"the run's start sets {s}, which the file's model has no species of",
            )
        value = float(v)
        x = float(start[i])
        if not (x == value or (math.isnan(x) and math.isnan(value))):
            return _verdict(
                name,
                "skip",
                note=f"the run's start holds {s} = {x:g}, not the {value:g} set_concentration "
                "gave it",
            )
        free[i] = False
        # Each is a start of the caller's own, whose initial condition no
        # longer reaches it, given even where the file's start at the run's
        # parameters is the same number: its derivative is 0 in bngsim, and
        # the engine's must be too (issue #2120). A species set to the value
        # its condition gave follows the condition, and is not in the record.
        starts[s] = value
    if not np.allclose(start[free], own[free], rtol=1e-12, atol=0.0, equal_nan=True):
        return _verdict(
            name,
            "skip",
            note="the run did not start from the file's initial state at its parameters"
            + (", but for the species set_concentration set" if set_by_caller else ""),
        )
    if starts:
        if isinstance(file_doc(), str):
            return _verdict(name, "skip", note=doc)
        for s, v in starts.items():
            why_not = _not_settable_species(doc, s)
            if why_not:
                return _verdict(
                    name,
                    "skip",
                    note=f"the run's start sets {s} = {v:g} (set_concentration), and "
                    f"{why_not}, so {engine} is not given it",
                )
        if doc.getNumEvents():
            # An engine reads each trigger's value at the start from the file's
            # start when it loads the file (libRoadRunner fires a t0 event
            # then), before a start of the run's own is set.
            s, v = next(iter(starts.items()))
            return _verdict(
                name,
                "skip",
                note=f"the run's start sets {s} = {v:g} (set_concentration), and the file has "
                f"events, whose triggers {engine} reads at the file's start, not the run's",
            )
    times = None
    if ctx.run.get("sample_times") is not None:
        times = [float(t) for t in np.asarray(ctx.result._time, dtype=float)]
    return FileRun(given, times, starts)


def _second_engine(ctx: _Context) -> dict[str, Any]:
    """The run made again in libRoadRunner, from the model file, where it can be
    made the same (:func:`file_run`): an SBML or Antimony model, unchanged
    since its load, run from its initial state, with the run's parameters
    where they are not the file's, the species the caller set in its start
    and its sample times."""
    name = "second_engine"
    model = ctx.rec.get("model") or {}
    fmt = model.get("format")
    if fmt not in ("sbml", "antimony"):
        return _verdict(name, "unsupported", note=_not_a_file("libRoadRunner", fmt))
    try:
        import roadrunner
    except ImportError:
        return _verdict(
            name,
            "skip",
            note="libRoadRunner is not installed (pip install 'bngsim[roadrunner]'): the model as "
            "bngsim read it was not checked against an independent reader",
        )
    run = file_run(ctx, name, "libRoadRunner")
    if not isinstance(run, FileRun):
        return run
    return run.stamp(_rr_compare(ctx, roadrunner, run), "libRoadRunner")


def _rr_compare(ctx: _Context, roadrunner: Any, run: FileRun) -> dict[str, Any]:
    name = "second_engine"
    model = ctx.rec.get("model") or {}
    path = model.get("path")
    # libRoadRunner's run is not bounded by the budget: it does not start once
    # the budget is spent (the AMICI check does the same before its build).
    ctx._left()
    try:
        if model.get("format") == "antimony":
            from bngsim._sbml_loader import antimony_file_sbml

            sbml = antimony_file_sbml(str(path), warn=False)
            rr = roadrunner.RoadRunner(sbml)
        else:
            rr = roadrunner.RoadRunner(path)
        ids = list(rr.model.getFloatingSpeciesIds()) + list(rr.model.getBoundarySpeciesIds())
        missing = [s for s in ctx.names if s not in ids]
        if missing:
            return _verdict(name, "skip", note=f"libRoadRunner has no species {missing[0]!r}")
        if run.parameters:
            # A parameter's initial value, set and then reset to, so that what
            # the file computes from it at the start (an initial assignment of
            # a species or a parameter) is computed from the run's value, as
            # set_param has bngsim do; setting its current value alone leaves
            # a parameter's initial assignment as the file's value made it.
            for p, value in run.parameters.items():
                rr.setValue(f"init({p})", float(value))
            rr.reset()
        # Each species the caller set: its value now, after what the file
        # computes at the start, so that nothing the file derives from the
        # species' own start (an initial assignment of another) follows it,
        # as set_concentration leaves those in bngsim. The value is a
        # concentration, which libRoadRunner's [S] is for every species: for
        # one the file holds in amounts it sets the amount to that times
        # libRoadRunner's own size of the compartment (issue #2014).
        for s, value in run.starts.items():
            rr.setValue(f"[{s}]", float(value))
        assert ctx.rtol is not None and ctx.atol is not None
        rr.integrator.relative_tolerance = float(ctx.rtol)
        rr.integrator.absolute_tolerance = (
            float(ctx.atols.min()) if ctx.atols.size else float(ctx.atol)
        )
        sel = ["time"] + [f"[{s}]" for s in ctx.names]
        t_start = float(ctx.run["t_start"])
        if run.times is None:
            out = rr.simulate(t_start, float(ctx.run["t_end"]), int(ctx.run["n_points"]), sel)
            x = np.asarray(out, dtype=float)[:, 1:]
        else:
            # libRoadRunner starts at the first time it is given, so a run
            # whose first sample is past its start is given the start too.
            lead = not run.times or run.times[0] > t_start
            times = [t_start, *run.times] if lead else list(run.times)
            out = rr.simulate(times=times, selections=sel)
            x = np.asarray(out, dtype=float)[1 if lead else 0 :, 1:]
    except Exception as e:  # noqa: BLE001 - the other engine's failure is not bngsim's
        return _verdict(
            name,
            "skip",
            note=f"libRoadRunner could not run it: {type(e).__name__}: {_first_line(e)}",
        )
    return ctx.compare_x(name, x, {"engine": f"libRoadRunner {roadrunner.__version__}"})


def _no_klu(result: Result, rec: dict[str, Any]) -> str:
    """Why a run asked onto KLU ran dense."""
    from bngsim._simulator import _HAS_KLU

    if not _HAS_KLU:
        return "this bngsim was built without KLU"
    if (rec.get("backend") or {}).get("jacobian") == "jax":
        return "a JAX Jacobian runs dense only"
    return "KLU needs the model's sparse Jacobian pattern, which this model does not give it"


def _timed_out(e: BaseException) -> bool:
    from bngsim._exceptions import BngsimError

    code = getattr(e, "code", "") if isinstance(e, BngsimError) else ""
    return "timeout" in str(code) or "timed out" in str(e).lower()


def _first_line(e: BaseException) -> str:
    return str(e).splitlines()[0][:300] if str(e) else ""


def _g(x: Any) -> str:
    return "?" if x is None else f"{x:.3g}"


def text(r: dict[str, Any]) -> str:
    """The plain-text form of a report: a verdict line, one line per check,
    and what to do next."""
    lines = []
    verdict = "OK" if r.get("ok") else "NOT OK"
    head = f"{verdict}: {r.get('n_pass', 0)} passed, {r.get('n_diff', 0)} moved the answer"
    if r.get("n_info"):
        head += f", {r['n_info']} judged nothing"
    if r.get("required_not_passed"):
        head += f", {len(r['required_not_passed'])} required check(s) did not pass"
    if r.get("n_not_resolved"):
        head += f", {r['n_not_resolved']} species not resolved"
    if r.get("n_between"):
        head += f", {r['n_between']} judged between the run's points"
    if r.get("method") and r.get("n_runs") is not None:
        head += f" ({r['method']}, a stack of {r['n_runs']} replicates)"
    elif r.get("method"):
        head += f" ({r['method']} run"
        if r.get("rtol") is not None:
            head += f", rtol {_g(r['rtol'])}"
        head += ")"
    lines.append(head)
    for c in r.get("checks", []):
        line = f"  {c['name']}: {c['status']}"
        if c.get("note"):
            line += f": {c['note']}"
        if c.get("worst_column"):
            line += f"; most in {c['worst_column']}"
        lines.append(line)
    if r.get("next"):
        lines.append(f"next: {r['next']}")
    return "\n".join(lines)
