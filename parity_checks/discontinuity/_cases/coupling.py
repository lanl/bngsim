"""Clock couplings of both signs and every strength (issue #1915, phase 0 of
#1781), up to #1779's regime.

A pulse or step on #1776's residual ``u = a*time() - b*Tobs``, the clock ``Tobs``
counting at ``k_clock``. u runs at ``r = a - b*k_clock``, and the share of that
rate the clock carries is ``phi = -b*k_clock/r``: 1 for a condition on the clock
alone (``pulse_clock``), 0 for one on ``time()`` alone (``pulse_time``), negative
where the clock pulls u back against time (#1776's own model is phi = -2, at
r = 1), and past 1 where time pulls it back against the clock. Every row holds
r at 1, so the crossing sits at t = 25 whatever the coupling, and moves only
the share: ``b = -phi/k_clock``, ``a = 1 - phi``.

#1776's fix covers a clock that carries its crossing against the state down to
b = 0.094 in ``3*time() - b*Tobs`` (#1779), a share of about 0.067. The rows run
from phi = -1 through that edge to -0.01, and from +0.01 to +2 on the other
side; #1779's own cases (``clock_*_weak``) take the weaker couplings at its own
rows.
"""

from __future__ import annotations

from _case import Judge, point
from _closed_forms import level_step, pulse_exposure

from _cases import _families as F
from _cases.pulse import PULSE_JUDGE, WINDOW_JUDGE

#: The clock's share of u's rate, by row: #1779's regime is |phi| <= 0.03 or so.
PHI = (-1.0, -0.3, -0.1, -0.03, -0.01, 0.01, 0.03, 0.1, 0.3, 2.0)


def share(phi: float, *, k_clock: float = 2.0, **extra) -> dict:
    """A row whose clock carries ``phi`` of u's rate, with r = a - b*k_clock = 1."""
    out = {"a": 1.0 - phi, "b": -phi / k_clock, **extra}
    if k_clock != 2.0:
        out["k_clock"] = k_clock
    return out


def _derive(p):
    """c for u to reach it at t = 25, wherever the row moves a, b or k_clock."""
    return {"c": 25.0 * (p["a"] - p["b"] * p["k_clock"])}


PULSE_ROWS = (
    *(share(phi) for phi in PHI),  # 0.003 wide, as #1779's pulses
    *(share(phi, w=0.1) for phi in (-1.0, -0.1, -0.01, 0.01, 0.1, 2.0)),
    *(share(phi, k_clock=kc) for phi in (-0.1, 0.1) for kc in (0.5, 8.0)),
)
STEP_ROWS = (
    *(share(phi) for phi in PHI),
    *(share(phi, k1=30.0) for phi in (-0.1, -0.01, 0.01, 0.1)),  # a large jump
    *(share(phi, k_clock=kc) for phi in (-0.1, 0.1) for kc in (0.5, 8.0)),
)
GAUSS_ROWS = tuple(share(phi) for phi in (-1.0, -0.01, 2.0))

_COLS = {
    shape: F.columns(shape, "coupled")
    for shape in ("window", "triangle", "sawtooth", "gauss", "step")
}


def _case(shape, rows, judge, note, ref, slice_):
    return F.family_case(
        f"coupling_{shape}",
        "clock",
        shape,
        "coupled",
        rows,
        ref,
        slice_=slice_(_COLS[shape]),
        judge=judge,
        note=note,
        derive=_derive,
        timeout=2.0,
    )


def _slice(plain=-1.0, aligned=2.0, offset=-0.01, last=-0.01):
    """Five points over every rtol, grid and column set."""
    return lambda cols: (
        point(1e-12, F.Uniform(4), (), **share(plain)),
        point(1e-10, F.Aligned(31), cols, **share(aligned)),
        point(1e-8, F.Offset(31), cols, **share(offset)),
        point(1e-6, F.Aligned(2), cols, **share(2.0)),
        point(1e-12, F.Uniform(31), cols, **share(last)),
    )


CASES = (
    _case(
        "window",
        PULSE_ROWS,
        WINDOW_JUDGE,
        (
            "A window w wide on u = a*time() - b*Tobs at r = 1, the clock's share of u's rate from "
            "-1 to 2. At shares of 0.03 or less the previous engine stalled, timed out or "
            "returned wrong columns, in plain runs too (#1779)."
        ),
        pulse_exposure("window", "coupled"),
        _slice(),
    ),
    _case(
        "triangle",
        PULSE_ROWS,
        PULSE_JUDGE,
        (
            "The triangle of #1779 on the coupled residual. At shares of 0.03 or less the previous "
            "engine's sensitivity runs stalled or timed out (#1779)."
        ),
        pulse_exposure("triangle", "coupled"),
        _slice(offset=-1.0, last=2.0),
    ),
    _case(
        "sawtooth",
        PULSE_ROWS,
        PULSE_JUDGE,
        (
            "The sawtooth of #1779 on the coupled residual. At shares of 0.03 or less the previous "
            "engine stalled, timed out or returned wrong columns, in plain runs too (#1779)."
        ),
        pulse_exposure("sawtooth", "coupled"),
        _slice(offset=2.0),
    ),
    _case(
        "gauss",
        GAUSS_ROWS,
        PULSE_JUDGE,
        (
            "The corner-free control on the coupled residual: no switch and no crossing. The "
            "previous engine stepped over it whole at every rtol and share, Y(30) = 0 for 3.93 "
            "(#2007)."
        ),
        pulse_exposure("gauss", "coupled"),
        _slice(),
    ),
    _case(
        "step",
        STEP_ROWS,
        Judge(),
        (
            "A step from k0 to k1 on the coupled residual. At shares of -0.01 and -0.03 the "
            "previous engine's sensitivity runs returned dX/dc and dX/dk_clock at twice their "
            "value past the step (#1779), and as the share falls its k_clock column stopped "
            "converging at rtol 1e-12 (#1985)."
        ),
        level_step("coupled"),
        _slice(plain=-1.0, last=0.01),
    ),
)
