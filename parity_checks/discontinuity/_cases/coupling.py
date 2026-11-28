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

import dataclasses

from _case import Judge, point
from _closed_forms import level_step, pulse_exposure

from _cases import _families as F
from _cases.pulse import CLOCK_PLAIN, MOVED_ROW, PULSE_JUDGE, _known
from _cases.sawtooth import CLOCK_SAWTOOTH_JUDGE
from _cases.step import MOVED_STATE as _MOVED_STATE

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

#: The window's judge: PULSE_JUDGE's rules at a tighter k (its ``why``).
WINDOW_JUDGE = dataclasses.replace(
    PULSE_JUDGE,
    k_state=3e3,
    k_sens=3e3,
    why=PULSE_JUDGE.why
    + ". On the coupled window k is 3e3: over 480 runs of every point, whose atol differed by "
    "up to 2.5e-11 of itself, the passing points outside _flips reach 1.05e3 times their "
    "tolerance (rtol 1e-10, u4, a share of -0.3), 2.9 times under k, and #1997's residue past "
    "the 0.1-wide pulse lies at 5.89e3 at its lowest (rtol 1e-12, a share of 0.1), 1.96 times "
    "over it; at k = 5e3 that residue would sit 1.18 times over k",
)
STEP_JUDGE = Judge(
    converge=False,
    why=(
        "#1985: at rtol 1e-12 the k_clock column reaches 19 to 415 times its tolerance at shares "
        "of 0.1 and more, and 2.4e3 at 0.01, where rtol 1e-6 to 1e-10 hold every column within "
        "75 (k1 = 30 on offset31); the default k sits between, 2.4 times over the passing points "
        "outside _flips and 2.4 times under the lowest mark. The convergence rows are off: from 1e-10 to 1e-12 the "
        "error grows 2 to 200 times across the shares, a spread no such rule could split"
    ),
)

#: What each mark fails with. A point that fails on every run for two reasons,
#: its row moved on some (#1799) and another bug on the rest, names the other
#: bug wherever it showed on any of the 480 runs, and #1799 only where it did not.
WEAK = "#1779: at a share of 0.03 or less, where #1776's fix stops, "
STALL = ("SimulationError", WEAK + "the run stalls (CVODE makes no progress) or fails")
CUT = ("SimulationTimeout", WEAK + "the run stalls or crawls, cut off by the case's 2 s budget")
WRONG = (AssertionError, WEAK + "the columns come back wrong with no error")
MOVED_STATE = (
    AssertionError,
    _MOVED_STATE[1] + "; on some step sequences the row also comes back short of its time "
    "(#1799), which the judge reports first",
)
W_COLUMN = (
    AssertionError,
    "#1997: past the pulse dX/dw and dY/dw keep a residue that does not fall with rtol, about "
    "1e-4 past the 0.003-wide pulse and 2.2e-7 past the 0.1-wide one, where they are 0; on some "
    "step sequences the row on the trailing edge also comes back short of its time (#1799), "
    "which the judge reports first",
)
K_CLOCK = (
    AssertionError,
    "#1985: the k_clock column stops converging at rtol 1e-12, 2.4e3 times its tolerance at a "
    "share of 0.01",
)
MISSED = (
    AssertionError,
    "#2007: the Gaussian on the coupled residual is stepped over whole, Y(30) = 0 for 3.93, at "
    "every rtol",
)
_COLS = {
    shape: F.columns(shape, "coupled")
    for shape in ("window", "triangle", "sawtooth", "gauss", "step")
}
ALL = tuple(F.RTOL_LABELS)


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
    """Five points over every rtol, grid and column set, each on a row whose
    outcome held over all 480 runs: a pass well inside k, or a mark that fails
    fast (a cut-off stall would spend the whole budget)."""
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
            "-1 to 2. At shares of 0.03 or less the runs stall, time out or return wrong columns, "
            "plain runs too (#1779); at rtol 1e-12 the plain runs at 8 of the 10 shares fail on 4 "
            "and 31 rows (#1996), "
            "dX/dw keeps #1997's residue past the pulse, and rows on the trailing edge come back "
            "short (#1799). Shares of 0.1 and more are right elsewhere."
        ),
        pulse_exposure("window", "coupled"),
        _slice(),
    ),
    _case(
        "triangle",
        PULSE_ROWS,
        PULSE_JUDGE,
        (
            "The triangle of #1779 on the coupled residual. At rtol 1e-12 #1998's moved state puts "
            "its apex and edge rows 5e3 to 5e4 times their tolerance off, more as the share grows "
            "from 0.03 to 2; the points it carries to within 1.5 times of k either way are left "
            "out. At shares of 0.03 or less the sensitivity runs stall or time out (#1779)."
        ),
        pulse_exposure("triangle", "coupled"),
        _slice(offset=-0.03, last=2.0),
    ),
    _case(
        "sawtooth",
        PULSE_ROWS,
        CLOCK_SAWTOOTH_JUDGE,
        (
            "The sawtooth of #1779 on the coupled residual, under sawtooth_coupled's judge: #1998 "
            "puts its rows on the jump 3.7e3 times their tolerance at rtol 1e-12 at every share, "
            "inside its k of 1e4. At shares of 0.03 or less the runs stall, time out or return "
            "wrong columns, plain runs too (#1779); at rtol 1e-12 its plain runs on 4 rows fail at "
            "7 of the 10 shares (#1996)."
        ),
        pulse_exposure("sawtooth", "coupled"),
        _slice(offset=2.0),
    ),
    _case(
        "gauss",
        GAUSS_ROWS,
        PULSE_JUDGE,
        (
            "The corner-free control on the coupled residual: no switch and no crossing, and "
            "bngsim steps over it whole at every rtol and share, Y(30) = 0 for 3.93 (#2007), "
            "where gauss_time and gauss_clock stop at its middle."
        ),
        pulse_exposure("gauss", "coupled"),
        _slice(),
    ),
    _case(
        "step",
        STEP_ROWS,
        STEP_JUDGE,
        (
            "A step from k0 to k1 on the coupled residual. At shares of -0.01 and -0.03 the "
            "sensitivity runs return dX/dc and dX/dk_clock at twice their value past the step "
            "from rtol 1e-6 to 1e-10 (#1779's 1.0 relative error), and time out at 1e-12; at 1e-12 the "
            "k_clock column stops converging as the share falls (#1985), and at k1 = 30 the row on "
            "the step reads #1998's moved state."
        ),
        level_step("coupled"),
        _slice(plain=-1.0, last=0.01),
    ),
)

_MARKS = {
    "coupling_gauss": {
        (2007, MISSED): [
            (share(-0.01), _COLS["gauss"], ALL, F.ALL_GRIDS),
            (share(-0.01), (), ALL, F.ALL_GRIDS),
            (share(-1.0), _COLS["gauss"], ALL, F.ALL_GRIDS),
            (share(-1.0), (), ALL, F.ALL_GRIDS),
            (share(2.0), _COLS["gauss"], ALL, F.ALL_GRIDS),
            (share(2.0), (), ALL, F.ALL_GRIDS),
        ],
    },
    "coupling_sawtooth": {
        (1779, CUT): [
            (share(-0.01), _COLS["sawtooth"], ("1e-08",), F.ALL_GRIDS),
            (share(-0.01, w=0.1), _COLS["sawtooth"], ("1e-10",), F.ALL_GRIDS),
            (share(-0.03), _COLS["sawtooth"], ("1e-08",), F.ALL_GRIDS),
        ],
        (1779, STALL): [
            (share(-0.01), _COLS["sawtooth"], ("1e-10", "1e-12"), F.ALL_GRIDS),
            (share(-0.01), (), ("1e-10",), F.ALL_GRIDS),
            (share(-0.01), (), ("1e-12",), ("u31",)),
            (share(-0.01, w=0.1), _COLS["sawtooth"], ("1e-12",), F.ALL_GRIDS),
            (share(-0.01, w=0.1), (), ("1e-12",), ("offset31", "u31", "u4")),
            (share(-0.03), _COLS["sawtooth"], ("1e-10", "1e-12"), F.ALL_GRIDS),
            (share(0.01), _COLS["sawtooth"], ("1e-12",), ("u4",)),
            (share(0.01), (), ("1e-10",), F.ALL_GRIDS),
            (share(0.01), (), ("1e-12",), ("u31",)),
            (share(0.01, w=0.1), _COLS["sawtooth"], ("1e-12",), ("u4",)),
            (share(0.01, w=0.1), (), ("1e-12",), ("offset31", "u31", "u4")),
            (share(0.03), _COLS["sawtooth"], ("1e-10", "1e-12"), ("u4",)),
        ],
        (1779, WRONG): [
            (
                share(-0.01),
                _COLS["sawtooth"],
                ("1e-06",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
            (
                share(-0.01, w=0.1),
                _COLS["sawtooth"],
                ("1e-06",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
            (share(-0.01, w=0.1), _COLS["sawtooth"], ("1e-08",), F.ALL_GRIDS),
            (
                share(-0.03),
                _COLS["sawtooth"],
                ("1e-06",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
        ],
        (1996, CLOCK_PLAIN): [
            (share(-0.01), (), ("1e-12",), ("u4",)),
            (share(-0.03), (), ("1e-12",), ("u4",)),
            (share(-0.3), (), ("1e-12",), ("u4",)),
            (share(-1.0), (), ("1e-12",), ("u4",)),
            (share(0.01), (), ("1e-12",), ("u4",)),
            (share(0.03), (), ("1e-12",), ("u4",)),
            (share(0.1), (), ("1e-12",), ("u4",)),
            (share(0.1, k_clock=0.5), (), ("1e-12",), ("u4",)),
            (share(0.1, k_clock=8.0), (), ("1e-12",), ("u4",)),
        ],
    },
    "coupling_step": {
        (1779, CUT): [
            (share(-0.01), _COLS["step"], ("1e-12",), ("aligned2", "aligned31", "u31")),
            (
                share(-0.03),
                _COLS["step"],
                ("1e-12",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
        ],
        (1779, STALL): [
            (
                share(-0.01, k1=30.0),
                _COLS["step"],
                ("1e-12",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
        ],
        (1779, WRONG): [
            (
                share(-0.01),
                _COLS["step"],
                ("1e-06", "1e-08", "1e-10"),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
            (share(-0.01, k1=30.0), _COLS["step"], ("1e-06", "1e-08", "1e-10"), ("offset31",)),
            (
                share(-0.03),
                _COLS["step"],
                ("1e-06", "1e-08", "1e-10"),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
        ],
        (1985, K_CLOCK): [
            (share(0.01), _COLS["step"], ("1e-12",), ("aligned2", "aligned31", "offset31", "u31")),
        ],
        (1998, MOVED_STATE): [
            (
                share(-0.1, k1=30.0),
                _COLS["step"],
                ("1e-12",),
                ("aligned2", "aligned31", "offset31"),
            ),
            (
                share(0.01, k1=30.0),
                _COLS["step"],
                ("1e-12",),
                ("aligned2", "aligned31", "offset31"),
            ),
            (
                share(0.1, k1=30.0),
                _COLS["step"],
                ("1e-12",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
        ],
    },
    "coupling_triangle": {
        (1779, CUT): [
            (share(-0.03), _COLS["triangle"], ("1e-12",), F.ALL_GRIDS),
        ],
        (1779, STALL): [
            (share(-0.01), _COLS["triangle"], ("1e-08",), ("aligned31",)),
            (share(-0.01), _COLS["triangle"], ("1e-10",), ("u4",)),
            (share(-0.01, w=0.1), _COLS["triangle"], ("1e-12",), ("u4",)),
            (share(-0.03), _COLS["triangle"], ("1e-10",), ("aligned2", "offset31", "u4")),
            (share(-0.03), _COLS["triangle"], ("1e-08",), ("aligned31", "offset31", "u31")),
            (share(0.01), _COLS["triangle"], ("1e-12",), ("u4",)),
            (share(0.03), _COLS["triangle"], ("1e-08",), ("offset31",)),
            (share(0.03), _COLS["triangle"], ("1e-10", "1e-12"), ("u4",)),
        ],
        (1799, MOVED_ROW): [
            (share(-0.3), _COLS["triangle"], ("1e-06",), ("aligned2",)),
            (share(0.03), _COLS["triangle"], ("1e-06",), ("aligned31",)),
            (share(0.3), _COLS["triangle"], ("1e-06",), ("aligned2",)),
        ],
        (1998, MOVED_STATE): [
            (share(-0.3), _COLS["triangle"], ("1e-12",), ("aligned2", "aligned31", "u31")),
            (share(-1.0), _COLS["triangle"], ("1e-12",), ("aligned2",)),
            (share(0.3), _COLS["triangle"], ("1e-12",), ("aligned2", "offset31", "u31")),
            (
                share(2.0),
                _COLS["triangle"],
                ("1e-12",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
        ],
    },
    "coupling_window": {
        (1779, CUT): [
            (share(-0.03), _COLS["window"], ("1e-08",), ("u4",)),
        ],
        (1779, STALL): [
            (share(-0.01), _COLS["window"], ("1e-10", "1e-12"), F.ALL_GRIDS),
            (share(-0.01), (), ("1e-12",), ("aligned2", "aligned31")),
            (share(-0.01), (), ("1e-10",), F.ALL_GRIDS),
            (share(-0.01, w=0.1), _COLS["window"], ("1e-10", "1e-12"), F.ALL_GRIDS),
            (share(-0.01, w=0.1), (), ("1e-12",), F.ALL_GRIDS),
            (share(-0.03), _COLS["window"], ("1e-10", "1e-12"), F.ALL_GRIDS),
            (share(-0.03), (), ("1e-10",), F.ALL_GRIDS),
            (share(0.01), (), ("1e-12",), ("aligned2", "aligned31")),
            (share(0.01), (), ("1e-10",), F.ALL_GRIDS),
            (share(0.01, w=0.1), (), ("1e-12",), F.ALL_GRIDS),
            (share(0.03), (), ("1e-10",), F.ALL_GRIDS),
        ],
        (1779, WRONG): [
            (share(-0.01), _COLS["window"], ("1e-06", "1e-08"), F.ALL_GRIDS),
            (
                share(-0.01, w=0.1),
                _COLS["window"],
                ("1e-06",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
            (share(-0.01, w=0.1), _COLS["window"], ("1e-08",), F.ALL_GRIDS),
            (
                share(-0.03),
                _COLS["window"],
                ("1e-08",),
                ("aligned2", "aligned31", "offset31", "u31"),
            ),
            (share(-0.03), _COLS["window"], ("1e-06",), F.ALL_GRIDS),
        ],
        (1799, MOVED_ROW): [
            (share(0.3), _COLS["window"], ("1e-06", "1e-12"), ("aligned2", "aligned31")),
        ],
        (1996, CLOCK_PLAIN): [
            (share(-0.01), (), ("1e-12",), ("u31", "u4")),
            (share(-0.03), (), ("1e-12",), ("u31", "u4")),
            (share(-0.3), (), ("1e-12",), ("u31", "u4")),
            (share(-1.0), (), ("1e-12",), ("u31", "u4")),
            (share(0.01), (), ("1e-12",), ("u31", "u4")),
            (share(0.03), (), ("1e-12",), ("u31", "u4")),
            (share(0.1), (), ("1e-12",), ("u31", "u4")),
            (share(0.1, k_clock=0.5), (), ("1e-12",), ("u31", "u4")),
            (share(0.1, k_clock=8.0), (), ("1e-12",), ("u31", "u4")),
            (share(2.0), (), ("1e-12",), ("u31",)),
        ],
        (1997, W_COLUMN): [
            (share(-0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(-0.1, k_clock=0.5), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(-0.1, k_clock=8.0), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(-0.1, w=0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(-0.3), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(-1.0), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(-1.0, w=0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.01), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.01, w=0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.03), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.1, k_clock=0.5), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.1, k_clock=8.0), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.1, w=0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(0.3), _COLS["window"], ("1e-12",), ("offset31", "u31", "u4")),
            (share(2.0), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
            (share(2.0, w=0.1), _COLS["window"], ("1e-12",), F.ALL_GRIDS),
        ],
    },
}
CASES = tuple(F.with_marks(c, _known(c, _MARKS[c.name])) if c.name in _MARKS else c for c in CASES)
