"""Sawtooth cases (issue #1914, phase 0 of #1781): a pulse that jumps up at c
and falls back to 0 along a line by c + w, a jump then a bend, on time(), on a
counter clock, and on #1776's residual ``a*time() - b*Tobs``.

#1779's weakly coupled sawtooths are in ``clock.py``; ``sawtooth_coupled`` is
#1776's own model swept, with its healthy couplings as rows."""

from __future__ import annotations

from _case import point
from _closed_forms import pulse_exposure

from _cases import _families as F
from _cases.pulse import CLOCK_ROWS, PULSE_JUDGE, T0_ROW, TIME_ROWS

COUPLED_ROWS = (
    {},  # a = 3, b = 1: #1776's own model, its covered row
    {"a": 2.5, "b": 0.5},
    {"a": 1.0, "b": -1.0},  # the species carry u with the clock
    {"w": 0.1},
)


COLS = {r: F.columns("sawtooth", r) for r in ("time", "clock", "coupled")}
KC8 = F.at25("clock", k_clock=8.0)


def _case(reads, rows, slice_, judge, note, derive=None):
    return F.family_case(
        f"sawtooth_{reads}",
        "sawtooth",
        "sawtooth",
        reads,
        rows,
        pulse_exposure("sawtooth", reads),
        slice_=slice_,
        judge=judge,
        note=note,
        derive=derive,
    )


CASES = (
    _case(
        "time",
        TIME_ROWS,
        (
            point(1e-10, F.Aligned(31), COLS["time"]),
            point(1e-12, F.Uniform(4), COLS["time"], kx=0.003),
            point(1e-12, F.Offset(31), COLS["time"], w=4.0),
            point(1e-8, F.Aligned(2), COLS["time"], c=25.37),
            point(1e-6, F.Uniform(31), ()),
        ),
        PULSE_JUDGE,
        (
            "A sawtooth of area kx on time(): a jump up at c, a bend back to 0 at c + w. The "
            "previous engine's sensitivity runs stalled at the jump (#1995)."
        ),
    ),
    _case(
        "clock",
        CLOCK_ROWS,
        (
            point(1e-12, F.Uniform(4), ()),
            point(1e-12, F.Aligned(31), COLS["clock"], **KC8),
            point(1e-12, F.Uniform(31), COLS["clock"]),
            point(1e-10, F.Offset(31), COLS["clock"], **T0_ROW),
            point(1e-8, F.Aligned(2), COLS["clock"], w=4.0),
            point(1e-6, F.Offset(31), ()),
        ),
        PULSE_JUDGE,
        (
            "The sawtooth of sawtooth_time on a counter clock Tobs. At rtol 1e-12 the previous "
            "engine's plain runs failed on n_points 4 (#1996), and its sensitivity runs carried a "
            "moved state from the jump on (#1998)."
        ),
    ),
    _case(
        "coupled",
        COUPLED_ROWS,
        (
            point(1e-12, F.Uniform(4), (), a=1.0, b=-1.0),
            point(1e-6, F.Aligned(2), COLS["coupled"], a=2.5, b=0.5),
            point(1e-12, F.Aligned(31), COLS["coupled"]),
            point(1e-10, F.Offset(31), COLS["coupled"], a=2.5, b=0.5),
            point(1e-8, F.Uniform(31), COLS["coupled"], w=0.1),
        ),
        PULSE_JUDGE,
        (
            "#1776's sawtooth: u = a*time() - b*Tobs runs at r = a - b*k_clock, and c is placed "
            "so the pulse starts at t = 25. a = 3, b = 1 is #1776's own model. Its columns are "
            "those of kx, k_clock, c and w; a and b, which the rows move, have none."
        ),
        derive=lambda p: {"c": 25.0 * (p["a"] - p["b"] * p["k_clock"])},
    ),
)
