"""The integrator contract's gaps (issue #2046, phase 3.1 of #1781), part 1:
a grazing jump (G5), Zeno behaviour and a switch crossed many times (G10), and
branches not finite past, or on, their own surface (D8).

The contract (``docs/development/integrator-contract.md``) lists guarantees no
case checked; each case here checks one, against a closed form or an owed
refusal, before phase 3's engine relies on it."""

from __future__ import annotations

import math

import sympy as sp
from _branchwise import Spec, Surface
from _case import Aligned, Axes, Case, Judge, Switch, Uniform, point
from _closed_forms import (
    graze_exact,
    graze_window,
    log_drain,
    periodic_crossings,
    power_drain,
    zeno_time,
)

from _cases import _families as F
from _cases.pulse import _known
from _cases.step import STATE_GRIDS

#: Every case here but zeno_time has a state switch, located only to the run's
#: own accuracy: its offset grid takes step.py's hair of 1e-4 of t*.
GRIDS = STATE_GRIDS
OFFSET = GRIDS[-1]

# ── G5: a grazing jump ──────────────────────────────────────────────────────

GRAZE_NET = """\
begin parameters
    1 a 0.02
    2 T 25.0
    3 c 6.1
    4 k 1.0
end parameters
begin functions
    1 xr() a*(T-time())
    2 yr() if(Xobs>c,k,0)
end functions
begin species
    1 X() 0
    2 Y() 0
end species
begin reactions
    1 0 1 xr
    2 0 2 yr
end reactions
begin groups
    1 Xobs 1
end groups
"""

GRAZE_COLS = ("a", "T", "c", "k")

GRAZE_SPEC = Spec(
    states=("X()", "Y()"),
    params=GRAZE_COLS,
    rhs=lambda x, s, t, p: {"X()": p["a"] * (p["T"] - t), "Y()": p["k"] * s[0]},
    surfaces=(Surface("X>c", lambda x, t, p: x["X()"] - p["c"]),),
    x0=lambda p: {"X()": 0, "Y()": 0},
)

# ── G10: Zeno behaviour, and a switch crossed many times ────────────────────

ZENO_NET = """\
begin parameters
    1 T 25.0
    2 k 1.0
end parameters
begin functions
    1 yr() if(sin(1/(T-time()))>0,k,0)
end functions
begin species
    1 Y() 0
end species
begin reactions
    1 0 1 yr
end reactions
"""

MANY_NET = """\
begin parameters
    1 kx 1.0
    2 w 31.41592653589793
    3 c 0.0
    4 k 1.0
end parameters
begin functions
    1 yr() if(cos(w*Xobs)>c,k,0)
end functions
begin species
    1 X() 0
    2 Y() 0
end species
begin reactions
    1 0 1 kx
    2 0 2 yr
end reactions
begin groups
    1 Xobs 1
end groups
"""

MANY_COLS = ("kx", "w", "c", "k")

MANY_SPEC = Spec(
    states=("X()", "Y()"),
    params=MANY_COLS,
    rhs=lambda x, s, t, p: {"X()": p["kx"], "Y()": p["k"] * s[0]},
    surfaces=(Surface("cos", lambda x, t, p: sp.cos(p["w"] * x["X()"]) - p["c"]),),
    x0=lambda p: {"X()": 0, "Y()": 0},
)

# ── D8: a branch not finite past, or on, its own surface ────────────────────

DRAIN_NET = """\
begin parameters
    1 kd 1.0
    2 x0 10.0
end parameters
begin functions
    1 xr() -kd
    2 yr() {law}
end functions
begin species
    1 X() x0
    2 Y() 0
end species
begin reactions
    1 0 1 xr
    2 0 2 yr
end reactions
begin groups
    1 Xobs 1
end groups
"""

DRAIN_COLS = ("kd", "x0")


#: Each drain's rate law, the flow its spec writes, its switch's effect, and
#: the power q of X it reads. A spec's flow is read on both sides of the
#: surface, and the branch-by-branch reference reads the old branch a little
#: past it, as G1 does, so a branch's own expression is written through
#: ``(X^2)^(q/2)``, |X|^q, which is finite and differentiable there (s is 0 on
#: the side where it is not read; ``Abs`` would leave SymPy a derivative it
#: cannot print).
def _absq(X, q):
    return (X**2) ** (sp.Rational(q) / 2)


DRAIN_LAWS = {
    "guard_sqrt": ("if(Xobs>0,Xobs^0.5,0)", lambda X, s: s * _absq(X, 0.5), "bend", 0.5),
    "clamp_sqrt": ("sqrt(max(Xobs,0))", lambda X, s: s * _absq(X, 0.5), "bend", 0.5),
    "abs_sqrt": ("sqrt(abs(Xobs))", lambda X, s: _absq(X, 0.5), "bend", 0.5),
    "guard_pow": ("if(Xobs>0,Xobs^1.5,0)", lambda X, s: s * _absq(X, 1.5), "bend", 1.5),
    "clamp_pow": ("max(Xobs,0)^1.5", lambda X, s: s * _absq(X, 1.5), "bend", 1.5),
    "abs_pow": ("abs(Xobs)^1.5", lambda X, s: _absq(X, 1.5), "bend", 1.5),
    "log_surface": ("if(Xobs>0,log(Xobs),0)", lambda X, s: s * sp.log(X**2) / 2, "jump", None),
}

#: X^0.5's slope is infinite at X = 0, so a column's integrand there,
#: s_X/(2*sqrt(X)), goes as (t* - t)^(-1/2): a crossing located a time d short
#: of t* moves dY/dkd by about t*·sqrt(d/kd). d is wherever the root lands in
#: CVODES's bracket, up to 100·uround·(|t| + |h|) (2.2e-13 at t = 10), so the
#: error is set by the root's last bits, as their square root, and not by rtol.
#: On main 97485c0a, as the suite judges them, the guard's columns reach 2.1e3
#: (t* = 10) and 2.8e3 (t* = 25) times their tolerance at rtol 1e-10, and 9.5e4
#: to 3.2e5 at 1e-12, while the row whose X never reaches 0 passes; the clamp's
#: and the abs's columns are refused (sens.unsupported). So the q = 1/2 drains sweep plain runs, and the q = 3/2
#: ones, whose slope at 0 is finite and whose branches are no more finite past
#: the surface, the columns.
SQRT_COLUMNS = (
    "plain runs only: X^0.5's slope is infinite at X = 0, so a column's integrand goes as "
    "(t* - t)^(-1/2) there, and a crossing located a time d short of t*, wherever the root "
    "lands in CVODES's bracket, moves dY/dkd by t*·sqrt(d/kd): on main the guard's columns "
    "reach 2.1e3 to 2.8e3 times their tolerance at rtol 1e-10 and 9.5e4 to 3.2e5 at 1e-12, and "
    "the clamp's and the abs's are refused (sens.unsupported). The q = 3/2 drains sweep the "
    "columns."
)


def _drain_spec(name: str) -> Spec:
    flow = DRAIN_LAWS[name][1]
    return Spec(
        states=("X()", "Y()"),
        params=DRAIN_COLS,
        rhs=lambda x, s, t, p: {"X()": -p["kd"], "Y()": flow(x["X()"], s[0])},
        surfaces=(Surface("X>0", lambda x, t, p: x["X()"]),),
        x0=lambda p: {"X()": p["x0"], "Y()": 0},
    )


#: Each drain's rows: t* = 10 and 25 inside the window, and 50 past it.
DRAIN_ROWS = ({}, {"kd": 0.4}, {"kd": 0.2})

#: The clamp and abs drains at q = 3/2 run their columns on CVODES's difference
#: quotient (Max and Abs under a power have no analytic sensitivity right-hand
#: side), which at rtol 1e-12, with kd's and x0's columns, takes 59 to 101
#: million steps (40 to 70 s) on every row, the row whose X never reaches 0
#: among them
#: (#2081 measured 19 to 44 million with kd's alone). 2 s cuts those off: the slowest run
#: of theirs that passes took 0.093 s over #2046's 480 draws (abs_pow, offset31,
#: rtol 1e-10), 21 times under it.
DQ_TIMEOUT = 2.0


def _drain(name: str) -> Case:
    law, _, effect, q = DRAIN_LAWS[name]
    kind = name.split("_")[0]
    columns = name != "log_surface" and q != 0.5
    cols = DRAIN_COLS if columns or name == "log_surface" else ()
    if name == "log_surface":
        reference = log_drain()
        note = (
            "log(X) is not finite on its own surface, so evaluating the branch there "
            "cannot help: a run whose window reaches t* = x0/kd owes D8's refusal by "
            "name, and one whose X stays above 0 owes its value."
        )
    else:
        reference = power_drain(kind, q)
        note = (
            f"{law}: finite on its own side of X = 0 and not past it (D8). Under G1 the "
            "old branch holds past the crossing, so a run must not read it there."
        )
        if not columns:
            note += f" {SQRT_COLUMNS}"
    sens = ((), cols) if cols else ((),)
    return Case(
        name=name,
        family="bend" if effect == "bend" else "step",
        model=DRAIN_NET.format(law=law),
        fmt="net",
        switches=(Switch("X>0", "state", effect),),
        params={"kd": 1.0, "x0": 10.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=reference,
        spec=_drain_spec(name),
        axes=Axes(params=DRAIN_ROWS, grids=GRIDS, sens=sens),
        slice=(
            point(1e-6, Uniform(4), ()),
            # log_surface's base row's columns fail as one type on some runs and another on
            # the rest (in _flips); kd = 0.4's at rtol 1e-8 on u31 fails as one, and its
            # mark runs here.
            point(1e-8, Uniform(31), cols, **({"kd": 0.4} if name == "log_surface" else {})),
            point(1e-10, Aligned(2), (), kd=0.4),
            point(1e-12, Aligned(31), ()),
            point(1e-8, OFFSET, cols, kd=0.2),
        ),
        timeout=DQ_TIMEOUT if columns and kind != "guard" else 20.0,
        note=note,
    )


_CASES = (
    Case(
        name="graze_near",
        family="step",
        model=GRAZE_NET,
        fmt="net",
        switches=(Switch("X>c", "state", "jump"),),
        params={"a": 0.02, "T": 25.0, "c": 6.1, "k": 1.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=graze_window(),
        spec=GRAZE_SPEC,
        axes=Axes(
            params=(
                {},  # crossings at 21.13 and 28.87, |X'| = 0.077 at each
                {"c": 6.3},  # above the peak of 6.25: no crossing
            ),
            grids=GRIDS,
            sens=((), GRAZE_COLS),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Aligned(31), GRAZE_COLS),
            point(1e-10, Aligned(2), GRAZE_COLS),
            point(1e-12, Uniform(31), ()),
            point(1e-8, OFFSET, GRAZE_COLS, c=6.3),
        ),
        note=(
            "A state that rises to a peak of a*T^2/2 = 6.25 and falls: crossed twice "
            "below it and missed above it (G5). graze_close takes it nearer the peak."
        ),
    ),
    Case(
        name="graze_close",
        family="step",
        model=GRAZE_NET,
        fmt="net",
        switches=(Switch("X>c", "state", "jump"),),
        params={"a": 0.02, "T": 25.0, "c": 6.24, "k": 1.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=graze_window(),
        spec=GRAZE_SPEC,
        axes=Axes(grids=GRIDS, sens=((), GRAZE_COLS)),
        slice=(
            point(1e-6, Aligned(2), ()),
            point(1e-8, Uniform(31), GRAZE_COLS),
            point(1e-12, Aligned(31), GRAZE_COLS),
            point(1e-10, OFFSET, ()),
            point(1e-12, Uniform(4), ()),
        ),
        judge=Judge(
            k_state=5e3,
            k_sens=5e3,
            why=(
                "crossings at 24 and 26 where |X'| = 0.02, c 0.01 under the peak of 6.25 "
                "(graze_near's 0.15 under it): each is located only to the run's error in X over |X'|, about "
                "rtol*X/|X'| = 312 rtol, and Y and every column read both crossing times, so "
                "Y's error is about 2*312 rtol, 312 times its tolerance at a peak of 2, by the "
                "problem's own conditioning. Over #2046's 480 draws the worst is 2,450 times "
                "its tolerance (a plain run, u31, rtol 1e-12, where every case meets the floor, "
                "G11) and 2,270 with columns (u4); 5e3 is G11's floor judge, 2.04 times the "
                "worst, about the 2.1 pulse.py's judge leaves its own"
            ),
        ),
        note=(
            "graze_near's state, its two crossings 2 apart where |X'| = 0.02, near "
            "enough the graze that its error is the problem's conditioning (the judge)."
        ),
    ),
    Case(
        name="graze_exact",
        family="step",
        model=GRAZE_NET,
        fmt="net",
        switches=(Switch("X>c", "state", "jump"),),
        params={"a": 0.02, "T": 25.0, "c": 6.25, "k": 1.0},
        derive=lambda p: {"c": p["a"] * p["T"] ** 2 / 2},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=graze_exact(),
        # graze_near's model, whose spec its plain runs check; this case has none.
        axes=Axes(
            params=({}, {"a": 0.08, "T": 12.5}),
            grids=GRIDS,
            sens=(GRAZE_COLS, ("c",)),
        ),
        slice=(
            point(1e-6, Uniform(4), GRAZE_COLS),
            point(1e-8, Aligned(31), ("c",)),
            point(1e-10, Aligned(2), GRAZE_COLS, a=0.08, T=12.5),
            point(1e-12, Uniform(31), ("c",)),
            point(1e-8, OFFSET, GRAZE_COLS),
        ),
        note=(
            "X meets c = a*T^2/2 tangentially at t = T, X' = 0 there: a column of a, T "
            "or c moves the graze into two crossings or none, and owes its refusal (G5, "
            "D12). The plain run and k's column alone are not swept: their Y is the time X "
            "spends above c, which an error e in X near the peak makes 2*sqrt(2e/a)."
        ),
    ),
    Case(
        name="zeno_time",
        family="step",
        model=ZENO_NET,
        fmt="net",
        switches=(Switch("sin", "time", "jump"),),
        params={"T": 25.0, "k": 1.0},
        t_span=(0.0, 30.0),
        observe=("Y()",),
        reference=zeno_time(),
        # No spec: every run owes a refusal, so there is no state to compare.
        axes=Axes(params=({}, {"T": 12.5}), grids=(Uniform(4), Uniform(31)), sens=((), ("k",))),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("k",)),
            point(1e-10, Uniform(4), ("k",), T=12.5),
            point(1e-12, Uniform(31), ()),
        ),
        timeout=20.0,
        note=(
            "sin(1/(T - t)) changes sign at t = T - 1/(n*pi) for every n: crossings that "
            "accumulate at T from both sides. Every point owes D6's refusal, code "
            "solver.chattering. Their gaps go as 1/(pi*n^2), so the ratio of one to the next "
            "tends to 1: they fall under D6 (b)'s floor, not its clause of gaps that shrink "
            "geometrically, which no case has yet; and the switch is on time, not on a state."
        ),
    ),
    Case(
        name="many_crossings",
        family="step",
        model=MANY_NET,
        fmt="net",
        switches=(Switch("cos", "state", "jump"),),
        params={"kx": 1.0, "w": 10 * math.pi, "c": 0.0, "k": 1.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=periodic_crossings(),
        spec=MANY_SPEC,
        axes=Axes(
            params=(
                {},  # cos(10*pi*t) > 0: 300 crossings, 0.1 apart
                {"w": math.pi},  # 30 crossings, 1 apart
                {"c": 0.5},  # 300 crossings, 1/15 and 2/15 apart in turn
            ),
            grids=GRIDS,
            sens=((), ("k",), MANY_COLS),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), MANY_COLS),
            point(1e-10, Aligned(2), MANY_COLS, w=math.pi),
            point(1e-12, Aligned(31), ()),
            point(1e-8, OFFSET, MANY_COLS, c=0.5),
            point(1e-10, Uniform(31), ("k",), c=0.5),
        ),
        timeout=30.0,
        note=(
            "A switch on a clock's state, cos(w*X) > c, crossed 300 times over the "
            "window, spread out (0.1 apart at c = 0, 2/15 and 1/15 in turn at c = 0.5): "
            "G10's guard against Zeno behaviour must not trip on it, and each crossing's "
            "column jump adds up in kx's, w's and c's columns, which #2080 refuses today. "
            "k's column moves no crossing: it is checked on every grid, and with a row on "
            "each crossing comes back with those rows moved, late or short (#1799's kind). "
            "X is a clock, which "
            "BDF integrates exactly, so 300 restarts cannot move the crossings."
        ),
    ),
    *(_drain(n) for n in DRAIN_LAWS),
)


# ── The marks: what each fails with on main, and the issue whose fix flips it ─

ALL = ("1e-06", "1e-08", "1e-10", "1e-12")
GRAZE_ROW = {"a": 0.08, "T": 12.5}

GRAZE_RETURNED = (
    AssertionError,
    "#2055: a grazing jump's moving columns are returned, where the contract owes their "
    "refusal (G5, D12)",
)
GRAZE_REST = (
    "SimulationError",
    "#2055: a grazing jump's moving columns owe their refusal (G5, D12); today a row at or "
    "near the touch (offset31's lie 2.5e-3 from T = 25) has the run refused as come to rest "
    "on the surface (#2079)",
)
ZENO_FAILED = (
    "SimulationError",
    "#2057: Zeno behaviour is refused as run.failed (its changes could not be counted), where "
    "D6 owes solver.chattering",
)
ZENO_COLUMN = (
    "SensitivityUnsupportedError",
    "#2057: the k column is refused as unsupported, for T in the condition (#2082), where D6 "
    "owes solver.chattering",
)
READ_TWICE = (
    "SensitivityRefusedForParametersError",
    "#2080: the switch is read as a state switch and as a clock condition, and its columns are "
    "refused as a tie with themselves",
)
DQ_STALL = (
    "SimulationTimeout",
    "#2081: the columns run on the difference quotient, which at rtol 1e-12 takes millions of "
    "steps, past the case's 2 s",
)
ROW_MOVED = (
    AssertionError,
    "#1799: with k's column, the rows asked for on crossings come back moved off their "
    "times, nearly all late (a median of 12 to 14 ulps; up to about 4,800 ulps, and up to "
    "9.9e-13 in time), on "
    "every run; #1799 as filed describes short rows",
)
LOG_RETURNED = (
    AssertionError,
    "#2055: the run returns a value where D8 owes solver.branch_not_finite (today's live "
    "comparison flips the branch inside a step, which G1 forbids)",
)
LOG_SOLVER = (
    "SimulationError",
    "#2055: the run fails with a solver code (CV_CONV_FAILURE, or no progress), where D8 owes "
    "solver.branch_not_finite",
)
GRAZE_SENS = (GRAZE_COLS, ("c",))

MARKS = {
    "graze_exact": {
        (2055, GRAZE_RETURNED): [
            *(({}, cols, ALL, ("u4",)) for cols in GRAZE_SENS),
            *((GRAZE_ROW, cols, ALL, ("u4", "u31", "offset31")) for cols in GRAZE_SENS),
        ],
        (2055, GRAZE_REST): [
            *(
                ({}, cols, ALL, ("u31", "aligned2", "aligned31", "offset31"))
                for cols in GRAZE_SENS
            ),
            *((GRAZE_ROW, cols, ALL, ("aligned2", "aligned31")) for cols in GRAZE_SENS),
        ],
    },
    "zeno_time": {
        (2057, ZENO_FAILED): [(row, (), ALL, ("u4", "u31")) for row in ({}, {"T": 12.5})],
        (2057, ZENO_COLUMN): [(row, ("k",), ALL, ("u4", "u31")) for row in ({}, {"T": 12.5})],
    },
    "many_crossings": {
        (1799, ROW_MOVED): [
            (row, ("k",), ALL, ("aligned2", "aligned31"))
            for row in ({}, {"w": math.pi}, {"c": 0.5})
        ],
        (2080, READ_TWICE): [
            (row, MANY_COLS, ALL, F.ALL_GRIDS) for row in ({}, {"w": math.pi}, {"c": 0.5})
        ],
    },
    **{
        name: {
            (2081, DQ_STALL): [(row, DRAIN_COLS, ("1e-12",), F.ALL_GRIDS) for row in DRAIN_ROWS]
        }
        for name in ("clamp_pow", "abs_pow")
    },
    "log_surface": {
        (2055, LOG_RETURNED): [(row, (), ALL, F.ALL_GRIDS) for row in ({}, {"kd": 0.4})],
        (2055, LOG_SOLVER): [
            ({"kd": 0.4}, DRAIN_COLS, ALL, ("u4",)),
            (
                {"kd": 0.4},
                DRAIN_COLS,
                ("1e-06", "1e-08", "1e-12"),
                ("aligned2", "aligned31", "u31"),
            ),
        ],
    },
}


def _marked(case: Case) -> Case:
    table = MARKS.get(case.name)
    return F.with_marks(case, _known(case, table)) if table else case


CASES = tuple(_marked(c) for c in _CASES)
