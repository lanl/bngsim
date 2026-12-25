"""Slides along a surface (issue #1915, phase 0 of #1781; the #926, #1331,
#1452 and #1634 line).

Where the flows on both sides of a surface point into it, the state slides along
it on Filippov's blend of the two, which keeps it on the surface. Each case's
closed form is that sliding solution written by hand: #926's constant level,
#1331's lines, exit and curve (its reversing flow, chained slides and product
threshold have no case yet), and #1634's pair. Each slide on one surface is also checked against its
spec integrated branch by branch with Filippov's rule (``Branchwise(slides=True)``).
A quantity that reads the switch's branch on a slide reads Filippov's weight.

A sensitivity run of a slide may refuse its columns by name, which #1781 lets an
engine do (``Permitted``); it is refused today. Where it answers, it is judged.

Two slides at once (``slide_pair``) leave each weight fixed by its own slide
here, so their species have a closed form too; it is swept as plain runs only,
as its columns' closed form is not written.
``slide_pair_joint`` is the one case with no reference: a species reads both
slides' joint branch, whose weight Filippov's rule does not fix. It checks the
other species exactly, that species inside the band Filippov's set allows, and
that a run with columns refuses them.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from _branchwise import Spec, Surface
from _case import Axes, Case, Judge, Switch, point
from _closed_forms import slide_constant, slide_curved, slide_exit, slide_line, slide_pair
from _reference import Invariant, NoReference, Permitted

from _cases import _families as F
from _cases.pulse import _known
from _cases.residual import _net
from _cases.step import STATE_GRIDS

#: The refusal a sensitivity run of a slide gives today: bngsim's, for a state
#: held on a switch's surface with the flows on both sides into it.
SLIDE_REFUSAL = "SensitivityRefusedDuringRunError"

#: The code of the refusal a plain run owes where a rate reads two slides' joint
#: branch (contract D5).
JOINT_SLIDE_CODE = "solver.slide_not_unique"

SLIDE_JUDGE = Judge(
    peak="window",
    why=(
        "the slide's entry and exit are crossings on the state, located only to the run's own "
        "accuracy, about rtol*X/|X'|, so a row on one reads columns that jump there at that "
        "distance into the far side"
    ),
)


def _sliding(cf, t_end: float = 30.0):
    """``cf`` with a refusal of its columns permitted once the slide begins."""

    def permits(p, sens):
        if sens and cf.crossings(p, (0.0, t_end)):
            return Permitted(
                "a slide, whose columns #1781 lets an engine refuse by name",
                SLIDE_REFUSAL,
                match="held on the surface of a state-dependent rate-law switch",
            )
        return None

    return dataclasses.replace(cf, permits=permits)


#: The run budget of a case none of whose plain runs slides today: they chatter
#: for millions of steps (#2021, #2023, #1634) and would hold a nightly worker
#: for minutes; at rtol 1e-6 a few reach a right answer in 3 to 5 s on an M4
#: Max. The cases whose slides bngsim takes keep 20 s: such a run takes under
#: 0.01 s at most step sequences, but 3 to 6 s where its analytical-Jacobian
#: attempt fails first (#2026), and up to 1.8 s where it chatters (#2030). The
#: budget covers the run, not the compile.
CHATTER_TIMEOUT = 1.0
#: The grids of a case none of whose plain runs slides today.
CHATTER_GRIDS = (F.Uniform(4), F.Uniform(31))

#: Each case's spec, for the branch-by-branch check (``Branchwise(slides=True)``)
#: in the suite's tests. The cases carry none themselves: the spec check reads
#: the states a plain run passes through, and on a slide the state sits on the
#: surface and never visits its far side, so the check could not compare both
#: flows there. Their passing points stand in, as for #1913's event cases.
SPECS: dict = {}


def _case(
    name,
    model,
    fmt,
    params,
    switches,
    observe,
    reference,
    spec,
    rows,
    cols,
    slice_,
    note,
    grids=STATE_GRIDS,
    judge=SLIDE_JUDGE,
    timeout=20.0,
):
    if spec is not None:
        SPECS[name] = spec
    return Case(
        name=name,
        family="slide",
        model=model,
        fmt=fmt,
        switches=switches,
        params=params,
        t_span=(0.0, 30.0),
        observe=observe,
        reference=reference,
        axes=Axes(params=rows, grids=grids, sens=((), cols) if cols else ((),)),
        slice=slice_,
        judge=judge,
        timeout=timeout,
        note=note,
    )


def _chatter_slice(cols, *rows):
    """A chattering case's slice: its refusals at three tolerances, and one
    plain run, marked, that spends the whole budget."""
    a, b, c = rows
    return (
        point(1e-12, F.Uniform(31), cols, **a),
        point(1e-10, F.Uniform(4), cols, **b),
        point(1e-8, F.Uniform(31), cols, **c),
        point(1e-6, F.Uniform(4), ()),
    )


def _slice(cols, *rows):
    """Five points over every rtol, grid and column set. The plain run is on the
    second row at rtol 1e-10: at 1e-12 a single slide's plain run gives out on
    rare step sequences (#2022, and once in 2,500 on slide_exit)."""
    a, b, c = rows
    pts = [
        point(1e-12, F.Aligned(31), cols, **a),
        point(1e-10, STATE_GRIDS[-1], cols, **b),
        point(1e-8, F.Aligned(2), cols, **c),
        point(1e-6, F.Uniform(31), cols),
        point(1e-10, F.Uniform(4), (), **b),
    ]
    return tuple(pts)


# ── #926: a constant level ─────────────────────────────────────────────────

CONSTANT_PARAMS = {"amp": 2.0, "dn": 1.0, "lv": 1.0, "kc": 2.0}
CONSTANT = _net(
    CONSTANT_PARAMS,
    ["f() if(Sobs<lv,amp,-dn)", "fy() if(Sobs<lv,1,0)"],
    ["T() 0", "S() 0", "Y() 0"],
    ["0 1 kc", "0 2 f", "0 3 fy"],
    ["Sobs 2"],
)
CONSTANT_SPEC = Spec(
    states=("T()", "S()", "Y()"),
    params=tuple(CONSTANT_PARAMS),
    rhs=lambda x, s, t, p: {
        "T()": p["kc"],
        "S()": p["amp"] * (1 - s[0]) - p["dn"] * s[0],
        "Y()": 1 - s[0],
    },
    surfaces=(Surface("S<lv", lambda x, t, p: x["S()"] - p["lv"]),),
    x0=lambda p: {"T()": 0, "S()": 0, "Y()": 0},
)
CONSTANT_ROWS = (
    {},  # reaches 1 at 0.5, then slides with weight 1/3 below
    {"amp": 0.5},  # at 2.0
    {"dn": 3.0},  # weight 3/5
    {"lv": 12.5},  # at 6.25
    {"amp": 0.04},  # at 25, on a grid point
    {"amp": 0.0394},  # at 25.38, between them
)
CONSTANT_COLS = ("amp", "dn", "lv")

# ── #1331: a line, a species or a time threshold ────────────────────────────

LINE_PARAMS = {"c": 0.5, "b": 2.0, "k": 0.2, "x0": 1.0, "y0": 5.0, "kc": 2.0}
LINE_ROWS = (
    {},  # X catches the rising Y at 2.67 and slides on it
    {"c": -0.1, "k": 0.04},  # a falling Y: the slide ends at 25, X = 2.5
    {"c": -0.05, "k": 0.02},  # ends at 50: past the window
    {"b": 8.0},  # catches at 0.53
    {"x0": 4.9},  # catches at 0.067
)
LINE_COLS = ("c", "b", "k")
SPECIES = _net(
    LINE_PARAMS,
    ["fx() if(Xobs>Yobs,-k*Xobs,b)", "fyr() c"],
    ["T() 0", "X() x0", "Y() y0"],
    ["0 1 kc", "0 2 fx", "0 3 fyr"],
    ["Xobs 2", "Yobs 3"],
)
SPECIES_SPEC = Spec(
    states=("T()", "X()", "Y()"),
    params=tuple(LINE_PARAMS),
    rhs=lambda x, s, t, p: {
        "T()": p["kc"],
        "X()": p["b"] * (1 - s[0]) - p["k"] * x["X()"] * s[0],
        "Y()": p["c"],
    },
    surfaces=(Surface("X>Y", lambda x, t, p: x["X()"] - x["Y()"]),),
    x0=lambda p: {"T()": 0, "X()": p["x0"], "Y()": p["y0"]},
)
SPECIES_ANT = """\
species T, X, Y; T = 0; X = x0; Y = y0
c = 0.5; b = 2; k = 0.2; x0 = 1; y0 = 5; kc = 2
J0: -> T; kc
J1: -> X; piecewise(-k*X, X > Y, b)
J2: -> Y; c
"""
TIME_PARAMS = {"a": 5.0, "c": 0.5, "b": 2.0, "k": 0.2, "x0": 1.0, "kc": 2.0}
TIME = _net(
    TIME_PARAMS,
    ["fx() if(Xobs>a+c*time(),-k*Xobs,b)"],
    ["T() 0", "X() x0"],
    ["0 1 kc", "0 2 fx"],
    ["Xobs 2"],
)
TIME_SPEC = Spec(
    states=("T()", "X()"),
    params=tuple(TIME_PARAMS),
    rhs=lambda x, s, t, p: {"T()": p["kc"], "X()": p["b"] * (1 - s[0]) - p["k"] * x["X()"] * s[0]},
    surfaces=(Surface("X>a+c*t", lambda x, t, p: x["X()"] - p["a"] - p["c"] * t),),
    x0=lambda p: {"T()": 0, "X()": p["x0"]},
)

# ── #1331: the lower flow runs out ─────────────────────────────────────────

EXIT_PARAMS = {"k": 0.2, "p1": 1.0, "p2": 0.05, "cY": 0.5, "x0": 4.0, "y0": 5.0, "kc": 2.0}
EXIT = _net(
    EXIT_PARAMS,
    ["fx() if(Xobs>Yobs,-k*Xobs,p1-p2*time())", "fyr() cY"],
    ["T() 0", "X() x0", "Y() y0"],
    ["0 1 kc", "0 2 fx", "0 3 fyr"],
    ["Xobs 2", "Yobs 3"],
)
EXIT_SPEC = Spec(
    states=("T()", "X()", "Y()"),
    params=tuple(EXIT_PARAMS),
    rhs=lambda x, s, t, p: {
        "T()": p["kc"],
        "X()": (p["p1"] - p["p2"] * t) * (1 - s[0]) - p["k"] * x["X()"] * s[0],
        "Y()": p["cY"],
    },
    surfaces=(Surface("X>Y", lambda x, t, p: x["X()"] - x["Y()"]),),
    x0=lambda p: {"T()": 0, "X()": p["x0"], "Y()": p["y0"]},
)
EXIT_ROWS = (
    {},  # catches at 2.25, slides to 10, leaves downward
    {"p2": 0.02},  # slides to 25
    {"p1": 1.5, "p2": 0.04},  # to 25 too, from a faster start
    {"cY": 0.2},  # to 16
)
EXIT_COLS = ("p1", "p2", "cY", "k")

# ── #1331: a curved threshold ──────────────────────────────────────────────

CURVED_PARAMS = {"k": 0.2, "b": 2.0, "cY": 0.5, "q": 5.0, "x0": 0.1, "y0": 2.0, "kc": 2.0}
CURVED = _net(
    CURVED_PARAMS,
    ["fx() if(Xobs>Yobs^2/q,-k*Xobs,b)", "fyr() cY"],
    ["T() 0", "X() x0", "Y() y0"],
    ["0 1 kc", "0 2 fx", "0 3 fyr"],
    ["Xobs 2", "Yobs 3"],
)
CURVED_SPEC = Spec(
    states=("T()", "X()", "Y()"),
    params=tuple(CURVED_PARAMS),
    rhs=lambda x, s, t, p: {
        "T()": p["kc"],
        "X()": p["b"] * (1 - s[0]) - p["k"] * x["X()"] * s[0],
        "Y()": p["cY"],
    },
    surfaces=(Surface("X>Y^2/q", lambda x, t, p: x["X()"] - x["Y()"] ** 2 / p["q"]),),
    x0=lambda p: {"T()": 0, "X()": p["x0"], "Y()": p["y0"]},
)
CURVED_ROWS = (
    {},  # catches at 0.44, slides to 16 where b = 2*Y*cY/q, leaves downward
    {"b": 3.0},  # slides to 26
    {"q": 8.0},  # catches later, slides to 28
    {"cY": 0.4},
)
CURVED_COLS = ("b", "cY", "q", "k")

# ── #1634: two slides that act on each other ───────────────────────────────

PAIR_PARAMS = {"up1": 2.0, "dn1": 1.0, "up2": 1.0, "dn2": 3.0, "k12": 0.5}


def _pair_net(y2_law: str) -> str:
    return _net(
        PAIR_PARAMS,
        [
            "f1() if(S1obs<1,up1,-dn1)",
            "r1() if(S1obs<1,1,0)",
            "f2() if(S2obs<2,up2,-dn2)+k12*if(S1obs<1,1,-1)",
            f"r2() {y2_law}",
        ],
        ["S1() 0", "Y1() 0", "S2() 0", "Y2() 0"],
        ["0 1 f1", "0 2 r1", "0 3 f2", "0 4 r2"],
        ["S1obs 1", "S2obs 3"],
    )


PAIR_ROWS = (
    {},  # #1634's own: Y1(10) = 3.6667, Y2(10) = 8.3333
    {"k12": 0.25},
    {"dn1": 2.0},
    {"up2": 2.0, "dn2": 1.5},
)


def _joint_band(times, species, p):
    """Y2 inside Filippov's set: once both slide, Y2 grows at the weight of the
    joint branch S1 < 1 and S2 < 2, which only their marginals bound:
    max(0, w1 + w2 - 1) <= w12 <= min(w1, w2). Before then, its own branch."""
    t1, w1, t2, w2, _, _ = _PAIR_PARTS(p)
    y2 = species["Y2()"]
    y_t2 = t1 + w1 * (t2 - t1)  # S2 < 2 throughout, S1 below with weight w1 from t1
    lo = np.where(
        times > t2,
        y_t2 + max(0.0, w1 + w2 - 1) * (times - t2),
        np.where(times > t1, t1 + w1 * (times - t1), times),
    )
    hi = np.where(times > t2, y_t2 + min(w1, w2) * (times - t2), lo)
    return np.maximum(np.maximum(lo - y2, y2 - hi), 0.0), 10.0


def _PAIR_PARTS(p):
    up1, dn1, up2, dn2, k12 = (p[q] for q in ("up1", "dn1", "up2", "dn2", "k12"))
    t1, w1 = 1 / up1, dn1 / (up1 + dn1)
    rb, rd = up2 + k12, up2 + k12 * (2 * w1 - 1)
    t2 = t1 + (2 - rb * t1) / rd
    w2 = (dn2 - k12 * (2 * w1 - 1)) / (up2 + dn2)
    return t1, w1, t2, w2, rb, rd


def _exact_species(name):
    def fn(times, species, p):
        x, _ = slide_pair().fn(dict(p), np.asarray(times, float), "right")
        return species[name] - x[name], 10.0

    return Invariant(f"{name} as Filippov's rule fixes it", fn)


CASES = (
    _case(
        "slide_constant",
        CONSTANT,
        "net",
        CONSTANT_PARAMS,
        (Switch("S<lv", "state", "jump"),),
        ("T()", "S()", "Y()"),
        _sliding(slide_constant()),
        CONSTANT_SPEC,
        CONSTANT_ROWS,
        CONSTANT_COLS,
        _slice(CONSTANT_COLS, {"amp": 0.04}, {"dn": 3.0}, {"amp": 0.0394}),
        "#926: S rises at amp to lv and slides there; Y, which reads the branch, grows at "
        "Filippov's weight of the lower side, dn/(amp + dn).",
    ),
    _case(
        "slide_species",
        SPECIES,
        "net",
        LINE_PARAMS,
        (Switch("X>Y", "state", "jump"),),
        ("T()", "X()", "Y()"),
        _sliding(slide_line("species")),
        SPECIES_SPEC,
        LINE_ROWS,
        LINE_COLS,
        _slice(LINE_COLS, {"c": -0.1, "k": 0.04}, {"b": 8.0}, {"x0": 4.9}),
        "#1331: X rises at b under a species Y = y0 + c*t, catches it and slides on it; on a "
        "falling Y the slide ends where -k*X = c and X decays above it.",
    ),
    _case(
        "slide_species_sbml",
        SPECIES_ANT,
        "antimony",
        LINE_PARAMS,
        (Switch("X>Y", "state", "jump"),),
        ("T", "X", "Y"),
        _sliding(slide_line("species", "")),
        Spec(
            states=("T", "X", "Y"),
            params=tuple(LINE_PARAMS),
            rhs=lambda x, s, t, p: {
                "T": p["kc"],
                "X": p["b"] * (1 - s[0]) - p["k"] * x["X"] * s[0],
                "Y": p["c"],
            },
            surfaces=(Surface("X>Y", lambda x, t, p: x["X"] - x["Y"]),),
            x0=lambda p: {"T": 0, "X": p["x0"], "Y": p["y0"]},
        ),
        LINE_ROWS,
        LINE_COLS,
        _chatter_slice(LINE_COLS, {"c": -0.1, "k": 0.04}, {"b": 8.0}, {"x0": 4.9}),
        "slide_species in Antimony: #1331 found the SBML loader reads such a threshold as a "
        "discontinuity trigger, not a state switch, so a plain run takes another path. Swept on "
        "two grids while every plain run chatters (#2023): the others add only refusals.",
        grids=CHATTER_GRIDS,
        timeout=CHATTER_TIMEOUT,
    ),
    _case(
        "slide_time",
        TIME,
        "net",
        TIME_PARAMS,
        (Switch("X>a+c*t", "state", "jump"),),
        ("T()", "X()"),
        _sliding(slide_line("time")),
        TIME_SPEC,
        LINE_ROWS,
        (*LINE_COLS, "a"),
        _slice((*LINE_COLS, "a"), {"c": -0.1, "k": 0.04}, {"b": 8.0}, {"x0": 4.9}),
        "#1331: the same line on time, a + c*t: the surface reads the state and time.",
    ),
    _case(
        "slide_exit",
        EXIT,
        "net",
        EXIT_PARAMS,
        (Switch("X>Y", "state", "jump"),),
        ("T()", "X()", "Y()"),
        _sliding(slide_exit()),
        EXIT_SPEC,
        EXIT_ROWS,
        EXIT_COLS,
        _slice(EXIT_COLS, {"p2": 0.02}, {"cY": 0.2}, {"p1": 1.5, "p2": 0.04}),
        "#1331: X slides on Y while its lower flow p1 - p2*t outruns Y's, and leaves it "
        "downward where that flow runs out, at (p1 - cY)/p2.",
    ),
    _case(
        "slide_curved",
        CURVED,
        "net",
        CURVED_PARAMS,
        (Switch("X>Y^2/q", "state", "jump"),),
        ("T()", "X()", "Y()"),
        _sliding(slide_curved()),
        CURVED_SPEC,
        CURVED_ROWS,
        CURVED_COLS,
        _chatter_slice(CURVED_COLS, {"b": 3.0}, {"q": 8.0}, {"cY": 0.4}),
        "#1331: X slides on the curve Y^2/q, whose gradient reads Y, until b no longer "
        "outruns its slope. Swept on two grids while every plain run chatters (#2021): the "
        "others add only refusals.",
        grids=CHATTER_GRIDS,
        timeout=CHATTER_TIMEOUT,
    ),
    _case(
        "slide_pair",
        _pair_net("if(S2obs<2,1,0)"),
        "net",
        PAIR_PARAMS,
        (Switch("S1<1", "state", "jump"), Switch("S2<2", "state", "jump")),
        ("S1()", "Y1()", "S2()", "Y2()"),
        slide_pair(),
        None,
        PAIR_ROWS,
        None,
        (
            point(1e-10, F.Uniform(31), ()),
            point(1e-6, F.Uniform(4), (), k12=0.25),
            point(1e-8, F.Uniform(31), (), dn1=2.0),
            point(1e-12, F.Uniform(4), (), up2=2.0, dn2=1.5),
        ),
        "#1634: S1 slides at 1 and its switch moves S2's rate, which then slides at 2. Each "
        "weight is fixed by its own slide, as each flow is a sum of terms in one branch alone.",
        grids=CHATTER_GRIDS,
        timeout=CHATTER_TIMEOUT,
        judge=Judge(),
    ),
    _case(
        "slide_pair_joint",
        _pair_net("if(S1obs<1&&S2obs<2,1,0)"),
        "net",
        PAIR_PARAMS,
        (Switch("S1<1", "state", "jump"), Switch("S2<2", "state", "jump")),
        ("S1()", "Y1()", "S2()", "Y2()"),
        NoReference(
            why=(
                "once both slide, Y2 reads their joint branch, whose Filippov weight only the two "
                "marginals bound, so Y2 and its columns have no single value; S1, S2 and Y1 do, "
                "but a run returns every species and its columns, so a run is owed a refusal"
            ),
            invariants=(
                *(_exact_species(n) for n in ("S1()", "S2()", "Y1()")),
                Invariant("Y2 inside Filippov's band", _joint_band),
            ),
            expect_refusal="SimulationError",
            refusal_code=JOINT_SLIDE_CODE,
            columns_refusal=SLIDE_REFUSAL,
        ),
        None,
        PAIR_ROWS,
        ("up1", "dn1"),
        (
            point(1e-10, F.Uniform(31), ("up1", "dn1")),
            point(1e-6, F.Uniform(4), (), k12=0.25),
            point(1e-8, F.Uniform(31), ("up1", "dn1"), up2=2.0, dn2=1.5),
            point(1e-12, F.Uniform(4), ("up1", "dn1"), dn1=2.0),
        ),
        "slide_pair with Y2 read through the joint branch S1 < 1 && S2 < 2, which Filippov's rule "
        "leaves open: a run is owed a refusal by name (contract D5).",
        grids=CHATTER_GRIDS,
        timeout=CHATTER_TIMEOUT,
        judge=Judge(),
    ),
)

#: What each mark fails with.
SBML_CHATTER = (
    "SimulationTimeout",
    "#2023: an SBML threshold over state never slides in a plain run; the run chatters past "
    "the case's 1 s budget (at rtol 1e-6 some rows finish right in 3 to 5 s on an M4 Max)",
)
CURVED_CHATTER = (
    "SimulationTimeout",
    "#2021: a slide along a curved surface chatters instead of sliding, past the case's 1 s "
    "budget (at rtol 1e-6 some rows finish right in 3 to 5 s on an M4 Max)",
)
PAIR_CHATTER = (
    "SimulationTimeout",
    "#1634: two slides that act on each other chatter, past the case's 1 s budget",
)
ALL = tuple(F.RTOL_LABELS)
_MARKS = {
    "slide_species_sbml": {
        (2023, SBML_CHATTER): [
            (row, (), ALL, ("u4", "u31"))
            for row in (
                {},
                {"b": 8.0},
                {"c": -0.1, "k": 0.04},
                {"c": -0.05, "k": 0.02},
                {"x0": 4.9},
            )
        ],
    },
    "slide_curved": {
        (2021, CURVED_CHATTER): [
            (row, (), ("1e-06", "1e-08", "1e-10"), ("u4", "u31")) for row in CURVED_ROWS
        ],
    },
    "slide_pair": {(1634, PAIR_CHATTER): [(row, (), ALL, ("u4", "u31")) for row in PAIR_ROWS]},
    "slide_pair_joint": {
        (1634, PAIR_CHATTER): [(row, (), ALL, ("u4", "u31")) for row in PAIR_ROWS]
    },
}
CASES = tuple(F.with_marks(c, _known(c, _MARKS[c.name])) if c.name in _MARKS else c for c in CASES)
