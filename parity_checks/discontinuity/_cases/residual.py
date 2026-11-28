"""Residuals that read several species (issue #1915, phase 0 of #1781).

A switch whose surface reads more than one species: a weighted difference
``A - w*B`` (w moving B's scale a million either way against A's), the same surface
switching one of its own species' rates, a product ``A*B``, and a sum of five
species. Each species the surface reads decays at its own rate, so the crossing
time is a formula, or for the sum a root taken at 30 digits; the references are
``_closed_forms.residual_*``. A crossing on the state is located only to the
run's own accuracy, so the grids' hair is 1e-4 of t*, as ``step_state``'s.
"""

from __future__ import annotations

from _branchwise import Spec, Surface
from _case import Axes, Case, Judge, Switch, point
from _closed_forms import (
    SUM_SPECIES,
    residual_diff,
    residual_feedback,
    residual_product,
    residual_sum,
)

from _cases import _families as F
from _cases.pulse import _known
from _cases.step import STATE_GRIDS

NET = """\
begin parameters
{params}
end parameters
begin functions
{functions}
end functions
begin species
{species}
end species
begin reactions
{reactions}
end reactions
begin groups
{groups}
end groups
"""


def _net(params, functions, species, reactions, groups):
    def block(rows):
        return "\n".join(f"    {i} {r}" for i, r in enumerate(rows, 1))

    return NET.format(
        params=block(f"{k} {v!r}" for k, v in params.items()),
        functions=block(functions),
        species=block(species),
        reactions=block(reactions),
        groups=block(groups),
    )


#: The residuals' judge.
RESIDUAL_JUDGE = Judge(
    peak="window",
    converge=False,
    why=(
        "the switch is a crossing on the state, located only to the run's own accuracy, about "
        "rtol*g/|g'|, so a row on it reads columns that jump there at that distance into the far "
        "side; scaled by its samples alone, a column that decays past it would be judged against "
        "its tail. The convergence rows are off: at rtol 1e-12 they sit on the rule's threshold, "
        "changing outcome on 29 to 82 of 240 runs whose atol differed in its last digits "
        "(residual_diff's plain rows at ka = 1, residual_product's at k2 = 2); residual_sum's, "
        "which #2008 fails on every run, lie in groups its marks already hold. Every point outside "
        "the marks and _flips passes on every run, under 594 times its tolerance, 1.68 times "
        "under k: residual_sum's own row at rtol 1e-12, which #2008's plateau holds at 504 to "
        "594 on every run, unmarked. The other cases stay under 320"
    ),
)
#: What each mark fails with.
PLATEAU = (
    AssertionError,
    "#2008: the columns' jump at the crossing on the five species' sum stops converging; at rtol "
    "1e-12 dX/dkd5 is 1.75e3 to 6e4 times its tolerance. On some step sequences the row on the "
    "crossing also comes back short of its time (#1799), which the judge reports first",
)


def _case(name, model, params, switches, observe, reference, spec, rows, cols, slice_, note):
    return Case(
        name=name,
        family="residual",
        model=model,
        fmt="net",
        switches=switches,
        params=params,
        t_span=(0.0, 30.0),
        observe=observe,
        reference=reference,
        spec=spec,
        axes=Axes(params=rows, grids=STATE_GRIDS, sens=((), cols)),
        slice=slice_,
        judge=RESIDUAL_JUDGE,
        timeout=20.0,
        note=note,
    )


def _slice(cols, rows, swap=False):
    """Five points over every rtol, grid and column set. ``swap`` puts the
    rtol 1e-12 point on offset31 and the 1e-10 one on aligned31, for a case
    whose rows on the crossing at 1e-12 are flips (#1799's short row)."""
    a, b, c = rows
    on, off = (F.Aligned(31), STATE_GRIDS[-1]) if not swap else (STATE_GRIDS[-1], F.Aligned(31))
    return (
        point(1e-12, on, cols, **a),
        point(1e-10, off, cols, **b),
        point(1e-8, F.Aligned(2), cols, **c),
        point(1e-6, F.Uniform(31), cols),
        point(1e-12, F.Uniform(4), (), **b),
    )


# ── A weighted difference of two species ───────────────────────────────────

DIFF_PARAMS = {
    "ka": 0.3,
    "kb": 0.1,
    "w": 1.0,
    "k1": 0.5,
    "k2": 0.05,
    "a0": 10.0,
    "b0": 1.0,
    "k_clock": 2.0,
}
DIFF_COLS = ("ka", "kb", "w", "k1", "k2")
DIFF_ROWS = (
    {},  # t* = ln(10)/0.2 = 11.5
    {"w": 1e6, "b0": 1e-6},  # the same crossing, B a millionth of A's scale
    {"w": 1e-6, "b0": 1e6},  # and a million times it
    {"kb": 0.2},  # t* = 23.0
    {"ka": 1.0},  # t* = 2.56, early
    {"k2": 2.0},  # the rate steps up
)
DIFF = _net(
    DIFF_PARAMS,
    ["rate() if(Aobs>w*Bobs,k1,k2)"],
    ["T() 0", "A() a0", "B() b0", "X() 10", "Y() 0"],
    ["0 1 k_clock", "2 0 ka", "3 0 kb", "4 5 rate"],
    ["Aobs 2", "Bobs 3"],
)


def _xy_spec(params, surface, extra_rhs, x0):
    def rhs(x, s, t, p):
        flow = (p["k2"] + (p["k1"] - p["k2"]) * s[0]) * x["X()"]
        return {"T()": p["k_clock"], "X()": -flow, "Y()": flow, **extra_rhs(x, p)}

    states = ("T()", *x0, "X()", "Y()")
    return Spec(
        states=states,
        params=tuple(params),
        rhs=rhs,
        surfaces=(Surface("g", surface),),
        x0=lambda p: {"T()": 0, **{s: p[a] for s, a in x0.items()}, "X()": 10, "Y()": 0},
    )


DIFF_SPEC = _xy_spec(
    DIFF_PARAMS,
    lambda x, t, p: x["A()"] - p["w"] * x["B()"],
    lambda x, p: {"A()": -p["ka"] * x["A()"], "B()": -p["kb"] * x["B()"]},
    {"A()": "a0", "B()": "b0"},
)

# ── A product ───────────────────────────────────────────────────────────────

PRODUCT_PARAMS = {
    "ka": 0.06,
    "kb": 0.04,
    "th": 1.0,
    "k1": 0.5,
    "k2": 0.05,
    "a0": 10.0,
    "b0": 1.0,
    "k_clock": 2.0,
}
PRODUCT_COLS = ("ka", "kb", "th", "k1", "k2")
PRODUCT_ROWS = (
    {},  # t* = ln(10)/0.1 = 23.0
    {"th": 3.0},  # t* = 12.0
    {"ka": 0.2},  # t* = 9.6
    {"b0": 1e-6, "th": 1e-6},  # B and th a millionth of A's scale
    {"k2": 2.0},
)
PRODUCT = _net(
    PRODUCT_PARAMS,
    ["rate() if(Aobs*Bobs>th,k1,k2)"],
    ["T() 0", "A() a0", "B() b0", "X() 10", "Y() 0"],
    ["0 1 k_clock", "2 0 ka", "3 0 kb", "4 5 rate"],
    ["Aobs 2", "Bobs 3"],
)
PRODUCT_SPEC = _xy_spec(
    PRODUCT_PARAMS,
    lambda x, t, p: x["A()"] * x["B()"] - p["th"],
    lambda x, p: {"A()": -p["ka"] * x["A()"], "B()": -p["kb"] * x["B()"]},
    {"A()": "a0", "B()": "b0"},
)

# ── A sum of five species ───────────────────────────────────────────────────

SUM_PARAMS = {
    "th": 5.0,
    "k1": 0.5,
    "k2": 0.05,
    **{f"a{i}": a for i, a in zip(range(1, 6), (4.0, 3.0, 2.0, 1.0, 1.0), strict=True)},
    **{f"kd{i}": k for i, k in zip(range(1, 6), (0.02, 0.05, 0.1, 0.3, 1.0), strict=True)},
    "k_clock": 2.0,
}
SUM_COLS = ("th", "k1", "k2", "kd1", "kd5")
SUM_ROWS = (
    {},  # t* = 14.1
    {"th": 7.0},  # early
    {"th": 3.5},  # late
    {"kd1": 0.04},
    {"k2": 2.0},
)
SUM = _net(
    SUM_PARAMS,
    ["rate() if(Sobs>th,k1,k2)"],
    ["T() 0", *(f"A{i}() a{i}" for i in range(1, 6)), "X() 10", "Y() 0"],
    ["0 1 k_clock", *(f"{i + 1} 0 kd{i}" for i in range(1, 6)), "7 8 rate"],
    ["Sobs 2,3,4,5,6"],
)
SUM_SPEC = _xy_spec(
    SUM_PARAMS,
    lambda x, t, p: sum(x[s] for s in SUM_SPECIES) - p["th"],
    lambda x, p: {s: -p[k] * x[s] for s, (_, k) in SUM_SPECIES.items()},
    {s: a for s, (a, _) in SUM_SPECIES.items()},
)

# ── The surface switches one of its own species ─────────────────────────────

FEEDBACK_PARAMS = {
    "k1": 0.3,
    "k2": 0.5,
    "kb": 0.1,
    "w": 1.0,
    "a0": 10.0,
    "b0": 1.0,
    "k_clock": 2.0,
}
FEEDBACK_COLS = ("k1", "k2", "kb", "w")
FEEDBACK_ROWS = (
    {},  # t* = ln(10)/0.2 = 11.5
    {"w": 1e6, "b0": 1e-6},
    {"w": 1e-6, "b0": 1e6},
    {"k1": 1.0},  # t* = 2.56
    {"k2": 0.15},  # slower past it, still faster than B
)
FEEDBACK = _net(
    FEEDBACK_PARAMS,
    ["rA() if(Aobs>w*Bobs,k1,k2)"],
    ["T() 0", "A() a0", "B() b0"],
    ["0 1 k_clock", "2 0 rA", "3 0 kb"],
    ["Aobs 2", "Bobs 3"],
)
FEEDBACK_SPEC = Spec(
    states=("T()", "A()", "B()"),
    params=tuple(FEEDBACK_PARAMS),
    rhs=lambda x, s, t, p: {
        "T()": p["k_clock"],
        "A()": -(p["k2"] + (p["k1"] - p["k2"]) * s[0]) * x["A()"],
        "B()": -p["kb"] * x["B()"],
    },
    surfaces=(Surface("g", lambda x, t, p: x["A()"] - p["w"] * x["B()"]),),
    x0=lambda p: {"T()": 0, "A()": p["a0"], "B()": p["b0"]},
)

SWITCH = (Switch("g", "state", "jump"),)
XY = ("T()", "X()", "Y()")

CASES = (
    _case(
        "residual_diff",
        DIFF,
        DIFF_PARAMS,
        SWITCH,
        ("T()", "A()", "X()", "Y()"),
        residual_diff(),
        DIFF_SPEC,
        DIFF_ROWS,
        DIFF_COLS,
        _slice(DIFF_COLS, ({"w": 1e6, "b0": 1e-6}, {"w": 1e-6, "b0": 1e6}, {"ka": 1.0})),
        (
            "A and B decay apart and X -> Y switches its rate where A falls through w*B. The rows "
            "move the crossing early and late, and w moves B a million either way against A, so "
            "the surface's two species differ by 1e6 in scale. Every point passes on every run."
        ),
    ),
    _case(
        "residual_product",
        PRODUCT,
        PRODUCT_PARAMS,
        SWITCH,
        ("T()", "A()", "B()", "X()", "Y()"),
        residual_product(),
        PRODUCT_SPEC,
        PRODUCT_ROWS,
        PRODUCT_COLS,
        _slice(PRODUCT_COLS, ({"b0": 1e-6, "th": 1e-6}, {"th": 3.0}, {"ka": 0.2}), swap=True),
        (
            "A and B decay apart and X -> Y switches where A*B falls through th, a surface whose "
            "gradient (B, A) reads both species. Its rows on the crossing at rtol 1e-12 come back "
            "short (#1799) on about one run in four, and are left out; every other point passes."
        ),
    ),
    _case(
        "residual_sum",
        SUM,
        SUM_PARAMS,
        SWITCH,
        ("T()", "A1()", "A5()", "X()", "Y()"),
        residual_sum(),
        SUM_SPEC,
        SUM_ROWS,
        SUM_COLS,
        _slice(SUM_COLS, ({"th": 7.0}, {"th": 3.5}, {"kd1": 0.04})),
        (
            "Five species decay apart and X -> Y switches where their sum falls through th, its "
            "crossing a root at 30 digits. At rtol 1e-12 a column's jump at the crossing stops "
            "converging (#2008): dX/dkd5 fails at the early crossing (th = 7) and at kd1 = 0.04, "
            "and holds the default row at 0.5 to 0.6 of k."
        ),
    ),
    _case(
        "residual_feedback",
        FEEDBACK,
        FEEDBACK_PARAMS,
        SWITCH,
        ("T()", "A()"),
        residual_feedback(),
        FEEDBACK_SPEC,
        FEEDBACK_ROWS,
        FEEDBACK_COLS,
        _slice(FEEDBACK_COLS, ({"w": 1e6, "b0": 1e-6}, {"w": 1e-6, "b0": 1e6}, {"k1": 1.0})),
        (
            "A switches its own decay rate where it falls through w*B, B decaying at kb: the "
            "surface reads the species the switch moves. Every point passes on every run but one, "
            "left out, that came within 2 times of the allowance from a low median."
        ),
    ),
)

_SUM_MARKS = {
    (2008, PLATEAU): [
        ({"th": 7.0}, SUM_COLS, ("1e-12",), F.ALL_GRIDS),
        ({"kd1": 0.04}, SUM_COLS, ("1e-12",), F.ALL_GRIDS),
        ({"k2": 2.0}, SUM_COLS, ("1e-12",), ("offset31",)),
    ],
}
CASES = tuple(
    F.with_marks(c, _known(c, _SUM_MARKS)) if c.name == "residual_sum" else c for c in CASES
)
