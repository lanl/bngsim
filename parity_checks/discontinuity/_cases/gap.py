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
from _case import Aligned, Axes, Case, Offset, Switch, Uniform, point
from _closed_forms import (
    graze_exact,
    graze_window,
    log_drain,
    periodic_crossings,
    sqrt_drain,
    zeno_time,
)

GRIDS = (Uniform(4), Uniform(31), Aligned(2), Aligned(31), Offset(31))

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

ZENO_SPEC = Spec(
    states=("Y()",),
    params=("T", "k"),
    rhs=lambda x, s, t, p: {"Y()": p["k"] * s[0]},
    surfaces=(Surface("sin", lambda x, t, p: sp.sin(1 / (p["T"] - t))),),
    x0=lambda p: {"Y()": 0},
)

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

#: Each drain's rate law, the flow its spec writes, and its switch. A spec's
#: flow is read on both sides of the surface, so a branch's own expression is
#: written through ``Abs`` (s is 0 on the side where it is not read).
DRAIN_LAWS = {
    "guard_sqrt": ("if(Xobs>0,Xobs^0.5,0)", lambda X, s: s * sp.sqrt(sp.Abs(X)), "bend"),
    "clamp_sqrt": ("sqrt(max(Xobs,0))", lambda X, s: s * sp.sqrt(sp.Abs(X)), "bend"),
    "abs_sqrt": ("sqrt(abs(Xobs))", lambda X, s: sp.sqrt(s * X + (1 - s) * (-X)), "bend"),
    "log_surface": ("if(Xobs>0,log(Xobs),0)", lambda X, s: s * sp.log(sp.Abs(X)), "jump"),
}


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


def _drain(name: str) -> Case:
    law, _, effect = DRAIN_LAWS[name]
    spec = _drain_spec(name)
    if name == "log_surface":
        reference = log_drain()
        note = (
            "log(X) is not finite on its own surface, so evaluating the branch there "
            "cannot help: a run whose window reaches t* = x0/kd owes D8's refusal by "
            "name, and one whose X stays above 0 owes its value."
        )
    else:
        reference = sqrt_drain(name.split("_")[0])
        note = (
            f"{law}: finite on its own side of X = 0 and not past it (D8). Under G1 the "
            "old branch holds past the crossing, so a run must not read it there."
        )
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
        spec=spec,
        axes=Axes(params=DRAIN_ROWS, grids=GRIDS, sens=((), DRAIN_COLS)),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), DRAIN_COLS),
            point(1e-10, Aligned(2), DRAIN_COLS, kd=0.4),
            point(1e-12, Aligned(31), ()),
            point(1e-8, Offset(31), DRAIN_COLS, kd=0.2),
        ),
        timeout=20.0,
        note=note,
    )


CASES = (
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
                {"c": 6.24},  # at 24 and 26: |X'| = 0.02, close to a graze
                {"c": 6.3},  # above the peak of 6.25: no crossing
            ),
            grids=GRIDS,
            sens=((), GRAZE_COLS),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Aligned(31), GRAZE_COLS),
            point(1e-10, Aligned(2), GRAZE_COLS, c=6.24),
            point(1e-12, Uniform(31), ()),
            point(1e-8, Offset(31), GRAZE_COLS, c=6.3),
        ),
        note=(
            "A state that rises to a peak of a*T^2/2 = 6.25 and falls: crossed twice "
            "below it, nearly grazed at c = 6.24, and missed above it (G5)."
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
            point(1e-8, Offset(31), GRAZE_COLS),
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
            "solver.chattering."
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
            sens=((), MANY_COLS),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), MANY_COLS),
            point(1e-10, Aligned(2), MANY_COLS, w=math.pi),
            point(1e-12, Aligned(31), ()),
            point(1e-8, Offset(31), MANY_COLS, c=0.5),
        ),
        timeout=30.0,
        note=(
            "A switch on a clock's state, cos(w*X) > c, crossed 300 times over the "
            "window, evenly: G10's guard against Zeno behaviour must not trip on it, and "
            "each crossing's column jump adds up. X is a clock, which BDF integrates "
            "exactly, so 300 restarts cannot move the crossings."
        ),
    ),
    *(_drain(n) for n in DRAIN_LAWS),
)
