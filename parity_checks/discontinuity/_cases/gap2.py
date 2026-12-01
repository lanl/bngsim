"""The integrator contract's gaps (issue #2046, phase 3.1 of #1781), part 2:
a state on its surface at the start or after an event (G9, D13), two switches
located together (G9), time conditions with no closed form (D11), a state
switch on one instant with an event or a time switch (G7: #945's and #946's
shapes), and a periodic condition on a clock and ``floor`` and ``%`` of a
state (G2).

The contract (``docs/development/integrator-contract.md``) lists guarantees no
case checked; each case here checks one, against a closed form or an owed
refusal, before phase 3's engine relies on it."""

from __future__ import annotations

import math

import sympy as sp
from _branchwise import Spec, Surface
from _case import Aligned, Axes, Case, Offset, Switch, Uniform, point
from _closed_forms import (
    floor_state,
    joint_pair,
    kepler_time,
    mod_state,
    periodic_clock,
    quasi_time,
    state_event_tie,
    state_time,
    surface_event,
    surface_start,
)

from _cases import _families as F
from _cases.pulse import _known

#: A state crossing is located only to the run's own accuracy: its offset grid
#: takes step.py's hair of 1e-4 of t*. The time crossings take Offset's default.
STATE_OFFSET = Offset(31, shift=1e-4)
STATE_GRIDS = (Uniform(4), Uniform(31), Aligned(2), STATE_OFFSET)
TIME_GRIDS = (Uniform(4), Uniform(31), Aligned(2), Offset(31))

# ── G9: a state on its surface, at the start and after an event ────────────
#
# X' = if(X > th, a, b) and Y' = if(X > th, k1, k0). On the surface the
# condition as written is false, so W is b's branch and O is a's; each row puts
# (a, b) in one of G9's kinds (``_closed_forms.g9_kind``).

SURFACE_NET = """\
begin parameters
    1 th 5.0
    2 x0 5.0
    3 a 2.0
    4 b 1.0
    5 k0 0.1
    6 k1 1.0
end parameters
begin functions
    1 xr() if(Xobs>th,a,b)
    2 yr() if(Xobs>th,k1,k0)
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

SURFACE_SPEC = Spec(
    states=("X()", "Y()"),
    params=("th", "x0", "a", "b", "k0", "k1"),
    rhs=lambda x, s, t, p: {
        "X()": p["b"] + (p["a"] - p["b"]) * s[0],
        "Y()": p["k0"] + (p["k1"] - p["k0"]) * s[0],
    },
    surfaces=(Surface("X>th", lambda x, t, p: x["X()"] - p["th"]),),
    x0=lambda p: {"X()": p["x0"], "Y()": 0},
)

#: G9's six kinds on the surface (a, b). Each case adds a row that reaches the
#: surface from below instead and crosses it, a control of its closed form.
G9_ROWS = (
    {},  # 1 cross: b = 1 carries X to O's side, a = 2 on into it
    {"a": -3.0},  # 2 slide: a points back into the surface; Filippov's weight on O is 1/4
    {"a": 0.0},  # 3 parked on O's branch
    {"a": -2.0, "b": -1.0},  # 4 W's flow carries it off on W's side
    {"a": -1.0, "b": 0.0},  # 5 parked on W's branch
    {"a": 1.0, "b": -1.0},  # 6 D13: both flows carry it away, W decides
    {"a": 1.0, "b": 0.0},  # 6 D13: W's flow holds it, O's carries it away
)

SURFACE_EVENT = """\
species X, Y; X = 1; Y = 0
th = 5; a = 2; b = 1; k0 = 0.1; k1 = 1; te = 1.37; xr = 5
J0: -> X; piecewise(a, X > th, b)
J1: -> Y; piecewise(k1, X > th, k0)
E1: at (time >= te): X = xr
"""

#: A plain run of a slide that an event lands the state on chatters on main
#: until its budget runs out; every other run of the case takes under 0.1 s.
SURFACE_TIMEOUT = 2.0

# ── G9: two switches located together ───────────────────────────────────────

JOINT_NET = """\
begin parameters
    1 c1 1.37
    2 c2 1.37
    3 p -2.0
    4 q 0.5
end parameters
begin functions
    1 xr() if(Zobs>c2,p,1)
    2 zr() if(Xobs>c1,q,1)
end functions
begin species
    1 X() 0
    2 Z() 0
end species
begin reactions
    1 0 1 xr
    2 0 2 zr
end reactions
begin groups
    1 Xobs 1
    2 Zobs 2
end groups
"""

JOINT_SPEC = Spec(
    states=("X()", "Z()"),
    params=("c1", "c2", "p", "q"),
    rhs=lambda x, s, t, p: {
        "X()": 1 + (p["p"] - 1) * s[1],
        "Z()": 1 + (p["q"] - 1) * s[0],
    },
    surfaces=(
        Surface("X>c1", lambda x, t, p: x["X()"] - p["c1"]),
        Surface("Z>c2", lambda x, t, p: x["Z()"] - p["c2"]),
    ),
    x0=lambda p: {"X()": 0, "Z()": 0},
)

# ── D11: time conditions with no closed form ───────────────────────────────

KEPLER_NET = """\
begin parameters
    1 e 0.5
    2 M 10.0
    3 k0 0.1
    4 k1 1.0
end parameters
begin functions
    1 rate() if(time()-e*sin(time())>M,k1,k0)
end functions
begin species
    1 X() 10
    2 Y() 0
end species
begin reactions
    1 1 2 rate
end reactions
"""

QUASI_NET = """\
begin parameters
    1 c 0.8
    2 w 1.4142135623730951
    3 k0 0.1
    4 k1 1.0
end parameters
begin functions
    1 rate() if(sin(time())+sin(w*time())>c,k1,k0)
end functions
begin species
    1 X() 10
    2 Y() 0
end species
begin reactions
    1 1 2 rate
end reactions
"""


def _drain_spec(params, g):
    return Spec(
        states=("X()", "Y()"),
        params=params,
        rhs=lambda x, s, t, p: {
            "X()": -(p["k0"] + (p["k1"] - p["k0"]) * s[0]) * x["X()"],
            "Y()": (p["k0"] + (p["k1"] - p["k0"]) * s[0]) * x["X()"],
        },
        surfaces=(Surface("cond", g),),
        x0=lambda p: {"X()": 10, "Y()": 0},
    )


KEPLER_SPEC = _drain_spec(("e", "M", "k0", "k1"), lambda x, t, p: t - p["e"] * sp.sin(t) - p["M"])
QUASI_SPEC = _drain_spec(
    ("c", "w", "k0", "k1"), lambda x, t, p: sp.sin(t) + sp.sin(p["w"] * t) - p["c"]
)

# ── G7: a state switch on one instant with an event, or a time switch ──────
#
# X decays from 10 at k through th at t* = ln(10/th)/k, and the event or the
# time switch sits at t* + dtau (a parameter the rows set; the case derives the
# instant from it, as the closed form computes t*).


#: #2046 part 3's near ties: the event or the time switch a millionth of a time
#: unit either side of the state crossing (2.2e-7 of t*), within the run's own
#: accuracy at rtol 1e-6, where main refuses the columns the order decides (its
#: window, measured, reaches 1e-5 there and 5e-8 at 1e-8), and outside it from
#: 1e-8, where it answers them.
NEAR = 1e-6


def _near_rows(offset: str) -> tuple[dict, dict]:
    return ({offset: NEAR}, {offset: -NEAR})


def _at_tstar(p: dict, offset: str) -> float:
    return (math.log(10.0) - math.log(p["th"])) / p["k"] + p[offset]


TIE_EVENT = """\
species X, Z, W; X = 10; Z = 1; W = 0
k = 0.2; th = 4; q = 0.7; r = 0.5; tau = 4.58; dtau = 0
J0: X -> ; k*X
J1: -> W; piecewise(q*Z, X < th, 0)
E1: at (time >= tau): Z = r*Z
"""

TIE_TIME = """\
begin parameters
    1 k 0.2
    2 th 4.0
    3 thr 4.58
    4 dthr 0.0
    5 k2 0.5
    6 k3 0.7
end parameters
begin functions
    1 fu() if(time()>thr,k2,0)
    2 fv() {law}
end functions
begin species
    1 X() 10
    2 U() 0
    3 V() 0
end species
begin reactions
    1 1 0 k
    2 0 2 fu
    3 0 3 fv
end reactions
begin groups
    1 Xobs 1
end groups
"""

TIE_LAWS = {
    "state_time_sum": ("if(Xobs<th,k3,0)", False),
    "state_time_and": ("if(time()>thr,1,0)*if(Xobs<th,k3,0)", True),
}


def _tie_spec(product: bool) -> Spec:
    def rhs(x, s, t, p):
        v = p["k3"] * s[1] * (s[0] if product else 1)
        return {"X()": -p["k"] * x["X()"], "U()": p["k2"] * s[0], "V()": v}

    return Spec(
        states=("X()", "U()", "V()"),
        params=("k", "th", "thr", "dthr", "k2", "k3"),
        rhs=rhs,
        surfaces=(
            Surface("thr", lambda x, t, p: t - p["thr"]),
            Surface("X<th", lambda x, t, p: p["th"] - x["X()"]),
        ),
        x0=lambda p: {"X()": 10, "U()": 0, "V()": 0},
    )


# ── G2: a periodic condition on a clock; floor and % of a state ────────────

PERIODIC_CLOCK_NET = """\
begin parameters
    1 kc 2.0
    2 T0 0.0
    3 w 10.0
    4 thr 0.99
    5 c 1.0
    6 kd 0.1
end parameters
begin functions
    1 src() c*if(sin(w*Tobs)>thr,1,0)
end functions
begin species
    1 T() T0
    2 X() 0
end species
begin reactions
    1 0 1 kc
    2 0 2 src
    3 2 0 kd
end reactions
begin groups
    1 Tobs 1
end groups
"""

PERIODIC_CLOCK_SPEC = Spec(
    states=("T()", "X()"),
    params=("kc", "T0", "w", "thr", "c", "kd"),
    rhs=lambda x, s, t, p: {"T()": p["kc"], "X()": p["c"] * s[0] - p["kd"] * x["X()"]},
    surfaces=(Surface("window", lambda x, t, p: sp.sin(p["w"] * x["T()"]) - p["thr"]),),
    x0=lambda p: {"T()": p["T0"], "X()": 0},
)

INTEGER_NET = """\
begin parameters
    1 k 0.1
    2 x0 10.3
    3 ky 1.0
end parameters
begin functions
    1 fy() {law}
end functions
begin species
    1 X() x0
    2 Y() 0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""

# ── The cases ───────────────────────────────────────────────────────────────

SURFACE_COLS = (("k0", "k1"), ("a", "b"))


def _tie_case(name: str) -> Case:
    law, product = TIE_LAWS[name]
    return Case(
        name=name,
        family="coincident",
        model=TIE_TIME.format(law=law),
        fmt="net",
        switches=(Switch("thr", "time", "jump"), Switch("X<th", "state", "jump")),
        params={"k": 0.2, "th": 4.0, "thr": 4.58, "dthr": 0.0, "k2": 0.5, "k3": 0.7},
        derive=lambda p: {"thr": _at_tstar(p, "dthr")},
        t_span=(0.0, 30.0),
        observe=("X()", "U()", "V()"),
        reference=state_time(product),
        spec=_tie_spec(product),
        axes=Axes(
            params=({}, {"dthr": 1.0}, {"dthr": -1.0}, *_near_rows("dthr")),
            grids=STATE_GRIDS,
            sens=((), ("k2", "k3"), ("thr", "k", "th")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("thr", "k", "th")),
            point(1e-10, Aligned(2), ("k2", "k3")),
            point(1e-12, STATE_OFFSET, ("thr", "k", "th"), dthr=1.0),
            point(1e-8, Aligned(2), ("thr", "k", "th"), dthr=-1.0),
            point(1e-6, Uniform(31), ("thr", "k", "th"), dthr=NEAR),
            point(1e-12, Aligned(2), ("thr", "k", "th"), dthr=-NEAR),
        ),
        timeout=20.0,
        note=(
            f"#946's shape on a state that is no clock (#946's S = 0.5*t is a counter, which D7 "
            f"schedules): X decays through th at t*, U grows at k2 once time() > thr, and V at k3 "
            f"{'once both hold, their product in one rate law' if product else 'once X < th, in a rate law of its own'}. "
            f"The base row puts thr on t*, and two rows {NEAR:g} either side of it, within the "
            "run's own accuracy at loose rtol: there a column the order decides may be refused, "
            "never returned in the wrong order (#2046's near tie). "
            + (
                "As a product the order of the two decides V, so a column of thr, k or th "
                "owes its refusal there (D12)."
                if product
                else "Additive, the order does not matter, and every column is owed (G7)."
            )
        ),
    )


def _integer_case(name: str) -> Case:
    law, ref, rows, what = {
        "floor_state": (
            "ky*floor(Xobs)",
            floor_state(),
            ({}, {"k": 0.2}),
            "Y grows at ky*floor(X): its rate drops by ky each time X falls through an integer",
        ),
        "mod_state": (
            "if(Xobs%1<0.5,ky,0)",
            mod_state(),
            ({}, {"x0": 10.7}),
            "Y grows at ky while X % 1 < 1/2: on as X falls through n + 1/2, off as it falls "
            "through n",
        ),
    }[name]
    return Case(
        name=name,
        family="step",
        model=INTEGER_NET.format(law=law),
        fmt="net",
        switches=(Switch(name.split("_")[0], "state", "jump"),),
        params={"k": 0.1, "x0": 10.3, "ky": 1.0},
        t_span=(0.0, 20.0),
        observe=("X()", "Y()"),
        reference=ref,
        # No spec: a branch variable per integer, the rows crossing different
        # ones, would name a switch per integer; the plain points stand in.
        axes=Axes(params=rows, grids=STATE_GRIDS, sens=((), ("k", "x0", "ky"))),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("k", "x0", "ky")),
            point(1e-10, Aligned(2), (), **rows[1]),
            point(1e-12, STATE_OFFSET, ("k", "x0", "ky")),
        ),
        timeout=20.0,
        note=(
            f"{what}, X decaying from x0 at k: a surface per integer (or half integer), each "
            "crossed at ln(x0/v)/k, where the rate law jumps."
        ),
    )


_CASES = (
    Case(
        name="surface_start",
        family="parked",
        model=SURFACE_NET,
        fmt="net",
        switches=(Switch("X>th", "state", "jump"),),
        params={"th": 5.0, "x0": 5.0, "a": 2.0, "b": 1.0, "k0": 0.1, "k1": 1.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=surface_start(),
        spec=SURFACE_SPEC,
        spec_rows=({}, {"a": -2.0, "b": -1.0}, {"x0": 3.7}),
        axes=Axes(
            params=(*G9_ROWS, {"x0": 3.7}),
            grids=(Uniform(4), Uniform(31)),
            sens=((), *SURFACE_COLS, ("x0", "th")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("k0", "k1"), a=0.0),
            point(1e-10, Uniform(4), ("a", "b"), a=-2.0, b=-1.0),
            point(1e-12, Uniform(31), ("x0", "th")),
            point(1e-8, Uniform(4), ("k0", "k1"), a=1.0, b=-1.0),
        ),
        timeout=20.0,
        note=(
            "X starts on its surface, X = th, and settles by G9's kind, each row one of the six: "
            "it crosses, slides, parks on O's or W's branch, leaves on W's side, or, where more "
            "than one solution leaves (D13), takes the side the condition as written gives. Y "
            "grows at the branch's rate, so its columns of k0 and k1 say which branch held. A "
            "column of x0 or th moves the start off the surface, and has no derivative except "
            "on the slide; so do a's and b's on a kind's border (a = 0, b = 0)."
        ),
    ),
    Case(
        name="surface_event",
        family="event",
        model=SURFACE_EVENT,
        fmt="antimony",
        switches=(Switch("X>th", "state", "jump"), Switch("E1", "time", "jump")),
        params={"th": 5.0, "a": 2.0, "b": 1.0, "k0": 0.1, "k1": 1.0, "te": 1.37, "xr": 5.0},
        t_span=(0.0, 30.0),
        observe=("X", "Y"),
        reference=surface_event(),
        axes=Axes(
            params=(*G9_ROWS, {"xr": 3.7}),
            grids=(Uniform(4), Uniform(31), STATE_OFFSET),
            sens=((), ("k0", "k1"), ("te",), ("a", "b"), ("xr", "th")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("a", "b"), a=-2.0, b=-1.0),
            point(1e-10, STATE_OFFSET, ("k0", "k1"), a=1.0, b=-1.0),
            point(1e-8, Uniform(4), ("te",), a=-2.0, b=-1.0),
            point(1e-12, Uniform(4), ("xr", "th"), a=-3.0),
            point(1e-10, Uniform(4), ("xr", "th"), xr=3.7),
        ),
        timeout=SURFACE_TIMEOUT,
        note=(
            "X rises from 1, below th, and an event at te sets X = xr: at xr = th it leaves the "
            "state exactly on its surface, where G9's kind decides, each row one of the six. "
            "The base row's flows carry it across (gap 7); D13's rows leave it where more than "
            "one solution leaves. te's column moves when the state lands, not whether it lands "
            "on the surface, so it has a value in every kind."
        ),
    ),
    Case(
        name="joint_pair",
        family="coincident",
        model=JOINT_NET,
        fmt="net",
        switches=(Switch("X>c1", "state", "jump"), Switch("Z>c2", "state", "jump")),
        params={"c1": 1.37, "c2": 1.37, "p": -2.0, "q": 0.5},
        t_span=(0.0, 5.0),
        observe=("X()", "Z()"),
        reference=joint_pair(),
        spec=JOINT_SPEC,
        spec_rows=({"c2": 2.05},),
        axes=Axes(
            params=(
                {},  # one instant: W for X > c1, O for Z > c2
                {"p": 2.0, "q": -0.5},  # one instant: O, W
                {"p": 2.0, "q": 3.0},  # one instant: both cross
                {"c2": 2.05},  # X first, at 1.37; Z at 2.73; X back through c1 at 3.41
                {"c1": 2.05},  # Z first, at 1.37: X turns back short of c1
            ),
            grids=STATE_GRIDS,
            sens=((), ("p", "q"), ("c1", "c2")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("p", "q")),
            point(1e-8, Aligned(2), ("c1", "c2")),
            point(1e-10, Uniform(4), ("c1", "c2"), p=2.0, q=-0.5),
            point(1e-12, STATE_OFFSET, ("p", "q"), c1=2.05),
            point(1e-8, STATE_OFFSET, ("c1", "c2"), c2=2.05),
        ),
        timeout=20.0,
        note=(
            "X' = if(Z > c2, p, 1) and Z' = if(X > c1, q, 1) from 0: each species' flow reads "
            "the other's switch, and at c1 = c2 both reach their thresholds at t = c1. Classified "
            "together (G9), the base row's switches go W and O: X turns back at p while Z goes on "
            "at 1, where reading each with the other on its old branch flips both. A column of "
            "c1 or c2 there moves one crossing past the other, and owes its refusal (D12). (p, q) "
            "= (-1, -1), where the joint reading has two solutions and the contract decides "
            "neither, is not swept."
        ),
    ),
    Case(
        name="kepler_time",
        family="step",
        model=KEPLER_NET,
        fmt="net",
        switches=(Switch("cond", "time", "jump"),),
        params={"e": 0.5, "M": 10.0, "k0": 0.1, "k1": 1.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=kepler_time(),
        spec=KEPLER_SPEC,
        axes=Axes(
            params=({}, {"e": 0.9, "M": 20.0}, {"e": 0.0, "M": 15.37}),
            grids=TIME_GRIDS,
            sens=((), ("k0", "k1"), ("e", "M")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("e", "M")),
            point(1e-10, Aligned(2), ("k0", "k1")),
            point(1e-12, Offset(31), ("e", "M"), e=0.9, M=20.0),
        ),
        timeout=20.0,
        note=(
            "X -> Y at k0 until time() - e*sin(time()) > M, then k1: a time condition with no "
            "closed form (Kepler's equation), monotone for e < 1, so a pass can bracket its one "
            "crossing and solve it before the run (D11 (b))."
        ),
    ),
    Case(
        name="quasi_time",
        family="step",
        model=QUASI_NET,
        fmt="net",
        switches=(Switch("cond", "time", "jump"),),
        params={"c": 0.8, "w": math.sqrt(2.0), "k0": 0.1, "k1": 1.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=quasi_time(),
        spec=QUASI_SPEC,
        axes=Axes(
            params=({}, {"c": 1.0}),
            grids=TIME_GRIDS,
            sens=((), ("k0", "k1"), ("c", "w")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("c", "w")),
            point(1e-10, Aligned(2), ("k0", "k1"), c=1.0),
            point(1e-12, Offset(31), ("c", "w")),
        ),
        timeout=20.0,
        note=(
            "X -> Y at k1 while sin(time()) + sin(w*time()) > c, w = sqrt(2): quasi-periodic, "
            "neither periodic nor monotone, so a pass cannot bracket its crossings, which are "
            "roots on t (D11 (a)). Every interval between them is wider than 0.3."
        ),
    ),
    Case(
        name="state_event_tie",
        family="coincident",
        model=TIE_EVENT,
        fmt="antimony",
        switches=(Switch("X<th", "state", "jump"), Switch("E1", "time", "jump")),
        params={"k": 0.2, "th": 4.0, "q": 0.7, "r": 0.5, "tau": 4.58, "dtau": 0.0},
        derive=lambda p: {"tau": _at_tstar(p, "dtau")},
        t_span=(0.0, 30.0),
        observe=("X", "Z", "W"),
        reference=state_event_tie(),
        axes=Axes(
            params=({}, {"dtau": 1.0}, {"dtau": -1.0}, *_near_rows("dtau")),
            grids=STATE_GRIDS,
            sens=((), ("q", "r"), ("tau", "k", "th")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("tau", "k", "th")),
            point(1e-10, Aligned(2), ("q", "r")),
            point(1e-12, STATE_OFFSET, ("tau", "k", "th"), dtau=1.0),
            point(1e-8, Aligned(2), ("tau", "k", "th"), dtau=-1.0),
            point(1e-6, Uniform(31), ("tau", "k", "th"), dtau=NEAR),
            point(1e-12, Aligned(2), ("tau", "k", "th"), dtau=-NEAR),
        ),
        timeout=20.0,
        note=(
            "#945's shape on a state that is no clock (#945's V = 2t is a counter, which D7 "
            "schedules): X decays through th at t*, W grows at q*Z while X < th, and an event "
            "at tau halves Z. The base row puts tau on t*, which the run locates only to its own "
            "accuracy: their order decides W's columns of tau, k and th, which owe their "
            f"refusal (D12). Two rows put tau {NEAR:g} either side of t*, within the run's own "
            "accuracy at loose rtol: there those columns may be refused, never returned in the "
            "wrong order (#2046's near tie)."
        ),
    ),
    *(_tie_case(n) for n in TIE_LAWS),
    Case(
        name="periodic_clock",
        family="clock",
        model=PERIODIC_CLOCK_NET,
        fmt="net",
        switches=(Switch("window", "state", "jump"),),
        params={"kc": 2.0, "T0": 0.0, "w": 10.0, "thr": 0.99, "c": 1.0, "kd": 0.1},
        t_span=(0.0, 10.0),
        observe=("T()", "X()"),
        reference=periodic_clock(),
        spec=PERIODIC_CLOCK_SPEC,
        axes=Axes(
            params=({}, {"kc": 0.5}, {"T0": 0.05}, {"thr": 0.5}),
            grids=(Uniform(4), Uniform(31), Aligned(2)),
            sens=((), ("c", "kd"), ("kc", "T0", "w", "thr")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("c", "kd")),
            point(1e-10, Aligned(2), ("kc", "T0", "w", "thr")),
            point(1e-12, Uniform(31), ("kc", "T0", "w", "thr"), thr=0.5),
            point(1e-8, Uniform(31), (), thr=0.5),
        ),
        timeout=20.0,
        note=(
            "periodic_window on a counter clock: X is made at c while sin(w*T) > thr, T = T0 + "
            "kc*t, 0.0142 wide every 0.314 at the base row. Under D7 the clock's crossings are "
            "worked out from T0 + kc*t, so each moves with kc, T0, w and thr."
        ),
    ),
    *(_integer_case(n) for n in ("floor_state", "mod_state")),
)


# ── The marks: what each fails with on main, and the issue whose fix flips it ─

#: Issues filed for part 2's findings.
CLOCK_WINDOWS = 2091
SWITCH_DIFFERENCES = 2098

S_RETURNED = (
    AssertionError,
    "#2055: a column that moves the state off the surface it starts on comes back one-sided, "
    "where it has no derivative and its refusal is owed (G9, D13, D12)",
)
S_BORDER = (
    AssertionError,
    "#2055: on a border of G9's kinds at the start, a or b's column, which sorts the state "
    "into a neighbouring kind, comes back one-sided, where its refusal is owed (G9, D12)",
)
E_RETURNED = (
    AssertionError,
    "#2056: a column that moves the state off the surface an event leaves it on comes back "
    "one-sided, where it has no derivative and its refusal is owed (G9, D13, D12)",
)
E_BORDER = (
    AssertionError,
    "#2056: on a border of G9's kinds where an event leaves the state, a or b's column, which "
    "sorts the state into a neighbouring kind, comes back one-sided, where its refusal is owed "
    "(G9, D12)",
)
E_TE = (
    "SensitivityRefusedForParametersError",
    "#2056: te's column is refused where the event leaves the state on its surface and W's "
    "flow carries it to O's side; te moves when it lands, not where, and its column has a "
    "value (G7, G9)",
)
E_SLIDE_COLS = (
    "SensitivityRefusedForParametersError",
    "#2056: on the slide the event leaves the state on, te's, xr's and th's columns are "
    "refused as by parameters (the state on the surface at an event a parameter moves, or a "
    "crossing within about 5 times rtol of an event's time), not as a slide (D4), whose "
    "refusal is the one permitted",
)
E_SLIDE = (
    "SimulationTimeout",
    "#2023: an SBML threshold over the state never slides in a plain run, so the slide the "
    "event leaves the state on chatters past the case's 2 s",
)
J_RETURNED = (
    AssertionError,
    "#2055: c1's and c2's columns come back at the tie, where moving a threshold moves one "
    "crossing past the other and their refusal is owed (G9, D12)",
)
MOVED_ROW = (
    AssertionError,
    "#1799: a sensitivity run records the row on a stop up to 1e-12 from the time asked",
)
K_RATE = (
    "SensitivityUnsupportedError",
    "#2082: k0's and k1's columns, which move no crossing, are refused because the "
    "condition's own parameters sit in a time condition bngsim cannot locate",
)
K_COLS = (
    "SensitivityUnsupportedError",
    "#2052: e's and M's columns are refused as unsupported, where D11 (b) owes them from the "
    "crossing solved before the run (#2050)",
)
Q_COLS = (
    "SensitivityUnsupportedError",
    "#2055: c's and w's columns are refused as unsupported, where D11 (a) owes them from the "
    "crossings a root on t locates",
)
T_REFUSED = (
    "SensitivityRefusedForParametersError",
    "#2056: at the tie at rtol 1e-8, thr's, k's and th's columns are refused, the state "
    "crossing read as within 5e-8 of the time switch, or the state as on its surface at the "
    "switch time a parameter moves, where the two read separate rate laws and their order does "
    "not matter (G7)",
)
T_NEAR = (
    "SensitivityRefusedForParametersError",
    "#2056: a millionth before the tie, at rtol 1e-6, thr's, k's and th's columns are "
    "refused, the state crossing read as within 5e-6 of the time switch, where the two read "
    "separate rate laws and their order does not matter (G7): no band of D14's permits it",
)
P_MISSED = (
    AssertionError,
    f"#{CLOCK_WINDOWS}: the run loses some of the clock's windows whole, narrow or a third of "
    "the period wide, the source off from a window's opening edge to its closing edge, rows on "
    "both edges or none, or locates their edges off, and returns X short with no warning; on "
    "time() it is right",
)
P_DTHR = (
    AssertionError,
    f"#{SWITCH_DIFFERENCES}: X is right, and dX/dthr stops converging near 3e-9 of itself over "
    "the window's 64 crossings: each crossing's column jump takes dt*/dthr from finite "
    "differences",
)
I_REFUSED = (
    "SensitivityUnsupportedError",
    "#2055: the columns are refused as unsupported (the rate law reads floor or % of the "
    "state), where a surface per integer owes them (G3)",
)

ALL = ("1e-06", "1e-08", "1e-10", "1e-12")

MARKS = {
    "surface_start": {
        (2055, S_RETURNED): [
            ({}, ("x0", "th"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            ({"a": 0.0}, ("x0", "th"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            (
                {"a": -2.0, "b": -1.0},
                ("x0", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
            (
                {"a": -1.0, "b": 0.0},
                ("x0", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
            (
                {"a": 1.0, "b": -1.0},
                ("x0", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
            (
                {"a": 1.0, "b": 0.0},
                ("x0", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
        ],
        (2055, S_BORDER): [
            ({"a": 0.0}, ("a", "b"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            (
                {"a": -1.0, "b": 0.0},
                ("a", "b"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
            (
                {"a": 1.0, "b": 0.0},
                ("a", "b"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
        ],
    },
    "surface_event": {
        (2056, E_TE): [
            ({}, ("te",), ("1e-06", "1e-08", "1e-10", "1e-12"), ("offset31", "u31", "u4")),
            ({"a": 0.0}, ("te",), ("1e-06", "1e-08", "1e-10", "1e-12"), ("offset31", "u31", "u4")),
        ],
        (2056, E_RETURNED): [
            ({}, ("xr", "th"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("offset31", "u31", "u4")),
            (
                {"a": -2.0, "b": -1.0},
                ("xr", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
            (
                {"a": -1.0, "b": 0.0},
                ("xr", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
            (
                {"a": 1.0, "b": -1.0},
                ("xr", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
            (
                {"a": 1.0, "b": 0.0},
                ("xr", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
        ],
        (2023, E_SLIDE): [
            ({"a": -3.0}, (), ("1e-06", "1e-08", "1e-10", "1e-12"), ("offset31", "u31", "u4")),
        ],
        (2056, E_SLIDE_COLS): [
            (
                {"a": -3.0},
                ("te",),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
            (
                {"a": -3.0},
                ("xr", "th"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
        ],
        (2056, E_BORDER): [
            (
                {"a": 0.0},
                ("a", "b"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
            (
                {"a": -1.0, "b": 0.0},
                ("a", "b"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
            (
                {"a": 1.0, "b": 0.0},
                ("a", "b"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("offset31", "u31", "u4"),
            ),
        ],
    },
    "joint_pair": {
        (2055, J_RETURNED): [
            ({}, ("c1", "c2"), ("1e-06", "1e-08"), ("aligned2", "offset31", "u31", "u4")),
            ({}, ("c1", "c2"), ("1e-10",), ("offset31", "u31", "u4")),
            (
                {"p": 2.0, "q": -0.5},
                ("c1", "c2"),
                ("1e-06", "1e-08", "1e-10"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"p": 2.0, "q": 3.0},
                ("c1", "c2"),
                ("1e-06", "1e-08"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
        (1799, MOVED_ROW): [
            ({"c2": 2.05}, ("p", "q"), ("1e-12",), ("aligned2",)),
        ],
    },
    "kepler_time": {
        (2082, K_RATE): [
            (
                {},
                ("k0", "k1"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"M": 20.0, "e": 0.9},
                ("k0", "k1"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"M": 15.37, "e": 0.0},
                ("k0", "k1"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
        (2052, K_COLS): [
            (
                {},
                ("e", "M"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"M": 20.0, "e": 0.9},
                ("e", "M"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"M": 15.37, "e": 0.0},
                ("e", "M"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
    },
    "quasi_time": {
        (2082, K_RATE): [
            (
                {},
                ("k0", "k1"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"c": 1.0},
                ("k0", "k1"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
        (2055, Q_COLS): [
            (
                {},
                ("c", "w"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"c": 1.0},
                ("c", "w"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
    },
    "periodic_clock": {
        (SWITCH_DIFFERENCES, P_DTHR): [
            ({"thr": 0.5}, ("kc", "T0", "w", "thr"), ("1e-12",), ("u31", "u4")),
        ],
        (CLOCK_WINDOWS, P_MISSED): [
            ({}, (), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            ({}, ("c", "kd"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            ({}, ("kc", "T0", "w", "thr"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            ({"kc": 0.5}, (), ("1e-08",), ("u4",)),
            ({"kc": 0.5}, ("c", "kd"), ("1e-08",), ("u31", "u4")),
            ({"kc": 0.5}, ("kc", "T0", "w", "thr"), ("1e-06", "1e-10", "1e-12"), ("u31", "u4")),
            ({"T0": 0.05}, (), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            ({"T0": 0.05}, ("c", "kd"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("u31", "u4")),
            (
                {"T0": 0.05},
                ("kc", "T0", "w", "thr"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("u31", "u4"),
            ),
            ({"thr": 0.5}, (), ("1e-10",), ("u31", "u4")),
            ({"thr": 0.5}, (), ("1e-06",), ("u4",)),
            ({"thr": 0.5}, ("c", "kd"), ("1e-10",), ("u31", "u4")),
            ({"thr": 0.5}, ("c", "kd"), ("1e-06",), ("u4",)),
            ({"thr": 0.5}, ("kc", "T0", "w", "thr"), ("1e-10",), ("u31", "u4")),
            ({"thr": 0.5}, ("kc", "T0", "w", "thr"), ("1e-06",), ("u4",)),
        ],
        (1799, MOVED_ROW): [
            ({}, ("c", "kd"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("aligned2",)),
            ({}, ("kc", "T0", "w", "thr"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("aligned2",)),
            ({"kc": 0.5}, ("c", "kd"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("aligned2",)),
            (
                {"kc": 0.5},
                ("kc", "T0", "w", "thr"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2",),
            ),
            ({"T0": 0.05}, ("c", "kd"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("aligned2",)),
            (
                {"T0": 0.05},
                ("kc", "T0", "w", "thr"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2",),
            ),
            ({"thr": 0.5}, ("c", "kd"), ("1e-06", "1e-08", "1e-10", "1e-12"), ("aligned2",)),
            (
                {"thr": 0.5},
                ("kc", "T0", "w", "thr"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2",),
            ),
        ],
    },
    "floor_state": {
        (2055, I_REFUSED): [
            (
                {},
                ("k", "x0", "ky"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"k": 0.2},
                ("k", "x0", "ky"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
    },
    "mod_state": {
        (2055, I_REFUSED): [
            (
                {},
                ("k", "x0", "ky"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
            (
                {"x0": 10.7},
                ("k", "x0", "ky"),
                ("1e-06", "1e-08", "1e-10", "1e-12"),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
    },
    "state_time_sum": {
        (2056, T_REFUSED): [
            ({}, ("thr", "k", "th"), ("1e-08",), ("aligned2", "offset31", "u31", "u4")),
        ],
        (2056, T_NEAR): [
            (
                {"dthr": -NEAR},
                ("thr", "k", "th"),
                ("1e-06",),
                ("aligned2", "offset31", "u31", "u4"),
            ),
        ],
    },
}


def _marked(case: Case) -> Case:
    table = MARKS.get(case.name)
    return F.with_marks(case, _known(case, table)) if table else case


CASES = tuple(_marked(c) for c in _CASES)
