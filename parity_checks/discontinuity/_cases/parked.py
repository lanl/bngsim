"""Parked cases: a state held on a surface, or crawling up to one (issue #1913:
filed bugs in #1781's area).

* #1796: ``steady_state()`` past a threshold the state approaches slowly.
* #1991: ``run()`` of #1796's model, with an output row inside the tolerance
  band short of the threshold.
* #1798: a rate law gated on a window of zero width that the state sits on,
  ``if(Bobs<=0 && Bobs>=0, kb, 0)``, and the exit time's columns.
"""

from __future__ import annotations

import dataclasses as _dc

from _branchwise import Spec, Surface
from _case import Axes, Case, Judge, SteadyState, Switch, Uniform, point
from _closed_forms import (
    parked_asymptote,
    parked_event_onto,
    parked_on_surface,
    parked_zero_window,
    slow_threshold,
)
from _reference import Limit, Permitted

from _cases import _families as _F
from _cases.residual import _net
from _cases.step import STATE_GRIDS

# ── #1796: a slowly approached threshold, through steady_state() ────────────
#
# A starts 1e3*r short of 5 and rises at r while A < 5, so it reaches 5 at
# t = 1000; past 5 it relaxes to 6. Y relaxes to 0.01 while A < 5 and decays to 0
# past it.

SLOW_THRESHOLD_NET = """\
begin parameters
    1 r 1e-9
    2 kf 1
    3 ky 1
    4 a0 4.999999
end parameters
begin functions
    1 up() if(Aobs<5,r,kf)
    2 dn() if(Aobs<5,0,kf/6)
    3 yin() if(Aobs<5,0.01*ky,0)
end functions
begin species
    1 A() a0
    2 Y() 0.01
end species
begin reactions
    1 0 1 up
    2 1 0 dn
    3 0 2 yin
    4 2 0 ky
end reactions
begin groups
    1 Aobs 1
end groups
"""

SLOW_THRESHOLD_SPEC = Spec(
    states=("A()", "Y()"),
    params=("r", "kf", "ky", "a0"),
    rhs=lambda x, s, t, p: {
        "A()": s[0] * p["r"] + (1 - s[0]) * (p["kf"] - p["kf"] / 6 * x["A()"]),
        "Y()": s[0] * p["ky"] / 100 - p["ky"] * x["Y()"],
    },
    surfaces=(Surface("A<5", lambda x, t, p: 5 - x["A()"]),),
    x0=lambda p: {"A()": p["a0"], "Y()": 0.01},
)

# ── #1798: a zero-width window the state sits on ────────────────────────────
#
# A decays from 10; B is made at kp*(q - A) once A < q, so it sits at exactly 0
# until t* = ln(10/q)/a; Y is made at kb while B is 0. The spec's branch
# variables (g > 0) cannot hold "B is exactly 0", so there is none; the plain
# points and the kb column, which pass, stand in.

ZERO_WINDOW_NET = """\
begin parameters
    1 a 0.5
    2 q 2.0
    3 kb 1.0
    4 kp 1.0
end parameters
begin functions
    1 fB() kp*if(q-Aobs>0,q-Aobs,0)
    2 fY() if(Bobs<=0&&Bobs>=0,kb,0)
end functions
begin species
    1 A() 10
    2 B() 0
    3 Y() 0
end species
begin reactions
    1 1 0 a
    2 0 2 fB
    3 0 3 fY
end reactions
begin groups
    1 Aobs 1
    2 Bobs 2
end groups
"""

ZERO_COLS = ("a", "q", "kb")

CASES = (
    Case(
        name="steady_slow_threshold",
        family="parked",
        model=SLOW_THRESHOLD_NET,
        fmt="net",
        switches=(Switch("A<5", "state", "jump"),),
        params={"r": 1e-9, "kf": 1.0, "ky": 1.0, "a0": 0.0},
        derive=lambda p: {"a0": 5.0 - p["r"] * 1e3},
        t_span=(0.0, 1100.0),
        observe=("A()", "Y()"),
        reference=Limit(lambda p: {"A()": 6.0, "Y()": 0.0}),
        spec=SLOW_THRESHOLD_SPEC,
        axes=Axes(
            params=({}, {"r": 1e-6}),
            rtol=(1e-6, 1e-8, 1e-10),
            grids=(SteadyState("integration"), SteadyState("newton")),
        ),
        slice=(
            point(1e-8, SteadyState("integration")),
            point(1e-6, SteadyState("newton")),
            point(1e-8, SteadyState("newton"), r=1e-6),
            point(1e-10, SteadyState("integration"), r=1e-6),
            point(1e-6, SteadyState("integration")),
        ),
        judge=Judge(
            converge=False,
            why="a steady state's error is set by steady_state's tol, not its rtol",
        ),
        spec_rows=({"r": 1e-6},),
        note=(
            "#1796: A rises at r to a threshold at 5, which it reaches at t = 1000, and past "
            "it relaxes to 6. The steady state is A = 6, Y = 0. At r = 1e-9 the previous engine's "
            "march stalled one ulp short of 5 from rtol 1e-8 on, and returned that state."
        ),
    ),
    Case(
        name="slow_threshold_run",
        family="parked",
        model=SLOW_THRESHOLD_NET,
        fmt="net",
        switches=(Switch("A<5", "state", "jump"),),
        params={"r": 1e-9, "kf": 1.0, "ky": 1.0, "a0": 0.0},
        derive=lambda p: {"a0": 5.0 - p["r"] * 1e3},
        t_span=(0.0, 1100.0),
        observe=("A()", "Y()"),
        reference=slow_threshold(),
        spec=SLOW_THRESHOLD_SPEC,
        spec_rows=({"r": 1e-7},),
        axes=Axes(
            params=({}, {"r": 1e-7}),
            rtol=(1e-6, 1e-8, 1e-10),
            grids=(Uniform(2), Uniform(31)),
        ),
        slice=(
            point(1e-8, Uniform(31)),
            point(1e-8, Uniform(2)),
            point(1e-6, Uniform(31)),
            point(1e-10, Uniform(31), r=1e-7),
        ),
        judge=Judge(),
        note=(
            "#1991, on #1796's model as a time course: at r = 1e-9 and rtol 1e-8, the row at "
            "t = 880 falls while A is 1.2e-7 short of 5, inside a band of 2.8e-7, and the "
            "previous engine refused it as come to rest, though r carries A onto the surface at "
            "t = 1000."
        ),
    ),
    Case(
        name="parked_zero_window",
        family="parked",
        model=ZERO_WINDOW_NET,
        fmt="net",
        switches=(Switch("source", "state", "bend"), Switch("zero", "state", "jump")),
        params={"a": 0.5, "q": 2.0, "kb": 1.0, "kp": 1.0},
        t_span=(0.0, 8.0),
        observe=("A()", "B()", "Y()"),
        reference=parked_zero_window(),
        axes=Axes(rtol=(1e-8, 1e-10), grids=(Uniform(81),), sens=((), ZERO_COLS)),
        slice=(
            point(1e-10, Uniform(81), ZERO_COLS),
            point(1e-8, Uniform(81), ZERO_COLS),
            point(1e-10, Uniform(81)),
        ),
        judge=Judge(),
        note=(
            "#1798: Y is made at kb while B sits at exactly 0, gated on "
            "if(Bobs<=0&&Bobs>=0,kb,0), so Y(8) = kb*t* with t* = ln(10/q)/a. The previous "
            "engine gave dY/da = dY/dq = 0 for -6.44 and -1."
        ),
    ),
)


# ── #1915: states parked exactly on a surface (the #1279 and #1451 line) ─────


#: #1279's rule: a stretch on a surface may be refused only where its exit lies
#: inside the run.
EXIT_INSIDE = "#1279: a stretch on a surface whose exit lies inside the run may be refused by name"


def _permit(cf, fn):
    return _dc.replace(cf, permits=fn)


ON_PARAMS = {"th": 3.0, "k": 0.2, "kb": 1.0, "tp": 5.0, "kp": 1.0, "kc": 2.0}
ON = _net(
    ON_PARAMS,
    ["out() if(Xobs>th,k,0)", "push() if(time()>tp,kp,0)", "fy() if(Xobs>th,0,kb)"],
    ["T() 0", "X() th", "Y() 0"],
    ["0 1 kc", "2 0 out", "0 2 push", "0 3 fy"],
    ["Xobs 2"],
)
ON_COLS = ("kb", "tp", "kp", "k", "th")

EVENT_ONTO = """\
species A, B, Y; A = 10; B = 1; Y = 0
a = 0.5; q = 2; kb = 1; kp = 1; te = 1
J1: A -> ; a*A
J2: -> B; kp*piecewise(q - A, q - A > 0, 0)
J3: -> Y; piecewise(kb, B == 0, 0)
E1: at (time >= te): B = 0
"""
ONTO_COLS = ("a", "q", "kb", "te")

ASYM_PARAMS = {"k": 1.0, "th": 1.0, "dl": 1e-3, "k1": 1.0, "k2": 0.1}
ASYM = _net(
    ASYM_PARAMS,
    ["fin() k*(th-dl)", "fy() if(Xobs>=th,k1,k2)"],
    ["X() 0", "Y() 0"],
    ["0 1 fin", "1 0 k", "0 2 fy"],
    ["Xobs 1"],
)
ASYM_COLS = ("k", "k2", "k1")

CASES = (
    *CASES,
    Case(
        name="parked_on_surface",
        family="parked",
        model=ON,
        fmt="net",
        switches=(Switch("X>th", "state", "jump"), Switch("push", "time", "jump")),
        params=ON_PARAMS,
        t_span=(0.0, 30.0),
        observe=("T()", "X()", "Y()"),
        reference=_permit(
            parked_on_surface(),
            lambda p, sens: (
                Permitted(EXIT_INSIDE, "SensitivityRefusedForParametersError")
                if sens and p["tp"] < 30.0
                else None
            ),
        ),
        axes=Axes(
            params=(
                {},  # X sits on th until the push at 5
                {"tp": 25.0},
                {"tp": 25.37},
                {"tp": 40.0},  # the stay outlasts the run: no exit inside it
                {"kb": 2.5},
                {"kp": 3.0},
            ),
            grids=_F.GRIDS,
            sens=((), ON_COLS),
        ),
        slice=(
            point(1e-12, _F.Aligned(31), ON_COLS),
            point(1e-10, _F.Offset(31), ON_COLS, tp=40.0),
            point(1e-8, _F.Aligned(2), ON_COLS, tp=25.37),
            point(1e-6, _F.Uniform(31), ON_COLS, kp=3.0),
            point(1e-12, _F.Uniform(4), (), tp=25.0),
        ),
        judge=Judge(),
        exact=lambda p: (p["tp"],),
        note=(
            "X starts exactly on its surface, X = th, where its own branch's flow is 0, so it stays "
            "there while Y is made at kb; a time switch at tp lifts it off. Which branch holds on "
            "the surface is the expression's: if(X > th, ...) is false there. Every column has a "
            "value; a sensitivity run may refuse them where the stay's exit lies inside the run "
            "(#1279), and must give them where the stay outlasts it."
        ),
    ),
    Case(
        name="parked_event_onto",
        family="parked",
        model=EVENT_ONTO,
        fmt="antimony",
        switches=(
            Switch("B==0", "state", "jump"),
            Switch("q-A>0", "state", "bend"),
            Switch("E1", "time", "jump"),
        ),
        params={"a": 0.5, "q": 2.0, "kb": 1.0, "kp": 1.0, "te": 1.0},
        t_span=(0.0, 30.0),
        observe=("A", "Y"),
        reference=_permit(
            parked_event_onto(),
            lambda p, sens: (
                Permitted(EXIT_INSIDE, "SensitivityRefusedDuringRunError", match="branches on")
                if sens
                else None
            ),
        ),
        axes=Axes(
            params=({}, {"te": 2.5}, {"a": 0.2}, {"q": 1.0}, {"kb": 3.0}),
            grids=STATE_GRIDS,
            sens=((), ONTO_COLS),
        ),
        slice=(
            point(1e-12, _F.Aligned(31), ONTO_COLS),
            point(1e-10, STATE_GRIDS[-1], ONTO_COLS, te=2.5),
            point(1e-8, _F.Aligned(2), ONTO_COLS, a=0.2),
            point(1e-6, _F.Uniform(31), ONTO_COLS, q=1.0),
            point(1e-12, _F.Uniform(4), (), kb=3.0),
        ),
        judge=Judge(
            converge=False,
            why=(
                "at q = 1 a plain run's error goes from 11 times its tolerance at rtol 1e-10 to "
                "11 or 117 at 1e-12, by its step sequence, where the convergence rule allows 114"
            ),
        ),
        exact=lambda p: (p["te"],),
        note=(
            "#1279's first row: an event sets B = 0 onto the equality B == 0 that Y's rate reads, "
            "and B sits on it until A falls through q. Y = kb*(min(t, t*) - te); #1279 found its "
            "columns came back 0 with no warning, and a sensitivity run now refuses them, which "
            "#1279's rule permits as the stay's exit lies inside the run."
        ),
    ),
    Case(
        name="parked_asymptote",
        family="parked",
        model=ASYM,
        fmt="net",
        switches=(Switch("X>=th", "state", "jump"),),
        params=ASYM_PARAMS,
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=_permit(
            parked_asymptote(),
            lambda p, sens: (
                Permitted(
                    "#1548: a state at rest within the run's tolerance of the step may be refused by name",
                    "SimulationError",
                    match="come to rest on the surface",
                )
                if p["dl"] <= 1e-9 * p["th"]
                else None
            ),
        ),
        axes=Axes(
            params=(
                {},  # X rises to 0.999 and stays clear of the step
                {"dl": 0.0},  # X approaches th itself, never reaching it
                {"k": 2.0, "dl": 0.0},  # faster: in doubles X rounds onto th by t = 18
                {"dl": 1e-12},  # a park 1e-12 under the step, like GH #176's (1e-11 under 50)
                {"k": 2.0},
            ),
            grids=(_F.Uniform(4), _F.Uniform(31)),
            sens=((), ASYM_COLS),
        ),
        slice=(
            point(1e-12, _F.Uniform(31), ASYM_COLS),
            point(1e-10, _F.Uniform(4), ASYM_COLS, dl=0.0),
            point(1e-8, _F.Uniform(31), (), k=2.0, dl=0.0),
            point(1e-6, _F.Uniform(4), (), dl=1e-12),
        ),
        note=(
            "#1451's mechanism without its model: X approaches th - dl from below and never reaches "
            "the step, so Y = k2*t. With dl at 0 or 1e-12 the state rests inside every tolerance of "
            "the step: a run may refuse it as come to rest (#1548), and must not take the far "
            "branch."
        ),
    ),
)
