"""Clock cases: switches a counter clock carries (issue #1913: filed bugs in
#1781's area).

* #1779: a pulse on ``u = a*time() - b*Tobs`` with the species' share b far
  below the clock's, as a triangle, a step and a sawtooth. Closed forms from
  ``clock_exposure``. Each case also holds #1776's own row (a = 3, b = 1), which
  the #1776 fix covers, as its control.
* #1794: a narrow window on a unit-rate counter, through ``steady_state()``.
* #1807: an SBML counter-clock pulse and its onset's column.
"""

from __future__ import annotations

import dataclasses
import math

import sympy
from _branchwise import Spec, Surface
from _case import Axes, Case, Judge, SteadyState, Switch, Uniform, point
from _closed_forms import clock_exposure, counter_onset
from _reference import Limit

# ── #1779: a crossing the clock carries far faster than its species ────────

_U = "a*time()-b*Tobs"
CLOCK_LAWS = {
    "triangle": f"kx*(1/w)*max(0,1-abs({_U}-c)/(w/2))",
    "step": f"kx*if({_U}>c,1,0)",
    "sawtooth": f"kx*(2/w)*if({_U}>c,if({_U}<c+w,1-({_U}-c)/w,0),0)",
}

CLOCK_NET = """\
begin parameters
    1 kx 1
    2 k_clock 2.0
    3 a 3.0
    4 b 0.05
    5 c 22.5
    6 w 0.003
end parameters
begin functions
    1 pulse() {law}
end functions
begin species
    1 T() 0
    2 X() 10
    3 Y() 0
end species
begin reactions
    1 0 1 k_clock
    2 2 3 pulse
end reactions
begin groups
    1 Tobs 1
end groups
"""

CLOCK_COLS = ("kx", "k_clock")
CLOCK_PARAMS = ("kx", "k_clock", "a", "b", "c", "w")
#: #1776's own row: the #1776 fix covers it, so every shape passes there.
COVERED = {"a": 3.0, "b": 1.0}


#: The triangle's and the sawtooth's judge.
WINDOW_JUDGE = Judge(
    peak="window",
    why=(
        "inside the pulse the k_clock column runs about 3e4 times its end value, which no "
        "u4 sample holds, and CVODES holds it to rtol of that running size, so each column "
        "is scaled by its peak over the window. That leaves the k_clock column judged loosely "
        "at rtol 1e-6 (20 to 70 times its end value); the kx column and the tighter "
        "tolerances carry the check there"
    ),
)


def _clock_spec(shape: str, literal: tuple[float, float] | None = None) -> Spec:
    """The case's model by hand. ``literal`` is (a, b) written into the law as
    numbers, which the spec then reads as numbers too: moved, the parameters
    a and b would move nothing in such a text."""

    def v(x, t, p):
        a, b = literal if literal is not None else (p["a"], p["b"])
        return a * t - b * x["T()"] - p["c"]

    def rhs(x, s, t, p):
        w, vv = p["w"], v(x, t, p)
        if shape == "step":
            h = s[0]
        elif shape == "triangle":  # s: v > -w/2, v > 0, v > w/2
            h = (1 / w) * s[0] * (1 - s[2]) * (1 - (2 * s[1] - 1) * vv / (w / 2))
        else:  # sawtooth; s: v > 0, v > w
            h = (2 / w) * s[0] * (1 - s[1]) * (1 - vv / w)
        rate = p["kx"] * h * x["X()"]
        return {"T()": p["k_clock"], "X()": -rate, "Y()": rate}

    offsets = {"step": (0,), "triangle": (-1, 0, 1), "sawtooth": (0, 2)}[shape]
    surfaces = tuple(
        Surface(f"u{o:+d}", lambda x, t, p, o=o: v(x, t, p) - o * p["w"] / 2) for o in offsets
    )
    return Spec(
        states=("T()", "X()", "Y()"),
        params=CLOCK_PARAMS
        if literal is None
        else tuple(q for q in CLOCK_PARAMS if q not in ("a", "b")),
        rhs=rhs,
        surfaces=surfaces,
        x0=lambda p: {"T()": 0, "X()": 10, "Y()": 0},
    )


#: Each shape's surfaces, in ``_clock_spec``'s order: what the rate does there.
_CLOCK_EFFECTS = {
    "step": ("jump",),
    "triangle": ("bend", "bend", "bend"),
    "sawtooth": ("jump", "bend"),
}


def _clock_case(shape, rows, slice_, note):
    spec = _clock_spec(shape)
    return Case(
        name=f"clock_{shape}_weak",
        family="clock",
        model=CLOCK_NET.format(law=CLOCK_LAWS[shape]),
        fmt="net",
        # The step jumps; the triangle bends at all three surfaces; the sawtooth
        # jumps where it opens and bends where it shuts, its rate 1 - v/w being
        # 0 there (as the pulse family's sawtooth declares).
        switches=tuple(
            Switch(s.switch, "state", _CLOCK_EFFECTS[shape][k])
            for k, s in enumerate(spec.surfaces)
        ),
        params={"kx": 1.0, "k_clock": 2.0, "a": 3.0, "b": 0.05, "c": 0.0, "w": 0.003},
        derive=lambda p: {"c": 25.0 * (p["a"] - p["b"] * p["k_clock"])},
        t_span=(0.0, 30.0),
        observe=("T()", "X()", "Y()"),
        reference=clock_exposure(shape),
        spec=spec,
        spec_rows=(COVERED,),
        axes=Axes(
            params=rows,
            rtol=(1e-6, 1e-9, 1e-11),
            grids=(Uniform(4),),
            sens=((), CLOCK_COLS),
        ),
        slice=slice_,
        judge=Judge() if shape == "step" else WINDOW_JUDGE,
        timeout=10.0,
        exact=True,
        note=note,
    )


def _rows(*bs: float) -> tuple[dict, ...]:
    """a = 3 for b >= 0 and a = 1 for b < 0, as #1779 ran them; #1776's row last."""
    return (*({"a": 3.0 if b >= 0 else 1.0, "b": b} for b in bs), COVERED)


TRIANGLE_ROWS = _rows(0.05, 0.03, 0.01)
STEP_ROWS = _rows(0.08, 0.05, 0.03, 1e-10, -1e-10)
SAWTOOTH_ROWS = _rows(0.08, 0.05, 0.03, 0.01, 1e-3, 1e-4, 1e-6, 1e-10, 0.0, -1e-10, -1e-6, -1e-4)


def _p(rtol, b=None, cols=True):
    row = COVERED if b is None else {"a": 3.0 if b >= 0 else 1.0, "b": b}
    return point(rtol, Uniform(4), CLOCK_COLS if cols else (), **row)


TRIANGLE_SLICE = (
    _p(1e-9, 0.03),
    _p(1e-6),
    _p(1e-11),
    _p(1e-9, 0.03, cols=False),
)
STEP_SLICE = (
    _p(1e-6, 1e-10),
    _p(1e-9, 1e-10),
    _p(1e-11, 1e-10),
    _p(1e-11),
    _p(1e-6, cols=False),
)
SAWTOOTH_SLICE = (
    _p(1e-6),
    _p(1e-9, 1e-10),
    _p(1e-11, 1e-10),
    _p(1e-11),
    _p(1e-9, cols=False),
    _p(1e-11, cols=False),
)

#: #1779's own spelling, a and b written into the law, for the row where the
#: spelling decided: the sawtooth at b = 0.
LITERAL = {"sawtooth": (3.0, 0.0)}


def _literal_case(shape: str) -> Case:
    a, b = LITERAL[shape]
    law = CLOCK_LAWS[shape].replace("a*time()-b*Tobs", f"{a!r}*time()-{b!r}*Tobs")
    base = _clock_case(shape, (COVERED,), (_p(1e-6),), "")
    return dataclasses.replace(
        base,
        name=f"clock_{shape}_literal",
        model=CLOCK_NET.format(law=law).replace("    4 b 0.05", f"    4 b {b!r}"),
        params={**base.params, "a": a, "b": b},
        spec=_clock_spec(shape, literal=(a, b)),
        reference=clock_exposure(shape),
        spec_rows=None,
        exclude={},
        axes=dataclasses.replace(base.axes, params=({},)),
        slice=(
            point(1e-9, Uniform(4), CLOCK_COLS),
            point(1e-6, Uniform(4), CLOCK_COLS),
            point(1e-11, Uniform(4), CLOCK_COLS),
            point(1e-6, Uniform(4)),
        ),
        note=(
            f"#1779's {shape} at b = {b!r}, with a and b written into the rate law as the "
            "issue ran it. Spelled this way the previous engine missed the pulse whole, "
            "Y(30) = 0, with no error."
        ),
    )


# ── #1794: steady_state() over a narrow window on a unit-rate counter ───────

COUNTER_WINDOW_NET = """\
begin parameters
    1 kc 1.0
    2 k 100
    3 kd 0.5
end parameters
begin functions
    1 win() if((cobs>5)&&(cobs<5.01),k,0)
end functions
begin species
    1 c() 0
    2 A() 1
    3 B() 0
    4 D() 1
end species
begin reactions
    1 0 1 kc
    2 2 3 win
    3 4 0 kd
end reactions
begin groups
    1 cobs 1
    2 Aobs 2
end groups
"""

COUNTER_WINDOW_SPEC = Spec(
    states=("c()", "A()", "B()", "D()"),
    params=("kc", "k", "kd"),
    rhs=lambda x, s, t, p: {
        "c()": p["kc"],
        "A()": -p["k"] * s[0] * s[1] * x["A()"],
        "B()": p["k"] * s[0] * s[1] * x["A()"],
        "D()": -p["kd"] * x["D()"],
    },
    surfaces=(
        Surface("open", lambda x, t, p: x["c()"] - 5),
        Surface("shut", lambda x, t, p: sympy.Rational(501, 100) - x["c()"]),
    ),
    x0=lambda p: {"c()": 0, "A()": 1, "B()": 0, "D()": 1},
)


def _counter_window_limit(p):
    a = math.exp(-p["k"] * 0.01 / p["kc"])
    return {"A()": a, "B()": 1.0 - a, "D()": 0.0}


# ── #1807: an SBML counter-clock pulse and its onset column ────────────────

COUNTER_ONSET = """\
model m
 compartment C = 1
 species Tc in C, X in C
 Tc = 0; X = 0
 J0: -> Tc; 1
 J1: -> X; k0 + piecewise(piecewise(k1*((Tc-on)/D)^(a-1)*(1-(Tc-on)/D), Tc <= on + D, 0), Tc >= on, 0)
 J2: X -> ; kdeg*X
 a = 1.2; D = 4.0; k1 = 2.0; k0 = 0.1; kdeg = 0.3; on = 3.0
end
"""


def _onset_rhs(x, s, t, p):
    # Off the pulse the power is never taken (the model's piecewise does not
    # evaluate it either): the spec check moves a below 1, where 0^(a-1) fails.
    z = (x["Tc"] - p["on"]) / p["D"]
    pulse = sympy.Piecewise((p["k1"] * z ** (p["a"] - 1) * (1 - z), s[0] * s[1] > 0), (0, True))
    return {"Tc": 1, "X": p["k0"] + pulse - p["kdeg"] * x["X"]}


COUNTER_ONSET_SPEC = Spec(
    states=("Tc", "X"),
    params=("a", "D", "k1", "k0", "kdeg", "on"),
    rhs=_onset_rhs,
    surfaces=(
        Surface("onset", lambda x, t, p: x["Tc"] - p["on"]),
        Surface("end", lambda x, t, p: p["on"] + p["D"] - x["Tc"]),
    ),
    x0=lambda p: {"Tc": 0, "X": 0},
)

_NOTE = (
    "#1779: a counter T at k_clock and X -> Y at a {shape} on u = a*time() - b*Tobs, which "
    "runs at r = a - b*k_clock, centred at t = 25. With b far below the clock's share the "
    "previous engine stalled, timed out or returned wrong columns with no error. Every row's "
    "columns are kx and k_clock; a = 3, b = 1 is #1776's own row, the control."
)

CASES = (
    _clock_case(
        "triangle",
        TRIANGLE_ROWS,
        TRIANGLE_SLICE,
        _NOTE.format(shape="triangle")
        + " Judged by each column's window peak: inside the pulse the k_clock column runs "
        "about 3e4 times its end value.",
    ),
    _clock_case("step", STEP_ROWS, STEP_SLICE, _NOTE.format(shape="step")),
    _clock_case(
        "sawtooth",
        SAWTOOTH_ROWS,
        SAWTOOTH_SLICE,
        _NOTE.format(shape="sawtooth") + " Judged by each column's window peak, as the triangle.",
    ),
    _literal_case("sawtooth"),
    Case(
        name="steady_counter_window",
        family="clock",
        model=COUNTER_WINDOW_NET,
        fmt="net",
        switches=(Switch("open", "state", "jump"), Switch("shut", "state", "jump")),
        params={"kc": 1.0, "k": 100.0, "kd": 0.5},
        t_span=(0.0, 60.0),
        observe=("A()", "B()", "D()"),
        reference=Limit(_counter_window_limit),
        spec=COUNTER_WINDOW_SPEC,
        axes=Axes(
            params=({}, {"kc": 1.0001}),
            rtol=(1e-6, 1e-8),
            grids=(SteadyState("integration"), SteadyState("newton")),
        ),
        slice=(
            point(1e-8, SteadyState("integration")),
            point(1e-6, SteadyState("newton")),
            point(1e-8, SteadyState("newton"), kc=1.0001),
            point(1e-6, SteadyState("integration"), kc=1.0001),
        ),
        judge=Judge(
            converge=False,
            why="a steady state's error is set by steady_state's tol, not its rtol",
        ),
        steady_mask=("A()", "B()", "D()"),
        note=(
            "#1794: A -> B at k = 100 while 5 < c < 5.01, c a counter at kc, and D decays so "
            "the march runs past c = 5. A's steady value is exp(-k*0.01/kc). At kc = 1 the "
            "counter is a clock, and the previous engine's march stepped over the window. The "
            "clock is masked out of the test, as "
            "the steady_state docstring says to do for a write-only accumulator."
        ),
    ),
    Case(
        name="counter_onset_sbml",
        family="clock",
        model=COUNTER_ONSET,
        fmt="antimony",
        switches=(Switch("onset", "state", "bend"), Switch("end", "state", "bend")),
        params={"a": 1.2, "D": 4.0, "k1": 2.0, "k0": 0.1, "kdeg": 0.3, "on": 3.0},
        t_span=(0.0, 10.0),
        observe=("Tc", "X"),
        reference=counter_onset(),
        spec=COUNTER_ONSET_SPEC,
        axes=Axes(rtol=(1e-4, 1e-6, 1e-8), grids=(Uniform(11),), sens=((), ("on",))),
        slice=(
            point(1e-4, Uniform(11), ("on",)),
            point(1e-6, Uniform(11)),
            point(1e-8, Uniform(11)),
        ),
        judge=Judge(),
        exact=True,
        note=(
            "#1807: #750's pulse on a counter clock Tc, k1*s^(a-1)*(1-s) while "
            "on <= Tc <= on + D, as Antimony. The previous engine's onset column was 2.6% off at "
            "rtol 1e-6, and tighter its run made no progress at t = 3."
        ),
    ),
)
