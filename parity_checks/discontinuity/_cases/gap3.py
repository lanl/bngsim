"""The integrator contract's gaps (issue #2046, phase 3.1 of #1781), part 3:
the compiled code's plain runs beside the interpreter's on every state-switch
case (G12), the JAX path on a time pulse and on a state switch, and the
steady-state solver on a state switch and on a clock window (G12, D9), N
copies of one step switch (#1781's "many switches" risk), Zeno behaviour on a
state switch whose gaps shrink geometrically (G10, D6), and a joint
classification with two solutions (D16). The near ties, a state
crossing within the run's accuracy of an instant, are rows of part 2's tie
cases (``gap2.py``).

The contract (``docs/development/integrator-contract.md``) lists guarantees no
case checked; each case here checks one, against a closed form, a limit or an
owed refusal, before phase 3's engine relies on it."""

from __future__ import annotations

import dataclasses
import math

from _branchwise import Spec, Surface
from _case import Axes, Case, Judge, SteadyState, Switch, Uniform, point
from _closed_forms import (
    ClosedForm,
    joint_corner,
    many_switches,
    state_step,
    twisting,
    twisting_tinf,
    window_decay,
)
from _reference import Limit, Owed

from _cases import _families as F
from _cases import _flips
from _cases.gap2 import JOINT_NET
from _cases.pulse import ALL as WINDOW_COLS
from _cases.pulse import WINDOW_NET, WINDOW_SPEC, _known
from _cases.step import STATE_STEP_NET, STATE_STEP_SPEC

# ── G12: the compiled code's plain runs beside the interpreter's ─────────────
#
# ``ode``'s plain runs below 256 species are the interpreter's (ExprTk), where
# bngsim's own choice put them when the suite was built (``_sweep.codegen_of``;
# since #2167 bngsim compiles every model by default, which is the twin's run),
# and its column runs the compiled code's, since the interpreter takes no columns
# (``codegen=False`` with columns is a UsageError). The one pair the ``ode``
# points lack is the compiled code's plain run, and every case with a state
# switch gets it as a twin of each plain point (``Axes.plain_engines``).

#: The engine each state-switch case's plain points are twinned on.
TWIN = "ode-compiled"
#: State-switch cases left untwinned, each with its reason.
UNTWINNED = {
    "cube_switch": "it runs both engines already, ode-interpreted and ode-compiled",
    "graze_exact": "it sweeps no plain run, whose Y would read the graze's own error",
    "many_switches_300": "its 600 species pass codegen's 256, so ode's plain runs compile",
    "many_switches_3000": "its 6,000 species pass codegen's 256, so ode's plain runs compile",
}


def wants_twin(case: Case) -> bool:
    """Whether ``case`` gets the compiled twins of its plain points: it has a
    state switch, runs on ``ode``, and is not left out (``UNTWINNED``)."""
    return (
        any(s.reads == "state" for s in case.switches)
        and "ode" in case.axes.engines
        and case.name not in UNTWINNED
    )


def with_twins(case: Case) -> Case:
    """``case`` with its plain points twinned on ``TWIN``: each twin carries
    the mark its ``ode`` point carries (the draws say where the two differ),
    and the slice takes the twin of its first plain point."""
    if not wants_twin(case):
        return case
    axes = dataclasses.replace(case.axes, plain_engines=(TWIN,))
    twinned = dataclasses.replace(case, axes=axes)
    known = dict(case.known)
    for p in case.points():
        if not p.sens and p.engine == "ode" and case.key(p) in case.known:
            known[twinned.key(dataclasses.replace(p, engine=TWIN))] = case.known[case.key(p)]
    # The slice's first plain point whose twin the flip table keeps, else the
    # sweep's.
    plain = [p for p in (*case.slice, *case.points()) if not p.sens and p.engine == "ode"]
    first = next(
        p for p in plain if twinned.key(dataclasses.replace(p, engine=TWIN)) not in _flips.ALL
    )
    return dataclasses.replace(
        twinned, known=known, slice=(*case.slice, dataclasses.replace(first, engine=TWIN))
    )


# ── G12, D9: the JAX path on a time pulse and on a state switch ──────────────

#: The refusal the JAX path owes a state switch (D9): ``run_diffrax`` refuses
#: one by name, telling the caller to run with ``method="ode"``.
JAX_REFUSAL = Owed(
    "run_diffrax cannot follow a switch on the state, and refuses it by name (D9)",
    "UsageError",
    "usage.method_unsupported",
)


def _diffrax_state():
    base = state_step()
    return ClosedForm(base.fn, base.crossings_fn, owes=lambda p, sens: JAX_REFUSAL)


# ── G12, D9: the steady-state solver on a state switch and a clock window ────

SWITCH_NET = """\
begin parameters
    1 th 1.5
    2 s_hi 1.0
    3 s_lo 0.5
    4 kd 1.0
end parameters
begin functions
    1 src() if(Xobs<th,s_hi,s_lo)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 src
    2 1 0 kd
end reactions
begin groups
    1 Xobs 1
end groups
"""

SWITCH_SPEC = Spec(
    states=("X()",),
    params=("th", "s_hi", "s_lo", "kd"),
    rhs=lambda x, s, t, p: {
        "X()": p["s_lo"] + (p["s_hi"] - p["s_lo"]) * s[0] - p["kd"] * x["X()"],
    },
    surfaces=(Surface("X<th", lambda x, t, p: p["th"] - x["X()"]),),
    x0=lambda p: {"X()": 0},
)


def _switch_rest(p: dict) -> dict[str, float]:
    """Where ``X' = if(X < th, s_hi, s_lo) - kd*X`` from 0 comes to rest: at
    s_hi/kd short of th, at s_lo/kd past it, and on th itself where each side's
    flow points into it, a slide's rest (Filippov's)."""
    below, above = p["s_hi"] / p["kd"], p["s_lo"] / p["kd"]  # each branch's own rest
    return {"X()": below if below < p["th"] else above if above > p["th"] else p["th"]}


def _slide_rest(p: dict) -> dict[str, float]:
    if not p["s_lo"] / p["kd"] < p["th"] < p["s_hi"] / p["kd"]:
        raise ValueError(f"the slide's rows need s_lo/kd < th < s_hi/kd, not {p}")
    return _switch_rest(p)


#: Newton's refusal where the branches its root's signs give do not settle
#: (D9). D9 names no code, so any ``SimulationError`` is taken.
NEWTON_REFUSAL = Owed(
    "the rest lies on the surface, where neither branch's root agrees with its own signs: "
    "the branches Newton solves on do not settle, and D9 owes a refusal by name",
    "SimulationError",
)

#: The slide's rows: each branch's own rest lies on the other side of th
#: (s_lo/kd < th < s_hi/kd), so X comes to rest on th.
SLIDE_ROWS = ({}, {"s_hi": 3.0, "s_lo": 1.0})

CLOCK_WINDOW_NET = """\
begin parameters
    1 kc 2.0
    2 k 100.0
    3 kd 0.5
    4 c1 5.0
    5 c2 5.01
end parameters
begin functions
    1 win() if((cobs>c1)&&(cobs<c2),k,0)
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
end groups
"""

CLOCK_WINDOW_SPEC = Spec(
    states=("c()", "A()", "B()", "D()"),
    params=("kc", "k", "kd", "c1", "c2"),
    rhs=lambda x, s, t, p: {
        "c()": p["kc"],
        "A()": -p["k"] * s[0] * s[1] * x["A()"],
        "B()": p["k"] * s[0] * s[1] * x["A()"],
        "D()": -p["kd"] * x["D()"],
    },
    surfaces=(
        Surface("open", lambda x, t, p: x["c()"] - p["c1"]),
        Surface("shut", lambda x, t, p: p["c2"] - x["c()"]),
    ),
    x0=lambda p: {"c()": 0, "A()": 1, "B()": 0, "D()": 1},
)


def _clock_window_rest(p: dict) -> dict[str, float]:
    a = math.exp(-p["k"] * (p["c2"] - p["c1"]) / p["kc"])
    return {"A()": a, "B()": 1.0 - a, "D()": 0.0}


STEADY_JUDGE = Judge(
    converge=False, why="a steady state's error is set by steady_state's tol, not its rtol"
)

# ── #1781's "many switches": N copies of one step switch ────────────────────


def many_net(n: int) -> str:
    """``X_i -> 0`` at k from ``xi_i = x0*exp(s*i/n)``, and ``0 -> Y_i`` at k1
    once ``X_i < th``, for i < n: n independent copies of one step switch."""
    params = ["    1 k 0.2", "    2 th 1.0", "    3 k1 1.0", "    4 x0 2.0", "    5 s 4.0"]
    params += [f"    {6 + i} xi{i} x0*exp(s*{i}/{n})" for i in range(n)]
    funcs = [f"    {i + 1} y{i}() if(X{i}obs<th,k1,0)" for i in range(n)]
    species = [f"    {i + 1} X{i}() xi{i}" for i in range(n)]
    species += [f"    {n + i + 1} Y{i}() 0" for i in range(n)]
    reactions = [f"    {i + 1} {i + 1} 0 k" for i in range(n)]
    reactions += [f"    {n + i + 1} 0 {n + i + 1} y{i}" for i in range(n)]
    groups = [f"    {i + 1} X{i}obs {i + 1}" for i in range(n)]
    blocks = (
        ("parameters", params),
        ("functions", funcs),
        ("species", species),
        ("reactions", reactions),
        ("groups", groups),
    )
    return "".join(f"begin {b}\n" + "\n".join(lines) + f"\nend {b}\n" for b, lines in blocks)


#: Copy i crosses at (ln 2 + s*i/n)/0.2: at s = 4 spread from 3.47 to 22.8
#: (n = 30), 23.4 (n = 300) or 23.5 (n = 3,000); at s = 0 all at 3.47, one
#: batch of n crossings.
MANY_ROWS = ({}, {"s": 0.0})
MANY_COLS = ("k", "th")
MANY_TIMEOUT = {30: 20.0, 300: 60.0, 3000: 600.0}


def _last(n: int) -> float:
    """When the last copy crosses at s = 4: (ln 2 + 4*(n - 1)/n)/0.2."""
    return (math.log(2.0) + 4.0 * (n - 1) / n) / 0.2


def _many(n: int) -> Case:
    full = n == 30
    plain_only = n == 3000
    rtol = (1e-6, 1e-8, 1e-10, 1e-12) if not plain_only else (1e-8,)
    grids = (Uniform(4), Uniform(31)) if full else (Uniform(4),)
    sens = ((),) if plain_only else ((), MANY_COLS)
    slice_ = (
        # The batch row: about 26 s a run, where the spread row's 91 s would cost every PR.
        (point(1e-8, Uniform(4), (), s=0.0),)
        if plain_only
        else (
            # At n = 300 the spread row's rtol 1e-6 points carry its convergence
            # rows (the flip table's carrier_many_low): the batch row takes 1e-6.
            point(1e-6, Uniform(4), (), **({} if full else {"s": 0.0})),
            point(1e-8, grids[-1], MANY_COLS),
            point(1e-10, Uniform(4), (), **({"s": 0.0} if full else {})),
            point(1e-12, grids[-1], MANY_COLS, s=0.0),
        )
    )
    return Case(
        name=f"many_switches_{n}",
        family="step",
        model=many_net(n),
        fmt="net",
        switches=tuple(Switch(f"X{i}<th", "state", "jump") for i in range(n)),
        params={"k": 0.2, "th": 1.0, "k1": 1.0, "x0": 2.0, "s": 4.0},
        t_span=(0.0, 30.0),
        observe=tuple(f"{x}{i}()" for x in ("X", "Y") for i in range(n)),
        reference=many_switches(n),
        axes=Axes(params=MANY_ROWS, rtol=rtol, grids=grids, sens=sens),
        slice=slice_,
        timeout=MANY_TIMEOUT[n],
        note=(
            f"{n} independent copies of one step switch (#1781's 'many switches' risk, "
            "#1727): X_i decays from x0*exp(s*i/n) at k, and Y_i grows at k1 once X_i < th. "
            f"At s = 4 the copies cross one at a time, spread from 3.47 to {_last(n):.1f}; at s = 0 all "
            "at once, at 3.47, one batch of n crossings. Its run times are the record phase "
            "3.12 (#2059) compares the new engine's against."
            + (
                " Plain runs at one rtol only: on main each takes about 26 s (s = 0) and 91 s "
                "(s = 4), medians of 480 runs twelve at a time."
                if plain_only
                else ""
            )
        ),
    )


# ── G10, D6: Zeno behaviour on a state switch, with geometric gaps ──────────

TWIST_NET = """\
begin parameters
    1 a 2.0
    2 b 1.0
    3 cP 10.0
    4 cQ 10.0
    5 x0 0.5
    6 v0 1.0
    7 P0 cP+x0
    8 Q0 cQ+v0
end parameters
begin functions
    1 pr() Qobs-cQ
    2 qr() -a*if(Pobs>cP,1,-1)-b*if(Qobs>cQ,1,-1)
end functions
begin species
    1 P() P0
    2 Q() Q0
end species
begin reactions
    1 0 1 pr
    2 0 2 qr
end reactions
begin groups
    1 Pobs 1
    2 Qobs 2
end groups
"""

#: (a, b) with q = sqrt((a - b)/(a + b)) of 0.577, 0.707 and 1/3: the
#: crossings accumulate at t_inf = 3.98, 4.30 and 4.45, inside the window.
TWIST_ROWS = ({}, {"a": 3.0}, {"a": 1.25})
TWIST_END = 10.0

# ── The cases ───────────────────────────────────────────────────────────────


def _steady(
    name,
    family,
    model,
    switches,
    params,
    observe,
    reference,
    spec,
    rows,
    grids,
    slice_,
    note,
    mask=(),
):
    return Case(
        name=name,
        family=family,
        model=model,
        fmt="net",
        switches=switches,
        params=params,
        t_span=(0.0, 30.0),
        observe=observe,
        reference=reference,
        spec=spec,
        axes=Axes(params=rows, rtol=(1e-6, 1e-8), grids=grids),
        slice=slice_,
        judge=STEADY_JUDGE,
        steady_mask=mask,
        note=note,
    )


INTEGRATION, NEWTON = SteadyState("integration"), SteadyState("newton")
SWITCH_PARAMS = {"th": 1.5, "s_hi": 1.0, "s_lo": 0.5, "kd": 1.0}
SWITCH = (Switch("X<th", "state", "jump"),)

_CASES = (
    Case(
        name="diffrax_window",
        family="pulse",
        model=WINDOW_NET,
        fmt="net",
        switches=(Switch("on", "time", "jump"), Switch("off", "time", "jump")),
        params={"kx": 1.0, "t_on": 7.3, "t_off": 12.1},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=window_decay("X()", "Y()", 10.0),
        spec=WINDOW_SPEC,
        axes=Axes(
            params=({}, {"t_off": 7.31}, {"t_on": 10.0, "t_off": 20.0}),
            rtol=(1e-6, 1e-8, 1e-10),
            grids=(Uniform(4), Uniform(31)),
            engines=("diffrax",),
        ),
        slice=(
            point(1e-6, Uniform(4), engine="diffrax"),
            point(1e-8, Uniform(31), engine="diffrax", t_off=7.31),
            point(1e-10, Uniform(31), engine="diffrax", t_on=10.0, t_off=20.0),
        ),
        note=(
            "time_window on the JAX path (run_diffrax): a rate switched on and off at two times, "
            "which it splits its run at (G12, D9), wide, a hundredth wide, and on the uniform "
            "grids' points. Plain runs on uniform grids, as run_diffrax takes; time_window has "
            f"the ode engine's points and its columns of {', '.join(WINDOW_COLS)}."
        ),
    ),
    Case(
        name="diffrax_state",
        family="step",
        model=STATE_STEP_NET,
        fmt="net",
        switches=(Switch("X>th", "state", "jump"),),
        params={"k1": 0.2, "k2": 1.0, "th": 3.0},
        t_span=(0.0, 30.0),
        observe=("X()", "Y()"),
        reference=_diffrax_state(),
        spec=STATE_STEP_SPEC,
        axes=Axes(
            params=({}, {"th": 9.0}),
            grids=(Uniform(4), Uniform(31)),
            engines=("diffrax",),
        ),
        slice=(
            point(1e-6, Uniform(4), engine="diffrax"),
            point(1e-8, Uniform(31), engine="diffrax", th=9.0),
            point(1e-10, Uniform(4), engine="diffrax"),
            point(1e-12, Uniform(31), engine="diffrax"),
        ),
        note=(
            "step_state on the JAX path: X switches its own rate as it falls through th. "
            "run_diffrax cannot locate a crossing on the state, and D9 owes its refusal by name "
            "(a UsageError, usage.method_unsupported), never a step over the switch."
        ),
    ),
    _steady(
        "steady_switch",
        "step",
        SWITCH_NET,
        SWITCH,
        SWITCH_PARAMS,
        ("X()",),
        Limit(_switch_rest),
        SWITCH_SPEC,
        ({}, {"s_hi": 2.0, "s_lo": 1.8}),
        (INTEGRATION, NEWTON),
        (
            point(1e-6, INTEGRATION),
            point(1e-8, NEWTON),
            point(1e-8, INTEGRATION, s_hi=2.0, s_lo=1.8),
            point(1e-6, NEWTON, s_hi=2.0, s_lo=1.8),
        ),
        "X' = if(X < th, s_hi, s_lo) - kd*X from 0, by steady_state() (G12, D9). The base row "
        "comes to rest at s_hi/kd = 1, short of th, on the branch it starts on; at s_hi = 2, "
        "s_lo = 1.8, X crosses th at ln 4 and rests at s_lo/kd = 1.8 on the other branch: "
        "integration crosses on its way, and Newton's root on the start's branch, 2, lies past "
        "th, so its signs send it to the other.",
    ),
    _steady(
        "steady_slide",
        "slide",
        SWITCH_NET,
        SWITCH,
        {**SWITCH_PARAMS, "s_hi": 2.0},
        ("X()",),
        Limit(_slide_rest),
        None,  # steady_switch checks this text where the run crosses th; here it sits on th
        SLIDE_ROWS,
        (INTEGRATION,),
        (point(1e-6, INTEGRATION), point(1e-8, INTEGRATION, s_hi=3.0, s_lo=1.0)),
        "The same law with s_lo/kd < th < s_hi/kd: X rises to th, where each side's flow "
        "points into it, and rests there, a slide's rest (Filippov's, D4). Steady state by "
        "integration runs the time-course engine, which follows the slide (D4 (a)), so the "
        "rest is owed, and converged=True with it (G12).",
    ),
    _steady(
        "steady_slide_newton",
        "slide",
        SWITCH_NET,
        SWITCH,
        {**SWITCH_PARAMS, "s_hi": 2.0},
        ("X()",),
        Limit(_slide_rest, owes=lambda p, sens: NEWTON_REFUSAL),
        None,  # steady_switch checks this text where the run crosses th; here it sits on th
        SLIDE_ROWS,
        (NEWTON,),
        (point(1e-6, NEWTON), point(1e-8, NEWTON, s_hi=3.0, s_lo=1.0)),
        "steady_slide by Newton: its root on the branch below th, s_hi/kd, lies above th, and "
        "its root above, s_lo/kd, below it, so the branches its signs give never settle, and "
        "D9 owes a refusal by name. D9 names no code, so any SimulationError is taken.",
    ),
    _steady(
        "steady_clock_window",
        "clock",
        CLOCK_WINDOW_NET,
        (Switch("open", "state", "jump"), Switch("shut", "state", "jump")),
        {"kc": 2.0, "k": 100.0, "kd": 0.5, "c1": 5.0, "c2": 5.01},
        ("A()", "B()", "D()"),
        Limit(_clock_window_rest),
        CLOCK_WINDOW_SPEC,
        ({}, {"kc": 0.5}, {"c2": 6.0, "k": 1.0}),
        (INTEGRATION,),
        (
            point(1e-6, INTEGRATION),
            point(1e-8, INTEGRATION, kc=0.5),
            point(1e-8, INTEGRATION, c2=6.0, k=1.0),
        ),
        "steady_counter_window's march at clock rates other than 1 (D7 schedules a clock at "
        "any constant rate): A -> B at k while c1 < c < c2, c a counter at kc, D decaying so "
        "the march runs past the window. A rests at exp(-k*(c2 - c1)/kc): the window 0.005 "
        "wide in time at kc = 2, 0.02 at kc = 0.5, and 0.5 at c2 = 6, k = 1. The clock is "
        "masked out of the test, as steady_counter_window's is. By integration only: the "
        "rest depends on the path through the window, and a root on a fixed branch vector, "
        "D9's Newton, sees none of it (outside the window every A is a root); main's newton "
        "method marches here, some 400 steps, so its rows would check that march, not Newton.",
        mask=("A()", "B()", "D()"),
    ),
    *(_many(n) for n in (30, 300, 3000)),
    Case(
        name="zeno_state",
        family="step",
        model=TWIST_NET,
        fmt="net",
        switches=(Switch("P>cP", "state", "jump"), Switch("Q>cQ", "state", "jump")),
        params={"a": 2.0, "b": 1.0, "cP": 10.0, "cQ": 10.0, "x0": 0.5, "v0": 1.0},
        t_span=(0.0, TWIST_END),
        observe=("P()", "Q()"),
        reference=twisting(),
        # No spec: every run owes a refusal, so there is no state to compare.
        axes=Axes(params=TWIST_ROWS, grids=(Uniform(4), Uniform(31)), sens=((), ("a", "b"))),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("a", "b")),
            point(1e-10, Uniform(4), (), a=3.0),
            point(1e-12, Uniform(31), (), a=1.25),
        ),
        timeout=20.0,
        note=(
            "The twisting oscillator, x'' = -a*sign(x) - b*sign(x'), a > b > 0, as two species "
            "shifted so they stay positive (P = cP + x, Q = cQ + x'): each crossing of x = 0 "
            "comes at q = sqrt((a - b)/(a + b)) times the last one's speed, so the gaps shrink "
            "geometrically and the crossings of both switches accumulate at t_inf (3.98, 4.30 "
            "and 4.45 here). Zeno behaviour on a state switch, each gap of one switch a fraction "
            "of its last "
            "(D6 (b)'s first clause): every window reaches t_inf, so every point owes D6's "
            "refusal, solver.chattering, whatever K and the floor come to be."
        ),
    ),
    Case(
        name="joint_corner",
        family="coincident",
        model=JOINT_NET,
        fmt="net",
        switches=(Switch("X>c1", "state", "jump"), Switch("Z>c2", "state", "jump")),
        params={"c1": 1.37, "c2": 1.37, "p": -1.0, "q": -1.0},
        t_span=(0.0, 5.0),
        observe=("X()", "Z()"),
        reference=joint_corner(),
        # No spec: every run owes a refusal, so there is no state to compare.
        axes=Axes(
            params=({}, {"p": -2.0, "q": -0.5}),
            grids=(Uniform(4), Uniform(31)),
            sens=((), ("p", "q"), ("c1", "c2")),
        ),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), ("p", "q")),
            point(1e-10, Uniform(4), ("c1", "c2"), p=-2.0, q=-0.5),
            point(1e-12, Uniform(31), ()),
        ),
        timeout=1.0,
        note=(
            "joint_pair's X' = if(Z > c2, p, 1) and Z' = if(X > c1, q, 1) with p and q both "
            "negative: X and Z reach their thresholds together at t = c1, where reading each "
            "switch with the other on the branch the rule gives has two solutions (X on and Z "
            "back, or Z on and X back), and the condition as written, both below, carries both "
            "across. No one answer: every point owes a refusal by name, solver.branch_not_unique "
            "(D16, as D5 for two slides' joint branch). The run is cut at 1 s: on main it chatters at the corner "
            "until its budget runs out."
        ),
    ),
)

for _c in _CASES:
    if _c.name == "zeno_state":
        for _r in _c.rows():
            if not twisting_tinf(_c.values(_r)) < TWIST_END:
                raise ValueError(f"zeno_state: {_c.row_id(_r)} ends before its t_inf")


# ── The marks: what each fails with on main, and the issue whose fix flips it ─

ALL = ("1e-06", "1e-08", "1e-10", "1e-12")
STEADY = ("1e-06", "1e-08")

ZENO_RESTED = (
    "SimulationError",
    "#2057: Zeno behaviour on a state switch is refused as come to rest on the surface "
    "(run.failed, #1548's rest) as its crossings accumulate, where D6 owes solver.chattering",
)
ZENO_COLS = (
    "SensitivityRefusedForParametersError",
    "#2057: at rtol 1e-12, a's and b's columns are refused by parameters before the run "
    "comes to rest, the state held within a few ulp of the surface it approaches too slowly "
    "for any step, where D6 owes solver.chattering",
)
SLIDE_REST = (
    AssertionError,
    "#2058: steady state by integration comes to the slide's rest, right, but reports "
    "converged=False, where the rest is owed (D4 (a), G12)",
)
NEWTON_REST = (
    AssertionError,
    "#2058: Newton returns the slide's rest with converged=False, where D9 owes a refusal by "
    "name: the branches its root's signs give never settle",
)

CORNER_STALL = (
    "SimulationTimeout",
    "#2055: at the joint corner, where reading the two switches together has two answers, the "
    "run chatters until the case's 1 s runs out, where D16 owes solver.branch_not_unique",
)
CORNER_COLS = (
    "SensitivityRefusedForParametersError",
    "#2055: c1's and c2's columns are refused by parameters, the two switches read as crossing "
    "at one instant (sens.refused_for_parameters), where D16 owes the run's own refusal, "
    "solver.branch_not_unique",
)
CORNER_RETURNED = (
    AssertionError,
    "#2055: the run returns one of the corner's two answers (Z on and X back) with no warning, "
    "where D16 owes solver.branch_not_unique",
)
CORNER_ROW = {"p": -2.0, "q": -0.5}
LOOSE = ("1e-06", "1e-08", "1e-10")

MARKS = {
    "joint_corner": {
        (2055, CORNER_STALL): [({}, sens, ALL, ("u4", "u31")) for sens in ((), ("p", "q"))]
        + [
            ({}, ("c1", "c2"), ("1e-06",), ("u4",)),
            ({}, ("c1", "c2"), ("1e-08",), ("u31",)),
        ],
        (2055, CORNER_COLS): [
            ({}, ("c1", "c2"), ("1e-06",), ("u31",)),
            ({}, ("c1", "c2"), ("1e-08",), ("u4",)),
        ],
        (2055, CORNER_RETURNED): [
            (CORNER_ROW, (), ALL, ("u4", "u31")),
            (CORNER_ROW, ("p", "q"), LOOSE, ("u4", "u31")),
            (CORNER_ROW, ("c1", "c2"), LOOSE, ("u4", "u31")),
        ],
    },
    "zeno_state": {
        (2057, ZENO_RESTED): [(row, (), ALL, ("u4", "u31")) for row in TWIST_ROWS]
        + [(row, ("a", "b"), ALL[:3], ("u4", "u31")) for row in TWIST_ROWS],
        (2057, ZENO_COLS): [(row, ("a", "b"), ("1e-12",), ("u4", "u31")) for row in TWIST_ROWS],
    },
    "steady_slide": {
        (2058, SLIDE_REST): [(row, (), STEADY, ("steady-integration",)) for row in SLIDE_ROWS]
    },
    "steady_slide_newton": {
        (2058, NEWTON_REST): [(row, (), STEADY, ("steady-newton",)) for row in SLIDE_ROWS]
    },
}


def _marked(case: Case) -> Case:
    table = MARKS.get(case.name)
    return F.with_marks(case, _known(case, table)) if table else case


CASES = tuple(_marked(c) for c in _CASES)
