"""A pair of crossings inside one step (issue #2071, D14 of #1781's
integrator contract): a state that runs through a narrow band and out of it
again between two of CVODES's step ends, so that the band's one switch reads
the same side at both ends and its root is never seen at a step's end.

D14 owes such a window: after every step the run reads each root at places
inside it, on CVODES's interpolant, and locates and restarts at a crossing it
finds there as at any other (G3). It concedes only a window narrower than the
places' spacing, or one shallower than the run's tolerance. The cases put the
band where the state is fastest, so the window is well conditioned: its edges
are located to the run's error in X over |X'|, as any crossing's are. A band
at the top of an oscillation is not: there a window hidden in one step is a
near graze, whose width is known only to the run's error over its small depth
(``graze_close``'s conditioning, and worse).

The same band is written three ways: a ``.net`` rate law, whose switch is a
signed residual today; an SBML ``piecewise``, a condition today's engine roots
as a boolean (GH #72); and an SBML event triggered by the band, which fires on
each window's opening. Today's engine reads the ``.net`` form's residual inside
a step only where the step spans a quarter of what is left to its next stop
(the look, #998) or 1/64 of it (the screen, PR #1604), and the other two forms'
conditions inside no step: it loses whole windows with no warning."""

from __future__ import annotations

import sympy as sp
from _branchwise import Spec, Surface
from _case import Aligned, Axes, Case, Judge, Switch, Uniform, point
from _closed_forms import BAND_NAMES, band_oscillator

from _cases import _families as F
from _cases.pulse import MOVED_ROW, _known

BAND_NET = """\
begin parameters
    1 m 2.0
    2 w 1.0
    3 c1 1.985
    4 c2 2.015
    5 k 1.0
    6 X0 3.0
    7 V0 2.0
end parameters
begin functions
    1 vx() w*(Vobs-m)
    2 vv() -w*(Xobs-m)
    3 r() if((Xobs-c1)*(c2-Xobs)>0,k,0)
end functions
begin species
    1 X() X0
    2 V() V0
    3 Y() 0
end species
begin reactions
    1 0 1 vx
    2 0 2 vv
    3 0 3 r
end reactions
begin groups
    1 Xobs 1
    2 Vobs 2
end groups
"""

BAND_PIECEWISE = """\
species X, V, Y
m = 2; w = 1; c1 = 1.985; c2 = 2.015; k = 1; X0 = 3; V0 = 2
X = X0; V = V0; Y = 0
J0: -> X; w*(V - m)
J1: -> V; -w*(X - m)
J2: -> Y; piecewise(k, (X - c1)*(c2 - X) > 0, 0)
"""

BAND_EVENT = """\
species X, V, N
m = 2; w = 1; c1 = 1.985; c2 = 2.015; k = 1; X0 = 3; V0 = 2
X = X0; V = V0; N = 0
J0: -> X; w*(V - m)
J1: -> V; -w*(X - m)
E1: at ((X - c1)*(c2 - X) > 0): N = N + 1
"""


def _spec(x: str, v: str, y: str) -> Spec:
    return Spec(
        states=(x, v, y),
        params=BAND_NAMES,
        rhs=lambda s, b, t, p: {
            x: p["w"] * (s[v] - p["m"]),
            v: -p["w"] * (s[x] - p["m"]),
            y: p["k"] * b[0],
        },
        surfaces=(Surface("band", lambda s, t, p: (s[x] - p["c1"]) * (p["c2"] - s[x])),),
        x0=lambda p: {x: p["X0"], v: p["V0"], y: sp.Integer(0)},
    )


PARAMS = {"m": 2.0, "w": 1.0, "c1": 1.985, "c2": 2.015, "k": 1.0, "X0": 3.0, "V0": 2.0}
#: The base band, 0.03 wide in X and so about 0.03 in time where X crosses it at
#: |X'| = A*w = 1; another amplitude and phase (A = 0.78, windows 0.038 wide, 9
#: of them before t = 30); and a band 0.2 wide, whose windows of 0.2 today's run
#: keeps at every rtol.
ROWS = ({}, {"X0": 2.5, "V0": 2.6}, {"c1": 1.9, "c2": 2.1})
GRIDS = (Uniform(4), Uniform(31), Aligned(2))
EDGES = ("c1", "c2", "k")
MOTION = ("w", "X0", "V0")
SPAN = (0.0, 30.0)

JUDGE = Judge(
    k_state=5e3,
    k_sens=5e3,
    why=(
        "Y is k times the time X spends in the band, read off its 20 crossing times (18 on the "
        "row X0 = 2.5), each located only to the run's error in X over |X'|: about 1 at the band, "
        "where X is 2. Y's tolerance, rtol*0.3, is a tenth of X's there, so Y's error runs to "
        "some 20*2/0.3, about 130, times its tolerance for each rtol of X's own relative error, "
        "which grows past rtol over the run's five periods. Over #2071's 480 draws on main, the "
        "worst point kept is "
        "2,236 times its tolerance (rtol 1e-12, aligned2, c1's, c2's and k's columns) against a "
        "median of 1,238, and two that came within 2 times of 5e3 from lower medians (3,183 and "
        "2,647) are left out as near misses: 5e3 is G11's floor judge, as graze_close's, 2.24 "
        "times the worst"
    ),
)
EVENT_JUDGE = Judge(
    k_state=5e3,
    k_sens=5e3,
    why=(
        "X's and V's columns in w, X0 and V0 grow with t, as an oscillator's phase error does "
        "(dX/dw is t times X's speed), and at rtol 1e-12 dX/dw at t = 30 meets the floor every "
        "case meets there (G11): over #2071's 480 draws, up to 745 times its tolerance against a "
        "median of 547, within 1.5 times of the default 1e3, where the near-miss rule would leave "
        "it out. N is a count, right or off by a whole firing, 1e5 times its tolerance or more, "
        "so band_window's 5e3, G11's floor judge, tells the two apart as well"
    ),
)

_CASES = (
    Case(
        name="band_window",
        family="step",
        model=BAND_NET,
        fmt="net",
        switches=(Switch("band", "state", "jump"),),
        params=PARAMS,
        t_span=SPAN,
        observe=("X()", "V()", "Y()"),
        reference=band_oscillator(),
        spec=_spec("X()", "V()", "Y()"),
        axes=Axes(params=ROWS, grids=GRIDS, sens=((), EDGES, MOTION)),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), EDGES),
            point(1e-10, Aligned(2), MOTION),
            point(1e-12, Uniform(31), ()),
            point(1e-8, Uniform(4), (), X0=2.5, V0=2.6),
            point(1e-6, Uniform(31), (), c1=1.9, c2=2.1),
        ),
        judge=JUDGE,
        timeout=20.0,
        note=(
            "A harmonic oscillator about m = 2, X' = w*(V - m) and V' = -w*(X - m) from "
            "(X0, V0), and Y grows at k while (X - c1)*(c2 - X) > 0: X runs through the band "
            "(1.985, 2.015) twice a period where it is fastest, a window of 0.03 each time, 10 "
            "over the run. At rtol 1e-6 and 1e-8 CVODES's steps here often outrun a window, which "
            "then opens and closes inside one step: the band's residual reads the same side at "
            "both its ends, and today's run loses 7 of the 10 windows at rtol 1e-6 and 6 at 1e-8, "
            "with no warning (D14)."
        ),
    ),
    Case(
        name="band_window_sbml",
        family="step",
        model=BAND_PIECEWISE,
        fmt="antimony",
        switches=(Switch("band", "state", "jump"),),
        params=PARAMS,
        t_span=SPAN,
        observe=("X", "V", "Y"),
        reference=band_oscillator(("X", "V", "Y")),
        spec=_spec("X", "V", "Y"),
        axes=Axes(params=ROWS[:1], grids=GRIDS, sens=((), EDGES)),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), EDGES),
            point(1e-10, Aligned(2), ()),
            point(1e-12, Aligned(2), EDGES),
        ),
        judge=JUDGE,
        timeout=20.0,
        note=(
            "band_window as an SBML piecewise, whose condition today's engine roots as a "
            "boolean (GH #72), never as the signed residual its screen reads (D14, G12)."
        ),
    ),
    Case(
        name="band_window_event",
        family="event",
        model=BAND_EVENT,
        fmt="antimony",
        switches=(Switch("E1", "state", "jump"),),
        params=PARAMS,
        t_span=SPAN,
        observe=("X", "V", "N"),
        reference=band_oscillator(("X", "V", "N"), count=True),
        axes=Axes(params=ROWS[:1], grids=GRIDS, sens=((), MOTION)),
        slice=(
            point(1e-6, Uniform(4), ()),
            point(1e-8, Uniform(31), MOTION),
            point(1e-10, Aligned(2), ()),
            point(1e-12, Uniform(31), ()),
        ),
        judge=EVENT_JUDGE,
        timeout=20.0,
        note=(
            "band_window's band as an SBML event's trigger, which adds 1 to N as each window "
            "opens: 10 firings over the run, each a pair of the trigger's crossings that one "
            "step can hold (D14, G12). N's columns are 0, and so are X's and V's in c1, c2 and k: "
            "the columns run are w's, X0's and V0's, which X and V carry across the firings."
        ),
    ),
)


# ── The marks: what each fails with on main, and the issue whose fix flips it ─
#
# Over #2071's 480 draws on main 4d590ea9, each of these failed every run.

PAIR_LOST = (
    AssertionError,
    "#2055: X runs through the band and out of it again inside one step, the band's switch "
    "reads one side at both of the step's ends, and the run returns Y short by whole windows "
    "with no warning, where D14 owes each window found and its crossings located",
)
PAIR_UNFIRED = (
    AssertionError,
    "#2056: X runs through the band and out of it again inside one step, the trigger reads "
    "false at both of the step's ends, and the event does not fire: N comes back short with no "
    "warning, where D14 owes each window found and the event fired at its opening",
)
LOOSE = ("1e-06", "1e-08")
UNIFORM = ("u4", "u31")
MOVED = (1799, MOVED_ROW)

MARKS = {
    "band_window": {
        (2055, PAIR_LOST): [
            *(({}, sens, LOOSE, UNIFORM) for sens in ((), EDGES, MOTION)),
            *(({"X0": 2.5, "V0": 2.6}, sens, LOOSE, UNIFORM) for sens in ((), EDGES)),
            ({"X0": 2.5, "V0": 2.6}, MOTION, ("1e-06",), UNIFORM),
        ],
        MOVED: [(row, MOTION, ("1e-12",), ("aligned2",)) for row in ROWS],
    },
    "band_window_sbml": {
        (2055, PAIR_LOST): [({}, sens, LOOSE, UNIFORM) for sens in ((), EDGES)],
    },
    "band_window_event": {
        (2056, PAIR_UNFIRED): [({}, (), ("1e-06",), UNIFORM), ({}, MOTION, LOOSE, UNIFORM)],
        MOVED: [({}, MOTION, ("1e-12",), ("aligned2",))],
    },
}


def _marked(case: Case) -> Case:
    table = MARKS.get(case.name)
    return F.with_marks(case, _known(case, table)) if table else case


CASES = tuple(_marked(c) for c in _CASES)
