"""Issue #1470: a species an assignment leaves just below 0, inside its atol, is
not read at 0 by the sensitivity RHS.

GH #392's retry snaps every component inside ``(-atol_i, 0)`` to 0 and reads
``J·s + f_p`` there. That is right for a slot the solver's own error took
below 0 (BIOMD0000000833's ``S35`` at -3.75e-36). It is not right for one an
assignment put there: an event's ``S = -e0`` with ``e0 = 1e-10`` at atol 1e-9.
Such a slot is below 0 in earnest. Where a fractional power reads it, the value
RHS reads it at 0 (GH #135), so the run integrates a flow with no slope in S:
S stays at -e0 and P stops. J at 0 keeps the slopes of S's mass-action law
all the same, and the columns read with them came back dS/de0 = -0.27 and
dP/de0 = -0.73 at t = 10, for -1 and 0, with no error.

The snap now declines a slot that issue #1298's reading marks as put below 0 by
an assignment, unless that slot's own entry in the column is exactly 0, where
J's slope in it multiplies nothing. #392's fixture, a declared -1e-30 that
nothing moves, is such a slot. Where it declines, the run is refused, as
#1300 refuses the same shape outside the band.
"""

from __future__ import annotations

import os
import sys

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _fd_sens import central_difference  # noqa: E402

RUN = dict(t_span=(0.0, 10.0), n_points=11, rtol=1e-8, atol=1e-9)
METHODS = ["staggered", "simultaneous"]

# The issue's model. From t = 1 S sits at -e0, inside atol, with nothing moving
# it: dS/de0 = -1, and dA/de0 = dP/de0 = 0.
EVENT_AT = """
model left_below
  species S = 1, A = 1, P = 0;
  k = 0.1; k4 = 0.3; e0 = 1e-10;
  J2: A -> ; k*A*S^1.5;
  J4: S -> P; k4*S;
  E1: at (TRIGGER): S = -e0;
end
"""
EVENT = EVENT_AT.replace("TRIGGER", "time >= 1")

# The refusal's own sentence, which every refusal of this kind carries.
WHY = "is below 0 by less than its atol"

# The same with a source q that lifts S back above 0 after the event.
LIFTED = """
model lifted
  species S = 1, A = 1, P = 0;
  k = 0.1; k4 = 0.3; q = QV; e0 = 1e-10;
  J0: -> S; q;
  J2: A -> ; k*A*S^1.5;
  J4: S -> P; k4*S;
  E1: at (time >= 1): S = -e0;
end
"""


def _sens(src, param, method, run=RUN):
    """``("raised", message)`` or ``("returned", run)``, from a fresh Model."""
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(src),
        method="ode",
        sensitivity_params=[param],
        sensitivity_method=method,
    )
    try:
        return "returned", sim.run(**run)
    except SimulationError as exc:
        return "raised", str(exc)


def _plain(src, param, value, rtol, run=RUN):
    model = bngsim.Model.from_antimony_string(src)
    model.set_param(param, value)
    out = bngsim.Simulator(model, method="ode", jacobian="fd").run(
        t_span=run["t_span"], n_points=run["n_points"], rtol=rtol, atol=rtol * 1e-3
    )
    return np.asarray(out.species)


def _right_by_difference(src, param, result, run=RUN, species=None):
    """The run's column against a central difference of plain runs, judged
    against the column's own peak: a parameter as small as these makes the
    proportional-response yardstick of ``_fd_sens.mismatches`` far too wide.
    ``species`` keeps the comparison to those, where the rest are noise to a
    difference; the default is every species."""
    names = list(result.species_names)
    keep = [names.index(nm) for nm in species] if species else list(range(len(names)))
    S = np.asarray(result.sensitivities)[:, keep, 0]
    p0 = bngsim.Model.from_antimony_string(src).get_param(param)
    fd = central_difference(
        lambda v, rtol: _plain(src, param, v, rtol, run)[:, keep], p0, rtol=1e-11
    )
    assert not fd.kink.any()
    peak = np.abs(fd.value).max()
    assert fd.err.max() <= 1e-5 * peak, "the difference cannot judge this column"
    return np.abs(S - fd.value).max() <= 1e-4 * peak + fd.err.max()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "trigger",
    [
        pytest.param("time >= 1", id="at-a-time"),
        # The same assignment from an event on the state, at t = 0.58.
        pytest.param("A < 0.95", id="on-the-state"),
    ],
)
def test_a_slot_an_event_left_inside_its_atol_is_not_read_at_0(method, trigger):
    """The issue: -0.27 and -0.73 for -1 and 0, on both correctors. Refused
    now, for that reason, or, if it ever runs, right."""
    kind, payload = _sens(EVENT_AT.replace("TRIGGER", trigger), "e0", method)
    if kind == "raised":
        assert WHY in payload
    else:
        S = np.asarray(payload.sensitivities)[:, :, 0]
        names = list(payload.species_names)
        t = np.asarray(payload.time)
        after = t >= 2.0
        assert S[after, names.index("S")] == pytest.approx(-1.0, abs=1e-6)
        assert np.abs(S[after, names.index("P")]).max() <= 1e-6
        assert np.abs(S[after, names.index("A")]).max() <= 1e-6


def test_the_refusal_says_why_a_slot_inside_its_atol_was_not_read_at_0():
    """S = -1e-10 is inside atol 1e-9, where a reader would expect it read as
    0; the message says why it was not."""
    kind, detail = _sens(EVENT, "e0", "staggered")
    assert kind == "raised"
    assert "sensitivity RHS returned a non-finite value" in detail
    assert "S = -1e-10" in detail
    assert "S " + WHY in detail
    assert "initial state, an event or the run it continues put it there" in detail
    assert "they could be wrong" in detail


@pytest.mark.parametrize("method", METHODS)
def test_turning_the_value_state_reading_off_does_not_bring_it_back(method, monkeypatch):
    """BNGSIM_SENS_AT_VALUE_STATE=0 turns off issue #1298's reading, not the
    marks it reads: #392's snap reads them too."""
    monkeypatch.setenv("BNGSIM_SENS_AT_VALUE_STATE", "0")
    kind, detail = _sens(EVENT, "e0", method)
    assert kind == "raised", "the snap read S at 0 with the hatch off"
    assert "S " + WHY in detail


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("param", ["k", "k4"])
def test_a_column_whose_entry_for_the_slot_is_0_is_still_answered(method, param):
    """Control. S's entry is 0 in these columns (the event assigns a number
    that moves with neither), so J's slopes in S multiply nothing and the snap
    reads what the flow has. The sensitivity RHS is non-finite at -1e-10 all
    the same (J's 1.5*k*A*S^0.5 times that 0), so these runs go through the
    snap, and come back right."""
    kind, payload = _sens(EVENT, param, method)
    assert kind == "returned", payload
    assert _right_by_difference(EVENT, param, payload)


def _lifted_closed_form(q, t):
    """dS/dq and dP/dq of LIFTED, as the run defines it: from the event at
    t = 1 the value RHS reads S at 0 while it is below 0, so S rises at q and
    P stops until S is back at 0, at t1 = 1 + e0/q, and S + P rises at q
    throughout. The event's value e0 does not depend on q; t1 does."""
    k4, e0 = 0.3, 1e-10
    t1 = 1.0 + e0 / q
    before = (1 - np.exp(-k4 * t)) / k4
    after = (1 - np.exp(-k4 * (t - t1))) / k4 + (e0 / q) * np.exp(-k4 * (t - t1))
    dS = np.where(t < 1, before, after)
    dP = np.where(t < 1, t - before, t - (1 - np.exp(-k4)) / k4 - dS)
    return dS, dP


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "q, resolved",
    [
        # Main read S at 0 for the moment S takes to cross back, which is
        # 1e-8 here, and its column was right. That shape outside the band
        # (#1300's weak-source and returning tests) is refused, and this one
        # is now too: each cut step leaves S below 0 with a column entry of
        # about h.
        pytest.param("0.01", True, id="lifted"),
        # 1e-3 here, and main's dS/dq came back 3.0942 for 3.1093. A central
        # difference of plain runs is 1.5e-3 of the column's peak uncertain
        # here, too wide to judge A's column, which has no closed form.
        pytest.param("1e-7", False, id="lifted-by-a-weak-source"),
    ],
)
def test_a_slot_lifted_back_is_refused_or_right(method, q, resolved):
    """The weak source fails on main. The 0.01 row is a control: main was
    right there, and a refusal passes too. S's and P's columns are judged by
    their closed forms, and every column by a difference where it resolves
    them."""
    src = LIFTED.replace("QV", q)
    kind, payload = _sens(src, "q", method)
    if kind == "raised":
        assert WHY in payload
        return
    S = np.asarray(payload.sensitivities)[:, :, 0]
    names = list(payload.species_names)
    t = np.asarray(payload.time)
    dS, dP = _lifted_closed_form(float(q), t)
    off = t != 1.0  # the event's own instant
    for name, want in (("S", dS), ("P", dP)):
        got = S[off, names.index(name)]
        assert np.abs(got - want[off]).max() <= 1e-5 * np.abs(want).max(), name
    if resolved:
        assert _right_by_difference(src, "q", payload)


# The rule's cost, from the review: three shapes whose columns main had right
# and the snap now declines. Each is refused for this reason, or right.

# An event that empties X by arithmetic, X = X - 3*Y with X = 3*Y, leaves it
# at -2.8e-17, and its dX/dkd, 0 in exact arithmetic, at a rounding residue
# that is not 0. Main's dA/dkd(10) = 0.00619397, as a central difference has it.
ROUNDED = """
model rounded
  species X = 0.3, Y = 0.1, A = 1, P = 0;
  k = 0.1; kd = 0.7; q = 0.01;
  J0: -> X; q*TQ;
  J1: X -> ; kd*X*(1-TQ);
  J1b: Y -> ; kd*Y;
  J2: A -> P; k*A*X^1.5;
  TQ = 0;
  E1: at (time >= TEV): X = X - 3*Y, TQ = 1;
end
"""

# X's own error takes it below 0, where d/dn of X^n is NaN; S1, which an event
# put at -e0*n, is read only by mass action. Main's dB/dn(50) = -0.0086644.
BESIDE = """
model beside
  species X = 1, B = 0, S1 = 1, W = 0;
  kx = 5; vmax = 1; Kd = 1; n = 4; k1 = 0.05; e0 = 1e-13;
  JX: X -> ; kx*X;
  JB: -> B; vmax*X^n/(Kd + X^n);
  J1: S1 -> W; k1*S1;
  E1: at (time >= 0.5): S1 = -e0*n;
end
"""
BESIDE_RUN = dict(t_span=(0.0, 50.0), n_points=51, rtol=1e-6, atol=1e-12)

# #392's declared slot, with mass action moving it. Main's dB/dn(10) = -0.376908,
# the column of the same run with A = 0.
DECLARED = """
model declared_moved
  species A = -1e-30, B = 1, C = 1, D = 0, W = 0;
  n = 4; Kd = 1; vmax = 1; k2 = 0.5; kc = 0.1;
  JC: C -> ; kc*C;
  JB: -> B; vmax*C^n/(Kd + C^n);
  JA: A + B -> W; k2*A*B;
  JH: -> D; vmax*A^n/(Kd + A^n);
end
"""


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "src, param, run, judged",
    [
        pytest.param(ROUNDED.replace("TEV", "1"), "kd", RUN, None, id="rounded-to-below-0-at-1"),
        pytest.param(
            ROUNDED.replace("TEV", "2.5"), "kd", RUN, None, id="rounded-to-below-0-at-2.5"
        ),
        # X falls to solver noise by t = 50, and S1's and W's columns, about
        # 1e-13, are below the absolute tolerance the run holds them to
        # (atol/n = 2.5e-13): neither a difference nor the run resolves those.
        pytest.param(BESIDE, "n", BESIDE_RUN, ["B"], id="beside-a-slot-the-solver-took-below-0"),
        # A's and W's columns are 0 to 1e-39, which a difference reads as a kink.
        pytest.param(DECLARED, "n", RUN, ["B", "C", "D"], id="declared-and-moved"),
    ],
)
def test_a_declined_snap_is_refused_for_its_reason_or_right(method, src, param, run, judged):
    """Control. Main was right on each; the snap now declines on some (the
    rounded rows on staggered, the slot beside the solver's on simultaneous,
    the declared slot on both). Which corrector declines is set by rounding,
    so either branch passes on either. A refusal names the slot and why. A
    run that returns is right against a difference in the columns it
    resolves, and the rest are within 4 times the absolute tolerance the run
    holds them to, atol/|p| for these species."""
    kind, payload = _sens(src, param, method, run)
    if kind == "raised":
        assert WHY in payload
        return
    assert _right_by_difference(src, param, payload, run, judged)
    if judged is not None:
        S = np.asarray(payload.sensitivities)[:, :, 0]
        rest = [i for i, nm in enumerate(payload.species_names) if nm not in judged]
        p0 = bngsim.Model.from_antimony_string(src).get_param(param)
        assert np.abs(S[:, rest]).max() <= 4 * run["atol"] / abs(p0)


# Why the snap declines even where the run reads the slot where it is: Z,
# declared at -1e-30, makes column n non-finite (d/dn of Z^n), and the event
# puts S at -1e-10 + (n - 4), so dS/dn = 1. The value RHS is finite at S, so
# the run reads abs(S) where S is, with a slope of -1; read at 0, the slope is
# 0. dB/dn(t) = k e^(-1/2) (t - 1) from the event on, 2.7294 at t = 10.
CORNER = """
model corner
  species S = 1, B = 1, Z = -1e-30, D = 0;
  n = 4; Kd = 1; vmax = 1; k = 0.5; e0 = 1e-10; c = 1;
  JH: -> D; vmax*Z^n/(Kd + Z^n);
  JB: B -> ; k*B*abs(S);
  E1: at (time >= 1): S = -e0 + c*(n - 4);
end
"""


@pytest.mark.parametrize("method", METHODS)
def test_a_slot_read_where_it_is_under_a_corner_at_0_is_refused_or_right(method):
    """Main read S at 0 and returned dB/dn = 0 throughout, for 2.7294 at
    t = 10, with no error. Refused now, or, if it ever runs, right."""
    kind, payload = _sens(CORNER, "n", method)
    if kind == "raised":
        assert "column for n is not finite at t = 0" in payload
        assert "no finite derivative at this state" in payload
        return
    S = np.asarray(payload.sensitivities)[:, :, 0]
    t = np.asarray(payload.time)
    want = np.where(t <= 1.0, 0.0, 0.5 * np.exp(-0.5) * (t - 1.0))
    got = S[:, list(payload.species_names).index("B")]
    assert np.abs(got - want).max() <= 1e-5 * want.max()
