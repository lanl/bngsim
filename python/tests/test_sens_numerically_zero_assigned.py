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
EVENT = """
model left_below
  species S = 1, A = 1, P = 0;
  k = 0.1; k4 = 0.3; e0 = 1e-10;
  J2: A -> ; k*A*S^1.5;
  J4: S -> P; k4*S;
  E1: at (time >= 1): S = -e0;
end
"""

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


def _sens(src, param, method):
    """``("raised", message)`` or ``("returned", run)``, from a fresh Model."""
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(src),
        method="ode",
        sensitivity_params=[param],
        sensitivity_method=method,
    )
    try:
        return "returned", sim.run(**RUN)
    except SimulationError as exc:
        return "raised", str(exc)


def _plain(src, param, value, rtol):
    model = bngsim.Model.from_antimony_string(src)
    model.set_param(param, value)
    run = bngsim.Simulator(model, method="ode", jacobian="fd").run(
        t_span=RUN["t_span"], n_points=RUN["n_points"], rtol=rtol, atol=rtol * 1e-3
    )
    return np.asarray(run.species)


def _right_by_difference(src, param, run):
    """The run's column against a central difference of plain runs, judged
    against the column's own peak: a parameter as small as these makes the
    proportional-response yardstick of ``_fd_sens.mismatches`` far too wide."""
    S = np.asarray(run.sensitivities)[:, :, 0]
    p0 = bngsim.Model.from_antimony_string(src).get_param(param)
    fd = central_difference(lambda v, rtol: _plain(src, param, v, rtol), p0, rtol=1e-11)
    assert not fd.kink.any()
    peak = np.abs(fd.value).max()
    assert fd.err.max() <= 1e-5 * peak, "the difference cannot judge this column"
    return np.abs(S - fd.value).max() <= 1e-4 * peak + fd.err.max()


@pytest.mark.parametrize("method", METHODS)
def test_a_slot_an_event_left_inside_its_atol_is_not_read_at_0(method):
    """The issue: -0.27 and -0.73 for -1 and 0, on both correctors. Refused
    now, or, if it ever runs, right."""
    kind, payload = _sens(EVENT, "e0", method)
    if kind == "returned":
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
    assert "S is below 0 by less than its atol" in detail
    assert "initial state or an event put it there" in detail


@pytest.mark.parametrize("method", METHODS)
def test_turning_the_value_state_reading_off_does_not_bring_it_back(method, monkeypatch):
    """BNGSIM_SENS_AT_VALUE_STATE=0 turns off issue #1298's reading, not the
    marks it reads: #392's snap reads them too."""
    monkeypatch.setenv("BNGSIM_SENS_AT_VALUE_STATE", "0")
    kind, detail = _sens(EVENT, "e0", method)
    assert kind == "raised", "the snap read S at 0 with the hatch off"
    assert "S is below 0 by less than its atol" in detail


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


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "q",
    [
        # Main read S at 0 for the moment S takes to cross back, which is
        # 1e-8 here, and its column was right. That shape outside the band
        # (#1300's weak-source and returning tests) is refused, and this one
        # is now too: each cut step leaves S below 0 with a column entry of
        # about h.
        pytest.param("0.01", id="lifted"),
        # 1e-3 here, and main's dS/dq came back 3.094 for 3.109.
        pytest.param("1e-7", id="lifted-by-a-weak-source"),
    ],
)
def test_a_slot_lifted_back_is_refused_or_right(method, q):
    """The weak source fails on main. The 0.01 row is a control: main was
    right there, and a refusal passes too."""
    src = LIFTED.replace("QV", q)
    kind, payload = _sens(src, "q", method)
    if kind == "returned":
        assert _right_by_difference(src, "q", payload)
