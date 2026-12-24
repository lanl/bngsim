"""An event at the instant the state crosses a threshold, with sensitivities (issue #2428).

A parameter that moves the two apart has a derivative only where the order of the two does not
matter. The run may find the crossing at the event's time, just before it, or not at all, the event
having moved the state off the threshold a rounding error short of it. Each column is judged
against the slopes of plain runs on either side: the column must have the value where the two
agree, and be refused where they differ.
"""

import bngsim
import numpy as np
import pytest

CONSTANT = "k"  # the crossing is then at a time known beforehand
STATE = "k*(1 + p*q)"  # and here a root the run must find
FASTER = "k*(1 + 0.5*p)"  # as here, where the switch changes how fast X grows

E0 = {"a double before": 4.999999999999999, "at": 5.0, "a double after": 5.000000000000001}

TIMES = [0.0, 5.3, 8.13]


def _text(growth, rate, event, e0):
    return f"""
        species X, Y
        X = 0; Y = 0
        JX: -> X; {growth}
        p := piecewise(1, X > a, 0)
        q := piecewise(1, X > b, 0)
        g := piecewise(1, time >= c, 0)
        JY: -> Y; {rate}
        E0: at (time >= e0): {event}
        k = 0.2; a = 1; D = 1.5; b = 1.5; c = 5.7; e0 = {e0!r}
    """


def _plain(text, name=None, value=None):
    model = bngsim.Model.from_antimony_string(text)
    if name is not None:
        model.set_param(name, value)
    sim = bngsim.Simulator(model, switches="held")
    return np.asarray(sim.run(sample_times=TIMES, rtol=1e-10, atol=1e-12).species)[1:]


def _slopes(text, name):
    value = bngsim.Model.from_antimony_string(text).get_param(name)
    at = _plain(text)
    return [(_plain(text, name, value + h) - at) / h for h in (-1e-6, 1e-6)]


def _column(text, name):
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=[name])
    run = sim.run(sample_times=TIMES, rtol=1e-10, atol=1e-12)
    return np.asarray(run.sensitivities)[1:, :, 0]


@pytest.mark.parametrize("e0", E0.values(), ids=E0.keys())
@pytest.mark.parametrize(
    ("growth", "rate", "event", "has_slope"),
    [
        # Moved below the threshold, X turns the switch off again, or never on.
        (STATE, "D*p", "X = 0.6", False),
        (FASTER, "D*p", "X = 0.6", False),
        # Moved above it, X turns the switch on with the event.
        (STATE, "D*p", "X = X + 0.1", False),
        # The switch changes no rate before the event, nor after it.
        (CONSTANT, "D*p*g", "X = 0", True),
        (STATE, "D*p*g", "X = 0.6", True),
        # What the switch adds to X before the event, the event overwrites.
        (FASTER, "D*g", "X = 0.6", True),
        # An event that leaves X alone, and the rates.
        (CONSTANT, "D*p", "Y = Y + 1", True),
        (STATE, "D*p", "Y = Y + 1", True),
        # It reads the switch, or overwrites what the switch added.
        (STATE, "D*p", "Y = Y + p", False),
        (STATE, "D*p", "Y = 0", False),
        # It changes how fast X grows, and so when X comes to the threshold.
        (STATE.replace("k", "k*r"), "D*p", "r = 2", False),
        (STATE.replace("k", "k*r"), "D*p*g", "r = 2", True),
    ],
)
def test_a_column_has_a_value_only_where_the_order_does_not_matter(
    growth, rate, event, has_slope, e0
):
    text = _text(growth, rate, event, e0) + ("var r; r = 1" if "k*r" in growth else "")
    for name in ("a", "k", "e0"):
        below, above = _slopes(text, name)
        assert np.allclose(below, above, atol=3e-3, rtol=3e-3) == has_slope, (name, below, above)
        if has_slope:
            np.testing.assert_allclose(_column(text, name), above, atol=3e-3, rtol=3e-3)
        else:
            with pytest.raises(bngsim.SensitivityUnsupportedError):
                _column(text, name)


def test_a_column_that_moves_neither_is_kept():
    """The refusal is for the columns that move the two apart, not for the run."""
    text = _text(STATE, "D*p", "X = 0.6", 5.0)
    np.testing.assert_allclose(_column(text, "D"), _slopes(text, "D")[1], atol=3e-3, rtol=3e-3)


def test_an_event_that_barely_moves_another_speed_does_not_decide():
    """X comes into Z's rate at saturation: the event changes that rate by one part in 1e10."""
    text = """
        species X, Z, Y
        X = 0; Z = 0; Y = 0
        JX: -> X; k
        JZ: -> Z; k*X/(X + 1e-9)
        p := piecewise(1, X > a, 0)
        q := piecewise(2, Z > b, 0)
        JY: -> Y; q
        E0: at (time > e0): X = X + 0.1
        k = 0.2; a = 1; b = 0.99999999999; e0 = 5.000000001
    """
    below, above = _slopes(text, "k")
    np.testing.assert_allclose(below, above, atol=3e-3, rtol=3e-3)
    np.testing.assert_allclose(_column(text, "k"), above, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("name", ["e0", "T"])
@pytest.mark.parametrize(("switch", "dose"), [(">", ">"), (">", ">="), (">=", ">"), (">=", ">=")])
def test_an_event_tied_with_one_a_switch_sets_off(switch, dose, name):
    """`time > 3` turns a double after `time >= 3`: the two events are then not of one instant."""
    text = f"""
        species X, Y
        X = 1; Y = 0
        w := piecewise(0, time {switch} T, 1)
        JX: -> X; k*w
        E0: at (X >= thr + g*w): X = 0.5*X
        E1: at (time {dose} e0): X = X + D
        k = 0.2; D = 1.5; T = 3; thr = 1.15; g = 2; e0 = 3
    """
    below, above = _slopes(text, name)
    assert not np.allclose(below, above, atol=1.0)
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        _column(text, name)


def test_an_event_that_another_brings_to_its_threshold_keeps_its_column():
    """E1 puts X on the threshold of E0, which fires a double later: E0 cannot come first."""
    text = """
        species X, Y
        X = 0.5; Y = 1.25
        JX: -> X; k*X
        E0: at (X > 1.875): Y = Y + D
        E1: at (X >= 0.8): X = Y*D
        k = 0.3; D = 1.5
    """
    below, above = _slopes(text, "D")
    np.testing.assert_allclose(below, above, rtol=1e-3)
    np.testing.assert_allclose(_column(text, "D"), above, rtol=1e-3)


# e^(1.5t), e^t and e^(2t) reach what they are compared with just after t = 3.
HIDDEN = {
    "crossing": ("a", "J: -> W; piecewise(q, V >= a, 0)*piecewise(1, Z >= 90.0171717853503, 0)"),
    "time switch": (
        "tau",
        "J: -> W; piecewise(q, time >= tau, 0)*piecewise(1, Z >= 90.0171717853503, 0)",
    ),
    "event": (
        "tau",
        "E: at (time >= tau): X = 0.5*X, Z = 1.0000001*Z\n"
        "J: -> W; piecewise(q*X, Z >= 90.01718079, 0)",
    ),
}
BETWEEN = {
    "nothing": "",
    "crossing": "JQ: -> Q; piecewise(1, U >= 20.0855389, 0)",
    "time switch": "JQ: -> Q; piecewise(1, time >= 3.0000001, 0)",
    "event": "EQ: at (time >= 3.0000001): Q = Q + 1",
    # As many as leave the first of the two among those remembered (kRecentInstants).
    "seven crossings": "\n".join(
        f"JQ{i}: -> Q; piecewise(1, U >= {20.0855389 + 1e-7 * i!r}, 0)" for i in range(7)
    ),
}


@pytest.mark.parametrize("between", BETWEEN)
@pytest.mark.parametrize("first", HIDDEN)
def test_what_happens_between_two_near_ties_hides_neither(first, between):
    """Only the last crossing and the last event were remembered: one more between the two that
    are near a tie, and a column came back for either order of them."""
    name, law = HIDDEN[first]
    text = f"""
        species X, W, V, U, Z, Q
        X = 0; W = 0; V = 1; U = 1; Z = 1; Q = 0
        JX: -> X; 2
        JV: -> V; 2*V
        JU: -> U; U
        JZ: -> Z; 1.5*Z
        q = 0.7; tau = 3; a = 403.428793492735
        {BETWEEN[between]}
        {law}
    """
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=[name])
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        sim.run(sample_times=[0.0, 2.5, 5.0], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("rtol", [2e-6, 1e-6, 1e-8])
def test_a_crossing_before_another_and_an_event_is_not_forgotten(rtol):
    """V turns the law on 2e-5 after the event, and a loose run finds that before it, with Z's
    crossing between the two: dW/dtau came back -1.05."""
    text = """
        species X, W, V, Z, Q
        X = 0; W = 0; V = 1; Z = 5.9999996; Q = 0
        JX: -> X; 2
        JV: -> V; 2*V
        JZ: Z -> ; 2
        JQ: -> Q; piecewise(1, Z <= 0, 0)
        JW: -> W; piecewise(q*X, V >= 403.444850275, 0)
        E: at (time >= tau): X = 0.5*X
        q = 0.7; tau = 3
    """
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, switches="held", sensitivity_params=["tau"])
    try:
        run = sim.run(sample_times=[0.0, 3.5, 7.5], rtol=rtol, atol=1e-9)
    except bngsim.SensitivityUnsupportedError:
        assert rtol > 1e-8
        return
    column = np.asarray(run.sensitivities)[-1, list(run.species_names).index("W"), 0]
    assert column == pytest.approx(-3.15, rel=1e-4)


REFILL = """
    species X, N
    X = 1; N = 0
    J1: X -> ; k*X
    low: at (X < s): X = X + 0.01, N = N + 1
    refill: at (time >= T): X = s
    k = 0.3; s = 1.5; T = 2
"""

RESET_TO_THRESHOLD = """
    species X, Z
    X = 1; Z = 0
    J1: X -> ; k*X
    JZ: -> Z; g*X
    E0: at (X < c): Z = Z + 0.5*X
    E1: at (Z >= c): X = c
    k = 0.3; g = 0.7; c = 1.5
"""


@pytest.mark.parametrize(
    ("text", "name"),
    [(REFILL, n) for n in ("k", "s", "T")] + [(RESET_TO_THRESHOLD, n) for n in ("k", "g", "c")],
)
def test_an_event_that_sets_what_another_waits_on_to_its_threshold(text, name):
    """`X < s` held until the refill set X to s, and holds again a double later: it could not have
    come first. The column was refused."""
    below, above = _slopes(text, name)
    np.testing.assert_allclose(below, above, atol=3e-3, rtol=3e-3)
    np.testing.assert_allclose(_column(text, name), above, atol=3e-3, rtol=3e-3)


DOSES_AND_A_CASCADE = """
    species Z, Y
    Z = 0; Y = 0
    E1: at (time >= T1): Z = Z + D
    E2: at (time >= T2): Z = Z + D
    E3: at (time >= 5): Y = Y + 1
    E4: at (Y >= 1): Y = 0
    D = 3; T1 = 5; T2 = 5
"""

# The dose of E2 sets E1 off a second time where it comes later.
SET_OFF_TWICE = """
    species Z
    Z = 0
    J2: -> Z; K
    E0: at (time >= T1): Z = Z + 1
    E1: at (Z >= 1): Z = 0.2
    E2: at (time >= 1): Z = Z + 0.5
    K = 0.7; T1 = 1
"""


@pytest.mark.parametrize("text", [DOSES_AND_A_CASCADE, SET_OFF_TWICE])
def test_two_events_where_one_sets_off_a_third(text):
    """The check that the events leave together what they leave apart was skipped wherever one of
    the instant had set off another, and the column came back 0."""
    below, above = _slopes(text, "T1")
    assert not np.allclose(below, above, atol=1.0)
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        _column(text, "T1")


def test_two_events_that_each_set_off_their_own_keep_their_columns():
    text = """
        species A, B, C
        A = 1; B = 1; C = 0
        J1: A -> ; k*A
        J2: B -> ; k*B
        E0: at (time >= T): A = A + 1
        E1: at (time >= U): B = B + 1
        E2: at (A > 1.2): C = C + A
        k = 0.1; T = 2; U = 2
    """
    for name in ("k", "T", "U"):
        below, above = _slopes(text, name)
        np.testing.assert_allclose(below, above, atol=3e-3, rtol=3e-3)
        np.testing.assert_allclose(_column(text, name), above, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("trigger", ["time >= T1", "S > 1.5"], ids=["at the time", "set off"])
def test_a_column_is_that_of_the_order_drawn(trigger):
    """Two events tied in priority, each of which overwrites the other: the run's seed draws which
    comes last, and the column of their time is the derivative of the result that draw gives."""
    text = f"""
        species S, N
        S = 1; N = 0
        J: S -> ; k*S
        dose: at (time >= T1): S = S + 1
        other: at (time >= T2): N = N + 1
        a: at ({trigger}), priority = -1: S = 0.2
        b: at ({trigger}), priority = -1: S = 0.7
        k = 0.1; T1 = 2; T2 = 2
    """
    left = set()
    for seed in range(1, 13):
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["T1"])
        run = sim.run(sample_times=[0, 2, 4], rtol=1e-10, atol=1e-12, seed=seed)
        s = list(run.species_names).index("S")
        left.add(round(float(run.species[1, s]), 6))
        np.testing.assert_allclose(run.sensitivities[2, s, 0], 0.1 * run.species[2, s], rtol=1e-6)
    assert left == {0.2, 0.7}
