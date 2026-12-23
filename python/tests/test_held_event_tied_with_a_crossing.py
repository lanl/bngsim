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
