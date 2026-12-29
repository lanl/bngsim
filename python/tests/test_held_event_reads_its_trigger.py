"""An event whose expressions read the condition it fires on (#2060).

``at (q >= c): S = piecewise(1, q >= c, 0)`` sets 1. The state at a crossing is known to a rounding
error, so the q an event fires at can be a double or so short of c, where the assignment read the
condition as false. The held engine now reads an event's expressions where its trigger is true.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

#: Thresholds and rates, of which each law below went wrong at several before.
DRAWS = [(0.88, 0.65), (3.9, 1.62), (2.29, 1.92), (1.0, 1.91), (1.59, 1.02), (0.57, 0.31)]
DRAWS += [(round(0.5 + 0.37 * i, 2), round(0.3 + 0.083 * i, 3)) for i in range(9)]

UP = "species S = 3; q = 0; -> q; k;"
DOWN = "species S = 3; q = 5; q -> ; k*q;"
EVENTS = {
    "in its assignment": f"{UP} at (q >= c): S = piecewise(1, q >= c, 0);",
    "strict": f"{UP} at (q > c): S = piecewise(1, q > c, 0);",
    "through a rule": f"{UP} w := piecewise(1, q >= c, 0); at (q >= c): S = w;",
    "downward": f"{DOWN} at (q <= c): S = piecewise(1, q <= c, 0);",
    "downward, strict": f"{DOWN} at (q < c): S = piecewise(1, q < c, 0);",
    "downward, through a rule": f"{DOWN} w := piecewise(1, q < c, 0); at (q < c): S = w;",
    "a whole part": f"{UP} at (q >= c): S = floor(q/c);",
    "a root with no value short of it": f"{UP} at (q >= c): S = 1 + sqrt(q - c);",
    "with another condition": f"{UP} at (q >= c && time > 0): S = piecewise(1, q >= c, 0);",
    "as its delay": f"{UP} at 0.1*piecewise(1, q >= c, 1000) after (q >= c): S = 1;",
    "at its trigger, set after a delay": (
        f"{UP} at 0.1 after (q >= c), fromTrigger=true: S = piecewise(1, q >= c, 0);"
    ),
    "as its priority": (
        f"{UP} E: at (q >= c), priority = piecewise(2, q >= c, 0): S = 0;"
        " F: at (q >= c), priority = 1: S = 1;"
    ),
}


def _run(text: str, times, params=(), **values):
    model = bngsim.Model.from_antimony_string("c = 1; k = 1; " + text)
    for name, value in values.items():
        model.set_param(name, value)
    model.reset()
    more = {"sensitivity_params": list(params)} if params else {}
    sim = bngsim.Simulator(model, switches="held", **more)
    return sim.run(sample_times=times, rtol=1e-8, atol=1e-10, timeout=30)


def _of(result, name: str) -> np.ndarray:
    return np.asarray(result.species)[:, list(result.species_names).index(name)]


@pytest.mark.parametrize("event", EVENTS)
def test_an_event_reads_its_own_condition_as_true(event: str) -> None:
    got = {(c, k): _of(_run(EVENTS[event], [0.0, 25.0], c=c, k=k), "S")[-1] for c, k in DRAWS}
    np.testing.assert_allclose(list(got.values()), 1.0, atol=1e-6, err_msg=str(got))


@pytest.mark.parametrize(("op", "want"), [(">=", 1.0), (">", 0.0)])
def test_a_row_on_a_counters_crossing_reads_the_condition_as_it_is_there(op, want) -> None:
    """At the crossing itself ``q >= c`` is true and ``q > c`` is not, whichever side of c the
    counter's rounding has it on."""
    text = f"species S = 0; q = 0; -> q; k; -> S; w; w := piecewise(1, q {op} c, 0);"
    for c, k in DRAWS:
        got = _run(text, [0.0, c / k, 25.0], c=c, k=k)
        w = np.asarray(got.expressions)[:, list(got.expression_names).index("w")]
        assert w.tolist() == [0.0, want, 1.0], (c, k)


def test_the_columns_of_what_such_an_event_sets() -> None:
    """S is a*q + b at q = c, so a*c + b: by a it is c, by b 1, by c a. With the condition written
    in the assignment itself, the derivative is asked for on a step, and is refused as today."""
    for c, k in DRAWS:
        text = f"a = 2; b = 0.5; {UP} w := piecewise(1, q >= c, 0); at (q >= c): S = w*(a*q + b);"
        got = _run(text, [0.0, 25.0], ["a", "b", "c", "k"], c=c, k=k)
        assert _of(got, "S")[-1] == pytest.approx(2 * c + 0.5, rel=1e-9)
        by = np.asarray(got.sensitivities)[-1, list(got.species_names).index("S")]
        np.testing.assert_allclose(by, [c, 1.0, 2.0, 0.0], atol=1e-6)
    text = f"a = 2; {UP} at (q >= c): S = piecewise(a*q, q >= c, 0);"
    with pytest.raises(bngsim.SensitivityRefusedForParametersError, match="is not smooth in"):
        _run(text, [0.0, 25.0], ["c"])


def test_a_species_another_event_has_set_is_read_as_it_is_set() -> None:
    """F runs first and takes q back to 0, so E, which fires with it, reads q >= c as false."""
    text = (
        f"{UP} E: at (q >= c), priority = 1, fromTrigger = false: S = piecewise(1, q >= c, 0);"
        " F: at (q >= c), priority = 2: q = 0;"
    )
    for c, k in DRAWS:
        assert _of(_run(text, [0.0, 1.5 * c / k], c=c, k=k), "S")[-1] == 0.0, (c, k)
