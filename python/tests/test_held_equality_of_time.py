"""Events on an equality of the time in the held engine (issue #2060).

``at (time - 1 == 1.3)`` is true at no double: 2.3 - 1 is 1.2999999999999998, and the
next double gives 1.3000000000000003. The event never fired, and nothing said so. The
run is refused by name now, as on the previous engine. Where a double beside the instant
satisfies the equality, the event fires at it.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

NEVER_EQUAL = "never equal in double arithmetic near t="


def fires(trigger: str, t_end: float, *, more: str = "", span=None, n_points=3) -> float:
    model = bngsim.Model.from_antimony_string(
        f"species n = 0; {more} E: at ({trigger}): n = n + 1;"
    )
    simulator = bngsim.Simulator(model, switches="held")
    result = simulator.run(t_span=span or (0.0, t_end), n_points=n_points)
    return float(result.species[-1, result.species_names.index("n")])


@pytest.mark.parametrize(
    ("trigger", "t"),
    [
        ("time - 1 == 1.3", "2.3"),
        ("time - 100 == 0.3", "100.3"),
        ("time/3 == 0.7", "2.1"),
        ("abs(time - 5) == 0.3", "4.7"),
        ("max(2*time - 3, 0) == 1.6", "2.3"),
        ("exp(time) - 3 == 0", "1.09861"),
        ("(time + 1024)*1.9 == 1946.17", "0.3"),
        # The first dose of each day but the first has no double: it fired once of 5 times.
        ("rem(time, 24) == 8.1", "32.1"),
    ],
)
def test_an_equality_no_double_satisfies_is_refused(trigger, t):
    with pytest.raises(bngsim.SimulationError, match=NEVER_EQUAL + t) as refused:
        fires(trigger, 120.0)
    assert refused.value.code == "run.failed"
    assert "event 'E'" in str(refused.value)


def test_it_is_refused_only_where_the_run_comes_to_it():
    assert fires("time - 1 == 1.3", 2.0) == 0.0
    assert fires("time - 1 == 1.3", 5.0, span=(3.0, 5.0)) == 0.0
    # Another event moves the instant before the run is there: 2 + 1.5 is 3.5.
    moved = "shift = 1; at (time >= 2): shift = 2;"
    assert fires("time - shift == 1.5", 5.0, more=moved) == 1.0
    with pytest.raises(bngsim.SimulationError, match=NEVER_EQUAL):
        fires("time - shift == 1.3", 5.0, more="shift = 0; at (time >= 1): shift = 1;")


@pytest.mark.parametrize(
    ("trigger", "count"),
    [
        ("time == 2.3", 1),
        ("rem(time, 24) == 8", 5),
        ("time - 2.3 == 0", 1),
        ("time^2 == 4", 1),
        # A side that steps past the other is no near miss.
        ("rem(time, 24) == 0.5", 5),
        ("rem(floor(time), 40) == 1", 3),
        ("floor(time/0.4) == 6.5", 0),
        ("sin(time) == 2", 0),
        # The rest of the trigger can fire without the equality.
        ("time - 1 == 1.3 || time >= 4", 1),
        ("time > 3 && time - 1 != 1.3", 1),
    ],
)
def test_what_is_not_refused(trigger, count):
    assert fires(trigger, 120.0) == count


def test_a_double_beside_the_instant():
    """Where the sides meet by their formula, `0.3*t + 0.1*t` can miss, and a double or a few
    beside it not. Whether one does is told here in Python's own doubles."""
    rng = np.random.default_rng(7)
    beside = refused = 0
    for _ in range(60):
        a, b = (round(float(v), 1) for v in rng.uniform([1.1, 0.1], [9.0, 9.0]))
        trigger = f"{a}*time + 0.1*time == {b}"
        at = b / (a + 0.1)
        near = at + np.arange(-12, 13) * np.spacing(at)
        if np.any(a * near + 0.1 * near == b):
            assert fires(trigger, 100.0) == 1.0, trigger
            beside += a * at + 0.1 * at != b
        else:
            with pytest.raises(bngsim.SimulationError, match=NEVER_EQUAL):
                fires(trigger, 100.0)
            refused += 1
    assert beside > 5
    assert refused > 0


def test_a_dose_on_a_double_beside_the_instant_is_exact():
    """A bolus at the instant, and what is left of it: 10*exp(-k*(T - t))."""
    text = "species X = 0; X' = -0.5*X; E: at (8.7*time + 0.1*time == 6.1): X = X + 10;"
    model = bngsim.Model.from_antimony_string(text)
    run = bngsim.Simulator(model, switches="held").run((0.0, 4.0), n_points=2, rtol=1e-10)
    assert run.species[-1, 0] == pytest.approx(10 * np.exp(-0.5 * (4 - 6.1 / 8.8)), rel=1e-8)


def test_an_equality_of_a_square_root():
    """It fired no event, though sqrt(4) is 2, and was then refused: SBML writes the root as a
    power to 1/2, which the schedule did not read as a number."""
    assert fires("sqrt(time) == 2", 10.0) == 1.0


_NOT_PLACED = "sqrt(time)*exp(-time) == 0.2"


@pytest.mark.parametrize("trigger", [_NOT_PLACED, f"{_NOT_PLACED} || time > 100"])
def test_an_equality_the_schedule_has_no_instants_of_is_refused(trigger):
    """It fired no event, though the two are equal twice."""
    model = bngsim.Model.from_antimony_string(f"species n = 0; E: at ({trigger}): n = n + 1;")
    with pytest.raises(bngsim.NotSupportedError, match="cannot place the instants") as refused:
        bngsim.Simulator(model, switches="held")
    assert refused.value.code == "held.not_supported"
    assert "event 'E'" in str(refused.value)


def test_an_equality_of_a_counter_clock():
    """T, with T' = 1, is 2.3 at t = 2.3, and T - 1 is 1.3 at no double beside it."""
    counter = "species T = 0; T' = 1;"
    assert fires("T == 2.3", 5.0, more=counter) == 1.0
    with pytest.raises(bngsim.SimulationError, match=NEVER_EQUAL):
        fires("T - 1 == 1.3", 5.0, more=counter)
