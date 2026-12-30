"""Conditions that hold at every time, and that doubles bring onto their thresholds (issue #2060).

``exp(-time)`` is above 0 at every time, and is the double 0 past t = 745. ``tanh(time)`` is below
1, and is the double 1 past t = 19. So a clamp or a comparison written on such a law crosses
nowhere, and the held engine keeps one side of it for the whole run. It took that side from a
reading at two times well inside the run, and in a long run the condition had rounded onto its
threshold there: ``max(0, exp(-time))`` gathered 0 over 2,000 units of time, where it gathers 1.
A law may also leave its threshold where its slope is not a number as a double.

The expected values are closed forms, and each model is run over lengths from one where nothing
has rounded to one where almost every time has.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from bngsim import Model, Simulator

ENDS = [30.0, 100.0, 2000.0, 100000.0]
SQRT_PI = math.sqrt(math.pi)


def _end(text: str, end: float, name: str = "X", **options) -> float:
    model = Model.from_antimony_string(text)
    ran = Simulator(model, **options).run(sample_times=[0.0, end], rtol=1e-9, atol=1e-11)
    return float(ran.species[-1, list(ran.species_names).index(name)])


def _gathers(law: str) -> str:
    """X gathers ``law``."""
    return f"species X; X = 0; A = 3; k = 0.5; tau = 4\nw := 1 - 1/(1 + exp(-time))\n-> X; {law}\n"


#: By law, what X has gathered at the run's end T.
GATHERED = {
    # A decay that a clamp or a condition keeps from going below 0.
    "max(0, exp(-time))": lambda T: 1.0,
    "piecewise(exp(-time), exp(-time) > 0, 0)": lambda T: 1.0,
    "piecewise(w, w > 0, 0)": lambda T: math.log(2.0),
    "max(0, A*exp(-k*time))": lambda T: 6.0,
    "piecewise(1, 0.5^(time/tau) > 0, 0)": lambda T: T,
    "piecewise(1, exp(-time) <= 0, 0)": lambda T: 0.0,
    # One that saturates at the limit it is compared with.
    "max(0, 1 - tanh(time/20))": lambda T: 20 * (math.log(2.0) - math.log1p(math.exp(-T / 10))),
    "min(1, tanh(time))": lambda T: T - math.log(2.0),
    "piecewise(1, tanh(time) < 1, 0)": lambda T: T,
    # A peak, 0 on both sides of it.
    "max(0, exp(-(time - 20)^2))": lambda T: SQRT_PI,
    "piecewise(1, exp(-(time - 20)^2) > 0, 0)": lambda T: T,
    # A clamp whose two sides are both the double 0 throughout.
    "max(0, 0*A*exp(-time))": lambda T: 0.0,
}


@pytest.mark.parametrize("end", ENDS)
@pytest.mark.parametrize("law", GATHERED)
def test_a_law_that_rounds_onto_its_threshold(law, end):
    assert _end(_gathers(law), end) == pytest.approx(GATHERED[law](end), rel=2e-6, abs=1e-9)


@pytest.mark.parametrize(
    "law, end, gathered",
    [
        ("max(0, tanh(time - 600) - tanh(time - 1000))", 10000.0, 800.0),
        ("max(0, exp(-(time - 900)^2))", 2000.0, SQRT_PI),
    ],
)
def test_a_law_above_its_threshold_far_from_both_ends_of_the_run(law, end, gathered):
    """A plateau of 400 units of time in a run of 10,000, and a peak that is above 0 as a double
    for 54 units of 2,000."""
    assert _end(_gathers(law), end) == pytest.approx(gathered, rel=1e-6)


def test_two_sides_that_are_one_double_though_their_difference_is_not_zero():
    """1 - (1 + exp(time - 1000)) is worked out as -exp(time - 1000), which is not 0 at the times
    where the sides 1 and 1 + exp(time - 1000) are the same double. The clamp lets go only near
    the run's end."""
    law = "A*(max(1, 1 + exp(time - 1000)) - 1)"
    assert _end(_gathers(law), 1000.0) == pytest.approx(3.0, rel=1e-6)


@pytest.mark.parametrize("end", ENDS)
def test_a_clock_that_is_a_species(end):
    """The same decay, of a species that counts the time."""
    text = "species X, C; X = 0; C = 0\nJ0: -> C; 1\nJ1: -> X; max(0, exp(-C))\n"
    assert _end(text, end) == pytest.approx(1.0, rel=2e-6)


@pytest.mark.parametrize("end", ENDS)
def test_the_columns_of_a_clamped_decay(end):
    """X gathers A/k*(1 - exp(-k*T))."""
    model = Model.from_antimony_string(_gathers("max(0, A*exp(-k*time))"))
    ran = Simulator(model, sensitivity_params=["A", "k"]).run(
        sample_times=[0.0, end], rtol=1e-9, atol=1e-11
    )
    left = math.exp(-0.5 * end)
    slopes = [2.0 * (1 - left), -12.0 * (1 - left) + 6.0 * end * left]
    assert np.asarray(ran.sensitivities)[-1, 0] == pytest.approx(slopes, rel=2e-6)


@pytest.mark.parametrize("end", ENDS)
def test_a_decay_that_an_event_starts_again(end):
    """The event at 3 writes the time the decay counts from, and the run plans what is left of it
    again: 1 - exp(-3) before it, and 1 after."""
    text = (
        "species X; X = 0; last = 0\n-> X; max(0, exp(-(time - last)))\n"
        "E1: at (time >= 3): last = 3\n"
    )
    assert _end(text, end) == pytest.approx(2.0 - math.exp(-3.0), rel=2e-6)


@pytest.mark.parametrize(
    "law",
    [
        "max(0, {f})",
        "piecewise({f}, {f} > 0, 0)",
    ],
)
def test_a_window_whose_slope_overflows_where_it_leaves_zero(law):
    """1/(1 + exp(3000 - time)) is the double 0 up to t = 2290, and just past that its slope,
    exp(u)/(1 + exp(u))^2, is infinity over infinity. The switch was kept on its old side there,
    and the run crept on by 3e-5 of a unit of time at a step."""
    window = "1/(1 + exp((a - time)/w)) - 1/(1 + exp((b - time)/w))"
    model = Model.from_antimony_string(
        f"species X; X = 0; a = 3000; b = 7000; w = 1\n-> X; {law.format(f=window)}\n"
    )
    ran = Simulator(model, sensitivity_params=["a", "b"] if "max" in law else []).run(
        sample_times=[0.0, 20000.0], rtol=1e-9, atol=1e-11, timeout=30
    )
    assert ran.species[-1, 0] == pytest.approx(4000.0, rel=1e-6)
    if "max" in law:
        assert np.asarray(ran.sensitivities)[-1, 0] == pytest.approx([-1.0, 1.0], rel=1e-6)


def test_a_condition_that_turns_and_then_rounds_onto_its_threshold():
    """(C - 5)*exp(-C) rises through 0 at 5, where the event has the run plan again, and is the
    double 0 again past 750."""
    text = (
        "species X, C; X = 0; C = 0; A = 3\nJ0: -> C; 1\n"
        "J1: -> X; piecewise(1, (C - 5)*exp(-C) > 0, 0)\nE1: at (C >= 5): A = A + 1\n"
    )
    assert _end(text, 2000.0) == pytest.approx(1995.0, rel=1e-8)


@pytest.mark.parametrize("end", ENDS)
@pytest.mark.parametrize(
    "trigger, fires",
    [
        ("exp(-time) > 0 && time > 5", 1),
        ("time > 5 && tanh(time) < 1", 1),
        ("tanh(time) >= 1", 0),
        ("exp(-time) <= 0", 0),
        ("1 - exp(-time) >= 1", 0),
        ("time > 5 && exp(-time) <= 0", 0),
    ],
)
def test_an_event_whose_trigger_rounds_onto_its_threshold(trigger, fires, end):
    text = f"species X; X = 0; k = 0\n-> X; k\nE1: at ({trigger}): X = X + 1\n"
    assert _end(text, end) == fires


@pytest.mark.parametrize("end", ENDS)
def test_an_event_with_the_decay_and_a_later_crossing(end):
    """The trigger turns true at 5, false at 25, and the decay it also asks for is above 0 at
    every time: it fires once."""
    text = (
        "species X; X = 0; k = 0\n-> X; k\n"
        "E1: at (time > 5 && time < 25 && exp(-40*time) > 0): X = X + 1\n"
    )
    assert _end(text, end) == 1.0


def _net(tmp_path, functions: str, start: str = "0", reaction: str = "0 1") -> Model:
    """A .net model of X, at ``start``, whose one reaction runs at ``rate()``."""
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n    1 k 0.5\nend parameters\n"
        f"begin functions\n{functions}\nend functions\n"
        f"begin species\n    1 X() {start}\nend species\n"
        f"begin reactions\n    1 {reaction} rate\nend reactions\n"
        "begin groups\n    1 Xt 1\nend groups\n"
    )
    return Model.from_net(str(net))


@pytest.mark.parametrize("end", [30.0, 2000.0])
@pytest.mark.parametrize(
    "law, gathered",
    [
        ("max(0,exp(-time()))", lambda T: 1.0),
        ("min(1,tanh(time()))", lambda T: T - math.log(2.0)),
        ("if(tanh(time())<1,1,0)", lambda T: T),
    ],
)
def test_run_diffrax_reads_the_same_side(law, gathered, end, tmp_path):
    pytest.importorskip("diffrax")
    from bngsim._diffrax_solver import run_diffrax

    model = _net(tmp_path, f"    1 rate() {law}")
    ran = run_diffrax(model, t_end=end, n_points=2, rtol=1e-9, atol=1e-11)
    assert ran["species"][-1, 0] == pytest.approx(gathered(end), rel=2e-6)


def test_a_table_named_by_its_function_name(tmp_path):
    """A rate law may name the function a table is read into on its own, with no parentheses.
    The table is the line 1 + t, so X = exp(-(t + t^2/2)/2)."""
    (tmp_path / "t.tfun").write_text("# time kf\n0 1\n1 2\n2 3\n")
    model = _net(
        tmp_path,
        "    1 kf() tfun('t.tfun', time)\n    2 rate() k*tfun_kf",
        start="1",
        reaction="1 0",
    )
    ran = Simulator(model).run(sample_times=[0.0, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    assert ran.species[:, 0] == pytest.approx(np.exp([0.0, -0.75, -2.0]), rel=1e-8)
