"""Models from issues that the previous engine got wrong, refused or never finished.

The held engine settled each of these when it became the default (issue #2060), so every run here
is made on the default engine, with no ``switches=``. The other faults it settled are cases of
``parity_checks/discontinuity``. Each expected value has a closed form.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from bngsim import Model, SensitivityRefusedForParametersError, Simulator


def _net(folder: Path, params, functions, species, reactions, groups) -> Model:
    blocks = zip(
        ("parameters", "functions", "species", "reactions", "groups"),
        (params, functions, species, reactions, groups),
        strict=True,
    )
    path = folder / "m.net"
    path.write_text(
        "".join(
            f"begin {name}\n"
            + "".join(f"    {i} {line}\n" for i, line in enumerate(lines, 1))
            + f"end {name}\n"
            for name, lines in blocks
        )
    )
    return Model.from_net(str(path))


def _fed_by(folder: Path, law: str) -> Model:
    """X, made from 0 at ``law``."""
    return _net(folder, ["k 1"], [f"f() {law}"], ["X() 0"], ["0 1 f"], ["Xo 1"])


def test_two_events_at_one_instant_whose_order_does_not_matter_have_columns():
    """#1425: A(3) = 7 and B(3) = 4.5 - 2.5/(2k), whichever event comes first."""
    model = Model.from_antimony_string(
        "species A, B; A = 3; B = 3; q = 0; k = 1\nq' = k; A' = 1; B' = 1\n"
        "E0: at (time >= 2.5): A = A + 1\nE1: at (q >= 2.5): B = B/2\n"
    )
    run = Simulator(model, method="ode", sensitivity_params=["k"]).run(
        sample_times=[0.0, 1.0, 2.0, 3.0], rtol=1e-10, atol=1e-12
    )
    assert np.asarray(run.species)[-1, :2] == pytest.approx([7.0, 3.25], rel=1e-8)
    assert np.asarray(run.sensitivities)[-1, :2, 0] == pytest.approx([0.0, 1.25], abs=1e-8)


@pytest.mark.parametrize("start", [0.0, 1e12, 1e15])
def test_two_crossings_of_a_counter_far_from_zero_are_told_apart(tmp_path, start):
    """#1828: C counts from 0.5, so X grows at 2 from 2.5 after the start and at 4 from 4 on."""
    model = _net(
        tmp_path,
        ["sigma 3", "s2 4.5", "k 2", "one 1"],
        ["f() k*if(Co>=sigma,1,0) + k*if(Co>=s2,1,0)"],
        ["C() 0.5", "X() 0"],
        ["0 1 one", "0 2 f"],
        ["Co 1"],
    )
    run = Simulator(model, method="ode", sensitivity_params=["sigma"]).run(
        sample_times=[start, start + 5.0], rtol=1e-10, atol=1e-12
    )
    assert np.asarray(run.species)[-1, 1] == pytest.approx(7.0, rel=1e-8)
    assert np.asarray(run.sensitivities)[-1, 1, 0] == pytest.approx(-2.0, rel=1e-8)


@pytest.mark.parametrize("rows", [4, 31])
@pytest.mark.parametrize("rtol", [1e-6, 1e-10])
def test_a_state_that_touches_its_threshold_and_falls_away_is_run(tmp_path, rtol, rows):
    """#2079: X = a*(T*t - t^2/2) peaks at exactly c, at t = 25, a row where there are 31."""
    model = _net(
        tmp_path,
        ["a 0.02", "T 25.0", "c 6.25"],
        ["xr() a*(T-time())", "yr() if(Xobs>c,1,0)"],
        ["X() 0", "Y() 0"],
        ["0 1 xr", "0 2 yr"],
        ["Xobs 1"],
    )
    run = Simulator(model, method="ode").run((0, 30), rows, rtol=rtol, atol=rtol * 1e-2)
    x, y = np.asarray(run.species)[-1]
    assert x == pytest.approx(0.02 * (25 * 30 - 450), rel=1e-5)
    assert y == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("p, q", [(-2.0, 0.5), (2.0, 3.0)])
@pytest.mark.parametrize("rtol", [1e-8, 1e-12])
def test_columns_that_move_neither_of_two_crossings_at_one_instant(tmp_path, rtol, p, q):
    """#2092: X and Z rise at 1 and cross at t = 1.37 together, whatever p and q are."""
    model = _net(
        tmp_path,
        ["c1 1.37", "c2 1.37", f"p {p}", f"q {q}"],
        ["xr() if(Zobs>c2,p,1)", "zr() if(Xobs>c1,q,1)"],
        ["X() 0", "Z() 0"],
        ["0 1 xr", "0 2 zr"],
        ["Xobs 1", "Zobs 2"],
    )
    run = Simulator(model, method="ode", sensitivity_params=["p", "q"]).run(
        (0, 5), 31, rtol=rtol, atol=rtol * 1e-2
    )
    # With p = -2, X falls back through c1 at once, and Z's rate stays at 1.
    assert np.asarray(run.sensitivities)[-1, 0, 0] == pytest.approx(5 - 1.37, rel=1e-6)
    want = 5 - 1.37 if p > 0 else 0.0
    assert np.asarray(run.sensitivities)[-1, 1, 1] == pytest.approx(want, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("nudge", [0.0, float.fromhex("-0x1.de2b70d51954fp-39")])
def test_a_crossing_at_the_instant_of_an_event_refuses_its_columns_every_time(nudge):
    """#2093: dW/dtau is 0.35 from one side and 0 from the other, so it has no value."""
    model = Model.from_antimony_string(
        "species X, Z, W; X = 10; Z = 1; W = 0\nk = 0.2; th = 4; q = 0.7; r = 0.5\n"
        f"tau = {(math.log(10.0) - math.log(4.0)) / 0.2!r}\n"
        "J0: X -> ; k*X\nJ1: -> W; piecewise(q*Z, X < th, 0)\nE1: at (time >= tau): Z = r*Z\n"
    )
    sim = Simulator(model, method="ode", sensitivity_params=["tau", "k", "th"])
    with pytest.raises(SensitivityRefusedForParametersError):
        sim.run((0, 30), 4, rtol=1e-12, atol=1e-14 * (1 + nudge))


@pytest.mark.parametrize("line", ["time()/0.25", "(3000000000.0 + time())/0.0009765625"])
def test_a_sawtooth_is_one_function_however_it_is_spelled(tmp_path, line):
    """#2272: frac(x) and mod(x, 1) take the same steps to the same numbers.

    The doubles near 3e9 are 2,048 to a tooth of the second line, which the previous engine
    stopped at 1,024 times a unit of time in one spelling and never in the other.
    """
    runs = [
        Simulator(_fed_by(tmp_path, f"100*{saw}"), method="ode").run(
            (0, 0.5), 3, rtol=1e-8, atol=1e-10
        )
        for saw in (f"frac({line})", f"mod({line}, 1)")
    ]
    assert np.asarray(runs[0].species)[-1, 0] == pytest.approx(25.0, rel=1e-3)
    assert np.array_equal(runs[0].species, runs[1].species)
    assert runs[0].solver_stats["n_steps"] == runs[1].solver_stats["n_steps"]


@pytest.mark.parametrize("codegen", [False, True])
@pytest.mark.parametrize(
    "condition, grown",
    [
        ("floor(time()) + abs(1 + root(-8, 3)) >= 4", 7.0),
        ("time() > abs(1 + root(-8, 3))", 9.0),
        ("time() > abs(log(-1))", 0.0),
    ],
)
def test_the_root_of_a_negative_number_in_a_condition(tmp_path, condition, grown, codegen):
    """#2273: root(-8, 3) is -2, and a comparison with a value that is no number is false.

    The previous engine's planner read the root as a complex number, and never finished the first.
    """
    model = _fed_by(tmp_path, f"if({condition}, 1, 0)")
    run = Simulator(model, method="ode", codegen=codegen).run((0, 10), 3, timeout=60)
    assert np.asarray(run.species)[-1, 0] == pytest.approx(grown, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("feed", ["5", "kin*A_n", "tfun([0,200],[2,8],A_n)"])
def test_a_narrow_pulse_of_a_counter_fed_by_an_observable_or_a_table(tmp_path, feed):
    """#2506: B grows by exactly 5, and C gains 1000*sqrt(pi/1e4)/5 as it passes 20."""
    model = _net(
        tmp_path,
        ["kin 0.05"],
        [f"feed() {feed}", "pulse() 1000*exp(-(1e4*(B_n-20)^2))"],
        ["A() 100", "B() 0", "C() 0"],
        ["0 2 feed", "0 3 pulse"],
        ["A_n 1", "B_n 2"],
    )
    run = Simulator(model, method="ode").run((0, 40), 41, rtol=1e-8, atol=1e-8)
    assert np.asarray(run.species)[-1, 2] == pytest.approx(
        200 * math.sqrt(math.pi / 1e4), rel=1e-5
    )


def test_these_runs_are_on_the_held_engine():
    run = Simulator(Model.from_antimony_string("species X; X = 1; X -> ; X\n")).run((0, 1), 2)
    assert run.record["run"]["switches"] == "held"
