"""Slides in the held engine (issue #2057, contract G8).

Where the flows on both sides of a switch's surface point into it, the state can
leave to neither. It stays on the surface and moves on the mix of the two flows
that keeps it there (Filippov's rule), and whatever reads the switch reads each
side's share of that mix. Every model here has an answer in closed form, worked
out in its test.
"""

from __future__ import annotations

import json
import math
import time

import bngsim
import numpy as np
import pytest
from bngsim import NotSupportedError, SensitivityRefusedDuringRunError, SimulationError

TIGHT = {"rtol": 1e-9, "atol": 1e-11}


def _model(text: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


def _sim(model: bngsim.Model, **kw) -> bngsim.Simulator:
    return bngsim.Simulator(model, method="ode", switches="held", **kw)


def _run(text: str, t_end: float, n: int = 41, tol: dict | None = None, **kw):
    return _sim(_model(text), **kw).run(t_span=(0.0, t_end), n_points=n, **(tol or TIGHT))


#: X rises at 2 below 1 and falls at 1 above it, so it slides from t = 0.5 on,
#: a third of the time below. Y grows at 1 while the condition holds.
PLAIN = """
species X, Y; X = 0; Y = 0; th = 1; up = 2; dn = 1
J0: -> X; piecewise(up, X < th, -dn)
J1: -> Y; piecewise(1, X < th, 0)
"""


def _plain_y(t, up=2.0, dn=1.0):
    t_on = 1.0 / up
    return np.where(t < t_on, t, t_on + dn / (up + dn) * (t - t_on))


# ── One surface ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-9, 1e-12])
@pytest.mark.parametrize(
    "how",
    [
        {},
        {"codegen": True},
        {"jacobian": "fd"},
        {"force_sparse_linear_solver": True},
        {"jacobian": "fd", "force_sparse_linear_solver": True},
        {"codegen": True, "force_sparse_linear_solver": True},
    ],
    ids=["dense", "compiled", "fd", "sparse", "fd-sparse", "compiled-sparse"],
)
def test_a_slide_moves_on_each_sides_share(how, rtol):
    r = _run(PLAIN, 10.0, tol={"rtol": rtol, "atol": rtol / 100}, **how)
    t = np.asarray(r.time)
    np.testing.assert_allclose(r.species["X"], np.minimum(2.0 * t, 1.0), rtol=100 * rtol)
    np.testing.assert_allclose(r.species["Y"], _plain_y(t), rtol=100 * rtol, atol=rtol)
    # A run that crosses to and fro takes thousands.
    assert r.solver_stats["n_steps"] < 100


def test_a_slide_in_a_net_file_is_followed_too(tmp_path):
    path = tmp_path / "slide.net"
    path.write_text(
        "begin parameters\n 1 th 1\n 2 up 2\n 3 dn 1\nend parameters\n"
        "begin functions\n 1 fx() if(Xo<th,up,-dn)\n 2 fy() if(Xo>=th,0,1)\nend functions\n"
        "begin species\n 1 X() 0\n 2 Y() 0\nend species\n"
        "begin reactions\n 1 0 1 fx\n 2 0 2 fy\nend reactions\n"
        "begin groups\n 1 Xo 1\nend groups\n"
    )
    r = _sim(bngsim.Model.from_net(str(path))).run(t_span=(0, 10), n_points=41, **TIGHT)
    np.testing.assert_allclose(
        np.asarray(r.species)[:, 1], _plain_y(np.asarray(r.time)), rtol=1e-8
    )


def test_a_state_that_starts_on_the_surface_slides_from_the_start():
    r = _run(PLAIN.replace("X = 0;", "X = 1;"), 3.0)
    np.testing.assert_allclose(r.species["X"], 1.0, rtol=1e-12)
    np.testing.assert_allclose(r.species["Y"], np.asarray(r.time) / 3.0, rtol=1e-9, atol=1e-12)


def test_a_function_that_reads_the_switch_reads_its_share():
    text = PLAIN + "share := piecewise(1, X < th, 0)\nmoved := 3*share + X\n"
    r = _run(text, 4.0)
    t = np.asarray(r.time)
    on = t > 0.5
    share = np.asarray(r.expressions["share"])
    np.testing.assert_allclose(share[on], 1.0 / 3.0, rtol=1e-9)
    np.testing.assert_allclose(share[t < 0.5], 1.0, rtol=0)
    np.testing.assert_allclose(np.asarray(r.expressions["moved"])[on], 2.0, rtol=1e-9)


@pytest.mark.parametrize("rtol", [1e-6, 1e-9, 1e-12])
def test_a_slide_ends_where_the_flow_above_turns_away(rtol):
    """Above, X' = t - 1, which points into the surface until t = 1. Below, X' =
    2, so the share below is 1 - 2/(3 - t), and Y(1) = 1 - 2·ln(1.25). From
    there X = 1 + (t - 1)²/2: it leaves the surface with no speed at all, which
    is not coming to rest on it."""
    r = _run(
        "species X, Y; X = 0; Y = 0\n"
        "J0: -> X; piecewise(2, X < 1, time - 1)\n"
        "J1: -> Y; piecewise(1, X < 1, 0)\n",
        4.0,
        tol={"rtol": rtol, "atol": rtol / 100},
    )
    t = np.asarray(r.time)
    x = np.where(t < 0.5, 2 * t, np.where(t < 1.0, 1.0, 1.0 + 0.5 * (t - 1.0) ** 2))
    y = np.where(
        t < 0.5,
        t,
        np.where(
            t < 1.0, t - 2.0 * np.log(2.5 / (3.0 - np.minimum(t, 1.0))), 1 - 2 * math.log(1.25)
        ),
    )
    np.testing.assert_allclose(r.species["X"], x, rtol=300 * rtol)
    np.testing.assert_allclose(r.species["Y"], y, rtol=300 * rtol, atol=rtol)


def test_a_slide_ends_where_the_flow_below_turns_away():
    """Below, X' = 2 - 2t, which turns at t = 1; above, X' = -1. X starts at 0.5
    and comes to 1 at 1 - sqrt(0.5). From t = 1 on, X = 1 - (t - 1)²."""
    r = _run(
        "species X, Y; X = 0.5; Y = 0\n"
        "J0: -> X; piecewise(2 - 2*time, X < 1, -1)\n"
        "J1: -> Y; piecewise(0, X < 1, 1)\n",
        3.0,
        n=31,
    )
    t = np.asarray(r.time)
    t_on = 1.0 - math.sqrt(0.5)
    x = np.where(t < t_on, 0.5 + 2 * t - t**2, np.where(t < 1.0, 1.0, 1.0 - (t - 1.0) ** 2))
    np.testing.assert_allclose(r.species["X"], x, rtol=1e-7, atol=1e-7)
    # The share above is (2 - 2t)/(3 - 2t) = 1 - 1/(3 - 2t).
    y1 = (1.0 - t_on) - 0.5 * math.log(3.0 - 2.0 * t_on)
    assert float(r.species["Y"][-1]) == pytest.approx(y1, rel=1e-6)


def test_a_surface_that_moves_with_time_carries_the_state_along():
    """X < 1 + t/2, and X' = 2 or -1: on the surface X' = 1/2, half of each."""
    r = _run(
        "species X, Y; X = 0; Y = 0\n"
        "J0: -> X; piecewise(2, X < 1 + 0.5*time, -1)\n"
        "J1: -> Y; piecewise(1, X < 1 + 0.5*time, 0)\n",
        6.0,
    )
    t = np.asarray(r.time)
    t_on = 1.0 / 1.5
    np.testing.assert_allclose(r.species["X"], np.minimum(2 * t, 1 + 0.5 * t), rtol=1e-8)
    np.testing.assert_allclose(
        r.species["Y"], np.where(t < t_on, t, t_on + 0.5 * (t - t_on)), rtol=1e-8, atol=1e-11
    )


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10])
def test_a_curved_surface_is_followed_and_not_chattered_along(rtol):
    """X·Z < 1 as Z decays: the state moves along the curve X = 1/Z = exp(t/10),
    and the share below, w, has 4w - 2 = X/10 (#2021's kind)."""
    r = _run(
        "species X, Y, Z; X = 0; Y = 0; Z = 1\n"
        "J0: -> X; piecewise(2, X*Z < 1, -2)\n"
        "J1: -> Y; piecewise(1, X*Z < 1, 0)\n"
        "J2: Z -> ; 0.1*Z\n",
        20.0,
        tol={"rtol": rtol, "atol": rtol / 100},
    )
    t = np.asarray(r.time)
    x, y, z = (np.asarray(r.species[k]) for k in "XYZ")
    np.testing.assert_allclose((x * z)[t > 1], 1.0, rtol=10 * rtol)
    np.testing.assert_allclose(z, np.exp(-0.1 * t), rtol=300 * rtol)
    from scipy.optimize import brentq

    t_on = brentq(lambda s: 2 * s * math.exp(-0.1 * s) - 1.0, 0.0, 1.0, xtol=1e-15)
    exact = t_on + 0.5 * (t - t_on) + 0.25 * (np.exp(0.1 * t) - math.exp(0.1 * t_on))
    np.testing.assert_allclose(y[t > 1], exact[t > 1], rtol=300 * rtol)
    assert r.solver_stats["n_steps"] < 1500


def test_what_a_switch_moves_between_two_species_is_kept():
    """A turns to B below the threshold and back above it: A + B never changes,
    whatever puts the state back on the surface."""
    r = _run(
        "species A, B; A = 0.2; B = 1.8\n"
        "J0: B -> A; piecewise(2, A*B < 0.9, 0)\n"
        "J1: A -> B; piecewise(0, A*B < 0.9, 1.5)\n",
        30.0,
        tol={"rtol": 1e-6, "atol": 1e-8},
    )
    a, b = np.asarray(r.species["A"]), np.asarray(r.species["B"])
    np.testing.assert_allclose(a + b, 2.0, rtol=1e-13)
    np.testing.assert_allclose((a * b)[-20:], 0.9, rtol=1e-6)


@pytest.mark.parametrize("above", [-0.5, -0.25], ids=["cancels", "does-not"])
@pytest.mark.parametrize("second", ["2*X < 2", "X >= 1", "3 - 3*X > 0", "X < 1"])
def test_one_surface_written_twice_is_one_slide(second, above):
    """Two terms of the rate read the surface, one of them written another way,
    and the two turn together. With one on each side the flow would be ``above +
    0.5``: at -0.5 it is zero, and would hold the state on the surface with Y's
    rate one side's. No state is above and below one surface at once."""
    lo, hi = ("0", "1") if ">=" in second else ("1", "0")
    r = _run(
        "species X, Y; X = 0; Y = 0\n"
        f"J0: -> X; piecewise(1, X < 1, {above})\n"
        f"J1: -> X; piecewise({lo}, {second}, {hi}) - 0.5\n"
        f"J2: -> Y; piecewise({lo}, {second}, {hi})\n",
        5.0,
    )
    t = np.asarray(r.time)
    t_on = 1.0 / 1.5
    share = (0.5 - above) / (2.0 - above)
    y = np.where(t < t_on, t, t_on + share * (t - t_on))
    np.testing.assert_allclose(r.species["Y"], y, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize(
    "second", ["X < 1/Z", "X/(X + 1/Z) < 0.5", "ln(X*Z) < 0", "sqrt(X*Z) < 1", "1/Z - X > 0"]
)
def test_one_curved_surface_written_two_ways_is_one_slide(second, rtol):
    """X*Z stays at 1, so X = exp(t/10) = Z^-1, and `X*Z < 1` holds a share
    1/2 + X/40 of the time from when 0.2 + 2t = exp(t/10). Y's condition is the
    same one written in another way. The two gradients have one direction only
    where the state is exactly on the surface."""
    on = 0.4
    for _ in range(50):
        on = (math.exp(0.1 * on) - 0.2) / 2.0
    share = 0.5 * (6.0 - on) + 0.25 * (math.exp(0.6) - math.exp(0.1 * on))
    r = _run(
        "species X, Z, Y, N; X = 0.2; Z = 1; Y = 0; N = 0\n"
        "J0: -> X; piecewise(2, X*Z < 1, -2)\nJ1: Z -> ; 0.1*Z\n"
        f"J2: -> Y; piecewise(1, {second}, 0)\n"
        f"E: at (!({second}) && time > 2): N = N + 1\n",
        6.0,
        tol={"rtol": rtol, "atol": rtol / 100},
    )
    assert r.species["Y"][-1] == pytest.approx(on + share, rel=max(10 * rtol, 1e-7))
    assert r.species["N"][-1] == 1.0


@pytest.mark.parametrize("second", ["2*X < 2*th", "X >= th", "3*th - 3*X > 0"])
def test_columns_across_one_surface_written_twice(second):
    """The two conditions turn together, whatever moves the threshold, so the order they turn in is
    no question. X = r·t crosses th at th/r: below it Y grows at k, above it at 5."""
    first, then = ("1", "7") if second == "X >= th" else ("7", "1")
    text = f"""
species X, Y; X = 0; Y = 0; th = 1; r = 2; k = 3
J0: -> X; r
J1: -> Y; piecewise(k, X < th, 5)*piecewise({first}, {second}, {then})
"""
    # On either side the second condition's factor is 7 below and 1 above.
    r = _run(text, 2.0, n=5, sensitivity_params=["th", "r", "k"])
    ty = r.species["Y"][-1]
    assert ty == pytest.approx(3 * 7 * 0.5 + 5 * 1.5, rel=1e-8)
    y = np.asarray(r.sensitivities)[-1, 1]
    want = [(3 * 7 - 5) / 2, -(3 * 7 - 5) / 4, 7 * 0.5]
    np.testing.assert_allclose(y, want, rtol=1e-7)


@pytest.mark.parametrize("on", ["X < 1", "X <= 1"])
def test_two_conditions_on_one_surface_read_it_as_written(on):
    """Up below 1 and down above it. Where neither condition holds at 1 itself, a
    state there does not move and stays, with Y as it is there. Where one does,
    its flow carries the state off to the side whose flow brings it back: a slide,
    half of each."""
    r = _run(
        "species X, Y; X = 1; Y = 0\n"
        f"J0: -> X; piecewise(1, {on}, 0) - piecewise(1, X > 1, 0)\n"
        f"J1: -> Y; piecewise(1, {on}, 0) + piecewise(3, X > 1, 0)\n",
        3.0,
    )
    np.testing.assert_allclose(r.species["X"], 1.0, rtol=1e-12)
    rate = 0.0 if on == "X < 1" else 2.0
    np.testing.assert_allclose(r.species["Y"], rate * np.asarray(r.time), rtol=1e-9)


# ── What happens during a slide ─────────────────────────────────────────────


def test_an_event_that_takes_the_state_off_the_surface_ends_the_slide():
    """At t = 2 X is set to 2. It falls at 1 and is back on the surface at t = 3."""
    r = _run(PLAIN + "E1: at (time >= 2): X = 2\n", 5.0, n=51)
    t = np.asarray(r.time)
    x = np.where(t < 0.5, 2 * t, np.where((t >= 2) & (t < 3), 4.0 - t, 1.0))
    y = np.where(t < 2, _plain_y(t), np.where(t < 3, 1.0, 1.0 + (t - 3.0) / 3.0))
    np.testing.assert_allclose(r.species["X"], x, rtol=1e-8)
    np.testing.assert_allclose(r.species["Y"], y, rtol=1e-8, atol=1e-11)


def test_an_event_that_turns_a_flow_away_ends_the_slide():
    """From t = 2 on both flows go down."""
    text = PLAIN.replace("up = 2;", "up = 2; ").replace("X = 0;", "X = 0; var_up = 2;", 1)
    text = text.replace("piecewise(up,", "piecewise(var_up,") + "E1: at (time >= 2): var_up = -3\n"
    r = _run(text, 4.0)
    t = np.asarray(r.time)
    np.testing.assert_allclose(
        r.species["X"], np.where(t < 2, np.minimum(2 * t, 1.0), 1.0 - 3.0 * (t - 2.0)), atol=1e-8
    )
    y = np.where(t < 2, _plain_y(t), 1.0 + (t - 2.0))
    np.testing.assert_allclose(r.species["Y"], y, rtol=1e-8, atol=1e-11)


def test_an_event_that_leaves_the_state_on_the_surface_starts_a_slide():
    """X falls away from 3 until the event puts it on the threshold."""
    r = _run(PLAIN.replace("X = 0;", "X = 3;") + "E1: at (time >= 1): X = th\n", 4.0)
    t = np.asarray(r.time)
    np.testing.assert_allclose(r.species["X"], np.where(t < 1, 3.0 - t, 1.0), rtol=1e-9)
    np.testing.assert_allclose(r.species["Y"], np.maximum(t - 1, 0) / 3.0, rtol=1e-8, atol=1e-11)


def test_a_time_switch_changes_the_shares_without_leaving_the_surface():
    """The flow below doubles at t = 2: the share below goes from 1/3 to 1/5."""
    r = _run(
        "species X, Y; X = 0; Y = 0\n"
        "J0: -> X; piecewise(piecewise(2, time < 2, 4), X < 1, -1)\n"
        "J1: -> Y; piecewise(1, X < 1, 0)\n",
        5.0,
    )
    t = np.asarray(r.time)
    np.testing.assert_allclose(r.species["X"], np.minimum(2 * t, 1.0), rtol=1e-9)
    y = np.where(t < 2, _plain_y(t), 1.0 + (t - 2.0) / 5.0)
    np.testing.assert_allclose(r.species["Y"], y, rtol=1e-8, atol=1e-11)


def test_a_run_goes_on_from_a_slide_and_a_second_run_is_the_same():
    """A run that starts where the last one stopped, on the surface, and one from
    the start again give what one long run gives."""
    model = _model(PLAIN)
    sim = _sim(model)
    whole = sim.run(t_span=(0, 4), n_points=5, **TIGHT)
    model.reset()
    sim.run(t_span=(0, 2), n_points=3, **TIGHT)
    rest = sim.run(t_span=(2, 4), n_points=3, **TIGHT)
    np.testing.assert_allclose(rest.species["Y"][-1], whole.species["Y"][-1], rtol=1e-9)
    model.reset()
    again = sim.run(t_span=(0, 4), n_points=5, **TIGHT)
    np.testing.assert_array_equal(np.asarray(again.species), np.asarray(whole.species))


def test_rows_during_a_slide_move_nothing():
    few = _run(PLAIN, 4.0, n=2)
    many = _run(PLAIN, 4.0, n=401)
    assert few.solver_stats["n_steps"] == many.solver_stats["n_steps"]
    np.testing.assert_array_equal(np.asarray(few.species)[-1], np.asarray(many.species)[-1])


# ── Events on the surface slid along ────────────────────────────────────────

#: S moves at 1 + 2·sin(t) below 1 and at 2·sin(t) - 1 above it, however it is
#: made up. It gets to 1 at ARRIVES and slides there, leaves upward at LEAVES,
#: where the flow above has just turned and S has no speed at all, and falls
#: through 1 at FALLS, from where it stays below until t = 4.5.
LEAVES = math.pi / 6.0
SURFACES = {
    "own": ("S", "species S; S = 0.5", "S' = {rate}", "S = S + {by}"),
    "sum": (
        "A + B",
        "species A, B; A = 0.4; B = 0.1",
        "B' = 0.4 - 0.7*B; A' = {rate} - (0.4 - 0.7*B)",
        "A = A + {by}",
    ),
    "product": (
        "A*(1 + B)",
        "species A, B; A = 0.4; B = 0.25",
        "B' = 0.4 - 0.7*B; A' = ({rate} - A*(0.4 - 0.7*B))/(1 + B)",
        "A = A + {by}/(1 + B)",
    ),
}
ARRIVES = 0.36689286  # t + 2·(1 - cos(t)) = 1/2
FALLS = 3.81680192  # 2·(cos(LEAVES) - cos(t)) = t - LEAVES


def _leaves_and_falls(surface: str, triggers: list[str], more: str = "") -> str:
    """The model, with an event for each trigger that counts its fires and notes
    when the first one was."""
    s, start, moves, jump = SURFACES[surface]
    lines = [start, moves.format(rate="(piecewise(1, @ < 1, -1) + 2*sin(time))")]
    for i, trigger in enumerate(triggers):
        lines.append(f"species N{i}, T{i}; N{i} = 0; T{i} = -1")
        lines.append(
            f"E{i}: at ({trigger}): N{i} = N{i} + 1, T{i} = piecewise(time, T{i} < 0, T{i})"
        )
    text = "\n".join([*lines, more.replace("JUMP", jump)]) + "\n"
    return text.replace("@", s)


def _fires(text: str, n: int, rtol: float, t_end: float = 4.5):
    r = _run(text, t_end, n=4, tol={"rtol": rtol, "atol": rtol / 100})
    counts = [int(r.species[f"N{i}"][-1]) for i in range(n)]
    return counts, [float(r.species[f"T{i}"][-1]) for i in range(n)]


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("surface", SURFACES)
def test_an_event_on_the_surface_slid_along_fires_as_on_it(surface, rtol):
    """The state is on the surface but for the last digits, or, where the surface
    is curved, a small part of the tolerance. An event read off those fired
    hundreds of times, and more or fewer with each tolerance."""
    text = _leaves_and_falls(surface, ["@ > 1", "@ >= 1", "@ < 1", "@ <= 1"])
    counts, first = _fires(text, 4, rtol)
    assert counts == [1, 1, 1, 1]
    near = max(100 * rtol, 1e-7)
    np.testing.assert_allclose(first, [LEAVES, ARRIVES, FALLS, FALLS], atol=near)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("surface", SURFACES)
def test_the_rest_of_a_trigger_is_read_as_ever_during_a_slide(surface, rtol):
    """0.45 is during the slide, and 1 past its end."""
    triggers = [
        "@ >= 1 && time > 0.45",
        "@ > 1 && time > 0.45",
        "@ > 1 && time > 1",
        "@ > 1 || time > 0.45",
        "2*(@) >= 2 && time > 0.45",
        "flag > 0.5 && time > 0.45",
        "!(@ < 1)",
    ]
    text = _leaves_and_falls(surface, triggers, "flag := piecewise(1, @ >= 1, 0)")
    counts, first = _fires(text.replace("@", SURFACES[surface][0]), 7, rtol)
    assert counts == [1] * 7
    np.testing.assert_allclose(
        first, [0.45, LEAVES, 1.0, 0.45, 0.45, 0.45, ARRIVES], atol=max(100 * rtol, 1e-7)
    )


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("surface", SURFACES)
def test_an_event_that_moves_the_state_off_the_surface_has_it_read_there(surface, rtol):
    """Put 0.002 above the surface at t = 0.45, S is back on it by t = 0.47 and
    slides again until it leaves."""
    text = _leaves_and_falls(
        surface,
        ["@ > 1", "@ >= 1", "@ < 1", "@ <= 1"],
        "OFF: at (time > 0.45): JUMP".replace("JUMP", SURFACES[surface][3].format(by="0.002")),
    )
    counts, first = _fires(text, 4, rtol)
    assert counts == [2, 1, 1, 2]
    np.testing.assert_allclose(first[0], 0.45, atol=1e-6)


@pytest.mark.parametrize("rtol", [1e-5, 1e-7, 1e-9])
def test_an_event_during_a_slide_on_a_curved_surface_fires_once(rtol):
    """X*Z stays at 1 to the end, with Z falling away under it."""
    r = _run(
        "species X, Z, N, M; X = 0; Z = 1; N = 0; M = 0\n"
        "J0: -> X; piecewise(2, X*Z < 1, -2)\nJ1: Z -> ; 0.1*Z\n"
        "E0: at (X*Z >= 1 && time > 3): N = N + 1\nE1: at (2*Z*X > 2): M = M + 1\n",
        20.0,
        tol={"rtol": rtol, "atol": rtol / 100},
    )
    on = np.asarray(r.time) >= 1.0
    np.testing.assert_allclose((r.species["X"] * r.species["Z"])[on], 1.0, atol=10 * rtol)
    assert (r.species["N"][-1], r.species["M"][-1]) == (1.0, 0.0)


#: The controller holds X at 1 until SWITCHED_OFF, from when both sides' flows are
#: the same and take X {after} of it.
SWITCHED_OFF = 3.5088537972786265
FOUR = ["{s} > 1", "{s} >= 1", "{s} < 1", "{s} <= 1"]


def _counted(text: str, triggers: list[str]) -> str:
    return text + "".join(
        f"species N{i}; N{i} = 0\nE{i}: at ({trigger}): N{i} = N{i} + 1\n"
        for i, trigger in enumerate(triggers)
    )


def _counts(text: str, n: int, rtol: float, t_end: float, cuts=()) -> list[int]:
    """How often each event fires, in runs that go on from one another at `cuts`."""
    sim = _sim(_model(text))
    start, how = 0.0, {}
    for end in (*cuts, t_end):
        r = sim.run(t_span=(start, end), n_points=3, rtol=rtol, atol=rtol / 100, **how)
        start, how = end, {"start": "live"}
    return [int(r.species[f"N{i}"][-1]) for i in range(n)]


@pytest.mark.parametrize("cuts", [(), (SWITCHED_OFF,), (2.0, SWITCHED_OFF, 5.0)])
@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("after, fires", [(-0.5, [0, 1, 1, 0]), (0.5, [1, 1, 0, 0])])
def test_a_slide_that_ends_where_both_sides_become_the_same(after, fires, rtol, cuts):
    """A slide leaves the state a few of its last digits off the surface, on either
    side. With no difference between the two flows left to move it by, it stayed
    on the wrong one, and turned the events there and back."""

    def rate(on):
        return f"piecewise({on}, time < {SWITCHED_OFF!r}, {after})"

    text = f"species X; X = 0\nX' = piecewise({rate(1)}, X < 1, {rate(-1)})\n"
    assert _counts(_counted(text, [c.format(s="X") for c in FOUR]), 4, rtol, 8.0, cuts) == fires


@pytest.mark.parametrize("cuts", [(), (5.8333333333333339,), (3.0, 5.8333333333334), (5.8334,)])
@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10])
def test_a_slide_the_state_leaves_with_no_speed_fires_no_event_twice(rtol, cuts):
    """X*Z moves at Z*(3.5 - 0.6*t) below 1, and so stays at 1 until t = 3.5/0.6,
    from where it falls away as the square of the time. The solver's error takes
    it back over 1 on its way, against the flow. An event that took that for a
    crossing fired again, and turned the switch, a thousand times over."""
    text = (
        "species X, Z; X = 0; Z = 1.2\nZ' = -0.3*Z\n"
        "X' = piecewise(3.5 - 0.6*time, X*Z < 1, -0.5) + 0.3*X\n"
    )
    triggers = ["X*Z > 1", "X*Z >= 1", "X*Z < 1", "2*X*Z <= 2"]
    assert _counts(_counted(text, triggers), 4, rtol, 8.0, cuts) == [0, 1, 1, 0]


@pytest.mark.parametrize(
    "cuts",
    [
        (0.45,),
        (LEAVES,),
        (math.nextafter(LEAVES, 0.0), LEAVES, math.nextafter(LEAVES, 1.0)),
        (LEAVES + 1e-9, LEAVES + 1e-6, LEAVES + 1e-3),
        (0.4, 0.45, 0.5, 0.52, 1.0, 2.0),
    ],
    ids=["during", "at-its-end", "about-its-end", "past-its-end", "many"],
)
@pytest.mark.parametrize("rtol", [1e-5, 1e-8])
@pytest.mark.parametrize("surface", SURFACES)
def test_runs_that_go_on_from_one_another_fire_as_one_run(surface, rtol, cuts):
    """What a run slides along, or has just left, goes on into the next run. Read
    off the state there, the triggers turned at the start of each."""
    text = _leaves_and_falls(surface, ["@ > 1", "@ >= 1", "@ < 1", "@ <= 1"])
    assert _counts(text.replace("@", SURFACES[surface][0]), 4, rtol, 4.5, cuts) == [1, 1, 1, 1]


def test_what_a_run_slid_along_goes_with_the_models_event_state():
    """Through a clone, event_carry() and set_event_carry(), and the record a run is
    done again from: each fires as the run they stand in for."""
    text = _leaves_and_falls("product", ["@ > 1", "@ >= 1", "@ < 1", "@ <= 1"])
    text = text.replace("@", SURFACES["product"][0])
    tol = {"rtol": 1e-5, "atol": 1e-7, "n_points": 3}
    rest = {"t_span": (0.45, 4.5), "start": "live", **tol}
    model = _model(text)
    sim = _sim(model)
    sim.run(t_span=(0, 0.45), **tol)
    carry = model._core.event_carry()
    slides, sides = carry[3]
    assert len(slides) == 1
    assert [(event, side) for event, _, _, side, _, _ in sides] == [(i, 0) for i in range(4)]

    clone = model.clone()
    given = model.clone()
    given._core.set_event_carry(carry)
    assert clone._core.event_carry() == given._core.event_carry() == carry
    on = sim.run(**rest)
    assert [int(on.species[f"N{i}"][-1]) for i in range(4)] == [1, 1, 1, 1]

    record = json.loads(json.dumps(on.record))
    assert record["run"]["start_carry"]["events"]["thresholds"] == [
        [list(one) for one in slides],
        [list(one) for one in sides],
    ]
    for again in (_sim(clone).run(**rest), _sim(given).run(**rest), on.rerun()):
        np.testing.assert_array_equal(np.asarray(again.species), np.asarray(on.species))


def test_a_run_just_past_a_slide_hands_on_the_side_it_left_for():
    model = _model(
        _counted(
            "species X; X = 0\nX' = piecewise(3.5 - 0.6*time, X < 1, -0.5)\n",
            [c.format(s="X") for c in FOUR],
        )
    )
    _sim(model).run(t_span=(0, 5.8333333333333339 + 1e-7), n_points=3, rtol=1e-6, atol=1e-8)
    t, triggers, _, (slides, sides) = model._core.event_carry()
    assert triggers == [False, False, True, True] and slides == []
    assert [side[0] for side in sides] == [0, 1, 2, 3]
    # Each by its own comparison, above 0 where it holds: X goes down.
    assert [side[3] for side in sides] == [-1, -1, 1, 1]
    with pytest.raises(ValueError, match="event"):
        model._core.set_event_carry((t, triggers, [], ([], [(9, *sides[0][1:])])))


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
def test_an_event_at_a_set_point_that_then_moves_on_fires_as_the_state_leaves_it(rtol):
    """The heater holds T at its set point, which is 20 until t = 30 and rises from
    there: `T > 20` is false during the hold, and true once the set point takes
    T along. Read as on the set point to the end of the slide, it never fired."""
    r = _run(
        "species T, N, At; T = 15; N = 0; At = -1\n"
        "Ts := 20 + 0.5*piecewise(time - 30, time > 30, 0)\n"
        "T' = -0.1*(T - 10) + piecewise(3, T < Ts, 0)\nE: at (T > 20): N = N + 1, At = time\n",
        40.0,
        tol={"rtol": rtol, "atol": rtol / 100},
    )
    assert r.species["N"][-1] == 1.0
    np.testing.assert_allclose(r.species["At"][-1], 30.0, atol=100 * rtol)
    np.testing.assert_allclose(r.species["T"][-1], 25.0, rtol=10 * rtol)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("cuts", [(), (30.0,), (10.0, 35.0)])
@pytest.mark.parametrize(
    "event, at_40, fires",
    [
        ("up = 0.5", 25.0, [1, 1, 0, 0]),
        ("up = 5", 40.0 - 20.0 * math.exp(-1.0), [1, 1, 0, 0]),
        ("up = -0.4", 16.0, [0, 1, 1, 0]),
        ("up = -5", 10.0 + 10.0 * math.exp(-1.0), [0, 1, 1, 0]),
        ("Ts = 25", 25.0, [1, 1, 0, 0]),
        ("Ts = 15", 15.0, [0, 1, 1, 0]),
    ],
)
def test_an_event_that_ends_the_hold_of_a_set_point(event, at_40, fires, rtol, cuts):
    """T is held at 20 until an event at t = 30 moves the set point, at once or by a
    slope. With the heater on T can follow a rise of 2 a unit time, and with it off a
    fall of 1, and goes on behind a set point that moves faster."""
    text = _counted(
        "species T, Ts, up; T = 15; Ts = 20; up = 0\nTs' = up\n"
        "T' = -0.1*(T - 10) + piecewise(3, T < Ts, 0)\n"
        f"GO: at (time >= 30): {event}\n",
        [c.format(s="T").replace("1", "20") for c in FOUR],
    )
    sim = _sim(_model(text))
    start, how = 0.0, {}
    for end in (*cuts, 40.0):
        r = sim.run(t_span=(start, end), n_points=3, rtol=rtol, atol=rtol / 100, **how)
        start, how = end, {"start": "live"}
    assert [int(r.species[f"N{i}"][-1]) for i in range(4)] == fires
    np.testing.assert_allclose(r.species["T"][-1], at_40, rtol=100 * rtol)


@pytest.mark.parametrize("cut", [math.nextafter(3.0, 0.0), 3.0, math.nextafter(3.0, 4.0)])
@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("event", ["q = 1.5", "r = 0.1", "r = 5"])
@pytest.mark.parametrize("surface", ["sum", "product"])
def test_a_run_cut_where_an_event_moves_the_surface(surface, event, rtol, cut):
    """The next run starts from the last row, which is off a curved surface by a part
    of the tolerance, and has the set point off `1` by a rounding at most."""
    at, start, moves, _ = SURFACES[surface]
    text = _counted(
        f"{start}\nspecies q, r; q = 1; r = 0\nq' = r\n"
        + moves.format(rate=f"piecewise(2, {at} < q, -1)")
        + f"\nGO: at (time >= 3): {event}\n",
        [c.format(s=f"({at})") for c in FOUR],
    )
    assert _counts(text, 4, rtol, 6.0, (cut,)) == [1, 1, 0, 0]


# ── Two surfaces ────────────────────────────────────────────────────────────

#: Each of X1 and X2 slides along its own threshold, a third of the time below
#: it, and X2's flow reads X1's switch.
TWO = """
species X1, X2, Y1, Y2; X1 = 0; X2 = 0; Y1 = 0; Y2 = 0
J0: -> X1; piecewise(2, X1 < 1, -1)
J1: -> X2; piecewise(3, X2 < 2, -1) + 0.6*piecewise(1, X1 < 1, -1)
J2: -> Y1; piecewise(1, X1 < 1, 0)
J3: -> Y2; piecewise(1, X2 < 2, 0)
"""


@pytest.mark.parametrize("how", [{}, {"codegen": True}, {"force_sparse_linear_solver": True}])
def test_two_slides_at_once_that_flows_read_apart(how):
    """X1 slides from t = 0.5, a third below. From there X2's extra rate is 0.6·
    (1/3 - 2/3) = -0.2. X2 is 1.8 at t = 0.5 and 2 at t = 0.5 + 0.2/2.8. Its share
    below then has 4w - 1 - 0.2 = 0: w = 0.3."""
    r = _run(TWO, 6.0, **how)
    t = np.asarray(r.time)
    t2 = 0.5 + 0.2 / 2.8
    np.testing.assert_allclose(
        r.species["Y1"], np.where(t < 0.5, t, 0.5 + (t - 0.5) / 3.0), rtol=1e-8, atol=1e-11
    )
    np.testing.assert_allclose(
        r.species["Y2"], np.where(t < t2, t, t2 + 0.3 * (t - t2)), rtol=1e-8, atol=1e-11
    )
    assert r.solver_stats["n_steps"] < 200


JOINT = """
species X1, X2, Z; X1 = 0; X2 = 0; Z = 0
J0: -> X1; piecewise(2, X1 < 1, -1)
J1: -> X2; piecewise(2, X2 < 1, -1)
"""


def test_a_rate_that_reads_two_slides_together_is_refused_by_name():
    """The slides fix that each condition holds a third of the time, and not how
    much of it both do: Z's rate has no single value (contract D5)."""
    with pytest.raises(SimulationError) as err:
        _run(JOINT + "J2: -> Z; piecewise(1, X1 < 1 && X2 < 1, 0)\n", 3.0)
    assert err.value.code == "solver.slide_not_unique"
    text = str(err.value)
    assert "the rate of species 'Z'" in text and "At t = 0.5 " in text
    assert "switch 0, compare in" in text and ",," not in text and "slot" not in text


def test_a_product_of_two_conditions_is_refused_as_their_conjunction_is():
    with pytest.raises(SimulationError) as err:
        _run(
            JOINT + "J2: -> Z; piecewise(1, X1 < 1, 0)*piecewise(1, X2 < 1, 0)\n",
            3.0,
        )
    assert err.value.code == "solver.slide_not_unique"


@pytest.mark.parametrize(
    "rate",
    [
        "piecewise(1, X1 >= 1 && X2 < 1, 0)",
        "piecewise(1, X1 < 1 && X2 >= 1, 0)",
        "piecewise(1, X1 >= 1 && X2 >= 1, 0)",
        "piecewise(1, X1 < 1 || X2 >= 1, 0)",
        "piecewise(1, X1 >= 1, 0)*piecewise(1, X2 < 1, 0)",
        "piecewise(piecewise(1, X2 < 1, 0), X1 >= 1, 0)",
    ],
)
def test_two_conditions_together_are_refused_on_any_pair_of_their_sides(rate):
    """`X1 >= 1 && X2 < 1` is 0 where both are below and where only one is above
    on X1's account, so it takes X1 above and X2 below to show it reads both."""
    for text in (f"J2: -> Z; {rate}\n", f"seen := {rate}\n"):
        with pytest.raises(SimulationError) as err:
            _run(JOINT + text, 3.0)
        assert err.value.code == "solver.slide_not_unique"


@pytest.mark.parametrize("n, below", [(4, {0}), (4, {3}), (4, {1, 2}), (5, {4}), (5, {1, 3})])
def test_conditions_read_together_are_refused_whichever_ones_are_turned_round(n, below):
    """Of the 2^n ways the conditions can stand, the rate is 1 in one."""
    lines = [f"species X{i}; X{i} = {0.1 * i}" for i in range(n)] + ["species Z; Z = 0"]
    lines += [f"X{i}' = piecewise(2, X{i} < 1, -1)" for i in range(n)]
    reads = " && ".join(f"X{i} {'<' if i in below else '>='} 1" for i in range(n))
    with pytest.raises(SimulationError) as err:
        _run("\n".join(lines) + f"\nZ' = piecewise(1, {reads}, 0)\n", 3.0)
    assert err.value.code == "solver.slide_not_unique"


def test_conditions_that_are_nested_but_do_not_meet_are_not_refused():
    """The inner condition is read only where X3, which never gets to 1, is."""
    r = _run(
        JOINT
        + "species X3; X3 = 0; J3: -> X3; 0.1\n"
        + "J2: -> Z; piecewise(1, X1 < 1, 0) + piecewise(piecewise(1, X2 < 1, 0), X3 >= 1, 0)\n",
        3.5,
    )
    assert r.species["Z"][-1] == pytest.approx(0.5 + 3.0 / 3.0, rel=1e-8)


def test_a_sum_of_terms_that_read_one_condition_each_is_not_refused():
    r = _run(
        JOINT + "J2: -> Z; 1e6*piecewise(1, X1 < 1, 0) + 1e-3*piecewise(1, X2 < 1, 0) + 7*X1*X2\n",
        3.0,
    )
    assert np.all(np.isfinite(np.asarray(r.species["Z"])))


@pytest.mark.parametrize("part, refused", [(1e-6, True), (1e-13, False)])
def test_a_joint_part_of_a_rate_counts_past_its_rounding(part, refused):
    """A millionth of a rate read off both is refused, and what the rounding of a
    sum of terms that read one each leaves is not."""
    text = JOINT + f"J2: -> Z; 1 + piecewise({part}, X1 < 1 && X2 < 1, 0)\n"
    if refused:
        with pytest.raises(SimulationError) as err:
            _run(text, 3.0)
        assert err.value.code == "solver.slide_not_unique"
    else:
        assert _run(text, 3.0).species["Z"][-1] == pytest.approx(3.0, rel=1e-9)


@pytest.mark.parametrize("a, b, c", [(0.1, 0.7, 0.3), (1.1, 2.3, 0.9), (0.017, 13.7, 5.3)])
def test_the_rounding_of_a_sum_is_not_a_joint_part(a, b, c):
    r = _run(
        JOINT + f"J2: -> Z; {a}*piecewise(1, X1 < 1, 0) + {b}*piecewise(1, X2 < 1, 0) + {c}/3\n",
        3.0,
    )
    held = 0.5 + 2.5 / 3.0
    assert r.species["Z"][-1] == pytest.approx((a + b) * held + c, rel=1e-8)


@pytest.mark.parametrize("n", [3, 5, 8])
def test_several_that_all_move_each_other_slide_together(n):
    """Each switch pushes its own species by 1 and every other by 0.1. On all the
    surfaces at once the pushes q cancel the drifts b: (0.9*I + 0.1*ones) q = -b,
    and a condition holds (q + 1)/2 of the time."""
    b = 0.3 * np.cos(np.arange(n))
    push = 0.9 * np.eye(n) + 0.1
    lines = [f"species X{i}, Z{i}; X{i} = 1; Z{i} = 0" for i in range(n)]
    for i in range(n):
        terms = [f"{push[i, j]:.17g}*piecewise(1, X{j} < 1, -1)" for j in range(n)]
        lines.append(f"X{i}' = {' + '.join(terms)} + ({b[i]:.17g})")
        lines.append(f"Z{i}' = piecewise(1, X{i} < 1, 0)")
    r = _run("\n".join(lines) + "\n", 2.0, n=5)
    share = (np.linalg.solve(push, -b) + 1.0) / 2.0
    for i in range(n):
        np.testing.assert_allclose(r.species[f"X{i}"], 1.0, rtol=1e-9)
        np.testing.assert_allclose(r.species[f"Z{i}"], share[i] * np.asarray(r.time), rtol=1e-8)


def test_two_that_move_each_other_slide_beside_many_that_do_not():
    """Whether slides hold together was asked of every subset of them, which took
    minutes with two dozen, though all but A and B keep to themselves."""
    n = 24
    lines = [f"species X{i}; X{i} = {0.2 + 0.01 * i}" for i in range(n)]
    lines += [f"X{i}' = piecewise(1, X{i} < 1, {-1 - 0.01 * i})" for i in range(n)]
    lines += [
        "species A, B; A = 0.5; B = 0.4",
        "A' = piecewise(1, A < 1, -1) + 0.4*piecewise(1, B < 1, -1)",
        "B' = piecewise(1, B < 1, -1) + 0.4*piecewise(1, A < 1, -1)",
    ]
    began = time.process_time()
    r = _run("\n".join(lines) + "\n", 3.0, n=4)
    assert time.process_time() - began < 20.0
    np.testing.assert_allclose(np.asarray(r.species)[1:], 1.0, rtol=1e-9)


def test_a_function_no_rate_reads_is_refused_too():
    """Its value has none either, and a row would have to give one."""
    with pytest.raises(SimulationError) as err:
        _run(JOINT + "both := piecewise(1, X1 < 1 && X2 < 1, 0)\n", 3.0)
    assert err.value.code == "solver.slide_not_unique"
    assert "function 'both'" in str(err.value)


def test_a_joint_rate_is_no_matter_until_both_slide():
    """X2 never reaches its threshold, so the conjunction reads X1's alone."""
    r = _run(
        JOINT.replace("piecewise(2, X2 < 1, -1)", "0.1")
        + "J2: -> Z; piecewise(1, X1 < 1 && X2 < 1, 0)\n",
        4.0,
    )
    t = np.asarray(r.time)
    np.testing.assert_allclose(
        r.species["Z"], np.where(t < 0.5, t, 0.5 + (t - 0.5) / 3.0), rtol=1e-8, atol=1e-11
    )


# ── What is still refused ───────────────────────────────────────────────────


def test_columns_are_refused_by_name_once_a_slide_begins():
    """Their rule is a later phase's (contract D4). The run before the slide has
    its columns."""
    model = _model(PLAIN)
    with pytest.raises(SensitivityRefusedDuringRunError) as err:
        _sim(model, sensitivity_params=["up"]).run(t_span=(0, 2), n_points=3, **TIGHT)
    assert err.value.code == "sens.refused_during_run"
    assert "held on the surface of a state-dependent rate-law switch" in str(err.value)
    assert "switch 0, compare in" in str(err.value)
    model.reset()
    r = _sim(model, sensitivity_params=["up"]).run(t_span=(0, 0.4), n_points=3, **TIGHT)
    assert np.asarray(r.sensitivities)[-1, 0, 0] == pytest.approx(0.4, rel=1e-8)


def test_a_surface_that_moves_with_the_switch_slid_along_is_refused_by_name():
    """Y's threshold is 1.5 less the value of X's switch. X slides, so where Y's
    threshold stands has no answer."""
    with pytest.raises(NotSupportedError) as err:
        _run(
            "species X, Y; X = 0; Y = 0\n"
            "J0: -> X; piecewise(1, X < 1, -1)\n"
            "J1: -> Y; piecewise(1, piecewise(0, X < 1, 1) + Y < 1.5, -1)\n",
            3.0,
        )
    assert err.value.code == "held.slide"
    assert "switch 0, compare in" in str(err.value) and "slot" not in str(err.value)


def test_a_side_that_has_no_value_on_the_surface_is_refused_as_not_finite():
    with pytest.raises(SimulationError) as err:
        _run("species X; X = 1\nJ0: -> X; piecewise(1, X <= 1, ln(X - 1))\n", 3.0)
    assert err.value.code == "solver.branch_not_finite"
