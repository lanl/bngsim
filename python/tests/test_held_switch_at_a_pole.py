"""A condition over the state that changes sign at a pole or a jump of what it compares switches
there (#2540).

``tan(Y/5 + 0.3) > 0`` turns false where ``tan`` falls from +inf to -inf. The held engine found the
change of sign, and then asked the residual's gradient which way the state was going: ``tan`` rises
on both sides of its pole, so the run stayed on the first branch, with nothing said. ``atan(1/Y)``,
which jumps, was the same.

The oracle is the closed form: ``Y' = 1`` where the condition holds and ``2`` where it does not, so
Y(20) follows from the values of Y at which the condition turns.
"""

import math

import bngsim
import numpy as np
import pytest

NET = """begin parameters
 1 c 1
 2 thr 0.5
end parameters
begin functions
 1 f() {law}
end functions
begin species
 1 Y() {start}
 2 N() 0
end species
begin reactions
 1 0 1 f
end reactions
begin groups
 1 Yobs 1
 2 Nobs 2
end groups
"""

PI = math.pi
R2 = math.sqrt(2.0)


def _model(tmp_path, law, start=0.0):
    path = tmp_path / "m.net"
    path.write_text(NET.format(law=law, start=start))
    return bngsim.Model.from_net(str(path))


def _run(model, t_end=20.0, n_points=5, **kwargs):
    sim = bngsim.Simulator(model, method="ode", switches="held", **kwargs)
    return sim.run(t_span=(0, t_end), n_points=n_points, rtol=1e-10, atol=1e-12)


def _reaches(turns, first, start=0.0, t_end=20.0):
    """Y(t_end), where the condition is ``first`` at the start and turns at each of ``turns``."""
    y, t, holds = start, 0.0, first
    for turn in turns:
        speed = 1.0 if holds else 2.0
        if t + (turn - y) / speed >= t_end:
            break
        t += (turn - y) / speed
        y, holds = turn, not holds
    return y + (t_end - t) * (1.0 if holds else 2.0)


#: By condition: the values of Y it turns at, in order, and whether it holds at Y = 0.
CONDITIONS = {
    "tan(Yobs/5+0.3)>0": ([5 * (k * PI / 2 - 0.3) for k in range(1, 9)], True),
    "0>=tan(Yobs/5+0.3)": ([5 * (k * PI / 2 - 0.3) for k in range(1, 9)], False),
    "1/cos(Yobs/4)>thr": ([4 * (k * PI - PI / 2) for k in range(1, 5)], True),
    "1/(Yobs-7)>thr": ([7, 9], False),
    "(Yobs-7)^(-1)>thr": ([7, 9], False),
    "1/(Yobs-7)^3>8": ([7, 7.5], False),
    # u + 1/u + 4 > 0 for u = Y - 7
    "1/(Yobs-7)+Yobs>3": ([5 - math.sqrt(3), 5 + math.sqrt(3), 7], False),
    "Yobs/(Yobs-7)>=0": ([7], False),
    "exp(1/(Yobs-7))>2": ([7, 7 + 1 / math.log(2)], False),
    "atan(1/(Yobs-7))>0": ([7], False),
    "1/(1-exp((Yobs-7)/3))>0": ([7], True),
    # The pole turns the abs and the max too, which the comparison reads.
    "abs(1/(Yobs-7))>2": ([6.5, 7.5], False),
    "max(1/(Yobs-7),0)>1": ([7, 8], False),
    # Of a pole that has one sign on both sides, only the zeros count.
    "1/(Yobs-7)^2>thr": ([7 - R2, 7 + R2], False),
}


@pytest.mark.parametrize("law", CONDITIONS)
def test_the_run_switches_at_a_pole_or_a_jump(tmp_path, law):
    turns, first = CONDITIONS[law]
    got = _run(_model(tmp_path, f"if({law},c,2*c)")).species[-1, 0]
    assert got == pytest.approx(_reaches(turns, first), abs=1e-7)


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("start", [0.0, 6.999, 7.001])
@pytest.mark.parametrize(
    ("law", "poles", "first"),
    [("tan(Yobs/5+0.3)>0", 1, True), ("1/cos(Yobs/4)>thr", 2, True)],
)
def test_no_turn_is_lost_on_a_long_step_that_ends_at_a_pole(
    tmp_path, law, poles, first, start, rtol
):
    # The rates are constant between the turns, so the steps grow past several of them.
    turns = (
        [5 * (k * PI / 2 - 0.3) for k in range(1, 40)]
        if poles == 1
        else [4 * (k * PI - PI / 2) for k in range(1, 40)]
    )
    ahead = [y for y in turns if y > start]
    holds = first == ((len(turns) - len(ahead)) % 2 == 0)
    sim = bngsim.Simulator(
        _model(tmp_path, f"if({law},c,2*c)", start=start), method="ode", switches="held"
    )
    got = sim.run(t_span=(0, 60), n_points=2, rtol=rtol, atol=1e-10).species[-1, 0]
    assert got == pytest.approx(_reaches(ahead, holds, start, 60.0), rel=1e-6)


@pytest.mark.parametrize("n_points", [2, 21, 201])
def test_a_row_on_the_pole_itself_does_not_hide_it(tmp_path, n_points):
    # Y is 7 at t = 7 to the last bit or beside it, whichever row or step ends there.
    got = _run(_model(tmp_path, "if(1/(Yobs-7)<0,c,2*c)"), n_points=n_points)
    assert got.species[-1, 0] == pytest.approx(_reaches([7], True), abs=1e-7)


@pytest.mark.parametrize(
    ("law", "expected"),
    [
        ("if(1/(Yobs-7)<0,c,2*c)", 7 + 2 * 20),  # on the pole at the start
        ("if(1/(7-Yobs)>0,c,2*c)", 7 + 2 * 20),
    ],
)
def test_a_run_that_starts_on_the_pole_leaves_it(tmp_path, law, expected):
    got = _run(_model(tmp_path, law, start=7)).species[-1, 0]
    assert got == pytest.approx(expected, abs=1e-7)


def test_a_floor_whose_argument_jumps_takes_the_step_it_lands_on(tmp_path):
    # atan(1/(Y - 7)) jumps from -pi/2 to pi/2 at Y = 7, past two whole numbers, and falls
    # through 1 at 7 + 1/tan(1): the floor is -2, then 1, then 0. It is -1 up to 7 - 1/tan(1).
    law = "3+floor(atan(1/(Yobs-7)))"
    got = _run(_model(tmp_path, law)).species[-1, 0]
    u = 1 / math.tan(1.0)
    t = (7 - u) / 2 + u / 1 + u / 4
    assert got == pytest.approx(7 + u + 3 * (20 - t), abs=1e-7)


def test_two_reciprocal_waves_of_the_time_in_one_condition(tmp_path):
    # sec(t/3) > csc(t/3): the poles of each, and where they meet.
    law = "if(1/cos(time()/3)>1/sin(time()/3+0.1),c,2*c)"
    got = _run(_model(tmp_path, law)).species[-1, 0]
    # The two are equal where cos(a) = sin(a + 0.1): a = pi/4 - 0.05 + k*pi.
    turns = sorted(
        [3 * (PI / 4 - 0.05 + k * PI) for k in range(3)]
        + [3 * (PI / 2 + k * PI) for k in range(3)]
        + [3 * (k * PI - 0.1) for k in range(1, 4)]
    )
    edges = [0.0, *[t for t in turns if t < 20], 20.0]
    want = 0.0
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mid = (a + b) / 6
        want += (b - a) * (1 if 1 / math.cos(mid) > 1 / math.sin(mid + 0.1) else 2)
    assert got == pytest.approx(want, abs=1e-7)


def test_a_state_pushed_back_onto_the_pole_is_refused(tmp_path):
    # Y rises below 7 and falls above it: it can stay on neither side.
    with pytest.raises(Exception, match="(?i)chatter|slide|come to rest on the surface"):
        _run(_model(tmp_path, "if(1/(Yobs-7)>0,-c,c)"))


@pytest.mark.parametrize(
    ("trigger", "at"),
    [
        ("1/(X - 7) > 0.5", 7.0),
        ("tan(X/5 + 0.3) < 0", 5 * (PI / 2 - 0.3)),
        ("arctan(1/(X - 7)) > 0", 7.0),
    ],
)
def test_an_event_fires_at_the_pole_of_its_trigger(trigger, at):
    model = bngsim.Model.from_antimony_string(
        f"model m; species X, N; X = 0; N = 0; k = 1; J: -> X; k; at ({trigger}): N = N + X; end"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held")
    got = sim.run(t_span=(0, 8), n_points=9, rtol=1e-10, atol=1e-12)
    i = list(got.species_names).index("N")
    assert got.species[-1, i] == pytest.approx(at, abs=1e-7)


@pytest.mark.parametrize("law", ["tan(Yobs/5+0.3)>0", "atan(1/(Yobs-7))>0"])
def test_a_column_across_the_pole_is_refused_by_name(tmp_path, law):
    model = _model(tmp_path, f"if({law},c,2*c)")
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="at a pole or a jump"):
        _run(model, sensitivity_params=["c"])


def test_columns_before_the_pole_are_right(tmp_path):
    model = _model(tmp_path, "if(tan(Yobs/5+0.3)>0,c,2*c)")
    got = _run(model, t_end=6.0, sensitivity_params=["c"])
    np.testing.assert_allclose(np.ravel(got.sensitivities[-1])[0], 6.0, rtol=1e-8)


_TWO = """model two; species Y, Z; Y = 0; Z = 0; m = 3;
J1: -> Y; {rate}; J2: -> Z; piecewise(1, {holds}, 2); end"""


def _z(rate, holds, t_end, n_points=2, **kwargs):
    model = bngsim.Model.from_antimony_string(_TWO.format(rate=rate, holds=holds))
    sim = bngsim.Simulator(model, method="ode", switches="held")
    got = sim.run(t_span=(0, t_end), n_points=n_points, **kwargs)
    return got.species[-1, list(got.species_names).index("Z")]


@pytest.mark.parametrize("n_points", [2, 51])
@pytest.mark.parametrize("t_end", [50, 500])
@pytest.mark.parametrize(
    "holds",
    [
        "1/(Y - m) < 0.5",
        "0 > 1/(m*(Y - m))",
        "1/(m - Y) > 0",
        "Y/(m - Y) >= 0",
        "arctan(1/(Y - m)) < 0",
        "exp(1/(Y - m)) < 2",
    ],
)
def test_a_state_that_settles_at_the_pole_is_refused(holds, t_end, n_points):
    # Y nears m and never gets there, so Z is t_end. Rounding takes Y across.
    with pytest.raises(bngsim.SimulationError, match="come to rest on the surface"):
        _z("m - Y", holds, t_end, n_points, rtol=1e-10, atol=1e-12)


_FED = """model fed; species A, Y, Z; A = 3; Y = 0; Z = 0; m = 3; k = {k};
J1: A -> Y; k*A; J2: -> Z; piecewise(1, {holds}, 2); end"""

_RELAXING = """model relaxing; species Y, Z; Y = 0; Z = 0; m = 3; k = {k};
J1: -> Y; k*(m - Y); J2: -> Z; piecewise(1, {holds}, 2); end"""


@pytest.mark.parametrize("t_end", [500, 5000])
@pytest.mark.parametrize("k", [1, 30])
@pytest.mark.parametrize(
    "holds",
    ["1/(Y - m) < 0.5", "Y/(m - Y) >= 0", "arctan(1/(m - Y)) > 0", "tan(pi*Y/(2*m)) > 0"],
)
@pytest.mark.parametrize("text", [_FED, _RELAXING], ids=["fed", "relaxing"])
def test_a_flow_that_dies_away_does_not_take_the_state_over(text, holds, k, t_end):
    # At these tolerances its speed times the time left is above them, and what it covers is not.
    model = bngsim.Model.from_antimony_string(text.format(k=k, holds=holds))
    sim = bngsim.Simulator(model, method="ode", switches="held")
    try:
        got = sim.run(t_span=(0, t_end), n_points=2, rtol=1e-12, atol=1e-14)
    except bngsim.SimulationError as refused:
        assert "come to rest on the surface" in str(refused)
    else:
        assert got.species[-1, list(got.species_names).index("Z")] == pytest.approx(t_end)


@pytest.mark.parametrize("holds", ["1/(Y - m) < 0", "1/(m - Y) > 0", "arctan(1/(Y - m)) < 0"])
@pytest.mark.parametrize("beyond", ["0.001", "5"])
def test_a_state_that_goes_over_the_pole_has_an_answer(holds, beyond):
    # Y comes at speed 1, and past m it creeps or runs.
    got = _z(f"piecewise(1, {holds}, {beyond})", holds, 20, rtol=1e-10, atol=1e-12)
    assert got == pytest.approx(3 + 2 * 17, abs=1e-7)


def test_pin_kAtAPole():
    """Pins ``kAtAPole`` (= 1e150 in src/held_roots.hpp) against a fall: this condition has a zero,
    and just before it reads above 1e130. Y gets to m at t* = 10*ln(1 + m/10), so dZ/dm of
    Z = t* + 2*(10 - t*) is -1/1.3. (At a rate of 1, Y would be read as a clock.)"""
    model = bngsim.Model.from_antimony_string(
        "model steep; species Y, Z; Y = 0; Z = 0; m = 3;\n"
        "J1: -> Y; 1 + 0.1*Y; J2: -> Z; piecewise(2, 1e150*(Y - m) > 0, 1); end"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["m"])
    got = sim.run(t_span=(0, 10), n_points=2, rtol=1e-10, atol=1e-12)
    z = list(got.species_names).index("Z")
    assert got.species[-1, z] == pytest.approx(20 - 10 * math.log(1.3), abs=1e-7)
    assert got.sensitivities[-1, z, 0] == pytest.approx(-1 / 1.3, abs=1e-6)


@pytest.mark.parametrize("off", ["0", "2e6", "1e9"])
def test_a_threshold_read_in_treads_of_its_rounding_has_a_column(off):
    # (Y + off) - (m + off) is flat for some way before its zero, which is not a jump.
    model = bngsim.Model.from_antimony_string(
        f"model treads; species Y, Z; Y = 0; Z = 0; m = 3; off = {off};\n"
        "J1: -> Y; 1 + 0.1*Y; J2: -> Z; piecewise(2, Y + off > m + off, 1); end"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=["m"])
    got = sim.run(t_span=(0, 10), n_points=2, rtol=1e-10, atol=1e-12)
    z = list(got.species_names).index("Z")
    assert got.sensitivities[-1, z, 0] == pytest.approx(-1 / 1.3, abs=1e-6)


def test_a_condition_flat_up_to_its_pole_switches_there_and_back():
    # exp(1/(Y - m)) - 2 is -2 to the last bit below m, infinite just past it, and 0 at
    # m + 1/ln(2), which Y gets to at speed 5.
    holds = "exp(1/(Y - m)) < 2"
    got = _z("piecewise(1, Y < m, 5)", holds, 20, rtol=1e-10, atol=1e-12)
    assert got == pytest.approx(20 + 1 / (5 * math.log(2)), abs=1e-7)


def _z2(body, t_end, tol):
    model = bngsim.Model.from_antimony_string(
        f"model beside; species Y, Z1, Z2; Y = 20; Z1 = 0; Z2 = 0; {body} end"
    )
    sim = bngsim.Simulator(model, method="ode", switches="held")
    result = sim.run(t_span=(0, t_end), n_points=2, rtol=tol, atol=tol / 1000)
    return result.species[-1, list(result.species_names).index("Z2")]


@pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-8, 1e-9, 1e-10, 1e-12])
@pytest.mark.parametrize("beside", ["Y > 7", "Y > 7.0000000000001"])
@pytest.mark.parametrize("law", ["1/(Y - 7) > 0", "Y/(Y - 7) > 0", "atan(1/(Y - 7)) > 0"])
def test_a_pole_crossed_just_after_another_switch(law, beside, tol):
    """The search starts again at the other switch, a rounding before the pole: there is no way to
    the pole to read, and it was taken for a zero."""
    body = (
        f"J1: Y -> ; 0.3*Y; K1: -> Z1; piecewise(1, {beside}, 2);"
        f"K2: -> Z2; piecewise(1, {law}, 2);"
    )
    at = math.log(20 / 7) / 0.3
    assert _z2(body, 6.0, tol) == pytest.approx(at + 2 * (6 - at), abs=max(1e-3, 20 * tol))


@pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-8, 1e-9, 1e-10, 1e-12])
@pytest.mark.parametrize("law", ["1/(Y - 7) > 0", "Y/(Y - 7) > 0", "atan(1/(Y - 7)) > 0"])
def test_an_event_puts_the_state_on_the_pole(law, tol):
    body = f"J1: Y -> ; 0.3*Y; K2: -> Z2; piecewise(1, {law}, 2); at (time > 1): Y = 7;"
    assert _z2(body, 3.0, tol) == pytest.approx(5.0, abs=max(1e-3, 20 * tol))
