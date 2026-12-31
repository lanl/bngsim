"""A state that rests on the corner of ``hypot(u, v)``, which is where u = v = 0.

Issue #2538. hypot has no derivative there: moved by ε along a direction that
moves u or v, it is |ε| times a length. Its partials read 0 at the corner, so that
a run can start on it and leave. A state that stays took that 0 for its whole run:
with X = Y = 0 at rest and P made at the rate ``hypot(X, Y)``, dP/dks came back 0,
where the one-sided value is what ``abs(X)`` gives. The steady state did the same.

A column that takes the state off the corner is refused by name. Every other one is
returned, and the expected values are closed forms.
"""

from __future__ import annotations

import contextlib
import itertools
import math

import bngsim
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder

NET = """begin parameters
    1 ks {ks}
    2 kd 0.5
    3 ky 0
    4 kc 1
    5 x0 {x0}
end parameters
begin functions
    1 rate() {law}
    2 feed() {feed}
end functions
begin species
    1 X() x0
    2 Y() 0
    3 P() 0
end species
begin reactions
    1 0 1 feed
    2 1 0 kd
    3 0 2 ky
    4 2 0 kd
    5 0 3 rate
    6 3 0 kd
end reactions
begin groups
    1 Xo 1
    2 Yo 2
end groups
"""
HYPOT = "hypot(Xo,Yo)"
Refused = bngsim.SensitivityRefusedForParametersError


def _model(tmp_path, law=HYPOT, ks=0, x0=0, feed="ks"):
    net = tmp_path / "m.net"
    net.write_text(NET.format(law=law, ks=ks, x0=x0, feed=feed))
    return bngsim.Model.from_net(net)


def _sim(model, params, **kwargs):
    return bngsim.Simulator(model, method="ode", sensitivity_params=params, **kwargs)


def _slope_of_p(model, params, times=(0, 2, 4), **kwargs):
    run = _sim(model, params, **kwargs).run(sample_times=list(times), rtol=1e-10, atol=1e-13)
    return np.asarray(run.sensitivities)[:, 2, :]


def _made(t):
    """P(t) for P' = X - P/2 where X' = 1 - X/2 and both start at 0: dP/dks of ``abs(X)``."""
    return 4 * (1 - math.exp(-t / 2)) - 2 * t * math.exp(-t / 2)


# ─── A run ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("params", [["ks"], ["ky"], ["kd", "ks"], ["ks", "ky"]])
def test_a_column_that_leaves_the_corner_is_refused_by_name(tmp_path, params):
    with pytest.raises(Refused, match=r"hypot\(u, v\) in function 'rate'") as refused:
        _slope_of_p(_model(tmp_path), params)
    said = str(refused.value)
    assert "t = 2 " in said
    for name in ("ks", "ky", "kd"):
        assert (name in said) == (name in params and name != "kd")


def test_the_columns_that_stay_on_the_corner_are_returned(tmp_path):
    """X and Y are 0 whatever their decay is."""
    assert (_slope_of_p(_model(tmp_path), ["kd", "kc"]) == 0).all()


def test_a_corner_off_zero(tmp_path):
    """X rests at ks/kd = 2, and Y at 0."""
    model = _model(tmp_path, "hypot(Xo-2,Yo)", ks=1, x0=2)
    with pytest.raises(Refused, match="hypot"):
        _slope_of_p(model, ["ks"])
    # kc is read by nothing, and ky*0 moves Y alone.
    assert (_slope_of_p(model, ["kc"]) == 0).all()


def test_a_corner_that_moves_with_the_state(tmp_path):
    """X rests at x0 = ks/kd, where u = X - ks/kd: ks moves the two terms of u apart, for X
    starts where it did, and x0 moves X alone."""
    model = _model(tmp_path, "hypot(Xo-ks/kd,Yo)", ks=1, x0=2)
    for name in ("ks", "x0"):
        with pytest.raises(Refused, match="hypot"):
            _slope_of_p(model, [name])


def test_a_column_that_moves_the_state_and_the_corner_alike_is_returned(tmp_path):
    """X stays at x0, which nothing moves it from, and u = X - x0 is 0 at every x0."""
    model = _model(tmp_path, "3*x0+hypot(Xo-x0,Yo)", x0=0.7, feed="kd*x0")
    want = 6 * (1 - math.exp(-2))
    assert _slope_of_p(model, ["x0"])[-1, 0] == pytest.approx(want, rel=1e-9)


def test_an_initial_condition_that_leaves_the_corner_is_refused(tmp_path):
    with pytest.raises(Refused, match="hypot"):
        _slope_of_p(_model(tmp_path), [], sensitivity_ic=["X()"])
    run = _sim(_model(tmp_path), [], sensitivity_ic=["P()"]).run(t_span=(0, 4), n_points=3)
    assert np.asarray(run.sensitivities_ic)[-1, 2, 0] == pytest.approx(math.exp(-2), rel=1e-6)


@pytest.mark.parametrize(
    "law",
    [
        "hypot(Xo,Yo)^2",  # smooth through the corner
        "ky*hypot(Xo,Yo)",  # times 0
        "max(hypot(Xo,Yo),1)",  # hypot is not the one taken
        "hypot(Xo^2,Yo)",  # u moves at second order, v not at all
    ],
)
def test_a_law_with_no_corner_there_is_not_refused(tmp_path, law):
    assert np.abs(_slope_of_p(_model(tmp_path, law), ["ks"])).max() < 1e-12


def test_a_corner_too_faint_for_the_tolerance_is_not_refused(tmp_path):
    """The two sides are 4e-13 apart in the rate of P's column. Over 4 time units that is
    far below the column's tolerance, and over 1e4 it could add up to more."""
    faint = "1e-13*hypot(Xo,Yo)"
    sim = _sim(_model(tmp_path, faint), ["ks"])
    run = sim.run(t_span=(0, 4), n_points=2, rtol=1e-8, atol=1e-10)
    assert np.asarray(run.sensitivities)[-1, 2, 0] == pytest.approx(0, abs=1e-11)
    with pytest.raises(Refused, match="hypot"):
        _sim(_model(tmp_path, faint), ["ks"]).run(
            t_span=(0, 1e4), n_points=2, rtol=1e-8, atol=1e-10
        )


def test_a_run_that_starts_on_the_corner_and_leaves_is_not_refused(tmp_path):
    slope = _slope_of_p(_model(tmp_path, ks=1), ["ks"])
    assert slope[:, 0] == pytest.approx([_made(0), _made(2), _made(4)], rel=1e-8)


def test_a_rest_that_ends_before_the_first_row_is_seen(tmp_path):
    """X and Y rest until 1.5, and no row is on the corner but the start."""
    model = _model(tmp_path, feed="ks+kc*if(time()>1.5,1,0)")
    with pytest.raises(Refused, match=r"t = 1\.5 .*column of ks:.*hypot"):
        _slope_of_p(model, ["ks", "kc"])
    slope = _slope_of_p(model, ["kc"])
    assert slope[:, 0] == pytest.approx([0, _made(0.5), _made(2.5)], rel=1e-8)


def test_a_state_that_passes_the_corner_is_not_refused(tmp_path):
    """u = t - 2 is 0 at the row at 2, for no time: √((t-2)² + X²) is |t-2| to first order."""
    slope = _slope_of_p(_model(tmp_path, "hypot(time()-2,Xo)"), ["ks"])
    assert np.abs(slope).max() < 1e-6


def test_a_state_that_settles_beside_the_corner_keeps_its_side(tmp_path):
    """X rises to 2 and is below it at every time, so dP/dks goes to -1/kd²."""
    slope = _slope_of_p(_model(tmp_path, "hypot(Xo-2,Yo)", ks=1), ["ks"], [0, 50, 100])
    assert slope[1:, 0] == pytest.approx([-4, -4], rel=1e-7)


def _with_event(starts_at, sets_to):
    """P' = hypot(X, 0) - P/2 where X' = ks - X/2 with ks = 0, and X := `sets_to` at t = 2."""
    b = ModelBuilder()
    for name, value in (("ks", 0.0), ("kd", 0.5), ("to", sets_to)):
        b.add_parameter(name, value)
    x, p = b.add_species("X", starts_at), b.add_species("P", 0.0)
    b.add_observable("Xo", [(x, 1.0)])
    b.add_function("rate", "hypot(Xo,0)")
    b.add_reaction([], [x], "elementary", "ks")
    b.add_reaction([x], [], "elementary", "kd")
    b.add_reaction([], [p], "functional", "rate")
    b.add_reaction([p], [], "elementary", "kd")
    b.add_event("reset", "time() >= 2", [(x, "to")])
    return bngsim.Model(_core=b.build())


def _p_after_event(params, starts_at, sets_to, times):
    sim = _sim(_with_event(starts_at, sets_to), params)
    run = sim.run(sample_times=times, rtol=1e-10, atol=1e-13)
    return np.asarray(run.sensitivities)[-1, 1, :]


def _two_copies(share, between=0):
    """X' = ks Z² - X/2 and W' = `share` ks V - W/2 at ks = 0, where V is Z² by an equation of
    its own. X and W are 0, and their columns in ks are apart by 1 - `share` and by what the
    solver's error is in Z² and V. P is made at the rate hypot(X - W, 0). `between` species
    that nothing moves stand between X and W."""
    b = ModelBuilder()
    for name, value in (("ks", 0.0), ("kd", 0.5), ("share", share)):
        b.add_parameter(name, value)
    at = {"P": b.add_species("P", 0.0), "X": b.add_species("X", 0.0)}
    for k in range(between):
        b.add_species(f"S{k}", 1.0)
    for name, value in (("W", 0.0), ("Z", 0.1), ("V", 0.01)):
        at[name] = b.add_species(name, value)
    for name, species in at.items():
        b.add_observable(name + "o", [(species, 1.0)])
    makes = {
        "X": "ks*Zo^2",
        "W": "share*ks*Vo",
        "Z": "Zo*(1-Zo)",
        "V": "2*Vo*(1-Zo)",
        "P": "hypot(Xo-Wo,0)",
    }
    for name, law in makes.items():
        b.add_function("make" + name, law)
        b.add_reaction([], [at[name]], "functional", "make" + name)
    for name in ("X", "W", "P"):
        b.add_reaction([at[name]], [], "elementary", "kd")
    return bngsim.Model(_core=b.build())


@pytest.mark.parametrize("between", [0, 11, 28, 69, 168])
@pytest.mark.parametrize("rtol", [1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12])
def test_columns_that_are_apart_by_the_solvers_error_are_not_told_apart(rtol, between):
    """The error adds up to 65 tolerances here, and hypot(X - W, 0) is 0 at every ks. The
    numbers of species are those at which X and W weigh most alike in one sum of terms."""
    run = _sim(_two_copies(1.0, between), ["ks"]).run(
        t_span=(0, 20), n_points=101, rtol=rtol, atol=rtol * 1e-3
    )
    columns = np.asarray(run.sensitivities)[:, :, 0]
    assert (columns[:, 0] == 0).all()
    x, w = columns[1:, 1], columns[1:, 2 + between]
    assert x.min() > 0
    assert np.abs(x - w).max() > 0  # there is an error to tell


def test_columns_that_are_a_hundredth_apart_are_told_apart():
    with pytest.raises(Refused, match="hypot"):
        _sim(_two_copies(0.99), ["ks"]).run(t_span=(0, 20), n_points=101, rtol=1e-8, atol=1e-11)


def test_a_state_an_event_puts_on_the_corner_is_seen():
    """X is 0 from t = 2 on, where ks moves it and kd does not. P(2) = 2e^{-1}, so
    P(4) = 2e^{-2} and dP/dkd is that of kd's decay of P and of X before the event."""
    for params in (["ks"], ["to"]):
        with pytest.raises(Refused, match=r"at t = 4 .*hypot"):
            _p_after_event(params, 1.0, 0.0, [0, 4])
    # P = 2 e^{-4 kd} at t = 4, for X and P decay at the one rate.
    want = -8 * math.exp(-2)
    assert _p_after_event(["kd"], 1.0, 0.0, [0, 4]) == pytest.approx([want], rel=1e-8)


def test_an_event_that_puts_the_state_on_the_corner_at_the_last_row():
    """The state is on the corner at the row's time, and has rested there for none."""
    for times in ([0, 2], [0, 1, 2]):
        got = _p_after_event(["ks", "to"], 1.0, 0.0, times)
        assert got == pytest.approx([_made(2), 0], rel=1e-8)


def test_an_event_that_takes_the_state_off_the_corner_ends_a_rest():
    """The rest is over before the first row after the start, and the event is what sees it."""
    with pytest.raises(Refused, match=r"at t = 2 .*column of ks:.*hypot"):
        _p_after_event(["to", "ks"], 0.0, 1.0, [0, 4])
    # P(4) = to · 2 e^{-1} from the event on.
    want = 2 * math.exp(-1)
    assert _p_after_event(["to"], 0.0, 1.0, [0, 4]) == pytest.approx([want], rel=1e-8)


def test_a_state_too_small_for_hypot_is_on_the_corner(tmp_path):
    """hypot is √(u² + v²), whose squares are 0 from 1e-162 down, and with them its partials.
    X decays from x0, so dP/dx0 is t e^{-t/2} at every x0 above 0."""
    want = [2 * math.exp(-1), 4 * math.exp(-2)]
    slope = _slope_of_p(_model(tmp_path, x0=1e-120), ["x0"])
    assert slope[1:, 0] == pytest.approx(want, rel=1e-8)
    with pytest.raises(Refused, match="hypot"):
        _slope_of_p(_model(tmp_path, x0=1e-170), ["x0"])


def test_a_species_that_runs_out(tmp_path):
    """X = e^{-t/2} never is 0, and dP/dks goes to 1/kd² = 4, but the solver takes X as low as
    1e-200 in some runs. There the column of ks is refused, and it was 0. In the others it is
    right, and so are the columns that run out with X in every one."""
    right = 0
    for end, rtol in itertools.product([1e3, 1e4, 1e6], [1e-4, 1e-6, 1e-8, 1e-10]):

        def at_the_end(name, end=end, rtol=rtol):
            sim = _sim(_model(tmp_path, x0=1), [name])
            run = sim.run(t_span=(0, end), n_points=5, rtol=rtol, atol=1e-10)
            return np.asarray(run.sensitivities)[-1, 2, 0]

        for name in ("kd", "x0"):
            assert at_the_end(name) == pytest.approx(0, abs=1e-6)
        with contextlib.suppress(Refused):
            assert at_the_end("ks") == pytest.approx(4, rel=1e-3)
            right += 1
    assert right >= 4  # 8 of the 12 on the machine this was written on


# ─── A steady state ──────────────────────────────────────────────────────────


def _steady(model, params, method="newton"):
    result = bngsim.Simulator(model, method="ode").steady_state(
        sensitivity_params=params, method=method
    )
    return np.asarray(result.sensitivity)[2]


@pytest.mark.parametrize("method", ["newton", "integration"])
@pytest.mark.parametrize(
    ("law", "ks", "x0"), [(HYPOT, 0, 0), (HYPOT, 0, 1), ("hypot(Xo-0.6,Yo)", 0.3, 0)]
)
def test_a_steady_state_on_the_corner_is_refused(tmp_path, method, law, ks, x0):
    with pytest.raises(Refused, match=r"hypot\(u, v\) in function 'rate'.* ks moves u or v"):
        _steady(_model(tmp_path, law, ks=ks, x0=x0), ["kc", "ks"], method)


def test_a_steady_state_on_the_corner_keeps_its_other_columns(tmp_path):
    assert (_steady(_model(tmp_path), ["kd", "kc"]) == 0).all()
    assert np.abs(_steady(_model(tmp_path, "hypot(Xo,Yo)^2"), ["ks", "kd"])).max() < 1e-12
    # Written as where X rests, the corner moves with it.
    model = _model(tmp_path, "hypot(Xo-ks/kd,Yo)", ks=0.3)
    assert np.abs(_steady(model, ["ks", "kd"])).max() < 1e-12


def test_a_steady_state_off_the_corner_is_not_refused(tmp_path):
    assert _steady(_model(tmp_path, ks=0.3), ["ks"]) == pytest.approx([4], rel=1e-9)


def test_a_steady_state_on_the_corner_with_a_conserved_total(tmp_path):
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n 1 kf 1\n 2 kr 1\n 3 kd 0.5\nend parameters\n"
        "begin functions\n 1 rate() hypot(Ao-Bo,0)\nend functions\n"
        "begin species\n 1 A() 1\n 2 B() 0\n 3 P() 0\nend species\n"
        "begin reactions\n 1 1 2 kf\n 2 2 1 kr\n 3 0 3 rate\n 4 3 0 kd\nend reactions\n"
        "begin groups\n 1 Ao 1\n 2 Bo 2\nend groups\n"
    )
    model = bngsim.Model.from_net(net)
    with pytest.raises(Refused, match=r"hypot\(u, v\) in function 'rate'.* kf moves u or v"):
        _steady(model, ["kf"])
    assert np.abs(_steady(model, ["kd"])).max() < 1e-12


def test_a_steady_state_on_the_corner_to_rounding(tmp_path):
    """A = 0.1 and B = 0.2 at rest, and their sum is 5.6e-17 above 0.3."""
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n 1 ka 0.1\n 2 kb 0.2\n 3 kd 1\nend parameters\n"
        "begin functions\n 1 rate() hypot(Ao+Bo-0.3,0)\nend functions\n"
        "begin species\n 1 A() 0\n 2 B() 0\n 3 P() 0\nend species\n"
        "begin reactions\n 1 0 1 ka\n 2 1 0 kd\n 3 0 2 kb\n 4 2 0 kd\n 5 0 3 rate\n"
        " 6 3 0 kd\nend reactions\n"
        "begin groups\n 1 Ao 1\n 2 Bo 2\nend groups\n"
    )
    with pytest.raises(Refused, match=r"hypot\(u, v\) in function 'rate'.* ka moves u or v"):
        _steady(bngsim.Model.from_net(net), ["ka"])


@pytest.mark.parametrize(
    ("x", "reactions"),
    [
        # X is fixed at p, and nothing but the law reads it, or Y is made from it.
        ("$X() p", "1 2 0 one"),
        ("$X() p", "1 1 1,2 one\n 2 2 0 one"),
        # X has no loss of its own: X' = p - Y and Y' = X - Y.
        ("X() 0", "1 0 1 integrated\n 2 1 1,2 one\n 3 2 0 one"),
        # X' = Y - Z + p - X, and p moves Y and Z alike and 1e13 times as far.
        (
            "X() 0",
            "1 0 2,4 large\n 2 2 0 one\n 3 4 0 one\n 4 0 1 apart\n 5 1 0 one",
        ),
    ],
    ids=["fixed", "fixed, read", "no loss of its own", "beside large columns"],
)
def test_a_steady_state_on_the_corner_whatever_moves_it(tmp_path, x, reactions):
    """p moves X, by 1 to 1, and the rate of P is hypot(X, 0)."""
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n 1 p 0\n 2 one 1\nend parameters\n"
        "begin functions\n 1 rate() hypot(Xo,0)\n 2 integrated() p-Yo\n 3 large() 1e13*p\n"
        " 4 apart() Yo-Zo+p\nend functions\n"
        f"begin species\n 1 {x}\n 2 Y() 0\n 3 P() 0\n 4 Z() 0\nend species\n"
        f"begin reactions\n {reactions}\n 8 0 3 rate\n 9 3 0 one\nend reactions\n"
        "begin groups\n 1 Xo 1\n 2 Yo 2\n 3 Zo 4\nend groups\n"
    )
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode")
    with pytest.raises(Refused, match="a change of p moves u or v"):
        sim.steady_state(sensitivity_params=["p"])


# ─── A hypot that reads another ──────────────────────────────────────────────


NESTED = [
    # The law of X, Y and Z, and what it is for a move of X alone, of size 1, to either side.
    ("hypot(hypot(Xo,Yo),Zo)", (1, 1)),
    ("hypot(Zo,hypot(Xo,Yo))", (1, 1)),
    ("hypot(inner(),Zo)", (1, 1)),
    ("hypot(inner()-Xo,Zo)", (0, 2)),
    ("hypot(hypot(inner()-Xo,0),Zo)", (0, 2)),
    ("hypot(Zo,Yo)+2*Xo", (2, -2)),
    ("hypot(hypot(Xo,Yo),Zo)^2", (0, 0)),
    ("hypot(inner(),Zo)-hypot(Xo,0)", (0, 0)),
]


def _nested(tmp_path, law):
    """X' = ks - X, Y' = -Y, Z' = -Z and P' = law - P, with X, Y, Z and P at rest at 0."""
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n 1 ks 0\n 2 one 1\nend parameters\n"
        f"begin functions\n 1 inner() hypot(Xo,Yo)\n 2 rate() {law}\nend functions\n"
        "begin species\n 1 X() 0\n 2 Y() 0\n 3 P() 0\n 4 Z() 0\nend species\n"
        "begin reactions\n 1 0 1 ks\n 2 1 0 one\n 3 2 0 one\n 4 4 0 one\n 5 0 3 rate\n"
        " 6 3 0 one\nend reactions\n"
        "begin groups\n 1 Xo 1\n 2 Yo 2\n 3 Zo 4\nend groups\n"
    )
    return bngsim.Model.from_net(net)


@pytest.mark.parametrize("steady", [False, True], ids=["run", "steady state"])
@pytest.mark.parametrize(("law", "either_side"), NESTED, ids=[law for law, _ in NESTED])
def test_a_hypot_that_reads_another(tmp_path, law, either_side, steady):
    """The slope of P for an increase of ks is the first of the two, and for a decrease minus the
    second. It is the derivative where they are one, and bngsim's partials give it."""
    up, down = either_side[0], -either_side[1]
    model = _nested(tmp_path, law)

    def slope():
        if steady:
            return _steady(model, ["ks"])[0]
        return _slope_of_p(model, ["ks"], [0, 20, 40])[-1, 0]

    if up != down:
        with pytest.raises(Refused, match="the corner of hypot"):
            slope()
    else:
        assert slope() == pytest.approx(up, abs=1e-6)


@pytest.mark.parametrize(
    "law", ["hypot(inner()+Xo,0)-hypot(Xo,0)", "hypot(Xo-inner(),Zo)-hypot(Xo,0)"]
)
def test_two_sides_that_agree_beside_partials_that_do_not(tmp_path, law):
    """P's slope is 1 on both sides of ks = 0, or -1, and 0 by the partials that read 0 there."""
    with pytest.raises(Refused, match="hypot"):
        _steady(_nested(tmp_path, law), ["ks"])


def test_the_function_named_is_the_one_that_has_no_slope(tmp_path):
    """inner() is on its corner too, and no rate reads it."""
    with pytest.raises(Refused, match=r"hypot\(u, v\) in function 'rate'"):
        _steady(_nested(tmp_path, "hypot(Xo,0)"), ["ks"])


def test_a_hypot_that_only_a_species_left_out_is_made_by(tmp_path):
    model = _nested(tmp_path, "hypot(Xo,Yo)")
    mask = ["X()", "Y()", "Z()"]
    result = bngsim.Simulator(model, method="ode").steady_state(
        sensitivity_params=["ks"], mask=mask
    )
    column = np.asarray(result.sensitivity)[:, 0]
    assert column[[0, 1, 3]] == pytest.approx([1, 0, 0])
    assert np.isnan(column[2])


# ─── A model whose exact derivatives cannot be read ──────────────────────────


def test_a_law_that_cannot_be_asked_is_refused(tmp_path, monkeypatch):
    """Whether the state is on the corner is read off dual numbers, so without them nothing
    says that it is not."""
    monkeypatch.setenv("BNGSIM_NO_DUAL_NUMBERS", "1")
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="cannot tell whether .* rests"):
        _slope_of_p(_model(tmp_path, ks=1), ["ks"])
    # A law that calls no hypot is not asked.
    slope = _slope_of_p(_model(tmp_path, "sqrt(1+Xo^2+Yo^2)"), ["ks"])
    assert np.isfinite(slope).all()
