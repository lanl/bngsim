"""The steady-state solver on the held engine (issue #2058, contract G12).

``steady_state()`` integrates through the engine, so a switch the state crosses on
its way to rest is a crossing, and Newton's method solves on fixed branches: its root
is accepted only where the sign of every switch's surface gives the branch it was
solved on. Every model here has its steady state in closed form, worked out in its
test.
"""

from __future__ import annotations

import time
from pathlib import Path

import bngsim
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"

METHODS = pytest.mark.parametrize("method", ["integration", "newton"])
HOW = pytest.mark.parametrize(
    "how",
    [
        {},
        {"codegen": True},
        {"jacobian": "fd"},
        {"force_sparse_linear_solver": True},
        {"codegen": True, "jacobian": "fd"},
    ],
    ids=["plain", "compiled", "fd", "sparse", "compiled-fd"],
)


@pytest.fixture
def net(tmp_path):
    """A model of ``.net`` text, from the rows of its blocks. Each species ``X()`` has
    the observable ``Xo``."""
    made = []

    def make(params, species, functions, reactions) -> bngsim.Model:
        groups = [f"{s.split('(')[0]}o {i}" for i, s in enumerate(species, 1)]
        blocks = {
            "parameters": params,
            "functions": functions,
            "species": species,
            "reactions": reactions,
            "groups": groups,
        }
        text = "".join(
            f"begin {name}\n"
            + "".join(f"    {i} {row}\n" for i, row in enumerate(rows, 1))
            + f"end {name}\n"
            for name, rows in blocks.items()
        )
        path = tmp_path / f"m{len(made)}.net"
        path.write_text(text)
        made.append(path)
        return bngsim.Model.from_net(str(path))

    return make


def _held(model, **kw) -> bngsim.Simulator:
    return bngsim.Simulator(model, method="ode", switches="held", **kw)


def _rest(model, method="integration", how=None, **kw):
    r = _held(model, **(how or {})).steady_state(method=method, **kw)
    assert r.converged
    return np.asarray(r.concentrations), r


# ── A crossing on the way to rest ───────────────────────────────────────────


def _step(net, x0="0", lo="10", hi="2", f="if(Xo<th,lo,hi)", more=()):
    """X' = r - kd X, with r = lo below th = 3 and hi above it."""
    return net(
        ["th 3", f"lo {lo}", f"hi {hi}", "kd 0.5"],
        [f"X() {x0}"],
        [f"r() {f}", *more],
        ["0 1 r", "1 0 kd"],
    )


@HOW
@METHODS
@pytest.mark.parametrize("x0", ["0", "9", "3"], ids=["below", "above", "on it"])
def test_a_state_that_crosses_on_its_way_to_rest(net, x0, method, how) -> None:
    # Below 3 the rates are at rest at lo/kd = 20, above it at hi/kd = 4. A state
    # from below crosses and rests at 4; the root at 20 is not on its own side.
    # dX/dhi = 1/kd, dX/dkd = -hi/kd^2, and neither th nor lo moves it.
    names = ["th", "lo", "hi", "kd"]
    x, r = _rest(_step(net, x0), method, how, sensitivity_params=names)
    np.testing.assert_allclose(x, [4.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[0.0, 0.0, 2.0, -8.0]], atol=1e-9)


@METHODS
def test_a_root_on_the_other_side_of_its_branch_is_not_taken(net, method) -> None:
    # Both branches have a root on their own side: X = 1 below 3 and X = 8 above.
    # Each start keeps its own. From 2.9, on the branch below, Newton's method
    # solves to 1, and from 3.1 to 8.
    for x0, rest in (("0", 1.0), ("2.9", 1.0), ("3.1", 8.0), ("20", 8.0)):
        x, _ = _rest(_step(net, x0, lo="0.5", hi="4"), method)
        np.testing.assert_allclose(x, [rest], rtol=1e-9)


@METHODS
def test_a_root_past_the_surface_by_less_than_its_tolerance(net, method) -> None:
    # Below th the rates are at rest at 4, which is past th by 1e-10 of it: closer than a
    # crossing is found to. Above it X turns back (hi) or falls without end (-1).
    th = "th 4*(1-1e-10)"
    for law in ("if(Xo<th,2-0.5*Xo,1-0.5*Xo)", "if(Xo<th,2-0.5*Xo,-1)"):
        x, r = _rest(net(["one 1", th], ["X() 0"], [f"r() {law}"], ["0 1 r"]), method)
        np.testing.assert_allclose(x, [4.0], rtol=2e-10)
        assert r.method_used == method


def test_the_derivatives_of_a_root_past_its_surface_by_less_than_its_tolerance(net) -> None:
    # As above: on the surface, as near as can be told. lo moves the root off it.
    model = net(
        ["lo 2", "hi 1", "kd 0.5", "th 4*(1-1e-10)"],
        ["X() 0"],
        ["r() if(Xo<th,lo,hi)"],
        ["0 1 r", "1 0 kd"],
    )
    with pytest.raises(bngsim.SensitivityRefusedForParametersError, match="takes it off"):
        _held(model).steady_state(method="newton", sensitivity_params=["lo"])


def test_a_step_of_a_staircase_that_is_not_beside_the_state(net) -> None:
    # X' = (T(floor(X)) - X)/100 with T = 3, 3.3, 2.5, 1.5 on the first four steps. The first
    # step's root is 3, on the edge between the third and the fourth, and X rests at 2.5. Z
    # brings the first Newton solve on while X is on the first step.
    model = net(
        ["kz 1"],
        ["X() 0", "Z() 100"],
        ["f() floor(Xo)", "r() 0.01*(3+0.3*f-1.1*f*(f-1)/2+0.9*f*(f-1)*(f-2)/6-Xo)"],
        ["0 1 r", "2 0 kz"],
    )
    x, _ = _rest(model, "newton")
    np.testing.assert_allclose(x, [2.5, 0.0], atol=1e-8)


@METHODS
def test_two_switches_settle_one_after_the_other(net, method) -> None:
    # X rests at 4 once above 3, and Y, fed at 5 where X > 3.5 and at 1 below, at 10
    # past the Y = 6 its own switch turns at: Y' = 5 + if(Y > 6, 1, 0) - 0.5 Y, at 12.
    model = net(
        ["kd 0.5"],
        ["X() 0", "Y() 0"],
        ["r() if(Xo<3,10,2)", "s() if(Xo>3.5,5,1)+if(Yo>6,1,0)"],
        ["0 1 r", "1 0 kd", "0 2 s", "2 0 kd"],
    )
    x, _ = _rest(model, method)
    np.testing.assert_allclose(x, [4.0, 12.0], rtol=1e-8)


@METHODS
def test_the_outputs_read_each_switch_at_the_rest(net, method) -> None:
    # No rate reads g, 7 above th = 3 as the state is, or past, which turns further on.
    more = ("g() if(Xo>th,7,9)", "past() if(Xo>4.5,1,0)")
    x, r = _rest(_step(net, more=more), method)
    assert r.expression_names == ["r", "g", "past"]
    assert list(r._expression_values) == [2.0, 7.0, 0.0]


@METHODS
@pytest.mark.parametrize("seen", ["time()/60", "if(time()<5,1,2)", "if(Xo<1,1,time())"])
def test_an_output_that_reads_the_time_has_no_value_at_rest(net, seen, method) -> None:
    model = net(
        ["k 1", "kd 0.5"], ["X() 0"], [f"seen() {seen}", "r() if(Xo<1,1,2)"], ["0 1 r", "1 0 kd"]
    )
    r = _held(model).steady_state(method=method)
    assert r.converged and r.concentrations[0] == pytest.approx(4.0, rel=1e-8)
    values = dict(zip(r.expression_names, r._expression_values, strict=True))
    assert np.isnan(values["seen"]) and values["r"] == 2.0


@METHODS
def test_a_day_that_only_an_output_reads_is_not_followed(net, method) -> None:
    # Two million crossings to the end of max_time, for a value that a steady state does
    # not have: the solve was refused, or planned each one.
    def model():
        return net(
            ["k 1", "kd 0.5"],
            ["X() 0"],
            ["r() if(Xo<1,1,2)", "light() if(sin(2*_pi*time())>0 && Xo<3,1,0)"],
            ["0 1 r", "1 0 kd"],
        )

    sim = _held(model())
    r = sim.steady_state(method=method)
    assert r.converged and r.concentrations[0] == pytest.approx(4.0, rel=1e-8)
    assert np.isnan(dict(zip(r.expression_names, r._expression_values, strict=True))["light"])
    # A run over the span a march was planned for has each of them.
    sim.steady_state(method=method, max_time=2.0)
    ran, fresh = (s.run(t_span=(0.0, 4.0), n_points=33) for s in (sim, _held(model())))
    np.testing.assert_array_equal(ran.expressions, fresh.expressions)
    lit = np.asarray(ran.expressions)[:, ran.expression_names.index("light")]
    np.testing.assert_array_equal(lit[1:4], 1.0)
    np.testing.assert_array_equal(lit[5:8], 0.0)


@METHODS
def test_an_output_of_a_counter_is_read_where_the_counter_is(net, method) -> None:
    # The counter goes on past 0.5 while X comes to rest, and is no part of what rests.
    model = net(
        ["k 1", "kd 0.5"],
        ["X() 0", "C() 0"],
        ["r() if(Xo<1,1,2)", "late() if(Co>0.5,7,9)"],
        ["0 1 r", "1 0 kd", "0 2 k"],
    )
    x, r = _rest(model, method, mask=[True, False])
    assert x[0] == pytest.approx(4.0, rel=1e-8) and x[1] > 0.5
    assert list(r._expression_values) == [2.0, 7.0]


def test_a_model_with_no_switch_is_solved_as_today(net) -> None:
    # The same solve, to the bit: the held engine has nothing to hold.
    def model():
        return net(["k 3", "kd 0.7", "K 2"], ["X() 0"], ["r() k/(K+Xo)"], ["0 1 r", "1 0 kd"])

    for method in ("integration", "newton"):
        held = _held(model()).steady_state(method=method, sensitivity_params=["k", "K"])
        live = bngsim.Simulator(model(), method="ode", switches="live").steady_state(
            method=method, sensitivity_params=["k", "K"]
        )
        np.testing.assert_array_equal(held.concentrations, live.concentrations)
        np.testing.assert_array_equal(held.sensitivity, live.sensitivity)
        assert (held.n_steps, held.n_rhs_evals) == (live.n_steps, live.n_rhs_evals)


# ── Newton's method and a state held on a surface ───────────────────────────


@HOW
def test_a_state_that_rests_on_a_slide(net, how) -> None:
    # Below 3 the rates are at rest at 20, above it at 1: the flows point into the
    # surface, and X stays on it. The rate is there what balances the decay, 1.5.
    x, r = _rest(_step(net, hi="0.5"), "integration", how)
    np.testing.assert_allclose(x, [3.0], rtol=1e-12)
    assert r._expression_values[0] == pytest.approx(1.5, rel=1e-9)
    assert r.n_steps < 200


@HOW
@pytest.mark.parametrize("x0", ["0", "9", "3"], ids=["below", "above", "on it"])
def test_newtons_method_refuses_a_slide_by_name(net, x0, how) -> None:
    # Each branch's root lies on the other's side, so no root is one.
    with pytest.raises(bngsim.SimulationError, match="settles on neither") as e:
        _held(_step(net, x0, hi="0.5"), **how).steady_state(method="newton")
    assert e.value.code == "solver.branches_not_settled"
    assert "in function 'r'" in str(e.value)


def test_the_derivatives_on_a_slide_are_refused_by_name(net) -> None:
    with pytest.raises(bngsim.SensitivityRefusedDuringRunError, match="on neither branch") as e:
        _held(_step(net, hi="0.5")).steady_state(sensitivity_params=["th"])
    assert "in function 'r'" in str(e.value)


def test_a_slide_whose_flow_is_slow_to_rest(net) -> None:
    # X stays on 3 while Y goes to 1 at 0.001: the flow along the surface is the residual,
    # and no Newton step tells how far off its rest is.
    def model(ky="1e-3"):
        return net(
            ["kd 0.5", f"ky {ky}"],
            ["X() 0", "Y() 0"],
            ["r() if(Xo<3,10,0.5)+0.01*Yo", "s() ky*(1-Yo)"],
            ["0 1 r", "1 0 kd", "0 2 s"],
        )

    x, r = _rest(model())
    np.testing.assert_allclose(x, [3.0, 1.0], rtol=1e-8)
    assert np.isnan(r.newton_distance)
    # Stopped by a looser residual, 1% short of it, the solve goes on along the surface.
    x, _ = _rest(model(ky="0.01"), tol=1e-4)
    np.testing.assert_allclose(x, [3.0, 1.0], rtol=1e-6)


@METHODS
@pytest.mark.parametrize("criterion", ["scaled", "residual"])
def test_a_slide_that_ends_on_the_way_to_rest(net, criterion, method) -> None:
    # X slides at 3 until 0.5 + 3 Y is over 1.5, and goes on to 7 as Y goes to 1. A point of
    # the surface with Y = 1, where the flow along it would be nothing, is no rest.
    model = net(
        ["kd 0.5", "ky 0.01"],
        ["X() 0", "Y() 0"],
        ["r() if(Xo<3,10,0.5+3*Yo)", "s() ky*(1-Yo)"],
        ["0 1 r", "1 0 kd", "0 2 s"],
    )
    x, _ = _rest(model, method, criterion=criterion)
    np.testing.assert_allclose(x, [7.0, 1.0], rtol=1e-6)


def test_a_state_that_passes_a_saddle_on_its_way_onto_a_slide(net) -> None:
    # U = V = 0 is a saddle, left at V' = V until V = 1, on which V stays: W' = V W grows
    # without end. The state passed is at rest by its residual, and what is returned is on
    # no slide. The engine's own model is left at the start.
    model = net(
        ["one 1"],
        ["U() 1", "V() 1e-22", "W() 1"],
        ["r() if(Vo<1,Vo,-1)", "w() Vo*Wo"],
        ["1 0 one", "0 2 r", "0 3 w"],
    )
    sim = _held(model)
    r = sim.steady_state(max_time=100.0, tol=1e-11)
    assert not r.converged
    np.testing.assert_array_equal(sim._held.model._core.get_state(), [1.0, 1e-22, 1.0])


# ── At rest on a surface ────────────────────────────────────────────────────


def _at_a_ratio(net):
    """X rests at a/b, where the rate of Y turns off: Y' = max(X - a/b, 0) - c Y."""
    return net(
        ["a 0.3", "b 0.7", "xb a/b", "c 0.2"],
        ["X() 0", "Y() 1"],
        ["p() if(Xo>xb,Xo-xb,0)"],
        ["0 1 a", "1 0 b", "0 2 p", "2 0 c"],
    )


@METHODS
@pytest.mark.parametrize("tol", [1e-8, 1e-10, 1e-12])
def test_a_state_at_rest_on_a_surface_is_at_rest(net, tol, method) -> None:
    # The last digit of X moves it to and fro over the surface, which no flow does:
    # both sides have it at rest there. The previous engine refuses the run at 1e-12.
    x, _ = _rest(_at_a_ratio(net), method, rtol=tol, atol=tol)
    np.testing.assert_allclose(x, [3.0 / 7.0, 0.0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("tol", [1e-8, 1e-10, 1e-12])
def test_thirty_states_at_rest_on_surfaces_of_their_own(net, tol) -> None:
    # Each X_i rests at a_i/b_i, where its switch turns, while S passes 0.5 and 0.8 on its
    # way to 3: Y rests at 2/0.2. A sign that rounding turns is no crossing, and a run of
    # them that is refused for having too many of them is refused for nothing.
    rng = np.random.default_rng(3)
    a, b = np.array([rng.uniform(0.1, 3, 2) for _ in range(30)]).T
    n = range(1, 31)

    def model():
        return net(
            ["c 0.2", "ks 0.01"]
            + [f"a{i} {float(a[i - 1])!r}" for i in n]
            + [f"b{i} {float(b[i - 1])!r}" for i in n]
            + [f"xb{i} a{i}/b{i}" for i in n],
            [f"X{i}() 0" for i in n] + ["Y() 1", "S() 0"],
            [f"p{i}() if(X{i}o>xb{i},X{i}o-xb{i},0)" for i in n]
            + ["q() if(So>0.5,3,1)*ks", "v() if(So>0.8,2,1)"],
            [f"0 {i} a{i}" for i in n]
            + [f"{i} 0 b{i}" for i in n]
            + [f"0 31 p{i}" for i in n]
            + ["31 0 c", "0 32 q", "32 0 ks", "0 31 v"],
        )

    rest = np.concatenate([a / b, [10.0, 3.0]])
    x, _ = _rest(model(), rtol=tol, atol=tol)
    np.testing.assert_allclose(x, rest, rtol=1e-7)
    r = _held(model()).run(t_span=(0.0, 2e4), n_points=3, rtol=tol, atol=tol)
    np.testing.assert_allclose(r.species[-1], rest, rtol=1e-7)


def test_newtons_method_at_rest_on_a_surface() -> None:
    path = str(DATA / "nnxor_parked_residual.net")
    x, r = _rest(bngsim.Model.from_net(path), "newton")
    ref = bngsim.Simulator(
        bngsim.Model.from_net(path), method="ode", switches="live"
    ).steady_state()
    np.testing.assert_allclose(x, ref.concentrations, atol=1e-7)
    assert r.method_used == "newton"


@METHODS
@pytest.mark.parametrize("x0", ["0", "5"])
def test_an_output_is_read_as_written_where_the_state_is(net, x0, method) -> None:
    # X rests on th, where w turns. Its value is the one of the side X is on, to the bit.
    model = net(["th 2"], [f"X() {x0}"], ["w() if(Xo>=th,2,1)", "r() (th-Xo)*w"], ["0 1 r"])
    x, r = _rest(model, method)
    assert x[0] == pytest.approx(2.0)
    assert r._expression_values[0] == (2.0 if x[0] >= 2.0 else 1.0)


@pytest.mark.parametrize("tol", [1e-8, 1e-10, 1e-12])
def test_a_run_at_rest_on_a_surface_goes_on(net, tol) -> None:
    r = _held(_at_a_ratio(net)).run(t_span=(0.0, 1e5), n_points=3, rtol=tol, atol=tol)
    np.testing.assert_allclose(r.species[-1], [3.0 / 7.0, 0.0], rtol=1e-9, atol=1e-9)
    assert r.solver_stats["n_steps"] < 2000


@pytest.mark.parametrize("t_end", [500.0, 1e5])
def test_a_signed_rate_split_in_two_rests_on_its_surface(t_end) -> None:
    # Each net rate r is written as if(r > 0, r, 0) forward and if(r < 0, -r, 0) back.
    # At rest r is what rounding leaves of 0, of either sign.
    model = bngsim.Model.from_net(str(DATA / "nnxor_parked_residual.net"))
    r = _held(model).run(t_span=(0.0, t_end), n_points=3)
    ref = bngsim.Simulator(
        bngsim.Model.from_net(str(DATA / "nnxor_parked_residual.net")),
        method="ode",
        switches="live",
    ).steady_state()
    if t_end > 1e4:
        np.testing.assert_allclose(r.species[-1], ref.concentrations, atol=1e-7)
    x, _ = _rest(bngsim.Model.from_net(str(DATA / "nnxor_parked_residual.net")))
    np.testing.assert_allclose(x, ref.concentrations, atol=1e-7)


@METHODS
def test_a_branch_whose_root_is_on_the_surface_gives_way_to_the_other(net, method) -> None:
    # Below 50 X' = 50 - X, whose root the condition X < 50 does not hold at. There X
    # moves on to 60, the root of the side its condition gives. A calcium channel's
    # ``if(V < 50, ...)`` is one.
    model = net(["a 50", "b 60", "k 1"], ["X() 0"], ["r() if(Xo<50,a,b)"], ["0 1 r", "1 0 k"])
    x, _ = _rest(model, method)
    np.testing.assert_allclose(x, [60.0], rtol=1e-9)


@METHODS
def test_a_branch_with_no_value_on_its_surface(net, method) -> None:
    # From N = 0 a run goes on where N > 0, and the rate there, N^2/N, is 0/0 at 0.
    model = net(
        ["k 1"],
        ["N() 0", "X() 0"],
        ["r() if(No>0,No^2/No,0)"],
        ["0 1 k", "1 0 k", "0 2 r", "2 0 k"],
    )
    x, r = _rest(model, method)
    np.testing.assert_allclose(x, [1.0, 1.0], rtol=1e-8)
    assert r.method_used == method


@METHODS
def test_a_parameter_that_takes_the_state_off_a_surface(net, method) -> None:
    # X' = p - w (X - th), w = 2 above th and 1 below. At p = 0 X rests on th, and p
    # moves it off: by p/2 up and by p down, so dX/dp has no value. dX/dth = 1 has:
    # th takes the surface with it.
    def model():
        return net(
            ["th 2", "p 0"],
            ["X() 5"],
            ["r() p-(Xo-th)*if(Xo>th,2,1)"],
            ["0 1 r"],
        )

    x, r = _rest(model(), method, sensitivity_params=["th"])
    np.testing.assert_allclose(x, [2.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[1.0]], rtol=1e-9)
    with pytest.raises(bngsim.SensitivityRefusedForParametersError, match="takes it off") as e:
        _held(model()).steady_state(method=method, sensitivity_params=["th", "p"])
    assert "change of p " in str(e.value)


@METHODS
def test_a_side_that_another_function_reads(net, method) -> None:
    # The same law, where the weight is chosen by the value of a function that switches.
    def model():
        return net(
            ["th 2", "p 0"],
            ["X() 5"],
            ["s() if(Xo>th,1,0)", "r() p-(Xo-th)*if(s>0.5,2,1)"],
            ["0 1 r"],
        )

    x, r = _rest(model(), method, sensitivity_params=["th"])
    np.testing.assert_allclose(x, [2.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[1.0]], rtol=1e-9)
    with pytest.raises(bngsim.SensitivityRefusedForParametersError, match="takes it off"):
        _held(model()).steady_state(method=method, sensitivity_params=["p"])


@pytest.mark.parametrize("p, column", [("lo", None), ("th", None), ("c", [0, 2]), ("hi", [0, 0])])
def test_the_derivatives_of_a_root_on_a_surface_its_rate_jumps_at(net, p, column) -> None:
    # The root of X' = 2 - X/2 below th = 4 is 4, on the surface past which the rate is 1.
    # lo moves the root and th the surface: X goes on to the slide on one side, and stays
    # the root on the other. Neither hi nor Y's supply c moves either.
    model = net(
        ["lo 2", "hi 1", "kd 0.5", "th 4", "c 3"],
        ["X() 0", "Y() 0"],
        ["r() if(Xo<=th,lo,hi)", "s() c+0*Yo"],
        ["0 1 r", "1 0 kd", "0 2 s", "2 0 kd"],
    )
    if column is None:
        with pytest.raises(bngsim.SensitivityRefusedForParametersError, match="takes it off"):
            _held(model).steady_state(method="newton", sensitivity_params=[p])
        return
    x, r = _rest(model, "newton", sensitivity_params=[p])
    np.testing.assert_allclose(x, [4.0, 6.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity[:, 0], column, atol=1e-9)


def test_the_derivatives_past_a_switch_the_solve_did_not_reach(net) -> None:
    # X' = s (4 - X) up to 3, and s (10 - X) past it, from X = 0. At s = 1e-9 the start
    # meets a residual of 1e-8. The derivatives are read a Newton step on, at 4, where the
    # switch has turned; there the state is on its way to 10.
    def model():
        return net(
            ["s 1e-9", "lo 4", "hi 10"], ["X() 0"], ["r() s*(if(Xo<3,lo,hi)-Xo)"], ["0 1 r"]
        )

    how = {"criterion": "residual", "tol": 1e-8}
    x, _ = _rest(model(), **how)
    assert x[0] < 1e-3
    with pytest.raises(bngsim.SensitivityRefusedDuringRunError, match="other side of a switch"):
        _held(model()).steady_state(sensitivity_params=["lo"], **how)
    x, r = _rest(model(), "newton", sensitivity_params=["lo"], **how)
    np.testing.assert_allclose(x, [10.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[0.0]], atol=1e-9)


@METHODS
def test_an_output_that_turns_where_a_rate_reads_it_smoothly(net, method) -> None:
    # w turns at X = 6, where X rests, and Y's rate w (X - 6)^2 is smooth there: Y has a
    # derivative, 0, and w has none.
    model = net(
        ["a 3", "b 0.5", "xb 6", "c 0.2"],
        ["X() 0", "Y() 1"],
        ["w() if(Xo>=xb,1,0)", "p() w*(Xo-xb)^2"],
        ["0 1 a", "1 0 b", "0 2 p", "2 0 c"],
    )
    x, r = _rest(model, method, sensitivity_params=["a"], tol=1e-13)
    np.testing.assert_allclose(x, [6.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[2.0], [0.0]], atol=1e-6)
    d = dict(zip(r.expression_names, np.asarray(r.sensitivities_expressions)[:, 0], strict=True))
    assert np.isnan(d["w"])
    assert d["p"] == pytest.approx(0.0, abs=1e-6)


@METHODS
def test_an_output_with_no_derivative_on_a_surface(net, method) -> None:
    # X = a/b, on the surface g turns at, and nothing else reads g's switch: a moves X
    # off it, up on one side of g and down on the other.
    model = net(
        ["a 3", "b 0.5", "th 6"],
        ["X() 0"],
        ["g() if(Xo>=th,Xo,1)", "h() 2*Xo"],
        ["0 1 a", "1 0 b"],
    )
    x, r = _rest(model, method, sensitivity_params=["a"], tol=1e-14)
    np.testing.assert_allclose(x, [6.0], rtol=1e-12)
    np.testing.assert_allclose(r.sensitivity, [[2.0]], rtol=1e-9)
    d = dict(zip(r.expression_names, np.asarray(r.sensitivities_expressions)[:, 0], strict=True))
    assert np.isnan(d["g"])
    assert d["h"] == pytest.approx(4.0)


# ── A clock on its way to a threshold ───────────────────────────────────────


@pytest.mark.parametrize("floor, rest", [("0", 0.0), ("0.1", 0.22599)], ids=["off", "low"])
def test_a_narrow_pulse_of_a_clock_is_not_stepped_over(net, floor, rest) -> None:
    # A pulse at C = 1000 that takes a state which would rest at `rest` up for good.
    # The previous engine steps over it, and gives `rest` for the steady state.
    model = net(
        [f"b {floor}", "kd 0.5", "k 1"],
        ["X() 0", "C() 0"],
        ["r() b+100*exp(-((Co-1000)/1)^2)+5*Xo^4/(1+Xo^4)"],
        ["0 1 r", "1 0 kd", "0 2 k"],
    )
    x, _ = _rest(model, mask=[True, False], max_time=1e5)
    x_high = _held(model).run(t_span=(0.0, 2000.0), n_points=2, rtol=1e-10).species[-1, 0]
    assert x_high > 9.0 > rest
    assert x[0] == pytest.approx(x_high, rel=1e-6)


def _gate(net, tc, kc="1"):
    """X' = if(C < tc, 0, k) - kd X with C' = kc."""
    return net(
        [f"tc {tc}", "k 2", "kd 0.5", f"kc {kc}"],
        ["X() 0", "C() 0"],
        ["r() if(Co<tc,0,k)"],
        ["0 1 r", "1 0 kd", "0 2 kc"],
    )


@METHODS
@pytest.mark.parametrize("tc", ["7", "1e5"])
def test_a_state_at_rest_before_a_clock_turns_its_switch(net, tc, method) -> None:
    # X = 0 is at rest until C reaches tc, and rests at k/kd = 4 after.
    names = ["tc", "k", "kd"]
    x, r = _rest(_gate(net, tc), method, mask=[True, False], sensitivity_params=names)
    assert x[0] == pytest.approx(4.0, rel=1e-9)
    np.testing.assert_allclose(r.sensitivity[0], [0.0, 2.0, -8.0], atol=1e-8)


@METHODS
def test_a_clock_slower_than_the_tolerance_is_waited_for(net, method) -> None:
    # C moves at 1e-10, under the residual a steady state may have, and turns the
    # switch at t = 1e5. The previous engine returns X = 0 after one step.
    model = _gate(net, "1e-5", "1e-10")
    x, _ = _rest(model, method, criterion="residual")
    assert x[0] == pytest.approx(4.0, rel=1e-6)
    live = bngsim.Simulator(_gate(net, "1e-5", "1e-10"), method="ode", switches="live")
    assert live.steady_state(method=method, criterion="residual").concentrations[0] == 0.0


# What X' = r - X/2 comes to rest at past everything the clock turns, from X0. The clock's
# thresholds are at the times given in units of `u`.
CLOCKED = {
    # On its way up it is at rest at 4, over the threshold 1, which is 5 past the clock's.
    "the threshold a state switch has": ("if(Xo>if(Co<7*u,1,5),2,1)", 3, 2.0),
    "a threshold that moves a threshold": ("if(Xo>if(Xo>if(Co<7*u,1,5),1.5,9),1.5,0.5)", 3, 1.0),
    "a window that opens and shuts": ("if(Co>2*u,if(Co<4*u,5,1),1)", 0, 2.0),
    "the end of a slide": ("if(Xo<3,10,0.5)+if(Co<7*u,0,5)", 0, 11.0),
    "a rest the solve starts at": ("if(Co<7*u,1,2)", 2, 4.0),
}


@METHODS
@pytest.mark.parametrize("what", CLOCKED)
@pytest.mark.parametrize("kc, u", [("1", "1"), ("1", "10"), ("1e-10", "1e-6"), ("1e-12", "1e-8")])
def test_what_a_clock_has_yet_to_turn(net, what, kc, u, method) -> None:
    # The clock runs at 1 and is left out of the test for rest, or at less than a steady
    # state's residual, where only the switches ahead of it say that X is not at rest.
    law, x0, rest = CLOCKED[what]
    model = net(
        ["kd 0.5", f"kc {kc}", f"u {u}"],
        [f"X() {x0}", "C() 0"],
        [f"r() {law}"],
        ["0 1 r", "1 0 kd", "0 2 kc"],
    )
    how = {"mask": [True, False]} if kc == "1" else {"criterion": "residual"}
    x, _ = _rest(model, method, **how)
    np.testing.assert_allclose(x[0], rest, rtol=1e-6)


@METHODS
def test_a_state_that_gathers_while_a_clock_goes_round(net, method) -> None:
    # Y gathers 1e-4 in the first half of each turn of the clock, 1e5 long, for ever.
    model = net(
        ["k 1e-10"],
        ["Y() 0", "C() 0"],
        ["w() if(Co/1e-5-floor(Co/1e-5)<0.5,1,0)*1e-4"],
        ["0 1 w", "0 2 k"],
    )
    r = _held(model).steady_state(method=method, criterion="residual", max_time=1e6)
    assert not r.converged
    assert r.concentrations[0] == pytest.approx(50.0, rel=1e-6)


@METHODS
def test_a_clock_that_turns_a_switch_after_another_state_ran_out(net, method) -> None:
    # Z runs out at t = 1, and X is then at rest at 2 until the clock moves it to 2.04.
    model = net(
        ["kd 0.5", "k 1e-10"],
        ["X() 2", "Z() 1", "C() 0"],
        ["r() 1+if(Co<1e-5,0,0.02)", "z() if(Zo>0,-1,0)"],
        ["0 1 r", "1 0 kd", "0 2 z", "0 3 k"],
    )
    x, _ = _rest(model, method, criterion="residual")
    np.testing.assert_allclose(x[:2], [2.04, 0.0], rtol=1e-8, atol=1e-12)


def test_a_clock_past_the_end_of_one_march_of_the_ladder(net) -> None:
    # X = exp(-t) is under Newton's tolerance only two marches of max_time on, and Y is
    # turned on at 11, in the third.
    model = net(
        ["k 1", "kc 1", "k20 20"],
        ["X() 1", "Y() 0", "C() 0"],
        ["r() if(Co<11,0,20)"],
        ["1 0 k", "0 2 r", "2 0 k20", "0 3 kc"],
    )
    x, _ = _rest(model, "newton", mask=[True, True, False], max_time=5.0)
    np.testing.assert_allclose(x[:2], [0.0, 1.0], atol=1e-8)


def test_a_clock_that_sets_a_spring_ringing_again_and_again(net) -> None:
    # Six times, 3000 apart, the clock moves the middle of X's swing on by 0.5, and the swing
    # dies down at 0.01: a residual that goes back over its least is no stall there.
    model = net(
        ["k 1", "g 0.02"],
        ["X() 1", "V() 1", "C() 0"],
        ["m() 1+0.5*floor(min(Co,18000)/3000)", "a() -(Xo-m)-g*(Vo-1)", "v() Vo-1"],
        ["0 2 a", "0 1 v", "0 3 k"],
    )
    x, _ = _rest(model, mask=[True, True, False])
    np.testing.assert_allclose(x[:2], [4.0, 1.0], rtol=1e-7)


@METHODS
def test_a_switch_a_clock_turns_past_max_time_is_not_waited_for(net, method) -> None:
    x, _ = _rest(_gate(net, "1", "1e-10"), method, criterion="residual")
    assert x[0] == 0.0


@pytest.mark.parametrize("max_time, settles", [(4e5, True), (1e6, False)])
def test_more_sets_of_branches_ahead_than_a_rest_is_asked_on(net, max_time, settles) -> None:
    # floor(1e7 C) takes a new value each 1000 of time, and moves no rate (k0 = 0): X =
    # 4 is at rest on every one. It is asked on 1000 at most (kMostAhead): a run is
    # planned to twice max_time, 800 of them here, and 2000 are past it.
    model = net(
        ["k0 0", "k 2", "kd 0.5", "kc 1e-10"],
        ["X() 0", "C() 0"],
        ["r() k+k0*floor(Co*1e7)"],
        ["0 1 r", "1 0 kd", "0 2 kc"],
    )
    r = _held(model).steady_state(criterion="residual", max_time=max_time)
    assert r.converged is settles
    assert r.concentrations[0] == pytest.approx(4.0, rel=1e-8)


@METHODS
@pytest.mark.parametrize("s0, rest", [("0.5", 2.0), ("1.5", 10.0)], ids=["short of it", "past it"])
def test_an_accumulator_only_a_switch_reads(net, s0, rest, method) -> None:
    # M gathers 100 S0 in the end and turns X's rate up past 100. It is left out of the
    # test for rest, and X, at rest at 2 all the way there, is only once M is.
    model = net(
        ["ks 0.01", "k 1", "kd 0.5"],
        ["X() 0", f"S() {s0}", "M() 0"],
        ["r() if(Mo>100,5,1)"],
        ["0 1 r", "1 0 kd", "2 0 ks", "2 2,3 k"],
    )
    x, _ = _rest(model, method, mask=[True, True, False])
    assert x[0] == pytest.approx(rest, rel=1e-6)


def test_a_clock_that_goes_on_turning_a_switch_is_refused_by_name(net) -> None:
    # A plan of a million crossings took ten seconds before the first step.
    model = net(
        ["k 1", "kd 0.5"],
        ["X() 0", "C() 0"],
        ["r() if(sin(3*Co)>0,1,2)"],
        ["0 1 r", "1 0 kd", "0 2 k"],
    )
    sim = _held(model)
    began = time.process_time()
    with pytest.raises(bngsim.NotSupportedError, match="smaller max_time") as e:
        sim.steady_state(mask=[True, False])
    assert time.process_time() - began < 5.0
    assert e.value.code == "held.not_supported"
    assert not sim.steady_state(mask=[True, False], max_time=1e3).converged


# ── A solve and what is around it ───────────────────────────────────────────


@METHODS
def test_a_state_that_never_rests_comes_back_unconverged(net, method) -> None:
    # X'' = -2 sgn(X - 3) goes to and fro over 3 for ever.
    model = net(["k 1"], ["X() 1", "V() 5"], ["r() if(Xo>3,-2,2)", "v() Vo-4"], ["0 2 r", "0 1 v"])
    began = time.process_time()
    r = _held(model).steady_state(method=method)
    assert not r.converged
    assert r.n_steps < 100_000
    assert time.process_time() - began < 30.0


@METHODS
def test_a_start_whose_rate_has_no_value_is_refused_by_name(net, method) -> None:
    # The previous engine returns NaN, unconverged.
    with pytest.raises(bngsim.SimulationError) as e:
        _held(_step(net, f="if(Xo<th,sqrt(Xo-1),hi)")).steady_state(method=method)
    assert e.value.code == "solver.branch_not_finite"
    assert "the run starts on (switch 0, compare in function 'r', = 1)" in str(e.value)


def test_a_solve_leaves_a_run_its_own_budget_of_stops(net) -> None:
    model = net(["k 1"], ["X() 0", "C() 0"], ["r() if(sin(9*Co)>0,1,2)"], ["0 1 r", "0 2 k"])
    sim = _held(model)
    with pytest.raises(bngsim.NotSupportedError, match="smaller max_time"):
        sim.steady_state(mask=[True, False])
    with pytest.raises(bngsim.NotSupportedError, match="Run a shorter span"):
        sim.run(t_span=(0.0, 1e7), n_points=2)


@METHODS
def test_a_state_that_blows_up_past_a_switch_comes_back_unconverged(net, method) -> None:
    model = net(["k 1"], ["X() 0"], ["r() if(Xo<1,k,exp(Xo^3))"], ["0 1 r"])
    for criterion in ("scaled", "residual"):
        r = _held(model).steady_state(method=method, criterion=criterion)
        assert not r.converged
        assert r.concentrations[0] > 3.0


@METHODS
def test_crossings_that_pile_up_are_refused_by_name(net, method) -> None:
    # P and Q spiral into the point where two surfaces meet, each turn 0.9 of the last, and
    # Z keeps the residual falling meanwhile. A run is refused there (contract D6).
    q = 0.9
    a = (1 + q * q) / (1 - q * q)
    model = net(
        ["one 1", "kz 0.05"],
        ["P() 10.5", "Q() 11", "Z() 1e8"],
        ["v() Qo-10", f"a() if(Po>10,-{a!r},{a!r})+if(Qo>10,-1,1)"],
        ["0 1 v", "0 2 a", "3 0 kz"],
    )
    with pytest.raises(bngsim.SimulationError) as e:
        _held(model).steady_state(method=method)
    assert e.value.code == "solver.chattering"


@METHODS
def test_an_output_that_turns_on_the_way_costs_nothing(net, method) -> None:
    # The switch no rate reads is not integrated through, and the one that no state comes
    # to leaves the steps those of the previous engine.
    def model(w):
        return net(
            ["k 3", "kd 0.5", "kz 1"],
            ["X() 0", "Z() 1000"],
            ["r() if(Xo<100,k,1)", f"w() {w}"],
            ["0 1 r", "1 0 kd", "2 0 kz"],
        )

    plain = _held(model("Xo")).steady_state(method=method)
    turns = _held(model("if(Xo>5.9,Xo,1)")).steady_state(method=method)
    live = bngsim.Simulator(model("Xo"), method="ode", switches="live").steady_state(method=method)
    np.testing.assert_allclose(turns.concentrations, [6.0, 0.0], atol=1e-8)
    assert turns._expression_values[1] == pytest.approx(6.0)
    assert plain.n_steps == live.n_steps
    assert turns.n_rhs_evals == pytest.approx(plain.n_rhs_evals, rel=0.1)


def test_a_solve_leaves_the_state_and_the_runs_after_it_alone(net) -> None:
    fresh = _held(_step(net)).run(t_span=(0.0, 5.0), n_points=11)
    model = _step(net)
    sim = _held(model)
    before = np.asarray(model._core.get_state()).copy()
    for method in ("integration", "newton"):
        sim.steady_state(method=method, sensitivity_params=["hi"])
        np.testing.assert_array_equal(model._core.get_state(), before)
    after = sim.run(t_span=(0.0, 5.0), n_points=11)
    np.testing.assert_array_equal(after.species, fresh.species)
    # And from where the run ended, the solve is that of the state there.
    x = np.asarray(model._core.get_state()).copy()
    np.testing.assert_allclose(sim.steady_state().concentrations, [4.0], rtol=1e-9)
    np.testing.assert_array_equal(model._core.get_state(), x)


def test_a_solve_reads_the_parameters_as_they_are_set(net) -> None:
    model = _step(net)
    sim = _held(model)
    assert sim.steady_state().concentrations[0] == pytest.approx(4.0)
    model.set_param("hi", 5.0)
    assert sim.steady_state().concentrations[0] == pytest.approx(10.0)
    model.set_param("hi", 0.5)
    assert sim.steady_state().concentrations[0] == pytest.approx(3.0)
    model.set_param("th", 30.0)
    assert sim.steady_state().concentrations[0] == pytest.approx(20.0)


def _closed_pair(net):
    """A <-> B keeps A + B = 3, so A = 3 kr/(kf + kr) = 1."""
    return net(["kf 2", "kr 1", "A0 3"], ["A() A0", "B() 0"], [], ["1 2 kf", "2 1 kr"])


@pytest.mark.parametrize("ran", [False, True])
def test_the_derivatives_of_a_closed_pair(net, ran) -> None:
    # dA/dkr = 2/3 at the total the start sets, and a run before moves none of it.
    sim = _held(_closed_pair(net))
    if ran:
        sim.run(t_span=(0.0, 0.7), n_points=3)
    r = sim.steady_state(sensitivity_params=["kr"], tol=1e-12)
    np.testing.assert_allclose(r.concentrations, [1.0, 2.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity[:, 0], [2.0 / 3.0, -2.0 / 3.0], rtol=1e-8)


def test_a_seed_the_caller_declares_moves_the_total(net) -> None:
    # A(0) moves at 2 with kr too: 2 more of the total, of which A has a third. A state a
    # run has moved on is refused, as on the previous engine.
    model = _closed_pair(net)
    model.declare_ic_sensitivity({"A()": {"kr": 2.0}})
    sim = _held(model)
    r = sim.steady_state(sensitivity_params=["kr"], tol=1e-12)
    np.testing.assert_allclose(r.sensitivity[:, 0], [4.0 / 3.0, 2.0 / 3.0], rtol=1e-8)
    sim.run(t_span=(0.0, 0.7), n_points=3)
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="carried-over species state"):
        sim.steady_state(sensitivity_params=["kr"], tol=1e-12)


@METHODS
def test_a_table_on_the_state_is_read_a_piece_at_a_time(net, method) -> None:
    # X' = T(X) - X, T linear through (0, 4), (1, 4), (2, 1), (9, 1): at rest on the
    # falling piece, where T = 7 - 3 X, at X = 7/4. dT there is -3, so dX/ds = T/4 for
    # the factor s on it.
    model = net(
        ["s 1", "k 1"],
        ["X() 0"],
        ["t() tfun([0,1,2,9],[4,4,1,1],Xo)", "r() s*t"],
        ["0 1 r", "1 0 k"],
    )
    x, r = _rest(model, method, sensitivity_params=["s"])
    np.testing.assert_allclose(x, [1.75], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[1.75 / 4.0]], rtol=1e-8)


@METHODS
def test_an_antimony_model_with_a_rule_reads_the_same(method) -> None:
    text = """
    species X; X = 0; th = 3; kd = 0.5
    r := piecewise(10, X < th, 2)
    J0: -> X; r
    J1: X -> ; kd*X
    """
    r = _held(bngsim.Model.from_antimony_string(text)).steady_state(
        method=method, sensitivity_params=["th", "kd"]
    )
    assert r.converged
    np.testing.assert_allclose(r.concentrations, [4.0], rtol=1e-9)
    np.testing.assert_allclose(r.sensitivity, [[0.0, -8.0]], atol=1e-8)
