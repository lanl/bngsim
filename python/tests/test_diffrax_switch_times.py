"""``run_diffrax`` at a switch on the clock (issue #865).

A rate law such as ``if(time() > 1.37, 5, 0.1)`` jumps at t = 1.37, and
diffrax's step-size controller stepped across it. At ``rtol=1e-6`` its error
around the switch was several times CVODE's, and at ``rtol=1e-8`` and tighter it
spent its whole step budget there and failed. The run is now split at the
switch times the model's crossing schedule places, and each piece holds its side of
every switch (issue #2058). A switch on the model's state has no such times, and is
refused, as events are. The run also stops at the centre of each smooth pulse of the
clock, which it stepped over (issue #1795).

``A' = -f*A`` from ``A(0) = 100``. Its closed form is
``A = 100 exp(-0.1 t)`` up to ``t* = 1.37``, and ``A(t*) exp(-5 (t - t*))``
after. Other shapes are checked against ``Simulator(method="ode")`` at
``rtol=1e-12``. The error allowed, 1e-4 at ``rtol=1e-8``, is about twice
diffrax's own on the model with no switch (``f() = 0.1``, 4.3e-5). Stepped
across, the counter clock's switch gave 1.6e-4.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import numpy as np
import pytest

pytest.importorskip("diffrax")

from bngsim._diffrax_solver import _pieces, run_diffrax  # noqa: E402

# The issue's model, with a parameter for the switch time.
_NET = """begin parameters
    1 k 1.0
    2 tsw 1.37
end parameters
begin species
    1 A() 100
end species
begin functions
    1 f() {f}
end functions
begin reactions
    1 1 0 f
end reactions
begin groups
    1 Aobs 1
end groups
"""

# The same with a counter, C' = 1 from C(0) = 0, so Cobs is the clock.
_NET_COUNTER = (
    _NET.replace("    1 A() 100\n", "    1 A() 100\n    2 C() 0\n")
    .replace("    1 1 0 f\n", "    1 1 0 f\n    2 0 2 k\n")
    .replace("    1 Aobs 1\n", "    1 Aobs 1\n    2 Cobs 2\n")
)

TS = np.linspace(0.0, 3.0, 31)


def _model(tmp_path: Path, f: str) -> bngsim.Model:
    path = tmp_path / "m.net"
    path.write_text((_NET_COUNTER if "Cobs" in f else _NET).format(f=f))
    return bngsim.Model.from_net(str(path))


def _diffrax(model, rtol=1e-8, **kw):
    r = run_diffrax(model, t_start=0.0, t_end=3.0, n_points=31, rtol=rtol, atol=rtol / 100, **kw)
    np.testing.assert_array_equal(r["time"], TS)
    return r["species"][:, 0], r["n_steps"]


def _ode(model) -> np.ndarray:
    r = bngsim.Simulator(model, method="ode").run(
        t_span=(0.0, 3.0), n_points=31, rtol=1e-12, atol=1e-14
    )
    return np.asarray(r.species)[:, 0]


def _closed_form(t, t_switch=1.37):
    return np.where(
        t <= t_switch,
        100.0 * np.exp(-0.1 * t),
        100.0 * np.exp(-0.1 * t_switch) * np.exp(-5.0 * (t - t_switch)),
    )


@pytest.mark.parametrize("rtol, allowed", [(1e-6, 2.5e-3), (1e-8, 1e-4), (1e-10, 1e-5)])
def test_the_issues_switch(tmp_path, rtol, allowed) -> None:
    # Before: 3.4e-3 in 114 steps at rtol=1e-6 (CVODE 7.5e-4), and "The
    # maximum number of solver steps was reached" at 1e-8 and 1e-10.
    a, n_steps = _diffrax(_model(tmp_path, "if(time()>1.37,5,0.1)"), rtol)
    assert np.abs(a - _closed_form(TS)).max() < allowed
    assert n_steps < 1000


SHAPES = {
    ">=": "if(time()>=1.37,5,0.1)",
    "two switches": "if(time()>1,5,0.1)+if(time()>2,-4,0)",
    "on an output time": "if(time()>1.5,5,0.1)",
    "exp": "if(exp(time())>20,5,0.1)",
    "square": "if(time()^2>2,5,0.1)",
    "periodic": "if(sin(3*time())>0,5,0.1)",
    "counter clock": "if(Cobs>1.37,5,0.1)",
    "no switch, moves with time": "0.1+0.1*sin(time())",
    "no switch": "0.1",
}


@pytest.mark.parametrize("f", list(SHAPES.values()), ids=list(SHAPES))
def test_each_shape_of_switch_matches_the_ode_path(tmp_path, f) -> None:
    # (exp, periodic and the no-switch shapes main gets within 1e-4 too: they
    # guard that the split places them right, the others that it is needed.)
    a, _ = _diffrax(_model(tmp_path, f))
    assert np.abs(a - _ode(_model(tmp_path, f))).max() < 1e-4


def test_a_switch_time_moved_by_param_dict(tmp_path) -> None:
    # The switch times are the run's, on the clone param_dict is applied to, and
    # the caller's model keeps its own. (At rtol=1e-10 main ran out of steps.)
    model = _model(tmp_path, "if(time()>tsw,5,0.1)")
    a, _ = _diffrax(model, rtol=1e-10, param_dict={"tsw": 2.0})
    assert np.abs(a - _closed_form(TS, t_switch=2.0)).max() < 1e-5
    assert model._core.get_param("tsw") == 1.37


def test_a_switch_on_the_state_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="switches on the model's state"):
        _diffrax(_model(tmp_path, "if(Aobs<50,5,0.1)"))


def test_a_bend_on_the_state_is_refused(tmp_path) -> None:
    # Rooted in a CVODE run since issue #1068: a pulse made of bends is
    # stepped over where nothing roots it, and diffrax roots nothing.
    with pytest.raises(ValueError, match="switches on the model's state"):
        _diffrax(_model(tmp_path, "0.1+max(0,Aobs-50)"))


def test_a_condition_past_the_budget_of_stops_is_refused(tmp_path) -> None:
    # More crossings than a run may stop at have none placed; integrated across
    # they are the issue again.
    from bngsim._switch_sensitivity import _RUN_STOP_BUDGET

    omega = np.pi * (_RUN_STOP_BUDGET + 50) / 3.0
    with pytest.raises(ValueError, match="cannot stop at every switch"):
        _diffrax(_model(tmp_path, f"if(sin({omega:.6f}*time())>0,5,0.1)"))


@pytest.mark.parametrize(
    "f", ["if(time()>1.37,5,0.1)", "if(Cobs>1.37,5,0.1)"], ids=["time", "counter"]
)
def test_a_run_before_this_one_does_not_move_its_switches(tmp_path, f) -> None:
    # run_diffrax starts from the initial state, and a counter clock's crossing
    # was placed from the counter's present value: after an ODE run on the same
    # model it found none and stepped across the switch. (A switch on time()
    # reads no state, and is the control.)
    model = _model(tmp_path, f)
    bngsim.Simulator(model, method="ode").run(t_span=(0.0, 3.0), n_points=4)
    a, _ = _diffrax(model)
    np.testing.assert_array_equal(a, _diffrax(_model(tmp_path, f))[0])


def test_a_run_backward_with_no_switch(tmp_path) -> None:
    # A(3) = 100 run back to t = 0: A = 100 exp(-0.1 (t - 3)).
    r = run_diffrax(
        _model(tmp_path, "0.1"), t_start=3.0, t_end=0.0, n_points=7, rtol=1e-10, atol=1e-12
    )
    # A draft of the split returned np.empty's contents at every point but t_end.
    np.testing.assert_allclose(
        r["species"][:, 0], 100.0 * np.exp(-0.1 * (r["time"] - 3.0)), rtol=1e-6
    )


def test_a_run_backward_over_a_switch_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="backward"):
        run_diffrax(_model(tmp_path, "if(time()>1.37,5,0.1)"), t_start=3.0, t_end=0.0)


def test_a_reporting_function_past_the_budget_is_not_refused(tmp_path) -> None:
    # A condition no rate law reads is no reason to refuse the run, as on the
    # ODE path; the species are those of the model without it.
    from bngsim._switch_sensitivity import _RUN_STOP_BUDGET

    omega = np.pi * (_RUN_STOP_BUDGET + 50) / 3.0
    path = tmp_path / "m.net"
    path.write_text(
        _NET.format(f="0.1").replace(
            "    1 f() 0.1\n", f"    1 f() 0.1\n    2 g() if(sin({omega:.6f}*time())>0,1,0)\n"
        )
    )
    a, _ = _diffrax(bngsim.Model.from_net(str(path)))
    np.testing.assert_array_equal(a, _diffrax(_model(tmp_path, "0.1"))[0])


def test_a_rate_law_that_moves_with_time_and_no_switch(tmp_path) -> None:
    # Reading the time clamped to the piece froze this rate in the run's last
    # step, where Kvaerno5 reads a stage past the step's end: off by 3.8e-10 of
    # A(3) at rtol=1e-10, where main is off by 5e-12 of it. A = 100 exp(-F)
    # with F = 0.1 t + 0.01 (1 - cos(10 t)).
    a, _ = _diffrax(_model(tmp_path, "0.1+0.1*sin(10*time())"), rtol=1e-10)
    exact = 100.0 * np.exp(-(0.1 * TS + 0.01 * (1.0 - np.cos(10.0 * TS))))
    assert abs(a[-1] - exact[-1]) < 1e-10 * exact[-1]


def test_a_switch_on_a_rate_law_that_moves_with_time(tmp_path) -> None:
    # f = r (1 + 0.5 sin(10 t)), r = 0.1 up to 1.37 and 5 after, against the
    # closed form: the pieces keep the rate's time dependence to their ends.
    # (Main gets this within 1e-6 as well, in 2731 steps: a guard.)
    a, _ = _diffrax(_model(tmp_path, "if(time()>1.37,5,0.1)*(1+0.5*sin(10*time()))"), rtol=1e-10)

    def g(t):
        return t - 0.05 * np.cos(10.0 * t)

    s = 1.37
    f_int = np.where(s >= TS, 0.1 * (g(TS) - g(0.0)), 0.1 * (g(s) - g(0.0)) + 5.0 * (g(TS) - g(s)))
    assert np.abs(a - 100.0 * np.exp(-f_int)).max() < 1e-6


NARROW = {
    "1e-6 after the start": "if(time()>1e-06,5,0.1)",
    "1e-12 before the end": "if(time()>2.999999999999,5,0.1)",
    "a pulse 2e-8 wide": "if(time()>1.37,5,0.1)+if(time()>1.37000002,-4.9,0)",
}


@pytest.mark.parametrize("f", list(NARROW.values()), ids=list(NARROW))
def test_a_narrow_piece(tmp_path, f) -> None:
    # An implicit solver's Newton iteration reads roundoff on so short a piece as
    # divergence, and turned its steps down until they ran out; main and the
    # ODE path complete. A stretch this short that Kvaerno5 gives up on goes to
    # Tsit5, which has no Newton iteration.
    a, n_steps = _diffrax(_model(tmp_path, f))
    assert np.abs(a - _ode(_model(tmp_path, f))).max() < 1e-4
    assert n_steps < 2000


NARROWER_THAN_THE_LEAST_STEP = {
    "1e-12 at the start of [0, 1000]": ("if(time()>1e-12,0.001,0.1)", 1000.0),
    "a pulse 1e-12 wide on [0, 1000]": (
        "if(time()>1.37,0.003,0.001)+if(time()>1.370000000001,-0.002,0)",
        1000.0,
    ),
    "1e-300 at the start of [0, 3]": ("if(time()>1e-300,5,0.1)", 3.0),
}


@pytest.mark.parametrize(
    "f, t_end", list(NARROWER_THAN_THE_LEAST_STEP.values()), ids=list(NARROWER_THAN_THE_LEAST_STEP)
)
def test_a_piece_narrower_than_the_least_step(tmp_path, f, t_end) -> None:
    # Such a piece is one step, accepted, but diffrax checks the least step on
    # the step it proposes next, and flagged the solve as failed. Every solver
    # failed it the same way, and the run was refused; main completes them.
    # diffrax's own error on [0, 1000] with no switch is 3.5e-5.
    r = run_diffrax(
        _model(tmp_path, f), t_start=0.0, t_end=t_end, n_points=11, rtol=1e-8, atol=1e-10
    )
    ref = bngsim.Simulator(_model(tmp_path, f), method="ode").run(
        t_span=(0.0, t_end), n_points=11, rtol=1e-12, atol=1e-14
    )
    assert np.abs(r["species"] - np.asarray(ref.species)).max() < 1e-4


def test_a_counter_clock_restarts_past_its_threshold(tmp_path) -> None:
    # C = t reaches 2.9 three or four floats short, and the next piece read the
    # branch that had ended: 9.5e-7 of A(3) off at rtol=1e-8, where literal
    # time is 5.8e-9 off.
    a, _ = _diffrax(_model(tmp_path, "if(Cobs>2.9,5,0.1)"))
    exact = _closed_form(TS, t_switch=2.9)
    assert abs(a[-1] / exact[-1] - 1.0) < 1e-7


def test_a_condition_only_an_output_reads_does_not_split_the_run(tmp_path) -> None:
    # Its split changed the answer of a model whose rate laws never switch, and
    # cost a fast one hundreds of steps.
    path = tmp_path / "m.net"
    path.write_text(
        _NET.format(f="0.1").replace(
            "    1 f() 0.1\n", "    1 f() 0.1\n    2 g() if(time()>1.37,1,0)\n"
        )
    )
    a, n_steps = _diffrax(bngsim.Model.from_net(str(path)))
    b, m_steps = _diffrax(_model(tmp_path, "0.1"))
    np.testing.assert_array_equal(a, b)
    assert n_steps == m_steps


def test_crossings_a_float_apart_are_one_switch(tmp_path) -> None:
    # Two crossings a float apart made a piece that ran backward, and two
    # floats apart one of no width; within the ODE path's one instant they are
    # one switch, and the piece after it holds both on their far side.
    f = "if(time()>1.37,5,0.1)+if(time()>1.3700000000000003,-4,0)"
    # diffrax happened to integrate the backward piece; what it is handed is
    # pinned here, its answer below.
    _, pieces = _pieces(_model(tmp_path, f), 0.0, 3.0)
    assert [(p.start, p.end) for p in pieces] == [(0.0, 1.37), (1.37, 3.0)]
    assert [p.branches for p in pieces] == [[0.0, 0.0], [1.0, 1.0]]
    a, _ = _diffrax(_model(tmp_path, f))
    assert np.abs(a - _ode(_model(tmp_path, f))).max() < 1e-4


def _two_counters(tmp_path, f, rate="k") -> bngsim.Model:
    """The issue's model with C' = 1 from 0 and D' = *rate* from 0.5."""
    net = (
        _NET_COUNTER.replace("    2 C() 0\n", "    2 C() 0\n    3 D() 0.5\n")
        .replace("    2 0 2 k\n", f"    2 0 2 k\n    3 0 3 {rate}\n")
        .replace("    2 Cobs 2\n", "    2 Cobs 2\n    3 Dobs 3\n")
    )
    path = tmp_path / "m.net"
    path.write_text(net.format(f=f))
    return bngsim.Model.from_net(str(path))


def test_a_condition_on_two_counters(tmp_path) -> None:
    # C + D = 2 t + 0.5 reaches 2 at 0.75. No resolver placed it, so the run was
    # refused; the crossing schedule places it.
    a, _ = _diffrax(_two_counters(tmp_path, "if(Cobs+Dobs>2.0,5,0.1)"))
    assert np.abs(a - _closed_form(TS, t_switch=0.75)).max() < 1e-4


def test_fast_dynamics_before_a_switch_cost_what_they_did(tmp_path) -> None:
    # The issue's switch the other way round, 5 before and 0.1 after. A third-order
    # solver over the piece before the switch took 1512 steps at rtol=1e-8, and
    # Kvaerno5 over the whole piece, reading past the switch, crawled at its end.
    # With the branch held, Kvaerno5 takes the whole piece.
    f = "if(time()>1.37,0.1,5)"
    a, n_steps = _diffrax(_model(tmp_path, f))
    assert np.abs(a - _ode(_model(tmp_path, f))).max() < 1e-4
    assert n_steps < 200


def test_a_stiff_run_far_from_t_zero(tmp_path) -> None:
    # Narrow measured against max(|t|) made every piece of a run on [1e6, 1e6+3]
    # narrow, and a narrow stretch is solved with an explicit method: on a stiff
    # model, thousands of steps where the same run on [0, 3] takes a hundred.
    # A <-> B at 1e4 each way, and A decays at f, which switches 1.37 into the
    # run. The model is the same at every time but for the switch, so the run on
    # [0, 3] is the reference (CVODE cannot reach rtol=1e-12 at t ~ 1e6).
    def model(t0):
        s = t0 + 1.37
        net = (
            _NET.replace("    1 A() 100\n", "    1 A() 100\n    2 B() 0\n")
            .replace("    2 tsw 1.37\n", "    2 tsw 1.37\n    3 kf 1e4\n")
            .replace("    1 1 0 f\n", "    1 1 0 f\n    2 1 2 kf\n    3 2 1 kf\n")
            .format(f=f"if(time()>{s!r},5,0.1)")
        )
        path = tmp_path / f"stiff{t0:g}.net"
        path.write_text(net)
        return bngsim.Model.from_net(str(path))

    r = run_diffrax(model(1e6), t_start=1e6, t_end=1e6 + 3.0, n_points=31, rtol=1e-8, atol=1e-10)
    ref = bngsim.Simulator(model(0.0), method="ode").run(
        t_span=(0.0, 3.0), n_points=31, rtol=1e-12, atol=1e-14
    )
    assert np.abs(r["species"] - np.asarray(ref.species)).max() < 1e-4
    assert r["n_steps"] < 1000


def test_a_transient_too_fast_for_the_time_scale_is_refused(tmp_path) -> None:
    # At t ~ 1e6 the least step is 3e-8, and a rate of 1e8 just past a switch
    # needs shorter. Made to take the least step anyway, the run returned
    # A = -1.2e-6 for 4.1e-3, with nothing said; CVODE fails on it too.
    s = 1e6 + 1.0
    with pytest.raises(ValueError, match="no step shorter than"):
        run_diffrax(
            _model(tmp_path, f"if(time()>{s!r},1e8,0.1)"),
            t_start=1e6,
            t_end=s + 1e-7,
            n_points=2,
            rtol=1e-8,
            atol=1e-10,
        )


def _stiff(tmp_path, f, kf):
    """The issue's model with A <-> B at *kf* each way."""
    net = (
        _NET.replace("    1 A() 100\n", "    1 A() 100\n    2 B() 0\n")
        .replace("    2 tsw 1.37\n", f"    2 tsw 1.37\n    3 kf {kf}\n")
        .replace("    1 1 0 f\n", "    1 1 0 f\n    2 1 2 kf\n    3 2 1 kf\n")
        .format(f=f)
    )
    path = tmp_path / "stiff.net"
    path.write_text(net)
    return bngsim.Model.from_net(str(path))


@pytest.mark.parametrize(
    "f",
    ["if(time()>999.5,5,0.01)", "if(time()>500,5,0.01)+if(time()>500.5,-4.99,0)"],
    ids=["near the end of [0, 1000]", "a pulse 0.5 wide"],
)
def test_a_narrow_stretch_of_a_stiff_model(tmp_path, f) -> None:
    # A stretch is narrow against the run's span, so on [0, 1000] a piece 0.5
    # long is. Solved with Tsit5 alone, whose step stiffness binds, each took
    # about 3700 steps, and at A <-> B of 1e7 to 1e8 ran past max_steps and
    # was refused; Kvaerno5 is tried first. The stiffness stays at 1e4: on
    # x86-64 diffrax's Kvaerno5 crawls to max_steps on this model at 1e7 with
    # no switch at all, main's solver too, and the split's step counts drift
    # there at 1e5. diffrax's own error on this model with no switch is 6.8e-4.
    r = run_diffrax(
        _stiff(tmp_path, f, 1e4), t_start=0.0, t_end=1000.0, n_points=11, rtol=1e-6, atol=1e-8
    )
    ref = bngsim.Simulator(_stiff(tmp_path, f, 1e4), method="ode").run(
        t_span=(0.0, 1000.0), n_points=11, rtol=1e-12, atol=1e-14
    )
    assert np.abs(r["species"] - np.asarray(ref.species)).max() < 2e-3
    assert r["n_steps"] < 1000


def test_a_run_backward_that_crosses_no_switch(tmp_path) -> None:
    # A clock condition outside the window is no switch of this run: main ran
    # it, and it was refused. A(1) = 100 run back to 0 at rate 0.1.
    r = run_diffrax(
        _model(tmp_path, "if(time()>1.37,5,0.1)"),
        t_start=1.0,
        t_end=0.0,
        n_points=11,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        r["species"][:, 0], 100.0 * np.exp(-0.1 * (r["time"] - 1.0)), rtol=1e-6
    )


def test_a_run_backward_on_a_counter_clock_is_refused(tmp_path) -> None:
    # A counter's crossings are placed from its value at t_start, forward.
    with pytest.raises(ValueError, match="counter clock"):
        run_diffrax(_model(tmp_path, "if(Cobs>1.37,5,0.1)"), t_start=3.0, t_end=0.0)


# ── The crossing schedule and the held copy (issue #2058) ────────────────────


def test_the_split_reads_the_crossing_schedule(tmp_path, monkeypatch) -> None:
    # #2050's one planner places every crossing of the run. The resolvers of
    # the previous engine, which it was split by, are not called.
    from bngsim import _switch_sensitivity

    def called(*args, **kwargs):
        raise AssertionError("run_diffrax called a resolver of the previous engine")

    for name in ("crossings_with_periodic", "resolve_crossings_with_periodic"):
        if hasattr(_switch_sensitivity, name):
            monkeypatch.setattr(_switch_sensitivity, name, called)
    a, _ = _diffrax(_model(tmp_path, "if(sin(3*time())>0,5,0.1)+if(Cobs>1.37,5,0.1)"))
    monkeypatch.undo()
    ref = _ode(_model(tmp_path, "if(sin(3*time())>0,5,0.1)+if(Cobs>1.37,5,0.1)"))
    assert np.abs(a - ref).max() < 1e-4


@pytest.mark.parametrize("rtol, steps", [(1e-6, 60), (1e-8, 120), (1e-10, 260)])
def test_a_switch_costs_no_crawl(tmp_path, rtol, steps) -> None:
    # Each piece holds its side of the switch, so no stage of a step reads the
    # other. The split run took 133, 251 and 561 steps when a second solver ran
    # the end of each piece.
    _, n_steps = _diffrax(_model(tmp_path, "if(time()>1.37,5,0.1)"), rtol)
    assert n_steps < steps


@pytest.mark.parametrize("clock", ["time()", "Cobs"])
@pytest.mark.parametrize("op", [">", ">="])
def test_a_switch_exactly_at_the_end_of_the_run(tmp_path, clock, op) -> None:
    # Nothing is integrated past it, so the run is one piece on the side before.
    model = _model(tmp_path, f"if({clock}{op}3,5,0.1)")
    a, _ = _diffrax(model, rtol=1e-10)
    np.testing.assert_allclose(a, 100.0 * np.exp(-0.1 * TS), rtol=1e-7)


@pytest.mark.parametrize("clock", ["time()", "Cobs"])
@pytest.mark.parametrize("op", [">", ">="])
def test_a_switch_exactly_at_the_start_of_the_run(tmp_path, clock, op) -> None:
    # The whole run is on the far side, though a strict comparison is false at t = 0.
    a, _ = _diffrax(_model(tmp_path, f"if({clock}{op}0,5,0.1)"), rtol=1e-10)
    np.testing.assert_allclose(a, 100.0 * np.exp(-5.0 * TS), rtol=1e-6, atol=1e-9)


# A' = -A * p(t), with p a pulse of the clock of area w * sqrt(pi) or 2 w about 1.37,
# narrow against the steps a run at rest takes. The whole pulse was stepped over.
_W = 1e-4
PULSES = {
    "Gaussian on time": (f"1000*exp(-((time()-1.37)/{_W})^2)", 1000 * _W * np.sqrt(np.pi)),
    "Gaussian on a counter": (f"1000*exp(-((Cobs-1.37)/{_W})^2)", 1000 * _W * np.sqrt(np.pi)),
    "sech^2 on time": (f"1000/cosh((time()-1.37)/{_W})^2", 1000 * _W * 2.0),
}


@pytest.mark.parametrize("f, area", list(PULSES.values()), ids=list(PULSES))
@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
def test_a_smooth_pulse_of_the_clock_is_not_stepped_over(tmp_path, f, area, rtol) -> None:
    # Issue #1795: run_diffrax placed no stop on it, and returned A = 100 throughout.
    a, _ = _diffrax(_model(tmp_path, f), rtol)
    exact = np.where(TS < 1.37, 100.0, 100.0 * np.exp(-area))
    assert np.abs(a - exact).max() < 200.0 * rtol**0.75


def test_a_pulse_that_comes_again_and_again(tmp_path) -> None:
    # One each 0.3, by a remainder and by a cosine: a stop on each, and none lost.
    a, _ = _diffrax(_model(tmp_path, f"1000*exp(-((mod(time(),0.3)-0.17)/{_W})^2)"), rtol=1e-8)
    exact = 100.0 * np.exp(-1000 * _W * np.sqrt(np.pi) * np.floor((TS - 0.17) / 0.3 + 1.0))
    assert np.abs(a - exact).max() < 1e-3


def test_more_pulses_than_a_run_may_stop_at_are_refused(tmp_path) -> None:
    model = _model(tmp_path, "exp(500*(cos(6.283185307179586*time()/1e-7)-1))")
    with pytest.raises(bngsim.UsageError, match="cannot stop at every pulse .* those of 'f'"):
        _diffrax(model)


def test_a_pulse_whose_centre_is_outside_the_run(tmp_path) -> None:
    # Its tail inside the window still counts, and no stop is placed outside it.
    model = _model(tmp_path, "5*exp(-((time()-3.05)/0.1)^2)")
    _, pieces = _pieces(model, 0.0, 3.0)
    assert [(p.start, p.end) for p in pieces] == [(0.0, 3.0)]
    a, _ = _diffrax(model)
    assert np.abs(a - _ode(_model(tmp_path, "5*exp(-((time()-3.05)/0.1)^2)"))).max() < 1e-4


def test_a_run_backward_over_a_pulse(tmp_path) -> None:
    # A(3) = 100 run back over the pulse gains what the pulse takes.
    f, area = PULSES["Gaussian on time"]
    r = run_diffrax(_model(tmp_path, f), t_start=3.0, t_end=0.0, n_points=7, rtol=1e-9, atol=1e-11)
    exact = np.where(r["time"] > 1.37, 100.0, 100.0 * np.exp(area))
    np.testing.assert_allclose(r["species"][:, 0], exact, rtol=1e-6)


def test_a_condition_no_schedule_places_is_refused(tmp_path) -> None:
    # Two waves with no common period: stepped across, it is the issue again.
    f = "if(sin(time())+sin(1.4142135623730951*time())>0.8,5,0.1)"
    with pytest.raises(bngsim.UsageError, match="cannot place the times") as e:
        _diffrax(_model(tmp_path, f))
    assert "in 'f'" in str(e.value)


def test_a_window_that_opens_once_a_season(tmp_path) -> None:
    # Its start and its length are each one of five values, by the season, as in a
    # model of yearly epidemics. They were taken for 25 combinations, too many to
    # place, and the run was refused.
    starts, lengths = [0.0, 0.6, 1.2, 1.8, 2.4], [0.2, 0.3, 0.1, 0.4, 0.05]

    def by_season(values) -> str:
        law = str(values[-1])
        for value, end in reversed(list(zip(values, starts[1:], strict=False))):
            law = f"if(time()<{end},{value},{law})"
        return law

    a, _ = _diffrax(
        _model(tmp_path, f"if(time()<={by_season(starts)}+{by_season(lengths)},5,0.1)")
    )
    is_open = sum(np.clip(TS - s, 0.0, d) for s, d in zip(starts, lengths, strict=True))
    assert np.abs(a - 100.0 * np.exp(-0.1 * TS - 4.9 * is_open)).max() < 1e-4


@pytest.mark.parametrize(
    "f",
    [
        "if(time()==1.5,0.1,5)",
        "if(time()!=1.5,5,0.1)",
        "if((time()-1.5)^2>0,5,0.1)",
        "if(Cobs!=1.5,5,0.1)",
        "if(time()>1,2,1)+if(time()!=2,3,0)",
    ],
)
def test_a_condition_that_holds_at_one_time_alone(tmp_path, f) -> None:
    # That time is the middle of the run, or of the piece after t = 1. The piece took the
    # value from there, and kept it throughout: A(3) was 74 for 3e-5.
    a, _ = _diffrax(_model(tmp_path, f))
    law = 4.0 * TS + np.maximum(TS - 1.0, 0.0) if "2,1" in f else 5.0 * TS
    np.testing.assert_allclose(a, 100.0 * np.exp(-law), atol=1e-4)


@pytest.mark.parametrize(
    "f",
    [
        "if((time()>0.7)*(time()<2.2)>0,5,0)",
        "if((time()>0.7)+(time()>2.2)==1,5,0)",
        "if((time()>0.7)&&((time()<2.2)==1),5,0)",
        "if((Cobs>0.7)*(time()<2.2)>0,5,0)",
    ],
)
def test_a_condition_on_the_values_of_conditions(tmp_path, f) -> None:
    a, _ = _diffrax(_model(tmp_path, f))
    law = 5.0 * np.clip(TS - 0.7, 0.0, 1.5)
    np.testing.assert_allclose(a, 100.0 * np.exp(-law), atol=1e-4)


def test_a_clock_switch_beside_a_guard_on_the_state_that_decides_nothing(tmp_path) -> None:
    # The .net loader writes `Hill` with a guard on the state, which a run at h = 2
    # never reads (issue #1636). Its branch is held with the clock's, and the run is
    # still the ODE path's.
    net = _NET.replace("    2 tsw 1.37\n", "    2 tsw 1.37\n    3 K 50\n    4 h 2\n").replace(
        "    1 1 0 f\n", "    1 1 0 f\n    2 1 0 Hill k K h\n"
    )
    path = tmp_path / "m.net"
    path.write_text(net.format(f="if(time()>1.37,5,0.1)"))
    model = bngsim.Model.from_net(str(path))
    assert model.state_switch_root_conditions()
    a, _ = _diffrax(model)
    assert np.abs(a - _ode(bngsim.Model.from_net(str(path)))).max() < 1e-4


@pytest.mark.parametrize(
    "guard", ["if(Bobs==0,0.1,0.1*Bobs*Bobs/Bobs+0.1)", "if(Bobs,0.1*Bobs*Bobs/Bobs+0.1,0.1)"]
)
@pytest.mark.parametrize("clock", ["", "+if(time()>1.37,4.9,0)"])
def test_a_guard_against_a_zero_reads_the_state_all_along(tmp_path, guard, clock) -> None:
    # B is 0 where the run starts and nowhere after. A piece that held the side the run
    # starts on would leave B out of the rate throughout.
    net = _NET.replace("    1 A() 100\n", "    1 A() 100\n    2 B() 0\n")
    net = net.replace("    1 1 0 f\n", "    1 1 0 f\n    2 0 2 k\n    3 2 0 k\n")
    path = tmp_path / "m.net"
    path.write_text(
        net.replace("    1 Aobs 1\n", "    1 Aobs 1\n    2 Bobs 2\n").format(f=guard + clock)
    )
    a, _ = _diffrax(bngsim.Model.from_net(str(path)))
    # B = 1 - exp(-t), so A = 100 exp(-(0.2 t - 0.1 (1 - exp(-t)))), and the clock's part.
    exact = 100.0 * np.exp(-(0.2 * TS - 0.1 * (1.0 - np.exp(-TS))))
    if clock:
        exact *= np.exp(-4.9 * np.maximum(TS - 1.37, 0.0))
    assert np.abs(a - exact).max() < 1e-4


@pytest.mark.parametrize("rate", [2.0, 1.0 / 60.0])
@pytest.mark.parametrize("law", ["if(Cobs>1.37*k,5,0.1)", "0.1+4.9*floor(min(Cobs/(1.37*k),1))"])
def test_a_counter_clock_at_any_rate(tmp_path, law, rate) -> None:
    # Before, only one that goes up by 1 per unit of time was a clock here, and any
    # other was refused as a part of the state.
    model = _model(tmp_path, law)
    model.set_param("k", rate)
    a, _ = _diffrax(model)
    assert np.abs(a - _closed_form(TS)).max() < 1e-4
    with pytest.raises(bngsim.UsageError, match="switches on the model's state"):
        _diffrax(_model(tmp_path, "if(Cobs>Aobs,5,0.1)"), param_dict={"k": rate})


def test_a_counter_clock_from_a_later_start(tmp_path) -> None:
    # The counter is at 0 where the run starts, not at t = 0.
    r = run_diffrax(
        _model(tmp_path, "if(Cobs>1.37,5,0.1)"),
        t_start=5.0,
        t_end=8.0,
        n_points=31,
        rtol=1e-8,
        atol=1e-10,
    )
    assert np.abs(r["species"][:, 0] - _closed_form(TS)).max() < 1e-4


@pytest.mark.parametrize("clock", ["time()", "Cobs"])
def test_a_switch_a_rounding_before_the_end_of_the_run(tmp_path, clock) -> None:
    # Within one instant of the end there is no piece after it.
    _, pieces = _pieces(_model(tmp_path, f"if({clock}>2.9999999999999996,5,0.1)"), 0.0, 3.0)
    assert [(p.start, p.end) for p in pieces] == [(0.0, 3.0)]


@pytest.mark.parametrize("clock", ["time()", "Cobs"])
def test_a_run_that_ends_where_it_starts(tmp_path, clock) -> None:
    # No time lies inside its one piece, to read the branches at.
    r = run_diffrax(
        _model(tmp_path, f"if({clock}>1.37,5,0.1)"), t_start=1.0, t_end=1.0, n_points=2
    )
    np.testing.assert_array_equal(r["species"][:, 0], [100.0, 100.0])
