"""Tests for the crossing schedule pass (issue #2050, phase 3.3 of #1781)."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bngsim
import numpy as np
import pytest
from bngsim import _crossing_schedule
from bngsim._crossing_schedule import (
    CrossingSchedule,
    build_schedule,
    crossing_schedule,
)
from bngsim._expr_c import to_c
from bngsim._expr_engine import to_engine
from bngsim._expr_tree import parse, to_exprtk
from bngsim._switch_table import Event, ModelText, Reaction, TableSpec


def _load_net(text: str) -> bngsim.Model:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "model.net"
        p.write_text(text, encoding="utf-8")
        return bngsim.Model.from_net(str(p))


def _load_antimony(text: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


def _assert_both_emitters(model: bngsim.Model, sched: CrossingSchedule) -> None:
    """Every tree in ``sched`` prints cleanly through ``_expr_c.to_c`` and
    compiles/evaluates in C++ ExprTk via ``_expr_tree.to_exprtk`` / ``to_engine``."""
    core = model._core
    data = core.codegen_data()
    refs: dict[str, str] = {p["name"]: f"p[{i}]" for i, p in enumerate(data["parameters"])}
    for i, o in enumerate(data["observables"]):
        refs[o["name"]] = f"obs[{i}]"
    for i, s in enumerate(data["species"]):
        refs.setdefault(s["name"], f"x[{i}]")
    refs["bngsim_scan_shift_"] = "t_ref"

    class _Names:
        def __contains__(self, name: object) -> bool:
            return name in refs

        def key(self, name: str) -> str:
            return name

        def is_function(self, name: str) -> bool:
            return False

    names = _Names()
    for label, tree in sched.all_trees():
        c_code = to_c(tree, refs)
        assert c_code, f"empty C for {label}"
        eng_text = to_engine(tree, names)
        assert eng_text, f"empty engine text for {label}"
        # Compile & evaluate in C++ ExprTk
        expr_text = to_exprtk(tree)
        val = core.evaluate_over_times(expr_text, [0.0], 0.0)
        assert len(val) == 1, f"ExprTk failed for {label}: {expr_text}"


def _fd_check(
    model: bngsim.Model,
    sched: CrossingSchedule,
    t0: float,
    t1: float,
    params: list[str],
    *,
    t_ref: float | None = None,
    rel_tol: float = 1e-6,
) -> None:
    """Verify every crossing's ``total_derivs`` against central finite differences."""
    ev0 = sched.evaluate(model, t0, t1, t_ref=t_ref)
    for pname in params:
        v0 = float(model.get_param(pname))
        h = max(1e-6 * abs(v0), 1e-6)
        try:
            model.set_param(pname, v0 + h)
            ev_p = sched.evaluate(model, t0, t1, t_ref=t_ref)
            model.set_param(pname, v0 - h)
            ev_m = sched.evaluate(model, t0, t1, t_ref=t_ref)
        finally:
            model.set_param(pname, v0)
        assert len(ev_p.crossings) == len(ev0.crossings) == len(ev_m.crossings)
        for c0, cp, cm in zip(ev0.crossings, ev_p.crossings, ev_m.crossings, strict=True):
            assert c0.switch_id == cp.switch_id == cm.switch_id
            fd = (cp.time - cm.time) / (2.0 * h)
            got = c0.total_derivs.get(pname, 0.0)
            assert math.isclose(got, fd, rel_tol=rel_tol, abs_tol=1e-7), (
                f"param={pname} sw={c0.switch_id} t={c0.time}: got={got}, fd={fd}"
            )


# ─── Zero symbolic work / no SymPy at run time ────────────────────────────────


def test_no_sympy_imported_during_build_or_evaluation() -> None:
    """Building a schedule and evaluating it at multiple parameter values never
    imports or touches SymPy — verified in a fresh subprocess with an import hook."""
    code = """
import sys
import tempfile
from pathlib import Path

class _BlockSympy:
    def find_spec(self, fullname, path, target=None):
        if fullname == "sympy" or fullname.startswith("sympy."):
            raise AssertionError(f"SymPy import attempted: {fullname}")
        return None

sys.meta_path.insert(0, _BlockSympy())

import bngsim
from bngsim._crossing_schedule import crossing_schedule

NET = '''begin parameters
    1 c 5.0
    2 w 2.0
    3 kc 2.0
    4 a 3.0
    5 b 0.5
    6 e 0.5
    7 M 10.0
end parameters
begin functions
    1 f1() if(time()>c, 1, 0)
    2 f2() if(a*time()-b*Tobs>c+w, 1, 0)
    3 f3() if(sin(10*time())>0.99, 1, 0)
    4 f4() if(time()-e*sin(time())>M, 1, 0)
    5 f5() exp(-((time()-c)/w)^2)
end functions
begin species
    1 T() 0
    2 X() 0
end species
begin reactions
    1 0 1 kc
    2 0 2 f1
    3 0 2 f2
    4 0 2 f3
    5 0 2 f4
    6 0 2 f5
end reactions
begin groups
    1 Tobs 1
end groups
'''
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "m.net"
    p.write_text(NET, encoding="utf-8")
    m = bngsim.Model.from_net(str(p))
    sched = crossing_schedule(m)
    ev1 = sched.evaluate(m, 0.0, 20.0)
    m.set_param("c", 8.0)
    m.set_param("kc", 3.0)
    m.set_param("M", 12.0)
    ev2 = sched.evaluate(m, 0.0, 20.0)
    assert "sympy" not in sys.modules
    assert len(ev1.crossings) > 0
    assert len(ev2.crossings) > 0
    assert ev1.pulses == (5.0,)
    assert ev2.pulses == (8.0,)
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


# ─── Basic time switches & exact bit arithmetic ──────────────────────────────


def test_affine_time_switches_bit_exact_and_derived_params() -> None:
    net = """\
begin parameters
    1 k 3
    2 t0 1.25
    3 dt 2.5
    4 sigma t0+dt
    5 scale 3.0
end parameters
begin functions
    1 f1() if(time()>0.1*k, 1, 0)
    2 f2() if(time()>=sigma, 1, 0)
    3 f3() if(scale*time()>t0, 1, 0)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f1
    2 0 1 f2
    3 0 1 f3
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 10.0)
    by_sw = {c.switch_id: c for c in ev.crossings}
    # Bit-exact IEEE-754 double: 0.1 * 3 == 0.30000000000000004 (#1627)
    assert by_sw[0].time == 0.1 * 3.0
    assert by_sw[0].derivs["k"] == 0.1
    # Derived parameter sigma = t0 + dt: primary columns AND derived column (#475)
    assert by_sw[1].time == 3.75
    assert by_sw[1].derivs["t0"] == 1.0
    assert by_sw[1].derivs["dt"] == 1.0
    assert by_sw[1].derivs["sigma"] == 1.0
    # Scaled time: t0 / scale bit-exact (contract G2)
    assert by_sw[2].time == 1.25 / 3.0
    assert math.isclose(by_sw[2].derivs["t0"], 1.0 / 3.0, rel_tol=1e-15)
    assert math.isclose(by_sw[2].derivs["scale"], -1.25 / 9.0, rel_tol=1e-15)

    # Parameter update re-evaluates numerically without rebuilding schedule!
    model.set_param("t0", 4.0)
    ev2 = sched.evaluate(model, 0.0, 10.0)
    by_sw2 = {c.switch_id: c for c in ev2.crossings}
    assert by_sw2[1].time == 6.5
    assert by_sw2[2].time == 4.0 / 3.0
    _fd_check(model, sched, 0.0, 10.0, ["k", "t0", "dt", "scale"])


def test_quadratic_monomial_and_invertible_time_switches() -> None:
    net = """\
begin parameters
    1 c 4.0
    2 d 2.25
    3 k 0.5
    4 thr 0.25
end parameters
begin functions
    1 f_quad() if((time()-c)^2>d, 1, 0)
    2 f_exp() if(exp(-k*time())<thr, 1, 0)
    3 f_cube() if(time()^3>8, 1, 0)
    4 f_abs() max(0, 1 - abs(time()-c)/d)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f_quad
    2 0 1 f_exp
    3 0 1 f_cube
    4 0 1 f_abs
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 20.0)
    by_sw: dict[int, list[float]] = {}
    for c in ev.crossings:
        by_sw.setdefault(c.switch_id, []).append(c.time)
    # Quadratic (t - 4)^2 = 2.25 => t = 2.5, 5.5
    assert by_sw[0] == pytest.approx([2.5, 5.5], abs=1e-14)
    # exp(-0.5*t) = 0.25 => t = -log(0.25)/0.5 = 2*log(4)
    assert by_sw[1] == pytest.approx([-math.log(0.25) / 0.5], abs=1e-14)
    # t^3 = 8 => t = 2
    assert by_sw[2] == pytest.approx([2.0], abs=1e-14)
    # max(0, 1 - abs(t - 4)/2.25) => 1.75, 6.25; abs(t - 4) => 4.0
    assert by_sw[3] == pytest.approx([1.75, 6.25], abs=1e-14)
    assert by_sw[4] == pytest.approx([4.0], abs=1e-14)
    _fd_check(model, sched, 0.0, 20.0, ["c", "d", "k", "thr"])


# ─── Periodic conditions: floor, ceil, %, rem, trig (#1805) ──────────────────


def test_periodic_floor_ceil_mod_round_and_rem() -> None:
    net = """\
begin parameters
    1 P 4.0
    2 s 0.5
    3 D 1.0
end parameters
begin functions
    1 f_fl() floor((time()-s)/P)
    2 f_rd() round(time()/P)
    3 f_mod() if(mod(time(), P) < D, 1, 0)
    4 f_rem() if(time() - s - P*floor((time()-s)/P) < D, 1, 0)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f_fl
    2 0 1 f_rd
    3 0 1 f_mod
    4 0 1 f_rem
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 10.0)
    by_sw: dict[int, list[float]] = {}
    for c in ev.crossings:
        by_sw.setdefault(c.switch_id, []).append(c.time)
    # floor((t - 0.5)/4): steps at 0.5, 4.5, 8.5
    assert by_sw[0] == [0.5, 4.5, 8.5]
    # round(t/4): half-integers at 2.0, 6.0, 10.0
    assert by_sw[1] == [2.0, 6.0, 10.0]
    # mod(t, 4) < 1: duty at 1, 5, 9 and wrap at 4, 8
    assert by_sw[2] == [1.0, 4.0, 5.0, 8.0, 9.0]
    # rem((t - 0.5), 4) < 1: wrap at 0.5, 4.5, 8.5 and duty at 1.5, 5.5, 9.5
    assert by_sw[4] == [0.5, 1.5, 4.5, 5.5, 8.5, 9.5]
    _fd_check(model, sched, 0.0, 9.9, ["P", "s", "D"])


def test_periodic_trig_and_issue_1805() -> None:
    """#1805: sin(10*time()) > 0.99 has parameter-free exact crossings and
    zero derivatives; parameterized sin(w*time() + phi) > thr has exact dT/dp."""
    net = """\
begin parameters
    1 w 10.0
    2 thr 0.99
    3 phi 0.2
    4 c 1.0
    5 kd 0.1
end parameters
begin functions
    1 fixed_win() if(sin(10*time())>0.99, c, 0)
    2 param_win() if(sin(w*time()+phi)>thr, c, 0)
    3 ceil_sin() ceil(sin(_pi*time()/12)/2)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 fixed_win
    2 0 1 param_win
    3 0 1 ceil_sin
    4 1 0 kd
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 10.0)
    fixed_c = [c for c in ev.crossings if c.switch_id == 0]
    assert len(fixed_c) == 32
    assert all(len(c.derivs) == 0 for c in fixed_c)
    a0 = math.asin(0.99)
    assert math.isclose(fixed_c[0].time, a0 / 10.0, rel_tol=1e-15)
    assert math.isclose(fixed_c[1].time, (math.pi - a0) / 10.0, rel_tol=1e-15)

    ceil_c = [c for c in ev.crossings if c.switch_id == 2]
    # sin(pi*t/12)/2 hits integer 0 at t = 12, 24, ...; none in (0, 10]
    assert ceil_c == []
    ev30 = sched.evaluate(model, 0.0, 30.0)
    ceil_30 = [c.time for c in ev30.crossings if c.switch_id == 2]
    assert ceil_30 == pytest.approx([12.0, 24.0], abs=1e-14)

    _fd_check(model, sched, 0.0, 2.0, ["w", "thr", "phi"])


# ─── D7: counter clocks at any constant rate + initial values ────────────────


def test_d7_clock_arbitrary_rate_ic_and_coupling() -> None:
    """Contract D7: counter clock at rate != 1, nonzero IC parameter T0, and
    coupled residual a*time() - b*Tobs > c (#1776/#1779)."""
    net = """\
begin parameters
    1 k_clock 2.5
    2 T0 1.0
    3 a 3.0
    4 b 0.4
    5 c 10.0
    6 w 0.5
end parameters
begin functions
    1 r_clk() if(Tobs > c, 1, 0)
    2 r_cpl() if(a*time() - b*Tobs > c, 1, 0)
    3 r_tri() max(0, 1 - abs(a*time() - b*Tobs - c)/(w/2))
    4 r_cube() if(Tobs^3 > 27, 1, 0)
end functions
begin species
    1 T() T0
    2 X() 0
end species
begin reactions
    1 0 1 k_clock
    2 0 2 r_clk
    3 0 2 r_cpl
    4 0 2 r_tri
    5 0 2 r_cube
end reactions
begin groups
    1 Tobs 1
end groups
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 20.0)
    by_sw: dict[int, list] = {}
    for x in ev.crossings:
        by_sw.setdefault(x.switch_id, []).append(x)

    # Tobs(t) = 1.0 + 2.5*t = 10.0 => t = 3.6
    assert by_sw[0][0].time == pytest.approx(3.6, abs=1e-15)
    assert by_sw[0][0].clock_derivs[0] == pytest.approx(-1.0 / 2.5, abs=1e-15)
    assert by_sw[0][0].total_derivs["T0"] == pytest.approx(-1.0 / 2.5, abs=1e-15)
    assert by_sw[0][0].total_derivs["k_clock"] == pytest.approx(-9.0 / (2.5**2), abs=1e-15)

    # a*t - b*(T0 + k_clock*t) = c => (3 - 1)*t = 10 + 0.4 => t = 5.2
    assert by_sw[1][0].time == pytest.approx(5.2, abs=1e-15)
    # Tobs^3 = 27 => Tobs = 3 => 1 + 2.5*t = 3 => t = 0.8
    assert by_sw[4][0].time == pytest.approx(0.8, abs=1e-15)

    _fd_check(model, sched, 0.0, 20.0, ["k_clock", "T0", "a", "b", "c", "w"])


def test_d7_clock_post_event_reschedule_and_sensitivity_identity() -> None:
    """After an event resets clock T at t_ref = tau, re-evaluating the schedule
    at (t_ref=tau, state) gives the exact post-reset crossing and exact
    dT/dp = derivs[p] + clock_derivs[T] * s_T(tau)."""
    ant = """\
species T = 0, X = 10, Y = 0
kc = 2.0; c = 10.0; tau = 4.0
J0: -> T; kc
J1: X -> Y; piecewise(1, T > c, 0) * X
E1: at (time >= tau): T = 0
"""
    model = _load_antimony(ant)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    # Event E1 moves switch 0 (T > c)
    em = sched.moved_by(0)
    assert 0 in em.clocks
    assert 0 in em.switches

    # Initial leg (0, 20]: T(t) = 2*t crosses c=10 at t=5.0
    ev0 = sched.evaluate(model, 0.0, 20.0)
    sw0_init = [x for x in ev0.crossings if x.switch_id == 0]
    assert len(sw0_init) == 1
    assert sw0_init[0].time == pytest.approx(5.0, abs=1e-15)

    # Post-event leg starting at t_ref = tau = 4.0 with reset state T = 0:
    # T(t) = 0 + 2*(t - 4) crosses c=10 at t = 9.0!
    ev1 = sched.evaluate(model, 4.0, 20.0, t_ref=4.0, state=[0.0, 10.0, 0.0])
    sw0_post = [x for x in ev1.crossings if x.switch_id == 0]
    assert len(sw0_post) == 1
    c_post = sw0_post[0]
    assert c_post.time == pytest.approx(9.0, abs=1e-15)
    # By G5 event saltation, s_T+(tau) wrt tau is -kc = -2.0, wrt kc is 0.0:
    # Total dT/dtau = derivs[tau] + clock_derivs[0] * (-kc) = 0 + (-1/kc)*(-kc) = +1.0!
    assert c_post.derivs.get("tau", 0.0) + c_post.clock_derivs[0] * (-2.0) == pytest.approx(1.0)
    # Total dT/dkc = -(c - 0)/kc^2 = -2.5!
    assert c_post.derivs["kc"] == pytest.approx(-2.5, abs=1e-15)


# ─── Table functions (#1657, #1797) & smooth pulses (#1286, #2007) ───────────


def test_table_index_function_and_clock_table() -> None:
    """#1657 (table indexed by function h()=time()) and clock-indexed table at rate != 1."""
    net = """\
begin parameters
    1 kc 2.0
    2 T0 1.0
    3 tau 3.0
end parameters
begin species
    1 T() T0
    2 A() 0
end species
begin functions
    1 h() time()
    2 tf_fn() tfun([0, 10, 12, 50], [0, 5, 0, 0], h, method=>"step")
    3 tf_clk() tfun([0, 5, 11], [0, 3, 0], Tobs, method=>"step")
    4 gate() if(time() >= tau, 1, 0)
end functions
begin reactions
    1 0 1 kc
    2 0 2 tf_fn
    3 0 2 tf_clk
    4 0 2 gate
end reactions
begin groups
    1 Tobs 1
end groups
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 30.0)
    by_sw: dict[int, list[float]] = {}
    for c in ev.crossings:
        by_sw.setdefault(c.switch_id, []).append(c.time)
    # tf_fn jumps at h=10 and h=12 (NOT 0 or 50!)
    assert by_sw[0] == [10.0, 12.0]
    # tf_clk jumps at Tobs=5 (t=(5-1)/2=2.0) and Tobs=11 (t=(11-1)/2=5.0)
    assert by_sw[1] == [2.0, 5.0]
    # gate at tau=3.0
    assert by_sw[2] == [3.0]
    _fd_check(model, sched, 0.0, 30.0, ["kc", "T0", "tau"])


def test_smooth_pulses_time_clock_coupled_and_tail_reach() -> None:
    """#1286 and #2007: Gaussian, _e^q, sech^2 / 1-tanh^2 on time, clock, and
    a*time()-b*Tobs; bump past t_end within reach places a stop at t_end."""
    net = """\
begin parameters
    1 kc 2.0
    2 a 3.0
    3 b 1.0
    4 c 10.0
    5 s 0.05
    6 c_late 20.1
end parameters
begin functions
    1 g_time() exp(-((time() - c)/s)^2)
    2 g_cpl() _e^(-((a*time() - b*Tobs - 25.0)/s)^2)
    3 h_sech() 1 / cosh((Tobs - 6.0)/s)^2
    4 h_tanh() 1 - tanh((time() - 12.0)/s)^2
    5 g_late() exp(-((time() - c_late)/s)^2)
end functions
begin species
    1 T() 0
    2 X() 0
end species
begin reactions
    1 0 1 kc
    2 0 2 g_time
    3 0 2 g_cpl
    4 0 2 h_sech
    5 0 2 h_tanh
    6 0 2 g_late
end reactions
begin groups
    1 Tobs 1
end groups
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    # On (0, 20]:
    # - g_time at 10.0
    # - h_sech at Tobs=6 => t=3.0
    # - h_tanh at 12.0
    # - g_late at 20.1 is within 6*0.05 = 0.3 of t_end=20.0 => stop at 20.0!
    # - g_cpl at 25.0 is outside (0, 20] and > 20.3 => not included
    ev = sched.evaluate(model, 0.0, 20.0)
    assert ev.pulses == pytest.approx((3.0, 10.0, 12.0, 20.0), abs=1e-14)
    # On (0, 30], g_cpl at 25.0 and g_late at 20.1 are both included!
    ev30 = sched.evaluate(model, 0.0, 30.0)
    assert ev30.pulses == pytest.approx((3.0, 10.0, 12.0, 20.1, 25.0), abs=1e-14)


# ─── D11: numerical bracketing solves & root_on_t fallbacks ──────────────────


def test_d11_kepler_monotone_and_multi_turning_and_cubic() -> None:
    """Contract D11(b): Kepler's equation (both |e|<1 monotone and |e|>1 with
    turning points!), cubic polynomial, and monotone exp+linear are solved to
    the double with exact dT/dp via implicit function theorem."""
    net = """\
begin parameters
    1 e 0.5
    2 M 10.0
    3 p 6.0
    4 q 11.0
    5 r 6.0
    6 k 0.2
    7 target 5.0
end parameters
begin functions
    1 f_kep() if(time() - e*sin(time()) > M, 1, 0)
    2 f_cub() if(time()^3 - p*time()^2 + q*time() - r > 0, 1, 0)
    3 f_exp() if(exp(k*time()) + time() > target, 1, 0)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f_kep
    2 0 1 f_cub
    3 0 1 f_exp
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    assert all(s.form == "numerical" for s in sched.switches)
    assert sched.root_on_t == ()

    ev = sched.evaluate(model, 0.0, 20.0)
    by_sw: dict[int, list] = {}
    for c in ev.crossings:
        by_sw.setdefault(c.switch_id, []).append(c)

    # Kepler: t - 0.5*sin(t) = 10
    tk = by_sw[0][0].time
    assert abs(tk - 0.5 * math.sin(tk) - 10.0) <= 2e-15
    assert by_sw[0][0].derivs["M"] == pytest.approx(1.0 / (1.0 - 0.5 * math.cos(tk)), rel=1e-14)
    assert by_sw[0][0].derivs["e"] == pytest.approx(
        math.sin(tk) / (1.0 - 0.5 * math.cos(tk)), rel=1e-14
    )

    # Cubic: (t-1)(t-2)(t-3) = 0 -> roots 1, 2, 3
    assert [c.time for c in by_sw[1]] == pytest.approx([1.0, 2.0, 3.0], abs=1e-14)

    # exp(0.2*t) + t = 5
    te = by_sw[2][0].time
    assert abs(math.exp(0.2 * te) + te - 5.0) <= 2e-15

    _fd_check(model, sched, 0.0, 20.0, ["e", "M", "p", "q", "r", "k", "target"])

    # Non-monotone Kepler with e = 2.0, M = 0.5: has multiple roots bracketed by
    # the turning points 1 - 2*cos(t) = 0!
    model.set_param("e", 2.0)
    model.set_param("M", 0.5)
    ev_nm = sched.evaluate(model, 0.0, 10.0)
    kep_roots = [c.time for c in ev_nm.crossings if c.switch_id == 0]
    assert len(kep_roots) == 1
    assert abs(kep_roots[0] - 2.0 * math.sin(kep_roots[0]) - 0.5) <= 2e-15


def test_d11_unbracketable_marked_root_on_t() -> None:
    """Contract D11(a): quasi-periodic and Zeno time conditions cannot be
    bracketed and are marked ``form == 'root_on_t'`` for #2055."""
    net = """\
begin parameters
    1 c 0.8
    2 w 1.4142135623730951
    3 T 25.0
end parameters
begin functions
    1 f_quasi() if(sin(time()) + sin(w*time()) > c, 1, 0)
    2 f_zeno() if(sin(1/(T - time())) > 0, 1, 0)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f_quasi
    2 0 1 f_zeno
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    assert sched.by_switch[0].form == "root_on_t"
    assert sched.by_switch[1].form == "root_on_t"
    assert sched.root_on_t == (0, 1)
    ev = sched.evaluate(model, 0.0, 20.0)
    assert ev.crossings == ()
    assert ev.root_on_t == (0, 1)


# ─── Event-moved schedules (#2056) ───────────────────────────────────────────


def test_a_product_of_two_exponentials_is_planned_from_small_derivatives(monkeypatch) -> None:
    """The zeros of a product of two exponentials are sought through its derivatives, and each is
    about twice as long as the last. Building a simulator for `(1 - exp(-t))*(1 - exp(-0.3*t)) > c`
    took minutes. The search now stops at a derivative that is too long, and the run finds the
    crossing itself."""
    longest = [0]
    diff = _crossing_schedule._try_diff

    def measured(expr, *args):
        longest[0] = max(longest[0], sum(1 for _ in _crossing_schedule.walk(expr)))
        assert longest[0] < 10_000
        return diff(expr, *args)

    monkeypatch.setattr(_crossing_schedule, "_try_diff", measured)
    model = bngsim.Model.from_antimony_string(
        "species X = 0; c = 0.3;\nE: at ((1 - exp(-time))*(1 - exp(-0.3*time)) > c): X = X + 1;\n"
    )
    assert crossing_schedule(model).by_switch[0].form == "root_on_t"
    assert longest[0] > 100
    run = bngsim.Simulator(model, method="ode", switches="held").run(sample_times=[0, 1.5, 2, 8])
    # The product passes 0.3 at 1.581.
    assert run.species[:, 0].tolist() == [0, 0, 1, 1]


def test_event_moves_clock_rate_and_held_value() -> None:
    """An event moving (a) a clock, (b) a held clock read by a clock's rate, or
    (c) a held clock read directly by a switch (#1626) lists every affected
    switch and smooth pulse; an unrelated event lists none."""
    ant = """\
var y = 100
var kr = 2
species T = 0, X = 0, Z = 0
J_T: -> T; kr
J_X1: -> X; piecewise(1, T > 5, 0)
J_X2: -> X; piecewise(1, time - y*floor(time/y) < 0.05, 0)
J_X3: -> X; exp(-((T - 4)/0.1)^2)
E_clk: at (time >= 1): T = 0
E_rate: at (time >= 2): kr = 4
E_val: at (time >= 3): y = 3
E_other: at (time >= 4): Z = 10
"""
    model = _load_antimony(ant)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    by_id = {em.event_id: em for em in sched.event_moves}
    # Switch 0 is `T > 5`; switches 1, 2 are the periodic floor/rem reading `y`; pulse 0 reads `T`.
    assert 0 in by_id["E_clk"].switches
    assert by_id["E_clk"].pulses == (0,)
    # E_rate sets `kr` which feeds T's rate -> moves T, switch 0, AND pulse 0!
    assert 0 in by_id["E_rate"].switches
    assert by_id["E_rate"].pulses == (0,)
    # E_val sets `y` -> moves switches 1 and 2, NOT switch 0 or pulse 0!
    assert 0 not in by_id["E_val"].switches
    assert len(by_id["E_val"].switches) >= 2
    assert by_id["E_val"].pulses == ()
    # E_other sets Z (not read by any switch or clock rate) -> moves nothing!
    assert by_id["E_other"].switches == ()
    assert by_id["E_other"].pulses == ()


def test_build_schedule_from_model_text_only() -> None:
    """Schedules can be constructed directly from ``ModelText`` without a C++ model."""
    text = ModelText(
        functions=(
            ("f1", "if(time() > c, 1, 0)"),
            ("f2", "if(Tobs > c, 1, 0)"),
        ),
        parameters=(("c", ""), ("kc", "")),
        observables=(("Tobs", ((0, 1.0),)),),
        species=("T()", "X()"),
        reactions=(
            Reaction((), (0,), "elementary", ("kc",)),
            Reaction((), (1,), "functional", ("f1",)),
            Reaction((), (1,), "functional", ("f2",)),
        ),
        events=(Event("E1", "time() >= 1", ((0, "0"),)),),
        tables=(TableSpec("tbl", None, "step", (0.0, 2.0, 5.0), (0.0, 1.0, 0.0)),),
    )
    sched = build_schedule(text)
    assert sched.by_switch[0].form == "closed"
    assert sched.by_switch[1].form == "closed"
    assert sched.by_switch[2].form == "closed"
    assert to_exprtk(sched.by_switch[0].terms[0].time) == "c"
    assert sched.moved_by(0).switches == (1,)


def test_advanced_periodic_families_and_negative_clock_rate() -> None:
    """PeriodicTrigIntFamily, NestedFloorFamily, SubPeriodicFamily, drifting
    floor comparison, pure floor threshold, piecewise-affine step
    (floor(abs(t - t0)/P)), and negative-rate countdown clock."""
    net = """\
begin parameters
    1 P 24.0
    2 phi 3.3
    3 b 6.3
    4 incr 1.5
    5 t0 5.3
    6 P2 2.0
    7 kc 2.0
    8 T0 15.0
    9 c 5.0
end parameters
begin species
    1 T() T0
    2 X() 0
end species
begin functions
    1 f_trig_int() ceil(sin(_pi*time()/12.0 + 0.001)/2.0)
    2 f_nested() floor(floor(time() + phi)/P)
    3 rem1() time() - P*floor(time()/P)
    4 f_sub_step() floor(rem1/P2)
    5 f_drift() if(time() <= P*floor(time()/P) + b + incr*floor(time()/P), 1, 0)
    6 f_fl_eq() if(floor(time()/P) == 1, 1, 0)
    7 f_fl_ge() if(floor(time()/P) >= 2, 1, 0)
    8 f_abs_fl() floor(abs(time() - t0)/P2)
    9 f_countdown() if(Tobs > c, 1, 0)
    10 neg_kc() -kc
end functions
begin reactions
    1 0 1 neg_kc
    2 0 2 f_trig_int
    3 0 2 f_nested
    4 0 2 f_sub_step
    5 0 2 f_drift
    6 0 2 f_fl_eq
    7 0 2 f_fl_ge
    8 0 2 f_abs_fl
    9 0 2 f_countdown
end reactions
begin groups
    1 Tobs 1
end groups
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)
    assert sched.root_on_t == ()
    assert all(s.form in ("closed", "periodic") for s in sched.switches)

    ev = sched.evaluate(model, 0.0, 55.0)
    by_owner: dict[str, list[float]] = {}
    for c in ev.crossings:
        owner = sched.by_switch[c.switch_id].owner
        by_owner.setdefault(owner, []).append(c.time)

    # Countdown clock: T(t) = 15 - 2*t crosses c=5 at t = 5.0
    assert by_owner["f_countdown"] == pytest.approx([5.0], abs=1e-15)
    cd = [c for c in ev.crossings if sched.by_switch[c.switch_id].owner == "f_countdown"][0]
    assert cd.total_derivs["T0"] == pytest.approx(0.5, abs=1e-15)
    assert cd.total_derivs["c"] == pytest.approx(-0.5, abs=1e-15)
    assert cd.total_derivs["kc"] == pytest.approx(-2.5, abs=1e-15)

    # Pure floor thresholds: compare switch of floor(t/24)==1 -> [24, 48);
    # compare switch of floor(t/24)>=2 -> [48] (inner floor steps at 24, 48).
    fl_eq_cmp = [
        c.time
        for c in ev.crossings
        if sched.by_switch[c.switch_id].owner == "f_fl_eq"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    fl_ge_cmp = [
        c.time
        for c in ev.crossings
        if sched.by_switch[c.switch_id].owner == "f_fl_ge"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert fl_eq_cmp == pytest.approx([24.0, 48.0], abs=1e-14)
    assert fl_ge_cmp == pytest.approx([48.0], abs=1e-14)

    # Drifting floor: cell 0 duty=6.3, cell 1 duty=24+6.3+1.5=31.8, cell 2 duty=48+6.3+3=57.3
    assert any(abs(t - 6.3) < 1e-13 for t in by_owner["f_drift"])
    assert any(abs(t - 31.8) < 1e-13 for t in by_owner["f_drift"])

    # floor(abs(t - 5.3)/2): steps at 1.3, 3.3, 7.3, 9.3, ...
    for expected in (1.3, 3.3, 7.3, 9.3):
        assert any(abs(t - expected) < 1e-13 for t in by_owner["f_abs_fl"])

    # Nested floor: floor(floor(t + 3.3)/24) steps at t = 20.7, 44.7
    assert any(abs(t - 20.7) < 1e-13 for t in by_owner["f_nested"])
    assert any(abs(t - 44.7) < 1e-13 for t in by_owner["f_nested"])

    _fd_check(model, sched, 0.0, 34.5, ["phi", "b", "incr", "t0", "kc", "T0", "c"])


def test_over_budget_periodic_schedule() -> None:
    """High-frequency periodic switches emit OverBudget when capped."""
    net = """\
begin parameters
    1 w 100.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 fast() if(sin(w*time()) > 0, 1, 0)
end functions
begin reactions
    1 0 1 fast
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    ev = sched.evaluate(model, 0.0, 100.0, stop_budget=10)
    assert len(ev.over_budget) == 1
    assert ev.over_budget[0].switch_id == 0
    assert ev.over_budget[0].estimated_count > 10


def test_deep_expression_nesting_no_recursion_error() -> None:
    """Deeply nested expressions (> 400 levels) schedule and differentiate
    iteratively without hitting Python's recursion limit."""
    expr = "time()"
    for _ in range(450):
        expr = f"(1 + {expr}) - 1"
    text = ModelText(
        functions=(("deep", f"if({expr} > c, 1, 0)"),),
        parameters=(("c", ""),),
        observables=(),
        species=("X()",),
        reactions=(Reaction((), (0,), "functional", ("deep",)),),
        events=(),
        tables=(),
    )
    sched = build_schedule(text)
    assert sched.by_switch[0].form == "closed"
    assert to_exprtk(sched.by_switch[0].terms[0].time) == "c"


def test_oracle_positive_control_catches_doctored_schedule() -> None:
    """Positive control: mutating a crossing time or derivative is caught by
    the oracle's stop-time and sensitivity checks."""
    repo = Path(__file__).resolve().parents[2]
    oracle_dir = str(repo / "parity_checks" / "crossing_schedule")
    if oracle_dir not in sys.path:
        sys.path.insert(0, oracle_dir)
    import dataclasses  # noqa: PLC0415
    from types import MappingProxyType  # noqa: PLC0415

    import oracle  # noqa: PLC0415

    net = """\
begin parameters
    1 c 5.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 gate() if(time() > c, 1, 0)
end functions
begin reactions
    1 0 1 gate
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    ev = sched.evaluate(model, 0.0, 10.0)
    today = oracle._today_stops(model, 0.0, 10.0)
    sens_today = oracle._today_sens(model, 0.0, 10.0, [])

    # Undoctored passes cleanly
    cmp_ok = oracle._compare_times(sched, ev, today, 0.0, 10.0)
    assert cmp_ok["exact_match"] == 1
    assert not cmp_ok["missing"]
    sens_ok = oracle._compare_sens(sched, ev, sens_today, [], model=model, t_start=0.0)
    assert sens_ok["checked"] == 1
    assert not sens_ok["mismatches"]

    # Doctor crossing time by 1e-6 -> caught as missing stop
    bad_t_ev = dataclasses.replace(
        ev,
        crossings=(dataclasses.replace(ev.crossings[0], time=ev.crossings[0].time + 1e-6),),
    )
    cmp_bad = oracle._compare_times(sched, bad_t_ev, today, 0.0, 10.0)
    assert len(cmp_bad["missing"]) == 1

    # Doctor derivative by 1e-4 -> caught as sensitivity mismatch
    bad_d_ev = dataclasses.replace(
        ev,
        crossings=(
            dataclasses.replace(
                ev.crossings[0],
                total_derivs=MappingProxyType({"c": 1.0001}),
            ),
        ),
    )
    sens_bad = oracle._compare_sens(sched, bad_d_ev, sens_today, [], model=model, t_start=0.0)
    assert len(sens_bad["mismatches"]) == 1


# ─── Round 1 review regression tests ─────────────────────────────────────────


def test_floor_inequality_negation_and_signed_factor() -> None:
    """Round 1 #1: stripping Neg or negative factor must flip holds on floor inequalities."""
    net = """\
begin parameters
    1 k 2.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_le() if(floor(time()) <= 0, 1, 0)
    2 f_lt() if(floor(time()) < 0, 1, 0)
    3 f_signed() if((-k) * (floor(time()) - 2) >= 0, 1, 0)
end functions
begin reactions
    1 0 1 f_le
    2 0 1 f_lt
    3 0 1 f_signed
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, -2.0, 5.0)
    cmp_by_owner: dict[str, list[float]] = {}
    for c in ev.crossings:
        sw = sched.by_switch[c.switch_id]
        if sw.construct == "compare":
            cmp_by_owner.setdefault(sw.owner, []).append(c.time)
    # floor(t) <= 0 flips from TRUE to FALSE at t = 1.0
    assert cmp_by_owner["f_le"] == pytest.approx([1.0], abs=1e-14)
    # floor(t) < 0 flips from TRUE to FALSE at t = 0.0
    assert cmp_by_owner["f_lt"] == pytest.approx([0.0], abs=1e-14)
    # (-k)*(floor(t) - 2) >= 0 (with k > 0) <=> floor(t) <= 2 -> flips at t = 3.0
    assert cmp_by_owner["f_signed"] == pytest.approx([3.0], abs=1e-14)


def test_peel_solve_time_guarded_periodic_and_negative_unit_power() -> None:
    """Round 1 #2 & #8: _peel_solve splits time guards out of PeriodicFamily.guard
    and handles x^(-1) = target for negative targets."""
    net = """\
begin parameters
    1 c 2.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_peel() if(if(time() > 1, exp(sin(time())) - c, -1) > 0, 1, 0)
    2 f_inv() if(sin(time())^(-1) < -c, 1, 0)
end functions
begin reactions
    1 0 1 f_peel
    2 0 1 f_inv
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 10.0)
    by_owner: dict[str, list[float]] = {}
    for c in ev.crossings:
        by_owner.setdefault(sched.by_switch[c.switch_id].owner, []).append(c.time)
    # sin(t) = log(2) for t > 1: pi - asin(log(2)) ~ 2.375, 2*pi + asin(log(2)) ~ 7.049, ...
    a = math.asin(math.log(2.0))
    assert any(abs(t - (math.pi - a)) < 1e-12 for t in by_owner["f_peel"])
    assert any(abs(t - (2 * math.pi + a)) < 1e-12 for t in by_owner["f_peel"])
    assert not any(abs(t - a) < 1e-6 for t in by_owner["f_peel"])
    # sin(t)^(-1) < -2 => sin(t) = -0.5 at 7pi/6, 11pi/6, 19pi/6
    for target_t in (7 * math.pi / 6, 11 * math.pi / 6, 19 * math.pi / 6):
        assert any(abs(t - target_t) < 1e-12 for t in by_owner["f_inv"])


def test_drifting_floor_wrap_guard_and_nested_floor_ceil_negative() -> None:
    """Round 1 #3 & #4: drifting floor wrap guard checks actual side-limit flip
    (catching t=288 and rejecting spurious t=24); NestedFloorFamily handles
    inner_ceil and negative outer_period."""
    net = """\
begin parameters
    1 b 6.3
    2 incr 1.5
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_drift() if(time() <= 24*floor(time()/24) + b + incr*floor(time()/24), 1, 0)
    2 f_no_flip() if(time() - 5*floor(time()/24) - 25 > 0, 1, 0)
    3 f_in_ceil() floor(ceil(time()) / 3)
    4 f_neg_op() floor(-floor(time()) / 3)
end functions
begin reactions
    1 0 1 f_drift
    2 0 1 f_no_flip
    3 0 1 f_in_ceil
    4 0 1 f_neg_op
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 300.0)
    cmp_drift = [
        c.time
        for c in ev.crossings
        if sched.by_switch[c.switch_id].owner == "f_drift"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    # At t=288 (k=12), residual jumps from -1.2 to +24.3 -> real flip at 288.0!
    assert any(abs(t - 288.0) < 1e-12 for t in cmp_drift)

    cmp_no_flip = [
        c.time
        for c in ev.crossings
        if sched.by_switch[c.switch_id].owner == "f_no_flip"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    # At t=24, residual jumps from -1 to -6 (no sign change -> must NOT include 24.0!)
    assert not any(abs(t - 24.0) < 1e-12 for t in cmp_no_flip)

    ev10 = sched.evaluate(model, 0.0, 10.0)
    in_ceil_t = [
        c.time
        for c in ev10.crossings
        if sched.by_switch[c.switch_id].owner == "f_in_ceil"
        and sched.by_switch[c.switch_id].construct == "floor"
    ]
    assert in_ceil_t == pytest.approx([2.0, 5.0, 8.0], abs=1e-14)

    neg_op_t = [
        c.time
        for c in ev10.crossings
        if sched.by_switch[c.switch_id].owner == "f_neg_op"
        and sched.by_switch[c.switch_id].construct == "floor"
        and sched.by_switch[c.switch_id].nested_floor
    ]
    assert neg_op_t == pytest.approx([1.0, 4.0, 7.0, 10.0], abs=1e-14)


def test_table_in_comparison_and_tgamma_fallback_to_root_on_t() -> None:
    """Round 1 #5 & #6: comparisons reading a table function or undifferentiable
    built-in (tgamma) fall back to root_on_t instead of constant/wrong numerical."""
    net = """\
begin parameters
    1 c 3.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 tbl() tfun([0, 2, 4, 6], [0, 10, -10, 0], time, method=>"linear")
    2 f_tbl() if(tbl > c, 1, 0)
    3 f_tbl_add() if(time() + tbl > 4, 1, 0)
    4 f_gamma() if(time() + tgamma(time() + 0.1) > 5, 1, 0)
end functions
begin reactions
    1 0 1 f_tbl
    2 0 1 f_tbl_add
    3 0 1 f_gamma
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    by_owner = {s.owner: s for s in sched.switches if s.construct == "compare"}
    assert by_owner["f_tbl"].form == "root_on_t"
    assert by_owner["f_tbl_add"].form == "root_on_t"
    assert by_owner["f_gamma"].form == "root_on_t"


def test_sbml_initial_amount_concentration_volume_ic_deriv() -> None:
    """Round 1 #7: SBML initialAmount with hasOnlySubstanceUnits=false (stored = A/V,
    obs = stored) gives exact dt*/dV = 10.0 matching central FD."""
    sbml = """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments>
      <compartment id="V" spatialDimensions="3" size="2" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="T" compartment="V" initialAmount="4" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
      <species id="X" compartment="V" initialConcentration="0" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="kc" value="1" constant="true"/>
      <parameter id="c" value="10" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="R0" reversible="false">
        <listOfProducts>
          <speciesReference species="T" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>kc</ci></math></kineticLaw>
      </reaction>
      <reaction id="R1" reversible="false">
        <listOfProducts>
          <speciesReference species="X" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <piecewise>
              <piece><cn>1</cn><apply><gt/><ci>T</ci><ci>c</ci></apply></piece>
              <otherwise><cn>0</cn></otherwise>
            </piecewise>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
    model = bngsim.Model.from_sbml_string(sbml)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    # T(t) = 4/V + (kc/V)*t = c => t*(V) = (c*V - 4)/kc = 16.0, dt*/dV = c/kc = 10.0!
    ev = sched.evaluate(model, 0.0, 50.0)
    assert len(ev.crossings) == 1
    assert ev.crossings[0].time == pytest.approx(16.0, abs=1e-14)
    assert ev.crossings[0].total_derivs["V"] == pytest.approx(10.0, abs=1e-13)
    assert ev.crossings[0].total_derivs["kc"] == pytest.approx(-16.0, abs=1e-13)
    assert ev.crossings[0].total_derivs["c"] == pytest.approx(2.0, abs=1e-13)


def test_poles_domain_edges_piecewise_jump_and_touch_semantics() -> None:
    """Round 1 #9, #10, and Moderate #1/#4: power domain edge (t-3)^0.5, rational
    poles, tan poles, piecewise jump across zero, (t-2)*(t-2) and abs(t-5) touch,
    empty interval t_end <= t_start, and tiny subnormal period overflow."""
    net = """\
begin parameters
    1 eps 1e-310
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_pow() if((time() - 3)^0.5 + time() - 5 > 0, 1, 0)
    2 f_pole1() if(1 / (time() - 5) > 0, 1, 0)
    3 f_pole2() if(1 / (time() - 5) > 1, 1, 0)
    4 f_tan() if(tan(time()) > 1, 1, 0)
    5 f_sq() if((time() - 2) * (time() - 2) > 0, 1, 0)
    6 f_abs() if(abs(time() - 5) > 0, 1, 0)
    7 f_tiny() if(sin(time() / eps) > 0, 1, 0)
end functions
begin reactions
    1 0 1 f_pow
    2 0 1 f_pole1
    3 0 1 f_pole2
    4 0 1 f_tan
    5 0 1 f_sq
    6 0 1 f_abs
    7 0 1 f_tiny
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    # Empty interval returns cleanly with no crossings, pulses, or over_budget
    ev_empty = sched.evaluate(model, 5.0, 5.0)
    assert ev_empty.crossings == ()
    assert ev_empty.pulses == ()
    assert ev_empty.over_budget == ()

    ev = sched.evaluate(model, 0.0, 10.0)
    by_owner: dict[str, list[float]] = {}
    for c in ev.crossings:
        by_owner.setdefault(sched.by_switch[c.switch_id].owner, []).append(c.time)

    # (t - 3)^0.5 + t - 5 = 0 => t = 4.0, and the edge at 3.0 the power is a number from
    assert sorted(by_owner["f_pow"]) == pytest.approx([3.0, 4.0], abs=1e-13)
    # 1/(t - 5) > 0 flips at pole t = 5.0
    assert by_owner["f_pole1"] == pytest.approx([5.0], abs=1e-14)
    # 1/(t - 5) > 1 flips at pole t = 5.0 and root t = 6.0
    assert sorted(by_owner["f_pole2"]) == pytest.approx([5.0, 6.0], abs=1e-14)
    # tan(t) > 1 flips at pi/4 + k*pi AND at poles pi/2 + k*pi
    assert any(abs(t - math.pi / 4) < 1e-12 for t in by_owner["f_tan"])
    assert any(abs(t - math.pi / 2) < 1e-12 for t in by_owner["f_tan"])
    # (t - 2)*(t - 2) > 0 and abs(t - 5) > 0 (compare switch) are touches ->
    # excluded when include_touches=False
    assert "f_sq" not in by_owner
    abs_cmp = [
        c
        for c in ev.crossings
        if sched.by_switch[c.switch_id].owner == "f_abs"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert abs_cmp == []
    ev_t = sched.evaluate(model, 0.0, 10.0, include_touches=True)
    sq_t = [c for c in ev_t.crossings if sched.by_switch[c.switch_id].owner == "f_sq"]
    assert len(sq_t) == 1 and sq_t[0].time == pytest.approx(2.0) and sq_t[0].touch
    abs_cmp_t = [
        c
        for c in ev_t.crossings
        if sched.by_switch[c.switch_id].owner == "f_abs"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert len(abs_cmp_t) == 1 and abs_cmp_t[0].time == pytest.approx(5.0) and abs_cmp_t[0].touch
    # Tiny subnormal period -> OverBudget (not OverflowError!)
    assert any(sched.by_switch[ob.switch_id].owner == "f_tiny" for ob in ev.over_budget)

    # Piecewise jump across zero inside an event trigger
    ant = """\
species X = 0
f := piecewise(time - 2, time > 5, time - 8)
E1: at (f > 0): X = 1
"""
    m_pw = _load_antimony(ant)
    s_pw = crossing_schedule(m_pw)
    _assert_both_emitters(m_pw, s_pw)
    ev_pw = s_pw.evaluate(m_pw, 0.0, 10.0)
    e1_cross = [c.time for c in ev_pw.crossings if c.where == "event trigger"]
    assert e1_cross == pytest.approx([5.0], abs=1e-14)


def test_deep_product_and_mul_cancel_no_recursion_error() -> None:
    """Round 1 Moderate #2: >1000-deep products and divisions do not hit RecursionError."""
    prod_expr = "time() - 1"
    for _ in range(1100):
        prod_expr = f"({prod_expr}) * 2"
    add_expr = "time()"
    for _ in range(1100):
        add_expr = f"({add_expr} + 0)"
    text = ModelText(
        functions=(
            ("f_prod", f"if({prod_expr} > 0, 1, 0)"),
            ("f_div", f"if(({add_expr}) / (w / 2) - 1 > 0, 1, 0)"),
        ),
        parameters=(("w", ""),),
        observables=(),
        species=("X()",),
        reactions=(
            Reaction((), (0,), "functional", ("f_prod",)),
            Reaction((), (0,), "functional", ("f_div",)),
        ),
        events=(),
        tables=(),
    )
    sched = build_schedule(text)
    assert sched.by_switch[0].form == "closed"
    assert sched.by_switch[1].form == "closed"


# ─── Round 2 review regression tests ─────────────────────────────────────────


def test_round2_time_guards_preserved_on_peel_and_floor_terms() -> None:
    """Round 2 #1: _peel_solve and Case A floor terms preserve time guards."""
    net = """\
begin parameters
    1 c 5.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_exp_g() if(if(time() > 10, exp(time()) - c, -1) > 0, 1, 0)
    2 f_fl_g() if(if(time() > 10, floor(time()) - 2, -1) >= 0, 1, 0)
    3 f_no_flip() if(if(exp(time()) > 10, 1, 2) > 0, 1, 0)
end functions
begin reactions
    1 0 1 f_exp_g
    2 0 1 f_fl_g
    3 0 1 f_no_flip
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 20.0)
    # f_exp_g outer switch flips from -1 to exp(10)-5 > 0 at t = 10.0 ONLY (not log(5) ~ 1.609!)
    outer_exp_id = min(s.switch_id for s in sched.switches if s.owner == "f_exp_g")
    assert [c.time for c in ev.crossings if c.switch_id == outer_exp_id] == pytest.approx(
        [10.0], abs=1e-13
    )
    # f_fl_g outer switch flips from -1 to floor(10)-2 = 8 >= 0 at t = 10.0 ONLY (not t = 2.0!)
    outer_fl_id = min(s.switch_id for s in sched.switches if s.owner == "f_fl_g")
    assert [c.time for c in ev.crossings if c.switch_id == outer_fl_id] == pytest.approx(
        [10.0], abs=1e-13
    )
    # f_no_flip is always positive (>0 on both branches): only inner `exp(t) > 10` switch,
    # NOT the outer compare switch!
    outer_no_flip = [
        c.time
        for c in ev.crossings
        if sched.by_switch[c.switch_id].owner == "f_no_flip"
        and sched.by_switch[c.switch_id].switch_id
        == min(s.switch_id for s in sched.switches if s.owner == "f_no_flip")
    ]
    assert outer_no_flip == []


def test_round2_peel_poles_and_tan_square() -> None:
    """Round 2 #2: poles of a^(-odd) and a/b(t), sin(t)^(-1) > 0 without 1/0,
    and no spurious tan_pole under tan(t)^2 > 1."""
    net = """\
begin parameters
    1 c 2.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_inv_neg() if(sin(time())^(-1) < -c, 1, 0)
    2 f_inv_zero() if(sin(time())^(-1) > 0, 1, 0)
    3 f_div_exp() if(1 / (exp(time()) - 5) > 1, 1, 0)
    4 f_tan2() if(tan(time())^2 > 1, 1, 0)
end functions
begin reactions
    1 0 1 f_inv_neg
    2 0 1 f_inv_zero
    3 0 1 f_div_exp
    4 0 1 f_tan2
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev = sched.evaluate(model, 0.0, 10.0)
    by_owner: dict[str, list[float]] = {}
    for c in ev.crossings:
        by_owner.setdefault(sched.by_switch[c.switch_id].owner, []).append(c.time)

    # sin(t)^(-1) < -2 flips at roots (7pi/6, 11pi/6, 19pi/6) AND poles (pi, 2pi, 3pi)
    for t_exp in (math.pi, 7 * math.pi / 6, 11 * math.pi / 6, 2 * math.pi, 3 * math.pi):
        assert any(abs(t - t_exp) < 1e-12 for t in by_owner["f_inv_neg"])
    # sin(t)^(-1) > 0 flips at poles pi, 2pi, 3pi
    assert by_owner["f_inv_zero"] == pytest.approx([math.pi, 2 * math.pi, 3 * math.pi], abs=1e-12)
    # 1/(exp(t) - 5) > 1 flips at pole log(5) AND root log(6)
    assert sorted(by_owner["f_div_exp"]) == pytest.approx(
        [math.log(5.0), math.log(6.0)], abs=1e-12
    )
    # tan(t)^2 > 1 flips at pi/4, 3pi/4, ... and NOT at poles pi/2, 3pi/2!
    assert any(abs(t - math.pi / 4) < 1e-12 for t in by_owner["f_tan2"])
    assert any(abs(t - 3 * math.pi / 4) < 1e-12 for t in by_owner["f_tan2"])
    assert not any(abs(t - math.pi / 2) < 1e-6 for t in by_owner["f_tan2"])
    assert not any(abs(t - 3 * math.pi / 2) < 1e-6 for t in by_owner["f_tan2"])


def test_round2_sbml_amount_valued_volume_derivs() -> None:
    """Round 2 #3: hasOnlySubstanceUnits=true species give exact dt*/dV for both
    initialAmount (dt*/dV = 0) and initialConcentration (dt*/dV = -2)."""
    sbml_tmpl = """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments>
      <compartment id="V" spatialDimensions="3" size="2" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="T" compartment="V" {init_attr} hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="X" compartment="V" initialAmount="0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="kc" value="1" constant="true"/>
      <parameter id="c" value="10" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="R0" reversible="false">
        <listOfProducts>
          <speciesReference species="T" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>kc</ci></math></kineticLaw>
      </reaction>
      <reaction id="R1" reversible="false">
        <listOfProducts>
          <speciesReference species="X" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <piecewise>
              <piece><cn>1</cn><apply><gt/><ci>T</ci><ci>c</ci></apply></piece>
              <otherwise><cn>0</cn></otherwise>
            </piecewise>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
    # Case 1: initialAmount="4", hasOnlySubstanceUnits="true": T(t) = 4 + t => dt*/dV = 0
    m1 = bngsim.Model.from_sbml_string(sbml_tmpl.format(init_attr='initialAmount="4"'))
    s1 = crossing_schedule(m1)
    _assert_both_emitters(m1, s1)
    ev1 = s1.evaluate(m1, 0.0, 20.0)
    assert ev1.crossings[0].time == pytest.approx(6.0, abs=1e-14)
    assert ev1.crossings[0].total_derivs.get("V", 0.0) == pytest.approx(0.0, abs=1e-13)

    # Case 2: initialConcentration="2", hasOnlySubstanceUnits="true": T(t) = 2*V + t => dt*/dV = -2
    m2 = bngsim.Model.from_sbml_string(sbml_tmpl.format(init_attr='initialConcentration="2"'))
    s2 = crossing_schedule(m2)
    _assert_both_emitters(m2, s2)
    ev2 = s2.evaluate(m2, 0.0, 20.0)
    assert ev2.crossings[0].time == pytest.approx(6.0, abs=1e-14)
    assert ev2.crossings[0].total_derivs.get("V", 0.0) == pytest.approx(-2.0, abs=1e-13)


def test_round2_nested_tiny_op_drifting_zero_limit_nested_table_and_d11_pole() -> None:
    """Round 2 #4, #5, #6, #7: tiny |op|<1 nested floor, drifting floor g_lo==0,
    nested table-in-table, abs(if(...)) > 0, Zeno-in-if root_on_t, and D11 pole flip."""
    net = """\
begin parameters
    1 scale 1e12
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_tiny_op() floor(scale * floor(time()))
    2 f_zero_lim() if(time() + 10*floor(time()/24) - 24 >= 0, 1, 0)
    3 f_no_spurious() if(time() < 24*floor(time()/24) + 6 + 1.5*floor(time()/24), 1, 0)
    4 t1() tfun([0, 2, 4], [0, 5, 0], time, method=>"linear")
    5 t2() tfun([0, 2, 4], [0, 1, 0], t1, method=>"linear")
    6 f_abs_if() if(abs(if(time() > 5, time() - 2, time() - 8)) > 0, 1, 0)
    7 f_zeno_if() if(if(sin(1 / (5 - time())) > 0, 1, -1) > 0, 1, 0)
    8 f_d11_pole() if(1 / (time() - 5) + log((time() - 5)^2) - 10 > 0, 1, 0)
end functions
begin reactions
    1 0 1 f_tiny_op
    2 0 1 f_zero_lim
    3 0 1 f_no_spurious
    4 0 1 t2
    5 0 1 f_abs_if
    6 0 1 f_zeno_if
    7 0 1 f_d11_pole
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    # Nested table `t2` indexed by `t1` -> root_on_t
    t2_sw = [s for s in sched.switches if s.owner == "t2" and s.construct == "table"]
    assert len(t2_sw) == 1 and t2_sw[0].form == "root_on_t"
    # Zeno inside `if` -> root_on_t (NOT constant!)
    zeno_sw = [s for s in sched.switches if s.owner == "f_zeno_if" and s.construct == "compare"]
    assert any(s.form == "root_on_t" for s in zeno_sw)

    # Tiny |op| = 1e-12 nested floor finishes immediately with stops [1..10]
    ev10 = sched.evaluate(model, 0.0, 10.0)
    tiny_t = [
        c.time
        for c in ev10.crossings
        if sched.by_switch[c.switch_id].owner == "f_tiny_op"
        and sched.by_switch[c.switch_id].nested_floor
    ]
    assert tiny_t == pytest.approx([float(k) for k in range(1, 11)], abs=1e-14)

    # abs(if(t > 5, t - 2, t - 8)) > 0 outer compare must NOT emit t = 5.0
    abs_if_outer_id = min(s.switch_id for s in sched.switches if s.owner == "f_abs_if")
    assert [c.time for c in ev10.crossings if c.switch_id == abs_if_outer_id] == []

    # D11 pole sign-flip: 1/(t-5) + log((t-5)^2) - 10 > 0 flips at pole 5.0 AND root ~5.0646
    d11_t = [c.time for c in ev10.crossings if sched.by_switch[c.switch_id].owner == "f_d11_pole"]
    assert any(abs(t - 5.0) < 1e-14 for t in d11_t)
    assert any(5.05 < t < 5.08 for t in d11_t)

    # Drifting floor g_lo == 0: catches t = 24.0
    ev50 = sched.evaluate(model, 0.0, 50.0)
    zl_t = [
        c.time
        for c in ev50.crossings
        if sched.by_switch[c.switch_id].owner == "f_zero_lim"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert any(abs(t - 24.0) < 1e-12 for t in zl_t)

    # Drifting floor g_lo == 0 on no-flip side: must NOT emit t = 312.0
    ev330 = sched.evaluate(model, 300.0, 330.0)
    ns_t = [
        c.time
        for c in ev330.crossings
        if sched.by_switch[c.switch_id].owner == "f_no_spurious"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert not any(abs(t - 312.0) < 1e-9 for t in ns_t)


def test_round3_pole_flip_drifting_boundary_and_adjacent_pole_touch() -> None:
    """Round 3 regressions: pole_flip propagation (tanh/exp/a/b/atanh), drifting
    floor wrap-edge deduplication, pole adjacent to exact turning-point zero,
    and floor in denominator."""
    net = """\
begin parameters
    1 c 5.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f_tanh_pole() if(tanh(1 / (time() - c)) > 0, 1, 0)
    2 f_exp_pole() if(exp(1 / (time() - c)) - 1 > 0, 1, 0)
    3 f_no_tan_pole() if(1 / tan(time() + 0.1) - 1 > 0, 1, 0)
    4 f_tan_inv_zero() if(tan(time() + 0.1)^(-1) > 0, 1, 0)
    5 f_drift_touch() if(time() - 10 * floor(time() / 24) - 14 >= 0, 1, 0)
    6 f_drift_non_pow2() if(time() < 3 * floor(time() / 3) + 1 + 0.5 * floor(time() / 3), 1, 0)
    7 f_pole_touch() if(1 / (time() - 5) + 0.5 * ln((time() - 5)^2) - 1 > 0, 1, 0)
    8 f_fl_den() if(1 / (floor(time()) - 2) >= 0, 1, 0)
end functions
begin reactions
    1 0 1 f_tanh_pole
    2 0 1 f_exp_pole
    3 0 1 f_no_tan_pole
    4 0 1 f_tan_inv_zero
    5 0 1 f_drift_touch
    6 0 1 f_drift_non_pow2
    7 0 1 f_pole_touch
    8 0 1 f_fl_den
end reactions
"""
    model = _load_net(net)
    sched = crossing_schedule(model)
    _assert_both_emitters(model, sched)

    ev10 = sched.evaluate(model, 0.0, 10.0)
    by_owner: dict[str, list[float]] = {}
    for c in ev10.crossings:
        by_owner.setdefault(sched.by_switch[c.switch_id].owner, []).append(c.time)

    # tanh(1/(t-5)) > 0 and exp(1/(t-5)) - 1 > 0 both flip at t = 5.0
    assert by_owner["f_tanh_pole"] == pytest.approx([5.0], abs=1e-14)
    assert by_owner["f_exp_pole"] == pytest.approx([5.0], abs=1e-14)
    # 1/tan(t + 0.1) - 1 > 0 must NOT fire at pi/2 - 0.1 (where 1/tan = 0, residual = -1)
    assert not any(abs(t - (math.pi / 2 - 0.1)) < 1e-6 for t in by_owner["f_no_tan_pole"])
    # tan(t + 0.1)^(-1) > 0 flips at both zeros AND poles of tan(t + 0.1)
    assert any(abs(t - (math.pi / 2 - 0.1)) < 1e-12 for t in by_owner["f_tan_inv_zero"])
    assert any(abs(t - (math.pi - 0.1)) < 1e-12 for t in by_owner["f_tan_inv_zero"])
    # Pole at 5.0 adjacent to turning-point touch at 6.0: finds 1.4088 and 5.0, not touch 6.0
    assert any(abs(t - 5.0) < 1e-14 for t in by_owner["f_pole_touch"])
    assert not any(abs(t - 6.0) < 1e-6 for t in by_owner["f_pole_touch"])
    # floor in denominator falls back to root_on_t rather than scheduling wrong threshold
    fl_den_cmp = [s for s in sched.switches if s.owner == "f_fl_den" and s.construct == "compare"]
    assert fl_den_cmp[0].form == "root_on_t"

    # Drifting floor wrap-edge touch at t = 24 and non-power-of-2 at t = 15 must NOT fire
    ev40 = sched.evaluate(model, 0.0, 40.0)
    dt_cmp = [
        c.time
        for c in ev40.crossings
        if sched.by_switch[c.switch_id].owner == "f_drift_touch"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert not any(abs(t - 24.0) < 1e-9 for t in dt_cmp)
    np2_cmp = [
        c.time
        for c in ev40.crossings
        if sched.by_switch[c.switch_id].owner == "f_drift_non_pow2"
        and sched.by_switch[c.switch_id].construct == "compare"
    ]
    assert not any(abs(t - 15.0) < 1e-9 for t in np2_cmp)


# ─── Oracle over discontinuity suite & tracked models ────────────────────────


def test_discontinuity_suite_oracle() -> None:
    """The crossing-schedule oracle passes with zero problems over all 102
    discontinuity-suite cases (stop times, dT/dp vs compute_switch_time_sens,
    FD cross-check, C + ExprTk emitters, D7/D11 classification)."""
    repo = Path(__file__).resolve().parents[2]
    oracle_dir = str(repo / "parity_checks" / "crossing_schedule")
    if oracle_dir not in sys.path:
        sys.path.insert(0, oracle_dir)
    import oracle  # noqa: PLC0415

    assert oracle.check_suite() == 0


def test_tracked_corpus_oracle() -> None:
    """The crossing-schedule oracle passes over every tracked model in
    ``tests/data`` and ``benchmarks/models``."""
    repo = Path(__file__).resolve().parents[2]
    oracle_dir = str(repo / "parity_checks" / "crossing_schedule")
    if oracle_dir not in sys.path:
        sys.path.insert(0, oracle_dir)
    import oracle  # noqa: PLC0415

    files = oracle._collect_files(
        [str(repo / "tests" / "data"), str(repo / "benchmarks" / "models")],
        [str(repo / "tests" / "data")],
    )
    assert len(files) > 0
    for p in files:
        row = oracle._check_one_file(str(p), 0.0, 100.0)
        if row["status"] != "ok":
            continue
        assert not row["emitter_errors"], f"{row['name']}: {row['emitter_errors']}"
        assert not row["times"]["missing"], f"{row['name']}: missing {row['times']['missing']}"
        assert not row["sens"]["mismatches"], f"{row['name']}: sens {row['sens']['mismatches']}"


# ─── A clock that a table function feeds ─────────────────────────────────────

# The table is read at A_n, which no reaction changes, so B grows by 5 per unit
# of time: a clock whose rate is a table's value.
_CLOCK_FED_BY_A_TABLE = """\
begin parameters
    1 thr 7
end parameters
begin functions
    1 feed() tfun([0,200],[2,8],A_n)
    2 late() if(B_n>thr,10,0)
end functions
begin species
    1 A() 100
    2 B() 0
    3 C() 0
end species
begin reactions
    1 0 2 feed
    2 0 3 late
end reactions
begin groups
    1 A_n 1
    2 B_n 2
end groups
"""


@pytest.mark.parametrize("codegen", [False, True])
def test_a_switch_on_a_clock_a_table_feeds_is_a_root_and_lands(codegen) -> None:
    """A table has no closed form to solve, so the switch is left to a root, and the
    run lands on it: B passes 7 at t = 1.4, and C makes 10 per unit of time after."""
    model = _load_net(_CLOCK_FED_BY_A_TABLE)
    late = [s for s in crossing_schedule(model).switches if s.owner == "late"]
    assert [s.form for s in late] == ["root_on_t"]

    run = bngsim.Simulator(model, method="ode", codegen=codegen).run(
        t_span=(0, 5), n_points=6, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(run.species[-1], [100.0, 25.0, 36.0], rtol=1e-8)


def test_the_oracle_allows_a_table_in_a_clocks_rate_and_nowhere_else() -> None:
    """A clock's rate is never printed as C, so the oracle takes a table there. The
    same tree under any other label is reported, and so is anything else in a clock's
    rate that has no C, beside a table or alone."""
    oracle_dir = str(Path(__file__).resolve().parents[2] / "parity_checks" / "crossing_schedule")
    if oracle_dir not in sys.path:
        sys.path.insert(0, oracle_dir)
    import oracle  # noqa: PLC0415

    model = _load_net(_CLOCK_FED_BY_A_TABLE)
    rate = dict(crossing_schedule(model).all_trees())["clock[1].rate"]
    assert to_exprtk(rate) == "tfun_feed()"
    assert oracle._check_emitters(model, crossing_schedule(model)) == []

    def errors(label, tree):
        schedule = SimpleNamespace(all_trees=lambda: [(label, tree)])
        return [e for e in oracle._check_emitters(model, schedule) if e.startswith("to_c(")]

    (moved,) = errors("switch[0].time", rate)
    assert moved.startswith("to_c(switch[0].time): no C for 'tfun_feed'")
    for text in ("2*nowhere", "tfun_feed()*nowhere", "tfun_nowhere()"):
        (other,) = errors("clock[1].rate", parse(text))
        assert "nowhere'" in other.partition(" [")[0], other


# ─── A residual past the branch cap (SIR_v5's yearly window) ─────────────────


def _yearly_window(deep: bool, op: str = "<") -> str:
    """Z is made while ``time() <= t_start() + duration()``, the end of a
    window SIR_v5 opens once a year, its start and its length each a
    piecewise of the time: five pieces each (four-deep), or two each. The
    length turns where ``time() op t1`` does, and so on."""
    if deep:
        dur = f"if(time(){op}t1,D1,if(time(){op}t2,D2,if(time(){op}t3,D3,if(time(){op}t4,D4,D4))))"
        start = (
            "if(time()<t1,t0+dt1,if(time()<t2,t1+dt2,if(time()<t3,t2+dt3,"
            "if(time()<t4,t3+dt4,dt4))))"
        )
    else:
        dur = "if(time()<t1,D1,D2)"
        start = "if(time()<t1,t0+dt1,t1+dt2)"
    return f"""\
begin parameters
    1 t0 0
    2 t1 365
    3 t2 730
    4 t3 1096
    5 t4 1461
    6 dt1 118
    7 dt2 101
    8 dt3 132
    9 dt4 140
    10 D1 222.3
    11 D2 237.6
    12 D3 210.6
    13 D4 202.5
end parameters
begin functions
    1 duration() {dur}
    2 t_start() {start}
    3 w() if(time()<=(t_start()+duration()),1,0)
end functions
begin species
    1 Z() 0
end species
begin reactions
    1 0 1 w
end reactions
"""


def test_a_residual_past_the_branch_cap_is_a_root_not_a_partial_schedule() -> None:
    """Four-deep bounds on conditions of their own split the window's residual into
    25 branch combinations, past the cap of 16. The residual was once solved
    unsplit, as one smooth piece: the schedule gave the first time the window
    shuts, t = 340.3, and none of the jumps where the year turns nor the later
    ends, and called the switch placed, so the held engine held the window open.
    It is a root (``root_on_t``), which the held engine finds as it runs."""
    deep = crossing_schedule(_load_net(_yearly_window(deep=True, op="<=")))
    (sw,) = [s for s in deep.switches if s.owner == "w"]
    assert sw.form == "root_on_t"
    assert "branch combinations" in sw.reason
    assert sw.switch_id in deep.root_on_t


@pytest.mark.parametrize("deep", [False, True])
def test_bounds_on_the_same_conditions_split_together(deep) -> None:
    """The window's start and its length turn at the same conditions, so four-deep
    bounds have five combinations that can hold, not 25, and every crossing is placed.
    The window shuts at 340.3, opens again where the year turns at 365 (its end jumps
    to 703.6), shuts there, and so on, each year. It was refused by ``run_diffrax``,
    and the held engine had to find these times as it ran."""
    model = _load_net(_yearly_window(deep))
    sched = crossing_schedule(model)
    (sw,) = [s for s in sched.switches if s.owner == "w"]
    assert sw.form != "root_on_t"
    ev = sched.evaluate(model, 0.0, 1600.0, include_non_rhs=True)
    times = sorted(float(c.time) for c in ev.crossings if c.switch_id == sw.switch_id)
    later = [730.0, 1072.6, 1096.0, 1438.5] if deep else []
    assert times == pytest.approx([340.3, 365.0, 703.6, *later], rel=1e-12)


_ON_NUMBERS = """\
begin parameters
    1 a 2.1
    2 b 5.2
end parameters
begin functions
    1 open() time()>a
    2 w() if({cond},5,0.1)
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 w
end reactions
"""


@pytest.mark.parametrize(
    "cond, on_a, on_b",
    [
        ("(time()>a)*(time()<b)>0", 1, 1),
        ("open()*(time()<b)>0", 1, 1),
        ("(time()>a)+(time()>b)==1", 1, 1),
        ("(time()<a)==0", 1, 0),
        ("((time()>a)&&(time()<b))*2>1", 1, 1),
        ("not(time()<a)>0.5", 1, 0),
        ("max((time()>a),(time()>b))==1", 1, 0),
        ("time()*(time()>a)>b", 0, 1),
    ],
)
def test_a_condition_on_the_values_of_conditions_is_placed(cond, on_a, on_b) -> None:
    """It turns where one of them does, and moves with that one's threshold. It had no
    times of its own, so ``run_diffrax`` refused the model, and the held engine had to
    find them as it ran."""
    model = _load_net(_ON_NUMBERS.format(cond=cond))
    sched = crossing_schedule(model)
    assert not sched.root_on_t
    outer = next(s.switch_id for s in sched.switches if s.owner == "w")
    found = [c for c in sched.evaluate(model, 0.0, 8.0).crossings if c.switch_id == outer]
    want = [(2.1, {"a": 1.0})] * on_a + [(5.2, {"b": 1.0})] * on_b
    assert [(c.time, {k: v for k, v in c.total_derivs.items() if v}) for c in found] == want


def test_each_place_a_residual_may_jump_is_listed_once() -> None:
    """Whatever the other parts of the residual are. A `max` of `n` piecewise terms was split into
    every choice of their pieces to find where it jumps, 2^n of them: 381 terms to solve at
    n = 8, and a model with a handful of overlapping dose windows took minutes to set up."""
    from bngsim import _crossing_schedule as cs
    from bngsim._expr_tree import parse

    t = cs._T_VAR
    for n in (2, 4, 8, 15):
        node = parse("max(" + ", ".join(f"if({t}>{i},{i + 1},0)" for i in range(n)) + ")")
        found = [to_exprtk(g) for g, _, _, _ in cs._boundaries(node, t)]
        assert len([g for g in found if "if" not in g]) == n
        assert len(found) == len(set(found)) == n + n * (n - 1) // 2


def test_a_max_of_many_windows_is_scheduled_in_few_solves(monkeypatch) -> None:
    from bngsim import _crossing_schedule as cs

    calls = 0
    solve = cs._solve_single_branch

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return solve(*args, **kwargs)

    monkeypatch.setattr(cs, "_solve_single_branch", counted)
    solves = {}
    for n in (4, 8, 12):
        doses = ", ".join(f"piecewise({i + 1}, time > {i}, 0)" for i in range(n))
        model = bngsim.Model.from_antimony_string(
            f"species X; X = 1; k = 0.4; w := max({doses})\n"
            "J: X -> ; k*X\nR: -> X; piecewise(0.7, w >= 2, 0.1)\n"
        )
        calls = 0
        for sw in crossing_schedule(model).switches:
            assert sw.form != "root_on_t"
            assert len(sw.terms) <= n
        solves[n] = calls
        run = bngsim.Simulator(model, method="ode", switches="held").run(sample_times=[0, 1, 20])
        x1 = 0.25 + 0.75 * math.exp(-0.4)
        end = 1.75 + (x1 - 1.75) * math.exp(-0.4 * 19)
        np.testing.assert_allclose(run.species[1:, 0], [x1, end], rtol=1e-6)
    assert solves[12] < 40 * solves[4], solves


def test_reading_a_clocks_schedule_leaves_the_model_as_it_was():
    """The crossings and the rates of a clock are read at a state that is not the model's: its
    functions and its time are after as they were before, also where the read fails."""
    model = _load_antimony(
        "species c, X; c = 1; X = 0; k = 2; T = 5\n"
        "c' = k; X' = piecewise(1, c > T, 0); h := 10*c + time\n"
    )
    core, sched = model._core, crossing_schedule(model)
    core._evaluate_at(0.0, core.get_state())
    before = {n: core.get_param(n) for n in core.function_names}
    assert before["h"] == 10.0
    ev = sched.evaluate(model, 3.0, 9.0, state=[2.0, 0.0])
    assert [c.time for c in ev.crossings] == [4.5]
    assert list(sched.clock_rates(model, 3.0, [2.0, 0.0]).values()) == [2.0]
    assert {n: core.get_param(n) for n in core.function_names} == before
    assert core.current_time == 0.0
    with pytest.raises(ValueError, match="species values"):
        sched.evaluate(model, 3.0, 9.0, state=[2.0])
    with pytest.raises(TypeError):
        sched.evaluate(model, 3.0, 9.0, state=[2.0, 0.0], sens_params=1)
    assert {n: core.get_param(n) for n in core.function_names} == before


# ── A quadratic in the time, solved about its middle (#2060) ──

_WINDOWS = {
    "a square": ("((time - t0)/w)^2 < 1", 1.0),
    "a product": ("(time - t0)*(time - t0) < w*w", 1.0),
    "a fraction": ("1/(1 + ((time - t0)/w)^2) > 0.5", 1.0),
    "a pole in the middle": ("1/((time - t0)/w)^2 > 1", 1.0),
    "an exponential": ("exp(-((time - t0)/w)^2) > 0.5", math.sqrt(math.log(2.0))),
    "a power": ("(1 + ((time - t0)/w)^2)^(-2) > 0.25", 1.0),
}


@pytest.mark.parametrize("numbers", [False, True], ids=["parameters", "numbers"])
@pytest.mark.parametrize("w", [1.0, 1e-3, 1e-6, 1e-9])
@pytest.mark.parametrize("shape", sorted(_WINDOWS))
def test_a_window_written_as_a_square_is_right_at_any_width(shape, w, numbers):
    """The two edges are read off the middle of the window. Multiplied out about 0,
    ``((time - 50.123)/1e-6)^2 < 1`` lost the digits that say how wide it is: 5% of the width at
    1e-6, and below that the whole window, with no message."""
    law, half = _WINDOWS[shape]
    if numbers:
        law = law.replace("t0", "50.123").replace("w", repr(w))
    model = bngsim.Model.from_antimony_string(
        f"species X; X = 0; t0 = 50.123; w = {w!r}\n-> X; piecewise(3, {law}, 0)\n"
    )
    columns = None if numbers else ["w", "t0"]
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=columns)
    result = sim.run(sample_times=[0.0, 50.123, 100.0], rtol=1e-9, atol=1e-11)
    # The doubles near 50 are 7e-15 apart, so each edge is that far off at the least.
    np.testing.assert_allclose(
        result.species[:, 0], [0.0, 3.0 * half * w, 6.0 * half * w], rtol=1e-12, atol=5e-14
    )
    if columns:
        want = [[0.0, 0.0], [3.0 * half, -3.0], [6.0 * half, 0.0]]
        np.testing.assert_allclose(result.sensitivities[:, 0, :], want, rtol=1e-5, atol=1e-5)
