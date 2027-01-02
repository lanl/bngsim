"""Phase 3.8 (#2055 Part 2): forward-sensitivity columns on state switches and
unbracketable time switches (``root_on_t``, contract D11 (a)) in the held engine
(``Simulator(model, switches="held")``).
"""

from __future__ import annotations

import itertools
import math
import subprocess
import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import (
    SensitivityRefusedDuringRunError,
    SensitivityRefusedForParametersError,
    SimulationError,
)

TIGHT = {"rtol": 1e-10, "atol": 1e-12}


def _load_net(tmp_path: Path, body: str, name: str = "m") -> bngsim.Model:
    path = tmp_path / f"{name}.net"
    path.write_text(body)
    return bngsim.Model.from_net(str(path))


def _sim(model: bngsim.Model, **kwargs) -> bngsim.Simulator:
    return bngsim.Simulator(model, switches="held", **kwargs)


def _fd_sens(
    model_builder,
    param_name: str,
    base_val: float,
    times: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Central finite difference of plain held trajectories w.r.t. ``param_name``."""
    h = eps * max(abs(base_val), 1.0)
    m_hi = model_builder(base_val + h)
    m_lo = model_builder(base_val - h)
    y_hi = np.asarray(_sim(m_hi).run(sample_times=times, **TIGHT).species)
    y_lo = np.asarray(_sim(m_lo).run(sample_times=times, **TIGHT).species)
    return (y_hi - y_lo) / (2.0 * h)


# ── Closed-form jumps, bends, and root_on_t (codegen=False and codegen=True) ──


STEP_STATE_NET = """\
begin parameters
    1 k 0.5
    2 th 2.0
    3 k1 1.0
    4 k2 3.0
end parameters
begin functions
    1 fy() if(Xobs < th, k2, k1)
end functions
begin species
    1 X() 10.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""


def test_step_state_param_and_ic_columns_match_closed_form(tmp_path):
    """Exact saltation jump for parameter and IC sensitivities on a state jump."""
    model = _load_net(tmp_path, STEP_STATE_NET, "step_state")
    k, th, k1, k2, x0 = 0.5, 2.0, 1.0, 3.0, 10.0
    t_star = math.log(x0 / th) / k
    times = np.array([0.0, 1.0, 2.5, t_star + 0.5, 6.0])

    res = _sim(
        model,
        sensitivity_params=["k", "th", "k1", "k2"],
        sensitivity_ic=["X()", "Y()"],
    ).run(sample_times=times, **TIGHT)

    sens = np.asarray(res.sensitivities)
    ic_sens = np.asarray(res.sensitivities_ic)
    after = times > t_star
    # Y(t) = k1*t (t < t*), k1*t* + k2*(t - t*) = (k1 - k2)*t* + k2*t (t > t*)
    # t* = ln(x0 / th) / k
    dt_dk = -t_star / k
    dt_dth = -1.0 / (k * th)
    dt_dx0 = 1.0 / (k * x0)

    exact_dy_dk = np.where(after, (k1 - k2) * dt_dk, 0.0)
    exact_dy_dth = np.where(after, (k1 - k2) * dt_dth, 0.0)
    exact_dy_dk1 = np.where(after, t_star, times)
    exact_dy_dk2 = np.where(after, times - t_star, 0.0)
    exact_dy_dx0 = np.where(after, (k1 - k2) * dt_dx0, 0.0)
    exact_dy_dy0 = np.ones_like(times)

    np.testing.assert_allclose(sens[:, 1, 0], exact_dy_dk, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(sens[:, 1, 1], exact_dy_dth, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(sens[:, 1, 2], exact_dy_dk1, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(sens[:, 1, 3], exact_dy_dk2, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(ic_sens[:, 1, 0], exact_dy_dx0, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(ic_sens[:, 1, 1], exact_dy_dy0, rtol=1e-7, atol=1e-8)


def test_state_bend_has_continuous_columns(tmp_path):
    """A continuous state bend (`abs(X - th)`) carries sensitivity columns
    across the kink with s+ = s- (no spurious jump)."""
    net = """\
begin parameters
    1 k 0.5
    2 th 2.0
    3 a 1.5
end parameters
begin functions
    1 fy() a * abs(Xobs - th)
end functions
begin species
    1 X() 10.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "bend")
    k, th, a, x0 = 0.5, 2.0, 1.5, 10.0
    t_star = math.log(x0 / th) / k
    times = np.array([0.0, 1.0, t_star + 1.0, 6.0])

    res = _sim(
        model,
        sensitivity_params=["k", "th", "a"],
        sensitivity_ic=["X()"],
    ).run(sample_times=times, **TIGHT)

    # Closed form for t > t*:
    # Y(t) = a * [ int_0^{t*} (x0 e^{-ks} - th) ds + int_{t*}^t (th - x0 e^{-ks}) ds ]
    #      = a * [ (x0/k)*(1 - 2*th/x0 + e^{-kt}) + th*(t - 2*t*) ]
    # dY/dth = a * [ t - 2*t* ] (the -2/k from -2*th/k cancels -2*th*dt*/dth = +2/k!)
    sens = np.asarray(res.sensitivities)
    after = times > t_star
    exact_dy_dth = np.where(after, a * (times - 2.0 * t_star), -a * times)
    np.testing.assert_allclose(sens[:, 1, 1], exact_dy_dth, rtol=1e-7, atol=1e-8)

    # Check dY/dk against central FD
    def _build(kv: float) -> bngsim.Model:
        m = _load_net(tmp_path, net, f"bend_fd_{kv}")
        m.set_param("k", kv)
        return m

    fd_k = _fd_sens(_build, "k", k, times)
    np.testing.assert_allclose(sens[:, 1, 0], fd_k[:, 1], rtol=1e-5, atol=1e-6)


def test_quasi_time_root_on_t_columns_match_fd(tmp_path):
    """Unbracketable time switch (`root_on_t`, contract D11(a)): saltation
    jumps for parameters appearing inside the time residual match FD."""
    net = """\
begin parameters
    1 w 1.0
    2 c 0.8
    3 k1 2.5
end parameters
begin functions
    1 fy() if(sin(w*time()) + sin(1.4142135623730951*w*time()) > c, k1, 0)
end functions
begin species
    1 Y() 0.0
end species
begin reactions
    1 0 1 fy
end reactions
"""
    model = _load_net(tmp_path, net, "quasi")
    times = np.linspace(0.0, 8.0, 9)
    res = _sim(model, sensitivity_params=["w", "c", "k1"]).run(sample_times=times, **TIGHT)
    sens = np.asarray(res.sensitivities)

    for idx, (pname, base) in enumerate([("w", 1.0), ("c", 0.8), ("k1", 2.5)]):

        def _build(v: float, _p: str = pname) -> bngsim.Model:
            m = _load_net(tmp_path, net, f"quasi_fd_{_p}_{v}")
            m.set_param(_p, v)
            return m

        fd = _fd_sens(_build, pname, base, times)
        np.testing.assert_allclose(sens[:, 0, idx], fd[:, 0], rtol=1e-5, atol=1e-6)


def test_floor_and_mod_state_columns_match_fd(tmp_path):
    """Cell-bounded `floor(X)` and `X % 1 < 0.5` state switches carry exact
    saltation jumps across integer and cascaded half-integer crossings."""
    floor_net = """\
begin parameters
    1 k 0.2
    2 ky 1.5
end parameters
begin functions
    1 fy() ky * floor(Xobs)
end functions
begin species
    1 X() 5.3
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    m_fl = _load_net(tmp_path, floor_net, "floor_state")
    times = np.linspace(0.0, 6.0, 7)
    res_fl = _sim(m_fl, sensitivity_params=["k", "ky"], sensitivity_ic=["X()"]).run(
        sample_times=times, **TIGHT
    )

    def _build_fl_k(kv: float) -> bngsim.Model:
        m = _load_net(tmp_path, floor_net, f"floor_fd_{kv}")
        m.set_param("k", kv)
        return m

    fd_fl_k = _fd_sens(_build_fl_k, "k", 0.2, times)
    np.testing.assert_allclose(
        np.asarray(res_fl.sensitivities)[:, 1, 0], fd_fl_k[:, 1], rtol=1e-5, atol=1e-6
    )

    mod_net = """\
begin parameters
    1 k 0.2
    2 ky 1.5
end parameters
begin functions
    1 fy() if(Xobs % 1 < 0.5, ky, 0)
end functions
begin species
    1 X() 5.3
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, mod_net, "mod_state")
    times = np.linspace(0.0, 6.0, 7)
    res = _sim(model, sensitivity_params=["k", "ky"], sensitivity_ic=["X()"]).run(
        sample_times=times, **TIGHT
    )
    sens = np.asarray(res.sensitivities)

    def _build_k(kv: float) -> bngsim.Model:
        m = _load_net(tmp_path, mod_net, f"mod_fd_{kv}")
        m.set_param("k", kv)
        return m

    fd_k = _fd_sens(_build_k, "k", 0.2, times)
    np.testing.assert_allclose(sens[:, 1, 0], fd_k[:, 1], rtol=1e-5, atol=1e-6)

    # Check dY/dX0 against FD on initial concentration
    h = 1e-6
    m_hi = _load_net(tmp_path, mod_net, "mod_ic_hi")
    m_hi.set_concentration("X()", 5.3 + h)
    m_lo = _load_net(tmp_path, mod_net, "mod_ic_lo")
    m_lo.set_concentration("X()", 5.3 - h)
    y_hi = np.asarray(_sim(m_hi).run(sample_times=times, **TIGHT).species)
    y_lo = np.asarray(_sim(m_lo).run(sample_times=times, **TIGHT).species)
    fd_x0 = (y_hi - y_lo) / (2.0 * h)
    np.testing.assert_allclose(
        np.asarray(res.sensitivities_ic)[:, 1, 0], fd_x0[:, 1], rtol=1e-5, atol=1e-6
    )


def test_band_window_step_screen_columns(tmp_path):
    """D14 step screen catches narrow double crossings inside one CVODES step
    and delivers both saltation jumps to sensitivity columns."""
    net = """\
begin parameters
    1 k 0.5
    2 lo 4.95
    3 hi 5.05
    4 ky 2.0
end parameters
begin functions
    1 fy() if(Xobs > lo && Xobs < hi, ky, 0)
end functions
begin species
    1 X() 10.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "band")
    k, lo, hi, ky, x0 = 0.5, 4.95, 5.05, 2.0, 10.0
    t_enter = math.log(x0 / hi) / k
    t_exit = math.log(x0 / lo) / k
    # Coarse output grid forces CVODES to step across the narrow window
    times = np.array([0.0, 5.0])
    res = _sim(model, sensitivity_params=["lo", "hi", "k"]).run(sample_times=times, **TIGHT)
    sens = np.asarray(res.sensitivities)
    # Y(5) = ky * (t_exit - t_enter) = (ky / k) * ln(hi / lo)
    np.testing.assert_allclose(res.species[1, 1], ky * (t_exit - t_enter), rtol=1e-7)
    np.testing.assert_allclose(sens[1, 1, 0], -ky / (k * lo), rtol=1e-6)
    np.testing.assert_allclose(sens[1, 1, 1], ky / (k * hi), rtol=1e-6)
    np.testing.assert_allclose(sens[1, 1, 2], -(ky / (k * k)) * math.log(hi / lo), rtol=1e-6)


# ── Grazing jumps and cubic touch (#2055 comment 2 items 1 & 3) ──────────────


def test_grazing_jump_refuses_moving_column_and_answers_nonmoving_column(tmp_path):
    """At an exact quadratic graze g(t) = (t - t*)^2 of a jumping surface, a
    column that moves the graze is refused while a non-moving column is
    answered."""
    net = """\
begin parameters
    1 c 1.0
    2 k1 2.0
    3 one 1.0
end parameters
begin functions
    1 fy() if((Xobs - c)^2 > 0, k1, 0)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 one
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "graze")
    # Non-moving column k1 is answered
    res = _sim(model, sensitivity_params=["k1"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], 2.0, rtol=1e-7)

    # Moving column c (shifts the graze threshold) is refused
    with pytest.raises((SensitivityRefusedForParametersError, SensitivityRefusedDuringRunError)):
        _sim(model, sensitivity_params=["c"]).run(
            sample_times=np.array([0.0, 2.0]), start="initial", **TIGHT
        )


def test_cubic_touch_jump_refuses_moving_column_and_answers_nonmoving_column(tmp_path):
    """A cubic touch g(t, p) = (X - 1)^3 + p at p = 0 crosses 0 with g_x = 0
    and g_t = 0 without cancellation (#2055 comment 2 item 3), so t*(p) = 1 - p^(1/3)
    has no derivative at p = 0. Moving columns on a jump must be refused;
    non-moving columns and cubic bends are answered."""
    jump_net = """\
begin parameters
    1 p 0.0
    2 k1 1.0
    3 k2 3.0
    4 one 1.0
end parameters
begin functions
    1 fy() if((Xobs - 1)^3 + p > 0, k2, k1)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 one
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, jump_net, "cubic_jump")
    # Non-moving column k2: Y(2) = k1*1 + k2*1, so dY/dk2 = 1.0
    res = _sim(model, sensitivity_params=["k2"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], 1.0, rtol=1e-6)

    # Moving column p: g_p = 1 != 0 while gdot = 3*(X - 1)^2 vanishes at X = 1,
    # so dt*/dp diverges; the curvature/cubic-touch probe refuses p.
    with pytest.raises((SensitivityRefusedForParametersError, SensitivityRefusedDuringRunError)):
        _sim(model, sensitivity_params=["p"]).run(
            sample_times=np.array([0.0, 2.0]), start="initial", **TIGHT
        )

    # A cubic bend is C^2 smooth at X = c (no jump), so moving columns succeed.
    bend_net = """\
begin parameters
    1 c 1.0
    2 k2 2.0
    3 one 1.0
end parameters
begin functions
    1 fy() k2 * max(0, (Xobs - c)^3)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 one
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    m_bend = _load_net(tmp_path, bend_net, "cubic_bend")
    res_b = _sim(m_bend, sensitivity_params=["c"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)
    # Y(2) = k2 * (2 - c)^4 / 4 => dY/dc = -k2 * (2 - c)^3 = -2.0
    np.testing.assert_allclose(res_b.sensitivities[1, 1, 0], -2.0, rtol=1e-6)


# ── Start on surface (G9 / D13) and D16 joint corner ─────────────────────────


SURFACE_START_NET = """\
begin parameters
    1 x0 1.0
    2 th 1.0
    3 a 2.0
    4 b 1.0
    5 k0 1.0
    6 k1 3.0
end parameters
begin functions
    1 fx() if(Xobs > th, a, b)
    2 fy() if(Xobs > th, k1, k0)
end functions
begin species
    1 X() x0
    2 Y() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""


@pytest.mark.parametrize(
    ("a_val", "b_val", "expected_branch", "border_param"),
    [
        (2.0, 1.0, 1, None),  # cross into O (>)
        (-2.0, -1.0, 0, None),  # stay on W (<=)
        (0.0, 1.0, 1, "a"),  # park_o: a = 0 border
        (-1.0, 0.0, 0, "b"),  # park_w: b = 0 border
        (1.0, 0.0, 0, "b"),  # D13 border: b = 0 between cross to O and park_w
    ],
    ids=["cross_o", "stay_w", "park_o_border", "park_w_border", "d13_b_border"],
)
def test_surface_start_column_refusals_and_branch_values(
    tmp_path, a_val, b_val, expected_branch, border_param
):
    """At t0 on a jumping surface (G9/D13), non-moving columns return the
    active branch's derivative, off-surface movers (x0, th) are refused, and
    kind-border parameters (a=0 at park_o, b=0 at park_w) are refused."""
    model = _load_net(tmp_path, SURFACE_START_NET, f"sstart_{a_val}_{b_val}")
    model.set_param("a", a_val)
    model.set_param("b", b_val)
    times = np.array([0.0, 2.0])

    res = _sim(model, sensitivity_params=["k0", "k1"]).run(sample_times=times, **TIGHT)
    if expected_branch == 1:
        np.testing.assert_allclose(res.sensitivities[1, 1, 0], 0.0, atol=1e-9)
        np.testing.assert_allclose(res.sensitivities[1, 1, 1], 2.0, rtol=1e-7)
    else:
        np.testing.assert_allclose(res.sensitivities[1, 1, 0], 2.0, rtol=1e-7)
        np.testing.assert_allclose(res.sensitivities[1, 1, 1], 0.0, atol=1e-9)

    for mover in ("x0", "th"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _sim(model, sensitivity_params=[mover]).run(
                sample_times=times, start="initial", **TIGHT
            )

    # Initial-condition sensitivity on X() moves the state off the surface (refused),
    # while Y() does not (dY/dY0 = 1).
    with pytest.raises(SensitivityRefusedForParametersError):
        _sim(model, sensitivity_ic=["X()"]).run(sample_times=times, start="initial", **TIGHT)
    res_ic_y = _sim(model, sensitivity_ic=["Y()"]).run(
        sample_times=times, start="initial", **TIGHT
    )
    np.testing.assert_allclose(res_ic_y.sensitivities_ic[1, 1, 0], 1.0, rtol=1e-7)

    if border_param is not None:
        with pytest.raises(SensitivityRefusedForParametersError):
            _sim(model, sensitivity_params=[border_param]).run(
                sample_times=times, start="initial", **TIGHT
            )


def test_joint_corner_d16_raises_branch_not_unique_with_columns(tmp_path):
    """D16: a joint corner with two valid branch assignments raises
    `solver.branch_not_unique` with sensitivity columns just as in plain runs."""
    net = """\
begin parameters
    1 c1 1.0
    2 c2 1.0
    3 p -1.0
    4 q -1.0
end parameters
begin functions
    1 fx() if(Zobs > c2, p, 1)
    2 fz() if(Xobs > c1, q, 1)
end functions
begin species
    1 X() 0.0
    2 Z() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fz
end reactions
begin groups
    1 Xobs 1
    2 Zobs 2
end groups
"""
    model = _load_net(tmp_path, net, "joint_corner")
    with pytest.raises(SimulationError) as err:
        _sim(model, sensitivity_params=["p", "q"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)
    assert err.value.code == "solver.branch_not_unique"


# ── Coincident crossings, coupled SCCs, and D15 near-tie pin ─────────────────


@pytest.mark.parametrize(
    ("p_val", "q_val"),
    [(-2.0, 0.5), (2.0, -0.5), (2.0, 3.0)],
    ids=["W_O", "O_W", "both_cross"],
)
def test_joint_pair_tie_answers_pq_and_refuses_c1_c2(tmp_path, p_val, q_val):
    """At `joint_pair`'s tie (c1 == c2 = 1.0), p and q have equal tau = 0 on
    both coupled surfaces and are answered; c1 and c2 shift one surface past
    the other and are refused by name."""
    net = """\
begin parameters
    1 c1 1.0
    2 c2 1.0
    3 p 2.0
    4 q 3.0
end parameters
begin functions
    1 fx() if(Zobs > c2, p, 1)
    2 fz() if(Xobs > c1, q, 1)
end functions
begin species
    1 X() 0.0
    2 Z() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fz
end reactions
begin groups
    1 Xobs 1
    2 Zobs 2
end groups
"""
    model = _load_net(tmp_path, net, f"jp_{p_val}_{q_val}")
    model.set_param("p", p_val)
    model.set_param("q", q_val)
    times = np.array([0.0, 2.0])

    res = _sim(model, sensitivity_params=["p", "q"]).run(sample_times=times, **TIGHT)
    # Closed forms on [1, 2]:
    # (2, 3): both cross -> X(2)=1+p, Z(2)=1+q => dX/dp=1, dZ/dq=1
    # (-2, 0.5): X stays W (<=1), Z crosses O (>1) -> X(2)=1+p, Z(2)=1+1 => dX/dp=1, dZ/dq=0
    # (2, -0.5): X crosses O (>1), Z stays W (<=1) -> X(2)=1+1, Z(2)=1+q => dX/dp=0, dZ/dq=1
    if p_val > 0 and q_val > 0:
        np.testing.assert_allclose(res.sensitivities[1, 0, 0], 1.0, rtol=1e-7)
        np.testing.assert_allclose(res.sensitivities[1, 1, 1], 1.0, rtol=1e-7)
    elif p_val < 0:
        np.testing.assert_allclose(res.sensitivities[1, 0, 0], 1.0, rtol=1e-7)
        np.testing.assert_allclose(res.sensitivities[1, 1, 1], 0.0, atol=1e-8)
    else:
        np.testing.assert_allclose(res.sensitivities[1, 0, 0], 0.0, atol=1e-8)
        np.testing.assert_allclose(res.sensitivities[1, 1, 1], 1.0, rtol=1e-7)

    for col in ("c1", "c2"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _sim(model, sensitivity_params=[col]).run(sample_times=times, start="initial", **TIGHT)


STATE_TIME_AND_NET = """\
begin parameters
    1 k 0.5
    2 th 1.0
    3 thr 4.605170185988091
    4 k2 1.0
    5 k3 2.0
end parameters
begin functions
    1 fu() if(time() > thr, k2, 0)
    2 fv() if(time() > thr, 1, 0) * if(Xobs < th, k3, 0)
end functions
begin species
    1 X() 10.0
    2 U() 0.0
    3 V() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fu
    3 0 3 fv
end reactions
begin groups
    1 Xobs 1
end groups
"""


def test_state_time_and_exact_tie_refuses_order_movers_and_answers_rates(tmp_path):
    """At an exact state/time product tie (`thr == t*`), columns that move
    crossing order (`thr`, `k`, `th`) are refused; rate columns (`k2`, `k3`)
    are answered."""
    model = _load_net(tmp_path, STATE_TIME_AND_NET, "st_and_tie")
    t_star = math.log(10.0) / 0.5
    model.set_param("thr", t_star)
    times = np.array([0.0, 8.0])

    res = _sim(model, sensitivity_params=["k2", "k3"]).run(sample_times=times, **TIGHT)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], 8.0 - t_star, rtol=1e-6)
    np.testing.assert_allclose(res.sensitivities[1, 2, 1], 8.0 - t_star, rtol=1e-6)

    for col in ("thr", "k", "th"):
        with pytest.raises(SensitivityRefusedForParametersError):
            _sim(model, sensitivity_params=[col]).run(sample_times=times, start="initial", **TIGHT)


@pytest.mark.parametrize("rate", ["5*(1 - rint(X))", "5*(1 - round(X))", "if(X < 0.5, 5, 0)"])
@pytest.mark.parametrize("apart", [0.0, -1e-6, -1e-9, 1e-9, 1e-6])
def test_an_event_beside_a_fall_through_a_half_refuses_its_time(rate, apart):
    """X = exp(-t/2) falls through 0.5 at 2 ln 2, and an event doubles Y at te, beside it. dY/dte
    is 0 before the crossing and 5 after it, so a run that cannot tell which has to say so."""
    build = bngsim.ModelBuilder()
    build.add_parameter("k", 0.5)
    build.add_parameter("te", 2 * math.log(2.0) + apart)
    build.add_species("X", 1.0)
    build.add_species("Y", 1.0)
    build.add_reaction(["X"], [], rate="k")
    build.add_reaction([], ["Y"], law=rate)
    build.add_event("time() >= te", {"Y": "2*Y"})
    sim = _sim(build.build(), sensitivity_params=["te"])
    with pytest.raises(SensitivityRefusedForParametersError):
        sim.run(sample_times=[0.0, 5.0], rtol=1e-6, atol=1e-8)


def test_pin_kHeldOrderBand(tmp_path):
    """Pin ``kHeldOrderBand = 50.0`` (``src/held_engine.hpp``) from BOTH sides.

    In ``STATE_TIME_AND_NET``, X(t) = 10*exp(-0.5*t) crosses th = 1.0 at
    t* = ln(10)/0.5 with |gdot-| = k * th = 0.5. At rtol = 1e-8, atol = 1e-10:
      tol_g = 1e-8 * 1.0 + 1e-10 = 1.01e-8
      sigma_t = tol_g / |gdot-| = 2.02e-8
      band = kHeldOrderBand * sigma_t = 50 * 2.02e-8 = 1.01e-6

    With CVODES's crossing location t_num ≈ t* + 3.33e-7:
    - At dthr = +1.0e-6 (gap |thr - t_num| ≈ 6.7e-7 ≈ 33 * sigma_t < 50 * sigma_t):
      ``thr`` MUST be refused (fails if kHeldOrderBand is lowered below ~33).
    - At dthr = +2.0e-6 (gap |thr - t_num| ≈ 1.67e-6 ≈ 83 * sigma_t > 50 * sigma_t):
      ``thr`` MUST succeed and return dV/dthr = -k3 = -2.0 (fails if
      kHeldOrderBand is raised above ~83).
    """
    t_star = math.log(10.0) / 0.5
    times = np.array([0.0, 8.0])
    tol = {"rtol": 1e-8, "atol": 1e-10}

    # Inside the 50*sigma_t band -> refused
    m_in = _load_net(tmp_path, STATE_TIME_AND_NET, "pin_band_in")
    m_in.set_param("thr", t_star + 1.0e-6)
    with pytest.raises(SensitivityRefusedForParametersError):
        _sim(m_in, sensitivity_params=["thr"]).run(sample_times=times, **tol)

    # Outside the 50*sigma_t band -> answered accurately
    # Here thr > t*, so V turns on at thr and dV/dthr = -k3 = -2.0.
    m_out = _load_net(tmp_path, STATE_TIME_AND_NET, "pin_band_out")
    m_out.set_param("thr", t_star + 2.0e-6)
    res = _sim(m_out, sensitivity_params=["thr"]).run(sample_times=times, **tol)
    np.testing.assert_allclose(res.sensitivities[1, 2, 0], -2.0, rtol=1e-5)


def test_state_time_sum_exact_tie_answers_all_columns(tmp_path):
    """Additive (commuting) state + time switch at an exact tie (`thr == t*`)
    delivers all columns without false refusal (G7 / D15)."""
    net = STATE_TIME_AND_NET.replace(
        "if(time() > thr, 1, 0) * if(Xobs < th, k3, 0)",
        "if(Xobs < th, k3, 0)",
    )
    model = _load_net(tmp_path, net, "st_sum_tie")
    t_star = math.log(10.0) / 0.5
    model.set_param("thr", t_star)
    times = np.array([0.0, 8.0])

    res = _sim(model, sensitivity_params=["thr", "k", "th"]).run(sample_times=times, **TIGHT)
    sens = np.asarray(res.sensitivities)
    # U(8) = k2*(8 - thr) => dU/dthr = -k2 = -1
    # V(8) = k3*(8 - t*) => dV/dk = -k3*(-t*/k) = k3*t*/k, dV/dth = -k3*(-1/(k*th)) = k3/(k*th)
    np.testing.assert_allclose(sens[1, 1, 0], -1.0, rtol=1e-6)
    np.testing.assert_allclose(sens[1, 2, 0], 0.0, atol=1e-8)
    np.testing.assert_allclose(sens[1, 2, 1], 2.0 * t_star / 0.5, rtol=1e-6)
    np.testing.assert_allclose(sens[1, 2, 2], 2.0 / (0.5 * 1.0), rtol=1e-6)


# ── Parked cascade (parked_zero_window #1798) ────────────────────────────────


def test_parked_zero_window_second_order_exit_columns(tmp_path):
    """Issue #1798: B sits parked at 0 until A falls below q, then leaves
    second-order (B'' > 0) and flips `if(B == 0, kb, 0)`. Columns inherit
    A = q's crossing time derivative."""
    net = """\
begin parameters
    1 a 0.5
    2 q 2.0
    3 kb 1.5
    4 kp 1.0
end parameters
begin functions
    1 fb() kp * max(0, q - Aobs)
    2 fy() if(Bobs == 0, kb, 0)
end functions
begin species
    1 A() 10.0
    2 B() 0.0
    3 Y() 0.0
end species
begin reactions
    1 1 0 a
    2 0 2 fb
    3 0 3 fy
end reactions
begin groups
    1 Aobs 1
    2 Bobs 2
end groups
"""
    model = _load_net(tmp_path, net, "parked_zw")
    a, q, kb = 0.5, 2.0, 1.5
    t_star = math.log(10.0 / q) / a
    times = np.array([0.0, 1.0, t_star + 2.0, 8.0])

    res = _sim(model, sensitivity_params=["a", "q", "kb"]).run(sample_times=times, **TIGHT)
    sens = np.asarray(res.sensitivities)
    after = times > t_star
    # Y(t) = kb * min(t, t*) => after t*: dY/da = kb * (-t*/a), dY/dq = kb * (-1/(a*q))
    np.testing.assert_allclose(
        sens[:, 2, 0], np.where(after, -kb * t_star / a, 0.0), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        sens[:, 2, 1], np.where(after, -kb / (a * q), 0.0), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(sens[:, 2, 2], np.where(after, t_star, times), rtol=1e-6, atol=1e-8)


# ── Derived-parameter chain rule, pinning, and symbolic-fallback g_x / g_p ───


def test_derived_parameter_chain_rule_and_pinning_in_state_root(tmp_path):
    """A state residual reading a derived parameter `c = 2*a` chains g_p into
    `a`, detaches cleanly when `c` is pinned via `set_param('c', ...)`, and
    also supports requesting sensitivity w.r.t. `c` directly."""
    net = """\
begin parameters
    1 k 0.5
    2 a 1.0
    3 c 2*a
    4 k1 1.0
    5 k2 3.0
end parameters
begin functions
    1 fy() if(Xobs < c, k2, k1)
end functions
begin species
    1 X() 10.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "derived")
    times = np.array([0.0, 6.0])

    # Reuse the SAME Simulator across attached -> pinned -> unpinned so
    # `_refresh_schedule()` invalidation of `_tables` is exercised.
    sim = _sim(model, sensitivity_params=["a", "c"])

    # Unpinned: c = 2*a = 2.0, dt*/da = (dc/da) * (-1/(k*c)) = 2 * (-1/(0.5*2)) = -2.0
    # dY/da = (k1 - k2) * dt*/da = (-2) * (-2) = +4.0
    res_attached = sim.run(sample_times=times, start="initial", **TIGHT)
    np.testing.assert_allclose(res_attached.sensitivities[1, 1, 0], 4.0, rtol=1e-6)
    np.testing.assert_allclose(res_attached.sensitivities[1, 1, 1], 2.0, rtol=1e-6)

    # Pin c to 2.5 via set_param -> c is detached from a, so dY/da == 0
    model.set_param("c", 2.5)
    res_pinned = sim.run(sample_times=times, start="initial", **TIGHT)
    np.testing.assert_allclose(res_pinned.sensitivities[1, 1, 0], 0.0, atol=1e-8)
    # dY/dc = (k1 - k2) * (-1/(k*2.5)) = (-2) * (-0.8) = +1.6
    np.testing.assert_allclose(res_pinned.sensitivities[1, 1, 1], 1.6, rtol=1e-6)

    # Write c back to 2*a = 2.0 -> re-attached to a, so dY/da returns to +4.0
    model.set_param("c", 2.0)
    res_reattached = sim.run(sample_times=times, start="initial", **TIGHT)
    np.testing.assert_allclose(res_reattached.sensitivities[1, 1, 0], 4.0, rtol=1e-6)


def test_non_symbolic_residual_ops_use_fd_fallback_accurately(tmp_path):
    """When a residual uses an op outside the symbolic-partial table (e.g.
    `tgamma`), `!grad_complete` / `!gp_complete` fall back to central finite
    differences and still match FD of plain runs."""
    net = """\
begin parameters
    1 k 0.5
    2 a 2.5
    3 k1 1.0
    4 k2 3.0
end parameters
begin functions
    1 fy() if(tgamma(Xobs + 1) < tgamma(a + 1), k2, k1)
end functions
begin species
    1 X() 4.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "tgamma_root")
    times = np.array([0.0, 4.0])
    # tgamma(X+1) < tgamma(a+1) <=> X < a for X, a > 1
    k, a, k1, k2, x0 = 0.5, 2.5, 1.0, 3.0, 4.0
    t_star = math.log(x0 / a) / k
    res = _sim(model, sensitivity_params=["k", "a"]).run(sample_times=times, **TIGHT)
    sens = np.asarray(res.sensitivities)
    np.testing.assert_allclose(sens[1, 1, 0], (k1 - k2) * (-t_star / k), rtol=1e-5)
    np.testing.assert_allclose(sens[1, 1, 1], (k1 - k2) * (-1.0 / (k * a)), rtol=1e-5)


# ── D1(a) t_root == t_last, carry_sensitivities, round trips, D8, zero-SymPy ─


def test_root_at_t_last_delivers_jump_to_final_row(tmp_path):
    """Contract D1(a): when a state crossing lands at the final output time
    ``t_last``, the jump is delivered to the final row's sensitivity columns."""
    # Linear ramp X(t) = 2 - k*t crosses th = 1 at exact t* = (2 - th)/k = 1.0
    # with zero discretization error in CVODES.
    net = """\
begin parameters
    1 k 1.0
    2 th 1.0
    3 k1 1.0
    4 k2 3.0
end parameters
begin functions
    1 fx() -k
    2 fy() if(Xobs < th, k2, k1)
end functions
begin species
    1 X() 2.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "t_last")
    times = np.array([0.0, 1.0])
    res = _sim(model, sensitivity_params=["k", "th"]).run(sample_times=times, **TIGHT)
    sens = np.asarray(res.sensitivities)
    # t* = (2 - th)/k => dt*/dk = -1.0, dt*/dth = -1.0
    # Jump at t_last = 1.0: dY/dθ += (k1 - k2) * dt*/dθ = (-2) * (-1) = +2.0
    np.testing.assert_allclose(sens[1, 1, 0], 2.0, rtol=1e-6)
    np.testing.assert_allclose(sens[1, 1, 1], 2.0, rtol=1e-6)


def test_carry_sensitivities_across_state_switch_matches_single_run(tmp_path):
    """Two-segment ``carry_sensitivities=True`` integration across a state
    switch agrees with a single continuous run."""
    model = _load_net(tmp_path, STEP_STATE_NET, "carry")
    t_star = math.log(10.0 / 2.0) / 0.5
    t_mid = t_star - 0.5
    t_end = 6.0

    full = _sim(model, sensitivity_params=["k", "th"]).run(
        sample_times=np.array([0.0, t_mid, t_end]), **TIGHT
    )

    sim = _sim(model, sensitivity_params=["k", "th"])
    seg1 = sim.run(sample_times=np.array([0.0, t_mid]), start="initial", **TIGHT)
    seg2 = sim.run(
        sample_times=np.array([t_mid, t_end]),
        carry_sensitivities=True,
        **TIGHT,
    )
    np.testing.assert_allclose(seg1.species[-1], full.species[1], rtol=1e-7)
    np.testing.assert_allclose(seg1.sensitivities[-1], full.sensitivities[1], rtol=1e-7)
    np.testing.assert_allclose(seg2.species[-1], full.species[2], rtol=1e-7)
    np.testing.assert_allclose(seg2.sensitivities[-1], full.sensitivities[2], rtol=1e-7)


def test_round_trip_param_ic_reset_on_state_columns(tmp_path):
    """Reusing a held Simulator across ``set_param``, ``set_concentration``,
    and ``start='initial'`` produces fresh exact columns each run."""
    model = _load_net(tmp_path, STEP_STATE_NET, "rt")
    sim = _sim(model, sensitivity_params=["th"])
    times = np.array([0.0, 6.0])

    r1 = sim.run(sample_times=times, **TIGHT)
    np.testing.assert_allclose(r1.sensitivities[1, 1, 0], 2.0, rtol=1e-6)

    model.set_param("th", 4.0)
    r2 = sim.run(sample_times=times, start="initial", **TIGHT)
    # dY/dth = (-2) * (-1 / (0.5 * 4.0)) = 1.0
    np.testing.assert_allclose(r2.sensitivities[1, 1, 0], 1.0, rtol=1e-6)

    model.reset()
    model.set_param("th", 2.0)
    model.set_concentration("X()", 20.0)
    model.save_concentrations()
    r3 = sim.run(sample_times=times, start="initial", **TIGHT)
    # t* = ln(20/2)/0.5 = 4.605 < 6, dt*/dth = -1/(0.5*2) = -1, dY/dth = +2.0
    np.testing.assert_allclose(r3.sensitivities[1, 1, 0], 2.0, rtol=1e-6)
    np.testing.assert_allclose(r3.species[1, 0], 20.0 * math.exp(-3.0), rtol=1e-6)


def test_log_surface_d8_with_columns(tmp_path):
    """D8: guarded `log(X)` on a state switch evaluates smoothly on the active
    branch with sensitivity columns and never suffers spurious NaN across the
    guard threshold."""
    net = """\
begin parameters
    1 k 0.5
    2 th 1.0
    3 a 1.0
end parameters
begin functions
    1 fy() if(Xobs > th, a * log(Xobs), 0)
end functions
begin species
    1 X() 10.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "log_surf")
    times = np.array([0.0, 6.0])
    res = _sim(model, sensitivity_params=["k", "th", "a"]).run(sample_times=times, **TIGHT)
    # At X = th = 1, log(X) = 0, so this is a continuous bend:
    # Y(6) = a * int_0^{t*} (ln(10) - k*s) ds = a * (ln(10)*t* - 0.5*k*t*^2) = a * ln(10)^2 / (2*k)
    ln10 = math.log(10.0)
    np.testing.assert_allclose(res.species[1, 1], ln10**2 / (2.0 * 0.5), rtol=1e-6)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], -(ln10**2) / (2.0 * 0.5**2), rtol=1e-6)
    np.testing.assert_allclose(res.sensitivities[1, 1, 1], 0.0, atol=1e-7)
    np.testing.assert_allclose(res.sensitivities[1, 1, 2], ln10**2 / (2.0 * 0.5), rtol=1e-6)


def test_zero_sympy_imported_for_held_root_gp_planning(tmp_path):
    """Held planning (``_held_engine.HeldEngine`` and symbolic ``g_p``
    construction for state switches and ``root_on_t`` columns) never imports
    SymPy."""
    net = tmp_path / "no_sympy_cols.net"
    net.write_text(
        """\
begin parameters
    1 k 0.5
    2 th 2.0
    3 w 1.0
    4 c 0.8
    5 k1 1.0
    6 k2 3.0
end parameters
begin functions
    1 fy() if(Xobs < th, k2, k1)
    2 fz() if(sin(w*time()) + sin(1.4142135623730951*w*time()) > c, k2, 0)
end functions
begin species
    1 X() 10.0
    2 Y() 0.0
    3 Z() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
    3 0 3 fz
end reactions
begin groups
    1 Xobs 1
end groups
"""
    )
    code = f"""
import sys, bngsim
from bngsim._held_engine import HeldEngine
m = bngsim.Model.from_net({str(net)!r})
he = HeldEngine(m, "ode")
roots = he._tables.roots_for(["k", "th", "w", "c"])
assert len(roots) == 2
assert all(r.gp_complete for r in roots)
assert "sympy" not in sys.modules, "SymPy was imported during held root g_p planning"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ── Adversarial edge-case regressions (PR #2362 review fixes) ────────────────


def test_stiff_transversal_crossing_has_no_false_graze_refusal(tmp_path):
    """A stiff transversal crossing (k = 1e6, rtol = 1e-6) must not trigger a
    false near-miss graze refusal from unscaled probe step sizes."""
    net = """\
begin parameters
    1 k 1000000.0
    2 th 1.0
    3 k1 1.0
    4 k2 3.0
end parameters
begin functions
    1 fx() 0.5*k - k*Xobs
    2 fy() if(Xobs < th, k2, k1)
end functions
begin species
    1 X() 2.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "stiff_trans")
    # X(t) = 0.5 + 1.5*exp(-k*t) crosses th = 1.0 at t* = ln(3)/k
    # Y(T) = k1*t* + k2*(T - t*) => dY/dk = (k1 - k2) * (-ln(3)/k^2) = 2*ln(3)/k^2
    k = 1e6
    times = np.array([0.0, 1e-5])
    res = _sim(model, sensitivity_params=["k"]).run(sample_times=times, rtol=1e-6, atol=1e-9)
    exact_dy_dk = 2.0 * math.log(3.0) / (k * k)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], exact_dy_dk, rtol=1e-2)


def test_second_order_parked_cascade_reads_chosen_side(tmp_path):
    """When G9 Case 5 picks w_side (parked) and checks second_order_exit, it
    must evaluate the lookahead flow on w_side rather than o_side."""
    net = """\
begin parameters
    1 t_on 1.0
    2 k_w 1.0
    3 k_o 5.0
end parameters
begin functions
    1 fa() if(time() >= t_on, 1, 0)
    2 fb() if(Bobs >= 0, Aobs, -Aobs)
    3 fy() if(Bobs >= 0, k_w, k_o)
end functions
begin species
    1 A() 0.0
    2 B() 0.0
    3 Y() 0.0
end species
begin reactions
    1 0 1 fa
    2 0 2 fb
    3 0 3 fy
end reactions
begin groups
    1 Aobs 1
    2 Bobs 2
end groups
"""
    model = _load_net(tmp_path, net, "sec_order_w")
    times = np.array([0.0, 2.0])
    # On w_side (B >= 0), B' = +A => B(2) = 0.5*(2 - t_on)^2 = 0.5, dB/dt_on = -(2 - t_on) = -1,
    # and Y stays on k_w = 1 so Y(2) = 2.0, dY/dt_on = 0.0.
    res = _sim(model, sensitivity_params=["t_on"]).run(sample_times=times, **TIGHT)
    np.testing.assert_allclose(res.species[1, 1], 0.5, rtol=1e-6)
    np.testing.assert_allclose(res.species[1, 2], 2.0, rtol=1e-6)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], -1.0, rtol=1e-5)
    np.testing.assert_allclose(res.sensitivities[1, 2, 0], 0.0, atol=1e-7)


def test_same_instant_one_way_coupling_refuses_order_column(tmp_path):
    """Same-instant one-way coupling (scheduled -> state and state -> state)
    must refuse columns that shift crossing order even when f(t, x) commutes."""
    sched_state_net = """\
begin parameters
    1 t_on 1.0
    2 th 1.0
end parameters
begin functions
    1 fx() 1 + 2 * if(time() >= t_on, 1, 0)
    2 fy() if(Xobs >= th, 1, 0)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    m1 = _load_net(tmp_path, sched_state_net, "oneway_ss")
    with pytest.raises(SensitivityRefusedForParametersError):
        _sim(m1, sensitivity_params=["t_on"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)

    state_state_net = """\
begin parameters
    1 c 1.0
    2 th 1.0
    3 one 1.0
end parameters
begin functions
    1 fx() 1 + 2 * if(Zobs >= c, 1, 0)
    2 fy() if(Xobs >= th, 1, 0)
end functions
begin species
    1 Z() 0.0
    2 X() 0.0
    3 Y() 0.0
end species
begin reactions
    1 0 1 one
    2 0 2 fx
    3 0 3 fy
end reactions
begin groups
    1 Zobs 1
    2 Xobs 2
end groups
"""
    m2 = _load_net(tmp_path, state_state_net, "oneway_stst")
    with pytest.raises(SensitivityRefusedForParametersError):
        _sim(m2, sensitivity_params=["c"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)


def test_d15_multi_flip_scheduled_and_observable_only_root(tmp_path):
    """Multi-flip scheduled stops inspect every in-RHS flip for D15 separation,
    and observable-only state switches do not trigger false D15 refusals."""
    # Multi-flip scheduled stop at t = 1: flip 0 (t >= 1) has tau=0, flip 1 (t >= p) has tau=1.
    # X = 1 - exp(-t) comes to th there, as the solver has it.
    multi_net = """\
begin parameters
    1 p 1.0
    2 th 1-exp(-1)
    3 one 1.0
end parameters
begin functions
    1 fu() if(time() >= 1.0, 1, 0)
    2 fv() if(time() >= p, 1, 0) * if(Xobs >= th, 2, 0)
end functions
begin species
    1 X() 0.0
    2 U() 0.0
    3 V() 0.0
end species
begin reactions
    1 0 1 one
    2 0 2 fu
    3 0 3 fv
    4 1 0 one
end reactions
begin groups
    1 Xobs 1
end groups
"""
    m_multi = _load_net(tmp_path, multi_net, "multi_sched")
    with pytest.raises(SensitivityRefusedForParametersError):
        _sim(m_multi, sensitivity_params=["p"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)

    # Observable-only state switch (never enters RHS) near a scheduled stop must NOT refuse.
    obs_only_net = """\
begin parameters
    1 t_on 1.0
    2 th 1.0
end parameters
begin functions
    1 fx() 1 + 2 * if(time() >= t_on, 1, 0)
    2 flag() if(Xobs >= th, 1, 0)
end functions
begin species
    1 X() 0.0
end species
begin reactions
    1 0 1 fx
end reactions
begin groups
    1 Xobs 1
end groups
"""
    m_obs = _load_net(tmp_path, obs_only_net, "obs_only")
    res = _sim(m_obs, sensitivity_params=["t_on"]).run(sample_times=np.array([0.0, 2.0]), **TIGHT)
    # X(2) = 1*t_on + 3*(2 - t_on) = 6 - 2*t_on => dX/dt_on = -2
    np.testing.assert_allclose(res.sensitivities[1, 0, 0], -2.0, rtol=1e-6)


def test_gp_fallback_multi_column_derived_param_isolation(tmp_path):
    """In the `!gp_complete` FD fallback (`tgamma`), perturbing a primary
    parameter `k0` must not leak a stale derived parameter `kd = 2*k0` into
    subsequent sensitivity columns."""
    net = """\
begin parameters
    1 k 0.5
    2 k0 1.25
    3 kd 2*k0
    4 k1 1.0
    5 k2 3.0
end parameters
begin functions
    1 fy() if(tgamma(Xobs + 1) < tgamma(kd + 1), k2, k1)
end functions
begin species
    1 X() 4.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    model = _load_net(tmp_path, net, "tgamma_derived")
    times = np.array([0.0, 4.0])
    # kd = 2*k0 = 2.5, t* = ln(4/2.5)/0.5
    # dY/dkd = (-2)*(-1/(0.5*2.5)) = +1.6; dY/dk0 = 2 * dY/dkd = +3.2
    res = _sim(model, sensitivity_params=["k0", "kd"]).run(sample_times=times, **TIGHT)
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], 3.2, rtol=1e-5)
    np.testing.assert_allclose(res.sensitivities[1, 1, 1], 1.6, rtol=1e-5)


def test_amount_valued_compartment_volumes_symbolic_and_fd_fallback(tmp_path):
    """Both symbolic (`gp_complete=True`) and C++ FD fallback (`gp_complete=False`,
    via multi-species observable or `tgamma`) refresh `Species::volume_factor`
    accurately for `amount_valued` SBML compartment volume parameters."""
    # Multi-species amount-valued observable X1 + X2 (triggers gp_complete = False)
    sbml_multi = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="amt_multi">
    <listOfCompartments>
      <compartment id="V1" size="2" spatialDimensions="3" constant="true"/>
      <compartment id="V2" size="3" spatialDimensions="3" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X1" compartment="V1" initialConcentration="5"
               hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="X2" compartment="V2" initialConcentration="4"
               hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="V1" initialConcentration="0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants>
          <speciesReference species="X1" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k</ci><ci>X1</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="r2" reversible="false">
        <listOfReactants>
          <speciesReference species="X2" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k</ci><ci>X2</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="r3" reversible="false">
        <listOfProducts>
          <speciesReference species="Y" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <piecewise>
              <piece><cn>4</cn>
                <apply><lt/><apply><plus/><ci>X1</ci><ci>X2</ci></apply><cn>10</cn></apply>
              </piece>
              <otherwise><cn>1</cn></otherwise>
            </piecewise>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
    p_multi = tmp_path / "amt_multi.xml"
    p_multi.write_text(sbml_multi)
    times = np.array([0.0, 5.0])
    m = bngsim.Model.from_sbml(str(p_multi))
    res = _sim(m, sensitivity_params=["V1", "V2"]).run(sample_times=times, **TIGHT)

    for idx, pname in enumerate(("V1", "V2")):
        v0 = m.get_param(pname)
        h = 1e-6 * v0
        m_hi = bngsim.Model.from_sbml(str(p_multi))
        m_hi.set_param(pname, v0 + h)
        m_lo = bngsim.Model.from_sbml(str(p_multi))
        m_lo.set_param(pname, v0 - h)
        y_hi = np.asarray(_sim(m_hi).run(sample_times=times, **TIGHT).species)
        y_lo = np.asarray(_sim(m_lo).run(sample_times=times, **TIGHT).species)
        fd = (y_hi - y_lo) / (2.0 * h)
        np.testing.assert_allclose(res.sensitivities[1, 2, idx], fd[1, 2], rtol=1e-4, atol=1e-5)

    # Single-species amount-valued inside tgamma (triggers gp_complete = False)
    m_tg = bngsim.Model.from_sbml(str(p_multi))
    # Also test symbolic single-species amount-valued via a simple SBML model
    sbml_single = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="amt_single">
    <listOfCompartments>
      <compartment id="V" size="2" spatialDimensions="3" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="V" initialConcentration="5"
               hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="V" initialConcentration="0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants>
          <speciesReference species="X" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k</ci><ci>X</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="r2" reversible="false">
        <listOfProducts>
          <speciesReference species="Y" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <piecewise>
              <piece><cn>3</cn><apply><lt/><ci>X</ci><cn>4</cn></apply></piece>
              <otherwise><cn>1</cn></otherwise>
            </piecewise>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
    p_single = tmp_path / "amt_single.xml"
    p_single.write_text(sbml_single)
    ms = bngsim.Model.from_sbml(str(p_single))
    res_s = _sim(ms, sensitivity_params=["V"]).run(sample_times=times, **TIGHT)
    h = 1e-6 * 2.0
    ms_hi = bngsim.Model.from_sbml(str(p_single))
    ms_hi.set_param("V", 2.0 + h)
    ms_lo = bngsim.Model.from_sbml(str(p_single))
    ms_lo.set_param("V", 2.0 - h)
    ys_hi = np.asarray(_sim(ms_hi).run(sample_times=times, **TIGHT).species)
    ys_lo = np.asarray(_sim(ms_lo).run(sample_times=times, **TIGHT).species)
    fd_s = (ys_hi - ys_lo) / (2.0 * h)
    np.testing.assert_allclose(res_s.sensitivities[1, 1, 0], fd_s[1, 1], rtol=1e-4, atol=1e-5)
    # Single-species amount-valued inside tgamma (explicitly forces gp_complete = False)
    from bngsim._held_engine import HeldEngine

    sbml_tgamma = sbml_single.replace(
        "<apply><lt/><ci>X</ci><cn>4</cn></apply>",
        '<apply><lt/><apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol><ci>X</ci></apply><cn>-2</cn></apply>',
    )
    p_tg = tmp_path / "amt_tgamma.xml"
    p_tg.write_text(sbml_tgamma)
    m_tg = bngsim.Model.from_sbml(str(p_tg))
    he_tg = HeldEngine(m_tg, "ode")
    roots_tg = he_tg._tables.roots_for(["V"])
    assert len(roots_tg) == 1 and not roots_tg[0].gp_complete
    res_tg = _sim(m_tg, sensitivity_params=["V"]).run(sample_times=times, **TIGHT)
    h_tg = 1e-6 * 2.0
    mtg_hi = bngsim.Model.from_sbml(str(p_tg))
    mtg_hi.set_param("V", 2.0 + h_tg)
    mtg_lo = bngsim.Model.from_sbml(str(p_tg))
    mtg_lo.set_param("V", 2.0 - h_tg)
    ytg_hi = np.asarray(_sim(mtg_hi).run(sample_times=times, **TIGHT).species)
    ytg_lo = np.asarray(_sim(mtg_lo).run(sample_times=times, **TIGHT).species)
    fd_tg = (ytg_hi - ytg_lo) / (2.0 * h_tg)
    np.testing.assert_allclose(res_tg.sensitivities[1, 1, 0], fd_tg[1, 1], rtol=1e-4, atol=1e-5)

    # Also test a true multi-species amount-valued observable (triggers gp_complete = False)
    # via the Python-level amount_valued + multi-species group check:
    he_s = HeldEngine(ms, "ode")
    roots_s = he_s._tables.roots_for(["V"])
    assert len(roots_s) == 1 and roots_s[0].gp_complete


def test_rateof_state_switch_columns_match_fd(tmp_path):
    """An SBML state switch reading `rateOf(X)` uses the FD fallback for both
    `g_x` and `g_p` and matches central finite differences for parameter and IC
    sensitivities."""
    sbml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="rateof_sw">
    <listOfCompartments>
      <compartment id="c" size="1" spatialDimensions="3" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="c" initialConcentration="10"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialConcentration="0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true"/>
      <parameter id="th" value="-2.0" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants>
          <speciesReference species="X" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k</ci><ci>X</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="r2" reversible="false">
        <listOfProducts>
          <speciesReference species="Y" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <piecewise>
              <piece><cn>3</cn>
                <apply><gt/>
                  <apply>
                    <csymbol encoding="text"
                             definitionURL="http://www.sbml.org/sbml/symbols/rateOf">
                      rateOf
                    </csymbol>
                    <ci>X</ci>
                  </apply>
                  <ci>th</ci>
                </apply>
              </piece>
              <otherwise><cn>1</cn></otherwise>
            </piecewise>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
    p_ro = tmp_path / "rateof_sw.xml"
    p_ro.write_text(sbml)
    times = np.array([0.0, 5.0])
    # rateOf(X) = -k * X = -5 * exp(-0.5*t) crosses th = -2.0 at t* = ln(5/2)/0.5
    # t* = ln(k * x0 / (-th)) / k
    m = bngsim.Model.from_sbml(str(p_ro))
    res = _sim(m, sensitivity_params=["k", "th"], sensitivity_ic=["X"]).run(
        sample_times=times, **TIGHT
    )
    k, th, x0 = 0.5, -2.0, 10.0
    t_star = math.log((k * x0) / (-th)) / k
    dt_dk = (1.0 / k - t_star) / k
    dt_dth = -1.0 / (k * th)
    dt_dx0 = 1.0 / (k * x0)
    # Y(5) = 1*t* + 3*(5 - t*) = 15 - 2*t*
    np.testing.assert_allclose(res.sensitivities[1, 1, 0], -2.0 * dt_dk, rtol=1e-4)
    np.testing.assert_allclose(res.sensitivities[1, 1, 1], -2.0 * dt_dth, rtol=1e-4)
    np.testing.assert_allclose(res.sensitivities_ic[1, 1, 0], -2.0 * dt_dx0, rtol=1e-4)


# ── #2377: a column whose right-hand side is infinite on the surface ──────────
#
# X' = k + piecewise((X - Xth)^p, X >= Xth, 0) with 0 < p < 1, X(0) = X0 < Xth.
# X reaches Xth at t* = (Xth - X0)/k, and past it X = Xth + U(t - t*), where U
# solves U' = k + U^p from U(0) = 0. So dX/dXth = 1 - U'/k = -(X - Xth)^p/k and
# dX/dX0 = U'/k = 1 + (X - Xth)^p/k. Both columns are finite everywhere, but
# their right-hand side reads p*(X - Xth)^(p - 1), which is infinite on the
# surface. The held engine restarts there, so it starts the columns from their
# right-hand side read a small step inside the branch (contract D8).


def _power_on_surface(x0, xth, k, p, event, event_at=1):
    return bngsim.Model.from_antimony_string(
        f"species X; X = {x0!r}; Xth = {xth!r}; k = {k!r}; p = {p!r}; q = 0\n"
        "J0: -> X; k + piecewise((X - Xth)^p, X >= Xth, 0)\n"
        + (f"E1: at (time > {event_at!r}): q = 1\n" if event else "")
    )


def _power_on_surface_errors(x0, xth, k, p, event, rtol=1e-8):
    t_star = (xth - x0) / k
    times = [0.0, t_star + 0.5, t_star + 2.0, 10.0]
    res = _sim(
        _power_on_surface(x0, xth, k, p, event),
        sensitivity_params=["Xth"],
        sensitivity_ic=["X"],
    ).run(sample_times=times, rtol=rtol, atol=rtol / 100)
    x = np.asarray(res.species)[1:, 0]
    lift = (x - xth) ** p / k
    d_xth = np.asarray(res.sensitivities)[1:, 0, 0]
    d_x0 = np.asarray(res.sensitivities_ic)[1:, 0, 0]
    return (
        float(np.max(np.abs(d_xth + lift) / np.maximum(lift, 1.0))),
        float(np.max(np.abs(d_x0 - (1.0 + lift)) / (1.0 + lift))),
    )


def test_the_issues_model_runs_with_its_event_2377():
    """The issue's model: the event writes q, which nothing reads, at t = 1, and
    X reaches Xth = 5 at t = 5. The held run stopped there, refusing the column
    for Xth; it now gives the previous engine's dX(8)/dXth = -11.0885."""
    times = [0.0, 3.0, 8.0]
    got = {}
    for switches in ("live", "held"):
        sim = bngsim.Simulator(
            _power_on_surface(0.0, 5.0, 1.0, 0.9, True),
            method="ode",
            switches=switches,
            sensitivity_params=["Xth"],
        )
        res = sim.run(sample_times=times, rtol=1e-8, atol=1e-10)
        x8 = float(np.asarray(res.species)[-1, 0])
        got[switches] = float(np.asarray(res.sensitivities)[-1, 0, 0])
        np.testing.assert_allclose(got[switches], -((x8 - 5.0) ** 0.9), rtol=1e-6)
    np.testing.assert_allclose(got["held"], -11.0885, rtol=1e-5)
    np.testing.assert_allclose(got["held"], got["live"], rtol=1e-6)


@pytest.mark.parametrize("event", [False, True], ids=["no_event", "event"])
def test_columns_infinite_on_the_surface_match_the_closed_form_2377(event):
    """Over 27 starts, thresholds and rates, with and without an event that
    nothing reads, both columns match the closed form. Most of these runs were
    refused, naming the column for Xth."""
    worst = {}
    for x0, xth, k in itertools.product((0.0, 0.5, 1.3), (2.7, 4.0, 5.0), (0.7, 1.0, 2.3)):
        worst[(x0, xth, k)] = _power_on_surface_errors(x0, xth, k, 0.9, event)
    bad = {case: errs for case, errs in worst.items() if max(errs) > 2e-6}
    assert not bad, bad


@pytest.mark.parametrize("p", [0.7, 0.95, 0.99])
def test_columns_infinite_on_the_surface_at_other_exponents_2377(p):
    """The same at other exponents, with the event."""
    errs = _power_on_surface_errors(0.0, 5.0, 1.0, p, True)
    assert max(errs) < 2e-6, errs


def test_a_column_not_finite_inside_the_branch_is_still_refused_2377():
    """d/dp of sqrt(p - q) with p = q is infinite on the whole branch, not only
    on its surface, so a read inside the branch is no start for the column: the
    run is still refused by name, as the previous engine refuses it."""
    model = bngsim.Model.from_antimony_string(
        "species X; X = 0; Xth = 5; k = 1; p = 2; q = 2; e = 0\n"
        "J0: -> X; k + piecewise(sqrt(p - q), X >= Xth, 0)\n"
        "E1: at (time > 1): e = 1\n"
    )
    with pytest.raises(SimulationError, match="sensitivity column for p is not finite") as err:
        _sim(model, sensitivity_params=["p"]).run(
            sample_times=[0.0, 6.0, 10.0], rtol=1e-8, atol=1e-10
        )
    assert err.value.code == "solver.branch_not_finite"


@pytest.mark.parametrize(
    ("p", "x0", "xth", "k", "rtol"),
    [
        (0.8, 1.3, 4.0, 0.7, 1e-10),
        (0.7, 1.3, 4.0, 0.7, 1e-10),
        (0.6, 0.0, 5.0, 1.0, 1e-8),
        (0.3, 0.0, 5.0, 1.0, 1e-6),
    ],
)
def test_a_column_start_no_step_can_resolve_runs_2059(p, x0, xth, k, rtol):
    """At a small exponent and a tight tolerance, the column grows like
    (X - Xth)^p faster than the error test allows over any step the clock can
    take. These runs were refused by name (issue #2377), and the previous engine
    refuses or stalls on them. The start past the surface is now worked out
    apart from the solver, and both columns match the closed form."""
    errs = _power_on_surface_errors(x0, xth, k, p, False, rtol=rtol)
    assert max(errs) < 1e3 * rtol, errs


def test_a_start_whose_columns_no_window_resolves_is_refused_by_name_2059():
    """X' = k + (X - Xth)^p feeds the power back on the state that makes it. At
    p = 0.1 the column's integral past Xth cannot be told to the tolerance, so
    the run is refused, naming the column, whether the crossing restarts on the
    surface or a few ulps past it. With the event, the column came back 9% to
    11% off with no warning while the first form of this start was written."""
    for event in (False, True):
        sim = _sim(
            _power_on_surface(1.3, 4.0, 0.7, 0.1, event, event_at=0.1),
            sensitivity_params=["Xth"],
        )
        with pytest.raises(
            SimulationError, match="sensitivity column for Xth is not finite"
        ) as err:
            sim.run(sample_times=_past_surface_times(1.3), rtol=1e-6, atol=1e-8, timeout=60)
        assert err.value.code == "solver.branch_not_finite"


@pytest.mark.parametrize("p", [0.3, 0.5, 0.9])
def test_a_column_start_on_a_time_switch_2059(p):
    """A time switch that turns the power on with X exactly at its zero:
    X' = k + (X - c)^p from X = c at t = 1. Moving c by 1 with X held is moving
    X by -1 with c held, so dX/dc = -(X - c)^p/k. The run was refused by name
    (issue #2377): on the path with no switch roots, the right-hand side never
    read a column start."""
    model = bngsim.Model.from_antimony_string(
        f"species X; X = 2; c = 2; k = 1; p = {p!r}\n"
        "J0: -> X; piecewise(k + (X - c)^p, time >= 1, 0)\n"
    )
    res = _sim(model, sensitivity_params=["c"]).run(
        sample_times=[0.0, 1.01, 1.5, 3.0], rtol=1e-7, atol=1e-9, timeout=60
    )
    x = np.asarray(res.species)[1:, 0]
    got = np.asarray(res.sensitivities)[1:, 0, 0]
    np.testing.assert_allclose(got, -((x - 2.0) ** p), rtol=1e-4)


@pytest.mark.parametrize("p", [0.1, 0.2, 0.5, 0.8])
@pytest.mark.parametrize("rtol", [1e-6, 1e-8])
def test_a_power_opening_at_a_state_crossing_matches_quadrature_2059(p, rtol):
    """X' = a - k*X crosses th, and W' = (X - th)^p opens there. dW/dth is
    -integral of p*(X - th)^(p - 1), infinite at the crossing with a finite
    integral. Under u = (t - t*)^p that integrand is smooth, so quadrature gives
    it to 1e-10. The held run came back 26% off at p = 0.1 and 1.4% off at
    p = 0.2 with no warning at rtol = 1e-6, and did not end at p = 0.4."""
    quad = pytest.importorskip("scipy.integrate").quad
    a, k, th, end = 0.7, 0.2, 1.0, 10.0
    t_star = -math.log(1.0 - th * k / a) / k

    def above(w):
        return -a / k * math.exp(-k * t_star) * math.expm1(-k * w)

    def integral(d_x):
        n = 1.0 / p
        return quad(
            lambda u: d_x(t_star + u**n) * p * above(u**n) ** (p - 1) * n * u ** (n - 1),
            1e-9,
            (end - t_star) ** p,
            epsabs=1e-12,
            epsrel=1e-12,
            limit=400,
        )[0]

    model = bngsim.Model.from_antimony_string(
        f"species X, W; X = 0; W = 0; th = {th}; a = {a}; k = {k}; p = {p}\n"
        "J1: -> X; a - k*X\n"
        "J2: -> W; piecewise((X - th)^p, X > th, 0)\n"
    )
    res = _sim(model, sensitivity_params=["a", "th"]).run(
        t_span=(0.0, end), n_points=11, rtol=rtol, atol=rtol / 100, timeout=60
    )
    got = np.asarray(res.sensitivities)[-1, list(res.species_names).index("W")]
    exact = [integral(lambda t: (1.0 - math.exp(-k * t)) / k), integral(lambda t: -1.0)]
    np.testing.assert_allclose(got, exact, rtol=3e2 * rtol)


@pytest.mark.parametrize("rate", [0.5, 2.0])
@pytest.mark.parametrize("p", [0.2, 0.5, 0.8])
def test_a_power_opening_at_a_counter_of_another_rate_matches_the_closed_form_2059(rate, p):
    """A counter C' = r from C(0) = c0 crosses th, and W' = (C - th)^p opens
    there: W = (C - th)^(p + 1)/(r*(p + 1)), so dW/dth = -(C - th)^p/r and
    dW/dc0 is its negative. Only time and counters of rate 1 have a frame that
    takes such a column past its opening."""
    th, c0, end = 1.0, 0.1, 5.0
    model = bngsim.Model.from_antimony_string(
        f"species C, W; C = {c0}; W = 0; th = {th}; r = {rate}; p = {p}\n"
        "J1: -> C; r\n"
        "J2: -> W; piecewise((C - th)^p, C >= th, 0)\n"
    )
    res = _sim(model, sensitivity_params=["th"], sensitivity_ic=["C"]).run(
        t_span=(0.0, end), n_points=11, rtol=1e-8, atol=1e-10, timeout=60
    )
    w = list(res.species_names).index("W")
    exact = -((c0 + rate * end - th) ** p) / rate
    np.testing.assert_allclose(np.asarray(res.sensitivities)[-1, w, 0], exact, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(res.sensitivities_ic)[-1, w, 0], -exact, rtol=2e-5)


@pytest.mark.parametrize("p", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("after", [1e-9, 1e-7, 1e-6, 5e-6])
def test_a_run_cut_short_just_past_an_opening_2059(p, after):
    """The counter's model, where a row, the run's end, or an event falls just after the
    crossing, inside the short window the columns are taken past the opening over. dW/dth is
    -(C - th)^p/r at each. At p = 0.1 a row 1e-7 after the crossing had 4% of its value, and
    a run that ended there left the next one, which carries its columns, 16% off."""
    th, c0, rate, end = 1.0, 0.1, 2.0, 5.0
    t_star = (th - c0) / rate
    text = (
        f"species C, W, Q; C = {c0}; W = 0; Q = 0; th = {th}; r = {rate}; p = {p}\n"
        "J1: -> C; r\n"
        "J2: -> W; piecewise((C - th)^p, C >= th, 0)\n"
    )
    how = {"rtol": 1e-8, "atol": 1e-10, "timeout": 60}

    def exact(t):
        return -((c0 + rate * np.asarray(t) - th) ** p) / rate

    def column(res):
        w = list(res.species_names).index("W")
        return np.asarray(res.sensitivities)[1:, w, 0]

    def sim(extra=""):
        model = bngsim.Model.from_antimony_string(text + extra)
        return _sim(model, sensitivity_params=["th"])

    cut = t_star + after
    near = {"rtol": 2e-5, "atol": 1e-9}
    rows = [0.0, cut, end]
    np.testing.assert_allclose(
        column(sim().run(sample_times=rows, **how)), exact(rows[1:]), **near
    )
    carried = sim()
    carried.run(sample_times=[0.0, cut], **how)
    res = carried.run(sample_times=[cut, 1.0, end], carry_sensitivities=True, **how)
    np.testing.assert_allclose(column(res), exact([1.0, end]), **near)
    event = sim(f"E1: at (time >= {cut!r}): Q = 1\n")
    np.testing.assert_allclose(
        column(event.run(sample_times=[0.0, end], **how)), exact([end]), **near
    )


def test_a_later_failure_is_not_blamed_on_the_column_start_2377():
    """X crosses Xth = 4 at t = 4 and its column starts from inside the branch;
    Z = 0.1 / (1 - 0.1 t) blows up at t = 10. The run fails there, as the live
    engine does, not at t = 4 naming the column for Xth: the start's refusal
    is dropped once the run has left the start."""
    model = bngsim.Model.from_antimony_string(
        "species X, Z; X = 0; Z = 0.1; Xth = 4; k = 1; p = 0.9\n"
        "J0: -> X; k + piecewise((X - Xth)^p, X >= Xth, 0)\n"
        "J1: -> Z; Z^2\n"
    )
    with pytest.raises(SimulationError) as err:
        _sim(model, sensitivity_params=["Xth"]).run(
            sample_times=[0.0, 4.5, 6.0, 9.0, 12.0], rtol=1e-8, atol=1e-10, timeout=60
        )
    assert err.value.code != "solver.branch_not_finite"
    assert "t = 9.99" in str(err.value)


# ── #2407: a column left just past a surface where it is infinite ─────────────
#
# #2377's model again, past X = Xth = 4 from X0 = 1.3 at k = 0.7, with an event
# at t = 0.1 that writes q, which nothing reads. The event moves the steps, and
# the crossing restarts two ulps past the surface rather than on it. There the
# columns' right-hand side, p*(X - Xth)^(p - 1), is finite but too large for
# CVODES at small exponents: it takes steps too small to move X, which pass its
# error test because X does not move, and the column for Xth drifts through
# over a million of them with no warning. Issue #2407 refused such a run by
# name. Issue #2059 works out the start apart from the solver (contract D8),
# and the runs give their columns.


def _past_surface_sim(x0, p, extra="", event=True):
    model = bngsim.Model.from_antimony_string(
        f"species X; X = {x0!r}; Xth = 4; k = 0.7; p = {p!r}; q = 0\n"
        "J0: -> X; k + piecewise((X - Xth)^p, X >= Xth, 0)\n"
        + ("E1: at (time > 0.1): q = 1\n" if event else "")
        + extra
    )
    return _sim(model, sensitivity_params=["Xth"])


def _past_surface_times(x0):
    t_star = (4.0 - x0) / 0.7
    return [0.0, t_star + 0.01, t_star + 0.5, t_star + 2.0]


def _past_surface_errors(res, p):
    x = np.asarray(res.species)[1:, 0]
    exact = -((x - 4.0) ** p) / 0.7
    return np.abs(np.asarray(res.sensitivities)[1:, 0, 0] / exact - 1.0)


@pytest.mark.parametrize("event", [False, True], ids=["no_event", "event"])
@pytest.mark.parametrize(
    ("p", "x0", "rtol"),
    [
        (0.45, 1.3, 1e-7),
        (0.45, 1.3, 1e-8),
        (0.45, 1.3, 1e-9),
        (0.55, 1.3, 1e-8),
        (0.55, 2.1, 1e-8),
        (0.66, 1.3, 1e-9),
        (0.62, 1.3, 1e-9),
    ],
)
def test_a_column_left_past_the_surface_runs_2059(p, x0, rtol, event):
    """The issue's model at p = 0.45, and others whose crossing restarts on the
    surface or past it. With no warning, or one of steps that did not move the
    clock alone, the held run gave dX/dXth = -0.2465 at t* + 0.01 for the
    closed form's -0.1605, up to 19.5 times the closed form, and took up to
    57 s. Issue #2407 refused them; they now match the closed form."""
    res = _past_surface_sim(x0, p, event=event).run(
        sample_times=_past_surface_times(x0), rtol=rtol, atol=rtol / 100, timeout=60
    )
    errors = _past_surface_errors(res, p)
    assert np.max(errors) < 1e3 * rtol, errors


def test_a_second_species_growing_fast_leaves_the_column_right_2059():
    """With a second species Z that grows by 10^6 a unit of time, the held
    run gave dX/dXth 11 times the closed form at t* + 0.01."""
    res = _past_surface_sim(1.3, 0.45, "species Z; Z = 0\nJ1: -> Z; 1e6\n").run(
        sample_times=_past_surface_times(1.3)[:3], rtol=1e-8, atol=1e-10, timeout=60
    )
    errors = _past_surface_errors(res, 0.45)
    assert np.max(errors) < 1e-5, errors


@pytest.mark.parametrize(
    ("p", "x0", "rtol"),
    [
        (0.3, 1.3, 1e-6),
        (0.45, 2.1, 1e-9),
        (0.55, 1.3, 1e-10),
        (0.62, 1.3, 1e-10),
    ],
)
def test_a_column_that_leaves_a_start_past_the_surface_runs_2407(p, x0, rtol):
    """These crossings restart past the surface too, but the run leaves the
    start within 600 steps. It runs as before, and the column matches the
    closed form, dX/dXth = -(X - Xth)^p/k."""
    res = _past_surface_sim(x0, p).run(
        sample_times=_past_surface_times(x0), rtol=rtol, atol=rtol / 100, timeout=60
    )
    x = np.asarray(res.species)[1:, 0]
    exact = -((x - 4.0) ** p) / 0.7
    got = np.asarray(res.sensitivities)[1:, 0, 0]
    np.testing.assert_allclose(got, exact, rtol=1e3 * rtol)


@pytest.mark.parametrize(
    ("event", "end"),
    [(True, 3.0), (False, 3.0), (True, 6.0)],
    ids=["event", "no_event", "event_longer"],
)
def test_a_large_species_the_surface_does_not_read_does_not_hold_the_start_2407(event, end):
    """#2377's model at p = 0.75, which leaves its column start, with two more
    parts that never touch X: a species B = 1e7 that does not move, and an
    oscillator C, D at 500 radians a unit of time. Whether the run has left
    the start is read on X, the species of the surface crossed there: read
    over the whole state at B's scale, X would have to move 9.5, and the
    oscillator's steps ran out the step limit, refusing a run whose column
    matches the closed form without B. With and without the event, the run
    now gives dX/dXth = -(X - Xth)^p/k."""
    t_star = (4.0 - 1.3) / 0.7
    times = [0.0, t_star + 0.01, t_star + 0.5, t_star + 2.0, t_star + end]
    model = bngsim.Model.from_antimony_string(
        "species X; X = 1.3; Xth = 4; k = 0.7; p = 0.75; q = 0\n"
        "J0: -> X; k + piecewise((X - Xth)^p, X >= Xth, 0)\n"
        + ("E1: at (time > 0.1): q = 1\n" if event else "")
        + "species B; B = 1e7\n"
        "species C, D; C = 1; D = 0\n"
        "J2: -> C; -500*D\n"
        "J3: -> D; 500*C\n"
    )
    res = _sim(model, sensitivity_params=["Xth"]).run(
        sample_times=times, rtol=1e-8, atol=1e-10, timeout=60
    )
    x = np.asarray(res.species)[1:, 0]
    exact = -((x - 4.0) ** 0.75) / 0.7
    np.testing.assert_allclose(np.asarray(res.sensitivities)[1:, 0, 0], exact, rtol=1e-5)


_ANGLE = """
begin parameters
 1 k 0.5
 2 c 2
 3 kb 1
end parameters
begin functions
 1 f() kb*{law}
end functions
begin species
 1 A() 10
 2 Y() 0
end species
begin reactions
 1 1 0 k
 2 0 2 f
end reactions
begin groups
 1 Aobs 1
end groups
"""


def _angle(tmp_path, law, params):
    path = tmp_path / "angle.net"
    path.write_text(_ANGLE.format(law=law))
    return _sim(bngsim.Model.from_net(str(path)), sensitivity_params=params).run(
        t_span=(0, 6), n_points=4, rtol=1e-9, atol=1e-11
    )


@pytest.mark.parametrize("law", ["atan2(c - Aobs, -1)", "atan2(sin(time()), cos(time()))"])
def test_columns_past_the_cut_of_atan2_are_refused_2489(tmp_path, law):
    """atan2 jumps by 2*pi where its first argument crosses 0 with its second below 0. No switch
    stands for that jump, and dY/dc was 0 past it instead of 2*pi/(k*c)."""
    with pytest.raises(bngsim.SensitivityUnsupportedError, match=r"'f' calls atan2\(y, x\)"):
        _angle(tmp_path, law, ["c"])
    assert np.isfinite(np.asarray(_angle(tmp_path, law, None).species)).all()


def test_columns_of_an_atan2_that_meets_no_cut_2489(tmp_path):
    """With c > 0 below it, atan2(A, c) is atan(A/c), and dY/dc is the integral of
    -A/(A^2 + c^2), which is (atan(A/c) - atan(10/c))/(k*c)."""
    res = _angle(tmp_path, "atan2(Aobs, exp(log(c)))", ["c"])
    a = 10 * np.exp(-0.5 * np.asarray(res.time))
    exact = (np.arctan(a / 2) - np.arctan(5.0)) / (0.5 * 2)
    np.testing.assert_allclose(np.asarray(res.sensitivities)[:, 1, 0], exact, atol=1e-7)
