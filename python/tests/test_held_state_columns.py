"""Phase 3.8 (#2055 Part 2): forward-sensitivity columns on state switches and
unbracketable time switches (``root_on_t``, contract D11 (a)) in the held engine
(``Simulator(model, switches="held")``).
"""

from __future__ import annotations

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
    assert np.all(np.isfinite(res.sensitivities))
    # For (2, 3), both flip at t = 1: X(2) = 1 + p, Z(2) = 1 + q => dX/dp = 1, dZ/dq = 1
    if p_val > 0 and q_val > 0:
        np.testing.assert_allclose(res.sensitivities[1, 0, 0], 1.0, rtol=1e-7)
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


def test_pin_kHeldOrderBand(tmp_path):
    """Pin ``kHeldOrderBand = 100.0`` (``src/held_engine.hpp``) from BOTH sides.

    In ``STATE_TIME_AND_NET``, X(t) = 10*exp(-0.5*t) crosses th = 1.0 at
    t* = ln(10)/0.5 with |gdot-| = k * th = 0.5. At rtol = 1e-8, atol = 1e-10:
      tol_g = 1e-8 * 1.0 + 1e-10 = 1.01e-8
      sigma_t = tol_g / |gdot-| = 2.02e-8
      band = kHeldOrderBand * sigma_t = 100 * 2.02e-8 = 2.02e-6

    With CVODES's crossing location t_num ≈ t* + 3.33e-7:
    - At dthr = +1.0e-6 (gap |thr - t_num| ≈ 6.7e-7 ≈ 33 * sigma_t < 100 * sigma_t):
      ``thr`` MUST be refused (fails if kHeldOrderBand is lowered below ~33).
    - At dthr = +4.0e-6 (gap |thr - t_num| ≈ 3.67e-6 ≈ 182 * sigma_t > 100 * sigma_t):
      ``thr`` MUST succeed and return dV/dthr = -k3 = -2.0 (fails if
      kHeldOrderBand is raised above ~182).
    """
    t_star = math.log(10.0) / 0.5
    times = np.array([0.0, 8.0])
    tol = {"rtol": 1e-8, "atol": 1e-10}

    # Inside the 100*sigma_t band -> refused
    m_in = _load_net(tmp_path, STATE_TIME_AND_NET, "pin_band_in")
    m_in.set_param("thr", t_star + 1.0e-6)
    with pytest.raises(SensitivityRefusedForParametersError):
        _sim(m_in, sensitivity_params=["thr"]).run(sample_times=times, **tol)

    # Outside the 100*sigma_t band -> answered accurately
    # Here thr > t*, so V turns on at thr and dV/dthr = -k3 = -2.0.
    m_out = _load_net(tmp_path, STATE_TIME_AND_NET, "pin_band_out")
    m_out.set_param("thr", t_star + 4.0e-6)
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

    # Unpinned: c = 2*a = 2.0, dt*/da = (dc/da) * (-1/(k*c)) = 2 * (-1/(0.5*2)) = -2.0
    # dY/da = (k1 - k2) * dt*/da = (-2) * (-2) = +4.0
    res_a = _sim(model, sensitivity_params=["a"]).run(sample_times=times, **TIGHT)
    np.testing.assert_allclose(res_a.sensitivities[1, 1, 0], 4.0, rtol=1e-6)

    # Pin c to 2.5 via set_param -> c is detached from a, so dY/da == 0
    model.set_param("c", 2.5)
    res_pinned = _sim(model, sensitivity_params=["a", "c"]).run(
        sample_times=times, start="initial", **TIGHT
    )
    np.testing.assert_allclose(res_pinned.sensitivities[1, 1, 0], 0.0, atol=1e-8)
    # dY/dc = (k1 - k2) * (-1/(k*2.5)) = (-2) * (-0.8) = +1.6
    np.testing.assert_allclose(res_pinned.sensitivities[1, 1, 1], 1.6, rtol=1e-6)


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

    model.set_param("th", 2.0)
    r3 = sim.run(sample_times=times, start="initial", **TIGHT)
    np.testing.assert_allclose(r3.sensitivities[1, 1, 0], 2.0, rtol=1e-6)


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
roots = he._roots_for_columns(["k", "th", "w", "c"])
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
