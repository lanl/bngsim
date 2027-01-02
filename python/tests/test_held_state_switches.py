"""Phase 3.8 (#2055): state switches and unbracketable time switches
(``root_on_t``, contract D11 (a)) in the held engine (``switches='held'``).

Covers plain runs across G7/G8/G9/D11/D14/D16 and tolerance pins; forward-
sensitivity column tests live in ``test_held_state_columns.py``.
"""

from __future__ import annotations

import math
import subprocess
import sys
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import SimulationError
from bngsim._held import held_model
from bngsim._switch_table import ModelText, read_switches

TIGHT = {"rtol": 1e-10, "atol": 1e-12}


def _load_net(tmp_path: Path, text: str, name: str = "m.net") -> bngsim.Model:
    path = tmp_path / name
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


def _sim(model: bngsim.Model, **kw) -> bngsim.Simulator:
    return bngsim.Simulator(model, method="ode", switches="held", **kw)


# ── Core state switches (interpreted & compiled) ────────────────────────────


@pytest.mark.parametrize("codegen", [False, True], ids=["interp", "compiled"])
def test_step_state_switch_matches_closed_form(tmp_path, codegen):
    """dX/dt = -X, dY/dt = if(X < 0.5, 2, 1), X(0) = 1, Y(0) = 0.
    Crosses X = 0.5 at t* = ln(2); Y(t) = t for t <= t*, t* + 2*(t - t*) past."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
    2 th 0.5
end parameters
begin functions
    1 rate_y() if(Xobs < th, 2, 1)
end functions
begin species
    1 X() 1
    2 Y() 0
end species
begin reactions
    1 1 0 k1
    2 0 2 rate_y
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
end groups
""",
    )
    res = _sim(model, codegen=codegen).run(t_span=(0.0, 2.0), n_points=21, **TIGHT)
    t = np.asarray(res.time)
    t_star = math.log(2.0)
    exact_x = np.exp(-t)
    exact_y = np.where(t <= t_star, t, t_star + 2.0 * (t - t_star))
    np.testing.assert_allclose(np.asarray(res.species)[:, 0], exact_x, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(res.species)[:, 1], exact_y, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("codegen", [False, True], ids=["interp", "compiled"])
def test_output_rows_do_not_move_state_crossing(tmp_path, codegen):
    """Contract G6: adding or removing output rows must not move state crossings."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
    2 th 0.5
end parameters
begin functions
    1 rate_y() if(Xobs < th, 3.0, 0.5)
end functions
begin species
    1 X() 1
    2 Y() 0
end species
begin reactions
    1 1 0 k1
    2 0 2 rate_y
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    coarse = _sim(model, codegen=codegen).run(t_span=(0.0, 2.0), n_points=3, **TIGHT)
    fine = _sim(model, codegen=codegen).run(
        t_span=(0.0, 2.0), n_points=21, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(coarse.species)[-1],
        np.asarray(fine.species)[-1],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("expr", "name"),
    [
        ("min(Xobs, 0.5)", "min"),
        ("max(Xobs, 0.5)", "max"),
        ("abs(Xobs - 0.5)", "abs"),
        ("clamp(0.3, Xobs, 0.7)", "clamp"),
        ("inrange(0.3, Xobs, 0.7)", "inrange"),
        ("iclamp(0.3, Xobs, 0.7)", "iclamp"),
        ("sgn(Xobs - 0.5)", "sgn"),
    ],
)
def test_single_surface_kink_and_sign_constructs(tmp_path, expr, name):
    """Every #1922 single-surface construct on state matches live to tight tol."""
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k1 1.0
end parameters
begin functions
    1 f() {expr}
end functions
begin species
    1 X() 1.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k1
    2 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
""",
        f"{name}.net",
    )
    held = _sim(model).run(t_span=(0.0, 2.0), n_points=21, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 2.0), n_points=21, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


@pytest.mark.parametrize(
    ("expr", "name"),
    [
        ("floor(Xobs)", "floor"),
        ("ceil(Xobs)", "ceil"),
        ("trunc(Xobs - 1.5)", "trunc_across_zero"),
        ("frac(Xobs - 1.5)", "frac_across_zero"),
        ("if(Xobs % 1.0 < 0.5, 2.0, 0.5)", "mod"),
        ("round(Xobs)", "round"),
        ("rint(Xobs)", "rint"),
        ("roundn(Xobs, 1)", "roundn"),
    ],
)
def test_cell_bounded_state_constructs(tmp_path, expr, name):
    """floor, ceil, trunc (continuous across 0), frac, mod, round, rint, roundn on state."""
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k1 0.4
end parameters
begin functions
    1 f() {expr}
end functions
begin species
    1 X() 3.2
    2 Y() 0.0
end species
begin reactions
    1 1 0 k1
    2 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
""",
        f"{name}.net",
    )
    held = _sim(model).run(t_span=(0.0, 4.0), n_points=41, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 4.0), n_points=41, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-6, atol=1e-8
    )


#: X rests where it starts, since nothing takes it away, and dP/dt = k1*(4 + rint(X)) - kd*P.
RINT_AT_REST = """\
begin parameters
    1 k1 1.0
    2 kd {kd}
    3 zero 0
end parameters
begin functions
    1 r() k1*(4 + rint(Xobs))
end functions
begin species
    1 X() {x}
    2 P() 0
end species
begin reactions
    1 1 0 zero
    2 0 2 r
    3 2 0 kd
end reactions
begin groups
    1 Xobs 1
end groups
"""


@pytest.mark.parametrize("x", [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
@pytest.mark.parametrize(
    "kw",
    [{}, {"codegen": True}, {"sensitivity_params": ["k1"]}],
    ids=["interp", "compiled", "sens"],
)
def test_a_rate_reads_rint_of_a_resting_half_as_the_half_above(tmp_path, x, kw):
    """BNG's rint() is floor(x + 0.5): rint(2.5) is 3 and rint(-1.5) is -1. A half rounded to the
    even number gives 2 and -2 there, and the same as this at -2.5, -0.5 and 1.5."""
    sim = _sim(_load_net(tmp_path, RINT_AT_REST.format(x=x, kd=0)), **kw)
    result = sim.run(t_span=(0.0, 1.0), n_points=3, **TIGHT)
    rate = 4 + math.floor(x + 0.5)
    np.testing.assert_allclose(np.asarray(result.species)[:, 1], [0, rate / 2, rate], rtol=1e-9)


@pytest.mark.parametrize("x", [-1.5, 0.5, 1.5, 2.5])
def test_a_steady_state_reads_rint_of_a_resting_half_as_the_half_above(tmp_path, x):
    model = _load_net(tmp_path, RINT_AT_REST.format(x=x, kd=2))
    found = bngsim.Simulator(model, method="ode", switches="held").steady_state()
    assert found.converged
    np.testing.assert_allclose(
        np.asarray(found.concentrations)[1], (4 + math.floor(x + 0.5)) / 2, rtol=1e-6
    )


def test_rint_just_below_a_half_is_the_half_below():
    """An event puts X on 0.7 - 0.2, the last double below 0.5, from where it decays: rint(X) is 0
    from then on. 0.49999999999999994 + 0.5 is 1 in doubles."""
    assert math.nextafter(0.5, 0.0) == 0.7 - 0.2
    build = bngsim.ModelBuilder()
    build.add_species("X", 0.7)
    build.add_species("Y", 0.0)
    build.add_reaction(["X"], [], law="if(time() > 1, X, 0)")
    build.add_reaction([], ["Y"], law="rint(X)")
    build.add_event("time() >= 1", {"X": "X - 0.2"})
    result = _sim(build.build()).run(sample_times=[0.0, 1.3], rtol=1e-6, atol=1e-8)
    y = np.asarray(result.species)[-1, list(result.species_names).index("Y")]
    assert y == pytest.approx(1.0, abs=1e-12)


def test_table_indexed_by_state(tmp_path):
    """TableFunction (Knots surface kind) indexed by a decaying state species."""
    tbl = tmp_path / "rates.tfun"
    tbl.write_text("# Xobs f\n0.0 0.0\n0.5 2.0\n1.0 1.0\n")
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k1 1.0
end parameters
begin functions
    1 f() tfun('{tbl}', Xobs, method=>'linear')
end functions
begin species
    1 X() 1.2
    2 Y() 0.0
end species
begin reactions
    1 1 0 k1
    2 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
""",
        "tbl.net",
    )
    held = _sim(model).run(t_span=(0.0, 2.0), n_points=21, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 2.0), n_points=21, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


def test_output_only_state_switch_updates_expressions(tmp_path):
    """An output-only state switch (in_rhs=False) still flips at its crossing."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
    2 th 0.5
end parameters
begin functions
    1 flag() if(Xobs > th, 1.0, 0.0)
end functions
begin species
    1 X() 1.0
end species
begin reactions
    1 1 0 k1
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    res = _sim(model).run(t_span=(0.0, 2.0), n_points=21, **TIGHT)
    t = np.asarray(res.time)
    flag = np.asarray(res.expressions)[:, list(res.expression_names).index("flag")]
    expected = np.where(np.exp(-t) > 0.5, 1.0, 0.0)
    np.testing.assert_array_equal(flag, expected)


# ── D11(a) unbracketable time switches (root_on_t) ──────────────────────────


@pytest.mark.parametrize("codegen", [False, True], ids=["interp", "compiled"])
def test_root_on_t_quasiperiodic_matches_live(tmp_path, codegen):
    """Quasi-periodic time switch (no closed-form schedule) runs via root_on_t."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
end parameters
begin functions
    1 rate_y() if(sin(time()) + sin(1.4142135623730951 * time()) > 0.8, 2.0, 0.0)
end functions
begin species
    1 Y() 0.0
end species
begin reactions
    1 0 1 rate_y
end reactions
""",
    )
    held = _sim(model, codegen=codegen).run(t_span=(0.0, 10.0), n_points=41, **TIGHT)
    live = bngsim.Simulator(model, codegen=codegen, switches="live").run(
        t_span=(0.0, 10.0), n_points=41, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-6, atol=1e-8
    )


def test_mixed_scheduled_time_switch_and_state_switch(tmp_path):
    """Scheduled time flip at t = 1 and state crossing interact cleanly."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
end parameters
begin functions
    1 src() if(time() < 1.0, 2.0, 0.0)
    2 rate_y() if(Xobs > 1.0, 3.0, 0.5)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 src
    2 1 0 k1
    3 0 2 rate_y
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    held = _sim(model).run(t_span=(0.0, 3.0), n_points=31, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 3.0), n_points=31, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


# ── G9 / D13 / D16 surface classification ───────────────────────────────────


@pytest.mark.parametrize(
    ("a", "b", "expected_x1"),
    [
        (2.0, 1.0, 3.0),  # both leave upward -> written (>0) holds, X = 1 + 2*t
        (-2.0, -1.0, 0.0),  # both leave downward -> other (<=0) holds, X = 1 - 1*t
        (0.0, -1.0, 1.0),  # written parks (0), other leaves down -> written holds (X = 1)
        (2.0, -1.0, 3.0),  # both leave away -> written (>0) wins (X = 1 + 2*t)
        (0.0, 0.0, 1.0),  # both zero -> parks at X = 1
    ],
    ids=["both-up", "both-down", "written-parks", "both-away", "both-zero"],
)
def test_g9_surface_start_cases(tmp_path, a, b, expected_x1):
    """Five non-sliding G9 cases starting directly on X = 1 with X >= 1."""
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 a {a}
    2 b {b}
    3 th 1.0
end parameters
begin functions
    1 fx() if(Xobs >= th, a, b)
end functions
begin species
    1 X() 1.0
end species
begin reactions
    1 0 1 fx
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    res = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    assert np.asarray(res.species)[-1, 0] == pytest.approx(expected_x1, rel=1e-9, abs=1e-11)


def test_g9_flows_that_point_into_the_surface_hold_the_state_there(tmp_path):
    """Both flows point into the surface: the state comes to it and stays (G8, issue #2057)."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 th 1.0
end parameters
begin functions
    1 fx() if(Xobs > th, -1.0, 1.0)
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
""",
    )
    r = _sim(model).run(t_span=(0.0, 2.0), n_points=21)
    np.testing.assert_allclose(
        np.asarray(r.species)[:, 0], np.minimum(np.asarray(r.time), 1.0), rtol=1e-9
    )
    assert r.solver_stats["n_steps"] < 100


def test_g9_balanced_one_species_flow_reads_as_zero(tmp_path):
    """#2055 comment 2 item 2: k1 - k2*X at X = k1/k2 has 1-ulp rounding noise
    (~1e-16), which flow_scales scales against |k1| + |k2*X| so G9 reads it as
    zero (parked on the surface) rather than a spurious crossing."""
    x_eq = 0.3 / 0.7
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k1 0.3
    2 k2 0.7
    3 th {x_eq!r}
end parameters
begin functions
    1 fx() if(Xobs >= th, k1 - k2 * Xobs, 1.0)
end functions
begin species
    1 X() {x_eq!r}
end species
begin reactions
    1 0 1 fx
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    res = _sim(model).run(t_span=(0.0, 2.0), n_points=11, **TIGHT)
    np.testing.assert_allclose(np.asarray(res.species)[:, 0], x_eq, rtol=0, atol=1e-12)


def test_d16_joint_corner_non_unique_is_refused_by_name(tmp_path):
    """Contract D16: two coupled switches at their corner with two valid leaving
    branches neither of which is the written branch -> solver.branch_not_unique."""
    # At (X, Y) = (1, 1):
    #   sw0: X > 1 (written side: X <= 1, b0 = 0)
    #   sw1: Y > 1 (written side: Y <= 1, b1 = 0)
    #   dX/dt = if(Y > 1, 1, -1)
    #   dY/dt = if(X > 1, 1, -1)
    # Swapping one inequality makes the written branch (1, 0) while the two
    # valid leaving branches are (1, 1) and (0, 0).
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 th 1.0
end parameters
begin functions
    1 fx() if(Yobs > th, 1.0, -1.0)
    2 fy() if(Xobs >= th, 1.0, -1.0)
end functions
begin species
    1 X() 1.0
    2 Y() 1.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
end groups
""",
    )
    with pytest.raises(SimulationError) as err:
        _sim(model).run(t_span=(0.0, 1.0), n_points=5)
    assert err.value.code == "solver.branch_not_unique"
    assert "switch 0" in str(err.value) and "switch 1" in str(err.value)


# ── D8 & #2055 follow-up items (comments 5, 6, 7) ──────────────────────────


def test_d8_log_surface_refused_when_reached_and_runs_when_clear(tmp_path):
    """Contract D8: if(X > 0, log(X), 0) on a state switch refuses when X hits 0
    and runs cleanly when X stays strictly positive."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 kd 0.5
    2 x0 2.0
end parameters
begin functions
    1 drain() kd * (1.0 + 0.1 * Xobs)
    2 f() if(Xobs > 0, log(Xobs), 0)
end functions
begin species
    1 X() x0
    2 Y() 0.0
end species
begin reactions
    1 1 0 drain
    2 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    # Stays positive over (0, 1): runs cleanly
    ok = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    assert np.all(np.isfinite(ok.species))

    # Reaches X = 0 over (0, 5): refused by name as solver.branch_not_finite
    model2 = _load_net(
        tmp_path,
        """\
begin parameters
    1 kd 1.0
end parameters
begin functions
    1 neg_drain() -(kd + 0.1 * Xobs)
    2 f() if(Xobs > 0, log(Xobs), 0)
end functions
begin species
    1 X() 2.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 neg_drain
    2 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
""",
        "log_hit.net",
    )
    with pytest.raises(SimulationError) as err:
        _sim(model2).run(t_span=(0.0, 5.0), n_points=11, **TIGHT)
    assert err.value.code == "solver.branch_not_finite"
    assert "log(Xobs)" in str(err.value)


def test_pr2302_one_sided_limit_atan_on_surface(tmp_path):
    """PR #2302 review (#2055 comment 6a): if(Xobs < 0, atan(1/Xobs), k1) starting
    at X = 0 with X' = -1 enters X < 0 and must read the left limit -pi/2 rather
    than +pi/2 from IEEE 1/+0.0."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
    2 neg1 -1.0
end parameters
begin functions
    1 f() if(Xobs < 0, atan(1 / Xobs), k1)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 neg1
    2 0 2 f
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    res = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    exact_y1 = -(math.pi / 4.0 + 0.5 * math.log(2.0))
    assert np.asarray(res.species)[-1, 1] == pytest.approx(exact_y1, rel=1e-7)


def test_pr2302_refusal_on_surface_names_actual_offending_switch(tmp_path):
    """PR #2302 review (#2055 comment 6b): with two switches sitting on their
    surfaces where only switch 1 causes NaN/Inf, HeldModel.check() names
    switch 1 rather than switch 0."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
end parameters
begin functions
    1 g0() if(Xobs > 0, exp(log(Xobs)), k1)
    2 g1() if(Yobs > 0, log(Yobs), k1)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 g0
    2 0 2 g1
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
end groups
""",
    )
    hm = held_model(model)
    hm.set_branches([1.0, 1.0])
    with pytest.raises(SimulationError) as err:
        hm.rhs(0.0, [0.0, 0.0])
    assert err.value.code == "solver.branch_not_finite"
    assert err.value.details["switch"] == 1
    assert "switch 1" in str(err.value)


def test_comment5_exp_pole_shape_runs_cleanly_or_refuses_by_name(tmp_path):
    """#2055 comment 5: MODEL0478740924's unmarked exp(pole) shape (1 - exp(c/g)
    for g < 0, finite limit 1 as g -> 0-, +inf for g > 0) stays unmarked in the
    switch table and runs cleanly across the crossing (or refuses by name)."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 eps 0.5
    2 S1 1.0
    3 a10 1.0
    4 a11 -1.0
    5 k1 1.0
end parameters
begin functions
    1 r1() if(y1obs < eps && a10 * y0obs + a11 * y1obs < 0, """
        """1 - exp(S1 * y1obs^2 / ((a10 * y0obs + a11 * y1obs) * (eps - y1obs)^2)), 1)
end functions
begin species
    1 y0() 0.0
    2 y1() 0.2
    3 Z() 0.0
end species
begin reactions
    1 0 1 k1
    2 0 3 r1
end reactions
begin groups
    1 y0obs 1
    2 y1obs 2
end groups
""",
    )
    tbl = read_switches(ModelText.of(model))
    assert tbl.marks == ()
    # Crossing at t = 0.2 (a10*y0 + a11*y1 = t - 0.2 = 0): runs cleanly matching live
    res = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 1.0), n_points=11, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(res.species), np.asarray(live.species), rtol=1e-6, atol=1e-8
    )


def test_comment7_sir_v4_switched_bound_window_gets_d8_mark_and_runs(tmp_path):
    """#2055 comment 7: a singular-power window whose bound is a switched
    function (SIR_v4's shape) gets its D8 mark and runs cleanly on switches='held'."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 on 2.0
    2 on2 12.0
    3 D 4.0
    4 a 2.03
    5 e 0.97
    6 k1 1.0
end parameters
begin functions
    1 st() if(Tobs < 10, on, on2)
    2 s() if(Tobs > st() && Tobs < st() + D, (Tobs - st()) / D, 0)
    3 f() (1 - s()^a)^e
end functions
begin species
    1 T() 0.0
    2 X() 0.0
end species
begin reactions
    1 0 1 k1
    2 0 2 f
end reactions
begin groups
    1 Tobs 1
end groups
""",
    )
    tbl = read_switches(ModelText.of(model))
    assert any(m.op == "^" and not m.on_surface for m in tbl.marks)
    held = _sim(model).run(t_span=(0.0, 20.0), n_points=41, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 20.0), n_points=41, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-6, atol=1e-8
    )


def test_sbml_rateof_state_switch_matches_live():
    """SBML rateOf(S) inside a switch (BIOMD0000000696 shape) is rooted and
    classified via directional derivative along the flow."""
    antimony = """\
model rateof_sw
    X = 1.0
    Y = 0.0
    Z = 0.0
    X' = -X + 0.3
    Y' = abs(rateOf(X))
    Z' = piecewise(1.0, rateOf(X) < 0, 2.0)
end
"""
    model = bngsim.Model.from_antimony_string(antimony)
    held = _sim(model).run(t_span=(0.0, 3.0), n_points=31, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 3.0), n_points=31, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


# ── Initial-condition sensitivities, zero-SymPy, and round trips ────────────


def test_sensitivities_ic_on_state_switch_matches_closed_form(tmp_path):
    """Initial-condition sensitivities on a state switch deliver the saltation
    jump at t* = ln(1 / 0.5) = ln(2) (#2055 Part 2)."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
    2 th 0.5
end parameters
begin functions
    1 rate_y() if(Xobs < th, 2, 1)
end functions
begin species
    1 X() 1
    2 Y() 0
end species
begin reactions
    1 1 0 k1
    2 0 2 rate_y
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    res = _sim(model, sensitivity_ic=["X()"]).run(t_span=(0.0, 2.0), n_points=5, **TIGHT)
    t = np.asarray(res.time)
    t_star = math.log(2.0)
    exact_dx_dx0 = np.exp(-t)
    exact_dy_dx0 = np.where(t > t_star, -1.0, 0.0)
    np.testing.assert_allclose(np.asarray(res.sensitivities_ic)[:, 0, 0], exact_dx_dx0, rtol=1e-7)
    np.testing.assert_allclose(
        np.asarray(res.sensitivities_ic)[:, 1, 0], exact_dy_dx0, rtol=1e-7, atol=1e-7
    )


def test_zero_sympy_imported_for_held_state_and_time_root_runs(tmp_path):
    """Planning and running state switches and root_on_t never imports SymPy."""
    net = tmp_path / "no_sympy.net"
    net.write_text(
        """\
begin parameters
    1 k1 1.0
    2 th 0.5
end parameters
begin functions
    1 fy() if(Xobs < th, 2, 1) + if(sin(time()) + 0.3 * time() > 1, 1, 0)
end functions
begin species
    1 X() 1
    2 Y() 0
end species
begin reactions
    1 1 0 k1
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
"""
    )
    code = f"""\
import sys, bngsim
m = bngsim.Model.from_net({str(net)!r})
sim = bngsim.Simulator(m, switches="held", jacobian="fd")
res = sim.run(t_span=(0.0, 2.0), n_points=11)
assert "sympy" not in sys.modules, "sympy was imported during held state-switch run"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_round_trips_param_reset_save_and_rerun(tmp_path):
    """set_param, reset, save_concentrations, set_concentration, start='initial'/'live', rerun."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k1 1.0
    2 th 0.5
end parameters
begin functions
    1 rate_y() if(Xobs < th, 2, 1)
end functions
begin species
    1 X() 1.0
    2 Y() 0.0
end species
begin reactions
    1 1 0 k1
    2 0 2 rate_y
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    sim = _sim(model)
    r1 = sim.run(t_span=(0.0, 2.0), n_points=11, **TIGHT)
    # Parameter change invalidates plan cache and moves crossing to t* = ln(4)
    model.set_param("th", 0.25)
    r2 = sim.run(t_span=(0.0, 2.0), n_points=11, start="initial", **TIGHT)
    t_star2 = math.log(4.0)
    assert np.asarray(r2.species)[-1, 1] == pytest.approx(
        t_star2 + 2.0 * (2.0 - t_star2), rel=1e-8
    )
    # Continued run (start='live')
    r2_cont = sim.run(t_span=(2.0, 3.0), n_points=6, start="live", **TIGHT)
    assert np.asarray(r2_cont.species)[-1, 1] == pytest.approx(
        t_star2 + 2.0 * (3.0 - t_star2), rel=1e-8
    )
    # save_concentrations + reset + set_concentration
    model.set_param("th", 0.5)
    model.reset()
    model.set_concentration("X()", 2.0)
    model.save_concentrations()
    r3 = sim.run(t_span=(0.0, 2.0), n_points=11, start="initial", **TIGHT)
    t_star3 = math.log(4.0)
    assert np.asarray(r3.species)[-1, 1] == pytest.approx(
        t_star3 + 2.0 * (2.0 - t_star3), rel=1e-8
    )
    # Result.rerun reproduces r1 when th=0.5, X(0)=1.0
    model.set_concentration("X()", 1.0)
    model.save_concentrations()
    r1_again = r1.rerun()
    np.testing.assert_allclose(
        np.asarray(r1_again.species), np.asarray(r1.species), rtol=0, atol=1e-12
    )


# ── Constant-pinning tests (docs/development/tolerance-table.md) ────────────


def test_pin_kHeldScreenPoints(tmp_path):
    """Pins ``kHeldScreenPoints`` (= 15 in src/held_engine.hpp): a multi-window
    quasi-periodic ``root_on_t`` switch whose crests are wider than ``2.0 / 16``
    but narrower than a single constant-ODE step spanning ``[0, 2]``, so 15
    interior screen points catch every crest while fewer miss crests."""
    # g(t) = sin(16*t) + 1e-9*sin(sqrt(2)*t) - 0.5: irrational frequency pair
    # guarantees form == 'root_on_t' (not closed-form 'periodic'). Over [0, 2]
    # each crest of sin(16*t) > 0.5 has width (pi - 2*arcsin(0.5)) / 16 = pi/24 ≈ 0.1309,
    # just above the 15-point screen spacing 2/16 = 0.125.
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 w 16.0
    2 th 0.5
end parameters
begin functions
    1 fy() if(sin(w * time()) + 1e-9 * sin(1.4142135623730951 * time()) > th, 10.0, 0.0)
end functions
begin species
    1 Y() 0.0
end species
begin reactions
    1 0 1 fy
end reactions
begin groups
    1 Yobs 1
end groups
""",
    )
    sim = _sim(model)
    assert len(sim._held._tables.roots) == 1
    # 5 full crests inside [0, 2] plus the rising partial crest at t=2 (sin(32)=0.5514 > 0.5):
    crest_width = (math.pi - 2.0 * math.asin(0.5)) / 16.0
    t6_start = (math.asin(0.5) + 10.0 * math.pi) / 16.0
    exact_y = 10.0 * (5.0 * crest_width + (2.0 - t6_start))
    res = sim.run(t_span=(0.0, 2.0), n_points=2, rtol=1e-8, atol=1e-10)
    assert np.asarray(res.species)[-1, 0] == pytest.approx(exact_y, rel=1e-4)


def test_pin_kHeldScreenGolden(tmp_path):
    """Pins ``kHeldScreenGolden`` (= 24 in src/held_engine.hpp): a razor-thin
    dip of g(t) across 0 much narrower than a single screen subinterval
    h/(N+1), where golden-section search around the minimum interior sample
    needs >12 iterations to bracket the crossing pair."""
    # X(t) = 1 - 0.04*(t - 5)^2; X > 1 - 1e-10 for |t - 5| < sqrt(1e-10 / 0.04) = 5e-5
    # (window width 1e-4 inside a step of width ~1.0 -> ~1/600 of a screen subinterval!).
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 c 0.9999999999
end parameters
begin functions
    1 fx() -0.08 * (time() - 5.0)
    2 fy() if(Xobs > c, 10000.0, 0.0)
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
""",
    )
    half_width = math.sqrt(1e-10 / 0.04)
    exact_y = 10000.0 * 2.0 * half_width
    res = _sim(model).run(t_span=(0.0, 10.0), n_points=2, rtol=1e-12, atol=1e-14)
    assert np.asarray(res.species)[-1, 1] == pytest.approx(exact_y, rel=2e-2)


def test_pin_kHeldRootTolUlps(tmp_path):
    """Pins ``kHeldRootTolUlps`` (= 100.0 in src/held_engine.hpp): two coupled
    switches crossing within 40*eps (~9e-15) of t* = 0.5 are gathered into one
    G7 instant (refused as solver.branch_not_unique under D16), whereas a
    smaller root tolerance fails to gather them and misses the corner."""
    eps = float(np.finfo(float).eps)
    y0 = 1.0 + 40.0 * eps
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 th 0.5
end parameters
begin functions
    1 fx() if(Yobs > th, -1.0, 1.0)
    2 fy() if(Xobs > th, -1.0, 1.0)
end functions
begin species
    1 X() 1.0
    2 Y() {y0!r}
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
end groups
""",
    )
    with pytest.raises(SimulationError) as err:
        _sim(model).run(t_span=(0.0, 1.0), n_points=3, rtol=1e-10, atol=1e-12)
    assert err.value.code == "solver.branch_not_unique"


def test_pin_kHeldRestBand(tmp_path):
    """Pins ``kHeldRestBand`` (= 4.0 in src/held_engine.hpp) from both sides:
    at rtol=1e-8, atol=1e-10, th=10 (N=2), 4*sqrt(2)*(rtol*10+atol) ≈ 5.66e-7,
    so dl = 2e-7 is refused as come to rest while dl = 2e-6 runs cleanly."""

    def _asymp(dl: float, name: str):
        return _load_net(
            tmp_path,
            f"""\
begin parameters
    1 k 2.0
    2 th 10.0
    3 dl {dl}
end parameters
begin functions
    1 fx() k * (th - dl - Xobs)
    2 fy() if(Xobs >= th, 5.0, 1.0)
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
    2 Yobs 2
end groups
""",
            name,
        )

    # dl = 2e-7 < 5.66e-7: X settles inside the 4*sqrt(N) rest band -> refused
    with pytest.raises(SimulationError, match="come to rest on the surface"):
        _sim(_asymp(2e-7, "rest_hit.net")).run(
            t_span=(0.0, 20.0), n_points=41, rtol=1e-8, atol=1e-10
        )

    # dl = 2e-6 > 5.66e-7: X settles outside the 4*sqrt(N) rest band -> runs cleanly
    ok = _sim(_asymp(2e-6, "rest_clear.net")).run(
        t_span=(0.0, 20.0), n_points=41, rtol=1e-8, atol=1e-10
    )
    assert np.asarray(ok.species)[-1, 1] == pytest.approx(20.0, rel=1e-7)


def _resting_latch(tmp_path, start: str, condition: str, push: float) -> bngsim.Model:
    """X comes to rest 2e-7 short of the threshold at 10, from below or from
    above. Past the threshold ``push`` is added to X's rate, and Y's rate goes
    from 1 to 5."""
    x0, rest = {"below": ("0.0", "10.0 - 2e-7"), "above": ("20.0", "10.0 + 2e-7")}[start]
    return _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k 2.0
    2 push {push}
    3 fast 5.0
end parameters
begin functions
    1 fx() k*({rest} - Xobs) + if({condition}, push, 0)
    2 fy() if({condition}, fast, 1.0)
end functions
begin species
    1 X() {x0}
    2 Y() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
end groups
""",
    )


@pytest.mark.parametrize("params", [None, ["fast"]], ids=["plain", "columns"])
@pytest.mark.parametrize(
    ("start", "condition", "push"),
    [
        ("below", "Xobs > 10", 1.0),
        ("below", "10 < Xobs", 1.0),
        ("above", "Xobs < 10", -1.0),
        ("above", "10 > Xobs", -1.0),
    ],
)
def test_a_state_resting_on_a_latch_is_refused(tmp_path, start, condition, push, params):
    """Contract G9: a state at rest within the run's tolerance of a surface is
    refused, and never takes the far branch silently. Past this threshold the
    rate law carries X further away, so a state that rounding puts across does
    not come back. The held engine took any motion on the far side, away as well
    as back, for one that settles the side, and refused none of these."""
    model = _resting_latch(tmp_path, start, condition, push)
    kw = {} if params is None else {"sensitivity_params": params}
    with pytest.raises(SimulationError, match="come to rest on the surface"):
        _sim(model, **kw).run(t_span=(0.0, 20.0), n_points=41, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(
    ("start", "condition", "push"),
    [
        ("below", "Xobs > 10", -1.0),
        ("below", "10 < Xobs", -1.0),
        ("above", "Xobs < 10", 1.0),
        ("above", "10 > Xobs", 1.0),
    ],
)
def test_a_state_the_far_side_pushes_back_is_not_refused(tmp_path, start, condition, push):
    """The same state where the rate law past the threshold pushes X back: the
    side it is on is the model's, and the run is answered."""
    got = _sim(_resting_latch(tmp_path, start, condition, push)).run(
        t_span=(0.0, 20.0), n_points=41, rtol=1e-8, atol=1e-10
    )
    np.testing.assert_allclose(np.asarray(got.species)[-1], [10.0, 20.0], rtol=1e-7)


@pytest.mark.parametrize("switches", ["live", "held"])
@pytest.mark.parametrize("x0", [3, 15])
@pytest.mark.parametrize(
    ("condition", "end"), [("X > 10", 9.5), ("X >= 10", 10.5), ("X < 10", 10.5), ("X <= 10", 9.5)]
)
def test_an_event_that_puts_a_state_on_a_latch_is_answered(condition, end, x0, switches):
    """The event sets X to its threshold exactly, and the rate law carries it away on
    either side. The condition as written says which side it is on, so this is no rest,
    whichever side X came from."""
    true, false = (0.1, -0.1) if ">" in condition else (-0.1, 0.1)
    model = bngsim.Model.from_antimony_string(
        f"species X = {x0};\nX' = piecewise({true}, {condition}, {false});\n"
        "E: at (time >= 5): X = 10;\n"
    )
    got = bngsim.Simulator(model, method="ode", switches=switches).run(
        t_span=(0.0, 10.0), n_points=11, rtol=1e-8, atol=1e-10
    )
    assert np.asarray(got.species)[-1, 0] == pytest.approx(end, rel=1e-8)


def _moving_threshold(
    tmp_path,
    *,
    rest: float,
    amp: float = 0.0,
    fall: float = 0.0,
    k: float = 0.5,
    up: float = 1e-6,
    thr: str = "50 + amp*sin(10*time()) - fall*time()",
) -> bngsim.Model:
    """X comes to rest at ``rest`` under a threshold that starts at 50, swings by
    ``amp`` and falls at ``fall``. Past it ``up`` is added to X's rate, and Y's rate
    goes from 1 to 5."""
    return _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k {k!r}
    2 rest {rest!r}
    3 amp {amp!r}
    4 fall {fall!r}
    5 up {up!r}
    6 fast 5.0
end parameters
begin functions
    1 thr() {thr}
    2 fx() k*(rest - Xobs) + if(Xobs > thr(), up, 0)
    3 fy() if(Xobs > thr(), fast, 1)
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
    2 Yobs 2
end groups
""",
    )


@pytest.mark.parametrize("params", [None, ["fast"]], ids=["plain", "columns"])
@pytest.mark.parametrize("n_points", [2, 13])
def test_a_threshold_that_falls_past_a_resting_state_is_crossed(tmp_path, n_points, params):
    """Issue #1451. The threshold reaches X at t = 100. A little before, the error of a
    step carries X across it, while the flow there still takes X down: no crossing. The
    engine kept that step, and with it the wrong side, where nothing looks for the real
    crossing: Y ended at 6000. The time of the crossing is known to the tolerance over the
    threshold's speed, about 50 here, so Y is to about 200."""
    model = _moving_threshold(tmp_path, rest=50 - 1e-3, amp=0.0, fall=1e-5)
    kw = {} if params is None else {"sensitivity_params": params}
    got = _sim(model, **kw).run(t_span=(0.0, 6000.0), n_points=n_points, rtol=1e-5, atol=1e-5)
    assert np.asarray(got.species)[-1, 1] == pytest.approx(100 + 5 * 5900, rel=1e-2)
    if params is not None:
        assert np.asarray(got.sensitivities)[-1, 1, 0] == pytest.approx(5900, rel=1e-2)


@pytest.mark.parametrize("params", [None, ["fast"]], ids=["plain", "columns"])
def test_a_step_from_a_false_crossing_does_not_hide_the_real_one(tmp_path, params):
    """Issue #1451. As above, but the step after the false crossing goes over the
    threshold again, and further, from a start just past it. The screen looked for a
    return first and saw none, so the run stayed past the threshold on the rate law from
    before it, and Y came out near a fifth of what it is. Which runs meet this hangs on
    rounding, so many are tried. The threshold goes on past X by more than the tolerance
    leaves in each, so each crossing is the model's, and none is refused as a rest."""
    cases = [  # k, distance of the rest from the threshold at t = 0, its speed, tolerance, end
        (0.6878, 0.002541, 3.404e-07, 1.571e-05, 81981),
        (0.2814, 0.004062, 1.412e-05, 3.195e-05, 3481.9),
        (0.1457, 0.007271, 3.223e-05, 2.492e-06, 4127.9),
        (9.658, 0.0001847, 9.027e-07, 3.099e-07, 3208.6),
        (6.21, 0.0001336, 8e-06, 7.995e-07, 122.75),
        (0.2164, 0.001342, 5.769e-07, 2.097e-05, 15760),
        (3.582, 0.0007439, 1.952e-06, 4.809e-06, 2310.3),
        (0.6461, 0.002236, 2.24e-06, 5.8e-05, 9888.1),
        (0.3702, 0.0022, 2.993e-06, 5.03e-05, 8898.2),
        (0.4979, 0.00344, 3.813e-05, 6.07e-06, 685.29),
        (0.3331, 0.004235, 1.689e-05, 7.806e-06, 2429.5),
        (4.551, 0.000104, 4.66e-06, 5.548e-07, 98.842),
        (7.68, 0.001947, 7.892e-05, 2.874e-05, 291.77),
        (1.281, 0.0005339, 1.502e-07, 1.59e-06, 32987),
        (0.1431, 0.0008233, 5.471e-06, 6.414e-07, 2786.3),
        (1.697, 0.001057, 1.932e-06, 1.263e-05, 4641.4),
        (4.064, 0.004744, 1.675e-05, 2.642e-05, 5130.2),
        (1.619, 0.001125, 6.992e-07, 3.747e-06, 13797),
        (5.78, 0.008193, 9.427e-06, 5.511e-06, 9093.1),
        (0.5385, 0.0007429, 9.081e-07, 1.242e-05, 7787),
        (0.02568, 0.004109, 5.708e-06, 5.671e-06, 6723.8),
        (0.5352, 0.001205, 3.63e-07, 1.845e-05, 29366),
        (2.525, 0.0001771, 5.795e-06, 1.835e-06, 179.83),
        (4.904, 0.003437, 5.062e-06, 2.175e-05, 12988),
        (1.112, 0.009408, 0.0002102, 3.483e-05, 193.28),
        (1.759, 0.009079, 0.0003049, 9.558e-06, 332.78),
    ]
    kw = {} if params is None else {"sensitivity_params": params}
    for k, gap, fall, tol, t_end in cases:
        model = _moving_threshold(tmp_path, rest=50 - gap, amp=0.0, fall=fall, k=k)
        got = _sim(model, **kw).run(t_span=(0.0, t_end), n_points=2, rtol=tol, atol=tol)
        # X nears its rest as 50*exp(-k*t) and the threshold falls to it.
        lo, hi = 0.0, t_end
        for _ in range(80):
            mid = (lo + hi) / 2
            if gap + (50 - gap) * math.exp(-k * mid) > fall * mid:
                lo = mid
            else:
                hi = mid
        exact = hi + 5 * (t_end - hi)
        assert np.asarray(got.species)[-1, 1] == pytest.approx(exact, rel=0.05), (
            k,
            gap,
            fall,
            tol,
        )


def test_a_rest_under_a_swinging_threshold_is_refused(tmp_path):
    """Contract G9. X rests 1e-7 under the lowest point of a threshold that swings by
    1e-6, at a tolerance of 2e-5. The threshold's own motion brings it towards X by
    more than a tolerance over the run, and takes it back: this is no slow crossing,
    and the side X is on is not known. Answered, Y came out four times too large."""
    model = _moving_threshold(tmp_path, rest=50 - 1.1e-6, amp=1e-6, fall=0.0)
    with pytest.raises(SimulationError, match="come to rest on the surface"):
        _sim(model).run(t_span=(0.0, 200.0), n_points=11, rtol=4.6e-7, atol=4.6e-7)


def _y_or_refused(tmp_path, t_end, n_points, tol, params=None, **threshold):
    """Y at the end, or None where the run is refused for its rest."""
    kw = {} if params is None else {"sensitivity_params": params}
    sim = _sim(_moving_threshold(tmp_path, **threshold), **kw)
    try:
        got = sim.run(t_span=(0.0, t_end), n_points=n_points, rtol=tol, atol=tol)
    except SimulationError as refused:
        assert "come to rest on the surface" in str(refused)
        return None
    return float(np.asarray(got.species)[-1, 1])


@pytest.mark.parametrize("params", [None, ["fast"]], ids=["plain", "columns"])
@pytest.mark.parametrize("tol", [1e-7, 1e-8, 1e-9, 1e-10])
def test_a_threshold_that_swings_by_less_than_the_tolerance_is_no_crossing(tmp_path, tol, params):
    """Contract G9, issue #1451. X rests 1e-11 under the lowest point of a threshold that
    swings by 1e-6, and never crosses it. The solver's error puts X across, and past it the
    rate law keeps X there. The threshold goes by faster than a tolerance over the run, which
    was read as a crossing of the model's own, so Y came out up to five times too large with
    no error. Whether a run gets that far is decided by rounding: each is right or refused."""
    refused = 0
    for t_end in (25.0, 27.0, 30.0, 36.0, 60.0, 90.0, 150.0):
        for n_points in (2, 5):
            y = _y_or_refused(
                tmp_path, t_end, n_points, tol, params, rest=50 - 1.00001e-6, amp=1e-6
            )
            assert y is None or y == pytest.approx(t_end, rel=1e-6), (t_end, n_points)
            refused += y is None
    assert refused > 0


@pytest.mark.parametrize("params", [None, ["fast"]], ids=["plain", "columns"])
@pytest.mark.parametrize("up", [-1e-6, 0.0, 1e-6])
def test_a_threshold_that_swings_by_more_than_the_tolerance_is_crossed(tmp_path, up, params):
    """The threshold swings by 1e-2 and takes X over for a third of each period, whatever
    the rate law past it does to X: these crossings are the model's, and none is refused."""
    rest, t_end = 50 - 5e-3, 60.0
    y = _y_or_refused(tmp_path, t_end, 2, 1e-8, params, rest=rest, amp=1e-2, up=up)
    t = (np.arange(1_000_000) + 0.5) * (t_end / 1e6)
    over = rest * (1 - np.exp(-0.5 * t)) > 50 + 1e-2 * np.sin(10 * t)
    assert y == pytest.approx(t_end * (1 + 4 * over.mean()), rel=1e-4)


@pytest.mark.parametrize(
    ("up", "answered", "params"),
    [
        (-1.0, True, None),  # it slides, where columns are refused
        (0.0, True, None),
        (0.0, True, ["fast"]),
        (1.0, False, None),
        (1.0, False, ["fast"]),
    ],
)
def test_a_threshold_that_only_touches_a_state(tmp_path, up, answered, params):
    """Contract G9 and D14. The threshold comes down to 1e-6 below X at t = 60, far less than
    the tolerance leaves, and goes up again. Where the rate law past it takes X on with it, one
    touch decides the rest of the run, and rounding decides the touch: refused, unless the
    solver steps over the touch and does not see it. Where that rate law pushes X back, or does
    nothing to it, X is on its own side again a moment later."""
    y = _y_or_refused(
        tmp_path, 100.0, 2, 1e-6, params, rest=50.0, up=up, thr="50 - 1e-6 + 1e-3*(time() - 60)^2"
    )
    assert y == pytest.approx(100.0, abs=3.0) or (y is None and not answered)


@pytest.mark.parametrize("up", [-1.0, -1e-2, -1e-4])
def test_a_threshold_that_swings_past_a_state_pushed_back_is_not_refused(tmp_path, up):
    """Issue #1451. As above, where the rate law past the threshold pushes X back: whatever
    the solver's error does to X, it returns, so every run is answered, and right."""
    for amp in (1e-6, 1e-8, 0.0):
        for t_end in (25.0, 36.0, 60.0, 150.0):
            for tol in (1e-7, 1e-9):
                y = _y_or_refused(tmp_path, t_end, 2, tol, rest=50 - amp - 1e-11, amp=amp, up=up)
                assert y == pytest.approx(t_end, rel=1e-2), (amp, t_end, tol)


def test_a_swinging_threshold_without_a_derivative_is_no_crossing():
    """Issue #1451. As above, where the threshold reads `rateOf(P)`. The engine has no formula
    for how fast it moves, so nothing but its values says that it moves with the time."""
    pytest.importorskip("antimony")
    refused = 0
    for f in ("sin(10*time)", "sin(time)"):
        model = bngsim.Model.from_antimony_string(
            f"""\
model swings_by_rateof
    X = 0
    Y = 0
    P = 0
    X' = 0.5*(49.9999989999 - X) + piecewise(1e-6, X > thr, 0)
    P' = 1e-12*{f}
    thr := 50 + 1e6*rateOf(P)
    Y' = piecewise(5, X > thr, 1)
end
"""
        )
        for t_end in (25.0, 27.0, 30.0, 36.0, 60.0, 90.0, 150.0):
            for tol in (1e-7, 1e-8, 1e-9):
                try:
                    got = _sim(model.clone()).run(
                        t_span=(0.0, t_end), n_points=2, rtol=tol, atol=tol
                    )
                except SimulationError as error:
                    assert "come to rest on the surface" in str(error)
                    refused += 1
                else:
                    y = np.asarray(got.species)[-1, 1]
                    assert y == pytest.approx(t_end, rel=1e-6), (f, t_end, tol)
    assert refused > 0


@pytest.mark.parametrize("params", [None, ["fast"]], ids=["plain", "columns"])
def test_a_crossing_just_made_is_not_doubted_at_another_switch(tmp_path, params):
    """Issue #1451. X rises through a moving threshold, past which its rate law takes it up
    faster, and Z crosses its own threshold a moment later, with X still within a tolerance of
    the first. That tells nothing new about X, which the model has already taken across."""
    t_cross = 5 / (1 - 1e-3)  # 45 + t = 50 + 0.001*t
    for tol in (1e-6, 1e-8):
        for share in (0.003, 0.03, 0.1, 0.3, 0.6):
            t_z = t_cross + share * 200 * tol
            model = _load_net(
                tmp_path,
                f"""\
begin parameters
    1 fast 5.0
    2 z_on {10 * math.expm1(0.1 * t_z)!r}
end parameters
begin functions
    1 thr() 50 + 0.001*time()
    2 fx() 1 + if(Xobs > thr(), 0.5, 0)
    3 fy() if(Xobs > thr(), fast, 1) + if(Zobs > z_on, 1, 0)
    4 fz() 1 + 0.1*Zobs
end functions
begin species
    1 X() 45.0
    2 Y() 0.0
    3 Z() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
    3 0 3 fz
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
    3 Zobs 3
end groups
""",
            )
            kwargs = {} if params is None else {"sensitivity_params": params}
            got = bngsim.Simulator(model, method="ode", switches="held", **kwargs).run(
                t_span=(0.0, 10.0), n_points=3, rtol=tol, atol=tol
            )
            want = t_cross + 5 * (10 - t_cross) + (10 - t_z)
            assert np.asarray(got.species)[-1, 1] == pytest.approx(want, rel=1e-4), (tol, share)


def test_a_flow_that_dies_away_does_not_carry_a_state_over(tmp_path):
    """Issue #1451. The threshold is written with the time but stands still, and X comes to it
    ever more slowly without getting there. X's speed where the solver's error puts it across,
    kept up for the rest of the run, would take it well past. It does not last that long."""
    for k in (0.3, 0.8, 1.4, 5.1, 11.4, 19.8):
        for tol in (1e-6, 1e-7, 1e-8, 1e-9):
            y = _y_or_refused(tmp_path, 60.0, 2, tol, rest=50.0, k=k, up=0.0)
            assert y is None or y == pytest.approx(60.0, rel=1e-6), (k, tol)


@pytest.mark.parametrize("rtol", [1e-6, 1e-8])
def test_a_slow_approach_to_a_latch_is_not_a_rest(tmp_path, rtol):
    """Contract G9, issue #1991. A climbs at rtol/10 to its threshold at 5,
    which it reaches at t = 1000 of 1100, and past it the rate law carries it on
    to 6. The rows at 953 and 990 find it within the tolerance of the threshold,
    moving by less than the band, but its own side carries it across: it is no
    more at rest than on two rows."""
    rate = 0.1 * rtol
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 r {rate!r}
end parameters
begin functions
    1 fA() if(Aobs < 5, r, 6 - Aobs)
end functions
begin species
    1 A() {5.0 - 1e3 * rate!r}
end species
begin reactions
    1 0 1 fA
end reactions
begin groups
    1 Aobs 1
end groups
""",
    )
    got = _sim(model).run(t_span=(0.0, 1100.0), n_points=31, rtol=rtol, atol=rtol * 1e-2)
    assert np.asarray(got.species)[-1, 0] == pytest.approx(6.0, abs=1e3 * rtol)


# ── Review regressions (nested ==, transitive rateOf/deps, rateOf cache) ────


def test_equality_wrapping_inner_state_switch_is_dependent():
    """Compare('=='/'!=') wrapping an inner switch must become a HeldDependent,
    not a CVODES root with a live if() residual."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        """\
model eq_inner
    X = 1.0
    Y = 0.0
    X' = -X
    Y' = piecewise(2.0, piecewise(1.0, X < 0.5, 0.0) == 1.0, 1.0)
end
"""
    )
    sim = _sim(model)
    assert len(sim._held._tables.roots) == 1
    assert len(sim._held._tables.dependents) == 1
    held = sim.run(t_span=(0.0, 2.0), n_points=11, **TIGHT)
    live = bngsim.Simulator(model, method="ode", switches="live").run(
        t_span=(0.0, 2.0), n_points=11, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-8, atol=1e-10
    )


def test_rateof_through_helper_function_is_rooted_and_crosses():
    """A switch reading rateOf(X) through an assignment-rule helper function
    must be rooted (not dropped as a dependent) and cross accurately."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        """\
model rateof_via_func_cross
    X = 1.0
    Z = 0.0
    v := rateOf(X)
    X' = -X + 0.3 + 0.5 * time
    Z' = piecewise(1.0, v < 0, 2.0)
end
"""
    )
    sim = _sim(model)
    assert len(sim._held._tables.roots) == 1
    held = sim.run(t_span=(0.0, 3.0), n_points=11, **TIGHT)
    live = bngsim.Simulator(model, method="ode", switches="live").run(
        t_span=(0.0, 3.0), n_points=11, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


def test_reverse_declared_dependent_function_chain_sorts_topologically():
    """Chained dependent switches through functions declared in reverse order
    must sort in topological order (inner before outer) and match live."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        """\
model chain_deps_4
    X = 1.0
    Y = 0.0
    f4 := piecewise(10.0, f3 > 5.0, 0.0)
    f3 := piecewise(10.0, f2 > 5.0, 0.0)
    f2 := piecewise(10.0, f1 > 0.5, 0.0)
    f1 := piecewise(1.0, X < 0.5, 0.0)
    X' = -X
    Y' = f4
end
"""
    )
    sim = _sim(model)
    # Dependents must be ordered inner -> outer: f1 before f2 before f3.
    probes = [d.probe_expr for d in sim._held._tables.dependents]
    assert len(probes) == 3
    assert "f1" in probes[0] and "f2" in probes[1] and "f3" in probes[2]
    held = sim.run(t_span=(0.0, 2.0), n_points=11, **TIGHT)
    live = bngsim.Simulator(model, method="ode", switches="live").run(
        t_span=(0.0, 2.0), n_points=11, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


def test_rateof_plan_cache_invalidates_when_kinetic_param_changes():
    """Changing a kinetic parameter that feeds rateOf(X) must invalidate the
    held plan cache so the starting branch reflects the new ODE rate."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        """\
model rateof_cache
    k = 1.0
    X = 1.0
    Z = 0.0
    X' = -k * X + 0.3
    Z' = piecewise(1.0, rateOf(X) < 0, 2.0)
end
"""
    )
    sim = _sim(model)
    sim.run(t_span=(0.0, 2.0), n_points=11, **TIGHT)
    model.set_param("k", 0.1)
    sim._held.sync_in()
    plan = sim._held.plan(0.0, 2.0, [1.0, 0.0])
    assert list(plan.branches) == [0.0]
    held = sim.run(t_span=(0.0, 2.0), n_points=11, start="initial", **TIGHT)
    live = bngsim.Simulator(model, method="ode", switches="live").run(
        t_span=(0.0, 2.0), n_points=11, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


def test_eq_and_ne_approached_from_off_surface_park_on_surface(tmp_path):
    """C++ review blocking #2: B == 0 and B != 0 approached from B(0) = 1.0
    must trigger root detection and park at B = 0 rather than running through."""
    for expr, fname in [
        ("if(Bobs == 0, 0, -1)", "eq_park.net"),
        ("if(Bobs != 0, -1, 0)", "ne_park.net"),
    ]:
        model = _load_net(
            tmp_path,
            f"""\
begin parameters
    1 k 1.0
end parameters
begin functions
    1 fb() {expr}
end functions
begin species
    1 B() 1.0
end species
begin reactions
    1 0 1 fb
end reactions
begin groups
    1 Bobs 1
end groups
""",
            fname,
        )
        res = _sim(model).run(t_span=(0.0, 2.0), n_points=21, **TIGHT)
        assert np.asarray(res.species)[-1, 0] == pytest.approx(0.0, abs=1e-10)


def test_partial_gradient_mixed_rateof_and_species_uses_directional_fallback():
    """Python review blocking #1a: X + rateOf(X) > 0 at t=0 has exact gdot=+3
    (not -1 from dropping rateOf(X)), so Y(1) = +10."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        """\
model mixed_rateof
    X = 1.0
    Y = 0.0
    X' = -1.0 + 4.0 * time
    Y' = piecewise(10.0, X + rateOf(X) > 0, -10.0)
end
"""
    )
    res = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    assert np.asarray(res.species)[-1, 1] == pytest.approx(10.0, rel=1e-7)


def test_partial_gradient_sum_and_avg_normalized_correctly(tmp_path):
    """Python review blocking #1b: sum(Yobs, Yobs) must be normalized before
    differentiation so Xobs + sum(Yobs, Yobs) > 3 picks +10."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k 1.0
end parameters
begin functions
    1 fx() -Xobs
    2 fy() 3.0 * Yobs
    3 fz() if(Xobs + sum(Yobs, Yobs) > 3.0, 10.0, -10.0)
end functions
begin species
    1 X() 1.0
    2 Y() 1.0
    3 Z() 0.0
end species
begin reactions
    1 0 1 fx
    2 0 2 fy
    3 0 3 fz
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
end groups
""",
    )
    res = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    assert np.asarray(res.species)[-1, 2] == pytest.approx(10.0, rel=1e-7)


@pytest.mark.parametrize("digits", [-1.0, 1.5], ids=["neg", "frac"])
def test_roundn_clamps_digits_matching_live(tmp_path, digits):
    """Python review blocking #2: roundn(Xobs, n) clamps digits to
    clamp(0, floor(n), 16), matching ExprTk and live runs."""
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 k 0.4
    2 n {digits}
end parameters
begin functions
    1 fy() roundn(Xobs, n)
end functions
begin species
    1 X() 3.2
    2 Y() 0.0
end species
begin reactions
    1 1 0 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
""",
        f"roundn_{digits}.net",
    )
    held = _sim(model).run(t_span=(0.0, 2.0), n_points=21, **TIGHT)
    live = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 2.0), n_points=21, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held.species), np.asarray(live.species), rtol=1e-7, atol=1e-9
    )


@pytest.mark.parametrize(
    "bad_expr", ["sqrt(-Xobs - 1.0)", "log(-Xobs)"], ids=["sqrt_neg", "log_neg"]
)
def test_nan_branch_on_surface_refuses_d8_not_slide(tmp_path, bad_expr):
    """C++ review blocking #5: entering a NaN/Inf branch on a surface must
    refuse with solver.branch_not_finite (D8), never held.slide."""
    model = _load_net(
        tmp_path,
        f"""\
begin parameters
    1 c 1.0
end parameters
begin functions
    1 fx() if(Xobs > 0, {bad_expr}, 1.0)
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
""",
    )
    with pytest.raises(SimulationError) as err:
        _sim(model).run(t_span=(0.0, 1.0), n_points=5, **TIGHT)
    assert err.value.code == "solver.branch_not_finite"


def test_scaled_pole_does_not_bypass_d8_via_flows_on_side(tmp_path):
    """C++ review blocking #8b: 1e5 + 1e-7/Xobs at X=0 is a pole and must
    still be refused as solver.branch_not_finite, not replaced by a fake
    one-sided limit. (With log(Xobs) for 1/Xobs the integral is finite, and
    test_held_first_flows.py has the run.)"""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 k 1.0
end parameters
begin functions
    1 fy() if(Xobs > 0, 1e5 + 1e-7 / Xobs, 0.0)
end functions
begin species
    1 X() 0.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 k
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    with pytest.raises(SimulationError) as err:
        _sim(model).run(t_span=(0.0, 1.0), n_points=5, **TIGHT)
    assert err.value.code == "solver.branch_not_finite"


def test_scaled_surface_atan_one_sided_limit(tmp_path):
    """C++ review blocking #8a: flows_on_side scales step by 1/||gx|| (unit
    normal), so g = 1e6*(Xobs - 1) with atan(1/(Xobs - 1)) reads -pi/2."""
    model = _load_net(
        tmp_path,
        """\
begin parameters
    1 neg1 -1.0
end parameters
begin functions
    1 fy() if(1e6 * (Xobs - 1.0) < 0, atan(1.0 / (Xobs - 1.0)), 1.0)
end functions
begin species
    1 X() 1.0
    2 Y() 0.0
end species
begin reactions
    1 0 1 neg1
    2 0 2 fy
end reactions
begin groups
    1 Xobs 1
end groups
""",
    )
    res = _sim(model).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    exact_y1 = -(math.pi / 4.0 + 0.5 * math.log(2.0))
    assert np.asarray(res.species)[-1, 1] == pytest.approx(exact_y1, rel=1e-7)


# ── What the search costs (issue #2477) ──────────────────────────────────────


@pytest.mark.parametrize("codegen", [False, True], ids=["interp", "compiled"])
def test_the_search_evaluates_only_what_its_conditions_read(codegen):
    """Every step is searched at ``kHeldScreenPoints`` points for a condition that turns and turns
    back. Each point evaluated every function of the model: 15 passes over them in each step,
    where the right-hand side takes about one. It evaluates what the conditions read, here one
    function of the forty."""
    functions = "".join(f"f{i} := X*{i} + 1\n" for i in range(40))
    model = bngsim.Model.from_antimony_string(
        "species X, N; X = 0; N = 0\n"
        + functions
        + "J0: -> X; 1 - X\n"
        + "J1: -> N; piecewise(1, f3 > 2, 0)\n"
        + "E1: at (X > 0.5): N = N + 1\n"
    )
    sim = _sim(model, codegen=codegen)
    core = sim._held.held.model._core
    before = core.function_pass_count
    res = sim.run(t_span=(0.0, 10.0), n_points=3, max_step=0.05, **TIGHT)
    passes = core.function_pass_count - before
    steps = res.solver_stats["n_steps"]
    assert steps > 200
    # X = 1 - exp(-t): it passes 1/2 at ln 2, and 1/3 at ln 1.5, where f3 passes 2.
    assert res.species["N"][-1] == pytest.approx(1 + 10 - math.log(1.5), rel=1e-8)
    assert passes < 2 * res.solver_stats["n_rhs_evals"] + 200, (passes, steps)


def test_a_row_evaluates_only_what_its_switches_read():
    """At every output row the run asks of each switch whether the state has come to rest on its
    surface, and took every function of the model for each of them: 101 rows and seven switches
    were 709 passes over 798 functions in BIOMD0000000469, whose run is three steps."""
    functions = "".join(f"f{i} := X*{i} + 1\n" for i in range(40))
    model = bngsim.Model.from_antimony_string(
        "species X, N; X = 0; N = 0\n"
        + functions
        + "J0: -> X; 1 - X\n"
        + "J1: -> N; piecewise(1, f3 > 2, 0) + piecewise(1, f4 > 9, 0) + piecewise(1, f5 > 9, 0)\n"
    )
    sim = _sim(model, codegen=True)
    core = sim._held.held.model._core
    passes = []
    for rows in (11, 211):
        model.reset()
        before = core.function_pass_count
        res = sim.run(t_span=(0.0, 10.0), n_points=rows, **TIGHT)
        passes.append(core.function_pass_count - before)
        assert res.species["N"][-1] == pytest.approx(10 - math.log(1.5), rel=1e-8)
    assert passes[1] < passes[0] + 200, passes
