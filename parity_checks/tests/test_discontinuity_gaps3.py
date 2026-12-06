"""The discontinuity suite's cases for the integrator contract's last gaps
(issue #2046, part 3): the compiled code's plain runs beside the interpreter's
on every state-switch case (G12), the JAX path and the steady-state solver
(G12, D9), N copies of one step switch, Zeno behaviour on a state switch (G10,
D6), the near ties and a joint classification with two solutions. The frame's
addition, ``Axes.plain_engines``, and each new reference are shown to do what
their cases rely on."""

from __future__ import annotations

import dataclasses
import math

import _closed_forms as CF
import _sweep as S
import bngsim
import numpy as np
import pytest
from _case import Axes, CaseError, Uniform, point
from _cases import BY_NAME, CASES, gap3
from _reference import Owed, Permitted
from _sweep import load

# ── G12: the compiled code's plain runs, twinned ────────────────────────────

TWINNED = [c for c in CASES if c.axes.plain_engines]


def test_every_state_switch_case_on_ode_is_twinned_on_the_compiled_code_or_says_why():
    for c in CASES:
        state = any(s.reads == "state" for s in c.switches)
        if not state or "ode" not in c.axes.engines:
            assert not c.axes.plain_engines, c.name
            continue
        if c.name in gap3.UNTWINNED:
            assert not c.axes.plain_engines, c.name
        else:
            assert c.axes.plain_engines == (gap3.TWIN,), c.name
    # The list names every state-switch case an ODE engine runs that has no
    # twin, each for the reason it gives.
    ode = {"ode", gap3.TWIN, "ode-interpreted"}
    untwinned = {
        c.name
        for c in CASES
        if any(s.reads == "state" for s in c.switches)
        and ode & set(c.axes.engines)
        and not c.axes.plain_engines
    }
    assert set(gap3.UNTWINNED) == untwinned
    assert {"ode-interpreted", gap3.TWIN} <= set(BY_NAME["cube_switch"].axes.engines)
    assert all(s for s in BY_NAME["graze_exact"].axes.sens)
    for n in (300, 3000):
        assert len(BY_NAME[f"many_switches_{n}"].observe) == 2 * n >= 256
    assert len(TWINNED) == 73


@pytest.mark.parametrize("case", TWINNED, ids=lambda c: c.name)
def test_a_twin_is_each_plain_ode_point_on_the_compiled_code_with_its_mark(case):
    pts = case.points()
    plain = {dataclasses.replace(p, engine="x") for p in pts if not p.sens and p.engine == "ode"}
    twins = [p for p in pts if p.engine == gap3.TWIN]
    assert all(not p.sens for p in twins)
    # Every plain point of the sweep's product has its twin; an ode point a flip
    # leaves out keeps its twin, which the draws judge on its own runs.
    product = {
        dataclasses.replace(p, engine="x")
        for p in case._product()
        if not p.sens and p.engine == "ode"
    }
    twinned = {
        dataclasses.replace(p, engine="x") for p in case._product() if p.engine == gap3.TWIN
    }
    assert twinned == product and plain <= product
    for p in twins:
        ode = case.key(dataclasses.replace(p, engine="ode"))
        twin = case.key(p)
        assert twin == ode + ",engine=ode-compiled"
        if ode in case.known:
            assert case.known[twin].issue == case.known[ode].issue
    assert sum(p.engine == gap3.TWIN for p in case.slice) == 1


def test_the_compiled_twin_has_its_own_convergence_rows():
    c = BY_NAME["step_state"]
    keys = c.all_keys()
    assert "step_state|converge,grid=u31,sens=none,engine=ode-compiled" in keys
    assert "step_state|converge,grid=u31,sens=none" in keys
    assert not any("engine=ode-compiled" in k and "sens=k1" in k for k in keys)


@pytest.mark.parametrize("case", TWINNED, ids=lambda c: c.name)
def test_odes_plain_runs_are_the_interpreters_on_every_twinned_case(case):
    """What makes the twin the one pair ``ode`` lacks: ``ode``'s plain runs on
    these models, all under 256 species, are ExprTk's (``_sweep.codegen_of``),
    while bngsim's default, which compiles every model since #2167, is the
    twin's."""
    model = load(case)
    assert S.codegen_of("ode", model, ()) is False
    sim = bngsim.Simulator(model, method="ode", codegen=S.codegen_of("ode", model, ()))
    assert sim.codegen_backend == "exprtk", case.name
    assert len(model.species_names) < 256
    assert bngsim.Simulator(load(case, "the default"), method="ode").codegen_backend != "exprtk"


def test_odes_column_runs_are_the_compiled_codes_and_the_interpreter_takes_none():
    case = BY_NAME["step_state"]
    model = load(case, S.slot("ode", ("k1",)))
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k1"])
    assert sim.codegen_backend == "cc"
    with pytest.raises(bngsim.UsageError, match="requires code generation"):
        bngsim.Simulator(model, method="ode", sensitivity_params=["k1"], codegen=False)


def test_a_column_run_leaves_odes_plain_runs_on_the_interpreter():
    """bngsim keeps the code a column run compiles on the model, and a plain
    run on that model runs it: one model a case shared put ``ode``'s plain
    points on the compiled code once any column run (or ``warm``) had come
    first in their process. Each run type has its own model."""
    case = BY_NAME["step_state"]
    row = case.rows()[0]
    for key in [k for k in S._MODELS if k[0] == case.name]:
        del S._MODELS[key]  # this process's models of the case, afresh
    S.warm(case, row)
    # warm() prepares the twin's compiled code on the twin's own model.
    twin = bngsim.Simulator(load(case, S.slot(gap3.TWIN, ())), method="ode")
    assert twin.codegen_backend == "cc"
    pts = {(p.engine, bool(p.sens)): p for p in case._product(row) if p.rtol == 1e-6}
    backend = {k: S.run_point(case, p).backend for k, p in pts.items()}
    assert backend == {
        ("ode", True): "cc",
        ("ode", False): "exprtk",
        (gap3.TWIN, False): "cc",
    }
    shared = load(case, "shared, as before")
    bngsim.Simulator(shared, method="ode", sensitivity_params=["k1"])
    assert bngsim.Simulator(shared, method="ode").codegen_backend == "cc"  # what it fixes


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(plain_engines=("ode-compiled", "ode-compiled")), "once each"),
        (dict(plain_engines=("ode",)), "none of them among its engines"),
        (dict(plain_engines=("diffrax",)), "ode-compiled or ode-interpreted"),
        (dict(plain_engines=("ode-compiled",), engines=("ode-interpreted",)), "has none"),
        (dict(plain_engines=("ode-compiled",), sens=(("k1",),)), "has none"),
    ],
)
def test_plain_engines_written_wrongly_are_refused(change, message):
    base = BY_NAME["step_state"]
    axes = dataclasses.replace(base.axes, **change)
    with pytest.raises(CaseError, match=message):
        dataclasses.replace(base, axes=axes, known={}, exclude={}).validate()


def test_a_slice_that_never_takes_its_twin_is_refused():
    base = BY_NAME["step_state"]
    slice_ = tuple(p for p in base.slice if p.engine != gap3.TWIN)
    with pytest.raises(CaseError, match="never takes engine"):
        dataclasses.replace(base, slice=slice_).validate()


def test_plain_engines_leave_a_case_with_none_unchanged():
    c = BY_NAME["time_window"]
    assert not c.axes.plain_engines
    assert {p.engine for p in c.points()} == {"ode"}
    assert Axes().plain_engines == ()


# ── G12, D9: the JAX path and the steady-state solver ───────────────────────


def test_the_jax_path_owes_its_refusal_of_a_state_switch_by_name():
    ref = BY_NAME["diffrax_state"].reference
    owed = ref.owed({"k1": 0.2, "k2": 1.0, "th": 3.0}, ())
    assert (owed.refusal, owed.code) == ("UsageError", "usage.method_unsupported")
    # Its crossing is declared all the same.
    assert ref.crossings({"k1": 0.2, "k2": 1.0, "th": 3.0}, (0.0, 30.0)) == (
        pytest.approx(math.log(10 / 3) / 0.2),
    )
    assert BY_NAME["diffrax_window"].reference.owed({"kx": 1.0}, ()) is None


@pytest.mark.parametrize(
    ("over", "rest"),
    [
        ({}, 1.0),  # s_hi/kd short of th: on the branch it starts on
        ({"s_hi": 2.0, "s_lo": 1.8}, 1.8),  # past th, on the other branch
        ({"s_hi": 2.0}, 1.5),  # each side's flow into th: a slide's rest
        ({"s_hi": 3.0, "s_lo": 1.0}, 1.5),
    ],
)
def test_the_switchs_rest_is_on_the_branch_its_signs_agree_with_or_on_the_slide(over, rest):
    p = {**gap3.SWITCH_PARAMS, **over}
    assert gap3._switch_rest(p) == {"X()": rest}
    # The rest is a rest of the flow on its side, or a slide's: flows point in.
    x = rest
    if x != p["th"]:
        src = p["s_hi"] if x < p["th"] else p["s_lo"]
        assert src - p["kd"] * x == pytest.approx(0.0)
    else:
        assert p["s_hi"] - p["kd"] * x > 0 > p["s_lo"] - p["kd"] * x


def test_newton_owes_a_refusal_on_the_slide_and_integration_its_rest():
    slide = BY_NAME["steady_slide"]
    newton = BY_NAME["steady_slide_newton"]
    for row in slide.rows():
        p = slide.values(row)
        assert slide.reference.owed(p, ()) is None
        assert slide.reference.fn(p) == {"X()": p["th"]}
        owed = newton.reference.owed(p, ())
        assert isinstance(owed, Owed) and owed.refusal == "SimulationError" and not owed.code
    assert {g.method for g in slide.axes.grids} == {"integration"}
    assert {g.method for g in newton.axes.grids} == {"newton"}
    with pytest.raises(ValueError, match="s_lo/kd < th < s_hi/kd"):
        gap3._slide_rest({**gap3.SWITCH_PARAMS})


def test_the_clock_windows_rest_is_the_windows_exposure():
    """A decays at k while the clock c = kc*t is inside (c1, c2): its rest is
    exp(-k times the time spent there), measured here on a fine grid of t, not
    from the reference's formula."""
    c = BY_NAME["steady_clock_window"]
    t = np.linspace(0.0, 30.0, 3_000_001)
    for row in c.rows():
        p = c.values(row)
        inside = (p["kc"] * t > p["c1"]) & (p["kc"] * t < p["c2"])
        exposure = p["k"] * np.count_nonzero(inside) * (t[1] - t[0])
        rest = c.reference.fn(p)
        assert rest["A()"] == pytest.approx(math.exp(-exposure), rel=5e-3)
        assert rest["B()"] == pytest.approx(1.0 - rest["A()"]) and rest["D()"] == 0.0
    # Its clocks run at rates other than 1, which #1794's case does not.
    assert {c.values(r)["kc"] for r in c.rows()} == {2.0, 0.5}


# ── #1781's "many switches": N copies of one step switch ────────────────────


def test_the_many_switches_text_is_n_copies_of_one_step_switch(tmp_path):
    text = gap3.many_net(3)
    assert "if(X2obs<th,k1,0)" in text and "xi2 x0*exp(s*2/3)" in text
    path = tmp_path / "many3.net"
    path.write_text(text)
    m = bngsim.Model.from_net(str(path))
    assert sorted(m.species_names) == sorted(f"{x}{i}()" for x in "XY" for i in range(3))
    m.set_param("s", 0.0)
    assert np.allclose(np.asarray(m.get_state(), float)[:3], 2.0)


@pytest.mark.parametrize("s", [4.0, 0.0])
def test_the_many_switches_columns_are_their_species_derivatives(s):
    cf = CF.many_switches(5)
    p = {"k": 0.2, "th": 0.8, "k1": 1.0, "x0": 2.0, "s": s}
    t = np.array([0.0, 2.0, 5.0, 11.0, 20.0, 29.0])
    x, cols = cf.fn(p, t, "right")
    for q in ("k", "th", "k1"):
        h = 1e-6 * p[q]
        up = cf.fn({**p, q: p[q] + h}, t, "right")[0]
        down = cf.fn({**p, q: p[q] - h}, t, "right")[0]
        for name in x:
            fd = (up[name] - down[name]) / (2 * h)
            np.testing.assert_allclose(cols[(name, q)], fd, rtol=1e-6, atol=1e-9, err_msg=name)
    ti = cf.crossings(p, (0.0, 30.0))
    assert len(ti) == (5 if s else 1)
    assert min(ti) == pytest.approx(math.log(2.0 / 0.8) / 0.2)


def test_n_copies_run_at_three_sizes_and_the_largest_runs_plain_at_one_rtol():
    sizes = {c.name: c for c in CASES if c.name.startswith("many_switches_")}
    assert set(sizes) == {"many_switches_30", "many_switches_300", "many_switches_3000"}
    big = sizes["many_switches_3000"]
    assert big.axes.rtol == (1e-8,) and big.axes.sens == ((),)
    assert len(big.observe) == 6000
    for c in sizes.values():
        assert {dict(r).get("s", 4.0) for r in c.rows()} == {4.0, 0.0}


# ── G10, D6: Zeno behaviour on a state switch ───────────────────────────────


@pytest.mark.parametrize(("a", "b"), [(2.0, 1.0), (3.0, 1.0), (1.25, 1.0)])
def test_the_twisting_oscillators_gaps_shrink_geometrically_toward_t_inf(a, b):
    p = {"a": a, "b": b, "x0": 0.5, "v0": 1.0}
    cross, t_inf = CF._twist(p)
    q = math.sqrt((a - b) / (a + b))
    gaps = np.diff(cross)
    # After the first turn, each gap is q times the one two before it, where
    # the gaps are wide enough for their times' rounding not to show.
    wide = gaps[1:-2] > 1e-9 * t_inf
    assert wide.sum() > 20
    np.testing.assert_allclose((gaps[3:] / gaps[1:-2])[wide], q, rtol=1e-6)
    assert cross[-1] < t_inf < cross[-1] + 1e-11 * t_inf
    assert t_inf == CF.twisting_tinf(p)


def test_the_twisting_oscillators_crossings_lie_on_its_surfaces():
    """Integrate it by hand from crossing to crossing: x' = v, v' = -a sign(x)
    - b sign(v), each piece a parabola; each listed time puts x or v on 0."""
    a, b, x, v = 2.0, 1.0, 0.5, 1.0
    cross, _ = CF._twist({"a": a, "b": b, "x0": x, "v0": v})
    t = 0.0
    for tc in cross[:20]:
        # On a surface, the side the next piece takes is the one the flow
        # carries it to: x's is v's sign, and v's (at a peak) is against x's.
        sx = math.copysign(1, x) if x else math.copysign(1, v)
        sv = math.copysign(1, v) if v else -sx
        acc = -a * sx - b * sv
        dt = tc - t
        x, v = x + v * dt + 0.5 * acc * dt * dt, v + acc * dt
        assert min(abs(x), abs(v)) < 1e-9, (tc, x, v)
        x = 0.0 if abs(x) < 1e-9 else x
        v = 0.0 if abs(v) < 1e-9 else v
        t = tc


def test_every_twisting_window_reaches_t_inf_and_owes_d6s_refusal():
    c = BY_NAME["zeno_state"]
    for row in c.rows():
        p = c.values(row)
        assert CF.twisting_tinf(p) < c.window(p)[1]
        for sens in c.axes.sens:
            owed = c.reference.owed(p, sens)
            assert (owed.refusal, owed.code) == ("SimulationError", "solver.chattering")
        assert len(c.reference.crossings(p, c.window(p))) > 50
    with pytest.raises(ValueError, match="a > b > 0"):
        CF._twist({"a": 1.0, "b": 1.0, "x0": 0.5, "v0": 1.0})


# ── A joint classification with two solutions ───────────────────────────────


def test_the_joint_corner_owes_branch_not_unique_and_only_at_its_corner():
    jc = CF.joint_corner()
    for p, q in ((-1.0, -1.0), (-2.0, -0.5)):
        at = {"c1": 1.37, "c2": 1.37, "p": p, "q": q}
        for sens in ((), ("p", "q"), ("c1", "c2")):
            owed = jc.owes(at, sens)
            assert (owed.refusal, owed.code) == ("SimulationError", "solver.branch_not_unique")
        assert jc.crossings_fn(at) == (1.37,)
        # Two solutions, as joint_pair's reference counts them, which refuses.
        with pytest.raises(Exception, match="2 solutions"):
            CF.joint_pair().fn(at, np.array([0.0, 5.0]), "right")
    for bad in ({"p": 2.0}, {"q": 0.5}, {"c2": 2.05}):
        with pytest.raises(ValueError, match="joint_corner needs"):
            jc.owes({"c1": 1.37, "c2": 1.37, "p": -1.0, "q": -1.0, **bad}, ())


# ── The near ties ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "off", "moving", "other"),
    [
        ("state_event_tie", "dtau", ("tau", "k", "th"), ("q", "r")),
        ("state_time_and", "dthr", ("thr", "k", "th"), ("k2", "k3")),
    ],
)
def test_a_near_tie_permits_the_refusal_of_what_the_order_decides_and_no_more(
    name, off, moving, other
):
    c = BY_NAME[name]
    ref = c.reference
    for d in (1e-6, -1e-6):
        p = c.values(((off, d),))
        for q in moving:
            permit = ref.permitted(p, (q,))
            assert isinstance(permit, Permitted) and permit.refusal == CF.TIE_REFUSAL, (d, q)
            assert ref.owed(p, (q,)) is None
        assert all(ref.permitted(p, (q,)) is None for q in other)
        assert ref.permitted(p, ()) is None
    # On the tie the refusal is owed, not permitted; a time unit off, neither.
    tie = c.values(())
    assert ref.owed(tie, moving) is not None and ref.permitted(tie, moving) is None
    far = c.values(((off, 1.0),))
    assert ref.owed(far, moving) is None and ref.permitted(far, moving) is None
    # The band: inside it, a refusal is permitted; past it, not.
    at = c.values(((off, 0.0),))
    ts = at["tau" if off == "dtau" else "thr"]
    inside = c.values(((off, 0.9 * CF.TIE_BAND * ts),))
    outside = c.values(((off, 1.1 * CF.TIE_BAND * ts),))
    assert ref.permitted(inside, moving) is not None
    assert ref.permitted(outside, moving) is None


def test_the_additive_near_tie_owes_every_column():
    c = BY_NAME["state_time_sum"]
    for d in (1e-6, -1e-6):
        p = c.values((("dthr", d),))
        for sens in c.axes.sens:
            assert c.reference.owed(p, sens) is None and c.reference.permitted(p, sens) is None


def test_the_near_ties_columns_are_the_true_orders():
    """A millionth either side of t*, the columns the order decides are the
    order's own: dW/dtau is q*(1 - r) with the event after the crossing, 0
    before it."""
    c = BY_NAME["state_event_tie"]
    t = np.array([30.0])
    for d, want in ((1e-6, 0.7 * 0.5), (-1e-6, 0.0)):
        p = c.values((("dtau", d),))
        _, cols = c.reference.fn(p, t, "right")
        assert cols[("W", "tau")][0] == pytest.approx(want, abs=1e-12)


def test_the_slices_take_a_near_tie_row():
    for name, off in (("state_event_tie", "dtau"), ("state_time_sum", "dthr")):
        c = BY_NAME[name]
        assert {dict(p.row).get(off) for p in c.slice} >= {1e-6, -1e-6}


def test_point_keys_of_the_near_rows():
    c = BY_NAME["state_event_tie"]
    p = point(1e-6, Uniform(31), ("tau", "k", "th"), dtau=1e-6)
    assert c.key(p) == "state_event_tie[dtau=1e-06]|rtol=1e-06,grid=u31,sens=tau+k+th"
