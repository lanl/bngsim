"""The discontinuity suite's slides and parked states (issue #1915, part 3).

Each slide's closed form is checked against its spec integrated branch by
branch with Filippov's rule, and its columns against finite differences of its
own species; the parked states' closed forms against #1279's numbers. The
refusals the cases permit or owe are checked to hold only where they should."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _branchwise import Branchwise, Spec, Surface
from _cases import BY_NAME
from _cases import slide as SL
from _closed_forms import parked_event_onto, slide_pair
from _reference import Owed, ReferenceUnavailable, window_peak

SPAN = (0.0, 30.0)
SINGLE = (
    "slide_constant",
    "slide_species",
    "slide_species_sbml",
    "slide_time",
    "slide_exit",
    "slide_curved",
)
ROWS = [(name, dict(row)) for name in SINGLE for row in BY_NAME[name].rows()]
IDS = [f"{n}{r}" for n, r in ROWS]


def _values(name, row):
    case = BY_NAME[name]
    return case, case.values(tuple(sorted(row.items())))


@pytest.mark.parametrize(("name", "row"), ROWS, ids=IDS)
def test_each_slide_closed_form_agrees_with_filippov_branch_by_branch(name, row):
    """Entry, slide and exit, and both limits at each, to 1e-12 of each column's
    peak over the window: the sliding field, the weight, the saltation into the
    slide and the exit where the weight leaves (0, 1) are each derived
    symbolically from the spec, not from the closed form."""
    case, p = _values(name, row)
    cf, cols = case.reference, case.axes.sens[-1]
    cross = cf.crossings(p, SPAN)
    bw = Branchwise(SL.SPECS[name], expect=len(cross), slides=True)
    np.testing.assert_allclose(bw.crossings(p, SPAN), cross, rtol=1e-13)
    t = np.array(sorted(set(np.linspace(*SPAN, 31)) | {float(c) for c in cross}))
    a = bw.solve(p, SPAN, t, case.observe, cols)
    b = cf.solve(p, SPAN, t, case.observe, cols)
    peaks = dict(
        zip(("species", "sens"), window_peak(cf, p, SPAN, case.observe, cols), strict=True)
    )
    for side in ("species", "species_left", "sens", "sens_left"):
        x, y = getattr(a, side).lo, getattr(b, side).lo
        peak = np.maximum(np.maximum(np.abs(x), np.abs(y)).max(axis=0), peaks[side.split("_")[0]])
        np.testing.assert_array_less(np.abs(x - y).max(axis=0), 1e-12 * peak + 1e-20, err_msg=side)


def _away(cross, n=61, gap=2e-3):
    t = np.linspace(*SPAN, n)
    if not len(cross):
        return t
    near = np.min(np.abs(t[:, None] - np.asarray(cross, float)[None, :]), axis=1)
    return t[near > gap]


@pytest.mark.parametrize(("name", "row"), ROWS, ids=IDS)
def test_each_slide_column_is_the_derivative_of_its_species(name, row):
    """Central differences with a step of 1e-6 of each parameter, away from the
    slide's entry and exit, against each column's own size (to 1e-6), with a
    floor of 1e-12 of the species' size over the step."""
    case, p = _values(name, row)
    cf = case.reference
    t = _away(cf.crossings(p, SPAN))
    x, got = cf.fn(dict(p), t, "right")
    for q in case.axes.sens[-1]:
        h = 1e-6 * abs(p[q])
        xu = cf.fn(dict(p, **{q: p[q] + h}), t, "right")[0]
        xd = cf.fn(dict(p, **{q: p[q] - h}), t, "right")[0]
        for s in x:
            fd = (np.asarray(xu[s]) - np.asarray(xd[s])) / (2 * h)
            col = np.broadcast_to(np.asarray(got[(s, q)], float), t.shape)
            floor = 1e-12 * float(np.abs(x[s]).max()) / h
            np.testing.assert_allclose(
                col, fd, rtol=0, atol=1e-6 * np.abs(fd).max() + floor, err_msg=f"d{s}/d{q}"
            )


@pytest.mark.parametrize(
    ("name", "on", "g"),
    [
        ("slide_species", ("X()", "Y()"), lambda x, t, p: x["X()"] - x["Y()"]),
        ("slide_time", ("X()",), lambda x, t, p: x["X()"] - p["a"] - p["c"] * t),
        ("slide_curved", ("X()", "Y()"), lambda x, t, p: x["X()"] - x["Y()"] ** 2 / p["q"]),
    ],
)
def test_a_slide_s_species_and_columns_stay_on_its_surface(name, on, g):
    """On the slide g = 0, and each column is tangent to it: dg/dq = 0 along the
    state's own columns, so the saltation into the slide is what moved them."""
    case, p = _values(name, {})
    cf = case.reference
    t_in, *rest = cf.crossings(p, SPAN)
    t_out = rest[0] if rest else SPAN[1]
    t = np.linspace(t_in + 0.1, t_out - 0.1, 9)
    x, cols = cf.fn(dict(p), t, "right")
    np.testing.assert_allclose(g(x, t, p), 0.0, atol=1e-12)
    for q in case.axes.sens[-1]:
        h = 1e-6
        moved = {s: np.asarray(x[s]) + h * np.asarray(cols[(s, q)]) for s in x}
        pq = dict(p, **{q: p[q] + h})
        np.testing.assert_allclose(g(moved, t, pq), 0.0, atol=1e-10, err_msg=q)


def test_a_constant_slide_grows_y_at_filippov_s_weight():
    """#926: S reaches lv at lv/amp and slides; Y, which reads the lower branch,
    grows at dn/(amp + dn) there."""
    for row, (tc, w) in (
        ({}, (0.5, 1 / 3)),
        ({"dn": 3.0}, (0.5, 0.6)),
        ({"amp": 0.5}, (2.0, 2 / 3)),
    ):
        case, p = _values("slide_constant", row)
        assert case.reference.crossings(p, SPAN) == pytest.approx((tc,), rel=1e-15)
        x, _ = case.reference.fn(dict(p), np.array([30.0]), "right")
        assert float(x["Y()"][0]) == pytest.approx(tc + w * (30.0 - tc), rel=1e-14)


def test_a_slide_ends_where_the_lower_flow_runs_out():
    case, p = _values("slide_exit", {})
    t_in, t_out = case.reference.crossings(p, SPAN)
    assert t_out == pytest.approx((p["p1"] - p["cY"]) / p["p2"], rel=1e-14)
    case, p = _values("slide_curved", {})
    t_in, t_out = case.reference.crossings(p, SPAN)
    assert p["y0"] + p["cY"] * t_out == pytest.approx(p["b"] * p["q"] / (2 * p["cY"]), rel=1e-13)


def test_the_pair_s_closed_form_gives_1634_s_numbers():
    x, _ = slide_pair().fn(dict(SL.PAIR_PARAMS), np.array([10.0]), "right")
    assert float(x["Y1()"][0]) == pytest.approx(0.5 + 9.5 / 3, rel=1e-14)
    assert float(x["Y2()"][0]) == pytest.approx(8.333333333333334, rel=1e-14)
    assert float(x["S1()"][0]) == pytest.approx(1.0, rel=1e-15)
    assert float(x["S2()"][0]) == pytest.approx(2.0, rel=1e-15)


def _pair_spec():
    q = SL.PAIR_PARAMS
    return Spec(
        states=("S1()", "Y1()", "S2()", "Y2()"),
        params=tuple(q),
        rhs=lambda x, s, t, p: {
            "S1()": p["up1"] * s[0] - p["dn1"] * (1 - s[0]),
            "Y1()": s[0],
            "S2()": p["up2"] * s[1] - p["dn2"] * (1 - s[1]) + p["k12"] * (2 * s[0] - 1),
            "Y2()": s[1],
        },
        surfaces=(
            Surface("S1<1", lambda x, t, p: 1 - x["S1()"]),
            Surface("S2<2", lambda x, t, p: 2 - x["S2()"]),
        ),
        x0=lambda p: {"S1()": 0, "Y1()": 0, "S2()": 0, "Y2()": 0},
    )


def test_the_branchwise_reference_slides_only_when_asked_and_on_one_surface_at_a_time():
    spec, p = SL.SPECS["slide_constant"], BY_NAME["slide_constant"].values(())
    with pytest.raises(ReferenceUnavailable, match="needs Filippov's rule"):
        Branchwise(spec, expect=1).crossings(p, SPAN)
    with pytest.raises(ReferenceUnavailable, match="two surfaces at once"):
        Branchwise(_pair_spec(), expect=2, slides=True).crossings(
            dict(SL.PAIR_PARAMS), (0.0, 10.0)
        )


def test_a_slide_s_columns_are_permitted_a_refusal_only_once_it_slides():
    case, p = _values("slide_species", {})
    ref = case.reference
    assert ref.permitted(p, ()) is None
    got = ref.permitted(p, ("c",))
    assert got is not None and got.refusal == SL.SLIDE_REFUSAL
    assert got.match == "held on the surface of a state-dependent rate-law switch"
    # A slide past the window: X catches Y only after t = 30.
    late = dict(p, b=0.6)
    assert not ref.crossings(late, SPAN)
    assert ref.permitted(late, ("c",)) is None


def test_the_joint_slide_owes_a_refusal_by_code_and_its_columns_one_of_their_own():
    case = BY_NAME["slide_pair_joint"]
    p = case.values(())
    owed = case.reference.owed(p, ())
    assert isinstance(owed, Owed) and owed.refusal == "SimulationError"
    assert owed.code == "solver.slide_not_unique"
    owed = case.reference.owed(p, ("up1",))
    assert isinstance(owed, Owed) and owed.refusal == "SensitivityRefusedDuringRunError"


def test_the_joint_band_holds_y2_between_filippov_s_bounds():
    """Before S1 slides Y2 grows at 1; while S1 slides alone, at S1's weight w1;
    once both slide, at a joint weight between max(0, w1 + w2 - 1) and
    min(w1, w2)."""
    p = dict(SL.PAIR_PARAMS)
    t1, w1, t2, w2, _, _ = SL._PAIR_PARTS(p)
    t = np.array([0.2, t1 + 0.5, t2 + 1.0, 10.0])
    y_t2 = t1 + w1 * (t2 - t1)
    lo = np.array(
        [
            0.2,
            t1 + 0.5 * w1,
            y_t2 + max(0.0, w1 + w2 - 1),
            y_t2 + max(0.0, w1 + w2 - 1) * (10 - t2),
        ]
    )
    hi = np.array([0.2, t1 + 0.5 * w1, y_t2 + min(w1, w2), y_t2 + min(w1, w2) * (10 - t2)])
    assert (hi[2:] > lo[2:]).all()
    gap, _ = SL._joint_band(t, {"Y2()": (lo + hi) / 2}, p)
    np.testing.assert_array_equal(gap, 0.0)
    gap, _ = SL._joint_band(t, {"Y2()": hi + np.array([0.0, 1e-3, 0.1, 0.0])}, p)
    np.testing.assert_allclose(gap, [0.0, 1e-3, 0.1, 0.0], atol=1e-14)
    gap, _ = SL._joint_band(t, {"Y2()": lo - np.array([0.0, 0.0, 0.0, 0.2])}, p)
    np.testing.assert_allclose(gap, [0.0, 0.0, 0.0, 0.2], atol=1e-14)


def test_the_parked_event_s_closed_form_gives_1279_s_numbers():
    """#1279's first row, over (0, 8): [dY/da, dY/dq, Y] = [-6.4378, -1.0000, 2.2189]."""
    p = {"a": 0.5, "q": 2.0, "kb": 1.0, "kp": 1.0, "te": 1.0}
    x, cols = parked_event_onto().fn(p, np.array([8.0]), "right")
    assert float(cols[("Y", "a")][0]) == pytest.approx(-math.log(5) / 0.25, rel=1e-14)
    assert float(cols[("Y", "a")][0]) == pytest.approx(-6.4378, abs=1e-4)
    assert float(cols[("Y", "q")][0]) == pytest.approx(-1.0, rel=1e-14)
    assert float(x["Y"][0]) == pytest.approx(2.2189, abs=1e-4)


@pytest.mark.parametrize("name", ("parked_on_surface", "parked_event_onto", "parked_asymptote"))
def test_each_parked_column_is_the_derivative_of_its_species(name):
    case = BY_NAME[name]
    cf = case.reference
    for row in case.rows():
        p = case.values(row)
        t = _away(cf.crossings(p, SPAN))
        x, got = cf.fn(dict(p), t, "right")
        # Every column the closed form gives, the case's own and any other.
        for q in sorted({q for _, q in got}):
            h = 1e-6 * max(abs(p[q]), 1e-3)
            xu = cf.fn(dict(p, **{q: p[q] + h}), t, "right")[0]
            xd = cf.fn(dict(p, **{q: p[q] - h}), t, "right")[0]
            for s in x:
                fd = (np.asarray(xu[s]) - np.asarray(xd[s])) / (2 * h)
                col = np.broadcast_to(np.asarray(got[(s, q)], float), t.shape)
                floor = 1e-12 * float(np.abs(x[s]).max()) / h
                np.testing.assert_allclose(
                    col,
                    fd,
                    rtol=0,
                    atol=1e-6 * np.abs(fd).max() + floor,
                    err_msg=f"{dict(row)} d{s}/d{q}",
                )


def test_a_permitted_refusal_must_say_what_it_permits():
    """parked_asymptote permits a plain SimulationError only when it says the
    state came to rest on the surface (#1548's rest); any other SimulationError
    is the run failing."""
    case = BY_NAME["parked_asymptote"]
    rest = case.reference.permitted(case.values((("dl", 0.0),)), ())
    assert rest is not None and rest.refusal == "SimulationError"
    assert rest.match == "come to rest on the surface"
    assert case.reference.permitted(case.values(()), ()) is None
    onto = BY_NAME["parked_event_onto"].reference.permitted(
        BY_NAME["parked_event_onto"].values(()), ("a",)
    )
    assert onto is not None and onto.match == "branches on"


def test_a_permitted_refusal_without_its_words_fails(monkeypatch):
    import _sweep as S
    import bngsim
    from _case import point

    case = BY_NAME["parked_asymptote"]
    p = point(1e-8, case.axes.grids[0], (), dl=0.0)

    def raising(message):
        def execute(*a, **k):
            raise bngsim.SimulationError(message)

        return execute

    monkeypatch.setattr(
        S, "execute", raising("the state has come to rest on the surface of X>=th")
    )
    row = S.run_point(case, p)
    assert (row.outcome, row.subclass) == ("PASS", "refused:SimulationError")
    monkeypatch.setattr(S, "execute", raising("CVODE integration failed"))
    row = S.run_point(case, p)
    assert row.outcome == "EXCEPTION"


def test_a_surface_that_switches_no_flow_is_crossed_not_slid():
    """With slides on, a surface whose two sides have the same flow has no
    Filippov field (its weight would divide by 0) and is crossed as before."""
    spec = Spec(
        states=("X()",),
        params=("k", "th"),
        rhs=lambda x, s, t, p: {"X()": -p["k"] * x["X()"]},
        surfaces=(Surface("X>th", lambda x, t, p: x["X()"] - p["th"]),),
        x0=lambda p: {"X()": 1.0},
    )
    p = {"k": 0.1, "th": 0.5}
    (t,) = Branchwise(spec, expect=1, slides=True).crossings(p, SPAN)
    assert float(t) == pytest.approx(math.log(2) / 0.1, rel=1e-14)


# ── The specs, the pair before its second slide, and the joint case's checks ──


def _joint_spec():
    """The pair with Y2 read through the joint branch S1 < 1 && S2 < 2."""
    base = _pair_spec()
    return Spec(
        states=base.states,
        params=base.params,
        rhs=lambda x, s, t, p: {**base.rhs(x, s, t, p), "Y2()": s[0] * s[1]},
        surfaces=base.surfaces,
        x0=base.x0,
    )


SPEC_CASES = [(name, SL.SPECS[name]) for name in SINGLE] + [
    ("slide_pair", _pair_spec()),
    ("slide_pair_joint", _joint_spec()),
]


@pytest.mark.parametrize(("name", "spec"), SPEC_CASES, ids=[n for n, _ in SPEC_CASES])
def test_each_slide_spec_has_the_model_text_s_flows_on_both_sides_of_every_surface(name, spec):
    """bngsim's right-hand side against the spec's flows at states scattered
    about the closed form's path, on both sides of every surface, on every row.
    A plain run of a slide never leaves its surface (or never ends, #2021, #2023,
    #1634), so the suite's own spec check, which reads the states a run passes
    through, cannot see the far side."""
    import _sweep as S

    case = BY_NAME[name]
    names = list(S.load(case).species_names)
    assert set(names) == set(spec.states)
    rng = np.random.default_rng(1915)
    for row in case.rows():
        values = case.values(row)
        model = S.prepare(case, values)
        np.testing.assert_allclose(
            np.asarray(model.get_state(), float)[[names.index(s) for s in spec.states]],
            spec.start(values),
            rtol=1e-14,
            atol=0,
        )
        times = np.linspace(0.05, 29.95, 40)
        path = (
            case.reference.fn(dict(values), times, "right")[0]
            if name != "slide_pair_joint"
            else (slide_pair().fn(dict(values), times, "right")[0])
        )
        sides = [set() for _ in spec.surfaces]
        for i, t in enumerate(times):
            for _ in range(6):
                y = {
                    s: float(np.asarray(path[s])[i]) * (1 + rng.uniform(-0.3, 0.3))
                    + rng.uniform(0, 0.1)
                    for s in spec.states
                }
                ys = [y[s] for s in spec.states]
                g = spec.g_values(t, ys, values)
                if any(abs(v) < 1e-6 for v in g):
                    continue
                b = [int(v > 0) for v in g]
                for k, side in enumerate(b):
                    sides[k].add(side)
                want = spec.flows(t, ys, values, b)
                got = np.asarray(model.rhs([y[s] for s in names], float(t)), float)
                got = got[[names.index(s) for s in spec.states]]
                np.testing.assert_allclose(
                    got, want, rtol=1e-12, atol=1e-12, err_msg=f"{row} t={t}"
                )
        assert all(s == {0, 1} for s in sides), (row, sides)


@pytest.mark.parametrize("row", SL.PAIR_ROWS, ids=[str(r) for r in SL.PAIR_ROWS])
def test_the_pair_s_closed_form_agrees_with_filippov_until_its_second_slide(row):
    """Up to just before S2 reaches its surface only S1 slides, which the
    branch-by-branch reference follows: every species on every row."""
    p = dict(SL.PAIR_PARAMS, **row)
    t1, w1, t2, w2, _, _ = SL._PAIR_PARTS(p)
    span = (0.0, t2 - 1e-3)
    t = np.array(sorted(set(np.linspace(*span, 21)) | {t1}))
    bw = Branchwise(_pair_spec(), expect=1, slides=True)
    observe = ("S1()", "Y1()", "S2()", "Y2()")
    a = bw.solve(p, span, t, observe, ())
    b = slide_pair().fn(p, t, "right")[0]
    for j, s in enumerate(observe):
        np.testing.assert_allclose(
            a.species.lo[:, j], np.asarray(b[s]), rtol=0, atol=1e-13, err_msg=s
        )


def test_the_joint_case_s_invariants_hold_on_its_answer_and_catch_one_moved_off_it():
    import _judge as J

    case = BY_NAME["slide_pair_joint"]
    ref = case.reference
    p = case.values(())
    t1, w1, t2, w2, _, _ = SL._PAIR_PARTS(p)
    t = np.linspace(0.0, 30.0, 31)
    x = {s: np.asarray(v, float) for s, v in slide_pair().fn(dict(p), t, "right")[0].items()}
    # Y2 grows at 1 before S1 slides, at w1 while only S1 slides, and past t2 at a
    # joint weight inside the band: here w1*w2, the product a fast chatter gives.
    y_t2 = t1 + w1 * (t2 - t1)
    x["Y2()"] = np.where(
        t > t2, y_t2 + w1 * w2 * (t - t2), np.where(t > t1, t1 + w1 * (t - t1), t)
    )
    ok, note = J.judge_invariants(ref.invariants, t, x, p, rtol=1e-8, atol=1e-10, k_state=1e3)
    assert ok == "PASS", note
    # 1e-3 off the exact species; Y2 past the band's upper edge, whose width
    # by t = 30 is (min(w1, w2) - max(0, w1 + w2 - 1))*(30 - t2), about 5.8.
    for s, by in (("S1()", 1e-3), ("S2()", 1e-3), ("Y1()", 1e-3), ("Y2()", 10.0)):
        moved = dict(x, **{s: x[s] + np.where(t > 20, by, 0.0)})
        bad, note = J.judge_invariants(
            ref.invariants, t, moved, p, rtol=1e-8, atol=1e-10, k_state=1e3
        )
        assert bad == "DIFF", (s, note)


def test_a_parked_stay_may_be_refused_only_where_its_exit_lies_inside_the_run():
    case = BY_NAME["parked_on_surface"]
    ref = case.reference
    assert ref.permitted(case.values(()), ("kb",)) is not None
    assert ref.permitted(case.values((("tp", 25.37),)), ("kb",)) is not None
    assert ref.permitted(case.values((("tp", 40.0),)), ("kb",)) is None
    assert ref.permitted(case.values(()), ()) is None


@pytest.mark.parametrize("row", SL.PAIR_ROWS, ids=[str(r) for r in SL.PAIR_ROWS])
def test_the_pair_s_second_weight_holds_s2_on_its_surface(row):
    """Past t2, Y2 grows at S2's weight w2, read off the closed form, and at the
    weights w1 and w2 S2' = 0 on its surface: w2*up2 - (1 - w2)*dn2 plus k12 times
    S1's blend, w1 - (1 - w1). #1634's numbers pin the default row only."""
    p = dict(SL.PAIR_PARAMS, **row)
    t1, w1, t2, w2_band, _, _ = SL._PAIR_PARTS(p)
    x = slide_pair().fn(p, np.array([29.0, 30.0]), "right")[0]
    w2 = float(x["Y2()"][1] - x["Y2()"][0])
    s1 = x["S1()"]
    np.testing.assert_allclose(np.asarray(s1, float), 1.0, rtol=0, atol=1e-15)
    up2, dn2, k12 = p["up2"], p["dn2"], p["k12"]
    assert w2 * up2 - (1 - w2) * dn2 + k12 * (w1 - (1 - w1)) == pytest.approx(0.0, abs=1e-13)
    assert w2 == pytest.approx(w2_band, rel=1e-13)
    # and Y2's level, not only its slope: it reads S2's branch alone, below its
    # surface until t2, so Y2 = t2 + w2*(t - t2) past it.
    assert float(x["Y2()"][1]) == pytest.approx(t2 + w2 * (30.0 - t2), rel=1e-13)
