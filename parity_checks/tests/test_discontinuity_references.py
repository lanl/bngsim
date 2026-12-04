"""The discontinuity suite's references (issue #1912): each checked against
another, against hand values, and against the test they were lifted from."""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import subprocess
import sys
from pathlib import Path

import _closed_forms as CF
import numpy as np
import pytest
from _branchwise import Branchwise, Spec, Surface, saltation
from _cases import BY_NAME
from _frozen import Frozen, tool_section, write_record
from _reference import Band, ReferenceUnavailable, past

PC = Path(__file__).resolve().parents[1]
SPAN = (0.0, 30.0)


def _grid(cross):
    return np.array(sorted(set(np.linspace(*SPAN, 31)) | {float(c) for c in cross}))


def _close(a: Band, b: Band, rel: float) -> float:
    """The largest gap between two point bands, over each column's peak."""
    peak = np.maximum(np.abs(a.lo), np.abs(b.lo)).max(axis=0)
    gap = np.abs(a.lo - b.lo).max(axis=0)
    worst = float(np.max(np.where(peak > 0, gap / np.where(peak > 0, peak, 1), gap)))
    assert worst <= rel, worst
    return worst


CLOSED = {
    "time_window": CF.window_decay("X()", "Y()", 10.0),
    "clock_step": CF.clock_exposure("step"),
    "decay_bend": CF.decay_bend(),
}


@pytest.mark.parametrize(
    ("name", "row"),
    [
        ("time_window", ()),
        ("time_window", (("t_off", 7.31),)),
        # Both switches on scan times (multiples of 30/400): each restart sits
        # on a scan time where g is exactly 0.
        ("time_window", (("t_off", 15.0), ("t_on", 7.5))),
        ("clock_step", ()),
        ("clock_step", (("a", 1.0), ("b", -1.0))),
        ("decay_bend", ()),
    ],
)
def test_the_branchwise_reference_reproduces_each_closed_form(name, row):
    """Both limits at every crossing included, so the saltation jumps are
    checked as well as the smooth stretches."""
    case = BY_NAME[name]
    values = case.values(row)
    cols = tuple(case.spec.params)
    cf = CLOSED[name]
    bw = Branchwise(case.spec, expect=len(cf.crossings(values, SPAN)))
    cross = cf.crossings(values, SPAN)
    np.testing.assert_allclose(bw.crossings(values, SPAN), cross, rtol=4e-16)
    t = _grid(cross)
    a = bw.solve(values, SPAN, t, case.observe, cols)
    b = cf.solve(values, SPAN, t, case.observe, cols)
    assert a.at_crossing.sum() == b.at_crossing.sum() == len(cross)
    for side in ("species", "species_left", "sens", "sens_left"):
        _close(getattr(a, side), getattr(b, side), 2e-14)
    if name != "decay_bend":
        # The columns do jump at these crossings, so the two limits differ.
        assert np.abs(a.sens.lo - a.sens_left.lo).max() > 1e-3


def test_the_clock_closed_forms_agree_with_the_test_they_were_lifted_from():
    sys.path.insert(0, str(PC.parent / "python" / "tests"))
    src = importlib.import_module("test_clock_carried_crossing")
    t = np.array([src.T_END])
    for shape in ("triangle", "sawtooth", "step"):
        for a, b in [(3.0, 1.0), (2.5, 0.5), (1.0, -1.0), (5.5, 2.0)]:
            c = 25.0 * (a - b * src.K_CLOCK)
            p = {"kx": 1.0, "k_clock": src.K_CLOCK, "a": a, "b": b, "c": c, "w": 0.003}
            sol = CF.clock_exposure(shape).solve(p, SPAN, t, ("Y()",), ("kx", "k_clock"))
            got = (sol.species.lo[0, 0], sol.sens.lo[0, 0, 0], sol.sens.lo[0, 0, 1])
            np.testing.assert_allclose(got, src._exact(shape, a, b, c), rtol=1e-12)


def test_saltation_matches_hand_values():
    # A time switch turning on X' = -k X at t_on: dX/dt_on jumps from 0 to k X.
    k, x = 0.7, 3.0
    s_plus, tau = saltation([[0.0]], [0.0], [-k * x], gx=[0.0], gt=1.0, gp=[-1.0])
    assert tau == [1.0] and s_plus == [[k * x]]
    # A state switch: y' = b starts as x' = -a x falls through th. With
    # t* = ln(x0/th)/a and y = b (t - t*), dy/dth = b/(a th) at once.
    a, b, th = 0.2, 0.5, 3.0
    s_plus, tau = saltation(
        [[0.0], [0.0]], [-a * th, 0.0], [-a * th, b], gx=[-1.0, 0.0], gt=0.0, gp=[1.0]
    )
    assert tau == pytest.approx([-1 / (a * th)])
    assert s_plus == [[0.0], [pytest.approx(b / (a * th))]]
    with pytest.raises(ZeroDivisionError):
        saltation([[0.0]], [0.0], [1.0], gx=[1.0], gt=0.0, gp=[0.0])


def _one_state(rhs, g, x0=2.0, params=("k",)):
    return Spec(
        states=("X()",),
        params=params,
        rhs=lambda x, s, t, p: {"X()": rhs(x["X()"], s, t, p)},
        surfaces=tuple(Surface(f"s{i}", gi) for i, gi in enumerate(g)),
        x0=lambda p: {"X()": x0},
    )


@pytest.mark.parametrize(
    ("spec", "expect", "message"),
    [
        # X' = -1 above 1 and +1 below it: both flows point into X = 1.
        (
            _one_state(lambda x, s, t, p: p["k"] * (1 - 2 * s[0]), [lambda x, t, p: x["X()"] - 1]),
            1,
            "a slide",
        ),
        (
            _one_state(lambda x, s, t, p: -p["k"] * x, [lambda x, t, p: x["X()"] - 2]),
            0,
            "starts exactly on",
        ),
        (
            _one_state(lambda x, s, t, p: -p["k"] * x * s[0], [lambda x, t, p: t - 5]),
            2,
            "expects 2",
        ),
        (
            _one_state(
                lambda x, s, t, p: -p["k"] * x * (s[0] + s[1]),
                [lambda x, t, p: t - 5, lambda x, t, p: 5 - t],
            ),
            2,
            "at one instant",
        ),
    ],
)
def test_the_branchwise_reference_refuses_what_it_cannot_follow(spec, expect, message):
    with pytest.raises(ReferenceUnavailable, match=message):
        Branchwise(spec, expect=expect).solve({"k": 1.0}, SPAN, [0.0, 30.0], ("X()",), ())


def test_thirty_digits_are_enough_for_a_double():
    case = BY_NAME["decay_bend"]
    values, t = case.values(), np.linspace(*SPAN, 31)
    cols = case.spec.params
    a = Branchwise(case.spec, expect=1).solve(values, SPAN, t, case.observe, cols)
    b = Branchwise(case.spec, expect=1, dps=40).solve(values, SPAN, t, case.observe, cols)
    _close(a.species, b.species, 4e-16)
    _close(a.sens, b.sens, 4e-16)


def test_a_time_at_a_crossing_reads_either_side_and_one_beside_it_reads_its_own():
    t_star = 7.3
    t = np.array([t_star, np.nextafter(t_star, 0), t_star + 1e-9, t_star - 1e-9])
    assert past(t, t_star, "right").tolist() == [True, True, True, False]
    assert past(t, t_star, "left").tolist() == [False, False, True, False]


# ── Frozen records ──────────────────────────────────────────────────────────


@pytest.fixture
def window_record(tmp_path):
    """A record of time_window built from its closed form, as two tools would
    give it: each band the value widened by its own margin."""
    case = BY_NAME["time_window"]
    values = case.values()
    times = np.linspace(*SPAN, 7)
    sol = CLOSED["time_window"].solve(values, SPAN, times, case.observe, ("kx",))

    def section(tool_margin, crossings_margin):
        sp = Band(sol.species.lo - tool_margin, sol.species.hi + tool_margin)
        se = Band(sol.sens.lo - tool_margin, sol.sens.hi + tool_margin)
        cr = [
            ("on", 7.3 - crossings_margin, 7.3 + crossings_margin),
            ("off", 12.1 - 1e-12, 12.1 + 1e-12),
        ]
        return tool_section("pin", sp, se, cr)

    path = tmp_path / "time_window.json"
    row = {"params": values, "observe": case.observe, "sens": ["kx"], "times": times}
    write_record(
        path,
        case,
        [{**row, "tools": {"ariadne": section(1e-9, 1e-12), "capd": section(2e-9, 1e-11)}}],
    )
    return case, values, times, sol, path


def _frozen_for(case, path):
    ref = Frozen(path)
    ref.check_case(case)
    return ref


def test_a_record_answers_with_the_tools_bands_intersected(window_record):
    case, values, times, sol, path = window_record
    got = _frozen_for(case, path).solve(values, SPAN, times, case.observe, ("kx",))
    np.testing.assert_allclose(got.species.lo, sol.species.lo - 1e-9)
    np.testing.assert_allclose(got.species.hi, sol.species.hi + 1e-9)
    assert np.all(got.sens.distance(sol.sens.lo) == 0)
    assert "ariadne+capd" in got.note


def test_a_record_certifies_the_crossing_structure(window_record):
    case, values, *_, path = window_record
    ref = _frozen_for(case, path)
    assert ref.intervals(values) == [
        (7.3 - 1e-12, 7.3 + 1e-12, "on"),
        (12.1 - 1e-12, 12.1 + 1e-12, "off"),
    ]
    ref.certify(values, [(7.3, "on"), (12.1, "off")])
    with pytest.raises(ReferenceUnavailable, match="not the certified one"):
        ref.certify(values, [(7.3 + 1e-10, "on"), (12.1, "off")])
    with pytest.raises(ReferenceUnavailable, match="certifies 2"):
        ref.certify(values, [(7.3, "on")])


def test_a_record_refuses_when_its_tools_disagree(window_record, tmp_path):
    case, values, times, sol, _ = window_record
    sp = tool_section("pin", sol.species)
    shifted = tool_section("pin", Band(sol.species.lo + 1e-6, sol.species.hi + 1e-6))
    path = tmp_path / "split.json"
    row = {"params": values, "observe": case.observe, "sens": [], "times": times}
    write_record(path, case, [{**row, "tools": {"ariadne": sp, "capd": shifted}}])
    with pytest.raises(ReferenceUnavailable, match="do not overlap"):
        _frozen_for(case, path).solve(values, SPAN, times, case.observe, ())


def test_a_record_refuses_a_changed_case_an_unrecorded_time_and_an_unknown_tool(window_record):
    case, values, times, _, path = window_record
    changed = dataclasses.replace(case, model=case.model.replace("10", "11"))
    with pytest.raises(ReferenceUnavailable, match="stale"):
        _frozen_for(changed, path).solve(values, SPAN, times, case.observe, ())
    with pytest.raises(ReferenceUnavailable, match="no enclosure recorded"):
        _frozen_for(case, path).solve(values, SPAN, [0.0, 1.0], case.observe, ())
    with pytest.raises(ReferenceUnavailable, match="no record for these parameters"):
        _frozen_for(case, path).solve({**values, "kx": 2.0}, SPAN, times, case.observe, ())
    partial = path.parent / "partial.json"
    rec = json.loads(path.read_text())
    rec["rows"][0]["params"] = {"kx": 1.0}
    partial.write_text(json.dumps(rec))
    with pytest.raises(ReferenceUnavailable, match="no record for these parameters"):
        _frozen_for(case, partial).solve(values, SPAN, times, case.observe, ())
    with pytest.raises(ValueError, match="unknown tools"):
        write_record(
            path,
            case,
            [{"params": {}, "observe": [], "sens": [], "times": [], "tools": {"flowstar": {}}}],
        )


def test_a_branchwise_reference_checks_its_crossings_against_a_certificate(
    window_record, tmp_path
):
    case, values, times, sol, path = window_record
    good = Branchwise(case.spec, expect=2, certificate=Frozen(path))
    good.check_case(case)
    assert good.crossings(values, SPAN) == (7.3, 12.1)
    wrong = tmp_path / "wrong.json"
    cr = [("on", 7.4, 7.5), ("off", 12.1, 12.1)]
    row = {"params": values, "observe": case.observe, "sens": [], "times": times}
    write_record(
        wrong, case, [{**row, "tools": {"ariadne": tool_section("pin", sol.species, None, cr)}}]
    )
    bad = Branchwise(case.spec, expect=2, certificate=Frozen(wrong))
    bad.check_case(case)
    with pytest.raises(ReferenceUnavailable, match="not the certified one"):
        bad.crossings(values, SPAN)


# ── Independence ────────────────────────────────────────────────────────────


def test_no_reference_module_imports_bngsim():
    """A reference must not share code with the engine it judges."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import _case, _reference, _closed_forms, _branchwise, _frozen, _cases;"
        "print(sorted(m for m in sys.modules if m == 'bngsim' or m.startswith('bngsim.')))"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code, str(PC / "discontinuity")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize(
    ("shape", "change", "message"),
    [
        ("triangle", {"c": 1.0, "w": 3.0}, "ahead of t = 0"),  # started before t = 0
        ("triangle", {"w": 0.0}, "needs w > 0"),
        ("sawtooth", {"w": 0.0}, "needs w > 0"),
        ("step", {"b": 2.0}, "r > 0"),
    ],
)
def test_the_clock_closed_forms_refuse_outside_their_domain(shape, change, message):
    p = {"kx": 1.0, "k_clock": 2.0, "a": 3.0, "b": 1.0, "c": 25.0, "w": 0.003, **change}
    with pytest.raises(ValueError, match=message):
        CF.clock_exposure(shape).solve(p, SPAN, np.array([30.0]), ("Y()",), ())


# ── #1913's closed forms ────────────────────────────────────────────────────
#
# Each column a closed form gives is checked against a central difference of
# the same closed form's species, at times away from every crossing, so a sign
# or a factor written wrongly into a column is caught; and those with a spec
# and few crossings are checked against the branch-by-branch reference too.

#: #2046's part 2: the bases the finite-difference rows move from, and a
#: point off every crossing.
SURFACE_BASE = {"th": 5.0, "x0": 5.0, "a": 2.0, "b": 1.0, "k0": 0.1, "k1": 1.0}
EVENT_BASE = {"th": 5.0, "a": 2.0, "b": 1.0, "k0": 0.1, "k1": 1.0, "te": 1.37, "xr": 5.0}
JOINT_BASE = {"c1": 1.37, "c2": 1.37, "p": -2.0, "q": 0.5}
PCLOCK_BASE = {"kc": 2.0, "T0": 0.0, "w": 10.0, "thr": 0.99, "c": 1.0, "kd": 0.1}
TSTAR = (math.log(10.0) - math.log(4.0)) / 0.2
#: The rows whose every column has a value: off the surface, or on it where
#: the kind keeps under every column's move (the slide, and the kinds away
#: from a border, for their flow columns).
SURFACE_FD = (
    ({"x0": 3.7}, ("a", "b", "k0", "k1", "x0", "th")),
    ({"x0": 6.2, "a": -2.0, "b": -1.0}, ("a", "b", "k0", "k1", "x0", "th")),
    ({"x0": 3.7, "a": -3.0}, ("a", "b", "k0", "k1", "x0", "th")),
    ({"a": -3.0}, ("a", "b", "k0", "k1", "x0", "th")),
    ({}, ("a", "b", "k0", "k1")),
    ({"a": -2.0, "b": -1.0}, ("a", "b", "k0", "k1")),
    ({"a": 1.0, "b": -1.0}, ("a", "b", "k0", "k1")),
    ({"a": 0.0}, ("b", "k0", "k1")),
    ({"a": -1.0, "b": 0.0}, ("a", "k0", "k1")),
)

FD_CASES = [
    # (closed form, values, columns, times, step): the step is absolute.
    (CF.event_touch_tie(), {"k": 0.1, "tau": 2.4}, ("tau",), [0.0, 2.0, 4.0, 6.0], 1e-6),
    (CF.event_touch_tie(), {"k": 0.1, "tau": 2.6}, ("tau",), [0.0, 2.0, 4.0, 6.0], 1e-6),
    (CF.event_row_short(), {"k": 1e11}, ("k",), [0.0, 1e-11, 2e-11, 4e-11, 1e-10], 1e4),
    (CF.event_trigger_step(), {"T0": 0.5}, ("T0",), [0.0, 2.0, 4.0], 1e-6),
    (CF.event_trigger_step(), {"T0": 1.3}, ("T0",), [0.0, 2.0, 4.0], 1e-6),
    (CF.periodic_window(), {"c": 1.0, "kd": 0.1}, ("c", "kd"), [0.0, 2.5, 5.0, 10.0], 1e-7),
    (
        CF.table_step_switch_time(),
        {"a": 2.0, "k": 0.5, "q": 0.7, "tau": 3.3},
        ("tau",),
        list(np.linspace(0.0, 7.5, 16)),
        1e-6,
    ),
    (
        CF.table_kink_switch_time(),
        {"r": 1.0, "tau": 3.3},
        ("tau",),
        [0.0, 1.5, 3.0, 4.5, 6.0],
        1e-6,
    ),
    (
        CF.table_kink_switch_time(),
        {"r": 1.0, "tau": 2.7},
        ("tau",),
        [0.0, 1.5, 3.0, 4.5, 6.0],
        1e-6,
    ),
    (
        CF.parked_zero_window(),
        {"a": 0.5, "q": 2.0, "kb": 1.0, "kp": 1.0},
        ("a", "q", "kb"),
        list(np.linspace(0.0, 8.0, 81)),
        1e-7,
    ),
    (
        CF.late_switch(),
        {"c0": 0.5, "sigma": 2.0**20 - 2, "k": 2.0, "rc": 1.0},
        ("sigma",),
        [0.0, 2.0**20],
        1e-4,
    ),
    (
        CF.counter_onset(),
        {"a": 1.2, "D": 4.0, "k1": 2.0, "k0": 0.1, "kdeg": 0.3, "on": 3.0},
        ("on",),
        [0.0, 2.0, 4.0, 5.5, 8.0, 10.0],
        1e-5,
    ),
    # #2046's part 1, at times away from every crossing.
    (
        CF.graze_window(),
        {"a": 0.02, "T": 25.0, "c": 6.1, "k": 1.0},
        ("a", "T", "c", "k"),
        [0.0, 10.0, 22.0, 25.0, 30.0],
        1e-7,
    ),
    (
        CF.graze_window(),
        {"a": 0.02, "T": 25.0, "c": 6.1, "k": 2.5},
        ("a", "T", "c", "k"),
        [0.0, 10.0, 22.0, 25.0, 30.0],
        1e-7,
    ),
    (
        CF.graze_window(),
        {"a": 0.02, "T": 25.0, "c": 6.24, "k": 1.0},
        ("a", "T", "c", "k"),
        [0.0, 23.0, 25.0, 27.0, 30.0],
        1e-8,
    ),
    (
        CF.periodic_crossings(),
        {"kx": 1.0, "w": math.pi, "c": 0.0, "k": 1.0},
        ("kx", "w", "c", "k"),
        [0.2, 1.0, 2.3, 7.7, 29.9],
        1e-7,
    ),
    (
        CF.periodic_crossings(),
        {"kx": 1.0, "w": 10 * math.pi, "c": 0.5, "k": 1.0},
        ("kx", "w", "c", "k"),
        [0.01, 0.2, 3.0, 12.01, 29.99],
        1e-7,
    ),
    (
        CF.periodic_crossings(),
        {"kx": 1.7, "w": math.pi, "c": 0.3, "k": 2.5},
        ("kx", "w", "c", "k"),
        [0.01, 0.2, 3.0, 12.01, 29.99],
        1e-7,
    ),
    *(
        (CF.power_drain(kind, q), {"kd": kd, "x0": 10.0}, ("kd", "x0"), times, 1e-7)
        for kind in ("guard", "clamp", "abs")
        for q in (0.5, 1.5)
        for kd, times in (
            (1.0, [0.0, 5.0, 9.0, 11.0, 20.0, 30.0]),
            (0.4, [0.0, 12.0, 24.0, 26.0, 30.0]),
            (0.2, [0.0, 10.0, 30.0]),
        )
    ),
    (CF.log_drain(), {"kd": 0.2, "x0": 10.0}, ("kd", "x0"), [0.0, 10.0, 20.0, 30.0], 1e-7),
]


@pytest.mark.parametrize(("cf", "values", "cols", "times", "h"), FD_CASES)
def test_each_column_is_the_derivative_of_its_closed_forms_species(cf, values, cols, times, h):
    t = np.asarray(times, dtype=float)
    x, got = cf.fn(dict(values), t, "right")
    for q in cols:
        up, down = dict(values, **{q: values[q] + h}), dict(values, **{q: values[q] - h})
        xu, xd = cf.fn(up, t, "right")[0], cf.fn(down, t, "right")[0]
        for s in x:
            if (s, q) not in got:
                continue
            fd = (np.asarray(xu[s]) - np.asarray(xd[s])) / (2 * h)
            col = np.broadcast_to(np.asarray(got[(s, q)], dtype=float), t.shape)
            # Against the column's own size, however small (#1799's is 3.7e-12).
            scale = float(np.abs(fd).max())
            assert scale > 0 or np.all(col == 0), f"d{s}/d{q}"
            np.testing.assert_allclose(col, fd, rtol=0, atol=1e-5 * scale, err_msg=f"d{s}/d{q}")


#: #2046's part 2, at times away from every crossing.
FD_CASES_2046_2 = [
    *(
        (CF.surface_start(), {**SURFACE_BASE, **row}, cols, [0.0, 0.5, 2.0, 10.0, 30.0], 1e-7)
        for row, cols in SURFACE_FD
    ),
    *(
        (
            CF.surface_event(),
            {**EVENT_BASE, **{("xr" if k == "x0" else k): v for k, v in row.items()}},
            tuple("xr" if q == "x0" else q for q in cols) + ("te",),
            [0.0, 0.5, 1.5, 3.0, 30.0],
            1e-7,
        )
        for row, cols in SURFACE_FD
    ),
    *(
        (CF.joint_pair(), {**JOINT_BASE, **row}, cols, [0.0, 0.5, 2.0, 3.2, 3.6, 5.0], 1e-7)
        for row, cols in (
            ({"c2": 2.05}, ("c1", "c2", "p", "q")),
            ({"c1": 2.05}, ("c1", "c2", "p", "q")),
            ({"c2": 1.6, "p": 2.0, "q": 3.0}, ("c1", "c2", "p", "q")),
            ({}, ("p", "q")),
            ({"p": 2.0, "q": -0.5}, ("p", "q")),
            ({"p": 2.0, "q": 3.0}, ("p", "q")),
        )
    ),
    *(
        (
            CF.kepler_time(),
            {"e": e, "M": M, "k0": 0.1, "k1": 1.0},
            ("e", "M", "k0", "k1"),
            [0.0, 5.0, 15.0, 30.0],
            1e-5,
        )
        for e, M in ((0.5, 10.0), (0.9, 20.0), (0.0, 15.37))
    ),
    *(
        (
            CF.quasi_time(),
            {"c": c, "w": math.sqrt(2.0), "k0": 0.1, "k1": 1.0},
            ("c", "w", "k0", "k1"),
            [0.0, 1.0, 10.0, 17.0, 30.0],
            1e-7,
        )
        for c in (0.8, 1.0)
    ),
    *(
        (
            CF.state_event_tie(),
            {"k": 0.2, "th": 4.0, "q": 0.7, "r": 0.5, "tau": TSTAR + d},
            ("k", "th", "q", "r", "tau"),
            [0.0, 2.0, 5.0, 7.0, 30.0],
            1e-7,
        )
        for d in (1.0, -1.0)
    ),
    *(
        (
            CF.state_time(product),
            {"k": 0.2, "th": 4.0, "thr": TSTAR + d, "k2": 0.5, "k3": 0.7},
            ("k", "th", "thr", "k2", "k3"),
            [0.0, 2.0, 5.0, 7.0, 30.0],
            1e-7,
        )
        for product in (False, True)
        for d in (1.0, -1.0)
    ),
    (
        CF.state_time(False),
        {"k": 0.2, "th": 4.0, "thr": TSTAR, "k2": 0.5, "k3": 0.7},
        ("k", "th", "thr", "k2", "k3"),
        [0.0, 2.0, 7.0, 30.0],
        1e-7,
    ),
    *(
        (
            CF.periodic_clock(),
            {**PCLOCK_BASE, **row},
            ("c", "kd", "kc", "T0", "w", "thr"),
            [0.0, 1.0, 4.4, 10.0],
            1e-6,
        )
        for row in ({}, {"kc": 0.5}, {"T0": 0.05}, {"thr": 0.5})
    ),
    *(
        (cf, {"k": k, "x0": x0, "ky": 1.0}, ("k", "x0", "ky"), [0.0, 0.1, 3.0, 11.0, 20.0], 1e-7)
        for cf in (CF.floor_state(), CF.mod_state())
        for k, x0 in ((0.1, 10.3), (0.2, 10.3), (0.1, 10.7))
    ),
]


BAND_BASE = {"m": 2.0, "w": 1.0, "c1": 1.985, "c2": 2.015, "k": 1.0, "X0": 3.0, "V0": 2.0}

#: #2071's band, at times 0.048 or more from every crossing; the rows move the
#: amplitude and phase, the speed (V0 off m, where the amplitude is not
#: stationary in V0), the band and its centre.
FD_CASES_2071 = [
    (
        CF.band_oscillator(count=count),
        {**BAND_BASE, **row},
        CF.BAND_NAMES,
        [0.0, 1.0, 3.0, 10.0, 22.0, 30.0],
        1e-6,
    )
    for count in (False, True)
    for row in (
        {},
        {"X0": 2.5, "V0": 2.6},
        {"w": 1.7, "V0": 2.3},
        {"c1": 1.9, "c2": 2.1},
        {"m": 2.4, "X0": 3.1, "V0": 1.9},
    )
]


@pytest.mark.parametrize(("cf", "values", "cols", "times", "h"), FD_CASES_2046_2 + FD_CASES_2071)
def test_each_part_2_column_is_the_derivative_of_its_closed_forms_species(
    cf, values, cols, times, h
):
    """As above, with the difference quotient's own rounding as a floor: a
    species near 10 moved by h carries about eps*10/h of noise, so a column that
    is exactly 0 (Z's of c2 where Z = t throughout) or tiny beside its species
    (Kepler's dY/de at t = 30, with Y = 10 - 1e-8; the band's dY/dV0 at V0 = m,
    where the amplitude is stationary) is held to that floor. #2071's band
    cases are held to it too."""
    t = np.asarray(times, dtype=float)
    x, got = cf.fn(dict(values), t, "right")
    for q in cols:
        up, down = dict(values, **{q: values[q] + h}), dict(values, **{q: values[q] - h})
        xu, xd = cf.fn(up, t, "right")[0], cf.fn(down, t, "right")[0]
        for s in x:
            if (s, q) not in got:
                continue
            fd = (np.asarray(xu[s]) - np.asarray(xd[s])) / (2 * h)
            col = np.broadcast_to(np.asarray(got[(s, q)], dtype=float), t.shape)
            noise = 64 * np.finfo(float).eps * max(1.0, float(np.abs(x[s]).max())) / h
            atol = max(1e-5 * float(np.abs(fd).max()), noise)
            np.testing.assert_allclose(col, fd, rtol=0, atol=atol, err_msg=f"d{s}/d{q}")


@pytest.mark.parametrize("kind", ["guard", "clamp", "abs"])
@pytest.mark.parametrize("q", [0.5, 1.5])
@pytest.mark.parametrize("kd", [1.0, 0.4, 0.2])
def test_a_drains_closed_form_is_the_integral_of_its_flow(kind, q, kd):
    """#2046's drains: Y is the integral of X^q on X's own side (and |X|^q past
    it for abs), X = x0 - kd*t. Quadrature on each side of t*, in place of the
    branch-by-branch reference, which takes minutes at 30 digits on a power of
    a state that reaches 0."""
    integrate = pytest.importorskip("scipy.integrate")
    x0, ts = 10.0, 10.0 / kd
    times = np.array([0.0, 4.0, 9.5, 10.5, 24.0, 26.0, 30.0])
    x, _ = CF.power_drain(kind, q).fn({"kd": kd, "x0": x0}, times, "right")

    def flow(t):
        X = x0 - kd * t
        return X**q if X > 0 else (-X) ** q if kind == "abs" else 0.0

    for t, y in zip(times, x["Y()"], strict=True):
        edges = [0.0, *([ts] if 0 < ts < t else []), t]
        want = sum(
            integrate.quad(flow, a, b, epsabs=0, epsrel=1e-13)[0]
            for a, b in zip(edges, edges[1:], strict=False)
        )
        assert y == pytest.approx(want, rel=1e-11, abs=1e-12), (t, y, want)


def test_the_log_drains_closed_form_is_the_integral_of_its_flow():
    """``log_surface``'s value where X stays above 0 (t* = 50 past the window)."""
    integrate = pytest.importorskip("scipy.integrate")
    times = np.array([0.0, 7.0, 19.0, 30.0])
    x, _ = CF.log_drain().fn({"kd": 0.2, "x0": 10.0}, times, "right")
    for t, y in zip(times, x["Y()"], strict=True):
        want = integrate.quad(lambda s: math.log(10.0 - 0.2 * s), 0.0, t, epsrel=1e-13)[0]
        assert y == pytest.approx(want, rel=1e-11, abs=1e-12), (t, y, want)


#: Sign scans finer than the branchwise reference's own: the band's windows,
#: 0.03 to 0.038 wide, would hide between its 400 scan times 0.075 apart, as
#: they hide inside one of CVODES's steps (#2071); 4,000 put three or more
#: scan times inside each.
SCANS = {"band_window": 4000, "band_window_sbml": 4000}


@pytest.mark.parametrize(
    ("name", "row", "cols"),
    [
        ("table_index_function", (), ()),
        ("table_step_switch_time", (("tau", 3.3),), ("tau",)),
        ("table_kink_switch_time", (("tau", 3.3),), ("tau",)),
        ("cube_switch", (("c", 1.0612079999999993), ("eps", 0.01)), ()),
        ("graze_near", (), ("a", "T", "c", "k")),
        ("graze_close", (), ("a", "T", "c", "k")),
        ("many_crossings", (("w", math.pi),), ("kx", "w", "c", "k")),
        # #2046's part 2, where the spec can be followed branch by branch: no
        # start on a surface, and no two crossings at one instant.
        ("surface_start", (("x0", 3.7),), ("a", "b", "k0", "k1", "x0", "th")),
        ("joint_pair", (("c2", 2.05),), ("c1", "c2", "p", "q")),
        ("kepler_time", (), ("e", "M", "k0", "k1")),
        ("kepler_time", (("M", 20.0), ("e", 0.9)), ("e", "M", "k0", "k1")),
        ("quasi_time", (), ("c", "w", "k0", "k1")),
        ("quasi_time", (("c", 1.0),), ("c", "w", "k0", "k1")),
        ("state_time_sum", (("dthr", 1.0),), ("k", "th", "thr", "k2", "k3")),
        ("state_time_and", (("dthr", -1.0),), ("k", "th", "thr", "k2", "k3")),
        ("periodic_clock", (("kc", 0.5),), ("c", "kd", "kc", "T0", "w", "thr")),
        # #2071's band, whose 20 crossings the branchwise reference finds on
        # its own (``SCANS``).
        ("band_window", (), CF.BAND_NAMES),
        ("band_window", (("V0", 2.6), ("X0", 2.5)), CF.BAND_NAMES),
        ("band_window_sbml", (), ("c1", "c2", "k")),
    ],
)
def test_the_new_closed_forms_agree_with_the_branchwise_reference(name, row, cols):
    case = BY_NAME[name]
    values = case.values(row)
    span = case.window(values)
    cf = case.reference
    cross = cf.crossings(values, span)
    bw = Branchwise(case.spec, expect=len(cross), scan=SCANS.get(name, Branchwise.scan))
    np.testing.assert_allclose(bw.crossings(values, span), cross, rtol=1e-14)
    t = np.array(sorted(set(np.linspace(*span, 31)) | {float(c) for c in cross}))
    a = bw.solve(values, span, t, case.observe, cols)
    b = cf.solve(values, span, t, case.observe, cols)
    sides = ("species", "species_left") + (("sens", "sens_left") if cols else ())
    for side in sides:
        _close(getattr(a, side), getattr(b, side), 2e-13)


@pytest.mark.parametrize("a", [-3.0, -0.5])
def test_the_surface_slide_agrees_with_filippovs_branchwise_reference(a):
    """``surface_start``'s slide, reached from below at t = 1.3: Filippov's
    weight on O's branch is b/(b - a), 1/4 at a = -3 and 2/3 at -0.5, which the
    branch-by-branch reference (``slides=True``) derives on its own, the columns
    included."""
    case = BY_NAME["surface_start"]
    values = case.values((("a", a), ("x0", 3.7)))
    span = case.window(values)
    cf = case.reference
    cross = cf.crossings(values, span)
    bw = Branchwise(case.spec, expect=len(cross), slides=True)
    np.testing.assert_allclose(bw.crossings(values, span), cross, rtol=1e-13)
    t = np.array(sorted(set(np.linspace(*span, 31)) | {float(c) for c in cross}))
    cols = ("a", "b", "k0", "k1", "x0", "th")
    a_, b_ = (
        bw.solve(values, span, t, case.observe, cols),
        cf.solve(values, span, t, case.observe, cols),
    )
    for side in ("species", "species_left", "sens", "sens_left"):
        x, y = getattr(a_, side).lo, getattr(b_, side).lo
        # Each column against its peak, and no less than 1: X's column of a is
        # 0 here, and the 30-digit reference gives it as a rounding of 0.
        peak = np.maximum(np.maximum(np.abs(x), np.abs(y)).max(axis=0), 1.0)
        np.testing.assert_array_less(np.abs(x - y).max(axis=0), 2e-13 * peak, err_msg=side)


def test_the_band_events_count_is_its_windows_openings():
    """``band_window_event``'s N, the event's firings, counts the openings of
    the band's windows: the event's crossings are every other crossing of the
    band, the first of each window, and N steps by one at each."""
    values = BY_NAME["band_window_event"].values()
    band = CF.band_oscillator(("X", "V", "N"), count=False).crossings(values, SPAN)
    opens = CF.band_oscillator(("X", "V", "N"), count=True).crossings(values, SPAN)
    assert len(band) == 20 and list(opens) == list(band[::2])
    windows = CF.band_windows(values, SPAN[1])
    assert [lo.v for lo, _ in windows] == list(opens)
    t = np.array([0.0, *(o + 1e-3 for o in opens), 30.0])
    x, cols = CF.band_oscillator(("X", "V", "N"), count=True).fn(values, t, "right")
    assert list(x["N"]) == [0.0, *range(1, 11), 10.0]
    assert all(np.all(np.asarray(cols[("N", q)]) == 0) for q in CF.BAND_NAMES)


def test_the_double_apart_events_fire_on_their_own_doubles_in_time_order():
    cf = CF.event_double_apart()
    x, _ = cf.fn({"k": 3.0, "j": 3.0}, np.array([0.3, 0.30000000000000004, 1.0]), "right")
    assert 0.1 * 3.0 == 0.30000000000000004
    assert x["g"].tolist() == [1.0, 1.0, 1.0] and x["D"].tolist()[-1] == 2.0
    x, _ = cf.fn({"k": 3.0, "j": 3.0}, np.array([0.3, 1.0]), "left")
    assert x["h"].tolist() == [0.0, 1.0]


def test_the_unlisted_value_gains_one_window_every_three_from_three_on():
    x, _ = CF.event_unlisted_value().fn({}, np.array([0.05, 2.9, 3.05, 20.0]), "right")
    np.testing.assert_allclose(x["Y"], [0.05, 0.05, 0.10, 0.35], rtol=1e-13)
