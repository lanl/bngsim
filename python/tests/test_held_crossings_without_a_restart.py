"""Contract G3 and D14 in the held engine (``switches='held'``): a crossing that changes
the flows by next to nothing needs no restart, and a root that is crossed again and again
is looked for as often as it is crossed (BIOMD0000000696, issue #2060)."""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest

RTOL, ATOL = 1e-8, 1e-10


def _net(tmp_path: Path, name: str = "m.net", **sections: list[str]) -> bngsim.Model:
    """A model from its sections, each a list of rows without their numbers."""
    text = ""
    for section in ("parameters", "functions", "species", "reactions", "groups"):
        rows = sections[section]
        text += f"begin {section}\n"
        text += "".join(f"    {i} {row}\n" for i, row in enumerate(rows, 1))
        text += f"end {section}\n"
    path = tmp_path / name
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


def _antimony(text: str) -> bngsim.Model:
    pytest.importorskip("antimony")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_antimony_string(f"model m\n{text}\nend")


def _sim(model: bngsim.Model, **kw) -> bngsim.Simulator:
    return bngsim.Simulator(model, method="ode", switches="held", **kw)


def _run(model, t_end, n_points=2, *, rtol=RTOL, atol=ATOL, **kw):
    return _sim(model, **kw).run(t_span=(0.0, t_end), n_points=n_points, rtol=rtol, atol=atol)


def _final(result, name: str) -> float:
    names = [str(n).removesuffix("()") for n in result.species_names]
    return float(np.asarray(result.species)[-1, names.index(name)])


# ── A crossing that changes next to nothing ─────────────────────────────────


def _wave(tmp_path, size: float) -> bngsim.Model:
    """C decays from 100, and P grows by |size·sin(C)| for each unit C falls by: a corner at
    every multiple of pi, which C passes 27 times on its way to 100·exp(-2)."""
    return _net(
        tmp_path,
        parameters=[f"e {size!r}", "a 0.05"],
        functions=["dc() -a*Co", "p() abs(e*sin(Co))*a*Co"],
        species=["C() 100", "P() 0"],
        reactions=["0 1 dc", "0 2 p"],
        groups=["Co 1", "Po 2"],
    )


def _wave_exact(size: float, t_end: float) -> float:
    def area(c):
        turns = math.floor(c / math.pi)
        return 2 * turns + 1 - math.cos(c - math.pi * turns)

    return size * (area(100.0) - area(100.0 * math.exp(-0.05 * t_end)))


def test_a_run_goes_on_over_crossings_that_change_next_to_nothing(tmp_path):
    """The corners of a wave 1e-21 high change the flows by some 1e-11 of the tolerance. Each of
    the 27 restarted the solver, which took 596 steps where C alone takes some 60."""
    got = _run(_wave(tmp_path, 1e-21), 40.0)
    assert got.solver_stats["n_steps"] <= 150


@pytest.mark.parametrize(
    ("size", "most"), [(1e-14, 1e-4), (1e-12, 0.01), (1e-10, 1), (1e-8, 10), (1, 500)]
)
def test_a_wave_that_restarts_the_run_is_added_up_right(tmp_path, size, most):
    """The same wave from far below the tolerance to far above it, where each corner does restart
    the solver. (Where it is large the bound is the solver's own error, which every restart adds to
    on the same side.)"""
    got = _run(_wave(tmp_path, size), 40.0)
    exact = _wave_exact(size, 40.0)
    assert abs(_final(got, "P") - exact) <= most * (RTOL * exact + ATOL)


@pytest.mark.parametrize(("rtol", "atol"), [(1e-4, 1e-8), (1e-6, 1e-10)])
@pytest.mark.parametrize(
    ("a", "w", "f", "g"),
    [(0.3, 2.3, 0.0, 0.0), (0.7073258700028133, 4.947998078128777, 3.95076556061, 1.27713840619)],
    ids=["as it passes 0", "as the run starts"],
)
@pytest.mark.parametrize("part", [1e-9, 1e-8, 8e-8, 1e-6, 1e-5, 8e-5, 1e-3, 0.01, 0.1, 0.3])
def test_a_crossing_gone_over_stays_small_as_the_steps_grow(
    tmp_path, rtol, atol, a, w, f, g, part
):
    """P takes a little while X = sin(t + f) + a·sin(w·t + g), less what that is at 0, is above 0.
    X's tolerance is least where it passes 0, so the steps are short there and grow at once, and
    the solver's own history spans the bend. The same happens as a run starts. Where a crossing
    that changed the flows by a hundredth of the tolerance was gone over, P was 2.5 tolerances off
    after one of them, and below 0. At a ten-millionth it was still 0.6 of one off."""
    size = part * atol
    model = _net(
        tmp_path,
        parameters=[f"e {size!r}", f"a {a!r}", f"w {w!r}", f"f {f!r}", f"g {g!r}"],
        functions=["dx() cos(time()+f)+a*w*cos(w*time()+g)", "p() if(Xo>0,e,0)"],
        species=["X() 0", "P() 0"],
        reactions=["0 1 dx", "0 2 p"],
        groups=["Xo 1"],
    )
    got = _run(model, 60.0, 601, rtol=rtol, atol=atol)
    fine = np.linspace(0.0, 60.0, 600_001)
    above = np.sin(fine + f) + a * np.sin(w * fine + g) > math.sin(f) + a * math.sin(g)
    exact = size * np.concatenate([[0.0], np.cumsum(above[1:]) * 1e-4])[::1000]
    off = np.abs(np.asarray(got.species)[:, 1] - exact)
    # Above that the restarts' own error, in proportion to the size, is the larger one.
    assert np.max(off / (rtol * exact + atol)) <= (0.002 if part <= 1e-4 else 0.03)


def test_a_crossing_gone_over_counts_for_all_that_comes_after_it(tmp_path):
    """P takes G while X is above a threshold, and G grows as exp(8·t). G is 1e-26 at the
    crossing, too little to restart for, and 8 at the end of the run: what P has then came after
    the crossing, and is G/8. Two thresholds make no difference to the steps, as neither is a
    restart."""
    runs = [
        _run(
            _net(
                tmp_path,
                f"{th}.net",
                parameters=["s 1e-26", f"th {th}", "g 8"],
                functions=["dx() 2+cos(5*time())", "dg() s+g*Go", "p() if(Xo>th,Go,0)"],
                species=["X() 0", "G() 0", "P() 0"],
                reactions=["0 1 dx", "0 2 dg", "0 3 p"],
                groups=["Xo 1", "Go 2"],
            ),
            8.0,
            atol=1e-12,
        )
        for th in (0.37, 0.7)
    ]
    for got in runs:
        assert _final(got, "G") > 1
        assert _final(got, "P") == pytest.approx(_final(got, "G") / 8, rel=1e-9)
    assert abs(runs[0].solver_stats["n_steps"] - runs[1].solver_stats["n_steps"]) <= 3


def test_a_sensitivity_run_restarts_at_every_crossing(tmp_path):
    """Its columns take their own jump at each. dP/de = P/e, and dP/da is what the end of the run
    adds, as P depends on C alone."""
    e, t = 1e-3, 40.0
    model = _wave(tmp_path, e)
    got = _run(model, t, rtol=1e-10, atol=1e-13, sensitivity_params=["e", "a"])
    c = 100.0 * math.exp(-0.05 * t)
    exact = [_wave_exact(1.0, t), e * abs(math.sin(c)) * t * c]
    np.testing.assert_allclose(np.asarray(got.sensitivities)[-1, 1], exact, rtol=1e-5)


def _jump(tmp_path, eps: float) -> bngsim.Model:
    """X falls from 1 at rate 1, and at rate 1 - eps under 0.4321."""
    return _net(
        tmp_path,
        parameters=[f"eps {eps!r}", "th 0.4321"],
        functions=["r() if(Xo<th,-1+eps,-1)"],
        species=["X() 1"],
        reactions=["0 1 r"],
        groups=["Xo 1"],
    )


@pytest.mark.parametrize("eps", [1e-15, 1e-14, 1e-13, 5e-13, 5e-12, 2e-11, 1e-9, 1e-6, 1e-3])
def test_pin_kHeldNoRestart(tmp_path, eps):
    """Pins ``kHeldNoRestart`` (= 1e-10 in src/held_engine.hpp): the most that a crossing
    gone over with no restart may change the flows by, as a part of the tolerance over the step.
    The step over 0.4321 is some 0.8 long and the tolerance at its end is some 0.01, so the largest
    jump gone over is near 1.2e-12."""
    rtol, atol = 1e-2, 1e-2
    got = _run(_jump(tmp_path, eps), 0.9, rtol=rtol, atol=atol)
    exact = 0.4321 - (1 - eps) * (0.9 - (1 - 0.4321))
    assert abs(_final(got, "X") - exact) <= 1e-6 * (rtol * exact + atol)
    n_steps = got.solver_stats["n_steps"]
    assert n_steps <= 4 if eps < 1.2e-12 else n_steps >= 5


@pytest.mark.parametrize("rate, within", [(1000, 2e-3), (10000, 2e-2)])
def test_a_burst_that_begins_at_the_crossing_is_not_gone_over(rate, within):
    """X falls through 1/e at t = 5, in the middle of a long step, and Y gains 1 from there,
    most of it within ``1/rate``. By the middle of what was left of the step the rate was 0
    again, so the crossing changed nothing where it was read, and Y stayed at 0 (issue #2060).
    Y is out by ``rate`` times as much as the crossing's time is."""
    model = _antimony(
        f"""species X = 1; species Y = 0; X' = -0.2*X;
        Y' = piecewise({rate}*exp(-{rate}*(time - 5)), X < exp(-1), 0);"""
    )
    assert _final(_run(model, 20.0), "Y") == pytest.approx(1.0, abs=within)


@pytest.mark.parametrize("rate", [1, 100, 10000])
def test_a_burst_that_grows_from_nothing_at_the_crossing_is_not_gone_over(rate):
    """f crosses 0 at t0 = 3.37, where the run has stood still up to there and its step goes on to
    t = 206. This burst is 0 at the crossing too and grows from there, as one that ``max(0, ...)``
    lets through does, and is over a few times ``1/rate`` later (issue #2060). It shows a
    ten-millionth of the way to the end of the step."""
    t0 = 3.3677432180846512
    f = "(1 - exp(-time/7.61) - 2^(-time/2.27))"
    model = _antimony(
        f"species Y = 0; Y' = piecewise({rate}*{f}*exp(-{rate}*(time - {t0})), {f} >= 0, 0);"
    )
    t = t0 + np.linspace(0.0, 60.0 / rate, 200001)
    burst = rate * (1 - np.exp(-t / 7.61) - 2 ** (-t / 2.27)) * np.exp(-rate * (t - t0))
    got = _final(_run(model, 600.0, rtol=1e-9, atol=1e-13), "Y")
    assert got == pytest.approx(np.trapezoid(burst, t), rel=1e-5)


@pytest.mark.parametrize("back", [0.25, 0.225], ids=["zero at the end", "zero in the middle"])
def test_what_a_crossing_changes_is_read_over_the_rest_of_the_step(tmp_path, back):
    """X = t to within 1e-9, and P takes (X - 0.2)·(back - X) from X = 0.2 on. The step that
    crosses 0.2 ends at 0.25, where Q starts. What the crossing changes is 0 at 0.2 itself, and
    again at the end of that step or half way to it."""
    model = _net(
        tmp_path,
        parameters=[f"b {back!r}", "e 1e-9"],
        functions=[
            "one() 1-e*Xo",
            "p() if(Xo>0.2,(Xo-0.2)*(b-Xo),0)",
            "q() if(time()>0.25,1,0)",
        ],
        species=["X() 0", "P() 0", "Q() 0"],
        reactions=["0 1 one", "0 2 p", "0 3 q"],
        groups=["Xo 1"],
    )
    got = _run(model, 0.3)
    want = (back - 0.2) * 0.1**2 / 2 - 0.1**3 / 3
    assert _final(got, "P") == pytest.approx(want, abs=1e-8)


# ── A switch that only the outputs read ─────────────────────────────────────


def test_a_switch_only_the_outputs_read_does_not_move_the_run(tmp_path):
    """The same run with the threshold X passes and with one it never reaches, to the bit."""
    runs = [
        _run(
            _net(
                tmp_path,
                f"{th}.net",
                parameters=["k 1", f"th {th}"],
                functions=["flag() if(Xo>th,1,0)"],
                species=["X() 1", "Y() 0"],
                reactions=["1 2 k"],
                groups=["Xo 1"],
            ),
            5.0,
            51,
        )
        for th in (0.5, 2.0)
    ]
    np.testing.assert_array_equal(np.asarray(runs[0].species), np.asarray(runs[1].species))
    assert runs[0].solver_stats["n_steps"] == runs[1].solver_stats["n_steps"]
    flag = np.asarray(runs[0].expressions["flag"])
    np.testing.assert_array_equal(flag, np.asarray(runs[0].time) < math.log(2))


@pytest.mark.parametrize("size", [0.0, 1e-21, 1.0])
@pytest.mark.parametrize("bend", [0.0, 1e-3])
def test_every_row_is_on_its_branch_where_the_steps_are_long(tmp_path, size, bend):
    """Contract D14. C is a straight line, or nearly one, so nothing but the crossings of
    sin(C) = 0 holds the steps back, and one step went over many of them. With the screen's 15
    points alone, 8789 of the 20001 rows were on the wrong branch."""
    model = _net(
        tmp_path,
        parameters=["a 2", f"b {bend!r}", f"e {size!r}"],
        functions=[
            "dc() a*Yo",
            "sg() if(sin(Co)>0,1,-1)",
            "p() e*if(sin(Co)>0,1,-1)",
            "dy() -b*Yo",
        ],
        species=["C() 1", "P() 0", "Y() 1"],
        reactions=["0 1 dc", "0 2 p", "0 3 dy"],
        groups=["Co 1", "Po 2", "Yo 3"],
    )
    got = _run(model, 100.0, 20001)
    t = np.asarray(got.time)
    c = 1 + (2 * t if bend == 0 else 2 / bend * (1 - np.exp(-bend * t)))
    sure = np.abs(np.sin(c)) > 1e-4
    side = np.asarray(got.expressions["sg"])
    np.testing.assert_array_equal(side[sure], np.where(np.sin(c) > 0, 1, -1)[sure])


def _watches(model) -> None:
    """A run of ``model`` looks for the crossings of its one condition."""
    plan = _sim(model)._held.plan(0.0, 1.0, model._core.get_state())
    assert len(plan.roots) == 1 and not plan.at_rows


def _wrong_rows(tmp_path, condition, value, t_end, rtol) -> int:
    """The rows on the wrong side of `condition` > 0, a function of C, where C = 1 + t to within
    1e-7 of itself. (With a constant rate the crossings would be on the plan.) P's rate, which is
    0, reads the condition: a run watches for none that only outputs read (issue #2551)."""
    model = _net(
        tmp_path,
        parameters=["e 1e-7", "z 0"],
        functions=["dc() 1-e*Co", f"sg() if({condition}>0,1,-1)", "p() z*sg()"],
        species=["C() 1", "P() 0"],
        reactions=["0 1 dc", "0 2 p"],
        groups=["Co 1"],
    )
    _watches(model)
    got = _run(model, t_end, 20001, rtol=rtol, atol=rtol / 100)
    s = value(np.asarray(got.observables["Co"]))
    sure = np.abs(s) > 1e-3
    side = np.asarray(got.expressions["sg"])
    return int((side[sure] != np.where(s > 0, 1, -1)[sure]).sum())


def test_the_time_to_the_first_crossing_says_how_often_to_look(tmp_path):
    """With nothing to go by until the second crossing, 18 rows were wrong."""
    assert not _wrong_rows(
        tmp_path, "(sin(2*Co)-0.9)", lambda c: np.sin(2 * c) - 0.9, 1000.0, rtol=1e-4
    )


def test_a_crossing_just_after_the_start_does_not_slow_the_rest_of_the_run(tmp_path):
    """X is over 0 from t = 1e-5 to t = 1, and never again. The time from the start to the first
    crossing stayed one of the two that say how often to look, so each step was read at up to
    1,000 points: BIOMD0000000401 took 4.1 ms where it takes 0.6. Here such a run took 6.5 times as
    long as one that starts over 0, and takes 1.1 times as long now. The two take turns, so that a
    slow spell of the machine meets both."""

    def ready(name: str, start: float):
        model = _net(
            tmp_path,
            name,
            parameters=["w 40"],
            functions=["dx() 1-2*time()/(1+1e-5)", "dy() w*Zo", "dz() -w*Yo", "p() if(Xo>0,1,0)"],
            species=[f"X() {start!r}", "Y() 1", "Z() 0", "P() 0"],
            reactions=["0 1 dx", "0 2 dy", "0 3 dz", "0 4 p"],
            groups=["Xo 1", "Yo 2", "Zo 3"],
        )
        return model, _sim(model)

    def spent(model, sim) -> float:
        began = time.process_time()
        for _ in range(40):  # 0.2 s: the clock of Windows has ticks of 0.016 s
            model.reset()
            sim.run(t_span=(0.0, 10.0), n_points=2, rtol=RTOL, atol=ATOL)
        return time.process_time() - began

    crosses, over = ready("crosses.net", -1e-5), ready("over.net", 1e-5)
    times = [(spent(*crosses), spent(*over)) for _ in range(5)]
    assert min(a for a, _ in times) < 3 * min(b for _, b in times), times


@pytest.mark.parametrize("threshold", [0.8, 0.9, 0.95])
def test_a_short_window_is_not_forgotten_over_the_long_wait_for_the_next(tmp_path, threshold):
    """sin(2·C) stays above 0.95 for 0.3 and below it for 2.8. By the time since the last crossing
    alone, 38, 263 and 331 rows were wrong."""
    assert not _wrong_rows(
        tmp_path,
        f"(sin(2*Co)-{threshold!r})",
        lambda c: np.sin(2 * c) - threshold,
        2000.0,
        rtol=1e-8,
    )


def test_pin_kHeldCrossingsPassed(tmp_path):
    """Pins ``kHeldCrossingsPassed`` (= 5 in src/held_engine.hpp): with no restart after some
    number of crossings on one step the steps would go on growing tenfold, until each has more
    crossings than the screen has points."""
    assert not _wrong_rows(tmp_path, "sin(2*Co)", lambda c: np.sin(2 * c), 20000.0, rtol=1e-8)


def test_pin_kHeldMostScreenPoints(tmp_path):
    """Pins ``kHeldMostScreenPoints`` (= 1000 in src/held_engine.hpp)."""
    assert not _wrong_rows(tmp_path, "sin(2*Co)", lambda c: np.sin(2 * c), 2000.0, rtol=1e-4)


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("a, w, phase, threshold", [(0.6, 5.2, 1, 0.7), (1.0, 7.0, 1, 0.9)])
def test_pin_kHeldPointsPerCrossing(tmp_path, a, w, phase, threshold, rtol):
    """Pins ``kHeldPointsPerCrossing`` (= 8 in src/held_engine.hpp): the sum of two sines, whose
    windows are of many widths."""
    assert not _wrong_rows(
        tmp_path,
        f"(sin(2*Co)+{a!r}*sin({w!r}*Co+{phase})-{threshold!r})",
        lambda c: np.sin(2 * c) + a * np.sin(w * c + phase) - threshold,
        1000.0,
        rtol=rtol,
    )


# Not 100 at 1e-3: a run is refused at the 1,000th crossing so close together of a condition a
# rate reads.
@pytest.mark.parametrize(
    ("w", "rtol"), [(10.0, 1e-3), (10.0, 1e-4), (10.0, 1e-6), (100.0, 1e-4), (100.0, 1e-6)]
)
def test_crossings_that_come_ever_closer_together_are_all_found(tmp_path, rtol, w):
    """C grows as exp(t), so that the crossings of sin(w·C) = 0 are closer over one step than they
    were before it."""
    model = _net(
        tmp_path,
        parameters=["a 1", f"w {w!r}", "z 0"],
        functions=["dc() a*Co", "sg() if(sin(w*Co)>0,1,-1)", "p() z*sg()"],
        species=["C() 1", "P() 0"],
        reactions=["0 1 dc", "0 2 p"],
        groups=["Co 1"],
    )
    _watches(model)
    got = _run(model, 4.0, 40001, rtol=rtol, atol=1e-12)
    s = np.sin(w * np.asarray(got.observables["Co"]))
    sure = np.abs(s) > 1e-6
    side = np.asarray(got.expressions["sg"])
    np.testing.assert_array_equal(side[sure], np.where(s > 0, 1, -1)[sure])


# ── What a run asks for does not move it (contract G6) ──────────────────────


def test_rows_and_a_stop_condition_do_not_move_a_run_that_goes_on(tmp_path):
    plain = _run(_wave(tmp_path, 1e-21), 40.0)
    rows = _run(_wave(tmp_path, 1e-21), 40.0, 4001)
    sim = _sim(_wave(tmp_path, 1e-21))
    sim.add_stop_condition("Co < 1", label="never")
    stopped = sim.run(t_span=(0.0, 40.0), n_points=2, rtol=RTOL, atol=ATOL)
    for other in (rows, stopped):
        np.testing.assert_array_equal(np.asarray(other.species)[-1], np.asarray(plain.species)[-1])


# ── Events ──────────────────────────────────────────────────────────────────


def test_an_event_at_a_crossing_that_changes_next_to_nothing_keeps_what_it_sets(tmp_path):
    """X falls through 0.5 at t = ln 2, where the rate of P changes by 1e-21 and an event adds 1
    to N and to Y. Y's rate does not read N."""
    got = _run(
        _antimony(
            """
  species X = 1, Y = 0, N = 0, P = 0;
  X' = -X;  Y' = -Y;  N' = 0;  P' = piecewise(1e-21, X < 0.5, 0);
  E1: at (X < 0.5): N = N + 1, Y = Y + 1;"""
        ),
        3.0,
    )
    assert _final(got, "N") == 1
    assert _final(got, "Y") == pytest.approx(2 * math.exp(-3.0), rel=1e-6)


PHASE = "species ph = 0, N = 0, L = 0; w = 2*3.141592653589793/24; N' = 0;"
LIGHT = "L' = piecewise(1, sin(ph) > 0.3, 0); E1: at (sin(ph) > 0.3): N = N + 1;"


@pytest.mark.parametrize(
    "law",
    [
        "-> ph; w;",
        "species Y = 1; Y' = 0; -> ph; w*Y;",
        "species $Y = 1; -> ph; w*Y;",
        "species Y = 1.5; Y' = 1 - Y; -> ph; w*Y;",
    ],
    ids=["constant", "constant species", "fixed species", "settling species"],
)
def test_a_daily_cycle_has_every_day(law):
    """A light that is on for part of every day of 200, by a phase that goes round. Where the
    phase's rate is a constant times a species that does not change, the run saw 42 of the days."""
    got = _run(_antimony(f"{PHASE} {law} {LIGHT}"), 4800.0, rtol=1e-6, atol=1e-9)
    # The settling species, 1 + exp(-t)/2, puts the phase up to w/2 ahead.
    ahead = 0.5 if "1.5" in law else 0.0
    w = 2 * math.pi / 24

    def when(phase: float) -> float:
        t = phase / w
        for _ in range(60):
            t = phase / w - ahead * (1 - math.exp(-t))
        return min(t, 4800.0)

    on, off = math.asin(0.3), math.pi - math.asin(0.3)
    light = sum(when(2 * math.pi * d + off) - when(2 * math.pi * d + on) for d in range(201))
    assert _final(got, "N") == 200
    assert _final(got, "L") == pytest.approx(light, rel=1e-4)


def test_an_event_that_shares_its_condition_with_a_switch_fires_every_time():
    """The phase slows down as Y decays, and the steps grow until one has several crossings. At
    the switch's crossing the flow of the trigger's own comparison turned, the side the trigger
    had kept was dropped, and the state was read past it already: from day 100 on every other
    day was missed, 40 of 196."""
    k = 1e-5
    law = f"species Y = 1; Y' = -{k}*Y; -> ph; w*Y;"
    got = _run(_antimony(f"{PHASE} {law} {LIGHT}"), 4800.0, rtol=1e-6, atol=1e-9)
    phase = 2 * math.pi / 24 * (1 - math.exp(-k * 4800)) / k
    days = sum(2 * math.pi * d + math.asin(0.3) < phase for d in range(201))
    assert _final(got, "N") == days == 196


# ── A state at rest ─────────────────────────────────────────────────────────

# BIOMD0000000696 (Boada 2016): a quorum-sensing circuit that runs down to rest. S and P add up
# how far x8 and x6 have moved.
QUORUM = """
  species x1, x2, x3, x4, x5, x6, x7, x8, x9;
  M := -((0.035 + 20)/0.4) + sqrt((0.035 + 20)^2 + 0.8*(0.1*x2*x3 + 2*x4))/0.4;
  K := 1e-15*240000000/180;
  x1 = 0.0432*104/0.3624;  x2 = 0.0432*104*80/(0.3624*0.035);  x9 = 9000;
  x3 = 0;  x4 = 0;  x5 = 0;  x6 = 0;  x7 = 0;  x8 = 0;  S = 1e-15;  P = 0;
  -> x1; 104;  x1 -> x1 + x2; 80*x1;  x1 -> ; 0.3624*x1;  x2 -> ; 0.035*x2;
  x2 + x3 -> ; 0.1*x2*x3;  x3 -> ; 0.06*x3;  x3 -> ; 0.0164*x3;  x9 -> ; 0.0164*x9;
  x4 -> ; 0.035*x4;  -> x5; x4/(107.4 + x4);  x5 -> x5 + x6; x5;  x6 -> ; 0.016*x6;
  x5 -> ; 0.3624*x5;
  -> x7; (x4 + 0.0575*x6 + 0.428*x4*x6)/(0.2 + 0.01*x4 + 1.15*x6 + 8.56*x4*x6);
  x7 -> x7 + x8; 11.42*x7;  x8 -> ; 0.2784*x8;  x7 -> ; 0.3624*x7;  x4 -> ; x4;
  -> x2 + x3; 20*M;  -> x4; 0.1*M*M;  x9 -> x9 + x3; 0.06*x9;  x9 -> ; K*0.06*x9;
  -> x9; K*0.06*x3;
  S' = abs(rateOf(x8));  P' = abs(rateOf(x6));"""


def test_a_run_at_rest_goes_on_over_crossings_made_by_rounding():
    """At rest the rates of x8 and x6 go round zero for ever, by their rounding. Each crossing
    restarted the solver, which took 2,569 steps more to t = 1e6 than to t = 1000."""
    model = _antimony(QUORUM)
    short = _run(model, 1e3)
    model.reset()
    long = _run(model, 1e6)
    assert long.solver_stats["n_steps"] <= 1.4 * short.solver_stats["n_steps"]
    settled = _sim(_antimony(QUORUM)).steady_state()
    assert settled.converged
    at_rest = dict(zip(settled.species_names, np.asarray(settled.concentrations), strict=True))
    x1 = 104 / 0.3624
    assert at_rest["x1"] == pytest.approx(x1, rel=1e-8)
    assert at_rest["x2"] == pytest.approx(80 * x1 / 0.035, rel=1e-8)
    for name in ("S", "P"):
        assert at_rest[name] == pytest.approx(_final(long, name), rel=1e-6)


# ── The rates of change that a switch reads ─────────────────────────────────

RATES = {
    # What the rate of A reads, and what a switch on rateOf(A) is to compare it with.
    "one reaction": ("species A = 1; A -> ; k*A;", "rateOf(A) < -0.3*k"),
    "a volume": (
        "compartment c = 2.5; species A in c; A = 1; A -> ; k*A*c;",
        "rateOf(A) < -0.3*k",
    ),
    "an amount": (
        "compartment c = 2.5; substanceOnly species A in c; A = 1; A -> ; k*A;",
        "rateOf(A) < -0.3*k",
    ),
    "several reactions": (
        "species A = 1; A -> ; 2*k*A; -> A; k*A; A -> A; 7*A;",
        "rateOf(A) < -0.3*k",
    ),
    "a rule": ("species A = 1; A' = -k*A;", "rateOf(A) < -0.3*k"),
    "a function": ("species A = 1; v := k*A; A -> ; v;", "rateOf(A) < -0.3*k"),
    "a fixed species beside it": (
        "species A = 1, $F = 3; F + A -> ; k*A*F/3;",
        "rateOf(A) + rateOf(F) < -0.3*k",
    ),
    "the rate of a rate": (
        "species A = 1, B = 0; A -> ; k*A; B' = rateOf(A);",
        "rateOf(B) < -0.3*k",
    ),
}


@pytest.mark.parametrize("name", RATES)
def test_a_switch_on_a_rate_of_change_turns_when_it_does(name):
    """A = exp(-k·t), so its rate is under -0.3·k until t = ln(1/0.3)/k. The rates that the
    switches read are worked out alone, but for a model with a table function, where all of them
    are: the two runs are the same to the bit."""
    law, condition = RATES[name]
    text = f"k = 0.7; species P = 0; {law} P' = piecewise(1, {condition}, 0);"
    got = _run(_antimony(text), 5.0, 11)
    assert _final(got, "P") == pytest.approx(math.log(1 / 0.3) / 0.7, rel=1e-6)
    model = _antimony(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.add_table_function("unread", times=[0.0, 1.0, 9.0], values=[0.0, 1.0, 2.0])
    np.testing.assert_array_equal(
        np.asarray(got.species), np.asarray(_run(model, 5.0, 11).species)
    )
