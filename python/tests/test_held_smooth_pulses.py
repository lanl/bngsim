"""The held engine never steps over a smooth pulse of the time or of a clock (contract G2).

A dose of a bell curve at noon each day, ``exp(-((time - 24*floor(time/24) - 12)/0.75)^2)``, is
flat for most of the day, where the solver's steps grow past the next noon. On the held engine a
run of 100 days kept 1 to 3 of its doses, with no error, at every tolerance. A stop now goes on
the way up each such pulse (``bngsim._smooth_terms``), however it is written.

Oracle: the area under one pulse, in closed form, times how many of them the run has.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim import _smooth_terms as terms

U = "(time - P*floor(time/P))"
#: The area of a bell curve a width of 1 wide.
BELL = math.sqrt(math.pi)

#: Pulses about ``c`` each ``P``, ``w`` wide, each with its area.
TRAINS = {
    "bell curve by floor": (f"exp(-(({U} - c)/w)^2)", lambda P, w: BELL * w),
    "bell curve by mod": ("exp(-((rem(time, P) - c)/w)^2)", lambda P, w: BELL * w),
    "sech": (f"1/cosh(({U} - c)/w)", lambda P, w: math.pi * w),
    "two logistics": (
        f"1/((1 + exp(-({U} - c + 5*w)/(w/4)))*(1 + exp(({U} - c - 5*w)/(w/4))))",
        lambda P, w: 10.0 * w / -math.expm1(-40.0),
    ),
    "square of a bell curve": (f"exp(-(({U} - c)/w)^2)^2", lambda P, w: BELL * w / math.sqrt(2)),
    "power of a cosine": (
        "((1 + cos(2*pi*(time - c)/P))/2)^400",
        lambda P, w: P * math.exp(math.lgamma(801) - 2 * math.lgamma(401) - 800 * math.log(2)),
    ),
    "exp of a cosine": (
        "exp(300*(cos(2*pi*(time - c)/P) - 1))",
        lambda P, w: P * math.exp(-300.0) * float(np.i0(300.0)),
    ),
    "sine to the 200th": (
        "sin(pi*time/P)^200",
        lambda P, w: P * math.exp(math.lgamma(201) - 2 * math.lgamma(101) - 200 * math.log(2)),
    ),
}


def _run(text: str, t_end: float, *, params=None, sens=None, **kw):
    model = bngsim.Model.from_antimony_string(f"model m\n{text}\nend")
    for name, value in (params or {}).items():
        model.set_param(name, value)
    more = {} if sens is None else {"sensitivity_params": sens}
    sim = bngsim.Simulator(model, switches="held", **more)
    kw = {"t_span": (0.0, t_end), "n_points": 2, "rtol": 1e-10, "atol": 1e-12} | kw
    return sim.run(**kw)


def _last(result, name: str = "X") -> float:
    return float(np.asarray(result.species)[-1, list(result.species_names).index(name)])


@pytest.mark.parametrize("n_points", [2, 101])
@pytest.mark.parametrize(
    ("P", "c", "w"),
    [(24.0, 12.0, 0.75), (168.0, 84.0, 1.5), (720.0, 360.0, 3.0), (1.0, 0.3, 0.001)],
    ids=["daily", "weekly", "monthly", "narrow"],
)
@pytest.mark.parametrize("shape", list(TRAINS))
def test_a_train_of_pulses_keeps_each_one(shape, P, c, w, n_points) -> None:
    law, area = TRAINS[shape]
    out = _run(f"X = 0; P = {P}; c = {c}; w = {w}; J1: -> X; 5*{law};", 40 * P, n_points=n_points)
    assert _last(out) == pytest.approx(5 * 40 * area(P, w), rel=1e-5)


@pytest.mark.parametrize("rtol", [1e-4, 1e-6, 1e-9, 1e-12])
def test_no_tolerance_loses_a_dose(rtol) -> None:
    law = TRAINS["bell curve by floor"][0]
    text = f"X = 0; P = 168; c = 84; w = 1.5; J1: -> X; {law};"
    out = _run(text, 168.0 * 40, rtol=rtol, atol=rtol * 1e-2)
    # The solver's own error adds up over some 40 steps of each of 40 doses.
    assert _last(out) == pytest.approx(40 * 1.5 * BELL, rel=1600 * rtol)


@pytest.mark.parametrize("k", [0.01, 1.0, 1000.0], ids=["slow", "fast", "stiff"])
def test_a_dose_that_is_cleared(k) -> None:
    """What was cleared and what is left are what was given, and what is left is the last dose's,
    after a clearance slow against the 168 hours between them."""
    law = TRAINS["bell curve by floor"][0]
    text = f"X = 0; A = 0; P = 168; c = 84; w = 1.5; k = {k}; J1: -> X; {law}; J2: X -> A; k*X;"
    out = _run(text, 168.0 * 20)
    given = 1.5 * BELL
    assert _last(out) + _last(out, "A") == pytest.approx(20 * given, rel=1e-5)
    each = given * math.exp(-84.0 * k) * math.exp(min((k * 1.5) ** 2 / 4, 700.0))
    left = each * -math.expm1(-20 * 168.0 * k) / -math.expm1(-168.0 * k)
    assert _last(out) == pytest.approx(left, rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("rate", [1.0, 2.0])
def test_on_a_counter_clock(rate) -> None:
    law = TRAINS["bell curve by floor"][0].replace("time", "T")
    text = f"X = 0; T = 0; T' = {rate}; P = 24; c = 12; w = 0.75; J1: -> X; {law};"
    assert _last(_run(text, 2400.0)) == pytest.approx(rate * 100 * 0.75 * BELL / rate, rel=1e-5)


@pytest.mark.parametrize(
    ("law", "area"),
    [
        ("exp(-((T - 5)/0.1)^2)", 0.1 * BELL),
        ("(T/24)^200", 24.0 / 201.0),
        ("1/(1 + ((T - 5)/0.05)^8)", 0.05 * math.pi / 4 / math.sin(math.pi / 8)),
    ],
    ids=["bell curve", "power", "rational"],
)
def test_on_a_clock_an_event_sets_back_each_day(law, area) -> None:
    text = f"X = 0; T = 0; T' = 1; J1: -> X; {law}; E: at (T >= 24): T = 0;"
    assert _last(_run(text, 24.0 * 200)) == pytest.approx(200 * area, rel=1e-5)


@pytest.mark.parametrize("delay", ["", "2 after "], ids=["at once", "delayed"])
def test_at_a_time_an_event_moves(delay) -> None:
    """The event moves the centre on by a day once each dose is over."""
    text = (
        "X = 0; tc = 5; J1: -> X; 1/cosh((time - tc)/0.05);"
        f" E: at {delay}(time >= tc + 10): tc = tc + 24;"
    )
    assert _last(_run(text, 24.0 * 50)) == pytest.approx(50 * 0.05 * math.pi, rel=1e-5)


@pytest.mark.parametrize(
    ("base", "log"), [("2", math.log(2)), ("10", math.log(10)), ("k", math.log(3))]
)
def test_a_bell_curve_of_another_base(base, log) -> None:
    out = _run(f"X = 0; k = 3; J1: -> X; {base}^(-((time - 50)/0.1)^2);", 100.0)
    assert _last(out) == pytest.approx(0.1 * BELL / math.sqrt(log), rel=1e-6)


@pytest.mark.parametrize("w", [0.1, 0.01])
@pytest.mark.parametrize("at", [3.0, 9.0])
def test_a_daily_dose_on_top_of_a_daily_wave(at, w) -> None:
    """A saturating uptake of a wave with a dose on it: the wave and the dose are one term."""

    def rate(t, dose):
        signal = 5.0 + np.sin(2 * np.pi * t / 24) + dose * np.exp(-(((t - at) / w) ** 2))
        return signal**2 / (25.0 + signal**2)

    def area(t, dose):
        v = rate(t, dose)
        return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)))

    near = np.linspace(at - 10 * w, at + 10 * w, 200_001)
    day = np.linspace(0.0, 24.0, 200_001)
    want = 20 * (area(day, 0.0) + area(near, 3.0) - area(near, 0.0))
    text = (
        f"X = 0; G := 5 + sin(2*pi*time/24) + 3*exp(-((time - 24*floor(time/24) - {at})/{w})^2);"
        " J1: -> X; G^2/(25 + G^2);"
    )
    assert _last(_run(text, 480.0)) == pytest.approx(want, rel=1e-6)


def test_from_a_late_start() -> None:
    law = TRAINS["bell curve by floor"][0]
    out = _run(
        f"X = 0; P = 24; c = 12; w = 0.75; J1: -> X; {law};", 0.0, t_span=(24e4, 24e4 + 2400)
    )
    assert _last(out) == pytest.approx(100 * 0.75 * BELL, rel=1e-5)


def test_a_train_that_a_window_opens_and_closes() -> None:
    law = f"piecewise({TRAINS['bell curve by floor'][0]}, time > 240 && time < 720, 0)"
    out = _run(f"X = 0; P = 24; c = 12; w = 0.75; J1: -> X; {law};", 2400.0)
    assert _last(out) == pytest.approx(20 * 0.75 * BELL, rel=1e-5)


@pytest.mark.parametrize(
    ("start", "event", "area"),
    [
        ("A = 0", "A = 2", 2 * 50 * 0.75),
        ("A := 2*B; B = 0", "B = 1", 2 * 50 * 0.75),
        ("c = 12", "c = 7", 100 * 0.75),
        ("w = 0.75", "w = 0.1", 50 * 0.75 + 50 * 0.1),
        ("P = 24", "P = 12", 50 * 0.75 + 100 * 0.75),
    ],
    ids=["amplitude", "amplitude-by-a-rule", "centre", "width", "period"],
)
def test_a_train_an_event_changes(start, event, area) -> None:
    """The event writes a value the doses hang on, half way through a run of 100 days."""
    given = {"A": "A = 1", "P": "P = 24", "c": "c = 5", "w": "w = 0.75"} | {start[0]: start}
    law = f"A*{TRAINS['bell curve by floor'][0]}"
    text = "; ".join(["X = 0", *given.values()])
    out = _run(f"{text}; J1: -> X; {law}; E: at (time > 1200): {event};", 2400.0)
    assert _last(out) == pytest.approx(area * BELL, rel=1e-5)


@pytest.mark.parametrize("end", [11.0, 11.5, 12.0, 12.6])
def test_a_run_that_ends_inside_a_pulse(end) -> None:
    """The step that reaches the last row may be taken past it, over the pulse."""
    law = TRAINS["bell curve by floor"][0]
    out = _run(f"X = 0; P = 24; c = 12; w = 0.75; J1: -> X; {law};", 240.0 + end)
    want = 0.75 * BELL * (10 + 0.5 * (1 + math.erf((end - 12.0) / 0.75)))
    assert _last(out) == pytest.approx(want, rel=1e-6)


def test_pulses_that_come_ever_faster() -> None:
    """No period, and each pulse nearer to the last: ``exp(200*(sin(time^2/50) - 1))``."""
    t = np.linspace(0.0, 100.0, 2_000_001)
    v = np.exp(200.0 * (np.sin(t * t / 50.0) - 1.0))
    want = float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)))
    out = _run("X = 0; J1: -> X; exp(200*(sin(time^2/50) - 1));", 100.0)
    assert _last(out) == pytest.approx(want, rel=1e-5)


def test_the_columns_of_a_train() -> None:
    """The dose is ``A*w*sqrt(pi)`` a day, wherever in the day its centre is."""
    law = TRAINS["bell curve by floor"][0]
    out = _run(
        f"X = 0; A = 3; P = 24; c = 12; w = 0.75; J1: -> X; A*{law};",
        2400.0,
        sens=["A", "w", "c"],
        n_points=11,
    )
    got = np.asarray(out.sensitivities)[-1, 0]
    x = 300 * 0.75 * BELL
    np.testing.assert_allclose(got, [x / 3, x / 0.75, 0.0], rtol=1e-5, atol=1e-4)


def test_an_event_that_moves_no_pulse_asks_for_none(monkeypatch) -> None:
    """Every fire of ``Y`` back to 0 listed each dose left in the run again: 26 s for 4,000 days
    of them, and 1.2 s now. The run keeps the stops it has."""
    asked = []
    listed = terms.SmoothTerm.stops

    def counted(self, *args):
        out = listed(self, *args)
        asked.append(len(out))
        return out

    monkeypatch.setattr(terms.SmoothTerm, "stops", counted)
    monkeypatch.delenv("BNGSIM_HELD_CHECK_REPLANS", raising=False)
    law = TRAINS["bell curve by floor"][0]
    text = (
        f"X = 0; Y = 0; P = 24; c = 12; w = 0.75; J1: -> X; {law}; J2: -> Y; 1;"
        " E: at (Y > 5): Y = 0;"
    )
    assert _last(_run(text, 2400.0)) == pytest.approx(100 * 0.75 * BELL, rel=1e-5)
    assert asked == [100]


def test_an_event_a_rounding_after_a_stop_passes_the_replan_check(monkeypatch) -> None:
    """The clock's pulse at 53 has its stop there, and an unrelated event fires 2e-14 later. The
    clock then reads a rounding short of the pulse, so a full replan lists its stop again, and the
    check said the run had lost it."""
    monkeypatch.setenv("BNGSIM_HELD_CHECK_REPLANS", "1")
    text = (
        "X = 0; Y = 0; T = 0; T' = 1; J1: -> X; 1/cosh((T-5)/0.05); J2: -> Y; 1;"
        " E: at (T >= 24): T = 0; F: at (Y > 5.3): Y = 0;"
    )
    assert _last(_run(text, 96.0)) == pytest.approx(4 * 0.05 * math.pi, rel=1e-3)


def test_a_run_after_a_parameter_is_set_has_stops_of_its_own() -> None:
    """A run is given the plan of an earlier one where it reads the same. The plan did not know
    that it read these, so the doses of a run with a new width were stepped over."""
    law = TRAINS["bell curve by floor"][0]
    model = bngsim.Model.from_antimony_string(
        "model m\nX = 0; A = 0; k = 0.5; P = 24; c = 12; w = 0.75; dose := 2*k*A;"
        f" J1: -> X; dose*{law};\nend"
    )
    sim = bngsim.Simulator(model, switches="held")
    steps = [{}, {"A": 1}, {"c": 3}, {"w": 0.05}, {"P": 100}, {"P": 7, "c": 2}, {"k": 0}]
    steps += [{"k": 1, "w": 0.5}, {"A": 0}, {"A": 1}]
    for step in steps:
        model.reset()
        for name, value in step.items():
            model.set_param(name, value)
        A, k, P, w = (model.get_param(name) for name in ("A", "k", "P", "w"))
        out = sim.run(t_span=(0.0, 8400.0), n_points=3, rtol=1e-10, atol=1e-12)
        assert _last(out) == pytest.approx(2 * k * A * w * BELL * 8400 / P, rel=1e-5), step


def test_each_row_of_a_batch_has_its_own_stops() -> None:
    law = TRAINS["bell curve by floor"][0]
    model = bngsim.Model.from_antimony_string(
        f"model m\nX = 0; A = 1; P = 24; c = 12; w = 0.75; J1: -> X; A*{law};\nend"
    )
    rows = [
        (1.0, 24.0, 12.0, 0.75),
        (2.0, 168.0, 84.0, 1.5),
        (0.0, 24.0, 12.0, 0.75),
        (1.0, 7.0, 2.0, 0.01),
    ]
    out = bngsim.Simulator(model, switches="held").run_batch(
        t_span=(0.0, 1680.0), n_points=3, params=[dict(zip("APcw", r, strict=True)) for r in rows],
        num_processors=2, rtol=1e-10, atol=1e-12,
    )  # fmt: skip
    want = [A * (1680.0 / P) * w * BELL for A, P, _, w in rows]
    np.testing.assert_allclose([_last(r) for r in out], want, rtol=1e-5, atol=1e-12)


def test_more_pulses_than_a_run_may_stop_at_are_refused_by_name() -> None:
    text = "X = 0; J1: -> X; exp(500*(cos(2*pi*time/0.001) - 1));"
    with pytest.raises(
        bngsim.NotSupportedError, match="cannot stop at every smooth pulse of"
    ) as e:
        _run(text, 1e6)
    assert e.value.code == "held.not_supported"
    assert _last(_run(text, 0.02)) == pytest.approx(
        0.02 * math.exp(-500.0) * float(np.i0(500.0)), rel=1e-5
    )
