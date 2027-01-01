"""An event on a value that steps in time, under the held engine (issue #2428).

``w := piecewise(1, time > T, 0)`` is a flag, and ``w == 1`` turns true where it steps. The
held engine works out ahead of a run when a trigger changes. It followed ``w > 0.5`` into the
flag's own switch, and took ``w == 1``, ``w != 0`` and ``w`` by itself for triggers that never
change: an event on one fired at the start of the run, with no error. It also missed the step
from one window to the next where the first ends as the second opens (``time <= T``, then
``time > T``), for ``>`` and ``<`` as well: it read the values at that time itself, where the
second window is still shut. A rate that reads the same comparison was right, and is tested
beside the event.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest
from bngsim import _crossing_schedule

_MODEL = """
species X = 1, c = 0; k = 0.5; T = {T}; T2 = {T}; b = 2.4;
J: X => ; k*X;
Jc: => c; 0.3;
w := {value};
"""
_EVENT = "E: at ({comparison}), t0=true: X = X + 1;\n"
_RATE = "J2: => X; piecewise(0.7, {comparison}, 0.1);\n"

_VALUES = {
    "flag": "piecewise(1, time > T, 0)",
    "window": "piecewise(1, time >= T && time < b, 0)",
    "levels": "piecewise(0, time < T, 1, time < b, 2)",
    "windows that meet": "piecewise(1, time <= T, 2, time > T && time <= b, 0)",
    "windows of a clock": "piecewise(1, c <= 0.3*T, 2, c > 0.3*T && c <= 0.3*b, 0)",
    "the larger of two that meet": (
        "max(piecewise(1, time <= T, 0), piecewise(2, time > T && time <= b, 0))"
    ),
    "a flag of a flag": "piecewise(1, piecewise(3, time > T, 0) == 3, 0)",
}
_COMPARISONS = ("w == 1", "w != 0", "w == 2", "w != 1", "w > 0.5", "w > 1.5", "!(w == 1)")


def _run(text, switches="held", columns=None, rows=(0.0, 4.0), **values):
    model = bngsim.Model.from_antimony_string(text)
    for name, value in values.items():
        model.set_param(name, value)
    kwargs = {"sensitivity_params": columns} if columns else {}
    return bngsim.Simulator(model, method="ode", switches=switches, **kwargs).run(
        sample_times=list(rows), rtol=1e-11, atol=1e-13
    )


def _x(run):
    return np.asarray(run.species)[:, list(run.species_names).index("X")]


def _text(value, comparison, use, T):
    return (_MODEL + use).format(value=_VALUES[value], comparison=comparison, T=T)


@pytest.mark.parametrize("use", [_EVENT, _RATE], ids=["event", "rate"])
@pytest.mark.parametrize("comparison", _COMPARISONS)
@pytest.mark.parametrize("value", sorted(_VALUES))
def test_it_changes_where_the_value_steps(value, comparison, use):
    """The previous engine reads the comparison as it goes. An early step and a late one:
    what was read past a missed step depended on which half of the run it was in."""
    for T in (0.3, 1.3):
        text = _text(value, comparison, use, T)
        # Which side of a clock's step a row on it reads is that clock's rounding.
        on_it = () if value == "windows of a clock" else (T,)
        for rows in ((0.0, 4.0), (0.0, *on_it, 2.0, 4.0)):
            want = _x(_run(text, "live", rows=rows))
            np.testing.assert_allclose(_x(_run(text, rows=rows)), want, rtol=1e-8)


@pytest.mark.parametrize("use", [_EVENT, _RATE], ids=["event", "rate"])
@pytest.mark.parametrize("comparison", ["w == 1 && v == 0", "w == 1", "w != 0 && time > 2.4"])
@pytest.mark.parametrize(
    "step",
    [
        "floor(time) >= 3",
        "floor(time) > 2",
        "floor(time) == 3",
        "floor(time) != 1",
        "floor(time/1.5) >= 2",
        "ceil(time) >= 4",
        "floor(c/0.3) >= 3",
    ],
)
def test_a_flag_on_a_count_of_periods(step, comparison, use):
    """`floor(time) >= 3` turns true at 3 and `floor(time) > 3` at 4. Read as the second, the
    first gave its flag no step at 3, and `at (w == 1 && v == 0)` fired where `v` steps."""
    text = _MODEL.format(value=f"piecewise(1, {step}, 0)", T=1.3)
    text += "v := piecewise(1, time <= 2.4, 0);\n"
    text += use.format(comparison=comparison)
    # No row on a step of `c`, where each engine's rounding says which side it reads.
    rows = (0.0, 0.7, 1.7, 2.7, 3.7, 4.2)
    np.testing.assert_allclose(
        _x(_run(text, rows=rows)), _x(_run(text, "live", rows=rows)), rtol=1e-8
    )


@pytest.mark.parametrize("use", [_EVENT, _RATE], ids=["event", "rate"])
@pytest.mark.parametrize(
    "value, comparison",
    [
        ("min(floor(time), 2.5)", "w == 2.5"),
        ("min(floor(time), 2.5)", "w < 2.5"),
        ("min(ceil(time - 0.65), 1.03)", "w == 1.03"),
        ("min(ceil(time - 0.65), 4.68 - time)", "w != 4.68 - time"),
        ("max(floor(time), 2.5)", "w != 2.5"),
        ("abs(floor(time) - 2.5)", "w == 0.5"),
        ("max(piecewise(3, time <= 2, 0), 1)", "w == 1"),
    ],
)
def test_a_count_that_steps_over_its_cap(value, comparison, use):
    """`min(floor(time), 2.5)` changes from the count to the cap at 3, where the count steps
    from 2 to 3: the two are equal at no time, so no root of their difference marks it."""
    text = _MODEL.format(value=value, T=1.3) + use.format(comparison=comparison)
    rows = (0.0, 0.5, 1.5, 2.5, 3.4, 5.2)
    np.testing.assert_allclose(
        _x(_run(text, rows=rows)), _x(_run(text, "live", rows=rows)), rtol=1e-8
    )


@pytest.mark.parametrize("trigger", ["w > 0.5", "w == 1", "sin(a*s) >= h"])
@pytest.mark.parametrize(
    "a, h", [(1.261, 0.5247), (1.54, 0.648), (1.757, 0.7439), (1.695, 0.7165)]
)
def test_an_event_on_a_wave_of_a_clock(a, h, trigger):
    """After a fire the run works its plan out again from the clock, which can stand a
    rounding or two before the crossing just taken. That narrow stretch reads on either side
    of the crossing, and the run was refused for a crossing the plan had missed. With the last
    pair of values the event fired over and over at one instant."""
    text = f"""
    species X = 1, C = 0, s = 0.25; a = {a}; h = {h};
    J: X => ; 0.3*X; J2: => X; w; Js: => s; 1;
    w := piecewise(1, sin(a*s) >= h, 0);
    E: at ({trigger}): C = C + 1, X = X + 1;
    """
    rows = (0.0, 7.0, 20.0)
    held, live = (_run(text, how, rows=rows) for how in ("held", "live"))
    np.testing.assert_allclose(_x(held), _x(live), rtol=1e-8)


@pytest.mark.parametrize(
    "trigger, count",
    [
        ("w", 1),
        ("!w", 0),
        ("0.3*w", 0),
        ("-w", 0),
        ("-0.8*w", 0),
        ("1 - w", 0),
        ("floor(time)", 1),
        ("X*w", 1),
        ("w2", 0),
        ("-w2", 1),
        ("0 - w2", 1),
        ("1 + w2", 0),
    ],
)
def test_a_value_by_itself_holds_past_a_half(trigger, count):
    """`at (w)`: a trigger is true above 0.5, so a flag of -1 is not. An `if` takes any
    value but 0 for true, and the held engine read the trigger through one."""
    text = _text("flag", trigger, _EVENT, 1.3) + "w2 := -piecewise(1, time > T, 0);\n"
    text += f"fired = 0; F: at ({trigger}), t0=true: fired = fired + 1;\n"
    text = text.replace("species X = 1,", "species fired, X = 1,").replace("J: X => ; k*X;", "")
    runs = [_run(text, how, rows=(0.0, 1.0, 1.3, 2.0, 4.0)) for how in ("held", "live")]
    np.testing.assert_allclose(*(np.asarray(r.species) for r in runs), rtol=1e-8)
    fired = np.asarray(runs[0].species)[:, list(runs[0].species_names).index("fired")]
    assert fired[-1] == count


@pytest.mark.parametrize("use", [_EVENT, _RATE], ids=["event", "rate"])
@pytest.mark.parametrize("comparison", ["w == 1", "w != 1", "w > 1.5"])
@pytest.mark.parametrize("value", sorted(_VALUES))
def test_its_time_moves_with_the_step(value, comparison, use):
    """Each column against a difference of plain runs. No column is refused: where one
    window ends as the next opens, both move with T."""
    text = _text(value, comparison, use, 1.3)
    columns = {"k": 0.5, "T": 1.3, "b": 2.4}
    got = np.asarray(_run(text, columns=list(columns)).sensitivities)[-1, 0]
    h = 1e-4  # a plain run's X is good to some 1e-10: 1e-6 of the difference
    want = [
        (_x(_run(text, **{p: v + h}))[-1] - _x(_run(text, **{p: v - h}))[-1]) / (2 * h)
        for p, v in columns.items()
    ]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_a_trigger_whose_crossing_is_missed_is_refused(monkeypatch):
    """Whatever crossing the schedule may still miss, no event fires at the wrong time for
    it: a trigger that reads both ways between two of its crossings is refused."""
    evaluate = _crossing_schedule._eval_switch

    def without_crossings(ev, sw, *args, **kwargs):
        crossings, over_budget = evaluate(ev, sw, *args, **kwargs)
        return ([] if sw.where == "event trigger" else crossings), over_budget

    monkeypatch.setattr(_crossing_schedule, "_eval_switch", without_crossings)
    text = _text("flag", "w == 1", _EVENT, 2.0)
    with pytest.raises(bngsim.NotSupportedError, match="every crossing of event 'E''s trigger"):
        _run(text)


@pytest.mark.parametrize("use", [_EVENT, _RATE], ids=["event", "rate"])
def test_two_parameters_that_meet_are_refused(use):
    """One window ends at T and the next opens at T2, of the same value. Moving either
    alone opens a gap or an overlap: the columns of both have no value, and k's has."""
    text = _text("windows that meet", "w == 2", use, 1.3).replace("time > T ", "time > T2 ")
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="columns of T and T2"):
        _run(text, columns=["k", "T", "T2"])
    assert np.isfinite(np.asarray(_run(text, columns=["k"]).sensitivities)).all()


_SAW = """
species X = 0.4, C = 0, c = 0; a = 1.1; k = 0.9; b = 2.3;
J: => X; k;
Jc: => c; 1;
w := piecewise(1, X > a, 0);
h := piecewise(1, X < 5, 0);
E: at ({trigger}), t0=true: X = 0.5*X, C = C + 1;
"""


@pytest.mark.parametrize("a", [1.12, 1.1 + 2e-5 / 3, 1.1 - 4e-5 / 3, 0.93])
@pytest.mark.parametrize("trigger", ["w > 0.5", "w", "w == 1", "w*h", "w + h > 1.5"])
def test_an_event_that_resets_the_clock_its_flag_reads(trigger, a):
    """The event halves X, so its flag on `X > a` turns false, and true again later. The
    trigger was kept true past the reset, and the next firing was lost at some values of a."""
    rows = (0.0, 1.0, 2.0, 4.0, 6.0)
    got = _run(_SAW.format(trigger=trigger), rows=rows, a=a)
    # From a/2, X takes (a/2)/k to come back to a.
    first, period = (a - 0.4) / 0.9, 0.5 * a / 0.9
    want = [0 if t < first else 1 + int((t - first) // period) for t in rows]
    count = np.asarray(got.species)[:, list(got.species_names).index("C")]
    assert count.tolist() == want
    columns = np.asarray(_run(_SAW.format(trigger=trigger), columns=["a", "k"], a=a).sensitivities)
    # X(t) = k*t + 0.4 - (its value lost at each firing, a/2).
    fires = 1 + int((4.0 - first) // period)
    np.testing.assert_allclose(columns[-1, 0], [-0.5 * fires, 4.0], rtol=1e-6)


@pytest.mark.parametrize("other", ["time > 4", "c > 4"])
@pytest.mark.parametrize(
    "value, trigger, count",
    [
        ("min(time, 3)", "x == 3", 1),
        ("min(c, 3)", "x == 3", 1),
        ("min(max(0, time - 2), 1)", "x == 1", 1),
        ("max(0, 3 - time)", "x == 0", 1),
        ("min(time, 3)", "x != 3", 0),
        # Past 5 this value is above 0. A step takes it from 1 to 0 at 6, on its way up from there.
        ("time - 3 - ceil(time/2 - 1)", "x <= 0", 0),
    ],
)
def test_it_fires_once_for_a_value_that_stays_at_its_threshold(value, trigger, count, other):
    """`min(time, 3) == 3` holds from 3 on. The engine took it for one that holds at 3 alone,
    and fired it again at each later event."""
    text = f"""
species C = 0, c = 0, n = 0;
Jc: => c; 1;
x := {value};
E: at ({trigger}): C = C + 1;
R: at ({other}), t0=true: n = n + 1;
R2: at (time > 5): n = n + 1;
"""
    run = _run(text, rows=(0.0, 3.5, 4.5, 7.0))
    at = list(run.species_names).index
    assert np.asarray(run.species)[1:, at("C")].tolist() == [count] * 3
    assert np.asarray(run.species)[-1, at("n")] == 2
