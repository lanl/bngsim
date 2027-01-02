"""Where a smooth function of the time stands still and then moves (:mod:`bngsim._smooth_terms`).

A term is read by the bounds of its value and of its slope over whole stretches of time
(``src/smooth_term.cpp``). So each function's bounds are checked here against its values and its
secants, and its values against the engine's own evaluator. ``test_held_smooth_pulses.py`` has
the runs.
"""

from __future__ import annotations

import math
import time

import bngsim
import numpy as np
import pytest
from bngsim import _smooth_terms as terms
from bngsim._crossing_schedule import crossing_schedule
from bngsim._expr_tree import BUILTIN_FUNCTIONS, parse

#: Written as others before a term is read, or read by none: a rate law that has one of the
#: second line gets no stops from this module.
_WRITTEN_AS_OTHERS = {
    "pow",
    "ln",
    "sum",
    "mul",
    "avg",
    "deg2rad",
    "rad2deg",
    "deg2grad",
    "grad2deg",
}
_WITHOUT_BOUNDS = {"sinc", "tgamma", "atan2", "iclamp", "mratio"}

#: Each function and operator in the time ``t``, from ``c`` and ``d``.
_TEXTS = {
    **{
        name: f"{name}(c*(t - d))"
        for name in (
            "abs", "asinh", "atan", "ceil", "cos", "cosh", "cot", "csc", "erf", "erfc", "exp",
            "expm1", "floor", "frac", "ncdf", "rint", "round", "sec", "sgn", "sign", "sin", "sinh",
            "tan", "tanh", "trunc",
        )
    },
    **{name: f"{name}(sin(c*t)*0.999)" for name in ("acos", "asin", "atanh")},
    **{
        name: f"{name}(1.01 + (c*(t - d))^2)"
        for name in ("acosh", "log", "log10", "log1p", "log2", "sqrt")
    },
    "logn": "logn(1.01 + (c*(t - d))^2, 3)",
    "root": "root(1.01 + (c*(t - d))^2, 3)",
    "roundn": "roundn(c*(t - d), 1)",
    "roundn to digits that move": "roundn(c*t, 3*sin(t))",
    "hypot": "hypot(c*t, d*t - 1)",
    "mod": "mod(c*t, d)",
    "max": "max(c*t, d, 3 - t)",
    "min": "min(c*t, d, 3 - t)",
    "clamp": "clamp(-1, c*(t - d), 2)",
    "inrange": "inrange(-1, c*(t - d), 2)*t",
    "equal": "equal(floor(t), 2)*t",
    "not_equal": "not_equal(floor(t), 2)*t",
    "mand": "mand(t > d, t < c)*t",
    "mor": "mor(t > d, t < c)*t",
    "not": "not(t > d)*t",
    "+": "sin(c*t) + t^2",
    "-": "sin(c*t) - t^2",
    "*": "sin(c*t)*(t - d)",
    "/": "sin(c*t)/(1 + (t - d)^2)",
    "/ by what passes 0": "1/(t - d)",
    "%": "(c*(t - d)) % 2.5",
    "% by what moves": "(c*t) % (2.5 + sin(t))",
    "^2": "(t - d)^2",
    "^3": "(t - d)^3",
    "^-2": "(t - d)^(-2)",
    "^2.5": "abs(t - d)^2.5",
    "^t": "(1 + abs(c))^(t - d)",
    "both of ^": "(1.5 + sin(c*t))^cos(t)",
    "if": "if(t > d, sin(c*t), t)",
    "if and": "if((t > d) && (t < c) || (t == 1), sin(c*t), t)",
    "if not": "if((t >= d) != (t <= c), sin(c*t), t)",
}  # fmt: skip


def _term(text: str, **values: float) -> terms._Values:
    return terms._Values(terms.operations(parse(text), "t"), values)


def test_every_function_a_rate_law_can_call_is_read_or_listed() -> None:
    assert set(BUILTIN_FUNCTIONS) - terms.FUNCTIONS == _WRITTEN_AS_OTHERS | _WITHOUT_BOUNDS
    assert set(BUILTIN_FUNCTIONS) & terms.FUNCTIONS <= set(_TEXTS)


@pytest.mark.parametrize("name", list(_TEXTS))
def test_the_bounds_hold_the_values_and_the_line_holds_within_its_error(name) -> None:
    """Over random stretches from 1e-3 to 10 long: the change between any two times is within the
    bounds' distance, and the value within ``off`` of the line between the ends."""
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(12):
        read = _term(_TEXTS[name], c=rng.uniform(-3, 3), d=rng.uniform(-3, 3)).read
        at = np.vectorize(read.at)
        lo = rng.uniform(-6, 6, 60)
        width = 10.0 ** rng.uniform(-3, 1, 60)
        off = np.vectorize(read.off)(lo, lo + width)
        assert np.all(off >= 0.0)
        a, b = at(lo), at(lo + width)
        for part in np.linspace(0.0, 1.0, 41):
            v = at(lo + part * width)
            line = a + part * (b - a)
            slack = 1e-9 * (1.0 + np.abs(a) + np.abs(b) + np.abs(v))
            wrong = np.isfinite(off) & (np.abs(v - line) > off + slack)
            assert not wrong.any(), (lo[wrong][0], width[wrong][0], part)
        checked += int(np.isfinite(off).sum())
    assert checked


@pytest.mark.parametrize(
    "name", [n for n in _TEXTS if n not in ("^t", "both of ^", "if", "if and", "if not")]
)
def test_the_values_are_the_engines(name) -> None:
    """A term's values against the rate the engine evaluates, at times off its steps."""
    values = {"c": 1.3, "d": 0.7}
    model = bngsim.Model.from_antimony_string("species X = 0; c = 1.3; d = 0.7; X' = c*d;")
    at = np.linspace(0.013, 9.017, 40)
    text = _TEXTS[name].replace("t^", "time()^")
    text = "".join(
        "time()"
        if ch == "t" and not (text[i - 1 : i].isalnum() or text[i + 1 : i + 2].isalnum())
        else ch
        for i, ch in enumerate(text)
    )
    engine = np.asarray(model._core.evaluate_over_times(text, at.tolist(), 0.0))
    read = _term(_TEXTS[name], **values).read
    np.testing.assert_allclose([read.at(t) for t in at], engine, rtol=1e-12, atol=1e-12)


def test_rint_of_a_half_is_the_half_above() -> None:
    """As the engine's evaluator reads it, and BNG."""
    read = _term("rint(t)").read
    halves = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    assert [read.at(t) for t in halves] == [-2, -1, 0, 1, 2, 3]


def test_a_narrow_bell_curve_is_found_in_few_stretches() -> None:
    """1e-6 of the span wide, by its slope: its values alone took a hundred times more."""
    moves, stretches, unread = _term("exp(-((t - 0.3217)/w)^2)", w=1e-6).read.read(0.0, 1.0, False)
    assert stretches < 2000 and not unread
    ((_, half_way),) = moves
    assert half_way == pytest.approx(0.3217 - 1e-6 * math.sqrt(math.log(2.0)), abs=1e-8)


@pytest.mark.parametrize(
    ("text", "whole"),
    [("t^4/(50^4 + t^4)", 1000), ("t*exp(-t)/(1 + t)", 1000), ("1/(1 + exp(-(t - 50)/5))", 1000),
     ("exp(20*(cos(t) - 1))", 20_000)],
)  # fmt: skip
def test_a_term_costs_little_to_read(text, whole) -> None:
    """A run in legs reads each term again for every leg, and a fit for every new value of a
    parameter of it. Read in 64 stretches and more each time, a model of fifteen such terms took
    80 times as long for a leg."""
    read = _term(text).read
    assert read.read(0.0, 100.0, False)[1] < whole
    for lo in np.linspace(0.0, 99.0, 34):
        assert read.read(lo, lo + 0.1, False)[1] <= 250


def test_a_constant_with_rounding_in_it_has_no_moves() -> None:
    """BIOMD0000000342's rate was constant to 11 digits, and each of its last bits was a move."""
    assert _term("5 + 1e-14*sin(1e6*t)").read.read(0.0, 100.0, False) == ([], 8, 0)


@pytest.mark.parametrize("text", ["mod(t, 0.1)", "t % 0.1"])
def test_a_multiple_is_where_fmod_has_it(text) -> None:
    """fmod(2.5, 0.1) is 0.0999..., and the next time is past the 25th multiple of 0.1, though
    2.5/0.1 is 25. The stretch from 2.5 on was read as a line with no jump in it."""
    read = _term(text).read
    for k in range(1, 60):
        lo = k / 10
        middle, line = read.at(lo + 0.03), 0.5 * (read.at(lo) + read.at(lo + 0.06))
        assert abs(middle - line) <= read.off(lo, lo + 0.06) + 1e-9, lo


def _moves(text: str, span: float = 100.0, **values: float) -> list[float]:
    return [half_way for _, half_way in _term(text, **values).read.read(0.0, span, False)[0]]


@pytest.mark.parametrize("drift", ["1", "1 + t/50", "3 - t/50", "2*exp(-t/40)", "2 + sin(t/8)"])
def test_a_pulse_has_a_stop_whatever_the_term_does_before_it(drift) -> None:
    """On a rise the move was read as the rise and the pulse together, half way up which was
    past the pulse, or as one that had not stood still."""
    found = _moves(f"1/(1 + {drift} + 2*exp(-((t - 50)/0.02)^2))")
    ways = [half_way for half_way in found if abs(half_way - 50.0) < 0.05]
    assert len(ways) == 1 and ways[0] < 50.0 and len(found) <= 2


@pytest.mark.parametrize("at", [1.0, 3.0, 9.0, 15.0, 21.0])
def test_a_daily_dose_on_a_daily_wave(at) -> None:
    """One at 3 h, while the wave rises, had no stop, and one at 9 h had."""
    wave = "5 + sin(2*_pi*t/24) + 3*exp(-((t - 24*floor(t/24) - at)/0.1)^2)"
    found = _moves(f"({wave})^2/(25 + ({wave})^2)", 240.0, at=at)
    np.testing.assert_allclose(found, at - 0.09 + 24.0 * np.arange(10), atol=0.02)


def test_each_step_of_a_smooth_staircase_has_a_stop() -> None:
    """What was given up to now of a dose each 10: it goes up and never down, and so was one move
    of ten doses."""
    text = " + ".join(f"1/(1 + exp(-(t - {5 + 10 * k})/0.01))" for k in range(10))
    np.testing.assert_allclose(_moves(f"1/(1 + {text})"), 5.0 + 10.0 * np.arange(10), atol=0.01)


def test_pulses_close_together_have_a_stop_each() -> None:
    """Slow for five times as long as each takes to half way, the solver steps over some."""
    found = _moves("((1 + cos(2*_pi*(t - 5)/10))/2)^28", 200.0)
    np.testing.assert_allclose(found, 4.5 + 10.0 * np.arange(20), atol=0.1)


def test_a_dose_that_starts_slowly_after_a_jump_has_a_stop() -> None:
    """The rates at the jump say nothing of the rise after it."""
    found = _moves("(mod(t, 10)/1.1)^7*exp(-7*(mod(t, 10)/1.1 - 1))", 200.0)
    assert len(found) == 20
    np.testing.assert_allclose(found, found[0] + 10.0 * np.arange(20), atol=1e-3)


@pytest.mark.parametrize("text", ["(t/50)^0.1", "(1 - t/50)^0.1", "(t/50)^0.5", "(1 - t/50)^0.5"])
def test_a_window_that_a_power_opens_or_closes_has_no_stop_beside_its_own(text) -> None:
    """The steepest part of each is at its end, however short a part: a stop went there, 1e-12
    from the window's, where no sensitivity column can start again."""
    assert _moves(f"if(t < 50, {text}, 0)") == []


def test_a_long_wave_that_does_not_repeat_is_not_refused() -> None:
    """20,000 days of light that slowly grows, more than can be read closely: what is left of it
    has no room for a pulse."""
    read = _term("sqrt(2 + sin(2*_pi*t) + t/20000)").read
    moves, stretches, unread = read.read(0.0, 20_000.0, False)
    assert not moves and not unread and stretches > 2_000_000


@pytest.mark.parametrize(
    "text",
    ["sin(t)", "sin(t)^2", "cos(t)^3", "1/(2 + sin(t))", "sqrt(2 + sin(t) + t/50)",
     "exp(sin(t))", "t^2/(100 + t^2)", "exp(-t/5)*sin(t)"],
)  # fmt: skip
def test_a_wave_the_solver_follows_has_no_stops(text) -> None:
    assert _moves(text) == []


def test_the_moves_of_a_period_are_those_of_the_next_one() -> None:
    """Read alone, the period from 0 starts half way up a pulse that began in the one before."""
    read = _term("exp(-((mod(t + 12, 24) - 12)/0.75)^2)").read
    ((_, half_way),) = read.read(0.0, 24.0, True)[0]
    assert half_way == pytest.approx(48.0 - 0.75 * math.sqrt(math.log(2.0)), abs=1e-2)


def test_what_cannot_be_read_is_refused_by_name() -> None:
    for ops, message in (
        ([("sinc", 0.0, [0])], "sinc"),
        ([("t", 0.0, []), ("exp", 0.0, [1])], "not before it"),
        ([], "no operations"),
    ):
        with pytest.raises(ValueError, match=message):
            terms._SmoothTerm(ops)


@pytest.mark.parametrize(
    ("text", "values", "period"),
    [
        ("exp(-((mod(t, 24) - 12)/0.75)^2)", {}, 24.0),
        ("exp(-((t - P*floor(t/P) - 3)/0.1)^2)", {"P": 7.3}, 7.3),
        ("exp(20*(cos(2*_pi*t/24) - 1))", {}, 24.0),
        ("sin(t)^8*cos(3*t)", {}, 2 * math.pi),
        ("exp(-((mod(t, 24) - 12)/0.75)^2)*sin(2*_pi*t/36)^2", {}, 72.0),
        ("exp(-0.1*t)*exp(-((mod(t, 24) - 12)/0.75)^2)", {}, None),
        ("sin(t) + sin(sqrt(2)*t)", {}, None),
        ("t*sin(t)", {}, None),
    ],
)
def test_the_period_of_a_term(text, values, period) -> None:
    found = terms._repeats(_term(text, **values))
    assert (found is None) if period is None else found[0] == pytest.approx(period, rel=1e-12)


#: Constants a dose is taken by in one rate law after another.
_SCALES = [(k, 0.37 * 1.9**k, 1e-6 * (k + 1)) for k in range(12)]


def _schedule(law: str, extra: str = ""):
    model = bngsim.Model.from_antimony_string(f"model m\n X = 0; {extra} J1: -> X; {law};\nend")
    return model, crossing_schedule(model)


@pytest.mark.parametrize(
    "law",
    ["2 + 3*time", "1 + sin(time)", "exp(-0.1*time)", "3*exp(0.1*time)", "time^2/(1 + X)", "k*X",
     "(1 + cos(2*pi*time/24))/2", "time*exp(-time)*X"],
)  # fmt: skip
def test_a_law_that_never_stands_still_has_no_terms(law) -> None:
    _, schedule = _schedule(law, "k = 1;")
    assert not schedule.has_pulse_stops


def test_a_bell_curve_of_the_time_itself_keeps_its_formula() -> None:
    model, schedule = _schedule("3*exp(-((time - 5)/0.1)^2)")
    assert len(schedule.pulses) == 1 and not schedule.terms
    assert schedule.evaluate(model, 0.0, 10.0).pulses == (5.0,)


@pytest.mark.parametrize("base", ["2", "10", "k", "exp(1)", "2.5^k"])
def test_a_bell_curve_of_another_base_is_a_term(base) -> None:
    """The formula knows e alone. The rate was left to it, so ``2^(-((t - 5)/0.1)^2)`` had no
    stop at all."""
    model, schedule = _schedule(f"{base}^(-((time - 5)/0.1)^2)", "k = 3;")
    (stop,) = schedule.evaluate(model, 0.0, 10.0).pulses
    assert 4.8 < stop < 5.0


def test_each_run_of_a_repeating_term_has_the_same_stops() -> None:
    """Where the stops are does not hang on where the run starts or ends."""
    model, schedule = _schedule("exp(-((time - 24*floor(time/24) - 12)/0.75)^2)")
    whole = np.array(schedule.evaluate(model, 0.0, 240.0).pulses)
    assert len(whole) == 10
    np.testing.assert_allclose(
        whole, 12.0 - 0.75 * math.sqrt(math.log(2.0)) + 24.0 * np.arange(10), atol=1e-2
    )
    late = np.array(schedule.evaluate(model, 100.0, 200.0).pulses)
    assert set(late) <= set(whole) and len(late) == 4


def test_a_term_its_factor_switches_off_has_no_stops() -> None:
    model, schedule = _schedule("A*exp(-((time - 24*floor(time/24) - 12)/0.75)^2)", "A = 0;")
    assert not schedule.evaluate(model, 0.0, 240.0).pulses
    model.set_param("A", 2.0)
    assert len(schedule.evaluate(model, 0.0, 240.0).pulses) == 10


def test_more_pulses_than_a_run_may_stop_at_are_over_the_budget() -> None:
    model, schedule = _schedule("exp(500*(cos(2*pi*time/0.001) - 1))")
    found = schedule.evaluate(model, 0.0, 1e6)
    assert not found.pulses
    (over,) = found.over_budget
    assert over.switch_id is None and over.owner == schedule.terms[0].owner
    assert over.estimated_count == pytest.approx(1e9, rel=0.01)


def test_two_rate_laws_that_read_one_dose_have_one_stop_at_it() -> None:
    dose = "exp(-((time - 24*floor(time/24) - 12)/0.75)^2)"
    text = "\n".join(f"J{k}: -> X; {c}*{dose}/(1 + {d}*{dose});" for k, c, d in _SCALES)
    model = bngsim.Model.from_antimony_string(f"model m\n X = 0;\n{text}\nend")
    schedule = crossing_schedule(model)
    assert len(schedule.terms) == len(_SCALES)
    assert len(schedule.evaluate(model, 0.0, 240.0).pulses) == 10


def test_a_term_too_long_to_read_is_over_the_budget() -> None:
    """The pulses of 20,000 days, each a little wider than the last, so that no period reads them
    all. They were read as far as the most stretches a reading takes, and the rest were lost with
    no error."""
    law = "exp(-((time - 24*floor(time/24) - 12)/(0.01 + 1e-9*time))^2)"
    model, schedule = _schedule(law)
    found = schedule.evaluate(model, 0.0, 24.0 * 20_000)
    assert not found.pulses
    (over,) = found.over_budget
    assert over.switch_id is None and over.estimated_count > 1_000_000
    assert len(schedule.evaluate(model, 0.0, 24.0 * 1000).pulses) == 1000
    with pytest.raises(bngsim.NotSupportedError, match="it has too many for one run") as refused:
        bngsim.Simulator(model, switches="held").run(t_span=(0.0, 24.0 * 20_000), n_points=2)
    assert refused.value.code == "held.not_supported"


def test_a_chain_of_functions_that_share_their_parts_is_read_part_by_part(tmp_path) -> None:
    """Each function reads the one before it twice, so the last has 2^40 places written out. The
    schedule was built from the text written out, and had no end in sight."""
    chain = [f"    {k + 2} f{k + 1}() f{k}()*(1 + 0.1*f{k}())" for k in range(40)]
    path = tmp_path / "chain.net"
    path.write_text(
        "\n".join(
            ["begin parameters", "    1 one 1", "end parameters"]
            + ["begin functions", "    1 f0() 1/(1 + exp(-(time() - 5)/0.1))", *chain]
            + ["end functions", "begin species", "    1 X() 0", "end species"]
            + ["begin reactions", "    1 0 1 f40", "end reactions", ""]
        )
    )
    model = bngsim.Model.from_net(str(path))
    began = time.process_time()
    schedule = crossing_schedule(model)
    assert time.process_time() - began < 5.0
    assert len(schedule.evaluate(model, 0.0, 10.0).pulses) == 1
