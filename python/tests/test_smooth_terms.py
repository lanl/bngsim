"""Where a smooth function of the time stands still and then moves (:mod:`bngsim._smooth_terms`).

The module reads a term by the bounds of its value and of its slope over whole stretches of
time. So each function's bounds are checked here against its values and its secants, and its
values against the engine's own evaluator. ``test_held_smooth_pulses.py`` has the runs.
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
    assert set(BUILTIN_FUNCTIONS) - set(terms._BOUNDS) == _WRITTEN_AS_OTHERS | _WITHOUT_BOUNDS
    assert set(terms._SLOPES) <= set(terms._BOUNDS)
    assert set(BUILTIN_FUNCTIONS) & set(terms._BOUNDS) <= set(_TEXTS)


@pytest.mark.parametrize("name", list(_TEXTS))
def test_the_bounds_hold_the_values_and_the_line_holds_within_its_error(name) -> None:
    """Over random stretches from 1e-3 to 10 long: the change between any two times is within the
    bounds' distance, and the value within ``off`` of the line between the ends."""
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(12):
        term = _term(_TEXTS[name], c=rng.uniform(-3, 3), d=rng.uniform(-3, 3))
        lo = rng.uniform(-6, 6, 60)
        width = 10.0 ** rng.uniform(-3, 1, 60)
        off = term.off(lo, lo + width)
        assert np.all(off >= 0.0)
        a, b = term.at(lo), term.at(lo + width)
        for part in np.linspace(0.0, 1.0, 41):
            v = term.at(lo + part * width)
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
    np.testing.assert_allclose(
        _term(_TEXTS[name], **values).at(at), engine, rtol=1e-12, atol=1e-12
    )


def test_the_slope_makes_a_smooth_term_cheap_to_read() -> None:
    """A bell curve 1e-6 of the span wide is found in a few thousand stretches."""
    term = _term("exp(-((t - 0.3217)/w)^2)", w=1e-6)
    t, v, jumps = terms._sketch(term, 0.0, 1.0)
    assert len(t) < 3000 and not jumps.any()
    (up,) = terms._moves(t, v, jumps)
    assert up.half_way == pytest.approx(0.3217 - 1e-6 * math.sqrt(math.log(2.0)), abs=1e-8)


def test_a_constant_with_rounding_in_it_has_no_moves() -> None:
    """BIOMD0000000342's rate was constant to 11 digits, and each of its last bits was a move."""
    term = _term("5 + 1e-14*sin(1e6*t)")
    assert not terms._moves(*terms._sketch(term, 0.0, 100.0))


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


def test_each_run_of_a_repeating_term_has_the_same_stops() -> None:
    """Where the stops are does not hang on where the run starts or ends."""
    model, schedule = _schedule("exp(-((time - 24*floor(time/24) - 12)/0.75)^2)")
    whole = np.array(schedule.evaluate(model, 0.0, 240.0).pulses)
    assert len(whole) == 10
    np.testing.assert_allclose(
        whole, 12.0 - 0.75 * math.sqrt(math.log(2.0)) + 24.0 * np.arange(10), atol=1e-3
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
