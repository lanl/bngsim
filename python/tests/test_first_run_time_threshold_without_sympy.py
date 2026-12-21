"""A time threshold of plain arithmetic is evaluated without SymPy (issue #2228).

The first ``run()`` of a model with an event or switch at a time threshold
imported SymPy, 0.4 to 0.8 s, to work out ``(20.0) - (tau)``, and again to
learn that ``time() - tau`` holds no ``floor``. A number, a parameter, and
one ``+``, ``-`` or ``*`` of two of them are now worked out in exact
fractions by SymPy's own rule, so the value is the double SymPy gives, bit
for bit; anything else still goes to SymPy.
"""

from __future__ import annotations

import math
import random
import struct
import subprocess
import sys
import textwrap
from fractions import Fraction

import bngsim._codegen as CG
import pytest

pytest.importorskip("sympy")

NAMES = ["a", "b", "tau", "k1", "pi", "E", "lambda", "x_y", "I", "S"]


def _by_sympy(expr, primaries, derived, idx, vals, monkeypatch_ctx):
    with monkeypatch_ctx() as m:
        m.setattr(CG, "_plain_arithmetic_value", lambda *a, **k: None)
        return CG._derived_expr_value_numeric(expr, primaries, derived, idx, vals)


def _bits(value: float) -> bytes:
    return struct.pack("d", value)


def _same_as_sympy(expr, values, monkeypatch, *, derived=()):
    primaries = set(values) - set(derived)
    idx = {name: i for i, name in enumerate(values)}
    vals = list(values.values())
    plain = CG._plain_arithmetic_value(expr, primaries, set(derived), idx, vals)
    slow = _by_sympy(expr, primaries, set(derived), idx, vals, monkeypatch.context)
    return plain, slow


TAKEN = [
    # (expression, values): the shapes a threshold's residual is asked in.
    ("((20.0))-(tau)", {"tau": 20.0}),
    ("((128.0))-(tau)", {"tau": 20.0}),
    ("((0.0))-(300)", {}),
    ("((599.9999999999999))-(600.0)", {}),  # one double below: 17 digits
    ("((13.999999999999998))-(14)", {}),
    ("((0.09999999999999999))-(0.1)", {}),
    ("((1e-06))-(1e-06)", {}),
    ("((16.0))-(1e-06)", {}),
    ("(2e+175)*(S)", {"S": -75169516.7115501}),  # SymPy reads 2e+175 at 588 bits
    ("((-a))-(tau)", {"a": 0.1, "tau": 0.3}),
    ("(a)+(b)", {"a": 0.1, "b": 0.2}),
    ("(3600.0)*(shift1)", {"shift1": 7.3}),
    ("tau", {"tau": 2.5}),
    ("-tau", {"tau": 2.5}),
    ("12", {}),
    ("0.1", {}),
    ("(a)-(a)", {"a": 0.1}),  # SymPy's zero has no sign
    ("(-a)*(0)", {"a": 0.1}),
    ("(a)*(b)", {"a": 1e-200, "b": 1e200}),
]


@pytest.mark.parametrize(("expr", "values"), TAKEN, ids=[t[0] for t in TAKEN])
def test_what_is_taken_is_sympys_double(expr, values, monkeypatch):
    plain, slow = _same_as_sympy(expr, values, monkeypatch)
    assert plain is not None
    assert isinstance(slow, float)
    assert _bits(plain) == _bits(slow)


def test_a_longer_literal_is_not_the_double_of_its_text(monkeypatch):
    # Why the fractions: 599.9999999999999 is read at more bits than a double
    # has, and the residual is not the machine's 599.9999999999999 - 600.0.
    plain, slow = _same_as_sympy("((599.9999999999999))-(600.0)", {}, monkeypatch)
    assert plain == slow
    assert plain != 599.9999999999999 - 600.0
    assert plain == pytest.approx(599.9999999999999 - 600.0, rel=0.05)


LEFT_TO_SYMPY = [
    ("(a)-((b+tau))", "a second operation"),
    ("a+b+tau", "three terms"),
    ("(a)/(b)", "a division"),
    ("(a)^(2)", "a power"),
    ("(a)-(floor(b))", "a call"),
    ("(time())-(tau)", "the time"),
    ("(a)-(nobody)", "a name with no value"),
    ("(a)-(mratio)", "a name the preparation reserves"),
    ("(1234567890123456)-(a)", "a whole number of 16 digits"),
    ("(603196793231756)*(5899)", "a whole-number result past 2**52"),
    ("(a)*(tiny)", "a result below the normal range"),
    ("(huge)*(huge)", "a result past the largest double"),
    ("(a)-(bad)", "a value that is not a number"),
    ("(whole)*(3)", "a value that is a Python int"),
    ("(1e4300)-(a)", "a literal longer than Python prints"),
    ("(long)-(_BNG_KW_long)", "two names on one alias"),
]


@pytest.mark.parametrize(("expr", "why"), LEFT_TO_SYMPY, ids=[t[1] for t in LEFT_TO_SYMPY])
def test_what_is_left_to_sympy(expr, why):
    values = {
        "a": 0.1,
        "b": 0.2,
        "tau": 0.3,
        "mratio": 2.0,
        "tiny": 1e-320,
        "huge": 1e300,
        "bad": float("nan"),
        "whole": 2**53 + 1,
        "long": 27.0,
        "_BNG_KW_long": 7.0,
    }
    idx = {name: i for i, name in enumerate(values)}
    got = CG._plain_arithmetic_value(expr, set(values), set(), idx, list(values.values()))
    assert got is None, why


def test_two_names_on_one_alias_have_no_value_as_they_have_no_partials(monkeypatch):
    # The preparation declines the pair. Answered here, the threshold had a
    # value and no partials, and an event on it came back with columns of 0
    # where the run had been refused.
    values = {"long": 27.0, "_BNG_KW_long": 7.0}
    plain, slow = _same_as_sympy("(long)-(_BNG_KW_long)", values, monkeypatch)
    assert plain is None and slow is None
    # One of the two alone is an ordinary name.
    plain, slow = _same_as_sympy("(long)-(3.0)", {"long": 27.0}, monkeypatch)
    assert plain == slow == 24.0


def test_an_event_on_two_names_of_one_alias_is_still_refused():
    pytest.importorskip("antimony")
    import bngsim

    model = bngsim.Model.from_antimony_string(
        "S1 -> S2; k*S1; S1 = 10; S2 = 0; k = 0.05; long = 27; _BNG_KW_long = 7\n"
        "at (time > long - _BNG_KW_long): k = 0.5\n"
    )
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["long", "_BNG_KW_long"])
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        sim.run(t_span=(0, 30), n_points=3)


def test_the_two_paths_agree_on_what_sympy_still_answers(monkeypatch):
    # Left to SymPy, and answered there as before.
    values = {"a": 0.1, "b": 0.2, "tau": 0.3}
    idx = {name: i for i, name in enumerate(values)}
    got = CG._derived_expr_value_numeric("(a)-((b+tau))", set(values), set(), idx, [0.1, 0.2, 0.3])
    assert got == pytest.approx(0.1 - 0.5, rel=1e-15)
    assert CG._derived_expr_value_numeric("(a)/(b)", set(values), set(), idx, [0.1, 0.2, 0.3]) == (
        pytest.approx(0.5, rel=1e-15)
    )


def test_a_derived_parameter_is_read_at_its_value(monkeypatch):
    plain, slow = _same_as_sympy(
        "(t2)-(tau)", {"t2": 7.25, "tau": 0.3}, monkeypatch, derived=["t2"]
    )
    assert plain is not None and _bits(plain) == _bits(slow)


def _a_double(rng) -> float:
    k = rng.random()
    if k < 0.2:
        return float(rng.choice([0, 1, 2, 10, 20, 128, 0.5, 0.1, 1e-3, 3600, 1e6]))
    if k < 0.3:
        return rng.choice([5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 1e-200, 1e200])
    if k < 0.6:
        raw = struct.pack("Q", rng.getrandbits(64) & 0x7FEFFFFFFFFFFFFF)
        return struct.unpack("d", raw)[0] * rng.choice([1, -1])
    return rng.uniform(-100, 100) * 10 ** rng.randint(-8, 8)


def _a_literal(rng) -> str:
    v = abs(_a_double(rng))
    k = rng.random()
    if k < 0.25:
        return str(rng.randint(0, 10 ** rng.randint(1, 17)))
    if k < 0.4:
        near = float(rng.choice([600, 14, 0.1, 1344, 25, 500, 1e-6, 3600, 86400]))
        return repr(math.nextafter(near, rng.choice([0.0, 1e300])))
    if k < 0.6:
        return f"{v:.{rng.randint(1, 15)}g}"
    if k < 0.8:
        return repr(v)
    return f"{rng.uniform(0, 1000):.{rng.randint(0, 6)}f}"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_wherever_it_answers_it_is_sympys_double(seed, monkeypatch):
    rng = random.Random(seed)
    answered = 0

    def atom():
        text = _a_literal(rng) if rng.random() < 0.4 else rng.choice(NAMES)
        if rng.random() < 0.2:
            text = "-" + text
        depth = rng.randint(0, 2)
        return "(" * depth + text + ")" * depth

    for _ in range(1500):
        k = rng.random()
        if k < 0.15:
            expr = atom()
        elif k < 0.8:
            expr = f"({atom()}){rng.choice('+-*')}({atom()})"
        elif k < 0.9:
            expr = f"{atom()}{rng.choice('/^')}{atom()}"
        else:
            expr = f"{atom()}{rng.choice('+-*')}{atom()}{rng.choice('+-*/')}{atom()}"
        primaries = set(rng.sample(NAMES, rng.randint(3, len(NAMES))))
        derived = set(rng.sample(sorted(primaries), rng.randint(0, 2)))
        primaries -= derived
        idx = {n: j for j, n in enumerate(sorted(rng.sample(NAMES, rng.randint(4, len(NAMES)))))}
        vals = [_a_double(rng) for _ in idx]
        plain = CG._plain_arithmetic_value(expr, primaries, derived, idx, vals)
        if plain is None:
            continue
        answered += 1
        slow = _by_sympy(expr, primaries, derived, idx, vals, monkeypatch.context)
        assert isinstance(slow, float), (expr, vals)
        assert _bits(plain) == _bits(slow), (expr, dict(zip(idx, vals, strict=True)), plain, slow)
    assert answered > 300


@pytest.mark.parametrize(
    ("q", "bits", "want"),
    [
        (Fraction(5), 2, Fraction(4)),  # 101 -> a tie, to the even 100
        (Fraction(7), 2, Fraction(8)),  # 111 -> a tie, to the even 1000
        (Fraction(11, 2), 3, Fraction(6)),  # 101.1 -> a tie, to the even 110
        (Fraction(9, 2), 3, Fraction(4)),  # 100.1 -> a tie, to the even 100
        (Fraction(1, 3), 53, Fraction(1 / 3)),
        (Fraction(-1, 10), 53, Fraction(-0.1)),
        (Fraction(10) ** 40, 53, Fraction(1e40)),
        (Fraction(1, 10**40), 53, Fraction(1e-40)),
        (Fraction(0), 53, Fraction(0)),
    ],
)
def test_rounding_to_bits_is_to_nearest_ties_to_even(q, bits, want):
    assert CG._rounded_to_bits(q, bits) == want


RUN_IT = """
    import sys, warnings
    warnings.simplefilter("ignore")
    import bngsim
    model = bngsim.Model.from_antimony_string(sys.argv[1])
    sim = bngsim.Simulator(model, method="ode")
    r = sim.run(t_span=(0, 100), n_points=101)
    s2 = list(model.species_names).index("S2")
    print("sympy" in sys.modules, repr(float(r.species[-1, s2])))
"""


def _fresh_process(model: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(RUN_IT), textwrap.dedent(model)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


MODEL = """
    model switch_at_tau
      S1 -> S2; k * S1
      S1 = 10; S2 = 0
      k = 0.05; tau = 20
      at (time > tau): k = 0.5
    end
"""


def test_the_first_run_of_the_issues_model_does_not_import_sympy():
    pytest.importorskip("antimony")
    out = _fresh_process(MODEL)
    imported, s2 = out.split()[-2:]
    assert imported == "False"
    # S1 decays at k = 0.05 to t = 20 and at 0.5 after: S2(100) = 10 - S1(100).
    assert float(s2) == pytest.approx(10.0 - 10.0 * math.exp(-0.05 * 20 - 0.5 * 80), rel=1e-5)


def test_a_call_free_atom_is_known_to_hold_no_step_without_sympy():
    # `time() > tau` is also asked for its floor steps, of which it has none:
    # known without parsing it. (The corpus's models reach this from run();
    # here it is called directly, in a process that has not imported SymPy.)
    pytest.importorskip("antimony")
    body = """
        import sys, warnings
        warnings.simplefilter("ignore")
        import bngsim, bngsim._switch_sensitivity as SW
        core = bngsim.Model.from_antimony_string(sys.argv[1])._core
        scope = SW.switch_condition_scope(core, core.functional_jacobian_context())
        before = "sympy" in sys.modules
        got = SW._resolve_step_edge_stop_times("time() > tau", scope, 0.0, 100.0)
        print(before, got, "sympy" in sys.modules)
    """
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body), textwrap.dedent(MODEL)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-3:] == ["False", "None", "False"]


def test_a_threshold_sympy_must_read_still_gets_it():
    pytest.importorskip("antimony")
    # tau/2 + shift is a division and a second operation: left to SymPy, and
    # the event still fires at 13.
    model = MODEL.replace("k = 0.05; tau = 20", "k = 0.05; tau = 20; shift = 3").replace(
        "time > tau", "time > tau/2 + shift"
    )
    out = _fresh_process(model)
    imported, s2 = out.split()[-2:]
    assert imported == "True"
    assert float(s2) == pytest.approx(10.0 - 10.0 * math.exp(-0.05 * 13 - 0.5 * 87), rel=1e-5)


def test_a_call_free_atom_has_no_step_edges_and_a_floor_has_them():
    pytest.importorskip("antimony")
    import bngsim
    import bngsim._switch_sensitivity as SW

    core = bngsim.Model.from_antimony_string(MODEL)._core
    scope = SW.switch_condition_scope(core, core.functional_jacobian_context())
    assert SW._resolve_step_edge_stop_times("time() > tau", scope, 0.0, 100.0) is None
    assert SW._resolve_step_edge_stop_times("time() - tau", scope, 0.0, 100.0) is None
    edges = SW._resolve_step_edge_stop_times("floor(time()/10) > 2", scope, 0.0, 100.0)
    assert edges is not None and 30.0 in edges
    # The parser's white space counts a backspace: still a call.
    spaced = SW._resolve_step_edge_stop_times("floor\x08(time()/10) > 2", scope, 0.0, 100.0)
    assert spaced == edges
