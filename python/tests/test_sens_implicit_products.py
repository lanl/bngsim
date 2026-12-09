"""ExprTk's implicit products are products to the sensitivity readers too
(issue #1937).

The engine reads ``2j``, ``(1+1)j`` and ``j(2)`` as ``2*j``, so a plain run is
right. The Python readers that build forward sensitivities scanned the text
for the word ``j`` and found none in ``2j``: the expression read as naming no
parameter, and its column came back exact zeros with no warning. In a rate law
Python read ``2j`` as an imaginary number and the build failed on its ``I``.
The same text gave a narrow pulse no centre to stop at, so a plain run stepped
over it.

``python/tests/test_codegen_sens_fd_oracle.py`` holds three of these against a
central difference (``*-implicit-product``).
"""

from __future__ import annotations

import math
import warnings

import bngsim
import pytest
from bngsim._codegen import (
    _prepare_derived_expr,
    _products_written_out,
    compute_ic_param_sens_seed,
)
from bngsim._expr_sympy import parse_to_sympy as _exprtk_to_sympy

# Every way to write 2*j without the `*`, for a scalar j.
SPELLINGS = [
    "2j",
    "2 j",
    "j 2",
    "j(2)",
    "(j)2",
    "(1+1)j",
    "2.j",
    "1e0j*2",
    "2(j)",
    "j[2]",
    "j{2}",
    "(2)(j)",
    "(j)(2)",
]
# The pairs ExprTk's lexer multiplies, which need no knowledge of the names.
LEXER_SPELLINGS = ["2j", "2 j", "j 2", "(j)2", "(1+1)j", "2.j", "1e0j*2", "2(j)", "(2)(j)"]
T = [0.0, 0.7, 1.9]
J = 1.5


def _net(place: str, s: str) -> str:
    params = [("j", repr(J)), ("q", "0.5")]
    functions, rate, a0 = "", "kd", "4"
    if place == "ic":
        params += [("A0", s), ("kd", "0.5")]
        a0 = "A0"
    elif place == "rate":
        params += [("kd", f"({s})/8")]
    elif place == "chain":
        params += [("m", s), ("kd", "0.125m")]
    else:
        params += [("kd", "0.5")]
        body = {"law": f"({s})/8", "law_obs": f"({s})/8*(1 + 0.01Atot)"}[place]
        functions, rate = f"begin functions\n    1 f() {body}\nend functions\n", "f"
    rows = "".join(f"    {i + 1} {n} {v}\n" for i, (n, v) in enumerate(params))
    return (
        f"begin parameters\n{rows}end parameters\n"
        f"begin species\n    1 A() {a0}\nend species\n"
        f"{functions}"
        f"begin reactions\n    1 1 0 {rate}\nend reactions\n"
        "begin groups\n    1 Atot 1\nend groups\n"
    )


def _model(tmp_path, text: str) -> bngsim.Model:
    path = tmp_path / "m.net"
    path.write_text(text, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(path)


def _column(tmp_path, text: str, param: str = "j") -> list[float]:
    model = _model(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=[param]).run(
            sample_times=T, rtol=1e-10, atol=1e-12
        )
    return [float(v) for v in result.sensitivities[:, 0, 0]]


def _closed_form(place: str) -> list[float]:
    """dA(t)/dj for A' = -kd*A: A(0) = 2j at kd = 0.5, or A(0) = 4 at kd = j/4
    (times 1 + 0.01*A in ``law_obs``, which has no closed form here)."""
    if place == "ic":
        return [2 * math.exp(-0.5 * t) for t in T]
    return [-(t / 4) * 4 * math.exp(-(J / 4) * t) for t in T]


@pytest.mark.parametrize("place", ["ic", "rate", "chain"])
@pytest.mark.parametrize("s", SPELLINGS)
def test_a_derived_parameters_product_has_its_column(tmp_path, place, s):
    got = _column(tmp_path, _net(place, s))
    assert got == pytest.approx(_closed_form(place), rel=1e-6, abs=1e-9)
    assert any(abs(v) > 0.1 for v in got)


@pytest.mark.parametrize("s", LEXER_SPELLINGS)
def test_a_rate_laws_product_has_its_column(tmp_path, s):
    assert _column(tmp_path, _net("law", s)) == pytest.approx(
        _closed_form("law"), rel=1e-6, abs=1e-9
    )


@pytest.mark.parametrize("s", ["2j", "(1+1)j", "2 j"])
def test_a_law_over_the_state_matches_its_star_spelling(tmp_path, s):
    want = _column(tmp_path, _net("law_obs", "2*j"))
    assert _column(tmp_path, _net("law_obs", s)) == pytest.approx(want, rel=1e-8, abs=0.0)
    assert abs(want[-1]) > 0.1


@pytest.mark.parametrize("s", ["j[2]", "j{2}"])
def test_a_law_with_exprtks_other_brackets_keeps_its_product(tmp_path, s):
    """ExprTk treats ``[2]`` and ``{2}`` as grouping brackets, never as a
    function call, so the expression tree reads ``j[2]`` as ``j * 2`` directly
    and both the symbolic derivative and the full run match the closed form."""
    import sympy as sp

    assert _exprtk_to_sympy(f"({s})/8") == sp.Symbol("j") / 4
    assert _column(tmp_path, _net("law", s)) == pytest.approx(
        _closed_form("law"), rel=1e-5, abs=1e-8
    )


@pytest.mark.parametrize("s", SPELLINGS)
def test_the_seed_names_the_parameter(tmp_path, s):
    model = _model(tmp_path, _net("ic", s))
    seeds = {(sp, p): c for sp, p, c in compute_ic_param_sens_seed(model._core)}
    assert seeds[(0, 0)] == pytest.approx(2.0, rel=1e-12, abs=0.0)  # dA0/dj


@pytest.mark.parametrize("s", SPELLINGS)
def test_the_derived_parse_reads_the_product(s):
    prep, why = _prepare_derived_expr(s, {"j", "q"}, [])
    assert why is None
    assert prep.referenced == ["j"]
    assert float(prep.sym_expr.diff(prep.sym_map["j"])) == 2.0


# What must stay as it is: an exponent, a name with digits in it, a call, a
# reserved word beside a number.
@pytest.mark.parametrize(
    "text",
    ["1e5", "2.5E-3", "1.5e+3*j", "k2j", "x2 + j", "exp(2)", "2 and j", "j*2", "if(j > 1, 2, 3)"],
)
def test_what_is_no_product_is_left_as_written(text):
    assert _products_written_out(text, {"j", "k2j", "x2"}) == text


def test_an_exponent_is_not_split_from_its_number():
    assert _products_written_out("1e0j", {"j"}) == "1e0*j"
    assert _products_written_out("2.5E-3j", {"j"}) == "2.5E-3*j"


def test_a_name_that_is_no_scalar_keeps_its_call():
    assert _products_written_out("j(2)", {"j"}) == "j*(2)"
    assert _products_written_out("exp(2)j", {"j"}) == "exp(2)*j"
    assert _products_written_out("j(2)") == "j(2)"  # no names given: a call


def test_a_text_the_pass_declines_is_returned_and_the_parse_gives_a_reason():
    """After a call, a bracket opens a second statement in ExprTk."""
    text = "j*exp(-q)(j)"
    assert _products_written_out(text, {"j", "q"}) == text
    prep, why = _prepare_derived_expr(text, {"j", "q"}, [])
    assert prep is None
    assert why


def test_a_parameter_whose_name_ends_in_the_letters_is_not_split(tmp_path):
    """``k2j`` is one name: A0 = 2k2j moves with k2j and not with j."""
    text = (
        "begin parameters\n    1 j 1.5\n    2 k2j 3\n    3 A0 2k2j\n    4 kd 0.5\nend parameters\n"
        "begin species\n    1 A() A0\nend species\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
    )
    assert _column(tmp_path, text, "k2j") == pytest.approx(
        [2 * math.exp(-0.5 * t) for t in T], rel=1e-6
    )
    assert _column(tmp_path, text, "j") == [0.0, 0.0, 0.0]


# A pulse 0.0005 wide at t = 4, into A from 0: A(10) = 1000*w*sqrt(pi). A run
# that does not stop at its centre steps over it and returns 0.
_PULSE_AREA = 1000 * 0.0005 * math.sqrt(math.pi)
_PULSES = [
    ("    1 j 2\n    2 c 2j\n", "c"),
    ("    1 j 2\n    2 c (1+1)j\n", "c"),
    ("    1 j 2\n    2 c j(2)\n", "c"),
    ("    1 j 2\n", "2j"),
    ("    1 j 2\n", "(j)2"),
    ("    1 j 2\n", "j(2)"),  # a name against a bracket, in the law itself
    ("    1 j 2\n", "(j)(2)"),
    ("    1 j 2\n    2 c 2*j\n", "c"),  # the control
]


@pytest.mark.parametrize(("parameters", "centre"), _PULSES)
def test_a_pulse_centred_on_a_product_is_not_stepped_over(tmp_path, parameters, centre):
    text = (
        f"begin parameters\n{parameters}end parameters\n"
        "begin species\n    1 A() 0\nend species\n"
        f"begin functions\n    1 f() 1000*exp(-((time() - {centre})/0.0005)^2)\nend functions\n"
        "begin reactions\n    1 0 1 f #_R1\nend reactions\n"
    )
    model = _model(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode").run(sample_times=[0.0, 10.0])
    assert float(result.species[-1, 0]) == pytest.approx(_PULSE_AREA, rel=1e-4)


@pytest.mark.parametrize("c", ["2j", "(1+1)j", "j(2)"])
def test_a_time_switch_on_a_product_has_its_jump(tmp_path, c):
    """A' = -f*A, f = 1 until t = c = 2j and 3 after, j = 0.5: dA(2)/dj = 4*A(2)."""
    text = (
        f"begin parameters\n    1 j 0.5\n    2 c {c}\nend parameters\n"
        "begin species\n    1 A() 4\nend species\n"
        "begin functions\n    1 f() if(time() > c, 3, 1)\nend functions\n"
        "begin reactions\n    1 1 0 f\nend reactions\n"
    )
    model = _model(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["j"]).run(
            sample_times=[0.0, 2.0], rtol=1e-10, atol=1e-12
        )
    a2 = 4 * math.exp(-1 - 3)
    assert float(result.species[-1, 0]) == pytest.approx(a2, rel=1e-7)
    assert float(result.sensitivities[-1, 0, 0]) == pytest.approx(4 * a2, rel=1e-6)


def _fd(tmp_path, make, at: float, h: float = 1e-6) -> list[float]:
    runs = []
    for sign in (1, -1):
        model = _model(tmp_path, make(at + sign * h))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = bngsim.Simulator(model, method="ode").run(
                sample_times=T, rtol=1e-12, atol=1e-14
            )
        runs.append([float(v) for v in result.species[:, 0]])
    return [(a - b) / (2 * h) for a, b in zip(*runs, strict=True)]


def _ic_net(params: str, a0: str = "A0") -> str:
    return (
        f"begin parameters\n{params}end parameters\n"
        f"begin species\n    1 A() {a0}\nend species\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
    )


@pytest.mark.parametrize("word", ["In", "IF", "Var", "XOR"])
def test_a_reserved_word_in_another_case_is_a_name(tmp_path, word):
    """The engine's ExprTk is case-sensitive: ``2In`` is twice the parameter."""
    assert _products_written_out(f"2{word}", {word}) == f"2*{word}"

    def make(v):
        return _ic_net(f"    1 {word} {v!r}\n    2 A0 2{word}\n    3 kd 0.5\n")

    got = _column(tmp_path, make(1.5), word)
    assert got == pytest.approx(_fd(tmp_path, make, 1.5), rel=1e-5, abs=1e-7)
    assert got[0] == pytest.approx(2.0)


@pytest.mark.parametrize("word", ["in", "or", "and", "if", "not"])
def test_a_reserved_word_as_written_is_never_a_factor(word):
    assert _products_written_out(f"2 {word} j", {"j"}) == f"2 {word} j"


@pytest.mark.parametrize("a0", ["2time", "2 time", "2*time", "2.5time/3"])
def test_a_number_against_a_parameter_named_time_is_read_as_the_engine_reads_it(tmp_path, a0):
    """The engine renames the clock at a word boundary, so ``2time`` is twice
    the clock (0 where a constant is evaluated) and ``2 time`` twice the
    parameter. Written out, the first would have the second's column."""

    def make(v):
        return _ic_net(f"    1 time {v!r}\n    2 A0 {a0}\n    3 kd 0.5\n")

    assert _column(tmp_path, make(1.5), "time") == pytest.approx(
        _fd(tmp_path, make, 1.5), rel=1e-5, abs=1e-7
    )


def test_a_text_with_a_number_against_time_is_left_as_written():
    assert _products_written_out("2time + 3j", {"j", "time"}) == "2time + 3j"
    assert _products_written_out("2time + 3j", {"j"}) == "2*time + 3*j"  # no such scalar


@pytest.mark.parametrize("a0", ["j and k", "[j and k]", "not(j)", "j > 1", "j or k"])
def test_a_derived_parameter_that_is_a_truth_value_has_a_zero_column(tmp_path, a0):
    """Its value is 0 or 1; sympy's derivative of the bare ``And`` was 1."""

    def make(v):
        return _ic_net(f"    1 j {v!r}\n    2 k 0.7\n    3 A0 {a0}\n    4 kd 0.5\n")

    assert _fd(tmp_path, make, 1.5) == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert _column(tmp_path, make(1.5)) == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("g", "expected"),
    [
        ("0.5Atot(2)", [-t * 4 * math.exp(-0.5 * t) for t in T]),
        ("2j(3)", [0.0 for _ in T]),
        ("Atot(2) + 0.5kd", [-2 * t * 4 * math.exp(-0.5 * t) + 0.5 for t in T]),
    ],
)
def test_an_output_expression_with_a_name_against_a_bracket_computes_its_column(
    tmp_path, g, expected
):
    """Without the model's symbol table, ``Atot(2)`` is declined rather than
    silently read as a call. With the expression tree's symbol-aware parse
    (issue #2047), ``differentiate_expression_output_partials`` knows ``Atot``
    and ``j`` are model scalars, so ``Atot(2)`` parses as ``Atot * 2`` and the
    output sensitivity matches the exact closed form."""
    assert _exprtk_to_sympy(g) is None
    text = (
        "begin parameters\n    1 j 1.5\n    2 kd 0.5\nend parameters\n"
        "begin species\n    1 A() 4\nend species\n"
        f"begin functions\n    1 g() {g}\nend functions\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
        "begin groups\n    1 Atot 1\nend groups\n"
    )
    model = _model(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["kd"]).run(
            sample_times=T, rtol=1e-10, atol=1e-12
        )
    got = [float(v) for v in result.output_sensitivities("expression:g").ravel()]
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_an_output_expression_of_lexer_products_has_its_column(tmp_path):
    """g = 0.5Atot 2 = A: d g/d kd = -t*4*exp(-kd*t)."""
    text = (
        "begin parameters\n    1 kd 0.5\nend parameters\n"
        "begin species\n    1 A() 4\nend species\n"
        "begin functions\n    1 g() 0.5Atot 2\nend functions\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
        "begin groups\n    1 Atot 1\nend groups\n"
    )
    model = _model(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["kd"]).run(
            sample_times=T, rtol=1e-10, atol=1e-12
        )
    got = [float(v) for v in result.output_sensitivities("expression:g").ravel()]
    assert got == pytest.approx([-t * 4 * math.exp(-0.5 * t) for t in T], rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("ks", ["2j", "(1+1)j", "j(2)"])
def test_a_steady_state_column_through_a_product(tmp_path, ks):
    """0 -> A at ks = 2j, A -> 0 at kd = 0.5: A* = 4j, dA*/dj = 4."""
    text = (
        f"begin parameters\n    1 j 1.5\n    2 ks {ks}\n    3 kd 0.5\nend parameters\n"
        "begin species\n    1 A() 0\nend species\n"
        "begin reactions\n    1 0 1 ks\n    2 1 0 kd\nend reactions\n"
    )
    model = _model(tmp_path, text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode", sensitivity_params=["j"]).run(
            sample_times=[0.0, 60.0], rtol=1e-10, atol=1e-12
        )
    assert float(result.species[-1, 0]) == pytest.approx(6.0, rel=1e-8)
    assert float(result.sensitivities[-1, 0, 0]) == pytest.approx(4.0, rel=1e-6)


@pytest.mark.parametrize("law", ["[j + 1]2", "{2}j + 1", "(1+1)[j]"])
def test_a_law_grouped_with_exprtks_other_brackets_is_parsed(law):
    import sympy as sp

    j = sp.Symbol("j")
    parsed = _exprtk_to_sympy(law)
    assert parsed is not None
    assert float(parsed.diff(j)) == 2.0


@pytest.mark.parametrize(
    "kd", ["abs(j(2) - 3) + 0.5", "abs(2j - 3) + 0.5", "abs((1+1)j - 3) + 0.5"]
)
def test_a_parameter_on_a_derived_kink_is_refused(tmp_path, kd):
    """j = 1.5 sits on the corner of abs(2j - 3). Read with ``j(2)`` a call,
    the kink check saw no parameter in it and the column came back zeros."""
    text = (
        f"begin parameters\n    1 j 1.5\n    2 kd {kd}\nend parameters\n"
        "begin species\n    1 A() 4\nend species\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
    )
    model = _model(tmp_path, text)
    with warnings.catch_warnings(), pytest.raises(bngsim.SensitivityUnsupportedError):
        warnings.simplefilter("ignore")
        bngsim.Simulator(model, method="ode", sensitivity_params=["j"]).run(sample_times=T)
