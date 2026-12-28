"""BNG2.pl's operators ``**``, ``!``, ``~`` and ``~=`` have BNG2.pl's values on every path,
and a negative number raised to a power never has another.

BNG2.pl copies them into the .net and the XML as they are, and its grammar is
not the engine's: a sign or a ``!`` binds more tightly than a power, powers group
from the left, and ``&&`` and ``||`` are on one level. bngsim respells them as
it loads the file (src/bng2_operators.hpp).

Oracle: BNG2.pl 2.9.6's own numbers. It evaluates each parameter in Perl and
writes the result to the XML as ``value=``, to eight digits; ``run_network``
refuses all four operators, so there is no trajectory of its own to compare.
See tests/data/bng2_operators/README.md.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim.convert import net_to_sbml, write_net
from bngsim.convert._bngl_writer import _normalize_bngl_expr

NF = pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
RM = pytest.mark.skipif(not bngsim.HAS_RULEMONKEY, reason="RuleMonkey not compiled in")
NETWORK_FREE = [pytest.param("nf", marks=NF), pytest.param("rm", marks=RM)]
SESSIONS = {"nf": "NfsimSession", "rm": "RuleMonkeySession"}
MOVED = {"a": 3.0, "b": 1.0, "c": 1.5, "d": 0.0, "z": 2.0, "n": 5.0}
# BNG2.pl writes eight digits.
EIGHT = {"rtol": 1e-7, "atol": 1e-12}


DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "bng2_operators"


@pytest.fixture(scope="module")
def data():
    return DATA


@pytest.fixture(scope="module")
def loaded(data):
    """BNG2.pl's value of each expression, in order."""
    found = re.findall(
        r'id="p\d+" type="\w+" value="([^"]+)"', (data / "operators.xml").read_text()
    )
    assert len(found) == 77
    return np.array([float(v) for v in found])


@pytest.fixture(scope="module")
def moved(data):
    lines = (data / "operators_moved.values").read_text().splitlines()[1:]
    return np.array([float(line.split()[1]) for line in lines])


def _params(source, n):
    return np.array([source(f"p{i}") for i in range(n)])


def _functions(result, name, n, row=0):
    return np.array([result.expressions[f"{name}{i}"][row] for i in range(n)])


def _net(tmp_path, parameters="", functions="", seed="1"):
    path = tmp_path / "m.net"
    path.write_text(
        "begin parameters\n  a 2\n  b 3\n  z 0\n" + parameters + "\nend parameters\n"
        "begin functions\n" + functions + "\nend functions\n"
        f"begin species\n  1 A() {seed}\nend species\n"
        "begin reactions\nend reactions\nbegin groups\n  1 T 1\nend groups\n"
    )
    return path


# ─── A network ────────────────────────────────────────────────────────────────


def test_parameters_have_bng2_values(data, loaded, moved):
    model = bngsim.Model.from_net(data / "operators.net")
    np.testing.assert_allclose(_params(model.get_param, 77), loaded, **EIGHT)
    model.set_params(MOVED)
    np.testing.assert_allclose(_params(model.get_param, 77), moved, **EIGHT)


@pytest.mark.parametrize(
    ("method", "options"),
    [("ode", {"codegen": False}), ("ode", {"codegen": True}), ("ssa", {})],
    ids=["interpreted", "generated code", "ssa"],
)
def test_functions_and_rate_laws_have_bng2_values(data, loaded, moved, method, options):
    model = bngsim.Model.from_net(data / "operators.net")
    seed = {"seed": 1} if method == "ssa" else {}
    # The first reads the parameters, the second observables with their values.
    for values in (loaded, moved):
        result = bngsim.Simulator(model, method=method, **options).run(
            t_span=(0, 1), n_points=2, **seed
        )
        np.testing.assert_allclose(_functions(result, "f", 77), values, **EIGHT)
        if values is loaded:
            np.testing.assert_allclose(_functions(result, "g", 77), values, **EIGHT)
        if method == "ode":
            # Only the twelve rate laws |p9| to |p20| make X, at constant rates.
            made = result.observables["Xt"][-1] - result.observables["Xt"][0]
            np.testing.assert_allclose(made, np.abs(values[9:21]).sum(), rtol=1e-6)
        assert result.observables["Xt"][0] == {2.0: 9.0, 3.0: 16.0}[model.get_param("a")]
        model.set_params(MOVED)
        model.reset()


def test_net_to_sbml_writes_bng2_values(data, tmp_path, loaded):
    out = tmp_path / "operators.xml"
    net_to_sbml(data / "operators.net", out)
    model = bngsim.Model.from_sbml(out)
    np.testing.assert_allclose(_params(model.get_param, 77), loaded, **EIGHT)
    result = bngsim.Simulator(model).run(t_span=(0, 1), n_points=2)
    # X alone changes: the twelve rate laws make it.
    made = (result.species[-1] - result.species[0]).sum()
    np.testing.assert_allclose(made, np.abs(loaded[9:21]).sum(), rtol=1e-6)


def test_a_loaded_model_holds_the_engine_spelling(tmp_path):
    """Every reader past the load sees text without the four operators, so
    none of them, a scan of the text for its comparisons included, can miss one."""
    path = _net(
        tmp_path,
        "  p -a**b\n  q (!z)*a**b**2",
        "  1 f() if(!(T~=1),~T,2)\n  2 g() tfun([0,1],[0,1],time)**b",
        seed="10**a",
    )
    parsed = bngsim.parse_net_file(path)
    texts = {name: text for name, _, text, _ in parsed["parameters"]} | dict(parsed["functions"])
    assert texts["p"] == "(-a)^b"
    assert texts["q"] == "(not(z))*(a^b)^2"
    assert texts["_InitialConc1"] == "10^a"
    assert texts["f"] == "if(not(T!=1),not(T),2)"
    assert "**" not in texts["g"]


@pytest.mark.parametrize("text", ["-a^b", "a^b^2", "a||z&&z", "- a ^ 2 * b", "a!=b", "a! =b"])
def test_an_expression_without_the_operators_is_not_touched(tmp_path, text):
    parsed = bngsim.parse_net_file(_net(tmp_path, f"  p {text}"))
    assert next(p[2] for p in parsed["parameters"] if p[0] == "p") == text


def test_a_switch_written_with_the_operators_is_seen(tmp_path):
    """The held engine and the sensitivities find a clock switch by the text of
    its condition. Under ``~`` it is the switch its engine spelling is, and one
    compared with ``~=`` is refused by name, as the spelling with ``!=`` is."""
    template = (
        "begin parameters\n  k 2\n  ts 1.5\nend parameters\n"
        "begin functions\n  1 r() {}\nend functions\n"
        "begin species\n  1 A() 0\nend species\n"
        "begin reactions\n  1 0 1 r\nend reactions\nbegin groups\n  1 T 1\nend groups\n"
    )

    def run(text, **options):
        (tmp_path / "m.net").write_text(template.format(text))
        model = bngsim.Model.from_net(tmp_path / "m.net")
        return bngsim.Simulator(model, **options).run(t_span=(0, 3), n_points=7)

    sensitivities = {"sensitivity_params": ["k", "ts"]}
    for text in ("if(~(time()>ts),k**2,0)", "if(time()<=ts,k^2,0)"):
        r = run(text, **sensitivities)
        np.testing.assert_allclose(r.observables["T"], 4 * np.minimum(r.time, 1.5), atol=1e-6)
        np.testing.assert_allclose(r.sensitivities[-1, 0], [4 * 1.5, 4.0], rtol=1e-6)
    counted = "if((time()>ts)~=1,k**2,0)"
    r = run(counted)
    np.testing.assert_allclose(r.observables["T"], 4 * np.minimum(r.time, 1.5), atol=1e-6)
    with pytest.raises(bngsim.SensitivityUnsupportedError, match=re.escape("(time()>ts)!=1")):
        run(counted, **sensitivities)


# ─── Refusals ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "said"),
    [
        # Two readings of a part without the operators.
        ("-a^b ~= z", "'-a^b' has two readings: to BNG2.pl it is (-a)^b, and to BNGsim -(a^b)"),
        # BNG2.pl refuses a run of signs before a name; an edited file can have one.
        ("+-a^b + !a", "'+-a^b' has two readings: to BNG2.pl it is (+-a)^b, and to BNGsim -(a^b)"),
        ("!z + + -a^b", "to BNG2.pl it is (+ -a)^b, and to BNGsim -(a^b)"),
        ("!z*a^b^2", "'a^b^2' has two readings: to BNG2.pl it is (a^b)^2, and to BNGsim a^(b^2)"),
        ("!z||a&&z", "'!z||a&&...' has two readings: to BNG2.pl the '||' comes first"),
        # Not in BNG2.pl's grammar.
        ("~{1; 2}", "no place for the '{' at character 2"),
        ("a**", "the expression ends too soon"),
        ("a**2x", "no place for the 'x' at character 5"),
        # BNG2.pl takes this number, and Perl reads it as 1.
        ("a**1D3", "the exponent of its number '1D3' is not marked by e or E"),
        ("a**1D3x", "no place for the 'D' at character 5"),
        ("2.5g-1*!a", "the exponent of its number '2.5g-1' is not marked by e or E"),
        ("a !z", "no place for the '!' at character 3"),
        ("(a**b", "the expression ends too soon"),
    ],
)
def test_what_has_no_one_reading_is_refused(tmp_path, text, said):
    for named, kwargs in (
        ("parameter 'p'", {"parameters": f"  p {text}"}),
        ("function 'f'", {"functions": f"  1 f() {text}"}),
        ("species 'A()'", {"seed": text}),
    ):
        with pytest.raises(bngsim.ModelError) as e:
            bngsim.Model.from_net(_net(tmp_path, **kwargs))
        assert named in str(e.value) and said in str(e.value) and text in str(e.value)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("-a**b", -8.0),
        ("+-a**b", -8.0),
        ("+a^b*!z", 8.0),
        ("a**b^2", 64.0),
        ("(-a^b)~=z", None),
        ("-(a^b)~=z", 1.0),
        ("(!z||a)&&z", 0.0),
    ],
)
def test_brackets_and_powers_with_one_reading_are_read(tmp_path, text, value):
    if value is None:
        with pytest.raises(bngsim.ModelError, match="two readings"):
            bngsim.Model.from_net(_net(tmp_path, f"  p {text}"))
    else:
        assert bngsim.Model.from_net(_net(tmp_path, f"  p {text}")).get_param("p") == value


# A negative number raised to a power: what BNG2.pl 2.9.3 writes for the BNGL in the
# comment, what 2.9.5 and 2.9.6 write, and the value all three compute at k = 2 and
# at k = 4.
LOST_BRACKETS = [
    ("-2^k", "(-2)^k", 4, 16),  # -2^k and (-2)^k
    ("5*(-2^k)", "5*((-2)^k)", 20, 80),  # 5*(-2)^k
    ("5-(-2^k)", "5-((-2)^k)", 1, -11),  # 5-(-2)^k
    ("(-2^k)^k", "((-2)^k)^k", 16, 65536),  # -2^k^k
    ("-2.5e0^k", "(-2.5e0)^k", 6.25, 39.0625),  # (-2.5e0)^k
    ("abs((-2^k))", "abs(((-2)^k))", 4, 16),  # abs((-2)^k)
    ("-2^2", "(-2)^2", 4, 4),  # -2^2
]
# The same for what 2.9.3 writes with one reading.
KEPT_BRACKETS = [
    ("-(2^k)", "-(2^k)", -4, -16),
    ("-2**k", "(-2)**k", 4, 16),  # (-2)**k
    ("(-b)^k", "(-b)^k", 9, 81),  # -b^k and (-b)^k, at b = 3
    ("5-(2^k)", "5-(2^k)", 1, -11),  # 5-2^k
    ("-1*(2^k)", "(-1)*(2^k)", -4, -16),  # -1*2^k
    ("(-2)^k", "(-2)^k", 4, 16),  # (-(2))^k
    ("+2^k", "+2^k", 4, 16),
    ("2^(-k)", "2^(-k)", 0.25, 0.0625),  # 2^-k
]
READ_AS_BNG2 = [(new, *at) for _, new, *at in LOST_BRACKETS + KEPT_BRACKETS] + [
    (old, *at) for old, _, *at in KEPT_BRACKETS
]


@pytest.mark.parametrize("text", [old for old, *_ in LOST_BRACKETS])
def test_a_negative_base_that_lost_its_brackets_is_refused(tmp_path, text):
    """``-2^k`` is ``-(2^k)`` to bngsim and to run_network, and BNG2.pl 2.9.3
    writes it for ``(-2)^k``. Model.from_net gave -4 for BNG2.pl's 4."""
    for named, kwargs in (
        ("parameter 'p'", {"parameters": f"  k 2\n  p {text}"}),
        ("function 'f'", {"parameters": "  k 2", "functions": f"  1 f() {text}"}),
        ("species 'A()'", {"parameters": "  k 2", "seed": text}),
    ):
        with pytest.raises(bngsim.ModelError) as e:
            bngsim.Model.from_net(_net(tmp_path, **kwargs))
        advice = ("BNG2.pl 2.9.5 or later", "brackets that are meant")
        for said in (named, f"'{text}'", "two readings", *advice):
            assert said in str(e.value)


@pytest.mark.parametrize(("text", "at_2", "at_4"), READ_AS_BNG2)
def test_a_signed_power_with_one_reading_has_bng2_values(tmp_path, text, at_2, at_4):
    model = bngsim.Model.from_net(_net(tmp_path, f"  k 2\n  p {text}"))
    assert model.get_param("p") == at_2
    model.set_param("k", 4)
    assert model.get_param("p") == at_4


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # An odd whole number as the exponent: both readings are one number.
        ("-2^3", -8.0),
        ("-2 ^ -1 + a", 1.5),
        ("-2^3*!z", -8.0),
        # A subtraction, and a number's own exponent.
        ("5-2^a", 1.0),
        ("2^-a", 0.25),
        ("(a)-2^a", -2.0),
        ("a -2^a", -2.0),
        ("1e-2^a", 1e-4),
        # A chain, as `a^b^c` is: BNG2.pl writes `(2^-3)^a` or `2^(-3^a)`.
        ("2^-3^a", 2**-9),
        ("a^+- 1^a", 0.5),
    ],
)
def test_what_is_no_lost_bracket_is_read(tmp_path, text, value):
    model = bngsim.Model.from_net(_net(tmp_path, f"  p {text}"))
    assert model.get_param("p") == pytest.approx(value, rel=1e-15)


@pytest.mark.parametrize(
    "text",
    [
        "- 2 ^ a",
        "2^(-3^a)",
        "if(a>1,-2^a,3)",
        "a>-2^a",
        "a and -2^a",
        # The exponent before it is over.
        "2^a and -2^a",
        "2^3 or -2^a",
        "a^b2 xor + -2^a",
        "-2^3^a",
        "-2^1.5",
        "-2^a*!z",
        "-2^9999999999999999",
    ],
)
def test_a_lost_bracket_is_found_anywhere_in_a_text(tmp_path, text):
    with pytest.raises(bngsim.ModelError, match="parameter 'p': .*BNG2.pl 2.9.5 or later"):
        bngsim.Model.from_net(_net(tmp_path, f"  p {text}"))


def test_the_writers_bracket_what_bng2_groups_otherwise(tmp_path):
    """``-2^k`` is ``-(2^k)`` to the engine and ``(-2)^k`` to BNG2.pl, ``S^k^3`` is
    ``S^(k^3)`` and ``(S^k)^3``, and ``a||b&&c`` is ``a||(b&&c)`` and
    ``(a||b)&&c``. Model.from_net would refuse the first in the file."""
    texts = {
        "f1": ("-2^k", "-(2^k)"),
        "f2": ("3-2^k", "3-2^k"),
        "f3": ("exp(-1^2*S)", "exp(-(1^2)*S)"),
        "f4": ("-S^k^3", "-(S^(k^3))"),
        "f5": ("k^-3^k", "k^-(3^k)"),
        "f6": ("-exp(-S^2)^2", "-(exp(-(S^2))^2)"),
        "f7": ("(-2)^k", "(-2)^k"),
        "f8": ("k*-(S+1)^2", "k*-((S+1)^2)"),
        "f9": ("S^k^-1^k", "S^(k^-(1^k))"),
        "f10": ("S>1||k>5&&S>5", "S>1||(k>5&&S>5)"),
        "f11": ("(S>1||k>5)&&S>5||k>1", "(S>1||k>5)&&S>5||k>1"),
    }
    builder = bngsim.ModelBuilder()
    builder.add_parameter("k", 2.0)
    builder.add_species("S", 2.0)
    for name, (text, _) in texts.items():
        builder.add_function(name, text)
    model = builder.build()
    (tmp_path / "w.net").write_text(write_net(model))
    written = bngsim.parse_net_file(tmp_path / "w.net")["functions"]
    assert {f[0]: f[1] for f in written} == {n: t for n, (_, t) in texts.items()}
    runs = [
        bngsim.Simulator(m, method="ode").run(t_span=(0, 1), n_points=2)
        for m in (model, bngsim.Model.from_net(tmp_path / "w.net"))
    ]
    for name, (text, bracketed) in texts.items():
        np.testing.assert_array_equal(runs[0].expressions[name], runs[1].expressions[name])
        assert _normalize_bngl_expr(text) == bracketed


def test_a_power_in_a_file_name_is_no_expression(tmp_path):
    (tmp_path / "a-2^2.tfun").write_text("# T f\n0 5\n9 5\n")
    net = _net(tmp_path, "", "  1 f() tfun('a-2^2.tfun',T)-2^a")
    result = bngsim.Simulator(bngsim.Model.from_net(net)).run(t_span=(0, 1), n_points=2)
    assert result.expressions["f"][0] == 1


@pytest.mark.parametrize(
    ("text", "written"),
    [
        # What binds more loosely than an `or` ends it.
        ("k>1 or b>1 and c>1 ? 5 : 7", "k>1||(b>1&&c>1)?5:7"),
        ("c>1 ? b>1 or k>1 and c>1 : 7", "c>1?b>1||(k>1&&c>1):7"),
        ("[k>1 or b>1 and c>1] * 2", "[k>1||(b>1&&c>1)]*2"),
        ("k>1 | c>1 || b>1 && c>1 | c>3", "k>1|c>1||(b>1&&c>1)|c>3"),
        # The other two brackets.
        ("k^2^[3]", "k^(2^[3])"),
        ("-{k}^[2]", "-({k}^[2])"),
        # A product with no sign for it: `c` is a parameter.
        ("k^2(b)^2", "k^2(b)^2"),
        ("k^b^c(k)", "k^(b^c)(k)"),
        ("-k(b)^2", "-k(b)^2"),
        ("k^c(b^2^c)", "k^c(b^(2^c))"),
        # A run of signs.
        ("k--2^b", "k--(2^b)"),
        ("k*-+c^b", "k*-+(c^b)"),
        ("k^+b^c", "k^+(b^c)"),
        ("k^-+b^c", "k^-+(b^c)"),
        ("k+-+c", "k+-+c"),
    ],
)
def test_the_writers_brackets_never_change_the_engines_value(tmp_path, text, written):
    """The writers bracketed `b>1 and c>1 ? 5 : 7` in the first, which gave 1 for 5."""
    builder = bngsim.ModelBuilder()
    for name, value in (("k", 2.0), ("b", 3.0), ("c", 0.5)):
        builder.add_parameter(name, value)
    builder.add_species("S", 1.0)
    builder.add_function("f", text)
    model = builder.build()
    (tmp_path / "w.net").write_text(write_net(model))
    assert bngsim.parse_net_file(tmp_path / "w.net")["functions"][0][1] == written
    values = [
        bngsim.Simulator(m, method="ode").run(t_span=(0, 1), n_points=2).expressions["f"][0]
        for m in (model, bngsim.Model.from_net(tmp_path / "w.net"))
    ]
    assert values[0] == values[1]


def test_a_network_with_a_symbol_named_not_is_refused_by_name(tmp_path):
    with pytest.raises(bngsim.ModelError, match="the model's symbol 'not' called as a function"):
        bngsim.Model.from_net(_net(tmp_path, "  not 5\n  p !a"))
    assert bngsim.Model.from_net(_net(tmp_path, "  not 5\n  p a**2")).get_param("p") == 4


@pytest.mark.parametrize("text", ["a**2", "!a", "~a", "a~=2"])
def test_model_builder_still_refuses_them(text):
    """Python text is not BNG2.pl's: to its writer ``-x**2`` is ``-(x**2)``."""
    builder = bngsim.ModelBuilder()
    builder.add_parameter("a", 2.0)
    builder.add_species("S", 1.0)
    builder.add_function("f", text)
    with pytest.raises(RuntimeError, match="failed to compile function 'f'"):
        builder.build()


# ─── The XML ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_a_session_has_bng2_values(data, loaded, moved, method):
    with getattr(bngsim, SESSIONS[method])(data / "operators.xml") as session:
        session.initialize(seed=1)
        np.testing.assert_allclose(_params(session.get_parameter, 77), loaded, **EIGHT)
        result = session.simulate(0, 0.01, 2)
        np.testing.assert_allclose(_functions(result, "f", 77), loaded, **EIGHT)
        np.testing.assert_allclose(_functions(result, "g", 77), loaded, **EIGHT)
    with getattr(bngsim, SESSIONS[method])(data / "operators.xml") as session:
        for name, value in MOVED.items():
            session.set_param(name, value)
        session.initialize(seed=1)
        np.testing.assert_allclose(_params(session.get_parameter, 77), moved, **EIGHT)
        result = session.simulate(0, 0.01, 2)
        np.testing.assert_allclose(_functions(result, "f", 77), moved, **EIGHT)
        assert result.observables["Xt"][0] == 16


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_a_run_has_bng2_values(data, loaded, method):
    model = bngsim.Model.from_net(data / "operators.net")
    simulator = bngsim.Simulator(model, method=method, xml_path=data / "operators.xml")
    result = simulator.run(t_span=(0, 0.01), n_points=2, seed=1)
    np.testing.assert_allclose(_functions(result, "f", 77), loaded, **EIGHT)


@pytest.mark.parametrize("method", NETWORK_FREE)
@pytest.mark.parametrize(
    ("expr", "value"), [("-k**2", 4.0), ("k**2**3", 64.0), ("!k", 0.0), ("~(k~=2)", 1.0)]
)
def test_evaluate_reads_them(data, method, expr, value):
    with getattr(bngsim, SESSIONS[method])(data / "engine.xml") as session:
        session.initialize(seed=1)
        assert session.evaluate(expr) == value
        with pytest.raises(bngsim.ParameterError, match="two readings"):
            session.evaluate(f"-k^2 + {expr}")


def _engine_spelling(xml):
    for theirs, ours in (
        ("10**k", "10^k"),
        ("k**2", "k^2"),
        ("(-k)**2", "(-k)^2"),
        ("__TFUN_VAL__**k", "__TFUN_VAL__^k"),
        ("(!(Free&gt;70))", "not(Free&gt;70)"),
    ):
        assert theirs in xml
        xml = xml.replace(theirs, ours)
    assert "**" not in xml and "!(" not in xml
    return xml


@pytest.mark.parametrize(
    ("method", "where"),
    [
        pytest.param("nf", "beside", marks=NF),
        pytest.param("rm", "beside", marks=RM),
        pytest.param("rm", "above", marks=RM),
    ],
)
def test_energy_patterns_and_table_wrappers(data, tmp_path, method, where):
    """The run of the engine's own spelling, firing for firing. RuleMonkey also
    finds the table one directory above the XML."""
    folder = tmp_path / "xml"
    folder.mkdir()
    shutil.copy(data / "ramp.tfun", folder if where == "beside" else tmp_path)
    text = (data / "engine.xml").read_text()
    runs = []
    for name, xml in (("theirs", text), ("ours", _engine_spelling(text))):
        (folder / f"{name}.xml").write_text(xml)
        with getattr(bngsim, SESSIONS[method])(folder / f"{name}.xml") as session:
            session.set_param("k", 1.9)
            session.initialize(seed=3)
            runs.append(session.simulate(0, 5, 11))
    for name in ("Free", "Bound", "On"):
        np.testing.assert_array_equal(runs[0].observables[name], runs[1].observables[name])
    np.testing.assert_array_equal(runs[0].expressions["w"], runs[1].expressions["w"])
    # w() is 0.1*ramp(Free)**1.9, and the table is Free/100.
    free = np.asarray(runs[0].observables["Free"], dtype=float)
    np.testing.assert_allclose(runs[0].expressions["w"], 0.1 * (free / 100) ** 1.9, rtol=1e-9)
    assert runs[0].observables["Bound"][-1] > 0


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_a_symbol_named_not_shadows_nothing(tmp_path, data, method):
    """In such a model RuleMonkey reads ``not(k)`` as the product ``not*k`` in a
    function, and refuses it in a parameter."""
    text = (data / "engine.xml").read_text()
    for written, edited in (
        ('<Parameter id="phi"', '<Parameter id="not" type="Constant" value="5" expr="5"/>\n'),
        ('value="100" expr="10**k"', 'value="0" expr="100*!(k~=3)"'),
    ):
        assert written in text
        text = text.replace(written, edited + written if "<" in edited else edited)
    (tmp_path / "m.xml").write_text(text)
    shutil.copy(data / "ramp.tfun", tmp_path)
    with getattr(bngsim, SESSIONS[method])(tmp_path / "m.xml") as session:
        session.set_param("k", 3)
        session.initialize(seed=1)
        assert session.get_parameter("_InitialConc1") == 100
        assert session.evaluate("!k + 2*~(1e-15) + 4*!(k-3)") == 4
        result = session.simulate(0, 0.01, 2)
        assert result.observables["Atot"][0] == 100
        assert result.expressions["off"][0] == 0  # 0.5*!(Free>70), with Free at 100


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_a_comparison_in_a_parameter_follows_set_param(tmp_path, data, method):
    """BNG2.pl writes ``k>1`` into ``expr=`` as ``k&gt;1``."""
    text = (data / "engine.xml").read_text()
    more = (
        '<Parameter id="p" type="Constant" value="5" expr="if(((k&gt;1)&amp;&amp;(k~=3)),5,7)"/>'
    )
    first = '<Parameter id="_InitialConc1"'
    assert first in text
    (tmp_path / "m.xml").write_text(text.replace(first, f"{more}\n      {first}"))
    shutil.copy(data / "ramp.tfun", tmp_path)
    for k, p in ((2.5, 5.0), (3.0, 7.0), (0.5, 7.0)):
        with getattr(bngsim, SESSIONS[method])(tmp_path / "m.xml") as session:
            session.set_param("k", k)
            session.initialize(seed=1)
            assert session.get_parameter("p") == p


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_set_param_leaves_alone_what_does_not_read_it(tmp_path, data, method):
    """BNG2.pl 2.9.5 gives ``x && y`` the value of ``y``, 5 here, and bngsim
    gives it 1. A run starts from BNG2.pl's number, and setting a parameter that
    ``p`` does not read keeps it, before and after ``initialize``. A change that
    does reach ``p`` gives it bngsim's value in an ``NfsimSession``, and is
    refused by a ``RuleMonkeySession``, which leaves everything as it was."""
    text = (data / "engine.xml").read_text()
    more = (
        '<Parameter id="c" type="Constant" value="5" expr="5"/>\n'
        '<Parameter id="p" type="ConstantExpression" value="5" expr="(k&gt;1)&amp;&amp;c"/>\n'
        '<Parameter id="q" type="ConstantExpression" value="10" expr="2*p"/>'
    )
    first = '<Parameter id="_InitialConc1"'
    (tmp_path / "m.xml").write_text(text.replace(first, f"{more}\n      {first}"))
    shutil.copy(data / "ramp.tfun", tmp_path)
    # `phi` is read by neither, `k` and `c` by `p` itself, and by `q` through it.
    for name, value, p, q in (("phi", 0.25, 5, 10), ("k", 0.5, 0, 0), ("c", 4.0, 1, 2)):
        for before in (True, False):
            with getattr(bngsim, SESSIONS[method])(tmp_path / "m.xml") as session:
                if not before:
                    session.initialize(seed=1)
                if method == "rm" and name != "phi":
                    loaded = session.get_parameter(name)
                    with pytest.raises(bngsim.ParameterError, match="parameter 'p' .* worked out"):
                        session.set_param(name, value)
                    assert session.get_parameter(name) == loaded
                    p, q = 5, 10
                else:
                    session.set_param(name, value)
                if before:
                    session.initialize(seed=1)
                assert (session.get_parameter("p"), session.get_parameter("q")) == (p, q)


@pytest.mark.parametrize("method", NETWORK_FREE)
@pytest.mark.parametrize(
    ("written", "edited", "named"),
    [
        ("0.5*(!(Free&gt;70))", "0.5*!(Free&gt;70)*k^2^2", "function 'off'"),
        ('expression="((-k)**2)/4"', 'expression="-k^2*(k**2)"', "energy pattern 'EP1'"),
    ],
)
def test_two_readings_in_the_xml_are_refused(tmp_path, data, method, written, edited, named):
    text = (data / "engine.xml").read_text()
    assert written in text
    (tmp_path / "m.xml").write_text(text.replace(written, edited))
    shutil.copy(data / "ramp.tfun", tmp_path)
    with (
        pytest.raises(bngsim.BngsimError, match="two readings") as e,
        getattr(bngsim, SESSIONS[method])(tmp_path / "m.xml") as session,
    ):
        session.initialize(seed=1)
    assert named in str(e.value)


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_a_parameter_with_two_readings_is_never_left_stale(tmp_path, data, method):
    """NFsim's session reads ``expr=`` once a parameter is set. RuleMonkey reads
    the operators itself, and ``-k^2`` as ``-(k^2)``, where BNG2.pl's number is
    that of ``(-k)^2``, so there the XML is refused."""
    text = (data / "engine.xml").read_text()
    written = 'expr="k**2"'
    assert written in text
    (tmp_path / "m.xml").write_text(text.replace(written, 'expr="-k^2*(k~=1)"'))
    shutil.copy(data / "ramp.tfun", tmp_path)
    with (
        pytest.raises(bngsim.BngsimError, match="'-k\\^2' has two readings"),
        getattr(bngsim, SESSIONS[method])(tmp_path / "m.xml") as session,
    ):
        session.set_param("k", 3.0)
        session.initialize(seed=1)


def _edited_xml(data, tmp_path, written, edited):
    text = (data / "engine.xml").read_text()
    assert written in text
    (tmp_path / "m.xml").write_text(text.replace(written, edited))
    shutil.copy(data / "ramp.tfun", tmp_path)
    return tmp_path / "m.xml"


@NF
@pytest.mark.parametrize(
    ("written", "edited", "named"),
    [
        ("0.5*(!(Free&gt;70))", "0.5*(-2^k)", "function 'off'"),
        ("0.5*(!(Free&gt;70))", "(-2^k)*(!(Free&gt;70))", "function 'off'"),
        ('expression="((-k)**2)/4"', 'expression="-2^k"', "energy pattern 'EP1'"),
    ],
)
def test_nfsim_refuses_a_lost_bracket_in_the_xml(tmp_path, data, written, edited, named):
    """NFsim reads it as ``-(2^k)``, and ran with no message."""
    path = _edited_xml(data, tmp_path, written, edited)
    with (
        pytest.raises(bngsim.BngsimError, match="BNG2.pl 2.9.5 or later") as e,
        bngsim.NfsimSession(path) as session,
    ):
        session.initialize(seed=1)
    assert named in str(e.value)
    model = bngsim.Model.from_net(data / "engine.net")
    with pytest.raises(bngsim.BngsimError, match="BNG2.pl 2.9.5 or later") as e:
        bngsim.Simulator(model, method="nf", xml_path=path).run((0, 0.01), 2, seed=1)
    assert named in str(e.value)


@RM
@pytest.mark.parametrize(
    ("written", "lost"),
    [
        ("0.5*(!(Free&gt;70))", "0.5*(-2^k)"),
        ("0.5*(!(Free&gt;70))", "(-2^k)*(Free~=0)"),
        ("0.5*(!(Free&gt;70))", "(-2^k)*(k**2)"),
        ('expression="((-k)**2)/4"', 'expression="-2^k"'),
        ('expression="((-k)**2)/4"', 'expression="(-2^k)*!(k~=2)"'),
    ],
)
def test_rulemonkey_reads_a_lost_bracket_in_the_xml(tmp_path, data, written, lost):
    """As ``(-2)^k``, as BNG2.pl means it, whichever of us reads it: bngsim in a
    text with one of the four operators, and RuleMonkey in any other. The run is
    that of the text with its brackets, firing for firing."""
    kept = lost.replace("-2^k", "(-2)^k")
    ends = []
    for text in (lost, kept):
        path = _edited_xml(data, tmp_path, written, text)
        with bngsim.RuleMonkeySession(path) as session:
            session.initialize(seed=3)
            ends.append(session.simulate(0, 5, 11))
    for name in ("Free", "Bound", "On"):
        np.testing.assert_array_equal(ends[0].observables[name], ends[1].observables[name])
    np.testing.assert_array_equal(ends[0].expressions["off"], ends[1].expressions["off"])
    if "expression=" not in lost:
        # At k = 2, where the other reading is negative.
        value = {"0.5*(-2^k)": 2, "(-2^k)*(Free~=0)": 4, "(-2^k)*(k**2)": 16}[lost]
        np.testing.assert_array_equal(ends[0].expressions["off"], value)


@pytest.mark.parametrize("method", NETWORK_FREE)
def test_a_signed_power_with_one_reading_runs_from_the_xml(tmp_path, data, method):
    """At k = 2, where BNG2.pl gives these numbers."""
    for text, value in (
        ("9-(2^k)", 5),
        ("9+(-(2^k))", 5),
        ("9+((-2)^k)", 13),
        ("9+(-2**k)", 13),
        ("9+(-2^3)", 1),
        ("9+(2^-k)", 9.25),
        ("9+(k-2^k)", 7),
    ):
        path = _edited_xml(data, tmp_path, "0.5*(!(Free&gt;70))", f"0*Free+{text}")
        named = '<Reference name="Free" type="Observable"/>'
        xml = path.read_text()
        assert named in xml
        path.write_text(xml.replace(named, named + '\n<Reference name="k" type="Constant"/>'))
        with getattr(bngsim, SESSIONS[method])(path) as session:
            session.initialize(seed=1)
            assert session.simulate(0, 1e-6, 2).expressions["off"][0] == value


# BNG2.pl's 5*(-2)^k is 20 at k = 2, where the XML starts, and 80 at k = 4.
LOST_IN_A_PARAMETER = pytest.mark.parametrize("text", ["5*(-2^k)", "(5*(-2^k))*(k~=1)"])


@NF
@LOST_IN_A_PARAMETER
def test_nfsim_refuses_a_change_that_reaches_a_lost_bracket(tmp_path, data, text):
    """It gave -80, with no message. A live session is left as it was, and a
    parameter the expression does not read can be set."""
    path = _edited_xml(data, tmp_path, 'value="100" expr="10**k"', f'value="20" expr="{text}"')
    refused = r"parameter '_InitialConc1'.*BNG2.pl 2.9.5 or later"
    with bngsim.NfsimSession(path) as session:
        session.initialize(seed=1)
        with pytest.raises(bngsim.ParameterError, match=refused):
            session.set_param("k", 4.0)
        session.set_param("phi", 0.25)
        names = ("_InitialConc1", "k", "phi")
        assert [session.get_parameter(n) for n in names] == [20, 2, 0.25]
        assert session.evaluate("_InitialConc1 - 2^2") == 16
        assert session.simulate(0, 0.01, 2).observables["Atot"][0] == 20
    with bngsim.NfsimSession(path) as session:
        session.set_param("k", 4.0)
        with pytest.raises(bngsim.SimulationError, match=refused):
            session.initialize(seed=1)


@RM
@LOST_IN_A_PARAMETER
@pytest.mark.parametrize("live", [False, True], ids=["before-initialize", "live"])
def test_rulemonkey_reads_a_lost_bracket_in_a_parameter(tmp_path, data, text, live):
    path = _edited_xml(data, tmp_path, 'value="100" expr="10**k"', f'value="20" expr="{text}"')
    with bngsim.RuleMonkeySession(path) as session:
        if live:
            session.initialize(seed=1)
        assert session.get_parameter("_InitialConc1") == 20
        session.set_param("k", 4.0)
        assert session.get_parameter("_InitialConc1") == 80


@RM
def test_a_clock_under_the_operators_reads_model_time(tmp_path, data):
    """A run that starts past 0 hands RuleMonkey a copy with the clock shifted.
    (NFsim runs no function that reads the clock.)"""
    text = (data / "engine.xml").read_text()
    written = "0.5*(!(Free&gt;70))"
    assert written in text
    (tmp_path / "m.xml").write_text(text.replace(written, "0.5*((!(time()&gt;3))~=0)**2"))
    shutil.copy(data / "ramp.tfun", tmp_path)
    simulator = bngsim.Simulator(
        bngsim.Model.from_net(data / "engine.net"), method="rm", xml_path=tmp_path / "m.xml"
    )
    result = simulator.run(t_span=(2, 4.5), n_points=6, seed=1)
    np.testing.assert_array_equal(result.expressions["off"], [0.5, 0.5, 0.5, 0, 0, 0])
