"""The expression tree reads rate-law text as ExprTk does (issue #1918).

``bngsim._expr_tree`` is the one parser of rate-law text that #1781's phase 2
moves every backend onto. Nothing reads it yet. What is checked here is what the
later phases rest on:

* the tree's reading is ExprTk's: for every text below, and for every text a
  seeded generator writes, ExprTk evaluates the printed tree to the same double
  as the text itself, any NaN matching any NaN. The engine's own ExprTk is the
  reference, compiling both texts through the same preprocessing, so the check
  reads nothing of the tree's;
* parse, print and parse again gives the same tree and the same text, over the
  tables above, random trees, every expression the repository's models hold,
  and every expression string of the expression tests (#579's corpus, #464's
  conditions, the codegen tables);
* what is no rate law is refused by name, and the tables of functions and
  constants are the engine's.

``parity_checks/expr_tree/roundtrip.py`` runs the same round trip over the
BNGL networks and BioModels, which are too large for CI.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib.util
import io
import random
import re
import sys
from pathlib import Path

import bngsim
import pytest
from bngsim._expr_tree import (
    BUILTIN_FUNCTIONS,
    CONSTANTS,
    AlgebraicEquation,
    Arith,
    Call,
    Compare,
    Const,
    Delay,
    ExpressionSyntaxError,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
    parse,
    same_double,
    to_exprtk,
    walk,
)

REPO = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent


# ─── An ExprTk probe: the engine evaluating text ──────────────────────────────

# Each point sets every parameter and the clock; the values cross zero, so a
# comparison, a sign or a mod reads differently between them.
_POINT_VALUES = (
    (0.0, (0.5, 2.0, 3.0, -1.0, 1.0)),
    (1.7, (-1.25, 0.0, 7.0, 2.5, 0.3)),
    (3.0, (2.0, -3.0, 0.5, 0.0, 4.0)),
    (10.0, (1.5, 0.25, 1.0, -0.5, 1e-3)),
)


class Probe:
    """One loaded model whose parameters are the given names, and whose two
    functions' values are pointed at the texts to compare
    (``set_function_eval_expression``, which compiles through the engine's own
    preprocessing)."""

    def __init__(self, tmp_path: Path, names: set[str]) -> None:
        self.names = sorted(names)
        params = (
            "\n".join(f"    {i + 1} {n} 1.0" for i, n in enumerate(self.names))
            or "    1 zz_unused 1.0"
        )
        net = tmp_path / "probe.net"
        net.write_text(
            "begin parameters\n"
            f"{params}\n"
            "end parameters\n"
            "begin observables\n    1 Molecules zz_obs A\nend observables\n"
            "begin functions\n    1 zz_f0() 0\n    2 zz_f1() 0\nend functions\n"
            "begin species\n    1 A() 1.0\nend species\n"
            "begin reactions\n    1 1 0 zz_f0 #_R1\nend reactions\n"
            "begin groups\n    1 zz_obs 1\nend groups\n"
        )
        with contextlib.redirect_stderr(io.StringIO()):
            model = bngsim.Model.from_net(str(net))
        self.core = model._core if hasattr(model, "_core") else model

    def accepts(self, text: str) -> bool:
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                self.core.set_function_eval_expression("zz_f0", text)
            except Exception:  # noqa: BLE001 - a refusal is the answer
                return False
        return True

    def values(self, text: str, slot: str = "zz_f0") -> list[float]:
        self.core.set_function_eval_expression(slot, text)
        out = []
        for t, draws in _POINT_VALUES:
            for i, name in enumerate(self.names):
                self.core.set_param(name, draws[i % len(draws)] * (1 + i // len(draws)))
            out.append(self.core._eval_functions(t, [1.0])[slot])
        return out

    def agree(self, raw: str, printed: str) -> bool:
        a = self.values(raw, "zz_f0")
        b = self.values(printed, "zz_f1")
        return all(same_double(x, y) for x, y in zip(a, b, strict=True))


def scalar_names(tree: Node) -> set[str] | None:
    """The names a probe has to declare for ``tree``, or None where the tree
    calls something a probe cannot provide."""
    names: set[str] = set()
    for n in walk(tree):
        if isinstance(n, Sym):
            names.add(n.name)
        elif isinstance(n, Call):
            if n.args:
                return None
            names.add(n.name)
        elif isinstance(n, (TableFunction, Delay)):
            return None
    if any("." in n for n in names):
        return None
    return names


# ─── ExprTk's reading, case by case ───────────────────────────────────────────

# (text, the tree printed). Each row is also evaluated by ExprTk, text against
# print, below.
READINGS = [
    # Precedence and associativity: exprtk.hpp's parse_expression levels.
    ("a+b*c", "a+b*c"),
    ("(a+b)*c", "(a+b)*c"),
    ("a-b-c", "a-b-c"),
    ("a-(b-c)", "a-(b-c)"),
    ("a/b/c", "a/b/c"),
    ("a/(b/c)", "a/(b/c)"),
    ("a/b*c", "a/b*c"),
    ("a%b*c", "a%b*c"),
    ("5%3%2", "5%3%2"),
    ("2^3^2", "2^3^2"),
    ("(2^3)^2", "(2^3)^2"),
    ("a^b*c", "a^b*c"),
    ("a*b^c", "a*b^c"),
    ("a<b<c", "(a<b)<c"),
    ("a==b<1", "(a==b)<1"),
    ("a<=b>=1", "(a<=b)>=1"),
    ("a+1<b*2", "a+1<b*2"),
    ("b>1 or k>1 and 0", "(b>1)||((k>1)&&0)"),
    ("b>1 and k>1 or 0", "((b>1)&&(k>1))||0"),
    ("a and b and c", "a&&b&&c"),
    ("a or (b or c)", "a||(b||c)"),
    ("a xor b and c", "a xor (b&&c)"),
    ("a nand b", "a nand b"),
    ("a nor b xnor c", "(a nor b) xnor c"),
    # Unary minus takes a power and nothing looser; unary plus is nothing.
    ("-2^2", "-2^2"),
    ("-b^2", "-b^2"),
    ("(-b)^2", "(-b)^2"),
    ("2^-1", "2^(-1)"),
    ("2^-b^2", "2^(-b^2)"),
    ("b^-k^2", "b^(-k^2)"),
    ("-b^-k", "-b^(-k)"),
    ("-a*b", "-a*b"),
    ("-(a*b)", "-(a*b)"),
    ("-a+b", "-a+b"),
    ("-(a+b)", "-(a+b)"),
    ("k*-b^2", "k*(-b^2)"),
    ("-b%3", "-b%3"),
    ("b%-3", "b%(-3)"),
    ("a<-1", "a<(-1)"),
    ("+b", "b"),
    ("+b^2", "b^2"),
    ("k^+b", "k^b"),
    # ExprTk's lexer joins signs, as one pass of its operator joiner does.
    ("--b", "b"),
    ("- -b", "b"),
    ("---b", "-b"),
    ("----b", "b"),
    ("-+b", "-b"),
    ("+-b", "-b"),
    ("-+-b", "-(-b)"),
    ("-(-b)", "-(-b)"),
    ("a--b", "a+b"),
    ("a - - b", "a+b"),
    ("a+-b", "a-b"),
    ("a-+b", "a-b"),
    ("b---k", "b+(-k)"),
    ("b+-+-k", "b-(-k)"),
    ("time()--10", "time()+10"),
    ("2*--b", "2*b"),
    ("2^--1", "2^1"),
    # ... and comparison operators, over white space.
    ("b< =3", "b<=3"),
    ("b> =1", "b>=1"),
    ("b = = 2", "b==2"),
    ("b! =2", "b!=2"),
    ("b=2", "b==2"),
    ("b<>2", "b!=2"),
    # Implicit products.
    ("2b", "2*b"),
    ("2 b", "2*b"),
    ("2(b)", "2*b"),
    ("2(b)^2", "2*b^2"),
    ("b 2", "b*2"),
    ("b k", "b*k"),
    ("(b)2", "b*2"),
    ("(b)k", "b*k"),
    ("(a)(b)", "a*b"),
    ("(a+b)(a-b)", "(a+b)*(a-b)"),
    ("3/2b", "3/2*b"),
    ("2 sin(a)", "2*sin(a)"),
    ("2 and 3", "2&&3"),
    # Brackets and the ternary.
    ("[b+1]*2", "(b+1)*2"),
    ("{b}*2", "b*2"),
    ("b ? 1 : 2", "if(b,1,2)"),
    ("b ? k : 1 + 1", "if(b,k,1+1)"),
    ("1 + b ? k : 2", "if(1+b,k,2)"),
    ("b > 1 ? 2 : 3 > 2", "if(b>1,2,3>2)"),
    ("a ? b : c ? 1 : 2", "if(a,b,if(c,1,2))"),
    ("-a ? 1 : 2", "if(-a,1,2)"),
    ("max(a ? 1 : 2, b)", "max(if(a,1,2),b)"),
    # Logic spellings.
    ("a && b", "a&&b"),
    ("a || b", "a||b"),
    ("a & b", "a&b"),
    ("a | b", "a|b"),
    ("a & b | c", "(a&b)|c"),
    ("not(a)", "not(a)"),
    ("if((a==b) && (c<1), 1, 2)", "if((a==b)&&(c<1),1,2)"),
    # Literals, constants, the clock, calls.
    ("1e3", "1e3"),
    ("1E+3", "1E+3"),
    (".5", ".5"),
    ("5.", "5."),
    ("1.e2", "1.e2"),
    ("1.5e-3*k", "1.5e-3*k"),
    ("true", "true"),
    ("false+1", "false+1"),
    ("_pi*_e", "_pi*_e"),
    ("_NA*_kB*_R*_h*_F", "_NA*_kB*_R*_h*_F"),
    ("time()", "time()"),
    ("time() * k", "time()*k"),
    ("b()", "b()"),
    ("b() + k", "b()+k"),
    ("max(1,2,3)", "max(1,2,3)"),
    ("min(b)", "min(b)"),
    ("clamp(0,b,1)", "clamp(0,b,1)"),
    ("mratio(1,2,a)", "mratio(1,2,a)"),
    ("ln(b)+log(b)+log10(b)+log2(b)", "ln(b)+log(b)+log10(b)+log2(b)"),
    ("rint(a)+round(a)+sign(a)+sgn(a)+tgamma(b)", "rint(a)+round(a)+sign(a)+sgn(a)+tgamma(b)"),
    ("floor(a)+ceil(a)+trunc(a)+frac(a)+abs(a)", "floor(a)+ceil(a)+trunc(a)+frac(a)+abs(a)"),
    ("avg(a,b)+sum(a,b,c)+mul(a,b)", "avg(a,b)+sum(a,b,c)+mul(a,b)"),
    (
        "mand(a,b)+mor(a,b)+equal(a,b)+not_equal(a,b)",
        "mand(a,b)+mor(a,b)+equal(a,b)+not_equal(a,b)",
    ),
    (
        "atan2(a,b)+hypot(a,b)+pow(b,a)+mod(b,3)+logn(8,b)+root(8,3)",
        "atan2(a,b)+hypot(a,b)+pow(b,a)+mod(b,3)+logn(8,b)+root(8,3)",
    ),
    ("roundn(a,1)+iclamp(0,a,1)+inrange(0,a,1)", "roundn(a,1)+iclamp(0,a,1)+inrange(0,a,1)"),
    ("if(a>0, a^0.5, 0)", "if(a>0,a^0.5,0)"),
    ("if(a>b, if(b>c, 1, 2), 3)", "if(a>b,if(b>c,1,2),3)"),
    # BNG2.pl's output, fully bracketed.
    (
        "(k0+if((t>on),if((t<=(on+D)),((k1*(s1()^(a-1)))*(1-s1())),0),0))",
        "k0+if(t>on,if(t<=on+D,k1*s1()^(a-1)*(1-s1()),0),0)",
    ),
    (
        "if(((time()<200.0)||(time()>=(t_0+t_end))),0.0,1.0)",
        "if((time()<200.0)||(time()>=t_0+t_end),0.0,1.0)",
    ),
]


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> Probe:
    # The generator's and the random trees' names, and every name a reading
    # reads.
    names: set[str] = set("abckxy") | {"f"}
    for text, _ in READINGS:
        found = scalar_names(parse(text))
        assert found is not None, text
        names |= found
    return Probe(tmp_path_factory.mktemp("probe"), names)


@pytest.mark.parametrize(("text", "printed"), READINGS)
def test_the_tree_reads_text_as_exprtk_does(probe, text, printed):
    tree = parse(text)
    assert to_exprtk(tree) == printed
    assert parse(printed) == tree
    assert hash(parse(printed)) == hash(tree)
    assert to_exprtk(parse(printed)) == printed
    # ExprTk takes both, and evaluates them to the same double at every point.
    assert probe.agree(text, printed), (text, printed, probe.values(text), probe.values(printed))


def test_trees_are_the_shapes_exprtk_builds():
    a, b, c = Sym("a"), Sym("b"), Sym("c")
    assert parse("-a^2") == Neg(Arith("^", a, Num("2")))
    assert parse("2^3^2") == Arith("^", Num("2"), Arith("^", Num("3"), Num("2")))
    assert parse("a-b-c") == Arith("-", Arith("-", a, b), c)
    assert parse("a<b<c") == Compare("<", Compare("<", a, b), c)
    assert parse("a==b<1") == Compare("<", Compare("==", a, b), Num("1"))
    assert parse("a or b and c") == Logic("or", a, Logic("and", b, c))
    assert parse("a & b") == Logic("&", a, b)
    assert parse("a ? b : c") == If(a, b, c)
    assert parse("if(a, b, c)") == If(a, b, c)
    assert parse("max(a, b, c)") == Func("max", (a, b, c))
    assert parse("time()") == Time()
    assert parse("time") == Sym("time")
    assert parse("f()") == Call("f", ())
    assert parse("f(a, 2)") == Call("f", (a, Num("2")))
    assert parse("_pi") == Const("_pi")
    assert parse("a--b") == Arith("+", a, b)
    assert parse("a - -b") == Arith("+", a, b)
    assert parse("a-(-b)") == Arith("-", a, Neg(b))
    assert parse("1.0") != parse("1")
    assert parse("1.0") == Num("1.0") and parse("1.0").value == 1.0


def test_walk_goes_parents_first_left_to_right():
    order = [to_exprtk(n) for n in walk(parse("a+b*c-f(x,2)"))]
    assert order == ["a+b*c-f(x,2)", "a+b*c", "a", "b*c", "b", "c", "f(x,2)", "x", "2"]


def test_different_trees_hash_apart(probe):
    trees = {parse(text) for text, _ in READINGS}
    assert len({hash(t) for t in trees}) == len(trees)
    assert hash(parse("a+b")) != hash(parse("a+c")) != hash(parse("a-c"))


def test_bracket_kinds_must_match():
    for text in ("(a]", "[a)", "{a)", "(a", "a)", "max(a]"):
        with pytest.raises(ExpressionSyntaxError):
            parse(text)


# ─── What is refused, by name ─────────────────────────────────────────────────

REFUSALS = [
    ("x := 2", "assignment ':='"),
    ("x += 2", "assignment '+='"),
    ("x <=> y", "swap"),
    ("swap(x, y)", "swap"),
    ("x; y", "statement separator"),
    ("var x := 1", "variable declaration"),
    ("for (x) y", "for loop"),
    ("while (x) y", "while loop"),
    ("repeat x until (y)", "repeat loop"),
    ("switch { case x : y; }", "switch"),
    ("return [x]", "return"),
    ("x in y", "'in'"),
    ("x like y", "'like'"),
    ("x ilike y", "'ilike'"),
    ("x // comment", "comment"),
    ("x /* comment */", "comment"),
    ("x # comment", "comment"),
    ("!x", "'!'"),
    ("~{x}", "'~'"),
    ("'abc'", "string"),
    ("if (x) y; else z;", "statement"),
    ("if(x, y)", "3 arguments"),
    ("if(x, y, z, w)", "3 arguments"),
    ("time(1)", "time() takes no arguments"),
    ("max()", "at least 1 argument"),
    ("exp(1, 2)", "exp() takes 1 argument"),
    ("clamp(1, 2)", "clamp() takes 3 arguments"),
    ("delay(x)", "delay() takes 2 arguments"),
    ("exp", "without its arguments"),
    ("x and", "operand expected"),
    ("and", "operator 'and' where an operand should be"),
    ("not", "without its arguments"),
    ("true(1)", "reserved word"),
    ("x << 2", "shift operator"),
    ("x +", "operand expected"),
    ("2e", "malformed number"),
    ("2ex", "malformed number"),
    ("2e+x", "malformed number"),
    ("1e-", "malformed number"),
    ("1e3.5", "malformed number"),
    ("1.2.3", "malformed number"),
    ("x @ y", "character '@'"),
    ("", "operand expected"),
]


@pytest.mark.parametrize(("text", "why"), REFUSALS)
def test_what_is_no_rate_law_is_refused_by_name(text, why):
    with pytest.raises(ExpressionSyntaxError) as raised:
        parse(text)
    assert why in raised.value.reason, raised.value.reason
    assert 0 <= raised.value.position <= len(text)


def test_a_name_the_model_declares_is_a_symbol_not_a_keyword(probe):
    with pytest.raises(ExpressionSyntaxError):
        parse("k*and")
    tree = parse("k*and", declared={"and"})
    assert tree == Arith("*", Sym("k"), Sym("and"))
    assert to_exprtk(tree) == "k*and"
    # The operator still reads as one, spelled where no symbol can take it.
    tree = parse("(x>2) || or", declared={"or"})
    assert tree == Logic("or", Compare(">", Sym("x"), Num("2")), Sym("or"))
    assert to_exprtk(tree) == "(x>2)||or"
    assert parse(to_exprtk(tree), declared={"or"}) == tree
    # A declared name ExprTk does not reserve is multiplied as any name is.
    assert parse("k or", declared={"or"}) == Arith("*", Sym("k"), Sym("or"))
    # ... and a declared builtin's name is the model's.
    assert parse("exp", declared={"exp"}) == Sym("exp")


def test_the_engine_reads_a_declared_keyword_as_the_tree_does(tmp_path):
    net = tmp_path / "and.net"
    net.write_text(
        "begin parameters\n    1 k 3\n    2 and 2\nend parameters\n"
        "begin observables\n    1 Molecules obs A\nend observables\n"
        "begin functions\n    1 f() k*and\n    2 g() (k>2) || and\nend functions\n"
        "begin species\n    1 A() 1\nend species\n"
        "begin reactions\n    1 1 0 f #_R1\nend reactions\n"
        "begin groups\n    1 obs 1\nend groups\n"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_net(str(net))
    core = model._core if hasattr(model, "_core") else model
    before = core._eval_functions(0.0, [1.0])
    declared = set(core.param_names)
    for name, text in zip(core.function_names, core.function_expressions, strict=True):
        core.set_function_eval_expression(name, to_exprtk(parse(text, declared=declared)))
    after = core._eval_functions(0.0, [1.0])
    assert before == after == {"f": 6.0, "g": 1.0}


# ─── Table functions, delays, algebraic equations ─────────────────────────────


def test_table_functions_in_their_net_form():
    t = parse('tfun([0, 10], [0, -1.5e1], Atot(), method=>"step")')
    assert t == TableFunction(
        index=Call("Atot", ()), xs=("0", "10"), ys=("0", "-1.5e1"), method="step"
    )
    assert to_exprtk(t) == 'tfun([0,10],[0,-1.5e1],Atot(),method=>"step")'
    t = parse("tfun('drive.tfun', time)")
    assert t == TableFunction(index=Sym("time"), file="drive.tfun")
    t = parse("tfun('drive.tfun', time())")
    assert t.index == Time()
    t = parse("tfun('drive.tfun', method=>'step')")
    assert t == TableFunction(index=None, file="drive.tfun", method="step")
    assert to_exprtk(t) == "tfun('drive.tfun',method=>\"step\")"
    t = parse("(tfun('drive.tfun',time)+5)/k_scale")
    assert (
        isinstance(t, Arith)
        and isinstance(t.left, Arith)
        and isinstance(t.left.left, TableFunction)
    )
    for bad in (
        "tfun()",
        "tfun([], [], x)",
        "tfun([1, 2], [3], x)",
        "tfun([a], [1], x)",
        "tfun('f', x, y)",
    ):
        with pytest.raises(ExpressionSyntaxError):
            parse(bad)
    with pytest.raises(ValueError):
        TableFunction(index=None)


def test_a_printed_table_function_loads_as_the_original(tmp_path):
    """The .net loader reads the printed tfun(...) as it reads the text."""
    for source in (
        'tfun([0, 5, 10], [0, 2, 1], time, method=>"step") * k',
        "(tfun([0,10],[1,3],time)+5)/k",
    ):
        printed = to_exprtk(parse(source))
        values = []
        for tag, body in (("a", source), ("b", printed)):
            net = tmp_path / f"t{tag}.net"
            net.write_text(
                "begin parameters\n    1 k 2\nend parameters\n"
                "begin observables\n    1 Molecules obs A\nend observables\n"
                f"begin functions\n    1 f() {body}\nend functions\n"
                "begin species\n    1 A() 1\nend species\n"
                "begin reactions\n    1 1 0 f #_R1\nend reactions\n"
                "begin groups\n    1 obs 1\nend groups\n"
            )
            with contextlib.redirect_stderr(io.StringIO()):
                model = bngsim.Model.from_net(str(net))
            core = model._core if hasattr(model, "_core") else model
            values.append(
                [core._eval_functions(t, [1.0])["f"] for t in (0.0, 2.5, 5.0, 7.5, 10.0, 12.0)]
            )
        assert values[0] == values[1], (source, printed)


def test_delay_is_a_node_the_engine_refuses_by_name(probe):
    t = parse("delay(x, 2*tau) + k")
    assert t == Arith("+", Delay(Sym("x"), Arith("*", Num("2"), Sym("tau"))), Sym("k"))
    assert to_exprtk(t) == "delay(x,2*tau)+k"
    assert parse(to_exprtk(t)) == t
    # A model function named delay is called with no arguments, as any is.
    assert parse("delay()") == Call("delay", ())
    with pytest.raises(Exception, match="delay"):
        probe.values("delay(a, 1)")


def test_an_algebraic_equation_prints_as_its_residual():
    eq = AlgebraicEquation(parse("x + y - total"))
    assert to_exprtk(eq) == "x+y-total"
    assert AlgebraicEquation(parse("x+y-total")) == eq
    switch = AlgebraicEquation(parse("if(x > 1, x, 1) - z"))
    assert any(isinstance(n, If) for n in walk(switch.residual))


# ─── Nodes ────────────────────────────────────────────────────────────────────


def test_a_node_is_built_only_in_a_shape_the_printer_can_write():
    for make in (
        lambda: Num("-1"),
        lambda: Num("1e"),
        lambda: Num("abc"),
        lambda: Sym("a b"),
        lambda: Sym("1a"),
        lambda: Sym(""),
        lambda: Call("f-g", ()),
        lambda: Arith("**", Sym("a"), Sym("b")),
        lambda: Compare("=", Sym("a"), Sym("b")),
        lambda: Logic("&&", Sym("a"), Sym("b")),
        lambda: Func("nosuch", (Sym("a"),)),
        lambda: Func("max", ()),
        lambda: Func("exp", (Sym("a"), Sym("b"))),
        lambda: Const("pi"),
        lambda: TableFunction(index=None, file="f", xs=("1",), ys=("2",)),
    ):
        with pytest.raises((ValueError, TypeError)):
            make()
    with pytest.raises(TypeError):
        Call("f", [Sym("a")])  # type: ignore[arg-type]


def test_deep_texts_parse_print_compare_and_hash_without_recursion():
    limit = sys.getrecursionlimit()
    wide = "+".join(f"k{i}*x{i}" for i in range(20000))
    tree = parse(wide)
    assert to_exprtk(tree) == wide
    assert parse(wide) == tree and hash(parse(wide)) == hash(tree)
    assert sum(1 for _ in walk(tree)) == 4 * 20000 - 1
    nested = "x"
    for i in range(2000):
        nested = f"if(x>{i},{i},{nested})"
    tree = parse(nested)
    assert to_exprtk(tree) == nested and parse(nested) == tree
    towers = "^".join(["2"] * 2000)
    assert to_exprtk(parse(towers)) == towers
    assert sys.getrecursionlimit() == limit


def _random_tree(rng: random.Random, depth: int) -> Node:
    leaves = [
        lambda: Sym(rng.choice("abckxy")),
        lambda: Num(rng.choice(["0", "1", "2.5", "1e-3", ".5", "3."])),
        lambda: Const("_pi"),
        Time,
    ]
    if depth <= 0 or rng.random() < 0.2:
        return rng.choice(leaves)()
    kids = lambda k: tuple(_random_tree(rng, depth - 1) for _ in range(k))  # noqa: E731
    r = rng.random()
    if r < 0.12:
        return Neg(*kids(1))
    if r < 0.42:
        return Arith(rng.choice(["+", "-", "*", "/", "%", "^"]), *kids(2))
    if r < 0.54:
        return Compare(rng.choice(["<", "<=", ">", ">=", "==", "!="]), *kids(2))
    if r < 0.66:
        return Logic(rng.choice(["and", "or", "xor", "nand", "nor", "xnor", "&", "|"]), *kids(2))
    if r < 0.76:
        return If(*kids(3))
    if r < 0.86:
        return Func(rng.choice(["abs", "exp", "ln", "floor", "sign"]), kids(1))
    if r < 0.92:
        return Func(rng.choice(["max", "min", "sum"]), kids(rng.randint(1, 3)))
    return Call("f", kids(rng.randint(0, 2)))


def test_every_tree_prints_to_text_that_reads_back_as_it(probe):
    rng = random.Random(1918)
    for _ in range(3000):
        tree = _random_tree(rng, rng.randint(1, 6))
        printed = to_exprtk(tree)
        assert parse(printed) == tree, printed
        assert to_exprtk(parse(printed)) == printed
    # And what ExprTk is given of such a tree compiles.
    for _ in range(300):
        tree = _random_tree(rng, 4)
        if scalar_names(tree) is not None and scalar_names(tree) <= set(probe.names):
            assert probe.accepts(to_exprtk(tree)), to_exprtk(tree)


# ─── A generator's texts against ExprTk ───────────────────────────────────────


def _random_text(rng: random.Random, depth: int) -> str:
    names = ["a", "b", "k", "x()", "time()", "_pi", "true"]
    nums = ["0", "1", "2", "0.5", "1e-3", ".5", "2.", "1.5e2", "1E+1"]
    ops = [
        "+",
        "-",
        "*",
        "/",
        "%",
        "^",
        "<",
        "<=",
        ">",
        ">=",
        "==",
        "!=",
        "=",
        "<>",
        "&&",
        "||",
        "&",
        "|",
    ]
    words = ["and", "or", "xor", "nand", "nor", "xnor"]
    ws = lambda: rng.choice(["", "", " "])  # noqa: E731
    r = rng.random()
    if depth <= 0 or r < 0.25:
        return rng.choice(names + nums)
    sub = lambda: _random_text(rng, depth - 1)  # noqa: E731
    if r < 0.5:
        return sub() + ws() + rng.choice(ops) + ws() + sub()
    if r < 0.56:
        return sub() + " " + rng.choice(words) + " " + sub()
    if r < 0.66:
        return rng.choice(["-", "+", "- -", "--", "-+", "+-"]) + ws() + sub()
    if r < 0.74:
        o, c = rng.choice([("(", ")"), ("[", "]"), ("{", "}")])
        return o + sub() + c
    if r < 0.8:
        return f"if({sub()},{sub()},{sub()})"
    if r < 0.86:
        return rng.choice(["abs", "exp", "floor", "sign", "rint", "not"]) + f"({sub()})"
    if r < 0.9:
        return (
            rng.choice(["max", "min", "avg"])
            + "("
            + ",".join(sub() for _ in range(rng.randint(1, 3)))
            + ")"
        )
    if r < 0.95:
        return f"({sub()} ? {sub()} : {sub()})"
    left = rng.choice(nums + ["(" + sub() + ")"])
    return left + rng.choice(["", " "]) + rng.choice(["k", "(" + sub() + ")"])


def test_generated_texts_read_as_exprtk_reads_them(probe):
    """Where ExprTk takes a text, the tree takes it too, and ExprTk gives the
    printed tree the same double. The tree takes a few sign runs ExprTk's
    sequence check refuses (``- --+ -k``); it never refuses one ExprTk takes."""
    rng = random.Random(2026)
    checked = 0
    for _ in range(1500):
        text = _random_text(rng, rng.randint(1, 5))
        exprtk_takes = probe.accepts(text)
        try:
            tree = parse(text)
        except ExpressionSyntaxError as e:
            assert not exprtk_takes, (text, e.reason)
            continue
        printed = to_exprtk(tree)
        assert parse(printed) == tree
        if exprtk_takes:
            assert probe.agree(text, printed), (text, printed)
            checked += 1
        else:
            assert re.search(r"[-+]\s*[-+]", text), text
    assert checked > 1200


# ─── The tables against the engine ────────────────────────────────────────────


def _exprtk_base_functions() -> set[str]:
    header = (REPO / "third_party" / "exprtk" / "exprtk.hpp").read_text()
    block = re.search(
        r"static const std::string base_function_list\[\] =\s*\{(.*?)\};", header, re.S
    )
    assert block, "exprtk.hpp's base_function_list moved"
    return set(re.findall(r'"(\w+)"', block.group(1)))


def _engine_functions() -> set[str]:
    source = (REPO / "src" / "expression.cpp").read_text()
    return set(re.findall(r'symbol_table\.add_(?:reserved_)?function\("(\w+)"', source))


def test_the_function_table_is_exprtks_and_the_engines():
    # like takes strings and swap assigns; time() is its own node; not is
    # ExprTk's reserved word, parsed as a function.
    expected = (
        (_exprtk_base_functions() - {"like", "swap"}) | (_engine_functions() - {"time"}) | {"not"}
    )
    assert set(BUILTIN_FUNCTIONS) == expected


@pytest.mark.parametrize("name", sorted(BUILTIN_FUNCTIONS))
def test_the_engine_takes_each_function_at_its_arity_and_refuses_it_past_it(probe, name):
    least, most = BUILTIN_FUNCTIONS[name]
    args = ["0.5", "2", "3", "4"]
    assert probe.accepts(f"{name}({','.join(args[:least])})"), name
    if most is not None:
        assert not probe.accepts(f"{name}({','.join(args[: most + 1])})"), name
    else:
        assert probe.accepts(f"{name}({','.join(args[: least + 3])})"), name


@pytest.mark.parametrize("name", sorted(CONSTANTS))
def test_each_constant_is_the_engines_value(probe, name):
    assert all(v == CONSTANTS[name] for v in probe.values(name))
    assert Const(name).value == CONSTANTS[name]


# ─── The expression tests' own strings ────────────────────────────────────────

# Files whose module-level tables are rate-law text the backends are tested
# on (#579, #464, #734, #1499, #1212, #1495, #573, #556, #565, and the logic
# tests). Every string in those tables the tree reads, and ExprTk takes, is
# compared; a string that is no expression (a name, a message) is skipped. The
# floors are about nine tenths of what each file held when this was written
# (693 strings in all), so the harvest cannot fall to nothing unnoticed.
EXPRESSION_TABLES = {
    "test_expression_backend_equivalence.py": 125,
    "test_emitter_target_acceptance.py": 63,
    "test_model_path_codegen_gaps.py": 44,
    "test_sbml_writer_relational_grouping.py": 53,
    "test_codegen_exprtk_functions.py": 160,
    "test_codegen_comparison_is_a_double.py": 38,
    "test_codegen_signed_exponent.py": 30,
    "test_codegen_nary_minmax.py": 40,
    "test_jax_unmapped_functions.py": 36,
    "test_boolean_used_as_number.py": 8,
    "test_condition_compared_to_one.py": 11,
    "test_logical_ops_beside_or_and_symbols.py": 14,
}


def _module_level_strings(path: Path) -> list[str]:
    """Every string in a module-level table or a test's parametrize list."""
    tree = ast.parse(path.read_text())
    roots: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            roots.append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            roots += node.decorator_list
    out: list[str] = []
    for root in roots:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                out.append(sub.value)
    return out


@pytest.mark.parametrize(("filename", "floor"), sorted(EXPRESSION_TABLES.items()))
def test_every_expression_in_the_expression_tests_reads_back(tmp_path, filename, floor):
    trees = {}
    for text in _module_level_strings(TESTS / filename):
        try:
            tree = parse(text)
        except ExpressionSyntaxError:
            continue
        printed = to_exprtk(tree)
        assert parse(printed) == tree and to_exprtk(parse(printed)) == printed, text
        if scalar_names(tree) is not None:
            trees[text] = (tree, printed)
    names = set().union(*(scalar_names(t) for t, _ in trees.values()))
    probe = Probe(tmp_path, names)
    checked = 0
    for text, (_, printed) in trees.items():
        if not probe.accepts(text):
            continue
        assert probe.agree(text, printed), (text, printed)
        checked += 1
    assert checked >= floor, f"{filename}: {checked} expressions checked"


# ─── The repository's models ──────────────────────────────────────────────────


@functools.cache
def _roundtrip_module():
    path = REPO / "parity_checks" / "expr_tree" / "roundtrip.py"
    spec = importlib.util.spec_from_file_location("expr_tree_roundtrip", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


_MODEL_DIRS = (
    "tests/data",
    "benchmarks/models/net",
    "parity_checks/fd_sens/models",
    "python/bngsim/examples/models",
)
_MODELS = sorted(
    str(p.relative_to(REPO))
    for d in _MODEL_DIRS
    for pattern in ("*.net", "*.xml")
    for p in (REPO / d).rglob(pattern)
    if "discontinuity" not in p.parts
)


def test_the_corpus_here_is_large_enough_to_mean_something():
    assert sum(p.endswith(".net") for p in _MODELS) >= 150
    assert sum(p.endswith(".xml") for p in _MODELS) >= 100


@pytest.mark.parametrize("model", _MODELS)
def test_every_expression_of_every_model_here_reads_back_to_the_same_values(model):
    row = _roundtrip_module().check_one(REPO / model, seed=0)
    assert not row["problems"], row["problems"]
    if "load_error" in row:
        return  # a model the engine refuses: nothing to compare
    assert not row["refused"], row["refused"]
    assert not row["swap_failures"], row["swap_failures"]
    assert not row["value_differences"], row["value_differences"]
    assert row["n_swapped"] == row["n_functions"]
