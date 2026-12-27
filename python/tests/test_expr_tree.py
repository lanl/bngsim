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
import math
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _net_corpus  # noqa: E402

# The source checkout, through the rig as _net_corpus finds it (#578): under
# run_tests.sh this file runs from a copy in a temporary directory.
REPO = _net_corpus.ROOT
TESTS = REPO / "python" / "tests"


# ─── An ExprTk probe: the engine evaluating text ──────────────────────────────


@pytest.fixture(autouse=True)
def _engines_own_reading():
    """ExprTk reads every text these tests hand the engine through the
    engine's own reading, as it did when they were written: since #1921 the
    interpreter compiles the tree's print, and the tree held to its own print
    would prove less. test_interpreter_reads_the_tree.py holds that print to
    this reading."""
    from bngsim import _bngsim_core

    was = _bngsim_core._print_through_tree(False)
    yield
    _bngsim_core._print_through_tree(was)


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

    def refusal(self, text: str) -> str | None:
        """What the engine says refusing ``text``, or None where it takes it."""
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                self.core.set_function_eval_expression("zz_f0", text)
            except Exception as e:  # noqa: BLE001 - a refusal is the answer
                return str(e)
        return None

    def accepts(self, text: str) -> bool:
        return self.refusal(text) is None

    def values(self, text: str, slot: str = "zz_f0") -> list[float | None]:
        """The text's value at each point; None where the engine refuses to
        evaluate it there (mratio outside the region it vouches for)."""
        self.core.set_function_eval_expression(slot, text)
        out: list[float | None] = []
        for t, draws in _POINT_VALUES:
            for i, name in enumerate(self.names):
                self.core.set_param(name, draws[i % len(draws)] * (1 + i // len(draws)))
            try:
                out.append(self.core._eval_functions(t, [1.0])[slot])
            except RuntimeError:
                out.append(None)
        return out

    def agree(self, raw: str, printed: str) -> bool:
        a = self.values(raw, "zz_f0")
        b = self.values(printed, "zz_f1")
        return all(
            (x is None and y is None) or (x is not None and y is not None and same_double(x, y))
            for x, y in zip(a, b, strict=True)
        )

    def reads_as(self, raw: str, tree: Node) -> bool:
        """Whether ExprTk gives ``raw`` the values it gives both prints of
        ``tree``: the printer's, and the one with every operator bracketed,
        whose shape does not rest on the precedence table the parser and the
        printer share."""
        return self.agree(raw, to_exprtk(tree)) and self.agree(
            raw, to_exprtk(tree, bracket_all=True)
        )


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
    ("a nor b and c", "a nor (b&&c)"),
    ("a xnor b and c", "a xnor (b&&c)"),
    ("a nand b or c", "(a nand b)||c"),
    ("a | b and c", "a|(b&&c)"),
    ("a & b or c", "(a&b)||c"),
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
    ("2^+a*b", "2^a*b"),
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
    # The joiner compares token types, and '=' and '==' are one type.
    ("a < == b", "a<=b"),
    ("a > == b", "a>=b"),
    ("a ! == b", "a!=b"),
    ("a===b", "a==b"),
    ("a = == b", "a==b"),
    ("a\bb", "a*b"),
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
    # After a word operator, a bracket is a group, not a call's.
    ("a and (b)(c)", "a&&b*c"),
    ("a or (b)(c)", "a||b*c"),
    ("a xor (b)[c]", "a xor b*c"),
    ("a nand ((b))(c)", "a nand b*c"),
    ("(a+b)(a-b)", "(a+b)*(a-b)"),
    ("3/2b", "3/2*b"),
    ("2 sin(a)", "2*sin(a)"),
    ("2 and 3", "2&&3"),
    # A symbol before a bracket is a product (post_variable_process), but
    # 'b()' is the symbol, the engine dropping the brackets.
    ("b(k)", "b*k"),
    ("2^k(3)", "2^k*3"),
    ("a/k(_pi)", "a/k*_pi"),
    ("-k(b)^2", "-k*b^2"),
    ("k (3)", "k*3"),
    ("k(3)(2)", "k*3*2"),
    ("k[3]", "k*3"),
    ("k{a+b}", "k*(a+b)"),
    ("b()(k)", "b()*k"),
    ("b() (k)", "b()*k"),
    ("_pi(2)", "_pi*2"),
    ("3._pi", "3.*_pi"),
    ("_pi()", "_pi"),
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


# The probe's parameters: the generator's and the random trees' names, and
# every name a reading reads.
PROBE_NAMES = frozenset("abckxy") | {"f", "t", "on", "D", "k0", "k1", "s1", "t_0", "t_end"}
S = PROBE_NAMES  # the model's symbols, which the engine reads a text by


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> Probe:
    for text, _ in READINGS:
        found = scalar_names(parse(text, symbols=S))
        assert found is not None and found <= S, (text, found)
    return Probe(tmp_path_factory.mktemp("probe"), set(PROBE_NAMES))


@pytest.mark.parametrize(("text", "printed"), READINGS)
def test_the_tree_reads_text_as_exprtk_does(probe, text, printed):
    tree = parse(text, symbols=S)
    assert to_exprtk(tree) == printed
    assert parse(printed, symbols=S) == tree
    assert hash(parse(printed, symbols=S)) == hash(tree)
    assert to_exprtk(parse(printed, symbols=S)) == printed
    assert parse(to_exprtk(tree, bracket_all=True), symbols=S) == tree
    # ExprTk takes the text and both prints, and evaluates them to the same
    # double at every point.
    assert probe.reads_as(text, tree), (text, printed, probe.values(text), probe.values(printed))


def test_trees_are_the_shapes_exprtk_builds():
    a, b, c, k = Sym("a"), Sym("b"), Sym("c"), Sym("k")
    assert parse("-a^2") == Neg(Arith("^", a, Num("2")))
    assert parse("2^3^2") == Arith("^", Num("2"), Arith("^", Num("3"), Num("2")))
    assert parse("a-b-c") == Arith("-", Arith("-", a, b), c)
    assert parse("a%b*c") == Arith("*", Arith("%", a, b), c)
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
    # A symbol before a bracket is a product at '*''s level, where without the
    # model's symbols it is a call.
    assert parse("2^k(3)", symbols={"k"}) == Arith("*", Arith("^", Num("2"), k), Num("3"))
    assert parse("2^k(3)") == Arith("^", Num("2"), Call("k", (Num("3"),)))
    assert parse("k()", symbols={"k"}) == Call("k", ())
    # time() is the clock, in a model with a symbol named time as in any (#776).
    assert parse("time()+time", symbols={"time"}) == Arith("+", Time(), Sym("time"))
    assert parse("time()k", symbols={"time", "k"}) == Arith("*", Time(), k)
    # An empty call that is not a symbol's: the engine keeps its brackets and
    # multiplies; without the symbols it may be a symbol's, and is refused.
    assert parse("f()2", symbols={"k"}) == Arith("*", Call("f", ()), Num("2"))
    assert parse("f()2", symbols=set()) == Arith("*", Call("f", ()), Num("2"))
    for text, symbols in (("f()2", None), ("k()2", {"k"}), ("k()x", {"k"})):
        with pytest.raises(ExpressionSyntaxError, match="written against an empty call"):
            parse(text, symbols=symbols)
    # A symbol named tfun is a symbol; tfun(...) is a table function otherwise.
    assert parse("tfun(3)", symbols={"tfun"}) == Arith("*", Sym("tfun"), Num("3"))
    assert parse("tfun()", symbols={"tfun"}) == Call("tfun", ())
    assert parse("tfun('f', tfun())") == TableFunction(index=Call("tfun", ()), file="f")


def test_walk_goes_parents_first_left_to_right():
    order = [to_exprtk(n) for n in walk(parse("a+b*c-f(x,2)"))]
    assert order == ["a+b*c-f(x,2)", "a+b*c", "a", "b*c", "b", "c", "f(x,2)", "x", "2"]


def test_different_trees_hash_apart():
    trees = {parse(text, symbols=S) for text, _ in READINGS}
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
    # The engine's own refusals (expression.cpp).
    ("sin(a)(b)", "bracket right after the call to sin"),
    ("sin(a) [b]", "bracket right after the call to sin"),
    ("max(a,b){k}", "bracket right after the call to max"),
    ("time()(b)", "bracket right after the call to time"),
    ("if(a,b,c)(k)", "bracket right after the call to if"),
    ("f(x)(y)", "bracket right after the call to f"),
    ("f()(y)", "bracket right after the call to f"),
    ("2_pi", "name starting with '_'"),
    (".5_pi", "name starting with '_'"),
    ("x()k", "written against an empty call"),
    ("x()2", "written against an empty call"),
    ("_pi(", "operand expected"),
]


@pytest.mark.parametrize(("text", "why"), REFUSALS)
def test_what_is_no_rate_law_is_refused_by_name(text, why):
    with pytest.raises(ExpressionSyntaxError) as raised:
        parse(text)
    assert why in raised.value.reason, raised.value.reason
    assert 0 <= raised.value.position <= len(text)


SYMBOL_REFUSALS = [
    # A symbol ExprTk reserves, called: the engine refuses to rename it.
    ("exp(a)", {"exp", "a"}, "model's symbol 'exp' called"),
    ("and(a)", {"and", "a"}, "model's symbol 'and' called"),
    ("max(a, a)", {"max", "a"}, "model's symbol 'max' called"),
    ("if(a, a, a)", {"if", "a"}, "model's symbol 'if' called"),
    # A symbol's brackets kept, read as a product with what they hold.
    ("x( )", {"x"}, "operand expected"),
    ("x ()", {"x"}, "operand expected"),
    ("2x()", {"x"}, "operand expected"),
    ("k(3, 2)", {"k"}, "')' expected"),
    # The names bngsim's constants are registered under are reserved too.
    ("u_h(3)", {"u_h"}, "model's symbol 'u_h' called"),
    # time() is the clock's call, which the engine never drops.
    ("time()(b)", {"time", "b"}, "bracket right after the call to time"),
]


@pytest.mark.parametrize(("text", "symbols", "why"), SYMBOL_REFUSALS)
def test_what_the_engine_refuses_of_a_symbol_is_refused(probe, text, symbols, why):
    with pytest.raises(ExpressionSyntaxError) as raised:
        parse(text, symbols=symbols)
    assert why in raised.value.reason, raised.value.reason


@pytest.mark.parametrize(
    "text", [text for text, symbols, _why in SYMBOL_REFUSALS if symbols <= {"x", "k", "a"}]
)
def test_the_engine_refuses_them_too(probe, text):
    assert not probe.accepts(text)


def test_a_symbol_of_the_model_is_a_symbol_not_a_keyword():
    with pytest.raises(ExpressionSyntaxError):
        parse("k*and")
    tree = parse("k*and", symbols={"and"})
    assert tree == Arith("*", Sym("k"), Sym("and"))
    assert to_exprtk(tree) == "k*and"
    # The operator still reads as one, spelled where no symbol can take it.
    tree = parse("(x>2) || or", symbols={"or"})
    assert tree == Logic("or", Compare(">", Sym("x"), Num("2")), Sym("or"))
    assert to_exprtk(tree) == "(x>2)||or"
    assert parse(to_exprtk(tree), symbols={"or"}) == tree
    # A symbol ExprTk reserves is multiplied as any name is, and is the model's.
    assert parse("k or", symbols={"or"}) == Arith("*", Sym("k"), Sym("or"))
    assert parse("exp", symbols={"exp"}) == Sym("exp")
    assert parse("exp()", symbols={"exp"}) == Call("exp", ())
    assert parse("true", symbols={"true"}) == Sym("true")
    # The engine's constants are the constants, whatever a model declares.
    assert parse("_pi", symbols={"_pi"}) == Const("_pi")


def test_the_engine_reads_symbols_as_the_tree_does(tmp_path):
    net = tmp_path / "and.net"
    net.write_text(
        "begin parameters\n    1 k 3\n    2 and 2\n    3 exp 5\n    4 time 7\nend parameters\n"
        "begin observables\n    1 Molecules obs A\nend observables\n"
        "begin functions\n    1 f() k*and\n    2 g() (k>2) || and\n"
        "    3 h() exp()*k(2)\n    4 u() time()+time\nend functions\n"
        "begin species\n    1 A() 1\nend species\n"
        "begin reactions\n    1 1 0 f #_R1\nend reactions\n"
        "begin groups\n    1 obs 1\nend groups\n"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_net(str(net))
    core = model._core if hasattr(model, "_core") else model
    before = core._eval_functions(0.5, [1.0])
    symbols = set(core.param_names) | set(core.function_names) | set(core.observable_names)
    for bracket_all in (False, True):
        for name, text in zip(core.function_names, core.function_expressions, strict=True):
            tree = parse(text, symbols=symbols)
            core.set_function_eval_expression(name, to_exprtk(tree, bracket_all=bracket_all))
        assert core._eval_functions(0.5, [1.0]) == before
    assert before == {"f": 6.0, "g": 1.0, "h": 30.0, "u": 7.5}
    # A symbol named tfun, as the engine reads text the .net loader did not
    # rewrite.
    net = tmp_path / "tfun.net"
    net.write_text(
        "begin parameters\n    1 tfun 4\nend parameters\n"
        "begin observables\n    1 Molecules obs A\nend observables\n"
        "begin functions\n    1 f() 0\nend functions\n"
        "begin species\n    1 A() 1\nend species\n"
        "begin reactions\n    1 1 0 f #_R1\nend reactions\n"
        "begin groups\n    1 obs 1\nend groups\n"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_net(str(net))
    core = model._core if hasattr(model, "_core") else model
    for text, value in (("tfun(3)", 12.0), ("tfun()+1", 5.0)):
        core.set_function_eval_expression("f", text)
        assert core._eval_functions(0.0, [1.0])["f"] == value
        core.set_function_eval_expression("f", to_exprtk(parse(text, symbols={"tfun"})))
        assert core._eval_functions(0.0, [1.0])["f"] == value


@pytest.mark.parametrize(
    ("text", "tree", "value"),
    [
        # The engine renames a symbol it registers under another key only at
        # a word boundary, so against a number's digit ExprTk reads its own
        # word: the clock, a constant's key, or a built-in function called.
        ("2time", Arith("*", Num("2"), Time()), 2 * 0.7),
        ("2.5time/3", Arith("/", Arith("*", Num("2.5"), Time()), Num("3")), 2.5 * 0.7 / 3),
        ("2u_pi", Arith("*", Num("2"), Const("_pi")), 2 * math.pi),
        ("2u_pi(k)", Arith("*", Arith("*", Num("2"), Const("_pi")), Sym("k")), 2 * math.pi * 0.25),
        ("2sin(k)", Arith("*", Num("2"), Func("sin", (Sym("k"),))), 2 * math.sin(0.25)),
        # Past a boundary it is the model's symbol.
        ("2 time", Arith("*", Num("2"), Sym("time")), 3.0),
        ("2*u_pi", Arith("*", Num("2"), Sym("u_pi")), 2.5),
        ("(2)sin", Arith("*", Num("2"), Sym("sin")), 1.0),
        # A name the engine does not rename is the symbol either way.
        ("2k", Arith("*", Num("2"), Sym("k")), 0.5),
    ],
)
def test_a_renamed_symbol_against_a_number_is_exprtks_word(tmp_path, text, tree, value):
    symbols = {"time", "u_pi", "sin", "true", "const", "ln", "k"}
    assert parse(text, symbols=symbols) == tree
    assert _engine_value(tmp_path, text) == pytest.approx(value, rel=1e-15)
    # The interpreter, reading the tree's print, gives the same double.
    from bngsim import _bngsim_core

    was = _bngsim_core._print_through_tree(True)
    try:
        assert same_double(_engine_value(tmp_path, text), _engine_value_of_engine(tmp_path, text))
    finally:
        _bngsim_core._print_through_tree(was)


def _engine_value_of_engine(tmp_path: Path, text: str) -> float:
    from bngsim import _bngsim_core

    was = _bngsim_core._print_through_tree(False)
    try:
        return _engine_value(tmp_path, text)
    finally:
        _bngsim_core._print_through_tree(was)


@pytest.mark.parametrize("text", ["2sin", "2true", "2const", "2ln", "2.5true/3", "2u_pi()"])
def test_a_renamed_symbol_against_a_number_with_no_place_there_is_refused(tmp_path, text):
    """ExprTk refuses each, reading its own word where the model's symbol was
    written: a function with no arguments, a constant, a keyword."""
    symbols = {"time", "u_pi", "sin", "true", "const", "ln", "k"}
    with pytest.raises(ExpressionSyntaxError):
        parse(text, symbols=symbols)
    with pytest.raises(bngsim.ModelError):
        _engine_value(tmp_path, text)


def _engine_value(tmp_path: Path, text: str) -> float:
    """``text``'s value as the engine reads it, in a model whose parameters
    are time, u_pi, sin, true, const, ln and k, at t = 0.7."""
    net = tmp_path / "renamed.net"
    params = "".join(
        f"    {i + 1} {n} {v}\n"
        for i, (n, v) in enumerate(
            [("time", 1.5), ("u_pi", 1.25), ("sin", 0.5), ("true", 3), ("const", 5), ("ln", 7)]
            + [("k", 0.25)]
        )
    )
    net.write_text(
        f"begin parameters\n{params}end parameters\n"
        "begin species\n    1 A() 1\nend species\n"
        "begin reactions\n    1 1 0 k #_R1\nend reactions\n"
        f"begin functions\n    1 f() {text}\nend functions\n"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        core = bngsim.Model.from_net(str(net))._core
    return core._eval_functions(0.7, [1.0])["f"]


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
    why = probe.refusal("delay(a, 1)")
    assert why is not None and "Undefined symbol: 'delay'" in why, why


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
        lambda: Call("time", ()),
        lambda: Call("tfun", (Sym("a"),)),
        lambda: Call("if", (Sym("a"), Sym("b"), Sym("c"))),
        lambda: Call("max", (Sym("a"),)),
        lambda: Call("delay", (Sym("a"), Sym("b"))),
        lambda: Arith("**", Sym("a"), Sym("b")),
        lambda: Compare("=", Sym("a"), Sym("b")),
        lambda: Logic("&&", Sym("a"), Sym("b")),
        lambda: Func("nosuch", (Sym("a"),)),
        lambda: Func("max", ()),
        lambda: Func("exp", (Sym("a"), Sym("b"))),
        lambda: Const("pi"),
        lambda: TableFunction(index=None, file="f", xs=("1",), ys=("2",)),
        lambda: TableFunction(index=None, xs=("1", "x"), ys=("2", "3")),
        lambda: TableFunction(index=None, xs=("+1",), ys=("2",)),
        lambda: TableFunction(index=None, file="a'b\"c"),
        lambda: TableFunction(index=None, file="f", method="a'b\"c"),
        lambda: TableFunction(index=Num("1"), file="f"),
        lambda: TableFunction(index=Call("f", (Sym("a"),)), file="f"),
    ):
        with pytest.raises((ValueError, TypeError)):
            make()
    with pytest.raises(TypeError):
        Call("f", [Sym("a")])  # type: ignore[arg-type]
    # What a call may hold, it prints so that it reads back.
    for tree in (Call("max", ()), Call("delay", ()), Call("if", ()), Call("exp", ())):
        assert parse(to_exprtk(tree), symbols={tree.name}) == tree
    t = TableFunction(index=Time(), file="it's.tfun", method='"step"'[1:-1])
    assert parse(to_exprtk(t)) == t


def test_deep_texts_parse_print_compare_and_hash_without_recursion():
    limit = sys.getrecursionlimit()
    wide = "+".join(f"k{i}*x{i}" for i in range(20000))
    tree = parse(wide)
    assert to_exprtk(tree) == wide
    assert parse(wide) == tree and hash(parse(wide)) == hash(tree)
    assert sum(1 for _ in walk(tree)) == 4 * 20000 - 1
    nested = "x"
    for i in range(5000):
        nested = f"if(x>{i},{i},{nested})"
    tree = parse(nested)
    assert to_exprtk(tree) == nested and parse(nested) == tree

    # Inside an operator, a call, a ternary and a bracket, called from deep in
    # a stack of its own.
    def deep(n: int) -> Node:
        if n:
            return deep(n - 1)
        return parse("a and b<k*max(" + nested + ") ? (((" + nested + "))) : -" + nested)

    frame, depth = sys._getframe(), 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    deep(sys.getrecursionlimit() - depth - 20)
    towers = "^".join(["2"] * 5000)
    assert to_exprtk(parse(towers)) == towers
    signs = "-" * 4999 + "x"
    assert parse(signs) == parse("-x")
    assert sys.getrecursionlimit() == limit


_RESERVED_SYMBOLS = ["and", "or", "exp", "max", "true", "if", "not", "time", "delay", "tfun"]


def _random_tree(rng: random.Random, depth: int) -> Node:
    leaves = [
        lambda: Sym(rng.choice("abckxy")),
        lambda: Sym(rng.choice(_RESERVED_SYMBOLS)),
        lambda: Num(rng.choice(["0", "1", "2.5", "1e-3", ".5", "3."])),
        lambda: Const("_pi"),
        Time,
        lambda: Call("f", ()),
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
    return Call("g", kids(rng.randint(1, 2)))


def _symbols_for(tree: Node) -> frozenset[str] | None:
    """What to_exprtk's docstring asks parse() to be given for ``tree``: its
    symbols ExprTk reserves, where none is a name the tree calls or writes as
    an operator; None where one is."""
    reserved = {n.name for n in walk(tree) if isinstance(n, Sym) and n.name in _RESERVED_SYMBOLS}
    used = {n.name for n in walk(tree) if isinstance(n, (Func, Call))}
    used |= {"if" for n in walk(tree) if isinstance(n, If)}
    used |= {n.op for n in walk(tree) if isinstance(n, Logic)}
    used |= {"true" for n in walk(tree) if isinstance(n, Const) and n.name == "true"}
    return None if reserved & used else frozenset(reserved)


def test_every_tree_prints_to_text_that_reads_back_as_it(probe):
    rng = random.Random(1918)
    read = 0
    for _ in range(3000):
        tree = _random_tree(rng, rng.randint(1, 6))
        symbols = _symbols_for(tree)
        if symbols is None:
            continue
        for printed in (to_exprtk(tree), to_exprtk(tree, bracket_all=True)):
            assert parse(printed, symbols=symbols) == tree, printed
            assert to_exprtk(parse(printed, symbols=symbols)) == to_exprtk(tree)
        read += 1
    assert read > 2000
    # What ExprTk is given of such a tree compiles, and the two prints of it,
    # read by ExprTk, are the same doubles.
    checked = 0
    while checked < 400:
        tree = _random_tree(rng, 4)
        names = scalar_names(tree)
        if names is None or not names <= set(probe.names):
            continue
        printed = to_exprtk(tree)
        assert probe.accepts(printed), printed
        assert probe.agree(printed, to_exprtk(tree, bracket_all=True)), printed
        checked += 1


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
    if r < 0.85:
        return rng.choice(["abs", "exp", "floor", "sign", "rint", "not"]) + f"({sub()})"
    if r < 0.88:
        return (
            rng.choice(["max", "min", "avg"])
            + "("
            + ",".join(sub() for _ in range(rng.randint(1, 3)))
            + ")"
        )
    if r < 0.92:
        # A symbol before a bracket: a product.
        o, c = rng.choice([("(", ")"), ("[", "]"), ("{", "}")])
        return rng.choice(["k", "a", "b"]) + rng.choice(["", " "]) + o + sub() + c
    if r < 0.96:
        return f"({sub()} ? {sub()} : {sub()})"
    left = rng.choice(nums + ["(" + sub() + ")"])
    return left + rng.choice(["", " "]) + rng.choice(["k", "(" + sub() + ")"])


def _refused_for_a_documented_reason(text: str, why: str) -> bool:
    """ExprTk refuses a few texts the tree reads, as the design page lists:
    a run of signs its sequence check refuses, and a literal past its range."""
    if "ERR008 - Invalid token sequence" in why:
        return re.search(r"[-+]\s*[-+]", text) is not None
    if "ERR006 - Invalid numeric token" in why:
        return re.search(r"[eE][+]?[0-9]{3,}", text) is not None
    return False


def test_generated_texts_read_as_exprtk_reads_them(probe):
    """Where ExprTk takes a text, the tree takes it too, and ExprTk gives both
    prints of the tree the same double. The tree takes a few runs of signs
    ExprTk's sequence check refuses (``a+++b``); it never refuses one ExprTk
    takes. Three seeds, so that no one draw stands for the generator."""
    checked = 0
    for seed in (2026, 0, 7):
        rng = random.Random(seed)
        for _ in range(700):
            text = _random_text(rng, rng.randint(1, 5))
            why = probe.refusal(text)
            try:
                tree = parse(text, symbols=S)
            except ExpressionSyntaxError as e:
                assert why is not None, (seed, text, e.reason)
                continue
            assert parse(to_exprtk(tree), symbols=S) == tree
            if why is None:
                assert probe.reads_as(text, tree), (seed, text, to_exprtk(tree))
                checked += 1
            else:
                assert _refused_for_a_documented_reason(text, why), (seed, text, why)
    assert checked > 1700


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
# tests). Every string in those tables that holds an operator or a call, that
# the tree reads, and that ExprTk takes, is compared; a name, a number or a
# message is skipped. The floors are about nine tenths of what each file held
# when this was written (528 different strings in all), so the harvest cannot fall to
# nothing unnoticed.
EXPRESSION_TABLES = {
    "test_expression_backend_equivalence.py": 112,
    "test_emitter_target_acceptance.py": 22,
    "test_model_path_codegen_gaps.py": 29,
    "test_sbml_writer_relational_grouping.py": 28,
    "test_codegen_exprtk_functions.py": 123,
    "test_codegen_comparison_is_a_double.py": 41,
    "test_codegen_signed_exponent.py": 40,
    # 29 since #1919: its expected outputs are C now, which ExprTk does not read
    "test_codegen_nary_minmax.py": 29,
    "test_jax_unmapped_functions.py": 26,
    "test_boolean_used_as_number.py": 5,
    "test_condition_compared_to_one.py": 7,
    "test_logical_ops_beside_or_and_symbols.py": 4,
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


def _an_expression(text: str) -> bool:
    """A string with an operator or a call in it, and not words alone: a
    name, a number, a test's id or a message is not a rate law to compare."""
    return re.search(r"[-+*/%^<>=!&|(\[{?]", text) is not None


@pytest.mark.parametrize(("filename", "floor"), sorted(EXPRESSION_TABLES.items()))
def test_every_expression_in_the_expression_tests_reads_back(tmp_path, filename, floor):
    texts = []
    names: set[str] = set()
    for text in dict.fromkeys(_module_level_strings(TESTS / filename)):
        if not _an_expression(text):
            continue
        try:
            found = scalar_names(parse(text))
        except ExpressionSyntaxError:
            continue
        if found is not None:
            texts.append(text)
            names |= found
    # Read again as the engine will, with the probe's names as the model's.
    probe = Probe(tmp_path, names)
    checked = 0
    for text in texts:
        try:
            tree = parse(text, symbols=names)
        except ExpressionSyntaxError:
            assert not probe.accepts(text), text
            continue
        for printed in (to_exprtk(tree), to_exprtk(tree, bracket_all=True)):
            assert parse(printed, symbols=names) == tree, text
        if not probe.accepts(text):
            continue
        assert probe.reads_as(text, tree), (text, to_exprtk(tree))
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


def _is_sbml(path: Path) -> bool:
    """SBML, not the BioNetGen XML NFsim reads, whose root is also <sbml>."""
    data = path.read_bytes()
    return b"<sbml" in data and b"ListOfMoleculeTypes" not in data


# The .net files are the shared corpus every reader sweep runs over, the ones
# git tracks (_net_corpus: CI has those alone); the SBML, the models tests/data
# and the examples hold.
_NETS = [p for p in _net_corpus.TRACKED if "discontinuity" not in p.parts]
_SBML = [
    *filter(_is_sbml, (REPO / "tests" / "data").rglob("*.xml")),
    *(REPO / "python" / "bngsim" / "examples" / "models").glob("*.sbml"),
]
_MODELS = sorted(str(p.relative_to(REPO)) for p in [*_NETS, *_SBML])


def test_the_corpus_here_is_large_enough_to_mean_something():
    assert sum(p.endswith(".net") for p in _MODELS) >= 150
    assert sum(not p.endswith(".net") for p in _MODELS) >= 20


@pytest.mark.parametrize("model", _MODELS)
def test_every_expression_of_every_model_here_reads_back_to_the_same_values(model):
    row = _roundtrip_module().check_one(REPO / model, seed=0)
    assert not row["problems"], row["problems"]
    # Every model here loads, so every one is compared.
    assert "load_error" not in row, row["load_error"]
    assert not row["refused"], row["refused"]
    assert not row["swap_failures"], row["swap_failures"]
    assert not row["value_differences"], row["value_differences"]
    assert row["n_swapped"] == row["n_functions"]
    assert row["n_values"] == 2 * row["n_points"] * row["n_functions"]


def test_a_net_text_the_loader_rewrites_is_a_problem_if_the_tree_reads_it(monkeypatch):
    # BNG2.pl's **, !, ~ and ~= reach the tree only once the loader has rewritten
    # them. The tree refuses every one the file writes, and a tree that read them
    # would be reported.
    import bngsim._expr_tree as tree

    path = REPO / "tests" / "data" / "bng2_operators" / "engine.net"
    row = _roundtrip_module().check_one(path, seed=0)
    assert row["counts"]["net, BNG2.pl operator"] == 6
    assert not row["problems"]

    real = tree.parse
    monkeypatch.setattr(
        tree, "parse", lambda text, symbols=None: real(text.replace("**", "*"), symbols=symbols)
    )
    row = _roundtrip_module().check_one(path, seed=0)
    assert len(row["problems"]) == 5  # all but the one with only a `!`
    assert all("**" in p["text"] for p in row["problems"])
