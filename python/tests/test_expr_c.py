"""The C the expression tree prints computes what ExprTk computes (#1919).

Since #1919 codegen's C is printed from the expression tree
(``bngsim._expr_c``), where a string translator wrote it before. These tests
hold the printer to the engine itself, bit for bit: the texts
``test_expr_tree.py`` checks the tree against ExprTk with (its generated texts,
and the expression tables of the codegen and backend tests) are printed to C,
compiled as generated C is (codegen's own compile command, so
``-ffp-contract=off``), and evaluated at the points ExprTk evaluates them at.
The values are read at run time, so the compiler folds nothing.

One difference is let pass, in its shape: ExprTk folds a literal zero operand
away when it parses (``0*x`` is 0, ``x/0`` NaN, ``x+0`` is ``x``, -0 kept),
where the C computes the text as written, as the string translator's C did
too.

ExprTk's regroupings (``(a/b)/c`` as ``a/(b*c)``, and about a hundred rules
more) are turned off in the engine (``include/bngsim/exprtk_as_written.hpp``).
The points of the texts above seldom part a regrouped text from the text as
written, so the regroupings have texts and points of their own below.

A rewrite the C follows: ExprTk raises to a constant integer
power by repeated multiplication, and so does the C (``bngsim_ipow``), where it
called ``pow()``, which parts from it in the last bit at some ``x``. The
powers, and the switch #1802 was found at, are held to the engine at points
where ``pow()`` does part from it.

What the printer declines, it declines by name: ExprTk's ``xor``, ``nand``,
``nor`` and ``xnor``, and ``true`` and ``false``, which the string translator
it replaced declined too. The corpus check against that translator is
``parity_checks/codegen_c/oracle.py``.
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest
from bngsim import _codegen as cg
from bngsim import _expr_c
from bngsim._expr_c import C_FUNCTIONS, NoCForm, folded_value, int_power, to_c
from bngsim._expr_tree import (
    BUILTIN_FUNCTIONS,
    CONSTANTS,
    Arith,
    Call,
    Const,
    Delay,
    ExpressionSyntaxError,
    Node,
    Sym,
    TableFunction,
    Time,
    parse,
    same_double,
    to_exprtk,
    walk,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_expr_tree as T  # noqa: E402


def _has_cc() -> bool:
    try:
        cg._find_c_compiler()
        return True
    except Exception:
        return False


needs_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler available")

# What the printer has no C for, as NoCForm names it.
_DECLINED = {"'xor'", "'nand'", "'nor'", "'xnor'", "'true'", "'false'"}


def test_every_engine_function_has_c():
    assert set(BUILTIN_FUNCTIONS) == C_FUNCTIONS


@pytest.mark.parametrize("name", sorted(CONSTANTS))
def test_each_constant_prints_as_the_engines_value(name):
    if name in ("true", "false"):
        with pytest.raises(NoCForm):
            to_c(Const(name), {})
        return
    printed = to_c(Const(name), {})
    if name in ("_pi", "_e"):
        assert printed == {"_pi": "M_PI", "_e": "M_E"}[name]
    else:
        assert same_double(float(printed), CONSTANTS[name])


class _Compiled:
    """C texts over parameters ``p[0..n)`` and the clock ``t``, compiled into
    one library that evaluates them all."""

    def __init__(self, tmp_path: Path, texts: list[str], n_params: int) -> None:
        # As a generated source: M_PI and M_E defined whatever the platform's
        # <math.h> does (GH #470).
        lines = ["#include <math.h>", *cg._MATH_CONSTANT_DEFINES, *cg._CODEGEN_PRELUDE_LINES]
        for i, c in enumerate(texts):
            lines.append(f"static double e{i}(const double *p, double t) {{")
            lines.append(f"    (void)p; (void)t; return {c};")
            lines.append("}")
        lines.append(
            "BNGSIM_EXPORT void bngsim_test_eval(const double *p, double t, double *out) {"
        )
        lines += [f"    out[{i}] = e{i}(p, t);" for i in range(len(texts))]
        lines.append("}")
        source = "\n".join(lines) + "\n"
        c_path = tmp_path / "printed.c"
        so_path = tmp_path / f"printed{cg._shared_lib_suffix()}"
        c_path.write_text(source)
        cc = cg._find_c_compiler()
        opt = cg._resolve_opt_flag(Path(cc[0]).stem.lower(), len(source))
        cmd = cg._build_compile_cmd(c_path, so_path, opt, compiler=cc)
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-4000:]
        self._lib = ctypes.CDLL(str(so_path))
        self._fn = self._lib.bngsim_test_eval
        self._fn.restype = None
        self._fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.n = len(texts)
        self.n_params = max(n_params, 1)

    def values(self, params: list[float], t: float) -> list[float]:
        p = (ctypes.c_double * self.n_params)(*params)
        out = (ctypes.c_double * max(self.n, 1))()
        self._fn(p, t, out)
        return list(out)[: self.n]


def _constant(node: Node) -> bool:
    """Whether ExprTk folds ``node`` to a number when it parses it."""
    return not any(isinstance(n, (Sym, Time, Call, TableFunction, Delay)) for n in walk(node))


def _holds_a_filed_shape(tree: Node, probe: T.Probe) -> bool:
    """Whether ``tree`` holds the shape of #1514 (the module docstring has it):
    + - * or / with an operand that is a constant 0."""
    return any(
        isinstance(n, Arith)
        and n.op in "*/+-"
        and any(
            _constant(side) and any(v == 0.0 for v in probe.values(to_exprtk(side)))
            for side in (n.left, n.right)
        )
        for n in walk(tree)
    )


def _same_as_exprtk(
    tmp_path: Path, probe: T.Probe, texts: list[str], names
) -> tuple[int, list, int]:
    """(texts compared, those whose printed C differs from ExprTk somewhere,
    and how many of the differences are filed under #1514), after asserting
    that the printer declined only what it names.

    A difference under #1514 is filed wherever the text holds its shape, since
    ExprTk's folds go on up the tree from the zero they start at (``x*0*t`` is
    ``0*t``, which is 0 again, and ``if(x*0>y*0,1,0)/d`` is ``0/d``), so the
    part where the text differs is not the part in the shape."""
    refs = {n: f"p[{i}]" for i, n in enumerate(probe.names)}
    printed: list[tuple[str, str]] = []
    filed_shape: list[bool] = []
    for text in dict.fromkeys(texts):
        if not probe.accepts(text):
            continue
        try:
            tree = parse(text, symbols=names)
        except ExpressionSyntaxError:
            continue
        try:
            c = to_c(tree, refs)
        except NoCForm as e:
            assert e.what in _DECLINED, (text, str(e))
            continue
        printed.append((text, c))
        filed_shape.append(_holds_a_filed_shape(tree, probe))
    lib = _Compiled(tmp_path, [c for _, c in printed], len(probe.names))
    compiled_at = []
    for t, draws in T._POINT_VALUES:
        params = [draws[i % len(draws)] * (1 + i // len(draws)) for i in range(len(probe.names))]
        compiled_at.append(lib.values(params, t))
    wrong = []
    filed = 0
    for j, (text, c) in enumerate(printed):
        for k, engine in enumerate(probe.values(text)):
            if engine is not None and not same_double(engine, compiled_at[k][j]):
                if filed_shape[j]:
                    filed += 1
                else:
                    wrong.append((text, c, k, engine, compiled_at[k][j]))
                break
    return len(printed), wrong, filed


# The texts each table gives the C printer (at #1919), less a margin, so that a
# table whose texts stop reaching the printer is noticed.
_TABLE_FLOORS = {
    "test_boolean_used_as_number.py": 5,
    "test_codegen_comparison_is_a_double.py": 48,
    "test_codegen_exprtk_functions.py": 118,
    "test_codegen_nary_minmax.py": 29,
    "test_codegen_signed_exponent.py": 40,
    "test_condition_compared_to_one.py": 7,
    "test_emitter_target_acceptance.py": 18,
    "test_expression_backend_equivalence.py": 112,
    "test_jax_unmapped_functions.py": 26,
    "test_logical_ops_beside_or_and_symbols.py": 4,
    "test_model_path_codegen_gaps.py": 29,
    "test_sbml_writer_relational_grouping.py": 28,
}


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    return T.Probe(tmp_path_factory.mktemp("probe"), set(T.PROBE_NAMES))


# The C is held to ExprTk reading the text as the engine read it before the
# interpreter compiled the tree's print (#1921), not to that print.
_engines_own_reading = T._engines_own_reading


def _engine_at(probe: T.Probe, text: str, points: list[dict[str, float]]) -> list[float]:
    """The engine's value of ``text`` at each point, a value for each of the
    probe's names."""
    probe.core.set_function_eval_expression("zz_f0", text)
    out = []
    for point in points:
        for name, value in point.items():
            probe.core.set_param(name, value)
        out.append(probe.core._eval_functions(0.0, [1.0])["zz_f0"])
    return out


def _compiled_at(lib: _Compiled, names: list[str], points: list[dict[str, float]]) -> list:
    """Each point's values of every text compiled into ``lib``, whose ``p[i]``
    is ``names[i]``."""
    return [lib.values([point[n] for n in names], 0.0) for point in points]


def test_int_power_is_exprtks_constant_integer_exponent():
    """cardinal_pow_optimisable: an integer of at most 60 either way."""
    assert [int_power(v) for v in (3.0, -2.0, 60.0, -60.0, 1.0, -1.0)] == [3, -2, 60, -60, 1, -1]
    assert int_power(-0.0) == 0 and int_power(0.0) == 0
    for v in (61.0, -61.0, 2.5, -0.5, 1e300, math.inf, -math.inf, math.nan):
        assert int_power(v) is None, v


def test_every_function_folds_but_the_engines_own():
    """ExprTk folds a call of each of its functions with constant arguments;
    the ones the engine registers itself it never folds (they have side
    effects), and the fold table holds the rest."""
    assert set(_expr_c._FOLD) | _expr_c._ENGINE_FUNCTIONS == set(BUILTIN_FUNCTIONS)
    assert not set(_expr_c._FOLD) & _expr_c._ENGINE_FUNCTIONS


# A point on each side of every function's turns, as arguments of one, two and
# three: the fold of each is held to the engine's value there.
_FOLD_ARGS = (
    "2.5", "-1.25", "0", "-0", "3", "0.3", "1e-3", "-7", "1e300", "1", "-1", "-800", "1/0",
    "-1/0", "0/0",
)  # fmt: skip


def test_the_folded_value_is_the_engines(tmp_path):
    """:func:`folded_value` is the double ExprTk folds a constant to: for each
    function on constants, for the operators, and for every constant part of
    the generated texts. A part it calls no constant (a name, a call of the
    engine's own functions) is not checked here: whether ExprTk folds it shows
    only in a power over it, which the tests below hold to the engine."""
    probe = T.Probe(tmp_path, {"a"})
    texts = []
    for name, (least, most) in sorted(BUILTIN_FUNCTIONS.items()):
        if name in _expr_c._ENGINE_FUNCTIONS:
            continue
        for k in range(least, (most or 4) + 1):
            for i in range(len(_FOLD_ARGS)):
                args = [_FOLD_ARGS[(i + j) % len(_FOLD_ARGS)] for j in range(k)]
                texts.append(f"{name}({','.join(args)})")
    texts += [
        "2^3", "1.1^3", "_pi^3", "(-8)^(1/3)", "0^-1", "(-0)^-3", "2^0.5", "7%3", "-7%0",
        "1/0", "-1/0", "0/0", "1<2", "2==2", "0 nand 1", "1 xor 1", "0 xnor 0",
        "if(0,1,2)", "if(1,3,a)", "a^0", "(a+1)^0", "0 & a", "a & 0", "2 | a", "a | -1",
        "1 & 2", "0 | 0", "max(2,a)^0", "(-10)^401", "(-1e200)^3", "pow(-1e200,3)",
        "(-1e-200)^-3", "(1e200)^3", "root(-8,1/0)", "root(-8,-1/0)", "0*a", "a*0", "0/a",
        "a/0", "(0*a+1.1)", "0*sin(a)",
    ]  # fmt: skip
    rng = random.Random(1802)
    for _ in range(1500):
        tree = parse(T._random_text(rng, rng.randint(1, 4)), symbols={"a"})
        texts += [to_exprtk(n) for n in walk(tree) if folded_value(n) is not None]
    checked = 0
    for text in dict.fromkeys(texts):
        if not probe.accepts(text):
            continue
        tree = parse(text, symbols={"a"})
        value = folded_value(tree)
        digits = text[:-1].split(",")[1] if text.startswith("roundn(") else None
        if digits in ("1/0", "-1/0", "0/0", "1e300"):
            # C's (int) of a digit count past an int is undefined: no value is
            # claimed, and machines differ.
            assert value is None, text
            continue
        assert value is not None, text
        engine = _engine_at(probe, text, [{"a": 0.37}, {"a": -2.0}])
        assert same_double(engine[0], engine[1]), (text, engine)
        assert same_double(value, engine[0]), (text, value, engine[0])
        checked += 1
    assert checked > 600, checked
    for text in (
        "a", "a+0", "0*(a+1)", "time()", "rint(2)", "sign(-3)", "ln(1)", "a^1", "if(a,1,1)",
    ):  # fmt: skip
        assert folded_value(parse(text, symbols={"a"})) is None, text


# What a constant zero multiplies or divides (#1514): ExprTk folds it over a
# name, a call, the clock, a negation, a conditional and a power it multiplies
# out, and computes it over its nodes of a name and a name or a constant and
# its forms of three operands.
_ZERO_OVER = [
    "a", "-a", "--a", "sin(a)", "time()", "if(a,1,2)", "a^3", "(a+1)^2", "a^-2", "max(a,2)",
    "(a+0)", "(0+a)", "(1*a)", "(a*1)", "(a/1)", "a^1", "-(a+1)", "abs(a)", "pow(a,3)",
    "(a+1)", "(a*2)", "(2-a)", "(a^2)", "pow(a,2)", "(a^2.5)", "(2^a)", "mod(a,2)", "(a%2)",
    "(a<1)", "(a*2*3)", "(a+1+a)", "(-a+1)", "(sin(a)+1)", "(a-0)", "(1/a)",
    # What ExprTk reduces to a child first: the child decides.
    "if(1,a+1,2)", "if(0,2,a+1)", "if(1,a,2)", "if(1,sin(a),2)", "max(a+1)", "min(a+1)",
    "sum(a+1)", "avg(a*2)", "mul(a+1)", "max(a)", "sum(sin(a))", "-(-(a+1))", "-(-a)",
    "-(-(-(a+1)))", "mand(a+1)", "mor(a+1)", "abs(a+1)", "max(a+1,2)",
    # A base ExprTk leaves a name alone: squared, it is a name times a name.
    "(a+0)^2", "(1*a)^2", "(a/1)^2", "max(a)^2", "if(1,a,2)^2", "pow(a^1,2)", "(-(-a))^2",
    "(a+0)^3", "(1*a)^-2", "max(a)^1", "((a+0)*1)^2",
    # A zero over three operands, in a condition and in an operand.
    "if(0*(a+1+a)<1,a+1,a)", "(0*(a+1+a)+a)", "(0*(a+1+a)+a)^2", "if(0*(a+1+a),a+1,a)",
    # A symbol written as a call, which the engine reads as the name.
    "zz_f1()", "zz_f1()^2", "(zz_f1()+0)^2", "max(zz_f1())^2", "(-(-zz_f1()))^2",
    "(zz_f1()*1)^2", "zz_f1()^3", "zz_f1()^1", "(zz_f1()/1)", "(zz_f1()+0)",
]  # fmt: skip


def test_folded_value_claims_a_zero_fold_only_where_exprtk_makes_it(tmp_path):
    """Where :func:`folded_value` folds a constant zero operand of * or /, the
    engine folds it too, to the same value: it is held to the engine where a
    zero computed and a zero folded part, at an infinite or a NaN ``a``. Where
    it claims none, ExprTk may still fold one (``(a%2+a)*3*0``), and a power
    over it is then pow() in the C."""
    probe = T.Probe(tmp_path, {"a"})
    probe.core.set_function_eval_expression("zz_f1", "a")
    points = [{"a": v} for v in (math.inf, -math.inf, math.nan, 1.5, -0.0)]
    claimed = []
    for x in _ZERO_OVER:
        for zero in ("0", "-0", "(1-1)", "0.0"):
            for text in (f"{zero}*{x}", f"{x}*{zero}", f"{zero}/{x}", f"{x}/{zero}"):
                if not probe.accepts(text):
                    continue
                value = folded_value(parse(text, symbols={"a"}))
                if value is None:
                    continue
                claimed.append(text)
                for engine in _engine_at(probe, text, points):
                    assert same_double(engine, value), (text, value, engine)
    assert len(claimed) > 400, len(claimed)
    for text in ("0*a", "a*0", "0/a", "0*sin(a)", "0*-a", "0*a^3", "0*(a+0)", "0*zz_f1()^3"):
        assert folded_value(parse(text, symbols={"a"})) == 0.0, text
    assert math.isnan(folded_value(parse("a/0", symbols={"a"})))
    for text in (
        "0*(a+1)", "(a*2)*0", "0*a^2", "0*(2^a)", "0*(a<1)", "0*(a-1-a)", "0*(a%2*a)",
        "0*if(1,a+1,2)",
        "0*max(a+1)", "0*(a+0)^2", "0*max(a)^2", "0*pow(a^1,2)",
        "0*if(0*(a+1)<1,a+1,a)", "0*(0*(a+1)+a)", "roundn(2.5,1e300)/0",
        "0*zz_f1()^2", "0*(zz_f1()+0)^2", "0*max(zz_f1())^2",
    ):  # fmt: skip
        assert folded_value(parse(text, symbols={"a"})) is None, text


@needs_cc
def test_a_power_over_a_folded_zero_raises_as_exprtk_does(tmp_path):
    """A base or an exponent that ExprTk folds to a constant through a zero
    operand (#1514) is raised as ExprTk raises it: ``(0*y+1.1)^7`` with
    std::pow, the constant it is, and ``x^(0*y+3)`` by repeated
    multiplication. The C printed ``bngsim_ipow`` for the first and ``pow()``
    for the second, each a last bit off at some x. And an exponent that
    overflows to an infinity of either sign is read with its sign:
    ``(-1e200)^3 < 0`` is 1. At finite y, where the C's zero is ExprTk's."""
    names = ["x", "y"]
    texts = [
        "(0*y+1.1)^7", "(y*0+1.1)^7", "(0/y+1.1)^5", "(sin(y)*0+1.1)^7", "pow(0*y+1.1,7)",
        "x^(0*y+3)", "x^(y*0+3)", "x^(0*y-2)", "pow(x,0*y+5)", "(0*(y+1)+x)^3",
        "x^((-1e200)^3<0)", "x^(2+((-1e200)^3<0))", "x^(3*((-1e-200)^-3<0))", "x^((-10)^401>0)",
        "y*root(-8,1/0)", "(0*zz_f1()^2+1.1)^7", "(0/max(zz_f1())^2+1.1)^7",
    ]  # fmt: skip
    points = [{"x": x, "y": y} for x in _POWER_X[:12] + _POWER_X[20:40] for y in (0.5, -3.0)]
    probe = T.Probe(tmp_path, set(names))
    probe.core.set_function_eval_expression("zz_f1", "y")
    refs = {n: f"p[{i}]" for i, n in enumerate(names)} | {"zz_f1": "p[1]"}
    lib = _Compiled(tmp_path, [to_c(parse(t, symbols=set(names)), refs) for t in texts], 2)
    compiled = _compiled_at(lib, names, points)
    for j, text in enumerate(texts):
        engine = _engine_at(probe, text, points)
        for k, point in enumerate(points):
            assert same_double(engine[k], compiled[k][j]), (text, point, engine[k], compiled[k][j])
    assert not same_double(math.pow(1.1, 7), _expr_c.ipow(1.1, 7))  # the point reaches it


@needs_cc
def test_a_zero_exprtk_computes_leaves_the_exponent_to_pow(tmp_path):
    """An exponent with a zero over a node ExprTk computes the zero over is
    raised with pow(), as ExprTk raises it: a base it leaves a name alone,
    squared (``(y+0)^2`` is ``y*y``, a node of a name and a name), and a
    conditional whose condition is a zero over three operands, which ExprTk folds,
    which this claims nothing through. With the zero folds this does claim,
    held to the engine at infinite and NaN y too, where a zero computed and a
    zero folded part: the C reads no exponent it multiplies out."""
    names = ["x", "y"]
    texts = [
        "x^(0*(y+0)^2+3)", "x^(0*(1*y)^2+3)", "x^(0*max(y)^2+3)", "x^(0*if(1,y,2)^2+3)",
        "x^(0*pow(y^1,2)+3)", "x^(0*if(0*(y+1+y)<1,y+1,y)+3)",
        # A symbol written as a call is the name to the engine: squared, a name
        # times a name.
        "x^(0*zz_f1()^2+3)", "x^(zz_f1()^2*0+5)", "x^(0*(zz_f1()+0)^2-2)",
        # The folds it claims.
        "x^(0*y+3)", "x^(0*(y+0)^3+3)", "x^(0*(-(-y))+3)", "x^(0*(-(-y))^2+3)",
        "x^(0*(-(-(y+1)))+3)", "x^(0*max(y)^1-2)",
        "x^(0*if(1,sin(y),2)+4)", "x^(0*zz_f1()^3+3)", "x^(0*zz_f1()+5)",
    ]  # fmt: skip
    points = [
        {"x": x, "y": y}
        for x in _POWER_X[:12] + _POWER_X[20:40]
        for y in (0.5, -3.0, math.inf, -math.inf, math.nan)
    ]
    probe = T.Probe(tmp_path, set(names))
    probe.core.set_function_eval_expression("zz_f1", "y")
    refs = {n: f"p[{i}]" for i, n in enumerate(names)} | {"zz_f1": "p[1]"}
    lib = _Compiled(tmp_path, [to_c(parse(t, symbols=set(names)), refs) for t in texts], 2)
    compiled = _compiled_at(lib, names, points)
    for j, text in enumerate(texts):
        engine = _engine_at(probe, text, points)
        for k, point in enumerate(points):
            assert same_double(engine[k], compiled[k][j]), (text, point, engine[k], compiled[k][j])


def test_each_node_is_folded_once(monkeypatch):
    """The power choice folds each node once, from the leaves up. When a
    zero's operand was folded again for each zero above it, a zero product
    nested n deep cost about 2^n folds: seconds at 20 deep, and past the
    codegen timeout a little deeper, where the model lost its compiled C."""
    text = "y"
    for _ in range(40):
        text = f"(({text})*0+y)"
    tree = parse(text, symbols={"y"})
    nodes = sum(1 for _ in walk(tree))
    real = _expr_c._folded
    calls = 0

    def counting(n, kids):
        nonlocal calls
        calls += 1
        return real(n, kids)

    monkeypatch.setattr(_expr_c, "_folded", counting)
    assert _expr_c.folded(tree).kind == "name"  # each 0*... folds, and 0+y is y
    assert calls == nodes
    calls = 0
    power = to_c(parse(f"x^({text})", symbols={"x", "y"}), {"x": "p[0]", "y": "p[1]"})
    assert "bngsim_ipow" not in power  # the exponent is y, a name
    assert calls == nodes + 2


# The points the powers are held to the engine at: the 20% to 50% of x where
# pow() parts from repeated multiplication (#1802), the issue's frozen A, both
# zeros, the infinities, a NaN, a subnormal, and magnitudes that overflow and
# underflow at the larger exponents.
_POWER_X = [
    0.3, 0.2, 0.35, 0.45, 0.7, 1.1, 1.0000000199999999, 3.7, 7.0, -0.3, -1.7, 1e-3,
    1e10, 1e-200, 5e-324, 0.0, -0.0, math.inf, -math.inf, math.nan,
]  # fmt: skip
_POWER_X += [random.Random(1802).uniform(0.2, 0.5) for _ in range(30)]
_POWER_X += [-random.Random(1803).uniform(0.2, 2.0) for _ in range(10)]


@needs_cc
def test_integer_powers_compute_in_c_what_exprtk_does(tmp_path):
    """``x^n``, ``x^-n`` and ``pow(x, n)`` for every n ExprTk multiplies out,
    over a name and over a part that is not one, bit for bit with the engine,
    and the powers ExprTk does not multiply out (past 60, not an integer, a
    constant base, an exponent of the engine's own functions) through pow() as
    ExprTk's std::pow. The points reach #1802: pow() parts from the engine at
    some of them, for x^3 and for x^-2."""
    names = ["x", "y"]
    texts = [f"x^{n}" for n in range(-62, 63)] + [f"x^({n})" for n in (-2, -3, -60)]
    texts += [f"pow(x,{n})" for n in (-11, -4, 0, 3, 5, 13, 60, 61)]
    texts += [f"(x+y)^{n}" for n in (-7, -2, 3, 4, 6, 9, 10, 11, 17, 31, 59)]
    texts += [
        "(x*y)^-5", "x^(1+2)", "x^if(1,4,y)", "x^max(2,3)", "x^1E+1", "x^2.5", "x^-0.5",
        "2^3", "1.1^3", "_pi^3", "x^rint(3)", "x^sign(-3)", "x^(0&y)", "x^(1|y)", "-x^4",
        "(x>y)^3", "x^(x^0+2)", "y*x^3-x^-2", "x^-0", "exp(x)^3",
    ]  # fmt: skip
    points = [{"x": x, "y": 0.75 - x / 3} for x in _POWER_X]
    probe = T.Probe(tmp_path, set(names))
    refs = {n: f"p[{i}]" for i, n in enumerate(names)}
    lib = _Compiled(tmp_path, [to_c(parse(t, symbols=set(names)), refs) for t in texts], 2)
    compiled = _compiled_at(lib, names, points)
    for j, text in enumerate(texts):
        engine = _engine_at(probe, text, points)
        for k, point in enumerate(points):
            assert same_double(engine[k], compiled[k][j]), (text, point, engine[k], compiled[k][j])
    cube = _engine_at(probe, "x^3", points)
    assert any(not same_double(math.pow(p["x"], 3), e) for p, e in zip(points, cube, strict=True))
    inverse = _engine_at(probe, "x^-2", points)
    assert any(
        not same_double(math.pow(p["x"], -2), e) for p, e in zip(points, inverse, strict=True)
    )


# #1802's switch, as parity_checks/discontinuity's cube_switch holds it: c at
# each ulp offset of the issue's threshold, read at the A the compiled run froze
# at and an ulp either side.
_CUBE_C = [
    1.0000000599999967, 1.0000000599999974, 1.000000059999998, 1.0000000599999987,
    1.0000000599999994, 1.00000006, 1.0000000600000007, 1.0000000600000014,
    1.000000060000002, 1.0000000600000027, 1.0000000600000034, 1.000000060000004,
    1.0000000600000047,
]  # fmt: skip


@needs_cc
def test_the_cube_switch_of_1802_takes_the_side_exprtk_takes(tmp_path):
    """``if(Aobs^3 > c, kb, 0)``, compiled, is what the engine's is at every
    threshold and every A near the crossing. With pow() it was not: at the A
    the compiled run froze at and the issue's c, pow(A, 3) > c is false where
    ExprTk's A*A*A > c is true, and the run never took the switch."""
    names = ["Aobs", "c", "kb"]
    text = "if(Aobs^3>c,kb,0)"
    probe = T.Probe(tmp_path, set(names))
    refs = {n: f"p[{i}]" for i, n in enumerate(names)}
    lib = _Compiled(tmp_path, [to_c(parse(text, symbols=set(names)), refs)], 3)
    frozen = 1.0000000199999999
    a_values = [frozen]
    for _ in range(3):
        a_values = [math.nextafter(a_values[0], 0.0), *a_values, math.nextafter(a_values[-1], 2.0)]
    points = [{"Aobs": a, "c": c, "kb": 3.0} for c in _CUBE_C for a in a_values]
    engine = _engine_at(probe, text, points)
    compiled = _compiled_at(lib, names, points)
    for k, point in enumerate(points):
        assert same_double(engine[k], compiled[k][0]), (point, engine[k], compiled[k][0])
    issue = {"Aobs": frozen, "c": _CUBE_C[6], "kb": 3.0}
    assert _engine_at(probe, text, [issue]) == [3.0]
    assert _compiled_at(lib, names, [issue]) == [[3.0]]
    assert not math.pow(frozen, 3) > _CUBE_C[6]  # the C before #1802 took the other side


@needs_cc
def test_the_derivative_printers_raise_to_integer_powers_as_exprtk_does(tmp_path):
    """The analytical Jacobian's two printers write each derivative twice, as
    C and as ExprTk text, for the compiled and the interpreted run; the two
    raise to a constant integer power alike (#1802). The SymPy printers and the
    saturable family's native ones, at the power points."""
    import sympy as sp
    from bngsim import _expr_sympy as ES
    from bngsim import _jacobian as J
    from bngsim import _saturable_jacobian as N

    names = ["x", "y", "K"]
    x, y, K = sp.symbols(names)
    refs = {n: f"p[{i}]" for i, n in enumerate(names)}
    pairs = []
    for expr in (
        x**3, x**4, x**-2, x**7, x**-11, (x + y) ** 5, x**60, x**61, x ** sp.Rational(1, 3),
        x ** sp.Float(3.0), sp.pi**3 * x, sp.diff(x**4 / (K**4 + x**4), x),
    ):  # fmt: skip
        pairs.append((ES.emit_sympy_c(expr, refs.get), ES.emit_sympy_exprtk(expr)))
    # A base the engine never folds (its own mratio), and exponents that fold
    # to an integer from a text that is no number.
    for law, wrt in (
        ("mratio(1,2,3)^3*x^2", "x"), ("y*x^(log(8)/log(2))", "y"), ("x^2.0*y", "x"),
        ("y*x^sqrt(16)", "y"),
    ):  # fmt: skip
        partial = J.differentiate_rate_law(law, {}, {"x", "y"}, {"K"})
        assert partial is not None and wrt in partial, law
        pairs.append((ES.emit_sympy_c(partial[wrt], refs.get), ES.emit_sympy_exprtk(partial[wrt])))
    for law, wrt in (
        ("x^4/(K^4+x^4)", "x"), ("y*x^-3", "x"), ("x^9*y^2", "x"), ("x^61", "x"),
        ("y*x^sqrt(16)", "x"), ("y*x^sqrt(16)", "y"), ("y*x^(exp(0)*3)", "y"),
        ("y*x^log(exp(3))", "x"),
    ):  # fmt: skip
        observables = {"x", wrt}
        partial = N.differentiate_rate_law_native(law, {}, observables, {"y", "K"} - observables)
        assert partial is not None, law
        pairs.append((N.emit_c(partial[wrt], refs.get), N.emit_exprtk(partial[wrt])))
    assert all(c is not None and text is not None for c, text in pairs), pairs
    assert any("bngsim_ipow" in c for c, _ in pairs)
    lib = _Compiled(tmp_path, [c for c, _ in pairs], len(names))
    points = [{"x": v, "y": 0.75 - v / 3, "K": 0.4} for v in _POWER_X]
    compiled = _compiled_at(lib, names, points)
    probe = T.Probe(tmp_path, set(names))
    for j, (c, text) in enumerate(pairs):
        engine = _engine_at(probe, text, points)
        for k, point in enumerate(points):
            assert same_double(engine[k], compiled[k][j]), (text, c, point, engine[k])


@needs_cc
def test_abs_keeps_the_sign_of_negative_zero_as_exprtk_does(tmp_path):
    """ExprTk's abs is ``(v < 0) ? -v : v``, so abs(-0.0) is -0.0 and
    1/abs(x) at x = -0.0 is -inf. The C wrote ``fabs``, which gave +0.0 and
    +inf, until #1919 transcribed it (``bngsim_abs``)."""
    probe = T.Probe(tmp_path, {"x"})
    texts = ["abs(x)", "1/abs(x)", "abs(-x)", "abs(x)*2"]
    lib = _Compiled(tmp_path, [to_c(parse(t, symbols={"x"}), {"x": "p[0]"}) for t in texts], 1)
    for x in (-0.0, 0.0, -2.5, float("nan")):
        compiled = lib.values([x], 0.0)
        probe.core.set_param("x", x)
        for text, value in zip(texts, compiled, strict=True):
            probe.core.set_function_eval_expression("zz_f0", text)
            engine = probe.core._eval_functions(0.0, [1.0])["zz_f0"]
            assert same_double(engine, value), (text, x, engine, value)
    assert lib.values([-0.0], 0.0)[1] == float("-inf")


@needs_cc
def test_generated_texts_compute_in_c_what_exprtk_does(tmp_path, probe):
    """The texts test_expr_tree's generator writes, three seeds of 700, each
    printed to C wherever the engine and the tree both take it."""
    texts = []
    for seed in (2026, 0, 7):
        rng = random.Random(seed)
        texts += [T._random_text(rng, rng.randint(1, 5)) for _ in range(700)]
    compared, wrong, filed = _same_as_exprtk(tmp_path, probe, texts, T.S)
    assert not wrong, wrong[:10]
    assert compared > 900  # 987 at #1919: the rest the engine refuses or C lacks
    print(f"compared {compared}; differing in the shape of #1514: {filed}")


@needs_cc
@pytest.mark.parametrize("filename", sorted(T.EXPRESSION_TABLES))
def test_the_expression_tables_compute_in_c_what_exprtk_does(tmp_path, filename):
    texts = []
    names: set[str] = set()
    for text in dict.fromkeys(T._module_level_strings(T.TESTS / filename)):
        if not T._an_expression(text):
            continue
        try:
            found = T.scalar_names(parse(text))
        except ExpressionSyntaxError:
            continue
        if found is not None:
            texts.append(text)
            names |= found
    probe = T.Probe(tmp_path, names)
    compared, wrong, filed = _same_as_exprtk(tmp_path, probe, texts, names)
    assert not wrong, wrong[:10]
    print(f"{filename}: compared {compared}; differing in the shape of #1514: {filed}")
    assert compared >= _TABLE_FLOORS.get(filename, 1), f"{filename}: {compared} compared"


# ─── The order of the operations ─────────────────────────────────────────────

# The shapes ExprTk regroups when it parses, as exprtk.hpp lists them: chains of
# names, of names and constants, products and quotients of two pairs, constants
# on either side of what is no name (its nodes of a constant and a branch),
# negations, and a power of a power.
_REGROUPED = [
    "a/b/x", "a/(b/x)", "a-b-x", "(a/b)*(x/y)", "(a/b)/(x/y)", "(a+b)/(x/y)", "(a-b)/(x/y)",
    "(a*b)/(x/y)", "a/3/7", "3/a/7", "a*3*7", "3*a*7", "3*(7*a)", "3/(7*a)", "3/(7/a)",
    "3/(a/7)", "(a/3)*7", "(3/a)*7", "a+3+0.7", "3+a+0.7", "a-3-0.7", "3-a-0.7", "0.7-(a+3)",
    "0.7-(3-a)", "0.7+(a-3)", "(a*3)*(b*7)", "(3*a)*(7*b)", "(a*3)+(b*3)", "(3*a)-(3*b)",
    "(a/3)+(b/3)", "(a/3)*(b/7)", "(a/3)/(b/7)", "(3/a)*(7/b)", "(3/a)/(7/b)", "(a+3)+(b+0.7)",
    "(a-3)-(b-0.7)", "(3-a)-(0.7-b)", "3*exp(a)*7", "3*(7*exp(a))", "exp(a)/3/7", "3/(7*exp(a))",
    "exp(a)*3*0.7", "exp(a)+3+0.7", "exp(a)-3-0.7", "3-(0.7-exp(a))", "0.7+(3-exp(a))",
    "exp(a)/3*7", "7*(3/exp(a))", "(a*b+x)/3/7", "3*(a*b-x)*0.7", "-a-b", "-a + -b", "-a - -b",
    "-(a*x)-b*y", "-exp(a)-exp(b)", "-exp(a) + -exp(b)", "-a*b", "a*-b", "-a/-b", "(a^1.7)^3",
    "(a^3)^1.7", "((a+b)^1.7)^1.3", "a*b/x*y", "a*b*x/y/z", "a-b-x-y", "(a-b-x)*y", "a-b-x+y",
    "k*1e-3/60",
]  # fmt: skip

_ORDER_NAMES = ["a", "b", "k", "x", "y", "z"]


def _order_points(rng: random.Random) -> list[dict[str, float]]:
    """Ordinary values, where a regrouping shows in the last bit; and zeros of
    either sign and the ends of the range, where it shows in a sign, an
    infinity or a NaN."""
    ends = [0.0, -0.0, 1.0, -1.0, 0.1, 0.7, 1.3, 1e300, 2e300, -1e300, 1e-300, math.inf]
    ordinary = [
        {n: rng.choice((1.0, 1.0, -1.0)) * rng.uniform(0.01, 9.0) for n in _ORDER_NAMES}
        for _ in range(40)
    ]
    return ordinary + [{n: rng.choice(ends) for n in _ORDER_NAMES} for _ in range(40)]


def _reading_a_name(rng: random.Random, text: str) -> str:
    """``text``, with a name in it. A call on constants alone is folded, by the
    C compiler with arithmetic of its own, which may part from the C library's
    in the last bit."""
    return text if re.search(r"\b[abkxyz]\b", text) else f"{text}*{rng.choice(_ORDER_NAMES)}"


def _arithmetic_text(rng: random.Random, depth: int) -> str:
    """Arithmetic of names, constants that are not 0, negations, calls and
    powers, bracketed or not. No constant base, and no exponent of 0.5: the C
    compiler may compute those powers with another function than ``pow()``."""
    if depth <= 0 or rng.random() < 0.15:
        return rng.choice(_ORDER_NAMES * 2 + ["3", "7", "0.7", "60", "1e-3", "1.1", "3.3", "1000"])
    r = rng.random()
    sub = lambda: _arithmetic_text(rng, depth - 1)  # noqa: E731
    if r < 0.08:
        return f"-({sub()})"
    if r < 0.14:
        return f"-{rng.choice(_ORDER_NAMES)}"
    if r < 0.22:
        return f"{rng.choice(['exp', 'sqrt', 'abs', 'sin'])}({_reading_a_name(rng, sub())})"
    if r < 0.28:
        return f"({rng.choice(_ORDER_NAMES)}*{sub()})^{rng.choice(['2', '3', '(-2)', '1.7'])}"
    left, right = sub(), sub()
    if rng.random() < 0.5:
        left = f"({left})"
    if rng.random() < 0.5:
        right = f"({right})"
    return f"{left}{rng.choice('+-**//')}{right}"


def _parting_from_the_c(tmp_path: Path, texts: list[str], points: list[dict[str, float]]) -> list:
    """The texts, less those with a constant-zero operand, whose C and engine
    values differ, each with the first point where they do."""
    probe = T.Probe(tmp_path, set(_ORDER_NAMES))
    names = set(_ORDER_NAMES)
    trees = [(t, parse(t, symbols=names)) for t in dict.fromkeys(texts)]
    trees = [(t, tree) for t, tree in trees if not _holds_a_filed_shape(tree, probe)]
    assert len(trees) > 0.9 * len(set(texts))
    refs = {n: f"p[{i}]" for i, n in enumerate(_ORDER_NAMES)}
    lib = _Compiled(tmp_path, [to_c(tree, refs) for _, tree in trees], len(_ORDER_NAMES))
    compiled = _compiled_at(lib, _ORDER_NAMES, points)
    parting = []
    for j, (text, _) in enumerate(trees):
        for k, engine in enumerate(_engine_at(probe, text, points)):
            if not same_double(engine, compiled[k][j]):
                parting.append((text, points[k], engine, compiled[k][j]))
                break
    return parting


@needs_cc
def test_the_engine_computes_the_operations_in_the_texts_order(tmp_path):
    """Each shape ExprTk regroups when it parses is computed as it is written,
    by the interpreter as by the C, to the bit."""
    parting = _parting_from_the_c(tmp_path, _REGROUPED, _order_points(random.Random(2169)))
    assert not parting, parting[:10]


@needs_cc
@pytest.mark.parametrize("seed", [1, 2])
def test_generated_arithmetic_is_computed_in_the_texts_order(tmp_path, seed):
    rng = random.Random(seed)
    texts = [_arithmetic_text(rng, rng.randint(2, 5)) for _ in range(1500)]
    parting = _parting_from_the_c(tmp_path, texts, _order_points(rng))
    assert not parting, (len(parting), parting[:10])


@pytest.mark.parametrize("seed", [1, 2])
def test_a_zero_over_arithmetic_is_claimed_as_the_engine_folds_it(tmp_path, seed):
    """An exponent ``0*E+3`` is 3 to ExprTk where it folds the zero over E, and
    the power is then multiplied out, else std::pow. The C multiplies out none
    the engine does not, and misses few."""
    probe = T.Probe(tmp_path, set(_ORDER_NAMES))
    xs = [x for x in (0.1 + 0.0137 * i for i in range(400)) if math.pow(x, 3) != x * x * x][:3]
    values = {n: 0.3 + 0.7 * i for i, n in enumerate(_ORDER_NAMES)}
    points = [values | {"x": x} for x in xs]
    rng = random.Random(seed)
    multiplied = missed = 0
    for _ in range(1500):
        over = _arithmetic_text(rng, rng.randint(1, 3)).replace("x", "y").replace("eyp", "exp")
        text = f"x^({rng.choice([f'0*({over})', f'({over})*0', f'0/({over})'])}+3)"
        in_c = to_c(parse(text, symbols=set(_ORDER_NAMES)), {n: n for n in _ORDER_NAMES})
        engine = _engine_at(probe, text, points)
        if in_c.startswith("bngsim_ipow"):
            assert engine == [x * x * x for x in xs], text
            multiplied += 1
        elif engine == [x * x * x for x in xs]:
            missed += 1
    assert multiplied > 1000
    assert missed < 30, missed


def test_the_interpreter_against_pythons_doubles(tmp_path):
    """With no C compiler in it: Python's floats, in the text's order. ``a/3/7``
    is a last bit off read as ``a/21``, and ``y/b/a`` overflows where
    ``y/(b*a)`` is 2e300."""
    probe = T.Probe(tmp_path, {"a", "b", "y"})
    a, b, y = 0.1, 1e-300, 2e300
    point = [{"a": a, "b": b, "y": y}]
    assert _engine_at(probe, "a/3/7", point) == [a / 3 / 7] != [a / 21]
    assert _engine_at(probe, "a*3.3*1.1", point) == [a * 3.3 * 1.1] != [a * (3.3 * 1.1)]
    assert _engine_at(probe, "y/b/a", point) == [math.inf]
    point = [{"a": 1e300, "b": b, "y": y}]
    assert _engine_at(probe, "y/b/a", point) == [math.inf]
    point = [{"a": 0.3, "b": 0.1, "y": 0.7}]
    assert _engine_at(probe, "a-b-y", point) == [0.3 - 0.1 - 0.7] != [0.3 - (0.1 + 0.7)]
