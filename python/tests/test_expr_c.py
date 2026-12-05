"""The C the expression tree prints computes what ExprTk computes (#1919).

Since #1919 codegen's C is printed from the expression tree
(``bngsim._expr_c``), where a string translator wrote it before. These tests
hold the printer to the engine itself, bit for bit: the texts
``test_expr_tree.py`` checks the tree against ExprTk with (its generated texts,
and the expression tables of the codegen and backend tests) are printed to C,
compiled as generated C is (codegen's own compile command, so
``-ffp-contract=off``), and evaluated at the points ExprTk evaluates them at.
The values are read at run time, so the compiler folds nothing.

Three differences are filed, all ExprTk rewriting the arithmetic when it
parses, where the C computes the text as written (as the string translator's C
did too). Two are let pass here, in their shape:

- **#1802**: ExprTk raises to a constant integer power by repeated
  multiplication, and the C by ``pow()``; ``x^3`` and ``x^-2`` part in the last
  bit at some ``x``.
- **#1514**: ExprTk folds a literal zero operand away when it parses (``0*x``
  is 0, ``x/0`` NaN, ``x+0`` is ``x``, -0 kept), where the C computes it.

The third, **#2169**, is ExprTk regrouping (``(a/b)/c`` as ``a/(b*c)``, and
about a hundred rules more). The points here seldom reach it, and there is no
shape for it: a text that reaches one fails here, and belongs to #2169.

What the printer declines, it declines by name: ExprTk's ``xor``, ``nand``,
``nor`` and ``xnor``, and ``true`` and ``false``, which the string translator
it replaced declined too. The corpus check against that translator is
``parity_checks/codegen_c/oracle.py``.
"""

from __future__ import annotations

import ctypes
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from bngsim import _codegen as cg
from bngsim._expr_c import C_FUNCTIONS, NoCForm, to_c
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


def _filed_shapes(tree: Node, probe: T.Probe) -> list[tuple[str, Node]]:
    """The parts of ``tree`` in the shape of a filed difference (the module
    docstring has both), each with its issue."""
    found = []
    for n in walk(tree):
        if not isinstance(n, Arith):
            continue
        if n.op == "^" and _constant(n.right):
            found.append(("#1802", n))
        elif n.op in "*/+-" and any(
            _constant(side) and any(v == 0.0 for v in probe.values(to_exprtk(side)))
            for side in (n.left, n.right)
        ):
            found.append(("#1514", n))
    return found


def _same_as_exprtk(
    tmp_path: Path, probe: T.Probe, texts: list[str], names
) -> tuple[int, list, dict[str, int]]:
    """(texts compared, those whose printed C differs from ExprTk somewhere,
    and how many of the differences are filed), after asserting that the
    printer declined only what it names.

    A difference is filed under #1802 where, at the same point, a power of
    the text in its shape differs too, printed and compiled on its own: so a
    power elsewhere in the text excuses nothing. One under #1514 is filed
    wherever the text holds its shape, since ExprTk's folds go on up the tree
    from the zero they start at (``x*0*t`` is ``0*t``, which is 0 again, and
    ``if(x*0>y*0,1,0)/d`` is ``0/d``), so the part where the text differs is
    not the part in the shape."""
    refs = {n: f"p[{i}]" for i, n in enumerate(probe.names)}
    printed: list[tuple[str, str]] = []
    # Each printed text's filed parts: (issue, the part's index in the
    # compiled library, its values in the engine).
    shapes: list[list[tuple[str, int, list]]] = []
    parts: list[str] = []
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
        mine = []
        for issue, part in _filed_shapes(tree, probe):
            if issue == "#1514":
                mine.append((issue, -1, []))
                continue
            mine.append((issue, len(parts), probe.values(to_exprtk(part))))
            parts.append(to_c(part, refs))
        shapes.append(mine)
    n = len(printed)
    lib = _Compiled(tmp_path, [c for _, c in printed] + parts, len(probe.names))
    compiled_at = []
    for t, draws in T._POINT_VALUES:
        params = [draws[i % len(draws)] * (1 + i // len(draws)) for i in range(len(probe.names))]
        compiled_at.append(lib.values(params, t))
    wrong = []
    filed: dict[str, int] = {}
    for j, (text, c) in enumerate(printed):
        for k, engine in enumerate(probe.values(text)):
            if engine is not None and not same_double(engine, compiled_at[k][j]):
                issues = {
                    issue
                    for issue, at, part_engine in shapes[j]
                    if at < 0
                    or (
                        part_engine[k] is not None
                        and not same_double(part_engine[k], compiled_at[k][n + at])
                    )
                }
                if not issues:
                    wrong.append((text, c, k, engine, compiled_at[k][j]))
                for issue in issues:
                    filed[issue] = filed.get(issue, 0) + 1
                break
    return n, wrong, filed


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
    print(f"compared {compared}; differing in a filed shape: {filed}")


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
    print(f"{filename}: compared {compared}; differing in a filed shape: {filed}")
    assert compared >= _TABLE_FLOORS.get(filename, 1), f"{filename}: {compared} compared"
