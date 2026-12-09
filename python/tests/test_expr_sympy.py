"""Direct unit tests for the expression-tree <-> SymPy bridge
(:mod:`bngsim._expr_sympy`, issue #2047) and tree-based saturable emission
(:mod:`bngsim._saturable_jacobian`).

Covers both directions (``Node -> SymPy`` and ``SymPy -> Node`` -> ExprTk / C),
iterative depth safety, boolean coercions, target-specific function tables,
symbol-aware parsing, refusal contracts, and central-difference agreement.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

sp = pytest.importorskip("sympy")

from bngsim import _expr_sympy as es  # noqa: E402
from bngsim import _saturable_jacobian as sj  # noqa: E402
from bngsim._expr_c import to_c  # noqa: E402
from bngsim._expr_tree import Arith, Call, If, Num, Sym, parse, to_exprtk  # noqa: E402

# ─── Node -> SymPy (to_sympy / parse_to_sympy) ───────────────────────────────


class TestToSymPy:
    def test_arithmetic_and_constants(self):
        x, y = sp.symbols("x y")
        assert es.parse_to_sympy("x + y - 2*x/y + x^3") == x + y - 2 * x / y + x**3
        assert es.parse_to_sympy("-x") == -x
        assert es.parse_to_sympy("_pi * x") == sp.pi * x
        assert es.parse_to_sympy("_e * x") == sp.E * x
        assert es.parse_to_sympy("time() * x") == sp.Symbol(es.TIME_SYM) * x

    def test_mod_modes(self):
        x = sp.Symbol("x")
        # Default rate-law mode uses C fmod (engine_rounding_bindings["mod"])
        rate_mod = es.parse_to_sympy("-2.5 % 2")
        assert float(rate_mod) == pytest.approx(-0.5)
        # Clock mode uses SymPy's Mod
        clock_mod = es.parse_to_sympy("x % 24", clock_mode=True)
        assert clock_mod == sp.Mod(x, 24)
        # Derived mode binds time() as a zero-arg function, not a free symbol
        derived_time = es.parse_to_sympy("time() + x", derived=True)
        assert derived_time.free_symbols == {x}

    def test_boolean_coercions_and_comparisons(self):
        x, y, k = sp.symbols("x y k")
        assert es.parse_to_sympy("k*(x > 1)") == k * sp.Piecewise((1, x > 1), (0, True))
        assert es.parse_to_sympy("if((x < 0) == 0, 1, 2)") == sp.Piecewise((1, x >= 0), (2, True))
        assert es.parse_to_sympy("if((x < 0) != 0, 1, 2)") == sp.Piecewise((1, x < 0), (2, True))
        assert es.parse_to_sympy("if((x < 0) == 1, 1, 2)") == sp.Piecewise((1, x < 0), (2, True))
        assert es.parse_to_sympy("if((x < 0) != 1, 1, 2)") == sp.Piecewise((1, x >= 0), (2, True))
        assert es.parse_to_sympy("if((x < 0) == 2, 1, 2)") == sp.Integer(2)
        assert es.parse_to_sympy("if(x > 0 and y < 1, k, 0)") == sp.Piecewise(
            (k, sp.And(x > 0, y < 1)), (0, True)
        )
        assert es.parse_to_sympy("if(not(x > 0 or y < 1), k, 0)") == sp.Piecewise(
            (k, sp.Not(sp.Or(x > 0, y < 1))), (0, True)
        )

    def test_closed_forms_and_bends(self):
        x, y = sp.symbols("x y")
        assert es.parse_to_sympy("sum(x, y)", closed_forms=True) == x + y
        assert es.parse_to_sympy("sum(x, y)", closed_forms=False) is None
        assert es.parse_to_sympy("avg(x, y)", closed_forms=True) == (x + y) / 2
        assert es.parse_to_sympy("mul(x, y)", closed_forms=True) == x * y
        assert es.parse_to_sympy("deg2rad(x)", closed_forms=True) == x * sp.pi / 180
        assert es.parse_to_sympy("rad2deg(x)", closed_forms=True) == x * 180 / sp.pi
        clamp_bend = es.parse_to_sympy("clamp(0, x, 1)", bends=True)
        assert clamp_bend is not None and clamp_bend.func.__name__ == "clampval"

    @pytest.mark.parametrize(
        "text",
        [
            "if(x > 1 xor y > 1, 1, 0)",
            "if(x > 1 nand y > 1, 1, 0)",
            "if(x > 1 nor y > 1, 1, 0)",
            "if(x > 1 xnor y > 1, 1, 0)",
            "trunc(x)",
            "true + x",
            "false + x",
            "unknown_fn(x)",
            "delay(x, 1)",
            "tfun('a.dat', x)",
        ],
    )
    def test_unsupported_constructs_raise_and_decline(self, text):
        tree = parse(text)
        with pytest.raises(es.NoSymPyForm):
            es.to_sympy(tree)
        assert es.parse_to_sympy(text) is None

    def test_symbol_aware_keywords_reserved_words_and_bare_builtins(self):
        # Python keyword parameter is aliased inside SymPy and unaliased on emit.
        expr = es.parse_to_sympy("lambda * x", symbols={"lambda", "x"})
        assert expr is not None
        assert es.emit_sympy_exprtk(expr) == "lambda*x"
        # ExprTk reserved word declared as a scalar symbol.
        const_expr = es.parse_to_sympy("const * x", symbols={"const", "x"})
        assert const_expr == sp.Symbol("const") * sp.Symbol("x")
        # Bare built-in names without parens parse as symbols when symbols=None.
        assert es.parse_to_sympy("round + mod") == sp.Symbol("round") + sp.Symbol("mod")
        # Implicit product with model scalar.
        assert es.parse_to_sympy("k(3)", symbols={"k"}) == 3 * sp.Symbol("k")
        assert es.parse_to_sympy("k(3)") is None

    def test_deep_if_chain_and_deep_sum_are_iterative(self):
        # 400-link if chain exceeds Python's 200-paren parser limit and would
        # overflow naive recursion; to_sympy must build it iteratively.
        chain = "0"
        for i in range(400):
            chain = f"if(t<{i + 1},{i},({chain}))"
        tree = parse(chain)
        assert isinstance(tree, If)
        sym = es.to_sympy(tree)
        assert isinstance(sym, sp.Piecewise)
        assert sym.subs(sp.Symbol("t"), 0.5) == 399
        # Deep flat sum (2,000 terms) parses and converts iteratively.
        big_sum = "+".join(f"x{i % 20}" for i in range(2000))
        sym_sum = es.parse_to_sympy(big_sum)
        assert sym_sum == sum(100 * sp.Symbol(f"x{i}") for i in range(20))


# ─── SymPy -> Node (from_sympy / emit_sympy_exprtk / emit_sympy_c) ───────────


class TestFromSymPy:
    def test_numbers_and_large_rationals(self):
        # Huge rational whose numerator and denominator overflow double
        # individually, but whose ratio is finite.
        huge = sp.Rational(10**400, 3 * 10**400 + 1)
        node = es.from_sympy(huge, target="c", rewrites=False)
        assert float(to_exprtk(node)) == pytest.approx(1.0 / 3.0, rel=1e-15)
        # Integer / rational that truly overflows double must decline.
        with pytest.raises(es.NoTreeForm):
            es.from_sympy(sp.Integer(10**400), target="c", rewrites=False)
        with pytest.raises(es.NoTreeForm):
            es.from_sympy(sp.Rational(10**400, 3), target="c", rewrites=False)

    def test_nonfinite_derivative_and_unmapped_nodes_refused(self):
        x = sp.Symbol("x")
        bad = [
            sp.zoo,
            sp.oo,
            -sp.oo,
            sp.nan,
            sp.Derivative(sp.Function("f")(x), x),
            sp.Xor(x > 0, x < 1),
            sp.Implies(x > 0, x < 1),
            sp.Equivalent(x > 0, x < 1),
            sp.gamma(x),
            sp.Function("unknown_sympy_fn")(x),
        ]
        for expr in bad:
            assert es.emit_sympy_exprtk(expr) is None, expr
            assert es.emit_sympy_c(expr, lambda n: n) is None, expr

    def test_c_only_functions_and_mratio_dz(self):
        x, y, z = sp.symbols("x y z")
        for expr in (sp.asinh(x), sp.acosh(x), sp.atanh(x), sp.erf(x)):
            assert es.emit_sympy_exprtk(expr) is None
            c = es.emit_sympy_c(expr, lambda n: f"y_{n}")
            assert c is not None and "y_x" in c
        # mratio_dz is emitted as Call("mratio_dz", ...) -> bngsim_mratio_dz(...)
        mratio_dz = sp.Function("mratio_dz")(x, y, z)
        assert es.emit_sympy_exprtk(mratio_dz) is None
        tree = es.from_sympy(mratio_dz, target="c", rewrites=False)
        assert isinstance(tree, Call) and tree.name == "mratio_dz"
        c = es.emit_sympy_c(mratio_dz, lambda n: f"p_{n}", rewrites=False)
        assert c == "bngsim_mratio_dz(p_x, p_y, p_z)"
        # Normal rate-law to_c (without DERIVATIVE_C_CALLS) still refuses mratio_dz.
        from bngsim._expr_c import NoCForm

        with pytest.raises(NoCForm):
            to_c(tree, {"x": "p_x", "y": "p_y", "z": "p_z"})

    def test_powers_and_unevaluated_products(self):
        x, y, p, q = sp.symbols("x y p q")
        assert es.emit_sympy_c(x**3, str) == "bngsim_ipow(x, 3)"
        assert es.emit_sympy_exprtk(x**3) == "x^3"
        assert es.emit_sympy_c(x ** sp.Rational(1, 2), str) == "sqrt(x)"
        assert es.emit_sympy_c(x ** sp.Rational(-1, 2), str) == "1.0/sqrt(x)"
        assert es.emit_sympy_c(x**-1, str) == "1.0/x"
        # Unevaluated Mul preserves build order and explicit 1 factor.
        uneval = sp.Mul(p, q, sp.Integer(1), x**y, evaluate=False)
        assert es.emit_sympy_c(uneval, str) == "p*q*1.0*pow(x, y)"
        assert es.emit_sympy_exprtk(uneval) == "p*q*1*x^y"

    def test_min_max_nary_folds_to_binary_tree(self):
        a, b, c = sp.symbols("a b c")
        expr = sp.Max(a, b, c) + sp.Min(a, b, c)
        c_src = es.emit_sympy_c(expr, str)
        etk_src = es.emit_sympy_exprtk(expr)
        assert c_src is not None and "bngsim_max(" in c_src and "bngsim_min(" in c_src
        assert etk_src is not None and "max(" in etk_src and "min(" in etk_src
        assert es.parse_to_sympy(etk_src) == expr

    def test_deep_sympy_expression_is_iterative(self):
        # 500-deep nested Piecewise and 500-deep nested function calls exceed
        # naive Python recursion limits and must convert iteratively.
        t, x = sp.symbols("t x")
        pw = sp.Integer(0)
        for i in range(1, 501):
            pw = sp.Piecewise((sp.Integer(i), t < i + 1), (pw, True))
        c_pw = es.emit_sympy_c(pw, str, rewrites=False)
        assert c_pw is not None and c_pw.count("?") == 500

        nested = x
        for _ in range(500):
            nested = sp.sin(nested, evaluate=False)
        etk_nested = es.emit_sympy_exprtk(nested, rewrites=False)
        assert etk_nested is not None and etk_nested.count("sin(") == 500

    def test_unresolved_c_symbol_declines(self):
        x, y = sp.symbols("x y")
        assert es.emit_sympy_c(x + y, {"x": "y[0]"}.get) is None


# ─── _saturable_jacobian tree bridge ─────────────────────────────────────────


class TestSaturableTreeBridge:
    def test_saturable_to_expr_tree_and_emit(self):
        node = sj._parse("k * S^n / (K^n + S^n)", symbols={"k", "S", "K", "n"})
        deriv = sj._diff(node, "S")
        tree = sj.to_expr_tree(deriv)
        assert isinstance(tree, (Arith, Num, Sym, If))
        etk = sj.emit_exprtk(deriv)
        c = sj.emit_c(deriv, {"k": "p[0]", "K": "p[1]", "n": "p[2]", "S": "obs[0]"}.get)
        assert etk is not None and c is not None
        assert es.parse_to_sympy(etk) is not None
        assert "obs[0]" in c and "p[0]" in c

    def test_saturable_handles_reserved_parameter_name(self):
        # Parameter named `const` must stay on the native saturable path.
        out = sj.differentiate_rate_law_native("const * S / (K + S)", {}, {"S"}, {"const", "K"})
        assert out is not None and "S" in out
        c = sj.emit_c(out["S"], {"const": "p[0]", "K": "p[1]", "S": "obs[0]"}.get)
        assert c is not None and "p[0]" in c


# ─── End-to-end central-difference oracle ────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "rate1", "rate2"),
    [
        (
            "hill_and_time_switch",
            "if((time() < 1.5) and (Km > 0), Vmax*Atot^n/(Km^n + Atot^n), 0.1*Atot)",
            "kd*Btot",
        ),
        (
            "hill_and_bends",
            "Vmax*Atot^n/(Km^n + Atot^n)",
            "kd*max(Btot, 0.05) + 0.05*abs(Atot - Btot)",
        ),
    ],
)
def test_analytic_jacobian_and_sensitivity_match_central_difference(tmp_path, name, rate1, rate2):
    """Multi-construct models combining Hill saturation, conditional logic,
    abs/max bends, and a keyword-named derived parameter: verify both the
    analytic Jacobian and analytic sensitivity RHS against central differences."""
    net = f"""begin parameters
    1 lambda 0.4
    2 Vmax 2*lambda
    3 Km 1.5
    4 n 2.0
    5 kd 0.3
end parameters
begin species
    1 A() 2.5
    2 B() 0.5
end species
begin functions
    1 rate1() {rate1}
    2 rate2() {rate2}
end functions
begin reactions
    1 1 2 rate1
    2 2 0 rate2
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
"""
    path = tmp_path / f"{name}.net"
    path.write_text(net, encoding="utf-8")

    model = bngsim.Model.from_net(path)
    assert model.prepare_analytical_jacobian() is True, model.analytical_jacobian_status

    sample_times = [0.0, 0.5, 1.0, 2.5]
    params = ["lambda", "Km", "kd"]
    sim = bngsim.Simulator(
        bngsim.Model.from_net(path),
        method="ode",
        sensitivity_params=params,
    )
    res = sim.run(sample_times=sample_times, rtol=1e-12, atol=1e-14)
    assert sim.has_analytic_sens_rhs, sim.sens_rhs_decline_reason
    analytic = np.asarray(res.sensitivities)

    # Central finite difference for each sensitivity parameter.
    h = 1e-5
    for j, pname in enumerate(params):
        vals = []
        for sign in (+1.0, -1.0):
            m = bngsim.Model.from_net(path)
            base = float(m.get_param(pname))
            m.set_param(pname, base + sign * h)
            r = bngsim.Simulator(m, method="ode").run(
                sample_times=sample_times, rtol=1e-12, atol=1e-14
            )
            vals.append(np.asarray(r.species))
        fd = (vals[0] - vals[1]) / (2.0 * h)
        np.testing.assert_allclose(analytic[:, :, j], fd, rtol=1e-4, atol=1e-6)
        assert math.isfinite(float(np.max(np.abs(fd))))


def test_derived_mode_maps_ceiling_to_sympy_ceiling():
    """``_switch_sensitivity`` rewrites ``ceil(x)`` to ``ceiling(x)`` before
    passing a threshold through ``_prepare_derived_expr`` (``derived=True``)."""
    x = sp.Symbol("x")
    expr = es.parse_to_sympy("ceiling(x + 1)", derived=True)
    assert expr == sp.ceiling(x + 1)
    assert float(expr.subs(x, 1.2).evalf()) == 3.0


def test_clock_mode_preserves_mod_function_distinct_from_percent():
    """In ``clock_mode=True``, ``%`` becomes ``sp.Mod`` while ``mod(a, b)``
    stays an unapplied ``Function('mod')`` for the clock-step matcher."""
    t, p = sp.symbols("t p")
    pct = es.parse_to_sympy("t % p", clock_mode=True)
    fn = es.parse_to_sympy("mod(t, p)", clock_mode=True)
    assert pct == sp.Mod(t, p)
    assert fn == sp.Function("mod")(t, p)
    assert fn.func is sp.Function("mod")
