"""Direct tests for :mod:`bngsim._expr_jax` (issue #1920)."""

from __future__ import annotations

import numpy as np
import pytest
from bngsim._expr_jax import JAX_FUNCTIONS, NoJaxForm, to_jax
from bngsim._expr_tree import (
    BUILTIN_FUNCTIONS,
    CONSTANTS,
    AlgebraicEquation,
    Delay,
    Num,
    Sym,
    TableFunction,
    parse,
)

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

REFS = {"a": "obs[0]", "b": "obs[1]", "k": "params[0]", "f": "func_f"}
SCALARS = frozenset(REFS)


def _jax(expr: str) -> str:
    return to_jax(parse(expr, symbols=SCALARS), REFS)


def _eval_np(expr: str, a: float = 1.5, b: float = 0.7, k: float = 2.0, t: float = 3.0) -> float:
    from bngsim._jax_rhs import _jax_inv_hill_power, _jax_rint, _jax_round, _jax_where_chain

    ns = {
        "jnp": np,
        "obs": np.array([a, b], dtype=np.float64),
        "params": np.array([k], dtype=np.float64),
        "t": np.float64(t),
        "func_f": np.float64(4.0),
        "__bngsim_round__": _jax_round,
        "__bngsim_rint__": _jax_rint,
        "__bngsim_inv_hill_power__": _jax_inv_hill_power,
        "__bngsim_where_chain__": _jax_where_chain,
    }
    return float(eval(compile(_jax(expr), "<test>", "eval"), {"__builtins__": {}}, ns))  # noqa: S307


# ─── Functions, constants, and refusals ───────────────────────────────────────


def test_every_builtin_function_either_translates_or_raises_no_jax_form():
    supported = set()
    refused = set()
    for name, (lo, _hi) in BUILTIN_FUNCTIONS.items():
        args = ", ".join(["a"] * lo)
        expr = f"{name}({args})"
        try:
            _jax(expr)
            supported.add(name)
        except NoJaxForm:
            refused.add(name)
    assert supported == JAX_FUNCTIONS
    assert supported | refused == set(BUILTIN_FUNCTIONS)
    assert not (supported & refused)


@pytest.mark.parametrize("name", sorted(CONSTANTS))
def test_every_constant_translates(name):
    out = _jax(name)
    assert out


def test_true_and_false_evaluate_as_floats():
    assert _eval_np("true + false") == 1.0
    assert _eval_np("true + true") == 2.0


@pytest.mark.parametrize(
    ("node", "match"),
    [
        (TableFunction(index=None, file="x.tfun"), "tfun"),
        (Delay(Sym("a"), Num("1")), "delay"),
        (AlgebraicEquation(Sym("a")), "algebraic"),
    ],
)
def test_unsupported_nodes_raise_no_jax_form(node, match):
    with pytest.raises(NoJaxForm, match=match):
        to_jax(node, REFS)


@pytest.mark.parametrize("op", ["xor", "nand", "nor", "xnor"])
def test_unsupported_logic_ops_raise_no_jax_form(op):
    with pytest.raises(NoJaxForm, match=op):
        _jax(f"a {op} b")


def test_modulo_raises_no_jax_form():
    with pytest.raises(NoJaxForm, match="%"):
        _jax("a % b")


def test_call_with_args_and_unknown_sym_raise_no_jax_form():
    with pytest.raises(NoJaxForm, match="user_fn"):
        _jax("user_fn(a)")
    with pytest.raises(NoJaxForm, match="unknown_var"):
        _jax("unknown_var + 1")


# ─── Precedence, associativity, and booleans ─────────────────────────────────


@pytest.mark.parametrize(
    ("expr", "want"),
    [
        ("2^3^2", "2.0**3.0**2.0"),
        ("(2^3)^2", "(2.0**3.0)**2.0"),
        ("-a^2", "-(obs[0]**2.0)"),
        ("(-a)^2", "(-obs[0])**2.0"),
        ("a - b - k", "obs[0]-obs[1]-params[0]"),
        ("a - (b - k)", "obs[0]-(obs[1]-params[0])"),
        ("a / (b / k)", "obs[0]/(obs[1]/params[0])"),
        ("a < b < k", "jnp.where((obs[0]<obs[1])<params[0], 1.0, 0.0)"),
        ("a + (b > 0)", "obs[0]+jnp.where(obs[1]>0.0, 1.0, 0.0)"),
        ("(a > 0) + (b > 0)", "jnp.where(obs[0]>0.0, 1.0, 0.0)+jnp.where(obs[1]>0.0, 1.0, 0.0)"),
        ("exp(a > b)", "jnp.exp(jnp.where(obs[0]>obs[1], 1.0, 0.0))"),
        ("k / (1 + a^2)", "params[0]*__bngsim_inv_hill_power__(obs[0], 2.0)"),
        ("k / (a^2 + 1)", "params[0]*__bngsim_inv_hill_power__(obs[0], 2.0)"),
        ("time() + time", "t+t"),
    ],
)
def test_printed_forms(expr, want):
    assert _jax(expr) == want


def test_declared_time_symbol_is_separate_from_clock():
    refs = {**REFS, "time": "obs[1]"}
    out = to_jax(parse("time() + time", symbols=frozenset(refs)), refs)
    assert out == "t+obs[1]"


def test_if_chain_flattens_and_single_if_stays_where():
    assert _jax("if(a > 0, k, b)") == "jnp.where(obs[0]>0.0, params[0], obs[1])"
    chain = _jax("if(a > 1, k, if(b > 1, 2*k, 0))")
    assert chain == "__bngsim_where_chain__(obs[0]>1.0, params[0], obs[1]>1.0, 2.0*params[0], 0.0)"


# ─── End-to-end against Model.rhs under jax.jit ──────────────────────────────


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed")
@pytest.mark.parametrize(
    "expr",
    [
        "(A > 1) + (B > 0.5)",
        "exp(A > B) - (A < B < 3)",
        "-(A > B) + not(B > 2) * 3",
        "max(A, B, 2.5) - min(A, B, 0.5)",
        "if(A > 1 && B < 2, A^2, if(B > 0.5 || A < 0.2, B^0.5, 1.0))",
        "k / (1 + (A / 2)^3)",
        "rint(A) + round(B) + trunc(A) + floor(B) + ceil(A)",
        "log10(1 + A) + log2(1 + B) + sinh(B) + asinh(A) + sign(A - B)",
    ],
)
def test_jitted_jax_matches_interpreter(tmp_path, expr):
    import bngsim
    from bngsim._jax_rhs import generate_jax_rhs

    net = f"""begin parameters
    1 k 2.5
end parameters
begin species
    1 A() 1.7
    2 B() 0.8
end species
begin functions
    1 rate() {expr}
end functions
begin reactions
    1 1 2 rate
end reactions
begin groups
    1 A 1
    2 B 2
end groups
"""
    path = tmp_path / "model.net"
    path.write_text(net)
    m = bngsim.Model.from_net(str(path))
    rhs = jax.jit(generate_jax_rhs(m))
    p = jnp.array([m.get_param(n) for n in m.param_names], dtype=jnp.float64)
    for y_vals in ([1.7, 0.8], [0.1, 2.3], [2.5, 1.5]):
        y_np = np.array(y_vals, dtype=np.float64)
        f_eng = np.asarray(m.rhs(y_np, 1.25), dtype=np.float64)
        f_jax = np.asarray(rhs(jnp.array(y_vals, dtype=jnp.float64), jnp.float64(1.25), p))
        np.testing.assert_allclose(f_jax, f_eng, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed")
def test_check_rhs_against_engine_ignores_nan_propensity_on_unrelated_species(tmp_path):
    """A NaN propensity on one reaction must not poison unrelated species'
    gross-flux tolerances via dense ``0.0 * NaN`` matmul."""
    import bngsim
    from bngsim._jax_rhs import check_rhs_against_engine, generate_jax_rhs

    net = """begin parameters
    1 k1 1.0
end parameters
begin species
    1 A() 1.0
    2 B() 1.0
    3 C() 1.0
end species
begin functions
    1 bad() log(-1.0 - C)
end functions
begin reactions
    1 1 2 k1
    2 3 3 bad
end reactions
begin groups
    1 C 3
end groups
"""
    path = tmp_path / "nan_unrelated.net"
    path.write_text(net)
    m = bngsim.Model.from_net(str(path))
    rhs = generate_jax_rhs(m)
    check_rhs_against_engine(m, rhs)
