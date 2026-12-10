"""The expression tree printed as JAX-traceable Python (issue #1920, phase 2.3 of #1781).

The JAX right-hand side reads every model function body through this printer:
the text is read once into the tree (:func:`bngsim._expr_tree.parse`, given the
model's scalars), and :func:`to_jax` prints the tree as a single Python
expression using ``jax.numpy`` (``jnp``) and the helpers in
:mod:`bngsim._jax_rhs`. It replaces the string translator
(``_translate_expr_jax`` and its regex/AST passes).

**What it prints:**

* every numeric literal is a float (bare integers get ``.0``), so literal-only
  subexpressions such as ``1500^6`` do not overflow JAX's int64 parsing (#837);
* brackets go where Python's levels need them: ``a^b^c`` is right-associative,
  ``(a^b)^c`` is bracketed, and a comparison under a comparison (``a < b < c``)
  is bracketed so Python does not chain it (#734);
* ``and`` / ``&&`` / ``&`` and ``or`` / ``||`` / ``|`` become
  ``jnp.logical_and`` / ``jnp.logical_or`` so traced values are never asked for
  ``bool()`` (#579);
* every comparison, logical operator, and ``not()`` result that is read as a
  number (including the top-level return of a function body) is wrapped in
  ``jnp.where(cond, 1.0, 0.0)`` so ``(A>1)+(B>1)`` adds as ``2.0`` rather than
  JAX boolean OR ``1`` (#1495, #1496);
* an ``if()`` chain of two or more links through its false branches becomes one
  ``__bngsim_where_chain__(c1, v1, c2, v2, ..., f)`` call so long chains do
  not hit Python's 200-nested-parentheses compiler limit (#1814);
* ``x / (1 + b^n)`` and ``x / (b^n + 1)`` become
  ``x * __bngsim_inv_hill_power__(b, n)`` so saturating Hill denominators keep
  finite AD tangents (#838).
"""

from __future__ import annotations

from collections.abc import Mapping

from ._expr_tree import (
    CONSTANTS,
    AlgebraicEquation,
    Arith,
    Call,
    Compare,
    Const,
    Delay,
    Func,
    If,
    Logic,
    Neg,
    Node,
    Num,
    Sym,
    TableFunction,
    Time,
    fold,
)

__all__ = [
    "JAX_FUNCTIONS",
    "NoJaxForm",
    "to_jax",
]


class NoJaxForm(ValueError):
    """A part of a tree this printer has no JAX form for. ``what`` names it,
    and ``why`` says why."""

    def __init__(self, what: str, why: str) -> None:
        self.what = what
        self.why = why
        super().__init__(f"no JAX for {what}: {why}")


# ─── Engine functions and constants ───────────────────────────────────────────

# The engine's math functions that have a direct jax.numpy or helper spelling.
_MATH_FUNCS: dict[str, str] = {
    "ln": "jnp.log",
    "log": "jnp.log",
    "sqrt": "jnp.sqrt",
    "exp": "jnp.exp",
    "sin": "jnp.sin",
    "cos": "jnp.cos",
    "tan": "jnp.tan",
    "asin": "jnp.arcsin",
    "acos": "jnp.arccos",
    "atan": "jnp.arctan",
    "abs": "jnp.abs",
    "pow": "jnp.power",
    "rint": "__bngsim_rint__",
    "round": "__bngsim_round__",
    "trunc": "jnp.trunc",
    "floor": "jnp.floor",
    "ceil": "jnp.ceil",
    "log10": "jnp.log10",
    "log2": "jnp.log2",
    "sinh": "jnp.sinh",
    "cosh": "jnp.cosh",
    "tanh": "jnp.tanh",
    "asinh": "jnp.arcsinh",
    "acosh": "jnp.arccosh",
    "atanh": "jnp.arctanh",
    "sign": "jnp.sign",
    "sgn": "jnp.sign",
}

JAX_FUNCTIONS: frozenset[str] = frozenset({*_MATH_FUNCS, "max", "min", "not"})

_JAX_LOGIC: dict[str, str] = {
    "and": "jnp.logical_and",
    "&": "jnp.logical_and",
    "or": "jnp.logical_or",
    "|": "jnp.logical_or",
}

# ─── Precedence and boolean-to-double helpers ─────────────────────────────────

_ATOM = 100
_PY_LEVEL = {"cmp": 5, "+": 7, "-": 7, "*": 10, "/": 10, "neg": 11, "^": 12}


def _level(n: Node) -> int:
    if isinstance(n, Arith):
        return _PY_LEVEL.get(n.op, _ATOM)
    if isinstance(n, Neg):
        return _PY_LEVEL["neg"]
    if isinstance(n, Compare):
        return _PY_LEVEL["cmp"]
    return _ATOM


def _bool_valued(n: Node) -> bool:
    """Whether JAX evaluates ``n`` as a boolean array rather than a float."""
    return (
        isinstance(n, Compare)
        or (isinstance(n, Logic) and n.op in _JAX_LOGIC)
        or (isinstance(n, Func) and n.name == "not")
    )


def _number(n: Node, text: str) -> str:
    """``text``, the JAX expression for ``n``, where arithmetic or a return
    value reads it: a boolean-valued result becomes ``1.0`` or ``0.0`` (#1496)."""
    return f"jnp.where({text}, 1.0, 0.0)" if _bool_valued(n) else text


def _operand(n: Node, text: str, bracket: bool) -> str:
    """An operand read as a number: converted from boolean if needed, or
    bracketed if ``bracket``."""
    if _bool_valued(n):
        return _number(n, text)
    return f"({text})" if bracket else text


def _truth(n: Node, text: str) -> str:
    """An operand of a comparison: bracketed if it is a comparison itself,
    since Python chains ``a < b < c`` rather than left-folding it (#734)."""
    return f"({text})" if isinstance(n, Compare) else text


# ─── Hill denominator tracking ────────────────────────────────────────────────

_NO_HILL = ("none", "", "")


def _is_one_num(n: Node) -> bool:
    return isinstance(n, Num) and n.value == 1.0


def _if_chain(n: If, kids: list[str]) -> str:
    """``jnp.where(c, t, f)``, with an ``if()`` that is all of the false branch
    flattened into ``__bngsim_where_chain__(c1, t1, c2, t2, ..., f)`` (#1814)."""
    cond, then, other = kids
    t_str = _number(n.then, then)
    if isinstance(n.otherwise, If):
        prefix = (
            "__bngsim_where_chain__(" if isinstance(n.otherwise.otherwise, If) else "jnp.where("
        )
        return f"__bngsim_where_chain__({cond}, {t_str}, {other[len(prefix) :]}"
    return f"jnp.where({cond}, {t_str}, {_number(n.otherwise, other)})"


def _minmax(name: str, args: tuple[Node, ...], kids: list[str]) -> str:
    if len(kids) == 1:
        return f"({_number(args[0], kids[0])})"
    jnp_fn = "jnp.maximum" if name == "max" else "jnp.minimum"
    folded = f"{jnp_fn}({_number(args[0], kids[0])}, {_number(args[1], kids[1])})"
    for arg, kid in zip(args[2:], kids[2:], strict=True):
        folded = f"{jnp_fn}({folded}, {_number(arg, kid)})"
    return folded


# ─── The printer ──────────────────────────────────────────────────────────────

_NOT_A_NAME = "no jax.numpy equivalent is mapped for it"


def to_jax(node: Node | AlgebraicEquation, refs: Mapping[str, str]) -> str:
    """JAX-traceable Python expression for ``node``, returning a float64 array
    or float.

    ``refs`` maps each model name to its Python reference (``params[i]``,
    ``obs[k]``, ``func_<name>``). A bare ``time`` not in ``refs`` is the clock
    ``t``. Raises :class:`NoJaxForm` for any construct the JAX RHS does not
    implement.
    """
    if isinstance(node, AlgebraicEquation):
        raise NoJaxForm("an algebraic equation", "no engine solves one")

    def name_ref(name: str) -> str:
        ref = refs.get(name)
        if ref is not None:
            return ref
        if name == "time":
            return "t"
        raise NoJaxForm(repr(name), _NOT_A_NAME)

    def combine(
        n: Node, kids: list[str], hills: list[tuple[str, str, str]]
    ) -> tuple[str, tuple[str, str, str]]:
        if isinstance(n, Num):
            return (n.text + ".0" if n.text.isdigit() else n.text), _NO_HILL
        if isinstance(n, Sym):
            return name_ref(n.name), _NO_HILL
        if isinstance(n, Arith):
            left, right = kids
            if n.op == "^":
                l_str = _operand(n.left, left, _level(n.left) <= 12)
                r_str = _operand(n.right, right, _level(n.right) < 12)
                return f"{l_str}**{r_str}", ("pow", _number(n.left, left), _number(n.right, right))
            if n.op == "%":
                raise NoJaxForm("'%'", "the JAX RHS does not implement the % operator")
            if n.op == "/" and hills[1][0] == "one_plus_pow":
                _, base_str, exp_str = hills[1]
                l_str = _operand(n.left, left, _level(n.left) < 10)
                return f"{l_str}*__bngsim_inv_hill_power__({base_str}, {exp_str})", _NO_HILL
            lv = _PY_LEVEL[n.op]
            l_str = _operand(n.left, left, _level(n.left) < lv)
            r_str = _operand(n.right, right, _level(n.right) <= lv)
            if r_str.startswith("-") and n.op == "-":
                r_str = f"({r_str})"
            hill = _NO_HILL
            if n.op == "+":
                if _is_one_num(n.left) and hills[1][0] == "pow":
                    hill = ("one_plus_pow", hills[1][1], hills[1][2])
                elif _is_one_num(n.right) and hills[0][0] == "pow":
                    hill = ("one_plus_pow", hills[0][1], hills[0][2])
            return l_str + n.op + r_str, hill
        if isinstance(n, Neg):
            (text,) = kids
            return "-" + _operand(n.operand, text, _level(n.operand) != _ATOM), _NO_HILL
        if isinstance(n, If):
            return _if_chain(n, kids), _NO_HILL
        if isinstance(n, Func):
            if n.name in ("max", "min"):
                return _minmax(n.name, n.args, kids), _NO_HILL
            if n.name == "not":
                return f"jnp.logical_not({kids[0]})", _NO_HILL
            jnp_fn = _MATH_FUNCS.get(n.name)
            if jnp_fn is not None:
                args_str = ", ".join(_number(arg, k) for arg, k in zip(n.args, kids, strict=True))
                return f"{jnp_fn}({args_str})", _NO_HILL
            raise NoJaxForm(repr(n.name), _NOT_A_NAME)
        if isinstance(n, Compare):
            return _truth(n.left, kids[0]) + n.op + _truth(n.right, kids[1]), _NO_HILL
        if isinstance(n, Logic):
            jnp_op = _JAX_LOGIC.get(n.op)
            if jnp_op is None:
                raise NoJaxForm(repr(n.op), _NOT_A_NAME)
            return f"{jnp_op}({kids[0]}, {kids[1]})", _NO_HILL
        if isinstance(n, Const):
            if n.name == "_pi":
                return "jnp.pi", _NO_HILL
            if n.name == "_e":
                return "jnp.e", _NO_HILL
            return repr(CONSTANTS[n.name]), _NO_HILL
        if isinstance(n, Time):
            return "t", _NO_HILL
        if isinstance(n, Call):
            if n.args:
                raise NoJaxForm(
                    repr(n.name),
                    "it is a call with arguments, and the JAX RHS defines no user functions "
                    "with arguments",
                )
            return name_ref(n.name), _NO_HILL
        if isinstance(n, TableFunction):
            raise NoJaxForm("'tfun'", "the JAX RHS does not implement table functions")
        if isinstance(n, Delay):
            raise NoJaxForm("delay()", "no engine evaluates a delayed value")
        raise TypeError(f"not a node of the expression tree: {n!r}")

    def step(
        n: Node, children_out: list[tuple[str, tuple[str, str, str]]]
    ) -> tuple[str, tuple[str, str, str]]:
        return combine(n, [c for c, _ in children_out], [h for _, h in children_out])

    out: tuple[str, tuple[str, str, str]] = fold(node, step)  # type: ignore[arg-type,assignment]
    return _number(node, out[0])
