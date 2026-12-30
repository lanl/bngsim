"""bngsim._jax_rhs — JAX-based ODE RHS and AD Jacobian for BNGsim.

Generates a JAX-traced RHS function from a built model, then uses
``jax.jacfwd`` to compute exact dense Jacobians via automatic
differentiation. This provides exact Jacobians for ALL rate law types
(Elementary, Functional, MichaelisMenten) without manual derivatives.

Architecture:
  1. generate_jax_rhs(model) -> Callable: build a JAX RHS from codegen_data()
  2. generate_jax_jacobian(model) -> Callable: jacfwd(rhs) wrapper
  3. screen_for_discontinuities(model) -> list: Check for floor/ceil/etc.

Each takes a :class:`bngsim.Model` or the path of a ``.net`` file, which is
loaded with :meth:`bngsim.Model.from_net`. Until issue #803 step 4 the path was
re-read here by codegen's private ``.net`` parser, a second reading of the file
that disagreed with the loader's (#608, #784) — and the JAX RHS was wrong on 249
of 767 corpus networks, most of them because a synthesis reaction's null
reactant multiplied the rate by the last species.

The JAX Jacobian is fed back to CVODE via the existing user-Jacobian
callback mechanism (dense matrix). JAX runs on CPU only.

Optional dependency: ``pip install bngsim[jax]``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from collections.abc import Container, Mapping
from typing import Any

from bngsim import _notices
from bngsim._codegen import (
    _RATEOF_PREFIX,
    CodegenDeclined,
    _net_multiplicity,
    _topological_function_order,
)
from bngsim._expr_jax import NoJaxForm, to_jax
from bngsim._expr_tree import ExpressionSyntaxError, parse

logger = logging.getLogger("bngsim")

# ─── Availability check ─────────────────────────────────────────────────────

_JAX_AVAILABLE: bool | None = None


def jax_available() -> bool:
    """Check if JAX is importable (cached).

    Also enables 64-bit precision (required for CVODE compatibility).
    """
    global _JAX_AVAILABLE
    if _JAX_AVAILABLE is None:
        try:
            import jax

            # Enable 64-bit precision — CVODE uses double, and float32
            # Jacobians would corrupt Newton convergence.
            jax.config.update("jax_enable_x64", True)
            import jax.numpy  # noqa: F401

            _JAX_AVAILABLE = True
        except ImportError:
            _JAX_AVAILABLE = False
    return _JAX_AVAILABLE


# ─── Discontinuity screening ────────────────────────────────────────────────

# Functions that produce useless AD gradients (piecewise constant).
_DISCONTINUOUS_FUNCS = {"floor", "ceil", "rint", "round", "Heaviside"}


def screen_for_discontinuities(model: Any) -> list[str]:
    """Scan function expressions for constructs that defeat AD.

    Returns a list of problematic function names found, or empty list
    if the model is safe for JAX AD. ``model`` is a :class:`bngsim.Model` or a
    ``.net`` path (see the module docstring).
    """
    problems = []
    for f in _codegen_data(_as_model(model))["functions"]:
        for disc_fn in _DISCONTINUOUS_FUNCS:
            if re.search(rf"\b{disc_fn}\b", f["expression"]):
                problems.append(f"function '{f['name']}' uses {disc_fn}()")
    return problems


# ─── The built model, and what the JAX RHS implements of it ─────────────────


def _as_model(model: Any) -> Any:
    """A built model: the argument itself, or the ``.net`` file at that path loaded
    with :meth:`bngsim.Model.from_net` -- never a second reading of the file."""
    if isinstance(model, (str, os.PathLike)):
        from bngsim._model import Model

        return Model.from_net(os.fspath(model))
    return model


def _codegen_data(model: Any) -> dict:
    return (model._core if hasattr(model, "_core") else model).codegen_data()


def _use_auto_jacobian(message: str) -> ValueError:
    """A refusal of the JAX RHS that tells the caller to use ``jacobian='auto'``:
    a :class:`~bngsim.UsageError` (a ``ValueError``, as it was raised before it
    had a type; issue #1702)."""
    from bngsim._error_codes import pass_argument
    from bngsim._exceptions import UsageError

    return UsageError(message, remedies=[pass_argument("jacobian", "auto")])


def _refuse_unsupported(data: dict) -> None:
    """Raise ``ValueError`` naming the first construct the JAX RHS does not implement.

    It implements what a ``.net`` model contains -- measured, not assumed: over the
    774 corpus networks of up to 1,000 reactions, every reaction and species field
    of ``codegen_data()`` sits at one value except the rate-law type and ``fixed``
    (issue #803). That is Elementary, Functional and Michaelis-Menten reactions
    with a stat factor and the reactant factor applied, fixed species, observables
    over unit-volume species, and functions of parameters, observables, species and
    other functions. Everything else the engine's RHS handles -- compartment
    volumes, amount-valued species, per-species volume scaling, rate rules, rateOf,
    table functions -- is refused here rather than approximated, whatever the
    model was loaded from.
    """

    def refuse(what: str) -> None:
        raise _use_auto_jacobian(
            f"the JAX RHS (jacobian='jax', run_diffrax) does not implement {what}. "
            "Use jacobian='auto' (the default), which evaluates this model through the "
            "engine instead."
        )

    for s in data["species"]:
        name = s["name"]
        if s.get("amount_valued", False):
            refuse(f"an amount-valued species ({name})")
        if float(s.get("volume_factor", 1.0)) != 1.0:
            refuse(f"a species in a compartment of size other than 1 ({name})")
        if int(s.get("volume_param_idx0", -1)) >= 0 or int(s.get("ode_live_volume_idx0", -1)) >= 0:
            refuse(f"a species whose compartment size is a parameter or a state ({name})")
    function_names = {f["name"] for f in data["functions"]}
    for r in data["reactions"]:
        if r["type"] not in ("elementary", "functional", "mm"):
            refuse(f"a reaction of type {r['type']!r}")
        if r["type"] == "mm":
            # A rate constant that is also a function's name (the #266 shape): the
            # engine reads the live function there, and the JAX RHS the parameter row.
            for i in r["rate_param_indices"]:
                name = data["parameters"][int(i)]["name"]
                if name in function_names:
                    refuse(f"a Michaelis-Menten rate constant that a function defines ({name})")
        if not r.get("apply_species_factor", True):
            refuse("a reaction whose kinetic law carries its own reactant factor (SBML)")
        if r.get("per_species_volume_scaling", False):
            refuse("a cross-compartment reaction (per-species volume scaling)")
        if r.get("is_rate_rule_ode", False):
            refuse("a rate rule")
    if data.get("table_functions"):
        refuse("a table function (tfun)")
    for f in data["functions"]:
        if _RATEOF_PREFIX in f["expression"]:
            refuse(f"rateOf (function {f['name']})")
        if "%" in f["expression"]:
            # ExprTk's % is C's fmod; Python's, which the translated text would
            # use, is floor-mod, and the two differ on a negative operand.
            refuse(f"the % operator (function {f['name']})")


# ─── Expression printer (.net expression -> JAX/Python) ────────────────────


def _jax_names(
    param_names: Mapping[str, int],
    obs_names: Mapping[str, int],
    func_names: Mapping[str, str] | set[str] | list[str],
) -> tuple[dict[str, str], frozenset[str]]:
    """Map model parameter, observable, and function names to their JAX RHS
    references, built once per :func:`generate_jax_rhs` call.

    Precedence matches the engine: parameters < observables < functions.
    """
    refs: dict[str, str] = {}
    for name, idx in param_names.items():
        refs[name] = f"params[{idx}]"
    for name, idx in obs_names.items():
        refs[name] = f"obs[{idx}]"
    if isinstance(func_names, Mapping):
        refs.update(func_names)
    else:
        for name in func_names:
            refs[name] = f"func_{_safe_py_name(name)}"
    return refs, frozenset(refs)


def _expr_to_jax(expr: str, refs: Mapping[str, str], scalars: Container[str]) -> str:
    """Parse ``expr`` into the expression tree and print it for JAX.

    Raises :class:`~bngsim.UsageError` (telling the caller to use
    ``jacobian='auto'``) when the tree cannot read ``expr`` or :func:`to_jax`
    has no JAX form for a construct in it.
    """
    try:
        return to_jax(parse(expr, symbols=scalars), refs)
    except ExpressionSyntaxError as exc:
        raise _use_auto_jacobian(
            f"jacobian='jax' cannot read the expression {expr!r}: "
            f"{exc.reason} at offset {exc.position}. "
            "Use jacobian='auto' (the default), which evaluates this model through "
            "the engine instead."
        ) from exc
    except NoJaxForm as exc:
        raise _use_auto_jacobian(
            f"jacobian='jax' cannot translate {exc.what} "
            f"in the expression {expr!r}: {exc.why}. "
            "Use jacobian='auto' (the default), which evaluates this model through "
            "the engine instead."
        ) from exc


def _jax_inv_hill_power(x: Any, n: Any) -> Any:
    """Evaluate ``1 / (1 + x**n)`` without overflowing for positive ``x``.

    JAX's derivative of the direct power can become ``inf/inf`` even while the
    Hill fraction itself has cleanly saturated to zero (issue #838). For
    positive bases, with ``z = n*log(x) = log(x**n)``, the fraction is
    ``1/(1 + e^z)`` for ``z <= 0`` and ``e^-z/(1 + e^-z)`` for ``z > 0``. Each
    exponential is at most 1, so neither the value nor its tangent overflows,
    and neither form subtracts from 1: ``sigmoid(-z)`` has the same value, but
    its tangent ``s*(1 - s)`` cancels to 0 once ``x**n`` drops below ~1e-16,
    where the true derivative ``-n*x**(n-1)`` can be huge (x = 1e-300, n = 0.5).
    Keep the direct expression for non-positive bases, where logarithms would
    change the real-valued behavior of integer powers. Every branch reads masked
    inputs, ``n`` included, so the branch not taken cannot leak a NaN tangent or
    cotangent through ``where`` (``0**n`` is inf for a negative ``n``), and this
    stays elementwise under ``vmap``, unlike ``lax.cond``.
    """
    import jax.numpy as jnp

    pos = x > 0.0
    z = n * jnp.log(jnp.where(pos, x, 1.0))
    low = z <= 0.0
    p = jnp.exp(jnp.where(low, z, 0.0))  # x**n, at most 1
    q = jnp.exp(-jnp.where(low, 0.0, z))  # x**-n, below 1
    positive = jnp.where(low, 1.0 / (1.0 + p), q / (1.0 + q))
    direct = 1.0 / (1.0 + jnp.power(jnp.where(pos, 0.0, x), jnp.where(pos, 1.0, n)))
    return jnp.where(pos, positive, direct)


# The engine's two roundings, neither of which jax.numpy spells. jnp.round
# rounds a half to EVEN, so mapping either name onto it moved every exact half:
# round(2.5) came out 2 here and 3 in the engine. They are not each other
# either. `rint` is BNG's floor(x + 0.5) (expr_compat::rint in
# src/expression.cpp, issue #771), so a half always rounds up: rint(-2.5) is -2.
# `round` is C's round (RoundFunction in src/expression.cpp, issue #684): a
# half rounds away from zero, round(-2.5) is -3. They agree at and above zero,
# except where rint's x + 0.5 itself rounds: rint(0.49999999999999994) is 1,
# round of it 0. The RHS namespace binds them as helpers.
def _jax_round(x: Any) -> Any:
    """The engine's ``round``: C's ``round``, a half away from zero.

    Not ``floor(x + 0.5)`` and its mirror below zero: that addition can round,
    and ``x - trunc(x)`` cannot."""
    import jax.numpy as jnp

    t = jnp.trunc(x)
    return jnp.where(jnp.abs(x - t) >= 0.5, t + jnp.sign(x), t)


def _jax_rint(x: Any) -> Any:
    """The engine's ``rint``: BNG's ``floor(x + 0.5)``, a half rounded up."""
    import jax.numpy as jnp

    return jnp.floor(x + 0.5)


def _jax_where_chain(*links: Any) -> Any:
    """``jnp.where(c1, v1, jnp.where(c2, v2, ... f))`` of ``(c1, v1, c2, v2, ...,
    f)``: an ``if()`` chain (:func:`_flatten_if_chains`), built inside out as the
    nested text would be."""
    import jax.numpy as jnp

    value = links[-1]
    for i in range(len(links) - 3, -1, -2):
        value = jnp.where(links[i], links[i + 1], value)
    return value


#: The name :func:`_flatten_if_chains` writes a chain as.
_WHERE_CHAIN = "__bngsim_where_chain__"

_JAX_HELPERS: dict[str, Any] = {
    "__bngsim_round__": _jax_round,
    "__bngsim_rint__": _jax_rint,
    "__bngsim_inv_hill_power__": _jax_inv_hill_power,
    _WHERE_CHAIN: _jax_where_chain,
}


def _safe_py_name(name: str) -> str:
    """Convert a BNG name to a safe Python identifier."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


# ─── JAX RHS generator ──────────────────────────────────────────────────────


def generate_jax_rhs(model: Any) -> Any:
    """Generate a JAX-traced RHS function from a built model.

    The returned function has signature::

        rhs(y: jnp.ndarray, t: float, params: jnp.ndarray) -> jnp.ndarray

    where y is species (n_species,), params is (n_params,) in the model's
    parameter order (``param_names``, derived parameters included at their
    evaluated values), and the return is dydt (n_species,).

    All operations use jnp so the function is JAX-traceable for AD.

    Parameters
    ----------
    model : Model or str
        The built model, or a ``.net`` path loaded with ``Model.from_net``.

    Returns
    -------
    Callable
        JAX-traceable RHS function.

    Raises
    ------
    ImportError
        If JAX is not installed.
    ValueError
        If the model uses a construct the JAX RHS does not implement (see
        ``_refuse_unsupported``) or an expression it cannot translate.
    """
    if not jax_available():
        from bngsim._error_codes import install
        from bngsim._exceptions import DependencyError

        raise DependencyError(
            "JAX is required for jacobian='jax'. Install with: pip install jax jaxlib",
            remedies=[install("jax", command="pip install jax jaxlib")],
        )

    import jax.numpy as jnp

    data = _codegen_data(_as_model(model))
    _refuse_unsupported(data)
    params_list = data["parameters"]
    species_list = data["species"]
    reactions = data["reactions"]
    observables = data["observables"]
    functions = data["functions"]

    n_sp = len(species_list)
    n_params = len(params_list)

    # Index maps, all 0-based, from the loader's own reading of the model.
    param_idx = {p["name"]: i for i, p in enumerate(params_list)}
    obs_idx = {o["name"]: k for k, o in enumerate(observables)}
    func_names_set = {f["name"] for f in functions}
    func_order = [f["name"] for f in functions]
    fixed_sp = frozenset(i for i, s in enumerate(species_list) if s["fixed"])

    # obs[k] = sum_j W[k, j] * y[j]. A model with no observables gets a (0, n)
    # matrix, whose product with y is an empty vector -- not a (0,) array that the
    # matmul rejects, which is what the .net path built (issue #803).
    obs_weights = [[0.0] * n_sp for _ in observables]
    for k, o in enumerate(observables):
        for sp_i, factor in o["entries"]:
            obs_weights[k][int(sp_i)] += float(factor)
    obs_w_array = jnp.array(obs_weights, dtype=jnp.float64).reshape(len(observables), n_sp)

    # Functions in dependency order, so one that reads another declared after it
    # sees its value (issue #699 on the .net path). The value is the guarded
    # ``eval_expression`` where the loader provides one (GH #333), as in the
    # compiled RHS.
    try:
        order = _topological_function_order(list(functions))
    except CodegenDeclined as exc:
        from bngsim._exceptions import UsageError

        raise UsageError(f"the JAX RHS cannot order this model's functions: {exc}") from exc
    refs, scalars = _jax_names(param_idx, obs_idx, func_order)
    func_exprs = []
    for i in order:
        f = functions[i]
        expr = f.get("eval_expression") or f["expression"]
        jax_expr = _expr_to_jax(expr, refs, scalars)
        func_exprs.append((f["name"], compile(jax_expr, f"<jax:{f['name']}>", "eval")))

    rxn_data = []
    for r in reactions:
        reactants = [int(i) for i in r["reactants"]]
        products = [int(i) for i in r["products"]]
        sf = float(r["stat_factor"])
        rate_params = [int(i) for i in r["rate_param_indices"]]
        if r["type"] == "elementary":
            if not rate_params:
                raise ValueError("the JAX RHS found an elementary reaction with no rate constant")
            kind: tuple = ("elementary", rate_params[0], sf)
        elif r["type"] == "functional":
            if r["function_name"] not in func_names_set:
                raise ValueError(
                    f"the JAX RHS found a reaction driven by an unknown function "
                    f"{r['function_name']!r}"
                )
            kind = ("functional", r["function_name"], sf)
        else:  # "mm"; _refuse_unsupported admits no other type
            if len(rate_params) < 2 or len(reactants) < 2:
                raise ValueError("the JAX RHS found a malformed Michaelis-Menten reaction")
            kind = ("mm", rate_params[0], rate_params[1], sf)
        rxn_data.append((reactants, products, kind))

    def rhs(y, t, params):
        """JAX-traced ODE RHS: dy/dt = f(y, t, params)."""
        obs = obs_w_array @ y

        # Evaluate functions in dependency order
        func_vals = {}
        for fname, code in func_exprs:
            local_ns = {
                **_JAX_HELPERS,
                "jnp": jnp,
                "t": t,
                "params": params,
                "obs": obs,
                "y": y,
            }
            # Add previously computed functions
            for prev_name, prev_val in func_vals.items():
                local_ns[f"func_{_safe_py_name(prev_name)}"] = prev_val
            func_vals[fname] = eval(code, {"__builtins__": {}}, local_ns)  # noqa: S307

        dydt = jnp.zeros(n_sp, dtype=y.dtype)
        for reactants, products, kind in rxn_data:
            if kind[0] == "elementary":
                _, p_i, sf = kind
                rate = params[p_i] * sf
                for ri in reactants:
                    rate = rate * y[ri]
            elif kind[0] == "functional":
                _, fname, sf = kind
                rate = func_vals[fname] * sf
                for ri in reactants:
                    rate = rate * y[ri]
            else:
                _, kcat_i, km_i, sf = kind
                kcat = params[kcat_i]
                km = params[km_i]
                e = y[reactants[0]]
                s = y[reactants[1]]
                # Stable positive root of x² − delta·x − km·s = 0 (GH #89):
                # ½(delta + D) cancels for delta < 0, so that branch uses the
                # conjugate form. The denominator is masked before the divide
                # so the unselected branch cannot inject a NaN into a tangent.
                delta = s - km - e
                d_mm = jnp.sqrt(delta * delta + 4.0 * km * s)
                neg = delta < 0.0
                denom = jnp.where(neg, d_mm - delta, 1.0)
                s_free = jnp.where(neg, 2.0 * km * s / denom, 0.5 * (delta + d_mm))
                # GH #93: no clamp on s_free (it is negative exactly when s
                # is, and the rate continues smoothly there), but the rate's
                # denominator is guarded — it vanishes when km*e == 0. Masked
                # before the divide for the same reason as above: an unmasked
                # 0/0 in the unselected branch NaNs the tangent.
                kps = km + s_free
                live = kps > 0.0
                rate = jnp.where(live, sf * kcat * s_free * e / jnp.where(live, kps, 1.0), 0.0)

            # One update per species of its net change times the rate, as the
            # C++ right-hand side and the C emitter do: a coefficient is one
            # index entry per unit, and a million entries is a million traced ops
            # (issue #801); and a species on both sides of the reaction in equal
            # numbers has zero times the rate in its derivative: nothing, unless
            # the rate is not finite.
            for si, c in _net_multiplicity(reactants, products):
                m = abs(c)
                term = rate if m == 1 else m * rate
                dydt = dydt.at[si].add(term if c > 0 else -term)

        for si in fixed_sp:
            dydt = dydt.at[si].set(0.0)

        return dydt

    # Attach metadata (function attributes — Any-typed to satisfy mypy)
    rhs_obj: Any = rhs
    rhs_obj.n_species = n_sp
    rhs_obj.n_params = n_params
    rhs_obj.fixed_species = fixed_sp

    return rhs_obj


#: When ``check_rhs_against_engine`` is not told the horizon (``jacobian="jax"``,
#: whose ``run()`` has not been called yet): a spread, so a time-dependent rate law
#: that goes wrong only past ``t = 0`` is seen.
_CHECK_TIMES = (0.0, 1.7, 13.0, 250.0)


def check_rhs_against_engine(model: Any, rhs: Any, times: Any = None) -> None:
    """Raise ``ValueError`` unless the JAX RHS matches the engine's.

    ``_refuse_unsupported`` names every construct the JAX RHS is known not to
    implement; this catches one it does not know about. It compares against
    :meth:`bngsim.Model.rhs` -- the interpreted RHS the solver integrates -- at
    three strictly positive states (so no rate term vanishes into a zero species)
    and at each of ``times`` (default ``_CHECK_TIMES``; ``run_diffrax`` passes
    points across its own interval), so a time-dependent rate law that goes wrong
    only later is seen too. A mismatch refuses rather than hand the caller a
    Jacobian, or a trajectory, for a different model.

    Each species is held to 1e-7 of its own gross flux -- the sum of ``|rate|``
    over every reaction it takes part in, catalysts included -- far above
    roundoff and far below any semantic difference. A scale shared by every
    species let a fast reaction hide a 4x error on a slow one (issue #803).
    Values equal on both sides agree, infinities included; two NaNs agree.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    core = model._core
    data = _codegen_data(model)
    n_sp = len(data["species"])
    # Gross incidence: each appearance on either side, so `A -> A + B` counts A.
    # Accumulate sparsely rather than via dense matmul so a NaN or Inf propensity
    # on one reaction (0.0 * NaN == NaN) does not poison unrelated species' tolerances.
    rxn_sp_list: list[int] = []
    rxn_id_list: list[int] = []
    rxn_mult_list: list[float] = []
    for j, r in enumerate(data["reactions"]):
        counts: dict[int, int] = {}
        for i in list(r["reactants"]) + list(r["products"]):
            si = int(i)
            counts[si] = counts.get(si, 0) + 1
        for si, cnt in counts.items():
            rxn_sp_list.append(si)
            rxn_id_list.append(j)
            rxn_mult_list.append(float(cnt))
    rxn_sp = np.array(rxn_sp_list, dtype=np.intp)
    rxn_id = np.array(rxn_id_list, dtype=np.intp)
    rxn_mult = np.array(rxn_mult_list, dtype=np.float64)

    y0 = np.abs(np.asarray(core.get_initial_state(), dtype=np.float64))
    rng = np.random.default_rng(803)
    scale = max(float(y0.max(initial=0.0)), 1.0)
    states = [
        y0 * (1.0 + 0.25 * rng.random(n_sp)) + 0.1 * scale * (0.5 + rng.random(n_sp)),
        y0 * rng.random(n_sp) + 0.5 * scale * rng.random(n_sp) + 1e-3 * scale,
        scale * (1.0 + 2.0 * rng.random(n_sp)),
    ]
    ts = [float(t) for t in (_CHECK_TIMES if times is None else times)]
    if not core.functions_use_time:
        ts = ts[:1]  # nothing reads the clock, so one time says it all
    ys = np.array([y for y in states for _ in ts], dtype=np.float64)
    tt = np.array([t for _ in states for t in ts], dtype=np.float64)
    p = np.array([core.get_param(n) for n in core.param_names], dtype=np.float64)
    # Never jit: a compile cost more than the check (5.3 s -> 8.8 s of setup at
    # 1,000 reactions). At 1,032 reactions an eager evaluation is 0.29 s a point
    # and a vmap pass a flat 1.6 s, so a few points go eagerly and many in one pass.
    pj = jnp.asarray(p)
    if len(ys) <= 5:
        f_jax_all = np.array(
            [np.asarray(rhs(jnp.asarray(y), t, pj)) for y, t in zip(ys, tt, strict=True)]
        )
    else:
        f_jax_all = np.asarray(
            jax.vmap(rhs, in_axes=(0, 0, None))(jnp.asarray(ys), jnp.asarray(tt), pj)
        )
    f_jax_all = f_jax_all.astype(np.float64)
    names = list(model.species_names)
    for y, t, f_jax in zip(ys, tt, f_jax_all, strict=True):
        f_eng = np.asarray(model.rhs(y, t), dtype=np.float64)
        abs_props = np.abs(np.asarray(model.propensities(y, t), dtype=np.float64))
        gross = np.zeros(n_sp, dtype=np.float64)
        if len(rxn_sp):
            np.add.at(gross, rxn_sp, rxn_mult * abs_props[rxn_id])
        finite = gross[np.isfinite(gross)]
        # XLA rounds a value below the least normal double to 0, as exp(-740) is.
        tol = 1e-7 * gross + 1e-12 * float(finite.max(initial=0.0)) + np.finfo(np.float64).tiny
        agree = (
            (f_jax == f_eng) | (np.isnan(f_eng) & np.isnan(f_jax)) | (np.abs(f_jax - f_eng) <= tol)
        )
        if not agree.all():
            i = int(np.argmin(agree))
            raise _use_auto_jacobian(
                f"the JAX RHS disagrees with the engine's for species {names[i]} at "
                f"t = {t:g} (JAX {f_jax[i]!r}, engine {f_eng[i]!r}), so it would "
                "describe a different model; refusing. Use jacobian='auto' (the default)."
            )


# ─── JAX Jacobian wrapper ───────────────────────────────────────────────────


def generate_jax_jacobian(model: Any) -> Any:
    """Generate a JAX AD Jacobian function from a built model.

    Returns a function::

        jac_fn(y: ndarray, t: float, params: ndarray) -> ndarray

    that computes the exact N×N dense Jacobian ∂f/∂y via forward-mode AD.

    Parameters
    ----------
    model : Model or str
        The built model, or a ``.net`` path loaded with ``Model.from_net``.

    Returns
    -------
    Callable
        Function that returns (n_species, n_species) Jacobian matrix.

    Raises
    ------
    ImportError
        If JAX is not installed.
    ValueError
        If the model uses a construct the JAX RHS does not implement.

    A model whose functions use floor/ceil/etc. is built, with a logged warning:
    its Jacobian is zero across each step, which costs CVODE step size, not
    correctness.
    """
    if not jax_available():
        from bngsim._error_codes import install
        from bngsim._exceptions import DependencyError

        raise DependencyError(
            "JAX is required for jacobian='jax'. Install with: pip install jax jaxlib",
            remedies=[install("jax", command="pip install jax jaxlib")],
        )

    # Screen for discontinuities — warn but don't reject.
    # CVODE uses the Jacobian for Newton convergence, not solution
    # correctness. A locally-zero Jacobian at a discontinuity just
    # means CVODE takes smaller steps there (same as FD behavior).
    model = _as_model(model)
    problems = screen_for_discontinuities(model)
    if problems:
        _notices.log(
            logger,
            "jax.zero_gradients",
            "Model functions may produce zero JAX AD gradients at "
            "discontinuities (CVODE will adapt step size):\n  %s",
            "\n  ".join(problems),
        )

    import jax

    rhs = generate_jax_rhs(model)

    # Forward-mode AD: differentiate RHS w.r.t. y (argnums=0)
    # Returns (n_species, n_species) Jacobian matrix
    jac_fn_raw = jax.jacfwd(rhs, argnums=0)

    def jac_fn(y, t, params):
        """Compute dense Jacobian J[i][j] = ∂f_i/∂y_j."""
        return jac_fn_raw(y, t, params)

    # Attach metadata (function attributes — Any-typed to satisfy mypy)
    jac_fn_obj: Any = jac_fn
    jac_fn_obj.n_species = rhs.n_species
    jac_fn_obj.n_params = rhs.n_params
    jac_fn_obj.rhs = rhs

    return jac_fn_obj


# ─── Prepare JAX Jacobian for CVODE ─────────────────────────────────────────


def prepare_jax_jacobian(model: Any) -> tuple:
    """Prepare a JAX Jacobian evaluator for use with CVODE.

    Returns a tuple (jac_fn, n_species) where jac_fn is a callable that
    takes (y_flat, t, param_flat) and returns a flat column-major Jacobian
    array, the layout CVODE's dense matrix uses.

    The JAX RHS is first checked against the engine's
    (:func:`check_rhs_against_engine`), so a model it would misdescribe is
    refused rather than solved with a Jacobian of some other system.

    Parameters
    ----------
    model : Model or str
        The built model, or a ``.net`` path loaded with ``Model.from_net``.

    Returns
    -------
    tuple
        (evaluate_jacobian, n_species) where evaluate_jacobian is
        a callable (y_flat, t, param_flat) -> flat_jac_array.
    """
    if not jax_available():
        from bngsim._error_codes import install
        from bngsim._exceptions import DependencyError

        raise DependencyError(
            "JAX is required for jacobian='jax'. Install with: pip install jax jaxlib",
            remedies=[install("jax", command="pip install jax jaxlib")],
        )

    import jax
    import jax.numpy as jnp
    import numpy as np

    model = _as_model(model)
    jac_fn = generate_jax_jacobian(model)
    check_rhs_against_engine(model, jac_fn.rhs)
    n_sp = jac_fn.n_species

    # JIT-compile for speed
    jac_fn_jit = jax.jit(jac_fn)

    # Warm up with dummy data to trigger compilation
    dummy_y = jnp.ones(n_sp, dtype=jnp.float64)
    dummy_p = jnp.ones(jac_fn.n_params, dtype=jnp.float64)
    # warmup may fail with dummy params; that's OK
    with contextlib.suppress(Exception):
        _ = jac_fn_jit(dummy_y, 0.0, dummy_p)

    def evaluate_jacobian(y_flat, t, param_flat):
        """Evaluate Jacobian, return column-major flat array for CVODE.

        CVODE dense matrix is column-major (Fortran order).
        """
        y_jax = jnp.array(y_flat, dtype=jnp.float64)
        p_jax = jnp.array(param_flat, dtype=jnp.float64)
        J = jac_fn_jit(y_jax, t, p_jax)
        # J is (n_sp, n_sp) with J[i][j] = df_i/dy_j
        # CVODE dense matrix is column-major: column j, row i
        # np.asfortranarray gives column-major layout
        J_np = np.asarray(J, dtype=np.float64)
        return J_np.flatten(order="F")

    return evaluate_jacobian, n_sp
