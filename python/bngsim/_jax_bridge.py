"""bngsim._jax_bridge — JAX custom_jvp bridge for differentiable ODE solving.

Registers BNGsim's CVODE ODE solver as a JAX custom primitive with a
``custom_jvp`` rule that dispatches the forward-mode Jacobian-vector
product to CVODES forward sensitivities. This gives:

- **CVODE-quality numerics** (0.1ms per solve, 4 orders of magnitude
  faster than Diffrax)
- **Exact sensitivities** (CVODES forward method, same integration
  direction, no adjoint brittleness)
- **JAX composability** (automatic chain rule, ``jax.grad``,
  ``jax.value_and_grad``, ``jax.jacfwd``)

Architecture:
  1. ``differentiable_solve()`` — public API, accepts keyword solver opts
  2. ``_solve_core()`` — ``@jax.custom_jvp`` primitive (only ``params``
     is differentiable; model, t_span, n_points, opts are non-diff)
  3. ``_solve_core_jvp()`` — JVP rule: runs CVODES once (primal +
     sensitivity simultaneously), contracts tangent via einsum

Optional dependency: ``pip install bngsim[jax]``.
"""

from __future__ import annotations

import functools
import logging
import threading

import numpy as np

from bngsim._atol import AtolLike, ExactAtol, TrackingAtol

logger = logging.getLogger("bngsim")


def _check_jax():
    """Import JAX and enable 64-bit precision. Raises ImportError if missing."""
    try:
        import jax  # noqa: F401

        jax.config.update("jax_enable_x64", True)
        import jax.numpy  # noqa: F401
    except ImportError:
        from bngsim._error_codes import install
        from bngsim._exceptions import DependencyError

        raise DependencyError(
            "JAX is required for bngsim.jax.differentiable_solve(). "
            "Install with: pip install 'bngsim[jax]'",
            remedies=[install("jax", extra="jax")],
        ) from None


# One analytical-Jacobian derivation at a time on a caller's model, and no clone
# of it while one runs: the calls that need it may come from several threads at
# once.
_WARM_LOCK = threading.Lock()


def _warm_clone(model):
    """A clone of *model* that inherits its analytical Jacobian (issue #919).

    Every call solves on a fresh clone, and a clone of a model that has not
    derived its analytical Jacobian derives it for itself: the same SymPy work
    on every call, ~1.2 ms of a 10 ms gradient on a 30-species functional
    model. Derived once on *model*, the terms go to each clone without SymPy
    (warm-before-clone, GH #145 §3), which is what the first
    ``Simulator(model).run()`` would leave *model* holding anyway.

    The lock is taken on every call, not only while ``_jac_attempted`` is
    False: the derivation sets that sentinel before it starts, so a call that
    read it unlocked during another thread's derivation cloned a model with no
    terms yet, marked attempted, and that clone solved on the finite-difference
    Jacobian. Once *model* is warm, the call under the lock is a no-op.
    """
    with _WARM_LOCK:
        model.prepare_analytical_jacobian()
    return model.clone()


def _write_params(clone, names, values, flat: bool) -> None:
    """Write the vector onto *clone*, a parameter at a time.

    Through the core, for ``force_override`` (issue #188), which is past the
    check :meth:`Model.set_param` makes of a parameter the model was built with
    as a number (issues #695, #696). So that check is made here: a value that
    differs from the one such a parameter holds would be taken and move nothing
    it was folded into, and the solve returned the trajectory of the old value.
    """
    clone._maybe_pinned = True
    for i, name in enumerate(names):
        value = float(values[i])
        clone._raise_if_folded_at_load(name, value)
        clone._core.set_param(name, value, force_override=flat)


def _static_atol(atol):
    """*atol* as the custom JVP's options carry it to ``Simulator.run`` (issue #1420).

    ``None`` stays ``None``: :class:`~bngsim.Simulator`'s own default, and with
    it the :class:`~bngsim.AtolScaleWarning` that ``run`` raises only where no
    ``atol`` was given. A token, an :class:`~bngsim.ExactAtol` or a
    :class:`~bngsim.TrackingAtol` goes as given, a bool too, and ``run`` says
    what is wrong with one it does not take, so the forms it takes are not
    listed twice. A number is a float and a per-species vector a tuple.
    """
    if atol is None or isinstance(atol, (str, bool, ExactAtol, TrackingAtol)):
        return atol
    if np.ndim(atol) == 0:
        return float(atol)
    return tuple(np.asarray(atol, dtype=np.float64).tolist())


def differentiable_solve(
    model,
    params,
    t_span: tuple[float, float],
    n_points: int,
    *,
    rtol: float = 1e-8,
    atol: AtolLike | None = None,
    max_steps: int = 10000,
    chunk_size: int = 0,
    n_workers: int = 0,
    flat: bool = False,
    switches: str = "live",
):
    """JAX-traceable ODE solve via CVODE + CVODES forward sensitivities.

    This function wraps BNGsim's C++ CVODE integrator as a JAX primitive.
    The forward pass runs CVODE; the JVP rule runs CVODES to compute
    exact forward sensitivities, enabling ``jax.grad``,
    ``jax.value_and_grad``, and ``jax.jacfwd`` to differentiate through
    the ODE solve.

    Parameters
    ----------
    model : bngsim.Model
        The model to simulate. Must be an ODE-compatible model
        (loaded from ``.net``, Antimony, or SBML).
        **Not differentiated** — passed through unchanged.
    params : jnp.ndarray
        Parameter values. **This is the differentiable argument.**

        - When ``flat=False`` (default): shape ``(n_primary_params,)``,
          ordered to match ``model.primary_param_names``. Derived
          ``ConstantExpression`` parameters (e.g., BNG2.pl-emitted
          ``_rateLaw{N} = chi*kon``) are recomputed automatically from
          the primaries each call, so ``jax.grad`` returns gradients
          with respect to the primary parameters with the chain rule
          through derived expressions correctly applied.
        - When ``flat=True``: ordered to match ``model.param_names`` with
          the synthesized slots removed — those bngsim's own bookkeeping
          created rather than the model declaring them, which
          ``model.param_is_internal`` flags and ``set_param`` refuses to
          write (issues #170, #227). Every remaining parameter (primary
          and derived) is treated as an independent coordinate. Use this
          only if you really want to vary derived parameters
          independently of their defining expression — most users do not.
    t_span : tuple[float, float]
        ``(t_start, t_end)`` time interval. Not differentiated.
    n_points : int
        Number of output time points. Not differentiated.
    rtol : float
        Relative tolerance for CVODE. Default ``1e-8``.
    atol : float, array_like, ``"auto"``, ``"tracking"``, TrackingAtol, ExactAtol or None
        Absolute tolerance for CVODE, in any form
        :meth:`~bngsim.Simulator.run` takes. ``None`` (the default) is
        :class:`~bngsim.Simulator`'s own default, and with it the
        :class:`~bngsim.AtolScaleWarning` a run raises where no ``atol`` was
        given and a species stays below its tolerance (issue #1420). Passed on
        as ``1e-8``, the default read as the caller's choice, and that warning
        was never raised. ``"tracking"`` is the remedy it names. The run a
        gradient takes integrates at the same tolerance as the plain call, also
        on a model whose sensitivities come from CVODES' difference quotient
        (``has_analytic_sens_rhs`` is ``False``), where a
        :class:`~bngsim.Simulator` sensitivity run keeps a scalar as given
        (issue #1446). So the value ``jax.value_and_grad`` returns is the plain
        call's, and the gradient is that of the same function. Below ``rtol``
        1e-8 on such a model, finer than the difference quotient resolves, the
        gradient's run integrates at rtol 1e-8, so its value is the plain
        call's at rtol 1e-8, not at the ``rtol`` given. An ``atol`` that is a
        vector, ``"tracking"`` or an :class:`~bngsim.ExactAtol` is taken as
        given, with ``rtol``.
    max_steps : int
        Maximum internal solver steps per output point. Default ``10000``.
    chunk_size : int
        When > 0, split sensitivity computation into parallel chunks
        of this size (number of parameters per CVODES job). Each chunk
        runs on a separate cloned model. Benchmarks on large models found
        ``chunk_size=2`` to be a good default: 2-parameter CVODES jobs add
        only ~1.2× overhead.
        Default ``0`` means all parameters in a single CVODES call.
    n_workers : int
        Number of parallel threads for chunked sensitivity. Each thread
        runs an independent CVODES instance (GIL released during C++).
        Default ``0`` means ``min(n_chunks, os.cpu_count())``.
        Only used when ``chunk_size > 0``.
    flat : bool
        If ``True``, use the legacy flat-vector semantics where every
        parameter (primary *and* derived) is an independent input. If
        ``False`` (default), differentiate over primary parameters only;
        derived parameters are propagated via the model's set_param
        chain so gradients reflect the chain rule. See ``params``.
    switches : {"live", "held"}
        The engine each solve runs on, as :class:`~bngsim.Simulator` takes it.
        The held engine does not take ``chunk_size`` yet: the two together are
        refused (:class:`~bngsim.NotSupportedError`).

    Returns
    -------
    jnp.ndarray, shape ``(n_points, n_species)``
        Species concentrations at each output time point.

    Raises
    ------
    ImportError
        If JAX is not installed.
    ValueError
        If ``params`` length doesn't match ``model.n_parameters``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from bngsim.jax import differentiable_solve
    >>>
    >>> model = bngsim.Model.from_net("model.net")
    >>> p0 = jnp.array(
    ...     [model.get_param(n) for n in model.primary_param_names]
    ... )
    >>>
    >>> # Forward solve (no differentiation)
    >>> Y = differentiable_solve(model, p0, (0, 100), 101)
    >>>
    >>> # Gradient with parallel chunked sensitivity (40 params, 8 cores)
    >>> def loss(p):
    ...     Y = differentiable_solve(
    ...         model, p, (0, 100), 101,
    ...         chunk_size=2, n_workers=8,
    ...     )
    ...     return jnp.sum((Y - data) ** 2)
    >>> grad = jax.grad(loss)(p0)
    >>>
    >>> # Value and gradient simultaneously
    >>> val, grad = jax.value_and_grad(loss)(p0)
    >>>
    >>> # Full Jacobian (sensitivity matrix)
    >>> def solve_flat(p):
    ...     return differentiable_solve(model, p, (0, 100), 101).ravel()
    >>> J = jax.jacfwd(solve_flat)(p0)

    Notes
    -----
    **How it works**: The function is registered with ``jax.custom_jvp``.
    When JAX needs the Jacobian-vector product (JVP) for differentiation,
    it calls the JVP rule which runs CVODES forward sensitivity analysis.
    CVODES computes the primal solution *and* sensitivities simultaneously
    in a single solve — no double computation.

    **Parallel chunking**: For models with many parameters (Np > 10),
    use ``chunk_size=2, n_workers=N`` to split sensitivities into
    ⌈Np/2⌉ parallel CVODES jobs. Each job adds only ~1.2× overhead,
    so with enough cores the full gradient costs ~1.2× a plain ODE solve.
    Without chunking, CVODES runs all Np sensitivities serially in one
    call (O(Np) overhead per step).

    **Performance**: The overhead is ~1.2× a plain ODE solve for large
    models. For stiff systems this can be dramatically faster than Diffrax
    because CVODE runs in compiled C++, not Python-traced XLA.

    **Thread safety**: Each call clones the model internally, so
    concurrent ``jax.grad`` calls are safe.

    **Start state**: each call starts from the model's initial conditions
    (:meth:`Model.reset`, after θ is written), not its current state, and
    warns where the two differ (issue #1521). Call
    :meth:`Model.save_concentrations` first to make the current state the one
    a solve starts from. A state the caller set (:meth:`Model.set_state` or
    :meth:`Model.set_concentration`) on a fresh model, or after
    :meth:`Model.reset` to a baseline no run advanced, is then a constant: an
    initial-condition parameter in θ no longer moves it, and its derivative is
    0. A state a run advanced is a function of θ that nothing carried, so a
    solve from it refuses rather than seed its derivative as 0 (issue #1528);
    after a run, call :meth:`Model.reset` first to keep the start a function
    of θ.

    **The model's analytical Jacobian**: the first call derives it on
    ``model``, as a first ``Simulator(model).run()`` would, so that each
    call's clone inherits it rather than deriving it again.
    """
    _check_jax()
    import jax.numpy as jnp

    if switches == "held" and int(chunk_size) > 0:
        from bngsim._exceptions import NotSupportedError

        raise NotSupportedError(
            "switches='held' does not split the sensitivities into chunks yet. Leave "
            "chunk_size out, or leave switches out.",
            code="held.not_supported",
        )

    # Decide which parameter names this call is differentiating over.
    # ``flat=True`` (legacy) treats every parameter as independent;
    # ``flat=False`` (default) takes only primary parameters and lets
    # ``set_param`` propagate them to derived ConstantExpression
    # parameters (e.g., ``_rateLaw{N} = chi*kon`` from BNG2.pl).
    #
    # "Every parameter" still means every parameter — not every *slot*. A
    # synthesized one (issue #170's ``_V0_<comp>``, issue #227's backing slot for
    # a function's value) is not an axis at all: ``set_param`` refuses to write
    # it, so keeping it here does not give the caller a legacy coordinate, it
    # raises on the first solve. That refusal predates #227 for ``_V0_``, which
    # is why ``flat=True`` did not work on an SBML model with a compartment; the
    # subtraction fixes that case too.
    if flat:
        internal = model._internal_param_names()
        diff_param_names = tuple(n for n in model.param_names if n not in internal)
    else:
        diff_param_names = tuple(model.primary_param_names)

    params = jnp.asarray(params, dtype=jnp.float64)
    if int(params.shape[0]) != len(diff_param_names):
        from bngsim._exceptions import UsageError

        raise UsageError(
            f"params length ({int(params.shape[0])}) doesn't match "
            f"the {'flat parameter set' if flat else 'primary parameter set'} "
            f"({len(diff_param_names)}). "
            f"Expected order: {list(diff_param_names)}"
        )

    # Package solver options + parameter selection as a hashable tuple
    # (non-diff arg). Tuple position is consumed positionally in the
    # internal helpers below.
    opts = (
        float(rtol),
        _static_atol(atol),
        int(max_steps),
        int(chunk_size),
        int(n_workers),
        diff_param_names,
        bool(flat),
        switches,
    )

    # Each call's clone is reset to the initial conditions after θ is written,
    # as run_batch's rows are. A set_concentration before the call was dropped
    # with no word: row 0 read [10, 0] where Simulator.run starts at [20, 0]
    # (issue #1521).
    from bngsim._simulator import _warn_if_rows_start_off_the_current_state

    _warn_if_rows_start_off_the_current_state(
        model,
        "differentiable_solve starts every solve",
        "To start from the current state, call Model.save_concentrations() first, "
        "which makes it the state reset returns to.",
    )

    return _solve_core(model, params, t_span, n_points, opts)


# ─── JAX custom_jvp primitive ───────────────────────────────────────────


def _make_solve_core():
    """Factory to create the custom_jvp-wrapped solve function.

    We use a factory so that the import of JAX happens lazily
    (only when differentiable_solve is actually called).
    """
    import jax
    import jax.numpy as jnp

    @functools.partial(jax.custom_jvp, nondiff_argnums=(0, 2, 3, 4))
    def solve_core(model, params, t_span, n_points, opts):
        """Run CVODE ODE solve (opaque to JAX tracer).

        Only ``params`` participates in differentiation.
        """
        Y_np = _run_primal(model, params, t_span, n_points, opts)
        return jnp.array(Y_np, dtype=jnp.float64)

    @solve_core.defjvp
    def solve_core_jvp(model, t_span, n_points, opts, primals, tangents):
        """JVP rule: run CVODES once for primal + sensitivities.

        CVODES computes Y and dY/dp simultaneously (single solve).
        The tangent is contracted: dY = einsum('tsp,p->ts', sens, dp).
        """
        (params,) = primals
        (dp,) = tangents

        # Run CVODES once — returns (Y, sensitivity_tensor)
        Y_np, sens_np = _run_with_sensitivity(model, params, t_span, n_points, opts)

        Y = jnp.array(Y_np, dtype=jnp.float64)
        sens = jnp.array(sens_np, dtype=jnp.float64)

        # Contract: dY[t, s] = sum_p sens[t, s, p] * dp[p]
        dY = jnp.einsum("tsp,p->ts", sens, dp)

        return Y, dY

    return solve_core


# Lazy singleton — created on first call
_SOLVE_CORE = None


def _solve_core(model, params, t_span, n_points, opts):
    """Dispatch to the lazily-created custom_jvp function."""
    global _SOLVE_CORE
    if _SOLVE_CORE is None:
        _SOLVE_CORE = _make_solve_core()
    return _SOLVE_CORE(model, params, t_span, n_points, opts)


# ─── Internal helpers (pure Python, no JAX tracing) ─────────────────────


def _run_primal(model, params_jnp, t_span, n_points, opts):
    """Run a plain CVODE solve (no sensitivities).

    Parameters
    ----------
    model : bngsim.Model
        The model (will be cloned).
    params_jnp : jnp.ndarray
        Parameter values, ordered to match ``opts[5]`` (the
        differentiable parameter name list selected by
        ``differentiable_solve``).
    t_span : tuple[float, float]
        Time span.
    n_points : int
        Number of output points.
    opts : tuple
        ``(rtol, atol, max_steps, chunk_size, n_workers, diff_param_names, flat, switches)``.

    Returns
    -------
    np.ndarray, shape (n_points, n_species)
        Species concentrations.
    """
    from bngsim._simulator import Simulator

    params_np = np.asarray(params_jnp, dtype=np.float64)
    diff_param_names = opts[5]
    flat = bool(opts[6]) if len(opts) > 6 else False

    # Clone for thread safety
    clone = _warm_clone(model)

    # Set the requested parameters in order. ``set_param`` re-evaluates
    # remaining ``is_expression`` parameters so derived parameters track
    # primaries automatically when ``flat=False``.
    #
    # ``flat=True`` means the opposite, and has to say so (issue #188). Its
    # documented contract is that every parameter — derived included — is an
    # independent axis, which it used to get for free because any write detached
    # a derived parameter from its expression. Now that an ordinary write
    # overrides only while the value differs, writing ``_rateLaw1`` its own
    # nominal value would leave it tracking ``kon``, and a gradient JAX is told
    # is zero would not be. ``force_override`` pins it regardless of value.
    _write_params(clone, diff_param_names, params_np, flat)
    clone.reset()

    # Through Simulator.run, not a bare CvodeSimulator (issues #902, #913). The
    # bare core got none of what Simulator adds to a run: the crossing stops of
    # a rate law switched on time or a counter clock (#305, #440, #443), the
    # roots of one switched on model state (#150, #897), so a narrow if() window
    # inside one step was stepped over and the primal came back as if it never
    # opened. Building the options here again is how the bridge fell behind.
    rtol, atol, max_steps = opts[:3]
    result = Simulator(clone, method="ode", switches=opts[7]).run(
        t_span=t_span, n_points=n_points, rtol=rtol, atol=atol, max_steps=max_steps
    )
    return np.asarray(result.species, dtype=np.float64)


def _run_with_sensitivity(model, params_jnp, t_span, n_points, opts):
    """Run CVODES with all-parameter forward sensitivities.

    Returns both the primal solution and the full sensitivity tensor.
    When ``chunk_size > 0`` in opts, uses parallel chunked sensitivity
    via ``Simulator.compute_all_sensitivities()``, which splits Np
    parameters into ⌈Np/chunk_size⌉ parallel CVODES jobs.
    Otherwise, runs a single CVODES call with all parameters.

    A scalar ``atol``, ``None`` included, is read as :func:`_run_primal`'s run
    reads it, a ceiling over each species' scale at the start, also where the
    sensitivities come from CVODES' difference quotient, on which a
    :class:`~bngsim.Simulator` sensitivity run keeps the scalar (issue #1446).
    ``jax.value_and_grad`` returns this run's ``Y`` as its value. At the scalar,
    on #1361's binding model with a rate law the analytic sensitivity RHS
    declines, that was -8.36e-10 where the plain call gave 4.14e-10, and the
    gradient was taken through it: dA/dkr 9.35e-7 in one call and 1.42e-6
    chunked, for 2.07e-7. Below ``rtol`` 1e-8 on the quotient, this run
    integrates at 1e-8 (:func:`_quotient_rtol`).

    Parameters
    ----------
    model : bngsim.Model
        The model (will be cloned internally).
    params_jnp : jnp.ndarray
        Parameter values.
    t_span : tuple[float, float]
        Time span.
    n_points : int
        Number of output points.
    opts : tuple
        ``(rtol, atol, max_steps, chunk_size, n_workers, diff_param_names, flat, switches)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (Y, sens) where Y is (n_points, n_species) and
        sens is (n_points, n_species, n_params).
    """
    params_np = np.asarray(params_jnp, dtype=np.float64)
    rtol, atol, max_steps = opts[:3]
    chunk_size = opts[3] if len(opts) > 3 else 0
    n_workers = opts[4] if len(opts) > 4 else 0
    diff_param_names = opts[5]
    flat = bool(opts[6]) if len(opts) > 6 else False

    if chunk_size > 0:
        # ── Parallel chunked path ──
        # Uses Simulator.compute_all_sensitivities() which handles
        # cloning, chunking, ThreadPoolExecutor, and stitching.
        from bngsim._simulator import Simulator

        # Create a temporary model with the JAX params applied. We feed
        # primaries in order via set_param so derived parameters track — or pin
        # every parameter as its own axis under ``flat=True`` (issue #188; see
        # ``_solve_impl``).
        clone = _warm_clone(model)
        _write_params(clone, diff_param_names, params_np, flat)
        clone.reset()

        sim = Simulator(clone, method="ode", switches=opts[7])
        sim._ceiling_on_the_quotient = True  # the plain call's tolerance (issue #1446)

        # Compute actual n_workers if not specified
        effective_workers = n_workers if n_workers > 0 else None

        result = sim.compute_all_sensitivities(
            t_span=t_span,
            n_points=n_points,
            params=list(diff_param_names),
            chunk_size=chunk_size,
            n_workers=effective_workers,
            rtol=_chunked_quotient_rtol(sim, t_span, diff_param_names, rtol, atol),
            atol=atol,
            max_steps=max_steps,
        )

        Y = np.asarray(result.species, dtype=np.float64)
        sens = np.asarray(result.sensitivities, dtype=np.float64)
        return Y, sens

    # ── Single CVODES call (all selected params at once) ──
    # Through Simulator, like the chunked path above (issues #902, #913). A bare
    # CvodeSimulator skipped every sensitivity term Simulator arranges: the
    # initial-condition seed of a primary that reaches a species through a
    # derived parameter (#43; dB/dR0 came back 0), the switch-time, event-time
    # and saltation jumps (#48, #49, #150), and the crossing stops and roots
    # those jumps sit on.
    from bngsim._simulator import Simulator

    clone = _warm_clone(model)
    _write_params(clone, diff_param_names, params_np, flat)
    clone.reset()

    sim = Simulator(
        clone, method="ode", sensitivity_params=list(diff_param_names), switches=opts[7]
    )
    sim._ceiling_on_the_quotient = True  # the plain call's tolerance (issue #1446)
    result = sim.run(
        t_span=t_span,
        n_points=n_points,
        rtol=_quotient_rtol(sim, rtol, atol),
        atol=atol,
        max_steps=max_steps,
    )

    Y = np.asarray(result.species, dtype=np.float64)
    sens = np.asarray(result.sensitivities, dtype=np.float64)

    return Y, sens


# The finest rtol a gradient's run on CVODES' difference quotient integrates at
# (issue #1446). The quotient perturbs every species by about its tolerance,
# with one increment, so its roundoff is double precision over that
# tolerance's share of each species, and near the square root of double
# precision (1.5e-8) and below, it cannot meet the error test CVODES holds the
# sensitivities to. At rtol 1e-10, with the ceiling read at that rtol,
# BIOMD0000000350's gradient run took 490,186 steps (210 on main, where the
# scalar 1e-8 left its state 1e-6 of its size off). With the ceiling read at
# this rtol and the run at the caller's, a species that starts at 0 was held
# too tightly once it had grown: the mixed-scale model in test_jax_default_atol
# took 23 million steps at rtol 1e-12. Read over each species' peak instead, a
# species that grows by decades was held too loosely while it was small, and
# its value came out 1.2% off. On seven BioModels, a gradient at this rtol came
# within 2e-7 of a finite difference, and the tighter runs tried came within a
# fourth of that at best. This is the default rtol, so at the default and
# above, the gradient's run takes the plain call's tolerance.
_QUOTIENT_RTOL = 1e-8


def _quotient_rtol(sim, rtol, atol, *, sensitivities=None):
    """The rtol *sim*'s gradient run integrates at: *rtol*, but no finer than
    ``_QUOTIENT_RTOL`` where its sensitivities come from CVODES' difference
    quotient and *atol* is a scalar read as a ceiling (issue #1446). A vector,
    a tracking tolerance or an :class:`~bngsim.ExactAtol` is the caller's own
    answer, and the run takes it and *rtol* as given. ``sensitivities`` is as
    in :meth:`Simulator._run_atol`: ``True`` for a parent of
    :meth:`~bngsim.Simulator.compute_all_sensitivities`, which has none of its
    own."""
    if (
        rtol < _QUOTIENT_RTOL
        and sim._on_the_quotient(sensitivities)
        and sim._ceiling_of(atol, sensitivities) is not None
    ):
        return _QUOTIENT_RTOL
    return rtol


def _chunked_quotient_rtol(sim, t_span, names, rtol, atol):
    """:func:`_quotient_rtol` for the chunked path's parent *sim*. It is built
    without ``sensitivity_params``, and its code is a plain run's until
    :meth:`~bngsim.Simulator.compute_all_sensitivities` builds the chunks'
    sensitivity code, so asked before then it answered that every model is on
    the difference quotient: a model with an analytic sensitivity RHS ran at
    rtol 1e-8 for 1e-12, and its gradient came out 4e-8 off where the call
    alone is 9e-12 off. Below ``_QUOTIENT_RTOL``, where the answer can change
    the rtol, this takes the two steps the method starts with first, and the
    method, taking them again, keeps the code they built."""
    if rtol < _QUOTIENT_RTOL:
        sim._prepare_output_sens_codegen()
        sim._sync_codegen_with_the_conditions(t_span, list(names))
    return _quotient_rtol(sim, rtol, atol, sensitivities=True)
