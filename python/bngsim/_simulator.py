"""bngsim.Simulator — Unified simulation interface.

``bngsim.Simulator(model, method="ode")`` exposes ODE, SSA, PSA, and
network-free simulation through a single Python interface.

Supported features include batch execution, stop conditions, logging,
interactive stepping for stateful solvers, and forward sensitivity analysis.

Network-free method normalization uses canonical algorithm tokens:
- ``nf_reject``: rejection/null-event handling (NFsim-style, Yang et al.)
- ``nf_exact``: exact non-local network-free token (RuleMonkey)
- ``nf_fixed``: retired fixed-step network-free token
- ``nf``: umbrella token, currently routes to ``nf_reject``
Legacy aliases (``nfsim``, ``rulemonkey``, ``rm``, ``dynstoc``, ``ds``)
are accepted and normalized to canonical tokens before dispatch.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import copy
import ctypes
import inspect
import logging
import math
import os
import re
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import FrameType
from typing import Any, Literal, NamedTuple, NoReturn

import numpy as np

from bngsim import _codegen_toolchain, _foreign_names, _held_engine, _notices, _record
from bngsim._atol import AUTO as _ATOL_AUTO
from bngsim._atol import TRACKING as _ATOL_TRACKING
from bngsim._atol import (
    AtolLike,
    ExactAtol,
    TrackingAtol,
    derive_atol,
    is_scalar_atol,
    normalize_atol_vector,
)
from bngsim._codegen import (
    _codegen_jit_backend,
    last_codegen_decline,
    last_codegen_error,
    mir_fallback_available,
    output_sens_support_of_artifact,
    prepare_model_codegen_artifact,
    read_sens_decline_note,
    say_sens_decline,
)
from bngsim._describe import ode_refusals, steady_state_refusals
from bngsim._error_codes import pass_argument, use_method, use_name
from bngsim._exceptions import (
    ArgumentTypeError,
    AtolScaleWarning,
    BngsimError,
    CodegenBuildError,
    CodegenDeclinedError,
    CodegenToolchainError,
    DenseSolverFallbackWarning,
    InvalidModelError,
    LiveStartWarning,
    ModelError,
    NotFoundError,
    NotSupportedError,
    ParameterError,
    RoundoffStepWarning,
    ScanDoseWarning,
    SensitivityRefusedDuringRunError,
    SensitivityRefusedForParametersError,
    SensitivityUnsupportedError,
    SimulationError,
    SimulationTimeout,
    SparseJacobianUnavailableError,
    SsaBoundaryWarning,
    SsaRoundingWarning,
    SsaValidationError,
    StopConditionMet,
    UsageError,
)
from bngsim._extension_handle import raise_cannot_pickle, raise_cannot_shallow_copy
from bngsim._foreign_names import RUN_CALLS, call_error
from bngsim._model import _STEP_DECIDES_WHY, Model
from bngsim._result import (
    Result,
    _as_selector_list,
    _merge_one_sided,
    _one_sided_warnings_held,
    _resolve_output_selector,
    _state_digest,
    _warn_one_sided,
    _warnings_held,
)
from bngsim._sample_times import (
    DEFAULT_T_SPAN,
    drop_added_rows,
    normalize_sample_times,
    require_finite_time,
    sample_grid,
    validate_time_span,
)
from bngsim._seed import _DEFAULT_EVENT_SEED, _check_seed, _resolve_seed, derived_seeds
from bngsim._ssa_validation import validate_for_ssa

logger = logging.getLogger("bngsim")

# The most steps a step bound taken automatically may ask of a run (issue #890):
# past this the bound is not a way to finish, and the run is refused instead.
_STEP_BOUND_CEILING = 1.0e8

# An identifier in a parameter's expression.
_NAME = re.compile(r"[A-Za-z_]\w*")


def _attachment(model: Model) -> tuple[bool, ...]:
    """Which of *model*'s parameters are attached to an expression, as it is now.

    A derived parameter is attached until a ``set_param`` pins it, and attached
    again by an identity write (issue #188). The generated sensitivity code
    differs with it (issue #708).
    """
    return tuple(bool(x) for x in getattr(model._core, "param_is_expression", ()))


def _gate_verdict(model: Model) -> tuple:
    """What the switch gate makes of *model*'s rate-law conditions at its
    parameter values, as it is now.

    The one thing in a build that reads the values: which species are counters,
    and whether each threshold on a clock resolves, decide whether the analytic
    sensitivity right-hand side is emitted at all. ``()`` for a model with no
    condition in a rate law, and where the gate cannot be asked.
    """
    from bngsim._switch_sensitivity import switch_gate_cache_digest

    try:
        return switch_gate_cache_digest(model._core)
    except Exception:  # noqa: BLE001 - a double of a model, or a gate that fails
        return ()


def _built_for(model: Model, gate: bool = False) -> tuple:
    """What an artifact built for *model* now is recorded as built for (issue
    #708): which parameters are attached to an expression, and, where *gate*
    asks for it, what the switch gate makes of the conditions. They are the two
    things in the cache key beyond the model's structure that a ``set_param``
    can change after the build.

    The gate's verdict costs a pass over the conditions (0.1 ms to seconds),
    so it is recorded only for an artifact that was built because a condition
    was found to be read otherwise than when the one before it was built. That
    is found by the run's own switch-time pass, at no cost
    (:meth:`Simulator._apply_switch_time_sens`).
    """
    return (_attachment(model), _gate_verdict(model) if gate else None)


class _ConditionReadOtherwise(SensitivityUnsupportedError):
    """A clock-threshold condition is not compensated at a model's values now,
    in a run on an artifact with the analytic right-hand side (issue #708).
    Carries the conditions."""


# How many leg ends a model keeps for a rollback to return its events to
# (NetworkModel::kEventCarryHistory, issue #693).
_EVENT_CARRY_HISTORY = 64

try:
    from bngsim._bngsim_core import HAS_RULEMONKEY as _HAS_RULEMONKEY
except (ImportError, AttributeError):
    _HAS_RULEMONKEY = False

# SuiteSparse/KLU availability (GH #209). Read straight from the C++ extension so
# this is independent of bngsim package import order. When False, the ODE backend
# has only the dense linear solver.
try:
    from bngsim._bngsim_core import HAS_KLU as _HAS_KLU
except (ImportError, AttributeError):
    _HAS_KLU = False

# Species-count threshold above which a dense-only-because-no-KLU ODE run emits
# the one-time DenseSolverFallbackWarning. At ~2000 species the sparse KLU path
# starts to matter; below it the dense solver is fine and the notice would be
# noise. Matches the trigger suggested in GH #209.
_DENSE_FALLBACK_WARN_NSPECIES = 2000


class _Ceiling(NamedTuple):
    """A scalar ``atol`` read as a ceiling, and the per-species vector it gave
    (issue #1420): what :meth:`Simulator._run_atol` hands on, so the scalar
    still reaches what reads a scalar. ``steady_state_tol`` falls back to it,
    and a run that stopped at an ``atol=1e-4`` reached ``1e-8`` instead."""

    scalar: float
    vector: list[float]


class _Recorded(NamedTuple):
    """An absolute tolerance as a run's record says the solver was given it,
    handed to :meth:`Simulator.run` by :meth:`Result.rerun` (issue #1703): the
    scalar, the per-species vector and the tracking depth, used as they are,
    since a scalar read as a ceiling again, or a tracking ceiling made again
    from the start, would be a second reading. ``given`` is the ``atol=`` the
    run recorded, for the rerun's own record."""

    scalar: float
    vector: list[float] | None
    decades: float
    given: Any


class _ResolvedAtol(NamedTuple):
    """One call's absolute tolerance, resolved into what SolverOptions takes.

    Three fields rather than three ``atol=`` shapes, because the core reads
    three orthogonal things: a scalar (which the norm-shaped consumers need
    whatever else is set), a per-species vector, and — since issue #213 — a
    tracking depth that turns the vector into the *ceiling* of an error-weight
    function. ``decades == 0`` is the whole of the pre-#213 world.
    """

    scalar: float
    vector: list[float] | None
    decades: float

    def apply_to(self, opts: Any) -> None:
        """Write this onto a ``SolverOptions``, touching nothing it does not set."""
        opts.atol = self.scalar
        if self.vector is not None:
            opts.atol_vec = self.vector
        if self.decades:
            opts.atol_track_decades = self.decades


def _tracking_hint(decades: float) -> str:
    """Sentence appended to a solver failure when tracking was in force (#213).

    Measured on 391 rr_parity models that integrate at the default tolerance: 6
    of them do not at ``decades=12``, 1 at 6, and 0 at 3. So a tracking depth is
    much the likeliest reason a model that integrated a moment ago suddenly does
    not — and CVODE's own report ("made no progress", "flag=-3") never mentions
    it, because from inside the step controller it is just a tight tolerance.
    """
    if not decades:
        return ""
    return (
        f" This run used a tracking absolute tolerance {decades:g} decades deep, "
        f"which asks for relative accuracy on every species all the "
        f"way down and is the first thing to suspect: a species whose value is a "
        f"difference of large fluxes cannot be resolved below its own roundoff, and "
        f"the step size collapses instead. Try a smaller TrackingAtol(decades=...), "
        f"or a plain per-species atol."
    )


_PACKAGE_DIR = os.path.dirname(__file__) + os.sep

# The largest cap the engine counts to (a 64-bit count of firings).
_MAX_SIM_STEPS_LIMIT = 2**63 - 1


def _check_max_sim_steps(value: Any) -> int | None:
    """``run(max_sim_steps=)`` as the engine takes it (issue #2352): ``None``
    for no cap, else a whole number of firings, 1 or more. ``run_network``
    reads 0 as "fire nothing" and floors a fraction; both are refused here
    rather than given those readings, and so is a bool, which is no count."""
    if value is None:
        return None
    cap: int | None = None
    if isinstance(value, (bool, np.bool_)):
        pass
    elif isinstance(value, (int, np.integer)) or (
        isinstance(value, (float, np.floating)) and math.isfinite(value) and value == int(value)
    ):
        cap = int(value)
    if cap is None or cap < 1:
        raise UsageError(
            f"max_sim_steps must be None or a whole number of firings, 1 or more, got "
            f"{value!r}. None (the default) sets no cap; BNG2.pl's run_network reads 0 as "
            '"fire nothing" and floors a fraction, and neither is taken here.'
        )
    if cap > _MAX_SIM_STEPS_LIMIT:
        raise UsageError(
            f"max_sim_steps must be at most {_MAX_SIM_STEPS_LIMIT} (2**63 - 1), got "
            f"{value!r}. Leave it out for a run with no cap."
        )
    return cap


def _check_output_step_interval(value: Any) -> int | None:
    """``run(output_step_interval=)`` as the engine takes it (issue #2352):
    ``None`` for no rows between the grid's, else a whole number of firings, 1
    or more. ``run_network`` reads 0 as a step limit that never advances and
    floors a fraction; both are refused here rather than given those readings,
    and so is a bool, which is no count."""
    if value is None:
        return None
    interval: int | None = None
    if isinstance(value, (bool, np.bool_)):
        pass
    elif isinstance(value, (int, np.integer)) or (
        isinstance(value, (float, np.floating)) and math.isfinite(value) and value == int(value)
    ):
        interval = int(value)
    if interval is None or interval < 1:
        raise UsageError(
            f"output_step_interval must be None or a whole number of firings, 1 or more, "
            f"got {value!r}. None (the default) writes the grid's rows alone; BNG2.pl's "
            "run_network reads 0 as a step limit that never advances and floors a "
            "fraction, and neither is taken here."
        )
    if interval > _MAX_SIM_STEPS_LIMIT:
        raise UsageError(
            f"output_step_interval must be at most {_MAX_SIM_STEPS_LIMIT} (2**63 - 1), got "
            f"{value!r}. Leave it out for a run with the grid's rows alone."
        )
    return interval


def _check_stop_if(value: Any) -> str | None:
    """``run(stop_if=)`` as the engine takes it (issue #2352): ``None`` for no
    condition, else the expression's text. Anything but ``None`` or a string
    that says something is refused: BNG2.pl reads an empty ``stop_if``, 0 and
    ``"0"`` as not given, which is the protocol replay's reading to make, not a
    reading of a keyword whose ``None`` already says so."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise UsageError(
            f"stop_if must be None or a BNGL expression as text, got {value!r}. None (the "
            "default) sets no condition; the expression reads the model's observables, "
            'parameters, functions and time(), as in stop_if="A_tot >= 100".'
        )
    return value.strip()


# Issue #1700: each run call's signature without its catch-alls, filled at the
# end of the module once the class exists. Declared here with its type: a
# global inferred only below would defer mypy's check of every method reading
# it, and the deferred pass forgets a narrowing a closure relies on.
_SIGNATURES: dict[str, inspect.Signature] = {}


def _stacklevel_outside_bngsim() -> int:
    """The ``stacklevel`` that puts a warning on the first frame outside bngsim.

    For the function that calls this and then ``warnings.warn``. A fixed level
    is right from one entry point only: the same warning reached through
    ``run_until``, a scan or a :class:`~bngsim.ReactionKernel` would name a
    line of bngsim's own, and every caller would share its one-shot slot.

    JAX's frames are passed over too: :func:`bngsim.jax.differentiable_solve`
    solves from inside JAX's custom-JVP machinery, between two frames of
    bngsim's, and a warning stopped there named a line of
    ``jax/_src/api_util.py`` for every call (issue #1420).
    """
    jax_file = getattr(sys.modules.get("jax"), "__file__", None)
    inside = (_PACKAGE_DIR, os.path.dirname(jax_file) + os.sep) if jax_file else (_PACKAGE_DIR,)
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_code.co_filename.startswith(inside):
        frame = frame.f_back
        level += 1
    return level


# Process-wide one-shot guard for the dense-fallback notice, so a run_batch over
# many large models (or repeated run() calls) warns at most once, not per run.
_dense_fallback_warned = False

# ─── on_point initial-condition sensitivity probe (issue #111) ────────
# A parameter_scan on_point hook assigns the initial conditions its point starts
# from, so the point's ∂x(0)/∂θ for those species is whatever the hook's own
# arithmetic implies. bngsim measures it by calling the hook at perturbed inputs
# (Simulator._probe_on_point_ic_sens). These set the perturbation and how much
# the two step sizes may disagree before the hook is declared non-differentiable
# there. EPS is relative (to |θ| for the parameter path, to ‖x‖∞ for the state
# path), so a 1e-9 rate constant is probed at 1e-9 scale, not an absolute floor
# (the mistake issue #76 reports on the steady-state FD). A dose formula is
# almost always linear in each parameter, where a central difference is exact to
# roundoff and the two step sizes agree to ~1e-10 — TOL is loose enough for a
# genuinely nonlinear-but-smooth formula (O(h²) truncation) and far tighter than
# the O(1/h) blow-up a jump produces.
_IC_SENS_PROBE_EPS = 1e-6
_IC_SENS_PROBE_COARSE = 4.0
_IC_SENS_PROBE_TOL = 1e-4

# How many names a warning that skips a *class* of parameters spells out before
# it stops. The skipped-derived list runs to 1,265 names on one rr_parity model
# (MODEL1112100000) and 253 internal ones on the same model, which is a warning
# nobody reads to the end of; the count and the accessor that reproduces the full
# list are what the reader needs. Classes that are structurally tiny — the
# unwritable compartment sizes — spell themselves out in full and do not use this.
_SKIP_WARN_NAME_LIMIT = 8

# How the core's CVODE hard failures start, in src/cvode_simulator.cpp: an error
# flag (`cvode_failure_message`) and a step that collapsed to no progress
# (`retry_while_advancing`), the second being the parked-on-a-discontinuity case
# the FD Jacobian most often rescues. The jacobian="auto" retry is for these only.
# In the message of nonfinite_witness_suffix, src/cvode_simulator.cpp.
_POOL_BELOW_DOUBLES = " runs out there: "
_CVODE_FAILURES = ("CVODE integration failed at t=", "CVODE made no progress ")

# Guards a Simulator's "said once" flags for the GH #176 retry (issue #1722),
# which run_batch and steady_state_batch rows on worker threads test and set.
_RETRY_SAID_LOCK = threading.Lock()


def _first_to_say(sim: Any, flag: str) -> bool:
    """Whether this is the first retry *sim* has met of the kind *flag* names,
    which it then marks said: each retry is recorded on its own result, and
    logged once per Simulator, so a batch whose every row retries says so once."""
    sim = getattr(sim, "_runs_for", None) or sim  # a batch's own, of one thread
    with _RETRY_SAID_LOCK:
        first = not getattr(sim, flag)
        setattr(sim, flag, True)
    return first


def _undefined_piecewise_named(message: str, core: Any) -> str:
    """The loader's undefined-piecewise parameter (issue #2114) where a CVODE
    failure's non-finite expressions read it, else ``""``."""
    if "non-finite" not in message.lower():
        return ""
    names = getattr(core, "param_names", ())
    internal = getattr(core, "param_is_internal", ())
    for name, is_internal in zip(names, internal, strict=False):
        if (
            is_internal
            and name.startswith("_piecewise_undefined")
            and re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", message)
        ):
            return name
    return ""


def _undefined_piecewise_clause(message: str, core: Any) -> str:
    """For the retry's warning: where the failure's non-finite expressions read
    the undefined-piecewise parameter (issue #2114), a sentence saying that the
    NaN may be that, which no Jacobian changes; else ``""``."""
    name = _undefined_piecewise_named(message, core)
    if not name:
        return ""
    return (
        f" The non-finite expressions also read {name}, the value of an SBML piecewise "
        "with no otherwise where none of its pieces holds: if the run reached such a "
        "time or state, the NaN is that, and the retry fails the same way."
    )


def _grid(times: Any) -> np.ndarray:
    """The rows a core ``TimeSpec`` asks for, as ``TimeSpec::output_times``
    makes them."""
    if times.sample_times:
        return np.asarray(times.sample_times, dtype=np.float64)
    n = int(times.n_points)
    dt = (times.t_end - times.t_start) / (n - 1) if n > 1 else 0.0
    grid = times.t_start + np.arange(n, dtype=np.float64) * dt
    if n > 1:
        grid[-1] = times.t_end
    return grid


def _roundoff_steps_message(
    steps: int, first_row: int, spacing: float, rows: np.ndarray, *, raised: bool = False
) -> str:
    """What a run's steps where t + h == t were (issue #1837): *steps* of
    them, the first row recorded after one at *first_row* of *rows* (-1 for
    none), and *spacing*, the spacing of the doubles on the clock the run was
    integrated on between that row and the one before."""
    text = (
        f"CVODE took {steps} step{'' if steps == 1 else 's'} too small to move its clock "
        "(t + h == t in double precision)"
    )
    where = ""
    own_clock = False
    if 0 <= first_row < len(rows):
        at = [float(rows[first_row])]
        after = ""
        if first_row > 0:
            at.append(float(rows[first_row - 1]))
            after = f"after t = {at[1]!r} and "
        where = f"t = {at[0]!r}"
        # A run moved onto a clock counted from its start (a far run of a model
        # that reads no clock) has finer doubles there than its rows' times.
        own_clock = spacing < max(float(np.spacing(abs(t))) for t in at)
        clock = "on the run's own clock, counted from its start, " if own_clock else ""
        text += (
            f", the first {after}by {where}, where {clock}the doubles are {spacing:.3g} "
            f"apart, so that such a step is at most {spacing / 2:.3g}"
        )
    if raised:
        text += "; the run then failed." if where else " before the run failed."
    else:
        rows_on = f"the rows from {where} on" if where else "the rows after them"
        text += (
            ". Such a step moves the state and not the time, so "
            f"{rows_on} can be wrong, with no solver error. Result.check() runs it "
            "again at a tenth of the tolerance and says whether the answer moved."
        )
    text += " Tighter tolerances take smaller steps and make it worse"
    if own_clock:
        return text + "."
    return text + "; where the model allows it, run nearer t = 0, where the doubles are finer."


def _roundoff_steps_of(core: Any) -> str | None:
    """The message for a returned core result's steps where t + h == t, or
    None where it took none."""
    stats = core.solver_stats
    if stats.n_roundoff_steps <= 0:
        return None
    return _roundoff_steps_message(
        stats.n_roundoff_steps,
        stats.roundoff_first_row,
        stats.roundoff_spacing,
        np.asarray(core.time),
    )


def _say_roundoff_steps(core: Any) -> None:
    """Warn of a returned run's steps where t + h == t, and record them with
    the call (issue #1837). In a worker thread whose warnings are held, record
    them only: the caller warns once the results are back on its thread
    (:func:`_warn_held_roundoff_steps`)."""
    message = _roundoff_steps_of(core)
    if message is None:
        return
    if _warnings_held():
        _notices.note(RoundoffStepWarning.__name__, "solver.roundoff_steps", message)
        return
    _notices.warn(
        message, RoundoffStepWarning, code="solver.roundoff_steps", stacklevel=_notices.OUTSIDE
    )


def _note_roundoff_steps_raised(sim: Any, times: Any) -> None:
    """Record the steps where t + h == t of the run *sim* last made, which
    raised, with the call, so that they go on its error, as issue #1857 made a
    failed run's notices do. Not
    warned: under -W error a warning raised here would replace the run's own
    error."""
    steps, first_row, spacing = sim.last_run_roundoff_steps()
    if steps > 0:
        _notices.note(
            RoundoffStepWarning.__name__,
            "solver.roundoff_steps",
            _roundoff_steps_message(steps, first_row, spacing, _grid(times), raised=True),
        )


def _warn_held_roundoff_steps(results: Iterable[Result], *, record: bool = False) -> None:
    """Warn, on the caller's thread, of the steps where t + h == t that runs
    made in worker threads recorded there (issue #1837), as the threads would
    have warned of them; with *record*, record them with the call too."""
    for r in results:
        core = getattr(r, "_core", None)
        message = None if core is None else _roundoff_steps_of(core)
        if message is not None:
            _notices.warn(
                message,
                RoundoffStepWarning,
                code="solver.roundoff_steps",
                stacklevel=_notices.OUTSIDE,
                record=record,
            )


def _abbreviate(names: list[str], limit: int = _SKIP_WARN_NAME_LIMIT) -> str:
    """``['a', 'b', ...]`` for a warning, truncated with a count past ``limit``."""
    if len(names) <= limit:
        return repr(names)
    shown = ", ".join(repr(n) for n in names[:limit])
    return f"[{shown}, ... and {len(names) - limit} more]"


# ─── Network-free method normalization ───────────────────────────────

# Canonical method tokens (algorithm-based, not tool-branded):
#   nf_reject — rejection/null-event handling (NFsim-style, Yang et al.)
#   nf_exact  — exact non-local network-free token (RuleMonkey)
#   nf_fixed  — retired fixed-step network-free token
#   nf        — umbrella token, routes to nf_reject (current default)
#
# Legacy/compatibility aliases map to canonical tokens:
_NF_METHOD_ALIASES: dict[str, str] = {
    # Umbrella token → current default implementation
    "nf": "nf_reject",
    # Canonical (identity)
    "nf_reject": "nf_reject",
    "nf_exact": "nf_exact",
    "nf_fixed": "nf_fixed",
    # Legacy tool-branded aliases
    "nfsim": "nf_reject",
    "rulemonkey": "nf_exact",
    "rm": "nf_exact",
    "dynstoc": "nf_fixed",
    "ds": "nf_fixed",
}
#: Every method name that runs network-free, as ``Simulator`` and a BNGL
#: ``method=>`` spell it: the one list the CLI and the protocol parse read.
_NETWORK_FREE_METHODS = frozenset(_NF_METHOD_ALIASES)

_available_nf_methods = {"nf_reject"}
_unavailable_nf_methods: dict[str, str] = {}

if _HAS_RULEMONKEY:
    _available_nf_methods.add("nf_exact")
else:
    _unavailable_nf_methods["nf_exact"] = (
        "method='nf_exact' (exact non-local network-free) is recognized "
        "but RuleMonkey is not present in this bngsim install. "
        "The vendored RuleMonkey backend at third_party/rulemonkey/ is "
        "built by default; this install was either configured with "
        "-DBNGSIM_BUILD_RULEMONKEY=OFF or installed from a wheel that "
        "excludes RuleMonkey."
    )

_unavailable_nf_methods["nf_fixed"] = (
    "method='nf_fixed' (fixed-step network-free) is "
    "recognized but unavailable in this environment. "
    "This experimental backend is not part of the current bngsim release."
)

# Methods with usable dispatch in this runtime.
_AVAILABLE_NF_METHODS: frozenset[str] = frozenset(_available_nf_methods)

# Recognized canonical methods that are unavailable in this runtime.
_UNAVAILABLE_NF_METHODS: dict[str, str] = _unavailable_nf_methods

# The in-process codegen JIT backend selector (BNGSIM_CODEGEN_JIT=mir, GH #78)
# is defined in bngsim._codegen and imported above, so the SBML loader and the
# sensitivity auto-codegen path here share one source of truth.


#: The orderings ``Simulator(klu_ordering=)`` takes, as ``BNGSIM_KLU_ORDERING``
#: does (``include/bngsim/klu_ordering.hpp``), each at SUNDIALS' code for it,
#: which is what ``solver_stats["klu_ordering"]`` holds.
KLU_ORDERINGS = ("amd", "colamd", "natural")


def _klu_ordering_name(value: object) -> str:
    """``Simulator(klu_ordering=)`` as the core's options take it: the name in
    lower case, or ``""`` for ``None``, which leaves the ordering to
    ``BNGSIM_KLU_ORDERING`` (issue #2306). Any other value is refused here, with
    the names the variable takes, and not at the first run on KLU."""
    if value is None:
        return ""
    name = value.lower() if isinstance(value, str) else None
    if name not in KLU_ORDERINGS:
        raise UsageError(
            f"klu_ordering={value!r}: expected 'amd', 'colamd' or 'natural', or None for "
            "the ordering BNGSIM_KLU_ORDERING names (AMD where it is unset).",
            code="usage.invalid_argument",
            details={"arguments": ["klu_ordering"], "accepted": list(KLU_ORDERINGS)},
        )
    return name


def _ssa_flag_on(name: str) -> bool:
    """Whether the SSA selector's environment flag *name* is on, read as the C++
    selector's ``on()`` reads it: set, non-empty and not starting with ``0``.
    Read as plain truthiness, ``BNGSIM_SSA_NO_CODEGEN=0`` kept Python from
    building the propensity library while C++ took the flag as off, and the run
    lost the compiled path neither side was asked to drop."""
    value = os.environ.get(name, "")
    return value != "" and value[0] != "0"


def _codegen_refusal(cause: BaseException | None, decline: str | None) -> RuntimeError:
    """Why ``codegen=True`` could not be honoured, as the prepare call recorded it:
    the build failed (``cause``, :func:`bngsim._codegen.last_codegen_error`) or
    codegen declined the model (``decline``,
    :func:`bngsim._codegen.last_codegen_decline`). Both are read, never inferred
    from the other's absence. A decline is a :class:`CodegenDeclinedError`, a
    statement about the model; a failed build a :class:`CodegenBuildError`, a
    ``RuntimeError`` (#1313), or a :class:`CodegenToolchainError` when the
    toolchain cannot build any library (#1544)."""
    if cause is not None:
        message = (
            "codegen=True requested, but the codegen build failed "
            f"({type(cause).__name__}: {cause})."
        )
        if isinstance(cause, CodegenToolchainError):
            return CodegenToolchainError.restated(cause, message)
        return CodegenBuildError(message)
    if decline is not None:
        return CodegenDeclinedError(
            f"codegen=True requested, but codegen declined this model: "
            f"{decline.rstrip('.')}. Run it on the interpreted RHS with codegen=None "
            "or codegen=False."
        )
    return RuntimeError(
        "codegen=True requested, but codegen built nothing and recorded no reason; "
        "please report this as a codegen issue."
    )


# The typed exceptions a run passes up as they are, where any other error is
# wrapped in SimulationError: a wall-clock termination, a declared refusal to
# differentiate (#320) and a refusal by name (#1313). run(), a run_batch row and
# run_batch's thread pool each re-raise these, from one tuple: three kept by hand
# drifted apart, and the thread pool wrapped SimulationTimeout.
_PASSED_THROUGH = (SimulationTimeout, SensitivityUnsupportedError, SparseJacobianUnavailableError)

# Issue #1702: refusals that were a plain ValueError/TypeError/KeyError before
# they were typed. Typed, they are RuntimeErrors too (through BngsimError), so a
# run's `except RuntimeError` arm would wrap them in a SimulationError, which
# they fell past before. The run paths pass them through unchanged instead.
_ONCE_PLAIN = (UsageError, ArgumentTypeError, NotFoundError, InvalidModelError, NotSupportedError)

# Issue #1838: the code of an ODE run CVODE cannot step through, a UsageError
# the engine raises. Whether a run gets there can turn on the model's values, so
# a batch row and a scan point name themselves on it, as on a refusal mid-run.
_SPAN_OUT_OF_REACH = "usage.span_out_of_reach"


def normalize_method(requested: str) -> tuple[str, str]:
    """Normalize a user-requested method token to its canonical form.

    Parameters
    ----------
    requested : str
        The method string as provided by the user.

    Returns
    -------
    tuple[str, str]
        ``(canonical, dispatch)`` where *canonical* is the normalized
        algorithm name (e.g. ``"nf_reject"``) and *dispatch* is the
        internal backend key used for simulator creation (e.g.
        ``"nfsim"``).

    Raises
    ------
    ValueError
        If the method token is not recognized at all, or if it maps
        to an unavailable backend.
    """
    lower = requested.strip().lower()

    # Non-NF methods pass through unchanged
    if lower in ("ode", "ssa", "psa"):
        return lower, lower

    # Check NF alias map
    canonical = _NF_METHOD_ALIASES.get(lower)
    if canonical is None:
        # Build helpful error with all known tokens
        all_known = sorted({"ode", "ssa", "psa"} | set(_NF_METHOD_ALIASES.keys()))
        raise UsageError(
            f"Unknown method '{requested}'. Supported: {all_known}",
            code="usage.unknown_method",
            details={"method": str(requested)},
        )

    # Check availability
    if canonical in _UNAVAILABLE_NF_METHODS:
        raise UsageError(
            _UNAVAILABLE_NF_METHODS[canonical],
            code="env.feature_not_built" if canonical == "nf_exact" else "usage.not_supported",
        )

    assert canonical in _AVAILABLE_NF_METHODS
    dispatch = {
        "nf_reject": "nfsim",
        "nf_exact": "rulemonkey",
    }[canonical]

    return canonical, dispatch


def _runs_held(
    model: Any = None, method: Any = "ode", *_: Any, jacobian: Any = "auto", **__: Any
) -> bool:
    """Whether ``Simulator(model, method, jacobian=...)`` that names no engine
    is one on the held engine (issue #2060): every ODE run but one whose
    Jacobian JAX makes, which the held engine does not take. A method that is no
    method is left to the constructor to refuse."""
    return isinstance(method, str) and method.strip().lower() == "ode" and jacobian != "jax"


# ─── When codegen=None compiles (issue #2167) ────────────────────────────────
#
# The species count at and above which Simulator(codegen=None) compiles an ODE
# model's right-hand side; BNGSIM_CODEGEN_THRESHOLD overrides it. It was 256, on
# the reading that the interpreter is faster below about that size. Measured on
# 41 benchmark models of 4 to 149 species, a compiled run takes 0.64x the
# interpreted one's time (geometric mean) and is faster on 40 of them, so every
# model compiles now. The library is cached on disk, so its compile is paid once
# per model per machine. BNGSIM_CODEGEN_THRESHOLD=256 restores the old default.
#
# The threshold is the same for every backend: where no C toolchain can build,
# the MIR JIT (issue #1852) compiles every model too. A MIR build is kept in
# memory and shared by every solver of the model in the process (issue #2190),
# so a model compiles once per process, at its first Simulator (the fallback's
# check compile). On nfkb.net (22 species), with no C compiler, 40 batch rows,
# 20 scan points and 10 steady states then took 0.7x, 1.0x and 0.7x the
# interpreter's time, where compiling for each took 11x, 30x and 4x.
_CODEGEN_THRESHOLD_DEFAULT = 0


def _auto_codegen_threshold() -> int:
    """The species count at which ``codegen=None`` compiles an ODE model, with
    either backend: ``BNGSIM_CODEGEN_THRESHOLD``, else
    :data:`_CODEGEN_THRESHOLD_DEFAULT` (0, so every model)."""
    return int(os.environ.get("BNGSIM_CODEGEN_THRESHOLD", str(_CODEGEN_THRESHOLD_DEFAULT)))


#: The values of BNGSIM_SPARSE_LU_FILL_MAX already said to be ignored.
_LU_FILL_SETTINGS_WARNED: set[str] = set()


def _check_sparse_lu_fill_setting() -> None:
    """Say once per value when ``BNGSIM_SPARSE_LU_FILL_MAX`` is set to something
    the linear-solver rule ignores (``lu_fill_sparse_max`` in
    bngsim/sparse_jacobian.hpp reads a number from 0 to 1, blanks around it
    allowed, and keeps 0.25 for anything else)."""
    raw = os.environ.get("BNGSIM_SPARSE_LU_FILL_MAX")
    if raw is None or not raw.strip() or raw in _LU_FILL_SETTINGS_WARNED:
        return
    try:
        value = float(raw.strip())
    except ValueError:
        value = math.nan
    if 0.0 <= value <= 1.0:
        return
    _LU_FILL_SETTINGS_WARNED.add(raw)
    _notices.log(
        logger,
        "config.ignored_setting",
        "Ignoring BNGSIM_SPARSE_LU_FILL_MAX=%r: it takes a number from 0 to 1 (0 turns "
        "the small-fill route to KLU off). The bound stays 0.25.",
        raw,
    )


# ─── Failed automatic codegen builds (issue #826) ────────────────────────────
#
# A failed automatic build fell back to the interpreted RHS and was forgotten,
# so the next Simulator() on the same model (or a freshly loaded copy) tried
# again: regenerated the source, waited out the compile timeout (600 s by
# default) and fell back again. A fitting loop or a parameter scan paid that on
# every construction. A failure is now remembered for the process, keyed on the
# structural codegen key plus the settings that decide the outcome — the
# compile timeout, the job count, the optimization level and the backend — so a
# larger budget, more cores or another -O level still gets a fresh attempt (a
# library refused for its stack frame at -O0 may build at -O1, issue #1566).
# Only failures are remembered, not declines (a decline is decided before
# anything compiles). An explicit codegen=True never consults this: the caller
# asked for the build.
_AUTO_CODEGEN_FAILURES: dict[tuple, str] = {}
_AUTO_CODEGEN_SKIP_LOGGED: set[tuple] = set()


def _auto_codegen_failure_key(model, jit_backend, *, force: bool = False) -> tuple | None:
    """The failure-memo key for *model*, or ``None`` when it cannot be formed.

    Computing the structural key costs O(model) reads, so the lookup is skipped
    outright while nothing has failed in this process (``force`` computes it for
    recording a failure).
    """
    if not force and not _AUTO_CODEGEN_FAILURES:
        return None
    try:
        from bngsim._codegen import _resolve_codegen_timeout, compute_model_codegen_hash

        return (
            compute_model_codegen_hash(model),
            _resolve_codegen_timeout(),
            os.environ.get("BNGSIM_CODEGEN_JOBS", "").strip().lower(),
            os.environ.get("BNGSIM_CODEGEN_OPT", "").strip().lower(),
            jit_backend or "cc",
        )
    except Exception as exc:  # noqa: BLE001 - no key just means no memo
        logger.debug("codegen failure key unavailable: %s", exc)
        return None


def _remember_auto_codegen_failure(model, jit_backend, exc: BaseException) -> None:
    key = _auto_codegen_failure_key(model, jit_backend, force=True)
    if key is not None:
        first_line = (str(exc).splitlines() or [type(exc).__name__])[0]
        _AUTO_CODEGEN_FAILURES[key] = (
            f"{time.strftime('%H:%M:%S')} ({type(exc).__name__}: {first_line[:200]})"
        )


def _log_auto_codegen_skip(key: tuple) -> None:
    """Say once per key why the automatic build is not attempted."""
    first = key not in _AUTO_CODEGEN_SKIP_LOGGED
    _AUTO_CODEGEN_SKIP_LOGGED.add(key)
    _notices.log(
        logger,
        "codegen.skipped",
        "Skipping automatic codegen: this model's build failed at %s. The interpreted "
        "RHS is used instead. Pass codegen=True to retry, or raise "
        "BNGSIM_CODEGEN_TIMEOUT / BNGSIM_CODEGEN_JOBS, which starts a fresh attempt.",
        _AUTO_CODEGEN_FAILURES[key],
        emit=first,
    )


# Issue #891: the loosest rtol at which a plain ODE run's stops are moved onto
# the evaluator's change (see Simulator._apply_crossing_stops).
_FLIP_LOOSEST_RTOL = 1e-4


def _warn_if_rows_start_off_the_current_state(model, what, remedy):
    """Warn that the rows of a call start from ``model``'s initial conditions,
    where its current state differs from them (issues #1362, #1521).

    ``run_batch``, ``steady_state_batch`` and ``bngsim.jax.differentiable_solve``
    each run a clone after ``Model.reset()``, which restores the initial
    conditions (or a ``save_concentrations`` snapshot). The reset is what
    re-resolves an initial-condition parameter a row writes (#129), so it
    stays; a write the caller made before the call is what it drops.
    ``get_initial_state()`` is the vector ``reset()`` restores, read without
    cloning the model.

    The warning also fires on a dose over an initial-condition parameter after
    a run, which the reset gets right, and each ``remedy`` starts from the
    current state, which drops that dose: after a run, a batch over ``A0`` = 5
    and 40 gave totals 5 and 40, and 10 and 10 from either remedy, with no
    word. So the message says so, and names ``Model.reset()`` for that case.
    """
    core = model._core
    # A species set off its condition is off it where a set_param has moved the
    # condition onto its value: the reset gives it the condition (issue #2120).
    if not core.ic_superseded_species.size and np.array_equal(
        core.get_initial_state(), core.get_state(), equal_nan=True
    ):
        return
    _notices.warn(
        f"{what} from the model's initial conditions (Model.reset), not from its "
        "current state, which differs from them (a set_concentration, or the end of "
        f"a run). {remedy} Such a start does not follow an initial-condition "
        "parameter the call writes, which only the reset applies: a dose over it is "
        "dropped, and its derivative is 0 where the caller set the state; a state a "
        "run advanced carries no derivative, so a sensitivity call from it refuses. "
        "Call Model.reset() first where the initial conditions are the "
        "start you want, as they are for such a dose.",
        UserWarning,
        code="start.rows_from_initial",
        stacklevel=_notices.OUTSIDE,
    )


# Issue #1701: what run(start=...) takes. None, the default, is "live" with
# the warning below armed.
_RUN_STARTS = ("live", "initial")

# Issue #2164: what run(record=...) takes. "all", the default, records the
# observables and the functions at every row; "species" the time and species.
_RUN_RECORDS = ("all", "species")

# Issue #1701: a start this close to the time the last run ended at continues
# that run. 0.1 + 0.2 for 0.3 is float arithmetic on a time grid, not a clock
# started over.
_CLOCK_REL_TOL = 1e-12

# The remedy a run() caller has; the other calls say their own.
_RUN_REMEDY = (
    "Pass start='initial' to run from the initial conditions (it calls Model.reset() "
    "first), or start='live' to continue on purpose."
)
# ...and a call that has no start= of its own.
_MODEL_REMEDY = (
    "Call Model.reset() first to start from the initial conditions, or "
    "Model.save_concentrations() to make this state the model's initial one."
)
# ...and a scan whose ScanDoseWarning named a species: saving the state makes it
# the baseline, which no parameter write moves, so it would not dose them.
_DOSE_SCAN_REMEDY = "Call Model.reset() first to start from the initial conditions."


# Below this many entries, two vectors are compared in Python: numpy's call
# overhead is most of the cost of a run_until step of a small model.
_SMALL_STATE = 32


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """``np.array_equal(a, b, equal_nan=True)`` for two state vectors (issue #1701).

    Every run asks it, a ``run_until`` step included, so it is made cheap: in
    Python for a small vector, and for a large one equal bytes first, then
    equal values (``-0.0`` and ``0.0``), and NaNs only where ``a`` holds one.
    """
    if a.shape != b.shape:
        return False
    if a.size <= _SMALL_STATE:
        return all(
            x == y or (x != x and y != y) for x, y in zip(a.tolist(), b.tolist(), strict=True)
        )
    if a.tobytes() == b.tobytes() or bool((a == b).all()):
        return True
    return bool(np.isnan(a).any()) and bool(np.array_equal(a, b, equal_nan=True))


def _start_record(core, state: np.ndarray | None = None) -> tuple[str, np.ndarray]:
    """Where a run that starts now starts (issue #1701).

    ``("initial" | "live", state)``: ``"initial"`` where the state equals, value
    for value, the vector ``Model.reset()`` restores (``get_initial_state()``,
    as :func:`_warn_if_rows_start_off_the_current_state` reads it). *state* is
    the model's live state unless given: the state a call captured to start
    each of its rows from. The vector is a fresh copy the Result may keep; its
    digest is computed when first read (``Result.start_state_sha256``).
    """
    # The core's get_state() is a fresh array of its own; a caller's is copied.
    state = (
        np.asarray(core.get_state(), dtype=np.float64)
        if state is None
        else np.array(state, dtype=np.float64)
    )
    initial = np.asarray(core.get_initial_state(), dtype=np.float64)
    started_from = "initial" if _same_values(state, initial) else "live"
    state.setflags(write=False)
    return started_from, state


def _warn_if_start_restarts_the_clock(
    model,
    t_start: float,
    *,
    what: str,
    remedy: str,
    state: np.ndarray | None = None,
    started_from: str | None = None,
) -> None:
    """Warn that a call continues the last run's end state with its clock set
    back (issue #1701, :class:`LiveStartWarning`).

    It holds where the model holds exactly the state the last run wrote back
    (``Model._last_run_end``), that state is not the initial conditions, and
    the call starts before the time that run ended at. A start at or after it
    continues the run (a steady state that stopped early, then a run from the
    span's planned end), and a state the caller wrote since is one the caller
    chose. *state* is the start, the model's live state unless given; it is
    read only once the clock says the question arises. *started_from* is
    :func:`_start_record`'s verdict on it, where the caller has it.
    """
    end = model._last_run_end
    if end is None:
        return
    t_end, end_state, _ = end
    if not t_start < t_end or math.isclose(t_start, t_end, rel_tol=_CLOCK_REL_TOL):
        return
    core = model._core
    state = np.asarray(core.get_state() if state is None else state, dtype=np.float64)
    if not _same_values(state, end_state):
        return
    if started_from is None:
        initial = np.asarray(core.get_initial_state(), dtype=np.float64)
        started_from = "initial" if _same_values(state, initial) else "live"
    if started_from == "initial":
        return
    _notices.warn(
        f"{what} starts at t = {t_start:.12g} from the state the last run left at "
        f"t = {t_end:.12g}, not from the model's initial conditions: the state lives "
        "in the Model, and each run writes its end state back to it, so this "
        f"continues that run with its clock set back. {remedy} Result.started_from "
        "records which start a run had.",
        LiveStartWarning,
        code="start.continues_last_run",
        stacklevel=_notices.OUTSIDE,
    )


def _holds_loaded_libraries() -> bool:
    """Whether a Simulator keeps its compiled library loaded between
    steady-state solves: everywhere but Windows, where a loaded DLL cannot be
    deleted or replaced."""
    return os.name != "nt"


# A whole condition that compares the clock with a number: `(time()>=172800.0)`.
_NUMBER = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_CLOCK_AGAINST_NUMBER = re.compile(
    rf"\(?\s*(?:time\s*\(\s*\)\s*(?:>=|<=|>|<)\s*{_NUMBER}"
    rf"|{_NUMBER}\s*(?:>=|<=|>|<)\s*time\s*\(\s*\))\s*\)?"
)
# The clock against a number or a name, in brackets of its own: `(time()>=T)`.
_THRESHOLD = rf"({_NUMBER}|[A-Za-z_]\w*)"
_CLOCK_AGAINST_THRESHOLD = re.compile(
    rf"\(\s*(?:time\s*\(\s*\)\s*(?:>=|<=|>|<)\s*{_THRESHOLD}"
    rf"|{_THRESHOLD}\s*(?:>=|<=|>|<)\s*time\s*\(\s*\))\s*\)"
)


class Simulator:
    """Unified simulation interface for ODE, SSA, PSA, and network-free methods.

    Parameters
    ----------
    model : Model
        The model to simulate.
    method : str
        Simulation method:

        **Deterministic / network-based:**

        - ``"ode"`` — CVODE adaptive BDF integrator (deterministic)
        - ``"ssa"`` — Variant of Gillespie's direct method (exact stochastic)
        - ``"psa"`` — Partial Scaling Algorithm (approximate stochastic).
          Lin, Feng, Hlavacek, J. Chem. Phys. 150, 244101 (2019).
          Requires ``poplevel`` keyword argument.

        **Network-free (canonical tokens):**

        - ``"nf"`` — Network-free simulation (default policy; currently
          routes to ``nf_reject``).
        - ``"nf_reject"`` — Rejection/null-event algorithm (NFsim-style).
          Requires ``xml_path`` keyword argument.
        - ``"nf_exact"`` — Exact non-local network-free algorithm
          (RuleMonkey). Requires ``xml_path`` keyword argument.
        - ``"nf_fixed"`` — Legacy compatibility token.
          Recognized but unavailable in this build.

        ``xml_path`` is a ``str`` or a :class:`os.PathLike` such as the
        :class:`pathlib.Path` ``bngsim.examples.path()`` returns.

        **Legacy aliases** (accepted for compatibility):

        - ``"nfsim"`` → ``"nf_reject"``
        - ``"rulemonkey"`` / ``"rm"`` → ``"nf_exact"``
        - ``"dynstoc"`` / ``"ds"`` → unavailable compatibility alias

    poplevel : float, optional
        Critical population size N_c for PSA. Required when
        ``method="psa"``. Must be > 1. Larger values are more
        conservative (less acceleration, less approximation error).
        Typical values: 100–1000.

    connectivity : bool, optional
        Only used for ``method="nf"`` / ``"nf_reject"`` / ``"nfsim"``.
        Controls NFsim's reaction-connectivity optimization at XML
        initialization. ``False`` uses the conservative full membership
        update path; ``True`` enables the inferred dependency-graph path.
        If omitted, the underlying NFsim wrapper default is used
        (currently ``False``).

    nfsim_v1143_compat : bool, optional
        Only used for ``method="nf"`` / ``"nf_reject"`` / ``"nfsim"``.
        When true, preserve NFsim v1.14.3's extra selector draw for
        same-seed trajectory compatibility with the standalone CLI.

    block_same_complex_binding : bool, optional
        Used for ``method="nf"`` / ``"nf_reject"`` / ``"nfsim"`` and
        ``method="rm"`` / ``"rulemonkey"``. When ``True`` (the default), a
        bimolecular rule cannot bind two molecules of one complex: BNGL's
        semantics, as BNG2.pl's network applies them. ``False`` allows it.
        With the NFsim methods, a rule whose products are written apart
        (``A.B -> A + B``) and that deletes a bond or a molecule does not fire
        where the molecules it acts on would stay in one complex across
        products, whatever this setting (see ``NfsimSession`` for the cases not
        yet tested), so with ``False`` a
        gelling model can run far
        slower: it fills with ring bonds such a rule may never break, and each
        attempt on one is refused. With ``method="rm"``, ``False`` also stops
        RuleMonkey making that test, so on a model with rings such a rule can
        break a bond inside a ring, which gives wrong counts with no error.
        RuleMonkey 3.13.0 deprecates ``False`` with ``method="rm"``, and bngsim
        warns of it with a ``FutureWarning``. RuleMonkey 4.0 removes the mode,
        and once bngsim takes it, ``False`` with ``method="rm"`` is refused with
        an error. The NFsim methods keep the option. With the NFsim methods, a
        reactant a rule leaves unchanged is counted once per complex whatever
        this setting, as BNG2.pl's network counts it (see ``NfsimSession`` for
        what that means with ``False``).

    traversal_limit : int, optional
        Only used for ``method="nf"`` / ``"nf_reject"`` / ``"nfsim"``.
        NFsim ``-utl N``: after a firing, NFsim looks for the matches the firing
        may have changed only within ``N - 1`` bonds of the molecules it changed.
        ``None`` (the default) is the limit NFsim's command line sets without
        ``-utl``: one more than the molecules in the model's largest pattern,
        or no limit where a rule or a ``Molecules`` observable has a pattern
        that joins molecules with ``.`` and no bond (``A().B()``), which can
        match molecules any distance apart in a complex. Such a pattern in a
        rule whose rate parameter is 0 at the load counts here, where the
        command line drops the rule, since a parameter change can switch it
        on. A smaller limit leaves the matches past it out of date, and the
        counts come out wrong with no error: on a ring-forming model with the
        rule
        ``L(r).R(l) -> L(r!1).R(l!1)``, ``-utl 5`` bound several times the
        ligand an exact SSA does. So a value below that limit raises
        :class:`~bngsim.UsageError`, as does any value where NFsim sets no
        limit for such a pattern, and any value below 1. The check loads the
        model, so the constructor raises it, or the first run where the model does
        not load as it stands. A larger value runs, only slower. With no
        limit, a model that forms large complexes runs slower too (the
        ring-forming model above about 25 times); ``method="rm"`` may run it
        faster. bngsim never takes ``-utl`` from a BNGL action's ``param=>``,
        where models written for older NFsim often pass it.

    codegen : bool, optional
        For ``method="ode"``: when true, use a compiled C RHS, generated from
        the model bngsim built -- whatever it was loaded from (``.net``, BNGL,
        SBML, Antimony or the builder). ``None`` (default) compiles every
        model, with ``cc`` where a C toolchain builds or its library is cached,
        else with the MIR JIT on an install that has it, else it runs the
        interpreter (issue #2167). A cc library is cached on disk, so its
        compile, seconds for most models and minutes for a few, is paid once
        per model per machine. A MIR build is kept in memory, so it is paid
        once per model per process, and every later Simulator, batch row, scan
        point and steady state of the model uses it (issue #2190).
        ``BNGSIM_CODEGEN_THRESHOLD=N`` compiles only models of at least ``N``
        species, with either backend; ``256`` was the default before. ``False``
        runs the interpreter: it never compiles, and it ignores an artifact that an
        earlier Simulator or ``Model.clone()`` left on the model.

        For ``method="ssa"``: unless ``False``, a small pure mass-action model
        with no events gets a compiled propensity vector and the recompute-all
        loop, reported as ``ssa_diagnostics["propensity_backend"]``.
        ``False`` runs the interpreted propensities, on every engine the
        Simulator builds, ``run_replicates`` and ``run_batch`` included (issue
        #1213). Other methods ignore it.

    net_path : str, optional
        Deprecated and ignored (issue #803). Every backend reads the model it is
        given -- codegen since step 3, ``jacobian="jax"`` since step 4 -- so
        passing it warns and changes nothing.

    sensitivity_params : list[str], optional
        Parameter names to integrate forward sensitivities for, alongside
        the state ODEs. The result then carries a
        ``(n_times, n_species, n_params)`` ``sensitivities`` tensor whose
        ``(t, i, k)`` entry is ``∂x_i(t) / ∂p_k`` evaluated at the
        baseline parameter values. Only valid for ``method="ode"``.

        Each name must be a coordinate some write can move. A slot a model
        **function** owns — a ``functions`` block entry, or an SBML
        ``<parameter>`` an ``<assignmentRule>`` defines — is not one: the
        engine rewrites it from the function's own expression before every
        derivative evaluation, so its column can only be identically zero.
        Naming one raises :class:`ValueError` rather than returning that zero
        (issue #329); differentiate the parameters the function's expression
        reads instead. :attr:`Model.primary_param_names` omits them.

        A name the model does not have raises :class:`ParameterError`
        (``param.not_found``) here, with its close matches, not once the run
        starts. A species is pointed at ``sensitivity_ic``. One name given as a
        string raises :class:`ArgumentTypeError`, as do bytes and a value that
        does not iterate; anything else that iterates is taken in its order.

    sensitivity_ic : list[str], optional
        Species names to integrate forward initial-condition
        sensitivities for. The result carries a
        ``(n_times, n_species, n_ic)`` ``sensitivities_ic`` tensor whose
        ``(t, i, k)`` entry is ``∂x_i(t) / ∂x_k(0)``. Useful when fitting
        IC parameters via chain rule from a Python-side reparameterization
        (e.g., ``model.set_concentration("Epo", 10**theta)``) without
        a corresponding model parameter to differentiate against.
        Requires the codegen sensitivity RHS path; codegen is auto-enabled
        for any sensitivity workflow. Only valid for ``method="ode"``.
        A name that is not a species raises :class:`ModelError`
        (``species.not_found``) here, with its close matches; a parameter is
        pointed at ``sensitivity_params``.

    reaction_stats : bool, optional
        ``method="ssa"`` only. Record, at every output time, each reaction's
        cumulative firing count and integrated propensity — the two
        accumulators a likelihood-ratio (Girsanov) parameter gradient of an
        ensemble is built from — on ``Result.reaction_firing_counts`` and
        ``Result.reaction_propensity_integrals`` (``bngsim.girsanov`` turns
        them into scores and gradients). Default ``False``; enabling it
        leaves every trajectory byte-identical. Refused for PSA, whose
        scaled channels are not the exact process, and for ODE and
        network-free runs, which have no reaction channels (GH #616).
    strict_ssa : bool, optional
        Only used for ``method="ssa"`` / ``"psa"``. Default ``True``.

        SBML loader records SSA-compatibility issues at load time
        (e.g. ``reversible_non_mass_action``,
        ``assignment_rule_on_reactant``). When ``True`` the Simulator
        raises :class:`SsaValidationError` on any error-severity issue —
        this is the safe default that prevents fitting workflows from
        silently consuming wrong dynamics on broken-under-SSA constructs.

        Pass ``False`` to downgrade most error-severity issues to
        warnings (logged via :mod:`logging`) and let the Simulator
        construct anyway. This mirrors roadrunner's warn-and-run
        behavior under ``gillespie`` integration. Useful when comparing
        bngsim against roadrunner on the same model, or when the user
        understands that the dynamics under SSA will be approximate
        for these constructs.

        Two issue codes remain non-overridable even with
        ``strict_ssa=False``: ``non_integer_stoichiometry`` (SSA
        requires ±1 fire deltas) and ``fast_reaction`` (no
        fast-equilibrium constraint solver).

    sensitivity_method : {"staggered", "simultaneous"}, optional
        CVODES corrector strategy for the coupled state + sensitivity
        system. Both modes integrate state and *all* sensitivity ODEs
        as one extended ODE in a single CVODES pass; they differ only
        in how each integration step's nonlinear solve is structured:

        - ``"staggered"`` (default, ``CV_STAGGERED``): advance the
          state first, then — with the new state in hand — advance the
          sensitivity ODEs as a separate solve. Two smaller nonlinear
          solves per step instead of one big one. Often more robust
          on stiff or large systems; this is CVODES' / BNGsim's
          default.
        - ``"simultaneous"`` (``CV_SIMULTANEOUS``): solve state and
          all sensitivity variables together as one coupled
          nonlinear system at every step. Often a touch faster per
          step on small / well-conditioned problems; the per-step
          solve is larger so it can struggle on stiff or large
          systems. This is **AMICI's default**, so this is the value
          to use when you want apples-to-apples timing against AMICI.

        CVODES has a third mode (``CV_STAGGERED1``, one parameter at a
        time) that BNGsim does not currently expose.

    force_dense_linear_solver : bool, optional
        Only used for ``method="ode"``. Default ``False``. Force CVODE's
        dense direct linear solver even for large, low-density models that
        would otherwise auto-select sparse KLU, and for models the small-fill
        test sends to KLU (below). This is orthogonal to
        ``jacobian`` (which selects how the Jacobian is *computed*) — it
        overrides only the linear-solver *kind*. Intended for benchmarking
        the dense path against KLU on the same model; it has no effect in a
        build compiled without KLU (already always dense).

        Since issue #128 this reaches :meth:`steady_state` and
        :meth:`steady_state_batch` too — specifically their CVODE march, which
        routes by this same rule and reports the outcome as
        :attr:`SteadyStateResult.linear_solver`. The KINSOL polish and the
        ``dY_ss/dp`` solve factor a *reduced* matrix, whose sparsity pattern is
        a different object from the model's, and stay dense either way.

    force_sparse_linear_solver : bool, optional
        Only used for ``method="ode"``. Default ``False``. The mirror image of
        ``force_dense_linear_solver``: force sparse KLU even on a model the auto
        rule would send to the dense solver for being too small (``n_species <
        50``) or too dense (Jacobian density ``>= 10%``) with an LU factor that
        fills more than a quarter of ``n²``, or without a structural nonzero in
        its Jacobian (issue #1296). Those gates and the LU-fill tests below are
        bypassed — KLU still needs a sparsity pattern and a non-JAX Jacobian —
        so it is likewise a no-op in a build without KLU. Passing both force
        flags raises :class:`ValueError`.

        The auto rule's *small-fill* test (issue #2167) sends a model that is
        too small or too dense for the size/density gates to KLU anyway when
        KLU's estimate of its LU fill is at most 25% of ``n²`` and the
        analytical Jacobian is in use: there KLU factors faster than the dense
        LU. ``BNGSIM_SPARSE_LU_FILL_MAX`` (a number from 0 to 1, read when the
        Simulator is built and at each run) replaces that bound for the
        process, and ``0`` turns the test off; ``force_dense_linear_solver=True``
        keeps one model dense.

        It also keeps KLU where the *LU-fill* test would leave it. A model of
        256 to 5,000 species with a sparse Jacobian but an LU factor estimated
        to fill 10% or more of ``n²`` — typical of rule-derived networks, where
        a few hub species couple to most complexes — is factored with the BLAS
        dense solver by default, on a build that has one
        (``bngsim.HAS_LAPACK_DENSE``) and with the analytical Jacobian in use.
        ``force_sparse_linear_solver=True`` is the way back to KLU for a model
        that rule misjudges; ``model._core.jacobian_sparsity["lu_fill_estimate"]``
        reports the estimate.

        Intended for measuring the auto-selection rule against its own
        alternative: forced-dense shows what KLU buys on large sparse networks,
        forced-sparse shows KLU's setup and indexing overhead on the small dense
        ones. A model that is *both* too dense to have been graph-colored and
        without a usable analytical Jacobian has no way to fill a sparse matrix
        at all; ``run()`` raises there rather than quietly reverting to dense.

        Applies to :meth:`steady_state` as well (issue #128) — with one
        difference: a model whose Jacobian has *no structural nonzero* is left on
        the dense solver there even when forced, where ``run()`` takes KLU with
        the analytical Jacobian and raises with ``jacobian="fd"``. f(y) ≡ 0
        makes such a model a steady state that solves immediately, as it did
        before #128.
    klu_ordering : {"amd", "colamd", "natural"}, optional
        Only used for ``method="ode"``, and only where the linear solver is KLU.
        The ordering KLU factors the Newton matrix in, for this Simulator alone
        (issue #2306): ``"amd"``, ``"colamd"`` (SUNDIALS' own default) or
        ``"natural"`` (none), in any case. Default ``None``: the ordering
        ``BNGSIM_KLU_ORDERING`` names, and AMD where that is unset. A name given
        here is used whatever the variable says, so two Simulators in one
        process can factor one model in two orderings; any other name raises
        :class:`ValueError`. The ordering changes the factor, so a run's cost
        and its last bits, and not its answer. A run on a dense solver does not
        read it.

        It reaches :meth:`run`, :meth:`run_batch` and the march of
        :meth:`steady_state`. The ordering that ran is
        ``result.record["backend"]["klu_ordering"]`` (``None`` where the solver
        was not KLU) and :attr:`SteadyStateResult.klu_ordering` (``""`` there);
        ``result.solver_stats["klu_ordering"]`` has it as a number, 0 for AMD,
        1 for COLAMD and 2 for natural, and -1 where the solver was not KLU.
    switches : {"held", "live"}, optional
        The engine an ODE run is made on. Leave it out for the default, the
        held engine (issue #2060). For each switch of the model (an ``if()`` or
        a ``floor()`` on the time, say) it holds the branch the switch is on,
        stops exactly where the switch flips, sets the branch that holds just
        after, and goes on from there. It takes switches on the time, on
        parameters, on a counter clock (a species no reaction consumes, made at
        constant rates) and on the state, and events, in plain runs and with
        forward-sensitivity columns, which jump at each switch by how its time
        moves with each parameter and with the state the run starts from.

        ``"live"`` is the engine that was the default before, which reads each
        switch where the solver evaluates it. It is kept for one release, as a
        way back for a model whose results got worse with the change, and is
        then removed (issue #2064): if you need it, please report the model.
        A run with ``jacobian="jax"`` is made on it whatever the default is.

        A model the held engine does not take is refused by name, a
        :class:`bngsim.NotSupportedError` with a ``held.*`` code, and is never
        run on the other engine instead. The Simulator runs a held copy of
        ``model``: what is set on ``model`` is carried into the copy at each
        :meth:`run`, and ``model`` is left where the run ended. Which engine
        made a run is in its :attr:`Result.record`, under ``run`` as
        ``switches``. A subclass of :class:`Simulator` runs on ``"live"``.
        ``docs/development/held-engine.md`` says what the held engine owes.

    Examples
    --------
    >>> model = bngsim.Model.from_net("model.net")
    >>> sim = bngsim.Simulator(model, method="ode")
    >>> result = sim.run(t_span=(0, 100), n_points=101)
    >>> result.time.shape
    (101,)

    >>> ssa = bngsim.Simulator(model, method="ssa")
    >>> result = ssa.run(t_span=(0, 100), n_points=101, seed=42)

    >>> psa = bngsim.Simulator(model, method="psa", poplevel=300)
    >>> result = psa.run(t_span=(0, 100), n_points=101, seed=42)

    >>> # Network-free (all equivalent):
    >>> nf1 = bngsim.Simulator(model, method="nf", xml_path="m.xml")
    >>> nf2 = bngsim.Simulator(model, method="nf_reject", xml_path="m.xml")
    >>> nf3 = bngsim.Simulator(model, method="nfsim", xml_path="m.xml")
    >>> rm = bngsim.Simulator(model, method="rm", xml_path="m.xml")
    """

    # All tokens accepted by the constructor (used for documentation;
    # actual validation is done by normalize_method()).
    METHODS = {
        "ode",
        "ssa",
        "psa",
        "nf",
        "nf_reject",
        "nf_exact",
        "nf_fixed",
        "nfsim",
        "rulemonkey",
        "rm",
        "dynstoc",
        "ds",
    }

    #: The engine this class runs, as ``switches=`` names it; each run's
    #: record keeps it, so a rerun is made on the same engine (issue #2052).
    _SWITCHES = "live"

    __slots__ = (
        "_reaction_stats",
        "_strict_ssa",
        # The cc propensity library __init__ built for an exact SSA, or "" (GH
        # #190); _new_ssa_engine hands it to every engine.
        "_ssa_propensity_lib",
        "_model",
        "_method",
        "_canonical_method",
        "_requested_method",
        "_sim",
        "_rm_clock_offset",
        "_xml_params",
        "_xml_compartments",
        "_xml_seed_species",
        "_xml_stop_names",
        "_rtol",
        "_atol",
        # Issue #196 — per-species absolute tolerance, or None for the scalar
        # `_atol` above. Kept beside it rather than replacing it: the scalar is
        # still what the scalar-shaped consumers read (the steady_state
        # early-stop cutoff), so both have to be resolvable at once.
        "_atol_vec",
        # Issue #213 — a pinned TrackingAtol, or None. Mutually exclusive with
        # `_atol_vec`: the tracking spec carries its own (already resolved)
        # ceiling, so keeping both would leave two answers to "which vector".
        "_atol_track",
        "_atol_set",
        # Issue #1420 — set_tolerances was given an ExactAtol: `_atol` is held
        # exactly rather than read as a ceiling.
        "_atol_exact",
        # Issue #1446 — a scalar atol is read as a ceiling on this Simulator's
        # sensitivity runs even where they are on CVODES' difference quotient,
        # as on a plain run. Set only by the JAX bridge (see _ceiling_of).
        "_ceiling_on_the_quotient",
        # Issue #1420 — (rtol, the scalar, the per-species atol they gave) at the
        # start of the stored trajectory, which the run_until steps after it keep.
        "_trajectory_atol",
        # Issue #1660 — where a batch or scan reads "auto" from its rows' starts:
        # a callable giving them, set by _auto_from for the call's resolution.
        "_auto_starts",
        "_max_steps",
        "_stop_conditions",
        # Interactive simulation state
        "_current_time",
        "_clock_token",
        "_snapshot_stack",
        # True only inside run_until: the run continues the stored trajectory
        # (SolverOptions.continues_trajectory — keeps the GH #132 gate's count)
        "_continues_trajectory",
        # NFsim-specific
        "_xml_path",
        # Issue #1703: {"path", "sha256"} of the XML a network-free run reads.
        "_xml_record",
        # PSA-specific
        "_poplevel",
        # ODE Jacobian strategy
        "_jacobian",
        # GH #176: the auto analytical Jacobian failed to integrate this
        # Simulator's last run and the FD retry succeeded, so a run_until step
        # that continues that run goes straight to FD. Any other run, and every
        # run_batch row, places its own bet (issue #1722).
        "_ode_jacobian_fell_back",
        # ...and where that run left the model: its Model._last_run_end and its
        # parameter values. A step continues it only from exactly there, so a
        # reset, set_time, restore, intervene or set_param in between, or
        # another Simulator's run, starts a new trajectory (issue #1722).
        "_ode_fell_back_end",
        # Issue #1722: whether this Simulator has logged a retry on the FD
        # Jacobian, of a run's or of a steady-state march's (issue #127). Each
        # retry is said once; a later one is on its own result.
        "_ode_jacobian_retry_said",
        "_ss_jacobian_retry_said",
        # Force dense linear solver over auto-selected sparse KLU (benchmarking)
        "_force_dense_linear_solver",
        # ...and the mirror flag, forcing KLU past the size/density gates (GH #29)
        "_force_sparse_linear_solver",
        # The ordering KLU factors in, "" for the process's (issue #2306)
        "_klu_ordering",
        # Code-generated RHS support
        "_codegen",
        "_codegen_so_path",
        # Issue #2225 — the library at _codegen_so_path, loaded for the
        # steady-state solves and kept loaded between them, as the core
        # simulator keeps its own for run().
        "_ss_codegen_library",
        "_codegen_c_source",
        # Issue #708 — which parameters were attached to an expression when the
        # artifact was built; None with no artifact.
        "_codegen_attachment",
        # ...and whether it was built for a sensitivity run.
        "_codegen_for_sens",
        # Whether the artifact is one whose record holds the switch gate's
        # verdict, to be asked again where a sensitivity run starts.
        "_codegen_watch_gate",
        # What a sensitivity build that failed was asked for, so that a call
        # that goes on without it does not ask again until that changes.
        "_codegen_sens_failed_for",
        # Memoized: does the codegen artifact export bngsim_codegen_sens_rhs?
        # (issue #358 — decides the in-branch switch-time refusal narrowing)
        "_codegen_sens_rhs_available",
        # Issue #2410 — memoized with it: the notice of why the artifact has no
        # analytic sensitivity RHS, which each run on it carries.
        "_sens_decline_notices_memo",
        # Issue #2410 — what this Simulator said while it was built
        # (_notices.building), which each Result of its runs carries.
        "_built_notices",
        "_net_path",
        # JAX AD Jacobian support
        "_jax_jac_evaluator",
        # CVODES forward sensitivities
        "_sensitivity_params",
        "_sensitivity_ic",
        "_sensitivity_method",
        # GH #198 — memoized expression output-sensitivity support map; lazily filled.
        "_expr_sens_support_memo",
        # Issue #938 — what a time course on the difference quotient cannot
        # differentiate through in this model, for the columns it was asked of.
        "_fallback_crossing_memo",
        "_conditions_synced_for",
        "_fallback_scan_cache",
        "_branch_scan_cache",
    )

    #: Set by :func:`bngsim._notices.building` (issue #2410).
    _built_notices: tuple[_notices.Notice, ...]

    def __new__(cls, *args: Any, switches: str | None = None, **kwargs: Any) -> Simulator:
        # Issues #2052, #2060: a Simulator of an ODE run is one on the held
        # engine, unless the caller asks for the other.
        if cls is Simulator and (
            switches == "held" or (switches is None and _runs_held(*args, **kwargs))
        ):
            cls = HeldSimulator
        return super().__new__(cls)

    # Issue #2410: what is said while the Simulator is built goes on each of its
    # runs. The wrapper is a frame between the caller and this one, so a warning
    # here that names the caller's line counts it (stacklevel=3).
    @_notices.building
    def __init__(
        self,
        model: Model,
        method: str = "ode",
        *,
        xml_path: str | os.PathLike[str] = "",
        poplevel: float | None = None,
        gml: int | None = None,
        connectivity: bool | None = None,
        nfsim_v1143_compat: bool = False,
        block_same_complex_binding: bool = True,
        traversal_limit: int | None = None,
        jacobian: str = "auto",
        force_dense_linear_solver: bool = False,
        force_sparse_linear_solver: bool = False,
        klu_ordering: str | None = None,
        codegen: bool | None = None,
        net_path: str = "",
        sensitivity_params: list[str] | None = None,
        sensitivity_ic: list[str] | None = None,
        sensitivity_method: str = "staggered",
        strict_ssa: bool = True,
        reaction_stats: bool = False,
        switches: str | None = None,
    ) -> None:
        if not isinstance(model, Model):
            # Simulator(path) failed inside this constructor, with "'str' object has
            # no attribute '_want_output_sens'" (issue #1700).
            _require_model(model)
        # Issue #2052: the engine for the model's switches. "held", the default
        # of an ODE run, builds a HeldSimulator (__new__), whose __init__ comes
        # here with the held copy.
        if switches is not None and switches not in _held_engine.SWITCHES:
            raise UsageError(
                f"switches must be one of {_held_engine.SWITCHES}, got {switches!r}",
                code="usage.invalid_argument",
                details={"argument": "switches", "value": repr(switches)},
            )
        if switches == "held" and not isinstance(self, HeldSimulator):  # pragma: no cover
            raise TypeError("Simulator(switches='held') is built by Simulator.__new__")
        # bngsim.examples.path() hands out a Path, which the network-free cores
        # refused with a raw pybind11 TypeError (issue #1924).
        xml_path = _xml_path_arg(xml_path)
        # A string met a raw TypeError from the engine's binding at the run, and
        # a NumPy array of names a ValueError from `x or []` here (issue
        # #1925): each is a list of names from here on.
        sensitivity_params = _sensitivity_names_arg("sensitivity_params", sensitivity_params)
        sensitivity_ic = _sensitivity_names_arg("sensitivity_ic", sensitivity_ic)
        # An SBML display name of one element is that element (issue #1970), by
        # its name from here on, so every check below reads the name.
        if sensitivity_params:
            sensitivity_params = _by_name(model, sensitivity_params, "parameters")
        if sensitivity_ic:
            sensitivity_ic = _by_name(model, sensitivity_ic, "species")
        # Normalize the user-facing method token before backend dispatch.
        # normalize_method() validates the token, checks availability,
        # and returns (canonical, dispatch) where dispatch is the
        # internal backend key (e.g. "nfsim").
        canonical, dispatch = normalize_method(method)

        # GH #616 — per-reaction firing counts and propensity integrals describe
        # the exact SSA's sampled process. PSA's channels are scaled (a fire moves
        # m_r molecules at intensity a_r/m_r) and ODE / network-free runs have no
        # reaction channels, so the request is refused rather than answered with
        # a block that means something else.
        if reaction_stats and dispatch != "ssa":
            raise UsageError(
                "reaction_stats=True records the exact SSA's per-reaction firing counts "
                f"and propensity integrals; method={method!r} does not run one "
                "(use method='ssa')",
                code="usage.method_unsupported",
                remedies=[use_method("ssa")],
            )
        self._reaction_stats = bool(reaction_stats)
        self._strict_ssa = bool(strict_ssa)
        # Set here, ahead of the rest of the codegen state below, because the SSA
        # branch's _new_ssa_engine reads both.
        self._codegen = codegen
        self._ssa_propensity_lib = ""

        self._model = model
        # GH #198: stash whether expression output sensitivities will be needed,
        # BEFORE the codegen prep below (which runs in this __init__, ahead of the
        # self._sensitivity_* assignments) reads it to decide whether to emit the
        # bngsim_codegen_output_sens evaluator. Its build-time differentiation is
        # expensive on large functional models, so a non-sensitivity run must not
        # pay it. The .so cache key carries this flag (prepare_model_codegen), so
        # a non-sensitivity .so is never reused for a sensitivity run.
        #
        # Issue #209: the flag is also the RECORD of what the codegen artifact
        # already sitting on the model was built with — ``_prepare_output_sens_codegen``
        # relies on that reading — so capture the incoming value before clobbering
        # it. The reuse block below needs it to tell "the model carries a
        # sensitivity artifact" from "the model carries a plain one", and since
        # #209 gates ``bngsim_codegen_sens_rhs`` on the same flag, inheriting the
        # wrong one is a silent drop to CVODES' difference quotient rather than a
        # missing evaluator.
        want_sens_run = bool(sensitivity_params or sensitivity_ic)
        # Issue #708 — read off what is recorded beside the artifact, where it
        # used to be read off the flag: a sensitivity run that rebuilt its own
        # artifact sets the flag for that build, and a plain artifact another
        # Simulator had left on the model was then taken for a sensitivity one.
        model_codegen_has_sens = bool(getattr(model, "_codegen_for_sens", False))
        model._want_output_sens = want_sens_run
        self._requested_method = method  # original user token
        self._method = dispatch  # internal dispatch key
        self._canonical_method = canonical
        self._xml_path = xml_path
        self._xml_record: dict[str, Any] | None = None
        self._rm_clock_offset = False
        # nf/rm: the XML's <Parameter> elements, id -> value=, None when the XML
        # cannot be read (issue #1360).
        self._xml_params: dict[str, float | None] | None = {}
        # The compartments of an NFsim model's XML (a parameter write is refused).
        self._xml_compartments: list[str] | None = []
        # nf/rm: the XML's seed species, BNGL name -> <Species id=>, None when
        # the XML cannot be read (issue #1373).
        self._xml_seed_species: dict[str, str | None] | None = {}
        # nf/rm: the observables, functions and parameters the XML declares, read
        # when the backend is, for the names a stop condition can read; None when
        # the XML cannot be read (issue #1509).
        self._xml_stop_names: tuple[list[str], list[str], list[str]] | None = None
        self._poplevel: float = 0.0

        # Log normalization when it changes the token.
        if method != dispatch:
            logger.debug(
                "Method normalized: '%s' → canonical='%s', dispatch='%s'",
                method,
                canonical,
                dispatch,
            )

        # Validate PSA-specific options
        if dispatch == "psa":
            if poplevel is None:
                raise UsageError(
                    "method='psa' requires poplevel=N_c (critical "
                    "population size). Typical values: 100–1000. "
                    "See Lin, Feng, Hlavacek, J. Chem. Phys. 150, "
                    "244101 (2019).",
                    code="usage.missing_argument",
                    remedies=[pass_argument("poplevel")],
                )
            if not poplevel > 1.0:  # NaN too: it ran as exact SSA
                raise UsageError(
                    f"poplevel must be > 1 for PSA. Got {poplevel}. "
                    "For exact stochastic simulation, use method='ssa'."
                )
            self._poplevel = float(poplevel)
        elif poplevel is not None:
            raise UsageError(
                f"poplevel is only valid for method='psa', "
                f"not method='{method}'. Use method='psa' to "
                "enable partial scaling.",
                code="usage.method_unsupported",
                remedies=[use_method("psa")],
            )

        # Create the appropriate C++ simulator based on dispatch key
        # Typed as Any because it's runtime-dispatched: CvodeSimulator,
        # SsaSimulator, or NfsimSimulator depending on `dispatch`.
        self._sim: Any
        if dispatch == "ode":
            from bngsim._bngsim_core import CvodeSimulator

            # GH #113: fast="true" reactions declare a fast-equilibrium
            # constraint bngsim has no solver for. Under SSA this is caught by
            # validate_for_ssa; under ODE the kinetic law would otherwise
            # integrate as an ordinary reaction, silently ignoring the
            # constraint. The loader already recorded a fast_reaction SsaIssue
            # (kept loadable so the SSA validate/override contract is intact),
            # so surface it here. Refuse by default;
            # BNGSIM_ALLOW_UNSUPPORTED_CONSTRUCTS=1 restores the silent
            # approximation (cf. the delay/AlgebraicRule load-time gate).
            #
            # A ring of rates written in terms of each other (`X' =
            # rateOf(Y); Y' = rateOf(X)`) is an algebraic loop, and has no
            # right-hand side to integrate (lanl/bngsim#991).
            #
            # Both are read by ode_refusals, which Model.describe() reports
            # from too (issue #1705), so the two cannot disagree.
            refusals = ode_refusals(model)
            if refusals:
                raise ModelError(refusals[0][1])

            self._sim = CvodeSimulator(model._core)
        elif dispatch in ("ssa", "psa"):
            # SBML-loaded models carry a list of SsaIssue records (populated
            # by _sbml_loader). Run validation BEFORE constructing the
            # C++ simulator: errors abort with SsaValidationError; warnings
            # are logged and execution continues. .net / builder models
            # have an empty list and pass through unchanged.
            #
            # ``strict_ssa=False`` lets callers run SSA on models with
            # known-broken kineticLaw shapes (e.g. reversible_non_mass_action,
            # AR-on-reactant) — the default of True matches bngsim's
            # cautious-at-SSA philosophy; the override mirrors roadrunner's
            # warn-and-run UX for users who understand the limitations and
            # want to do bngsim↔rr comparisons. Two issue codes remain
            # non-overridable because they violate SSA's discrete-fire model
            # at the kernel level: non_integer_stoichiometry (no fractional
            # ±N firing) and fast_reaction (no fast-equilibrium constraint
            # solver between fires).
            ssa_issues = validate_for_ssa(model)
            ssa_errors = [i for i in ssa_issues if i.severity == "error"]
            ssa_warnings = [i for i in ssa_issues if i.severity == "warning"]
            if ssa_errors:
                if strict_ssa:
                    raise SsaValidationError(ssa_issues)
                hard_errors = [
                    i for i in ssa_errors if i.code in SsaValidationError.NON_OVERRIDABLE_CODES
                ]
                if hard_errors:
                    raise SsaValidationError(hard_errors, override_attempted=True)
                for e in ssa_errors:
                    loc = f" [{e.location}]" if e.location else ""
                    logger.warning(
                        "SSA validation (strict_ssa=False, downgraded): %s%s — %s",
                        e.code,
                        loc,
                        e.message,
                    )
            for w in ssa_warnings:
                loc = f" [{w.location}]" if w.location else ""
                logger.warning("SSA validation: %s%s — %s", w.code, loc, w.message)

            # GH #190 — for exact SSA, build a cc-compiled structure-specialized
            # propensity .so so eligible small mass-action models take the
            # RR-parity recompute-all + flat-scan loop by DEFAULT (no MIR). The
            # C++ side makes the final eligibility/size decision and ignores it
            # for PSA / events / functional / large-nr models; this just provides
            # the artifact, cached on disk so an ensemble compiles once, and
            # _new_ssa_engine hands it to every engine this Simulator builds.
            # Skipped for PSA (recompute-all needs exact SSA), when
            # codegen=False, when BNGSIM_SSA_NO_CODEGEN is set, or when a
            # BNGSIM_SSA_PROP_{CC,JIT} env override selects an in-process backend
            # instead (then the C++ side compiles the source itself).
            if (
                dispatch == "ssa"
                and codegen is not False
                and not _ssa_flag_on("BNGSIM_SSA_NO_CODEGEN")
                and not _ssa_flag_on("BNGSIM_SSA_PROP_CC")
                and not _ssa_flag_on("BNGSIM_SSA_PROP_JIT")
            ):
                try:
                    from bngsim._codegen import prepare_ssa_propensity_lib

                    self._ssa_propensity_lib = prepare_ssa_propensity_lib(model) or ""
                    if self._ssa_propensity_lib:
                        logger.debug("SSA propensity .so ready: %s", self._ssa_propensity_lib)
                except Exception:
                    # Only BNGSIM_CODEGEN_STRICT raises from the build (#1544).
                    if _codegen_toolchain.codegen_strict():
                        raise
                    logger.debug("SSA propensity codegen skipped", exc_info=True)

            # PSA shares SsaSimulator; dispatch happens at run time.
            # Event-with-delay rejection happens C++-side at run() entry.
            self._sim = self._new_ssa_engine(model._core)
        elif dispatch == "nfsim":
            from bngsim._bngsim_core import HAS_NFSIM

            if not HAS_NFSIM:
                raise BngsimError(
                    "NFsim support is not present in this bngsim install. "
                    "The vendored NFsim backend at third_party/nfsim/ is "
                    "built by default; this install was either configured "
                    "with -DBNGSIM_BUILD_NFSIM=OFF or installed from a "
                    "wheel that excludes NFsim.",
                    code="env.feature_not_built",
                )
            if not xml_path:
                raise UsageError(
                    f"method='{method}' requires xml_path=... pointing to a BNG XML file.",
                    code="usage.missing_argument",
                    details={"argument": "xml_path", "method": method},
                    remedies=[pass_argument("xml_path")],
                )
            from bngsim._bngsim_core import NfsimSimulator
            from bngsim._network_free_checks import (
                declared_compartments,
                int_argument,
                refuse_context_tags,
                refuse_lost_tables,
                refuse_nfsim_compartment_models,
                refuse_nfsim_rate_laws,
                refuse_nfsim_two_bonds,
                refuse_time_dependent_rate_laws,
                set_nfsim_traversal_limit,
            )
            from bngsim._network_free_params import xml_parameters, xml_seed_species

            refuse_time_dependent_rate_laws(xml_path, "nfsim")
            refuse_nfsim_rate_laws(xml_path)
            refuse_context_tags(xml_path, "nfsim")
            refuse_nfsim_two_bonds(xml_path)
            refuse_lost_tables(xml_path, "nfsim")
            refuse_nfsim_compartment_models(xml_path)
            # A compartment model runs; a run with a changed parameter is refused.
            self._xml_compartments = declared_compartments(xml_path)
            self._sim = NfsimSimulator(xml_path)
            # The parameters the backend has, which each run hands it the model's
            # values of where the model has changed them (issue #1360).
            self._xml_params = xml_parameters(xml_path)
            self._xml_seed_species = xml_seed_species(xml_path)
            self._xml_stop_names = _xml_stop_names(xml_path)
            if gml is not None:
                self._sim.set_molecule_limit(int_argument("gml", gml))
            if connectivity is not None:
                self._sim.set_connectivity(bool(connectivity))
            if nfsim_v1143_compat:
                self._sim.set_nfsim_v1143_compat(True)
            # Always propagate so explicit False reaches C++ (default is True
            # on both sides).
            self._sim.set_block_same_complex_binding(bool(block_same_complex_binding))
            if traversal_limit is not None:
                set_nfsim_traversal_limit(self._sim, traversal_limit)
        elif dispatch == "rulemonkey":
            from bngsim._bngsim_core import HAS_RULEMONKEY

            if not HAS_RULEMONKEY:
                raise BngsimError(
                    "RuleMonkey support is not present in this bngsim "
                    "install. The vendored RuleMonkey backend at "
                    "third_party/rulemonkey/ is built by default; this "
                    "install was either configured with "
                    "-DBNGSIM_BUILD_RULEMONKEY=OFF or installed from a "
                    "wheel that excludes RuleMonkey.",
                    code="env.feature_not_built",
                )
            if not xml_path:
                raise UsageError(
                    f"method='{method}' requires xml_path=... pointing to a BNG XML file.",
                    code="usage.missing_argument",
                    details={"argument": "xml_path", "method": method},
                    remedies=[pass_argument("xml_path")],
                )
            from bngsim._bngsim_core import RuleMonkeySimulator
            from bngsim._network_free_checks import (
                int_argument,
                refuse_context_tags,
                refuse_lost_tables,
                refuse_rulemonkey_compartments,
                refuse_rulemonkey_filtered_rates,
                rulemonkey_clock,
            )
            from bngsim._network_free_params import xml_parameters, xml_seed_species
            from bngsim._rulemonkey_session import (
                load_rulemonkey,
                refuse_rulemonkey_mixed_scope,
                warn_rulemonkey_diagnostics,
                warn_unblocked_same_complex_binding,
            )

            refuse_rulemonkey_compartments(xml_path)
            refuse_rulemonkey_filtered_rates(xml_path)
            refuse_context_tags(xml_path, "rulemonkey")
            refuse_lost_tables(xml_path, "rulemonkey")
            # Elapsed time, which keeps event times small at a large t_start. A
            # model that reads the clock reads model time (issue #1022): through
            # time(), from a copy of its XML whose clock is time() + __bngsim_t0,
            # set to each run's t_start (issue #1063), since on model time itself
            # RuleMonkey 3.11.0's waiting times rounded away there. A model with a
            # table indexed by the clock is not offset and runs on model time,
            # where RuleMonkey 3.12.0 keeps its waiting times (issue #1063,
            # bngsim/_rulemonkey_clock.py).
            readers, tables = rulemonkey_clock(xml_path)
            reads_clock = bool(readers)
            self._rm_clock_offset = reads_clock and not tables
            if self._rm_clock_offset:
                from bngsim._rulemonkey_clock import offset_clock_xml

                # RuleMonkey reads the copy and its table files here, once.
                with offset_clock_xml(xml_path) as rm_xml:
                    self._sim = load_rulemonkey(RuleMonkeySimulator, rm_xml)
            else:
                self._sim = load_rulemonkey(RuleMonkeySimulator, xml_path)
            refuse_rulemonkey_mixed_scope(self._sim)
            self._xml_params = xml_parameters(xml_path)
            self._xml_seed_species = xml_seed_species(xml_path)
            self._xml_stop_names = _xml_stop_names(xml_path)
            warn_rulemonkey_diagnostics(self._sim, stacklevel=2)
            self._sim.set_reads_clock(reads_clock and not self._rm_clock_offset)
            if gml is not None:
                self._sim.set_molecule_limit(int_argument("gml", gml))
            warn_unblocked_same_complex_binding(bool(block_same_complex_binding))
            self._sim.set_block_same_complex_binding(bool(block_same_complex_binding))
        # Default solver options (ODE only)
        self._rtol = 1e-8
        self._atol = 1e-8
        self._atol_vec: list[float] | None = None
        self._atol_track: TrackingAtol | None = None
        # Whether set_tolerances gave an atol: where it did not, the "scaled"
        # steady-state criterion marches at atol="auto" (issue #1001).
        self._atol_set = False
        self._atol_exact = False
        self._ceiling_on_the_quotient = False
        self._trajectory_atol: tuple[float, float, list[float] | None] | None = None
        self._auto_starts: Callable[[], list[np.ndarray]] | None = None
        self._max_steps = 10000
        self._jacobian = jacobian
        self._ode_jacobian_fell_back = False
        self._ode_fell_back_end: tuple[tuple[float, np.ndarray, object], np.ndarray] | None = None
        self._ode_jacobian_retry_said = False
        self._ss_jacobian_retry_said = False
        # GH #29: the two pins contradict each other, and a benchmark that got
        # auto-selected numbers back under a "forced" label would be worse than
        # one that failed. Refuse at construction rather than letting either win.
        if force_dense_linear_solver and force_sparse_linear_solver:
            raise UsageError(
                "force_dense_linear_solver and force_sparse_linear_solver are "
                "mutually exclusive; pass at most one. Omit both for the "
                "size/density auto-selection.",
                code="usage.conflicting_arguments",
            )
        self._force_dense_linear_solver = bool(force_dense_linear_solver)
        self._force_sparse_linear_solver = bool(force_sparse_linear_solver)
        self._klu_ordering = _klu_ordering_name(klu_ordering)
        self._jax_jac_evaluator = None

        # Registered stop conditions.
        self._stop_conditions: list[_StopCondition] = []

        # Interactive simulation state
        self._current_time: float = 0.0
        # Issue #1701: this Simulator's mark on the run-end record it writes, so
        # that only its own set_time moves that record's time (another
        # Simulator's clock says nothing of where this one's run left the state).
        self._clock_token = object()
        self._continues_trajectory = False
        self._snapshot_stack: list[dict] = []

        # Code-generated RHS support, including model-based codegen reuse.
        self._codegen_so_path = ""
        self._ss_codegen_library = None
        # In-process MIR micro-JIT source (GH #78). When the JIT backend is
        # selected (BNGSIM_CODEGEN_JIT=mir), the codegen C source is JIT-compiled
        # in C++ instead of being built into a .so by `cc` and dlopen'd. Carries
        # the generated source string; mutually exclusive with _codegen_so_path.
        self._codegen_c_source = ""
        self._codegen_attachment: tuple | None = None
        self._codegen_for_sens = False
        self._codegen_watch_gate = False
        self._codegen_sens_failed_for: tuple | None = None
        jit_backend = _codegen_jit_backend()
        net_path_str = str(net_path) if net_path else ""
        self._net_path = net_path_str
        if net_path_str:
            warnings.warn(
                "Simulator(net_path=...) is deprecated and ignored: every backend, "
                "jacobian='jax' included, reads the model it is given.",
                DeprecationWarning,
                stacklevel=_stacklevel_outside_bngsim(),
            )

        # ── Lazy analytical Functional Jacobian + large-model auto-codegen ────
        # (GH #145) Both are consumed ONLY by ODE solves, so they are deferred
        # off the model-load path and triggered here, at ODE-solve setup. Non-ODE
        # dispatch (SSA/PSA/NFsim/RuleMonkey) never reaches this branch, so it
        # never pays the SymPy derivation or the codegen compile.
        if dispatch == "ode":
            _check_sparse_lu_fill_setting()
            # Derive the analytical Functional Jacobian (GH #76) on first need.
            # prepare_analytical_jacobian() is once-only per model (its sentinel),
            # so repeated solves / repeated Simulators on one model derive at most
            # once, and a warmed parent passes the derived terms to clones with no
            # re-derive (warm-before-clone, GH #145 §3). jacobian="fd" needs no
            # analytical terms; "jax" uses autodiff — both skip the derivation.
            # The eager escape hatch (defer_jacobian=False / BNGSIM_EAGER_JACOBIAN
            # =1) already warmed the model at load, so this is then a no-op.
            if jacobian in ("auto", "analytical"):
                model.prepare_analytical_jacobian()
            # Issue #1339: the quotients every ODE run watches for a step across
            # a pole, listed once per model as the Jacobian is.
            model.prepare_pole_guards()

            # Automatic codegen, relocated from the SBML loader (GH #145 §4). It
            # triggers at/above BNGSIM_CODEGEN_THRESHOLD species, 0 by default, so every
            # model compiles: a compiled RHS re-runs faster than the interpreter at
            # every size measured (issue #2167, _CODEGEN_THRESHOLD_DEFAULT). Ordered
            # AFTER the Jacobian attach: the codegen analytical-Jacobian emitter
            # (generate_jacobian_from_model) declines unless
            # analytical_jacobian_complete is set, so the attach must populate it first
            # — the load-time "attach before codegen" invariant, preserved. Every model
            # qualifies, .net and BNGL ones included: since #803 every codegen build
            # compiles the built model, so a .net model no longer needs a path of its
            # own (it used to be excluded to keep "issue #15's derived-parameter chain
            # rules", which the model path has handled since #99). Skipped when the
            # caller set codegen explicitly (True is handled below; False opts out),
            # when BNGSIM_NO_CODEGEN is set, when the model already prepared codegen (a
            # prior Simulator — amortized, like the load-time path was), below
            # threshold, and on a sensitivity run: _auto_codegen_for_sensitivity builds
            # the same artifact there, so building it here too only paid a failed
            # compile twice (#803: 1231 s to fail instead of 601 s on a 172k-reaction
            # network). Writes onto the model so the reuse block below inherits it and a
            # warm clone carries it, exactly as the loader did.
            if (
                codegen is None
                and not want_sens_run
                and not getattr(model, "_codegen_so_path", "")
                and not getattr(model, "_codegen_c_source", "")
                and not os.environ.get("BNGSIM_NO_CODEGEN")
                and model.n_species >= _auto_codegen_threshold()
            ):
                # Issue #1544: a toolchain already found unable to build anything
                # is refused inside the build, past the artifact cache, and is not
                # remembered per model below; BNGSIM_CODEGEN_STRICT makes any failed
                # build an error instead of a fallback.
                _failure_key = _auto_codegen_failure_key(model, jit_backend)
                if _failure_key is not None and _failure_key in _AUTO_CODEGEN_FAILURES:
                    if _codegen_toolchain.codegen_strict():
                        raise _codegen_toolchain.strict_refusal(
                            "automatic codegen of this model",
                            f"its build failed at {_AUTO_CODEGEN_FAILURES[_failure_key]}",
                        )
                    _log_auto_codegen_skip(_failure_key)
                else:
                    # Remembered under the backend asked for, the one looked up
                    # above, whichever built (issue #1852).
                    _asked_backend = jit_backend
                    try:
                        # cc, or the MIR JIT where no C toolchain can build
                        # (issue #1852); jit_backend follows it, so the reuse
                        # below takes the artifact this built.
                        jit_backend, _cg_artifact = prepare_model_codegen_artifact(
                            model, jit_backend, check_fallback=True
                        )
                        if _cg_artifact is not None:
                            if jit_backend:
                                model._codegen_c_source = str(_cg_artifact)
                            else:
                                model._codegen_so_path = str(_cg_artifact)
                            model._codegen_attachment = _built_for(model)
                            model._codegen_for_sens = want_sens_run
                            model_codegen_has_sens = want_sens_run
                        # Aliased: a plain import would make the name local to
                        # all of __init__ and shadow the module-level one below.
                        from bngsim._codegen import last_codegen_error as _last_cg_error

                        _failed: BaseException | None = _last_cg_error()
                    except Exception as e:
                        logger.debug("Auto-codegen skipped: %s", e)
                        _failed = e
                    if _failed is not None and _codegen_toolchain.codegen_strict():
                        raise _codegen_toolchain.strict_refusal(
                            "automatic codegen of this model", _failed
                        ) from _failed
                    # A toolchain failure is kept as the toolchain's verdict, for
                    # every model, and refused in the build (issue #1544).
                    if _failed is not None and not isinstance(_failed, CodegenToolchainError):
                        _remember_auto_codegen_failure(model, _asked_backend, _failed)

        if codegen and dispatch == "ode":
            # Every model compiles from the model bngsim built (#803): the RHS,
            # the analytical Jacobian (GH #162, when complete), the compiled output
            # evaluator (GH #136/#163) and, on a sensitivity run, the sensitivity
            # RHS. A .net or BNGL model used to be re-read from its file by a
            # second parser instead, and the two readings disagreed (#784).
            # cc, or the MIR JIT where it was asked for or no C toolchain can
            # build (issue #1852); jit_backend follows it, for the reuse below.
            jit_backend, artifact = prepare_model_codegen_artifact(model, jit_backend)
            if artifact is None:
                raise _codegen_refusal(last_codegen_error(), last_codegen_decline())
            if jit_backend:
                # JIT path: the C source string; the C++ MirJit backend compiles
                # it in-process. No `cc` subprocess, no .so, no dlopen.
                self._codegen_c_source = str(artifact)
                if hasattr(model, "_codegen_c_source"):
                    model._codegen_c_source = self._codegen_c_source
                self._codegen_built_for(model)
                logger.info(
                    "Codegen JIT (%s) source ready: %d chars",
                    jit_backend,
                    len(self._codegen_c_source),
                )
            else:
                self._codegen_so_path = str(artifact)
                if hasattr(model, "_codegen_so_path"):
                    model._codegen_so_path = self._codegen_so_path
                self._codegen_built_for(model)
                logger.info("Codegen .so ready: %s", self._codegen_so_path)
        elif codegen and dispatch != "ode":
            raise UsageError(
                "codegen=True is only supported for method='ode'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )

        # Reuse model-based codegen output when the model already prepared it.
        # Prefer the JIT source when the JIT backend is active and the model
        # carries one; otherwise inherit the .so path.
        #
        # Issue #209 — but NOT a plain artifact into a sensitivity run. The
        # sensitivity emit flags (bngsim_codegen_sens_rhs since #209,
        # bngsim_codegen_output_sens since GH #198, bngsim_codegen_sens_term_scale since
        # #177) are all keyed on _want_output_sens, so an artifact built by an
        # earlier plain Simulator on this same model carries none of them; and
        # _auto_codegen_for_sensitivity below no-ops the moment anything is
        # attached, so inheriting one shadows the artifact this run needs. That
        # was already live before #209 — a `Simulator(m)` followed by
        # `Simulator(m, sensitivity_params=[...])` handed the second one a .so
        # with no bngsim_codegen_output_sens in it, and d(func)/dθ silently took
        # the finite-difference fallback. Refusing the inherit costs a rebuild
        # that the structural .so cache (issue #174) makes a few stat()s on the
        # second pass. The converse is fine and stays allowed: a sensitivity
        # artifact is a superset, so a plain run may inherit one.
        #
        # Issue #877 — and nothing at all into codegen=False, which asks for the
        # interpreter. The artifact an earlier Simulator (auto-codegen or
        # codegen=True) or Model.clone() left on the model is still compiled
        # code, so inheriting it ran `cc` or MIR under a codegen=False that never
        # compiled anything itself, and let a codegen=False sensitivity run skip
        # the refusal in _auto_codegen_for_sensitivity.
        #
        # Issue #708 — a sensitivity artifact taken from the model may have been
        # built while its derived parameters were attached otherwise, or while
        # the switch gate made something else of its conditions. It comes with
        # what it was built for, and is replaced where a sensitivity run starts.
        codegen_reusable = codegen is not False and (model_codegen_has_sens or not want_sens_run)
        # Issue #1852: a JIT source is taken with no JIT asked for too where the
        # model carries no .so, since an earlier build fell back to MIR for want
        # of a C toolchain; taking neither left the run on the interpreter. Not
        # under BNGSIM_CODEGEN_JIT=cc, which asks for the compiler alone.
        if (
            (
                jit_backend
                or (not getattr(model, "_codegen_so_path", "") and mir_fallback_available())
            )
            and not self._codegen_c_source
            and dispatch == "ode"
            and codegen_reusable
            and hasattr(model, "_codegen_c_source")
            and model._codegen_c_source
        ):
            self._codegen_c_source = model._codegen_c_source
            self._codegen_took_from(model, model_codegen_has_sens)
            logger.debug(
                "Auto-codegen JIT source from model: %d chars", len(self._codegen_c_source)
            )
        elif (
            not self._codegen_so_path
            and not self._codegen_c_source
            and dispatch == "ode"
            and codegen_reusable
            and hasattr(model, "_codegen_so_path")
            and model._codegen_so_path
        ):
            self._codegen_so_path = model._codegen_so_path
            self._codegen_took_from(model, model_codegen_has_sens)
            logger.debug(
                "Auto-codegen from model: %s",
                self._codegen_so_path,
            )

        # CVODES forward sensitivities.
        self._sensitivity_params = sensitivity_params or []
        self._sensitivity_ic = sensitivity_ic or []
        # GH #198 — lazily computed (memoized) expression output-sensitivity
        # support map; None until first needed by a sensitivity run.
        self._expr_sens_support_memo: tuple[tuple, dict[str, str | None]] | None = None
        self._fallback_crossing_memo: tuple[tuple, str | None] | None = None
        # What the pass over the conditions of this Simulator's own model was
        # last made for and found nothing by (issue #708).
        self._conditions_synced_for: tuple | None = None
        self._fallback_scan_cache: dict | None = None
        self._branch_scan_cache: dict | None = None
        if self._sensitivity_params and dispatch != "ode":
            raise UsageError(
                "sensitivity_params is only supported for method='ode'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        if self._sensitivity_ic and dispatch != "ode":
            raise UsageError(
                "sensitivity_ic is only supported for method='ode'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        self._raise_if_compartment_size_params(self._sensitivity_params)
        self._raise_if_folded_at_load_params(self._sensitivity_params)
        self._raise_if_function_backed_params(self._sensitivity_params)
        self._raise_if_unknown_sensitivity_names(
            model, self._sensitivity_params, self._sensitivity_ic
        )
        if self._sensitivity_params or self._sensitivity_ic:
            self._raise_if_logical_word_symbols(model)

        # Forward sensitivity REQUIRES an analytical codegen sensitivity RHS
        # (GH #214 follow-up): the interpreted path finite-differences the whole
        # sensitivity RHS and silently fails at tight tolerances, so
        # _auto_codegen_for_sensitivity now builds codegen unconditionally and
        # RAISES (codegen=False / BNGSIM_NO_CODEGEN / no backend / a
        # non-differentiable rate law) rather than degrading. It is a no-op only
        # when codegen was already provided/inherited. compute_all_sensitivities
        # reuses the same helper (GH #204) so its parallel chunk path matches
        # this single-shot path exactly.
        if (self._sensitivity_params or self._sensitivity_ic) and dispatch == "ode":
            self._auto_codegen_for_sensitivity(jit_backend=jit_backend)
            # A column of an initial value has no ∂f/∂p for CVODES' difference
            # quotient to perturb, so it needs the analytic sensitivity RHS. Where
            # codegen built the model but declined that RHS (a dilution term that
            # reads a rate, issue #1124 item 7), the run failed with "no codegen
            # .so is loaded", which a codegen=True does nothing for.
            self._refuse_sensitivity_ic_without_sens_rhs()

        # Validate and store sensitivity method
        if sensitivity_method not in ("staggered", "simultaneous"):
            raise UsageError(
                f"sensitivity_method must be 'staggered' or 'simultaneous', "
                f"got '{sensitivity_method}'"
            )
        self._sensitivity_method = sensitivity_method

        # JAX AD Jacobian setup.
        if jacobian == "jax" and dispatch == "ode":
            warnings.warn(
                "jacobian='jax' is 2-80x slower than 'auto' due "
                "to Python-C++ callback overhead per Jacobian "
                "evaluation. Use jacobian='auto' for production. "
                "jacobian='jax' is intended for AD research only.",
                stacklevel=3,
            )
            # Built from the model, whatever it was loaded from (#803 step 4); a
            # model the JAX RHS does not implement, or would misdescribe, is
            # refused here with the construct named.
            from bngsim._jax_rhs import (
                jax_available,
                prepare_jax_jacobian,
            )

            if not jax_available():
                from bngsim._error_codes import install
                from bngsim._exceptions import DependencyError

                raise DependencyError(
                    "JAX is required for jacobian='jax'. Install with: pip install jax jaxlib",
                    remedies=[install("jax", command="pip install jax jaxlib")],
                )
            eval_fn, n_sp = prepare_jax_jacobian(model)
            self._jax_jac_evaluator = eval_fn
            logger.info("JAX AD Jacobian ready for %d species", n_sp)
        elif jacobian == "jax" and dispatch != "ode":
            raise UsageError(
                "jacobian='jax' is only supported for method='ode'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )

        logger.debug(
            "Created Simulator(method='%s', dispatch='%s'%s) for %r",
            method,
            dispatch,
            ", codegen=True" if codegen else "",
            model,
        )

    def _get_volume_factors(self, model: Model | None = None) -> list[float]:
        """Return per-species V_c of *model* (default: this Simulator's), as of now.

        Used to stamp every public-facing :class:`Result` so
        :meth:`Result.as_roadrunner` can convert stored concentrations
        back to amounts when an `X` selector is requested. Returns an
        empty list if the model can't expose codegen_data (extremely
        unlikely; .net and SBML loaders both populate it).

        Kept on the model with the compartment sizes it was read at, and read
        again when one has moved: a compartment size is a writable parameter
        (#170), so the first run's sizes go stale at the first write, and a
        batch row's sizes are its own clone's (issues #697, #743). A model with
        no compartment size parameter (every ``.net``) reads it once.
        """
        m = model or self._model
        core = m._core
        memo = m._volume_factors_memo
        if memo is not None:
            names, sizes, vf = memo
            if tuple(core.get_param(n) for n in names) == sizes:
                return vf
        else:
            names = tuple(m.compartment_size_params)
        try:
            # T7: narrow C++ accessor returns V_c for reported species in
            # reported-species order — the same list the old
            # codegen_data()["species"] filter produced, but without
            # building a full per-parameter/species/observable/function
            # Python dict just to read one field. The reported filter
            # (GH #71) lives in the accessor so the V_c list aligns with the
            # projected Result.species columns; `reported` defaults True so
            # .net and ordinary SBML models are unaffected.
            vf = [float(v) for v in core.reported_volume_factors()]
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("volume_factors unavailable: %s", e)
            return []
        m._volume_factors_memo = (names, tuple(core.get_param(n) for n in names), vf)
        return vf

    def _unwritable_compartment_size_params(self) -> set[str]:
        """Names of the compartment sizes this model refuses to *write* (#170).

        A subset of :attr:`Model.compartment_size_params` — and, since #170 stage
        3, the only ones whose sensitivity column is refused too; see
        :meth:`_raise_if_compartment_size_params` for why the two questions have
        the same answer. (The wider set had its own helper here while every
        compartment column was refused; nothing asks that question now.)

        Empty for ``.net`` models, for every model built through
        :class:`ModelBuilder` directly, and for almost every SBML model.
        Degrades to "none" against a core built before the flag existed, which
        loses the refusal rather than breaking the run.
        """
        try:
            flags = self._model._core.param_volume_write_refused
        except AttributeError:  # pragma: no cover - defensive
            return set()
        return {n for n, f in zip(self._model.param_names, flags, strict=True) if f}

    def _function_backed_params(self) -> set[str]:
        """Parameter slots a model **function** owns (issue #227/#266).

        The intersection of :attr:`Model.param_is_internal` with
        :attr:`Model.function_names`: the slot where ``evaluate_functions()``
        parks what the function last evaluated to. Two ways to get one — bngsim
        synthesizes the slot for a ``functions`` block entry that names nothing
        declared (#227), or the SBML file declares a ``<parameter>`` and an
        ``<assignmentRule>`` over it binds the function to *that* row (#266).
        Both behave identically, which is why this is one set.

        The other half of ``param_is_internal`` — ``_V0_<comp>``, issue #170's
        record of a compartment's size at load — is deliberately **not** here;
        see :meth:`_raise_if_function_backed_params`.

        Degrades to "none" against a core built before either flag existed,
        which loses the refusal rather than breaking the run.
        """
        try:
            internal = self._model._internal_param_names()
        except AttributeError:  # pragma: no cover - defensive
            return set()
        return internal & set(self._model.function_names)

    def _raise_if_unknown_sensitivity_names(
        self,
        model: Any,
        params: Sequence[str],
        ics: Sequence[str] = (),
        *,
        takes_ic: bool = True,
    ) -> None:
        """Refuse a sensitivity name the model does not have (issue #1925),
        which the engine found only once the run, or the steady-state solve,
        had started, and reported as a failed run (``run.failed``). It raises
        the error class and code ``set_param`` and ``set_concentration`` raise
        for the name, with its close matches. A species named as a parameter,
        a parameter as a species, and an observable of one species are pointed
        at the keyword that takes them, by the model's own spelling; with
        ``takes_ic=False`` (``steady_state``, which has no ``sensitivity_ic``)
        a species is not pointed anywhere. Called after the refusals of names
        the model has but cannot differentiate, so theirs come first."""
        from bngsim._model import _display_refusal, _kind_of, _sole_species, _what_it_is

        for keyword, names, error, kind, listed in (
            ("sensitivity_params", params, ParameterError, "parameter", "param_names"),
            ("sensitivity_ic", ics, ModelError, "species", "species_names"),
        ):
            if not names:
                continue  # nothing read from the model, whatever it is
            known = set(model._core.param_names if kind == "parameter" else model.species_names)
            code = "param.not_found" if kind == "parameter" else "species.not_found"
            for name in names:
                if name in known:
                    continue
                details: dict[str, Any] = {"name": name, "close_matches": [], "is_a": None}
                head = f"{keyword}: {kind.capitalize()} {name!r} not found in model."
                found = model._not_found(name, kind)["details"]
                if kind == "species" and found["close_matches"] and found["is_a"] is None:
                    # A species the name matches loosely (`A` for `A()`) comes
                    # first, before an observable of that name, as it does
                    # for set_concentration.
                    close = list(found["close_matches"])
                    raise error(
                        f"{head} Close matches: {_foreign_names.quote_list(close)}.",
                        code=code,
                        details={**details, "close_matches": close},
                        remedies=[use_name(c) for c in close],
                    )
                is_a, actual = _kind_of(model, name, besides=kind)
                details["is_a"] = is_a
                pointer: tuple[str, str, str, str] | None = None
                if kind == "parameter" and is_a == "species":
                    what = "a species" if actual == name else f"the species {actual!r}"
                    pointer = ("sensitivity_ic", actual, what, "its initial amount")
                elif kind == "species" and is_a == "parameter":
                    pointer = ("sensitivity_params", actual, "a parameter", "it")
                elif is_a == "observable":
                    sole = _sole_species(model, actual)
                    if sole is not None:
                        what = f"an observable of the one species {sole!r}"
                        pointer = ("sensitivity_ic", sole, what, "its initial amount")
                if pointer is not None:
                    other, target, what, of_it = pointer
                    if not takes_ic and other == "sensitivity_ic":
                        raise error(
                            f"{keyword}: {name!r} is {what}, not a {kind}; "
                            f"Model.{listed} lists the names {keyword} takes.",
                            code=code,
                            details=details,
                        )
                    raise error(
                        f"{keyword}: {name!r} is {what}, not a {kind}: "
                        f"{other}=[{target!r}] computes sensitivities to {of_it}.",
                        code=code,
                        details=details,
                        remedies=[pass_argument(other, [target])],
                    )
                if is_a is not None:
                    article = "an" if is_a[0] in "aeiou" else "a"
                    raise error(
                        f"{keyword}: {name!r} is {article} {is_a}, not a {kind}; "
                        f"Model.{listed} lists the names {keyword} takes.",
                        code=code,
                        details=details,
                    )
                close = list(found["close_matches"])
                details["close_matches"] = close
                if close:
                    raise error(
                        f"{head} Close matches: {_foreign_names.quote_list(close)}.",
                        code=code,
                        details=details,
                        remedies=[use_name(c) for c in close],
                    )
                # An SBML display name this list does not read (issue #1970):
                # one the file gives several elements, or that is an id.
                shown = _display_refusal(model, name) or _what_it_is(
                    model, name, via="model", besides=kind
                )
                raise error(
                    f"{head} {shown or f'Model.{listed} lists all {len(known)}.'}",
                    code=code,
                    details=details,
                )

    def _raise_if_function_backed_params(self, param_names: list[str]) -> None:
        """Refuse a forward-sensitivity column for a **function's backing slot** (#329).

        Issue #227 established that the slot holding a function's evaluated value
        is not a knob: ``evaluate_functions()`` rewrites it from the function's
        own expression before every derivative evaluation, so ``set_param``
        refuses a value-changing write to it — and unlike a derived parameter,
        ``force_override`` does not lift that refusal, because there is no pin
        the next evaluation would respect. Issue #203 dropped these from
        ``compute_all_sensitivities(params=None)`` with a warning saying the
        column "would be identically zero".

        It was still reachable by name, and it answered `0.0` rather than
        raising. That is the shape issue #329 found: the #328 degeneracy census
        sampled 20 parameters per model straight out of ``Model.param_names``,
        drew mostly ``<assignmentRule>`` targets on three assignment-rule-driven
        models (38 of 46 in BIOMD0000000126, 35 of 38 in BIOMD0000000266, 17 of
        36 in MODEL1006230116), and read the resulting all-zero tensor as a
        missing chain rule through ``<assignmentRule>``. The chain rule is there
        — :mod:`test_assignment_rule_param_sensitivity` differentiates one
        against its closed form — and the real derivatives for those models'
        actual knobs are zero, which a finite difference through bngsim's own
        trajectory confirms. What was missing was this refusal.

        A :class:`UsageError` (a ``ValueError``), not
        :class:`SensitivityUnsupportedError`. That type means "bngsim declares
        it cannot differentiate this construct", and the ``amici_parity`` sweep
        buckets it as non-scoring UNSUPPORTED. Nothing
        here is undifferentiable; the *name* is not a coordinate. Same category
        as :meth:`_raise_if_compartment_size_params`, and it raises the same way.

        Narrow on purpose. It does **not** cover the other ``param_is_internal``
        kind, ``_V0_<comp>``: that one does appear in the emitted RHS, its column
        is not structurally zero, and issue #203 shipped a test asserting an
        explicit ask still returns it. And it does not cover a **derived**
        parameter (``param_is_expression``), whose column is exactly the
        "derivative on its own terms" a ``force_override`` pin makes real —
        ``bngsim.jax.differentiable_solve(flat=True)`` differentiates over those.
        This is only the class where no write of any kind can move the
        coordinate, so no derivative of one exists to report.
        """
        if not param_names:
            return
        # The SBML loader's undefined-piecewise parameter (issue #2114) holds
        # NaN and is no coordinate: set_param refuses it, and so does this.
        undefined = sorted(n for n in param_names if self._model._is_undefined_piecewise(n))
        if undefined:
            raise UsageError(
                f"Cannot take a sensitivity to {undefined[0]!r}: it is not a parameter of "
                "the model but the value bngsim reads where an SBML piecewise with no "
                "otherwise has no piece that holds, which SBML leaves undefined."
            )
        bad = sorted(set(param_names) & self._function_backed_params())
        if not bad:
            return
        # The defining expression lives on the FUNCTION, not on the slot: a
        # function-backed parameter carries param_is_expression=False and an
        # empty param expression, which is the whole reason it cannot be pinned.
        try:
            by_name = dict(
                zip(
                    self._model.function_names,
                    self._model._core.function_expressions,
                    strict=False,
                )
            )
        except AttributeError:  # pragma: no cover - defensive
            by_name = {}
        shown = "; ".join(f"{n} = {by_name[n]}" for n in bad[:3] if by_name.get(n))
        defined = f"These are defined as: {shown}. " if shown else ""
        raise UsageError(
            f"Forward sensitivity is not supported for {_abbreviate(bad)}: a "
            f"function of each name owns that parameter slot — bngsim stores the "
            f"function's evaluated value there and recomputes it from the "
            f"function's own expression before every derivative evaluation, "
            f"and an SBML <assignmentRule> over a declared "
            f"<parameter> binds the function to that declared row just the same. "
            f"No write moves such a slot — set_param refuses one, "
            f"and force_override does not lift that refusal — so the column has "
            f"no write to be the derivative of, and CVODES can only report it as "
            f"identically zero. {defined}Differentiate the "
            f"parameters those expressions read instead; "
            f"Model.primary_param_names omits these names for that reason, and "
            f"their effect is already carried through the chain rule by the "
            f"primaries underneath."
        )

    @staticmethod
    def _raise_if_logical_word_symbols(model: Model) -> None:
        """Refuse forward sensitivity on a model with a symbol named like a
        word-form logical operator: ``and``, ``or``, ``nand``, ``nor`` or ``xor``
        (issue #1806). The reason is
        :func:`~bngsim._switch_sensitivity.logical_word_symbols_refusal`."""
        from bngsim._switch_sensitivity import logical_word_symbols_refusal

        reason = logical_word_symbols_refusal(model._core)
        if reason is not None:
            raise SensitivityUnsupportedError(reason)

    def _raise_if_compartment_size_params(self, param_names: list[str]) -> None:
        """Refuse a forward-sensitivity column for an **unwritable** compartment size.

        Issue #164 refused every compartment size, because the volume was folded
        at load into constants no derivative differentiated — per-species volume
        factors, amount-declared initial conditions, the mass-action scalar's
        ``Π V^n / V_storage``, the emitted RHS — so what CVODES saw was the
        leftover ``p[]`` reference in whichever rate laws still carried one. On
        #164's model that reported ``dA/dC1`` as 36.6 where the truth is 0, and
        ``dB/dC2`` as 0 where the truth is 2.30.

        Issue #170 removed the fold. Stage 1 made the storage convention derive
        from the parameter and stage 2 made the emitted C read it, so the RHS is
        a function of ``p[V]``; stage 3 differentiates the two factors that
        function still puts in by hand (the GH #75 amount conversion and the GH
        #160 cross-compartment row divide) and seeds ``∂x(0)/∂V = -x(0)/V`` for
        an amount-declared initial condition.

        **The column is now exactly as trustworthy as the write is**, which is
        what makes this refusal narrow rather than blanket. The emitted text does
        not change when a size is written (that is stage 2's invariant), so with
        the text fixed, moving ``p[V]`` *is* reloading at the new volume — for
        every size where "a write reproduces a rebuild" holds. Where it does not,
        the loader says so at load time and ``set_param`` refuses the write; the
        same set is refused here, and for the same reason, rather than answered
        with a derivative of a model the size no longer describes.

        The gradient for those is available the way #164 always offered it:
        rebuild at ``V ± h`` with ``Model.from_sbml(..., compartment_sizes=...)``
        and difference. That is also the oracle the tests use, since a
        finite difference through ``set_param`` would inherit the same staleness.
        """
        if not param_names:
            return
        bad = sorted(set(param_names) & self._unwritable_compartment_size_params())
        if bad:
            raise UsageError(
                f"Forward sensitivity is not supported for compartment size(s) "
                f"{bad}: this model cannot resolve them to live volumes, so "
                f"set_param refuses to write them (see "
                f"Model.unwritable_compartment_size_params, which names the reason "
                f"per size — an assignment rule that recomputes the size, a "
                f"mass-action scalar shared across two compartments, or an "
                f"<initialAssignment> that folds the size into a quantity no "
                f"parameter holds). A sensitivity column is the derivative of the "
                f"same write, so where the write cannot be honored the column would "
                f"be a confidently wrong derivative rather than a conservative one. "
                f"Every other compartment size in this model is differentiable. "
                f"For these, rebuild at V +/- h: "
                f"Model.from_sbml(path, compartment_sizes={{...}})."
            )

    def _raise_if_folded_at_load_params(self, param_names: list[str]) -> None:
        """Refuse a forward-sensitivity column for a parameter the model was
        built with as a number (issues #313, #695, #696, #711).

        The loader read it once, for a compartment's size, a stoichiometry, a
        conversion factor or an initial value, or BNG2.pl wrote a cBNGL volume
        into the rate constants, and the model holds what that gave. The column
        lacked everything that goes through the number: an exact 0 at every
        species and time where nothing else reads the parameter (dS/dp = 0 for
        0.303 with a compartment sized ``c = 2*p``, dP/df = 0 for 12.64 with a
        stoichiometry of ``2*f``, dLf/dVe = 0 for 0.289 with a volume in the
        rates), and a part of the derivative where a rate law reads it too.
        """
        frozen = getattr(self._model, "_frozen_params", None)
        if not frozen:
            return
        folded = [name for name in dict.fromkeys(param_names) if name in frozen]
        if folded:
            raise SensitivityUnsupportedError(
                "Forward sensitivity is not supported for "
                + "; ".join(f"{name!r}, read once at load for {frozen[name]}" for name in folded)
                + ". The model holds the number each gave, which a write does not move, "
                "so set_param refuses to change the parameter and its column would lack "
                "everything that reaches the model through that number: an exact 0 where "
                "nothing else reads it (Model.frozen_params "
                "lists every such parameter). Difference models loaded from the source at "
                "p +/- h."
            )

    def _raise_if_param_on_a_kink(
        self,
        param_names: Sequence[str],
        core=None,
        *,
        row: int | None = None,
        conditions: bool = False,
    ) -> None:
        """Refuse a forward-sensitivity column for a parameter that sits on a
        kink of a rate law (issue #1332).

        ``abs``, ``min``, ``max``, ``clamp`` and ``if()`` over parameters alone,
        at values that put them exactly on their switch, have no derivative in a
        parameter that moves the switch. The compiled ``∂f/∂p`` took
        ``sign(0) = 0`` and the average at a tie: ``10*abs(q) + s`` at q = 0
        gave dX*/dq = 0 for one-sided slopes of +-47.62, and ``10*min(q, 1) + s``
        at q = 1 gave 23.81 for 47.62 or 0, in a run and at a steady state,
        with no error. Asked at the values the run or row has, since a write
        can put a parameter on its kink after the Simulator is built; ``row``
        names the batch row whose clone *core* is.

        An ``if()`` condition on its switch is asked only with ``conditions``,
        as a steady state asks it (issue #1330). In a time course the column is
        the derivative of the branch taken, which issue #382 returns.
        """
        from bngsim._parameter_kinks import parameters_on_a_kink

        lines = parameters_on_a_kink(
            self._model._core if core is None else core, param_names, conditions=conditions
        )
        if lines:
            # A bend in a derived parameter too long to write out is refused on
            # the values alone, with its sides not compared (issue #1530).
            compared = all("the sides were not compared" not in line for line in lines)
            raise SensitivityUnsupportedError(
                ("" if row is None else f"run_batch row {row}: ")
                + "Forward sensitivity is not supported where a parameter sits on a kink of "
                "a rate law, where the law has no derivative in it: "
                + "; ".join(lines)
                + (
                    ". The law differs on the two sides, in slope or in value, and the column "
                    if compared
                    else ". Where the sides differ, in slope or in value, the column "
                )
                + "would be one side's, or neither. Move the parameter off the "
                "switch, or difference the run at p +/- h on each side."
            )

    def _raise_if_conserved_total_sensitivity_unknown(self, params: Sequence[str]) -> None:
        """Refuse a steady-state column whose conserved totals' own derivative
        is not known (issue #704).

        ``steady_state(sensitivity_params=...)`` solves the reduced system with
        each conserved total ``T_k = Σ L[k,i]·x_i`` held, and differentiates the
        total through ``∂x(0)/∂p``. Three models have a column that does not
        give. (A law across compartments of different size was one while it
        was found as a total of concentrations, ``A + B`` for ``V1·A + V2·B``;
        it is found with the sizes in it since issue #758, and its columns
        are computed where the steady state is an isolated root:
        :meth:`_raise_if_not_an_isolated_root`.)

        - **a compartment size**, in a model with a conservation law. What is
          conserved is an amount, which a size does not move, and what the solve
          holds is a total of concentrations whose coefficients are the sizes
          themselves, which the solve does not differentiate. Over the corpus
          the size's column
          was 0 where the truth was not in 21 of 23 models with a conservation
          law, and with the total differentiated it was right in 13 of them and
          as much as 1e7 for −6e4 in another;
        - **any parameter**, where a law spans compartments of different size
          and an assignment rule that can move sets a compartment's size (one
          that reads a species, the time, or a parameter asked for). The
          right-hand side divides by the size the model loaded at (issue #745),
          so the steady state itself is that of another system. A rule that
          reads constants alone gives that size all along (issue #961);
        - **a parameter that sets the initial amount of a conserved species**,
          on a state a run has advanced. The total is still what the parameter
          made it, and the state no longer says so: its seed is retired with
          the initial condition it described, and the column came back 0 for
          1/3. A time course refuses sensitivities on such a state (GH #210).
        """
        model = self._model
        core = model._core
        laws = core.conservation_laws
        if int(laws["n_laws"]) == 0:
            return
        sizes = sorted(set(params) & set(model.compartment_size_params))
        if sizes:
            raise SensitivityUnsupportedError(
                "steady_state(sensitivity_params=...) is not supported for the compartment "
                f"size{'s' if len(sizes) != 1 else ''} {sizes} of a model with a conservation "
                "law. A conserved total is an amount, which a compartment's size does not "
                "move, and the steady-state solve holds totals of concentrations: the size's "
                "column came back 0 where the steady state moves with it, and is not right "
                "with the totals differentiated either. Difference "
                "steady states solved again at a moved size, or take the column from a time "
                "course run to the steady state."
            )
        # A compartment an assignment rule sizes. The right-hand side divides a
        # species' share of a reaction across compartments by the size the
        # model loaded at, not the one the rule gives (issue #745), so a law
        # across sizes there is a law of that right-hand side, not of the
        # amounts, where the rule can move. Such a model was refused while its
        # law was found without the sizes, and stays so. (`c2 := 1 + A`, the
        # example this was written for, dilutes B since #1052, which leaves no
        # such law: its steady states form a line, and the isolated-root check
        # refuses its columns.)
        ruled = sorted(set(model.compartment_size_params) & set(model.function_names))
        # A rule whose value cannot move, `c2 := 2*p` with p not asked for, gives
        # the size the model loaded at, and the right-hand side reads it right:
        # such a compartment was refused with the rest (issue #961).
        ruled = self._rule_sizes_that_move(model, ruled, params)
        if ruled:
            names = model.species_names
            for members in self._laws_across_sizes(model):
                if members:
                    raise SensitivityUnsupportedError(
                        "steady_state(sensitivity_params=...) is not supported for this "
                        "model: a conservation law of it spans compartments of different "
                        f"size ({', '.join(names[i] for i in members[:4])}"
                        f"{', ...' if len(members) > 4 else ''}) and an assignment rule "
                        f"sets the size of {', '.join(ruled)}. The right-hand side divides "
                        "by the size the model loaded at where the rule gives another, "
                        "so the steady state and its columns would be those "
                        "of another system. Take the columns from a time "
                        "course of a model whose sizes are constants."
                    )
        if not core.ic_state_dirty:
            return
        # The species a law holds: a coefficient that is not rounding beside
        # the law's largest, each over its species' volume (issue #758). Row
        # reduction leaves 1e-17 to 1e-34 on species in other compartments
        # (MODEL1505110000), which are in no law.
        held_by = core.conservation_law_members()
        from bngsim._codegen import compute_ic_param_sens_seed

        in_a_law = {i for members in held_by for i in members}
        pnames, species = model.param_names, model.species_names
        seeded = {pnames[p] for sp, p, coeff in compute_ic_param_sens_seed(core) if sp in in_a_law}
        for name, declared in model._declared_ic_sens.items():
            if name in species and species.index(name) in in_a_law:
                seeded |= set(declared)
        moved = sorted(seeded & set(params))
        if moved:
            raise SensitivityUnsupportedError(
                "steady_state(sensitivity_params=...) is not supported for "
                f"{moved} on a carried-over species state (a previous run() advanced "
                "it; a save_concentrations() of it, and a reset() back to that, keep "
                "it so). "
                f"{'Each sets' if len(moved) != 1 else 'It sets'} the initial amount of a "
                "species in a conservation law, so the steady state moves with it through "
                "the conserved total, and the state no longer says by how much: the column "
                "came back 0 where the total moves (a time course refuses "
                "sensitivities on such a state too). reset() the model to solve "
                "from its initial condition."
            )

    def _raise_if_event_sensitivities(self, param_names: list[str] | None = None) -> None:
        """Refuse output sensitivities only for unsupported event subclasses.

        Originally a blanket refusal on any model with events (GH #205): the
        integrator reinitialises state at an event (``CVodeReInit``) but the
        CVODES forward-sensitivity vectors were never reinitialised, so the
        columns went silently stale at and after the first fire.

        GH #212 lifted the refusal for the **fixed-time subclass** (``g = time −
        T``, the dosing/stimulation pattern), where the event-time sensitivity
        ``∂t*/∂p = 0`` and the core applies the sensitivity jump
        ``s⁺ = J_h·s⁻ + ∂h/∂p`` plus ``CVodeSensReInit`` at each fire. Issue #49
        added the events whose *threshold* is a fitted constant, resolving
        ``∂t*/∂p`` before the run. Issue #144 added the **state-dependent**
        triggers — ``v > 30``, whose crossing time moves with every parameter
        through the trajectory — by differentiating the crossing at each fire.
        What still raises: execution delays, and any trigger that does not
        reduce to a single relational comparison (a conjunction, a negation, an
        equality), whose crossing has no single differentiable surface.

        The classification is delegated to the core
        (:func:`NetworkModel.event_sensitivity_unsupported_reason`), which knows
        each event's persistence/delay and — via what the trigger reads,
        followed through observables, derived parameters and assignment rules
        by ``expression_support()`` (issue #775) — whether its crossing time
        moves, and whether it can be differentiated. "Moves" is judged against
        every address that carries live state, not just species
        concentrations: an observable total or a rateOf accessor moves with the
        trajectory too, so a trigger reading one has a parameter-dependent
        crossing time even though it names no parameter (issue #52).
        ``param_names`` is the set of parameters whose
        sensitivities this call requests (defaults to
        ``self._sensitivity_params``); an IC-only request passes an empty list,
        which still exercises the persistence/delay checks — and, since issue
        #144, still gets a crossing shift on its IC columns.

        Discontinuity triggers (GH #72 forcing pulses) do not jump state and are
        not events, so they are unaffected.
        """
        if self._model._core.n_events <= 0:
            return
        names = list(param_names) if param_names is not None else list(self._sensitivity_params)
        compensated, detail, blocked = self._event_time_compensation(names)
        reason = self._model._core.event_sensitivity_unsupported_reason(names, compensated)
        # An event the solver differentiates at the fire (issue #144) is not
        # blocked, whatever the ahead-of-run detector made of its trigger: the
        # detector only recognizes clock thresholds, so it reports `S < S_max`
        # as unresolvable even when `S_max` is requested. Filtering here rather
        # than teaching the detector keeps the core the single authority on
        # which crossings are differentiable.
        if blocked:
            runtime = set(self._model._core.events_with_runtime_event_time_sens())
            blocked = {ei: msg for ei, msg in blocked.items() if ei not in runtime}
        if reason is None and blocked:
            # The detector's reason, when the core found none. The core used to
            # test only the trigger's bound addresses, so a requested `t_first`
            # behind `t_rule = t_first + …` looked absent and this was what
            # refused it (issue #49). Since issue #775 the core follows the rule
            # itself and refuses first, so this is a fallback, kept for anything
            # the detector reads that the core's support walk does not.
            reason = sorted(blocked.values())[0] + "."
            detail = ""
        elif reason is not None and blocked:
            # Both refused. The core's reason is generic ("could not resolve
            # the trigger to a threshold"); the detector's names the identifier
            # that blocks the threshold, which is what the user has to change in
            # the model. It used to be computed and then dropped (issue #822).
            # The detector's message already carries what `detail` would add.
            reason = (
                reason.rstrip(".") + ". In detail: " + "; ".join(sorted(blocked.values())) + "."
            )
            detail = ""
        if reason:
            raise SensitivityUnsupportedError(
                "Output sensitivities are not supported for this model's events: "
                + reason
                + detail
                + " bngsim refuses rather than return silently-stale derivatives. "
                "Forward sensitivity is supported through fixed-time events, "
                "through events whose trigger thresholds a fitted constant, "
                "and through state-dependent triggers that reduce to a single relational "
                "comparison; the remaining subclasses are not yet supported."
            )

    def _event_time_compensation(self, names: list[str]) -> tuple[list[int], str, dict]:
        """Which events carry a known ``∂t*/∂p``, and why the others do not.

        Compensation is a property of the trigger alone, not of the run window —
        :func:`compute_event_time_sens` decides it before it looks at ``t_star``
        — so this is safe to ask before ``t_span`` is resolved. Detection
        failure degrades to "nothing compensated", i.e. the pre-#49 refusal.
        """
        from bngsim._switch_sensitivity import compute_event_time_sens

        try:
            res = compute_event_time_sens(self._model._core, names, float("-inf"), float("inf"))
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Event-time sensitivity detection failed (%s); refusing as before", e)
            return [], "", {}
        detail = ""
        if res.reasons:
            detail = " Detail: " + "; ".join(sorted(res.reasons.values())) + "."
        return list(res.compensated), detail, dict(res.blocked)

    def _raise_if_uncompensated_crossing_sensitivities(
        self,
        *,
        time_course: bool = True,
        params: Sequence[str] | None = None,
        state_crossings: bool = True,
        core=None,
        analytic: bool | None = None,
    ) -> None:
        """Refuse a forward-sensitivity run left on the difference quotient over a
        rate-law branch crossing whose time moves (issue #414).

        ``core`` is a batch row's model, where the row is what is asked about:
        its parameters put a condition's crossings where they are, and two of
        them on one instant are refused in the row as they are in a run.

        ``analytic`` says whether the code asked about holds the analytic
        right-hand side, where that code is not the artifact this Simulator
        holds. It is false for a batch row that reads a condition otherwise:
        code built at the row's values would not hold it (issue #961). ``None``
        asks the artifact.

        ``time_course`` is false for a steady-state solve, which reads ``∂f/∂p``
        at one state and crosses nothing: the state-crossing refusal at the end
        of this method (issue #938) is for a run that integrates through one.

        ``state_crossings`` is false for a batch's check ahead of its rows. The
        state-crossing refusal goes with what the parameters are (which species
        is a counter, which denominator is known nonzero), so each row is asked
        of its own, and the model's own values, which no row may run at, are
        not.

        The rate-law twin of :meth:`_raise_if_event_sensitivities`. When a rate
        law branches on a condition whose crossing time moves with the trajectory
        — and therefore with the parameters — but which no machinery can locate
        (an equality, a comparison buried in a call argument, a clock threshold
        that does not reduce to a constant), codegen declines the analytic
        sensitivity RHS. ``CVodeSensInit1`` takes ONE callback for every column,
        so that decline puts the whole model on CVODES' internal difference
        quotient, which integrates the variational equation smoothly *through* the
        crossing and drops the saltation jump ``(f⁻−f⁺)·dt*/dθ`` the analytic path
        was declined for. On AMICI's ``nested_events`` every column comes back a
        factor of two low after the crossing (issue #146). bngsim used to return
        that gradient with a warning; it now refuses it, the same way it refuses
        an event whose crossing time it cannot differentiate (GH #205) and a rate
        law it cannot differentiate at all (GH #214).

        The refusal takes two facts together, so neither alone can misfire:

        1. The analytic sensitivity RHS is **absent** — the built artifact carries
           no ``bngsim_codegen_sens_rhs`` (:meth:`_codegen_provides_sens_rhs`, the
           ground truth the C++ resolves at run time). If it is present, issue
           #48/#150 apply every jump this model needs, nothing is dropped, and by
           construction there is no uncompensated crossing to find — so this
           returns immediately and never even scans. That also keeps the run-time
           scan off the overwhelming majority of models, which are on the analytic
           path.
        2. The model has a rate-law branch crossing nothing brackets
           (:func:`~bngsim._switch_sensitivity.model_uncompensated_crossing_reason`,
           the same ``uncompensated_condition_reason`` recognizer codegen declines
           with at :func:`bngsim._codegen._functional_rate_law_partials`), so the
           gate and the build cannot disagree about which crossings are
           compensated.

        Both are needed. Absence alone is not a dropped jump: a *compensated*
        crossing on literal time (a ``t>=sigma`` clock forced to the fallback by
        ``BNGSIM_NO_FUNCTIONAL_SENS_RHS``) still gets its jump from
        :meth:`_apply_switch_time_sens` at run time, and an underivable-but-smooth
        rate law with no crossing (``tgamma(I)*beta*I``) declines the analytic RHS but
        drops no jump — both keep their correct difference quotient. A crossing
        alone is not enough either: if the artifact still carries the analytic RHS,
        the crossing was compensated. Only their conjunction — no analytic RHS AND
        a crossing nothing brackets — is a gradient wrong at the crossing.

        A compensated crossing on the *state* (``I>=thresh``) is another matter,
        and is refused by :meth:`_raise_if_state_crossing_on_fallback` (issue
        #938): its jump is applied at the crossing, but the quotient has read
        across the surface before the run gets there.

        Issue #414's other half — compensating the saltation jump for a moving
        *state* crossing the way issue #150 did for the single-rootable-comparison
        case — is the elaborate-design piece and is left as future work; this gate
        settles the policy question, refusing the flagged-wrong gradient rather
        than returning it.
        """
        # Ground truth first: an artifact that carries the analytic sensitivity
        # RHS applies every jump itself, so there is nothing to refuse and no need
        # to scan. This is also what keeps a spurious re-derivation from ever
        # refusing a model the build actually admitted.
        if self._codegen_provides_sens_rhs() if analytic is None else analytic:
            return
        try:
            self._refuse_crossing_on_the_quotient(time_course, params, state_crossings, core)
        except SensitivityUnsupportedError:
            # Issue #2410: the refusal is of a run on code with no analytic
            # sensitivity right-hand side, and says why that code has none. The
            # build that declined it logged it once; a run that goes ahead notes
            # it on its Result (_stamp), or on its error (_say_why_on_failure).
            _notices.again(self._sens_decline_notices())
            raise

    def _refuse_crossing_on_the_quotient(
        self, time_course: bool, params: Sequence[str] | None, state_crossings: bool, core
    ) -> None:
        """The refusals of :meth:`_raise_if_uncompensated_crossing_sensitivities`
        for a run left on the difference quotient."""
        from bngsim._switch_sensitivity import model_uncompensated_crossing_reason

        kept = self._branch_scan_cache
        if kept is None:
            kept = self._branch_scan_cache = {}
        try:
            reason = model_uncompensated_crossing_reason(
                self._model._core if core is None else core, kept=kept
            )
        except Exception as e:
            # Not let through: a model whose rate laws cannot be read is one
            # whose crossings are not known.
            raise SensitivityUnsupportedError(
                "Forward sensitivity is not supported for this model: it has no analytic "
                "sensitivity right-hand side, and its rate laws could not be read for a "
                f"branch crossing ({type(e).__name__}: {e}). On CVODES' internal difference "
                "quotient a column is wrong across one, and bngsim "
                "refuses rather than run without knowing."
            ) from e
        if reason is None:
            if state_crossings:
                self._raise_if_state_crossing_on_fallback(time_course, params, core)
            return
        raise SensitivityUnsupportedError(
            "Forward sensitivity is not supported for this model: it branches on a "
            "rate-law condition whose crossing time moves with the parameters and which "
            f"no machinery can locate — {reason}. The analytic sensitivity RHS is "
            "declined for it, so CVODES' internal difference quotient would be used "
            "instead, and it integrates the variational equation smoothly through the "
            "crossing, dropping the saltation jump (f⁻−f⁺)·dt*/dθ, so every sensitivity "
            "column would be wrong at and after the crossing. bngsim refuses "
            "rather than return a gradient it has flagged as wrong. Neither "
            "the switch-time jump (which needs a crossing time known a priori) "
            "nor the state-switch saltation jump (which needs a single comparison over state "
            "to root on) applies here; validate against a trajectory finite difference if "
            "you need an approximate gradient."
        )

    def _raise_if_state_crossing_on_fallback(
        self, time_course: bool, params: Sequence[str] | None = None, core=None
    ) -> None:
        """Refuse a time-course sensitivity run left on the difference quotient
        in a model with a crossing the quotient reads across (issues #938, #932).

        Called only where the analytic sensitivity RHS is absent. CVODES'
        difference quotient reads ``f`` at ``y + σ·s``, which beside a surface
        the state crosses is on the other branch, so a column takes part of the
        crossing's jump before the crossing. The run is refused before it
        starts, for the crossings
        :func:`~bngsim._switch_sensitivity.fallback_crossing` lists: nothing at
        the crossing can put the column right, and a run that ends short of the
        crossing has already returned it.
        """
        if not time_course:
            return
        from bngsim._switch_sensitivity import fallback_crossing

        own = core is None
        core = self._model._core if own else core
        columns = tuple(self._sensitivity_params or ()) if params is None else tuple(params)
        ic = tuple(self._sensitivity_ic or ())
        # The answer goes with the rate laws' text, with which columns are
        # requested and with what the parameters are: a species is a counter
        # at a rate of exactly 1, and a denominator is known nonzero by the
        # sign of what is in it. Asked again where any of those has changed,
        # with each law's syntax tree kept: one entry a rate law.
        declared = self._model._declared_ic_sens
        key = (
            columns,
            ic,
            tuple(float(core.get_param(name)) for name in core.param_names),
            # And with which derived parameters follow their expressions. Two
            # writes of one vector can pin one and then attach it again with no
            # value moved (issue #708).
            tuple(bool(x) for x in core.param_is_expression),
            tuple(sorted((name, tuple(sorted(row.items()))) for name, row in declared.items())),
        )
        cached = self._fallback_crossing_memo
        if cached is not None and cached[0] == key:
            crossing = cached[1]
        else:
            kept = self._fallback_scan_cache
            if kept is None:
                kept = self._fallback_scan_cache = {}
            species = list(core.species_names)
            try:
                crossing = fallback_crossing(
                    core,
                    columns,
                    [species.index(n) for n in ic if n in species],
                    parsed=kept,
                    declared=declared,
                )
            except Exception as e:
                # Not let through: a rate law that cannot be read is one whose
                # crossings are not known.
                raise SensitivityUnsupportedError(
                    "Forward sensitivity is not supported for this model: it has no analytic "
                    "sensitivity right-hand side, and its rate laws could not be read for a "
                    f"crossing on the state ({type(e).__name__}: {e}). On CVODES' internal "
                    "difference quotient a column is wrong across one, "
                    "and bngsim refuses rather than run without knowing."
                ) from e
            if own:
                self._fallback_crossing_memo = (key, crossing)
        if crossing is None:
            return
        why = self.sens_rhs_decline_reason
        raise SensitivityUnsupportedError(
            "Forward sensitivity is not supported for this model: it has no analytic "
            "sensitivity right-hand side"
            + (f" ({why})" if why else "")
            + f", and a rate law of it holds {crossing!r}: a condition, a step, a jump "
            "written as a quotient or a call that is not read, which the state or a "
            "requested parameter moves the run across, or may. Without the analytic right-hand "
            "side, CVODES' internal difference quotient is used for every column. It reads "
            "the rate law at the state and the parameter moved along each column, which "
            "beside a jump is on its other side: a column takes part of the jump before the "
            "crossing, by more the looser the tolerance, or the step size collapses and the "
            "run does not finish. bngsim refuses rather than return it, "
            "whether or not this run reaches the crossing: that is not known before it. A "
            "law that only bends at a condition runs where that is proved from its text: one "
            "branch 0 and the other a multiple of what the condition compares, "
            "if(v > 0, v, 0), or the two sides of the comparison, if(a < b, a, b), with "
            "every division in the law by what is known to be nonzero. Remove what the "
            "analytic path declines, so that the crossing is taken on the analytic "
            "right-hand side; or write the bend that way, or with max or min; or difference "
            "plain runs."
        )

    def _apply_event_time_sens(
        self,
        opts,
        core,
        t_start,
        t_end,
        param_names=None,
        *,
        carried: bool = False,
        engine_refuses: bool = False,
        model: Model | None = None,
        ic_names: Sequence[str] | None = None,
    ) -> None:
        """Inject each event's ``∂t*/∂p`` (issue #49).

        An event whose trigger thresholds a fitted constant — ``time >= T0``
        with ``T0`` requested — fires at a time that moves with the parameter,
        so its forward-sensitivity jump carries two terms the GH #212 state jump
        does not: ``s⁺ = ∂h/∂x·(s⁻ + f⁻·∂t*/∂p) + ∂h/∂p − f⁺·∂t*/∂p``. This is
        the plumbing that hands the detector's result to the solver; a no-op
        unless some trigger threshold actually moves with a requested parameter,
        which leaves every fixed-time event model byte-identical.

        Unlike the issue #48 switch path this needs no ``CVodeSetStopTime`` and
        no parameter pinning: an event trigger is not part of ``f``, so ``f`` is
        smooth right up to the root (CVODE's root finder already stops exactly
        at ``t*``) and ``∂f/∂T0`` is genuinely zero without help.
        """
        names = list(param_names) if param_names is not None else list(self._sensitivity_params)
        ic_names = list(self._sensitivity_ic or ()) if ic_names is None else list(ic_names)
        if not (names or ic_names) or core.n_events <= 0:
            return
        from bngsim._switch_sensitivity import compute_event_time_sens

        try:
            res = compute_event_time_sens(
                core, names, float(t_start), float(t_end), carried=carried
            )
        except Exception as e:  # pragma: no cover - defensive
            # The guard above already refused anything whose ∂t*/∂p is needed
            # but unavailable, so reaching here means detection worked once and
            # failed now. Warn rather than silently zero the event-time column.
            _notices.log(
                logger,
                "sens.detection_failed",
                "Event-time sensitivity detection failed (%s); any event-time "
                "parameter's gradient will be zero.",
                e,
            )
            return
        # Where the engine is about to refuse the run for its carried state,
        # that refusal stands: its remedy, carry_sensitivities=True, is the one
        # under which a run continued onto the crossing has its columns.
        refused = (
            {}
            if engine_refuses
            else self._columns_on_a_start_crossing(
                self._model if model is None else model, res.at_start, names, ic_names
            )
        )
        if refused:
            from ._switch_table import ModelText

            ids = [ev.id for ev in ModelText.of(core).events]
            params = sorted({p for ps, _ics in refused.values() for p in ps})
            ics = sorted({s for _ps, ss in refused.values() for s in ss})
            columns = params + [f"the initial value of {s}" for s in ics]
            events = ", ".join(
                repr((ids[ei] if ei < len(ids) else "") or f"event {ei}") for ei in sorted(refused)
            )
            details: dict[str, Any] = {"parameters": params, "t": float(t_start)}
            if ics:
                details["initial_values"] = ics
            raise SensitivityRefusedForParametersError(
                f"Forward sensitivity is refused for {', '.join(columns)}: the trigger of event "
                f"{events} crosses its threshold at the run's start, t={float(t_start)!r}, and "
                f"{'these columns move' if len(columns) > 1 else 'this column moves'} "
                "that crossing. Moved later, the event fires later; moved earlier, the "
                "trigger starts past its threshold, where the event fires at the start or "
                "not at all. The time it fires has no derivative there. Start the run "
                "before or after the crossing, or drop these columns.",
                code="sens.refused_for_parameters",
                details=details,
            )
        if not names:
            return
        if res.records:
            logger.info(
                "Event-time forward sensitivity: %d event(s) with a moving crossing",
                len(res.records),
            )
            opts.set_event_time_sens(res.records)

    def _continues_a_run_that_ended_at(self, t_start: float, carry_sensitivities: bool) -> bool:
        """Whether this run carries the columns of one that ended at
        *t_start*: then a crossing on the start is inside the two runs
        together. A carried run started elsewhere (equilibrate to 400, then
        measure from 0) has the crossing on its own start, as a first run
        has."""
        reached = self._model._last_run_reached
        end = self._model._last_run_end
        # The state that run left, where it left it: set_time moves the first
        # record's time and not the second's, and a run of another Simulator,
        # or a scan's restore, replaces the first's state.
        return (
            bool(carry_sensitivities)
            and reached is not None
            and end is not None
            and reached[1] is end[1]
            and float(reached[0]) == float(t_start)
        )

    def _columns_on_a_start_crossing(
        self, model: Model, at_start: dict, names: list[str], ic_names: list[str]
    ) -> dict[int, tuple[list[str], list[str]]]:
        """Per event whose trigger's rising edge is the run's start
        (``EventTimeSensResult.at_start``), the requested columns that move
        it: the parameters its threshold moves with, the parameters that set
        the starting value of a counter clock it is read on, and that clock's
        own initial-value column. Empty where none does.

        A crossing on a counter is at ``t_start + threshold - start``, so a
        parameter moves it by its threshold's partial less the one the run
        seeds the counter's start with (``Model._ic_sensitivity_triples``, the
        seed in force: a counter set with ``set_concentration`` no longer
        follows the parameter it was written with, and a declared row does).
        One that moves both alike, ``T = tau`` under ``at (T > tau)``, moves
        nothing."""
        if not at_start:
            return {}
        seeded: dict[int, dict[str, float]] = {}
        if names and any(entry[1] for entry in at_start.values()):
            pnames = list(model.param_names)
            for sp, p, coeff in model._ic_sensitivity_triples()[0]:
                if coeff != 0.0 and 0 <= p < len(pnames) and pnames[p] in names:
                    row = seeded.setdefault(sp, {})
                    row[pnames[p]] = row.get(pnames[p], 0.0) + float(coeff)
        species = list(model.species_names)
        out: dict[int, tuple[list[str], list[str]]] = {}
        for ei, (movers, clocks, closes) in at_start.items():
            ics = [species[c] for c in clocks if species[c] in ic_names]
            if len(clocks) == 1 and not closes:
                start = seeded.get(clocks[0], {})
                net = {n: movers.get(n, 0.0) - start.get(n, 0.0) for n in {*movers, *start}}
                params = {n for n, d in net.items() if d != 0.0}
            else:
                params = set(movers)
                for c in clocks:
                    params |= set(seeded.get(c, {}))
            if params or ics:
                out[ei] = (sorted(params), ics)
        return out

    def _apply_ic_param_sens_seed(
        self, opts, model: Model, param_names: Sequence[str] | None = None
    ) -> dict[str, dict[str, float]]:
        """Inject ∂x_i(0)/∂p initial-condition sensitivity seeds (issue #43).

        When a species initial condition is a parameter reference — directly
        (``R() R0``) or through a derived ConstantExpression (``R() Rtot`` with
        ``Rtot = R0``) — the forward-sensitivity seed yS_i(0) must carry the IC
        Jacobian column ∂(IC)/∂p. The C++ seeding cannot differentiate a derived
        IC, so the coefficients are computed from the model's parameter graph via
        the sympy chain rule and passed through ``SolverOptions``. A no-op for the
        common model with no parameter-referenced species ICs, and for IC-only
        sensitivity (no ``sensitivity_params``), where param columns don't exist.

        This is the plumbing only. The derivation — including the issue #113
        retirement of a species moved off its declared initial condition and the
        issue #111 :meth:`Model.declare_ic_sensitivity` overlay — lives in
        :meth:`Model._ic_sensitivity_triples`, which is also what
        :meth:`Model.effective_ic_sensitivity` reports from, so the matrix a
        caller reads cannot drift from the one the solver was seeded with.

        ``param_names`` is the sensitivity-parameter column order this run will
        use — the chunked path differentiates a subset per chunk, so it cannot be
        assumed to be ``self._sensitivity_params``. It selects which rows are
        *reported*; the C++ seeding applies the same filter itself.

        Returns that effective matrix for :attr:`Result.ic_sensitivity_seed` to
        carry alongside the run (issue #155).
        """
        names = list(param_names) if param_names is not None else list(self._sensitivity_params)
        if not names:
            return {}
        triples, injected = model._ic_sensitivity_triples()
        if injected:
            # A zero coefficient seeds nothing, so it is dropped from the list the
            # core receives; the *report* keeps it, because "seeded, zero here" and
            # "no seeding path" are different answers to a consumer (issue #155).
            opts.set_ic_param_sens([t for t in triples if t[2] != 0.0] or [(-1, 0, 0.0)])
        return model._effective_ic_sensitivity_of((triples, injected), names)

    def _apply_crossing_stops(
        self, opts, t_start, t_end, model=None, sensitivities: bool | None = None
    ) -> tuple[str, ...]:
        """Stop the integration step on every fixed time discontinuity (#305).

        A GH #72 discontinuity root is registered so the integrator cannot step
        over a narrow forcing pulse — but CVODE tests for a root only on a step
        it **accepts**. Where the branch jump is large enough that the error
        test rejects every step spanning the crossing, the accepted steps land
        short, ``t`` creeps to the last double below ``t*``, and from there
        every step that would cross is under one ulp: ``t + h == t``, the run
        dies with the issue #54 stall error, and the root has never fired once.
        ``CVodeSetStopTime`` at ``t*`` is what makes it reachable — the same
        mechanism issue #48 uses for a crossing a *fitted* parameter moves,
        applied here for the far more common crossing that nothing moves.

        Resolution happens per run and against live parameter values, which is
        load-bearing rather than incidental: an experimental-condition
        parameter puts the crossing at ``t = 24`` in the measured phase and at
        ``t = 0`` in the pre-equilibration phase that precedes it, and stopping
        the second one at 24 — where it has no crossing — measurably perturbs
        its steady-state march.

        A no-op for every model with no time discontinuity, which is almost all
        of them; their stepping is untouched.

        Where the conditions come from is :meth:`Model.time_discontinuity_conditions`.
        An SBML model hands over the set its loader registered as roots. A
        ``.net``/BNGL model has no registered set — it is built entirely in C++,
        with no build-time seam for a loader to add a root at — so its
        conditions are recovered from the built model's function bodies, and
        this stop is the whole of what keeps the step off them (issue #440).
        A condition may threshold a counter species rather than literal
        simulation time, which is what BNGL models mostly write; such a stop
        carries the counter's index and the value it reaches there, so the core
        can land it exactly on the threshold before restarting (issue #443).

        ``model`` is the model this run integrates — the batch and chunked
        sensitivity paths run on a *clone* carrying that row's parameter point,
        and resolving against the parent's values would put the stop at the
        wrong time for exactly the rows a scan exists to explore.

        ``sensitivities`` says whether the run carries sensitivity columns,
        for a caller whose columns are not the Simulator's own (the chunked
        path). Such a run reads every condition itself, so of the conditions
        that only evaluating them places (issue #904) it is handed the stops
        of those on literal time that read none of the Simulator's sensitivity
        parameters: fixed times of the run, with no jump to make. And, of those
        an event trigger reads, stops a little past each change, which end a
        step there so that the event is found as a root. Every chunk
        is asked about the whole set, so every chunk stops at the same times.

        Returns the conditions it read, for :meth:`_apply_state_switch_roots`
        to leave out as covered: asked again, the model would probe its RHS for
        clocks again to key its cache (issue #726).
        """
        model = model if model is not None else self._model
        if sensitivities is None:
            sensitivities = bool(self._sensitivity_params or self._sensitivity_ic)
        from bngsim._switch_sensitivity import say_what_was_read

        say_what_was_read(False)  # what a run that never took its stops left
        conditions = model.time_discontinuity_conditions()
        # A table function read on the clock breaks at its breakpoints whether
        # or not any condition names it (issue #709).
        table_breaks = model.table_function_breaks()
        # A smooth bump of the clock in a rate law (a Gaussian, a sech²) is 0 in
        # doubles away from itself, and a step spanned it whole (issue #1286).
        from bngsim._smooth_pulses import smooth_pulse_stops

        try:
            pulses = smooth_pulse_stops(model._core, float(t_start), float(t_end))
        except Exception as e:  # pragma: no cover - defensive
            _notices.log(
                logger,
                "stops.detection_failed",
                "Smooth-pulse stop resolution failed (%s).",
                e,
            )
            pulses = []
        if not conditions and not table_breaks and not pulses:
            return conditions
        from bngsim._switch_sensitivity import (
            _PLAIN_INSTANT_FLOOR,
            StopsMoveWithAnEvent,
            TriggerEqualityNeverHolds,
            crossings_with_periodic,
            merge_crossing_stops,
            table_function_stops,
        )

        over_budget: list = []
        try:
            crossings, periodic, periodic_at = crossings_with_periodic(
                model._core,
                float(t_start),
                float(t_end),
                conditions,
                touches=getattr(model, "_event_disc_conditions", frozenset()),
                over_budget=over_budget,
                sensitivity_params=tuple(self._sensitivity_params) if sensitivities else None,
                # Issue #891: onto the evaluator's change only where the run's
                # tolerance can use it. At rtol 1e-3 and looser the step that
                # reaches a stop on the new branch's first double reads the new
                # rate at its end and passes, and a `mod` schedule came out 82%
                # high where main, its stops a double early, was 4% (at 1e-4 and
                # tighter the moved stops were the more accurate in every case).
                on_the_flip=not sensitivities and float(opts.rtol) <= _FLIP_LOOSEST_RTOL,
                # Issue #1226: looser, a double before the change. The step
                # that ends on a stop reads the rate at its end, and where the
                # tolerance lets it span a stretch, on the change it was taken
                # at the next stretch's rate: `if(mod(time(), 24) < 1, 1, 0)`
                # over 1,000 days was 14,627 for 1,000 at rtol 1e-2. A double
                # earlier it is exact to rounding at every tolerance; tighter
                # than this, where the step fails on the jump and the run walks
                # the stretch before it, that walk finds a pulse inside the
                # stretch that a step from the double before would not.
                before_the_flip=not sensitivities and float(opts.rtol) > _FLIP_LOOSEST_RTOL,
                # Issue #1018: a law on a line far from zero that the scan
                # refuses or leaves alone is read tread by tread.
                by_tread=not sensitivities,
            )
            knots = (
                table_function_stops(model._core, float(t_start), float(t_end), table_breaks)
                if table_breaks
                else []
            )
            # A crossing of a sinusoid or a polynomial in time is a stop too
            # (issue #714): a window narrower than a step lay wholly inside one,
            # unseen. The stop lands a little past the crossing; to the event
            # sensitivity jump the crossing is one more fixed one on its instant.
            past = [stop for stop in periodic if stop.past_a_change]
            periodic = [stop for stop in periodic if not stop.past_a_change]
            floor = 1.0 if sensitivities else _PLAIN_INSTANT_FLOOR
            stops = merge_crossing_stops(
                sorted([*crossings, *periodic, *knots], key=lambda stop: stop.time), floor=floor
            )
            # The stops on smooth bumps join after the instants something
            # switches at are counted (issue #1286). The probes below are handed
            # over where an instant has more than one crossing, and a bump's stop
            # crosses nothing: counted with them, one bump elsewhere in the run
            # dropped the probes, and an event on the instant of two fixed
            # switches, the one the event does not commute with lost, returned a
            # sensitivity in place of the #767 refusal. A bump on the instant of
            # a stop is that stop, which keeps the double its resolver chose.
            # So do the stops past an event trigger's changes, on which nothing
            # crosses either.
            switch_instants = len(stops)
            if past:
                stops = merge_crossing_stops(
                    sorted([*stops, *past], key=lambda stop: stop.time), floor=floor
                )
            if pulses:
                from bngsim._smooth_pulses import apart_from

                stops = merge_crossing_stops(
                    sorted([*stops, *apart_from(pulses, stops, floor)], key=lambda s: s.time),
                    floor=floor,
                )
            if periodic_at:
                crossings = sorted([*crossings, *periodic_at], key=lambda stop: stop.time)
        except (TriggerEqualityNeverHolds, StopsMoveWithAnEvent) as e:
            raise SimulationError(str(e)) from None
        except SensitivityUnsupportedError:
            raise
        except Exception as e:  # pragma: no cover - defensive
            # Resolution is best-effort: failing it leaves the pre-#305 stepping,
            # which is correct wherever it completes at all. Warn rather than
            # break a run whose crossing may be perfectly reachable.
            _notices.log(
                logger,
                "stops.detection_failed",
                "Discontinuity crossing-stop resolution failed (%s); the "
                "integrator will approach each crossing unclamped.",
                e,
            )
            return conditions
        if stops:
            logger.debug(
                "Discontinuity crossing stops at t=%s",
                ", ".join(f"{stop.time:.6g}" for stop in stops),
            )
            opts.set_crossing_stops(
                [(stop.time, stop.clock_species_idx, stop.threshold) for stop in stops],
                [stop.restart for stop in stops],
            )
            # Where some instant has more than one crossing, the loop stops
            # there once and the event sensitivity jump asks each for its own
            # jump (issue #767). Identical entries are one switch to it.
            probes = dict.fromkeys(
                (stop.time, stop.clock_species_idx, stop.threshold) for stop in crossings
            )
            opts.set_crossing_probes(
                list(probes) if len(probes) > switch_instants or periodic_at else []
            )
        over_budget = self._switches_the_run(model, over_budget)
        if over_budget:
            # Whether the one condition past the budget is all that switches in
            # this run: no other condition, no table, no rate law gated on the
            # state, no event.
            alone = (
                len(conditions) == 1
                and len(over_budget) == 1
                and not table_breaks
                and not model._state_switch_roots_at_run_values(conditions)
                and model._core.n_events == 0
            )
            self._bound_step_past_stop_budget(opts, over_budget, t_start, t_end, alone)
        say_what_was_read(True)
        return conditions

    @staticmethod
    def _switches_the_run(model, over_budget: list) -> list:
        """Those of the conditions past the budget that the run switches on: one
        an SBML loader registered, one an event's trigger reads, or one that
        stands in a rate law or a function a rate law reaches. A condition in a
        function that only reports (an output of ``mod(time(), 0.0001)``) is
        none of these, and no reason to refuse the run."""
        if not over_budget:
            return over_budget
        from bngsim._switch_sensitivity import conditions_a_rate_law_reads

        registered = {
            *(getattr(model, "_time_disc_conditions", None) or ()),
            *(getattr(model, "_event_disc_conditions", None) or ()),
        }
        asked = [item.condition for item in over_budget if item.condition not in registered]
        try:
            read = conditions_a_rate_law_reads(model._core, asked)
        except Exception as exc:  # pragma: no cover - defensive: then all of them count
            logger.debug("which conditions a rate law reads: not read (%s)", exc)
            read = frozenset(asked)
        return [
            item for item in over_budget if item.condition in registered or item.condition in read
        ]

    @staticmethod
    def _flickers(item, t_start, t_end, stop: str) -> str:
        """The rest of the refusal of a condition a step call of which flickers
        (:class:`bngsim._clock_scan.Flickers`), from "switches on" on."""
        call, begins, ends, unread = item.flicker
        if unread == "coarse":
            # A sawtooth with nothing left of its argument to be one.
            return (
                f"switches on {item.condition!r}, and where it does cannot be placed: the "
                f"whole number {call!r} takes off its argument is beyond 2^48 (2.8e14) in "
                "this run, where the doubles of that argument are a sixteenth of one wrap "
                "apart or more. What the call returns is then the rounding of its "
                "argument, a few steps up to each wrap, and a stop on each wrap would not "
                f"be a stop on each step. Left without {stop} the run would "
                "step over them. A sawtooth needs an argument that is small against 2^48 "
                "of its wraps: an offset inside it (`mod(1e12 + time(), P)`), or a clock "
                "that far along, leaves it nothing to resolve."
            )
        lo, hi = sorted((float(t_start), float(t_end)))
        begins, ends = min(max(begins, lo), hi), min(max(ends, lo), hi)
        which = "longest" if unread else "first"
        more = (
            f" (the {which} of {item.changes} such stretches in the run)"
            if item.changes > 1
            else ""
        )
        # Either it changes side of the level time and again there, or it is
        # a staircase of its own last places for longer than the call can be
        # read over to find every step it takes across the level.
        how = (
            "which is more of the run than the call can be read over for every change "
            "it makes there"
            if unread
            else "and reads on either side of that level by turns there"
        )
        advice = (
            "it is not a small difference of large terms, and does not creep up on the "
            "level as a saturating `exp` or `tanh` does"
            if unread
            else "it is not a small difference of large terms (a polynomial in its factored "
            "form, for one)"
        )
        return (
            f"switches on {item.condition!r}, and where it does cannot be placed: the "
            f"argument of {call!r} is within its own rounding of a level it crosses "
            f"between t={begins!r} and t={ends!r}{more}, {how}. Left without {stop} the "
            "run would step over a window that opens or closes in that stretch. "
            f"Write the argument so that {advice}."
        )

    @staticmethod
    def _bound_step_past_stop_budget(opts, over_budget, t_start, t_end, alone=False) -> None:
        """Keep the step off a condition that changes more often than a run has
        stops for (issue #890).

        Such a condition gets none of its stops, and before this the run went
        on with a warning in the log and stepped over its windows: X = 0.1
        where the answer is 6000.

        A step no longer than half the shortest stretch between two switches
        of the rate law cannot span one, since an end of some step then falls
        inside every stretch. That is a property of every switch in the run
        taken together: a rate law that goes off on this condition and comes
        back on at another condition's stop is the same at both ends of a step
        across the two (a schedule of 0.2-wide pulses bounded at 0.1, beside a
        second schedule that was stopped at, gained 0.05 at each instant they
        met within 0.05: 81 for 78).

        * *alone*, a repeating schedule is all that switches in the run, its
          shortest stretch is known, and the step is bounded at half of it.
          (``max_steps`` is a batch the core retries while the run advances,
          so the bound needs no more of it.)
        * Otherwise a ``max_step`` the caller passed stands for the stops. It
          is tightened to half the shortest stretch that is known: between two
          changes of the condition past the budget, and between any two
          changes where its own were listed. A bound the caller chose wider
          than a window would step over it as surely as no bound. Where no
          stretch is known, a bound wider than half the mean stretch between
          the changes that were counted is wider than half the shortest, and
          is refused.
        * With neither, the run is refused.

        A condition a step call of which flickers
        (:class:`bngsim._clock_scan.Flickers`) is refused whatever bound is
        passed: what else the rate law switches on is not known there.

        A bound bngsim sets is refused past :data:`_STEP_BOUND_CEILING` steps:
        4e9 windows asked for nine minutes of one core and counting, with
        nothing said.
        """
        span = abs(float(t_end) - float(t_start))

        def refuse(item, why: str):
            if item.unresolved:
                return SimulationError(
                    f"The rate law switches on {item.condition!r}, and bngsim could not "
                    f"count its changes between t={t_start!r} and t={t_end!r}: evaluated "
                    "on grids of up to two million cells, each finer grid found more of "
                    "them. Left without a stop on each, the integrator would step over "
                    f"its windows. {why}"
                )
            return SimulationError(
                f"The rate law switches on {item.condition!r}, which changes about "
                f"{item.changes} times between t={t_start!r} and t={t_end!r}. With the "
                "run's other switches that is more than the 1,000,000 stops bngsim "
                "places in one run, and left without them the integrator would step "
                f"over its windows. {why}"
            )

        for item in over_budget:
            if item.legs is not None:
                # Read tread by tread (issue #1018), whatever step bound is
                # passed: the law has a stop on each change or the run is
                # refused. A bound in their place left `100*mod(1e12 + time(),
                # 12u)` 0.4% off at the default tolerances, and 4.5% from
                # X(0) = 1e4, where in legs that fit it is exact to rounding.
                from bngsim._switch_sensitivity import _three_places_down

                raise SimulationError(
                    f"The rate law switches on {item.condition!r}, which, read once on each "
                    "stretch of time its argument holds one double, changes "
                    f"{item.changes} times between t={t_start!r} and t={t_end!r}. A run places "
                    "at most 1,000,000 stops with its other switches, and without a stop on "
                    "each change a step bound in their place need not keep the answer within "
                    f"the tolerance. Run it in legs of {_three_places_down(item.legs)} or "
                    "shorter (run_until): each then has a stop on every change."
                )
            if item.flicker is not None:
                # Whatever step bound is passed. One no wider than half the
                # shortest stretch between two switches would stand for the
                # stop, and what the rate law's other switches are is not
                # known where a call of it flickers: `max_step=1` was taken
                # for `sign(p) > 0 && time() < 5.3`, p the cube of time() - 5
                # written out, and the run returned 0 for 0.3.
                raise SimulationError(
                    "The rate law " + Simulator._flickers(item, t_start, t_end, "a stop")
                )
            gaps = [g for g in (item.min_gap, item.union_gap) if g is not None and g > 0.0]
            need = 0.5 * float(min(gaps)) if gaps else None
            passed = opts.max_step_size > 0.0
            if need is not None and (alone or passed):
                if not (passed and opts.max_step_size <= need):
                    if span / need > _STEP_BOUND_CEILING:
                        raise refuse(
                            item,
                            f"A step bound of {need:g}, half the shortest stretch between "
                            f"two switches, would stand for the stops, at {span / need:.3g} "
                            "steps or more. Run it in shorter legs (run_until), or pass "
                            "max_step that small yourself if that is the run you want.",
                        )
                    opts.max_step_size = need
                logger.info(
                    "%r changes about %d times between t=%r and t=%r, more than the "
                    "stops placed in one run; the step is bounded at %g instead.",
                    item.condition,
                    item.changes,
                    t_start,
                    t_end,
                    opts.max_step_size,
                )
            elif passed:
                mean = span / max(int(item.changes), 1)
                if opts.max_step_size > 0.5 * mean:
                    raise refuse(
                        item,
                        f"max_step={opts.max_step_size:g} is more than half the mean "
                        f"stretch between those changes ({mean:g}), so a step under it "
                        "can still span a window. Pass max_step no larger than half the "
                        "shortest stretch between two switches of the rate law, or run "
                        "in shorter legs (run_until).",
                    )
                logger.info(
                    "%r changes about %d times between t=%r and t=%r, more than the "
                    "stops placed in one run; the step bound in force (%g) is what "
                    "keeps the integrator off its windows.",
                    item.condition,
                    item.changes,
                    t_start,
                    t_end,
                    opts.max_step_size,
                )
            else:
                raise refuse(
                    item,
                    "Run it in shorter legs (run_until), or pass max_step no larger than "
                    "half the shortest stretch between two switches of the rate law, "
                    "which then stands for the stops.",
                )

    @staticmethod
    def _apply_ssa_breakpoints(sims, model, t_start, t_end) -> None:
        """Hand the SSA/PSA continuous loop each fixed time discontinuity (#719).

        A model whose rates read time runs on a loop that integrates each
        dynamic propensity over a step. The step is adaptive, but a jump inside
        it is only resolved by shrinking around it, and a pulse narrower than a
        step is not seen at all: the quadrature nodes can fall either side of
        it. The same crossings :meth:`_apply_crossing_stops` stops CVODE on are
        places the loop must not step across, so it ends a step on each.

        A crossing on a counter species is placed too. Where the counter is
        integrated (an SBML rate rule) it is exactly where the rate jumps; where
        it fires stochastically (a BNGL ``0 -> Time()``) the jump comes with a
        firing, which the loop handles already, and the extra step end is
        harmless.

        Always sets the list, so a reused simulator cannot keep a previous
        window's times. A model whose rates and triggers read no clock pays
        nothing (and no sympy import).
        """
        times: list[float] = []
        pc_names: list[str] = []
        pc_triggers: list[int] = []
        trigger_stops: list[float] = []
        placed_triggers: list[int] = []
        reads_clock = getattr(model, "_ssa_reads_clock", None)
        if reads_clock is None:
            reads_clock = bool(getattr(model._core, "ssa_reads_clock", True))
            with contextlib.suppress(AttributeError):
                model._ssa_reads_clock = reads_clock
        if reads_clock:
            conditions = model.time_discontinuity_conditions()
            if conditions:
                from bngsim._switch_sensitivity import (
                    StopsMoveWithAnEvent,
                    TriggerEqualityNeverHolds,
                    crossings_with_periodic,
                    merge_crossing_stops,
                )

                over_budget: list = []
                resolved = False
                try:
                    crossings, periodic, _ = crossings_with_periodic(
                        model._core,
                        float(t_start),
                        float(t_end),
                        conditions,
                        touches=getattr(model, "_event_disc_conditions", frozenset()),
                        over_budget=over_budget,
                        ssa=True,
                    )
                    times = [float(stop.time) for stop in merge_crossing_stops(crossings)]
                    # Unfolded, for the triggers the engine reads ahead: two
                    # changes a few doubles apart are one breakpoint, the later,
                    # and a trigger true only between them reads false there.
                    trigger_stops = sorted({float(stop.time) for stop in crossings})
                    # ...and the crossings of a sinusoid or a polynomial in time,
                    # whose window a step can otherwise lie across unseen.
                    if periodic:
                        times = sorted(set(times) | {float(stop.time) for stop in periodic})
                    resolved = True
                except (TriggerEqualityNeverHolds, StopsMoveWithAnEvent) as e:
                    raise SimulationError(str(e)) from None
                except Exception as e:  # pragma: no cover - defensive
                    _notices.log(
                        logger,
                        "stops.detection_failed",
                        "Discontinuity crossing resolution failed (%s); the SSA "
                        "continuous loop will step without breakpoints.",
                        e,
                    )
                over_budget = Simulator._switches_the_run(model, over_budget)
                if over_budget:
                    # The loop has no step bound to fall back on: a window
                    # between two of its looks is not seen (issue #890).
                    item = next(
                        (item for item in over_budget if item.flicker is not None), over_budget[0]
                    )
                    if item.flicker is not None:
                        raise SimulationError(
                            "A rate or a trigger "
                            + Simulator._flickers(item, t_start, t_end, "a breakpoint")
                        )
                    if item.unresolved:
                        raise SimulationError(
                            f"A rate or a trigger switches on {item.condition!r}, and bngsim "
                            f"could not count its changes between t={t_start!r} and "
                            f"t={t_end!r}: evaluated on grids of up to two million cells, "
                            "each finer grid found more of them. Left without a breakpoint "
                            "on each, the run would step over its windows. "
                            "Run it in shorter legs (run_until)."
                        )
                    raise SimulationError(
                        f"A rate or a trigger switches on {item.condition!r}, which changes "
                        f"about {item.changes} times between t={t_start!r} and t={t_end!r}: "
                        "more than the 1,000,000 breakpoints bngsim hands a stochastic "
                        "run. Left alone the run would step over its windows. "
                        "Run it in shorter legs (run_until)."
                    )
                if times:
                    pc_names = Simulator._ssa_piecewise_constant(model, t_start, t_end, conditions)
                if resolved:
                    pc_triggers = Simulator._ssa_piecewise_constant_triggers(
                        model, t_start, t_end, conditions
                    )
                    if pc_triggers:
                        placed_triggers, own = Simulator._ssa_placed_triggers(model, conditions)
                        trigger_stops += [x for x in own if t_start < x <= t_end]
        for sim in sims:
            sim.set_breakpoints(times)
            sim.set_piecewise_constant_functions(pc_names)
            if pc_triggers:
                sim.set_piecewise_constant_triggers(pc_triggers, trigger_stops, placed_triggers)
            else:
                sim.set_piecewise_constant_triggers([])

    @staticmethod
    def _ssa_piecewise_constant_triggers(model, t_start, t_end, conditions) -> list[int]:
        """The events whose trigger text reads the clock only inside comparisons
        of the clock with a threshold that reads none (the conditions
        :func:`bngsim._switch_sensitivity.piecewise_constant_time_functions`
        takes as resolved), or not at all. The engine, which also follows what
        the trigger reads through the model's definitions, reads such a trigger
        ahead of its loop and not before every firing. Best-effort: on any
        failure none is, which keeps every trigger read before every firing.

        This is the triggers' form, and the engine does not take the crossing
        times from it: it finds each change with its own evaluator. So the
        answer is made once for the model's conditions and kept, clones
        included; a run in many legs, or a batch's rows, does not make it
        again."""
        from bngsim._switch_sensitivity import (
            _ANY_CLOCK,
            _remove_whole_atoms,
            _spell_mod,
            piecewise_constant_time_functions,
        )

        try:
            kept = getattr(model, "_ssa_trigger_form", None)
            key = tuple(conditions)
            # Read once: another thread's clone may replace the entry, never
            # change it.
            last = kept[0] if kept is not None else None
            if last is not None and last[0] == key:
                return list(last[1])
            sources = [_spell_mod(src) for src in model._core.event_trigger_sources()]
            clock_triggers = [
                (str(i), src) for i, src in enumerate(sources) if _ANY_CLOCK.search(src)
            ]
            held = set(range(len(sources))) - {int(name) for name, _ in clock_triggers}
            # The clock against a number (`time() >= 172800`) is of that form
            # as it stands: a dosing schedule of a hundred of them is not
            # placed one by one, nor each looked for in every other.
            rest = [
                (n, src) for n, src in clock_triggers if not _CLOCK_AGAINST_NUMBER.fullmatch(src)
            ]
            held.update(int(n) for n, _ in clock_triggers)
            held.difference_update(int(n) for n, _ in rest)
            # Only the conditions a trigger is written with: a model's rate laws
            # may carry many more.
            mine = [c for c in key if any(c in src for _, src in rest)]
            plain = sorted((c for c in mine if _CLOCK_AGAINST_NUMBER.fullmatch(c)), key=len)[::-1]
            if plain:
                still = []
                for name, src in rest:
                    left = src
                    for c in plain:
                        left = _remove_whole_atoms(left, c)
                    if _ANY_CLOCK.search(left):
                        still.append((name, src))
                    else:
                        held.add(int(name))
                rest = still
                mine = [c for c in mine if any(c in src for _, src in rest)]
            if mine:
                held.update(
                    int(name)
                    for name in piecewise_constant_time_functions(
                        model._core, float(t_start), float(t_end), mine, rest
                    )
                )
            out = sorted(held)
            if kept is not None:
                kept[0] = (key, tuple(out), Simulator._thresholds_of(model, sources, out))
            return out
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Piecewise-constant trigger classification unavailable (%s)", e)
            # Kept too: a classifier that raises is not asked again on every leg.
            holder = getattr(model, "_ssa_trigger_form", None)
            if holder is not None:
                with contextlib.suppress(Exception):
                    holder[0] = (tuple(conditions), (), ())
            return []

    @staticmethod
    def _thresholds_of(model, sources, events) -> tuple:
        """Of *events*, those whose trigger text reads the clock only against
        numbers and parameters, each with those thresholds: ``((event,
        (number or parameter name, ...)), ...)``. A threshold with arithmetic in
        it is left out: the time bngsim places it at and the one the engine
        reads may be far apart where the arithmetic cancels."""
        from bngsim._switch_sensitivity import _ANY_CLOCK

        if not events:
            return ()
        core = model._core
        names = set(core.param_names) - {f["name"] for f in core.codegen_data()["functions"]}
        out = []
        for event in events:
            found: list = []

            def note(match, found=found):
                text = match.group(1) or match.group(2)
                found.append(float(text) if text[0] in ".0123456789" else text)
                return " 0 "

            left = _CLOCK_AGAINST_THRESHOLD.sub(note, f"({sources[event]})")
            plain = all(isinstance(x, float) or x in names for x in found)
            if found and plain and not _ANY_CLOCK.search(left):
                out.append((event, tuple(dict.fromkeys(found))))
        return tuple(out)

    @staticmethod
    def _ssa_placed_triggers(model, conditions) -> tuple[list[int], list[float]]:
        """The events :meth:`_thresholds_of` answers for, and the thresholds as
        the model holds them now. The engine reads these as far ahead as the
        next stop, so each threshold is handed to it as a stop itself."""
        holder = getattr(model, "_ssa_trigger_form", None)
        entry = holder[0] if holder is not None else None
        if entry is None or entry[0] != tuple(conditions):
            return [], []
        value: dict = {}
        for _, thresholds in entry[2]:
            for x in thresholds:
                if x not in value:
                    value[x] = x if isinstance(x, float) else float(model._core.get_param(x))
        return [event for event, _ in entry[2]], list(value.values())

    @staticmethod
    def _ssa_piecewise_constant(model, t_start, t_end, conditions) -> list[str]:
        """The functions an SSA run may hold constant between breakpoints
        (:func:`bngsim._switch_sensitivity.piecewise_constant_time_functions`).
        Best-effort: on any failure none is, which keeps every rate integrated."""
        from bngsim._switch_sensitivity import _ANY_CLOCK, piecewise_constant_time_functions

        clock_fns = getattr(model, "_ssa_clock_functions", None)
        if clock_fns is None:
            clock_fns = [
                (f["name"], f["expression"])
                for f in model._core.codegen_data()["functions"]
                if _ANY_CLOCK.search(f["expression"])
            ]
            with contextlib.suppress(AttributeError):
                model._ssa_clock_functions = clock_fns
        if not clock_fns:
            return []
        try:
            return piecewise_constant_time_functions(
                model._core, float(t_start), float(t_end), conditions, clock_fns
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Piecewise-constant classification unavailable (%s)", e)
            return []

    def _apply_switch_time_sens(
        self, opts, core, t_start, t_end, param_names=None, _rebuilt: bool = False, model=None
    ) -> None:
        """Inject the switch-time crossings and their ∂t*/∂p (issue #48).

        A *switch time* is a fitted parameter that sets **when** a step in the
        dynamics occurs — the ``if(t>=sigma, ...)`` onset times of the Lin2021
        COVID model. ``∂f/∂sigma`` is a clean ``0`` inside each smooth branch, so
        the variational source term carries no information about it and the whole
        gradient is a jump ``s⁺ = s⁻ + (f⁻−f⁺)·∂t*/∂p`` at the crossing, which the
        core applies after stopping there with ``CVodeSetStopTime``.

        Detection (which ``if()`` conditions threshold a unit-rate clock) and the
        chain rule from each threshold to its fitted primaries live in
        :mod:`bngsim._switch_sensitivity`; this is the plumbing that hands the
        result to the solver. ``param_names`` is the column order this run will
        use — the chunked path differentiates a subset per chunk, so it cannot be
        assumed to be ``self._sensitivity_params``.

        A parameter that also acts *inside* a branch (``if(t>=sigma, sigma*k,
        0)``) is refused only when this run has no analytic sensitivity RHS —
        there its non-zero in-branch ``∂f/∂p`` cannot be combined with the jump;
        with an analytic RHS ``bngsim_dfdp`` carries that term and the two are
        summed (issue #358), which is why ``has_analytic_sens_rhs`` is passed.

        A no-op unless some ``if()`` threshold actually moves with a requested
        parameter, which leaves every other model's integration untouched.

        Given the *model* whose core this is, the laws are read as the branches
        its parameter values take (issue #1636), as
        :meth:`_apply_state_switch_sens` reads them: a condition those values
        decide has no crossing to find.
        """
        names = list(param_names) if param_names is not None else list(self._sensitivity_params)
        # IC columns too: a counter clock's crossing moves with its own IC axis
        # (issue #725), even on a run that requests no parameter at all.
        species = list(core.species_names)
        ic_species = [species.index(n) for n in self._sensitivity_ic if n in species]
        if not names and not ic_species:
            return
        from bngsim._switch_sensitivity import compute_switch_time_sens

        analytic = self._codegen_provides_sens_rhs()
        uncompensated: list[str] = []
        try:
            records, pinned = compute_switch_time_sens(
                core,
                names,
                float(t_start),
                float(t_end),
                has_analytic_sens_rhs=analytic,
                ic_species=ic_species,
                declared=self._model._declared_ic_sens,
                uncompensated_out=uncompensated,
                laws=(
                    model._rate_laws_at_values()
                    if model is not None and model._core is core
                    else None
                ),
            )
        except ValueError:
            # An unsupported switch parameter (one that also acts in-branch) is a
            # refusal the caller must see, not a detection hiccup to swallow.
            raise
        except Exception as e:  # pragma: no cover - defensive
            # Detection is best-effort: failing it leaves the pre-#48 behavior
            # (a switch-time column of zeros), so degrade rather than break a run
            # that may not have a switch time at all. Warn, though — for a model
            # that DOES fit one, this is the difference between a gradient and a
            # silent zero.
            _notices.log(
                logger,
                "sens.detection_failed",
                "Switch-time sensitivity detection failed (%s); any switch-time "
                "parameter's gradient will be zero.",
                e,
            )
            return
        # Issue #708 — the artifact has the analytic right-hand side because the
        # gate could write it across every condition at the values it was built
        # at. A condition this pass cannot compensate now, and that the solver
        # does not root as a state switch either, is one the gate would not
        # admit here: the code is the wrong code for these values.
        if analytic and not _rebuilt:
            unrooted = self._conditions_read_otherwise(core, uncompensated)
            if unrooted:
                if core is not self._model._core:
                    # A batch row's clone runs on the batch's build.
                    raise _ConditionReadOtherwise(", ".join(repr(a) for a in unrooted))
                self._rebuild_codegen_for_the_conditions()
                opts.codegen_so_path = self._codegen_so_path
                opts.codegen_c_source = self._codegen_c_source
                # What a Simulator built at these values is asked, which the
                # artifact from before was taken to have settled.
                self._raise_if_uncompensated_crossing_sensitivities(params=param_names)
                self._apply_switch_time_sens(
                    opts, core, t_start, t_end, param_names, _rebuilt=True, model=model
                )
                return
        if records:
            logger.info(
                "Switch-time forward sensitivity: %d crossing(s) at t=%s",
                len(records),
                ", ".join(f"{r[0]:.6g}" for r in records),
            )
            opts.set_switch_time_sens(records)
            opts.set_switch_pinned_params(pinned)

    def _codegen_provides_sens_rhs(self) -> bool:
        """Whether the codegen artifact this run installs exports ``bngsim_codegen_sens_rhs``.

        This is the exact symbol the C++ resolves with ``try_symbol`` to choose
        the analytic sensitivity RHS over CVODES' internal difference quotient,
        so reading it back off the artifact is the ground truth for "is this run
        on the analytic path" — it reflects the issue #67 hatch, the #209/#217
        request gate and whatever the structural cache served, without
        re-deriving anything. Only :meth:`_apply_switch_time_sens` consults it
        (issue #358), so it is computed on demand and memoized rather than at
        construction. The JIT source carries the symbol name only where it also
        defines the function (a declined build omits the whole block), so the
        substring test matches the ``.so`` symbol test — the same pair
        ``test_codegen_sens_rhs_gate`` uses.
        """
        cached = getattr(self, "_codegen_sens_rhs_available", None)
        if cached is not None:
            return cached
        available = False
        if self._codegen_c_source:
            available = "bngsim_codegen_sens_rhs" in self._codegen_c_source
        elif self._codegen_so_path:
            try:
                available = hasattr(ctypes.CDLL(self._codegen_so_path), "bngsim_codegen_sens_rhs")
            except OSError:  # pragma: no cover - a missing/damaged .so surfaces elsewhere
                available = False
        self._codegen_sens_rhs_available: bool | None = available
        return available

    def _sens_decline_of_artifact(self) -> str | None:
        """Why the artifact this Simulator holds has no analytic sensitivity
        RHS, as the record kept with it says, or ``None`` where none says
        (:attr:`sens_rhs_decline_reason`, without asking whether the model is
        still what the artifact was built for)."""
        if self._codegen_so_path:
            note = read_sens_decline_note(self._codegen_so_path)
            if note is not None:
                return note
        return getattr(self._model, "_codegen_sens_decline", None)

    def _sens_decline_notices(self) -> tuple[_notices.Notice, ...]:
        """The notice of a run whose sensitivity columns CVODES' difference
        quotient carried, saying why the artifact it ran has no analytic
        sensitivity RHS (issue #2410), or none where it has one.

        The build that declined logged it once, and a build is made once and
        run many times: in the constructor, where nothing collects, or for
        another Simulator on the same model, whose artifact this one takes up
        without a build. So each run notes it again, from the record kept beside
        the artifact (issue #438), which whatever resolved the artifact reads
        alike. Memoized with :meth:`_codegen_provides_sens_rhs`."""
        memo = getattr(self, "_sens_decline_notices_memo", None)
        if memo is not None:
            return memo
        said: tuple[_notices.Notice, ...] = ()
        if not self._codegen_provides_sens_rhs():
            reason = self._sens_decline_of_artifact()
            if reason is not None:
                with _notices.collecting() as notes:
                    say_sens_decline(reason, emit=False)
                said = tuple(notes)
        self._sens_decline_notices_memo: tuple[_notices.Notice, ...] | None = said
        return said

    def _codegen_artifact_changed(self) -> None:
        """Forget what was memoized about the attached codegen artifact.

        :meth:`_codegen_provides_sens_rhs` reads the artifact once and remembers the
        answer, which is right for a Simulator whose artifact is settled at
        construction and wrong for the two methods that swap it afterwards.
        ``compute_all_sensitivities`` and ``steady_state`` take
        ``sensitivity_params`` as a method argument, and
        :meth:`_prepare_output_sens_codegen` rebuilds the artifact for them —
        turning a plain build, which since issues #209/#217 carries no
        ``bngsim_codegen_sens_rhs`` at all, into a sensitivity one that does. A memo
        taken before that swap answers for an artifact this run no longer installs.

        Called wherever the artifact is replaced, in both directions: the drop that
        forces the rebuild and the restore that puts the old one back when the
        rebuild produces nothing.
        """
        self._codegen_sens_rhs_available = None
        self._sens_decline_notices_memo = None
        # Issue #2225: the library held for the steady-state solves is the old
        # artifact's; let go of it, as a solve did at its end.
        self._ss_codegen_library = None

    def _apply_state_switch_sens(
        self, opts, core, model=None, covered=None, t_start: float = 0.0
    ) -> None:
        """Register the state-dependent rate-law switches to jump at (issue #150).

        The rate-law twin of :meth:`_apply_event_time_sens`. A condition that
        reads the state — ``piecewise(0, Virus < 1, Virus*rho_V)`` — flips a
        branch of ``f`` at a crossing whose time moves with every parameter
        through the trajectory, so ``∂x/∂θ`` jumps there by the saltation term
        ``(f⁻−f⁺)·dt*/dθ``. Neither the analytic sensitivity RHS nor CVODES'
        internal difference quotient carries it; handing the conditions to the
        core is what registers each crossing as a root and applies the jump.

        Unlike the switch-time and event-time detectors this takes no parameter
        list: a *state* crossing moves with every column, initial conditions
        included, so there is no subset it can be skipped for.

        Given the *model* and the *covered* set :meth:`_apply_crossing_stops`
        returned, the roots a plain run has for step and bend calls are added
        as stops (issue #1068). ``max(0, 1 - abs(T-50.005)/0.005)`` over a
        counter that is not a clock is a pulse a step spanned, and the run
        returned Y = 0 with its columns, while the plain run, which roots it,
        was right. The pulse is continuous, so no rate law is listed for a bend
        and the solver jumps none of them; a step call lists the laws that hold
        it, and its jump is applied (issue #1128). A surface a condition above
        already roots is not added again. A bend has no analytic sensitivity
        RHS, so the columns are CVODES' difference quotient, which can still
        read a narrow one wrong (issue #1126).

        A rate-law equality over state is rooted where the state leaves its
        surface, and the run refused there where that is a switch nothing jumps
        (issues #1228, #1279; :meth:`_apply_held_equalities`).

        A no-op for any model with no conditional rate law and no step or bend
        call over state, which leaves the root set — and the whole integration —
        untouched.
        """
        from bngsim._switch_sensitivity import (
            _surface_key,
            context_with_laws,
            state_switch_conditions,
            state_switch_reactions,
            state_switch_residual,
        )

        # The model's context, built once for the equalities and the conditions.
        ctx = None
        if core.n_functions:
            try:
                ctx = core.functional_jacobian_context()
            except Exception:  # pragma: no cover - defensive; each detector builds its own
                ctx = None

        # Issue #1636: a condition this run's parameter values decide, such as a
        # Hill guard's `(S > 0) or (h <= 0) or (h >= 1)` at h = 2, switches
        # nothing, and its atoms are neither rooted nor jumped: 300 of them made
        # a sensitivity run 14x slower. The laws are read as the branches those
        # values take, by the conditions and the equalities alike.
        if ctx is not None and model is not None and model._core is core:
            laws = model._rate_laws_at_values()
            if laws is not None:
                ctx = context_with_laws(ctx, laws)

        try:
            conditions = state_switch_conditions(core, ctx)
        except Exception as e:  # pragma: no cover - defensive
            # Detection is best-effort: failing it leaves the pre-#150 behavior
            # (columns short by the crossing jump), which the codegen gate still
            # warns about. Degrading beats breaking a run that may have no state
            # switch at all — but say so, because for a model that DOES cross one
            # this is the difference between a gradient and a wrong gradient.
            _notices.log(
                logger,
                "sens.detection_failed",
                "State-switch sensitivity detection failed (%s); a rate-law condition "
                "that reads model state will not have its crossing jump applied.",
                e,
            )
            # The equalities are found on their own, and are watched with no
            # switch inside them to cover a leaving: #1228's start check did not
            # need the conditions either, and a stretch unwatched is silent.
            self._apply_held_equalities(opts, core, ctx, [])
            return
        self._apply_held_equalities(opts, core, ctx, conditions)
        stops: list[str] = []
        calls = (
            () if model is None or covered is None else model._state_switch_stops_beside(covered)
        )
        if calls:
            jumped = set()
            for cond in conditions:
                residual = state_switch_residual(core, cond)
                if residual:
                    jumped.add(_surface_key(residual))
            for atom in calls:
                residual = state_switch_residual(core, atom)
                if residual and _surface_key(residual) not in jumped:
                    stops.append(atom)
        if conditions:
            logger.info(
                "State-switch forward sensitivity: %d condition(s) rooted and jumped: %s",
                len(conditions),
                ", ".join(repr(c) for c in conditions),
            )
        if stops:
            logger.debug(
                "State-switch stops for a sensitivity run: %s",
                ", ".join(repr(c) for c in stops),
            )
        if conditions or stops:
            opts.set_state_switch_conditions([*conditions, *stops])
            try:
                reactions = state_switch_reactions(core, [*conditions, *stops])
            except Exception as e:  # pragma: no cover - defensive
                # Without the map the solver judges each crossing's continuity
                # over the whole right-hand side, as it did before issue #763.
                _notices.log(
                    logger,
                    "sens.detection_failed",
                    "State-switch reaction map failed (%s); continuity at each "
                    "crossing is judged over every species.",
                    e,
                )
            else:
                # A stop lists the laws whose step call jumps there: sign() over
                # the state has an analytic sensitivity right-hand side (issue
                # #1128), so the solver applies its jump. A bend lists none, so
                # its crossing is taken as continuous, which it is.
                opts.set_state_switch_reactions(reactions)

    @staticmethod
    def _apply_held_equalities(opts, core, ctx, conditions) -> None:
        """Root the leaving of each rate-law equality over state (issue #1279).

        A state that sits on an equality's surface (`Bobs==0`) holds its branch
        for a stretch, and leaving the surface is a switch no root locates or
        jumps: the columns of what ends the stretch came back 0 with no warning
        (issue #1228). The solver roots where each equality's residual leaves
        exactly 0, whether the run started on the surface or an event put it
        there, and refuses there only where the rate laws reading it change and
        no jump at that instant covers the change. Each equality goes with the
        reactions that read it, whose flux is what can change there, and the
        state-switch *conditions* written inside it, whose crossing covers a
        leaving at its own instant. A stretch the run never leaves, or leaves
        only at an event, runs.

        Only finding the equalities can leave them unwatched. Without the
        reaction map the solver reads every reaction's flux, and without the
        inner switches it covers no leaving by one: either refuses more, where
        dropping the equalities with them gave the washout's columns as 0 again.
        """
        from bngsim._switch_sensitivity import (
            _iter_condition_atoms,
            _surface_key,
            rate_law_equalities,
            state_switch_reactions,
            state_switch_residual,
        )

        try:
            equalities = [atom for atom, _ in rate_law_equalities(core, ctx)]
        except Exception as e:  # pragma: no cover - defensive
            _notices.log(
                logger,
                "equality.detection_failed",
                "Rate-law equality detection failed (%s); a state that leaves one is not watched.",
                e,
            )
            return
        if not equalities:
            return
        opts.set_held_equality_conditions(equalities)
        try:
            switched = {
                _surface_key(r) for r in (state_switch_residual(core, c) for c in conditions) if r
            }
            inner = [
                [
                    atom
                    for atom in _iter_condition_atoms(equality)
                    if (residual := state_switch_residual(core, atom))
                    and _surface_key(residual) in switched
                ]
                for equality in equalities
            ]
        except Exception as e:
            _notices.log(
                logger,
                "equality.detection_failed",
                "The state switches inside a rate-law equality were not found (%s); a "
                "leaving at one's crossing is refused.",
                e,
            )
        else:
            opts.set_held_equality_inner(inner)
        try:
            reactions = state_switch_reactions(core, equalities, ctx)
        except Exception as e:
            _notices.log(
                logger,
                "equality.detection_failed",
                "Rate-law equality reaction map failed (%s); a leaving is judged over "
                "every reaction's flux.",
                e,
            )
        else:
            opts.set_held_equality_reactions(reactions)

    def _apply_state_switch_roots(self, opts, model, covered=None) -> None:
        """Root the rate-law conditions over model state for a plain run (issue #897).

        The plain-run half of :meth:`_apply_state_switch_sens`. A rate law gated
        by ``if((time() >= 4*S) && (time() < 4*S + w), k, 0)`` is constant on
        each side of the window, so a step spanning the window reads it as off
        at both ends, the error estimate sees nothing, and the window is lost
        at every tolerance. Its crossings move with the state, so the fixed
        stops of :meth:`_apply_crossing_stops` cannot be placed on them. A root
        on each residual is what stops the step there. The core applies no
        jump on a run without sensitivity columns, so this changes stepping
        and nothing else.

        The conditions are :meth:`Model.state_switch_root_conditions`, cached
        on the model for the time conditions it leaves out as covered, so a fit
        pays for the scan once per clock verdict (issue #726): once, unless the
        fit moves a counter's rate across 1. ``covered`` is what
        :meth:`_apply_crossing_stops` returned for this run. A no-op for a model
        with no such condition, which leaves its root set and stepping untouched.
        """
        if covered is None:
            covered = model.time_discontinuity_conditions()
        conditions = model._state_switch_roots_beside(covered)
        guards: tuple[str, ...] | None = None
        if conditions:
            # Issue #1636: a condition this run's parameter values decide, such
            # as a Hill guard's `(S > 0) or (h <= 0) or (h >= 1)` at h = 2,
            # switches nothing, and its atoms are not rooted.
            at_values = model._state_switch_roots_at_values(covered)
            if at_values is not None:
                conditions, guards = at_values
        if conditions:
            logger.debug(
                "State-switch roots for a plain run: %s",
                ", ".join(repr(c) for c in conditions),
            )
            opts.set_state_switch_conditions(list(conditions))
            # Issue #1147: the if() branches each root switches a rate law in.
            if guards is None:
                guards = model._state_switch_guards_beside(covered)
            if any(guards):
                opts.set_state_switch_guards(list(guards))
        # Issue #959: an SBML model's thresholds are rooted by the loader's
        # discontinuity triggers, so they are covered here and are no state
        # switch, and a run pinned on one, unable to cross or pass, was not put
        # across as #928 puts a state switch's: `piecewise(kb, A > thr, 0)` with
        # A rising at 1e-8 ran until its wall clock ended it. The core watches
        # them for that alone, with no root of their own; one that reads no
        # state resolves to nothing there. A .net model has no such trigger.
        if model._core.n_discontinuity_triggers:
            watched = [
                c
                for c in (model.time_discontinuity_conditions() if covered is None else covered)
                if c not in conditions
            ]
            if watched:
                opts.set_stall_watch_conditions(watched)

    # Issue #2410: a build of the sensitivity code after construction (a method
    # that takes sensitivity_params, a rebuild for the model as it is now) says
    # what it says of the runs after it too, as the one in the constructor does.
    @_notices.building
    def _auto_codegen_for_sensitivity(
        self, *, jit_backend: str, n_sens_dirs: int | None = None
    ) -> None:
        """Build & attach a code-generated RHS for a sensitivity workflow.

        Shared by the constructor (when ``sensitivity_params`` /
        ``sensitivity_ic`` are given) and :meth:`compute_all_sensitivities`. A
        no-op only when a codegen ``.so`` / JIT source is already present or
        inherited.

        ``n_sens_dirs`` is accepted for call-site compatibility but unused: there
        is no longer a size gate (it is ``del``-d below).

        HARD REQUIREMENT (GH #214 follow-up). Forward sensitivity now *requires*
        an analytical codegen sensitivity RHS — the size gate and the silent
        interpreted fallback were retired. Rationale: without a codegen sens
        function CVODES finite-differences the entire sensitivity RHS
        (``∂f/∂y·s + ∂f/∂p``); that ~sqrt(eps) noise cannot support tight
        tolerances, so the error test silently micro-steps to a halt (the
        preequilibration model hangs at rtol=1e-11 — ~92M steps). The old
        docstring's claim that the interpreted path is "numerically identical" is
        true for the state RHS ``f(x)`` but FALSE for the sensitivity RHS.

        This raises rather than degrading:
          * ``codegen=False`` or ``BNGSIM_NO_CODEGEN`` + sensitivities → raise;
          * no codegen backend (no C compiler and no JIT) → raise;
          * the model's rate laws cannot be differentiated to closed form (a
            non-smooth construct, ``rateOf()`` in a rate law, an unparseable
            expression) → raise.
        The analytical RHS builds via cc, or the in-process MIR JIT where no
        compiler exists, so requiring it does not require a system compiler.
        """
        model = self._model
        del n_sens_dirs  # retained for call-site compatibility; no size gate now
        # Already have a codegen RHS (explicitly provided or inherited from the
        # model) — nothing to build.
        if self._codegen_so_path or self._codegen_c_source:
            return

        # Hard requirement (GH #214 follow-up). Forward sensitivity needs an
        # ANALYTICAL sensitivity RHS. With no codegen sens function CVODES
        # finite-differences the *entire* sensitivity RHS (∂f/∂y·s + ∂f/∂p), and
        # that ~sqrt(eps) noise cannot support tight tolerances — the error test
        # silently micro-steps to a halt (the preequilibration model hangs at
        # rtol=1e-11: ~92M steps). So codegen is REQUIRED; we refuse rather than
        # fall back to the finite-difference path. The analytical RHS is built via
        # cc, or the in-process MIR JIT where no compiler exists, so this does not
        # require a system compiler.
        if self._codegen is False:
            raise UsageError(
                "Forward sensitivity analysis requires code generation, but "
                "codegen=False was passed. The analytical sensitivity RHS is "
                "built automatically — remove codegen=False, or drop the "
                "sensitivity request. (The interpreted finite-difference "
                "sensitivity path was retired because it silently fails at tight "
                "tolerances.)",
                code="usage.conflicting_arguments",
            )
        if os.environ.get("BNGSIM_NO_CODEGEN"):
            raise UsageError(
                "Forward sensitivity analysis requires code generation, but "
                "BNGSIM_NO_CODEGEN is set. Unset it for sensitivity runs (the "
                "interpreted finite-difference sensitivity path was retired "
                "because it silently fails at tight tolerances)."
            )
        # Every model, .net and BNGL ones included, builds its sensitivity RHS
        # from the model bngsim built (#803). The .net path this replaced was kept
        # for "issue #15's derived-parameter chain rules", which the model path
        # has expanded since #99 (DAG-aware); #803's corpus sweep found the two
        # paths' sensitivities byte-identical wherever the .net reader read the
        # file correctly.
        auto_src: str | None = None
        auto_so: Path | None = None
        try:
            # cc, or the in-process MIR micro-JIT (GH #78) where it was asked for
            # or no C toolchain can build (issue #1852): the same combined RHS +
            # sensitivity-RHS C source either way, which MirJit compiles in
            # process instead of cc building a .so.
            jit_backend, artifact = prepare_model_codegen_artifact(model, jit_backend)
            if artifact is not None:
                if jit_backend:
                    auto_src = str(artifact)
                else:
                    auto_so = Path(artifact)
        except Exception as e:
            # A backend/compile failure (e.g. no C compiler and no JIT) — not a
            # differentiability issue. Refuse loudly rather than silently fall to
            # the finite-difference sensitivity path (GH #214).
            raise BngsimError(
                "Failed to build the compiled right-hand side forward sensitivity "
                f"requires ({type(e).__name__}: {e}). This needs a "
                "codegen backend: a C compiler, or the in-process MIR JIT, which "
                "the published wheels carry."
            ) from e

        # A None return means one of two very different things, because the
        # model-path ``prepare_*`` entry points swallow every exception behind the
        # same sentinel: codegen DECLINED the model (its rate laws do not
        # differentiate to closed form), or codegen FAILED (a compile timeout, a
        # cc error). Only the first is a property of the model, and only the first
        # is a declared refusal — so ask which it was instead of asserting.
        #
        # Asserting was wrong in practice, not just in principle:
        # ``BIOMD0000000608`` generated 66.6 MB of perfectly differentiated C and
        # then blew a 600 s compile budget, and was reported as "its rate laws
        # could not be differentiated to closed form". Now that a declared refusal
        # is a typed, NON-SCORING outcome in the parity taxonomy, that
        # misattribution would hide a resource limit rather than merely mislabel it.
        cause = last_codegen_error()
        decline = last_codegen_decline()
        diff_err = (
            "Could not generate an analytical sensitivity RHS for this model: its "
            "rate laws could not be differentiated to closed form (e.g. a "
            "non-smooth construct such as min/max/abs/floor, rateOf() inside a "
            "rate law, or an unparseable expression). Forward sensitivity needs a "
            "differentiable RHS; bngsim refuses rather than return unreliable "
            "finite-difference derivatives. If the rate law is smooth "
            "but unsupported here, please file a codegen issue."
        )

        def _refusal() -> Exception:
            """The refusal that matches what actually happened. Returned, not
            raised, so each call site keeps ``raise`` on its own line and the
            narrowing of ``auto_src`` / ``auto_so`` below stays obvious."""
            if cause is not None:
                # Same envelope as the try/except above — a build that failed,
                # whatever swallowed the exception on the way out. A toolchain
                # that builds nothing keeps its type (issue #1544).
                # The build compiles the model's right-hand side, and its
                # analytical sensitivity RHS where the rate laws differentiate;
                # where they did not, the right-hand side alone failed.
                message = (
                    "Failed to build the compiled right-hand side forward "
                    f"sensitivity requires ({type(cause).__name__}: {cause}). This "
                    "is a BUILD failure, not a statement about the model's "
                    "differentiability."
                )
                if isinstance(cause, CodegenToolchainError):
                    return CodegenToolchainError.restated(cause, message)
                return CodegenBuildError(message)
            if decline is not None:
                # Codegen declined the whole model (a cyclic function graph, issue
                # #621, today). Recorded rather than inferred: it used to reach the
                # differentiability message below, which it has nothing to do with.
                return SensitivityUnsupportedError(
                    "Forward sensitivity needs a compiled sensitivity RHS, and codegen "
                    f"declined this model: {decline.rstrip('.')}. bngsim refuses rather "
                    "than return unreliable finite-difference derivatives."
                )
            return SensitivityUnsupportedError(diff_err)

        if jit_backend:
            if auto_src is None:
                raise _refusal() from cause
            self._codegen_c_source = auto_src
            self._codegen_artifact_changed()
            if hasattr(model, "_codegen_c_source"):
                model._codegen_c_source = self._codegen_c_source
            self._codegen_built_for(model)
            logger.info(
                "Auto-enabled codegen JIT (%s) for sensitivity workflow: %d chars",
                jit_backend,
                len(self._codegen_c_source),
            )
        else:
            if auto_so is None:
                raise _refusal() from cause
            self._codegen_so_path = str(auto_so)
            self._codegen_artifact_changed()
            if hasattr(model, "_codegen_so_path"):
                model._codegen_so_path = self._codegen_so_path
            self._codegen_built_for(model)
            logger.info(
                "Auto-enabled codegen for sensitivity workflow: %s",
                self._codegen_so_path,
            )

    def _prepare_output_sens_codegen(self) -> None:
        """Attach a codegen artifact that CARRIES ``bngsim_codegen_output_sens``.

        :meth:`_auto_codegen_for_sensitivity` alone is not enough for any entry
        point that takes ``sensitivity_params`` as a *method* argument. The GH #198
        output-sensitivity evaluator is emitted only when the model carries
        ``_want_output_sens``, which :meth:`__init__` sets from its own
        ``sensitivity_params``; a method-argument request leaves it False, so the
        artifact arrives with no symbol to call and the d(output)/dθ consumer
        silently drops to finite differences (:meth:`compute_all_sensitivities`) or
        an empty block (GH #205).

        One construction-time wrinkle to clear past (two until #803, when .net
        models never auto-codegened at construction and the helper below always
        fired fresh for them):

        * a model CAN already carry a plain-RHS codegen ``.so`` /
          source from construction (species-threshold attach, explicit
          ``codegen=True``, or inherited) — built WITHOUT output sens because
          ``_want_output_sens`` was then False. :meth:`_auto_codegen_for_sensitivity`
          no-ops on an already-attached codegen, so that plain artifact would shadow
          the sensitivity one. ``_want_output_sens`` doubles as the "the attached
          codegen already has output sens" signal: when it was False, clear the
          plain artifact so the helper regenerates with output sens (the result is a
          superset; the ``.so`` cache keeps a repeat cheap), restoring it if
          regeneration produces nothing so the RHS speed-up survives. When it was
          already True (a ``sensitivity_params``-built sim, or a second call here),
          skip the clear so a large model is not needlessly re-generated.

        The trigger used to add ``n_functions > 0``, on the reasoning that a
        function-free model's source is byte-identical with or without the flag.
        That stopped being true and the comment outlived it: #177's
        ``bngsim_codegen_sens_term_scale`` is gated on ``_want_output_sens`` with NO
        has-functions condition (a function-free model is exactly its reproduction),
        and issue #209 gates ``bngsim_codegen_sens_rhs`` on it for every
        Functional *or* Michaelis-Menten model — and an MM model need have no
        functions at all, so the old gate would have kept the plain artifact and
        dropped ∂f/∂p to CVODES' difference quotient without a word. The condition
        is now simply "the attached artifact was built for a plain run"; a model
        that genuinely emits the same source either way pays one extra structural
        cache lookup for it (issue #174), not a regeneration.
        """
        model = self._model
        # Issue #708 — by what this Simulator's own artifact was built for, where
        # it used to be by the model's flag. The flag is what the next build is
        # to emit and every Simulator on the model writes it, so a plain
        # artifact was kept, with no sensitivity code in it, whenever a
        # sensitivity Simulator had been built on the model in between.
        if not self._codegen_for_sens:
            if self._codegen_sens_failed_for == self._built_for_now():
                # The build failed for the model as it is, and the call went on
                # with the plain artifact. Nothing has changed to ask it again.
                return
            model._want_output_sens = True
            prev_so, prev_src = self._codegen_so_path, self._codegen_c_source
            prev_attachment = self._codegen_attachment
            self._codegen_so_path = ""
            self._codegen_c_source = ""
            self._codegen_attachment = None
            self._codegen_artifact_changed()
            try:
                self._auto_codegen_for_sensitivity(jit_backend=_codegen_jit_backend())
            except Exception:
                # Dropping a WORKING artifact to regenerate it must not be able to
                # turn a call that used to succeed into a refusal: the helper
                # no-ops on an attached artifact, so before the drop this could
                # not raise at all. Put the old one back: its functions have no
                # d(output)/dp, and are refused by name. With nothing to put back the
                # refusal is the real one (GH #214) and propagates.
                if not prev_so and not prev_src:
                    raise
                self._codegen_so_path, self._codegen_c_source = prev_so, prev_src
                self._codegen_attachment = prev_attachment
                self._codegen_for_sens = False
                self._codegen_artifact_changed()
                # Issue #708 — and so it does where the old one was built for
                # the model otherwise than it is now. It is back for the plain
                # runs it still serves, with what it was built for, so the next
                # sensitivity request asks again and is refused again.
                if prev_attachment is not None and prev_attachment != self._built_for_now():
                    raise
                self._codegen_sens_failed_for = self._built_for_now()
                logger.info(
                    "Output-sensitivity codegen regeneration failed; keeping the "
                    "previously attached artifact: its functions have no d(output)/dp, "
                    "and output_sensitivities refuses them by name."
                )
        else:
            self._rebuild_codegen_if_reattached()
            self._auto_codegen_for_sensitivity(jit_backend=_codegen_jit_backend())

    def _built_for_now(self, model: Model | None = None) -> tuple:
        """What an artifact for *model* (default: this Simulator's) would be
        built for as it is now: :func:`_built_for`, with the switch gate asked
        only while this Simulator holds an artifact that was built on its
        verdict."""
        return _built_for(model or self._model, gate=self._codegen_watch_gate)

    def _codegen_took_from(self, model: Model, for_sens: bool) -> None:
        """Take the record that goes with an artifact taken from *model*."""
        stamp = getattr(model, "_codegen_attachment", None)
        self._codegen_attachment = stamp
        self._codegen_for_sens = for_sens
        self._codegen_watch_gate = stamp is not None and stamp[1] is not None

    def _codegen_built_for(self, model: Model) -> None:
        """Record what the artifact just built was built for (issue #708).

        Two things in an artifact's cache key are not the model's structure and
        can change after the build. One is which parameters are attached to an
        expression (issue #188): the sensitivity code carries the chain rule
        through each, and none through one a ``set_param`` has pinned. The other
        is what the switch gate made of the rate-law conditions at the
        parameter values, by which there is an analytic sensitivity right-hand
        side or none. The key is computed only when an artifact is built. Kept
        beside the artifact, on the Simulator and on the model, they are what a
        later run compares with the model as it is then.

        And whether it was built for a sensitivity run, which is the model's
        flag as the build read it.
        """
        stamp = self._built_for_now(model)
        for_sens = bool(getattr(model, "_want_output_sens", False))
        self._codegen_attachment = stamp
        self._codegen_for_sens = for_sens
        model._codegen_attachment = stamp
        model._codegen_for_sens = for_sens

    _ROW_REMEDY = (
        "Make the write on the model with set_param before the batch, so that every "
        "row agrees with it, or run this row with set_params and run()."
    )

    def _raise_if_row_is_attached_otherwise(self, index: int, clone: Model) -> None:
        """Refuse a batch row whose writes pin or re-attach a derived parameter
        that a requested column reaches the model through (issue #708).

        Every row of a batch runs on the one artifact the Simulator holds (GH
        #203). A row that pins a derived parameter, or attaches one again, has
        another chain rule in the columns of the parameters that one was
        derived from: run on the batch's artifact, ``{"k2": 5.0}`` over
        ``k2 = 2*k1`` returned dA/dk1 = -0.0769 for 0. What the artifact holds
        is also what a row's other refusals are decided by, so a row is not
        given one of its own; it is refused, and the message says how to run it.

        A backstop since issue #961: :meth:`run_batch` gives such a row a
        Simulator built for its attachment before the rows are dispatched
        (:meth:`_runners_for_attachments`), and that one's artifact is built
        for the row.

        Refused only where a requested column is of a parameter the changed one
        reads, directly or through others: its own column and the others are
        the same code either way. Asked only where a parameter's column is
        requested at all.
        """
        found = self._row_reads_another_build(clone)
        if found is None:
            return
        changed, upstream, now_attached, names = found
        pinned = [n for n in changed if not now_attached[names.index(n)]]
        attached = [n for n in changed if now_attached[names.index(n)]]
        what = []
        if pinned:
            what.append(f"overrides the derived parameter(s) {pinned}")
        if attached:
            what.append(
                f"writes {attached} back to the value of its expression, which attaches it"
            )
        raise SensitivityUnsupportedError(
            f"run_batch row {index} {' and '.join(what)}, which the requested column(s) "
            f"{upstream} reach the model through. The sensitivity code differentiates "
            "through a derived parameter while it follows its expression and not while "
            "it is pinned, and the code this row was given was built for the other "
            f"case; those columns would be that case's. {self._ROW_REMEDY}"
        )

    def _row_reads_another_build(self, clone: Model):
        """Whether a batch row's *clone* needs other sensitivity code than the
        artifact this Simulator holds (issue #708): where its writes pin or
        re-attach a derived parameter that a requested column reaches the model
        through. ``(changed, upstream, attached, names)`` where it does, else
        ``None``. A requested column of a parameter the changed one reads,
        directly or through others, is the one whose code differs; its own
        column and the others are the same code either way."""
        built = self._codegen_attachment
        if built is None or not (self._codegen_so_path or self._codegen_c_source):
            return None
        was_attached = built[0]
        now_attached = _attachment(clone)
        if now_attached == was_attached:
            return None
        core = clone._core
        names = list(core.param_names)
        changed = [
            n for n, was, now in zip(names, was_attached, now_attached, strict=False) if was != now
        ]
        written = dict(zip(names, core.param_expressions, strict=False))
        known = set(names)
        reads: set[str] = set()
        pending = list(changed)
        while pending:
            for name in _NAME.findall(written.get(pending.pop(), "") or ""):
                if name in known and name not in reads:
                    reads.add(name)
                    pending.append(name)
        upstream = [p for p in self._sensitivity_params if p in reads]
        if not upstream:
            return None
        return changed, upstream, now_attached, names

    def _runners_for_attachments(
        self, params: Sequence[dict[str, float]], t_span: tuple[float, float]
    ) -> dict[int, Simulator]:
        """For each batch row whose writes need other sensitivity code than the
        batch's artifact, the Simulator that runs it (issue #961).

        Every row of a batch ran on the one artifact this Simulator holds, and
        a row that pinned or re-attached a derived parameter a requested column
        reaches the model through was refused (issue #708): ``{"k2": 5.0}`` over
        ``k2 = 2*k1`` with a column of ``k1``. Rows are grouped here, before any
        is dispatched, by which parameters their writes leave attached, and
        each group that needs it is given a Simulator of its own, built for a
        clone with the group's attachment and this Simulator's settings. Its
        artifact is the code that row needs, and what a row asks of its
        artifact (whether it holds the analytic columns, which expressions can
        be differentiated) is answered by that one. A row that writes no
        derived parameter is not cloned here.

        That Simulator's model holds the writes of the first row of its group,
        so each row is still cut from this Simulator's model
        (:meth:`_run_single_batch`'s *model*): cut from that one, the next row
        of the group ran at the first row's values.
        """
        core = self._model._core
        derived = {n for n, e in zip(core.param_names, core.param_expressions, strict=False) if e}
        if not derived:
            return {}
        runners: dict[tuple[bool, ...], Simulator] = {}
        runner_of: dict[int, Simulator] = {}
        for index, pset in enumerate(params):
            if not derived.intersection(pset):
                continue
            clone = self._model.clone()
            try:
                clone.set_params(pset)
            except Exception:  # noqa: BLE001 - the row's own run raises it, as it did
                continue
            if self._row_reads_another_build(clone) is None:
                continue
            attached = _attachment(clone)
            runner = runners.get(attached)
            if runner is None:
                runner = Simulator(
                    clone,
                    method=self._method,
                    jacobian=self._jacobian,
                    force_dense_linear_solver=self._force_dense_linear_solver,
                    force_sparse_linear_solver=self._force_sparse_linear_solver,
                    klu_ordering=self._klu_ordering or None,
                    codegen=self._codegen,
                    sensitivity_params=list(self._sensitivity_params) or None,
                    sensitivity_ic=list(self._sensitivity_ic) or None,
                    sensitivity_method=self._sensitivity_method,
                    switches=self._SWITCHES,
                )
                # Issue #2410: its rows are runs of this Simulator's call, and
                # carry what this one said when it was built.
                runner._built_notices = _notices.unique(
                    (*self._built_notices, *runner._built_notices)
                )
                # A clone carries the artifact the model holds, built for the
                # batch's attachment, and a Simulator built on it takes it up;
                # it is built again here for the clone's own.
                runner._rebuild_codegen_if_reattached()
                runner._sync_codegen_with_the_conditions(t_span, runner._sensitivity_params)
                runner._model._state_switch_roots_beside(
                    runner._model.time_discontinuity_conditions()
                )
                runners[attached] = runner
            runner_of[index] = runner
        if runners:
            logger.info(
                "run_batch: %d row(s) pin or re-attach a derived parameter a requested "
                "column reaches the model through; built sensitivity code for %d other "
                "attachment(s).",
                len(runner_of),
                len(runners),
            )
        return runner_of

    def _rebuild_codegen_if_reattached(self) -> None:
        """Build the sensitivity code again where the model is no longer what
        it was built for (issue #708).

        ``set_param`` on a derived parameter pins it, and an identity write
        attaches it again (issue #188). Either changes the code a sensitivity
        run needs and neither touches the artifact this Simulator holds. For
        ``k2 = 2*k1`` and a rate ``k2*A*A``, pinning ``k2`` at 5 after the
        Simulator was built returned dA/dk1 = -0.0769 for 0, with a right
        trajectory and nothing logged.

        Called where a sensitivity run starts. A no-op while the model is what
        the artifact was built for, which costs one vector read. Where it is
        not, the artifact is dropped and built for the model as it is; the
        compiled library for a case seen before comes from the cache (issue
        #174). A model that cannot be differentiated as it is now is refused
        by :meth:`_auto_codegen_for_sensitivity`.

        An artifact that was built on the switch gate's verdict
        (:meth:`_rebuild_codegen_for_the_conditions`) has that verdict in its
        record too, and it is asked here until a build comes back with the
        analytic right-hand side.
        """
        built = self._codegen_attachment
        if built is None or not (self._codegen_so_path or self._codegen_c_source):
            return
        if built == self._built_for_now():
            return
        logger.info(
            "The model is no longer what the sensitivity code was built for (a derived "
            "parameter pinned or attached again, or a rate-law condition read otherwise "
            "at the new values); building it again."
        )
        self._build_codegen_again()

    def _rebuild_codegen_for_the_conditions(self) -> None:
        """Build the sensitivity code again where a rate-law condition is read
        otherwise than when it was built (issue #708).

        Whether the code has an analytic sensitivity right-hand side goes by
        what the switch gate makes of each condition at the parameter values of
        the build. For ``piecewise(k, time >= sqrt(E), 0)`` built at
        ``E = 0.25`` it has one; at ``E = 0`` the threshold does not resolve, a
        build has none and the run is refused, and on the artifact kept from
        before the run returned dA/dE = 0 where the derivative is unbounded.

        The gate is not asked at every run: that is a pass over the conditions
        a run's own switch-time pass already makes. This is called where that
        pass finds a condition it cannot compensate in a run on the analytic
        right-hand side. The artifact built here has the gate's verdict in its
        record, and is watched from then on.
        """
        logger.info(
            "A rate-law condition is read otherwise than when the sensitivity code was "
            "built; building it again for the model as it is."
        )
        self._codegen_watch_gate = True
        self._build_codegen_again()

    def _sync_codegen_with_the_conditions(self, t_span, param_names) -> None:
        """Make the switch-time pass once on this Simulator's own model, and
        build the code again where it finds a condition read otherwise (issue
        #708). For an entry point whose runs are all on clones."""
        if not self._codegen_provides_sens_rhs():
            return
        from bngsim._switch_sensitivity import compute_switch_time_sens

        core = self._model._core
        species = list(core.species_names)
        ic_species = [species.index(n) for n in self._sensitivity_ic if n in species]
        names = list(param_names or ())
        if not names and not ic_species:
            return
        # What the pass lists goes by the parameter values, by which derived
        # parameters follow their expressions, and by the columns and the
        # window, and not by the code in hand. A batch of one row in a loop
        # made the pass each time, at half the cost of the row on a model
        # with many conditions.
        key = (
            tuple(names),
            tuple(ic_species),
            float(t_span[0]),
            float(t_span[1]),
            tuple(float(core.get_param(name)) for name in core.param_names),
            tuple(bool(x) for x in core.param_is_expression),
        )
        if key == self._conditions_synced_for:
            return
        found: list[str] = []
        try:
            compute_switch_time_sens(
                core,
                names,
                float(t_span[0]),
                float(t_span[1]),
                has_analytic_sens_rhs=True,
                ic_species=ic_species,
                declared=self._model._declared_ic_sens,
                uncompensated_out=found,
            )
        except Exception:  # noqa: BLE001 - the run's own pass says what it has to
            return
        if self._conditions_read_otherwise(core, found):
            self._rebuild_codegen_for_the_conditions()
        else:
            self._conditions_synced_for = key

    def _conditions_read_otherwise(self, core, found: list[str]) -> list[str]:
        """Those of *found*, the conditions a switch-time pass could not
        compensate, by which the analytic right-hand side is the wrong code for
        *core* as it is (issue #708).

        Not one the solver roots as a state switch. And none at all unless a
        rate law has a crossing nothing brackets: the pass reads every
        function, and the gate that decides what is built goes by the rate
        laws alone (issue #414). ``F := piecewise(1, time >= floor(P) + 0.5,
        0)``, reported and read by no reaction, is listed by the pass at every
        run and has no bearing on the build.
        """
        from bngsim._switch_sensitivity import (
            model_uncompensated_crossing_reason,
            state_switch_residual,
        )

        unrooted = [atom for atom in found if not state_switch_residual(core, atom)]
        if not unrooted:
            return []
        kept = self._branch_scan_cache
        if kept is None:
            kept = self._branch_scan_cache = {}
        try:
            if model_uncompensated_crossing_reason(core, kept=kept) is None:
                return []
        except Exception:  # noqa: BLE001 - not read: taken to be read otherwise
            pass
        return unrooted

    def _refuse_sensitivity_ic_without_sens_rhs(self) -> None:
        """Refuse ``sensitivity_ic`` where the attached codegen has no analytic
        sensitivity RHS (issue #1124, item 7). Asked at construction, and again
        after :meth:`_build_codegen_again`, since a rebuild (issue #708) can
        decline what the first build had; otherwise the run reached the C++
        backstop with a message about the artifact, not the model."""
        if not self._sensitivity_ic or self._codegen_provides_sens_rhs():
            return
        reason = self.sens_rhs_decline_reason
        raise SensitivityUnsupportedError(
            "sensitivity_ic needs the analytic sensitivity RHS: CVODES' "
            "difference quotient has no parameter to perturb for an initial "
            "value. Codegen built this model but declined that RHS"
            + (f" ({str(reason).rstrip('.')})" if reason else "")
            + ", so the initial-value columns cannot be computed for this model."
        )

    def _build_codegen_again(self) -> None:
        """Drop the artifact and build one for the model as it is."""
        model = self._model
        built = self._codegen_attachment
        prev = (self._codegen_so_path, self._codegen_c_source, self._codegen_for_sens)
        self._codegen_so_path = ""
        self._codegen_c_source = ""
        self._codegen_attachment = None
        # The flag is what the build reads to decide what to emit, and a plain
        # Simulator built on this model since has cleared it.
        model._want_output_sens = True
        try:
            self._auto_codegen_for_sensitivity(jit_backend=_codegen_jit_backend())
        except Exception:
            # Left with nothing, the next run would find nothing to compare and
            # go on without compiled code. The old artifact goes back with what
            # it was built for, so the next run asks again and is refused again.
            self._codegen_so_path, self._codegen_c_source, self._codegen_for_sens = prev
            self._codegen_attachment = built
            self._codegen_artifact_changed()
            raise
        if self._codegen_watch_gate and self._codegen_provides_sens_rhs():
            # Back on the analytic right-hand side: nothing to watch for.
            self._codegen_watch_gate = False
            self._codegen_built_for(model)
        # The rebuilt artifact may have declined what the first build had.
        self._refuse_sensitivity_ic_without_sens_rhs()

    def _expression_sens_support(self) -> dict[str, str | None]:
        """Memoized ``{function_name: unsupported_reason_or_None}`` for GH #198
        expression output sensitivities, from the model's codegen analysis.

        Computed once per Simulator (the function bodies do not change across runs,
        so a fitting loop pays the sympy analysis a single time). A failure to
        analyze (e.g. a model that cannot expose ``codegen_data``) degrades to an
        empty map, so output_sensitivities still raises the generic empty-block
        error rather than crashing here.
        """
        # Kept with the attachment it was read for. A derived parameter that
        # cannot be differentiated makes an expression that reads it
        # unsupported while it is attached and not while it is pinned, and the
        # artifact can be replaced on that account by more than one route
        # (issue #708).
        #
        # And with the artifact (issue #1004): the map is the compiled code's
        # own, written beside it when it was built. The analysis behind it runs
        # under a wall-clock budget, so one made again here need not be cut
        # where the build's was, and would call a function supported that the
        # artifact holds NaN for. Read, a warm process does not pay for the
        # analysis either. The model whose own analysis the artifact was
        # emitted from answers from that, and an artifact with no note is
        # analysed as before.
        attached = (_attachment(self._model), self._codegen_so_path)
        kept = self._expr_sens_support_memo
        if kept is not None and kept[0] == attached:
            return kept[1]
        memo = None
        if self._codegen_so_path:
            try:
                names = list(self._model._core.function_names)
            except Exception:  # noqa: BLE001 - no names to hold the note to
                names = None
            memo = output_sens_support_of_artifact(self._model, self._codegen_so_path, names)
            unavailable = [name for name, reason in (memo or {}).items() if reason is not None]
            if memo is not None and unavailable:
                logger.info(
                    "The compiled code has no output sensitivity for %d of %d function(s) "
                    "(%s): %s",
                    len(unavailable),
                    len(memo),
                    ", ".join(unavailable[:5]),
                    memo[unavailable[0]],
                )
        if memo is None:
            try:
                from bngsim._codegen import output_sens_support

                memo = output_sens_support(self._model)
            except Exception:  # pragma: no cover - defensive; analysis is best-effort
                memo = {}
        self._expr_sens_support_memo = (attached, memo)
        return memo

    def _stamp(
        self,
        result: Result,
        *,
        seed: int | None = None,
        ic_seed: dict[str, dict[str, float]] | None = None,
        model: Model | None = None,
    ) -> Result:
        """Attach per-species V_c, stochastic seed and ∂x(0)/∂θ to *result*,
        and the notices of the code it ran on.

        *model* is the model the result was integrated on, when that is not this
        Simulator's: a batch row runs on its own clone, whose compartment sizes
        the row may have written, and every report remap below reads them
        (issue #743).
        """
        # Issue #2410: what was said while this Simulator was built is of each
        # run on what it built, and a run whose columns CVODES' difference
        # quotient carried says why. Each run's own notices follow, as the call
        # that collects them adds them.
        said = self._built_notices
        if result.has_sensitivities or result.has_sensitivities_ic:
            said = (*said, *self._sens_decline_notices())
        else:
            # What a build said of the sensitivity columns (a derivative it
            # left out, a budget it ran past) is not of a run that computed none.
            said = tuple(n for n in said if not n.code.startswith("sens."))
        _notices.attach(result, list(said))
        vf = self._get_volume_factors(model)
        if vf:
            result._species_volume_factors = vf
        if seed is not None:
            result._seed = seed
        if ic_seed is not None:
            result._ic_sensitivity_seed = ic_seed
        # The AR value column and its sensitivity row are the same quantity read
        # two ways, so both passes take the ONE resolved map (GH #221) — a second
        # place that recomputes `vdiv` is a place the two can drift apart, which
        # is exactly how the #170 writable-volume divisor went stale on one side.
        #
        # The derivative pass runs before the variable-volume passes, as the
        # steady state's does (issue #787). An assignment-rule amount in a
        # compartment whose size moves is reported as its rule over the live
        # size; the passes below rescale the value and apply the quotient rule
        # to whatever row the species has. Given the rule's row first, they
        # differentiate the reported value. Run after them, the pass had only
        # NaN to put there.
        ar_map, ar_blocked = self._ar_sensitivity_metadata(model)
        self._apply_ar_report_map(result, ar_map)
        self._write_ar_targets_back(result, ar_map, model)
        self._apply_ar_sensitivity_map(result, ar_map)
        self._apply_varvol_conc_map(result, model)
        self._apply_varvol_ar_conc_map(result, model)
        self._apply_varvol_target_amount_map(result, model)
        self._apply_varvol_event_resize_map(result, model)
        result._ar_sens_map = ar_map
        result._ar_sens_blocked = ar_blocked
        return result

    def _say_why_on_failure(
        self, exc: BngsimError, sensitivities: bool | None = None
    ) -> BngsimError:
        """Put on *exc*, the error of a run that failed, why the code its
        sensitivity columns ran on has no analytic sensitivity RHS, as
        :meth:`_stamp` puts it on the Result of a run that returns (issue
        #2410). On the error itself, not the call's notices: a batch's other
        rows may run on other code. *sensitivities* says whether the run had
        sensitivity columns; ``None``, as this Simulator's runs do. Returns
        *exc*."""
        if sensitivities is None:
            sensitivities = self._method == "ode" and bool(
                self._sensitivity_params or self._sensitivity_ic
            )
        if sensitivities:
            exc._add_notices([n.as_dict() for n in self._sens_decline_notices()])
        return exc

    # The maps besides _ar_report_map that the passes of _stamp read observable
    # or function columns through, to report a species (issue #2164). A pass
    # added there that reads them is named here too.
    _STAMP_VARVOL_MAPS = (
        "_varvol_conc_map",
        "_varvol_amount_map",
        "_varvol_ar_conc_map",
        "_varvol_ar_amount_map",
        "_varvol_target_amount_map",
        "_varvol_event_resize_map",
    )

    def _outputs_stamp_reads(self, model: Model | None = None) -> tuple[bool, bool]:
        """Whether :meth:`_stamp` reports a species of *model* from the run's
        observables, and whether from its functions: an assignment rule's
        species, from the rule's observable where the rule is linear in the
        species and its function otherwise, or one in a compartment whose size
        changes. A run asked for its species alone (``record="species"``)
        still evaluates those (issue #2164)."""
        model = self._model if model is None else model
        if any(getattr(model, name, None) for name in self._STAMP_VARVOL_MAPS):
            return True, True
        kinds = {entry[0] for entry in (getattr(model, "_ar_report_map", None) or {}).values()}
        return bool(kinds), bool(kinds - {"observable"})

    def _atol_asked(self, atol: AtolLike | None) -> Any:
        """The absolute tolerance a call was asked for, for its record (issue
        #1703): the call's ``atol=``, else the Simulator's
        :meth:`set_tolerances`, else ``None``, the default."""
        if isinstance(atol, _Ceiling):
            # A call's own resolved scalar, handed back to run() (a scan's
            # point); the call that resolved it records what it was asked.
            return float(atol.scalar)
        if isinstance(atol, _Recorded):
            return copy.deepcopy(atol.given)
        if atol is not None:
            return _record.atol_given(atol)
        if not self._atol_set:
            return None
        if self._atol_track is not None:
            return repr(self._atol_track)
        if self._atol_vec is not None:
            return [float(x) for x in self._atol_vec]
        if self._atol_exact:
            return repr(ExactAtol(self._atol))
        return float(self._atol)

    def _xml_source(self) -> dict[str, Any]:
        """The BNG-XML file a network-free run read, ``{"path", "sha256"}``,
        for the run's record (issue #1703): the model the engine ran, where
        the Model's own source is the network it was loaded from. Hashed once
        a Simulator, as the engine read it once."""
        held = self._xml_record
        if held is None:
            import hashlib

            path = os.path.abspath(os.fspath(self._xml_path)) if self._xml_path else None
            try:
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
            except OSError:
                digest = None
            held = {"path": path, "sha256": digest}
            self._xml_record = held
        return dict(held)

    @staticmethod
    def _jacobian_used(opts: Any, core: Any) -> str:
        """The Jacobian an ODE attempt made with *opts* on *core* used, as the
        engine chooses its callback (cvode_simulator.cpp): the analytical one
        where it was asked for (``"auto"`` or ``"analytical"``) and the model
        has it complete, else a difference quotient. Read off the attempt that
        returned, whose ``opts.jacobian`` a GH #176 retry set to ``"fd"``; not
        off :attr:`jacobian_strategy`, which speaks of the Simulator's own last
        run, not a row's (issues #1703, #1722)."""
        if opts.jacobian == "jax":
            return "jax"
        if opts.jacobian in ("auto", "analytical") and bool(
            getattr(core, "analytical_jacobian_complete", False)
        ):
            return "analytical"
        return "difference_quotient"

    def _record_run(
        self,
        result: Result,
        params: tuple[Any, Any],
        *,
        began: float,
        t_start: float,
        t_end: float,
        n_points: int,
        sample_times: Sequence[float] | None,
        timeout: float | None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        resolved: _ResolvedAtol | None = None,
        max_steps: int | None = None,
        max_step: float | None = None,
        steady_state: bool = False,
        steady_state_tol: float | None = None,
        carry_sensitivities: bool = False,
        start: str | None = None,
        jacobian: str | None = None,
        carry: Any = None,
        model: Model | None = None,
        concentrations_set: dict[str, float] | None = None,
        record: str = "all",
        max_sim_steps: int | None = None,
        stop_if: str | None = None,
        output_step_interval: int | None = None,
    ) -> None:
        """Leave on *result* what its record says of its run (issue #1703):
        what the call was asked and what it did, the parameter values it
        started with (*params*, from :func:`bngsim._record.parameter_values`
        before the run), and which code ran. *began* is the call's
        ``time.perf_counter()``. For an ODE run, *resolved* is the absolute
        tolerance the solver was given and *jacobian* the one its returned
        attempt used (:meth:`_jacobian_used`). *carry* is the event state the
        run started from, ``(core.event_carry(), core.ssa_counts_stored)``, and
        *model* the one it
        ran, where that is not this Simulator's own (a batch row's clone).
        *concentrations_set* is :meth:`Model._start_set` of the run's start
        (issue #2014)."""
        ode = self._method == "ode"
        sens = bool(self._sensitivity_params or self._sensitivity_ic)
        info, values = params
        timed = ode and resolved is not None
        if timed:
            # The solver's own list, shared, not copied: a run_until loop reuses
            # one, and nothing writes into one once it is made.
            result._run_atol = resolved.vector  # type: ignore[union-attr]
        ssa = self._method in ("ssa", "psa")
        result._run_info = _record.RunCapture(
            method=self._method,
            requested_method=self._requested_method,
            t_start=t_start,
            t_end=t_end,
            n_points=n_points,
            sample_times=sample_times,
            start=start,
            rtol=rtol if ode else None,
            atol_given=self._atol_asked(atol) if timed else None,
            atol_scalar=resolved.scalar if timed else None,  # type: ignore[union-attr]
            atol_decades=resolved.decades if timed else None,  # type: ignore[union-attr]
            max_steps=max_steps if ode else None,
            max_step=max_step if ode else None,
            steady_state=steady_state,
            steady_state_tol=steady_state_tol if steady_state and steady_state_tol else None,
            carry_sensitivities=carry_sensitivities,
            sensitivity_params=tuple(self._sensitivity_params) if ode and sens else (),
            sensitivity_ic=tuple(self._sensitivity_ic) if ode and sens else (),
            sensitivity_method=self._sensitivity_method if ode and sens else None,
            poplevel=self._poplevel if self._method == "psa" else None,
            stop_conditions=(
                tuple(sc.record_name() for sc in self._stop_conditions)
                if self._stop_conditions
                else ()
            ),
            xml=self._xml_source() if self._method in ("nfsim", "rulemonkey") else None,
            timeout=timeout or None,
            wall_time_s=time.perf_counter() - began,
            rhs=(
                ("interpreted" if self.codegen_backend == "exprtk" else self.codegen_backend)
                if ode
                else None
            ),
            jacobian=jacobian if ode else None,
            jacobian_requested=self._jacobian if ode else None,
            jacobian_retried=(
                _notices.seen("jacobian.difference_quotient_retry") if ode else None
            ),
            linear_solver=result._solver_stats.get("linear_solver") if ode else None,
            linear_solver_requested=(
                (
                    "dense"
                    if self._force_dense_linear_solver
                    else "sparse"
                    if self._force_sparse_linear_solver
                    else "auto"
                )
                if ode
                else None
            ),
            klu_ordering=(
                dict(enumerate(KLU_ORDERINGS)).get(result._solver_stats.get("klu_ordering", -1))
                if ode
                else None
            ),
            klu_ordering_requested=(self._klu_ordering or None) if ode else None,
            sensitivity_rhs=(
                ("analytic" if self._codegen_provides_sens_rhs() else "difference_quotient")
                if ode and sens
                else None
            ),
            propensities=result._ssa_diagnostics.get("propensity_backend") if ssa else None,
            start_carry=carry,
            concentrations_set=concentrations_set,
            declared_ic_sensitivity=bool(
                ode and sens and (self._model if model is None else model)._declared_ic_sens
            ),
            codegen_requested=self._codegen,
            strict_ssa=self._strict_ssa,
            reaction_stats=self._reaction_stats,
            attachment=_record.attachment(self._model if model is None else model),
            record=record,
            switches=self._SWITCHES,
            max_sim_steps=max_sim_steps if ssa else None,
            stop_if=stop_if if ssa else None,
            output_step_interval=output_step_interval if ssa else None,
        )
        result._run_params = (info.param_names, values)
        result._model_info = info

    def _ar_sensitivity_metadata(
        self, model: Model | None = None
    ) -> tuple[dict[str, tuple[str, str, float, str]], frozenset[str]]:
        """AR-species output-sensitivity redirect map + blocked set (GH #205).

        The redirect map is the same ``_ar_report_map`` the value path uses to
        overwrite a frozen AssignmentRule-target species column with its rule's
        live value: ``species_name → (kind, src, vdiv, vdiv_param)``, where
        ``vdiv_param`` names the writable compartment size ``vdiv`` is read from
        (``""`` where it is a fixed number, issue #724), and ``kind`` is
        ``"observable"`` (linear-on-species rule, GH #197) or ``"expression"``
        (everything else, GH #198). ``Result.output_sensitivities`` redirects a
        ``species:<ar>`` selector through it so the derivative follows the
        assignment expression rather than the raw frozen-state ``yS``.

        The blocked set is AR species whose reported value *also* carries a
        time-varying volume rescale (``_varvol_conc_map`` / ``_varvol_ar_conc_map``,
        GH #85/#87, and ``_varvol_event_resize_map``, whose amounts are reported
        over the live size since issue #1368; left out, ``species:T`` for ``T :=
        3*X`` read -110 for -55 after an event doubled the size). The redirect
        scales only by the constant ``vdiv``, so a
        ``species:<ar>`` selector for one of them reads the species' own row of
        ``Result.sensitivities`` instead, which the variable-volume passes have
        put through the quotient rule (issue #787), and is refused by name where
        that row is NaN. Both are empty for .net and non-AR models (no redirect).

        The ``vdiv`` carried here is **resolved live** (:meth:`_ar_report_vdiv`),
        not the load-time number baked into ``_ar_report_map``. A ``Result`` has
        no model to resolve it against, so leaving the raw entry made
        ``output_sensitivities`` divide by a stale volume the moment a writable
        compartment size was written (#170): with ``set_param("C", 3.0)`` on a
        V=1 load, the value column divided by 3 and the selector's derivative did
        not, putting the two out by exactly that factor.
        """
        model = model or self._model
        amap = getattr(model, "_ar_report_map", None) or {}
        if not amap:
            return {}, frozenset()
        vc = getattr(model, "_varvol_conc_map", None) or {}
        vac = getattr(model, "_varvol_ar_conc_map", None) or {}
        ver = getattr(model, "_varvol_event_resize_map", None) or {}
        blocked = frozenset(name for name in amap if name in vc or name in vac or name in ver)
        resolved = {
            name: (
                entry[0],
                entry[1],
                self._ar_report_vdiv(entry, model),
                str(entry[3]) if len(entry) > 3 and entry[3] else "",
            )
            for name, entry in amap.items()
        }
        return resolved, blocked

    def _apply_ar_report_map(
        self, result: Result, amap: dict[str, tuple[str, str, float, str]]
    ) -> None:
        """Report AssignmentRule-target species at their live rule value.

        An AR-target species is emitted ``fixed`` (the loader zeroes its ODE
        derivative), so the integrator leaves the species column frozen at its
        initial value. The rule's true time-varying value — what RR reports by
        re-evaluating the rule each step — is carried under the same bare name
        as an observable (linear-on-species rules) or an expression/function
        (everything else). Overwrite the frozen species column with that live
        column. No-op for .net and non-AR models (empty map).

        *amap* is the vdiv-resolved map from :meth:`_ar_sensitivity_metadata`;
        :meth:`_apply_ar_sensitivity_map` differentiates exactly what this pass
        writes, from the same map.
        """
        if not amap:
            return
        species_names = result._species_names
        if not species_names:
            return
        # Only the 2D (n_times, n_species) layout is column-addressable here.
        # Every stacked result is stacked from rows already stamped, one by one
        # (issues #698, #743), so a 3-D one has nothing left to remap.
        if result._species.ndim != 2:
            return
        sp_idx = {n: i for i, n in enumerate(species_names)}
        obs_idx = {n: i for i, n in enumerate(result._observable_names)}
        expr_idx = {n: i for i, n in enumerate(result._expression_names)}
        # Copy once so we never mutate a buffer aliasing C++-owned memory.
        sp = np.array(result._species, dtype=np.float64, copy=True)
        changed = False
        for name, (kind, src, vdiv, _vdiv_param) in amap.items():
            j = sp_idx.get(name)
            if j is None:
                continue
            col = None
            if kind == "observable" and src in obs_idx:
                col = result._observables[:, obs_idx[src]]
            elif kind == "expression" and src in expr_idx:
                col = result._expressions[:, expr_idx[src]]
            if col is None:
                continue
            sp[:, j] = col / vdiv if vdiv != 1.0 else col
            changed = True
        if changed:
            result._species = sp

    def _refuse_unknown_carried_rows(self, seed: Any, what: str) -> None:
        """Raise where the carried ``dx/dθ`` *seed* holds a species' row the model
        could not know (issue #2194); *what* names the call that would start
        from it.

        :meth:`Model.set_concentration` on a state a sensitivity run advanced
        replaces the written species' row of the carried seed. It is handed a
        number, which may be a dose, whose row is 0, a value computed from a
        differentiated parameter, or one computed from the carried state, such
        as an increment, whose row is the carried one. The core marks the row
        unknown (NaN) rather than pick one: a 0 there turned
        ``set_concentration(name, get_concentration(name) + 5)`` into a wrong
        derivative with no word.
        """
        seed = np.asarray(seed, dtype=np.float64)
        if seed.ndim != 2 or seed.shape[1] == 0:
            return
        unknown = np.flatnonzero(np.isnan(seed).all(axis=1))
        if unknown.size == 0:
            return
        names = [self._model.species_names[i] for i in unknown]
        listed = ", ".join(repr(n) for n in names)
        first = names[0]
        raise UsageError(
            f"{what}, but the carried dx/dθ row of {listed} is not known (NaN), as "
            "set_concentration() leaves the row of a species it writes after a "
            "sensitivity run. The value written is a number: a dose has the row 0, "
            "but a value computed from a parameter or from the carried state, such "
            "as an increment, has another, and the write cannot tell them apart. "
            "Use Model.add_concentration() for an increment, which keeps the carried "
            "row. Otherwise give the row after the write, with "
            f"Model.declare_ic_sensitivity({{{first!r}: {{}}}}) for a dose, or with "
            "the value's derivatives for one computed from a differentiated "
            "parameter."
        )

    def _write_ar_targets_back(
        self, result: Result, amap: dict[str, tuple[str, str, float, str]], model: Model | None
    ) -> None:
        """Leave each AssignmentRule-target species in the model at the value
        the run reports for it at its last row (issue #1505's twin, #1510).

        The target is a ``fixed`` slot the integrator does not move, and only
        the report (:meth:`_apply_ar_report_map`) reads the rule. A rule linear
        in species is read as an observable, which nothing copies back into the
        slot, and an SSA run copies back neither kind. So after a run,
        ``Model.get_concentration``, ``get_state`` and ``ReactionKernel`` read
        the slot's t=0 value: ``S := 2*A`` read 20 for 2.706706.

        The value is the report's, in the model's storage convention (it runs
        before the variable-volume passes). The slot is inert, read by no rate
        law and no event, so the write moves no dynamics. It goes through the
        core's ``set_concentration``, which also rewrites the slot's row of a
        pending carry-over sensitivity seed, so the carry-over state is put back
        around it: a write the model did not ask for must not end or change a
        pre-equilibration.
        """
        if not amap or result._species.ndim != 2 or result._species.shape[0] == 0:
            return
        core = (self._model if model is None else model)._core
        last = result._species[-1]
        idx = {n: i for i, n in enumerate(result._species_names)}
        writes = [(name, float(last[idx[name]])) for name in amap if name in idx]
        if not writes:
            return
        snapshot = self._capture_carryover_state(core)
        try:
            for name, value in writes:
                # The rule's own value: not the write of a new one that
                # set_concentration refuses for these species.
                core.set_concentration(name, value, rule_value=True)
        finally:
            self._restore_carryover_state(snapshot, core)

    def _ar_report_vdiv(self, entry: tuple, model: Model | None = None) -> float:
        """The ``vdiv`` an ``_ar_report_map`` entry reports its rule's value through.

        ``entry`` is ``(kind, src, vdiv[, vdiv_param])``. ``vdiv`` (GH #75) is
        ``V_c(target)`` when the AR target is an hOSU=true V≠1 species — the
        rule's observable / expression yields the target's *amount*, and bngsim
        reports stored concentration = amount / V_c(target). 1.0 for V=1 /
        hOSU=false / legacy 2-tuples ⇒ no-op (byte-identical reporting).

        (#170) A *writable* compartment size is read live rather than taken from
        the load-time value baked into the map, so the rescale follows a
        ``set_param`` on the volume; an empty/absent name means the static value.

        Called once per time course, by :meth:`_ar_sensitivity_metadata`, whose
        resolved map both the value pass (:meth:`_apply_ar_report_map`) and the
        derivative pass (:meth:`_apply_ar_sensitivity_map`) then read, so that
        the two cannot drift; the two steady-state passes each call it on the
        same model state.
        """
        vdiv = entry[2] if len(entry) > 2 else 1.0
        if len(entry) > 3 and entry[3]:
            # Fall back to the load-time value if the name does not resolve.
            with contextlib.suppress(Exception):
                vdiv = float((model or self._model).get_param(entry[3]))
        return float(vdiv)

    def _apply_ar_sensitivity_map(
        self,
        result: Result,
        amap: dict[str, tuple[str, str, float, str]],
    ) -> None:
        """Differentiate the value :meth:`_apply_ar_report_map` reported (GH #221).

        The value pass above overwrites an AssignmentRule-target species' column
        with the rule's live value, but the forward-sensitivity tensor is written
        by the integrator and still holds the ``yS`` of the *frozen* state slot —
        identically zero, since the loader emits that slot ``fixed`` (its ODE and
        therefore its variational RHS are both 0). The tensor and the value column
        then describe different quantities, and the zero is silent:
        :meth:`Result.gradient` / :meth:`Result.sse_gradient` contract ``dL/dY``
        built from :attr:`Result.species` against :attr:`Result.sensitivities`
        row-for-row, so a fit scoring an assignment-rule species (``IRS_total``,
        ``InR_active`` — the *reported* quantities of an SBML model, which is what
        assignment rules are for) reads a flat objective rather than a missing
        term.

        An assignment rule is a function of integrated state, so the row is a
        chain rule away, and the run already computes it: the rule's observable
        (linear-on-species, GH #197) or expression (everything else, GH #198)
        block — the exact source ``Result.output_sensitivities("species:<ar>")``
        redirects a selector through (GH #205). Copy that row in, divided by the
        same ``vdiv`` the value pass used.

        The invariant is **fill the derivative exactly where the value pass
        filled the value**: a species whose rule source is not reported keeps its
        frozen value, and the raw ``yS`` is then already that value's derivative.
        Where the value *was* remapped but the derivative cannot be honoured, the
        row ends up ``NaN`` rather than at a structural zero nobody can tell from
        a measurement — the one outcome GH #221 rules out — and the species is
        recorded in ``Result.ar_sensitivity_refused`` and named in a warning.
        Two cases: a source block that was never computed for this run; and —
        the common one on the corpus — a source row that is itself ``NaN``
        because codegen declined that expression's own output sensitivity
        (GH #198).

        A species whose reported value also carries a time-varying volume
        rescale (GH #85/#87) is filled here like any other, with the row of its
        rule over ``vdiv``, the load-time size: that is the derivative of the
        column this pass writes. The variable-volume passes run next, rescale
        the column to the rule over the live size, and put the row through the
        quotient rule with the size's own row (issue #787). Where the size has
        no row, they refuse it there. Such a species was refused here instead,
        and its row was NaN wherever the size moved: ``T := 2*P`` in
        ``C := 1 + P`` had no row, where d[T]/dkp at t = 1 is 0.4988.

        The value pass writes ``rule/V`` where the species is an amount in a
        compartment whose size ``V`` is a writable parameter, so in that size's
        own column the row has a second term, ``−(rule/V)/V``, the reported
        value over the size (issue #724). The copy alone left it out: for
        ``T := 3·A`` in a compartment of size 2 the column of the size came back
        0 at every time, for ``−300·e^(−kt)/4``. It is subtracted here, on the
        parameter axis; the size does not move with an initial condition. The
        species column read for it is the one the value pass wrote: a
        compartment whose size is a parameter is not one of the variable-volume
        ones the later passes rescale. (A size that a parameter sets, issue
        #696, is folded at load; lifted, it would bring a factor dV/dθ here.)

        Applies to both sensitivity axes (parameter and IC) and is a no-op for
        .net / non-AR models, for runs without sensitivities, and for a 3-D
        stack, whose rows were remapped before stacking.
        """
        if not amap:
            return
        species_names = result._species_names
        # Mirror the value pass's guards exactly: without them the value column
        # was not remapped either, so the raw yS row is already consistent.
        if not species_names or result._species.ndim != 2:
            return
        sp_idx = {n: i for i, n in enumerate(species_names)}
        obs_idx = {n: i for i, n in enumerate(result._observable_names)}
        expr_idx = {n: i for i, n in enumerate(result._expression_names)}
        axes = (
            ("_sensitivities", "_observable_sensitivities", "_expression_sensitivities"),
            ("_sensitivities_ic", "_observable_sensitivities_ic", "_expression_sensitivities_ic"),
        )
        refused: set[str] = set()
        for sp_attr, obs_attr, expr_attr in axes:
            block = getattr(result, sp_attr)
            if block.size == 0 or block.ndim != 3:
                continue
            obs_block = getattr(result, obs_attr)
            expr_block = getattr(result, expr_attr)
            out = np.array(block, dtype=np.float64, copy=True)
            changed = False
            for name, (kind, src, vdiv, vdiv_param) in amap.items():
                j = sp_idx.get(name)
                if j is None:
                    continue
                # Did the value pass remap this column? If not, leave the row:
                # the frozen value's derivative IS the raw yS already sitting there.
                if kind not in ("observable", "expression"):
                    continue
                src_idx = obs_idx if kind == "observable" else expr_idx
                if src not in src_idx:
                    continue
                src_block = obs_block if kind == "observable" else expr_block
                if src_block.size == 0 or src_block.ndim != 3:
                    out[:, j, :] = np.nan
                    refused.add(name)
                    changed = True
                    continue
                row = src_block[:, src_idx[src], :]
                out[:, j, :] = row / vdiv if vdiv != 1.0 else row
                if vdiv_param and sp_attr == "_sensitivities":
                    # d(rule/V)/dV = (d rule/dV)/V − (rule/V)/V: the species
                    # column holds rule/V already, from the value pass.
                    for c, column in enumerate(result._sensitivity_params):
                        if column == vdiv_param:
                            out[:, j, c] -= result._species[:, j] / vdiv
                changed = True
                # The second refusal, and the common one on the corpus: the source
                # row is ITSELF NaN because codegen declined that expression's
                # output sensitivity (an `if()` conditional, a table function, a
                # dependency on another declined function — GH #198 refuses rather
                # than guess). Copying it through is right; going unreported is
                # not, so classify by the row that landed rather than by cause —
                # ANY NaN entry, since one is enough to poison a contraction, and
                # a row NaN only at t=0 is a real case (BIOMD0000000829).
                if not np.isfinite(out[:, j, :]).all():
                    refused.add(name)
            if changed:
                setattr(result, sp_attr, out)
        if refused:
            result._ar_sens_refused = frozenset(refused) | result._ar_sens_refused
            _notices.warn(
                f"Assignment-rule species {sorted(refused)} have NaN or infinite entries "
                "in their Result.sensitivities row: the chain rule through the assignment "
                "is not available for them, because codegen declined the rule's own "
                "output sensitivity (codegen refuses an `if()` conditional or a table "
                "function rather than guess), because the run computed no output "
                "sensitivity for the rule (codegen built none for this model), or "
                "because the rule's own value is not finite there. "
                "NaN rather than 0.0 because a structural zero is indistinguishable "
                "from a measured one, and Result.gradient would read it as a flat "
                "objective. Only these rows are NaN; every other row is a "
                "normal derivative, and a loss that puts no weight on them still gets "
                "a gradient. Result.ar_sensitivity_refused lists them, and "
                "Result.output_sensitivities('species:<name>') raises with the "
                "specific reason.",
                code="sens.nan_rows",
                stacklevel=2,
            )

    def _apply_varvol_conc_map(self, result: Result, model: Model | None = None) -> None:
        """Report species in variable-volume compartments at amount/V_live(t).

        bngsim stores every species as ``amount / V_static`` (the compartment
        size at load, carried as ``volume_factor``). That equals the true
        concentration only while the compartment is static; for a species whose
        compartment is driven by a rate rule (or resized by an event) the live
        size V(t) diverges, so the reported concentration is stale by exactly
        ``V_static / V_live(t)``. The integrated amounts are already correct —
        the dynamics divide Functional rates by the live compartment symbol
        (GH #74) — so this rescales only the reported concentration column,
        reading V_live(t) from the compartment's own promoted-species column
        (``volume_factor`` 1.0, so its stored value *is* the live size).

        Records V_live(t) per rescaled species in ``result._varvol_amount_factor``,
        and the live-volume column index per diluted hOSU=false species in
        ``result._varvol_live_vol``, so :meth:`Result.as_roadrunner` can recover
        the amount (``conc * V_live``) for a bare-id selector instead of the now
        meaningless ``conc * V_static``. No-op for .net and static models (empty
        map) and for a 3-D stack, whose rows were remapped before stacking.
        GH #85.
        """
        model = model or self._model
        vmap = getattr(model, "_varvol_conc_map", None)
        amap = getattr(model, "_varvol_amount_map", None)
        if not vmap and not amap:
            return
        species_names = result._species_names
        if not species_names or result._species.ndim != 2:
            return
        sp_idx = {n: i for i, n in enumerate(species_names)}
        vf = self._get_volume_factors(model)
        # SSA/PSA preserve molecule counts across a volume change (the ODE
        # dilution / event concentration-rescale are ``ode_only`` and skipped),
        # so a stochastic result stores ``amount/V_static`` where the ODE result
        # stores the live ``amount/V_live`` for the same species. The reporting
        # rescale below is therefore method-dependent. GH #131.
        stochastic = self._method in ("ssa", "psa")
        # Copy once so we never mutate a buffer aliasing C++-owned memory.
        sp = np.array(result._species, dtype=np.float64, copy=True)
        live_vol: dict[int, int] = {}
        amount_factor: dict[int, np.ndarray] = {}
        changed = False
        rescaled: list[tuple[str, int, np.ndarray, np.ndarray, str, int]] = []

        # hOSU=true species in a rate-rule compartment (vmap). Stored as
        # amount/V_static under BOTH methods, and reported at amount/V_live
        # under both: rescale the column in place (sp[:,j] *= V_static/V_live)
        # and record V_live(t) as the amount factor, so as_roadrunner recovers
        # the amount as conc·V_live. SSA used to keep the stored
        # count/V_static in Result.species and the factor for the [S] selector
        # alone (GH #131), so Result.species was stale by V_static/V_live
        # under SSA where ODE's was live (issue #1368). The stored value, whose
        # V_static multiple is the molecule count, is Result.state.
        for s_name, c_name in (vmap or {}).items():
            j = sp_idx.get(s_name)
            k = sp_idx.get(c_name)
            # k missing ⇒ the compartment column is unreported (e.g. an
            # event-promoted compartment hidden per GH #71); without V_live(t)
            # we cannot rescale, so leave the stale amount/V_static rather than
            # guess. j missing ⇒ unreported species. Either way, skip.
            if j is None or k is None:
                continue
            v_static = vf[j] if j < len(vf) else 1.0
            v_live = sp[:, k]
            # V_live(0) == V_static, so factor(0) == 1 and t0 reporting is
            # unchanged.
            factor, amount_factor[j] = self._live_size_factors(v_live, v_static)
            sp[:, j] = sp[:, j] * factor
            rescaled.append((s_name, j, factor, np.array(v_live, copy=True), "species", k))
            changed = True

        # GH #86: hOSU=false species in a rate-rule compartment.
        #
        # Under ODE the #86 dilution term ``-[S]·V̇/V`` is integrated, so the
        # stored concentration is already the live ``amount/V_live(t)``; the
        # column is correct and only the bare-id amount selector needs the
        # live-volume column (``conc·V_live``, not the stale ``conc·V_static``).
        #
        # Under SSA/PSA that dilution reaction is ``ode_only`` and skipped (the
        # molecule count is conserved by construction; the live volume's effect
        # on propensities is carried by the engine's ``(V_static/V_live)^…``
        # correction). The stored value therefore stays ``amount/V_static`` —
        # exactly the hOSU=true (vmap) situation above — so it is rescaled the
        # same way, to the amount/V_live ODE stores (GH #131 finding 1; in
        # Result.species too since issue #1368).
        for s_name, c_name in (amap or {}).items():
            j = sp_idx.get(s_name)
            k = sp_idx.get(c_name)
            if j is None or k is None:
                continue
            if stochastic:
                v_static = vf[j] if j < len(vf) else 1.0
                factor, amount_factor[j] = self._live_size_factors(sp[:, k], v_static)
                sp[:, j] = sp[:, j] * factor
            else:
                live_vol[j] = k
            changed = True

        if changed:
            result._species = sp
            if live_vol:
                result._varvol_live_vol = live_vol
            if amount_factor:
                result._varvol_amount_factor = amount_factor
        self._rescale_varvol_sensitivity_rows(result, rescaled)

    @staticmethod
    def _live_size_factors(v_live: np.ndarray, v_static: float) -> tuple[np.ndarray, np.ndarray]:
        """``(V_static/V_live, amount factor)`` for a column the variable-volume
        passes rescale from the stored ``amount/V_static`` to ``amount/V_live``.

        The column is multiplied by the first, and the bare-id amount of
        :meth:`Result.as_roadrunner` is the column times the second. A sample
        where the size is 0 (physically impossible) is guarded rather than
        made inf/nan: the column stays ``amount/V_static`` there, so the amount
        is it times ``V_static``, not 0. A conserved 5 in ``c' = -1`` from 2
        read [5, 5, 0, 5] at t = 0, 1, 2, 3, as it did in an assignment-rule
        compartment until #728's review. Every pass that rescales such a
        column reads both from here, under every method since issue #1368.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(v_live != 0.0, v_static / v_live, 1.0)
        return factor, np.where(v_live != 0.0, v_live, v_static)

    def _rescale_varvol_sensitivity_rows(
        self,
        result: Result,
        rescaled: list[tuple[str, int, np.ndarray, np.ndarray, str, int]],
    ) -> None:
        """Differentiate the value the variable-volume passes reported (issue #742).

        Those passes multiply the column of an amount-valued species in a
        compartment that a rate rule or an assignment rule resizes by
        ``V_static/V_live(t)``, so that it reads ``amount/V_live``. The
        sensitivity row was left as the integrator wrote it, the derivative of
        the stored ``amount/V_static``: too large by ``V_live/V_static``, and
        with no share of the volume's own derivative, so an exact 0 in the
        column of a parameter that only moves the volume. With ``V' = g`` and
        ``X ->`` at ``k*X`` from an amount of 2, dX/dk at t = 4 came back
        -5.3626 for -1.7875 and dX/dg 0 for -0.5958, with nothing said.

        The row of the reported ``C = y*V_static/V_live`` is the quotient rule,
        ``(V_static/V_live)*dy - (C/V_live)*dV_live``. ``dV_live`` is the row
        of the compartment's own species where a rate rule moves it, and of
        its rule's expression where an assignment rule sets it. Where that
        expression's row is not available (the run computed none, or codegen
        declined it, GH #198) the species' row is NaN, as an assignment-rule
        species' is (GH #221), and it is named in
        ``Result.ar_sensitivity_refused`` and in a warning.

        *rescaled* is ``(species, column, V_static/V_live, V_live, kind,
        index)`` for each column a pass rescaled, with *kind* ``"species"``,
        ``"expression"`` or ``"observable"`` (an event-promoted compartment,
        issue #1368) for where the live volume is read. A species an
        assignment rule sets as well comes here with its rule's row, from
        :meth:`_apply_ar_sensitivity_map`, and the same quotient rule gives the
        row of its rule over the live size (issue #787); a row that pass has
        already refused stays NaN and is not named a second time. Both
        sensitivity axes, parameter and initial condition.
        """
        if not rescaled:
            return
        refused: set[str] = set()
        for sp_attr, expr_attr, obs_attr in (
            ("_sensitivities", "_expression_sensitivities", "_observable_sensitivities"),
            ("_sensitivities_ic", "_expression_sensitivities_ic", "_observable_sensitivities_ic"),
        ):
            block = getattr(result, sp_attr)
            if block.size == 0 or block.ndim != 3:
                continue
            expr_block = getattr(result, expr_attr)
            obs_block = getattr(result, obs_attr)
            out = np.array(block, dtype=np.float64, copy=True)
            for name, j, factor, v_live, kind, k in rescaled:
                if kind == "species":
                    dv = block[:, k, :]
                elif kind == "observable" and (
                    obs_block.ndim == 3
                    and obs_block.shape[1] > k
                    and obs_block.shape[2:] == block.shape[2:]
                ):
                    # An event-promoted compartment, read from its observable
                    # (issue #1368).
                    dv = obs_block[:, k, :]
                elif kind != "observable" and (
                    expr_block.ndim == 3
                    and expr_block.shape[1] > k
                    and expr_block.shape[2:] == block.shape[2:]
                ):
                    dv = expr_block[:, k, :]
                else:
                    out[:, j, :] = np.nan
                    if name not in result._ar_sens_refused:
                        refused.add(name)
                    continue
                if not dv.any() and (factor == 1.0).all():
                    continue  # a size that does not move, in these columns or at all
                with np.errstate(divide="ignore", invalid="ignore"):
                    share = np.where(v_live != 0.0, result._species[:, j] / v_live, 0.0)
                out[:, j, :] = factor[:, None] * block[:, j, :] - share[:, None] * dv
                if not np.isfinite(out[:, j, :]).all() and name not in result._ar_sens_refused:
                    refused.add(name)
            setattr(result, sp_attr, out)
        if refused:
            result._ar_sens_refused = frozenset(refused) | result._ar_sens_refused
            _notices.warn(
                f"Species {sorted(refused)} have NaN or infinite entries in their "
                "Result.sensitivities row. Each is an amount reported as a concentration in "
                "a compartment whose size changes, so its row needs the derivative of that "
                "size, and that is not available or not finite: for a size an assignment "
                "rule sets, the run computed no output sensitivity for the rule's "
                "expression, or codegen declined it. NaN rather than the "
                "derivative of the stored amount, which is what the row held before. "
                "Result.ar_sensitivity_refused lists them.",
                code="sens.nan_rows",
                stacklevel=2,
            )

    def _apply_varvol_ar_conc_map(self, result: Result, model: Model | None = None) -> None:
        """Report species in ASSIGNMENT-RULE compartments at amount/V_live(t).

        Companion to :meth:`_apply_varvol_conc_map` for compartments whose size
        is set by an assignment rule (e.g. ``tV := mV + dV``) rather than a rate
        rule. After the AR-report and rate-rule-varvol passes, every amount-valued
        species in such a compartment holds ``amount / V_static`` (a plain species
        stores that directly; an AR-target species was set to it by
        :meth:`_apply_ar_report_map` via ``vdiv = V_static``). The true reported
        concentration is ``amount / V_live(t)``, so rescale uniformly by
        ``V_static / V_live(t)``.

        Unlike the rate-rule map, the live volume is NOT a promoted-species
        column — an AR compartment has no ODE state. It is read from the
        compartment's own assignment-rule **expression** column (the loader emits
        a function named after the compartment). No-op for .net and models without
        an assignment-rule compartment (empty map), and for a 3-D stack, whose
        rows were remapped before stacking. GH #87.
        """
        model = model or self._model
        amap = getattr(model, "_varvol_ar_conc_map", None)
        # (#234) hOSU=false counterpart: a diluted species' stored column is already
        # amount/V_live, so only its bare-id amount selector needs V_live (read from
        # the AR expression column) — no column rescale. Handled in the same pass.
        amount_map = getattr(model, "_varvol_ar_amount_map", None)
        if not amap and not amount_map:
            return
        species_names = result._species_names
        if not species_names or result._species.ndim != 2:
            return
        expr_names = result._expression_names
        if not expr_names:
            return
        sp_idx = {n: i for i, n in enumerate(species_names)}
        expr_idx = {n: i for i, n in enumerate(expr_names)}
        # Copy once so we never mutate a buffer aliasing C++-owned memory.
        sp = np.array(result._species, dtype=np.float64, copy=True)
        changed = False
        rescaled: list[tuple[str, int, np.ndarray, np.ndarray, str, int]] = []
        # The column now holds amount/V_live, so the bare-id amount is it times
        # V_live; left to the volume factor it was amount·V_static/V_live, and a
        # conserved amount of 5 in c := 2 + time read 0.83 at t = 10 (issue
        # #728), under SSA as under ODE, since this pass rescales both.
        live_amount: dict[int, np.ndarray] = {}
        for s_name, (comp_name, v_static) in (amap or {}).items():
            j = sp_idx.get(s_name)
            k = expr_idx.get(comp_name)
            # k missing ⇒ the compartment's AR expression is unreported; without
            # V_live(t) we cannot rescale, so leave the stale amount/V_static.
            if j is None or k is None:
                continue
            v_live = result._expressions[:, k]
            # V_live(0) == V_static ⇒ factor(0) == 1, so t0 reporting is
            # unchanged.
            factor, live_amount[j] = self._live_size_factors(v_live, v_static)
            sp[:, j] = sp[:, j] * factor
            changed = True
            rescaled.append((s_name, j, factor, np.array(v_live, copy=True), "expression", k))
        if changed:
            result._species = sp
            amount_factor = result._varvol_amount_factor or {}
            amount_factor.update(live_amount)
            result._varvol_amount_factor = amount_factor
        self._rescale_varvol_sensitivity_rows(result, rescaled)

        # (#234) Record V_live(t) per diluted hOSU=false species so as_roadrunner's
        # bare-id amount selector reports conc·V_live(t), not the stale conc·V_static
        # the volume factor would give. Under ODE the concentration column is left
        # untouched: the dilution term made it live.
        if amount_map:
            amount_factor = result._varvol_amount_factor or {}
            # Under SSA/PSA the dilution term is ODE-only, so the stored value stays
            # the conserved amount/V_static (issue #741). It is rescaled to
            # amount/V_live as the rate-rule and event passes rescale theirs: it
            # kept the stored value in Result.species and corrected [S] alone, so
            # S = 10 in c := 2 + time read 10 throughout under SSA, for 10, 6.67,
            # 5, 4 (issue #1368). (A species a reaction or rule touches is refused
            # under SSA; this is one only an output reads.)
            stochastic = self._method in ("ssa", "psa")
            vf = self._get_volume_factors(model) if stochastic else []
            recorded = False
            for s_name, comp_name in amount_map.items():
                j = sp_idx.get(s_name)
                k = expr_idx.get(comp_name)
                if j is None or k is None:
                    continue
                v_live = result._expressions[:, k]
                if stochastic:
                    v_static = vf[j] if j < len(vf) else 1.0
                    factor, amount_factor[j] = self._live_size_factors(v_live, v_static)
                    sp[:, j] = sp[:, j] * factor
                else:
                    amount_factor[j] = v_live
                recorded = True
            if recorded:
                result._varvol_amount_factor = amount_factor
                if stochastic:
                    result._species = sp

    def _apply_varvol_target_amount_map(self, result: Result, model: Model | None = None) -> None:
        """Record V_live(t) for a rule-target concentration species (issue #728).

        A concentration species that a rate rule or an assignment rule sets, in a
        compartment a rate rule, an assignment rule or an event sizes, holds its
        rule's concentration under every method: nothing about it is a count. Its
        amount is that times V_live(t), and :meth:`Result.as_roadrunner` read the
        static volume factor instead (01198: S1 = 0.2 for 0.28). The live size is
        read from the compartment's promoted-species column, its expression column
        or, for an event-resized compartment, which is hidden from the species
        output (GH #71), its observable column, as the loader's map says. The
        column itself is left as it is. No-op with no such species, and for a 3-D
        stack.
        """
        model = model or self._model
        tmap = getattr(model, "_varvol_target_amount_map", None)
        if not tmap:
            return
        species_names = result._species_names
        if not species_names or result._species.ndim != 2:
            return
        sp_idx = {n: i for i, n in enumerate(species_names)}
        expr_idx = {n: i for i, n in enumerate(result._expression_names or [])}
        obs_idx = {n: i for i, n in enumerate(result._observable_names or [])}
        amount_factor = result._varvol_amount_factor or {}
        for s_name, (kind, c_name) in tmap.items():
            j = sp_idx.get(s_name)
            if j is None:
                continue
            if kind == "species":
                k = sp_idx.get(c_name)
                v_live = result._species[:, k] if k is not None else None
            elif kind == "observable":
                k = obs_idx.get(c_name)
                v_live = result._observables[:, k] if k is not None else None
            else:
                k = expr_idx.get(c_name)
                v_live = result._expressions[:, k] if k is not None else None
            if v_live is not None:
                amount_factor[j] = np.array(v_live, dtype=np.float64, copy=True)
        if amount_factor:
            result._varvol_amount_factor = amount_factor

    def _apply_varvol_event_resize_map(self, result: Result, model: Model | None = None) -> None:
        """Report species in EVENT-RESIZED compartments at amount/V_live(t).

        An event assignment changes a compartment's size discretely. The right
        report-time correction depends on hOSU and method, because the raw column
        holds different things (RoadRunner reports ``[X]`` = amount/V_live and the
        bare ``X`` = amount for every species):

          * hOSU=true, BOTH methods — raw is ``amount/V_static`` (the amount is
            conserved across the resize; the injected ``V_old/V_new`` rescale only
            touches hOSU=false concentration columns). It is stale by
            ``V_static/V_live`` → rescale the column to ``amount/V_live`` and
            record ``V_live`` as the amount factor, as the rate-rule pass does,
            with the sensitivity row by the quotient rule.
          * hOSU=false, SSA/PSA — that injected rescale is ``ode_only`` and skipped
            to preserve counts, so raw is again ``amount/V_static``: the same
            rescale.
          * hOSU=false, ODE — the rescale ran, so raw is the live ``amount/V_live``
            and ``[X]`` is already correct, but the bare ``X`` amount must be
            ``raw·V_live`` (RoadRunner's amount), NOT the ``raw·V_static`` the
            volume factor gives → record a live-volume amount factor.

        A hOSU=false species a rule sets is not in this map: it is no count, its
        rescale runs under SSA too, and :meth:`_apply_varvol_target_amount_map`
        records its amount factor under every method.

        The event-promoted compartment is hidden from species output (GH #71) but
        is emitted as a same-named OBSERVABLE, so V_live(t) is read from there.
        The first two rescale :attr:`Result.species` itself, which they used to
        leave at the stored ``amount/V_static`` and correct only for ``[X]``:
        under SSA a hOSU=false species read twice its ODE value after a resize
        that doubled its compartment (issue #1368). :attr:`Result.state` keeps
        the stored value. No-op for .net / static /
        event-resize-free models (empty map) and for a 3-D stack, whose rows were
        remapped before stacking. GH #131.
        """
        emap = getattr(model or self._model, "_varvol_event_resize_map", None)
        if not emap:
            return
        species_names = result._species_names
        if not species_names or result._species.ndim != 2:
            return
        obs_names = result._observable_names
        if not obs_names:
            return
        stochastic = self._method in ("ssa", "psa")
        sp_idx = {n: i for i, n in enumerate(species_names)}
        obs_idx = {n: i for i, n in enumerate(obs_names)}
        amount_factor = result._varvol_amount_factor or {}
        changed = False
        sp: np.ndarray | None = None
        rescaled: list[tuple[str, int, np.ndarray, np.ndarray, str, int]] = []
        for s_name, (comp_name, v_static, hosu) in emap.items():
            j = sp_idx.get(s_name)
            k = obs_idx.get(comp_name)
            # k missing ⇒ the compartment observable is unreported; without
            # V_live(t) leave the stale reporting rather than guess.
            if j is None or k is None:
                continue
            v_live = result._observables[:, k]
            # V_live(0) == V_static ⇒ factor(0) == 1, so t0 reporting is unchanged.
            if hosu or stochastic:
                if sp is None:
                    # Copy once so we never mutate a buffer aliasing C++-owned memory.
                    sp = np.array(result._species, dtype=np.float64, copy=True)
                v_live = np.array(v_live, dtype=np.float64, copy=True)
                factor, amount_factor[j] = self._live_size_factors(v_live, v_static)
                sp[:, j] = sp[:, j] * factor
                rescaled.append((s_name, j, factor, v_live, "observable", k))
            else:
                amount_factor[j] = v_live
            changed = True
        if changed:
            if sp is not None:
                result._species = sp
            if amount_factor:
                result._varvol_amount_factor = amount_factor
        self._rescale_varvol_sensitivity_rows(result, rescaled)

    def _require_interactive_backend_support(self) -> None:
        """Reject high-level interactive flows for stateless XML backends."""
        if self._method not in ("nfsim", "rulemonkey"):
            return

        raise NotSupportedError(
            "Interactive simulation helpers are not supported for XML-backed "
            "network-free backends. Use run() for independent trajectories, "
            "or use the low-level session APIs on NfsimSimulator directly."
        )

    def _recreate_interactive_sim(self) -> None:
        """Rebuild the C++ backend simulator from the (possibly mutated) model.

        The persistent CvodeSimulator / SsaSimulator is constructed once from
        ``model._core``; after a parameter change some backend state must be
        rebuilt to pick it up (the ODE path drops any cached integrator
        workspace). ``intervene``, ``restore``, and the scan primitives all
        re-derive the backend through this single helper so the recreation rule
        lives in one place. The SSA engine comes from :meth:`_new_ssa_engine`,
        so it keeps the propensity library: the library is structure-specialized
        and reads the live parameter values at the start of every run, so a
        parameter change leaves it valid.
        """
        if self._method == "ode":
            from bngsim._bngsim_core import CvodeSimulator

            old = getattr(self, "_sim", None)
            self._sim = CvodeSimulator(self._model._core)
            # What the non-finite retry put back goes on with the trajectory,
            # which the next run_until step continues (issue #1826): without
            # it, legs between intervene() calls read V(40) = -93.56 where one
            # run reads -69.95. restore() then puts the snapshot's own in.
            if isinstance(old, CvodeSimulator):
                self._sim.set_trajectory_clamp_kept(old.trajectory_clamp_kept())
        elif self._method in ("ssa", "psa"):
            self._sim = self._new_ssa_engine(self._model._core)

    def _new_ssa_engine(self, core: Any) -> Any:
        """A core ``SsaSimulator`` on *core*, set up as this Simulator's own.

        Every SSA engine is built here: the one ``__init__`` makes, the one
        :meth:`_recreate_interactive_sim` rebuilds after ``intervene`` or
        ``restore``, ``run_replicates``' per-thread ones and ``run_batch``'s
        per-row ones. Each keeps to the caller's ``codegen=False`` (issue #1213:
        with no library to load, a MIR build's C++ default JITs the propensities
        in-process, a path meant for an install with no compiler), carries the
        propensity library ``__init__`` built (GH #190; it reads every rate
        constant and volume at run time, so a clone and a changed parameter are
        served alike) and records ``reaction_stats``. Built by hand at each site,
        the later three had lost the library, and ``run_batch``'s the stats too.
        """
        from bngsim._bngsim_core import SsaSimulator

        sim = SsaSimulator(core)
        if self._codegen is False:
            sim.set_codegen(False)
        if self._ssa_propensity_lib:
            sim.set_propensity_library(self._ssa_propensity_lib)
        if self._reaction_stats:
            sim.set_record_reaction_stats(True)
        return sim

    # ─── Absolute tolerance, scalar or per-species (issue #196) ─────

    def auto_atol(
        self,
        *,
        rtol: float | None = None,
        floor: float | None = None,
    ) -> np.ndarray:
        """Derive a per-species absolute tolerance from this model's state.

        ``atol[i] = rtol * max(|y_i|, floor)``, where ``y`` is the model's
        **current** species vector — the state the next :meth:`run` would start
        from. Every species is therefore resolved to ``rtol`` of its own
        magnitude, which is the statement a scalar ``atol`` cannot make about a
        model whose species span decades.

        This is what ``atol="auto"`` runs internally. It is public so a caller
        can see the numbers before committing to them, and adjust: the return
        value is an ordinary array, and passing a modified copy back as
        ``atol=`` is the supported way to override any single species.

        **If you need the tolerance to be a constant of the model rather than
        of the point**, do not use this — call :func:`bngsim.derive_atol` with
        the state you chose. Reading the live state is right for a one-off run
        and wrong for a parameter fit that moves initial conditions: there the
        vector would be re-derived at every evaluation, and the objective would
        step wherever the derivation crossed a rounding boundary. Derive once
        from the nominal state, then pass that same array as ``atol=`` for the
        whole fit.

        Parameters
        ----------
        rtol : float, optional
            Relative tolerance to scale by. Defaults to this Simulator's
            (``set_tolerances``, else ``1e-8``).
        floor : float, optional
            Magnitude substituted for a species whose current value is smaller
            — the case where there is no magnitude to scale. Defaults to the
            smallest strictly positive species value in the model, but not
            above ``1.0`` (see :func:`bngsim.derive_atol`).

        Returns
        -------
        numpy.ndarray
            ``n_species`` absolute tolerances, ordered like
            :attr:`Model.species_names`.

        See Also
        --------
        bngsim.derive_atol : the same rule against a state you supply.

        Notes
        -----
        Derived from *initial* values, this cannot see a species that starts at
        order one and decays to something tiny — a within-species, over-time
        mismatch that needs an error-weight function, not a vector. What it
        removes is the cross-species compromise. The vector returned here is
        exactly what :class:`bngsim.TrackingAtol` takes as its *ceiling* and
        re-evaluates against the trajectory (``CVodeWFtolerances``, issue #213).

        Examples
        --------
        >>> atol = sim.auto_atol()
        >>> atol[sim.model.species_names.index("IRp")] *= 10   # loosen one
        >>> result = sim.run(t_span=(0, 100), atol=atol)
        """
        eff_rtol = float(rtol) if rtol is not None else self._rtol
        return derive_atol(self._model.get_state(), eff_rtol, floor=floor)

    def _atol_vector_from(self, requested: object, rtol: float, *, where: str) -> list[float]:
        """Turn a non-scalar ``atol`` request into a validated per-species list."""
        if isinstance(requested, str):
            if requested != _ATOL_AUTO:
                raise UsageError(
                    f"{where}: unknown atol token {requested!r}. Pass a float for a "
                    f'scalar tolerance, a sequence of n_species values, "{_ATOL_AUTO}" '
                    f"to derive one from the model (see Simulator.auto_atol), or "
                    f'"{_ATOL_TRACKING}" / bngsim.TrackingAtol(...) for one that '
                    f"follows the trajectory."
                )
            starts = self._auto_starts() if self._auto_starts is not None else None
            if starts:
                return self._auto_atol_over(starts, rtol)
            return [float(v) for v in self.auto_atol(rtol=rtol)]
        return normalize_atol_vector(
            requested,  # type: ignore[arg-type]
            self._model.n_species,
            self._model.species_names,
            where=where,
        )

    @staticmethod
    def _auto_atol_over(starts: Sequence[np.ndarray], rtol: float) -> list[float]:
        """``"auto"`` for a call whose runs start from ``starts``: each species
        the smallest :func:`derive_atol` gives it from any of them (issue #1660).
        One vector, as #196 asks of a batch, that holds no run above the scale
        of a species at its own start."""
        own = np.min([derive_atol(start, rtol) for start in starts], axis=0)
        return [float(v) for v in own]

    @contextlib.contextmanager
    def _auto_from(self, starts: Callable[[], list[np.ndarray]]):
        """Read ``"auto"`` from ``starts()`` (the states a batch's rows or a
        scan's points start from), not from the model's live state, within the
        block. ``starts`` is called only where ``"auto"`` is asked for."""
        cached: list[list[np.ndarray]] = []

        def once() -> list[np.ndarray]:
            if not cached:
                cached.append(starts())
            return cached[0]

        self._auto_starts = once
        try:
            yield
        finally:
            self._auto_starts = None

    def _tracking_ceiling(self, spec: TrackingAtol, rtol: float, *, where: str) -> list[float]:
        """Resolve and check a :class:`TrackingAtol` ceiling into a list.

        The extra check over :func:`normalize_atol_vector` is strict positivity.
        A zero entry is a legal *fixed* tolerance — it puts that species under
        pure relative control, which is exactly what CVODE's built-in weight
        routines test for before inverting. Under tracking it is not legal: the
        floor is the ceiling scaled down, so a zero ceiling is a zero floor, and
        CVODE explicitly does NOT run that test for a user-supplied weight
        function. The species would get an infinite error weight and the run
        would die on the first step with nothing to point at.
        """
        ceiling = spec.ceiling
        if isinstance(ceiling, ExactAtol):
            ceiling = ceiling.value  # a float ceiling is used as given already
        if is_scalar_atol(ceiling):
            vec = [float(ceiling)] * self._model.n_species  # type: ignore[arg-type]
            normalize_atol_vector(vec, self._model.n_species, where=where)
        else:
            vec = self._atol_vector_from(ceiling, rtol, where=where)
        for i, v in enumerate(vec):
            if v > 0.0:
                continue
            names = self._model.species_names
            name = f" ('{names[i]}')" if i < len(names) else ""
            raise UsageError(
                f"{where}: tracking ceiling entry {i}{name} is {v!r}, but every entry "
                f"must be strictly > 0 under a tracking absolute tolerance. The floor "
                f"is the ceiling {spec.decades:g} decades down, so a zero ceiling is a "
                f"zero floor and that species would carry an infinite error weight. "
                f"An 'auto' ceiling hits this only for a model whose species are all "
                f"zero; pass TrackingAtol(ceiling=...) with a positive vector instead."
            )
        return vec

    @staticmethod
    def _checked_scalar_atol(value: float, where: str) -> float:
        """A scalar ``atol`` as a float, refused where it is not finite and
        >= 0, as an :class:`ExactAtol`'s value is: a NaN held every species
        to nothing a solver can use, and reached the core as a bare
        ``ValueError`` from ``run()``, or a silent ``converged=False`` from
        ``steady_state(criterion="residual")``."""
        value = float(value)
        if not (np.isfinite(value) and value >= 0.0):
            raise UsageError(f"{where}: atol must be finite and >= 0, got {value!r}.")
        return value

    def _steady_state_atol(
        self, atol: AtolLike | None, criterion: str, state=None, rtol: float | None = None
    ) -> AtolLike | _Ceiling | None:
        """The march's ``atol`` for a steady-state solve, which under
        ``criterion="scaled"`` is also the run test's.

        Under ``criterion="scaled"`` a scalar, the call's, the one
        :meth:`set_tolerances` gave, or the default ``1e-8``, is a ceiling, as
        :meth:`run` reads one: each species takes the smaller of
        the scalar and what ``atol="auto"`` derives from ``state``. A vector,
        ``"auto"``, a tracking tolerance and an :class:`ExactAtol` are used as
        given, and under ``criterion="residual"``, BNG2.pl's test, a scalar is
        too. Taken as given, a scalar coarser than the model held no species'
        error: BIOMD0000000609, every species under 1.4e-13, marched at its
        SED-ML file's ``atol=1e-9``, stopped on a root of ``f`` with species
        below zero, which the default's march does not reach. The scalar is no
        tolerance for a model in small units (the cubic at a scale of 1e-9 ran
        through zero), and ``"auto"`` alone none for a species that starts
        large and settles small: one decaying from 1e7 to 7e-4 was held to 0.1.

        ``"auto"``'s floor here is the smallest species the state holds that is
        not ``$``-fixed, but not under double precision's resolution beside the
        largest. That is finer than :meth:`run`'s floor, a millionth of the
        largest, which the run test is held to: a species a run left at
        1e-22, or one declared at -1.6e-34 (MODEL2307110001), held every
        other at 0 to that, and its march failed. Where every species not
        ``$``-fixed starts at 0, ``"auto"`` takes its own floor from every
        species, a ``$``-fixed one too (a ``$Src`` at 1e-12 holds the rest to
        1e-20). Where every species takes the scalar it is passed as the
        scalar, whose march is the residual criterion's: as a vector of equal
        entries, BIOMD0000000252's stalled. Otherwise it comes back as a
        :class:`_Ceiling`, so the scalar still reaches what reads a scalar.
        """
        if is_scalar_atol(atol):
            self._checked_scalar_atol(atol, "steady_state(atol=...)")  # type: ignore[arg-type]
        if criterion != "scaled":
            return atol
        scalar = self._scalar_atol_of(atol)
        if scalar is None:
            return atol
        eff_rtol = self._rtol if rtol is None else rtol
        own = self._atol_from_scale(state, eff_rtol, float(np.finfo(float).eps), scalar)
        return atol if own is None else _Ceiling(scalar, own)

    def _steady_state_retry_atol(
        self, first: AtolLike | _Ceiling | None, state
    ) -> _Ceiling | None:
        """The march's ``atol`` for a second solve, where the one at ``first``
        (:meth:`_steady_state_atol`'s) ended on a failure of the integrator;
        ``None`` where there is no second solve to make.

        ``first`` holds a species that starts at 0 to ``rtol`` of machine
        epsilon of the largest, a millionth of what a double resolves beside
        that species. A species that rises and then decays to 0 is held to
        that all the way down, past where its rate is rounding: BIOMD0000000696,
        its largest species starting at 28,337, held its species at 0 to
        6.3e-18, and CVODE spent its steps, 36,569 of them, on a state 2.9e-7
        off, where the march converges in some 2,000 with none of them held
        under 6.3e-12.

        The second solve holds a species that starts at 0 no finer than
        machine epsilon of the largest in ``state``. One that starts above 0
        has a scale of its own and keeps its entry: raised too, a species at
        1e-10 beside one at 1e5 was held to a fifth of itself, and passed the
        run test wherever it stood. It is a second solve and not the first:
        BIOMD0000001065 converges at the finer floor and not at this one. Only
        a scalar read as a ceiling has one; a vector, ``"auto"``, a tracking
        tolerance and an :class:`ExactAtol` are the caller's own, and are not
        second-guessed.
        """
        if not isinstance(first, _Ceiling):
            return None
        values = np.abs(np.asarray(state, dtype=float))
        values[~np.isfinite(values)] = 0.0
        integrated = ~np.asarray(self._model._core.species_is_fixed, dtype=bool)
        resolved = float(np.finfo(float).eps) * float(values[integrated].max(initial=0.0))
        vector = np.asarray(first.vector, dtype=float)
        raised = np.where(
            integrated & (values == 0.0),
            np.minimum(first.scalar, np.maximum(vector, resolved)),
            vector,
        )
        if np.array_equal(raised, vector):
            return None
        return _Ceiling(first.scalar, [float(v) for v in raised])

    def _find_steady_state(
        self, model: Model, opts: Any, first: AtolLike | _Ceiling | None, state, where: str
    ) -> tuple[Any, bool, int, int]:
        """``find_steady_state`` at ``opts``, whose ``atol`` is ``first``, and
        where that ends unconverged on a failure of the integrator, once more
        at :meth:`_steady_state_retry_atol`'s (issue #2441).

        Returns the second solve's result where it converges at a state the
        system rests at (:meth:`_steady_state_rests`) and the first's
        otherwise, whether it is the second's, and the steps and right-hand
        side evaluations of the solve not returned, for the caller to count.

        A solve that ran to ``max_time`` and had not settled is not made
        again: at coarser tolerances a species under them passes the run test
        wherever it stands, and a slow model would spend its budget twice.
        That is the core's rule for calling its closed-form Jacobian off (a
        march that stalls after a restart at a state switch counts as failed
        there too). A solve leaves the model's state as it found
        it, so both start from ``state``; and a second solve that raises
        leaves the first one's result standing.
        """
        result = self._core_steady_state(model, opts)
        if result.converged or not result.integrator_failed:
            return result, False, 0, 0
        retry = self._steady_state_retry_atol(first, state)
        if retry is None:
            return result, False, 0, 0
        self._resolve_atol(retry, opts.rtol, where=where).apply_to(opts)
        try:
            again = self._core_steady_state(model, opts)
        except RuntimeError:
            return result, False, 0, 0
        if again.converged and self._steady_state_rests(
            model, again.concentrations, opts.max_time
        ):
            return again, True, result.n_steps, result.n_rhs_evals
        return result, False, again.n_steps, again.n_rhs_evals

    def _core_steady_state(self, model: Model, opts: Any):
        from bngsim._bngsim_core import find_steady_state

        return find_steady_state(model._core, opts)

    #: The most species a second solve's answer is asked its eigenvalues for.
    _SS_RETRY_RESTS_MAX_SPECIES = 512

    def _steady_state_rests(self, model: Model, state, max_time: float) -> bool:
        """Whether the system rests at ``state`` by its eigenvalues: no
        deviation beside it grows by more than :attr:`_SS_ROOT_GROWTH_MAX`, as
        the exponent, in ``max_time``. Asked of a second solve's answer
        (:meth:`_find_steady_state`), whose run test holds a species that
        starts at 0 to machine epsilon of the largest: under that a species
        passes at a root it leaves. Beside one at 6.6e5, ``W' = k (W + d)
        (1 - W/s)`` from 0, at a scale of 5e-12, came back at ``-d``, where it
        grows at ``k``, and a species switched on by ``W > s/2`` came back off.

        ``False`` too where the question cannot be put: more than 512
        integrated species, a Jacobian with no value at the state, or one that
        is not finite.
        """
        integrated = ~np.asarray(model._core.species_is_fixed, dtype=bool)
        if int(integrated.sum()) > self._SS_RETRY_RESTS_MAX_SPECIES:
            return False
        try:
            matrix = np.asarray(model.jacobian(state), dtype=float)
        except (RuntimeError, ValueError):
            return False
        matrix = matrix[np.ix_(integrated, integrated)]
        if not matrix.size:
            return True
        if not np.isfinite(matrix).all():
            return False
        growth = float(np.linalg.eigvals(matrix).real.max())
        return growth * float(max_time) <= self._SS_ROOT_GROWTH_MAX

    def _run_atol(
        self,
        atol: AtolLike | None,
        rtol: float,
        *,
        trajectory: bool = False,
        sensitivities: bool | None = None,
        start: Model | None = None,
    ) -> AtolLike | _Ceiling | None:
        """The ``atol`` an ODE call integrates at (issue #1420).

        A scalar, the caller's or the default ``1e-8``, is a ceiling: each
        species takes the smaller of it and ``rtol`` of its scale in the state
        the call starts from, with a floor at ``_ATOL_SCALE_RELEVANT`` of the
        largest species, the share below which #1361 counts a species as
        rounding (see :meth:`_atol_from_scale`). A vector, ``"auto"`` or a
        :class:`TrackingAtol` is the caller's per-species answer, used as given.

        The scalar ``1e-8`` is BNG2.pl's, for species held as molecule counts. A
        species of a model in molar units sits below it, and CVODE controls none
        of its error: at bngsim's defaults 62 of 1,251 BioModels ran off their
        reference by over 1% of a species' peak, 21 of them with no warning, and
        BIOMD0000000609 by 5.7e5. Read as a ceiling it cut those 62 to 13, broke
        none, and cost 19% of the corpus's run time, nearly all of it on models
        that were wrong. A scalar a caller chose is no tolerance for such a
        species either: a SED-ML file's ``atol=1e-9`` held BIOMD0000000457's
        species_42, near 1.6e-7, to 13% at t = 5. At the SED-ML files' own
        tolerances, read as a ceiling, runs over 1% off went from 56 to 23, none
        got worse past 1%, and the corpus took 4.5% longer; at the parity
        suite's rtol 1e-9, atol 1e-12, from 16 to 5, in 10% fewer steps. It is
        never looser than the scalar, and in a model of counts, whose species
        start at 0 or at least 1, every species takes the scalar: 162 of 175
        .net models took the same steps.

        ``trajectory`` is :meth:`run`'s: a :meth:`run_until` step keeps the
        default its trajectory started with, the one the first step, or the
        run before it, derived. Derived again from where each step starts, a
        coupling loop's steps were each held to a tolerance of their own: its
        answer depended on how the run was cut into steps, and in a model of
        counts, whose species leave whole numbers after the first step, every
        later step took a vector, and the warm path lost its count of dense
        factorizations from one step to the next.

        A run whose forward sensitivities come from CVODES' difference quotient
        (no analytic ``∂f/∂p``, :attr:`has_analytic_sens_rhs`) keeps the scalar
        as given. The quotient sizes its increment from the state's error
        weights, so a species held tighter is perturbed by less and carries more
        roundoff, not more accuracy: on a model whose sensitivities fall back
        there (``test_a_window_written_as_a_product_runs``), species at 0 beside
        one at 1e-4, held to 1e-14 under ``atol=1e-12``, took 187,685 steps for
        28,732 and a gradient 1.2e-5 off a finite difference for 6.4e-8.
        ``sensitivities`` says whether the call integrates them, where that is
        not this Simulator's own ``sensitivity_params`` (a
        :meth:`compute_all_sensitivities` chunk).

        The JAX bridge is the exception (issue #1446). ``jax.value_and_grad``
        takes its value and its gradient from a sensitivity run, and the plain
        call is a run without them, so the two have to integrate at one
        tolerance or they are two different functions: on #1361's binding
        model with one rate law the analytic RHS declines, the plain call gave
        A(5000) = 4.14e-10 and the gradient's run -8.36e-10, through which its
        dA/dkr came out 4.5 times the analytic one. The bridge sets
        ``_ceiling_on_the_quotient`` on the Simulators its gradient runs on,
        and they read the scalar as the plain call does. On that model the
        gradient is then within 4e-8 of the analytic one, relative. Below
        ``rtol`` 1e-8, finer than the quotient resolves, the bridge runs them
        at 1e-8 (``bngsim._jax_bridge._QUOTIENT_RTOL``).

        ``start`` is the model whose state the call starts from, where that is
        not this Simulator's own: a :meth:`run_batch` row's clone (issue #1660).
        """
        if trajectory and not self._continues_trajectory:
            self._trajectory_atol = None  # a new trajectory starts here
        scalar = self._ceiling_of(atol, sensitivities)
        if scalar is None:
            return atol
        kept = self._trajectory_atol if trajectory else None
        if kept is not None and kept[:2] == (rtol, scalar):
            own = kept[2]
        else:
            model = self._model if start is None else start
            own = self._atol_from_scale(model.get_state(), rtol, self._ATOL_SCALE_RELEVANT, scalar)
            if trajectory:
                self._trajectory_atol = (rtol, scalar, own)
        return atol if own is None else _Ceiling(scalar, own)

    def _on_the_quotient(self, sensitivities: bool | None) -> bool:
        """Whether a call integrates sensitivities on CVODES' difference
        quotient; ``sensitivities`` is as in :meth:`_run_atol`."""
        if sensitivities is None:
            sensitivities = bool(self._sensitivity_params or self._sensitivity_ic)
        return sensitivities and not self._codegen_provides_sens_rhs()

    def _ceiling_of(
        self, atol: AtolLike | None, sensitivities: bool | None = None
    ) -> float | None:
        """The scalar :meth:`_run_atol` reads ``atol`` as a ceiling over, from
        the state the call starts from, or ``None`` where it hands ``atol`` on
        as given: a vector, ``"auto"``, a tracking tolerance or an
        :class:`ExactAtol`, or a run whose sensitivities come from CVODES'
        difference quotient, unless ``_ceiling_on_the_quotient`` is set (the
        JAX bridge's, issue #1446). ``sensitivities`` is as in
        :meth:`_run_atol`."""
        scalar = self._scalar_atol_of(atol)
        if scalar is None:
            return None
        if self._ceiling_on_the_quotient or not self._on_the_quotient(sensitivities):
            return scalar
        return None

    def _tighter_ceiling(self, atol: AtolLike | None, *readings: object) -> _Ceiling | None:
        """Each species the smallest tolerance any of ``readings`` gives it
        (:meth:`_run_atol`'s answers for ``atol`` from several starts: a
        :class:`_Ceiling`'s vector, else the scalar), under the scalar ``atol``
        is read as a ceiling over (issue #1660). ``None`` where every species
        takes the scalar, or ``atol`` is no such scalar."""
        scalar = self._ceiling_of(atol)
        if scalar is None:
            return None
        n = self._model.n_species
        vectors = [
            np.asarray(r.vector, dtype=float) if isinstance(r, _Ceiling) else np.full(n, scalar)
            for r in readings
        ]
        own = np.min(vectors, axis=0)
        if np.all(own == scalar):
            return None
        return _Ceiling(scalar, [float(v) for v in own])

    @staticmethod
    def _tighter_frozen(
        frozen: AtolLike | _Ceiling, other: AtolLike | _Ceiling
    ) -> AtolLike | _Ceiling:
        """Each species the tighter of two vectors :meth:`_freeze_atol` gave
        for one request from two starts: an ``"auto"`` list, or a tracking
        ceiling of it (issue #1660). A vector or a ceiling the caller gave is
        the same from both, so it comes back as given; anything else is
        ``frozen``."""
        if isinstance(frozen, list) and isinstance(other, list):
            return [min(a, b) for a, b in zip(frozen, other, strict=True)]
        if isinstance(frozen, TrackingAtol) and isinstance(other, TrackingAtol):
            ceiling = [min(a, b) for a, b in zip(frozen.ceiling, other.ceiling, strict=True)]  # type: ignore[arg-type]
            return TrackingAtol(decades=frozen.decades, ceiling=ceiling)
        return frozen

    def _scalar_atol_of(self, atol: AtolLike | None) -> float | None:
        """The scalar an ODE call given ``atol`` reads as a ceiling, or ``None``
        where it integrates at a vector, ``"auto"``, a tracking tolerance or an
        :class:`ExactAtol`, each of which is used as given."""
        if self._method != "ode":
            return None
        if atol is None:
            if self._atol_vec is not None or self._atol_track is not None or self._atol_exact:
                return None
            return self._atol
        return float(atol) if is_scalar_atol(atol) else None  # type: ignore[arg-type]

    def _atol_from_scale(
        self, state, rtol: float, share: float, scalar: float
    ) -> list[float] | None:
        """Each species' ``rtol`` of its own scale in ``state``, but never more
        than ``scalar``; ``None`` where every species takes the scalar, so the
        run stays on the scalar's own path.

        A species' scale is its value, or the floor where that is smaller: the
        smallest value a species not ``$``-fixed holds, but not under ``share``
        of the largest. Where every species not ``$``-fixed is at 0, the floor is
        the smallest value any species holds, a ``$``-fixed one too: every
        integrated species of BIOMD0000000495 starts at 0 beside two ``$``-fixed
        ones at 5e-5 and 1e-4, and took the scalar, 9.4% off, until it did. A
        value that is not finite (an assignment rule at 1/0) gives no scale.

        The floor is for a species with no scale of its own. One the solver
        integrates below it keeps its own value wherever ``rtol`` of that is more
        than double precision resolves beside the largest (ε of it), as a
        species at 1e-31 beside one at 10 does not (MODEL2003200002). A
        ``$``-fixed species is not integrated, so no tolerance makes it wrong,
        and it keeps the floor. BIOMD0000000857's Ephe, at 1e-5 beside
        a pool at 500, was held as though at the floor, 5e-4: at ``rtol`` 1e-6 and
        ``atol`` 1e-9, to 5e-10 for its 1e-11. CVODE then left it 1.4e-6 off the
        level its fast consumption holds it at, failed the next step's error
        test seven times, and stopped on 14 of 381 output grids (#1439).
        """
        if not (np.isfinite(rtol) and rtol > 0.0):
            return None
        values = np.abs(np.asarray(state, dtype=float))
        values[~np.isfinite(values)] = 0.0
        integrated = ~np.asarray(self._model._core.species_is_fixed, dtype=bool)
        free = values[integrated]
        largest = float(free.max(initial=0.0))
        positive = free[free > 0.0]
        floor = max(float(positive.min()), share * largest) if positive.size else None
        own = np.minimum(derive_atol(values, rtol, floor=floor), scalar)
        if floor is not None:
            resolved = rtol * values > np.finfo(float).eps * largest
            kept = integrated & (values < floor) & resolved
            own[kept] = np.minimum(rtol * values[kept], scalar)
        if np.all(own == scalar):
            return None
        return [float(v) for v in own]

    def _resolve_atol(
        self, atol: AtolLike | _Ceiling | None, rtol: float, *, where: str
    ) -> _ResolvedAtol:
        """Resolve one call's ``atol`` into scalar / per-species / tracking depth.

        ``None`` means "whatever this Simulator is configured for", which is the
        per-species vector when :meth:`set_tolerances` was given one and the
        scalar otherwise.

        The scalar comes back either way, because it is still what the
        scalar-shaped consumers read: ``steady_state_tol`` falls back to it, and
        that criterion is a norm over every species with no per-species reading
        to take. When a vector is in force the scalar is this Simulator's own
        (default ``1e-8``) rather than anything derived from the vector — there
        is no honest single number to derive.

        Tracking (issue #213) rides on the vector rather than replacing it: the
        vector that comes back is the tracking *ceiling*, and ``decades`` says
        how far below it the tolerance is allowed to follow the trajectory. At
        ``decades == 0`` the two are the same request, which is why the depth is
        a separate number and not a fourth kind of ``atol``.
        """
        requested: object
        if atol is None:
            if self._atol_track is not None:
                requested = self._atol_track
            elif self._atol_vec is not None:
                requested = self._atol_vec
            elif self._atol_exact:
                requested = ExactAtol(self._atol)
            else:
                requested = self._atol
        else:
            requested = atol
        if isinstance(requested, _Ceiling):
            return _ResolvedAtol(requested.scalar, requested.vector, 0.0)
        if isinstance(requested, _Recorded):
            return _ResolvedAtol(requested.scalar, requested.vector, requested.decades)
        # `isinstance` first: `requested` can be a numpy array here, and
        # `array == "tracking"` is an elementwise comparison whose truth value
        # is ambiguous, not False.
        if isinstance(requested, str) and requested == _ATOL_TRACKING:
            requested = TrackingAtol()
        if isinstance(requested, TrackingAtol):
            ceiling = self._tracking_ceiling(requested, rtol, where=where)
            return _ResolvedAtol(self._atol, ceiling, requested.decades)
        if isinstance(requested, ExactAtol):
            return _ResolvedAtol(requested.value, None, 0.0)
        if is_scalar_atol(requested):
            return _ResolvedAtol(self._checked_scalar_atol(requested, where), None, 0.0)  # type: ignore[arg-type]
        return _ResolvedAtol(self._atol, self._atol_vector_from(requested, rtol, where=where), 0.0)

    def _freeze_atol(
        self, atol: AtolLike | _Ceiling | None, rtol: float, *, where: str
    ) -> AtolLike | _Ceiling:
        """Resolve ``atol`` once for a call that runs many points.

        Returns an :class:`ExactAtol`, an explicit list, or a :class:`TrackingAtol` with
        an explicit ceiling, so every point of a batch or scan integrates at the
        SAME tolerance. Re-deriving ``"auto"`` per point would make each row's
        error control a function of that row's initial conditions, and a sweep
        whose points are held to different tolerances is not a sweep you can
        compare across. That applies to a tracking ceiling too — the rule is
        state-dependent *within* a run by design, but the ceiling it tracks
        below must be the same one for every row.

        A scalar read as a ceiling is the exception (issue #1660): what this
        returns for one is the scan's reading, and each point that starts
        elsewhere takes the tighter of it and its own
        (:meth:`_tighter_ceiling`), as does a point whose ``on_point`` hook
        writes below an ``"auto"`` vector (:meth:`_tighter_frozen`).
        """
        if isinstance(atol, _Ceiling):
            return atol  # resolved already, scalar and vector both
        resolved = self._resolve_atol(atol, rtol, where=where)
        if resolved.decades:
            return TrackingAtol(decades=resolved.decades, ceiling=resolved.vector or [])
        # A scalar goes to a point as an ExactAtol: as a float, its run() would
        # read it as a ceiling again, and warn where the scan warns.
        return ExactAtol(resolved.scalar) if resolved.vector is None else resolved.vector

    # ─── Run ────────────────────────────────────────────────────────

    def _resolve_max_step(self, max_step: float | None) -> float | None:
        """Resolve the effective integrator step bound (GH #88).

        An explicit ``max_step`` wins (a value ``<= 0`` disables the bound,
        returning ``None``). Otherwise fall back to the per-model bound the
        SBML loader derived for a periodic floor()/modulo dosing schedule, if
        any. ``None`` means leave the step unconstrained.
        """
        if max_step is not None:
            return float(max_step) if max_step > 0.0 else None
        pd = getattr(self._model, "_periodic_disc_max_step", None)
        return float(pd) if pd is not None and pd > 0.0 else None

    def _run_ode_with_jacobian_fallback(self, times, opts):
        """Run the CVODE integration, falling back to the finite-difference
        Jacobian if the analytical Jacobian fails (GH #176).

        ``jacobian="auto"`` (the default) is a *bet*: an analytical Jacobian is a
        strict speedup where it integrates, but it is not guaranteed to. A rate
        law that is genuinely discontinuous in a state variable — e.g.
        l-type-calcium-channel-dynamics' ``v_rec = if((-70+V)<-20, 0.5, 0.05)``
        with the state ``V`` relaxing towards the threshold 50 and parking just
        below it — has an exact derivative that omits the jump, so the analytical
        Jacobian cannot warn CVODE's implicit corrector about the step the
        predictor keeps landing on. The corrector meets an unanticipated jump,
        the local error test fails repeatedly and the step collapses to hmin
        (flag=-3). The finite-difference Jacobian instead perturbs the state by
        ``srur*|y|`` and so straddles the step, supplying a regularizing slope —
        which is why FD and legacy run_network (always FD) commonly integrate a
        model the closed form cannot.

        "Commonly", not "always": the retry is a second attempt, not a guarantee.
        The FD slope only exists where the perturbation actually reaches across
        the step, so on a trajectory parked within rounding distance of one, FD
        can fail too — lanl/bngsim#176 is exactly that, the same source
        integrating on one host and dying at t≈34.6 on another. When the retry
        also fails its error is what propagates, with the analytical failure
        chained beneath it as ``__context__``.

        So under ``auto`` we honour the meaning of "auto": try the analytical
        Jacobian, and on a solver failure transparently retry once with the FD
        Jacobian (which ``opts.jacobian="fd"`` selects even when analytical terms
        are attached to the model). An explicit ``jacobian="analytical"`` is the
        user's deliberate choice and is *not* second-guessed — it surfaces the
        failure. ``"fd"`` / ``"jax"`` never had analytical terms to fall back
        from.

        A compiled RHS gets the same retry (issue #874). The compiled Jacobian is
        chosen per run like the interpreted one: the core installs it only when
        ``opts.jacobian`` is ``"auto"`` or ``"analytical"``, so ``"fd"`` runs the
        same compiled RHS under CVODE's difference quotient. Excluding it once
        cost only ``codegen=True`` users, but since #825 a ``.net`` model at or
        above ``BNGSIM_CODEGEN_THRESHOLD`` species compiles by default (every
        model since #2167), and the exclusion removed the retry from the default
        path of every such model.
        An explicit ``codegen=True`` asks for a compiled RHS, not for the
        analytical Jacobian, so it is retried too.
        """
        # A run continues from the model's live state, and a failed attempt does
        # not leave that state where it found it: every stop on the way (an event,
        # a switch crossing) writes x(t) back, so after a failure at t=3 the model
        # holds x(3). The FD retry has to start from what the first attempt started
        # from, or it integrates from x(3) relabelled as t_start and returns that
        # as the answer. The carry-over sensitivity state goes back too, as in
        # run_batch and parameter_scan.
        core = self._model._core
        start_state = core.get_state()
        start_carry = self._capture_carryover_state()

        def restore() -> None:
            core.set_state(start_state)
            self._restore_carryover_state(start_carry)

        try:
            return self._ode_run(times, opts, restore)
        except BaseException:
            # A run that raises leaves the model as it found it, whatever raised:
            # a retry that failed too, a refusal, a timeout, an explicit jacobian
            # that is not second-guessed. Left at the failure, the next run on this
            # Model started from x(t_fail) labelled t_start, with the dirty flag
            # still clear, so nothing refused or warned.
            restore()
            raise

    def _ode_run(self, times, opts, restore, sim=None, core=None):
        """:meth:`_ode_attempts`, and what the run's steps were.

        Every ODE run passes through here, so this is where the steps CVODE
        took where t + h == t are said (issue #1837), of the attempt whose
        result is returned or whose error is raised: an analytical-Jacobian
        attempt the FD retry replaced is not the run.
        """
        sim = self._sim if sim is None else sim
        try:
            out = self._ode_attempts_noted(times, opts, restore, sim, core)
        except _ONCE_PLAIN:
            # A refusal of the run's arguments, its span among them (issue
            # #1838): there are no rows for such steps to be wrong in, and over
            # (1e308, 1.7e308) the steps where t + h == t were the far span's
            # own doing, which the refusal says.
            raise
        except BaseException:
            _note_roundoff_steps_raised(sim, times)
            raise
        _say_roundoff_steps(out)
        return out

    def _ode_attempts_noted(self, times, opts, restore, sim=None, core=None):
        """:meth:`_ode_attempts`, a failure whose non-finite expressions
        read an SBML piecewise with no otherwise said so (issue #2114)."""
        try:
            return self._ode_attempts(times, opts, restore, sim=sim, core=core)
        except RuntimeError as e:
            undefined = _undefined_piecewise_named(
                str(e), self._model._core if core is None else core
            )
            if not undefined:
                raise
            # Named, not proved: the name is in every such expression's text,
            # whichever branch made the NaN, so the note says what it would mean.
            said = (
                f"{e} The non-finite expressions read {undefined}, the value of an SBML "
                "piecewise with no otherwise where none of its pieces holds, which SBML "
                "leaves undefined: if the run reached such a time or state, that is the NaN."
            )
            if isinstance(e, BngsimError):  # its code, details and remedies kept
                raise type(e)(said, code=e.code, details=e.details, remedies=e.remedies) from e
            raise type(e)(said) from e

    def _core_run(self, sim, times, opts, columns=None):
        """One attempt of an ODE run on the core: ``sim.run``. The held engine
        (issue #2052) runs its plan here instead (:class:`HeldSimulator`), for
        which *columns* names the parameter columns where they are not this
        Simulator's own."""
        return sim.run(times, opts)

    def _ode_attempts(self, times, opts, restore, sim=None, core=None):
        """The attempts :meth:`_run_ode_with_jacobian_fallback` makes, with
        ``restore`` putting the model back between them.

        ``sim`` and ``core`` default to this Simulator's own; a :meth:`run_batch`
        row passes its clone's, so a row places the same bet a loop of
        :meth:`run` would (GH #203).

        Each run places the bet afresh, so what it returns does not depend on
        what ran before it on this Simulator (issue #1722). A run whose attempt
        failed is evidence about that run only: a batch row, a scan point, or a
        run at other values or from another state can integrate on the
        analytical Jacobian where it could not. Only a :meth:`run_until` step
        that continues the run that fell back, from exactly where it left the
        model, goes straight to FD, as the one run over both spans would have
        integrated on FD from the retry on.
        A batch row neither reads nor sets that memo, so a threaded batch
        repeats.
        """
        # A run of this Simulator's own model, not a batch row's clone. Asked of
        # the core: _ode_run fills in sim before it gets here.
        own = core is None or core is self._model._core
        sim = self._sim if sim is None else sim
        core = self._model._core if core is None else core
        if own and not (
            opts.continues_trajectory and self._continues_the_fell_back_run(times, core)
        ):
            # A new trajectory starts here: an earlier one's failure is not this
            # run's (issue #1722).
            self._ode_jacobian_fell_back = False
            self._ode_fell_back_end = None
        eligible = self._jacobian == "auto" and bool(
            getattr(core, "analytical_jacobian_complete", False)
        )
        if not eligible:
            return self._core_run(sim, times, opts)
        if own and self._ode_jacobian_fell_back:
            # This step continues the run that fell back: go straight to FD, as
            # that run would have gone on, with no wasted attempt.
            opts.jacobian = "fd"
            # Said on the run's record only: the retry was logged already.
            _notices.note(
                "notice",
                "jacobian.difference_quotient_kept",
                "The run this run_until step continues failed with the analytical "
                "Jacobian and was retried with the finite-difference one; this step "
                "used the finite-difference Jacobian from the start.",
            )
            return self._core_run(sim, times, opts)
        # The retry below may replace this attempt, so SUNDIALS' own [ERROR]
        # line for it is not printed (issue #2276): a failure the retry does not
        # take is raised with CVODE's report, and one it takes is logged by it.
        opts.quiet_solver_errors = True
        try:
            return self._core_run(sim, times, opts)
        except RuntimeError as e:
            # Only a CVODE failure is the Jacobian's to rescue. Anything else is
            # bngsim refusing the model or the run, such as an invalid event delay
            # (issue #762) or a sensitivity jump it cannot compose (GH #205, issue
            # #150), and a refusal is not always repeated on the FD retry, which
            # would then return the result the refusal exists to withhold. Those
            # refusals first reached the retry when it was opened to a compiled
            # RHS (issue #874), which is what sensitivity runs mostly use.
            if not any(prefix in str(e) for prefix in _CVODE_FAILURES):
                raise
            # Nor is an output time CVODE will not integrate to, within its
            # roundoff of the start (CV_TOO_CLOSE): a property of the time grid,
            # which the FD retry refuses the same way, after a warning that
            # blamed the rate law (issue #1501).
            if "(CV_TOO_CLOSE)" in str(e):
                raise
            _notices.log(
                logger,
                "jacobian.difference_quotient_retry",
                "analytical Jacobian: CVODE integration failed (%s); "
                "retrying with the finite-difference Jacobian. The rate law is "
                "likely discontinuous in a state variable (e.g. an if() whose "
                "condition crosses a threshold), or its derivative is infinite "
                "where the state sits (e.g. sqrt(S) at S = 0), which "
                "the exact Jacobian cannot represent. Pass jacobian='fd' to skip "
                "this attempt, or jacobian='analytical' to surface the failure. "
                "This Simulator logs only its first retry; each Result's notices "
                "record its own.%s",
                e,
                _undefined_piecewise_clause(str(e), core),
                # Once per Simulator (issue #1722): a batch whose every row
                # retries, which each row now does on its own, said so per row.
                emit=_first_to_say(self, "_ode_jacobian_retry_said"),
            )
            restore()
            opts.jacobian = "fd"
            opts.quiet_solver_errors = False  # the retry's failure is the run's
            try:
                result = self._core_run(sim, times, opts)
            except RuntimeError:
                # Unless the first one says why no Jacobian could help (issue #1630).
                if _POOL_BELOW_DOUBLES in str(e):
                    raise e from None
                raise
            # Only once FD has actually succeeded: a model that fails on both
            # (genuinely unintegrable) keeps surfacing its error every run. And
            # only of this Simulator's own run, which a run_until step continues;
            # a batch row's retry is its own (issue #1722).
            if own:
                self._ode_jacobian_fell_back = True
            return result
        finally:
            # Of this attempt only: the caller's opts may run again.
            opts.quiet_solver_errors = False

    def _continues_the_fell_back_run(self, times, core) -> bool:
        """Whether a run over *times* starts exactly where the run that fell back
        left the model (issue #1722): no run since, by this Simulator or another,
        at its end time, from its end state, at its parameter values."""
        anchor = self._ode_fell_back_end
        if anchor is None:
            return False
        end, params = anchor
        return (
            self._model._last_run_end is end
            and float(times.t_start) == end[0]
            and _same_values(np.asarray(core.get_state(), dtype=np.float64), end[1])
            and _same_values(np.asarray(core.get_param_values(), dtype=np.float64), params)
        )

    @_notices.collected
    def run(
        self,
        t_span: tuple[float, float] | None = None,
        n_points: int = 101,
        # Issue #1700: catch-alls for a wrong call only, so the error can name the
        # keyword it meant (RoadRunner's run(0, 10, 11), BioNetGen's t_end= and
        # n_steps=). Typed NoReturn so a type checker still refuses one, and left
        # out of the signature run.__signature__ shows.
        *_extra: NoReturn,
        sample_times: list[float] | None = None,
        seed: int | None = None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        max_step: float | None = None,
        timeout: float | None = None,
        steady_state: bool = False,
        steady_state_tol: float | None = None,
        carry_sensitivities: bool = False,
        start: Literal["live", "initial"] | None = None,
        record: Literal["all", "species"] = "all",
        max_sim_steps: int | None = None,
        stop_if: str | None = None,
        output_step_interval: int | None = None,
        **_foreign: NoReturn,
    ) -> Result:
        """Run a simulation.

        The run starts from the model's live state, which each run writes its
        end state back to: a second ``run()`` continues from where the first
        one ended, as BNG2.pl's successive ``simulate`` actions do, unless the
        model is reset in between. ``start`` chooses, and
        :attr:`Result.started_from` records, which start a run had (issue
        #1701).

        Parameters
        ----------
        t_span : tuple[float, float], optional
            ``(t_start, t_end)`` time interval. Default ``(0, 100)``. With
            ``sample_times`` too, the run integrates over ``t_span`` and
            reports at ``sample_times``, as SciPy's ``solve_ivp`` does
            with ``t_span`` and ``t_eval`` (issue #2012).
        n_points : int
            Number of output time points (including t_start).
        sample_times : list[float], optional
            Explicit output time points, in place of ``n_points``. Must
            contain at least 2 values, all finite. Values are sorted
            automatically. A time may repeat, as replicate measurements
            do (``[0, 0, 0, 5, 5, 5]``): each copy is a row of its own,
            and the copies are equal.

            With ``t_span`` given too, the run integrates from
            ``t_span[0]`` to ``t_span[1]`` and reports at these times,
            each of which must lie in ``t_span`` (one outside it raises
            :class:`bngsim.UsageError`): ``run(t_span=(0, 10),
            sample_times=[5, 10])`` reports the state at 5 and at 10 of a
            run from 0, and leaves the model at 10. Stop conditions are
            checked at the reported rows only, so one that holds only after
            the last sample time is not seen, though the run goes on to
            ``t_span[1]``. A ``steady_state=True`` run that first meets the
            criterion at ``t_span[1]``, past the last sample time, keeps that
            row too, the steady state it stopped at.

            Without ``t_span``, the sample times set the interval as well
            as the grid: the run starts at the first sample time and ends
            at the last, so ``sample_times=[5.0, 10.0]`` integrates over
            ``[5, 10]`` from the model's live state, which is its initial
            conditions on a first run, and never sees ``[0, 5]``. Pass
            ``t_span``, or the start time as the first entry, whenever the
            pre-history matters.
        seed : int, optional
            Random seed for stochastic methods. When omitted (or
            ``None``), bngsim draws a fresh seed from system entropy
            so consecutive ``run()`` calls produce independent
            trajectories. Pass an explicit integer for reproducibility,
            from 0 to 2**64 - 1, or to 2**32 - 1 under NFsim, whose
            generator reads 32 bits (issue #1515); a seed outside its
            range raises ``ValueError``. The actual seed used is exposed
            via ``Result.seed``. For ``method="ode"`` it orders only
            simultaneous equal-priority events (GH #242).
        rtol : float, optional
            Relative tolerance for ODE solver. Default ``1e-8``.
        atol : float, array_like, ``"auto"``, ``"tracking"``, TrackingAtol, or ExactAtol, optional
            Absolute tolerance for the ODE solver. A float, or the default
            ``1e-8`` where none is given, is a **ceiling**: each species takes
            ``min(atol, rtol * max(|x_i|, floor))`` from the state the run
            starts from (a :meth:`run_until` step keeps the one its trajectory
            started with), where ``floor`` is the smallest value of a species
            the solver integrates, but not under 1e-6 of the largest (issue
            #1420). A species below the floor keeps its own value wherever
            ``rtol`` of it is more than double precision resolves beside the
            largest (issue #1439). That is the number itself wherever the number is a
            tolerance for the species, and in a model of counts, whose species
            start at 0 or at least 1, it is the scalar on the scalar's path. In
            a model in molar units it is what keeps a species at 1e-9 from
            running under the noise floor. Where the default still cannot scale
            a species, as in a model whose species all start at 0,
            :class:`bngsim.AtolScaleWarning` names it.

            A :class:`bngsim.ExactAtol` holds every species to its value
            exactly, the scalar tolerance CVODE has always taken
            (``CVodeSStolerances``), as a float was read before issue #1420.
            An array of ``n_species`` values, ordered
            like :attr:`Model.species_names`, is a **per-species** tolerance
            (``CVodeSVtolerances``, issue #196) — entry ``i`` is the absolute
            tolerance for species ``i``. A wrong-length array raises
            :class:`ValueError`; it is never broadcast or truncated, because
            the consequence of guessing is species ``i`` held to the number
            written for species ``j``.

            ``"auto"`` derives the vector from the model's own current state as
            ``rtol * max(|y_i|, floor)`` — see :meth:`auto_atol`, which returns
            the same array so it can be inspected or adjusted first. Note the
            *current* in that sentence: if you need a tolerance that is a
            constant of the model rather than of the point being integrated —
            a fit that moves initial conditions is the case — derive it once
            with :func:`bngsim.derive_atol` from the state you chose and pass
            that array here instead of ``"auto"``.

            A per-species tolerance is what a model spanning decades of species
            magnitude needs: one scalar cannot be a tolerance for a species at
            1e-09 and one at 1e+01 at the same time, and picking either end
            makes the model unintegrable or leaves the small species under the
            noise floor.

            ``"tracking"`` (or :class:`bngsim.TrackingAtol`, which is the same
            thing with the depth and ceiling spelled out) is the third mode,
            issue #213. It hands CVODE an error-weight function
            (``CVodeWFtolerances``) that re-evaluates the vector above against
            the state being integrated, so a species that starts at order one
            and **decays** to something tiny keeps a tolerance that means
            something for it. A vector says which species; this says when. It
            costs steps — roughly 4x on a pure decay resolved twelve decades
            down — and it is the difference between an answer and noise for the
            species it is about.

            Passing a float leaves the run on exactly the code path it was on
            before, bit for bit. Neither of the other two is the same thing: a
            *constant* vector is the same tolerance reaching CVODE through
            ``CVodeSVtolerances``, and a depth-0 ``TrackingAtol`` is the same
            tolerance again through ``CVodeWFtolerances``. All three compute the
            same error weights by differently contractable expressions, so they
            agree to about one ulp rather than exactly.
        max_steps : int, optional
            Max internal solver steps per output point.
            Default ``10000``.
        max_step : float, optional
            ODE-only. Upper bound on a single internal integrator step
            (time units). ``None`` (default) leaves the step
            unconstrained, except that a model loaded from SBML with a
            periodic ``floor()``/modulo dosing schedule auto-applies a
            bound that keeps the integrator from stepping over a narrow
            dose pulse (GH #88). Pass an explicit value to override that
            (or to bound any model); ``<= 0`` disables the bound.
        timeout : float, optional
            Wall-clock budget in seconds. When set (and positive), the
            simulator raises :class:`bngsim.SimulationTimeout` if
            elapsed wall-clock time exceeds this limit. ``None`` or
            ``<= 0`` disables the budget. Supported on every backend
            (ODE/SSA/PSA/NFsim/RuleMonkey); RuleMonkey polls every
            ~1024 SSA events via its upstream cancellation hook.
            Partial results are not attached to the timeout exception.
        steady_state : bool, optional
            ODE-only. When ``True``, the integrator checks
            ``||f(t,y)||_2 / n_species`` after recording each output
            point and stops once it falls below ``steady_state_tol``.
            The returned :class:`Result` is truncated to only the rows
            actually integrated (BNG2.pl ``simulate({steady_state=>1})``
            parity, i.e. ``run_network -c``). Default ``False``.
            ``Result.solver_stats["steady_state_reached"]`` reports
            whether the criterion fired before ``t_end``.
            A model that reads the time, or that has an event, is integrated
            to the end of its span whatever this says, and is never marked
            steady (issue #710): the criterion is of the right-hand side at
            one instant, which for such a model says nothing of the next.
        steady_state_tol : float, optional
            Tolerance for the ``steady_state`` check above. ``None`` or
            ``<= 0`` falls back to ``atol`` (matching BNG2.pl, which
            reuses the integrator atol as the steady-state cutoff) — the
            *scalar* atol, also when a per-species vector is in force, since
            ``||f(t,y)||_2 / n_species`` is one norm over every species and has
            no per-species reading. Say what "steady" means explicitly when
            running with a vector.
        carry_sensitivities : bool, optional
            ODE-only, pre-equilibration (GH #210, ADR-0052). When ``True``
            and this run continues a carried-over species state from a
            prior ``run()`` on the same persistent ``Simulator`` (a
            two-phase equilibrate-then-measure protocol with no reset
            between phases), the forward-sensitivity initial conditions
            ``yS(0)`` are seeded from the prior phase's final
            steady-state sensitivity ``dx_ss/dθ`` instead of a fresh
            start. This makes ``output_sensitivities()`` correct across
            the pre-equilibration boundary: the measurement phase's IC is
            ``x_ss(θ)``, so ``∂x(0)/∂θ`` is the equilibration
            sensitivity, not zero. Requires the equilibration phase to
            have been run on the same ``Simulator`` with the same
            ``sensitivity_params`` (and no reset). A species set between
            the phases with :meth:`Model.set_concentration` starts from 0,
            or from the row :meth:`Model.declare_ic_sensitivity` gives, and
            the others from the carried derivative (issue #1950). Requesting
            sensitivities on a carried-over state **without** this flag
            raises (no silent wrong derivatives); a fresh single run is
            unaffected. Default ``False``.
        start : {"live", "initial"}, optional
            Where the run starts (issue #1701).

            - ``None`` (default): from the model's live state, as ``"live"``
              does, with one check. Where the model holds exactly the state
              the last run left, that state is not its initial conditions, and
              this run starts before the time that run ended at, a
              :class:`bngsim.LiveStartWarning` says so before the run
              integrates. Running ``t_span=(0, 5)`` twice is the case: the
              second run starts where the first ended, at ``t = 0`` again. A
              run at or after that time continues it (``t_span=(5, 10)`` after
              it), and a state changed since to other values (by
              ``set_concentration``, ``set_state``, ``restore_concentrations``)
              is one the caller chose: neither is warned of.
            - ``"live"``: from the live state, with no warning. Say so where a
              run continues an earlier one on purpose: an
              equilibrate-then-stimulate protocol that changes a parameter
              between two runs from ``t = 0``.
            - ``"initial"``: from the model's initial conditions. The run
              calls :meth:`Model.reset` first, which restores them, or the
              last unlabeled :meth:`Model.save_concentrations`, and leaves
              parameters as they are. A run that raises before it has a result
              undoes the reset. Not with ``carry_sensitivities=True``, which
              continues a state by definition.

            Whatever this says, :attr:`Result.started_from` reads
            ``"initial"`` or ``"live"`` by what the state was, and
            :attr:`Result.start_state_sha256` holds its digest. A run that
            ``carry_sensitivities=True`` continues is not warned of, nor a
            sensitivity run the engine refuses for its carried start.
        record : {"all", "species"}, optional
            What the run records at each row (issue #2164). ``"all"`` (the
            default): the time, the species, the observables and the
            functions. ``"species"``: the time and the species, with
            ``observables`` and ``expressions`` empty (no columns, no names)
            and their output sensitivities with them. The species are those
            of an ``"all"`` run, and the run takes the same steps. ODE only.

            A row's observables and functions cost more than the
            integration on a model with many functions, and a run that reads
            only the species need not evaluate them. A run the solver takes
            through no switch then skips them at every row: one with no
            events, no sensitivities, no switch in the model's functions or
            rules it must stop at (an ``if()`` or ``piecewise`` on the time, or
            in an SBML model on the state), no crossing stop and no JAX
            Jacobian. It still evaluates what it reads itself: a species an
            assignment rule sets (from the rule's observable, where the rule is
            a sum of species, summed as a full run sums it, bit for bit), a
            compartment whose size changes, or a stop condition. Every other
            run evaluates them as before and leaves them out of the result
            (issue #2197).

        max_sim_steps : int, optional
            SSA and PSA only (issue #2352): a cap on the number of reactions
            the run fires, counted from the start of the run, under the name
            BNG2.pl's ``simulate`` gives it (``run_network -M``). In PSA a
            firing is a scaled firing. A run that reaches the cap ends at
            that firing and returns its result without raising:
            :attr:`Result.ended_by` reads ``"max_sim_steps"``, the rows at
            the grid's times before the firing are followed by one last row
            at the firing's time, holding the state after it, and the model
            is left at that state and time. With the same ``seed``, the rows
            at the grid's times are those of the run without the cap. A run
            that ends before it fires that many runs as it does without the
            cap, and its ``ended_by`` is ``None``. An event or a rate rule
            is not a firing; the events the last firing triggers at its time
            run before the run ends.

            ``None`` (default) sets no cap. A value must be a whole number,
            1 or more: ``run_network`` reads 0 as "fire nothing" and floors
            a fraction, and neither reading is taken here. Refused together
            with a stop condition (:meth:`add_stop_condition`), which is
            asked at the grid's rows.

        stop_if : str, optional
            SSA and PSA only (issue #2352): a condition the run ends at,
            under the name BNG2.pl's ``simulate`` gives it (``run_network
            --stop_cond``). It is a BNGL expression, written as a function's
            body is, over the model's observables, parameters, functions and
            ``time()``: ``"A_tot >= 100"``, ``"time() > 5 && B_tot < k"``. It
            holds where its value is not zero, a NaN included, as in
            BNG2.pl.

            The condition is asked once before the first firing and then
            after each firing (in PSA, each scaled firing), once the events
            the firing triggers at its time have run. Where it holds, the run
            ends there and returns its result without raising:
            :attr:`Result.ended_by` reads ``"stop_if"``, and the model is
            left at that state and time. A condition that holds before the
            first firing ends the run at its start, and the result is its
            first row alone. One that holds after a firing ends the run at
            that firing: the rows at the grid's times before it are followed
            by one last row at the firing's time, holding the state after it.
            Between firings it is not asked, so a condition that becomes true
            while nothing fires (the clock passing a time, an event, a rate
            rule) ends the run at the next firing, if there is one, as in
            ``run_network``. With the same ``seed``, the rows before the end
            are those of the run without the condition, and a run whose
            condition never holds is that run.

            ``None`` (default) sets no condition. Given together with
            ``max_sim_steps``, the run ends at whichever comes first, and
            a firing that meets both reads ``"stop_if"``. Refused together
            with a stop condition (:meth:`add_stop_condition`), which is
            asked at the grid's rows and raises ``StopConditionMet``, and on a
            model with a concentration species in a compartment whose size
            moves during the run, whose stored count the condition would read
            (issue #1464).

        output_step_interval : int, optional
            SSA and PSA only (issue #2352): with ``output_step_interval=N``
            the run also writes a row every N firings, counted from the start
            of the run, under the name BNG2.pl's ``simulate`` gives it
            (``run_network -I``). In PSA a firing is a scaled firing; an
            event or a rate rule is not one. The N-th, 2N-th, ... firing each
            has a row at that firing's time, holding the state after it (and
            after the events it triggers at that time), among the rows at the
            grid's times, in time order. So the result has more rows than
            ``n_points`` or ``sample_times`` ask for, at times that are not
            on the grid and that differ from seed to seed:
            ``Result.ssa_diagnostics["n_output_step_rows"]`` counts them, and
            ``np.isin(result.time, grid)`` picks the grid's rows. With the
            same ``seed``, the rows at the grid's times are those of the run
            without the argument. Where a firing's time is a grid time, as it
            can be far from time 0, where firing times round onto the grid,
            two rows share that time.

            The firing ``max_sim_steps`` or ``stop_if`` ends the run at has
            the one row that end gives it. With ``t_span`` beside
            ``sample_times`` the firings are still counted from the start of
            the run, at ``t_span[0]``, and all their rows are in the result,
            those before the first sample time and after the last too, as in
            BNG2.pl.

            Each row costs what a grid row costs, 8 bytes a column, and a
            small N on a long run writes one for every few firings:
            ``max_sim_steps`` or ``timeout`` bounds such a run.

            ``None`` (default) writes the grid's rows alone. A value must be
            a whole number, 1 or more: ``run_network`` reads 0 as a step
            limit that never advances and floors a fraction, and neither
            reading is taken here. Refused together with a stop condition
            (:meth:`add_stop_condition`), which is asked at the grid's rows.

        Returns
        -------
        Result
            Simulation results with time, species, observables.

        Raises
        ------
        SimulationError
            If the solver fails.
        SimulationTimeout
            If ``timeout`` is set and the wall-clock budget is exceeded.
        StopConditionMet
            If a stop condition triggers (partial result attached).
        ValueError
            If t_span, n_points or sample_times are invalid (a time that is
            not finite, ``t_end <= t_start``, ``n_points < 2``, fewer than two
            sample times, a sample time outside a ``t_span`` given with them;
            for an ODE run, a grid of three or more points
            whose length is past the largest double, or a run whose step or
            clock CVODE takes past it before the run ends, which it cannot
            step through), if ``record`` is not ``"all"`` or ``"species"``,
            or ``"species"`` with a method other than ``"ode"``, if ``start`` is
            not ``None``, ``"live"`` or ``"initial"``, or ``"initial"`` with
            ``carry_sensitivities=True``, or if output sensitivities
            were requested (``sensitivity_params`` / ``sensitivity_ic``,
            including the ``carry_sensitivities`` path) on a model that
            contains events. Events reinitialise the CVODE state
            discontinuously without a matching forward-sensitivity
            reinitialisation, so derivatives go silently stale at and after an
            event; bngsim refuses rather than return wrong numbers (GH #205).
            Discontinuity triggers (forcing pulses / piecewise-time dosing)
            do not jump state and are unaffected.
        """
        if _extra or _foreign:
            raise call_error("run", _SIGNATURES["run"], locals(), _extra, _foreign)
        from bngsim._bngsim_core import TimeSpec

        began = time.perf_counter()  # the record's wall time (issue #1703)
        times = TimeSpec()
        sorted_times: list[float] | None = None
        # Issue #2012 — the rows the grid holds that the caller did not ask
        # for: t_span's start before the first sample time, its end after the
        # last.
        lead = trail = n_grid = 0

        # Issue #1504 — every time finite, before anything is sorted or run: a
        # NaN or inf target sent CVODE toward a time it never reaches, inside one
        # CVode call that `timeout=` cannot interrupt.
        if sample_times is not None:
            sorted_times = normalize_sample_times(sample_times)
            # Issue #2012 — a t_span given beside them is the interval, and the
            # sample times what is reported in it, as SciPy's t_span and t_eval
            # are. It was dropped without a word, and the run started at the
            # first sample time from the state meant for t_span[0].
            span: tuple[float, float] | None = None
            if t_span is not None:
                span = validate_time_span(t_span, 101)[:2]
            grid, lead, trail = sample_grid(
                sorted_times,
                None if span is None else span[0],
                None if span is None else span[1],
                span=f"t_span={span!r}",
            )
            n_grid = len(grid)
            times.sample_times = grid
            times.t_start = grid[0]
            times.t_end = grid[-1]
            times.n_points = n_grid
            t_start = times.t_start
            t_end = times.t_end
            n_points = len(sorted_times)
        else:
            t_start, t_end, n_points = validate_time_span(
                DEFAULT_T_SPAN if t_span is None else t_span, n_points
            )
            times.t_start = t_start
            times.t_end = t_end
            times.n_points = n_points

        # Normalize the timeout kwarg. None or non-positive disables the
        # wall-clock budget (C++ side reads 0.0 as inactive).
        timeout_seconds: float = 0.0
        if timeout is not None:
            timeout_seconds = float(timeout)
            if timeout_seconds < 0.0:
                raise UsageError(f"timeout must be non-negative or None, got {timeout!r}")

        if steady_state and self._method != "ode":
            raise UsageError(
                "steady_state=True is only supported for method='ode' "
                f"(got method='{self._method}'). BNG2.pl ties the steady_state "
                "early-stop to the CVODE integrator only.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        ss_tol_value: float = 0.0
        if steady_state_tol is not None:
            ss_tol_value = float(steady_state_tol)
            if ss_tol_value < 0.0:
                raise UsageError(
                    f"steady_state_tol must be non-negative or None, got {steady_state_tol!r}"
                )

        # Issue #2352 — the cap on an SSA or PSA run's firings, checked before
        # anything changes.
        step_cap = _check_max_sim_steps(max_sim_steps)
        if step_cap is not None:
            if self._method not in ("ssa", "psa"):
                raise UsageError(
                    "max_sim_steps is only supported for method='ssa' and method='psa' "
                    f"(got method='{self._method}'): it caps the reactions a stochastic "
                    "run fires."
                    + (
                        " For an ODE run, max_steps= bounds the solver's internal steps."
                        if self._method == "ode"
                        else ""
                    ),
                    code="usage.method_unsupported",
                    remedies=[use_method("ssa")],
                )
            if self._stop_conditions:
                raise UsageError(
                    "max_sim_steps is refused while stop conditions are registered "
                    "(add_stop_condition): a stop condition is asked at the rows of the "
                    "grid, and a run the cap ends has a last row that is not one of them. "
                    "Call clear_stop_conditions() first, or leave max_sim_steps out.",
                    code="usage.conflicting_arguments",
                )

        # Issue #2352 — the firings between two rows an SSA or PSA run writes
        # at firings, checked before anything changes.
        step_interval = _check_output_step_interval(output_step_interval)
        if step_interval is not None:
            if self._method not in ("ssa", "psa"):
                raise UsageError(
                    "output_step_interval is only supported for method='ssa' and "
                    f"method='psa' (got method='{self._method}'): it writes a row every "
                    "so many reactions a stochastic run fires."
                    + (
                        " For an ODE run, n_points= or sample_times= sets the rows."
                        if self._method == "ode"
                        else ""
                    ),
                    code="usage.method_unsupported",
                    remedies=[use_method("ssa")],
                )
            if self._stop_conditions:
                raise UsageError(
                    "output_step_interval is refused while stop conditions are registered "
                    "(add_stop_condition): a stop condition is asked at the rows of the "
                    "grid, and the rows output_step_interval writes are not among them. "
                    "Call clear_stop_conditions() first, or leave output_step_interval out.",
                    code="usage.conflicting_arguments",
                )

        # Issue #2352 — the condition an SSA or PSA run ends at, checked before
        # anything changes: its text compiled in the model, as the run reads it.
        stop_text = _check_stop_if(stop_if)
        if stop_text is not None:
            if self._method not in ("ssa", "psa"):
                raise UsageError(
                    "stop_if is only supported for method='ssa' and method='psa' "
                    f"(got method='{self._method}'): it is asked after each reaction a "
                    "stochastic run fires."
                    + (
                        " For an ODE run, add_stop_condition() ends the run where a "
                        "condition holds."
                        if self._method == "ode"
                        else ""
                    ),
                    code="usage.method_unsupported",
                    remedies=[use_method("ssa")],
                )
            if self._stop_conditions:
                raise UsageError(
                    "stop_if is refused while stop conditions are registered "
                    "(add_stop_condition): a stop condition is asked at the rows of the "
                    "grid and raises StopConditionMet, and stop_if is asked after each "
                    "firing and returns the result. Call clear_stop_conditions() first, "
                    "or leave stop_if out.",
                    code="usage.conflicting_arguments",
                )
            try:
                self._sim.check_stop_if(stop_text)
            except ValueError as e:
                why = str(e).split(": ", 1)[-1]
                if why.startswith("stop_if is not supported"):
                    raise UsageError(why, code="usage.method_unsupported") from None
                raise UsageError(
                    f"{why}. stop_if is a BNGL expression over the model's observables "
                    f"({', '.join(self._model.observable_names[:6]) or 'none'}"
                    f"{', ...' if len(self._model.observable_names) > 6 else ''}), its "
                    "parameters, its functions and time()."
                ) from None

        # Issue #1701 — where the run starts, checked before anything changes.
        # The reset itself waits for the solve, below.
        if start is not None and start not in _RUN_STARTS:
            # A number is RoadRunner's simulate(start=...), a start time (#1700).
            when = (
                f" A start time goes in t_span: t_span=({start!r}, t_end)."
                if isinstance(start, (int, float)) and not isinstance(start, bool)
                else ""
            )
            raise UsageError(
                f"start must be None, 'live' or 'initial', got {start!r}: 'initial' runs "
                "from the model's initial conditions (Model.reset() first), 'live' from "
                f"the state the model holds now, which is where the last run ended.{when}"
            )
        if start == "initial" and carry_sensitivities:
            raise UsageError(
                "start='initial' with carry_sensitivities=True: a reset discards the "
                "pre-equilibrated state and its dx/dθ that carry_sensitivities "
                "continues. Drop one of them.",
                code="usage.conflicting_arguments",
            )
        # Issue #2164 — what each row records, checked before anything changes.
        if record not in _RUN_RECORDS:
            raise UsageError(
                f"record must be 'all' or 'species', got {record!r}: 'all' records the "
                "species, the observables and the functions at every row, 'species' the "
                "species alone."
            )
        if record == "species" and self._method != "ode":
            raise UsageError(
                "record='species' is only supported for method='ode' "
                f"(got method='{self._method}'): it skips the ODE recorder's "
                "observables and functions at each row.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )

        # GH #205 — event-time output-sensitivity correctness. Events
        # reinitialise the CVODE state discontinuously but the forward-
        # sensitivity vectors are never reinitialised, so derivatives go
        # silently stale at/after an event. Refuse on every sensitivity entry
        # point (single-shot and the carry-over path below). This upgrades GH
        # #210's narrow carry-over warning to a unified hard raise.
        if self._sensitivity_params or self._sensitivity_ic:
            # Issue #708 — first, since what follows asks what the artifact holds.
            self._rebuild_codegen_if_reattached()
            self._raise_if_event_sensitivities()
            # Issue #414 — the rate-law twin: a branch condition whose crossing
            # time moves but which no machinery locates leaves the whole run on
            # CVODES' difference quotient, which drops the saltation jump. Refuse
            # rather than return the flagged-wrong gradient.
            self._raise_if_uncompensated_crossing_sensitivities()
            self._raise_if_param_on_a_kink(self._sensitivity_params)

        # GH #210 — pre-equilibration / carry-over output sensitivities. Only
        # meaningful for the ODE forward-sensitivity path; validate early.
        if carry_sensitivities:
            if self._method != "ode":
                raise UsageError(
                    "carry_sensitivities=True is only supported for method='ode' "
                    f"(got method='{self._method}'). Pre-equilibration output "
                    "sensitivities ride the CVODES forward-sensitivity path.",
                    code="usage.method_unsupported",
                    remedies=[use_method("ode")],
                )
            if not self._sensitivity_params:
                raise UsageError(
                    "carry_sensitivities=True requires sensitivity_params on the "
                    "Simulator: there are no sensitivity columns to seed across the "
                    "pre-equilibration boundary.",
                    code="usage.missing_argument",
                    remedies=[pass_argument("sensitivity_params")],
                )
            core = self._model._core
            if core.has_pending_sensitivity_seed:
                self._refuse_unknown_carried_rows(
                    core.pending_sensitivity_seed(), "carry_sensitivities=True"
                )

        # Resolve the run seed. Stochastic methods draw a fresh seed from entropy
        # when the caller omits one; the ODE path is deterministic except for
        # random tie-breaking among simultaneous equal-priority events (GH #242)
        # and the distrib draws of event assignments (issue #2351), so it uses a
        # FIXED default when unset (reproducible out of the box) and honors an
        # explicit seed for an independent realization. Unset, a run of a model
        # that draws, continuing the model's state, continues its event stream:
        # it takes the seed the last ODE run left (derived from that run's), so
        # a stepped run draws anew at each step; Model.reset() or
        # start="initial" starts it again from the default. A model without a
        # draw keeps the default, as before.
        used_seed: int
        if self._method == "ode":
            if seed is not None:
                used_seed = _check_seed(seed)
            elif start == "initial":
                used_seed = _DEFAULT_EVENT_SEED
            else:
                next_seed = getattr(self._model, "_event_seed_next", None)
                used_seed = _DEFAULT_EVENT_SEED if next_seed is None else next_seed
        else:
            used_seed = _resolve_seed(seed)

        # The seed affects the result — and is worth surfacing / stamping — for any
        # stochastic method, and for an ODE model WITH events (it breaks equal-
        # priority event ties, GH #242). An event-free ODE run is fully
        # deterministic, so its seed is neither logged nor stamped.
        seed_is_meaningful = self._method != "ode" or self._model._core.n_events > 0

        if seed_is_meaningful:
            logger.info(
                "Running %s simulation: t=[%.3g, %.3g], n_points=%d, seed=%d",
                self._method.upper(),
                t_start,
                t_end,
                n_points,
                used_seed,
            )
        else:
            logger.info(
                "Running %s simulation: t=[%.3g, %.3g], n_points=%d",
                self._method.upper(),
                t_start,
                t_end,
                n_points,
            )

        # NFsim on a compartment model takes no parameter write: a changed
        # parameter is refused here, before the start is reset, as its own error
        # (Model.reset() leaves parameters as they are). An XML that could not be
        # read is refused in the run, where parameter_overrides() says so.
        if self._method == "nfsim" and self._xml_compartments:
            from bngsim._network_free_checks import refuse_nfsim_compartment_param_writes
            from bngsim._network_free_params import parameter_overrides

            refuse_nfsim_compartment_param_writes(
                self._xml_compartments,
                parameter_overrides(self._model, self._xml_params),
            )

        # Issue #1701 — the start. start="initial" resets the model here, after
        # every refusal made of the arguments and before anything that reads the
        # state (the atol's scales, the IC seeds); a refusal or failure from here
        # to the solve's result undoes it (_undo_start_reset, below), so a call
        # that raises leaves the model, and with it the clock, as it found them.
        core = self._model._core
        undo_reset = None
        if start == "initial":
            undo_reset = self._capture_start_undo()
            self._model.reset()
        started_from, start_state = _start_record(core)
        # And the parameter values and event state it starts with, for its
        # record (issue #1703), and the species the caller set in it (#2014).
        start_params = _record.parameter_values(self._model)
        start_carry = (core.event_carry(), core.ssa_counts_stored)
        start_set = self._model._start_set(start_state, started_from)
        # A sensitivity run from a carried state is refused by the engine, with
        # its own remedy (carry_sensitivities=True, GH #210; issue #1528), which
        # a warning first would only bury, and stop under `-W error`.
        refused_for_the_carry = self._method == "ode" and (
            (bool(self._sensitivity_params) and core.ic_state_dirty)
            or (bool(self._sensitivity_ic) and core.advanced_since_baseline)
        )
        if (
            start is None
            and started_from == "live"
            and not carry_sensitivities
            and not refused_for_the_carry
        ):
            # Before the solve, so `-W error` stops the run with nothing changed.
            _warn_if_start_restarts_the_clock(
                self._model,
                t_start,
                what="This run",
                remedy=_RUN_REMEDY,
                state=start_state,
                started_from=started_from,
            )

        core_result = None
        # The rows the run walks, and whether the engine was given stop
        # conditions to ask as it goes (issue #2018).
        n_rows = n_grid if sample_times is not None else n_points
        stops_given = False
        # The ∂x(0)/∂θ rows this run seeds, captured where they are built and
        # stamped onto the Result (issue #155). None ⇒ no parameter-sensitivity
        # request, so there is no `parameter` axis to describe.
        ic_seed: dict[str, dict[str, float]] | None = None
        # Tracking depth in force for this run (issue #213), so a solver failure
        # can name it. A tracking tolerance is by far the most likely reason a
        # model that integrated a moment ago suddenly does not, and CVODE's own
        # report — "made no progress", "flag=-3" — says nothing about it.
        track_decades = 0.0
        # The per-species atol the run integrates at, for the warning below: where
        # no caller chose one, the vector the species' scales gave (issue #1420).
        atol_vector: list[float] | None = None
        # What the solver was given, for the record (issue #1703).
        resolved_atol: _ResolvedAtol | None = None
        eff_max_step: float | None = None
        run_rtol: float | None = None
        run_max_steps: int | None = None
        run_jacobian: str | None = None
        try:
            if self._method == "ode":
                from bngsim._bngsim_core import SolverOptions

                # GH #209: warn once if a large model is about to run dense-only
                # purely because this install lacks KLU (not user-forced dense).
                self._maybe_warn_dense_fallback()

                opts = SolverOptions()
                opts.rtol = rtol if rtol is not None else self._rtol
                # Issue #196 — scalar or per-species. The vector is resolved
                # against rtol (an "auto" request scales by it) and against the
                # model's live state, so it is built after rtol is known.
                resolved_atol = self._resolve_atol(
                    self._run_atol(atol, opts.rtol, trajectory=True),
                    opts.rtol,
                    where="run(atol=...)",
                )
                resolved_atol.apply_to(opts)
                atol_vector = resolved_atol.vector
                track_decades = resolved_atol.decades
                opts.max_steps = max_steps if max_steps is not None else self._max_steps
                run_rtol, run_max_steps = opts.rtol, opts.max_steps
                opts.jacobian = self._jacobian
                opts.force_dense_linear_solver = self._force_dense_linear_solver
                opts.force_sparse_linear_solver = self._force_sparse_linear_solver
                opts.klu_ordering = self._klu_ordering
                opts.continues_trajectory = self._continues_trajectory
                # Issue #2164: the rows' observables and functions, where the
                # result keeps them or what is done with it after the run
                # reads them.
                if record == "species":
                    reads_observables, reads_functions = self._outputs_stamp_reads()
                    if not self._stop_conditions:
                        opts.record_observables = reads_observables
                        opts.record_functions = reads_functions
                    # Issue #2553: nor their sensitivities, which a stop
                    # condition does not read.
                    opts.output_sens_observables = reads_observables
                    opts.output_sens_functions = reads_functions
                opts.timeout_seconds = timeout_seconds
                opts.steady_state = bool(steady_state)
                opts.steady_state_tol = ss_tol_value
                opts.carry_sensitivities = bool(carry_sensitivities)
                # Seed of the run's event stream: random equal-priority event
                # tie-breaking (GH #242) and the distrib draws of event
                # assignments (issue #2351).
                opts.event_seed = used_seed
                eff_max_step = self._resolve_max_step(max_step)
                if eff_max_step is not None:
                    opts.max_step_size = eff_max_step
                covered = self._apply_crossing_stops(opts, t_start, t_end)
                if self._codegen_so_path:
                    opts.codegen_so_path = self._codegen_so_path
                if self._codegen_c_source:
                    opts.codegen_c_source = self._codegen_c_source

                # Pass the requested sensitivity parameter / IC species lists to CVODES.
                if self._sensitivity_params:
                    opts.set_sensitivity_params(self._sensitivity_params)
                    ic_seed = self._apply_ic_param_sens_seed(opts, self._model)
                    if carry_sensitivities:
                        # GH #210/#81: this run seeds from the PRIOR phase's
                        # dx/dθ and the engine discards the IC-parameter rows
                        # entirely — the carried state is not at the model's
                        # initial conditions. Reporting the rows just computed
                        # would describe a seed that was never used. There is no
                        # double-count to guard against here either: an `ic`
                        # axis across a carry boundary is refused outright.
                        ic_seed = None
                    self._apply_event_time_sens(
                        opts,
                        self._model._core,
                        t_start,
                        t_end,
                        carried=self._continues_a_run_that_ended_at(t_start, carry_sensitivities),
                        engine_refuses=refused_for_the_carry and not carry_sensitivities,
                    )
                elif self._sensitivity_ic:
                    # An initial-value column moves a counter clock's crossing.
                    self._apply_event_time_sens(
                        opts,
                        self._model._core,
                        t_start,
                        t_end,
                        engine_refuses=refused_for_the_carry and not carry_sensitivities,
                    )
                if self._sensitivity_ic:
                    opts.set_sensitivity_ic(self._sensitivity_ic)
                if self._sensitivity_params or self._sensitivity_ic:
                    opts.set_sensitivity_method(self._sensitivity_method)
                    # Outside the parameter guard: a counter clock's crossing
                    # moves with the clock's own IC axis (issue #725).
                    self._apply_switch_time_sens(
                        opts, self._model._core, t_start, t_end, model=self._model
                    )
                    # Outside the parameter guard on purpose: a *state* crossing
                    # moves every column, initial conditions included (issue
                    # #150 / #144), so an IC-only request needs the jump too.
                    self._apply_state_switch_sens(
                        opts, self._model._core, self._model, covered, t_start
                    )
                else:
                    self._apply_state_switch_roots(opts, self._model, covered)

                # Install the Python callback used for the JAX Jacobian path.
                if self._jacobian == "jax" and self._jax_jac_evaluator is not None:
                    jax_eval = self._jax_jac_evaluator
                    # Build contiguous param array from model
                    model_core = self._model._core
                    param_names = model_core.param_names
                    param_vals = np.array(
                        [model_core.get_param(n) for n in param_names],
                        dtype=np.float64,
                    )

                    def _jax_callback(t, y_arr):
                        """Python callback for CVODE Jacobian.

                        Called from C++ with GIL acquired.
                        Returns flat column-major Jacobian.
                        """
                        return jax_eval(
                            np.asarray(y_arr),
                            t,
                            param_vals,
                        )

                    opts.set_jax_jac_fn(_jax_callback)

                # Issue #2018: the stop conditions the run can ask as it goes.
                stops_given = self._give_stops(opts, self._model, n_rows, lead, trail)
                core_result = self._run_ode_with_jacobian_fallback(times, opts)
                run_jacobian = self._jacobian_used(opts, self._model._core)
            elif self._method == "ssa":
                self._apply_ssa_breakpoints([self._sim], self._model, t_start, t_end)
                stops = self._ssa_stops(self._model, n_rows, lead, trail)
                stops_given = bool(stops)
                core_result = self._sim.run(
                    times,
                    used_seed,
                    timeout_seconds,
                    max_sim_steps=step_cap,
                    stop_if=stop_text,
                    output_step_interval=step_interval,
                    **stops,
                )
            elif self._method == "psa":
                self._apply_ssa_breakpoints([self._sim], self._model, t_start, t_end)
                stops = self._ssa_stops(self._model, n_rows, lead, trail)
                stops_given = bool(stops)
                core_result = self._sim.run_psa(
                    times,
                    used_seed,
                    self._poplevel,
                    timeout_seconds,
                    max_sim_steps=step_cap,
                    stop_if=stop_text,
                    output_step_interval=step_interval,
                    **stops,
                )
            elif self._method == "nfsim" or self._method == "rulemonkey":
                from bngsim._network_free_params import (
                    parameter_overrides,
                    past_the_xmls_digits,
                    refuse_parameters_apart,
                    refuse_parameters_read_two_ways,
                    rulemonkey_loaded,
                    species_amounts,
                )

                # The backend runs on the XML's parameters unless told otherwise:
                # hand it every one the model has changed since it was loaded,
                # afresh at each run, so a value set back to the loaded one runs
                # as the XML has it again (issue #1360). Before the clock's
                # offset, which the clear would drop.
                self._sim.clear_param_overrides()
                overrides = parameter_overrides(self._model, self._xml_params)
                apart = refuse_parameters_apart(
                    self._model,
                    self._xml_params,
                    overrides,
                    settable=not self._xml_compartments,
                )
                if self._method == "rulemonkey" and overrides:
                    loaded = rulemonkey_loaded(self._sim, self._model, self._xml_params)
                    overrides = past_the_xmls_digits(overrides, loaded, self._model._loaded_params)
                    # As one change. RuleMonkey refuses a parameter that
                    # evaluates to NaN, and one at a time a valid point can
                    # pass through one: d = sqrt(b - a) does when a moves
                    # before b (issue #1788, richardposner/RuleMonkey#159).
                    # One the model still derives and holds at NaN goes
                    # second, so that RuleMonkey derives it first: it refuses
                    # it naming its expression, where it would refuse the
                    # value as given. It derives one only from the XML's
                    # expr=, and without that it holds the XML's number: the
                    # second call then refuses the NaN as given.
                    core = self._model._core
                    derived = {
                        name
                        for name, is_expression in zip(
                            core.param_names, core.param_is_expression, strict=True
                        )
                        if is_expression
                    }
                    later = {
                        name: value
                        for name, value in overrides.items()
                        if math.isnan(value) and name in derived
                    }
                    self._sim.set_params(
                        {name: value for name, value in overrides.items() if name not in later}
                    )
                    self._sim.set_params(later)
                    refuse_parameters_read_two_ways(
                        self._sim, self._model, overrides, loaded, apart
                    )
                else:
                    for name, value in (overrides | apart).items():
                        self._sim.set_param(name, value)
                # And its seed amounts, the same way (issue #1373). These outrank
                # a parameter override the species' concentration= reads, as
                # Model.set_concentration outranks the parameter it was set from,
                # so where any parameter goes, every seed species goes with it.
                self._sim.set_species_amounts(
                    species_amounts(
                        self._model,
                        self._xml_seed_species,
                        self._requested_method,
                        every_seed=bool(overrides),
                    )
                )
                if self._method == "rulemonkey" and self._rm_clock_offset:
                    from bngsim._rulemonkey_clock import OFFSET_PARAM

                    # The run's start on the model's clock (issue #1063).
                    self._sim.set_param(OFFSET_PARAM, float(t_start))
                core_result = self._sim.run(times, used_seed, timeout_seconds)
            else:
                raise ValueError(f"Unknown method: {self._method}")
        except _PASSED_THROUGH + _ONCE_PLAIN as e:
            # Already a typed bngsim exception (raised via the C++ translator)
            # — pass through unchanged so callers can classify wall-clock
            # terminations, and a refusal by name (#1313), distinctly from
            # solver errors.
            #
            # SensitivityUnsupportedError:
            # Same reason, one regime over: a DECLARED refusal to differentiate a
            # construct is not a solver failure, and wrapping it in
            # SimulationError would destroy exactly the distinction issue #320
            # typed it to preserve. This clause is load-bearing *because* the
            # class inherits RuntimeError (via BngsimError) as well as
            # ValueError: before it was typed the refusal was a plain ValueError
            # and fell past the RuntimeError arm below untouched, so adding the
            # BngsimError base silently routed it INTO the wrapper. Only the
            # switch-time site (_switch_sensitivity, issue #48) raised from
            # inside this try — the event and codegen refusals are raised during
            # setup and never reach here — which is why one site regressed and
            # the other two did not. The solver's own refusal where the state
            # leaves a rate-law equality (issue #1279) arrives here typed too.
            self._undo_start_reset(undo_reset)
            if isinstance(e, _PASSED_THROUGH):
                self._say_why_on_failure(e)
            raise
        except RuntimeError as e:
            self._undo_start_reset(undo_reset)
            raise self._say_why_on_failure(
                SimulationError(f"Simulation failed: {e}{_tracking_hint(track_decades)}")
            ) from e
        except BaseException:
            # A refusal of an argument read against the start (an atol of the
            # wrong length, issue #1701), or an interrupt.
            self._undo_start_reset(undo_reset)
            raise

        # Issue #2012 — the run walked t_span's ends to integrate all of it;
        # the caller asked for the sample times only. Dropped from the core, so
        # every block the Result reads (state, raw expressions, the .gdat
        # writer) holds the same rows. Where the solve left off is read first:
        # t_span[1], or the row a steady-state stop ended on.
        left_off: float | None = None
        ended = stops_given and _ended_on_a_stop(core_result, n_rows)
        if lead or trail:
            left_off = float(core_result.time[-1])
            drop_added_rows(core_result, n_grid, lead, trail)

        # Stamp the seed on the Result when it identifies the realization (any
        # stochastic method) or drives ODE equal-priority event tie-breaking
        # (GH #242). An event-free ODE run stays seed-less (Result.seed is None),
        # preserving the "ODE is deterministic" contract (test_ode_seed_is_none).
        result = self._stamp(
            Result(core_result, _take_sensitivities=True),
            seed=used_seed if seed_is_meaningful else None,
            ic_seed=ic_seed,
        )
        result._started_from = started_from
        result._start_state = start_state
        if self._method == "ode" and core.events_draw:
            # The seed a run continuing this state starts its event stream from
            # (issue #2351); Model.reset() clears it.
            self._model._event_seed_next = derived_seeds(used_seed, 2)[1]
        self._record_run(
            result,
            start_params,
            began=began,
            t_start=t_start,
            t_end=t_end,
            n_points=n_points,
            sample_times=sorted_times,
            timeout=timeout,
            rtol=run_rtol,
            atol=atol,
            resolved=resolved_atol,
            max_steps=run_max_steps,
            max_step=eff_max_step,
            steady_state=steady_state,
            steady_state_tol=ss_tol_value,
            carry_sensitivities=carry_sensitivities,
            start=start,
            jacobian=run_jacobian,
            carry=start_carry,
            concentrations_set=start_set,
            record=record,
            max_sim_steps=step_cap,
            stop_if=stop_text,
            output_step_interval=step_interval,
        )

        # Issue #553 — the interactive clock moves with the state, here, rather
        # than in the caller after run() returns. The backend has written the
        # end-of-span concentrations into the model by this point, so from here
        # on ``current_time`` names the state the model actually holds. Both
        # steps below can raise *after* that write — _check_stop_conditions
        # always does when a condition triggers, and _warn_ssa_boundary does
        # under `-W error` — and a caller-side assignment is skipped when they
        # do, leaving the clock behind an advanced model: the next run_until
        # then labels its Result from the stale time while integrating the
        # already-advanced state, a trajectory whose time axis does not match
        # its own first row.
        #
        # ``result.time[-1]`` rather than ``t_span[1]``: it is where the solve
        # actually left off, which is the same number for an ordinary run and
        # the right one when ``sample_times`` or ``steady_state=True`` decides
        # the final output time instead. A run given both reports at sample
        # times and goes on to t_span[1] (issue #2012): the state is that
        # time's, after the last row reported.
        if result.n_times:
            self._current_time = float(result.time[-1]) if left_off is None else left_off
            # Issue #1701 — and the model records the state the run left with
            # its time, which the next run's start is compared with. Only where
            # the run wrote its end state back: a network-free run starts from
            # the model's state each time and leaves it as it was, so a second
            # one over the same span is a second run from the same start.
            if self._method in ("ode", "ssa", "psa"):
                end_state = np.ascontiguousarray(self._model._core.get_state(), dtype="<f8")
                end_state.setflags(write=False)  # shared by clones, never written
                self._model._last_run_end = (self._current_time, end_state, self._clock_token)
                self._model._last_run_reached = (self._current_time, end_state)
                if self._ode_jacobian_fell_back:
                    # This run fell back, or continued one that did: a run_until
                    # step from exactly here keeps FD (issue #1722).
                    self._ode_fell_back_end = (
                        self._model._last_run_end,
                        np.asarray(self._model._core.get_param_values(), dtype=np.float64),
                    )

        # GH #198 — attach the expression output-sensitivity support map so a
        # selector for an unsupported global function raises the specific reason
        # (unsupported construct / deferred table function) rather than a bare
        # empty-block error. Only meaningful on a sensitivity run.
        if self._sensitivity_params or self._sensitivity_ic:
            result._expression_sens_support = self._expression_sens_support()

        # GH #110 — surface SSA literal-rate-law boundary events as one warning
        # each (filterable via bngsim.SsaBoundaryWarning). The structured counts
        # stay on result.ssa_diagnostics regardless of warning filters. No-op on
        # non-SSA backends (counts are zero there).
        self._warn_ssa_boundary(result)
        if self._method in ("nfsim", "rulemonkey"):
            from bngsim._rounding import warn_rounded_seeds

            # The seed amounts this run rounded, as an SSA run warns of its own.
            warn_rounded_seeds(self._sim, "NFsim" if self._method == "nfsim" else "RuleMonkey")
        if self._atol_is_default(atol):
            self._warn_atol_above_scale([result], "ODE run", atol_vector)

        # Check stop conditions on the result
        if self._stop_conditions:
            try:
                self._check_stop_conditions(result, ended=ended)
            except StopConditionMet as met:
                if record == "species" and isinstance(met.result, Result):
                    met.result._drop_outputs()
                raise
        # Issue #2164 — after the passes above, which may read them.
        if record == "species":
            result._drop_outputs()

        logger.info(
            "Simulation complete: %d steps, %d RHS evals",
            result.solver_stats.get("n_steps", 0),
            result.solver_stats.get("n_rhs_evals", 0),
        )

        return result

    # A species below atol is one the run controls no error of. It matters
    # where it is a part of the model's own scale, at least this fraction of the
    # largest species (issue #1361); in a model of molecule counts, a species
    # that stays near 0 is rounding, 1e-17 of the rest, and is left alone. The
    # default atol's floor is the same share (issue #1420): a species below it
    # is held as though it were at it, unless rtol of its own value is more
    # than double precision resolves beside the largest (issue #1439).
    _ATOL_SCALE_RELEVANT = 1e-6

    def _atol_is_default(self, atol: AtolLike | None) -> bool:
        """Whether an ODE call given *atol* runs at the default scalar, which no
        caller chose: neither the call nor :meth:`set_tolerances` gave one."""
        return (
            self._method == "ode"
            and atol is None
            and not self._atol_set
            and self._atol_vec is None
            and self._atol_track is None
        )

    def _warn_atol_above_scale(
        self,
        results: Iterable[Result],
        call: str,
        atol: Sequence[float] | None = None,
        *,
        per_result: Sequence[Sequence[float] | None] | None = None,
    ) -> None:
        """Warn when the default ``atol`` is above species that matter in the
        ODE runs of one call (issue #1361).

        ``atol`` is the per-species tolerance the runs integrated at, ordered
        like :attr:`Model.species_names`, or ``None`` for the scalar. A species
        whose every value on the run is below its own has its error controlled
        by nothing but the tolerance. At the scalar ``1e-8`` a binding model of
        species near 1e-9 M returned a concentration of -8.7e-10 for 4.1e-10 at
        t = 5000, and BIOMD0000000002, whose ligand is at 1e-5 M and whose
        complexes peak at 3e-10 to 7e-9 M, errors of 1e-2. Since the default
        takes each species' scale from the start (:meth:`_run_atol`, #1420),
        what is left is a species that starts at 0, or below every scale the
        start gives, in a model where no species starts small: one whose species
        all start at 0 runs at the scalar. Asked only where
        :meth:`_atol_is_default` holds, and only of a species the solver
        integrates that reaches at least ``_ATOL_SCALE_RELEVANT`` of the largest
        such species of its run. A ``$``-fixed species or an assignment-rule
        target (``species_is_fixed`` both) is no such species: its value is not
        integrated, so no tolerance makes it wrong.

        ``per_result`` is one such tolerance per result, in place of ``atol``,
        where each run took its own from its own start (issue #1660).

        One warning per call, naming the species of every run: a scan or batch
        of 100 rows is one hazard, not 100. The text carries nothing that moves
        from run to run, so the warnings module shows it once per call site, and
        a loop of ``run_until`` steps or a fit's evaluations does not repeat it.
        """
        model = self._model._core
        held = {
            name
            for name, fixed in zip(model.species_names, model.species_is_fixed, strict=True)
            if fixed
        }
        results = list(results)
        if per_result is None:
            per_result = [atol] * len(results)
        found: dict[str, None] = {}  # ordered, and no list scan per species
        # Each result's own, for its notice (issue #1703): a batch row that
        # held every species to its scale is not told of another row's.
        own_hits: list[tuple[Result, list[str]]] = []
        for result, vector in zip(results, per_result, strict=True):
            own = dict(zip(model.species_names, vector, strict=True)) if vector is not None else {}
            species = np.asarray(result._species, dtype=np.float64)
            if species.ndim != 2 or species.size == 0:
                continue
            free = np.array([n not in held for n in result._species_names], dtype=bool)
            if free.size != species.shape[1]:
                continue
            limits = np.array([own.get(n, self._atol) for n in result._species_names])
            # A non-finite sample is no scale; np.nanmax would also warn on a
            # column that holds nothing else (an assignment rule at 1/0).
            peaks = np.max(np.abs(species), axis=0, initial=0.0, where=np.isfinite(species))
            largest = float(peaks.max(initial=0.0, where=free))
            below = (
                free
                & (peaks > 0.0)
                & (peaks < limits)
                & (peaks >= self._ATOL_SCALE_RELEVANT * largest)
            )
            hit = [name for name, flag in zip(result._species_names, below, strict=True) if flag]
            found.update((name, None) for name in hit)
            if hit:
                own_hits.append((result, hit))
        if not found:
            return
        several = len(results) > 1
        if several:
            for result, hit in own_hits:
                _notices.add(
                    result,
                    _notices.Notice(
                        AtolScaleWarning.__name__,
                        "atol.below_scale",
                        self._atol_scale_message(hit, call),
                    ),
                )
        # One warning for the call, naming the species of every result. Of a
        # batch or a scan, each result that holds one has its notice above.
        _notices.warn(
            self._atol_scale_message(list(found), call),
            AtolScaleWarning,
            code="atol.below_scale",
            stacklevel=_notices.OUTSIDE,
            record=not several,
        )

    def _atol_scale_message(self, names: list[str], call: str) -> str:
        """The :meth:`_warn_atol_above_scale` warning, of *names*."""
        shown = ", ".join(repr(n) for n in names[:5]) + (
            f" and {len(names) - 5} more" if len(names) > 5 else ""
        )
        return (
            f"{len(names)} species of this {call} stay below their absolute tolerance "
            f"(atol={self._atol:g} or less) throughout, while reaching at least "
            f"{self._ATOL_SCALE_RELEVANT:g} of the largest species: {shown}. The run "
            "controls no error of these, so their trajectories can be wrong by their own "
            "size, or negative, with no solver error. The default atol takes each "
            "species' scale from the state the run starts from, and these start at 0 or "
            "below every scale that state gives; pass atol='tracking' (a tolerance that "
            "follows each species' magnitude), or an atol well below these species."
        )

    # ─── Batch ──────────────────────────────────────────────────────

    @_notices.collected
    def run_batch(
        self,
        t_span: tuple[float, float] = (0.0, 100.0),
        n_points: int = 101,
        # Issue #1700: catch-alls for a wrong call only, as on run().
        *_extra: NoReturn,
        params: Sequence[dict[str, float]] | None = None,
        seed: int | None = None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        max_step: float | None = None,
        num_processors: int | None = None,
        squeeze: bool = False,
        timeout: float | None = None,
        steady_state: bool = False,
        steady_state_tol: float | None = None,
        **_foreign: NoReturn,
    ) -> list[Result] | Result:
        """Run a batch of simulations over parameter sets.

        For each parameter set:
        1. Clone the model (independent copy)
        2. Apply parameters via ``set_params``
        3. Reset species to initial conditions
        4. Run the simulation (GIL released during each run)
        5. Collect the result

        Step 3 starts each point from the initial conditions (:meth:`Model.reset`),
        not from the model's current state, and warns where the two differ
        (issue #1362).

        Parameters
        ----------
        t_span : tuple[float, float]
            ``(t_start, t_end)`` time interval for each simulation.
        n_points : int
            Number of output time points per simulation.
        params : sequence of dict[str, float]
            Parameter sets. Each dict maps parameter names to values.
        seed : int, optional
            Base random seed for stochastic methods. Simulation 0 uses
            ``base_seed`` itself and simulation *i* > 0 a seed drawn from
            numpy's ``SeedSequence(base_seed)``, so batches from nearby bases
            share nothing (issue #1365); the seeds of one batch are distinct.
            When omitted (or ``None``), ``base_seed`` is drawn fresh from
            system entropy on each call so consecutive batches produce
            independent trajectories. The actual per-sim seed is
            exposed via ``Result.seed`` on each result; simulation 0's is the
            base, so ``seed=results[0].seed`` reruns the whole batch.
        rtol : float, optional
            Relative tolerance for ODE solver.
        atol : float or array_like or ``"auto"``, optional
            Absolute tolerance for the ODE solver — scalar, or one value per
            species ordered like :attr:`Model.species_names` (issue #196). See
            :meth:`run` for the full contract. A vector, ``"auto"`` or a
            tracking tolerance is resolved **once** for the whole batch: every
            point integrates at the same tolerance, so the results are
            comparable across the sweep. ``"auto"``, and a tracking ceiling it
            gives, take each species' smallest scale over the rows' starts, so
            no row is held above a species' size where it starts. A scalar, the
            default or the caller's, is a ceiling that :meth:`run` reads from
            the state it starts from. Each row reads it from the model's
            initial conditions (where a row that writes none starts) and from
            its own start, and each species takes the tighter of the two: a row
            that starts below the model is the :meth:`run` from there, and no
            row is held looser than the model's start holds it (issue #1660).
            The model's live state is no row's start, and after a run, read
            from there, it held every row to where that run ended.
        max_steps : int, optional
            Maximum internal solver steps per output point.
        num_processors : int, optional
            Number of threads for parallel execution. Default
            ``None`` (sequential). The GIL is released during
            each simulation, so threads parallelize effectively.
        squeeze : bool
            If ``True``, return a single Result with 3D arrays
            ``(n_sims, n_times, n_cols)`` instead of a list. Refused while a
            stop condition is registered (:meth:`add_stop_condition`): a row
            one cuts is shorter than the rest, and a stack does not say which
            stopped (issue #1369).
        steady_state : bool, optional
            ODE-only. When ``True``, every simulation in the batch stops
            early once ``||f(t,y)||_2 / n_species`` falls below
            ``steady_state_tol`` and its :class:`Result` is truncated to
            the rows actually integrated (BNG2.pl
            ``simulate({steady_state=>1})`` / ``run_network -c`` parity,
            applied per parameter point). Default ``False``. Because each
            point truncates independently, the per-Result row counts may
            differ; use ``squeeze=False`` (the default) when mixing
            steady-state early-stop with heterogeneous equilibration times.
            A model that reads the time, or that has an event, is integrated
            to the end of its span whatever this says, and is never marked
            steady (issue #710): the criterion is of the right-hand side at
            one instant, which for such a model says nothing of the next.
        steady_state_tol : float, optional
            Tolerance for the ``steady_state`` check above. ``None`` or
            ``<= 0`` falls back to ``atol`` (matching BNG2.pl).

        Returns
        -------
        list[Result] or Result
            One Result per parameter set (list), or a single
            squeezed Result with 3D arrays if ``squeeze=True``. Each row is
            checked against the registered stop conditions as :meth:`run`
            checks its result: a row that meets one comes back cut at the
            first sample it holds at, with :attr:`Result.stop_condition`
            naming it, and nothing is raised (issue #1369).

        Raises
        ------
        SimulationError
            If any simulation fails.
        ValueError
            If params is empty or t_span/n_points are invalid, or
            ``squeeze=True`` while a stop condition is registered.

        Examples
        --------
        >>> param_sets = [{"k1": v} for v in [0.1, 1.0, 10.0]]
        >>> results = sim.run_batch(
        ...     t_span=(0, 100), n_points=101,
        ...     params=param_sets, num_processors=4,
        ... )
        >>> len(results)
        3

        >>> batch = sim.run_batch(
        ...     t_span=(0, 100), n_points=101,
        ...     params=param_sets, squeeze=True,
        ... )
        >>> batch.species.shape
        (3, 101, n_species)
        """
        if _extra or _foreign:
            raise call_error("run_batch", _SIGNATURES["run_batch"], locals(), _extra, _foreign)
        if self._method in ("nfsim", "rulemonkey"):
            # Each point builds an engine on a clone of the model's network, and a
            # network-free backend is built from the XML, not the network: this
            # failed at the first point as "Unknown method: nfsim" (issue #1360).
            raise UsageError(
                f"run_batch does not run method={self._requested_method!r}. Scan a "
                "network-free model point by point: set each point's parameters "
                "with Model.set_param and call Simulator.run, which hands the "
                "backend every parameter the model has changed (NFsim takes no "
                "parameter write on a model that declares compartments).",
                code="usage.method_unsupported",
            )
        if params is None or len(params) == 0:
            raise UsageError("params must be a non-empty sequence of dicts")
        # A row's key that is an SBML display name of one parameter is that
        # parameter (issue #1970), by its name from here on.
        params = [_row_by_name(self._model, pset) for pset in params]

        t_start, t_end, n_points = validate_time_span(t_span, n_points)

        if steady_state and self._method != "ode":
            raise UsageError(
                "steady_state=True is only supported for method='ode' "
                f"(got method='{self._method}'). BNG2.pl ties the steady_state "
                "early-stop to the CVODE integrator only.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        if steady_state and squeeze:
            raise UsageError(
                "run_batch(steady_state=True, squeeze=True) is not supported: "
                "each parameter point truncates to its own equilibration row "
                "count, so the per-Result trajectories cannot be stacked into a "
                "single 3D array. Use squeeze=False (the default).",
                code="usage.conflicting_arguments",
            )
        self._refuse_squeeze_with_stop_conditions("run_batch", squeeze)
        ss_tol_value: float = 0.0
        if steady_state_tol is not None:
            ss_tol_value = float(steady_state_tol)
            if ss_tol_value < 0.0:
                raise UsageError(
                    f"steady_state_tol must be non-negative or None, got {steady_state_tol!r}"
                )

        # GH #203/#205 — a sensitivity-configured Simulator now computes per-row
        # output sensitivities in the batch (the ODE path carries sensitivity_params
        # through to each clone). Sensitivities are unsupported across event-time
        # discontinuities, so refuse the whole batch up front (model-structural
        # check, hoisted out of the per-row loop) rather than return stale
        # derivatives — same policy as single-shot run().
        if self._sensitivity_params or self._sensitivity_ic:
            # Issue #708 — the rows run on the artifact this Simulator holds, so
            # it has to be the one for the model as it is before any row is cut:
            # for what is attached, and for how the conditions are read at the
            # model's own values. A write made on the model before the batch
            # is then refused, or run, as a run() after it is, and not as a
            # row that moved the parameter.
            self._rebuild_codegen_if_reattached()
            self._sync_codegen_with_the_conditions(t_span, self._sensitivity_params)
            self._raise_if_event_sensitivities()
            # Issue #414 — same rate-law moving-crossing refusal run() applies,
            # hoisted out of the per-row loop (the crossing is a model-structural
            # property, not a per-row one). The state-crossing refusal behind
            # it (issue #938) is a per-row one, and is asked of each row.
            self._raise_if_uncompensated_crossing_sensitivities(state_crossings=False)

        n_sims = len(params)
        logger.info(
            "Starting batch: %d simulations, num_processors=%s",
            n_sims,
            num_processors or "sequential",
        )

        effective_rtol = rtol if rtol is not None else self._rtol

        # Issue #196 — a vector, "auto" or tracking, resolved once for the batch (see
        # _freeze_atol: a per-row "auto" would hold each row to a tolerance
        # derived from that row's own initial conditions).
        # Issue #1660 — "auto" (and a tracking ceiling it gives) is read from the
        # starts of the rows, the tightest any of them asks for, not from this
        # model's live state: after a run, that is where the run ended, and a
        # row dosed far below it was held above its own scale. A row's start is
        # its clone's, after its writes and the reset (_run_single_batch).
        def row_starts() -> list[np.ndarray]:
            return self._batch_row_starts(params)

        # The model's own reading is taken where its rows start, its initial
        # conditions (what a row that writes none starts from), not its live
        # state: after a run, that is the run's end, no row's start, and every
        # row was held to it. X -> Y at 1 run to t = 30 first, then batched over
        # k, took 309 and 429 steps for the 153 and 176 the same rows take on a
        # fresh model, and other numbers.
        # What the rows' records say of the model, made once here so that every
        # clone below shares it (issue #1703).
        _record.model_info(self._model)
        rows_reset = self._model.clone()
        rows_reset.reset()
        batch_reading = None
        with self._auto_from(row_starts):
            batch_reading = self._run_atol(atol, effective_rtol, start=rows_reset)
            effective_atol_spec = self._resolve_atol(
                batch_reading, effective_rtol, where="run_batch(atol=...)"
            )
        # Issue #1660 — except a scalar read as a ceiling (the default, or a
        # caller's scalar), which run() takes from the state it starts from
        # (#1420). Taken from this model alone, a row that starts a growing
        # species decades below it was held to a tolerance above that species:
        # a dose at X0 = 1e-9 of a logistic grower declared at 1 returned
        # X(20) = -4.6e-7 for 0.327, and one after a run, from the state that
        # run left. Each species takes the tighter of this model's reading and
        # the row's own, so a row below the model is the run() from its start,
        # and none is held looser than the model's start holds it: rows that shrink a compartment
        # by 1e-6 start 1e6 above the model, and read from their own start,
        # BIOMD0000000407's ran 6.5 of a species' peak off its reference for
        # 0.13. A row at this model's start takes the tolerance it took before.
        row_atols: list[list[float] | None] = [effective_atol_spec.vector] * n_sims
        atol_of: Callable[[int, Model], _ResolvedAtol] | None = None
        if self._ceiling_of(atol) is not None:
            # A row that starts where the model's reading was taken reads what
            # the batch read, so it takes the batch's tolerance without reading
            # again: a read is about 23 us, and on a 2,000-row scan of a rate
            # constant it cost a one-species model 21% of its run time.
            batch_start = np.asarray(rows_reset.get_state(), dtype=float)

            def atol_of(i: int, clone: Model) -> _ResolvedAtol:
                if np.array_equal(
                    np.asarray(clone.get_state(), dtype=float), batch_start, equal_nan=True
                ):
                    return effective_atol_spec
                tighter = self._tighter_ceiling(
                    atol, batch_reading, self._run_atol(atol, effective_rtol, start=clone)
                )
                spec = self._resolve_atol(
                    atol if tighter is None else tighter,
                    effective_rtol,
                    where="run_batch(atol=...)",
                )
                row_atols[i] = spec.vector
                return spec

        effective_max_steps = max_steps if max_steps is not None else self._max_steps
        # Integrator step bound (GH #88): an explicit max_step, else the
        # per-model periodic-dosing bound. None ⇒ unconstrained. Resolved once
        # for the whole batch (the loader's bound is schedule-structural, not
        # per-parameter-point).
        effective_max_step = self._resolve_max_step(max_step)
        # Per-simulation wall-clock budget. None / non-positive disables.
        # Applied independently to each sim (not a shared batch budget).
        effective_timeout: float = 0.0
        if timeout is not None:
            effective_timeout = float(timeout)
            if effective_timeout < 0.0:
                raise UsageError(f"timeout must be non-negative or None, got {timeout!r}")

        # Resolve the base seed once per batch. ODE doesn't use a seed,
        # but resolving anyway keeps the per-sim derivation deterministic
        # for any future hybrid path; the value is simply ignored when
        # method='ode' on the per-sim path.
        base_seed = _resolve_seed(seed) if self._method != "ode" else 0
        # The rows' event streams (issue #2351): for a model that draws, derived
        # from the seed as a stochastic batch's are; unset, or for a model
        # without a draw (whose rows break ties as before), every row uses
        # run()'s default.
        seed_rows = self._method != "ode" or (seed is not None and self._model._core.events_draw)
        if self._method == "ode" and seed_rows and seed is not None:
            base_seed = _check_seed(seed)

        # Every row starts from the initial conditions (a clone's reset()), as
        # documented. Where the model is elsewhere, from a set_concentration or
        # a run, that is not where a caller who wrote it expects the rows to
        # start, and they did with no word (issue #1362).
        _warn_if_rows_start_off_the_current_state(
            self._model,
            "run_batch starts every point",
            "To start each point from the current state, use parameter_scan, or call "
            "Model.save_concentrations() first, which makes it the state reset returns to.",
        )

        if self._method == "ode" and self._SWITCHES == "live":
            # Every row runs on a clone, and a clone inherits these scans only
            # if the parent has already made them. Made here, once, before any
            # row is cloned (and before any worker thread exists), rather than
            # once per row and again on the next call (issue #897). They are
            # kept by clock verdict (issue #726): a row that moves a counter's
            # rate across 1 scans again, and its siblings at that verdict
            # share the answer through the memo a clone shares with its parent.
            self._model._state_switch_roots_beside(self._model.time_discontinuity_conditions())

        # Issue #961: a row whose writes need other sensitivity code runs on a
        # Simulator built for it, made here before any row is dispatched.
        runner_of: dict[int, Simulator] = {}
        if self._method == "ode" and (self._sensitivity_params or self._sensitivity_ic):
            runner_of = self._runners_for_attachments(params, t_span)

        # Each row's seed, derived from the base (issue #1365), before any row
        # runs, so a thread draws the same seed for a row as the sequential path.
        # An ODE row reads none.
        if seed_rows:
            row_seeds = derived_seeds(base_seed, n_sims)
        else:
            row_seeds = [_DEFAULT_EVENT_SEED] * n_sims

        def _run_one(i: int) -> Result:
            """Run simulation i (thread-safe, GIL released)."""
            if in_workers:
                # Warned of below, on the caller's thread (issue #1822).
                with _one_sided_warnings_held():
                    return _run_one_here(i)
            return _run_one_here(i)

        in_workers = num_processors is not None and num_processors > 1

        def _run_one_here(i: int) -> Result:
            return runner_of.get(i, self)._run_single_batch(
                i,
                params[i],
                t_span,
                n_points,
                row_seeds[i],
                effective_rtol,
                effective_atol_spec,
                effective_max_steps,
                effective_timeout,
                steady_state=bool(steady_state),
                steady_state_tol=ss_tol_value,
                max_step=effective_max_step,
                model=self._model,
                atol_of=atol_of,
                asked_atol=atol,
            )

        if num_processors is not None and num_processors > 1:
            # Parallel execution via ThreadPoolExecutor
            # GIL is released during C++ simulation, so threads
            # provide real parallelism.
            with ThreadPoolExecutor(max_workers=num_processors) as executor:
                futures = [executor.submit(_run_one, i) for i in range(n_sims)]
                results = []
                for i, future in enumerate(futures):
                    try:
                        results.append(future.result())
                    except _PASSED_THROUGH + _ONCE_PLAIN:
                        # As the sequential path and a row raise them.
                        raise
                    except Exception as e:
                        if str(e).startswith(f"Batch simulation {i} failed: "):
                            raise  # a row that names itself, as on one thread
                        raise SimulationError(f"Batch simulation {i} failed: {e}") from e
        else:
            # Sequential execution
            results = [_run_one(i) for i in range(n_sims)]

        logger.info("Batch complete: %d results", len(results))
        if in_workers:
            for r in results:
                _warn_one_sided(r, note=False)
            _warn_held_roundoff_steps(results)
        if self._atol_is_default(atol):
            self._warn_atol_above_scale(results, "ODE batch", per_result=row_atols)

        # Each row meets the stop conditions as run() does, and one that meets
        # one comes back cut there, beside the rest (issue #1369); an ODE, SSA
        # or PSA row's run ends there too (issue #2018). A row ends short only
        # there or at a steady state (a timeout raises), so a short row no
        # condition holds at is a bug, and _stopped says so.
        if self._stop_conditions:
            results = [self._stopped(r, ended=_ended_on_a_stop(r, n_points)) for r in results]

        # Each row is stamped already, against its own clone (issues #698, #743).
        if squeeze:
            return Result.squeeze(results)
        return results

    @_notices.collected
    def run_replicates(
        self,
        n_replicates: int,
        t_span: tuple[float, float] = (0.0, 100.0),
        n_points: int = 101,
        # Issue #1700: catch-alls for a wrong call only, as on run().
        *_extra: NoReturn,
        seed: int | None = None,
        timeout: float | None = None,
        num_processors: int | None = None,
        squeeze: bool = False,
        **_foreign: NoReturn,
    ) -> list[Result] | Result:
        """Run ``n_replicates`` stochastic replicates of the *same* model.

        Unlike :meth:`run_batch` — a parameter scan that clones the model per
        point — replicates share identical parameters and differ only in RNG
        seed, so this reuses a single simulator and calls ``reset()`` between
        replicates instead of cloning + reconstructing one each time. Reusing
        the simulator also reuses its cached SSA dependency graph (built once),
        so on low-activity models the per-replicate cost collapses to the actual
        trajectory work rather than the fixed clone + graph-rebuild overhead.

        Every replicate starts from the model's state at this call, as
        :meth:`run` does: a :meth:`Model.set_concentration` made first is the
        start of each (issue #1362), and after a :meth:`run` so is that run's
        end state, as it is for a second :meth:`run`, and a
        :class:`bngsim.LiveStartWarning` says so where ``t_span`` starts before
        that run ended (issue #1701). Call :meth:`Model.reset` first to start
        each from the initial conditions. Each replicate's
        :attr:`Result.started_from` says which start it had. The model is left
        in the state it was in at the call.

        Replicate 0 uses ``seed_base`` itself and replicate *i* > 0 a seed
        drawn from numpy's ``SeedSequence(seed_base)`` (``seed_base`` resolved
        once from ``seed``, or from system entropy when ``seed is None``; each
        value is exposed via the corresponding ``Result.seed``, and :meth:`run`
        from it repeats that replicate), matching the seed schedule
        :meth:`run_batch` uses across parameter points. Replicate 0's seed is
        the base, so ``seed=reps[0].seed`` reruns the whole ensemble. It was
        ``seed_base + i``, so an ensemble from seed 1 was the one from seed 0
        shifted by one replicate, 49 of 50 trajectories the same (issue #1365);
        the derived seeds of nearby bases are unrelated, and the seeds of one
        ensemble are distinct.

        Sequential execution (``num_processors`` ``None`` or ``1``) reuses this
        simulator directly. Parallel execution clones the model **once per worker
        thread** (not per replicate) for thread-safety, each thread reusing its
        clone across the replicates it handles.

        SSA/PSA only — ODE has no replicate concept; use :meth:`run_batch` for
        ODE parameter scans.

        Parameters
        ----------
        n_replicates : int
            Number of replicate trajectories (``>= 1``).
        t_span, n_points, seed, timeout, num_processors, squeeze
            As in :meth:`run` / :meth:`run_batch`; ``squeeze=True`` is refused
            while a stop condition is registered.

        Returns
        -------
        list[Result] or Result
            One :class:`Result` per replicate, or a single squeezed Result with
            3D arrays ``(n_replicates, n_times, n_cols)`` when ``squeeze=True``.
            A replicate that meets a registered stop condition comes back cut
            there, as a :meth:`run_batch` row does (issue #1369).

        Examples
        --------
        >>> ssa = bngsim.Simulator(model, method="ssa")
        >>> reps = ssa.run_replicates(30, t_span=(0, 100), n_points=101, seed=0)
        >>> len(reps)
        30
        """
        if _extra or _foreign:
            raise call_error(
                "run_replicates", _SIGNATURES["run_replicates"], locals(), _extra, _foreign
            )
        if self._method not in ("ssa", "psa"):
            raise UsageError(
                "run_replicates is for stochastic methods (method='ssa' or "
                f"'psa'); got method={self._method!r}. Use run_batch for ODE "
                "parameter scans.",
                code="usage.method_unsupported",
            )
        if n_replicates < 1:
            raise UsageError(f"n_replicates must be >= 1, got {n_replicates}")
        t_start, t_end, n_points = validate_time_span(t_span, n_points)
        self._refuse_squeeze_with_stop_conditions("run_replicates", squeeze)

        eff_timeout: float = 0.0
        if timeout is not None:
            eff_timeout = float(timeout)
            if eff_timeout < 0.0:
                raise UsageError(f"timeout must be non-negative or None, got {timeout!r}")

        base_seed = _resolve_seed(seed)

        from bngsim._bngsim_core import TimeSpec

        def _make_times() -> Any:
            ts = TimeSpec()
            ts.t_start = t_start
            ts.t_end = t_end
            ts.n_points = n_points
            return ts

        # Replicate i's seed, derived from the base (issue #1365); computed once,
        # so the threaded path draws what the sequential one does.
        rep_seeds = derived_seeds(base_seed, n_replicates)

        # Every replicate starts where the model is at this call, as run() and
        # parameter_scan start (issue #1362): reset() alone took each one back
        # to the seed, and a set_concentration made first was lost, A(0) = 0 for
        # 500 with no warning. The events' state is part of that start: after a
        # run, a replicate that continues from its end carries the executions
        # still pending and the triggers' last values, as a second run() does
        # (issue #693), where reset() cleared them.
        start_state = self._model.get_state()
        start_carry = self._capture_carryover_state()
        start_held = self._model._conc_set
        start_held = None if start_held is None else dict(start_held)
        # Issue #1701: that start, said of each replicate and warned of where it
        # is the end of a run with the clock set back, as a second run() is.
        started_from, start_vector = _start_record(self._model._core, start_state)
        start_set = self._model._start_set(start_vector, started_from)
        _warn_if_start_restarts_the_clock(
            self._model,
            t_start,
            what="Each replicate",
            remedy=_MODEL_REMEDY,
            state=start_vector,
            started_from=started_from,
        )
        # One start for every replicate, so one digest, made here: a squeeze or
        # a summary of each would otherwise hash the same vector once per row.
        start_digest = _state_digest(start_vector)

        # One set of parameters for every replicate, for each one's record
        # (issue #1703).
        start_params = _record.parameter_values(self._model)
        # The stop conditions each replicate's run can ask as it goes (issue
        # #2018); a clone has the same columns as the model it was made from.
        stops = self._ssa_stops(self._model, n_points, 0, 0)

        @_notices.collected
        def _run_one(sim: Any, model: Model, times: Any, i: int) -> Result:
            # reset() zeroes time and clears what the last replicate left
            # behind; the state and the carry-over go back to the call's. The
            # simulator (hence the cached dependency graph) is reused. A fresh
            # seed per replicate makes each trajectory independent.
            began = time.perf_counter()
            model.reset()
            model.set_state(start_state)
            self._restore_carryover_state(start_carry, model._core)
            used = rep_seeds[i]
            # Translated as run() translates them, so `except SimulationError`
            # sees a refusal on the sequential path as it does on the threaded one.
            try:
                if self._method == "psa":
                    cr = sim.run_psa(times, used, self._poplevel, eff_timeout, **stops)
                else:
                    cr = sim.run(times, used, eff_timeout, **stops)
            except SimulationTimeout:
                raise
            except RuntimeError as e:
                raise SimulationError(f"Simulation failed: {e}") from e
            r = self._stamp(Result(cr), seed=used, model=model)
            r._started_from = started_from
            r._start_state = start_vector
            r._start_state_sha256 = start_digest
            self._record_run(
                r,
                start_params,
                began=began,
                t_start=t_start,
                t_end=t_end,
                n_points=n_points,
                sample_times=None,
                timeout=eff_timeout,
                carry=(None if start_carry[3] is None else (start_carry[3][0], start_carry[3][3])),
                concentrations_set=start_set,
            )
            self._warn_ssa_boundary(r)
            return r

        if num_processors is not None and num_processors > 1:
            # One clone per worker thread (not per replicate): thread-local
            # state keyed off this call's fresh `local` object, so each thread
            # builds its clone + simulator once and reuses them across its chunk.
            local = threading.local()

            def _worker(i: int) -> Result:
                sim = getattr(local, "sim", None)
                if sim is None:
                    local.model = self._model.clone()
                    local.sim = self._new_ssa_engine(local.model._core)
                    self._apply_ssa_breakpoints([local.sim], local.model, t_start, t_end)
                    local.times = _make_times()
                    sim = local.sim
                return _run_one(sim, local.model, local.times, i)

            results: list[Result] = []
            with ThreadPoolExecutor(max_workers=num_processors) as executor:
                futures = [executor.submit(_worker, i) for i in range(n_replicates)]
                for i, future in enumerate(futures):
                    try:
                        results.append(future.result())
                    except SimulationTimeout:
                        raise
                    except Exception as e:
                        raise SimulationError(f"Replicate {i} failed: {e}") from e
        else:
            # The sequential path runs on the live model and simulator (to reuse
            # the cached dependency graph), so each replicate's reset() and run
            # leave the model at the last replicate's end state, while the
            # interactive clock (which _run_one never advances) stays where it
            # was. A following run_until() then integrated from t_end's state
            # and labelled it as the old time (issue #748). reset() also clears
            # the carry-over sensitivity state (the pending dx/dθ seed and the
            # advanced-state marker), which a Simulator sharing this model may
            # be carrying across a pre-equilibration; losing the marker lets its
            # next sensitivity run seed a carried state as a fresh start, with
            # no refusal. Put the state and the carry-over back, as
            # parameter_scan does. The parallel path runs on per-thread clones
            # and touches neither, so the two now agree.
            times = _make_times()
            self._apply_ssa_breakpoints([self._sim], self._model, t_start, t_end)
            try:
                results = [_run_one(self._sim, self._model, times, i) for i in range(n_replicates)]
            finally:
                self._model.set_state(start_state)
                self._restore_carryover_state(start_carry)
                # ...and the species set in it (issue #2014).
                self._model._conc_set = None if start_held is None else dict(start_held)

        # As run_batch's rows (issues #1369, #2018).
        if self._stop_conditions:
            results = [self._stopped(r, ended=_ended_on_a_stop(r, n_points)) for r in results]

        # Every row is stamped already; stamping the stack again would replace
        # the rows' own report metadata with the parent's (issue #743).
        if squeeze:
            return Result.squeeze(results)
        return results

    # ─── Parameter scan / bifurcation (issue #11) ──────────────────

    @staticmethod
    def _resolve_scan_values(
        par_scan_vals: Sequence[float] | None,
        par_min: float | None,
        par_max: float | None,
        n_scan_pts: int | None,
        log_scale: bool,
    ) -> list[float]:
        """Resolve the ordered list of scanned parameter values.

        Accepts either an explicit ``par_scan_vals`` list or the BNG
        ``par_min`` / ``par_max`` / ``n_scan_pts`` (+ ``log_scale``) triple.
        ``n_scan_pts`` is the number of points, inclusive of both endpoints
        (``np.linspace`` / ``np.geomspace`` convention).
        """
        if par_scan_vals is not None:
            vals = [float(v) for v in par_scan_vals]
            if not vals:
                raise UsageError("par_scan_vals must be a non-empty sequence")
            return vals
        if par_min is None or par_max is None or n_scan_pts is None:
            raise UsageError(
                "Provide either par_scan_vals, or all of par_min, par_max, and n_scan_pts.",
                code="usage.missing_argument",
            )
        n = int(n_scan_pts)
        if n < 1:
            raise UsageError(f"n_scan_pts must be >= 1, got {n}")
        if n == 1:
            return [float(par_min)]
        if log_scale:
            if par_min <= 0.0 or par_max <= 0.0:
                raise UsageError(
                    "log_scale=True requires positive par_min and par_max "
                    f"(got par_min={par_min}, par_max={par_max})."
                )
            return [float(v) for v in np.geomspace(par_min, par_max, n)]
        return [float(v) for v in np.linspace(par_min, par_max, n)]

    # ─── Scan-boundary sensitivity carry (issue #81) ────────────────────────

    def _resolve_scan_sens_carry(
        self, parameter: str, reset_conc: bool, reset_to: str | None
    ) -> tuple[np.ndarray | None, list[str], Any]:
        """Resolve the per-point ``∂x(0)/∂θ`` seed for a sensitivity scan.

        A scan point's initial condition is the reset snapshot (or the previous
        point's end-state), *not* the model's seed initial conditions. After a
        pre-equilibration that snapshot is ``x_ss(θ)``, so the point's
        forward-sensitivity seed is the equilibration's ``dx_ss/dθ``; seeding it
        fresh would discard the equilibration's contribution and give derivatives
        that are wrong rather than merely approximate (issue #81, and the reason
        the scan used to refuse outright).

        Returns ``(seed, names, end)`` — the ``(n_species, n_params)`` matrix each
        point seeds from, the parameter names labeling its columns and how the
        run that left it ended — or ``(None, [], None)`` when this Simulator has no
        sensitivity columns and the scan takes the plain path. Raises when a sensitivity
        scan cannot be made correct, rather than returning a wrong gradient.
        """
        if not (self._sensitivity_params or self._sensitivity_ic):
            return None, [], None

        names = list(self._sensitivity_params)
        if self._sensitivity_ic:
            # The IC axis (∂y/∂y_k(0)) is meaningless across the boundary: the
            # snapshot each point starts from is no longer the model's IC, so e_k
            # is not a seed. Same posture as the single-run carry path in C++.
            raise UsageError(
                "parameter_scan / bifurcate do not support sensitivity_ic "
                "(initial-condition axis) sensitivities: each point starts from a "
                "snapshot rather than the model's initial conditions, so ∂y/∂y_k(0) "
                "has no meaning across that boundary. Use sensitivity_params only, "
                "or run_batch (which resets each point to the seed) for the IC axis.",
                code="usage.conflicting_arguments",
            )
        if parameter in names:
            # The scan overwrites the parameter per point, so the snapshot's
            # ∂x/∂(that parameter) was taken at a different value of the same
            # symbol — the two cannot be composed into one derivative.
            raise UsageError(
                f"parameter_scan / bifurcate cannot scan {parameter!r}: it is also a "
                "sensitivity_params entry, and each point overwrites it. The carried "
                f"∂x/∂{parameter} was accumulated at the pre-scan value, so composing it "
                "with a point that pins the parameter to a scan value would mix two "
                "values of one symbol. Scan a parameter you are not differentiating "
                "(the usual dose / condition), or use run_batch for a sweep of a "
                "differentiated parameter (each row re-seeds from the model seed).",
                code="usage.conflicting_arguments",
            )

        core = self._model._core
        if reset_conc and reset_to is not None:
            seeded = self._model._named_sens_seeds.get(str(reset_to))
            seed, seed_names, end = seeded if seeded is not None else (None, [], None)
            source = f"the saved state {reset_to!r}"
            fix = (
                f"save_concentrations({reset_to!r}) while the equilibrated dx/dθ is "
                "pending (i.e. right after the equilibration run)"
            )
        else:
            seed = core.pending_sensitivity_seed() if core.has_pending_sensitivity_seed else None
            seed_names = list(core.pending_sensitivity_seed_param_names)
            end = core.pending_sensitivity_seed_end
            source = "the model's live state at scan invocation"
            fix = (
                "run the equilibration phase on this same Simulator with these "
                "sensitivity_params and no reset in between"
            )
        if seed is None or list(seed_names) != names:
            have = ", ".join(seed_names) if seed_names else "(none)"
            raise UsageError(
                "parameter_scan / bifurcate can only carry output sensitivities "
                f"into a scan when {source} carries a matching forward-sensitivity "
                "matrix dx/dθ: each point starts from that state, so its ∂x(0)/∂θ is "
                "the carried derivative and re-seeding it fresh would be wrong, not "
                f"approximate. Requested sensitivity_params: {names}; "
                f"carried columns: {have}. To fix, {fix} — note that a plain "
                "(non-sensitivity) run or set_state() in between drops the carried "
                "dx/dθ. For a sweep whose points start "
                "from the model's own seed initial conditions, use run_batch."
            )
        # Every point starts from it, and the measurement of what an on_point
        # hook writes reads it too: a row it cannot know is refused here.
        self._refuse_unknown_carried_rows(seed, "parameter_scan / bifurcate start from a state")
        return np.array(seed, dtype=np.float64), names, end

    def _warn_if_the_scan_drops_a_dose(
        self, parameter: str, value: float, values: Sequence[float], carried: bool
    ) -> bool:
        """Warn (:class:`ScanDoseWarning`) where a scan over a parameter that
        seeds a species' initial condition cannot move that species, asked at a
        point's start; ``True`` where it named one.

        A point starts from the state at the call (or the ``reset_to``
        snapshot), and a parameter write moves a species only while it sits on
        its initial condition (:meth:`Model.set_param`). After a run it does
        not: a scan over A0 = 5 and 40 started both points at the run's
        A = 6.07, for totals 10 and 10 where a fresh model gives 5 and 40, with
        no word. After :meth:`Model.save_concentrations` with no label the
        saved state is the baseline, and no write moves it at all. The scan
        keeps both, which is what a pre-equilibrated protocol relies on, and
        says so here: one warning, naming the species.

        Which species the parameter seeds is asked of the model, by writing it
        to another value and to each of the scan's values and reading which
        initial conditions moved, so a derived one (``A = A0*s``) counts as the
        core resolves it; where the baseline is a saved state, which no write
        moves, from the parameter graph. The writes are left for the scan's
        reset to put back. A sensitivity scan (``carried``) carries the state's
        dx/dθ into each point, where a write moves no species at all, so there
        a species the parameter seeds is named on its initial condition too,
        where a scan value asks for another (a scan of only the value held
        asks it for nothing).
        """
        core = self._model._core
        species = self._model.species_names
        if core.ic_baseline_saved:
            stuck = self._species_seeded_through_the_graph(parameter)
            why = (
                "after Model.save_concentrations() with no label the saved state is the "
                "baseline, which no parameter write moves"
            )
        else:
            state = np.asarray(core.get_state(), dtype=float)
            before = np.asarray(core.get_initial_state(), dtype=float)
            seeded = np.zeros(len(before), dtype=bool)
            on = (state == before) | (np.isnan(state) & np.isnan(before))
            # A species an assignment took off its condition is off it, where
            # a set_param has moved the condition onto its value (issue #2120).
            on[list(core.ic_superseded_species)] = False
            # In a sensitivity scan no write moves a species, so one that sits on
            # its initial condition is dropped too, where a scan value asks for
            # another: a scan of only the value held asks it for nothing.
            scanned = {float(v) for v in values}
            elsewhere = np.zeros(len(before), dtype=bool)
            # One value can leave an initial condition where it was (A = (A0 - 10)
            # *(A0 - 20) + 3 is 3 at 10 and at 20); the scan's own values are the
            # writes that matter.
            asked = [2.0 * value if value != 0.0 else 1.0, *(float(v) for v in values)]
            for probe in dict.fromkeys(v for v in asked if v != value):
                try:
                    self._model.set_param(parameter, probe)
                except Exception:
                    # The warning is advice. Where the model refuses the value it
                    # is asked with, there is nothing to say, and the scan runs as
                    # it would have: a scan that writes only the value a parameter
                    # already holds must not fail on a write it never asked for.
                    continue
                after = np.asarray(core.get_initial_state(), dtype=float)
                seeded |= ~((before == after) | (np.isnan(before) & np.isnan(after)))
                if probe in scanned:
                    elsewhere |= ~((state == after) | (np.isnan(state) & np.isnan(after)))
            dropped = ~on | elsewhere if carried else ~on
            stuck = [species[i] for i in np.flatnonzero(seeded & dropped)]
            why = (
                "a sensitivity scan carries the state's dx/dθ into each point, and a "
                "parameter write there moves no species"
                if carried
                else "each point starts from the state at the call (or the reset_to snapshot), "
                "where a run or a write has moved them off their initial condition, and a "
                "parameter write leaves such a species where it is"
            )
        if not stuck:
            return False
        shown = ", ".join(repr(n) for n in stuck[:3]) + (
            f" and {len(stuck) - 3} more" if len(stuck) > 3 else ""
        )
        _notices.warn(
            f"parameter_scan over {parameter!r} does not move the species it seeds "
            f"({shown}): {why}, so every point starts them at that state's values and "
            "the dose is dropped. "
            # A sensitivity scan from the initial conditions is refused (#81).
            + (
                ""
                if carried
                else "For a dose scan from the initial conditions, call Model.reset() first. "
            )
            + "To dose them from this state, set each in on_point to its initial condition "
            "at the point's value: on_point=lambda model, value: "
            "model.set_concentration(name, value) where that initial condition is the "
            "parameter itself.",
            ScanDoseWarning,
            code="scan.dose_dropped",
            stacklevel=_notices.OUTSIDE,
        )
        return True

    def _species_seeded_through_the_graph(self, parameter: str) -> list[str]:
        """The species whose initial condition names ``parameter``, directly or
        through the derived parameters between (``A() U``, ``U = T``,
        ``T = 2*A0``): read from the parameter graph, for a model whose saved
        baseline no write moves. Read as the model reads it: a number's exponent
        is no name (``_names_in``), a derived parameter a write has overridden
        (#188) no longer reads its expression, the walk is a loop and not a
        recursion (a chain can be deeper than Python's limit), and a compartment
        size reaches an amount-declared species through its storage divide."""
        from bngsim._model import _names_in

        core = self._model._core
        names = list(self._model.param_names)
        live = list(self._model.param_is_expression)
        readers: dict[str, list[int]] = {}
        for i, expression in enumerate(self._model.param_expressions):
            if live[i] and expression:
                for token in set(_names_in(expression)):
                    readers.setdefault(token, []).append(i)
        reach = {i for i, name in enumerate(names) if name == parameter}
        stack = [parameter]
        while stack:
            for i in readers.get(stack.pop(), ()):
                if i not in reach:
                    reach.add(i)
                    stack.append(names[i])
        refs = [(int(i), int(p)) for i, p in core.species_ic_param_refs]
        sizes = list(core.param_is_compartment_size)
        if any(sizes[p] for p in reach):
            for i, sp in enumerate(core.codegen_data()["species"]):
                if not math.isnan(float(sp.get("initial_amount", math.nan))):
                    refs.append((i, int(sp.get("volume_param_idx0", -1))))
        species = self._model.species_names
        return sorted({species[i] for i, p in refs if p in reach})

    def _pending_scan_sens_seed(self, names: list[str], point_index: int) -> np.ndarray:
        """The dx/dθ a continuation point inherits from the previous point's run."""
        core = self._model._core
        if not core.has_pending_sensitivity_seed or list(
            core.pending_sensitivity_seed_param_names
        ) != list(names):
            raise SimulationError(
                f"Continuation scan point {point_index} lost its carried "
                "forward-sensitivity matrix dx/dθ: point "
                f"{point_index - 1}'s run left no matching seed (columns "
                f"{list(core.pending_sensitivity_seed_param_names)} vs requested "
                f"{list(names)}). A continuation scan (reset_conc=False / bifurcate) "
                "carries each point's ∂x(0)/∂θ from the previous point, so the chain "
                "cannot be broken mid-scan."
            )
        return np.array(core.pending_sensitivity_seed(), dtype=np.float64)

    def _install_scan_sens_seed(self, seed: np.ndarray, names: list[str], end: Any) -> None:
        """Make ``seed`` the pending ∂x(0)/∂θ for the next per-point run. The run that left it
        ended as ``end`` says."""
        core = self._model._core
        core.set_pending_sensitivity_seed(seed, names, end)
        # The point's initial condition is a θ-dependent snapshot, so fresh-start
        # seeding must stay refused: keep the carry-over arm engaged.
        core.ic_state_dirty = True

    def _run_on_point_with_ic_sens(
        self,
        on_point: Callable[[Model, float], None],
        value: float,
        seed: np.ndarray,
        names: list[str],
    ) -> np.ndarray:
        """Run an ``on_point`` hook and resolve the point's ``∂x(0)/∂θ`` around it.

        ``on_point`` exists to apply coupled ``setConcentration`` overrides — the
        ligand dose of a dose-response scan — so the initial condition a scan point
        actually starts from is *the hook's output*, and the seed the point needs is
        ``d(post-hook x)/dθ``. For the species the hook assigns, that is **not** the
        carried equilibration derivative: it is whatever the hook's own arithmetic
        implies (issue #111).

        Each row of the point's seed is resolved by the most specific thing
        available:

        1. **The hook installed a whole seed** (``_core.set_pending_sensitivity_seed``
           after its writes) — taken verbatim, the pre-#111 escape hatch.
        2. **The row is declared** via :meth:`Model.declare_ic_sensitivity` — used
           verbatim, and not probed.
        3. **The hook assigned this species** — the row is *measured* through the
           hook (see :meth:`_probe_on_point_ic_sens`): a literal dose comes back
           ``0``, a dose computed from a differentiated parameter comes back with
           its true ``∂x_k(0)/∂θ``, and an increment of the carried pool comes back
           with the carried row plus the dose's derivative.
        4. **Otherwise** — the carried row, bit-exact (never routed through the
           measurement, which would only add noise to a known-exact number).

        A hook that moves a differentiated parameter's *value* is refused: the
        carried dx/dθ was accumulated at the pre-hook value, so the two cannot be
        composed (the same argument as scanning a differentiated parameter).
        """
        model = self._model
        core = model._core
        params_before = [model.get_param(p) for p in names]
        base_state = np.asarray(model.get_state(), dtype=np.float64)

        model._declared_ic_sens.clear()
        model._ic_write_log = set()
        try:
            on_point(model, float(value))
        finally:
            written = model._ic_write_log or set()
            model._ic_write_log = None
        declared = {k: dict(v) for k, v in model._declared_ic_sens.items()}
        model._declared_ic_sens.clear()

        for name, before in zip(names, params_before, strict=True):
            if model.get_param(name) != before:
                raise UsageError(
                    f"on_point changed the sensitivity parameter {name!r} "
                    f"({before!r} → {model.get_param(name)!r}). The carried "
                    f"∂x/∂{name} was accumulated at the pre-hook value, so a point that "
                    "overwrites it would mix two values of one symbol. "
                    "Use on_point for the point's conditions (doses, non-fitted "
                    "parameters) only."
                )

        # (1) The hook took over the whole matrix. The seed the scan installed
        # before the hook is still pending unless something replaced it, and a
        # write through model._core marks the written row of it unknown (NaN)
        # where it cannot know the row (issue #2194): that is still the scan's
        # seed, whose written rows the value diff below finds and measures.
        if core.has_pending_sensitivity_seed and list(
            core.pending_sensitivity_seed_param_names
        ) == list(names):
            pending = np.array(core.pending_sensitivity_seed(), dtype=np.float64)
            marked = np.isnan(pending).all(axis=1) if pending.shape[1] else np.zeros(0, bool)
            if pending.shape != seed.shape or not np.array_equal(
                pending[~marked], seed[~marked], equal_nan=True
            ):
                return self._apply_declared_ic_sens(pending, names, declared)

        post_state = np.asarray(model.get_state(), dtype=np.float64)
        rows = self._assigned_ic_rows(written, base_state, post_state)
        # A species whose row is declared needs no measurement.
        declared_rows = {model.species_names.index(sp) for sp in declared}
        probe_rows = sorted(rows - declared_rows)

        resolved = seed.copy()
        if probe_rows:
            measured = self._probe_on_point_ic_sens(
                on_point, value, seed, names, base_state, post_state, params_before, probe_rows
            )
            resolved[probe_rows, :] = measured[probe_rows, :]
        return self._apply_declared_ic_sens(resolved, names, declared)

    def _assigned_ic_rows(
        self, written: set[str], base_state: np.ndarray, post_state: np.ndarray
    ) -> set[int]:
        """Species indices whose initial condition an ``on_point`` hook assigned.

        The write log is exact for the documented API (``set_concentration`` /
        ``add_concentration`` / ``set_state`` / ``reset`` /
        ``restore_concentrations`` on the :class:`Model`); the value diff is the
        belt-and-braces half that also catches a hook writing through
        ``model._core`` directly (rule 1 of :meth:`_run_on_point_with_ic_sens`
        leaves the scan's seed to it, issue #2194). Their union is what gets
        measured rather than carried.
        """
        names = self._model.species_names
        if "*" in written:
            return set(range(len(names)))
        rows = {names.index(sp) for sp in written if sp in names}
        rows.update(int(i) for i in np.nonzero(post_state != base_state)[0])
        return rows

    def _apply_declared_ic_sens(
        self, seed: np.ndarray, names: list[str], declared: dict[str, dict[str, float]]
    ) -> np.ndarray:
        """Overwrite the rows a hook declared via ``declare_ic_sensitivity``."""
        if not declared:
            return seed
        species = self._model.species_names
        # Every column a parameter occupies: a name requested twice is two
        # columns, and both carry the declared value (issue #759).
        cols: dict[str, list[int]] = {}
        for j, name in enumerate(names):
            cols.setdefault(name, []).append(j)
        for sp, row in declared.items():
            i = species.index(sp)
            # A declared row is fully specified: unnamed params are 0 (the hook
            # said what this initial condition depends on).
            seed[i, :] = 0.0
            for p, d in row.items():
                for j in cols.get(p, ()):
                    seed[i, j] = d
        return seed

    def _probe_on_point_ic_sens(
        self,
        on_point: Callable[[Model, float], None],
        value: float,
        seed: np.ndarray,
        names: list[str],
        base_state: np.ndarray,
        post_state: np.ndarray,
        nominal_params: list[float],
        probe_rows: list[int],
    ) -> np.ndarray:
        """Measure ``d(post-hook x)/dθ`` through an ``on_point`` hook (issue #111).

        The hook is a map ``H: (x, θ) → x'`` from the point's pre-hook state to the
        state it actually integrates from, so the chain rule wants

            ``dx'/dθ_i = ∂H/∂θ_i + (∂H/∂x)·s_i``

        with ``s_i`` the carried ``∂x/∂θ_i``. Both terms are obtained by calling the
        hook at perturbed inputs — a central difference in θ_i for the first, and a
        central difference along the carried column for the second (which is what
        makes an *increment* of the carried pool come out right rather than being
        mistaken for a literal). Each term is computed at two step sizes and the
        two must agree, or the hook is not differentiable here (a dose rounded to
        whole molecules, say) and this refuses rather than reporting a difference
        quotient of a jump.

        The hook is therefore invoked several extra times per point, on the live
        model with a perturbed input, and must be a deterministic function of
        ``(model, value)``. The model is restored — state, parameters, and a final
        nominal hook call — before this returns, so what the point integrates is
        exactly what the nominal call produced. Declaring a row with
        :meth:`Model.declare_ic_sensitivity` skips its measurement entirely, which
        is the way out for an expensive or side-effecting hook.
        """
        model = self._model
        ns = base_state.size
        measured = np.zeros((ns, len(names)), dtype=np.float64)
        x_scale = max(float(np.max(np.abs(base_state))), 1.0)
        # Determinism first, on the nominal inputs: a hook that answers differently
        # every call would otherwise fail below as "not differentiable", which is
        # the wrong diagnosis for the wrong hook.
        self._replay_on_point(on_point, value, base_state, names, nominal_params)
        again = np.asarray(model.get_state(), dtype=np.float64)
        if not np.array_equal(again, post_state):
            raise UsageError(
                "on_point is not a deterministic function of (model, value): re-running "
                "it on the same inputs produced a different initial condition. bngsim "
                "calls the hook at perturbed inputs to measure ∂x(0)/∂θ for the initial "
                "conditions it assigns, which requires determinism. Make "
                "the hook depend only on its arguments, or declare its rows with "
                "model.declare_ic_sensitivity() inside it to skip the measurement."
            )
        for j, name in enumerate(names):
            theta = nominal_params[j]
            col = np.asarray(seed[:, j], dtype=np.float64)
            # ∂H/∂θ_i — perturb the parameter, hold the pre-hook state.
            h_t = _IC_SENS_PROBE_EPS * (abs(theta) if theta != 0.0 else 1.0)
            d_theta = self._ic_sens_central(
                on_point, value, base_state, name, theta, h_t, None, probe_rows, f"∂/∂{name}"
            )
            # (∂H/∂x)·s_i — perturb the state along the carried column, scaled so
            # the state perturbation stays small relative to the state itself
            # however large the carried derivative is. Zero column ⇒ zero term.
            col_scale = float(np.max(np.abs(col)))
            d_state = np.zeros(ns, dtype=np.float64)
            if col_scale > 0.0:
                h_x = _IC_SENS_PROBE_EPS * x_scale / col_scale
                d_state = self._ic_sens_central(
                    on_point,
                    value,
                    base_state,
                    name,
                    theta,
                    h_x,
                    col,
                    probe_rows,
                    f"∂/∂x along ∂x/∂{name}",
                )
            measured[:, j] = d_theta + d_state

        # Re-establish the nominal point: restore the inputs and re-run the hook,
        # so a parameter the hook set *from* a perturbed θ is recomputed at the
        # nominal one (restoring `post_state` alone would leave it perturbed).
        self._replay_on_point(on_point, value, base_state, names, nominal_params)
        return measured

    def _replay_on_point(
        self,
        on_point: Callable[[Model, float], None],
        value: float,
        base_state: np.ndarray,
        names: list[str],
        nominal_params: list[float],
    ) -> None:
        """Re-run the hook on the nominal inputs, leaving no declarations behind."""
        model = self._model
        model.set_state(base_state)
        for name, val in zip(names, nominal_params, strict=True):
            model.set_param(name, val)
        model._declared_ic_sens.clear()
        on_point(model, float(value))
        model._declared_ic_sens.clear()

    def _ic_sens_central(
        self,
        on_point: Callable[[Model, float], None],
        value: float,
        base_state: np.ndarray,
        name: str,
        theta: float,
        h: float,
        direction: np.ndarray | None,
        probe_rows: list[int],
        what: str,
    ) -> np.ndarray:
        """One central difference of the hook, validated across two step sizes."""
        fine, fine_mag = self._ic_sens_diff(on_point, value, base_state, name, theta, h, direction)
        coarse, coarse_mag = self._ic_sens_diff(
            on_point, value, base_state, name, theta, h * _IC_SENS_PROBE_COARSE, direction
        )
        for i in probe_rows:
            # Roundoff floor of the difference quotient at the finer step.
            floor = 8.0 * float(np.finfo(float).eps) * max(fine_mag[i], coarse_mag[i]) / (2.0 * h)
            tol = _IC_SENS_PROBE_TOL * max(abs(fine[i]), abs(coarse[i])) + floor
            if abs(fine[i] - coarse[i]) > tol:
                raise UsageError(
                    f"on_point's initial condition for {self._model.species_names[i]!r} is "
                    f"not differentiable in {name!r} at this scan point: the measured "
                    f"{what} is {fine[i]:.6g} at step {h:.3g} but {coarse[i]:.6g} at step "
                    f"{h * _IC_SENS_PROBE_COARSE:.3g}, so the hook has a jump or a kink "
                    "there (a dose rounded to whole molecules does this). bngsim will "
                    "not report a difference quotient of a jump as a derivative "
                    "— declare the row explicitly with "
                    "model.declare_ic_sensitivity({species: {param: value}}) inside the "
                    "hook (an intentionally θ-independent assignment declares 0)."
                )
        return fine

    def _ic_sens_diff(
        self,
        on_point: Callable[[Model, float], None],
        value: float,
        base_state: np.ndarray,
        name: str,
        theta: float,
        h: float,
        direction: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(central difference, |value| scale per row)`` for one step size."""
        model = self._model
        out = []
        for sign in (1.0, -1.0):
            if direction is None:
                model.set_state(base_state)
                model.set_param(name, theta + sign * h)
            else:
                model.set_state(base_state + (sign * h) * direction)
                model.set_param(name, theta)
            try:
                on_point(model, float(value))
            except Exception as e:
                raise UsageError(
                    f"on_point raised while bngsim measured d(initial condition)/d{name} "
                    f"through it ({type(e).__name__}: {e}). The hook is called with "
                    "perturbed inputs to obtain ∂x(0)/∂θ for the initial conditions it "
                    "assigns, so it must tolerate a nearby parameter value "
                    "and state — or declare its rows with model.declare_ic_sensitivity() "
                    "inside the hook, which skips the measurement."
                ) from e
            finally:
                # The parameter goes back to nominal even when the hook raised, so
                # the scan's own restore never has to guess what a probe left behind.
                model.set_param(name, theta)
            model._declared_ic_sens.clear()
            out.append(np.asarray(model.get_state(), dtype=np.float64))
        plus, minus = out
        return (plus - minus) / (2.0 * h), np.maximum(np.abs(plus), np.abs(minus))

    def _capture_start_undo(
        self,
    ) -> tuple[np.ndarray, Any, bool, dict, dict | None, int | None]:
        """What ``run(start="initial")``'s reset changes, to put back if the run
        raises before it has a result (issue #1701): the state, the carry-over
        :meth:`_capture_carryover_state` holds (which the reset clears), the SSA
        counts mark, the declared IC sensitivities the reset drops, and the
        species set in the state (issue #2014), and the ODE event stream's
        next seed (issue #2351)."""
        core = self._model._core
        held = self._model._conc_set
        return (
            np.array(core.get_state(), dtype=np.float64),
            self._capture_carryover_state(),
            bool(core.ssa_counts_stored),
            {k: dict(v) for k, v in self._model._declared_ic_sens.items()},
            None if held is None else dict(held),
            getattr(self._model, "_event_seed_next", None),
        )

    def _undo_start_reset(
        self, undo: tuple[np.ndarray, Any, bool, dict, dict | None, int | None] | None
    ) -> None:
        """Put back what :meth:`_capture_start_undo` captured; no-op for ``None``."""
        if undo is None:
            return
        state, carry, ssa_counts, declared, held, event_seed = undo
        core = self._model._core
        core.set_state(state)
        core.ssa_counts_stored = ssa_counts
        self._restore_carryover_state(carry)
        self._model._declared_ic_sens = declared
        self._model._conc_set = held
        self._model._event_seed_next = event_seed

    def _capture_carryover_state(
        self, core: Any = None
    ) -> tuple[np.ndarray | None, list[str], bool, Any, bool, float, np.ndarray, Any, Any]:
        """Snapshot the model's carry-over state: the sensitivity seed (issue #81),
        the event state a continuing run starts from (issue #693), the model's
        clock, and the species whose initial condition an assignment superseded
        (issue #2120). ``core`` defaults to this Simulator's model; a
        :meth:`run_batch` row passes its clone's."""
        core = self._model._core if core is None else core
        seed = (
            np.array(core.pending_sensitivity_seed(), dtype=np.float64)
            if core.has_pending_sensitivity_seed
            else None
        )
        return (
            seed,
            list(core.pending_sensitivity_seed_param_names),
            bool(core.ic_state_dirty),
            core.event_carry_state(),
            # ...and the initial-condition axis's own flag (issue #1528): whether
            # a run had moved the state off the IC baseline.
            bool(core.advanced_since_baseline),
            # ...and the time the state is at, the model's clock, at which
            # get_concentration reads a compartment an assignment rule sizes
            # (issue #1754). Left where a run in between ended, after
            # run_replicates over (4, 8) it read [S] at c(8) = 11 for c(4) = 7.
            float(core.current_time),
            # ...and the species an assignment took off their initial
            # conditions, which a set_state() that puts the state back reads
            # again from the values alone (issue #2120).
            core.ic_superseded_species,
            # ...and the side the held engine's runs left their switches on.
            self._slot_sides(),
            # ...and how the run that left the seed ended.
            core.pending_sensitivity_seed_end,
        )

    def _restore_carryover_state(
        self,
        snapshot: tuple[
            np.ndarray | None, list[str], bool, Any, bool, float, np.ndarray, Any, Any
        ],
        core: Any = None,
    ) -> None:
        """Put back what :meth:`_capture_carryover_state` captured."""
        seed, names, dirty, events, advanced, clock, superseded, sides, seed_end = snapshot
        core = self._model._core if core is None else core
        core.current_time = clock
        core.ic_superseded_species = superseded
        if seed is None:
            core.set_pending_sensitivity_seed(np.zeros((0, 0), dtype=np.float64), [])
        else:
            core.set_pending_sensitivity_seed(seed, names, seed_end)
        core.ic_state_dirty = dirty
        core.advanced_since_baseline = advanced
        core.set_event_carry_state(events)
        self._set_slot_sides(sides)

    def _slot_sides(self) -> Any:
        """What a run that goes on from an earlier one needs beside the model's
        own carry-over: ``None`` on the previous engine, which reads each switch
        again at its start. The held engine keeps the side each switch on a
        counter clock was left on (:class:`HeldSimulator`)."""
        return None

    def _set_slot_sides(self, sides: Any) -> None:
        """Put back what :meth:`_slot_sides` gave."""

    @_notices.collected
    def parameter_scan(
        self,
        parameter: str,
        par_scan_vals: Sequence[float] | None = None,
        # Issue #1700: catch-alls for a wrong call only, as on run().
        *_extra: NoReturn,
        par_min: float | None = None,
        par_max: float | None = None,
        n_scan_pts: int | None = None,
        log_scale: bool = False,
        t_span: tuple[float, float] = (0.0, 100.0),
        n_points: int = 101,
        reset_conc: bool = True,
        reset_to: str | None = None,
        on_point: Callable[[Model, float], None] | None = None,
        seed: int | None = None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        max_step: float | None = None,
        timeout: float | None = None,
        steady_state: bool = False,
        steady_state_tol: float | None = None,
        squeeze: bool = False,
        **_foreign: NoReturn,
    ) -> list[Result] | Result:
        """Sweep one parameter, running a simulation per value (BNG ``parameter_scan``).

        This is the native scan primitive whose ``reset_conc`` semantics match
        BNG2.pl (issue #11). Unlike a hand-rolled loop that re-derives every
        point's species from the ``.net`` seed initializers, each point here
        resets to the state **at scan invocation** (or to a named snapshot) —
        so a pre-equilibrate → intervene → scan protocol carries its
        post-intervention state into the sweep faithfully, instead of discarding
        it.

        For each scanned value the model is: reset to the snapshot (when
        ``reset_conc``), assigned the scanned ``parameter``, passed through the
        optional ``on_point`` hook (for coupled ``setConcentration`` overrides
        that track the scanned parameter), then integrated over ``t_span``.

        Supported on the stateful model-backed backends (ODE / SSA / PSA) only;
        the XML network-free backends have no in-process scan path.

        Parameters
        ----------
        parameter : str
            Name of the parameter to scan. Must exist in the model.
        par_scan_vals : sequence of float, optional
            Explicit values to scan. Mutually exclusive with the
            ``par_min`` / ``par_max`` / ``n_scan_pts`` triple.
        par_min, par_max : float, optional
            Endpoints of a generated scan range (inclusive).
        n_scan_pts : int, optional
            Number of points in the generated range (>= 1).
        log_scale : bool
            When generating a range, space points geometrically (requires
            positive endpoints) rather than linearly. Default ``False``.
        t_span : tuple[float, float]
            ``(t_start, t_end)`` for each per-point simulation.
        n_points : int
            Output time points per simulation (including ``t_start``).
        reset_conc : bool
            BNG ``reset_conc``. When ``True`` (default), every point resets to
            the snapshot before applying the scanned parameter — points are
            independent. A parameter that seeds a species' initial condition
            (``A = A0``, or ``A = A0*s`` scanning either) moves that species
            only while it sits on that condition (:meth:`Model.set_param`):
            from a state a run has advanced, or after
            :meth:`Model.save_concentrations` with no label, every point starts
            it at the snapshot's value and the dose is dropped, and the scan
            warns, naming the species. Call :meth:`Model.reset` first for a dose
            scan from the initial conditions, or set the species in
            ``on_point``. A sensitivity scan carries the state's dx/dθ into
            each point, where the write moves no species, on its initial
            condition or not: it warns naming each, and only ``on_point``
            doses there. When ``False``, points are *not* reset between values;
            each continues from the previous point's end-state (a continuation
            scan — see :meth:`bifurcate`).
        reset_to : str, optional
            Name of a saved concentration snapshot
            (``Model.save_concentrations(label=...)``) to reset each point to.
            When ``None`` (default), the reset target is the model's live state
            captured at the moment this method is called. Only consulted when
            ``reset_conc=True``. Where that live state is the end of the last
            run and ``t_span`` starts before that run ended, the points
            continue it with the clock set back, and a
            :class:`bngsim.LiveStartWarning` says so once, before the first
            (issue #1701), unless the scan carries that run's ``dx/dθ`` into
            its points; :meth:`Model.reset` first starts them from the
            initial conditions. A scan with ``reset_conc=False`` is asked the
            same of its first point.
        on_point : callable, optional
            ``on_point(model, value)`` invoked after the reset + scanned-parameter
            assignment and before integration, for each point. Use it to apply
            coupled ``setConcentration`` overrides whose value tracks the scanned
            parameter (e.g. a ligand species whose count is
            ``value * NA * Vecf``) — the model-specific bookkeeping the primitive
            cannot infer on its own.
        seed : int, optional
            Base seed for stochastic methods; point 0 uses ``seed_base``
            itself and point *i* > 0 a seed drawn from numpy's
            ``SeedSequence(seed_base)``, as :meth:`run_batch` does (issue #1365;
            drawn fresh from entropy when ``None``, and point 0's
            ``Result.seed`` reruns the whole scan). Ignored for ODE.
        rtol, atol, max_steps, max_step, timeout, steady_state, steady_state_tol
            Per-simulation solver options, forwarded to :meth:`run`. ``atol``
            may be a per-species vector or ``"auto"`` (issue #196); that is
            resolved once, so every point of the scan is held to the same
            tolerance rather than to one derived from its own initial
            conditions. With ``reset_conc=True``, ``"auto"`` (and a tracking
            ceiling it gives) takes each species' smallest scale over the
            points' starts, the reset with the scanned value written; a point
            whose ``on_point`` hook writes a species lower holds that species
            tighter still. A continuation scan's later points start where the
            last ended, and its ``"auto"`` is read from its first point's start,
            the state at the call with the first value written. A scalar, the
            default or the caller's, is a ceiling
            that :meth:`run` reads from the state it starts from; each point
            reads it from the invocation state and from its own start, and each
            species takes the tighter of the two (issue #1660).
        squeeze : bool
            When ``True``, stack the per-point results into a single
            :class:`Result` with 3-D arrays (like :meth:`run_batch`); otherwise
            return a list of per-point results. Refused while a stop condition
            is registered, as :meth:`run_batch` refuses it.

        Returns
        -------
        list[Result] or Result
            One :class:`Result` per scanned value (in order), each carrying
            ``custom_attrs["scan_parameter"]`` and ``custom_attrs["scan_value"]``.
            A squeezed :class:`Result` when ``squeeze=True``. A point that meets
            a registered stop condition comes back cut there, with
            :attr:`Result.stop_condition` naming it, rather than raising
            :class:`StopConditionMet` out of the scan (issue #1369).

        Notes
        -----
        The persistent model + backend simulator are left as they were before
        the call: the scanned parameter, the reset-target concentrations and the
        carried sensitivity state are restored afterward, so a
        :class:`Simulator` can be scanned repeatedly (and the returned
        trajectories, not the live model, are the product).

        **Output sensitivities across the scan boundary (issue #81).** On a
        :class:`Simulator` built with ``sensitivity_params``, each point's
        forward-sensitivity seed ``∂x(0)/∂θ`` is the *carried* ``dx/dθ`` of the
        state it starts from — the pre-equilibration's steady-state sensitivity —
        because that state, not the model's seed initial conditions, is the
        point's initial condition. So a scan is run with sensitivities only when
        that state carries a matching ``dx/dθ``:

        * ``reset_conc=True`` — every point restores the reset target's state
          *and* its ``dx/dθ``, then integrates with
          ``carry_sensitivities=True``. The target must carry one: the live state
          at invocation does after an equilibration run on this same
          ``Simulator``, and a ``reset_to`` snapshot does when it was saved while
          that ``dx/dθ`` was pending.
        * ``reset_conc=False`` (:meth:`bifurcate`) — each point continues the
          previous point's state *and* its ``dx/dθ``, so the whole continuation
          is one differentiable protocol.

        An ``on_point`` hook assigns the initial condition its point starts from,
        so for the species it writes the seed is *its* derivative, not the carried
        one (issue #111). Row by row, the most specific thing available wins: a
        row the hook installed wholesale, then one declared with
        :meth:`Model.declare_ic_sensitivity`, then one **measured through the
        hook** (bngsim calls the hook at perturbed inputs, so a literal dose
        measures ``0``, a dose computed from a differentiated parameter measures
        its true derivative, and an increment of the carried pool measures the
        carried row plus the dose's), and otherwise the carried row unchanged.
        Measuring calls the hook several extra times per point, so it must be a
        deterministic function of ``(model, value)``; declaring a row skips its
        measurement.

        The scanned parameter must not be a ``sensitivity_params`` entry (each
        point overwrites it, which cannot be composed with the derivative carried
        into the point), ``sensitivity_ic`` is not supported across the boundary,
        an ``on_point`` hook may not move a differentiated parameter, and a hook
        whose assigned initial condition is not differentiable in a parameter (a
        dose rounded to whole molecules) must declare that row rather than have a
        difference quotient of the jump reported as a derivative. Every one of
        those is a raise, never a silently-reseeded gradient. For a sweep whose
        points start from the model's own seed initial conditions, use
        :meth:`run_batch`.
        """
        if _extra or _foreign:
            raise call_error(
                "parameter_scan", _SIGNATURES["parameter_scan"], locals(), _extra, _foreign
            )
        self._require_interactive_backend_support()
        if steady_state and self._method != "ode":
            raise UsageError(
                "steady_state=True is only supported for method='ode' "
                f"(got method='{self._method}').",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        self._refuse_squeeze_with_stop_conditions("parameter_scan", squeeze)
        # Before anything below snapshots or moves the model (issue #1504): every
        # point's run() would refuse this span anyway, but only from inside the
        # loop.
        validate_time_span(t_span, n_points)
        values = self._resolve_scan_values(par_scan_vals, par_min, par_max, n_scan_pts, log_scale)

        # An SBML display name of one parameter is that parameter (issue #1970),
        # by its name from here on, so every refusal below reads the name.
        (parameter,) = _by_name(self._model, [parameter], "parameters")
        # Validate the parameter and capture its pre-scan value so the model can
        # be left pristine (get_param raises a clean ParameterError if unknown).
        original_value = self._model.get_param(parameter)

        # Determine — and validate — the per-point reset target up front.
        use_named = reset_to is not None
        if use_named and not self._model.has_saved_concentrations(reset_to):
            known = ", ".join(self._model.saved_concentration_labels) or "(none)"
            raise UsageError(
                f"reset_to={reset_to!r}: no saved concentration state by that "
                f"name. Saved states: {known}. Call save_concentrations({reset_to!r}) "
                "before the scan.",
                code="name.not_found",
                details={"name": reset_to},
            )
        # Snapshot the live state at invocation as the reset target (and as the
        # post-scan restore point). Captured even for reset_conc=False so the
        # model can be rewound afterward.
        invocation_state = self._model.get_state()
        # ...and the species the caller set in it, which set_state forgets
        # (issue #2014): the model's own tracking, to leave it as found, and
        # what a point that starts from that state may claim, None where a
        # run has written it, since a point's restore clears that mark.
        invocation_held = self._model._conc_set
        invocation_held = None if invocation_held is None else dict(invocation_held)
        point_held = self._model._start_set(invocation_state)
        # run() now advances the interactive clock with the state (issue #553),
        # so the clock is part of what the finally: below puts back — otherwise a
        # scan would leave it at the last point's end time over a rewound model.
        invocation_time = self._current_time
        # ...and so is the record of the run that left the state (issue #1701),
        # so a run after the scan is compared with the run before it.
        invocation_run_end = self._model._last_run_end
        invocation_run_reached = self._model._last_run_reached
        invocation_event_seed = getattr(self._model, "_event_seed_next", None)

        # Issue #196 — freeze the absolute tolerance at the invocation state,
        # before the first point moves the model. Passing the resolved value to
        # every run() means an "auto" vector is derived once, from the nominal
        # point, rather than per point from whatever that point's initial
        # conditions happen to be — a sweep whose points are error-controlled
        # differently is not one whose points can be compared.
        scan_rtol = rtol if rtol is not None else self._rtol
        scan_reading = self._run_atol(atol, scan_rtol)
        scan_atol = self._freeze_atol(scan_reading, scan_rtol, where="parameter_scan(atol=...)")
        # Issue #1660 — except a scalar read as a ceiling (the default, or a
        # caller's scalar), which each point also reads from its own start, as
        # a run() from there would, each species taking the tighter of the two
        # (see run_batch): a point that sets a growing species decades below the
        # invocation state was held to a tolerance above it.
        point_reads_ceiling = self._ceiling_of(atol) is not None
        point_atols: list[list[float] | None] = []

        # Each point's forward-sensitivity seed ∂x(0)/∂θ (issue #81). A scan point
        # starts from the snapshot, not the model seed, so re-seeding it fresh
        # would be wrong; ``None`` = this Simulator has no sensitivity columns and
        # the scan runs the plain path. Resolved after the reset-target validation
        # above so a bad ``reset_to`` still reports itself, not a missing seed.
        carry_seed, carry_names, carry_end = self._resolve_scan_sens_carry(
            parameter, reset_conc, reset_to
        )
        # Issue #1701: a scan whose points start from the invocation state, where
        # that is the end of a run and the span sets the clock back, continues
        # that run, as a second run() does. Its points pass start="live" below,
        # so it is asked once, of the first point's start, after any on_point
        # hook has written it: a hook that sets the species sets a start the
        # caller chose, as a named reset target does. A carried dx/dθ says the
        # continuation is meant, as run(carry_sensitivities=True) does.
        ask_the_start = not (reset_conc and use_named) and carry_seed is None
        # ...and the carry-over state to put back afterward, so a scan still
        # leaves the model exactly as it found it (the runs below both consume and
        # overwrite the pending seed).
        invocation_sens = self._capture_carryover_state()

        def _reset_point() -> None:
            # Rewind the scanned parameter FIRST (issue #79). When it names a
            # species initial condition, the previous point left that species'
            # IC baseline at the previous point's value; restoring only the live
            # concentrations below would leave the two disagreeing, and the
            # `set_param` that follows would decline to move a species it no
            # longer sees sitting on its baseline — so every point after the
            # first would silently run at the invocation dose. A no-op for the
            # parameter that names no IC, which is nearly all of them.
            self._model.set_param(parameter, original_value)
            if use_named:
                self._model.restore_concentrations(reset_to)
            else:
                self._model.set_state(invocation_state)
                self._model._conc_set = None if point_held is None else dict(point_held)
                # ...and the species an assignment took off their initial
                # conditions at the call, which the scanned parameter must not
                # re-dose where it moves a condition onto them (issue #2120).
                self._model._core.ic_superseded_species = invocation_sens[6]
            # Issue #141: the restore above declares this point a fresh start from
            # the invocation baseline, but neither set_state nor
            # restore_concentrations clears GH #210's carry-over marker — and the
            # IC rebuild now reads that marker to refuse to overwrite a state some
            # run advanced. Left set by the PREVIOUS point's run, it would freeze
            # an IC-naming parameter at the invocation dose from point 1 on: the
            # #79 trap again, one level down. Only the reset_conc=True path lands
            # here; the pre-equilibration carry (#81) is reset_conc=False and must
            # keep its marker. restore_concentrations() of a snapshot a run
            # advanced now sets the marker (issue #1528); it is dropped here on
            # purpose, for the same reason, and a sensitivity scan installs its
            # seed and the marker per point below.
            self._model._core.ic_state_dirty = False
            self._model._core.advanced_since_baseline = False
            # Every point starts from the events' state at invocation too, not
            # from where the previous point's run left them (issue #693), and
            # from the model's clock then, at which an on_point hook's
            # set_concentration reads a rule-sized compartment (issue #1754).
            self._model._core.set_event_carry_state(invocation_sens[3])
            self._set_slot_sides(invocation_sens[7])
            self._model._core.current_time = invocation_sens[5]
            if use_named:
                # The carry above brings the invocation's storage flag; the
                # snapshot's is the one that goes with its state (issue #1463).
                self._model._core.ssa_counts_stored = (
                    str(reset_to) in self._model._named_ssa_counts
                )

        base_seed = _resolve_seed(seed) if self._method != "ode" else 0
        # Point i's seed, derived from the base (issue #1365). An ODE point's
        # seeds its event stream for a model that draws (issue #2351); unset,
        # or for a model without a draw, every point takes the default, as
        # run_batch's rows do.
        if self._method != "ode":
            scan_seeds = derived_seeds(base_seed, len(values))
        elif seed is not None and self._model._core.events_draw:
            scan_seeds = derived_seeds(_check_seed(seed), len(values))
        else:
            scan_seeds = [_DEFAULT_EVENT_SEED] * len(values)

        results: list[Result] = []
        try:
            if self._method == "ode":
                # Issue #1660 — "auto" (and a tracking ceiling it gives) is read
                # from the points' starts, the tightest any asks for, not from the
                # invocation state alone: a point that doses a species far below
                # it was held above that species' scale. A point starts from the
                # reset with the scanned parameter written; what an on_point hook
                # writes after that is read at the point, below. A continuation
                # scan's later points start where the last ended, which no call
                # can know first; its first starts from the invocation state with
                # the first value written, and bifurcate("X0", [1e-9],
                # atol="auto") read from the invocation state returned -4.6e-7.
                def point_starts() -> list[np.ndarray]:
                    if not reset_conc:
                        first = self._model.clone()
                        first.set_param(parameter, float(values[0]))
                        return [np.asarray(first.get_state(), dtype=float)]
                    starts = []
                    for value in values:
                        _reset_point()
                        self._model.set_param(parameter, float(value))
                        starts.append(np.asarray(self._model.get_state(), dtype=float))
                    return starts

                with self._auto_from(point_starts):
                    scan_atol = self._freeze_atol(
                        self._run_atol(atol, scan_rtol),
                        scan_rtol,
                        where="parameter_scan(atol=...)",
                    )
            # The warning below writes the scanned parameter (to the scan's values
            # and one more), and the reset at the first point puts it back: it
            # comes after the tolerance above is read, which reads the model as
            # the scan found it.
            dose_dropped = False
            if reset_conc and on_point is None:  # a hook may be what doses them
                _reset_point()
                dose_dropped = self._warn_if_the_scan_drops_a_dose(
                    parameter, original_value, values, carried=carry_seed is not None
                )
            for i, value in enumerate(values):
                if reset_conc:
                    _reset_point()
                # A continuation point (reset_conc=False) starts from the previous
                # point's end-state, whose dx/dθ that run left pending — read it
                # now, before anything below can clear it.
                pt_sens_seed, seed_end = carry_seed, carry_end
                if carry_seed is not None and not reset_conc and i > 0:
                    pt_sens_seed = self._pending_scan_sens_seed(carry_names, i)
                    seed_end = self._model._core.pending_sensitivity_seed_end
                if pt_sens_seed is not None:
                    # Restore it now: the per-point reset above (set_state /
                    # restore_concentrations) drops the pending seed, and the
                    # on_point hook needs to see the same state the run will.
                    self._install_scan_sens_seed(pt_sens_seed, carry_names, seed_end)
                self._model.set_param(parameter, float(value))
                if on_point is not None:
                    if pt_sens_seed is None:
                        on_point(self._model, float(value))
                    else:
                        # The hook assigns the initial condition this point starts
                        # from, so ∂x(0)/∂θ for the species it writes is its own
                        # arithmetic's — declared, measured through the hook, or
                        # carried, row by row (issue #111).
                        pt_sens_seed = self._run_on_point_with_ic_sens(
                            on_point, float(value), pt_sens_seed, carry_names
                        )
                        self._install_scan_sens_seed(pt_sens_seed, carry_names, seed_end)
                if i == 0 and ask_the_start:
                    # Inside the try: under `-W error` the finally below puts the
                    # parameter, the state and the clock back.
                    _warn_if_start_restarts_the_clock(
                        self._model,
                        float(t_span[0]),
                        what=(
                            "Each point of this scan"
                            if reset_conc
                            else "The first point of this scan"
                        ),
                        # Both warnings stand: this one says the whole state
                        # continues the run, the dose warning which species it
                        # does not move. Only the remedy differs.
                        remedy=_DOSE_SCAN_REMEDY if dose_dropped else _MODEL_REMEDY,
                    )
                # Rebuild the backend so the scanned parameter (and any on_point
                # rate-constant change) is picked up; run() then seeds from the
                # model's current live concentrations.
                self._recreate_interactive_sim()
                point_atol = scan_atol
                if point_reads_ceiling and not np.array_equal(
                    np.asarray(self._model.get_state(), dtype=float),
                    np.asarray(invocation_state, dtype=float),
                    equal_nan=True,
                ):  # a point at the invocation state reads what the scan read
                    tighter = self._tighter_ceiling(
                        atol, scan_reading, self._run_atol(atol, scan_rtol)
                    )
                    if tighter is not None:
                        point_atol = tighter
                elif on_point is not None and isinstance(scan_atol, (list, TrackingAtol)):
                    # Issue #1660 — an "auto" read from the points' starts does not
                    # see what the hook wrote: each species takes the tighter of
                    # the scan's and this point's own, as the ceiling above does.
                    # A hook dosing X = 1e-9 under a model at 1 returned -4.6e-7.
                    point_atol = self._tighter_frozen(
                        scan_atol,
                        self._freeze_atol(atol, scan_rtol, where="parameter_scan(atol=...)"),
                    )
                point_seed = scan_seeds[i] if scan_seeds else None
                try:
                    result = self.run(
                        t_span=t_span,
                        n_points=n_points,
                        seed=point_seed,
                        rtol=rtol,
                        # A _Ceiling is run()'s own resolved form, passed back.
                        atol=point_atol,  # type: ignore[arg-type]
                        max_steps=max_steps,
                        max_step=max_step,
                        timeout=timeout,
                        steady_state=steady_state,
                        steady_state_tol=steady_state_tol,
                        carry_sensitivities=pt_sens_seed is not None,
                        # The scan has put each point's start in place (issue #1701):
                        # a continuation scan continues the last point on purpose.
                        start="live",
                    )
                except UsageError as e:
                    if e.code != _SPAN_OUT_OF_REACH:
                        raise
                    # Whether a point gets there turns on its value: named, as a
                    # run_batch row is (issue #1838).
                    raise UsageError(
                        f"scan point {i} ({parameter} = {float(value)!r}): {e}",
                        code=_SPAN_OUT_OF_REACH,
                    ) from None
                except StopConditionMet as stop:
                    # One point's stop is not the scan's (issue #1369): the point
                    # comes back cut, as a run_batch row does. run() left the model
                    # where the run ended, at the stop where it asked the condition
                    # as it went (issue #2018), else at the span's end, so a
                    # continuation point (reset_conc=False) starts from there.
                    if not isinstance(stop.result, Result):  # pragma: no cover
                        raise
                    result = stop.result
                result.custom_attrs["scan_parameter"] = parameter
                result.custom_attrs["scan_value"] = float(value)
                held = result._run_info
                if isinstance(held, _record.RunCapture) and held.atol_scalar is not None:
                    # The point ran at the tolerance the scan resolved; what the
                    # scan was asked is the point's to record (issue #1703).
                    result._run_info = held._replace(atol_given=self._atol_asked(atol))
                results.append(result)
                point_atols.append(point_atol.vector if isinstance(point_atol, _Ceiling) else None)
        finally:
            # Leave the persistent model + simulator as we found them.
            self._model.set_param(parameter, original_value)
            self._model.set_state(invocation_state)
            self._model._conc_set = None if invocation_held is None else dict(invocation_held)
            self._current_time = invocation_time
            self._model._last_run_end = invocation_run_end
            self._model._last_run_reached = invocation_run_reached
            self._model._event_seed_next = invocation_event_seed
            self._restore_carryover_state(invocation_sens)
            self._recreate_interactive_sim()

        # Every point ran at a resolved atol, which run() cannot tell from an
        # atol the caller chose; the call's own atol says (issue #1361).
        if self._atol_is_default(atol):
            self._warn_atol_above_scale(results, "ODE parameter scan", per_result=point_atols)

        # Every row is stamped already; stamping the stack again would replace
        # the rows' own report metadata with the parent's (issue #743).
        if squeeze:
            return Result.squeeze(results)
        return results

    def bifurcate(
        self,
        parameter: str,
        par_scan_vals: Sequence[float] | None = None,
        # Issue #1700: catch-alls for a wrong call only, as on run().
        *_extra: NoReturn,
        par_min: float | None = None,
        par_max: float | None = None,
        n_scan_pts: int | None = None,
        log_scale: bool = False,
        t_span: tuple[float, float] = (0.0, 100.0),
        n_points: int = 101,
        seed: int | None = None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        max_step: float | None = None,
        timeout: float | None = None,
        steady_state: bool = False,
        steady_state_tol: float | None = None,
        squeeze: bool = False,
        **_foreign: NoReturn,
    ) -> list[Result] | Result:
        """Continuation scan of one parameter (BNG ``bifurcate``, ``reset_conc=0``).

        A :meth:`parameter_scan` sibling that does **not** reset concentrations
        between points: each point continues from the previous point's
        end-state, so the sweep traces a branch of steady states as the
        parameter is stepped. Sweep ``par_scan_vals`` up then down (two calls)
        to expose hysteresis. The first point starts from the model's live state
        at invocation.

        Accepts the same arguments as :meth:`parameter_scan` except
        ``reset_conc`` (pinned to ``False``), ``reset_to``, and ``on_point``
        (which pertain to the per-point reset that continuation omits). See
        :meth:`parameter_scan` for the shared parameters.
        """
        if _extra or _foreign:
            raise call_error("bifurcate", _SIGNATURES["bifurcate"], locals(), _extra, _foreign)
        return self.parameter_scan(
            parameter,
            par_scan_vals,
            par_min=par_min,
            par_max=par_max,
            n_scan_pts=n_scan_pts,
            log_scale=log_scale,
            t_span=t_span,
            n_points=n_points,
            reset_conc=False,
            seed=seed,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            max_step=max_step,
            timeout=timeout,
            steady_state=steady_state,
            steady_state_tol=steady_state_tol,
            squeeze=squeeze,
        )

    def _batch_row_starts(self, params: Sequence[dict[str, float]]) -> list[np.ndarray]:
        """The state each row of a batch starts from: the initial conditions
        after the row's writes, as its clone's reset() leaves them (issue
        #1660). Read on one scratch clone, each row's writes put back after it,
        not on a clone per row: a clone per row cost a 2,000-row batch of a
        one-species model 59% of its run time, and a 622-species one 27%. A
        row with no writes starts at the model's initial conditions.

        A derived parameter a row wrote goes back after the primaries, where
        the value it held is its expression's again, which lifts the override
        the row's write made (issue #188). Put back with them in one write, it
        could stay pinned: rows {Xt: 3, X0: 7} then {X0: 1e-9}, with Xt =
        2*X0, read the second row's start as 2 for its 2e-9, and under
        atol="auto" that row returned -9.2e-7 for 0.97."""
        base = np.asarray(self._model._core.get_initial_state(), dtype=float)
        flags = zip(self._model.param_names, self._model.param_is_expression, strict=True)
        derived = {name for name, is_expression in flags if is_expression}
        scratch: Model | None = None
        starts: list[np.ndarray] = []
        for pset in params:
            if not pset:
                starts.append(base)
                continue
            if scratch is None:
                scratch = self._model.clone()
            held = {name: scratch.get_param(name) for name in pset}
            scratch.set_params(pset)
            scratch.reset()
            starts.append(np.asarray(scratch.get_state(), dtype=float))
            scratch.set_params({n: v for n, v in held.items() if n not in derived})
            scratch.set_params({n: v for n, v in held.items() if n in derived})
        return starts

    @_notices.collected
    def _run_single_batch(
        self,
        index: int,
        pset: dict[str, float],
        t_span: tuple[float, float],
        n_points: int,
        row_seed: int,
        rtol: float,
        atol_spec: _ResolvedAtol,
        max_steps: int,
        timeout_seconds: float = 0.0,
        steady_state: bool = False,
        steady_state_tol: float = 0.0,
        max_step: float | None = None,
        model: Model | None = None,
        atol_of: Callable[[int, Model], _ResolvedAtol] | None = None,
        asked_atol: AtolLike | None = None,
    ) -> Result:
        """Run a single simulation in a batch (thread-safe).

        *model* is the batch's model, where this Simulator is one built for the
        row's attachment (issue #961): its own model holds the writes of the
        row it was built for, and a row cut from it ran at that row's values.

        *atol_of* gives the row's tolerance from its index and its clone, where
        that is the row's own and not *atol_spec* (issue #1660). *asked_atol*
        is the ``atol=`` the batch was called with, for the row's record.
        """
        began = time.perf_counter()
        clone = (self._model if model is None else model).clone()
        clone.set_params(pset)
        clone.reset()
        with self._row_runner(clone) as (runner, clone):
            return runner._run_batch_row(
                index,
                clone,
                began,
                t_span,
                n_points,
                row_seed,
                rtol,
                atol_spec,
                max_steps,
                timeout_seconds,
                steady_state,
                steady_state_tol,
                max_step,
                atol_of,
                asked_atol,
            )

    @contextlib.contextmanager
    def _row_runner(
        self, clone: Model, *, goes_on: bool = False
    ) -> Iterator[tuple[Simulator, Model]]:
        """What runs a batch's row, a sensitivity chunk or a batch's steady
        state from *clone*, a clone of the model made for it: a Simulator, and
        the model it runs. This one and *clone*, on the previous engine, which each
        thread shares. The held engine gives each thread a Simulator of its own
        (:class:`HeldSimulator`). *goes_on*: from where the last run left the
        model, as a chunk does, and not from its initial conditions."""
        yield self, clone

    def _row_sim(self, clone: Model) -> Any:
        """The core engine of :meth:`_row_runner`'s model."""
        from bngsim._bngsim_core import CvodeSimulator

        return CvodeSimulator(clone._core)

    def _run_batch_row(
        self,
        index: int,
        clone: Model,
        began: float,
        t_span: tuple[float, float],
        n_points: int,
        row_seed: int,
        rtol: float,
        atol_spec: _ResolvedAtol,
        max_steps: int,
        timeout_seconds: float,
        steady_state: bool,
        steady_state_tol: float,
        max_step: float | None,
        atol_of: Callable[[int, Model], _ResolvedAtol] | None,
        asked_atol: AtolLike | None,
    ) -> Result:
        """:meth:`_run_single_batch`'s row, once *clone* holds its values."""
        from bngsim._bngsim_core import TimeSpec

        self._raise_if_row_is_attached_otherwise(index, clone)
        # Where the row starts, its initial conditions by construction, and
        # the parameters it starts with, for its record (issues #1701, #1703).
        row_started, row_start_state = _start_record(clone._core)
        row_set = clone._start_set(row_start_state, row_started)
        start_params = _record.parameter_values(clone)
        row_carry = (clone._core.event_carry(), clone._core.ssa_counts_stored)

        times = TimeSpec()
        times.t_start = t_span[0]
        times.t_end = t_span[1]
        times.n_points = n_points

        # This row's ∂x(0)/∂θ rows (issue #155); None for an IC-only request,
        # which has no `parameter` axis to describe.
        row_ic_seed: dict[str, dict[str, float]] | None = None
        row_jacobian: str | None = None
        try:
            if self._method == "ode":
                from bngsim._bngsim_core import SolverOptions

                sim: Any = self._row_sim(clone)
                opts = SolverOptions()
                opts.rtol = rtol
                # Issue #196 / #213 — the batch resolved this once; the clone
                # has the same species in the same order, so it applies row for
                # row. A tracking depth rides along with the ceiling: the rule
                # is state-dependent within each row, but the ceiling it tracks
                # below is the batch's, not the row's. A scalar read as a
                # ceiling is read from the row's own start (issue #1660).
                if atol_of is not None:
                    atol_spec = atol_of(index, clone)
                atol_spec.apply_to(opts)
                opts.max_steps = max_steps
                opts.jacobian = self._jacobian
                # The linear solver the Simulator was asked for, as run() takes it:
                # a batch row used to drop both flags and run whatever the auto
                # rule picked (#1313).
                opts.force_dense_linear_solver = self._force_dense_linear_solver
                opts.force_sparse_linear_solver = self._force_sparse_linear_solver
                opts.klu_ordering = self._klu_ordering
                opts.timeout_seconds = timeout_seconds
                opts.steady_state = steady_state
                opts.steady_state_tol = steady_state_tol
                if max_step is not None and max_step > 0.0:
                    opts.max_step_size = max_step
                # GH #203 — the HPC contract: every batch row reuses the ONE
                # compiled artifact this Simulator already prepared (large/codegen
                # models would otherwise run interpreted per row, reusing nothing;
                # a row of another attachment is run by a Simulator built for it,
                # issue #961),
                # and a Simulator built with sensitivity_params yields the full
                # per-row output-sensitivity tensor — mirroring single-shot run()
                # (codegen + sensitivity option-building) so a θ-matrix batch and a
                # per-θ loop of run() produce identical results.
                if self._codegen_so_path:
                    opts.codegen_so_path = self._codegen_so_path
                if self._codegen_c_source:
                    opts.codegen_c_source = self._codegen_c_source
                # The row's event stream (issue #2351), as run() seeds its own.
                opts.event_seed = row_seed
                # This row's own discontinuity crossings, for the same reason the
                # switch times below are detected on the clone (issue #305).
                covered = self._apply_crossing_stops(opts, t_span[0], t_span[1], model=clone)
                if self._sensitivity_params:
                    opts.set_sensitivity_params(self._sensitivity_params)
                    # Seed ∂x_i(0)/∂p from the CLONE's params (this row's point):
                    # a nonlinear derived IC (e.g. Rtot = R0*scale) has a
                    # param-dependent coefficient, so it must track set_params.
                    # That is also why each row's Result carries its OWN matrix.
                    row_ic_seed = self._apply_ic_param_sens_seed(opts, clone)
                    self._apply_event_time_sens(
                        opts, clone._core, t_span[0], t_span[1], model=clone
                    )
                elif self._sensitivity_ic:
                    # An initial-value column moves a counter clock's crossing.
                    self._apply_event_time_sens(
                        opts, clone._core, t_span[0], t_span[1], model=clone
                    )
                if self._sensitivity_ic:
                    opts.set_sensitivity_ic(self._sensitivity_ic)
                if self._sensitivity_params or self._sensitivity_ic:
                    # Issues #414, #938 — asked of this row's parameters: a row
                    # that puts two crossings of a condition on one instant,
                    # makes a species a counter, or changes the sign of what a
                    # rate law divides by, is another model. Each law's answer
                    # is kept by what it reads, so a row that changes none of
                    # that costs a lookup.
                    self._raise_if_uncompensated_crossing_sensitivities(core=clone._core)
                    self._raise_if_param_on_a_kink(
                        self._sensitivity_params, core=clone._core, row=index
                    )
                    opts.set_sensitivity_method(self._sensitivity_method)
                    # Likewise the switch times: this row's t0/sigma set where the
                    # crossings are, so they must be detected on the clone. Outside
                    # the parameter guard, as at the single-shot site: a counter
                    # clock's crossing moves with its own IC axis (issue #725).
                    self._apply_switch_time_sens(
                        opts, clone._core, t_span[0], t_span[1], model=clone
                    )
                    # See the note at the single-shot site: keyed on "any
                    # sensitivity at all", not on a parameter request.
                    self._apply_state_switch_sens(opts, clone._core, clone, covered, t_span[0])
                else:
                    self._apply_state_switch_roots(opts, clone, covered)
                # Issue #2018: the row's stop conditions, asked as it goes.
                self._give_stops(opts, clone, n_points, 0, 0)
                # The GH #176 retry, as run() places it. Without it a row raised
                # where the same run() fell back to FD and returned, which breaks
                # the GH #203 contract above; issue #867 made a closed form still
                # non-finite after the clamp one more way to need it.
                row_core = clone._core
                start_state = row_core.get_state()
                start_carry = self._capture_carryover_state(row_core)

                def restore() -> None:
                    row_core.set_state(start_state)
                    self._restore_carryover_state(start_carry, row_core)

                core_result = self._ode_run(times, opts, restore, sim=sim, core=row_core)
                row_jacobian = self._jacobian_used(opts, row_core)

            elif self._method in ("ssa", "psa"):
                sim = self._new_ssa_engine(clone._core)
                # This row's parameters place its crossings, so resolve on the clone.
                self._apply_ssa_breakpoints([sim], clone, t_span[0], t_span[1])
                stops = self._ssa_stops(clone, n_points, 0, 0)
                if self._method == "psa":
                    core_result = sim.run_psa(
                        times, row_seed, self._poplevel, timeout_seconds, **stops
                    )
                else:
                    core_result = sim.run(times, row_seed, timeout_seconds, **stops)
            else:
                raise ValueError(f"Unknown method: {self._method}")
        except _ConditionReadOtherwise as e:
            # Issue #961 — code built at this row's values would not hold the
            # analytic right-hand side either: the gate declines it on the
            # recognizer the pass was confirmed against. So a run() of the model
            # at these values is refused under #414, and the row is refused as
            # that run is, not as a row the batch's one build cannot serve: no
            # write or run it could be moved to returns its columns.
            try:
                self._raise_if_uncompensated_crossing_sensitivities(
                    core=clone._core, analytic=False
                )
            except SensitivityUnsupportedError as refusal:
                raise SensitivityUnsupportedError(f"run_batch row {index}: {refusal}") from None
            # Not reached: the pass flagged the row on that recognizer's finding.
            raise SensitivityUnsupportedError(
                f"run_batch row {index}: the switch-time pass could not compensate a "
                f"rate-law condition ({e}) at the row's values, and the batch's code was "
                "built where it could."
            ) from None
        except SensitivityRefusedDuringRunError as e:
            # The solver's refusal partway, by type, and by row (issue #1435): it
            # can turn on the row's values, and a scan has to say which row. A
            # runtime_error said so as "Batch simulation N failed".
            raise self._say_why_on_failure(type(e)(f"run_batch row {index}: {e}")) from None
        except UsageError as e:
            if e.code != _SPAN_OUT_OF_REACH:
                raise
            # Over (0, 3e306) a row at k = 1 returns and one at k = 1e-300 does
            # not: the row is named, as for a refusal partway (issue #1838).
            raise UsageError(f"run_batch row {index}: {e}", code=_SPAN_OUT_OF_REACH) from None
        except _PASSED_THROUGH + _ONCE_PLAIN as e:
            # A timeout or a refusal is the row's, as it is from run().
            if isinstance(e, _PASSED_THROUGH):
                self._say_why_on_failure(e)
            raise
        except RuntimeError as e:
            raise self._say_why_on_failure(
                SimulationError(f"Batch simulation {index} failed: {e}")
            ) from e

        result = Result(core_result, _take_sensitivities=True)
        if self._method != "ode" or clone._core.events_draw:
            result._seed = row_seed
        if self._method in ("ssa", "psa"):
            # run() and run_replicates warn per result; a batch row rounded or
            # drove a count negative without a word (issue #718 review).
            self._warn_ssa_boundary(result)
        # GH #203/#198 — on a sensitivity batch, carry the expression
        # output-sensitivity support map so an unsupported expression selector
        # raises its specific reason on each row's Result, exactly as run() does.
        if self._method == "ode" and (self._sensitivity_params or self._sensitivity_ic):
            result._expression_sens_support = self._expression_sens_support()
            result._ic_sensitivity_seed = row_ic_seed
        # Stamped here, against the clone the row ran on and while it is still
        # 2-D: a row that writes a compartment size reports through its own
        # size, not the parent's (issue #743), and a squeezed batch is stacked
        # from rows already remapped, where stamping the stack skipped every
        # remap (issue #698).
        result = self._stamp(result, model=clone)
        result._started_from = row_started
        result._start_state = row_start_state
        ode = self._method == "ode"
        self._record_run(
            result,
            start_params,
            began=began,
            t_start=t_span[0],
            t_end=t_span[1],
            n_points=n_points,
            sample_times=None,
            timeout=timeout_seconds,
            rtol=rtol,
            atol=asked_atol,
            resolved=atol_spec if ode else None,
            max_steps=max_steps,
            max_step=max_step if max_step is not None and max_step > 0.0 else None,
            steady_state=steady_state,
            steady_state_tol=steady_state_tol,
            jacobian=row_jacobian,
            carry=row_carry,
            model=clone,
            concentrations_set=row_set,
        )
        return result

    # ─── Parallel sensitivity ───────────────────────────────────────

    @_notices.collected
    def compute_all_sensitivities(
        self,
        t_span: tuple[float, float] | None = None,
        n_points: int = 101,
        # Issue #1700: catch-alls for a wrong call only, as on run().
        *_extra: NoReturn,
        sample_times: list[float] | None = None,
        params: list[str] | None = None,
        chunk_size: int = 2,
        n_workers: int | None = None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        **_foreign: NoReturn,
    ) -> Result:
        """Compute full sensitivity tensor via parallel chunked CVODES jobs.

        Splits ``Np`` parameters into ``⌈Np/chunk_size⌉`` independent
        CVODES forward-sensitivity jobs, runs them in parallel via
        ``model.clone()`` + ``ThreadPoolExecutor`` (GIL released during
        C++ CVODE integration), and stitches the partial sensitivity
        arrays into a complete ``(n_times, n_species, n_params)`` tensor.

        Benchmarks showed that 2-parameter sensitivity chunks add only
        ~1.2× overhead for large models (593–1281 species). With ``⌈Np/2⌉``
        parallel jobs, the full sensitivity tensor costs ~1.2× wall-clock
        of a plain ODE solve — making gradients nearly free with cores.

        Parameters
        ----------
        t_span : tuple[float, float], optional
            ``(t_start, t_end)`` time interval. Default ``None``: ``(0, 100)``,
            or with ``sample_times`` the sample times' own span.
        n_points : int
            Number of output time points (including t_start). Not read when
            ``sample_times`` is given, as in :meth:`run`.
        sample_times : list[float], optional
            Explicit output times, in place of ``n_points``, as in
            :meth:`run`: at least 2, all finite, sorted for you, a repeated
            time a row of its own. Every chunk reports at these times, so the
            stitched tensor is on them (issue #2100). With ``t_span`` given
            too, each chunk integrates from ``t_span[0]`` to ``t_span[1]``
            and reports at these times, each of which must lie in ``t_span``
            (one outside it raises :class:`bngsim.UsageError`); without it,
            the run starts at the first sample time.
        params : list[str], optional
            Parameter names to compute sensitivities for. Default
            (``None``): :attr:`Model.primary_param_names` — the model's
            *independent* knobs, which is a subset of
            :attr:`Model.param_names`. A **derived** (expression-backed)
            parameter is left out because its column is not a coordinate of
            its own: the primaries underneath it already carry its effect by
            the chain rule, so the two columns are not independent and
            :meth:`Result.gradient` would count the same physical effect twice
            (issue #203). A synthesized ``_V0_<comp>`` is left out because it
            is bngsim's record of a compartment's load-time size rather than a
            knob at all (issue #170). Both are dropped with a warning naming
            them, exactly as an unwritable compartment size is. Naming either
            in ``params`` keeps its column — an explicit ask is a statement
            that you want that derivative on its own terms, which is how
            ``bngsim.jax.differentiable_solve(..., flat=True)`` obtains one.
        chunk_size : int
            Number of sensitivity parameters per CVODES job.
            Default 2, which benchmarking found to work well for large
            models because 2-parameter chunks add only ~1.2× overhead.
            Chiefly a throughput knob, but not *only* one: a chunk's columns
            share one CVODES error test, so the grouping can decide whether a
            marginal column's step is accepted (issue #243). A chunk that fails
            as a group is therefore retried column by column before anything is
            reported — see :meth:`_recover_failed_chunk`.
        n_workers : int, optional
            Number of parallel threads. Default:
            ``min(⌈Np/chunk_size⌉, os.cpu_count())``.
            Set to 1 for serial execution (debugging/profiling).
        rtol : float, optional
            Relative tolerance for ODE solver.
        atol : float or array_like or ``"auto"``, optional
            Absolute tolerance for the ODE solver — scalar, or one value per
            species ordered like :attr:`Model.species_names` (issue #196). See
            :meth:`run`. Resolved once and shared by every chunk, so the
            columns being stitched back together were error-controlled
            identically. Each column's own tolerance is then built from the
            per-species value of the state it differentiates.
        max_steps : int, optional
            Max internal solver steps per output point.

        Returns
        -------
        Result
            Simulation result with full ``sensitivities`` tensor
            of shape ``(n_times, n_species, n_params)``.
            The ``sensitivity_params`` attribute lists all parameter
            names in the order they appear in the tensor, and is the
            authority on the column set — under ``params=None`` it is
            narrower than :attr:`Model.param_names`, as described above.
            Species trajectories are from the first chunk's ODE solve
            (all chunks produce identical trajectories since they share
            the same model and parameters).

        Raises
        ------
        ValueError
            If method is not 'ode', or ``t_span`` / ``n_points`` are ones
            :meth:`run` refuses (a time that is not finite, ``t_end <=
            t_start``, ``n_points < 2``; issue #1523), or ``sample_times`` is
            (fewer than 2 times, or one not finite), or params contains
            unknown names, or the analytical sensitivity RHS every chunk needs
            cannot be built —
            ``codegen=False`` / ``BNGSIM_NO_CODEGEN``, no codegen backend, or
            rate laws that do not differentiate to closed form. That is the same
            hard requirement ``Simulator(..., sensitivity_params=...)`` carries
            (GH #214): the interpreted finite-difference sensitivity path is not
            reliable at tight tolerances, so it is refused rather than used.
            Also if ``params`` names a slot a model **function** owns (issue
            #329) — under ``params=None`` those are dropped with the warning
            below, and naming one gets the same answer as a hard refusal rather
            than the identically-zero column it would otherwise produce.
        UsageError
            If a sample time lies outside the ``t_span`` given beside them
            (code ``usage.conflicting_arguments``), as :meth:`run` refuses it.
        SimulationError
            If a chunk simulation fails *and* the column-by-column retry shows
            at least one of its columns cannot be integrated on its own either
            (issue #243). A chunk that fails only as a group is recovered from
            those single-column solves, with a warning, rather than raising.

        Examples
        --------
        >>> model = bngsim.Model.from_net("model.net")
        >>> sim = bngsim.Simulator(model, method="ode")
        >>> result = sim.compute_all_sensitivities(
        ...     t_span=(0, 100), n_points=101,
        ...     chunk_size=2, n_workers=8,
        ... )
        >>> result.sensitivities.shape  # (101, n_species, n_params)
        (101, 149, 40)
        >>> fim = result.fisher_information(sigma=0.1)
        >>> grad = result.gradient(
        ...     lambda species, time: np.sum((species - data)**2)
        ... )

        Notes
        -----
        **Architecture**: Each chunk clones the model (deep copy,
        thread-safe), creates a fresh ``CvodeSimulator``, runs
        CVODES with ``chunk_size`` sensitivity parameters, and
        returns its partial ``(n_times, n_species, chunk_size)``
        sensitivity tensor. The main thread stitches these along
        axis 2 (the parameter axis).

        **Why ThreadPoolExecutor works**: The GIL is released during
        C++ CVODE integration (``py::call_guard<py::gil_scoped_release>``),
        so threads achieve true parallelism for the compute-intensive
        portion. Python overhead is negligible (model clone + setup).

        **Optimal chunk_size**: Benchmarks show that ``chunk_size=2``
        minimizes per-chunk overhead while keeping
        thread count manageable. ``chunk_size=1`` works but doubles
        the number of threads needed.
        """
        if _extra or _foreign:
            raise call_error(
                "compute_all_sensitivities",
                _SIGNATURES["compute_all_sensitivities"],
                locals(),
                _extra,
                _foreign,
            )
        import math
        import os

        if self._method != "ode":
            raise UsageError(
                "compute_all_sensitivities() is only supported "
                f"for method='ode', not method='{self._method}'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )

        if chunk_size < 1:
            raise UsageError(f"chunk_size must be >= 1, got {chunk_size}")
        # Issue #1523 — run()'s refusals, which this entry point never made: the
        # chunks build their own TimeSpec and call the core directly, so an empty
        # grid (n_points=0) reached CvodeSimulator::run, which read the ends of
        # an empty t_out and killed the interpreter, and t_span=(10, 0) returned
        # three rows at t = 10 with zero sensitivities. The JAX bridge's JVP rule
        # and the per-column retry (_recover_failed_chunk) reach the core through
        # here, so this covers them too.
        # Issue #2100 — explicit output times, read as run() reads them (issue
        # #2012): a t_span beside them is the interval integrated, and the rows
        # its ends add are dropped from each chunk's result. Every chunk runs on
        # the one grid, so the stitched tensor is on the times asked for.
        sample: tuple[list[float], int, int] | None = None
        if sample_times is not None:
            sorted_times = normalize_sample_times(sample_times)
            span = None if t_span is None else validate_time_span(t_span, 101)[:2]
            sample = sample_grid(
                sorted_times,
                None if span is None else span[0],
                None if span is None else span[1],
                span=f"t_span={span!r}",
            )
            grid = sample[0]
            t_span = (grid[0], grid[-1])
            n_points = len(grid)
        else:
            t_start, t_end, n_points = validate_time_span(
                DEFAULT_T_SPAN if t_span is None else t_span, n_points
            )
            t_span = (t_start, t_end)

        # Issue #1806 — the constructor's refusal, for a Simulator made without
        # sensitivity_params.
        self._raise_if_logical_word_symbols(self._model)

        # Determine parameter list
        all_param_names = self._model.param_names
        if params is not None and not isinstance(params, str):
            # An SBML display name of one parameter is that parameter (#1970).
            params = _by_name(self._model, list(params), "parameters")
        if params is not None:
            # Validate requested params exist
            known = set(all_param_names)
            unknown = set(params) - known
            if unknown:
                why = "".join(
                    f"{text} "
                    for n in sorted(unknown, key=str)
                    if isinstance(n, str) and (text := self._model._not_a_parameter(n, among=True))
                )
                raise UsageError(
                    f"Unknown parameter(s): {sorted(unknown)}. {why}Known: {sorted(known)}",
                    code="param.not_found",
                    details={"names": [{"name": n} for n in sorted(unknown, key=str)]},
                )
            target_params = list(params)
            # Issue #164 — an explicit ask gets a hard answer. Issue #170 stage 3
            # narrowed *which* sizes that answer is "no" for: only the ones
            # set_param itself refuses.
            self._raise_if_compartment_size_params(target_params)
            self._raise_if_folded_at_load_params(target_params)
            # Issue #329 — and the same for a function's backing slot, which the
            # `params=None` branch below drops with a warning saying its column
            # "would be identically zero". Naming it was the one route that got
            # that zero handed back instead.
            self._raise_if_function_backed_params(target_params)
        else:
            # ...but "every parameter" is a request for everything computable,
            # and on an SBML model that list leads with the compartments. Raising
            # would make this method unusable on any SBML model for the sake of
            # columns nobody asked for by name; silently including them would put
            # a wrong column in the tensor. So drop them and say so (issue #164).
            # Issue #170 stage 3: an ordinary writable size is *computable* now
            # and stays in the tensor — the skip list is the unwritable residue,
            # which is empty for most models, so this warning has gone from
            # firing on every SBML model to firing on almost none.
            #
            # Issue #203 — and "everything computable" is also a request for a
            # set of *independent* coordinates, because Result.gradient contracts
            # the whole parameter axis into one (n_params,) vector and hands it to
            # an optimizer over a vector of the same width. Two more classes fail
            # that, and neither is a compartment size, so each is dropped with its
            # own reason rather than folded into the message above. The default is
            # therefore Model.primary_param_names minus the unwritable sizes,
            # which is also what bngsim.jax.differentiable_solve differentiates
            # over by default (`flat=False`).
            known = set(all_param_names)
            refused_sizes = known & self._unwritable_compartment_size_params()
            internal = (known & self._model._internal_param_names()) - refused_sizes
            primaries = self._model.primary_param_names
            primary_set = set(primaries)
            frozen = self._model._frozen_params
            folded = [p for p in primaries if p in frozen]
            target_params = [p for p in primaries if p not in refused_sizes and p not in frozen]
            # `primaries` is `param_names` minus (derived ∪ internal), so what is
            # left over here is exactly the attached derived parameters. Computed
            # as a residue rather than from the flag directly so that every name
            # is reported by exactly one of the three warnings below, whatever a
            # future model does to make these classes overlap (in the 1,291-model
            # rr_parity corpus they are disjoint: 9,524 derived, 524 internal, and
            # no parameter carries two of the three flags).
            derived = [
                p
                for p in all_param_names
                if p not in primary_set and p not in internal and p not in refused_sizes
            ]

            if folded:
                _notices.warn(
                    f"compute_all_sensitivities: skipping {len(folded)} parameter(s) "
                    f"{_abbreviate(folded)} that the model was built with as numbers: "
                    "each was read once at load (for a compartment's size, a "
                    "stoichiometry, a conversion factor, an initial value, or a volume "
                    "BNG2.pl wrote into a rate constant), the model holds the number that "
                    "gave, and its column would lack everything that reaches the model "
                    "through it ("
                    "Model.frozen_params). The returned tensor has "
                    f"{len(target_params)} parameter columns; result.sensitivity_params "
                    "lists them.",
                    code="sens.parameters_skipped",
                    stacklevel=2,
                )
            skipped = sorted(refused_sizes)
            if skipped:
                _notices.warn(
                    f"compute_all_sensitivities: skipping compartment size(s) {skipped} "
                    f"— this model cannot resolve them to live volumes, so set_param "
                    f"refuses to write them and their sensitivity column would be the "
                    f"derivative of a write that cannot happen ("
                    f"Model.unwritable_compartment_size_params names the reason per "
                    f"size). The returned tensor has {len(target_params)} parameter "
                    f"columns; result.sensitivity_params lists them. Pass params=[...] "
                    f"to make the refusal explicit, or finite-difference through a "
                    f"rebuild (Model.from_sbml(..., compartment_sizes={{...}}) at "
                    f"V ± h).",
                    code="sens.parameters_skipped",
                    stacklevel=2,
                )
            if derived:
                _notices.warn(
                    f"compute_all_sensitivities: skipping {len(derived)} derived "
                    f"parameter(s) {_abbreviate(derived)} — each is a constant "
                    f"expression over other parameters, so its column is not "
                    f"independent of theirs: the primaries underneath already carry "
                    f"its effect through the chain rule, and Result.gradient sums the "
                    f"whole parameter axis, which would count that effect twice. "
                    f"The returned tensor has {len(target_params)} "
                    f"parameter columns (Model.primary_param_names); "
                    f"result.sensitivity_params lists them, and "
                    f"set(model.param_names) - set(result.sensitivity_params) is "
                    f"every name dropped. Pass params=[...] naming one to get "
                    f"d(x)/d(that parameter) on its own terms — a column that treats "
                    f"it as an independent axis, which is what it becomes once "
                    f"set_param overrides its expression.",
                    code="sens.parameters_skipped",
                    stacklevel=2,
                )
            if internal:
                # Two kinds under one flag, wrong for different reasons, so each
                # gets its own sentence and neither claims the other's names.
                functions = internal & set(self._model.function_names)
                undefined = {n for n in internal if self._model._is_undefined_piecewise(n)}
                sizes = internal - functions - undefined
                why = ""
                if undefined:
                    why += (
                        f" {len(undefined)} {_abbreviate(sorted(undefined))} hold the "
                        "value of an SBML piecewise with no otherwise where none of its "
                        "pieces holds, NaN, which is no coordinate."
                    )
                if functions:
                    why += (
                        f" {len(functions)} of them "
                        f"{_abbreviate(sorted(functions))} hold a FUNCTION's "
                        f"evaluated value, which the engine rewrites from that "
                        f"function's own expression before every derivative "
                        f"evaluation, so the column would be identically zero "
                        f"— differentiate the parameters that "
                        f"function's expression reads instead."
                    )
                if sizes:
                    why += (
                        f" {len(sizes)} {_abbreviate(sorted(sizes))} are bngsim's "
                        f"record of a compartment's size at load time, which the "
                        f"rate constants in that compartment are normalised "
                        f"against: moving one rescales those rates while the "
                        f"volume stays put — differentiate the "
                        f"compartment size itself instead, an ordinary writable "
                        f"parameter."
                    )
                _notices.warn(
                    f"compute_all_sensitivities: skipping {len(internal)} internal "
                    f"parameter(s) {_abbreviate(sorted(internal))} — each is a slot "
                    f"bngsim synthesized rather than a knob the model declared, so "
                    f"set_param refuses a value-changing write to it and an "
                    f"optimizer handed its gradient would fit a quantity with no "
                    f"meaning.{why} The returned tensor has "
                    f"{len(target_params)} parameter columns; "
                    f"result.sensitivity_params lists them.",
                    code="sens.parameters_skipped",
                    stacklevel=2,
                )

        n_params = len(target_params)
        if n_params == 0:
            # Reachable two ways: an empty explicit `params=[]`, and a model with
            # parameters of which none is an independent knob. Say which, so the
            # second does not read as "this model has no parameters".
            if params is None and all_param_names:
                raise UsageError(
                    f"No independent parameters to compute sensitivities for: all "
                    f"{len(all_param_names)} of this model's parameters were dropped "
                    f"from the default column set (see the warnings above). Pass "
                    f"params=[...] to ask for a specific column on its own terms."
                )
            raise UsageError("No parameters to compute sensitivities for.")

        # GH #205 — events: allowed only for the subclasses whose ∂t*/∂p is
        # known (fixed-time; issue #49 thresholds; issue #144 state-dependent
        # triggers). Classified against this call's actual target parameters.
        self._raise_if_event_sensitivities(target_params)
        # Issue #1332 — of the columns this call computes, named or not: the
        # chunks run CVODES directly, not through run(), so the default
        # `params=None` set was asked nothing and returned the kink's 0.
        self._raise_if_param_on_a_kink(target_params)

        # Split into chunks
        n_chunks = math.ceil(n_params / chunk_size)
        chunks: list[list[str]] = []
        for i in range(n_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, n_params)
            chunks.append(target_params[start:end])

        # Determine worker count
        if n_workers is None:
            cpu_count = os.cpu_count() or 1
            n_workers = min(n_chunks, cpu_count)
        n_workers = max(1, n_workers)

        logger.info(
            "compute_all_sensitivities: %d params, %d chunks (chunk_size=%d), %d workers",
            n_params,
            n_chunks,
            chunk_size,
            n_workers,
        )

        # GH #204 — expression output-sensitivities (GH #198) are evaluated by
        # the compiled codegen output-sensitivity ABI, which each chunk inherits
        # through ``self._codegen_so_path`` / ``self._codegen_c_source``. When
        # this Simulator was built WITHOUT sensitivity_params (the normal
        # compute_all_sensitivities entry point), the constructor's sensitivity
        # auto-codegen never fired, so the chunks would run interpreted and every
        # chunk's expression-sensitivity block would come back empty. Trigger the
        # SAME auto-codegen the single-shot sensitivity path uses. The helper is a
        # no-op if a codegen .so/JIT source is already attached (e.g. a large-model
        # or explicit codegen build), so this never double-compiles.
        #
        # GH #62 — that attach is UNCONDITIONAL, exactly as in the constructor.
        # It used to be gated on ``n_functions > 0`` ("expression-free models stay
        # on the interpreted path unchanged"), which is right for the *expression*
        # output block but wrong for the state-sensitivity RHS every chunk needs:
        # a function-free model never reached the helper, so each chunk finite-
        # differenced the whole sensitivity RHS interpreted. That is the path GH
        # #214 retired for the single-shot solve — unreliable at tight tolerances,
        # and its FD noise degrades step-size control on top of costing extra RHS
        # evaluations. One chunk over the same parameters as the coupled
        # ``Simulator(sensitivity_params=...)`` solve therefore ran up to 49x
        # slower on large function-free networks (fceri_fyn 768 s vs 15.7 s,
        # 40202 internal steps vs 656), making parameter sharding a pessimization
        # exactly where it should help. The output-sens *rebuild* below used to
        # keep a narrower ``n_functions > 0`` gate of its own; #177 and issue #209
        # gate two more symbols on ``_want_output_sens`` with no has-functions
        # condition, so that gate is gone too — see
        # :meth:`_prepare_output_sens_codegen`.
        #
        # GH #205 — the GH #198 output-sensitivity evaluator is emitted only when
        # ``_want_output_sens`` is set (both the .net and model-based codegen paths
        # gate on it), which the constructor does for sensitivity_params runs but
        # this entry point (built without them) does not. compute_all_sensitivities
        # always wants the output blocks, so run the re-prep dance that marks the
        # flag and regenerates a shadowing plain-RHS artifact. Shared with
        # steady_state(), which has the same constructor-vs-method-argument gap
        # (issue #75) — see _prepare_output_sens_codegen for the wrinkles.
        self._prepare_output_sens_codegen()
        # Issue #708 — and for the conditions as they are read now: the chunks run
        # on clones, which cannot replace the artifact they are handed.
        self._sync_codegen_with_the_conditions(t_span, target_params)

        # Issue #414 — refuse an uncompensated moving rate-law crossing left on the
        # difference quotient, the same as run(). Model-structural (it re-derives
        # from the core), so a Simulator built without sensitivity_params — the
        # way this entry point is often reached — is gated exactly as a
        # sensitivity-configured one. The state-crossing refusal behind it
        # (issue #938) is not: which counters a column moves, and which steps a
        # requested parameter moves, go with this call's columns.
        self._raise_if_uncompensated_crossing_sensitivities(params=target_params)

        # Effective solver options
        effective_rtol = rtol if rtol is not None else self._rtol
        # Issue #196 — one tolerance for every chunk. The chunks are columns of
        # a single tensor that gets stitched back together; deriving "auto"
        # per chunk would stitch columns integrated to different accuracies.
        effective_atol_spec = self._resolve_atol(
            self._run_atol(atol, effective_rtol, sensitivities=True),
            effective_rtol,
            where="compute_all_sensitivities(atol=...)",
        )
        effective_max_steps = max_steps if max_steps is not None else self._max_steps

        # Each chunk collects its own notices, on whatever thread it runs, and
        # the stitched result gathers them (issue #1703).
        @_notices.collected
        def _run_chunk(chunk_idx: int) -> Result:
            """Run one sensitivity chunk (thread-safe)."""
            chunk_params = chunks[chunk_idx]
            # Warned of once, on this thread, from the stitched result.
            with _one_sided_warnings_held():
                return self._run_sensitivity_chunk(
                    chunk_params,
                    t_span,
                    n_points,
                    effective_rtol,
                    effective_atol_spec,
                    effective_max_steps,
                    sample=sample,
                )

        @_notices.collected
        def _recover_chunk(chunk_idx: int, exc: BaseException) -> list[Result]:
            """Retry a failed chunk one column at a time (GH #243)."""
            # What the failed attempt noted before it raised is this call's
            # (issue #1857): it rode on the error, and goes on the recovered
            # columns or on the error raised here.
            _notices.carry(exc)
            if isinstance(exc, _ONCE_PLAIN):
                # A refusal of the call's arguments, its span among them (issue
                # #1838): a column alone is refused too.
                raise exc
            if isinstance(exc, _ConditionReadOtherwise):
                # No column runs alone either: the code is not the code for the
                # model as it is, and the pass ahead of the chunks did not say.
                raise SensitivityUnsupportedError(
                    f"Forward sensitivity is not supported on this run: a rate-law condition "
                    f"({exc}) is read otherwise at the model's values now than when the "
                    "sensitivity code was built, and its switch time does not resolve here. "
                    "A Simulator built at these values is refused too: it has "
                    "no analytic right-hand side for the condition."
                ) from None
            if isinstance(exc, SensitivityUnsupportedError) and not isinstance(
                exc, SensitivityRefusedForParametersError
            ):
                # A refusal of the model, raised as a chunk sets up (issue
                # #1228's held equality): no column runs alone either, and
                # retrying them reported it as a tolerance failure, untyped.
                # One that turns on the columns asked (issue #1435) is retried
                # below, as an untyped failure is: a column alone can run.
                raise exc
            # Each column's run is one of this call's: warned of from the
            # stitched result, as a chunk's is.
            with _one_sided_warnings_held():
                return self._recover_failed_chunk(
                    chunk_idx,
                    chunks,
                    target_params,
                    exc,
                    t_span,
                    n_points,
                    effective_rtol,
                    effective_atol_spec,
                    effective_max_steps,
                    sample=sample,
                )

        # Run chunks (parallel or serial). GH #243 — a chunk that fails is not
        # the end of the call: the grouping itself is part of what failed, so
        # each failure is retried column by column before anything is reported.
        # `_recover_chunk` returns one single-column Result per column, which
        # splices into this list in parameter order, or raises.
        per_chunk: list[list[Result]] = [[] for _ in range(n_chunks)]
        if n_workers > 1 and n_chunks > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(_run_chunk, i) for i in range(n_chunks)]
                for i, future in enumerate(futures):
                    try:
                        per_chunk[i] = [future.result()]
                    except Exception as e:
                        per_chunk[i] = _recover_chunk(i, e)
        else:
            for i in range(n_chunks):
                try:
                    per_chunk[i] = [_run_chunk(i)]
                except Exception as e:
                    per_chunk[i] = _recover_chunk(i, e)
        chunk_results: list[Result] = [r for part in per_chunk for r in part]

        # Stitch sensitivity tensors along param axis
        stitched = self._stitch_sensitivity_results(chunk_results, target_params)
        # The chunks' notices, but for their one-sided switches and their
        # steps where t + h == t, each said of a chunk's run: the stitched
        # result says them once, of all of them.
        stitched._notices = _notices.unique(
            n
            for r in chunk_results
            for n in r._notices
            if n.code not in ("sens.one_sided", "solver.roundoff_steps")
        )
        stitched._one_sided_sensitivities = _merge_one_sided(chunk_results)
        _warn_one_sided(stitched)
        # All the chunks integrate the one trajectory, so the call warns of the
        # chunk that took the most steps where t + h == t, records that one, and
        # reports its count (issue #1837).
        taken = [r for r in chunk_results if r._solver_stats.get("n_roundoff_steps", 0) > 0]
        if taken:
            most = max(taken, key=lambda r: r._solver_stats["n_roundoff_steps"])
            stitched._solver_stats = dict(stitched._solver_stats)
            stitched._solver_stats["n_roundoff_steps"] = most._solver_stats["n_roundoff_steps"]
            _warn_held_roundoff_steps([most], record=True)
        # Carry the #198 support map so an unsupported expression selector raises
        # the specific reason on the stitched result too.
        stitched._expression_sens_support = self._expression_sens_support()
        if self._atol_is_default(atol):
            self._warn_atol_above_scale(
                [stitched], "ODE sensitivity run", effective_atol_spec.vector
            )
        return stitched

    # GH #243 — how wide a failed chunk may be before the column-by-column retry
    # is skipped. The retry costs one solve per column, and the solve it repeats
    # is a *failing* one, which is the slowest kind (the step collapses toward
    # hmin and the run burns `max_steps` before giving up). At the default
    # chunk_size of 2 that is two extra solves; past a couple of dozen it would
    # turn a failed call into a much longer failed call, so beyond this width the
    # error reports chunk scope and names the retry rather than running it.
    _MAX_COLUMNS_FOR_SOLO_RETRY = 16

    def _recover_failed_chunk(
        self,
        chunk_idx: int,
        chunks: list[list[str]],
        target_params: list[str],
        exc: BaseException,
        t_span: tuple[float, float],
        n_points: int,
        rtol: float,
        atol_spec: _ResolvedAtol,
        max_steps: int,
        *,
        sample: tuple[list[float], int, int] | None = None,
    ) -> list[Result]:
        """Retry a failed sensitivity chunk one column at a time (GH #243).

        A chunk is ``chunk_size`` sensitivity columns sharing one CVODES error
        test, so the grouping is part of what succeeded or failed: the same
        column can integrate alongside easier neighbours and fail on its own, or
        the reverse. ``chunk_size`` is documented as a throughput knob, so a
        caller has no reason to read a chunk failure as a statement about the
        model — and the bare CVODE message reads exactly like one.

        So a failure is not reported until each of the chunk's columns has been
        tried alone, which answers the question the raw failure cannot: is any
        single column unresolvable at this tolerance, or was this grouping
        unlucky?

        * Every column integrates alone → the grouping was the problem. Returns
          one single-column ``Result`` per column, which the caller splices into
          the chunk's slot in parameter order; the call succeeds.
        * Some column fails alone → raises :class:`SimulationError` naming which
          columns are unresolvable and which are fine, so the caller can re-run
          without them instead of bisecting by hand.

        A one-column chunk skips the retry: it already *is* the solo run.
        """
        chunk_params = chunks[chunk_idx]
        solo_results: list[Result] = []
        solo_ok: list[str] = []
        solo_failed: list[str] = []
        # What each failure was, so a refusal is reported as one (issue #1435):
        # the chunk's own, or each column's alone once they are retried.
        failures: list[BaseException] = [exc]
        diagnosed = True

        if len(chunk_params) == 1:
            # `chunk_size=1` already ran the column alone — no grouping to blame.
            solo_failed = list(chunk_params)
        elif len(chunk_params) > self._MAX_COLUMNS_FOR_SOLO_RETRY:
            diagnosed = False
        else:
            logger.info(
                "compute_all_sensitivities: chunk %d (params=%s) failed; retrying "
                "its %d columns one at a time",
                chunk_idx,
                chunk_params,
                len(chunk_params),
            )
            for name in chunk_params:
                try:
                    solo_results.append(
                        self._run_sensitivity_chunk(
                            [name], t_span, n_points, rtol, atol_spec, max_steps, sample=sample
                        )
                    )
                except Exception as solo:  # noqa: BLE001 — classified, then reported below
                    if isinstance(solo, _ONCE_PLAIN):
                        # A refusal of the call's arguments (issue #1838).
                        raise solo from None
                    if isinstance(solo, SensitivityUnsupportedError) and not isinstance(
                        solo, SensitivityRefusedForParametersError
                    ):
                        # The model's refusal whatever is asked: no column runs.
                        raise solo from None
                    if not solo_failed:
                        failures = []
                    failures.append(solo)
                    solo_failed.append(name)
                else:
                    solo_ok.append(name)
            if not solo_failed:
                _notices.warn(
                    f"compute_all_sensitivities: sensitivity chunk {chunk_idx} "
                    f"(params={chunk_params}) failed as a group but every one of its "
                    f"columns integrated on its own, so the tensor is complete and "
                    f"those columns came from single-column solves. The grouping, not "
                    f"the model, was the problem: a chunk's columns share one CVODES "
                    f"error test, so chunk_size decides which columns are error-"
                    f"controlled together and can decide whether the step is accepted. "
                    f"Underlying failure: {exc}",
                    # user → compute_all_sensitivities → _recover_chunk → here
                    code="sens.chunk_split",
                    stacklevel=4,
                )
                return solo_results

        # Every failure a refusal for the parameters asked (issue #1435): one by
        # type, as each was, and said as one, not as a tolerance failure. Any
        # other failure among them, and the report is the SimulationError it was.
        refused = all(isinstance(e, SensitivityRefusedForParametersError) for e in failures)
        # Otherwise something in this chunk cannot be integrated at these tolerances.
        loosen = "" if refused else ", or loosen rtol/atol"
        if diagnosed:
            verdict = (
                f"Column(s) {solo_failed} are refused on their own"
                if refused
                else (
                    f"Column(s) {solo_failed} also fail on their own, so they are "
                    f"unresolvable at this tolerance rather than badly grouped"
                )
            )
            if solo_ok:
                verdict += f"; {solo_ok} integrated fine alone"
            verdict += "."
            computable = [p for p in target_params if p not in set(solo_failed)]
            # The point of spelling the list out is that it is copy-pasteable —
            # that is the hand bisection this replaces. Past a screenful it stops
            # being that and starts being a wall, so say it the short way instead.
            advice = (
                ""
                if refused and not computable
                else f" Re-run with params={computable!r} for the remaining "
                f"{len(computable)} column(s){loosen}."
                if len(computable) <= 40
                else (
                    f" Re-run without {solo_failed!r} — the other {len(computable)} "
                    f"column(s) are unaffected{' — or loosen rtol/atol' if not refused else ''}."
                )
            )
        else:
            verdict = (
                f"This chunk is wider than {self._MAX_COLUMNS_FOR_SOLO_RETRY} columns, "
                f"so its columns were NOT retried individually — which of them is "
                f"{'refused alone' if refused else 'unresolvable'} is unknown"
            ) + "."
            advice = (
                f" Re-run just this chunk with params={chunk_params!r}, chunk_size=1 "
                f"to find out{loosen}."
            )
        grouping = (
            ""
            if refused
            else (
                " A chunk's columns share one CVODES error test, so chunk_size — "
                "documented as a throughput knob — also decides which columns are "
                "error-controlled together, and a different value can change whether "
                "this call succeeds."
            )
        )
        raise (SensitivityRefusedForParametersError if refused else SimulationError)(
            f"Sensitivity chunk {chunk_idx} (params={chunk_params}) "
            f"{'was refused' if refused else 'failed'}: {exc}\n"
            f"{verdict}{grouping}{advice}"
        ) from exc

    def _run_sensitivity_chunk(
        self,
        sens_params: list[str],
        t_span: tuple[float, float],
        n_points: int,
        rtol: float,
        atol_spec: _ResolvedAtol,
        max_steps: int,
        *,
        sample: tuple[list[float], int, int] | None = None,
    ) -> Result:
        """Run a single sensitivity chunk (thread-safe).

        Clones the model, creates a fresh CvodeSimulator, runs
        CVODES with the given sensitivity parameters, and returns
        a Result with partial sensitivity data.
        """
        with self._row_runner(self._model.clone(), goes_on=True) as (runner, clone):
            return runner._run_chunk_on(
                clone, sens_params, t_span, n_points, rtol, atol_spec, max_steps, sample
            )

    def _run_chunk_on(
        self,
        clone: Model,
        sens_params: list[str],
        t_span: tuple[float, float],
        n_points: int,
        rtol: float,
        atol_spec: _ResolvedAtol,
        max_steps: int,
        sample: tuple[list[float], int, int] | None,
    ) -> Result:
        """:meth:`_run_sensitivity_chunk` on *clone*."""
        from bngsim._bngsim_core import SolverOptions, TimeSpec

        # Issue #1701: the chunk starts from the model's live state, as run()
        # does; the stitched Result is the first chunk's, record included.
        started_from, start_state = _start_record(clone._core)

        sim = self._row_sim(clone)

        ts = TimeSpec()
        ts.t_start = t_span[0]
        ts.t_end = t_span[1]
        ts.n_points = n_points
        if sample is not None:
            # Issue #2100 — sample_grid's grid, whose ends are t_span's.
            ts.sample_times = sample[0]

        opts = SolverOptions()
        opts.rtol = rtol
        atol_spec.apply_to(opts)
        opts.max_steps = max_steps
        opts.jacobian = self._jacobian
        opts.klu_ordering = self._klu_ordering
        if self._codegen_so_path:
            opts.codegen_so_path = self._codegen_so_path
        if self._codegen_c_source:
            opts.codegen_c_source = self._codegen_c_source
        opts.set_sensitivity_params(sens_params)
        # Every chunk integrates the same trajectory, so every chunk needs the
        # same crossing stops — a chunk that lost them would wedge where the
        # others did not, and issue #243 is the standing reminder that "which
        # chunk you are in" must not decide whether the solve succeeds.
        covered = self._apply_crossing_stops(
            opts, t_span[0], t_span[1], model=clone, sensitivities=True
        )
        # Report this chunk's OWN subset of ∂x(0)/∂θ; the stitch takes the union
        # over chunks, which is the full requested set (issue #155).
        chunk_ic_seed = self._apply_ic_param_sens_seed(opts, clone, sens_params)
        # This chunk differentiates only `sens_params`, so the ∂t*/∂p columns
        # must be built against that subset rather than the full request.
        self._apply_switch_time_sens(
            opts, clone._core, t_span[0], t_span[1], sens_params, model=clone
        )
        # A chunk has parameter columns only.
        self._apply_event_time_sens(
            opts, clone._core, t_span[0], t_span[1], sens_params, model=clone, ic_names=()
        )
        self._apply_state_switch_sens(opts, clone._core, clone, covered, t_span[0])
        opts.set_sensitivity_method(self._sensitivity_method)

        try:
            core_result = self._core_run(sim, ts, opts, sens_params)
        except _ONCE_PLAIN:
            # A refusal of the chunk's arguments, its span among them (issue
            # #1838), as run() passes it: wrapped below, it was a "Sensitivity
            # chunk failed" whose columns were retried and blamed on tolerance.
            raise
        except SensitivityUnsupportedError as e:
            # The solver's refusal of the model mid-run (issue #1279), typed as
            # one raised while the chunk sets up: no column runs alone either.
            _note_roundoff_steps_raised(sim, ts)
            self._say_why_on_failure(e, sensitivities=True)
            raise
        except RuntimeError as e:
            _note_roundoff_steps_raised(sim, ts)
            raise self._say_why_on_failure(
                SimulationError(f"Sensitivity chunk failed (params={sens_params}): {e}"),
                sensitivities=True,
            ) from e
        # Recorded with the chunk, which holds its warnings; the stitched
        # result warns of them on the caller's thread (issue #1837).
        _say_roundoff_steps(core_result)
        if sample is not None:
            # The rows t_span's ends added to the grid, which the caller did not
            # ask for, as run() drops them (issue #2012).
            drop_added_rows(core_result, len(sample[0]), sample[1], sample[2])

        # Against the clone the chunk ran on: the stamp writes each rule target
        # back into the model it names (#1510), and this call never advances
        # the caller's model, which other chunks are cloning meanwhile.
        result = self._stamp(
            Result(core_result, _take_sensitivities=True), ic_seed=chunk_ic_seed, model=clone
        )
        result._started_from = started_from
        result._start_state = start_state
        self._raise_if_nonfinite_sensitivities(result, sens_params)
        return result

    @staticmethod
    def _raise_if_nonfinite_sensitivities(result: Result, sens_params: list[str]) -> None:
        """Refuse a chunk whose sensitivity block came back non-finite (GH #243).

        A CVODES failure is not the only way a sensitivity column can be
        unusable, and it is not the way that hurts. On BIOMD0000000044 the
        ``_lp_v7_n`` column integrated to NaN from the first output point on
        while the *solve returned success* — the columns sharing its chunk passed
        the error test on its behalf — so at ``chunk_size=3`` that model returned
        a complete-looking tensor with one silently dead column, and at 1, 2 and
        4 it raised. Same model, same columns; the throughput knob decided
        whether the caller was told anything at all. (That particular column is
        no longer marginal: GH #310 traced its NaN to ``∂/∂n base^n`` at a zero
        base and guarded it at the limit. The check stays, because the failure
        mode it catches — a dead column reported as an answer — is a property of
        chunking, not of that one model.)

        A NaN column is not a partial answer either: :meth:`Result.gradient`
        contracts the whole parameter axis, so one of them NaNs every entry of
        the returned gradient. So it is treated as a chunk failure — same
        column-by-column retry, same report — and the answer to "can this column
        be computed" stops depending on how the columns were grouped.

        Rows the GH #221 assignment-rule redirect refused are NaN on purpose and
        are excluded; :attr:`Result.ar_sensitivity_refused` is that set.
        """
        if not result.has_sensitivities:
            return
        sens = np.asarray(result.sensitivities)
        if sens.ndim != 3 or sens.size == 0:
            return
        finite = np.isfinite(sens)
        if finite.all():
            return
        refused = result._ar_sens_refused
        if refused and len(result._species_names) == sens.shape[1]:
            keep = np.array([n not in refused for n in result._species_names], dtype=bool)
            finite = finite[:, keep, :]
            if finite.all():
                return
        bad = (
            [sens_params[j] for j in range(finite.shape[2]) if not finite[:, :, j].all()]
            if finite.shape[2] == len(sens_params)
            else list(sens_params)
        )
        raise SimulationError(
            f"Sensitivity chunk failed (params={sens_params}): the solver reported "
            f"success but column(s) {bad} came back non-finite, so the tensor would "
            f"carry a silently dead column."
        )

    @staticmethod
    def _stitch_sensitivity_results(
        chunk_results: list[Result],
        all_param_names: list[str],
    ) -> Result:
        """Stitch partial sensitivity results into a full Result.

        Takes everything off the parameter axis from the first chunk — the
        ODE solution, and the report state its stamp attached — and
        concatenates sensitivity tensors from all chunks along axis 2
        (parameter axis).

        Parameters
        ----------
        chunk_results : list[Result]
            Results from each sensitivity chunk.
        all_param_names : list[str]
            Full ordered list of parameter names.

        Returns
        -------
        Result
            Combined result with full sensitivity tensor.
        """
        if not chunk_results:
            raise ValueError("No chunk results to stitch")

        # Use first chunk for ODE solution
        base = chunk_results[0]

        # Concatenate sensitivity tensors along param axis (axis=2)
        sens_parts = []
        for r in chunk_results:
            if r.has_sensitivities:
                sens_parts.append(r.sensitivities)
            else:
                raise SimulationError("Chunk result missing sensitivity data")

        full_sens = np.concatenate(sens_parts, axis=2)

        # The stitched result is the first chunk's with its parameter axis
        # widened. Every chunk integrated the same trajectory and was stamped by
        # the same report passes, so everything off that axis is the first
        # chunk's: the reported columns, the volume factors and live sizes
        # as_roadrunner reads, the assignment-rule redirect, and the core behind
        # Result.state. It is copied whole rather than field by field because a
        # field list here missed each live-size map as a pass added one: a
        # conserved amount of 2 in a compartment growing at c' = 0.2 read 2, 1,
        # 0.667 through as_roadrunner, where run() reads 2 throughout (issue
        # #787). The chunks are discarded after this, so sharing their arrays is
        # safe.
        result = copy.copy(base)
        result.custom_attrs = dict(base.custom_attrs)
        result._sensitivities = full_sens
        result._sensitivity_params = list(all_param_names)

        # Issue #155: each chunk reported only its own parameter subset, so the
        # stitched matrix is their union — disjoint by construction, since the
        # chunks partition the parameter list.
        merged_ic_seed: dict[str, dict[str, float]] = {}
        for r in chunk_results:
            for sp, row in (r._ic_sensitivity_seed or {}).items():
                merged_ic_seed.setdefault(sp, {}).update(row)
        result._ic_sensitivity_seed = merged_ic_seed

        # GH #196/#197/#198 — carry the observable/expression *parameter* output
        # sensitivities through the same param-axis stitch. They are chunked on
        # the identical parameter axis as the species block, so they concatenate
        # along axis 2. Both blocks are populated at simulation time now (GH #197
        # observable runtime chain rule; GH #198 expression codegen evaluator), so
        # these are real concatenations whenever every chunk computed them. The IC
        # output blocks are not parameter-chunked, so they are the first chunk's,
        # as the species IC block is: empty, since no chunk asks for an
        # initial-condition axis.
        def _concat_param_block(attr: str) -> np.ndarray:
            parts = [getattr(r, attr) for r in chunk_results]
            empty = [p.size == 0 for p in parts]
            if all(empty):
                # Legitimately empty for *every* chunk: an interpreted run (no
                # codegen) or a model with no expression outputs. Matches the
                # species IC block, which is not parameter-chunked either.
                return np.empty((0, 0, 0))
            if any(empty):
                # Some chunks computed this output block and some did not — a real
                # inconsistency (e.g. codegen attached for only part of the run),
                # not "nobody computed it". Be as loud as the species path (which
                # raises on a chunk missing its sensitivity tensor) rather than
                # silently dropping the block to (0, 0, 0).
                missing = [i for i, e in enumerate(empty) if e]
                raise SimulationError(
                    f"Inconsistent '{attr}' across sensitivity chunks: "
                    f"chunk(s) {missing} are missing this output-sensitivity block "
                    "while others computed it. All chunks must produce the same "
                    "output-sensitivity blocks (check codegen is enabled uniformly)."
                )
            return np.concatenate(parts, axis=2)

        result._observable_sensitivities = _concat_param_block("_observable_sensitivities")
        result._expression_sensitivities = _concat_param_block("_expression_sensitivities")

        # GH #205 — the AR-species output-sensitivity redirect map and its
        # blocked set came with the copy, so species:<ar> selectors follow the
        # assignment expression on the stitched result too. GH #221: the tensor
        # rows themselves need no second pass here — each chunk's species block
        # was already filled from that chunk's own observable/expression block,
        # on the same parameter axis this concatenates along. A row is refused
        # where it is NaN in any chunk's columns (issue #742 refuses a row that
        # is not finite, which can depend on the columns), so the refused set
        # is the union over chunks, as a single run over every column has it.
        result._ar_sens_refused = frozenset().union(*(r._ar_sens_refused for r in chunk_results))

        return result

    # --- Steady-state solver ------------------------------------

    def _steady_state_library(self):
        """The compiled library at ``_codegen_so_path``, loaded once and kept
        loaded between steady-state solves (issue #2225).

        Each solve loaded the library and closed it again on return, most of a
        warm solve on a small model, where the core simulator has kept its own
        loaded for ``run()`` since GH #77. This holds it as long as the
        Simulator does, and loads again when the path changes. ``None`` when
        there is no library, or when it does not load here: the solve then
        loads it itself and raises what it raised before. A path that did not
        load is remembered (as the path alone), so it is not tried twice a call.

        Not on Windows, where a loaded DLL cannot be deleted or replaced: there
        a solve loads the library and closes it, as it always has, so a
        Simulator that only solves steady states leaves the file free.
        """
        path = self._codegen_so_path
        held = self._ss_codegen_library
        if not path or not _holds_loaded_libraries():
            self._ss_codegen_library = None
            return None
        if isinstance(held, str):
            if held == path:
                return None  # it did not load: the solve says why
        elif held is not None and held.path == path:
            return held
        from bngsim._bngsim_core import _LoadedLibrary

        try:
            held = _LoadedLibrary(path)
        except RuntimeError:
            self._ss_codegen_library = path
            return None
        self._ss_codegen_library = held
        return held

    def steady_state(
        self,
        *,
        tol: float = 1e-9,
        max_time: float = 1e6,
        method: str = "integration",
        rtol=None,
        atol: AtolLike | None = None,
        max_steps=None,
        sensitivity_params=None,
        mask=None,
        criterion: str = "scaled",
    ):
        """Find the steady state of the ODE system f(y) = 0.

        A model with an event, or one that reads the time (``time()`` or a
        table function indexed by time, in a rate law, a rule or a reported
        function), is refused with :class:`SimulationError` (issue #710): the
        solvers read the right-hand side at ``t = 0`` and fire no event.
        Integrate such a model with :meth:`run`.

        Solver methods:

        - ``"integration"`` (default): CVODE BDF integrated until ``criterion``
          is met (by default ``"scaled"``; ``"residual"`` is BNG2.pl's
          ``||f(y)||_2 / n_species < tol``, ``run_network -c``).
        - ``"newton"``: two-tier integrate-first solver. The *same* CVODE burst
          carries the state into the physical root's basin, then KINSOL
          polishes. The polish is accepted only once it is *seed-stable*
          (agrees across two successively tighter bursts) **and** carries no
          eigenvalue in the right half-plane (issue #78, see
          :attr:`SteadyStateResult.root_stability`); otherwise integration
          continues. Seeding Newton at the raw initial condition instead can
          converge to a spurious root of ``f(y)=0`` the trajectory never
          reaches, or walk a species negative into ``NaN`` (GH #27) — hence the
          burst.
        - ``"kinsol"``: accepted alias for ``"newton"``.

        Both tiers factor the model's closed-form Jacobian when it has one and
        ``jacobian=`` asks for it (issue #127): ``CVodeSetJacFn`` on the march,
        ``KINSetJacFn`` on the polish, the latter projected onto the polish's own
        unknown set. ``jacobian="fd"`` pins the difference quotient instead — one
        RHS evaluation per unknown per Jacobian setup, which is what both tiers
        paid unconditionally before #127. ``ss.solver_jacobian_source`` reports
        which matrix was factored. The same option still selects how the
        *stability certificate* and ``dY_ss/dp`` build theirs.

        Because ``"newton"`` integrates first and only then polishes, it is
        ``"integration"`` plus extra work: across six published dose-response
        models it cost 1.4-3.9x more wall clock (GH #28), which is why
        ``"integration"`` is the default. Two things still argue for
        ``"newton"``:

        - **A much tighter root.** The polish lands near a residual of ~1e-13
          where integration stops the moment it crosses ``tol`` (~1e-9) — worth
          having when the steady state feeds a stiff downstream solve.
        - **A tight ``max_time`` budget.** Newton reaches ``tol`` from a
          *looser* burst than integration needs on its own, so when ``max_time``
          is cut well below the default it can converge where integration runs
          out of time. At the default ``max_time=1e6`` this does not happen on
          any model in the benchmark corpus, but at ``max_time=1e3`` several
          models flip.

        The march stops at each switch a clock or the state turns on the way
        (issue #2058), and follows a
        state that slides along a switch's surface to its rest there. A state
        at rest only until a clock turns a switch is not at rest. Newton's root
        is taken only where each switch reads there as it was solved with, and
        ``"newton"`` is refused where the state rests on the surface of a
        switch, held there by the rates on its two sides (code
        ``solver.branches_not_settled``); ``"integration"`` returns that rest.

        Parameters
        ----------
        tol : float
            Convergence tolerance on ``||f(y)||_2 / n_species``. Default 1e-9.
            Both criteria ask it.
        criterion : str
            What ``converged`` asks of a state (issue #1001).

            - ``"scaled"`` (default): the parity test,
              ``||f(y)||_2 / n_species < tol``, and the run test. A run taken
              on from the state for ``max_time`` (at most 1e6) moves no species
              by more than ``rtol·|y_i| + atol_i``: what tells a state the
              system rests at from one under ``tol`` that a run leaves (a model
              in small units, or a slow one). A state that holds a measured
              concentration below zero, by no more than a state may (the
              larger of 1e-7 of the largest species and the least ``atol``),
              is asked again with it at 0, where that moves a rate: a run from
              there must take no species further from the state than where it
              starts, since a root that only a concentration below zero holds
              up is no steady state. A root deeper below zero than that, or
              one a run at these tolerances does not leave, can still pass. An
              unstable root that a run from it does not leave passes otherwise
              (the cubic's 0.3); on the Newton path
              :attr:`SteadyStateResult.root_stability` says so. ``atol_i`` is
              the march's own, never more than
              ``rtol`` times the largest species the solve starts with or
              reaches. The run is integrated at the march's ``atol`` too, but
              no species held coarser than :meth:`run` would hold it from the
              same start, given the same scalar, and none the state holds
              below zero coarser than :meth:`run` would from that state,
              which can hold the march's tighter: an
              :class:`ExactAtol` or a vector coarser than the model resolves
              nothing, and the march stops where its error leaves it, which a
              run at that ``atol`` does not see move. BIOMD0000000609, every
              species under 1.4e-13, held exactly to ``atol=1e-9`` with its
              adduct accumulator left out by ``mask``, stops on a root of
              ``f`` with species below zero that a run from it leaves at
              once. Where every species
              not ``$``-fixed starts at 0, the scale is :meth:`run`'s there
              too: the smallest species above 0, a ``$``-fixed one included,
              but not above 1, and 1 where every species is at 0. The Newton
              step ``δ = −J⁻¹f`` from the state to the root, within the same
              tolerances, decides where the solve stops
              (up to 512 unknowns), which takes the issue's cubic at a scale
              of 1e-9 on from 0.894 to its root at 1, and the state it stops at
              is polished by KINSOL, on the conserved totals of the state the
              solve starts from; the step decides nothing about
              ``converged``. Where the rounding of ``f`` at the root is above
              ``tol`` (a stiff model, or one in large units), a state over
              ``tol`` passes the parity test where every rate is what rounding
              leaves of its terms, the step is within tolerance and the
              totals are the start's (issue #2198), so ``ss.residual`` can be
              above ``tol`` on a converged solve. ``mask`` says which species
              are measured, not which move: the step moves every species but a
              ``$``-fixed one and a masked one that nothing reads or that
              reads nothing (a counter), which is held; the run moves every
              species but a
              ``$``-fixed one. A scalar ``atol``, the call's, the one
              :meth:`set_tolerances` gives, or the default 1e-8, is a
              ceiling, as :meth:`run` reads one: each species is marched at
              the smaller of what ``atol="auto"`` gives it and the scalar, so
              ``atol=1e-8`` is the same solve as none. The scalar alone is no
              tolerance for a model in small units, nor ``"auto"`` for a
              species that starts large and settles small. Where the solve
              at that ceiling ends on a failure of the integrator, it is
              made once more with a species that starts at 0 held no finer
              than machine epsilon of the largest species, and
              :attr:`SteadyStateResult.atol_retried` says that the answer
              is the second solve's: a species that decays to 0 beside one
              that starts at 28,337 was held to 6.3e-18, under the rounding
              of its own rate, and CVODE spent its steps there. The second
              solve's answer is taken only where no eigenvalue of the
              Jacobian leaves it within ``max_time``.
              :class:`ExactAtol` holds every species to the number itself.
            - ``"residual"``: ``||f(y)||_2 / n_species < tol``, BNG2.pl's test
              alone, kept for comparisons with ``run_network``. (With a
              ``mask`` that leaves out a species a kept one reads, the left-out
              species is asked to be at rest as well, by a Newton step that
              measures the kept species too: see ``mask``.) The norm is in
              the model's units of concentration per unit time, so a model in
              molar units, or a slow one, passes it far from its steady state:
              the cubic ``X' = -k·x·(x - 0.3)·(x - 1)`` at a scale of 1e-9 came
              back ``converged=True`` at x = 0.894, 1.003 and 0.131 after one
              step, where every run ends at 1.

            Under ``"scaled"`` the run test and the step are reported as
            :attr:`SteadyStateResult.continued_run_distance` and
            :attr:`SteadyStateResult.newton_distance`.
        max_time : float
            Max integration time for the integration path, and how long the
            run of ``criterion="scaled"``'s run test is taken on for, up to
            1e6. Default 1e6.
        method : str
            ``"integration"`` (default), ``"newton"``, or ``"kinsol"``
            (alias for ``"newton"``).
        rtol : float, optional
            Relative tolerance for the CVODE march, and under
            ``criterion="scaled"`` for the run test. Default ``1e-8``.
        atol : float or array_like or ``"auto"``, optional
            Absolute tolerance for the CVODE march — scalar, or one value per
            species ordered like :attr:`Model.species_names`. See
            :meth:`run` for the contract. Under ``criterion="scaled"`` a
            scalar is a ceiling per species (see ``criterion``); under
            ``"residual"`` it is used as given, as is an
            :class:`ExactAtol` under either. This is the accuracy the march is
            held to on the way to the root, and under ``criterion="scaled"``
            the run test's; ``tol`` above is the separate test for having
            arrived, a single norm over all species.
        max_steps : int, optional
            Max CVODE internal steps per output point.
        sensitivity_params : list[str], optional
            Parameter names for dY_ss/dp sensitivity. Requires code generation,
            exactly as :meth:`run` and :meth:`compute_all_sensitivities` do —
            see the sensitivity note below. A name the model does not have
            raises :class:`ParameterError` (``param.not_found``) and one name
            given as a string :class:`ArgumentTypeError`, as the constructor's
            ``sensitivity_params`` does.
        mask : array-like of bool, or sequence of str, optional
            Which species the convergence test covers (issue #74). A boolean
            array of length ``n_species`` (``True`` = keep), or the species
            names to keep. ``None`` (default) tests every species, which is the
            BNG2.pl parity criterion. A left-out species that a kept one
            reads, directly or through other left-out species, is not
            measured by the test but has to be at rest before a Newton root,
            the start, or a stop under ``criterion="residual"`` is taken
            (issue #1526). See the accumulator note below.

        Returns
        -------
        SteadyStateResult

        Notes
        -----
        **Write-only accumulators (issue #74).** A species some reaction
        produces and none consumes — a ``degraded`` / ``produced`` /
        ``secreted`` pool counting cumulative flux, a common BNGL idiom — has a
        constant non-zero derivative forever. ``||f(y)||_2 / n_species`` then has
        a floor above ``tol`` and this method reports ``converged=False`` however
        far it integrates, even when every other species is settled to 1e-10.
        ``mask`` restricts the test to the subspace that *does* have a steady
        state; :meth:`Model.is_pure_sink` finds the accumulators structurally, so
        the recipe needs no hand-listed species::

            ss = sim.steady_state(method="newton", mask=~model.is_pure_sink())

        Everything still integrates — the excluded species' equations stay in
        the RHS and their trajectories come back in ``ss.concentrations``. What
        the mask restricts is the residual norm (over ``n_included``, so ``tol``
        keeps its meaning), the KINSOL polish's unknown set, and the
        ``dY_ss/dp`` linear system; those last two have to follow, because an
        accumulator contributes a structurally zero Jacobian *column* and makes
        both systems singular at every seed. Excluded species come back with a
        NaN ``dY_ss/dp`` row: no steady value, no steady-state gradient.

        A mask says which species are measured, not which move (issue #1526).
        An excluded species that a kept one reads, directly or through other
        excluded species, is an input of the kept ones: while it moves, the
        kept species are at rest only for now. A Newton root, the start, and a
        stop under ``criterion="residual"`` are taken only where every such
        input is at rest: the Newton step from the state moves no input and no
        kept species by more than its tolerance (``rtol·|y_i| + atol_i``), and
        an input whose rate reads no species, which that step holds, has a rate
        of 0. Where the step cannot be had (above 512 unknowns, for one, or
        through a singular Jacobian) the rate is within 100 times the rounding
        floor of its terms. Under ``"residual"`` inputs whose own residual is
        under ``tol`` pass as well; so do inputs under ``"scaled"`` above 512
        unknowns, an input whose rate reads no species aside. A read is an
        entry of the Jacobian's pattern (a reaction at a rate constant of 0
        still makes one), and a ``$``-fixed species is no input. The inputs do
        not enter ``ss.residual``, ``n_residual_species`` or
        ``excluded_species``. A Newton solve with no integration first
        (``steady_states``, or ``steady_state_batch`` with
        ``newton_burst=False``) does not ask.

        When a solve fails, ``ss.unconverged_pure_sinks`` names any accumulator
        that was in the test and is carrying flux — that is a structural floor,
        not a slow tail, and no ``max_time`` will move it. Detection is not a
        convergence verdict, though: ``A -> B`` with nothing feeding ``A`` has a
        textbook pure sink and converges anyway, because the flux dies out. The
        time-course early stop, ``run(steady_state=True)``, keeps the
        unrestricted criterion and takes no mask.

        **Codegen (issue #63).** The solve runs whatever RHS this Simulator's
        :attr:`codegen_backend` reports — the compiled ``.so``, the MIR JIT, or
        the ExprTk interpreter. Until #63 the steady-state path read no codegen
        option at all, so a Simulator built with ``codegen=True`` still solved
        interpreted; ``ss.rhs_backend`` now reports which backend actually ran.

        **Sensitivity requires codegen.** ``dY_ss/dp = -J⁻¹·(∂f/∂p)`` used to
        build *both* factors from finite differences. It now prefers the model's
        analytical Jacobian and the analytical ``∂f/∂p`` the codegen sensitivity
        RHS emits, and — like :meth:`run` and :meth:`compute_all_sensitivities`
        since GH #214 — refuses rather than silently degrading when codegen is
        unavailable. ``ss.sens_jacobian_source`` / ``ss.sens_dfdp_source`` report
        which path each factor took. Since GH #67 a Functional model whose rate
        laws are smooth algebra has an analytical ``∂f/∂p`` here too — it is the
        same emitted ``bngsim_codegen_sens_rhs``, read at ``yS = 0``. What still
        differences that factor, with a warning, is Michaelis-Menten and the
        Functional laws carrying a condition or a non-smooth builtin.

        The expression block ``d(func)/dp`` is compiled code too (issue #75): it
        is evaluated by ``bngsim_codegen_output_sens``, the GH #198 chain rule a
        CVODES forward-sensitivity ``run()`` already uses, fed the solved
        ``dY_ss/dp`` columns — so a steady-state gradient and a long-run one come
        from the same evaluator.

        **Where there is no closed form, the derivatives are exact all the
        same** (issue #1330): the Jacobian, ``∂f/∂p`` and a function's row are
        taken by dual numbers through the interpreter, each law and function as
        it is evaluated, differentiated branch by branch with no step. That
        covers ``jacobian="fd"``, a model whose closed form declines a law, a
        rate law the sensitivity emitter declines (Michaelis-Menten, a condition,
        a non-smooth builtin), and a function the compiled chain rule declines
        (a table function, ``if()``, ``abs()``, ``max()``). At a steady state
        that sits exactly where a law changes branch, the answer is taken from
        each side, and refused where the two differ. Only a model the dual
        evaluation cannot follow (a ring of functions that read each other,
        ``rateOf``) falls back: its Jacobian and ``∂f/∂p`` to difference
        quotients checked at more than one step (issue #1002), and its function
        rows to ``NaN``, which ``ss.output_sensitivities`` refuses by name, with
        the reason. ``ss.sens_jacobian_source``, ``ss.sens_dfdp_source`` and
        ``ss.sens_output_source`` say which path each took. The *observable*
        block is an exact linear projection through the group factors and never
        differences anything.
        """
        if self._method != "ode":
            raise UsageError(
                f"steady_state() is only supported for method='ode', not method='{self._method}'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        self._raise_if_no_steady_state_to_solve_for("steady_state()")
        self._raise_if_a_conservation_law_is_not_conserved("steady_state()")

        # Issue #74 — resolve the convergence-test subspace before anything
        # expensive runs, so a bad mask is an immediate error rather than a solve
        # that quietly tested the wrong species.
        mask_selector = _resolve_ss_mask(mask, self._model)
        # A string here was read as one-letter names, and a name the model lacks
        # failed the solve as run.failed (issue #1925), as in the constructor.
        sensitivity_params = _sensitivity_names_arg("sensitivity_params", sensitivity_params)
        # An SBML display name of one parameter is that parameter (issue #1970).
        sensitivity_params = _by_name(self._model, sensitivity_params, "parameters")

        if sensitivity_params:
            # Issue #164/#170 — the same refusal the constructor applies, and
            # only for the same narrow set. A steady-state column reads ∂f/∂p out
            # of the same emitted sensitivity RHS and solves J·(dY/dp) = −∂f/∂p,
            # so it inherits whatever that column is: right for a writable size
            # now that stage 3 emits the storage half, and refusable for exactly
            # the sizes whose write is refused. (Of x(0), a steady state keeps
            # only its conserved totals, whose seed is handed over below, issue
            # #704; the ∂f/∂V half is the one in play here, and it is complete.)
            self._raise_if_logical_word_symbols(self._model)
            self._raise_if_compartment_size_params(list(sensitivity_params))
            self._raise_if_folded_at_load_params(list(sensitivity_params))
            # Issue #329 — a function's backing slot is refused here for the
            # same reason the constructor refuses it: ∂f/∂p is read out of that
            # same emitted sensitivity RHS, where the slot is a value the engine
            # rewrites rather than a coordinate, so the column is structurally
            # zero at steady state too.
            self._raise_if_function_backed_params(list(sensitivity_params))
            self._raise_if_unknown_sensitivity_names(
                self._model, sensitivity_params, takes_ic=False
            )
            # Issue #704 — what a conserved total does to a column, before
            # anything is compiled for it.
            self._raise_if_conserved_total_sensitivity_unknown(list(sensitivity_params))
            # Issue #63 — the same hard codegen requirement run() and
            # compute_all_sensitivities() apply (GH #214): dY_ss/dp wants the
            # analytical ∂f/∂p the codegen sensitivity RHS emits, so a request
            # that cannot get one is refused rather than quietly answered from
            # √eps-noisy difference quotients.
            #
            # Issue #75 — and the artifact must carry bngsim_codegen_output_sens
            # too, or d(func)/dp has no row in compute_ss_output_sensitivity
            # (issue #1002: it is not differenced). Bare _auto_codegen_for_sensitivity
            # never emits that symbol from here: it is gated on the model's
            # _want_output_sens, which the CONSTRUCTOR sets from its own
            # sensitivity_params, while this is a METHOD argument. A no-op when a
            # codegen artifact with output sens is already attached.
            self._prepare_output_sens_codegen()

            # Issue #414 — dY_ss/dp reads ∂f/∂p out of the same sensitivity RHS,
            # so a model that declines it over a moving rate-law crossing lands on
            # the difference quotient here too. Refuse rather than solve
            # J·(dY/dp) = −∂f/∂p from a gradient flagged wrong at the crossing.
            self._raise_if_uncompensated_crossing_sensitivities(time_course=False)

        from bngsim._bngsim_core import SteadyStateOptions

        opts = SteadyStateOptions()
        opts.tol = tol
        opts.criterion = criterion
        opts.max_time = max_time
        opts.method = method
        opts.rtol = rtol if rtol is not None else self._rtol
        # Issue #196 / #213 — scalar, per-species, or tracking for the march.
        start = np.array(self._model.get_state(), dtype=float)
        own_atol = self._steady_state_atol(atol, criterion, start, opts.rtol)
        self._resolve_atol(own_atol, opts.rtol, where="steady_state(atol=...)").apply_to(opts)
        opts.max_steps = max_steps if max_steps is not None else self._max_steps
        # Each solve places its own bet on the closed-form Jacobian, and the
        # march retries on the difference quotient where CVODE gives up (issue
        # #127). An earlier solve's failure is not evidence about this one, at
        # other values or from another start, so it is not carried over: a
        # solve's answer does not depend on what was solved before it (issue
        # #1722). Pass jacobian="fd" to skip the attempt.
        opts.jacobian = self._jacobian
        # Issue #128 — the Simulator's dense/sparse override reaches the march,
        # which routes by the same rule run() does. Before this, a Simulator
        # built with force_sparse_linear_solver=True still factored densely here.
        opts.force_dense_linear_solver = self._force_dense_linear_solver
        opts.force_sparse_linear_solver = self._force_sparse_linear_solver
        opts.klu_ordering = self._klu_ordering
        if self._codegen_so_path:
            opts.codegen_so_path = self._codegen_so_path
            opts.codegen_library = self._steady_state_library()
        if self._codegen_c_source:
            opts.codegen_c_source = self._codegen_c_source
        # Issue #904 — the march roots what a plain run() roots (issue #897),
        # so a window on the approach is not stepped over: at these parameter
        # values, so not a condition they decide (issue #1636).
        opts.state_switch_conditions = list(self._model._state_switch_roots_at_run_values())
        if sensitivity_params:
            opts.sensitivity_params = list(sensitivity_params)
            # Issue #704 — ∂x(0)/∂p, the seeding a time course starts from. A
            # conserved total is Σ L·x(0), so a parameter that sets an initial
            # amount moves the steady state through it: dY_ss/dA0 = [1/3, 2/3]
            # for A <-> B started at A0, where the totals held fixed gave
            # [0, 0]. From the same triples run() seeds with, so the two cannot
            # drift; with none injected the core's identity seeding applies.
            triples, injected = self.model._ic_sensitivity_triples()
            if injected:
                opts.set_ic_param_sens([t for t in triples if t[2] != 0.0] or [(-1, 0, 0.0)])
        # GH #247 — an AssignmentRule-target species is emitted ``fixed``, so its
        # RHS row is identically zero and it is not an unknown of f(y) = 0 at all:
        # its value is dictated by the rule. Leaving it in makes J structurally
        # singular and the dY_ss/dp solve refuses the WHOLE model, gradient and
        # all. Fold it out of the subspace, exactly as #74 does for the zero
        # *column* an accumulator contributes.
        mask_selector = self._ss_mask_excluding_ar_species(mask_selector)
        if mask_selector is not None:
            opts.steady_state_mask = mask_selector

        logger.info(
            "Finding steady state: method=%s, tol=%.1e",
            method,
            tol,
        )

        try:
            core_result, retried, steps, rhs_evals = self._find_steady_state(
                self._model, opts, own_atol, start, "steady_state(atol=...)"
            )
        except RuntimeError as e:
            if self._refuses_by_name(e):
                raise
            raise SimulationError(f"Steady-state computation failed: {e}") from e

        result = SteadyStateResult(core_result)
        result._count_second_solve(retried, steps, rhs_evals)
        result._expressions_reading_clock = frozenset(self.model._core.functions_reading_clock)
        self._note_ss_unsupported(result)
        self._apply_ss_ar_report_map(result)
        self._apply_ss_ar_sensitivity_map(result)
        self._apply_ss_varvol_report_maps(result)

        logger.info(
            "Steady state %s: method=%s, backend=%s, residual=%.2e, steps=%d, species_tested=%d",
            "converged" if result.converged else "FAILED",
            result.method_used,
            result.rhs_backend,
            result.residual,
            result.n_steps,
            result.n_residual_species,
        )
        self._note_ss_jacobian_retry(result)
        self._warn_about_pure_sinks(result)
        self._warn_about_ss_sensitivity(result)
        self._raise_if_not_an_isolated_root(result, max_time, mask is not None)
        self._raise_if_the_step_decides(result)
        self._raise_if_the_side_decides(result)
        if sensitivity_params and result.sens_dfdp_source != "automatic-differentiation":
            # Issue #1332 — a dual-number ∂f/∂p takes a parameter on a kink
            # from each side, and the solve refuses it above with both columns
            # (issue #1330). A compiled one took sign(0) = 0 and the half at a
            # tie, and a difference quotient their average: only this finds it.
            self._raise_if_param_on_a_kink(list(sensitivity_params), conditions=True)
        return result

    def _refuses_by_name(self, e: RuntimeError) -> bool:
        """Whether a solve that raised ``e`` refused the model by name, where
        the error is raised as it is. Only the held engine's do."""
        return False

    @staticmethod
    def _rule_sizes_that_move(model: Model, ruled: list[str], params: Sequence[str]) -> list[str]:
        """The compartments of *ruled* whose assignment rule can move (issue #961).

        The right-hand side divides by the size the model loaded at, not the one
        the rule gives (issue #745). That is the size all along where the rule
        reads nothing that moves: no species or observable, not the time, and
        no parameter in *params*, whose column moves the size with it. Each of
        those is followed through the functions and derived parameters the rule
        reads; a name that is none of them, a parameter, a built-in constant, a
        function or a call, is taken to move. The clock is the core's own walk
        (``functions_reading_clock``), which also sees a table function indexed
        by it: the engine spells it ``time()``, which reads as a call.
        """
        if not ruled:
            return []
        from bngsim._codegen import _BUILTIN_CONSTANT_VALUES
        from bngsim._model import _NUMBER_OR_NAME

        core = model._core
        data = core.codegen_data()
        bodies = {f["name"]: f["expression"] for f in data["functions"]}
        derived = {p["name"]: p["expression"] for p in data["parameters"] if p["expression"]}
        constants = {p["name"] for p in data["parameters"]} | set(_BUILTIN_CONSTANT_VALUES)
        clocked = set(core.functions_reading_clock)
        asked = set(params)

        def moves(name: str, seen: set[str]) -> bool:
            if name in seen:
                return False
            seen.add(name)
            if name in clocked:
                return True
            text = bodies.get(name, derived.get(name, ""))
            for match in _NUMBER_OR_NAME.finditer(text):
                word = match.group(1)
                if not word:
                    continue  # a number, with its exponent (`1e-15`)
                if word == "time" or word in asked:
                    return True
                if word in bodies or word in derived:
                    if moves(word, seen):
                        return True
                elif text[match.end() :].lstrip().startswith("("):
                    continue  # a built-in call; its arguments are read on their own
                elif word not in constants:
                    return True  # a species, an observable, or a name not known here
            return False

        return [c for c in ruled if c in asked or moves(c, set())]

    @staticmethod
    def _laws_across_sizes(model: Model) -> list[list[int]]:
        """The species of each conservation law that spans compartments of
        different size (issue #758). None where no reaction has the
        per-species divide: no law carries a size there, whatever volume
        factors its species have."""
        data = model._core.codegen_data()
        if not any(r.get("per_species_volume_scaling", False) for r in data["reactions"]):
            return []
        volumes = [float(sp["volume_factor"]) for sp in data["species"]]
        return [
            members
            for members in model._core.conservation_law_members()
            if len({volumes[i] for i in members}) > 1
        ]

    #: The least the determinant of the system ``dY_ss/dp`` is solved on may
    #: keep of itself when the state is corrected by one Newton step, and the
    #: reciprocal of the most it may gain; outside that the steady state is not
    #: an isolated root and the columns are refused (issue #995).
    #: ``ss_measure_root`` in ``steady_state.cpp`` says what is measured and why
    #: the matrix at the returned state cannot be asked instead. A root of
    #: order m keeps ((m-1)/m)^(m-1): 1/2 at a double root, 0.58 at 1.5, and
    #: 0.70 at 1.2, which the limit lets by. The columns of such a root are
    #: then asked like any others, and settle at nothing or do not settle.
    #:
    #: Measured over the corpus (issue #995): the 585 ``ode_fullnet`` networks
    #: and the 1,323 BioModels SBML files, with up to 40 parameters each. 791
    #: return finite columns on main (12,503 columns). Each column was held
    #: against the forward sensitivities of a run to 1e5 where that run had
    #: settled, and 2,041 of them, in 777 models, against central differences
    #: of plain runs to 1e5 and to 1e6, which decide where the two disagree.
    #: A column is wrong where an entry, over its species' scale, is more than
    #: 1% of the column's largest such entry from that (a column whose every
    #: entry is under 1e-3/|p| is judged against that). A model that is refused
    #: is judged by the columns at the state the solver stopped at, which are
    #: main's. Main's own columns: 651 models right and 102 wrong, of which
    #: main returned 40 with nothing logged, 60 beside the warning and 2 it
    #: refused (#758); 38 without a verdict.
    #:
    #:   ==================  =======  ==========================  ==============
    #:   ratio               limit    right and returned (646)    beyond it
    #:   ==================  =======  ==========================  ==============
    #:   determinant         0.6      0.96 to 1.2                 0.59 and under
    #:   pivot share         1e-13    4.1e-8 at least             5.9e-14, under
    #:   condition           1e13     1.3e9 at most               3.4e13 and up
    #:   column shift        0.01     2.1e-3 at most              1.4e-2 and up
    #:   hold shift          0.01     6.7e-3 at most              1.2e-2 and up
    #:   relaxation          0.01     1.0e-3 at most              2.5e-2 and up
    #:   ==================  =======  ==========================  ==============
    #:
    #: Of the 791, 659 are returned: 646 right, 12 without a verdict, and one
    #: wrong, for which ``steady_state()`` itself stops at a state that is not
    #: where a run ends, at the default tolerances and whatever is asked. 132
    #: are refused: 72 wrong, 27 without a verdict and 33 right. Of main's 102
    #: wrong models, 76 are refused and 24 are returned right, at the root the
    #: solve stepped to. 448 of the results that are returned are not stepped,
    #: and those are main's to the last bit.
    #:
    #: The 33 right models that are refused: 10 on the determinant (four FceRI
    #: networks whose ligand does not dissociate, where the Jacobian is
    #: singular once the free receptor is gone and the columns asked agree with
    #: a time course all the same; states that are a root of higher order, or
    #: sit where a rate law switches), 10 where the run that is taken on ends
    #: at other columns (species still on their way at ``max_time``), 10 whose
    #: columns do not settle under the steps (six models of one family have
    #: species whose turnover stops when a cascade has run out: the Jacobian
    #: is singular at that state and the columns are 0/0 there, and what main
    #: returned is what they are a little short of it), 2 on the relaxation
    #: and 1 on an eigenvalue right of zero.
    #:
    #: ``min|U|/max|U|``, which this replaces, has no cut that does better than
    #: 10 right models refused and 50 wrong ones returned; at the 1e-8 it warned
    #: at, 33 and 40. The same ratio after the matrix is equilibrated, and each
    #: pivot against the norm of its column, do worse (92 and 93 either way),
    #: and so does the rank at a state moved off the steady state (100). All
    #: three read the epidemic model of the issue as an ordinary system: at
    #: the state the solve returns its Jacobian has full rank, with a
    #: determinant of b·g·I, and is of order one in every entry after any
    #: scaling. What marks it is that the determinant goes with what is left of
    #: the residual.
    _SS_ROOT_DETERMINANT_RATIO_MIN = 0.6

    #: The largest the componentwise condition number of that system may be:
    #: the Perron root of ``|A⁻¹|·|A|``, how many times a relative error in
    #: each entry of the Jacobian is magnified in the columns. A matrix that is
    #: singular at every state has a pivot that is only what rounding left of a
    #: zero, and where the rows that cancel do not depend on the state a Newton
    #: step does not move it. A pool that is only produced and exchanges
    #: within itself reads 2e16 (BIOMD0000000328). Two products of one branch
    #: read 3.7, which is why the pivots are asked as well. A system that is
    #: only stiff reads the ratio of its rates, 4·F/k for an exchange at F
    #: beside a step at k, and at this limit its columns are known to a
    #: thousandth, as at the least pivot share. (It was 1e12, with a message
    #: that called such a system singular.) The right corpus models that are
    #: returned are at 1.3e9 and under; the nearest above the limit is at
    #: 3.4e13.
    _SS_ROOT_CONDITION_MAX = 1e13

    #: A column of ``dY_ss/dp`` may move by this fraction of its largest entry
    #: when it is solved again at the state one Newton step on, each entry
    #: taken over its species' scale (``sens_species_scale``), and so may the
    #: state. The solve has stepped the state on by then, up to ten times,
    #: while a column moved by more than this of itself
    #: (``kColumnsSettled`` in ``steady_state.cpp``, the same number), and the
    #: state and columns it returns are the last. What is refused is a column
    #: that still moves by more than this of the larger of itself and
    #: ``1e-3/|p|``: one smaller than that is what rounding makes of nothing,
    #: and is returned as that (``kSmallColumn``).
    _SS_ROOT_COLUMN_SHIFT_MAX = 0.01

    #: The most of a column that a run of ``max_time`` may leave unestablished.
    #: Beyond it the column is that of a steady state no run of that length
    #: reaches: a species whose turnover is switched off at the steady state
    #: has a pivot that is a number, however small, and a column that is the
    #: ratio of two such.
    _SS_ROOT_RELAXATION_MAX = 0.01

    #: The least a pivot of that system's factorization may be of the terms it
    #: was computed from. A pivot nothing cancelled into is all of them, and one
    #: that is what a cancellation left is rounding's share, 1e-16: the matrix
    #: is singular whatever the state, and the componentwise condition number
    #: does not always say so (two sinks of one total: 3.7). A pivot can also
    #: be small for a reason: beside an exchange at F, a step at k has a pivot
    #: that is k/(2·F) of its terms. Rounding leaves 1e-16 of the terms, so at
    #: this limit a pivot is known to a thousandth of itself, and the columns
    #: with it; under it they are not known to the 1% the other limits ask.
    #: (It was 1e-10, which refused a chain with rates 5e9 apart whose columns
    #: main had to twelve digits, and called it singular.) Among the corpus
    #: models, those refused on this alone are at 3.6e-17 and under, and the
    #: least among the right ones that are returned is 4.1e-8.
    _SS_ROOT_PIVOT_SHARE_MIN = 1e-13

    #: The same two limits for a Jacobian that is a difference quotient
    #: (``sens_jacobian_source == "finite-difference"``: ``jacobian="fd"`` or
    #: ``"jax"``, or a model the closed form declines). Its entries are known
    #: to about 1e-8 of the fluxes in their row and not to rounding, so an
    #: entry a hundred million times smaller than its neighbours reads as
    #: nothing, and the measures above, which are taken on that matrix, do not
    #: see what it lost: a step of 0.28 into a pair that exchanges at 1e9 came
    #: back with a column of 0, every measure clean (and at 1e7 4.6% off, at
    #: 1e8 20%; at 1e6, a pivot share of 6e-7, 0.1%). These hold what
    #: cancellation loses of such a matrix. They do not hold what the
    #: difference itself gets wrong: its step is 1.5e-8 of the largest
    #: concentration in the model, for every species, and a term of second
    #: order in a species that much smaller is differenced over many times
    #: the species (7% off beside an unrelated species at 1e7, on main too,
    #: with a pivot share of 1).
    _SS_ROOT_PIVOT_SHARE_MIN_DIFFERENCED = 1e-6
    _SS_ROOT_CONDITION_MAX_DIFFERENCED = 1e6

    #: The most a column may move, of its largest entry, when it is solved
    #: again where a run ends that is taken on for ``max_time`` from a
    #: millionth beside the returned state.
    _SS_ROOT_HOLD_SHIFT_MAX = 0.01

    #: The most a deviation along an eigenvector of that system may grow in
    #: ``max_time``, as the exponent: the largest real part among the
    #: eigenvalues, times ``max_time``. Above it a state beside this one is more
    #: than 1% further off after a run of that length, and the state is not one
    #: the system rests at. The run that is taken on shows a state the system
    #: leaves by a hundredth of itself from a millionth away, a growth of 1e4;
    #: this shows the ones between, which a run of ``max_time`` is too short
    #: for, an oscillation among them that the relaxation does not see. Systems
    #: of up to 512 unknowns are asked, and larger ones for the species they
    #: have at a zero. Of the corpus models that are returned,
    #: none has an eigenvalue right of zero at all (643 with a spectrum; the
    #: nearest is at -3.4e-6, an exponent of -3.4). 39 models have one: 34
    #: are refused before this is asked, one by the run, and 4 by this. One
    #: of the 4 is right by the oracle, and the run that is taken on stays
    #: (BIOMD0000000546, at 6.2e-8). A species that is at nothing is among
    #: the unknowns, with what it would do if there were any: a state it
    #: would invade is refused also where nothing makes it and the run stays
    #: (BIOMD0000000908 without its `vs`, right by the oracle). A rule that
    #: left such a species out returned the slope of the branch the system
    #: leaves wherever something asked for made it in a way the rule did not
    #: look at, and lifted that one model of 791 (issue #961).
    _SS_ROOT_GROWTH_MAX = 0.01

    @staticmethod
    def _raise_if_the_step_decides(result: SteadyStateResult) -> None:
        """Refuse ``dY_ss/dp`` where a difference quotient of the state gives
        two answers at two steps (issue #1002).

        A species of the Jacobian's difference quotient is stepped by 1.5e-8 of
        the state's largest concentration, which keeps a small species out of
        the cancellation noise of the rows that read it. Beside a species at
        1e8, one at 0.87 is stepped by 1.5, and a term of second order in it is
        read as a secant across twice the species: dX*/ds came back 0.2025 for
        0.3619. Stepped by 1.5e-8 of itself, the species has the opposite
        failure: a term that reads it through a sum with something much larger,
        ``C*((K + X) - K)`` or a total minus what is bound, answers in steps of
        that sum's last bit, and the small step does not see it at all.
        Nothing in a row tells the two apart in every case. So the columns are
        solved with both, and returned where they agree, as the first gives
        them; where an entry of them is further apart than 1e-4 of itself
        (1e-10 of its column's largest, at least) they are refused. Curvature
        moves the first answer and rounding grain the second, so one both give
        is neither. (Held to 1e-4 of the column's largest entry, an entry small
        within its column passed 12% off.)

        The own step reads a term only where the row's rounding over it is
        smaller, and in a row that a much larger species is in, it is not:
        ``k*X**2`` in the rate of a species at 1e8 was compared with nothing,
        and dG*/ds came back 66.05 for 58.96. So the columns are solved a third
        time with those species, and species at 0, stepped by half the first
        step, whole columns, and refused where that answer is further than
        that from the first: a secant across the step moves with it, and a
        slope does not.

        A function's ``d/dp`` is not differenced at all (issue #1002): its row
        is NaN where the compiled chain rule has no derivative for it, and
        :meth:`SteadyStateResult.output_sensitivities` refuses it by name.
        """
        time_course = (
            "a time course with forward sensitivities run to the steady state, "
            "Simulator(model, sensitivity_params=[...]).run(...), reading "
            "result.sensitivities at the last time point"
        )
        why = (
            f"{_STEP_DECIDES_WHY} A closed-form Jacobian has neither failure; "
            'jacobian="auto" uses it where the model has one, which jacobian="fd" does '
            f"not. Otherwise take the columns from {time_course}."
        )

        def listed(names: list[str]) -> str:
            text = ", ".join(names[:5])
            return text + (f" and {len(names) - 5} more" if len(names) > 5 else "")

        def others(
            first: float, own: float, half: float, own_whose: str, half_whose: str, of: str
        ) -> str:
            # The second answers that are not the first (an answer that is no
            # number is not), and how far the furthest is.
            said = []
            if own != first:
                said.append(f"{own:.6g} with {own_whose} stepped by 1.5e-8 of itself")
            if half != first:
                said.append(f"{half:.6g} with {half_whose} stepped by half the first step")
            apart = "the further of them more" if len(said) > 1 else "more"
            return ", and ".join(said) + f", {apart} than 1e-4 of {of} from the first."

        opening = (
            "steady_state(sensitivity_params=...) does not return {what} for this model at "
            "this steady state: the Jacobian is a difference quotient, and "
            "the answer depends on its step. "
        )
        if result.sens_fd_disagree_species is not None:
            raise SimulationError(
                opening.format(what="dY_ss/dp")
                + f"d{result.sens_fd_disagree_species}/d{result.sens_fd_disagree_param} is "
                f"{result.sens_fd_floored:.6g} with every species stepped by 1.5e-8 of the "
                "state's largest concentration, and "
                + others(
                    result.sens_fd_floored,
                    result.sens_fd_own_step,
                    result.sens_fd_half_step,
                    listed(result.sens_fd_own_step_species),
                    listed(result.sens_fd_half_step_species),
                    "itself (1e-10 of its column's largest, at least)",
                )
                + f" {why}"
            )

    @staticmethod
    def _raise_if_the_side_decides(result: SteadyStateResult) -> None:
        """Refuse ``dY_ss/dp`` where the steady state sits where a rate law
        changes branch and the columns are not the same from the two sides
        (issue #1330).

        Where there is no closed form, the Jacobian and ``∂f/∂p`` are exact by
        dual numbers: each law as the interpreter evaluates it, differentiated
        along the branch it takes. At a state exactly on a branch point —
        ``if(X > c, ...)`` at X = c, ``abs(X)`` or ``max(X, 0)`` at X = 0, a
        step of ``floor()`` — that branch's derivative is one of two one-sided
        ones. The columns are solved with the matrices from each side; where
        they agree the side did not matter and they are returned, and where an
        entry differs by more than 1e-8 of itself (1e-10 of its column's
        largest, at least) the steady state has no derivative, and it is
        refused.

        A state held on a jump in a law's value is refused too, however the
        derivatives were taken: one within the solver's tolerance of a jump
        that no root of its branch is beside, where a Newton step to that
        branch's root changes some law's branch and leaves a larger residual
        than it started from. The branch's derivative is not the state's
        there.
        """
        if result.sens_held_species is not None:
            raise SimulationError(
                "steady_state(sensitivity_params=...) does not return dY_ss/dp for this "
                "model at this steady state: the state is held on a jump in "
                "a rate law's value (a comparison, if(), a step of floor() or rint()) that "
                "is within the solver's tolerance of it. A Newton step from it, to the root "
                "of the branches its derivatives are taken on, takes the residual of "
                f"{result.sens_held_species} from {result.sens_held_before:.3g} to "
                f"{result.sens_held_after:.3g} of its terms: that branch has no root here, "
                "and a state held on a jump does not move with a parameter as the branch "
                "would."
            )
        if result.sens_tie_species is None:
            return
        if result.sens_tie_jump:
            raise SimulationError(
                "steady_state(sensitivity_params=...) does not return dY_ss/dp for this "
                "model at this steady state: a rate law's value jumps where "
                f"{result.sens_tie_species} sits (a comparison, if(), a step of floor() or "
                f"rint()), and {result.sens_tie_param} moves {result.sens_tie_species} "
                f"(d{result.sens_tie_species}/d{result.sens_tie_param} = "
                f"{result.sens_tie_value:.6g} on the branch the state is on), so the steady "
                "state crosses the jump: it has no derivative in that parameter. A state "
                "beside the jump has one."
            )
        raise SimulationError(
            "steady_state(sensitivity_params=...) does not return dY_ss/dp for this model "
            "at this steady state: the state sits where a rate law changes "
            "branch (a comparison, if(), abs(), min() or max() at a tie, a step of floor() "
            "or rint()), and the derivative there depends on the side it is approached "
            f"from. d{result.sens_tie_species}/d{result.sens_tie_param} is "
            f"{result.sens_tie_above:.6g} from one side and {result.sens_tie_below:.6g} "
            f"from the other (the branch the state is on gives {result.sens_tie_value:.6g}). "
            "The steady state has no derivative in that parameter: a change of either sign "
            "moves it onto a different branch. A state beside the branch point has one."
        )

    def _raise_if_not_an_isolated_root(
        self,
        result: SteadyStateResult,
        max_time: float = 1e6,
        masked_by_caller: bool = False,
    ) -> None:
        """Refuse ``dY_ss/dp`` where the steady state is not an isolated root
        with a Jacobian of full rank that the system rests at, or the returned
        state is not on it (issue #995).

        ``-J⁻¹·(∂f/∂p)`` is the derivative of the steady state only where the
        steady state is an isolated root and the Jacobian has full rank there.
        Where the steady states form a continuum, which one a run ends at
        depends on the path it took, and the derivative of that end point is
        not in the root equations: ``S + I -> 2 I``, ``I -> R`` returned
        dS*/dg = 26.25 where the final-size relation and differences of runs
        give 66.05, with ``converged=True`` and one logged warning, and 0 with
        no warning where the sink was masked out.

        The solve takes one Newton step from the state it returned and factors
        its system again there (``ss_measure_root``), and an integration is
        taken on from that state for ``max_time``. What is read off is each a
        ratio of two quantities in the same units, so that none depends on the
        units of a species or the size of a compartment, as ``min|U|/max|U|``
        (``sens_jacobian_rcond``) did: that ratio falls with the square of a
        size ratio for an isolated root, and it reads 1.0 for the masked model
        above. The warning it gated, and the refusal it gated for a law across
        compartments of different size (issue #758), are both replaced by
        this. In the order they are asked:

        - a species ``mask=`` left out that an equation the columns are solved
          on reads: it is held where the solve left it, which is not its part
          in the derivative;
        - what the determinant keeps of itself: next to nothing where the
          Jacobian is singular at the steady state, a half at a double root,
          and all of it, to the accuracy of the solve, where the root is
          isolated. One that changes sign, or grows, is that of a state
          with a singular Jacobian or a discontinuity between it and its
          correction, or of a state far from the root;
        - what the smallest pivot is of the terms it was computed from, and the
          componentwise condition number, the Perron root of ``|A⁻¹|·|A|``:
          what tell a matrix that is singular whatever the state, whose zero
          pivot is rounding;
        - how far a column moves, and the state: ``tol`` bounds the residual
          and not the distance to the root, and a model with small
          concentrations is accepted where its columns are several percent
          off. The solve has stepped such a state on by then, and what is
          refused is one that has not settled;
        - whether the system rests there by its eigenvalues: the largest
          real part among them, over ``max_time``;
        - how far a column moves where a run ends that is taken on for
          ``max_time`` from a millionth beside the returned state: an
          integration stops at the first state under ``tol``, which a run may
          be passing, and a root can be one the system leaves;
        - how much of a column a run of ``max_time`` would leave unestablished:
          a state that is a root to the last bit, with a species in it that
          nothing turns over, has a column no run reaches.

        The request is refused whole where one column fails: which parameters
        are asked for together can decide it.
        """
        if result.sensitivity is None:
            return
        ratio = result.sens_root_determinant_ratio
        share = result.sens_root_pivot_share
        condition = result.sens_root_condition
        column = result.sens_root_column_shift
        drift = result.sens_root_hold_drift
        held = result.sens_root_hold_shift
        relaxation = result.sens_root_relaxation
        time_course = (
            "a time course with forward sensitivities run to the steady state, "
            "Simulator(model, sensitivity_params=[...]).run(...), reading "
            "result.sensitivities at the last time point"
        )
        continuum = (
            "Where the steady states form a continuum, the one a run ends at depends on "
            "the path it took (an epidemic that burns out, an irreversible branch to two "
            "products, a total that is conserved but not by a law of the model), and "
            "-J⁻¹·∂f/∂p is not the derivative of it: such a model returned 26.25 for "
            "66.05."
        )
        if masked_by_caller:
            continuum += (
                " With mask=, the columns are solved on the equations of the species the "
                "mask kept, and it is those that have no isolated root: a share of a "
                "conserved total that stays out of the masked species is set by the path."
            )
        else:
            continuum += (
                " If Model.pure_sink_species() names species, "
                "steady_state(mask=~model.is_pure_sink()) solves on the equations of the "
                "others, and returns their columns where those have an isolated root. Where "
                "it is one part of the model that has none, and the columns wanted are "
                "those of another that it does not touch, mask= with the species of that "
                "other part does the same."
            )
        remedy = f" Take the columns from {time_course}."
        opening = (
            "steady_state(sensitivity_params=...) does not return dY_ss/dp for this model "
            "at this steady state: "
        )
        not_isolated = (
            f"{opening}the steady state is not an isolated root of the equations the "
            "columns are solved on"
        )
        if result.sens_mask_held_species is not None:
            raise SimulationError(
                f"{opening}mask= leaves out {result.sens_mask_held_species}, which the rate "
                f"of {result.sens_mask_reader_species} reads. A species the mask leaves out "
                "is held where the solve left it, and that is its part in dY_ss/dp only "
                "where no equation the columns are solved on reads it: here the steady "
                f"state of {result.sens_mask_reader_species} moves with "
                f"{result.sens_mask_held_species}, whose own column the mask gives up. Leave "
                "out only species that nothing reads (Model.pure_sink_species(), "
                f"mask=~model.is_pure_sink()), or take the columns from {time_course}."
            )
        kept = self._SS_ROOT_DETERMINANT_RATIO_MIN
        # No ratio at all: the Newton step from the returned state is no
        # number, a rate or its derivative having no value there (k/B with B
        # at exactly nothing). It is said as that, below, and not as a
        # determinant. (Where the solver stops a little short of such a state
        # it is a later step that finds it; which of the two is the platform's
        # arithmetic.)
        no_value = math.isnan(ratio)
        if not no_value and not kept <= ratio <= 1.0 / kept:
            measured = (
                f"{not_isolated}, or the returned state is not on it. Corrected by one "
                "Newton step, the state gives those equations a determinant that is "
                f"{ratio:.2g} of the one the returned state gives (the limits are {kept:g} "
                f"and {1.0 / kept:.3g}; the pivot for "
                f"{result.sens_root_determinant_species} moves furthest): "
            )
            if 0.0 <= ratio < kept:
                read = (
                    "the Jacobian loses rank at the steady state the solve was approaching "
                    "(it is one of a continuum, or a root of higher order, which a species "
                    "nears as 1/t), or a rate law is discontinuous between the two states, "
                    "or the returned state is far from the steady state for the size of "
                    "its rates, which solving again with a smaller tol settles. "
                )
            else:
                # Negative, or above the upper limit.
                read = (
                    "a determinant that changes sign or grows so is not that of one matrix "
                    "at two states close together. A rate law is discontinuous between "
                    "the two, or the returned state is far from the steady state for the "
                    "size of its rates (tol bounds the residual and not the distance to "
                    "the root: solve again with a smaller tol), or the determinant is what "
                    "rounding leaves of a zero, and the Jacobian is singular whatever the "
                    "state. "
                )
            raise SimulationError(f"{measured}{read}{continuum}{remedy}")
        # A Jacobian that is a difference quotient has its entries to 1e-8 of
        # the fluxes, and the two limits that say what rounding leaves are those
        # of that.
        differenced = result.sens_jacobian_source == "finite-difference"
        share_least = (
            self._SS_ROOT_PIVOT_SHARE_MIN_DIFFERENCED
            if differenced
            else self._SS_ROOT_PIVOT_SHARE_MIN
        )
        condition_most = (
            self._SS_ROOT_CONDITION_MAX_DIFFERENCED if differenced else self._SS_ROOT_CONDITION_MAX
        )
        known_to = (
            "the difference quotient this Jacobian is leaves of them (about 1e-8; a "
            'closed-form Jacobian, jacobian="analytical" or codegen, has its entries to '
            "rounding and these limits a hundred million times further out)"
            if differenced
            else "rounding leaves of them"
        )
        apart = "1e5" if differenced else "1e12"
        if not no_value and not share >= share_least:
            raise SimulationError(
                f"{not_isolated}, or its columns cannot be computed. The pivot for "
                f"{result.sens_root_pivot_species} is {share:.1e} of the terms it was "
                f"computed from (the limit is {share_least:g}), which is what {known_to}. "
                "Either the pivot is a zero, and the Jacobian is singular whatever the "
                "state, as it is where a total is shared out among species that nothing "
                "takes it back from, or a quantity is conserved that no law of the model "
                f"holds; or two rates of the model are more than {apart} apart (an exchange "
                "beside a slow step), and the columns are not known to the 1% asked of "
                f"them. {continuum}{remedy}"
            )
        if not no_value and not condition <= condition_most:
            raise SimulationError(
                f"{not_isolated}, or its columns cannot be computed. A relative error "
                f"in the entries of the Jacobian is magnified {condition:.1e} times in the "
                f"columns (the limit is {condition_most:.0e}; the entry for "
                f"{result.sens_root_condition_species} takes most of it), and an entry is "
                f"known to what {known_to}. Either the Jacobian is singular whatever the "
                "state (at 1e16 its smallest pivot is what rounding leaves of a zero), as "
                "it is where a set of species is produced and never consumed, or a "
                "quantity is conserved that no law of the model holds; or two rates of the "
                f"model are more than {apart} apart, and the columns are not known to the "
                f"1% asked of them. {continuum}{remedy}"
            )
        stepped = float(result.sens_root_state_shift)
        limit = self._SS_ROOT_COLUMN_SHIFT_MAX
        if no_value or not column <= limit or not stepped <= limit:
            if no_value or (not column <= limit and result.sens_root_column_param is None):
                moved = "the columns cannot be solved there: a rate has no value at that state"
            elif not column <= limit:
                by = (
                    f"{column:.1%} of"
                    if math.isfinite(column) and column < 10
                    else f"{column:.3g} times"
                )
                moved = (
                    f"the column of {result.sens_root_column_param} still moves by {by} "
                    "its largest entry, each species taken over its own concentration (the "
                    f"limit is {limit:.0%})"
                )
            else:
                by = f"{stepped:.1%} of" if stepped < 10 else f"{stepped:.3g} times"
                moved = (
                    f"a step still moves {result.sens_root_state_species} by {by} what "
                    f"it is taken over (the limit is {limit:.0%})"
                )
            raise SimulationError(
                f"{opening}no state near the one the solve returned is one that a Newton "
                "step leaves where it is, with its columns. The columns are solved again a "
                "Newton step on, and where they or the state move the state is stepped "
                f"again, up to ten times: after the last, {moved}. The returned state is "
                "far from a root for the size of its rates (tol bounds the residual "
                "||f(y)||/n and not the distance to the root: this solve stopped at "
                f"{result.residual:.1e}, and a smaller tol starts the steps nearer), or the "
                "steady state is not an isolated root, or a species runs out through a "
                "rate that has no value at nothing, so that it cannot be shown to be at a "
                f"zero. The columns are those of {time_course}."
            )
        growth = float(result.sens_root_growth_rate)
        radius = float(result.sens_root_spectral_radius)
        if growth * max_time > self._SS_ROOT_GROWTH_MAX:
            raise SimulationError(
                f"{opening}the system does not rest at the state the solve returned. The "
                "Jacobian of the equations the columns are solved on has an eigenvalue "
                f"with a real part of {growth:.3g} there (the largest in size is "
                f"{radius:.3g}): a state beside this one is "
                + (
                    f"{math.expm1(growth * max_time):.0%} further from it"
                    if growth * max_time < 5.0
                    else f"exp({growth * max_time:.3g}) times as far from it"
                )
                + f" after max_time ({max_time:g}), where the limit is "
                f"{self._SS_ROOT_GROWTH_MAX:.0%}. -J⁻¹·∂f/∂p there is how the root moves, "
                "and not where a run ends. (A species that is at nothing counts, with "
                "what it would do if there were any, also where nothing in the model "
                "makes it; a time course is then the way to its columns.) Solve from a "
                f"state that is not on the root, or take the columns from {time_course}."
            )
        # A run that used up its steps before max_time was not seen to stay
        # either, whatever it had moved by then.
        reached = float(result.sens_root_hold_time)
        short = reached < max_time * (1.0 - 1e-12)
        # A state the solve stepped to is its own to answer for: it has to be
        # where the run from beside the solver's state ends, and not only a
        # state with the columns of that one.
        steps = int(result.sens_root_newton_steps)
        stayed = held <= self._SS_ROOT_HOLD_SHIFT_MAX and not short
        if steps > 0 and stayed and not drift <= self._SS_ROOT_HOLD_SHIFT_MAX:
            away = f"{drift:.0%}" if drift < 10 else f"{drift:.3g} times"
            raise SimulationError(
                f"{opening}the root the solve stepped to is not where a run ends. The "
                "columns of the state the solver stopped at moved under a Newton step, "
                f"and {steps} steps led to a root; the run taken on for max_time "
                f"({max_time:g}) from a millionth beside the solver's state ends "
                f"{away} from that root in {result.sens_root_hold_species}, of what that "
                f"species is taken over (the limit is "
                f"{self._SS_ROOT_HOLD_SHIFT_MAX:.0%}). The solver stopped beside a root "
                "the system leaves, or between two. Solve again with a smaller tol, or "
                f"take the columns from {time_course}."
            )
        if not held <= self._SS_ROOT_HOLD_SHIFT_MAX or short:
            if math.isnan(held):
                moved = (
                    "The run that was to be taken on from it for max_time "
                    f"({max_time:g}) failed, so that it is not known to stay there."
                )
            elif held <= self._SS_ROOT_HOLD_SHIFT_MAX:
                moved = (
                    "The run taken on from a millionth beside it did not get to max_time "
                    f"({max_time:g}): it was at t = {reached:.3g} after the "
                    f"{result.sens_root_hold_steps} steps it had (max_steps), so that it "
                    "is not known to stay there. An oscillation about the state does "
                    "this, growing or dying away, where it is slow to do either. Give the "
                    f"run more steps (max_steps), or take the columns from {time_course}."
                )
            elif not short and drift <= self._SS_ROOT_HOLD_SHIFT_MAX and not math.isinf(held):
                by = f"{held:.1%} of" if held < 10 else f"{held:.3g} times"
                raise SimulationError(
                    f"{opening}the columns at the state the solve returned are not those of "
                    "where a run from beside it ends, though the run ends beside it. Taken "
                    f"on from a millionth beside the state for max_time ({max_time:g}), the "
                    f"run moves no species by more than {drift:.1g} of what it is taken "
                    f"over, and the column of {result.sens_root_hold_param}, solved again "
                    f"where it ends, moves by {by} its largest entry (the limit is "
                    f"{self._SS_ROOT_HOLD_SHIFT_MAX:.0%}). A column that moves so under so "
                    "small a move of the state is not one the root decides: the Jacobian "
                    "is all but singular there, as it is where the turnover of a species "
                    f"has stopped. Take the columns from {time_course}."
                )
            else:
                state = f"{drift:.0%} of" if drift < 10 else f"{drift:.3g} times"
                moved = (
                    "Taken on from a millionth beside it, "
                    + (
                        f"to t = {reached:.3g}, where it had used its steps (max_steps) "
                        f"short of max_time ({max_time:g})"
                        if short
                        else f"for max_time ({max_time:g})"
                    )
                    + f", the run moves {result.sens_root_hold_species} by {state} what "
                    "it is taken over, and "
                )
                if math.isinf(held):
                    moved += (
                        "where it ends the equations the columns are solved on have no "
                        "solution: their Jacobian is singular there."
                    )
                else:
                    by = f"{held:.1%} of" if held < 10 else f"{held:.3g} times"
                    moved += (
                        f"the column of {result.sens_root_hold_param}, solved again where "
                        f"the run ends, moves by {by} its largest entry (the limit is "
                        f"{self._SS_ROOT_HOLD_SHIFT_MAX:.0%})."
                    )
            raise SimulationError(
                f"{opening}the state the solve returned is not one a run stays at. {moved} "
                "An integration stops at the first state whose residual ||f(y)||/n is "
                "under tol, which says where the run is and not where it is going, and a "
                "root can be one the system leaves, where "
                "-J⁻¹·∂f/∂p is how the root moves and not where a run ends. Solve again "
                "with a smaller tol, or from a state that is not on such a root, or take "
                f"the columns from {time_course}."
            )
        if not relaxation <= self._SS_ROOT_RELAXATION_MAX:
            raise SimulationError(
                f"{opening}the column of {result.sens_root_relaxation_param} is that of a "
                "steady state the model does not reach in the time the solve was given. A "
                f"run of max_time ({max_time:g}) would leave "
                f"{min(relaxation, 1.0):.0%} of the column unestablished (the limit is "
                f"{self._SS_ROOT_RELAXATION_MAX:.0%}): the system has a mode that slow, as "
                "it does where the turnover of a species is switched off at this state, "
                "and such a run leaves the species where it was. Raise max_time to solve "
                "for the state such a run does reach, or take the column from a time "
                "course with forward sensitivities over the times that matter."
            )

    def _raise_if_a_conservation_law_is_not_conserved(
        self, where: str, model: Model | None = None
    ) -> None:
        """Refuse a steady-state solve where a conservation law the model
        reports is not conserved by its own right-hand side (issue #758).

        The solvers eliminate one species a law and hold ``Σ L[k,i]·y_i``; the
        Newton root, its eigenvalues and ``dY_ss/dp`` are those of the reduced
        system. A law that the dynamics do not keep makes all three wrong with
        nothing said: ``A <-> B`` across compartments of size 1 and 2 was held
        at ``A + B``, which a run takes from 1 to 0.75, and the sensitivities
        came back 33% off and the eigenvalue -1.5 for -2. The laws are found
        with the compartment sizes in them now. This asks the right-hand side
        itself, at two states off the model's own, so that a law it does not
        keep for a reason the detector does not know of is an error and not a
        number. A law holds at every state, so any state will do.

        ``model`` is the one the solve runs on: the simulator's, or the clone
        an entry of ``steady_state_batch`` has written its parameters to.
        """
        if model is None:
            model = self._model
        k, drift, size = model._core.conservation_law_drift()
        if k < 0:
            return
        names = model.species_names
        members = model._core.conservation_law_members()[k]
        raise SimulationError(
            f"{where} is not supported for this model: a conservation law the model reports "
            f"(over {', '.join(names[i] for i in members[:4])}"
            f"{', ...' if len(members) > 4 else ''}) is not kept "
            f"by its own right-hand side. At a test state the law's total changes at "
            f"{drift:.3g}, against fluxes through those species of {size:.3g}. "
            "The steady-state solvers hold each such total, so the root, its "
            "eigenvalues and the sensitivities would be those of another system. "
            "Integrate the model with run() over a span long enough for "
            "the trajectory to settle, and read the state where it ends."
        )

    def _raise_if_no_steady_state_to_solve_for(self, where: str) -> None:
        """Refuse a steady-state solve of a model with an event, or whose state
        the time reaches (issues #710, #961).

        Both solvers look for a root of ``f(y)``, and evaluate the right-hand
        side at ``t = 0`` for the residual, the Newton step, the Jacobian and
        ``∂f/∂p``; the march integrates at the true time and tests convergence at
        ``t = 0``. Neither registers a root or fires an event. So a rate that is 0
        at ``t = 0``, ``k*(1 - exp(-time()))``, returned the initial state as
        converged in one step, and a model whose event sets a production rate at
        ``t = 2`` returned the state from before it, ``A = 0`` for ``1/kd``, with
        ``dA/dkd = 0`` for ``-1/kd²``. A rate that reads the time has no
        ``f(y) = 0`` to solve without a time being chosen, and an event needs a
        trajectory.

        What is asked is whether the time reaches the state
        (``NetworkModel.state_reads_clock``), and not only whether a rate reads
        it. A quantity the state is reported through that reads it has no steady
        value either, and came back at ``t = 0`` beside a state marked
        converged: an assignment-rule species ``S := B*(1 - exp(-time))`` as 0
        for 2/3, a species in a compartment sized by a rule on the time at 0.5
        for 0.25. A function that reads the time and that only reports is not
        refused: the state does not depend on it, and its own value is NaN
        (issue #961).

        A ``rateOf`` accessor is not a read of the time: it reads the state's own
        derivatives, which are 0 at a steady state.
        """
        # The checks are bngsim._describe.steady_state_refusals, which
        # Model.describe() reports from too (issue #1844).
        refusals = steady_state_refusals(self.model, where)
        if refusals:
            raise SimulationError(refusals[0][1])

    def _ss_mask_excluding_ar_species(self, mask_selector: list[int] | None) -> list[int] | None:
        """Drop AssignmentRule-target species from the steady-state subspace (#247).

        An AR-target species has no equation of its own: the loader emits its slot
        ``fixed``, so its RHS row — and therefore its Jacobian row — is identically
        zero, and its value comes from the rule instead. That makes it exactly the
        mirror of the write-only accumulator issue #74 introduced ``mask=`` for:
        an accumulator contributes a structurally zero *column* and a rule target a
        zero *row*, and either one makes ``J`` singular. Before this, one
        assignment rule made ``-J⁻¹·(∂f/∂p)`` refuse the entire model — including
        the perfectly well-posed gradients of every integrated species — under a
        message about a conservation-law continuum, which is a real but different
        cause.

        Excluding them also takes them out of the residual average, which is the
        right reading rather than a side effect: a slot whose derivative is
        identically zero contributes nothing to "has the system settled" but does
        inflate the divisor, making ``tol`` easier to meet the more rule targets a
        model has.

        A caller's own ``mask=`` is intersected, with one addition (issue
        #2034): a rule target the mask keeps is held at rest by the species its
        rule reads, which are kept in its place, even where the mask left them
        out (logged at info level). Its own slot
        never moves, so kept alone it tested nothing: ``Z := 2 M`` with only Z
        kept came back converged after one step at Z = 3e-11 for 2, and with Z
        and a fast W kept, at Z = 0.0705, the moment W came to rest. The reads
        are the rule's observable's species, or the species its function reads
        as the Jacobian's pattern reads them (:func:`_mask_with_rule_reads`),
        and a rule target among them is read through in turn. ``steady_states``
        reads its ``mask`` the same way.

        Returns *mask_selector* unchanged when the model has no AR species (so a
        .net model keeps the byte-identical no-mask path), and also when every
        species is one — the core rejects an empty subspace, and a model that is
        nothing but assignment rules has no ODE to solve anyway, so it should
        reach that error on its own terms rather than a mask this method
        invented.
        """
        amap = getattr(self._model, "_ar_report_map", None)
        if not amap:
            return mask_selector
        names = self._model.species_names
        ar_idx = {i for i, n in enumerate(names) if n in amap}
        if not ar_idx or len(ar_idx) >= len(names):
            return mask_selector
        base = (
            _mask_with_rule_reads(self._model, mask_selector)
            if mask_selector is not None
            else [1] * len(names)
        )
        keep = [0 if i in ar_idx else v for i, v in enumerate(base)]
        if not any(keep):
            # The caller's mask kept only rule targets whose rules read no
            # species but pure sinks or fixed ones. Their own selection is passed
            # on as main passed it: the core tests the slots they kept, which do
            # not move, so the test passes at once.
            return mask_selector
        return keep

    def _note_ss_unsupported(self, result: SteadyStateResult) -> None:
        """Record on *result* why the compiled chain rule has no derivative for
        each function whose row it left ``NaN`` (issue #1002).

        The reasons are the compiled code's own (:meth:`_expression_sens_support`),
        the ones ``Result.output_sensitivities`` refuses a time course's
        function by. Read only where a row was left: a block the chain rule
        answered whole needs none.
        """
        if result.sens_output_source not in ("partial", "none"):
            return
        names = set(result.expression_names)
        result._expression_sens_unsupported = {
            name: reason
            for name, reason in self._expression_sens_support().items()
            if reason is not None and name in names
        }

    def _apply_ss_ar_report_map(
        self, result: SteadyStateResult, model: Model | None = None
    ) -> None:
        """Report AR-target species at their rule's value, not the frozen slot (#247).

        The steady-state analogue of :meth:`_apply_ar_report_map`, and the same
        map. An AssignmentRule-target species is emitted ``fixed``, so
        ``concentrations`` holds the value its slot was seeded with at t=0 —
        ``2.0`` on the issue's fixture where the steady value is ``20.0``, while
        ``run()`` on the same model reports ``20.0``. Two entry points, one
        quantity, a factor of ten, with the steady-state one presenting an initial
        condition as an equilibrium.

        The rule's value at the returned state comes from the core's
        ``observable_values`` / ``expression_values``, evaluated there by the same
        ``update_observables`` + ``evaluate_functions`` pair the RHS uses. Skips a
        species whose rule source is not reported, exactly as the time-course pass
        does — the frozen value is then the only answer available, and quietly
        substituting something else would be worse than leaving it.
        """
        model = model or self._model
        amap = getattr(model, "_ar_report_map", None)
        if not amap:
            return
        obs_vals, expr_vals = result._observable_values, result._expression_values
        if obs_vals.size == 0 and expr_vals.size == 0:
            return
        sp_idx = {n: i for i, n in enumerate(result._species_names)}
        obs_idx = {n: i for i, n in enumerate(result._observable_names)}
        expr_idx = {n: i for i, n in enumerate(result._expression_names)}
        conc = np.array(result._concentrations, dtype=np.float64, copy=True)
        changed = False
        for name, entry in amap.items():
            kind, src = entry[0], entry[1]
            vdiv = self._ar_report_vdiv(entry, model)
            j = sp_idx.get(name)
            if j is None:
                continue
            val = None
            if kind == "observable" and src in obs_idx and obs_idx[src] < obs_vals.size:
                val = float(obs_vals[obs_idx[src]])
            elif kind == "expression" and src in expr_idx and expr_idx[src] < expr_vals.size:
                val = float(expr_vals[expr_idx[src]])
            if val is None:
                continue
            conc[j] = val / vdiv if vdiv != 1.0 else val
            changed = True
        if changed:
            result._concentrations = conc

    def _apply_ss_ar_sensitivity_map(
        self, result: SteadyStateResult, model: Model | None = None
    ) -> None:
        """Give an AR species' ``dY_ss/dp`` row the derivative of its rule (#247).

        The species-axis row is ``NaN`` by construction once
        :meth:`_ss_mask_excluding_ar_species` has taken the slot out of the solve.
        But unlike a masked-out accumulator — which genuinely has no steady value
        and so no steady-state gradient — a rule target *has* both: its value is a
        function of the integrated species, so the derivative is the same chain
        rule GH #221 fills the time-course tensor with, one level over. The
        observable / expression steady-state blocks already carry it (GH #12), and
        they are an exact linear projection of the species solve that just
        succeeded, so this is a copy rather than a second computation. One term
        is added to the copy: where the reported value is ``rule/V`` and ``V``'s
        own column is requested, the reported value over ``V`` is subtracted
        (issue #724).

        No-op when no sensitivity was requested (there is no row to fill), for
        .net and non-AR models, and for any rule whose source block this run did
        not produce — that row stays ``NaN``, which is the honest answer and is
        already exempt from the refusal in :meth:`_warn_about_ss_sensitivity`.
        On every AR model it records the rule targets on the result, which is how
        :meth:`SteadyStateResult.output_sensitivities` tells them from the species
        the caller's ``mask=`` left out (issue #1124, item 10).
        """
        model = model or self._model
        amap = getattr(model, "_ar_report_map", None)
        if amap:
            # Left out of the solve by _ss_mask_excluding_ar_species, not by the
            # caller's mask, so a refusal must not blame mask= for them.
            result._rule_target_species = [
                i for i in result.excluded_species if result._species_names[i] in amap
            ]
        if not amap or result._sensitivity is None or result._sensitivity.size == 0:
            return
        sens = np.array(result._sensitivity, dtype=np.float64, copy=True)
        names = list(result._species_names)
        sp_idx = {n: i for i, n in enumerate(names)}
        obs_idx = {n: i for i, n in enumerate(result._observable_names)}
        expr_idx = {n: i for i, n in enumerate(result._expression_names)}
        changed = False
        for name, entry in amap.items():
            kind, src = entry[0], entry[1]
            vdiv = self._ar_report_vdiv(entry, model)
            j = sp_idx.get(name)
            if j is None:
                continue
            if kind == "observable" and src in obs_idx:
                block, k = result._observable_sensitivity, obs_idx[src]
            elif kind == "expression" and src in expr_idx:
                block, k = result._expression_sensitivity, expr_idx[src]
                result._rule_target_expressions[name] = src
            else:
                continue
            if block is None or block.size == 0:
                continue
            row = np.asarray(block)[k]
            sens[j, :] = row / vdiv if vdiv != 1.0 else row
            if len(entry) > 3 and entry[3]:
                # Issue #724: the reported value is rule/V, and in the size's
                # own column that has the term −(rule/V)/V.
                for c, column in enumerate(result._sens_param_names):
                    if column == entry[3]:
                        sens[j, c] -= float(result._concentrations[j]) / vdiv
            changed = True
        if changed:
            result._sensitivity = sens

    def _apply_ss_varvol_report_maps(
        self, result: SteadyStateResult, model: Model | None = None
    ) -> None:
        """Report an amount in a compartment whose size changes over the live size.

        The steady-state analogue of the variable-volume passes of
        :meth:`_stamp`, and the same passes: the steady state is put in a
        one-sample :class:`Result`, :meth:`_apply_varvol_conc_map` (a rate-rule
        compartment) and :meth:`_apply_varvol_ar_conc_map` (an assignment-rule
        compartment) rescale it, and the value and its sensitivity row are
        copied back. Such an amount is stored over the size the model loaded
        with, and without them ``concentrations`` reported it so: ``H`` in
        ``C := 1 + P`` came back 2.0 where ``run()`` to the same state reports
        2/6 (issue #787), and its ``dY_ss/dp`` row was the stored value's, with
        no share of the size's own row. An assignment-rule species comes here
        after :meth:`_apply_ss_ar_report_map` has set it to its rule over the
        load-time size, as on a time course, and its row is then the quotient
        rule through its rule's.

        A row ``mask=`` left out of the solve is NaN (issue #74) and stays NaN;
        the passes are given 0 there, so that they do not refuse it again. A
        species the solve kept, in a compartment whose size has no row, has no
        row to be given, and is refused by name, with the species the size's
        row needed and why the solve has none for it. An assignment-rule
        target is left out of the solve too, by
        :meth:`_ss_mask_excluding_ar_species` and not by the caller, so the
        refusal blames ``mask=`` only for a species the caller's mask left out.

        The other passes of :meth:`_stamp` record what
        :meth:`Result.as_roadrunner` reads an amount with, which a steady state
        has no selector for, or follow an event, which :meth:`steady_state`
        refuses. No-op for .net and static models.
        """
        model = model or self._model
        rate_sized = getattr(model, "_varvol_conc_map", None) or {}
        rule_sized = getattr(model, "_varvol_ar_conc_map", None) or {}
        if not rate_sized and not rule_sized:
            return
        sens = result._sensitivity
        if sens is not None and sens.size == 0:
            sens = None
        if sens is not None:
            kept = np.isfinite(sens).all(axis=1)
            size_kept = np.isfinite(result._expression_sensitivity).all(axis=1)
            sp_idx = result._name_to_idx
            expr_idx = {n: i for i, n in enumerate(result._expression_names)}
            missing = result._expression_sens_missing
            rule_targets = getattr(model, "_ar_report_map", None) or {}
            masked = {result._species_names[i] for i in result.excluded_species} - set(
                rule_targets
            )

            needed_masked: set[str] = set()
            unsupported_sizes: dict[str, str] = {}

            def _no_row(name: str) -> str:
                # Why the solve returned no row for this species.
                if name in masked:
                    needed_masked.add(name)
                    return f"{name}, which mask= left out of the solve"
                if name in rule_targets:
                    return f"{name}, the target of an assignment rule, which the solve leaves out"
                return f"{name}, whose row the solve did not return"

            short: dict[str, str] = {}
            for s, c in rate_sized.items():
                if s in sp_idx and c in sp_idx and kept[sp_idx[s]] and not kept[sp_idx[c]]:
                    short[s] = f"its size is the species {_no_row(c)}"
            for s, (c, _v_static) in rule_sized.items():
                k = expr_idx.get(c, len(size_kept))
                if s in sp_idx and kept[sp_idx[s]] and k < len(size_kept) and not size_kept[k]:
                    read = missing[k] if k < len(missing) else None
                    unsupported = result._expression_sens_unsupported.get(c)
                    if unsupported is not None:
                        unsupported_sizes[c] = unsupported
                        short[s] = (
                            f"its size {c} has no steady-state derivative (the compiled "
                            f"code has none for its rule: {unsupported})"
                        )
                    elif read is not None:
                        short[s] = f"its size {c} reads {_no_row(read)}"
                    else:
                        short[s] = f"the derivative of its size {c} is not a number at this state"
            if short:
                causes = "; ".join(f"for {s}, {short[s]}" for s in sorted(short))
                if needed_masked:
                    remedy = (
                        f"Keep {sorted(needed_masked)} in the mask, or leave these species out "
                        "as well"
                    )
                elif unsupported_sizes:
                    remedy = "A steady state does not difference a function's partials"
                    if all(
                        r.startswith("uses unsupported construct")
                        for r in unsupported_sizes.values()
                    ):
                        remedy += (
                            f"; a rule for {', '.join(sorted(unsupported_sizes))} written "
                            "without that construct has a derivative"
                        )
                else:
                    remedy = (
                        "Take these rows from a time course with forward sensitivities run "
                        "to the steady state"
                    )
                raise SimulationError(
                    f"Steady-state dY_ss/dp of {sorted(short)}: each is an amount reported "
                    "as a concentration in a compartment whose size changes, so its row "
                    f"needs the size's own row, and the solve has none: {causes}. "
                    f"{remedy}."
                )

        def _block(arr: np.ndarray) -> np.ndarray | None:
            # A (rows, params) steady-state block as a one-sample time course.
            if sens is None or arr.ndim != 2 or arr.size == 0:
                return None
            return np.where(np.isfinite(arr), arr, 0.0)[None, :, :]

        one = Result(
            _time=np.zeros(1),
            _species=np.array(result._concentrations, dtype=np.float64)[None, :],
            _observables=np.asarray(result._observable_values, dtype=np.float64)[None, :],
            _expressions=np.asarray(result._expression_values, dtype=np.float64)[None, :],
            _species_names=list(result._species_names),
            _observable_names=list(result._observable_names),
            _expression_names=list(result._expression_names),
            _sensitivities=None if sens is None else _block(sens),
            _sensitivity_params=list(result._sens_param_names),
            _observable_sensitivities=_block(result._observable_sensitivity),
            _expression_sensitivities=_block(result._expression_sensitivity),
        )
        self._apply_varvol_conc_map(one, model)
        self._apply_varvol_ar_conc_map(one, model)
        result._concentrations = np.array(one._species[0], dtype=np.float64)
        if sens is not None:
            result._sensitivity = np.where(np.isfinite(sens), one._sensitivities[0], sens)

    def _note_ss_jacobian_retry(self, result) -> None:
        """Say so when the solver had to call off the closed-form Jacobian.

        The steady-state half of GH #176 (issue #127): the solver installed the
        model's analytical Jacobian, CVODE gave up on the march, and it retried
        on difference quotients. Worth a line — the usual cause is a rate law
        that is discontinuous in a state variable, which is a fact about the
        model — once per Simulator: every solve places its own bet (issue
        #1722), so a scan whose every point retries would say it per point.
        Each result's ``solver_jacobian_retried`` says it of that solve.
        """
        if not getattr(result, "solver_jacobian_retried", False):
            return
        if _first_to_say(self, "_ss_jacobian_retry_said"):
            logger.warning(
                "analytical Jacobian: the steady-state march failed with the "
                "closed-form Jacobian installed; retried with the finite-difference "
                "one. The rate law is likely discontinuous in a state variable (e.g. "
                "an if() whose condition crosses a threshold), which the exact "
                "Jacobian cannot represent. Pass jacobian='fd' to skip this attempt, "
                "or jacobian='analytical' to surface the failure. This Simulator "
                "logs only its first retry; each result's solver_jacobian_retried "
                "says whether its solve retried."
            )

    @staticmethod
    def _warn_about_pure_sinks(
        result: SteadyStateResult, n_entries: tuple[int, int] | None = None
    ) -> None:
        """Name the structural cause of a failed solve (issue #74).

        ``converged=False`` on its own reads as "needs more time", which is the
        one remedy that cannot work when a write-only accumulator has put a floor
        under the residual. Locating the species by hand on a 409-species network
        is an afternoon; the solver already knows, so it says so.
        """
        sinks = result.unconverged_pure_sinks
        if result.converged or not sinks:
            return
        shown = ", ".join(sinks[:4]) + (", ..." if len(sinks) > 4 else "")
        where = "" if n_entries is None else f" in {n_entries[0]} of {n_entries[1]} batch entries"
        logger.warning(
            "Steady state FAILED%s for a structural reason, not a numerical one: "
            "%d write-only accumulator species (produced by some reaction, "
            "consumed by none) carry a non-zero derivative at the returned state, "
            "so ||f(y)||_2/n cannot reach tol however long the solve integrates. "
            "Species: %s. Exclude them from the convergence test to solve on the "
            "subspace that does have a steady state: "
            "sim.steady_state(mask=~model.is_pure_sink()).",
            where,
            len(sinks),
            shown,
        )

    @classmethod
    def _warn_about_ss_sensitivity(cls, result: SteadyStateResult) -> None:
        """Surface the ways a dY_ss/dp can be less than it appears (issue #63).

        All of these used to be invisible — the result came back looking like
        every other sensitivity result.
        """
        # 1. ∂f/∂p had to be differenced. Reaching here means codegen IS attached
        #    (steady_state refuses otherwise) but the artifact carries no
        #    bngsim_codegen_sens_rhs. Since GH #67 that is a narrower set than
        #    "not all Elementary": a Functional model whose rate laws are smooth
        #    algebra does get one, and what is left declining is Michaelis-Menten
        #    and the rate laws carrying a condition or a non-smooth builtin.
        #    Still the best available answer, but it rests on a ~sqrt(eps)
        #    difference quotient.
        if result.sens_dfdp_source == "finite-difference":
            logger.warning(
                "Steady-state dY_ss/dp: no analytical ∂f/∂p is available for this "
                "model (the codegen sensitivity RHS declined its rate laws — "
                "Michaelis-Menten, or a Functional law with a condition or a "
                "non-smooth builtin), so ∂f/∂p was "
                "computed by finite differences at a ~sqrt(eps) step, relative "
                "to each parameter. The "
                "Jacobian factor used the %s path.",
                result.sens_jacobian_source,
            )

        # 2. (A badly conditioned Jacobian was warned about here, by the ratio
        #    min|U|/max|U|. A warning beside a number that is not the derivative
        #    is no refusal, and the ratio marked right answers and passed wrong
        #    ones: see _raise_if_not_an_isolated_root, which replaces it, issue
        #    #995.)

        # 3. The reduced solve failed outright: a zero pivot put NaN/inf in the
        #    result. SUNDIALS' dense LU has no least-squares fallback, so this is
        #    not an ill-conditioned answer to round off — it is no answer at all,
        #    and dY_ss/dp genuinely does not exist at this root. Refuse rather than
        #    return a NaN matrix a fitter will quietly turn into a non-update.
        #
        #    It needs no threshold. A pivot that is small without being zero is
        #    _raise_if_not_an_isolated_root's question (issue #995). Checked last
        #    so the diagnostics above are still emitted on the way out.
        sens = result.sensitivity
        if sens is not None and not np.all(np.isfinite(sens)):
            arr = np.asarray(sens)
            finite_rows = np.all(np.isfinite(arr), axis=1)
            # Issue #74 — a masked-out species' row is NaN *by construction*: it
            # has no steady value, so it has no steady-state gradient, and 0.0
            # would be a confident wrong answer. That is the caller's own
            # decision, not a failed solve, so it is exempt from the refusal
            # below (the species-level NaN is left in place, and the warning
            # above it says so). Every other row still has to be finite.
            for i in result.excluded_species:
                finite_rows[i] = True
            masked = result._caller_masked_species()
            if masked:
                logger.warning(
                    "Steady-state dY_ss/dp: %d species were excluded from the "
                    "convergence test by mask=, so they have no steady value and "
                    "their rows are NaN (first: %s). output_sensitivities refuses "
                    "an output that reads one of them, by name; the sensitivity "
                    "tensor and the observable and expression blocks keep their "
                    "NaN rows.",
                    len(masked),
                    ", ".join(masked[:3]),
                )
            if np.all(finite_rows):
                return
            bad = [n for n, ok in zip(result.species_names, finite_rows, strict=True) if not ok]
            raise SimulationError(
                "Steady-state dY_ss/dp does not exist for this model: the Jacobian "
                "at the steady state is singular on the reduced (conservation-law) "
                "subspace, so -J⁻¹·(∂f/∂p) has no solution and the linear solve "
                f"returned non-finite values for {len(bad)} of {arr.shape[0]} "
                f"species (first: {', '.join(bad[:3])}"
                f"{', ...' if len(bad) > 3 else ''}). The steady state is a "
                "continuum rather than an isolated point — there is a direction you "
                "can move along without leaving equilibrium — so no unique gradient "
                "exists to report. A common cause is two species that are only "
                "produced and never consumed, fed from a common irreversible step: "
                "that makes the equilibrium set a line. Check "
                "Model.pure_sink_species() — if it names them, they have no steady "
                "value at all, and steady_state(mask=~model.is_pure_sink()) solves "
                "for the gradient of the species that do. "
                f"ss.sens_jacobian_rcond is {result.sens_jacobian_rcond:.2e}."
            )

    def steady_state_batch(
        self,
        params=None,
        *,
        states=None,
        tol: float = 1e-9,
        max_time: float = 1e6,
        method: str = "integration",
        rtol=None,
        atol: AtolLike | None = None,
        max_steps=None,
        n_workers=None,
        mask=None,
        newton_burst: bool = True,
        criterion: str = "scaled",
        certify: bool | Literal["start"] = True,
    ):
        """Compute steady states for multiple parameter sets, starting states,
        or both.

        A model with an event, or one that reads the time, is refused, as
        :meth:`steady_state` refuses it (issue #710).

        Parameters
        ----------
        params : sequence of dict[str, float], optional
            Parameter sets. Omitted with ``states``: every entry runs at this
            model's parameters. Without ``states``, each entry starts from the
            model's initial conditions (:meth:`Model.reset`), as
            :meth:`run_batch`'s points do, not from its current state, and the
            batch warns where the two differ (issue #1521): pass
            ``states=[model.get_state()] * len(params)``, or call
            :meth:`Model.save_concentrations` first, to start from it. Either
            start drops a dose an entry writes to an initial-condition
            parameter, which only the reset applies; for a dose scan after a
            run, call :meth:`Model.reset` first.
        states : array-like, optional
            Starting states, shape ``(n_entries, n_species)`` ordered like
            :attr:`Model.species_names` (issue #524). Entry ``i`` resets its
            clone and then starts from ``states[i]``; with ``params``, the two
            have the same length and pair up row by row. A conservation law's
            total is the one the starting state holds.
        newton_burst : bool
            With ``method="newton"``, ``False`` solves from each starting state
            directly, with no integration burst first, and reports the root's
            stability (``root_stability``, ``eigenvalues``) instead of rejecting
            an unstable one: what :meth:`steady_states` enumerates roots with.
            A ``$``-fixed species is then left out of the unknowns, whose
            Newton system it would make singular. Such a solve is accepted
            under ``tol`` where KINSOL ends. Under ``criterion="scaled"``,
            where that is more than one tolerance short of the root (a
            ``newton_distance`` above 1, up to 512 unknowns), it is solved
            once more from there, and the second answer is kept if it is
            within tolerance of its root or nearer than the first (issue
            #1730). Default ``True``, the two-tier solver of
            :meth:`steady_state`.
        certify : bool or "start"
            With ``newton_burst=False``, ``False`` skips the stability
            certificate, a dense eigendecomposition of the reduced Jacobian,
            and a converged result then has ``root_stability == ""`` and no
            ``eigenvalues``. ``"start"`` takes no Newton step: each starting
            state is the result, converged where it passes ``tol``, and
            certified there. :meth:`steady_states` solves its starts with
            ``False`` and certifies each distinct root once with ``"start"``
            (issue #1191). Default ``True``. Ignored otherwise.
        method : str
            ``"integration"`` (default), ``"newton"``, or ``"kinsol"``
            (alias for ``"newton"``). See :meth:`steady_state`.
        criterion : str
            ``"scaled"`` (default) or ``"residual"``, as in
            :meth:`steady_state` (issue #1001).
        rtol, atol, max_steps : optional
            Solver options for each march, as in :meth:`steady_state`. Under
            ``criterion="scaled"`` a scalar ``atol`` (the call's, the one
            :meth:`set_tolerances` gave, or the default) is a ceiling per
            species read from each entry's own starting state, as
            :meth:`steady_state` reads it from its own. A per-species vector,
            ``"auto"``, a tracking tolerance or an :class:`ExactAtol` is
            resolved once and applied identically to every entry, as is a
            scalar under ``criterion="residual"``.
        n_workers : int, optional
            Number of parallel threads.
        mask : array-like of bool, or sequence of str, optional
            Which species the convergence test covers, applied identically to
            every entry (issue #74). See :meth:`steady_state`. The species set is
            structural, so it does not move with the parameter set — which is
            what makes one mask correct for a whole dose scan.

        Returns
        -------
        list[SteadyStateResult]

        Notes
        -----
        Every entry runs this Simulator's :attr:`codegen_backend`, the same as
        :meth:`steady_state` (issue #63). Each entry resolves the artifact for
        itself — one ``dlopen`` of the shared path, or one JIT compile of the
        shared source, per solve — so a dose-response sweep pays that per entry
        rather than once for the batch. ``r.rhs_backend`` reports what ran.
        """
        if self._method != "ode":
            raise UsageError(
                "steady_state_batch() is only supported for "
                f"method='ode', not method='{self._method}'.",
                code="usage.method_unsupported",
                remedies=[use_method("ode")],
            )
        if states is not None:
            states = np.asarray(states, dtype=np.float64)
            n_sp = self._model.n_species
            if states.ndim != 2 or states.shape[1] != n_sp or states.shape[0] == 0:
                raise UsageError(
                    f"states must have shape (n_entries, {n_sp}), one row per entry "
                    f"ordered like species_names; got {states.shape}"
                )
            if params is None:
                params = [{}] * states.shape[0]
            elif len(params) != states.shape[0]:
                raise UsageError(
                    f"params and states pair up row by row: {len(params)} parameter "
                    f"sets for {states.shape[0]} states"
                )
        if not params:
            raise UsageError("params must be non-empty")
        # A row's key that is an SBML display name of one parameter is that
        # parameter (issue #1970), by its name from here on.
        params = [_row_by_name(self._model, pset) for pset in params]
        if not (certify is True or certify is False or certify == "start"):
            raise UsageError(f'certify must be True, False or "start", not {certify!r}')
        # Issue #710 — a row sets parameter values, not what the rates read.
        self._raise_if_no_steady_state_to_solve_for("steady_state_batch()")

        # A kept rule target keeps what its rule reads (issue #2034), read here,
        # before a burst-free solve drops the $-fixed species, rule targets
        # among them.
        mask_selector = _mask_with_rule_reads(self._model, _resolve_ss_mask(mask, self._model))
        # Issue #524 — a burst-free solve leaves the $-fixed species out of the
        # residual it is judged by, as it has since the Newton system kept them
        # as unknowns with a zero row, which a burst-free solve, with no
        # integration to fall back on, could not factor. The Newton system no
        # longer has them as unknowns in any solve (issue #2198).
        if not newton_burst and method in ("newton", "kinsol"):
            fixed = np.asarray(self._model._core.species_is_fixed, dtype=bool)
            if fixed.any() and not fixed.all():
                base = mask_selector if mask_selector is not None else [1] * fixed.size
                mask_selector = [0 if f else v for v, f in zip(base, fixed, strict=True)]

        from bngsim._bngsim_core import SteadyStateOptions

        eff_rtol = rtol if rtol is not None else self._rtol
        # Resolved once, applied to every entry (see run_batch), except a
        # scalar under criterion="scaled" (the call's, set_tolerances' or the
        # default), which is read as a ceiling from each entry's own start, as
        # steady_state() reads it from its own. Taken from this model, an entry
        # whose parameters put it at 1e-9 of this one marched at this one's
        # tolerance and ran through zero (x = -3.7).
        if is_scalar_atol(atol):
            self._checked_scalar_atol(atol, "steady_state_batch(atol=...)")  # type: ignore[arg-type]
        own_auto = criterion == "scaled" and self._scalar_atol_of(atol) is not None

        # Issue #1660 — an "auto" asked for (and a tracking ceiling it gives) is
        # read from the entries' starts, as run_batch reads it from its rows',
        # not from this model's live state: from the cubic at s = 1, the entry
        # at s = 1e-9 ended unconverged at -3.7 of its root by Newton.
        def entry_starts() -> list[np.ndarray]:
            if states is not None:
                return [np.asarray(state, dtype=float) for state in states]
            return self._batch_row_starts(params)

        with self._auto_from(entry_starts):
            eff_atol_spec = self._resolve_atol(
                None if own_auto else atol,
                eff_rtol,
                where="steady_state_batch(atol=...)",
            )
        eff_max_steps = max_steps if max_steps is not None else self._max_steps

        # Each entry starts from the initial conditions (a clone's reset()), as
        # run_batch's rows do. A set_concentration before the call was dropped
        # with no word, and the batch answered for another total, or another
        # branch of a bistable model (issue #1521). States given start where
        # they say.
        if states is None:
            _warn_if_rows_start_off_the_current_state(
                self._model,
                "steady_state_batch starts every entry",
                "To start each entry from the current state, pass "
                "states=[model.get_state()] * len(params), or call "
                "Model.save_concentrations() first, which makes it the state reset "
                "returns to.",
            )

        # The laws are found here, once, and each entry's clone starts from
        # them; an entry that writes a compartment size finds its own. Nothing
        # is evaluated on this model, which a batch leaves as it found it.
        self._model._core.conservation_law_members()

        # The same for every entry: each clone has the model's structure.
        entry_mask = self._ss_mask_excluding_ar_species(mask_selector)
        # Loaded once here, not by each worker thread (issue #2225).
        library = self._steady_state_library() if self._codegen_so_path else None

        def _run_one(i):
            clone = self._model.clone()
            clone.set_params(params[i])
            clone.reset()
            if states is not None:
                clone.set_state(states[i])
            # Of the entry's own model: a size it writes is in its laws.
            self._raise_if_a_conservation_law_is_not_conserved(
                f"steady_state_batch() entry {i}", clone
            )
            with self._row_runner(clone) as (runner, clone):
                return _solve_entry(i, runner, clone)

        def _solve_entry(i, runner, clone):
            opts = SteadyStateOptions()
            opts.tol = tol
            opts.criterion = criterion
            opts.max_time = max_time
            opts.method = method
            opts.newton_burst = newton_burst
            opts.certify_root = certify is not False
            opts.certify_start = certify == "start"
            opts.rtol = eff_rtol
            own, start = None, None
            if own_auto:
                start = np.array(clone.get_state(), dtype=float)
                own = self._steady_state_atol(atol, criterion, start, eff_rtol)
                self._resolve_atol(own, eff_rtol, where="steady_state_batch(atol=...)").apply_to(
                    opts
                )
            else:
                eff_atol_spec.apply_to(opts)
            opts.max_steps = eff_max_steps
            # Each entry places its own bet, as steady_state() does: an entry's
            # answer does not depend on the entries before it, nor, on worker
            # threads, on which of them finished first (issue #1722).
            opts.jacobian = self._jacobian
            # Issue #128 — same dense/sparse routing as steady_state().
            opts.force_dense_linear_solver = self._force_dense_linear_solver
            opts.force_sparse_linear_solver = self._force_sparse_linear_solver
            opts.klu_ordering = self._klu_ordering
            if self._codegen_so_path:
                opts.codegen_so_path = self._codegen_so_path
                opts.codegen_library = library
            if self._codegen_c_source:
                opts.codegen_c_source = self._codegen_c_source
            # Issue #904 — as steady_state(), of the entry's own model.
            opts.state_switch_conditions = list(clone._state_switch_roots_at_run_values())
            if entry_mask is not None:
                opts.steady_state_mask = entry_mask
            try:
                core_result, retried, steps, rhs_evals = runner._find_steady_state(
                    clone, opts, own, start, "steady_state_batch(atol=...)"
                )
            except RuntimeError as e:
                raise SimulationError(f"Batch {i} failed: {e}") from e
            result = SteadyStateResult(core_result)
            result._count_second_solve(retried, steps, rhs_evals)
            result._expressions_reading_clock = frozenset(clone._core.functions_reading_clock)
            # GH #247 — the same two passes steady_state() runs, against the
            # CLONE: a scan that moves a compartment volume moves the divisor with
            # it, so resolving vdiv off self._model would report every entry
            # through the unscanned volume.
            self._apply_ss_ar_report_map(result, clone)
            self._apply_ss_ar_sensitivity_map(result, clone)
            self._apply_ss_varvol_report_maps(result, clone)
            self._note_ss_jacobian_retry(result)
            return result

        if n_workers is not None and n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(_run_one, i) for i in range(len(params))]
                results = []
                for i, future in enumerate(futures):
                    try:
                        results.append(future.result())
                    except Exception as e:
                        raise SimulationError(f"Batch {i} failed: {e}") from e
        else:
            results = [_run_one(i) for i in range(len(params))]

        # Once for the batch: an entry each was the same advice 200 times over
        # for steady_states() on a model with an accumulator.
        stuck = [r for r in results if not r.converged and r.unconverged_pure_sinks]
        if stuck:
            self._warn_about_pure_sinks(stuck[0], n_entries=(len(stuck), len(results)))
        return results

    def steady_states(
        self,
        *,
        n_starts: int = 200,
        seed: int = 0,
        upper=None,
        decades: float = 4.0,
        dedupe_rtol: float = 1e-6,
        tol: float = 1e-9,
        n_workers=None,
        mask=None,
    ) -> SteadyStates:
        """Enumerate the steady states of this parameter set by multistart
        Newton (issue #524).

        ``n_starts`` starting states are sampled on the model's conservation
        manifold, KINSOL is run from each with no integration burst
        (``steady_state_batch(states=..., method="newton",
        newton_burst=False)``), and the roots it reaches are clustered. Each
        distinct root comes with the stability certificate's verdict, so the
        saddles a run of the dynamics never rests on are reported too.

        The root one ordinary :meth:`steady_state` solve reaches (with the same
        ``mask``) is solved as one more start, with each held species set as the
        draws hold it, so the call returns that root too wherever Newton holds it
        at ``tol`` (issue #1189). It is no draw: it adds nothing to
        ``multiplicity`` or ``basins``, and a root only it found has
        multiplicity 0. The seed is then put on the conservation laws at the
        model's totals, as every draw is. Two cases return less. Where Newton
        cannot hold the root at ``tol``, as at the large rates below, it is
        missed. And where the solve had moved a held species, it solved another
        problem: a masked sink at the end of a chain, as the pure-sink mask below
        makes it, moves its law's total, and a held species the rates read moves
        the rates. Newton from the seed then reaches a root of the problem the
        draws solve, or none, and it need not be the solve's.

        This is a search, not a proof: a root with a small basin, or a saddle
        KINSOL never lands on, can be missed, and nothing here claims the list
        is complete. Completeness for polynomial mass-action systems is what
        homotopy continuation offers (#502). Nor is a continuum of steady
        states a list of roots: where one root's spectrum holds a zero
        eigenvalue (SIR's line of disease-free states), each start lands
        somewhere on it and comes back as a root of its own. A write-only
        accumulator makes Newton's system singular at every start; exclude it
        with ``mask=~model.is_pure_sink()``.

        Sampling: each species a start moves is drawn log-uniformly from
        ``decades`` decades below a bound up to it. For a species in no
        conservation law the bound is ``upper``, which defaults to ten times the
        largest concentration of the model's state, law total, and such species
        of the steady state an ordinary :meth:`steady_state` solve reaches (one
        solve, for the scale), or 10 when all are 0. The
        species in a law are drawn the same way below the largest total and then
        moved onto the laws together, at the totals the model's state holds: to
        the point that satisfies them nearest the draw in relative entropy,
        which keeps every species positive however many a law holds. Members
        of a law therefore start within about ``decades`` decades of each
        other, and a root with one further below its law's total is reached
        only if Newton walks there. A ``$``-fixed species, and one ``mask``
        leaves out, keeps its value in every start and is no unknown of the
        solve, though a law's dependent species is rebuilt from the law.

        ``tol`` is absolute, as in :meth:`steady_state`. A model at so small a
        scale that most starts are already under it is refused. Each solve
        rebuilds, from each conservation law, the member that carries the most
        of the law's total where the solve is, so a large total's round-off
        lands in a species at its own scale rather than in a small one (issue
        #1190). Where a root's rates are themselves large, their own rounding
        can still exceed ``tol``, and the root is then reported as a failed
        start: ``A <-> B`` at rates 1 and 2 and a total of ``1e8`` ends at a
        residual of ``5e-9`` when Newton starts at the root itself. Below
        concentrations of about ``1e-9``, KINSOL's step limits are absolute
        too, and most starts fail even with a ``tol`` scaled to match.

        Parameters
        ----------
        n_starts : int
            How many starting states to solve from.
        seed : int
            Seed for the sampling, so a call is reproducible.
        upper : float or array-like, optional
            The sampling bound for a species in no conservation law: a scalar
            or one value per species. Unused when every species a start moves
            is in a law.
        decades : float
            How many decades below its bound a species is drawn from. Wider
            reaches roots near zero and spends more starts where Newton
            diverges: on the Gardner toggle, 6 decades lost 95 of 200 starts
            and 2 found one of its three roots; 4 found all three and lost 52.
        dedupe_rtol : float
            Two roots are the same when every species agrees to within
            ``dedupe_rtol`` of the larger magnitude, or to within a floor for
            a species at or near 0, where a root at 0 is reached at 0 or a
            hair beside it (-5.9e-24 on #1001's cubic at a nanomolar scale):
            ``1e-9`` of the largest value the species takes at any converged
            start, or double precision's resolution beside the largest
            magnitude the solves saw, whichever is larger. A species in a
            conservation law agrees, too, within ``1e-9`` of its smallest
            law's scale, ``Σ|L·y|``: the solve places it no closer than that.
            The residual ``tol`` is no distance in concentration and plays no
            part: at ``1e-9`` it merged the 0.2 nM and 0.5 nM roots of a
            nanomolar switch (issue #1518).
        tol, n_workers, mask :
            As in :meth:`steady_state_batch`.

        Returns
        -------
        SteadyStates
        """
        if n_starts < 1:
            raise UsageError("n_starts must be at least 1")
        y0, L, held, in_law = _manifold_partition(self._model, mask)
        alone = ~held & ~in_law
        # One ordinary solve, for two things. Its root is an extra start (issue
        # #1189): on Motivating_example and fceri_ji_red every sampled start
        # failed and the call returned no root at all, where steady_state()
        # converges and Newton converges from its root at once. And, below, it
        # gives the sampling bound its scale.
        try:
            ordinary = self.steady_state(tol=tol, mask=mask)
        except Exception:  # noqa: BLE001 - a seed and a scale only; the draws stand
            ordinary = None
        if upper is None and alone.any():
            # The scale of the model's own steady state: a model in no
            # conservation law that starts at zero has no other (the Gardner
            # toggle's roots sit at 53 and 144; a bound of 10 from its initial
            # state found two of three roots). Read off the species `upper`
            # bounds, and not off an accumulator: nothing settles it, so it ends
            # wherever max_time leaves it, and a scale from there puts every
            # start decades above the roots.
            reached = np.zeros(0)
            if ordinary is not None:
                reached = np.asarray(ordinary.concentrations)
                reached = reached[alone & ~self._model.is_pure_sink()]
            upper = _default_sampling_bound(y0, L, reached)
        starts = _sample_on_conservation_manifold(
            self._model, n_starts, np.random.default_rng(seed), upper, mask, decades
        )
        # The residual is absolute, as in steady_state(). At a small enough
        # scale every state is under it: the Gardner toggle at 1e-11 of its
        # concentrations "converged" from all 200 starts, in 0 or 1 steps, to
        # 200 states that are not roots, and clustered them as one.
        probe = self._model.clone()
        try:
            before = np.array(
                [
                    np.linalg.norm(np.asarray(probe.rhs(y))[~held]) / max(int((~held).sum()), 1)
                    for y in starts
                ]
            )
        except RuntimeError as e:  # a rate law refusing (issue #589), as the batch reports it
            raise SimulationError(f"steady_states(): {e}") from e
        if np.mean(before < tol) > 0.5:
            raise SimulationError(
                f"steady_states(): tol={tol:g} is above the residual ||f||/n at "
                f"{int(np.sum(before < tol))} of {n_starts} starting states before any "
                f"Newton step (median {np.median(before):.1e}), so at this model's scale "
                "any state passes for a steady state. Pass a tol well below the size "
                "of the model's rates."
            )
        # A held species is out of Newton's unknowns, not only out of the draw.
        # A $-fixed one has a zero row there, and the unmasked solve keeps it
        # as an unknown: every start on catalysis, localfunc, gene_expr_3stage
        # and Motivating_example failed on the singular matrix.
        solve_mask = ~held if held.any() else None
        # The certificate is a dense eigendecomposition of the reduced Jacobian,
        # and every start that converged paid it for the root it reached: on
        # egfr_net 91 of 200 starts converged to one root, and the call took
        # 7.2 s where certifying each distinct root once takes 2.7 s (issue
        # #1191). Each root's representative is certified as it stands, with
        # no Newton step: solved again from there, 6 of fceri_ji's 15 roots did
        # not converge a second time and came back with no verdict.
        results = self.steady_state_batch(
            states=starts,
            method="newton",
            newton_burst=False,
            certify=False,
            tol=tol,
            n_workers=n_workers,
            mask=solve_mask,
        )
        # The ordinary solve's root, solved as the draws are, joins them last:
        # a root is grouped by the first result that reached it, so it moves no
        # draw from the root it reached. It is no draw, so it adds nothing to
        # `multiplicity` or `basins`, and a root only it found has multiplicity 0.
        seeded = False
        seed_state = None
        if ordinary is not None and ordinary.converged:
            # Its held species as every draw holds them: a masked accumulator
            # ends wherever the ordinary solve's max_time left it, and the root
            # came back as a fourth one beside the same toggle root, apart only
            # in a species the solve does not move.
            seed_state = np.asarray(ordinary.concentrations, dtype=float).copy()
            seed_state[held] = starts[0][held]
            # And onto the laws at the totals every draw holds, as a draw is put
            # there. A sink masked as the docstring advises is a law member
            # wherever a chain ends in it (m1_ground's D, SIR's R), and the solve
            # had moved it: set back, it moved its law's total, and Newton, which
            # recomputes the totals from its start, reported a "root" of
            # m1_ground at a total of 0, not 100. Where nothing held moved, this
            # moves the seed by the integration's drift, a few 1e-9.
            A, totals, law_scale = _moving_laws(L, in_law, y0)
            if A.shape[0]:
                cols = np.flatnonzero(in_law)
                w = np.maximum(seed_state[cols], np.finfo(float).tiny)
                # A law whose members the solve drained to 0 (A -> D, D held)
                # has none to lift: the dual Newton overflows and underflows on
                # its way to None, which drops the seed. That is the answer, so
                # nothing is raised or warned, and nothing non-finite is kept.
                with np.errstate(all="ignore"):
                    y = _project_onto_laws(w, A, totals, law_scale)
                if y is None or not np.all(np.isfinite(y)):
                    seed_state = None
                else:
                    seed_state[cols] = y
        if seed_state is not None:
            try:
                (from_ordinary,) = self.steady_state_batch(
                    states=[seed_state],
                    method="newton",
                    newton_burst=False,
                    certify=False,
                    tol=tol,
                    mask=solve_mask,
                )
            except SimulationError:
                from_ordinary = None
            if from_ordinary is not None and from_ordinary.converged:
                results = [*results, from_ordinary]
                seeded = True
        # The absolute floor is a distance in concentration, derived from the
        # roots' own scale, not the residual `tol`: in molar units at nanomolar
        # scale, `tol` = 1e-9 as a floor grouped roots 0.3 nM apart as one, and
        # the seed decided whether the attractor or the saddle survived (#1518).
        # The starts give the scale the solves ran at: where every species is
        # at 0 at every root, the results hold nothing but round-off.
        roots = SteadyStates.cluster(
            results,
            list(self._model.species_names),
            dedupe_rtol=dedupe_rtol,
            laws=L,
            scale=float(np.abs(starts).max(initial=0.0)),
        )
        if seeded:
            k = int(roots.basins[-1])
            roots.multiplicity[k] -= 1
            roots.basins = roots.basins[:-1]
            roots.n_failed = int(np.sum(roots.basins < 0))
        if len(roots):
            certified = self.steady_state_batch(
                states=roots.states,
                method="newton",
                newton_burst=False,
                certify="start",
                tol=tol,
                n_workers=n_workers,
                mask=solve_mask,
            )
            for k, r in enumerate(certified):
                if r.converged:
                    roots.stability[k] = r.root_stability or "undetermined"
                    roots.eigenvalues[k] = np.asarray(r.eigenvalues)
        return roots

    # ─── Stop conditions ────────────────────────────────────────────

    def add_stop_condition(
        self,
        condition: str | Callable,
        *,
        label: str = "",
    ) -> None:
        """Add a stop condition, which ends a simulation where it holds.

        Parameters
        ----------
        condition : str or callable
            - **str**: A Python expression evaluated at each sample. It
              reads the observables by name, a species by its name with
              ``(`` and ``)`` written as ``_`` (``A()`` reads as ``A__``),
              and the time as ``t`` or ``time``; nothing else is bound,
              Python builtins included. It is met at the first sample where
              it is true, or, for a number, > 0. Arithmetic numpy warns of
              (0/0, x/0, an overflow) is read at the value numpy gives, so a
              NaN is not met, and one RuntimeWarning names it (issue #1556).
              Example: ``"A_tot < 10"``
            - **callable**: A function ``f(result) -> bool`` called
              after the simulation, with its whole result. If it returns a
              true value (in Python's sense), the stop condition is triggered.
        label : str
            Human-readable label for the condition.

        Raises
        ------
        ValueError
            Here, for an expression that reads a name it cannot (a misspelled
            observable, a parameter, a model function, a builtin such as
            ``abs``), that uses ``^`` (bitwise XOR in Python; write ``**``
            for a power), or that is a tuple. From the run, for an expression
            that raises at a sample or gives something other than a truth
            value or a real number. Each used to be accepted: a name it could
            not read made it a condition never met, and a tuple one met at the
            first sample (issue #1509). An exception a callable raises
            propagates.

        Notes
        -----
        An ODE, SSA or PSA run asks an expression condition at each sample
        it records, and ends at the first one it holds at: the result ends
        there, and the model is left at that sample's state, with
        :attr:`current_time` its time. An ODE run also ends where a condition
        of the form ``lhs < rhs`` (or ``<=``, ``>``, ``>=``), or a number,
        starts to hold between two samples, over arithmetic of what it
        reads: the crossing is found as an event's trigger is, and the
        result's last row is at its time (issue #2018). A long span met early
        costs the short run, and a model that fails after the condition holds
        stops before it fails.

        A callable, a condition that reads a species whose reported value is
        set after the run (an assignment rule's target, a species in a
        compartment whose size changes), and the conditions of a network-free
        run, are asked of the whole result instead: that run goes to its end,
        the model is left there, and the result is cut at the first sample a
        condition holds at.

        An ODE run also asks an expression condition at the time of each
        event, dose and switch between two samples, once everything there has
        happened: a dose at 2.5 that makes it hold ends the run at 2.5 (issue
        #2489). With ``switches="live"`` it does not: such a run ends at the
        next sample, and only if the condition holds there. A ``.net`` model
        whose rate law switches on its state is asked of the whole result
        there.

        A result that meets a condition is cut at the first sample any
        condition holds at; where several hold there, the one added first
        names it, so a condition added later that holds earlier ends the
        run. :attr:`Result.stop_condition` names the condition (its label,
        else its expression). :meth:`run` raises :class:`StopConditionMet`
        with that result. :meth:`run_batch`, :meth:`run_replicates` and
        :meth:`parameter_scan` (and so :meth:`bifurcate`) end every row the
        same way and return the cut rows in their list, beside the rest,
        raising nothing; they refuse ``squeeze=True`` while a condition is
        registered (issue #1369). A callable is met at the last sample, so
        the row it cuts keeps every sample, and is called only where no
        condition added before it is met. A cut result carries the reported
        blocks only, as the one :meth:`run` raises with always has:
        :attr:`Result.state` refuses on it.

        Examples
        --------
        >>> sim.add_stop_condition("A_tot < 10", label="low_A")
        >>> sim.add_stop_condition(
        ...     lambda r: r.species[-1, 0] < 5,
        ...     label="very_low_A",
        ... )
        """
        sc: _StopCondition
        if isinstance(condition, str):
            sc = _ExpressionStopCondition(condition, label=label, names=self._stop_names())
        elif callable(condition):
            sc = _CallableStopCondition(condition, label=label)
        else:
            raise ArgumentTypeError(
                "condition must be a string expression or callable, "
                f"got {type(condition).__name__}"
            )
        self._stop_conditions.append(sc)
        logger.debug(
            "Added stop condition: %s",
            label or repr(condition),
        )

    def _stop_names(self) -> _StopNames:
        """The names a stop condition on this Simulator's runs can read, and the
        model's others, which a refusal names. A network-free run reports the
        observables its XML declares and no species, whatever the Model beside the
        XML holds (issue #1509)."""
        model = self._model
        names = _StopNames(
            observables=list(model.observable_names),
            species=list(model.species_names),
            functions=list(model.function_names),
            params=list(model.param_names),
            reads_species=True,
        )
        if self._method in ("nfsim", "rulemonkey"):
            if self._xml_stop_names is not None:
                observables, functions, params = self._xml_stop_names
                names = names._replace(observables=observables, functions=functions, params=params)
            names = names._replace(reads_species=False)
        return names

    def clear_stop_conditions(self) -> None:
        """Remove all stop conditions."""
        self._stop_conditions.clear()
        logger.debug("Cleared all stop conditions")

    def _maybe_warn_dense_fallback(self) -> None:
        """Warn once if a large ODE model runs dense-only for lack of KLU.

        GH #209. When this install was built without SuiteSparse/KLU, the ODE
        backend can only use the dense linear solver, which factorizes the full
        N×N Jacobian at O(N³). For a large/sparse model that is the difference
        between minutes and hours — and it is silent, because the build
        "succeeded" dense-only. We surface it as a one-time
        :class:`bngsim.DenseSolverFallbackWarning` at ``run()`` when, and only
        when, the dense solver is forced by the *missing build*, not by a
        deliberate user choice:

        * ``HAS_KLU`` is False (no sparse solver compiled in), and
        * the user did not request ``force_dense_linear_solver`` or
          ``jacobian="jax"`` (both legitimately dense), and
        * the model is large enough for sparsity to matter
          (``n_species >= _DENSE_FALLBACK_WARN_NSPECIES``).

        A KLU-enabled install never reaches the warning. The warning fires at
        most once per process (see ``_dense_fallback_warned``); the notice is on
        every run it concerns (issue #1703).
        """
        global _dense_fallback_warned
        if _HAS_KLU:
            return
        if self._force_dense_linear_solver or self._jacobian == "jax":
            return
        try:
            n_species = int(self._model.n_species)
        except Exception:  # pragma: no cover - defensive; never block a run
            return
        if n_species < _DENSE_FALLBACK_WARN_NSPECIES:
            return

        first = not _dense_fallback_warned
        _dense_fallback_warned = True
        _notices.warn(
            f"This bngsim install was built WITHOUT SuiteSparse/KLU, so this "
            f"{n_species:,}-species ODE model will run on the DENSE linear "
            f"solver — it factorizes the full N×N Jacobian at O(N³), which for "
            f"a large/sparse network can be orders of magnitude slower (minutes "
            f"→ hours) and far more memory-hungry than the sparse KLU solver. "
            f"Rebuild bngsim with KLU to fix this: install SuiteSparse "
            f"(brew install suite-sparse / apt-get install libsuitesparse-dev / "
            f"conda install -c conda-forge suitesparse) and reinstall from "
            f"source; if it lives on a non-standard prefix pass "
            f"-DCMAKE_PREFIX_PATH or -DKLU_ROOT. Verify with "
            f"bngsim.capabilities()['features']['klu']. (Silence: "
            f"warnings.simplefilter('ignore', bngsim.DenseSolverFallbackWarning).)",
            DenseSolverFallbackWarning,
            code="linear_solver.dense_without_klu",
            stacklevel=3,
            emit=first,
        )

    @staticmethod
    def _warn_ssa_boundary(result: Result) -> None:
        """Emit one ``SsaBoundaryWarning`` per literal-rate-law boundary event.

        GH #110. The exact SSA does not floor species at zero and fires a
        negative-rate reaction in reverse so its mean tracks the ODE; both are
        surfaced here instead of being silent. No-op on non-SSA backends (the
        diagnostic counts are zero there). The structured counts remain on
        ``result.ssa_diagnostics`` regardless of warning filters.
        """
        diag = result.ssa_diagnostics
        if diag["n_negative_crossings"] > 0:
            sp = diag["first_negative_species"]
            sp_txt = f" (first: {sp})" if sp else ""
            _notices.warn(
                f"SSA: a species count went negative {diag['n_negative_crossings']} "
                f"time(s){sp_txt}. The SSA evaluates rate laws literally and does "
                "not floor counts at zero (matching the ODE/CVODE path); enforce "
                "non-negativity in the rate law itself, e.g. piecewise(X<=0, 0, k). "
                "See result.ssa_diagnostics.",
                SsaBoundaryWarning,
                code="ssa.negative_count",
                stacklevel=3,
            )
        n_rounded = int(diag.get("n_rounded_populations", 0))
        if n_rounded > 0:
            sp = diag.get("first_rounded_species", "")
            sp_txt = f" (first: {sp})" if sp else ""
            _notices.warn(
                f"SSA: {n_rounded} molecule count(s) were not whole numbers when the "
                f"run started and were rounded to the nearest one{sp_txt}. The SSA "
                "fires whole molecules; set whole-number counts to silence this. See "
                "result.ssa_diagnostics.",
                SsaRoundingWarning,
                code="ssa.rounded_counts",
                stacklevel=3,
            )
        if diag["n_reverse_fires"] > 0:
            rx = diag["first_reverse_reaction"]
            rx_txt = f" (first: {rx})" if rx else ""
            _notices.warn(
                f"SSA: a reaction fired in reverse {diag['n_reverse_fires']} "
                f"time(s){rx_txt} because its rate law evaluated negative. The "
                "reaction is run backward with propensity |rate| so the SSA mean "
                "tracks the ODE; if this is unintended, fix the rate-law sign or "
                "split the reaction into explicit forward/reverse channels. See "
                "result.ssa_diagnostics.",
                SsaBoundaryWarning,
                code="ssa.reverse_fire",
                stacklevel=3,
            )

    def _stopped(self, result: Result, *, ended: bool = False) -> Result:
        """*result* cut at the first sample a registered stop condition holds
        at, with :attr:`Result.stop_condition` naming it, the one added first
        where several hold there; *result* itself where none is met. One rule
        for :meth:`run`, which raises with the cut result, and for the rows of
        :meth:`run_batch` and :meth:`run_replicates`, which keep it (issue
        #1369). A callable is met at the last sample, and is called only where
        no condition added before it is met.

        *ended* says the engine ended the run on a stop condition (issue
        #2018), at the last sample *result* holds: one is met at a sample, or
        the engine and this check read different values, a bug."""
        first: int | None = None
        met = None
        for sc in self._stop_conditions:
            trigger_idx = sc.check(result, before=first)
            if trigger_idx is not None:
                first, met = trigger_idx, sc
        if met is None:
            if ended:
                # Issue #2018: the engine and this check ask the same rows.
                raise BngsimError(
                    "The run ended on a stop condition at t="
                    f"{float(result.time[-1]):.17g}, and none holds at any sample its "
                    "result reports. This is a bug in bngsim: please "
                    "report it, with the model and the condition."
                )
            return result
        assert first is not None
        trunc = self._truncate_result(result, first + 1)
        trunc._stop_condition = met.label or str(met)
        logger.info(
            "Stop condition triggered at t=%.6g: %s",
            result.time[first],
            trunc._stop_condition,
        )
        return trunc

    def _check_stop_conditions(self, result: Result, *, ended: bool = False) -> None:
        """Check stop conditions against a completed result.

        If any condition triggers, raises StopConditionMet with
        the result truncated to the trigger point. *ended* as for
        :meth:`_stopped`.
        """
        stopped = self._stopped(result, ended=ended)
        if stopped is not result:
            label = str(stopped._stop_condition)
            raise StopConditionMet(
                f"Stop condition '{label}' triggered at t={stopped.time[-1]:.6g}",
                result=stopped,
                condition=label,
            )

    def _give_stops(self, opts: Any, model: Model, n_rows: int, lead: int, trail: int) -> bool:
        """Hand an ODE run's options the stop conditions the engine can ask
        as it goes, at the rows ``lead <= row < n_rows - trail`` the result
        reports (issue #2018). True where any was given."""
        if not self._stop_conditions:
            return False
        from bngsim._stop_in_run import in_run_stops

        got = in_run_stops(
            self._stop_conditions, model, first=lead, end=n_rows - trail, roots=True
        )
        if got is None:
            return False
        check, species_cols, obs_cols, roots = got
        opts.set_stop_check(check, species_cols, obs_cols)
        if roots:
            opts.set_stop_roots(roots)
        return True

    def _ssa_stops(self, model: Model, n_rows: int, lead: int, trail: int) -> dict[str, Any]:
        """The keywords that hand an SSA or PSA run the stop conditions it can
        ask at each row it records, those ``lead <= row < n_rows - trail`` the
        result reports (issue #2018); none where it can ask none."""
        if not self._stop_conditions:
            return {}
        from bngsim._stop_in_run import in_run_stops

        got = in_run_stops(
            self._stop_conditions, model, first=lead, end=n_rows - trail, roots=False
        )
        if got is None:
            return {}
        check, species_cols, obs_cols, _ = got
        return {
            "stop": check,
            "stop_species_columns": species_cols,
            "stop_observable_columns": obs_cols,
        }

    def _refuse_squeeze_with_stop_conditions(self, where: str, squeeze: bool) -> None:
        """Refuse ``squeeze=True`` on a batch while a stop condition is registered.

        A row a condition cuts cannot be stacked with the rest, and which rows
        are cut is known only once every row is solved, so a refusal there threw
        the whole solved batch away for one row's stop. Refused here, before any
        row runs, as ``steady_state=True`` with ``squeeze=True`` is for the same
        reason (issue #1369).
        """
        if squeeze and self._stop_conditions:
            raise UsageError(
                f"{where}(squeeze=True) is refused while stop conditions are "
                "registered: a row a condition cuts is shorter than the rest, and a "
                "stack does not say which stopped. Use squeeze=False, "
                "where Result.stop_condition names the condition each row met, and "
                "Result.squeeze(rows) to stack them when none did; or call "
                "clear_stop_conditions() first.",
                code="usage.conflicting_arguments",
            )

    @staticmethod
    def _truncate_result(result: Result, n: int) -> Result:
        """Return a result truncated to the first n time points (see
        :meth:`_select_rows`)."""
        return Simulator._select_rows(result, slice(0, n))

    @staticmethod
    def _select_rows(result: Result, rows: slice) -> Result:
        """Return a result holding the time points *rows* selects, a slice
        of its time axis: the first n of them where a stop condition cut the
        run, or the reported rows of :meth:`Result.check`'s finer grid run
        (issue #2012).

        Everything the run produced survives the cut (GH #559): every per-time
        block is sliced, and every scalar or metadata field is carried over
        verbatim. This used to forward nine fields and drop the rest, so a
        stop condition silently cost the caller the sensitivity blocks, the
        seed, the reaction statistics and the SSA/PSA diagnostics — and,
        because the truncated result is built with ``core=None``, the dropped
        diagnostics came back as ``Result.__init__``'s inert defaults rather
        than as nothing, so an SSA run on the ``cc`` propensity backend
        reported ``propensity_backend == "unknown"`` (``"interpreted"``
        before #616), not the backend that ran. A sensitivity run
        stopped early then raised "no parameter sensitivities were computed"
        from an empty (0, 0, 0) block, naming the one thing the caller had
        asked for.

        The blocks below all carry time on their leading axis, so a block whose
        leading axis is not the original time axis (a squeezed batch, say) is
        carried whole rather than cut in the wrong place.
        """
        n_times = result._time.shape[0] if result._time.ndim else 0

        def cut(arr):
            """Slice a per-time array, or pass it through if it is not one."""
            if arr is None or getattr(arr, "ndim", 0) == 0 or arr.size == 0:
                return arr
            if arr.shape[0] != n_times:
                return arr
            return arr[rows].copy()

        def cut_map(m):
            """Same, for the {species_idx: per-sample array} varvol maps."""
            if not m:
                return m
            return {k: cut(v) for k, v in m.items()}

        out = Result(
            core=None,
            custom_attrs=dict(result.custom_attrs),
            _time=cut(result._time),
            _species=cut(result._species),
            _observables=cut(result._observables),
            _expressions=cut(result._expressions),
            _species_names=result._species_names,
            _observable_names=result._observable_names,
            _expression_names=result._expression_names,
            _solver_stats=result._solver_stats,
            _species_volume_factors=result._species_volume_factors,
            _seed=result._seed,
            _ic_sensitivity_seed=result._ic_sensitivity_seed,
            _sensitivities=cut(result._sensitivities),
            _sensitivity_params=result._sensitivity_params,
            _sensitivities_ic=cut(result._sensitivities_ic),
            _sensitivity_ic_species=result._sensitivity_ic_species,
            _observable_sensitivities=cut(result._observable_sensitivities),
            _expression_sensitivities=cut(result._expression_sensitivities),
            _observable_sensitivities_ic=cut(result._observable_sensitivities_ic),
            _expression_sensitivities_ic=cut(result._expression_sensitivities_ic),
            _reaction_firing_counts=cut(result._reaction_firing_counts),
            _reaction_propensity_integrals=cut(result._reaction_propensity_integrals),
            _reaction_labels=result._reaction_labels,
            _ssa_diagnostics=dict(result._ssa_diagnostics),
        )
        # Fields the constructor does not take: the Simulator stamps them onto
        # the result after building it, so the copy does the same.
        out._psa_diagnostics = dict(result._psa_diagnostics)
        out._expression_sens_support = dict(result._expression_sens_support)
        # Of the run it was cut from (issue #1822).
        out._one_sided_sensitivities = list(result._one_sided_sensitivities)
        out._ar_sens_map = dict(result._ar_sens_map)
        out._ar_sens_blocked = result._ar_sens_blocked
        out._ar_sens_refused = result._ar_sens_refused
        out._varvol_live_vol = (
            dict(result._varvol_live_vol) if result._varvol_live_vol is not None else None
        )
        out._varvol_conc_factor = cut_map(result._varvol_conc_factor)
        out._varvol_amount_factor = cut_map(result._varvol_amount_factor)
        out._stop_condition = result._stop_condition
        out._ended_by = result._ended_by  # issue #2352
        out._started_from = result._started_from
        out._start_state = result._start_state
        out._start_state_sha256 = result._start_state_sha256
        # The run's record and notices (issue #1703): of the run it was cut
        # from, which the cut does not change.
        out._run_info = result._run_info
        out._run_params = result._run_params
        out._run_atol = result._run_atol
        out._model_info = result._model_info
        out._record_frozen = result._record_frozen
        out._source_text = result._source_text
        out._record_differs = result._record_differs
        out._record_seeds = result._record_seeds
        out._notices = result._notices
        return out

    # ─── Interactive simulation ─────────────────────────────────────

    @_notices.collected
    def run_until(
        self,
        t: float,
        # Issue #1700: catch-alls for a wrong call only, as on run().
        *_extra: NoReturn,
        n_points: int | None = None,
        seed: int | None = None,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        **_foreign: NoReturn,
    ) -> Result:
        """Run simulation from current time to *t*.

        This enables interactive simulation: run to a time point,
        inspect or modify the model, then continue. Supported for
        stateful model-backed solvers (ODE / SSA / PSA) only.

        Parameters
        ----------
        t : float
            Target time. Must be finite and > current time.
        n_points : int, optional
            Number of output points. Default: max(2, int(dt)+1).
        seed : int, optional
            Random seed for stochastic methods. ``None`` (default)
            draws a fresh seed; pass an integer for reproducibility.
            See ``Simulator.run`` for the full contract.
        rtol, atol, max_steps : optional
            Solver options (ODE only). ``atol`` takes the same scalar,
            per-species vector, ``"auto"`` or ``"tracking"`` as :meth:`run`
            (issues #196, #213); an ``"auto"`` vector — including a tracking
            ceiling — is derived from the state this leg starts from, which for
            an interactive protocol is where the previous leg ended.

        Returns
        -------
        Result
            Simulation result for the [current_time, t] interval.

        Examples
        --------
        >>> sim.run_until(t=50)        # simulate to t=50
        >>> sim.intervene({"k1": 0.0}) # knock out a reaction
        >>> result = sim.run_until(t=100)  # continue to t=100

        Notes
        -----
        A stop condition does not stop this leg early. Conditions are evaluated
        against the completed result, so the backend integrates the whole
        ``[current_time, t]`` interval and leaves the model at ``t``; the
        ``StopConditionMet`` carries the trajectory *truncated* at the trigger
        point, and :attr:`current_time` reads ``t`` rather than the trigger time
        (issue #553). To continue from the trigger point instead, take a
        :meth:`snapshot` first and :meth:`restore` it — the partial result cannot
        be used to rewind the model, because on a model with a promoted state
        entry it carries only the reported species block.

        A step runs from this Simulator's clock, :attr:`current_time`. Where
        that is behind the time the last run left the model's state at, as a
        new Simulator's clock is after another one ran the model, the step
        continues that run with the clock set back, and a
        :class:`bngsim.LiveStartWarning` says so (issue #1701). :meth:`set_time`
        puts the clock where the state is.
        """
        if _extra or _foreign:
            raise call_error("run_until", _SIGNATURES["run_until"], locals(), _extra, _foreign)
        self._require_interactive_backend_support()

        # Issue #1504 — a NaN target passed the comparison below, which is false
        # for it, and failed only by accident at int(dt).
        t = require_finite_time("Target time", t)
        if t <= self._current_time:
            raise UsageError(f"Target time ({t}) must be > current time ({self._current_time})")

        dt = t - self._current_time
        if n_points is None:
            n_points = max(2, int(dt) + 1)

        logger.info(
            "run_until: t=%.6g → %.6g (%d points)",
            self._current_time,
            t,
            n_points,
        )

        # run() advances _current_time itself, the moment the backend writes the
        # end-of-span state back into the model (issue #553). Assigning it here
        # instead would be skipped by the StopConditionMet that run() raises when
        # a condition triggers, and by any other post-solve raise, leaving the
        # clock behind the state.
        #
        # This run continues the stored trajectory, which the ODE warm path uses
        # to keep its adaptive dense-factor count across the steps of a coupling
        # loop (SolverOptions.continues_trajectory).
        #
        # Issue #1701 — from this Simulator's clock. Where that is behind the time
        # the last run left the model's state at, the step continues that run
        # with the clock set back: a second Simulator's first step after another
        # one's run is the case. set_time() puts the clock there.
        _warn_if_start_restarts_the_clock(
            self._model,
            self._current_time,
            what="This run_until step, on this Simulator's clock,",
            remedy=(
                "Call set_time() to put this Simulator's clock at the time that run "
                "ended, or Model.reset() to start from the initial conditions."
            ),
        )
        self._continues_trajectory = True
        try:
            return self.run(
                t_span=(self._current_time, t),
                n_points=n_points,
                seed=seed,
                rtol=rtol,
                atol=atol,
                max_steps=max_steps,
                # A step continues the state by definition, asked of above
                # against its own clock (issue #1701).
                start="live",
            )
        finally:
            self._continues_trajectory = False

    def intervene(self, params: dict[str, float]) -> None:
        """Apply a perturbation (parameter change) mid-simulation.

        Use between ``run_until()`` calls to modify the model
        during an interactive simulation session.

        Parameters
        ----------
        params : dict[str, float]
            Parameter name → value mapping.

        Examples
        --------
        >>> sim.run_until(t=50)
        >>> sim.intervene({"k1": 0.0})  # knock out reaction
        >>> sim.run_until(t=100)        # continue
        """
        self._require_interactive_backend_support()

        logger.info(
            "Intervening at t=%.6g: %s",
            self._current_time,
            params,
        )
        self._model.set_params(params)

        # Recreate the C++ simulator to pick up parameter changes
        self._recreate_interactive_sim()

    def save_concentrations(self, label: str | None = None) -> None:
        """Snapshot the model's current concentrations (BNG ``saveConcentrations``).

        Thin delegator to :meth:`Model.save_concentrations` on the underlying
        model. With no ``label`` this overwrites the default slot (a later
        :meth:`Model.reset` returns here); with a ``label`` it stores a named
        snapshot that :meth:`parameter_scan` can reset each point to via
        ``reset_to=label``. Use it to capture a post-intervention state between
        ``run_until`` phases and a following scan (issue #11).
        """
        self._require_interactive_backend_support()
        self._model.save_concentrations(label)

    def restore_concentrations(self, label: str | None = None) -> None:
        """Restore the model's concentrations from a snapshot (BNG ``resetConcentrations``).

        Thin delegator to :meth:`Model.restore_concentrations`. With no ``label``
        this restores the default slot (identical to :meth:`Model.reset`); with a
        ``label`` it restores that named snapshot. The backend simulator is
        rebuilt so a subsequent :meth:`run` / :meth:`run_until` seeds from the
        restored state.
        """
        self._require_interactive_backend_support()
        self._model.restore_concentrations(label)
        # Species state changed wholesale; rebuild the backend so it seeds from
        # the restored concentrations on the next run.
        self._recreate_interactive_sim()

    def snapshot(self) -> dict:
        """Capture the current simulation state.

        Returns a dict that can be passed to ``restore()`` to
        return to this point.

        Returns
        -------
        dict
            Opaque snapshot of model + simulator state.

        Examples
        --------
        >>> sim.run_until(t=50)
        >>> snap = sim.snapshot()
        >>> sim.run_until(t=100)
        >>> sim.restore(snap)  # back to t=50
        """
        self._require_interactive_backend_support()

        # Save model state: all species concentrations + params. The values as
        # stored, which the SSA counts mark in "events" says how to read: after
        # an SSA run, get_concentration reads a species in a compartment whose
        # size moves at the size it has now (issue #1754).
        species_state = dict(
            zip(self._model.species_names, self._model._core.get_state().tolist(), strict=True)
        )
        param_state = {name: self._model.get_param(name) for name in self._model.param_names}
        snap = {
            "current_time": self._current_time,
            "species": species_state,
            "params": param_state,
            # The triggers' truth and the pending delayed executions, so that
            # rewinding rewinds the events too (issue #693).
            "events": self._model._core.event_carry_state(),
            # The model's clock, the time the state is at (issue #1754).
            "clock": float(self._model._core.current_time),
            # Whether a run advanced the state, so a restore after reset() does
            # not take it for a fresh start (issue #1528).
            "ic_state_dirty": bool(self._model._core.ic_state_dirty),
            # ...and whether that run had moved it off the IC baseline, which
            # decides the initial-condition axis (sensitivity_ic).
            "advanced_since_baseline": bool(self._model._core.advanced_since_baseline),
            # ...and the species an assignment took off their initial
            # conditions (issue #2120).
            "ic_superseded_species": [
                self._model.species_names[i] for i in self._model._core.ic_superseded_species
            ],
        }
        # ...and what the non-finite retry had put back on the trajectory, which
        # a run_until step from the restored state continues (issue #1826).
        kept = getattr(self._sim, "trajectory_clamp_kept", None)
        if kept is not None:
            snap["clamp_kept"] = kept()
        # ...and where the ODE event stream of a model that draws goes on
        # from (issue #2351), so a step from the restored state draws again
        # what it drew.
        snap["event_seed_next"] = getattr(self._model, "_event_seed_next", None)
        # ...and the side the held engine left its switches on. None from
        # the previous engine, whose snapshots either engine takes.
        sides = self._slot_sides()
        if sides is not None:
            snap["slot_sides"] = sides
        self._snapshot_stack.append(copy.deepcopy(snap))
        logger.debug(
            "Snapshot captured at t=%.6g",
            self._current_time,
        )
        return snap

    def restore(self, snapshot: dict | None = None) -> None:
        """Restore simulation state from a snapshot.

        A snapshot of a state a run advanced restores the model's carried-over
        mark (issue #1528): a sensitivity run from it needs a carried seed, and
        a later ``set_param`` of an initial-condition parameter leaves the
        restored species as they are, as after a run; dose them with
        ``Model.set_concentration``.

        Parameters
        ----------
        snapshot : dict, optional
            A snapshot from ``snapshot()``. If ``None``, restores
            the most recent snapshot from the internal stack.

        Examples
        --------
        >>> snap = sim.snapshot()
        >>> sim.run_until(t=100)
        >>> sim.restore(snap)  # back to snapshot point
        >>> sim.restore()      # same (uses internal stack)
        """
        self._require_interactive_backend_support()

        if snapshot is None:
            if not self._snapshot_stack:
                raise SimulationError("No snapshots available to restore")
            snapshot = self._snapshot_stack.pop()

        self._current_time = snapshot["current_time"]

        # Restore parameters (parameter may not exist after model changes)
        for name, value in snapshot["params"].items():
            with contextlib.suppress(Exception):
                self._model.set_param(name, value)

        # Restore species concentrations, as they were stored: written with the
        # SSA counts mark clear, so that none is read at a compartment's size,
        # and the mark goes back with the events below (issue #1754).
        self._model._core.ssa_counts_stored = False
        for name, value in snapshot["species"].items():
            with contextlib.suppress(Exception):
                # The snapshot's value of a species an assignment rule defines
                # is the rule's at the snapshot, not a new one to refuse.
                self._model._write_concentration(name, value, rule_value=True)
        # Written through set_concentration, but a snapshot's state, which an
        # earlier run may have computed: no start the caller set (issue #2014).
        self._model._conc_set = None
        # ...and no carried dx/dθ: the snapshot holds none, and each write above
        # changed only its own row of the live one (issues #1950, #2194).
        self._model._core.set_pending_sensitivity_seed(np.zeros((0, 0), dtype=np.float64), [])

        # ...and the event state the snapshot's run left (issue #693). A
        # snapshot from before that existed has none: a fresh start.
        self._model._core.set_event_carry_state(snapshot.get("events"))
        self._set_slot_sides(snapshot.get("slot_sides"))
        if "event_seed_next" in snapshot:
            self._model._event_seed_next = snapshot["event_seed_next"]
        # ...and the model's clock, at which get_concentration reads a
        # compartment an assignment rule sizes (issue #1754).
        self._model._core.current_time = snapshot.get("clock", snapshot["current_time"])
        # ...and the carried-over mark of a state a run advanced (issue #1528):
        # set_concentration above leaves the flag as it is, so after a reset()
        # the restored x(θ) was seeded as a fresh start with dx(0)/dθ = 0. Set
        # only, as restore_concentrations() does.
        if snapshot.get("ic_state_dirty", False):
            self._model._core.ic_state_dirty = True
        if snapshot.get("advanced_since_baseline", False):
            self._model._core.advanced_since_baseline = True
        # The snapshot's own marks, by name, beside each species it puts off
        # the condition it lands on; a species a caller set since is the
        # snapshot's again (issue #2120). A snapshot from before the marks
        # keeps what set_concentration above gave.
        held = snapshot.get("ic_superseded_species")
        if held is not None:
            from bngsim._model import _marks_of

            index = {n: i for i, n in enumerate(self._model.species_names)}
            ours = [index[n] for n in held if n in index]
            core = self._model._core
            core.ic_superseded_species = _marks_of(core, core.get_state(), ours)

        # Recreate simulator with restored state
        self._recreate_interactive_sim()
        # ...with what the retry had put back at the snapshot, not since: a
        # snapshot from before that was kept has none (issue #1826).
        if hasattr(self._sim, "set_trajectory_clamp_kept"):
            self._sim.set_trajectory_clamp_kept(snapshot.get("clamp_kept", b""))

        logger.info(
            "Restored to t=%.6g",
            self._current_time,
        )

    # ─── Bulk state exchange (GH #102) ─────────────────────────────

    def get_state(self) -> np.ndarray:
        """Bulk-copy the live species-concentration vector (GH #102).

        Thin delegator to :meth:`Model.get_state` on the underlying model. After
        a stateful ``run_until``/``run`` the model holds the final state (the
        ODE/SSA backends write it back), so this returns the post-step state.
        It is the per-step ``get`` half of driving bngsim as a reaction kernel
        from an external orchestrator; pair with :meth:`set_state`. The values
        are as stored: after an SSA or PSA run, a concentration species in a
        compartment whose size moves holds its count over the compartment's
        load-time size, which ``Model.get_concentration`` reads at the size the
        compartment has (issue #1754).
        """
        return self._model.get_state()

    def set_state(self, state: np.ndarray, *, time: float | None = None) -> None:
        """Bulk-assign the live species-concentration vector (GH #102).

        Thin delegator to :meth:`Model.set_state`. The C++ simulator reads the
        model's current concentrations as the initial condition at the start of
        the next ``run_until``/``run``, so a bulk ``set_state`` between steps is
        the per-step ``set`` half of the kernel exchange (e.g. injecting the
        SSA-subset coupling species before advancing the ODE subset). The
        values are taken as stored, as :meth:`get_state` returns them.

        ``time``, when given, also sets :attr:`current_time` (see
        :meth:`set_time`), so the state and the clock it belongs to move
        together — what a predictor-corrector loop needs to redo a step. Both
        are validated before either is assigned, so a rejected call changes
        neither.
        """
        t = None if time is None else require_finite_time("time", time)
        self._model.set_state(state)
        if t is not None:
            self._set_clock(t)

    def set_time(self, t: float) -> None:
        """Set :attr:`current_time`, the time the stored state is at.

        The next :meth:`run_until` integrates from here, and everything that
        reads the clock sees it: time-indexed table functions, ``time()`` in
        rate laws and functions. Paired with :meth:`set_state` (or
        ``set_state(state, time=t)``) this rolls a stepped simulation back to
        a saved point — a predictor-corrector coupling loop advances a step,
        corrects the coupling input, and redoes the step from the saved state
        and time. Unlike :meth:`restore`, it does not rebuild the backend, so
        the ODE solver's warm state (and its linear-solver setup) is kept.

        Parameters
        ----------
        t : float
            The new time; must be finite.

        Raises
        ------
        ValueError
            If ``t`` is not finite.
        """
        self._set_clock(require_finite_time("time", t))

    def _set_clock(self, t: float) -> None:
        # Rolled back to where an earlier run ended, the events go back with the
        # clock: the next run continues the triggers and pending executions as
        # they were then (issue #693). At any other time it is a fresh start.
        # The model's clock goes with it: get_concentration reads a compartment
        # an assignment rule sizes at the time the state is at (issue #1754).
        self._current_time = t
        self._model._core.current_time = t
        # Issue #1701: the caller says the state this Simulator's last run left
        # is at t, so a run from t continues it, and is not one with its clock
        # set back. Only this Simulator's: another one's clock, set to 0, does
        # not make a rerun of this one's span a continuation.
        end = self._model._last_run_end
        if (
            end is not None
            and end[2] is self._clock_token
            and _same_values(np.asarray(self._model._core.get_state(), dtype=np.float64), end[1])
        ):
            self._model._last_run_end = (t, end[1], end[2])
        if self._model._core.rewind_event_carry(t) < 0:
            warnings.warn(
                f"set_time({t!r}) rolls back past the last "
                f"{_EVENT_CARRY_HISTORY} legs this simulation kept: the next run "
                "starts its events afresh (each trigger from its initialValue), not "
                "where they stood at that time. Take a snapshot() there to roll "
                "back further.",
                stacklevel=3,
            )

    # ─── Solver configuration (ODE) ────────────────────────────────

    def set_tolerances(self, rtol: float = 1e-8, atol: AtolLike | None = None) -> None:
        """Set ODE solver tolerances for every subsequent call.

        Parameters
        ----------
        rtol : float
            Relative tolerance.
        atol : float, array_like, ``"auto"``, ``"tracking"``, or TrackingAtol, optional
            Absolute tolerance; omitted, each run takes its own per species,
            never looser than ``1e-8`` (see :meth:`run`), and a
            ``steady_state(criterion="scaled")`` march its own (see
            :meth:`steady_state`). A float is read by every run as a ceiling,
            per species, the same way (see :meth:`run`), and so is it by a
            ``steady_state(criterion="scaled")`` march, with that march's own
            floor (see :meth:`steady_state`); a
            :class:`bngsim.ExactAtol` is held exactly (``CVodeSStolerances``).
            A sequence of ``n_species`` values,
            ordered like :attr:`Model.species_names`, is a per-species
            tolerance (``CVodeSVtolerances``, issue #196); ``"auto"`` derives
            one now from the model's current state (see :meth:`auto_atol`) and
            pins it, so a later state change does not silently re-derive it.
            A :class:`bngsim.TrackingAtol` (or ``"tracking"``) installs the
            error-weight function of issue #213, which re-evaluates that vector
            against the state being integrated; its ceiling is pinned here for
            the same reason ``"auto"`` is.

            Each of the three clears the others rather than sitting behind them
            — the alternative is a call that appears to set the tolerance and
            changes nothing.

        Raises
        ------
        ValueError
            If a float is not finite and ``>= 0``, or a per-species vector is
            not ``n_species`` long, or holds an entry that is not finite and
            ``>= 0`` (strictly ``> 0`` when it is a tracking ceiling).
        """
        self._rtol = rtol
        # Issue #1001: an atol this call was given, and not the default it
        # falls back to. set_tolerances(rtol=...) alone took the scaled
        # criterion's march off atol="auto" and onto 1e-8, which runs a species
        # of 1e-9 through zero (x = -21.8 for 1).
        self._atol_set = atol is not None
        self._atol_exact = isinstance(atol, ExactAtol)
        if atol is None:
            atol = 1e-8
        if isinstance(atol, str) and atol == _ATOL_TRACKING:
            atol = TrackingAtol()
        if isinstance(atol, TrackingAtol):
            # Pin the ceiling now, exactly as "auto" is pinned: the depth is
            # what makes the tolerance follow the trajectory WITHIN a run, and
            # a ceiling that also moved between runs would make two runs of the
            # same model incomparable for a reason nothing reports.
            self._atol_track = TrackingAtol(
                decades=atol.decades,
                ceiling=self._tracking_ceiling(atol, rtol, where="set_tolerances(atol=...)"),
            )
            self._atol_vec = None
        elif isinstance(atol, ExactAtol):
            self._atol = atol.value
            self._atol_vec = None
            self._atol_track = None
        elif is_scalar_atol(atol):
            self._atol = self._checked_scalar_atol(atol, "set_tolerances(atol=...)")  # type: ignore[arg-type]
            self._atol_vec = None
            self._atol_track = None
        else:
            self._atol_vec = self._atol_vector_from(atol, rtol, where="set_tolerances(atol=...)")
            self._atol_track = None
        if self._method == "ode":
            # Only the SCALAR is pushed down to the core simulator, even when a
            # vector was set here. Every call builds a SolverOptions that states
            # this Simulator's tolerance in full, and at the core an unset
            # opts.atol_vec means "no vector on this run" — it falls back to the
            # core's own. Installing the vector there too would make that
            # fallback fire behind a later run(atol=<scalar>), which could then
            # not override it. The core-level vector is for C++ callers who own
            # that lifecycle themselves.
            self._sim.set_tolerances(rtol, self._atol)

    def set_max_steps(self, max_steps: int) -> None:
        """Set maximum internal solver steps per output point.

        Parameters
        ----------
        max_steps : int
            Maximum steps.
        """
        self._max_steps = max_steps
        if self._method == "ode":
            self._sim.set_max_steps(max_steps)

    # ─── Properties ─────────────────────────────────────────────────

    @property
    def method(self) -> str:
        """Internal dispatch method ('ode', 'ssa', 'psa', 'nfsim', or 'rulemonkey')."""
        return self._method

    @property
    def requested_method(self) -> str:
        """Original method token as provided by the user.

        Useful for logging and reproducibility metadata. For example,
        if the user passed ``method="nf"``, this returns ``"nf"`` while
        :attr:`method` returns the backend dispatch key (``"nfsim"`` for
        ``nf``/``nf_reject``).
        """
        return self._requested_method

    @property
    def model(self) -> Model:
        """The model being simulated."""
        return self._model

    @property
    def codegen_backend(self) -> str:
        """The RHS codegen backend this Simulator hands the ODE engine.

        Returns one of:

        - ``"mir"`` — in-process MIR micro-JIT (GH #78): the generated C
          source is JIT-compiled inside C++ (on a MIR-enabled build, when
          ``BNGSIM_CODEGEN_JIT=mir`` asked for it, or where no C toolchain can
          build, issue #1852).
        - ``"cc"`` — native C compiled to a ``.so`` by ``cc`` and ``dlopen``'d
          (the default where a C toolchain builds: ``codegen=None`` compiles at
          or above ``BNGSIM_CODEGEN_THRESHOLD`` species, 0 by default, so every
          model; or when ``codegen=True`` was passed explicitly).
        - ``"exprtk"`` — the ExprTk bytecode interpreter, no native code
          (``codegen=False``, a model below a ``BNGSIM_CODEGEN_THRESHOLD`` that
          was set, or a model neither cc nor MIR could build).

        This is the backend that *actually* runs, not a request: it reflects
        exactly what :meth:`run` passes the engine — a non-empty JIT source
        selects MIR, else a non-empty ``.so`` path selects cc, else ExprTk
        (mirroring the ``opts.codegen_*`` dispatch). Only meaningful for
        ``method="ode"``; other backends never codegen and report ``"exprtk"``.
        """
        if self._codegen_c_source:
            return "mir"
        if self._codegen_so_path:
            return "cc"
        return "exprtk"

    @property
    def jacobian_strategy(self) -> str:
        """The Jacobian strategy the ODE engine *actually* uses: ``"analytical"``,
        ``"fd"``, or ``"jax"``.

        This is the post-resolution strategy, not the requested ``jacobian=``
        mode. With ``jacobian="auto"`` (the default) the engine uses the
        analytical Jacobian when the model has one — every Elementary mass-action
        law, plus Functional laws whose derivatives were symbolically derived
        within the build-time budget (GH #76/#95) — and finite differences
        otherwise. So this reports ``"analytical"`` only when the analytical
        Jacobian is genuinely complete and not overridden:

        - ``jacobian="fd"`` → always ``"fd"``.
        - ``BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0`` (a Functional model loaded with
          this set never attaches its analytical terms) → ``"fd"``.
        - a derivation that blew the budget and fell back → ``"fd"``.
        - ``jacobian="auto"`` where this Simulator's last run failed with the
          analytical Jacobian and fell back to FD (GH #176) → ``"fd"``, which a
          :meth:`run_until` step that continues that run uses from the start.
          Any other run tries the analytical Jacobian again, and a
          :meth:`run_batch` row's retry is the row's own: its Result's
          ``record["backend"]["jacobian"]`` says what it used (issue #1722).
        - ``jacobian="jax"`` → ``"jax"``.

        Mirrors the engine's callback selection exactly (cvode_simulator.cpp):
        analytical iff the requested mode is auto/analytical *and*
        ``analytical_jacobian_complete``. Only meaningful for ``method="ode"``.
        """
        requested = self._jacobian
        if requested == "jax":
            return "jax"
        if self._ode_jacobian_fell_back:
            return "fd"
        if requested in ("auto", "analytical") and bool(
            self._model._core.analytical_jacobian_complete
        ):
            return "analytical"
        return "fd"

    @property
    def last_codegen_sec(self) -> float:
        """Wall seconds spent generating/compiling this model's codegen RHS.

        ``≈0.0`` for an ExprTk model (no codegen runs) or a codegen cache hit;
        the ``cc`` compile time on a cold ``"cc"`` model; the source-generation
        time on a ``"mir"`` model. Recorded once at setup by the
        ``bngsim._codegen.prepare_*`` entry points (whether codegen ran at model
        load or in this Simulator), so a single :meth:`run` exposes the codegen
        cost directly — no run-twice-and-subtract needed. Purely a setup-time
        figure; the per-step integration hot path is never instrumented.
        """
        return float(getattr(self._model, "_codegen_sec", 0.0))

    @property
    def last_libsbml_parse_sec(self) -> float:
        """Wall seconds the SBML loader spent in the libSBML parse phase
        (``readSBML*`` + document-level error check) — the shared C++ core both
        engines use. Recorded once at load; setup-time only, never the hot path.
        ``0.0`` for a model not loaded from SBML (e.g. a ``.net`` model)."""
        return float(getattr(self._model, "_libsbml_parse_sec", 0.0))

    @property
    def last_interpret_sec(self) -> float:
        """Wall seconds spent interpreting the parsed libSBML document into the
        internal ``_core`` model (bngsim's Python interpretation layer, including
        the ``builder.build()`` core construction; excludes libSBML parse, the
        analytical-Jacobian derivation, and codegen, which are timed separately).
        Recorded once at load; setup-time only."""
        return float(getattr(self._model, "_interpret_sec", 0.0))

    @property
    def last_jacobian_sec(self) -> float:
        """Wall seconds spent symbolically deriving this model's analytical
        Functional Jacobian (GH #76, ``sympy`` ``sp.diff``), with SymPy already
        imported — the one-time SymPy import is process-warmup, measured
        separately, not here. Where an earlier derivation of the same model kept
        its terms in the codegen cache (issue #2354), the time to read and attach
        them instead. ``≈0.0`` for an all-Elementary model, an FD fallback,
        an over-budget derivation (GH #95), or ``BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0``.
        A bngsim-only per-model cost — RoadRunner uses a difference-quotient
        Jacobian and has no analog. Setup-time only; the per-step integration hot
        path is never instrumented. Recorded wherever the derivation runs (at load
        today; at first ODE-solve setup after the GH #145 lazy deferral), so this
        accessor is stable across that change."""
        return float(getattr(self._model, "_jac_derive_sec", 0.0))

    @property
    def codegen_cache_hit(self) -> bool | None:
        """Whether this model's compiled ``.so`` was reused from the on-disk
        codegen cache (``~/.cache/bngsim/codegen/``).

        - ``True`` — the ``.so`` was found in the cache and loaded without
          recompiling (the ``cc`` compile was skipped).
        - ``False`` — no cached ``.so`` matched, so it was compiled fresh.
        - ``None`` — no ``.so`` was involved at all: an ExprTk model (no codegen)
          or a MIR model (in-process JIT, which has no on-disk ``.so`` cache).

        This is the *definitive* cache signal recorded by the codegen pipeline at
        the ``get_cached_so`` / memo branch — not inferred from
        :attr:`last_codegen_sec` (a model-based cache hit still spends time on
        source generation, so a small wall time does not imply a cache hit).
        Only meaningful for ``method="ode"`` with the ``"cc"`` backend.
        """
        return getattr(self._model, "_codegen_cache_hit", None)

    @property
    def has_analytic_sens_rhs(self) -> bool:
        """Whether a forward-sensitivity run on this Simulator uses bngsim's
        analytic ``∂f/∂p`` rather than CVODES' internal difference quotient
        (issue #438).

        This is a property of the **(build, model)** pair, not of the build.
        ``CVodeSensInit1`` takes ONE sensitivity-RHS callback for every column, so a
        single rate law bngsim cannot differentiate declines the analytic ``∂f/∂p``
        for the whole model — there is no per-reaction fallback to mix in — and the
        difference quotient that replaces it costs one extra RHS evaluation per
        column per step. An N-parameter fit therefore pays roughly N times the
        sensitivity cost, which on a fit measured in hours is what ends runs: on
        ``Smith_BMCSystBiol2013`` all 25 columns fell back and every gradient start
        timed out. Two models on one bngsim get different answers here, and the same
        model can flip on a derivation-budget timeout (GH #90), so no
        :func:`bngsim.capabilities` key can answer it — the question is per run.

        Read off the artifact this run installs: it either exports
        ``bngsim_codegen_sens_rhs``, the exact symbol the C++ resolves with
        ``try_symbol`` to choose the analytic RHS, or it does not. That is the
        ground truth whatever the codegen cache did, and it is the same answer
        :meth:`_apply_switch_time_sens` and
        :meth:`_raise_if_uncompensated_crossing_sensitivities` already act on.

        ``False`` on a Simulator built for a plain solve is not a decline. Since
        issues #209/#217 the sensitivity RHS is emitted only when a sensitivity is
        actually requested, so an artifact built for ``Simulator(model)`` carries no
        analytic ``∂f/∂p`` simply because nobody asked for one; ask a Simulator
        built with ``sensitivity_params=`` (or after
        :meth:`compute_all_sensitivities`, which rebuilds), and read
        :attr:`sens_rhs_decline_reason` for the half that says why.

        A run with no codegen artifact at all — ``codegen=False``, an interpreted
        ExprTk RHS — reports ``False`` too, and correctly: the analytic ``∂f/∂p``
        is a compiled symbol, so a run that compiles nothing has none and CVODES'
        difference quotient carries every column there as well.
        """
        # Issue #708 — of the model as it is. Asked between a write that pins
        # a derived parameter and the next run, this answered for the artifact
        # built before the write. It may therefore build, and where no code
        # can be built for the model as it is the answer is False: a run
        # would be refused.
        if self._sensitivity_params or self._sensitivity_ic:
            try:
                self._rebuild_codegen_if_reattached()
            except Exception:  # noqa: BLE001 - no code for it as it is: a run is refused
                return False
        return self._codegen_provides_sens_rhs()

    @property
    def sens_rhs_decline_reason(self) -> str | None:
        """Why this model is on CVODES' difference quotient, or ``None`` (issue #438).

        ``None`` means one of two things, and :attr:`has_analytic_sens_rhs` is what
        separates them: with the analytic ``∂f/∂p`` in use there is nothing to
        report, and without it there is nothing recorded — a build older than issue
        #438, a cache directory the note could not be written into, or a plain run
        that never asked for a sensitivity RHS at all. Absence is never evidence
        that a model is on the analytic path.

        The reason is what makes the verdict actionable. *"uses unsupported
        construct: abs()"* tells a modeller precisely what to re-encode, while *"no
        analytic RHS, expect roughly 25x the sensitivity cost"* tells them only to
        wait or give up.

        It also carries the one distinction that is about correctness rather than
        cost. Where the decline is an
        :class:`~bngsim._switch_sensitivity.UncompensatedCrossingReason` the
        difference quotient does not answer the same question more slowly: it
        integrates the variational equation smoothly through a branch crossing whose
        time moves, dropping the saltation jump ``(f⁻−f⁺)·dt*/dθ``, so every column
        is wrong at and after that crossing (GH #146). The returned string is an
        instance of that class exactly when it applies, so an ``isinstance`` check
        tells "wrong" from "slow". bngsim itself refuses such a run since GH #414
        (:meth:`_raise_if_uncompensated_crossing_sensitivities`), so on this build
        the distinction is mostly of interest to a consumer reporting on artifacts
        built elsewhere.

        Resolved from the artifact first and the model second. A decline is derived
        once, while source is being generated, and since issue #174 the codegen
        cache key is structural — so a warm cache resolves the ``.so`` with no
        source generated and no decline derived. The reason is written into a small
        note beside the artifact for that reason, and a run that hits the cache
        reads it back; a MIR JIT build, which compiles no ``.so``, has the reason
        its own codegen recorded on the model instead.
        """
        if self.has_analytic_sens_rhs:
            return None
        return self._sens_decline_of_artifact()

    @property
    def current_time(self) -> float:
        """The time the model's stored state is at.

        Every solve advances it to where that solve left off, ``run`` and
        ``run_until`` alike, because the backend writes the end-of-span
        concentrations back into the model and this names the state the model
        then holds (issue #553). It is the point a following ``run_until``
        integrates from, so it moves even when the solve ends by raising —
        notably the ``StopConditionMet`` raised *after* the interval was
        integrated, which truncates the reported result without rewinding the
        model. ``parameter_scan`` rewinds the model when it finishes and puts
        this back with it.
        """
        return self._current_time

    def __dir__(self) -> list[str]:
        # Without the names of bngsim._foreign_names' table (issue #1700).
        return _foreign_names.public_dir(self)

    def __reduce__(self) -> NoReturn:
        raise_cannot_pickle(
            "Simulator",
            "Build one in each worker from a model loaded there (Model.from_sbml(path), "
            "Model.from_bngl(path), Model.from_net(path)), and send results back as arrays, "
            "as_roadrunner() tables, or files written with Result.save(path). Within this "
            "process, build a second Simulator over model.clone().",
        )

    def __copy__(self) -> NoReturn:
        # Issue #643, and see Model.__copy__: a shallow copy shared this
        # Simulator's Model object outright, so it aliased the original by the
        # same route — a write through copy.copy(sim).model landed on the model
        # this Simulator goes on solving. There is no Simulator.clone() to hand
        # back instead, and synthesizing one is not a small thing: the faithful
        # copy would have to carry the tolerances, stop conditions, Jacobian
        # strategy and its fall-back memos, the sensitivity setup and the
        # interactive state (_current_time, _snapshot_stack) as well as the
        # method token. Say what to rebuild rather than guess at it.
        raise_cannot_shallow_copy(
            "Simulator",
            "this Simulator's Model outright",
            "Build a second Simulator over an independent model instead — "
            "Simulator(model.clone(), method=...) — repeating the options this one "
            "was given (see .requested_method).",
        )

    def __repr__(self) -> str:
        return f"Simulator(method='{self._method}', model={self._model!r})"


class HeldSimulator(Simulator):
    """A :class:`Simulator` on the held engine (issue #2052), which
    ``Simulator(model)`` builds for an ODE model.

    It runs the held copy of ``model`` (:class:`bngsim._held_engine.HeldEngine`):
    each :meth:`run` carries what was set on ``model`` into the copy first,
    runs the copy's plan on the held engine's loop, and leaves ``model`` where
    the run ended. What the engine does not take is
    refused by name, never run on the previous engine. A model with no species has
    nothing to hold, and is run as it is (:class:`bngsim._held_engine.RulesAlone`)."""

    _SWITCHES = "held"
    __slots__ = (
        "_held",
        # The Simulators this one's batches run their rows on, each with an
        # engine of its own, while no thread has them (:meth:`_row_runner`).
        "_idle",
        # On one of those, the Simulator it runs rows for.
        "_runs_for",
        # What it was built with, to make the held copy again.
        "_built_with",
    )

    def __init__(
        self, model: Model, method: str = "ode", *, switches: str | None = "held", **kwargs
    ):
        if not isinstance(model, Model):
            _require_model(model)
        _, dispatch = normalize_method(method)
        # A model with no species has nothing to integrate, and so nothing to hold.
        rules_alone = model._core.n_species == 0
        engine = _held_engine.RulesAlone if rules_alone else _held_engine.HeldEngine.of
        self._held = engine(model, dispatch, jacobian=kwargs.get("jacobian", "auto"))
        self._built_with = kwargs
        with _held_engine.in_the_models_words(self._held):
            super().__init__(self._held.model, method, switches=switches, **kwargs)
        self._held.keep()
        # Between runs, the model given: what sets, reads or saves where the
        # simulation stands acts on it, and each run carries it into the copy.
        self._model = model
        self._idle: list[HeldSimulator] = []
        self._runs_for: HeldSimulator | None = None

    def _make_the_copy_again(self) -> None:
        """Make the held copy and its compiled code as for a new Simulator of the model as it is
        now, whose tables have other data (:func:`bngsim._held_engine.up_to_date`). What was set
        on this one, its tolerances and its snapshots among it, is kept."""
        again = HeldSimulator(self._held.source, self._requested_method, **self._built_with)
        self._held = again._held
        for name in _MADE_FROM_THE_COPY:
            setattr(self, name, getattr(again, name, None))
        self._idle.clear()

    run = _held_engine.synced(Simulator.run)
    # A solve moves no model, so nothing is left on the model given after it.
    steady_state = _held_engine.of_the_copy(Simulator.steady_state)

    # The core engine is one of the held copy, which holds its compiled code.
    _recreate_interactive_sim = _held_engine.of_the_copy(
        Simulator._recreate_interactive_sim, carry=False
    )

    def _slot_sides(self) -> Any:
        return self._held.leg_ends()

    def _set_slot_sides(self, sides: Any) -> None:
        self._held.set_leg_ends(sides)

    @property
    def model(self) -> Model:
        """The model being simulated: the one given, which each run carries
        into the held copy and leaves where it ended."""
        return self._held.source

    def _core_run(self, sim, times, opts, columns=None):
        own = columns is None
        return self._held.run_core(
            sim,
            times,
            opts,
            columns=list((self._sensitivity_params if own else columns) or ()),
            ic=list((self._sensitivity_ic if own else None) or ()),
        )

    def _core_steady_state(self, model: Model, opts: Any):
        return self._held.steady_state_core(self._sim, opts)

    # ─── The rows of a batch ────────────────────────────────────────
    #
    # A row runs on a Simulator of its own thread's: this one's settings, on an
    # engine whose held copy no other row uses meanwhile. Making one costs a
    # few clones and no schedule, and each is used for row after row and kept
    # for the next call, so there are never more than ran at one time.

    @contextlib.contextmanager
    def _row_runner(
        self, clone: Model, *, goes_on: bool = False
    ) -> Iterator[tuple[Simulator, Model]]:
        runner = self._take_runner()
        try:
            engine = runner._held
            engine.bind(clone, self._held.leg_ends() if goes_on else None)
            engine.sync_in()
            if runner._model is not engine.model:  # a model with no species is its own copy
                runner._model = engine.model
                runner._recreate_interactive_sim()
            yield runner, engine.model
        finally:
            self._give_back(runner)

    def _take_runner(self) -> HeldSimulator:
        try:
            runner = self._idle.pop()
        except IndexError:
            runner = None
        if runner is None or not all(
            getattr(runner, name) is getattr(self, name) for name in _ARTIFACT
        ):  # none, or one whose held copy was cloned before the code was built again
            runner = object.__new__(HeldSimulator)
            runner._held = self._held.another()
            runner._model = runner._held.model
            runner._method = self._method
            runner._recreate_interactive_sim()
        for name in _RUNNER_TAKES:
            setattr(runner, name, getattr(self, name, None))
        runner._runs_for = self
        return runner

    def _give_back(self, runner: HeldSimulator) -> None:
        for name in _RUNNER_LEARNS:
            if getattr(self, name, None) is None:
                setattr(self, name, getattr(runner, name))
        runner._runs_for = None
        self._idle.append(runner)

    def _row_sim(self, clone: Model) -> Any:
        # As a new Simulator starts, whatever rows this one ran before.
        self._sim.forget_pivot_order()
        return self._sim

    def _row_reads_another_build(self, clone: Model):
        if clone is self._held.model:
            return super()._row_reads_another_build(clone)
        with self._row_runner(clone) as (runner, copy_of_it):
            return runner._row_reads_another_build(copy_of_it)

    def _refuses_by_name(self, e: RuntimeError) -> bool:
        return isinstance(e, BngsimError) and _held_engine.refuses_by_name(e)

    # The loader bounds the step of a model with a periodic floor() schedule, so
    # that the previous engine does not step over one of its times. The held engine
    # stops on each.
    def _resolve_max_step(self, max_step: float | None) -> float | None:
        return None if max_step is None else super()._resolve_max_step(max_step)

    # The plan places the stops: the previous engine's stops and roots for its
    # switches are not the held engine's.
    def _apply_crossing_stops(self, opts, t_start, t_end, model=None, sensitivities=None):
        if isinstance(self._held, _held_engine.RulesAlone):
            # No plan refuses a column here, so the previous engine's check of the rules'
            # steps does.
            return super()._apply_crossing_stops(opts, t_start, t_end, model, sensitivities)
        return ()

    def _apply_state_switch_roots(self, opts, model, covered=None) -> None:
        return None

    # And the plan's flips carry the columns' jumps, each τ from the schedule's
    # exact derivative trees (contract G5): the previous engine's switch times and
    # state-switch jumps for its columns are not the held engine's, and the
    # held copy's laws read no condition its difference quotient could read
    # across, nor any crossing nothing places.
    def _apply_switch_time_sens(
        self, opts, core, t_start, t_end, param_names=None, _rebuilt: bool = False, model=None
    ) -> None:
        return None

    def _apply_state_switch_sens(
        self, opts, core, model=None, covered=None, t_start: float = 0.0
    ) -> None:
        return None

    def _raise_if_uncompensated_crossing_sensitivities(self, **kwargs: Any) -> None:
        return None

    def _raise_if_param_on_a_kink(self, param_names, core=None, **kwargs: Any) -> None:
        # Asked of the model given: the held copy reads a kink of its laws
        # through a branch slot, which no parameter is on.
        if core is None or core is self._held.model._core:
            core = self._held.source._core
        super()._raise_if_param_on_a_kink(param_names, core, **kwargs)

    def _apply_ic_param_sens_seed(
        self, opts, model: Model, param_names: Sequence[str] | None = None
    ) -> dict[str, dict[str, float]]:
        # The seeds are the model given's: its saved baseline, the species set
        # off their initial conditions and its declare_ic_sensitivity rows are
        # read there. The held copy holds its parameters in the same order,
        # with its branch slots after them. The model given is first left
        # where the held copy stands: start="initial" has reset the copy
        # alone, and a seed read off the model given's earlier end is 0.
        self._held.sync_out()
        return super()._apply_ic_param_sens_seed(opts, self._held.source, param_names)

    def _sens_decline_of_artifact(self) -> str | None:
        with _held_engine.on_the_copy(self):
            reason = super()._sens_decline_of_artifact()
        return None if reason is None else self._held.as_given(reason)

    def _expression_sens_support(self) -> dict[str, str | None]:
        # The copy writes an abs(), a max() or a table as an if() over its
        # branch slots, which its code has no derivative of: the reason names
        # what the model wrote.
        with _held_engine.on_the_copy(self):
            return self._held.support_as_written(super()._expression_sens_support())


# A caller builds a Simulator, so an error about one says 'Simulator'.
HeldSimulator.__name__ = "Simulator"
# What these report was read or made on the held copy: its compiled code, its Jacobian.
for _name in (
    "jacobian_strategy",
    "last_codegen_sec",
    "last_jacobian_sec",
    "codegen_cache_hit",
    "has_analytic_sens_rhs",
    "sens_rhs_decline_reason",
):
    setattr(HeldSimulator, _name, _held_engine.of_the_copy(getattr(Simulator, _name), carry=False))
# What a batch or compute_all_sensitivities asks of the model before its rows run, as run() does.
for _name in (
    "_rebuild_codegen_if_reattached",
    "_sync_codegen_with_the_conditions",
    "_prepare_output_sens_codegen",
    "_raise_if_event_sensitivities",
):
    setattr(HeldSimulator, _name, _held_engine.of_the_copy(getattr(Simulator, _name)))
for _name in ("run_batch", "compute_all_sensitivities", "steady_state_batch"):
    setattr(HeldSimulator, _name, _held_engine.on_runners(getattr(Simulator, _name)))
del _name

#: The code a Simulator's rows run on.
_ARTIFACT = ("_codegen_so_path", "_codegen_c_source", "_codegen_attachment")
#: What a row's run can work out that is as true of the next row's.
_RUNNER_LEARNS = (
    "_expr_sens_support_memo",
    "_codegen_sens_rhs_available",
    "_sens_decline_notices_memo",
)
#: What a Simulator holds that was made from its model's laws.
_MADE_FROM_THE_COPY = (
    "_sim",
    "_codegen",
    "_codegen_so_path",
    "_ss_codegen_library",
    "_codegen_c_source",
    "_codegen_attachment",
    "_codegen_for_sens",
    "_codegen_watch_gate",
    "_codegen_sens_failed_for",
    "_codegen_sens_rhs_available",
    "_sens_decline_notices_memo",
    "_built_notices",
    "_jax_jac_evaluator",
    "_expr_sens_support_memo",
    "_fallback_crossing_memo",
    "_conditions_synced_for",
    "_fallback_scan_cache",
    "_branch_scan_cache",
)
#: What a row's Simulator takes from the one it runs for: all but what is its own.
_RUNNER_TAKES = tuple(
    name
    for name in Simulator.__slots__
    if name not in ("_model", "_sim", "__weakref__", "_snapshot_stack")
)


def _by_name(model: Any, names: Any, kind: str) -> Any:
    """*names* with each SBML display name of one element replaced by its
    name (:meth:`Model._names_by_name`, issue #1970); unchanged for a stand-in
    Model, a test double, which holds no display names."""
    if not names:
        return names  # the usual case, at no cost
    read = getattr(model, "_names_by_name", None)
    return names if read is None else read(names, kind)


def _row_by_name(model: Any, pset: Any) -> Any:
    """A batch row with each SBML display name of one parameter replaced by
    its name (:meth:`Model._params_by_name`); unchanged for a stand-in Model."""
    if not pset or getattr(model, "_sbml_record", None) is None:
        return pset  # no display names to read
    read = getattr(model, "_params_by_name", None)
    return pset if read is None else read(pset)


def _require_model(model: object) -> None:
    """Refuse what ``Simulator(...)`` was given in place of a :class:`Model`: a
    path or model text, or anything without the engine handle a Model holds.
    A stand-in that has one passes, as a test double of a Model does."""
    if isinstance(model, Simulator):
        raise ArgumentTypeError(
            "Simulator() is given a Simulator: its model is sim.model, so "
            "bngsim.Simulator(sim.model, method=...) runs the same Model another way."
        )
    if isinstance(model, Result):
        raise ArgumentTypeError(
            "Simulator() is given a Result, a run's output: pass the Model that ran it, "
            "bngsim.Simulator(model)."
        )
    source = _foreign_names.model_source(model, lambda load: f"bngsim.Simulator({load})")
    if source is not None:
        what, call = source
        raise ArgumentTypeError(
            f"Simulator() runs a Model, not {what}: build the Model first, {call}."
        )
    if hasattr(model, "_core"):
        return
    raise ArgumentTypeError(
        f"Simulator() runs a bngsim.Model, not a value of type {type(model).__name__}: "
        "bngsim.Simulator(bngsim.Model.load(path))."
    )


# ─── Stop condition implementations ────────────────────────────────


def _species_identifier(name: str) -> str:
    """The spelling a stop-condition expression reads species *name* by: ``(``
    and ``)`` written as ``_``, so ``A()`` reads as ``A__``."""
    return name.replace("(", "_").replace(")", "_")


def _expression_names(tree: ast.Expression) -> tuple[frozenset[str], frozenset[str]]:
    """``(loads, binds)``: every name *tree* loads, and every name it binds itself
    (a comprehension or ``:=`` target, a lambda argument). A name loaded and never
    bound is one the namespace must supply. An attribute (``x.real``) is not a name."""
    loads: set[str] = set()
    binds: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loads if isinstance(node.ctx, ast.Load) else binds).add(node.id)
        elif isinstance(node, ast.arg):
            binds.add(node.arg)
    return frozenset(loads), frozenset(binds)


def _sensitivity_names_arg(keyword: str, names: Any) -> list[str]:
    """``sensitivity_params`` or ``sensitivity_ic`` as a list of names (issue
    #1925), refusing only what no call took on main. ``None``, and any value
    that is false (``""``, ``()``), is no names, as ``names or []`` read it.
    One name given as a string reached the engine's binding as a raw
    ``TypeError`` (``steady_state`` read it as one-letter names), and bytes,
    a 0-d NumPy array and anything that does not iterate failed too: each is
    refused, and so is an entry that is not a string. Anything else that
    iterates (a tuple, a set, a dict's keys, a generator, a NumPy array of
    names, a class with ``__getitem__``) is taken in the order it iterates."""
    if names is None:
        return []
    # An array's truth value is ambiguous (a NumPy array of several names, a
    # pandas Index); an empty one iterates to no names below. A 0-d value (a
    # NumPy scalar such as np.False_) has one, as `x or []` read it.
    if getattr(names, "ndim", 0) == 0:
        try:
            empty = not names
        except (TypeError, ValueError):
            empty = False
        if empty:
            return []
    if isinstance(names, str):
        name = str(names)  # a NumPy string prints as np.str_('k')
        raise ArgumentTypeError(
            f"{keyword} takes a list of names, not the string {name!r}: {keyword}=[{name!r}]",
            details={"argument": keyword, "value": name},
            remedies=[pass_argument(keyword, [name])],
        )
    if getattr(names, "shape", None) == ():  # a 0-d NumPy array, which does not iterate
        raise ArgumentTypeError(
            f"{keyword} takes a list of names, not the 0-d array {names!r}",
            details={"argument": keyword, "value": repr(names)},
        )
    try:
        it = None if isinstance(names, bytes) else iter(names)
    except TypeError:
        it = None
    if it is None:
        raise ArgumentTypeError(
            f"{keyword} takes a list of names, not a {type(names).__name__}",
            details={"argument": keyword, "value": repr(names)},
        )
    out = list(it)
    for name in out:
        if not isinstance(name, str):
            raise ArgumentTypeError(
                f"{keyword} takes names, not {name!r} of type {type(name).__name__}",
                details={"argument": keyword, "value": repr(name)},
            )
    return [str(name) for name in out]


def _xml_path_arg(xml_path: object) -> str:
    """``Simulator(xml_path=...)`` as the ``str`` the network-free cores take.

    A :class:`os.PathLike` is read with :func:`os.fspath`, as the sessions read
    one; ``None`` is "not given", as ``""`` is, so a network-free method still
    answers it with its missing-argument error. Anything else that is then not a
    ``str`` (bytes, a number) is refused here by name rather than by pybind11
    (issue #1924).
    """
    if xml_path is None:
        return ""
    if isinstance(xml_path, os.PathLike):
        xml_path = os.fspath(xml_path)
    if not isinstance(xml_path, str):
        raise UsageError(
            "xml_path must be a str or os.PathLike naming a BNG XML file, "
            f"got {type(xml_path).__name__}: {xml_path!r}",
            code="usage.invalid_argument",
            details={"argument": "xml_path", "type": type(xml_path).__name__},
        )
    return xml_path


def _xml_stop_names(xml_path: str) -> tuple[list[str], list[str], list[str]] | None:
    """The observables, functions and parameters a network-free XML declares, in
    one parse; None when the file cannot be read (issue #1509)."""
    from bngsim._network_free_params import xml_names

    names = xml_names(
        xml_path,
        ("ListOfObservables", "Observable", "name"),
        ("ListOfFunctions", "Function", "id"),
        ("ListOfParameters", "Parameter", "id"),
    )
    if names is None:
        return None
    observables, functions, params = names
    return observables, functions, params


class _StopNames(NamedTuple):
    """What a stop condition can read on a run, and what else the model names."""

    observables: list[str]
    species: list[str]
    functions: list[str]
    params: list[str]
    reads_species: bool

    def readable(self) -> set[str]:
        """The observables, the species' identifier spellings when the run
        reports species, and the time."""
        species = map(_species_identifier, self.species) if self.reads_species else ()
        return {"time", "t", *self.observables, *species}


def _stop_readable_summary(names: _StopNames) -> str:
    obs = names.observables
    shown = ", ".join(obs[:8]) + (f" and {len(obs) - 8} more" if len(obs) > 8 else "")
    if not names.reads_species:
        return f"the observables ({shown or 'none'}) and the time as t or time"
    example = next(
        (s for s in names.species if "(" in s and _species_identifier(s).isidentifier()),
        None,
    )
    species = "a species by its name with ( and ) written as _"
    if example is not None:
        species += f" ({example} as {_species_identifier(example)})"
    return f"the observables ({shown or 'none'}), {species}, and the time as t or time"


def _unreadable_stop_names_message(
    expression: str, unknown: Sequence[str], names: _StopNames
) -> str:
    functions = set(names.functions)
    params = set(names.params)
    species = set(map(_species_identifier, names.species))
    why = []
    for name in unknown:
        if name in functions:  # first: each function also names a parameter slot
            why.append(f"{name} is a function of the model")
        elif name in params:
            why.append(f"{name} is a parameter")
        elif name in species:  # reached only when the run reports no species
            why.append(f"{name} is a species, and a network-free run reports none")
        elif name in _PY_BUILTIN_NAMES:
            why.append(f"{name} is a Python builtin, and a condition is evaluated without them")
        else:
            why.append(f"{name} is not a name the model defines")
    return (
        f"stop condition {expression!r} reads names it cannot: {'; '.join(why)}. A condition "
        f"reads {_stop_readable_summary(names)}"
    )


_PY_BUILTIN_NAMES = frozenset(dir(builtins))

# A stop condition whose expression is one of these is truthy whatever the
# samples hold: "A < 10, B > 5" is a tuple, met at the first sample.
_STOP_CONTAINER_KINDS: dict[type, str] = {
    ast.Tuple: "a tuple",
    ast.List: "a list",
    ast.Set: "a set",
    ast.Dict: "a dict",
}


def _refuse_stop_expression_shape(expression: str, tree: ast.Expression) -> None:
    """Refuse the two shapes that read as a different condition from the one
    written, before any sample (issue #1509)."""
    if any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitXor) for n in ast.walk(tree)):
        raise UsageError(
            f"stop condition {expression!r} uses ^, which Python reads as bitwise XOR, "
            "not as a power: write ** (A_tot**2 < 100), or != between two conditions "
            "for their exclusive or"
        )
    kind = _STOP_CONTAINER_KINDS.get(type(tree.body))
    if kind is not None:
        raise UsageError(
            f"stop condition {expression!r} is {kind}, not one truth value or number: "
            "join conditions with 'and' or 'or'"
        )


def _ended_on_a_stop(result: Any, n_rows: int) -> bool:
    """Whether the engine ended a run of *n_rows* rows on a stop condition
    (issue #2018), from its result (a core result or a :class:`Result`): it
    holds fewer, and no steady state ended it, the only other early end."""
    stats = result.solver_stats
    if isinstance(stats, dict):
        reached = bool(stats.get("steady_state_reached", 0))
    else:
        reached = bool(getattr(stats, "steady_state_reached", False))
    return len(result.time) < n_rows and not reached


def _stop_value_met(value: Any, expression: str, time: np.ndarray, t_idx: int) -> bool:
    """Whether a stop-condition expression's *value* at sample *t_idx* meets it: a
    truth value as itself, a real number where it is > 0 (so NaN never does), as
    the docstring has always said. Anything else is refused, where truthiness read
    a negative number, a tuple or a string as met (issue #1509)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value > 0)
    raise UsageError(
        f"stop condition {expression!r} gives {type(value).__name__} at "
        f"t={float(time[t_idx]):g}, not a truth value or a real number"
    )


# numpy's floating-point errors: the name its error callback gives each, and the
# key np.geterr() keeps its mode under.
_FP_ERROR_KEYS = {
    "divide by zero": "divide",
    "overflow": "over",
    "underflow": "under",
    "invalid value": "invalid",
}
_FpMode = Literal["ignore", "warn", "raise", "call", "print", "log"]


def _routed(mode: _FpMode) -> _FpMode:
    """A mode as a stop condition runs under it: numpy's warning becomes a call."""
    return "call" if mode == "warn" else mode


class _StopArithmeticErrors:
    """The floating-point errors numpy meets in a stop condition's arithmetic,
    told once the condition has stopped running (issue #1556).

    The condition runs with no builtins. On Python 3.13 and later, a warning
    numpy issues inside it looks ``__import__`` up there and raises KeyError,
    so 0/0, x/0 or an overflow at any sample refused the run. Each error numpy
    is set to warn of is sent here instead (as numpy's error callback) and
    :meth:`warn` issues one RuntimeWarning, from outside the condition, naming
    it. An error numpy is set to ignore, print or raise is left to numpy, and
    one it is set to call or log for still goes to the callback or log it had.
    """

    def __init__(self) -> None:
        self._modes = np.geterr()
        self._callback = np.geterrcall()
        self.kinds: list[str] = []

    def errstate(self) -> np.errstate:
        m = self._modes
        return np.errstate(
            call=self,
            divide=_routed(m["divide"]),
            over=_routed(m["over"]),
            under=_routed(m["under"]),
            invalid=_routed(m["invalid"]),
        )

    def __call__(self, kind: str, flag: int) -> None:
        if self._modes.get(_FP_ERROR_KEYS.get(kind, "")) == "call":
            callback = self._callback
            if not callable(callback):
                # As numpy raises with "call" set and no callback given.
                raise NameError(f"python callback specified for {kind} but no function found.")
            callback(kind, flag)
        elif kind not in self.kinds:
            self.kinds.append(kind)

    def write(self, message: str) -> None:
        # numpy's "log" mode writes to the callback; that one was the user's.
        log = getattr(self._callback, "write", None)
        if log is None:
            # As numpy raises with "log" set and nothing to write to.
            what = message.strip().removeprefix("Warning: ")
            raise NameError(f"log specified for {what} but no object with write method found.")
        log(message)

    def warn(self, expression: str) -> None:
        if self.kinds:
            _notices.warn(
                f"{' and '.join(self.kinds)} encountered in stop condition {expression!r}; "
                "each sample is read at the value numpy gives it, where NaN is not met",
                RuntimeWarning,
                code="stop_condition.non_finite",
                stacklevel=_notices.OUTSIDE,
            )


class _StopCondition:
    """Base class for stop conditions."""

    def __init__(self, label: str = "") -> None:
        self.label = label

    def check(self, result: Result, before: int | None = None) -> int | None:
        """Check condition. Returns time index or None; with *before*, an
        index before it or None."""
        raise NotImplementedError

    def record_name(self) -> str:
        """How a run's record names this condition (issue #1703): its label,
        else its expression."""
        return self.label or str(self)


class _ExpressionStopCondition(_StopCondition):
    """Stop condition based on an expression string.

    The expression is evaluated at each time point with the observables, the
    species (by :func:`_species_identifier`) and the time bound. Returns the
    first time index where it is true, or, for a number, > 0.

    Given *names*, it refuses a name the run will not let it read, where a
    condition that raised at every sample used to read as one never met
    (issue #1509).
    """

    def __init__(
        self, expression: str, *, label: str = "", names: _StopNames | None = None
    ) -> None:
        super().__init__(label=label or expression)
        self._expression = expression
        tree = ast.parse(expression, "<stop_condition>", mode="eval")
        _refuse_stop_expression_shape(expression, tree)
        self._tree = tree
        self._code = compile(tree, "<stop_condition>", "eval")
        loads, binds = _expression_names(tree)
        self._binds: frozenset[str] = binds
        # The names the expression loads. Only these are bound at each sample:
        # binding every observable and species there, for a condition that
        # reads one, was paid once per row of a batch (issue #1369). One the
        # expression also binds is still bound, for a load outside that scope.
        self._names: frozenset[str] = loads
        if names is not None:
            unknown = sorted(loads - binds - names.readable())
            if unknown:
                raise UsageError(_unreadable_stop_names_message(expression, unknown, names))

    def check(self, result: Result, before: int | None = None) -> int | None:
        """Evaluate expression at each time point, or at each before *before*:
        the first index it holds at."""
        obs_data = np.asarray(result.observables)
        sp_data = result.species
        time = result.time
        # (block, column, name) for each column the expression reads, in the
        # order the namespace is built, so a sanitized species name that is
        # also an observable's still reads as the species.
        columns = [
            (obs_data, j, name)
            for j, name in enumerate(result.observable_names)
            if name in self._names
        ]
        for j, name in enumerate(result.species_names):
            safe = _species_identifier(name)
            if safe in self._names:
                columns.append((sp_data, j, safe))

        # numpy may not warn from inside the condition (issue #1556): its
        # errors are collected here and told after the last sample read.
        errors = _StopArithmeticErrors()
        met = None
        with errors.errstate():
            for t_idx in range(len(time) if before is None else min(before, len(time))):
                # The globals, so a lambda or comprehension inside the expression
                # sees them too: as locals, only its outermost scope did (#1509).
                ns = {"__builtins__": {}, "time": time[t_idx], "t": time[t_idx]}
                for block, j, name in columns:
                    ns[name] = block[t_idx, j]
                # An error is raised, not logged and skipped: a condition that
                # failed at a sample was read as not met there (issue #1509).
                try:
                    val = eval(self._code, ns)  # noqa: S307
                except Exception as exc:
                    why = f"{type(exc).__name__}: {exc}"
                    if isinstance(exc, KeyError) and exc.args == ("__import__",):
                        # Most often a warning other than numpy's arithmetic,
                        # which 3.13+ cannot deliver from a frame with no builtins.
                        why += (
                            ", which a stop condition does not have; on Python 3.13 "
                            "and later a warning issued inside one needs it"
                        )
                    raise UsageError(
                        f"stop condition {self._expression!r} could not be evaluated at "
                        f"t={float(time[t_idx]):g}: {why}"
                    ) from exc
                if _stop_value_met(val, self._expression, time, t_idx):
                    met = t_idx
                    break
        errors.warn(self._expression)
        return met


class _CallableStopCondition(_StopCondition):
    """Stop condition based on a Python callable.

    The callable receives the full Result and returns True
    if the condition is met.
    """

    def __init__(
        self,
        func: Callable,
        *,
        label: str = "",
    ) -> None:
        super().__init__(label=label or repr(func))
        self._func = func
        self._labeled = bool(label)

    def record_name(self) -> str:
        """The label given, else the callable's qualified name: its ``repr``,
        the label it reports otherwise, holds a memory address, which would
        make two runs of one script record differently (issue #1703)."""
        if self._labeled:
            return self.label
        name = getattr(self._func, "__qualname__", None) or type(self._func).__qualname__
        return f"callable {name}"

    def check(self, result: Result, before: int | None = None) -> int | None:
        """Call the function; if it returns a true value, the last time index.
        Not called where *before* leaves the last index out.

        An exception the callable raises propagates: swallowing it read as "not
        met" for a condition that was never evaluated (issue #1509).
        """
        last = len(result.time) - 1
        if before is not None and before <= last:
            return None
        if self._func(result):
            return last
        return None


def _resolve_ss_mask(mask, model: Model) -> list[int] | None:
    """Normalize a ``steady_state(mask=...)`` argument to the core's selector.

    Issue #74. Two spellings, distinguished by element type so neither can be
    mistaken for the other:

    * a **boolean** array-like of length ``n_species`` — ``True`` keeps the
      species in the convergence test. This is the form
      ``~model.is_pure_sink()`` produces.
    * a **sequence of species names** — the species to keep, in any order.

    Integers are deliberately rejected: ``[0, 1]`` is ambiguous between a
    two-species 0/1 mask and "keep species 0 and 1", and guessing would be a
    silent wrong answer on exactly the kind of long species list where the
    caller cannot eyeball it.

    Returns ``None`` when ``mask`` is ``None``, so the caller leaves the core
    option unset and the BNG2.pl parity criterion applies unchanged.
    """
    if mask is None:
        return None

    names = model.species_names
    ns = len(names)

    arr = np.asarray(mask)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or arr.size != ns:
            raise UsageError(
                f"steady_state(mask=...): a boolean mask must have one entry per "
                f"species, got shape {arr.shape} for a model with {ns} species."
            )
        keep = [1 if v else 0 for v in arr.tolist()]
    elif arr.dtype.kind in "US" or (arr.dtype == object and all(isinstance(x, str) for x in arr)):
        wanted = [str(x) for x in arr.tolist()]
        index = {n: i for i, n in enumerate(names)}
        unknown = [n for n in wanted if n not in index]
        if unknown:
            raise UsageError(
                f"steady_state(mask=...): unknown species name(s) "
                f"{unknown[:5]}{', ...' if len(unknown) > 5 else ''}. Names must "
                f"match Model.species_names exactly.",
                code="species.not_found",
                details={"names": [{"name": n} for n in unknown]},
            )
        keep = [0] * ns
        for n in wanted:
            keep[index[n]] = 1
    else:
        raise ArgumentTypeError(
            "steady_state(mask=...) takes either a boolean array of length "
            f"n_species ({ns}) or a sequence of species names to keep, not "
            f"{arr.dtype!r}. Integer indices are rejected as ambiguous — build a "
            "boolean array instead, e.g. ~model.is_pure_sink()."
        )

    if not any(keep):
        raise UsageError(
            "steady_state(mask=...) excludes every species: there is no subspace "
            "left to solve f(y) = 0 on."
        )
    return keep


def _ss_output_sens_block(core: Any, attr: str) -> np.ndarray:
    """Read a 2-D steady-state output-sensitivity block off a C++ core (GH #12).

    The pybind accessors return a ``(n_rows, n_params)`` array — empty ``(0, 0)``
    when the block was never populated (no sensitivity run), and an older core
    built before the block existed gives the empty block. Read once: ``hasattr``
    runs the property, which builds the block (issue #2210).
    """
    block = getattr(core, attr, None)
    return np.empty((0, 0)) if block is None else np.asarray(block, dtype=np.float64)


def _ar_rule_species_reads(model, targets) -> set[int]:
    """The integrated species the rules of rule targets *targets* read (issue #2034).

    A rule carried as an observable reads its entries' species; one carried as a
    function reads what the core resolved for it at build, through the
    observables, functions and table-function indexes it names and the rates it
    reads (``function_species_reads``, the reads the Jacobian's pattern is built
    from). A rule target among the reads is read through to its own rule, once
    each. Rule targets are not in the result.
    """
    amap = getattr(model, "_ar_report_map", None) or {}
    names = list(model.species_names)
    ar_idx = {i for i, n in enumerate(names) if n in amap}
    core = model._core
    func_reads = core.function_species_reads
    obs_entries: dict[str, list[int]] | None = None
    out: set[int] = set()
    seen: set[int] = set()
    todo = [i for i in targets if i in ar_idx]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        kind, carrier = amap[names[i]][0], amap[names[i]][1]
        if kind == "expression":
            reads = func_reads.get(carrier, [])
        else:
            if obs_entries is None:
                obs_entries = {
                    o["name"]: [int(j) for j, _ in o["entries"]]
                    for o in core.codegen_data()["observables"]
                }
            reads = obs_entries.get(carrier, [])
        for j in reads:
            if j in ar_idx:
                todo.append(j)
            else:
                out.add(j)
    return out


def _mask_with_rule_reads(model, mask_selector):
    """*mask_selector* with each kept rule target's reads kept too (issue #2034).

    A rule target's slot never moves, so a mask that keeps it is read as keeping
    the species its rule reads (:func:`_ar_rule_species_reads`), but for a pure
    sink, which has no steady value to wait for, and a $-fixed species, which has
    no rate. The targets stay as given; the steady-state solve leaves them out
    itself (#247). Returned as given where it keeps no rule target, or the model
    has none.
    """
    amap = getattr(model, "_ar_report_map", None)
    if not amap or mask_selector is None:
        return mask_selector
    names = list(model.species_names)
    kept = [i for i, n in enumerate(names) if n in amap and mask_selector[i]]
    if not kept:
        return mask_selector
    out = list(mask_selector)
    # A write-only accumulator has no steady value (#74), so a rule that reads
    # one cannot be held at rest by it: one the mask leaves out stays out, and
    # mask=~model.is_pure_sink(), which keeps every rule target, adds nothing.
    # A $-fixed species has no rate of its own: kept, it would only add a zero
    # to the residual's average.
    sink = np.asarray(model.is_pure_sink(), dtype=bool)
    fixed = np.asarray(model._core.species_is_fixed, dtype=bool)
    added = []
    for j in _ar_rule_species_reads(model, kept):
        if not sink[j] and not fixed[j] and not out[j]:
            out[j] = 1
            added.append(names[j])
    if added:
        logger.info(
            "steady state: a kept rule target keeps what its rule reads: %s",
            ", ".join(added),
        )
    return out


def _manifold_partition(model, mask):
    """What the starts of issue #524 move, and the laws they move on.

    Returns ``(y0, L, held, in_law)``: the model's live state, its laws'
    coefficients, shape ``(n_laws, n_species)``, the species every start keeps
    at ``y0``, and the species among the rest that a law constrains. A
    ``$``-fixed species is held, and so is one ``mask`` leaves out: the solve
    does not move either as an unknown, so a value drawn for it would change
    the system solved rather than where the solve starts. (A law's dependent
    species, masked or not, is rebuilt from the law as the others move.)
    """
    y0 = np.asarray(model.get_state(), dtype=float)
    ns = y0.size
    cl = model.conservation_laws
    n_laws = int(cl["n_laws"])
    L = (
        np.asarray(cl["coefficients"], dtype=float).reshape(n_laws, ns)
        if n_laws
        else np.zeros((0, ns))
    )
    held = np.asarray(model._core.species_is_fixed, dtype=bool)
    # A kept rule target keeps the species its rule reads (issue #2034), as
    # steady_state() reads the mask: held, they could not move to its root.
    sel = _mask_with_rule_reads(model, _resolve_ss_mask(mask, model))
    if sel is not None:
        held = held | ~np.asarray(sel, dtype=bool)
    in_law = (L != 0).any(axis=0) & ~held
    return y0, L, held, in_law


def _default_sampling_bound(y0, L, reached=()) -> float:
    """``upper``'s default (issue #524): ten times the largest concentration of
    ``y0``, law total there and finite value of ``reached``, or 10 when all are
    0. A floor of 1 put every start of the toggle at 1e-11 of its scale ten
    decades above its roots."""
    reached = np.abs(np.asarray(reached, dtype=float))
    scale = max(
        [
            0.0,
            *np.abs(y0).tolist(),
            *np.abs(L @ y0).tolist(),
            *reached[np.isfinite(reached)].tolist(),
        ]
    )
    return 10.0 * (scale if scale > 0 else 1.0)


def _sample_on_conservation_manifold(model, n, rng, upper, mask, decades=4.0) -> np.ndarray:
    """``n`` starting states on ``model``'s conservation manifold (issue #524).

    Each species a start moves gets a weight ``w = b·10^u``, ``u`` uniform on
    ``[-decades, 0]``. A species in no law takes its weight as its value, ``b``
    being ``upper``. The species in a law move onto the laws together, at the
    totals the model's live state holds (what the solve recomputes them from):
    to ``y = w·exp(Lᵀλ)``, the point of ``{L·y = totals, y > 0}`` nearest the
    weights in relative entropy (:func:`_project_onto_laws`), ``b`` being the
    largest total. That lands on the laws however many members a law has and
    however the laws overlap.

    What it replaced drew each member below its law's total over its coefficient,
    solved the dependents from the rest, and drew again while one came out
    negative. A law of more than a few members almost never came out
    non-negative, so 17 of the 53 tracked ODE nets ran out of draws, among them
    kinetic_proofreading's 9 species. The laws are row-reduced, so a total can be
    a difference and a coefficient negative, and a member of a law whose total
    was not positive was pinned at 0. The totals were the loaded ones, not those
    of a state set since.
    """
    y0, L, held, in_law = _manifold_partition(model, mask)
    ns = y0.size
    moved = ~held
    A, totals, own_scale = _moving_laws(L, in_law, y0)
    if upper is None:
        upper = _default_sampling_bound(y0, L)
    upper_v = np.broadcast_to(np.asarray(upper, dtype=float), (ns,))
    law_scale = max([1.0, *np.abs(totals).tolist()])
    scale = np.where(in_law, law_scale, upper_v)[moved]
    out = np.tile(y0, (n, 1))
    out[:, moved] = scale * 10.0 ** rng.uniform(-decades, 0.0, size=(n, int(moved.sum())))
    if A.shape[0]:
        cols = np.flatnonzero(in_law)
        for row in out:
            y = _project_onto_laws(row[cols], A, totals, own_scale)
            if y is None:
                raise SimulationError(
                    "steady_states(): the conservation laws admit no state with every "
                    f"species positive at the totals this model's state holds ({totals})"
                )
            row[cols] = y
    return out


def _moving_laws(L, in_law, y0):
    """The laws over the species a start moves, ``A·y[in_law] = totals``, at the
    totals the model's state ``y0`` holds (issue #524), and each law's own scale,
    ``|A|·|y0|``: what its total is 0 to the round-off of (issue #1265). A law over
    held species alone constrains nothing a start moves, and is left out."""
    A = L[:, in_law]
    A = A[(A != 0).any(axis=1)]
    y = y0[in_law]
    return A, A @ y, np.abs(A) @ np.abs(y)


def _project_onto_laws(w, A, b, scale=None, max_iter=200):
    """The point of ``{y > 0 : A·y = b}`` nearest ``w`` in relative entropy (issue #524).

    It is ``y = w·exp(Aᵀλ)`` at the minimum of the convex dual
    ``F(λ) = Σ y(λ) − b·λ``, whose gradient is ``A·y − b`` and Hessian
    ``A·diag(y)·Aᵀ``: damped Newton on ``λ``, one entry per law. A total that
    forces its members to zero has no minimum, only an infimum. Where one law
    of non-negative coefficients does it (nfkb has five laws of one member at
    a total of 0) its members are set to 0 first. Where only a combination of
    laws does, the iterates approach it by a factor ``e`` a step and the
    floor below takes them there. ``None`` when no step decreases ``F``: the
    laws admit no positive point.

    Each law is judged on its own scale (issue #1265). A law of non-negative
    coefficients has a positive point exactly when its total is positive, so it
    is pinned only where the total is 0 to the round-off of its own members,
    ``scale`` (``|A|·|y0|``, from :func:`_moving_laws`; ``|b|`` where not given,
    which pins a total of 0 or less). And a law is met to ``1e-12`` of its own
    total, or ``1e-15`` of its own ``scale``, not of the largest law's: beside a
    pool of 1e8, a pool of 1e-5 was pinned to 0, and one of 1e-3 was met only
    to 1e-7.
    """
    b = np.asarray(b, dtype=float)
    scale = np.abs(b) if scale is None else np.asarray(scale, dtype=float)
    out = np.array(w, dtype=float)
    live = np.ones(out.size, dtype=bool)
    rows = np.ones(A.shape[0], dtype=bool)
    while True:
        pin = rows & np.all(A[:, live] >= 0.0, axis=1) & (b <= 1e-12 * scale)
        if not pin.any():
            break
        live &= ~(A[pin] != 0.0).any(axis=0)
        rows &= ~pin & (A[:, live] != 0.0).any(axis=1)
    out[~live] = 0.0
    if not rows.any():
        return out
    A, b, w = A[np.ix_(rows, live)], b[rows], out[live]
    logw = np.log(w)
    lam = np.zeros(A.shape[0])
    y = w
    # Each law's own: its members' scale in the model's state, at least its
    # total, not the start's, whose weights are drawn on the largest law's scale.
    floor = 1e-15 * scale[rows]
    for _ in range(max_iter):
        g = A @ y - b
        if np.all(np.abs(g) <= 1e-12 * np.maximum(np.abs(b), np.abs(A) @ y) + floor):
            out[live] = y
            return out
        # Jacobi-scaled: a law whose members are heading for 0 has a Hessian
        # row 1e15 below the rest, and an unscaled least-squares solve drops it.
        H = (A * y) @ A.T
        s = 1.0 / np.sqrt(np.maximum(np.diag(H), 1e-300))
        d = s * np.linalg.lstsq(H * np.outer(s, s), -s * g, rcond=None)[0]
        f, slope, t = y.sum() - b @ lam, g @ d, 1.0
        # Near the minimum the decrease a step earns is below F's round-off, so
        # a step that stays within that is taken: the gradient decides when to stop.
        slack = 1e-13 * (y.sum() + abs(b @ lam))
        while t > 1e-12:
            z = logw + A.T @ (lam + t * d)
            if z.max() < 700.0:
                y_t = np.exp(z)
                if y_t.sum() - b @ (lam + t * d) <= f + 1e-4 * t * slope + slack:
                    break
            t *= 0.5
        else:
            return None
        lam, y = lam + t * d, y_t
    return None


class SteadyStates:
    """The distinct steady states :meth:`Simulator.steady_states` found (issue #524).

    One row per distinct root, in the order first reached.

    Attributes
    ----------
    states : ndarray, shape ``(n_roots, n_species)``
        Each root's concentrations, ordered like ``species_names``: the start
        that reached it with the smallest residual, the extra start from
        :meth:`Simulator.steady_state`'s root among them.
    stability : list[str]
        ``"stable"``, ``"unstable"`` or ``"undetermined"`` per root, from the
        stability certificate.
    eigenvalues : list[ndarray]
        The reduced Jacobian's spectrum at each root (empty where the
        certificate did not compute it).
    multiplicity : ndarray of int
        How many starts reached each root: a rough measure of its basin. The
        root of :meth:`Simulator.steady_state`, solved as one more start, is
        no draw and counts for nothing, so a root only it reached reads 0
        (issue #1189).
    basins : ndarray of int, shape ``(n_starts,)``
        Root index per start, -1 where the solve did not converge.
    residuals : ndarray
        ``||f||_2 / n`` at each root.
    n_failed : int
        Starts whose solve did not converge.
    species_names : list[str]
    """

    __slots__ = (
        "states",
        "stability",
        "eigenvalues",
        "multiplicity",
        "basins",
        "residuals",
        "n_failed",
        "species_names",
    )
    states: np.ndarray
    stability: list[str]
    eigenvalues: list[np.ndarray]
    multiplicity: np.ndarray
    basins: np.ndarray
    residuals: np.ndarray
    n_failed: int
    species_names: list[str]

    #: What a solve leaves in a species it places at a root, as a share of the
    #: scale that species is computed against: its smallest law's for a law
    #: member, and for every species the largest value it takes at any
    #: converged start (a root at 0 is reached at 0 or a hair beside it:
    #: -5.9e-24 on #1001's cubic at a nanomolar scale).
    ROUNDOFF: float = 1e-9

    @classmethod
    def cluster(
        cls,
        results,
        species_names,
        *,
        dedupe_rtol: float,
        atol: float | np.ndarray | None = None,
        laws=None,
        scale: float = 0.0,
    ):
        """Group converged ``results`` into distinct roots.

        Two results are one root when every species agrees to ``dedupe_rtol``
        of the larger magnitude, or to an absolute floor in concentration.
        ``atol`` is that floor, a scalar or one value per species. ``None``
        derives it per species as the larger of two terms: ``ROUNDOFF`` of
        the largest value the species takes in any converged result, the
        round-off a solve leaves in it at a root where it is zero; or double
        precision's resolution (ε) beside the largest magnitude the solves
        saw, the larger of ``scale`` and the largest value any result holds.
        ``scale`` is the largest magnitude of the starts, 0 to read it from
        the results alone. The second term is for a species at 0 at every
        root, where the first is round-off itself: where every species is at
        0 at every root, the results hold nothing else, and without ``scale``
        a model whose only root is 0 came back as 108 roots. The first is the
        species' own scale, not the model's: a switch in a pool of 1e-3
        beside a pool of 1e8 (#1265) is told apart at its own 1e-3. And it is a
        distance in concentration, not the solve's residual tolerance:
        :meth:`Simulator.steady_states` once passed its ``tol``, and at
        ``1e-9`` in molar units it grouped the 0.2 nM and 0.5 nM roots of a
        nanomolar switch as one (issue #1518).

        ``laws``, shape ``(n_laws, n_species)``: a species in a conservation
        law is told apart only to ``ROUNDOFF`` of the smallest of its laws'
        scales, ``Σ_j |L_kj·y_j|``, the round-off a solve leaves in it.
        egfr_path's EGF, 5e-8 in a law over 1.8e5, came back from 40 starts at
        34 values, and each counted as a root of its own. The floor is not
        ``dedupe_rtol``'s: at ``1e-6`` of a pool of ``1e8`` it merged the
        toggle's saddle into an attractor. It still matters beside the floor
        above: a member far below its law's total, as EGF is, carries the
        law's round-off rather than its own, and a coefficient above 1
        multiplies it.

        A result joins a root by agreeing with the first result that reached
        it. The state reported is the member with the smallest residual, and
        comparing with that instead made the grouping depend on the order of
        the residuals.
        """
        L = np.zeros((0, len(species_names))) if laws is None else np.abs(laws)
        member = L != 0
        if atol is None:
            found = [
                np.abs(np.asarray(r.concentrations, dtype=float)) for r in results if r.converged
            ]
            if found:
                own = np.max(found, axis=0)
                largest = max(float(own.max()), scale)
                atol = np.maximum(cls.ROUNDOFF * own, np.finfo(float).eps * largest)
            else:
                atol = 0.0

        def same(y, rep):
            mag = np.maximum(np.abs(y), np.abs(rep))
            floor = np.where(member, (L @ mag)[:, None], np.inf).min(axis=0, initial=np.inf)
            floor = np.where(np.isfinite(floor), cls.ROUNDOFF * floor, 0.0)
            return np.all(np.abs(y - rep) <= dedupe_rtol * mag + floor + atol)

        firsts: list[np.ndarray] = []
        reps: list[np.ndarray] = []
        stab: list[str] = []
        eig: list[np.ndarray] = []
        res: list[float] = []
        mult: list[int] = []
        basins = np.full(len(results), -1, dtype=int)
        for j, r in enumerate(results):
            if not r.converged:
                continue
            y = np.asarray(r.concentrations, dtype=float)
            for k, first in enumerate(firsts):
                if same(y, first):
                    basins[j] = k
                    mult[k] += 1
                    if r.residual < res[k]:
                        reps[k], res[k] = y, float(r.residual)
                        stab[k] = r.root_stability or "undetermined"
                        eig[k] = np.asarray(r.eigenvalues)
                    break
            else:
                basins[j] = len(reps)
                firsts.append(y)
                reps.append(y)
                stab.append(r.root_stability or "undetermined")
                eig.append(np.asarray(r.eigenvalues))
                res.append(float(r.residual))
                mult.append(1)
        out = cls.__new__(cls)
        out.states = np.array(reps).reshape(len(reps), len(species_names))
        out.stability = stab
        out.eigenvalues = eig
        out.multiplicity = np.array(mult, dtype=int)
        out.basins = basins
        out.residuals = np.array(res)
        out.n_failed = int(np.sum(basins < 0))
        out.species_names = list(species_names)
        return out

    def __len__(self) -> int:
        return self.states.shape[0]

    def __repr__(self) -> str:
        kinds = ", ".join(
            f"{s}×{m}" for s, m in zip(self.stability, self.multiplicity, strict=False)
        )
        return (
            f"SteadyStates({len(self)} distinct root(s) from {self.basins.size} starts, "
            f"{self.n_failed} failed: {kinds})"
        )


class SteadyStateResult:
    """Result of a steady-state computation.

    Attributes
    ----------
    concentrations : ndarray
        Species concentrations at steady state, shape ``(n_species,)``.
    species_names : list[str]
        Species names.
    residual : float
        ``max|f(y)|`` at convergence.
    newton_distance : float
        The Newton step from the state returned to the root, in each
        species' own tolerance, which under ``criterion="scaled"`` decided
        where the solve stopped (issue #1001); at most 1 is within it. NaN
        under ``criterion="residual"``, which does not take the step, and
        above 512 unknowns; ``inf`` where the Jacobian is singular at a state
        that is not a root, or a differenced one straddles a jump.
    continued_run_distance : float
        The run test of ``criterion="scaled"``: the largest move of a
        measured species, over its tolerance, across the run taken on from
        the state returned; at most 1 passes (issue #1001). The run holds
        no species coarser than :meth:`Simulator.run` would from the solve's
        start, given the same scalar ``atol``, nor one the state holds below
        zero coarser than it would from the state (issue #1895). Where the
        state holds a measured concentration below zero, by no more than a
        state may, and putting it at 0 moves a rate, this is the larger of
        that run's move and how much further from the state than it started
        a run from the state with it at 0 takes a species, each over its
        tolerance. ``inf`` where the run could not be taken to its time; NaN where none
        was taken (under ``"residual"``, where the parity test already
        refused, and for a burst-free Newton solve). Where the march ran
        away from the state returned (issue #2207), the solve is not
        converged, and where that state passes the residual test this is the
        march's own move from it.
    criterion : str
        The test ``converged`` was decided by, ``"scaled"`` or ``"residual"``.
    method_used : str
        ``"integration"`` or ``"newton"``.
    converged : bool
        Whether steady state was found.
    n_steps : int
        Number of solver steps.
    n_rhs_evals : int
        Number of RHS evaluations.
    n_state_switch_roots : int
        The crossings of a rate-law condition over model state (or of an
        SBML model's discontinuity trigger) the march stopped at, so a window
        the approach passes through is integrated over (issue #904). It
        restarts on each one up to 1000; the 1001st, where it stops rooting
        them, is counted too.
    state_switch_roots_dropped : bool
        Whether the march stopped rooting those conditions after 1000
        crossings, as a state that slides along its threshold makes, and
        marched over the switch from there as it did before #904. If that
        march ends further from a steady state than where it stopped
        rooting, the state there is returned.
    n_residual_species : int
        How many species entered ``||f||_2 / n`` — ``n_species`` unless
        ``steady_state(mask=...)`` restricted it (issue #74). Assert on this
        rather than inferring from a residual that moved.
    excluded_species : list[int]
        0-based indices the mask excluded, ascending; empty without a mask.
        The concentrations of these are returned but are not measured by the
        convergence test, and the ``sensitivity`` rows are NaN. Those a
        kept species reads are asked to be at rest where a Newton root, the
        start or a ``"residual"`` stop is taken (see ``steady_state``'s
        ``mask``).
    unconverged_pure_sinks : list[str]
        On a *failed* solve, the write-only accumulator species that were in the
        convergence test and are carrying flux at the returned state — the
        structural reason the residual has a floor (issue #74). Empty otherwise,
        including on every converged solve. See :meth:`Model.pure_sink_species`.
    root_stability : str
        Whether the system can rest on the returned root (issue #78), from the
        eigenvalues of the Jacobian restricted to the species the Newton polish
        solved for: ``"stable"`` (every eigenvalue in the closed left half-plane),
        ``"undetermined"`` (the certificate declined — more than 512 unknowns,
        or a Jacobian whose spectrum it could not compute), or ``"unstable"``.
        At a root where a rate law changes branch, as ``abs(S)`` or
        ``sqrt(S*S)`` does at S = 0, the Jacobian differs between the two sides
        of the change, and each side a state can step to is read (a species at
        0 cannot step below it). Where one species crosses the change, the root
        is ``"unstable"`` where either side is; where more than one does
        (``min(A, B)`` at A = B), only where both are. It is ``"stable"`` where
        both sides are, and ``"undetermined"`` otherwise (issue #2279).
        ``""`` when the result came from integration, which needs no certificate:
        a trajectory cannot come to rest on an unstable equilibrium. (A polish
        can put the state on one, which a run from it then does not leave, so
        a polish of such a state is kept only where the certificate does not
        call its root unstable, issue #2198.) ``""`` too
        from a burst-free solve told to skip it
        (``steady_state_batch(newton_burst=False, certify=False)``, issue #1191).
        ``"unstable"`` is returned only when the *initial condition itself* was
        that root; a polish that lands on one is discarded instead.
    n_unstable_roots_rejected : int
        How many candidate Newton roots this solve discarded as unstable (issue
        #78). Non-zero means the polish landed on a saddle the trajectory was
        merely passing near — on a bistable model the seed-stability guard cannot
        catch that, because near a separatrix the trajectory slows down and two
        successively tighter bursts hand Newton the same seed. Explains a
        ``method_used`` of ``"integration"`` from a ``method="newton"`` solve.
        It counts, too, a polish of an integration result, by either method,
        that would have put the state on an unstable root (issue #2198).
    eigenvalues : ndarray, complex128
        The spectrum :attr:`root_stability` was read off (issue #523): the
        eigenvalues of the Jacobian restricted to the species the Newton polish
        solved for, sorted by descending real part, a conjugate pair adjacent
        with its ``+imaginary`` member first. One per *unknown* — ``n_species``
        less one per conservation law, the masked species and the ``$``-fixed
        ones (issue #2198) — so the full system's spectrum is this plus one
        zero per conservation law and per fixed species. Filled
        whenever the certificate computed a spectrum, whatever it concluded;
        empty (shape ``(0,)``) when it did not: an integration result, or a
        root it declined on before the eigensolver — more than 512 unknowns, a
        solver failure — which is every ``"undetermined"`` except an all-zero
        spectrum, reported as-is. At a change of branch whose two sides differ
        (see :attr:`root_stability`) it is the spectrum of the side the verdict
        was read from: the side that is unstable, or of two that agree, the
        one whose largest real part is the larger; and empty where the verdict
        is ``"undetermined"``. Compare against
        ``numpy.linalg.eigvals(model.jacobian(ss.concentrations))`` to see the
        zeros the restriction removes.
    sensitivity : ndarray or None
        Species ``dY_ss/dp`` matrix, shape ``(n_species, n_params)``. ``None``
        if no sensitivity was requested.
    rhs_backend : str
        Which RHS actually evaluated ``f(y)``: ``"exprtk"`` (interpreted),
        ``"codegen-so"`` (compiled + ``dlopen``'d), or ``"codegen-jit"``
        (in-process MIR). Issue #63 — before it, a steady-state solve ignored
        the Simulator's codegen artifact, so this was always effectively
        ``"exprtk"`` no matter what :attr:`Simulator.codegen_backend` reported.
    solver_jacobian_source : str
        Which Newton matrix the *solver tiers* factored (issue #127):
        ``"codegen"`` (the compiled analytical Jacobian), ``"analytical"`` (the
        interpreted fill), or ``"finite-difference"`` (CVODE's and KINSOL's own
        difference quotients, one RHS evaluation per unknown per Jacobian setup).
        Reported on every solve, and it covers both tiers — the CVODE march and
        the KINSOL polish take the same gate, so they cannot disagree. Before
        #127 neither installed a callback and this was always the difference
        quotient, on models whose closed form was already loaded.
    solver_jacobian_retried : bool
        Whether the closed-form Jacobian had to be *called off*: CVODE gave up on
        the march with it installed, and the solve was retried on difference
        quotients (issue #127, the steady-state half of GH #176). The usual cause
        is a rate law that is discontinuous in a state variable, whose exact
        derivative omits the jump. The returned answer is the retry's, so
        ``solver_jacobian_source`` reads ``"finite-difference"`` alongside this.
        Only ``jacobian="auto"`` retries; ``"analytical"`` surfaces the failure.
    atol_retried : bool
        Whether this is a second solve's answer (issue #2441): the solve at
        the default absolute tolerances, a scalar ``atol`` read as a ceiling
        per species, ended on a failure of the integrator, and one that holds
        a species that starts at 0 no finer than machine epsilon of the
        largest species converged, at a state no eigenvalue of the Jacobian
        leaves within ``max_time``. That floor is then the run test's too, and
        ``n_steps`` and ``n_rhs_evals`` count both solves, as they do where a
        second solve was made and the first one's result is the one returned.
        A solve that ran to ``max_time`` unsettled is not made again, and a
        vector, ``"auto"``, a tracking tolerance or an :class:`ExactAtol` is
        solved once, as given.
    linear_solver : str
        Which direct linear solver the CVODE **march** factored its Newton matrix
        with (issue #128): ``"klu"`` (sparse CSC), ``"dense"`` (the built-in dense
        LU) or ``"lapack-dense"`` (the GH #84 BLAS factor). Chosen by the same
        size/density/force-flag rule :meth:`Simulator.run` uses, so the two agree
        on a model. Before #128 the steady-state paths had no sparse route and
        this was always dense — 1.9x to 3.1x of wall clock on the 1000+ species
        corpus models, for the same answer. The KINSOL polish and the
        ``dY_ss/dp`` solve factor a *reduced* matrix and are always dense; this
        field does not describe them.
    klu_ordering : str
        The ordering that march's KLU factors in (issue #2306): ``"amd"``,
        ``"colamd"`` or ``"natural"``. Read off the rule the march sets it by,
        as ``linear_solver`` is read off the routing's: the Simulator's
        ``klu_ordering=``, else ``BNGSIM_KLU_ORDERING``, else AMD. ``""`` where
        ``linear_solver`` is not ``"klu"``.
    sens_jacobian_source, sens_dfdp_source : str
        How each factor of ``dY_ss/dp = -J⁻¹·(∂f/∂p)`` was built.
        ``sens_jacobian_source`` is ``"codegen"`` (compiled analytical Jacobian),
        ``"analytical"`` (interpreted analytical),
        ``"automatic-differentiation"`` (exact, by dual numbers through the
        interpreter, where there is no closed form or ``jacobian="fd"`` asked
        for none; issue #1330), or ``"finite-difference"`` (a model the dual
        evaluation cannot follow: a ring of functions that read each other,
        ``rateOf``); ``sens_dfdp_source`` is ``"codegen"``,
        ``"automatic-differentiation"`` or ``"finite-difference"``. Both are
        ``""`` when no sensitivity was requested. Issue #63 — both factors were
        unconditionally finite-differenced before it, and the result gave no
        way to tell.
    sens_output_source : str
        What answered the expression block ``d(func)/dp`` (issues #75, #1002,
        #1330): ``"codegen"`` (the compiled ``bngsim_codegen_output_sens``
        chain rule, the same evaluator a CVODES forward-sensitivity ``run()``
        uses, for every function), ``"automatic-differentiation"`` (dual
        numbers through the interpreter, for every function: those the chain
        rule declines, or every one of a model with none),
        ``"codegen+automatic-differentiation"`` (every function, by the two),
        ``"partial"`` (some), or ``"none"`` (not one). A row that has no
        answer is ``NaN``, and :meth:`output_sensitivities` refuses it by name,
        with the reason: a function's partials are not differenced at a steady
        state (issue #1002). ``""`` when no sensitivity was requested or the
        model has no global functions. The *observable* block is an exact
        linear projection either way and is not covered by this field.
    sens_jacobian_rcond : float
        ``min|U_jj| / max|U_jj|`` from the LU of the (reduced) Jacobian that was
        inverted — how close to singular the sensitivity system was.
        ``dY_ss/dp`` exists only when that Jacobian has full rank; a steady state
        that is a *continuum* rather than an isolated point makes it
        rank-deficient. Well-posed corpus models measure 1e-4 to 1e-1;
        rank-deficient ones 1e-12 to 1e-9. ``0.0`` when no sensitivity was
        requested. It depends on the units of the species and is not what
        decides whether the columns are returned: the ``sens_root_*``
        measures are (issue #995), and a result that carries sensitivities has
        passed them.
    sens_root_determinant_ratio : float
        The determinant of the system ``dY_ss/dp`` is solved on at the state
        one Newton step on, over the one at the returned state (issue #995). 1,
        to the accuracy of the solve, at an isolated root; next to nothing
        where the Jacobian is singular at the steady state, a continuum of
        steady states; 1/2 at a double root; negative or large where
        the returned state is far from its root or a rate law is discontinuous
        between the two. ``steady_state`` raises outside 0.6 to 1.67. ``1.0``
        when no sensitivity was requested.
    sens_root_pivot_share : float
        The least a pivot of that system's factorization is of the terms it
        was computed from: 1 for a pivot nothing cancelled into, 1e-16 for one
        that is what rounding left of a zero, where the Jacobian is singular
        whatever the state. Read at the state the solver stopped at, as the
        condition number is. ``steady_state`` raises below 1e-13. ``1.0`` when
        no sensitivity was requested.
    sens_root_condition : float
        The componentwise condition number of that system, the Perron root of
        ``|A⁻¹|·|A|``: how many times a relative error in each entry of the
        Jacobian is magnified in the columns. The same in any units.
        ``steady_state`` raises above 1e13. ``1.0`` when no sensitivity was
        requested.
    sens_root_column_shift : float
        The largest move of a column of ``dY_ss/dp`` when it is solved again a
        Newton step on, as a fraction of the column's largest entry at the
        two states and of no less than ``1e-3/|p|``, each entry over its
        species' scale (``sens_species_scale``): how far the columns are from
        those of the root. Where a column moves by more than 0.01 of itself
        the solve steps the state on, up to ten times, and this is the move at
        the last step; ``steady_state`` raises where it is still above 0.01.
        Where the state stays and a column moves, what moved it is the
        rounding of its solve, and the column is refined where it is (issue
        #2434). ``0.0`` when no sensitivity was requested.
    sens_root_state_shift : float
    sens_root_state_species : str or None
        The largest move of a species under that Newton step, over its scale,
        and the species. A state that moves by more than 0.01 is stepped on as
        one whose columns move is, and ``steady_state`` raises where it still
        does after ten steps.
    sens_root_newton_steps : int
        The Newton steps the returned state and columns are from the state
        the solver stopped at: 0 where the state did not move, and is the
        solver's own. Otherwise ``concentrations``, ``residual``
        and the sensitivities are those of the stepped state, which is nearer
        the root: ``tol`` bounds the residual and not the distance to it, and a
        model whose concentrations are small passes it a long way off.
        ``steady_state`` raises where a state that was stepped to is more than
        1% in any species from where the run that is taken on ends.
    sens_root_hold_shift, sens_root_hold_drift : float
        A run is taken on for ``max_time`` from the state the solver stopped
        at, with every concentration moved by up to a millionth of itself (a
        species that is at nothing is not moved). ``sens_root_hold_shift``
        is the largest move of a column when it is solved again where that
        run ends, measured as the column shift is, and ``steady_state`` raises
        above 0.01, or where the run could not be made (not a number): the
        state is one a run is passing, or a root the system leaves.
        ``sens_root_hold_drift`` is the largest move of a species over the
        run, against what its entries are taken over there: the larger of its
        two values, or for a species at a zero what stands beside it. ``0.0``
        when no sensitivity was requested.
    sens_root_hold_steps : int
    sens_root_hold_time : float
        The steps that run took and the time it reached. The run has
        ``max_steps`` steps, and ``steady_state`` raises where they are used up
        short of ``max_time``: the run was not seen to stay.
    sens_root_growth_rate, sens_root_spectral_radius : float
        The largest real part among the eigenvalues of that system at the
        returned state, and the largest eigenvalue in size, for systems of up
        to 512 unknowns (above that, those of the species the state has at a
        zero). A species that is at nothing is among them, with what it would
        do if there were any, also where nothing makes it. ``steady_state``
        raises where the first, times
        ``max_time``, is above 0.01: a state beside this one is more than 1%
        further off after a run of that length. Not a number, and ``0.0``,
        where the eigenvalues were not taken and when no sensitivity was
        requested.
    sens_root_relaxation : float
        The most of a column of ``dY_ss/dp`` that a run of ``max_time`` would
        leave unestablished, as a fraction of the column's largest entry: the
        bound ``A⁻¹·column / max_time`` where that is under 1e-3, and what
        eight implicit steps of ``max_time/8`` leave of the column where it is
        not. ``steady_state`` raises above 0.01. ``0.0`` when no sensitivity
        was requested.
    sens_species_scale : numpy.ndarray
        What an entry for each species is small against: its own
        concentration, the larger of the returned one and the corrected one. A
        species at a zero has none. It is one the corrected state has at
        nothing and that nothing left there makes (its rate is zero with every
        such species set to zero, and it does not grow from next to nothing),
        and it is taken over where it has been, its
        starting value among them, and the largest such among the species the
        Jacobian couples it to, no more than a conserved total it belongs to
        allows. A species that is small and has a steady value, 1e-12 beside
        another at 1, keeps its own. Empty when no sensitivity was requested.
    sens_mask_held_species, sens_mask_reader_species : str or None
        A species ``mask=`` left out that is held where the solve left it, and
        a kept species whose rate reads it. ``steady_state`` raises where
        there is one: the columns are not those of the steady state then.
    sens_root_determinant_species, sens_root_pivot_species : str or None
    sens_root_condition_species, sens_root_hold_species : str or None
        The species each of those points at: for the determinant, the one
        whose pivot moved furthest.
    sens_root_column_param, sens_root_hold_param : str or None
    sens_root_relaxation_param : str or None
        The parameter whose column each of those is read at.
    sens_fd_own_step_species : list of str
        Where ``sens_jacobian_source`` is ``"finite-difference"``: the species
        far below the state's scale whose columns of the Jacobian were taken
        again at their own step, for the columns to be solved a second time
        with (issue #1002). Empty where there is none, or the Jacobian is in
        closed form.
    sens_fd_half_step_species : list of str
        The same for the columns taken again whole at half the floored step,
        for a third solve: those of the species far below the state's scale,
        and of species at 0. A secant across the step moves with it and a
        slope does not, also in a row that a much larger species is in, which
        the own step cannot read.
    sens_fd_disagree_species, sens_fd_disagree_param : str or None
    sens_fd_floored, sens_fd_own_step, sens_fd_half_step : float
        The entry of ``dY_ss/dp`` furthest from the floored answer, by more
        than 1e-4 of itself (1e-10 of its column's largest, at least), and its
        three values: the one
        with every species stepped against the state's scale, which is what
        ``sensitivity`` holds, the one with those species at their own step,
        and the one with them at half the floored step (each the floored one
        where that matrix has no column taken). ``steady_state`` raises where
        there is one. None where they agree.
    sens_tie_species, sens_tie_param : str or None
    sens_tie_value, sens_tie_above, sens_tie_below : float
        Where the Jacobian or ``∂f/∂p`` was taken by dual numbers
        (``"automatic-differentiation"``) and the steady state sits where a
        rate law changes branch — ``if(X > c, ...)`` at X = c, ``abs(X)`` or
        ``max(X, 0)`` at X = 0, a step of ``floor()`` — so that the derivative
        of the branch it is on is one of two one-sided ones: the entry of
        ``dY_ss/dp`` furthest apart when the columns are solved with the
        matrices from the two sides, by more than 1e-8 of itself (1e-10 of its
        column's largest, at least), its value in ``sensitivity`` and its
        values from above and below (issue #1330). ``steady_state`` raises
        where there is one: the steady state has no derivative there. None
        where the side does not matter.
    sens_tie_jump : bool
        Whether that entry was refused because a rate law's value jumps along
        its species there and the parameter moves the species, so that the
        steady state crosses the jump (the two sides may agree then).
    sens_held_species : str or None
        Where the state is held on a jump in a rate law's value within the
        solver's tolerance of it, with no root of its branch beside it: a
        Newton step to that branch's root changed some law's branch and left a
        larger residual than it started from. The species whose residual the
        step left largest (issue #1330); ``steady_state`` raises where there
        is one. None where the step changed no branch or took the residual
        down.
    sens_held_before, sens_held_after : float
        The largest residual before and after that step, each over its
        species' terms (at least 1e-9 of the largest species').

    Notes
    -----
    When ``sensitivity_params`` is passed to :meth:`Simulator.steady_state`, the
    result also carries the **observable-** and **expression-level** steady-state
    forward sensitivities (GH #12): read them by name with
    :meth:`output_sensitivities`, mirroring :meth:`bngsim.Result.output_sensitivities`
    on a CVODE run. These are the chain-rule projection of the species
    ``dY_ss/dp`` onto the model's observables and global functions, so a gradient
    consumer gets ``∂(observable)/∂θ`` directly without re-deriving the output
    Jacobian.

    Examples
    --------
    >>> ss = sim.steady_state()
    >>> ss.converged
    True
    >>> ss["A"]  # species A at steady state
    50.0
    >>> ss.concentrations
    array([50., 25., ...])
    >>> ss = sim.steady_state(sensitivity_params=["k_deg"])
    >>> ss.output_sensitivities(["observable:Stot"])  # (n_sel, n_params)
    array([[-1.25]])
    """

    __slots__ = (
        "_concentrations",
        "_species_names",
        "_name_to_idx",
        "residual",
        "newton_distance",
        "continued_run_distance",
        "criterion",
        "method_used",
        "converged",
        "n_steps",
        "n_rhs_evals",
        "n_state_switch_roots",
        "state_switch_roots_dropped",
        "n_residual_species",
        "excluded_species",
        "unconverged_pure_sinks",
        "root_stability",
        "n_unstable_roots_rejected",
        "eigenvalues",
        "rhs_backend",
        "solver_jacobian_source",
        "solver_jacobian_retried",
        "atol_retried",
        "linear_solver",
        "klu_ordering",
        "sens_jacobian_source",
        "sens_dfdp_source",
        "sens_output_source",
        "sens_jacobian_rcond",
        "sens_root_determinant_ratio",
        "sens_root_pivot_share",
        "sens_root_condition",
        "sens_root_column_shift",
        "sens_root_relaxation",
        "sens_root_hold_drift",
        "sens_root_hold_shift",
        "sens_root_hold_steps",
        "sens_species_scale",
        "sens_root_hold_time",
        "sens_root_newton_steps",
        "sens_root_state_shift",
        "sens_root_state_species",
        "sens_root_growth_rate",
        "sens_root_spectral_radius",
        "sens_root_determinant_species",
        "sens_root_pivot_species",
        "sens_root_condition_species",
        "sens_root_column_param",
        "sens_root_relaxation_param",
        "sens_root_hold_species",
        "sens_root_hold_param",
        "sens_mask_held_species",
        "sens_mask_reader_species",
        "sens_fd_own_step_species",
        "sens_fd_half_step_species",
        "sens_fd_disagree_species",
        "sens_fd_disagree_param",
        "sens_fd_floored",
        "sens_fd_own_step",
        "sens_fd_half_step",
        "sens_tie_species",
        "sens_tie_param",
        "sens_tie_value",
        "sens_tie_above",
        "sens_tie_below",
        "sens_tie_jump",
        "sens_held_species",
        "sens_held_before",
        "sens_held_after",
        "_sensitivity",
        "_sens_param_names",
        "_observable_names",
        "_expression_names",
        "_observable_sensitivity",
        "_expression_sensitivity",
        "_expression_sens_missing",
        "_expression_sens_tied",
        "_expression_sens_unsupported",
        "_sens_output_evaluated",
        "_observable_values",
        "_expression_values",
        "_rule_target_species",
        "_rule_target_expressions",
        "_expressions_reading_clock",
    )

    def __init__(self, core) -> None:
        import numpy as np

        self._concentrations = np.array(core.concentrations, dtype=np.float64)
        self._species_names = list(core.species_names)
        self._name_to_idx = {n: i for i, n in enumerate(self._species_names)}
        self.residual = core.residual
        # Issue #1001 — the Newton step from the state returned to the root, in
        # each species' tolerance (at most 1 is within it; NaN where it was not
        # taken, as under "residual"), and the test `converged` was decided by.
        self.newton_distance = getattr(core, "newton_distance", float("nan"))
        self.continued_run_distance = getattr(core, "continued_run_distance", float("nan"))
        self.criterion = getattr(core, "criterion", "residual")
        self.method_used = core.method_used
        self.converged = core.converged
        self.n_steps = core.n_steps
        self.n_rhs_evals = core.n_rhs_evals
        self.n_state_switch_roots = getattr(core, "n_state_switch_roots", 0)
        self.state_switch_roots_dropped = getattr(core, "state_switch_roots_dropped", False)
        # Issue #74 — what the convergence test covered, and why it failed.
        self.n_residual_species = getattr(core, "n_residual_species", len(self._species_names))
        self.excluded_species = list(getattr(core, "excluded_species", []))
        # The assignment-rule targets among them, which the solve leaves out by
        # itself (GH #247); Simulator._apply_ss_ar_sensitivity_map fills it in,
        # and the expression each one's rule is, where it is one.
        self._rule_target_species: list[int] = []
        self._rule_target_expressions: dict[str, str] = {}
        # Issue #1002 — why the compiled chain rule has no derivative for a
        # function, by name, where it has none; Simulator._note_ss_unsupported
        # fills it in.
        self._expression_sens_unsupported: dict[str, str] = {}
        self.unconverged_pure_sinks = list(getattr(core, "unconverged_pure_sinks", []))
        # Issue #78 — the linear-stability verdict on a Newton root, and how many
        # candidate roots were thrown out for failing it.
        self.root_stability = getattr(core, "root_stability", "")
        self.n_unstable_roots_rejected = getattr(core, "n_unstable_roots_rejected", 0)
        # Issue #523 — the spectrum the certificate read the verdict off; empty
        # when it computed none (an integration result, or a declined root).
        self.eigenvalues = np.asarray(getattr(core, "eigenvalues", []), dtype=np.complex128)
        # Issue #63 — which numerical path ran. getattr-guarded like the GH #12
        # blocks below so an older core stays loadable.
        self.rhs_backend = getattr(core, "rhs_backend", "exprtk")
        # Issue #127 — which Jacobian the march and the polish factored. An
        # older core installed neither callback, hence the default.
        self.solver_jacobian_source = getattr(core, "solver_jacobian_source", "finite-difference")
        self.solver_jacobian_retried = bool(getattr(core, "solver_jacobian_retried", False))
        # Set by the Simulator (_count_second_solve): whether a second solve's
        # tolerances gave this.
        self.atol_retried = False
        # Issue #128 — which direct linear solver the march factored with. An
        # older core had no sparse route at all, hence the default.
        self.linear_solver = getattr(core, "linear_solver", "dense")
        # Issue #2306: the ordering that march's KLU factored in, "" otherwise.
        self.klu_ordering = getattr(core, "klu_ordering", "")
        self.sens_jacobian_source = getattr(core, "sens_jacobian_source", "")
        self.sens_dfdp_source = getattr(core, "sens_dfdp_source", "")
        # Issues #75, #1002 — how much of d(func)/dp the compiled chain rule
        # answered: "codegen" (all), "partial", or "none"; the rest are NaN.
        self.sens_output_source = getattr(core, "sens_output_source", "")
        self._sens_output_evaluated = bool(getattr(core, "sens_output_evaluated", True))
        self.sens_jacobian_rcond = getattr(core, "sens_jacobian_rcond", 0.0)
        # Issue #995 — whether the steady state is an isolated root of the
        # system the columns were solved on, and the returned state on it.
        self.sens_root_determinant_ratio = getattr(core, "sens_root_determinant_ratio", 1.0)
        self.sens_root_condition = getattr(core, "sens_root_condition", 1.0)
        self.sens_root_column_shift = getattr(core, "sens_root_column_shift", 0.0)
        self.sens_root_relaxation = getattr(core, "sens_root_relaxation", 0.0)
        self.sens_root_pivot_share = getattr(core, "sens_root_pivot_share", 1.0)
        self.sens_root_hold_drift = getattr(core, "sens_root_hold_drift", 0.0)
        self.sens_root_hold_shift = getattr(core, "sens_root_hold_shift", 0.0)
        self.sens_root_hold_steps = int(getattr(core, "sens_root_hold_steps", 0))
        self.sens_species_scale = np.asarray(
            getattr(core, "sens_species_scale", ()), dtype=np.float64
        )
        self.sens_root_hold_time = getattr(core, "sens_root_hold_time", 0.0)
        self.sens_root_newton_steps = int(getattr(core, "sens_root_newton_steps", 0))
        self.sens_root_state_shift = getattr(core, "sens_root_state_shift", 0.0)
        self.sens_root_growth_rate = getattr(core, "sens_root_growth_rate", float("nan"))
        self.sens_root_spectral_radius = getattr(core, "sens_root_spectral_radius", 0.0)

        def _named(names: Sequence[str], index: int) -> str | None:
            return names[index] if 0 <= index < len(names) else None

        species = list(core.species_names)
        self.sens_root_pivot_species = _named(
            species, getattr(core, "sens_root_pivot_species", -1)
        )
        self.sens_root_hold_species = _named(species, getattr(core, "sens_root_hold_species", -1))
        self.sens_root_state_species = _named(
            species, getattr(core, "sens_root_state_species", -1)
        )
        self.sens_mask_held_species = _named(species, getattr(core, "sens_mask_held_species", -1))
        self.sens_mask_reader_species = _named(
            species, getattr(core, "sens_mask_reader_species", -1)
        )
        self.sens_root_determinant_species = _named(
            species, getattr(core, "sens_root_determinant_species", -1)
        )
        self.sens_root_condition_species = _named(
            species, getattr(core, "sens_root_condition_species", -1)
        )
        columns = list(core.sens_param_names)
        self.sens_root_hold_param = _named(columns, getattr(core, "sens_root_hold_param", -1))
        self.sens_root_column_param = _named(columns, getattr(core, "sens_root_column_param", -1))
        self.sens_root_relaxation_param = _named(
            columns, getattr(core, "sens_root_relaxation_param", -1)
        )
        # Issue #1002 — whether the step of a differenced Jacobian decides the
        # columns.
        self.sens_fd_own_step_species = [
            species[i] for i in getattr(core, "sens_fd_own_step_species", ())
        ]
        self.sens_fd_half_step_species = [
            species[i] for i in getattr(core, "sens_fd_half_step_species", ())
        ]
        self.sens_fd_disagree_species = _named(
            species, getattr(core, "sens_fd_disagree_species", -1)
        )
        self.sens_fd_disagree_param = _named(columns, getattr(core, "sens_fd_disagree_param", -1))
        self.sens_fd_floored = getattr(core, "sens_fd_floored", 0.0)
        self.sens_fd_own_step = getattr(core, "sens_fd_own_step", 0.0)
        self.sens_fd_half_step = getattr(core, "sens_fd_half_step", 0.0)
        # Issue #1330 — whether the side a state on a law's change of branch is
        # approached from decides the columns.
        self.sens_tie_species = _named(species, getattr(core, "sens_tie_species", -1))
        self.sens_tie_param = _named(columns, getattr(core, "sens_tie_param", -1))
        self.sens_tie_value = getattr(core, "sens_tie_value", 0.0)
        self.sens_tie_above = getattr(core, "sens_tie_above", 0.0)
        self.sens_tie_below = getattr(core, "sens_tie_below", 0.0)
        self.sens_tie_jump = bool(getattr(core, "sens_tie_jump", False))
        self.sens_held_species = _named(species, getattr(core, "sens_held_species", -1))
        self.sens_held_before = getattr(core, "sens_held_before", 0.0)
        self.sens_held_after = getattr(core, "sens_held_after", 0.0)

        self._sensitivity: np.ndarray | None
        if core.n_sens_params > 0:
            self._sensitivity = np.array(core.sensitivity_data, dtype=np.float64)
            self._sens_param_names = list(core.sens_param_names)
        else:
            self._sensitivity = None
            self._sens_param_names = []

        # GH #12 — observable/expression output sensitivities d(output)/dp at the
        # steady state, populated on a sensitivity run (empty otherwise). The
        # names + blocks parallel Result's: observable_names/expression_names
        # label the rows, already filtered by the pybind layer of the auto-generated
        # _rateLawN functions and of bngsim's internal __bngsim_ observables and
        # functions (issue #2239). Guarded with getattr for forward/backward
        # compatibility with an older core.
        self._observable_names = list(getattr(core, "observable_names", []))
        self._expression_names = list(getattr(core, "expression_names", []))
        self._observable_sensitivity = _ss_output_sens_block(core, "observable_sensitivity_data")
        self._expression_sensitivity = _ss_output_sens_block(core, "expression_sensitivity_data")
        # Per expression, the species with no dY_ss/dp row that its derivative
        # read, which is why that row is NaN; None where it read none.
        self._expression_sens_missing = [
            _named(species, i) for i in getattr(core, "expression_sens_missing_species", [])
        ]
        # Per expression, whether its row is NaN because its derivative by dual
        # numbers is not the same from the two sides of a change of branch
        # (issue #1330).
        self._expression_sens_tied = [bool(t) for t in getattr(core, "expression_sens_tied", [])]
        # Issue #247 — observable / function VALUES at the returned state. Present
        # on every solve (the sensitivity blocks above are not), because what they
        # are here for is the assignment-rule species whose own slot is frozen.
        self._observable_values = np.asarray(
            getattr(core, "observable_values", []), dtype=np.float64
        )
        self._expression_values = np.asarray(
            getattr(core, "expression_values", []), dtype=np.float64
        )
        # Issue #961: the functions that read the time, reported as NaN, which
        # the solve fills in from the model.
        self._expressions_reading_clock: frozenset[str] = frozenset()

    @property
    def concentrations(self):
        """Steady-state species concentrations."""
        return self._concentrations

    @property
    def species_names(self) -> list[str]:
        """Species names."""
        return self._species_names

    @property
    def sensitivity(self):
        """Sensitivity matrix dY_ss/dp, shape (n_species, n_params).

        None if no sensitivity was requested.
        """
        return self._sensitivity

    @property
    def sensitivity_params(self) -> list[str]:
        """Parameter names for sensitivity."""
        return self._sens_param_names

    # ─── Observable / expression output sensitivities (GH #12) ──────────

    @property
    def observable_names(self) -> list[str]:
        """Observable names labelling the observable output-sensitivity rows.

        Set on every solve (issue #247); the rows it labels are filled on a
        sensitivity run (``sensitivity_params=[...]``). Provided for parity with
        :attr:`bngsim.Result.observable_names`, and filtered as it is: bngsim's
        internal ``__bngsim_`` observables are left out.
        """
        return self._observable_names

    @property
    def expression_names(self) -> list[str]:
        """Expression (global-function) names for the expression rows.

        Bare, user-facing names (the auto-generated ``_rateLawN`` intermediates
        and bngsim's internal ``__bngsim_`` functions are filtered out, matching
        :attr:`bngsim.Result.expression_names`).
        Set on every solve (issue #247); the rows they label are filled on a
        sensitivity run.
        """
        return self._expression_names

    @property
    def sensitivities_observables(self) -> np.ndarray:
        """Observable steady-state sensitivities ``d(observable)/dp``.

        Shape ``(n_observables, n_params)`` on a sensitivity run, aligned with
        :attr:`observable_names` (rows) and :attr:`sensitivity_params` (columns);
        empty ``(0, 0)`` otherwise. This is the exact linear projection of the
        species :attr:`sensitivity` through each observable's group factors —
        including the amount-valued volume factor for an SBML
        ``hasOnlySubstanceUnits="true"`` species, whose observable denotes an
        amount rather than the stored concentration (issue #119). So for such a
        species this block is *not* simply ``sensitivity`` re-weighted by the
        group coefficients; it is the derivative of the observable's value.
        """
        return self._observable_sensitivity

    @property
    def sensitivities_expressions(self) -> np.ndarray:
        """Expression (global-function) steady-state sensitivities ``d(func)/dp``.

        Shape ``(n_expressions, n_params)`` on a sensitivity run, aligned with
        :attr:`expression_names` (rows) and :attr:`sensitivity_params` (columns);
        empty ``(0, 0)`` otherwise. Carries the function's full total derivative
        — the state-chain term ``(∂func/∂x)·dY_ss/dp`` plus the function's
        explicit parameter dependence ``∂func/∂p``.
        """
        return self._expression_sensitivity

    def _count_second_solve(self, retried: bool, steps: int, rhs_evals: int) -> None:
        """Record a second solve at coarser tolerances (issue #2441): whether
        this result is its answer, and the work of the solve not returned."""
        self.atol_retried = bool(retried)
        self.n_steps += int(steps)
        self.n_rhs_evals += int(rhs_evals)

    def resolve_outputs(self, selectors: str | Iterable[str]) -> list[dict[str, Any]]:
        """Resolve typed output selectors to structured metadata.

        Same selector grammar as :meth:`bngsim.Result.resolve_outputs`
        (``species:``/``observable:``/``expression:`` with ``state:``/``function:``
        aliases, ``()`` handling, and bare-name uniqueness). Observable and
        expression names resolve only on a sensitivity run.
        """
        return [self._resolve_one_output(sel) for sel in _as_selector_list(selectors)]

    def output_sensitivities(
        self,
        selectors: str | Iterable[str],
        *,
        axis: str = "parameter",
    ) -> np.ndarray:
        """Return steady-state ``d(named output)/dp`` for each selector, stacked.

        The steady-state analogue of :meth:`bngsim.Result.output_sensitivities`:
        resolves each selector and stacks the matching steady-state sensitivity
        row, so a gradient consumer reads ``∂(observable)/∂θ`` /
        ``∂(expression)/∂θ`` directly instead of re-deriving the output Jacobian.

        ``species:`` selectors read the species ``dY_ss/dp`` rows;
        ``observable:`` selectors the exact linear group projection;
        ``expression:`` selectors the compiled chain rule's total derivative of
        the global function (state chain + explicit parameter dependence), and
        refuse by name a function it has none for (issue #1002).

        Parameters
        ----------
        selectors : str or iterable of str
            Selectors accepted by :meth:`resolve_outputs`.
        axis : {"parameter"}, optional
            Only ``"parameter"`` (the default) is computed here. A stable
            steady state keeps nothing of its initial conditions but the
            conserved totals, so the ``"ic"`` axis is zero in a model with no
            conservation law and the projection onto the totals in one with
            any; it is not computed, and requesting it raises
            :class:`ValueError`. A parameter that sets an initial amount has its
            share of the totals in its own ``"parameter"`` column (issue #704).

        Returns
        -------
        ndarray
            Shape ``(n_selectors, n_params)``, one row per selector in input
            order (no time axis — a steady state is a single point). An empty
            selector list yields a ``(0, n_params)`` array.

        Raises
        ------
        ValueError
            If ``axis`` is not ``"parameter"``; if no parameter sensitivities
            were computed (run with ``sensitivity_params=[...]``); or if a
            selector names a kind whose sensitivities are unavailable.
        TypeError
            Propagated from :meth:`resolve_outputs`.

        Examples
        --------
        >>> ss = sim.steady_state(sensitivity_params=["k_deg"])
        >>> ss.output_sensitivities(["observable:Stot", "expression:foo"]).shape
        (2, 1)
        """
        if axis == "ic":
            raise UsageError(
                "output_sensitivities: the 'ic' (initial-condition) axis is not "
                "available on a steady-state result. A stable steady state keeps "
                "nothing of its initial conditions but the conserved totals, and the "
                "IC-axis output sensitivities are not computed. A parameter that sets "
                "an initial amount carries its share of the totals in its own "
                "parameter column."
            )
        if axis != "parameter":
            raise UsageError(f"output_sensitivities: axis must be 'parameter', got {axis!r}.")
        if self._sensitivity is None:
            raise UsageError(
                "output_sensitivities: no steady-state sensitivities were computed for "
                "this result. Enable them via sim.steady_state(sensitivity_params=[...]).",
                code="sens.not_computed",
                remedies=[pass_argument("sensitivity_params")],
            )
        n_params = self._sensitivity.shape[1]
        meta = self.resolve_outputs(selectors)
        if not meta:
            return np.empty((0, n_params), dtype=np.float64)
        rows = [self._output_sensitivity_row(m) for m in meta]
        # Every selector without a derivative is named at once, so a caller
        # fixes its selection in one pass rather than one refusal at a time.
        reasons = [
            reason
            for m, row in zip(meta, rows, strict=True)
            if (reason := self._no_derivative_reason(m, row)) is not None
        ]
        if reasons:
            raise UsageError("\n".join(reasons))
        return np.stack(rows, axis=0)

    def _caller_masked_species(self) -> list[str]:
        """The species the caller's ``mask=`` left out of the solve: the excluded
        ones less the assignment-rule targets the solve leaves out by itself."""
        targets = set(self._rule_target_species)
        return [self._species_names[i] for i in self.excluded_species if i not in targets]

    def _no_derivative_reason(self, meta: dict[str, Any], row: np.ndarray) -> str | None:
        """Why an output's row is not finite, by name, or None where it is (issue
        #1124, item 10). :meth:`output_sensitivities` refuses with every reason.

        A species ``mask=`` left out of the solve has no steady value, so neither
        has anything that reads it, and its row is NaN by construction (issue
        #74). Returned here, the NaN reached a fitter as a row, and the only word
        of it was the warning at the solve. The mask is named only for an output
        that reads a species the caller's mask left out: an assignment-rule
        target is left out of the solve too, by the solve itself and with its
        rule's row (GH #247), and an expression can have no finite derivative
        for a reason of its own, such as ``log10(L)`` at L = 0. The
        :attr:`sensitivity` tensor and the two blocks keep their NaN rows.
        """
        if np.all(np.isfinite(row)):
            return None
        kind = meta["kind"]
        values = self._expression_values if kind == "expression" else self._observable_values
        if kind == "expression" and meta["name"] in self._expressions_reading_clock:
            return (
                f"output_sensitivities: {meta['selector']!r} has no steady-state "
                "derivative: it reads the time, so it has no steady value, and it is "
                "reported as NaN."
            )
        if kind != "species" and meta["index"] < values.size:
            value = float(values[meta["index"]])
            if not np.isfinite(value):
                # A non-finite value has no derivative, whatever it reads: the
                # value is the reason, not the mask.
                return (
                    f"output_sensitivities: {meta['selector']!r} has no steady-state "
                    f"derivative: its value at the steady state is {value}, which is "
                    "not finite."
                )
        # Issue #1002: a function the compiled chain rule has no derivative for
        # is not differenced here, and is refused as Result.output_sensitivities
        # refuses it after a run, by the same reason. So is a rule target whose
        # rule is one.
        rule = meta["name"] if kind == "expression" else None
        if kind == "species":
            rule = self._rule_target_expressions.get(meta["name"])
        # Issue #1330: a function whose derivative by dual numbers is not the
        # same from the two sides of a change of branch the state sits on.
        tied_of = self._expression_names.index(rule) if rule in self._expression_names else None
        if (
            tied_of is not None
            and tied_of < len(self._expression_sens_tied)
            and self._expression_sens_tied[tied_of]
        ):
            whose = f"its rule {rule!r}" if kind == "species" else "it"
            return (
                f"output_sensitivities: {meta['selector']!r} has no steady-state "
                f"derivative: the steady state sits where {whose} changes branch (a "
                "comparison, if(), abs(), min() or max() at a tie, a step of floor() "
                "or rint()), and its derivative is not the same from the two sides."
            )
        unsupported = self._expression_sens_unsupported.get(rule) if rule else None
        if unsupported is None and rule and not self._sens_output_evaluated:
            # The compiled code the solve had carries no chain rule at all (a
            # rebuild for it failed, and the artifact before it was kept).
            unsupported = "the compiled code it was solved with carries no chain rule"
        if unsupported is not None:
            whose = f"its rule {rule!r}" if kind == "species" else "it"
            return (
                f"output_sensitivities: {meta['selector']!r} has no steady-state "
                f"derivative: the compiled output-sensitivity code has none for {whose} "
                f"({unsupported}), and a steady state does not difference one: a "
                "difference quotient of a function over the state can be wrong with "
                "nothing to show it."
            )
        masked = self._caller_masked_species()
        # A rule target's row is its rule's (GH #247), so what that rule reads is
        # what the target reads.
        rule_target = kind == "species" and meta["index"] in self._rule_target_species
        via = self._rule_target_expressions.get(meta["name"]) if rule_target else None
        missing_of = (
            self._expression_names.index(via)
            if via in self._expression_names
            else meta["index"]
            if kind == "expression"
            else None
        )
        if kind == "species" and not rule_target:
            named = [meta["name"]] if meta["name"] in masked else []
        elif missing_of is not None and missing_of < len(self._expression_sens_missing):
            # The first species with no row that the function's value read, as
            # the solve recorded it (function_sens_missing_species).
            missing = self._expression_sens_missing[missing_of]
            named = [missing] if missing in masked else []
        else:
            # Which species an observable sums is not recorded here, so every
            # species the mask left out is named.
            named = masked
        subject = "it" if not rule_target else f"its rule {via!r}" if via else "its rule"
        if not named:
            if masked and (kind == "expression" or rule_target):
                # The read is found by stepping each such species and seeing
                # the value move, which a term far below the rest of the
                # function does not (``1e20 + Z``); and a row is NaN for a
                # derivative of its own that is not a number, too.
                return (
                    f"output_sensitivities: {meta['selector']!r} has no finite "
                    f"steady-state derivative: its row is not finite, and {subject} was "
                    "not found to read a species mask= left out of the solve "
                    f"({', '.join(masked[:3])}{', ...' if len(masked) > 3 else ''}). "
                    "Either it reads one through a term too small against the rest for "
                    "a step of that species to move the value, or its derivative is not "
                    "a number at this state."
                )
            return (
                f"output_sensitivities: {meta['selector']!r} has no finite "
                "steady-state derivative: its row is not finite, and it reads no "
                "species mask= left out of the solve."
            )
        if kind == "species" and not rule_target:
            reads = f"it is {named[0]}, which"
        elif len(named) == 1:
            reads = f"{subject} reads {named[0]}, which"
        else:
            reads = f"{subject} reads one or more of {', '.join(named)}, which"
        return (
            f"output_sensitivities: {meta['selector']!r} has no steady-state "
            f"derivative: {reads} mask= left out of the solve, so it has no "
            "steady value. Select outputs that do not read it, or keep "
            "it in the mask."
        )

    def _resolve_one_output(self, selector: str) -> dict[str, Any]:
        """Resolve one selector to its metadata dict via the shared resolver."""
        return _resolve_output_selector(
            selector,
            self._species_names,
            self._observable_names,
            self._expression_names,
        )

    def _output_sensitivity_row(self, meta: dict[str, Any]) -> np.ndarray:
        """``(n_params,)`` steady-state sensitivity row for one resolved output."""
        kind = meta["kind"]
        if kind == "species":
            # self._sensitivity is not None here (checked by output_sensitivities).
            return self._sensitivity[meta["index"], :]  # type: ignore[index]
        block = (
            self._observable_sensitivity if kind == "observable" else self._expression_sensitivity
        )
        if block.size == 0:
            raise UsageError(
                f"output_sensitivities: no {kind} sensitivities are available for "
                f"selector {meta['selector']!r} on this steady-state result."
            )
        return block[meta["index"], :]

    def __getitem__(self, key: str) -> float:
        """Get steady-state concentration by species name."""
        if key not in self._name_to_idx:
            raise NotFoundError(
                f"Species '{key}' not found. Available: {self._species_names}",
                code="species.not_found",
                details={"name": key},
            )
        return float(self._concentrations[self._name_to_idx[key]])

    def to_dict(self) -> dict[str, float]:
        """Return species concentrations as a dict."""
        return {n: float(self._concentrations[i]) for i, n in enumerate(self._species_names)}

    def __repr__(self) -> str:
        return (
            f"SteadyStateResult("
            f"converged={self.converged}, "
            f"method='{self.method_used}', "
            f"residual={self.residual:.2e}, "
            f"n_species={len(self._concentrations)})"
        )


# Issue #1700: what each run call shows of itself is its signature without the
# catch-alls it takes only to name the keyword a wrong call meant.
_SIGNATURES.update(
    (method, _foreign_names.signature_without_catch_alls(getattr(Simulator, method)))
    for method in RUN_CALLS
)
for _method, _signature in _SIGNATURES.items():
    getattr(Simulator, _method).__signature__ = _signature
del _method, _signature
_foreign_names.install(Simulator, "Simulator")
# Issue #2052: Simulator.__new__ takes any arguments, to pick the held engine's
# class for switches="held"; what Simulator(...) shows of itself is __init__'s.
_init_signature = inspect.signature(Simulator.__init__)
Simulator.__signature__ = _init_signature.replace(  # type: ignore[attr-defined]
    parameters=list(_init_signature.parameters.values())[1:]
)
del _init_signature
