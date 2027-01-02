"""bngsim._codegen — Code-generated ODE RHS for BNGsim.

Generates a C source file implementing the CVODE RHS callback as native
compiled code. Parameters are read from a runtime array (NOT baked as
compile-time literals), so the .so is compiled ONCE per model structure
and reused for all parameter evaluations in a PyBNF fitting run.

Architecture (AMICI/libRoadRunner pattern):
  1. generate_combined_from_model(model) -> str: emit C source from the
     model bngsim built, whatever it was loaded from (issue #803)
  2. compile_rhs(c_source, model_hash) -> Path: cc -O3 -shared -fPIC
  3. Cache the compiled .so as rhs_<key>_<hash> in ~/.cache/bngsim/codegen/,
     where <key> is _CODEGEN_CACHE_KEY (issue #363) and <hash> mixes it in
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import itertools
import json
import logging
import os
import platform
import re
import shlex
import struct
import subprocess
import sys
import threading
import time
import weakref
from collections import Counter
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from bngsim import _codegen_toolchain as _toolchain
from bngsim import _notices, _phases, _term_order
from bngsim._exceptions import CodegenBuildError, CodegenToolchainError
from bngsim._expr_c import NoCForm, to_c
from bngsim._expr_tree import Call, ExpressionSyntaxError, Sym, parse, walk

if TYPE_CHECKING:
    from bngsim._expr_tree import Node

    # Import-time cycle: _switch_sensitivity imports this module. Only the
    # annotation needs the name, and `from __future__ import annotations` keeps
    # it a string at runtime, so the real import stays function-local (GH #68).
    from bngsim._switch_sensitivity import SwitchConditionScope

logger = logging.getLogger("bngsim")


# Cache directory for compiled .so files.
#
# Content-addressed by model hash, so the same compiled artifact is reused across
# processes and evaluations (the HPC scheduler-free contract, GH #203). Cluster
# jobs override the location via ``BNGSIM_CODEGEN_CACHE_DIR`` — e.g. point it at
# fast node-local scratch, or at a read-only directory of artifacts pre-warmed on
# a login node so worker jobs never compile. Resolved once at import (cluster jobs
# ``export`` it before launching ``python``); tests monkeypatch the module
# attribute directly. The compile path stays concurrency-safe regardless of
# location: each build writes a process-unique temp file in this directory and
# ``os.replace()``s it into the cache atomically (same filesystem), so concurrent
# jobs racing on the same model can never observe a half-written .so.
def _home_dir() -> Path:
    """``HOME`` when it is set and not empty, else the password database, else
    ``/tmp``.

    ``Path.home()`` returns ``/`` for an empty ``HOME``, which put the cache at
    the read-only ``/.cache``, and raises when ``HOME`` is unset and the UID has
    no password entry (a container run as an arbitrary UID), which failed
    ``import bngsim``. Windows keeps ``Path.home()``. ``bngsim::CcJit`` reads the
    home the same way (issue #1927).
    """
    if os.name == "nt":
        return Path.home()
    home = os.environ.get("HOME", "")
    if home:
        return Path(home)
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError, OSError):
        return Path("/tmp")


def _expand_cache_dir(value: str) -> Path:
    """A cache directory as given, read as ``bngsim::CcJit`` reads it.

    A leading ``~`` is this user's :func:`_home_dir`, and ``~user`` is expanded as
    :func:`os.path.expanduser` does, which leaves a user it cannot find as
    written: ``Path.expanduser()`` raised, and ``import bngsim`` failed with it.
    The result is made absolute, so no path handed to the compiler starts with
    ``-``, except when the working directory is gone, where it stays as written.
    ``..`` is left for the system to resolve, through any symlink before it, as
    the compiler and ``CcJit`` resolve it (issue #1927).
    """
    if value == "~" or value.startswith(("~/", "~" + os.sep)):
        value = str(_home_dir()) + value[1:]
    path = Path(os.path.expanduser(value))
    try:
        return path.absolute()
    except OSError:  # the working directory was removed
        return path


def _default_cache_dir() -> Path:
    """Resolve the codegen cache directory, honoring ``BNGSIM_CODEGEN_CACHE_DIR``
    (read by :func:`_expand_cache_dir`)."""
    env = os.environ.get("BNGSIM_CODEGEN_CACHE_DIR", "").strip()
    if not env:
        return _home_dir() / ".cache" / "bngsim" / "codegen"
    return _expand_cache_dir(env)


CACHE_DIR = _default_cache_dir()

# Codegen backends that JIT the RHS C source in-process instead of compiling a
# .so with `cc` + dlopen. Currently only the vendored MIR micro-JIT (GH #78).
# Lives here (not in _simulator) so every auto-codegen entry point — the
# Simulator, the SBML-loader threshold path, the sensitivity workflow — can
# share one selector without importing the simulator.
_CODEGEN_JIT_BACKENDS: frozenset[str] = frozenset({"mir"})

# What BNGSIM_CODEGEN_JIT may name: a JIT backend, or "cc" for the `cc` +
# dlopen path with no fallback to MIR where no toolchain can build (issue #1852).
_CODEGEN_JIT_CHOICES: frozenset[str] = _CODEGEN_JIT_BACKENDS | {"cc"}


def _codegen_jit_setting() -> str:
    """``BNGSIM_CODEGEN_JIT`` as read: one of :data:`_CODEGEN_JIT_CHOICES`, or ''
    when it is unset or names nothing bngsim knows (logged, and then read as
    unset)."""
    raw = os.environ.get("BNGSIM_CODEGEN_JIT", "").strip().lower()
    if not raw or raw in _CODEGEN_JIT_CHOICES:
        return raw
    _notices.log(
        logger,
        "config.ignored_setting",
        "Ignoring unknown BNGSIM_CODEGEN_JIT=%r; expected one of %s. Using the "
        "default backend: cc, or the MIR JIT where no C toolchain can build.",
        raw,
        sorted(_CODEGEN_JIT_CHOICES),
    )
    return ""


def _codegen_jit_backend() -> str:
    """Return the in-process codegen JIT backend asked for, or '' for the default
    `cc` + dlopen path. Set ``BNGSIM_CODEGEN_JIT=mir`` to JIT the codegen RHS
    in-process via the vendored MIR micro-JIT (GH #78). An unknown value is
    ignored (falls back to the default backend) with a warning.

    The default path itself falls back to MIR where no C toolchain can build
    (:func:`mir_fallback_available`, issue #1852); that is decided per build, by
    :func:`prepare_model_codegen_artifact`, not here.
    """
    setting = _codegen_jit_setting()
    return setting if setting in _CODEGEN_JIT_BACKENDS else ""


def mir_fallback_available() -> bool:
    """Whether a build the C toolchain cannot make goes to the MIR JIT instead
    (issue #1852): this install has MIR compiled in, as the published wheels do,
    and ``BNGSIM_CODEGEN_JIT`` is not ``cc``, which asks for the compiler and
    nothing else."""
    from bngsim._bngsim_core import HAS_MIR

    return bool(HAS_MIR) and _codegen_jit_setting() != "cc"


@_phases.marked("compile")  # with the MIR fallback's check compile (#2016)
def prepare_model_codegen_artifact(
    model, jit_backend: str, *, check_fallback: bool = False
) -> tuple[str, Path | str | None]:
    """Build a model's codegen artifact with the backend asked for, and say which
    backend built it: ``("mir", source)`` for the MIR JIT (the C source, which
    the core compiles in-process) and ``("", path)`` for the ``cc`` library.
    The artifact is ``None`` where the build failed or declined, as
    :func:`prepare_model_codegen` and :func:`prepare_model_codegen_source`
    return it, with :func:`last_codegen_error` and :func:`last_codegen_decline`
    saying why.

    With no JIT asked for, ``cc`` is tried first: it makes faster code, and a
    library already in the cache is used with no compiler at all (one built on a
    cluster's login node, for a compute node that has none). Where that fails
    because no C toolchain here can build (a :class:`CodegenToolchainError`: no
    compiler, or one that builds nothing, as ``/usr/bin/cc`` on a Mac without
    the Command Line Tools) and :func:`mir_fallback_available`, the model is
    built for the MIR JIT instead (issue #1852). The toolchain's verdict is kept,
    so later builds reach it without running the compiler again.

    MirJit compiles the source when the run starts, and a failure there raises
    from ``run()``. ``check_fallback`` compiles a fallback's source once here
    instead, so that automatic codegen, an optimisation that runs interpreted
    when its build fails, does so for a MIR build that fails too (running out
    of address space under a cap, say) rather than failing the run: the
    artifact is then ``None``, with the failure in :func:`last_codegen_error`.
    The check compiles into the process-wide cache of MIR builds (issue
    #2190), so the run that follows finds the module there and does not
    compile it again.
    """
    if jit_backend:
        return jit_backend, prepare_model_codegen_source(model)
    so_path = prepare_model_codegen(model)
    failed = last_codegen_error()
    if so_path is not None or not isinstance(failed, CodegenToolchainError):
        return "", so_path
    if not mir_fallback_available():
        return "", None
    # The verdict was logged once, at INFO, when it was reached, and says MIR
    # builds instead (_codegen_toolchain._report).
    logger.debug("No C toolchain can build codegen here; using the MIR JIT: %s", failed)
    source = prepare_model_codegen_source(model)
    if source is not None and check_fallback:
        from bngsim._bngsim_core import _mir_jit_cached

        try:
            _mir_jit_cached(source)
        except RuntimeError as e:
            _notices.log(logger, "codegen.failed", "Model codegen failed: %s", e)
            _record_codegen_error(e)
            return "mir", None
    return "mir", source


# Default seconds before the cc invocation is killed. Large reaction networks
# emit multi-MB flat RHS sources that take minutes to compile at -O3, so the
# old 60 s ceiling silently aborted codegen on big models (Issue #37).
# Override with BNGSIM_CODEGEN_TIMEOUT.
_DEFAULT_CODEGEN_TIMEOUT = 600

# C sources larger than this compile at the "low" optimization level instead of
# "high": the RHS is one flat arithmetic function, so -O3 costs minutes for
# negligible runtime gain. Override the chosen level with BNGSIM_CODEGEN_OPT
# (an integer level 0-3, or the words "high"/"low"/"none").
_CODEGEN_BIG_SOURCE_BYTES = 1_000_000

# C sources larger than this compile at -O0 (no optimization) instead of -O1.
# -O1's compile time on a single multi-MB flat arithmetic function is superlinear
# and effectively unbounded: fceri_gamma's 23.6 MB combined RHS exceeds even the
# 600 s BNGSIM_CODEGEN_TIMEOUT at -O1, so codegen times out and the model
# silently falls back to the (slower) ExprTk-bytecode RHS — and, because the
# compile never completes, nothing is cached, so every load re-spends the full
# timeout. -O0 compile time is ~linear in source size, so it degrades gracefully
# and still yields a native RHS that beats the bytecode fallback. Measured on a
# 6-core Intel Mac (Apple clang 17): 23.6 MB → -O0 11.4 s vs -O1 >600 s. The
# threshold sits well above Issue #37's Kozer-EGFR repro (4.6 MB, which compiles
# fine at -O1) so only models that currently fail change behavior — no regression
# to the band where -O1 already completes. Override with BNGSIM_CODEGEN_OPT.
_CODEGEN_HUGE_SOURCE_BYTES = 8_000_000

# The largest stack frame a function in a codegen library may reserve (issue
# #1566). At -O0 the compiler gives every temporary in a function its own stack
# slot, so a flat function's frame grows with the function, and a library whose
# frame is bigger than the stack of the thread that calls it segfaults on its
# first call. BIOMD0000000471's sensitivity build compiles at -O0 in about 100 s,
# and its bngsim_dfdp reserves 12,751,024 bytes: the run crashed on the macOS
# main thread, whose stack is 8 MiB. 8 MiB is also the default stack of the
# Linux main thread and of a Linux thread (a CPython thread on macOS gets 16
# MiB), so a frame of at most half of it leaves the other half to the
# interpreter and the solver that call in. A Windows thread's stack is 1 MiB
# unless the executable asks for more, so a MinGW gcc build there is held to
# half of that. Every gcc/clang compile reports any function past the limit
# (-Wframe-larger-than) and such a library is refused, never installed. MSVC
# has no such report outside /analyze, so a cl build is not checked. Measured on
# the corpus builds over 4 MB of C, the largest frame of a library that runs is
# BIOMD0000000496's sensitivity bngsim_dfdp at -O0, 2,011,360 bytes, and the
# largest at -O1/-O2 is 253,472 bytes (MODEL1603150001's
# bngsim_codegen_output_sens); both build as before on Linux and macOS.
_CODEGEN_MAX_FRAME_BYTES = (512 if platform.system() == "Windows" else 4 * 1024) * 1024

# Per-process counter feeding unique temp filenames for atomic .so installs.
_compile_counter = itertools.count()

# Bump when the emitted C changes for an unchanged model
# (e.g., when the dfdp/jac_vec/rhs C-emit logic itself changes). The cache
# hash mixes this in so stale .so files are not silently reused.
# v4: CodegenUserData gained tfun_ctx + tfun_eval fields; .net function
# bodies of the form tfun(...) now emit a callback into the C++ runtime
# instead of compile-failing on the undeclared tfun symbol.
# v6: wrapper-form tfun(...) (BNGL functions like `(tfun('drive') + 5)/k`)
# previously emitted invalid C; codegen now extracts every embedded tfun
# call and emits the tfun_eval callback while preserving wrapper math.
# v7: single-pass identifier substitution in _translate_expr / _translate_expr_to_c
# (Issue #25). Whitespace around translated tokens may differ from v6 output;
# bumping the version invalidates v6-vintage cached .so files.
# v9: integer literals in translated expressions are float-ified (``1`` → ``1.0``)
# so C honors ExprTk's double-division semantics — ``(1/2)`` is 0.5, not an
# integer-divided 0. Fixes rate laws with rational constants under codegen
# (MODEL1112100000 Sigma sigmoid froze every Wus_* species at ≥256 species).
# v10: GH #75 amount_valued species. Observable sums and Elementary/Functional
# species factors fold in ∏ V_c^mult for amount_valued (hOSU) reactants
# (mirrors update_observables / compute_species_factor_ode); sens RHS carries
# the same per-reaction amount_factor. Output is byte-identical outside the
# hOSU-V≠1 set, but the generator logic changed, so invalidate v9 cached .so.
# v12: GH #106 rateOf csymbol. The RHS emitter declares current_derivs[] and
# runs a probe in passes (compute ydot, publish to current_derivs, recompute)
# for models that reference rate_of__<species>; rate_of__ tokens resolve to
# current_derivs[idx]. Byte-identical for non-rateOf models, but the generator
# gained a branch — invalidate v11 cached .so.
# v13: ExprTk max/min now emit C fmax/fmin (previously emitted verbatim, which
# fails to compile — math.h has no max/min). Byte-identical for models that use
# neither; invalidate v12 cached .so for any model that does.
# v14: GH #136 — (a) the combined model-based source gained a
# bngsim_codegen_outputs function (compiled observable/expression evaluation for
# the per-output-row recording path); (b) _emit_function_lines now emits the
# func[] block in topological (dependency) order so a forward-referenced
# assignment rule no longer reads an uninitialised slot. (b) is byte-identical
# for models already in dependency order (the whole real corpus — stable sort),
# but the RHS/Jacobian generator logic changed, so invalidate v13 cached .so.
# v15: Tier-1 large-model chunking — at/above _chunk_threshold() reactions the
# RHS and sensitivity jac_vec bodies are split into NOINLINE helper functions
# (see dev/reaction_rhs_chunking_plan.md). Below the threshold the emitted C is
# byte-identical to v14; the bump is REQUIRED for the .net path, whose cache key
# (compute_model_hash) is content+version, not source — without it a large .net
# model would silently reuse its stale flat .so instead of the chunked one.
# v16: .net parser now preserves the full multi-token reaction rate-law field
# and recognizes BNG's whitespace Michaelis-Menten form ("MM kcat Km"). Without
# the bump, cached v15 .so files for MM .net models could silently keep the
# previously-generated zero-rate RHS.
# v17: GH #160 — chunked NOINLINE blocks gained external linkage (was `static`),
# file-scope prototypes, and shard sentinel comments so compile_rhs can split a
# chunked source into independent translation units and compile them in parallel.
# Non-chunked models are byte-identical (the chunking path is untouched below the
# threshold); chunked sources change (markers + protos + linkage), so v16 chunked
# .so files are invalidated. The cache key is unchanged otherwise.
# v20: GH #198 — the combined .net source gained a bngsim_codegen_output_sens
# function (compiled observable + expression output-sensitivity evaluator). It is
# appended after bngsim_codegen_outputs on the emit_outputs path, so any model
# with observables/functions emits new source; invalidate v19 cached .so.
# v21: lanl/bngsim #5 — every codegen entry point (rhs/jac/jac_sparse/outputs/
# sens_rhs/output_sens) is now tagged BNGSIM_EXPORT so it is visible from the
# built library on Windows (an MSVC/MinGW DLL exports nothing by default, so the
# C++ loader's GetProcAddress failed). The prelude + one macro token per entry
# point change the emitted source on every platform, so invalidate v20 cached .so.
# v22: bngsim._jacobian now accepts ExprTk's symbolic logical operators
# (``&&``/``||``/``&``/``|``) and rewrites all logical forms precedence-safely,
# so a rate law whose condition combines comparisons — the overwhelmingly common
# hand-written .net spelling, ``if(((t>=sigma)&&(t<tau1)),lambda0,0)`` — now
# differentiates instead of falling back. generate_jacobian_from_model therefore
# emits bngsim_codegen_jac for models that previously got none, and the .net
# cache key is content+version (not source), so v21 .so files for those models
# must be invalidated or the stale Jacobian-less .so would be reused.
# v23: lanl/bngsim #56 — the derived-parameter chain rule now handles compound
# conditions (and ``^`` / ``not()``), so the emitted sensitivity RHS gains
# ∂p_d/∂primary terms it previously zeroed; and a derived rate constant that
# cannot be differentiated now declines the analytic sens RHS outright rather
# than emitting one with a hole. Both directions change the emitted source, and
# the .net cache key is content+version (not source), so a v22 .so would keep
# serving the pre-fix numbers — the exact silent-inertness issue #51 documents
# for #41/#43. Invalidate v22.
# v24: lanl/bngsim #68 — a Functional rate law whose ``if()`` conditions are all
# recognized clock thresholds now gets the analytic sensitivity RHS instead of
# declining to CVODES' difference quotient, so eight corpus models emit a
# bngsim_codegen_sens_rhs (with a ternary in both ∂f/∂p and J·v) where v23
# emitted none. Invalidate v23.
# v25: lanl/bngsim #55 — Michaelis–Menten reactions get the analytic sensitivity
# RHS (closed-form ∂rate/∂kcat and ∂rate/∂Km, plus their J·v from the same
# builder the analytical Jacobian uses), so an MM model emits a
# bngsim_codegen_sens_rhs where v24 declined to CVODES' difference quotient.
# Invalidate v24.
# v26: lanl/bngsim #89 — every emitted Michaelis–Menten site changes. The free
# substrate is now the stable quadratic root (the conjugate form for δ < 0), and
# the Jacobian / ∂f/∂p partials are the subtraction-free quotients rather than
# the chain rule through ∂sFree/∂E,S,Km. This moves MM *trajectories*, not only
# gradients, so a cached v25 .so would keep serving pre-fix numbers.
# Invalidate v25.
# v27: lanl/bngsim #93 — every emitted Michaelis–Menten site changes again. The
# free substrate is no longer clamped to 0 and the derivative emitters no longer
# guard on `sFree > 0`; both now guard the rate's own denominator, `Km + sFree`.
# A cached v26 .so would keep serving an RHS whose emitted Jacobian contradicts
# it wherever a species goes negative, and a zero ∂rate/∂S at S = 0.
# Invalidate v26.
# v28: lanl/bngsim #177 — the sensitivity source gains bngsim_dfdp_term_scale and
# the exported bngsim_codegen_sens_term_scale, reporting Σ|term| per row of ∂f/∂p
# alongside the signed sum. Purely additive: bngsim_dfdp, bngsim_jac_vec and
# bngsim_codegen_sens_rhs are byte-identical to v27 (pinned by
# test_sens_term_scale.py::test_the_signed_half_is_byte_identical). But a .net
# model's cache key is content+version, not source, so without the bump a v27 .so
# would be reused and the new symbol would simply be absent — the solver would
# silently keep the unfloored tolerance, which is exactly the silent-inertness
# shape issue #51 documents.
# v29: lanl/bngsim #456 — bngsim_mratio answers where it used to return NaN. It
# now falls back to an asymptotic expansion for arguments the continued fraction
# is refused, and the trust test itself gained a bound on positive z that removes
# a class of silently wrong answers. Both change what a model calling mratio
# computes, so a cached v28 .so would keep serving refusals and the old wrong
# values. Invalidate v28.
# v30: lanl/bngsim #545 — the sensitivity source may carry comoving columns for a
# parameter that moves a clock crossing: bngsim_codegen_sens_rhs_comoving, its term
# scale, and the case and clock tables the solver reads them through. A cached v29
# .so has none of them, and a run on it would keep failing at the onset of a pulse
# whose derivative is unbounded there. Invalidate v29.
# v31: lanl/bngsim #771 — `rint(x)` is emitted as BNG's `floor((x) + 0.5)`
# instead of C's `round(x)`, which rounds a half away from zero. That changes
# what a model calling rint computes at every negative half, and a .net model's
# key is content+version, so a cached v30 .so would keep serving the old values.
# Invalidate v30.
# v32: lanl/bngsim #660 — `max`/`min` are emitted as bngsim_max/bngsim_min,
# ExprTk's std::max/std::min, instead of C's fmax/fmin, which return the
# non-NaN argument where the engine returns the first. That changes what a
# model computes when an argument goes NaN (and max(-0.0, 0.0)), so a cached
# v31 .so would keep serving fmax's answer. Invalidate v31.
# v33: lanl/bngsim #801 — a reaction's ydot updates are one per species,
# `m * rate`, instead of one per unit of stoichiometry, matching the C++
# right-hand side, which folds the same way now. A cached v32 .so for a model
# with a coefficient above 1 would keep serving the repeated updates and their
# rounding. Invalidate v32.
#
# 33→34: issue #912 — a derived parameter that reaches a rate only through
# another derived parameter (`Rt = 2*Q` with Q requested) had no ∂f/∂p term on
# its own column. A cached v33 sensitivity .so for a model with nested derived
# parameters would keep that column without its rate term. Invalidate v33.
# v35: lanl/bngsim #749, #750 — a comoving column carries c·∂rate/∂clock for
# every rate that reads a clock species (mass action over one, a species factor,
# an observable that sums one), and a derived onset parameter gets a comoving case
# of its own. A cached v34 .so has neither, and would keep returning the column
# without those terms. Invalidate v34.
# v36: lanl/bngsim #760 — the sensitivity source says which comoving cases are
# approached through a singular power (bngsim_codegen_comoving_approach), and the
# solver enters those before the crossing. A cached v35 .so has no such table,
# and its closing-edge columns would stay 0.03% to 0.6% off. Invalidate v35.
# v37: lanl/bngsim #958, #948 — the same table says which cases have a power
# with an exponent under 1 at the run's values, opening or closing, and a new
# export says whether a rate law has such a power of a counter clock. The solver
# refuses by them where a column that needs its frame cannot have it (a model
# with an event, a column that moves the counter itself). A cached v36 .so says
# neither, and such a run would keep its plain column. Invalidate v36.
# v38: the right-hand side adds each species' net change times the rate, once
# (zero times the rate for a net of zero), where it took the reactants off and
# put the products on. A cached v37 .so for a model with a species on both
# sides of a reaction (`E + S -> E + P`) keeps `(x - rate) + rate` in that
# species' derivative, the rounding of the rate: 0 for a synthesis of 0.01
# beside a rate of 1e15. Invalidate v37.
# v39: sums, products and the arguments of min, max, and, or are printed in an
# order that does not follow the hash seed (issue #550). A cached v38 .so is one
# of the two or three sources a model with a tied sum had. Invalidate v38.
# v40: lanl/bngsim #991 — the RHS makes one rateOf pass more for each level a
# derivative reads a nested rateOf at (`T' = k*rateOf(S)` with
# `S' = rateOf(A)`). A cached v39 .so makes two passes whatever the model, and
# integrates such a T as zero. Invalidate v39.
# v41: lanl/bngsim #1003 — a new export says which parameters move the edge of
# a singular power that has no comoving case (bngsim_codegen_edge_without_case),
# and the solver refuses their columns. A cached v40 .so does not say, and such
# a column would keep coming back plain, up to 12% off. Invalidate v40.
# v42: lanl/bngsim #540 — a condition with an if() in it parses to the ITE
# chain without sympy's set theory, so its emitted text changes (to the same
# values), and a law that ran past the derivation budget on it now derives.
# The bump was not needed: _jacobian is in _CODEGEN_SOURCE_MODULES, so the
# source digest already left every v41 .so behind. It stays, since undoing it
# would leave every v42 .so behind instead.
# v43: a comparison or logical result that arithmetic reads is a double
# (issue #1495: (A>t)/(B>t) divided as ints), not() is written as ExprTk's
# notl_impl rather than C's `!` (issue #1506: not(k)^n read as !(k^n)), and a
# 4- or 5-argument max/min pairs its first four arguments as ExprTk does
# (issue #1507). The key also names the architecture now (issue #1486). The
# source digest already moves for all of it; the bump is for an install whose
# digest is empty. Invalidate v42.
# v44: lanl/bngsim #1759 — on macOS every compile and link asks for the
# interpreter's architecture with -arch. Under Rosetta a v43 compile built arm64
# for an x86_64 Python and cached it under the x86-64 key, where every later run
# failed at dlopen. The source digest already moves; the bump is for an install
# whose digest is empty, which would go on loading those libraries. Invalidate
# v43.
# v45: lanl/bngsim #1793 — bngsim_mratio_trusted and bngsim_mratio_series take
# the corner past z = -20 as 0 < b - a < 1 with b < 1 rather than a <= 0 with
# b - a < 1, so a tiny positive a below a b under 1 no longer reaches the
# fraction there, which was 5.7% off at mratio(1e-30, 2e-12, -3e4). The series
# sums its denominator times 2^54 where alpha or alpha*x is subnormal and scales
# a subnormal b's final product; the fraction is refused where b and |alpha*z|
# are both subnormal; and the asymptotic route takes an underflowed second term
# as a = 0's. The source digest already moves; the bump is for an install whose
# digest is empty. Invalidate v44.
# v46: lanl/bngsim #1919 — every function body is read into the expression tree
# and printed as C from it (_expr_c), in place of the string translator. The C
# computes what it did, operation for operation, but its text changes: brackets
# only where C needs them, pow() and fmod() spelled from the tree. One value
# changes on purpose: abs is ExprTk's (bngsim_abs), which keeps the sign of
# -0.0 where fabs did not, in the rate laws and in their derivatives. The source
# digest already moves (it now covers _expr_tree and _expr_c); the bump is for an
# install whose digest is empty. Invalidate v45.
# v47: lanl/bngsim #1802 — a constant integer power of at most 60 either way over
# a base that is not a constant is written as ExprTk computes it, by repeated
# multiplication in fast_exp's order (the prelude's new bngsim_ipow, and
# 1.0 / bngsim_ipow for a negative one), where it was pow(), which parts from it
# in the last bit. In the rate laws (_expr_c) and in their derivatives (both
# Jacobian printers, which wrote n of 1 to 4 as a product, x^4 in another order).
# The source digest already moves; the bump is for an install whose digest is
# empty. Invalidate v46.
# v48: the review of #1802 — the power choice reads ExprTk's folds of a zero
# operand over a name or a call (#1514), an overflowing negative constant with
# its sign, and the derivative printers' constant exponents and bases from the
# ExprTk text they hand the engine; a constant-folding error no longer costs a
# model its C. The source digest already moves; the bump is for an install
# whose digest is empty. Invalidate v47.
# v49: lanl/bngsim #2191 — a chunked model's bngsim_dfdp and its term scale are
# split into NOINLINE shard blocks, as bngsim_jac_vec is, where they were one
# function in the driver. The terms are summed in the same order, so the numbers
# are the same to the bit; an unchunked source is byte-identical. The source
# digest already moves; the bump is for an install whose digest is empty.
# Invalidate v48.
# v50: lanl/bngsim #1825 — a Functional reaction's (∂func/∂x_j)·∏R Jacobian term
# and its ∂func/∂p·∏R sensitivity term are read as 0 where ∏R (a reactant) is 0,
# where they were the product, which is NaN when the derivative is not finite
# there (the .net Hill law at S = 0 with 1 <= h < 2). Values that were finite
# are unchanged. The source digest already moves; the bump is for an install
# whose digest is empty. Invalidate v49.
# v51: lanl/bngsim #1939 — where a Functional reaction's derivative calls a root,
# pow or log, the sensitivity RHS has a second J·v, bngsim_jac_vec_at_infinite_
# slopes, that reads a J·yS term as 0 where it is infinite and its yS factor is
# 0; it runs only when bngsim_jac_vec returns a value that is not finite. Both
# run one always-inline body, the flag a constant at each call, so the source
# carries the J·v once. That product was inf·0 = NaN, which ended a sensitivity
# run at its first call (k*sqrt(A) at A = 0). A NaN term (a state outside the
# law's domain) is kept. The expression output sensitivities read such a partial
# the same way where the function's value is finite. The tests are spelled
# without isinf()/isfinite(), which the MIR JIT does not have. A model with no
# such derivative keeps its source byte for byte, and values that were finite
# are unchanged to the bit. The source digest already moves; the bump is for an
# install whose digest is empty. Invalidate v50.
# v52: lanl/bngsim #2054 — a held copy's rate laws are split over the branch
# slots that stand for its switches before its comoving cases are looked for,
# so a held copy has the cases the model has; their derivatives are taken cell
# by cell and joined after, where sympy's derivative of the joined law could
# run without end; a name read as a truth is `name != 0`; and a new export says
# which slots switch a singular power on or off (bngsim_codegen_slot_power), by
# which the solver refuses a column whose frame would keep another switch's
# power. A law that is one cell, as every law of a model that is not a held
# copy is, is differentiated as before. The source digest already moves; the
# bump is for an install whose digest is empty. Invalidate v51.
# v53: lanl/bngsim #2337 — a Functional derivative whose divisor holds a quotient
# by the state, or a root of it, can be 0/0 or 0·inf at a zero state where its
# value is finite: d/dA of k/(1 + Km/A) is 0·(inf/inf) at A = 0, where it is
# k/Km. Such a derivative also gets its form with the quotients joined
# (sympy's together, printed without the power-denominator rewrite), Km*k/(A +
# Km)^2. In J·v it is read in bngsim_jac_vec_at_infinite_slopes, where the
# derivative is NaN; in ∂f/∂p and the output sensitivities, by a statement
# that reads it only where the term is NaN. A model
# with no such derivative keeps its source byte for byte, and values that were
# not NaN are unchanged to the bit. Invalidate v52.
# v54: the engine computes arithmetic in the order it is written
# (include/bngsim/exprtk_as_written.hpp), and no longer reads -(-x) as x. The
# power choice follows: a constant 0 times such a negation of any operand is 0
# in an exponent, so x^(0*(-(-(y+1)))+3) is multiplied out, and so is one times
# three operands or more, x^(0*(y*2*3)+3). The source digest
# already moves; the bump is for an install whose digest is empty. Invalidate
# v53.
_CODEGEN_VERSION = "54"


# Modules whose *source* determines the emitted C. ``_codegen`` holds the
# emitters; ``_jacobian`` is the symbolic core feeding the Jacobian / sensitivity
# emitters; ``_saturable_jacobian`` is the saturable-rate-law branch _jacobian
# delegates to; ``_switch_sensitivity`` owns the clock-threshold recognizer that
# decides whether a conditional Functional rate law is emitted at all (issue
# #68), so an edit there changes which models get a sensitivity RHS — exactly the
# kind of silent inertness this digest exists to prevent; ``_term_order`` is the
# order every emitter prints the terms of a sum in (issue #550); ``_expr_tree``
# reads every function body, and ``_expr_c`` prints it as C (issue #1919). A
# change to any of them can change the generated source.
#
# This tuple is the ONLY list. CONTRIBUTING.md's "Changing generated code"
# section — the thing a contributor reads to decide whether they must bump
# _CODEGEN_VERSION by hand — points here instead of restating the names, because
# the copy it used to carry went stale the moment `_switch_sensitivity` was added
# (issue #267). TestTheDocumentedModuleList holds that to it.
_CODEGEN_SOURCE_MODULES = (
    "_codegen",
    "_jacobian",
    "_saturable_jacobian",
    "_switch_sensitivity",
    "_term_order",
    "_expr_tree",
    "_expr_c",
    "_expr_sympy",
)


def _compute_codegen_source_digest(src_dir: Path | None = None) -> str:
    """Digest of the codegen modules' own source, for the cache key (issue #51).

    ``src_dir`` defaults to this module's directory and exists so the digest's
    react-to-an-edit behavior can be tested without editing the live package.

    The ``.net`` path keys its compiled ``.so`` on the model content plus
    ``_CODEGEN_VERSION`` rather than on the generated C, because hashing the C
    would mean a full source-gen on every cache probe. That made the constant
    load-bearing: a change that altered the emitted sensitivity RHS *without*
    bumping it was invisible to any machine with a warm cache, which kept
    loading the stale ``.so`` and returning the pre-change numbers. #41 and #43
    both shipped that way — on a warm cache they appeared to do nothing at all.

    Folding this digest in makes the omission harmless: editing an emitter
    changes the key whether or not anyone remembers the constant. It is computed
    once at import, from one read of each module in
    :data:`_CODEGEN_SOURCE_MODULES`, and costs nothing per probe, so the fast
    path stays fast. (The count and the byte total used to be written out here;
    both went stale — see issue #267 — so neither is stated any more.)

    Deliberately conservative in two directions. It hashes source text, so a
    comment-only edit also invalidates — over-invalidation costs one recompile,
    while under-invalidation is a silently wrong gradient. And it covers the
    Python emitters only: a C++ change that alters ``codegen_data()`` is not
    caught here, so ``_CODEGEN_VERSION`` is still the escape hatch for that (and
    for deliberately invalidating a release's caches).

    Returns ``""`` when the sources cannot be read (a ``.pyc``-only or zipped
    install), which degrades the key to ``_CODEGEN_VERSION`` alone — the
    pre-issue-#51 behavior, never something weaker.
    """
    h = hashlib.sha256()
    here = src_dir if src_dir is not None else Path(__file__).resolve().parent
    for name in _CODEGEN_SOURCE_MODULES:
        try:
            data = (here / f"{name}.py").read_bytes()
        except OSError:
            return ""
        h.update(name.encode())
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()[:16]


_CODEGEN_SOURCE_DIGEST = _compute_codegen_source_digest()


def _codegen_arch_tag(machine: str | None = None) -> str:
    """The architecture a library this process compiles is built for, and the only
    one it can load, as a key field carries it (issue #1486).

    ``platform.machine()`` of the running interpreter: ``arm64`` for a native
    Python on Apple Silicon, ``x86_64`` for one under Rosetta, ``aarch64`` or
    ``x86_64`` on Linux. Written in lowercase with every run of other characters
    as one ``-``, so that it adds nothing :data:`_KEY_FIELD_UNSAFE` would rewrite
    and the key stays its own field: ``x86_64`` is ``x86-64``.

    On macOS the compiler is told to build for that machine (:func:`_arch_flags`),
    because Apple's ``cc`` builds for the hardware it runs on, not for the
    process that starts it: under Rosetta it built arm64 for an x86_64 Python
    (issue #1759).
    """
    raw = platform.machine() if machine is None else machine
    return re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-") or "unknown"


#: The machine this process runs as, as ``platform.machine()`` names it. The
#: architecture field of the cache key spells it (:data:`_CODEGEN_ARCH`), and on
#: macOS every codegen compile and link asks for it with ``-arch``
#: (:func:`_arch_flags`), so a library is named for the machine it is built for.
_CODEGEN_MACHINE = platform.machine()

#: This process's :func:`_codegen_arch_tag`.
_CODEGEN_ARCH = _codegen_arch_tag(_CODEGEN_MACHINE)


# The token every codegen cache key mixes in. Use this, never ``_CODEGEN_VERSION``
# alone, anywhere a cached artifact's validity is decided (issue #51).
#
# The architecture is its last field (issue #1486). Without it two builds of one
# bngsim on two architectures, sharing a cache (a native and a Rosetta Python on
# one Mac, or x86-64 and aarch64 nodes on one home directory), named the same
# model's library alike, and the second to run loaded the first's: "dlopen
# failed ... incompatible architecture (have 'arm64', need 'x86_64')".
# ``bngsim.cache`` reads an artifact that differs from this key in that field
# alone as another architecture's build of this source, and does not count it
# orphaned.
def _codegen_cache_key_for(arch: str) -> str:
    """The cache key this install computes on the architecture ``arch`` (a
    :func:`_codegen_arch_tag`)."""
    return f"{_CODEGEN_VERSION}+{_CODEGEN_SOURCE_DIGEST}+{arch}"


_CODEGEN_CACHE_KEY = _codegen_cache_key_for(_CODEGEN_ARCH)

#: Characters an artifact filename may not carry in its key field: everything but
#: alphanumerics, ``+`` and ``-``. ``_`` and ``.`` are excluded because the name
#: parses on them — ``rhs_<key>_<hash>.<pid>_<n>.c`` — so a key containing either
#: would move the field boundary and make a partial look like an artifact.
_KEY_FIELD_UNSAFE = re.compile(r"[^A-Za-z0-9+-]")

#: What makes a key field recognizable *as* one, and therefore what tells
#: ``rhs_<key>_<hash>`` from the pre-#363 ``rhs_<hash>``. It is already structural
#: in the key — ``f"{version}+{digest}+{arch}"`` — and :func:`_artifact_key_field`
#: guarantees it is present, because a ``model_hash`` may itself contain ``_``
#: (``compile_rhs`` takes whatever string its caller keys on) and splitting on the
#: underscore alone would then read the first piece of a keyless legacy name as a
#: key. ``bngsim.cache`` reads it back through this constant.
_KEY_FIELD_MARKER = "+"


def _artifact_key_field(key: str | None = None) -> str:
    """``key`` (default: this install's) as it appears in an artifact filename.

    Identity for the key format actually shipped — ``f"{version}+{digest}+{arch}"``,
    whose characters are all filename-safe on POSIX and Windows alike, pinned by
    ``test_codegen_cache_key.py``. The substitution is here so that a future key
    format cannot silently produce a name that does not round-trip; it maps the
    offending characters to ``-`` rather than dropping them, so two keys stay two
    fields. Collapsing two keys onto one field would mislabel an entry in
    ``bngsim-cache info``, never serve the wrong artifact: the key is still mixed
    into the content hash, which is what decides validity.

    A ``.pyc``-only install has an empty source digest (see
    :func:`_compute_codegen_source_digest`), so the key degrades to ``"28++arm64"``
    and the field with it — short, still non-empty, still distinct from every other
    version's. The ``or`` guard covers only a key that is empty outright, which no
    live code path produces.

    The field always ends up carrying :data:`_KEY_FIELD_MARKER`, appended if the key
    somehow lacks it. That is the shape contract the reader depends on — see the
    constant — and the appending branch is unreachable for every key this module
    constructs, so a name written today is byte-identical either way.
    """
    field = _KEY_FIELD_UNSAFE.sub("-", _CODEGEN_CACHE_KEY if key is None else key) or "none"
    return field if _KEY_FIELD_MARKER in field else field + _KEY_FIELD_MARKER


def _artifact_stem(model_hash: str) -> str:
    """``rhs_<key>_<hash>`` — the base name of every artifact this module writes.

    The one place the scheme is spelled. ``get_cached_so``, ``compile_rhs`` (both
    its installed name and its ``.<pid>_<n>`` temporaries), and the ``ssaprop_`` /
    ``src_`` namespaces all route through here, because a partial conversion is a
    silent cache miss rather than an error.

    Carrying the key *beside* the hash rather than only inside it (issue #363) is
    what makes ``bngsim-cache info`` able to say how much of a cache is orphaned
    and ``bngsim-cache prune --orphaned`` able to sweep exactly that. Nothing about
    invalidation changes: the key is still mixed into the hash, so an artifact built
    under another key was already unreachable — it was merely unidentifiable too.

    Read at call time, not bound at import, so a test that monkeypatches
    ``_CODEGEN_CACHE_KEY`` to stand in for another install gets that install's
    names as well as its hashes.
    """
    return f"rhs_{_artifact_key_field()}_{model_hash}"


# Accessor-token prefix for the SBML rateOf csymbol (GH #106). MUST match
# _RATEOF_PREFIX in bngsim/_sbml_loader.py and register_rateof_accessors() in
# src/model_impl.hpp — a rate_of__<species> token resolves to current_derivs[i].
_RATEOF_PREFIX = "rate_of__"


# ─── Tier-1 large-model function chunking ───────────────────────────────────
#
# A flat RHS (or sensitivity jac_vec) over N reactions is one enormous basic
# block. The optimizer's per-function / per-basic-block passes are superlinear
# in function size, so at -O1/-O2 a ~100k-reaction model can take many HOURS to
# compile (measured: a synthetic mass-action RHS scales ~O(N^2.5) at -O1 — 95 s
# at 20k reactions, 521 s at 40k). The existing >8 MB → -O0 fallback dodges the
# compile cliff but then ships an UNoptimized RHS the integrator calls millions
# of times. Splitting the reaction body into many small NOINLINE helper
# functions caps basic-block size, making compile time ~linear and letting the
# chunked source compile at -O2 (measured: 40k reactions in ~58 s at -O2 vs the
# flat 521 s at -O1). See dev/reaction_rhs_chunking_plan.md.
#
# Gated by reaction count: below the threshold the emitted C is byte-identical to
# the pre-chunking output, so every model currently in the parity suites is
# untouched (no cache churn, no numerical drift). The split preserves item order
# and calls blocks in order, so accumulation into a shared output array (ydot /
# Jv_out) keeps the flat body's exact floating-point order ⇒ byte-identical
# results above the gate too.

# Sentinel on the first lines of a chunked C source so compile_rhs targets -O2
# regardless of source size (the size-based -O0/-O1 tiers exist only to tame the
# flat giant function, which chunking removes).
_CHUNK_MARKER = "/* bngsim-codegen: chunked */"

# Default reaction count at/above which RHS + sensitivity bodies are chunked.
_DEFAULT_CHUNK_THRESHOLD = 2000

# Default reactions per NOINLINE block. 256 measured ~1.3x faster to compile than
# 1024 on a 40k-reaction synthetic at -O2; smaller blocks compile a little faster
# at the cost of slightly more call overhead.
_DEFAULT_CHUNK_SIZE = 256

# ─── Tier-2 parallel shard compilation (GH #160) ────────────────────────────
#
# A chunked source is one .c translation unit compiled by a single serial `cc`.
# For genome-scale models (>100k reactions) that one compile is the dominant cost
# of Simulator construction (tens of minutes). The NOINLINE blocks are
# already independent functions, so compile_rhs can split them into separate
# translation units, compile them with `cc -c` in parallel, and link the .o's
# into the .so — `make -j` for codegen. Wall-clock drops to ≈ (slowest unit +
# link) wherever multiple cores are available.
#
# Sentinel comments wrap each NOINLINE block so a chunked source can be split
# into units. They are plain C comments, so a source carrying them still
# compiles as a single TU — the serial path (1-core allocation, or
# BNGSIM_CODEGEN_JOBS=1) is unchanged.
_SHARD_BLOCK_OPEN = "/*__BNGSIM_SHARD_BLOCK__*/"
_SHARD_BLOCK_CLOSE = "/*__BNGSIM_SHARD_BLOCK_END__*/"

# NOINLINE blocks per shard translation unit. FIXED (independent of the job
# count) so the source partition — and therefore the linked .so — is identical no
# matter how many compilers run; the job count only sets concurrency. With the
# default 256-reaction blocks this is ~2k reactions of flat arithmetic per unit:
# big enough that compile time dominates process-spawn overhead, small enough to
# spread across cores.
_SHARD_UNIT_BLOCKS = 8

# Estimated peak RSS of one `cc -c` of a shard unit, for the memory cap. A unit
# is a handful of NOINLINE blocks — far smaller than the old whole-model flat
# compile that OOM-killed a 32 GB node — so this is deliberately conservative: we
# would rather under-subscribe RAM than OOM a shared node. Override (MB) with
# BNGSIM_CODEGEN_MEM_PER_JOB.
_DEFAULT_SHARD_MEM_MB = 512

# The <math.h> constants a generated source can name, with <math.h>'s own digits
# so the value is the same double whichever header defines it. M_PI and M_E come
# from a rate law over the engine's _pi / _e; the rest from sympy's C printer,
# which writes d/dp 10^p as pow(10, p)*M_LN10 and likewise for the other entries
# of sympy.printing.c.get_math_macros(). <math.h> is not a dependable supplier:
# MSVC defines none of them without _USE_MATH_DEFINES, glibc hides them in strict
# C mode, and the MIR JIT strips the include outright, so each source that
# stands alone defines all of them, #ifndef-guarded (GH #470).
_MATH_CONSTANT_DEFINES = tuple(
    line
    for name, value in (
        ("M_E", "2.7182818284590452354"),
        ("M_LOG2E", "1.4426950408889634074"),
        ("M_LOG10E", "0.43429448190325182765"),
        ("M_LN2", "0.69314718055994530942"),
        ("M_LN10", "2.30258509299404568402"),
        ("M_PI", "3.14159265358979323846"),
        ("M_PI_2", "1.57079632679489661923"),
        ("M_PI_4", "0.78539816339744830962"),
        ("M_1_PI", "0.31830988618379067154"),
        ("M_2_PI", "0.63661977236758134308"),
        ("M_2_SQRTPI", "1.12837916709551257390"),
        ("M_SQRT2", "1.41421356237309504880"),
        ("M_SQRT1_2", "0.70710678118654752440"),
    )
    for line in (f"#ifndef {name}", f"#define {name} {value}", "#endif")
)

# Portable codegen prelude, emitted once per translation unit. Each macro is
# #ifndef-guarded so the RHS + sensitivity + jacobian + output sources
# concatenated into one shared library don't redefine it:
#   BNGSIM_NOINLINE — keep chunked reaction blocks out of the giant RHS.
#   BNGSIM_EXPORT   — mark the entry points the C++ loader resolves by name so
#                     they are visible from the built library. On Windows an
#                     MSVC/MinGW DLL exports nothing unless the symbol is tagged
#                     __declspec(dllexport), so GetProcAddress("bngsim_codegen_rhs")
#                     failed (lanl/bngsim #5). Unix ELF/Mach-O export global
#                     symbols by default, so there it expands to nothing.
_CODEGEN_MACRO_LINES = (
    "#ifndef BNGSIM_NOINLINE",
    "#if defined(__GNUC__) || defined(__clang__)",
    "#define BNGSIM_NOINLINE __attribute__((noinline))",
    "#elif defined(_MSC_VER)",
    "#define BNGSIM_NOINLINE __declspec(noinline)",
    "#else",
    "#define BNGSIM_NOINLINE",
    "#endif",
    "#endif",
    "#ifndef BNGSIM_EXPORT",
    "#if defined(_WIN32)",
    "#define BNGSIM_EXPORT __declspec(dllexport)",
    "#else",
    "#define BNGSIM_EXPORT",
    "#endif",
    "#endif",
)


# ── Special functions the generated C needs its own copy of ──────────────────
#
# The engine gives a model more functions than <math.h> has. Most of the extras
# are one-line expressions, and the C printer writes them in place
# (bngsim/_expr_c.py, issue #448). One is not: `mratio` is a loop, so the
# generated source needs the loop.
#
# To add another special function of that kind, three things are needed and they
# are the only three:
#
#   1. Register it on the interpreter, in src/expression.cpp, and add its name
#      to `reserved_names()` there and to `reserved_functions_` in
#      src/bngsim_api.cpp. That is what lets a model call it at all.
#   2. Add its C to the tuple below, under a `#ifndef` guard, named with a
#      `bngsim_` prefix so it cannot collide with anything the model or the
#      platform provides. The guard matters: the sensitivity source and the
#      right-hand side source can end up in one translation unit.
#   3. Add the name to the expression tree's BUILTIN_FUNCTIONS (bngsim/
#      _expr_tree.py), so the text reads as a call of it, and
#      `"<engine name>": "bngsim_<name>"` to _RENAMED in bngsim/_expr_c.py, so
#      the C calls the helper.
#
# The C is emitted into every generated source rather than only into the ones
# that use it. It costs a few dozen lines in a file that is routinely megabytes,
# the compiler drops it when it is unused, and the alternative is a per-model
# flag that has to be threaded to every emitter and would fail silently the
# first time somebody forgot to set it.
#
# The derivative is a separate question, and for a new function the answer is
# still that a model calling it declines the analytic sensitivity right-hand
# side and uses CVODES' difference quotient, because nothing here tells the
# differentiation layer what the function means. mratio is no longer in that
# position: issue #457 gave it a derivative in the third argument, closed form
# in mratio itself, so a fit over a rate constant gets an analytic gradient. The
# fourth thing to add, for a function that has one, is a sympy class with an
# ``fdiff`` — see ``engine_sympy_bindings`` in bngsim/_jacobian.py — plus the C
# for whatever that ``fdiff`` produces, which for mratio is
# ``bngsim_mratio_dz`` below.
_SPECIAL_FUNCTION_C_LINES = (
    "#ifndef BNGSIM_MRATIO_DEFINED",
    "#define BNGSIM_MRATIO_DEFINED",
    "/* mratio(a,b,z) = M(a+1,b+1,z) / M(a,b,z), the ratio of contiguous Kummer",
    "   1F1 functions, by Gauss's continued fraction evaluated with the modified",
    "   Lentz method. A line-for-line port of expr_compat::mratio in",
    "   src/expression.cpp, which stays the single source of truth: a change",
    "   there is a change here. The parity bookkeeping is spelled `odd = 1 - odd`",
    "   in both, rather than swapping `odd` with a second variable that nothing",
    "   ever reads, because c2mir miscompiles the swap and the MIR JIT backend",
    "   then returns a wrong number for every argument.",
    "",
    "   The C++ throws when the iteration cap is reached. There is no exception",
    "   to throw here, so this returns NaN. The caller in cvode_simulator.cpp",
    "   already tests the right-hand side for non-finite values and turns one",
    "   into a recoverable step failure that names the time and the state, so",
    "   the failure stays loud without a new mechanism. Reaching the cap takes",
    "   some doing: the arguments a BNG model produces converge in about 25",
    "   iterations, and the slowest point found anywhere in a parameter sweep",
    "   took under 1200.",
    "",
    "   Arguments the fraction cannot be trusted with are not answered wrongly:",
    "   they go to the asymptotic expansion below, which vouches for its own",
    "   accuracy, and are refused when that cannot either. Same rule as the C++",
    "   uses -- see issues #453, #456, #768 and #1080. */",
    "/* Where the fraction can be trusted (issue #453). Outside this region it",
    "   converges to something that is not the ratio, with an error decay on the",
    "   way in that looks exactly like real convergence, so nothing downstream",
    "   can tell. Only for b > 0: with b negative it is wrong inside every",
    "   clause (issue #768). `a` a negative integer terminates the fraction",
    "   exactly (not a = 0, whose odd numerators start at k = 1 and never",
    "   vanish); `a <= 0` with `z <= 0` measured clean over 487 argument triples and is",
    "   where BNG models live, except past z = -20 with 0 < b - a < 1 and b < 1,",
    "   where it loses about 10*eps*sqrt(-z)/(b - a) of the ratio and is refused",
    "   here (issue #1080; the series below takes it to z = -700, the asymptotic",
    "   route beyond). For a <= 0 the b < 1 follows. With it the corner also takes",
    "   a positive a below b, which the b*b test let through when a was tiny",
    "   enough, to the same loss (issue #1793); a b of 1 or more stays with the",
    "   fraction, clean wherever that test admits one past z = -20.",
    "   b*b >= 64*|z*a| means the odd partial numerators",
    "   are a contraction from the first step; |z| <= 20 was clean over 3400",
    "   hostile triples where the first failure anywhere is at 60. The 2*z <= b",
    "   companion for a positive z bounds the EVEN partial numerators, which the",
    "   b*b test does not reach: they carry z*(a-b-k), so for a large b they are",
    "   about z/b however small z*a is. Where that turns is sharp and it is at",
    "   z = b (clean through z/b = 1.02, 12 of 47 wrong at 1.05), so half of b",
    "   leaves a factor of two -- issue #456. None of it where b and |alpha*z|",
    "   are both subnormal (alpha = a for z > 0, b - a for z < 0), z = 0 and",
    "   alpha = 0 aside: what the series leaves there is mostly |alpha| >= 1, and",
    "   the fraction was wrong at 112 of 615 of those (issue #1793). Anything",
    "   else is refused unless the",
    "   asymptotic route below can vouch for an answer. Kept",
    "   identical to mratio_cf_is_trustworthy in src/expression.cpp. */",
    "static int bngsim_mratio_trusted(double a, double b, double z) {",
    "    if (!(b > 0.0)) {",
    "        return 0;",
    "    }",
    "    if (a < 0.0 && a == floor(a)) {",
    "        return 1;",
    "    }",
    "    if (a < b && b < 1.0 && z < -20.0 && b - a < 1.0) {",
    "        return 0;",
    "    }",
    "    if (z != 0.0 && b < 2.2250738585072014e-308) {",
    "        const double alpha = z > 0.0 ? a : b - a;",
    "        const double x = z > 0.0 ? z : -z;",
    "        if (alpha != 0.0 && alpha * x > -2.2250738585072014e-308 &&",
    "            alpha * x < 2.2250738585072014e-308) {",
    "            return 0;",
    "        }",
    "    }",
    "    if (a <= 0.0 && z <= 0.0) {",
    "        return 1;",
    "    }",
    "    if (fabs(z) <= 20.0) {",
    "        return 1;",
    "    }",
    "    if (b * b < 64.0 * fabs(z * a)) {",
    "        return 0;",
    "    }",
    "    return z <= 0.0 || 2.0 * z <= b;",
    "}",
    "",
    "/* The asymptotic route for arguments the fraction is refused (issue #456).",
    "   For a large |z| the ratio has an expansion in which the Gamma factors",
    "   cancel between numerator and denominator, which is the point: the Kummer",
    "   functions themselves overflow a double long before their ratio does.",
    "",
    "     z -> -inf:  R = (b/(-z)) * 2F0(a+1, a-b+1; ; -1/z)",
    "                             / 2F0(a,   a-b+1; ; -1/z)",
    "     z -> +inf:  R = (b/a)    * 2F0(b-a, -a;    ;  1/z)",
    "                             / 2F0(b-a, 1-a;   ;  1/z)",
    "",
    "   Both series diverge, so each is summed to its smallest term and that term",
    "   estimates how close the sum came. That is what makes the route safe to",
    "   add: it certifies its own accuracy, so it is used only where the estimate",
    "   is small and the refusal is kept everywhere else. Kept identical to",
    "   mratio_asymptotic in src/expression.cpp, which carries the full note. */",
    "/* isfinite() is a <math.h> macro and the MIR JIT strips the system headers",
    "   before c2mir sees this, so the test is spelled out. It is spelled the same",
    "   way in src/expression.cpp so the two stay numerically identical. A NaN",
    "   fails it because comparisons against a NaN are false, and so does an",
    "   infinity; a magnitude past 1e308 is refused rather than classified. */",
    "static int bngsim_mratio_is_finite(double v) {",
    "    return v <= 1.0e308 && v >= -1.0e308;",
    "}",
    "",
    "static double bngsim_mratio_2f0(double alpha, double beta, double x, double *last_term) {",
    "    /* A backstop, not a tuning knob: 200 or 4000 changes nothing about",
    "       which arguments get an answer. The median series is one term long. */",
    "    const int max_terms = 500;",
    "    double t = 1.0;",
    "    double s = 1.0;",
    "    int k;",
    "    /* A zero term ends the series early, but the estimate stays the last",
    "       term ADDED. Reporting the zero would claim an accuracy the series",
    "       never demonstrated: it returned 14.33 where the ratio is 0.9998. */",
    "    for (k = 0; k < max_terms; ++k) {",
    "        const double next = t * (alpha + k) * (beta + k) * x / (k + 1.0);",
    "        if (next == 0.0 || fabs(next) >= fabs(t)) {",
    "            break;",
    "        }",
    "        s += next;",
    "        t = next;",
    "    }",
    "    *last_term = fabs(t);",
    "    return s;",
    "}",
    "",
    "/* Size of the branch the expansion drops relative to the one it keeps, as a",
    "   logarithm, which is what keeps it finite: the two differ by hundreds of",
    "   orders of magnitude. lgamma being +inf at the non-positive integers is",
    "   also what refuses the arguments where the branch being kept is absent",
    "   (b-a a non-positive integer for z < 0, a one for z > 0), with no separate",
    "   test for them. */",
    "static double bngsim_mratio_dropped_branch_log(double a, double b, double z) {",
    "    const double log_z = log(fabs(z));",
    "    double den;",
    "    double num;",
    "    if (z < 0.0) {",
    "        den = lgamma(b - a) - lgamma(a) + z + (2.0 * a - b) * log_z;",
    "        num = lgamma(b - a) - lgamma(a + 1.0) + z + (2.0 * a - b + 1.0) * log_z;",
    "    } else {",
    "        den = lgamma(a) - lgamma(b - a) - z + (b - 2.0 * a) * log_z;",
    "        num = lgamma(a + 1.0) - lgamma(b - a) - z + (b - 2.0 * a - 1.0) * log_z;",
    "    }",
    "    /* Written so a NaN refuses: it loses every comparison, so taking the",
    "       larger would quietly drop it, and !(x <= 0.0) is true for a NaN as",
    "       well as for anything positive. Positive is a refusal anyway -- it",
    "       says the dropped branch is the larger, which is the +inf a Gamma pole",
    "       gives. A -inf is welcome: the dropped branch is nothing. */",
    "    if (!(den <= 0.0) || !(num <= 0.0)) {",
    "        return 1.0;",
    "    }",
    "    return den > num ? den : num;",
    "}",
    "",
    "/* Writes the ratio to *out and returns 1 when the expansion can vouch for",
    "   it, 0 when it cannot. Every comparison is written so a NaN fails it. */",
    "static int bngsim_mratio_asymptotic(double a, double b, double z, double *out) {",
    "    const double tol = 1.0e-10;",
    "    double sum_num = 0.0;",
    "    double sum_den = 0.0;",
    "    double err_num = 0.0;",
    "    double err_den = 0.0;",
    "    double coeff = 0.0;",
    "    double dropped, relative, value, x;",
    "    if (z == 0.0 || !bngsim_mratio_is_finite(a) || !bngsim_mratio_is_finite(b) ||",
    "        !bngsim_mratio_is_finite(z)) {",
    "        return 0;",
    "    }",
    "    if (z < 0.0) {",
    "        x = -1.0 / z;",
    "        sum_num = bngsim_mratio_2f0(a + 1.0, a - b + 1.0, x, &err_num);",
    "        /* a == 0 is M(0, b, z) = 1, all its expansion says, and exact: the",
    "           zero-term rule would refuse it (issue #1080). So is an a whose",
    "           second term, a*(a-b+1)/(-z), underflows to zero, since every later",
    "           term carries a as well (issue #1793). */",
    "        if (a == 0.0 || (a - b + 1.0 != 0.0 && a * (a - b + 1.0) * x == 0.0)) {",
    "            sum_den = 1.0;",
    "            err_den = 0.0;",
    "        } else {",
    "            sum_den = bngsim_mratio_2f0(a, a - b + 1.0, x, &err_den);",
    "        }",
    "        coeff = b / (-z);",
    "    } else {",
    "        if (a == 0.0) {",
    "            return 0;",
    "        }",
    "        x = 1.0 / z;",
    "        sum_num = bngsim_mratio_2f0(b - a, -a, x, &err_num);",
    "        sum_den = bngsim_mratio_2f0(b - a, 1.0 - a, x, &err_den);",
    "        coeff = b / a;",
    "    }",
    "    if (sum_num == 0.0 || sum_den == 0.0 || !bngsim_mratio_is_finite(sum_num) ||",
    "        !bngsim_mratio_is_finite(sum_den)) {",
    "        return 0;",
    "    }",
    "    dropped = bngsim_mratio_dropped_branch_log(a, b, z);",
    "    if (!(dropped <= 0.0)) {",
    "        return 0;",
    "    }",
    "    relative = err_num / fabs(sum_num) + err_den / fabs(sum_den) + exp(dropped);",
    "    if (!(relative <= tol)) {",
    "        return 0;",
    "    }",
    "    value = coeff * sum_num / sum_den;",
    "    if (!bngsim_mratio_is_finite(value)) {",
    "        return 0;",
    "    }",
    "    *out = value;",
    "    return 1;",
    "}",
    "",
    "/* a == 0 has a closed form (issue #768): M(0, b, z) = 1, so the ratio is",
    "   M(1, b+1, z) = sum_k z^k / (b+1)_k, every term positive for b > 0 and",
    "   z > 0, so no cancellation where the fraction runs on (2.6e-13 at worst",
    "   against mpmath). Same as mratio_a_zero_series in src/expression.cpp,",
    "   which carries the full note. Written with comparisons, not isinf/isnan:",
    "   those are <math.h> macros, and the MIR JIT strips the system headers",
    "   (see bngsim_mratio_is_finite); the C++ is spelled the same way. */",
    "static double bngsim_mratio_a_zero_series(double b, double z) {",
    "    double term = 1.0;",
    "    double sum = 1.0;",
    "    int k;",
    "    for (k = 0; k < 1000000; ++k) {",
    "        term *= z / (b + 1.0 + k);",
    "        sum += term;",
    "        if (sum > 1.7976931348623157e308) { /* +inf */",
    "            return sum;",
    "        }",
    "        if (z < b + 1.0 + k && term <= 1.0e-17 * sum) {",
    "            return sum;",
    "        }",
    "    }",
    "    return NAN;",
    "}",
    "",
    "/* Both Kummer series summed, where the fraction loses digits (issue #1080).",
    "   Inside |z| <= 20 the fraction converges to the ratio but loses about",
    "   1e-14*|R| of it, and R reaches 1e9 when |a| is tiny next to a b below 1;",
    "   a tiny b loses the same way near z = -20. For b > 0 and |alpha| < 1,",
    "",
    "     z > 0:  alpha = a,      R = M(alpha+1, b+1, x) / M(alpha, b, x),  x = z",
    "     z < 0:  alpha = b - a,  R = M(alpha,   b+1, x) / M(alpha, b, x),  x = -z",
    "",
    "   (Kummer's transformation on both, whose e^z factors cancel), every term",
    "   after the first has one sign, so the sums cancel only near a pole or a",
    "   zero of the ratio, where it is ill-conditioned anyway. The denominator is",
    "   summed times b so a tiny b cannot overflow it. Each term ratio is below",
    "   2*x/(k+1), so from k + 1 >= 4*x on the rest of a series is no larger than",
    "   its last term. Past |z| = 20 it takes one more corner, 0 < b - a < 1 with",
    "   b < 1 out to z = -700, where the fraction's loss goes on and grows",
    "   (issues #1080 and #1793): there a < b, so every term of both series is",
    "   positive, and none overflows. Where alpha or alpha*x is subnormal and",
    "   b < 1, the denominator is summed times 2^54, which keeps its first terms",
    "   off the subnormal grid (they were 2e-2 off at b = 1e-315), and b at the",
    "   same scale in the final product cancels it; otherwise a subnormal b is",
    "   scaled for that product alone (issue #1793). Kept",
    "   identical to mratio_series in src/expression.cpp,",
    "   which carries the full note and the measurements; the NaN test is a",
    "   comparison for the reason at bngsim_mratio_is_finite. */",
    "static int bngsim_mratio_series(double a, double b, double z, double *out) {",
    "    double x, alpha, shift, scale, value;",
    "    double tn = 1.0;",
    "    double sn = 1.0;",
    "    double an = 1.0;",
    "    double td, sd, ad;",
    "    int k;",
    "    if (!(b > 0.0) || !bngsim_mratio_is_finite(b) || z == 0.0) {",
    "        return 0;",
    "    }",
    "    x = z > 0.0 ? z : -z;",
    "    alpha = z > 0.0 ? a : b - a;",
    "    shift = z > 0.0 ? 1.0 : 0.0;",
    "    if (!(alpha > -1.0 && alpha < 1.0)) {",
    "        return 0;",
    "    }",
    "    if (!(x <= 20.0) && !(z < 0.0 && a < b && b < 1.0 && x <= 700.0)) {",
    "        return 0;",
    "    }",
    "    /* The denominator is summed times 2^54 as well where alpha or alpha*x is",
    "       subnormal, which keeps its first terms off the subnormal grid. Times",
    "       1 everywhere else, which changes nothing. */",
    "    scale =",
    "        b < 1.0 && alpha != 0.0 &&",
    "                ((alpha * x > -2.2250738585072014e-308 && "
    "alpha * x < 2.2250738585072014e-308) ||",
    "                 (alpha > -2.2250738585072014e-308 && alpha < 2.2250738585072014e-308))",
    "            ? 18014398509481984.0",
    "            : 1.0;",
    "    td = b * scale;",
    "    sd = td;",
    "    ad = td;",
    "    for (k = 0; k < 3000; ++k) {",
    "        tn = tn * ((alpha + shift + k) / (b + 1.0 + k)) * (x / (k + 1.0));",
    "        if (k == 0) {",
    "            td = (alpha * scale) * x;",
    "        } else {",
    "            td = td * ((alpha + k) / (b + k)) * (x / (k + 1.0));",
    "        }",
    "        sn += tn;",
    "        sd += td;",
    "        an += fabs(tn);",
    "        ad += fabs(td);",
    "        if (k + 1.0 >= 4.0 * x && fabs(tn) <= 1.0e-17 * an && fabs(td) <= 1.0e-17 * ad) {",
    "            /* b * sn overflows for a b near the largest double, sd / b for a",
    "               tiny one. A scaled denominator takes b at the same scale. Else a",
    "               subnormal b is taken times 2^54 first, which is exact, or b * sn",
    "               rounds on the subnormal grid; an overflow of that keeps the",
    "               plain order. */",
    "            if (scale != 1.0) {",
    "                value = (b * scale) * sn / sd;",
    "            } else if (b < 2.2250738585072014e-308) {",
    "                value = (b * 18014398509481984.0) * sn / sd;",
    "                value = value <= 1.7976931348623157e308 && value >= -1.7976931348623157e308",
    "                            ? value / 18014398509481984.0",
    "                            : b * sn / sd;",
    "            } else {",
    "                value = b < 1.0 ? b * sn / sd : sn / (sd / b);",
    "            }",
    "            if (!(value == value)) { /* NaN */",
    "                return 0;",
    "            }",
    "            *out = value;",
    "            return 1;",
    "        }",
    "    }",
    "    return 0;",
    "}",
    "",
    "static double bngsim_mratio(double a, double b, double z) {",
    "    const double eps = 1.0e-16;",
    "    const double tiny = 1.0e-32;",
    "    const int max_iter = 100000;",
    "    /* Lentz: f_0 = q_0, but q_0 = 0 here, so substitute tiny. C_0 = f_0,",
    "       D_0 = 0. odd/even track which formula the next p_j takes. */",
    "    double fsave = tiny;",
    "    double Csave = fsave;",
    "    double Dsave = 0.0;",
    "    double err = 1.0 + eps;",
    "    double f = 0.0;",
    "    double series = 0.0;",
    "    int odd = 1, iodd = 0, ieven = 0, j = 0;",
    "    if (a == 0.0 && b > 0.0 && z > 0.0) {",
    "        double summed = bngsim_mratio_a_zero_series(b, z);",
    "        if (summed == summed) { /* not NaN */",
    "            return summed;",
    "        }",
    "    }",
    "    if (bngsim_mratio_series(a, b, z, &series)) {",
    "        return series;",
    "    }",
    "    if (!bngsim_mratio_trusted(a, b, z)) {",
    "        double asymptotic = 0.0;",
    "        if (bngsim_mratio_asymptotic(a, b, z, &asymptotic)) {",
    "            return asymptotic;",
    "        }",
    "        /* The C++ throws here. There is no exception to throw, so this is",
    "           the same NaN the iteration cap returns, and the caller turns it",
    "           into a recoverable step failure naming the time and the state. */",
    "        return NAN;",
    "    }",
    "    while (err > eps) {",
    "        double p, D, C, Delta;",
    "        ++j;",
    "        if (j > max_iter) {",
    "            return NAN;",
    "        }",
    "        if (j == 1) {",
    "            p = 1.0;",
    "        } else {",
    "            const double den = (b + (j - 2)) * (b + (j - 1));",
    "            double num;",
    "            if (odd == 1) {",
    "                ++iodd;",
    "                num = z * (a + iodd);",
    "            } else {",
    "                ++ieven;",
    "                num = z * (a - (b + (ieven - 1)));",
    "            }",
    "            p = num / den;",
    "        }",
    "        D = 1.0 + p * Dsave;",
    "        if (fabs(D) < tiny) {",
    "            D = tiny;",
    "        }",
    "        /* C_1 = 1 + 1/tiny stands for infinity, so C_2 = 1 exactly; taking",
    "           p/C_1 literally added p*1e-32, which a b below about 1e-22 makes",
    "           far from nothing (issue #1080). An infinite p_2 keeps the old",
    "           arithmetic and its NaN. Same as the C++. */",
    "        C = (j == 2 && fabs(p) <= 1.7976931348623157e308) ? 1.0 : 1.0 + p / Csave;",
    "        if (fabs(C) < tiny) {",
    "            C = tiny;",
    "        }",
    "        D = 1.0 / D;",
    "        Delta = C * D;",
    "        f = Delta * fsave;",
    "        err = fabs(Delta - 1.0);",
    "        fsave = f;",
    "        Csave = C;",
    "        Dsave = D;",
    "        odd = 1 - odd;",
    "    }",
    "    return f;",
    "}",
    "",
    "/* d/dz mratio(a,b,z), issue #457. Writing R for mratio, Kummer's identity",
    "   dM(a,b,z)/dz = (a/b)*M(a+1,b+1,z) and the quotient rule give",
    "",
    "     dR/dz = R(a,b,z) * [ (a+1)/(b+1)*R(a+1,b+1,z) - (a/b)*R(a,b,z) ]",
    "",
    "   which is two mratio calls and no new numerics. The shifted call is not",
    "   always one mratio will make: it is refused for a above -1, where a+1",
    "   turns positive. Rather than fail a run that used to work, fall back to a",
    "   second exact expression for the same derivative. Kummer's equation",
    "   z*M'' + (b-z)*M' - a*M = 0 gives the contiguous relation",
    "",
    "     (a+1)/(b+1)*R(a+1,b+1,z)*R(a,b,z) = ( b - (b-z)*R(a,b,z) ) / z",
    "",
    "   so the whole derivative follows from the one call the value makes. That",
    "   subtraction cancels, which is why it is second choice: against a",
    "   60-digit reference the shifted-call form is right to 9e-16 at the median",
    "   and this one only to 5e-13, and for a small |z| it loses everything. A",
    "   small |z| is where mratio trusts the shifted call unconditionally, so",
    "   this branch only runs at a large |z|; over the arguments where it does",
    "   fire, its worst error is 1.7e-8. The note in bngsim/_jacobian.py carries",
    "   the same account for the differentiation layer. */",
    "static double bngsim_mratio_dz(double a, double b, double z) {",
    "    const double r = bngsim_mratio(a, b, z);",
    "    const double shifted = bngsim_mratio(a + 1.0, b + 1.0, z);",
    "    if (bngsim_mratio_is_finite(shifted)) {",
    "        return r * ((a + 1.0) / (b + 1.0) * shifted - (a / b) * r);",
    "    }",
    "    return (b - (b - z) * r) / z - (a / b) * r * r;",
    "}",
    "#endif",
)

# ExprTk's max/min (issue #660). The engine's binary form is std::max/std::min
# (exprtk.hpp max_op/min_op), and its variadic form is built from the same
# binary call: a left fold for three arguments and for six or more, and the
# first four paired for four and five (issue #1507; bngsim/_expr_c.py nests the
# calls the same way). Both return the FIRST argument whenever the comparison is
# false, so a NaN in first position wins and max(-0.0, 0.0) is -0.0. C's
# fmax/fmin, which these names used to be renamed to, return the non-NaN
# argument instead: a model the interpreter refuses as a NaN RHS then ran to
# completion compiled. Functions rather than a ternary, so each operand is
# evaluated once and the n-ary form (GH #556) nests calls instead of doubling
# the text per argument.
_MINMAX_C_LINES = (
    "#ifndef BNGSIM_MINMAX_DEFINED",
    "#define BNGSIM_MINMAX_DEFINED",
    "static double bngsim_max(double a, double b) { return (a < b) ? b : a; }",
    "static double bngsim_min(double a, double b) { return (b < a) ? b : a; }",
    "#endif",
)

# ExprTk's own functions that <math.h> has no name for, or has under the same
# name with other arithmetic (issue #1212). Each is a line-for-line transcription
# of its ``*_impl`` in third_party/exprtk/exprtk.hpp, or of the trinary node for
# inrange and iclamp, so a compiled rate law computes what the interpreter does
# down to the last bit: both sides build with -ffp-contract=off. These are the
# ones that read an argument more than once, or need a table; the rest are one
# expression each and are written in place by the C printer (bngsim/_expr_c.py).
#
# hypot and log2 are here although C has both, because C's are not ExprTk's:
# ExprTk's hypot is the unscaled sqrt(a*a + b*b), which overflows to inf at
# hypot(1e200, 1e200) where C's returns 1.4e200, and its log2 is log(v)/ln 2,
# which differs from C's log2 in the last place for some v. abs is here for the
# same reason (lanl/bngsim #1919): ExprTk's is (v < 0) ? -v : v, which keeps
# the sign of -0.0, so 1/abs(x) at x = -0.0 is -inf interpreted, where C's fabs
# gave +inf compiled.
#
# bngsim_ipow is no function of ExprTk's but its integer power (lanl/bngsim
# #1802): x^n for a constant integer n of at most 60 either way, which ExprTk
# computes as fast_exp<n>(x), not with std::pow. The two differ in the last bit
# at some x (for x^3, at 20 to 50% of the x tried). Cases 1 to 10 are fast_exp's
# specializations, each multiplied in its order; past 10 it is fast_exp's own
# loop. The C printers write it (bngsim._expr_c.int_power_c).
_EXPRTK_FUNCTION_C_LINES = (
    "#ifndef BNGSIM_EXPRTK_FUNCTIONS_DEFINED",
    "#define BNGSIM_EXPRTK_FUNCTIONS_DEFINED",
    "static double bngsim_abs(double v) { return (v < 0.0) ? -v : v; }",
    "static double bngsim_ipow(double v, int n) {",
    "    double v2, vk, l;",
    "    switch (n) {",
    "    case 1: return v;",
    "    case 2: return v * v;",
    "    case 3: return v * v * v;",
    "    case 4: v2 = v * v; return v2 * v2;",
    "    case 5: v2 = v * v; return (v2 * v2) * v;",
    "    case 6: vk = v * v * v; return vk * vk;",
    "    case 7: vk = v * v * v; return (vk * vk) * v;",
    "    case 8: v2 = v * v; vk = v2 * v2; return vk * vk;",
    "    case 9: v2 = v * v; vk = v2 * v2; return (vk * vk) * v;",
    "    case 10: v2 = v * v; vk = (v2 * v2) * v; return vk * vk;",
    "    default: break;",
    "    }",
    "    l = 1.0;",
    "    while (n) {",
    "        if (n % 2 == 1) { l *= v; --n; }",
    "        v *= v;",
    "        n /= 2;",
    "    }",
    "    return l;",
    "}",
    "static double bngsim_frac(double v) { return v - trunc(v); }",
    "static double bngsim_inrange(double lo, double x, double hi) {",
    "    return (x < lo) ? 0.0 : ((x > hi) ? 0.0 : 1.0);",
    "}",
    "static double bngsim_iclamp(double lo, double x, double hi) {",
    "    if ((x <= lo) || (x >= hi)) return x;",
    "    return (2.0 * x <= (hi + lo)) ? lo : hi;",
    "}",
    "static double bngsim_roundn(double v, double n) {",
    "    static const double p10[17] = {",
    "        1.0, 1.0E+001, 1.0E+002, 1.0E+003, 1.0E+004, 1.0E+005, 1.0E+006, 1.0E+007,",
    "        1.0E+008, 1.0E+009, 1.0E+010, 1.0E+011, 1.0E+012, 1.0E+013, 1.0E+014,",
    "        1.0E+015, 1.0E+016};",
    "    int i = (int)floor(n);",
    "    i = (i < 16) ? i : 16;",
    "    i = (0 < i) ? i : 0;",
    "    if (v < 0.0) return ceil((v * p10[i]) - 0.5) / p10[i];",
    "    return floor((v * p10[i]) + 0.5) / p10[i];",
    "}",
    "static double bngsim_root(double v, double n) {",
    "    if (v < 0.0)",
    "        return ((n == trunc(n)) && (fmod(n, 2.0) != 0.0)) ? -pow(fabs(v), 1.0 / n) : NAN;",
    "    return pow(v, 1.0 / n);",
    "}",
    "static double bngsim_sinc(double v) {",
    "    return (fabs(v) >= 2.220446049250313e-16) ? (sin(v) / v) : 1.0;",
    "}",
    "static double bngsim_equal(double a, double b) {",
    "    const double scale = bngsim_max(1.0, bngsim_max(fabs(a), fabs(b)));",
    "    return (fabs(a - b) <= (scale * 1e-10)) ? 1.0 : 0.0;",
    "}",
    "static double bngsim_not_equal(double a, double b) {",
    "    const double scale = bngsim_max(1.0, bngsim_max(fabs(a), fabs(b)));",
    "    return (fabs(a - b) > (scale * 1e-10)) ? 1.0 : 0.0;",
    "}",
    "static double bngsim_hypot(double a, double b) { return sqrt((a * a) + (b * b)); }",
    "#endif",
)

# What every generated source opens with: the portability macros, then the
# special functions C does not have.
_CODEGEN_PRELUDE_LINES = (
    _CODEGEN_MACRO_LINES + _MINMAX_C_LINES + _EXPRTK_FUNCTION_C_LINES + _SPECIAL_FUNCTION_C_LINES
)

# Every function the prelude defines, by name.
_PRELUDE_HELPERS = frozenset(
    re.findall(r"^static double (bngsim_\w+)\(", "\n".join(_CODEGEN_PRELUDE_LINES), re.MULTILINE)
)


def _chunk_threshold() -> int | None:
    """Reaction count at/above which to chunk, or None to disable chunking.

    ``BNGSIM_CODEGEN_CHUNK`` overrides: ``off``/``0``/``none``/``false`` disables;
    ``on``/``true`` forces chunking for any reaction count (threshold 1); a
    positive integer sets the threshold.
    """
    raw = os.environ.get("BNGSIM_CODEGEN_CHUNK", "").strip().lower()
    if not raw:
        return _DEFAULT_CHUNK_THRESHOLD
    if raw in ("off", "0", "none", "false"):
        return None
    if raw in ("on", "true"):
        return 1
    try:
        n = int(raw)
    except ValueError:
        _notices.log(
            logger,
            "config.ignored_setting",
            "Ignoring invalid BNGSIM_CODEGEN_CHUNK=%r; using default threshold %d",
            raw,
            _DEFAULT_CHUNK_THRESHOLD,
        )
        return _DEFAULT_CHUNK_THRESHOLD
    return None if n <= 0 else n


def _chunk_block_size() -> int:
    """Reactions per NOINLINE block (``BNGSIM_CODEGEN_CHUNK_SIZE`` override)."""
    raw = os.environ.get("BNGSIM_CODEGEN_CHUNK_SIZE", "").strip()
    if raw:
        try:
            n = int(raw)
            if n > 0:
                return n
        except ValueError:
            pass
        _notices.log(
            logger,
            "config.ignored_setting",
            "Ignoring invalid BNGSIM_CODEGEN_CHUNK_SIZE=%r; using %d",
            raw,
            _DEFAULT_CHUNK_SIZE,
        )
    return _DEFAULT_CHUNK_SIZE


def _should_chunk(n_reactions: int) -> bool:
    """Whether a body over ``n_reactions`` reactions should be split into blocks."""
    thr = _chunk_threshold()
    return thr is not None and n_reactions >= thr


def _emit_chunked_blocks(
    item_line_groups: list[list[str]],
    *,
    fn_prefix: str,
    signature_params: str,
    call_args: str,
    block_size: int,
    preamble: tuple[str, ...] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Split per-item C line-groups into NOINLINE helper functions.

    ``item_line_groups[i]`` is the list of C lines for one reaction (already
    indented; comments/blank lines included verbatim). Returns
    ``(block_defs, call_lines, proto_lines)``: ``block_defs`` are the complete
    helper definitions (emit at file scope, before the calling function);
    ``call_lines`` are the in-order calls (emit where the inline body used to be);
    ``proto_lines`` are forward declarations (emit before the calling function).

    The helpers have **external linkage** (not ``static``) and each is wrapped in
    ``_SHARD_BLOCK_OPEN``/``_SHARD_BLOCK_CLOSE`` sentinel comments so compile_rhs
    can lift the blocks into separate translation units and compile them in
    parallel (GH #160). The prototypes let the driver TU call the blocks once
    their definitions live in other units. A source carrying the sentinels still
    compiles as one TU (they are comments), so the serial path is unaffected.

    Items keep their original order and blocks are called in order, so any
    accumulation into a shared output array preserves the flat body's exact
    arithmetic order — the chunked RHS/sens is byte-identical to the flat one.
    """
    block_defs: list[str] = []
    call_lines: list[str] = []
    proto_lines: list[str] = []
    n_blocks = (len(item_line_groups) + block_size - 1) // block_size
    width = max(3, len(str(max(n_blocks - 1, 0))))
    for bi, start in enumerate(range(0, len(item_line_groups), block_size)):
        name = f"{fn_prefix}_{bi:0{width}d}"
        proto_lines.append(f"void {name}({signature_params});")
        block_defs.append(_SHARD_BLOCK_OPEN)
        block_defs.append(f"BNGSIM_NOINLINE void {name}({signature_params}) {{")
        for ln in preamble:
            block_defs.append(f"    {ln}")
        for grp in item_line_groups[start : start + block_size]:
            block_defs.extend(grp)
        block_defs.append("}")
        block_defs.append(_SHARD_BLOCK_CLOSE)
        call_lines.append(f"    {name}({call_args});")
    return block_defs, call_lines, proto_lines


def _emit_jacv_blocks_at_infinite_slopes(
    plain_groups: list[list[str]],
    body_groups: list[list[str]],
    *,
    signature_params: str,
    call_args: str,
    block_size: int,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Issue #1939: :func:`_emit_chunked_blocks` for a J·v with guarded groups.

    The blocks are the ones ``jacv_blk`` would be, by the same names. A block
    holding no guarded group is that block, called by both J·v. One holding a
    guarded group is written once, as an always-inline body taking
    ``at_infinite_slopes``, with two NOINLINE wrappers: ``jacv_blk_N`` passes 0
    and compiles to the block it was, ``jacv_blk_N_at_infinite_slopes`` passes 1.
    Returns ``(block_defs, call_lines, inf_call_lines, proto_lines)``."""
    block_defs: list[str] = []
    call_lines: list[str] = []
    inf_call_lines: list[str] = []
    proto_lines: list[str] = []
    n_blocks = (len(plain_groups) + block_size - 1) // block_size
    width = max(3, len(str(max(n_blocks - 1, 0))))
    for bi, start in enumerate(range(0, len(plain_groups), block_size)):
        name = f"jacv_blk_{bi:0{width}d}"
        plain = plain_groups[start : start + block_size]
        body = body_groups[start : start + block_size]
        proto_lines.append(f"void {name}({signature_params});")
        call_lines.append(f"    {name}({call_args});")
        block_defs.append(_SHARD_BLOCK_OPEN)
        if body == plain:
            block_defs.append(f"BNGSIM_NOINLINE void {name}({signature_params}) {{")
            block_defs.append("    double dv_dxj, contrib;")
            for grp in plain:
                block_defs.extend(grp)
            block_defs.append("}")
            inf_call_lines.append(f"    {name}({call_args});")
        else:
            inf = f"{name}_at_infinite_slopes"
            proto_lines.append(f"void {inf}({signature_params});")
            block_defs.extend((*_ALWAYS_INLINE_C, *_IS_INF_C))
            block_defs.append(
                f"static BNGSIM_ALWAYS_INLINE void {name}_body({signature_params}, "
                "const int at_infinite_slopes) {"
            )
            block_defs.append("    double dv_dxj, contrib;")
            for grp in body:
                block_defs.extend(grp)
            block_defs.append("}")
            block_defs.append(f"BNGSIM_NOINLINE void {name}({signature_params}) {{")
            block_defs.append(f"    {name}_body({call_args}, 0);")
            block_defs.append("}")
            block_defs.append(f"BNGSIM_NOINLINE void {inf}({signature_params}) {{")
            block_defs.append(f"    {name}_body({call_args}, 1);")
            block_defs.append("}")
            inf_call_lines.append(f"    {inf}({call_args});")
        block_defs.append(_SHARD_BLOCK_CLOSE)
    return block_defs, call_lines, inf_call_lines, proto_lines


# Shard-block signatures for the obs[] / func[] computation lifted off the driver
# (GH #165). An ``obs[i]`` is a linear combination of species, so an obs block
# needs only ``y``; a ``func[i]`` body may read params, species, observables,
# earlier functions, and dispatch a table function through ``data->tfun_eval``, so
# a func block also takes ``t``/``p``/``obs``/the user_data (cast to the RHS
# ``CodegenUserData`` typedef in the block preamble). func blocks are called in
# the same topological order the flat body uses, sharing the ``func`` array, so a
# later block reads earlier blocks' slots.
_OBS_BLK_SIG = "const double* y, double* obs"
_OBS_BLK_ARGS = "y, obs"
_FUNC_BLK_SIG = (
    "double t, const double* y, const double* p, const double* obs, double* func, void* user_data"
)
_FUNC_BLK_ARGS = "t, y, p, obs, func, user_data"
_FUNC_BLK_PREAMBLE = ("CodegenUserData* data = (CodegenUserData*)user_data;",)

# The same func-block split for the *sensitivity* RHS (GH #65), minus the
# ``user_data`` parameter. ``bngsim_codegen_sens_rhs`` is handed a
# ``CodegenSensUserData``, which carries no ``tfun_ctx``/``tfun_eval`` — so a
# whole-body table function (the one construct ``_emit_function_lines`` emits as
# ``data->tfun_eval(...)``) is unreachable from here. Rather than smuggle a
# second user-data shape through the ABI, ``_emit_sens_rhs_body`` declines a
# model whose df/dp needs a tfun-backed function value, mirroring
# ``_analyze_output_sens``'s embedded-tfun decline; the emitted blocks therefore
# never reference ``data``, and the parameter would only ever be dead weight.
_SENS_FUNC_BLK_SIG = "double t, const double* y, const double* p, const double* obs, double* func"
_SENS_FUNC_BLK_ARGS = "t, y, p, obs, func"
_SENS_FUNC_BLK_ARGS_NO_OBS = "t, y, p, NULL, func"


def _shard_value_lines(
    value_lines: list[str],
    *,
    chunk: bool,
    fn_prefix: str,
    signature_params: str,
    call_args: str,
    preamble: tuple[str, ...] = (),
) -> tuple[list[str], list[str]]:
    """Split an ``obs[]`` / ``func[]`` computation into a driver part + file-scope
    NOINLINE shard blocks (GH #165).

    ``value_lines`` is the ``_emit_observable_lines`` / ``_emit_function_lines``
    output: the array declaration first, then order-preserving ``X[i] = …;``
    assignments. Returns ``(in_func, file_scope)`` — the lines to emit *inside* the
    calling function (the declaration plus, chunked, calls to the fill blocks, or,
    flat, the inline assignments) and the lines to emit at *file scope* before that
    function (chunked: block prototypes + definitions; flat: empty).

    These large straight-line basic blocks are otherwise the serial driver wall at
    genome scale (each of the RHS, Jacobian, and outputs evaluators recomputes
    them). Lifting them into NOINLINE blocks lets the parallel shard compile
    (GH #160) split them across cores. The flat path is byte-identical to the
    inline emit, so every model below the chunk threshold is untouched.
    """
    if not value_lines:
        return [], []
    decl, assigns = value_lines[0], value_lines[1:]
    if not (chunk and assigns):
        return list(value_lines), []
    block_defs, call_lines, proto_lines = _emit_chunked_blocks(
        [[a] for a in assigns],
        fn_prefix=fn_prefix,
        signature_params=signature_params,
        call_args=call_args,
        block_size=_chunk_block_size(),
        preamble=preamble,
    )
    return [decl, *call_lines], [*proto_lines, "", *block_defs]


# ─── Expression scanning ────────────────────────────────────────────────


_PAREN = re.compile(r"[()]")


def _find_close_paren_strict(expr: str, open_pos: int) -> int:
    """Return the index of the ')' that matches '(' at ``expr[open_pos]``,
    or -1 if the parens are unbalanced.

    The callers (the derived-expression and switch-condition parsers, the JAX
    translator) need to fail loudly on unbalanced text, hence -1.

    It visits the parentheses alone: an inlined min() of two assignment rules
    runs to 11k characters, and a visit per character cost the state-switch
    scan 45 ms on BIOMD0000000385 (issue #1068).
    """
    depth = 1
    for m in _PAREN.finditer(expr, open_pos + 1):
        if m.group() == "(":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.start()
    return -1


# Python keywords (and a couple of always-reserved identifiers) that, when
# used as a BNGL parameter name, break sympy's ``parse_expr`` tokenizer.
# ``lambda`` is the canonical case (TokenError on "lambda *..."); the others
# raise plain SyntaxError. We alias all of them up-front so the Jacobian path
# can produce analytic chain-rule contributions for keyword-named primaries.
# Issue #27.
_PY_KEYWORD_PARAM_NAMES = frozenset(
    {
        "False",
        "None",
        "True",
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "finally",
        "for",
        "from",
        "global",
        "if",
        "import",
        "in",
        "is",
        "lambda",
        "nonlocal",
        "not",
        "or",
        "pass",
        "raise",
        "return",
        "try",
        "while",
        "with",
        "yield",
    }
)


def _alias_keyword_param(name: str) -> str:
    """Stable alias used when a BNGL primary parameter is named with a Python
    keyword. The alias is whole-word-substituted into the expression before
    ``parse_expr`` and round-tripped back to ``p[idx]`` after differentiation.

    **Which set of names to alias** (GH #108). There are two conventions, and the
    rule separating them is which printer the caller emits through:

    * ``_alias_keyword_param(n) if n in _PY_KEYWORD_PARAM_NAMES else n`` — Python
      keywords only. Correct wherever the derivative is printed by
      :func:`bngsim._jacobian.sympy_to_c`, whose ``resolve`` callback maps every
      symbol to a C reference itself and so never lets sympy print a name at all.
      Aliasing is then needed only to get *into* sympy, which is what
      ``parse_expr``'s tokenizer refuses.
    * :func:`_sympy_symbol_alias_map` — Python keywords **and** C reserved words.
      Required only where ``sp.ccode`` does the printing, because it renames a
      symbol whose name is a C reserved word (``const`` → ``const_``) and the
      name-keyed round trip back to ``p[idx]`` then misses it.

    ``sp.ccode`` is reached from exactly one place in the package —
    :func:`_direct_derived_partials`, which prepares its expression through
    :func:`_prepare_derived_expr` and therefore the wide map. So the narrow sites
    are correct rather than lucky, and ``TestIssue108TheAliasingRule`` asserts
    both halves: that every ``ccode`` call site prepares through the wide map,
    and that a model whose parameter is named ``const``/``restrict``/``int``
    emits byte-identical C to its ordinary-named twin on every emission path.
    """
    return f"_BNG_KW_{name}"


# Identifiers that sympy's C code printer *renames on output*: a symbol whose
# name is in ``CodePrinter.reserved_words`` is printed with the printer's
# ``reserved_word_suffix`` ("_") appended, so ``Symbol("const")`` comes back out
# of ``sp.ccode`` as ``const_``. Nothing downstream declares ``const_``, so the
# name-keyed round-trip below never rewrites it to ``p[idx]`` and the emitted
# sensitivity RHS fails to compile with "use of undeclared identifier". A BNGL
# parameter named ``const`` is real (``ode/pulses_demo_fixed.bngl``), so alias
# these the same way Python keywords are aliased — the alias is not reserved, so
# it survives ccode verbatim and round-trips by name.
#
# This is sympy's own list (1.14 ``C89CodePrinter.reserved_words``, unchanged in
# the C99/C11 subclasses) plus the C99/C11 keywords sympy does not list. Listing
# a name sympy would *not* have mangled is harmless — it just takes the alias
# path — so the superset is the safe direction. ``test_derived_param_jacobian``
# asserts this stays a superset of whatever sympy's table actually holds.
_C_RESERVED_PARAM_NAMES = frozenset(
    {
        # sympy C89CodePrinter.reserved_words
        "auto",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "entry",
        "enum",
        "extern",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        # C99 / C11 keywords absent from sympy's table
        "_Alignas",
        "_Alignof",
        "_Atomic",
        "_Bool",
        "_Complex",
        "_Generic",
        "_Imaginary",
        "_Noreturn",
        "_Static_assert",
        "_Thread_local",
    }
)


def _sympy_symbol_alias_map(referenced: list[str]) -> dict[str, str] | None:
    """Map each referenced primary parameter name to the sympy symbol name that
    stands in for it while differentiating.

    A name is aliased when leaving it as-is would break the parse-differentiate-
    print round trip:

    * **Python keywords** (issue #27) — ``parse_expr`` cannot tokenize them.
    * **C reserved words** — ``sp.ccode`` renames the symbol on output
      (``const`` → ``const_``), so the printed partial no longer carries a name
      the caller can map back to ``p[idx]``.

    Every other name maps to itself, so expressions over ordinary parameter
    names differentiate and print exactly as before.

    Returns ``None`` if two distinct parameters would share a symbol name (a
    model with both ``const`` and ``_BNG_KW_const``): the round trip could not
    tell them apart, and silently merging them would corrupt the chain rule.
    """
    out = {
        p: (
            _alias_keyword_param(p)
            if p in _PY_KEYWORD_PARAM_NAMES or p in _C_RESERVED_PARAM_NAMES
            else p
        )
        for p in referenced
    }
    if len(set(out.values())) != len(out):
        return None
    return out


def _substitute_symbols_once(c_str: str, replacements: dict[str, str]) -> str:
    """Whole-word-replace every key of ``replacements`` in ``c_str`` in a
    **single** left-to-right pass.

    Applying the replacements one regex at a time is wrong: each rewrite injects
    ``p[idx]`` into the string, and a later pattern can match *inside* text an
    earlier one just wrote. A model with a parameter literally named ``p``
    (``ode/localfunc_2.bngl``) hits this — ``k`` → ``p[0]`` first, then ``\\bp\\b``
    matches the ``p`` of ``p[0]`` and yields ``p[1][0]``, which fails to compile
    with "subscripted value is not an array". One alternation pass never
    revisits substituted text, so injected array references are inert.

    Longest names first so a name that is a prefix of another still loses to the
    longer match (belt-and-suspenders over the ``\\b`` anchors).
    """
    if not replacements:
        return c_str
    pattern = "|".join(re.escape(k) for k in sorted(replacements, key=len, reverse=True))
    return re.sub(rf"\b(?:{pattern})\b", lambda m: replacements[m.group(0)], c_str)


def _split_top_level_commas(s: str) -> list[str]:
    """Split ``s`` on top-level (paren-depth-zero) commas. No comma → one part."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                # Unbalanced — bail out and let the caller deal with it.
                return [s]
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _depth0_token_spans(s: str, tokens: tuple[tuple[str, bool], ...]) -> list[tuple[int, int]]:
    """Spans of every ``tokens`` occurrence at paren depth 0 in ``s``.

    ``tokens`` is ``(text, is_word)``; a word token additionally requires
    identifier boundaries so ``land`` / ``orbit`` are not split. Longer
    spellings are listed first so ``&&`` is never mistaken for two ``&``.
    """
    spans: list[tuple[int, int]] = []
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "(":
            depth += 1
            i += 1
            continue
        if c == ")":
            depth -= 1
            if depth < 0:
                return []  # unbalanced — leave the string alone
            i += 1
            continue
        matched = 0
        if depth == 0:
            for tok, is_word in tokens:
                if not s.startswith(tok, i):
                    continue
                if is_word:
                    before = s[i - 1] if i else ""
                    after = s[i + len(tok)] if i + len(tok) < n else ""
                    if (before.isalnum() or before == "_") or (after.isalnum() or after == "_"):
                        continue
                matched = len(tok)
                break
        if matched:
            spans.append((i, i + matched))
            i += matched
        else:
            i += 1
    return spans if depth == 0 else []


# ─── ExprTk spellings that C and Python read differently (issue #734) ─────
#
# ExprTk and the two languages the emitters target disagree about three
# spellings, and every emitter copies operators through as text:
#
#   * a lone ``=`` (and ``<>``) is equality in ExprTk; in C ``=`` is assignment,
#     which compiles and overwrites the live parameter array;
#   * ExprTk has no decrement, so ``--x`` is ``-(-x)``; in C it decrements ``x``;
#   * ExprTk puts all six relationals on ONE left-associative level, so
#     ``a==b<1`` is ``(a==b)<1`` (BNG2.pl parenthesises it that way too). C binds
#     ``<`` before ``==`` and reads ``a==(b<1)``; Python/sympy reads a chained
#     comparison, ``a==b and b<1``.
#
# ``_normalize_exprtk_operators`` rewrites all three into the one spelling every
# target reads as ExprTk does, and runs where text enters the C translator and
# both sympy parsers. BNG2.pl, SBML and Antimony never write any of them (every
# relational comes parenthesised), so their text passes through byte-identical.
# The SBML writer runs it too, and needs more on top: libsbml's parseL3Formula
# drops the brackets around a relational's relational operand, so the writer
# also writes each truth value a relational compares as a number,
# ``piecewise(1, cond, 0)`` (issue #1499).

_EXPRTK_RELATIONALS: tuple[tuple[str, bool], ...] = (
    ("==", False),
    ("!=", False),
    ("<=", False),
    (">=", False),
    ("<", False),
    (">", False),
)
# What binds looser than a relational in ExprTk: a relational chain never spans
# one of these. Longest spellings first, as ``_depth0_token_spans`` requires.
_EXPRTK_BELOW_RELATIONAL: tuple[tuple[str, bool], ...] = (
    (",", False),
    ("&&", False),
    ("||", False),
    ("&", False),
    ("|", False),
    ("?", False),
    (":", False),
    ("nand", True),
    ("xnor", True),
    ("and", True),
    ("nor", True),
    ("xor", True),
    ("or", True),
)
_LONE_EQUALS_RE = re.compile(r"(?<![=!<>:])=(?!=)")
_SIGN_RUN_RE = re.compile(r"([-+])(?=[-+])")
_RELATIONAL_CHAR_RE = re.compile(r"[<>=!]")
_QUOTED_SPAN_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
_QUOTE_PLACEHOLDER_RE = re.compile("\x01(\\d+)\x02")


def _normalize_exprtk_operators(expr: str) -> str:
    """``expr`` with ExprTk's reading of ``=``, ``<>``, ``--`` and relational
    chains made explicit, so C and sympy read it as ExprTk does (issue #734).

    Quoted text (a ``tfun`` file name) is left alone. Text with no relational
    character, no ``=`` and no run of signs -- nearly every rate law -- returns
    unchanged without a scan.
    """
    if "'" in expr or '"' in expr:
        # Mask each quoted span with a placeholder, normalize the whole string,
        # then put the quoted text back. Normalizing the unquoted pieces one at a
        # time split the parentheses at every quote, and the relational-chain
        # pass declines unbalanced text, so no chain in an expression carrying a
        # quoted string was ever rewritten (issue #823). A placeholder rather
        # than a same-length mask, because the rewrites below change lengths.
        # A quote with no partner matches nothing and is read as plain text.
        quoted: list[str] = []

        def _mask(m: re.Match) -> str:
            quoted.append(m.group(0))
            return f"\x01{len(quoted) - 1}\x02"

        masked = _QUOTED_SPAN_RE.sub(_mask, expr)
        if quoted:
            out = _normalize_exprtk_operators(masked)
            return _QUOTE_PLACEHOLDER_RE.sub(lambda m: quoted[int(m.group(1))], out)
    if not (_RELATIONAL_CHAR_RE.search(expr) or _SIGN_RUN_RE.search(expr)):
        return expr
    s = _LONE_EQUALS_RE.sub("==", expr).replace("<>", "!=")
    s = _SIGN_RUN_RE.sub(r"\1 ", s)
    return _parenthesize_relational_chains(s)


# What ends the operand of a `%`: an operator that binds looser than `*`,
# `/` and `%` do, or a comma.
_LOOSER_THAN_PRODUCT = frozenset("<>=!&|?:;,")
_LOOSER_WORDS = frozenset(("and", "or", "xor", "nand", "nor", "xnor"))
_NUMBER_BEFORE_EXPONENT = re.compile(r"(?<![A-Za-z0-9_.])(?:\d+\.?\d*|\.\d+)[eE]$")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# ExprTk groups with all three kinds of bracket.
_BRACKET_CLOSES = {"(": ")", "[": "]", "{": "}"}
_CLOSING_BRACKETS = frozenset(_BRACKET_CLOSES.values())


class _UnbalancedBrackets(Exception):
    """A bracket in a text :func:`_spell_mod` reads has no partner of its kind."""


def _spell_mod(text: str, call: str = "mod") -> str:
    """*text* with each ``a % b`` written ``mod(a, b)``, or *call* in place of ``mod``.

    ExprTk's ``%`` on doubles is ``std::fmod``, which is its ``mod()`` too, so
    the two read the same everywhere. C has no ``%`` on doubles. The stop and
    root scanners of :mod:`bngsim._switch_sensitivity` read named calls only
    (``_STEP_CALL``), and a pulse written with the operator got no stop on a
    clock and no root on a counter, and was stepped over: Y = 0 for 3.93
    (issue #1127). ``%`` binds like ``*`` and ``/``, from the left, and tighter
    than ``+`` and ``-``: ``a*b % c - d`` is ``mod(a*b, c) - d``. Quoted text
    (a ``tfun`` file name) is left alone, and so is a text whose brackets do
    not pair up, which ExprTk would not compile either.

    The test for ``%`` comes before the cache, so the bodies without one,
    nearly all of them, are not hashed into it: a model with more functions
    than the cache holds evicted every entry on every scan of its bodies.
    """
    if "%" not in text:
        return text
    return _spell_mod_cached(text, call)


@functools.lru_cache(maxsize=16384)
def _spell_mod_cached(text: str, call: str = "mod") -> str:
    try:
        out, _ = _spell_mod_from(text, 0, None, call)
    except _UnbalancedBrackets:
        return text
    return out


def _spell_mod_from(text: str, i: int, closer: str | None, call: str = "mod") -> tuple[str, int]:
    """:func:`_spell_mod` of *text* from *i* to *closer*, the bracket that
    closes it (``None``: the end of the text)."""
    out: list[str] = []
    chain: list[tuple[str, str]] = []  # (operator before it, factor) in one product
    op, factor = "", ""

    def close_chain() -> None:
        nonlocal op, factor
        chain.append((op, factor))
        if any(o == "%" for o, _ in chain):
            lead = chain[0][1][: len(chain[0][1]) - len(chain[0][1].lstrip())]
            trail = factor[len(factor.rstrip()) :]
            acc = chain[0][1].strip()
            for o, f in chain[1:]:
                acc = f"{call}({acc}, {f.strip()})" if o == "%" else f"{acc}{o}{f.strip()}"
            out.append(lead + acc + trail)
        else:
            out.append("".join(o + f for o, f in chain))
        chain.clear()
        op, factor = "", ""

    n = len(text)
    while i < n:
        c = text[i]
        if c in _BRACKET_CLOSES:
            inner, i = _spell_mod_from(text, i + 1, _BRACKET_CLOSES[c], call)
            factor += c + inner + _BRACKET_CLOSES[c]
            continue
        if c in _CLOSING_BRACKETS:
            if c != closer:
                raise _UnbalancedBrackets
            close_chain()
            return "".join(out), i + 1
        if c in "'\"":
            end = text.find(c, i + 1)
            end = n if end < 0 else end + 1
            factor += text[i:end]
            i = end
            continue
        if c == "*" and text.startswith("**", i):
            factor += "**"
            i += 2
            continue
        if c in "*/%":
            chain.append((op, factor))
            op, factor = c, ""
            i += 1
            continue
        if c in "+-":
            before = factor.rstrip()
            if (
                before
                and not before.endswith(("^", "**"))
                and not (_NUMBER_BEFORE_EXPONENT.search(before))
            ):
                close_chain()
                out.append(c)
                i += 1
                continue
            factor += c
            i += 1
            continue
        if c in _LOOSER_THAN_PRODUCT:
            close_chain()
            out.append(c)
            i += 1
            continue
        word = _WORD.match(text, i) if c.isalpha() or c == "_" else None
        if word:
            if word.group() in _LOOSER_WORDS and factor.strip():
                close_chain()
                out.append(word.group())
            else:
                factor += word.group()
            i = word.end()
            continue
        factor += c
        i += 1
    if closer is not None:
        raise _UnbalancedBrackets
    close_chain()
    return "".join(out), n


def _parenthesize_relational_chains(s: str) -> str:
    """Left-associate every run of two or more relationals within one operand.

    One pass over the string with a stack of paren levels: each level tracks the
    start of its current operand (reset at a comma, a logical connective or a
    ternary mark) and the relational operators seen in it. A run ``x0 op1 x1 op2
    x2 ... opk xk`` becomes ``((x0 op1 x1) op2 x2) ... opk xk`` by inserting k-1
    ``(`` at the operand's start and a ``)`` before op2..opk -- insertions only,
    so the text between them is untouched and the pass is linear.
    """
    rel_positions = _depth0_like_all_levels(s)
    if not rel_positions:
        return s
    inserts: dict[int, str] = {}
    for start, ops in rel_positions:
        if len(ops) < 2:
            continue
        inserts[start] = inserts.get(start, "") + "(" * (len(ops) - 1)
        for op_start in ops[1:]:
            inserts[op_start] = ")" + inserts.get(op_start, "")
    if not inserts:
        return s
    out: list[str] = []
    for i, c in enumerate(s):
        if i in inserts:
            out.append(inserts[i])
        out.append(c)
    if len(s) in inserts:
        out.append(inserts[len(s)])
    return "".join(out)


def _depth0_like_all_levels(s: str) -> list[tuple[int, list[int]]]:
    """Every operand of ``s``, at every paren depth, that holds two or more
    relationals: ``(operand_start, [start of each relational])``. The operand
    start skips leading spaces, so the inserted ``(`` hugs the text."""
    n = len(s)
    # Per open level: [operand start, relational op starts]
    stack: list[list] = [[0, []]]
    found: list[tuple[int, list[int]]] = []

    def close_operand(level: list) -> None:
        if len(level[1]) >= 2:
            found.append((level[0], level[1]))

    def operand_start(i: int) -> int:
        while i < n and s[i] == " ":
            i += 1
        return i

    stack[0][0] = operand_start(0)
    i = 0
    while i < n:
        c = s[i]
        if c == "(":
            stack.append([operand_start(i + 1), []])
            i += 1
            continue
        if c == ")":
            if len(stack) == 1:
                return []  # unbalanced: leave the text to fail where it would have
            close_operand(stack.pop())
            i += 1
            continue
        matched = 0
        for tok, is_word in _EXPRTK_BELOW_RELATIONAL:
            if s.startswith(tok, i):
                if is_word:
                    before = s[i - 1] if i else ""
                    after = s[i + len(tok)] if i + len(tok) < n else ""
                    if before.isalnum() or before == "_" or after.isalnum() or after == "_":
                        continue
                matched = len(tok)
                break
        if matched:
            close_operand(stack[-1])
            stack[-1][0] = operand_start(i + matched)
            stack[-1][1] = []
            i += matched
            continue
        for tok, _ in _EXPRTK_RELATIONALS:
            if s.startswith(tok, i):
                stack[-1][1].append(i)
                i += len(tok)
                break
        else:
            i += 1
    if len(stack) != 1:
        return []
    close_operand(stack[0])
    return found


# Names reserved in derived-parameter preparation (historical sympy local-dict
# collision names, kept refused so primary/derived role errors stay explicit).
_DERIVED_RESERVED_NAMES = frozenset(
    {"Piecewise", "And", "Or", "Not", "Eq", "Ne", "True", "False", "mratio"}
)


def _derived_rate_constant_decline(name: str, expr: str, reason: str) -> str:
    """The decline reason for a derived rate constant that would not
    differentiate (issue #56), phrased for
    :func:`_warn_functional_sens_rhs_refused`."""
    return f"the derived rate constant {name} = {expr!r} could not be differentiated ({reason})"


def _warn_chain_rule_dropped(expr: str, referenced: list[str], reason: str) -> None:
    """Report a derived-parameter expression whose chain rule could not be
    differentiated even though it *does* reference primary parameters.

    Used on the initial-condition seeding path, where — unlike the sensitivity
    RHS — there is nothing to fall back to: the seed ∂x_i(0)/∂primary is either
    computed here or left at zero. Issue #56: the caller reads a missing partial
    as a real zero, indistinguishable from a primary that genuinely does not
    appear, so this warning is the only signal that separates the two cases.

    It is deliberately not an exception. The seeding scan covers every
    parameter-referenced initial condition in the model, most of which have
    nothing to do with the requested sensitivity parameters, and raising would
    refuse models that simulate correctly today.
    """
    _notices.log(
        logger,
        "sens.chain_rule_dropped",
        "Forward sensitivity: could not differentiate the derived parameter "
        "expression %r (%s). The chain rule through it is dropped, so "
        "sensitivities w.r.t. %s will read as exactly zero along this path "
        "even if they are not.",
        expr,
        reason,
        ", ".join(sorted(referenced)),
    )


def _inline_derived_param_refs(
    expr: str,
    derived_exprs: dict[str, str],
    max_passes: int = 64,
) -> str:
    """Recursively inline references to *derived* (ConstantExpression)
    parameters in ``expr`` until only primary parameters remain.

    ``derived_exprs`` maps each derived parameter name to its defining
    expression string. A derived parameter whose expression references another
    derived parameter — e.g. a detailed-balance constraint ``a2prime =
    f(a1prime)`` where ``a1prime = kcr`` — is flattened here so the caller sees
    an expression in primary parameters only (issue #41).

    **Do not flatten in order to differentiate** (GH #99). The substitution is
    exponential in the depth of the DAG: in ``ode/synthesis_v3`` a 43-character
    derived parameter flattens to 20 KB, its dependent to 40 KB, and a single
    ``sp.diff`` on the result never returns. The forward-sensitivity chain rule
    — which is what #41 added this for — now walks the DAG instead
    (:func:`_derived_param_jacobian_dag` and its numeric twin), reaching the
    same nested parameters from the expressions as written. What remains here is
    the *textual* use: deciding whether a switch-time threshold ultimately
    mentions a parameter at all, where nothing is differentiated and the
    flattened string is only scanned.

    Each substitution is whole-word (``\\b``-anchored) and parenthesized to
    preserve operator precedence. The per-pass scan first checks which derived
    names are actually present, so the overwhelmingly common single-level case
    (an expression already in primaries) returns after one tokenize with the
    string untouched — byte-identical to the pre-#41 output. A bounded pass
    count guards against reference cycles in an ill-formed .net: if a derived
    name still remains after ``max_passes``, the string is returned as-is and
    the caller's free-symbol check falls back to the no-analytic-Jacobian path.
    """
    if not derived_exprs:
        return expr
    s = expr
    for _ in range(max_passes):
        present = {t for t in re.findall(r"[A-Za-z_]\w*", s)} & derived_exprs.keys()
        if not present:
            break
        # Longest names first so an outer name is never partially rewritten by a
        # shorter one sharing a prefix (belt-and-suspenders over the \b anchors).
        for name in sorted(present, key=len, reverse=True):
            s = re.sub(rf"\b{re.escape(name)}\b", f"({derived_exprs[name]})", s)
    return s


def _check_derivation_deadline(deadline: float | None) -> None:
    """Raise :class:`_DerivationBudgetExceeded` if the build-time symbolic
    derivation has run past ``deadline`` (GH #90).

    ``deadline`` is a :func:`bngsim._jacobian._derivation_clock` reading, or
    ``None`` for unbounded — which is what every caller outside the sensitivity
    build passes, so this is a no-op for them. One spelling for every check site
    so the sensitivity budget cannot drift from the Jacobian's, whose
    per-observable check (``_jacobian.differentiate_rate_law``) this mirrors.

    It is asked on entry to each differentiation, so it is where sympy is loaded,
    off the budget's clock (issue #2101).
    """
    if deadline is None:
        return
    from bngsim._jacobian import (
        _derivation_clock,
        _DerivationBudgetExceeded,
        _load_derivation_modules,
    )

    _load_derivation_modules()
    if _derivation_clock() > deadline:
        raise _DerivationBudgetExceeded


def _sens_derivation_deadline(n_species: int) -> float | None:
    """Absolute deadline for one sensitivity-RHS build, a reading of
    :func:`bngsim._jacobian._derivation_clock`, or ``None`` when the budget is
    disabled (GH #90).

    Resolved once per :func:`generate_sens_from_model` call and threaded down, so
    every ``sp.diff`` on the ∂f/∂p path shares a single wall-clock bound instead of
    each site getting its own.
    """
    from bngsim._jacobian import _derivation_clock, _sens_derivation_budget_s

    budget = _sens_derivation_budget_s(n_species=n_species)
    # Issue #2101: on the clock that leaves out sympy's loading, which an
    # all-Elementary build never does.
    return None if budget is None else _derivation_clock() + budget


def _sens_budget_cache_tag() -> str:
    """Cache-key fragment for an explicitly overridden sensitivity derivation
    budget (GH #90), or ``""`` when the env var is unset.

    The budget decides whether a model gets an analytic sensitivity RHS at all, so
    it belongs in the key of any cache that is not content-addressed on the
    generated source — the structural key :func:`compute_model_codegen_hash`
    (issue #174), which keys on the model's *structure*. Without it a build made
    under a deliberately tight budget would be served back to one made without it,
    the same trap ``functional_sens_rhs_enabled`` already sidesteps (GH #67).
    Empty when unset, so the default key — and every ``.so`` already cached — is
    byte-identical to before.

    The tag alone did not make an expiry cache-safe: the budget is wall-clock, so
    a model that derives near the limit can emit on one run and decline on the
    next, and whichever came first was what the cache held. A build cut by any
    budget is now kept under its source's hash instead (:func:`_clock_cut_build`,
    issue #2101).
    """
    from bngsim._jacobian import _SENS_BUDGET_ENV

    raw = os.environ.get(_SENS_BUDGET_ENV)
    return "" if raw is None else f":sens_budget={raw.strip().lower()}"


#: Issue #2101: ``{model key: artifact}`` for the builds this process made that a
#: derivation budget cut, which the cache keeps under their source's hash. A later
#: build of the same model in this process takes the artifact from here, as it
#: would a cache hit under the model's key, and does not derive again: it is the
#: next process that tries again. One entry per model key, a path each.
_clock_cut_builds: dict[str, Path] = {}


def _clock_cut_build(model, cuts_before: int, emit_output_sens: bool) -> bool:
    """Whether a derivation budget ran out on the build that began when this
    thread's count of them was *cuts_before* (issue #2101).

    Any budget, not only the default one: each is wall-clock, so how far a
    derivation gets before it depends on the machine and its load whatever the
    number of seconds. The output-sensitivity analysis is memoized on the model,
    and the build that reads it may not be the one that ran it, so its own record
    says whether it was cut.
    """
    from bngsim._jacobian import _budget_cuts

    if _budget_cuts() != cuts_before:
        return True
    if not emit_output_sens:
        return False
    return bool(_analyze_output_sens(model).get("budget_cut"))


def _sens_budget_decline_reason(n_species: int, progress: str) -> str:
    """The decline reason for a build-time ∂f/∂p derivation that ran past its
    budget (GH #90), phrased for :func:`_warn_functional_sens_rhs_refused`.

    A budget expiry is reported through that same channel as every other decline
    rather than one of its own, and names both how far the derivation got and the
    override — the alternative to declining is a build that appears to hang, which
    is the whole point of the budget.
    """
    from bngsim._jacobian import _SENS_BUDGET_ENV, _sens_derivation_budget_s

    budget = _sens_derivation_budget_s(n_species=n_species)
    return (
        f"the build-time ∂f/∂p derivation exceeded its {budget:g}s budget "
        f"({progress}); set {_SENS_BUDGET_ENV} to raise or disable it (seconds, or "
        "inf/none/0 for unbounded)"
    )


def _output_sens_derivation_steps(
    relevant: set[int],
    n_syms: list[int],
    derived_exprs: dict[str, str],
    param_names: set[str],
) -> int:
    """How much sympy the #198 analysis is about to run, in steps (GH #97).

    One step per expression parsed, plus one per (expression, symbol it directly
    references) pair — over both phases the analysis runs: the derived-parameter
    chain rule (``∂p_d/∂primary``) and the per-function partials (``∂f/∂s``).
    ``n_syms`` is the per-function referenced-symbol count the reference-graph pass
    already tokenized for, so the function half costs nothing beyond a set
    intersection there and — the point — needs no sympy to know how much sympy is
    coming.

    The parse term is what makes this a good predictor rather than a rough one.
    Counting only the pairs charges nothing for ``_exprtk_to_sympy`` and
    ``sympy_to_c``, which run per *expression*, so a corpus model whose functions
    each read one symbol looked twice as expensive per unit as one whose functions
    read ten. Over the BioModels models above the knee, adding it takes the
    measured spread from 1.2-11.0 ms to 0.9-5.5 ms per unit — the difference
    between ~4x and ~9x headroom under the same slope.

    An upper bound, not an identity: sympy's ``free_symbols`` can be a subset (a
    symbol that cancels out of the parsed expression takes no ``diff``). A budget
    wants the bound in that direction — over-counting buys time, and the quantity
    is a *size* proxy, not an accounting.

    The derived half became a tight bound with GH #99. It counts one parse per
    derived expression and one ``diff`` per symbol that expression *names*, which
    is what the DAG walk now does; before, the phase differentiated each derived
    parameter's whole DAG flattened into one expression, so the count bore no
    fixed relation to the work — and on ``ode/synthesis_v3`` the work was
    unbounded.
    """
    n = len(relevant) + len(derived_exprs)
    for i in relevant:
        n += n_syms[i]
    for expr in derived_exprs.values():
        n += len(set(re.findall(r"[A-Za-z_]\w*", expr)) & param_names)
    return n


def _output_sens_derivation_deadline(n_steps: int = 0) -> float | None:
    """Absolute deadline (a ``_derivation_clock`` reading) for one #198 output-sensitivity
    analysis, or ``None`` when the budget is disabled (GH #97).

    Resolved once per :func:`_analyze_output_sens` — which is memoized on the
    model, so once per model — and threaded down, so every ``sp.diff`` on the
    ``d func/dθ`` path shares a single wall-clock bound. ``n_steps`` is
    :func:`_output_sens_derivation_steps`' count of the sympy to come.

    Deliberately a **separate** deadline from :func:`_sens_derivation_deadline`'s,
    even though both read ``BNGSIM_SENS_DERIV_BUDGET_S``. The two phases run on the
    same build, so one deadline would let a slow ∂f/∂p starve this one — and that
    is measured, not hypothetical: ``BIOMD0000000497`` spends 8.1 s in ∂f/∂p and
    19.2 s here, so a shared 20 s deadline would leave this phase 11.9 s for 19.2 s
    of work and cut a model that today derives in full. Sharing would have been a
    behaviour change on real corpus models, which is exactly what #90 avoided.
    """
    from bngsim._jacobian import _derivation_clock, _output_sens_derivation_budget_s

    budget = _output_sens_derivation_budget_s(n_steps=n_steps)
    # Issue #2101: on the clock that leaves out sympy's loading.
    return None if budget is None else _derivation_clock() + budget


def _output_sens_budget_reason(progress: str, n_steps: int = 0) -> str:
    """The per-function ``unsupported`` reason for a #198 output-sensitivity
    derivation that ran past its budget (GH #97).

    Carried on the function's ``func_info`` exactly like an undifferentiable
    construct's reason: the emitted C gets a NaN sentinel and the ``Result`` raises
    this string when a selector asks for that function's sensitivity. It names how
    far the analysis got and the override, because unlike a construct reason this
    one is about the clock, and re-running with a bigger budget is the fix.
    """
    from bngsim._jacobian import _SENS_BUDGET_ENV, _output_sens_derivation_budget_s

    budget = _output_sens_derivation_budget_s(n_steps=n_steps)
    # Finite by construction (an unbounded budget never expires); phrased without
    # the number rather than crashing if the env var moved mid-analysis.
    limit = "its budget" if budget is None else f"its {budget:g}s budget"
    return (
        f"the build-time d(function)/dθ derivation exceeded {limit} ({progress}); "
        f"set {_SENS_BUDGET_ENV} to raise or disable it (seconds, or inf/none/0 "
        "for unbounded)"
    )


def _compute_derived_param_jacobian(
    expr: str,
    primary_param_names: set,
    param_idx: dict,
    derived_exprs: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Compute ∂(expr)/∂primary as a C source string for each primary that
    appears in ``expr``.

    Used to chain-rule through a derived (ConstantExpression) rate-constant
    parameter ``p_d = expr`` where ``expr`` is an arbitrary arithmetic
    expression in primary parameter names. Returns ``None`` if sympy is
    unavailable or the expression cannot be parsed; the caller then treats
    ``p_d`` as an independent rate constant (``∂p_d/∂primary = 0``).

    ``derived_exprs`` (optional) maps every derived parameter name to its
    defining expression. When supplied, a nested derived reference in ``expr``
    is chain-ruled through rather than rejected (issue #41), so ``p_d = f(p_e)``
    with ``p_e`` itself derived still yields the full chain rule — see
    :func:`_derived_param_jacobian_dag` for how the DAG is walked (GH #99).
    Omitting it (or passing ``None``) preserves the pre-#41 behavior of
    rejecting any non-primary free symbol.

    Two preprocessing passes (issues #27, #56) widen the set of expressions that
    yield an analytic Jacobian instead of the silent zero-contribution fallback
    — the ExprTk-to-sympy surface rewrite and the parameter-name aliasing. Both
    live in :func:`_prepare_derived_expr`, which is where they are described and
    where the numeric twin picks them up from too.

    A ``None`` here is indistinguishable downstream from a genuine zero, so
    callers that cannot afford that ambiguity use
    :func:`_derived_param_jacobian_checked` instead, which also reports *why*
    (issue #56).

    Returns
    -------
    dict[str, str] or None
        ``{primary_name: c_expr_for_partial}`` covering every primary whose
        partial derivative is non-zero. Primary names appearing in the C
        expression have already been rewritten as ``p[idx]``.
    """
    return _derived_param_jacobian_checked(expr, primary_param_names, param_idx, derived_exprs)[0]


def _derived_param_jacobian_checked(
    expr: str,
    primary_param_names: set,
    param_idx: dict,
    derived_exprs: dict[str, str] | None = None,
    deadline: float | None = None,
    cache: dict[str, tuple[dict[str, str] | None, str | None]] | None = None,
    name: str | None = None,
    include_derived: bool = False,
) -> tuple[dict[str, str] | None, str | None]:
    """:func:`_compute_derived_param_jacobian`, plus the reason it gave up.

    Returns ``(jacobian, failure_reason)``. ``failure_reason`` is ``None`` when
    the Jacobian was computed *and* when the expression legitimately has no
    partial to compute (it references no primary at all, e.g. ``_rateLaw1 = 2``);
    it is a human-readable string only when a real chain-rule contribution was
    lost. Issue #56: those two outcomes are both ``jacobian is None``, and the
    sensitivity RHS reads that as ``∂p_d/∂primary = 0`` — so a caller that emits
    an analytic sensitivity RHS must refuse the whole RHS on a failure (falling
    back to CVODES' correct-but-slower internal difference quotient) rather than
    ship a gradient component that is confidently, exactly wrong.

    ``deadline`` (GH #90) is a ``_jacobian._derivation_clock`` reading bounding the caller's
    whole build-time derivation. It is checked on entry to every expression the
    DAG walk visits (parsing one is itself unbounded work) and again before each
    ``sp.diff``, so a single pathological expression overshoots by at most one
    partial. Expiry raises :class:`bngsim._jacobian._DerivationBudgetExceeded`
    rather than returning a reason: it is a property of the *build*, not of this
    expression, and it must unwind past the per-expression caches to decline the
    whole model. Callers that pass no deadline (the default) never see it.

    ``cache`` (GH #99) is an optional ``{derived_name: (jacobian, reason)}`` map
    shared across a caller's loop over many derived parameters, so a DAG node is
    differentiated once for the whole build rather than once per parameter that
    reaches it. Pass one from any loop; omit it and the walk still memoizes
    within this single call. ``name`` is the derived parameter ``expr`` defines,
    when it is one: it puts the top-level result in that same cache, and starts
    the cycle guard's stack, so a loop over every derived parameter costs one
    derivation per DAG node rather than two.

    ``include_derived`` (issue #912) also reports the partial with respect to
    each *derived* parameter the walk passes through, keyed by its name. A
    requested derived parameter is a sensitivity coordinate of its own: it is
    held where it is set and everything defined from it follows. Its column
    therefore needs ``∂expr/∂p_e`` for every ``expr`` that reaches ``p_e``, and
    a table keyed by primaries alone left that column without its rate term. A
    cache is good for one value of the flag only.
    """
    s = expr.strip()
    if not s:
        return None, None
    _check_derivation_deadline(deadline)
    # Issue #2101: sympy is loaded off every budget's clock, also where this is
    # asked with no deadline of its own during a budgeted build (a derived
    # Michaelis-Menten constant).
    from bngsim._jacobian import _load_derivation_modules

    _load_derivation_modules()
    try:
        import sympy  # noqa: F401
    except ImportError:
        # No sympy at all is an environment fact, not a property of this
        # expression — every derived parameter is affected equally and the
        # caller's own sympy import has already failed.
        return None, None

    memo = {} if cache is None else cache
    if name is not None and name in memo:
        return memo[name]
    result = _derived_param_jacobian_dag(
        s,
        set(primary_param_names),
        param_idx,
        derived_exprs or {},
        deadline,
        memo,
        () if name is None else (name,),
        include_derived,
    )
    if name is not None:
        memo[name] = result
    return result


def _derived_param_jacobian_dag(
    expr: str,
    primary_names: set[str],
    param_idx: dict,
    derived_exprs: dict[str, str],
    deadline: float | None,
    cache: dict[str, tuple[dict[str, str] | None, str | None]],
    stack: tuple[str, ...],
    include_derived: bool = False,
) -> tuple[dict[str, str] | None, str | None]:
    """``∂expr/∂primary`` for every primary ``expr`` reaches, by walking the
    derived-parameter DAG instead of flattening it (GH #99).

    Issue #41 reached a *nested* derived parameter by textually inlining it —
    and everything it depends on — before handing one expression to sympy. That
    is exponential in the depth of the DAG: in
    ``ode/synthesis_v3`` a 43-character derived parameter inlines to 20 KB, its
    dependent to 40 KB, and because the nesting lands in an *exponent* the single
    ``sp.diff`` on the result never returns (and, being one uninterruptible sympy
    call, is immune to #97's wall-clock budget).

    So take the derivative where it is small and compose:

        ∂p_d/∂primary = (∂p_d/∂primary)_direct
                        + Σ_k (∂p_d/∂s_k)·(∂s_k/∂primary)

    over the derived parameters ``s_k`` that ``p_d`` names *directly*. Each
    factor is a partial of an as-written expression, so the sympy stays on
    43-character inputs (8.0 ms for the whole of ``Fh``, against a derivation
    that does not finish); ``∂p_d/∂s_k`` prints ``s_k`` as ``p[idx]``, which the
    runtime already holds because the emitted value code reads a derived
    parameter from the same slot. This is the shape ``_functional_dfdp_terms``
    has always used for a rate law that names a derived parameter — this
    function was the one place that still flattened.

    ``cache`` memoizes each derived parameter's completed table, so a diamond in
    the DAG is differentiated once. ``stack`` is the chain of derived names
    currently being expanded: re-entering one is a reference cycle in an
    ill-formed ``.net`` (what ``_inline_derived_param_refs``' ``max_passes``
    bound guarded against), reported as a reason rather than recursed into.

    Keys are sorted, and a single-level expression takes no composition at all,
    so a derived parameter already written in primaries emits byte-identical C
    to the pre-#99 flattening path.

    With ``include_derived`` each derived parameter on the way is a key as
    well: its own direct partial, plus the composition through whatever sits
    between it and ``expr`` (issue #912).
    """
    direct, reason = _direct_derived_partials(
        expr, primary_names, derived_exprs.keys(), param_idx, deadline
    )
    if reason is not None or not direct:
        return None, reason

    terms: dict[str, list[str]] = {}
    for name, d_c in direct.items():
        if name not in derived_exprs:
            terms.setdefault(name, []).append(d_c)
            continue
        if name in stack:
            return None, f"reference cycle through the derived parameter {name!r}"
        if include_derived:
            terms.setdefault(name, []).append(d_c)
        hit = cache.get(name)
        if hit is None:
            hit = _derived_param_jacobian_dag(
                derived_exprs[name],
                primary_names,
                param_idx,
                derived_exprs,
                deadline,
                cache,
                stack + (name,),
                include_derived,
            )
            cache[name] = hit
        sub, why = hit
        if why is not None:
            # A lost sub-Jacobian is a lost chain rule for every primary that
            # reaches it, and the caller reads a missing partial as a hard zero
            # (issue #56) — so it fails the whole expression, not just this term.
            return None, f"through the derived parameter {name!r}: {why}"
        for prim, sub_c in (sub or {}).items():
            terms.setdefault(prim, []).append(f"({d_c})*({sub_c})")

    out = {prim: " + ".join(t) for prim, t in sorted(terms.items())}
    return (out or None), None


class _PreparedDerivedExpr(NamedTuple):
    """A derived-parameter expression parsed and ready to differentiate."""

    referenced: list[str]
    """Parameter names the expression names directly, sorted — its
    differentiation variables."""
    sym_name_of: dict[str, str]
    """Parameter name → the sympy symbol name standing in for it."""
    sym_map: dict
    """Sympy symbol name → the ``sp.Symbol`` bound for it."""
    sym_expr: object
    """The parsed sympy expression."""


_WORD_RUN_RE = re.compile(r"\w+")
_HAS_NON_WORD_RE = re.compile(r"\W")


class _ScalarNames:
    """A set of names as the lookup :func:`_insert_implicit_products` takes,
    each one a variable, without a dict built per expression."""

    __slots__ = ("names",)

    def __init__(self, names):
        self.names = names

    def __bool__(self) -> bool:
        return bool(self.names)

    def get(self, name: str):
        return (name, True) if name in self.names else None


def _products_written_out(expr: str, scalars=None) -> str:
    """*expr* with the products ExprTk reads between operands written side by
    side spelled with ``*`` (:func:`_insert_implicit_products`), for a reader
    that scans it for names or hands it to sympy: ``2j`` holds no word ``j``,
    and to Python it is an imaginary number. *scalars* are the names that are
    variables (a set, or a :class:`_ScalarNames`); with none, only the pairs the
    lexer multiplies are written. A text the pass declines is returned as it
    is, for the reader to decline in its own words."""
    if not expr:
        return expr
    if isinstance(scalars, (set, frozenset)):
        scalars = _ScalarNames(scalars)
    if scalars and scalars.get("time") is not None and _NUMBER_GLUED_TO_TIME.search(expr):
        return expr
    try:
        return _insert_implicit_products(expr, scalars)
    except CodegenDeclined:
        return expr


# A number written against the name `time`. The engine renames the clock at a
# word boundary before ExprTk splits the pair, so in a model with a scalar
# named `time`, `2time` is twice the clock and `2 time` twice the scalar.
# Written out, both would read as the scalar: such a text is left as it is.
_NUMBER_GLUED_TO_TIME = re.compile(r"[\d.]time\b")


def _names_referenced_in(text: str, names) -> list[str]:
    """Sorted members of ``names`` that occur in ``text`` as whole words.

    Equivalent to ``sorted(n for n in names if re.search(rf"\\b{re.escape(n)}\\b",
    text))``, but linear in ``len(text)`` rather than a fresh regex per candidate
    name — which is what it costs at scale, because a model's parameter count
    outruns ``re``'s internal 512-pattern cache and every search then *recompiles*
    its pattern. Smith_BMCSystBiol2013 (922 parameters, 89 derived expressions)
    compiled ~82,000 throwaway patterns here per pass, ~0.9 s of a 1.9 s
    ``Simulator(...)`` construction (GH #165).

    The equivalence: a name made only of word characters matches ``\\bname\\b``
    exactly when it is one of ``text``'s maximal ``\\w+`` runs — the ``\\b``
    anchors say precisely that the characters either side are not word characters
    — so one tokenizing pass answers the question for every such name at once. A
    name carrying a non-word character (no SBML or BNGL identifier does, but
    nothing here guarantees it) is not a maximal run and cannot be found that
    way, so those names keep the per-name search.
    """
    return _names_referenced_in_split(text, *_split_word_names_of(frozenset(names)))


def _split_word_names(names) -> tuple[frozenset[str], tuple[str, ...]]:
    """Partition ``names`` into the ones a tokenizing pass can find, and the rest.

    See ``_names_referenced_in`` for the equivalence this rests on. Split out so a
    caller asking the same question of *many* texts against one fixed name set
    pays this O(#names) walk once instead of once per text — the whole point of
    GH #165, which a per-text call would hand straight back (GH #181).
    """
    word = frozenset(n for n in names if not _HAS_NON_WORD_RE.search(n))
    return word, tuple(n for n in names if n not in word)


@functools.lru_cache(maxsize=8)
def _split_word_names_of(names: frozenset[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    """``_split_word_names`` paid once per name set (issue #2099).

    ``_prepare_derived_expr`` asks about every derived expression of a model
    against the same name set, and split per call, the walk (one regex search per
    name) was paid once per expression: 1,100 times over 8,350 names on
    Froehlich_CellSystems2018. Keyed on the set's contents, so a caller that
    builds a new set per call still hits; that build, its hash and the key's
    comparison are what each call still pays, a sixth of the walk's cost. Up to
    eight name sets are kept, about one per model.
    """
    return _split_word_names(names)


def _names_referenced_in_split(
    text: str, word_names: frozenset[str], exotic_names: tuple[str, ...]
) -> list[str]:
    """``_names_referenced_in`` with the ``_split_word_names`` partition hoisted out."""
    referenced = {t for t in _WORD_RUN_RE.findall(text) if t in word_names}
    referenced.update(n for n in exotic_names if re.search(rf"\b{re.escape(n)}\b", text))
    return sorted(referenced)


# An identifier and whether a call's `(` follows it. The lookbehind keeps the
# exponent of a numeric literal (`1e5`, `2.5E-3`) from reading as a name. Shared
# with _switch_sensitivity._parse_clock_expr, which binds bare names the same
# way for the same reason (issue #757), so the two cannot drift.
_DERIVED_BARE_NAME = re.compile(r"(?<![\w.])([A-Za-z_]\w*)(\s*\()?")


def _read_derived_expr(
    expr: str,
    primary_names: AbstractSet[str],
    derived_names,
    allow_no_reference: bool = False,
) -> tuple[tuple[Node, list[str], dict[str, str]] | None, str | None]:
    """The part of :func:`_prepare_derived_expr` that needs no SymPy: the
    expression's tree, the parameters it names, and the name each goes by in
    SymPy, or why it is declined.

    Apart so that :func:`_plain_arithmetic_value`, which works a threshold's
    value out without SymPy, reads an expression through the very steps the
    preparation does, and declines what it declines: a name the preparation
    reserves, two names on one alias. A second reading of its own would be the
    twin that drifts (GH #108).

    Returns ``((tree, referenced, sym_name_of), None)``, or ``(None, reason)``
    with the reasons, and the ``(None, None)`` of an expression that names no
    parameter, that :func:`_prepare_derived_expr` documents.
    """
    from bngsim._expr_sympy import _UnionSymbols, parse_for_sympy

    # Parse through the one expression tree (issue #2047): handles implicit
    # products, operator spellings, `%` as fmod, nested `if()`, and boolean
    # coercions without string preprocessors or `parse_expr`. Avoid copying
    # ``primary_names`` on every call (issue #2099).
    derived_set = (
        derived_names if isinstance(derived_names, (set, frozenset)) else set(derived_names)
    )
    diff_names = _UnionSymbols(primary_names, derived_set)
    try:
        tree = parse_for_sympy(expr, symbols=diff_names)
    except ExpressionSyntaxError as exc:
        if not allow_no_reference:
            primary_set = (
                primary_names
                if isinstance(primary_names, (set, frozenset))
                else frozenset(primary_names)
            )
            if not _names_referenced_in(expr, primary_set | derived_set):
                return None, None
        return None, f"{type(exc).__name__}: {exc}"

    referenced = sorted(
        {
            n.name
            for n in walk(tree)
            if (isinstance(n, Sym) or (isinstance(n, Call) and not n.args))
            and n.name in diff_names
        }
    )
    if not referenced and not allow_no_reference:
        return None, None  # names no parameter — a genuine zero, not a failure

    # A parameter named like one of the reserved sympy names is refused so
    # primary/derived role errors stay explicit.
    if not _DERIVED_RESERVED_NAMES.isdisjoint(referenced):
        kind = (
            "a derived"
            if any(
                name not in primary_names for name in referenced if name in _DERIVED_RESERVED_NAMES
            )
            else "a primary"
        )
        return None, f"{kind} parameter shadows a sympy name"

    sym_name_of = _sympy_symbol_alias_map(referenced)
    if sym_name_of is None:
        return None, "two parameters collide on the same sympy alias"

    return (tree, referenced, sym_name_of), None


def _prepare_derived_expr(
    expr: str,
    primary_names: AbstractSet[str],
    derived_names,
    allow_no_reference: bool = False,
) -> tuple[_PreparedDerivedExpr | None, str | None]:
    """Parse a derived-parameter expression into sympy, ready for ``sp.diff``
    w.r.t. every parameter it names directly.

    The single preparation sequence shared by the C-emitting chain rule
    (:func:`_direct_derived_partials`), its numeric twin
    (:func:`_direct_derived_partials_numeric`), and the threshold *evaluation*
    that :func:`_derived_expr_value_numeric` backs — which differ only in what
    they do with the parsed expression. Sharing it is the point: this pipeline
    has picked up fixes one site at a time before (#27's keyword aliasing, #56's
    logical rewrite, #105's alias map on the threshold value), and a fix that
    lands on one twin and not the other reads downstream as a hard zero (GH #108).

    Two preprocessing passes (issues #27, #56) widen the set of expressions that
    yield an analytic Jacobian instead of the silent zero-contribution fallback:

    1. The ExprTk surface syntax is rewritten for sympy by
       :func:`_preprocess_derived_expr`: BNGL ``if(c, t, f)`` becomes
       ``Piecewise((t, c), (f, True))`` so sympy differentiates the conditional
       analytically (the boundary delta is sympy's standard Piecewise
       convention), ``^`` becomes ``**``, and logical operators become sympy
       ``And``/``Or``/``Not`` calls. Without the logical rewrite a *compound*
       condition — ``if((sel>=1)&&(sel<10), kA, kB)``, in any of ExprTk's six
       spellings — failed to parse and its whole chain rule was silently zeroed
       (issue #56).
    2. Parameter names that would not survive the parse-differentiate-print
       round trip are aliased to safe placeholders — Python keywords (e.g.
       ``lambda`` in ``ode/scaling_example.bngl``, which ``parse_expr`` cannot
       tokenize) and C reserved words (which ``sp.ccode`` renames on output).

    ``derived_names`` are differentiation variables here just like the primaries
    (GH #99): the caller chain-rules through them rather than inlining them, so
    a nested derived parameter is an ordinary symbol rather than an unresolved
    one.

    Returns ``(prepared, None)``, ``(None, None)`` when the expression names no
    parameter at all (a genuine zero, nothing to differentiate), or
    ``(None, reason)`` when a real partial was lost.

    ``allow_no_reference`` prepares that no-parameter expression instead of
    declining it, for the caller that wants its *value* rather than its
    derivative: ``time >= 2*3600`` has no partial worth reporting but does have a
    crossing time. The differentiating callers keep the default, so an expression
    with nothing to differentiate still returns before the parse — which is what
    keeps an unparseable constant a genuine zero for them rather than a new
    failure reason.
    """
    import sympy as sp

    from bngsim._expr_sympy import to_sympy
    from bngsim._jacobian import without_hypot_guard

    read, reason = _read_derived_expr(expr, primary_names, derived_names, allow_no_reference)
    if read is None:
        return None, reason
    tree, referenced, sym_name_of = read

    sym_map: dict[str, sp.Symbol] = {sym_name_of[p]: sp.Symbol(sym_name_of[p]) for p in referenced}
    try:
        sym_expr = without_hypot_guard(to_sympy(tree, derived=True, symbol_alias=sym_name_of))
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"

    # Reject if the expression introduced any free symbol that is neither a
    # primary nor a derived parameter (a species name reached through a
    # threshold expression, say — out of scope for this chain rule).
    allowed_sym_names = {sym_name_of[p] for p in referenced}
    free = {str(sym) for sym in sym_expr.free_symbols}
    if not free.issubset(allowed_sym_names):
        return None, f"unresolved symbol(s) {sorted(free - allowed_sym_names)}"

    return _PreparedDerivedExpr(referenced, sym_name_of, sym_map, sym_expr), None


# What sympy answers with when it has no derivative for a function: an
# unevaluated ``Derivative`` object rather than an expression or an exception.
# ``d/dP floor(P)`` is ``Derivative(floor(P), P)``, and ``ceil``, ``sign`` and
# any function sympy does not know all behave the same way.
#
# That answer is honest — a value that steps as a parameter moves has no useful
# derivative with respect to it — but taking it at face value is not safe:
# ``float(Derivative(floor(P), P).evalf())`` recurses until Python raises
# ``RecursionError``, which is not one of the exceptions the callers here expect,
# so the whole codegen pass died with a stack overflow instead of declining the
# expression (issue #441). Whether it crashed depended on the shape of the
# expression: ``floor(P)`` crashed while ``floor(P)*7`` came back as a clean
# refusal, because a bare ``Derivative`` recurses where a product containing one
# raises ``TypeError`` first.
#
# Asked structurally rather than by function name, so a spelling nobody thought
# to list is covered too, and asked before the value is taken rather than caught
# after it, since a crash is not a decline.
_STEP_DERIVATIVE_REASON = (
    "sympy left the derivative unevaluated, which is its answer whenever it has "
    "no derivative to give: a value that steps rather than moves, such as "
    "floor(), ceil() or sign(), or mratio() differentiated in its first or "
    "second argument, which has no closed form"
)


def _is_truth_value(sym_expr) -> bool:
    """Whether the whole expression is a logical operation (``j and k``,
    ``not(j)``). The engine's value is then 0 or 1, constant in every
    parameter between its switches: a zero partial, where sympy's derivative
    of the unevaluated ``And`` came back 1. A bare comparison is not one of
    these: the switch-time scan hands its thresholds through the same parse."""
    import sympy as sp

    return isinstance(sym_expr, sp.logic.boolalg.BooleanFunction) and not isinstance(
        sym_expr, sp.core.relational.Relational
    )


def _derivative_is_unevaluated(deriv) -> bool:
    """Whether sympy left any part of ``deriv`` as an unevaluated ``Derivative``
    (see :data:`_STEP_DERIVATIVE_REASON`)."""
    import sympy as sp

    return bool(deriv.has(sp.Derivative))


def _guard_zero_base(deriv, raised: list | None = None):
    """*deriv* with the emitters' zero-base rewrites applied (issue #720).

    The same :func:`bngsim._jacobian._emitter_rewrites` pass ``sympy_to_c``
    runs, so ``P**e*log(P)`` and ``e*P**e/P`` take their limit at ``P = 0``
    instead of evaluating to NaN. A rewrite that raises, or that folds a
    non-finite atom back in (issue #541), leaves *deriv* as it was: the guard
    is an improvement where it applies, never a new failure. *raised* collects
    the exception of a rewrite that raised, for a caller that keeps the result.
    """
    from bngsim._jacobian import _emitter_rewrites, _folds_nonfinite

    try:
        guarded = _emitter_rewrites(deriv)
    except Exception as exc:  # noqa: BLE001 - keep the unguarded derivative
        if raised is not None:
            raised.append(exc)
        return deriv
    return deriv if _folds_nonfinite(guarded) else guarded


# The engine's rint, mod and frac, which numpy and sympy each define otherwise
# (issue #1800). ``rint`` is BNG's floor(x + 0.5), a half rounded up
# (expr_compat::rint in src/expression.cpp, issue #771), where numpy's rint
# rounds a half to even; ``mod`` and the ``%`` operator are ExprTk's std::fmod,
# whose sign follows the first argument, where numpy's mod and sympy's Mod are
# floored; ``frac`` is ExprTk's x - trunc(x), where sympy's frac is
# x - floor(x). The C twin and the JAX RHS already read them so; a derived
# parameter's value and partials read them here, so a seed takes the value the
# run starts from.
_ENGINE_ROUNDING_NAMES = ("__bngsim_rint__", "__bngsim_fmod__", "__bngsim_frac__")


def _engine_rint(x):
    import numpy as np

    return np.floor(x + 0.5)


def _engine_frac(x):
    import numpy as np

    return x - np.trunc(x)


def _engine_fmod(a, b):
    import numpy as np

    return np.fmod(a, b)  # C's fmod, exactly


# For lambdify: each class below prints as its name, which this binds.
_ENGINE_ROUNDING_NUMPY = dict(
    zip(_ENGINE_ROUNDING_NAMES, (_engine_rint, _engine_fmod, _engine_frac), strict=True)
)


def _engine_double(x):
    """The double the engine reads for the sympy number *x*, or None if *x* is
    not a number.

    parse_expr keeps a literal of 16 or more digits at 56+ bits, and float() of
    that rounds twice, which can land on a tie: rint(8192.499999999999) read
    8193, where strtod, and so the engine, reads 8192.499999999998 and gives
    8192. A literal's own digits, which str() gives back, are read once, as
    :func:`bngsim._jacobian.builtin_shadow_bindings` reads them for round()."""
    import sympy as sp

    if not x.is_Number:
        return None
    if x.is_Float and x._prec > 53:
        text = str(x)
        if sp.Float(text, precision=x._prec) == x:
            return float(text)
    try:
        return float(x)
    except (OverflowError, TypeError, ValueError):
        return None


@functools.cache
def _engine_rounding_classes():
    """sympy functions for the engine's rint, mod and frac.

    Each folds a numeric argument at once, as the engine computes it: the
    double the engine reads (:func:`_engine_double`), then BNG's
    floor(x + 0.5), C's fmod (``math.fmod`` is exact, where
    ``a - b*trunc(a/b)`` is not when ``a/b`` rounds to a whole number), or
    x - trunc(x). None has a derivative, so ``diff`` leaves each unevaluated,
    as sympy left the names they replace: the callers' handling of a step is
    unchanged."""
    import math

    import sympy as sp

    def number(v):
        if math.isnan(v):
            return sp.nan
        if math.isinf(v):
            return sp.oo if v > 0 else -sp.oo
        return sp.Float(v)

    class Rint(sp.Function):
        nargs = 1

        @classmethod
        def eval(cls, x):
            v = _engine_double(x)
            if v is None:
                return None
            return number(v if math.isinf(v) or math.isnan(v) else math.floor(v + 0.5))

    class Fmod(sp.Function):
        nargs = 2

        @classmethod
        def eval(cls, a, b):
            fa, fb = _engine_double(a), _engine_double(b)
            if fa is None or fb is None:
                return None
            if fb == 0 or math.isinf(fa) or math.isnan(fa) or math.isnan(fb):
                # C's fmod is nan here (fmod(a, inf) is a). Left unevaluated: a
                # folded nan absorbs the expression around it, whose partials
                # then read as a real zero where the value does not evaluate.
                return None
            return number(math.fmod(fa, fb))

    class Frac(sp.Function):
        nargs = 1

        @classmethod
        def eval(cls, x):
            v = _engine_double(x)
            if v is None:
                return None
            # A non-finite argument is left unevaluated, as mod's is above.
            return number(v - math.copysign(math.trunc(v), v)) if math.isfinite(v) else None

    def _eval_evalf(self, prec):
        # An argument that is a number but no sympy Number (_pi*2, sqrt(2)):
        # evalf gives its digits, and the fold above takes it from there. Left
        # to sympy, frac(_pi) evaluated its own way and rint and mod not at all.
        args = [
            a if a.is_Number else getattr(a, "_eval_evalf", lambda _p: None)(prec)
            for a in self.args
        ]
        if any(a is None or not a.is_Number for a in args):
            return None
        out = self.func(*args)
        return out if out.is_Number else None  # a non-finite case stays as it is

    for cls, name in zip((Rint, Fmod, Frac), _ENGINE_ROUNDING_NAMES, strict=True):
        cls.__name__ = name
        cls._eval_evalf = _eval_evalf
    return Rint, Fmod, Frac


def engine_rounding_bindings() -> dict:
    """``{name: sympy function}`` for a ``parse_expr`` ``local_dict``, bound before
    the parse so sympy never folds a constant ``frac(-2.5)`` its own way."""
    rint, fmod, frac = _engine_rounding_classes()
    return {"rint": rint, "mod": fmod, "frac": frac, fmod.__name__: fmod}


def _tie_weighted(prep):
    """*prep*'s expression with each ``min`` / ``max`` over a parameter it names
    in its #1126 twin, so a tie of n arguments weighs 1 in all, as it does in a
    rate law's ``∂f/∂p``. sympy's d/da Max(a1, …, an) weighs each tied argument
    a half, so ``kd = 10*max(q, q*a, q*b)`` at a = b = 1 gave dkd/dq = 15 for 10
    (issue #1530). A tie of two slopes is a kink, whose parameter is refused in
    :mod:`bngsim._parameter_kinks`. ``abs`` is left as it was: sympy's
    derivative of it over these plain symbols is unevaluated, and declines."""
    from bngsim._jacobian import _prepare_kinks

    return _prepare_kinks(prep.sym_expr, set(prep.sym_name_of.values()), abs_twin=False)


def _tie_weighted_diff(sym_expr, sym):
    """∂*sym_expr*/∂*sym* of a :func:`_tie_weighted` expression, each twin back
    to its call and each tie's step to the ``Piecewise`` the printers spell."""
    import sympy as sp

    from bngsim._jacobian import _finish_kinks

    return _finish_kinks(sp.diff(sym_expr, sym))


def _direct_derived_partials(
    expr: str,
    primary_names: set[str],
    derived_names,
    param_idx: dict,
    deadline: float | None,
) -> tuple[dict[str, str] | None, str | None]:
    """``∂expr/∂s`` as a C source string for every parameter ``expr`` names
    **directly** — primary or derived alike, with no inlining.

    The one sympy round trip in the DAG walk above: parse
    (:func:`_prepare_derived_expr`), differentiate w.r.t. each referenced name,
    print as C, and rewrite the (possibly aliased) symbols back to ``p[idx]``. A
    derived name is an ordinary differentiation variable here, and prints as the
    ``p[idx]`` slot the runtime already keeps its value in;
    :func:`_derived_param_jacobian_dag` supplies its ``∂s_k/∂primary``.

    Returns ``({name: c_expr}, None)`` over the names with a non-zero partial,
    ``(None, None)`` when the expression names no parameter at all (a genuine
    zero), or ``(None, reason)`` when a real partial was lost.
    """

    _check_derivation_deadline(deadline)

    prep, reason = _prepare_derived_expr(expr, primary_names, derived_names)
    if prep is None:
        return None, reason
    if _is_truth_value(prep.sym_expr):
        return None, None

    # For round-tripping the ccode output: map each (possibly-aliased) sympy
    # symbol name back to ``p[idx]`` using the ORIGINAL parameter's index.
    # Applied as one pass (see :func:`_substitute_symbols_once`) so the ``p[idx]``
    # text a rewrite injects is never itself rewritten by a parameter named ``p``.
    cref_of_sym: dict[str, str] = {
        prep.sym_name_of[p]: f"p[{param_idx[p]}]" for p in prep.referenced if p in param_idx
    }

    result: dict[str, str] = {}
    sym_expr = _tie_weighted(prep)
    for p_name in prep.referenced:
        _check_derivation_deadline(deadline)
        deriv = _tie_weighted_diff(sym_expr, prep.sym_map[prep.sym_name_of[p_name]])
        if deriv == 0:
            continue
        if _derivative_is_unevaluated(deriv):
            # ``sp.ccode`` refuses this object too, so the model declined either
            # way. Asking first is what makes the reason readable, since it is
            # published with the run's df/dp verdict (issue #438).
            return None, _STEP_DERIVATIVE_REASON
        # The emitters' zero-base guards (#310/#317/#333/#388), which bare
        # sp.ccode skipped: d(E^n)/dn printed as pow(E,n)*log(E) and d(E^n)/dE
        # as n*pow(E,n)/E, both NaN at E = 0, so every sensitivity run on such
        # a model was refused while the same law written inline in a Functional
        # rate was right (issue #720). The printing itself is sp.ccode's, but
        # for integers, which print as double literals (_term_order.ccode).
        deriv = _guard_zero_base(deriv)
        try:
            # sp.ccode, with a sum's terms in an order that does not follow the
            # hash seed (issue #550).
            c_str = _term_order.ccode(deriv)
        except Exception as exc:
            # A derivative sympy cannot render as C (an un-inlined user function
            # call, erf, DiracDelta, ...). Refuse the whole expression rather
            # than emit a partial chain rule — and never let it escape, since an
            # exception here aborts the entire codegen build.
            return None, f"not expressible in C ({exc})"
        result[p_name] = _substitute_symbols_once(c_str, cref_of_sym)
    return (result or None), None


# A failure of the stack or of memory says where the call was made from, not
# what the expression is: what it leaves behind is not kept.
_PASSING_FAILURES = (RecursionError, MemoryError)


class _CompiledPartials:
    """The partials of one derived expression, ready to evaluate at any
    parameter point in IEEE double arithmetic, as the C twin computes them
    (issue #720).

    The guarded forms divide through by the base, so at a zero base they read
    ``pow(0, -k)``: C takes that to ``inf`` and ``1/inf`` to 0, the limit, while
    sympy's ``subs``/``evalf`` takes it to ``zoo`` and the sum to NaN, or leaves a
    ``zoo`` that ``float()`` refuses. The first disagreed with the C twin at a
    removable singularity (d/dE of ``E^n/(E^n+h^n)`` at E = 0, n = 2: 0 in C,
    NaN here); the second made a genuinely infinite partial (d/dE of ``E^n`` at
    n = 0.5) a *dropped* one, which the event-threshold detector reads as
    dt*/dp = 0. Evaluated the way C does, the first is 0 and the second ``inf``,
    which the run refuses by name. Anything numpy cannot evaluate (an engine
    function it has no name for) goes through sympy as before.

    One ``lambdify`` answers for every partial of the expression, built at the
    first evaluation: each carries its own copy of numpy's namespace, about
    14 kB, which one per partial multiplied. A partial the shared one cannot
    give is evaluated on its own, numpy first and then sympy.
    """

    __slots__ = ("names", "derivs", "_live", "_syms", "_fn", "_tried", "_single")

    def __init__(self, partials):
        self.names = tuple(name for name, _ in partials)
        # None for a derivative sympy left unevaluated.
        self.derivs = tuple(deriv for _, deriv in partials)
        self._live = tuple(i for i, d in enumerate(self.derivs) if d is not None)
        free = set().union(*(self.derivs[i].free_symbols for i in self._live))
        self._syms = sorted(free, key=str)
        self._fn = None
        self._tried = False
        self._single: dict[int, tuple[list, Callable | None]] = {}

    @staticmethod
    def _lambdify(syms, what):
        import sympy as sp

        # rint, mod and frac bound at the parse: the engine's (#1800).
        return sp.lambdify(syms, what, modules=[_ENGINE_ROUNDING_NUMPY, "numpy"])

    def _alone(self, i: int, subs: dict) -> float:
        """Partial *i* by itself: numpy, and whatever numpy cannot evaluate
        through sympy."""
        import numpy as np

        deriv = self.derivs[i]
        kept = self._single.get(i)
        if kept is None:
            syms = sorted(deriv.free_symbols, key=str)
            try:
                kept = (syms, self._lambdify(syms, deriv))
            except _PASSING_FAILURES:
                kept = None
            except Exception:  # noqa: BLE001 - the sympy route below says why, if it fails
                kept = (syms, None)
            if kept is not None:
                self._single[i] = kept
        if kept is not None and kept[1] is not None:
            try:
                with np.errstate(all="ignore"):
                    # numpy scalars, not Python floats: `0.0 ** -0.5` raises in
                    # Python and is inf in numpy, as in C.
                    return float(kept[1](*[np.float64(subs[s]) for s in kept[0]]))
            except Exception:  # noqa: BLE001 - the sympy route below says why, if it fails
                pass
        return float(deriv.subs(subs).evalf())

    def values(self, subs: dict) -> list[tuple[str, float | Exception | None]]:
        """``(name, value)`` for each partial at the point *subs*: a float,
        ``None`` for a derivative sympy left unevaluated, or the ``TypeError``
        or ``ValueError`` of one that is not a number there."""
        import numpy as np

        if not self._tried and self._live:
            try:
                self._fn = self._lambdify(self._syms, [self.derivs[i] for i in self._live])
                self._tried = True
            except _PASSING_FAILURES:
                pass
            except Exception:  # noqa: BLE001 - each partial is then evaluated alone
                self._tried = True
        together: dict[int, Any] = {}
        if self._fn is not None:
            try:
                with np.errstate(all="ignore"):
                    got = self._fn(*[np.float64(subs[s]) for s in self._syms])
                together = dict(zip(self._live, got, strict=True))
            except Exception:  # noqa: BLE001 - each partial is then evaluated alone
                together = {}
        out: list[tuple[str, float | Exception | None]] = []
        for i, name in enumerate(self.names):
            if self.derivs[i] is None:
                out.append((name, None))
                continue
            try:
                try:
                    if i not in together:
                        raise LookupError(i)
                    val = float(together[i])
                except Exception:  # noqa: BLE001 - this partial alone, as it was read before
                    val = self._alone(i, subs)
            except (TypeError, ValueError) as exc:
                out.append((name, exc))
                continue
            out.append((name, val))
        return out


class _DirectPartialsSymbolic(NamedTuple):
    """What :func:`_direct_derived_partials_numeric` works out from an
    expression's text and the parameter names alone."""

    reason: str | None
    symbols: tuple[tuple[str, object], ...]
    """``(parameter name, its sympy symbol)`` for each parameter the
    expression names."""
    partials: _CompiledPartials | None
    """Over the names with a non-zero derivative, in the order of the names
    referenced; ``None`` for an expression with nothing to differentiate, or
    one that could not be read (``reason`` then says why)."""


class _NotKept(Exception):
    """Carries an entry out of the cache that is not to remember it."""

    def __init__(self, entry: _DirectPartialsSymbolic):
        super().__init__()
        self.entry = entry


@functools.lru_cache(maxsize=2048)
def _kept_direct_partials(
    expr: str, primary_names: frozenset[str], derived_names: frozenset[str]
) -> _DirectPartialsSymbolic:
    prep, reason = _prepare_derived_expr(expr, primary_names, derived_names)
    if prep is None:
        entry = _DirectPartialsSymbolic(reason, (), None)
        if reason is not None and reason.startswith(
            tuple(f"{kind.__name__}:" for kind in _PASSING_FAILURES)
        ):
            raise _NotKept(entry)
        return entry
    if _is_truth_value(prep.sym_expr):
        return _DirectPartialsSymbolic(None, (), None)
    partials: list[tuple[str, object]] = []
    raised: list[Exception] = []
    sym_expr = _tie_weighted(prep)
    for p_name in prep.referenced:
        deriv = _tie_weighted_diff(sym_expr, prep.sym_map[prep.sym_name_of[p_name]])
        if deriv == 0:
            continue
        if _derivative_is_unevaluated(deriv):
            partials.append((p_name, None))
            continue
        # The C twin's zero-base guards, so both agree at a zero base
        # (issue #720): the raw derivative is NaN there.
        partials.append((p_name, _guard_zero_base(deriv, raised)))
    entry = _DirectPartialsSymbolic(
        None,
        tuple((p, prep.sym_map[prep.sym_name_of[p]]) for p in prep.referenced),
        _CompiledPartials(partials),
    )
    if any(isinstance(exc, _PASSING_FAILURES) for exc in raised):
        raise _NotKept(entry)
    return entry


def _direct_derived_partials_symbolic(
    expr: str, primary_names: frozenset[str], derived_names: frozenset[str]
) -> _DirectPartialsSymbolic:
    """The parse of *expr* and its derivative by each parameter it names, kept
    by the text and the two name sets, which are all they depend on.

    A forward-sensitivity run asks for the partials of every derived initial
    condition at the run's parameter values. The parse, the derivatives and
    their ``lambdify`` were built again on every run, as long as the integration
    on small models; a run now only evaluates them. An expression edited after
    load is another text, and so another entry.

    The 2,048 expressions last asked about are kept, for the life of the
    process: a run that asks about more than that finds none of them the next
    time, and works them out again as every run did. What a full stack or
    memory left unread is not kept, since the next call may read it.
    """
    try:
        return _kept_direct_partials(expr, primary_names, derived_names)
    except _NotKept as not_kept:
        return not_kept.entry


@functools.lru_cache(maxsize=64)
def _same_name_set(names: frozenset[str]) -> frozenset[str]:
    """One object per name set, so the cache above compares its keys by
    identity and not name by name on every lookup."""
    return names


def _derived_expr_partials_numeric(
    expr: str,
    primary_param_names: AbstractSet[str],
    param_idx: dict,
    param_values: list,
    derived_exprs: dict[str, str],
    warn_on_failure: bool = True,
    include_derived: bool = False,
    derived_names: frozenset[str] | None = None,
) -> dict[str, float]:
    """Numeric ∂(expr)/∂primary at the nominal parameter values, for every
    primary ``expr`` reaches through the derived-parameter DAG.

    The IC counterpart of :func:`_compute_derived_param_jacobian` (issue #43):
    a species initial condition set by a derived (ConstantExpression) parameter
    ``d = expr`` seeds ∂x_i(0)/∂primary with the *numeric* partial ∂expr/∂primary
    evaluated at the current parameter point — a constant (``Rtot = R0`` → 1,
    ``Rtot = 2*R0`` → 2, ``Rtot = R0*scale`` → nominal ``scale``). Shares the
    parse preparation (:func:`_prepare_derived_expr`) and the DAG walk
    (:func:`_derived_param_jacobian_dag`'s numeric twin below) with the
    rate-constant chain rule, but multiplies floats instead of concatenating C.

    GH #99: like that twin, it chain-rules *through* a nested derived parameter
    rather than inlining it. Inlining is what made this path hang, not just the
    C-emitting one — ``ode/synthesis_v3`` reaches a 40 KB flattened expression
    through a species initial condition, so **every** parameter-sensitivity run
    on that model hung here, before any codegen.

    ``include_derived`` additionally reports each **derived** parameter the walk
    passes through, as ``∂expr/∂(that parameter)`` with it held as an independent
    input — the sum over every path from ``expr`` down to it, which is what the
    accumulation below already computes on the way past. bngsim treats a derived
    parameter as an ordinary sensitivity coordinate (the column a
    ``force_override`` pin makes real), so a caller that needs its column asks
    for it here rather than chain-ruling it away (issue #475). Off by default:
    every other caller wants the primaries alone.

    Returns ``{primary_name: float_partial}`` over the primaries with a non-zero
    partial, or ``{}`` when sympy is unavailable, nothing parses, or no primary
    appears (the caller then leaves that species's derived IC unseeded — the
    pre-#43 behavior — while direct-parameter ICs stay correct). A ``{}`` that
    follows a *failure* rather than a genuine absence is logged as a warning,
    since the caller cannot tell the two apart (issue #56). Callers for which an
    empty result is a *supported* outcome rather than a lost gradient — the
    switch-time scan, which probes candidate thresholds and expects
    non-parameter ones to come back empty — pass ``warn_on_failure=False``.

    ``derived_names`` is ``derived_exprs``' names as a frozenset, from a caller
    that asks about many expressions of one model and builds it once; a
    frozenset ``primary_param_names`` is likewise used as it is.
    """
    s = expr.strip()
    if not s:
        return {}
    try:
        import sympy  # noqa: F401
    except ImportError:
        return {}

    derived_exprs = derived_exprs or {}
    primaries = (
        primary_param_names
        if isinstance(primary_param_names, frozenset)
        else _same_name_set(frozenset(primary_param_names))
    )
    if derived_names is None:
        derived_names = _same_name_set(frozenset(derived_exprs))
    out, reason = _derived_expr_partials_numeric_dag(
        s,
        primaries,
        param_idx,
        param_values,
        derived_exprs,
        warn_on_failure,
        {},
        (),
        include_derived,
        derived_names,
    )
    if reason is not None:
        # Name the primaries whose chain rule was lost, which after #99 is the
        # set the expression *reaches* rather than the set it spells out.
        reachable = _reachable_primary_names(s, primaries, derived_exprs)
        if warn_on_failure and reachable:
            _warn_chain_rule_dropped(expr, reachable, reason)
        return {}
    return out or {}


def _reachable_primary_names(
    expr: str, primary_names: AbstractSet[str], derived_exprs: dict[str, str]
) -> list[str]:
    """Every primary parameter ``expr`` reaches through the derived-parameter
    DAG, by a token closure — no parsing, no expression built (GH #99).

    Used only to say *what was lost* when the chain rule fails. Walking the DAG
    node by node keeps this linear in the graph; the flattened text it replaces
    is exponential in the graph's depth, which is the bug this whole path exists
    to avoid, and building a 40 KB string to phrase a warning would reintroduce
    it in the one place nobody would look.
    """
    seen: set[str] = set()
    out: set[str] = set()
    stack = [expr]
    while stack:
        toks = set(re.findall(r"[A-Za-z_]\w*", stack.pop()))
        out |= toks & primary_names
        for name in sorted(toks & derived_exprs.keys()):
            if name not in seen:
                seen.add(name)
                stack.append(derived_exprs[name])
    return sorted(out)


def _derived_expr_partials_numeric_dag(
    expr: str,
    primary_names: AbstractSet[str],
    param_idx: dict,
    param_values: list,
    derived_exprs: dict[str, str],
    warn_on_failure: bool,
    cache: dict[str, tuple[dict[str, float] | None, str | None]],
    stack: tuple[str, ...],
    include_derived: bool = False,
    derived_names: frozenset[str] | None = None,
) -> tuple[dict[str, float] | None, str | None]:
    """:func:`_derived_param_jacobian_dag` with floats: the same chain rule

        ∂expr/∂primary = (∂expr/∂primary)_direct
                         + Σ_k (∂expr/∂s_k)·(∂s_k/∂primary)

    walked over the derived-parameter DAG rather than flattened into it, with
    every factor evaluated at the current parameter point. Same memo, same cycle
    guard, same all-or-nothing failure: a lost sub-partial is a lost chain rule
    for every primary that reaches it, and the caller reads a missing partial as
    a hard zero.

    ``include_derived`` keeps each derived node's own partial as well as folding
    it, so one walk answers for every node in the DAG rather than only its leaves
    (issue #475). The memo stays valid: what it holds is the sub-expression's
    partials w.r.t. everything below it, which is the same either way.
    """
    if derived_names is None:
        derived_names = _same_name_set(frozenset(derived_exprs))
    direct, reason = _direct_derived_partials_numeric(
        expr, primary_names, derived_names, param_idx, param_values, warn_on_failure
    )
    if reason is not None or not direct:
        return None, reason

    out: dict[str, float] = {}
    for name, d_val in direct.items():
        if name not in derived_exprs:
            out[name] = out.get(name, 0.0) + d_val
            continue
        if include_derived:
            # The derived node's OWN partial, kept as well as folded. Summed
            # over every path that reaches it, which is what makes it the total
            # derivative of writing that slot (issue #475).
            out[name] = out.get(name, 0.0) + d_val
        if name in stack:
            return None, f"reference cycle through the derived parameter {name!r}"
        hit = cache.get(name)
        if hit is None:
            hit = _derived_expr_partials_numeric_dag(
                derived_exprs[name],
                primary_names,
                param_idx,
                param_values,
                derived_exprs,
                warn_on_failure,
                cache,
                stack + (name,),
                include_derived,
                derived_names,
            )
            cache[name] = hit
        sub, why = hit
        if why is not None:
            return None, f"through the derived parameter {name!r}: {why}"
        for prim, sub_val in (sub or {}).items():
            out[prim] = out.get(prim, 0.0) + d_val * sub_val

    # Terms that cancel to exactly zero are dropped here rather than per-term:
    # the caller's contract is the primaries with a non-zero partial, and after
    # composition only the sum knows.
    return ({k: v for k, v in sorted(out.items()) if v != 0.0} or None), None


def _direct_derived_partials_numeric(
    expr: str,
    primary_names: AbstractSet[str],
    derived_names,
    param_idx: dict,
    param_values: list,
    warn_on_failure: bool,
) -> tuple[dict[str, float] | None, str | None]:
    """``∂expr/∂s`` as a float at the current parameter point, for every
    parameter ``expr`` names **directly** — the numeric twin of
    :func:`_direct_derived_partials`.

    A derived name is an ordinary differentiation variable and substitutes its
    own current value, which the caller's ``param_values`` already carries
    (``core.get_param`` evaluates a ConstantExpression).

    A partial that is not numeric at this parameter point is dropped with a
    warning while the rest are kept: the other primaries' seeds are still valid,
    and issue #56's point is only that a missing one must not pass silently for
    a real zero.
    """

    reason, symbols, partials = _direct_derived_partials_symbolic(
        expr,
        primary_names
        if isinstance(primary_names, frozenset)
        else _same_name_set(frozenset(primary_names)),
        derived_names
        if isinstance(derived_names, frozenset)
        else _same_name_set(frozenset(derived_names)),
    )
    if partials is None:
        return None, reason

    subs = {sym: param_values[param_idx[p]] for p, sym in symbols if p in param_idx}
    out: dict[str, float] = {}
    for p_name, val in partials.values(subs):
        if val is None:
            if warn_on_failure:
                _warn_chain_rule_dropped(expr, [p_name], _STEP_DERIVATIVE_REASON)
            continue
        if isinstance(val, Exception):
            if warn_on_failure:
                _warn_chain_rule_dropped(expr, [p_name], f"{type(val).__name__}: {val}")
            continue
        # A partial still non-finite after the guards (d(E^n)/dE at E = 0 with
        # n < 1, a genuinely infinite derivative) is kept, not dropped: a
        # missing partial reads downstream as a real zero, and the callers that
        # pass warn_on_failure=False (the switch-time and event-threshold
        # detectors) would then report dt*/dp = 0 without a word. Kept, it
        # reaches the run, which refuses the non-finite jump by name.
        if val != 0.0:
            out[p_name] = val
    return (out or None), None


_DOUBLE_BITS = 53
_SMALLEST_NORMAL = 2.2250738585072014e-308
_EXACT_INTEGERS_BELOW = 2**52


def _rounded_to_bits(q: Fraction, bits: int) -> Fraction:
    """*q* rounded to *bits* significant binary digits, ties to even, with no
    bound on the exponent: one arithmetic step of SymPy's floats."""
    if q == 0:
        return q
    n, d = abs(q.numerator), q.denominator
    shift = bits - (n.bit_length() - d.bit_length())
    while True:
        top, bottom = (n << shift, d) if shift >= 0 else (n, d << -shift)
        m, r = divmod(top, bottom)
        if m >= 1 << bits:
            shift -= 1
        elif m < 1 << (bits - 1):
            shift += 1
        else:
            break
    if 2 * r > bottom or (2 * r == bottom and m & 1):
        m += 1
    out = Fraction(m << -shift, 1) if shift < 0 else Fraction(m, 1 << shift)
    return -out if q < 0 else out


def _bits_sympy_reads(text: str) -> tuple[Fraction, int] | None:
    """A decimal literal as SymPy's ``Float(text)`` holds it: the exact
    decimal, and the bits it is rounded to. Fifteen digits or fewer are a
    double's 53; each digit past that adds bits, and a whole number written
    with an exponent counts the digits it expands to (``2e+175`` is 588 bits),
    so a probe of 17 digits, ``599.9999999999999``, is not the double of that
    text."""
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    digits = len(dec.as_tuple().digits)
    if "." not in text and dec == dec.to_integral_value():
        # The digits of the whole number it expands to, counted without
        # writing them out: 1e4300 has more than Python will print.
        digits = max(digits, dec.adjusted() + 1)
    if digits > 400 or abs(dec.adjusted()) > 400:
        return None
    return Fraction(dec), max(1, int(round((max(15, digits) + 1) * 3.3219280948873626)))


def _plain_arithmetic_value(
    expr: str,
    primary_names,
    derived_names,
    param_idx: dict,
    param_values,
) -> float | None:
    """The value of *expr* where exact arithmetic of a few lines gives the very
    number :func:`_derived_expr_value_numeric` gets from SymPy, and ``None``
    anywhere else, which sends the caller on to SymPy.

    The first ``run()`` of a model with a time threshold asked SymPy for
    ``(20.0) - (tau)``: 0.4 to 0.8 s of import for one subtraction.

    Taken here: a number, a parameter, either negated, and one ``+``, ``-`` or
    ``*`` of two of those. SymPy holds a parameter's value as a 53-bit float
    and a literal as :func:`_bits_sympy_reads` says, works one operation out at
    the wider of the two and rounds it, then rounds to 53 bits. Both operands
    at 53 bits, that is the machine's own operation; the two roundings are
    done here in exact fractions so that a longer literal agrees as well.

    Not taken: anything with a second operation (SymPy sums ``a - (b + c)`` as
    three terms in an order of its own, so the last bit can differ from the
    text's order), a division (SymPy multiplies by a rounded reciprocal), a
    power, a call, the time, a name with no value here, whatever
    :func:`_read_derived_expr` declines, a value that is not a float,
    a whole number of more than 15 digits, a whole-number result of 2**52 or
    more (SymPy rounds an integer by another rule there), and a result that is
    not zero or a normal finite double.
    """
    from bngsim._expr_tree import Arith, Neg, Num

    try:
        read, _reason = _read_derived_expr(
            expr, primary_names, derived_names, allow_no_reference=True
        )
    except Exception:
        return None  # SymPy's path words the failure
    if read is None:
        # Declined before SymPy is asked: a name the preparation reserves, or
        # `long` beside `_BNG_KW_long`, two names on one alias. A value given
        # here would stand beside partials that are not there, and read as a
        # threshold no parameter moves.
        return None
    tree, referenced, _aliases = read
    known = set(referenced)

    def atom(node) -> tuple[Fraction, int] | None:
        """(value, bits); bits 0 for a whole number, which SymPy keeps exact."""
        negated = isinstance(node, Neg)
        if negated:
            node = node.operand
        if isinstance(node, Num):
            text = node.text
            if text.isdigit():
                if len(text) > 15:
                    return None
                read: tuple[Fraction, int] | None = (Fraction(int(text)), 0)
            else:
                read = _bits_sympy_reads(text)
                if read is not None:
                    read = (_rounded_to_bits(*read), read[1])
        elif isinstance(node, Sym):
            name = node.name
            # Not among the names the preparation found: SymPy's path words
            # the unresolved symbol.
            if name not in known or name not in param_idx:
                return None
            value = param_values[param_idx[name]]
            # A float only: SymPy keeps a Python int whole, past 2**53 too.
            if not isinstance(value, float):
                return None
            if value != value or value in (float("inf"), float("-inf")):
                return None
            read = (Fraction(value), _DOUBLE_BITS)
        else:
            return None
        if read is None:
            return None
        return (-read[0], read[1]) if negated else read

    if isinstance(tree, Arith) and tree.op in ("+", "-", "*"):
        left, right = atom(tree.left), atom(tree.right)
        if left is None or right is None:
            return None
        exact = (
            left[0] + right[0]
            if tree.op == "+"
            else left[0] - right[0]
            if tree.op == "-"
            else left[0] * right[0]
        )
        bits = max(left[1], right[1])
    else:
        single = atom(tree)
        if single is None:
            return None
        exact, bits = single
    if bits == 0:
        # Whole numbers only: exact, and a double as long as it is small.
        return float(exact) if abs(exact) < _EXACT_INTEGERS_BELOW else None
    rounded = _rounded_to_bits(_rounded_to_bits(exact, bits), _DOUBLE_BITS)
    if rounded == 0:
        return 0.0  # SymPy's zero has no sign
    try:
        value = float(rounded)
    except OverflowError:
        return None
    if not (_SMALLEST_NORMAL <= abs(value) < float("inf")):
        return None
    return value


def _derived_expr_value_numeric(
    expr: str,
    primary_names: set[str],
    derived_names,
    param_idx: dict,
    param_values,
    allow_complex: bool = False,
) -> float | complex | None:
    """The *value* of a derived-parameter expression at the current parameter
    point, through the same preparation as its partials.

    The third caller of :func:`_prepare_derived_expr`, and the reason #108 asked
    for one: :func:`bngsim._switch_sensitivity._evaluate_threshold` wants
    ``t*`` where :func:`_derived_expr_partials_numeric` wants ``∂t*/∂p``, and
    when the two do not agree on which expressions they can read, the caller
    gets partials with no value (or the reverse) and drops the crossing
    entirely. That is exactly how issue #105 failed, one alias map apart.

    A referenced *derived* parameter substitutes its own current value — the
    same move :func:`_direct_derived_partials_numeric` makes, and for the same
    reason (``core.get_param`` evaluates a ConstantExpression, and the engine has
    copied an assignment rule's value into its parameter before the caller's
    scope is built). Substituting it is what lets this share the DAG-walking
    twin's view of the model instead of textually inlining the expression it
    stands for: the flattening is exponential in the depth of the DAG (GH #99),
    and on ``ode/synthesis_v3`` a two-name threshold reached 61 KB and 1.2 s of
    sympy here while its partials, walking the same DAG, took 55 ms.

    Returns ``None`` — the caller's "this threshold is not a constant over the
    model's parameters" — when sympy is unavailable, when the preparation
    declines the expression, or when what it parsed does not reduce to a float
    at this parameter point.

    ``allow_complex`` returns a :class:`complex` instead of ``None`` for the one
    failure that is not really a failure: an expression that resolves perfectly
    well, but to a number off the real line. ``sqrt(thresh)`` at ``thresh = -4``
    is the crossing time of ``time()^2 >= thresh``, and its being non-real is the
    statement that the condition never crosses — which the switch-time gate has
    to be able to tell apart from a threshold it could not read at all (see
    :func:`bngsim._switch_sensitivity._threshold_is_non_real`). Off by default,
    so the ``float | None`` contract the other callers read is unchanged.
    """
    plain = _plain_arithmetic_value(expr, primary_names, derived_names, param_idx, param_values)
    if plain is not None:
        return plain

    try:
        import sympy  # noqa: F401
    except ImportError:  # pragma: no cover - sympy is a hard dep of codegen
        return None

    prep, _reason = _prepare_derived_expr(
        expr, primary_names, derived_names, allow_no_reference=True
    )
    if prep is None:
        return None
    subs = {
        prep.sym_map[prep.sym_name_of[p]]: param_values[param_idx[p]]
        for p in prep.referenced
        if p in param_idx
    }
    try:
        # `sympify` of a sympy expression is the identity; it is here so the
        # `.subs` below type-checks against `_PreparedDerivedExpr.sym_expr`,
        # which the other two callers only ever hand to `sp.diff`.
        value = sympy.sympify(prep.sym_expr).subs(subs).evalf()
        try:
            return float(value)
        except TypeError:
            if not allow_complex:
                raise
            # Only a finite complex NUMBER qualifies. `zoo` and `nan` reach here
            # as well, and they are not "resolved but off the real line" — they
            # are a degenerate expression, which stays the caller's `None`.
            out = complex(value)
            if any(c != c or abs(c) == float("inf") for c in (out.real, out.imag)):
                raise
            return out
    except Exception:
        # A symbol with no value, a value sympy will not reduce to a float (a
        # leftover species name, an unevaluated Piecewise), or anything else
        # substitution raises on. Broad on purpose: this is the *only* caller
        # that has no fallback — the switch-time detector reads `None` as "not a
        # constant" and refuses the crossing, while an escaping exception would
        # take down a whole sensitivity run over one unreadable threshold.
        return None


def compute_ic_param_sens_seed(core) -> list[tuple[int, int, float]]:
    """Forward-sensitivity initial-condition seeds for parameter-referenced
    species initial conditions (issue #43).

    A species whose IC is a parameter reference (``R() R0`` or ``R() Rtot`` with
    ``Rtot = R0``) contributes ∂x_i(0)/∂p to the sensitivity seed yS_i(0). The
    C++ seeding cannot compute the chain-rule partial for a *derived* IC, so it
    is computed here from the model's parameter graph and injected via
    ``SolverOptions.set_ic_param_sens``.

    ``core`` is the C++ ``NetworkModel``. Returns
    ``[(species_idx0, param_idx0, ∂IC/∂param), ...]``:

      * a **direct** primary IC (``R() R0``) contributes coefficient 1 on that
        primary — identical to the legacy identity seeding;
      * a **derived** IC (``R() Rtot``, ``Rtot = f(primaries)``) contributes one
        entry per primary it reaches, chained through nested derived parameters
        and evaluated at the current parameter values; one per derived parameter
        the chain passes through; and coefficient 1 on ``Rtot`` itself, the
        column a ``force_override`` pin of it makes real (issue #715). Each row
        only takes effect when its parameter is requested.

    Returns ``[]`` when no species IC is a parameter reference and no compartment
    size reaches one (the overwhelming majority of models — two cheap C++ vector
    fetches, no sympy import). A derived IC whose expression cannot be
    differentiated gets no primary rows (pre-#43 behavior), only its identity
    row, without disturbing the others.

    Issue #170 stage 3 adds the **storage** axis. bngsim stores amount/V_c, so a
    species whose declared IC is an amount has a stored initial condition that
    moves when its compartment size is written — ``∂x(0)/∂V = −x(0)/V``, which
    :meth:`NetworkModel.compartment_ic_sens_seeds` computes next to the two
    ``refresh_*`` functions that apply the same convention to the value. The same
    divide also scales every *parameter* column of such a species: the parameter
    names an amount, and ``species_ic_param_ref_divisors`` reports the ``1/V_c``
    the parameter graph here cannot see.
    """
    refs = list(core.species_ic_param_refs)  # [(species_idx0, param_idx0)]
    # (#170 stage 3) [(species_idx0, volume_param_idx0, ∂x(0)/∂V)]
    vol_seeds = [tuple(t) for t in getattr(core, "compartment_ic_sens_seeds", ())]
    if not refs:
        return [(int(a), int(b), float(c)) for a, b, c in vol_seeds]
    # Parallel to `refs`: the 1/V_c between "the parameter" and "the stored
    # value". 1.0 for every .net model and every hOSU=false SBML species, so the
    # loop below is arithmetically unchanged there. Degrades to "no divide"
    # against a core built before the accessor existed.
    ref_divisors = list(getattr(core, "species_ic_param_ref_divisors", ())) or [1.0] * len(refs)

    names = list(core.param_names)
    is_expr = list(core.param_is_expression)
    exprs = list(core.param_expressions)
    values = [core.get_param(n) for n in names]
    param_idx = {n: i for i, n in enumerate(names)}
    primary_names = _same_name_set(
        frozenset(names[i] for i in range(len(names)) if not is_expr[i])
    )
    scalars = _ScalarNames(set(names))
    derived_exprs = {
        names[i]: _products_written_out(exprs[i], scalars)
        for i in range(len(names))
        if is_expr[i] and exprs[i]
    }
    derived_names = _same_name_set(frozenset(derived_exprs))

    seeds: list[tuple[int, int, float]] = []
    for (species_idx0, param_idx0), divisor in zip(refs, ref_divisors, strict=True):
        vdiv = 1.0 / divisor if divisor not in (0.0, 1.0) else 1.0
        pname = names[param_idx0]
        if is_expr[param_idx0] and derived_exprs.get(pname):
            partials = _derived_expr_partials_numeric(
                derived_exprs[pname],
                primary_names,
                param_idx,
                values,
                derived_exprs,
                include_derived=True,
                derived_names=derived_names,
            )
            # An unparseable derived expression yields no partials, so this
            # species gets no primary rows (pre-#43 behavior) — only the
            # identity row below, which does not depend on the expression.
            #
            # Issue #155: a primary the expression *reaches* keeps a row even
            # when its partial is zero at this parameter point — ∂(a*R0)/∂R0 is
            # `a`, which vanishes at a = 0 without the seeding path ceasing to
            # exist. The DAG walk drops numeric zeros (it is shared with the
            # switch-time scan, where an empty result means "not a parameter
            # threshold"), so structural presence is recovered here from the
            # token closure. A zero row seeds nothing either way; it exists so
            # `Model.effective_ic_sensitivity` can tell "seeded, zero here" from
            # "no seeding path at all", which a consumer composing its own chain
            # rule must not confuse.
            if partials:
                for prim_name in _reachable_primary_names(
                    derived_exprs[pname], primary_names, derived_exprs
                ):
                    seeds.append(
                        (
                            species_idx0,
                            param_idx[prim_name],
                            float(partials.get(prim_name, 0.0)) * vdiv,
                        )
                    )
            # Issue #715: the derived parameter is a sensitivity coordinate of
            # its own — the column a force_override pin of it makes real — and
            # so is every derived parameter the walk passed through (Rt = 2*Q,
            # Q = 3*R0 gives the Q column 2). Seeding only the primaries left an
            # explicitly requested derived IC parameter's column at 0, since any
            # Python seed replaces the C++ identity loop that used to cover it.
            # A row only takes effect when its parameter is requested, so these
            # cannot disturb a primary column. The identity row holds whatever
            # the expression is (x(0) = Rt, so ∂x(0)/∂Rt = 1), including one the
            # walk above could not parse — the row the C++ loop always gave it.
            # The SBML loader's synthetic `_ic_<species>` carrier (issue #147)
            # is seeded like any other derived parameter, so a run that names it
            # gets its real column; Model.effective_ic_sensitivity is what keeps
            # it out of the report.
            for dname, coeff in partials.items():
                if dname not in primary_names and dname in param_idx:
                    seeds.append((species_idx0, param_idx[dname], float(coeff) * vdiv))
            seeds.append((species_idx0, param_idx0, vdiv))
        else:
            # Direct primary IC: seed coefficient 1 on the exact named
            # parameter, matching the legacy C++ identity seeding — except where
            # the stored value is that parameter over a volume (issue #170 stage
            # 3), which is 1.0 for every model the legacy seeding covers.
            seeds.append((species_idx0, param_idx0, vdiv))
    # The storage half. Kept separate rather than merged into a row above: a
    # species can have both (an <initialAssignment> that reads the compartment
    # gives ∂A/∂V through the parameter graph *and* the explicit −A/V² here), and
    # the C++ seeding accumulates with `+=` precisely so the two arrive as two
    # rows on the same (species, parameter) cell.
    seeds.extend((int(a), int(b), float(c)) for a, b, c in vol_seeds)
    return seeds


# ─── C code generation ───────────────────────────────────────────────


def _mm_sfree_c_lines(km_c: str, e_idx: int, s_idx: int, indent: str) -> list[str]:
    """C lines declaring ``Km``/``E``/``S``/``delta``/``Dmm``/``sFree``/``KpsF``
    for one tQSSA Michaelis–Menten reaction — the single source of the
    free-substrate root *and of the guard* for every emitter on this path
    (GH #89, GH #93).

    ``sFree`` is the positive root of ``x² − delta·x − Km·S = 0``. Writing it as
    ``½(delta + D)`` subtracts two nearly-equal positive numbers once
    ``delta < 0``, losing about two significant digits per decade of
    ``|delta|/√(4·Km·S)`` — no correct digit left at 1e8, in the *rate* and so in
    everything derived from it. The conjugate form ``2·Km·S/(D − delta)``
    multiplies out to the same value with no subtraction. ``delta ≥ 0`` keeps the
    textbook form, which is already cancellation-free, bit-for-bit.

    ``KpsF`` (``Km + sFree``) is declared here rather than spelled out at each
    use because it is the rate's denominator *and* the one guard every emitter
    tests — GH #93 was filed because the RHS emitter and the derivative emitters
    disagreed about that guard, so they now cannot: the RHS is live iff
    ``KpsF > 0``, and the partials are live iff ``KpsF > 0 && Dmm > 0``.
    ``sFree`` is deliberately *not* clamped to 0; see the header note in
    ``include/bngsim/mm_jacobian.hpp`` for why the negative branch is the correct
    smooth continuation and why the denominator is the only real degeneracy.
    """
    return [
        f"{indent}double Km = {km_c}, E = y[{e_idx}], S = y[{s_idx}];",
        f"{indent}double delta = S - Km - E;",
        f"{indent}double Dmm = sqrt(delta*delta + 4.0*Km*S);",
        f"{indent}double sFree = (delta >= 0.0) ? 0.5*(delta + Dmm)",
        f"{indent}    : ((Dmm - delta) > 0.0 ? 2.0*Km*S/(Dmm - delta) : 0.0);",
        f"{indent}double KpsF = Km + sFree;",
    ]


def _mm_rate_lines(
    kcat_c: str,
    km_c: str,
    sf: float,
    e_idx: int,
    s_idx: int,
    indent: str = "    ",
) -> list[str]:
    """C lines assigning the Michaelis–Menten tQSSA ``rate`` (a braced block, so
    the locals cannot collide with the caller's).

    ``e_idx``/``s_idx`` are 0-based species indices — the enzyme is the *first*
    reactant and the substrate the second, matching ``src/model.cpp``'s MM branch.

    The ``KpsF > 0`` ternary is the same guard the derivative emitters below use,
    from the same helper (GH #93). It is not a non-negativity clamp on ``sFree``:
    a negative ``sFree`` (i.e. ``S < 0``) still produces a rate here, the smooth
    restoring continuation that ``_mm_jacobian_groups`` differentiates.
    """
    sf_c = f"{sf} * " if sf != 1.0 else ""
    return [
        f"{indent}{{",
        *_mm_sfree_c_lines(km_c, e_idx, s_idx, indent + "    "),
        f"{indent}    rate = KpsF > 0.0 ? {sf_c}{kcat_c} * sFree * E / KpsF : 0.0;",
        # A NaN or infinite input fails both guards and read as a rate of 0;
        # x - x is 0 for a finite x and NaN otherwise, so this adds exactly 0.0
        # and hands a non-finite input to the solver's refusal (issue #809).
        f"{indent}    rate += (({kcat_c}) - ({kcat_c})) + (Km - Km) + (E - E) + (S - S);",
        f"{indent}}}",
    ]


# ─── Sensitivity RHS code generation ────────────────────────────────────


def _emit_sens_rhs_body(
    rxn_data: list[dict],
    n_sp: int,
    n_params: int,
    fixed_sp: set[int],
    *,
    value_lines_fn: Callable[[], tuple[list[str], list[str]] | None] | None = None,
    functional_dfdp: bool = False,
    functional_jacv_groups: list[list[str]] | None = None,
    guarded_jacv_groups: list[list[str]] | None = None,
    emit_term_scale: bool = False,
    comoving_cases: list[tuple[int, int, str]] | None = None,
    comoving_clock_species: tuple[int, ...] = (),
    comoving_clock_lines: tuple[list[str], list[str]] | None = None,
    comoving_approach: tuple[tuple[int, tuple[str, ...], str, tuple[str, ...]], ...] = (),
    comoving_slot_powers: tuple[tuple[int, tuple[str, ...]], ...] = (),
    counter_powers: tuple[tuple[int, tuple[str, ...]], ...] | None = None,
    edges_without_case: tuple[tuple[int, tuple[str, ...]], ...] | None = None,
) -> str | None:
    """Emit the C source for `bngsim_dfdp`, `bngsim_jac_vec`, and
    `bngsim_codegen_sens_rhs` from a normalized reaction-data structure.

    Each entry of ``rxn_data`` is a dict with keys:
        param_idx     : int — 0-based index of the rate-constant parameter,
                        or -1 if the reaction has no scalar rate constant
                        (e.g., functional/MM, which the caller must filter
                        out before invoking this helper).
        stat_factor   : float
        stoich        : dict[int, int] — 0-based species index → net coeff
        reactant_mult : dict[int, int] — 0-based species index → multiplicity
        derived_terms : list[(primary_param_idx, dpd_dprimary_c_expr)]
                        — chain-rule contributions for derived rate constants
                        (and, GH #67, a Functional law's ∂func/∂p).
        row_divisor   : dict[int, (live_volume_idx0, static_divisor,
                        static_divisor_param_idx0)] — optional, the GH #160
                        cross-compartment volume divide for the rows that have one
                        (see :func:`_psvs_row_divisor`). Absent or empty ⇒ every row
                        accumulates undivided, the shape every single-compartment
                        model has.
        amount_factor_c : str | None — optional, the GH #75 ``∏ V_c^mult`` amount
                        factor as one C factor (see :func:`_amount_factor_c`), or
                        ``None``/absent for a reaction that carries none. The
                        ``.net`` path never sets it.

    ``generate_sens_from_model`` feeds this helper the normalized input below;
    until #803 the ``.net`` path's ``generate_sens_rhs_c`` fed it too, which is
    why the two paths' sensitivity RHS came out byte-identical.

    ``value_lines_fn`` (GH #65) supplies the ``obs[]``/``func[]`` recomputation a
    Functional ``∂f/∂p`` reads. An Elementary rate law is ``k·sf·∏y^m``, whose
    parameter derivative is written purely in ``p[]``/``y[]``, so the emitted
    switch never mentions ``obs[``/``func[`` and the thunk is **never called** —
    Elementary models pay nothing, at emit time or at run time, and their source
    is byte-identical to the pre-#65 output. When a caller does emit a derivative
    that reads them, the thunk is invoked once and must return
    ``(obs_value_lines, func_value_lines)`` from the shared
    ``_emit_observable_lines`` / ``_emit_function_lines`` emitters, so derivative
    and value can never diverge; ``bngsim_dfdp`` then gains the corresponding
    ``const double*`` parameters (independently, mirroring the analytical
    Jacobian's block signature) and the driver computes the arrays once per call
    before dispatching.

    Returns ``None`` — decline, never a silently zeroed derivative — when the
    switch needs values the caller cannot deliver (no thunk, or a thunk that
    declines because a needed function dispatches through ``data->tfun_eval``,
    which this RHS's ``CodegenSensUserData`` cannot reach).

    ``functional_dfdp`` (GH #66) only labels the emitted source: ``rxn_data``
    carrying a Functional ∂func/∂p needs no different emission, so this just tells
    the header which rate-law classes the switch covers. Default ``False`` ⇒
    byte-identical output.

    ``functional_jacv_groups`` (GH #67) supplies the other half — the Functional
    reactions' ``J·v`` contributions, already emitted as balanced ``{ … }`` line
    groups by :func:`_functional_jacobian_groups` with the matvec fused into the
    scatter (``Jv_out[i] += coeff·dj·v[j]``). They are appended to the Elementary
    groups this helper builds from ``rxn_data``, so ``bngsim_jac_vec`` covers the
    whole model with no ``n×n`` buffer and no second derivation. The groups are
    also what decides whether ``bngsim_jac_vec`` takes ``obs``/``func``/``t``:
    Elementary bodies read none of the three, so an Elementary model's signature —
    and its whole emitted source — is unchanged.

    ``comoving_cases`` (issue #545) adds the comoving columns of
    :class:`_ComovingPlan`: ``bngsim_dfdp_comoving``, the same switch under each
    case's virtual index with a clock-dependent law's ``comoving_terms`` in place of
    its plain ones, the ``bngsim_codegen_sens_rhs_comoving`` driver and term scale
    that read it through ``plist[iS]``, and the case and clock tables the solver
    matches a crossing against. ``None`` (every model without a case, and a chunked
    one) emits nothing new.

    ``comoving_clock_lines`` (issue #749) is ``c·∂rate/∂clock`` for the reactions
    whose rate has no geometry to take a factor out of, as C written by the
    Jacobian's own emitter: the value form and its term-scale mirror, with
    ``@OUT@`` and ``@SHIFT@`` standing for the array and the case's ``c``.
    """
    lines: list[str] = []
    _emit = lines.append

    # Tier-1: bngsim_jac_vec is the giant straight-line function here (one block
    # per reaction); chunk it for large models. bngsim_dfdp and its term scale are
    # chunked too (issue #2191), and comoving cases are not emitted for a chunked
    # model. Same threshold as the RHS ⇒ a model that chunks one chunks all.
    chunk = _should_chunk(len(rxn_data))
    block_size = _chunk_block_size()
    # Issue #545: a model large enough to chunk is not one this has been measured
    # on, and its driver translation unit is the one place the tables would go.
    comoving = bool(comoving_cases) and not chunk

    # ── Resolve the obs[]/func[] context the switch will need (GH #65) ──
    # Decided *before* anything is emitted, because it fixes bngsim_dfdp's
    # signature, which is written above the body.
    #
    # Read off the input rather than off the emitted text. Every other term in a
    # case is built here — `_build_geom_terms` produces only numeric literals and
    # y[…], and the scatter is dfdp_out[…] += v — so a derived term's C
    # expression is the *only* place obs[]/func[] can enter. Deciding from the
    # data costs O(#derived terms) (zero for the overwhelming majority of
    # reactions); scanning the emitted body would cost O(source size), which at
    # genome scale is ~100k lines and shows up in emit time.
    #
    # An Elementary derivative is written purely in p[]/y[], so both flags stay
    # False, the thunk is never called, and every line below is skipped — the
    # source is byte-identical to the pre-#65 emitter.
    #
    # GH #67: bngsim_jac_vec's Functional groups read the same two arrays, so the
    # need is the union of the two consumers, while each function's own signature
    # is decided by what *it* reads — a model whose ∂f/∂p is parameter-free but
    # whose J·v is not (or the reverse) carries neither array where it is unused.
    _derived_exprs = [t[1] for rxn in rxn_data for t in rxn.get("derived_terms", ())]
    if comoving:
        _derived_exprs += [
            e for rxn in rxn_data for e in (rxn.get("comoving_terms") or {}).values()
        ]
        _derived_exprs += [
            rxn["comoving_clock_base"] for rxn in rxn_data if "comoving_clock_base" in rxn
        ]
    fjacv_groups = [list(g) for g in (functional_jacv_groups or ())]
    _fjacv_text = "\n".join("\n".join(g) for g in fjacv_groups)
    dfdp_need_obs = any("obs[" in e for e in _derived_exprs)
    dfdp_need_func = any("func[" in e for e in _derived_exprs)
    jacv_need_obs = "obs[" in _fjacv_text
    jacv_need_func = "func[" in _fjacv_text
    need_obs = dfdp_need_obs or jacv_need_obs
    need_func = dfdp_need_func or jacv_need_func
    obs_in: list[str] = []
    obs_fs: list[str] = []
    func_in: list[str] = []
    func_fs: list[str] = []
    if need_obs or need_func:
        values = value_lines_fn() if value_lines_fn is not None else None
        if values is None:
            # No context available, or the caller declined (a
            # tfun-backed function value). Refuse the analytic RHS rather than
            # emit a derivative that cannot compile — CVODES' internal
            # difference quotient is slower but right (the #56 precedent).
            return None
        obs_value_lines, func_value_lines = values
        # Function bodies are written in obs[] symbols, so obs[] is emitted
        # whenever a func[] that references one is — otherwise only when the
        # switch itself reads it, so no unused array is ever declared.
        want_obs = need_obs or (need_func and any("obs[" in ln for ln in func_value_lines))
        if want_obs:
            if not obs_value_lines:
                return None
            _sens_obs_sig, _sens_obs_args = _obs_blk_sig(obs_value_lines)
            obs_in, obs_fs = _shard_value_lines(
                obs_value_lines,
                chunk=chunk,
                fn_prefix="sens_obs_blk",
                signature_params=_sens_obs_sig,
                call_args=_sens_obs_args,
            )
        if need_func:
            if not func_value_lines:
                return None
            # A model with no observables declares no obs[] array; the blocks
            # still take the parameter (one fixed signature) and never read it.
            func_in, func_fs = _shard_value_lines(
                func_value_lines,
                chunk=chunk,
                fn_prefix="sens_func_blk",
                signature_params=_SENS_FUNC_BLK_SIG,
                call_args=_SENS_FUNC_BLK_ARGS if want_obs else _SENS_FUNC_BLK_ARGS_NO_OBS,
            )

    # ── Header ──────────────────────────────────────────────────────
    _emit("/* Auto-generated CVODES sensitivity RHS - DO NOT EDIT */")
    _emit("/* Analytical sensitivity RHS for Elementary models */")
    if functional_dfdp:
        _emit("/* GH #66/#67: both halves below also cover Functional rate laws —")
        _emit("   bngsim_dfdp carries the analytic d(func)/dp and bngsim_jac_vec the")
        _emit("   fused Functional J*v — so this bngsim_codegen_sens_rhs is complete")
        _emit("   for this model. Rate laws with a condition or a non-smooth builtin")
        _emit("   never reach here; those models decline to CVODES' difference")
        _emit("   quotient (GH #68). */")
    _emit("")
    _emit("#include <math.h>")
    _emit("#include <string.h>")
    _emit("")
    # The same block the RHS source opens with. A rate constant written over
    # the engine's _pi or _e reaches this source as M_PI/M_E (see
    # _BUILTIN_CONSTANT_VALUES), and sympy writes the chain rule through 10^p as
    # M_LN10 (see _MATH_CONSTANT_DEFINES). On the MIR JIT backend every
    # "#include <...>" line is stripped before c2mir sees the source, so these
    # defines are the only place the names come from at all — which is what the
    # prelude comment in include/bngsim/mir_jit.hpp says is supposed to be
    # happening here.
    for _line in _MATH_CONSTANT_DEFINES:
        _emit(_line)
    _emit("")
    _emit(f"#define N_SPECIES {n_sp}")
    _emit(f"#define N_PARAMS  {n_params}")
    _emit("")
    # Emit unconditionally so BNGSIM_EXPORT is defined even when this sensitivity
    # source compiles without a chunked RHS ahead of it (lanl/bngsim #5). The
    # #ifndef guards no-op it when the combined .so already defined the macros.
    for ln in _CODEGEN_PRELUDE_LINES:
        _emit(ln)
    _emit("")

    # ── df/dp function: computes partial derivatives w.r.t. one parameter ──
    # Group reactions by every parameter index that contributes to dfdp[*][iP]:
    # - direct contributions from reactions whose rate constant is p_iP itself
    # - chain-rule contributions for reactions whose rate constant is a derived
    #   parameter (e.g., _rateLaw{N}) that depends on p_iP
    rxns_by_param: dict[int, list[tuple]] = {}
    for rxn in rxn_data:
        pidx = rxn["param_idx"]
        if pidx >= 0:
            rxns_by_param.setdefault(pidx, []).append(("direct", rxn))
        for term in rxn.get("derived_terms", []):
            primary_pidx, dpd_dprimary_c = term
            rxns_by_param.setdefault(primary_pidx, []).append(("derived", rxn, dpd_dprimary_c))
        # GH #55: a Michaelis–Menten ∂rate/∂p is closed form but needs locals
        # (sFree and friends), so it arrives as C lines that assign ``v`` rather
        # than as an expression the geometry gets multiplied into — its rate is
        # not k·sf·∏y^m, so there is no geometry to multiply. Never present for
        # an Elementary/Functional model, so their emission is untouched.
        for primary_pidx, v_lines in rxn.get("mm_terms", []):
            rxns_by_param.setdefault(primary_pidx, []).append(("mm", rxn, v_lines))

    def _build_geom_terms(rxn) -> list[str]:
        sf = rxn["stat_factor"]
        terms: list[str] = []
        if sf != 1.0:
            terms.append(_c_scalar(sf))
        # GH #75: amount_valued reactants enter by their amount (stored × V_c),
        # so the rate carries the constant ∏ V_c^mult. None ⇒ no term emitted
        # (byte-identical for .net / V=1 / hOSU=false).
        amount_factor_c = rxn.get("amount_factor_c")
        if amount_factor_c is not None:
            terms.append(amount_factor_c)
        for sp_idx, mult in sorted(rxn["reactant_mult"].items()):
            for _ in range(mult):
                terms.append(f"y[{sp_idx}]")
        return terms

    def _scatter_v(rxn, *, skip_zero: bool, out: str, abs_terms: bool, emit=None) -> None:
        """Accumulate the ∂rate/∂p held in ``v`` into every affected row.

        The one place ``dfdp_out`` is written, so the GH #160 cross-compartment
        divide cannot reach one caller and miss the other. A row listed in
        ``row_divisor`` carries the same divide the RHS applies to its ``rate``:
        folded into the coefficient when the compartment volume is static (so the
        emitted arithmetic is one multiply, as it is for every other row), or a
        runtime divide by the live volume when the compartment is itself an ODE
        state. Rows without an entry — every row of every single-compartment
        model — emit exactly the pre-#160 text.

        ``abs_terms`` (issue #177) emits the same scatter with every contribution
        taken in magnitude, which is what makes ``bngsim_dfdp_term_scale`` a
        mirror rather than a second derivation: the coefficient, the volume
        divide and the reaction set are read from the same ``rxn`` here, so a
        row's term scale cannot describe a different sum than the row's value.
        ``+=`` and ``-=`` collapse to one ``+= fabs(v)`` form, because the whole
        point is the sum that does *not* cancel.

        ``emit`` takes the lines instead of the source being written, for a
        chunked switch's shard blocks (issue #2191).
        """
        if emit is None:
            emit = _emit
        rowdiv = rxn.get("row_divisor") or {}
        for sp_idx, coeff in sorted(rxn["stoich"].items()):
            if skip_zero and coeff == 0:
                continue
            div = rowdiv.get(sp_idx)
            if abs_terms:
                # A zero row coefficient contributes no term to the value, so it
                # contributes no roundoff either — skip it rather than emit a
                # `0.0 * fabs(v)`.
                if coeff == 0:
                    continue
                if div is not None:
                    live_idx, sdiv, sdiv_param = div
                    if live_idx >= 0:
                        emit(
                            f"        {out}[{sp_idx}] += {_jac_c_float(abs(coeff))} * fabs(v) / "
                            f"(y[{live_idx}] > 0.0 ? y[{live_idx}] : {sdiv!r});"
                        )
                    elif sdiv_param >= 0:
                        # A volume is positive, so |coeff|/V == |coeff/V| and this
                        # stays the magnitude mirror of the value branch below.
                        emit(
                            f"        {out}[{sp_idx}] += {_jac_c_float(abs(coeff))} "
                            f"/ p[{sdiv_param}] * fabs(v);"
                        )
                    else:
                        emit(
                            f"        {out}[{sp_idx}] += "
                            f"{_jac_c_float(abs(coeff / sdiv))} * fabs(v);"
                        )
                elif coeff in (1, -1):
                    emit(f"        {out}[{sp_idx}] += fabs(v);")
                else:
                    emit(f"        {out}[{sp_idx}] += {abs(coeff)} * fabs(v);")
                continue
            if div is not None:
                live_idx, sdiv, sdiv_param = div
                if live_idx >= 0:
                    emit(
                        f"        {out}[{sp_idx}] += {_jac_c_float(coeff)} * v / "
                        f"(y[{live_idx}] > 0.0 ? y[{live_idx}] : {sdiv!r});"
                    )
                elif sdiv_param >= 0:
                    # (#170 stage 2) One correctly-rounded divide of the same two
                    # doubles the Python fold performed, then the same multiply.
                    emit(
                        f"        {out}[{sp_idx}] += {_jac_c_float(coeff)} / p[{sdiv_param}] * v;"
                    )
                else:
                    emit(f"        {out}[{sp_idx}] += {_jac_c_float(coeff / sdiv)} * v;")
            elif coeff == 1:
                emit(f"        {out}[{sp_idx}] += v;")
            elif coeff == -1:
                emit(f"        {out}[{sp_idx}] -= v;")
            elif coeff > 0:
                emit(f"        {out}[{sp_idx}] += {coeff} * v;")
            else:
                emit(f"        {out}[{sp_idx}] += ({coeff}) * v;")

    def _emit_dfdp_entry(entry: tuple, out: str, abs_terms: bool, emit) -> None:
        """One reaction's contribution to a case of the df/dp switch: ``v`` and
        its scatter into ``out``, written through ``emit``."""
        kind = entry[0]
        rxn = entry[1]
        if kind == "raw":
            _, _, value_lines, scale_lines, shift_c = entry
            for _ln in scale_lines if abs_terms else value_lines:
                emit(_ln.replace("@OUT@", out).replace("@SHIFT@", f"({shift_c})"))
            return
        if kind == "mm":
            for _ln in entry[2]:
                emit(_ln)
            # A Michaelis–Menten enzyme sits on both sides, so its net
            # stoichiometry is always 0. The Elementary branch below emits
            # `+= (0) * v` for such a spectator; skipping it here keeps
            # every MM reaction from carrying one dead line per column,
            # and Elementary emission is left exactly as it was.
            _scatter_v(rxn, skip_zero=True, out=out, abs_terms=abs_terms, emit=emit)
            return
        geom = _build_geom_terms(rxn)
        if kind == "direct":
            parts = list(geom) if geom else ["1.0"]
        elif kind == "clock":
            # Issue #749: c·∂rate/∂clock for a clock species the rate is
            # multiplied by. The geometry with one factor of that species
            # taken out, times its multiplicity.
            _, _, shift_c, clock_sp = entry
            mult = rxn["reactant_mult"][clock_sp]
            rest = list(geom)
            rest.remove(f"y[{clock_sp}]")
            parts = [f"({shift_c})", f"({rxn['comoving_clock_base']})"]
            if mult != 1:
                parts.append(f"{mult}.0")
            parts.extend(rest)
        else:
            # chain rule: rate uses derived param p_d = f(primaries).
            # ∂rate/∂p_iP = (∂p_d/∂p_iP) * sf * ∏y^m
            #
            # GH #65: this is also the shape a Functional ∂f/∂p takes —
            # ∂f_i/∂p = Σ_r stat_r·netstoich_ir·(∂func_r/∂p)·∏R_r is the same
            # "(derivative expression) × geometry" product with ∂func_r/∂p in
            # place of ∂p_d/∂primary. That expression is the one that may be
            # written in obs[]/func[] symbols, which is why the signature
            # above is decided from these terms.
            _, _, dpd_dprimary_c = entry
            parts = [f"({dpd_dprimary_c})", *geom]
            # Issue #1825: a Functional rate is func·∏R, and ∏R does not move
            # with p, so where a reactant is 0 and func is finite the rate is 0
            # for every p and ∂rate/∂p is 0 (where func is not finite the rate
            # itself is not a number). ∂func/∂p need not be finite there: the
            # .net Hill law's ∂func/∂h holds S^(h-1)·log(S), -inf at S = 0 and
            # h = 1, which times the S = 0 factor read NaN.
            if rxn.get("functional_species_factor"):
                zero = " || ".join(f"y[{s}] == 0.0" for s in sorted(rxn["reactant_mult"]))
                for ln in _lazy_joined(f"        v = ({zero}) ? 0.0 : {' * '.join(parts)};"):
                    emit(ln)
                _scatter_v(rxn, skip_zero=False, out=out, abs_terms=abs_terms, emit=emit)
                return

        for ln in _lazy_joined(f"        v = {' * '.join(parts)};"):
            emit(ln)
        _scatter_v(rxn, skip_zero=False, out=out, abs_terms=abs_terms, emit=emit)

    def _emit_dfdp_switch(out: str, abs_terms: bool, by_param: dict | None = None) -> None:
        """The ``switch (iP)`` shared by ``bngsim_dfdp`` and its term scale.

        One traversal of ``rxns_by_param`` drives both emissions, so the two
        functions cannot come to describe different reaction sets — the failure
        shape that has bitten every paired computation site in this emitter.
        ``by_param`` is the comoving table (issue #545), traversed the same way.
        """
        table = rxns_by_param if by_param is None else by_param
        _emit("    double v;")
        _emit("    switch (iP) {")
        for pidx in sorted(table.keys()):
            if pidx < 0:
                continue
            _emit(f"    case {pidx}:")
            for entry in table[pidx]:
                _emit_dfdp_entry(entry, out, abs_terms, _emit)
            _emit("        break;")

        _emit("    default:")
        _emit("        break;  /* parameter not a rate constant - dfdp = 0 */")
        _emit("    }")
        _emit("")

    # Issue #2191: on a chunked model the switch is split into NOINLINE shard
    # blocks, as bngsim_jac_vec is. Flat, it was one function of every reaction's
    # term for every parameter: fceri_gamma's bngsim_dfdp and its term scale were
    # 12.7 MB of driver.c, compiled serially at -O2 while the shards waited. Its
    # cases are not small either (one of them 12,126 reactions), and a model can
    # have thousands of one-reaction cases, so a block holds _chunk_block_size()
    # reactions' terms taken in the flat switch's order, under their own cases of
    # a switch on iP, and bngsim_dfdp calls, for each case, the blocks that hold
    # its terms, in that order. Each row then sums the same terms in the same
    # order as the flat switch, so the result is the same to the bit.
    _dfdp_blk_sig = ["int iP", "double t", "const double* y", "const double* p"]
    _dfdp_blk_args = ["iP", "t", "y", "p"]
    if dfdp_need_obs:
        _dfdp_blk_sig.append("const double* obs")
        _dfdp_blk_args.append("obs")
    if dfdp_need_func:
        _dfdp_blk_sig.append("const double* func")
        _dfdp_blk_args.append("func")

    def _emit_dfdp_blocks(fn_prefix: str, out: str, abs_terms: bool) -> dict[int, list[str]]:
        """Emit the shard blocks of a chunked model's df/dp switch (or its term
        scale), prototypes first, and return, per case, the calls to them that
        :func:`_emit_dfdp_dispatch` writes in its place."""
        items: list[tuple[int, list[str]]] = []
        for pidx in sorted(rxns_by_param.keys()):
            if pidx < 0:
                continue
            for entry in rxns_by_param[pidx]:
                buf: list[str] = []
                _emit_dfdp_entry(entry, out, abs_terms, buf.append)
                items.append((pidx, buf))
        sig = ", ".join([*_dfdp_blk_sig, f"double* {out}"])
        args = ", ".join([*_dfdp_blk_args, out])
        n_blocks = (len(items) + block_size - 1) // block_size
        width = max(3, len(str(max(n_blocks - 1, 0))))
        protos: list[str] = []
        defs: list[str] = []
        calls: dict[int, list[str]] = {}
        for bi, first in enumerate(range(0, len(items), block_size)):
            name = f"{fn_prefix}_{bi:0{width}d}"
            protos.append(f"void {name}({sig});")
            defs.append(_SHARD_BLOCK_OPEN)
            defs.append(f"BNGSIM_NOINLINE void {name}({sig}) {{")
            defs.append("    double v;")
            defs.append("    switch (iP) {")
            case = None
            for pidx, entry_lines in items[first : first + block_size]:
                if pidx != case:
                    if case is not None:
                        defs.append("        break;")
                    defs.append(f"    case {pidx}:")
                    calls.setdefault(pidx, []).append(f"        {name}({args});")
                    case = pidx
                defs.extend(entry_lines)
            defs.append("        break;")
            defs.append("    default:")
            defs.append("        break;")
            defs.append("    }")
            defs.append("}")
            defs.append(_SHARD_BLOCK_CLOSE)
        for ln in protos:
            _emit(ln)
        _emit("")
        for ln in defs:
            _emit(ln)
        _emit("")
        return calls

    def _emit_dfdp_dispatch(calls: dict[int, list[str]]) -> None:
        """The chunked switch: each case calls the blocks that hold its terms."""
        _emit("    switch (iP) {")
        for pidx in sorted(calls):
            _emit(f"    case {pidx}:")
            for ln in calls[pidx]:
                _emit(ln)
            _emit("        break;")
        _emit("    default:")
        _emit("        break;  /* parameter not a rate constant - dfdp = 0 */")
        _emit("    }")
        _emit("")

    def _emit_dfdp_signature(fn_name: str, out: str) -> None:
        # GH #65: obs and func are appended independently — the way the analytical
        # Jacobian picks its shard-block signature — so a derivative that reads only
        # one does not carry the other, and an Elementary body carries neither
        # (byte-identical to the pre-#65 two-line signature). Continuation lines pack
        # two parameters each, mirroring bngsim_output_sens_dfdp one level up.
        _emit(f"static void {fn_name}(int iP, double t, const double* y,")
        _params = ["const double* p"]
        if dfdp_need_obs:
            _params.append("const double* obs")
        if dfdp_need_func:
            _params.append("const double* func")
        _params.append(f"double* {out}")
        # Align continuation lines under the open paren: len("static void ") +
        # the name + "(". Keeps bngsim_dfdp's emitted text byte-identical.
        pad = " " * (len(fn_name) + 13)
        for _i in range(0, len(_params), 2):
            _pair = ", ".join(_params[_i : _i + 2])
            _tail = ") {" if _i + 2 >= len(_params) else ","
            _emit(f"{pad}{_pair}{_tail}")
        _emit(f"    memset({out}, 0, N_SPECIES * sizeof(double));")
        _emit("")

    dfdp_calls = _emit_dfdp_blocks("dfdp_blk", "dfdp_out", abs_terms=False) if chunk else None
    _emit("/* Compute df/dp_{iP} - partial derivative of RHS w.r.t. parameter iP.")
    _emit("   dfdp_out[i] = sum over reactions r where p_{iP} is the rate constant:")
    _emit("     S[i][r] * sf * product_of_reactant_concs (rate without k_r)")
    _emit("   For derived rate constants (e.g., _rateLaw{N} = chi_X*kon_Y or 5/MEK),")
    _emit("   the chain-rule contributions to each primary parameter are also emitted */")
    _emit_dfdp_signature("bngsim_dfdp", "dfdp_out")
    if dfdp_calls is not None:
        _emit_dfdp_dispatch(dfdp_calls)
    else:
        _emit_dfdp_switch("dfdp_out", abs_terms=False)

    # Zero fixed species
    if fixed_sp:
        _emit("    /* Zero fixed species */")
        for si in sorted(fixed_sp):
            _emit(f"    dfdp_out[{si}] = 0.0;")
    _emit("}")
    _emit("")

    # ── Term scale of df/dp_{iP}: the same sum, taken in magnitude (issue #177) ──
    #
    # Emitted only for a sensitivity run. The switch is O(parameters × reactions)
    # and on a large Functional model it is a real fraction of the compile —
    # BIOMD0000000496 goes from an 18 MB .so to 29 MB, +5.6 s of one-time clang —
    # while a run that never asks for a sensitivity can never call it. Same
    # reasoning, and the same `_want_output_sens` signal, as the GH #198
    # output-sensitivity block one level up.
    if emit_term_scale:
        scale_calls = (
            _emit_dfdp_blocks("dfdp_ts_blk", "scale_out", abs_terms=True) if chunk else None
        )
        _emit("/* Term scale of df/dp_{iP} (issue #177): scale_out[i] is the sum of the")
        _emit("   MAGNITUDES of the very terms bngsim_dfdp sums into dfdp_out[i].")
        _emit("")
        _emit("   dfdp_out[i] is an accumulation of signed contributions, one per")
        _emit("   (reaction, row), and on a model whose species differ by many orders")
        _emit("   those contributions cancel: `dfdp_out[i] = 1e18 - 1e18` is reported as")
        _emit("   0 but carries ~eps*2e18 of roundoff. The VALUE says nothing about the")
        _emit("   size of what cancelled, so the sensitivity error test cannot tell a")
        _emit("   genuinely-zero row from a catastrophically-cancelled one and shrinks h")
        _emit("   chasing accuracy the arithmetic does not have. eps*scale_out[i] is that")
        _emit("   roundoff, per row and per column, and it is what the caller floors the")
        _emit("   sensitivity absolute tolerance with.")
        _emit("")
        _emit("   The decomposition is per (reaction, row) — it does not reach inside a")
        _emit("   single reaction's own dv expression. That is where the cancellation")
        _emit("   this addresses lives: between reactions writing the same row. */")
        _emit_dfdp_signature("bngsim_dfdp_term_scale", "scale_out")
        if scale_calls is not None:
            _emit_dfdp_dispatch(scale_calls)
        else:
            _emit_dfdp_switch("scale_out", abs_terms=True)

        # A fixed species has no ODE row at all, so no terms and no roundoff.
        if fixed_sp:
            _emit("    /* Zero fixed species */")
            for si in sorted(fixed_sp):
                _emit(f"    scale_out[{si}] = 0.0;")
        _emit("}")
        _emit("")

    # ── Comoving df/dp (issue #545) ─────────────────────────────────
    # The column a case integrates is V = S + c·f, forced by the derivative of f
    # along a shift of its parameter together with every clock. Every reaction
    # contributes what it does to the plain column, except a clock-dependent
    # Functional law, whose comoving ∂func/∂p stands in for all of its plain terms.
    # A reaction that multiplies its rate by a clock species adds c·∂rate/∂clock
    # (issue #749): the column's clock rows are held at zero, so J·V does not.
    if comoving:
        clock_set = set(comoving_clock_species)
        rxns_by_case: dict[int, list[tuple]] = {}
        for virtual, param, shift_c in comoving_cases or ():
            entries: list[tuple] = []
            for rxn in rxn_data:
                if "comoving_clock_base" in rxn:
                    for clock_sp in sorted(clock_set & set(rxn["reactant_mult"])):
                        entries.append(("clock", rxn, shift_c, clock_sp))
                if rxn["param_idx"] == param:
                    entries.append(("direct", rxn))
                replaced = "comoving_terms" in rxn
                lo, hi = rxn.get("functional_terms_span", (0, 0))
                for j, (primary_pidx, dpd_dprimary_c) in enumerate(rxn.get("derived_terms", [])):
                    if primary_pidx != param or (replaced and lo <= j < hi):
                        continue
                    entries.append(("derived", rxn, dpd_dprimary_c))
                if replaced and virtual in rxn["comoving_terms"]:
                    entries.append(("derived", rxn, rxn["comoving_terms"][virtual]))
                for primary_pidx, v_lines in rxn.get("mm_terms", []):
                    if primary_pidx == param:
                        entries.append(("mm", rxn, v_lines))
            if comoving_clock_lines is not None:
                entries.append(("raw", None, *comoving_clock_lines, shift_c))
            rxns_by_case[virtual] = entries

        _emit("/* Comoving df/dp (issue #545). Case iP >= N_PARAMS is a column V = S + c*f for")
        _emit(
            "   a parameter that moves a clock crossing at c = d(t_star)/dp: the derivative of f"
        )
        _emit("   along that parameter and every clock together, whose singular terms at the")
        _emit("   crossing cancel. bngsim_codegen_comoving_case lists the cases. */")
        _emit_dfdp_signature("bngsim_dfdp_comoving", "dfdp_out")
        _emit_dfdp_switch("dfdp_out", abs_terms=False, by_param=rxns_by_case)
        if fixed_sp:
            _emit("    /* Zero fixed species */")
            for si in sorted(fixed_sp):
                _emit(f"    dfdp_out[{si}] = 0.0;")
        _emit("}")
        _emit("")
        if emit_term_scale:
            _emit("/* Term scale of the comoving df/dp (issues #177, #545). */")
            _emit_dfdp_signature("bngsim_dfdp_term_scale_comoving", "scale_out")
            _emit_dfdp_switch("scale_out", abs_terms=True, by_param=rxns_by_case)
            if fixed_sp:
                _emit("    /* Zero fixed species */")
                for si in sorted(fixed_sp):
                    _emit(f"    scale_out[{si}] = 0.0;")
            _emit("}")
            _emit("")

    # ── Jacobian-vector product: J * v ──────────────────────────────
    # Build one line-group per contributing reaction (those with a scalar rate
    # constant and ≥1 reactant); reactions without are skipped (no group). The
    # body is then either spliced inline (flat, byte-identical) or split into
    # NOINLINE jacv_blk_* helpers (chunked) — see _emit_chunked_blocks.
    jacv_groups: list[list[str]] = []
    for rxn_idx, rxn in enumerate(rxn_data):
        pidx = rxn["param_idx"]
        sf = rxn["stat_factor"]
        stoich = rxn["stoich"]
        rmult = rxn["reactant_mult"]

        if pidx < 0 or not rmult:
            continue

        grp: list[str] = []
        g = grp.append
        g(f"    /* Reaction {rxn_idx + 1} */")

        # GH #75: amount_valued reactants enter the rate by their amount, so
        # ∂rate/∂x_j carries the same constant ∏ V_c^mult (the y-derivative is
        # w.r.t. the stored value, and rate = k·sf·(∏V_c^m)·∏x^m). None ⇒ no
        # factor (byte-identical for .net / V=1 / hOSU=false).
        amount_factor_c = rxn.get("amount_factor_c")

        # For each unique reactant species j:
        for sp_j, m_j in sorted(rmult.items()):
            # dv_r/dx_j = k * af * sf * m_j * x_j^{m_j-1} * ∏_{l≠j} x_l^{m_l}
            parts = [f"p[{pidx}]"]
            if amount_factor_c is not None:
                parts.append(amount_factor_c)
            if sf != 1.0:
                parts.append(_c_scalar(sf))
            parts.append(str(m_j))

            # x_j^{m_j - 1}
            for _ in range(m_j - 1):
                parts.append(f"y[{sp_j}]")

            # ∏_{l≠j} x_l^{m_l}
            for sp_l, m_l in sorted(rmult.items()):
                if sp_l != sp_j:
                    for _ in range(m_l):
                        parts.append(f"y[{sp_l}]")

            g(f"    dv_dxj = {' * '.join(parts)};")
            g(f"    contrib = dv_dxj * v[{sp_j}];")

            for sp_i, coeff in sorted(stoich.items()):
                if coeff == 1:
                    g(f"    Jv_out[{sp_i}] += contrib;")
                elif coeff == -1:
                    g(f"    Jv_out[{sp_i}] -= contrib;")
                elif coeff > 0:
                    g(f"    Jv_out[{sp_i}] += {coeff} * contrib;")
                else:
                    g(f"    Jv_out[{sp_i}] += ({coeff}) * contrib;")
        jacv_groups.append(grp)

    # GH #67: the Functional reactions' J·v contributions, appended after every
    # Elementary group so an Elementary model's accumulation order — and its whole
    # emitted body — is untouched. These groups are self-contained ``{ … }`` blocks
    # declaring their own locals, so they mix into the chunked blocks below without
    # needing anything from the Elementary preamble.
    jacv_groups.extend(fjacv_groups)

    # The Functional groups are the only ones that read t / obs[] / func[]; the
    # Elementary ones are written purely in y[]/p[]/v[], so the block signature is
    # byte-identical whenever there are none (mirrors how the analytical Jacobian
    # picks _blk_sig from what its bodies actually reference).
    _jacv_blk_sig = ["const double* y", "const double* p", "const double* v"]
    _jacv_blk_args = ["y", "p", "v"]
    if fjacv_groups:
        _jacv_blk_sig.insert(0, "double t")
        _jacv_blk_args.insert(0, "t")
    if jacv_need_obs:
        _jacv_blk_sig.append("const double* obs")
        _jacv_blk_args.append("obs")
    if jacv_need_func:
        _jacv_blk_sig.append("const double* func")
        _jacv_blk_args.append("func")
    _jacv_blk_sig.append("double* Jv_out")
    _jacv_blk_args.append("Jv_out")

    jacv_block_defs: list[str] = []
    jacv_call_lines: list[str] = []
    jacv_block_protos: list[str] = []
    jacv_inf_call_lines: list[str] = []
    # Issue #1939: the groups as the shared J·v body runs them, a Functional
    # group whose derivative can be infinite in its guarded form.
    body_groups = jacv_groups
    if guarded_jacv_groups is not None:
        body_groups = [*jacv_groups[: len(jacv_groups) - len(fjacv_groups)], *guarded_jacv_groups]
    if chunk and guarded_jacv_groups is not None:
        jacv_block_defs, jacv_call_lines, jacv_inf_call_lines, jacv_block_protos = (
            _emit_jacv_blocks_at_infinite_slopes(
                jacv_groups,
                body_groups,
                signature_params=", ".join(_jacv_blk_sig),
                call_args=", ".join(_jacv_blk_args),
                block_size=block_size,
            )
        )
    elif chunk:
        jacv_block_defs, jacv_call_lines, jacv_block_protos = _emit_chunked_blocks(
            jacv_groups,
            fn_prefix="jacv_blk",
            signature_params=", ".join(_jacv_blk_sig),
            call_args=", ".join(_jacv_blk_args),
            block_size=block_size,
            preamble=("double dv_dxj, contrib;",),
        )
    if chunk:
        # Prototypes (kept in the driver TU) precede the definitions so
        # bngsim_jac_vec can call the blocks after they are lifted into separate
        # units by compile_rhs (GH #160).
        for ln in jacv_block_protos:
            _emit(ln)
        _emit("")
        for ln in jacv_block_defs:
            _emit(ln)
        _emit("")

    _emit("/* Compute J * v (Jacobian-vector product).")
    _emit("   J[i][j] = sum over reactions r: S[i][r] * dv_r/dx_j")
    _emit("   For elementary: dv_r/dx_j = k_r * sf * m_j * x_j^{m_j-1} * prod_{l!=j} x_l^{m_l}")
    if fjacv_groups:
        _emit("   For functional (GH #67): the same per-species chain rule and")
        _emit("   per-observable product rule the analytical Jacobian emits, with the")
        _emit("   matvec fused into the scatter — no n*n matrix is ever formed.")
    _emit("   Output: Jv_out[i] = sum_j J[i][j] * v[j] */")
    # Two parameters per line, like bngsim_dfdp above, so the Elementary
    # (t, y) / (p, v) / (Jv_out) packing is unchanged byte for byte.
    _jacv_params = ["double t", "const double* y", "const double* p", "const double* v"]
    if jacv_need_obs:
        _jacv_params.append("const double* obs")
    if jacv_need_func:
        _jacv_params.append("const double* func")
    _jacv_params.append("double* Jv_out")

    def _emit_jacv_head(name: str, extra: str = "") -> None:
        params = [*_jacv_params[:-1], _jacv_params[-1] + extra]
        pad = " " * (len(name) + 1)
        for _i in range(0, len(params), 2):
            _pair = ", ".join(params[_i : _i + 2])
            _head = f"{name}(" if _i == 0 else pad
            _tail = ") {" if _i + 2 >= len(params) else ","
            _emit(f"{_head}{_pair}{_tail}")

    def _emit_jacv_tail() -> None:
        # Zero fixed species
        if fixed_sp:
            _emit("")
            _emit("    /* Zero fixed species */")
            for si in sorted(fixed_sp):
                _emit(f"    Jv_out[{si}] = 0.0;")
        _emit("}")
        _emit("")

    _jacv_args = ", ".join(prm.rsplit(" ", 1)[1].lstrip("*") for prm in _jacv_params)
    if guarded_jacv_groups is not None and not chunk:
        # Issue #1939: one body for both J·v, the flag a constant at each call.
        for ln in (*_ALWAYS_INLINE_C, *_IS_INF_C):
            _emit(ln)
        _emit_jacv_head(
            "static BNGSIM_ALWAYS_INLINE void bngsim_jac_vec_body",
            ", const int at_infinite_slopes",
        )
        _emit("    memset(Jv_out, 0, N_SPECIES * sizeof(double));")
        _emit("")
        _emit("    double dv_dxj, contrib;")
        for grp in body_groups:
            lines.extend(grp)
        _emit_jacv_tail()
        _emit_jacv_head("static void bngsim_jac_vec")
        _emit(f"    bngsim_jac_vec_body({_jacv_args}, 0);")
        _emit("}")
        _emit("")
    else:
        _emit_jacv_head("static void bngsim_jac_vec")
        _emit("    memset(Jv_out, 0, N_SPECIES * sizeof(double));")
        _emit("")
        if chunk:
            _emit("    (void)t;")
            lines.extend(jacv_call_lines)
        else:
            _emit("    double dv_dxj, contrib;")
            for grp in jacv_groups:
                lines.extend(grp)
        _emit_jacv_tail()

    if guarded_jacv_groups is not None:
        # Issue #1939: J·v with an infinite term at a 0 entry read as 0, for the
        # calls where bngsim_jac_vec returned a value that is not finite. A cold
        # path, kept out of the sensitivity RHS that calls it.
        _emit("/* J * v as bngsim_jac_vec computes it, but an infinite term whose v entry is")
        _emit("   0 is read as 0: k*sqrt(A) at A = 0 (issue #1939). */")
        _emit_jacv_head("static BNGSIM_NOINLINE void bngsim_jac_vec_at_infinite_slopes")
        if chunk:
            _emit("    memset(Jv_out, 0, N_SPECIES * sizeof(double));")
            _emit("")
            _emit("    (void)t;")
            lines.extend(jacv_inf_call_lines)
            _emit_jacv_tail()
        else:
            _emit(f"    bngsim_jac_vec_body({_jacv_args}, 1);")
            _emit("}")
            _emit("")

    def _emit_ysdot_loop(indent: str) -> None:
        """``ySdot = Jv + dfdp`` after bngsim_jac_vec. Issue #1939: with a
        guarded J·v, the same loop sums ``Jv[i] - Jv[i]``, 0 for a finite entry
        and NaN for any other (the build has no -ffast-math to fold it), and only
        a NaN sum calls the guarded J·v, into ySdot, and adds dfdp to it."""
        if guarded_jacv_groups is None:
            _emit(f"{indent}for (int i = 0; i < N_SPECIES; ++i) {{")
            _emit(f"{indent}    ySdot[i] = Jv[i] + dfdp[i];")
            _emit(f"{indent}}}")
            return
        _emit(f"{indent}double nonfinite_jv = 0.0;")
        _emit(f"{indent}for (int i = 0; i < N_SPECIES; ++i) {{")
        _emit(f"{indent}    ySdot[i] = Jv[i] + dfdp[i];")
        _emit(f"{indent}    nonfinite_jv += Jv[i] - Jv[i];")
        _emit(f"{indent}}}")
        _emit(f"{indent}if (nonfinite_jv != nonfinite_jv) {{")
        # Into ySdot, not Jv: with Jv handed to the call, MODEL1112050000's
        # sensitivity runs took 13-18% longer though the call never ran (Jv
        # escapes, so the inlined bngsim_jac_vec keeps it in memory). Nor a third
        # array, which would grow the frame the build caps. As written, the
        # guarded models' runs take 0.999-1.022 of the unguarded time.
        _emit(f"{indent}    bngsim_jac_vec_at_infinite_slopes(t, y, p, yS{_jacv_ctx}, ySdot);")
        _emit(f"{indent}    for (int i = 0; i < N_SPECIES; ++i) {{")
        _emit(f"{indent}        ySdot[i] += dfdp[i];")
        _emit(f"{indent}    }}")
        _emit(f"{indent}}}")

    # ── Complete sensitivity RHS: ySdot = J * yS + df/dp_{iS} ──────
    # The obs[]/func[] fill blocks (GH #65, chunked models only) live at file
    # scope ahead of the driver, like the jacv blocks above; compile_rhs lifts
    # both into parallel translation units on the sentinel comments.
    for ln in (*obs_fs, *func_fs):
        _emit(ln)
    if obs_fs or func_fs:
        _emit("")

    _emit("/* CVODES sensitivity RHS (CVSensRhs1Fn signature).")
    _emit("   Computes: ySdot = J(t,y) * yS + df/dp_{iS}")
    _emit("   where iS is the sensitivity index and plist maps iS to param index. */")
    _emit("")
    _emit("typedef struct {")
    _emit("    double* param_values;  /* runtime parameter array */")
    _emit("    int* plist;            /* plist[iS] = parameter index for sensitivity iS */")
    _emit("    int n_sens;            /* number of sensitivity parameters */")
    _emit("} CodegenSensUserData;")
    _emit("")
    _emit("BNGSIM_EXPORT int bngsim_codegen_sens_rhs(int Ns, double t,")
    _emit("                            double* y, double* ydot,")
    _emit("                            int iS, double* yS, double* ySdot,")
    _emit("                            void* user_data,")
    _emit("                            double* tmp1, double* tmp2) {")
    _emit("    CodegenSensUserData* data = (CodegenSensUserData*)user_data;")
    _emit("    double* p = data->param_values;")
    _emit("    int iP = data->plist[iS];  /* actual parameter index */")
    _emit("")
    if obs_in or func_in:
        # GH #65: the same emitters the RHS uses, so a Functional ∂f/∂p and the
        # RHS it differentiates never read divergent intermediates. Computed per
        # call — CVSensRhs1Fn is invoked once per sensitivity column, so an
        # Ns-column step recomputes these Ns times. Deduplicating that would mean
        # caller-owned buffers on CodegenSensUserData (an ABI widening mirrored in
        # two C++ translation units); the block is a handful of statements on the
        # models this serves, so it is recomputed instead.
        _emit("    /* Observables / functions (needed by Functional df/dp) */")
        for ln in (*obs_in, *func_in):
            _emit(ln)
        _emit("")
    _dfdp_ctx = "".join(
        s for s, want in ((", obs", dfdp_need_obs), (", func", dfdp_need_func)) if want
    )
    _jacv_ctx = "".join(
        s for s, want in ((", obs", jacv_need_obs), (", func", jacv_need_func)) if want
    )
    _emit("    /* 1. Compute df/dp_{iP} */")
    _emit("    double dfdp[N_SPECIES];")
    _emit(f"    bngsim_dfdp(iP, t, y, p{_dfdp_ctx}, dfdp);")
    _emit("")
    _emit("    /* 2. Compute J * yS */")
    _emit("    double Jv[N_SPECIES];")
    _emit(f"    bngsim_jac_vec(t, y, p, yS{_jacv_ctx}, Jv);")
    _emit("")
    _emit("    /* 3. ySdot = J * yS + df/dp */")
    _emit_ysdot_loop("    ")
    _emit("")
    _emit("    return 0;")
    _emit("}")
    _emit("")

    def _emit_comoving_exports() -> None:
        """Issue #545: the comoving driver, its term scale, and the two tables the
        solver reads the cases through. Nothing for a model without a case."""
        if not comoving:
            return
        _emit("")
        _emit("/* Comoving CVODES sensitivity RHS (issue #545). Same signature and user data as")
        _emit("   bngsim_codegen_sens_rhs, but plist[iS] names the comoving case the column")
        _emit("   integrates (a bngsim_codegen_comoving_case index, >= N_PARAMS), and the")
        _emit("   column is V = S + c*f with the clock rows left at zero. */")
        _emit("BNGSIM_EXPORT int bngsim_codegen_sens_rhs_comoving(int Ns, double t,")
        _emit("                            double* y, double* ydot,")
        _emit("                            int iS, double* yS, double* ySdot,")
        _emit("                            void* user_data,")
        _emit("                            double* tmp1, double* tmp2) {")
        _emit("    CodegenSensUserData* data = (CodegenSensUserData*)user_data;")
        _emit("    double* p = data->param_values;")
        _emit("    int iP = data->plist[iS];  /* comoving case */")
        _emit("")
        if obs_in or func_in:
            _emit("    /* Observables / functions (needed by Functional df/dp) */")
            for ln in (*obs_in, *func_in):
                _emit(ln)
            _emit("")
        _emit("    double dfdp[N_SPECIES];")
        _emit(f"    bngsim_dfdp_comoving(iP, t, y, p{_dfdp_ctx}, dfdp);")
        _emit("    double Jv[N_SPECIES];")
        _emit(f"    bngsim_jac_vec(t, y, p, yS{_jacv_ctx}, Jv);")
        _emit_ysdot_loop("    ")
        _emit("")
        _emit("    return 0;")
        _emit("}")
        _emit("")
        if emit_term_scale:
            _emit("BNGSIM_EXPORT int bngsim_codegen_sens_term_scale_comoving(int Ns, double t,")
            _emit("                            double* y, int iS, double* scale_out,")
            _emit("                            void* user_data) {")
            _emit("    CodegenSensUserData* data = (CodegenSensUserData*)user_data;")
            _emit("    double* p = data->param_values;")
            _emit("    int iP = data->plist[iS];  /* comoving case */")
            _emit("    (void)Ns;")
            _emit("")
            if obs_in or func_in:
                _emit("    /* Observables / functions (needed by Functional df/dp) */")
                for ln in (*obs_in, *func_in):
                    _emit(ln)
                _emit("")
            _emit(f"    bngsim_dfdp_term_scale_comoving(iP, t, y, p{_dfdp_ctx}, scale_out);")
            _emit("    return 0;")
            _emit("}")
            _emit("")
        _emit("/* The k-th comoving case of parameter iP: its index for the comoving RHS")
        _emit("   (returned), and in *c_out the shift c = d(t_star)/dp of the crossings it is")
        _emit("   for. -1 past the last case. The solver enters a case only at a crossing whose")
        _emit("   d(t_star)/dp matches *c_out. (Issue #545) */")
        _emit("BNGSIM_EXPORT int bngsim_codegen_comoving_case(int iP, int k, const double* p,")
        _emit("                            double* c_out) {")
        _emit("    (void)p;")
        _emit("    switch (iP) {")
        by_param_cases: dict[int, list[tuple[int, str]]] = {}
        for virtual, param, c_c in comoving_cases or ():
            by_param_cases.setdefault(param, []).append((virtual, c_c))
        for param in sorted(by_param_cases):
            _emit(f"    case {param}:")
            for k, (virtual, c_c) in enumerate(by_param_cases[param]):
                _emit(f"        if (k == {k}) {{ *c_out = {c_c}; return {virtual}; }}")
            _emit("        return -1;")
        _emit("    default:")
        _emit("        return -1;")
        _emit("    }")
        _emit("}")
        _emit("")
        _emit("/* What a case's singular powers are doing at these parameter values, as bits.")
        _emit("   1: its crossing is approached through one (a closing edge), so the solver")
        _emit("      puts the column in its frame before the crossing.")
        _emit("   2: every power it has closes, with an exponent of 1 or more now, so the frame")
        _emit("      is of no use and the column stays plain. (Issue #760)")
        _emit("   4: one of its powers, opening or closing, has an exponent under 1 now, so the")
        _emit("      plain column's forcing is unbounded at the crossing, or no number there.")
        _emit("      (Issue #958) */")
        _emit(
            "BNGSIM_EXPORT int bngsim_codegen_comoving_approach(int case_idx, const double *p) {"
        )
        for virtual, closing, idle, under_one in sorted(comoving_approach):
            singular = " || ".join(closing) or "0"
            plain_fails = " || ".join(under_one) or "0"
            _emit(
                f"    if (case_idx == {int(virtual)}) return (({singular}) ? 1 : ({idle}) ? 2 : 0)"
                f" | (({plain_fails}) ? 4 : 0);"
            )
        _emit("    (void)case_idx;")
        _emit("    (void)p;")
        _emit("    return 0;")
        _emit("}")
        _emit("")
        _emit("/* The k-th unit-rate clock species, whose rows a comoving column keeps at zero;")
        _emit("   -1 past the last. (Issue #545) */")
        _emit("BNGSIM_EXPORT int bngsim_codegen_comoving_clock(int k) {")
        for k, species_idx in enumerate(comoving_clock_species):
            _emit(f"    if (k == {k}) return {int(species_idx)};")
        _emit("    (void)k;")
        _emit("    return -1;")
        _emit("}")
        if not comoving_slot_powers:
            return
        _emit("")
        _emit("/* Where branch slot iP of a held copy switches a power of the time, or of a")
        _emit("   counter, that is singular at these parameter values (an exponent under 1) on")
        _emit("   or off, and the crossing at the time t is that power's edge (its base is 0")
        _emit("   there to rounding, or cannot be asked: it reads a counter or a state), the")
        _emit("   sides of t such powers are on, as bits: 1 before, 2 after. 0 where there is")
        _emit("   none. A column in a frame on that side, at another switch's rate on the")
        _emit("   same instant, keeps this power's unbounded forcing. (Issue #2054) */")
        _emit("BNGSIM_EXPORT int bngsim_codegen_slot_power(int iP, double t, const double* p) {")
        _emit("    (void)t;")
        _emit("    (void)p;")
        _emit("    switch (iP) {")
        for slot_idx, tests in comoving_slot_powers:
            _emit(f"    case {int(slot_idx)}: return {' | '.join(f'({x})' for x in tests)};")
        _emit("    default: return 0;")
        _emit("    }")
        _emit("}")

    def _emit_counter_power_export() -> None:
        """Issue #948: whether a rate law has a power of a counter clock that is
        singular at the run's values, and which species the counters are. Read
        off the powers themselves, so a window written in numbers, which has no
        comoving case at all, says so too."""
        if not counter_powers:
            return
        _emit("")
        _emit("/* The k-th counter clock species that a rate law has a power of with an exponent")
        _emit(
            "   between 0 and 1 at these parameter values; -1 past the last. A column that moves"
        )
        _emit("   such a counter itself has no comoving frame under the power. (Issue #948) */")
        _emit("BNGSIM_EXPORT int bngsim_codegen_counter_power(int k, const double* p) {")
        _emit("    (void)p;")
        for species_idx, tests in counter_powers:
            _emit(f"    if ({' || '.join(tests)}) {{")
            _emit(f"        if (k == 0) return {int(species_idx)};")
            _emit("        --k;")
            _emit("    }")
        _emit("    return -1;")
        _emit("}")

    def _emit_edge_without_case_export() -> None:
        """Issue #1003: the parameters whose column has no frame to cross the
        edge of a singular power in. Emitted with or without a comoving case:
        a model in which no shift is a number has none."""
        if not edges_without_case:
            return
        _emit("")
        _emit("/* Whether parameter iP moves the edge of a power of the time, or of a counter,")
        _emit("   that is singular at these parameter values (an exponent under 1), has no")
        _emit("   comoving case that removes that power from its column, and the crossing at")
        _emit("   the time t is that edge, where the power's base is written in the time and")
        _emit("   the parameters and can be asked: 1, or 0. The plain column's forcing is")
        _emit("   unbounded at such an edge. Any parameter moves an edge whose base reads a")
        _emit("   state. (Issue #1003) */")
        _emit("BNGSIM_EXPORT int bngsim_codegen_edge_without_case(int iP, double t,")
        _emit("                            const double* p) {")
        _emit("    (void)t;")
        _emit("    (void)p;")
        # Under -1: the powers whose base reads a state, which any parameter
        # can move the zero of.
        every = [
            test for param_idx, tests in edges_without_case if param_idx < 0 for test in tests
        ]
        _emit("    switch (iP) {")
        for param_idx, tests in edges_without_case:
            if param_idx >= 0:
                both = " || ".join(dict.fromkeys((*tests, *every)))
                _emit(f"    case {int(param_idx)}: return ({both}) ? 1 : 0;")
        _emit(f"    default: return ({' || '.join(every) or '0'}) ? 1 : 0;")
        _emit("    }")
        _emit("}")

    # ── Term scale of the sensitivity RHS (issue #177) ──────────────────────
    if not emit_term_scale:
        _emit_comoving_exports()
        _emit_counter_power_export()
        _emit_edge_without_case_export()
        return "\n".join(lines) + "\n"

    # A separate entry point rather than an extra output on the RHS above: the
    # RHS is called once per column per step and this is called a handful of
    # times per run, so folding the magnitude sum into it would put a fabs and an
    # add on the hot path for every row of every step. The emitted arithmetic of
    # bngsim_codegen_sens_rhs is byte-identical to the pre-#177 text.
    #
    # This reports the ∂f/∂p half only. The J·yS half's terms are Σ_j|J_ij||s_j|,
    # which the caller already has an analytical Jacobian to form, and on the
    # models this defect appears in it is the ∂f/∂p sum that cancels: the states
    # differ by many orders and ∂f/∂p is a difference of large fluxes, while the
    # rows whose |s_j| are large are not the rows whose |s_i| has decayed to zero.
    _emit("/* Term scale of the sensitivity RHS's ∂f/∂p column (issue #177).")
    _emit("   scale_out[i] = Σ|terms| accumulated into row i of ∂f/∂p_{plist[iS]}.")
    _emit("   eps * scale_out[i] is the roundoff floor of that row: below it, the")
    _emit("   sensitivity error test is asking for accuracy float64 cannot deliver")
    _emit("   and CVODES shrinks h without bound. Same user_data as the RHS. */")
    _emit("BNGSIM_EXPORT int bngsim_codegen_sens_term_scale(int Ns, double t,")
    _emit("                            double* y, int iS, double* scale_out,")
    _emit("                            void* user_data) {")
    _emit("    CodegenSensUserData* data = (CodegenSensUserData*)user_data;")
    _emit("    double* p = data->param_values;")
    _emit("    int iP = data->plist[iS];  /* actual parameter index */")
    _emit("    (void)Ns;")
    _emit("")
    if obs_in or func_in:
        # The same recomputation the RHS does, for the same reason: a Functional
        # ∂f/∂p is written in obs[]/func[] symbols.
        _emit("    /* Observables / functions (needed by Functional df/dp) */")
        for ln in (*obs_in, *func_in):
            _emit(ln)
        _emit("")
    _emit(f"    bngsim_dfdp_term_scale(iP, t, y, p{_dfdp_ctx}, scale_out);")
    _emit("    return 0;")
    _emit("}")
    _emit_comoving_exports()
    _emit_counter_power_export()
    _emit_edge_without_case_export()

    return "\n".join(lines) + "\n"


def functional_sens_rhs_enabled() -> bool:
    """Whether the analytic sensitivity RHS may cover Functional rate laws (GH #67).

    ``BNGSIM_NO_FUNCTIONAL_SENS_RHS=1`` restores the pre-#67 behaviour — a
    Functional model back on CVODES' internal difference quotient — for an A/B,
    mirroring ``BNGSIM_NO_CODEGEN_JAC`` for the compiled Jacobian.

    Read through this one predicate everywhere, because the hatch has to reach two
    places that must agree: the emitter, and the **.net cache key**. The .net key is
    built from the file's bytes plus cheap flags, not from the generated source, so
    a hatch that only the emitter honoured would let a hatched run collide with a
    .so compiled without it (and the other way round) — a silently wrong A/B. The
    model-based path hashes its source, so it is safe either way; keying both off
    this makes that not a thing to remember.
    """
    return os.environ.get("BNGSIM_NO_FUNCTIONAL_SENS_RHS") != "1"


def want_sens_rhs(model) -> bool:
    """Whether THIS build should emit a sensitivity RHS at all (issues #209, #217).

    A plain ``Simulator(model, method="ode")`` never installs forward sensitivities
    (``CVodeSensInit1`` is not called), so every second of ``sp.diff`` and every
    byte of ``bngsim_codegen_sens_rhs`` it emitted was thrown away — on
    ``BIOMD0000000496`` that is 46 s of codegen instead of 29 s, and a 26.7 MB
    ``.so`` instead of 1.8 MB. It is the same reasoning, and the same
    ``_want_output_sens`` signal, that already gates the GH #198 output-sensitivity
    evaluator.

    **Issue #209 scoped this to the Functional/MM half** on the reasoning that the
    Elementary sens RHS is plain text emission with no sympy in it, so gating it
    would buy no derivation time — only source size — while costing every
    all-Elementary model its byte-identical source. That was right about the
    derivation and wrong about the size (issue #217): on the 20 largest ``.net``
    models the Elementary sens RHS is **55.6% of the plain build's C source**, a
    symbol the run never installs, and because ``_resolve_opt_flag`` picks its tier
    from total translation-unit size, that dead weight held five of them — including
    ``fceri_fyn`` — at a *lower* ``-O`` for the RHS the solve does call. So the gate
    now covers both halves, and the flag stopped saying "functional".

    What the widening did not cost, contrary to the concern that held it back: a
    plain build and a sensitivity build have not shared a cache entry since #177
    put ``:sens_term_scale`` in the key, so this changes what is *in* the plain
    entry rather than how many entries exist.

    This is the *request* half only. Whether the Functional extension of that RHS
    (GH #67) is permitted is :func:`functional_sens_rhs_enabled`, and the two are
    now genuinely independent: with the hatch set, a sensitivity run still emits the
    Elementary sens RHS. Both reach the cache key separately for that reason — see
    :func:`compute_model_codegen_hash`.

    Two things have to hold for this to be a gate and not a silent downgrade to
    CVODES' difference quotient, and both are checked by the callers rather than
    here: the ``.so`` cache key must carry the resolved flag (above), and any entry
    point that takes ``sensitivity_params`` as a *method* argument must regenerate a
    plain artifact rather than reuse it
    (:meth:`bngsim.Simulator._prepare_output_sens_codegen`).
    """
    return bool(getattr(model, "_want_output_sens", False))


# ─── Compilation + caching ───────────────────────────────────────────


def _shared_lib_suffix() -> str:
    """Return the platform-specific shared library file extension."""
    system = platform.system()
    if system == "Darwin":
        return ".dylib"
    elif system == "Windows":
        return ".dll"
    else:
        return ".so"


class _UnreadableCC(RuntimeError):
    """``CC`` cannot be split into a command line (an unclosed quote): the
    environment's mistake, which no installed compiler would fix."""


def _shell_would_change(text: str) -> bool:
    """Whether splitting ``text`` as the shell does could make of it anything but
    itself: it has a blank, a quote or a backslash in it."""
    return any(ch.isspace() or ch in "'\"\\" for ch in text)


def _find_c_compiler() -> list[str]:
    """Find the best available C compiler and return its base command.

    Returns a list of command-line tokens for the compiler invocation.

    Search order:
      1. CC environment variable (user override)
      2. Platform defaults:
         - Windows: cl.exe (MSVC), then gcc (MinGW)
         - Unix: cc

    On Linux and macOS ``CC`` is a command line, split as the shell splits it,
    as make and CMake read it: ``CC="ccache cc"`` or ``CC="cc -arch x86_64"``
    is a compiler and its arguments (issue #1759). A path with a space in it is
    quoted, except that a ``CC`` which as a whole names an executable (a path
    with a space, a quote or a backslash in it) is that executable, as it was
    before ``CC`` was split. On Windows it is one path,
    as it always was, since a path there often has a space in it and a
    backslash, which the shell's rules would take as an escape. A ``CC`` that
    is empty or only blanks is not set.

    Raises :class:`_UnreadableCC`, a ``RuntimeError``, when ``CC`` cannot be
    split (an unclosed quote), and ``RuntimeError`` on Windows when neither
    ``cl`` nor ``gcc`` is found.
    """
    import shutil

    # Honor CC environment variable
    cc_env = os.environ.get("CC", "")
    system = platform.system()
    if cc_env.strip():
        if system == "Windows" or (_shell_would_change(cc_env) and shutil.which(cc_env)):
            return [cc_env]
        try:
            tokens = shlex.split(cc_env)
        except ValueError as err:
            raise _UnreadableCC(
                f"CC={cc_env!r} cannot be read as a command line ({err}). Set CC to a "
                "compiler, with any arguments after it, as a shell would run it."
            ) from None
        if tokens:
            return tokens

    if system == "Windows":
        # Try MSVC cl.exe first, then MinGW gcc
        if shutil.which("cl"):
            return ["cl"]
        if shutil.which("gcc"):
            return ["gcc"]
        raise RuntimeError(
            "No C compiler found. Install Visual Studio Build Tools (cl.exe) or MinGW (gcc)."
        )
    else:
        # Unix: cc is the standard symlink to the default compiler
        return ["cc"]


def _resolve_codegen_timeout() -> float | None:
    """Return the cc timeout in seconds, honoring BNGSIM_CODEGEN_TIMEOUT.

    A value of ``0`` (or any non-positive number) disables the timeout.
    """
    raw = os.environ.get("BNGSIM_CODEGEN_TIMEOUT")
    if raw is None:
        return float(_DEFAULT_CODEGEN_TIMEOUT)
    try:
        val = float(raw)
    except ValueError:
        _notices.log(
            logger,
            "config.ignored_setting",
            "Ignoring invalid BNGSIM_CODEGEN_TIMEOUT=%r; using default %d s",
            raw,
            _DEFAULT_CODEGEN_TIMEOUT,
        )
        return float(_DEFAULT_CODEGEN_TIMEOUT)
    return val if val > 0 else None


def _resolve_opt_flag(compiler_name: str, source_size: int, chunked: bool = False) -> str:
    """Pick the optimization flag for the compiler and C-source size.

    Defaults to a high level for small sources, a low level once the source
    crosses _CODEGEN_BIG_SOURCE_BYTES, and no optimization (-O0) once it crosses
    _CODEGEN_HUGE_SOURCE_BYTES (where -O1's compile time would blow the timeout).
    BNGSIM_CODEGEN_OPT overrides the choice with an explicit level: an integer
    0-3, or the words "high"/"low"/"none".

    ``chunked`` sources (Tier-1 NOINLINE blocks) sidestep the size-based downshift
    entirely: the size tiers exist only to tame the flat giant function, which
    chunking eliminates, so a chunked source compiles at the "medium" level
    (-O2 / /O2) at any size — full optimization in minutes, not -O0 forever.
    """
    is_msvc = compiler_name == "cl"
    # MSVC accepts /Od (off), /O1 (size) and /O2 (speed); cap levels accordingly.
    high = "/O2" if is_msvc else "-O3"
    medium = "/O2" if is_msvc else "-O2"
    low = "/O1" if is_msvc else "-O1"
    none = "/Od" if is_msvc else "-O0"

    override = os.environ.get("BNGSIM_CODEGEN_OPT")
    if override is not None:
        token = override.strip().lower()
        if token == "high":
            return high
        if token == "low":
            return low
        if token == "none":
            return none
        if token.isdigit():
            level = int(token)
            if is_msvc:
                # MSVC has no /O0 or /O3; map 0→/Od, 1→/O1, ≥2→/O2.
                return "/Od" if level == 0 else ("/O1" if level == 1 else "/O2")
            return f"-O{min(level, 3)}"
        _notices.log(
            logger,
            "config.ignored_setting",
            "Ignoring invalid BNGSIM_CODEGEN_OPT=%r; using size-based default",
            override,
        )

    if chunked:
        return medium
    if source_size > _CODEGEN_HUGE_SOURCE_BYTES:
        return none
    return low if source_size > _CODEGEN_BIG_SOURCE_BYTES else high


#: GCC and Clang compile the generated C without floating-point contraction
#: (issue #963), as bngsim compiles ExprTk (``BNGSIM_EXPRTK_COMPILE_OPTIONS`` in
#: CMakeLists.txt). A rate law's condition evaluated here and its state switch's
#: residual evaluated by ExprTk then round alike, on every platform: fused on
#: arm64, ``A*k + c > thr`` here and ``((A*k)+c)-(thr)`` there need not agree on
#: which side of the surface A is. Editing this module moves the cache key, so
#: no fused library is reused.
_FP_CONTRACT_OFF = "-ffp-contract=off"

#: Warnings every GCC/Clang compile of generated C turns off (issue #2191).
#: Nothing reads a warning from generated code, and these cost compile time
#: without ever firing on it. GCC 12 and later run an "access analysis" pass for
#: ``-Wfree-nonheap-object``, which is on by default, and on a large flat function
#: it took most of the compile: GCC 15.3 spent 33 of 42 s on BIOMD0000000835's
#: 1.3 MB source in it, and minutes on BIOMD0000000457, 505 and 506, which GCC
#: 8.5 and 11 compile in 9 to 26 s. ``-w`` silences the warning but still runs the
#: pass, and the frame report (:func:`_frame_limit_flag`) needs warnings on;
#: turning this one warning off skips it. The generated code frees no memory, so
#: the warning could not fire.
#:
#: The pass also runs for ``-Wmismatched-dealloc`` and ``-Wmismatched-new-delete``,
#: which ``-Wall`` turns on, so a ``CC`` that carries ``-Wall`` brought it back:
#: GCC 15.3 took 7 times as long over BIOMD0000000835's source, and 35 times
#: over BIOMD0000000457's. In C, ``-Wno-mismatched-new-delete`` is refused as a
#: C++ option, so it cannot be turned off on its own; ``-Wno-all``, after the
#: ``CC`` words, turns both off. ``gcc -fdump-passes`` shows the pass
#: (``tree-waccess``) on or off. A ``CC`` that names ``-Wmismatched-dealloc``
#: itself still runs it, since an option given by name outlasts ``-Wno-all``, and
#: Clang does not know ``-Wno-mismatched-dealloc``.
#:
#: ``-Wno-all`` also turns off ``-Wimplicit``, and with it the error GCC 14 and
#: Clang 16 and later give for a call to a function nothing declared: a codegen
#: mistake that wrote one would build, be cached, and fail to load ("undefined
#: symbol") instead of failing the build, which falls back to the interpreter.
#: ``-Werror=implicit`` comes after it, so that every compiler refuses such a
#: source, older ones too. (Clang's error for a bare ``return;`` in a non-void
#: function, in ``-Wreturn-type``, stays off: ``-Werror=return-type`` would also
#: refuse a function that only might fall off its end.)
#:
#: GCC and Clang both know all three options, so every gcc/clang command carries
#: them and the compiler is not asked which it is. For a source that builds
#: with them they change nothing the compiler emits: the library is the same
#: bytes.
_CODEGEN_WARNING_FLAGS: tuple[str, ...] = (
    "-Wno-free-nonheap-object",
    "-Wno-all",
    "-Werror=implicit",
)


def _frame_limit_flag() -> str:
    """The GCC/Clang flag that reports every function whose stack frame is past
    :data:`_CODEGEN_MAX_FRAME_BYTES` (issue #1566).

    A warning, not ``-Werror``: the two compilers spell the error form
    differently (Clang ``-Werror=frame-larger-than``, which GCC rejects; GCC
    ``-Werror=frame-larger-than=N``, which Clang ignores), and the compiler's
    name does not say which one ``cc`` is. :func:`_refuse_oversized_frames`
    reads the report instead."""
    return f"-Wframe-larger-than={_CODEGEN_MAX_FRAME_BYTES}"


#: clang's default ``-fbracket-depth``: it stops at a parenthesis, square bracket
#: or brace nested deeper than this, each kind counted on its own, with "bracket
#: nesting level exceeded maximum of 256". GCC has no such limit.
_CLANG_BRACKET_DEPTH = 256
#: Headroom for the brackets the preprocessor adds to what the source shows:
#: ``NAN`` is ``(__builtin_nanf (""))`` in glibc, and the source's other macros
#: are names and attributes. A source this close to the limit is given the flag,
#: and the flag allows this much past the source's own depth.
_BRACKET_DEPTH_MARGIN = 64
_C_COMMENT_OR_LITERAL_RE = re.compile(
    r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S
)


def _c_bracket_depth(c_source: str) -> int:
    """The deepest that one kind of bracket nests in ``c_source``, outside its
    comments and literals: what clang holds to ``-fbracket-depth``."""
    import numpy as np

    code = np.frombuffer(
        _C_COMMENT_OR_LITERAL_RE.sub(" ", c_source).encode("utf-8"), dtype=np.uint8
    )
    deepest = 0
    for opening, closing in (b"()", b"[]", b"{}"):
        brackets = code[(code == opening) | (code == closing)]
        if brackets.size:
            steps = np.where(brackets == opening, 1, -1)
            deepest = max(deepest, int(np.cumsum(steps).max()))
    return deepest


def _bracket_depth_flags(c_source: str, compiler: list[str]) -> list[str]:
    """``["-fbracket-depth=<N>"]`` where clang is to build a source nested past
    its default limit, and nothing for any other source or compiler (issue
    #1814).

    An ``if()`` chain is written as one ``?:`` chain (``bngsim._expr_c``),
    which keeps the commonest deep nesting shallow, but a model can nest as deep
    any other way: a chain through the true branches, a sum of sums. A plain run
    fell back to the interpreter on such a source, and a forward-sensitivity
    run, which needs the compiled right-hand side, failed.

    The depth is measured before the preprocessor runs, which can add a few
    brackets (``NAN`` at the deepest point adds two), so the flag is given to a
    source within :data:`_BRACKET_DEPTH_MARGIN` of the limit too: 193 deep or
    more, where an ordinary model's source is under 10. GCC rejects the flag, and
    the compiler is not asked what it is about any other source, so every other
    build's command is what it was. The flag changes what clang reads, not what
    it emits, so the cache key does not carry it."""
    if Path(compiler[0]).stem.lower() == "cl":
        return []
    depth = _c_bracket_depth(c_source) + _BRACKET_DEPTH_MARGIN
    if depth <= _CLANG_BRACKET_DEPTH or not _toolchain.is_clang(compiler):
        return []
    return [f"-fbracket-depth={depth}"]


#: The tag both compilers end the report with: Clang ``[-Wframe-larger-than]``,
#: GCC ``[-Wframe-larger-than=]``. Its presence is what refuses a library; the
#: function name and size are read only to say which. The bracket is part of it:
#: a compiler that does not know the option and says so (icc's ``ignoring
#: unknown option '-Wframe-larger-than=...'``) names the option bare, and that
#: is not a report.
_FRAME_REPORT_TAG = "[-Wframe-larger-than"
_FRAME_SIZE = re.compile(r"frame size (?:of |\()(\d+)")
#: A terminal colour code. GCC colours its diagnostics when a wrapper passes
#: ``-fdiagnostics-color=always``, and the codes split the tag (``[`` ESC ``[01;35m``
#: ESC ``[K-Wframe-larger-than=``); they are dropped before anything is read.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FRAME_FUNCTION = re.compile(r"\bin (?:function )?['‘`]([^'’`]+)['’`]")
_GCC_FUNCTION_CONTEXT = re.compile(r"In function ['‘`]([^'’`]+)['’`]")


class _FrameTooLarge(RuntimeError):
    """A library the compiler built with a function whose stack frame is past
    :data:`_CODEGEN_MAX_FRAME_BYTES` (issue #1566). :func:`compile_rhs` installs
    no such library, and raises this on as a :class:`CodegenBuildError`."""


def _oversized_frames(stderr: str) -> list[tuple[str, int | None]]:
    """``(function, frame bytes)`` for every function the compiler reported past
    the frame limit: Clang names it on the report's own line (``stack frame size
    (N) exceeds limit (M) in 'f'``; before Clang 13 ``stack frame size of N bytes
    in function 'f'``), GCC on an ``In function 'f':`` line above it (``the frame
    size of N bytes is larger than M bytes``). A report whose wording neither
    pattern matches still counts, with what could not be read left as ``"?"`` /
    ``None``. Colour codes are dropped first."""
    found: list[tuple[str, int | None]] = []
    context = "?"
    for line in _ANSI_ESCAPE.sub("", stderr).splitlines():
        gcc_context = _GCC_FUNCTION_CONTEXT.search(line)
        if gcc_context is not None:
            context = gcc_context.group(1)
            continue
        if _FRAME_REPORT_TAG not in line:
            continue
        size = _FRAME_SIZE.search(line)
        name = _FRAME_FUNCTION.search(line)
        found.append((name.group(1) if name else context, int(size.group(1)) if size else None))
    return found


def _refuse_oversized_frames(stderr: str, opt_flag: str, what: str) -> None:
    """Raise :class:`_FrameTooLarge` when a compile that succeeded reported a
    function whose stack frame is past :data:`_CODEGEN_MAX_FRAME_BYTES`.

    ``what`` names the build in the message (the source's size, or a shard)."""
    frames = _oversized_frames(stderr or "")
    if not frames:
        return
    shown = ", ".join(
        f"{fn} ({'?' if size is None else f'{size:,}'} bytes)" for fn, size in frames[:3]
    )
    if len(frames) > 3:
        shown += f" and {len(frames) - 3} more"
    why = (
        " At -O0 the compiler gives every temporary in a function its own stack "
        "slot, so the frame grows with the function. BNGSIM_CODEGEN_OPT=1 compiles "
        "at -O1, which reuses them, but a function this large can take many times "
        "longer to compile at -O1; BNGSIM_CODEGEN_TIMEOUT sets the budget."
        if opt_flag == "-O0"
        else ""
    )
    raise _FrameTooLarge(
        f"Codegen refused the library it built from {what} at {opt_flag}: the stack "
        f"frame of {shown} is larger than {_CODEGEN_MAX_FRAME_BYTES:,} bytes, and a "
        "call to it can overflow the stack of the thread that runs the model and "
        f"crash the process.{why} A run that does not need codegen "
        "can skip it with codegen=False."
    )


#: The machines Apple's compilers take as an ``-arch`` value, by the name
#: ``platform.machine()`` gives each on macOS.
_DARWIN_ARCH_NAMES = frozenset({"arm64", "x86_64"})


def _arch_flags() -> list[str]:
    """``["-arch", <this process's machine>]`` for a GCC/Clang compile or link on
    macOS; nothing elsewhere, or for a machine Apple's compilers have no name for
    (issue #1759).

    Apple's ``cc`` is one binary for both architectures, and it builds for the
    hardware it runs on, not for the process that starts it. Under Rosetta 2 an
    x86_64 Python's compile built arm64, a library that process cannot load. A
    library is only of use to the process that builds it (its cache name says so,
    :data:`_CODEGEN_ARCH`), so every compile and link names that process's
    machine. On a native build the flag names what the compiler builds anyway,
    and the library is byte for byte the one it built without it. CPython passes
    the same flag when it builds an extension on macOS.

    A ``CC`` that names another ``-arch`` gets both, in one universal library;
    one that names a ``-target`` gets this one, which clang takes over it.
    A compiler that builds for another machine all the same (GCC warns and
    ignores an ``-arch`` it cannot build) is caught before its library is
    installed (:func:`bngsim._codegen_toolchain.foreign_library`). Linux and
    Windows compilers build for their own architecture, and take no such flag.
    """
    if platform.system() != "Darwin" or _CODEGEN_MACHINE not in _DARWIN_ARCH_NAMES:
        return []
    return ["-arch", _CODEGEN_MACHINE]


def _build_compile_cmd(
    c_path: Path,
    so_path: Path,
    opt_flag: str,
    compiler: list[str] | None = None,
    extra_flags: tuple[str, ...] | list[str] = (),
) -> list[str]:
    """Build the platform-specific compile command.

    Parameters
    ----------
    c_path : Path
        Path to the C source file.
    so_path : Path
        Path to the output shared library.
    opt_flag : str
        Optimization flag for the detected compiler (e.g. "-O3" / "/O2").
    compiler : list[str], optional
        The compiler's base command; :func:`_find_c_compiler` when not given.
    extra_flags : sequence of str, optional
        Flags this source needs of a GCC/Clang compile
        (:func:`_bracket_depth_flags`).

    Returns
    -------
    list[str]
        Command-line tokens for subprocess.run().
    """
    if compiler is None:
        compiler = _find_c_compiler()
    compiler_name = Path(compiler[0]).stem.lower()

    if compiler_name == "cl":
        # MSVC: cl <opt> /LD /Fe:<output> <input> /link /DLL
        return compiler + [
            opt_flag,
            "/LD",
            f"/Fe:{so_path}",
            str(c_path),
            "/link",
            "/DLL",
        ]
    else:
        # GCC / Clang (Unix): cc [-arch <machine>] <opt> -shared -fPIC -o <output> <input> -lm
        return [
            *compiler,
            *_arch_flags(),
            opt_flag,
            _FP_CONTRACT_OFF,
            _frame_limit_flag(),
            *_CODEGEN_WARNING_FLAGS,
            *extra_flags,
            "-shared",
            "-fPIC",
            "-o",
            str(so_path),
            str(c_path),
            "-lm",
        ]


def get_cached_so(model_hash: str) -> Path | None:
    """Return path to cached shared library if it exists.

    The name carries this install's codegen key (see :func:`_artifact_stem`), so an
    artifact built under a different key is not merely a hash miss — it is a
    different filename, which is what lets ``bngsim-cache`` count it as orphaned.
    """
    suffix = _shared_lib_suffix()
    so_path = CACHE_DIR / f"{_artifact_stem(model_hash)}{suffix}"
    if so_path.exists():
        return so_path
    return None


def _allocation_cpu_count() -> int:
    """CPUs this process may actually run on — the Slurm/cgroup allocation, not
    the machine's core count (GH #160).

    ``os.cpu_count()`` reports every core on the node; on a shared HPC node that
    would spawn ~Nnode compilers inside a small cgroup → throttled and antisocial.
    The affinity mask (Linux ``sched_getaffinity``) reflects the cpuset/cgroup the
    kernel actually enforces; ``SLURM_CPUS_PER_TASK`` is honored as an additional
    cap. Falls back to ``os.cpu_count()`` only where neither is available
    (e.g. macOS has no ``sched_getaffinity`` — fine, that is the laptop case).
    """
    n: int | None = None
    getaff = getattr(os, "sched_getaffinity", None)
    if getaff is not None:
        try:
            n = len(getaff(0))
        except OSError:
            n = None
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        try:
            s = int(slurm)
        except ValueError:
            s = 0
        if s > 0:
            n = s if n is None else min(n, s)
    if n is None or n < 1:
        n = os.cpu_count() or 1
    return n


def _read_int_file(path: str) -> int | None:
    """Read a single integer from ``path``; None if missing/unparsable. cgroup
    memory files use the literal ``max`` for "no limit" — treated as None."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read().strip()
    except OSError:
        return None
    if raw == "max":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _available_memory_bytes() -> int | None:
    """Best-effort available RAM for this allocation, or None if undeterminable.

    Honors cgroup limits (the HPC case) so the memory cap reflects the job's real
    budget, not the node's total RAM, and folds in ``/proc/meminfo`` MemAvailable
    (actual free). On macOS, where neither exists, falls back to ``vm_stat`` so
    the parallel-compile memory cap applies on a laptop too (GH #168 follow-up:
    an unbounded cold codegen under memory pressure could otherwise overcommit
    and get jetsam-killed). Returns the minimum of whatever is readable, or None
    if nothing is — in which case the caller uses the CPU cap alone.
    """
    candidates: list[int] = []
    for path in (
        "/sys/fs/cgroup/memory.max",  # cgroup v2
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",  # cgroup v1
    ):
        v = _read_int_file(path)
        # cgroup v1 encodes "unlimited" as a huge sentinel (~PAGE_COUNTER_MAX),
        # not "max" — ignore implausibly large values.
        if v is not None and 0 < v < (1 << 62):
            candidates.append(v)
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except (OSError, ValueError, IndexError):
        pass
    # macOS has no /proc or cgroup; derive available RAM from vm_stat instead.
    if not candidates and platform.system() == "Darwin":
        mac = _macos_available_memory_bytes()
        if mac is not None and mac > 0:
            candidates.append(mac)
    return min(candidates) if candidates else None


def _macos_available_memory_bytes() -> int | None:
    """Available RAM on macOS, parsed from ``vm_stat`` as the page-count sum of
    free + inactive + speculative + purgeable (its MemAvailable analogue).

    Deliberately conservative — it omits the compressor's reclaimable pages — so
    it under-counts rather than over-counts available memory, which is the safe
    direction for a parallel-compile job cap (under-subscribe RAM, never OOM).
    Returns None if ``vm_stat`` is missing or unparseable, so the caller falls
    back to the CPU cap alone.
    """
    try:
        out = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"page size of (\d+) bytes", out)
    page = int(m.group(1)) if m else 4096
    pages = 0
    matched = False
    for key in ("free", "inactive", "speculative", "purgeable"):
        mm = re.search(rf"Pages {key}:\s+(\d+)\.", out)
        if mm:
            pages += int(mm.group(1))
            matched = True
    return pages * page if matched else None


def _per_job_memory_bytes() -> int:
    """Estimated peak RSS of one shard compile, honoring BNGSIM_CODEGEN_MEM_PER_JOB
    (megabytes)."""
    raw = os.environ.get("BNGSIM_CODEGEN_MEM_PER_JOB", "").strip()
    if raw:
        try:
            mb = float(raw)
        except ValueError:
            mb = 0.0
        if mb > 0:
            return int(mb * 1024 * 1024)
        _notices.log(
            logger,
            "config.ignored_setting",
            "Ignoring invalid BNGSIM_CODEGEN_MEM_PER_JOB=%r; using %d MB",
            raw,
            _DEFAULT_SHARD_MEM_MB,
        )
    return _DEFAULT_SHARD_MEM_MB * 1024 * 1024


def _resolve_codegen_jobs(n_units: int) -> int:
    """How many compilers to run in parallel for a sharded build (GH #160).

    Allocation-aware (never ``os.cpu_count()``) and memory-bounded, capped at the
    unit count. ``BNGSIM_CODEGEN_JOBS`` overrides: a positive integer is a hard
    core cap (``1`` ⇒ serial, no parallelism); ``auto``/``0``/empty selects the
    allocation-aware default. The memory cap always applies (raise
    ``BNGSIM_CODEGEN_MEM_PER_JOB`` to loosen it) so an over-large override cannot
    OOM a node.
    """
    if n_units <= 1:
        return 1

    raw = os.environ.get("BNGSIM_CODEGEN_JOBS", "").strip().lower()
    explicit: int | None = None
    if raw and raw not in ("auto", "0"):
        try:
            explicit = int(raw)
        except ValueError:
            _notices.log(
                logger,
                "config.ignored_setting",
                "Ignoring invalid BNGSIM_CODEGEN_JOBS=%r; using allocation-aware auto",
                raw,
            )
        else:
            if explicit < 1:
                explicit = None

    cpu = explicit if explicit is not None else _allocation_cpu_count()
    jobs = max(1, min(cpu, n_units))

    avail = _available_memory_bytes()
    if avail is not None:
        per_job = _per_job_memory_bytes()
        mem_jobs = max(1, int(avail // per_job))
        if mem_jobs < jobs:
            logger.info(
                "Codegen: capping parallel compile to %d job(s) by memory "
                "(%.1f GB available / %d MB per job; %d core(s) allowed)",
                mem_jobs,
                avail / 1e9,
                per_job // (1024 * 1024),
                cpu,
            )
            jobs = mem_jobs
    return jobs


def _split_sharded_source(c_source: str) -> tuple[str, list[str]] | None:
    """Split a chunked codegen source into ``(driver_src, [unit_src, ...])`` for
    parallel compilation, or None if it carries no shard blocks.

    The driver holds everything except the NOINLINE block bodies (headers,
    prototypes, dispatchers); each unit holds a fixed group of blocks prefixed
    with the source's own header (everything before the first block), so the unit
    sees every macro/typedef/file-scope table the blocks reference (e.g. the
    model-based ``inv_vf``) and compiles standalone. The blocks have external
    linkage and the driver carries their prototypes, so the units' ``.o`` files
    resolve the driver's calls at link time.

    The partition is a pure function of the source — independent of the job count
    — so the linked ``.so`` is identical no matter how many compilers run (the
    GH #160 determinism constraint). The job count only sets concurrency.
    """
    lines = c_source.split("\n")
    try:
        first = lines.index(_SHARD_BLOCK_OPEN)
    except ValueError:
        return None

    # Source prefix (declarations, macros, file-scope tables) — prepended to
    # every unit and retained by the driver. Self-adjusting: whatever the
    # generator emits before the blocks is exactly what the blocks may reference.
    preamble = "\n".join(lines[:first])

    driver_lines: list[str] = list(lines[:first])
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for ln in lines[first:]:
        if ln == _SHARD_BLOCK_OPEN:
            current = []
            continue
        if ln == _SHARD_BLOCK_CLOSE:
            if current is not None:
                blocks.append(current)
                current = None
            continue
        if current is not None:
            current.append(ln)
        else:
            driver_lines.append(ln)

    if not blocks:
        return None

    driver_src = "\n".join(driver_lines)
    units: list[str] = []
    for start in range(0, len(blocks), _SHARD_UNIT_BLOCKS):
        group = blocks[start : start + _SHARD_UNIT_BLOCKS]
        body = "\n".join("\n".join(blk) for blk in group)
        units.append(f"{preamble}\n\n{body}\n")
    return driver_src, units


# Fixed timestamp stamped onto shard objects before linking so the linker embeds
# no per-build mtime (macOS records input mtimes in the debug map) — part of
# making the .so byte-identical across builds and job counts (GH #160). 1980-01-01;
# some tools reject a zero epoch.
_SHARD_REPRO_EPOCH = 315532800

#: What a sharded compile's scratch directory is named. ``bngsim.cache`` matches
#: this to classify one (``KIND_SHARD``), so it is that module's shape contract
#: and is read from here rather than spelled there.
_SHARD_DIR_PREFIX = "bngsim_shard_"


def _shard_dir_prefix(pid: int | None = None) -> str:
    """The scratch-dir prefix for a process: ``bngsim_shard_p<pid>_``.

    The PID is in the name for the same reason ``compile_rhs`` puts it in a
    partial's ``.<pid>_<n>`` token: it is how ``bngsim.cache`` tells a live
    compile's scratch from the debris of a dead one, and a scratch directory
    without it was deleted out from under a running ``cc -c`` pool by
    ``clear_codegen_cache`` (issue #557). Read at call time, not at import: a
    forked child must write its own PID, not its parent's.

    The ``p`` marks the field. ``mkdtemp`` draws its own suffix from
    ``[a-z0-9_]``, so a directory left behind by a bngsim that predates this
    could otherwise begin with digits and read as a PID that some unrelated
    live process now owns — a stale directory ``clean``/``clear`` could then
    never reclaim.
    """
    return f"{_SHARD_DIR_PREFIX}p{os.getpid() if pid is None else pid}_"


def _repro_link_flags() -> list[str]:
    """Linker flags that drop per-build non-determinism so the sharded .so is
    byte-identical regardless of job count (GH #160).

    Linux: ``--build-id=none`` — guards against toolchains that stamp a *random*
    build id (the GNU ld default is a content hash, already deterministic, but
    some setups use a UUID). Safe because Linux ``dlopen`` does not require it.

    macOS: nothing. ld64's ``LC_UUID`` is a content hash, so it is already
    deterministic once the inputs are (relative names + normalized mtimes, below)
    — and it must be kept, because macOS ``dlopen`` *rejects* a dylib that is
    missing ``LC_UUID``.

    Sharding is gated to gcc/clang on these two platforms, so no other linker
    sees these flags.
    """
    if platform.system() == "Linux":
        return ["-Wl,--build-id=none"]
    return []


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill ``proc`` and every process it spawned (GH #166).

    A compiler driver (``cc``/``clang``/``cl``) execs a backend — ``clang -cc1``
    on POSIX, ``c1``/``c2`` under MSVC — as a separate process. ``subprocess``'s
    own timeout/kill only signals the immediate driver, so the backend is
    reparented to PID 1 and keeps compiling, pegging a core for tens of minutes
    on a genome-scale source. We launch each compile in its own session /
    process group (see ``_run_compile``) so the whole tree can be torn down."""
    from bngsim._phases import kill_group

    kill_group(proc)


# The process each POSIX compile runs under (issue #1552), started as
# ``python -I -S -c _COMPILE_SUPERVISOR <fd> <n> <path>... <cmd>...``.
#
# The compiler runs in its own session so a timeout can kill its whole process
# group (GH #166), and only Python did that killing. A caller killed by a signal
# (a harness's SIGTERM at its wall cap, a SIGKILL, an OOM kill) ran none of it,
# and its session kept the compiler out of reach of the caller's own group: the
# compile ran on for its full 13-22 minutes beside whatever ran next, wrote a
# ``<stem>.<pid>_<n>`` library nobody installed, and left its ``.c`` behind.
# 206 such libraries and 243 such sources held 12.8 GB of one 13 GB cache.
#
# The supervisor holds the read end of a pipe whose only write end the caller
# keeps. When the caller goes, however it goes, the kernel closes that end, and
# the supervisor kills the compiler's process group (the compiler leads a group
# of its own, so its backends go with it), removes the paths it was given, and
# exits. A compile that finishes is passed through as it was: the compiler
# writes to the caller's pipes directly, and its exit status, or the signal that
# ended it, is the supervisor's. A compiler that cannot be started is reported
# by MARKER and errno, and the caller raises the OSError a Popen would have.
#
# -I -S: no site, no user site, no PYTHON* variables, no current directory on
# the path. It needs nothing but the interpreter's own modules, and it starts
# in about 20 ms.
_SUPERVISOR_SPAWN_FAILED = "bngsim-compile-supervisor: spawn failed: errno "
_COMPILE_SUPERVISOR = f"""\
import os, select, signal, sys

# The caller's descriptor number can be past select()'s FD_SETSIZE; a copy
# here takes the lowest free one, and is not inherited by the compiler.
watch = os.dup(int(sys.argv[1]))
os.close(int(sys.argv[1]))
n = int(sys.argv[2])
abandon = sys.argv[3 : 3 + n]
cmd = sys.argv[3 + n :]
stop = []
for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(s, lambda signum, frame: stop.append(signum))
signal.signal(signal.SIGCHLD, lambda signum, frame: None)
wake_r, wake_w = os.pipe()
os.set_blocking(wake_r, False)
os.set_blocking(wake_w, False)
signal.set_wakeup_fd(wake_w)
try:
    pid = os.posix_spawnp(
        cmd[0],
        cmd,
        os.environ,
        file_actions=[(os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0)],
        setpgroup=0,
        setsigdef=(signal.SIGPIPE, signal.SIGXFSZ),
    )
except OSError as err:
    sys.stderr.write("{_SUPERVISOR_SPAWN_FAILED}" + str(err.errno) + "\\n")
    sys.exit(127)
status = None
while not stop:
    done, st = os.waitpid(pid, os.WNOHANG)
    if done:
        status = st
        break
    ready = select.select([watch, wake_r], [], [])[0]
    if wake_r in ready:
        try:
            os.read(wake_r, 64)
        except BlockingIOError:
            pass
    if watch in ready and not os.read(watch, 1):
        stop.append(0)
sig = 0
if status is None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    os.waitpid(pid, 0)
    for path in abandon:
        try:
            os.unlink(path)
        except OSError:
            pass
    sig = stop[0]
elif os.WIFSIGNALED(status):
    sig = os.WTERMSIG(status)
if sig:
    try:
        signal.signal(sig, signal.SIG_DFL)
    except (OSError, ValueError):
        pass
    os.kill(os.getpid(), sig)
os._exit(1 if status is None else os.waitstatus_to_exitcode(status))
"""

#: Seconds the caller waits for a supervisor it has let go of to exit, before
#: killing it outright. It kills its compiler at once, so this is only a bound.
_SUPERVISOR_GRACE_S = 10.0

#: The same wait when a command's --deadline ends it (issue #2016), which is
#: kept short: the command reports and exits once its children are gone.
_DEADLINE_GRACE_S = 2.0


def _compile_supervisor_python() -> str | None:
    """The interpreter to run :data:`_COMPILE_SUPERVISOR` with, or ``None`` to run
    the compiler directly (Windows, or a frozen or embedded Python whose
    ``sys.executable`` is not an interpreter)."""
    exe = sys.executable
    if os.name != "posix" or not exe or getattr(sys, "frozen", False):
        return None
    return exe if os.access(exe, os.X_OK) else None


def _run_compile(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    abandon: tuple[Path, ...] = (),
) -> subprocess.CompletedProcess:
    """Run a compile/link command so a timeout *or* an abort kills the whole
    process group, not just the immediate compiler driver (GH #166), and so does
    the death of this process (issue #1552).

    Drop-in for ``subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
    timeout=timeout)``: same ``CompletedProcess`` result, and ``TimeoutExpired``
    is still raised on timeout — but only after the backend grandchildren
    (``clang -cc1`` &c.) have been reaped, so nothing survives the call. Any
    abort mid-compile (KeyboardInterrupt, a SIGTERM handler) tears the group
    down too, since ``start_new_session`` detaches the children from the
    terminal's foreground group and our explicit kill is then the only reaper.

    On POSIX the command runs under :data:`_COMPILE_SUPERVISOR`, which also
    kills it when this process dies without running any of that, and then
    removes the paths in ``abandon`` (the compile's own source and output, which
    nobody else would). Letting go of it here, on a timeout or an abort, is the
    same signal to it.
    """
    import shutil
    import tempfile

    from bngsim import _phases

    if _phases.counting():
        # Under a command's --deadline, the compiler's own temporary files go
        # to a folder the deadline removes: killed, it cannot (issue #2016).
        with _phases.made(lambda: tempfile.mkdtemp(prefix="bngsim-cc-tmp-")) as tmp:
            try:
                # TMPDIR for cc and clang, TMP and TEMP for MSVC's cl.
                scratch_env = {"TMPDIR": tmp, "TMP": tmp, "TEMP": tmp}
                return _run_compile_in(
                    cmd, cwd=cwd, timeout=timeout, env={**(env or os.environ), **scratch_env},
                    abandon=abandon,
                )  # fmt: skip
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    return _run_compile_in(cmd, cwd=cwd, timeout=timeout, env=env, abandon=abandon)


def _run_compile_in(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    abandon: tuple[Path, ...] = (),
) -> subprocess.CompletedProcess:
    """:func:`_run_compile` with its environment settled."""
    supervisor = _compile_supervisor_python()
    if supervisor is None:
        return _run_compile_unsupervised(cmd, cwd=cwd, timeout=timeout, env=env)

    from bngsim import _phases

    watch_r, watch_w = os.pipe()
    held = threading.Lock()
    watch = [watch_w]

    def let_go(proc: subprocess.Popen, grace: float) -> None:
        # Letting go of the pipe is what tells the supervisor to kill the
        # compile and remove its files. Once only: a command's deadline
        # (issue #2016) calls this from another thread.
        with held:
            if watch[0] < 0:
                return
            os.close(watch[0])
            watch[0] = -1
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)

    def start() -> subprocess.Popen:
        return subprocess.Popen(
            [
                supervisor,
                "-I",
                "-S",
                "-c",
                _COMPILE_SUPERVISOR,
                str(watch_r),
                str(len(abandon)),
                *(str(p) for p in abandon),
                *cmd,
            ],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            pass_fds=(watch_r,),
            encoding=_toolchain.TOOL_OUTPUT_ENCODING,
            errors="replace",
        )

    running = contextlib.ExitStack()
    try:
        proc = running.enter_context(
            _phases.started(start, lambda p: let_go(p, _DEADLINE_GRACE_S))
        )
    except BaseException:
        os.close(watch_w)
        raise
    finally:
        os.close(watch_r)
    with running:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            let_go(proc, _SUPERVISOR_GRACE_S)
            proc.communicate()
            raise
        finally:
            with held:
                if watch[0] >= 0:
                    os.close(watch[0])
                    watch[0] = -1
    if proc.returncode == 127 and stderr.startswith(_SUPERVISOR_SPAWN_FAILED):
        code = int(stderr[len(_SUPERVISOR_SPAWN_FAILED) :].split()[0])
        raise OSError(code, os.strerror(code), cmd[0])
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _run_compile_unsupervised(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """:func:`_run_compile` without the supervisor: the compiler is this
    process's own child, in a session (POSIX) or process group (Windows) of its
    own, and is killed from here on a timeout or an abort."""
    popen_kwargs: dict = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:
        # CREATE_NEW_PROCESS_GROUP is Windows-only; this branch only runs there.
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

    from bngsim import _phases

    def start() -> subprocess.Popen:
        return subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **popen_kwargs,
            encoding=_toolchain.TOOL_OUTPUT_ENCODING,
            errors="replace",
        )

    with _phases.started(start, _kill_process_group) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:  # a timeout or an abort: reap the killed group first
            _kill_process_group(proc)
            proc.communicate()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


class _CompileFailed(RuntimeError):
    """A codegen compile or link that the compiler refused (a non-zero exit), as
    against one that timed out or never ran. Only this kind is put to the
    toolchain probe (issue #1544). It does not leave :func:`compile_rhs`, which
    raises it on as a :class:`CodegenBuildError`, still a ``RuntimeError``."""


def _refuse_foreign_library(tmp_so_path: Path, stderr: str | None) -> None:
    """Raise :class:`_CompileFailed` when the library just built holds no code for
    the machine this process runs as (issue #1759), so it is not installed under
    that machine's name, where every later run would load it and fail. The
    toolchain probe then says whose failure it is: a probe library built for the
    other machine too makes it the toolchain's, and the verdict names the cause.
    ``stderr`` is what the compiler printed, quoted when the probe disagrees."""
    held = _toolchain.foreign_library(tmp_so_path)
    if held is None:
        return
    printed = f"\n{stderr}" if stderr and stderr.strip() else ""
    raise _CompileFailed(
        "Codegen built a library this Python cannot load, and did not install it. "
        f"{_toolchain.foreign_library_reason(held)}{printed}"
    )


def _compile_one_object(
    compiler: list[str],
    opt_flag: str,
    work: Path,
    c_name: str,
    o_name: str,
    timeout: float | None,
    extra_flags: tuple[str, ...] | list[str] = (),
) -> None:
    """Compile one ``.c`` to ``.o`` (``cc [-arch <machine>] <opt> -fPIC -c``) from
    within ``work`` using relative names, then normalize the object's mtime.
    Relative names + fixed mtimes keep the linked .so reproducible (the linker
    would otherwise embed absolute input paths and per-build timestamps). Raises
    on failure, and on a function whose stack frame is past the limit (issue
    #1566)."""
    cmd = [
        *compiler,
        *_arch_flags(),
        opt_flag,
        _FP_CONTRACT_OFF,
        _frame_limit_flag(),
        *_CODEGEN_WARNING_FLAGS,
        *extra_flags,
        "-fPIC",
        "-c",
        "-o",
        o_name,
        c_name,
    ]
    result = _run_compile(cmd, cwd=work, timeout=timeout)
    if result.returncode != 0:
        raise _CompileFailed(f"Codegen shard compilation failed ({c_name}):\n{result.stderr}")
    _refuse_oversized_frames(result.stderr, opt_flag, f"shard {c_name}")
    os.utime(work / o_name, (_SHARD_REPRO_EPOCH, _SHARD_REPRO_EPOCH))


def _compile_sharded(
    driver_src: str,
    units: list[str],
    tmp_so_path: Path,
    opt_flag: str,
    jobs: int,
    timeout: float | None,
    compiler: list[str],
    extra_flags: tuple[str, ...] | list[str] = (),
) -> None:
    """Compile the driver + shard units to ``.o`` with up to ``jobs`` concurrent
    ``cc -c`` processes, then link them into ``tmp_so_path``.

    Object compiles run in a thread pool — each thread blocks in ``subprocess``,
    which releases the GIL, so ``jobs`` compilers run genuinely in parallel.

    The result is byte-identical regardless of job count (the GH #160 determinism
    constraint): the source partition is job-count-independent, the link order is
    fixed (driver first, then units in index order), and the build is made
    reproducible — compiles run from the scratch dir with relative names, object
    mtimes are normalized, and a reproducibility linker flag drops the content
    UUID / build id and the linked library's name is relative. The scratch
    directory is removed on the way out.
    """
    import tempfile

    from bngsim import _phases

    # Made and registered as one step, so a command's --deadline, which runs no
    # finally, removes it too, and none is made once it has fired (#2016).
    with _phases.made(lambda: tempfile.mkdtemp(prefix=_shard_dir_prefix(), dir=CACHE_DIR)) as made:
        work = Path(made)
        _compile_shards(
            driver_src, units, work, tmp_so_path, opt_flag, jobs, timeout, compiler, extra_flags
        )


def _compile_shards(
    driver_src: str,
    units: list[str],
    work: Path,
    tmp_so_path: Path,
    opt_flag: str,
    jobs: int,
    timeout: float | None,
    compiler: list[str],
    extra_flags: tuple[str, ...] | list[str],
) -> None:
    """:func:`_compile_sharded` in its work directory, which it removes."""
    import concurrent.futures
    import shutil

    try:
        names: list[tuple[str, str]] = []  # (c_name, o_name), link order
        # Always UTF-8: the generated source carries non-ASCII comment glyphs
        # (→, −, ·). Path.write_text defaults to the locale encoding, which is
        # cp1252 on Windows and raises UnicodeEncodeError on those bytes.
        (work / "driver.c").write_text(driver_src, encoding="utf-8")
        names.append(("driver.c", "driver.o"))
        for i, unit_src in enumerate(units):
            (work / f"unit_{i:04d}.c").write_text(unit_src, encoding="utf-8")
            names.append((f"unit_{i:04d}.c", f"unit_{i:04d}.o"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            futures = [
                ex.submit(
                    _compile_one_object, compiler, opt_flag, work, cn, on, timeout, extra_flags
                )
                for cn, on in names
            ]
            # Surface the first failure, and start no compile after it.
            try:
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
            except BaseException:
                ex.shutdown(wait=True, cancel_futures=True)
                raise

        linked = f"linked{tmp_so_path.suffix}"
        link_cmd = (
            compiler
            + _arch_flags()
            + ["-shared", "-fPIC"]
            + _repro_link_flags()
            + ["-o", linked]
            + [on for _, on in names]
            + ["-lm"]
        )
        result = _run_compile(link_cmd, cwd=work, timeout=timeout)
        if result.returncode != 0:
            raise _CompileFailed(f"Codegen shard link failed:\n{result.stderr}")
        os.replace(work / linked, tmp_so_path)
    finally:
        shutil.rmtree(work, ignore_errors=True)


#: What ``cl /LD /Fe:<out>`` writes *beside* its DLL — an import library and an
#: export file, named from the ``/Fe:`` base and landing in the cache directory.
_MSVC_SIDECARS = (".lib", ".exp")


def _unlink_msvc_sidecars(tmp_so_path: Path) -> None:
    """Remove the import library and export file MSVC leaves beside a temp DLL
    (lanl/bngsim#362).

    Unlike the shard directories and stray ``.c`` of issue #205, this leak does not
    need an interrupted compile: on the success path the DLL has already been
    ``os.replace``d into its cache name, so the ``tmp_so_path.unlink`` beside this
    call is a no-op and the pair stays — one per *successful* Windows compile,
    forever, under a process-unique name nothing will ever look at again.

    A no-op everywhere else: the names are only ever created by the MSVC branch of
    :func:`_build_compile_cmd`, and ``missing_ok`` covers every other platform and
    the sharded path, which links through its own scratch directory.
    """
    for suffix in _MSVC_SIDECARS:
        with contextlib.suppress(OSError):
            tmp_so_path.with_suffix(suffix).unlink(missing_ok=True)


def compile_rhs(c_source: str, model_hash: str) -> Path:
    """Compile C source to shared library, cached by model hash.

    Uses platform-aware compiler detection and shared library naming.
    NO -ffast-math for strict IEEE 754 compliance.

    Large chunked sources are compiled in parallel: the NOINLINE blocks are split
    into independent translation units, compiled with an allocation-aware,
    memory-bounded pool of ``cc -c``, and linked into the ``.so`` (GH #160). A
    1-core allocation (or ``BNGSIM_CODEGEN_JOBS=1``) takes the unchanged serial
    path; MSVC always does.

    A GCC/Clang library with a function whose stack frame is past
    :data:`_CODEGEN_MAX_FRAME_BYTES` is not installed: a call to it could overflow
    the calling thread's stack (issue #1566). That raises a ``RuntimeError``, as
    a failed or timed-out compile does.

    Parameters
    ----------
    c_source : str
        Complete C source code (``generate_combined_from_model``).
    model_hash : str
        The artifact key (``compute_model_codegen_hash``).

    Returns
    -------
    Path
        Path to the compiled shared library.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    suffix = _shared_lib_suffix()
    stem = _artifact_stem(model_hash)
    so_path = CACHE_DIR / f"{stem}{suffix}"

    # Check cache
    if so_path.exists():
        logger.debug("Using cached codegen lib: %s", so_path)
        return so_path

    from bngsim import _phases

    # Compile to process-unique temp paths, then os.replace() into the cached
    # name. Concurrent Dask workers race to build the same model_hash; writing
    # to shared paths risks a compiler reading a half-written .c or a caller
    # loading a partially-linked .so. os.replace() is atomic on POSIX/Windows.
    token = f"{os.getpid()}_{next(_compile_counter)}"
    tmp_so_path = CACHE_DIR / f"{stem}.{token}{suffix}"
    # A command's --deadline names the compile as where its time went, and
    # removes the temp paths, as the finally clauses below otherwise do (#2016).
    with (
        _phases.phase("compile"),
        _phases.scratch(tmp_so_path),
        _phases.scratch(CACHE_DIR / f"{stem}.{token}.c"),
    ):
        return _compile_rhs_uncached(c_source, stem, so_path, token, tmp_so_path)


def _compile_rhs_uncached(
    c_source: str, stem: str, so_path: Path, token: str, tmp_so_path: Path
) -> Path:
    """:func:`compile_rhs` past its cache: build the library at ``tmp_so_path``
    and install it at ``so_path``."""

    # Issue #1544: a toolchain already found unable to build anything (or not
    # there at all) is not asked again.
    compiler, broken = _toolchain.check()
    if broken is not None or compiler is None:
        raise CodegenToolchainError(broken or _toolchain.no_compiler("No C compiler found."))
    compiler_name = Path(compiler[0]).stem.lower()
    # A chunked source (Tier-1 NOINLINE blocks) compiles at -O2 at any size; the
    # marker is on the first lines of the combined source (RHS is always first).
    chunked = _CHUNK_MARKER in c_source[:512]
    opt_flag = _resolve_opt_flag(compiler_name, len(c_source), chunked=chunked)
    extra_flags = _bracket_depth_flags(c_source, compiler)
    timeout = _resolve_codegen_timeout()

    # Decide serial vs. sharded parallel compile. MSVC keeps the single-shot
    # serial path (the HPC parallel case targets gcc/clang); a chunked source with
    # ≥2 units and a multi-core allocation shards.
    sharded = _split_sharded_source(c_source) if (chunked and compiler_name != "cl") else None
    jobs = _resolve_codegen_jobs(len(sharded[1])) if sharded is not None else 1

    try:
        if sharded is not None and jobs > 1:
            driver_src, units = sharded
            logger.info(
                "Compiling codegen RHS (%s): sharded — %d unit(s), %d parallel job(s)",
                opt_flag,
                len(units),
                jobs,
            )
            _compile_sharded(
                driver_src, units, tmp_so_path, opt_flag, jobs, timeout, compiler, extra_flags
            )
            _refuse_foreign_library(tmp_so_path, "")
            os.replace(tmp_so_path, so_path)
            _compile_installs.last = str(so_path)
        else:
            c_path = CACHE_DIR / f"{stem}.{token}.c"
            # Not once a command's --deadline is stopping: its stop removed the
            # registered path, and writing it now would leave the source in
            # the cache (issue #2016 review).
            _phases.refuse_if_stopping()
            # UTF-8: generated source has non-ASCII comment glyphs; the locale
            # default (cp1252 on Windows) would raise UnicodeEncodeError.
            c_path.write_text(c_source, encoding="utf-8")
            try:
                cmd = _build_compile_cmd(c_path, tmp_so_path, opt_flag, compiler, extra_flags)
                logger.info("Compiling codegen RHS (%s): %s", opt_flag, " ".join(cmd))
                # Removed by the supervisor if this process dies mid-compile, as
                # the finally clauses here remove them otherwise (issue #1552).
                result = _run_compile(cmd, timeout=timeout, abandon=(c_path, tmp_so_path))
                if result.returncode != 0:
                    raise _CompileFailed(f"Codegen compilation failed:\n{result.stderr}")
                # Issue #1566: built, but not installed if a call could overflow
                # the stack; the finally below removes it.
                _refuse_oversized_frames(
                    result.stderr, opt_flag, f"a {len(c_source):,}-byte C source"
                )
                _refuse_foreign_library(tmp_so_path, result.stderr)
                os.replace(tmp_so_path, so_path)
                _compile_installs.last = str(so_path)
            finally:
                c_path.unlink(missing_ok=True)
    except _CompileFailed as err:
        if _phases.stopping():
            # Killed by the command's --deadline, not refused by the compiler:
            # no probe of the toolchain, and no verdict on it (issue #2016).
            raise _phases.Stopping("the command is ending at its --deadline") from err
        # Issue #1544: the model's failure, or the toolchain's? A trivial source
        # built the same way says; a toolchain that fails it too is kept as the
        # verdict, so the next build fails at once.
        verdict = _toolchain.classify_failure(compiler)
        if verdict is not None:
            raise CodegenToolchainError(verdict) from RuntimeError(str(err))
        # The model's own failure, reported as it always was.
        raise CodegenBuildError(str(err)) from None
    except _FrameTooLarge as err:
        # Issue #1566: the model's own failure too, and not the toolchain's: the
        # compiler built it. Reported as a CodegenBuildError (still a
        # RuntimeError), as a timeout is.
        raise CodegenBuildError(str(err)) from None
    except subprocess.TimeoutExpired as err:
        if sharded is not None:
            why = (
                "The RHS, the "
                "analytical Jacobian, and the output evaluator (including their "
                "observable/function computation) are all sharded into parallel "
                "translation units, so the wall is roughly the slowest "
                "unit plus the link — a timeout at this size usually means too few "
                "compile jobs (a low core count or a small allocation), not a single "
                "serial bottleneck. Give it more cores or raise BNGSIM_CODEGEN_JOBS, "
                "raise"
            )
        else:
            # Issue #2552: one file, which no number of jobs makes faster.
            why = "It was compiled as one file, which more cores do not speed up. Raise"
        raise CodegenBuildError(
            f"Codegen compilation timed out after {timeout:g} s "
            f"({len(c_source) / 1e6:.1f} MB C source at {opt_flag}). {why} "
            "the budget with BNGSIM_CODEGEN_TIMEOUT (seconds; 0 disables the "
            "limit), or skip codegen for this run with Simulator(..., codegen=False) "
            "(integrates on the interpreted RHS, no compile step)."
        ) from err
    except FileNotFoundError as err:
        missing = _toolchain.record_missing(compiler)
        if missing is not None:
            raise CodegenToolchainError(missing) from err
        if err.filename in (None, compiler[0]) and _toolchain.found_from_anywhere(compiler):
            # There, but the system cannot start it. A verdict, kept and logged
            # once as a missing compiler's is: the fallbacks that catch this
            # error log only at DEBUG, taking it as said.
            raise CodegenToolchainError(_toolchain.record_unstartable(compiler, err)) from err
        # A file of this build's own went missing (the cache directory removed
        # under it), or a relative CC was not found from a sharded build's
        # scratch directory: this build's failure, not the toolchain's.
        raise CodegenBuildError(f"Codegen compilation failed: {err}") from err
    finally:
        tmp_so_path.unlink(missing_ok=True)
        _unlink_msvc_sidecars(tmp_so_path)

    logger.info("Compiled codegen lib: %s", so_path)
    return so_path


# ─── Model-based codegen for SBML/Antimony ──────────────────────────────


def _expr_to_c(
    expr: str,
    param_names: list[str],
    species_names: list[str],
    obs_names: list[str],
    func_names: list[str],
) -> str:
    """The C for the ExprTk text ``expr`` over a model's names, each read by its
    index: parameter ``p[i]``, species ``y[i]``, observable ``obs[i]``,
    function ``func[i]``. The text is read into the expression tree and printed
    as C (:func:`_rate_law_c`), as the emitters print every function body; this
    builds the names from lists, for a caller that has no model."""
    names = _c_names(
        {name: f"p[{i}]" for i, name in enumerate(param_names)},
        {name: f"y[{i}]" for i, name in enumerate(species_names)},
        {name: f"obs[{i}]" for i, name in enumerate(obs_names)},
        {name: f"func[{i}]" for i, name in enumerate(func_names)},
    )
    return _rate_law_c(expr, names)


# An ExprTk name, which may hold a dot between two word characters (`k.f` is one
# name to its lexer, scan_symbol in exprtk.hpp).
_NAME = r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_0-9]+)*"
_NAME_RE = re.compile(_NAME)

# ExprTk's reserved words: never one side of an implicit product (its
# commutative_inserter ignores them; `reserved_words` in exprtk.hpp). As
# written: the engine builds ExprTk with exprtk_disable_caseinsensitivity, so
# `In`, `Or` and `IF` are names, and `2In` is twice the parameter `In`.
_EXPRTK_RESERVED_WORDS = frozenset(
    {
        "assert", "break", "case", "continue", "const", "default", "false", "for",
        "if", "else", "ilike", "in", "like", "and", "nand", "nor", "not", "null",
        "or", "repeat", "return", "shl", "shr", "swap", "switch", "true", "until",
        "var", "while", "xnor", "xor",
    }
)  # fmt: skip

_EXPRTK_TOKEN_RE = re.compile(
    rf"(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<sym>{_NAME})|(?P<ws>\s+)|(?P<other>.)",
    re.S,
)

# The reserved words that join two operands. A bracket after any other one
# (`if(`, `not(`) opens its call.
_EXPRTK_OPERATOR_WORDS = frozenset(
    {"and", "or", "nand", "nor", "xor", "xnor", "in", "like", "ilike", "shl", "shr"}
)

# The token pairs ExprTk's lexer multiplies (commutative_inserter in exprtk.hpp):
# a number against a name or an opening bracket, a name against a number, a
# closing bracket against a number or a name, and two names. Its parser
# multiplies two more, which depend on what the name or the bracket is
# (post_variable_process and post_bracket_process): a variable, and a bracketed
# group, against the opening bracket after it. _insert_implicit_products writes
# those from the model's names.
_IMPLICIT_PRODUCT_PAIRS = frozenset(
    {("num", "sym"), ("sym", "num"), ("sym", "sym")}
    | {("num", b) for b in "([{"}
    | {(b, "num") for b in ")]}"}
    | {(b, "sym") for b in ")]}"}
)

# Any text that might hold one of those pairs, a bracket after a bracket, or a
# square or curly bracket (a number may end in its dot: `2.A`); most rate laws
# hold none, and skip the tokenizer.
_IMPLICIT_PRODUCT_HINT = re.compile(
    r"\d\.?\s*[A-Za-z_(\[{]|[)\]}]\s*[\w.(\[{]|[\w.]\s+[\w.]|[\[{]"
)
# A name before an opening bracket: a product when the name is a variable.
_NAME_BEFORE_BRACKET_RE = re.compile("(" + _NAME + r")\s*[(\[{]")


def _insert_implicit_products(expr: str, lookup: _ScalarNames | None = None) -> str:
    """Write out the ``*`` ExprTk reads between two operands written side by side.

    ExprTk's lexer multiplies ``2x``, ``2(x + 1)``, ``(a)b`` and ``x y``, so
    ``2tfun_kf()/2`` is twice the table. Its parser multiplies a variable, and a
    bracketed group, against the bracket after it: ``k(x + 1)``, ``g()(x)`` and
    ``(a)(b)``. Its reserved words (``and``, ``or``, ``if``...) are not operands
    and are never multiplied. A variable is a scalar of the model or a constant,
    as *lookup* holds them; ``time`` is a call. With no lookup, no name is a
    variable.

    For the readers that hand a text to sympy or scan it for names
    (:func:`_products_written_out`), until they read the expression tree, which
    has the products already (#2047); the generated C reads the tree
    (:func:`_rate_law_c`).

    ExprTk groups with square and curly brackets as with round ones, and they
    are written as round ones. After a call, a bracket opens a second statement,
    whose value the engine gives for the whole expression (``k*exp(-x)(y)`` is
    ``y``), and this declines it.
    """

    def variable(name: str) -> bool:
        return lookup is not None and lookup.get(name) is not None and name != "time"

    if not _IMPLICIT_PRODUCT_HINT.search(expr) and not any(
        variable(m.group(1)) for m in _NAME_BEFORE_BRACKET_RE.finditer(expr)
    ):
        return expr
    tokens = [(m.lastgroup, m.group()) for m in _EXPRTK_TOKEN_RE.finditer(expr)]
    out: list[str] = []
    prev: str | None = None
    prev_text = ""
    # Whether the previous token is a variable, or the bracket that closed a
    # group, which the parser multiplies against an opening bracket.
    prev_operand = False
    # The call the previous token closed the bracket of.
    prev_call: str | None = None
    # For each bracket still open, the call it opened, or None.
    opened: list[str | None] = []
    for i, (kind, text) in enumerate(tokens):
        if kind == "ws":
            out.append(text)
            continue
        if kind == "other":
            kind = text
        elif kind == "sym" and text in _EXPRTK_RESERVED_WORDS:
            kind = "word"
        if kind in _BRACKET_CLOSES:
            if prev_call is not None:
                shown = expr if len(expr) <= 200 else expr[:200] + "..."
                raise CodegenDeclined(
                    f"codegen has no C for the bracket after the call to {prev_call!r} in the "
                    f"expression {shown!r}: the engine reads it as a second statement and gives "
                    "that statement's value for the whole expression, so the interpreted engine "
                    "runs this model instead"
                )
            j = i + 1
            while j < len(tokens) and tokens[j][0] == "ws":
                j += 1
            if (
                prev == "sym"
                and prev_operand
                and kind == "("
                and tokens[j : j + 1] == [("other", ")")]
            ):
                opened.append(None)  # `g()`: the variable, whose `()` the engine drops
            elif prev_operand or (prev, kind) in _IMPLICIT_PRODUCT_PAIRS:
                out.append("*")
                opened.append(None)
            elif prev == "sym" or (prev == "word" and prev_text not in _EXPRTK_OPERATOR_WORDS):
                opened.append(prev_text)
            else:
                opened.append(None)
            out.append("(")
            prev, prev_text, prev_operand, prev_call = kind, text, False, None
            continue
        if kind in _CLOSING_BRACKETS:
            call = opened.pop() if opened else None
            out.append(")")
            prev, prev_text, prev_operand, prev_call = kind, text, call is None, call
            continue
        if (prev, kind) in _IMPLICIT_PRODUCT_PAIRS:
            out.append("*")
        out.append(text)
        prev, prev_text, prev_call = kind, text, None
        prev_operand = kind == "sym" and variable(text)
    return "".join(out)


# The seven physical constants the ExprTk evaluator binds on every expression
# (``add_remapped_constant`` in src/expression.cpp). A model cannot define a
# parameter with one of these names, so a rate law or a threshold that spells one
# means the constant and nothing else.
#
# The VALUES here have to equal the C++ ones bit for bit, and the NAMES have to be
# exactly ``reserved_names()["constants"]``. Neither is checked at import, because
# the compiled core may be absent while this module is only being read; both are
# checked by test_builtin_constants.py, which is what stops this copy drifting
# from the engine's.
_BUILTIN_CONSTANT_VALUES: dict[str, float] = {
    "_pi": 3.14159265358979323846,
    "_e": 2.71828182845904523536,
    "_NA": 6.02214076e23,
    "_kB": 1.380649e-23,
    "_R": 8.314462618153241,
    "_h": 6.62607015e-34,
    "_F": 96485.33212331002,
}


def builtin_constant_bindings(sp) -> dict:
    """``{name: sympy object}`` for the built-in constants, for a ``parse_expr``
    ``local_dict``.

    Binding them as *values* rather than leaving them as free symbols is the
    whole fix: every differentiation site downstream then sees a number, so
    ``d/dA (A*_pi)`` is a constant instead of an unrecognized symbol, and no
    emitter needs its own entry for them.

    ``_pi`` and ``_e`` bind to sympy's own exact constants rather than to floats,
    so a rate law that already round-tripped through ``_print_Pi`` or printed as
    ``M_PI`` keeps printing that way. The other five have no sympy counterpart
    and bind to exact floats.
    """
    out: dict = {"_pi": sp.pi, "_e": sp.E}
    for name, value in _BUILTIN_CONSTANT_VALUES.items():
        if name not in out:
            out[name] = sp.Float(value)
    return out


class _CNames(NamedTuple):
    """The names the generated C reads, for :func:`_rate_law_c`: ``refs`` maps
    each to its C reference, and ``scalars`` holds those the engine reads as a
    scalar of the model, which :func:`bngsim._expr_tree.parse` reads a text by
    (``k(3)`` is ``k*3`` and ``k()`` is ``k``). Built once per emitter and
    shared by every function body (GH #161)."""

    refs: dict[str, str]
    scalars: frozenset[str]


def _c_names(
    param_map: dict[str, str],
    species_map: dict[str, str],
    obs_map: dict[str, str],
    func_map: dict[str, str],
    rateof_map: dict[str, str] | None = None,
) -> _CNames:
    """The names the generated C reads, from the emitter's maps of name to C
    reference.

    Built ONCE per emitter (``_emit_function_lines``) and reused for every body:
    built per body it was quadratic on a genome-scale model, ~245k names (species
    included) for each of ~18k function bodies (GH #161, issue #25).

    Where a name is in more than one map, the later one wins: parameter <
    species < observable < function, then the rateOf accessors (GH #106),
    ``rate_of__<species>`` read as ``current_derivs[idx]``. Every one is a scalar.
    A table's ``tfun_<name>`` is added by the emitter, and is a call, not a
    scalar.
    """
    refs: dict[str, str] = {}
    for m in (param_map, species_map, obs_map, func_map, rateof_map or {}):
        refs.update(m)
    return _CNames(refs, frozenset(refs))


def _rate_law_c(expr: str, names: _CNames) -> str:
    """The C for the ExprTk text ``expr``: the text read into the expression
    tree with the model's scalars (:func:`bngsim._expr_tree.parse`) and the tree
    printed as C (:func:`bngsim._expr_c.to_c`), which says what the C computes
    and why it is what ExprTk computes.

    Raises :class:`CodegenDeclined` for a text the tree refuses (the engine
    refuses most of them too, and reads the rest in a way no other reader
    shares: ``x()k`` as the name ``xk``, ``a true`` as its second statement) and
    for one the printer has no C for (a name it does not hold, a call with
    arguments to a function of the model's, a delay), so the interpreted engine
    runs the model instead.
    """
    try:
        return to_c(parse(expr, symbols=names.scalars), names.refs)
    except ExpressionSyntaxError as e:
        shown = expr if len(expr) <= 200 else expr[:200] + "..."
        raise CodegenDeclined(
            f"codegen cannot read the expression {shown!r}: {e.reason} at offset "
            f"{e.position}, so the interpreted engine runs this model instead"
        ) from None
    except NoCForm as e:
        shown = expr if len(expr) <= 200 else expr[:200] + "..."
        raise CodegenDeclined(
            f"codegen has no C for {e.what} in the expression {shown!r}: {e.why}, so the "
            "interpreted engine runs this model instead"
        ) from None


_IF_HEAD_RE = re.compile(r"if\s*\(")


def _if_call_args(expr: str) -> list[str] | None:
    """``[cond, t, f]`` where ``expr`` is one ``if(cond, t, f)`` call and nothing
    else, else ``None``.

    A table of values over time is a chain of such calls, each the false branch
    of the one before, one link a day; the Mallela 2024 ``phoenix`` model's
    ``v_rate()`` has 340 (issue #1814). The C printer (``bngsim._expr_c``)
    writes such a false branch as the next link of one C ``?:`` chain. Nested,
    each link cost two levels of brackets, and the C passed clang's limit of 256
    at 128 links.

    :func:`_translate_bngl_if_to_piecewise` follows the chain too, to need no
    Python frame per link, but writes the nested ``Piecewise`` it always has.
    One flat ``Piecewise`` is not the same thing to sympy: it merges
    neighbouring links of one value into an ``Or`` in normal form, which grows
    exponentially over window conditions, and it drops a link whose condition
    the ones before it leave nothing for, by reasoning that holds only for
    numbers: ``if(x<1, a, if(x>=1, b, c))`` loses ``c``, which the C takes where
    ``x`` is NaN. So the parse text still nests two parentheses a link, and a
    chain of 99 or more still passes Python's limit of 200 and is not
    differentiated.
    """
    m = _IF_HEAD_RE.match(expr)
    if m is None:
        return None
    close = _find_close_paren_strict(expr, m.end() - 1)
    if close != len(expr) - 1:
        return None
    args = _split_top_level_commas(expr[m.end() : close])
    return args if len(args) == 3 else None


def _bracketed_if_call(expr: str) -> tuple[str, list[str], str] | None:
    """``(before, [cond, t, f], after)`` where ``expr`` is one ``if(cond, t, f)``
    call in brackets that hold nothing else, ``((if(c, t, f)))``, or in none;
    ``before`` and ``after`` are those brackets and the blanks beside them.
    Else ``None``.

    The false branch of a chain may be written in brackets of its own,
    ``if(c1, t1, (if(c2, t2, f)))``, and is the next link all the same
    (:func:`_if_call_args`).
    """
    start, end = 0, len(expr)
    while True:
        while start < end and expr[start].isspace():
            start += 1
        while end > start and expr[end - 1].isspace():
            end -= 1
        if start < end and expr[start] == "(" and _find_close_paren_strict(expr, start) == end - 1:
            start, end = start + 1, end - 1
            continue
        break
    args = _if_call_args(expr[start:end])
    if args is None:
        return None
    return expr[:start], args, expr[end:]


def _amount_volume_factors(species: list[dict]) -> tuple[dict[int, float], dict[int, int]]:
    """The GH #75 per-species amount factor, as ``(av_factor, av_param)``.

    An ``amount_valued`` (SBML ``hasOnlySubstanceUnits``) species participates by
    its *amount* (stored × V_c), so every emitter scales it by its compartment
    volume: the Elementary rate's ``∏ V_c^mult`` amount factor, each observable
    weight, and the ``∂/∂x`` chain factor. ``av_factor[i]`` is that V_c.

    ``av_param[i]`` (issue #170 stage 2) is the 0-based index of the
    compartment-size *parameter* V_c IS, when the loader bound one. The emitters
    read ``p[k]`` there instead of baking the load-time number, which is what lets
    a ``set_param`` on the volume reach an already-generated source — otherwise the
    write is honoured by the interpreted engine (which re-derives
    ``Species::volume_factor``) and dropped by the compiled one, the invisible
    path-dependence #164 refused over. A species with no live parameter (``.net``,
    a promoted or assignment-rule compartment) is absent here and keeps the literal.

    A species is listed at all only when it carries a factor that can matter:
    ``V_c != 1`` — the literal case, exactly the pre-#170 membership rule, so a
    model with no live volume emits byte-identical text — *or* a live parameter,
    where a V_c of 1.0 must still be emitted as ``p[k]`` because the write that
    moves it off 1.0 comes later. ``× p[k]`` at the load-time value *is* ``× V_c``,
    so the arithmetic at the nominal point is unchanged either way.

    One builder for all seven emitters (the RHS, the two Jacobian paths, the
    sensitivity RHS and its value lines, the output evaluator and the output
    sensitivities) — the same reason :func:`_psvs_row_divisor` is one lookup.
    """
    av_factor: dict[int, float] = {}
    av_param: dict[int, int] = {}
    for i, s in enumerate(species):
        if not s.get("amount_valued", False):
            continue
        vf = float(s.get("volume_factor", 1.0))
        k = int(s.get("volume_param_idx0", -1))
        if vf == 1.0 and k < 0:
            continue
        av_factor[i] = vf
        if k >= 0:
            av_param[i] = k
    return av_factor, av_param


def _av_c(i: int, av_factor: dict, av_param: dict, fmt=repr) -> str:
    """Species ``i``'s amount factor as C — the live ``p[k]`` (issue #170 stage 2)
    or the load-time literal, formatted by ``fmt`` to match its call site's style."""
    k = av_param.get(i, -1)
    return f"p[{k}]" if k >= 0 else fmt(av_factor[i])


def _amount_factor_c(terms: list[tuple[int, float]], fmt=repr) -> str | None:
    """A reaction's ``∏ V_c^mult`` over its amount-valued reactants, as one C
    factor — or ``None`` when there is nothing to emit.

    ``terms`` is ordered, one entry per amount-valued reactant *occurrence*
    (multiplicity included), as ``(volume_param_idx0, volume_factor)``; a negative
    index means the load-time literal.

    The pre-#170 emission folded the whole product in Python and emitted the single
    resulting literal. A live compartment size cannot be folded, so the factors go
    out as **one parenthesised product in the same order** — C's left-associative
    ``*`` then evaluates exactly the sequence the Python fold did, which is what
    keeps the rate bit-identical at the load-time volume. (Emitting them as loose
    factors of the surrounding rate product would re-associate the multiply and
    move the last digit.) With no live factor the folded literal is emitted, so
    every model without a writable compartment size keeps its text.
    """
    if any(k >= 0 for k, _v in terms):
        parts = [f"p[{k}]" if k >= 0 else fmt(v) for k, v in terms]
        return parts[0] if len(parts) == 1 else "(" + " * ".join(parts) + ")"
    fold = 1.0
    for _k, v in terms:
        fold *= v
    return fmt(fold) if fold != 1.0 else None


def _multiplicity(indices) -> list[tuple[int, int]]:
    """A reactant or product index list, one entry per unit of stoichiometry, as
    ``(species, multiplicity)`` in order of first appearance, negatives dropped.

    Issue #801: an SBML coefficient of 1e6 arrives as a million entries, and one
    ``ydot`` update per entry made 66.7 MB of C for BIOMD0000000608. The C++
    right-hand side folds the same way (``fold_multiplicity``).
    """
    counts: dict[int, int] = {}
    for i in indices:
        if i >= 0:
            counts[i] = counts.get(i, 0) + 1
    return list(counts.items())


def _net_multiplicity(reactants, products) -> list[tuple[int, int]]:
    """A reaction's two index lists as its net change of each species:
    ``(species, products less reactants)``, as the C++ right-hand side folds
    them (``Reaction::net_loss`` and then ``net_gain``): the reactants' species
    a firing takes more of than it gives back, or as many (a net of zero), and
    then the products' species it gives more of than it took.

    One ``ydot`` update per species from this takes ``0.0 * (rate)`` off a
    catalyst's derivative. One per side wrote ``ydot[e] -= rate; ydot[e] +=
    rate;`` for ``E + S -> E + P``, which leaves the rounding of the rate in
    dE/dt: 0 for a synthesis of 0.01 beside a rate of 1e15. Zero times a rate
    is nothing where the rate is finite and NaN where it is not, so a rate law
    outside its domain still fails the run.
    """
    taken = dict(_multiplicity(reactants))
    given = dict(_multiplicity(products))
    loss = [(i, given.get(i, 0) - m) for i, m in taken.items() if m >= given.get(i, 0)]
    gain = [(i, m - taken.get(i, 0)) for i, m in given.items() if m > taken.get(i, 0)]
    return loss + gain


def _times_multiplicity(m: int, term: str) -> str:
    """``term`` scaled by a multiplicity, as the C++ right-hand side scales it:
    unchanged at 1, so every unit-stoichiometry reaction emits what it did before
    issue #801, else ``m * (term)``."""
    return term if m == 1 else f"{m}.0 * ({term})"


def _psvs_row_divisor(species: list[dict], si: int) -> tuple[int, float, int]:
    """The compartment-volume divisor of one cross-compartment accumulation row,
    as ``(live_volume_idx0, static_divisor, static_divisor_param_idx0)``.

    A ``per_species_volume_scaling`` reaction's kinetic law evaluates to
    amount/time while every species it touches stores amount/V_c with a V_c of
    its own, so each accumulation row divides by *that* species's compartment
    volume. ``live_volume_idx0 >= 0`` means the compartment was promoted to an
    ODE state (a variable volume, GH #171): the divisor is the live ``y[live]``,
    falling back to the static value when it is not positive. Otherwise the
    divisor is the static ``volume_factor`` — read from ``p[static_divisor_param_idx0]``
    when the loader bound the compartment size to a writable parameter (issue #170
    stage 2), else the load-time literal. The two are mutually exclusive: a
    promoted compartment is integrator state, not a parameter. A row divides by
    1.0 — an ordinary same-volume row — when it has neither and ``volume_factor``
    is 1.0.

    One lookup for every emitter that scatters such a row: the RHS
    (:func:`generate_rhs_from_model`, which *defines* the divide), the Jacobian /
    ``J·v`` reconstruction (:func:`_functional_jacobian_groups`), the
    sensitivity ``∂f/∂p`` (:func:`generate_sens_from_model`), and the dX/dt that
    :func:`bngsim._jacobian.rateof_rate_laws` writes out for a ``rateOf`` to be
    differentiated through (issue #1266). Deriving it twice is
    how a row the RHS divides ends up with a derivative that does not — the defect
    family GH #119 is about, one scale factor wide and invisible at V = 1. Mirrors
    ``compute_derivs_core``'s ``species_divisor`` and
    ``AffectedRow::static_divisor_param_idx0`` in ``src/model.cpp``.
    """
    sp = species[si]
    return (
        int(sp.get("ode_live_volume_idx0", -1)),
        float(sp.get("volume_factor", 1.0) or 1.0),
        int(sp.get("volume_param_idx0", -1)),
    )


def generate_rhs_from_model(model) -> str:
    """Generate a C source file implementing the CVODE RHS from a built model.

    Works with ANY model (SBML, Antimony, .net) by extracting data from
    the already-built C++ NetworkModel via the codegen_data() binding.
    All reaction types are supported: Elementary, Functional, MichaelisMenten.

    Parameters
    ----------
    model : Model or NetworkModel
        A built BNGsim model (from any input format).

    Returns
    -------
    str
        Complete C source code for the CVODE RHS callback.
    """
    # Get the core C++ model
    core = model._core if hasattr(model, "_core") else model
    data = core.codegen_data()
    # A ring of rates written in terms of each other has no right-hand side to
    # emit (lanl/bngsim#991). The simulator refuses the model by the same text.
    if data.get("rateof_ring_refusal"):
        raise CodegenDeclined(data["rateof_ring_refusal"])

    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    reactions = data["reactions"]

    n_sp = len(species)
    n_params = len(params)

    # GH #75: per-species amount factor (volume_factor for amount_valued
    # species, else 1.0). An amount_valued species participates by its amount
    # (stored × V_c): observables read it as an amount (mirrors
    # NetworkModel::update_observables) and an Elementary rate carries the
    # constant ∏_{amount_valued reactants} V_c^mult (mirrors
    # compute_species_factor / AnalyticalJacobianData::amount_factor). Empty for
    # .net / V=1 / hOSU=false ⇒ byte-identical codegen output. ``av_param`` (issue
    # #170 stage 2) names the compartment-size parameter each factor IS, so the
    # emitted C reads it live instead of baking this load's volume.
    av_factor, av_param = _amount_volume_factors(species)
    n_obs = len(observables)
    n_func = len(functions)

    # Build name→index maps
    param_names = [p["name"] for p in params]
    species_names = [s["name"] for s in species]
    obs_names = [o["name"] for o in observables]
    func_names = [f["name"] for f in functions]
    # Reused per-name → C-reference dicts, hoisted out of every _expr_to_c
    # call to avoid rebuilding the same maps thousands of times on large
    # SBML models. Issue #25.
    _param_map = {name: f"p[{i}]" for i, name in enumerate(param_names)}
    _species_map = {name: f"y[{i}]" for i, name in enumerate(species_names)}
    _obs_map = {name: f"obs[{i}]" for i, name in enumerate(obs_names)}
    _func_map = {name: f"func[{i}]" for i, name in enumerate(func_names)}
    # Name → reaction-rate function index (used per reaction loop below).
    _func_idx_by_name: dict[str, int] = {name: i for i, name in enumerate(func_names)}

    # GH #106: rateOf support. A function body that references a
    # rate_of__<species> token needs the live dx/dt — emit the probe passes
    # and a current_derivs[] buffer, and resolve each token to current_derivs[i].
    # rateOf reaches the RHS only via functions (rate-rule / assignment-rule
    # bodies); event triggers are not in the codegen RHS. Empty map ⇒ byte-
    # identical to pre-#106 for every non-rateOf model.
    # GH #231 (sub-cluster 3): a hasOnlySubstanceUnits=true species in a
    # constant-volume compartment reports rateOf as the amount-rate
    # volume_factor·d(conc)/dt (current_derivs holds d(conc)/dt) — mirror the
    # engine's refresh_rateof_derivs scaling so codegen and interpreted agree.
    # Flagged set is empty for .net / V=1 / hOSU=false ⇒ byte-identical.
    uses_rateof = any(_RATEOF_PREFIX in f["expression"] for f in functions)

    def _unchanged(net: int) -> str:
        # A species its reaction does not change takes zero times the rate,
        # which is nothing unless the rate is not finite. In a model that reads
        # rateOf the right-hand side is made in passes, and on every pass but
        # the last a rate law reads rateOfs that are not filled yet: `1/rateOf(A)`
        # is infinite on the first with nothing wrong with the model. Only the
        # last pass tells such a species of a rate that is not finite (as
        # NetworkModel::compute_derivs_core does on a probe).
        return "if (_rateof_last) " if uses_rateof and net == 0 else ""

    _rateof_map = None
    if uses_rateof:
        _rateof_map = {}
        for i, name in enumerate(species_names):
            ref = f"current_derivs[{i}]"
            if species[i].get("report_rateof_amount", False):
                # (#170 stage 2) …read from p[k] when the compartment size is a
                # writable parameter, so a volume write moves the reported
                # amount-rate on the compiled path too.
                _kvol = int(species[i].get("volume_param_idx0", -1))
                _vscale = (
                    f"p[{_kvol}]"
                    if _kvol >= 0
                    else _jac_c_float(species[i].get("volume_factor", 1.0))
                )
                ref = f"({_vscale} * {ref})"
            _rateof_map[f"{_RATEOF_PREFIX}{name}"] = ref

    # Fixed species (0-based)
    fixed_sp = {i for i, s in enumerate(species) if s["fixed"]}

    # Map each tfun-backed BNGL function name to its (tf_id, C index expr):
    # bare ``t``, ``p[idx]``, ``obs[idx]``, or ``func[k]`` for a function index
    # (issue #965). See ``_tfun_call_map``.
    tfun_call_by_name = _tfun_call_map(data)

    # ── Build per-reaction rate + scatter lines (one group per reaction) ────
    # Done before emission so the Tier-1 chunking decision can place the
    # NOINLINE block definitions at file scope, ahead of bngsim_codegen_rhs.
    # Below the threshold the groups are spliced inline → byte-identical to the
    # pre-chunking output. The reaction-rate / stoichiometry logic is unchanged;
    # only its destination (a group list vs. lines) differs.
    chunk = _should_chunk(len(reactions))
    block_size = _chunk_block_size()

    # Per-species 1.0/volume_factor table for cross-compartment unified emission
    # (per_species_volume_scaling=true). Built whenever any reaction is varvol so
    # the static-volume rows can reference it; whether the table is actually
    # EMITTED is decided after the reaction loop from real usage (GH #171: an
    # all-live reaction never reads it). Empty for V=1/.net ⇒ byte-identical.
    # The table is built AFTER the reaction loop, from the slots the emitted lines
    # actually read — see below.
    inv_vf_terms: list[str] = []

    rxn_groups: list[list[str]] = []
    for _rxn_i, rxn in enumerate(reactions):
        grp: list[str] = []
        g = grp.append
        rtype = rxn["type"]
        fname = rxn["function_name"]
        sf = rxn["stat_factor"]
        reactants = list(rxn["reactants"])  # 0-based species indices
        products = list(rxn["products"])  # 0-based species indices
        rate_params = list(rxn["rate_param_indices"])  # 0-based param indices
        # apply_species_factor is the BNGL-convention default for .net-loaded
        # reactions; SBML's unified emission marks it false because BNG's
        # writeSBML emits the kinetic-law function with the reactant factor
        # baked in (e.g. ``_rateLaw * S``). Older codegen_data() bindings
        # without the field default to true, preserving .net behavior.
        asf = bool(rxn.get("apply_species_factor", True))
        # per_species_volume_scaling: SBML cross-compartment unified emission.
        # When true, the per-species accumulator divides by each species's
        # volume_factor at ydot accumulation time (the kinetic-law function
        # evaluates to amount/time but storage is amount/V_c, and V_c can
        # differ across involved species). Defaults to false, preserving the
        # .net and uniform-V_s SBML behavior.
        psvs = bool(rxn.get("per_species_volume_scaling", False))

        # GH #75: amount_valued reactants enter the species factor by their
        # amount (stored × V_c), so the rate carries the constant ∏ V_c^mult.
        # Mirrors compute_species_factor_ode. None ⇒ no term emitted
        # (byte-identical for .net / V=1 / hOSU=false). Applies to the
        # species-factor product in both the elementary and the
        # apply_species_factor functional branches below. Issue #170 stage 2: a
        # live compartment size goes out as p[k] instead of folded — see
        # _amount_factor_c for why the product has to be parenthesised.
        amount_factor_c = _amount_factor_c(
            [(av_param.get(ri, -1), av_factor[ri]) for ri in reactants if ri in av_factor]
        )

        if rtype == "functional":
            # Rate = func[func_idx] * stat_factor [* ∏ y[reactants]].
            # Mirrors compute_rxn_rate() in src/model.cpp: the species
            # factor multiplication is gated on apply_species_factor.
            fidx = _func_idx_by_name.get(fname, -1)
            if fidx >= 0:
                parts: list[str] = []
                if sf != 1.0:
                    parts.append(_c_scalar(sf))
                parts.append(f"func[{fidx}]")
                if asf:
                    if amount_factor_c is not None:
                        parts.append(amount_factor_c)
                    for ri in reactants:
                        parts.append(f"y[{ri}]")
                g(f"    rate = {' * '.join(parts)};  /* {fname} */")
            else:
                g(f"    rate = 0.0;  /* UNKNOWN func {fname} */")

        elif rtype == "elementary":
            # Rate = p[k_idx] * stat_factor * ∏ y[ri]
            parts = []
            if rate_params:
                parts.append(f"p[{rate_params[0]}]")
            else:
                parts.append("0.0")
            if sf != 1.0:
                parts.insert(0, _c_scalar(sf))
            if amount_factor_c is not None:
                parts.append(amount_factor_c)
            for ri in reactants:
                parts.append(f"y[{ri}]")
            g(f"    rate = {' * '.join(parts)};")

        elif rtype == "mm":
            # tQSSA Michaelis-Menten — the free substrate through the stable
            # quadratic root (GH #89).
            if len(rate_params) >= 2 and len(reactants) >= 2:
                for ln in _mm_rate_lines(
                    f"p[{rate_params[0]}]",
                    f"p[{rate_params[1]}]",
                    sf,
                    reactants[0],
                    reactants[1],
                ):
                    g(ln)
            else:
                g("    rate = 0.0;  /* malformed MM */")
        else:
            g(f"    rate = 0.0;  /* unknown type: {rtype} */")

        # Accumulate stoichiometry: each species' net change times the rate,
        # one statement per species (a species on one side alone gets the
        # statement it always had; one on both sides in equal numbers, zero
        # times the rate).
        # For SBML Functional, reactants is empty (stoichiometry is encoded as
        # separate per-species reactions with stat_factor = net coefficient) and
        # rate already includes the stat_factor. per_species_volume_scaling=true
        # divides by each affected species's volume_factor (cross-compartment).
        if psvs:
            # GH #171: a live-volume species (ode_live_volume_idx0 >= 0) divides by
            # the LIVE volume conc[L] (falling back to the static volume_factor when
            # conc[L] <= 0), mirroring compute_derivs_core's species_divisor. A
            # static-volume row keeps rate * inv_vf (byte-identical to pre-#171).
            # This is the divide _psvs_row_divisor names for the derivative
            # emitters; the reciprocal-table form here is what defines it.
            #
            # Issue #170 stage 2: when the static volume is a writable parameter the
            # row reads it live — as ``rate * (1.0 / p[k])``, NOT ``rate / p[k]``.
            # The table this replaces holds 1/V_c, so the row was one multiply by a
            # reciprocal; x*(1/V) and x/V differ in the last digit, and only the
            # first reproduces the pre-#170 value at the load-time volume. The
            # reciprocal is recomputed per row rather than hoisted into a mutable
            # table, so the chunked blocks' signatures (which already carry p) and
            # the `static const` table for every non-live row are untouched.
            def _psvs_divide(si: int) -> str:
                L, vf, kvol = _psvs_row_divisor(species, si)
                if L >= 0:
                    return f"rate / (y[{L}] > 0.0 ? y[{L}] : {vf!r})"
                if kvol >= 0:
                    return f"rate * (1.0 / p[{kvol}])"
                return f"rate * inv_vf[{si}]"

            for si, c in _net_multiplicity(reactants, products):
                term = _times_multiplicity(abs(c), _psvs_divide(si))
                g(f"    {_unchanged(c)}ydot[{si}] {'-=' if c <= 0 else '+='} {term};")
        else:
            for si, c in _net_multiplicity(reactants, products):
                term = _times_multiplicity(abs(c), "rate")
                g(f"    {_unchanged(c)}ydot[{si}] {'-=' if c <= 0 else '+='} {term};")
        g("")
        rxn_groups.append(grp)

    # Emit the inv_vf table only if a scatter line actually reads it (GH #171): an
    # all-live cross-compartment reaction (e.g. _C4_BOTH_RR, every affected row in
    # a variable-volume compartment) divides by conc[L] and never touches inv_vf,
    # so an unconditionally-emitted table would be an unused static (a -Werror
    # build failure). Detected from the emitted lines like rxn_needs_func below.
    #
    # The table is N_SPECIES long and indexed by species, so it has a slot for rows
    # that do NOT read it — and those slots are built from the SAME emitted text that
    # decides whether the table exists, rather than from a second rule about which
    # rows are live. That matters for issue #170 stage 2: a row whose compartment size
    # is a writable parameter reads ``1.0 / p[k]``, and leaving its load-time
    # reciprocal in the dead slot left the last volume literal in this source — so a
    # `set_param` on the volume moved the emitted TEXT, changing the `.so` cache key
    # and silently recompiling instead of being honoured by the binary the model was
    # loaded with (5 corpus models). A dead slot is 1.0, which no arithmetic reads;
    # deriving "dead" from the text is what keeps that claim true by construction
    # instead of by a rule two sites have to agree on.
    _inv_vf_read = {
        int(m.group(1))
        for grp in rxn_groups
        for ln in grp
        for m in re.finditer(r"inv_vf\[(\d+)\]", ln)
    }
    needs_inv_vf = bool(_inv_vf_read)
    if needs_inv_vf:
        inv_vf_terms = [
            repr(1.0 / (s.get("volume_factor", 1.0) or 1.0)) if i in _inv_vf_read else "1.0"
            for i, s in enumerate(species)
        ]

    # func[] is needed by a block only if some reaction in it reads func[idx]
    # (a Functional rate). Detected from the emitted lines so the block signature
    # matches exactly what the bodies reference.
    rxn_needs_func = any("func[" in ln for grp in rxn_groups for ln in grp)
    if rxn_needs_func:
        _rxn_sig = "const double* y, const double* p, const double* func, double* ydot"
        _rxn_args = "y, p, func, ydot"
    else:
        _rxn_sig = "const double* y, const double* p, double* ydot"
        _rxn_args = "y, p, ydot"
    # ...and which pass this is, where a block has a statement of the last alone.
    if any("_rateof_last" in ln for grp in rxn_groups for ln in grp):
        _rxn_sig += ", int _rateof_last"
        _rxn_args += ", _rateof_last"
    rxn_block_defs: list[str] = []
    rxn_call_lines: list[str] = []
    rxn_block_protos: list[str] = []
    if chunk:
        rxn_block_defs, rxn_call_lines, rxn_block_protos = _emit_chunked_blocks(
            rxn_groups,
            fn_prefix="rxn_blk",
            signature_params=_rxn_sig,
            call_args=_rxn_args,
            block_size=block_size,
            preamble=("double rate;",),
        )

    # Shard the obs[]/func[] computation off the serial driver too (GH #165) —
    # except for rateOf models, whose func bodies read the function-local
    # current_derivs[] buffer from the probe passes, which a file-scope block
    # cannot see (rateOf models are small, so the flat inline emit is fine).
    chunk_obsfunc = chunk and not uses_rateof
    _rhs_obs_lines = (
        _emit_observable_lines(observables, av_factor, av_param) if observables else []
    )
    _obs_sig, _obs_args = _obs_blk_sig(_rhs_obs_lines)
    rhs_obs_in, rhs_obs_fs = _shard_value_lines(
        _rhs_obs_lines,
        chunk=chunk_obsfunc,
        fn_prefix="rhs_obs_blk",
        signature_params=_obs_sig,
        call_args=_obs_args,
    )
    rhs_func_in, rhs_func_fs = _shard_value_lines(
        _emit_function_lines(
            functions,
            tfun_call_by_name,
            _param_map,
            _species_map,
            _obs_map,
            _func_map,
            _rateof_map,
            with_deferred=False,
        )
        if functions
        else [],
        chunk=chunk_obsfunc,
        fn_prefix="rhs_func_blk",
        signature_params=_FUNC_BLK_SIG,
        call_args=_FUNC_BLK_ARGS,
        preamble=_FUNC_BLK_PREAMBLE,
    )

    lines: list[str] = []
    _emit = lines.append

    # ── Header ────────────────────────────────────────────────────────
    _emit("/* Auto-generated by bngsim._codegen - DO NOT EDIT */")
    if chunk:
        _emit(_CHUNK_MARKER)
    _emit("/* Model-based codegen for SBML/Antimony/any input format */")
    _emit("")
    _emit("#include <math.h>")
    _emit("#include <stdlib.h>")
    _emit("#include <string.h>")
    _emit("")
    for _line in _MATH_CONSTANT_DEFINES:
        _emit(_line)
    _emit("")
    # Layout MUST match CodegenUserDataForSO in cvode_simulator.cpp —
    # tfun_eval is invoked from this RHS for any tfun-backed function.
    _emit("typedef double (*TfunEvalFn)(int tf_id, double x, void* ctx);")
    _emit("typedef struct {")
    _emit("    double* param_values;")
    _emit("    void* tfun_ctx;")
    _emit("    TfunEvalFn tfun_eval;")
    _emit("} CodegenUserData;")
    _emit("")
    _emit(f"#define N_SPECIES {n_sp}")
    _emit(f"#define N_PARAMS  {n_params}")
    _emit(f"#define N_OBS     {n_obs}")
    _emit(f"#define N_FUNC    {n_func}")
    _emit("")

    # ── Tier-1 chunking: NOINLINE reaction blocks at file scope ───────────
    # Prototypes precede the definitions so the driver TU can call the blocks
    # after compile_rhs lifts their bodies into separate units (GH #160). The
    # blocks read inv_vf at file scope (vs. the local static in the flat path),
    # so hoist its table here when needed — it lands in the source prefix the
    # shard splitter prepends to every unit, so each unit still sees it.
    # Emit the prelude unconditionally so BNGSIM_EXPORT is defined for every
    # model (lanl/bngsim #5); BNGSIM_NOINLINE stays used only by chunked blocks.
    for ln in _CODEGEN_PRELUDE_LINES:
        _emit(ln)
    _emit("")
    if chunk:
        if needs_inv_vf:
            _emit("/* 1/volume_factor per species (cross-compartment unified emission) */")
            _emit(f"static const double inv_vf[N_SPECIES] = {{ {', '.join(inv_vf_terms)} }};")
            _emit("")
        for ln in (
            *rxn_block_protos,
            "",
            *rxn_block_defs,
            *rhs_obs_fs,
            *rhs_func_fs,
        ):
            _emit(ln)
        _emit("")

    # ── RHS function ──────────────────────────────────────────────────
    _emit(
        "BNGSIM_EXPORT int bngsim_codegen_rhs(double t, double* y, double* ydot, "
        "void* user_data) {"
    )
    _emit("    CodegenUserData* data = (CodegenUserData*)user_data;")
    _emit("    double* p = data->param_values;")
    _emit("")

    if uses_rateof:
        # GH #106: live instantaneous dx/dt for rate_of__<species> reads. One
        # probe is exact where every rateOf argument is a species whose
        # derivative reads no rateOf, so pass 0 (current_derivs all zero)
        # computes the argument species exactly; we publish
        # ydot→current_derivs and pass 1 recomputes with rateOf live. A
        # derivative that reads the rateOf of a species whose own derivative
        # reads one takes a pass more for each such level: with two passes
        # `T' = k*rateOf(S)`, `S' = rateOf(A)`, read rateOf(S) as pass 0 left
        # it, zero, and T never moved (lanl/bngsim#991).
        # Mirrors NetworkModel::compute_derivs (src/model.cpp).
        passes = 2 + int(data.get("rateof_flow_nesting", 0))
        _emit("    /* rateOf (GH #106): live dx/dt buffer, probed pass by pass */")
        _emit("    double current_derivs[N_SPECIES];")
        _emit("    memset(current_derivs, 0, N_SPECIES * sizeof(double));")
        _emit(f"    for (int _rateof_pass = 0; _rateof_pass < {passes}; ++_rateof_pass) {{")
        _emit(f"    const int _rateof_last = _rateof_pass == {passes - 1};")
        _emit("    (void)_rateof_last;")
        _emit("")

    # Zero derivatives
    _emit("    memset(ydot, 0, N_SPECIES * sizeof(double));")
    _emit("")

    # Compute observables from species. The emission is factored out so the
    # analytical-Jacobian function (generate_jacobian_from_model) recomputes
    # obs[] / func[] with byte-identical semantics — its Functional derivatives
    # reference these same intermediates.
    if observables:
        _emit("    /* Compute observables */")
        for ln in rhs_obs_in:
            _emit(ln)
        _emit("")

    # Evaluate functions (in dependency order — same as model build order).
    # Tfun-backed functions short-circuit through the runtime callback;
    # their ExprTk expression has been rewritten to ``tfun_<name>()`` by
    # ModelBuilder, which would otherwise leak through _expr_to_c as an
    # undeclared C identifier and break the compile. Chunked: filled by the
    # rhs_func_blk_* shard blocks (non-rateOf only — see chunk_obsfunc).
    if functions:
        _emit("    /* Evaluate functions */")
        for ln in rhs_func_in:
            _emit(ln)
        _emit("")

    # Reactions. Chunked: call the file-scope NOINLINE blocks built above.
    # Flat (below threshold): splice the per-reaction groups inline, declaring
    # `double rate;` once and the inv_vf table as a function-local static — this
    # branch is byte-identical to the pre-chunking output.
    _emit("    /* Reactions */")
    if chunk:
        lines.extend(rxn_call_lines)
        _emit("")
    else:
        _emit("    double rate;")
        if needs_inv_vf:
            _emit("    /* 1/volume_factor per species (cross-compartment unified emission) */")
            _emit(f"    static const double inv_vf[N_SPECIES] = {{ {', '.join(inv_vf_terms)} }};")
        _emit("")
        for grp in rxn_groups:
            lines.extend(grp)

    # Zero derivatives for fixed species
    if fixed_sp:
        _emit("    /* Zero fixed species */")
        for si in sorted(fixed_sp):
            _emit(f"    ydot[{si}] = 0.0;")
        _emit("")

    if uses_rateof:
        # Publish this pass's RHS as the live derivative for the next pass; after
        # the last pass, ydot already holds the correct RHS (the copy is harmless).
        _emit("    memcpy(current_derivs, ydot, N_SPECIES * sizeof(double));")
        _emit("    }  /* _rateof_pass */")
        _emit("")

    _emit("    return 0;")
    _emit("}")

    return "\n".join(lines) + "\n"


def _c_scalar(x) -> str:
    """A numeric constant as C: an observable coefficient, or a reaction's
    statistical factor. An integral value goes out without a decimal point, as the
    emitters have always written it; anything else via ``str`` (which round-trips a
    double). Factored out so the folded coefficient, issue #170's ``factor*p[k]``
    form and every rate emitter format a constant identically.

    Only a value below 2**53 goes out as an integer. ``str(int(1e24))`` is a
    25-digit integer literal, and C has no integer type that holds it, so the
    compile fails ("integer literal is too large") -- BNG2.pl folds a cBNGL volume
    conversion into the stat factor, and ``1e+24*k`` is what a 1 fL compartment
    writes (issue #803, ``db_3rd_order_EnergyBNGL_v1``). Every double of 2**53 and
    above is an integer anyway, so the float literal loses nothing, and every
    value below keeps its historical, byte-identical spelling."""
    xf = float(x)
    if xf.is_integer() and abs(xf) < 2**53:
        return str(int(xf))
    return repr(xf)


# Signature of the sharded observable-fill block (GH #165). Issue #170 stage 2: an
# amount-valued species whose compartment size is writable reads p[k] in its
# weight, so the block has to be handed the parameter vector; a model with no such
# species keeps the two-parameter form and its emitted text is unchanged.
_OBS_BLK_SIG_P = "const double* y, const double* p, double* obs"
_OBS_BLK_ARGS_P = "y, p, obs"


def _obs_blk_sig(obs_lines: list[str]) -> tuple[str, str]:
    """``(signature, call_args)`` for :func:`_shard_value_lines` over ``obs_lines``,
    read off the emitted text the way the RHS decides ``rxn_needs_func``."""
    if any("p[" in ln for ln in obs_lines):
        return _OBS_BLK_SIG_P, _OBS_BLK_ARGS_P
    return _OBS_BLK_SIG, _OBS_BLK_ARGS


def _emit_observable_lines(observables: list, av_factor: dict, av_param: dict) -> list[str]:
    """C lines computing ``double obs[N]; obs[i] = …`` from species (0-based).

    Shared by the RHS (``generate_rhs_from_model``) and the analytical-Jacobian
    (``generate_jacobian_from_model``) emitters so both reference identical
    observable intermediates — the Functional derivatives the Jacobian emits are
    written in these ``obs[i]`` symbols. GH #75 amount factor is folded into each
    coefficient (1.0 outside the hOSU-V≠1 set ⇒ byte-identical there).

    Issue #170 stage 2: a species whose compartment size is a writable parameter
    keeps the factor and the volume as separate factors, ``factor*p[k]*y[i]``. C's
    left-associative ``*`` evaluates that as ``(factor*p[k])*y[i]`` — the same two
    operations, in the same order, as the folded ``coef*y[i]`` — so the value is
    unchanged at the load-time volume and follows a later write. A line that reads
    ``p[]`` makes the sharded fill block take the parameter vector (see
    :func:`_obs_blk_sig`).
    """
    lines = [f"    double obs[{len(observables)}];"]
    for i, o in enumerate(observables):
        entries = o["entries"]
        if not entries:
            lines.append(f"    obs[{i}] = 0.0;  /* {o['name']} */")
            continue
        terms = []
        for sp_idx, factor in entries:
            if sp_idx in av_param:
                pref = "" if factor == 1.0 else _c_scalar(factor) + "*"
                terms.append(f"{pref}p[{av_param[sp_idx]}]*y[{sp_idx}]")
                continue
            coef = factor * av_factor.get(sp_idx, 1.0)
            if coef == 1.0:
                terms.append(f"y[{sp_idx}]")
            else:
                terms.append(f"{_c_scalar(coef)}*y[{sp_idx}]")
        lines.append(f"    obs[{i}] = {' + '.join(terms)};  /* {o['name']} */")
    return lines


class CodegenDeclined(RuntimeError):
    """Codegen cannot emit this model, and the caller should fall back.

    Distinct from a codegen *bug*: the prepare_* entry points turn this into a
    ``None`` return (decline), while any other exception stays an error.
    """


def _tfun_call_map(data: dict) -> dict[str, tuple[int, str]]:
    """Each tfun-backed function's ``(tf_id, C index expression)`` for ``data->tfun_eval``.

    The index reads bare ``t`` for time, ``p[idx]`` for a parameter,
    ``obs[idx]`` for an observable, and ``func[k]`` for a function
    (``tfun([...], [...], h)`` with ``h() = 2*Atot``): the function's value this
    call, which ``_topological_function_order`` computes before the table. The
    function's parameter slot is written only by the interpreter's
    ``evaluate_functions``, so read as ``p[idx]`` it held the load-time value and
    the trajectory froze (issue #965). An index kind this does not know is left
    out, so ``_expr_to_c`` surfaces it.
    """
    calls: dict[str, tuple[int, str]] = {}
    for tf_id, spec in enumerate(data.get("table_functions", [])):
        kind = spec["index_kind"]
        if kind == "time":
            idx_c = "t"
        elif kind == "parameter":
            idx_c = f"p[{spec['index_param_idx']}]"
        elif kind == "function":
            idx_c = f"func[{spec['index_func_idx']}]"
        elif kind == "observable":
            idx_c = f"obs[{spec['index_obs_idx']}]"
        else:
            continue
        calls[spec["name"]] = (tf_id, idx_c)
    return calls


def _tfun_reads_state(idx_c: str) -> bool:
    """Whether a ``_tfun_call_map`` index expression moves with the state."""
    return idx_c.startswith(("func[", "obs["))


def _topological_function_order(
    functions: list, tfun_call_by_name: dict | None = None
) -> list[int]:
    """Declaration indices of ``functions`` in dependency (topological) order.

    A C statement ``func[i] = … func[j] …`` must come *after* ``func[j] = …`` or
    it reads an uninitialised slot. The model's function list is in *declaration*
    order, which is not necessarily a dependency order: an SBML assignment rule
    can reference another rule declared after it (``a := b`` before ``b := …``).
    The interpreted engine sidesteps this — ``ModelBuilder`` topologically sorts
    its ``var_param_bindings`` so one ``evaluate_functions`` pass converges — but
    the codegen emitters walked declaration order and emitted a use-before-def
    that silently corrupted the RHS for such models. This mirrors ModelBuilder's
    Kahn sort (src/model_builder.cpp) so the emitted ``func[]`` block is ordered
    the same way.

    Returns the declaration indices in an order where every function follows the
    functions it references. Seeded in ascending index, so a model already in
    dependency order keeps its original order (the emitted C is byte-identical) —
    the entire real corpus, where the loader/BNG already emits rules
    topologically. A residual cycle (malformed input) appends its members in
    declaration order, matching ModelBuilder's fallback.

    ``tfun_call_by_name`` (``_tfun_call_map``) adds the edge a table function's
    body does not spell: ``g() = tfun(..., h)`` reads ``func[h]`` as its index
    (issue #965), though its expression is the bare ``tfun_g()``, or
    ``tfun_g__tfun0() + 0`` where the table is wrapped in arithmetic. A table
    over its own function, ``g() = tfun(..., g)``, is a cycle of one and declines:
    kept as a self-edge, ``func[g] = tfun_eval(..., func[g])`` read an
    uninitialised slot.
    """
    nf = len(functions)
    name_to_idx = {f["name"]: i for i, f in enumerate(functions)}
    successors: list[list[int]] = [[] for _ in range(nf)]
    in_degree = [0] * nf
    # The tables whose index is a function's slot, by table name, and the
    # ``tfun_<table>()`` calls to them; ``None`` for a model with none.
    owner_by_table = {
        table: int(idx_c[len("func[") : -1])
        for table, (_, idx_c) in (tfun_call_by_name or {}).items()
        if idx_c.startswith("func[")
    }
    for i, f in enumerate(functions):
        deps: set[int] = set()
        tables: set[str] = {f["name"]} & owner_by_table.keys()

        # The names the translator reads (a dotted `k.f` is one), and the tables
        # read as `tfun_<table>` by any spelling of the call (issue #1212). A
        # dotted name the model does not have is read by its parts, as before.
        read: list[str] = []
        for tok in _NAME_RE.findall(f["expression"]):
            known = tok in name_to_idx or tok.removeprefix("tfun_") in owner_by_table
            read.extend([tok] if known or "." not in tok else tok.split("."))
        for name in read:
            j = name_to_idx.get(name)
            if j is not None and j != i:
                deps.add(j)
            if name.startswith("tfun_") and name.removeprefix("tfun_") in owner_by_table:
                tables.add(name.removeprefix("tfun_"))
        deps.update(owner_by_table[table] for table in tables)
        for j in deps:
            successors[j].append(i)
            in_degree[i] += 1
    queue = [i for i in range(nf) if in_degree[i] == 0]
    order: list[int] = []
    placed = [False] * nf
    qi = 0
    while qi < len(queue):
        u = queue[qi]
        qi += 1
        order.append(u)
        placed[u] = True
        for v in successors[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)
    unplaced = [i for i in range(nf) if not placed[i]]
    if unplaced:
        # Issue #621 — decline, rather than emit an order that cannot exist.
        #
        # These functions read each other, so no sequence of `func[i] = ...`
        # statements assigns each before its readers: appending them in
        # declaration order (what this did) emits use-before-def against an
        # uninitialised `double func[N]`, and the compiled RHS then reads
        # indeterminate stack. On MODEL1006230117 that is 12 such reads, and the
        # compiled run dies with a non-finite RHS at t=0 while the interpreted
        # engine returns a correct trajectory — two engines disagreeing in
        # silence, which is worse than either being wrong alone.
        #
        # The interpreted engine SOLVES such a group (NetworkModel::
        # solve_function_cycle), so declining here is a fallback to a path that
        # handles the model, not a loss of capability. Emitting the solve in C
        # would be the way to keep codegen's speed on such a model; nothing in
        # the corpus needs it yet.
        names = ", ".join(str(functions[i].get("name", i)) for i in unplaced[:4])
        raise CodegenDeclined(
            "codegen declines a model whose functions reference each other "
            f"({len(unplaced)} involved: {names}"
            f"{', ...' if len(unplaced) > 4 else ''}): a cyclic function graph has "
            "no assignment order, so the emitted C would read func[] before it is "
            "written. The interpreted engine solves the group instead."
        )
    return order


def _emit_function_lines(
    functions: list,
    tfun_call_by_name: dict,
    param_map: dict,
    species_map: dict,
    obs_map: dict,
    func_map: dict,
    rateof_map: dict | None = None,
    with_deferred: bool = True,
) -> list[str]:
    """C lines computing ``double func[N]; func[i] = …`` in dependency order.

    Shared by the RHS and analytical-Jacobian emitters (see
    ``_emit_observable_lines``). ``rateof_map`` (GH #106) resolves
    rate_of__<species> tokens to current_derivs[idx]; only the RHS emitter
    passes it. The Jacobian and sensitivity-RHS emitters have no such buffer and
    pass functions whose rates are written out instead
    (``_functions_with_rates_written_out``).

    Statements are emitted in dependency order (``_topological_function_order``)
    so a function that references another declared after it does not read an
    uninitialised ``func[]`` slot; the ``func[i]`` slot index stays the
    declaration index, so ``func_map`` references are unaffected.

    ``with_deferred=False`` leaves out the functions only event assignments
    read (issue #1186), which no rate law and no other function reads: the RHS
    emitter passes it.
    """
    # Built once and shared across every function body — rebuilding it per body
    # is the model-based GH #161 quadratic (see _c_names).
    names = _c_names(param_map, species_map, obs_map, func_map, rateof_map)
    # A table is read by `tfun_<table>`: a whole body `tfun_g()`, or a call nested
    # in arithmetic, `(tfun('drive') + 5)/k`, which reaches codegen as a reference
    # to a table of its own (`tfun_f_complex__tfun0()`). ExprTk takes `tfun_g`,
    # `tfun_g ()` and `2tfun_g()` as the same call, so the name goes in the
    # names the C reads (issue #1212). A model scalar of the same name keeps it.
    for table, (tf_id, idx_c) in tfun_call_by_name.items():
        names.refs.setdefault(
            f"tfun_{table}", f"data->tfun_eval({tf_id}, {idx_c}, data->tfun_ctx)"
        )
    lines = [f"    double func[{len(functions)}];"]
    for i in _topological_function_order(functions, tfun_call_by_name):
        f = functions[i]
        if f.get("deferred") and not with_deferred:
            continue
        tfun_call = tfun_call_by_name.get(f["name"])
        if tfun_call is not None:
            tf_id, idx_c = tfun_call
            lines.append(
                f"    func[{i}] = data->tfun_eval({tf_id}, {idx_c}, "
                f"data->tfun_ctx);  /* {f['name']} */"
            )
            continue
        # GH #333: compute the VALUE from the guarded expression where one exists,
        # so the compiled C and the interpreted ExprTk evaluator agree about a
        # rate law at a zero logarithm base. Only the value is switched — every
        # emitter that differentiates reads ``expression``, the smooth declared
        # law, because the guarded form's ``S == 0`` branch would otherwise read
        # as a moving state switch and cost the analytic sensitivity RHS.
        c_expr = _rate_law_c(f.get("eval_expression") or f["expression"], names)
        lines.append(f"    func[{i}] = {c_expr};  /* {f['name']} */")
    return lines


def _jac_c_float(x) -> str:
    """Format a number as a C double literal that always carries a decimal point
    (so a scatter coefficient never participates in C integer division)."""
    xf = float(x)
    if xf == int(xf) and abs(xf) < 1e15:
        return f"{int(xf)}.0"
    return repr(xf)


def _jac_vpow(s: int, av_factor: dict, av_param: dict) -> str:
    """C expression for a reactant's amount value ``y[s]`` (× V_s when the
    species is amount_valued with V≠1, as the live ``p[k]`` when that volume is a
    writable compartment size — issue #170 stage 2)."""
    if s not in av_factor:
        return f"y[{s}]"
    return f"({_av_c(s, av_factor, av_param, _jac_c_float)}*y[{s}])"


def _mm_v_lines(
    *, kcat_c: str, km_c: str, e_idx: int, s_idx: int, stat: float, wrt: str, chain_c: str | None
) -> list[str]:
    """C lines setting ``v`` to ∂(MM rate)/∂kcat or ∂(MM rate)/∂Km (GH #55).

    Written as a braced block with locals rather than one inline expression, and
    grouped exactly as ``_mm_jacobian_groups`` groups ∂rate/∂E and ∂rate/∂S,
    because the grouping is load-bearing:

        ∂rate/∂kcat = stat·E·sFree/(Km + sFree)   ( = rate/kcat)
        ∂rate/∂Km   = −kcat·stat·E·sFree/((Km + sFree)·D)   ( = −rate/D)

    Every algebraically-identical alternative tried so far is worse in float64.
    The "simplified" ∂/∂Km with the ½ factors cancelled loses every significant
    digit on log-spread parameters; the chain rule through
    ``∂sFree/∂Km = ½(−1 + (2S − δ)/D)`` cancels catastrophically in deep
    saturation (1e+10 relative error there, vs machine precision for the form
    above — GH #89). Both are pinned by
    ``test_the_emitted_grouping_is_the_stable_one``.

    ``chain_c`` is the #15/#41 factor ∂(kcat or Km)/∂primary when the rate
    constant is a derived parameter; ``None`` for the direct column.
    """
    tail = f" * ({chain_c})" if chain_c else ""
    stat_c = "" if stat == 1.0 else f"{_jac_c_float(stat)} * "
    out = ["        {"]
    if wrt == "Km":
        out.append(f"            double kcat = {kcat_c};")
    out += _mm_sfree_c_lines(km_c, e_idx, s_idx, "            ")
    out += [
        "            v = 0.0;",
        # The rate itself is 0 exactly where KpsF <= 0 (no enzyme, or Km == 0
        # with S < E), so both partials are genuinely 0 there — the same guard
        # _mm_rate_lines and _mm_jacobian_groups use, meaning the same thing
        # (GH #93). Note this is *not* the old `sFree > 0`: at S = 0 the rate is
        # 0 for every kcat/Km, so these two partials still vanish, but they do so
        # because sFree is 0 in the numerator, not because a guard says so.
        "            if (KpsF > 0.0 && Dmm > 0.0) {",
    ]
    if wrt == "kcat":
        out.append(f"                v = {stat_c}E*sFree/KpsF{tail};")
    else:
        out.append(f"                v = -kcat * {stat_c}E*sFree/(KpsF*Dmm){tail};")
    out += ["            }", "        }"]
    return out


def _mm_dfdp_terms(data, plan_mm, param_idx_by_name, primary_param_names, derived_exprs):
    """``∂(MM rate)/∂p`` for every Michaelis–Menten reaction, as C line-blocks.

    Returns ``({rxn_idx: [(param_idx, v_lines)]}, None)`` or ``({}, reason)`` to
    decline the whole model — ``CVodeSensInit1`` is all-or-nothing, as everywhere
    else on this path.

    The tQSSA rate is closed form, so unlike the Functional path (GH #66) there is
    no sympy here at all: ∂/∂kcat = rate/kcat and ∂/∂Km = −rate/D. Both were
    checked against ``sympy.diff`` symbolically and over random parameter points
    before being written down.

    Cross-checked against ``plan_mm`` entry by entry rather than trusted: the
    plan is what ``_mm_jacobian_groups`` builds ``J·v`` from, so if the two
    disagree about which species is the enzyme, this declines instead of emitting
    a ∂f/∂p that belongs to a different reaction than the ``J·v`` beside it.

    **Accuracy.** ``sFree`` used to be written ``½(δ + D)``, which cancels
    catastrophically once ``|δ| ≫ √(4·Km·S)`` — roughly two digits per decade, in
    the RHS and the analytical Jacobian as much as here, so a model in that regime
    had a wrong trajectory before it had a wrong gradient. GH #89 replaced the
    root and these partials' grouping both; see :func:`_mm_sfree_c_lines` and
    :func:`_mm_v_lines`. These partials remain exactly as accurate as the rate
    they differentiate and as the Jacobian's own ∂rate/∂E.
    """
    mm_rxns = [(i, r) for i, r in enumerate(data["reactions"]) if r["type"] == "mm"]
    if not mm_rxns:
        return {}, None
    if len(mm_rxns) != len(plan_mm):
        return {}, (
            f"the model has {len(mm_rxns)} Michaelis–Menten reaction(s) but the analytical "
            f"Jacobian plan describes {len(plan_mm)}, so ∂f/∂p and J·v would not be built "
            "from the same reactions"
        )

    params = data["parameters"]
    out: dict[int, list[tuple[int, list[str]]]] = {}
    # GH #99: one memo across every reaction's derived rate constants.
    derived_jac_cache: dict[str, tuple[dict[str, str] | None, str | None]] = {}
    for (rxn_idx, rxn), mt in zip(mm_rxns, plan_mm, strict=True):
        label = f"reaction {rxn_idx + 1} (Michaelis–Menten)"
        rate_params = list(rxn["rate_param_indices"])
        reactants = list(rxn["reactants"])
        if len(rate_params) < 2 or len(reactants) < 2:
            return {}, f"{label} does not carry the kcat/Km and enzyme/substrate pair"
        # model.cpp's MM branch: enzyme is reactant_indices[0], substrate [1].
        e_idx, s_idx = int(reactants[0]), int(reactants[1])
        kcat_i, km_i = int(rate_params[0]), int(rate_params[1])
        if (
            int(mt["e_idx"]) != e_idx
            or int(mt["s_idx"]) != s_idx
            or int(mt["kcat_param_idx0"]) != kcat_i
            or int(mt["km_param_idx0"]) != km_i
            or float(mt["stat_factor"]) != float(rxn["stat_factor"])
        ):
            return {}, (
                f"{label} disagrees with the analytical Jacobian plan about its enzyme, "
                "substrate, rate constants or statistical factor"
            )

        stat = float(rxn["stat_factor"])
        kcat_c, km_c = f"p[{kcat_i}]", f"p[{km_i}]"
        terms: list[tuple[int, list[str]]] = []
        for wrt, pidx in (("kcat", kcat_i), ("Km", km_i)):
            terms.append(
                (
                    pidx,
                    _mm_v_lines(
                        kcat_c=kcat_c,
                        km_c=km_c,
                        e_idx=e_idx,
                        s_idx=s_idx,
                        stat=stat,
                        wrt=wrt,
                        chain_c=None,
                    ),
                )
            )
            # #15/#41: a derived kcat/Km is re-derived whenever a primary moves,
            # so ∂f/∂primary carries (∂rate/∂p_d)·(∂p_d/∂primary). Losing that
            # reads downstream as an exact zero, so a failure declines (#56).
            pname = params[pidx]["name"]
            if pname not in derived_exprs:
                continue
            jac, why = _derived_param_jacobian_checked(
                derived_exprs[pname],
                primary_param_names,
                param_idx_by_name,
                derived_exprs=derived_exprs,
                cache=derived_jac_cache,
                name=pname,
                include_derived=True,
            )
            if why is not None:
                return {}, (
                    f"{label}'s derived rate constant {pname} = {derived_exprs[pname]!r} "
                    f"could not be differentiated ({why})"
                )
            for primary_name, dpd_c in (jac or {}).items():
                k = param_idx_by_name.get(primary_name, -1)
                if k < 0:
                    continue
                terms.append(
                    (
                        k,
                        _mm_v_lines(
                            kcat_c=kcat_c,
                            km_c=km_c,
                            e_idx=e_idx,
                            s_idx=s_idx,
                            stat=stat,
                            wrt=wrt,
                            chain_c=dpd_c,
                        ),
                    )
                )
        out[rxn_idx] = terms
    return out, None


def _mm_jacobian_groups(plan_mm, add) -> list[list[str]] | None:
    """Reconstruct every Michaelis–Menten reaction's Jacobian contribution as a
    balanced ``{ … }`` C line-group, scattered through the caller's ``add``.

    The tQSSA rate is ``kcat·stat·E·sFree/(Km + sFree)`` with ``sFree`` the
    positive root of ``x² − δ·x − Km·S = 0``, ``δ = S − Km − E``,
    ``D = √(δ² + 4·Km·S)`` — closed form, so unlike the Functional path there is
    no symbolic differentiation here, just the two partials written out:

        ∂rate/∂E = kcat·stat·sFree/D
        ∂rate/∂S = kcat·stat·E·Km/((Km + sFree)·D)

    Both are single subtraction-free quotients, and that is load-bearing (GH #89).
    The obvious chain rule through ``sFree`` — ``∂sFree/∂E = ½(−1 − δ/D)``,
    ``∂sFree/∂S = ½(1 + (δ + 2·Km)/D)`` — is algebraically identical and cancels
    catastrophically wherever ``δ < 0`` with ``|δ| ≫ √(4·Km·S)``, which is the
    same regime that used to break ``sFree`` itself: measured against mpmath at
    60 digits, that grouping reached a relative error of 1e+10 in ∂rate/∂E on a
    deep-saturation sweep *after* the root was fixed, while these forms stay at
    machine precision. They fall out of differentiating the symmetric form of the
    rate — the tQSSA complex is ``c = ½(A − D)`` with ``A = E + S + Km`` and the
    same ``D = √(A² − 4·E·S)``, so ``∂c/∂E = (S − c)/D`` and ``S − c = sFree``.

    ``add(col, row, value_c, prefix)`` writes one accumulation of ``value_c``
    into entry ``(row, col)`` of ∂f/∂x and returns the C line, or ``None`` if the
    entry has no home (a sparse CSC-pattern miss); this then returns ``None``
    rather than a partial reconstruction. Same contract as
    :func:`_functional_jacobian_groups`, and for the same reason (GH #67):
    ``generate_jacobian_from_model`` passes a dense/CSC element writer and the
    sensitivity RHS passes :func:`_jacv_add`, which fuses the matvec — so
    ``bngsim_jac_vec`` covers Michaelis–Menten with one reconstruction, not two
    that can drift.

    Mirrors ``NetworkModel``'s own MM branch (``src/model.cpp``): the enzyme is
    ``reactant_indices[0]`` and the substrate ``[1]`` — the reverse of the
    obvious reading — and the ``KpsF > 0 && Dmm > 0`` guard is the interpreted
    path's own guard, testing the same denominator on the same side of the same
    inequality (GH #93).

    That guard used to be ``sFree > 0``, which was the *clamp* seen from the
    derivative side, and it made this function contradict the RHS emitted beside
    it: ``_mm_rate_lines`` never clamped, so for ``S < 0`` the artifact returned a
    varying rate while this said the rate was flat. It was also wrong at ``S = 0``
    — a state every zero-IC species starts in — where ``∂rate/∂S`` is
    ``kcat·stat·E/(Km + E)``, not 0, and the quotient below returns exactly that.
    """
    groups: list[list[str]] = []
    for mt in plan_mm:
        e = int(mt["e_idx"])
        s = int(mt["s_idx"])
        grp: list[str] = []
        g = grp.append
        g("    {")
        # Km/E/S are declared by _mm_sfree_c_lines; only kcat is extra here.
        g(f"        double kcat = p[{int(mt['kcat_param_idx0'])}];")
        for ln in _mm_sfree_c_lines(f"p[{int(mt['km_param_idx0'])}]", e, s, "        "):
            g(ln)
        g("        double dE = 0.0, dS = 0.0;")
        g("        if (KpsF > 0.0 && Dmm > 0.0) {")
        g(f"            double Cmm = kcat * {_jac_c_float(mt['stat_factor'])};")
        g("            dE = Cmm*sFree/Dmm;")
        g("            dS = Cmm*E*Km/(KpsF*Dmm);")
        g("        }")
        for col, affected, deriv in ((e, mt["e_affected"], "dE"), (s, mt["s_affected"], "dS")):
            if not affected:
                continue
            g(f"        if ({deriv} != 0.0) {{")
            for row_i, coeff in affected:
                line = add(col, int(row_i), f"{_jac_c_float(coeff)} * {deriv}", "            ")
                if line is None:
                    return None
                g(line)
            g("        }")
        g("    }")
        groups.append(grp)
    return groups


def _functional_jacobian_groups(
    core,
    data,
    add,
    deadline: float | None = None,
    table_c: dict[str, str] | None = None,
    limit_searches: list[Callable[[dict[str, str]], None]] | None = None,
) -> tuple[list[list[str]], ...] | None:
    """Reconstruct every Functional reaction's Jacobian contribution as balanced
    ``{ … }`` C line-groups, scattered through the caller's ``add``.

    Returns ``(per_species, per_species_volume, per_observable)`` in the order
    ``fill_dense_analytical_jacobian`` accumulates them, or ``None`` to decline —
    an un-emittable derivative, an unresolvable rate-law function, or an ``add``
    that could not place an entry. Never a partial reconstruction.

    ``add(col, row, value_c, prefix)`` writes one accumulation of ``value_c`` into
    entry ``(row, col)`` of ∂f/∂x and returns the C line, or ``None`` if that entry
    has no home (the sparse Jacobian's CSC-pattern miss). Everything above it is
    matrix-shape agnostic, which is the point: ``generate_jacobian_from_model``
    passes a dense/CSC element writer, and the sensitivity RHS (GH #67) passes one
    that fuses the matvec — ``Jv_out[row] += value·v[col]`` — so ``bngsim_jac_vec``
    covers Functional models with no ``n×n`` buffer and no second derivation. The
    two consumers cannot drift because there is one reconstruction.

    ``table_c`` maps the symbol of a table function that does not read the state
    (``tfun_<name>``, which the engine lists among the derivation's constants) to
    the C value its caller already holds. A derivative that keeps such a table as
    a factor needs its current value; a caller that passes nothing (the
    sensitivity RHS, whose user data cannot evaluate a table) declines that
    derivative exactly as before.

    Mirrors ``bngsim._jacobian.attach_functional_jacobian``: the per-species chain
    rule and the per-observable product rule follow ``set_functional_jacobian`` /
    ``scatter_functional_observable_terms``, with the derivative math from the
    native saturable C emitters (GH #151).

    ``deadline`` (GH #90) bounds the SymPy fallback of that derivative math. This
    is a *re*-derivation — ``attach_functional_jacobian`` already ran it at load
    under the #95 budget — but a re-derivation that ignores its own clock, and on
    a model whose load-time attach was itself cut off there is no earlier bound to
    inherit. The sensitivity RHS passes its build's deadline; the Jacobian emitter
    passes ``None`` and is unchanged.

    ``limit_searches`` (issue #2337), where given, gets a search for each law
    with a derivative that can be NaN at a zero state
    (:func:`_can_be_indeterminate_at_zero`): called with a dict, it fills it
    with the joined form (:func:`_limit_form_c`) of each such derivative, keyed
    by the derivative's C text, by differentiating the law by sympy a second
    time. The caller runs them after every derivation the build needs, so they
    spend only the budget those leave. The groups are the same text either way.
    """
    from collections import Counter

    from bngsim._jacobian import (
        _TIME_SYM,
        TimeTables,
        build_per_species_c,
        build_per_species_sympy,
        differentiate_rate_law,
        differentiate_rate_law_c,
        rateof_rate_laws,
    )

    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    reactions_cd = data["reactions"]

    func_idx_by_name = {f["name"]: i for i, f in enumerate(functions)}

    # GH #75 amount factor (mirrors generate_rhs_from_model).
    av_factor, av_param = _amount_volume_factors(species)

    # ── Symbol resolver for sympy_to_c ──────────────────────────────────────
    # Map each free-symbol name in a derivative (observable / constant param /
    # time placeholder) to the C intermediate the caller computes. Keyword-named
    # identifiers were aliased by the symbolic core, so key the map by the aliased
    # name. Observables are registered last so they win on a name collision
    # (matching the interpreted ExprTk variable binding).
    #
    # Python keywords only, and that is correct rather than lucky (GH #108): this
    # map IS `sympy_to_c`'s resolve callback, so no symbol name is ever printed
    # and a C reserved word never has to survive the printer. Widening it to
    # `_sympy_symbol_alias_map` here would be inert; see `_alias_keyword_param`.
    def _alias(n: str) -> str:
        return _alias_keyword_param(n) if n in _PY_KEYWORD_PARAM_NAMES else n

    c_ref: dict[str, str] = {}
    for i, p in enumerate(params):
        c_ref[_alias(p["name"])] = f"p[{i}]"
    for i, o in enumerate(observables):
        c_ref[_alias(o["name"])] = f"obs[{i}]"

    def resolve_symbol(name: str):
        if name == _TIME_SYM:
            return "t"
        if table_c and name in table_c:
            return table_c[name]
        return c_ref.get(name)

    # ── Functional context (read like attach_functional_jacobian) ───────────
    ctx = core.functional_jacobian_context()
    frxns = ctx.get("functional_reactions") or []
    # A rate_of__X a law reads is X's own rate law (issue #1124, item 7).
    func_map = {**rateof_rate_laws(data), **dict(ctx["function_map"])}
    obs_groups = {name: [(int(si), float(f)) for si, f in grp] for name, grp in ctx["observables"]}
    species_meta = {i: (bool(av), float(vf)) for i, (av, vf) in enumerate(ctx["species_meta"])}
    # (#170 stage 2) Same map attach_functional_jacobian builds, for the same reason:
    # a writable compartment size stays a symbol in the per-species derivative rather
    # than being folded into its coefficient at emit time. Empty ⇒ unchanged text.
    species_volume_sym = {i: n for i, n in enumerate(ctx.get("species_volume_param") or ()) if n}
    constants = set(ctx["constant_names"])
    ctx_obs_names = set(obs_groups)
    # A long table on the time is read from func[], which each caller works out where a
    # line names it.
    tables = TimeTables(func_map)
    func_map = tables.func_map
    constants.update(tables.names)
    c_ref.update({_alias(n): f"func[{func_idx_by_name[n]}]" for n in tables.names})
    frxns = [{**rxn, "rate_expr": tables.law(rxn["rate_expr"])} for rxn in frxns]

    def _net_affected(rxn) -> list[tuple[int, float, int, float, int]]:
        """Affected rows as (i, coeff, live_idx, static_divisor, sdiv_param) —
        mirrors set_functional_jacobian (GH #171). coeff = stat_factor·net_stoich is
        UNFOLDED: the volume divide is deferred to the scatter so a variable-volume
        row uses the live volume conc[live_idx]. A static-volume / non-varvol row
        has live_idx = -1 and divides by static_divisor (volume_factor for a
        per_species_volume_scaling row, else 1.0 — folded at emit, byte-identical
        to the pre-#171 output), or by p[sdiv_param] when that volume is a writable
        compartment size (issue #170 stage 2)."""
        stat = float(rxn["stat_factor"])
        psvs = bool(rxn["per_species_volume_scaling"])
        net: dict[int, float] = {}
        for si in rxn["reactant_idx0"]:
            if si >= 0:
                net[si] = net.get(si, 0.0) - 1.0
        for si in rxn["product_idx0"]:
            if si >= 0:
                net[si] = net.get(si, 0.0) + 1.0
        out = []
        for i, c_i in net.items():
            if c_i == 0.0:
                continue
            row = _psvs_row_divisor(species, i) if psvs else (-1, 1.0, -1)
            live_idx, static_divisor, sdiv_param = row
            out.append((i, stat * c_i, live_idx, static_divisor, sdiv_param))
        return out

    per_species_groups: list[list[str]] = []
    per_species_volume_groups: list[list[str]] = []
    per_observable_groups: list[list[str]] = []
    missed = False

    # Scatter one existing-column contribution coeff·dj into (row i, col sp_j),
    # applying the GH #171 volume divide. A static-volume / non-varvol row folds
    # coeff/static_divisor at emit (static_divisor=1.0 for non-varvol ⇒ the
    # unchanged coeff, byte-identical to pre-#171). A live-volume row defers to a
    # runtime divide by conc[live_idx] (fallback static_divisor when ≤0),
    # mirroring fill_*_analytical_jacobian's `a.coeff * dv / divisor`.
    #
    # Issue #170 stage 2: a writable compartment size cannot be folded, so the
    # divide moves to run time as `coeff / p[k] * dj`. That is the same single
    # correctly-rounded division of the same two doubles the Python fold did,
    # followed by the same multiply — so the emitted value is unchanged at the
    # load-time volume, unlike hoisting a reciprocal would be.
    def _scatter_existing(sp_j, i, coeff, live_idx, sdiv, sdiv_param, rhs):
        nonlocal missed
        if live_idx >= 0:
            div = f"(y[{live_idx}] > 0.0 ? y[{live_idx}] : {sdiv!r})"
            line = add(sp_j, i, f"{_jac_c_float(coeff)} * {rhs} / {div}", "        ")
        elif sdiv_param >= 0:
            line = add(sp_j, i, f"{_jac_c_float(coeff)} / p[{sdiv_param}] * {rhs}", "        ")
        else:
            line = add(sp_j, i, f"{_jac_c_float(coeff / sdiv)} * {rhs}", "        ")
        if line is None:
            missed = True
        return line

    # Issue #532: a rate law carried by several reactions derives to the same C
    # terms for every one of them. Everything else build_per_species_c and
    # differentiate_rate_law_c read is fixed for this reconstruction, and each
    # reaction's own stoichiometry is applied by the scatter below, so each
    # distinct rate law is derived once per path — the rule
    # attach_functional_jacobian follows. Without it, a compiled Jacobian for the
    # linlog BioModels (BIOMD0000000469–473) re-derived the 5,413-character law of
    # their biomass reaction for each of the 68 per-species reactions the SBML
    # loader emits it as, and took 30 s on a model whose interpreted attach, the
    # gate for reaching this function at all, takes 5.
    species_terms_by_law: dict[str, list] = {}
    observable_terms_by_law: dict[str, list] = {}

    # Issue #1551: on the per-species path each distinct law's derivatives are
    # also *printed* once. Printed once per carrier, BIOMD0000000469's Jacobian was
    # 19.2 MB, 18.1 MB of it one law's 65 column derivatives (about 4 KB of C
    # each) repeated for each of its 68 carriers, and took 13–22 minutes to
    # compile. So the groups are built per law, at the position of its first
    # carrier: one group per column computes the derivative and scatters it into
    # the rows of every reaction carrying the law, in reaction order. A law with
    # one carrier emits exactly the group it always did. With several, a matrix
    # entry that another reaction writes between two carriers sums its terms in a
    # different order than fill_dense_analytical_jacobian does, a rounding-level
    # difference of the kind the compiled derivative already has against ExprTk's
    # evaluation of the same text.
    #
    # The per-observable path keeps one group per reaction. Its derivatives are
    # with respect to observables and short, and nesting each carrier's own f, P
    # and columns under one shared block of them made the corpus .net sources that
    # share a law up to 9% larger; the source size picks the optimization level.

    # Per-species (SBML) block — emitted for all reactions first so the scatter
    # accumulation order matches fill_dense_analytical_jacobian (all species_
    # terms, then all volume_terms, then all observable_terms).
    species_carriers: dict[str, list[tuple[int, list]]] = {}
    for rxn in frxns:
        has_sf = bool(rxn["apply_species_factor"]) and len(rxn["reactant_idx0"]) > 0
        if has_sf:
            continue
        affected = _net_affected(rxn)
        if rxn["rate_expr"] not in species_terms_by_law:
            terms = build_per_species_c(
                rxn["rate_expr"],
                func_map,
                obs_groups,
                species_meta,
                constants,
                resolve_symbol,
                deadline,
                species_volume_sym,
            )
            if terms is None:
                return None
            species_terms_by_law[rxn["rate_expr"]] = terms
            if (
                limit_searches is not None
                and any(_can_be_indeterminate_at_zero(c) for _sp, c in terms)
                and _short_enough_to_join(rxn["rate_expr"], func_map)
            ):

                def search(out, law=rxn["rate_expr"], terms=terms):
                    exprs = dict(
                        build_per_species_sympy(
                            law,
                            func_map,
                            obs_groups,
                            species_meta,
                            constants,
                            deadline,
                            species_volume_sym,
                        )
                        or ()
                    )
                    for sp_j, c in terms:
                        if sp_j in exprs and _can_be_indeterminate_at_zero(c):
                            joined = _limit_form_c(exprs[sp_j], resolve_symbol, c, deadline)
                            if joined is not None:
                                out[c] = joined

                limit_searches.append(search)
        if not affected:
            continue  # set_functional_jacobian drops empty-affected terms
        species_carriers.setdefault(rxn["rate_expr"], []).append((int(rxn["rxn_idx"]), affected))
    for law, carriers in species_carriers.items():
        n_other = len(carriers) - 1
        note = (
            f", and the {n_other} other reaction{'s' if n_other > 1 else ''} carrying its rate law"
            if n_other
            else ""
        )
        for sp_j, c_deriv in species_terms_by_law[law]:
            grp = [
                f"    {{ /* per-species rxn {carriers[0][0]} col {sp_j}{note} */",
                f"        double dj = {c_deriv};",
            ]
            for _rxn_idx, affected in carriers:
                for i, coeff, live_idx, sdiv, sdiv_param in affected:
                    line = _scatter_existing(sp_j, i, coeff, live_idx, sdiv, sdiv_param, "dj")
                    if line is not None:
                        grp.append(line)
            grp.append("    }")
            per_species_groups.append(grp)

    # GH #171: the new ∂/∂V_live column for cross-compartment variable-volume
    # reactions — −(stat·netstoichᵢ·func)/V_live² at (row i, col live_idx). Built
    # once per per_species_volume_scaling reaction from the affected rows directly
    # (independent of the ∂func derivatives: the bare-law k·A·B has no ∂func/∂V_live
    # term, so the whole column is this contribution). Mirrors the volume_terms
    # scatter in fill_*_analytical_jacobian; func is func[fidx] (= the reaction's
    # bound rate parameter). A live (row, col) with no home means the
    # reconstruction disagrees with the caller's matrix shape → decline.
    for rxn in frxns:
        if not bool(rxn["per_species_volume_scaling"]):
            continue
        live_rows = [
            (i, coeff, live_idx)
            for i, coeff, live_idx, _sd, _sdp in _net_affected(rxn)
            if live_idx >= 0
        ]
        if not live_rows:
            continue
        rxn_idx = int(rxn["rxn_idx"])
        fname = reactions_cd[rxn_idx]["function_name"]
        fidx = func_idx_by_name.get(fname, -1)
        if fidx < 0:
            return None
        grp = [
            f"    {{ /* varvol column rxn {rxn_idx} func {fname} */",
            f"        double fv = func[{fidx}];",
        ]
        for i, coeff, live_idx in live_rows:
            line = add(
                live_idx,
                i,
                f"{_jac_c_float(-coeff)} * fv / (y[{live_idx}] * y[{live_idx}])",
                f"        if (y[{live_idx}] > 0.0) ",
            )
            if line is None:
                missed = True
            else:
                grp.append(line)
        grp.append("    }")
        per_species_volume_groups.append(grp)

    # Per-observable (.net) block — rate = func(observables) · ∏R.
    for rxn in frxns:
        has_sf = bool(rxn["apply_species_factor"]) and len(rxn["reactant_idx0"]) > 0
        if not has_sf:
            continue
        affected = _net_affected(rxn)
        rxn_idx = int(rxn["rxn_idx"])
        od = observable_terms_by_law.get(rxn["rate_expr"])
        if od is None:
            od = differentiate_rate_law_c(
                rxn["rate_expr"], func_map, ctx_obs_names, constants, resolve_symbol, deadline
            )
            if od is None:
                return None
            observable_terms_by_law[rxn["rate_expr"]] = od
            if (
                limit_searches is not None
                and any(_can_be_indeterminate_at_zero(c) for _o, c in od)
                and _short_enough_to_join(rxn["rate_expr"], func_map)
            ):

                def search(out, law=rxn["rate_expr"], od=od):
                    dexprs = (
                        differentiate_rate_law(law, func_map, ctx_obs_names, constants, deadline)
                        or {}
                    )
                    for obs_name, c in od:
                        if obs_name in dexprs and _can_be_indeterminate_at_zero(c):
                            joined = _limit_form_c(dexprs[obs_name], resolve_symbol, c, deadline)
                            if joined is not None:
                                out[c] = joined

                limit_searches.append(search)
        fname = reactions_cd[rxn_idx]["function_name"]
        fidx = func_idx_by_name.get(fname, -1)
        if fidx < 0:
            return None
        observable_k = od  # [(obs_name, c_str)]
        d_c = [c for _obs_name, c in od]
        if not affected:
            continue
        rmult = Counter(si for si in rxn["reactant_idx0"] if si >= 0)

        # Columns keyed by species j: term A from observable groups, term B from
        # reactant membership — mirrors set_functional_jacobian's ensure_col.
        # a_terms carries the coefficient as C *text* rather than a number: with a
        # writable compartment size (issue #170 stage 2) the amount factor cannot be
        # folded into it and goes out as `factor*p[k]`, whose left-associative
        # evaluation is the same multiply-then-multiply the fold was. The
        # zero-coefficient skip then keys off the GroupEntry factor, since a live
        # p[k] is not a compile-time zero.
        cols: dict[int, dict] = {}
        for k, (obs_name, _se) in enumerate(observable_k):
            for sp_j, factor in obs_groups[obs_name]:
                if sp_j in av_param:
                    if factor == 0.0:
                        continue
                    g_c = f"{_jac_c_float(factor)}*p[{av_param[sp_j]}]"
                else:
                    gcoef = factor * av_factor.get(sp_j, 1.0)
                    if gcoef == 0.0:
                        continue
                    g_c = _jac_c_float(gcoef)
                cols.setdefault(sp_j, {"a_terms": [], "is_reactant": False, "mult_j": 0})[
                    "a_terms"
                ].append((k, g_c))
        for s, m in rmult.items():
            col = cols.setdefault(s, {"a_terms": [], "is_reactant": False, "mult_j": 0})
            col["is_reactant"] = True
            col["mult_j"] = m

        grp = [
            f"    {{ /* per-observable rxn {rxn_idx} func {fname} */",
            f"        double f = func[{fidx}];",
        ]
        p_parts = [_jac_vpow(s, av_factor, av_param) for s, m in rmult.items() for _ in range(m)]
        grp.append(f"        double P = {' * '.join(p_parts) if p_parts else '1.0'};")
        for k, c in enumerate(d_c):
            grp.append(f"        double d{k} = {c};")
        for sp_j, col in cols.items():
            aj = " + ".join(f"{g}*d{k}" for (k, g) in col["a_terms"])
            grp.append("        {")
            # Issue #1825: where ∏R is 0 the term (∂func/∂x_j)·∏R is 0, as
            # scatter_functional_observable_terms takes it; see the note there.
            grp.append(f"            double val = P != 0.0 ? ({aj if aj else '0.0'}) * P : 0.0;")
            if col["is_reactant"]:
                dp_parts = [_jac_c_float(col["mult_j"])]
                for s, m in rmult.items():
                    for _ in range(m - 1 if s == sp_j else m):
                        dp_parts.append(_jac_vpow(s, av_factor, av_param))
                if sp_j in av_factor:
                    dp_parts.append(_av_c(sp_j, av_factor, av_param, _jac_c_float))
                grp.append(f"            val += f * ({' * '.join(dp_parts)});")
            # Per-observable (.net) reactions are never per_species_volume_scaling,
            # so live_idx is always -1 and static_divisor 1.0 — coeff is the
            # unfolded stat·net_stoich (byte-identical to the pre-#171 folded value).
            for i, coeff, _live_idx, _sdiv, _sdp in affected:
                line = add(sp_j, i, f"{_jac_c_float(coeff)} * val", "            ")
                if line is None:
                    missed = True
                else:
                    grp.append(line)
            grp.append("        }")
        grp.append("    }")
        per_observable_groups.append(grp)

    # An entry the caller could not place means the reconstruction and the
    # caller's matrix shape disagree — decline rather than emit a Jacobian
    # missing those entries (the interpreted path stays correct).
    if missed:
        return None
    return per_species_groups, per_species_volume_groups, per_observable_groups


def generate_jacobian_from_model(model) -> str | None:
    """Emit the analytical Jacobian callback — a C mirror of the model's
    ``NetworkModel::fill_*_analytical_jacobian`` (src/model.cpp). GH #76 Task 4,
    GH #162.

    Two forms, selected by how the CVODE solver routes the model (mirrors
    cvode_simulator.cpp ``use_sparse``):

      * **Dense** (``bngsim_codegen_jac``, GH #76) — column-major
        ``jac[j*N_SPECIES + i] = ∂f_i/∂x_j`` (matching ``SUNDenseMatrix_Data``),
        mirroring ``fill_dense_analytical_jacobian``.
      * **Sparse CSC** (``bngsim_codegen_jac_sparse``, GH #162) — fills the
        nnz-length CSC value array ``jac_data[data_idx]``, mirroring
        ``fill_sparse_analytical_jacobian``, for large sparse/KLU models where a
        dense ``n×n`` emit is infeasible (a 75k-species dense Jacobian ≈ 45 GB).

    The emitted function reuses the ``CodegenUserData`` typedef and the
    ``N_SPECIES``/``N_OBS``/``N_FUNC`` macros declared by the RHS source it is
    appended to (``generate_combined_from_model`` always prepends it).

    Returns the C source, or ``None`` to *decline* — the simulator then keeps the
    interpreted analytical / finite-difference Jacobian. Declines when:

      * the interpreted analytical Jacobian is not complete for this model, so a
        compiled Jacobian is never emitted where the interpreted dispatch would
        not use one (this also guarantees the compiled scatter matches the
        FD-self-checked interpreted assembly);
      * any Functional derivative cannot be emitted as C (an un-resolvable symbol
        or an un-representable construct) — never ship a partial/wrong Jacobian;
      * (sparse) a Functional ``(col, row)`` falls outside the CSC pattern, which
        would mean the Python reconstruction and the C++ sparsity disagree.

    Elementary + Michaelis–Menten contributions come from the C++ scatter plan
    (``codegen_jacobian_plan``): dense uses the pre-resolved rows, sparse uses the
    parallel ``affected_csc`` data indices. Functional contributions are
    reconstructed from ``functional_jacobian_context()`` exactly as
    ``bngsim._jacobian.attach_functional_jacobian`` does — the per-species chain
    rule and the per-observable product rule mirror ``set_functional_jacobian`` /
    ``scatter_functional_observable_terms``, with the derivative math emitted via
    the native saturable C emitters (``bngsim._jacobian.build_per_species_c`` /
    ``differentiate_rate_law_c``, GH #151) and scattered by CSC index for sparse.
    """
    import os

    # Escape hatch: force the interpreted analytical / FD Jacobian by declining to
    # emit the compiled one (A/B the feature; mirrors
    # BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0 for the interpreted path).
    if os.environ.get("BNGSIM_NO_CODEGEN_JAC") == "1":
        return None

    core = model._core if hasattr(model, "_core") else model
    plan = core.codegen_jacobian_plan()
    if not plan["available"]:
        return None
    ns = int(plan["n_species"])
    if ns <= 0:
        return None
    # GH #162: emit the CSC *sparse* Jacobian (bngsim_codegen_jac_sparse) for
    # models the CVODE solver routes to the sparse KLU path, and the dense one
    # (bngsim_codegen_jac) otherwise. A dense n×n emit is infeasible at scale (a
    # 75k-species dense Jacobian is ~45 GB), so large sparse models need the
    # nnz-length CSC form. `routes_sparse` is the engine's own default-options
    # route (bngsim/sparse_jacobian.hpp: size, density and the LU-fill test), so
    # this cannot drift from it; the size/density expression is the fallback for
    # a core too old to report it. The runtime-only factors (force_dense,
    # force_sparse, jacobian="jax") can still route a model the other way, and
    # each side then finds no symbol of its shape and falls back to the
    # interpreted Jacobian of that shape — never a wrong one.
    nnz = int(plan["nnz"])
    is_sparse = bool(
        plan.get(
            "routes_sparse",
            bool(plan["has_klu"]) and ns >= 50 and nnz > 0 and float(plan["density"]) < 0.10,
        )
    )

    # Scatter target for a single contribution. Dense writes the column-major
    # jac[col*N_SPECIES + row]; sparse writes the CSC value slot jac_data[csc].
    # Elementary/MM carry their CSC indices in the plan (affected_csc), so they use
    # ``_lv`` directly; Functional terms come back from _functional_jacobian_groups,
    # which resolves (col, row) -> csc lazily through ``_jac_add``.
    if is_sparse:
        import numpy as np

        col_ptrs = plan.get("col_ptrs")
        row_indices = plan.get("row_indices")
        if col_ptrs is None or row_indices is None:
            # Stale core without the CSC plan → decline (interpreted sparse Jac).
            return None
        col_ptrs = np.asarray(col_ptrs)
        row_indices = np.asarray(row_indices)

        _col_row_to_csc: dict[int, dict[int, int]] = {}

        def _csc_of(col: int, row: int) -> int:
            """CSC data index of (row, col); -1 on a miss.

            Columns are indexed lazily — only the columns Functional terms touch —
            so a genome-scale matrix never materializes its full nnz map. A miss
            means the Python reconstruction disagrees with the CSC pattern; the
            caller then declines rather than ship a partial/wrong Jacobian.
            """
            m = _col_row_to_csc.get(col)
            if m is None:
                if col < 0 or col + 1 >= len(col_ptrs):
                    return -1
                lo = int(col_ptrs[col])
                hi = int(col_ptrs[col + 1])
                m = {r: lo + off for off, r in enumerate(row_indices[lo:hi].tolist())}
                _col_row_to_csc[col] = m
            csc = m.get(int(row))
            return -1 if csc is None else csc

        def _lv(col: int, row: int, csc) -> str:
            return f"jac_data[{csc}]"

        def _jac_add(col: int, row: int, value_c: str, prefix: str) -> str | None:
            csc = _csc_of(col, row)
            return None if csc < 0 else f"{prefix}jac_data[{csc}] += {value_c};"
    else:

        def _lv(col: int, row: int, csc) -> str:
            return f"jac[{col}*N_SPECIES + {row}]"

        def _jac_add(col: int, row: int, value_c: str, prefix: str) -> str | None:
            return f"{prefix}jac[{col}*N_SPECIES + {row}] += {value_c};"

    data = core.codegen_data()
    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    reactions_cd = data["reactions"]

    param_names = [p["name"] for p in params]
    species_names = [s["name"] for s in species]
    obs_names = [o["name"] for o in observables]
    func_names = [f["name"] for f in functions]

    # GH #75 amount factor (mirrors generate_rhs_from_model).
    av_factor, av_param = _amount_volume_factors(species)

    # Maps + tfun dispatch for the obs[]/func[] recomputation (same as the RHS).
    _param_map = {name: f"p[{i}]" for i, name in enumerate(param_names)}
    _species_map = {name: f"y[{i}]" for i, name in enumerate(species_names)}
    _obs_map = {name: f"obs[{i}]" for i, name in enumerate(obs_names)}
    _func_map = {name: f"func[{i}]" for i, name in enumerate(func_names)}
    tfun_call_by_name = _tfun_call_map(data)

    # ── Functional contributions (GH #76/#171) ──────────────────────────────
    # Reconstructed by the shared builder the sensitivity RHS's bngsim_jac_vec
    # also uses (GH #67); the only difference between the two consumers is where
    # a contribution lands, which is what `_jac_add` supplies.
    # A table function used as a whole function body (``f() tfun(...)``) is
    # evaluated into that function's func[] slot by the recomputation below, so a
    # derivative that keeps the table as a factor reads the slot — no table call in
    # a shard block, which has no ``t`` or user data. Only tables that do not read
    # the state (time- or parameter-indexed; one over a function reads it, issue
    # #965) can appear in a derivative at all.
    table_c = {
        f"tfun_{f['name']}": f"func[{i}]"
        for i, f in enumerate(functions)
        if f["name"] in tfun_call_by_name
        and not _tfun_reads_state(tfun_call_by_name[f["name"]][1])
    }
    groups = _functional_jacobian_groups(core, data, _jac_add, table_c=table_c)
    if groups is None:
        return None
    per_species_groups, per_species_volume_groups, per_observable_groups = groups

    # GH #171: the varvol column groups also read func[] (and the obs[] the func
    # recomputation depends on), so they count toward has_functional / need_func —
    # otherwise func[] would be referenced but never computed for a psvs model
    # whose only Functional terms are per-species (no per-observable block). A
    # per-species term that reads a table's func[] slot (table_c) needs it too.
    has_functional = bool(per_species_groups or per_species_volume_groups or per_observable_groups)
    need_func = bool(per_observable_groups or per_species_volume_groups) or any(
        "func[" in ln for grp in per_species_groups for ln in grp
    )

    # ── Elementary + Michaelis–Menten contribution groups ───────────────────
    # Each reaction's scatter is a balanced ``{ … }`` group, built here (rather
    # than emitted inline) so the same groups feed both the flat splice and the
    # NOINLINE shard wrap below.
    elem_groups: list[list[str]] = []
    for erxn in plan["elementary"]:
        grp: list[str] = []
        g = grp.append
        ksf_parts = [f"p[{int(erxn['rate_param_idx0'])}]"]
        sf = float(erxn["stat_factor"])
        af = float(erxn["amount_factor"])
        if sf != 1.0:
            ksf_parts.append(_jac_c_float(sf))
        # (#170 stage 2) amount_volume_terms is the same product `amount_factor`
        # folded, in the same order, but per-factor — non-empty only when one of the
        # compartment sizes is writable, so every other model still emits the folded
        # literal and its text is unchanged.
        af_c = _amount_factor_c(
            [(int(k), float(v)) for k, v in erxn.get("amount_volume_terms") or []],
            _jac_c_float,
        )
        if af_c is not None:
            ksf_parts.append(af_c)
        elif af != 1.0:
            ksf_parts.append(_jac_c_float(af))
        g(f"    {{ double k_sf = {' * '.join(ksf_parts)};")
        for pr in erxn["reactants"]:
            j = int(pr["species_idx"])
            m_j = int(pr["multiplicity"])
            dv_parts = ["k_sf"]
            if m_j != 1:
                dv_parts.append(str(m_j))
            dv_parts.extend(f"y[{j}]" for _ in range(m_j - 1))
            for oi, om in pr["others"]:
                dv_parts.extend(f"y[{int(oi)}]" for _ in range(int(om)))
            g(f"        {{ double dv = {' * '.join(dv_parts)};")
            affected_csc = pr.get("affected_csc")
            for ai, (row_i, stoich) in enumerate(pr["affected"]):
                csc = int(affected_csc[ai][0]) if is_sparse else None
                g(f"          {_lv(j, int(row_i), csc)} += {_jac_c_float(stoich)} * dv;")
            g("        }")
        g("    }")
        elem_groups.append(grp)

    mm_groups = _mm_jacobian_groups(plan["mm"], _jac_add)
    if mm_groups is None:
        return None

    # ── Tier-1 chunking decision (GH #165) ──────────────────────────────────
    # The whole analytical Jacobian otherwise lands in the single serial *driver*
    # translation unit (it sits outside the RHS NOINLINE blocks), which is the
    # compile wall at genome scale (GH #165). At/above the same reaction-count
    # threshold the RHS chunks at, wrap each contribution group in a NOINLINE
    # shard block so the parallel shard compile (GH #160) splits the Jacobian
    # across cores too. Below the threshold the groups are spliced inline and the
    # emitted Jacobian is byte-identical to the pre-#165 flat one.
    # Order mirrors fill_dense_analytical_jacobian: Elementary, MM, then Functional
    # (species_terms, volume_terms, observable_terms). The varvol column groups sit
    # after per-species so a shared entry (row i, col V_live) — the explicit-factor
    # #172 case, where ∂func/∂V_live and the new column cancel — accumulates in the
    # same order as the interpreted scatter.
    contrib_groups = (
        elem_groups
        + mm_groups
        + per_species_groups
        + per_species_volume_groups
        + per_observable_groups
    )
    chunk = _should_chunk(len(reactions_cd)) and bool(contrib_groups)

    # The shard blocks read y/p (and, for Functional terms, the recomputed
    # obs[]/func[] locals) and write the scatter target (dense jac / sparse
    # jac_data). Detect the obs/func dependency from the emitted bodies —
    # elementary/MM need neither — so the block signature matches exactly what the
    # bodies reference (mirrors the RHS rxn_needs_func detection). A body that
    # reads obs[i]/func[i] guarantees the driver computes that array (it is only
    # emitted for Functional terms, and only then does obs[/func[ appear).
    out_param = "jac_data" if is_sparse else "jac"
    contrib_text = "\n".join("\n".join(grp) for grp in contrib_groups)
    _blk_sig = ["const double* y", "const double* p"]
    _blk_args = ["y", "p"]
    if "obs[" in contrib_text:
        _blk_sig.append("const double* obs")
        _blk_args.append("obs")
    if "func[" in contrib_text:
        _blk_sig.append("const double* func")
        _blk_args.append("func")
    _blk_sig.append(f"double* {out_param}")
    _blk_args.append(out_param)

    jac_block_defs: list[str] = []
    jac_call_lines: list[str] = []
    jac_block_protos: list[str] = []
    if chunk:
        jac_block_defs, jac_call_lines, jac_block_protos = _emit_chunked_blocks(
            contrib_groups,
            fn_prefix=("jac_sparse_blk" if is_sparse else "jac_blk"),
            signature_params=", ".join(_blk_sig),
            call_args=", ".join(_blk_args),
            block_size=_chunk_block_size(),
        )

    # The obs[]/func[] recomputation the Functional derivatives read is itself a
    # large basic block; shard it too (GH #165) so it does not become the driver
    # wall. Flat below the chunk threshold (byte-identical).
    _jac_obs_lines = (
        _emit_observable_lines(observables, av_factor, av_param)
        if (has_functional and observables)
        else []
    )
    _jac_obs_sig, _jac_obs_args = _obs_blk_sig(_jac_obs_lines)
    jac_obs_in, jac_obs_fs = (
        _shard_value_lines(
            _jac_obs_lines,
            chunk=chunk,
            fn_prefix="jac_obs_blk",
            signature_params=_jac_obs_sig,
            call_args=_jac_obs_args,
        )
        if _jac_obs_lines
        else ([], [])
    )
    # A function that reads rate_of__X has no live dx/dt here: its value is
    # read off X's rate laws, the ones the terms above differentiated (issue
    # #1124, item 7). Where they cannot be written out, decline rather than emit
    # the token as an undeclared C name.
    jac_functions = _functions_with_rates_written_out(data) if (need_func and functions) else []
    if jac_functions is None:
        return None
    jac_func_in, jac_func_fs = (
        _shard_value_lines(
            _emit_function_lines(
                jac_functions, tfun_call_by_name, _param_map, _species_map, _obs_map, _func_map
            ),
            chunk=chunk,
            fn_prefix="jac_func_blk",
            signature_params=_FUNC_BLK_SIG,
            call_args=_FUNC_BLK_ARGS,
            preamble=_FUNC_BLK_PREAMBLE,
        )
        if (need_func and functions)
        else ([], [])
    )

    # ── Assemble the function body ──────────────────────────────────────────
    lines: list[str] = []
    _emit = lines.append
    _emit("")

    # Chunked: the NOINLINE contribution blocks live at file scope before the
    # callback, with forward prototypes the driver TU calls. The BNGSIM_NOINLINE
    # macro and the shared typedef / N_* macros come from the RHS source this
    # Jacobian is appended to — chunking is gated on the same reaction count, so a
    # chunked Jacobian always rides a chunked RHS that defined them, and the shard
    # splitter prepends that RHS header to every unit.
    if chunk:
        for ln in (*jac_block_protos, "", *jac_block_defs, *jac_obs_fs, *jac_func_fs):
            _emit(ln)
        _emit("")
    if is_sparse:
        _emit("/* -- Analytical Jacobian, sparse CSC (GH #162) -----------------------")
        _emit("   Fills the nnz-length CSC value array jac_data[data_idx]. C mirror of")
        _emit("   NetworkModel::fill_sparse_analytical_jacobian. Reuses the RHS")
        _emit("   CodegenUserData typedef and the N_SPECIES/N_OBS/N_FUNC macros. */")
        _emit(
            "BNGSIM_EXPORT int bngsim_codegen_jac_sparse(double t, double* y, double* jac_data, "
            "void* user_data) {"
        )
        _emit("    CodegenUserData* data = (CodegenUserData*)user_data;")
        _emit("    double* p = data->param_values;")
        _emit(f"    memset(jac_data, 0, {nnz} * sizeof(double));")
        _emit("    (void)t; (void)p;")
        _emit("")
    else:
        _emit("/* -- Analytical Jacobian (GH #76 Task 4) -----------------------------")
        _emit("   Dense, column-major: jac[j*N_SPECIES + i] = d f_i / d x_j. C mirror of")
        _emit("   NetworkModel::fill_dense_analytical_jacobian. Reuses the RHS")
        _emit("   CodegenUserData typedef and the N_SPECIES/N_OBS/N_FUNC macros. */")
        _emit(
            "BNGSIM_EXPORT int bngsim_codegen_jac(double t, double* y, double* jac, "
            "void* user_data) {"
        )
        _emit("    CodegenUserData* data = (CodegenUserData*)user_data;")
        _emit("    double* p = data->param_values;")
        _emit("    memset(jac, 0, N_SPECIES * N_SPECIES * sizeof(double));")
        _emit("    (void)t; (void)p;")
        _emit("")

    if jac_obs_in:
        _emit("    /* Observables (state-coupled; needed by Functional derivatives) */")
        for ln in jac_obs_in:
            _emit(ln)
        _emit("")
    if jac_func_in:
        _emit("    /* Functions (needed by the per-observable product rule) */")
        for ln in jac_func_in:
            _emit(ln)
        _emit("")

    if chunk:
        # Call the file-scope NOINLINE shard blocks in fill order. The contribution
        # math lives in the blocks (lifted into parallel translation units by
        # compile_rhs); the driver just dispatches.
        _emit("    /* Jacobian contributions (NOINLINE shard blocks, GH #165) */")
        lines.extend(jac_call_lines)
        _emit("")
    else:
        # Flat: splice the contribution groups inline, byte-identical to the
        # pre-#165 Jacobian (every model below the chunk threshold is untouched).
        if elem_groups:
            _emit("    /* Elementary mass-action (closed form) */")
            for grp in elem_groups:
                lines.extend(grp)
            _emit("")
        if mm_groups:
            _emit("    /* Michaelis-Menten (tQSSA) closed form */")
            for grp in mm_groups:
                lines.extend(grp)
            _emit("")
        if per_species_groups:
            _emit("    /* Functional per-species (SBML chain rule) */")
            for grp in per_species_groups:
                lines.extend(grp)
            _emit("")
        if per_species_volume_groups:
            _emit("    /* Functional per-species varvol column (GH #171) */")
            for grp in per_species_volume_groups:
                lines.extend(grp)
            _emit("")
        if per_observable_groups:
            _emit("    /* Functional per-observable (.net product rule) */")
            for grp in per_observable_groups:
                lines.extend(grp)
            _emit("")

    if plan["fixed_rows"]:
        _emit("    /* Fixed (boundary-condition) species rows -> 0 */")
        if is_sparse:
            # Zero every CSC entry whose row is a fixed-species row. row_indices is
            # indexed by data index, so the matching positions ARE the data indices
            # (np.nonzero returns them ascending ⇒ deterministic emit). Mirrors the
            # col-major scan in fill_sparse_analytical_jacobian.
            fixed_set = sorted(int(r) for r in plan["fixed_rows"])
            fixed_arr = np.array(fixed_set, dtype=row_indices.dtype)
            fixed_csc = np.nonzero(np.isin(row_indices, fixed_arr))[0]
            for fixed_i in fixed_csc:
                _emit(f"    jac_data[{int(fixed_i)}] = 0.0;")
        else:
            for row in plan["fixed_rows"]:
                _emit(
                    f"    for (int j = 0; j < N_SPECIES; ++j) jac[j*N_SPECIES + {int(row)}] = 0.0;"
                )
        _emit("")

    # The only return statement this emitter produces, on any branch — and two
    # consumers depend on that. `steady_state.cpp`'s SteadyStateRhs fills are
    # `void` and drop the code, where the `cvode_simulator.cpp` mirrors propagate
    # it; see the return-value section of `include/bngsim/codegen_abi.hpp` for why
    # the split is safe and what has to change first if you add an early
    # `return <nonzero>;` here. `test_emitted_c_has_no_nonzero_return` fails if
    # you do, which is the intended way to find this note.
    _emit("    return 0;")
    _emit("}")
    return "\n".join(lines) + "\n"


# ─── GH #66: analytic ∂f/∂p for Functional rate laws ───────────────────────
#
# A Functional reaction's rate mirrors ``compute_rxn_rate`` (src/model.cpp) and
# the ``rtype == "functional"`` branch of ``generate_rhs_from_model``:
#
#     rate_r = stat_r · func_r(obs, p, t) · [af_r · ∏_j y_j^{m_j}]
#
# with the bracketed species factor present only when ``apply_species_factor``.
# That factor is parameter-free, and an observable is a *fixed* linear
# combination of species (so ∂obs/∂p = 0 at fixed y), which leaves
#
#     ∂f_i/∂p = Σ_r stat_r · netstoich_ir · (∂func_r/∂p) · af_r · ∏R_r
#
# — no product rule and no chain rule through observable groups. That is the very
# shape ``_emit_sens_rhs_body`` already emits for a derived rate constant
# (``(∂p_d/∂primary) × geometry``, #15/#41), so these terms are handed to it
# through the existing ``derived_terms`` channel with ∂func_r/∂p in place of
# ∂p_d/∂primary, and no emitter surgery is needed. What is new is only the
# differentiation below.


# Call heads an inlined rate law may still contain: the ExprTk builtins the
# symbolic core knows how to parse and re-emit. Anything else — a table function
# (``tfun_<table>(…)``), a user function ``_inline_functions`` could not resolve,
# an SBML helper — would parse as an *applied undefined function*, whose
# derivative sympy renders as ``Subs(Derivative(…))``. That is not a symbol the
# free-symbol check below can see, so it is rejected here by name instead, where
# the message can say which call blocked the model. Read from the symbolic core
# rather than re-listed, so the two cannot drift (the #56 lesson).
#
# The rate law is parsed with the closed forms of ExprTk's other calls (``sum``,
# ``avg``, ``mul``, ``log1p``, ``erfc``, ...), so their names are heads too. Left
# out, ``sum(a, b, c)`` declined the model to the difference quotient where
# ``a + b + c`` was differentiated, and that quotient is wrong over a narrow bend
# (issue #1803). ``clamp`` is a bend, a head only where bends are differentiated.
def _exprtk_call_heads() -> frozenset[str]:
    import sympy as sp

    from bngsim._expr_sympy import EXPRTK_TO_SYMPY_FUNC
    from bngsim._jacobian import (
        _ENGINE_SYMPY_FUNCS,
        exprtk_closed_form_bindings,
    )

    closed = frozenset(exprtk_closed_form_bindings(sp)) - {"clamp"}
    return frozenset(EXPRTK_TO_SYMPY_FUNC) | _ENGINE_SYMPY_FUNCS | closed


def _condition_call_heads() -> frozenset[str]:
    return frozenset({"if", "not", "and", "or"})


# ``_pi`` / ``_e`` are ExprTk's math constants, not model parameters (they appear
# in no ``codegen_data()["parameters"]`` entry), so they need their own resolution
# — same pair, same C spellings, as ``differentiate_expression_output_partials``.
# Looked up only *after* the parameter/observable map, so a model that really does
# declare a parameter by one of these names keeps it.
_MATH_CONSTANT_C = {"_pi": "M_PI", "_e": "M_E"}


def _carry_reason_class(inner: str | None, wrapped: str) -> str:
    """Re-tag ``wrapped`` with ``inner``'s reason class, if it has one.

    A decline reason is a plain ``str`` almost everywhere; the one exception,
    :class:`~bngsim._switch_sensitivity.UncompensatedCrossingReason`, is what
    tells :func:`_warn_functional_sens_rhs_refused` that CVODES' difference
    quotient is not a correct fallback either. Every site that adds context to a
    reason has to route through here or it silently downgrades the warning.
    """
    from bngsim._switch_sensitivity import UncompensatedCrossingReason

    if isinstance(inner, UncompensatedCrossingReason):
        # ``type(inner)`` rather than the base class: the verdict has a subclass
        # (:class:`~bngsim._switch_sensitivity.DeclinedAtMovingCrossingReason`)
        # that only differs in the sentence the warning ends with, and rebuilding
        # it as the base would silently downgrade that — the very drift this
        # helper exists to prevent.
        return type(inner)(wrapped)
    return wrapped


def _tag_decline_at_moving_crossing(reason: str, crossings: tuple[str, ...]) -> str:
    """Re-tag *reason* when declining lands the model's own moving crossing on
    CVODES' difference quotient (issue #232).

    ``crossings`` is :func:`~bngsim._switch_sensitivity.model_moving_crossings`'
    answer for the model being declined. A reason that already carries the
    fallback-is-wrong-too verdict is returned untouched — it got there by naming
    the crossing itself, which is the better message of the two.
    """
    from bngsim._switch_sensitivity import (
        DeclinedAtMovingCrossingReason,
        UncompensatedCrossingReason,
    )

    if not crossings or isinstance(reason, UncompensatedCrossingReason):
        return reason
    shown = ", ".join(repr(c) for c in crossings[:4])
    if len(crossings) > 4:
        shown += f", and {len(crossings) - 4} more"
    return DeclinedAtMovingCrossingReason(
        f"{reason}; this model also branches on {shown}, whose crossing time(s) move"
    )


def _warn_functional_sens_rhs_refused(reason: str) -> None:
    """Report that the analytic sensitivity RHS was declined over a Functional
    reaction (GH #66, following the #56 precedent).

    ``CVodeSensInit1`` takes ONE sensitivity-RHS callback for every column, so a
    single undifferentiable rate law has to decline the whole model — there is no
    per-reaction fallback to mix in. Saying so out loud is the point: the
    alternative this avoids is emitting ``∂func/∂p = 0`` for that reaction, which
    reads downstream as a converged gradient of exactly zero. Every decline routes
    through here, so none of them can be the quiet one.

    **The fallback is not always correct, and the message must not say it is.**
    For an underivable rate law or an exhausted derivation budget it is: the
    problem is smooth and the difference quotient answers the same question more
    slowly. For an
    :class:`~bngsim._switch_sensitivity.UncompensatedCrossingReason` it is not —
    the thing being reported is a branch crossing nobody compensates, and the
    difference quotient integrates the variational equation straight through it,
    dropping the very jump the analytic path was declined for. On AMICI's
    ``nested_events`` that is the saltation factor ``f⁺/f⁻``, and every parameter
    column comes back a factor of two low after the crossing (issue #146). This
    warning is the only thing standing between that and a number a caller would
    take at face value.

    Issue #150 supplied that jump for the common case, #355 widened what counts
    as a clock threshold, #381 read an equality as the surface it bounds rather
    than the measure-zero set it is, and #418 solved a clock threshold that is a
    single power of the clock (``time()*time()>=thresh``), so what still reaches
    here is the residue none of them reaches: a comparison inside a call argument,
    a comparison outside an ``if()`` head, or a clock threshold that reduces to
    neither a constant nor a single clock power over the primaries.

    Issue #232 added the second producer of that same verdict, and it is the one
    that made "correct, but slower" dangerous rather than merely imprecise: a
    model can be declined for a reason that has nothing to do with its branch
    conditions and still have one. ``CVodeSensInit1`` takes one callback for
    every column, so the whole model goes onto the difference quotient, crossing
    included. Measured on #232's reproduction — the same window written two ways,
    one of which was being declined over a lexical detail — the fallback returns
    a gradient 53 % wrong at ``rtol=1e-8`` and stops integrating below
    ``rtol=1e-9``, where the analytic path is right to 2e-10 throughout. That is
    :class:`~bngsim._switch_sensitivity.DeclinedAtMovingCrossingReason`, and the
    only thing it changes here is the closing sentence: the missing piece is not
    machinery nobody has written, it is the decline itself.
    """
    # Issue #438: before the warning, not instead of it. The logger is the channel
    # a cache hit cannot reach, so every decline is also written down where the
    # artifact can carry it — see the decline record below.
    _record_sens_decline(reason)
    # Issue #2410: logged here, where the build reaches its verdict, and recorded
    # on no Result from here. A build is made once and run many times, often
    # inside no call that collects; each run on the declined code notes it on its
    # own Result from that record (Simulator._stamp), whichever build it runs.
    say_sens_decline(reason, record=False)


def say_sens_decline(reason: str, *, emit: bool = True, record: bool = True) -> None:
    """Log why the analytic sensitivity RHS was declined, *reason*, in the words
    :func:`_warn_functional_sens_rhs_refused` gives; ``emit=False`` records the
    notice without logging, and ``record=False`` logs it without recording.

    The code says which of the two declines it is (issue #2410). Where the
    difference quotient answers the question more slowly, it is
    ``sens.rhs_difference_quotient``. Where it drops the jump at a crossing whose
    time moves (an :class:`~bngsim._switch_sensitivity.UncompensatedCrossingReason`),
    it is ``sens.crossing_jump_dropped``, whose advice is to check the columns.
    """
    from bngsim._switch_sensitivity import (
        DeclinedAtMovingCrossingReason,
        UncompensatedCrossingReason,
    )

    if isinstance(reason, UncompensatedCrossingReason):
        remedy = (
            "The analytic sensitivity RHS does apply that jump, so removing the decline "
            "named above restores a correct gradient. A time course in a "
            "model with a crossing on the state is refused before it starts."
            if isinstance(reason, DeclinedAtMovingCrossingReason)
            # No machinery compensates this one, and naming an issue here would
            # be a dangling pointer: issue #150 (state comparisons) and issue
            # #355 (clock thresholds by their crossing rather than their
            # spelling) both shipped, and what is left is what neither reaches.
            else (
                "Neither the switch-time jump, which needs a crossing time "
                "known a priori, nor the saltation jump, which needs a "
                "single comparison over state to root on, applies to this condition."
            )
        )
        _notices.log(
            logger,
            "sens.crossing_jump_dropped",
            "Forward sensitivity: %s. The analytic sensitivity RHS is declined for this "
            "model, and CVODES' internal difference quotient — which is used instead — "
            "does NOT recover the missing term: it integrates the variational equation "
            "smoothly through a crossing whose time moves, so wherever that condition "
            "actually crosses during the run, EVERY sensitivity column is wrong there "
            "and after it by the crossing's jump. Validate against a finite difference "
            "of the trajectory before relying on these columns. %s",
            reason,
            remedy,
            emit=emit,
            record=record,
        )
        return
    _notices.log(
        logger,
        "sens.rhs_difference_quotient",
        "Forward sensitivity: %s, so the analytic sensitivity RHS is declined for "
        "this model and CVODES' internal difference quotient is used instead "
        "(correct, but slower. With switches='live' it is correct where every rate law "
        "is continuous in the state along the run, though a column can still be wrong "
        "where a min(), max(), abs() or "
        "clamp() over the state bends a narrow pulse: by a fifth to six-fold, with the "
        "tolerance, at a triangle of width 0.01. Of these, min, max and "
        "abs are left here only in a model whose rate laws hold a condition, or where "
        "one sits in anything but a sum, a product, a whole power, an exp() or another "
        "bend, or in a product with a division or a fractional power of the state or "
        "the clock; clamp likewise, and also where its bounds are not numbers with lo "
        "<= hi. A time course is refused there for the jumps that are found in the rate "
        "laws' text; one written some other way is read across and is not "
        "seen).",
        reason,
        emit=emit,
        record=record,
    )


# ─── The decline record (issue #438) ─────────────────────────────────────────
#
# The warning above is derived once, while source is being generated, and then
# thrown away. Since issue #174 the codegen cache key is STRUCTURAL, so a warm
# cache resolves the ``.so`` without generating any source at all — and a consumer
# listening on the logger therefore hears the decline on the FIRST construction of
# a model and nothing on any construction after it, for the same model on the same
# difference-quotient fallback. The cache is on disk and outlives the process, so
# the run that hears nothing is typically the second run: the one made after the
# first came back empty and somebody went looking.
#
# Silence on the logger consequently means "declined, or served from cache". It can
# support a statement that a model IS on the fallback and never one that it is not.
#
# So the reason is written down beside the artifact it describes, and replayed from
# there on a cache hit. One recorder feeds two channels:
#
#   * a note file — ``rhs_<key>_<hash>.sens.json``, next to the ``.so`` — which is
#     the durable half. It costs one small write on the cold path that is already
#     paying for a ``cc`` invocation, and one small read on the warm path.
#   * the thread-local below, which every ``prepare_*`` entry point hands to the
#     constructing Simulator (:attr:`bngsim.Simulator.sens_rhs_decline_reason`).
#     That is the half a JIT source build needs, since it compiles no ``.so`` and
#     so has no note to write one beside.
#
# The verdict itself is deliberately NOT recorded here. The artifact either exports
# ``bngsim_codegen_sens_rhs`` or it does not, which is true whatever the cache did,
# and reading it back off the artifact is what
# :meth:`bngsim.Simulator._codegen_provides_sens_rhs` already does. Only the reason
# is unrecoverable, so only the reason is persisted.

#: Extension of the note written beside an artifact whose analytic sensitivity RHS
#: was declined. ``bngsim.cache`` reads the name from here rather than spelling it
#: again, for the same reason it reads :data:`_KEY_FIELD_MARKER` from this module: a
#: file this module writes and that one does not recognize would be reported as
#: somebody else's and never swept.
_SENS_DECLINE_NOTE_EXT = ".sens.json"

#: Note format. Bumped only for a change a reader of the old shape would
#: misinterpret; an unrecognized version reads as no note at all, which degrades to
#: exactly the pre-#438 behaviour.
_SENS_DECLINE_NOTE_VERSION = 1

#: The reason's class, by name, because it is the difference between "slower" and
#: "wrong" and a JSON string has no room for a Python type. See
#: :func:`say_sens_decline`, which branches on the same three.
_SENS_DECLINE_PLAIN = "plain"
_SENS_DECLINE_UNCOMPENSATED = "uncompensated_crossing"
_SENS_DECLINE_AT_MOVING_CROSSING = "declined_at_moving_crossing"

#: One reason is written down, not every reason: source generation stops at the
#: first decline (each site returns immediately), so a second one would describe a
#: build that never happened. The cap is on the TEXT, for the note reader's sake —
#: a reason quotes model text (a rate law, a condition), and a model can carry a
#: very long one.
_SENS_DECLINE_MAX_CHARS = 4000

#: Extension of the note written beside an artifact that was built with the
#: output-sensitivity code (issue #1004): which functions it holds a derivative
#: for, and why not for the others. ``bngsim.cache`` reads the name from here, as
#: it does the decline note's.
_OUTPUT_SENS_NOTE_EXT = ".outputs.json"

#: How a Jacobian term record (issue #2354) is named: ``_artifact_stem(prefix +
#: <hash>) + ext``. ``bngsim._jacobian`` writes them; they are spelled here so
#: ``bngsim.cache``, which ``import bngsim`` loads, can tell one from anything else
#: in the directory without importing the derivation's module, which on a model
#: with no functional rate law nothing else needs.
_JAC_TERMS_RECORD_PREFIX = "jac_"
_JAC_TERMS_RECORD_EXT = ".json"

#: Note format. An unrecognized version reads as no note at all, and the map is
#: then worked out from the model, as it was before issue #1004.
_OUTPUT_SENS_NOTE_VERSION = 1

#: The artifact :func:`compile_rhs` last installed on this thread, as against one
#: it found installed and handed back (issue #1004).
_compile_installs = threading.local()

#: For the artifacts this process built (issue #1004): ``{artifact path: the mark
#: of the output-sensitivity analysis its code was emitted from}``. A model that
#: still holds that analysis answers for the artifact itself; any other is told
#: by the note. The mark is held weakly: an entry goes when its analysis does.
_output_sens_emitted: dict[str, weakref.ref] = {}


class _EmittedMark:
    """What stands for one output-sensitivity analysis in the registry above."""

    __slots__ = ("__weakref__",)


_sens_declines = threading.local()


def _reset_sens_declines() -> list[str]:
    """Start a fresh decline record for this thread and return it.

    Called at the top of every ``prepare_*`` entry point, alongside
    :func:`_record_codegen_error` and for the same reason: what the caller reads
    back must describe the call it just made and never a stale one. The list is
    returned rather than fetched later so the caller holds the object it will read,
    which is what keeps a nested build (a test that generates source directly)
    from being able to answer for a build it did not do.
    """
    fresh: list[str] = []
    _sens_declines.record = fresh
    return fresh


def _record_sens_decline(reason: str) -> None:
    """Add *reason* to this thread's decline record, if one has been started."""
    record = getattr(_sens_declines, "record", None)
    if record is not None:
        record.append(reason)


def _sens_decline_note_path(so_path: str | os.PathLike[str]) -> Path:
    """The note that belongs to the artifact at *so_path*.

    Addressed by the artifact rather than by the model hash on purpose: whatever
    resolved that path — a fresh compile, the on-disk cache, a second Simulator
    inheriting it off the model — reads the same note.
    """
    return Path(so_path).with_suffix(_SENS_DECLINE_NOTE_EXT)


def _sens_decline_class(reason: str) -> str:
    """Name the reason's class for the note, since JSON has no room for a type.

    The class is what :func:`say_sens_decline` branches on, and it
    is the difference between a fallback that is correct and slower and one that
    answers a different question — so a note that dropped it would persist the
    less important half of the reason.
    """
    from bngsim._switch_sensitivity import (
        DeclinedAtMovingCrossingReason,
        UncompensatedCrossingReason,
    )

    if isinstance(reason, DeclinedAtMovingCrossingReason):
        return _SENS_DECLINE_AT_MOVING_CROSSING
    if isinstance(reason, UncompensatedCrossingReason):
        return _SENS_DECLINE_UNCOMPENSATED
    return _SENS_DECLINE_PLAIN


def _sens_decline_typed(text: str, kind: str) -> str:
    """Rebuild a reason of class *kind* from its persisted text.

    The inverse of :func:`_sens_decline_class`. An unknown class reads as a plain
    reason: a note written by a later bngsim naming a class this one does not have
    still carries a true sentence, and downgrading it is better than dropping it.
    """
    from bngsim._switch_sensitivity import (
        DeclinedAtMovingCrossingReason,
        UncompensatedCrossingReason,
    )

    if kind == _SENS_DECLINE_AT_MOVING_CROSSING:
        return DeclinedAtMovingCrossingReason(text)
    if kind == _SENS_DECLINE_UNCOMPENSATED:
        return UncompensatedCrossingReason(text)
    return text


def write_sens_decline_note(so_path: str | os.PathLike[str], reason: str) -> Path | None:
    """Persist *reason* beside the artifact at *so_path*; return the note's path.

    Best effort, and silent when it fails: a cache directory that is read-only (a
    pre-warmed artifact directory on a cluster, GH #203) or full must not turn a
    successful build into a failed one. What is lost is the reason on a later cache
    hit, which is the pre-#438 behaviour.

    Written to a process-unique name and ``os.replace``d into place, the way
    :func:`compile_rhs` installs the artifact itself, so a reader never sees a
    half-written note — concurrent workers racing to build the same model write
    identical bytes, and either one landing whole is the right outcome.
    """
    note = _sens_decline_note_path(so_path)
    token = f"{os.getpid()}_{next(_compile_counter)}"
    tmp = note.with_name(f"{Path(so_path).stem}.{token}{_SENS_DECLINE_NOTE_EXT}")
    payload = {
        "version": _SENS_DECLINE_NOTE_VERSION,
        "class": _sens_decline_class(reason),
        "reason": str(reason)[:_SENS_DECLINE_MAX_CHARS],
    }
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, note)
    except Exception as e:
        # Broad on purpose. The usual failure is an OSError from a read-only or
        # full cache directory, but this whole function is a diagnostic, and no way
        # of failing to record one is worth turning a build that succeeded into a
        # build that reports failure.
        logger.debug("Could not record the sensitivity-RHS decline at %s (%s)", note, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return note


def read_sens_decline_note(so_path: str | os.PathLike[str]) -> str | None:
    """Why the analytic sensitivity RHS was declined for the artifact at *so_path*.

    ``None`` when there is no note to read: the build did not decline, it predates
    issue #438, its note could not be written, or the note is unreadable. All four
    are the same answer to a caller — no opinion — and none of them is evidence
    that the artifact carries the analytic RHS. That question is answered by the
    artifact itself (:meth:`bngsim.Simulator.has_analytic_sens_rhs`), which is why
    a missing note is allowed to be quiet.
    """
    try:
        payload = json.loads(_sens_decline_note_path(so_path).read_text(encoding="utf-8"))
    except Exception:
        # Broad for the same reason the writer is: a missing note raises OSError and
        # a damaged one raises ValueError, but this is read from a published
        # property, and no way of failing to read a diagnostic may break a caller's
        # run. Every failure means the same thing here — no opinion.
        return None
    if not isinstance(payload, dict) or payload.get("version") != _SENS_DECLINE_NOTE_VERSION:
        return None
    text = payload.get("reason")
    if not isinstance(text, str) or not text:
        return None
    return _sens_decline_typed(text, payload.get("class", _SENS_DECLINE_PLAIN))


def _output_sens_note_path(so_path: str | os.PathLike[str]) -> Path:
    """The output-sensitivity note that belongs to the artifact at *so_path*."""
    return Path(so_path).with_suffix(_OUTPUT_SENS_NOTE_EXT)


def _output_sens_note_key(model) -> str:
    """What a model's output-sensitivity analysis is keyed by, as text a note
    can hold (issue #1004).

    An artifact does not fix the analysis of every model that runs it: a table
    function given to a model after load takes the place of the function it is
    named for, in the same compiled code, and that function then has no
    derivative (issue #979). :func:`_output_sens_analysis_key` tells such
    models apart, and a note answers only for a model keyed as its builder
    was.
    """
    core = getattr(model, "_core", model)
    key = _output_sens_analysis_key(core, model if model is not core else None)
    return hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:32]


def write_output_sens_support_note(
    so_path: str | os.PathLike[str], support: dict[str, str | None], key: str | None = None
) -> Path | None:
    """Persist *support*, ``{function: why it has no output sensitivity, or
    None}``, beside the artifact at *so_path* (issue #1004); return the note's
    path. *key* is the builder's :func:`_output_sens_note_key`.

    The map is of the analysis the artifact's output-sensitivity code was
    emitted from. That analysis runs under a wall-clock budget, so it is not a
    function of the model alone: a build that the budget cut holds a NaN
    sentinel for every function it did not reach. The artifact's cache key does
    not say how far the analysis got, so a later process that is handed this
    artifact has to be told, and cannot find out by analysing the model again.

    Best effort and silent when it fails, written to a process-unique name and
    ``os.replace``d into place: as :func:`write_sens_decline_note`, and for its
    reasons. What is lost is the map on a later cache hit, which is then worked
    out from the model as before.
    """
    note = _output_sens_note_path(so_path)
    token = f"{os.getpid()}_{next(_compile_counter)}"
    tmp = note.with_name(f"{Path(so_path).stem}.{token}{_OUTPUT_SENS_NOTE_EXT}")
    payload = {
        "version": _OUTPUT_SENS_NOTE_VERSION,
        "key": key,
        "functions": [[name, reason] for name, reason in support.items()],
    }
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, note)
    except Exception as e:
        # Broad on purpose, as in write_sens_decline_note.
        logger.debug("Could not record the output-sensitivity support at %s (%s)", note, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return note


def read_output_sens_support_note(
    so_path: str | os.PathLike[str],
    function_names: list[str] | None = None,
    key: str | None = None,
) -> dict[str, str | None] | None:
    """The output-sensitivity support map of the artifact at *so_path*, or
    ``None`` where there is no note to read (issue #1004).

    ``None`` for an artifact built before the note existed, one built without
    the output-sensitivity code, a note that could not be written, one that is
    unreadable or of another version, one that does not list exactly
    *function_names*, in order, where they are given, and one whose builder was
    not keyed by *key* (:func:`_output_sens_note_key`), where that is given: the
    caller then works the map out from the model.
    """
    try:
        payload = json.loads(_output_sens_note_path(so_path).read_text(encoding="utf-8"))
    except Exception:
        # Broad for the reason read_sens_decline_note is: no way of failing to
        # read a note may break the run that asked.
        return None
    if not isinstance(payload, dict) or payload.get("version") != _OUTPUT_SENS_NOTE_VERSION:
        return None
    if key is not None and payload.get("key") != key:
        return None
    listed = payload.get("functions")
    if not isinstance(listed, list):
        return None
    support: dict[str, str | None] = {}
    for item in listed:
        if not (isinstance(item, list) and len(item) == 2 and isinstance(item[0], str)):
            return None
        if item[1] is not None and not isinstance(item[1], str):
            return None
        support[item[0]] = item[1]
    if function_names is not None and list(support) != list(function_names):
        return None
    return support


def output_sens_support_of_artifact(
    model, so_path: str | os.PathLike[str], function_names: list[str] | None = None
) -> dict[str, str | None] | None:
    """The output-sensitivity support map of the artifact at *so_path* for
    *model*, or ``None`` where the artifact does not say (issue #1004).

    The model whose analysis the artifact's code was emitted from, in this
    process, and its clones, answer from that analysis, as they did before
    there was a note: what another process writes beside the artifact
    afterwards need not describe the image this process loaded. Any other
    model, one that was handed the artifact from the cache among them, is
    told by the note. ``None`` where there is neither, and the caller
    analyses the model.

    Either answers only for the model as it is keyed now
    (:func:`_output_sens_analysis_key`): one that has been given a table
    function since runs the same artifact, and is analysed for itself. What
    the note of a build keyed otherwise calls unsupported still holds for it:
    the compiled code has no derivative for that function, whoever runs it,
    and the model's own analysis, which may not have been cut where the
    build's was, would call it supported. The two are put together, the
    model's own reason first.
    """
    core = getattr(model, "_core", model)
    key = _output_sens_analysis_key(core, model if model is not core else None)
    mark = _output_sens_emitted.get(str(so_path))
    own = getattr(model, "_output_sens_analysis", None)
    if (
        mark is not None
        and own is not None
        and own[0] == key
        and own[1].get("emitted_mark") is mark() is not None
    ):
        return _support_of_analysis(own[1])
    noted = read_output_sens_support_note(so_path, function_names, _output_sens_note_key(model))
    if noted is not None:
        return noted
    other = read_output_sens_support_note(so_path)
    if other is None or all(reason is None for reason in other.values()):
        return None
    try:
        mine = output_sens_support(model)
    except Exception:  # noqa: BLE001 - the build's reasons hold whatever the model's are
        return other
    return {
        name: reason if reason is not None else other.get(name) for name, reason in mine.items()
    }


def _replay_sens_decline(so_path: str | os.PathLike[str]) -> None:
    """Re-report the decline recorded beside the artifact at *so_path* (issue #438).

    Called on every cache hit, which is where the decline would otherwise be
    silent. It routes through :func:`_warn_functional_sens_rhs_refused` rather than
    logging its own sentence, so a cache hit and a cold build say the same thing in
    the same words — a consumer parsing that line cannot tell them apart, which is
    the point — and so the replayed reason lands in this build's decline record
    exactly as a freshly derived one would.
    """
    reason = read_sens_decline_note(so_path)
    if reason is not None:
        _warn_functional_sens_rhs_refused(reason)


class _FunctionalDfdpScope(NamedTuple):
    """Everything :func:`_functional_rate_law_partials` needs that does not vary
    per reaction — assembled once per model by :func:`_functional_dfdp_terms`.

    ``c_ref`` maps a (keyword-aliased) symbol name to the C intermediate holding
    its value; ``param_of_alias`` is the subset of those symbols that are real
    differentiation variables, i.e. parameters not shadowed by an observable and
    not function-bound.

    ``switch_scope`` is GH #68's gate context: non-``None`` only for a model that
    has a condition to gate *and* whose clock/parameter view could be assembled.
    ``None`` keeps the pre-#68 behaviour — every condition declines the model.

    ``deadline`` is GH #90's build-time derivation bound, shared by every rate law
    of the model (see :func:`_sens_derivation_deadline`); ``None`` is unbounded.

    ``derived_jac_cache`` is GH #99's ``∂p_d/∂primary`` memo, likewise one per
    model, so a derived parameter read by many rate laws is walked once. Pass a
    fresh dict per model — a ``None`` default would be right for a scope built
    per expression, and this one is not.
    """

    func_map: dict[str, str]
    c_ref: dict[str, str]
    param_of_alias: dict[str, str]
    param_idx_by_name: dict[str, int]
    primary_param_names: set[str]
    derived_exprs: dict[str, str]
    switch_scope: SwitchConditionScope | None = None
    deadline: float | None = None
    derived_jac_cache: dict[str, tuple[dict[str, str] | None, str | None]] | None = None
    # (#170 stage 3) ``aliased observable name → {volume_param_idx0: ∂obs/∂V as C}``.
    # Empty unless the model has an amount-valued species whose compartment size
    # is writable — see :func:`_observable_volume_weights`.
    obs_volume_weights: dict[str, dict[int, str]] = {}
    # Issue #1126: whether abs / min / max are differentiated rather than
    # declined. Only in a model whose rate laws hold no condition at all: the
    # crossing gate is what a condition is read through on the analytic path,
    # and a bend that kept such a model on the difference quotient kept it
    # where the #938 refusal reads it. ``B == 0`` over a B that a max() makes
    # from 0 is one the gate takes, and returned dY/dq = 0 for -2.
    bends_analytic: bool = False
    # Issue #2054: the aliases of a held copy's branch slots, over which every
    # rate law is split before it is differentiated (:func:`_slot_cells`). Empty
    # for any other model.
    slots: frozenset[str] = frozenset()


def _bend_under_a_break(expr, moving: set[str]) -> str | None:
    """The first ``abs``, ``min``, ``max`` or ``clamp`` in *expr* that what it is
    written in can break, as text, or ``None`` (issues #1126, #1227).

    A bend is continuous, and so is a sum, a product, a whole positive power,
    an ``exp`` or another bend of it. A division or a fractional power may not
    be: ``e/abs(e)`` is a sign, ``max(e, 0)/e`` a step, ``sqrt(abs(e))`` a cusp
    whose slope is infinite at the bend. So a bend under one, or in a product
    with one of what reads a name in *moving* (the state and the clock), is
    named, and the law is declined as before. ``max(…)/w`` over a parameter is
    not. Nor is any other call trusted (``log(max(e, 0))`` is −∞ at the bend),
    so a bend under one is named too.
    """
    import sympy as sp

    from bngsim._jacobian import _kink_bindings

    def breaks(node) -> bool:
        if not isinstance(node, sp.Pow):
            return False
        e = node.exp
        whole = bool(e.is_Integer and e >= 1)
        return not whole and bool({str(x) for x in node.base.free_symbols} & moving)

    clampval = _kink_bindings(sp)["clampval"]

    def walk(node, safe: bool) -> str | None:
        if isinstance(node, (sp.Abs, sp.Min, sp.Max, clampval)):
            if not safe:
                return str(node)
            return next((w for a in node.args if (w := walk(a, True))), None)
        if isinstance(node, sp.Pow):
            e = node.exp
            whole = bool(e.is_Integer and e >= 1)
            return walk(node.base, safe and whole) or walk(e, False)
        if isinstance(node, sp.Mul):
            inner = safe and not any(breaks(a) for a in node.args)
        elif isinstance(node, (sp.Add, sp.exp)):
            inner = safe
        else:
            inner = False
        return next((w for a in node.args if (w := walk(a, inner))), None)

    return walk(expr, True)


def _clamp_not_known_ordered(expr) -> str | None:
    """The first ``clamp`` in *expr* whose bounds are not numbers with ``lo <=
    hi``, as text, or ``None`` (issue #1227).

    ExprTk's ``clamp(lo, x, hi)`` reads ``x < lo`` first, so where ``lo > hi``
    it is ``lo`` below ``x = lo`` and ``hi`` from there on: a step, not a bend.
    A bend's root carries no jump, so only a clamp whose bounds are known to be
    ordered is differentiated as one; any other declines, as before.
    """
    import sympy as sp

    from bngsim._jacobian import _kink_bindings

    clampval = _kink_bindings(sp)["clampval"]
    for node in sp.preorder_traversal(expr):
        if isinstance(node, clampval):
            lo, _x, hi = node.args
            if not (lo.is_number and hi.is_number and bool(lo <= hi)):
                return f"clamp({lo}, {_x}, {hi})"
    return None


# The most characters of C one rate law's ``∂/∂p`` may hold, all its parameters
# together (issue #2552). Past it the model runs on CVODES' difference quotient.
# The budget does not bound this: unbounded, it gave BIOMD0000000385 14.5 million
# characters for one law, in two functions, and a compile that ran out its 600 s.
# A law's derivatives are not split between compile units, so the limit is on a
# law and not on a model, whose many short ones are. GCC 15 took one to two minutes
# and 4 to 8 GB over half this much of that law, and had not finished twice this in
# 170 s, at 10 GB. The longest law of a BioModels model that derives within the
# default budget is BIOMD0000000373's, at 510,706.
# A count of characters, so a model gets one answer on every machine, and the
# budget does not move it.
_DFDP_TEXT_LIMIT = 1_000_000


def _functional_rate_law_partials(
    rate_expr: str, scope: _FunctionalDfdpScope
) -> tuple[list[tuple[int, str]] | None, str | None]:
    """``∂(rate law)/∂p`` for every parameter it reads, as C source.

    Returns ``([(param_idx, c_expr)], None)`` — possibly empty, which is the
    *success* case for a rate law with no parameter dependence at all — or
    ``(None, reason)`` naming what blocked it. Never returns a partial list: a
    rate law is either fully differentiated or refused (#56). The one exception
    it raises is ``scope.deadline``'s :class:`_DerivationBudgetExceeded` (GH #90),
    which is deliberately not a ``reason``: a reason is memoized per rate-law text
    by the caller, and a wall-clock expiry is a property of the build, not of the
    expression.

    The derivative is taken w.r.t. every parameter symbol surviving inlining,
    *including* a derived (ConstantExpression) one, whose own column is that
    direct partial — mirroring how the Elementary path emits ``case iP`` for a
    ``_rateLaw{N}``. Each derived parameter then contributes
    ``(∂func/∂p_d)·(∂p_d/∂primary)`` to its primaries' columns (#15/#41).
    """
    from bngsim._expr_sympy import _AliasedSymbols, emit_sympy_c, parse_to_sympy
    from bngsim._jacobian import (
        _EMPTY_CALL_RE,
        _IDENT_CALL_RE,
        _TIME_SYM,
        _finish_kinks,
        _finish_zero_bases,
        _inline_functions,
        _prepare_kinks,
        _prepare_zero_bases,
        unemitted_derivative_reason,
        unsupported_expr_construct,
    )

    try:
        import sympy as sp
    except ImportError:
        return None, "sympy is not installed"

    # GH #90: bound the whole build, but check on entry as well as per-parameter —
    # inlining, the construct scan and ``_exprtk_to_sympy`` are themselves
    # unbounded work on a large enough law, so a check only at the ``sp.diff``
    # loop would let a single rate law overshoot arbitrarily.
    _check_derivation_deadline(scope.deadline)

    inlined = _inline_functions(rate_expr, scope.func_map)
    if inlined is None:
        return None, "function references form a cycle or nest deeper than 64 levels"

    # Reject on the *inlined* text so a construct hidden inside a referenced
    # function is caught, not just one written in the rate law itself.
    # A bend (abs, min, max) is differentiated through the kink twins below
    # (issue #1126): its derivative has no delta, so nothing is left to make up.
    reason = unsupported_expr_construct(
        inlined,
        allow_conditions=scope.switch_scope is not None,
        allow_bends=scope.bends_analytic,
    )
    if reason is not None:
        return None, f"uses unsupported construct: {reason}"

    # GH #68: with the conditional class waived above, the ``if()`` survives to
    # sympy, which differentiates the ``Piecewise`` w.r.t. a condition-only
    # parameter to a clean ``0`` — no Dirac delta, so neither ``_is_emittable``
    # nor anything downstream would notice. That ``0`` is the correct in-branch
    # answer only when issue #48 supplies the crossing jump for the rest of it,
    # which it does for a recognized clock threshold and nothing else. Ask the
    # detector's own recognizer, so the gate cannot admit a condition the
    # detector would not compensate.
    if scope.switch_scope is not None:
        from bngsim._switch_sensitivity import uncompensated_condition_reason

        # Its own name, not the `why` the derived-parameter loop below reuses:
        # this one is an UncompensatedCrossingReason, which is what carries "the
        # difference-quotient fallback is wrong too" to the warning (#146).
        crossing_why = uncompensated_condition_reason(inlined, scope.switch_scope)
        if crossing_why is not None:
            return None, crossing_why

    # Strip the two zero-argument forms ``_preprocess_exprtk`` accepts
    # (``time()`` and an observable written as a call, #28) before looking for
    # call heads, so neither is mistaken for an unknown function. ``t()`` is the
    # second kind, not the first (issue #659): `t` is an ordinary model
    # identifier, so the empty-call strip is what handles it.
    probe = _EMPTY_CALL_RE.sub(r"\1", re.sub(r"\btime\s*\(\s*\)", " ", inlined))
    known = _exprtk_call_heads()
    if scope.switch_scope is not None:
        # ``if``, ``and``, ``or`` and ``not`` are recognized heads, just not
        # through _EXPRTK_TO_SYMPY_FUNC: _exprtk_to_sympy rewrites each into a
        # sympy construct before parsing, so none reaches a function lookup.
        # Admitted only alongside the gate above, so a model whose conditions
        # were NOT cleared still reports them as unsupported.
        known = known | _condition_call_heads()
    if scope.bends_analytic:
        # Issue #1227: clamp is a bend, differentiated through its kink twin.
        known = known | {"clamp"}
    stray = sorted({m.group(1) for m in _IDENT_CALL_RE.finditer(probe)} - known)
    if stray:
        return None, "calls unsupported function(s): " + ", ".join(stray)

    sym_expr = parse_to_sympy(
        inlined,
        symbols=_AliasedSymbols(scope.c_ref),
        bends=scope.bends_analytic,
        closed_forms=True,
    )
    if sym_expr is None:
        return None, "could not be parsed for differentiation"

    def resolve_symbol(name: str) -> str | None:
        if name == _TIME_SYM:
            return "t"
        mapped = scope.c_ref.get(name)
        return mapped if mapped is not None else _MATH_CONSTANT_C.get(name)

    # Each set below is asked only about this law's own symbols, so each is
    # built from them, not from the scope's tables: copying c_ref (9,746 names on
    # Froehlich_CellSystems2018) per law cost 1,578 copies a build (issue #2099).
    free = {str(s) for s in sym_expr.free_symbols}
    unknown = {
        s for s in free if s not in scope.c_ref and s != _TIME_SYM and s not in _MATH_CONSTANT_C
    }
    if unknown:
        return None, "references unrecognized symbol(s): " + ", ".join(sorted(unknown))

    if scope.bends_analytic:
        # _bend_under_a_break intersects it with a part's free symbols, every one
        # of which is a symbol of the law (bound or not).
        in_law = {str(s) for s in sym_expr.atoms(sp.Symbol)}
        moving = {a for a in in_law if scope.c_ref.get(a, "").startswith("obs[")} | {_TIME_SYM}
        broken = _bend_under_a_break(sym_expr, moving)
        if broken is not None:
            return None, f"uses unsupported construct: {broken} under a call, division or power"
        crossed = _clamp_not_known_ordered(sym_expr)
        if crossed is not None:
            return None, (
                f"uses unsupported construct: {crossed}, whose bounds are not numbers known "
                "to satisfy lo <= hi; crossed bounds make clamp a step, whose jump a bend "
                "does not carry"
            )

    targets = {a for a in free if a in scope.param_of_alias or a in scope.obs_volume_weights}

    def prepared(expr):
        # Issue #1126: an abs over a differentiation variable differentiates to
        # sign(a)·a', and min / max to the Heaviside _finish_kinks spells as if().
        expr = _prepare_kinks(expr, targets)
        # Issue #541: a power with a zero base — an ``if(c, u, 0)`` raised to a
        # parameter-dependent exponent — differentiates to 0, not to sympy's nan.
        # _prepare_zero_bases asks whether an exponent's symbols are all
        # constants; every one is a symbol of the law as _prepare_kinks left it.
        named = {s.name for s in expr.atoms(sp.Symbol)}
        return _prepare_zero_bases(
            expr,
            targets,
            {a for a in named if a in scope.param_of_alias or a in _MATH_CONSTANT_C},
        )

    # Issue #2054: a held copy's law on each cell of its branch slots, where its
    # conditions are settled, so a parameter that reads only another cell's
    # branch is not there at all: ``∂/∂d2`` of ``((t - if(b, d1, d2))/D)^e`` is
    # 0 on the cell where ``b`` holds, not ``0·∞`` at that cell's onset. Each
    # cell is differentiated on its own and the derivatives joined after, as
    # the comoving cases are: sympy's derivative of the joined law is a
    # Piecewise that joins every two neighbouring cells whose derivatives
    # agree, with the Or of their conditions in conjunctive normal form, which
    # grows exponentially with the cells joined (issue #2047). A law of m15
    # over five slots never came back from it. A law that is one cell, as
    # every law of a model that is not a held copy is, is differentiated as
    # it always was.
    cells = [
        (
            prepared(on_cell),
            sp.And(*[g if held else sp.Not(g) for g, held in zip(guards, truth, strict=True)]),
        )
        for on_cell, guards, truth in _slot_cells(sym_expr, scope.slots, sp)
    ]

    def derivative(alias: str):
        pieces = []
        for on_cell, cond in cells:
            _check_derivation_deadline(scope.deadline)
            pieces.append(
                (_finish_zero_bases(_finish_kinks(sp.diff(on_cell, sp.Symbol(alias)))), cond)
            )
        return _piecewise_over_cells(pieces, sp)

    terms: list[tuple[int, str]] = []
    length = 0
    too_long = (
        f"its ∂f/∂p is longer than {_DFDP_TEXT_LIMIT:,} characters of C, which would take "
        "too much time and memory to compile"
    )

    for a in sorted(a for a in free if a in scope.param_of_alias):
        pname = scope.param_of_alias[a]
        _check_derivation_deadline(scope.deadline)
        deriv = derivative(a)
        if deriv == 0:
            continue
        c_expr = emit_sympy_c(deriv, resolve_symbol)
        if c_expr is None:
            law = _piecewise_over_cells(cells, sp)
            return None, (
                f"the derivative w.r.t. {pname} {unemitted_derivative_reason(deriv, law)}"
            )
        if length + len(c_expr) > _DFDP_TEXT_LIMIT:
            return None, too_long  # before its joined form is looked for
        # Issue #2337: where it can be NaN at a zero state, it is read in its
        # joined form there: ∂/∂Km of k/(1 + Km/Aobs) is k/(0·inf) at A = 0,
        # and ∂/∂k of sqrt(k*Aobs) 0/0, where both are 0.
        if _can_be_indeterminate_at_zero(c_expr):
            joined = _limit_form_c(deriv, resolve_symbol, c_expr)
            if joined is not None:
                c_expr = f"bngsim_nan_to({c_expr}, {joined})"
        terms.append((scope.param_idx_by_name[pname], c_expr))
        length += len(c_expr)
        if length > _DFDP_TEXT_LIMIT:
            return None, too_long

        # #15/#41: a derived (ConstantExpression) parameter is re-derived from its
        # primaries whenever one of them moves, so ∂f/∂primary carries
        # (∂func/∂p_d)·(∂p_d/∂primary) on top of any direct occurrence. A lost
        # chain rule here reads downstream as an exact zero, so a failure declines
        # the model rather than shipping the truncated gradient (#56).
        if pname not in scope.derived_exprs:
            continue
        jac, why = _derived_param_jacobian_checked(
            scope.derived_exprs[pname],
            scope.primary_param_names,
            scope.param_idx_by_name,
            derived_exprs=scope.derived_exprs,
            deadline=scope.deadline,
            cache=scope.derived_jac_cache,
            name=pname,
            include_derived=True,
        )
        if why is not None:
            return None, (
                f"the derived parameter {pname} = {scope.derived_exprs[pname]!r} it "
                f"reads could not be differentiated ({why})"
            )
        for primary_name, dpd_c in (jac or {}).items():
            k = scope.param_idx_by_name.get(primary_name, -1)
            if k >= 0:
                terms.append((k, f"({c_expr}) * ({dpd_c})"))
                length += len(terms[-1][1])
                if length > _DFDP_TEXT_LIMIT:
                    return None, too_long

    # ── (#170 stage 3) the amount-conversion channel of ∂(rate law)/∂V ──────
    #
    # A compartment size reaches this rate law by a road no symbol of it names.
    # An amount-valued species enters an observable by its AMOUNT, so the emitted
    # weight is the compartment size itself (``obs[k] = Σ factor·p[V]·y[j]``) —
    # the volume is the units the law's inputs are quoted in, not a term of the
    # law. ``sp.diff`` w.r.t. the size sees only the explicit occurrences, so
    # without this the column is short by ``Σ_k (∂rate/∂obs_k)·(∂obs_k/∂V)``,
    # which is the same "per-species amount conversion" the Elementary path picks
    # up as its ``∏ V_c^m`` geometry factor. Measured at 14% on a Michaelis–Menten
    # law over an hOSU species at V = 3, and it does not vanish as V → 1.
    #
    # ``obs_volume_weights`` is empty for every model without a writable
    # compartment size holding an amount-valued species — including all of .net —
    # so this loop does not run and the emitted text is unchanged.
    for a in sorted(a for a in free if a in scope.obs_volume_weights):
        _check_derivation_deadline(scope.deadline)
        deriv = derivative(a)
        if deriv == 0:
            continue
        c_expr = emit_sympy_c(deriv, resolve_symbol)
        if c_expr is None:
            return None, (
                f"the derivative w.r.t. the observable {a} — needed for the "
                "compartment-size column, because that observable reads an "
                "amount-valued species whose size is writable — is "
                "not representable in C"
            )
        for k, w_c in sorted(scope.obs_volume_weights[a].items()):
            terms.append((k, f"({c_expr}) * ({w_c})"))
            length += len(terms[-1][1])
            if length > _DFDP_TEXT_LIMIT:
                return None, too_long
    return terms, None


# ─── Comoving sensitivity columns at a moving onset (issue #545) ─────────────
#
# A pulse ``k1·s^(a-1)·(1-s)`` over a window ``s = (t - on)/D`` is continuous for
# ``a > 1``, but ``∂f/∂on`` goes as ``s^(a-2)``: for ``1 < a < 2`` it is infinite at
# the onset and unbounded just past it, while the sensitivity it forces goes as
# ``s^(a-1)``. No polynomial step resolves that forcing, and for ``a`` near 1 most of
# its integral lies within a few ulp of the onset, where a float time cannot even
# place a step boundary. Declining it (a finite value at the onset) was ruled out
# on #545: it removes the failure at the onset and leaves the one just past it.
#
# What is resolvable is a different column. If a crossing moves at ``c = ∂t*/∂p``,
# ``V = S + c·f`` obeys ``V' = J·V + β`` with ``β = ∂f/∂p + c·(∂f/∂t + Σ ∂f/∂clock)``
# — the derivative of ``f`` along a shift of ``p`` together with every clock. A base
# that vanishes at the crossing vanishes there for every ``p``, so the shift leaves
# it unchanged, and the singular terms of ``∂f/∂p`` and ``c·∂f/∂t`` cancel term by
# term. Taken as ``d/dε f(t + c·ε, p + ε)`` they cancel in sympy's own
# simplification, before a power rule runs. ``V`` is then as smooth as the state,
# and ``S = V − c·f`` wherever ``S`` is read. The clock rows of ``V`` stay those of
# ``S`` (zero): their share of ``J·V`` is already inside ``β``.
#
# That share is ``c·∂f/∂clock`` for *every* way a rate reads a clock species, not
# only for a rate law that names one (issue #749): an observable that sums a clock
# with other species shifts by its weight on the clock, and a reaction that
# multiplies its rate by a clock species (mass action with the clock as a
# catalyst, a Functional law's species factor) adds ``c·∂rate/∂clock`` through the
# emitter's own geometry, and a Michaelis-Menten rate whose enzyme or substrate is
# a clock through the closed forms its Jacobian is written from. A model where
# that share cannot be written is given no case at all.
#
# A column integrates in this frame from a crossing whose ``∂t*/∂p`` matches an
# emitted case until the next restart of any kind (the solver owns that); the
# generator's job is the cases. They are read off the singular powers themselves
# (:func:`_singular_power`): for each, ``c = -∂N/∂p ÷ ∂N/∂clock`` over the base's
# numerator ``N``, kept where it does not read the clock. A case is emitted only
# when shifting removes a singular power the plain derivative has, so a model
# without one emits exactly what it did before.
_COMOVING_EPS = "_bngsim_comoving_eps"


class _ComovingPlan(NamedTuple):
    """The comoving columns :func:`_functional_comoving_plan` found for a model.

    ``cases`` is ``[(virtual_index, param_idx, c_expr)]``: the switch index the
    comoving ``∂f/∂p`` is emitted under (past every real parameter), the column's
    parameter, and ``c = ∂t*/∂p`` as C over ``p[]``. ``terms`` maps a Functional
    reaction to ``{virtual_index: C}``, its comoving ``∂func/∂p``; a reaction whose
    law reads no clock, by name or through an observable that sums one, has no
    entry and keeps its plain terms in every case.
    ``clock_species`` are the unit-rate clocks, whose rows a comoving column leaves
    at zero.
    """

    cases: list[tuple[int, int, str]]
    terms: dict[int, dict[int, str]]
    clock_species: tuple[int, ...]
    # The cases with a power that closes at its crossing: a closing edge,
    # `(1-s)^(a-1)` falling to 0 at the end of its window, is approached through
    # its power, and such a column has to be in its frame before the crossing
    # as well (issue #760). Each with the C tests of those powers' exponents,
    # any of which makes its power singular at the run's values, and the C test
    # of whether the case is of no use there: it has no power that opens at its
    # crossing, and every closing one has an exponent of 1 or more. Then the C
    # tests of every power of the case, opening or closing, for an exponent
    # under 1, 0 included: the plain column's forcing is then unbounded at the
    # crossing or is 0·∞ there (issue #958). Every case has an entry.
    approach: tuple[tuple[int, tuple[str, ...], str, tuple[str, ...]], ...] = ()
    # In a held copy (issue #2054): each branch slot that switches a singular
    # power on or off, with C expressions over the time ``t`` and ``p[]``, one
    # for each such power: 0 where it is not singular at the run's values or
    # ``t`` is not its edge, else the side of ``t`` it is on (1 before, 2
    # after, 3 both). A frame removes the powers whose edge moves at its own c;
    # one on the frame's side of the same instant, crossed at another rate, is
    # left in the column.
    slot_powers: tuple[tuple[int, tuple[str, ...]], ...] = ()


def _pow_nodes_in_values(expr, sp):
    """Every power reachable through values — never through a Piecewise condition,
    which is not differentiated."""
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, sp.Piecewise):
            stack.extend(value for value, _cond in node.args)
            continue
        if isinstance(node, sp.Pow):
            yield node
        stack.extend(node.args)


def _singular_power(node, clock_names: set[str], sp, *, derivative: bool = False) -> bool:
    """Whether the power ``node`` can be singular where its base vanishes at a crossing.

    Its base has to read a clock and be able to reach 0. In a rate law its exponent
    is strictly between 0 and 1, or not a number: ``s^e`` is then finite at ``s = 0``
    and its derivative ``e·s^(e-1)`` is not. In a derivative the exponent is negative,
    or not a number. So an onset written as a logistic ``1/(1 + exp(-k·(t - on)))``
    has no singular power (its base is never 0), nor does a Gaussian's
    ``(t - r)^2.0`` or an ``s^1.5``, whose derivatives stay bounded — none of them
    needs a comoving column.
    """
    from bngsim._jacobian import _value_symbol_names

    exponent = node.exp
    if exponent.is_number:
        if exponent.is_real is not True:
            return False
        if derivative:
            if not bool(exponent < 0):
                return False
        elif not (bool(exponent > 0) and bool(exponent < 1)):
            return False
    if not _value_symbol_names(node.base, sp) & clock_names:
        return False
    return _base_can_vanish(node.base, sp)


# By base: a plan asks about the same few bases once per cell, parameter and shift,
# which without this was a third of SIR_v4's plan.
_BASE_CAN_VANISH_CACHE: dict = {}
_BASE_CAN_VANISH_CACHE_MAX = 4096


def _base_can_vanish(base, sp) -> bool:
    """False when ``base`` is provably nonzero for every real clock, parameter and
    state (``1 + exp(...)``, ``t^2 + 1``); True when it may reach 0."""
    answer = _BASE_CAN_VANISH_CACHE.get(base)
    if answer is None:
        numerator = sp.numer(sp.together(base))
        real = {symbol: sp.Dummy(real=True) for symbol in numerator.free_symbols}
        answer = numerator.xreplace(real).is_zero is not False
        if len(_BASE_CAN_VANISH_CACHE) >= _BASE_CAN_VANISH_CACHE_MAX:
            _BASE_CAN_VANISH_CACHE.clear()
        _BASE_CAN_VANISH_CACHE[base] = answer
    return answer


def _piecewise_value_leaves(expr, sp) -> list:
    """The values of a top-level ``Piecewise``, recursively, or ``[expr]``. Never
    folds: ``piecewise_fold`` simplifies every condition it combines, which on a
    year chain is most of the cost of a build (issue #545)."""
    if isinstance(expr, sp.Piecewise):
        return [leaf for value, _cond in expr.args for leaf in _piecewise_value_leaves(value, sp)]
    return [expr]


#: The most cells a law is split into over the branch slots it reads
#: (:func:`_slot_cells`); a law that needs more is left whole.
_MAX_SLOT_CELLS = 64


def _held_slot_aliases(param_of_alias: dict[str, str]) -> frozenset[str]:
    """The aliases of a held copy's branch slots among ``param_of_alias``: the
    parameters that stand for its switches (issue #2054). None in a model that
    is not a held copy."""
    from bngsim._held import SLOT_PREFIX

    return frozenset(
        alias for alias, name in param_of_alias.items() if name.startswith(SLOT_PREFIX)
    )


def _clock_guard_cells(
    expr, clock_names: set[str], sp, slots: AbstractSet[str] = frozenset()
) -> list[tuple]:
    """``[(expr_on_cell, cell_condition)]`` over the clock axis, from
    :func:`bngsim._switch_sensitivity.clock_guard_cells`.

    An onset written through a year selection ``if(t<365, d_2021, if(t<730,
    365+d_2022, …))`` is a plain ``730 + d_2023`` on its cell, where the shift can
    cancel it. Shifting ``d_2023`` inside the unresolved chain moves one branch
    only, and sympy would keep the singular power multiplied by a branch that is
    zero at run time — right in value, and ``inf·0`` at the onset itself.

    ``slots`` names the branch slots of a held copy (issue #2054), which stand
    for the switches on the time and the clocks there: the same chain reads
    ``if(b0, d_2021, if(b1, 365+d_2022, …))``, each ``b`` a parameter the run
    holds between crossings. The law is split over them first
    (:func:`_slot_cells`), so the held copy has the cases the model has.
    """
    from bngsim._switch_sensitivity import clock_guard_cells

    out = []
    for by_slot, slot_guards, slot_truth in _slot_cells(expr, slots, sp):
        for on_cell, guards, truth in clock_guard_cells(by_slot, clock_names, sp):
            cond = sp.And(
                *[
                    rel if held else sp.Not(rel)
                    for rel, held in zip(
                        (*slot_guards, *guards), (*slot_truth, *truth), strict=True
                    )
                ]
            )
            out.append((on_cell, cond))
    return out


def _slot_cells(expr, slots: AbstractSet[str], sp) -> list[tuple]:
    """``[(expr_on_cell, guards, truth)]``: *expr* on each cell of the branch
    slots its conditions read, as :func:`clock_guard_cells` gives it on each cell
    of a clock (issue #2054).

    A guard is a comparison of slots with numbers, a slot read as a truth
    (``if(b, …)``, ``b && c``) among them, as ``b != 0``. The outermost
    condition that holds one is split on first, both ways, and each side is
    split again, so a chain of selections is one cell a branch rather than one
    a combination of its slots. A law that needs more than ``_MAX_SLOT_CELLS``
    cells, or reads no slot in a condition, is its own and only cell."""
    whole = [(expr, (), ())]
    if not slots or not expr.has(sp.Piecewise):
        return whole
    out: list[tuple] = []

    def split(node, guards: tuple, truth: tuple) -> bool:
        guard = _outer_slot_guard(node, slots, sp)
        if guard is None:
            out.append((node, guards, truth))
            return len(out) <= _MAX_SLOT_CELLS
        for held in (True, False):
            # The guard's complement goes with it: ``b == 0`` beside ``b != 0``.
            values = {guard: sp.true if held else sp.false}
            values[guard.negated] = sp.false if held else sp.true
            on = _with_conditions_set(node, values, sp)
            if not split(on, (*guards, guard), (*truth, held)):
                return False
        return True

    return out if split(expr, (), ()) else whole


def _outer_slot_guard(expr, slots: AbstractSet[str], sp):
    """The guard :func:`_slot_cells` splits on next: of those in the conditions
    of the outermost ``Piecewise`` nodes that hold any, the first by ``srepr``;
    ``None`` where no condition reads a slot."""
    level = [expr]
    while level:
        found = set()
        below = []
        for node in level:
            if isinstance(node, sp.Piecewise):
                for value, cond in node.args:
                    found |= _slot_guards_in(cond, slots, sp)
                    below.append(value)
            else:
                below.extend(node.args)
        if found:
            return min(found, key=sp.srepr)
        level = [node for node in below if node.args]
    return None


def _slot_guards_in(cond, slots: AbstractSet[str], sp) -> set:
    """The guards of :func:`_slot_cells` in one condition: each comparison of
    slots with numbers in it, a slot read as a truth among them (``b != 0``)."""
    if isinstance(cond, bool) or cond in (sp.true, sp.false):
        return set()
    if isinstance(cond, sp.core.relational.Relational):
        names = {s.name for s in cond.free_symbols}
        return {cond} if names and names <= set(slots) else set()
    if isinstance(cond, (sp.And, sp.Or, sp.Not, sp.Xor)):
        out = set()
        for arg in cond.args:
            out |= _slot_guards_in(arg, slots, sp)
        return out
    return set()


def _with_conditions_set(expr, values: dict, sp):
    """*expr* with each guard in ``values`` set to its truth in every
    ``Piecewise`` condition, and nowhere else: a slot is a number where the
    arithmetic reads it."""
    memo: dict = {}

    def walk(node):
        if not node.args:
            return node
        done = memo.get(node)
        if done is not None:
            return done
        if isinstance(node, sp.Piecewise):
            out = sp.Piecewise(
                *[(walk(value), cond.xreplace(values)) for value, cond in node.args]
            )
        else:
            out = node.func(*[walk(arg) for arg in node.args])
        memo[node] = out
        return out

    return walk(expr)


def _piecewise_over_cells(pieces: list[tuple], sp):
    """``[(value, condition)]`` over the cells of :func:`_clock_guard_cells` as one
    expression: the value of the first cell whose condition holds, and the last
    cell's value wherever none does.

    Neighbouring cells with the same value are joined here, before sympy sees
    them (issue #2047). ``Piecewise`` joins them as well, but it puts the ``Or`` of
    their conditions into conjunctive normal form, and every condition is an
    ``And`` over all of the law's guards, so that form grows exponentially with
    the number of cells joined. A law of BioModels' MODEL1112110002 whose 93 time
    guards cut it into 94 cells, every one of them 0, never came back from it.

    A run that ends at the last cell becomes the default, as sympy would make it,
    so a law that is one value on every cell is that value. Any other run is one
    piece under the ``Or`` of its cells' conditions, which is the condition sympy
    starts from before rewriting it. Where no two neighbouring cells share a
    value, sympy gets the pieces exactly as before.
    """
    runs: list[tuple] = []
    for value, cond in pieces:
        if runs and runs[-1][0] == value:
            runs[-1][1].append(cond)
        else:
            runs.append((value, [cond]))
    if len(runs) == 1:
        return runs[0][0]
    return sp.Piecewise(
        *[(value, conds[0] if len(conds) == 1 else sp.Or(*conds)) for value, conds in runs[:-1]],
        (runs[-1][0], True),
    )


def _split_shared_scale(expr, clock_names: set[str], sp):
    """Write ``(N/D)^e`` as ``N^e·D^(-e)`` for each singular power whose scale
    ``D`` is a parameter expression that its numerator ``N`` reads too (issue
    #760).

    The closing edge of a window is ``(1 - s)^(a-1)`` with ``s = (t - on)/D``: the
    base is ``(on + D - t)/D``. Its crossing moves with ``D`` at c = 1, and along
    that shift the numerator does not change, but the scale does. Left as one
    power, the derivative along the shift is ``e·base^(e-1)`` times the base's own
    derivative, and the singular power survives in what is emitted. Split, the
    numerator's power has no derivative at all and the scale's is smooth.

    Only where the numerator reads the scale, so a base ``(t - on)/D`` is left as
    it is written.

    Nothing here reads a parameter's value. The source this goes into is cached
    under a key that leaves the values out (see ``compute_model_codegen_hash``),
    so a form chosen by one model's values would be handed to the next model
    with the same structure. The two forms are the same number for a positive
    scale. For a negative one the split form is not a number, and a column that
    enters that frame fails the run, where the unsplit form left it 0.4% off."""
    from bngsim._jacobian import _value_symbol_names

    def walk(node):
        if isinstance(node, sp.Piecewise):
            return sp.Piecewise(*[(walk(value), cond) for value, cond in node.args])
        if not node.args:
            return node
        node = node.func(*[walk(arg) for arg in node.args])
        if not isinstance(node, sp.Pow) or not _singular_power(node, clock_names, sp):
            return node
        numerator, scale = sp.fraction(sp.together(node.base))
        if scale == 1 or _value_symbol_names(scale, sp) & clock_names:
            return node
        if not (scale.free_symbols & numerator.free_symbols):
            return node
        return sp.Pow(numerator, node.exp) * sp.Pow(scale, -node.exp)

    return walk(expr)


def _base_closes(base, clock_names: set[str], sp) -> bool:
    """Whether ``base`` falls toward 0 as a clock it reads advances: the base of
    a power that is live BEFORE its crossing, like ``1 - (t - on)/D`` at the end
    of a window. With every parameter taken as positive, and true where that
    does not settle it.

    Not at the model's parameter values: the source this decides is cached under
    a key that leaves the values out."""
    from bngsim._jacobian import _value_symbol_names

    for clock_name in sorted(_value_symbol_names(base, sp) & clock_names):
        slope = sp.diff(base, sp.Symbol(clock_name))
        if slope == 0:
            continue
        positive = {
            sym: sp.Symbol(sym.name, positive=True)
            for sym in slope.free_symbols
            if sym.name not in clock_names
        }
        if slope.xreplace(positive).is_positive is not True:
            return True
    return False


def _edge_is_not_moved(numerator, d_p, clock, d_clock, sp) -> bool:
    """Whether ``∂N/∂p`` is 0 where the numerator ``N`` is: the parameter is in
    the base and does not move its zero, as ``kk`` in ``(kk·(t - on))^e``. The
    plain column of such a parameter has no unbounded forcing: ``e·N^(e-1)·N_p``
    is ``N^e`` times a number.

    Worked out only for an ``N`` that is linear in the clock, where its zero is
    one expression. False where it is not worked out."""
    if d_clock.has(clock) or numerator.has(sp.Piecewise):
        return False
    try:
        zero = -numerator.subs(clock, 0) / d_clock
        return sp.cancel(d_p.subs(clock, zero)) == 0
    except Exception:  # noqa: BLE001 - not worked out
        return False


def _comoving_coefficients(
    expr, clock_names: set[str], axes, sp, asked: dict | None = None
) -> dict[str, dict]:
    """``{param_alias: {c: exponents}}``: the shifts ``c = ∂t*/∂p`` at which a singular power
    of ``expr`` has its base vanish, read off that base's numerator ``N`` as
    ``-∂N/∂p ÷ ∂N/∂clock``. A value that still reads the clock is not a fixed
    crossing and is dropped, as is 0 (``p`` does not move this base).

    ``axes(names)`` yields ``(inline, aliases, allowed)`` for a numerator that
    reads ``names``: the derived parameters to write out, the columns read off
    the result, and the symbols a shift may be written in. The primaries are one
    axis, with every derived parameter written out.
    A derived parameter is an axis of its own (issue #750): its column holds it
    where it is set, so it stays a symbol there and only what is defined from it
    is written out.

    Cheap on purpose, because most candidates come to nothing: the ratio is only
    ``cancel``-ed, and one still carrying a ``Piecewise`` is dropped rather than
    folded. Once :func:`_clock_guard_cells` has collapsed a year chain, the ratio
    at a real onset is a plain rational — 1 for every onset in the corpus — and a
    ``Piecewise`` left over is a guard the cells did not resolve, where the shift
    could not cancel anyway.

    ``asked``, where given, is filled with whether each parameter moves the
    zero of each power whose numerator reads it (issue #1003):
    ``{param_alias: {power: bool}}``. True for a shift that was kept and for
    one that was dropped; False for a parameter that is in the base and does
    not move its zero."""
    from bngsim._jacobian import _value_symbol_names

    out: dict[str, dict] = {}
    for node in _pow_nodes_in_values(expr, sp):
        if not _singular_power(node, clock_names, sp):
            continue
        # The power's exponent, and which way its base goes: ``close`` for one
        # the crossing is approached through, live before it, and ``open`` for
        # one that starts from 0 there (issue #760).
        way = "close" if _base_closes(node.base, clock_names, sp) else "open"
        power = ((way, node.exp),)
        written = sp.numer(sp.together(node.base))
        for inline, aliases, allowed in axes(_value_symbol_names(written, sp)):
            numerator = written.xreplace(inline) if inline else written
            value_names = _value_symbol_names(numerator, sp)
            for clock_name in sorted(value_names & clock_names):
                clock = sp.Symbol(clock_name)
                d_clock = sp.diff(numerator, clock)
                if d_clock == 0:
                    continue
                for p_alias in sorted(value_names & aliases):
                    moves = {} if asked is None else asked.setdefault(p_alias, {})
                    moves.setdefault(node, False)
                    d_p = sp.diff(numerator, sp.Symbol(p_alias))
                    if d_p == 0:
                        continue
                    for leaf in _piecewise_value_leaves(-d_p / d_clock, sp):
                        if leaf.has(sp.Piecewise):
                            moves[node] = True
                            continue
                        leaf = sp.cancel(leaf)
                        if leaf == 0:
                            continue
                        if (
                            leaf.has(sp.nan, sp.zoo, sp.oo, -sp.oo)
                            or not {s.name for s in leaf.free_symbols} <= allowed
                        ):
                            if not _edge_is_not_moved(numerator, d_p, clock, d_clock, sp):
                                moves[node] = True
                            continue
                        moves[node] = True
                        seen = out.setdefault(p_alias, {})
                        seen[leaf] = seen.get(leaf, ()) + power
    return out


def _shift_spellings(shift, sp) -> list:
    """``shift`` as it is, and with the sign of its numerator and of its
    denominator both changed: ``1/(w - v)`` and ``-1/(v - w)``.

    The two are one shift, and they do not do the same to a law. Where the law
    has ``1/(w - v)`` and the shift is spelled ``-1/(v - w)``, what sympy adds
    up along the shift keeps terms that are nothing times something, and it
    does not always come back from the conditional at all: it rewrites a
    comparison one way and then the other until the recursion limit. On main a
    plan that met that was dropped whole, so a model with an onset
    ``on/(wb - wa)`` had no comoving case in any process (``cancel`` returns
    ``-1/(wa - wb)`` for its shift), and its columns were the plain ones, 0.4%
    off (issue #760's error). For two names sympy's order of generators ties
    on, ``w01`` and ``w1``, ``cancel`` returns either by the hash seed: the
    same model with its cases in one process and without them in the next
    (issue #550).

    So both are tried where the cases are derived, and the one that leaves
    the least is taken.
    """
    numer, denom = shift.as_numer_denom()
    other = sp.Mul(-numer, sp.Pow(-denom, -1))
    return [shift] if other == shift else [shift, other]


def _singular_clock_powers(expr, clock_names: set[str], sp) -> set[tuple[str, str]]:
    """The (base, exponent) of every singular power in the derivative ``expr``.

    Read after the C emitter's rewrites so a removable denominator
    (``x^(a-2)·x`` is ``x^(a-1)``) does not count. Include the base because
    distinct onsets can have the same exponent but move at different rates.
    """
    from bngsim._jacobian import _emitter_rewrites

    try:
        rewritten = _emitter_rewrites(expr)
    except Exception:  # noqa: BLE001 - the emitter would refuse it too
        rewritten = expr
    return {
        (sp.srepr(node.base), sp.srepr(node.exp))
        for node in _pow_nodes_in_values(rewritten, sp)
        if _singular_power(node, clock_names, sp, derivative=True)
    }


def _shift_substitution(p_alias: str, c, clock_weights: dict, derived_shift: dict, sp):
    """``(ε, substitution)`` for the shift ``(clock + c·ε, p + ε,
    p_d + (∂p_d/∂p)·ε)``: see :func:`_comoving_shifted_partial`."""
    eps = sp.Symbol(_COMOVING_EPS)
    sub = {}
    if c != 0:
        for name, weight in clock_weights.items():
            sub[sp.Symbol(name)] = sp.Symbol(name) + (c if weight == 1 else weight * c) * eps
    sub[sp.Symbol(p_alias)] = sp.Symbol(p_alias) + eps
    for d_sym, d_rate in derived_shift.items():
        sub[d_sym] = d_sym + d_rate * eps
    return eps, sub


def _base_stays(base, eps, sub: dict, written_out: dict | None, sp) -> bool | None:
    """Whether *base* does not move along a shift: its rate ``d base/dε`` is
    nothing. ``None`` where sympy's own sum of ``∂base/∂p`` and
    ``c·∂base/∂clock`` is 0, True where it takes each derived parameter
    written out (``written_out``) and ``cancel`` to see it, False where the
    base moves. A power of a base that moves keeps its singular term in the
    column along that shift."""
    rate = sp.diff(base.subs(sub, simultaneous=True), eps).subs(eps, 0)
    if rate == 0:
        return None
    if written_out:
        rate = rate.xreplace(written_out)
    return sp.cancel(rate) == 0


def _comoving_shifted_partial(
    expr,
    p_alias: str,
    c,
    clock_weights: dict,
    derived_shift: dict,
    constants: set[str],
    sp,
    written_out: dict | None = None,
):
    """``d/dε expr(clock + c·ε, p + ε, p_d + (∂p_d/∂p)·ε)`` at ``ε = 0``.

    ``clock_weights`` is every symbol that moves with the clocks and by how much
    per unit of clock: 1 for time and for a clock's own name, and an observable's
    weight on the clock species it sums (issue #749).

    ``c = 0`` is the plain column (derived parameters still follow ``p``), which is
    what the removed-exponent test compares against. The zero-base twin of issue
    #541 runs over ``ε`` as it runs over a parameter on the plain path.

    A singular power whose base does not move with ``ε`` is left as it is, its
    base not shifted (issue #550). That is the power the shift is for: ``c`` is
    ``-(∂base/∂p)/(∂base/∂clock)``, so ``d base/dε`` is nothing, and with it the
    power's ``e·base^(e-1)·(d base/dε)``. It was left to sympy to see that, as
    it added ``∂base/∂p`` and ``c·∂base/∂clock`` up, which it does where the two
    are spelled alike and not otherwise: not for an onset ``on/(wb - wa)``
    beside the shift ``-1/(wa - wb)`` that ``cancel`` returns for it, for
    ``on/(wb - wa)^2`` beside ``1/(wa^2 - 2·wa·wb + wb^2)``, for
    ``on/(kk·(wb - wa))``, or for ``on/wd`` with ``wd`` a derived parameter
    that the shift has written out. What was left then is a zero times a
    power that is unbounded at the crossing. Here the rate of the base, with
    each derived parameter written out (``written_out``), is put through
    ``cancel`` and asked. A law in which sympy's own sum clears every such
    base is not touched, and has the text it had.
    """
    from bngsim._jacobian import _finish_zero_bases, _prepare_zero_bases

    eps, sub = _shift_substitution(p_alias, c, clock_weights, derived_shift, sp)
    still: dict = {}
    if c != 0:
        clock_names = set(clock_weights)
        seen: set = set()
        for node in _pow_nodes_in_values(expr, sp):
            base = node.base
            if base in seen or not _singular_power(node, clock_names, sp):
                continue
            seen.add(base)
            # None where sympy's own sum has cleared it.
            if _base_stays(base, eps, sub, written_out, sp) is True:
                still[base] = sp.Dummy(f"still_{len(still)}")
    shifted = (expr.xreplace(still) if still else expr).subs(sub, simultaneous=True)
    if still:
        shifted = shifted.xreplace({held: base for base, held in still.items()})
    prepared = _prepare_zero_bases(shifted, {_COMOVING_EPS}, constants | {_COMOVING_EPS})
    return _finish_zero_bases(sp.diff(prepared, eps)).subs(eps, 0)


def _comoving_derived_axes(names: set[str], upstream, inline_map, derived_aliases: dict, allowed):
    """The axes of the derived parameters a numerator reaches (issue #750): each
    kept as a symbol, with what is defined from it written out."""
    return [
        (inline_map(derived_aliases[alias]), {alias}, allowed | {alias})
        for alias in upstream(names)
    ]


def _exponent_over_parameters(exponent, resolve_symbol, emit_c) -> str | None:
    """The exponent as C over ``p[]``, to be asked at the run's parameter
    values, or ``None`` where it cannot be asked and is taken to be under 1. A
    number is under 1 already, or the power would not be here. One that reads
    anything but parameters, a species or what an event assigns, has no value
    in ``p[]``; written out all the same, it named ``obs[]`` in a function that
    has none, and the model did not build."""
    if exponent.is_number:
        return None
    for symbol in exponent.free_symbols:
        ref = resolve_symbol(symbol.name)
        if symbol.name not in _MATH_CONSTANT_C and not (ref or "").startswith("p["):
            return None
    return emit_c(exponent, resolve_symbol)


def _over_parameters(expr, resolve_symbol, emit_c) -> str | None:
    """*expr* as C over ``p[]``, a number included, or ``None`` where it reads
    anything that has no value there."""
    if expr.is_number:
        return emit_c(expr, resolve_symbol)
    return _exponent_over_parameters(expr, resolve_symbol, emit_c)


def _exponent_branches(exponent, sp) -> list | None:
    """*exponent* with each condition in it taken each way, or ``None``
    where that is more than 64 expressions. A chain
    ``if(c1, a1, if(c2, a2, ...))`` is one expression a value."""
    chosen = sorted(exponent.atoms(sp.Piecewise), key=_term_order.srepr)
    if not chosen:
        return [exponent]
    # The outermost: one that is in no other's values.
    inner = {q for pw in chosen for value, _c in pw.args for q in value.atoms(sp.Piecewise)}
    top = next((pw for pw in chosen if pw not in inner), chosen[0])
    out: list = []
    for value, _cond in top.args:
        below = _exponent_branches(exponent.xreplace({top: value}), sp)
        if below is None or len(out) + len(below) > 64:
            return None
        out.extend(below)
    return out


def _exponent_under_one(exponent, over_parameters, sp) -> list[str]:
    """The C tests, any of which says the power is singular at the run's
    values (issue #1003): its exponent is under 1 and is not 0, where the
    power is the constant 1.

    An exponent chosen by a condition, ``if(t < t1, a_1, a_2)``, is asked
    branch by branch, whichever the run is on. ``"1"`` for one that cannot be
    asked: it reads a species or the time, or is a number under 1. Empty
    where no branch can be under 1."""
    whole = over_parameters(exponent)
    if whole is not None or exponent.is_number:
        each: list | None = [exponent]
    else:
        each = _exponent_branches(exponent, sp)
    if each is None:
        return ["1"]
    tests: list[str] = []
    for one in each:
        if one.is_number:
            if one.is_real is True and bool(one < 1) and bool(one != 0):
                tests.append("1")
            continue
        e_c = over_parameters(one)
        tests.append("1" if e_c is None else f"(({e_c}) < 1.0 && ({e_c}) != 0.0)")
    return ["1"] if "1" in tests else list(dict.fromkeys(tests))


def _base_is_zero_at(base, time_and_parameters, sp) -> str:
    """The C test, over the time ``t`` and ``p[]``, of *base* being 0 to
    rounding at ``t`` (issue #1003): the crossing at ``t`` is the power's own
    edge. Asked of the base's numerator against the sum of its terms.
    ``"1"`` where that is not worked out: the base reads a species or an
    observable (a counter clock among them), or is not written out.

    A power that is singular by its shape is not at its edge at every
    crossing a parameter of its base moves. ``(Ca/S)^m`` with
    ``Ca = if(t < t0, Ca0, Ca0 - Ca1·(1 - exp(-alpha·(t - t0))))`` reads
    ``t0``, and at ``t = t0`` its base is ``Ca0/S``, nowhere near 0
    (BIOMD0000000276): the plain column of ``t0`` is right there.

    A numerator that holds a condition is taken each way round, and asked
    against the largest of the sums: against itself alone it would be asked
    whether it is exactly 0, which what rounding leaves of a difference is
    not. One with a single term has no sum to be asked against. A product of
    parameters and the time is 0 only where one of them is, exactly; any
    other single term, ``cos(pi·s/2)``, is not asked."""
    try:
        numerator = sp.numer(sp.together(base))
        whole = time_and_parameters(numerator)
        each = _exponent_branches(numerator, sp)
        if whole is None or each is None:
            return "1"
        scales: list[str] = []
        for value in each:
            terms = sp.Add.make_args(sp.expand(value))
            if len(terms) == 1 and (terms[0].has(sp.Add) or terms[0].atoms(sp.Function)):
                return "1"
            written = [time_and_parameters(term) for term in terms]
            if None in written:
                return "1"
            scales.append(" + ".join(f"fabs({term})" for term in written))
    except Exception:  # noqa: BLE001 - not worked out
        return "1"
    scale = ""
    for one in dict.fromkeys(scales):
        scale = one if not scale else f"fmax({scale}, {one})"
    # Written so that a numerator that is no number counts as 0.
    return f"(!(fabs({whole}) > 1e-9 * ({scale})))"


def _counter_powers(
    reactions,
    frxn_by_idx: dict,
    scope: _FunctionalDfdpScope,
    counter_species: dict[str, frozenset[int]],
) -> tuple[tuple[int, tuple[str, ...]], ...] | None:
    """``((counter species, C tests), ...)`` for each counter clock that a rate
    law has a power of which can be singular, or ``None`` (issue #948).

    Read off the powers themselves and not off the comoving cases: a window
    written in numbers, ``(t - 4)/4``, has no parameter in its base and so no
    case, and its power is as singular. ``counter_species`` is every name that
    moves with a counter species and the species it moves with: the clocks' own
    names, and each observable that sums one, whatever its weight. A counter is
    listed with the tests of the powers that read it, and one that no such
    power reads is not listed at all.

    An exponent is asked at the run's values where it is written in parameters.
    One chosen by a condition, ``if(t < t1, a_1, a_2)``, is asked branch by
    branch: the power is singular if it is with ``a_1`` or with ``a_2``,
    whichever the run is on. An exponent that still cannot be asked (it reads a
    species) is taken to be singular.

    It does not give up: a rate law that cannot be read is taken to hold such
    a power of every counter. What the solver refuses by this is a wrong
    number, and an export that was there or not by how busy the machine was
    would be worse than none. It runs ahead of the plan and its time comes out
    of the plan's budget, so it works out nothing that is not cheap: a gate is
    solved for only where it is linear in the counter (see
    ``gated_at_its_zero``)."""
    import sympy as sp

    from bngsim._expr_sympy import _AliasedSymbols, emit_sympy_c, parse_to_sympy
    from bngsim._jacobian import (
        _inline_functions,
        _value_symbol_names,
    )

    sw = scope.switch_scope
    if sw is None:
        return None
    every = sorted({i for i in sw.clocks.values() if i >= 0})
    names = set(counter_species)
    if not every or not names:
        return None

    def resolve_symbol(name: str) -> str | None:
        mapped = scope.c_ref.get(name)
        return mapped if mapped is not None else _MATH_CONSTANT_C.get(name)

    def gated_at_its_zero(base, law) -> str | None:
        """Where *base* is 0 at a condition *law* has on a counter it reads, as
        a C test over ``p[]``: the pole of ``(1 - s)^(a - 1)`` at the closing
        edge of its own window, and not that of a decay ``(1 + t/tau)^(-a)``,
        whose base is 0 nowhere in the run. ``None`` where it is at none of
        them whatever the values, and ``"1"`` where it is at one whatever the
        values or that is not worked out. A base that is 0 there at some
        values only, ``1 - (t - on)/D`` under ``t < off``, is asked at the
        run's: 0 to rounding against the sum of its terms.

        Worked out only for a condition that is linear in the counter, with
        no selection in it or in the base. Solving a threshold written through
        a year chain cost a model's whole derivation budget (SIR_v4: 50 s, and
        no frame for any column after it), so such a law is taken to gate on
        the base's zero, as is one whose condition reads a state or the
        counter under another name."""
        reads = _value_symbol_names(base, sp) & names
        at: list[str] = []
        # In a fixed order: the tests are written out in the order found, and
        # a set's order goes by the hash seed.
        for rel in sorted(law.atoms(sp.core.relational.Relational), key=_term_order.srepr):
            on = [s for s in rel.free_symbols if s.name in names]
            if len(on) != 1:
                continue
            clock = on[0]
            if clock.name not in reads:
                # The same counter under another name (an observable that
                # sums it) has no one threshold to put into the base.
                if any(counter_species[clock.name] & counter_species[n] for n in reads):
                    return "1"
                continue
            if base.has(sp.Piecewise):
                return "1"
            try:
                # Raises for a gap that is not linear in the counter: no
                # polynomial (a selection on it included), or one of another
                # degree.
                slope, level = sp.Poly(rel.lhs - rel.rhs, clock).all_coeffs()
                onset = base.subs(clock, -level / slope)
                from bngsim._switch_sensitivity import _too_many_branches_to_simplify

                if _too_many_branches_to_simplify(onset):
                    return "1"  # simplify folds every combination of its if()s
                value = sp.simplify(onset)
            except Exception:  # noqa: BLE001 - not worked out
                return "1"
            if value == 0:
                return "1"
            if not _base_can_vanish(value, sp):
                continue
            terms = sp.Add.make_args(sp.expand(value))
            written = [_over_parameters(term, resolve_symbol, emit_sympy_c) for term in terms]
            whole = _over_parameters(value, resolve_symbol, emit_sympy_c)
            if whole is None or None in written:
                return "1"
            scale = " + ".join(f"fabs({term})" for term in written)
            at.append(f"(fabs({whole}) <= 1e-9 * ({scale}))")
        return " || ".join(dict.fromkeys(at)) or None

    def asked(expr) -> list[tuple[frozenset[int], str]]:
        """Each singular power of *expr*: the counters its base reads, and the
        test of its exponent, ``"1"`` where that cannot be asked.

        An exponent between 0 and 1 leaves the power finite where its base
        vanishes and its derivative not. One under 0 is a pole there, and
        counts where the base's zero is an edge the law itself gates on: the
        plain column of a parameter that moves the counter is as wrong across
        an integrable pole on a window's edge (dX/dT0 = -0.8334 for -0.8251 at
        an exponent of -0.01) as across a root. Exactly 0 is the constant 1.
        A number is held to the same rule as an exponent written in
        parameters."""
        from bngsim._jacobian import _value_symbol_names as _reads

        gates: dict = {}

        def under_zero(base) -> str | None:
            # Asked only for an exponent that can be under 0, and once a base.
            if base not in gates:
                gates[base] = gated_at_its_zero(base, expr)
            return gates[base]

        found = []
        for node in _pow_nodes_in_values(expr, sp):
            if not _reads(node.base, sp) & names or not _base_can_vanish(node.base, sp):
                continue
            read = frozenset().union(*(counter_species[n] for n in _reads(node.base, sp) & names))
            # The whole exponent first: one written in parameters alone is
            # evaluated where the run is, conditions and all.
            whole = _exponent_over_parameters(node.exp, resolve_symbol, emit_sympy_c)
            each = (
                [node.exp]
                if whole is not None or node.exp.is_number
                else _exponent_branches(node.exp, sp)
            )
            tests = []
            for exponent in each or ():
                if exponent.is_number:
                    if exponent.is_real is not True:
                        continue
                    if bool(exponent > 0) and bool(exponent < 1):
                        tests.append("1")
                    elif bool(exponent < 0) and under_zero(node.base) is not None:
                        tests.append(f"({under_zero(node.base)})")
                    continue
                e_c = _exponent_over_parameters(exponent, resolve_symbol, emit_sympy_c)
                if e_c is None:
                    tests.append("1")
                elif under_zero(node.base) is None:
                    tests.append(f"(({e_c}) > 0.0 && ({e_c}) < 1.0)")
                elif under_zero(node.base) == "1":
                    tests.append(f"(({e_c}) < 1.0 && ({e_c}) != 0.0)")
                else:
                    root = f"(({e_c}) > 0.0 && ({e_c}) < 1.0)"
                    tests.append(f"({root} || (({e_c}) < 0.0 && ({under_zero(node.base)})))")
            if each is None:
                tests = ["1"]
            if tests:
                always = "1" in tests or "(1)" in tests
                found.append((read, "1" if always else " || ".join(dict.fromkeys(tests))))
        return found

    scope_symbols = _AliasedSymbols(scope.c_ref)
    tests: dict[int, list[str]] = {}
    seen: set[str] = set()
    for rxn_idx, rxn in enumerate(reactions):
        frxn = frxn_by_idx.get(rxn_idx) if rxn["type"] == "functional" else None
        if frxn is None or frxn["rate_expr"] in seen:
            continue
        seen.add(frxn["rate_expr"])
        try:
            inlined = _inline_functions(frxn["rate_expr"], scope.func_map)
            parsed = (
                parse_to_sympy(inlined, symbols=scope_symbols, closed_forms=True)
                if inlined is not None
                else None
            )
        except Exception:  # noqa: BLE001 - a law that is not read
            parsed = None
        if parsed is None:
            for species in every:
                tests.setdefault(species, []).append("1")
            continue
        if not {symbol.name for symbol in parsed.free_symbols} & names:
            continue
        found = asked(parsed)
        for read, test in found:
            for species in sorted(read):
                tests.setdefault(species, []).append(test)
    listed = tuple((species, tuple(dict.fromkeys(tests[species]))) for species in sorted(tests))
    return listed or None


def _functional_comoving_plan(
    reactions,
    frxn_by_idx: dict,
    scope: _FunctionalDfdpScope,
    clock_names: set[str],
    n_params: int,
    observable_clock_weights: dict[str, float] | None = None,
    unshiftable: frozenset[str] = frozenset(),
    edges_out: list | None = None,
) -> _ComovingPlan | None:
    """The comoving cases of a model whose plain ``∂f/∂p`` has already derived
    (see the note above), or ``None`` when it has none. Never declines the model:
    anything that goes wrong here leaves the plain column, which is what the model
    had before issue #545.

    ``edges_out`` is given the parameters that are left without a case they need
    (issue #1003), as ``((param_idx, C tests), ...)``: each moves the edge of a
    singular power, and no case of its own removes that power from its column.
    Its plain column has a forcing that is unbounded at the edge where a test
    holds at the run's values, and the solver refuses it. Appended once, where
    the plan has worked that out, with or without a case; a plan that ends
    before it has (an exception, the budget, a law it does not shift) appends
    nothing, and the caller takes :func:`_edge_parameters_by_name`.

    ``observable_clock_weights`` is ``{aliased observable: weight}`` for every
    observable that sums a clock species without being the clock's own name
    (issue #749). ``unshiftable`` names the ones whose weight has no number: a
    model with a rate law that reads one gets no case."""
    import sympy as sp

    from bngsim._expr_sympy import _AliasedSymbols, emit_sympy_c, parse_to_sympy
    from bngsim._jacobian import (
        _TIME_SYM,
        _DerivationBudgetExceeded,
        _inline_functions,
        _value_symbol_names,
    )

    sw = scope.switch_scope
    if sw is None:
        return None
    clock_species = set(sw.clocks.values())
    clock_names = set(clock_names) | {_TIME_SYM}
    # Every symbol a shift of the clocks moves, and by how much.
    clock_weights: dict[str, object] = dict.fromkeys(clock_names, 1)
    for name, weight in (observable_clock_weights or {}).items():
        if name not in clock_weights:
            clock_weights[name] = int(weight) if weight == int(weight) else sp.Float(weight)

    def resolve_symbol(name: str) -> str | None:
        if name == _TIME_SYM:
            return "t"
        mapped = scope.c_ref.get(name)
        return mapped if mapped is not None else _MATH_CONSTANT_C.get(name)

    alias_of_name = {name: alias for alias, name in scope.param_of_alias.items()}
    param_aliases = set(scope.param_of_alias)
    constants = param_aliases | set(_MATH_CONSTANT_C)
    primary = scope.primary_param_names
    derived_names = set(scope.derived_exprs)

    # Derived parameters as expressions over the primaries, so both the shift
    # coefficient and the shift of a derived parameter a law reads follow the
    # primary through them. ``keep`` names the one derived parameter that stays a
    # symbol: the axis of its own column (issue #750).
    derived_parsed: dict[str, object | None] = {}
    derived_expr: dict[tuple[str, str | None], object | None] = {}
    derived_reads: dict[str, frozenset[str]] = {}
    derived_above: dict[str, frozenset[str]] = {}

    scope_symbols = _AliasedSymbols(scope.c_ref)

    def parse_derived(name: str):
        if name not in derived_parsed:
            text = scope.derived_exprs.get(name, "")
            derived_parsed[name] = (
                parse_to_sympy(text, symbols=scope_symbols, closed_forms=True) if text else None
            )
        return derived_parsed[name]

    def reads(name: str) -> frozenset[str]:
        """The derived parameters ``name`` is written in."""
        if name not in derived_reads:
            parsed = parse_derived(name)
            symbols = () if parsed is None else parsed.free_symbols
            derived_reads[name] = frozenset(
                scope.param_of_alias.get(sym.name, sym.name) for sym in symbols
            ) & frozenset(derived_names)
        return derived_reads[name]

    def above(name: str) -> frozenset[str]:
        """Every derived parameter ``name`` is defined from, through any depth."""
        if name not in derived_above:
            found: set[str] = set()
            stack = list(reads(name))
            while stack:
                one = stack.pop()
                if one not in found:
                    found.add(one)
                    stack.extend(reads(one))
            derived_above[name] = frozenset(found)
        return derived_above[name]

    def inline_derived(name: str, keep: str | None = None, stack: tuple[str, ...] = ()):
        if keep is not None and keep not in above(name):
            keep = None  # nothing `name` is defined from is held: the plain form
        key = (name, keep)
        if key in derived_expr:
            return derived_expr[key]
        if name in stack or len(stack) > 64:
            return None
        parsed = parse_derived(name)
        if parsed is not None:
            sub = {}
            for sym in parsed.free_symbols:
                read = scope.param_of_alias.get(sym.name, sym.name)
                if read in derived_names and read != keep:
                    inner = inline_derived(read, keep, (*stack, name))
                    if inner is None:
                        parsed = None
                        break
                    sub[sym] = inner
            if parsed is not None and sub:
                from bngsim._jacobian import xreplace_within_the_fold_cap

                parsed = xreplace_within_the_fold_cap(parsed, sub)
        derived_expr[key] = parsed
        return parsed

    inline_maps: dict[str | None, dict] = {}

    def inline_map(keep: str | None) -> dict:
        if keep not in inline_maps:
            out = {}
            for name in scope.derived_exprs:
                alias = alias_of_name.get(name)
                if alias is None or name == keep:
                    continue
                inlined = inline_derived(name, keep)
                if inlined is not None:
                    out[sp.Symbol(alias)] = inlined
            inline_maps[keep] = out
        return inline_maps[keep]

    derived_inline = inline_map(None)
    primary_aliases = {a for a in param_aliases if scope.param_of_alias[a] in primary}
    derived_aliases = {alias_of_name[n]: n for n in derived_names if n in alias_of_name}
    allowed = primary_aliases | set(_MATH_CONSTANT_C)

    def upstream(names: set[str]) -> list[str]:
        """The derived parameters a numerator reads, directly or through another."""
        found: set[str] = set()
        for alias in names & set(derived_aliases):
            name = derived_aliases[alias]
            found.add(name)
            found |= above(name)
        return sorted(alias_of_name[n] for n in found if n in alias_of_name)

    parsed_laws: dict[str, object | None] = {}  # rate-law text -> sympy, clock-dependent only
    rxns_of_law: dict[str, list[int]] = {}
    for rxn_idx, rxn in enumerate(reactions):
        if rxn["type"] != "functional":
            continue
        frxn = frxn_by_idx.get(rxn_idx)
        if frxn is None:
            continue
        text = frxn["rate_expr"]
        if text not in parsed_laws:
            _check_derivation_deadline(scope.deadline)
            inlined = _inline_functions(text, scope.func_map)
            parsed = (
                parse_to_sympy(inlined, symbols=scope_symbols, closed_forms=True)
                if inlined is not None
                else None
            )
            if parsed is None:
                return None
            names = {s.name for s in parsed.free_symbols}
            if names & unshiftable:
                return None
            parsed_laws[text] = parsed if names & set(clock_weights) else None
        if parsed_laws[text] is not None:
            rxns_of_law.setdefault(text, []).append(rxn_idx)
    if not rxns_of_law:
        if edges_out is not None:
            edges_out.append(())
        return None
    # Cheap before anything costly: with no singular power in any law, there is no
    # singular term for a case to cancel, and the model has none.
    if not any(
        _singular_power(node, clock_names, sp)
        for text in rxns_of_law
        for node in _pow_nodes_in_values(parsed_laws[text], sp)
    ):
        if edges_out is not None:
            edges_out.append(())
        return None

    def over_parameters(exponent) -> str | None:
        return _exponent_over_parameters(exponent, resolve_symbol, emit_sympy_c)

    def time_and_parameters(expr) -> str | None:
        """*expr* as C over the literal time ``t`` and ``p[]``, or ``None``."""
        for symbol in expr.free_symbols:
            ref = resolve_symbol(symbol.name)
            if symbol.name == _TIME_SYM or symbol.name in _MATH_CONSTANT_C:
                continue
            if not (ref or "").startswith("p["):
                return None
        return emit_sympy_c(expr, resolve_symbol)

    laws: dict[str, list[tuple]] = {
        text: [
            (_split_shared_scale(on_cell, clock_names, sp), cond)
            for on_cell, cond in _clock_guard_cells(
                parsed_laws[text], clock_names, sp, scope.slots
            )
        ]
        for text in rxns_of_law
    }

    # Issue #1003: whether each parameter moves the zero of each singular power
    # whose numerator reads it (see ``_comoving_coefficients``), and the cases
    # that were made: each parameter's shifts, with what each was taken along.
    asked: dict[str, dict] = {}
    made: dict[str, list[tuple]] = {}

    def shifts_of(axes) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for text in rxns_of_law:
            for on_cell, _cond in laws[text]:
                _check_derivation_deadline(scope.deadline)
                for p_alias, cs in _comoving_coefficients(
                    on_cell, clock_names, axes, sp, asked
                ).items():
                    seen = found.setdefault(p_alias, {})
                    for c, powers in cs.items():
                        seen[c] = seen.get(c, ()) + powers
        return found

    cases: list[tuple[int, int, str]] = []
    terms: dict[int, dict[int, str]] = {}
    approach: list[tuple[int, tuple[str, ...], str, tuple[str, ...]]] = []

    def removes_a_power(
        p_alias: str, c, derived_shift, written_out
    ) -> tuple[bool, dict[str, str | None]]:
        """Whether the shift ``c`` removes a singular power from a law's
        ``∂/∂p``, and each law's comoving ``∂/∂p`` under it, as C."""
        eligible = False
        law_c: dict[str, str | None] = {}
        for text in rxns_of_law:
            pieces = []
            for on_cell, cond in laws[text]:
                _check_derivation_deadline(scope.deadline)
                plain = _comoving_shifted_partial(
                    on_cell, p_alias, 0, clock_weights, derived_shift, constants, sp
                )
                moved = _comoving_shifted_partial(
                    on_cell, p_alias, c, clock_weights, derived_shift, constants, sp, written_out
                )
                if _singular_clock_powers(plain, clock_names, sp) - _singular_clock_powers(
                    moved, clock_names, sp
                ):
                    eligible = True
                pieces.append((moved, cond))
            whole = _piecewise_over_cells(pieces, sp)
            law_c[text] = None if whole == 0 else emit_sympy_c(whole, resolve_symbol)
            if whole != 0 and law_c[text] is None:
                return False, law_c
        return eligible, law_c

    def derive(p_alias: str, shifts: dict) -> None:
        """The cases of one parameter, one per shift that removes a singular power."""
        p_name = scope.param_of_alias[p_alias]
        # A primary's column carries each derived parameter's share of the shift.
        # A derived parameter's own column holds it fixed, so only what is defined
        # from it follows.
        if p_name in primary:
            inline = derived_inline
        else:
            inline = {
                d_sym: inlined
                for d_sym, inlined in inline_map(p_name).items()
                if p_name in above(scope.param_of_alias[d_sym.name])
            }
        p_sym = sp.Symbol(p_alias)
        derived_shift = {}
        for d_sym, inlined in inline.items():
            rate = sp.diff(inlined, p_sym)
            if rate != 0:
                derived_shift[d_sym] = rate

        def spelled(shift) -> list:
            return sorted(_shift_spellings(shift, sp), key=_term_order.srepr)

        # In the order of the first of each shift's two spellings: the one the
        # table has is whichever ``cancel`` returned, which can go by the seed.
        for first in sorted(shifts, key=lambda shift: _term_order.srepr(spelled(shift)[0])):
            best = None
            for spelling in spelled(first):
                spelled_c = emit_sympy_c(spelling, resolve_symbol)
                if spelled_c is None:
                    continue
                try:
                    eligible, spelled_law_c = removes_a_power(
                        p_alias, spelling, derived_shift, inline
                    )
                except RecursionError:
                    # sympy did not come back from a conditional under this
                    # spelling (see ``_shift_spellings``). It is no candidate.
                    logger.debug("a shift's spelling sympy cannot carry: %s", spelling)
                    continue
                if not eligible:
                    continue
                # What is left of the law along the shift, as it will be
                # written out: nothing, for a parameter that only moves the
                # window, where the spelling lets sympy see it. The other
                # spelling leaves a zero times every factor, and a factor
                # that is no number there (a split power under a negative
                # scale) makes the column no number.
                left = sum(len(text) for text in spelled_law_c.values() if text is not None)
                if best is None or left < best[0]:
                    best = (left, spelling, spelled_c, spelled_law_c)
            if best is None:
                continue
            _left, c, c_c, law_c = best
            virtual = n_params + len(cases)
            cases.append((virtual, scope.param_idx_by_name[p_name], c_c))
            made.setdefault(p_alias, []).append((c, derived_shift, inline))

            # Whether a power is singular is asked of its exponent when the
            # run asks, at the parameter values of that run. An exponent
            # ``a - 1`` is a case whatever ``a`` is, since it can be set to
            # anything, but at a = 3 nothing is unbounded, and a column in its
            # frame reads back to the tolerance of c·f, not of itself. Below 1
            # the power's derivative is unbounded at a vanishing base, and
            # below 0 the power is too: ``a = 0.9`` is as much a case as
            # ``a = 1.1``. A number is singular already (it is between 0 and 1,
            # or the power would not be here), and so is an exponent the
            # emitter cannot write.
            # A case with nothing but closing powers is of no use where every
            # one of them has an exponent of 1 or more: nothing is unbounded
            # before the crossing, and nothing is left after it. At 0 the power
            # is the constant 1 and the frame is entered at the crossing, as it
            # was before there were cases to enter ahead of.
            # Every power of the case is asked once more, for the run that
            # cannot put the column in its frame (issue #958): with an
            # exponent under 1 the plain column's forcing is unbounded at the
            # crossing. At exactly 0 the power is the constant 1: a closing
            # one then has nothing behind it, and an opening one is 0·∞ on its
            # edge, which the plain column does not survive. Where none
            # fails, the plain column is right.
            tests, bounded, plain_fails = [], [], []
            opens = False
            for way, exponent in shifts[first]:
                e_c = over_parameters(exponent)
                singular = "1" if e_c is None else f"(({e_c}) < 1.0 && ({e_c}) != 0.0)"
                if way != "close":
                    opens = True
                    plain_fails.append("1" if e_c is None else f"(({e_c}) < 1.0)")
                    continue
                plain_fails.append(singular)
                tests.append(singular)
                bounded.append("0" if e_c is None else f"(({e_c}) >= 1.0)")
            idle = "0" if opens or not tests else " && ".join(dict.fromkeys(bounded))
            approach.append(
                (virtual, tuple(dict.fromkeys(tests)), idle, tuple(dict.fromkeys(plain_fails)))
            )
            for text, c_text in law_c.items():
                for rxn_idx in rxns_of_law[text]:
                    slot = terms.setdefault(rxn_idx, {})
                    if c_text is not None:
                        slot[virtual] = c_text

    def by_index(table: dict[str, dict]) -> list[str]:
        return sorted(table, key=lambda a: scope.param_idx_by_name[scope.param_of_alias[a]])

    # The primaries first: exactly the cases the model had before issue #750.
    coefficients = shifts_of(lambda names: [(derived_inline, primary_aliases, allowed)])
    for p_alias in by_index(coefficients):
        derive(p_alias, coefficients[p_alias])
    # Then each derived parameter as an axis of its own (issue #750). There is one
    # per derived parameter a singular base reaches, so on a model with many this
    # is where the derivation budget goes. What it has built when the budget runs
    # out stands: the primaries keep their cases, and a derived column without one
    # is the plain column it was.
    try:
        derived = shifts_of(
            lambda names: _comoving_derived_axes(
                names, upstream, inline_map, derived_aliases, allowed
            )
        )
        for p_alias in by_index(derived):
            derive(p_alias, derived[p_alias])
    except _DerivationBudgetExceeded:
        logger.debug("the derived comoving axes ran out of derivation budget")

    # Issue #1003: every parameter that a singular power's numerator reads, by
    # name, through the derived parameters too. One is left without a case for
    # that power unless the above found that it does not move the power's
    # zero, or one of its cases holds the power's base still along its shift:
    # a case made for another power does not remove this one. So a parameter
    # the above did not reach (the budget ran out among the derived axes, or a
    # derived parameter was not written out) is left without one. A numerator
    # that reads a species or an observable has a zero that any parameter can
    # move, through the state, and is listed for every parameter (-1).
    def primaries_of(name: str) -> set[str]:
        found: set[str] = set()
        for one in {name} | above(name):
            parsed = parse_derived(one)
            for sym in () if parsed is None else parsed.free_symbols:
                read = scope.param_of_alias.get(sym.name, sym.name)
                if read in primary:
                    found.add(read)
        return found

    def has_its_case(base, alias: str) -> bool:
        for shift, moved_with, written_out in made.get(alias, ()):
            eps, along = _shift_substitution(alias, shift, clock_weights, moved_with, sp)
            if _base_stays(base, eps, along, written_out, sp) is not False:
                return True
        return False

    not_state = set(clock_weights) | param_aliases | set(_MATH_CONSTANT_C)
    edges: dict[int, list[str]] = {}
    listed = True
    try:
        for text in sorted(rxns_of_law):
            for on_cell, _cond in laws[text]:
                for node in sorted(set(_pow_nodes_in_values(on_cell, sp)), key=_term_order.srepr):
                    if not _singular_power(node, clock_names, sp):
                        continue
                    under_one = _exponent_under_one(node.exp, over_parameters, sp)
                    if not under_one:
                        continue
                    test = " || ".join(under_one)
                    at_zero = _base_is_zero_at(node.base, time_and_parameters, sp)
                    if at_zero != "1":
                        test = at_zero if test == "1" else f"(({test}) && {at_zero})"
                    in_base = _value_symbol_names(sp.numer(sp.together(node.base)), sp)
                    if in_base - not_state:
                        edges.setdefault(-1, []).append(test)
                    named: set[str] = set()
                    for alias in in_base & param_aliases:
                        name = scope.param_of_alias[alias]
                        named.add(name)
                        if name in derived_names:
                            named |= above(name) | primaries_of(name)
                    for name in sorted(named):
                        alias = alias_of_name.get(name, "")
                        if asked.get(alias, {}).get(node) is False:
                            continue  # in the base, and its zero is where it was
                        if has_its_case(node.base, alias):
                            continue
                        edges.setdefault(scope.param_idx_by_name[name], []).append(test)
    except Exception as exc:  # noqa: BLE001 - the cases stand; the caller lists by name
        logger.debug("the parameters without a case were not worked out: %s", exc)
        listed = False
    if edges_out is not None and listed:
        edges_out.append(tuple((idx, tuple(dict.fromkeys(edges[idx]))) for idx in sorted(edges)))
    if not cases:
        return None
    slot_powers = _slot_powers(
        {text: parsed_laws[text] for text in rxns_of_law},
        scope,
        clock_names,
        over_parameters,
        time_and_parameters,
        sp,
    )
    # A clock-dependent law with no term in a case is a zero comoving ∂func/∂p there,
    # which is different from "keeps its plain terms", so every one of them is listed.
    for rxn_ids in rxns_of_law.values():
        for rxn_idx in rxn_ids:
            terms.setdefault(rxn_idx, {})
    return _ComovingPlan(cases, terms, tuple(sorted(clock_species)), tuple(approach), slot_powers)


def _slot_powers(parsed_laws, scope, clock_names, over_parameters, time_and_parameters, sp):
    """``_ComovingPlan.slot_powers`` (issue #2054): the branch slots of a held
    copy that switch a singular power on or off, each with C expressions over
    the time ``t`` and ``p[]``, one for each such power: 0 where the power is
    not singular at the run's values or the crossing at ``t`` is not its edge,
    and otherwise the side of the crossing the power is on, as bits: 1 before
    it (a closing edge), 2 after it (an opening edge), 3 where that is not
    worked out.

    A slot switches a power where it is read in the condition of a selection
    the power is a value of, at any depth, or in a factor the power is
    multiplied by. The power is on the side of its edge where its base is
    positive, as a fractional power of a negative number is not a number: the
    side the base rises into, or falls into. A power whose base cannot be
    asked at ``t`` (it reads a counter or a state) is taken to be at its edge at
    every crossing of its slots, on both sides. Where this cannot be worked
    out, every slot is taken to switch such a power at every crossing, on both
    sides: what that refuses is a column that would otherwise come back
    wrong."""
    from bngsim._jacobian import _TIME_SYM, _DerivationBudgetExceeded

    slots = frozenset(scope.slots)
    if not slots:
        return ()
    index = {alias: scope.param_idx_by_name[scope.param_of_alias[alias]] for alias in slots}

    def slots_in(expr) -> frozenset:
        return frozenset(s.name for s in getattr(expr, "free_symbols", ())) & slots

    found: dict[int, list[str]] = {}
    try:
        seen: set = set()
        for text in sorted(parsed_laws):
            stack = [(parsed_laws[text], frozenset())]
            while stack:
                node, around = stack.pop()
                if (node, around) in seen or not node.args:
                    continue
                seen.add((node, around))
                _check_derivation_deadline(scope.deadline)
                if isinstance(node, sp.Piecewise):
                    here = around.union(*(slots_in(cond) for _value, cond in node.args))
                    stack.extend((value, here) for value, _cond in node.args)
                    continue
                if isinstance(node, sp.Mul):
                    reads = [slots_in(arg) for arg in node.args]
                    for k, arg in enumerate(node.args):
                        others = frozenset().union(*(r for j, r in enumerate(reads) if j != k))
                        stack.append((arg, around | others))
                    continue
                stack.extend((arg, around) for arg in node.args)
                if not (isinstance(node, sp.Pow) and around):
                    continue
                if not _singular_power(node, clock_names, sp):
                    continue
                under_one = _exponent_under_one(node.exp, over_parameters, sp)
                if not under_one:
                    continue
                test = " || ".join(under_one)
                at_zero = _base_is_zero_at(node.base, time_and_parameters, sp)
                side = "3"
                if at_zero != "1":
                    test = at_zero if test == "1" else f"(({test}) && {at_zero})"
                    # Where the base is 0 at t, its rate there says which side
                    # it is positive on; at a rate of 0, or one not written
                    # out, both.
                    clock = [x for x in node.base.free_symbols if x.name == _TIME_SYM]
                    rising = time_and_parameters(sp.diff(node.base, clock[0])) if clock else None
                    if rising is not None:
                        side = f"(({rising}) > 0.0 ? 2 : ({rising}) < 0.0 ? 1 : 3)"
                each = side if test == "1" else f"(({test}) ? {side} : 0)"
                for alias in around:
                    found.setdefault(index[alias], []).append(each)
    except _DerivationBudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - taken the safe way round
        logger.debug("the slots that switch a singular power were not worked out: %s", exc)
        return tuple((idx, ("3",)) for idx in sorted(set(index.values())))
    return tuple((idx, tuple(dict.fromkeys(found[idx]))) for idx in sorted(found))


def _a_law_has_a_singular_power(frxn_by_idx: dict, scope, clock_names: set[str]) -> bool:
    """Whether a functional rate law has a power that can be singular where a clock, a
    name in *clock_names* or the time, makes its base 0 (:func:`_singular_power`): what a
    comoving case is for. ``True`` for a law that is not read."""
    import sympy as sp

    from bngsim._expr_sympy import _AliasedSymbols, parse_to_sympy
    from bngsim._jacobian import _TIME_SYM, _inline_functions

    clocks = clock_names | {_TIME_SYM}
    symbols = _AliasedSymbols(scope.c_ref)
    for text in {r["rate_expr"] for r in frxn_by_idx.values()}:
        try:
            inlined = _inline_functions(text, scope.func_map)
            parsed = (
                parse_to_sympy(inlined, symbols=symbols, closed_forms=True)
                if inlined is not None
                else None
            )
            if parsed is None or any(
                _singular_power(node, clocks, sp) for node in _pow_nodes_in_values(parsed, sp)
            ):
                return True
        except Exception:  # noqa: BLE001 - a law that is not read
            return True
    return False


def _edge_parameters_by_name(
    reactions, frxn_by_idx: dict, scope: _FunctionalDfdpScope, clock_names: set[str]
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """The parameters without a comoving case in a model whose plan did not
    say (issue #1003): every one that a singular power's numerator reads, by
    name and through the derived parameters, each with the C test of that
    power's exponent being under 1 at the run's values.

    For a plan that ended early: it raised, it ran out of its budget, or it
    met a law it does not shift. The model then has no case at all, and every
    column that needed one is plain. By name, so wider than what the plan
    works out: a parameter that is in a power's base and does not move its
    zero is listed, and a power is taken to be at its edge at every crossing.

    It does not give up either. A law that cannot be read is taken to hold
    such a power for every parameter (listed under -1, as a power whose base
    reads a state is): what the solver refuses by this is a wrong number."""
    import sympy as sp

    from bngsim._expr_sympy import _AliasedSymbols, emit_sympy_c, parse_to_sympy
    from bngsim._jacobian import (
        _TIME_SYM,
        _inline_functions,
        _value_symbol_names,
    )

    clocks = set(clock_names) | {_TIME_SYM}

    def resolve_symbol(name: str) -> str | None:
        if name == _TIME_SYM:
            return "t"
        mapped = scope.c_ref.get(name)
        return mapped if mapped is not None else _MATH_CONSTANT_C.get(name)

    scope_symbols = _AliasedSymbols(scope.c_ref)
    derived_names = set(scope.derived_exprs)
    behind: dict[str, set[str]] = {}

    def reach(name: str) -> set[str]:
        """*name*, and every parameter it is defined from, through any depth."""
        if name not in behind:
            behind[name] = found = {name}
            text = scope.derived_exprs.get(name, "") if name in derived_names else ""
            parsed = (
                parse_to_sympy(text, symbols=scope_symbols, closed_forms=True) if text else None
            )
            for sym in () if parsed is None else parsed.free_symbols:
                read = scope.param_of_alias.get(sym.name, sym.name)
                if read in scope.param_idx_by_name and read not in found:
                    found |= reach(read)
        return behind[name]

    tests: dict[int, list[str]] = {}
    seen: set[str] = set()
    for rxn_idx, rxn in enumerate(reactions):
        frxn = frxn_by_idx.get(rxn_idx) if rxn["type"] == "functional" else None
        if frxn is None or frxn["rate_expr"] in seen:
            continue
        seen.add(frxn["rate_expr"])
        try:
            inlined = _inline_functions(frxn["rate_expr"], scope.func_map)
            parsed = (
                parse_to_sympy(inlined, symbols=scope_symbols, closed_forms=True)
                if inlined is not None
                else None
            )
            if parsed is None:
                raise ValueError("a rate law that is not read")
            if not {symbol.name for symbol in parsed.free_symbols} & clocks:
                continue
            found: list[tuple[str | None, str]] = []
            for node in sorted(set(_pow_nodes_in_values(parsed, sp)), key=_term_order.srepr):
                if not _singular_power(node, clocks, sp):
                    continue
                under_one = _exponent_under_one(
                    node.exp,
                    lambda e: _exponent_over_parameters(e, resolve_symbol, emit_sympy_c),
                    sp,
                )
                if not under_one:
                    continue
                test = " || ".join(under_one)
                reads = _value_symbol_names(sp.numer(sp.together(node.base)), sp)
                # Read in place, not copied per power node (issue #2099).
                if any(
                    r not in clocks and r not in scope.param_of_alias and r not in _MATH_CONSTANT_C
                    for r in reads
                ):
                    found.append((None, test))  # a state: every parameter
                for alias in sorted(a for a in reads if a in scope.param_of_alias):
                    for name in sorted(reach(scope.param_of_alias[alias])):
                        found.append((name, test))
        except Exception:  # noqa: BLE001 - a law that is not read
            found = [(None, "1")]
        for listed, test in found:
            idx = -1 if listed is None else scope.param_idx_by_name[listed]
            tests.setdefault(idx, []).append(test)
    return tuple((idx, tuple(dict.fromkeys(tests[idx]))) for idx in sorted(tests))


def _observable_volume_weights(species, observables, alias) -> dict[str, dict[int, str]]:
    """``∂obs_k/∂V_c`` as C, per (aliased observable name, compartment-size param).

    An amount-valued species contributes ``factor · V_c · y[j]`` to an observable
    (mirrors ``_emit_observable_lines``' ``coef = factor * av_factor[...]``), so
    differentiating w.r.t. that size leaves ``factor · y[j]`` — summed over the
    species of that compartment, in species-index order so the emitted sum
    associates the way the value's does.

    Returns ``{}`` — and therefore costs nothing and changes no emitted text —
    unless the model has an amount-valued species whose compartment size is a
    writable parameter (issue #170 stage 2's ``volume_param_idx0``). That is every
    ``.net`` model, every hOSU=false SBML model, and every model loaded before
    #170.
    """
    _, av_param = _amount_volume_factors(species)
    if not av_param:
        return {}
    out: dict[str, dict[int, str]] = {}
    for o in observables:
        per_vol: dict[int, list[str]] = {}
        for si, factor in o.get("entries", ()):
            k = av_param.get(int(si), -1)
            f = float(factor)
            if k < 0 or f == 0.0:
                continue
            per_vol.setdefault(k, []).append(
                f"y[{int(si)}]" if f == 1.0 else f"{f!r} * y[{int(si)}]"
            )
        if per_vol:
            out[alias(o["name"])] = {
                k: (v[0] if len(v) == 1 else "(" + " + ".join(v) + ")") for k, v in per_vol.items()
            }
    return out


def _functional_dfdp_terms(
    core, data, deadline: float | None = None, comoving_out: list | None = None
) -> tuple[dict[int, list[tuple[int, str]]], str | None]:
    """Differentiate every Functional rate law w.r.t. every parameter it reads.

    Returns ``({reaction_idx: [(param_idx, c_expr_for_∂func/∂p)]}, None)``, or
    ``({}, reason)`` to decline the **whole model** — the ``CVodeSensInit1``
    callback is all-or-nothing, so there is no such thing as declining one
    reaction. A reaction with no parameter dependence at all maps to ``[]``,
    which is a *success* (a genuinely zero ∂f/∂p column), never a decline.

    The rate law is read from ``functional_jacobian_context()`` — the same source
    ``generate_jacobian_from_model`` reconstructs the analytical Jacobian from —
    and flattened by the same helpers:

    * :func:`bngsim._jacobian._inline_functions` resolves nested user functions,
    * :func:`_inline_derived_param_refs` is *not* applied to the rate law; a
      derived parameter stays a symbol so its own column is the direct partial
      (matching how the Elementary path emits ``case iP`` for a ``_rateLaw{N}``),
      and the #15/#41 chain rule to its primaries is added as extra terms via
      :func:`_derived_param_jacobian_checked` — which is also what keeps a
      *nested* derived parameter reachable.

    Every rejection carries a reason naming what blocked it (#56 precedent): the
    ``abs``/``min``/``max``/``floor``/``ceil``/``round`` constructs
    :func:`bngsim._jacobian.unsupported_expr_construct` already rejects for #198
    (reused rather than re-spelled), a condition whose crossing moves with a
    parameter that issue #48 does not compensate (GH #68 — the ``if()`` /
    comparison / logical class is waived by ``allow_conditions`` and re-gated by
    :func:`bngsim._switch_sensitivity.uncompensated_condition_reason`), an
    unresolved call head, a free symbol that is neither observable nor parameter
    nor ``time`` (this is what catches ``rateOf``, whose accessor is an evaluator
    variable and not a model parameter), a derivative sympy cannot render as C,
    and a derived parameter whose own Jacobian was lost.

    ``deadline`` (GH #90) bounds the sympy work: this loop runs one ``sp.diff``
    per (distinct rate law, parameter it reads) pair, the one axis on this path
    that grows super-linearly with model size, so an unbudgeted genome-scale
    Functional model would appear to hang the build rather than decline. Expiry
    declines like any other reason, naming how far it got.
    """
    params = data["parameters"]
    observables = data["observables"]
    functions = data["functions"]
    reactions = data["reactions"]

    from bngsim._jacobian import (
        TimeTables,
        _DerivationBudgetExceeded,
        _short,
        has_condition_construct,
        rateof_rate_laws,
    )

    ctx = core.functional_jacobian_context()
    frxn_by_idx = {int(r["rxn_idx"]): r for r in (ctx.get("functional_reactions") or [])}
    # A rate_of__X a law reads is X's own rate law (issue #1124, item 7).
    func_map = {**rateof_rate_laws(data), **dict(ctx["function_map"])}

    param_idx_by_name = {p["name"]: i for i, p in enumerate(params)}
    primary_param_names = {p["name"] for p in params if p.get("is_const", True)}
    derived_exprs = {
        p["name"]: p.get("expression", "")
        for p in params
        if not p.get("is_const", True) and p.get("expression", "")
    }

    # Python keywords only: every derivative below prints through
    # `sympy_to_c(expr, resolve)`, which resolves each symbol to a C reference and
    # never prints a name, so C reserved words need no alias here (GH #108 — the
    # rule is written out in `_alias_keyword_param`). The wide map is for
    # `sp.ccode` output, which this function never produces; the derived-parameter
    # chain rule it splices in below brings its own, already round-tripped.
    def _alias(n: str) -> str:
        return _alias_keyword_param(n) if n in _PY_KEYWORD_PARAM_NAMES else n

    # Symbol → C, and (separately) symbol → the parameter it is a derivative
    # variable for. Registration order is ``generate_jacobian_from_model``'s:
    # parameters first, observables last so an observable wins a name collision,
    # matching the interpreted ExprTk variable binding. A shadowed parameter is
    # dropped from the differentiation set too — otherwise a model with an
    # observable and a parameter of the same name would report ∂f/∂p for a symbol
    # that actually resolves to the observable.
    c_ref: dict[str, str] = {}
    param_of_alias: dict[str, str] = {}
    for i, p in enumerate(params):
        a = _alias(p["name"])
        c_ref[a] = f"p[{i}]"
        param_of_alias[a] = p["name"]
    for j, o in enumerate(observables):
        a = _alias(o["name"])
        c_ref[a] = f"obs[{j}]"
        param_of_alias.pop(a, None)
    # A function-bound synthetic parameter (the ``betaI`` a .net rate law names)
    # holds no independent value — ``_inline_functions`` replaces the token with
    # the function body, so it is never a differentiation variable.
    for f in functions:
        param_of_alias.pop(_alias(f["name"]), None)

    # GH #68: a condition-bearing rate law is emittable only behind the
    # switch-time detector's own clock-threshold recognizer. Building that view
    # costs two RHS probes and a pass over the parameter table, so skip it
    # entirely for the condition-free majority (GH #67's population), where the
    # construct pre-scan rejects a condition before this could matter. Scanned
    # over the reaction rate expressions as well as the function bodies: for a
    # ``.net`` model the rate expression *is* one of the bodies, but the check
    # should not depend on that. A model whose scope cannot be assembled keeps
    # the pre-#68 behaviour — conditions decline it.
    switch_scope = None
    conditional_text = list(func_map.values()) + [
        str(r.get("rate_expr", "")) for r in frxn_by_idx.values()
    ]
    has_conditions = any(has_condition_construct(body) for body in conditional_text)
    if has_conditions:
        from bngsim._switch_sensitivity import switch_condition_scope

        try:
            switch_scope = switch_condition_scope(core, ctx)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("switch-condition scope unavailable (%s); conditions decline", exc)

    # A long table on the time has no derivative by a parameter: the laws read it by its
    # name, from func[].
    tables = TimeTables(func_map)
    whole_frxn_by_idx = frxn_by_idx
    frxn_by_idx = {
        i: {**r, "rate_expr": tables.law(r["rate_expr"])} for i, r in frxn_by_idx.items()
    }
    c_ref.update(
        {
            _alias(f["name"]): f"func[{i}]"
            for i, f in enumerate(functions)
            if f["name"] in tables.names
        }
    )
    scope = _FunctionalDfdpScope(
        func_map=tables.func_map,
        c_ref=c_ref,
        param_of_alias=param_of_alias,
        param_idx_by_name=param_idx_by_name,
        primary_param_names=primary_param_names,
        derived_exprs=derived_exprs,
        switch_scope=switch_scope,
        deadline=deadline,
        derived_jac_cache={},
        # (#170 stage 3) The compartment size an observable's amount conversion
        # hides. Empty ⇒ the derivative loop that reads it never runs.
        obs_volume_weights=_observable_volume_weights(data["species"], observables, _alias),
        bends_analytic=not has_conditions,
        slots=_held_slot_aliases(param_of_alias),
    )

    # A rule-generated network reuses one rate-law expression across many
    # reactions; the sympy differentiation is the expensive step, so memoize on
    # the expression text (the only per-reaction input the differentiation reads).
    cache: dict[str, tuple[list[tuple[int, str]] | None, str | None]] = {}
    out: dict[int, list[tuple[int, str]]] = {}

    # (#232) Which of the model's branch conditions cross at a time that moves —
    # the fact that decides whether the difference quotient this decline falls
    # back to is a correct answer or a wrong one. Resolved on the first decline
    # rather than up front: it rebuilds the switch scope and re-scans every
    # condition-bearing body, and the overwhelming majority of models never
    # decline at all.
    moving: list[tuple[str, ...]] = []  # empty until resolved; then one entry

    def _moving_crossings() -> tuple[str, ...]:
        if not moving:
            from bngsim._switch_sensitivity import model_moving_crossings

            try:
                moving.append(model_moving_crossings(core, ctx))
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("moving-crossing scan unavailable (%s)", exc)
                moving.append(())
        return moving[0]

    def _decline(reason: str) -> tuple[dict[int, list[tuple[int, str]]], str]:
        reason = _tag_decline_at_moving_crossing(reason, _moving_crossings())
        _warn_functional_sens_rhs_refused(reason)
        return {}, reason

    for rxn_idx, rxn in enumerate(reactions):
        rtype = rxn["type"]
        if rtype == "elementary":
            continue
        label = f"reaction {rxn_idx + 1} ({rxn['function_name']})"
        if rtype == "mm":
            # Michaelis–Menten is closed form and handled by _mm_dfdp_terms, which
            # the caller runs over the whole model at once (it has to cross-check
            # the analytical Jacobian plan entry by entry).
            continue
        if rtype != "functional":
            return _decline(
                f"{label} has rate-law type {rtype!r}, which has no analytic ∂f/∂p yet"
            )
        frxn = frxn_by_idx.get(rxn_idx)
        if frxn is None:
            # functional_jacobian_context() skips a reaction whose function name
            # resolves to no expression — there is nothing to differentiate.
            return _decline(f"{label} has no resolvable rate-law expression")
        # GH #160: a cross-compartment reaction used to decline the whole model
        # here, because the ∂f/∂p scatter had no form for the per-row compartment
        # divide. It has one now — the same ``row_divisor`` the RHS and the J·v
        # reconstruction already apply — so ∂func/∂p is derived like any other
        # rate law and the divide happens where the row lands, not here.
        rate_expr = frxn["rate_expr"]
        hit = cache.get(rate_expr)
        if hit is None:
            try:
                hit = _functional_rate_law_partials(rate_expr, scope)
            except _DerivationBudgetExceeded:
                # GH #90. The deadline is checked on entry to the differentiation
                # as well as per-parameter, so this doubles as the between-laws
                # check — and it costs nothing on a cache hit, which is what a
                # rule-generated network is almost entirely made of.
                return _decline(
                    _sens_budget_decline_reason(
                        len(data["species"]),
                        f"after {len(cache)} distinct rate law(s), at {label}",
                    )
                )
            cache[rate_expr] = hit
        terms, why = hit
        if terms is None:
            wrapped = (
                # Shortened: a saved decline keeps its first 4,000 characters, which
                # a long law filled before the reason was reached (issue #2552).
                f"the Functional rate law for {label} ({_short(rate_expr)}) could not be "
                f"differentiated — {why or 'unknown reason'}"
            )
            # Adding the reaction's name must not lose *which kind* of reason this
            # is: an f-string over an UncompensatedCrossingReason is a plain str,
            # and the warning would then promise a correct difference-quotient
            # fallback for the one class where the fallback is wrong too (#146).
            return _decline(_carry_reason_class(why, wrapped))
        out[rxn_idx] = terms

    # Issue #545: the comoving columns, for a caller that can emit them. Only a model
    # whose conditions were gated has a clock to shift. Handed back as a thunk rather
    # than derived here, so the caller runs it after every derivation the plain column
    # needs and it can only ever spend the budget those leave.
    if comoving_out is not None and switch_scope is not None:
        clock_names = {_alias(name) for name in switch_scope.clocks}
        # Issue #749: an observable that sums a clock species with others moves with
        # the clock too, by its weight on it. One whose weight is a live compartment
        # size has no number to shift by: a model with a rate law that reads it
        # gets no case.
        clock_species = set(switch_scope.clocks.values())
        av_factor, av_param = _amount_volume_factors(data["species"])
        weights: dict[str, float] = {}
        unshiftable: set[str] = set()
        # Issue #948: every name that moves with a counter species, and which.
        counter_species: dict[str, frozenset[int]] = {
            _alias(name): frozenset({int(idx)})
            for name, idx in switch_scope.clocks.items()
            if int(idx) >= 0
        }
        for o in observables:
            name = _alias(o["name"])
            if name in clock_names:
                continue
            weight = 0.0
            summed: set[int] = set()
            for si, factor in o.get("entries", ()):
                if int(si) not in clock_species:
                    continue
                summed.add(int(si))
                if int(si) in av_param:
                    unshiftable.add(name)
                weight += float(factor) * av_factor.get(int(si), 1.0)
            if weight != 0.0 and name not in unshiftable:
                weights[name] = weight
            if summed and (weight != 0.0 or name in unshiftable):
                counter_species[name] = frozenset(i for i in summed if i >= 0)

        @functools.cache
        def laws_of_the_clock() -> tuple[dict, _FunctionalDfdpScope]:
            # A long table moves with the time, which its name does not say. So a model
            # with a power that is singular at some time, and no other, has the tables'
            # own texts read for its cases.
            moving = clock_names | set(weights) | unshiftable | {_alias(n) for n in tables.names}
            if tables.names and _a_law_has_a_singular_power(frxn_by_idx, scope, moving):
                return whole_frxn_by_idx, scope._replace(func_map=func_map)
            return frxn_by_idx, scope

        def edges_by_name() -> tuple:
            return _edge_parameters_by_name(
                reactions, *laws_of_the_clock(), clock_names | set(weights) | unshiftable
            )

        def comoving(
            counter_powers_out: list, edges_out: list | None = None
        ) -> _ComovingPlan | None:
            # Issue #948: the counters' powers first, and whatever becomes of
            # the plan after them.
            # Issue #1003: the parameters left without a case, from the plan
            # where it worked them out and by name where it did not, whatever
            # ended it or the counters' powers before it.
            worked_out: list = []
            try:
                found = _counter_powers(reactions, frxn_by_idx, scope, counter_species)
                if found is not None:
                    counter_powers_out.append(found)
                return _functional_comoving_plan(
                    reactions,
                    *laws_of_the_clock(),
                    clock_names,
                    len(params),
                    weights,
                    frozenset(unshiftable),
                    worked_out,
                )
            finally:
                if edges_out is not None:
                    edges_out.append(worked_out[0] if worked_out else edges_by_name())

        comoving_out.append(comoving)
        comoving_out.append(edges_by_name)
    return out, None


def _jacv_add(col: int, row: int, value_c: str, prefix: str) -> str:
    """``_functional_jacobian_groups`` scatter that fuses the matvec (GH #67).

    The analytical Jacobian writes ``∂f_row/∂x_col`` into a matrix element; the
    sensitivity RHS only ever needs that element multiplied by ``v[col]`` and
    summed into ``Jv_out[row]``. Both indices are known at emit time, so the fusion
    is a left-hand-side rewrite: no ``n×n`` scratch buffer inside the CVODES
    callback (267 KiB on the widest Functional corpus model), no per-column memset
    of it, O(nnz) work instead of O(n²), and no ``CodegenSensUserData`` widening.
    Never declines — every entry has a home in a dense vector.
    """
    return f"{prefix}Jv_out[{row}] += ({value_c}) * v[{col}];"


_JACV_SCATTER_LINE = re.compile(r"^(\s*)Jv_out\[(\d+)\] \+= \((.*)\) \* v\[(\d+)\];$")


# A derivative line of a Functional J·v group: ``double d0 = ...;`` (per
# observable) or ``double dj = ...;`` (per species).
_JACV_DERIVATIVE_LINE = re.compile(r"^\s*double d(?:j|\d+) = (.*);$")
_CALL_NAME = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
# The calls through which a derivative is infinite, or NaN, at a state where the
# law it comes from is finite: a root or a power under 1 at 0 (sqrt(A) and A^0.7
# are 0 there, their slopes infinite; a non-integer or symbolic exponent prints
# as pow, an integer one up to 60 as bngsim_ipow), and the log a power with a
# state in its exponent brings in (d/dB A^B = A^B*log(A), 0*-inf at A = 0).
_UNBOUNDED_SLOPE_CALLS = frozenset({"sqrt", "cbrt", "pow", "bngsim_root", "log", "log10", "log1p"})


def _slope_can_be_infinite(derivative_c: str) -> bool:
    """Whether a derivative printed as C can be infinite, or NaN, at a state
    where its law is finite: it calls a root, a ``pow`` or a ``log``. A law
    that divides by a state that reaches 0 is itself infinite or 0/0 there, so
    the plain run fails with it and a division alone does not count:
    Michaelis-Menten laws written as functions keep their text."""
    return any(name in _UNBOUNDED_SLOPE_CALLS for name in _CALL_NAME.findall(derivative_c))


# Issue #2337: a state read in the generated C; the calls that take a root; and
# a pow whose exponent is a number below 1, a root too. A pow to a symbol, as a
# Hill law's, is left out: its derivative is not 0/0 at 0.
_STATE_READ_C = re.compile(r"\b(?:obs|y|func)\[")
_ROOT_CALLS = frozenset({"sqrt", "cbrt", "bngsim_root"})
_NUMBER = re.compile(r"^-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?$")
# The most operations a derivative may have for its joined form to be looked
# for: a bound on together()'s cost, far above the derivatives this is for.
_LIMIT_FORM_MAX_OPS = 400
# The longest derivative, as C, that is looked at: past it a derivative is
# not tested or joined. Measured on the corpus, together() on the longer ones
# that turn out to have no form that helps cost up to 4x a build's time.
_LIMIT_FORM_MAX_CHARS = 400


def _c_operand_after(text: str, i: int) -> str:
    """The operand of C text that starts at *i*, just after a ``/``: a
    parenthesized group, or a name or number with the call or index brackets
    that follow it, either after a sign."""
    n = len(text)
    while i < n and text[i] == " ":
        i += 1
    start = i
    if i < n and text[i] in "+-":
        i += 1
    while i < n and (text[i].isalnum() or text[i] in "_."):
        i += 1
    while i < n and text[i] in "([":
        depth = 0
        while i < n:
            if text[i] in "([":
                depth += 1
            elif text[i] in ")]":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        i += 1
    return text[start:i]


def _has_pow_below_1(text: str) -> bool:
    """Whether C text calls ``pow`` with a number below 1 for its exponent, each
    call's arguments read by their brackets."""
    for m in re.finditer(r"\bpow\(", text):
        depth, i, comma = 0, m.end(), -1
        while i < len(text) and (depth > 0 or text[i] != ")"):
            if text[i] in "([":
                depth += 1
            elif text[i] in ")]":
                depth -= 1
            elif text[i] == "," and depth == 0:
                comma = i
            i += 1
        exponent = text[comma + 1 : i].strip().strip("()") if comma >= 0 else ""
        # sympy prints a rational exponent as a quotient: (A*k)^(3/4)'s
        # derivative holds pow(A*k, 1.0/4.0).
        parts = exponent.split("/")
        if len(parts) <= 2 and all(_NUMBER.match(x.strip()) for x in parts):
            value = float(parts[0]) / (float(parts[1]) if len(parts) == 2 else 1.0)
            if value < 1.0:
                return True
    return False


def _c_divisors(text: str) -> list[str]:
    """The divisor of every ``/`` in C text, nested ones included."""
    return [_c_operand_after(text, i + 1) for i, ch in enumerate(text) if ch == "/"]


_C_READ = re.compile(r"\b(obs|y|func|p)\[(\d+)\]")


def _at_zero_states(c_texts: list[str], at: float = 0.0) -> list[list[float]] | None:
    """Issue #2337: each of *c_texts*, C derivatives, evaluated in IEEE
    arithmetic at each state they read set to 0 alone (to *at*, the others at
    0.8), with parameters and time at ordinary values. One
    list of values per text, at the same points; ``None`` where a text is not
    one this evaluates (a conditional, a call it does not know)."""
    import numpy as np

    names: dict[str, object] = {
        "sqrt": np.sqrt,
        "cbrt": np.cbrt,
        "exp": np.exp,
        "expm1": np.expm1,
        "log": np.log,
        "log10": np.log10,
        "log1p": np.log1p,
        "pow": np.power,
        "bngsim_ipow": lambda x, n: np.power(x, np.float64(n)),
        "fabs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "tanh": np.tanh,
        "atan": np.arctan,
        "t": np.float64(0.7),
    }
    for line in _MATH_CONSTANT_DEFINES:
        if line.startswith("#define "):
            _d, name, value = line.split()
            names[name] = np.float64(value)
    reads = sorted({f"{m.group(1)}_{m.group(2)}" for c in c_texts for m in _C_READ.finditer(c)})
    states = [r for r in reads if not r.startswith("p_")]
    for r in reads:
        if r.startswith("p_"):
            names[r] = np.float64(0.7 + 0.1 * (int(r[2:]) % 7))
    try:
        codes = [compile(_C_READ.sub(r"\1_\2", c), "<derivative>", "eval") for c in c_texts]
    except SyntaxError:
        return None
    # Each state at 0 alone, not all at once: with every state at 0 a fraction
    # of states, bv/(bv + rv), is 0/0 itself, and no form of its derivative is
    # finite there; on MODEL1911130007 looking for one took 4x the build.
    points = []
    for s_ in states:
        point = dict.fromkeys(states, 0.8)
        point[s_] = at
        points.append(point)
    out: list[list[float]] = [[] for _ in c_texts]
    with np.errstate(all="ignore"):
        for point in points:
            scope = {**names, **{k: np.float64(v) for k, v in point.items()}}
            for vals, code in zip(out, codes, strict=True):
                try:
                    vals.append(float(eval(code, {"__builtins__": {}}, scope)))  # noqa: S307
                except Exception:  # noqa: BLE001 - a construct this does not evaluate
                    return None
    return out


def _can_be_indeterminate_at_zero(derivative_c: str) -> bool:
    """Issue #2337: whether a derivative printed as C can be 0/0 or 0·inf (NaN)
    at a zero state where the law it comes from is finite. It divides by
    something that holds a quotient by the state, or a root of the state:
    ``k/(1 + Km/A)`` differentiates to ``k/(1+Km/A)*(Km/A/A)/(1+Km/A)``,
    0·(inf/inf) at A = 0, and ``sqrt(k*A)`` w.r.t. k prints as
    ``A/(2*sqrt(A*k))``, 0/0. A Michaelis-Menten law's derivative divides by
    ``(Km + S)^2`` and is not one, nor is a quotient by a parameter (an
    inhibition's ``1 + I/Ki``. Where the text says it can, it is evaluated
    there (:func:`_at_zero_states`), and it is one where it is NaN: a Hill law
    that ``_rewrite_saturating_ratio`` wrote as ``1/(K^n*(1/S^n) + 1)`` is 0 at
    S = 0, and every Hill model would get a copy of its J·v it never ran."""
    if len(derivative_c) > _LIMIT_FORM_MAX_CHARS:
        return False
    for div in _c_divisors(derivative_c):
        if any(_STATE_READ_C.search(inner) for inner in _c_divisors(div)) or (
            _STATE_READ_C.search(div)
            and (
                any(name in _ROOT_CALLS for name in _CALL_NAME.findall(div))
                or _has_pow_below_1(div)
            )
        ):
            return _nan_with_a_limit_at_zero(derivative_c)
    return False


def _nan_with_a_limit_at_zero(derivative_c: str) -> bool:
    """Issue #2337: whether *derivative_c* is NaN with a state at 0 and tends
    to a number as that state does: its values at 1e-6, 1e-9 and 1e-12 are
    finite and the second step closes at least half the first, whatever the
    scale (c*sqrt(A) closes by 1000^0.5 a step, c + d*A by 1000). A law that is
    not finite at 0 itself, a root of p/S, has a derivative that runs off, and
    log(A) one that steps by the same amount; looking for a joined form of
    those is sympy's time for nothing, and on MODEL1006230010 was 3x the build."""
    at0 = _at_zero_states([derivative_c])
    near = [_at_zero_states([derivative_c], at) for at in (1e-6, 1e-9, 1e-12)]
    if at0 is None or any(v is None for v in near):
        return False
    for i, v in enumerate(at0[0]):
        a, b, c = (n[0][i] for n in near)  # type: ignore[index]
        if v == v or any(x - x != 0.0 for x in (a, b, c)):
            continue
        # Or it is there already, to rounding: 0.7, 0.6999999999999998, 0.7.
        if abs(b - c) <= max(0.5 * abs(a - b), 8 * 2.220446049250313e-16 * max(abs(b), abs(c))):
            return True
    return False


def _short_enough_to_join(rate_expr: str, func_map) -> bool:
    """Issue #2337: whether a rate law, its functions inlined, is short enough
    (:data:`_LIMIT_FORM_MAX_CHARS`) for J·v to differentiate it by sympy a
    second time for joined forms. The native emitters print the derivatives of
    most laws without sympy; the second derivation of three of
    MODEL0406793751's laws took 1.9 s of a build that has a 20 s budget."""
    from bngsim._jacobian import _inline_functions

    inlined = _inline_functions(rate_expr, func_map)
    return inlined is not None and len(inlined) <= _LIMIT_FORM_MAX_CHARS


def _limit_form_c(
    deriv, resolve_symbol, primary_c: str, deadline: float | None = None
) -> str | None:
    """Issue #2337: *deriv*, a sympy derivative whose C (*primary_c*) can be NaN
    at a zero state, with its quotients joined over one denominator, as C; or
    ``None`` where that is no different C text.

    ``sympy.together`` turns ``Km*k/(A**2*(1 + Km/A)**2)`` into ``Km*k/(A +
    Km)**2``: the same function wherever both are finite, and the finite limit
    at A = 0, which the first reads as NaN. It is printed without the
    power-denominator rewrite, which is what turns ``sqrt(A*k)/(2*k)`` into
    ``A/(2*sqrt(A*k))``; the other rewrites stay. ``cancel`` would join them too,
    but expands ``(A + Km)**20``. The C is read only where *primary_c* is NaN,
    so a form that is NaN where *primary_c* is not changes nothing; it is kept
    only where it is finite at a zero state where *primary_c* is NaN. Past
    *deadline* there is none: it is optional, and no budget is spent on it."""
    import sympy as sp

    from bngsim._expr_sympy import emit_sympy_c
    from bngsim._jacobian import (
        _check_deadline,
        _folds_nonfinite,
        _guard_exponent_log_at_zero,
        _is_emittable,
        _normalize_booleans,
        _rewrite_saturating_ratio,
    )

    if _check_deadline(deadline):
        return None
    try:
        if sp.count_ops(deriv) > _LIMIT_FORM_MAX_OPS:
            return None
        joined = _normalize_booleans(sp.together(deriv))
        if not _is_emittable(joined):
            return None
        joined = _normalize_booleans(
            _rewrite_saturating_ratio(_guard_exponent_log_at_zero(joined))
        )
        if _folds_nonfinite(joined):
            return None
    except Exception:  # noqa: BLE001 - no joined form is an answer
        return None
    c = emit_sympy_c(joined, resolve_symbol, rewrites=False)
    if c is None or c == primary_c:
        return None
    # Kept only where it gives a number where the derivative gives NaN: a law
    # that is not finite at 0 itself (a root of p/S) has no form that helps,
    # and each one kept is a line of every build of the model.
    values = _at_zero_states([primary_c, c])
    if values is None or not any(
        p != p and j - j == 0.0 for p, j in zip(values[0], values[1], strict=True)
    ):
        return None
    return c


# Issue #2337: a ∂f/∂p or output-sensitivity term that can be NaN at a zero
# state carries its joined form as ``bngsim_nan_to(primary, joined)``, a mark in
# the term's text that never reaches the compiler: the statement that holds it
# is written by _lazy_joined, which reads the joined form only where the
# primary is NaN. A call would evaluate both on every call (libm calls are
# not dropped, and the MIR JIT inlines nothing), where the run reaches the
# zero state at most a few times.
_NAN_TO_MARK = "bngsim_nan_to("
_JOINED_STATEMENT = re.compile(
    r"^(\s*)([A-Za-z_]\w*(?:\[[^\]]*\])?) (=|\+=|-=) (.*?);(\s*/\*.*\*/)?$"
)


def _pick_nan_to(text: str, which: int) -> str:
    """*text* with each ``bngsim_nan_to(primary, joined)`` mark replaced by its
    primary (*which* 0) or its joined form (1), in parentheses."""
    out: list[str] = []
    i = 0
    while (j := text.find(_NAN_TO_MARK, i)) >= 0:
        out.append(text[i:j])
        k = j + len(_NAN_TO_MARK)
        depth, comma, m = 0, -1, k
        while depth > 0 or text[m] != ")":
            if text[m] in "([":
                depth += 1
            elif text[m] in ")]":
                depth -= 1
            elif text[m] == "," and depth == 0 and comma < 0:
                comma = m
            m += 1
        arg = text[k:comma] if which == 0 else text[comma + 1 : m]
        out.append(f"({_pick_nan_to(arg.strip(), which)})")
        i = m + 1
    out.append(text[i:])
    return "".join(out)


def _lazy_joined(line: str) -> list[str]:
    """Issue #2337: a statement ``lhs op= expr;`` whose *expr* holds a
    ``bngsim_nan_to`` mark, as statements that evaluate *expr* with each
    primary and, only where that is NaN, again with the joined forms. Any
    other line is itself. The second reading takes every mark's joined form,
    those whose primary was finite too, and is taken wherever the statement is
    NaN, from a mark or from any other factor (which leaves it NaN again): a
    joined form equals its primary wherever both are finite, to rounding. A
    marked line that is not such a statement keeps its primaries."""
    if _NAN_TO_MARK not in line:
        return [line]
    m = _JOINED_STATEMENT.match(line)
    if m is None:
        return [_pick_nan_to(line, 0)]
    indent, lhs, op, expr, comment = m.groups()
    return [
        f"{indent}{{ double bngsim_t = {_pick_nan_to(expr, 0)};{comment or ''}",
        f"{indent}  if (bngsim_t != bngsim_t) bngsim_t = {_pick_nan_to(expr, 1)};",
        f"{indent}  {lhs} {op} bngsim_t; }}",
    ]


def _guard_unbounded_slopes(
    group: list[str], limit_forms: Mapping[str, str] | None = None
) -> list[str]:
    """Issue #1939: a Functional J·v group, whose derivative can be infinite, as
    the shared J·v body runs it. Each scatter puts 0 in place of a term that is
    infinite where its ``v`` entry is exactly 0, when ``at_infinite_slopes`` is
    set: in ``bngsim_jac_vec_at_infinite_slopes``, not in ``bngsim_jac_vec``,
    which passes a constant 0 and compiles to the plain product.

    ``k*sqrt(Aobs)`` has slope ``k/(2*sqrt(A))``, infinite at A = 0, where a
    sensitivity run starts with every column 0: the product was ``inf * 0`` =
    NaN and the run ended at its first call. A term of J·v along a direction with
    no component in that species is 0, which is what the copy gives. A finite
    term is multiplied as it was. A NaN term is kept: it is a state outside the
    law's domain (``S^1.5`` at S < 0, where the slope ``1.5*S^0.5`` is NaN), which
    the run refuses. So is an infinite term whose ``v`` entry is not 0, the case
    of a parameter that sets the state to 0.

    Issue #2337: a derivative with a joined form in *limit_forms* (keyed by its
    C text, from :func:`_limit_form_c`) is read in that form where it is NaN,
    under the same flag: ``d0`` of ``k/(1 + Km/Aobs)`` is NaN at A = 0, where
    its joined form is k/Km.

    Returns *group* itself where no derivative calls a root, ``pow`` or ``log``
    and none has a joined form."""
    limit_forms = limit_forms or {}
    derivatives = [
        m.group(1) for line in group if (m := _JACV_DERIVATIVE_LINE.match(line)) is not None
    ]
    infinite = any(_slope_can_be_infinite(d) for d in derivatives)
    if not infinite and not any(d in limit_forms for d in derivatives):
        return group
    out = []
    for line in group:
        d = _JACV_DERIVATIVE_LINE.match(line)
        if d is not None and d.group(1) in limit_forms:
            out.append(line)
            indent, name = re.match(r"^(\s*)double (\w+) =", line).groups()  # type: ignore[union-attr]
            out.append(
                f"{indent}if (at_infinite_slopes && {name} != {name}) "
                f"{name} = {limit_forms[d.group(1)]};"
            )
            continue
        m = _JACV_SCATTER_LINE.match(line)
        if m is not None and infinite:
            indent, row, value_c, col = m.groups()
            line = (
                f"{indent}Jv_out[{row}] += ((at_infinite_slopes && v[{col}] == 0.0 && "
                f"bngsim_is_inf({value_c})) ? 0.0 : ({value_c})) * v[{col}];"
            )
        out.append(line)
    return out


# Issue #1939: an infinity test without <math.h>. isinf() is a macro there, and
# the MIR JIT strips the system headers, so it is spelled with arithmetic: x - x
# is NaN exactly where x is infinite or NaN (the build has no -ffast-math), and
# x == x is false only for a NaN. Guarded, so every unit that reads it can carry
# it: a sharded build compiles each block with only the source's preamble.
_IS_INF_C = (
    "#ifndef BNGSIM_IS_INF_DEFINED",
    "#define BNGSIM_IS_INF_DEFINED",
    "/* isinf(x) without <math.h>, which the MIR JIT strips (issue #1939). */",
    "static int bngsim_is_inf(double x) { return x - x != x - x && x == x; }",
    "#endif",
)

# Issue #1939: the J·v body is written once in the source and inlined into the
# plain J·v and into the copy that reads an infinite term at a 0 entry as 0, so
# it is compiled twice, as two copies were (cold builds of MODEL1505110000 and
# MODEL2202020001 took the time they took without the guard). The plain one
# passes the flag as a constant 0, which an optimising compiler folds away; at
# -O0, or on a JIT that does not inline, the flag is tested at each guarded
# scatter. c2mir reads ``inline`` (the #else branch) and ignores the attribute.
_ALWAYS_INLINE_C = (
    "#ifndef BNGSIM_ALWAYS_INLINE",
    "#if defined(__GNUC__) || defined(__clang__)",
    "#define BNGSIM_ALWAYS_INLINE inline __attribute__((always_inline))",
    "#elif defined(_MSC_VER)",
    "#define BNGSIM_ALWAYS_INLINE __forceinline",
    "#else",
    "#define BNGSIM_ALWAYS_INLINE inline",
    "#endif",
    "#endif",
)

# Issue #1939: the output sensitivities' term at a partial that can be infinite.
# Emitted ahead of bngsim_codegen_output_sens where a term reads it.
_FINITE_LAW_TERM_C = (
    *_IS_INF_C,
    "/* partial * sens, but 0 where the partial is infinite, the sensitivity exactly",
    "   0 and the function's own value finite: f = k*sqrt(A) at A = 0 (issue #1939).",
    "   A NaN partial, or a function that is not finite, keeps the product. */",
    "static double bngsim_finite_law_term(double partial, double sens, double value) {",
    "    if (sens == 0.0 && bngsim_is_inf(partial) && value - value == value - value)",
    "        return 0.0;",
    "    return partial * sens;",
    "}",
)


def _output_sens_term(partial_c: str, sens_c: str, value_c: str) -> str:
    """One chain-rule term of an expression's output sensitivity, ``partial *
    sensitivity``. Issue #1939: where the partial can be infinite
    (:func:`_slope_can_be_infinite`) it goes through ``bngsim_finite_law_term``,
    which gives 0 for an infinite partial times a sensitivity of exactly 0 where
    the function's value, *value_c*, is finite: ``f = k*sqrt(Aobs)`` read NaN at
    A = 0 in every column. ``log10(L)`` at L = 0 is -inf itself, and keeps its
    NaN, which the steady-state refusal reads. Any other term is the text it was."""
    if _slope_can_be_infinite(partial_c):
        return f"bngsim_finite_law_term({partial_c}, {sens_c}, {value_c})"
    return f"({partial_c}) * {sens_c}"


def _guard_clock_columns(group: list[str], clock_cols: set[int]) -> list[str]:
    """Issue #545: the J·v product skips a clock's column when its entry is zero.

    A clock's sensitivity is structurally zero in a parameter column, and a
    comoving column keeps its clock rows at zero too, but ``∂f/∂clock`` can be
    infinite exactly on a crossing (a pulse ``s^(a-1)`` opening on a counter), and
    ``inf * 0`` is NaN. Applied to the lines :func:`_jacv_add` wrote, only for a
    model with comoving cases, so every other model's J·v is the text it was.
    """
    out = []
    for line in group:
        m = _JACV_SCATTER_LINE.match(line)
        if m is not None and int(m.group(4)) in clock_cols:
            indent, row, value_c, col = m.groups()
            line = f"{indent}if (v[{col}] != 0.0) Jv_out[{row}] += ({value_c}) * v[{col}];"
        out.append(line)
    return out


def generate_sens_from_model(
    model, *, functional: bool = False, emit_term_scale: bool = False
) -> str | None:
    """Generate C source for the CVODES analytical sensitivity RHS from a
    built model.

    Returns ``None`` if any reaction is non-Elementary — the caller then
    falls back to RHS-only codegen and CVODES uses internal FD.

    ``functional`` lifts that gate for Functional rate laws, emitting both halves
    of their sensitivity RHS: the analytic ``∂f/∂p`` derived by
    :func:`_functional_dfdp_terms` (GH #66), and the ``J·yS`` reconstructed by
    :func:`_functional_jacobian_groups` with the matvec fused into the scatter
    (GH #67). ``generate_combined_from_model`` sets it; it stays a keyword so the
    pre-#67 behaviour is one argument away for an A/B.

    A Functional model is emitted only when **every** rate law it must
    differentiate is smooth algebra, or is conditional in a way issue #48 already
    compensates. A non-smooth builtin (``abs``/``min``/``max``/``floor``/
    ``ceil``/``round``), or a condition whose crossing moves with a parameter and
    is not a recognized clock threshold (GH #68), declines the whole model —
    ``CVodeSensInit1`` takes one callback for every column, so a single such law
    taints all of them — with a warning naming what blocked it. sympy
    differentiates a ``Piecewise`` w.r.t. a condition-only parameter to a clean
    ``0``, so nothing downstream would catch a bad condition, which is exactly why
    the pre-scan rejects on tokens and the gate is a separate, explicit check.

    Closes #15: parameters whose ``is_const`` field is False (derived
    expressions like ``_rateLaw_<rid>`` synthesized by the SBML loader for
    products of constant SBML parameters, or arbitrary BNGL
    ``# ConstantExpression`` rate constants surfaced via ``add_parameter(...,
    is_expression=True)``) get chain-rule expansion via sympy. Each derived
    rate constant ``p_d = expr(primary_1, primary_2, ...)`` contributes
    ``(∂p_d/∂primary_k) * sf * ∏y^m`` to the sensitivity of every primary
    parameter that appears in ``expr`` -- the chain rule the ``.net`` codegen
    path was once kept for ("issue #15"), until #803 retired that path.

    Every symbolic derivation this triggers — the Functional ∂func/∂p and both
    flavours of derived-parameter chain rule — shares one wall-clock budget
    (GH #90), so a model whose ``sp.diff`` work does not finish in time declines
    with a warning and falls back to CVODES' internal difference quotient instead
    of hanging the build.
    """
    core = model._core if hasattr(model, "_core") else model
    data = core.codegen_data()

    params = data["parameters"]
    species = data["species"]
    reactions = data["reactions"]

    n_sp = len(species)
    n_params = len(params)

    # GH #90: one deadline for the whole build, resolved before any sympy runs.
    from bngsim._jacobian import _DerivationBudgetExceeded

    deadline = _sens_derivation_deadline(n_sp)
    # Issue #2101: a Functional rate law is differentiated by sympy, which is
    # loaded here, off the budget's clock: its first import comes before the
    # deadline is first asked. A derived rate constant loads it where it is
    # differentiated (_derived_param_jacobian_checked); an all-Elementary model
    # with nothing to differentiate loads none, as before.
    if deadline is not None and any(r["type"] == "functional" for r in reactions):
        from bngsim._jacobian import _load_derivation_modules

        _load_derivation_modules()

    # (#232) Every decline below goes through here, so exactly one place decides
    # whether the difference quotient it falls back to may be called correct.
    # Same lazy-on-first-decline scan as _functional_dfdp_terms', for the same
    # reason: the scan is not free and almost nothing declines.
    _moving: list[tuple[str, ...]] = []  # empty until resolved; then one entry

    def _refuse(reason: str) -> None:
        if not _moving:
            from bngsim._switch_sensitivity import model_moving_crossings

            try:
                _moving.append(model_moving_crossings(core))
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("moving-crossing scan unavailable (%s)", exc)
                _moving.append(())
        _warn_functional_sens_rhs_refused(_tag_decline_at_moving_crossing(reason, _moving[0]))

    # Bail if any reaction is non-Elementary — analytical sens RHS is only
    # defined for k * sf * ∏y^m kinetics.
    # ``function_name`` is the key the derived-expansion lookup below uses, so
    # collect the same key here (not the parameter index) when deciding which
    # derived parameters can reach this RHS.
    rate_const_names: set[str] = set()
    for rxn_idx, rxn in enumerate(reactions):
        # GH #160: the cross-compartment per-row volume divide is covered on the
        # Functional path only. ∂f/∂p gets it from ``row_divisor`` below, and
        # J·yS from _functional_jacobian_groups (which also supplies the ∂/∂V_live
        # column a variable volume needs). An Elementary or Michaelis–Menten
        # reaction carrying the flag would reach neither — its J·v comes from the
        # undivided loop in _emit_sens_rhs_body — so decline rather than emit half
        # a divide. No loader produces one today; the check is what keeps that
        # true rather than assumed.
        if rxn.get("per_species_volume_scaling", False) and rxn["type"] != "functional":
            _refuse(
                f"reaction {rxn_idx + 1} ({rxn['function_name']}) is cross-compartment "
                f"(per-species volume scaling) with rate-law type {rxn['type']!r}, whose "
                "J*yS has no form for the per-species compartment divide"
            )
            return None
        if rxn["type"] != "elementary":
            if not functional:
                return None
            # A Functional reaction's ``function_name`` names the rate-law
            # *function*, not a rate-constant parameter, so it must not seed the
            # derived-rate-constant expansion below. Its ∂func/∂p (including any
            # chain rule through a derived parameter the law reads) comes from
            # _functional_dfdp_terms instead.
            continue
        rate_const_names.add(rxn.get("function_name", ""))

    # GH #66: the Functional half of ∂f/∂p. Derived before anything is emitted so
    # an undifferentiable rate law declines the model with a warning naming it,
    # rather than reaching the emitter and contributing a silent zero. All-
    # Elementary models never enter here (and the gate above already returned).
    functional_terms: dict[int, list[tuple[int, str]]] = {}
    functional_jacv_groups: list[list[str]] = []
    # Issue #2337: the searches for the joined forms of the J·v derivatives that
    # can be NaN at a zero state, run below, after every derivation the build
    # needs; and the forms they find, keyed by the derivatives' C text.
    jacv_limit_searches: list[Callable[[dict[str, str]], None]] = []
    jacv_limit_forms: dict[str, str] = {}
    comoving_thunks: list[Callable] = []
    if functional:
        functional_terms, decline = _functional_dfdp_terms(
            core, data, deadline, comoving_out=comoving_thunks
        )
        if decline is not None:
            return None
        if functional_terms:
            # GH #67: the other half — J·yS over the Functional reactions. Same
            # reconstruction the compiled analytical Jacobian uses, with the matvec
            # fused into the scatter, so ∂f/∂x is derived once for both consumers.
            # A decline here is the #151 emitters' ("this derivative is not
            # representable in C"), which the ∂f/∂p pass cannot see: it
            # differentiates w.r.t. parameters, this one w.r.t. species.
            # GH #90: this half runs sympy too (the #151 native emitters cover the
            # saturable family, everything else falls through to it), so it shares
            # the build's deadline rather than being the one unbounded derivation
            # left on the path.
            try:
                groups = _functional_jacobian_groups(
                    core, data, _jacv_add, deadline, limit_searches=jacv_limit_searches
                )
            except _DerivationBudgetExceeded:
                _refuse(
                    _sens_budget_decline_reason(
                        n_sp, "deriving J*yS over the Functional reactions"
                    )
                )
                return None
            if groups is None:
                _refuse(
                    "a Functional rate law's derivative with respect to the species it "
                    "reads could not be emitted as C, so J*yS would be incomplete"
                )
                return None
            functional_jacv_groups = [g for gs in groups for g in gs]

    fixed_sp = {i for i, s in enumerate(species) if s["fixed"]}
    mm_terms_by_rxn: dict[int, list[tuple[int, list[str]]]] = {}

    # Chain-rule expansion for derived rate constants (#15). Each codegen_data
    # parameter carries ``is_const`` (False ⇒ derived) and ``expression``
    # (e.g. ``"kt * Bmax"`` for the SBML loader's synthesized rate constants
    # or ``"5/MEK"`` for BNGL ``# ConstantExpression`` lines). The Jacobian
    # ``∂p_d/∂primary`` is computed via sympy and then rewritten with
    # ``primary -> p[idx]`` so it can be inlined into ``bngsim_dfdp``.
    param_idx_by_name = {p["name"]: i for i, p in enumerate(params)}
    primary_param_names = {p["name"] for p in params if p.get("is_const", True)}
    derived_exprs = {
        p["name"]: p.get("expression", "")
        for p in params
        if not p.get("is_const", True) and p.get("expression", "")
    }
    # GH #55: the Michaelis–Menten half. Closed form, so no sympy and no
    # per-reaction cache — but it needs the analytical Jacobian plan, both for
    # ``J·v`` and to cross-check which species is the enzyme, so a model whose
    # plan is unavailable declines rather than guessing. Derived after the
    # Functional pass so a model carrying both is refused by whichever fails
    # first, with that pass's reason.
    if functional:
        plan = core.codegen_jacobian_plan()
        mm_rxn_count = sum(1 for r in reactions if r["type"] == "mm")
        if mm_rxn_count:
            if not plan.get("available"):
                _refuse(
                    f"the model has {mm_rxn_count} Michaelis–Menten reaction(s) but no "
                    "analytical Jacobian plan to build their J*yS from"
                )
                return None
            mm_terms_by_rxn, mm_decline = _mm_dfdp_terms(
                data, plan["mm"], param_idx_by_name, primary_param_names, derived_exprs
            )
            if mm_decline is not None:
                _refuse(mm_decline)
                return None
            mm_jacv = _mm_jacobian_groups(plan["mm"], _jacv_add)
            if mm_jacv is None:  # pragma: no cover - a dense vector never misses
                _refuse("a Michaelis–Menten Jacobian entry had no home in J*yS")
                return None
            functional_jacv_groups = functional_jacv_groups + mm_jacv

    derived_expansion: dict[str, dict[str, str]] = {}
    # GH #99: one memo for the whole loop, so a DAG node shared by several
    # rate constants is differentiated once. Separate
    # from the Functional pass's — that one is scoped to its own scope object,
    # and both are pure functions of the same DAG, so neither can disagree.
    derived_jac_cache: dict[str, tuple[dict[str, str] | None, str | None]] = {}
    for p in params:
        # Only a derived parameter that is some
        # reaction's rate constant reaches this RHS, so only those are
        # differentiated, and only those can invalidate it.
        if p.get("is_const", True) or p["name"] not in rate_const_names:
            continue
        expr = p.get("expression", "")
        if not expr:
            continue
        try:
            jac, reason = _derived_param_jacobian_checked(
                expr,
                primary_param_names,
                param_idx_by_name,
                derived_exprs=derived_exprs,
                deadline=deadline,
                cache=derived_jac_cache,
                name=p["name"],
                include_derived=True,
            )
        except _DerivationBudgetExceeded:
            # GH #90: same budget as the Functional pass above, and the same
            # outcome — decline to CVODES' difference quotient rather than let a
            # model with thousands of derived rate constants hang the build. This
            # loop is reached by Elementary-only models too, which have no other
            # sympy on this path.
            _refuse(
                _sens_budget_decline_reason(
                    n_sp, f"deriving the rate constant {p['name']} = {expr!r}"
                )
            )
            return None
        if reason is not None:
            # Issue #56: a dropped chain rule here
            # reads downstream as a hard zero, so refuse the analytic RHS and
            # let CVODES' internal difference quotient answer correctly.
            _refuse(_derived_rate_constant_decline(p["name"], expr, reason))
            return None
        if jac is not None:
            derived_expansion[p["name"]] = jac

    # Issue #545: the comoving columns, derived last — after everything the plain
    # column needs — so they spend only the budget that is left, and a model that
    # runs out keeps the plain column it has always had instead of declining.
    comoving_plan: _ComovingPlan | None = None
    # Issue #948: filled by the plan before it looks for a case, and kept
    # whatever becomes of the plan.
    counter_powers: list = []
    # Issue #1003: likewise, the parameters that are left without a case.
    edges_without_case: list = []
    if comoving_thunks:
        try:
            comoving_plan = comoving_thunks[0](counter_powers, edges_without_case)
        except _DerivationBudgetExceeded:
            comoving_plan = None
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("comoving columns unavailable (%s)", exc)
            comoving_plan = None
    clock_cols: set[int] = set()
    comoving_live_volume_clock = False
    if comoving_plan is not None:
        clock_cols = set(comoving_plan.clock_species)
        functional_jacv_groups = [
            _guard_clock_columns(group, clock_cols) for group in functional_jacv_groups
        ]
    # Issue #1939: where a derivative can be infinite, a second J·v that reads an
    # infinite term at a 0 sensitivity as 0, run only when the first returns a
    # value that is not finite. Both run one body, the flag a constant at each
    # call: a guard tested inside the plain J·v cost MODEL1112050000's
    # sensitivity runs 12-25% though no call met an infinite slope.
    # Issue #2337: and where a derivative is NaN, its joined form, in that copy.
    # The searches are optional and come last, so they spend only the budget
    # every derivation the build needs has left: past it, the forms found so
    # far are kept and the rest are not looked for.
    for search in jacv_limit_searches:
        try:
            search(jacv_limit_forms)
        except _DerivationBudgetExceeded:
            break
    guarded = [
        _guard_unbounded_slopes(group, jacv_limit_forms) for group in functional_jacv_groups
    ]
    guarded_jacv_groups: list[list[str]] | None = guarded
    if all(g is o for g, o in zip(guarded, functional_jacv_groups, strict=True)):
        guarded_jacv_groups = None

    # Build the normalized rxn_data shape consumed by _emit_sens_rhs_body.
    # Reactant/product indices from codegen_data() are already 0-based.
    # GH #75: per-species amount factor (volume_factor for amount_valued
    # species, else 1.0). An amount_valued reactant participates in the rate by
    # its amount (stored × V_c), so a reaction's rate carries the constant
    # ∏_{amount_valued reactants} V_c^mult — exactly mirroring the C++
    # AnalyticalJacobianData::ReactionTerms::amount_factor. 1.0 for .net / V=1 /
    # hOSU=false ⇒ byte-identical codegen.
    av_factor, av_param = _amount_volume_factors(species)
    # (#170 stage 3) The rate's non-geometry factor, as C — ``p[k]`` for an
    # Elementary rate constant, ``func[i]`` for a Functional rate law. The
    # storage-half derivatives below are the rate times a volume exponent, so
    # they need the same handle on the rate that generate_rhs_from_model uses to
    # build it. Name → function index, the map that emitter builds too.
    func_idx_by_name = {f["name"]: i for i, f in enumerate(data.get("functions", []))}
    # Synthetic rxn_data entries for the ∂/∂V of the cross-compartment row
    # divide, appended after every real reaction so the Elementary J·v groups
    # (which number themselves by rxn_data index) keep their text.
    volume_storage_rows: list[dict] = []

    rxn_data: list[dict] = []
    for rxn_idx, rxn in enumerate(reactions):
        is_elementary = rxn["type"] == "elementary"
        rate_params = list(rxn["rate_param_indices"])
        # GH #66: a Functional reaction has no scalar rate constant, so it
        # contributes no *direct* ∂f/∂k term (and no bngsim_jac_vec group) —
        # only the ∂func/∂p terms collected below.
        pidx = rate_params[0] if (rate_params and is_elementary) else -1
        sf = rxn["stat_factor"]
        reactants = list(rxn["reactants"])
        products = list(rxn["products"])

        stoich: dict[int, int] = {}
        for ri in reactants:
            stoich[ri] = stoich.get(ri, 0) - 1
        for pi in products:
            stoich[pi] = stoich.get(pi, 0) + 1

        # GH #66: the species factor ∏R (and with it the GH #75 amount factor)
        # multiplies the rate only when apply_species_factor is set — SBML's
        # unified emission bakes the reactant factor into the kinetic law
        # instead. Mirrors the ``rtype == "functional"`` branch of
        # generate_rhs_from_model, so the geometry the derivative is multiplied
        # by is the geometry the RHS used. Always set for Elementary.
        # GH #55: a Michaelis–Menten rate already carries E and sFree(S), so it
        # has no ∏R geometry to be multiplied by — its terms arrive as ``mm_terms``
        # (which bypass _build_geom_terms) and its J·v comes from the shared
        # Jacobian builder, so an empty rmult also keeps it out of the Elementary
        # jac_vec loop.
        with_species_factor = is_elementary or (
            rxn["type"] != "mm" and bool(rxn.get("apply_species_factor", True))
        )
        rmult = Counter(reactants) if with_species_factor else Counter()

        amount_factor_c = (
            _amount_factor_c(
                [(av_param.get(ri, -1), av_factor[ri]) for ri in reactants if ri in av_factor]
            )
            if with_species_factor
            else None
        )

        # Resolve the rate-constant param's name so we can look up any
        # chain-rule expansion. ``rxn["function_name"]`` is the name passed
        # to add_reaction(..., "elementary", name); it matches a parameter
        # entry by name (the param's index lookup in C++ used the same key).
        rate_pname = rxn.get("function_name", "")
        derived_terms: list[tuple] = []
        if rate_pname in derived_expansion:
            for primary_name, c_expr in derived_expansion[rate_pname].items():
                p_idx_k = param_idx_by_name.get(primary_name, -1)
                if p_idx_k < 0:
                    continue
                derived_terms.append((p_idx_k, c_expr))
        # ∂func_r/∂p rides the same channel: _emit_sens_rhs_body multiplies each
        # entry's C expression by the geometry above and scatters it by net
        # stoichiometry, which is exactly Σ_r stat_r·netstoich_ir·(∂func_r/∂p)·∏R_r.
        functional_span = (len(derived_terms), len(derived_terms))
        derived_terms.extend(functional_terms.get(rxn_idx, ()))
        functional_span = (functional_span[0], len(derived_terms))

        # ── (#170 stage 3) the STORAGE half of ∂f/∂V ───────────────────────
        #
        # A compartment size reaches ``f`` by two roads. The kinetic-law road —
        # the volume as a symbol in a rate law — is already differentiated: it
        # arrives above as ``_rateLaw_<rid> = k·(C/_V0_C)^n``'s chain rule, or as
        # ∂func/∂C. The *storage* road is the one #170's refusal names, and it is
        # the two factors the emitters put in by hand because they are a
        # convention rather than a symbol the model wrote:
        #
        #   f_i = Σ_r (ν_ir / V_i) · rate_r,   rate_r = base_r · sf · ∏V_c^{m_c} · ∏x^m
        #          ↑ the psvs row divide        ↑ the GH #75 amount factor
        #
        # Both are ``p[]`` reads since stage 2, so both are differentiable; until
        # stage 3 neither contributed a term and the column was the kinetic half
        # alone. ∂/∂V_c of the amount factor is ``rate·m_c/V_c``, which is the
        # existing "(derivative expression) × geometry" shape with ``base_r·m_c/V_c``
        # as the expression — so it rides ``derived_terms`` and needs no new
        # emission. The row divide is handled below, where the row set differs.
        #
        # ``base_c`` is None only where the RHS itself emits no rate (an
        # Elementary reaction with no rate constant, an unresolved function) or
        # for Michaelis–Menten, whose rate carries no amount factor and which the
        # psvs gate above already declines — so a None here always means "this
        # reaction reads no volume", never "a term was dropped".
        if is_elementary:
            base_c = f"p[{rate_params[0]}]" if rate_params else None
        elif rxn["type"] == "functional":
            _fidx = func_idx_by_name.get(rate_pname, -1)
            base_c = f"func[{_fidx}]" if _fidx >= 0 else None
        else:
            base_c = None

        if base_c is not None and amount_factor_c is not None:
            # One exponent per live compartment size across the reactant
            # occurrences — the same list _amount_factor_c folds into the factor,
            # counted rather than multiplied. A static (non-live) factor has no
            # index and contributes no column.
            for _vc, _m in sorted(
                Counter(av_param[ri] for ri in reactants if ri in av_param).items()
            ):
                _num = f"{_m}.0 * " if _m != 1 else ""
                derived_terms.append((_vc, f"{_num}{base_c} / p[{_vc}]"))

        entry = {
            "param_idx": pidx,
            "stat_factor": sf,
            "stoich": stoich,
            "reactant_mult": dict(rmult),
            "derived_terms": derived_terms,
            "amount_factor_c": amount_factor_c,
            # Issue #1825: a Functional rate times a species factor; its
            # ∂func/∂p terms are read as 0 where a reactant is 0.
            "functional_species_factor": rxn["type"] == "functional" and bool(rmult),
        }
        # Issue #545: a clock-dependent Functional law's comoving ∂func/∂p replaces
        # its plain terms in a comoving case; the span says which terms those are.
        if comoving_plan is not None and rxn_idx in comoving_plan.terms:
            entry["functional_terms_span"] = functional_span
            entry["comoving_terms"] = comoving_plan.terms[rxn_idx]
        # Issue #749: a rate multiplied by a clock species moves with the clock
        # through that factor, whatever its rate law reads.
        if comoving_plan is not None and base_c is not None and clock_cols & set(rmult):
            entry["comoving_clock_base"] = base_c
        # GH #160: a cross-compartment reaction's law evaluates to amount/time
        # while each affected species stores amount/V_c, so every accumulation
        # row divides by its own compartment volume — the same divide the RHS
        # emits and the J·v reconstruction folds into its scatter. Only rows that
        # actually divide are recorded, so a per_species_volume_scaling reaction
        # whose volumes all happen to be 1 emits the unchanged text.
        if rxn.get("per_species_volume_scaling", False):
            row_divisor = {}
            for si in stoich:
                live_idx, sdiv, sdiv_param = _psvs_row_divisor(species, si)
                if live_idx >= 0 or sdiv_param >= 0 or sdiv != 1.0:
                    row_divisor[si] = (live_idx, sdiv, sdiv_param)
                if comoving_plan is not None and live_idx in clock_cols:
                    # A row divided by a compartment that is itself the clock
                    # moves with it in a way no comoving case writes (issue #749).
                    comoving_live_volume_clock = True
            if row_divisor:
                entry["row_divisor"] = row_divisor
                # (#170 stage 3) ∂/∂V_c of that divide. Row i contributes
                # ν_i·rate/V_i, so ∂/∂V_i is −ν_i·rate/V_i² — a term the rows
                # divided by *some other* compartment do not get, which is why
                # this cannot ride the entry above (its scatter covers every
                # row). It is emitted as its own rxn_data entry with the same
                # geometry, the stoichiometry restricted to the rows that divide
                # by this size, and one derived term ``−base/V_c``: the ordinary
                # scatter then applies its own ν_i/V_i and lands exactly on
                # −ν_i·rate/V_i². Reusing the entry shape rather than adding an
                # emission keeps the obs[]/func[] signature resolution, the
                # chunking and the issue #177 term-scale mirror in one place.
                # ``param_idx = -1`` keeps it out of the Elementary J·v loop,
                # the same way a Functional reaction stays out.
                if base_c is not None:
                    _by_size: dict[int, dict[int, int]] = {}
                    for _si, (_live, _sdiv, _sdivp) in row_divisor.items():
                        if _live < 0 and _sdivp >= 0:
                            _by_size.setdefault(_sdivp, {})[_si] = stoich[_si]
                    for _vc, _rows in sorted(_by_size.items()):
                        volume_storage_rows.append(
                            {
                                "param_idx": -1,
                                "stat_factor": sf,
                                "stoich": _rows,
                                "reactant_mult": dict(rmult),
                                "derived_terms": [(_vc, f"-{base_c} / p[{_vc}]")],
                                "amount_factor_c": amount_factor_c,
                                "row_divisor": {_si: row_divisor[_si] for _si in _rows},
                            }
                        )
        mm_terms = mm_terms_by_rxn.get(rxn_idx)
        if mm_terms:
            entry["mm_terms"] = mm_terms
        rxn_data.append(entry)

    rxn_data.extend(volume_storage_rows)
    if comoving_live_volume_clock:
        comoving_plan = None
        # The cases are gone, so every parameter of an edge is without one.
        edges_without_case = [comoving_thunks[1]()]

    # Issue #749: a Michaelis-Menten rate whose enzyme or substrate is a clock.
    # Its ∂rate/∂E and ∂rate/∂S are the Jacobian's, written through the same
    # emitter with the clock's column kept and scaled by the case's c.
    comoving_clock_lines: tuple[list[str], list[str]] | None = None
    if comoving_plan is not None and functional:
        clocked_mm = [
            mt
            for mt in core.codegen_jacobian_plan().get("mm", ())
            if {int(mt["e_idx"]), int(mt["s_idx"])} & clock_cols
        ]
        if clocked_mm:

            def _lift(template: str):
                def add(col: int, row: int, value_c: str, prefix: str) -> str:
                    if col not in clock_cols:
                        return f"{prefix}/* column {col} is no clock */"
                    return prefix + template.format(row=row, value=value_c)

                return [ln for grp in _mm_jacobian_groups(clocked_mm, add) or () for ln in grp]

            comoving_clock_lines = (
                _lift("@OUT@[{row}] += @SHIFT@ * ({value});"),
                _lift("@OUT@[{row}] += fabs(@SHIFT@ * ({value}));"),
            )

    src = _emit_sens_rhs_body(
        rxn_data,
        n_sp,
        n_params,
        fixed_sp,
        value_lines_fn=lambda: _sens_value_lines(data),
        functional_dfdp=bool(functional_terms) or bool(mm_terms_by_rxn),
        emit_term_scale=emit_term_scale,
        functional_jacv_groups=functional_jacv_groups,
        guarded_jacv_groups=guarded_jacv_groups,
        comoving_cases=comoving_plan.cases if comoving_plan is not None else None,
        comoving_clock_species=comoving_plan.clock_species if comoving_plan is not None else (),
        comoving_clock_lines=comoving_clock_lines,
        comoving_approach=comoving_plan.approach if comoving_plan is not None else (),
        comoving_slot_powers=comoving_plan.slot_powers if comoving_plan is not None else (),
        counter_powers=counter_powers[0] if counter_powers else None,
        edges_without_case=edges_without_case[0] if edges_without_case else None,
    )
    if src is None and functional_terms:
        # Every Functional rate law differentiated, but the emitter could not give
        # the switch the obs[]/func[] values it is written in — a table function
        # reachable only through ``data->tfun_eval``, or a rateOf body (GH #65).
        # Declining is right; doing it silently is not, since this is the one
        # decline the per-reaction loop above cannot see coming.
        _refuse(
            "every Functional rate law was differentiated, but the observable/function "
            "values they read cannot be recomputed inside the sensitivity RHS (a table "
            "function or rateOf)"
        )
    return src


_RATEOF_TOKEN_RE = re.compile(r"\b" + _RATEOF_PREFIX + r"\w+")
_TFUN_CALL_RE = re.compile(r"\btfun_\w+\s*\(")


def _functions_with_rates_written_out(data: dict) -> list[dict] | None:
    """``data["functions"]``, each ``rate_of__X`` its texts read written out as
    X's rate laws, inlined down to observables, parameters and time (issue
    #1124, item 7); ``None`` where one cannot be.

    ``rate_of__X`` is the live dx/dt the RHS's probe passes leave in
    ``current_derivs``, and only the RHS has that buffer. The ``func[]``
    recomputations of the analytical Jacobian and the sensitivity RHS read the
    same value off the rate laws :func:`bngsim._jacobian.rateof_rate_laws`
    states, which is what the derivations they are written against
    differentiate. ``None`` where a function reads a rate it does not state,
    where rates read each other in a ring, or where a written-out rate calls a
    table, which neither caller can evaluate.

    Both texts are rewritten. The value is printed from ``eval_expression``
    where the loader set one (the zero-base log guard, GH #333), and the laws
    are inlined through those same texts, so the value is the one the RHS sums.
    """
    functions = data["functions"]
    if not any(_RATEOF_PREFIX in f["expression"] for f in functions):
        return functions
    from bngsim._jacobian import _inline_functions, rateof_rate_laws

    laws = rateof_rate_laws(data)
    bodies = {
        **laws,
        **{f["name"]: f.get("eval_expression") or f["expression"] for f in functions},
    }
    memo: dict[str, str] = {}
    flat: dict[str, str | None] = {}

    def written_out(token: str) -> str | None:
        if token not in flat:
            law = _inline_functions(laws[token], bodies, memo=memo) if token in laws else None
            if law is not None and (_RATEOF_PREFIX in law or _TFUN_CALL_RE.search(law)):
                law = None
            flat[token] = law
        return flat[token]

    out = []
    for f in functions:
        texts = {
            key: f[key]
            for key in ("expression", "eval_expression")
            if _RATEOF_PREFIX in f.get(key, "")
        }
        for text in texts.values():
            if any(written_out(token) is None for token in _RATEOF_TOKEN_RE.findall(text)):
                return None
        if texts:
            f = {
                **f,
                **{
                    key: _RATEOF_TOKEN_RE.sub(lambda m: f"({flat[m.group(0)]})", text)
                    for key, text in texts.items()
                },
            }
        out.append(f)
    return out


def _sens_value_lines(data: dict) -> tuple[list[str], list[str]] | None:
    """The ``obs[]``/``func[]`` recomputation ``bngsim_dfdp`` reads (GH #65).

    Returns ``(obs_value_lines, func_value_lines)`` from the same emitters the
    RHS, the analytical Jacobian and the output evaluator use, so the values a
    derivative is written against are the values the RHS computed. Returns
    ``None`` — decline the whole analytic sensitivity RHS — when a function
    cannot be evaluated from ``(t, y, p)`` alone:

    * a **whole-body table function**, which ``_emit_function_lines`` emits as
      ``data->tfun_eval(tf_id, x, data->tfun_ctx)``. That callback lives on
      ``CodegenUserData``; ``bngsim_codegen_sens_rhs`` is handed a
      ``CodegenSensUserData``, which has neither field.
    * an **embedded tfun wrapper**, which even the value codegen declines
      (``generate_outputs_from_model``) because the ``tfun_<table>(...)`` token
      would be emitted as an undeclared C call.
    * a **rateOf** that :func:`_functions_with_rates_written_out` cannot write
      out as its species' rate laws: the live dx/dt it reads is in a buffer no
      sensitivity-RHS call has.

    Called lazily and at most once per emit, and only when the ∂f/∂p switch
    actually references ``obs[``/``func[`` — an Elementary model never does, so
    it never pays the translation cost and never reaches these declines.
    """
    species = data["species"]
    observables = data["observables"]
    functions = _functions_with_rates_written_out(data)
    if functions is None:
        return None
    tfun_specs = data.get("table_functions", [])

    tfun_names = [spec["name"] for spec in tfun_specs]
    for f in functions:
        if f["name"] in tfun_names:
            return None  # whole-body tfun → data->tfun_eval, unreachable here
        if any(f"tfun_{tname}(" in f["expression"] for tname in tfun_names):
            return None  # embedded wrapper → data->tfun_eval too, unreachable here

    # GH #75 amount factor, exactly as generate_rhs_from_model folds it in.
    av_factor, av_param = _amount_volume_factors(species)
    param_map = {p["name"]: f"p[{i}]" for i, p in enumerate(data["parameters"])}
    species_map = {s["name"]: f"y[{i}]" for i, s in enumerate(species)}
    obs_map = {o["name"]: f"obs[{j}]" for j, o in enumerate(observables)}
    func_map = {f["name"]: f"func[{m}]" for m, f in enumerate(functions)}

    obs_lines = _emit_observable_lines(observables, av_factor, av_param) if observables else []
    # tfun_call_by_name is empty by construction — every tfun-backed function was
    # declined above, so no emitted line can reference ``data``.
    func_lines = (
        _emit_function_lines(functions, {}, param_map, species_map, obs_map, func_map, None)
        if functions
        else []
    )
    return obs_lines, func_lines


def generate_outputs_from_model(model) -> str | None:
    """Emit ``bngsim_codegen_outputs`` — the compiled observable/expression
    output evaluator (GH #136).

    At each trajectory output row the recorder needs every observable total and
    every function value. The interpreted path re-walks the ExprTk trees for all
    of them once per row, which dominates wall time on large models with many
    observables/expressions (the integration itself is a small fraction). This
    emits a C function that computes the identical quantities with the SAME
    ``_emit_observable_lines`` / ``_emit_function_lines`` the RHS uses, writing
    them into caller-provided ``obs_out`` / ``func_out`` arrays in model order
    (``obs_out[i]`` == ``model.observables()[i].total``; ``func_out[i]`` ==
    ``model.function_names()[i]``). The CvodeSimulator warm path calls it instead
    of the interpreted ``update_observables`` + ``evaluate_functions`` pass.

    Returns ``None`` (⇒ the simulator keeps the interpreted recording path) when
    there is nothing to compile (no observables and no functions) or when the
    model references ``rateOf`` — a rateOf function body needs the live dx/dt
    (``current_derivs``), which only the RHS's probe passes produce, so it
    cannot be evaluated standalone at an output point.

    Reuses the same emission helpers as ``generate_rhs_from_model`` so the
    compiled output values are byte-identical to the codegen RHS's internal
    obs[]/func[] intermediates (and within solver tolerance of the interpreted
    path, exactly like the codegen RHS itself).
    """
    core = model._core if hasattr(model, "_core") else model
    data = core.codegen_data()

    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    tfun_specs = data.get("table_functions", [])

    n_obs = len(observables)
    n_func = len(functions)
    if n_obs == 0 and n_func == 0:
        return None

    # rateOf functions need the live dx/dt buffer the RHS probe publishes; an
    # output-point evaluation has no RHS pass, so decline and let the simulator
    # fall back to the interpreted recorder for these (rare) models.
    if any(_RATEOF_PREFIX in f["expression"] for f in functions):
        return None

    # GH #75 amount factor (see generate_rhs_from_model) — folded into the
    # observable coefficients so an amount-valued species contributes its amount.
    av_factor, av_param = _amount_volume_factors(species)

    param_names = [p["name"] for p in params]
    species_names = [s["name"] for s in species]
    obs_names = [o["name"] for o in observables]
    func_names = [f["name"] for f in functions]
    _param_map = {name: f"p[{i}]" for i, name in enumerate(param_names)}
    _species_map = {name: f"y[{i}]" for i, name in enumerate(species_names)}
    _obs_map = {name: f"obs[{i}]" for i, name in enumerate(obs_names)}
    _func_map = {name: f"func[{i}]" for i, name in enumerate(func_names)}

    # tfun-backed functions dispatch through the runtime callback, exactly as in
    # the RHS (index expr: bare ``t`` / ``p[idx]`` / ``obs[idx]`` / ``func[k]``).
    tfun_call_by_name = _tfun_call_map(data)

    # Embedded (wrapper-form) tfun — a tfun call nested inside arithmetic, e.g.
    # ``(tfun('drive') + 5)/k`` — is rewritten by the model to a synthetic helper
    # reference ``tfun_<table>()`` (e.g. ``tfun_f_complex__tfun0()``). Until #803
    # ``_emit_function_lines`` resolved only a *whole-body* tfun and would have
    # emitted that token as an undeclared C call, so this declined and kept the
    # interpreted recorder. It resolves both now (the RHS needs it), but this
    # evaluator has not been validated on the embedded form, so it still declines
    # rather than change what these models record. Mirrors the rateOf /
    # no-obs-no-func declines above.
    _tfun_table_names = [spec["name"] for spec in tfun_specs]
    for f in functions:
        if f["name"] in tfun_call_by_name:
            continue  # whole-body tfun → a data->tfun_eval callback, handled below
        if any(f"tfun_{tname}(" in f["expression"] for tname in _tfun_table_names):
            return None

    # At genome scale the obs[]/func[] computation is a large basic block — shard
    # it off the serial driver into NOINLINE blocks (GH #165), gated on the same
    # reaction count the RHS chunks at (so the BNGSIM_NOINLINE macro + N_* macros
    # this is appended after are present). Flat below the threshold (byte-identical).
    chunk = _should_chunk(len(data["reactions"]))
    _out_obs_lines = (
        _emit_observable_lines(observables, av_factor, av_param) if observables else []
    )
    _out_obs_sig, _out_obs_args = _obs_blk_sig(_out_obs_lines)
    out_obs_in, out_obs_fs = (
        _shard_value_lines(
            _out_obs_lines,
            chunk=chunk,
            fn_prefix="out_obs_blk",
            signature_params=_out_obs_sig,
            call_args=_out_obs_args,
        )
        if observables
        else ([], [])
    )
    out_func_in, out_func_fs = (
        _shard_value_lines(
            _emit_function_lines(
                functions, tfun_call_by_name, _param_map, _species_map, _obs_map, _func_map, None
            ),
            chunk=chunk,
            fn_prefix="out_func_blk",
            signature_params=_FUNC_BLK_SIG,
            call_args=_FUNC_BLK_ARGS,
            preamble=_FUNC_BLK_PREAMBLE,
        )
        if functions
        else ([], [])
    )

    lines: list[str] = []
    _emit = lines.append

    # Chunked: the obs/func fill blocks live at file scope before the callback.
    for ln in (*out_obs_fs, *out_func_fs):
        _emit(ln)
    if out_obs_fs or out_func_fs:
        _emit("")

    _emit("/* Output evaluation (GH #136): observables + function values per")
    _emit("   trajectory output row. Reuses the RHS CodegenUserData typedef and")
    _emit("   N_* macros emitted by generate_rhs_from_model (appended after it). */")
    _emit("BNGSIM_EXPORT int bngsim_codegen_outputs(double t, double* y, double* obs_out,")
    _emit("                           double* func_out, void* user_data) {")
    _emit("    CodegenUserData* data = (CodegenUserData*)user_data;")
    _emit("    double* p = data->param_values;")
    # A model may have observables but no parameter-referencing expressions (or
    # vice versa); silence unused-parameter noise rather than depend on which
    # symbols a given model happens to reference.
    _emit("    (void)t; (void)y; (void)p; (void)obs_out; (void)func_out;")
    _emit("")

    if observables:
        for ln in out_obs_in:
            _emit(ln)
        _emit("    for (int _i = 0; _i < N_OBS; ++_i) obs_out[_i] = obs[_i];")
        _emit("")

    if functions:
        # The observables alone (issue #2197): a run that records its species
        # alone and reads only observables sums them here, as a full run does,
        # without the functions.
        _emit("    if (func_out == 0) return 0;")
        for ln in out_func_in:
            _emit(ln)
        _emit("    for (int _i = 0; _i < N_FUNC; ++_i) func_out[_i] = func[_i];")
        _emit("")

    _emit("    return 0;")
    _emit("}")
    return "\n".join(lines) + "\n"


def _is_auto_rate_law(name: str) -> bool:
    """True for BNG2.pl's auto-generated ``_rateLawN`` function names — the
    internal rate-law intermediates filtered out of the user-facing expression
    columns. Mirrors ``bngsim._result._is_auto_rate_law`` (kept local to avoid a
    circular import)."""
    return name.startswith("_rateLaw") and name[len("_rateLaw") :].isdigit()


def _is_user_function(name: str) -> bool:
    """True for a function a result reports as an expression: neither an
    auto-generated ``_rateLawN`` nor one bngsim made for its own use under the
    reserved ``__bngsim_`` prefix (the .net loader's rewrite of a legacy
    Sat/Hill rate law, issue #2239). Mirrors ``bngsim._result._is_user_function``
    and ``is_user_function`` in ``include/bngsim/function_columns.hpp``."""
    internal = name.startswith("__bngsim_") and len(name) > len("__bngsim_")
    return not _is_auto_rate_law(name) and not internal


def _output_sens_analysis_key(core, model=None) -> tuple:
    """Memo key for :func:`_analyze_output_sens` (GH #97).

    Cheap by construction — four counters off the built model, the attachment
    vector, the table functions and the budget override — because avoiding
    ``codegen_data()`` and the sympy behind it is the whole point. (A model with
    table functions is asked for ``codegen_data()`` when its tables have changed
    since it, or the model it was cloned from, was last asked, where ``model``
    is given to keep the answer on: see :func:`_table_function_bindings`.) The
    counters are a structural guard, not a
    content hash: the analysis is a pure function of the model's *shape* (function
    bodies, parameter expressions, and the species/parameter/observable ordering
    its emitted ``y[i]``/``p[k]`` references are indices into), and none of that
    changes after load.

    ``param_is_expression`` is the exception, and it has to be here (issue #174).
    This key used to read "``set_param`` writes values, which never reach the
    emitted partials", which issue #188 falsified for a *derived* parameter:
    overriding one detaches it, the #15 chain rule through it disappears from
    ``∂func/∂θ``, and the emitted C changes — with every counter unmoved. So a
    model whose analysis was memoized before the write kept emitting the
    pre-write partials. Content addressing used to hide that (the ``.so`` was
    keyed on the stale source it was compiled from, so at least it matched
    itself); a structural key would have cached the stale source under the
    *post*-write key and served it to every later process. One C++ vector read
    per emit closes it.

    The budget tag is in the key for the same reason it is in the ``.net`` ``.so``
    key (:func:`_sens_budget_cache_tag`): an expiry changes which functions come
    back supported, so an analysis made under one budget must not be served to a
    caller that set another.

    A held copy has laws of its own under the counters another copy may have, so
    they are in its key.
    """
    texts = getattr(model, "_output_sens_texts", None)
    return (
        core.n_species,
        core.n_parameters,
        core.n_observables,
        core.n_functions,
        _table_function_bindings(core, model),
        tuple(bool(x) for x in core.param_is_expression),
        _sens_budget_cache_tag(),
        *(() if texts is None else (texts,)),
    )


def _table_function_bindings(core, model=None) -> tuple:
    """Each of the model's table functions with what it is read over, in the
    order the model has them, which is what the emitted code calls them by.

    A table function can be added after load (``Model.add_table_function``),
    and the analysis reads them: a function that has a table's name is no
    function to differentiate, and a table's index is what its call is written
    over. The key had the number of functions and no table in it, so a model
    given a table over one of its functions kept the analysis it had, and
    ``dg/dk`` came back for a ``g`` the code reads from the table (issue #979).

    ``()`` for a model with none, without asking for ``codegen_data()``, which
    is the whole model and 0.1 s on one of 58,000 reactions. For a model with
    tables it is asked for and kept on ``model`` with the list of their names:
    a table function is added and never taken away, and new data for one
    keeps its index (issue #772), so for one model the same names in the same
    order are the same bindings. ``clone``
    hands what is kept to the clone, asking first if the model has tables and
    was never asked, so that clones of one model do not each ask.
    """
    names = tuple(getattr(core, "table_function_names", ()))
    if not names:
        return ()
    kept = getattr(model, "_table_function_bindings", None)
    if kept is not None and kept[0] == names:
        return kept[1]
    bindings = tuple(
        (
            spec["name"],
            spec.get("index_kind"),
            spec.get("index_param_idx"),
            spec.get("index_obs_idx"),
            spec.get("index_func_idx"),
        )
        for spec in core.codegen_data().get("table_functions", ())
    )
    if hasattr(model, "_table_function_bindings"):
        model._table_function_bindings = (names, bindings)
    return bindings


#: How many analyses one family of clones keeps for clones to come
#: (:func:`_analyze_output_sens`): one for each key its members were analyzed
#: under. A model keeps its own besides, whatever becomes of these.
_OUTPUT_SENS_ANALYSES_KEPT = 8
_output_sens_family_lock = threading.Lock()


def _analyze_output_sens(model) -> dict:
    """Per-function output-sensitivity analysis (GH #198), memoized on the model.

    The single source of truth shared by the C emitter
    (:func:`generate_output_sens_from_model`) and the Python support-map accessor
    (:func:`output_sens_support`), so the emitted code and the Result's targeted
    error metadata never diverge.

    For every global function it differentiates the body w.r.t. each *directly
    referenced* symbol (species / observable / parameter / earlier function) via
    :func:`bngsim._jacobian.differentiate_expression_output_partials` — no
    inlining, so the caller can assemble the chain rule
    ``df/dθ = Σ ∂f/∂s·ds/dθ`` over every dependency kind. Derived (expression)
    parameters get the #15 chain rule (``∂p_d/∂primary`` via
    :func:`_derived_param_jacobian_checked`); a function referencing a derived
    param whose Jacobian could not be derived is marked unsupported (#198 fails
    loudly rather than silently dropping the term).

    Returns a dict with ``decline`` (non-None ⇒ the whole codegen is declined,
    mirroring :func:`generate_outputs_from_model`'s embedded-tfun / no-function
    declines), ``func_infos`` (per-function ``{name, supported, reason,
    partials}`` in declaration order), and the emitter context. **Treat the
    returned dict as read-only** — every caller now shares one instance.

    A function that reads ``rateOf`` is unsupported on its own, and so is one
    that depends on it; the rest of the model is not declined (issue #787).

    Memoized on the model (GH #97) for cost *and* for correctness. Both callers
    above run it, so a sensitivity workflow paid it twice — 85.7 s twice on the
    worst BioModels model. Once the analysis is wall-clock-budgeted that stops
    being merely wasteful: a budget makes it no longer a pure function of the
    model, so two independent evaluations can cut at different functions, and the
    emitted C would carry a NaN sentinel for a function the support map reports as
    supported. One evaluation, one cut, one answer.

    That is the model's own slot, and it holds as it did: a model's analysis is
    its own until its key changes, whatever else is analyzed.

    Beside it there is a memo that a model and every clone of it hold together
    (issue #979). The slot is copied when a model is cloned, so a clone of a
    model that had not been analyzed yet started with nothing, and so did the
    next: a fitting loop that clones one base model for every evaluation paid
    the analysis every time, 2.2 s for 300 functions and 20 s for 500, for a
    run of milliseconds. An analysis made on any of them is now there for the
    others, to take into their own slots. They have the same functions, and
    what can differ between them is in the key (a clone has its parent's
    functions as the parent has them, the zero-base guard included: see
    ``Model.clone``). The shared memo keeps a few and drops the oldest; a model
    whose analysis it has dropped still has it.

    An analysis that the budget cut is the family's as any other is. A clone
    made after it raises the budget's reason for the functions it did not
    reach, also where the compiled code that clone is handed has them; before,
    only the model that was cut did, and where it was the code that was cut
    and a later clone's analysis that was not, that clone returned NaN for
    those functions with no reason.
    """
    core = model._core if hasattr(model, "_core") else model
    key = _output_sens_analysis_key(core, model if model is not core else None)
    own = getattr(model, "_output_sens_analysis", None)
    if own is not None and own[0] == key:
        return own[1]
    family = getattr(model, "_output_sens_family", None)
    analysis = None
    if family is not None:
        with _output_sens_family_lock:
            analysis = family.get(key)
    if analysis is None:
        analysis = _compute_output_sens_analysis(model, core)
        if family is not None:
            with _output_sens_family_lock:
                # Another thread's clone may have made it meanwhile: one answer.
                analysis = family.setdefault(key, analysis)
                while len(family) > _OUTPUT_SENS_ANALYSES_KEPT:
                    family.pop(next(iter(family)))
    # A bare ``NetworkModel`` core has no slot to hold it and simply re-analyzes;
    # both callers that matter pass the Model.
    if hasattr(model, "_output_sens_analysis"):
        model._output_sens_analysis = (key, analysis)
    return analysis


def _compute_output_sens_analysis(model, core) -> dict:
    """The uncached body of :func:`_analyze_output_sens` — call that instead."""
    from bngsim._jacobian import (
        _DerivationBudgetExceeded,
        differentiate_expression_output_partials,
    )

    data = core.codegen_data()

    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    tfun_specs = data.get("table_functions", [])

    n_func = len(functions)
    base = {
        "params": params,
        "species": species,
        "observables": observables,
        "functions": functions,
    }

    if n_func == 0:
        return {"decline": "model has no global functions", "func_infos": [], **base}
    # rateOf needs the live dx/dt buffer the RHS's probe passes publish, and an
    # output-point evaluation has none. That is a fact about the functions that
    # read a rate, not about the model, so only they are unsupported (below),
    # with every function that depends on them. A whole-model decline took the
    # rest with them: the §8c dilution term of a concentration in a compartment
    # whose size an assignment rule moves reads the rate of what the rule reads
    # (issue #1052), so `C := 1 + P` with a concentration in C had no
    # sensitivity for any expression, C's own size included (issue #787).

    # Whole-body tfun functions dispatch through data->tfun_eval (a *value*
    # callback only; table functions are intentionally not differentiated, so
    # their output sensitivity is unsupported). A model with embedded tfun
    # wrappers is declined whole, as the output evaluator declines it.
    tfun_call_by_name = _tfun_call_map(data)
    _tfun_table_names = [spec["name"] for spec in tfun_specs]
    for f in functions:
        if f["name"] in tfun_call_by_name:
            continue
        if any(f"tfun_{tname}(" in f["expression"] for tname in _tfun_table_names):
            return {
                "decline": "model uses embedded table-function wrappers "
                "(table functions are not differentiated)",
                "func_infos": [],
                **base,
            }

    # Identifier → C-reference maps (identical to the value path).
    param_names = [p["name"] for p in params]
    species_names = [s["name"] for s in species]
    obs_names = [o["name"] for o in observables]
    func_names = [f["name"] for f in functions]
    param_map = {n: f"p[{i}]" for i, n in enumerate(param_names)}
    species_map = {n: f"y[{i}]" for i, n in enumerate(species_names)}
    obs_map = {n: f"obs[{i}]" for i, n in enumerate(obs_names)}
    func_map = {n: f"func[{i}]" for i, n in enumerate(func_names)}

    # Derived-parameter chain rule (#15 machinery): ∂p_d/∂primary as C strings.
    param_idx_by_name = {n: i for i, n in enumerate(param_names)}
    primary_param_names = {p["name"] for p in params if p.get("is_const", True)}
    derived_exprs = {
        p["name"]: p.get("expression", "")
        for p in params
        if not p.get("is_const", True) and p.get("expression", "")
    }
    # Only USER functions are selectable — the auto-generated _rateLawN rate-law
    # intermediates and bngsim's own __bngsim_* functions (one per legacy .net
    # Sat/Hill reaction, issue #2239) are filtered out of the result block and
    # never addressed by a selector. A genome-scale model can carry thousands of
    # them and running sympy on each would dominate codegen, so differentiate only
    # user functions and what they transitively reference, pruned here via a cheap
    # regex reference graph before any sympy. Functions outside that closure are
    # recorded with a zero placeholder (they are filtered out of the user-facing
    # block anyway).
    #
    # This runs BEFORE the derived-parameter chain rule below, even though the
    # function loop needs it later: it is pure regex, it can decline the whole
    # model, and (GH #97) the step count it yields is what sizes the budget both
    # phases run under. A model with no user-selectable function used to pay the
    # derived-parameter sympy before finding that out.
    known_symbols = set(param_map) | set(species_map) | set(obs_map) | set(func_map)
    name_to_idx = {f["name"]: i for i, f in enumerate(functions)}
    refs: list[set[int]] = [set() for _ in range(n_func)]
    n_syms: list[int] = []
    for i, f in enumerate(functions):
        toks = set(re.findall(r"[A-Za-z_]\w*", f["expression"]))
        n_syms.append(len(toks & known_symbols))
        for tok in toks:
            j = name_to_idx.get(tok)
            if j is not None and j != i:
                refs[i].add(j)
    relevant: set[int] = set()
    stack = [i for i, f in enumerate(functions) if _is_user_function(f["name"])]
    while stack:
        i = stack.pop()
        if i in relevant:
            continue
        relevant.add(i)
        stack.extend(refs[i])
    if not relevant:
        return {
            "decline": "model has no user-selectable global functions",
            "func_infos": [],
            **base,
        }

    # GH #97: everything below here is sympy, so the clock starts here. One
    # deadline for the whole analysis (its own, not the ∂f/∂p phase's), sized by
    # the step count above and checked on entry to each expression and before each
    # sp.diff. ``budget_reason`` is the per-function unsupported reason once it
    # expires — set once, then every remaining function takes it without doing any
    # further work.
    n_steps = _output_sens_derivation_steps(relevant, n_syms, derived_exprs, set(param_names))
    deadline = _output_sens_derivation_deadline(n_steps)
    if deadline is not None:
        # Issue #2101: everything below is sympy; loaded off the budget's clock.
        from bngsim._jacobian import _load_derivation_modules

        _load_derivation_modules()
    budget_reason: str | None = None

    derived_expansion: dict[str, dict[str, str]] = {}
    # GH #99: this loop covers *every* derived parameter, so with one memo the
    # whole DAG is differentiated exactly once — which is also what makes the
    # step count above the real cost rather than an upper bound on it.
    derived_jac_cache: dict[str, tuple[dict[str, str] | None, str | None]] = {}
    for n_expanded, (dname, dexpr) in enumerate(derived_exprs.items()):
        try:
            jac, _ = _derived_param_jacobian_checked(
                dexpr,
                primary_param_names,
                param_idx_by_name,
                derived_exprs=derived_exprs,
                deadline=deadline,
                cache=derived_jac_cache,
                name=dname,
                include_derived=True,
            )
        except _DerivationBudgetExceeded:
            budget_reason = _output_sens_budget_reason(
                f"expanded {n_expanded} of {len(derived_exprs)} derived parameters", n_steps
            )
            break
        if jac is not None:
            derived_expansion[dname] = jac

    # Per-function differentiation. status ∈ {"ok", "unsupported", "skipped"}:
    # "ok" emits the chain rule; "unsupported" emits a NaN sentinel and a reason
    # the Result raises at selection time; "skipped" (outside the user-function
    # closure) is filtered out of the block and left at the caller's zero.
    func_infos: list[dict] = []
    n_done = 0
    for i, f in enumerate(functions):
        name = f["name"]
        if i not in relevant:
            func_infos.append(
                {"name": name, "status": "skipped", "reason": None, "partials": None}
            )
            continue
        if name in tfun_call_by_name:
            func_infos.append(
                {
                    "name": name,
                    "status": "unsupported",
                    "reason": "table-function output sensitivities are not supported "
                    "(table functions are not differentiated)",
                    "partials": None,
                }
            )
            continue
        if _RATEOF_PREFIX in f["expression"]:
            func_infos.append(
                {
                    "name": name,
                    "status": "unsupported",
                    "reason": "it reads rateOf, and the live derivatives it needs are "
                    "not available at an output point",
                    "partials": None,
                }
            )
            continue
        # GH #97: past the deadline nothing more is attempted — not even the cheap
        # construct scan, since accumulating cost over many functions is the case
        # this budget exists to bound. Every function derived BEFORE the deadline
        # keeps working; the rest fail loudly and specifically, the same way an
        # undifferentiable one does.
        if budget_reason is not None:
            func_infos.append(
                {"name": name, "status": "unsupported", "reason": budget_reason, "partials": None}
            )
            continue
        try:
            partials, reason = differentiate_expression_output_partials(
                f["expression"],
                species_cref=species_map,
                observable_cref=obs_map,
                param_cref=param_map,
                function_cref=func_map,
                deadline=deadline,
            )
        except _DerivationBudgetExceeded:
            budget_reason = _output_sens_budget_reason(
                f"derived {n_done} of {len(relevant)} functions", n_steps
            )
            func_infos.append(
                {"name": name, "status": "unsupported", "reason": budget_reason, "partials": None}
            )
            continue
        n_done += 1
        if reason is not None:
            func_infos.append(
                {"name": name, "status": "unsupported", "reason": reason, "partials": None}
            )
            continue
        bad = next(
            (
                pn
                for pn in partials["param"]
                if pn not in primary_param_names and derived_expansion.get(pn) is None
            ),
            None,
        )
        if bad is not None:
            func_infos.append(
                {
                    "name": name,
                    "status": "unsupported",
                    "reason": f"references derived parameter {bad!r} whose "
                    "primary-parameter Jacobian could not be derived",
                    "partials": None,
                }
            )
            continue
        func_infos.append({"name": name, "status": "ok", "reason": None, "partials": partials})

    # Transitive unsupported: an ok function with a nonzero partial w.r.t. an
    # unsupported function is itself unsupported (its NaN would propagate
    # silently). Propagate in dependency order so deps are final when reached.
    # An ok function only references functions inside the closure, so a referenced
    # function is never "skipped" — only "ok" or "unsupported".
    for i in _topological_function_order(functions):
        info = func_infos[i]
        if info["status"] != "ok":
            continue
        for dep in info["partials"]["function"]:
            j = name_to_idx.get(dep)
            if j is not None and func_infos[j]["status"] == "unsupported":
                info["status"] = "unsupported"
                info["partials"] = None
                info["reason"] = f"depends on unsupported function {dep!r}"
                break

    if budget_reason is not None:
        # GH #97: a build that quietly turned every d(function)/dθ into a NaN is
        # not something to discover at selection time. Said once here, with the
        # override, in addition to the per-function reason the Result raises.
        _notices.log(
            logger,
            "sens.output_budget",
            "Expression output sensitivities: %s. The functions derived before the "
            "deadline are unaffected; the rest raise this reason when selected.",
            budget_reason,
        )

    return {
        "decline": None,
        "func_infos": func_infos,
        "param_map": param_map,
        "species_map": species_map,
        "obs_map": obs_map,
        "func_map": func_map,
        "param_idx_by_name": param_idx_by_name,
        "primary_param_names": primary_param_names,
        "derived_expansion": derived_expansion,
        "tfun_call_by_name": tfun_call_by_name,
        # Issue #2101: the cut depends on the machine, so an artifact emitted
        # from this analysis is not cached under the model's key.
        "budget_cut": budget_reason is not None,
        **base,
    }


def output_sens_support(model) -> dict[str, str | None]:
    """``{function_name: unsupported_reason_or_None}`` for #198 expression output
    sensitivities, from the same analysis the C emitter uses.

    A ``None`` value means the function's output sensitivity is computed by the
    codegen ``.so``; a string is the actionable reason it is not (an unsupported
    construct, a table function, or a whole-model decline). Threaded onto the
    :class:`Result` by the Simulator so a selector can fail loudly with the
    specific reason instead of a bare empty-block error.
    """
    return _support_of_analysis(_analyze_output_sens(model))


def _support_of_analysis(analysis: dict) -> dict[str, str | None]:
    if analysis["decline"] is not None:
        return {f["name"]: analysis["decline"] for f in analysis["functions"]}
    return {info["name"]: info["reason"] for info in analysis["func_infos"]}


def _emit_obs_sens_lines(
    observables: list,
    av_factor: dict,
    av_param: dict,
    ss: str,
    out: str,
    *,
    column_param: str | None = None,
) -> list[str]:
    """C lines computing ``out[j] = Σ_i c_ji·ss[i]`` — the linear observable
    output sensitivity for one sensitivity column whose species derivatives are
    in ``ss`` (``dx_i/dθ``). The coefficient ``c_ji`` folds the GroupEntry factor
    and the GH #75 amount-volume scaling identically to ``_emit_observable_lines``
    and the #197 C++ runtime path, so observable and expression sensitivities
    stay consistent — including issue #170 stage 2's live ``factor*p[k]`` form.

    ``column_param`` (issue #170 stage 3) is a C expression naming *which*
    parameter this column differentiates. When the coefficient ``c_ji`` is itself
    a writable compartment size — an amount-valued species, whose observable is
    quoted in amounts — that column carries the direct ``∂c_ji/∂V·x_i`` on top of
    the chain rule, and this is what selects it at run time. Omitted (or a model
    with no live amount factor) ⇒ not one extra emitted line, so every model
    without an hOSU species on a writable size keeps its text.
    """
    lines = []
    for j, o in enumerate(observables):
        entries = o["entries"]
        if not entries:
            lines.append(f"        {out}[{j}] = 0.0;")
            continue
        terms = []
        direct: dict[int, list[str]] = {}
        for sp_idx, factor in entries:
            if sp_idx in av_param:
                pref = "" if factor == 1.0 else _c_scalar(factor) + "*"
                terms.append(f"{pref}p[{av_param[sp_idx]}]*{ss}[{sp_idx}]")
                if column_param is not None and factor != 0.0:
                    direct.setdefault(av_param[sp_idx], []).append(f"{pref}y[{sp_idx}]")
                continue
            coef = factor * av_factor.get(sp_idx, 1.0)
            if coef == 1.0:
                terms.append(f"{ss}[{sp_idx}]")
            else:
                terms.append(f"{_c_scalar(coef)}*{ss}[{sp_idx}]")
        lines.append(f"        {out}[{j}] = {' + '.join(terms)};")
        for k, parts in sorted(direct.items()):
            lines.append(f"        if ({column_param} == {k})")
            lines.append(f"            {out}[{j}] += {' + '.join(parts)};")
    return lines


def generate_output_sens_from_model(model) -> str | None:
    """Emit ``bngsim_codegen_output_sens`` — the compiled observable + expression
    output-sensitivity evaluator (GH #198).

    At each output row of the cold (CVODES sensitivity) path the simulator hands
    this function the per-column state sensitivities ``state_sens[c][i] =
    dx_i/dθ_c`` (the parameter-axis ``dx/dp`` columns followed by the IC-axis
    ``dx/dY(0)`` columns), and it fills ``func_sens_out[c*N_FUNC + m] =
    d func_m/dθ_c`` via the chain rule

        df/dθ = Σ_i ∂f/∂x_i·dx_i/dθ + Σ_j ∂f/∂obs_j·dobs_j/dθ
              + Σ_k ∂f/∂p_k·dp_k/dθ + Σ_m ∂f/∂f_m·df_m/dθ.

    Observable derivatives ``dobs_j/dθ = Σ_i c_ji·dx_i/dθ`` are recomputed
    internally (and written to ``obs_sens_out`` when non-NULL) since the function
    derivatives depend on them. The parameter term is the Kronecker-δ plus the
    derived-parameter chain (``plist[c]`` selects the differentiated parameter;
    IC columns carry the sentinel ``>= N_PARAMS`` and skip it). ``obs[]`` / ``func[]``
    are recomputed with the SAME emitters as the RHS/value codegen so derivative
    and value never diverge.

    Returns ``None`` (⇒ no symbol; expression selectors raise) when
    :func:`_analyze_output_sens` declines (no functions / embedded tfun).
    Unsupported functions are emitted with a ``NaN`` sentinel so a result is never
    silently wrong; the Result raises the targeted reason at selection time. A
    function that reads ``rateOf`` is one of them: its value is recomputed here
    with each rate read as ``NAN``, since there is no live derivative to read,
    and no supported function reads that value (issue #787).
    """
    analysis = _analyze_output_sens(model)
    if analysis["decline"] is not None:
        return None

    func_infos = analysis["func_infos"]
    species = analysis["species"]
    observables = analysis["observables"]
    functions = analysis["functions"]
    tfun_call_by_name = analysis["tfun_call_by_name"]
    param_map = analysis["param_map"]
    species_map = analysis["species_map"]
    obs_map = analysis["obs_map"]
    func_map = analysis["func_map"]
    param_idx_by_name = analysis["param_idx_by_name"]
    primary_param_names = analysis["primary_param_names"]
    derived_expansion = analysis["derived_expansion"]

    n_obs = len(observables)

    species_idx = {n: i for i, n in enumerate(s["name"] for s in species)}
    obs_idx = {o["name"]: j for j, o in enumerate(observables)}
    func_idx = {f["name"]: i for i, f in enumerate(functions)}

    av_factor, av_param = _amount_volume_factors(species)

    # Value recomputation (same emitters as the RHS / value codegen). A rate
    # (rateOf) is read as NAN: the function that reads one is unsupported, and
    # so is every function whose derivative would read its value, so the NAN
    # reaches no row that is not NaN already. Left as it is, the token is an
    # undeclared name in C.
    obs_value_lines = (
        _emit_observable_lines(observables, av_factor, av_param) if observables else []
    )
    no_rates = (
        {f"{_RATEOF_PREFIX}{s['name']}": "NAN" for s in species}
        if any(_RATEOF_PREFIX in f["expression"] for f in functions)
        else None
    )
    func_value_lines = _emit_function_lines(
        functions, tfun_call_by_name, param_map, species_map, obs_map, func_map, no_rates
    )

    # Parameter-axis contributions, grouped by the differentiated parameter index
    # K so the switch in bngsim_output_sens_dfdp mirrors bngsim_dfdp: a direct
    # δ term for every parameter a function references (primary or derived), plus
    # the derived chain through each derived param's primaries.
    contributions_by_k: dict[int, list[tuple[int, str]]] = {}
    for m, info in enumerate(func_infos):
        if info["status"] != "ok":
            continue
        for pname, dpartial in info["partials"]["param"].items():
            contributions_by_k.setdefault(param_idx_by_name[pname], []).append((m, dpartial))
            if pname not in primary_param_names:
                for primary, dpd in derived_expansion[pname].items():
                    contributions_by_k.setdefault(param_idx_by_name[primary], []).append(
                        (m, f"({dpartial}) * ({dpd})")
                    )

    lines: list[str] = []
    _emit = lines.append

    _emit("/* GH #198 - observable + expression output sensitivities. Reuses the")
    _emit("   RHS CodegenUserData typedef and N_* macros (appended after the RHS). */")
    _emit("")
    # df/dp helper: per-function param-axis contribution for parameter iP.
    _emit("static void bngsim_output_sens_dfdp(int iP, double t, const double* y,")
    _emit("                                    const double* p, const double* obs,")
    _emit("                                    const double* func, double* dfdp_out) {")
    _emit("    (void)t; (void)y; (void)p; (void)obs; (void)func;")
    _emit("    for (int _m = 0; _m < N_FUNC; ++_m) dfdp_out[_m] = 0.0;")
    _emit("    switch (iP) {")
    for k in sorted(contributions_by_k):
        _emit(f"    case {k}:")
        for m, c_expr in contributions_by_k[k]:
            for ln in _lazy_joined(f"        dfdp_out[{m}] += {c_expr};"):
                _emit(ln)
        _emit("        break;")
    _emit("    default:")
    _emit("        break;")
    _emit("    }")
    _emit("}")
    _emit("")

    _finite_law_term_at = len(lines)
    _emit(
        "BNGSIM_EXPORT int bngsim_codegen_output_sens(double t, const double* y, const double* p,"
    )
    _emit("                               const double* const* state_sens, const int* plist,")
    _emit("                               int n_sens, double* obs_sens_out,")
    _emit("                               double* func_sens_out, void* user_data) {")
    _emit("    CodegenUserData* data = (CodegenUserData*)user_data;")
    _emit("    (void)t; (void)y; (void)p; (void)data; (void)obs_sens_out;")
    _emit("")
    # Recompute obs[]/func[] from (y, p, t) — byte-consistent with the values.
    for ln in obs_value_lines:
        _emit(ln)
    for ln in func_value_lines:
        _emit(ln)
    _emit("")
    if n_obs > 0:
        _emit(f"    double obs_sens_c[{n_obs}];")
    _emit("    double dfdp[N_FUNC];")
    _emit("    for (int _c = 0; _c < n_sens; ++_c) {")
    _emit("        const double* ss = state_sens[_c];")
    _emit("        double* fs = func_sens_out + (size_t)_c * N_FUNC;")
    if n_obs > 0:
        for ln in _emit_obs_sens_lines(
            observables,
            av_factor,
            av_param,
            ss="ss",
            out="obs_sens_c",
            # (#170 stage 3) An IC column carries the params.size() sentinel here,
            # so it matches no compartment index and takes no direct term —
            # correct: ∂obs/∂x_k(0) holds the volume fixed.
            column_param="plist[_c]",
        ):
            _emit(ln)
        _emit("        if (obs_sens_out) {")
        _emit("            for (int _j = 0; _j < N_OBS; ++_j)")
        _emit("                obs_sens_out[(size_t)_c * N_OBS + _j] = obs_sens_c[_j];")
        _emit("        }")
    # obs[] is only declared when the model has observables; with none, no
    # function (hence no parameter partial) references it, so NULL is safe.
    _obs_arg = "obs" if n_obs > 0 else "NULL"
    _emit("        if (plist[_c] >= 0 && plist[_c] < N_PARAMS)")
    _emit(f"            bngsim_output_sens_dfdp(plist[_c], t, y, p, {_obs_arg}, func, dfdp);")
    _emit("        else")
    _emit("            for (int _m = 0; _m < N_FUNC; ++_m) dfdp[_m] = 0.0;")
    # Per-function chain rule in dependency order so fs[l] is set before use.
    # "skipped" functions (outside the user closure) are left at the caller's
    # zero (func_sens_out must be zeroed on entry) and filtered out downstream.
    for m in _topological_function_order(functions):
        info = func_infos[m]
        if info["status"] == "skipped":
            continue
        if info["status"] == "unsupported":
            _emit(f"        fs[{m}] = NAN;  /* {info['name']}: unsupported */")
            continue
        partials = info["partials"]
        terms: list[str] = []
        for sname, c_expr in partials["species"].items():
            terms.append(_output_sens_term(c_expr, f"ss[{species_idx[sname]}]", f"func[{m}]"))
        for oname, c_expr in partials["observable"].items():
            terms.append(_output_sens_term(c_expr, f"obs_sens_c[{obs_idx[oname]}]", f"func[{m}]"))
        terms.append(f"dfdp[{m}]")
        for fname, c_expr in partials["function"].items():
            terms.append(_output_sens_term(c_expr, f"fs[{func_idx[fname]}]", f"func[{m}]"))
        for ln in _lazy_joined(f"        fs[{m}] = {' + '.join(terms)};  /* {info['name']} */"):
            _emit(ln)
    _emit("    }")
    _emit("    return 0;")
    _emit("}")
    # Issue #1939: the helper goes in only where a term reads it, so a model
    # with no such term keeps the source it had.
    if any("bngsim_finite_law_term(" in ln for ln in lines[_finite_law_term_at:]):
        lines[_finite_law_term_at:_finite_law_term_at] = [*_FINITE_LAW_TERM_C, ""]
    return "\n".join(lines) + "\n"


def generate_combined_from_model(
    model, emit_output_sens: bool = False, emit_sens_rhs: bool = True
) -> tuple[str, bool]:
    """Generate combined RHS + sensitivity RHS from a built model.

    Returns ``(c_source, has_sens_rhs)``. Every codegen build goes through here
    since #803, ``.net`` and BNGL models included.

    The analytical Jacobian callback (``bngsim_codegen_jac`` dense, GH #76 Task 4,
    or ``bngsim_codegen_jac_sparse`` CSC, GH #162) and the output evaluator
    (``bngsim_codegen_outputs``, GH #136) are appended when the model qualifies
    (see ``generate_jacobian_from_model`` / ``generate_outputs_from_model``); both
    reuse the RHS block's
    ``CodegenUserData`` typedef and ``N_*`` macros, so they are emitted after the
    RHS. A ``None`` from either emitter simply omits that symbol — the simulator
    then keeps the interpreted analytical / FD Jacobian and the interpreted
    output-recording path, respectively. ``has_sens_rhs`` reflects only the
    sensitivity RHS, unchanged by the Jacobian or output emitters.

    The expression output-sensitivity evaluator (``bngsim_codegen_output_sens``,
    GH #198) is appended only when ``emit_output_sens`` is set (a sensitivity run),
    because its build-time expression differentiation is expensive on large
    functional models and is wasted when no sensitivity is requested. It is
    independent of ``has_sens_rhs`` — it consumes whatever state sensitivities
    CVODES produced (analytical sens RHS or internal FD).

    GH #67: the sensitivity RHS is asked for Functional rate laws too. The gate is
    per **model**, not per requested parameter — ``CVodeSensInit1`` installs one
    callback for every sensitivity column, so there is nothing finer to key on —
    and it is ``generate_sens_from_model``'s own: it emits only when every
    Functional law it must differentiate is smooth algebra, and declines (loudly,
    to CVODES' difference quotient) on the ``if()``/comparison class GH #68 owns
    and on the non-smooth builtins that are permanently out of scope. Set
    ``BNGSIM_NO_FUNCTIONAL_SENS_RHS=1`` to force the pre-#67 behaviour — a
    Functional model back on the difference quotient — for an A/B.

    ``emit_sens_rhs`` (issues #209, #217) is the *policy* half of that gate, as
    opposed to the hatch's process half: a plain ODE run installs no sensitivities,
    so emitting a sensitivity RHS at all is wasted — ~17 s of codegen and +24.9 MB
    of ``.so`` on ``BIOMD0000000496`` for the Functional half #209 gated, and 55.6%
    of the source on the largest ``.net`` models for the Elementary half #217 added.
    Note it gates the *call*, not just its ``functional`` argument: passing
    ``functional=False`` still emits an all-Elementary model's sensitivity RHS,
    which is exactly the half that was left behind. ``prepare_model_codegen`` and
    ``prepare_model_codegen_source`` resolve it through :func:`want_sens_rhs` and
    carry it in the cache key; it defaults to True here so a direct caller still
    measures what the emitter *can* do.
    """
    rhs_code = generate_rhs_from_model(model)
    sens_code = (
        generate_sens_from_model(
            model,
            functional=functional_sens_rhs_enabled(),
            emit_term_scale=bool(getattr(model, "_want_output_sens", False)),
        )
        if emit_sens_rhs
        else None
    )
    jac_code = generate_jacobian_from_model(model)
    outputs_code = generate_outputs_from_model(model)
    parts = [rhs_code]
    if sens_code is not None:
        parts.append(sens_code)
    if jac_code is not None:
        parts.append(jac_code)
    if outputs_code is not None:
        parts.append(outputs_code)
    if emit_output_sens:
        output_sens_code = generate_output_sens_from_model(model)
        if output_sens_code is not None:
            parts.append(output_sens_code)
    return "\n".join(parts), sens_code is not None


def _canon_update(h, obj) -> None:
    """Feed *obj* into the hasher *h* as a canonical, injective byte stream.

    Every value is type-tagged and every variable-length one is length-prefixed,
    so no two distinct structures can produce the same bytes. That is not
    pedantry: without the length prefix ``{"a": "b:c"}`` and ``{"a:b": "c"}``
    serialize alike, and a collision in the codegen cache key loads the wrong
    ``.so`` — silent numerical corruption rather than a slow build.

    Floats go in as their IEEE-754 bit pattern rather than ``repr``: exact by
    construction, and it keeps ``-0.0`` apart from ``0.0``. ``bool`` is matched
    before ``int`` because it is a subclass of it. Dict keys are sorted, so
    Python's insertion order never reaches the digest, and an unhandled type
    raises instead of silently hashing its ``id()``.
    """

    def tagged(tag: bytes, payload: bytes) -> None:
        h.update(tag)
        h.update(str(len(payload)).encode())
        h.update(b":")
        h.update(payload)

    if obj is None:
        h.update(b"n")
    elif obj is True:
        h.update(b"T")
    elif obj is False:
        h.update(b"F")
    elif isinstance(obj, int):
        tagged(b"i", str(obj).encode())
    elif isinstance(obj, float):
        h.update(b"f")
        h.update(struct.pack("<d", obj))
    elif isinstance(obj, str):
        tagged(b"s", obj.encode("utf-8"))
    elif isinstance(obj, bytes):
        tagged(b"y", obj)
    elif isinstance(obj, (list, tuple)):
        h.update(b"[")
        h.update(str(len(obj)).encode())
        h.update(b":")
        for item in obj:
            _canon_update(h, item)
    elif isinstance(obj, dict):
        h.update(b"{")
        h.update(str(len(obj)).encode())
        h.update(b":")
        for key in sorted(obj):
            _canon_update(h, key)
            _canon_update(h, obj[key])
    elif hasattr(obj, "shape") and hasattr(obj, "tolist"):
        # A pybind11 accessor returning a numpy array rather than a list —
        # ``codegen_jacobian_plan()["col_ptrs"]`` is one, on every model routed
        # to the sparse Jacobian. Tagged with dtype and shape as well as the
        # values, so a reshape or a widening cannot pass unnoticed.
        h.update(b"a")
        _canon_update(h, str(obj.dtype))
        _canon_update(h, tuple(obj.shape))
        _canon_update(h, obj.tolist())
    else:
        raise TypeError(f"codegen cache key cannot serialize {type(obj).__name__}")


# The values the model-based cache key deliberately drops. Everything else
# codegen_data() carries is structure the emitters read; a parameter's current
# VALUE is not — the whole design of the generated C is that parameters are read
# from the runtime ``p[]`` array rather than baked as literals (see this module's
# docstring), which is exactly what lets one .so serve every point of a fit.
# Dropping it is what makes the key stable across a parameter scan; the one path
# by which a value *can* still reach the emitted source — the issue #68
# switch-condition gate — is carried as a verdict by switch_gate_cache_digest.
# A declared initialAmount is exported for make_subset_model; no emitter reads
# it, and as a value it would split one source into a key per initial condition.
#
# The core's ``codegen_key_stream`` leaves the same two out (issue #820); these
# are what :func:`_codegen_key_stream_reference` leaves out, and the test that
# holds the two streams equal holds the two lists equal.
_CODEGEN_KEY_DROPPED_PARAM_FIELDS = ("value",)
_CODEGEN_KEY_DROPPED_SPECIES_FIELDS = ("initial_amount",)


class _ByteSink:
    """A stand-in for a hasher that keeps what it is fed."""

    __slots__ = ("parts",)

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def update(self, b: bytes) -> None:
        self.parts.append(bytes(b))


def _codegen_key_stream_reference(core) -> bytes:
    """The bytes the structural key hashes for the model's structure, made by
    walking the accessors' Python dicts (the key's own route before issue #820).

    The core writes the same bytes from its own walk (``codegen_key_stream``),
    about 30 times faster on a large model (0.1 s against 3.4 s at 58k
    reactions; this walk is slower than the key's own was, since it keeps the
    bytes rather than feeding a hasher), and this is kept as what
    that is checked against; it is also the key's route on a core without it.
    """
    data = dict(core.codegen_data())
    data["parameters"] = [
        {k: v for k, v in p.items() if k not in _CODEGEN_KEY_DROPPED_PARAM_FIELDS}
        for p in data["parameters"]
    ]
    data["species"] = [
        {k: v for k, v in sp.items() if k not in _CODEGEN_KEY_DROPPED_SPECIES_FIELDS}
        for sp in data["species"]
    ]
    sink = _ByteSink()
    _canon_update(sink, data)
    _canon_update(sink, core.codegen_jacobian_plan())
    _canon_update(sink, core.functional_jacobian_context())
    return b"".join(sink.parts)


def compute_model_codegen_hash(
    model, *, emit_output_sens: bool = False, emit_sens_rhs: bool = True
) -> str:
    """Compute the model-based codegen cache key from model STRUCTURE (issue #174).

    The key the compiled ``.so`` is cached under, for the model-based path
    (SBML/Antimony, and any :class:`~bngsim.Model` built through
    ``ModelBuilder``). It is derived from cheap O(model) reads — a few C++
    accessors — and never generates source, so a warm cache resolves without
    paying the RHS/sensitivity derivation that dominates ``Simulator``
    construction (97% of it on ``Smith_BMCSystBiol2013``). That is the whole
    point of the issue: hashing the generated source made the cache skip only
    the ``cc`` compile.

    The inputs are exactly what ``generate_combined_from_model`` and everything
    it calls read off the model:

    * ``codegen_data()`` minus each parameter's current *value* (see
      ``_CODEGEN_KEY_DROPPED_PARAM_FIELDS``) and each species' declared
      ``initial_amount`` (``_CODEGEN_KEY_DROPPED_SPECIES_FIELDS``) — this carries the attachment
      vector ``is_const``, which is live state a ``set_param`` on a derived
      parameter moves (issue #188) and which the source genuinely depends on;
    * ``codegen_jacobian_plan()`` — including ``available``, so a model whose
      analytical Jacobian has not been attached yet never shares a key with the
      same model after ``prepare_analytical_jacobian``;
    * ``functional_jacobian_context()`` — the rate-law text the Functional
      derivation differentiates;
    * the emit decisions: ``emit_output_sens`` (the caller's ``_want_output_sens``),
      ``emit_sens_rhs`` (issues #209/#217) **and, separately, whether the GH #67
      Functional extension of it is permitted**, the GH #90 budget,
      ``BNGSIM_NO_CODEGEN_JAC``, and the *resolved* chunking policy (resolved, so
      ``on`` and ``true`` do not make two keys for one source);
    * :func:`bngsim._switch_sensitivity.switch_gate_cache_digest` — the one
      verdict in the pipeline that reads parameter values and species initial
      concentrations.

    ``_CODEGEN_CACHE_KEY`` is mixed in first, so an emitter edit invalidates
    every key here whether or not ``_CODEGEN_VERSION`` was bumped (issue #51).
    Note this key closes the hole that constant's docstring names: a C++ change
    that alters ``codegen_data()`` is not in the source digest, but the data
    itself is now in the key.
    """
    from bngsim._switch_sensitivity import switch_gate_cache_digest

    core = model._core if hasattr(model, "_core") else model
    # Written by the core from the walk that builds the three accessors' dicts
    # (issue #820), so a field of theirs the generator reads cannot be missing
    # from it. Walking the dicts here instead cost ~40 Python-level steps a
    # reaction. A throw from the core is not caught here: the callers key on the
    # generated source instead (#174's fallback).
    key_stream = getattr(core, "codegen_key_stream", None)
    stream = key_stream() if key_stream is not None else _codegen_key_stream_reference(core)

    # RESOLVED decisions, not the raw hatches: BNGSIM_NO_CODEGEN_JAC changes
    # nothing for a model whose analytical Jacobian is not complete anyway, and
    # a chunking threshold changes nothing for a model below it. Folding the raw
    # env in would split those into two keys for one source — a cache miss, not a
    # collision, but a free one to avoid. (The plan's ``available`` is
    # ``analytical_jacobian_complete``, and codegen_data() has a reaction per
    # reaction.)
    want_jac = (
        bool(core.analytical_jacobian_complete) and os.environ.get("BNGSIM_NO_CODEGEN_JAC") != "1"
    )
    chunk = _should_chunk(core.n_reactions)

    h = hashlib.sha256()
    h.update(_CODEGEN_CACHE_KEY.encode())
    h.update(b"\0model_structural_v1\0")
    h.update(stream)
    # Two booleans, not one. Until #217 they could be collapsed into the single
    # conjunction ``emit and enabled``, because "nobody asked" and "the GH #67
    # hatch is set" both emitted the same source: no Functional ∂f/∂p, and an
    # Elementary sensitivity RHS either way. Now that the gate covers the
    # Elementary half too they are different sources for an Elementary model — no
    # symbol at all against the symbol present — so collapsing them would hand a
    # sensitivity run the plain artifact with ``bngsim_codegen_sens_rhs`` silently
    # missing, which is the issue #51 inertness trap this key exists to prevent.
    _canon_update(
        h,
        (
            bool(emit_output_sens),
            bool(emit_sens_rhs),
            bool(emit_sens_rhs) and functional_sens_rhs_enabled(),
            _sens_budget_cache_tag(),
            want_jac,
            chunk,
            _chunk_block_size() if chunk else None,
        ),
    )
    _canon_update(h, switch_gate_cache_digest(core))
    return h.hexdigest()[:16]


# ─── Codegen wall-time recorder (T0.3) ─────────────────────────────────────────
#
# The rr_parity harness used to reconstruct codegen time by running a model
# twice and subtracting (slow + noisy). Instead, each prepare_* entry point below
# records the wall seconds it actually spent — the cc compile for the .so paths, a
# few stat()s on a cache hit, source generation for the JIT paths — so a single
# run exposes the setup cost directly. This is pure setup instrumentation: the
# per-step RHS/Jacobian hot path is never touched. The value is stashed on the
# Model (the unambiguous owner, surviving the load → construct → run handoff) and
# mirrored to a thread-local so the .net-path entry points (which take a path, not
# a Model) can still surface their time to the constructing Simulator.
_codegen_timing = threading.local()


def _record_codegen_sec(
    model, sec: float, cache_hit: bool | None = None, sens_decline: str | None = None
) -> None:
    """Record the most recent codegen wall time, whether the compiled .so was
    reused from the on-disk cache, and why the analytic sensitivity RHS was
    declined — on this thread, and on ``model`` when one is available (model-based
    prepare paths).

    ``cache_hit`` is ``True`` when ``get_cached_so`` resolved an
    existing .so without recompiling, ``False`` when a fresh ``cc`` compile ran,
    and ``None`` when no .so was involved at all (the MIR source-only paths, or a
    codegen failure). This is the definitive cache signal — not inferred from the
    wall time, which a model-based cache hit still spends on source generation.

    ``sens_decline`` is the reason this build fell back to CVODES' internal
    difference quotient, or ``None`` when it did not (issue #438). It is recorded
    on every call, including as ``None``, so a later plain build of the same model
    cannot leave an earlier build's decline standing."""
    _codegen_timing.last_sec = float(sec)
    _codegen_timing.last_cache_hit = cache_hit
    _codegen_timing.last_sens_decline = sens_decline
    if model is not None:
        # Defensive: every Model carries these slots, but a caller that somehow
        # passes a slotted object without them should not break codegen.
        with contextlib.suppress(AttributeError, TypeError):  # pragma: no cover
            model._codegen_sec = float(sec)
            model._codegen_cache_hit = cache_hit
            model._codegen_sens_decline = sens_decline


def last_codegen_sec() -> float:
    """Wall seconds the most recent ``prepare_*`` codegen on this thread spent
    (``0.0`` if none has run). See :attr:`bngsim.Simulator.last_codegen_sec`."""
    return float(getattr(_codegen_timing, "last_sec", 0.0))


def last_sens_rhs_decline() -> str | None:
    """Why the most recent ``prepare_*`` on this thread declined the analytic
    sensitivity RHS, or ``None`` when it did not decline (issue #438).

    See :attr:`bngsim.Simulator.sens_rhs_decline_reason`, which is what publishes
    it. The returned string carries the reason's class, so an uncompensated
    crossing — where the difference quotient answers a different question rather
    than the same one more slowly — stays distinguishable from a merely slower
    fallback.
    """
    return getattr(_codegen_timing, "last_sens_decline", None)


def last_codegen_cache_hit() -> bool | None:
    """Whether the most recent ``prepare_*`` codegen on this thread reused a cached
    .so (``True``), compiled fresh (``False``), or involved no .so (``None``). See
    :attr:`bngsim.Simulator.codegen_cache_hit`."""
    return getattr(_codegen_timing, "last_cache_hit", None)


def _record_codegen_error(exc: BaseException | None) -> None:
    """Record WHY the most recent model-path ``prepare_*`` returned ``None``.

    The two model-path entry points swallow every exception and return ``None``,
    because most callers want "no codegen available, fall back to the interpreted
    RHS" rather than a traceback. That conflates two very different conditions
    under one sentinel: codegen **declined** the model (nothing to compile), and
    codegen **failed** (a compile timeout on a huge translation unit, a cc error,
    an unreadable cache). A caller that must tell them apart — the forward-
    sensitivity path, which refuses either way but for opposite reasons — has no
    way to, and the refusal it emits ends up asserting a cause it never checked.

    ``BIOMD0000000608`` is the case that made this concrete: a 66.6 MB C source
    that generated fine and then blew a 600 s compile budget was reported as
    "its rate laws could not be differentiated to closed form".
    """
    _codegen_timing.last_error = exc


def _record_codegen_decline(reason: str | None) -> None:
    """Record why the most recent model-path ``prepare_*`` declined the model, as
    :func:`_record_codegen_error` records why one failed.

    A caller reporting a ``None`` used to infer the decline from a missing error,
    which named the one decline that existed (issue #621, a cyclic function graph)
    and would have named it for any decline added later. Recorded, the reason is
    the decline's own.
    """
    _codegen_timing.last_decline = reason


def last_codegen_decline() -> str | None:
    """Why the most recent model-path ``prepare_*`` on this thread declined the
    model, or ``None`` when it did not decline. Cleared at the start of every call,
    with :func:`last_codegen_error`."""
    return getattr(_codegen_timing, "last_decline", None)


def last_codegen_error() -> BaseException | None:
    """The exception behind the most recent model-path ``prepare_*`` ``None``, or
    ``None`` when that call declined (or succeeded) without failing.

    Cleared at the start of every model-path ``prepare_*``, so it always describes
    the most recent call on this thread and never a stale one."""
    return getattr(_codegen_timing, "last_error", None)


@_phases.marked("compile")  # generating the source counts as compiling (#2016)
def prepare_model_codegen(model) -> Path | None:
    """Generate C code from a built model, compile, and return .so path.

    This is the main entry point for model-based codegen.
    Works with any model (SBML, Antimony, .net loaded via ModelBuilder).
    Emits combined RHS + analytical sensitivity RHS when every reaction is
    Elementary; otherwise falls back to RHS-only and CVODES uses internal FD.
    Since issues #209/#217 that sensitivity RHS is asked for only on a sensitivity
    run — see :func:`want_sens_rhs` — so a plain ``Simulator(model, method="ode")``
    no longer derives, emits and compiles a ``bngsim_codegen_sens_rhs`` that
    ``CVodeSensInit1`` is never going to install. #209 covered the Functional/MM
    extension (GH #67), the expensive half; #217 the Elementary one, the large half.

    The cache key is **structural** (:func:`compute_model_codegen_hash`, issue
    #174), so a warm cache resolves the ``.so`` from a handful of C++ reads and
    generates no source at all. It used to hash the generated source, which meant
    a hit skipped only the ``cc`` compile — on ``Smith_BMCSystBiol2013`` that left
    97% of ``Simulator`` construction being re-derived per construction, none of
    it dependent on the parameter values a fit is moving.

    Parameters
    ----------
    model : Model
        A built BNGsim model.

    Returns
    -------
    Path or None
        Path to compiled .so, or None if codegen fails.
    """
    # Cleared before the decline below, not after it: a decline records no error,
    # so an earlier failed build's exception would otherwise be what
    # last_codegen_error() reports as the reason for this one.
    _record_codegen_error(None)
    _record_codegen_decline(None)
    # Issue #621 — a cyclic function graph has no emit order; decline so the
    # caller falls back to the interpreted engine, which solves the group.
    try:
        _data = model._core.codegen_data()
        _topological_function_order(list(_data["functions"]), _tfun_call_map(_data))
    except CodegenDeclined as exc:
        logger.debug("codegen declined: %s", exc)
        _record_codegen_decline(str(exc))
        return None
    except Exception:  # noqa: BLE001 - the real emit below reports properly
        pass

    t0 = time.perf_counter()
    cache_hit: bool | None = None
    declines = _reset_sens_declines()
    try:
        emit_output_sens = bool(getattr(model, "_want_output_sens", False))
        # Issue #209: resolved ONCE and handed to both the key and the generator,
        # so the two cannot drift into serving a sens-free .so to a sensitivity
        # run.
        emit_sens_rhs = want_sens_rhs(model)
        model_hash: str | None
        try:
            model_hash = compute_model_codegen_hash(
                model,
                emit_output_sens=emit_output_sens,
                emit_sens_rhs=emit_sens_rhs,
            )
        except Exception as e:
            # The structural key refuses to guess at anything it cannot serialize
            # exactly, because a mis-serialized key loads the wrong .so. That
            # refusal must not take codegen down with it, though: an accessor
            # that grows a return type the canonicalizer does not know would
            # otherwise drop every model-path user onto the interpreted RHS,
            # silently and permanently. Fall back to the pre-#174 key — hashing
            # the generated source, which is always correct and merely slow.
            _notices.log(
                logger,
                "codegen.cache_key_unavailable",
                "Structural codegen cache key unavailable (%s); falling back to hashing "
                "the generated source. Every construction will re-derive it.",
                e,
            )
            model_hash = None

        # Check cache — before generating anything, which is the whole point.
        if model_hash is not None:
            cached = get_cached_so(model_hash)
            if cached is None:
                # Issue #2101: a build of this model that a budget cut in this
                # process, kept by its source's hash. Later builds here take it as
                # they would a hit; a new process derives again.
                cut = _clock_cut_builds.get(model_hash)
                if cut is not None and cut.parent == Path(CACHE_DIR) and cut.exists():
                    cached = cut
            if cached is not None:
                logger.debug("Model codegen cache hit: %s", cached)
                cache_hit = True
                # Issue #438: this is the branch that generates no source, so it is
                # also the branch where the decline would otherwise go unsaid.
                _replay_sens_decline(cached)
                return cached

        # Issue #1544: past the cache, and before generating a source that no
        # toolchain here can build. (The source-hash key needs the source for its
        # lookup, so compile_rhs asks for that one.)
        if model_hash is not None:
            _, broken = _toolchain.check()
            if broken is not None:
                raise CodegenToolchainError(broken)

        from bngsim._jacobian import _budget_cuts

        cuts_before = _budget_cuts()
        c_source, has_sens = generate_combined_from_model(
            model,
            emit_output_sens=emit_output_sens,
            emit_sens_rhs=emit_sens_rhs,
        )
        # Issue #2101: a derivation that ran out of its wall-clock budget made a
        # source another machine, or this one under less load, would not have.
        # Kept under the model's key, it was served to every later build there,
        # which then never derived again. Keyed by its source instead, it is
        # still reused where a build cuts the same way, and the model's key is
        # left for the build that completes.
        cut_key = None
        if model_hash is not None and _clock_cut_build(model, cuts_before, emit_output_sens):
            cut_key, model_hash = model_hash, None
        if model_hash is None:
            # Its own namespace, so a source-keyed artifact is never handed to a
            # structural-key lookup or the other way round.
            model_hash = "src_" + hashlib.sha256(c_source.encode()).hexdigest()[:16]
            cached = get_cached_so(model_hash)
            if cached is not None and cut_key is not None:
                _clock_cut_builds[cut_key] = cached
            if cached is not None:
                logger.debug("Model codegen cache hit (source-hash fallback): %s", cached)
                cache_hit = True
                # Nothing to replay: this branch DID generate the source, so any
                # decline was reported on the way here. Reading the note as well
                # would report the same one twice.
                return cached
        if has_sens:
            logger.info(
                "Model codegen: combined RHS + sensitivity RHS (%d chars)",
                len(c_source),
            )
        elif not emit_sens_rhs:
            # Issue #209 — distinguish "this model cannot be differentiated" from
            # "nobody asked". Reading the old message on a plain run and concluding
            # the model had declined is exactly the confusion this costs. No longer
            # conditioned on the GH #67 hatch (issue #217): with the hatch set and
            # nobody asking, the reason there is no sensitivity RHS is still that
            # nobody asked.
            logger.info(
                "Model codegen: RHS only (no sensitivity requested, %d chars)",
                len(c_source),
            )
        else:
            logger.info(
                "Model codegen: RHS only (Functional/MM model, %d chars)",
                len(c_source),
            )
        cache_hit = False
        # Issue #1004: whether the artifact is this build's own. Another process
        # may have installed one under this key since the lookup above, cut
        # elsewhere by its own budget; compile_rhs then hands that one back, and
        # its note is the one to keep.
        _compile_installs.last = None
        so_path = compile_rhs(c_source, model_hash)
        built_here = getattr(_compile_installs, "last", None) == str(so_path)
        if cut_key is not None:
            _clock_cut_builds[cut_key] = so_path
        if declines and not has_sens:
            # Issue #438: beside the artifact, so the next construction of this
            # model — which will resolve that same .so from the cache without
            # generating a line of source — can still say why it is on the
            # difference quotient.
            write_sens_decline_note(so_path, declines[0])
        if emit_output_sens and built_here:
            # Issue #1004: the map of the analysis this artifact's output
            # sensitivities were emitted from (the model's own, memoized), for
            # the process that is handed the artifact and has made none.
            try:
                emitted = _analyze_output_sens(model)
                support = _support_of_analysis(emitted)
                if support:
                    mark = emitted.setdefault("emitted_mark", _EmittedMark())
                    for path in [k for k, v in _output_sens_emitted.items() if v() is None]:
                        del _output_sens_emitted[path]
                    _output_sens_emitted[str(so_path)] = weakref.ref(mark)
                write_output_sens_support_note(so_path, support, _output_sens_note_key(model))
            except Exception as e:  # noqa: BLE001 - a note, not the build
                logger.debug("Could not work out the output-sensitivity support (%s)", e)
        return so_path
    except CodegenDeclined as exc:
        # Raised while emitting, before anything is compiled (issue #1212).
        logger.debug("codegen declined: %s", exc)
        _record_codegen_decline(str(exc))
        return None
    except CodegenToolchainError as e:
        # Issue #1544: logged once, when the verdict was reached, and not again
        # for every model a broken toolchain refuses.
        logger.debug("Model codegen refused, the toolchain cannot build: %s", e)
        _record_codegen_error(e)
        return None
    except Exception as e:
        _notices.log(logger, "codegen.failed", "Model codegen failed: %s", e)
        _record_codegen_error(e)
        return None
    finally:
        _record_codegen_sec(
            model,
            time.perf_counter() - t0,
            cache_hit,
            declines[0] if declines else None,
        )


@_phases.marked("compile")  # generating the source counts as compiling (#2016)
def prepare_model_codegen_source(model) -> str | None:
    """Generate the combined codegen C source for a built model (GH #78).

    The same combined RHS +
    sensitivity RHS + analytical Jacobian source ``prepare_model_codegen``
    compiles, returned as a string for the in-process MIR micro-JIT. Returns
    ``None`` (matching ``prepare_model_codegen``) if source generation fails.
    """
    # Cleared before the decline, as in prepare_model_codegen.
    _record_codegen_error(None)
    _record_codegen_decline(None)
    # Issue #621 — a cyclic function graph has no emit order; decline so the
    # caller falls back to the interpreted engine, which solves the group.
    try:
        _data = model._core.codegen_data()
        _topological_function_order(list(_data["functions"]), _tfun_call_map(_data))
    except CodegenDeclined as exc:
        logger.debug("codegen declined: %s", exc)
        _record_codegen_decline(str(exc))
        return None
    except Exception:  # noqa: BLE001 - the real emit below reports properly
        pass

    t0 = time.perf_counter()
    declines = _reset_sens_declines()
    try:
        c_source, _ = generate_combined_from_model(
            model,
            emit_output_sens=bool(getattr(model, "_want_output_sens", False)),
            emit_sens_rhs=want_sens_rhs(model),
        )
        return c_source
    except CodegenDeclined as exc:
        logger.debug("codegen declined: %s", exc)
        _record_codegen_decline(str(exc))
        return None
    except Exception as e:
        _notices.log(logger, "codegen.failed", "Model codegen source generation failed: %s", e)
        _record_codegen_error(e)
        return None
    finally:
        _record_codegen_sec(
            model,
            time.perf_counter() - t0,
            sens_decline=declines[0] if declines else None,
        )


@_phases.marked("compile")  # generating the source counts as compiling (#2016)
def prepare_ssa_propensity_lib(
    model, *, force_recompile: bool = False, per_reaction_only: bool = False
) -> str | None:
    """Compile the STRUCTURE-specialized SSA propensity vector to a cached .so.

    ``force_recompile`` (measurement only) deletes any cached ``.so`` first so the
    call pays — and times — the real one-time cc compile rather than a disk-cache
    hit; production callers leave it False (cache reuse is the whole point).

    ``per_reaction_only`` builds nothing for a fully mass-action model: PSA has no
    use for the whole vector (issue #1949).

    GH #190. ``NetworkModel.emit_ssa_propensity_source_structure`` emits one C
    function, ``bngsim_ssa_propensities(const double* x, const double* p, double*
    a)``, that reads each reaction's rate constant from the runtime ``p[]`` array
    (only the structural factor stat·svf is baked). Because no parameter VALUE
    appears in the source, the .so cache key depends only on the model STRUCTURE:
    it compiles ONCE per model and is reused across every parameter point (a fit)
    and every replicate (an ensemble) — no per-point recompile, no value-keyed
    cache explosion. Compiled through the same ``cc -O3`` path the ODE codegen
    uses (``compile_rhs``), content-cached on disk. The cc kernel matches MIR's
    end-to-end (memory-bound in the SSA loop), so this is how bngsim gets the
    RR-parity recompute-all SSA path with NO MIR.

    A model that is not fully mass action (``n_unsupported > 0``), any SBML
    kinetic law that reads a function, gets a per-reaction library instead,
    ``bngsim_ssa_propensity(r, x, p)`` (``bngsim._ssa_rate_c``, issue #2349),
    which both of the engine's loops call for the propensities a firing affects.

    Returns the .so path as a string, or ``None`` when ``_ssa_rate_c`` declines
    the model (a table function, a rate rule, a function that reads the clock,
    ...) or compilation fails (the caller then keeps the interpreted
    ``compute_propensity`` path). The C++ ``SsaSimulator`` makes the final
    eligibility/size decision, and holds a per-reaction library to the
    interpreter before it uses one; this just provides the artifact.
    """
    core = getattr(model, "_core", model)
    if per_reaction_only and core.n_functions == 0:
        return None  # no rate reads one: nothing to generate, 8 ms of text at 58,000 reactions
    try:
        from bngsim._bngsim_core import emit_ssa_propensity_source_structure

        src, n_unsupported = emit_ssa_propensity_source_structure(core)
    except Exception as e:  # noqa: BLE001 - defensive
        if _toolchain.codegen_strict():
            raise _toolchain.strict_refusal("the SSA propensity library", e) from e
        logger.debug("emit_ssa_propensity_source_structure failed: %s", e)
        return None
    tag = b"ssa_propensity_v2_structure"
    if n_unsupported != 0 and src:
        # Issue #2349: a model whose rates read functions gets the per-reaction
        # kernel instead (bngsim._ssa_rate_c), which the engine calls for the
        # propensities a firing affects, or stays interpreted where that declines.
        return _prepare_ssa_rate_lib(core, force_recompile=force_recompile)
    if not src or per_reaction_only:
        return None
    # Content hash (the source fully determines the .so) mixed with the codegen
    # version and a tag, so the propensity .so never collides with an RHS .so and
    # a codegen-behavior bump invalidates stale files. v2 = structure-specialized
    # signature (params runtime arg); invalidates any v1 value-specialized .so.
    h = hashlib.sha256()
    h.update(_CODEGEN_CACHE_KEY.encode())
    h.update(tag)
    h.update(src.encode())
    model_hash = "ssaprop_" + h.hexdigest()[:16]
    if force_recompile:
        cached = get_cached_so(model_hash)
        if cached is not None and cached.exists():
            with contextlib.suppress(OSError):
                cached.unlink()
    try:
        return str(compile_rhs(src, model_hash))
    except Exception as e:
        if _toolchain.codegen_strict():
            raise _toolchain.strict_refusal("the SSA propensity library", e) from e
        if isinstance(e, CodegenToolchainError):
            # Issue #1544: logged once, when the verdict was reached.
            logger.debug("SSA propensity codegen refused, the toolchain cannot build: %s", e)
        else:
            _notices.log(
                logger,
                "codegen.ssa_propensities_interpreted",
                "SSA propensity codegen compile failed (%s); using interpreted propensities",
                e,
            )
        return None


# Structural keys of models whose rates _ssa_rate_c declined, in this process
# (issue #2349): the decline reads the structure only, so a model built again
# (a fit's clones) is not walked again to be declined again.
_SSA_RATE_DECLINED: set[str] = set()


def _ssa_rate_key(core) -> str | None:
    """The per-reaction kernel's cache key, from the model's structure: what
    ``codegen_data_key_stream`` writes (``codegen_data()`` without parameter values
    or initial amounts, which the kernel reads at run time or not at all) and the
    emitter's own source. The Jacobian that ``codegen_key_stream`` adds is left
    out: the kernel reads none of it, and it is derived to be written (issue
    #2371). A warm cache then generates no source, as
    :func:`compute_model_codegen_hash` keys the RHS (issue #174). The propensity
    plan is not hashed: the engine derives it from that same structure, and
    hashing it took 1.6 s on a network of 10,240 reactions. A kernel that a
    change to the engine's derivation left stale is held to the interpreter
    before it is used. None when the model cannot be keyed so; the source is the
    key then."""
    from bngsim import _ssa_rate_c

    try:
        h = hashlib.sha256()
        h.update(_CODEGEN_CACHE_KEY.encode())
        h.update(b"\0ssa_propensity_v2_per_reaction_structural\0")
        h.update(_ssa_rate_c.SOURCE_DIGEST.encode())
        h.update(core.codegen_data_key_stream())
    except Exception as e:  # noqa: BLE001 - keyed on the source instead
        logger.debug("SSA rate kernel: no structural key (%s)", e)
        return None
    return "ssaprop_" + h.hexdigest()[:16]


def _prepare_ssa_rate_lib(core, *, force_recompile: bool = False) -> str | None:
    """:func:`prepare_ssa_propensity_lib` for a model whose rates read functions:
    the per-reaction kernel's library, or None where ``_ssa_rate_c`` declines."""
    from bngsim import _ssa_rate_c

    # Issue #2371: the key only says again what this model, or the one it was
    # cloned from, was told: for 778 reactions it took longer to make than the
    # rest of the constructor.
    if core.ssa_rates_declined and not force_recompile:
        return None
    model_hash = _ssa_rate_key(core)
    if model_hash is not None and not force_recompile:
        if model_hash in _SSA_RATE_DECLINED:
            core.note_ssa_rates_declined()
            return None
        cached = get_cached_so(model_hash)
        if cached is not None:
            return str(cached)
    try:
        src = _ssa_rate_c.emit(core)
    except _ssa_rate_c.Declined as e:
        logger.debug("SSA rate codegen declined: %s", e)
        if model_hash is not None:
            _SSA_RATE_DECLINED.add(model_hash)
        core.note_ssa_rates_declined()
        return None
    except Exception as e:  # noqa: BLE001 - defensive
        if _toolchain.codegen_strict():
            raise _toolchain.strict_refusal("the SSA propensity library", e) from e
        logger.debug("SSA rate codegen failed: %s", e)
        return None
    if model_hash is None:
        h = hashlib.sha256()
        h.update(_CODEGEN_CACHE_KEY.encode())
        h.update(b"ssa_propensity_v1_per_reaction")
        h.update(src.encode())
        model_hash = "ssaprop_" + h.hexdigest()[:16]
    if force_recompile:
        cached = get_cached_so(model_hash)
        if cached is not None and cached.exists():
            with contextlib.suppress(OSError):
                cached.unlink()
    try:
        return str(compile_rhs(src, model_hash))
    except Exception as e:
        if _toolchain.codegen_strict():
            raise _toolchain.strict_refusal("the SSA propensity library", e) from e
        if isinstance(e, CodegenToolchainError):
            logger.debug("SSA propensity codegen refused, the toolchain cannot build: %s", e)
        else:
            _notices.log(
                logger,
                "codegen.ssa_propensities_interpreted",
                "SSA propensity codegen compile failed (%s); using interpreted propensities",
                e,
            )
        return None


def prepare_codegen(net_path: str, model=None, emit_jac: bool = True) -> Path:
    """Compile a ``.net`` model's codegen library and return its path.

    .. deprecated::
        Codegen compiles the model bngsim built, whatever it was loaded from
        (issue #803). Pass ``codegen=True`` to :class:`bngsim.Simulator`, or call
        :func:`prepare_model_codegen` on the loaded model.

    Kept so existing callers keep working, as a thin wrapper: ``model`` (loaded
    from ``net_path`` with :meth:`bngsim.Model.from_net` when not given) goes
    through :func:`prepare_model_codegen`. The ``.net`` file is no longer re-read
    by a codegen parser of its own -- the second reading that disagreed with the
    loader (#784). ``emit_jac`` derives the analytical Jacobian of a model loaded
    here, as ``Simulator`` does, so the compiled one is appended; the solver uses
    it only when its ``jacobian`` asks for an analytical Jacobian. A model the
    caller passes is compiled as it stands and left as it was: its Jacobian is
    appended only if the caller already derived it, as the old path did.

    Raises
    ------
    ValueError
        When ``net_path`` is no ``.net`` file the loader reads (an SBML file,
        which it refuses by name since issue #1498 and used to load as a
        0-species model), or when the model loaded has no species or no
        reactions (GH #101), as the old path did.
    CodegenDeclinedError
        When codegen declines the model. A ``RuntimeError``, as the old path
        raised.
    RuntimeError
        When the build fails, where the old path raised too.
    """
    import warnings

    warnings.warn(
        "bngsim.prepare_codegen(net_path) is deprecated: codegen compiles the built "
        "model. Pass codegen=True to Simulator instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    loaded_here = model is None or not hasattr(model, "_core")
    if loaded_here:
        from bngsim._exceptions import ModelError
        from bngsim._model import Model

        try:
            model = Model.from_net(net_path)
        except ModelError as e:
            # A file that is no .net is refused by the loader, by name (issue
            # #1498). An SBML file used to load as a 0-species model and fail
            # the check below; this wrapper promised a ValueError for it. A .net
            # the loader refuses comes here too, so the message says only that
            # the file did not load, and why.
            from bngsim._exceptions import UsageError

            # usage.invalid_argument is generic, so the loader's own code shows
            # through (issue #1702).
            raise UsageError(
                f"codegen could not load net_path as a BioNetGen .net file: {e}. For "
                "SBML or Antimony models, load the model first and use Simulator(..., "
                "codegen=True) without passing the SBML/XML file as net_path."
            ) from e
    if model.n_species == 0 or model.n_reactions == 0:
        from bngsim._exceptions import UsageError

        raise UsageError(
            "codegen net_path must point to a BioNetGen .net file with non-empty "
            f"species and reactions sections; loaded {net_path!r} as "
            f"{model.n_species} species and {model.n_reactions} reactions. For SBML "
            "or Antimony models, load the model first and use Simulator(..., "
            "codegen=True) without passing the SBML/XML file as net_path."
        )
    if emit_jac and loaded_here:
        model.prepare_analytical_jacobian()
    so_path = prepare_model_codegen(model)
    if so_path is None:
        cause = last_codegen_error()
        if cause is not None:
            from bngsim._exceptions import BngsimError

            # A toolchain verdict keeps its own code: a plain BngsimError takes
            # its cause's (issue #1702).
            failed = BngsimError if isinstance(cause, CodegenToolchainError) else CodegenBuildError
            raise failed(f"codegen build failed for {net_path}: {cause}") from cause
        from bngsim._exceptions import CodegenDeclinedError

        decline = last_codegen_decline()
        if decline is not None:
            # a statement about the model, typed as codegen=True's is (#1313)
            raise CodegenDeclinedError(f"codegen declined {net_path}: {decline}")
        raise CodegenDeclinedError(f"codegen declined {net_path}: no reason was recorded")
    return so_path
