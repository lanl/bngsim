"""Symbolic differentiation of rate-law expressions for the analytical Jacobian
(GH #76).

This module is the **consumer-agnostic symbolic core**. It takes a rate-law
expression written in the engine's ExprTk grammar, differentiates it with
sympy, and returns the partial derivatives. Two facts shape the design:

1. **The interpreted engine syncs live state through *observables*, not species.**
   During CVODE integration only ``obs.total`` is refreshed from the live state
   vector; species ExprTk variables are stale. So an interpreted-engine
   derivative expression must be written in ``{observable, parameter, time}``
   symbols. The canonical primitive this module produces is therefore
   ``∂(rate)/∂(observable_k)`` — every consumer derives from it:

   * interpreted SBML (per-species): ``∂rate/∂x_j = Σ_k ∂rate/∂obs_k · factor_{k→j}``
     keeping observable symbols (live), emitted once per dependent species.
   * interpreted ``.net`` (per-observable): the ``∂rate/∂obs_k`` strings as-is,
     scattered by the C++ callback (which also handles the mass-action species
     factor).
   * **codegen (future):** the *same* ``∂rate/∂obs_k`` sympy expressions, emitted
     as C instead of ExprTk — a separate emitter, no re-derivation. The codegen
     RHS reads ``y[i]`` live, so it can reference the C-generated observable
     intermediates and scatter identically.

2. **Differentiation is separated from emission.** ``differentiate_rate_law``
   returns sympy expressions; ``sympy_to_exprtk`` is the (replaceable) ExprTk
   emitter. A C emitter is the only thing codegen adds.

Robustness contract: every entry point returns ``None`` (never raises) when an
expression cannot be parsed, classified, differentiated, or emitted. The caller
treats ``None`` as "no analytical Jacobian for this reaction" and the model
falls back to the finite-difference Jacobian — exactly the pre-#76 behavior.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Collection

# Reuse the BNGL/ExprTk string rewriters from the codegen path: ``if(c,t,f)`` →
# sympy ``Piecewise`` (issue #27) and the logical-operator rewrite (issues #53,
# #56). Both live in ``_codegen`` so the derived-parameter chain-rule path there
# and this symbolic core share one implementation, with the import going one
# way only.
from bngsim import _notices
from bngsim._codegen import (
    _BUILTIN_CONSTANT_VALUES,
    _PY_KEYWORD_PARAM_NAMES,
    _RATEOF_PREFIX,
    _alias_keyword_param,
    _coerce_booleans_used_as_numbers,
    _normalize_exprtk_operators,
    _psvs_row_divisor,
    _rewrite_logicals,
    _translate_bngl_if_to_piecewise,
    builtin_constant_bindings,
)
from bngsim._expr_c import (
    Folded,
    finite_through,
    folded,
    int_power_c,
    multiplied_power,
    sympy_drops_a_nan,
)
from bngsim._expr_tree import parse

logger = logging.getLogger("bngsim")

# ─── Issue #506: every decline names its reason ───────────────────────────
#
# A model that ends up on the finite-difference Jacobian used to say so on only
# two of its decline paths (the derivation budget, and Max/Min at DEBUG); the
# rest — an un-inlinable function, a parse failure, a symbol that survived
# inlining, a derivative no emitter prints, the C++ attach gate — went silent at
# every level, and a harness could record nothing but the boolean. Each decline
# site now calls _declined(reason, kind=...): one INFO line, and the reason kept on the
# thread so attach_functional_jacobian's caller (Model.prepare_analytical_jacobian)
# can hand it out as Model.analytical_jacobian_status. Thread-local because a
# derivation runs on the thread that loads the model and models load in parallel
# on a pool; the reason is reset at the start of every attach.
_decline_state = threading.local()

# Issue #538: a stable category beside each decline's reason. The reason is
# written for people and embeds the rate law, names and values, and its wording
# changes; a census groups declines by this instead. The C++ attach gate's kinds
# (``NetworkModel.last_functional_jacobian_decline``, issue #536) pass through
# under their own names.
DECLINE_KINDS: dict[str, str] = {
    # Python side (issue #506), one per _declined site.
    "disabled": "BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0 turned the derivation off",
    "no_context": "the model could not provide its functional-Jacobian context",
    "function_cycle": "a rate law's functions refer to each other in a cycle, or nest too deep",
    "written_out": "a rate law written out with its functions is too long, and does not collect",
    "unparsed": "a rate law could not be parsed into sympy",
    "unresolved_symbol": "a symbol survived inlining that is no observable, constant or time",
    # _NONDIFFERENTIABLE_EMITTER_FUNCS is empty today, so nothing records this one.
    "nondifferentiable": "a function no emitter can differentiate is applied to the state",
    "non_emittable": "a derivative carries a node neither emitter can print",
    "nonfinite_derivative": "a derivative folds to a non-finite constant",
    "nonfinite_factor": "a chain-rule factor is non-finite (an unset compartment volume)",
    "unprintable": "a derivative could not be printed as ExprTk",
    "budget": "the derivation ran past its time budget",
    "attach_raised": "the C++ attach raised",
    "unexpected_error": "an unexpected error during derivation",
    # The C++ attach gate (issue #536).
    "fd_mismatch": "the finite-difference self-check found a trustworthy mismatch",
    "nonfinite_entry": "an analytical entry is non-finite where the RHS is finite",
    "term_outside_pattern": "a derivative lands outside the Jacobian sparsity pattern",
    "compile_failed": "a derivative did not compile",
    "bad_reaction_index": "a derived term names a reaction the model does not have",
    "bad_observable_index": "a derived term names an observable the model does not have",
    "baked_volume": "a derivative would bake a writable compartment size into the Jacobian",
    "no_sparsity": "the model has no Jacobian sparsity pattern",
    "gate_unrecorded": "the C++ attach declined without recording why",
    # Model.analytical_jacobian_decline: a decline with no record at all.
    "unrecorded": "no reason was recorded",
}


def _declined(reason: str, *, kind: str, verdict: dict | None = None, log: bool = True) -> None:
    """Record why the analytical Jacobian is declined, and say so at INFO.

    ``kind`` is one of :data:`DECLINE_KINDS`; ``verdict``, for the C++ gate's
    kinds, its fields with the species they name.
    """
    _decline_state.decline = {"kind": kind, "reason": reason, **(verdict or {})}
    if log:
        logger.info(
            "analytical Jacobian: %s; the model runs on the finite-difference Jacobian.",
            reason,
        )


def _reset_decline() -> None:
    _decline_state.decline = None


def last_decline_reason() -> str | None:
    """The reason recorded by the most recent decline on this thread, or ``None``."""
    decline = getattr(_decline_state, "decline", None)
    return decline["reason"] if decline is not None else None


def last_decline() -> dict | None:
    """The most recent decline on this thread as ``{"kind", "reason", ...}``, or
    ``None`` (issue #538)."""
    decline = getattr(_decline_state, "decline", None)
    return dict(decline) if decline is not None else None


def _short(rate_expr: str, limit: int = 80) -> str:
    """A rate law quoted for a log line, elided past ``limit`` characters."""
    return repr(rate_expr if len(rate_expr) <= limit else rate_expr[: limit - 3] + "...")


# Placeholder symbol standing in for ExprTk ``time()`` / ``t()`` while the
# expression lives in sympy. It is a constant w.r.t. species, and the ExprTk
# emitter maps it back to ``time()``.
_TIME_SYM = "_bngsim_time_csymbol"

# The prefix ``_alias_keyword_param`` prepends, taken FROM that function so the
# alias and its inverse cannot drift apart. ``sympy_to_exprtk`` is the only
# emitter that has to undo the alias itself (see ``_print_Symbol``).
_KW_ALIAS_PREFIX = _alias_keyword_param("")

# Python-keyword names that are *literals*, not identifiers — they must never be
# aliased to a parameter symbol (e.g. the ``True`` default in a Piecewise
# condition). Subset of ``_PY_KEYWORD_PARAM_NAMES`` left for sympy to interpret.
_LITERAL_KEYWORDS = frozenset({"True", "False", "None"})

# ExprTk built-in / reserved function names that may appear inside a rate law.
# Identifiers followed by ``(`` that are in this set parse as sympy functions
# rather than free symbols. ``log`` is the natural logarithm in both ExprTk and
# sympy (the SBML loader maps MathML ``ln`` → ExprTk ``log``).
_EXPRTK_TO_SYMPY_FUNC = {
    "exp": "exp",
    "log": "log",  # natural log
    "ln": "log",
    "log10": None,  # handled specially: log10(x) → log(x)/log(10)
    "log2": None,
    "sqrt": "sqrt",
    "abs": "Abs",
    "sign": "sign",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "min": "Min",
    "max": "Max",
    "floor": "floor",
    "ceil": "ceiling",
}

# ExprTk calls that share a name with a Python builtin. ``parse_expr`` puts
# Python's builtin functions in its global namespace, so a call left unbound
# runs Python's: ExprTk ``round`` became Python's round(), which rounds a half to
# EVEN — round(2.5) folded to 2, where the engine computes C's round, 3 (issue
# #684) — so a derived parameter ``round(2.5)*k`` got a sensitivity off by a
# third, and a clock threshold ``round(2.5)`` was placed at t = 2. ``abs`` and
# ``pow`` share names too and mean the same in Python; ``min`` and ``max`` agree
# on numbers and raise on a symbol, and ``sum`` raises, both of which decline.
#
# The replacement folds a number exactly as C's round does, a half away from
# zero, through the exact rational of the double it stands for, so the largest
# double below 0.5 goes to 0 as it does in C. Anything else stays a call that
# prints back as C's round — ``round(...)`` in C and in ExprTk, and an exact
# spelling for lambdify's numpy namespace, which would make it numpy.round —
# and has no derivative, so a model differentiating through one declines.
_builtin_shadow_cache: dict = {}


def builtin_shadow_bindings(sp) -> dict:
    """``{name: sympy function}`` for the ExprTk calls that would otherwise
    resolve to a Python builtin, for a ``parse_expr`` ``local_dict``. Bind it
    before the model's symbols, so a parameter literally named ``round`` wins.

    Built once, for the reason :func:`engine_sympy_bindings` gives."""
    bindings = _builtin_shadow_cache.get("bindings")
    if bindings is None:

        def _eval(cls, x):
            if not (x.is_Number and x.is_finite):
                return None
            if x.is_Float:
                # The double the engine reads. parse_expr keeps a literal of 16
                # or more digits at 56+ bits, so 2.4999999999999999 sits below
                # the 2.5 that strtod and ExprTk make of the same text — and
                # float() of that is no cure, since rounding twice can land on a
                # tie (8192.499999999999 went to 8192.5). Its own digits, which
                # str() gives back, are the literal; strtod reads them once. A
                # wide Float that arithmetic made is no literal, and its digits
                # may not give it back, so it is read as itself.
                text = str(x)
                literal = x._prec > 53 and sp.Float(text, precision=x._prec) == x
                double = float(text) if literal else float(x)
                if not math.isfinite(double):
                    return None  # past the doubles: C's is inf, not a number here
                exact = sp.Rational(double)
            else:
                exact = sp.Rational(x)
            value = sp.sign(exact) * sp.floor(abs(exact) + sp.Rational(1, 2))
            return sp.Float(value) if x.is_Float else value

        def _ccode(self, printer):
            return "round(" + printer._print(self.args[0]) + ")"

        def _numpycode(self, printer):
            # lambdify(modules="numpy") would otherwise print round(x) into a
            # namespace where it is numpy.round, a half to EVEN. x - trunc(x) is
            # exact, so this is C's round at every double (as _jax_round is).
            x = "(" + printer._print(self.args[0]) + ")"
            trunc = printer._module_format("numpy.trunc") + "(" + x + ")"
            away = printer._module_format("numpy.sign") + "(" + x + ")"
            fabs = printer._module_format("numpy.abs")
            return f"({trunc} + {away}*({fabs}({x} - {trunc}) >= 0.5))"

        attrs = {
            "nargs": 1,
            "eval": classmethod(_eval),
            "_ccode": _ccode,
            "_numpycode": _numpycode,
        }
        bindings = {"round": type("round", (sp.Function,), attrs)}
        _builtin_shadow_cache["bindings"] = bindings
    return bindings


# ─── ExprTk's other calls, as sympy (issue #1214) ───────────────────────────
_closed_form_cache: dict = {}


def _exact_log1p(sp):
    """sympy's ``codegen.cfunctions.log1p``, valued as C's ``log1p`` is at every
    argument (see :func:`exprtk_closed_form_bindings`). Named ``log1p`` so the C
    and numpy printers find it by name as they do sympy's."""
    import mpmath
    from mpmath.libmp import prec_to_dps
    from sympy.codegen.cfunctions import log1p as _log1p

    def _value(arg, prec):
        with mpmath.workprec(prec):
            got = mpmath.log1p(arg._to_mpmath(prec))
        if isinstance(got, mpmath.mpc):  # x < -1, off the real line as log's is
            return sp.Float._new(got.real._mpf_, prec) + sp.I * sp.Float._new(got.imag._mpf_, prec)
        return sp.Float._new(got._mpf_, prec)

    def _eval(cls, arg):
        # sympy's folds a number to log(1 + x), which a Float or a tiny
        # Rational then loses to rounding: a Float is valued here, a
        # Rational left as the call for _eval_evalf.
        if arg.is_zero:
            return sp.S.Zero
        if arg.is_Float:
            return _value(arg, arg._prec)
        if arg.is_Rational:
            return None
        return _log1p.eval(arg)

    def _eval_evalf(self, prec):
        # prec is in bits and evalf takes digits.
        arg = self.args[0].evalf(prec_to_dps(prec))
        if not arg.is_Number:
            return None
        return _value(arg, prec)

    return type("log1p", (_log1p,), {"eval": classmethod(_eval), "_eval_evalf": _eval_evalf})


def _unfolded_erfc(sp):
    """sympy's ``erfc``, without its rewrite of ``erfc(-x)`` as ``2 - erfc(x)``.

    The rewrite goes by the sign written in front of ``x``, not by its value, and
    where ``x`` is negative it cancels: ``erfc(-x)`` is small there, and C's
    ``erfc``, which ExprTk calls, has it to full precision. ExprTk's ``ncdf(x)`` is
    ``0.5*erfc(-x/√2)``, so ``-log(ncdf(p))/40`` printed its partial over
    ``1 - erfc(p/√2)/2``, which read ncdf(-8) 7% high and ncdf(-9) as 0: a
    sensitivity 6.6% off at p = -8 on the analytic right-hand side, with no
    decline, and a non-finite one at p = -8.5. A model's own ``erfc(-p)`` lost
    the same way past p = -5. A number is still folded, since its sign is its
    value's and nothing cancels. Named ``erfc`` so the C printer and evalf find
    C's and mpmath's by name."""

    def _eval(cls, arg):
        if not arg.is_Number and arg.could_extract_minus_sign():
            return None
        return super(cls, cls).eval(arg)

    return type("erfc", (sp.erfc,), {"eval": classmethod(_eval)})


def exprtk_closed_form_bindings(sp) -> dict:
    """``{name: callable}`` for the ExprTk calls sympy has under another name or
    not at all, each written out as ExprTk defines it (third_party/exprtk), for a
    ``parse_expr`` ``local_dict``. Bind it before the model's symbols, so a
    parameter of the same name wins.

    Left to ``parse_expr``, each became an undefined sympy function, whose
    derivative sympy leaves unevaluated: ``k = log10(p)`` declined the analytic
    sensitivity right-hand side for the whole model as if it stepped like
    ``floor()``, for a derivative of 1/(p·ln 10) (issue #1214), and ``logn``,
    ``ncdf``, ``deg2rad`` and ``rad2deg`` were refused outright, as calls the
    jump detector cannot read. The calls that step (``floor``, ``ceil``,
    ``round``, ``trunc``, ``frac``, ``sgn``, ``sign``) are not here: they have
    no derivative to give, and decline as before.

    The five that C has, sympy's ``codegen.cfunctions`` classes carry with their
    derivatives, and they print and evaluate as C's own: ``log(1 + x)`` for
    ``log1p`` read 0 at x = 1e-300, where a crossing time reads the value. Each
    is in the MIR JIT's prelude, which a derivative that keeps the call (d/dp
    of ``log10(p)^2``) prints into the source. sympy's own ``log1p`` evaluates
    as ``log(1 + x)`` at the working precision, 0 below x = 1e-16, so its
    value is read through mpmath's.

    ``erfc`` is here although sympy has it, because sympy rewrites
    ``erfc(-x)`` as ``2 - erfc(x)``, which cancels in the tail ``ncdf`` and a
    model's own ``erfc(-p)`` read (see :func:`_unfolded_erfc`).

    Built once, for the reason :func:`engine_sympy_bindings` gives.
    """
    bindings = _closed_form_cache.get("bindings")
    if bindings is None:
        from sympy.codegen.cfunctions import expm1, hypot, log2, log10

        erfc = _unfolded_erfc(sp)

        def _avg(*args):
            return sp.Add(*args) / len(args)

        bindings = {
            "log10": log10,
            "log2": log2,
            "logn": lambda x, n: sp.log(x) / sp.log(n),
            "log1p": _exact_log1p(sp),
            "expm1": expm1,
            "hypot": hypot,
            "erfc": erfc,
            "ncdf": lambda x: erfc(-x / sp.sqrt(2)) / 2,
            "deg2rad": lambda x: x * sp.pi / 180,
            "rad2deg": lambda x: x * 180 / sp.pi,
            "deg2grad": lambda x: x * sp.Rational(10, 9),
            "grad2deg": lambda x: x * sp.Rational(9, 10),
            "avg": _avg,
            "sum": sp.Add,
            "mul": sp.Mul,
            # (x < lo) ? lo : ((x > hi) ? hi : x), which is not Min(Max(x, lo), hi)
            # where lo > hi
            "clamp": lambda lo, x, hi: sp.Piecewise((lo, x < lo), (hi, x > hi), (x, True)),
        }
        _closed_form_cache["bindings"] = bindings
    return bindings


# ─── The engine's own functions, as sympy (issue #457) ──────────────────────
#
# ``mratio(a, b, z)`` is the ratio of contiguous Kummer functions,
# M(a+1,b+1,z) / M(a,b,z), computed by ``expr_compat::mratio`` in
# src/expression.cpp. sympy has nothing of the kind, so before this a rate law
# calling it parsed as an applied undefined function, every derivative through it
# came back unevaluated, and the model lost its whole analytic sensitivity
# right-hand side to CVODES' difference quotient.
#
# It does not have to. Kummer's identity is dM(a,b,z)/dz = (a/b)·M(a+1,b+1,z),
# and putting that through the quotient rule gives, writing R for mratio,
#
#     dR/dz (a,b,z) = R(a,b,z)·[ (a+1)/(b+1)·R(a+1,b+1,z) - (a/b)·R(a,b,z) ]
#
# which is two ordinary mratio calls and nothing else. No new special function
# and no new numerics.
#
# The first two arguments get no derivative, because there is no comparable
# closed form for them. Asking for one raises ``ArgumentIndexError``, sympy's
# way of saying it does not know, and sympy then returns an unevaluated
# ``Derivative`` that :func:`_is_emittable` refuses — so a model differentiating
# through ``a`` or ``b`` declines exactly as it did before. That is not much of a
# loss in practice: BNG builds ``a`` and ``b`` from molecule counts and puts the
# rate constant in ``z``, so fitting a rate constant moves ``z`` and nothing else.
#
# The derivative is emitted as one call to a helper, ``mratio_dz`` below, rather
# than as the three mratio calls the formula reads as. That is where the one
# awkward part of this lives, and it is worth stating in full.
#
# The second call, R(a+1,b+1,z), has to be one mratio can compute. Issue #453
# gave mratio a region it trusts and made it refuse outside it, and the shifted
# arguments are not automatically inside. Over a grid of arguments mratio does
# answer, 97.6% have the shifted call answered as well, and the whole of the
# rest has ``a`` above -1, where ``a+1`` turns positive and leaves the two
# clauses that ask for ``a`` at or below zero. Every model BNG generates has
# ``a`` at or below -1, so both calls are answered there.
#
# Refusing outright in the remaining corner would turn a model that runs today
# into one that fails: the compiled path has no retry, so a NaN out of the
# derivative ends the run, where before this change the same model simply used
# CVODES' difference quotient. So the helper keeps a second exact expression for
# the same derivative and uses it when the shifted call is refused. Kummer's
# equation ``z·M'' + (b-z)·M' - a·M = 0`` turns into the contiguous relation
#
#     (a+1)/(b+1)·R(a+1,b+1,z)·R(a,b,z) = ( b - (b-z)·R(a,b,z) ) / z
#
# so the whole derivative is available from the one mratio the value already
# needs. It is not the first choice because that subtraction cancels: measured
# against a 60-digit reference over 1293 arguments, the shifted-call form is
# right to 9e-16 at the median and the contiguous-relation form only to 5e-13,
# and for a small |z| the latter loses everything. But small |z| is exactly
# where mratio trusts the shifted call unconditionally (its ``|z| <= 20``
# clause), so the fallback only ever runs at a large |z| where it is accurate:
# over the arguments where it actually fires, its worst error is 1.7e-8 and its
# median is 1e-13.
_ENGINE_SYMPY_FUNCS = frozenset({"mratio"})

_engine_sympy_cache: dict = {}


def engine_sympy_bindings(sp) -> dict:
    """``{name: sympy class}`` for the engine functions sympy has no counterpart
    for, ready for a ``parse_expr`` ``local_dict``.

    Built once and reused. Two separately built sympy ``Function`` subclasses of
    the same name are different classes, so expressions carrying one would not
    compare equal to expressions carrying the other, and a derivative would stop
    cancelling against the term it came from.
    """
    bindings = _engine_sympy_cache.get("bindings")
    if bindings is None:
        bindings = _make_engine_classes(sp)
        _engine_sympy_cache["bindings"] = bindings
    return bindings


def _make_engine_classes(sp) -> dict:
    """Build the sympy classes for the engine's functions (lazily, so sympy
    stays an optional import for the rest of this module).

    Returns both ``mratio`` and the ``mratio_dz`` its derivative is written in.
    Only ``mratio`` belongs in a ``parse_expr`` ``local_dict``; ``mratio_dz`` is
    not a name a model may write, it is what differentiation produces.
    """
    from sympy.core.function import ArgumentIndexError

    def _ccode_as(c_name):
        # ``sympy.ccode`` prints a function it does not know under its own name,
        # and neither of these is a C function. The derived-parameter chain rule
        # emits through ``sympy.ccode`` (``_codegen._direct_derived_partials``),
        # so without this the generated C would call something that does not
        # exist. The rate-law emitter goes through :func:`sympy_to_c` and
        # :data:`_SYMPY_FUNC_TO_C` instead; both spell it the same way, which is
        # the name the C prelude defines.
        def _ccode(self, printer):
            return c_name + "(" + ", ".join(printer._print(arg) for arg in self.args) + ")"

        return _ccode

    class mratio_dz(sp.Function):
        """``d/dz mratio(a, b, z)``, as one node.

        One node rather than the expression it stands for, because the C helper
        it prints as is where the fallback described above lives, and because
        the expression would evaluate mratio three times where the helper
        evaluates it twice. It has no ``fdiff``, so a second derivative comes
        back unevaluated and the model declines — which is the honest answer,
        since nothing here knows d2R/dz2.
        """

        nargs = 3
        _ccode = _ccode_as("bngsim_mratio_dz")

    class mratio(sp.Function):
        nargs = 3
        _ccode = _ccode_as("bngsim_mratio")

        def fdiff(self, argindex=1):
            if argindex != 3:
                raise ArgumentIndexError(self, argindex)
            return mratio_dz(*self.args)

    return {"mratio": mratio, "mratio_dz": mratio_dz}


# sympy function names that the ExprTk emitter can represent. A derivative
# containing any other function (Heaviside, DiracDelta, erf, gamma, …) is not
# representable and triggers the FD fallback.
_SYMPY_FUNC_TO_EXPRTK = {
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",  # also produced from Pow(_, 1/2); see _ExprTkPrinter
    "Abs": "abs",
    "sign": "sign",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "Min": "min",
    "Max": "max",
    "floor": "floor",
    "ceiling": "ceil",
    # The engine's own (issue #457), spelled the same on both sides. This is for
    # a derivative that still carries the value — ``d/dk (k*mratio(...))`` is
    # ``mratio(...)``. The derivative *of* mratio is ``mratio_dz``, which is
    # deliberately absent: the engine has no such function.
    "mratio": "mratio",
}

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_IDENT_CALL_RE = re.compile(r"([A-Za-z_]\w*)\s*\(")
# A zero-arg call: `divide()`. BNGL accepts an Observable (and any other
# scalar) written as a call wherever the bareword is valid, and BNG2.pl
# preserves whichever form the user wrote (issue #28). ``time()`` is the only
# zero-argument ExprTk built-in — _preprocess_exprtk rewrites it to a
# placeholder *before* this pattern runs — so every other empty argument list
# is unambiguously a scalar reference and the parens must go.
_EMPTY_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*\)")


# ─── ExprTk string → sympy ────────────────────────────────────────────────


def _preprocess_exprtk(expr: str) -> str:
    """Rewrite an ExprTk expression string into a form ``sympy.parse_expr`` can
    tokenize: ``time()``→placeholder, ``obs()``→``obs``, ``if(c,t,f)``→Piecewise,
    ``^``→``**``, logicals → sympy ``And``/``Or``/``Not`` calls."""
    # ExprTk's reading of =, <>, -- and relational chains, made explicit so
    # parse_expr does not read them as Python (issue #734).
    s = _normalize_exprtk_operators(expr.strip())
    # time() → constant placeholder. `time` is the ONLY clock symbol the
    # evaluator binds: `t` is deliberately left free as an ordinary model
    # identifier, so that a BNGL model declaring `Molecules t counter()` loads
    # (src/expression.cpp — the registration comment and the file header).
    #
    # Issue #659 — this used to match `t()` as well, which is issue #28's bug
    # surviving for exactly one name. `t()` is not the clock; it is how BNG2.pl
    # writes a reference to a scalar named `t`, and the engine reads it that way
    # (strip_empty_parens). Rewriting it here erased the observable: the partial
    # of `k*t()` w.r.t. `t` came back empty instead of `k`, so the derived
    # Jacobian entry was wrong. The C++ FD self-check catches it and declines
    # the whole attach, which is why it cost the model its analytical Jacobian
    # rather than its answers. `t()` now falls through to the zero-arg strip
    # below, exactly as `Atot()` does.
    s = re.sub(r"\btime\s*\(\s*\)", _TIME_SYM, s)
    # obs() → obs for every remaining zero-arg call (issue #28), mirroring
    # ``ExprTkEvaluator::compile``'s strip_empty_parens (src/expression.cpp).
    # Without it ``parse_expr`` builds an *applied undefined function* with no
    # arguments, which shares no symbol with the bareword form: differentiating
    # ``100*divide()`` w.r.t. the observable ``divide`` then yields 0 — a
    # silently wrong Jacobian entry / output-sensitivity partial — while
    # ``k1*Atot()`` yields a derivative the C printer cannot render, i.e. a
    # spurious "not representable" decline. Runs after the time rewrite, which
    # needs the parens it matches on.
    s = _EMPTY_CALL_RE.sub(r"\1", s)
    # if(c, t, f) → Piecewise((t, c), (f, True))
    s = _translate_bngl_if_to_piecewise(s)
    # power operator
    s = s.replace("^", "**")
    # Logicals → sympy call form, so parse_expr never evaluates the truth value
    # of a symbolic operand and BNGL's precedence survives. ``not(x)`` becomes
    # ``Not(x)`` first (all three are bound in the local dict).
    s = re.sub(r"\bnot\s*\(", "Not(", s)
    s = _rewrite_logicals(s)
    # A truth value used as a number becomes ExprTk's 1/0 (issue #824).
    return _coerce_booleans_used_as_numbers(s)


_piecewise_of_if_cache: dict = {}


def _piecewise_of_if(sp):
    """The ``Piecewise`` an ``if()`` parses to, built without sympy's set
    theory for a condition that has an ``if()`` in it (issue #540).

    sympy will not keep a ``Piecewise`` in a condition: ``ExprCondPair`` folds
    the condition into one and rewrites that as an ``ITE`` chain, and the
    rewrite computes ``as_set()`` of every inner condition
    (``solve_univariate_inequality``, ``periodicity``, ``simplify``). That was
    about 2 s for each of 12 rate laws of ``mt_music_sequencer``, whose
    ``if(ds1() > 0, ...)`` reads a ``ds1()`` of nested chord ``if()`` chains, and
    the model declined on its derivation budget after 8 of 14 reactions.

    The sets are only used to find a condition the ones before it leave
    nothing past, and cut the chain there; with a final ``(b, True)``, which
    the fold of a translated ``if()`` always has, the chain is complete
    without them. This builds that chain (``ITE(c1, b1, ITE(c2, b2, ...))``,
    relationals made canonical, as the rewrite returns it), so ``ExprCondPair``
    finds no ``Piecewise`` to rewrite. A fold with no default is left to sympy.

    A branch of the fold is a truth value only where the condition compared an
    ``if()``. Where the condition is the ``if()`` itself, ``if(if(F != 1, F, 0),
    a, b)``, its branches are numbers, which ExprTk reads as true where they are
    nonzero. ``ITE`` would take a bare ``F`` as a Boolean atom and simplify it
    against ``F != 1`` (``ITE(Ne(F, 1), F, False)`` became ``F``, true at F = 1
    where ExprTk reads the inner ``if()`` as 0), and refuse any other number,
    which sympy's rewrite only escaped where its sets cut that branch off. So
    a branch that is not already a comparison or a logical form of them is
    written as ExprTk reads it, ``Ne(value, 0)``.
    """
    built = _piecewise_of_if_cache.get("built")
    if built is not None:
        return built
    from sympy.core.relational import Relational
    from sympy.functions.elementary.piecewise import piecewise_fold
    from sympy.logic.boolalg import ITE, BooleanAtom, BooleanFunction

    def _truth(value):
        if isinstance(value, (BooleanAtom, Relational, BooleanFunction)):
            return value
        return sp.Ne(value, 0)

    def _canonical(cond):
        # sympy.core.relational._canonical, spelled out: that name is private,
        # and this runs from _build_local_dict, outside _exprtk_to_sympy's try,
        # so a sympy that renamed it would fail the load instead of declining.
        return cond.xreplace({r: r.canonical for r in cond.atoms(Relational)})

    def _without_piecewise(cond):
        folded = piecewise_fold(cond)
        if not isinstance(folded, sp.Piecewise):
            return folded
        pairs = list(folded.args)
        if pairs[-1].cond != sp.true:
            return cond
        last = _truth(pairs[-1].expr)
        for branch, c in reversed(pairs[:-1]):
            last = ITE(c, _truth(branch), last)
        return _canonical(last)

    def piecewise(*pairs, **options):
        fixed = []
        for pair in pairs:
            expr, cond = pair
            if isinstance(cond, sp.Basic) and cond.has(sp.Piecewise):
                cond = _without_piecewise(cond)
            fixed.append((expr, cond))
        return sp.Piecewise(*fixed, **options)

    _piecewise_of_if_cache["built"] = piecewise
    return piecewise


_truth_comparisons_cache: dict = {}


def _truth_comparisons(sp) -> dict:
    """``{"Eq": ..., "Ne": ...}`` for the parse: sympy's own, except between two
    truth values, which are written with the connectives instead.

    ``a != b`` over two conditions is their xor, and ``a == b`` their xnor.
    sympy keeps such a pair as an ``Unequality`` / ``Equality`` whose sides are
    themselves relations, and what reads a relation as the sign of ``lhs -
    rhs`` takes it for one comparison: a size that jumps on one failed to load
    (``StrictLessThan - StrictGreaterThan``). The SBML loader writes ``xor``,
    and ``eq`` / ``neq`` of two conditions, with the connectives itself
    (``_xor_text``); this is for such a pair from anywhere else, an ExprTk
    ``(A > 1) != (B > 1)`` or an operand the loader could not tell was a
    condition. An n-ary nest doubles the text of its first operands at each
    level.

    A sympy ``Symbol`` is a ``Boolean`` too, so a truth value is told by what
    it is: a comparison, a connective, or ``true`` / ``false``. Built once, for
    the reason :func:`engine_sympy_bindings` gives."""
    bound = _truth_comparisons_cache.get("bound")
    if bound is None:
        from sympy.core.relational import Relational
        from sympy.logic.boolalg import BooleanAtom, BooleanFunction

        truth = (Relational, BooleanAtom, BooleanFunction)

        def eq(a, b, **options):
            if isinstance(a, truth) and isinstance(b, truth):
                return sp.Or(sp.And(a, b), sp.And(sp.Not(a), sp.Not(b)))
            return sp.Eq(a, b, **options)

        def ne(a, b, **options):
            if isinstance(a, truth) and isinstance(b, truth):
                return sp.Or(sp.And(a, sp.Not(b)), sp.And(sp.Not(a), b))
            return sp.Ne(a, b, **options)

        bound = {"Eq": eq, "Ne": ne}
        _truth_comparisons_cache["bound"] = bound
    return bound


def _build_local_dict(preprocessed: str, sp):
    """Bind every identifier in ``preprocessed`` to a plain sympy Symbol (so
    names like ``E``, ``S``, ``I``, ``N`` are not mistaken for sympy constants
    or functions), and bind recognized call identifiers to sympy functions.

    Returns ``(local_dict, alias_of)`` where ``alias_of`` maps an original
    identifier to the (possibly keyword-aliased) symbol name used in sympy, or
    ``None`` if a ``log10``/``log2`` rewrite is needed first.
    """
    called = {m.group(1) for m in _IDENT_CALL_RE.finditer(preprocessed)}
    all_idents = set(_IDENT_RE.findall(preprocessed))

    # The engine's built-in physical constants, bound to their values. Without
    # this every one of them arrives as a plain Symbol, and the rate-law
    # differentiators then reject the law for "unrecognized symbol(s)" — which
    # cost a model its whole analytic sensitivity RHS over a `_pi` in one rate
    # law. Bound before the loop below, which would otherwise overwrite them with
    # plain Symbols.
    local: dict = {
        **builtin_constant_bindings(sp),
        # Rebound to a Symbol by the loop below where the name is a variable.
        **builtin_shadow_bindings(sp),
        # The engine's own functions, which sympy has no counterpart for
        # (issue #457). Bound unconditionally, like the constants above: no
        # model may name a parameter after one, so there is nothing to lose a
        # tie with.
        **engine_sympy_bindings(sp),
        "Piecewise": _piecewise_of_if(sp),
        "Not": sp.Not,
        "And": sp.And,
        "Or": sp.Or,
        # ``Eq`` / ``Ne`` are the call form ``_rewrite_logicals`` produces for
        # ``==`` / ``!=`` (GH #335). Bound here — like the connectives — so the
        # round trip does not lean on ``parse_expr``'s implicit sympy global dict.
        **_truth_comparisons(sp),
    }
    alias_of: dict[str, str] = {}

    for ident in all_idents:
        if ident in ("Piecewise", "Not", "And", "Or", "Eq", "Ne") or ident in _LITERAL_KEYWORDS:
            # Bound/handled by sympy as literals; never a parameter symbol.
            continue
        if ident in _BUILTIN_CONSTANT_VALUES or ident in _ENGINE_SYMPY_FUNCS:
            continue  # already bound above, and no model may rebind either one
        if ident in called and ident in _EXPRTK_TO_SYMPY_FUNC:
            mapped = _EXPRTK_TO_SYMPY_FUNC[ident]
            if mapped is None:
                # log10 / log2 are rewritten in _exprtk_to_sympy before this.
                continue
            local[ident] = getattr(sp, mapped)
            continue
        if ident in called:
            # An un-inlined user-function call — caller must inline first.
            # Bind nothing; parse will fail or leave a free function, caught
            # by the free-symbol check.
            continue
        # A variable identifier. Keyword-named params (e.g. ``lambda``) get a
        # safe alias so parse_expr can tokenize them. Keywords only: this module
        # emits through :func:`sympy_to_c`, whose resolve callback never lets
        # sympy print a symbol name, so a C reserved word needs no alias to
        # survive the round trip (GH #108; the rule is in
        # :func:`bngsim._codegen._alias_keyword_param`).
        alias = _alias_keyword_param(ident) if ident in _PY_KEYWORD_PARAM_NAMES else ident
        alias_of[ident] = alias
        local[alias] = sp.Symbol(alias)

    return local, alias_of


def _fmod_as_mod(sp):
    """The engine's ``mod`` for a rate-law parse: two numbers fold as C's
    ``fmod`` (the sign follows the first argument), and anything else stays
    the call ``mod(a, b)`` every emitter and scanner already reads by that
    name. One class for the process, as :func:`engine_sympy_bindings` keeps
    its own: two built separately would not compare equal.

    Left an undefined function, a constant call did not evaluate: a law with
    ``7 % 3`` in it lost its analytic sensitivity right-hand side to the
    difference quotient, and a pulse centred on ``t0 % period`` had no centre
    to stop at (issue #1815)."""
    cls = _engine_sympy_cache.get("fmod_as_mod")
    if cls is None:
        from bngsim._codegen import _engine_rounding_classes

        _, fmod, _ = _engine_rounding_classes()
        cls = type("mod", (fmod,), {})
        _engine_sympy_cache["fmod_as_mod"] = cls
    return cls


# What sympy's parser writes for a number. ``parse_expr`` turns ``2`` into the
# call ``Integer(2)`` and ``2.5`` into ``Float('2.5')`` (and ``2j`` into
# ``Integer(2)*I``), then evaluates that text with the caller's ``local_dict``,
# which binds every model symbol by name. A model symbol named ``Integer`` or
# ``Float`` therefore took the call's place, and the parse raised "'Symbol'
# object is not callable": an initial value ``A0 = 2*Integer + 0.5*Integer``
# lost its chain rule and seeded a column of exact zeros (issue #1801), and a
# rate law over such a name lost the analytic sensitivity right-hand side. The
# number is written as a call of a private name instead, so the model's symbol
# keeps its own name, and every reader that looks it up by that name finds it.
# The same goes for the ``Symbol('x')`` and ``Function('ceil')`` calls sympy
# writes around a name it has no binding for: an initial value
# ``2*Function + ceil(c)`` seeded zeros the same way.
_PRIVATE_NUMBER_CALLS = {"Float": "_bngsim_Float", "Integer": "_bngsim_Integer", "I": "_bngsim_I"}
_PRIVATE_NAME_CALLS = {"Symbol": "_bngsim_Symbol", "Function": "_bngsim_Function"}
_sympy_parse_cache: dict = {}


def sympy_parse(text: str, local_dict: dict):
    """``parse_expr(text, local_dict=local_dict, evaluate=True)``, with each
    number and each unbound name written as a call no model symbol can capture
    (issue #1801).

    Adds the private names to ``local_dict``, which every caller builds for
    the one parse."""
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr

    transformations = _sympy_parse_cache.get("transformations")
    if transformations is None:
        from tokenize import NAME, NUMBER, OP

        from sympy.parsing.sympy_parser import (
            auto_number,
            auto_symbol,
            standard_transformations,
        )

        def private_auto_number(tokens, local, global_):
            out = []
            for token in tokens:
                if token[0] != NUMBER:
                    out.append(token)
                    continue
                # sympy's own transformation, on the number alone, so the text
                # it writes stays sympy's; only the names it calls are changed.
                for kind, value in auto_number([token], local, global_):
                    if kind == NAME:
                        value = _PRIVATE_NUMBER_CALLS.get(value, value)
                    out.append((kind, value))
            return out

        def private_auto_symbol(tokens, local, global_):
            # sympy writes an unbound name as the four tokens Symbol ( 'x' ),
            # and a model symbol named Symbol stays one NAME token, never
            # followed by ( and a quoted name, so only sympy's call is renamed.
            out = auto_symbol(tokens, local, global_)
            for i in range(len(out) - 2):
                kind, value = out[i]
                if (
                    kind == NAME
                    and value in _PRIVATE_NAME_CALLS
                    and out[i + 1] == (OP, "(")
                    and out[i + 2][0] == NAME
                    and out[i + 2][1][:1] in ("'", '"')
                ):
                    out[i] = (NAME, _PRIVATE_NAME_CALLS[value])
            return out

        replace = {auto_number: private_auto_number, auto_symbol: private_auto_symbol}
        transformations = tuple(replace.get(t, t) for t in standard_transformations)
        _sympy_parse_cache["transformations"] = transformations
    local_dict.update(
        _bngsim_Float=sp.Float,
        _bngsim_Integer=sp.Integer,
        _bngsim_I=sp.I,
        _bngsim_Symbol=sp.Symbol,
        _bngsim_Function=sp.Function,
    )
    return parse_expr(text, local_dict=local_dict, transformations=transformations, evaluate=True)


def _exprtk_to_sympy(
    expr: str,
    *,
    bends: bool = False,
    closed_forms: bool = False,
    finite: Collection[str] = frozenset(),
):
    """Parse an ExprTk rate-law string into a sympy expression, or ``None``.

    ``bends`` binds ``clamp`` to the ``clampval`` twin of :func:`_kink_bindings`
    (issue #1227), for a caller that differentiates bends and turns the twins
    back with :func:`_finish_kinks`. Off, a ``clamp`` call is left unbound, as
    it always was, for every other reader of this parse.

    ``closed_forms`` binds the smooth calls of
    :func:`exprtk_closed_form_bindings` (``sum``, ``avg``, ``mul``, ``log1p``,
    ``erfc``, ``ncdf``, ...), as the derived-parameter parse does, for the
    expression output sensitivities (issue #1531). Left unbound, ``sum`` ran
    Python's builtin, which raised, and ``avg`` was an undefined function whose
    derivative sympy leaves unevaluated. Its ``clamp`` is a ``Piecewise`` and is
    not bound here: a caller that differentiates a bend asks for ``bends``.

    ``None`` too for a law whose zero operand sympy folds where the engine
    computes it and reads the NaN it may make as a number
    (:func:`bngsim._expr_c.sympy_drops_a_nan`, #1514): sympy read
    ``if(0*k1/k3 < 1, k1, k5)`` as k1 at k3 = 0, where the engine takes k5.
    ``finite`` names the law's species, observables and parameters that hold
    a finite number (:func:`finite_parameter_names`), which that check reads
    as finite numbers. And ``None`` for a parse that
    holds sympy's nan or an ``AccumBounds``, or its complex infinity where
    something reads it as a number (:func:`_non_finite_read_as_a_number`): no
    IEEE number is any of them, and ``if(0^(-b) < 1, k1, k5)`` is
    ``zoo**b < 1`` to sympy."""
    try:
        import sympy as sp
    except ImportError:
        return None
    if sympy_drops_a_nan(expr, finite):
        return None

    # The products ExprTk's lexer reads between operands written side by side
    # (`2j`, `(a)b`, `x y`), written out: Python reads `2j` as an imaginary
    # number, and the build failed on its `I`. This parse is not told which
    # names are the model's scalars, so `k(x)` stays the call it reads as.
    from bngsim._codegen import _products_written_out

    as_written = expr
    expr = _products_written_out(expr)
    wrote_products = expr != as_written
    # ExprTk's `%` on doubles is fmod, its `mod()`. Left as written, Python's
    # parser reads it as sympy's floored Mod, which folds two numbers at once
    # (`-2.5 % 2` to 1.5 for the engine's -0.5: the law `k*((-2.5 % 2)+1)` was
    # read as 2.5*k, and dA/dk came back five times too large) and simplifies
    # by identities fmod does not have (`(p + 2) % 2` to `Mod(p, 2)`). Spelled
    # as a call of a private name before the parse, it is bound below to a
    # `mod` that folds numbers as fmod; the name is private so that a model's
    # own scalar named `mod` is not called.
    spelled_mod = "%" in expr
    if spelled_mod:
        from bngsim._codegen import _ENGINE_ROUNDING_NAMES, _spell_mod

        expr = _spell_mod(expr, call=_ENGINE_ROUNDING_NAMES[1])
    s = _preprocess_exprtk(expr)
    # log10(x) → log(x)/log(10); log2(x) → log(x)/log(2). Done on the string so
    # the function-call form is gone before parsing.
    s = re.sub(r"\blog10\s*\(", "(1.0/log(10))*log(", s)
    s = re.sub(r"\blog2\s*\(", "(1.0/log(2))*log(", s)

    local, alias_of = _build_local_dict(s, sp)
    if spelled_mod or re.search(r"\bmod\s*\(", s):
        fmod = _fmod_as_mod(sp)
        if spelled_mod:
            local[_ENGINE_ROUNDING_NAMES[1]] = fmod
        # The call as a model writes it, unless `mod` is a scalar of the model
        # in this law: then every `mod(` is that scalar's, as it was.
        if not re.search(r"\bmod\b(?!\s*\()", s):
            local["mod"] = fmod
    if bends and re.search(r"\bclamp\s*\(", s):
        local["clamp"] = _kink_bindings(sp)["clampval"]
    if closed_forms:
        # The calls in the law, found in one pass: a search per name was 7% of
        # the parse of a long law, which every functional rate law's Jacobian
        # now pays at load (issue #1803).
        called = {m.group(1) for m in _IDENT_CALL_RE.finditer(s)}
        bindings = exprtk_closed_form_bindings(sp)
        for name in called & bindings.keys():
            # A model symbol of the same name wins, as it does for the
            # derived-parameter parse.
            if name != "clamp" and name not in alias_of:
                local[name] = bindings[name]

    # Apply keyword aliases (longest first so e.g. ``lambda`` is replaced before
    # a hypothetical ``lambda2`` substring would be — word-boundary anchored).
    for ident in sorted(alias_of, key=len, reverse=True):
        if alias_of[ident] != ident:
            s = re.sub(rf"\b{re.escape(ident)}\b", alias_of[ident], s)

    try:
        parsed = sympy_parse(s, local)
    except Exception:
        return None
    # A law that also holds a name against a bracket (`0.5Atot(2)`, `j[2]`)
    # did not parse before its other products, or its square brackets, were
    # written, and declined. Parsed now, the `Atot(2)` in it is a call of an
    # unknown function, a constant to every derivative, where the engine reads
    # the product `Atot*2`: it declines still.
    if wrote_products and parsed.atoms(sp.core.function.AppliedUndef):
        return None
    if isinstance(parsed, sp.Basic) and _non_finite_read_as_a_number(parsed, sp):
        return None
    return parsed


def _non_finite_read_as_a_number(e, sp) -> bool:
    """Whether ``e`` holds sympy's nan or an ``AccumBounds``, or its complex
    infinity somewhere that reads it as a number (#1514): in a power, a
    function or a condition.

    A ``zoo`` reached from the root through sums, products and the values of
    a ``Piecewise`` alone is the law's own value there, and the engine's is
    an infinity or a NaN at the same point (``k*A/if(t<=10,a2,0)`` past
    t = 10), at which the run stops: what reads it downstream says where
    (:func:`unemitted_derivative_reason`). Anywhere else IEEE arithmetic may
    make a number of it where sympy keeps none. A nan or an ``AccumBounds``
    may be what is left of such a reader, wherever it is: ``exp(-1/(t-t))``
    is nan to sympy and 0 to the engine, and ``atan(1/(t-t))`` is
    ``AccumBounds(-pi/2, pi/2)`` to sympy and pi/2 to the engine."""
    if e is sp.nan or isinstance(e, sp.AccumBounds):
        return True
    if e is sp.zoo:
        return False
    if isinstance(e, (sp.Add, sp.Mul)):
        return any(_non_finite_read_as_a_number(a, sp) for a in e.args)
    if isinstance(e, sp.Piecewise):
        return any(
            _non_finite_read_as_a_number(value, sp) or cond.has(sp.zoo, sp.nan, sp.AccumBounds)
            for value, cond in e.args
        )
    return e.has(sp.zoo, sp.nan, sp.AccumBounds)


# ─── Function inlining ─────────────────────────────────────────────────────


# Past this many characters, the text written out function by function is read
# through sympy instead, each function once (issue #1124, item 4 has the same
# limit for an event's resize).
_INLINE_TEXT_LIMIT = 20_000


def _inlined_length(expr: str, func_map: dict[str, str]) -> int | None:
    """How long ``expr`` written out by :func:`_inline_functions` would be, without
    writing it, or ``None`` where its functions read each other in a cycle."""
    length: dict[str, int] = {}
    on_path: set[str] = set()

    def of(text: str) -> int | None:
        n = len(text)
        for name in _IDENT_RE.findall(text):
            if name not in func_map:
                continue
            if name in on_path:
                return None
            if name not in length:
                on_path.add(name)
                got = of(func_map[name])
                on_path.discard(name)
                if got is None:
                    return None
                length[name] = got
            n += length[name] + 2 - len(name)
        return n

    try:
        return of(expr)
    except RecursionError:
        return None


def _compact_inlined(expr: str, func_map: dict[str, str]) -> str | None:
    """``expr`` with its functions written in, as sympy prints the result, where
    writing them in as text would pass :data:`_INLINE_TEXT_LIMIT`; else ``None``.

    Written in as text, a function that more than one path reaches is copied
    once per path, and a diamond of rules (``r_i := r_{i-1} + r_{i-2}``) made a
    rate law that reads the last one exponential in the depth: the first ODE run
    took 1.2 s at 26 rules and a codegen run 2.8 s, spent tokenizing, parsing and
    compiling the text and its derivatives (issue #1124, item 5). Here each
    function is parsed once and put in by reference, and sympy's own arithmetic
    collects what the paths share: that diamond is a sum of two terms. The
    printed result is used where it is short; where it is not (a diamond that
    does not collect, ``sin(r_{i-1}) + cos(r_{i-2})``), or anything in it cannot
    be parsed or printed, the text is written out as before.
    """
    predicted = _inlined_length(expr, func_map)
    if predicted is None or predicted <= _INLINE_TEXT_LIMIT:
        return None
    try:
        import sympy as sp
    except ImportError:
        return None

    def symbol_of(name: str):
        alias = _alias_keyword_param(name) if name in _PY_KEYWORD_PARAM_NAMES else name
        return sp.Symbol(alias)

    built: dict[str, object] = {}

    def parsed(text: str):
        sym = _exprtk_to_sympy(text)
        if sym is None:
            return None
        subs = {}
        for name in set(_IDENT_RE.findall(text)) & set(func_map):
            if name not in built:
                built[name] = None  # under way: a cycle reads no value
                built[name] = parsed(func_map[name])
            if built[name] is None:
                return None
            subs[symbol_of(name)] = built[name]
        return sym.xreplace(subs) if subs else sym

    try:
        top = parsed(expr)
    except (RecursionError, Exception):  # noqa: BLE001 - any failure keeps the text path
        return None
    if top is None:
        return None
    # The printed tree, a shared node counted once per use, before printing it.
    size: dict[int, int] = {}
    stack = [(top, False)]
    while stack:
        node, expanded = stack.pop()
        if id(node) in size:
            continue
        if expanded:
            size[id(node)] = 1 + sum(size[id(a)] for a in node.args)
        else:
            stack.append((node, True))
            stack.extend((a, False) for a in node.args if id(a) not in size)
    if size[id(top)] * 4 > _INLINE_TEXT_LIMIT:
        return None
    # The law keeps its own form (no derivative rewrites), and is used only where
    # it is much shorter than the text: a law just past the limit whose terms do
    # not collect (BIOMD0000000628, 21,041 characters written out) printed longer
    # than that, and paid the parse and print on top for nothing.
    printed = sympy_to_exprtk(top, rewrites=False)
    if printed is None or 2 * len(printed) > predicted:
        return None
    return printed


def rateof_rate_laws(data: dict) -> dict[str, str]:
    """``rate_of__X`` → the text of dX/dt, for each species whose rate every
    reaction that changes it states in a form the derivations can read.

    ``rate_of__X`` is the engine's live dX/dt: a value read off the last RHS,
    which no derivation can differentiate, and a rate law that reads one (a
    dilution term ``-S·(r·rate_of__P)/C1`` under ``C1 := 2 + r*P``) declined the
    analytic Jacobian and the analytic sensitivity RHS. Run on CVODES' difference
    quotient, a sensitivity run of that model at rtol 1e-11 took 291,511 steps
    for 284 (issue #1124, item 7). dX/dt is Σ_r ν_Xr·rate_r over the reactions
    that change X, which the engine sums for the same value
    (``NetworkModel::compute_derivs_core``), so written into the function map
    under the token's name it is inlined and differentiated through like any
    rule.

    A reaction's rate is its rate law (Functional) or its rate constant
    (Elementary) times its stat factor, times, where the species factor applies,
    each reactant's value. That value is read through the observable that holds
    the species alone at weight 1, which is what the engine multiplies by (an
    amount-valued species' amount): an SBML model has one per species, under
    the species' own name. The SBML loader reads a mass-action kinetic law
    (``k1*P*C0``) as Elementary, so leaving those out left the common model on
    the difference quotient.

    A fixed species' rate is 0. A species whose ``rateOf`` reports an amount
    (``report_rateof_amount``) reads the sum times its compartment's size, as
    ``refresh_rateof_derivs_once_`` scales it: the size parameter by name where
    the size is writable, so a write moves it (issue #170), else the number.
    A cross-compartment reaction (``per_species_volume_scaling``) states its
    rate in amount per time, and the engine divides it by each species' own
    divisor: the live volume where the species' compartment is promoted (its
    ``ode_live_volume_idx0``), its size otherwise (issue #1266). dX/dt divides
    the same way: by the observable that holds the promoted compartment alone,
    by the size parameter by name where it is the species' size (a write to it
    moves the engine's divisor, and so must move this), else by the number.
    (Where the live volume is not positive the engine divides by the size
    instead; no run reaches a compartment of no size with an amount in it, and
    a condition here would be a state switch the sensitivity path refuses.)

    Left out, so that a law reading the token declines as before: a species a
    reaction changes that is Michaelis–Menten, takes a species factor of a
    reactant no observable holds alone, divides by a live volume no observable
    holds alone, or divides by a size parameter whose value is not the size the
    engine divides by. ``data`` is the model's ``codegen_data()``; one with no
    reaction list says nothing of any rate and gives none, and so does one
    whose functions read none.
    """
    functions = data.get("functions") or ()
    if "reactions" not in data or not any(
        _RATEOF_PREFIX in f.get("expression", "") for f in functions
    ):
        return {}
    species = data.get("species") or []
    params = data.get("parameters") or []
    alone: dict[int, str] = {}
    for o in data.get("observables") or ():
        entries = list(o.get("entries") or ())
        if len(entries) == 1 and float(entries[0][1]) == 1.0:
            alone.setdefault(int(entries[0][0]), o["name"])
    terms: dict[int, list[str]] = {}
    unreadable: set[int] = set()
    for rxn in data.get("reactions") or []:
        net: dict[int, int] = {}
        for i in rxn.get("reactants", ()):
            net[int(i)] = net.get(int(i), 0) - 1
        for i in rxn.get("products", ()):
            net[int(i)] = net.get(int(i), 0) + 1
        rate = _reaction_rate_text(rxn, params, alone)
        per_species = bool(rxn.get("per_species_volume_scaling", False))
        for i, n in net.items():
            if n == 0:
                continue
            divisor = _species_divisor_text(species, i, params, alone) if per_species else ""
            if rate is None or divisor is None:
                unreadable.add(i)
                continue
            coeff = n * float(rxn.get("stat_factor", 1.0))
            term = f"({coeff!r})*{rate}"
            terms.setdefault(i, []).append(f"{term}/({divisor})" if per_species else term)
    out: dict[str, str] = {}
    for i, sp in enumerate(species):
        if sp.get("fixed", False):
            rate = "0"
        elif i in unreadable:
            continue
        else:
            rate = " + ".join(terms.get(i, ())) or "0"
            if sp.get("report_rateof_amount", False):
                k = int(sp.get("volume_param_idx0", -1))
                size = params[k]["name"] if 0 <= k < len(params) else None
                rate = f"{size or repr(float(sp.get('volume_factor', 1.0)))}*({rate})"
        out[f"{_RATEOF_PREFIX}{sp['name']}"] = f"({rate})"
    return out


def _reaction_rate_text(rxn: dict, params: list, alone: dict[int, str]) -> str | None:
    """A reaction's rate before its stat factor, as ``compute_rxn_rate`` forms
    it on the ODE path, or ``None`` where :func:`rateof_rate_laws` cannot state
    it. ``alone`` maps a species to the observable that holds it alone. A
    cross-compartment reaction's rate is in amount per time; each species'
    divisor is :func:`_species_divisor_text`'s."""
    kind = rxn.get("type")
    if kind == "functional":
        base = rxn.get("function_name") or ""
    elif kind == "elementary":
        k = list(rxn.get("rate_param_indices") or ())
        base = params[int(k[0])]["name"] if k and 0 <= int(k[0]) < len(params) else ""
    else:
        return None  # Michaelis–Menten
    if not base:
        return None
    factors = [base]
    if rxn.get("apply_species_factor", True):
        for i in rxn.get("reactants", ()):
            name = alone.get(int(i))
            if name is None:
                return None
            factors.append(name)
    return "*".join(factors)


def _species_divisor_text(
    species: list, i: int, params: list, alone: dict[int, str]
) -> str | None:
    """What ``compute_derivs_core`` divides a cross-compartment reaction's rate by
    for species *i*, from the lookup every emitter that scatters such a row
    reads (:func:`bngsim._codegen._psvs_row_divisor`): its live volume, read
    through the observable that holds the promoted compartment alone; else its
    size, by the size parameter's name where that is the species' size, so that
    a write to it, which moves the engine's divisor, moves this one; else the
    number. ``None`` where a live volume has no such observable, or a named size
    is not the number the engine divides by."""
    live, size, k = _psvs_row_divisor(species, i)
    if live >= 0:
        return alone.get(live)
    if 0 <= k < len(params):
        if float(params[k]["value"]) != float(species[i].get("volume_factor", 1.0)):
            return None
        return params[k]["name"]
    return repr(size)


def _written_out_length(expr: str, func_map: dict[str, str]) -> int:
    """How many characters ``expr`` would be written out with its functions, where
    that is past :data:`_INLINE_TEXT_LIMIT` and does not collect shorter; else 0
    (issue #1255). Nothing is written out to find it.

    A rate law whose functions share nodes (a diamond of rules) writes out
    exponentially in the depth, and where sympy cannot collect it (``sin(r_{i-1})
    + cos(r_{i-2})``) its derivative is as long again: deriving, checking and
    printing it took 3 s at 12 rules and 57 s at 18, for an analytical Jacobian
    that costs every Newton setup more to evaluate than differences of the
    right-hand side do. :func:`attach_functional_jacobian` declines from this.
    """
    predicted = _inlined_length(expr, func_map)
    if predicted is None or predicted <= _INLINE_TEXT_LIMIT:
        return 0
    return predicted if _compact_inlined(expr, func_map) is None else 0


def _inline_functions(
    expr: str,
    func_map: dict[str, str],
    _depth: int = 0,
    _seen: frozenset | None = None,
    memo: dict[str, str] | None = None,
) -> str | None:
    """Recursively substitute ``name`` → ``(expression)`` for every user
    function ``name`` referenced in ``expr``. Assignment rules and SBML
    functionDefinition results are stored as functions, so a rate law that
    references a derived quantity is flattened until only observables,
    parameters and ``time()`` remain. Returns ``None`` on cycle / excessive
    depth (algebraic rules are acyclic per SBML, so this guards malformed
    input only).

    ``memo``, when given, keeps each function's flattened body across calls.
    Without it a function shared by many callers is flattened again under every
    one of them, which is exponential in the depth of the sharing (issue #897:
    1.5 s on one SBML model's 77 rate laws). A body is stored only once it has
    flattened without a cycle, so nothing it reaches leads back to it, and
    reusing it under another caller cannot hide a cycle through that caller.
    """
    if _seen is None:
        _seen = frozenset()
    if _depth > 64:
        return None
    if _depth == 0:
        compact = _compact_inlined(expr, func_map)
        if compact is not None:
            return compact

    # Intersect the identifiers actually present in ``expr`` with ``func_map``,
    # rather than running a regex for every function name. ``func_map`` can hold
    # tens of thousands of entries on genome-scale mechanistic models, where the
    # per-name regex scan dominated build time; this is O(len(expr)).
    referenced = [n for n in set(_IDENT_RE.findall(expr)) if n in func_map]
    if not referenced:
        return expr

    out = expr
    for name in referenced:
        if name in _seen:
            return None  # cycle
        body = memo.get(name) if memo is not None else None
        if body is None:
            body = _inline_functions(func_map[name], func_map, _depth + 1, _seen | {name}, memo)
            if body is None:
                return None
            if memo is not None:
                memo[name] = body
        # Replace the bare identifier (the engine already resolved ``name()`` →
        # ``name`` for inter-function references at build time).
        out = re.sub(rf"\b{re.escape(name)}\b", f"({body})", out)
    return out


# GH #250: functions the emitter accepts as *input* but whose derivative it can
# never print, so a rate law using one over a differentiation variable is going to
# decline however long the derivation is allowed to run.
#
# Derived rather than listed by hand: differentiate every name in
# _SYMPY_FUNC_TO_EXPRTK the way differentiate_rate_law does (between
# _prepare_kinks and _finish_kinks, issue #507) and keep the ones whose result
# neither printer spells. None does now. Abs / Min / Max were here — sympy
# differentiates them to re()/im()/Heaviside — until the two kink steps gave
# Abs the derivative sign(a)·a' and spelled Heaviside as if(). ceiling / floor /
# sign were here — sympy leaves their derivative as an unevaluated Derivative,
# which is not a Function at all and needed _is_emittable's own fix above —
# until the step twins of issue #1128 gave them their derivative of 0.
#
# Catching the three before ``sp.diff`` is a build-time saving, not a behaviour
# change: the model declines either way. The saving was not marginal when Abs was
# still in the set — sympy is worst at exactly these constructs, and
# BIOMD0000000385's three Abs over its differentiation variables cost **138 s**
# discovering a decline against a 20 s budget, unbounded by it because one
# ``sp.diff`` cannot be interrupted — and the pre-check stays for a name the
# emitter map gains that derives to nothing printable.
#
# Matched on the type name during one traversal, because Min/Max are Application
# but *not* Function subclasses, so ``atoms(sp.Function)`` misses them.
#
# A name qualifies only when *every* argument position is underivable, and only
# when *neither* emitter could print the result. The scan below refuses the call
# as soon as a differentiation variable appears anywhere inside it, so a function
# that is differentiable in one argument, or printable by one emitter, would be
# pre-declined for cases that work. ``mratio`` is the first function on either
# count — closed form in its third argument only, and only in C (issue #457) — so
# it is deliberately absent. test_jacobian_symbolic.py re-derives the whole set.
_NONDIFFERENTIABLE_EMITTER_FUNCS: frozenset[str] = frozenset()


def _nondifferentiable_over(expr, targets: set[str]) -> str | None:
    """Name of a :data:`_NONDIFFERENTIABLE_EMITTER_FUNCS` node in a position that
    will be differentiated with respect to one of ``targets``, or ``None`` if the
    expression can be differentiated and emitted for all of them (GH #250).

    Two things keep this from over-declining, and the corpus has a model for each:

    * **The target intersection.** ``Abs(k) * A`` differentiates to ``Abs(k)``,
      perfectly emittable — only a *differentiation variable* under one of these
      functions is a problem, not a parameter.
    * **Piecewise conditions are not differentiated.** ``d/dx Piecewise((f, c), …)``
      is ``Piecewise((df/dx, c), …)``: the conditions are copied through verbatim,
      so a blocked function inside one is emitted unchanged and stays legal.
      ``MODEL1006230034`` is the case — ``Piecewise(…, mincond_J_K < Abs(deltaPsi))``
      over ``deltaPsi``, a differentiation variable — and it keeps a complete
      analytical Jacobian today. A position-blind scan would take it away.

    Hence an explicit walk rather than ``preorder_traversal``: the recursion has to
    skip the condition half of every ``ExprCondPair``.
    """
    try:
        import sympy as sp
    except ImportError:
        return None
    stack = [expr]
    while stack:
        node = stack.pop()
        name = type(node).__name__
        if (
            name in _NONDIFFERENTIABLE_EMITTER_FUNCS
            and {str(s) for s in node.free_symbols} & targets
        ):
            return name
        if isinstance(node, sp.Piecewise):
            stack.extend(value for value, _cond in node.args)
        else:
            stack.extend(node.args)
    return None


_kink_sympy_cache: dict = {}


def _kink_bindings(sp) -> dict:
    """``{"absval": class}``: ``Abs`` with the derivative the emitters can print
    (issue #507). sympy's own ``Abs`` differentiates to ``re()`` / ``im()`` over
    the plain (not known real) symbols the parser creates; this twin
    differentiates to ``sign(a)``, so ``d|a|/dx = sign(a)·a'`` — the size of
    ``a'``, where the Piecewise ``(a, a >= 0), (-a, True)`` would copy ``a`` into
    the condition and both branches and grow exponentially in nested ``abs``.
    Built once, for the reason :func:`engine_sympy_bindings` gives."""
    bindings = _kink_sympy_cache.get("bindings")
    if bindings is None:

        class absval(sp.Function):
            nargs = 1

            def fdiff(self, argindex=1):
                return sp.sign(self.args[0])

        # Issue #1126: sympy's d/da Max(a1, …, an) is Heaviside(a1 − Max(a2, …,
        # an)), a half at a tie, so a tie of n arguments weighs n/2 in all. These
        # binary twins, folded by _prepare_kinks, weigh any tie 1, split as
        # absval's sign(0) = 0 splits one: what a central difference reads there.
        def binary(name: str, sign: int):
            def fdiff(self, argindex=1):
                a, b = self.args if argindex == 1 else self.args[::-1]
                return sp.Heaviside(sign * (a - b), sp.S.Half)

            return type(name, (sp.Function,), {"nargs": 2, "fdiff": fdiff})

        # Issue #1227: clamp(lo, x, hi) is ExprTk's e_clamp, `lo` where x < lo,
        # else `hi` where x > hi, else `x`, tested in that order, so crossed
        # bounds (lo > hi) give `lo` below it and `hi` from it on, which no
        # Max/Min pair spells. Its derivative in each argument is the region
        # where that argument is the value, each edge split as the binary twins
        # split a tie: x between the bounds; lo below it; hi above both.
        def clamp_fdiff(self, argindex=1):
            lo, x, hi = self.args

            def step(u):
                return sp.Heaviside(u, sp.S.Half)

            if argindex == 1:
                return step(lo - x)
            if argindex == 2:
                return step(x - lo) * step(hi - x)
            return step(x - lo) * step(x - hi)

        bindings = {
            "absval": absval,
            "maxval": binary("maxval", 1),
            "minval": binary("minval", -1),
            "clampval": type("clampval", (sp.Function,), {"nargs": 3, "fdiff": clamp_fdiff}),
        }
        _kink_sympy_cache["bindings"] = bindings
    return bindings


def _prepare_kinks(expr, targets: set[str], *, abs_twin: bool = True):
    """Before differentiation (issue #507): every ``Abs`` over a differentiation
    variable becomes the ``absval`` twin of :func:`_kink_bindings`, and every
    ``Max`` / ``Min`` over one a fold of the binary ``maxval`` / ``minval`` twins
    (issue #1126), whose derivative splits a tie. Neither is needed over
    parameters only, where the call is a value factor of the derivative and
    prints best as itself. The walk skips the condition half of every
    ``Piecewise`` pair for the reason :func:`_nondifferentiable_over` gives: a
    condition is copied through undifferentiated, so a call inside one is fine
    as it is. ``abs_twin=False`` leaves ``Abs`` as it is, for a caller that
    wants only the tie weights (issue #1530).
    """
    try:
        import sympy as sp
    except ImportError:
        return expr
    kinks = _kink_bindings(sp)
    absval = kinks["absval"]
    folds = {sp.Max: kinks["maxval"], sp.Min: kinks["minval"]}

    def touches(node) -> bool:
        return bool({str(sym) for sym in node.free_symbols} & targets)

    def walk(node):
        if isinstance(node, sp.Piecewise):
            return sp.Piecewise(*[(walk(value), cond) for value, cond in node.args])
        if not node.args:
            return node
        new_args = [walk(arg) for arg in node.args]
        if any(n is not o for n, o in zip(new_args, node.args, strict=True)):
            node = node.func(*new_args)
        if abs_twin and isinstance(node, sp.Abs) and touches(node):
            return absval(node.args[0])
        if type(node) in folds and touches(node):
            # A left fold, since sympy flattens a nested Max: the weights of a
            # three-way tie are 1/4, 1/4, 1/2, and still sum to 1.
            return functools.reduce(folds[type(node)], node.args)
        return node

    return walk(expr)


def _finish_kinks(deriv):
    """After differentiation (issue #507): each twin of :func:`_prepare_kinks`
    goes back to its call, so a value factor prints as ``abs()``, ``max()`` or
    ``min()``; and ``Heaviside(u, h)``, what the twins differentiate to, becomes
    the step the emitters print as ``if()``, ``h`` at ``u = 0``. That was 1, and
    at a tie of ``min(A, B)`` over an ``A == B`` two symmetric reactions hold
    for the whole run, J·s counted dA/dp twice: dY/dkp 5.77 for 2.88 (issue
    #1126). It is spelled as a blend of two one-condition steps, since sympy's
    Piecewise collapse recurses without end on a three-branch one over a nested
    min / max. A tie is a switching surface, where the C++ self-check judges
    nothing (issue #511)."""
    try:
        import sympy as sp
    except ImportError:
        return deriv
    kinks = _kink_bindings(sp)
    absval = kinks["absval"]
    clampval = kinks["clampval"]
    folds = {kinks["maxval"]: sp.Max, kinks["minval"]: sp.Min}
    deriv = deriv.replace(
        lambda n: isinstance(n, sp.Heaviside),
        lambda n: (
            (1 - n.args[1]) * sp.Piecewise((1, n.args[0] > 0), (0, True))
            + n.args[1] * sp.Piecewise((1, n.args[0] >= 0), (0, True))
        ),
    )
    memo: dict = {}

    def back(node):
        if not node.args:
            return node
        out = memo.get(node)
        if out is not None:
            return out
        if type(node) in folds:
            # One call over every leaf of the fold, unevaluated: the leaves are
            # the arguments of a Max sympy has already simplified. Rebuilt a
            # level at a time and evaluated, as ``replace`` does, each Max
            # re-ran its local-zero search over all the arguments it flattens,
            # and a max of 16 took 11 s to differentiate.
            leaves, stack = [], [node]
            while stack:
                n = stack.pop()
                if type(n) is type(node):
                    stack.extend(reversed(n.args))
                else:
                    leaves.append(back(n))
            out = folds[type(node)](*leaves, evaluate=False)
        else:
            args = [back(a) for a in node.args]
            out = (
                node.func(*args)
                if any(a is not o for a, o in zip(args, node.args, strict=True))
                else node
            )
            if type(out) is absval:
                out = sp.Abs(out.args[0])
            elif type(out) is clampval:
                # The engine's order of tests, which every emitter prints.
                lo, x, hi = out.args
                out = sp.Piecewise((lo, x < lo), (hi, x > hi), (x, True))
        memo[node] = out
        return out

    return back(deriv)


# ─── Issue #1128: a rounding call over the state ──────────────────────────
#
# ``ceiling``, ``floor`` and ``sign`` step and are flat between their steps, so
# their derivative is 0 wherever they have one, as ``if()``'s branches are
# differentiated with the jump between them left out. They were declined over
# a differentiation variable (GH #250) while nothing located their steps in the
# state. Since #1068 each one is rooted where it jumps (and SBML's by its GH #244
# trigger), so a step between two of them is smooth and a jump is a restart.
#
# The decline cost more than the analytical Jacobian. On CVODE's difference
# quotient, a run that starts on a step -- ``0.01*ceil(0.4*X)*X`` from X = 10 --
# perturbs X across it and reads a slope of -7e5 for -0.04. Newton's updates
# under that matrix are too small to fail, so the corrector kept the predictor
# for as long as CVODE kept the matrix, and X came back 5 % off with no error.
#
# Hence twins, as for ``abs`` and the zero base: before ``sp.diff`` each call
# over a target becomes one whose ``fdiff`` is 0, and afterwards it goes back,
# so a value factor prints as the call it is.
_step_sympy_cache: dict = {}


def _step_bindings(sp) -> dict:
    """``{name: (call, twin)}`` for each rounding call, the twin's derivative 0
    and *call* what it goes back to (issue #1128). ``sgn`` is the engine's
    spelling of ``sign``, which sympy parses as a function no emitter prints, so
    it goes back as ``sign``. Built once, for the reason
    :func:`engine_sympy_bindings` gives."""
    bindings = _step_sympy_cache.get("bindings")
    if bindings is None:

        def twin(name: str):
            return type(name, (sp.Function,), {"nargs": 1, "fdiff": lambda self, i=1: sp.S.Zero})

        calls = {"ceiling": sp.ceiling, "floor": sp.floor, "sign": sp.sign, "sgn": sp.sign}
        bindings = {name: (call, twin(f"step{name}")) for name, call in calls.items()}
        _step_sympy_cache["bindings"] = bindings
    return bindings


def _prepare_steps(expr, targets: set[str]):
    """Before differentiation (issue #1128): every ``ceiling``, ``floor``,
    ``sign`` and ``sgn`` over a differentiation variable becomes its twin of
    :func:`_step_bindings`. The condition half of every ``Piecewise`` pair is
    left as it is, for the reason :func:`_nondifferentiable_over` gives."""
    try:
        import sympy as sp
    except ImportError:
        return expr
    twins = _step_bindings(sp)

    def walk(node):
        if isinstance(node, sp.Piecewise):
            return sp.Piecewise(*[(walk(value), cond) for value, cond in node.args])
        if not node.args:
            return node
        new_args = [walk(arg) for arg in node.args]
        if any(n is not o for n, o in zip(new_args, node.args, strict=True)):
            node = node.func(*new_args)
        pair = twins.get(type(node).__name__)
        if (
            pair is not None
            and len(node.args) == 1
            and {str(s) for s in node.free_symbols} & targets
        ):
            return pair[1](*node.args)
        return node

    return walk(expr)


def _finish_steps(deriv):
    """After differentiation (issue #1128): each twin goes back to its call.

    One ``has`` and at most one ``replace``, as in :func:`_finish_zero_bases`:
    a ``replace`` per twin, asked of every derivative, cost BIOMD0000000628 1.7 s
    of its 20 s derivation budget, on a model with no rounding call at all."""
    try:
        import sympy as sp
    except ImportError:
        return deriv
    back = {twin: call for call, twin in _step_bindings(sp).values()}
    if not deriv.has(*back):
        return deriv
    return deriv.replace(lambda n: type(n) in back, lambda n: back[type(n)](*n.args))


# ─── Issue #541: a power whose base is exactly zero ────────────────────────
#
# sympy's power rule, d(b^e) = b^e·(e'·log(b) + b'·e/b), is written for b ≠ 0.
# At a base of exactly zero it builds log(0) and e/0, both ``zoo``, and the sum
# folds to ``nan`` — so every derivative that reaches such a node carries a
# symbolic ``nan``, which no emitter prints, and the model declines. The truth is
# much simpler: 0^e is a step in its exponent — 0 for e > 0, 1 at e = 0, +inf
# for e < 0 — and constant on each side, so its derivative is 0 wherever it has
# one.
#
# A model rarely writes a zero base, but sympy builds one from a construct models
# write all the time: it distributes a power over the branches of a Piecewise, so
# ``if(c, u, 0)^(a-1)`` parses as ``Piecewise((u^(a-1), c), (0^(a-1), True))``.
# ``SIR_v5``'s seasonal pulse is that shape, with ``a`` itself an ``if()`` chain
# selecting one parameter per year on the day counter ``t`` — so its exponent
# reads both the clock and every ``a_20xx``, and ``∂/∂t`` and ``∂/∂a_2021`` both
# came back ``nan`` on the off-season branch, where the value is a constant 0.
#
# Hence the twin, as for ``abs`` above: before ``sp.diff`` the node becomes
# ``zeropow(b, e)``, whose ``fdiff`` is 0, and afterwards it goes back to the
# ``Pow`` it stands for, so a derivative that carries the power as a value factor
# prints exactly as it did.
#
# Only an exponent whose *values* are run-constants is twinned. Then e changes
# only where one of its ``if()`` conditions crosses, and a crossing already has
# its treatment on each consumer: a switching surface to the self-check (#511),
# and the #68 gate plus the #48 / #150 jump — computed from the right-hand side on
# either side, so it covers a step of 0^e there too — to the sensitivity RHS. An
# exponent that reads the state or the clock in a value, ``0^(x-1)``, is a step
# in the state that nothing locates, so it keeps the ``nan`` and keeps declining.
# The one point left over is a parameter sitting exactly on the step, e = 0:
# there the twin answers the derivative of the constant branch the run is on,
# which is how every ``if()`` over run-constants is already differentiated
# (issue #382's ground).
_zero_base_sympy_cache: dict = {}


def _zero_base_bindings(sp) -> dict:
    """``{"zeropow": class}``: a power with an exactly-zero base whose derivative
    is 0 (issue #541). Built once, for the reason :func:`engine_sympy_bindings`
    gives."""
    bindings = _zero_base_sympy_cache.get("bindings")
    if bindings is None:

        class zeropow(sp.Function):
            nargs = 2

            def fdiff(self, argindex=1):
                return sp.S.Zero

        bindings = {"zeropow": zeropow}
        _zero_base_sympy_cache["bindings"] = bindings
    return bindings


def _is_zero_base_power(node, sp) -> bool:
    # ``is_Number`` first, so a symbolic base never runs an assumptions query.
    # ``is_zero`` rather than ``== 0``: sympy >= 1.13 no longer calls ``Float(0.0)``
    # equal to ``Integer(0)``, and a model may write either.
    return isinstance(node, sp.Pow) and node.base.is_Number and bool(node.base.is_zero)


def _value_symbol_names(node, sp) -> set[str]:
    """Names of the free symbols of ``node`` outside every ``Piecewise``
    condition — the symbols its *value* is computed from."""
    names: set[str] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, sp.Symbol):
            names.add(n.name)
        elif isinstance(n, sp.Piecewise):
            stack.extend(value for value, _cond in n.args)
        else:
            stack.extend(n.args)
    return names


def _prepare_zero_bases(expr, targets: set[str], constants: set[str]):
    """Before differentiation (issue #541): a power with an exactly-zero base
    becomes the ``zeropow`` twin of :func:`_zero_base_bindings`, when its exponent
    reads one of ``targets`` and its exponent's values read nothing but
    ``constants`` (see the note above).

    The ``targets`` test keeps this to the nodes whose derivative is ``nan``
    today: ``sp.diff`` never reaches the power rule of a node free of the
    differentiation variable, so a model that attaches today is left exactly as
    it is. Piecewise conditions are not walked, for the reason
    :func:`_nondifferentiable_over` gives. Returns ``expr`` itself when nothing
    qualifies.
    """
    try:
        import sympy as sp
    except ImportError:
        return expr
    if not any(_is_zero_base_power(p, sp) for p in expr.atoms(sp.Pow)):
        return expr
    zeropow = _zero_base_bindings(sp)["zeropow"]

    def walk(node):
        if isinstance(node, sp.Piecewise):
            pairs = [(walk(value), cond) for value, cond in node.args]
            if all(new is old for (new, _), (old, _) in zip(pairs, node.args, strict=True)):
                return node
            return sp.Piecewise(*pairs)
        if not node.args:
            return node
        new_args = [walk(arg) for arg in node.args]
        if any(n is not o for n, o in zip(new_args, node.args, strict=True)):
            node = node.func(*new_args)
        if (
            _is_zero_base_power(node, sp)
            and {s.name for s in node.exp.free_symbols} & targets
            and _value_symbol_names(node.exp, sp) <= constants
        ):
            return zeropow(node.base, node.exp)
        return node

    return walk(expr)


def _finish_zero_bases(deriv):
    """After differentiation (issue #541): ``zeropow`` goes back to the power it
    stands for."""
    try:
        import sympy as sp
    except ImportError:
        return deriv
    zeropow = _zero_base_bindings(sp)["zeropow"]
    if not deriv.has(zeropow):
        return deriv
    return deriv.replace(lambda n: isinstance(n, zeropow), lambda n: sp.Pow(*n.args))


# ─── Core: differentiate w.r.t. observables ────────────────────────────────


def finite_parameter_names(core, constant_names: Collection[str]) -> frozenset[str]:
    """The names of ``constant_names`` that are the model's parameters set to
    a finite number: what a rate law reads of one is a finite number wherever
    a run computes it, so a 0 times one is 0 to the engine as to sympy (issue
    #1514). A plain parameter, and a derived one whose expression is finite
    wherever theirs are (``kz = 2*kx``, :func:`bngsim._expr_c.finite_through`).
    Not a derived parameter a quotient or a call defines, which ``k1/k3``
    makes inf at k3 = 0, nor a table function, nor a parameter set to an
    infinity, nor a slot bngsim synthesized (one holds a function's value)."""
    plain: set[str] = set()
    derived: dict[str, str] = {}
    for name, is_derived, internal, value, text in zip(
        core.param_names,
        core.param_is_expression,
        core.param_is_internal,
        core.get_param_values(),
        core.param_expressions,
        strict=True,
    ):
        if internal or not math.isfinite(float(value)):
            continue
        if is_derived:
            derived[name] = text
        else:
            plain.add(name)
    return finite_through(plain, derived).intersection(constant_names)


def differentiate_rate_law(
    rate_expr: str,
    func_map: dict[str, str],
    observable_names: set[str],
    constant_names: set[str],
    deadline: float | None = None,
    finite_names: Collection[str] = frozenset(),
):
    """Differentiate a rate-law expression w.r.t. each observable it depends on.

    The **consumer-agnostic primitive**. Returns ``{observable_name:
    sympy_expr}`` for every observable whose partial derivative is non-zero, or
    ``None`` to signal the FD fallback. Returned expressions are in observable /
    parameter / time symbols (live in the interpreted evaluator) and are the
    shared input for the ExprTk emitter now and a C emitter later.

    Parameters
    ----------
    rate_expr : str
        The reaction's rate-law expression in ExprTk grammar.
    func_map : dict[str, str]
        ``function_name → expression`` for every user function (assignment
        rules, inlined functionDefinitions, nested rate-law helpers).
    observable_names : set[str]
        Names that are state-coupled (differentiation variables).
    constant_names : set[str]
        Names safe to treat as constants (plain / expression parameters,
        compartment volumes). Any free symbol that is neither an observable,
        a constant, nor ``time`` triggers the fallback — this is what rejects a
        hidden state (e.g. a rate-rule-target parameter) instead of silently
        differentiating it as a constant.
    deadline : float, optional
        Absolute :func:`_derivation_clock` reading past which the differentiation is
        abandoned by raising :class:`_DerivationBudgetExceeded` (GH #95), checked
        before each per-observable ``sp.diff`` so one pathological rate law cannot
        run the build-time derivation unbounded. ``None`` (the default, used by
        the codegen emitter) means no budget.
    finite_names : Collection[str], optional
        The constants that are the model's parameters set to a finite number
        (:func:`finite_parameter_names`). With the observables, they are the
        names a 0 times which is a written 0 (issue #1514,
        :func:`bngsim._expr_c.sympy_drops_a_nan`).
    """
    try:
        import sympy as sp
    except ImportError:
        return None

    inlined = _inline_functions(rate_expr, func_map)
    if inlined is None:
        _declined(
            f"rate law {_short(rate_expr)} references its functions in a cycle, or nests "
            "them more than 64 deep",
            kind="function_cycle",
        )
        return None

    # A clamp() is a bend like abs / min / max, which this path differentiates
    # through the kink twins below wherever they appear (issue #1227). ExprTk's
    # other calls are read as their closed forms, so ``sum(a, b)`` is ``a + b``
    # here as it is in the sensitivity RHS's ∂f/∂p (issue #1803).
    sym_expr = _exprtk_to_sympy(
        inlined, bends=True, closed_forms=True, finite=set(observable_names) | set(finite_names)
    )
    if sym_expr is None:
        _declined(f"rate law {_short(rate_expr)} could not be parsed into sympy", kind="unparsed")
        return None

    # Build aliased name sets to match what _exprtk_to_sympy produced. Python
    # keywords only, matching `_build_local_dict` above — nothing here reaches
    # `sp.ccode`, so C reserved words are not a round-trip hazard (GH #108).
    def _alias(n: str) -> str:
        return _alias_keyword_param(n) if n in _PY_KEYWORD_PARAM_NAMES else n

    obs_alias = {_alias(o): o for o in observable_names}
    allowed = set(obs_alias) | {_alias(c) for c in constant_names} | {_TIME_SYM}

    free = {str(s) for s in sym_expr.free_symbols}
    if not free.issubset(allowed):
        # An un-inlined function name or an unrecognized (possibly state)
        # symbol survived → cannot guarantee a correct analytical derivative.
        _declined(
            f"rate law {_short(rate_expr)} still carries {sorted(free - allowed)} after "
            "inlining, which is neither an observable, a constant nor time (a hidden "
            "state, or a function that could not be inlined)",
            kind="unresolved_symbol",
        )
        return None

    targets = {a for a in obs_alias if a in free}
    # Issue #507: an Abs over a differentiation variable gets a derivative the
    # emitters print (sign(a)·a'); Max / Min get theirs spelled after the fact.
    sym_expr = _prepare_kinks(sym_expr, targets)
    # Issue #1128: a rounding call over the state is flat between its rooted steps.
    sym_expr = _prepare_steps(sym_expr, targets)
    # Issue #541: a power with a zero base is a step in its exponent, not a nan.
    sym_expr = _prepare_zero_bases(sym_expr, targets, allowed - set(obs_alias) - {_TIME_SYM})

    # GH #250: fall back *before* differentiating when the answer is already
    # decided. See _NONDIFFERENTIABLE_EMITTER_FUNCS — this is the same decline the
    # _is_emittable check below would reach, minus the derivation, and on the one
    # corpus model that hit it that was 138 s minus.
    blocked = _nondifferentiable_over(sym_expr, targets)
    if blocked is not None:
        _declined(
            f"rate law {_short(rate_expr)} applies {blocked} to a differentiation "
            "variable, and no emitter can print that derivative",
            kind="nondifferentiable",
        )
        return None

    result: dict = {}
    # Sorted so the emitted ExprTk/C derivative ordering is deterministic
    # regardless of set hash-seed — ``observable_names`` is a set, so iterating it
    # ordered the result (and every downstream ``d0``/``d1`` temporary and its
    # scatter) by PYTHONHASHSEED. Codegen output is content-addressed and cached,
    # so a rate law reading two or more observables re-hashed on every process and
    # missed its own ``.so``. The saturable twin
    # (``_saturable_jacobian.differentiate_rate_law_native``) already sorts for
    # exactly this reason; this is the sympy branch catching up. Ordering never
    # affects the numerical result.
    for alias, obs_name in sorted(obs_alias.items()):
        if alias not in free:
            continue
        if _check_deadline(deadline):
            # GH #95: bail out of an over-budget derivation mid-rate-law so a
            # single law coupling many observables cannot blow the budget.
            raise _DerivationBudgetExceeded
        deriv = _finish_steps(
            _finish_zero_bases(_finish_kinks(sp.diff(sym_expr, sp.Symbol(alias))))
        )
        if deriv == 0:
            continue
        reason = _non_emittable_reason(deriv)
        if reason is not None:
            kind = "non_emittable"
            if reason == _NON_FINITE_REASON:
                kind = "nonfinite_derivative"
                reason += _nonfinite_value_note(sym_expr)
            _declined(
                f"the derivative of rate law {_short(rate_expr)} with respect to "
                f"{obs_name} {reason}",
                kind=kind,
            )
            return None
        result[obs_name] = deriv
    # Empty dict is a *success* (the rate has no state dependence ⇒ a zero
    # Jacobian column), distinct from None (could-not-differentiate ⇒ FD). The
    # caller must not treat the constant-rate case as a fallback trigger.
    return result


#: Boolean node types at least one emitter can print. Everything else in the
#: family is refused by :func:`_is_emittable` — see the note there (issue #460).
_EMITTABLE_BOOLEAN_FUNCS = frozenset({"And", "Or", "Not", "ITE"})

_NON_FINITE_REASON = "carries a symbolic zoo / oo / nan (an unresolved singularity)"


def _nonfinite_value_note(value) -> str:
    """The rest of a :data:`_NON_FINITE_REASON` decline when the rate law itself is
    what is non-finite (issue #541), or ``""``.

    ``value`` is the rate law as parsed, before any derivative. When it already
    holds a symbolic non-finite atom, every derivative that carries the atom along
    was going to decline, and "the derivative carries" names the wrong culprit: the
    thing to fix is the rate law, and usually it is a division by zero on one
    ``if()`` branch, which sympy folds to ``zoo`` while parsing. ``SIR_v4`` is the
    case: its year-selected shape parameters end in ``if(t<=1461, a_2024, 0)``, and
    its pulse divides by them. The note names the branch by the conditions that
    lead to it, outermost first, printed the way the model spells them.

    The model is still declined. sympy's ``zoo`` is unsigned and does not follow
    the engine's IEEE arithmetic (``1**zoo`` is ``nan`` where ``pow(1, inf)`` is
    ``1``), so a branch sympy reads as non-finite may be finite at run time, and a
    derivative emitted as non-finite there would stop a solve the finite-difference
    Jacobian and CVODES' difference quotient complete.
    """
    try:
        import sympy as sp
    except ImportError:
        return ""
    bad = (sp.zoo, sp.oo, -sp.oo, sp.nan)
    if not value.has(*bad):
        return ""
    conditions: list = []
    node = value
    while node not in bad:
        if isinstance(node, sp.Piecewise):
            for i, (branch, cond) in enumerate(node.args):
                if branch.has(*bad):
                    conditions.extend(sp.Not(c) for _branch, c in node.args[:i])
                    if cond is not sp.true:
                        conditions.append(cond)
                    node = branch
                    break
            else:
                return ""  # only a condition holds it, and a condition is not the value
        else:
            node = next((arg for arg in node.args if arg.has(*bad)), None)
            if node is None:
                return ""
    if not _printer_cache:
        _printer_cache.append(_make_printer()())
    try:
        where = [_printer_cache[0].doprint(c) for c in conditions]
    except Exception:
        where = []
    if not where:
        return (
            ", which the rate law itself already has: sympy reads a division by zero, or "
            "another singularity, in it before any derivative is taken"
        )
    return (
        ", which the rate law itself already has where "
        + " and ".join(where)
        + ": sympy reads a division by zero, or another singularity, on that branch before "
        "any derivative is taken"
    )


def unemitted_derivative_reason(deriv, value) -> str:
    """Why ``sympy_to_c`` refused ``deriv``, a derivative of the rate law ``value``,
    as the rest of a sentence that starts with the derivative (issue #541).

    The sensitivity RHS used to say "not representable in C (non-differentiable or
    unsupported function)" for every refusal, which for a non-finite atom sent the
    reader looking for a function that is not there — including one the emitters'
    rewrites folded in themselves (:func:`_folds_nonfinite`)."""
    reason = _non_emittable_reason(_normalize_booleans(deriv))
    if reason == _NON_FINITE_REASON:
        return reason + _nonfinite_value_note(value)
    if reason is not None:
        return reason
    try:
        folded = _folds_nonfinite(_emitter_rewrites(_normalize_booleans(deriv)))
    except Exception:
        folded = False
    if folded:
        return (
            f"{_NON_FINITE_REASON} once the emitters' rewrites have run: a condition they "
            "build over the rate law's if() branches folds a division by zero on one of them"
        )
    return "is not representable in C (non-differentiable or unsupported function)"


def _non_emittable_reason(expr) -> str | None:
    """Why ``expr`` cannot be emitted, or ``None`` when every function in it maps
    to a builtin one of the emitters has (:func:`_is_emittable` is this predicate).
    Refuses a derivative that introduced Heaviside / DiracDelta / special
    functions, any unevaluated ``Derivative`` (GH #250), and any boolean node no
    printer has a spelling for (issue #460); the reason names the offending node,
    for the decline log line of issue #506."""
    try:
        import sympy as sp
        from sympy.logic.boolalg import BooleanFunction
    except ImportError:
        return "cannot be checked because sympy is not importable"
    # An unevaluated Derivative is sympy saying it *cannot* differentiate the
    # node: sign, floor and ceiling all come back as `Derivative(f(x), x)`. It is
    # not a Function, so the atoms() scan below never sees it, and both printers
    # then fall through to printing it verbatim — `Derivative(sign(x), x)` is not
    # an ExprTk builtin, and `Derivative(...)` is not a declared C function, so
    # what reached the emitter was a broken derivative rather than a fallback to
    # FD. Checked first because it is the cheap structural case (GH #250).
    if expr.has(sp.Derivative):
        return "carries an unevaluated Derivative (a node sympy could not differentiate)"
    # A symbolic ComplexInfinity / Infinity / NaN cannot be emitted: printed
    # verbatim it reads ``zoo`` / ``oo`` / ``nan``, which ExprTk rejects and the C
    # compiler will not build. sympy yields one where it could not resolve a
    # singularity — differentiating a Piecewise guarded by an ``Eq`` over a
    # removable singularity puts ``zoo`` in the guarded branch, reachable via the
    # ``==`` rewrite (GH #335) — so decline to the finite-difference Jacobian. The
    # emitters keep their post-print ``nan``/``inf`` check as well, for a non-finite
    # *literal* folded in while printing (e.g. a ``1.0/0.0``); this catches the
    # symbolic singletons that check's regex does not spell.
    if expr.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        return _NON_FINITE_REASON
    for fn in expr.atoms(sp.Function):
        name = type(fn).__name__
        # Piecewise is a Function subclass in sympy but the printer emits it as
        # nested if(); relational conditions inside are handled by StrPrinter.
        if name == "Piecewise":
            continue
        # Either emitter having a spelling is enough to get past here; the one
        # that has none refuses on its own, and its caller falls back. Until
        # issue #457 the two tables held the same names and this asked only the
        # ExprTk one, which then read as the general question. ``mratio_dz`` is
        # the first name only C can render — ExprTk has no such function, and
        # writing the identity out instead would hand the interpreted engine a
        # derivative that throws where the compiled helper falls back.
        if name not in _SYMPY_FUNC_TO_EXPRTK and name not in _SYMPY_FUNC_TO_C:
            return f"carries the function {name}, which no emitter spells"
    # Boolean nodes are ``Application`` but not ``Function``, so the scan above
    # is blind to them in the same way it is blind to ``Min`` and ``Max``. Three
    # of them have a printer method of their own, plus ``ITE``, which
    # ``_normalize_booleans`` rewrites into those three on the way into either
    # emitter (this predicate also runs before that rewrite, in
    # ``differentiate_rate_law``, so it has to let one through). Anything else
    # falls through to sympy's own spelling, and sympy's spellings are not the
    # engine's: ``Implies`` and ``Equivalent`` print under their class names,
    # which nothing accepts, and ``Xor`` prints infix ``^``, which ExprTk reads
    # as EXPONENTIATION. That last one would be a wrong number rather than a
    # refusal.
    #
    # No rate law in the corpus produces any of the three, and no rewrite here
    # builds one: ``_rewrite_logicals`` emits only ``And``/``Or``/``Not``/``Eq``/
    # ``Ne``. The guard is here because the blind spot that let ``Max`` print
    # its class name for so long (issue #460) is this same blind spot, and the
    # cost of being wrong differs by a lot between the two.
    #
    # That last paragraph is a claim about reachability, so it is checked rather
    # than asserted: ``test_no_rate_law_produces_a_boolean_node_with_no_spelling``
    # in python/tests/test_emitter_target_acceptance.py puts every condition a
    # rate law may be written in through the parse above and looks at what comes
    # back (issue #464). The engine has ``xor``, ``nand``, ``nor`` and ``xnor``
    # as operators, so a model may be written with one; nothing rewrites them on
    # the way into sympy, so the parse declines and the model keeps the
    # finite-difference Jacobian. Teaching the parse one of them is what would
    # make an ``Xor`` reachable, and it needs a spelling here first.
    for node in expr.atoms(BooleanFunction):
        if type(node).__name__ not in _EMITTABLE_BOOLEAN_FUNCS:
            return f"carries the boolean node {type(node).__name__}, which no emitter spells"
    return None


def _is_emittable(expr) -> bool:
    """True iff every function in ``expr`` maps to a builtin one of the emitters has."""
    return _non_emittable_reason(expr) is None


def _normalize_booleans(expr):
    """Rewrite sympy ``ITE`` nodes into the ``And`` / ``Or`` / ``Not`` form the
    printers can emit, or return ``expr`` unchanged when it has none.

    ``ITE`` is a ``Boolean``, not a ``Function``, so ``_is_emittable``'s
    ``atoms(Function)`` scan does not see it (the same blind spot ``Min`` / ``Max``
    have) and both printers fall through to a literal ``ITE(...)`` the engine
    cannot parse. sympy folds a relational over a Piecewise into one — e.g.
    ``And(Eq(if(c,1,0), 1), rest)`` becomes ``ITE(c, rest, False)`` — which the
    ``==`` rewrite (GH #335) newly makes reachable: a rate law comparing a 1/0
    ``if`` to a constant is a common BNGL boolean-coercion idiom.

    ``ITE(c, t, f)`` is exactly ``(c & t) | (~c & f)``, a boolean identity, and
    on the branches an ITE actually carries (``t`` / ``f`` are booleans, since
    sympy only builds ITE in boolean context) sympy collapses any ``True`` /
    ``False`` branch on construction — ``ITE(c, rest, False)`` → ``And(c, rest)``
    — leaving pure And/Or/Not/relationals every printer already handles. Guarded
    on ``has(ITE)`` so every ITE-free expression is returned untouched and its
    emitted text is byte-for-byte unchanged.

    Both emitters run it twice (issue #541): on the derivative as it arrives, and
    again after their rewrites, because :func:`_guard_exponent_log_at_zero` builds
    a condition of its own, ``Eq(base, 0) & (exp > 0)``, and sympy folds that into
    an ITE as soon as the base or the exponent is a Piecewise — a Hill exponent
    selected by an ``if()``, or ``SIR_v5``'s year-selected pulse shape. The one
    pass before the rewrites let that ITE reach the printers, so ExprTk refused
    the derivative and the Jacobian declined, and the C compiler refused it and a
    forward-sensitivity run raised instead of running.
    """
    try:
        import sympy as sp
        from sympy.logic.boolalg import ITE
    except ImportError:
        return expr
    if not expr.has(ITE):
        return expr
    return expr.replace(ITE, lambda c, t, f: sp.Or(sp.And(c, t), sp.And(sp.Not(c), f)))


def _divides_by(node, sym, sp):
    """True when ``node`` contains ``sym`` under a negative power — i.e. when
    evaluating it performs a division by ``sym``."""
    return any(
        isinstance(sub, sp.Pow) and sub.base == sym and sub.exp.is_negative is True
        for sub in sp.preorder_traversal(node)
    )


def _symbol_multiple_quotient(base, sym, sp):
    """``base / sym`` when ``sym`` divides ``base`` as a factor, computed
    structurally, or ``None`` (GH #96).

    This is the exact question :func:`_remove_removable_power_denominators` asks,
    and the only one it can act on: it needs ``base = q·sym`` so that
    ``base^n / sym`` can become ``q · base^(n-1)``. ``sp.cancel`` answered it by
    normalising the whole rational expression first, which is unbounded work on a
    large ``Add`` and is thrown away whenever ``sym`` does not divide ``base`` at
    all — the overwhelmingly common case, since a base that merely *mentions*
    ``sym`` (``Km + sym``) is not a multiple of it.

    Handles the three shapes that can be one:

    * ``sym`` itself → ``1``;
    * a ``Mul`` carrying ``sym`` as a first-power factor → the other factors;
    * an ``Add`` whose every term is itself such a multiple → the sum of the
      term quotients (``a·sym + b·sym`` → ``a + b``), which is the one case a
      purely local ``Mul`` test would miss and ``cancel`` did catch.

    Anything else — a genuine sum like ``Km + sym``, a power ``sym^2``, a
    transcendental — is not a multiple of ``sym`` and returns ``None``.

    **The quotient may still mention ``sym``** (GH #388). GH #96 required it not
    to, inheriting the bar from ``cancel``, which reports a quotient only when
    normalisation eliminates ``sym`` outright. That bar is stricter than the
    rewrite needs: the extraction above returns ``q`` with ``q·sym == base`` *by
    construction*, so ``base^n/sym == q·base^(n-1)`` is an identity whatever ``q``
    contains. Requiring ``q`` to be ``sym``-free cost the commonest saturating
    shape in the corpus — ``(x/(x + K))^n`` differentiated w.r.t. ``x``, whose
    ``q = 1/(x + K)`` is perfectly finite at ``x = 0`` — leaving ``0/0`` = NaN in
    the emitted derivative of ``BIOMD0000000374`` / ``375`` at ``IP3 = 0`` where
    the true value is ``0``.

    The one quotient still refused is one that *divides* by ``sym``, which would
    trade the removable division for another of the same kind (and could let the
    caller's rewrite loop pair the same symbol forever). No such quotient can be
    built from the shapes above — sympy folds ``sym·sym^-1`` on construction —
    so the check is a guard rail, not a live branch.

    **``sym`` need not be a Symbol** (issue #541). Every test above is structural,
    so it answers the same for a difference like ``t - t0``, and since #541
    :func:`_power_denominator_quotient` asks it of any denominator. The name is
    the one GH #96 gave it.
    """
    if base == sym:
        return sp.S.One
    if isinstance(base, sp.Mul):
        rest = []
        found = False
        for arg in base.args:
            if not found and arg == sym:
                found = True
                continue
            rest.append(arg)
        if not found:
            return None
        quotient = sp.Mul(*rest)
        return None if _divides_by(quotient, sym, sp) else quotient
    if isinstance(base, sp.Add):
        parts = []
        for term in base.args:
            part = _symbol_multiple_quotient(term, sym, sp)
            if part is None:
                return None
            parts.append(part)
        quotient = sp.Add(*parts)
        return None if _divides_by(quotient, sym, sp) else quotient
    return None


def _power_denominator_quotient(base, denom, sp):
    """The factor ``base^n / denom`` leaves behind when the division cancels into
    the exponent — i.e. ``q`` such that ``base^n / denom == q · base^(n-1)`` — or
    ``None`` when no such ``q`` exists.

    Two shapes qualify, and they are not the same argument.

    ``denom`` **is the base itself** (issue #351). Then ``q = 1``, unconditionally
    and for any ``denom`` whatever — a symbol, a difference, a whole rational
    sub-expression. This needs no reasoning about ``denom``'s form because
    ``u^n/u == u^(n-1)`` is an identity wherever both sides are defined, and it is
    the shape ``sp.diff`` produces for *every* power law: differentiating ``u^n``
    gives ``n·u^n·u'/u``, and sympy leaves the two ``Pow``s uncombined (with a
    symbolic exponent and a base of unknown sign, ``u^a·u^b = u^(a+b)`` crosses a
    branch cut it will not assume). ``as_powers_dict`` on the very same ``Mul``
    reports the combined exponent, so the information is there; nothing acts on it.

    ``denom`` **is a factor of the base** (GH #96). Then ``q = base/denom``,
    computed structurally by :func:`_symbol_multiple_quotient` —
    ``(c·x)^n / x`` → ``c·(c·x)^(n-1)``.

    GH #96 asked that second question only of a bare ``Symbol``, which is what
    differentiating ``(c·x)^n`` w.r.t. ``x`` leaves in the denominator. Issue #541
    dropped the restriction, because nothing in the argument needs it: the
    extraction returns ``q`` with ``q·denom == base`` by construction, whatever
    ``denom`` is. The power rule leaves a *sum* in the denominator whenever one sits
    among the base's factors — ``((t − t0)·r)^n`` differentiated through ``t`` is
    ``n·((t − t0)·r)^n/(t − t0)`` — and ``SIR_v5``'s seasonal pulse is that shape,
    with ``t0`` the season's onset. Left alone it is ``0/0`` = NaN at the instant a
    season starts, in ``∂/∂t`` and in the onset and shape columns of the
    sensitivity RHS, where the true values are ordinary numbers; a run whose day
    counter started on an onset stopped at the first sensitivity RHS call
    (``CV_FIRST_SRHSFUNC_ERR``), where CVODES' difference quotient ran to the end.

    The first case is checked first and costs one structural comparison, which
    matters: it is by far the more common of the two. Before issue #541 the
    second could not reach it at all — ``A4 - A4_star`` divided by *itself* is not
    a ``Symbol`` — which is why issue #351 is a case of its own.

    A symbol keeps GH #96's ``has`` pre-filter. Any other denominator goes
    straight to the extraction, which looks only at the base's factors and its
    terms' factors, so a ``has`` search of the whole base could only say no to
    something the extraction already rejects. What the widened match does cost is
    the rewrite itself where it succeeds — each one rebuilds the Piecewise around
    it — measured at 0.2 ms per derivative on BIOMD0000000628.
    """
    if base == denom:
        return sp.S.One
    if denom.is_Symbol and not base.has(denom):
        return None
    return _symbol_multiple_quotient(base, denom, sp)


def _remove_removable_power_denominators(expr):
    """Rewrite ``base^n / d`` to ``q · base^(n-1)`` wherever the division cancels
    into the exponent (:func:`_power_denominator_quotient`).

    SymPy differentiates every power law as ``n·base^n/base · dbase/dx`` and does
    not combine the two ``Pow``s. Wherever ``base`` reaches zero that prints as
    ``pow(u, n) / u`` → ``0/0`` = NaN, at a point where the law's own value is
    finite and the true derivative is an ordinary number. One NaN in ``∂f/∂p``
    poisons that parameter's whole sensitivity column, or defeats the corrector
    outright when it is the only column — ``BIOMD0000000703`` fails
    ``CV_CONV_FAILURE`` at ``t=0`` on exactly this, through
    ``(A4 − A4_star)^nA4`` with ``A4(0) = A4_star = 1.0`` (issue #351). The plain
    ODE run succeeds at the same tolerances; only the differentiated form fails.

    **The rewrite is the correct limit, not a papered-over singularity, and it is
    correct without a case split on the exponent.** ``base^(n-1)`` evaluated in
    IEEE arithmetic at ``base == 0`` gives ``0`` for ``n > 1``, ``1`` for ``n = 1``
    (``pow(0,0)`` is 1 by C99) and ``+inf`` for ``n < 1`` — which is the true value
    of ``n·u^(n-1)`` in each case, *including* the infinite one. That is why this
    needs no domain guard and no refusal, unlike the ``log``/fractional-power
    family (GH #310/#317/#333/#336): there the state is outside the law's domain
    and no finite answer exists, whereas here the answer exists and the emitter was
    throwing it away by not cancelling. The one residue is a run-time ``n == 0``,
    where ``0·0^(-1)`` is NaN and the truth is ``0`` — but that is NaN today too
    (``0·0^0/0``), so nothing regresses, and a literal ``n = 0`` never reaches here
    because sympy folds ``u^0`` to ``1`` at build time.

    Applied through the one chokepoint both emitters share, so the RHS Jacobian
    (:func:`sympy_to_exprtk`) and the compiled ``∂f/∂p`` (:func:`sympy_to_c`) get
    the same arithmetic — a rewrite on one path only would be an A/B of two
    different functions.

    Everything stays **structural**, never ``sp.cancel`` (GH #96). That call was
    the entire cost of this function, and it was cost with nothing to show for it:
    it ran on every ``Pow`` base merely *containing* ``sym`` — including whole
    rational ``Add`` sub-expressions, where it performs full multivariate rational
    normalisation and then, because the result still contains ``sym``, the caller
    discards it and moves on. On ``BIOMD0000000217``'s ``∂vdead/∂l1`` one such call
    ran for minutes. The structural tests answer the same question in microseconds,
    for exactly the set of bases the rewrite can actually use.
    """
    import sympy as sp
    from sympy.core.traversal import bottom_up

    def rewrite_mul(node):
        if not isinstance(node, sp.Mul):
            return node

        factors = list(node.args)
        changed = True
        while changed:
            changed = False
            for denom_i, factor in enumerate(factors):
                if not (isinstance(factor, sp.Pow) and factor.exp == -1):
                    continue

                denom = factor.base
                for power_i, power_factor in enumerate(factors):
                    if power_i == denom_i or not isinstance(power_factor, sp.Pow):
                        continue
                    base, exp = power_factor.base, power_factor.exp
                    # Skip a second denominator: pairing 1/u with 1/u would be a
                    # correct u^-2 and no help, and it lets the loop consume the
                    # very factor the outer iteration is standing on.
                    if exp == -1:
                        continue
                    quotient = _power_denominator_quotient(base, denom, sp)
                    if quotient is None:
                        continue

                    factors[power_i] = sp.Pow(base, exp - 1, evaluate=False)
                    factors[denom_i] = quotient
                    changed = True
                    break
                if changed:
                    break

        if factors == list(node.args):
            return node
        return sp.Mul(*factors, evaluate=False)

    return bottom_up(expr, rewrite_mul)


def _is_log_carrier(node, base, sp):
    """Is ``node``'s entire dependence on ``base`` confined to ``log`` arguments?

    That is the test for "this factor grows at most like a power of ``ln(base)``
    as ``base → 0+``". A *polynomial* in ``log(…base…)`` over ``base``-free
    coefficients is ``O(ln(base)^m)`` for some finite ``m``, which ``base^exp``
    with ``exp > 0`` dominates — so the product tends to ``0``.

    A factor that mentions ``base`` *outside* a ``log`` is not a carrier and is
    left strictly alone: ``1/(base + K)`` is finite at ``base == 0`` and needs no
    help, while ``1/base`` is a genuine pole whose divergence is not logarithmic
    and which a blanket ``0`` would silently swallow.

    The test is "blank the logarithms, then check what is left", in two parts,
    and both parts are load-bearing.

    *``base`` must not survive the blanking.* That has to be asked of the whole
    expression rather than by walking ``node.args``, because ``Mul``/``Add``
    match *sub-products*: ``thr/(alpha*k1thr)`` contains ``thr/k1thr`` while none
    of its three arguments does. A structural recursion bottoms out reporting "no
    ``base`` below this point" and calls an ordinary rational factor logarithmic
    — which misfires the guard onto expressions holding no logarithm at all, as
    BIOMD0000000066 and BIOMD0000000247 demonstrate.

    *What is left must be a polynomial in the blanked logarithm.* A polynomial of
    degree ``m`` is ``O(|ln base|^m)``, which is the growth the limit argument
    needs. "``base`` appears only under a ``log``" does **not** on its own imply
    it: ``exp`` inverts the logarithm, so ``exp(log(X)/g)`` is ``X^(1/g)`` — a
    power of ``base``, not a logarithm of one (BIOMD0000000613 writes a Hill
    exponent this way). Left unchecked, that reasoning would answer ``0`` for
    ``base^n·exp(-2·ln base)`` = ``base^(n-2)``, which is ``+inf`` at ``base = 0``
    for ``n < 2``. Non-polynomial dependence is declined instead: ``1/ln(base)``
    and ``1/(a + ln base)`` tend to ``0`` rather than diverging, so they never
    produced the NaN this guard exists to remove, and declining them costs a
    branch that was never needed.
    """
    if not node.has(sp.log) or not node.has(base):
        return False
    placeholder = sp.Dummy("_log")
    stripped = node.replace(lambda e: isinstance(e, sp.log), lambda e: placeholder)
    if stripped.has(base):
        return False
    return bool(stripped.is_polynomial(placeholder))


def _guard_exponent_log_at_zero(expr):
    """Guard ``base**exp · (logarithmic in base)`` against ``base == 0`` (GH #310).

    Differentiating a Hill/power law w.r.t. its **exponent** produces
    ``d/dn base^n = base^n · ln(base)``. On the non-negative concentration domain
    BNGsim evaluates, a species that is exactly zero — an unset initial condition
    is the common case — makes that ``0 · (-inf)`` = ``NaN`` in floating point,
    even though the limit exists and is ``0`` for every ``exp > 0``. One NaN in
    ``∂f/∂p`` is enough to poison that parameter's whole sensitivity column, or
    to defeat the corrector outright when it is the only column.

    The limit argument does not depend on the logarithm appearing exactly once.
    ``base^exp`` with ``exp > 0`` decays faster than *any* power of ``ln(base)``
    diverges, so for each ``Mul`` this collects the ``Pow(base, exp)`` factor
    together with every sibling factor whose dependence on ``base`` is confined to
    ``log`` arguments (:func:`_is_log_carrier`) and rewrites that
    sub-product to its limit at ``base == 0``:

    * ``exp`` a positive number → ``Piecewise((0, Eq(base, 0)), (raw, True))``,
      the branch decided at build time;
    * ``exp`` symbolic → ``Piecewise((0, Eq(base, 0) & (exp > 0)), (raw, True))``,
      the sign of the exponent settled at run time against its current value;
    * ``exp`` a non-positive number → left alone. ``base^exp·ln(base)`` has no
      finite limit there (``base^exp`` is already ``inf``/``1``), so a NaN is the
      honest answer and a blanket ``0`` would paper over a real singularity.

    Taking the whole logarithmic sub-product rather than one sibling ``log`` node
    is what closes GH #317. A single-``log`` pairing misses every shape where the
    divergence is spelled differently — ``ln(base)^2`` from a rate law that itself
    contains a logarithm, ``(a + ln base)`` from the product rule, ``ln(base/K)``
    whose argument is not structurally ``base`` — each of which a *first-order*
    ``sp.diff`` of ordinary SBML produces, and each of which then NaNs at
    ``base == 0`` with the pairing guard sitting right beside it.

    Siblings that mention ``base`` outside a ``log``, and siblings free of ``base``
    altogether, stay outside the ``Piecewise`` and multiply through as before, so a
    singularity that is not this one still reports itself.

    **One logarithm can be the carrier of more than one base** (GH #388), and the
    grouping below is what makes that safe. ``ln(k·(t − T))`` is a carrier for
    ``k`` and for ``t − T`` alike — blanking logarithms leaves neither behind —
    so a scan that takes the first candidate power and *consumes* its carriers
    leaves every later base with none. ``MODEL2403070001`` differentiates
    ``σ·k^σ·(t − T)^(σ−1)·exp(−(k(t − T))^σ)`` w.r.t. ``σ`` into a term carrying
    exactly that shape: the guard paired the logarithm with ``k^σ`` — a positive
    rate constant that is never zero — and left ``(t − T)^(σ−1)·ln(k(t − T))`` to
    NaN at ``t = T``, the one instant the meal pulse actually turns on. Powers
    linked by a shared carrier are therefore collected into one group, guarded by
    the ``Or`` of their conditions over the product of all of them: each
    ``base → 0`` still sends the whole group to ``0``, because that base's power
    decays and its siblings stay finite.

    Only ``base == 0`` is caught, never ``base < 0``: a negative base under a
    fractional exponent is a genuine NaN and stays one.

    Applied *after* :func:`_remove_removable_power_denominators`, so the exponent
    tested is the one that survives that rewrite (``base^n/base`` → ``base^(n-1)``
    turns the run-time test into ``n - 1 > 0``, which is the correct condition for
    the rewritten term).
    """
    import sympy as sp
    from sympy.core.traversal import bottom_up

    def rewrite_mul(node):
        if not isinstance(node, sp.Mul):
            return node
        # Every carrier holds a logarithm, so a Mul without one can never be
        # rewritten. Answering that in one subtree walk keeps the scan below off
        # the overwhelming majority of nodes (2331 of 124132 corpus expressions
        # contain a logarithm at all).
        if not node.has(sp.log):
            return node

        factors = list(node.args)

        # Every candidate power, with the condition that sends it to zero.
        conditions: dict[int, object] = {}
        for pow_i, power_factor in enumerate(factors):
            if not isinstance(power_factor, sp.Pow):
                continue
            base = power_factor.base
            # ``2^x·log(2)`` and friends are constant and finite at every
            # point of the domain; nothing to guard.
            if base.is_number or base.is_positive:
                continue
            # A base that is itself a logarithm cannot be tested for by
            # :func:`_is_log_carrier`, which blanks logarithms to look for it.
            if base.has(sp.log):
                continue
            exp = power_factor.exp
            if exp.is_number:
                if not exp.is_positive:
                    continue
                conditions[pow_i] = sp.Eq(base, 0)
            else:
                conditions[pow_i] = sp.And(sp.Eq(base, 0), exp > 0)
        if not conditions:
            return node

        # Which siblings carry each candidate's logarithm. A sibling can carry
        # more than one base — ``ln(k·u)`` carries both — which is what links
        # two candidates into a single group below.
        carriers_of = {
            pow_i: {
                i
                for i, factor in enumerate(factors)
                if i != pow_i and _is_log_carrier(factor, factors[pow_i].base, sp)
            }
            for pow_i in conditions
        }
        carriers_of = {pow_i: c for pow_i, c in carriers_of.items() if c}
        if not carriers_of:
            return node

        # Group the candidates that share a carrier. Union-find over so few
        # factors is not worth its own structure: merge any two groups whose
        # factor sets touch, and repeat until nothing else joins.
        groups: list[tuple[set[int], set[int]]] = [
            ({pow_i}, {pow_i} | carriers) for pow_i, carriers in carriers_of.items()
        ]
        merged = True
        while merged:
            merged = False
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    if groups[a][1] & groups[b][1]:
                        groups[a][0].update(groups[b][0])
                        groups[a][1].update(groups[b][1])
                        del groups[b]
                        merged = True
                        break
                if merged:
                    break

        absorbed: set[int] = set()
        for powers, members in groups:
            raw = sp.Mul(
                *(factors[i] for i in sorted(powers)),
                *(factors[i] for i in sorted(members - powers)),
                evaluate=False,
            )
            cond = sp.Or(*(conditions[i] for i in sorted(powers)))
            anchor = min(powers)
            factors[anchor] = sp.Piecewise((sp.Integer(0), cond), (raw, True))
            absorbed.update(members - {anchor})

        return sp.Mul(*(f for i, f in enumerate(factors) if i not in absorbed), evaluate=False)

    return bottom_up(expr, rewrite_mul)


def _rewrite_saturating_ratio(expr):
    """Divide ``f^m / (a + f)^k`` through by ``f`` so it cannot overflow to
    ``inf/inf`` (GH #388, GH #393).

    ``f`` is the one factor of a saturating term that can run off to ``inf``: an
    ``exp(u)`` or a power ``x^n``. Both reach it in ordinary models.

    **The sigmoid** (GH #388). Every dose schedule in the corpus is written
    ``1/(1 + exp(−k(t − t0)))``, and differentiating one w.r.t. *any* of ``k``,
    ``t0`` or a shift folded into the exponent produces ``c·exp(u)/(1 +
    exp(u))^2``. That expression is bounded by ``1/4`` for every real ``u`` and
    tends to ``0`` at both ends — but evaluated literally it is ``inf/inf`` =
    **NaN** as soon as ``u > 709``, which the dose-schedule sigmoids reach at
    ``t = 0`` without trying: ``BIOMD0000000636`` has ``steepness · onset = 100 ·
    10``, and ``BIOMD0000000554`` has ``sr_GLY · (to + to_GLY) = 4 · 283``.

    **The Hill ratio** (GH #393). ``x^n/(K^n + x^n)`` differentiated w.r.t. the
    *exponent* carries ``x^n·(−K^n·ln K − x^n·ln x)/(K^n + x^n)^2``, whose
    numerator holds ``x^n`` twice over. ``BIOMD0000000829`` has ``x = 1/mTOR_R``
    with ``mTOR_R = 4.58e−21``, so ``x^n_1 = 2.45e203`` is finite while both that
    numerator and ``(K^n + x^n)^2`` overflow — again ``inf/inf``, again where the
    true value is an ordinary number near zero, the fraction being saturated at
    ``1`` and flat in its exponent.

    In both cases the value path never notices — ``1/(1 + inf)`` is a clean ``0``
    and ``x^n/(K^n + x^n)`` a clean ``1`` — so the trajectory matches its
    reference and only the differentiated form fails.

    The rewrite is the schoolbook one, exact wherever ``f`` is finite and
    nonzero::

        f^m/(a + f)^k  ==  (1/(1 + a/f))^m · (a + f)^(m−k)

    and no intermediate in it can overflow into a ratio of infinities: the two
    factors are separately bounded, one saturating as ``f → ∞`` and the other as
    ``f → 0``, so whichever end overflows contributes ``0`` or ``1`` rather than
    an ``inf`` that has to be cancelled against another. ``a/f`` is spelled by
    sympy as the reciprocal power the emitters already know — ``a·exp(−u)`` for
    the sigmoid, ``a·x^(−n)`` for the Hill ratio — so neither printer sees a new
    construct.

    It also holds at the endpoints the identity proper does not cover, which is
    the point of it: at ``f = 0`` the new form is ``1/(1 + ±inf) = 0`` where the
    old was ``0/a^k = 0``, and at ``f = ±inf`` it is ``(a + f)^(m−k)`` where the
    old was ``inf/inf``. ``k = 1`` is included — ``f/(a + f)`` is the saturating
    term itself, and CVODES reaches it through the Jacobian — and so is any
    numeric ``k``, ``(a + f)^(m−k)`` staying the honest value (including
    ``+inf``) wherever the original had one.

    ``m > 1`` is the *state* direction of the same Hill ratio. ``sp.diff`` folds
    the quotient rule's ``x^n·x^n`` into a single ``x^(2n)``, which overflows one
    square root sooner than the fraction it belongs to — ``x^n = 2.45e203`` is
    finite and ``x^(2n)`` is not — so the numerator is matched by base and by an
    integer ratio of exponents rather than by identity, which is what recognises
    ``x^(2n)`` beside ``x^n`` (and ``exp(2u)`` beside ``exp(u)``) as the same
    ``f``.

    **A ratio alone stops one rewrite short of the plainest Hill ratio there is**
    (GH #402), which is why the match also carries an integer offset. The state
    derivative of ``x^n/(K^n + x^n)`` for a bare species reaches here having been
    through ``_remove_removable_power_denominators`` (GH #96/#351) already: that
    fold turns the ``x^(2n)/x`` sympy writes into ``x^(2n-1)``, and ``2n − 1`` is
    not a multiple of ``n``. The overflow it leaves is the same one and no
    narrower — ``x^(2n-1)`` and ``(K^n + x^n)^2`` are both ``inf`` from
    ``x^n = 1e154`` up, where the derivative's true value is an ordinary tiny
    number — and it is the analytical Jacobian's own diagonal, not a corner of it.
    Worse than the NaN, one square root lower down the emitted form reads
    ``1e-15`` at ``x = 1e16`` where the truth is ``1e-172``: the numerator is
    still finite there, only the squared denominator has overflowed, so the term
    silently drops out of the subtraction instead of failing.
    :func:`_divided_through` places the leftover; the two rewrites needed nothing
    reordered to compose, only a numerator matched a shift wider.

    Either summand may carry a numeric coefficient — ``B·exp(u) + 1`` is what a
    schedule with a constant shift in its exponent comes to, and it is the shape
    that kept two corpus models failing after GH #388 (issue #549). See
    :func:`_saturating_summand`, which splits it off, and the caller above, which
    divides it back out.

    ``a`` must be free of ``f``: ``exp(u)/(x·exp(u) + exp(u))^2`` would otherwise
    trade one overflow for another. Nothing else is required of it, and nothing
    is required of ``f`` beyond being an exponential or a power — the shapes that
    overflow. A bare ``S/(K + S)`` is left alone, and so is ``S^2/(K + S)^2``: no
    finite ``S`` a solver can hold makes either ``inf/inf``, so rewriting them
    would spend a division to buy nothing.

    **This runs after** :func:`_guard_exponent_log_at_zero`, not before, and the
    order is load-bearing rather than incidental. The two rewrites want the same
    ``x^n``, at opposite ends of its range: the guard replaces ``x^n·ln x`` with
    its limit at ``x = 0``, and this one divides through at ``x^n → ∞``. Going
    first takes the guard's power away — ``x^n·ln x/(K^n + x^n)`` becomes
    ``ln x/(1 + K^n·x^-n)``, whose factors are ``−inf`` and ``0`` at ``x = 0``,
    so a term that used to evaluate to a clean ``0`` becomes NaN. (Measured on
    ``test_exponent_log_zero_base.py``'s ``Atot = 0`` reproducer, which is
    exactly this shape.) Running second, the rewrite finds that power already
    inside a ``Piecewise`` and leaves it there, and still reaches every power the
    guard did not claim — which is where the overflow lives, since a factor with
    a logarithm beside it is one the guard has already made finite at zero.
    """
    import sympy as sp
    from sympy.core.traversal import bottom_up

    def rewrite_mul(node):
        if not isinstance(node, sp.Mul):
            return node

        factors = list(node.args)
        # The gate. A term only qualifies if it divides by a *sum* raised to a
        # negative numeric power, and almost no Mul in a differentiated rate law
        # does — so this settles the common case with one isinstance sweep and
        # never reaches the structural work below.
        dens = [
            i
            for i, f in enumerate(factors)
            if isinstance(f, sp.Pow)
            and f.exp.is_number
            and f.exp.is_negative
            and isinstance(f.base, sp.Add)
        ]
        if not dens:
            return node

        # The numerators worth dividing out: an exponential, or a power whose
        # exponent is not a plain number. A ``x^2`` needs ``x > 1e154`` to
        # overflow and no state a solver can hold gets there, where ``x^n`` with
        # ``n`` a Hill exponent needs only ``x > 1e31`` — so a numeric exponent
        # buys a division for a case that does not arise.
        volatile = [
            i
            for i, f in enumerate(factors)
            if isinstance(f, sp.exp) or (isinstance(f, sp.Pow) and not f.exp.is_number)
        ]
        if not volatile:
            return node

        # Indices come from ``node.args`` — the untouched original — while the
        # denominators are re-read from ``factors``, which an earlier pairing may
        # already have divided down.
        rewritten = False
        for num_i in volatile:
            num_base, num_exp = node.args[num_i].as_base_exp()
            for den_i in dens:
                den = factors[den_i]
                if den_i == num_i or not isinstance(den, sp.Pow) or not den.exp.is_negative:
                    continue  # spent by an earlier numerator, down to (a + f)^0
                total = den.base
                match = _saturating_summand(num_base, num_exp, total, sp)
                if match is None:
                    continue
                f, m, offset = match
                rest = sp.Add(*(term for term in total.args if term != f))
                # ``f`` is the whole summand, which may carry a numeric
                # coefficient (issue #549). ``c·f`` divides through as ``f``
                # would against ``rest/c``, the quotient scaled by ``c^-m``:
                #
                #     f^m·base^offset/(rest + c·f)^m
                #         == c^-m · f^m·base^offset/(rest/c + f)^m
                #
                # since ``(rest + c·f) == c·(rest/c + f)``. An identity for any
                # nonzero ``c``, and a numeric one is known nonzero here — a
                # ``Mul`` holding a zero coefficient is ``0``, not a summand. It
                # moves no pole either: the denominator vanishes at the same
                # place it did. ``c == 1`` reproduces the plain form exactly,
                # object for object, so every expression without a coefficient
                # keeps the text it had.
                coeff, f = f.as_coeff_Mul()
                if rest.has(f):
                    continue
                factors[num_i] = _divided_through(f, m, offset, rest / coeff, sp) / coeff**m
                factors[den_i] = sp.Pow(total, den.exp + m)
                # This numerator is spent, but the denominator is not: a Mul can
                # hold two distinct bases over one sum — ``x^n·y^m/(x^n + y^m)^2``
                # is the product of two saturating terms — and dividing each out
                # in turn leaves both bounded.
                rewritten = True
                break

        if not rewritten:
            return node
        return sp.Mul(*factors, evaluate=False)

    return bottom_up(expr, rewrite_mul)


def _saturating_summand(num_base, num_exp, total, sp):
    """The summand of ``total`` that the numerator is a whole power of up to a
    small integer shift, as ``(summand, m, offset)`` with ``summand == c·f`` for
    a number ``c`` and ``num == f^m·base^offset``, ``m`` a positive integer and
    ``offset`` an integer in ``{-1, 0, 1}`` — or ``None``.

    **The coefficient is why the shape kept reaching a corpus model** (issue
    #549). A schedule that shifts its onset by a constant — ``BIOMD0000000627``
    writes ``exp(-4.59186·(t - (t_0 + t_1 - 3)))``, ``BIOMD0000000554`` the same
    around ``to`` — has that constant multiplied out into the exponent, and sympy
    folds the numeric part of an ``exp`` sum into a factor out front:
    ``exp(u + 13.78)`` is ``960856.16·exp(u)``. So the denominator summand is a
    ``Mul``, not the bare ``exp`` this matched, and the sigmoid derivative
    GH #388 exists to divide through went out as the ``inf/inf`` it was named
    for. Both models failed at the first sensitivity RHS call, ``t = 0`` with
    ``4.59186·199 ≈ 914`` already past ``ln(DBL_MAX) ≈ 709.8``, for a term whose
    true value is ``1e-397``. The coefficient is split off here rather than
    matched away, because the caller needs it to keep the identity exact.

    Matching by base and exponent ratio rather than by identity is what lets
    ``x^(2n)`` pair with the ``x^n`` in ``K^n + x^n``: sympy folds the quotient
    rule's ``x^n·x^n`` into one power, and it is the folded form that overflows.
    ``m == 1``, ``offset == 0`` is the plain ``f ∈ total.args`` case.

    **The offset is what reaches the state derivative** (GH #402). A ratio alone
    misses it, because a second rewrite has already been over the numerator:
    :func:`_remove_removable_power_denominators` (GH #96/#351) folds the ``x^(2n)/x``
    that ``sp.diff`` writes for ``d/dx [x^n/(K^n + x^n)]`` into ``x^(2n-1)``, whose
    exponent is no longer any multiple of ``n``. So the count is taken from the
    exponents' *slope* — one ``sp.diff`` apiece against a symbol of the summand's
    exponent — and whatever numeric constant is left over is carried separately.
    The two exponents have to stay parallel for that to mean anything, which is
    exactly what ``offset`` being a plain number tests: ``x^(2n + p)`` beside
    ``x^n`` leaves ``p``, still symbolic, and is refused.

    ``|offset| ≤ 1`` is a bound on what the rewrite may print, not on what the
    fold may produce. :func:`_divided_through` spells the leftover as a factor
    ``base^-offset``, and a first power of the base is a quantity the solver is
    already holding — where ``base^2`` would be a new way to overflow, at
    ``base > 1e154``, in a rewrite whose whole purpose is to remove one.

    Only an exponential or a power can be an ``f``. A bare summand — the ``S`` of
    ``K + S`` — is left out on purpose: it takes no ``pow`` to compute and cannot
    reach ``inf`` from a state a solver can hold, so dividing through by it would
    add an unforced division.
    """
    for term in total.args:
        _, f = term.as_coeff_Mul()
        if not isinstance(f, (sp.exp, sp.Pow)):
            continue
        term_base, term_exp = f.as_base_exp()
        if term_base != num_base:
            continue
        split = _whole_power_offset(num_exp, term_exp, sp)
        if split is not None:
            return (term, *split)
    return None


def _integer_at_least(value, minimum):
    """``value`` as a Python ``int`` when it is an integer ``≥ minimum``, else
    ``None``. Written against the *value* rather than ``is_integer`` so a
    ``Float(2.0)`` exponent — what a rate law spelled ``x^2.0`` parses to — counts
    as the integer it is.

    **In a double, not in sympy** (issue #549). ``sp.Float(2.0) == 2`` is *False*:
    sympy holds a Float and an Integer to be different numbers however equal their
    values, so the test this function was written to make — the one its first
    paragraph describes — was answering ``None`` for every Float it was handed, and
    had been since GH #393 introduced it. Nothing looked wrong, because the whole
    contract is "or ``None``" and a refused match simply leaves the expression as
    it was.

    What that cost is one whole spelling of the sigmoid. ``BIOMD0000000554`` writes
    its schedule with libSBML's ``1.0`` literals, so the exponent parses to
    ``-1.0*sr_GLY*(t - to - to_GLY)`` and the ratio of it against itself is
    ``Float(1.0)``, not ``Integer(1)`` — so ``exp(u)/(1 + exp(u))^2`` failed to
    match the ``exp(u)`` standing in its own denominator, and the GH #388 rewrite
    that exists for exactly this sigmoid never ran on it. The model kept handing
    back a NaN sensitivity column at ``t = 0``, where ``sr_GLY·(to + to_GLY)`` is
    far past ``ln(DBL_MAX) ≈ 709.8``, and an SBML-sourced model is where those
    ``1.0`` coefficients come from — which is most of the corpus.

    ``float()`` rather than ``==`` puts both sides on the one scale that settles it.
    It refuses what it should: ``Rational(3, 2)`` and ``Float(2.5)`` are not
    integers on either reading. A magnitude no double holds is refused too rather
    than raising — an exception here aborts the whole codegen build, and no rate
    law carries an exponent of that size.
    """
    try:
        n = int(value)
    except TypeError:
        return None  # complex, or otherwise not a count
    if n < minimum:
        return None
    try:
        return n if float(value) == n else None
    except (TypeError, OverflowError):
        return None


def _whole_power_offset(num_exp, term_exp, sp):
    """``(m, offset)`` with ``num_exp == m·term_exp + offset``, ``m ≥ 1`` and
    ``offset`` an integer in ``{-1, 0, 1}`` — or ``None`` (GH #393, GH #402).

    An exact ratio settles the ``offset == 0`` case on its own and is tried first,
    both because it is the common one and because it is the only test that can
    answer for a summand whose exponent is a plain number (``exp(6)`` beside
    ``exp(3)``), where the slope below has no symbol to differentiate against.

    Otherwise the count comes from the slope of one exponent against the other.
    Any symbol of ``term_exp`` will do as the pivot where the slopes' ratio comes
    out a count — if the exponents are not parallel, the leftover
    ``num_exp − m·term_exp`` keeps a symbol and the match is refused, whichever
    symbol was picked.

    Where an exponent has a condition in it, each symbol is asked in turn
    until one gives a count (issue #550). The first that ``free_symbols``
    returned was asked, and no other, and a set's first follows the hash seed:
    against one symbol the ratio of the slopes cancels to a count, and against
    another, the one the condition holds, ``cancel`` leaves a product of
    conditionals that is no count to :func:`_integer_at_least`. The same model
    was rewritten in one process and not in the next (MODEL1006230049).

    Which symbol is asked first does not change the answer now: where the
    exponents are parallel, ``num = m·term + c``, every symbol whose ratio
    cancels gives that ``m``, and where they are not, none gives a count that
    leaves a number. They are asked in the order of their names all the same,
    so that every process does the same work. And a ratio with no conditional
    in it is the answer of every symbol: it is ``m`` or the exponents are not
    parallel, and no other is asked (which is what a mismatch costs on main,
    one ``cancel``).

    A ratio is ``m`` to rounding, though, where the exponents have floats in
    them: ``3·(0.00105 - 0.35/q)/r`` over ``(0.00105 - 0.35/q)/r`` is 3 against
    ``r`` and 3.0000000000000004 against ``q``, where 3·0.35 was multiplied
    out. A number within a billionth of a count is taken for that count
    (:func:`_count_within_rounding`), and what settles it is the leftover, as
    for any count: with a count that is not the ratio, a symbol is left in it.
    """
    ratio = num_exp / term_exp
    if ratio.is_number:
        m = _integer_at_least(ratio, 1)
        return None if m is None else (m, 0)
    by_name = sorted(term_exp.free_symbols, key=lambda s: (s.name, sp.srepr(s)))
    return _whole_power_offset_asking(num_exp, term_exp, by_name, sp)


def _count_within_rounding(value) -> int | None:
    """The count ``n``, 1 or more, that the number ``value`` is within
    ``1e-9·n`` of."""
    if not getattr(value, "is_number", False):
        return None
    try:
        v = float(value)
    except (TypeError, OverflowError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    n = round(v)
    return n if n >= 1 and abs(v - n) <= 1e-9 * n else None


def _whole_power_offset_asking(num_exp, term_exp, pivots, sp):
    """:func:`_whole_power_offset`'s answer from the slopes, the symbols asked
    in the order ``pivots`` gives them."""
    for pivot in pivots:
        slope = sp.diff(term_exp, pivot)
        if slope == 0:
            continue
        slopes = sp.cancel(sp.diff(num_exp, pivot) / slope)
        m = _count_within_rounding(slopes)
        if m is None:
            if not slopes.has(sp.Piecewise):
                return None
            continue
        leftover = sp.expand(num_exp - m * term_exp)
        if not leftover.is_number:
            return None  # not parallel: e.g. x^(2n + p) beside x^n
        offset = _integer_at_least(leftover, -1)
        return None if offset is None or offset > 1 else (m, offset)
    return None


def _divided_through(f, m, offset, rest, sp):
    """``f^m·base^offset / (rest + f)^m`` written so no intermediate overflows —
    the numerator's half of :func:`_rewrite_saturating_ratio`'s identity.

    With no leftover this is the schoolbook ``(1/(1 + rest/f))^m``, and it is
    emitted verbatim so every expression the offset does not reach keeps the text
    it had.

    With one (GH #402) that spelling no longer works, and the reason is worth
    stating because the three obvious placements of the leftover are all worse.
    It cannot be **left standing beside the term** — ``x^-1·(f/(rest + f))^m`` is
    ``inf·0`` at ``x = 0``, the removable ``0/0`` GH #96's fold exists to remove,
    handed straight back. It cannot be **carried as a positive power out front**
    by dividing one ``f`` out at a time — ``x^(n-1)·(1/(1 + a·x^-n))·(a + x^n)^-1``
    is right at both those ends, and still ``inf·0`` once ``x^n`` overflows in its
    own right, so it repairs one band and leaves the next. And it cannot be
    **spread as an ``m``-th root** through the factors, because ``x^(1/2)`` is
    ``NaN`` at a negative state where the ``pow(x, 2n-1)`` it replaces is an
    ordinary number, and a species dipping below zero mid-solve is routine. So the
    whole ``(rest + f)^m/(f^m·base^offset)`` is expanded instead, into the one sum
    whose every term is a single power of the base::

        f^m·base^offset/(rest + f)^m  ==  1/Σ_j C(m,j)·rest^j·base^(−offset − j·e)

    for ``f = base^e``. Every exponent there is an integer shift of a multiple of
    ``e``, so a negative base keeps whatever ``pow`` made of it before; the terms
    are summed rather than multiplied, so no pairing of them can be ``0·inf``; and
    a term that overflows lands in a *denominator*, where it reads as the ``0``
    the true value is.

    The expansion is not free — it forms a ``rest^m`` the factored spelling does
    not — which is the other reason ``offset == 0`` keeps the old form rather than
    taking this one as a special case of it.
    """
    if offset == 0:
        return sp.Pow(1 / (1 + rest / f), m)
    base, exp = f.as_base_exp()
    return sp.Pow(
        sp.Add(*(sp.binomial(m, j) * rest**j * base ** (-offset - j * exp) for j in range(m + 1))),
        -1,
    )


# A rate law can only need the zero-base logarithm guard if it contains a
# logarithm, and a substring test settles that without touching sympy. That
# matters: over the 1644-model corpus only 2.09% of rate laws mention a
# logarithm at all, so gating on this turns a 21.4 s whole-corpus sympy pass
# into a 0.9 s one — and leaves the 97.9% that cannot be affected untouched,
# which is what keeps this off the derivation budget (#96, #97).
_LOG_CALL_RE = re.compile(r"\b(?:ln|log|log10|log2)\s*\(")


#: What :func:`guard_rate_law_text` made of a text, for the texts it could
#: decide on (issue #979). Emptied when it is full.
_GUARD_MEMO: dict[str, str | None] = {}
_GUARD_MEMO_MAX = 1 << 14


def guard_rate_law_text(text: str) -> str | None:
    """Guarded ExprTk spelling of one rate law, or ``None`` if it needs no guard.

    Memoized by the text (issue #979): every ``Model`` is guarded when it is
    made, a clone included, and a law with a logarithm that needs no guard was
    parsed again for each one, 0.25 s a clone for 300 such functions. (A clone
    no longer asks at all; a model loaded again does.) Only an answer that was
    reached is kept. A text that did not parse, or could not be written back,
    is asked again the next time: the parser and the writer each give up on
    any exception, and one of those is running out of stack, which says
    nothing about the text.

    The single implementation of GH #333's rewrite, so the model path
    (:func:`guard_function_expressions`) and the ``.net`` codegen emitter, which
    builds its C from the file rather than from a loaded model, cannot drift
    apart — they are two RHS emitters for the same rate law and a guard on one
    only would make them disagree about the value at zero.

    Not a second copy of the guard itself: parsing to sympy and printing back
    through :func:`sympy_to_exprtk` applies :func:`_guard_exponent_log_at_zero`
    on the way out. Do **not** pre-apply the guard before calling that, or the
    emitter wraps an already-wrapped expression.

    ``None`` for anything this must not touch — no logarithm present, an existing
    conditional (which keeps the pass idempotent and leaves a modeller's own
    ``if()`` alone), a text that does not parse, or one that cannot be re-emitted.
    Turning a working model into a broken one is the only outcome not on the
    table, so every uncertain case declines.

    The result is respelled to call ``ln`` rather than ``log``. They are the same
    function to ExprTk, but not to bngsim: ``ln`` is a registered adapter carrying
    the ``NonFiniteWarningSet`` (issue #42's follow-up), while ``log`` is ExprTk's
    built-in and is not instrumented. Since every rate law this rewrites was
    *declared* with ``ln``, emitting ``log`` silently traded away the model's own
    non-finite diagnostic — measured: an un-rewritten ``vmax*ln(Atot)`` reports
    ``'ln(-1e-09)' returned nan`` at a negative concentration, and the rewritten
    ``vmax*Atot^n*ln(Atot)`` reported nothing at all. That warning is the only
    thing naming the rate law when a solve later fails with a bare CVODE flag.
    """
    if not _LOG_CALL_RE.search(text) or "if(" in text:
        return None
    try:
        return _GUARD_MEMO[text]
    except KeyError:
        pass
    try:
        import sympy  # noqa: F401
    except ImportError:
        return None
    sym = _exprtk_to_sympy(text)
    if sym is None:
        return None
    guarded = sympy_to_exprtk(sym)
    if guarded is None:
        return None
    if guarded == text or "if(" not in guarded:
        # An unguarded round trip only re-spells an expression (``a*b`` → ``b*a``);
        # only a rewrite that actually introduced the branch is worth taking.
        answer = None
    else:
        # Back to the instrumented spelling. ``\blog\(`` cannot match ``log10(``
        # or ``log2(`` — the digits sit between the name and the paren — and the
        # only other thing it reaches is the constant divisor those two are
        # rewritten to (``log(10)``), where ln and log agree and no argument is
        # ever non-finite.
        answer = re.sub(r"\blog\(", "ln(", guarded)
    if len(_GUARD_MEMO) >= _GUARD_MEMO_MAX:
        _GUARD_MEMO.clear()
    _GUARD_MEMO[text] = answer
    return answer


def guard_function_expressions(core) -> list[tuple[str, str, str]]:
    """Rewrite a model's rate laws to their limit at a zero logarithm base (GH #333).

    #310 and #317 guard ``base^exp · ln(base)`` at ``base == 0`` on the way out
    of the two *derivative* emitters. The rate law's own value never passes
    through them — ExprTk evaluates it straight from the model's text, and the
    codegen C emitter prints that same text — so a law containing ``ln(S)``
    answered ``NaN`` at ``S = 0`` while its own ``∂f/∂n`` answered the limit.
    One value apart, at ``S = 1e-30``, the identical model ran to completion.

    The rewrite itself is the emitter's, not a second implementation: parsing to
    sympy and printing back through :func:`sympy_to_exprtk` applies
    :func:`_guard_exponent_log_at_zero` on the way out, so the value path and the
    derivative path cannot drift apart by construction. Do **not** pre-apply the
    guard here — the emitter would then wrap an already-wrapped expression.

    The rewrite lands on the function's *evaluation* expression
    (``core.set_function_eval_expression``), never on its declared one. That
    separation is the whole design: the guard's ``S == 0`` branch is a
    state-dependent condition, and a rate law carrying one is read by the
    forward-sensitivity path as a state switch whose crossing time moves, which
    it refuses (the #52 / #150 machinery). Overwriting the declared law therefore
    bought a finite value at one point and lost the analytic sensitivity RHS for
    the entire run — measured, not theorised. Differentiation keeps reading the
    smooth declared law and the derivative emitters apply their own guard (#310,
    #317) to the result.

    Returns the ``(name, before, after)`` triples that changed, which is what the
    tests assert on. Silent no-op for a function that does not parse or cannot be
    re-emitted: this must never be able to turn a working model into a broken
    one, so anything the round trip cannot express is left exactly as declared.
    """
    changed: list[tuple[str, str, str]] = []
    try:
        names = list(core.function_names)
        texts = list(core.function_expressions)
    except Exception:
        return changed
    # The overwhelmingly common case, and the one worth settling before anything
    # else: no function mentions a logarithm, so nothing here can apply.
    candidates = [(n, t) for n, t in zip(names, texts, strict=False) if _LOG_CALL_RE.search(t)]
    if not candidates:
        return changed

    for name, text in candidates:
        guarded = guard_rate_law_text(text)
        if guarded is None:
            continue
        try:
            if core.set_function_eval_expression(name, guarded):
                changed.append((name, text, guarded))
        except Exception:
            continue
    return changed


# ─── sympy → ExprTk emitter ────────────────────────────────────────────────


class _ExprTkEmitError(Exception):
    """Internal: a construct the ExprTk printer has no spelling for. Caught by
    ``sympy_to_exprtk`` and converted to a ``None`` return (FD fallback)."""


def _make_printer():
    """Build an ExprTk StrPrinter subclass (lazily, so sympy import stays
    optional)."""
    from sympy.printing.str import StrPrinter

    from bngsim._term_order import SeedFreeTermOrder, ordered_args

    class _ExprTkPrinter(SeedFreeTermOrder, StrPrinter):
        def _print_Pow(self, expr):
            from sympy import S

            b, e = expr.base, expr.exp
            if e == S.Half:
                return f"sqrt({self._print(b)})"
            if e == -S.Half:
                return f"(1.0/sqrt({self._print(b)}))"
            if e == -S.One:
                return f"(1.0/({self._print(b)}))"
            return f"(({self._print(b)})^({self._print(e)}))"

        def _print_Piecewise(self, expr):
            # ((v1, c1), (v2, c2), ..., (vn, True)) → if(c1, v1, if(c2, v2, ... vn))
            args = list(expr.args)
            # Default else: last True branch, or 0.0.
            else_str = "0.0"
            pieces = []
            for val, cond in args:
                if cond is True or (hasattr(cond, "is_Boolean") and cond == True):  # noqa: E712
                    else_str = self._print(val)
                    break
                pieces.append((self._print(cond), self._print(val)))
            out = else_str
            for cond_s, val_s in reversed(pieces):
                out = f"if({cond_s},{val_s},{out})"
            return out

        def _print_Relational(self, expr):
            # sympy's StrPrinter prints Eq/Ne in *function* form (``Eq(a, b)``),
            # which ExprTk does not know. Every relational it can produce has an
            # infix ExprTk spelling, so print them all that way (GH #310).
            lhs, rhs = (self._print(a) for a in expr.args)
            return f"({lhs} {expr.rel_op} {rhs})"

        # ExprTk has no boolean type: a comparison is worth ``1.0`` or ``0.0``,
        # and these are the constants of that arithmetic. Without a spelling
        # here sympy's ``StrPrinter`` prints its own — ``True`` / ``False`` —
        # which the engine rejects as an undefined symbol. They are reachable
        # from ``Ne(x < 0, False)``, which is what a model's own boolean
        # coercion parses to once one side of it folds (GH #467): sympy's
        # ``Eq`` / ``Ne`` do not simplify against a boolean constant the way
        # ``And`` / ``Or`` / ``Not`` do, so the atom survives to the printer.
        def _print_BooleanTrue(self, expr):
            return "1"

        def _print_BooleanFalse(self, expr):
            return "0"

        # `&&` / `||`, not the keywords `and` / `or` (issue #770). The engine's
        # compile() renames model symbols first and turns `&&` / `||` into the
        # keywords last, so the C-style spelling cannot be captured by a model
        # symbol named `and` or `or`; a printed keyword would be, exactly as the
        # model's own text used to be.
        def _print_And(self, expr):
            return "(" + " && ".join(self._print(a) for a in ordered_args(expr.args)) + ")"

        def _print_Or(self, expr):
            return "(" + " || ".join(self._print(a) for a in ordered_args(expr.args)) + ")"

        def _print_Not(self, expr):
            return f"(not({self._print(expr.args[0])}))"

        def _print_Function(self, expr):
            name = type(expr).__name__
            mapped = _SYMPY_FUNC_TO_EXPRTK.get(name)
            if mapped is None:
                # No ExprTk spelling. Printing the sympy name would emit a call
                # the engine cannot compile, and the failure would land at
                # evaluation time rather than here. ``sympy_to_exprtk`` turns
                # this into its ``None``, and the caller uses the
                # finite-difference Jacobian (issue #457).
                raise _ExprTkEmitError(f"function {name}")
            return f"{mapped}({self.stringify(expr.args, ',')})"

        def _print_Abs(self, expr):
            return f"abs({self._print(expr.args[0])})"

        # ``Min`` and ``Max`` are not ``Function`` subclasses, so they never reach
        # ``_print_Function`` above and the ``_SYMPY_FUNC_TO_EXPRTK`` entries for
        # them were never read. sympy's own ``StrPrinter._print_LatticeOp``
        # handled them instead, and it prints the class name: ``Max(k1, k2)``.
        # ExprTk is case sensitive, so the engine rejected that with "Undefined
        # symbol: 'Max'" and the model lost its analytic Jacobian for that
        # reaction, or its zero-logarithm guard, without saying so (issue #460).
        #
        # Folded into nested binary calls rather than emitted n-ary, matching the
        # C twin below and the shape the loader already produces for an n-ary
        # ``max()`` in a model's own text.
        def _print_Min(self, expr):
            return self._fold("min", ordered_args(expr.args))

        def _print_Max(self, expr):
            return self._fold("max", ordered_args(expr.args))

        def _fold(self, fn, args):
            printed = [self._print(a) for a in args]
            out = printed[0]
            for p in printed[1:]:
                out = f"{fn}({out},{p})"
            return out

        def _print_LatticeOp(self, expr):
            # Everything reaching here is a lattice operation with no method of
            # its own above, and sympy's fallback for one is to print its class
            # name — which is what made ``Max`` look like a working emission for
            # so long. Refuse instead, so the next such node declines to the
            # finite-difference Jacobian rather than emitting a call the engine
            # cannot parse. ``And`` and ``Or`` are lattice operations too and are
            # unaffected: their own methods above are more specific.
            raise _ExprTkEmitError(f"lattice operation {type(expr).__name__}")

        def _print_Float(self, expr):
            # Full round-trippable precision; ExprTk parses standard C floats.
            return repr(float(expr))

        def _print_Symbol(self, expr):
            if expr.name == _TIME_SYM:
                return "time()"
            # Undo the Python-keyword alias `_exprtk_to_sympy` applied on the way
            # in. The C twin of this emitter (`sympy_to_c`) resolves every symbol
            # through a callback keyed by alias and so never had to; this one
            # prints names straight through, so without the reverse step an
            # ExprTk derivative over a parameter named `def` / `lambda` / `is`
            # comes out reading `_BNG_KW_def`, ExprTk rejects it as an undefined
            # symbol, and the WHOLE model silently drops to the FD Jacobian —
            # visible only under BNGSIM_JAC_DEBUG. (Found via #170: putting the
            # storage divide back into a Functional law is what first made a
            # keyword-named *compartment* appear inside a differentiated rate.)
            # Guarded on the suffix actually being a keyword, so an ordinary
            # parameter that merely starts with the prefix is left alone.
            name = expr.name
            if name.startswith(_KW_ALIAS_PREFIX):
                stem = name[len(_KW_ALIAS_PREFIX) :]
                if stem in _PY_KEYWORD_PARAM_NAMES:
                    return stem
            return name

        def _print_Exp1(self, expr):
            return "exp(1)"

        def _print_Pi(self, expr):
            return "_pi"

    return _ExprTkPrinter


_printer_cache: list = []


def _emitter_rewrites(expr):
    """The rewrites both emitters apply to an emittable derivative before printing
    it, in their load-bearing order (see :func:`_rewrite_saturating_ratio`), with
    booleans normalized again afterwards (see :func:`_normalize_booleans`). May
    raise; the emitters treat that as a refusal."""
    return _normalize_booleans(
        _rewrite_saturating_ratio(
            _guard_exponent_log_at_zero(_remove_removable_power_denominators(expr))
        )
    )


def _folds_nonfinite(rewritten) -> bool:
    """Whether the rewrites left a symbolic non-finite atom in ``rewritten``.

    Issue #541: a rewrite can put back what the check before it refused. The
    zero-base logarithm guard builds ``Eq(base, 0)``, and sympy folds that
    condition branch by branch when the base is built from Piecewise chains —
    ``(t - t_start)/(t_end - t_start)`` on a branch where both chains end in 0 is
    ``zoo*t`` there. Printed, that is an undeclared identifier to the C compiler
    and an unknown symbol to ExprTk, so a forward-sensitivity build failed outright
    instead of declining. Only the non-finite atoms are looked for: every rewrite
    builds powers, products, sums, Piecewise and relationals out of nodes the
    emittability check already accepted, so a folded singleton is the one new
    thing one can hand the printer.
    """
    import sympy as sp

    return bool(rewritten.has(sp.zoo, sp.oo, -sp.oo, sp.nan))


def sympy_to_exprtk(expr, *, rewrites: bool = True) -> str | None:
    """Emit a sympy expression as an ExprTk string, or ``None`` if it contains
    a construct the emitter cannot represent.

    ``rewrites=False`` prints the expression as it stands, without
    :func:`_emitter_rewrites`. Those are for a derivative about to be evaluated;
    a rate law printed back for its consumers to parse and differentiate again
    (:func:`_compact_inlined`) has to keep its own form, or a Hill term
    ``S^n/(K^n + S^n)`` comes back as ``1/(K^n/S^n + 1)``, 0/0 at S = 0, and
    its derivative there is NaN (issue #1124, item 5)."""
    try:
        import sympy as sp  # noqa: F401
    except ImportError:
        return None
    expr = _normalize_booleans(expr)
    if not _is_emittable(expr):
        return None
    if rewrites:
        try:
            expr = _emitter_rewrites(expr)
        except Exception:
            return None
    if _folds_nonfinite(expr):
        return None
    if not _printer_cache:
        _printer_cache.append(_make_printer()())
    try:
        s = _printer_cache[0].doprint(expr)
    except Exception:
        return None
    # Never hand a non-finite literal to the engine: a NaN/Inf in a derivative
    # means the model state itself is degenerate (e.g. unset IC / volume), and
    # the analytical Jacobian must defer to FD rather than poison the matrix.
    if re.search(r"(?<![A-Za-z0-9_])(nan|inf|-inf)(?![A-Za-z0-9_])", s, re.IGNORECASE):
        return None
    return s


# ─── sympy → C emitter (codegen) ───────────────────────────────────────────
#
# The codegen counterpart of ``sympy_to_exprtk`` (GH #76, Task 4): emits the
# *same* ``differentiate_rate_law`` sympy expressions as C (``math.h``) source
# instead of ExprTk, so a compiled ``.so`` Jacobian reuses the symbolic core
# with no re-derivation. Two differences from the ExprTk emitter:
#
#   * **Symbols are not globals.** ExprTk registers observable/parameter names as
#     evaluator variables; C needs every free symbol mapped to a concrete
#     expression (``y[i]``, ``data->param_values[idx]``, the time variable). The
#     caller supplies that mapping via ``resolve_symbol``; the printer owns only
#     operator / function / literal syntax. A symbol the resolver cannot map
#     fails the whole emission (``None``) rather than referencing an undefined C
#     variable — same fail-safe contract as the rest of the module.
#   * **C idioms.** ``^``→``pow``/repeated multiply, ``if(c,t,f)``→ternary,
#     word logicals→``&&``/``||``/``!``, ``abs``→``bngsim_abs`` (ExprTk's, which
#     keeps the sign of -0.0), ``Min``/``Max``→ nested ``fmin``/``fmax``,
#     integers→double literals (no C integer division).

_SYMPY_FUNC_TO_C = {
    "exp": "exp",
    "log": "log",  # natural log (C ``log``)
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    # <math.h> calls ExprTk has under the same name, which the MIR JIT's
    # prelude declares: a derivative that keeps the call (d/dsc of
    # ``sc*asinh(u)`` is ``asinh(u)``) was refused as not representable in C
    # (issue #1531). ``erfc``, ``log1p`` and ``expm1`` arrive as the classes of
    # :func:`exprtk_closed_form_bindings`, whose names these are.
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "erf": "erf",
    "erfc": "erfc",
    "log1p": "log1p",
    "expm1": "expm1",
    # The engine's own, and the derivative of it (issue #457). Both are helpers
    # the generated source carries — see ``_codegen._SPECIAL_FUNCTION_C_LINES``.
    "mratio": "bngsim_mratio",
    "mratio_dz": "bngsim_mratio_dz",
    # Abs, sign, Min, Max, floor, ceiling have dedicated _print_* methods below.
}


class _CEmitError(Exception):
    """Internal: an unresolvable symbol or unmappable construct. Caught by
    ``sympy_to_c`` and converted to a ``None`` return (FD fallback)."""


@functools.lru_cache(maxsize=4096)
def _twin_folded(expr) -> Folded:
    """What ExprTk makes of ``expr`` (:func:`bngsim._expr_c.folded`), printed
    as the ExprTk twin (:func:`sympy_to_exprtk`) prints it: no constant where
    it reads a symbol. A text the tree does not read is taken as the constant
    SymPy says it is (NaN), so its power stays pow(), as it was before
    #1802."""
    if expr.free_symbols:
        return Folded("other")
    if not _printer_cache:
        _printer_cache.append(_make_printer()())
    try:
        tree = parse(_printer_cache[0].doprint(expr))
    except Exception:
        return Folded("constant", math.nan)
    return folded(tree)


def _make_c_printer():
    """Build a C ``StrPrinter`` subclass (lazily, so sympy import stays
    optional). Mirrors ``_ExprTkPrinter`` term-for-term in C syntax; every
    symbol is routed through the instance ``_resolver`` callback."""
    from sympy.printing.str import StrPrinter

    from bngsim._term_order import SeedFreeTermOrder, ordered_args

    class _CPrinter(SeedFreeTermOrder, StrPrinter):
        # Set per call by sympy_to_c; None outside an emission.
        _resolver: Callable[[str], str | None] | None = None

        def _print_Pow(self, expr):
            from sympy import S

            b, e = expr.base, expr.exp
            if e == S.Half:
                return f"sqrt({self._print(b)})"
            if e == -S.Half:
                return f"(1.0/sqrt({self._print(b)}))"
            if e == -S.One:
                return f"(1.0/({self._print(b)}))"
            if e.is_number:
                # The ExprTk printer writes ``(b)^(e)``, and ExprTk raises b to
                # a constant integer e of at most 60 either way by repeated
                # multiplication, so the C multiplies in its order (#1802). A
                # base it folds to a constant it raises with std::pow, as the
                # C's pow() does. Both turn on what ExprTk folds the twin's
                # text to: ``sqrt(16)`` is 4, and ``mratio(1,2,3)``, a function
                # the engine registers, is no constant.
                exponent = Folded("constant", float(e)) if e.is_Integer else _twin_folded(e)
                n = multiplied_power(_twin_folded(b), exponent)
                if n is not None:
                    return int_power_c(self._print(b), n)
            return f"pow({self._print(b)}, {self._print(e)})"

        def _print_Piecewise(self, expr):
            # ((v1, c1), …, (vn, True)) → ((c1) ? (v1) : (c2) ? (v2) : … : (else)),
            # one chain, which C groups from the right as it would the nested
            # form. A Piecewise that is all of the else joins the chain, which is
            # how the parse builds an if() chain. Nested, each piece cost two
            # levels of brackets: a table of 98 links, the most the parse reads,
            # came to 200 of clang's limit of 256 (issue #1814).
            from sympy import Piecewise

            args = list(expr.args)
            else_str = "0.0"
            links = []
            i = 0
            while i < len(args):
                val, cond = args[i]
                i += 1
                if cond is True or (hasattr(cond, "is_Boolean") and cond == True):  # noqa: E712
                    if isinstance(val, Piecewise):
                        args, i = list(val.args), 0
                        continue
                    else_str = self._print(val)
                    break
                links.append(f"({self._print(cond)}) ? ({self._print(val)}) : ")
            if not links:
                return else_str
            return f"({''.join(links)}({else_str}))"

        def _print_Relational(self, expr):
            # As in the ExprTk printer: StrPrinter's ``Eq(a, b)`` / ``Ne(a, b)``
            # function form is not C, and every relational has an infix C
            # spelling (GH #310).
            lhs, rhs = (self._print(a) for a in expr.args)
            return f"({lhs} {expr.rel_op} {rhs})"

        # The ExprTk twin's note applies here too (GH #467); C spells a boolean
        # the same way, as ``1`` and ``0``.
        def _print_BooleanTrue(self, expr):
            return "1"

        def _print_BooleanFalse(self, expr):
            return "0"

        def _print_And(self, expr):
            return "(" + " && ".join(self._print(a) for a in ordered_args(expr.args)) + ")"

        def _print_Or(self, expr):
            return "(" + " || ".join(self._print(a) for a in ordered_args(expr.args)) + ")"

        def _print_Not(self, expr):
            return f"(!({self._print(expr.args[0])}))"

        def _print_Function(self, expr):
            name = type(expr).__name__
            mapped = _SYMPY_FUNC_TO_C.get(name)
            if mapped is None:
                raise _CEmitError(f"function {name}")
            return f"{mapped}({self.stringify(expr.args, ', ')})"

        def _print_Abs(self, expr):
            # ExprTk's abs, which keeps the sign of -0.0 where fabs does not
            # (the generated source's prelude; lanl/bngsim #1919).
            return f"bngsim_abs({self._print(expr.args[0])})"

        def _print_sign(self, expr):
            # double-valued signum ∈ {-1.0, 0.0, 1.0}; arises from d/dx |f|.
            a = self._print(expr.args[0])
            return f"((double)((0.0 < ({a})) - (({a}) < 0.0)))"

        def _print_floor(self, expr):
            return f"floor({self._print(expr.args[0])})"

        def _print_ceiling(self, expr):
            return f"ceil({self._print(expr.args[0])})"

        def _print_Min(self, expr):
            return self._cfold("fmin", ordered_args(expr.args))

        def _print_Max(self, expr):
            return self._cfold("fmax", ordered_args(expr.args))

        def _print_LatticeOp(self, expr):
            # The ExprTk twin's note applies here too (issue #460). This printer
            # already had Min and Max, so it never emitted a sympy class name,
            # but the fallback that let its twin do so is the same one.
            raise _CEmitError(f"lattice operation {type(expr).__name__}")

        def _cfold(self, fn, args):
            ps = [self._print(a) for a in args]
            out = ps[0]
            for p in ps[1:]:
                out = f"{fn}({out}, {p})"
            return out

        def _print_Float(self, expr):
            return repr(float(expr))

        def _print_Integer(self, expr):
            # Double literal: no sub-expression can trigger C integer division.
            return f"{int(expr)}.0"

        def _print_Rational(self, expr):
            return f"({int(expr.p)}.0/{int(expr.q)}.0)"

        def _print_Symbol(self, expr):
            return self._resolve(expr.name)

        def _resolve(self, name):
            mapped = self._resolver(name) if self._resolver is not None else None
            if mapped is None:
                raise _CEmitError(f"symbol {name}")
            return mapped

        def _print_Exp1(self, expr):
            return "exp(1.0)"

        def _print_Pi(self, expr):
            return "M_PI"

    return _CPrinter


_c_printer_local = threading.local()


def _c_printer():
    printer = getattr(_c_printer_local, "printer", None)
    if printer is None:
        printer = _make_c_printer()()
        _c_printer_local.printer = printer
    return printer


def sympy_to_c(expr, resolve_symbol) -> str | None:
    """Emit a sympy expression as C (``math.h``) source, or ``None``.

    ``resolve_symbol(name) -> str | None`` maps each free-symbol name (an
    observable, a parameter, or the ``_TIME_SYM`` time placeholder) to a C
    expression. A ``None`` from the resolver — an unknown / un-mappable symbol —
    fails the whole emission so the model keeps its existing Jacobian rather than
    emit a reference to an undefined C variable. ``None`` is also returned for an
    un-representable construct (special function, NaN/Inf literal) — the same
    fail-safe contract as ``sympy_to_exprtk``.
    """
    try:
        import sympy as sp  # noqa: F401
    except ImportError:
        return None
    expr = _normalize_booleans(expr)
    if not _is_emittable(expr):
        return None
    try:
        expr = _emitter_rewrites(expr)
    except Exception:
        return None
    if _folds_nonfinite(expr):
        return None
    printer = _c_printer()
    printer._resolver = resolve_symbol
    try:
        s = printer.doprint(expr)
    except Exception:
        # _CEmitError (unresolvable symbol / unmappable fn) or any printer
        # failure → FD fallback.
        return None
    finally:
        printer._resolver = None
    # Never hand a non-finite literal to the compiler: a NaN/Inf in a derivative
    # means a degenerate model state; defer to FD rather than poison the matrix.
    if re.search(r"(?<![A-Za-z0-9_])(nan|inf|-inf)(?![A-Za-z0-9_])", s, re.IGNORECASE):
        return None
    return s


# ─── GH #198: expression / global-function output-sensitivity partials ──────
#
# These constructs make a function's output sensitivity *unsupported* and must
# fail loudly (#198), not silently FD-fall-back like the Jacobian path. They
# either have no continuous derivative (comparisons, logical operators,
# rounding) or a derivative whose boundary jump the analytic path would silently
# drop (``if()``/Piecewise, ``abs``, ``min``/``max``, ``floor``/``ceil`` — sympy
# happily differentiates these, dropping the delta, so a token pre-scan is the
# only reliable rejection). Each maps to the human-readable reason surfaced in
# the error. Names are matched only as call heads (``\bname\s*\(``) so a model
# symbol like ``absorbance`` or ``minutes`` is never falsely flagged.
#
# The third field marks the **conditional class** — the constructs that select a
# branch rather than bend a curve. Their dropped delta is a jump at a *crossing
# time*, which is the one flavour of dropped delta something else can supply:
# issue #48's switch-time jump does exactly that for a clock threshold. So
# ``allow_conditions=True`` lets a caller that has checked the crossings are
# compensated (GH #68's gate, :func:`bngsim._switch_sensitivity.
# uncompensated_condition_params`) accept them, while ``abs``/``min``/``max``/
# ``floor``/``ceil``/``round`` — kinks in the *state*, with no crossing time and
# nothing to compensate them — stay rejected for every caller.
_UNSUPPORTED_EXPR_CONSTRUCTS: list[tuple[re.Pattern, str, bool]] = [
    (re.compile(r"\bif\s*\("), "if() conditional", True),
    (re.compile(r"==|!=|<=|>=|<|>"), "comparison operator", True),
    (re.compile(r"&&|\|\||\band\b|\bor\b|\bnot\b"), "logical operator", True),
    (re.compile(r"(?<![=!<>])!(?!=)"), "logical-not operator", True),
    (re.compile(r"\babs\s*\("), "abs()", False),
    (re.compile(r"\bmin\s*\("), "min()", False),
    (re.compile(r"\bmax\s*\("), "max()", False),
    (re.compile(r"\bfloor\s*\("), "floor()", False),
    (re.compile(r"\bceil\s*\("), "ceil()", False),
    (re.compile(r"\b(?:round|rint|nint)\s*\("), "rounding function (round/rint/nint)", False),
]


# Constructs that are rejected wherever they are *differentiated*, but harmless
# in one position: inside an ``if()`` condition (issue #436).
#
# ``d/dx Piecewise((f, c), …)`` is ``Piecewise((df/dx, c), …)`` — sympy copies
# every condition through untouched — so a ``floor()`` in a condition is never
# differentiated at all. It is printed straight back out, and ``floor`` is a
# builtin of both emitters, so nothing downstream is left holding a derivative it
# cannot render. What the ``floor`` does do is add crossings, at each of its own
# steps, and those are the switch-time detector's business rather than the
# emitter's: the caller that sets ``allow_conditions`` re-gates the whole
# condition through ``uncompensated_condition_reason`` immediately afterwards, and
# a schedule whose edges nobody can place is declined there.
#
# ``abs``/``min``/``max``/``round`` are deliberately NOT in here even though the
# same "copied through, never differentiated" argument applies to them. The
# argument only makes them harmless; what makes ``floor``/``ceil`` *usable* is
# that something now enumerates the crossings they introduce, and nothing does
# for the others.
_CONDITION_SAFE_CONSTRUCTS = frozenset({"floor()", "ceil()"})


# The constructs that bend a curve without breaking it (issue #1126). Their
# derivative is a step, sign(a)·a' or a Heaviside, with no delta in it: a
# delta appears only where the *value* jumps. So a sensitivity right-hand side
# built from it is exact on both sides of a bend, and the sensitivity has no
# jump to make up there, (f⁺ − f⁻)·dt*/dp being 0 for a continuous f.
#
# Only in a body made of bends alone, with no condition in it. Inside a
# condition a bend makes crossings of its own, which the crossing gate does
# not read: ``if(max(A − thr, 0) == 0, kb, 0)`` holds over an interval, and
# taken on the analytic path it gave dY/dk = 0 for 2.46 with no error. The
# sensitivity RHS asks for less still: no condition anywhere in the model
# (``_FunctionalDfdpScope.bends_analytic``).
_BEND_CONSTRUCTS = frozenset({"abs()", "min()", "max()"})


def unsupported_expr_construct(
    body: str, *, allow_conditions: bool = False, allow_bends: bool = False
) -> str | None:
    """Return the reason a function body is unsupported for #198 output
    sensitivities, or ``None`` if no rejected construct is present.

    ``allow_conditions`` skips the conditional class (``if()``, comparisons,
    logicals), and additionally waives a ``floor()`` / ``ceil()`` that appears
    *only* inside ``if()`` conditions (issue #436 — see
    :data:`_CONDITION_SAFE_CONSTRUCTS`). One written anywhere else in the body is
    rejected as before, because there it really is differentiated. Only a caller
    that has separately established the crossings are compensated may set it —
    see the table above.

    ``allow_bends`` skips :data:`_BEND_CONSTRUCTS` in a body with no
    conditional construct at all, for a caller that differentiates them through
    :func:`_prepare_kinks` / :func:`_finish_kinks`.
    """
    spans: list[tuple[int, int]] | None = None
    allow_bends = allow_bends and not has_condition_construct(body)
    for pat, name, conditional in _UNSUPPORTED_EXPR_CONSTRUCTS:
        if conditional and allow_conditions:
            continue
        if allow_bends and name in _BEND_CONSTRUCTS:
            continue
        if not pat.search(body):
            continue
        if allow_conditions and name in _CONDITION_SAFE_CONSTRUCTS:
            if spans is None:
                from bngsim._switch_sensitivity import _condition_spans

                spans = _condition_spans(body)
            if all(
                any(lo <= m.start() and m.end() <= hi for lo, hi in spans)
                for m in pat.finditer(body)
            ):
                continue
        return name
    return None


@functools.lru_cache(maxsize=1 << 16)
def has_condition_construct(body: str) -> bool:
    """True when *body* carries a construct from the conditional class.

    The cheap pre-check that decides whether a caller needs to build the
    switch-condition scope at all — same table, so it cannot drift from what
    ``allow_conditions`` actually waives.

    Kept by text: the structural codegen key asks it of every function body on
    each ``Simulator`` construction, which a solve per call on a fresh clone
    paid in full every call (issue #919), and the answer is the text's alone.
    """
    return any(
        pat.search(body) for pat, _name, conditional in _UNSUPPORTED_EXPR_CONSTRUCTS if conditional
    )


def differentiate_expression_output_partials(
    body: str,
    *,
    species_cref: dict[str, str],
    observable_cref: dict[str, str],
    param_cref: dict[str, str],
    function_cref: dict[str, str],
    deadline: float | None = None,
    finite_names: Collection[str] = frozenset(),
):
    """Differentiate a global-function body w.r.t. each *directly referenced*
    symbol (species / observable / parameter / earlier function), WITHOUT
    inlining, for the #198 output-sensitivity chain rule.

    Unlike :func:`differentiate_rate_law` (which inlines functions and
    differentiates only w.r.t. observables, treating params as constants), this
    treats every directly-referenced symbol as an independent differentiation
    variable, so the caller can assemble

        df/dθ = Σ_i ∂f/∂x_i·dx_i/dθ + Σ_j ∂f/∂obs_j·dobs_j/dθ
              + Σ_k ∂f/∂p_k·dp_k/dθ + Σ_m ∂f/∂f_m·df_m/dθ

    over the same expression graph the value codegen uses. The time term is
    dropped (``d time/dθ = 0``); ``_pi`` / ``_e`` are likewise constant.

    Returns ``(partials, None)`` on success, or ``(None, reason)`` on an
    unsupported construct — #198 fails loudly rather than falling back to FD.
    ``partials`` has keys ``"species"`` / ``"observable"`` / ``"param"`` /
    ``"function"``; each maps a referenced *original* symbol name to the C
    expression for that partial (zero partials omitted). The C expressions
    reference ``y[i]`` / ``obs[j]`` / ``p[k]`` / ``func[l]`` / ``t`` via the
    supplied ``*_cref`` maps, so they stay byte-consistent with the value codegen
    (``_emit_function_lines``). On a name collision across kinds, precedence
    matches the value path's ``_codegen._c_names``: function > observable
    > species > parameter.

    ``deadline`` (GH #97) is a :func:`_derivation_clock` reading bounding the caller's
    whole build-time analysis. It is checked on entry — parsing the body is itself
    unbounded work — and again before each ``sp.diff``, so one pathological
    function overshoots by at most one partial. Expiry raises
    :class:`_DerivationBudgetExceeded` rather than returning a reason: it is a
    property of the *build*, not of this function, and the caller has to know the
    difference (it marks every remaining function unsupported instead of
    attributing the failure to this body). ``None`` (the default) is unbounded.

    ``finite_names`` (issue #1514) names the symbols the body reads as finite
    numbers, its species, observables and parameters that hold a finite number
    (:func:`finite_parameter_names`): a 0 times one of them under a reader is
    0 to the engine as to sympy. A 0 times any other name there, a function's
    value or a derived parameter such as ``k1/k3``, does not parse.
    """
    reason = unsupported_expr_construct(body)
    if reason is not None:
        return None, f"uses unsupported construct: {reason}"

    try:
        import sympy as sp
    except ImportError:  # pragma: no cover - sympy is a hard dep of codegen sens
        return None, "sympy is required for expression output sensitivities"

    if _check_deadline(deadline):
        raise _DerivationBudgetExceeded

    sym_expr = _exprtk_to_sympy(body, closed_forms=True, finite=finite_names)
    if sym_expr is None:
        return None, "could not parse expression for differentiation"

    # Keyword-named params get a safe alias in _exprtk_to_sympy; round-trip it
    # here so the sympy symbol name resolves back to the right kind / C ref.
    # Keywords only, deliberately: the resolve callback built below is what
    # `sympy_to_c` prints through, so no symbol name reaches a C printer that
    # would rename a reserved word (GH #108).
    def _alias(n: str) -> str:
        return _alias_keyword_param(n) if n in _PY_KEYWORD_PARAM_NAMES else n

    # Lowest precedence first so a higher-precedence kind overwrites on collision
    # (mirrors _codegen._c_names: param < species < observable < func).
    kinds = (
        ("param", param_cref),
        ("species", species_cref),
        ("observable", observable_cref),
        ("function", function_cref),
    )
    alias_kind: dict[str, str] = {}
    alias_orig: dict[str, str] = {}
    alias_cref: dict[str, str] = {}
    for kind, cref in kinds:
        for name, c in cref.items():
            a = _alias(name)
            alias_kind[a] = kind
            alias_orig[a] = name
            alias_cref[a] = c

    ignored = {_TIME_SYM, "_pi", "_e"}

    free = {str(s) for s in sym_expr.free_symbols}
    unknown = free - set(alias_cref) - ignored
    if unknown:
        return None, "references unrecognized symbol(s): " + ", ".join(sorted(unknown))

    def resolve(name: str) -> str | None:
        if name == _TIME_SYM:
            return "t"
        if name == "_pi":
            return "M_PI"
        if name == "_e":
            return "M_E"
        return alias_cref.get(name)

    partials: dict[str, dict[str, str]] = {
        "species": {},
        "observable": {},
        "param": {},
        "function": {},
    }
    # Sorted, not set order: this dict's insertion order reaches the emitted C
    # through the caller's per-kind partial maps, so iterating the `free` *set*
    # made the #198 evaluator's source depend on PYTHONHASHSEED — a different
    # artifact hash every process, and a content-addressed `.so` that can never
    # hit. Measured on 121 of the 585 .net corpus models. Exactly the defect #68
    # fixed in `differentiate_rate_law`; it survived here because a function with
    # a single referenced symbol cannot show it.
    for alias in sorted(free):
        if alias in ignored:
            continue
        if _check_deadline(deadline):
            # GH #97: bail mid-function so one body referencing many symbols
            # cannot run the whole analysis past its budget in a single call.
            raise _DerivationBudgetExceeded
        deriv = sp.diff(sym_expr, sp.Symbol(alias))
        if deriv == 0:
            continue
        c_expr = sympy_to_c(deriv, resolve)
        if c_expr is None:
            return None, (
                f"derivative w.r.t. {alias_orig[alias]} is not representable in C "
                "(non-differentiable or unsupported function)"
            )
        partials[alias_kind[alias]][alias_orig[alias]] = c_expr
    return partials, None


# ─── Consumer-facing packaging ─────────────────────────────────────────────


def build_per_species_sympy(
    rate_expr: str,
    func_map: dict[str, str],
    obs_groups: dict[str, list],
    species_amount: dict[int, tuple],
    constant_names: set[str],
    deadline: float | None = None,
    species_volume_sym: dict[int, str] | None = None,
    finite_names: Collection[str] = frozenset(),
):
    """Chain-rule ``∂rate/∂obs_k`` through each observable's species group into
    one per-species *sympy* derivative:

        ∂rate/∂x_j = Σ_k (∂rate/∂obs_k) · factor_{k→j} · (V_j if x_j amount-valued)

    The consumer-agnostic per-species core shared by the ExprTk packaging
    (:func:`build_per_species_terms`) and the codegen C emitter
    (``_codegen.generate_jacobian_from_model``). Returns ``[(species_idx0,
    sympy_expr)]`` (expressions still in observable / parameter / time symbols),
    or ``None`` to fall back. ``[]`` is a *success* (constant-rate ⇒ zero column),
    distinct from ``None`` (differentiation failure ⇒ FD fallback).

    ``obs_groups``: ``observable_name → [(species_idx0, factor), …]``.
    ``species_amount``: ``species_idx0 → (amount_valued: bool, volume_factor: float)``.
    ``species_volume_sym`` (issue #170 stage 2): ``species_idx0 → the name of the
    parameter V_j IS``, for species whose compartment size is writable. Those keep
    V_j as a **symbol** rather than folding it into the coefficient: the fold happens
    once at Simulator-construction time, and this derivative is not only a
    preconditioner — it is the ``J·yS`` half of the forward-sensitivity RHS, so a
    volume written afterwards leaves a *wrong sensitivity* (measured at 100% on a
    400x write), not merely a slower solve. Absent/empty ⇒ every coefficient is
    folded exactly as before, so a model with no writable compartment size emits
    byte-identical derivatives.
    """
    try:
        import sympy as sp
    except ImportError:
        return None

    dd = differentiate_rate_law(
        rate_expr, func_map, set(obs_groups), constant_names, deadline, finite_names
    )
    if dd is None:
        return None

    import math

    vol_sym = species_volume_sym or {}
    per_species: dict = {}
    for obs_name, dexpr in dd.items():
        for sp_idx, factor in obs_groups[obs_name]:
            amount_valued, vol = species_amount.get(sp_idx, (False, 1.0))
            vname = vol_sym.get(sp_idx) if amount_valued else None
            if vname:
                if float(factor) == 0.0:
                    continue
                # `differentiate_rate_law` aliased any Python-keyword identifier on
                # the way in, so this symbol has to carry the alias too: `sympy_to_c`
                # resolves by aliased name and `sympy_to_exprtk` undoes it on print.
                alias = _alias_keyword_param(vname) if vname in _PY_KEYWORD_PARAM_NAMES else vname
                term = sp.Float(float(factor)) * sp.Symbol(alias) * dexpr
                per_species[sp_idx] = per_species.get(sp_idx, sp.Integer(0)) + term
                continue
            coeff = float(factor) * (float(vol) if amount_valued else 1.0)
            if not math.isfinite(coeff):
                # Degenerate chain-rule factor (e.g. an unset compartment volume
                # surfaced as NaN). Defer the whole model to FD.
                _declined(
                    f"rate law {_short(rate_expr)} has a non-finite chain-rule factor "
                    f"({coeff}) for species {sp_idx}: an unset compartment volume",
                    kind="nonfinite_factor",
                )
                return None
            if coeff == 0.0:
                continue
            per_species[sp_idx] = per_species.get(sp_idx, sp.Integer(0)) + sp.Float(coeff) * dexpr

    out = []
    for sp_idx, expr in per_species.items():
        # No sympy.simplify(): it is cosmetic and can dominate load time on
        # large rate laws. diff() already yields a compact form, and a term
        # that happens to be structurally zero just contributes a zero column.
        if expr == 0:
            continue
        out.append((sp_idx, expr))
    return out


def build_per_species_terms(
    rate_expr: str,
    func_map: dict[str, str],
    obs_groups: dict[str, list],
    species_amount: dict[int, tuple],
    constant_names: set[str],
    deadline: float | None = None,
    species_volume_sym: dict[int, str] | None = None,
    finite_names: Collection[str] = frozenset(),
) -> list[tuple[int, str]] | None:
    """SBML / ``apply_species_factor=false`` path.

    Emits the :func:`build_per_species_sympy` per-species derivatives as ExprTk
    strings. Returns ``[(species_idx0, exprtk_str)]`` (expressions still in
    observable / parameter / time symbols, hence live-evaluable), or ``None`` to
    fall back. ``deadline`` (GH #95) is forwarded to the symbolic core.

    GH #151: a rate law in the recognized saturable family (Hill / rational /
    basal+regulated / multi-regulator) is differentiated and emitted natively —
    no SymPy, no derivation budget. The native path returns ``None`` for anything
    outside the family, so the SymPy path below remains the fallback.
    """
    native = _native_per_species_terms(
        rate_expr, func_map, obs_groups, species_amount, constant_names, species_volume_sym
    )
    if native is not None:
        return native
    if deadline is not None:
        _load_derivation_modules()  # issue #2101: off the budget's clock

    terms = build_per_species_sympy(
        rate_expr,
        func_map,
        obs_groups,
        species_amount,
        constant_names,
        deadline,
        species_volume_sym,
        finite_names,
    )
    if terms is None:
        return None
    out: list[tuple[int, str]] = []
    for sp_idx, expr in terms:
        s = sympy_to_exprtk(expr)
        if s is None:
            _declined(
                f"the derivative of rate law {_short(rate_expr)} for species {sp_idx} "
                "could not be printed as ExprTk",
                kind="unprintable",
            )
            return None
        out.append((sp_idx, s))
    # [] = covered with a zero column (constant-rate functional reaction); None
    # was already returned above on a genuine differentiation failure.
    return out


def build_per_observable_terms(
    rate_expr: str,
    func_map: dict[str, str],
    observable_names: set[str],
    constant_names: set[str],
    deadline: float | None = None,
    finite_names: Collection[str] = frozenset(),
) -> list[tuple[str, str]] | None:
    """``.net`` / ``apply_species_factor=true`` path.

    Emits ``∂rate/∂obs_k`` per observable as ExprTk; the C++ callback scatters
    each through the observable's species group and combines with the
    mass-action species factor via the product rule. Returns
    ``[(observable_name, exprtk_str)]`` or ``None``. ``deadline`` (GH #95) is
    forwarded to the symbolic core.

    GH #151: tries the native saturable path (no SymPy) first — the legacy
    ``.net`` ``Sat``/``Hill`` rewrites (#48) land here, and their derivatives are
    closed-form rational/power expressions the native differentiator emits
    directly. SymPy below is the fallback for everything else.
    """
    native = _native_per_observable_terms(rate_expr, func_map, observable_names, constant_names)
    if native is not None:
        return native
    if deadline is not None:
        _load_derivation_modules()  # issue #2101: off the budget's clock

    dd = differentiate_rate_law(
        rate_expr, func_map, observable_names, constant_names, deadline, finite_names
    )
    if dd is None:
        return None
    out: list[tuple[str, str]] = []
    for obs_name, dexpr in dd.items():
        s = sympy_to_exprtk(dexpr)
        if s is None:
            _declined(
                f"the derivative of rate law {_short(rate_expr)} with respect to "
                f"{obs_name} could not be printed as ExprTk",
                kind="unprintable",
            )
            return None
        out.append((obs_name, s))
    # [] = covered with a zero contribution (constant-rate functional reaction).
    return out


# ─── GH #151 native saturable-family path (no SymPy) ────────────────────────
#
# The native engine (``bngsim._saturable_jacobian``) recognizes the fixed
# saturable rate-law family — Hill, rational/saturation (the legacy ``Sat``/
# ``Hill`` ``.net`` rewrites, #48), basal+regulated production, and products /
# shared-denominator sums of those over several regulators — and differentiates
# it in closed form, emitting ExprTk or C with zero SymPy invocations and no
# derivation-budget pressure (#95). Every helper returns ``None`` for an
# expression outside the family, so the SymPy path above stays the fallback. The
# import is local so ``_saturable_jacobian`` (which imports names from this
# module) loads without a cycle, and SymPy is never imported on the native path.


def _native_per_observable_terms(rate_expr, func_map, observable_names, constant_names):
    """Native ∂func/∂obs_k as ExprTk strings (``.net`` per-observable path), or
    ``None`` if the rate law is outside the saturable family."""
    from bngsim import _saturable_jacobian as _sat

    dd = _sat.differentiate_rate_law_native(rate_expr, func_map, observable_names, constant_names)
    if dd is None:
        return None
    out: list[tuple[str, str]] = []
    for obs_name, node in dd.items():
        s = _sat.emit_exprtk(node)
        if s is None:
            return None
        out.append((obs_name, s))
    return out


def _native_per_species_terms(
    rate_expr, func_map, obs_groups, species_amount, constant_names, species_volume_sym=None
):
    """Native per-species derivatives as ExprTk strings (SBML path), or
    ``None``."""
    from bngsim import _saturable_jacobian as _sat

    terms = _sat.build_per_species_native(
        rate_expr, func_map, obs_groups, species_amount, constant_names, species_volume_sym
    )
    if terms is None:
        return None
    out: list[tuple[int, str]] = []
    for sp_idx, node in terms:
        s = _sat.emit_exprtk(node)
        if s is None:
            return None
        out.append((sp_idx, s))
    return out


def build_per_species_c(
    rate_expr,
    func_map,
    obs_groups,
    species_amount,
    constant_names,
    resolve_symbol,
    deadline=None,
    species_volume_sym=None,
    finite_names: Collection[str] = frozenset(),
) -> list[tuple[int, str]] | None:
    """Codegen per-species path: ``[(species_idx0, c_str)]`` or ``None``.

    Tries the native saturable family first (no SymPy), then the SymPy path
    (:func:`build_per_species_sympy` + :func:`sympy_to_c`). ``[]`` is a *success*
    (constant-rate ⇒ zero column). A native success whose C emission fails (an
    unresolvable symbol) falls through to SymPy rather than declining outright.

    ``deadline`` (GH #90) is forwarded to the SymPy fallback only — the native
    path runs no SymPy and needs no bound. Passed by the sensitivity RHS, whose
    ``J·yS`` half re-derives this on its own build; ``None`` (the Jacobian
    emitter's call) is the unbudgeted behaviour."""
    from bngsim import _saturable_jacobian as _sat

    native = _sat.build_per_species_native(
        rate_expr, func_map, obs_groups, species_amount, constant_names, species_volume_sym
    )
    if native is not None:
        out: list[tuple[int, str]] = []
        emitted = True
        for sp_idx, node in native:
            c = _sat.emit_c(node, resolve_symbol)
            if c is None:
                emitted = False
                break
            out.append((sp_idx, c))
        if emitted:
            return out

    terms = build_per_species_sympy(
        rate_expr,
        func_map,
        obs_groups,
        species_amount,
        constant_names,
        deadline,
        species_volume_sym,
        finite_names,
    )
    if terms is None:
        return None
    out2: list[tuple[int, str]] = []
    for sp_idx, expr in terms:
        c = sympy_to_c(expr, resolve_symbol)
        if c is None:
            return None
        out2.append((sp_idx, c))
    return out2


def differentiate_rate_law_c(
    rate_expr,
    func_map,
    observable_names,
    constant_names,
    resolve_symbol,
    deadline=None,
    finite_names: Collection[str] = frozenset(),
) -> list[tuple[str, str]] | None:
    """Codegen per-observable path: ordered ``[(observable_name, c_str)]`` or
    ``None``. Native saturable family first (no SymPy), then SymPy.

    ``deadline`` (GH #90) is forwarded to the SymPy fallback only; see
    :func:`build_per_species_c`."""
    from bngsim import _saturable_jacobian as _sat

    nd = _sat.differentiate_rate_law_native(rate_expr, func_map, observable_names, constant_names)
    if nd is not None:
        out: list[tuple[str, str]] = []
        emitted = True
        for obs_name, node in nd.items():
            c = _sat.emit_c(node, resolve_symbol)
            if c is None:
                emitted = False
                break
            out.append((obs_name, c))
        if emitted:
            return out

    dd = differentiate_rate_law(
        rate_expr, func_map, observable_names, constant_names, deadline, finite_names
    )
    if dd is None:
        return None
    out2: list[tuple[str, str]] = []
    for obs_name, dexpr in dd.items():
        c = sympy_to_c(dexpr, resolve_symbol)
        if c is None:
            return None
        out2.append((obs_name, c))
    return out2


# ─── Build-time derivation budget (GH #95) ─────────────────────────────────
#
# The #76 analytical Jacobian is a *bet*: pay a one-time symbolic-derivation cost
# at build so every Newton Jacobian-setup in the solve is an O(nnz) eval instead
# of FD's (n+1) RHS evals. The bet wins only when derivation cost ≪ solve savings,
# and per-derivative sympy cost grows super-linearly with (inlined) rate-law size
# and observable coupling. On a handful of large BioModels (e.g. BIOMD0000000496,
# 0000000628, 0000000595, MODEL1001200000) the derivation runs 40 s–>1 min while
# the ODE solve is already sub-second under FD — measured: analytical and FD solve
# times are identical to within noise, so the derivation is pure wasted build
# time. Worse, the rr_parity harness times build+solve together, so a slow build
# reads as an ODE "timeout" (GH #95).
#
# Fix: bound the derivation wall-time. A model that derives under budget keeps the
# analytical Jacobian; one that does not falls back to the finite-difference
# Jacobian instead of hanging — adaptive, and a strict win on the losers (same
# solve, build collapses 47×–>100×). The budget is checked both between reactions
# and inside differentiate_rate_law's per-observable loop, so overshoot is bounded
# to one rate law's derivative even for a pathological single reaction.
#
# That bound is real but not tight, because "one derivative" is not a bounded
# quantity: the deadline can only be tested between sp.diff calls, never inside
# one. Measured against the 20 s default, #245 found the corpus overshooting by
# 1.0x on MODEL1006230053 (20.2 s) and MODEL1006230090 (20.1 s) — and by **6.9x on
# BIOMD0000000385**, whose five rate laws inline to a single 47 k-token expression
# that took 138 s to reach the first deadline check and then declined anyway.
#
# GH #250 closed that without touching the deadline, because subdividing the
# derivation could not have closed it: recursing 385's rate law to 117
# deadline-checkable steps still leaves two dAbs at 62.4 s and 34.8 s, every other
# step under 0.04 s. Abs is an atomic leaf and sp.diff on it is one call. What the
# profile showed instead is that those 138 s were spent deriving something the
# emitter can never print, so the answer was known before the derivation started —
# see _NONDIFFERENTIABLE_EMITTER_FUNCS. 385 now declines in 0.8 s, and the worst
# overshoot left in the corpus is 1.0x.

# Base wall-clock budget (seconds) for the build-time derivation on a *small*
# model.
#
# Choosing the value: the budget must (a) exceed the derivation time of every model
# the analytical Jacobian actually buys something on, or it regresses that model,
# and (b) stay below the pathological derivations it exists to cut off. #95 read
# (a) as "the solve *fails* on FD" and found the two populations 3.4x apart —
# BIOMD0000000457 needing ~12 s to derive, the cheapest waste (BIOMD0000000496) at
# ~41 s — and put 20 s in the middle.
#
# Both endpoints have since moved by more than the gap between them, so the value
# was re-derived from the corpus rather than adjusted (issues #249 and #245; the
# sweeps behind every number here, and the floor the value is held to, are in
# python/tests/test_sbml_jacobian_budget_biomd496.py). Unbudgeted derivation over
# 1319 rr_parity ODE models, then analytical / FD-forced / RoadRunner at the
# harness's 1e-9/1e-12 tolerance in fresh processes. **Solve times are medians of
# repeats on a warm codegen cache** — a single cold-cache sample reports
# FD/analytical ratios wrong by up to 9x in either direction, which is what made
# 496 read as a model worth protecting and MODEL1603150001 read as one that is not.
#
#   * (a) is no longer a *correctness* constraint at all (issue #249): forcing FD
#     on all 1,218 attaching models finds none that needs the analytical Jacobian
#     to solve. BIOMD0000000457, the model #95 sized the budget against, is the one
#     apparent exception and is not one — its FD solve fails at exactly rtol 1e-9 on
#     x86_64 and nowhere else, succeeding on both neighbouring tolerances and on
#     arm64 at all of them. That is an arithmetic knife-edge, not a model property,
#     and it is unpinnable in either direction (issue #245).
#   * (a) survives as a *cost* constraint, which is what sets the floor. Issue
#     #898 re-measured it after #888 made BIOMD0000000608's RHS far cheaper: 608
#     now solves at ~1.05x and derives in 0.045 s, and the slowest derivation that
#     pays is MODEL1601050000 (1.85 s on the faster machine, 3.27x), for a floor
#     of 6 s. The same re-measurement leaves #245's ceiling and window below as
#     history: BIOMD0000000385 now attaches (10.1 s, analytical solve 0.31x of
#     FD's speed) and 469 derives in 5.4 s for 0.47x, both under this default,
#     so it no longer sits below every loser. The value is not re-tuned here.
#     The rest of this bullet, (b), and the window paragraph are #245's reading:
#       - BIOMD0000000608 solves 4.2x faster with the analytical Jacobian
#         (0.015 s vs 0.065 s) and derives in **4.76 s**. FD *works* here, so the
#         #95 screen could not see it; it is nonetheless the most expensive
#         derivation in the corpus that pays for itself, and it sets the floor.
#         Not a lone fixture either — MODEL1603150001 (3.0x), MODEL1601050000
#         (2.7x), MODEL1602080000 (1.7x) and MODEL1504130000 (1.4x) derive in
#         2.2-3.0 s and pay too. Every one of them reads as a *loss* (0.2-0.3x) in
#         a single cold-cache sample, which is the same artifact from the other
#         side: whichever mode runs first absorbs the codegen warm-up.
#   * (b) the cheapest derivation that does NOT pay for itself is BIOMD0000000628
#     at 59.3 s, whose analytical solve is if anything slower than its FD one. Above
#     it: MODEL1006230049/077/053 at 85-133 s, BIOMD0000000385 (118 s, and it
#     *declines* after paying — waste at any budget), and MODEL1006230090, whose
#     unbudgeted derivation ran past a 400 s probe cap without a verdict.
#   * Between 4.76 s and 59.3 s there is nothing to get right. 496 (10.9 s) and 497
#     (11.1 s) derive to completion on this default and measure 1.02x and 1.25x —
#     the waste #245 reported, and real, but ~22 s of build across the whole corpus.
#
# So the window is (4.76 s, 59.3 s): **12.5x wide, against #95's 3.4x**. The gap did
# not close, it moved and opened. 20 s sits 4.2x above the floor and 3.0x below the
# ceiling — deliberately above the 16.8 s geometric centre, because the two ways to
# be wrong do not cost the same: too high spends build seconds once, too low buys a
# permanently slower solve. That asymmetry is also what makes the value survive the
# machine spread
# (~3.3x between two development machines, ratios travel and seconds do not): on a
# machine 3.3x slower, 608 derives in 15.7 s and is still kept; on one 3.3x faster,
# 628 derives in 18 s and is kept, which costs 18 s of build and no correctness.
# Both models that set the window are small — 608 at 52 species, 628 at 139 — so on
# the model-size-scaled budget below they see this base and not the scaled value,
# which is what makes the base the thing being reasoned about here rather than a
# lower bound on something else. Models that derive quickly (the
# vast majority, << 1 s) are unaffected. Override / disable with
# BNGSIM_JAC_DERIV_BUDGET_S (<= 0 or "inf"/"none" → unbounded, the pre-#95
# behavior; raise it on a slow machine if a model whose derivation pays for itself
# logs a fallback — no corpus model needs it to *solve*, so this is a speed knob).
#
# Why this stays keyed on wall-clock, which is #245's other half. Seconds do not
# travel between machines, so the obvious repair is to key the cut-off on something
# that does — derivation cost per reaction, inlined rate-law size, a #97-style step
# count. Measured over the same corpus, each of those predicts derivation cost far
# worse than the machine spread it would be replacing: per-inlined-token cost runs
# 2.5-2351 us/token over the 256 models with >= 1000 tokens (**923x** end to end,
# 142x from the median up), and BIOMD0000000385 and BIOMD0000000246 have the same
# largest inlined rate law (~47 k tokens) and derive 19x apart. Best log-log
# correlation of any static key is 0.685 (total inlined tokens, the metric behind
# every number above). Concretely: the loosest such budget that cuts
# nothing it cuts today needs 8 ms/token, which hands MODEL1006230049 5838 s —
# 290x what wall-clock gives it. A key that travels is not the same as a key that
# predicts, and this one does neither well enough to replace the clock. What #187
# and #97 already do is the sound version of the idea and stays: keep the clock as
# the mechanism, and let a size that travels scale the *allowance* upward.
_DEFAULT_DERIVATION_BUDGET_S = 20.0

# GH #187: scale the budget with model size, and make the finite-difference (FD)
# fallback safe at scale.
#
# The fixed base above is tuned to cut off pathological *small* models, where the
# FD Jacobian is a perfectly good fallback — its (n+1) RHS-eval cost per Newton
# setup is negligible at small n, so a dropped derivation costs nothing. That
# assumption inverts at scale: an FD Jacobian needs ~n_species RHS evals *per
# formation*, so on a genome-scale model (tens of thousands of species) it is not a
# viable solver path at all — falling back to it is effectively non-terminating,
# not merely wasteful. The fixed wall-clock budget is also machine-dependent, which
# turned it into a silent correctness/performance cliff that fired only on slower
# or busier nodes that finished derivation just over the cap (the GS-SPARCED case:
# 74,795 species, ~33 s derivation — cut off at the 20 s default, dropped to an
# unrunnable FD solve).
#
# Two model-size-aware adjustments keep the #95 small-model protection while
# removing the cliff for large ones. The budget is keyed on n_species — the same
# quantity that drives FD cost — so it is tight exactly where FD is cheap and
# generous exactly where FD is unviable, and the #95 losers (139–295 species, slow
# derivation) stay pinned to the base, far below the scaling knee:
#
#   1. Scale: budget = max(base, _BUDGET_PER_SPECIES_S * n_species). At
#      ~0.5 ms/species observed (GS-SPARCED), the 5 ms/species slope is ~10x the
#      real derivation rate, so a model whose derivation scales like GS-SPARCED is
#      never cut off. The base dominates below the ~4000-species knee (base /
#      slope), covering every BioModels-scale model unchanged.
#   2. Gate: at/above _FD_NONVIABLE_SPECIES the budget is unbounded outright —
#      there is no good fallback to cut over to (FD never converges), so cutting
#      the derivation off only breaks the solve. This is the hard guarantee that
#      backs up the (already generous) scaling for super-linear derivations.
#
# An explicit BNGSIM_JAC_DERIV_BUDGET_S still wins over both (absolute seconds, or
# inf/none/off/0 for unbounded — the documented genome-scale workaround).

# Per-species derivation allowance (seconds). 5 ms/species; the base dominates
# below ~4000 species (= base / slope), so small models are unaffected.
_BUDGET_PER_SPECIES_S = 0.005

# Species count at/above which a finite-difference Jacobian is not a viable solver
# path (it needs ~n_species RHS evals per Newton Jacobian setup). At/above this the
# analytical Jacobian is mandatory: the derivation budget is unbounded regardless
# of wall-clock, because falling back to FD here would not converge.
_FD_NONVIABLE_SPECIES = 20000

# Species count above which an FD fallback is costly enough that a budget expiry is
# escalated from INFO to a WARNING carrying the BNGSIM_JAC_DERIV_BUDGET_S=inf
# workaround — so the degradation is loud, not silent (GH #187 option 3). Below it
# FD is cheap (the #95 case) and the fallback is logged at INFO as before.
_FD_COSTLY_SPECIES = 2000


# GH #90: the sensitivity ∂f/∂p derivation (``_codegen._functional_dfdp_terms``
# and the derived-parameter chain rules on the same build) gets its own budget,
# resolved by _sens_derivation_budget_s below. Same base, same slope, same
# override grammar as the Jacobian's — deliberately, so the two policies cannot
# drift — but its own env var, and one substantive difference: it never goes
# unbounded by size.
#
# The difference is about the FALLBACK, not the derivation. _FD_NONVIABLE_SPECIES
# exists because past that size there is nothing to fall back TO: an FD Jacobian
# needs ~n_species RHS evals per Newton setup and simply does not converge, so
# cutting the derivation off breaks the solve outright and the analytical Jacobian
# is mandatory. The sensitivity path has no such cliff — declining hands the
# columns to CVODES' internal difference quotient, which is what every Functional
# model used before #55 and is correct at every scale (measured 9-37x more
# expensive per column, not divergent). So the sensitivity budget stays finite
# everywhere: a build that would otherwise appear to HANG instead declines, says
# so, and solves. Anyone who would rather wait sets BNGSIM_SENS_DERIV_BUDGET_S.
_JAC_BUDGET_ENV = "BNGSIM_JAC_DERIV_BUDGET_S"
_SENS_BUDGET_ENV = "BNGSIM_SENS_DERIV_BUDGET_S"

# GH #97: per-derivation-step allowance for the #198 output-sens analysis, the
# third budgeted phase on a sensitivity build. A step is one expression parsed or
# one ∂/∂symbol taken — see _codegen._output_sens_derivation_steps. 50 ms/step;
# the base dominates below 400 steps (= base / slope), so small models are
# unaffected. See _output_sens_derivation_budget_s for why this path is keyed on
# the step count rather than on species count, and where the slope comes from.
_BUDGET_PER_STEP_S = 0.05


class _DerivationBudgetExceeded(Exception):
    """Internal signal: the build-time symbolic derivation passed its wall-clock
    budget. Caught by :func:`attach_functional_jacobian`, which logs the fallback
    and leaves the model on the finite-difference Jacobian (GH #95), and by
    ``_codegen.generate_sens_from_model``, which declines
    the analytic sensitivity RHS and leaves the model on CVODES' internal
    difference quotient (GH #90).

    Making one counts it on this thread (:func:`_budget_cuts`): what a build
    emits after one depends on the machine and its load, so the codegen cache
    must not keep it under the model's key (issue #2101). Counted here, where it
    is made, and not where it is caught, because some catch sites carry on with
    less (the comoving axes) and still change the emitted source."""

    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        _budget_cut_count.n = getattr(_budget_cut_count, "n", 0) + 1


#: How many derivation budgets ran out on this thread (issue #2101). A count, not
#: a flag, so a build reads whether one ran out during it by comparing two reads,
#: with nothing to reset and nothing a nested build can clear.
_budget_cut_count = threading.local()


def _budget_cuts() -> int:
    """How many derivation budgets have run out on this thread so far."""
    return getattr(_budget_cut_count, "n", 0)


def _load_derivation_modules() -> None:
    """Import what a symbolic derivation imports, on a clock of its own.

    The first derivation in a process imported sympy and the modules it pulls
    in (about 500, 2 s on a cluster node) under its wall-clock budget, so how
    much of the budget a model got depended on whether something had imported
    sympy already (issue #2101). Called where a budgeted derivation is about to
    run sympy, and not before: a model whose laws all take a native path
    imports no sympy at all (GH #151). The time it takes is left off
    :func:`_derivation_clock`, which every budget is read on.

    One small derivation as well: sympy imports some of its modules only when
    a derivative first needs them (its combinatorics, on a ``sin``), and a
    list of them would be sympy's internals, which move between its versions.
    Without sympy this does nothing, and the caller's own import reports it.
    """
    global _derivation_modules_loaded, _derivation_load_s
    if _derivation_modules_loaded:
        return
    _derivation_modules_loaded = True
    start = time.perf_counter()
    try:
        import sympy
        import sympy.codegen.cfunctions  # noqa: F401
        import sympy.parsing.sympy_parser  # noqa: F401
        import sympy.printing.c  # noqa: F401

        x = sympy.Symbol("x", positive=True)
        sympy.diff(sympy.sin(x / 2) * sympy.exp(x) / (1 + x**2), x)
    except ImportError:
        pass
    finally:
        _derivation_load_s += time.perf_counter() - start


_derivation_modules_loaded = False
#: Seconds :func:`_load_derivation_modules` took, which no budget is charged.
_derivation_load_s = 0.0


def _derivation_clock() -> float:
    """The clock every derivation budget is read on: ``time.perf_counter()``
    less the time spent loading sympy (issue #2101). A deadline is a reading of
    this clock, so one set before the load and checked after it is not moved
    by it.

    One load per process, shared by its threads. A deadline live in one thread
    while another loads is moved by that load too, once, by its length; and a
    thread that needs sympy while another is loading it waits on the import,
    and that wait is on its clock. Both happen once per process and only with
    concurrent builds."""
    return time.perf_counter() - _derivation_load_s


def _check_deadline(deadline: float | None) -> bool:
    """Whether *deadline*, a :func:`_derivation_clock` reading, has passed."""
    return deadline is not None and _derivation_clock() > deadline


def _budget_env_override(env_var: str, default: float | None) -> float | None:
    """Apply an explicit ``env_var`` budget over a size-derived ``default``.

    The override grammar, shared by every derivation budget: an absolute number of
    seconds, or ``inf``/``none``/``off``/``0`` for unbounded (the pre-#95 and
    documented genome-scale workaround). A non-positive or non-finite value also
    disables the budget; a value that does not parse falls through to ``default``,
    so a typo degrades to the policy rather than to no budget at all.
    """
    raw = os.environ.get(env_var)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("inf", "none", "off", "0"):
        return None
    try:
        val = float(raw)
    except ValueError:
        return default
    if val <= 0 or val != val or val == float("inf"):
        return None
    return val


def _derivation_budget_s(n_species: int = 0) -> float | None:
    """Resolve the build-time derivation budget in seconds, or ``None`` for
    unbounded.

    An explicit ``BNGSIM_JAC_DERIV_BUDGET_S`` wins over everything: an absolute
    number of seconds, or ``inf``/``none``/``off``/``0`` for unbounded (the pre-#95
    and documented genome-scale workaround). A non-positive or non-finite value
    also disables the budget. With the env var unset (or malformed) the budget is
    derived from ``n_species`` (GH #187): unbounded once the model is too large for
    a finite-difference Jacobian to be a viable fallback
    (``n_species >= _FD_NONVIABLE_SPECIES``), otherwise the #95 base scaled up by
    species count."""
    # Size-derived default, used when the env var is unset or malformed.
    if n_species >= _FD_NONVIABLE_SPECIES:
        default: float | None = None  # FD non-viable → analytical mandatory
    else:
        default = max(_DEFAULT_DERIVATION_BUDGET_S, _BUDGET_PER_SPECIES_S * n_species)

    return _budget_env_override(_JAC_BUDGET_ENV, default)


def _sens_derivation_budget_s(n_species: int = 0) -> float | None:
    """Resolve the build-time budget for the *sensitivity* ∂f/∂p derivation in
    seconds, or ``None`` for unbounded (GH #90).

    The sensitivity counterpart of the Jacobian's :func:`_derivation_budget_s`,
    sharing its base, its per-species slope and its override grammar — but read
    from ``BNGSIM_SENS_DERIV_BUDGET_S``, and **never unbounded by species count**.
    See the block comment above ``_SENS_BUDGET_ENV`` for why
    ``_FD_NONVIABLE_SPECIES`` has no counterpart here: the sensitivity fallback
    (CVODES' internal difference quotient) stays viable at every model size, so
    there is never a reason to let this derivation run without a bound.

    The two budgets are independent: setting ``BNGSIM_JAC_DERIV_BUDGET_S=inf`` to
    keep a genome-scale model's analytical Jacobian does not also uncap this one,
    because they buy different things and fall back to different paths.
    """
    default = max(_DEFAULT_DERIVATION_BUDGET_S, _BUDGET_PER_SPECIES_S * n_species)
    return _budget_env_override(_SENS_BUDGET_ENV, default)


def _output_sens_derivation_budget_s(n_steps: int = 0) -> float | None:
    """Resolve the build-time budget for the #198 output-sensitivity
    ``d func/dθ`` derivation in seconds, or ``None`` for unbounded (GH #97).

    The third phase on a sensitivity build, after the analytical Jacobian and
    ∂f/∂p: ``_codegen._analyze_output_sens`` parses every user function and every
    derived-parameter expression and takes one derivative per symbol each
    references. It reads the *same* env var as ∂f/∂p — one knob for one build —
    but resolves its own deadline, so neither phase can starve the other (see
    ``_codegen._output_sens_derivation_deadline``).

    **Keyed on the derivation-step count, not on species**, which is where this
    policy departs from the other two. Same shape as #187 —
    ``max(base, slope × size)`` — over the size that actually drives the cost here.
    A model can carry thousands of global functions on a few hundred species
    (``MODEL1112100000``: 1265 species, 3633 functions, 14532 steps), so a
    species-scaled curve is loose exactly where the work is, and
    ``_codegen._output_sens_derivation_steps`` counts the steps from the reference
    graph's own tokens before any sympy runs.

    Measured over the BioModels SBML corpus on the current emitters, which is the
    only population worth sizing against and a different one from #97's issue
    text: that was written before #96's printer fix, which took
    ``BIOMD0000000217`` from 900 s to 1.2 s. ``BIOMD0000000063`` — the model the
    issue names as the worst that completes, at 10.2 s on nine species, and the
    evidence for its "expression-driven, not size-driven" reading — now derives in
    0.86 s. With those outliers gone what is left is size-driven:

    | model            | species | steps | analysis | ms/step | headroom |
    |------------------|--------:|------:|---------:|--------:|---------:|
    | MODEL1603150001  |    6047 | 15568 |   85.7 s |     5.5 |     9.1x |
    | MODEL1504130000  |    5063 | 14880 |   67.2 s |     4.5 |    11.1x |
    | MODEL1112100000  |    1265 | 14532 |   13.3 s |     0.9 |    54.7x |
    | BIOMD0000000497  |     295 |  3986 |   19.2 s |     4.8 |    10.4x |
    | BIOMD0000000470  |     786 |  4756 |   16.9 s |     3.6 |    14.1x |
    | BIOMD0000000247  |      31 |   249 |    1.4 s |     5.7 |    14.1x |

    So the slope is ~9x the worst rate anything real derives at, and the base ~14x
    the worst model below the knee: a model that derives at a *normal* rate is
    never cut off however large it is, and what expires is an anomalous per-step
    cost — which is what a hang looks like from here. A flat budget was the other
    candidate and is measurably wrong: 20 s cuts the first two models, which today
    complete and emit.

    Expiry does not decline anything. Unlike ∂f/∂p — one callback for every
    column, so one undifferentiable rate law takes the whole model — output
    sensitivities are per function, and a function that ran out of clock is marked
    ``unsupported`` exactly as an undifferentiable one is: the emitted C carries a
    NaN sentinel and the ``Result`` raises the reason at selection time. Every
    function derived before the deadline keeps working. That graceful degradation
    is also why this budget does not need #187's ``_FD_NONVIABLE_SPECIES`` gate:
    there is no model size at which an expiry here breaks the solve.
    """
    default = max(_DEFAULT_DERIVATION_BUDGET_S, _BUDGET_PER_STEP_S * n_steps)
    return _budget_env_override(_SENS_BUDGET_ENV, default)


def eager_jacobian_requested(defer_jacobian: bool | None = None) -> bool:
    """Whether the analytical Functional Jacobian should be derived eagerly at
    model load (GH #145 escape hatch).

    The default is lazy: the derivation is deferred off the load path to the
    first ODE-solve setup (``Model.prepare_analytical_jacobian``). Eager restores
    the pre-#145 derive-at-load behavior for A/B and safety, selected by an
    explicit ``defer_jacobian=False`` or ``BNGSIM_EAGER_JACOBIAN=1``. The env var
    is checked for every load path; the ``defer_jacobian`` argument is the
    per-call override exposed by ``from_sbml`` / ``from_net``."""
    if defer_jacobian is False:
        return True
    return os.environ.get("BNGSIM_EAGER_JACOBIAN") == "1"


# ─── Post-build attach driver (Python drives C++; the engine never calls us) ──


def attach_decline_reason(core, terms=()) -> str:
    """The C++ attach gate's verdict on ``core``, in words and species names
    (issue #534).

    ``NetworkModel.set_functional_jacobian`` returns ``False`` on a dozen paths
    and records which on the instance (``last_functional_jacobian_decline``);
    the most informative of them — the finite-difference self-check's verdict:
    which probe, which entry, both values — used to exist only as a stderr line
    under ``BNGSIM_JAC_DEBUG=1``. ``terms`` is what the attach was handed, so a
    term that did not compile can be quoted.
    """
    verdict = core.last_functional_jacobian_decline()
    if verdict is None:
        return (
            "the C++ attach declined the derived terms without recording why; "
            "BNGSIM_JAC_DEBUG=1 prints its trace"
        )
    species = list(core.species_names)

    def name(i: int) -> str:
        return species[i] if 0 <= i < len(species) else f"species {i}"

    kind = verdict["kind"]
    rxn = f"reaction {verdict['rxn_idx']}"
    entry = f"∂f[{name(verdict['row'])}]/∂[{name(verdict['col'])}]"
    probe = verdict["probe"]
    at = f"at probe {probe} ({'the seed state' if probe == 0 else 'a spread-out state'})"
    if kind == "fd_mismatch":
        return (
            f"the finite-difference self-check found a trustworthy mismatch {at} in "
            f"{entry}: analytical {verdict['analytical']:g}, finite-difference "
            f"{verdict['finite_difference']:g}"
        )
    if kind == "nonfinite_entry":
        others = int(verdict["n_nonfinite"]) - 1
        more = (
            f" (and {others} more {'entry' if others == 1 else 'entries'})" if others > 0 else ""
        )
        return (
            f"{entry} is non-finite ({verdict['analytical']:g}) {at} while the RHS is finite{more}"
        )
    if kind == "term_outside_pattern":
        return (
            f"the derivative of {rxn}'s rate law lands in {entry}, which has no slot in "
            "the Jacobian sparsity pattern"
        )
    if kind == "compile_failed":
        target_idx, per_observable = verdict["target_idx"], verdict["per_observable"]
        if per_observable:
            observables = list(core.observable_names)
            in_range = 0 <= target_idx < len(observables)
            target = observables[target_idx] if in_range else f"observable {target_idx}"
        else:
            target = name(target_idx)
        expr = next(
            (
                e
                for r, po, dl in terms
                if r == verdict["rxn_idx"] and po == per_observable
                for i, e in dl
                if i == target_idx
            ),
            None,
        )
        quoted = f", {_short(expr)}," if expr is not None else ""
        said = " ".join(str(verdict["detail"]).split())
        return (
            f"the derivative of {rxn}'s rate law with respect to {target}{quoted} did not "
            f"compile: {said}"
        )
    if kind == "bad_reaction_index":
        return f"a derived term names {rxn}, which the model does not have"
    if kind == "bad_observable_index":
        return (
            f"a derived term of {rxn} names observable {verdict['target_idx']}, which the "
            "model does not have"
        )
    if kind == "baked_volume":
        return (
            f"the per-observable derivative of {rxn} would bake the writable compartment "
            f"size of {name(verdict['row'])} into the Jacobian"
        )
    if kind == "no_sparsity":
        return "the model has no Jacobian sparsity pattern to attach the terms into"
    return f"the C++ attach declined the derived terms ({kind})"


# The fields each of the C++ attach gate's kinds sets on its verdict
# (NetworkModel::set_functional_jacobian in src/model.cpp). Every other field
# holds FunctionalJacobianDecline's placeholder (-1, NaN, 0 or an empty string),
# which is no value: a -1 row read as a species index names the last species.
# per_observable is the one default that is a value: the per-species sites leave
# it False, which is what they are.
_GATE_VERDICT_FIELDS: dict[str, tuple[str, ...]] = {
    "no_sparsity": (),
    "bad_reaction_index": ("rxn_idx",),
    "bad_observable_index": ("rxn_idx", "per_observable", "target_idx"),
    "baked_volume": ("rxn_idx", "per_observable", "row"),
    "compile_failed": ("rxn_idx", "per_observable", "target_idx", "detail"),
    # target_idx on the per-species path's own entry only; -1 on the other two
    "term_outside_pattern": ("rxn_idx", "per_observable", "target_idx", "row", "col"),
    "nonfinite_entry": ("probe", "row", "col", "analytical", "n_nonfinite"),
    "fd_mismatch": ("probe", "row", "col", "analytical", "finite_difference"),
}


def attach_decline_verdict(core) -> dict:
    """The C++ attach gate's last decline on ``core`` as ``{"kind", ...}``: the
    fields its kind sets (:data:`_GATE_VERDICT_FIELDS`), and the species its
    ``row`` and ``col`` index (issue #538). ``{"kind": "gate_unrecorded"}`` where
    it recorded none.
    """
    verdict = core.last_functional_jacobian_decline()
    if verdict is None:
        return {"kind": "gate_unrecorded"}
    v = dict(verdict)
    kind = str(v["kind"])
    out: dict = {"kind": kind, **{k: v[k] for k in _GATE_VERDICT_FIELDS.get(kind, ())}}
    if out.get("target_idx") == -1 and kind == "term_outside_pattern":
        del out["target_idx"]
    species = list(core.species_names)
    for key in ("row", "col"):
        if 0 <= out.get(key, -1) < len(species):
            out[f"{key}_species"] = species[out[key]]
    return out


def attach_functional_jacobian(core) -> bool:
    """Differentiate every Functional rate law of a freshly-built model and
    attach the analytical Jacobian terms.

    Reads the model's functional context, runs the symbolic core, and writes the
    derivative expressions back via ``core.set_functional_jacobian``. Returns
    ``True`` if the analytical Jacobian was populated, ``False`` if anything fell
    back (the model then keeps the finite-difference Jacobian — no error). Never
    raises: a model that cannot be differentiated simply runs as before.

    This is the single uniform entry point for both loaders — ``Model.from_sbml``
    and ``Model.from_net`` call it after construction. It runs once at load time;
    the integration loop never touches Python.
    """
    # ON by default (GH #76). Validated across the full BioModels SBML corpus
    # (1597 models): every attached analytical Jacobian matches the engine's own
    # RHS derivative — zero wrong attaches — and the in-C++ FD self-validation
    # gate (NetworkModel::set_functional_jacobian, reliability-gated two-step
    # finite differences + a non-finite-entry guard) provably bails to the
    # finite-difference Jacobian for the cases the symbolic core cannot handle
    # exactly (singular-at-init derivatives, residual inlining divergences). So
    # the analytical path is a strict speedup where it attaches and byte-identical
    # to before where it does not. All-Elementary models are unaffected (there are
    # no Functional reactions to differentiate; this returns early below).
    #
    # Escape hatch: set BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0 to force the
    # finite-difference Jacobian on every model (e.g. to A/B the feature).
    _reset_decline()
    if os.environ.get("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC") == "0":
        _declined("disabled by BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0", kind="disabled")
        return False

    # GH #151: no hard SymPy gate here. Each rate law is tried on the native
    # saturable path first (no SymPy); SymPy is imported lazily only for the
    # genuine fallback (``differentiate_rate_law`` self-guards on ImportError).
    # So a model whose Functional rate laws are entirely within the saturable
    # family attaches a complete analytical Jacobian with zero SymPy invocations
    # — even with SymPy uninstalled.

    try:
        ctx = core.functional_jacobian_context()
    except Exception as exc:
        _declined(
            f"the model could not provide its functional-Jacobian context: {exc}",
            kind="no_context",
        )
        return False
    rxns = ctx.get("functional_reactions") or []
    if not rxns:
        return False  # no Functional reactions — Elementary path already handled

    # A rate_of__X a law reads is X's own rate law, differentiated through
    # (issue #1124, item 7). Only a model whose functions read a rate pays for
    # the reaction list.
    rate_laws: dict[str, str] = {}
    if any(_RATEOF_PREFIX in body for body in ctx["function_map"].values()):
        try:
            rate_laws = rateof_rate_laws(core.codegen_data())
        except Exception as exc:  # the attach never raises; the laws then decline
            logger.debug("analytical Jacobian: no rate laws for rateOf (%s)", exc)
    func_map = {**rate_laws, **dict(ctx["function_map"])}
    obs_groups = {name: [(int(si), float(f)) for si, f in grp] for name, grp in ctx["observables"]}
    obs_idx = {name: i for i, (name, _grp) in enumerate(ctx["observables"])}
    species_meta = {i: (bool(av), float(vf)) for i, (av, vf) in enumerate(ctx["species_meta"])}
    # (#170 stage 2) The compartment-size parameter each amount factor IS, for the
    # species whose volume is writable — carried as a symbol instead of folded, so a
    # volume written after this derivation still moves J (and with it the J*yS half
    # of the sensitivity RHS). Empty for every model with no writable compartment
    # size, which keeps their ExprTk derivative text unchanged.
    species_volume_sym = {i: n for i, n in enumerate(ctx.get("species_volume_param") or ()) if n}
    constants = set(ctx["constant_names"])
    finite_names = finite_parameter_names(core, constants)
    obs_names = set(obs_groups)

    # GH #95: bound the build-time symbolic derivation. A model that derives under
    # budget keeps the analytical Jacobian; one that exceeds it falls back to the
    # finite-difference Jacobian rather than hanging the load. GH #187: the budget
    # scales with species count and goes unbounded once an FD Jacobian is no longer
    # a viable fallback, so a genome-scale model is never silently dropped to an
    # intractable FD solve.
    n_species = len(species_meta)
    budget = _derivation_budget_s(n_species=n_species)
    start = _derivation_clock()
    deadline = (start + budget) if budget is not None else None

    # Issue #1255: a rate law that writes out past the inlining limit and does not
    # collect has a derivative as long, and the budget above cannot stop it in
    # time: it is asked only before each sp.diff, and most of the cost is writing
    # the text out and walking and printing the derivative. The length costs
    # nothing to predict, so the bet is declined from it before any law is derived
    # or written out. Only under a finite budget: an unbounded one (GH #187's
    # genome scale, or BNGSIM_JAC_DERIV_BUDGET_S=inf) asks for the analytical
    # Jacobian at any cost. And only here, not in differentiate_rate_law: the
    # sensitivity RHS derives J*yS through the same primitives, and there the
    # derivative is what keeps the gradient right, not a cost to weigh against FD.
    if deadline is not None:
        for rate_expr in dict.fromkeys(rxn["rate_expr"] for rxn in rxns):
            written_out = _written_out_length(rate_expr, func_map)
            if not written_out:
                continue
            reason = (
                f"rate law {_short(rate_expr)} is {written_out:,} characters written out "
                f"with its functions (past {_INLINE_TEXT_LIMIT:,}), which do not collect "
                "shorter: its derivative would be as long (set "
                "BNGSIM_JAC_DERIV_BUDGET_S=inf to derive it anyway)"
            )
            if n_species >= _FD_COSTLY_SPECIES:
                # GH #187 option 3, as for the budget below: FD is costly at this size.
                _notices.log(
                    logger,
                    "jacobian.difference_quotient",
                    "analytical Jacobian: %s; the model runs on the finite-difference "
                    "Jacobian, which needs ~%d RHS evaluations per Newton step.",
                    reason,
                    n_species,
                )
            _declined(reason, kind="written_out", log=n_species < _FD_COSTLY_SPECIES)
            return False

    all_terms = []
    processed = 0
    # Issue #532: what a rate law derives to depends on its text and on inputs that
    # are fixed for this whole attach — the function map, the observable groups,
    # the species metadata, the constants, the writable volumes, the names read
    # as finite (issue #1514) — and never on
    # which reaction carries it: the reaction's own stoichiometry is applied by
    # the C++ scatter, not here. So the terms of a rate law shared by several
    # reactions are derived once and handed to each of them. Sharing is common:
    # a .net function drives every reaction its rule generated, and the SBML
    # loader emits a reaction with non-integer stoichiometry as one reaction per
    # species, each carrying the whole kinetic law. The five Smallbone 2013 linlog
    # BioModels (BIOMD0000000469–473) have a biomass reaction, r_2584, with 65
    # reactants and 3 products; its 5,413-character law was derived once for each
    # of its 68 per-species reactions, which was 92% of a 29 s derivation that ran
    # into the 20 s budget, so the models attached or declined by machine load.
    # Keyed by path as well as text, because the per-species and per-observable
    # terms of one text differ. Only a derivation that succeeded is kept: a
    # decline ends the attach below.
    derived: dict[tuple[bool, str], list] = {}
    try:
        for rxn in rxns:
            if _check_deadline(deadline):
                # Between-reaction check: catches the accumulating cost of many
                # moderately-priced reactions (the per-observable check inside
                # differentiate_rate_law catches a single expensive rate law).
                raise _DerivationBudgetExceeded
            rate_expr = rxn["rate_expr"]
            # The mass-action species factor (∏ reactant conc) only contributes a
            # product-rule term when it is non-trivial. apply_species_factor with no
            # reactants (rate-rule reactions, SBML kinetic laws) has ∏ = 1, so the
            # rate is just func·stat ⇒ the per-species path applies. Only a true
            # non-empty species factor (.net Functional) needs per-observable +
            # the product rule.
            has_species_factor = rxn["apply_species_factor"] and len(rxn["reactant_idx0"]) > 0
            key = (has_species_factor, rate_expr)
            terms = derived.get(key)
            if terms is None:
                if has_species_factor:
                    # .net per-observable path: emit ∂func/∂obs_k; the C++ callback
                    # scatters through the observable group and applies the
                    # mass-action species-factor product rule.
                    terms = build_per_observable_terms(
                        rate_expr, func_map, obs_names, constants, deadline, finite_names
                    )
                else:
                    # SBML per-species path.
                    terms = build_per_species_terms(
                        rate_expr,
                        func_map,
                        obs_groups,
                        species_meta,
                        constants,
                        deadline,
                        species_volume_sym,
                        finite_names,
                    )
                if terms is None:
                    logger.debug("analytical Jacobian: reaction %d declined", rxn["rxn_idx"])
                    return False
                derived[key] = terms
            if has_species_factor:
                keyed = [(obs_idx[name], expr) for name, expr in terms]
                all_terms.append((rxn["rxn_idx"], True, keyed))
            else:
                all_terms.append((rxn["rxn_idx"], False, [(int(j), expr) for j, expr in terms]))
            processed += 1
        logger.debug(
            "analytical Jacobian: %d functional reactions, %d distinct rate laws derived",
            len(rxns),
            len(derived),
        )
    except _DerivationBudgetExceeded:
        elapsed = _derivation_clock() - start
        if n_species >= _FD_COSTLY_SPECIES:
            # GH #187 option 3: on a large model the FD fallback is costly (it needs
            # ~n_species RHS evals per Newton setup) and may not converge at all, so
            # make the degradation loud and name the exact workaround. This only
            # fires when the budget was forced finite below the model's needs — the
            # size-scaled default goes unbounded at _FD_NONVIABLE_SPECIES precisely
            # to avoid reaching here on a genome-scale model.
            _notices.log(
                logger,
                "jacobian.difference_quotient",
                "analytical Jacobian: build-time derivation exceeded the %.1fs "
                "budget after %d/%d functional reactions (%.1fs elapsed) on a large "
                "model (%d species); falling back to the finite-difference Jacobian, "
                "which needs ~%d RHS evaluations per Newton step and may be extremely "
                "slow or fail to converge at this scale. Set "
                "BNGSIM_JAC_DERIV_BUDGET_S=inf to keep the analytical Jacobian.",
                budget,
                processed,
                len(rxns),
                elapsed,
                n_species,
                n_species,
            )
        else:
            logger.info(
                "analytical Jacobian: build-time derivation exceeded the %.1fs "
                "budget after %d/%d functional reactions (%.1fs elapsed); using the "
                "finite-difference Jacobian instead. Set BNGSIM_JAC_DERIV_BUDGET_S to "
                "raise or disable the budget.",
                budget,
                processed,
                len(rxns),
                elapsed,
            )
        _declined(
            f"the build-time derivation exceeded its {budget:.1f}s budget after "
            f"{processed}/{len(rxns)} functional reactions",
            kind="budget",
            log=False,  # the warning / info line above already said so
        )
        return False

    try:
        attached = bool(core.set_functional_jacobian(all_terms))
    except Exception as exc:
        _declined(f"the C++ attach raised {type(exc).__name__}: {exc}", kind="attach_raised")
        return False
    if not attached:
        # Issues #506/#511/#534: the C++ attach declines for a trustworthy
        # analytical↔FD mismatch at a probe state, an analytical entry that is
        # non-finite where the RHS is finite, a derivative term outside the
        # sparsity pattern, or a term that did not compile — and records which,
        # so the status names the entry instead of pointing at BNGSIM_JAC_DEBUG=1.
        verdict = attach_decline_verdict(core)
        _declined(
            attach_decline_reason(core, all_terms), kind=verdict.pop("kind"), verdict=verdict
        )
    return attached
