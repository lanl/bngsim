#!/usr/bin/env python3
"""Run the amici_parity FORWARD-SENSITIVITY sweep (bngsim vs AMICI) -> a ``_core`` report.

The sensitivity sibling of ``amici_run.py``. That job compares state trajectories
``x(t)``; this one compares the forward-sensitivity tensor ``dx_i(t)/dp_j`` that
both engines get from a coupled CVODES extended-ODE solve, and times the warm
per-solve cost of producing it. Same corpus, same ``_core.differ`` oracle, same
verdict taxonomy, same report shape — only the quantity under test changes.

    both ran, tensors within tolerance .......... PASS
    both ran, metric over tolerance / non-finite  DIFF
    both ran, species/time grids disjoint ....... DIFF (loud, value=inf)
    no shared differentiable parameter ........... BAD_TEST (nothing to compare)
    no column 20x over its floor, tensor agrees .. BAD_TEST (nothing resolved)
    bngsim DECLARED it cannot differentiate ..... UNSUPPORTED (clean refusal; non-scoring)
    bngsim raised, AMICI ran .................... EXCEPTION (actionable bngsim bug)
    bngsim ran, AMICI raised .................... REFERENCE_FAILED (no oracle; non-scoring)
    both raised .................................. BAD_TEST (no signal; non-scoring)
    wall-clock cap exceeded ...................... TIMEOUT

Two of those verdicts can also be reached by an AUTHORED disposition rather than
by the engines (issue #380, ``amici_dispositions.py``): a DIFF attributed with
third-oracle evidence to a defect in AMICI's own answer becomes REFERENCE_FAILED
with ``reference_refusal=invalid_result``, and a DIFF that is an artifact of
comparing at a cell no oracle can resolve becomes PASS. Both record their reason
on the row, apply only while the row is genuinely a DIFF, and are flagged STALE
the moment it agrees on its own. (A third kind, for a model with no solution over
the horizon, turns a PASS or a DIFF into BAD_TEST; issue #1542 authored it for
one ODE row and none for this sweep.)

UNSUPPORTED is the forward-sensitivity peer of rr_parity's ``SsaValidationError``
row: bngsim inspected the model, found a construct whose derivative it cannot
produce (a non-differentiable event crossing time, a rate law codegen cannot
differentiate to closed form) and declined rather than return wrong numbers. It
is recognized BY TYPE — ``bngsim.SensitivityUnsupportedError`` — never by message
text, so rewording a refusal cannot silently sink it back into EXCEPTION.

One job per (model, sensitivity method). Both engines are pinned to the SAME
CVODES corrector method within a job — ``staggered`` (CVODES'/bngsim's default)
and ``simultaneous`` (AMICI's compiled-in default) — so a timing pair isolates the
engine difference, and running both separates the engine effect from the method
effect. The AMICI compile is shared across the two methods via the on-disk cache:
the first job for a model pays it, the second is load-only.

Cost warning: the sensitivity build emits the ``dxdotdp`` / sensitivity-RHS C++ on
top of the pure-ODE body, so cold compiles are materially heavier than
``amici_run.py``'s, and the solve integrates ``n_species*(Np+1)`` states instead
of ``n_species``. Its cache (``amici_sens_cache/``) is separate from the ODE one
and shares nothing with it. Expect the first full-corpus pass to be long; re-runs
are load-only and resumable (kill/rerun skips what is already built).

STATE PARITY IS CHECKED TOO, and separately: a sensitivity comparison is
meaningless if the two engines are not on the same trajectory. The state verdict
is reported in its own field rather than folded into the headline metric, so a
sensitivity DIFF on a model whose states already disagree is never mistaken for a
sensitivity-specific bug.

TIME — both engines integrate from the job's SED-ML ``initial_time`` and are
compared on ``n_points`` over ``[initial_time, t_end]``, as ``amici_run.py``,
rr_parity (GH #19) and copasi_parity (issue #1550) do. ``t_start`` (the
outputStartTime) is later than it on 19 jobs (issue #1564).

A sample on a strict time trigger's onset, the c of ``time > c``, is not judged
(issue #1571), for the state or the sensitivities, as ``amici_run.py`` does not
judge it (#1557). The trigger is false at c, so bngsim reports the state before
the event there; AMICI reads ``>`` as ``>=`` and reports the state after it.
``_amici_sens.amici_sens`` records those samples with AMICI's side, so a replay
from the reference archive leaves out the same ones, and ``_compare`` names them
in the row's comment with the failing cells on them.

Usage:
    cd bngsim && .venv/bin/python parity_checks/amici_parity/amici_sens_run.py --workers 4
    # full corpus (the reportable run)
    .venv/bin/python parity_checks/amici_parity/amici_sens_run.py \\
        --manifest parity_checks/rr_parity/ode_jobs.json --workers 4 --timeout 900

Output: runs/report_sens.json (a _core report; runs/ is gitignored).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RR_PARITY = HERE.parent / "rr_parity"  # the SBML corpus + the full ODE manifest
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import _amici_sens as asens  # noqa: E402
import amici_dispositions  # noqa: E402
from _core import (  # noqa: E402
    FAILING,
    JobResult,
    Outcome,
    capture_exception,
    differ,
    read_manifest,
    tally,
    versions,
    write_report,
)
from _core.switches import add_switches_arg  # noqa: E402
from _core.versions import git_rev  # noqa: E402

LOCAL_JOBS = HERE / "amici_ode_jobs.json"
RR_ODE_JOBS = RR_PARITY / "ode_jobs.json"
# Higher than the ODE job's 180s: the sensitivity build is a bigger compile and the
# coupled solve carries (Np+1)x the states.
DEFAULT_SENS_TIMEOUT = 600.0


SENS_REGIME = "sens"


def _job_tol(job) -> dict | None:
    """The engine-agnostic ``tol`` override (ill-conditioned IVP), or None. As in
    ``amici_run.py``, the RoadRunner-calibrated overrides are NOT applied here —
    an AMICI-calibrated disposition lives in ``amici_dispositions.py`` instead."""
    for o in job.overrides:
        if o.field == "tol":
            return {"rtol": float(o.value["rtol"]), "atol": float(o.value["atol"])}
    return None


DEFAULT_RTOL = asens.DEFAULT_RTOL
DEFAULT_ATOL = asens.DEFAULT_ATOL


def _compare(
    bn, am, param_values=None, atol=None, param_ids=None, onsets=(), n_instants: int = 0
) -> dict:
    """Compare one (state, sensitivity) pair. Returns a result-fragment dict.

    ``bn``/``am`` are ``(t, x, sx, species_names)``. The parameter axis needs no
    alignment — both engines were handed the identical shared id list in the
    identical order — but the species axis does, since neither engine's column
    order is assumed (and AMICI's state set can be a subset).

    ``param_values`` / ``atol`` enable the solver-resolution noise floor (see
    ``_amici_sens.sensitivity_noise_mask``): a sensitivity that is identically
    zero makes the relative metric saturate at 1.0 against the other engine's
    integration noise, which nothing scale-relative can forgive. With them,
    each parameter column is judged on its own scale (issue #1261), the tensor
    as a whole is judged as before, and the row passes only if both do.
    ``param_ids`` names the columns the row reports as not judged or failing.

    ``onsets`` are the job-grid times on the c of a strict ``time > c``
    trigger (``strict_onset_samples`` from ``_amici_sens.amici_sens``). Their
    rows are not judged (issue #1571), as ``amici_run._compare_ode`` does not
    judge them (#1557): AMICI reports the state and its sensitivities there
    after the event, bngsim before it. Every verdict, tally and witness on the
    row is over the other samples. What leaving them out changed is read off
    every sample, with those rows forgiven through ``differ``'s
    ``forgive_mask``: ``rescued``, the failing cells on them, for the state and
    for the judged sensitivity columns, and ``DECISIVE`` where every sample
    gives a DIFF and the judged ones do not. A row with a cell finite on one
    side only is judged anyway. With no onsets the comparison is the one it
    always was.

    ``n_instants``, the output times AMICI was given at its event instants
    (issue #1571, as #1542 for the ODE job), is named in the comment ('AMICI
    through N event instants').
    """
    bn_t, bn_x, bn_sx, bn_names = bn
    am_t, am_x, am_sx, am_names = am
    instants = f"; AMICI through {n_instants} event instants" if n_instants else ""

    if bn_t.shape != am_t.shape or not np.allclose(bn_t, am_t, rtol=0, atol=1e-9):
        return {
            "status": "diff",
            "value": float("inf"),
            "comment": f"time grid mismatch (bn n={bn_t.shape}, amici n={am_t.shape}){instants}",
        }
    align = asens.align_common(bn_names, am_names)
    if align is None:
        return {
            "status": "diff",
            "value": float("inf"),
            "comment": f"disjoint species sets: bn={bn_names[:4]} amici={am_names[:4]}{instants}",
        }
    bn_idx, am_idx, common = align
    x_pair = (bn_x[:, bn_idx], am_x[:, am_idx])
    sx_pair = (bn_sx[:, bn_idx, :], am_sx[:, am_idx, :])
    judge = dict(n_common=len(common), param_values=param_values, atol=atol, param_ids=param_ids)

    rows = asens.onset_rows(am_t, onsets, x_pair, sx_pair)
    if not rows:
        out = _judge(*x_pair, *sx_pair, **judge)
        out["comment"] += instants
        return out
    keep = np.ones(len(am_t), dtype=bool)
    keep[rows] = False
    out = _judge(*(a[keep] for a in (*x_pair, *sx_pair)), **judge)
    out["comment"] += instants

    # The audit, over every sample. `whole` is the row as it was before #1571.
    whole = _judge(*x_pair, *sx_pair, **judge)
    on_rows = np.zeros(len(am_t), dtype=bool)
    on_rows[rows] = True
    x_mask = np.broadcast_to(on_rows[:, None], x_pair[0].shape).copy()
    state_rescued = differ.deterministic_verdict(*x_pair, forgive_mask=x_mask)["n_forgive_rescued"]
    sx_rescued = _onset_rescued_cells(*sx_pair, on_rows, param_values, atol)
    note = sens_onset_note(
        [float(am_t[i]) for i in rows],
        state_rescued,
        out["state_passed"] and not whole["state_passed"],
        sx_rescued,
        out["status"] == "pass" and whole["status"] == "diff",
    )
    out["comment"] += " | " + note
    return out


def _onset_rescued_cells(bn_sx, am_sx, on_rows, param_values, atol) -> int:
    """The failing sensitivity cells on the ``on_rows`` samples, over every
    sample, in the columns the verdict judges: those the rows' forgiveness, and
    not the solver-resolution floor, cleared."""
    mask = np.broadcast_to(on_rows[:, None, None], bn_sx.shape).copy()
    if param_values is None or atol is None:
        base = asens.sens_verdict(bn_sx, am_sx)
        masked = asens.sens_verdict(bn_sx, am_sx, forgive_mask=mask)
        return int(masked["n_noise_rescued"] - base["n_noise_rescued"])
    judged = asens.judged_columns(bn_sx, am_sx, param_values, atol)
    base = asens.column_verdicts(bn_sx, am_sx, param_values, atol, judged)
    masked = asens.column_verdicts(bn_sx, am_sx, param_values, atol, judged, forgive_mask=mask)
    return int(sum(masked[j]["n_noise_rescued"] - base[j]["n_noise_rescued"] for j in judged))


def sens_onset_note(
    times: list[float], state_rescued: int, state_decisive: bool, sx_rescued: int, decisive: bool
) -> str:
    """The comment part for the samples ``_compare`` left unjudged: their times,
    the failing cells on them for the state and for the sensitivities, and
    ``DECISIVE`` where judging them would have made that verdict a DIFF."""
    at = ", ".join(f"{t:g}" for t in times)
    return (
        f"{asens.ONSET_NOTE_PREFIX} {at} (state rescued {state_rescued}"
        f"{' DECISIVE' if state_decisive else ''}; sensitivities rescued {sx_rescued}"
        f"{' DECISIVE' if decisive else ''}; GH #1571)"
    )


def _judge(bn_x, am_x, bn_used, am_used, *, n_common, param_values, atol, param_ids) -> dict:
    """``_compare``'s verdict on aligned arrays: the states ``(n_t, n_sp)`` and
    the sensitivities ``(n_t, n_sp, n_p)``, both in the common species order."""
    # State parity first — it qualifies the sensitivity verdict below.
    sv = differ.deterministic_verdict(bn_x, am_x)

    # Sensitivity parity: the headline, judged a parameter column at a time
    # (issue #1261). On the tensor as a whole, differ counted a column only past
    # 1e-3 of the largest one's peak: 2,702 of 4,272 columns here could be
    # zeroed, negated or multiplied by 1000 and still read PASS.
    n_p = bn_used.shape[2]
    # None where no column was assessed alone, as n_columns_judged.
    not_judged = columns_diff = None
    whole = None
    if param_values is None or atol is None:
        # No floor to judge a column against: the tensor-wide verdict, as
        # sens_verdict itself does without them.
        v = asens.sens_verdict(bn_used, am_used)
        verdicts = {None: v}
    else:
        judged = asens.judged_columns(bn_used, am_used, param_values, atol)
        verdicts = asens.column_verdicts(bn_used, am_used, param_values, atol, judged)
        # The tensor-wide verdict too, the one before #1261, and the row needs
        # both. A column under JUDGE_FACTOR of its floor is not judged alone,
        # since a PASS on it would establish little, but zeroed or negated it is
        # still past the floor, and the tensor's verdict sees that wherever the
        # column is past 1e-3 of the tensor's peak. Without it such a column
        # read PASS (and a model whose every column is that small, BAD_TEST)
        # where it had read DIFF.
        whole = asens.sens_verdict(bn_used, am_used, param_values=param_values, atol=atol)
        names = list(param_ids) if param_ids is not None else list(range(n_p))
        not_judged = [names[j] for j in range(n_p) if j not in verdicts]
        columns_diff = [names[j] for j, cv in verdicts.items() if not cv["passed"]]
        if not whole["passed"]:
            # The columns left out that the tensor's DIFF lies in: each one past
            # its floor somewhere that is still a DIFF with every other column
            # of bngsim's set to AMICI's. Set, not forgiven: differ never
            # forgives a one-sided NaN, so one in another column would name
            # every column here. Under differ's present gates every DIFF the
            # tensor finds is in a column named here or above (a left-out
            # column's error past its floor is past 5% of its peak, so hard),
            # but the row requires the tensor's verdict itself, not that.
            past = ~asens.sensitivity_noise_mask(bn_used, am_used, param_values, atol)
            for j in range(n_p):
                if j in verdicts or not past[..., j].any():
                    continue
                only_j = am_used.copy()
                only_j[..., j] = bn_used[..., j]
                # AMICI's inf, copied, is inf - inf = NaN on both sides: a match.
                with np.errstate(invalid="ignore"):
                    alone = asens.sens_verdict(
                        only_j, am_used, param_values=param_values, atol=atol
                    )
                if not alone["passed"]:
                    columns_diff.append(names[j])
        passed = bool(verdicts) and whole["passed"] and not columns_diff
        v = {
            "passed": passed,
            "max_rel": max([whole["max_rel"], *(cv["max_rel"] for cv in verdicts.values())]),
            # Whether the floor made this row a PASS: in either verdict.
            "noise_decisive": passed
            and (whole["noise_decisive"] or any(cv["noise_decisive"] for cv in verdicts.values())),
            # How much of the tensor is under solver resolution is a statement
            # about the data (#316), so it is the whole tensor's, as before.
            "n_below_noise_floor": int(whole["n_below_noise_floor"]),
        }
        # The tallies are the judged columns'; the comment gives the whole
        # tensor's beside them where they decide anything.
        for k in (
            "n_fail",
            "n_cells",
            "n_hard_fail",
            "n_soft_fail",
            "budget_forgiven",
            "n_noise_rescued",
        ):
            v[k] = sum(int(cv[k]) for cv in verdicts.values())
        # The whole tensor's own, so a PASS the floor decided there alone
        # (noise_decisive with n_noise_rescued 0) shows in the fields too.
        v["n_noise_rescued_whole"] = int(whole["n_noise_rescued"])

    # Degeneracy witnesses (issue #328). A job can be reported PASS when the
    # WHOLE sensitivity tensor lies below the magnitude either solver can
    # resolve: nothing was meaningfully compared, but the row is indistinguishable
    # from a real pass. differ's significance gate cannot catch it — that gate is
    # relative to the file-wide peak, and when everything is tiny there is no
    # larger peak to be judged against.
    #
    # These make the census computable from the report instead of from a corpus
    # re-run. Note the OBVIOUS proxy does not work: n_below_noise_floor/n_cells
    # hits 100% for excellent agreement too, because the mask keys on |bn-am|,
    # not on magnitude — MODEL7909395757 has 3636/3636 cells inside the floor at
    # max|sx| = 0.6. Magnitude has to be recorded directly, and PER COLUMN: a
    # single tiny-valued parameter would otherwise inflate a global floor and
    # mark a live model degenerate (see sens_resolution_floors).
    sx_peak = float(np.nanmax(np.abs(bn_used))) if bn_used.size else 0.0
    state_span = float(np.nanmax(np.nanmax(bn_x, axis=0) - np.nanmin(bn_x, axis=0)))
    n_resolvable = asens.resolvable_param_columns(bn_used, param_values, atol)

    # Issue #316 — the comment reports what the floor RESCUED, not how much of
    # the tensor sits inside it. The old "noise N" was the latter under a name
    # that read as the former, so a row could say "noise 4820" while the floor
    # had changed nothing about the verdict.
    if whole is None:
        judged_txt, decisive = "", v["noise_decisive"]
    else:
        judged_txt = f"{len(verdicts)}/{n_p} columns judged: "
        decisive = passed and any(cv["noise_decisive"] for cv in verdicts.values())
    comment = (
        f"{n_common} sp x {n_p} par; {judged_txt}fail {v['n_fail']}/{v['n_cells']} "
        f"(hard {v['n_hard_fail']}, soft {v['n_soft_fail']}, "
        f"forgiven {v['budget_forgiven']}, noise-rescued {v['n_noise_rescued']}"
        f"{' DECISIVE' if decisive else ''}); "
        f"state {'ok' if sv['passed'] else 'DIFF'}"
    )
    if whole is not None and (not whole["passed"] or (passed and whole["noise_decisive"])):
        comment += (
            f"; whole tensor {'ok' if whole['passed'] else 'DIFF'}: "
            f"fail {whole['n_fail']}/{whole['n_cells']} (hard {whole['n_hard_fail']}, "
            f"noise-rescued {whole['n_noise_rescued']}"
            f"{' DECISIVE' if passed and whole['noise_decisive'] else ''})"
        )
    if n_resolvable == 0:
        comment += "; DEGENERATE: no parameter column resolvable"
    if columns_diff:
        comment += f"; DIFF in {columns_diff[:6]}"
    status = "pass" if v["passed"] else "diff"
    extra = {}
    if whole is not None and whole["passed"] and not verdicts:
        status = "bad_test"
        why = (
            "no parameter column carries a sensitivity "
            f"{asens.JUDGE_FACTOR:g}x over its atol/|p| floor: the comparison would "
            "establish nothing"
        )
        comment = f"{why}; {comment}"
        # A key of its own, as the no-shared-parameter BAD_TEST has (#324).
        extra = {"exception": why, "exception_class": "columns:none-judged"}
    return {
        "status": status,
        "value": v["max_rel"],
        "comment": comment,
        **extra,
        # issue #1261 — the columns the verdict could not judge, by name, and
        # the ones it failed.
        "n_columns_judged": None if None in verdicts else len(verdicts),
        "columns_not_judged": not_judged,
        "columns_diff": columns_diff,
        "state_passed": bool(sv["passed"]),
        "state_max_rel": float(sv["max_rel"]),
        "n_common_species": n_common,
        "n_params": int(n_p),
        # issue #316 — three numbers, because the audit question needs three.
        # How much of the tensor is under solver resolution (data); how much of
        # the verdict rested on the floor (verdict); and whether the floor was
        # what made this row a PASS (decision).
        "n_below_noise_floor": int(v["n_below_noise_floor"]),
        "n_noise_rescued": int(v["n_noise_rescued"]),
        # issue #1261 — with the columns judged alone, n_noise_rescued is
        # theirs and this the whole tensor's; noise_decisive is either's.
        "n_noise_rescued_whole": v.get("n_noise_rescued_whole"),
        "noise_decisive": bool(v["noise_decisive"]),
        # issue #328 — the two numbers a vacuous-pass census needs.
        "max_abs_sx": sx_peak,
        "n_resolvable_params": n_resolvable,
        "state_span": state_span,
    }


def make_specs(
    jobs,
    methods: list[str],
    *,
    rtol: float,
    atol: float,
    timeout: float | None,
    param_cap: int,
    param_budget: int,
    config_env: dict,
    max_steps: int = asens.DEFAULT_SENS_MAX_STEPS,
) -> tuple[list[dict], int]:
    """Expand the manifest jobs into worker specs. ``(specs, n_tol_overridden)``.

    The iteration order is **method-major** — every model under method A, then
    every model under method B — and that is load-bearing, not cosmetic. Both
    methods of a model deliberately share one compiled AMICI extension (the
    compile is the dominant cost and the corrector method is a solver setting, not
    a codegen one). Emitting a model's two methods adjacent would put them in
    flight simultaneously under any worker count > 1, so several workers would
    race to build the same cache key; the build commits by atomic rename so the
    result is still *correct*, but every loser throws away a full C++ compile.
    Method-major puts the first pass ahead of the second, but does not by itself
    keep them apart: a model whose compile outlasts the short jobs dispatched
    after it (BIOMD0000000457's, 150-220 s) was still building when its second
    method started, which compiled it again alongside (issue #1386). So each
    later method's spec waits on its first method's (:func:`first_method_key`,
    the ``depends_on`` given :func:`schedule`), which starts it only once that
    one has finished.

    ``max_steps`` rides on the spec rather than being read from a module constant
    inside the worker, so the number a row was solved under is a property of the
    job the report can carry — and so a test can pin that both engines got the
    same one (issue #339).

    Extracted from ``main()`` so this ordering property is directly testable
    without running a sweep.
    """
    specs: list[dict] = []
    n_tol_ov = 0
    for meth in methods:
        for j in jobs:
            params = dict(j.params)
            tol_ov = _job_tol(j)
            if tol_ov:
                params["rtol"], params["atol"] = tol_ov["rtol"], tol_ov["atol"]
                if meth == methods[0]:  # count each model once, not once per method
                    n_tol_ov += 1
            else:
                params["rtol"], params["atol"] = rtol, atol
            cap = timeout if timeout is not None else DEFAULT_SENS_TIMEOUT
            specs.append(
                {
                    "key": f"{j.model_id}:sens:{meth}",
                    "model_id": j.model_id,
                    "method": f"sens/{meth}",
                    "sens_method": meth,
                    "metric": "max_rel_err",
                    "tol": differ.REL_TOL,
                    "xml": str(asens.model_path(RR_PARITY, j)),
                    "params": params,
                    "cap": float(cap),
                    "param_cap": int(param_cap),
                    "param_budget": int(param_budget),
                    "max_steps": int(max_steps),
                    "config_env": dict(config_env),
                }
            )
    return specs, n_tol_ov


def _with_archive(specs: list[dict], args) -> list[dict]:
    """Issue #805: point every spec at the archive to read or to record."""
    for s in specs:
        s["reference_archive"] = args.reference_archive or None
        s["write_reference_archive"] = args.write_reference_archive or None
    return specs


def _classify_failure(
    bn_exc: str,
    am_exc: str,
    bn_unsupported: bool = False,
    bn_cls: str = "",
    am_cls: str = "",
) -> tuple[str, str, str]:
    """Attribute a failed job to an engine. ``(status, exception_text, exception_class)``.

    ``bn_unsupported`` marks a DECLARED bngsim refusal (a
    ``SensitivityUnsupportedError``: the model carries a construct bngsim states
    it cannot differentiate). It wins over every other bucket, including the
    both-raised BAD_TEST: the declaration is a fact about bngsim and this model,
    and stays true whatever AMICI did with it. Both buckets are non-scoring, so
    the choice costs no signal and gains a named one — UNSUPPORTED rows are
    countable as "bngsim's declared sensitivity gap", which BAD_TEST ("nothing
    to compare") is not. The AMICI text is kept in the message either way.

    ``bn_cls`` / ``am_cls`` are the ``CapturedException.cls`` keys for the same
    two raises (issue #324). The class tracks the text exactly — whichever sides
    the text keeps, the class keeps, joined the same way — so a census can group
    on it without re-parsing a capped message. Optional so a caller that has no
    classes still gets the old two thirds of the answer, as ``""``.
    """
    if bn_unsupported:
        if am_exc:
            return "unsupported", f"{bn_exc} || {am_exc}", _join_cls(bn_cls, am_cls)
        return "unsupported", bn_exc, bn_cls
    if bn_exc and am_exc:
        return "bad_test", f"{am_exc} || {bn_exc}", _join_cls(am_cls, bn_cls)
    if am_exc:
        return "reference_failed", am_exc, am_cls
    return "exception", bn_exc, bn_cls


def _join_cls(first: str, second: str) -> str:
    """Join two grouping keys the way their texts are joined, skipping blanks."""
    return " || ".join(c for c in (first, second) if c)


# Shared with amici_run.py — see `_amici_common.is_declared_refusal` for why the
# match is by exception TYPE and never by message text. Kept under this name so
# the module reads the same as before it was hoisted.
_is_declared_refusal = asens.is_declared_refusal


# ─── The reference archive (issue #805) ─────────────────────────────────────
#
# A live run can record, per (model, method) job, AMICI's side: its free
# parameter ids (which define the shared parameter list, so the alignment
# replays without AMICI), the shared list it ran with, and its state and
# sensitivity tensors, or the build or run failure. A later run replays from
# that record with no AMICI. An entry whose inputs no longer match the job (the
# model file's sha256, grid, tolerances, method, step budget, parameter caps),
# or whose shared list differs from the one a replay negotiates, is stale and
# never compared: the row is REFERENCE_FAILED, refusal ``archive_stale``. One
# that cannot be read at all is ``archive_unreadable``, the same row, rather
# than a worker death blamed on bngsim. Both are refused before bngsim's
# sensitivity run. Beside the identity, an entry records AMICI's version
# (``reference_version``) and the harness's git revision; a replayed row
# reports the archived version as the reference's.
# 2: the file name carries a hash of the key, so two keys that sanitize alike
# no longer share a file.
# 3: AMICI's run starts at the SED-ML initial_time, ``t_int`` in the identity
# where ``t_start`` was (issue #1564); it runs through its event instants; and
# its timing records the samples on a strict onset, which a replay leaves
# unjudged as a live run does (#1571).
ARCHIVE_FORMAT = 3


def _archive_file(directory, key: str) -> Path:
    # The readable part is sanitized, so the hash keeps keys such as a/b and a_b apart.
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return Path(directory) / f"{re.sub(r'[^A-Za-z0-9._-]', '_', key)}-{digest}.npz"


def archive_identity(spec: dict) -> dict:
    p = spec["params"]
    return {
        "format": ARCHIVE_FORMAT,
        "model_id": spec["model_id"],
        "method": spec["method"],
        "model_sha256": hashlib.sha256(Path(spec["xml"]).read_bytes()).hexdigest(),
        # Where both runs start and the compared grid begins (issue #1564). The
        # outputStartTime no longer enters either run.
        "t_int": asens.initial_time(p),
        "t_end": float(p["t_end"]),
        "n_points": int(p["n_points"]),
        "rtol": float(p["rtol"]),
        "atol": float(p["atol"]),
        "max_steps": int(spec.get("max_steps", asens.DEFAULT_SENS_MAX_STEPS)),
        # AMICI's run is given output times at its event instants (issue #1571).
        "through_event_instants": True,
        "param_cap": int(spec["param_cap"]),
        "param_budget": int(spec["param_budget"]),
    }


def archive_save(directory, spec: dict, record: dict, am=None) -> Path:
    """Write one job's archived AMICI side (atomically). ``am`` is
    ``(time, x, sx, state_ids)`` where AMICI's sensitivity run returned one."""
    out = _archive_file(directory, spec["key"])
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"meta": np.frombuffer(json.dumps(record).encode(), dtype=np.uint8)}
    if am is not None:
        arrays["time"] = np.asarray(am[0], dtype=float)
        arrays["x"] = np.asarray(am[1], dtype=float)
        arrays["sx"] = np.asarray(am[2], dtype=float)
        arrays["state_ids"] = np.frombuffer(json.dumps(list(am[3])).encode(), dtype=np.uint8)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out)
    return out


def archive_load(directory, spec: dict):
    """``(record, am)``, or ``(None, None)`` with no entry."""
    path = _archive_file(directory, spec["key"])
    if not path.is_file():
        return None, None
    with np.load(path, allow_pickle=False) as z:
        record = json.loads(bytes(z["meta"]).decode())
        am = None
        if "time" in z:
            am = (
                np.array(z["time"]),
                np.array(z["x"]),
                np.array(z["sx"]),
                json.loads(bytes(z["state_ids"]).decode()),
            )
    return record, am


def _stale(res: dict, why: str, kind: str = "archive_stale") -> dict:
    """Stamp a row the archive cannot stand in for (``archive_stale`` or
    ``archive_unreadable``). Never compared."""
    res["status"] = "reference_failed"
    res["exception"] = f"amici (archive): {kind}: {why}"[:400]
    res["exception_class"] = f"amici-archive:{kind.removeprefix('archive_')}"
    res["reference_refusal"] = kind
    return res


def _worker(spec: dict, q) -> None:
    """Run BOTH engines' forward sensitivities for one (model, method) job."""
    replay = spec.get("reference_archive")
    record_to = spec.get("write_reference_archive")
    # A replay from a reference archive needs no AMICI at all (issue #805).
    warmup = asens.measure_warmup(include_amici=not replay)
    if not replay:
        asens.set_amici_quiet()
    for _k, _v in spec.get("config_env", {}).items():
        os.environ[_k] = _v

    p = spec["params"]
    xml = spec["xml"]
    method = spec["sens_method"]
    # Both engines integrate from the SED-ML initialTime and are compared on
    # n_points over [t_int, t_end], as in amici_run, rr_run and copasi_run
    # (GH #19, issue #1564).
    t_int = asens.initial_time(p)
    res = {k: spec[k] for k in ("key", "model_id", "method")}
    res.update(
        {
            "metric": spec["metric"],
            "tol": spec["tol"],
            "value": None,
            "comment": "",
            "exception": "",
            "sens_method": method,
        }
    )

    # --- AMICI build FIRST: its free-parameter ids define the shared list, so the
    # bngsim side cannot even be configured until the reference model exists. A
    # build failure is therefore REFERENCE_FAILED with bngsim untested. ---
    built = None
    am_exc = ""
    am_cls = ""
    am_full = ""
    am_wall = 0.0
    archived, archived_am = (None, None)
    record: dict = {}
    if record_to:
        record = {
            **archive_identity(spec),
            "reference_version": versions.amici_version(),
            "harness_git_rev": git_rev(str(HERE)),
        }
    if replay:
        try:
            archived, archived_am = archive_load(replay, spec)
        except Exception as exc:  # a corrupt or foreign file: the archive's fault
            q.put(_stale(res, f"{type(exc).__name__}: {exc}", kind="archive_unreadable"))
            return
        if archived is None:
            q.put(_stale(res, "no entry for this job"))
            return
        want = archive_identity(spec)
        changed = sorted(k for k in want if archived.get(k) != want[k])
        if changed:
            q.put(_stale(res, f"the job's {', '.join(changed)} changed"))
            return
        res["reference_version"] = archived.get("reference_version")
        if "build_error" in archived:
            res["status"] = "reference_failed"
            res["exception"] = archived["build_error"]["text"]
            res["exception_class"] = archived["build_error"]["cls"]
            res["reference_refusal"] = asens.classify_reference_refusal(
                archived["build_error"]["full"]
            )
            res["timing"] = {"warmup": warmup}
            q.put(res)
            return
        am_ids = list(archived["amici_free_ids"])
    else:
        try:
            t0 = time.perf_counter()
            am_ids, built = asens.amici_free_parameter_ids(xml)
            am_wall = time.perf_counter() - t0
        except Exception as exc:
            cap = capture_exception("amici-build", exc)
            res["status"] = "reference_failed"
            res["exception"] = cap.text
            res["exception_class"] = cap.cls
            # Issue #324 — classify from the FULL message, here, rather than from the
            # capped one in the parent. The keyword that names an AMICI refusal
            # subclass is not guaranteed to sit inside the head budget.
            res["reference_refusal"] = asens.classify_reference_refusal(cap.full)
            res["wall_sec"] = round(time.perf_counter() - t0, 3)
            res["timing"] = {"warmup": warmup}
            if record_to:
                record["build_error"] = {"text": cap.text, "cls": cap.cls, "full": cap.full}
                archive_save(record_to, spec, record)
            q.put(res)
            return
        if record_to:
            record["amici_free_ids"] = list(am_ids)
            # Saved now and again after the run, so a job that stops between
            # (no shared parameter, a bngsim refusal) still replays its ids.
            archive_save(record_to, spec, record)

    # --- Negotiate the shared, capped parameter list. ---
    try:
        import bngsim._sbml_loader as sbml_loader

        _src = Path(xml).read_text() if Path(xml).exists() else xml
        _m = sbml_loader.load_sbml_string(_src)
        # The cap is derived PER MODEL from the coupled-state budget (issue #331):
        # cost scales with n_species*(Np+1), so a flat Np ceiling over-spends on
        # big models and under-samples small ones. n_species is only knowable
        # here, once the model is loaded.
        eff_cap = asens.budget_cap(len(_m.species_names), spec["param_budget"], spec["param_cap"])
        # Issue #329 — a parameter name that is also a FUNCTION name is a slot the
        # engine rewrites from that function's expression before every derivative
        # evaluation (an <assignmentRule> target, in SBML terms), so bngsim refuses
        # the column rather than answering the identically-zero one it used to.
        # Same set the Simulator refuses (`Simulator._function_backed_params`),
        # spelled the same way so the harness cannot ask for a column the library
        # would reject nor drop one it would answer.
        _fn_backed = _m._internal_param_names() & set(_m.function_names)
        # Issues #695, #696 — and a parameter the model was built with as a
        # number (a compartment size, a stoichiometry, a conversion factor or an
        # initial value read it once at load). bngsim refuses its column, which
        # used to come back short of everything that goes through the number.
        _fn_backed |= set(getattr(_m, "frozen_params", ()) or ())
        shared_ids, bn_by_id, n_cand = asens.shared_sensitivity_params(
            list(_m.param_names),
            _m.compartment_size_params,
            am_ids,
            cap=eff_cap,
            bn_function_backed_params=_fn_backed,
        )
        res["param_cap_effective"] = eff_cap
        res["n_species_model"] = len(_m.species_names)
        # Parameter VALUES, in the shared order — the noise floor needs |p_j| to
        # convert the solver's state-space atol into a resolvable magnitude for
        # s_ij = dx_i/dp_j. Read here, while the model is loaded for the name
        # negotiation, rather than reloading the SBML a third time.
        param_values = [float(_m.get_param(bn_by_id[i])) for i in shared_ids]
        del _m
    except Exception as exc:
        # A DECLARED refusal here is almost always UnderSpecifiedModelError: the
        # model reads a symbol it never defines, so the load itself refuses
        # (issue #323). AMICI accepts the same models by defaulting the symbol to
        # 0, which is why this shows up as bngsim-only. It is a documented
        # refusal, not a bug — UNSUPPORTED, not EXCEPTION.
        #
        # This site is issue #324's own reproducer: #323's message enumerates the
        # under-specified parameters BEFORE saying what is wrong with them, so on
        # a model with a long list the head cut kept only names.
        cap = capture_exception("bngsim-params", exc)
        res["status"] = "unsupported" if _is_declared_refusal(exc) else "exception"
        res["exception"] = cap.text
        res["exception_class"] = cap.cls
        res["wall_sec"] = round(am_wall, 3)
        q.put(res)
        return

    if not shared_ids:
        # Nothing differentiable in common — no oracle exists for this model. Not a
        # bngsim bug and not an AMICI refusal, so neither EXCEPTION nor
        # REFERENCE_FAILED would be honest; BAD_TEST is the non-scoring bucket.
        res["status"] = "bad_test"
        res["exception"] = (
            f"no shared differentiable parameter (amici free={len(am_ids)}, "
            f"bngsim-eligible shared={n_cand})"
        )
        # Not a raise, but it is a row a census wants to group, and the counts in
        # the text above make it un-groupable without a key of its own (#324).
        res["exception_class"] = "shared-params:none"
        res["wall_sec"] = round(am_wall, 3)
        res["timing"] = {"warmup": warmup}
        q.put(res)
        return

    # Both are known now, so a row that will never be compared skips bngsim's
    # sensitivity run.
    if replay and archived.get("shared_ids") is None:
        q.put(_stale(res, "the recorded run stopped before AMICI's sensitivities"))
        return
    if replay and archived["shared_ids"] != shared_ids:
        q.put(_stale(res, "the shared parameter list changed"))
        return
    res["n_params"] = len(shared_ids)
    res["n_param_candidates"] = n_cand
    # Issue #339 — read ONCE and handed to both engines below, so no future edit
    # can raise the budget for one and not the other. Recorded on the row for the
    # same reason `n_params` is: a timing number is uninterpretable without it,
    # and a REFERENCE_FAILED row needs to say what budget it failed under.
    max_steps = int(spec.get("max_steps", asens.DEFAULT_SENS_MAX_STEPS))
    res["max_steps"] = max_steps

    # --- bngsim side ---
    bn = None
    bn_exc = ""
    bn_cls = ""
    bn_unsupported = False
    bn_timing = None
    bn_wall = 0.0
    try:
        t0 = time.perf_counter()
        out = asens.bn_sens(
            xml,
            t_int,
            p["t_end"],
            p["n_points"],
            p["rtol"],
            p["atol"],
            [bn_by_id[i] for i in shared_ids],
            method,
            max_steps=max_steps,
            switches=spec.get("switches", "live"),
        )
        bn_wall = time.perf_counter() - t0
        bn, bn_timing = out[:4], out[4]
    except Exception as exc:
        bn_unsupported = _is_declared_refusal(exc)
        cap = capture_exception("bngsim", exc)
        bn_exc, bn_cls = cap.text, cap.cls

    # --- AMICI side (over the model built above, or from the archive) ---
    am = None
    am_timing = None
    if replay:
        am = archived_am
        am_timing = archived.get("timing")
        if am_timing is not None:
            am_timing = {
                **am_timing,
                "replayed_from_archive": True,
                "reference_version": archived.get("reference_version"),
                "recorded_by_harness": archived.get("harness_git_rev"),
            }
        if am is None:
            err = archived.get("run_error") or {}
            am_exc, am_cls, am_full = err.get("text", ""), err.get("cls", ""), err.get("full", "")
    else:
        try:
            t0 = time.perf_counter()
            out = asens.amici_sens(
                built,
                t_int,
                p["t_end"],
                p["n_points"],
                p["rtol"],
                p["atol"],
                shared_ids,
                method,
                max_steps=max_steps,
                sbml=_src,
                through_event_instants=True,
            )
            am_wall += time.perf_counter() - t0
            am, am_timing = out[:4], out[4]
        except Exception as exc:
            cap = capture_exception("amici", exc)
            am_exc, am_cls, am_full = cap.text, cap.cls, cap.full
        if record_to:
            record["shared_ids"] = list(shared_ids)
            record["timing"] = am_timing
            if am is None:
                record["run_error"] = {"text": am_exc, "cls": am_cls, "full": am_full}
            archive_save(record_to, spec, record, am)

    # Where the comparison must not look, not a cost: kept out of the report's
    # timing block (issue #1571). Recorded with AMICI's side above, so a replay
    # reads them from the archive.
    onsets = am_timing.pop("strict_onset_samples", []) if am_timing else []

    res["wall_sec"] = round(bn_wall + am_wall, 3)
    if am is not None:
        res["am_finite"] = bool(np.isfinite(am[2]).all())

    timing = {}
    if bn_timing:
        timing["bngsim"] = bn_timing
    if am_timing:
        timing["amici"] = am_timing
    if warmup:
        timing["warmup"] = warmup
    if timing:
        res["timing"] = timing

    if bn_exc or am_exc:
        res["status"], res["exception"], res["exception_class"] = _classify_failure(
            bn_exc, am_exc, bn_unsupported, bn_cls, am_cls
        )
        if res["status"] == "reference_failed":
            # Issue #324 — the full AMICI text, not the capped one the parent
            # would otherwise re-read out of the row.
            res["reference_refusal"] = asens.classify_reference_refusal(am_full)
        q.put(res)
        return

    try:
        # AMICI's amount species as concentrations, as bngsim reports them, here
        # rather than in amici_sens so an archived reference (AMICI's output as it
        # was) is converted the same as a live run.
        am_x, am_sx, am_names, not_compared, as_amount = asens.amount_states_as_concentrations(
            am[1], am[2], list(am[3]), _src, shared_ids
        )
        am = (am[0], am_x, am_sx, am_names)
        # Over the species compared, as the ODE job's is.
        res["am_finite"] = bool(np.isfinite(am_sx).all())
        empty = asens.ac.nothing_compared(list(bn[3]), am_names, not_compared)
        if empty:
            res["status"], res["exception"] = "bad_test", empty[:400]
            res["exception_class"] = "amount-species:none-sizable"
            res["not_compared"] = list(not_compared)
            q.put(res)
            return
        res.update(
            _compare(
                bn,
                am,
                param_values=param_values,
                atol=p["atol"],
                param_ids=shared_ids,
                onsets=onsets,
                n_instants=(am_timing or {}).get("event_instants", 0),
            )
        )
        if not_compared:
            res["comment"] += (
                "; not compared (amount species, compartment size unknown or sensitized): "
                + ", ".join(not_compared)
            )
            res["not_compared"] = list(not_compared)
        if as_amount:
            res["comment"] += (
                "; compared as amounts (compartment size not a finite positive number): "
                + ", ".join(as_amount)
            )
            res["compared_as_amount"] = list(as_amount)
    except Exception as exc:
        cap = capture_exception("compare", exc)
        res["status"] = "exception"
        res["exception"] = cap.text
        res["exception_class"] = cap.cls
    q.put(res)


_OUTCOME = {
    "pass": Outcome.PASS,
    "diff": Outcome.DIFF,
    "exception": Outcome.EXCEPTION,
    "unsupported": Outcome.UNSUPPORTED,
    "reference_failed": Outcome.REFERENCE_FAILED,
    "bad_test": Outcome.BAD_TEST,
    "timeout": Outcome.TIMEOUT,
    "dead": Outcome.EXCEPTION,
}


def _make_progress(checkpoint_path: Path | None = None):
    def _progress(finished: int, total: int, res: dict) -> None:
        if checkpoint_path is not None:
            try:
                with open(checkpoint_path, "a") as _ck:
                    _ck.write(json.dumps(res, default=str) + "\n")
            except Exception:
                pass
        st = res.get("status", "?")
        tag = {
            "pass": "PASS",
            "diff": "DIFF",
            "exception": "ERR ",
            "unsupported": "UNSUP",
            "reference_failed": "REFFAIL",
            "bad_test": "BADTEST",
            "timeout": "SLOW",
            "dead": "DEAD",
        }.get(st, st)
        extra = ""
        if st in ("pass", "diff") and res.get("value") is not None:
            extra = f" {res['metric']}={res['value']:.3g} (Np={res.get('n_params', '?')})"
        elif st in ("exception", "dead", "unsupported", "reference_failed", "bad_test"):
            extra = f" {(res.get('exception') or 'died')[:64]}"
        elif st == "timeout":
            extra = f" >{res.get('cap')}s"
        print(
            f"  [{finished}/{total}] {tag} {res['model_id']} "
            f"({res.get('sens_method', '?')}){extra}",
            flush=True,
        )

    return _progress


_BNGSIM_CONFIG_ENV_VARS = (
    "BNGSIM_CODEGEN_JIT",
    "BNGSIM_LAPACK_DENSE",
    "BNGSIM_ANALYTICAL_FUNCTIONAL_JAC",
    "BNGSIM_NO_CODEGEN",
)

_CONFIG_COMBOS: dict[str, dict] = {
    "auto": {"env": {}},
    "mir": {"env": {"BNGSIM_CODEGEN_JIT": "mir"}},
    "fd-jac": {"env": {"BNGSIM_ANALYTICAL_FUNCTIONAL_JAC": "0"}},
}


def _bngsim_config_meta(args) -> dict:
    spec = _CONFIG_COMBOS[args.config]
    # What the workers actually see: a knob the caller exported (the nightly's
    # giant-model pass sets BNGSIM_NO_CODEGEN) is inherited by every spawned
    # worker, so it is recorded too; the combo's own values override it, as in
    # the worker. Reporting only the combo made such a run claim "unset".
    env = {k: os.environ.get(k) for k in _BNGSIM_CONFIG_ENV_VARS}
    env.update(spec["env"])
    return {
        "combo": args.config,
        "bngsim_method": "ode+forward-sensitivity",
        "codegen_threshold": int(os.environ.get("BNGSIM_CODEGEN_THRESHOLD", "256")),
        "env": env,
        "rtol": args.rtol,
        "atol": args.atol,
        "param_cap": args.param_cap,
        "param_budget": args.param_budget,
        "max_steps": args.max_steps,
        "switches": getattr(args, "switches", "live"),
    }


def first_method_key(spec: dict, methods: list[str]) -> str | None:
    """The key of the spec a later method's spec waits on: its model's first
    method, whose run builds the code both load (issue #1386). ``None`` for a
    first-method spec."""
    if spec["sens_method"] == methods[0]:
        return None
    return f"{spec['model_id']}:sens:{methods[0]}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="", help="_core report path (default runs/report_sens.json)")
    ap.add_argument(
        "--manifest",
        default="",
        help="Job manifest (default: amici_ode_jobs.json if present, else "
        "rr_parity/ode_jobs.json, the full 1323-model corpus).",
    )
    ap.add_argument("--config", choices=sorted(_CONFIG_COMBOS), default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--methods",
        default=",".join(asens.SENS_METHODS),
        help="Comma-separated CVODES corrector methods, both engines pinned per job "
        f"(default: {','.join(asens.SENS_METHODS)}).",
    )
    ap.add_argument(
        "--param-budget",
        type=int,
        default=asens.DEFAULT_PARAM_BUDGET,
        help="Ceiling on the COUPLED SYSTEM SIZE n_species*Np, from which each "
        "model's parameter count is derived (issue #331). Cost scales with that "
        "product, not with Np alone, so a flat cap over-spends on big models and "
        f"under-samples small ones (default {asens.DEFAULT_PARAM_BUDGET}, "
        "0 = no budget).",
    )
    ap.add_argument(
        "--param-cap",
        type=int,
        default=0,
        help="Optional ADDITIONAL hard ceiling on parameters per model, applied "
        "on top of --param-budget (default 0 = none; the budget governs). Set to "
        f"{asens.DEFAULT_PARAM_CAP} to reproduce the pre-#331 flat cap.",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=asens.DEFAULT_SENS_MAX_STEPS,
        help="Per-solve integrator step budget, applied SYMMETRICALLY to both "
        f"engines (default {asens.DEFAULT_SENS_MAX_STEPS}, issue #339). Both "
        "default to 10,000 on their own, which #331's higher Np exhausted on 8 "
        "models — 6 of them recover here and 2 fail at any budget (a NaN in "
        "AMICI's sensitivity RHS). The per-job --timeout remains the real bound "
        "on a runaway.",
    )
    ap.add_argument("--checkpoint", default="")
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-job wall-clock cap (s); default {DEFAULT_SENS_TIMEOUT}s.",
    )
    ap.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    ap.add_argument(
        "--write-reference-archive",
        default="",
        help="Also record each job's AMICI side here (free parameter ids, the shared list, "
        "state and sensitivity tensors; one .npz per job; issue #805).",
    )
    ap.add_argument(
        "--reference-archive",
        default="",
        help="Compare against the AMICI side recorded here instead of building and running "
        "AMICI. An entry that no longer matches its job, or whose shared parameter list "
        "differs from the one negotiated now, is never compared (archive_stale).",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max models after filtering (0=all).")
    ap.add_argument("--models", default="", help="Comma-separated model_id filter.")
    ap.add_argument("--include", default="")
    ap.add_argument("--exclude", default="")
    add_switches_arg(ap)
    args = ap.parse_args()
    if args.reference_archive and args.write_reference_archive:
        ap.error("--reference-archive replays an archive; --write-reference-archive records one")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in asens.SENS_METHODS]
    if bad:
        sys.exit(f"unknown sensitivity method(s) {bad}; choose from {asens.SENS_METHODS}")

    if args.manifest:
        manifest = Path(args.manifest).resolve()
    elif LOCAL_JOBS.exists():
        manifest = LOCAL_JOBS
    else:
        manifest = RR_ODE_JOBS
    if not manifest.exists():
        sys.exit(f"missing manifest {manifest}; run build_amici_jobs.py.")
    _meta, rjobs = read_manifest(manifest)
    jobs = asens.load_and_filter(rjobs, args, suite_dir=RR_PARITY)
    if not jobs:
        sys.exit("no jobs after filtering.")

    missing = [j.model_id for j in jobs if not asens.model_path(RR_PARITY, j).exists()]
    if missing:
        sys.exit(
            f"{len(missing)} job(s) have no vendored SBML (e.g. {missing[:3]}). "
            "Run `python rr_parity/materialize.py` to place the gitignored model tree."
        )

    combo_spec = _CONFIG_COMBOS[args.config]
    specs, n_tol_ov = make_specs(
        jobs,
        methods,
        rtol=args.rtol,
        atol=args.atol,
        timeout=args.timeout,
        param_cap=args.param_cap,
        param_budget=args.param_budget,
        config_env=dict(combo_spec["env"]),
        max_steps=args.max_steps,
    )

    specs = _with_archive(specs, args)
    for s in specs:
        s["switches"] = args.switches

    ver = versions.stamp("amici")
    ver["sundials"] = asens.sundials_version()
    print("=" * 72)
    print("  bngsim vs AMICI — SBML forward-sensitivity parity (amici_parity)")
    print("=" * 72)
    print(
        f"  models: {len(jobs)}   methods: {','.join(methods)}   "
        f"jobs: {len(specs)}   workers: {args.workers}"
    )
    am_label = f"from archive {args.reference_archive}" if args.reference_archive else ver["amici"]
    print(f"  bngsim {ver['bngsim']}   amici {am_label}   manifest {manifest.name}")
    print(f"  bngsim's switches: {args.switches}")
    print(
        f"  param budget: {args.param_budget or 'none'} coupled states"
        f"   extra cap: {args.param_cap or 'none'}   "
        f"tol rtol={args.rtol:g} atol={args.atol:g}   "
        f"max_steps {args.max_steps} (both engines)"
    )
    print()

    t0 = time.perf_counter()
    raw = asens.schedule(
        specs,
        _worker,
        workers=args.workers,
        timeout_of=lambda s: s["cap"],
        on_done=_make_progress(Path(args.checkpoint).resolve() if args.checkpoint else None),
        depends_on=lambda s: first_method_key(s, methods),
    )
    elapsed = time.perf_counter() - t0

    results = []
    now = _dt.datetime.now().isoformat(timespec="seconds")
    n_state_diff = 0
    # AMICI-calibrated dispositions (issue #380): a row whose DIFF was attributed
    # to a defect in AMICI's own answer, or to a cell no oracle can resolve. Read
    # from the module rather than from the manifest, because the manifest is shared
    # with rr_parity and an AMICI-calibrated entry must not leak into that suite.
    dispositions = amici_dispositions.dispositions_for_regime(SENS_REGIME)
    disposition_states = Counter()
    for r in raw:
        outcome = _OUTCOME.get(r.get("status"), Outcome.EXCEPTION)
        comment = r.get("comment", "")
        if r.get("status") == "timeout":
            comment = f"killed at {r.get('cap')}s wall cap"
        elif r.get("status") == "dead":
            comment = f"worker died (exit={r.get('exitcode')})"
        refusal = None
        if outcome == Outcome.REFERENCE_FAILED:
            # Issue #324 — prefer the worker's verdict, which saw the full AMICI
            # message. Falling back to the stored text keeps a resumed run whose
            # checkpoint predates this field classifying as it always did.
            refusal = r.get("reference_refusal") or asens.classify_reference_refusal(
                r.get("exception", "")
            )
            comment = (
                f"{comment} | amici refusal={refusal}" if comment else f"amici refusal={refusal}"
            )
        # Applied AFTER the auto-derived refusal, so an INVALID_REFERENCE row —
        # which has no AMICI exception to classify — sets its own
        # ``invalid_result`` class instead of being handed a default one, and so a
        # row the disposition does not apply to keeps whatever the exception said.
        disp = dispositions.get(r["model_id"])
        if disp:
            outcome, comment, disp_refusal, state = amici_dispositions.apply_disposition(
                disp, outcome, r.get("value"), comment
            )
            disposition_states[f"{disp['kind']}:{state}"] += 1
            if disp_refusal:
                refusal = disp_refusal
        if r.get("state_passed") is False:
            n_state_diff += 1
        wall = r.get("wall_sec") or 0.0
        results.append(
            JobResult(
                model_id=r["model_id"],
                method=r["method"],
                reference_engine="amici",
                outcome=str(outcome),
                metric=r.get("metric"),
                value=r.get("value"),
                tol=r.get("tol"),
                exception=r.get("exception", ""),
                exception_class=r.get("exception_class"),
                wall_sec=round(wall, 3) if wall else None,
                timestamp=now,
                # A replayed row's reference is the archived engine, not a local
                # one: on a replay every row reports the archived version, None
                # where the entry recorded none or the row has no entry.
                versions={**ver, "amici": r.get("reference_version")}
                if args.reference_archive
                else ver,
                comment=comment,
                reference_refusal=refusal,
                timing=r.get("timing"),
                extra={
                    k: r[k]
                    for k in (
                        "sens_method",
                        "n_params",
                        "n_param_candidates",
                        "n_common_species",
                        "state_passed",
                        "state_max_rel",
                        # issue #316 — what the solver-resolution floor is doing:
                        # how much of the tensor sits under it, how much of the
                        # verdict it rescued, and whether it decided the row.
                        "n_below_noise_floor",
                        "n_noise_rescued",
                        "n_noise_rescued_whole",
                        "noise_decisive",
                        # issue #328 — degeneracy witnesses, so a vacuous-pass
                        # census is a query over the report rather than a re-run.
                        "param_cap_effective",
                        "n_species_model",
                        # issue #339 — the step budget the row was solved under,
                        # the same number on both sides.
                        "max_steps",
                        "max_abs_sx",
                        "n_resolvable_params",
                        "state_span",
                        # issue #1261 — which columns the per-column verdict
                        # judged, left out (too small to resolve), and failed.
                        "n_columns_judged",
                        "columns_not_judged",
                        "columns_diff",
                    )
                    if k in r
                },
            )
        )

    results.sort(key=lambda x: (x.model_id, x.method))
    counts = tally(r.outcome for r in results)
    refusal_breakdown = dict(
        Counter(r.reference_refusal for r in results if r.reference_refusal).most_common()
    )
    if args.out:
        out_path = Path(args.out).resolve()
    else:
        suffix = "" if args.config == "auto" else f"__{args.config}"
        out_path = HERE / "runs" / f"report_sens{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reference_archive:
        # The report's header names the AMICI the archive entries recorded
        # (issue #805), every distinct one where they differ.
        recorded = sorted({v for r in raw if (v := r.get("reference_version"))})
        ver["amici"] = " / ".join(recorded) or None
    meta = {
        "suite": "amici_parity",
        "reference_engine": "amici",
        "regime": "forward_sensitivity",
        # Issue #805: where the reference side came from.
        "reference_source": (
            f"archive:{args.reference_archive}" if args.reference_archive else "amici (live)"
        ),
        "git_rev": git_rev(str(HERE)),
        "versions": ver,
        "tally": counts,
        "n_jobs": len(results),
        "n_models": len(jobs),
        "elapsed_sec": round(elapsed, 2),
        "hardware": asens.hardware_info(),
        "concurrency": {"workers": args.workers, "mode": "process-parallel"},
        "config": _bngsim_config_meta(args),
        "sens_methods": methods,
        "param_cap": args.param_cap,
        "param_budget": args.param_budget,
        "max_steps": args.max_steps,
        "state_parity": {
            "n_state_diff": n_state_diff,
            "note": (
                "Jobs whose STATE trajectories already disagreed. The headline "
                "metric is the sensitivity tensor; this counts the rows where the "
                "underlying trajectories diverged too, so a sensitivity DIFF there "
                "is not attributable to the sensitivity machinery."
            ),
        },
        "integration_tol": {"rtol": args.rtol, "atol": args.atol, "applied_to": "both engines"},
        "reference_refusal_breakdown": {
            "counts": refusal_breakdown,
            "note": (
                "Sub-classification of REFERENCE_FAILED (bngsim ran, AMICI refused), "
                "auto-derived from the AMICI exception: feature_gap / compile / "
                "integrator / other. The one class that is NOT auto-derived is "
                f"'{amici_dispositions.INVALID_RESULT_REFUSAL}' — AMICI answered and "
                "the answer is what is unusable, so there is no exception to read; it "
                "comes from an authored amici_dispositions entry."
            ),
        },
        "overrides": {
            "tol_overridden_jobs": n_tol_ov,
            "note": (
                "Only engine-agnostic tol overrides are honored, as in amici_run.py; "
                "the RoadRunner-calibrated overrides are NOT applied. AMICI-calibrated "
                "dispositions are separate — see 'dispositions' below."
            ),
        },
        "dispositions": {
            "counts": dict(disposition_states.most_common()),
            "note": (
                "AMICI-calibrated per-row dispositions (issue #380), from "
                "amici_dispositions.py. 'invalid_reference:applied' — AMICI ran but "
                "its answer is defective, so the DIFF became a non-scoring "
                "REFERENCE_FAILED/"
                f"{amici_dispositions.INVALID_RESULT_REFUSAL}; 'comparison_artifact:"
                "applied' — neither engine is wrong and the DIFF became a PASS with "
                "the reason recorded; 'no_ground_truth:applied' — the model has no "
                "solution over the horizon, so the PASS or DIFF became a non-scoring "
                "BAD_TEST. ':stale' means the row agrees on its own now "
                "(prune the entry); ':inapplicable' means the row produced no "
                "comparison this run (it raised, timed out or had no oracle), or is a "
                "DIFF whose max_rel is not finite (which stays scoring; issue #1565), "
                "so the entry was neither used nor falsified. Every "
                "applied row carries its "
                "reason in the row comment."
            ),
        },
        "oracle_basis": (
            "Cross-engine NUMERIC tolerance on the FORWARD-SENSITIVITY tensor "
            "dx_i(t)/dp_j, via the shared _core.differ deterministic_verdict applied "
            "to the tensor flattened to (n_time, n_species*n_param) — one column per "
            "(species, parameter) pair, so differ's per-column peak terms and "
            "significance gate judge each coefficient against its own dynamic range. "
            "Both engines are pinned to the same CVODES corrector method, the same "
            f"integration tolerance (rtol={args.rtol:g}, atol={args.atol:g}), and the "
            "SAME shared parameter list in the same order (SBML ids; bngsim's _lp_ "
            "local-parameter prefix stripped, compartment-size parameters and "
            "AMICI-fixed parameters excluded, capped at "
            f"{args.param_cap or 'no limit'} per model). AMICI's parameter scale is "
            "pinned to linear so both report dx/dp rather than dx/dln(p). Both "
            "engines integrate from the SED-ML initial_time and are compared on "
            "n_points over [initial_time, t_end] (GH #19, issue #1564); a sample on "
            "the c of a strict time > c trigger is not judged (issue #1571). State "
            "trajectories are compared separately and reported per row. Failure is "
            "attributed per engine: bngsim raised + AMICI ran -> EXCEPTION; bngsim "
            "ran + AMICI raised -> REFERENCE_FAILED (non-scoring); both raised, or "
            "no shared differentiable parameter -> BAD_TEST. A bngsim "
            "SensitivityUnsupportedError — a DECLARED refusal to differentiate a "
            "construct (non-differentiable event crossing time, or a rate law "
            "codegen cannot close-form differentiate) — is UNSUPPORTED, matched by "
            "exception TYPE and not by message text, and is non-scoring: it is a "
            "documented capability gap, not an actionable bug. A DIFF may finally "
            "be re-dispositioned by an AUTHORED amici_dispositions entry, which "
            "requires third-oracle evidence naming which engine is wrong: an "
            "AMICI-side defect makes the row REFERENCE_FAILED (no oracle, "
            "non-scoring), and a cell no oracle can resolve makes it PASS. Both "
            "record the evidence in the row's comment."
        ),
    }
    write_report(out_path, results, meta=meta)

    print()
    print("=" * 72)
    print(
        "  "
        + "  ".join(f"{k}: {v}" for k, v in counts.items() if v)
        + f"   elapsed {elapsed:.1f}s"
    )
    if n_state_diff:
        print(f"  note: {n_state_diff} job(s) also had a STATE trajectory DIFF")
    if refusal_breakdown:
        print(
            "  REFERENCE_FAILED by refusal: "
            + ", ".join(f"{c}={n}" for c, n in refusal_breakdown.items())
        )
    if disposition_states:
        print(
            "  dispositions: " + ", ".join(f"{c}={n}" for c, n in disposition_states.most_common())
        )
    print(f"  report: {out_path}")
    print("=" * 72)
    n_fail = sum(counts.get(o.value, 0) for o in FAILING)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
