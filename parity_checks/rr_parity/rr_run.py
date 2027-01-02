#!/usr/bin/env python3
"""Run the rr_parity sweep and emit a ``_core`` report.

The SBML analog of bng_parity's ``bng_ode_run.py``, but simpler: both engines are
in-process Python (bngsim + libRoadRunner), so there is no two-output-tree diff —
each job runs both engines in one disposable subprocess and compares them directly.

For every job in ``ode_jobs.json`` (the committed spec manifest):

  * load the vendored SBML into bngsim (``Model.from_sbml``) and RoadRunner;
  * run one deterministic run per engine (cvode vs bngsim ode) at the forced
    shared ``rtol``/``atol``;
  * apply the job's oracle — ``max_rel_err`` over the common species;
  * resolve to one ``_core`` ``Outcome`` and write a ``JobResult``.

The SSA regime was retired here (GH #108): the broad bngsim-vs-RoadRunner SSA
cross-engine screen now lives in ``ssa_screen.py`` (richer third-oracle
attribution that subsumes the bare ``ensemble_verdict``), so this runner is
ODE-only. ``rr_golden.py`` still emits SSA golden references from
``ssa_jobs.json``, which therefore stays.

Cross-engine comparison is **numeric tolerance only** — different engines never
go byte-identical (that's the consumer-regeneration layer, ``rr_golden.py``).
The SBML loader is on trial alongside the engine: an SBML-loader divergence is
a real ``EXCEPTION`` (bngsim refused a model the reference ran) or ``DIFF``
(disjoint species set / time grid), **never a silent pass**.

Because the reference engine (RoadRunner) is the existence proof, the verdict is
derived from *per-engine* status — both engines always run (no short-circuit on
the first raise), so a failure is attributed to the engine that caused it:

    both ran, within tolerance ................. PASS
    both ran, metric over tolerance / non-finite DIFF
    both ran, species/time grids disjoint ...... DIFF (loud, value=inf)
    bngsim raised, RoadRunner ran .............. EXCEPTION (actionable bngsim bug)
    bngsim ran, RoadRunner raised .............. REFERENCE_FAILED (no oracle; non-scoring)
    both raised ................................ BAD_TEST (no signal; non-scoring)
    wall-clock cap exceeded .................... TIMEOUT
    child segfaulted without a result .......... EXCEPTION (unattributable)

REFERENCE_FAILED and BAD_TEST are auto-derived (never a manual list), so a model
*leaving* either bucket — because RoadRunner gained support, or bngsim/the
loader was fixed — is a visible win on the next run. EXCEPTION now means *only*
"bngsim raised but the reference succeeded" = a real bngsim defect. Two
authored overrides lead into BAD_TEST, each for a case the raised-vs-not
taxonomy cannot see. INVALID_REFERENCE: a reference that *ran* and answered
NaN. It self-stales the moment that stops being true, so it cannot pin a row
there either (``overrides.py``, ``_apply_invalid_reference``). NO_GROUND_TRUTH:
both engines ran, and neither one's answer settles at a tolerance the suite could
use, so the comparison checks nothing; a non-finite DIFF keeps scoring
(``_apply_no_ground_truth``). Where the model has no unique solution past a
point inside the horizon, an entry may name the code bngsim refuses the run
with (``refused_as``): it then disposes of that refusal alone, which checks
nothing against the reference either. Any other bngsim raise stays a scoring
EXCEPTION, and a bngsim that runs on past the point keeps its scoring verdict.

Each REFERENCE_FAILED row is further sub-classified by WHY RoadRunner refused
(``JobResult.reference_refusal``, via ``classify_reference_refusal``), because
"bngsim ran, RR refused" lumps together a *settled win* and a *triage lead*:
``overstrict_missing_value`` is RR refusing a valueless parameter that bngsim
provably-correctly accepts (post-#94 — the loader hard-rejects a *referenced*
genuinely-missing param, so a model bngsim still accepts had an unreferenced /
rule-defined one), a decided case needing no re-triage; ``feature_gap`` /
``integrator`` / ``recursive`` are oracle-unverified and still worth chasing.
The report's ``reference_refusal_breakdown`` is the regression tracker: the
settled count jumping back up means the loader gate regressed.

Each job runs in its own spawned subprocess that the parent kills on overrun,
so a RoadRunner segfault on a pathological model can't take down the screen (but
it also leaves no per-engine status, hence that row maps to EXCEPTION).

Usage:
    cd bngsim && .venv/bin/python parity_checks/rr_parity/rr_run.py \\
        --limit 20 --workers 4
    .venv/bin/python parity_checks/rr_parity/rr_run.py \\
        --models BIOMD0000000012,BIOMD0000000010

Output: runs/report_ode.json (a _core report; runs/ is gitignored).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # so `from _core import ...` resolves
sys.path.insert(0, str(HERE))  # so the spawned child can import _rr_common / rr_run

import _rr_common as rc  # noqa: E402
from _core import (  # noqa: E402
    FAILING,
    JobResult,
    Outcome,
    differ,
    read_manifest,
    tally,
    versions,
    write_report,
)
from _core.switches import add_switches_arg  # noqa: E402
from _core.versions import git_rev  # noqa: E402

ODE_JOBS = HERE / "ode_jobs.json"
DEFAULT_ODE_TIMEOUT = 120.0  # ODE jobs carry no max_wall_sec; this is their cap.
# libRoadRunner 2.11.0 takes 545-566 s to load each of these three CellML models on a
# CI runner (2.9.2 took about 220 s; every other reference in reference-data-v4 loaded
# in under 25 s), so the light pass's 300 s cap timed them out on every live night.
# Each runs to at least this cap, whatever --timeout says (#1288).
SLOW_LOAD_CAP = {
    "MODEL1006230049": 1200.0,
    "MODEL1006230053": 1200.0,
    "MODEL1006230077": 1200.0,
}


def _job_overrides(
    job,
) -> tuple[
    dict | None,
    tuple[str, str | None] | None,
    tuple[str, str | None] | None,
    tuple[str, str, str | None] | None,
]:
    """Read (tol, known_artifact, invalid_reference, adjudication) from ``Job.overrides``.

    Returns ``(tol, artifact, invalid_ref, adjudication)`` where ``tol`` is
    ``{"rtol":..,"atol":..}`` or None (applied identically to both engines,
    overriding the global default); ``artifact`` is ``(reason, issue)`` or None
    (a DIFF on this job is an accepted divergence, reclassified to PASS);
    ``invalid_ref`` is ``(reason, issue)`` or None (the reference engine ran but
    produced no usable trajectory, reclassified to BAD_TEST while the premise
    holds); and ``adjudication`` is ``(verdict, reason, issue)`` or None (a
    REFERENCE_FAILED row settled by an independent oracle — see ``overrides.py``
    ``NO_ORACLE_ADJUDICATED``). See ``overrides.py`` for the authored entries.
    """
    tol = None
    artifact = None
    invalid_ref = None
    adjudication = None
    for o in job.overrides:
        if o.field == "tol":
            tol = {"rtol": float(o.value["rtol"]), "atol": float(o.value["atol"])}
        elif o.field == "known_artifact":
            issue = (o.value or {}).get("issue") if isinstance(o.value, dict) else None
            artifact = (o.reason, issue)
        elif o.field == "invalid_reference":
            issue = (o.value or {}).get("issue") if isinstance(o.value, dict) else None
            invalid_ref = (o.reason, issue)
        elif o.field == "no_oracle_adjudicated":
            v = o.value if isinstance(o.value, dict) else {}
            adjudication = (v.get("verdict") or "confirm", o.reason, v.get("issue"))
    return tol, artifact, invalid_ref, adjudication


def _job_no_ground_truth(job) -> tuple[str, str | None, str | None] | None:
    """``(reason, issue, refused_as)`` from a job's ``no_ground_truth`` Override,
    or None. ``refused_as`` is the code of the bngsim refusal the entry disposes
    of too (``overrides.NO_GROUND_TRUTH``), or None.

    Read apart from ``_job_overrides`` so that reader's four-tuple, which other
    code unpacks and stubs, stays as it is. See ``overrides.NO_GROUND_TRUTH``.
    """
    for o in job.overrides:
        if o.field == "no_ground_truth":
            value = o.value if isinstance(o.value, dict) else {}
            return o.reason, value.get("issue"), value.get("refused_as")
    return None


# How a NO_GROUND_TRUTH row's comment begins; generate_matrix.py reads it to draw
# such a BAD_TEST as what it is rather than as two engines that refused the model.
# The note on an entry that did not apply begins with the label too ("no ground
# truth entry ... did not apply"), so a reader matches the applied note's whole
# opening: the label, the entry's issue in parentheses if it has one, and a colon.
NO_GROUND_TRUTH_LABEL = "no ground truth"
NO_GROUND_TRUTH_APPLIED = re.compile(re.escape(NO_GROUND_TRUTH_LABEL) + r"( \([^)]*\))?: ")


def _no_ground_truth_applies(outcome, value, *, refused_as=None, code=None) -> bool:
    """Does a NO_GROUND_TRUTH entry dispose of a row with this natural outcome and
    metric? A PASS, or a DIFF whose metric is finite; or, for an entry that names
    a refusal in ``refused_as``, only an EXCEPTION that is bngsim's refusal with
    that code (``_apply_no_ground_truth`` says why). The progress line asks too,
    so it tags only the rows the report reclassifies."""
    if refused_as is not None:
        return outcome == Outcome.EXCEPTION and code == refused_as
    return outcome == Outcome.PASS or (
        outcome == Outcome.DIFF and (value is None or math.isfinite(value))
    )


def _apply_no_ground_truth(
    outcome, value, reason: str, issue, comment: str, *, refused_as=None, code=None
) -> tuple[Outcome, str, bool]:
    """Resolve a NO_GROUND_TRUTH entry against one job's natural result.

    Returns ``(outcome, comment, applied)``. Both engines ran and neither one's
    answer settles at a tolerance the suite could use, so neither is an oracle: a
    ``DIFF`` or a ``PASS`` becomes ``BAD_TEST`` (non-scoring), with the reason and
    the natural verdict in the comment.

    An entry that names a refusal (``refused_as``) is for a model with no unique
    solution past a point inside the horizon, which bngsim refuses to run past.
    It disposes of that ``EXCEPTION`` alone, where bngsim's error code (``code``)
    is the one named: a refusal that, like the reference's answer past the point,
    checks nothing. A PASS or DIFF there means bngsim ran on past the point, which
    is what a regression of the refusal looks like, so it keeps scoring.

    Not applied, and the row kept as it is with a note, when:

      * the row is a ``DIFF`` whose metric is not finite. That is not two answers
        drifting apart but a grid or species mismatch, or non-finite output: what
        a loader regression on this model would look like, so it keeps scoring
        (#1565's rule, from the AMICI suite);
      * the engines were not compared at all (EXCEPTION, REFERENCE_FAILED,
        TIMEOUT, BAD_TEST): a bngsim raise other than the entry's ``refused_as``
        stays a visible, scoring row, and a timeout falsifies nothing, so the
        entry is inapplicable, not stale;
      * the entry names a refusal and bngsim ran on (PASS or DIFF).
    """
    tag = f" ({issue})" if issue else ""
    if _no_ground_truth_applies(outcome, value, refused_as=refused_as, code=code):
        note = f"{NO_GROUND_TRUTH_LABEL}{tag}: {reason} | was {outcome}"
        if value is not None:
            note += f" at max_rel={value:.4g}"
        if outcome == Outcome.EXCEPTION:
            note += f", refused as {code}"
        return Outcome.BAD_TEST, note + (f" | {comment}" if comment else ""), True
    if refused_as is not None and outcome in (Outcome.PASS, Outcome.DIFF):
        why = (
            f"natural={outcome}: bngsim ran on where the entry expects its refusal as "
            f"{refused_as}; re-triage"
        )
    elif outcome == Outcome.DIFF:
        why = (
            f"max_rel={value} is not two answers drifting apart (grid or species "
            "mismatch, or non-finite output); re-triage"
        )
    elif outcome == Outcome.EXCEPTION and refused_as is not None:
        why = f"natural={outcome}, bngsim raised {code or 'with no code'}, not {refused_as}"
    else:
        why = f"natural={outcome}, no comparison was made"
    return (
        outcome,
        (f"{comment} | " if comment else "")
        + f"{NO_GROUND_TRUTH_LABEL} entry{tag} did not apply: {why}",
        False,
    )


# The shared tight integration tolerance (rc.DEFAULT_RTOL/ATOL) is forced on BOTH
# engines; the per-job SED-ML rtol/atol in the manifest are provenance only.
DEFAULT_RTOL = rc.DEFAULT_RTOL
DEFAULT_ATOL = rc.DEFAULT_ATOL


# --------------------------------------------------------------------------- #
# Comparison (the oracle, applied in the worker)
# --------------------------------------------------------------------------- #
def _reference_nonfinite_covers(a: np.ndarray, b: np.ndarray) -> bool:
    """Does the reference's non-finite output account for the WHOLE divergence?

    ``a``/``b`` are the aligned bngsim/reference value blocks of a job that came
    back ``diff``. True iff the reference emitted a non-finite cell here AND the
    same verdict re-run over only the columns it kept finite *passes* — i.e.
    every failure that survived the differ's gates is a cell the reference never
    produced a number for, and no bngsim divergence is hiding beside it. (A
    reference that is non-finite in every compared column has no finite column
    left to disagree in, so it covers by construction.)

    Restricting the columns can only make the re-run stricter: ``scale`` is the
    file-wide peak over the retained block, so dropping the non-finite columns
    shrinks it, which tightens both the file-scaled absolute term and the
    significance gate. The claim it licenses is therefore never a loosening.

    This is what lets an INVALID_REFERENCE override hold on a DIFF (#485). Before
    that the override also required bngsim to have failed, which was its guard
    against masking a bngsim defect; a model bngsim can now integrate has no such
    guard, and this replaces it with the stronger, per-cell one.
    """
    finite_col = np.isfinite(b).all(axis=0)
    if finite_col.all():
        return False  # reference finite throughout — nothing to attribute it to
    if not finite_col.any():
        return True  # no finite reference column remains to disagree in
    return bool(differ.deterministic_verdict(a[:, finite_col], b[:, finite_col])["passed"])


def _compare_ode(bn, rr, *, atol=None) -> tuple[str, float, str, str, float, bool]:
    """(status, value, comment, metric, tol, ref_nonfinite_covers) for one job.

    Applies the shared ``_core.differ.deterministic_verdict`` protocol (combined
    abs+rel per-cell tolerance + fail-fraction budget + hard ceilings) over the
    common species. The reported metric is ``max_rel_err`` = the post-budget
    worst remaining relative error (0.0 on PASS), gated at ``REL_TOL``.

    ``ref_nonfinite_covers`` is ``_reference_nonfinite_covers`` on a ``diff``
    (False otherwise, including on the two pre-comparison diffs below — a
    mismatched time grid or a disjoint species set is a divergence no reference
    NaN explains). Only an INVALID_REFERENCE override reads it.
    """
    bn_t, bn_v, bn_n = bn
    rr_t, rr_v, rr_n = rr
    metric, tol = "max_rel_err", differ.REL_TOL
    if bn_t.shape != rr_t.shape or not np.allclose(bn_t, rr_t, rtol=0, atol=1e-9):
        return (
            "diff",
            float("inf"),
            f"time grid mismatch (bn n={bn_t.shape}, rr n={rr_t.shape})",
            metric,
            tol,
            False,
        )
    align = rc.align_common(bn_n, rr_n)
    if align is None:
        return (
            "diff",
            float("inf"),
            f"disjoint species sets: bn={bn_n[:4]} rr={rr_n[:4]}",
            metric,
            tol,
            False,
        )
    bn_idx, rr_idx, common = align
    a, b = bn_v[:, bn_idx], rr_v[:, rr_idx]
    v = differ.deterministic_verdict(a, b, atol=atol)
    status = "pass" if v["passed"] else "diff"
    comment = differ.ode_row_comment(v, len(common))
    covers = _reference_nonfinite_covers(a, b) if status == "diff" else False
    return status, v["max_rel"], comment, metric, tol, covers


# --------------------------------------------------------------------------- #
# Worker (module-level so it is picklable under the 'spawn' start method)
# --------------------------------------------------------------------------- #
def classify_reference_refusal(rr_exc: str) -> str:
    """Sub-classify WHY RoadRunner refused, for a REFERENCE_FAILED row.

    REFERENCE_FAILED (bngsim ran, RR raised) is a single mechanical bucket but
    carries several distinct meanings. This splits it so a future run can skip
    the *settled* cases and only re-triage the unverified ones — the field is
    recorded on the report (``JobResult.reference_refusal``), never a manual list.

    Vocabulary:

    - ``overstrict_missing_value`` — RR refuses a valueless parameter (``Global
      parameter X is missing a value``). Reaching this row means bngsim *accepted*
      the same model, which (post-#94, where bngsim hard-rejects a *referenced*
      genuinely-missing param) provably means X was unreferenced or rule-defined —
      i.e. RR is over-strict and bngsim's acceptance is correct **by
      construction**. SETTLED: a future run need not re-investigate. (This marks
      the refusal as unjustified, not bngsim's trajectory as oracle-verified.)
    - ``feature_gap`` — RR genuinely lacks a feature (fast reactions, delay /
      DDE, an unsupported csymbol). bngsim ran but there is no oracle, so
      correctness is UNVERIFIED — triage-worthy (wants a third oracle).
    - ``integrator`` — RR's CVODE bailed. The model may be ill-posed for both
      engines; bngsim's solve is also suspect. Triage-worthy.
    - ``recursive`` — RR rejected a recursive rule/assignment. Triage-worthy.
    - ``archive_stale`` — a replay found no archived reference matching the
      job (issue #805). Not RoadRunner's refusal: re-record the archive.
    - ``archive_unreadable`` — a replay's entry for the job could not be read
      at all (issue #805). Not RoadRunner's refusal either: re-record it.
    - ``other`` — unclassified; inspect the exception text.
    """
    e = (rr_exc or "").lower()
    for refusal in ARCHIVE_REFUSALS:
        if refusal in e:
            # Issue #805: the archive holds no usable reference for the job (the
            # model, its grid or its tolerances changed, or the entry is
            # unreadable). Not RoadRunner's refusal; re-record the archive.
            return refusal
    if "missing a value" in e or "missing value" in e:
        return "overstrict_missing_value"
    if ("fast" in e and "reaction" in e) or "delay differential" in e or "dde" in e:
        return "feature_gap"
    if "not physically stored" in e or ("symbol" in e and "max" in e):
        return "feature_gap"
    if "cvode" in e:
        return "integrator"
    if "recursive" in e:
        return "recursive"
    return "other"


# Refusal classes that are SETTLED — a future screen should not re-triage them.
# ``overstrict_missing_value``: bngsim's run is justified by construction (RR is
# over-strict). ``adjudicated_confirm`` / ``adjudicated_uncoverable``: the row was
# settled by an INDEPENDENT oracle (a confirmed bngsim solve, or a model with no
# possible ground truth) via overrides.NO_ORACLE_ADJUDICATED (#1559). The rest are
# unverified.
SETTLED_REFUSALS = frozenset(
    {"overstrict_missing_value", "adjudicated_confirm", "adjudicated_uncoverable"}
)


def _classify_failure(bn_exc: str, rr_exc: str) -> tuple[str, str]:
    """Map per-engine generic-raise status to a ``(status, exception)`` pair.

    The reference engine (RoadRunner) is the existence proof, so the engine that
    failed determines the bucket. Each argument is that engine's exception string
    (empty == the engine ran successfully). A declared bngsim SSA refusal is
    handled upstream as UNSUPPORTED and never reaches here, and the caller only
    invokes this when at least one engine raised — so the all-ran case is absent.
    """
    if bn_exc and rr_exc:  # neither engine ran -> the test/model is the problem
        return "bad_test", f"{rr_exc} || {bn_exc}"
    if rr_exc:  # bngsim ran but the reference couldn't -> nothing to compare against
        return "reference_failed", rr_exc
    return "exception", bn_exc  # the reference ran but bngsim raised -> bngsim bug


def _apply_invalid_reference(
    outcome, rr_finite, reason: str, issue, comment: str, *, rr_covers_diff: bool = False
):
    """Resolve an INVALID_REFERENCE override against one job's natural result.

    Returns ``(outcome, comment, is_stale)``. The premise is that the reference
    produced no usable trajectory, and it holds in exactly three shapes:

      * natural BAD_TEST — RoadRunner raised and so did bngsim (``rr_finite`` is
        None, there being no trajectory to test);
      * natural EXCEPTION with ``rr_finite is False`` — RR ran but emitted
        non-finite output, and bngsim raised;
      * natural DIFF with ``rr_finite is False`` **and** ``rr_covers_diff`` — RR
        ran non-finite, bngsim produced a trajectory, and every failure that
        survived the differ's gates lies in a column RR left non-finite
        (``_reference_nonfinite_covers``).

    Then the job is reclassified to ``BAD_TEST`` with the reason recorded.

    The DIFF shape is #485: the override used to require that bngsim had failed
    too, which made it self-stale the moment bngsim gained the model — correct
    while "bngsim also failed" was the only thing keeping it from burying a
    bngsim defect, but wrong as a premise, because a reference that answers NaN
    is not a comparison basis whatever bngsim did. ``rr_covers_diff`` is the
    replacement guard, and a per-cell one: a real bngsim divergence beside the
    NaN leaves a failing cell in a finite reference column and keeps the DIFF.

    Otherwise the premise is broken — a finite reference (``rr_finite is True``),
    a reference whose usability cannot be established (``rr_finite is None`` on
    anything but a BAD_TEST, e.g. a segfaulted child), a natural PASS (the
    compared columns were usable after all), or a DIFF the reference's NaN does
    not account for — so the natural outcome is kept and ``is_stale`` is True,
    surfacing both the recovery and any real bngsim bug the override would have
    masked. ``rr_finite`` is True/False when RR ran, None otherwise.
    """
    tag = f" ({issue})" if issue else ""
    holds = outcome == Outcome.BAD_TEST or (
        rr_finite is False
        and (outcome == Outcome.EXCEPTION or (outcome == Outcome.DIFF and rr_covers_diff))
    )
    if holds:
        if outcome == Outcome.BAD_TEST:  # already both-broken; just append context
            extra = f" | {comment}" if comment else ""
        else:  # record the natural verdict so what bngsim did stays visible
            extra = f" | was {outcome}" + (f": {comment}" if comment else "")
        return Outcome.BAD_TEST, f"invalid reference{tag}: {reason}{extra}", False
    covers = f", rr_covers_diff={rr_covers_diff}" if outcome == Outcome.DIFF else ""
    note = (f"{comment} | " if comment else "") + (
        f"STALE invalid-reference entry{tag}: natural={outcome}, rr_finite={rr_finite}{covers}"
        " — usable reference / a divergence its non-finite output does not"
        " account for, re-triage or prune"
    )
    return outcome, note, True


# ─── The reference archive (issue #805) ─────────────────────────────────────
#
# A live run can record what RoadRunner returned for each job, and a later run
# can compare bngsim against that record instead of calling RoadRunner. One
# ``.npz`` per job: the time grid, the values and the names, and a JSON ``meta``
# with the job identity the entry is valid for (model id, method, the model
# file's sha256, the integration interval, grid and tolerances), RoadRunner's
# version, its timing, and, where it raised, the exception text, so a
# REFERENCE_FAILED or BAD_TEST row replays as it ran. An entry whose identity no
# longer matches the job is stale and is never compared: the row is
# REFERENCE_FAILED with refusal class ``archive_stale``, which a nightly diff
# alerts on where the case was good. One that cannot be read at all is
# ``archive_unreadable``, the same row, rather than a worker death blamed on
# bngsim. Either is refused before bngsim runs. Beside the identity, an entry
# records RoadRunner's version (``reference_version``) and the harness's git
# revision; a replayed row reports the archived version as the reference's.
# 2: the file name carries a hash of the key, so two keys that sanitize alike
# no longer share a file.
ARCHIVE_FORMAT = 2
ARCHIVE_REFUSALS = ("archive_stale", "archive_unreadable")
# RoadRunner's step budget (_rr_common.RR_MAX_STEPS) is not in the identity: a
# run that completed comes out the same, bit for bit, under any larger budget
# (all 1323 jobs, 20000 against 100000), so a completed entry stays good. A run
# that raised CV_TOO_MUCH_WORK depends on it, and CVODE writes the budget into
# that message. Such an entry recorded under another budget is stale: under
# rr_ode's budget the run may complete (BIOMD0000000375 does).
_MXSTEP = re.compile(r"CV_TOO_MUCH_WORK: The solver took mxstep \((\d+)\)")


def _archive_file(directory: str | Path, key: str) -> Path:
    # The readable part is sanitized, so the hash keeps keys such as a/b and a_b apart.
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return Path(directory) / f"{re.sub(r'[^A-Za-z0-9._-]', '_', key)}-{digest}.npz"


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive_identity(spec: dict) -> dict:
    """What an archived reference is the reference FOR: change any of it, and
    the record is no reference for the job."""
    p = spec["params"]
    return {
        "format": ARCHIVE_FORMAT,
        "model_id": spec["model_id"],
        "method": spec["method"],
        "model_sha256": _file_sha256(spec["xml"]),
        "t_int": float(p.get("initial_time", p["t_start"])),
        "t_end": float(p["t_end"]),
        "n_points": int(p["n_points"]),
        "rtol": float(p["rtol"]),
        "atol": float(p["atol"]),
        "through_event_instants": True,
    }


def archive_save(directory: str | Path, spec: dict, rr, rr_exc: str, rr_timing) -> Path:
    """Write one job's RoadRunner side (atomically)."""
    meta = {
        **archive_identity(spec),
        "reference_version": versions.roadrunner_version(),
        "harness_git_rev": git_rev(str(HERE)),
        "exception": rr_exc,
        "timing": rr_timing,
    }
    out = _archive_file(directory, spec["key"])
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"meta": np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)}
    if rr is not None:
        arrays["time"] = np.asarray(rr[0], dtype=float)
        arrays["values"] = np.asarray(rr[1], dtype=float)
        arrays["names"] = np.frombuffer(json.dumps(list(rr[2])).encode(), dtype=np.uint8)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out)
    return out


def archive_load(directory: str | Path, spec: dict):
    """One job's archived RoadRunner side: ``(rr, rr_exc, rr_timing, meta)``, or
    ``(None, "<archive refusal>: <why>", None, None)`` where there is no usable
    entry. Never raises: a corrupt or foreign file is the archive's fault, not
    bngsim's, so it is ``archive_unreadable`` rather than a dead worker."""
    path = _archive_file(directory, spec["key"])
    if not path.is_file():
        return None, "archive_stale: no entry for this job", None, None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            want = archive_identity(spec)
            changed = sorted(k for k in want if meta.get(k) != want[k])
            if changed:
                return None, f"archive_stale: the job's {', '.join(changed)} changed", None, None
            budget = _MXSTEP.search(meta.get("exception") or "")
            if budget and int(budget.group(1)) != rc.RR_MAX_STEPS:
                return (
                    None,
                    f"archive_stale: RoadRunner ran out of a {budget.group(1)}-step "
                    f"budget when recorded; rr_ode now gives it {rc.RR_MAX_STEPS}",
                    None,
                    None,
                )
            if "time" not in z:
                return (
                    None,
                    meta.get("exception") or "roadrunner: raised",
                    meta.get("timing"),
                    meta,
                )
            names = json.loads(bytes(z["names"]).decode())
            rr = (np.array(z["time"]), np.array(z["values"]), names)
    except Exception as exc:
        return None, f"archive_unreadable: {type(exc).__name__}: {exc}"[:400], None, None
    return rr, "", meta.get("timing"), meta


def _run_roadrunner(xml: str, t_int: float, p: dict):
    """RoadRunner's side of one job: ``(rr, rr_exc, rr_timing, rr_wall)``, where
    ``rr`` is ``(time, values, names)`` or None and ``rr_exc`` what it raised."""
    rr = None
    rr_exc = ""
    rr_timing = None
    rr_wall = 0.0
    try:
        t0 = time.perf_counter()
        # Through the instants its event triggers switch at: RoadRunner fires a
        # `time == c` event only on an output time, which the job grid seldom
        # holds, and bngsim fires it wherever it falls (#1015).
        rr = rc.rr_ode(
            xml,
            t_int,
            p["t_end"],
            p["n_points"],
            p["rtol"],
            p["atol"],
            through_event_instants=True,
        )
        rr_wall = time.perf_counter() - t0
        # rr_ode now returns (time, species, names, timing)
        if len(rr) == 4:
            rr_timing = rr[3]
            rr = rr[:3]  # keep backward compat for tuple unpacking below
    except Exception as exc:
        rr_exc = f"roadrunner: {type(exc).__name__}: {exc}"[:400]
    return rr, rr_exc, rr_timing, rr_wall


def _worker(spec: dict, q) -> None:
    """Run BOTH engines for one job and put a result dict on ``q``.

    The reference engine is the existence proof, so the verdict is derived from
    *per-engine* status rather than short-circuiting on the first raise:

      * both engines ran -> compare (``pass``/``diff``);
      * bngsim ok, RoadRunner raised -> ``reference_failed`` (no trajectory to
        compare against — not a bngsim defect);
      * bngsim raised, RoadRunner ok -> ``exception`` (actionable bngsim bug);
      * both raised -> ``bad_test`` (no parity signal, the model is the problem).

    The parent synthesizes TIMEOUT (kill on overrun) and ``dead`` (a child that
    segfaulted without a result — unattributable, so bucketed EXCEPTION). A
    recording, killed later than the cap, reports its own TIMEOUT past the cap.
    """
    t_job = time.perf_counter()
    # Per-process warmup (SymPy import for bngsim, LLVM/JIT init for RR) measured
    # ONCE here, before any model load, so the one-time SymPy import is attributed
    # to warmup rather than charged to the first model's parse/interpret. Each job
    # is its own subprocess → one warmup sample per job; the matrix aggregates them
    # (mean/median/std). Runs before set_rr_quiet so both imports are timed cold.
    # A replay from a reference archive needs no RoadRunner at all (issue #805).
    replay = spec.get("reference_archive")
    warmup = rc.measure_warmup(include_roadrunner=not replay)

    if not replay:
        rc.set_rr_quiet()

    # Apply the selected combo's override env vars here, inside the spawned
    # worker and before bngsim loads the model — bngsim reads these lazily at
    # load/codegen/run time, so setting them now is what makes --config take
    # effect (a parent os.environ mutation would not reliably reach this worker).
    for _k, _v in spec.get("config_env", {}).items():
        os.environ[_k] = _v

    p = spec["params"]
    xml = spec["xml"]
    tol = spec["tol"]
    res = {k: spec[k] for k in ("key", "model_id", "method")}
    res.update(
        {"metric": spec["metric"], "tol": tol, "value": None, "comment": "", "exception": ""}
    )

    # Integrate from the SED-ML initialTime, NOT outputStartTime (GH #19): both
    # engines start at t_int so any pre-outputStartTime dynamics/events fire, then
    # sample n_points over [t_int, t_end]. initial_time == t_start for all but the
    # handful of models with outputStartTime > initialTime; .get keeps job files
    # predating the field (e.g. the smoke subset) integrating from t_start as before.
    t_int = p.get("initial_time", p["t_start"])

    # Issue #805: a replay reads its reference first. An entry the archive cannot
    # stand in with (stale, missing or unreadable) is refused here, before bngsim
    # runs: the row is never compared, and a bngsim raise beside it would
    # otherwise read as BAD_TEST, "neither engine ran", hiding the refusal.
    if replay:
        archived_rr, archived_exc, archived_timing, archived = archive_load(replay, spec)
        refusal = archived_exc.split(":", 1)[0]
        if refusal in ARCHIVE_REFUSALS:
            res["status"] = "reference_failed"
            res["exception"] = f"roadrunner (archive): {archived_exc}"
            res["archive_refusal"] = refusal
            res["comment"] = "The archive holds no usable reference for this job; re-record it."
            res["timing"] = {"warmup": warmup}
            q.put(res)
            return
        res["reference_version"] = archived.get("reference_version")

    # Issue #1290: a recording runs RoadRunner first and saves its entry before
    # bngsim starts. A job killed at the cap after that still leaves its reference,
    # so a replay, which runs bngsim alone, can compare it; saved after bngsim, a
    # job the two engines together carried past the cap left none, and every
    # replay refused it as archive_stale.
    rr, rr_exc, rr_timing, rr_wall = None, "", None, 0.0
    record_to = spec.get("write_reference_archive")
    if record_to:
        rr, rr_exc, rr_timing, rr_wall = _run_roadrunner(xml, t_int, p)
        archive_save(record_to, spec, rr, rr_exc, rr_timing)
        # rc.rr_ode's event-instant walk closes over itself, so for a model with
        # events the RoadRunner instance lives on until a collection; free it
        # before bngsim loads the same model beside it.
        gc.collect()

    # --- bngsim side (record status; do NOT short-circuit on a generic raise) ---
    bn = None
    bn_exc = ""
    bn_code = None  # a bngsim SimulationError's .code (e.g. solver.pole_crossed)
    bn_timing = None
    bn_wall = 0.0
    try:
        t0 = time.perf_counter()
        bn = rc.bn_ode(
            xml,
            t_int,
            p["t_end"],
            p["n_points"],
            p["rtol"],
            p["atol"],
            force_dense_linear_solver=spec.get("force_dense", False),
            switches=spec.get("switches", "held"),
        )
        bn_wall = time.perf_counter() - t0
        # bn_ode now returns (time, species, names, timing)
        if len(bn) == 4:
            bn_timing = bn[3]
            bn = bn[:3]  # keep backward compat for tuple unpacking below
    except Exception as exc:
        bn_exc = f"bngsim: {type(exc).__name__}: {exc}"[:400]
        bn_code = getattr(exc, "code", None)

    # --- RoadRunner side (always run; it's the reference / existence proof) ---
    if replay:
        # Issue #805: the reference from the archive, RoadRunner not called.
        rr, rr_exc, rr_timing = archived_rr, archived_exc, archived_timing
        if rr_timing is not None:
            rr_timing = {
                **rr_timing,
                "replayed_from_archive": True,
                "reference_version": archived.get("reference_version"),
                "recorded_by_harness": archived.get("harness_git_rev"),
            }
    elif not record_to:
        rr, rr_exc, rr_timing, rr_wall = _run_roadrunner(xml, t_int, p)

    # Total job wall — bngsim + reference. The per-phase `timing` dict carries the
    # fine-grained breakdown; this single number supersedes the retired
    # wall_bn/wall_rr split (T6.1).
    res["wall_sec"] = round(bn_wall + rr_wall, 3)
    if rr is not None:
        # Record whether the reference trajectory is usable as an oracle: a run
        # that emits NaN/Inf is no existence proof. Only metadata — the verdict
        # still keys on raised-vs-not — but it is what makes an INVALID_REFERENCE
        # override self-maintaining (a finite reference makes it stale at once).
        # Computed outside the try so it can never be miscaught as an RR raise.
        res["rr_finite"] = bool(np.isfinite(rr[1]).all())

    # --- collect timing data ---
    timing = {}
    if bn_timing:
        timing["bngsim"] = bn_timing
    if rr_timing:
        timing["roadrunner"] = rr_timing
    # Per-process warmup (job-level, not per-engine-block) — always recorded, even
    # when both engines raised, so the matrix can aggregate it over every job.
    if warmup:
        timing["warmup"] = warmup
    if timing:
        res["timing"] = timing

    # --- classify from per-engine status (the reference anchors the verdict) ---
    if bn_exc or rr_exc:
        res["status"], res["exception"] = _classify_failure(bn_exc, rr_exc)
        if bn_code:
            res["bngsim_code"] = str(bn_code)
    else:
        # --- both ran: compare (shared _core.differ protocol; metric realized here) ---
        try:
            status, value, comment, metric, m_tol, covers = _compare_ode(bn, rr, atol=p["atol"])
            n_instants = (rr_timing or {}).get("event_instants", 0)
            if n_instants:
                comment = f"{comment}; RR through {n_instants} event instants"
            res["status"], res["value"], res["comment"] = status, value, comment
            res["metric"], res["tol"] = metric, m_tol
            # Only an INVALID_REFERENCE override reads this: on a DIFF, is the whole
            # divergence in columns the reference left non-finite? (See
            # _reference_nonfinite_covers and _apply_invalid_reference.)
            res["rr_covers_diff"] = covers
        except Exception as exc:
            res["status"] = "exception"
            res["exception"] = f"compare: {type(exc).__name__}: {exc}"[:400]

    # Issue #1290: a recording is killed later than its cap (_kill_after), so the
    # entry can be saved; its row is judged against the cap itself, as a live night
    # judges it. Timed from this worker's start, which leaves out the spawn.
    if record_to and time.perf_counter() - t_job > spec["cap"]:
        res = {k: spec[k] for k in ("key", "model_id", "method", "metric", "tol")}
        res["status"], res["cap"] = "timeout", spec["cap"]
        res["comment"] = (
            f"ran past the {spec['cap']}s wall cap (a recording runs to "
            f"{_kill_after(spec)}s to save its reference)"
        )
    q.put(res)


def _kill_after(spec: dict) -> float:
    """When the scheduler kills a job: at its cap, or on a recording at twice it,
    up to ``rc.RECORD_KILL_CEILING`` (``rc.recording_kill_after``).

    Issue #1290: three jobs that sit at the 300 s cap (about 280 s for both
    engines on the fastest runner, RoadRunner's load most of it, and about 1.7x
    slower on the 2026-10-24 recording's runner) timed out in that recording and
    left no entry. The later kill gives RoadRunner time to save its reference;
    the worker still judges the row against the cap itself.
    """
    cap = spec["cap"]
    return rc.recording_kill_after(cap) if spec.get("write_reference_archive") else cap


# Worker status -> _core Outcome. (timeout/dead are synthesized by the scheduler,
# and timeout by a recording's worker past the cap;
# dead = a child that segfaulted with no per-engine status, so it can't be
# attributed to an engine — bucketed EXCEPTION as the conservative "investigate".)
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


def _make_progress(
    artifacts: dict[str, tuple[str, str | None]],
    no_truth: frozenset[str] = frozenset(),
    refused_as: Mapping[str, str] | None = None,
):
    """Progress printer that flags a known-artifact DIFF as it will be reclassified.

    The worker reports the raw cross-engine verdict (it knows nothing about the
    allow-list); the parent reclassifies a known-artifact DIFF to PASS. So the
    live line shows ``DIFF→PASS*`` for those, matching the final report instead
    of misleadingly printing a bare DIFF that the summary then counts as PASS.
    A row a NO_GROUND_TRUTH entry will make a BAD_TEST shows ``→BADTEST*`` the
    same way, asked of ``_no_ground_truth_applies``, so a non-finite DIFF it
    does not apply to reads as the scoring DIFF it stays. ``refused_as`` maps an
    entry's key to the code of the bngsim refusal it disposes of, if any.
    """
    refused_as = refused_as or {}

    def _progress(finished: int, total: int, res: dict) -> None:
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
        if st == "diff" and res.get("key") in artifacts:
            tag = "DIFF→PASS*"  # known artifact; reclassified in the report
        elif res.get("key") in no_truth and _no_ground_truth_applies(
            _OUTCOME.get(st),
            res.get("value"),
            refused_as=refused_as.get(res.get("key")),
            code=res.get("bngsim_code"),
        ):
            tag = f"{tag}→BADTEST*"  # no ground truth; reclassified in the report
        extra = ""
        if st in ("pass", "diff") and res.get("value") is not None:
            extra = f" {res['metric']}={res['value']:.3g}"
        elif st in ("exception", "dead", "reference_failed", "bad_test"):
            extra = f" {(res.get('exception') or 'died')[:64]}"
        elif st == "timeout":
            extra = f" >{res.get('cap')}s"
        print(
            f"  [{finished}/{total}] {tag} {res['model_id']} ({res['method']}){extra}", flush=True
        )

    return _progress


# The bngsim override knobs that change what method="ode" auto-selects per
# problem. Recorded in _meta["config"] so the report/HTML can state how the
# sweep was run and the per-combo matrices (T3) can be told apart. A value of
# None means the var was unset — i.e. the engine's own default for that knob.
_BNGSIM_CONFIG_ENV_VARS = (
    "BNGSIM_CODEGEN_JIT",  # 'mir' → in-process MIR micro-JIT instead of cc+dlopen
    "BNGSIM_LAPACK_DENSE",  # '1' → Accelerate dgetrf dense factor (GH #84)
    "BNGSIM_ANALYTICAL_FUNCTIONAL_JAC",  # '0' → force finite-difference Jacobian
    "BNGSIM_NO_CODEGEN",  # set → never codegen (force ExprTk)
)

# The bngsim method combos, defined ONCE. --config NAME selects one. Its env vars
# are applied per-worker (set inside _worker from the spec, NOT via a parent
# os.environ mutation — under the spawn start method a late parent mutation does
# not reliably reach an already-launched worker; carrying it on the spec makes
# the sweep self-describing). force_dense is a Simulator kwarg (not an env var),
# threaded through the spec into bn_ode. "auto" = the engine's own per-problem
# heuristic with no overrides (the production default).
#
# LAPACK-dense subtlety: SUNLinSol_LapackDense (LinearSolverKind 2) is only ever
# chosen on the DENSE linear-solver path; a KLU-eligible model (N>=50, density
# <10%) stays on KLU regardless of BNGSIM_LAPACK_DENSE. So the `lapack` combo
# ALSO forces the dense path — otherwise it never reaches dgetrf and is a no-op
# vs `auto` for the sparse-majority corpus. It is therefore the LAPACK-dgetrf
# counterpart of `force-dense` (built-in dense LU): comparing the two isolates
# dgetrf vs the SUNDIALS dense factor on the same forced-dense models, which is
# exactly the data the graduation decision (Phase 5) needs.
_CONFIG_COMBOS: dict[str, dict] = {
    "auto": {"env": {}, "force_dense": False},
    "mir": {"env": {"BNGSIM_CODEGEN_JIT": "mir"}, "force_dense": False},
    "lapack": {"env": {"BNGSIM_LAPACK_DENSE": "1"}, "force_dense": True},
    "fd-jac": {"env": {"BNGSIM_ANALYTICAL_FUNCTIONAL_JAC": "0"}, "force_dense": False},
    "force-dense": {"env": {}, "force_dense": True},
}


def _bngsim_config_meta(args) -> dict:
    """The bngsim method combo this sweep ran under (for _meta["config"]).

    ``combo`` names the knob set (``--config``); ``env`` reports the override
    knobs the combo applies in each worker (None = unset = engine default),
    ``codegen_threshold`` is the species count at/above which auto compiles native
    C, ``force_dense_linear_solver`` is the Simulator kwarg, and rtol/atol are the
    shared integration tolerance. Built from the combo definition — the same
    single source the workers read — so the report can't drift from what ran.
    """
    combo = getattr(args, "config", "auto")
    spec = _CONFIG_COMBOS[combo]
    # What the workers actually see: a knob the caller exported (the nightly's
    # giant-model pass sets BNGSIM_NO_CODEGEN) is inherited by every spawned
    # worker, so it is recorded too; the combo's own values override it, as in
    # the worker. Reporting only the combo made such a run claim "unset".
    env = {k: os.environ.get(k) for k in _BNGSIM_CONFIG_ENV_VARS}
    env.update(spec["env"])
    return {
        "combo": combo,
        "bngsim_method": "ode",
        "codegen_threshold": int(os.environ.get("BNGSIM_CODEGEN_THRESHOLD", "256")),
        "env": env,
        "force_dense_linear_solver": bool(spec["force_dense"]),
        "switches": getattr(args, "switches", "held"),
        "rtol": args.rtol,
        "atol": args.atol,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="", help="_core report path (default runs/report_ode.json)")
    ap.add_argument(
        "--config",
        choices=sorted(_CONFIG_COMBOS),
        default="auto",
        help=(
            "bngsim method combo (default: auto = the engine's per-problem heuristic). "
            "mir/fd-jac set an override env var in each worker; force-dense forces the "
            "dense linear solver (built-in LU); lapack forces dense AND the LAPACK dgetrf "
            "factor (it must force dense, else KLU-eligible models never reach dgetrf). "
            "Non-auto writes runs/report_ode__<combo>.json."
        ),
    )
    ap.add_argument("--workers", type=int, default=4, help="Concurrent job subprocesses.")
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-job wall-clock cap (s); defaults to {DEFAULT_ODE_TIMEOUT}s when unset. "
        "A recording (--write-reference-archive) kills a job only at twice the cap, up to "
        f"{rc.RECORD_KILL_CEILING:g}s, to give RoadRunner time to save its reference, and "
        "still reports TIMEOUT past the cap.",
    )
    ap.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help=f"ODE integration rtol forced on BOTH engines (default {DEFAULT_RTOL}; "
        "the SED-ML per-job rtol is provenance only, not used for parity).",
    )
    ap.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help=f"ODE integration atol forced on BOTH engines (default {DEFAULT_ATOL}).",
    )
    ap.add_argument(
        "--write-reference-archive",
        default="",
        help="Also record each job's RoadRunner side here (one .npz per job; issue #805). "
        "RoadRunner then runs before bngsim, and its entry is saved before bngsim starts.",
    )
    ap.add_argument(
        "--reference-archive",
        default="",
        help="Compare bngsim against the RoadRunner side recorded here instead of running "
        "RoadRunner. An entry that no longer matches its job (model sha256, grid, "
        "tolerances) is never compared: the row is REFERENCE_FAILED, archive_stale.",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max jobs after filtering (0=all).")
    ap.add_argument("--models", default="", help="Comma-separated model_id filter.")
    ap.add_argument("--include", default="", help="Substring filter on the model path.")
    ap.add_argument("--exclude", default="", help="Substring filter — drop matching model paths.")
    ap.add_argument(
        "--jobs",
        type=Path,
        default=ODE_JOBS,
        help="Job spec manifest to run (default ode_jobs.json). Point at "
        "smoke/ode_jobs_smoke.json to run the committed hermetic subset (no materialize).",
    )
    add_switches_arg(ap)
    args = ap.parse_args()
    if args.reference_archive and args.write_reference_archive:
        ap.error("--reference-archive replays an archive; --write-reference-archive records one")

    jobs_manifest = args.jobs if args.jobs.is_absolute() else (HERE / args.jobs)
    if not jobs_manifest.exists():
        sys.exit(f"missing {jobs_manifest}; run build_ode_jobs.py first.")
    _meta, rjobs = read_manifest(jobs_manifest)
    jobs = rc.load_and_filter(rjobs, args, suite_dir=HERE)

    if not jobs:
        sys.exit("no jobs after filtering.")

    # Verify the vendored SBML is materialized before spawning anything.
    missing = [j.model_id for j in jobs if not rc.model_path(HERE, j).exists()]
    if missing:
        sys.exit(
            f"{len(missing)} job(s) have no vendored SBML (e.g. {missing[:3]}). "
            "Run `python materialize.py` to place the gitignored model tree."
        )

    specs = []
    artifacts: dict[str, tuple[str, str | None]] = {}  # key -> (reason, issue)
    invalid_refs: dict[str, tuple[str, str | None]] = {}  # key -> (reason, issue)
    adjudications: dict[str, tuple[str, str, str | None]] = {}  # key -> (verdict, reason, issue)
    # key -> (reason, issue, refused_as)
    no_truth: dict[str, tuple[str, str | None, str | None]] = {}
    n_tol_ov = 0
    # The selected combo's overrides, threaded onto every spec so each spawned
    # worker applies them itself (env + force_dense kwarg) — see _CONFIG_COMBOS.
    combo_spec = _CONFIG_COMBOS[args.config]
    for j in jobs:
        params = dict(j.params)
        tol_ov, artifact, invalid_ref, adjudication = _job_overrides(j)
        # Force the shared parity integration tolerance on BOTH engines; the
        # SED-ML rtol/atol in the manifest stay as horizon/figure provenance. A
        # per-model TOL_OVERRIDES entry (ill-conditioned IVP) wins over the
        # shared default — still applied identically to both engines.
        if tol_ov:
            params["rtol"], params["atol"] = tol_ov["rtol"], tol_ov["atol"]
            n_tol_ov += 1
        else:
            params["rtol"], params["atol"] = args.rtol, args.atol
        cap = (
            args.timeout
            if args.timeout is not None
            else params.get("max_wall_sec") or DEFAULT_ODE_TIMEOUT
        )
        cap = max(cap, SLOW_LOAD_CAP.get(j.model_id, 0.0))
        key = f"{j.model_id}:{j.method}"
        if artifact:
            artifacts[key] = artifact
        if invalid_ref:
            invalid_refs[key] = invalid_ref
        if adjudication:
            adjudications[key] = adjudication
        ngt = _job_no_ground_truth(j)
        if ngt:
            no_truth[key] = ngt
        specs.append(
            {
                "key": key,
                "model_id": j.model_id,
                "method": j.method,
                "metric": j.oracle.metric,
                "tol": j.oracle.tol,
                "xml": str(rc.model_path(HERE, j)),
                "params": params,
                "cap": float(cap),
                "config_env": dict(combo_spec["env"]),
                "force_dense": bool(combo_spec["force_dense"]),
                "switches": args.switches,
                "reference_archive": args.reference_archive or None,
                "write_reference_archive": args.write_reference_archive or None,
            }
        )

    # A replay imports no RoadRunner (issue #805); its version is the one the
    # archive entries recorded, filled in once the rows are back.
    ver = versions.stamp(None if args.reference_archive else "roadrunner")
    # The SUNDIALS/CVODE build version (constant across the sweep), so the matrix
    # can name the exact integrator both engines share — see sundials_version().
    ver["sundials"] = rc.sundials_version()
    print("=" * 72)
    print("  bngsim vs RoadRunner — SBML parity (rr_parity)")
    print("=" * 72)
    print(f"  jobs: {len(specs)}   workers: {args.workers}   (ODE-only; SSA → ssa_screen.py)")
    rr_label = (
        f"from archive {args.reference_archive}" if args.reference_archive else ver["roadrunner"]
    )
    print(f"  bngsim {ver['bngsim']}   roadrunner {rr_label}   switches {args.switches}")
    print(
        f"  ODE integration tol (both engines): rtol={args.rtol:g} atol={args.atol:g}   protocol: _core.differ"
    )
    print()

    t0 = time.perf_counter()
    raw = rc.schedule(
        specs,
        _worker,
        workers=args.workers,
        timeout_of=_kill_after,
        on_done=_make_progress(
            artifacts,
            frozenset(no_truth),
            {k: v[2] for k, v in no_truth.items() if v[2]},
        ),
    )
    elapsed = time.perf_counter() - t0

    results = []
    n_reclassified = 0
    n_stale_artifact = 0
    n_invalid_ref = 0
    n_stale_invalid_ref = 0
    n_adjudicated = 0
    n_stale_adjudication = 0
    n_no_truth = 0
    n_no_truth_inapplicable = 0
    now = _dt.datetime.now().isoformat(timespec="seconds")
    for r in raw:
        outcome = _OUTCOME.get(r.get("status"), Outcome.EXCEPTION)
        wall = r.get("wall_sec") or 0.0
        comment = r.get("comment", "")
        if r.get("status") == "timeout":
            # A recording's worker judges its own overrun (_worker) and says so.
            comment = r.get("comment") or f"killed at {r.get('cap')}s wall cap"
        elif r.get("status") == "dead":
            comment = f"worker died (exit={r.get('exitcode')})"
        # Known-artifact allow-list: an accepted/genuine divergence (bngsim
        # correct, or a degenerate-model comparison) is reclassified DIFF -> PASS
        # with the reason in the comment — loud, never silent. If the key passed
        # on its own the entry is stale (bngsim was fixed); flag it so it gets
        # pruned rather than silently masking a future regression.
        artifact = artifacts.get(r.get("key"))
        if artifact:
            reason, issue = artifact
            tag = f" ({issue})" if issue else ""
            if outcome == Outcome.DIFF:
                outcome = Outcome.PASS
                comment = f"known artifact{tag}: {reason}" + (f" | {comment}" if comment else "")
                n_reclassified += 1
            elif outcome == Outcome.PASS:
                comment = (f"{comment} | " if comment else "") + (
                    f"STALE known-artifact entry{tag}: passes on its own now — prune it"
                )
                n_stale_artifact += 1
        # Invalid-reference disposition: the reference engine produced no usable
        # trajectory, so there is no comparison to score -> BAD_TEST with the
        # reason in the comment. Applied ONLY while that premise holds — RR
        # raised while bngsim did too, or RR ran with non-finite output (and on a
        # DIFF, only where that non-finite output accounts for the whole
        # divergence, #485). A finite reference, an unestablishable one, or a
        # divergence the NaN does not cover flags the entry STALE so recovery
        # (and any real bngsim bug the override was masking) resurfaces.
        # A row the reference archive refused (issue #805) had no reference at
        # all, so it can neither confirm nor break this override's premise or the
        # adjudication's below: both are left alone, and the row keeps its
        # archive_* refusal so the entry gets re-recorded.
        archive_refused = bool(r.get("archive_refusal"))
        invalid_ref = None if archive_refused else invalid_refs.get(r.get("key"))
        if invalid_ref:
            reason, issue = invalid_ref
            outcome, comment, stale = _apply_invalid_reference(
                outcome,
                r.get("rr_finite"),
                reason,
                issue,
                comment,
                rr_covers_diff=bool(r.get("rr_covers_diff")),
            )
            n_stale_invalid_ref += int(stale)
            n_invalid_ref += int(not stale)
        # No ground truth: both engines ran, and neither one's answer settles at a
        # tolerance the suite could use, so a DIFF or PASS here checked nothing -> BAD_TEST;
        # for an entry that names a refusal (refused_as), only that refusal. A
        # non-finite DIFF and any other uncompared row are left as they are (see
        # _apply_no_ground_truth); so is an archive-refused row, like the two above.
        ngt = None if archive_refused else no_truth.get(r.get("key"))
        if ngt:
            reason, issue, refused_as = ngt
            outcome, comment, applied = _apply_no_ground_truth(
                outcome,
                r.get("value"),
                reason,
                issue,
                comment,
                refused_as=refused_as,
                code=r.get("bngsim_code"),
            )
            n_no_truth += int(applied)
            n_no_truth_inapplicable += int(not applied)
        # Sub-classify a REFERENCE_FAILED row by WHY the reference refused, so a
        # later run skips the settled cases (RR over-strict on a valueless param
        # bngsim correctly accepts) and only re-triages the unverified ones
        # (feature gaps / integrator bails). Recorded on the row; auto-derived
        # from the reference's exception, never a manual list.
        refusal = None
        if outcome == Outcome.REFERENCE_FAILED:
            refusal = classify_reference_refusal(r.get("exception", ""))
            tag = "settled" if refusal in SETTLED_REFUSALS else "triage"
            note = f"reference refusal={refusal} ({tag})"
            comment = f"{comment} | {note}" if comment else note
        # NO_ORACLE adjudication: a REFERENCE_FAILED row settled by an independent
        # oracle (#1559). It does NOT change the (non-scoring) outcome — it flips
        # the auto-derived refusal class to a SETTLED ``adjudicated_<verdict>`` and
        # records the verdict + evidence, so a future sweep skips re-triage. Holds
        # ONLY while the row is genuinely REFERENCE_FAILED: if RR now runs it, or
        # bngsim's status changed, the entry is flagged STALE (the recovery / any
        # newly-surfaced bngsim defect can never be silently masked).
        adjudication = None if archive_refused else adjudications.get(r.get("key"))
        if adjudication:
            verdict, reason, issue = adjudication
            tag = f" ({issue})" if issue else ""
            if outcome == Outcome.REFERENCE_FAILED:
                rr_refusal = refusal  # preserve provenance of WHY RR refused
                refusal = f"adjudicated_{verdict}"
                comment = (f"{comment} | " if comment else "") + (
                    f"adjudicated {verdict}{tag} (was reference refusal={rr_refusal}): {reason}"
                )
                n_adjudicated += 1
            else:
                comment = (f"{comment} | " if comment else "") + (
                    f"STALE no-oracle-adjudication{tag}: natural={outcome} (no longer "
                    "REFERENCE_FAILED) — reference runs / bngsim status changed, re-triage or prune"
                )
                n_stale_adjudication += 1
        results.append(
            JobResult(
                model_id=r["model_id"],
                method=r["method"],
                reference_engine="roadrunner",
                outcome=str(outcome),
                metric=r.get("metric"),
                value=r.get("value"),
                tol=r.get("tol"),
                exception=r.get("exception", ""),
                wall_sec=round(wall, 3) if wall else None,
                timestamp=now,
                # A replayed row's reference is the archived engine, not a local
                # one: on a replay every row reports the archived version, None
                # where the entry recorded none or the row has no entry.
                versions={**ver, "roadrunner": r.get("reference_version")}
                if args.reference_archive
                else ver,
                comment=comment,
                reference_refusal=refusal,
                timing=r.get("timing"),
            )
        )

    results.sort(key=lambda x: (x.model_id, x.method))
    counts = tally(r.outcome for r in results)
    # Breakdown of REFERENCE_FAILED by refusal class — the settled (RR over-strict,
    # bngsim correct by construction) vs triage-worthy (unverified) split.
    from collections import Counter

    refusal_breakdown = dict(
        Counter(r.reference_refusal for r in results if r.reference_refusal).most_common()
    )
    n_settled_reffail = sum(v for k, v in refusal_breakdown.items() if k in SETTLED_REFUSALS)
    if args.out:
        out_path = Path(args.out).resolve()
    else:
        # Non-auto combos write report_ode__<combo>.json so per-combo sweeps
        # (T3.2/T3.3) don't clobber each other or the auto baseline.
        suffix = "" if args.config == "auto" else f"__{args.config}"
        out_path = HERE / "runs" / f"report_ode{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reference_archive:
        # The report's header names the RoadRunner the archive entries recorded
        # (issue #805), every distinct one where they differ.
        recorded = sorted({v for r in raw if (v := r.get("reference_version"))})
        ver["roadrunner"] = " / ".join(recorded) or None
    meta = {
        "suite": "rr_parity",
        "reference_engine": "roadrunner",
        "regime": "ode",
        # Issue #805: where the reference side came from.
        "reference_source": (
            f"archive:{args.reference_archive}" if args.reference_archive else "roadrunner (live)"
        ),
        "git_rev": git_rev(str(HERE)),
        "versions": ver,
        "tally": counts,
        "n_jobs": len(results),
        "elapsed_sec": round(elapsed, 2),
        # CPU/OS the timings were measured on, and the worker concurrency: each job
        # is its own process and `workers` of them run at once, so per-integration
        # timings were collected under up-to-`workers`-way CPU contention (the
        # renderer surfaces this caveat). Recorded so absolute costs are interpretable.
        "hardware": rc.hardware_info(),
        "concurrency": {"workers": args.workers, "mode": "process-parallel"},
        # The bngsim method combo this sweep ran under (T2.1) — combo name, the
        # override env vars / kwargs in effect, codegen threshold, integration tol.
        "config": _bngsim_config_meta(args),
        "integration_tol": {"rtol": args.rtol, "atol": args.atol, "applied_to": "both engines"},
        "reference_refusal_breakdown": {
            "counts": refusal_breakdown,
            "settled": sorted(SETTLED_REFUSALS),
            "n_settled": n_settled_reffail,
            "note": (
                "Sub-classification of the REFERENCE_FAILED bucket (bngsim ran, "
                "RoadRunner refused), auto-derived from the reference exception — "
                "never a manual list. 'settled' classes (overstrict_missing_value: "
                "RR refuses a valueless parameter that bngsim provably-correctly "
                "accepts, post-#94) are decided wins and need no re-triage; the "
                "rest (feature_gap / integrator / recursive / other) are "
                "oracle-unverified and triage-worthy. A jump in the settled count "
                "back toward the old lumped total means the #94 loader gate "
                "regressed; a new non-settled class is a fresh lead."
            ),
        },
        "overrides": {
            "tol_overridden_jobs": n_tol_ov,
            "known_artifacts_reclassified": n_reclassified,
            "stale_known_artifacts": n_stale_artifact,
            "invalid_reference_reclassified": n_invalid_ref,
            "stale_invalid_reference": n_stale_invalid_ref,
            "no_oracle_adjudicated": n_adjudicated,
            "stale_no_oracle_adjudication": n_stale_adjudication,
            "no_ground_truth_reclassified": n_no_truth,
            "no_ground_truth_inapplicable": n_no_truth_inapplicable,
            "note": (
                "Overrides are read from Job.overrides (baked by build_*_jobs.py "
                "from overrides.py). A tol override applies a per-model rtol/atol "
                "to BOTH engines; a known_artifact reclassifies a DIFF to PASS, an "
                "invalid_reference reclassifies an EXCEPTION/BAD_TEST to BAD_TEST "
                "(reference ran but non-finite), a no_ground_truth reclassifies a "
                "DIFF/PASS to BAD_TEST (no tolerance pins either engine over the "
                "horizon), and a no_oracle_adjudicated marks a "
                "REFERENCE_FAILED row's refusal class SETTLED (verdict confirm/"
                "uncoverable, independent oracle, #1559) without changing the "
                "non-scoring outcome — all with the reason in JobResult.comment. "
                "Stale = the premise no longer holds (passes on its own / the "
                "reference is usable again / no longer REFERENCE_FAILED), flagged "
                "not silently kept."
            ),
        },
        "oracle_basis": (
            "Cross-engine NUMERIC tolerance (never byte-identical), via the shared "
            "_core.differ protocol — the same verdict bng_parity uses. Both engines "
            "are forced to a tight shared integration tolerance "
            f"(rtol={args.rtol:g}, atol={args.atol:g}); the SED-ML per-job rtol/atol "
            "in the manifest are horizon/figure provenance only. ODE: "
            "deterministic_verdict over the common (intersection) species in "
            "concentration units — combined abs+rel per-cell tol with a "
            f"fail-fraction budget (<={differ.FAIL_FRAC_BUDGET}) gated by hard "
            f"ceilings (rel<={differ.HARD_REL_CEILING}, abs<={differ.HARD_ABS_CEILING_FILE}"
            "*file_scale); metric=max_rel_err = post-budget worst remaining rel "
            f"(tol={differ.REL_TOL}). Disjoint species / time-grid "
            "mismatch -> DIFF. Failure is attributed per-engine (both always run): "
            "bngsim raised + RoadRunner ran -> "
            "EXCEPTION (actionable bngsim bug); bngsim ran + RoadRunner raised -> "
            "REFERENCE_FAILED (no reference trajectory; non-scoring); both raised -> "
            "BAD_TEST (no parity signal; non-scoring); wall-cap overrun -> TIMEOUT. "
            "REFERENCE_FAILED / BAD_TEST are auto-derived from per-engine status, "
            "never a manual list, so a model leaving either bucket is a visible win."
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
    if (
        n_tol_ov
        or n_reclassified
        or n_stale_artifact
        or n_invalid_ref
        or n_stale_invalid_ref
        or n_adjudicated
        or n_stale_adjudication
        or n_no_truth
        or n_no_truth_inapplicable
    ):
        bits = []
        if n_tol_ov:
            bits.append(f"{n_tol_ov} tol-overridden")
        if n_reclassified:
            bits.append(f"{n_reclassified} known-artifact DIFF→PASS")
        if n_stale_artifact:
            bits.append(
                f"{n_stale_artifact} STALE artifact entr{'y' if n_stale_artifact == 1 else 'ies'}"
            )
        if n_invalid_ref:
            bits.append(f"{n_invalid_ref} invalid-reference →BAD_TEST")
        if n_stale_invalid_ref:
            bits.append(
                f"{n_stale_invalid_ref} STALE invalid-reference "
                f"entr{'y' if n_stale_invalid_ref == 1 else 'ies'}"
            )
        if n_adjudicated:
            bits.append(f"{n_adjudicated} no-oracle adjudicated (settled)")
        if n_stale_adjudication:
            bits.append(
                f"{n_stale_adjudication} STALE no-oracle-adjudication "
                f"entr{'y' if n_stale_adjudication == 1 else 'ies'}"
            )
        if n_no_truth:
            bits.append(f"{n_no_truth} no-ground-truth →BAD_TEST")
        if n_no_truth_inapplicable:
            bits.append(f"{n_no_truth_inapplicable} no-ground-truth not applied")
        print("  overrides: " + ", ".join(bits))
    if refusal_breakdown:
        parts = [
            f"{cls}={n}{'*' if cls in SETTLED_REFUSALS else ''}"
            for cls, n in refusal_breakdown.items()
        ]
        print(f"  REFERENCE_FAILED by refusal: {', '.join(parts)}   (*settled, no re-triage)")
    print(f"  report: {out_path}")
    print("=" * 72)
    # Only the scoring (FAILING) outcomes gate the exit code; REFERENCE_FAILED /
    # BAD_TEST / UNSUPPORTED carry no parity signal about bngsim.
    n_fail = sum(counts.get(o.value, 0) for o in FAILING)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
