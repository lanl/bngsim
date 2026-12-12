#!/usr/bin/env python3
"""Run the amici_parity sweep (bngsim vs AMICI, SBML ODE) and emit a ``_core`` report.

The AMICI sibling of ``rr_parity/rr_run.py``. It reuses that suite's bngsim
adapter (``bn_ode``), the shared ``_core.differ`` oracle, the process scheduler,
and the SBML corpus + job manifest under ``rr_parity/`` — only the *reference*
engine changes from RoadRunner to AMICI (``_amici_common.amici_ode``). Each job
runs both engines in one disposable subprocess and compares them directly.

ODE-only by design (SSA is out of scope for this suite). Verdict is derived from
per-engine status, exactly as in rr_parity:

    both ran, within tolerance ................. PASS
    both ran, metric over tolerance / non-finite DIFF
    both ran, species/time grids disjoint ...... DIFF (loud, value=inf)
    bngsim raised, AMICI ran ................... EXCEPTION (actionable bngsim bug)
    bngsim ran, AMICI raised ................... REFERENCE_FAILED (no oracle; non-scoring)
    both raised ................................ BAD_TEST (no signal; non-scoring)
    wall-clock cap exceeded .................... TIMEOUT
    child segfaulted without a result .......... EXCEPTION (unattributable)

AMICI's defining cost is per-model C++ codegen+compile (≈20s/model cold), so a
sweep is much slower than rr_parity on its first pass; the compiled extensions
are cached on disk (``_amici_common.AMICI_CACHE``) and every re-run is load-only.
Headline efficiency is the WARM (per-integration) cost; the cold build tier shows
AMICI's one-time compile separately — the same cold/warm taxonomy rr_parity uses.

OVERRIDES — a deliberate departure from rr_parity: only the engine-agnostic
``tol`` overrides (ill-conditioned IVPs, applied identically to both engines) are
honored. rr_parity's ``known_artifact`` / ``invalid_reference`` /
``no_oracle_adjudicated`` overrides are calibrated against *RoadRunner* (they
encode accepted bngsim-vs-RR divergences and RR-refusal adjudications); applying
them here could mask a genuine bngsim-vs-AMICI difference, so they are NOT
applied. AMICI adjudicates every model independently — a model that rr_parity
reclassified as a known RR artifact surfaces here as a real DIFF iff AMICI also
diverges from bngsim, and PASSes iff AMICI agrees with bngsim (RR was the outlier).

What that left missing, and ``amici_dispositions.py`` supplies (issue #380), is
an AMICI-CALIBRATED path: when AMICI is the wrong engine the row used to have
nowhere to go and scored as a bngsim DIFF. An authored disposition — third-oracle
evidence required — turns such a DIFF into REFERENCE_FAILED/``invalid_result``
(no oracle; non-scoring), and turns a DIFF that neither engine is at fault for
into PASS with the reason recorded. Both apply only while the row is genuinely a
DIFF and are flagged STALE the moment it agrees on its own. A third kind marks a
model with no solution to compare against over the job's horizon: whichever way
the two engines' answers fall, PASS or DIFF, the row becomes a non-scoring
BAD_TEST (issue #1542).

TIME — both engines integrate from the job's SED-ML ``initial_time``, as in
rr_parity (GH #19) and copasi_parity (issue #1550), and are compared on
``n_points`` over ``[initial_time, t_end]``. ``t_start`` (the outputStartTime) is
later than it on 19 jobs (issue #1564).

On every model, a sample on a strict time trigger's onset, the c of
``time > c``, is not judged (issue #1557). The trigger is false at c,
so bngsim and RoadRunner report the state before the event there; AMICI reads
``>`` as ``>=`` and reports the state after it. ``_compare_ode`` leaves that
row out of the verdict, and the comment names it, with the failing cells on it.

Usage:
    cd bngsim && .venv/bin/python parity_checks/amici_parity/amici_run.py \\
        --limit 20 --workers 4
    .venv/bin/python parity_checks/amici_parity/amici_run.py \\
        --models BIOMD0000000012,BIOMD0000000010

Output: runs/report_ode.json (a _core report; runs/ is gitignored).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RR_PARITY = HERE.parent / "rr_parity"  # corpus (models/) + default manifest live here
sys.path.insert(0, str(HERE.parent))  # so `from _core import ...` resolves
sys.path.insert(0, str(HERE))  # so the spawned child can import _amici_common / amici_run

import _amici_common as ac  # noqa: E402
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
from _core.versions import git_rev  # noqa: E402

# Default manifest: a curated AMICI subset if present, else the full rr_parity ODE
# manifest. Either way model paths are suite-relative and resolve under RR_PARITY.
LOCAL_JOBS = HERE / "amici_ode_jobs.json"
RR_ODE_JOBS = RR_PARITY / "ode_jobs.json"
DEFAULT_ODE_TIMEOUT = 180.0  # ODE jobs carry no max_wall_sec; AMICI's cold compile
#                              can dominate, so the cap is higher than rr_parity's 120s.


def _job_tol(job) -> dict | None:
    """Read the engine-agnostic ``tol`` override (ill-conditioned IVP) from
    ``Job.overrides``, or None. RR-calibrated overrides are ignored here (see the
    module docstring) — only ``tol`` is genuinely engine-independent."""
    for o in job.overrides:
        if o.field == "tol":
            return {"rtol": float(o.value["rtol"]), "atol": float(o.value["atol"])}
    return None


DEFAULT_RTOL = ac.DEFAULT_RTOL
DEFAULT_ATOL = ac.DEFAULT_ATOL


# --------------------------------------------------------------------------- #
# Comparison (the oracle, applied in the worker) — identical to rr_parity's, the
# shared _core.differ protocol over the common species.
# --------------------------------------------------------------------------- #
def _compare_ode(
    bn, am, *, atol=None, n_instants: int = 0, onsets=()
) -> tuple[str, float, str, str, float]:
    """(status, value, comment, metric, tol) for one deterministic job.

    ``n_instants``, the output times AMICI was given at its event instants, is
    named in the comment ('AMICI through N event instants').

    ``onsets`` are the job-grid times on the boundary of a strict comparison of
    the clock (``_amici_common.onset_samples``). Their rows are not judged (issue
    #1557): at such a sample AMICI reports the state after the event and bngsim
    the state before it, which is a reading of one sample, not a difference in
    the solution. The verdict, its tallies, the ranges the movement gate uses and
    ``NO SIGNAL`` are all over the other rows, so a model whose only movement on
    the grid is at an onset reads ``NO SIGNAL`` as it would without it. What
    leaving them out changed is read off the whole grid, with those rows forgiven
    through ``differ``'s ``forgive_mask``: ``rescued``, the failing cells on
    them, and ``DECISIVE`` when the whole grid is a DIFF and the judged rows are
    not. A row with a non-finite disagreement (a cell finite on one side only,
    or a different blow-up on each) is judged anyway: no reading of a jump puts a
    NaN or an inf on one engine. With no onsets the
    comparison is the one it always was.
    """
    bn_t, bn_v, bn_n = bn
    am_t, am_v, am_n = am
    metric, tol = "max_rel_err", differ.REL_TOL
    instants = f"; AMICI through {n_instants} event instants" if n_instants else ""
    if bn_t.shape != am_t.shape or not np.allclose(bn_t, am_t, rtol=0, atol=1e-9):
        return (
            "diff",
            float("inf"),
            f"time grid mismatch (bn n={bn_t.shape}, amici n={am_t.shape}){instants}",
            metric,
            tol,
        )
    align = ac.align_common(bn_n, am_n)
    if align is None:
        return (
            "diff",
            float("inf"),
            f"disjoint species sets: bn={bn_n[:4]} amici={am_n[:4]}{instants}",
            metric,
            tol,
        )
    bn_idx, am_idx, common = align
    a, b = bn_v[:, bn_idx], am_v[:, am_idx]
    rows = ac.onset_rows(am_t, onsets, (a, b))
    keep = np.ones(len(am_t), dtype=bool)
    keep[rows] = False
    v = differ.deterministic_verdict(a[keep], b[keep], atol=atol)
    status = "pass" if v["passed"] else "diff"
    comment = differ.ode_row_comment(v, len(common)) + instants
    if rows:
        mask = np.zeros(a.shape, dtype=bool)
        mask[rows, :] = True
        whole = differ.deterministic_verdict(a, b, atol=atol, forgive_mask=mask)
        decisive = v["passed"] and not whole["passed_without_forgive"]
        times = [float(am_t[i]) for i in rows]
        comment += " | " + onset_note(times, whole["n_forgive_rescued"], decisive)
    return status, v["max_rel"], comment, metric, tol


# How the onset part of a row's comment begins (``_amici_common``'s, which the
# sensitivity runner writes too). Public here because the ODE matrix reads it.
ONSET_NOTE_PREFIX = ac.ONSET_NOTE_PREFIX


def onset_note(times: list[float], rescued: int, decisive: bool) -> str:
    """The comment part for the samples ``_compare_ode`` left unjudged: their
    times, the failing cells on them (``rescued``), and ``DECISIVE`` when the row
    would have been a DIFF had they been judged."""
    at = ", ".join(f"{t:g}" for t in times)
    return (
        f"{ONSET_NOTE_PREFIX} {at} (rescued {rescued}{' DECISIVE' if decisive else ''}; GH #1557)"
    )


# --------------------------------------------------------------------------- #
# Worker (module-level so it is picklable under the 'spawn' start method)
# --------------------------------------------------------------------------- #
# Refusal classes that are SETTLED (no re-triage). AMICI has no RR-style
# "overstrict_missing_value" win. ``invalid_result`` is settled by construction:
# it exists only where an ``amici_dispositions`` entry attributed the row to a
# defect in AMICI's own answer with third-oracle evidence. The adjudication
# classes are kept for parity with the rr_parity report shape and any future
# independent-oracle overrides, which this suite does not yet apply.
SETTLED_REFUSALS = frozenset(
    {
        amici_dispositions.INVALID_RESULT_REFUSAL,
        "adjudicated_confirm",
        "adjudicated_uncoverable",
    }
)

ODE_REGIME = "ode"


def _classify_failure(
    bn_exc: str,
    am_exc: str,
    bn_unsupported: bool = False,
    bn_cls: str = "",
    am_cls: str = "",
) -> tuple[str, str, str]:
    """Map per-engine raise status to ``(status, exception, exception_class)``.
    AMICI is the existence proof, so the engine that failed determines the bucket.

    ``bn_unsupported`` marks a DECLARED bngsim refusal — here that means
    ``UnderSpecifiedModelError``: the model reads a symbol it never defines and
    bngsim will not guess ``0.0`` (issue #323). It wins over every other bucket,
    including the both-raised BAD_TEST, because the declaration is a fact about
    this model that stays true whatever AMICI did. Both are non-scoring, so the
    choice costs no signal and gains a countable one.

    ``bn_cls`` / ``am_cls`` are the ``CapturedException.cls`` grouping keys for
    the same two raises, joined exactly as their texts are (issue #324).
    """
    if bn_unsupported:
        if am_exc:
            return "unsupported", f"{bn_exc} || {am_exc}", _join_cls(bn_cls, am_cls)
        return "unsupported", bn_exc, bn_cls
    if bn_exc and am_exc:  # neither ran -> the test/model is the problem
        return "bad_test", f"{am_exc} || {bn_exc}", _join_cls(am_cls, bn_cls)
    if am_exc:  # bngsim ran but the reference couldn't -> nothing to compare against
        return "reference_failed", am_exc, am_cls
    # the reference ran but bngsim raised -> bngsim bug
    return "exception", bn_exc, bn_cls


def _join_cls(first: str, second: str) -> str:
    """Join two grouping keys the way their texts are joined, skipping blanks."""
    return " || ".join(c for c in (first, second) if c)


def _worker(spec: dict, q) -> None:
    """Run BOTH engines for one job and put a result dict on ``q``."""
    # Per-process warmup (SymPy import for bngsim, the heavy AMICI import for the
    # reference) measured ONCE here, before any model load, so it is charged to
    # warmup and not to the first model's parse. One sample per subprocess.
    warmup = ac.measure_warmup()
    ac.set_amici_quiet()

    # Apply the selected combo's bngsim override env vars inside the worker, before
    # bngsim loads the model (it reads them lazily at load/codegen/run time).
    for _k, _v in spec.get("config_env", {}).items():
        os.environ[_k] = _v

    p = spec["params"]
    xml = spec["xml"]
    tol = spec["tol"]
    res = {k: spec[k] for k in ("key", "model_id", "method")}
    res.update(
        {"metric": spec["metric"], "tol": tol, "value": None, "comment": "", "exception": ""}
    )

    # Both engines integrate from the SED-ML initialTime, as rr_run and copasi_run
    # do (GH #19, issue #1550), and are compared on n_points over [t_int, t_end].
    # Each takes its start as the time the model's initial state holds at, so the
    # outputStartTime here solved the model shifted to the output start (#1564).
    t_int = ac.initial_time(p)

    # --- bngsim side (record status; do NOT short-circuit on a generic raise) ---
    bn = None
    bn_exc = ""
    bn_cls = ""
    bn_unsupported = False
    bn_timing = None
    bn_wall = 0.0
    try:
        t0 = time.perf_counter()
        bn = ac.bn_ode(
            xml,
            t_int,
            p["t_end"],
            p["n_points"],
            p["rtol"],
            p["atol"],
            force_dense_linear_solver=spec.get("force_dense", False),
        )
        bn_wall = time.perf_counter() - t0
        if len(bn) == 4:
            bn_timing = bn[3]
            bn = bn[:3]
    except Exception as exc:
        bn_unsupported = ac.is_declared_refusal(exc)
        cap = capture_exception("bngsim", exc)
        bn_exc, bn_cls = cap.text, cap.cls

    # --- AMICI side (always run; it's the reference / existence proof) ---
    am = None
    am_exc = ""
    am_cls = ""
    am_full = ""
    am_timing = None
    onsets: list[float] = []
    not_compared: list[str] = []
    as_amount: list[str] = []
    am_wall = 0.0
    try:
        t0 = time.perf_counter()
        am = ac.amici_ode(
            xml,
            t_int,
            p["t_end"],
            p["n_points"],
            p["rtol"],
            p["atol"],
            through_event_instants=True,
        )
        am_wall = time.perf_counter() - t0
        if len(am) == 4:
            am_timing = am[3]
            # Where the comparison must not look, not a cost: kept out of the
            # report's timing block (issue #1557).
            onsets = am_timing.pop("strict_onset_samples", [])
            # Not a cost either: amount species AMICI could not size (see
            # _amici_common.amount_states_as_concentrations); named in the comment.
            not_compared = am_timing.pop("amount_states_dropped", [])
            as_amount = am_timing.pop("amount_states_as_amount", [])
            am = am[:3]
    except Exception as exc:
        cap = capture_exception("amici", exc)
        am_exc, am_cls, am_full = cap.text, cap.cls, cap.full

    # Total job wall — bngsim + reference. Note: on a cold cache the AMICI wall is
    # dominated by the one-time C++ compile (~20s); the per-phase `timing` dict
    # separates that codegen cost from the integration cost.
    res["wall_sec"] = round(bn_wall + am_wall, 3)
    if am is not None:
        res["am_finite"] = bool(np.isfinite(am[1]).all())

    # --- collect timing data ---
    timing = {}
    if bn_timing:
        timing["bngsim"] = bn_timing
    if am_timing:
        timing["amici"] = am_timing
    if warmup:
        timing["warmup"] = warmup
    if timing:
        res["timing"] = timing

    # --- classify from per-engine status (the reference anchors the verdict) ---
    if bn_exc or am_exc:
        res["status"], res["exception"], res["exception_class"] = _classify_failure(
            bn_exc, am_exc, bn_unsupported, bn_cls, am_cls
        )
        if res["status"] == "reference_failed":
            # Issue #324 — classify from the FULL AMICI message, not the capped
            # one the parent would otherwise re-read out of the row.
            res["reference_refusal"] = ac.classify_reference_refusal(am_full)
        q.put(res)
        return

    # --- both ran: compare (shared _core.differ protocol) ---
    empty = ac.nothing_compared(list(bn[2]), list(am[2]), not_compared)
    if empty:
        res["status"], res["exception"] = "bad_test", empty[:400]
        res["exception_class"] = "amount-species:none-sizable"
        res["not_compared"] = list(not_compared)
        q.put(res)
        return
    try:
        n_instants = (am_timing or {}).get("event_instants", 0)
        status, value, comment, metric, m_tol = _compare_ode(
            bn, am, atol=p["atol"], n_instants=n_instants, onsets=onsets
        )
        if not_compared:
            comment += "; not compared (amount species, compartment size unknown): " + ", ".join(
                not_compared
            )
            # Structured too: a PASS over the rest says nothing about these.
            res["not_compared"] = list(not_compared)
        if as_amount:
            comment += (
                "; compared as amounts (compartment size not a finite positive number): "
                + (", ".join(as_amount))
            )
            res["compared_as_amount"] = list(as_amount)
        res["status"], res["value"], res["comment"] = status, value, comment
        res["metric"], res["tol"] = metric, m_tol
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
        # Salvage sidecar: append every completed job's raw result dict as one
        # JSONL line in the MAIN process, so a run killed before the final
        # write_report (which only fires after ALL jobs finish) is still
        # reconstructable. Best-effort; never let checkpointing break the sweep.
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
            extra = f" {res['metric']}={res['value']:.3g}"
        elif st in ("exception", "dead", "reference_failed", "bad_test"):
            extra = f" {(res.get('exception') or 'died')[:64]}"
        elif st == "timeout":
            extra = f" >{res.get('cap')}s"
        print(
            f"  [{finished}/{total}] {tag} {res['model_id']} ({res['method']}){extra}", flush=True
        )

    return _progress


# The bngsim override knobs (same as rr_parity) that change what method="ode"
# auto-selects per problem. Only the bngsim side has these knobs; AMICI's config is
# fixed (analytic Jacobian, KLU). Recorded in _meta["config"].
_BNGSIM_CONFIG_ENV_VARS = (
    "BNGSIM_CODEGEN_JIT",
    "BNGSIM_LAPACK_DENSE",
    "BNGSIM_ANALYTICAL_FUNCTIONAL_JAC",
    "BNGSIM_NO_CODEGEN",
)

_CONFIG_COMBOS: dict[str, dict] = {
    "auto": {"env": {}, "force_dense": False},
    "mir": {"env": {"BNGSIM_CODEGEN_JIT": "mir"}, "force_dense": False},
    "lapack": {"env": {"BNGSIM_LAPACK_DENSE": "1"}, "force_dense": True},
    "fd-jac": {"env": {"BNGSIM_ANALYTICAL_FUNCTIONAL_JAC": "0"}, "force_dense": False},
    "force-dense": {"env": {}, "force_dense": True},
}


def _bngsim_config_meta(args) -> dict:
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
        "rtol": args.rtol,
        "atol": args.atol,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="", help="_core report path (default runs/report_ode.json)")
    ap.add_argument(
        "--manifest",
        default="",
        help="Job manifest (default: amici_ode_jobs.json if present, else "
        "rr_parity/ode_jobs.json). Model paths resolve under rr_parity/.",
    )
    ap.add_argument(
        "--config",
        choices=sorted(_CONFIG_COMBOS),
        default="auto",
        help="bngsim method combo (default: auto). Non-auto writes report_ode__<combo>.json.",
    )
    ap.add_argument("--workers", type=int, default=4, help="Concurrent job subprocesses.")
    ap.add_argument(
        "--checkpoint",
        default="",
        help="Optional JSONL sidecar: append each completed job's raw result as it "
        "finishes, so a run killed before the final report is still reconstructable.",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-job wall-clock cap (s); defaults to {DEFAULT_ODE_TIMEOUT}s when unset "
        "(higher than rr_parity to absorb AMICI's cold C++ compile).",
    )
    ap.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help=f"ODE integration rtol forced on BOTH engines (default {DEFAULT_RTOL}).",
    )
    ap.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help=f"ODE integration atol forced on BOTH engines (default {DEFAULT_ATOL}).",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max jobs after filtering (0=all).")
    ap.add_argument("--models", default="", help="Comma-separated model_id filter.")
    ap.add_argument("--include", default="", help="Substring filter on the model path.")
    ap.add_argument("--exclude", default="", help="Substring filter — drop matching model paths.")
    args = ap.parse_args()

    if args.manifest:
        manifest = Path(args.manifest).resolve()
    elif LOCAL_JOBS.exists():
        manifest = LOCAL_JOBS
    else:
        manifest = RR_ODE_JOBS
    if not manifest.exists():
        sys.exit(
            f"missing manifest {manifest}; run build_amici_jobs.py or rr_parity/build_ode_jobs.py."
        )
    _meta, rjobs = read_manifest(manifest)
    jobs = ac.load_and_filter(rjobs, args, suite_dir=RR_PARITY)

    if not jobs:
        sys.exit("no jobs after filtering.")

    # The SBML corpus lives under rr_parity/models/ — resolve every job's path there.
    missing = [j.model_id for j in jobs if not ac.model_path(RR_PARITY, j).exists()]
    if missing:
        sys.exit(
            f"{len(missing)} job(s) have no vendored SBML (e.g. {missing[:3]}). "
            "Run `python rr_parity/materialize.py` to place the gitignored model tree."
        )

    specs = []
    n_tol_ov = 0
    combo_spec = _CONFIG_COMBOS[args.config]
    for j in jobs:
        params = dict(j.params)
        tol_ov = _job_tol(j)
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
        key = f"{j.model_id}:{j.method}"
        specs.append(
            {
                "key": key,
                "model_id": j.model_id,
                "method": j.method,
                "metric": j.oracle.metric,
                "tol": j.oracle.tol,
                "xml": str(ac.model_path(RR_PARITY, j)),
                "params": params,
                "cap": float(cap),
                "config_env": dict(combo_spec["env"]),
                "force_dense": bool(combo_spec["force_dense"]),
            }
        )

    ver = versions.stamp("amici")
    ver["sundials"] = ac.sundials_version()
    print("=" * 72)
    print("  bngsim vs AMICI — SBML ODE parity (amici_parity)")
    print("=" * 72)
    print(f"  jobs: {len(specs)}   workers: {args.workers}   (ODE-only)")
    print(f"  bngsim {ver['bngsim']}   amici {ver['amici']}   manifest {manifest.name}")
    print(
        f"  ODE integration tol (both engines): rtol={args.rtol:g} atol={args.atol:g}   protocol: _core.differ"
    )
    print()

    t0 = time.perf_counter()
    raw = ac.schedule(
        specs,
        _worker,
        workers=args.workers,
        timeout_of=lambda s: s["cap"],
        on_done=_make_progress(Path(args.checkpoint).resolve() if args.checkpoint else None),
    )
    elapsed = time.perf_counter() - t0

    results = []
    now = _dt.datetime.now().isoformat(timespec="seconds")
    # AMICI-calibrated dispositions (issue #380) — read from the module, not the
    # manifest, because the manifest is shared with rr_parity and an
    # AMICI-calibrated entry must not leak into that suite. The ODE Class-2
    # divergences in AMICI_KNOWN_ISSUES.md are a separate triage.
    dispositions = amici_dispositions.dispositions_for_regime(ODE_REGIME)
    disposition_states = Counter()
    for r in raw:
        outcome = _OUTCOME.get(r.get("status"), Outcome.EXCEPTION)
        wall = r.get("wall_sec") or 0.0
        comment = r.get("comment", "")
        if r.get("status") == "timeout":
            comment = f"killed at {r.get('cap')}s wall cap"
        elif r.get("status") == "dead":
            comment = f"worker died (exit={r.get('exitcode')})"
        # Sub-classify a REFERENCE_FAILED row by WHY AMICI refused (feature gap /
        # compile / integrator), auto-derived from the exception — informative, not
        # a manual list. No RR-style settled-win class applies to AMICI.
        refusal = None
        if outcome == Outcome.REFERENCE_FAILED:
            # Issue #324 — prefer the worker's verdict, which saw the full AMICI
            # message. The stored-text fallback keeps a resumed run whose
            # checkpoint predates this field classifying as it always did.
            refusal = r.get("reference_refusal") or ac.classify_reference_refusal(
                r.get("exception", "")
            )
            comment = (
                f"{comment} | amici refusal={refusal}" if comment else f"amici refusal={refusal}"
            )
        # After the auto-derived refusal: an INVALID_REFERENCE row has no AMICI
        # exception to classify, so it sets its own ``invalid_result`` class, while
        # a row the disposition does not apply to keeps what the exception said.
        disp = dispositions.get(r["model_id"])
        if disp:
            outcome, comment, disp_refusal, state = amici_dispositions.apply_disposition(
                disp, outcome, r.get("value"), comment
            )
            disposition_states[f"{disp['kind']}:{state}"] += 1
            if disp_refusal:
                refusal = disp_refusal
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
                versions=ver,
                comment=comment,
                reference_refusal=refusal,
                timing=r.get("timing"),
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
        out_path = HERE / "runs" / f"report_ode{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "suite": "amici_parity",
        "reference_engine": "amici",
        "regime": "ode",
        "git_rev": git_rev(str(HERE)),
        "versions": ver,
        "tally": counts,
        "n_jobs": len(results),
        "elapsed_sec": round(elapsed, 2),
        "hardware": ac.hardware_info(),
        "concurrency": {"workers": args.workers, "mode": "process-parallel"},
        "config": _bngsim_config_meta(args),
        "integration_tol": {"rtol": args.rtol, "atol": args.atol, "applied_to": "both engines"},
        "reference_refusal_breakdown": {
            "counts": refusal_breakdown,
            "settled": sorted(SETTLED_REFUSALS),
            "note": (
                "Sub-classification of the REFERENCE_FAILED bucket (bngsim ran, "
                "AMICI refused), auto-derived from the AMICI exception. Buckets: "
                "feature_gap (AMICI could not import the SBML), compile (C++ "
                "generation/compilation failed), integrator (CVODES failed), other. "
                "The one class that is NOT auto-derived is "
                f"'{amici_dispositions.INVALID_RESULT_REFUSAL}' — AMICI answered and "
                "the answer is what is unusable, so there is no exception to read; it "
                "comes from an authored amici_dispositions entry."
            ),
        },
        "overrides": {
            "tol_overridden_jobs": n_tol_ov,
            "note": (
                "Only engine-agnostic tol overrides (ill-conditioned IVPs, applied "
                "to BOTH engines) are honored. rr_parity's known_artifact / "
                "invalid_reference / no_oracle_adjudicated overrides are calibrated "
                "against RoadRunner and are intentionally NOT applied here, so AMICI "
                "adjudicates every model independently. AMICI-CALIBRATED dispositions "
                "are a separate mechanism — see 'dispositions' below."
            ),
        },
        "dispositions": {
            "counts": dict(disposition_states.most_common()),
            "note": (
                "AMICI-calibrated per-row dispositions (issue #380), from "
                "amici_dispositions.py: an authored DIFF attribution backed by "
                "third-oracle evidence. 'invalid_reference:applied' — AMICI ran but "
                "its answer is defective, so the row became a non-scoring "
                "REFERENCE_FAILED/"
                f"{amici_dispositions.INVALID_RESULT_REFUSAL}; 'comparison_artifact:"
                "applied' — neither engine is wrong and the row became a PASS with "
                "the reason recorded; 'no_ground_truth:applied' — the model has no "
                "solution over the horizon, so the PASS or DIFF became a non-scoring "
                "BAD_TEST. ':stale' means the row agrees on its own now (prune the entry); "
                "':inapplicable' means the row produced no comparison this run, or "
                "is a DIFF whose max_rel is not finite (a grid or species mismatch, "
                "or non-finite output, which stays scoring; issue #1565), so the "
                "entry was neither used nor falsified."
            ),
        },
        "oracle_basis": (
            "Cross-engine NUMERIC tolerance (never byte-identical), via the shared "
            "_core.differ protocol. Both engines are forced to a tight shared "
            f"integration tolerance (rtol={args.rtol:g}, atol={args.atol:g}); the "
            "SED-ML per-job rtol/atol in the manifest are provenance only. ODE: "
            "deterministic_verdict over the common (intersection) species in "
            "concentration units, on n_points over [initial_time, t_end]: both "
            "engines integrate from the SED-ML initial_time, not the outputStartTime "
            "(GH #19, issue #1564). Failure attributed per-engine (both always run): "
            "bngsim raised + AMICI ran -> EXCEPTION (bngsim bug); bngsim ran + AMICI "
            "raised -> REFERENCE_FAILED (non-scoring); both raised -> BAD_TEST, as is "
            "a row an authored no-ground-truth disposition covers; "
            "wall-cap overrun -> TIMEOUT. The reference engine is AMICI (analytic "
            "symbolic Jacobian + KLU sparse linear solver, per-model C++ codegen)."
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
    if n_tol_ov:
        print(f"  overrides: {n_tol_ov} tol-overridden")
    if refusal_breakdown:
        parts = [f"{cls}={n}" for cls, n in refusal_breakdown.items()]
        print(f"  REFERENCE_FAILED by refusal: {', '.join(parts)}")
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
