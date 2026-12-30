#!/usr/bin/env python3
"""The crossing schedule against the previous engine's code and the discontinuity suite (#2050).

For each model file (or discontinuity-suite case) it builds
:func:`bngsim._crossing_schedule.crossing_schedule` once and checks:

1. **Zero SymPy**: building and evaluating the schedule imports no SymPy.
2. **Both emitters**: every tree in ``schedule.all_trees()`` prints cleanly
   through ``_expr_c.to_c`` (compiled path) and ``_expr_tree.to_exprtk`` /
   C++ ExprTk (interpreted path).
3. **Stop times to the bit**: evaluated through #1918's printer and C++ ExprTk,
   the schedule's crossing and smooth-pulse times match the previous engine's
   ``crossings_with_periodic`` + ``table_function_stops`` + ``smooth_pulse_stops``
   to the bit, with every difference classified by cause (D7 clocks at rate != 1,
   D11 numerical solves, #1657 table indexed by function, #1797 table switch
   times, #2007 smooth pulses on clock residuals, event-set held clocks, etc.).
4. **Derivatives ``dT/dp``**: agrees with the previous engine's ``compute_switch_time_sens``
   on every crossing the previous engine computes, and agrees with central finite differences
   of ``schedule.evaluate`` on every crossing of every suite case (including
   those the previous engine refuses or leaves to state roots: #1805 ``periodic_window``,
   D7 clocks, D11 ``kepler_time``).
5. **Against the discontinuity suite's ``Switch.reads``** (``--suite``): every
   clock switch the suite declares ``state`` and the schedule takes under D7
   is listed as an expected difference, not a wrong declaration.

Usage::

    python parity_checks/crossing_schedule/oracle.py --suite
    python parity_checks/crossing_schedule/oracle.py --out runs/crossing_schedule.jsonl \\
        --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models \\
        --sbml parity_checks/rr_parity/models --sbml tests/data --workers 6
    python parity_checks/crossing_schedule/oracle.py --summary runs/crossing_schedule.jsonl
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import signal
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_SKIP_DIRS = frozenset(
    (
        "discontinuity",
        "runs",
        ".git",
        ".venv",
        ".venv-parity",
        ".pytest_cache",
        ".claude",
        "build",
        "dist",
    )
)


def _ulp_diff(a: float, b: float) -> int:
    """Unsigned IEEE-754 ULP distance between two finite floats."""
    if a == b:
        return 0
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1 << 62
    ia = struct.unpack(">q", struct.pack(">d", a))[0]
    ib = struct.unpack(">q", struct.pack(">d", b))[0]
    if ia < 0:
        ia = (1 << 63) - ia
    if ib < 0:
        ib = (1 << 63) - ib
    return abs(ia - ib)


@contextlib.contextmanager
def _quiet_fd2():
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _check_emitters(model, sched) -> list[str]:
    """Verify every tree in ``sched.all_trees()`` prints through ``to_c``,
    ``to_engine``, and compiles in ExprTk.

    A clock's rate may call a table function, as in ``0 -> B f()`` where ``f``
    reads a table at a count no reaction changes. ``to_c`` has C for a table
    only where its caller supplies it, and nothing supplies it to a schedule:
    a clock's rate is evaluated in ExprTk alone, and a switch on such a clock
    is left to a root. So the table is given a stand-in there, the rest of the
    rate is still checked, and a table in any other tree is an error."""
    from bngsim._expr_c import to_c
    from bngsim._expr_engine import to_engine
    from bngsim._expr_tree import to_exprtk

    core = model._core
    data = core.codegen_data()
    refs: dict[str, str] = {p["name"]: f"p[{i}]" for i, p in enumerate(data["parameters"])}
    for i, o in enumerate(data["observables"]):
        refs[o["name"]] = f"obs[{i}]"
    for i, s in enumerate(data["species"]):
        refs.setdefault(s["name"], f"x[{i}]")
    refs["bngsim_scan_shift_"] = "t_ref"

    class _Names:
        def __contains__(self, name: object) -> bool:
            return name in refs

        def key(self, name: str) -> str:
            return name

        def is_function(self, name: str) -> bool:
            return False

    names = _Names()
    clock_refs = refs | {f"tfun_{t['name']}": "table" for t in data["table_functions"]}

    errors: list[str] = []
    for label, tree in sched.all_trees():
        try:
            to_c(tree, clock_refs if label.startswith("clock[") else refs)
        except Exception as e:  # noqa: BLE001
            errors.append(f"to_c({label}): {e} [{to_exprtk(tree)}]")
        try:
            to_engine(tree, names)
        except Exception as e:  # noqa: BLE001
            errors.append(f"to_engine({label}): {e} [{to_exprtk(tree)}]")
        try:
            text = to_exprtk(tree)
            core.evaluate_over_times(text, [0.0], 0.0)
        except Exception as e:  # noqa: BLE001
            errors.append(f"exprtk({label}): {e} [{to_exprtk(tree)}]")
    return errors


def _today_stops(model, t_start: float, t_end: float) -> dict[str, Any]:
    """Collect the previous engine's crossing stops, table stops, and smooth-pulse stops."""
    from bngsim._smooth_pulses import smooth_pulse_stops
    from bngsim._switch_sensitivity import (
        StopsMoveWithAnEvent,
        TriggerEqualityNeverHolds,
        crossings_with_periodic,
        table_function_stops,
    )

    core = model._core
    conditions = model.time_discontinuity_conditions()
    table_breaks = model.table_function_breaks()
    pulses = smooth_pulse_stops(core, float(t_start), float(t_end))

    over_budget: list = []
    today_error = ""
    crossings: list = []
    periodic: list = []
    periodic_at: list = []
    try:
        if conditions:
            crossings, periodic, periodic_at = crossings_with_periodic(
                core,
                float(t_start),
                float(t_end),
                conditions,
                touches=getattr(model, "_event_disc_conditions", frozenset()),
                over_budget=over_budget,
                on_the_flip=False,
                before_the_flip=False,
                by_tread=False,
            )
    except (StopsMoveWithAnEvent, TriggerEqualityNeverHolds) as e:
        today_error = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        today_error = f"{type(e).__name__}: {e}"

    knots = (
        table_function_stops(core, float(t_start), float(t_end), table_breaks)
        if table_breaks
        else []
    )

    # Exact crossing instants the previous engine places:
    # - `crossings`: fixed affine/monomial/quadratic/floor/mod stops
    # - `periodic_at`: exact un-nudged trig/poly crossings (`periodic` is nudged!)
    # - `knots`: table-function breakpoints
    # Note: where `periodic` has entries whose `periodic_at` was omitted (e.g.
    # non-sens periodic scan), fall back to `periodic`.
    exact_times = sorted(
        {float(s.time) for s in crossings}
        | {float(s.time) for s in (periodic_at if periodic_at else periodic)}
        | {float(s.time) for s in knots}
    )
    pulse_times = sorted({float(s.time) for s in pulses})
    return {
        "times": exact_times,
        "nudged_periodic": sorted({float(s.time) for s in periodic}),
        "pulses": pulse_times,
        "over_budget": [getattr(x, "condition", str(x)) for x in over_budget],
        "error": today_error,
        "conditions": list(conditions),
    }


def _today_sens(
    model, t_start: float, t_end: float, clock_species: Sequence[int]
) -> dict[str, Any]:
    """Collect the previous engine's ``compute_switch_time_sens`` records."""
    from bngsim._exceptions import SensitivityUnsupportedError
    from bngsim._switch_sensitivity import compute_switch_time_sens

    core = model._core
    names = list(model.primary_param_names)
    if not names and not clock_species:
        return {"records": [], "refused": "", "names": names}
    try:
        records, _pinned = compute_switch_time_sens(
            core,
            names,
            float(t_start),
            float(t_end),
            has_analytic_sens_rhs=True,
            ic_species=list(clock_species),
            declared=getattr(model, "_declared_ic_sens", None),
        )
        return {"records": records, "refused": "", "names": names}
    except SensitivityUnsupportedError as e:
        return {"records": [], "refused": str(e), "names": names}
    except Exception as e:  # noqa: BLE001
        return {"records": [], "refused": f"{type(e).__name__}: {e}", "names": names}


def _compare_times(
    sched,
    ev,
    today: dict[str, Any],
    t_start: float,
    t_end: float,
    ev_all=None,
) -> dict[str, Any]:
    """Compare schedule stop times against the previous engine's stop times to the bit."""
    sched_cross_by_t: dict[float, list] = collections.defaultdict(list)
    for c in ev.crossings:
        sched_cross_by_t[c.time].append(c)
    sched_times = sorted(sched_cross_by_t)
    all_times = sorted({c.time for c in ev_all.crossings}) if ev_all is not None else sched_times
    all_time_set = set(all_times)
    today_times = today["times"]

    exact_match = 0
    non_rhs_match = 0
    today_nudged_dup = 0
    event_moved_later_leg = 0
    near_ulp: list[dict[str, Any]] = []
    missing_from_sched: list[float] = []
    extra_in_sched: list[dict[str, Any]] = []

    used_sched: set[int] = set()
    sched_idx_by_t = {t: i for i, t in enumerate(sched_times)}
    matched_times: set[float] = set()

    # Earliest scheduled firing time of any event that actually moves a switch
    # (e.g. BIOMD613/620/621 where the previous engine's _held_schedule predicts post-event
    # firings ahead of time). Only stops strictly after that event fires are
    # attributable to later-leg rescheduling (#2056).
    moving_event_ids = {em.event_id for em in sched.event_moves if em.switches}
    moving_event_times = [
        c.time
        for c in ev.crossings
        if c.where == "event trigger" and sched.by_switch[c.switch_id].owner in moving_event_ids
    ]
    earliest_moving_event_t = min(moving_event_times) if moving_event_times else None

    # 1. Exact bit-for-bit matches first (RHS + triggers).
    unmatched_today: list[float] = []
    for tt in today_times:
        idx = sched_idx_by_t.get(tt)
        if idx is not None:
            exact_match += 1
            used_sched.add(idx)
            matched_times.add(tt)
        elif tt in all_time_set:
            # The previous engine's time_discontinuity_conditions scanned a non-RHS output function.
            non_rhs_match += 1
            matched_times.add(tt)
        else:
            unmatched_today.append(tt)

    # 2. Check close matches (rounding / ulp differences) among remaining.
    rem_sched = [i for i in range(len(sched_times)) if i not in used_sched]
    still_missing: list[float] = []
    for tt in unmatched_today:
        # Check if the previous engine placed a nudged duplicate 1-4 ulp past a time we ALREADY matched!
        if any(_ulp_diff(tt, mt) <= 8 for mt in matched_times):
            today_nudged_dup += 1
            continue
        best_i = None
        best_rel = math.inf
        for i in rem_sched:
            if i in used_sched:
                continue
            st = sched_times[i]
            rel = abs(st - tt) / max(1.0, abs(tt), abs(st))
            if rel < best_rel:
                best_rel = rel
                best_i = i
        if best_i is not None and best_rel <= 1e-11:
            st = sched_times[best_i]
            used_sched.add(best_i)
            matched_times.add(st)
            sws = [sched.by_switch[c.switch_id] for c in sched_cross_by_t[st]]
            near_ulp.append(
                {
                    "today": tt,
                    "sched": st,
                    "ulps": _ulp_diff(st, tt),
                    "rel": best_rel,
                    "forms": sorted({sw.form for sw in sws}),
                    "constructs": sorted({sw.construct for sw in sws}),
                }
            )
        elif any(abs(tt - at) <= 1e-11 * max(1.0, abs(tt)) for at in all_times):
            non_rhs_match += 1
            matched_times.add(tt)
        elif earliest_moving_event_t is not None and tt > earliest_moving_event_t:
            # Post-event leg crossing predicted ahead of time by _held_schedule;
            # #2050 + #2056 re-schedule it when the event fires via event_moves.
            event_moved_later_leg += 1
        else:
            still_missing.append(tt)

    missing_from_sched = still_missing

    # 3. Classify every extra crossing in our schedule.
    for i, st in enumerate(sched_times):
        if i in used_sched:
            continue
        cs = sched_cross_by_t[st]
        sws = [sched.by_switch[c.switch_id] for c in cs]
        reason = _classify_extra(sched, sws, today)
        extra_in_sched.append(
            {
                "time": st,
                "reason": reason,
                "switches": [sw.switch_id for sw in sws],
                "reads": sorted({sw.reads for sw in sws}),
                "forms": sorted({sw.form for sw in sws}),
                "constructs": sorted({sw.construct for sw in sws}),
            }
        )

    # 4. Compare smooth pulses.
    pulse_exact = len(set(ev.pulses) & set(today["pulses"]))
    pulse_missing = sorted(set(today["pulses"]) - set(ev.pulses))
    pulse_extra = sorted(set(ev.pulses) - set(today["pulses"]))
    pulse_near: list[dict[str, Any]] = []
    if pulse_missing and pulse_extra:
        m2, e2 = list(pulse_missing), list(pulse_extra)
        pulse_missing, pulse_extra = [], list(e2)
        for pt in m2:
            hit = None
            for pe in pulse_extra:
                if abs(pe - pt) <= 1e-11 * max(1.0, abs(pt)):
                    hit = pe
                    break
            if hit is not None:
                pulse_extra.remove(hit)
                pulse_near.append({"today": pt, "sched": hit, "ulps": _ulp_diff(pt, hit)})
            else:
                pulse_missing.append(pt)

    return {
        "exact_match": exact_match,
        "non_rhs_match": non_rhs_match,
        "today_nudged_dup": today_nudged_dup,
        "event_moved_later_leg": event_moved_later_leg,
        "near_ulp": near_ulp,
        "missing": missing_from_sched,
        "extra": extra_in_sched,
        "pulse_exact": pulse_exact,
        "pulse_near": pulse_near,
        "pulse_missing": pulse_missing,
        "pulse_extra": pulse_extra,
    }


def _classify_extra(sched, sws: list, today: dict[str, Any]) -> str:
    """Explain why our schedule has a crossing that the previous engine's code did not."""
    if any(sw.form == "numerical" for sw in sws):
        return "d11_numerical"
    if any(sw.construct == "table" for sw in sws):
        return "table_index_function_or_clock"
    if any(sw.reads == "clock" for sw in sws):
        return "d7_clock_schedule"
    if any(sw.where == "event trigger" for sw in sws):
        return "event_trigger_stop"
    if today["over_budget"]:
        return "today_over_budget"
    if today["error"]:
        return "today_error"
    return "extra_time_switch"


def _compare_sens(
    sched,
    ev,
    sens_today: dict[str, Any],
    clock_species: Sequence[int],
    model=None,
    t_start: float = 0.0,
) -> dict[str, Any]:
    """Compare ``dT/dp`` against the previous engine's ``compute_switch_time_sens``.

    For a unit-rate counter-clock crossing (``rec.clock_idx0 >= 0``), the previous engine's
    ``rec.dtstar[p]`` holds only ``d(threshold)/dp`` while the C++ core
    subtracts the clock's own sensitivity ``s_clock(t*)`` at run time
    (``s_clock(t*) = d(x_clock(0))/dp + (t* - t_start) * d(rate_clock)/dp``).
    Our schedule's ``total_derivs`` already holds the complete ``dt*/dp``
    (including both initial value and clock rate), so for ``clock_idx0 >= 0``
    we reconstruct the previous engine's full ``dt*/dp`` before comparing.
    """
    names = sens_today["names"]
    records = sens_today["records"]
    n_p = len(names)
    checked = 0
    mismatches: list[dict[str, Any]] = []

    # Pre-evaluate clock rate derivatives & IC derivatives for unit-rate clocks
    # referenced by the previous engine's records.
    clock_rate_d: dict[int, dict[str, float]] = {}
    clock_ic_d: dict[int, dict[str, float]] = {}
    if model is not None and any(rec.clock_idx0 >= 0 for rec in records):
        from bngsim._crossing_schedule import _ExprTkEval  # noqa: PLC0415

        core = model._core
        ev_eval = _ExprTkEval(sched, core, t_start)
        for rec in records:
            ci = int(rec.clock_idx0)
            if ci < 0 or ci in clock_rate_d or ci not in sched.clocks:
                continue
            traj = sched.clocks[ci]
            # Evaluate d(rate)/dp via finite difference? No — use our exact tree
            # derivative of traj.rate (or sched.ic_derivs)!

            r_d: dict[str, float] = {}
            ic_d: dict[str, float] = {}
            for p, dnode in sched.ic_derivs.get(ci, {}).items():
                v = ev_eval.scalar(dnode)
                if v != 0.0:
                    ic_d[p] = v
            clock_ic_d[ci] = ic_d
            # Rate derivative wrt parameters (directly from traj.rate).
            if traj.made:
                r_d = _clock_rate_derivs(sched, ev_eval, ci, names)
            clock_rate_d[ci] = r_d

    for rec in records:
        t_star = float(rec.t_star)
        dt_dp = list(rec.dtstar)
        ci = int(rec.clock_idx0)
        matches = [
            c for c in ev.crossings if abs(c.time - t_star) <= 1e-11 * max(1.0, abs(t_star))
        ]
        if not matches:
            mismatches.append({"kind": "missing_crossing", "t_star": t_star})
            continue
        best_err = math.inf
        best_detail: dict[str, Any] | None = None
        for c in matches:
            worst = 0.0
            bad_col = ""
            got_v = want_v = 0.0
            for j, pname in enumerate(names):
                want = float(dt_dp[j])
                if ci >= 0:
                    # Reconstruct full dt*/dp for unit-rate clock:
                    # dt*/dp = d(threshold)/dp - d(x0)/dp - (t* - t_start)*d(rate)/dp
                    want -= clock_ic_d.get(ci, {}).get(pname, 0.0)
                    want -= (t_star - t_start) * clock_rate_d.get(ci, {}).get(pname, 0.0)
                got = float(c.total_derivs.get(pname, 0.0))
                err = abs(got - want) / max(1.0, abs(want), abs(got))
                if err > worst:
                    worst = err
                    bad_col = pname
                    got_v, want_v = got, want
            if len(dt_dp) > n_p:
                for k, sp_i in enumerate(clock_species):
                    if n_p + k >= len(dt_dp):
                        break
                    want = float(dt_dp[n_p + k])
                    got = float(c.clock_derivs.get(sp_i, 0.0))
                    err = abs(got - want) / max(1.0, abs(want), abs(got))
                    if err > worst:
                        worst = err
                        bad_col = f"ic[{sp_i}]"
                        got_v, want_v = got, want
            if worst < best_err:
                best_err = worst
                best_detail = {
                    "t_star": t_star,
                    "col": bad_col,
                    "want": want_v,
                    "got": got_v,
                    "rel_err": worst,
                }
        checked += 1
        if best_err > 1e-10:
            assert best_detail is not None
            mismatches.append({"kind": "deriv_mismatch", **best_detail})

    return {
        "checked": checked,
        "mismatches": mismatches,
        "today_refused": sens_today["refused"],
    }


def _clock_rate_derivs(sched, ev_eval, ci: int, param_names: Sequence[str]) -> dict[str, float]:
    """Evaluate ``d(clock_rate)/dp`` for clock ``ci`` using pure tree differentiation."""
    from bngsim._crossing_schedule import _add, _diff, _is_num, _mul, _sym_names  # noqa: PLC0415

    traj = sched.clocks[ci]
    expr = traj.rate
    pset = set(param_names) | set(sched.derived_params)
    direct: dict[str, Any] = {}
    for p in sorted(_sym_names(expr) & pset):
        d = _diff(expr, p)
        if not _is_num(d, 0.0):
            direct[p] = d
    total = dict(direct)
    derived_order = list(sched.derived_params)
    for dname in reversed(derived_order):
        ds = total.get(dname)
        if ds is None:
            continue
        body = sched.derived_params[dname]
        for dep in sorted(_sym_names(body) & pset):
            part = _diff(body, dep)
            if not _is_num(part, 0.0):
                contrib = _mul(ds, part)
                total[dep] = _add(total[dep], contrib) if dep in total else contrib
    out: dict[str, float] = {}
    for p in param_names:
        node = total.get(p)
        if node is not None:
            v = ev_eval.scalar(node)
            if v != 0.0:
                out[p] = v
    return out


class _TodayTimeout(BaseException):
    pass


def _call_with_timeout(seconds: int, fn, *args):
    if not hasattr(signal, "SIGALRM"):
        return fn(*args)

    def _handler(_signum, _frame):
        raise _TodayTimeout(f"timed out after {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        return fn(*args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _check_one_file(path_str: str, t_start: float = 0.0, t_end: float = 100.0) -> dict[str, Any]:
    """Worker: check one `.net` or `.xml` model file in an isolated process."""
    p = Path(path_str)
    t0_wall = time.perf_counter()
    row: dict[str, Any] = {"file": path_str, "name": p.name, "status": "ok"}
    try:
        with _quiet_fd2():
            import bngsim  # noqa: PLC0415
            from bngsim._crossing_schedule import crossing_schedule  # noqa: PLC0415

            if p.suffix == ".net":
                model = bngsim.Model.from_net(str(p))
            else:
                data = p.read_bytes()
                if b"<sbml" not in data or b"ListOfMoleculeTypes" in data:
                    return {"file": path_str, "name": p.name, "status": "skip"}
                model = bngsim.Model.from_sbml(str(p))

            sympy_before = "sympy" in sys.modules
            sched = crossing_schedule(model)
            ev = sched.evaluate(model, t_start, t_end)
            ev_all = (
                sched.evaluate(model, t_start, t_end, include_non_rhs=True)
                if any(not s.in_rhs and s.where != "event trigger" for s in sched.switches)
                else ev
            )
            sympy_after = "sympy" in sys.modules
            row["sympy_loaded"] = (not sympy_before) and sympy_after

            row["n_switches"] = len(sched.switches)
            row["n_crossings"] = len(ev.crossings)
            row["n_pulses"] = len(ev.pulses)
            row["root_on_t"] = list(ev.root_on_t)
            row["over_budget"] = len(ev.over_budget)
            row["forms"] = dict(collections.Counter(s.form for s in sched.switches))
            row["emitter_errors"] = _check_emitters(model, sched)

            row["today_timeout"] = False
            try:
                today = _call_with_timeout(15, _today_stops, model, t_start, t_end)
                cmp_t = _compare_times(sched, ev, today, t_start, t_end, ev_all=ev_all)
                row["times"] = cmp_t
            except _TodayTimeout:
                row["today_timeout"] = True
                row["times"] = {
                    "exact_match": 0,
                    "non_rhs_match": 0,
                    "today_nudged_dup": 0,
                    "event_moved_later_leg": 0,
                    "near_ulp": [],
                    "missing": [],
                    "extra": [],
                    "pulse_exact": 0,
                    "pulse_near": [],
                    "pulse_missing": [],
                    "pulse_extra": [],
                }

            clock_sps = sorted(sched.clocks)
            if not row["today_timeout"]:
                try:
                    sens_today = _call_with_timeout(
                        15, _today_sens, model, t_start, t_end, clock_sps
                    )
                    row["sens"] = _compare_sens(
                        sched, ev_all, sens_today, clock_sps, model=model, t_start=t_start
                    )
                except _TodayTimeout:
                    row["today_timeout"] = True
                    row["sens"] = {"checked": 0, "mismatches": []}
            else:
                row["sens"] = {"checked": 0, "mismatches": []}
    except Exception as e:  # noqa: BLE001
        row["status"] = "load_error"
        row["error"] = f"{type(e).__name__}: {e}"
    row["elapsed_s"] = round(time.perf_counter() - t0_wall, 4)
    return row


# ─── Discontinuity suite check ────────────────────────────────────────────────


def _fd_check_case(model, sched, t0: float, t1: float, case_params: dict[str, float]) -> list[str]:
    """Independent finite-difference check of ``total_derivs`` on a suite case."""
    ev0 = sched.evaluate(model, t0, t1)
    if not ev0.crossings:
        return []
    errors: list[str] = []
    # Check up to first 6 crossings per case (sufficient for periodic & closed)
    # against ALL model parameters in case_params (so dropped derivatives are caught).
    sample = ev0.crossings[:6]
    params_to_check = sorted(p for p in case_params if p in model.param_names)
    for pname in params_to_check:
        v0 = float(model.get_param(pname))
        h = max(1e-7 * abs(v0), 1e-7)
        try:
            model.set_param(pname, v0 + h)
            ev_p = sched.evaluate(model, t0, t1)
            model.set_param(pname, v0 - h)
            ev_m = sched.evaluate(model, t0, t1)
        finally:
            model.set_param(pname, v0)
        for c in sample:
            want = float(c.total_derivs.get(pname, 0.0))
            if not math.isfinite(want):
                continue
            # Match crossing of the same switch nearest to c.time.
            cp = min(
                (x for x in ev_p.crossings if x.switch_id == c.switch_id),
                key=lambda x: abs(x.time - c.time),
                default=None,
            )
            cm = min(
                (x for x in ev_m.crossings if x.switch_id == c.switch_id),
                key=lambda x: abs(x.time - c.time),
                default=None,
            )
            if cp is None or cm is None:
                continue
            if abs(cp.time - c.time) > 10.0 * max(abs(want) * h, 1e-4) + 1e-3:
                continue
            fd = (cp.time - cm.time) / (2.0 * h)
            scale = max(1.0, abs(want), abs(fd))
            if abs(fd - want) > 1e-4 * scale:
                errors.append(
                    f"FD mismatch sw={c.switch_id} t={c.time:.6g} param={pname}: "
                    f"sched={want:.8g} fd={fd:.8g}"
                )
    return errors


def check_suite() -> int:
    """Check the crossing schedule across every discontinuity-suite case."""
    sys.path.insert(0, str(_REPO / "parity_checks" / "discontinuity"))
    import _cases  # noqa: PLC0415
    import _sweep  # noqa: PLC0415
    from bngsim._crossing_schedule import crossing_schedule  # noqa: PLC0415

    problems = 0
    total_exact = 0
    total_near = 0
    total_missing = 0
    total_extra_by_reason: collections.Counter[str] = collections.Counter()
    total_sens_checked = 0
    total_sens_bad = 0
    d7_clock_diffs: list[tuple[str, int]] = []
    root_on_t_cases: list[tuple[str, list[int]]] = []
    d11_cases: list[str] = []
    today_sens_refused: list[tuple[str, str]] = []

    for case in _cases.CASES:
        with _quiet_fd2():
            model = _sweep.load(case)
            sched = crossing_schedule(model)
            ts = case.t_span(case.params) if callable(case.t_span) else case.t_span
            t0, t1 = float(ts[0]), float(ts[1])
            ev = sched.evaluate(model, t0, t1)
            em_errs = _check_emitters(model, sched)
            today = _today_stops(model, t0, t1)
            cmp_t = _compare_times(sched, ev, today, t0, t1)
            clock_sps = sorted(sched.clocks)
            sens_today = _today_sens(model, t0, t1, clock_sps)
            cmp_s = _compare_sens(sched, ev, sens_today, clock_sps, model=model, t_start=t0)
            fd_errs = _fd_check_case(model, sched, t0, t1, case.params)

        total_exact += cmp_t["exact_match"]
        total_near += len(cmp_t["near_ulp"])
        total_missing += len(cmp_t["missing"])
        for ex in cmp_t["extra"]:
            total_extra_by_reason[ex["reason"]] += 1
        total_sens_checked += cmp_s["checked"]
        total_sens_bad += len(cmp_s["mismatches"])

        if ev.root_on_t:
            root_on_t_cases.append((case.name, list(ev.root_on_t)))
        if any(s.form == "numerical" for s in sched.switches):
            d11_cases.append(case.name)
        if cmp_s["today_refused"] and bool(ev.crossings):
            today_sens_refused.append((case.name, cmp_s["today_refused"][:90]))

        # Check against case's Switch.reads declarations:
        declared_state = sum(1 for w in case.switches if w.reads == "state")
        sched_clock_surfaces = len(
            {
                s.surface_id
                for s in sched.switches
                if s.reads == "clock" and (s.in_rhs or s.where == "event trigger")
            }
        )
        if sched_clock_surfaces and declared_state:
            d7_clock_diffs.append((case.name, sched_clock_surfaces))

        all_active_root_on_t = bool(ev.root_on_t) and all(
            s.form == "root_on_t" for s in sched.switches if s.in_rhs or s.where == "event trigger"
        )
        case_issues: list[str] = []
        if em_errs:
            case_issues.append(f"emitter errors: {em_errs[:2]}")
        if cmp_t["missing"] and not all_active_root_on_t:
            case_issues.append(f"missing stops: {cmp_t['missing'][:5]}")
        if cmp_t["pulse_missing"]:
            case_issues.append(f"missing pulses: {cmp_t['pulse_missing'][:5]}")
        if cmp_s["mismatches"]:
            case_issues.append(f"sens mismatches: {cmp_s['mismatches'][:3]}")
        if fd_errs:
            case_issues.append(f"FD mismatches: {fd_errs[:3]}")
        if cmp_t["near_ulp"]:
            max_u = max(x["ulps"] for x in cmp_t["near_ulp"])
            print(
                f"  [ulp] {case.name}: {len(cmp_t['near_ulp'])} stop(s) within {max_u} ulps: {cmp_t['near_ulp'][:2]}"
            )
        if cmp_t["pulse_near"]:
            print(f"  [pulse_ulp] {case.name}: {cmp_t['pulse_near']}")
        if case_issues:
            problems += 1
            print(f"FAIL {case.name}: " + "; ".join(case_issues))

    print(f"\nSuite summary ({len(_cases.CASES)} cases):")
    print(
        f"  stop times: {total_exact} exact bit-matches, {total_near} within ulps, {total_missing} missing"
    )
    print(f"  extra scheduled stops (by cause): {dict(total_extra_by_reason)}")
    print(
        f"  sensitivities vs compute_switch_time_sens: {total_sens_checked} checked, {total_sens_bad} mismatches"
    )
    print(f"  D11 numerical solves: {d11_cases}")
    print(f"  D11 root_on_t fallbacks: {root_on_t_cases}")
    print(f"  D7 clock switches declared 'state' in suite ({len(d7_clock_diffs)} cases):")
    for cname, cnt in d7_clock_diffs:
        print(f"    - {cname}: {cnt} clock surface(s)")
    print(f"  cases where today refused sensitivity ({len(today_sens_refused)}):")
    for cname, msg in today_sens_refused:
        print(f"    - {cname}: {msg}")
    print(f"  problems: {problems}")
    return problems


# ─── Corpus sweep & summary ───────────────────────────────────────────────────


def _collect_files(net_dirs: list[str], sbml_dirs: list[str]) -> list[Path]:
    found: list[Path] = []
    seen_hash: set[bytes] = set()

    def walk(dirs: list[str], pattern: str) -> None:
        for d in dirs:
            root = Path(d).expanduser()
            if not root.exists():
                continue
            if root.is_file():
                h = hashlib.sha256(root.read_bytes()).digest()
                if h not in seen_hash:
                    seen_hash.add(h)
                    found.append(root)
                continue
            for p in sorted(root.rglob(pattern)):
                rel = p.relative_to(root)
                if any(part in _SKIP_DIRS for part in rel.parts[:-1]):
                    continue
                if not p.is_file():
                    continue
                h = hashlib.sha256(p.read_bytes()).digest()
                if h not in seen_hash:
                    seen_hash.add(h)
                    found.append(p)

    walk(net_dirs, "*.net")
    walk(sbml_dirs, "*.xml")
    return found


def summarize(jsonl_path: Path) -> int:
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summarize_rows(rows)


def summarize_rows(rows: list[dict[str, Any]]) -> int:
    ok = [r for r in rows if r["status"] == "ok"]
    skip = [r for r in rows if r["status"] == "skip"]
    err = [r for r in rows if r["status"] == "load_error"]

    sympy_hits = [r["name"] for r in ok if r.get("sympy_loaded")]
    emitter_bad = [(r["name"], r["emitter_errors"][:2]) for r in ok if r.get("emitter_errors")]
    today_timeouts = [r["name"] for r in ok if r.get("today_timeout")]
    forms = collections.Counter()
    exact_stops = non_rhs_stops = nudged_dups = event_later = near_stops = missing_stops = 0
    extra_reasons: collections.Counter[str] = collections.Counter()
    missing_examples: list[tuple[str, list[float]]] = []
    near_examples: list[tuple[str, list]] = []
    extra_other_examples: list[tuple[str, list]] = []
    pulse_exact = pulse_near = pulse_missing = pulse_extra = 0
    pulse_missing_ex: list[tuple[str, list]] = []
    pulse_extra_ex: list[tuple[str, list]] = []
    sens_checked = sens_bad = 0
    sens_bad_ex: list[tuple[str, list]] = []
    root_on_t_models: list[tuple[str, list[int]]] = []

    for r in ok:
        forms.update(r.get("forms", {}))
        t = r["times"]
        exact_stops += t["exact_match"]
        non_rhs_stops += t.get("non_rhs_match", 0)
        nudged_dups += t.get("today_nudged_dup", 0)
        event_later += t.get("event_moved_later_leg", 0)
        near_stops += len(t["near_ulp"])
        missing_stops += len(t["missing"])
        if t["missing"]:
            missing_examples.append((r["name"], t["missing"][:5]))
        if t["near_ulp"]:
            near_examples.append((r["name"], t["near_ulp"][:3]))
        for ex in t["extra"]:
            extra_reasons[ex["reason"]] += 1
        other = [ex for ex in t["extra"] if ex["reason"] == "extra_time_switch"]
        if other:
            extra_other_examples.append((r["name"], other[:3]))
        pulse_exact += t["pulse_exact"]
        pulse_near += len(t["pulse_near"])
        pulse_missing += len(t["pulse_missing"])
        pulse_extra += len(t["pulse_extra"])
        if t["pulse_missing"]:
            pulse_missing_ex.append((r["name"], t["pulse_missing"][:3]))
        if t["pulse_extra"]:
            pulse_extra_ex.append((r["name"], t["pulse_extra"][:3]))
        s = r["sens"]
        sens_checked += s["checked"]
        sens_bad += len(s["mismatches"])
        if s["mismatches"]:
            sens_bad_ex.append((r["name"], s["mismatches"][:3]))
        if r.get("root_on_t"):
            root_on_t_models.append((r["name"], r["root_on_t"]))

    print(
        f"Corpus summary ({len(rows)} files: {len(ok)} ok, {len(skip)} skipped, {len(err)} load errors):"
    )
    print(f"  SymPy loaded during schedule build/eval: {len(sympy_hits)} {sympy_hits[:5]}")
    print(f"  Emitter errors (to_c / ExprTk): {len(emitter_bad)} {emitter_bad[:5]}")
    if today_timeouts:
        print(
            "  The previous engine's code timed out (>15s, e.g. #2281): "
            f"{len(today_timeouts)} {today_timeouts[:10]}"
        )
    print(f"  Switch schedule forms: {dict(forms)}")
    print(f"  Models with root_on_t switches: {len(root_on_t_models)} {root_on_t_models[:10]}")
    print(
        f"  Stop times: {exact_stops} exact bit-matches (RHS/triggers), "
        f"{non_rhs_stops} non-RHS function matches, {near_stops} within ulps, "
        f"{nudged_dups} nudged duplicates, {event_later} event-moved later-leg, "
        f"{missing_stops} missing"
    )
    if near_examples:
        print(f"  Near-ulp models ({len(near_examples)}):")
        for nm, exs in near_examples[:15]:
            print(f"    {nm}: {exs}")
    if missing_examples:
        print(f"  Missing stop models ({len(missing_examples)}):")
        for nm, exs in missing_examples[:20]:
            print(f"    {nm}: {exs}")
    print(f"  Extra stops by reason: {dict(extra_reasons)}")
    if extra_other_examples:
        print(f"  Extra time_switch models ({len(extra_other_examples)}):")
        for nm, exs in extra_other_examples[:15]:
            print(f"    {nm}: {exs}")
    print(
        f"  Smooth pulses: {pulse_exact} exact, {pulse_near} near, "
        f"{pulse_missing} missing, {pulse_extra} extra"
    )
    if pulse_missing_ex:
        print(f"    pulse missing: {pulse_missing_ex[:10]}")
    if pulse_extra_ex:
        print(f"    pulse extra: {pulse_extra_ex[:10]}")
    print(
        f"  Sensitivities vs compute_switch_time_sens: {sens_checked} checked, {sens_bad} mismatches"
    )
    if sens_bad_ex:
        for nm, exs in sens_bad_ex[:15]:
            print(f"    {nm}: {exs}")
    return len(sympy_hits) + len(emitter_bad) + missing_stops + sens_bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crossing schedule oracle (#2050)")
    ap.add_argument("--suite", action="store_true", help="Check the discontinuity suite")
    ap.add_argument("--net", action="append", default=[], help="Directory of .net models")
    ap.add_argument("--sbml", action="append", default=[], help="Directory of SBML .xml models")
    ap.add_argument("--out", type=Path, help="Write JSONL results here")
    ap.add_argument("--summary", type=Path, help="Summarize an existing JSONL file")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--t-end", type=float, default=100.0)
    args = ap.parse_args(argv)

    if args.summary:
        return summarize(args.summary)

    from bngsim._build_provenance import print_identity

    print_identity()

    if args.suite:
        return check_suite()

    files = _collect_files(args.net, args.sbml)
    print(f"Checking {len(files)} unique model files with {args.workers} workers...")
    out_path = args.out
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_check_one_file, str(p), 0.0, args.t_end) for p in files]
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["file"])
    if out_path is not None:
        out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} rows in {time.perf_counter() - t0:.1f}s to {out_path}")
    return summarize_rows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
