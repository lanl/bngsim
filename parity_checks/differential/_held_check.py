"""The held engine and the one before it (issues #2053 and #2060, of #1781).

``Simulator(model)`` runs a model on the held engine (``bngsim._held_engine``):
each switch a branch slot the engine sets at the crossings it schedules ahead
of the run. The engine that was the default before #2060, ``switches="live"``,
finds them as it goes. It is one more path that should give the base's answer,
and these are its two rows in the harness (``_differential.CHECKS``). They go
when that engine does (#2064).

=====================  ========================================  =====================
check                  path                                      reference
=====================  ========================================  =====================
``held_vs_live``       ``switches="live"``                       the base
``held_sens_vs_live``  the previous engine's sensitivity         the default's columns,
                       columns (and its state, against the       from a sensitivity run
                       base)                                     of the same parameters
=====================  ========================================  =====================

Both are judged by the harness's rule at the run's tolerance (the module
docstring of ``_differential``): the state species by species, by
``Base.compare``; each column series by series, by the same rule
(``bngsim._check.path_margins``), as :meth:`bngsim.Result.check` judges a
column. A run that gives the reference's answer to the bit says so in its row,
and needs no reruns to be judged.

What either engine refuses
--------------------------
A model, a call or a column the held engine does not take is refused by name
(``docs/development/integrator-contract.md``, Refusals). A model it refuses
has no base, so none of the harness's rows. Columns it refuses are
UNSUPPORTED in ``held_sens_vs_live``, counted by the refusal's code (the row's
``extra["code"]``, and its subclass in the report), and are not a finding: the
nightly's baseline makes a model whose columns ran and are now refused one. A
refusal is:

* a :class:`bngsim.NotSupportedError` (``held.*``);
* a :class:`bngsim.SensitivityUnsupportedError`, by type, as the harness
  takes one (``_differential._declined``);
* a :class:`bngsim.SimulationError` with one of the codes the contract names
  for a refusal of a run that cannot go on (:data:`REFUSAL_CODES`).

Any other failure of the held engine's sensitivity run is EXCEPTION, a finding,
unless the solver gives up on the previous engine too: then no engine has the
columns (BIOMD0000000451's are not finite at t = 0), and the row is SKIP, as
``sens_runs`` holds the failure. Where the previous engine does not run what
the held engine does, there is nothing to compare: SKIP, said why. A run past
the model's cap is TIMEOUT, its own row only: the two checks run last, after
``stable``. ``_differential.check_steady`` reads the same refusals.

Which columns
-------------
The parameters whose columns jump where a crossing moves with them (contract
G5: ``s⁺ = s⁻ + (f⁻ - f⁺)·τ``, ``τ = ∂t*/∂p``) are where the two engines can
differ, and the harness's own choice (``_differential.sens_params``, the
model's first knobs) misses them: in ``close_time``'s pulse the times are set
by ``on`` and ``D``, its fourth and fifth parameters. So the columns are the
first :data:`MAX_CROSSING_PARAMS` parameters a crossing of the run's window
moves (by the held engine's schedule, a nonzero ``∂t*/∂p``), then the
harness's own, none twice. No initial-value columns: the previous engine
refuses them on a model whose rate laws switch (its sensitivity right-hand
side is then CVODES' difference quotient, which has no parameter to move).

A row exactly on a crossing
---------------------------
On a row exactly on a crossing of the run's window, the held engine reports
the side after it (contract D1 (a)) for what it integrates: the species the
integrator carries, and their columns (G6). So does the previous engine at a
time crossing. A species an assignment gives (``species_is_fixed``), which can
read the switch, both engines report on the side the condition gives there
(D1, as revised for #2056), so on a time crossing it is judged too:
BIOMD0000000268's ``b_ser`` on its run's last row, t = 10, where its switch
``daytime <= 10`` crosses. On a clock's crossing the held engine reads the
condition with the clock on the crossing (D7), the previous engine with its
integrated clock, a rounding off it (``C <= 5`` at C = 5 + 1 ulp), so there
the two can both be right and differ: such a species is not judged on such a
row, and the row's note counts the rows. Its columns are judged on every row:
where its assignment reads a switch, neither engine gives it finite columns (no
output sensitivity is derived through the switch), so the two agree there.
Everything else is judged on every row: MODEL1708310001's crossings fall on
every row of its grid, and its wrong tumour size is still a difference.
"""

from __future__ import annotations

import types

import _differential as D
import numpy as np
from bngsim import _check

#: The codes of a plain ``SimulationError`` the contract names as a refusal
#: (``docs/development/integrator-contract.md``, Refusals): a branch not finite
#: on its surface or at a crossing (D8), chattering (D6), two switches whose
#: joint branch has more than one solution (D16), a rate that reads the joint
#: branch of two slides (D5), and a steady state whose branches do not settle
#: (D9).
REFUSAL_CODES = frozenset(
    {
        "solver.branch_not_finite",
        "solver.branch_not_unique",
        "solver.branches_not_settled",
        "solver.chattering",
        "solver.slide_not_unique",
    }
)
#: At most this many columns of parameters a crossing moves.
MAX_CROSSING_PARAMS = D.MAX_SENS_PARAMS


def refusal_code(e: BaseException) -> str | None:
    """The code of ``e`` where it is a refusal by name (the module docstring),
    else None. A refusal without a code is named by its type."""
    import bngsim

    code = getattr(e, "code", None) or None
    if isinstance(e, bngsim.NotSupportedError | bngsim.SensitivityUnsupportedError):
        return code or type(e).__name__
    if isinstance(e, bngsim.SimulationError) and code in REFUSAL_CODES:
        return code
    return None


def held_failed(e: Exception, extra: dict | None = None) -> D.Verdict:
    """The row of a run of the held engine that raised: TIMEOUT past the model's cap,
    UNSUPPORTED for a refusal by name, else EXCEPTION. Each carries the code,
    where it has one, in ``extra["code"]``."""
    if D._timed_out(e):
        return D._verdict_of(e)
    extra = dict(extra or {})
    code = refusal_code(e)
    if code is not None:
        extra["code"] = code
        return D.Verdict("unsupported", None, f"refused ({code}): {D._first_line(e)}", extra)
    extra["code"] = getattr(e, "code", None) or type(e).__name__
    return D.Verdict("exception", None, f"{type(e).__name__}: {D._first_line(e)}", extra)


def live_failed(e: Exception, extra: dict | None = None, what: str = "this model") -> D.Verdict:
    """The row where the previous engine did not run what the held engine ran:
    TIMEOUT past the model's cap, else SKIP, since there is nothing to compare."""
    if D._timed_out(e):
        return D._verdict_of(e)
    code = getattr(e, "code", None) or type(e).__name__
    note = f"the previous engine does not run {what} ({code}): {D._first_line(e)}"
    return D.Verdict("skip", None, note, dict(extra or {}))


def neither_ran(job: D.Job, params: list[str], e: Exception, extra: dict) -> D.Verdict | None:
    """The row where the solver gave up on the held engine's columns (``e``)
    and gives up on the previous engine's too: SKIP, since there is nothing to
    compare. None where ``e`` is no failure of the solver, or that engine runs
    the columns, or fails in another way."""
    if D._timed_out(e) or refusal_code(e) is not None or not D._solver_failed(e):
        return None
    try:
        D.run(job, switches="live", sensitivity_params=params)
    except Exception as live:  # noqa: BLE001 - judged below
        if D._timed_out(live):
            return D._verdict_of(live)
        if D._solver_failed(live):
            note = (
                f"neither engine runs these columns (held {e.code}, live {live.code}): "
                f"{D._first_line(e)}"
            )
            return D.Verdict("skip", None, note, dict(extra))
    return None


def _same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def _steps(result) -> int | None:
    n = (getattr(result, "solver_stats", None) or {}).get("n_steps")
    return None if n is None else int(n)


def check_held(base: D.Base) -> D.Verdict:
    """``held_vs_live``: the previous engine's plain run against the base."""
    try:
        result, _ = D.run(base.job, switches="live")
    except Exception as e:  # noqa: BLE001 - nothing to compare
        return live_failed(e)
    x = np.asarray(result.species, dtype=float)
    extra = {
        "slots": base.switch_slots,
        "steps": {"live": _steps(result), "held": base.n_steps},
    }
    if _same_bits(x, base.x):
        return D.Verdict("pass", 0.0, "the base to the bit", {**extra, "bits": True})
    either = on_crossings(base.job, result)
    v = base.compare(_judged(x, base.x, either))
    v.extra = {**v.extra, **extra, "bits": False}
    _say_rows(v, either)
    return v


def on_crossings(job: D.Job, result) -> np.ndarray:
    """The species of ``result`` that a row exactly on a crossing may report
    on either side (the module docstring), ``(n_times, n_species)``: a
    species an assignment gives, on a row on a clock's crossing in the held
    engine's schedule over the run's window."""
    import bngsim

    times = np.asarray(result.time, dtype=float)
    names = list(result.species_names)
    either = np.zeros((len(times), len(names)), dtype=bool)
    model = D.load(job.path)
    fixed = {
        n for n, f in zip(model.species_names, model._core.species_is_fixed, strict=True) if f
    }
    jumps = np.array([n in fixed for n in names], dtype=bool)
    if not jumps.any():
        return either
    sim = bngsim.Simulator(model, method="ode", **{**job.sim, "switches": "held"})
    held = sim._held
    if not held.slots:
        return either
    ev = held.schedule.evaluate(
        held.held._live,
        job.t_start,
        job.t_end,
        t_ref=job.t_start,
        state=list(held.model.get_state()),
        include_non_rhs=True,
        include_triggers=False,
        include_touches=True,
    )
    for c in ev.crossings:
        # On a time crossing both engines read the condition at the row's own
        # time (D1); only on a clock's can they differ (the module docstring).
        if held.held.table[c.switch_id].reads != "time":
            either[times == float(c.time)] |= jumps
    return either


def _judged(x, ref, either: np.ndarray | None) -> np.ndarray:
    """``x`` with the cells of ``either`` taken from ``ref``: not judged."""
    x = np.asarray(x, dtype=float)
    if either is None or not either.any() or x.shape != np.shape(ref) or x.shape != either.shape:
        return x
    return np.where(either, np.asarray(ref, dtype=float), x)


def _rows(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


def _say_rows(v: D.Verdict, either: np.ndarray) -> None:
    """Count, in ``v``'s note and extra, the rows on a crossing with cells
    not judged (:func:`on_crossings`)."""
    n = int(either.any(axis=1).sum()) if either.size else 0
    if n:
        v.extra = {**(v.extra or {}), "rows_on_crossings": n}
        v.note += (
            f"; {_rows(n)} exactly on a crossing, where a species an assignment gives may "
            f"read either side (contract D1), not judged there"
        )


def crossing_params(job: D.Job, candidates: list[str]) -> list[str]:
    """The parameters of ``candidates`` that move a crossing of a switch in
    the run's window, by the held engine's schedule (a finite, nonzero
    ``∂t*/∂p``), in the order of the crossings. Raises the held engine's
    refusal of the model."""
    import bngsim

    model = D.load(job.path)
    sim = bngsim.Simulator(model, method="ode", **{**job.sim, "switches": "held"})
    held = sim._held
    if not held.slots or not candidates:
        return []
    ev = held.schedule.evaluate(
        held.held._live,
        job.t_start,
        job.t_end,
        t_ref=job.t_start,
        state=list(held.model.get_state()),
        sens_params=list(candidates),
    )
    out: list[str] = []
    for c in sorted(ev.crossings, key=lambda c: float(c.time)):
        derivs = dict(c.total_derivs)
        for p in candidates:
            d = derivs.get(p, 0.0)
            if p not in out and np.isfinite(d) and d != 0.0:
                out.append(p)
    return out


def columns_of(job: D.Job) -> tuple[list[str], list[str]]:
    """The columns ``held_sens_vs_live`` asks for, and those of them a
    crossing moves (the module docstring)."""
    model = D.load(job.path)
    excluded = set(getattr(model, "compartment_size_params", None) or ())
    excluded |= set(getattr(model, "frozen_params", None) or ())
    candidates = [p for p in model.primary_param_names if p not in excluded]
    movers = crossing_params(job, candidates)[:MAX_CROSSING_PARAMS]
    return movers + [p for p in D.sens_params(model) if p not in movers], movers


def column_floors(result, atols: np.ndarray, rtol: float):
    """The floors each series of ``result``'s columns was held to, and the
    series the run gives as not finite by design: ``Result.check``'s own
    (``bngsim._check_sensitivity._Columns``), from the reference run."""
    from bngsim import _check_sensitivity

    ctx = types.SimpleNamespace(
        result=result,
        rtol=rtol,
        names=list(result.species_names),
        run=result.record["run"],
        atols=atols,
    )
    cols = _check_sensitivity._Columns(ctx)
    return cols.atol, cols.refused, cols.label


def column_margins(
    S: np.ndarray,
    S_ref: np.ndarray,
    S_tight: np.ndarray,
    S_loose: np.ndarray | None,
    floors: np.ndarray,
    rtol: float,
    judged: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each column series of ``S`` (``(n_times, n_species, n_columns)``)
    against ``S_ref``'s, by the harness's rule, read as ``Base.margin`` reads a
    species: its difference over its allowance, and over its peak (the larger
    of the two runs'), with the reference's move at a tenfold tighter
    tolerance (``S_tight``), or half its move at twice it (``S_loose``, or
    None), as its drift. A series the reference resolves and converges
    (a move of at most ``_check.TOLERANCE_MOVE`` of its peak) is held to its
    own allowance; any other in ``judged`` to the column's whole scale, with
    no drift of its own (``_check.path_margins``). A column with no series
    held to its own has no reference: it is not judged.

    Returns the ratios and relative differences, each ``(n_species,
    n_columns)``, and the columns with no reference."""
    S, S_ref = np.asarray(S, dtype=float), np.asarray(S_ref, dtype=float)
    n_t, n_sp, n_cols = S_ref.shape
    floors = np.asarray(floors, dtype=float).reshape(-1)
    judged = np.asarray(judged, dtype=bool).reshape(-1)

    def flat(a) -> np.ndarray:
        return np.asarray(a, dtype=float).reshape(n_t, n_sp * n_cols)

    d, peak = _check.differences(flat(S_ref), flat(S_ref))
    if S.shape == S_ref.shape:
        d, _ = _check.differences(flat(S), flat(S_ref))
        peak = np.maximum(peak, _check.differences(flat(S), flat(S))[1])
    else:
        d = np.full(n_sp * n_cols, np.inf)
    resolved = _check.resolved(peak, floors, rtol)
    d_tight, _ = _check.differences(flat(S_tight), flat(S_ref))
    converged = resolved & (_check.moves(d_tight, peak, floors) <= _check.TOLERANCE_MOVE)
    drift = np.where(np.isfinite(d_tight), d_tight, 0.0)
    if S_loose is not None:
        d_loose, _ = _check.differences(flat(S_loose), flat(S_ref))
        drift = _check.spread(drift, d_loose, peak)
    drift = np.where(converged, drift, 0.0)
    ratio = np.zeros(n_sp * n_cols)
    rel = np.zeros(n_sp * n_cols)
    no_reference = np.zeros(n_cols, dtype=bool)
    for j in range(n_cols):
        sl = slice(j, None, n_cols)
        own = converged[sl] & judged[sl]
        if not own.any():
            no_reference[j] = True
            continue
        r, q = _check.path_margins(
            d[sl], peak[sl], floors[sl], rtol, drift[sl], judged[sl], own=own
        )
        ratio[sl], rel[sl] = r, q
    return ratio.reshape(n_sp, n_cols), rel.reshape(n_sp, n_cols), no_reference


def _block(result) -> np.ndarray:
    from bngsim import _check_sensitivity

    return _check_sensitivity._block(result)


def held_sens(base: D.Base, params: list[str]):
    """The held engine's sensitivity run of ``params``: the one ``sens_runs``
    made where it asked for the same columns, else a run of its own. Raises its
    failure."""
    got = base.sens_runs.get(tuple(params))
    if got is None:
        try:
            got = D.run(base.job, sensitivity_params=params)[0]
        except Exception as e:
            if not D._timed_out(e):
                base.sens_runs[tuple(params)] = e
            raise
        base.sens_runs[tuple(params)] = got
    if isinstance(got, Exception):
        raise got
    return got


def check_held_sens(base: D.Base) -> D.Verdict:
    """``held_sens_vs_live``: the previous engine's columns against the held
    engine's, and its sensitivity run's state against the base."""
    job = base.job
    try:
        params, movers = columns_of(job)
    except Exception as e:  # noqa: BLE001 - the held engine refuses the model
        return held_failed(e)
    extra: dict = {"params": params, "movers": movers}
    if not params:
        return D.Verdict("skip", None, "no parameter to differentiate", extra)
    try:
        held = held_sens(base, params)
    except Exception as e:  # noqa: BLE001 - a refusal or a failure is the row
        return neither_ran(job, params, e, extra) or held_failed(e, extra)
    try:
        live, _ = D.run(job, switches="live", sensitivity_params=params)
    except Exception as e:  # noqa: BLE001 - nothing to compare
        return live_failed(e, extra, "these columns")
    S_ref, S = _block(held), _block(live)
    extra["steps"] = {"live": _steps(live), "held": _steps(held)}
    if _same_bits(S, S_ref) and _same_bits(live.species, held.species):
        return D.Verdict("pass", 0.0, "the default's columns to the bit", {**extra, "bits": True})
    extra["bits"] = False
    either = on_crossings(job, live)
    state = base.compare(_judged(live.species, base.x, either), "the state: ")
    _say_rows(state, either)
    floors, refused, label = column_floors(held, base.atols, job.rtol)
    try:
        tight = D.run(
            D.Job(**{**job.__dict__, "rtol": job.rtol / 10.0, "atol": job.atol / 10.0}),
            sensitivity_params=params,
        )[0]
    except Exception as e:  # noqa: BLE001 - no reference for the columns
        if D._timed_out(e):
            return D._verdict_of(e)
        note = (
            f"the columns: no reference: the default's at a tenfold tighter tolerance did not "
            f"complete ({type(e).__name__}: {D._first_line(e)[:150]}); {state.note}"
        )
        status = "diff" if state.status == "diff" else "skip"
        return D.Verdict(status, state.value, note, extra)
    loose = None
    f = _check.SPREAD_FACTOR
    try:
        loose = _block(
            D.run(
                D.Job(**{**job.__dict__, "rtol": job.rtol * f, "atol": job.atol * f}),
                sensitivity_params=params,
            )[0]
        )
    except Exception as e:  # noqa: BLE001 - the tighter run's drift stands
        if D._timed_out(e):
            return D._verdict_of(e)
    ratio, rel, no_ref = column_margins(S, S_ref, _block(tight), loose, floors, job.rtol, ~refused)
    n_unjudged = int(no_ref.sum())
    m = float(ratio.max()) if ratio.size else 0.0
    top = float(rel.max()) if rel.size else 0.0
    i, j = np.unravel_index(int(np.argmax(ratio)), ratio.shape) if ratio.size else (0, 0)
    worst = label(int(i), int(j)) if m > 0 else None
    extra.update(margin=m, worst=worst, state_margin=state.extra.get("margin"))
    if n_unjudged:
        extra["n_columns_unjudged"] = n_unjudged
    cols_note = f"the columns: {top:.2e} of a series' peak at most; the largest difference is "
    cols_note += f"{m:.2g} of its allowance" + (f" ({worst})" if worst else "")
    if n_unjudged:
        cols_note += (
            f"; {n_unjudged} of {len(no_ref)} not converged at the run's tolerance, not judged"
        )
    if "rows_on_crossings" in state.extra:
        extra["rows_on_crossings"] = state.extra["rows_on_crossings"]
    note = f"{cols_note}; {state.note}"
    if m > 1.0 or state.status == "diff":
        return D.Verdict("diff", max(top, state.value or 0.0), note, extra)
    if no_ref.all():
        return D.Verdict("skip", None, note, extra)
    return D.Verdict("pass", top, note, extra)


# ── The counts the PR and the gate read ─────────────────────────────────────


def counts(rows) -> dict[str, dict]:
    """The held checks' rows, ``(check, outcome, subclass)`` each, counted
    for each check: how many models agree (PASS), differ (DIFF), are refused
    by each code (UNSUPPORTED), and the rest by outcome, with an exception's
    code beside it."""
    out: dict[str, dict] = {
        c: {"agree": 0, "differ": 0, "refused": {}, "other": {}} for c in D.HELD_CHECKS
    }
    for check, outcome, subclass in rows:
        if check not in out:
            continue
        c = out[check]
        if outcome == "PASS":
            c["agree"] += 1
        elif outcome == "DIFF":
            c["differ"] += 1
        else:
            kind, key = (
                ("refused", subclass or "?")
                if outcome == "UNSUPPORTED"
                else (
                    "other",
                    f"{outcome} ({subclass})" if subclass else outcome,
                )
            )
            c[kind][key] = c[kind].get(key, 0) + 1
    for c in out.values():
        c["refused"] = dict(sorted(c["refused"].items()))
        c["other"] = dict(sorted(c["other"].items()))
    return out


def rows_of(payload: dict):
    """``(check, outcome, subclass)`` for every row of a differential report
    (``results``) or of its verdict file (``cases``, keyed ``model|check``)."""
    if "results" in payload:
        for r in payload["results"]:
            yield r.get("method", ""), r["outcome"], r.get("subclass")
    else:
        for key, rec in payload.get("cases", {}).items():
            yield key.rsplit("|", 1)[-1], rec["outcome"], rec.get("subclass")


def table(c: dict[str, dict]) -> str:
    """``counts``' result as a Markdown table, one row per check."""
    lines = [
        "| check | agree | differ | refused, by code | other |",
        "|---|---:|---:|---|---|",
    ]
    for check, k in c.items():
        refused = ", ".join(f"{n} {code}" for code, n in k["refused"].items()) or "0"
        other = ", ".join(f"{n} {what}" for what, n in k["other"].items()) or "0"
        lines.append(f"| `{check}` | {k['agree']} | {k['differ']} | {refused} | {other} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    """``python _held_check.py FILE...``: the held checks' counts in each
    differential report or verdict file, as a Markdown table."""
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("files", nargs="+", help="differential reports or verdict files")
    args = ap.parse_args(argv)
    for f in args.files:
        print(f"{f}\n\n{table(counts(rows_of(json.loads(Path(f).read_text()))))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
