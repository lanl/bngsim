"""The held engine against today's (issue #2053, phase 3.6 of #1781).

``Simulator(model, switches="held")`` runs a model on the held engine
(``bngsim._held_engine``): each switch a branch slot the engine sets at the
crossings it schedules ahead of the run, where today's engine finds them as
it goes. It is one more path that should give today's answer, and these are
its two rows in the harness (``_differential.CHECKS``):

=====================  ========================================  =====================
check                  path                                      reference
=====================  ========================================  =====================
``held_vs_live``       ``switches="held"``                       the base
``held_sens_vs_live``  the held engine's sensitivity columns     today's columns, from
                       (and its state, against the base)         a sensitivity run of
                                                                 the same parameters
=====================  ========================================  =====================

Both are judged by the harness's rule at the run's tolerance (the module
docstring of ``_differential``): the state species by species, by
``Base.compare``; each column series by series, by the same rule
(``bngsim._check.path_margins``), as :meth:`bngsim.Result.check` judges a
column. A run that gives today's answer to the bit says so in its row, and
needs no reruns to be judged.

What the held engine refuses
----------------------------
A model, a call or a column the held engine does not take yet is refused by
name (``docs/development/integrator-contract.md``, Refusals). Such a refusal
is UNSUPPORTED, counted by its code (the row's ``extra["code"]``, and its
subclass in the report), and is not a finding: the nightly's baseline makes a
model the held engine ran and now refuses one. A refusal is:

* a :class:`bngsim.NotSupportedError`: a model with events, or a switch on a
  counter clock or on the state, or another construct the engine does not
  take yet (``held.*``);
* a :class:`bngsim.SensitivityUnsupportedError`, by type, as the harness
  takes one (``_differential._declined``);
* a :class:`bngsim.SimulationError` with one of the codes the contract names
  for a refusal of a run that cannot go on (:data:`REFUSAL_CODES`).

Any other failure of the held run where today's ran is EXCEPTION, a finding.
A run past the model's cap is TIMEOUT, its own row only: the two checks run
last, after ``stable``.

Which columns
-------------
The parameters whose columns jump where a crossing moves with them (contract
G5: ``s⁺ = s⁻ + (f⁻ - f⁺)·τ``, ``τ = ∂t*/∂p``) are where the two engines can
differ, and the harness's own choice (``_differential.sens_params``, the
model's first knobs) misses them: in ``close_time``'s pulse the times are set
by ``on`` and ``D``, its fourth and fifth parameters. So the columns are the
first :data:`MAX_CROSSING_PARAMS` parameters a crossing of the run's window
moves (by the held engine's schedule, a nonzero ``∂t*/∂p``), then the
harness's own, none twice. No initial-value columns: today's engine refuses
them on a model whose rate laws switch (its sensitivity right-hand side is
then CVODES' difference quotient, which has no parameter to move), and a run
refused on today's engine has no reference.

A run of today's engine that refuses those columns leaves the held engine's
nothing to be judged against: SKIP, said why.

A row exactly on a crossing
---------------------------
On a row exactly on a crossing of the run's window, the held engine reports
the side after it, and today's engine the side the condition gives there
(contract D1 (a), G6): the two can both be right and differ. What can differ
there is what jumps there: a species the integrator does not carry
(``species_is_fixed``: an assignment's, which can read the switch), and the
columns the crossing moves (G5), with every column of such a species. Those
cells of such a row are not judged, and the row's note counts the rows. A
species the integrator carries is continuous across a time crossing (the held
engine takes no event), so it is judged on every row: MODEL1708310001's
crossings fall on every row of its grid, and its wrong tumour size is still a
difference.
"""

from __future__ import annotations

import types

import _differential as D
import numpy as np
from bngsim import _check

#: The codes of a plain ``SimulationError`` the contract names as a refusal
#: (``docs/development/integrator-contract.md``, Refusals): a branch not finite
#: on its surface or at a crossing (D8), chattering (D6), and two switches
#: whose joint branch has more than one solution (D16).
REFUSAL_CODES = frozenset(
    {"solver.branch_not_finite", "solver.chattering", "solver.branch_not_unique"}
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
    """The row of a held run that raised: TIMEOUT past the model's cap,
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


def _same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def _steps(result) -> int | None:
    n = (getattr(result, "solver_stats", None) or {}).get("n_steps")
    return None if n is None else int(n)


def check_held(base: D.Base) -> D.Verdict:
    """``held_vs_live``: the held engine's plain run against the base."""
    try:
        result, sim = D.run(base.job, switches="held")
    except Exception as e:  # noqa: BLE001 - a refusal or a failure is the row
        return held_failed(e)
    x = np.asarray(result.species, dtype=float)
    extra = {
        "slots": len(sim._held.slots),
        "steps": {"live": base.n_steps, "held": _steps(result)},
    }
    if _same_bits(x, base.x):
        return D.Verdict("pass", 0.0, "today's run to the bit", {**extra, "bits": True})
    either, _ = on_crossings(base.job, result)
    v = base.compare(_judged(x, base.x, either))
    v.extra = {**v.extra, **extra, "bits": False}
    _say_rows(v, either)
    return v


def on_crossings(
    job: D.Job, result, params: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """The cells of ``result`` that a row exactly on a crossing may report on
    either side (the module docstring): a mask of its species,
    ``(n_times, n_species)``, and with ``params``, of its columns,
    ``(n_times, n_species, n_params)``. The crossings are the held engine's
    schedule's over the run's window."""
    import bngsim

    times = np.asarray(result.time, dtype=float)
    names = list(result.species_names)
    state = np.zeros((len(times), len(names)), dtype=bool)
    cols = np.zeros((*state.shape, len(params)), dtype=bool) if params else None
    model = D.load(job.path)
    sim = bngsim.Simulator(model, method="ode", **{**job.sim, "switches": "held"})
    held = sim._held
    if not held.slots:
        return state, cols
    ev = held.schedule.evaluate(
        held.held._live,
        job.t_start,
        job.t_end,
        t_ref=job.t_start,
        state=list(held.model.get_state()),
        sens_params=list(params or ()) or None,
        include_non_rhs=True,
        include_triggers=False,
        include_touches=True,
    )
    fixed = {
        n for n, f in zip(model.species_names, model._core.species_is_fixed, strict=True) if f
    }
    jumps = np.array([n in fixed for n in names], dtype=bool)
    for c in ev.crossings:
        rows = times == float(c.time)
        if not rows.any():
            continue
        state[rows] |= jumps
        if cols is not None:
            derivs = dict(c.total_derivs)
            moved = np.array(
                [
                    p in c.kinks or not np.isfinite(derivs.get(p, 0.0)) or derivs.get(p, 0.0) != 0
                    for p in params
                ],
                dtype=bool,
            )
            cols[rows] |= jumps[:, None] | moved[None, :]
    return state, cols


def _judged(x, ref, either: np.ndarray | None) -> np.ndarray:
    """``x`` with the cells of ``either`` taken from ``ref``: not judged."""
    x = np.asarray(x, dtype=float)
    if either is None or not either.any() or x.shape != np.shape(ref) or x.shape != either.shape:
        return x
    return np.where(either, np.asarray(ref, dtype=float), x)


def _rows(n: int) -> str:
    return f"{n} row" if n == 1 else f"{n} rows"


def _say_rows(v: D.Verdict, either: np.ndarray, what: str = "species") -> None:
    """Count, in ``v``'s note and extra, the rows on a crossing whose
    ``what`` were not judged in the cells that may take either side."""
    n = int(either.reshape(len(either), -1).any(axis=1).sum()) if either.size else 0
    if n:
        v.extra = {**(v.extra or {}), f"rows_on_crossings_{what}": n}
        v.note += (
            f"; {_rows(n)} exactly on a crossing, where the {what} that jump there may "
            f"read either side (contract D1 (a)), not judged in those"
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
    (``bngsim._check_sensitivity._Columns``), from today's run."""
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


def live_sens(base: D.Base, params: list[str]):
    """Today's sensitivity run of ``params``: the one ``sens_runs`` made
    where it asked for the same columns, else a run of its own. Raises its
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
    """``held_sens_vs_live``: the held engine's columns against today's, and
    its sensitivity run's state against the base."""
    job = base.job
    try:
        params, movers = columns_of(job)
    except Exception as e:  # noqa: BLE001 - the held engine refuses the model
        return held_failed(e)
    extra: dict = {"params": params, "movers": movers}
    if not params:
        return D.Verdict("skip", None, "no parameter to differentiate", extra)
    try:
        live = live_sens(base, params)
    except Exception as e:  # noqa: BLE001 - no reference
        if D._timed_out(e):
            return D._verdict_of(e)
        code = getattr(e, "code", None) or type(e).__name__
        return D.Verdict(
            "skip",
            None,
            f"today's engine does not run these columns ({code}): {D._first_line(e)}",
            extra,
        )
    try:
        held, _ = D.run(job, switches="held", sensitivity_params=params)
    except Exception as e:  # noqa: BLE001 - a refusal or a failure is the row
        return held_failed(e, extra)
    S_ref, S = _block(live), _block(held)
    extra["steps"] = {"live": _steps(live), "held": _steps(held)}
    if _same_bits(S, S_ref) and _same_bits(held.species, live.species):
        return D.Verdict("pass", 0.0, "today's columns to the bit", {**extra, "bits": True})
    extra["bits"] = False
    either, either_cols = on_crossings(job, held, params)
    state = base.compare(_judged(held.species, base.x, either), "the state: ")
    _say_rows(state, either)
    S = _judged(S, S_ref, either_cols)
    floors, refused, label = column_floors(live, base.atols, job.rtol)
    try:
        tight = D.run(
            D.Job(**{**job.__dict__, "rtol": job.rtol / 10.0, "atol": job.atol / 10.0}),
            sensitivity_params=params,
        )[0]
    except Exception as e:  # noqa: BLE001 - no reference for the columns
        if D._timed_out(e):
            return D._verdict_of(e)
        note = (
            f"the columns: no reference: today's at a tenfold tighter tolerance did not "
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
    n_rows = int(either_cols.any(axis=(1, 2)).sum()) if either_cols is not None else 0
    if n_rows:
        extra["rows_on_crossings"] = n_rows
        cols_note += (
            f"; {_rows(n_rows)} exactly on a crossing, where the columns that jump there may "
            f"read either side (contract D1 (a)), not judged in those"
        )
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
