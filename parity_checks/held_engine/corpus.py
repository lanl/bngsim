"""The held engine against the previous engine, model by model (issue #2052).

``python corpus.py --net DIR --sbml DIR --out runs/held_engine.jsonl`` loads
every ``.net`` and SBML ``.xml`` under the directories and runs each model
twice from its initial state, over (0, 10) at 21 points with the default
tolerances: on the previous engine (``Simulator(model, switches="live")``) and
on the held engine, the default (``switches="held"``). A model with no switch
must give the previous engine's run to the bit, rows and solver counts alike; a model with time
switches is compared to tolerance, and the run's steps are kept. A model the
held engine refuses is a row with its code.

``--sens N`` makes each run a forward-sensitivity run, with columns for the
model's first N parameters and its first two species' initial values, and the
digests hold the columns too.

``--live-only`` runs the previous engine alone: its digests, compared with
``--against``, show whether a branch moved it. One row per model, written as it finishes; ``--summary
FILE`` reads a saved report again. Each model runs in a process of its own,
so one that fails to load or crashes is a row, not the end.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import logging
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

#: The run each model is given, on both engines.
T_SPAN, N_POINTS, TIMEOUT = (0.0, 10.0), 21, 60.0


def _feed(h, label: str, arr) -> None:
    import numpy as np

    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    h.update(label.encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())


def _digest(res) -> str:
    """The full float64 bytes of a run's rows, outputs, columns and solver
    counts."""
    h = hashlib.sha256()
    _feed(h, "t", res.time)
    _feed(h, "x", res.species)
    _feed(h, "obs", res.observables[:])
    try:
        _feed(h, "expr", res.expressions[:])
    except Exception:  # noqa: BLE001 - a model with no expressions
        h.update(b"expr:none")
    for name in (
        "sensitivities",
        "sensitivities_ic",
        "sensitivities_observables",
        "sensitivities_expressions",
        "sensitivities_observables_ic",
    ):
        if getattr(res, "has_" + name, False):
            _feed(h, name, getattr(res, name))
    h.update(json.dumps(res.solver_stats, sort_keys=True, default=str).encode())
    return h.hexdigest()[:32]


def _load(path: str):
    import bngsim

    with contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if path.endswith(".net"):
            return bngsim.Model.from_net(path)
        return bngsim.Model.from_sbml(path)


def _columns(model, n: int) -> dict:
    """The columns of a ``--sens n`` run: the model's first n parameters it
    does not make itself, and its first two species' initial values."""
    if n <= 0:
        return {}
    core = model._core
    params = [
        name
        for name, internal in zip(core.param_names, core.param_is_internal, strict=True)
        if not internal
    ][:n]
    return {"sensitivity_params": params, "sensitivity_ic": list(core.species_names)[:2]}


def _run(model, **kwargs):
    import bngsim

    with contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(model, method="ode", **kwargs)
        return sim, sim.run(t_span=T_SPAN, n_points=N_POINTS, timeout=TIMEOUT)


def _failed(e: BaseException) -> str:
    code = getattr(e, "code", None)
    if "Timeout" in type(e).__name__:
        return "TIMEOUT"
    return f"{code or type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"


def check_one(path: str, live_only: bool, sens: int = 0) -> dict:
    """One model's row."""
    import numpy as np

    logging.disable(logging.WARNING)
    row: dict = {"file": path}
    try:
        model = _load(path)
    except Exception as e:  # noqa: BLE001 - a model that does not load is a row
        row["load_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        return row
    columns = _columns(model, sens)
    if columns:
        row["columns"] = len(columns["sensitivity_params"]) + len(columns["sensitivity_ic"])
    try:
        _, live = _run(model, switches="live", **columns)
        row["live"] = _digest(live)
        row["live_steps"] = int(live.solver_stats.get("n_steps", -1))
    except Exception as e:  # noqa: BLE001 - a run that fails is a row
        live = None
        row["live_error"] = _failed(e)
    if live_only:
        return row
    from bngsim import NotSupportedError

    model = _load(path)
    try:
        sim, held = _run(model, switches="held", **columns)
    except NotSupportedError as e:
        row["refused"] = e.code
        return row
    except Exception as e:  # noqa: BLE001
        row["held_error"] = _failed(e)
        return row
    row["slots"] = len(sim._held.slots)
    row["held"] = _digest(held)
    row["held_steps"] = int(held.solver_stats.get("n_steps", -1))
    row["same"] = row.get("live") == row["held"]
    if live is not None and not row["same"]:
        a, b = np.asarray(live.species), np.asarray(held.species)
        if a.shape == b.shape:
            row["max_rel"], row["max_abs"] = _gap(a, b)
        if columns:
            pairs = [
                (np.asarray(getattr(live, name)), np.asarray(getattr(held, name)))
                for name in ("sensitivities", "sensitivities_ic")
                if getattr(live, "has_" + name, False) and getattr(held, "has_" + name, False)
            ]
            if pairs and all(x.shape == y.shape for x, y in pairs):
                gaps = [_gap(x, y) for x, y in pairs]
                row["max_rel_columns"] = max(g[0] for g in gaps)
    return row


def _gap(a, b) -> tuple[float, float]:
    """The largest relative and absolute gaps between two arrays."""
    import numpy as np

    scale = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(scale > 0, np.abs(a - b) / scale, 0.0)
    if not a.size:
        return 0.0, 0.0
    return float(np.nanmax(rel)), float(np.nanmax(np.abs(a - b)))


def _run_one(path: str, live_only: bool, timeout: float, sens: int = 0) -> dict:
    cmd = [sys.executable, __file__, "--one", path, "--sens", str(sens)]
    cmd += ["--live-only"] if live_only else []
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"file": path, "error": f"timeout after {timeout:g} s"}
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        return {"file": path, "error": (done.stderr or "")[-400:]}
    return json.loads(lines[-1])


def summarize(rows: list[dict], against: list[dict] | None = None) -> tuple[str, int]:
    """The report's summary, and how many models failed a check."""
    loaded = [r for r in rows if "load_error" not in r and "error" not in r]
    crashed = [r for r in rows if "error" in r]
    lines = [
        f"{len(rows)} files; {len(rows) - len(loaded)} did not load or crashed "
        f"({len(crashed)} crashed or timed out)"
    ]
    bad: list[dict] = []
    ran = [r for r in loaded if "held" in r or "held_error" in r]
    if ran or any("refused" in r for r in loaded):
        refused = Counter(r["refused"] for r in loaded if "refused" in r)
        lines.append(
            f"{sum(refused.values())} refused by the held engine: "
            + ", ".join(f"{k} {v}" for k, v in refused.most_common())
        )
        # A model one engine failed on is counted below, not as run on both.
        plain = [r for r in ran if r.get("slots") == 0 and "live" in r]
        switched = [r for r in ran if r.get("slots") and "live" in r]
        plain_differ = [r for r in plain if not r.get("same")]
        lines.append(
            f"{len(plain)} models with no switch ran on both: "
            f"{len(plain) - len(plain_differ)} to the bit, {len(plain_differ)} differ"
        )
        bad += plain_differ
        same = sum(1 for r in switched if r.get("same"))
        lines.append(
            f"{len(switched)} models with time switches ran on both: {same} to the bit"
            + (
                f"; the rest differ by at most {max(r.get('max_rel', 0) for r in switched):.3g} "
                "relatively"
                + (
                    f", and their columns by at most "
                    f"{max(r.get('max_rel_columns', 0) for r in switched):.3g}"
                    if any("max_rel_columns" in r for r in switched)
                    else ""
                )
                if len(switched) > same
                else ""
            )
        )
        held_only = [r for r in ran if "held_error" in r and "live_error" not in r]
        live_only = [r for r in ran if "live_error" in r and "held_error" not in r]
        lines.append(
            f"failed on the held engine alone: {len(held_only)}; on the previous engine's alone: "
            f"{len(live_only)}"
        )
        bad += held_only
        steps = [(r["live_steps"], r["held_steps"]) for r in switched if "live_steps" in r]
        if steps:
            lines.append(
                "steps over the switched models: the previous engine's "
                f"{sum(s[0] for s in steps)}, "
                f"held {sum(s[1] for s in steps)}"
            )
    if against is not None:
        theirs = {r["file"]: r for r in against}
        moved = [
            r
            for r in rows
            if r["file"] in theirs
            and (r.get("live"), r.get("live_error"))
            != (theirs[r["file"]].get("live"), theirs[r["file"]].get("live_error"))
            and not (r.get("live_error") == "TIMEOUT" == theirs[r["file"]].get("live_error"))
        ]
        both = sum(1 for r in rows if r["file"] in theirs)
        lines.append(
            f"the previous engine against the other report: {both} in both, {len(moved)} moved"
        )
        bad += moved
    lines.append(f"crashed or timed out: {len(crashed)}")
    bad += crashed
    for r in bad[:20]:
        lines.append(f"  {r['file']}: " + json.dumps({k: v for k, v in r.items() if k != "file"}))
    return "\n".join(lines), len(bad)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--net", action="append", default=[], help="a directory of .net files")
    ap.add_argument("--sbml", action="append", default=[], help="a directory of SBML .xml files")
    ap.add_argument("files", nargs="*", help="model files")
    ap.add_argument("--out", help="write one JSON row per model here")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per model")
    ap.add_argument("--live-only", action="store_true", help="the previous engine alone")
    ap.add_argument(
        "--sens",
        type=int,
        default=0,
        help="columns for the first N parameters and two initial values",
    )
    ap.add_argument("--against", help="a report to compare the previous engine's digests with")
    ap.add_argument("--summary", help="summarize a saved report and stop")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.one:
        print(json.dumps(check_one(args.one, args.live_only, args.sens)))
        return 0

    def read(path: str) -> list[dict]:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line]

    against = read(args.against) if args.against else None
    if args.summary:
        text, bad = summarize(read(args.summary), against)
        print(text)
        return 1 if bad else 0
    files = list(args.files)
    for d in args.net:
        files += sorted(str(p) for p in Path(d).rglob("*.net"))
    for d in args.sbml:
        files += sorted(str(p) for p in Path(d).rglob("*.xml"))
    rows = []
    out = open(args.out, "w") if args.out else contextlib.nullcontext()  # noqa: SIM115
    with out as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        work = pool.map(lambda p: _run_one(p, args.live_only, args.timeout, args.sens), files)
        for k, row in enumerate(work, 1):
            rows.append(row)
            if fh is not None:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            if k % 200 == 0:
                print(f"{k} of {len(files)}", file=sys.stderr, flush=True)
    text, bad = summarize(rows, against)
    print(text)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
