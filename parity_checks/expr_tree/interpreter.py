#!/usr/bin/env python3
"""The interpreter reads the tree's print: the corpora before and after (#1921).

Since #1921, ``ExprTkEvaluator::compile()`` hands every text to the expression
tree's printer (``bngsim._expr_engine``) and compiles what it prints. Before,
the engine read the text itself (``expression.cpp``'s own reading: a scalar's
empty brackets dropped, names renamed to their symbol-table keys, ``&&`` and
``||`` replaced, literals respelled). That reading is still the one a program
without Python gets, and ``_bngsim_core._print_through_tree(False)`` selects it
in this one, so the two readings can be compared in one build.

``record`` loads each model file and runs it under one reading, in its own
process with a time limit, and writes one JSON object per file:

* whether it loads, and the error where it does not;
* every text the evaluator compiled, in order (``engine`` and ``tree`` only);
* every parameter's value and every function's value at sampled states and
  times, as the bits of the double;
* runs, each as a digest of its arrays and the arrays themselves
  (``--arrays DIR``): an interpreted ODE run (``codegen=False``) over (0, 10)
  at 21 points; the default ODE run (``--default-ode``), whose right-hand side
  is compiled but whose parameters, outputs and events are interpreted; and
  for a network, an SSA run over (0, 1) at 11 points, seed 7 (``--ssa-t-end``
  ends it sooner, for a network whose run takes too long).

``--reading engine`` and ``--reading tree`` record a build with this change
under each reading; ``--reading main`` records a build without it (the
baseline of the corpus A/B), as it is. ``compare A B`` holds two records to
each other, bit for bit, and lists every difference; with ``--texts`` it also
counts the texts the two readings compiled alike and differently.

Usage::

    python parity_checks/expr_tree/interpreter.py record runs/tree.jsonl --reading tree \\
        --net ~/.cache/bngsim/networks --sbml corpus/ --workers 32 --arrays runs/arrays
    python parity_checks/expr_tree/interpreter.py record runs/engine.jsonl --reading engine ...
    python parity_checks/expr_tree/interpreter.py compare runs/engine.jsonl runs/tree.jsonl --texts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from roundtrip import _files, _quiet_fd2  # noqa: E402

# The states each model's functions are evaluated at: its initial state and
# draws around it, with exact zeros among them, at several times.
_TIMES = (0.0, 0.5, 7.25, 100.0)
_DRAWS = 4
_RUN_TIMEOUT = 120.0


def _bits(v: float) -> str:
    return struct.pack("<d", float(v)).hex()


def _digest(arrays: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = arrays[name]
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _load(path: Path):
    import bngsim

    with _quiet_fd2(), contextlib.redirect_stderr(open(os.devnull, "w")):
        if path.suffix == ".net":
            return bngsim.Model.from_net(str(path))
        return bngsim.Model.from_sbml(str(path))


def _run(model, kind: str, run_timeout: float, ssa_t_end: float = 1.0) -> dict:
    """One run's arrays, or its error."""
    import bngsim
    import numpy as np

    model.reset()
    try:
        with _quiet_fd2():
            if kind == "ssa":
                sim = bngsim.Simulator(model, method="ssa")
                res = sim.run(t_span=(0.0, ssa_t_end), n_points=11, seed=7, timeout=run_timeout)
            else:
                codegen = False if kind == "ode_interpreted" else None
                sim = bngsim.Simulator(model, method="ode", codegen=codegen)
                res = sim.run(t_span=(0.0, 10.0), n_points=21, timeout=run_timeout)
    except Exception as e:  # noqa: BLE001 - a run that fails is a result
        return {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"}
    arrays = {"time": np.asarray(res.time, dtype=np.float64)}
    for field in ("species", "observables", "functions"):
        try:
            a = getattr(res, field)
        except Exception:  # noqa: BLE001 - a field a result does not carry
            continue
        if a is not None:
            arrays[field] = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return {"digest": _digest(arrays), "arrays": arrays}


def record_one(
    path: Path,
    reading: str,
    seed: int,
    arrays_dir: str | None,
    default_ode: bool,
    run_timeout: float = _RUN_TIMEOUT,
    ssa_t_end: float = 1.0,
):
    import bngsim._bngsim_core as core_mod
    import numpy as np

    if reading in ("engine", "tree"):
        core_mod._print_through_tree(reading == "tree")
    row: dict = {"file": str(path), "reading": reading}
    try:
        model = _load(path)
    except Exception as e:  # noqa: BLE001 - a load the engine refuses is a row
        row["load_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:400] if str(e) else ''}"
        return row
    core = model._core
    if hasattr(core, "_compiled_expressions"):
        row["texts"] = list(core._compiled_expressions())
    row["params"] = {n: _bits(core.get_param(n)) for n in core.param_names}

    rng = random.Random(seed)
    start = [float(v) for v in core.get_initial_state()]
    states = [start]
    for _ in range(_DRAWS):
        states.append(
            [
                0.0 if rng.random() < 0.15 else abs(v or 1.0) * 10 ** rng.uniform(-3, 3)
                for v in start
            ]
        )
    values: list[dict] = []
    with _quiet_fd2():
        for t in _TIMES:
            for s in states:
                try:
                    got = core._eval_functions(t, s)
                except Exception as e:  # noqa: BLE001
                    values.append({"error": str(e)[:200]})
                    continue
                values.append({k: _bits(v) for k, v in got.items()})
    row["function_values"] = values

    kinds = ["ode_interpreted"]
    if default_ode:
        kinds.append("ode")
    if path.suffix == ".net":
        kinds.append("ssa")
    runs: dict = {}
    for kind in kinds:
        out = _run(model, kind, run_timeout, ssa_t_end)
        if "arrays" in out:
            if arrays_dir:
                d = Path(arrays_dir) / reading
                d.mkdir(parents=True, exist_ok=True)
                key = hashlib.sha256(str(path).encode()).hexdigest()[:16]
                np.savez_compressed(d / f"{key}_{kind}.npz", **out["arrays"])
            del out["arrays"]
        runs[kind] = out
    row["runs"] = runs
    if hasattr(core, "_compiled_expressions"):
        # The texts the runs compiled as they went: switch conditions, guards,
        # the Jacobian's derivatives.
        row["texts_after_runs"] = list(core._compiled_expressions())[len(row["texts"]) :]
    return row


def _run_child(path: Path, args, seed: int) -> dict:
    cmd = [
        sys.executable,
        __file__,
        "one",
        str(path),
        "--reading",
        args.reading,
        "--seed",
        str(seed),
    ]
    cmd += ["--run-timeout", str(args.run_timeout), "--ssa-t-end", str(args.ssa_t_end)]
    if args.arrays:
        cmd += ["--arrays", args.arrays]
    if args.default_ode:
        cmd.append("--default-ode")
    t0 = time.monotonic()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {
            "file": str(path),
            "reading": args.reading,
            "error": f"timed out after {args.timeout:.0f} s",
        }
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-3:]
        return {
            "file": str(path),
            "reading": args.reading,
            "error": f"exit {done.returncode}: {' | '.join(tail)[:500]}",
        }
    row = json.loads(done.stdout.strip().splitlines()[-1])
    row["seconds"] = round(time.monotonic() - t0, 2)
    return row


def record(args) -> None:
    files = _files(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out.exists():
        seen = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    todo = [
        (i, p)
        for i, p in enumerate(files)
        if str(p) not in seen and (not args.only or p.name in args.only)
    ]
    print(f"{len(files)} files, {len(todo)} to run", file=sys.stderr)
    with open(out, "a") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        # The seed is the file's place in the sorted list, so every reading
        # samples a file at the same states.
        futures = [pool.submit(_run_child, p, args, i) for i, p in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", file=sys.stderr)


def _rows(path: str) -> dict[str, dict]:
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["file"]] = r
    return rows


def compare(args) -> int:
    a, b = _rows(args.a), _rows(args.b)
    files = sorted(set(a) & set(b))
    tally: dict[str, int] = {}
    listed: list[dict] = []

    def count(key: str, n: int = 1) -> None:
        tally[key] = tally.get(key, 0) + n

    timed_out: list[str] = []
    for f in files:
        ra, rb = a[f], b[f]
        diffs: dict = {}
        if "error" in ra or "error" in rb:
            if any(str(r.get("error", "")).startswith("timed out") for r in (ra, rb)):
                count("files whose child ran out of time on one side or both")
                timed_out.append(f)
                continue
            count("a child failed")
            if ra.get("error") != rb.get("error"):
                diffs["error"] = [ra.get("error"), rb.get("error")]
        elif ("load_error" in ra) != ("load_error" in rb):
            count("loads on one side only")
            diffs["load"] = [ra.get("load_error"), rb.get("load_error")]
        elif "load_error" in ra:
            count("refused on both sides")
        else:
            count("loaded")
            if args.texts and "texts" in ra and "texts" in rb:
                ta, tb = ra["texts"], rb["texts"]
                count("texts", len(ta))
                if len(ta) != len(tb):
                    diffs["n_texts"] = [len(ta), len(tb)]
                else:
                    same = sum(x == y for x, y in zip(ta, tb, strict=True))
                    count("texts compiled alike", same)
                    count("texts compiled differently", len(ta) - same)
                ta2, tb2 = ra.get("texts_after_runs", []), rb.get("texts_after_runs", [])
                count("texts the runs compiled", len(ta2))
                if len(ta2) == len(tb2):
                    count(
                        "texts the runs compiled alike",
                        sum(x == y for x, y in zip(ta2, tb2, strict=True)),
                    )
            if ra["params"] != rb["params"]:
                diffs["params"] = sorted(
                    k
                    for k in set(ra["params"]) | set(rb["params"])
                    if ra["params"].get(k) != rb["params"].get(k)
                )[:20]
            count("parameters", len(ra["params"]))
            va, vb = ra["function_values"], rb["function_values"]
            n_values = sum(len(x) for x in va)
            count("function values", n_values)
            if va != vb:
                bad = []
                for i, (x, y) in enumerate(zip(va, vb, strict=False)):
                    for k in set(x) | set(y):
                        if x.get(k) != y.get(k):
                            bad.append([i, k, x.get(k), y.get(k)])
                diffs["function_values"] = bad[:20]
                count("function values that differ", len(bad))
            for kind in sorted(set(ra["runs"]) | set(rb["runs"])):
                xa, xb = ra["runs"].get(kind), rb["runs"].get(kind)
                if xa is None or xb is None:
                    continue
                count(f"{kind} runs")
                if "digest" in xa and "digest" in xb:
                    if xa["digest"] == xb["digest"]:
                        count(f"{kind} runs bit-identical")
                    else:
                        diffs[kind] = "trajectories differ"
                elif any(
                    str(x.get("error", "")).startswith("SimulationTimeout") for x in (xa, xb)
                ):
                    # A wall-clock limit, which the machine's load decides.
                    count(f"{kind} runs out of time on one side or both")
                    timed_out.append(f"{f} ({kind})")
                elif xa.get("error") == xb.get("error"):
                    count(f"{kind} runs failing alike on both sides")
                else:
                    diffs[kind] = [xa.get("error"), xb.get("digest") and "ran" or xb.get("error")]
        if diffs:
            count("files with a difference")
            listed.append({"file": f, **diffs})
    print(f"compared {len(files)} files ({len(a)} in {args.a}, {len(b)} in {args.b})")
    for k in sorted(tally):
        print(f"  {k}: {tally[k]}")
    for d in listed:
        print(json.dumps(d)[:1500])
    for f in timed_out:
        print(f"out of time: {f}")
    return 1 if listed else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="record the corpora under one reading")
    rec.add_argument("out", help="the JSON-lines file to append rows to (resumed if it exists)")
    rec.add_argument("--reading", choices=("engine", "tree", "main"), required=True)
    rec.add_argument("--net", action="append", help="a directory of .net files (recursive)")
    rec.add_argument("--sbml", action="append", help="a directory of SBML .xml files (recursive)")
    rec.add_argument("--arrays", help="a directory to keep each run's arrays in")
    rec.add_argument("--default-ode", action="store_true", help="also the default ODE run")
    rec.add_argument("--workers", type=int, default=4)
    rec.add_argument("--timeout", type=float, default=900.0, help="seconds per model")
    rec.add_argument("--run-timeout", type=float, default=_RUN_TIMEOUT, help="seconds per run")
    rec.add_argument("--ssa-t-end", type=float, default=1.0, help="the SSA run's end time")
    rec.add_argument("--only", action="append", help="only the files of this name (repeatable)")
    one = sub.add_parser("one", help=argparse.SUPPRESS)
    one.add_argument("file")
    one.add_argument("--reading", required=True)
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--arrays")
    one.add_argument("--default-ode", action="store_true")
    one.add_argument("--run-timeout", type=float, default=_RUN_TIMEOUT)
    one.add_argument("--ssa-t-end", type=float, default=1.0)
    cmp_ = sub.add_parser("compare", help="hold two records to each other, bit for bit")
    cmp_.add_argument("a")
    cmp_.add_argument("b")
    cmp_.add_argument("--texts", action="store_true", help="count the texts compiled alike")
    args = ap.parse_args()
    if args.cmd == "one":
        row = record_one(
            Path(args.file),
            args.reading,
            args.seed,
            args.arrays,
            args.default_ode,
            args.run_timeout,
            args.ssa_t_end,
        )
        print(json.dumps(row))
    elif args.cmd == "record":
        record(args)
    else:
        sys.exit(compare(args))


if __name__ == "__main__":
    main()
