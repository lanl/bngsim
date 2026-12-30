"""The held copy against the previous engine's right-hand side, model by model (issue #2051).

``python corpus.py --net DIR --sbml DIR --out runs/branch_vector.jsonl`` loads
every ``.net`` and SBML ``.xml`` under the directories, builds each model's held
copy, and at ten states (the model's start and nine drawn from it, some species
at 0) fills the branch vector from the previous engine's comparisons and compares the held
copy's right-hand side with the previous engine's, bit for bit. One row per model, written as
it finishes; ``--summary FILE`` reads a saved report again. Each model runs in a
process of its own, so one that fails to load or crashes is a row, not the end.
``--suite`` adds the discontinuity suite's cases, spec or not, each read along a
plain run at its first parameter rows. The README says what was found.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import random
import subprocess
import sys
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path

#: The states each model is read at: its start and these many drawn.
N_DRAWN = 9


def _same(a: float, b: float) -> bool:
    return (a == b and math.copysign(1, a) == math.copysign(1, b)) or (a != a and b != b)


def _states(y0: list[float], seed: int) -> list[tuple[float, list[float]]]:
    """The start, and states drawn about it: a species at 0, at a small value,
    or at its start times a lognormal factor; a time at 0, near or far."""
    rng = random.Random(seed)
    out = [(0.0, y0)]
    for _ in range(N_DRAWN):
        t = rng.choice([0.0, rng.uniform(0, 10), rng.uniform(0, 1000)])
        y = []
        for v in y0:
            r = rng.random()
            if r < 0.15:
                y.append(0.0)
            elif r < 0.25:
                y.append(rng.uniform(0, 2))
            else:
                y.append((v if v != 0 else 1.0) * math.exp(rng.gauss(0, 1.5)))
        out.append((t, y))
    return out


def check_one(path: str) -> dict:
    """One model's row."""
    import bngsim
    from bngsim._held import HeldCopyError, held_model

    row: dict = {"file": path}
    try:
        with contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if path.endswith(".net"):
                model = bngsim.Model.from_net(path)
            else:
                model = bngsim.Model.from_sbml(path)
    except Exception as e:  # noqa: BLE001 - a model that does not load is a row
        row["load_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        return row
    t0 = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            held = held_model(model)
    except HeldCopyError as e:
        row["held_error"] = str(e)[:400]
        return row
    row["build_s"] = round(time.monotonic() - t0, 3)
    row["slots"] = len(held.slots)
    row["constructs"] = dict(Counter(s.construct for s in held.slots))
    row["refusals"] = len(held.refusals)
    if not held.slots:
        return row
    y0 = [float(v) for v in model._core.get_state()]
    _compare(row, model, held, _states(y0, zlib.crc32(Path(path).name.encode())))
    return row


def _compare(row: dict, model, held, states) -> None:
    """At each state, the branch vector filled from the previous engine's comparisons, the
    held copy's right-hand side against the previous engine's, bit for bit; counts added to
    ``row``."""
    core = model._core
    compared, branches, mismatch = 0, set(), []
    for t, y in states:
        try:
            live = core._eval_rhs(t, y)
        except Exception:  # noqa: BLE001 - a state the previous engine's model refuses
            continue
        branches.add(tuple(held.fill(t, y)))
        try:
            got = held.model._core._eval_rhs(t, y)
        except Exception as e:  # noqa: BLE001
            mismatch.append({"t": t, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        compared += 1
        bad = [i for i, (a, b) in enumerate(zip(live, got, strict=True)) if not _same(a, b)]
        if bad:
            i = bad[0]
            mismatch.append(
                {"t": t, "n": len(bad), "i": i, "today": repr(live[i]), "held": repr(got[i])}
            )
    row["compared"] = row.get("compared", 0) + compared
    row["distinct_b"] = row.get("distinct_b", 0) + len(branches)
    row["n_mismatch"] = row.get("n_mismatch", 0) + len(mismatch)
    row["mismatch"] = (row.get("mismatch", []) + mismatch)[:3]


#: The discontinuity suite, for ``--suite``.
_SUITE = Path(__file__).resolve().parents[1] / "discontinuity"
#: Of each suite case, the parameter rows read, and the run that gives the
#: states: its points, tolerance and wall-clock limit in seconds.
SUITE_ROWS, SUITE_POINTS, SUITE_RTOL, SUITE_TIMEOUT = 6, 401, 1e-8, 20.0


def check_case(name: str) -> dict:
    """One discontinuity suite case's row: at each of its first parameter
    rows, the states a plain run passes through, or its start alone where
    the run fails (a slide that stalls, a Zeno case)."""
    import bngsim
    import numpy as np
    from bngsim._held import HeldCopyError, held_model

    if str(_SUITE) not in sys.path:
        sys.path.insert(0, str(_SUITE))
    import _sweep
    from _cases import CASES

    case = next(c for c in CASES if c.name == name)
    row: dict = {"file": f"case:{name}", "build_s": 0.0, "slots": 0, "constructs": {}}
    row["refusals"] = row["run_failed"] = 0
    for params in case.rows()[:SUITE_ROWS]:
        values = case.values(params)
        model = _sweep.prepare(case, values)
        t0 = time.monotonic()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                held = held_model(model)
        except HeldCopyError as e:
            row["held_error"] = str(e)[:400]
            return row
        row["build_s"] = max(row["build_s"], round(time.monotonic() - t0, 3))
        if not held.slots:
            return row
        row["slots"] = len(held.slots)
        row["constructs"] = dict(Counter(s.construct for s in held.slots))
        row["refusals"] = len(held.refusals)
        try:
            with contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = bngsim.Simulator(model, method="ode", switches="live").run(
                    t_span=case.window(values),
                    n_points=SUITE_POINTS,
                    rtol=SUITE_RTOL,
                    atol=SUITE_RTOL * 1e-2,
                    timeout=SUITE_TIMEOUT,
                )
            states = [
                (float(t), [float(v) for v in y])
                for t, y in zip(np.asarray(res.time), np.asarray(res.species), strict=True)
            ]
        except bngsim.BngsimError:
            row["run_failed"] += 1
            model.reset()
            states = [(float(case.window(values)[0]), [float(v) for v in model._core.get_state()])]
        _compare(row, model, held, states)
        _sweep.prepare(case, values)
    return row


def _run(path: str, timeout: float) -> dict:
    try:
        done = subprocess.run(
            [sys.executable, __file__, "--one", path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"file": path, "error": f"timeout after {timeout:g} s"}
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        return {"file": path, "error": (done.stderr or "")[-400:]}
    return json.loads(lines[-1])


def summarize(rows: list[dict]) -> tuple[str, int]:
    """The report's summary, and how many models failed a check."""
    loaded = [r for r in rows if "load_error" not in r and "error" not in r]
    held = [r for r in loaded if r.get("slots")]
    errors = [r for r in rows if "error" in r]
    held_errors = [r for r in loaded if "held_error" in r]
    mismatched = [r for r in held if r.get("n_mismatch")]
    constructs: Counter = Counter()
    for r in held:
        constructs.update(r["constructs"].keys())
    lines = [
        f"{len(rows)} files; {len(rows) - len(loaded)} did not load or crashed "
        f"({len(errors)} crashed or timed out)",
        f"{len(held)} models hold switches ({sum(r['slots'] for r in held)} slots); "
        f"{len(held_errors)} held copies were not built",
        f"{sum(r['compared'] for r in held)} states compared; "
        f"{len(mismatched)} models differ from the previous engine",
        f"{sum(1 for r in held if r['refusals'])} models hold a branch D8 refuses or clamps",
        "models by construct: " + ", ".join(f"{k} {v}" for k, v in constructs.most_common()),
    ]
    stalled = sum(r.get("run_failed", 0) for r in held)
    if stalled:
        lines.append(f"{stalled} suite rows' runs failed; their start alone was read")
    if held:
        slow = max(held, key=lambda r: r["build_s"])
        lines.append(f"slowest build: {slow['build_s']} s ({Path(slow['file']).name})")
    for r in (errors + held_errors + mismatched)[:20]:
        lines.append(f"  {r['file']}: {r.get('error') or r.get('held_error') or r['mismatch']}")
    return "\n".join(lines), len(errors) + len(held_errors) + len(mismatched)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--net", action="append", default=[], help="a directory of .net files")
    ap.add_argument("--sbml", action="append", default=[], help="a directory of SBML .xml files")
    ap.add_argument("files", nargs="*", help="model files")
    ap.add_argument(
        "--suite", action="store_true", help="the discontinuity suite's cases, each along a run"
    )
    ap.add_argument("--out", help="write one JSON row per model here")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per model")
    ap.add_argument("--summary", help="summarize a saved report and stop")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.one:
        one = args.one
        print(json.dumps(check_case(one[5:]) if one.startswith("case:") else check_one(one)))
        return 0
    if args.summary:
        rows = [json.loads(line) for line in Path(args.summary).read_text().splitlines() if line]
        text, bad = summarize(rows)
        print(text)
        return 1 if bad else 0
    files = list(args.files)
    for d in args.net:
        files += sorted(str(p) for p in Path(d).rglob("*.net"))
    for d in args.sbml:
        files += sorted(str(p) for p in Path(d).rglob("*.xml"))
    if args.suite:
        sys.path.insert(0, str(_SUITE))
        from _cases import CASES

        files += [f"case:{c.name}" for c in CASES]
    rows = []
    out = open(args.out, "w") if args.out else contextlib.nullcontext()  # noqa: SIM115
    with out as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for k, row in enumerate(pool.map(lambda p: _run(p, args.timeout), files), 1):
            rows.append(row)
            if fh is not None:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            if k % 200 == 0:
                print(f"{k} of {len(files)}", file=sys.stderr, flush=True)
    text, bad = summarize(rows)
    print(text)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
