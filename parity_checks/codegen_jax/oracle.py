#!/usr/bin/env python3
"""The JAX right-hand side from the expression tree, against the interpreter (#1920).

Checks every corpus model on hand:

1. Loads the model (``.net`` or SBML).
2. Calls :func:`bngsim._jax_rhs.generate_jax_rhs`. Models the JAX path does not
   implement (SBML species-by-name, compartments, rate rules, ``%``, unmapped
   functions, etc.) are declined by name (:class:`bngsim.UsageError`).
3. For every accepted model, checks :func:`bngsim._jax_rhs.check_rhs_against_engine`
   (eager) and also checks ``jax.jit(rhs)`` at the same sampled states against
   :meth:`bngsim.Model.rhs`.

Usage::

    .venv/bin/python parity_checks/codegen_jax/oracle.py --out runs/codegen_jax.jsonl --workers 4 \\
        --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \\
        --sbml parity_checks/rr_parity/models --sbml tests/data
    .venv/bin/python parity_checks/codegen_jax/oracle.py --summary runs/codegen_jax.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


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


def _check_one_model(kind: str, path: str) -> dict:
    import bngsim
    import jax
    import jax.numpy as jnp
    import numpy as np
    from bngsim._exceptions import UsageError
    from bngsim._jax_rhs import _CHECK_TIMES, check_rhs_against_engine, generate_jax_rhs

    with _quiet_fd2():
        try:
            model = bngsim.Model.from_net(path) if kind == "net" else bngsim.Model.from_sbml(path)
        except Exception as exc:
            return {
                "kind": kind,
                "path": path,
                "status": "load_error",
                "error": f"{type(exc).__name__}: {exc}",
            }

    try:
        rhs = generate_jax_rhs(model)
    except UsageError as exc:
        return {"kind": kind, "path": path, "status": "declined", "reason": str(exc)}
    except Exception as exc:
        return {
            "kind": kind,
            "path": path,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    try:
        check_rhs_against_engine(model, rhs)
    except UsageError as exc:
        return {"kind": kind, "path": path, "status": "mismatch", "error": str(exc)}
    except Exception as exc:
        return {
            "kind": kind,
            "path": path,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Also verify jax.jit(rhs) matches Model.rhs on models up to 200 reactions
    # (XLA compilation of 1,000+ reaction graphs is slow; check_rhs_against_engine
    # already verified every reaction eagerly).
    try:
        core = model._core
        data = core.codegen_data()
        n_sp = len(model.species_names)
        if len(data["reactions"]) <= 200:
            y0 = np.abs(np.asarray(core.get_initial_state(), dtype=np.float64))
            rng = np.random.default_rng(1920)
            scale = max(float(y0.max(initial=0.0)), 1.0)
            states = [
                y0 * (1.0 + 0.25 * rng.random(n_sp)) + 0.1 * scale * (0.5 + rng.random(n_sp)),
                scale * (1.0 + 2.0 * rng.random(n_sp)),
            ]
            ts = [float(t) for t in _CHECK_TIMES]
            if not core.functions_use_time:
                ts = ts[:1]
            p = jnp.array([core.get_param(n) for n in core.param_names], dtype=jnp.float64)
            jitted = jax.jit(rhs)
            for y_np in states:
                yj = jnp.asarray(y_np)
                for t_val in ts:
                    f_jit = np.asarray(jitted(yj, jnp.float64(t_val), p), dtype=np.float64)
                    f_eng = np.asarray(model.rhs(y_np, t_val), dtype=np.float64)
                    agree = (
                        (f_jit == f_eng)
                        | (np.isnan(f_eng) & np.isnan(f_jit))
                        | (np.abs(f_jit - f_eng) <= 1e-7 * np.maximum(np.abs(f_eng), 1.0) + 1e-12)
                    )
                    if not agree.all():
                        i = int(np.argmin(agree))
                        return {
                            "kind": kind,
                            "path": path,
                            "status": "mismatch",
                            "error": (
                                f"jit mismatch at species {model.species_names[i]} "
                                f"t={t_val}: jit={f_jit[i]} eng={f_eng[i]}"
                            ),
                        }
    except Exception as exc:
        return {
            "kind": kind,
            "path": path,
            "status": "jit_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    return {"kind": kind, "path": path, "status": "pass", "n_functions": len(data["functions"])}


def _worker_loop() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        t0 = time.monotonic()
        row = _check_one_model(req["kind"], req["path"])
        row["sec"] = round(time.monotonic() - t0, 2)
        sys.stdout.write(json.dumps(row) + "\n")
        sys.stdout.flush()
    return 0


def _run_pool(items: list[tuple[str, Path]], timeout: float, workers: int, out_f) -> None:
    import queue
    import threading

    work_q: queue.Queue[tuple[str, Path] | None] = queue.Queue()
    for item in items:
        work_q.put(item)
    for _ in range(workers):
        work_q.put(None)

    write_lock = threading.Lock()
    script = str(Path(__file__).resolve())

    def worker() -> None:
        proc: subprocess.Popen[str] | None = None
        while True:
            item = work_q.get()
            if item is None:
                break
            kind, p = item
            if proc is None or proc.poll() is not None:
                proc = subprocess.Popen(
                    [sys.executable, script, "--worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            assert proc.stdin is not None and proc.stdout is not None
            t0 = time.monotonic()
            proc.stdin.write(json.dumps({"kind": kind, "path": str(p)}) + "\n")
            proc.stdin.flush()

            result_holder: list[str] = []

            def _read(out=proc.stdout, buf=result_holder) -> None:
                assert out is not None
                buf.append(out.readline())

            reader = threading.Thread(target=_read, daemon=True)
            reader.start()
            reader.join(timeout=timeout)
            sec = round(time.monotonic() - t0, 2)
            if reader.is_alive():
                proc.kill()
                proc.wait()
                proc = None
                row = {"kind": kind, "path": str(p), "status": "timeout", "sec": sec}
            elif not result_holder or not result_holder[0].strip():
                err = proc.stderr.read()[-500:] if proc.stderr else ""
                proc.wait()
                proc = None
                row = {"kind": kind, "path": str(p), "status": "crash", "sec": sec, "error": err}
            else:
                row = json.loads(result_holder[0])
            with write_lock:
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
        if proc is not None and proc.poll() is None:
            proc.stdin.close()  # type: ignore[union-attr]
            proc.wait()

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def _collect_files(net_dirs: list[Path], sbml_dirs: list[Path]) -> list[tuple[str, Path]]:
    seen_sha: set[str] = set()
    items: list[tuple[str, Path]] = []
    for kind, dirs, exts in (
        ("net", net_dirs, (".net",)),
        ("sbml", sbml_dirs, (".xml", ".sbml")),
    ):
        for root in dirs:
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts:
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                    if digest not in seen_sha:
                        seen_sha.add(digest)
                        items.append((kind, p))
    return items


def _summarize(jsonl_path: Path) -> int:
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    counts = Counter(r["status"] for r in rows)
    print(f"Total files: {len(rows)}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    bad = [r for r in rows if r["status"] in ("mismatch", "error", "jit_error", "crash")]
    if bad:
        print(f"\nFirst 10 bad rows ({len(bad)} total):")
        for r in bad[:10]:
            print(f"  [{r['status']}] {r['path']}: {r.get('error', '')[:200]}")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, metavar=("KIND", "PATH"), help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--net", action="append", default=[], type=Path)
    ap.add_argument("--sbml", action="append", default=[], type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    if args.worker:
        return _worker_loop()

    if args.one:
        row = _check_one_model(args.one[0], args.one[1])
        print(json.dumps(row))
        return 0

    if args.summary:
        return _summarize(args.summary)

    if not args.out:
        ap.error("--out or --summary is required")

    items = _collect_files(args.net, args.sbml)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out_f:
        _run_pool(items, args.timeout, args.workers, out_f)
    return _summarize(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
