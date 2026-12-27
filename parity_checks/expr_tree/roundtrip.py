#!/usr/bin/env python3
"""Every rate law in the corpora, through the expression tree and back (#1918).

For each model file it checks two things.

1. **Text.** Every expression the file holds is parsed, printed and parsed
   again (``bngsim._expr_tree``): the two trees must be equal and the two
   printed texts the same. The expressions are those the loaded model holds,
   in the engine's form (function bodies, the #333 guard's evaluation texts,
   derived parameters, event triggers, assignments, delays and priorities), and
   for a ``.net`` also those the file writes, in its own form (function bodies
   with their ``tfun(...)``, parameter expressions and reaction rates). One
   with an operator the loader rewrites (``**``, ``!x``, ``~x``, ``~=``) is
   checked as the loaded model holds it; as the file writes it, the tree must
   refuse it rather than read it as something else.
2. **Values.** The loaded model's functions are evaluated at sampled states.
   Then each function's value is pointed at its printed text
   (``NetworkModel.set_function_eval_expression``, ExprTk compiling it with the
   engine's own preprocessing) and evaluated again at the same states. Every
   value must be the same double, any NaN matching any NaN.

Each model runs in its own process, with a time limit, so a slow or crashing
load costs one row. A row is one JSON object per file in ``--out``; ``--summary``
prints the totals and every row that is not clean.

Usage::

    python parity_checks/expr_tree/roundtrip.py --out runs/roundtrip.jsonl \\
        --net ~/.cache/bngsim/networks --net tests/data \\
        --sbml benchmarks/suites/biomodels/data/sbml_downloads --workers 6
    python parity_checks/expr_tree/roundtrip.py --summary runs/roundtrip.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

# The states each model's functions are compared at: its initial state, and
# draws around it (with exact zeros among them, where a guard or a log is
# most fragile), at several times.
_TIMES = (0.0, 0.5, 7.25, 100.0)
_DRAWS = 6
# A row keeps at most this many examples of each kind of failure.
_KEEP = 20


# ─── One model, in its own process ────────────────────────────────────────────


@contextlib.contextmanager
def _quiet_fd2():
    """The engine's warnings go to file descriptor 2 from C++."""
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _net_text_expressions(path: Path) -> list[tuple[str, str]]:
    """(where, text) for every expression a .net writes, as the loader cuts
    them out: the body of a functions line, a parameter's value where it is not
    a number, and a reaction's rate."""
    out: list[tuple[str, str]] = []
    block = None
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("begin "):
            block = line.split(None, 1)[1].strip()
            continue
        if line.startswith("end "):
            block = None
            continue
        if not line or line.startswith("#"):
            continue
        body = _strip_comment(line)
        fields = body.split()
        if block == "functions" and len(fields) >= 3:
            # "1 f() body" or "f() body": the body is what follows the name.
            m = re.match(r"^(?:\d+\s+)?\S+\s+(.*)$", body)
            if m:
                out.append(("net function", m.group(1).strip()))
        elif block == "parameters" and len(fields) >= 3:
            value = " ".join(fields[2:])
            if not _is_number(value):
                out.append(("net parameter", value))
        elif block == "reactions" and len(fields) >= 4:
            rate = " ".join(fields[3:])
            out.append(("net rate", rate))
    return out


def _strip_comment(line: str) -> str:
    """A line up to its '#', where the '#' is not inside quotes."""
    quote = None
    for i, c in enumerate(line):
        if quote:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c == "#":
            return line[:i].rstrip()
    return line


def _has_bng2_operator(text: str) -> bool:
    """Whether a .net's text has one of the operators BNG2.pl writes and ExprTk
    does not have, which the loader rewrites (src/bng2_operators.hpp)."""
    return re.search(r"\*\*|~|!(?!=)", re.sub(r"'[^']*'|\"[^\"]*\"", "", text)) is not None


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _load(path: Path):
    import bngsim

    with _quiet_fd2(), contextlib.redirect_stderr(open(os.devnull, "w")):
        if path.suffix == ".net":
            model = bngsim.Model.from_net(str(path))
        else:
            model = bngsim.Model.from_sbml(str(path))
    return model._core if hasattr(model, "_core") else model


def _engine_expressions(core) -> list[tuple[str, str, str | None]]:
    """(where, text, function name or None) for every expression the loaded
    model holds."""
    out: list[tuple[str, str, str | None]] = []
    evals = list(core.function_eval_expressions)
    for name, text, ev in zip(core.function_names, core.function_expressions, evals, strict=True):
        out.append(("function", text, name if not ev else None))
        if ev:
            out.append(("function eval", ev, name))
    for text in core.param_expressions:
        if text:
            out.append(("parameter", text, None))
    for event in core.events_as_written():
        for key in ("trigger", "delay_expr", "priority_expr"):
            text = event.get(key)
            if isinstance(text, str) and text:
                out.append((f"event {key}", text, None))
        for _, text in event.get("assignments", ()):
            if text:
                out.append(("event assignment", text, None))
    return out


def _symbols(core) -> frozenset[str]:
    """The model's scalars, which the engine reads a text by: its parameters,
    observables (an SBML model's species among them) and functions' values."""
    return (
        frozenset(core.param_names)
        | frozenset(core.observable_names)
        | frozenset(core.function_names)
    )


def check_one(path: Path, seed: int) -> dict:
    """The row for one file, with ExprTk reading every text through the
    engine's own reading, as it did when this check was written: since #1921
    the interpreter compiles the tree's print, and a check of the tree
    against itself would prove less (interpreter.py holds that print to this
    reading)."""
    import bngsim._bngsim_core as core_mod

    if not hasattr(core_mod, "_print_through_tree"):
        return _check_one(path, seed)
    was = core_mod._print_through_tree(False)
    try:
        return _check_one(path, seed)
    finally:
        core_mod._print_through_tree(was)


def _check_one(path: Path, seed: int) -> dict:
    from bngsim._expr_tree import ExpressionSyntaxError, parse, same_double, to_exprtk

    row: dict = {"file": str(path), "kind": path.suffix.lstrip(".")}
    counts: dict[str, int] = {}
    problems: list[dict] = []
    refused: list[dict] = []

    def round_trip(
        where: str, text: str, symbols: frozenset[str] | None
    ) -> tuple[str, str] | None:
        """The tree's two prints, each read back as the same tree: as the
        printer writes it, and with every operator bracketed."""
        counts[where] = counts.get(where, 0) + 1
        try:
            tree = parse(text, symbols=symbols)
        except ExpressionSyntaxError as e:
            if len(refused) < _KEEP:
                refused.append({"where": where, "text": text[:400], "reason": e.reason})
            row["n_refused"] = row.get("n_refused", 0) + 1
            return None
        printed = to_exprtk(tree)
        bracketed = to_exprtk(tree, bracket_all=True)
        again = parse(printed, symbols=symbols)
        if (
            again != tree
            or to_exprtk(again) != printed
            or parse(bracketed, symbols=symbols) != tree
        ):
            row["n_round_trip_failures"] = row.get("n_round_trip_failures", 0) + 1
            if len(problems) < _KEEP:
                problems.append({"where": where, "text": text[:400], "printed": printed[:400]})
        return printed, bracketed

    try:
        core = _load(path)
    except Exception as e:  # noqa: BLE001 - a load the engine refuses is a row
        row["load_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
        core = None

    # A model the engine refuses has no symbols to read its text by.
    symbols = _symbols(core) if core is not None else None
    if path.suffix == ".net":
        for where, text in _net_text_expressions(path):
            if not _has_bng2_operator(text):
                round_trip(where, text, symbols)
                continue
            counts["net, BNG2.pl operator"] = counts.get("net, BNG2.pl operator", 0) + 1
            try:
                printed = to_exprtk(parse(text, symbols=symbols))
            except ExpressionSyntaxError:
                continue
            row["n_round_trip_failures"] = row.get("n_round_trip_failures", 0) + 1
            if len(problems) < _KEEP:
                problems.append({"where": where, "text": text[:400], "printed": printed[:400]})
    if core is None:
        row.update(counts=counts, problems=problems, refused=refused)
        return row

    swaps: dict[str, tuple[str, str]] = {}
    for where, text, fname in _engine_expressions(core):
        prints = round_trip(where, text, symbols)
        if fname is not None and prints is not None:
            swaps[fname] = prints

    # Values: every function, before and after its value reads the printed
    # text. A function the tree refused keeps its own text.
    rng = random.Random(seed)
    n = core.n_species
    start = [float(v) for v in core.get_initial_state()]
    states = [start]
    for _ in range(_DRAWS):
        states.append(
            [
                0.0 if rng.random() < 0.15 else abs(v or 1.0) * 10 ** rng.uniform(-3, 3)
                for v in start
            ]
        )
    points = [(t, s) for t in _TIMES for s in states] if n else [(t, []) for t in _TIMES]
    # Each print in turn: the printer's, then the bracketed one, whose shape
    # does not rest on the precedence table the parser and printer share.
    swap_failures: list[dict] = []
    differ: list[dict] = []
    with _quiet_fd2():
        before = [core._eval_functions(t, s) for t, s in points]
        for which in (0, 1):
            for name, prints in swaps.items():
                try:
                    core.set_function_eval_expression(name, prints[which])
                except Exception as e:  # noqa: BLE001
                    swap_failures.append(
                        {"function": name, "printed": prints[which][:400], "error": str(e)[:300]}
                    )
            after = [core._eval_functions(t, s) for t, s in points]
            for (t, _), b, a in zip(points, before, after, strict=True):
                for name, vb in b.items():
                    va = a.get(name)
                    if va is None or not same_double(vb, va):
                        if len(differ) < _KEEP:
                            differ.append(
                                {
                                    "function": name,
                                    "print": ("printed", "bracketed")[which],
                                    "t": t,
                                    "before": repr(vb),
                                    "after": repr(va),
                                }
                            )
                        row["n_value_differences"] = row.get("n_value_differences", 0) + 1
    row.update(
        counts=counts,
        # A model can declare one function twice with the same text (a .net that
        # repeats one; the SBML loader's _vd_ copies before #2077, such as
        # BIOMD0000000463's _vd_reaction_11_compartment_1, three times); its
        # value is one.
        n_functions=len(set(core.function_names)),
        n_swapped=len(swaps),
        n_points=len(points),
        n_values=2 * len(points) * len(before[0]) if before else 0,
        problems=problems,
        refused=refused,
        swap_failures=swap_failures,
        value_differences=differ,
    )
    return row


# ─── The sweep ────────────────────────────────────────────────────────────────


def _is_sbml(path: Path) -> bool:
    """SBML, not the BioNetGen XML NFsim reads, whose root is also <sbml>."""
    data = path.read_bytes()
    return b"<sbml" in data and b"ListOfMoleculeTypes" not in data


def _files(args) -> list[Path]:
    """The files under the directories given, once each by content: the
    corpora overlap (rr_parity's models and the BioModels downloads are the
    same files under two names)."""
    found: list[Path] = []
    for d in args.net or ():
        found += sorted(
            p for p in Path(d).expanduser().rglob("*.net") if "discontinuity" not in p.parts
        )
    for d in args.sbml or ():
        found += sorted(
            p
            for p in Path(d).expanduser().rglob("*.xml")
            if "discontinuity" not in p.parts and _is_sbml(p)
        )
    files: list[Path] = []
    digests: set[str] = set()
    for p in found:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest not in digests:
            digests.add(digest)
            files.append(p)
    return files


def _run_child(path: Path, seed: int, timeout: float) -> dict:
    cmd = [sys.executable, __file__, "--one", str(path), "--seed", str(seed)]
    t0 = time.monotonic()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"file": str(path), "error": f"timed out after {timeout:.0f} s"}
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-3:]
        return {"file": str(path), "error": f"exit {done.returncode}: {' | '.join(tail)[:500]}"}
    row = json.loads(done.stdout.strip().splitlines()[-1])
    row["seconds"] = round(time.monotonic() - t0, 2)
    return row


def sweep(args) -> None:
    files = _files(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out.exists() and args.resume:
        seen = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    todo = [p for p in files if str(p) not in seen]
    print(f"{len(files)} files, {len(todo)} to run", file=sys.stderr)
    with open(out, "a") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_run_child, p, i, args.timeout): p for i, p in enumerate(todo)}
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", file=sys.stderr)


def summary(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    totals: dict[str, int] = {}
    for r in rows:
        for k, v in r.get("counts", {}).items():
            totals[k] = totals.get(k, 0) + v
    loaded = [r for r in rows if "n_functions" in r]
    print(
        f"files: {len(rows)}; loaded: {len(loaded)}; load refused: "
        f"{sum('load_error' in r for r in rows)}; child errors: {sum('error' in r for r in rows)}"
    )
    print("expressions by source: " + ", ".join(f"{k} {v}" for k, v in sorted(totals.items())))
    print(f"expressions in all: {sum(totals.values())}")
    print(f"refused by the tree: {sum(r.get('n_refused', 0) for r in rows)}")
    print(f"round-trip failures: {sum(r.get('n_round_trip_failures', 0) for r in rows)}")
    print(
        f"functions compared: {sum(r.get('n_swapped', 0) for r in loaded)} of "
        f"{sum(r.get('n_functions', 0) for r in loaded)}, each print in turn, at "
        f"{sum(r.get('n_values', 0) for r in loaded)} values in all"
    )
    print(f"printed texts ExprTk refused: {sum(len(r.get('swap_failures', [])) for r in loaded)}")
    print(f"value differences: {sum(r.get('n_value_differences', 0) for r in loaded)}")
    for r in rows:
        bad = {
            k: r[k]
            for k in ("error", "problems", "refused", "swap_failures", "value_differences")
            if r.get(k)
        }
        if bad:
            print(json.dumps({"file": r["file"], **bad})[:2000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--net", action="append", help="a directory of .net files (recursive)")
    ap.add_argument("--sbml", action="append", help="a directory of SBML .xml files (recursive)")
    ap.add_argument("--out", help="the JSON-lines file to append rows to")
    ap.add_argument("--resume", action="store_true", help="skip files --out already has")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per model")
    ap.add_argument("--summary", help="print the totals of a JSON-lines file")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(check_one(Path(args.one), args.seed)))
    elif args.summary:
        summary(args.summary)
    elif args.out:
        sweep(args)
    else:
        ap.error("give --out with --net/--sbml, or --summary")


if __name__ == "__main__":
    main()
