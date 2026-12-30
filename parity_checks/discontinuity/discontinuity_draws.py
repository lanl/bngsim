#!/usr/bin/env python3
"""The discontinuity suite under many atol draws (issue #2002, phase 0 of #1781).

An on-demand tool, like the corpus A/B: it is in no CI leg and no nightly.

    record DIR --set S      run the chosen points under draw set S into DIR,
                            resuming a record that is already there; with
                            --engine amici, on AMICI instead (#2036)
    status DIR              how far a record has got
    summary DIR             each point's outcome counts and ratio quantiles
    compare A B             two records' distributions, point by point
    flips --record S=DIR    regenerate _cases/_flips.py (--check or --write)

Run ``record`` under the memory watchdog::

    python watchdog.py --gb 40 --secs 43200 -- \\
        .venv/bin/python parity_checks/discontinuity/discontinuity_draws.py \\
        record /tmp/draws/main --set runs1915 --families slide --workers 12

The README's "Judging a change by distributions" says when to read a record
rather than the nightly's rows, and how a change of the engine is judged.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / "rr_parity"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: Options the sweep sets itself, which a record may not override.
RESERVED_SIM = frozenset({"model", "method", "sensitivity_params", "codegen"})
RESERVED_RUN = frozenset(
    {"t_span", "rtol", "atol", "timeout", "n_points", "sample_times", "t_start", "t_end"}
)


def _option(text: str) -> tuple[str, object]:
    name, sep, value = text.partition("=")
    if not sep or not name.isidentifier():
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE")
    try:
        return name, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return name, value


def _options(args) -> dict:
    sim = dict(args.sim_option or [])
    run = dict(args.run_option or [])
    bad = sorted(set(sim) & RESERVED_SIM) + sorted(set(run) & RESERVED_RUN)
    if bad:
        raise SystemExit(f"the sweep sets {bad} itself; a record may not override them")
    engine = getattr(args, "engine", None)
    if engine and (sim or run):
        raise SystemExit(
            f"--sim-option and --run-option are bngsim's; the {engine} engine takes none"
        )
    out = {"sim": sim, "run": run}
    if engine:
        out["engine"] = engine
    return out


def _keys_from(path: str | None) -> set[str] | None:
    """The point keys a file lists, one a line (blank lines and # comments
    skipped), or None."""
    if not path:
        return None
    keys = set()
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(line)
    if not keys:
        raise SystemExit(f"--keys-from {path}: lists no key")
    return keys


def _cases(args):
    from _cases import BY_NAME, CASES

    names = [n for n in (args.cases or "").split(",") if n]
    if names == ["table"]:
        from _cases._flips_input import set_of

        names = [n for n in BY_NAME if set_of(n) == args.set]
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        raise SystemExit(f"unknown cases {unknown}; the suite holds {sorted(BY_NAME)}")
    fams = [f for f in (args.families or "").split(",") if f]
    out = [BY_NAME[n] for n in names] if names else list(CASES)
    if fams:
        out = [c for c in out if c.family in fams]
    if not out:
        raise SystemExit("the selection holds no case")
    return out


def _indices(text: str | None, n: int) -> list[int]:
    if not text:
        return list(range(n))
    a, sep, b = text.partition(":")
    lo = int(a) if a else 0
    hi = int(b) if sep and b else (n if sep else lo + 1)
    if not (0 <= lo < hi <= n):
        raise SystemExit(f"--draws {text!r} is outside the set's 0:{n}")
    return list(range(lo, hi))


def _by_draws(args, rows: dict, n: int) -> list[tuple[dict, list[int], int]]:
    """The rows to run, each part with its draws and the draws per job: all of
    ``--draws``, but for ``--cases table`` those the flip table counts. A case
    it counts few of (``FEW_RUNS``) is a slow one, so its jobs are short."""
    from _cases._flips_input import FEW_RUNS

    every = _indices(args.draws, n)
    few = FEW_RUNS if args.cases == "table" else {}
    parts: dict[int, dict] = {}
    for rid, row in rows.items():
        parts.setdefault(few.get(row[0].name, n), {})[rid] = row
    return [
        (part, [i for i in every if i < runs], args.chunk if runs == n else 2)
        for runs, part in sorted(parts.items())
    ]


def cmd_record(args) -> int:
    import _draws as D
    from _case import SteadyState

    options = _options(args)
    rows = D.select(_cases(args), args.points, args.keys)
    wanted = _keys_from(args.keys_from)
    if wanted is not None:
        have = {case.key(p) for case, _, pts in rows.values() for p in pts}
        stray = len(wanted - have)
        if stray:
            print(
                f"--keys-from: {stray} of its {len(wanted)} keys match no point of the selection",
                flush=True,
            )
        rows = {
            rid: (case, row, [p for p in pts if case.key(p) in wanted])
            for rid, (case, row, pts) in rows.items()
            if any(case.key(p) in wanted for p in pts)
        }
    cover = None
    if options.get("engine") == "amici":
        import _amici as A

        print("checking which cases AMICI can be given (building those not cached)", flush=True)
        rows, cover = A.restrict(rows, log=lambda m: print(m, flush=True))
        print(f"left out for AMICI: {len(cover['points_out'])} points", flush=True)
    if not rows:
        raise SystemExit("the selection holds no point")
    for case, _, pts in rows.values():
        for p in pts:
            if (options["sim"] or options["run"]) and p.engine == "diffrax":
                raise SystemExit(f"{case.key(p)}: solver options do not apply to diffrax points")
            if options["run"] and isinstance(p.grid, SteadyState):
                raise SystemExit(f"{case.key(p)}: run options do not apply to steady states")
    n = len(D.draw_set(args.set))
    if cover is not None:
        import _amici as A

        Path(args.dir).mkdir(parents=True, exist_ok=True)
        A.write_coverage(Path(args.dir), cover)
    for part, indices, chunk in _by_draws(args, rows, n):
        out = D.run_record(
            Path(args.dir),
            part,
            args.set,
            indices,
            workers=args.workers,
            chunk=chunk,
            job_gb=args.job_gb,
            options=options,
            label=args.label,
            retry_lost=args.retry_lost,
            log=lambda msg: print(msg, flush=True),
        )
        print(json.dumps(out), flush=True)
    return 0


def _range(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    a, sep, b = text.partition(":")
    if not sep:
        raise SystemExit(f"{text!r} is not A:B")
    return int(a or 0), int(b) if b else 10**9


def _all_cases() -> dict:
    from _cases import BY_NAME

    return dict(BY_NAME)


def cmd_status(args) -> int:
    import _draws_stats as ST

    rec, pts = ST.points(Path(args.dir), _all_cases(), allow_foreign=True)
    head = rec.header
    by_case: dict[str, list[int]] = {}
    for pt in pts.values():
        if not pt.converge:
            by_case.setdefault(pt.case, []).append(pt.n)
    print(f"{args.dir}: {head['label'] or '(no label)'}")
    b = head["build"]
    who = (
        f"AMICI {b['amici']} ({(b.get('amici_commit') or '?')[:9]}, SUNDIALS {b.get('sundials')}) "
        f"with bngsim {b['bngsim']['bngsim']}"
        if b.get("engine")
        else f"bngsim {b['bngsim']}"
    )
    print(
        f"  set {head['set']['name']} ({head['set']['n']} draws), {who} "
        f"at {b.get('git_rev') or '?'}{' (dirty)' if b.get('git_dirty') else ''}"
        f", options {head['options']}"
    )
    lost = sum(
        pt.types.get(("TIMEOUT", "job"), 0)
        + pt.types.get(("EXCEPTION", "dead"), 0)
        + pt.types.get(("EXCEPTION", "memory"), 0)
        for pt in pts.values()
    )
    print(
        f"  {len(by_case)} cases, {sum(len(v) for v in by_case.values())} points; lost runs {lost}; "
        f"lines from another build or suite {len(rec.foreign)}"
    )
    for name, ns in sorted(by_case.items()):
        print(f"  {name:28s} {len(ns):5d} points, draws {min(ns)}..{max(ns)}")
    return 0


def cmd_summary(args) -> int:
    import _draws_stats as ST

    cases = _all_cases()
    rec, pts = ST.points(Path(args.dir), cases, _range(args.draws))
    if args.json:
        Path(args.json).write_text(
            json.dumps(ST.summary(Path(args.dir), cases, _range(args.draws)), indent=1) + "\n"
        )
    rows: dict[str, dict[str, int]] = {}
    marks_passed, unmarked_fail = [], []
    for k, pt in pts.items():
        r = rows.setdefault(pt.case, {"points": 0, "pass": 0, "fail": 0, "flip": 0, "converge": 0})
        if pt.converge:
            r["converge"] += 1
            if pt.passed != pt.n and pt.known is None:
                unmarked_fail.append((k, pt))
            continue
        r["points"] += 1
        r["pass" if pt.passed == pt.n else "fail" if pt.passed == 0 else "flip"] += 1
        if pt.known is not None and pt.passed:
            marks_passed.append((k, pt))
    print(f"{'case':28s} points   pass   fail   flip  converge rows")
    for name, r in sorted(rows.items()):
        print(
            f"{name:28s} {r['points']:6d} {r['pass']:6d} {r['fail']:6d} {r['flip']:6d} {r['converge']:6d}"
        )
    print(f"marks that passed on some draw: {len(marks_passed)}")
    for k, pt in marks_passed[:20]:
        print(f"  {k}: passed {pt.passed} of {pt.n}")
    print(f"convergence rows of kept points failing on some draw: {len(unmarked_fail)}")
    for k, pt in unmarked_fail[:20]:
        print(f"  {k}: failed {pt.failed} of {pt.n}")
    return 0


def cmd_compare(args) -> int:
    import _draws_stats as ST

    cases = _all_cases()
    ra, a = ST.points(Path(args.a), cases, _range(args.a_draws))
    rb, b = ST.points(Path(args.b), cases, _range(args.b_draws))
    for name in ("set", "suite", "host", "env"):
        if ra.header.get(name) != rb.header.get(name):
            print(
                f"note: the records differ in their {name}: {ra.header.get(name)} and "
                f"{rb.header.get(name)}",
                file=sys.stderr,
            )
    cmp = ST.compare(a, b, cases, q=args.q)
    md = ST.report_md(cmp, ra.header["label"] or args.a, rb.header["label"] or args.b)
    if args.json:
        Path(args.json).write_text(json.dumps(cmp, indent=1) + "\n")
    if args.md:
        Path(args.md).write_text(md)
    else:
        print(md)
    return 0


def cmd_flips(args) -> int:
    import _flipgen as G

    records = {}
    for item in args.record or []:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--record {item!r} is not SET=DIR")
        records[name] = Path(path)
    g = G.generate(records, _all_cases())
    text = G.render(g)
    kinds = Counter(why if why in G.I.KINDS else "near miss" for _, _, why in g.entries.values())
    print(f"entries by kind: {dict(kinds)}")
    for p in g.problems:
        print(f"PROBLEM {p}")
    diffs = G.check(g)
    for d in diffs:
        print(f"DIFFERS {d}")
    if args.write:
        if g.problems:
            raise SystemExit("not written: the records leave problems above")
        target = HERE / "_cases" / "_flips.py"
        target.write_text(_formatted(text))
        print(f"wrote {target}")
    elif args.out:
        Path(args.out).write_text(_formatted(text))
    if g.problems or (args.check and diffs):
        return 1
    print(
        "matches the committed _cases/_flips.py"
        if not diffs
        else "differs from the committed table"
    )
    return 0


def _formatted(text: str) -> str:
    """The text as ruff formats it, where ruff is installed."""
    import shutil
    import subprocess

    ruff = shutil.which("ruff") or str(Path(sys.executable).with_name("ruff"))
    try:
        res = subprocess.run(
            [ruff, "format", "--stdin-filename", str(HERE / "_cases" / "_flips.py"), "-"],
            input=text,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return text
    return res.stdout if res.returncode == 0 else text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record", help="run points under a draw set into a record")
    r.add_argument("dir")
    r.add_argument("--set", required=True, help="a named draw set, or random:SEED:N")
    r.add_argument("--draws", help="A:B, the slice of the set to run (default: all of it)")
    r.add_argument(
        "--cases",
        help="comma-separated case names, or 'table': those the flip table measures on this set "
        "(default: all)",
    )
    r.add_argument("--families", help="comma-separated families")
    r.add_argument("--points", default="all", help="all, kept, marked, flips or slice")
    r.add_argument("--keys", help="a glob on the point keys")
    r.add_argument("--keys-from", help="a file of point keys, one a line: run only those")
    r.add_argument(
        "--engine",
        choices=("amici",),
        help="run the points on AMICI instead of bngsim, judged by the same rule (#2036)",
    )
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--chunk", type=int, default=24, help="draws per job")
    r.add_argument("--job-gb", type=float, default=4.0, help="memory cap per job")
    r.add_argument("--sim-option", type=_option, action="append", help="NAME=VALUE for Simulator")
    r.add_argument("--run-option", type=_option, action="append", help="NAME=VALUE for run()")
    r.add_argument("--label", default="")
    r.add_argument("--retry-lost", action="store_true", help="run again the draws their jobs lost")
    r.set_defaults(fn=cmd_record)

    st = sub.add_parser("status", help="how far a record has got")
    st.add_argument("dir")
    st.set_defaults(fn=cmd_status)

    sm = sub.add_parser("summary", help="each point's distribution")
    sm.add_argument("dir")
    sm.add_argument("--draws", help="A:B, the draw indices to read")
    sm.add_argument("--json", help="write every point's distribution here")
    sm.set_defaults(fn=cmd_summary)

    c = sub.add_parser("compare", help="two records, point by point")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--a-draws", help="A:B of record a's draws")
    c.add_argument("--b-draws", help="A:B of record b's draws")
    c.add_argument("--q", type=float, default=0.01, help="false discovery rate")
    c.add_argument("--json")
    c.add_argument("--md", help="write the Markdown report here (default: print it)")
    c.set_defaults(fn=cmd_compare)

    f = sub.add_parser("flips", help="regenerate _cases/_flips.py from records")
    f.add_argument("--record", action="append", help="SET=DIR, one per draw set")
    g = f.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="compare with the committed table")
    g.add_argument("--write", action="store_true", help="write _cases/_flips.py")
    g.add_argument("--out", help="write the generated table here")
    f.set_defaults(fn=cmd_flips)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
