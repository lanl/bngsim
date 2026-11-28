#!/usr/bin/env python3
"""The discontinuity suite under many atol draws (issue #2002, phase 0 of #1781).

An on-demand tool, like the corpus A/B: it is in no CI leg and no nightly.

    record DIR --set S      run the chosen points under draw set S into DIR,
                            resuming a record that is already there
    status DIR              how far a record has got
    summary DIR             each point's outcome counts and ratio quantiles
    compare A B             two records' distributions, point by point
    flips --record S=DIR    regenerate _cases/_flips.py (--check or --write)

Run ``record`` under the memory watchdog::

    python watchdog.py --gb 40 --secs 43200 -- \\
        .venv/bin/python parity_checks/discontinuity/discontinuity_draws.py \\
        record /tmp/draws/main --set runs1915 --families slide --workers 12

The README's "Judging a change by distributions" says when to read a record
rather than the nightly's rows, and how #1781's phase 3 is to be judged.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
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
    return {"sim": sim, "run": run}


def _cases(args):
    from _cases import BY_NAME, CASES

    names = [n for n in (args.cases or "").split(",") if n]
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


def cmd_record(args) -> int:
    import _draws as D
    from _case import SteadyState

    options = _options(args)
    rows = D.select(_cases(args), args.points, args.keys)
    if not rows:
        raise SystemExit("the selection holds no point")
    for case, _, pts in rows.values():
        for p in pts:
            if (options["sim"] or options["run"]) and p.engine == "diffrax":
                raise SystemExit(f"{case.key(p)}: solver options do not apply to diffrax points")
            if options["run"] and isinstance(p.grid, SteadyState):
                raise SystemExit(f"{case.key(p)}: run options do not apply to steady states")
    n = len(D.draw_set(args.set))
    out = D.run_record(
        Path(args.dir),
        rows,
        args.set,
        _indices(args.draws, n),
        workers=args.workers,
        chunk=args.chunk,
        job_gb=args.job_gb,
        options=options,
        label=args.label,
    )
    print(json.dumps(out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record", help="run points under a draw set into a record")
    r.add_argument("dir")
    r.add_argument("--set", required=True, help="a named draw set, or random:SEED:N")
    r.add_argument("--draws", help="A:B, the slice of the set to run (default: all of it)")
    r.add_argument("--cases", help="comma-separated case names (default: all)")
    r.add_argument("--families", help="comma-separated families")
    r.add_argument("--points", default="all", help="all, kept, marked, flips or slice")
    r.add_argument("--keys", help="a glob on the point keys")
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--chunk", type=int, default=24, help="draws per job")
    r.add_argument("--job-gb", type=float, default=4.0, help="memory cap per job")
    r.add_argument("--sim-option", type=_option, action="append", help="NAME=VALUE for Simulator")
    r.add_argument("--run-option", type=_option, action="append", help="NAME=VALUE for run()")
    r.add_argument("--label", default="")
    r.set_defaults(fn=cmd_record)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
