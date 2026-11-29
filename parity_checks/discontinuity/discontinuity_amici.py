#!/usr/bin/env python3
"""The discontinuity suite on AMICI, against bngsim (issue #2036, phase 0 of #1781).

An on-demand tool, like the corpus A/B: AMICI is in no dependency and no CI leg.
The records themselves are made by ``discontinuity_draws.py record``, with
``--engine amici`` for AMICI's; this tool builds AMICI's models, plans the
draws, gives each point its verdict, and probes a point by hand.

    build                   build every case in AMICI (cached), N at a time,
                            and say which AMICI cannot be given
    plan                    time each point once on both engines, failures
                            included, and write the points either takes 50 ms
                            or more on, and the others, as key files for
                            record --keys-from
    attribute BN AM         each point's verdict from a bngsim record and an
                            AMICI record; --write commits them under amici-verdicts/
    probe KEY --draw I      both engines' runs of one point at one draw, with
                            AMICI's log, and AMICI a decade tighter

The README's "AMICI on the suite" gives the whole run and what it found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / "rr_parity"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _cases():
    from _cases import BY_NAME

    return dict(BY_NAME)


# ── build ───────────────────────────────────────────────────────────────────


def _build_one(name: str) -> tuple[str, dict]:
    for p in (HERE, HERE.parent, HERE.parent / "rr_parity"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import _amici as A
    from _cases import BY_NAME

    return name, A.coverage([BY_NAME[name]], log=lambda m: None)[name]


def cmd_build(args) -> int:
    import multiprocessing as mp

    from _cases import CASES

    names = [c.name for c in CASES if not c.steady]
    if args.cases:
        names = [n for n in args.cases.split(",") if n]
    out = {}
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for name, c in pool.imap_unordered(_build_one, names):
            out[name] = c
            what = f"in ({c['build_seconds']} s)" if c["in"] else f"out: {c['why']}"
            print(f"{name:28s} {what}", flush=True)
    n_in = sum(1 for c in out.values() if c["in"])
    print(f"{n_in} of {len(out)} cases built; AMICI cannot be given {len(out) - n_in}")
    return 0


# ── plan ────────────────────────────────────────────────────────────────────

#: A point that takes this long on either engine, failing or not, runs on few
#: draws: the triangles' AMICI runs struggle for seconds before they fail, and
#: a record keeps no time for a run that fails.
SLOW_SECONDS = 0.05


def _time_case(name: str) -> dict[str, list[float | None]]:
    """``{key: [bngsim's seconds, AMICI's seconds]}`` for every time course of
    case ``name`` at d = 0, each point once on each engine after the case is
    compiled, judging included (a record pays for it too); None where AMICI is
    not given the point."""
    for p in (HERE, HERE.parent, HERE.parent / "rr_parity"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import time

    import _amici as A
    import _sweep as S
    from _cases import BY_NAME

    case = BY_NAME[name]
    amici = S.Options(engine="amici")
    try:
        A.engine(case)
        given = True
    except A.CannotExpress:
        given = False
    out: dict[str, list[float | None]] = {}
    for row in case.rows():
        S.warm(case, row)
        for p in case._product(row):
            t = time.perf_counter()
            S.run_point(case, p)
            times: list[float | None] = [time.perf_counter() - t, None]
            if given and A.point_out(case, p) is None:
                t = time.perf_counter()
                S.run_point(case, p, options=amici)
                times[1] = time.perf_counter() - t
            out[case.key(p)] = times
    return out


def split_by_time(times: dict[str, list[float | None]], slow: float = SLOW_SECONDS):
    """``(fast, slow)``: the points both engines run in under ``slow`` seconds,
    and the others."""
    bound = {k for k, ts in times.items() if any(t is not None and t >= slow for t in ts)}
    return set(times) - bound, bound


def cmd_plan(args) -> int:
    import multiprocessing as mp

    from _cases import CASES

    names = [c.name for c in CASES if not c.steady]
    if args.cases:
        names = [n for n in args.cases.split(",") if n]
    times: dict[str, list[float | None]] = {}
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for got in pool.imap_unordered(_time_case, names):
            times.update(got)
    fast, slow = split_by_time(times, args.seconds)
    for path, keys in ((args.fast, fast), (args.slow, slow)):
        Path(path).write_text("".join(k + "\n" for k in sorted(keys)))
    if args.times:
        Path(args.times).write_text(json.dumps(times, indent=0, sort_keys=True) + "\n")
    print(
        f"{len(times)} points timed: {len(fast)} under {args.seconds:g} s on both engines "
        f"(to {args.fast}), {len(slow)} at or over it on either (to {args.slow})"
    )
    return 0


# ── attribute ───────────────────────────────────────────────────────────────


def cmd_attribute(args) -> int:
    import _attribute as T

    res = T.attribute(Path(args.bngsim), Path(args.amici), _cases(), q=args.q)
    counts: dict[str, int] = {}
    for line in res["lines"].values():
        counts[line["verdict"]] = counts.get(line["verdict"], 0) + 1
    print(
        f"{len(res['lines'])} points: " + ", ".join(f"{v} {counts.get(v, 0)}" for v in T.VERDICTS)
    )
    if args.write:
        for path in T.write(res, Path(args.out)):
            print(f"wrote {path}")
    else:
        print(T.report_md(res))
    return 0


# ── probe ───────────────────────────────────────────────────────────────────


def cmd_probe(args) -> int:
    import _draws as D
    import _sweep as S
    from _case import Point
    from bngsim._check_amici import _amici_log_to

    cases = _cases()
    name = args.key.split("|", 1)[0].split("[", 1)[0]
    case = cases.get(name)
    if case is None:
        raise SystemExit(f"no case {name!r}")
    pts = [p for p in case._product() if case.key(p) == args.key]
    if not pts:
        raise SystemExit(f"{args.key}: no such point")
    p = pts[0]
    d = D.draw_set(args.set)[args.draw]
    c = D.drawn(case, d)
    print(
        f"{args.key} at draw {args.draw} of {args.set} (d = {d!r}, atol = {p.rtol * c.atol_ratio!r})"
    )
    rows = [("bngsim", S.run_point(c, p))]
    errors: list[str] = []
    with _amici_log_to(errors):
        rows.append(("AMICI", S.run_point(c, p, options=S.Options(engine="amici"))))
        tight = Point(p.row, p.rtol / 10, p.grid, p.sens, p.engine)
        rows.append(
            (
                f"AMICI at rtol {tight.rtol:g}",
                S.run_point(c, tight, options=S.Options(engine="amici")),
            )
        )
    for who, r in rows:
        ratios = {
            k: r.extra.get(k) for k in ("state_ratio", "sens_ratio") if r.extra.get(k) is not None
        }
        print(f"  {who:22s} {r.outcome:10s} {r.subclass or ''} {ratios}")
        print(f"  {'':22s} {r.note}")
    for e in errors[:5]:
        print(f"  AMICI's log: {e}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build every case in AMICI")
    b.add_argument("--cases", help="comma-separated case names (default: every time course)")
    b.add_argument("--workers", type=int, default=4)
    b.set_defaults(fn=cmd_build)

    p = sub.add_parser("plan", help="split the points by how long each engine takes on them")
    p.add_argument("--fast", required=True, help="write the points both engines run quickly here")
    p.add_argument("--slow", required=True, help="write the others here")
    p.add_argument("--seconds", type=float, default=SLOW_SECONDS, help="the line between them")
    p.add_argument("--cases", help="comma-separated case names (default: every time course)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--times", help="write each point's two times here")
    p.set_defaults(fn=cmd_plan)

    a = sub.add_parser("attribute", help="each point's verdict from two records")
    a.add_argument("bngsim")
    a.add_argument("amici")
    a.add_argument("--q", type=float, default=0.01)
    a.add_argument("--write", action="store_true", help="write the verdicts under --out")
    a.add_argument("--out", default=str(HERE / "amici-verdicts"))
    a.set_defaults(fn=cmd_attribute)

    pr = sub.add_parser("probe", help="both engines' runs of one point at one draw")
    pr.add_argument("key")
    pr.add_argument("--draw", type=int, default=0)
    pr.add_argument("--set", default="runs1915")
    pr.set_defaults(fn=cmd_probe)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
