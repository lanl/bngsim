#!/usr/bin/env python3
"""The held engine judged against the default engine by the contract's D10 (#2059).

D10 (docs/development/integrator-contract.md, "How phase 3 is judged against
this record") says what the held engine (``Simulator(model, switches="held")``)
has to do better than, or as well as, the default engine. The evidence is
committed under ``d10-judgement/``:

* ``points.jsonl``: every point of the discontinuity suite that failed on any
  draw on either engine, with both engines' counts and kinds of failure. A point
  that is not listed passed on every draw on both;
* ``records.json``: the two draw records, how many points each family has, and
  the pooled rates of rare failures;
* ``corpora.json``: each parity leg on the held engine against its baseline;
* ``refusals.json``: each model that the default engine runs and the held engine
  refuses, with whether the default engine was right;
* ``timing.jsonl``: a run of each switched corpus model on both engines, repeated
  as a fit repeats it, and the time to build its ``Simulator``;
* ``slow.keys``: the points that take either engine 50 ms or more, which were run on
  the first 24 draws alone;
* ``issues.json``: the open bugs that #1781 expected the held engine to retire;
* ``items.json``: the verdict on each of D10's items, and ``worse.json``: where the held
  engine does worse than the default one;
* ``found.json``, ``raised.json`` and ``left.json``: the faults of the held engine that
  the comparison found and that are fixed, the cases raised on #2059 before it, and
  what is known to be left.

``points`` writes the first two from two summaries and their comparison
(``discontinuity_draws.py``), and ``render`` writes ``REPORT.md`` from them all::

    python discontinuity_draws.py summary runs/live --json live.json
    python discontinuity_draws.py summary runs/held --json held.json
    python discontinuity_draws.py compare runs/live runs/held --json compare.json
    python d10_judgement.py points --default live.json --held held.json --compare compare.json
    python d10_judgement.py render
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "d10-judgement"
AMICI = HERE.parent / "discontinuity" / "amici-verdicts"
REPORT = DATA / "REPORT.md"

_ISSUE = "https://github.com/lanl/bngsim/issues/"
_KINDS = {
    "new": "new parameter values, to t = 10",
    "same": "the same values again, to t = 10",
    "sens": "sensitivities, new values, to t = 10",
    "long": "new parameter values, to t = 100",
    "new1000": "new parameter values, to t = 1,000",
    "same1000": "the same values again, to t = 1,000",
    "new10000": "new parameter values, to t = 10,000",
    "same10000": "the same values again, to t = 10,000",
}


def _json(name: str):
    return json.loads((DATA / name).read_text())


def _lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / name).read_text().splitlines()]


def _amici_design() -> set[str]:
    """The points that the comparison with AMICI put on bngsim's design (#2036)."""
    return {
        line["key"]
        for path in sorted((AMICI / "verdicts").glob("*.jsonl"))
        for line in map(json.loads, path.read_text().splitlines())
        if line["verdict"] == "design"
    }


# ── The points ───────────────────────────────────────────────────────────────


def _side(point: dict) -> dict:
    kinds = {k: v[0] for k, v in sorted(point["signatures"].items())}
    out: dict = {"n": point["n"], "failed": point["n"] - point["passed"]}
    return out | ({"kinds": kinds} if out["failed"] else {})


def cmd_points(args) -> int:
    """``points.jsonl`` and ``records.json``, from two summaries and their comparison."""
    sys.path.insert(0, str(AMICI.parent))
    from _cases import BY_NAME
    from _draws_stats import family_of

    default, held = (json.loads(Path(p).read_text()) for p in (args.default, args.held))
    compare = json.loads(Path(args.compare).read_text())
    a, b = default["points"], held["points"]
    if a.keys() != b.keys():
        print(f"the records differ in {len(a.keys() ^ b.keys())} points", file=sys.stderr)
        return 1
    if missing := _amici_design() - b.keys():
        print(f"{len(missing)} of AMICI's points are in neither record", file=sys.stderr)
        return 1
    families: dict[str, int] = {}
    lines = []
    for key in sorted(a):
        family = family_of(key, BY_NAME)
        families[family] = families.get(family, 0) + 1
        if a[key]["passed"] == a[key]["n"] and b[key]["passed"] == b[key]["n"]:
            continue
        line = {"key": key, "family": family, "default": _side(a[key]), "held": _side(b[key])}
        known = a[key]["known"] or b[key]["known"]
        lines.append(line | ({"mark": known} if known else {}))
    DATA.mkdir(exist_ok=True)
    (DATA / "points.jsonl").write_text(
        "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines)
    )
    records = {
        "default": default["header"],
        "held": held["header"],
        "q": compare["q"],
        "points": len(a),
        "converge": sum("|converge," in key for key in a),
        "runs": sum(p["n"] for key, p in a.items() if "|converge," not in key),
        "families": dict(sorted(families.items())),
        "worse": sorted(r["key"] for r in compare["rate_changed"] if r["direction"] == "worse"),
        "new_types": {r["key"]: r["types"] for r in compare["new_types"]},
        "pooled": compare["pooled"],
    }
    for side in ("default", "held"):
        records[side]["build"].pop("package", None)  # a path on the machine that recorded it
    (DATA / "records.json").write_text(json.dumps(records, indent=1) + "\n")
    print(f"{len(lines)} of {len(a)} points failed on some draw")
    return 0


# ── The report ───────────────────────────────────────────────────────────────


def _table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]


def _issue(number: int) -> str:
    return f"[#{number}]({_ISSUE}{number})"


def _failed(side: dict) -> str:
    return f"{side['failed']}/{side['n']}"


def _build(header: dict) -> str:
    b = header["build"]
    return f"bngsim {b['bngsim']} at {b['git_rev'][:12]}, on {header['host']['cpu']}"


def _points_section(points: list[dict], rec: dict) -> list[str]:
    by_family: dict[str, list[dict]] = {}
    for p in points:
        by_family.setdefault(p["family"], []).append(p)
    rows = []
    for family, n in rec["families"].items():
        ps = by_family.get(family, [])
        rows.append(
            [family, n, *(sum(p[s]["failed"] > 0 for p in ps) for s in ("default", "held"))]
        )
    rows.append(["all", *(sum(r[i] for r in rows) for i in (1, 2, 3))])
    left = [p for p in points if p["held"]["failed"]]
    out = [
        "## The discontinuity suite",
        "",
        f"- default engine: {_build(rec['default'])}",
        f"- held engine: {_build(rec['held'])}",
        "- the changes between the two builds are to the held engine alone. `records.json` marks both "
        "builds as changed from their commit, because of one untracked link in the source folder",
        f"- {rec['points']:,} points and {rec['runs']:,} runs on each engine, over the draw set "
        f"`{rec['held']['set']['name']}`: 480 draws a point, or 24 for the slow ones",
        f"- {rec['converge']:,} of these points are not runs of their own. They check that the error "
        "falls with the tolerance over the runs of the others",
        "- not recorded: the 46 points of the JAX engine (`diffrax`) and the 2 of "
        "`many_switches_3000`, which take too long to run 480 times. The nightly run has them",
        "",
        "The points that failed on at least one draw:",
        "",
        *_table(["family", "points", "default", "held"], rows),
        "",
        "Failures of the points that nearly always pass, pooled over each family (D10's fourth item). "
        "These are the points that fail on at most 5% of the draws on both engines. A point that "
        "always fails on the default engine and rarely on the held one is not among them. It is in "
        "the next table.",
        "",
        *_table(
            ["family", "points", "default failed/runs", "held failed/runs"],
            [[f, v["points"], v["a"], v["b"]] for f, v in rec["pooled"].items()],
        ),
        "",
        f"### The {len(left)} points that still fail on the held engine",
        "",
        *_table(
            ["point", "default failed", "held failed", "kinds on held", "issue"],
            [
                [
                    f"`{p['key']}`",
                    _failed(p["default"]),
                    _failed(p["held"]),
                    ", ".join(f"`{k}`" for k in p["held"]["kinds"]),
                    _issue(p["mark"]) if "mark" in p else "",
                ]
                for p in left
            ],
        ),
        "",
        "In the `log_surface` points the rate is `if(X>0, log(X), 0)` and X reaches 0, where the rate "
        "goes to minus infinity. The run is right to stop. The points ask for the held engine's own "
        "error code, and it sometimes stops with a general `SimulationError` or a stalled solver "
        "instead. The default engine fails them on every draw.",
        "",
    ]
    return out


def _marks_section(points: list[dict]) -> list[str]:
    """How the points marked for an issue stand. One that passes on both is not in the list."""
    by_issue: dict[int, list[dict]] = {}
    for p in points:
        if "mark" in p:
            by_issue.setdefault(p["mark"], []).append(p)
    return [
        "### By issue",
        "",
        "The points that fail on some draw and carry an issue's mark:",
        "",
        *_table(
            ["issue", "points", "fail on default", "fail on held"],
            [
                [
                    _issue(i),
                    len(ps),
                    *(sum(p[s]["failed"] > 0 for p in ps) for s in ("default", "held")),
                ]
                for i, ps in sorted(by_issue.items())
            ],
        ),
        "",
    ]


def _timing_section(timing: list[dict]) -> list[str]:
    rows = []
    for kind, what in _KINDS.items():
        pairs = [(t["file"], *t[kind]) for t in timing if kind in t]
        ratios = [held / default for _, default, held in pairs]
        rows.append(
            [
                what,
                len(pairs),
                f"{statistics.median(ratios):.2f}",
                sum(r < 0.5 for r in ratios),
                sum(r > 1.1 for r in ratios),
                sum(r > 2 for r in ratios),
                f"{sum(p[1] for p in pairs):,.0f}",
                f"{sum(p[2] for p in pairs):,.0f}",
            ]
        )

    def slowest(kind: str) -> list[str]:
        slow = [(t[kind][1] / t[kind][0], t["file"], *t[kind]) for t in timing if kind in t]
        return _table(
            ["model", "default ms", "held ms", "ratio"],
            [[f, f"{a:,.2f}", f"{b:,.2f}", f"{r:.1f}"] for r, f, a, b in sorted(slow)[:-11:-1]],
        )

    return [
        "## Repeated runs",
        "",
        "The time of one run where a fit makes many, in milliseconds. One `Simulator` is kept and run "
        'up to 40 times, and the least time is taken. "New parameter values" moves every parameter '
        'that is not 0 or 1 by up to 0.1% before each run. "Sensitivities" are to four of them, and '
        "to two starting values where the model allows it. The models are those of BioModels, and of "
        "this repository's BioNetGen parity runs, that have a switch or an event. A run that failed "
        "on either engine is not counted. The runs to t = 1,000 and 10,000 were repeated up to 12 "
        "times, with a limit of 15 or 20 s for a run. With new values, 29 of the models that ran to "
        "t = 10 are missing at t = 10,000: 26 because a run failed on one of the engines, and three "
        "because they take longer than that on both (BIOMD0000000408, MODEL0406553884 and "
        "MODEL0406793751). So each row of the table is over the models that ran in it, and the totals "
        "of two rows are not of the same models. The times are of the engine with the first seven of "
        'the faults listed under "What the comparison found, now fixed" put right. The three models of '
        "the eighth, and the slowest runs with the same values, were timed again with all eight. `timing.jsonl` also has the time to build the "
        "`Simulator` (`build`), once the model's code is compiled.",
        "",
        *_table(
            [
                "runs",
                "models",
                "median held/default",
                "under half",
                "over 1.1",
                "over 2",
                "default, all models",
                "held, all models",
            ],
            rows,
        ),
        "",
        "The models that slow down most, with new parameter values and to t = 10:",
        "",
        *slowest("new"),
        "",
        "And to t = 10,000. The three slowest have tens of thousands of crossings or more. When a parameter "
        "changes, the held engine lists them all again before the run, in Python, and it keeps the "
        "list when nothing changes. Many of the others take about twice as long over the same number "
        "of steps, because the engine looks inside each step for a switch that the solver passed over:",
        "",
        *slowest("new10000"),
        "",
    ]


def facts() -> dict:
    """What ``items.json`` quotes, counted from the data."""
    points, rec, timing = _lines("points.jsonl"), _json("records.json"), _lines("timing.jsonl")
    design, slow = _amici_design(), set((DATA / "slow.keys").read_text().splitlines())
    new, same, long, far, far_same, build = (
        [t[kind] for t in timing if kind in t]
        for kind in ("new", "same", "long", "new10000", "same10000", "build")
    )
    return {
        "design": len(design),
        "design_failed": sum(p["held"]["failed"] > 0 for p in points if p["key"] in design),
        "design_slow": len(design & slow),
        "design_converge": sum("|converge," in key for key in design),
        "marked_1779": sum(p.get("mark") == 1779 for p in points),
        "worse": len(rec["worse"]),
        "new_types": len(rec["new_types"]),
        **{
            f"{name}_rare": sum(
                int(v[side].split("/")[0]) for f, v in rec["pooled"].items() if f != "suite"
            )
            for name, side in (("default", "a"), ("held", "b"))
        },
        "median_new": statistics.median(held / default for default, held in new),
        "sum_new": sum(held for _, held in new) / sum(default for default, _ in new),
        "sum_same": sum(held for _, held in same) / sum(default for default, _ in same),
        "slow_new": sum(held > 2 * default for default, held in new),
        "timed_new": len(new),
        "slow_long": sum(held > 2 * default for default, held in long),
        "timed_long": len(long),
        "slow_far": sum(held > 2 * default for default, held in far),
        "timed_far": len(far),
        "median_far": statistics.median(held / default for default, held in far),
        "sum_far": sum(held for _, held in far) / sum(default for default, _ in far),
        "sum_far_same": sum(held for _, held in far_same)
        / sum(default for default, _ in far_same),
        "build_default": statistics.median(default for default, _ in build),
        "build_held": statistics.median(held for _, held in build),
    }


def render() -> str:
    points, rec = _lines("points.jsonl"), _json("records.json")
    corpora, refusals = _json("corpora.json"), _json("refusals.json")
    issues, items, known = _json("issues.json"), _json("items.json"), facts()
    out = [
        "# The held engine judged by D10 (#2059)",
        "",
        "Generated by `d10_judgement.py render` from the data beside it; do not edit.",
        "The items are those of the integrator contract's D10.",
        "",
        "## Verdicts",
        "",
        *_table(
            ["D10's item", "met", "evidence"],
            [[i["item"], *(i[k].format(**known) for k in ("met", "evidence"))] for i in items],
        ),
        "",
        "Where the held engine does worse than the default engine:",
        "",
        *(f"- {line.format(**known)}" for line in _json("worse.json")),
        "",
        *_points_section(points, rec),
        *_marks_section(points),
        "## The corpora",
        "",
        corpora["about"],
        "",
        *_table(
            ["leg", "compared with", "default", "held", "notes"],
            [
                [c["leg"], c["reference"], c["default"], c["held"], c["notes"]]
                for c in corpora["legs"]
            ],
        ),
        "",
        corpora["steady"],
        "",
        "## What the held engine refuses and the default engine runs",
        "",
        refusals["about"],
        "",
        *_table(
            ["model", "run", "code", "was the default engine right", "why"],
            [
                [r["model"], r["run"], f"`{r['code']}`", r["right"], r["why"]]
                for r in refusals["rows"]
            ],
        ),
        "",
        "The files left out for their size: " + ", ".join(refusals["left_out"]) + ".",
        "",
        "## What the comparison found, now fixed",
        "",
        "These were faults of the held engine alone. The records above are "
        "of the engine with the first seven fixed. The sixth and the seventh showed in no record, "
        "because no point of the suite writes a model that way. The eighth was found after the "
        "records were made. Its fix acts only where a rate has no finite value because an amount is "
        "below 0. The 62,611 held runs of `bit_identity.py` were made on the builds before and "
        "after it, and every run that finished before gives the same numbers to the last bit. All "
        "three have tests of their own now.",
        "",
        *_table(
            ["what", "what showed it", "fixed in"],
            [[f["what"], f["how"], f["fixed"]] for f in _json("found.json")],
        ),
        "",
        "## What had been raised on #2059",
        "",
        *_table(["case", "now"], [[r["case"], r["now"]] for r in _json("raised.json")]),
        "",
        "## What is left",
        "",
        "What is known to be wrong, refused or slow on the held engine, besides the points and the "
        "models listed above. A row that cites a pull request is described there, under "
        '"Left alone". Such a row names no published model, because none is known to meet it.',
        "",
        *_table(
            ["on the held engine", "on the default engine", "recorded in"],
            [[x["what"], x["default"], x["where"]] for x in _json("left.json")],
        ),
        "",
        *_timing_section(_lines("timing.jsonl")),
        "## The bugs that #1781 expected the held engine to retire",
        "",
        *_table(
            ["issue", "on the held engine", "evidence"],
            [[_issue(i["issue"]), i["status"], i["evidence"].format(**known)] for i in issues],
        ),
        "",
    ]
    return "\n".join(out)


def cmd_render(args) -> int:
    REPORT.write_text(render())
    print(f"wrote {REPORT}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser(
        "points", help="the suite's points, from two summaries and their comparison"
    )
    for name in ("--default", "--held", "--compare"):
        p.add_argument(name, required=True)
    p.set_defaults(run=cmd_points)
    r = sub.add_parser("render", help="write REPORT.md")
    r.set_defaults(run=cmd_render)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
