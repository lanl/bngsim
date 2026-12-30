"""Each point's verdict from a bngsim record and an AMICI record of the same
points and draw set (issue #2036, phase 0 of #1781).

AMICI holds each switch's branch fixed between located crossings and restarts
at the crossing, as #1781 proposes bngsim should, and both engines run on
CVODES. Run under the same atol draws and judged against the same references
(``_amici.py``), the two engines' outcome distributions split a point's
failure:

==============  =============================================================
verdict         when
==============  =============================================================
``pass``        neither engine fails on any run
``design``      bngsim fails more often than AMICI, beyond what the draws allow,
                and AMICI fails on at most ``RATE`` of its runs: a bug of
                bngsim's switch design, phase 3's target
``integrator``  both fail, in the same way, at rates the draws do not
                separate, and AMICI is right on the point's controls: a limit
                of CVODES that the contract (#1916) should state as owed
``both``        both fail, and AMICI is right on the controls, but not as one
                limit: in different ways, or at rates the draws separate; each
                engine's own failure, to read by hand
``amici``       AMICI fails more often than bngsim, beyond the draws, and
                bngsim fails on at most ``RATE`` of its runs: AMICI's own
                failure
``no_oracle``   both fail, and AMICI fails the point's controls too: AMICI is no
                second opinion here
``no_control``  both fail, and bngsim passes no other point of the row on every
                run: nothing vouches for AMICI there
``rare``        one engine fails, too seldom or on too few runs for the draws to
                say it fails more
==============  =============================================================

**Beyond the draws** is Fisher's exact test on the two records' (failed,
passed) counts, with Benjamini–Hochberg's false discovery rate at ``Q`` over
every point compared (``_draws_stats.fisher``, ``bh``). The counts are over
the first draws of the set both records ran the point on: where one record ran
a point on all of the set and the other on its first draws only, both are read
on those.

**Both fail** is any point where each engine fails on some run and the other
verdicts do not apply: a one-sided verdict needs the engine that fails less to
fail on at most ``RATE`` of its runs, so a point bngsim fails on every run and
AMICI on 412 of 480 is no bug of bngsim's alone.

**The controls** of a point are the points of the same case row that bngsim
passes on every run: those of the same grid and tolerance (another column
set), else of the same grid, else of the row. AMICI is right on them when it
fails on at most ``CONTROL_RATE`` of their runs, pooled. A ``design`` verdict
needs no controls, since AMICI's runs then pass the point's own exact
reference.

**The same way** is a failure kind both engines show on the point
(``kinds``): a wrong answer in the same column, the same CVODES flag, a row
recorded at another time. A restart that cannot take its first step is not one
kind across the engines: bngsim's is CVODES making no progress (``stall``),
AMICI's its own check that CVODES found a root again at once
(``amici:restart``). For a wrong answer the two engines' median ratios must
also lie within ``SAME_RATIO`` of each other: a shared column ten times worse
in one engine is not one limit.

A run past its budget is no shared kind either. The two budgets differ (bngsim's
``timeout`` is wall time, AMICI's ``max_time`` CPU time), and a time-out on both
says the case is slow for both, not that CVODES cannot integrate it.

The verdicts are written as data (``write``), one JSON line per point, by
family, with each engine's counts and kinds, the controls, and the q value; a
test recomputes every verdict from those lines. ``report_md`` renders the
report from them.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import _draws as D
import _draws_stats as ST

#: The false discovery rate a verdict's "beyond the draws" controls.
Q = 0.01
#: A one-sided verdict (``design``, ``amici``) needs the engine that fails less
#: to fail on at most this share of its runs.
RATE = 0.05
#: AMICI is right on a point's controls when it fails on at most this share of
#: their runs, pooled.
CONTROL_RATE = 0.01
#: Two wrong answers in one column are one limit when their median ratios lie
#: within this factor of each other.
SAME_RATIO = 10.0
#: The verdicts, in the order the report lists them.
VERDICTS = ("pass", "design", "integrator", "both", "amici", "no_oracle", "no_control", "rare")
#: Why a convergence row has no AMICI run: points of its group have none.
CONVERGE_OUT = "a convergence row whose points are left out"
#: Where the committed verdicts live: a name no ``import`` can reach, since the
#: tests put this directory on the path, and a directory ``amici`` there would
#: import as a namespace package in place of AMICI where AMICI is not installed.
OUT = D.HERE / "amici-verdicts"


# ── Failure kinds ───────────────────────────────────────────────────────────

_CVODE = {"cverr", "too_close", "conv", "too_much_work"}
_ROW = {"short_row", "late_row", "moved_row"}


def kind_of(signature: str) -> str | None:
    """The kind of failure a run's signature (``_draws_stats.signature``)
    names, so that two engines' failures of one kind meet; None for a lost run,
    which is no failure of the engine's."""
    if signature.startswith("lost:"):
        return None
    if signature.startswith("tol:"):
        return "wrong:" + signature[4:].removesuffix("@x")
    if signature == "diff":
        return "wrong:?"
    if signature in _ROW:
        return "row"
    if signature in _CVODE:
        return "cvode:" + signature
    if signature == "EXCEPTION:amici:restart":
        return "amici:restart"
    if signature == "timeout" or signature.startswith("TIMEOUT:"):
        return "budget"
    if signature == "owed_returned":
        return "owed"
    return signature


def kinds(pt: ST.Point) -> list[str]:
    """The kinds of failure a point's failing runs show, sorted."""
    return sorted({k for s in pt.sigs if (k := kind_of(s)) is not None})


def same_way(b_kinds: Iterable[str], a_kinds: Iterable[str], b_median, a_median) -> bool:
    """Whether two engines failed a point in the same way (see the module)."""
    shared = (set(b_kinds) & set(a_kinds)) - {"budget"}
    if any(not k.startswith("wrong:") for k in shared):
        return True
    if not shared:
        return False
    if b_median is None or a_median is None or b_median <= 0 or a_median <= 0:
        return True
    return max(b_median, a_median) / min(b_median, a_median) <= SAME_RATIO


def verdict(
    b: tuple[int, int],
    a: tuple[int, int],
    q: float,
    credible: bool,
    controlled: bool,
    same: bool,
) -> str:
    """The verdict from each engine's (runs, failed), the point's q value,
    whether the point has controls and AMICI is right on them, and whether the
    two fail in the same way."""
    (nb, fb), (na, fa) = b, a
    if fb == 0 and fa == 0:
        return "pass"
    rb, ra = fb / nb, fa / na
    if q < Q and min(rb, ra) <= RATE:
        return "design" if rb > ra else "amici"
    if fb and fa:
        if not controlled:
            return "no_control"
        if not credible:
            return "no_oracle"
        return "integrator" if same and q >= Q else "both"
    return "rare"


# ── Keys ────────────────────────────────────────────────────────────────────


def split_key(key: str) -> tuple[str, str, str]:
    """``(row id, grid label, rtol)`` of a point's or a convergence row's key
    (rtol "" for a convergence row)."""
    row, method = key.split("|", 1)
    parts = dict(part.split("=", 1) for part in method.split(",") if "=" in part)
    return row, parts.get("grid", ""), parts.get("rtol", "")


def controls(lines: Mapping[str, Mapping]) -> dict[str, list[str]]:
    """Each point's controls (see the module), from lines holding each key's
    bngsim counts ``b`` = [runs, failed]."""
    by_row: dict[str, list[str]] = {}
    for k in lines:
        if "|converge," not in k:
            by_row.setdefault(split_key(k)[0], []).append(k)
    out: dict[str, list[str]] = {}
    for k in lines:
        row, grid, rtol = split_key(k)
        passing = [c for c in by_row.get(row, []) if c != k and lines[c]["b"][1] == 0]
        same_grid = [c for c in passing if split_key(c)[1] == grid]
        same_rtol = [c for c in same_grid if rtol and split_key(c)[2] == rtol]
        out[k] = sorted(same_rtol or same_grid or passing)
    return out


def control_counts(lines: Mapping[str, Mapping], cs: list[str]) -> list[int]:
    """``[controls, AMICI's runs on them, AMICI's failing runs on them]``."""
    return [len(cs), sum(lines[c]["a"][0] for c in cs), sum(lines[c]["a"][1] for c in cs)]


# ── Attributing two records ─────────────────────────────────────────────────


class PairError(D.RecordError):
    """Two records that cannot be read against each other."""


def _check_pair(hb: dict, ha: dict) -> None:
    if hb.get("options", {}).get("engine"):
        raise PairError(f"the bngsim record ran on the {hb['options']['engine']} engine")
    if ha.get("options", {}).get("engine") != "amici":
        raise PairError("the AMICI record did not run on the amici engine")
    if hb.get("options", {}).get("sim") or hb.get("options", {}).get("run"):
        raise PairError(
            "the bngsim record ran with solver options; attribute reads the previous engine"
        )
    for name in ("set", "suite"):
        if hb.get(name) != ha.get(name):
            raise PairError(
                f"the records differ in their {name}: {hb.get(name)} and {ha.get(name)}"
            )
    inner = (ha.get("build", {}).get("bngsim") or {}).get("id")
    if inner is not None and inner != hb.get("build_id"):
        raise PairError(
            f"the AMICI record's bngsim (build {inner}) is not the bngsim record's ({hb.get('build_id')})"
        )


def attribute(bngsim: Path, amici: Path, cases: dict, q: float = Q) -> dict:
    """Every point both records hold, with its verdict; and what the report
    needs beside. Refuses records of another engine, set or suite, and records
    with lost runs (``record --retry-lost`` runs them again)."""
    import _amici as A

    rb, b = ST.points(Path(bngsim), cases)
    ra, a = ST.points(Path(amici), cases)
    _check_pair(rb.header, ra.header)
    b, a = common_draws(Path(bngsim), Path(amici), b, a, cases)
    lost = [k for pts in (b, a) for k, p in sorted(pts.items()) if p.lost]
    if lost:
        raise PairError(
            f"{len(lost)} points hold lost runs (the first: {lost[0]}); run record --retry-lost"
        )
    both = sorted(set(b) & set(a))
    p_rate = {k: ST.fisher(b[k].failed, b[k].passed, a[k].failed, a[k].passed) for k in both}
    q_rate = ST.bh(p_rate) if p_rate else {}
    from _cases import _flips

    lines: dict[str, dict] = {}
    for k in both:
        pb, pa = b[k], a[k]
        case = cases[pb.case]
        line = {
            "key": k,
            "b": [pb.n, pb.failed],
            "a": [pa.n, pa.failed],
        }
        if pb.known is not None:
            line["mark"] = pb.known
        if k in _flips.FLIPS:
            line["flip"] = _flips.FLIPS[k][2]
        if pb.failed or pa.failed:
            line["q"] = _sig(q_rate[k])
            line["bk"], line["ak"] = kinds(pb), kinds(pa)
            for side, pt in (("bm", pb), ("am", pa)):
                qs = pt.quantiles()
                if qs is not None:
                    line[side] = _sig(qs["median"])
        line["family"] = case.family
        lines[k] = line
    ctrl = controls(lines)
    for k, line in lines.items():
        line["ctrl"] = control_counts(lines, ctrl[k])
        line["verdict"] = verdict_of(line)
    cover = _coverage(Path(amici), A)
    cover["points_out"] = not_compared(b, a, cases, cover, A)
    pooled = ST.compare(b, a, cases, q=q)["pooled"]
    return {
        "records": {"bngsim": _head(rb.header), "amici": _head(ra.header)},
        "rule": {
            "q": q,
            "same_ratio": SAME_RATIO,
            "rate": RATE,
            "control_rate": CONTROL_RATE,
        },
        "lines": lines,
        "coverage": cover,
        "pooled": pooled,
        "only_bngsim": sorted(set(b) - set(a)),
    }


def draws_of(root: Path) -> dict[str, set[int]]:
    """The draw indices a record ran each point on (lost runs included)."""
    keys = json.loads((Path(root) / "keys.json").read_text())
    out: dict[str, set[int]] = {}
    for line in D.read_lines(Path(root)):
        for k in keys[line["keys"]]:
            out.setdefault(k, set()).add(int(line["i"]))
    return out


def _members(cases: dict) -> dict[str, list[str]]:
    """Each convergence row's key, and the keys of the points of its group."""
    out: dict[str, list[str]] = {}
    for case in cases.values():
        if not case.judge.converge:
            continue
        for row in case.rows():
            for group, pts in case.groups(case.points(row)).items():
                out[case.converge_key(group)] = [case.key(p) for p in pts]
    return out


def common_draws(bngsim: Path, amici: Path, b: dict, a: dict, cases: dict) -> tuple[dict, dict]:
    """Both records' points read over the first draws of the set both ran: a
    point one record ran on all of the set and the other on its first m draws
    is read on those m in both, and a point either ran on draws with a gap (a
    record stopped and resumed) on the draws before the first gap both share.
    A convergence row's draws are those every point of its group ran. A point
    or a row the two ran on no first draw in common is refused."""
    db, da = draws_of(bngsim), draws_of(amici)
    members = _members(cases)
    by_m: dict[int, list[str]] = {}
    for k in sorted(set(b) & set(a)):
        if b[k].converge:
            if k not in members:
                raise PairError(f"{k}: no convergence group of the suite's has this key")
            sb = set.intersection(*(db.get(x, set()) for x in members[k]))
            sa = set.intersection(*(da.get(x, set()) for x in members[k]))
        else:
            sb, sa = db[k], da[k]
        if sb == sa:
            continue
        common, m = sb & sa, 0
        while m in common:
            m += 1
        if not m:
            raise PairError(f"{k}: the records ran it on no first draw of the set in common")
        by_m.setdefault(m, []).append(k)
    b, a = dict(b), dict(a)
    for m, ks in sorted(by_m.items()):
        _, bm = ST.points(bngsim, cases, draws=(0, m))
        _, am = ST.points(amici, cases, draws=(0, m))
        for k in ks:
            if not (k in bm and k in am and bm[k].n == am[k].n == m):
                raise PairError(f"{k}: read over draws 0:{m}, the records do not hold {m} runs")
            b[k], a[k] = bm[k], am[k]
    return b, a


def not_compared(b: dict, a: dict, cases: dict, cover: Mapping, A) -> dict[str, str]:
    """Every point and convergence row of the bngsim record the AMICI record
    holds no run of, with why: for a point the AMICI record's own reasons, else
    the arm's (``point_out``); for a convergence row, that points of its group
    are left out. (Every point both records hold has a first draw in common,
    or ``common_draws`` refuses it, so a row whose points all have AMICI runs
    has one too.)"""
    out = dict(cover.get("points_out", {}))
    for k in sorted(set(b) - set(a)):
        if b[k].converge or k in out:
            continue
        case = cases[b[k].case]
        p = next((p for p in case._product() if case.key(p) == k), None)
        why = A.point_out(case, p) if p is not None else None
        out[k] = why or "not run in the AMICI record"
    for k in sorted(set(b) - set(a)):
        if b[k].converge and k not in out:
            out[k] = CONVERGE_OUT
    return out


def verdict_of(line: Mapping) -> str:
    """A line's verdict, from the fields it holds."""
    nb, fb = line["b"]
    na, fa = line["a"]
    n, runs, failed = line["ctrl"]
    controlled = n > 0
    credible = controlled and failed <= CONTROL_RATE * runs
    same = same_way(line.get("bk", ()), line.get("ak", ()), line.get("bm"), line.get("am"))
    return verdict((nb, fb), (na, fa), float(line.get("q", 1.0)), credible, controlled, same)


def _sig(x: float) -> float:
    return float(f"{x:.3g}") if math.isfinite(x) else x


def _head(h: dict) -> dict:
    b = h["build"]
    out = {
        "label": h.get("label", ""),
        "set": h["set"],
        "suite": h["suite"],
        "host": h["host"],
        "created": h.get("created"),
    }
    if b.get("engine"):
        out["build"] = {
            k: b.get(k) for k in ("engine", "amici", "amici_commit", "sundials", "arm_digest")
        }
        out["build"]["bngsim"] = b["bngsim"]["bngsim"]
        out["build"]["git_rev"] = b.get("git_rev")
    else:
        out["build"] = {k: b.get(k) for k in ("bngsim", "git_rev", "git_dirty", "core_sha256")}
    return out


def _coverage(root: Path, A) -> dict:
    path = root / A.COVERAGE
    return json.loads(path.read_text()) if path.exists() else {"cases": {}, "points_out": {}}


# ── Writing and reading the committed data ──────────────────────────────────


def write(result: dict, out: Path = OUT) -> list[Path]:
    """The verdicts as data under ``out``: ``records.json`` (the two records,
    the rule, the pooled rare failures), ``coverage.json``, one
    ``verdicts/<family>.jsonl`` per family, and ``REPORT.md``."""
    out = Path(out)
    (out / "verdicts").mkdir(parents=True, exist_ok=True)
    for f in (out / "verdicts").glob("*.jsonl"):
        f.unlink()
    written = []
    by_family: dict[str, list[dict]] = {}
    for k in sorted(result["lines"]):
        line = dict(result["lines"][k])
        by_family.setdefault(line.pop("family"), []).append(line)
    for fam, ls in sorted(by_family.items()):
        path = out / "verdicts" / f"{fam}.jsonl"
        path.write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in ls))
        written.append(path)
    meta = {k: result[k] for k in ("records", "rule", "pooled", "only_bngsim")}
    (out / "records.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    (out / "coverage.json").write_text(
        json.dumps(result["coverage"], indent=1, sort_keys=True) + "\n"
    )
    written += [out / "records.json", out / "coverage.json"]
    (out / "REPORT.md").write_text(report_md(read(out)))
    written.append(out / "REPORT.md")
    return written


def read(out: Path = OUT) -> dict:
    """The committed data, as ``report_md`` reads it: ``lines`` by key (each
    with its ``family``), and ``records``, ``rule``, ``pooled``,
    ``only_bngsim`` and ``coverage``."""
    out = Path(out)
    meta = json.loads((out / "records.json").read_text())
    lines = {}
    for path in sorted((out / "verdicts").glob("*.jsonl")):
        for text in path.read_text().splitlines():
            line = json.loads(text)
            line["family"] = path.stem
            lines[line["key"]] = line
    return {**meta, "lines": lines, "coverage": json.loads((out / "coverage.json").read_text())}


# ── The report ──────────────────────────────────────────────────────────────


def _table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return out


def _counts(lines: Iterable[Mapping]) -> Counter:
    return Counter(x["verdict"] for x in lines)


def report_md(data: Mapping) -> str:
    """The report, from the committed data alone."""
    lines = list(data["lines"].values())
    recs = data["records"]
    bn, am = recs["bngsim"], recs["amici"]
    draws = Counter(x["a"][0] for x in lines)
    out = [
        "# AMICI on the discontinuity suite (#2036)",
        "",
        "Generated by `discontinuity_amici.py attribute` from two draw records; do not edit.",
        'The README\'s "AMICI on the suite" says how each verdict is decided and what the probes showed.',
        "",
        f"- bngsim: {bn['build'].get('bngsim')} at {bn['build'].get('git_rev')} ({bn['label']})",
        f"- AMICI: {am['build'].get('amici')} at {am['build'].get('amici_commit')}, SUNDIALS "
        f"{am['build'].get('sundials')}, the arm at {am['build'].get('arm_digest')} ({am['label']})",
        f"- draw set {bn['set']['name']} ({bn['set']['n']} draws); each point read over the "
        "draws both records ran: "
        + ", ".join(f"{n} on {c}" for n, c in sorted(draws.items(), reverse=True))
        + f"; suite {bn['suite']}; {bn['host']['cpu']}",
        f"- q = {data['rule']['q']}; a one-sided verdict needs the engine that fails less to "
        f"fail on at most {data['rule']['rate']:g} of its runs; AMICI is right on the controls "
        f"where it fails on at most {data['rule']['control_rate']:g} of their runs; same way "
        f"within {data['rule']['same_ratio']:g}x",
        "",
        "## Verdicts",
        "",
    ]
    groups = {
        "marks": [x for x in lines if "mark" in x],
        "flips": [x for x in lines if "flip" in x],
        "other points": [
            x
            for x in lines
            if "mark" not in x and "flip" not in x and "|converge," not in x["key"]
        ],
        "convergence rows": [x for x in lines if "|converge," in x["key"] and "mark" not in x],
    }
    rows = []
    for name, ls in [*groups.items(), ("all", lines)]:
        c = _counts(ls)
        rows.append([name, len(ls), *(c.get(v, 0) for v in VERDICTS)])
    out += _table(["", "points", *VERDICTS], rows)
    out += ["", "## Marks by issue", ""]
    by_issue: dict[int, list[dict]] = {}
    for x in groups["marks"]:
        by_issue.setdefault(int(x["mark"]), []).append(x)
    rows = []
    for issue, ls in sorted(by_issue.items()):
        c = _counts(ls)
        rows.append([f"#{issue}", len(ls), *(c.get(v, 0) for v in VERDICTS)])
    out += _table(["issue", "marks", *VERDICTS], rows)
    out += ["", "## Flips by kind", ""]
    by_kind: dict[str, list[dict]] = {}
    for x in groups["flips"]:
        by_kind.setdefault(str(x["flip"]), []).append(x)
    rows = []
    for kind, ls in sorted(by_kind.items()):
        c = _counts(ls)
        rows.append([kind, len(ls), *(c.get(v, 0) for v in VERDICTS)])
    out += _table(["kind", "flips", *VERDICTS], rows)
    out += ["", "## By family", ""]
    by_fam: dict[str, list[dict]] = {}
    for x in lines:
        by_fam.setdefault(x["family"], []).append(x)
    rows = []
    for fam, ls in sorted(by_fam.items()):
        c = _counts(ls)
        rows.append([fam, len(ls), *(c.get(v, 0) for v in VERDICTS)])
    out += _table(["family", "points", *VERDICTS], rows)
    out += [
        "",
        "## Where AMICI fails",
        "",
        "Points whose verdict is `amici`, `no_oracle` or `no_control`, by case and AMICI's failure kinds.",
        "",
    ]
    where: dict[tuple[str, str], list[dict]] = {}
    for x in lines:
        if x["verdict"] in ("amici", "no_oracle", "no_control"):
            case = x["key"].split("|", 1)[0].split("[", 1)[0]
            where.setdefault((case, ", ".join(x.get("ak", []))), []).append(x)
    rows = []
    for (case, ks), ls in sorted(where.items()):
        c = _counts(ls)
        rows.append(
            [case, ks, len(ls), c.get("amici", 0), c.get("no_oracle", 0), c.get("no_control", 0)]
        )
    out += _table(["case", "AMICI's kinds", "points", "amici", "no_oracle", "no_control"], rows)
    out += [
        "",
        "## Integrator limits",
        "",
        "Points both engines fail in the same way where AMICI is right on the controls.",
        "",
    ]
    rows = []
    for x in sorted(lines, key=lambda y: y["key"]):
        if x["verdict"] == "integrator":
            rows.append(
                [
                    f"`{x['key']}`",
                    f"#{x['mark']}" if "mark" in x else x.get("flip", ""),
                    f"{x['b'][1]}/{x['b'][0]}",
                    f"{x['a'][1]}/{x['a'][0]}",
                    ", ".join(sorted(set(x.get("bk", [])) & set(x.get("ak", [])))),
                    x.get("bm", ""),
                    x.get("am", ""),
                ]
            )
    out += (
        _table(
            [
                "point",
                "mark or flip",
                "bngsim failed",
                "AMICI failed",
                "shared kinds",
                "bngsim median",
                "AMICI median",
            ],
            rows,
        )
        if rows
        else ["None."]
    )
    out += ["", "## Pooled rare failures (bngsim as A, AMICI as B)", ""]
    rows = [
        [fam, s["points"], s["a"], s["b"], f"{s['p']:.3g}", s["changed"]]
        for fam, s in sorted(data["pooled"].items())
    ]
    out += _table(
        ["family", "points", "bngsim failed/runs", "AMICI failed/runs", "p", "changed"], rows
    )
    cover = data["coverage"]
    out += ["", "## What AMICI was not given", ""]
    rows = [[name, c["why"]] for name, c in sorted(cover["cases"].items()) if not c["in"]]
    out += _table(["case", "why"], rows) if rows else ["Every case was given."]
    why = Counter(
        w if not w.startswith("case out:") else "its case is out"
        for w in cover["points_out"].values()
    )
    out += ["", *_table(["left out", "why"], [[n, w] for w, n in sorted(why.items())])]
    if data.get("only_bngsim"):
        out += ["", f"{len(data['only_bngsim'])} points of the bngsim record have no AMICI run."]
    return "\n".join(out) + "\n"
