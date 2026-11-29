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
``design``      bngsim fails more often than AMICI, beyond what the draws allow:
                a bug of bngsim's switch design, phase 3's target
``integrator``  both fail, at rates the draws do not separate, in the same way,
                and AMICI is right on the point's controls: a limit of CVODES
                that the contract (#1916) should state as owed
``both``        both fail, at rates the draws do not separate, in different
                ways, and AMICI is right on the controls: each engine's own
                failure, to read by hand
``amici``       AMICI fails more often than bngsim, beyond the draws: AMICI's
                own failure
``no_oracle``   both fail, at rates the draws do not separate, and AMICI fails
                the point's controls too: AMICI is no second opinion here
``rare``        one engine fails, too seldom or on too few runs for the draws to
                say it fails more
==============  =============================================================

**Beyond the draws** is Fisher's exact test on the two records' (failed,
passed) counts, with Benjamini–Hochberg's false discovery rate at ``Q`` over
every point compared (``_draws_stats.fisher``, ``bh``).

**The controls** of a point are the points of the same case row and grid,
another tolerance or column set, that bngsim passes on every run; where that
grid has none, the row's on any grid. AMICI is right on them when it passes
every one on every run. A point whose row has no control is judged as one AMICI
is not right on: nothing vouches for it there. A ``design`` verdict needs no
controls, since AMICI's runs then pass the point's own exact reference more
often than bngsim's.

**The same way** is a failure kind both engines show on the point
(``kinds``): a wrong answer in the same column, a solver failure (CVODES gave
out, or a restart could not take its first step), a run past its budget, a row
recorded at another time. For a wrong answer the two engines' median ratios
must also lie within ``SAME_RATIO`` of each other: a shared column ten times
worse in one engine is not one limit.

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
#: Two wrong answers in one column are one limit when their median ratios lie
#: within this factor of each other.
SAME_RATIO = 10.0
#: The verdicts, in the order the report lists them.
VERDICTS = ("pass", "design", "integrator", "both", "amici", "no_oracle", "rare")
#: Where the committed verdicts live.
OUT = D.HERE / "amici"


# ── Failure kinds ───────────────────────────────────────────────────────────

_SOLVER = {"cverr", "too_close", "conv", "too_much_work", "stall"}
_ROW = {"short_row", "late_row", "moved_row"}


def kind_of(signature: str) -> str | None:
    """The coarse kind of failure a run's signature (``_draws_stats.signature``)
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
    if signature in _SOLVER or signature.startswith("EXCEPTION:"):
        return "solver"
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
    shared = set(b_kinds) & set(a_kinds)
    if any(not k.startswith("wrong:") for k in shared):
        return True
    if not shared:
        return False
    if b_median is None or a_median is None or b_median <= 0 or a_median <= 0:
        return True
    return max(b_median, a_median) / min(b_median, a_median) <= SAME_RATIO


def verdict(b: tuple[int, int], a: tuple[int, int], q: float, credible: bool, same: bool) -> str:
    """The verdict from each engine's (runs, failed), the point's q value,
    whether AMICI is right on its controls, and whether the two fail in the
    same way."""
    (nb, fb), (na, fa) = b, a
    if fb == 0 and fa == 0:
        return "pass"
    if q < Q:
        return "design" if fb / nb > fa / na else "amici"
    if fb and fa:
        if not credible:
            return "no_oracle"
        return "integrator" if same else "both"
    return "rare"


# ── Keys ────────────────────────────────────────────────────────────────────


def split_key(key: str) -> tuple[str, str]:
    """``(row id, grid label)`` of a point's or a convergence row's key."""
    row, method = key.split("|", 1)
    grid = next((part[5:] for part in method.split(",") if part.startswith("grid=")), "")
    return row, grid


def controls(lines: Mapping[str, Mapping]) -> dict[str, list[str]]:
    """Each point's controls (see the module), from lines holding each key's
    bngsim counts ``b`` = [runs, failed]."""
    by_row: dict[str, list[str]] = {}
    for k in lines:
        if "|converge," not in k:
            by_row.setdefault(split_key(k)[0], []).append(k)
    out: dict[str, list[str]] = {}
    for k in lines:
        row, grid = split_key(k)
        passing = [c for c in by_row.get(row, []) if c != k and lines[c]["b"][1] == 0]
        same_grid = [c for c in passing if split_key(c)[1] == grid]
        out[k] = sorted(same_grid or passing)
    return out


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
            "the bngsim record ran with solver options; attribute reads the default engine"
        )
    for name in ("set", "suite"):
        if hb.get(name) != ha.get(name):
            raise PairError(
                f"the records differ in their {name}: {hb.get(name)} and {ha.get(name)}"
            )


def attribute(bngsim: Path, amici: Path, cases: dict, q: float = Q) -> dict:
    """Every point both records hold, with its verdict; and what the report
    needs beside. Refuses records of another engine, set or suite, and records
    with lost runs (``record --retry-lost`` runs them again)."""
    import _amici as A

    rb, b = ST.points(Path(bngsim), cases)
    ra, a = ST.points(Path(amici), cases)
    _check_pair(rb.header, ra.header)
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
        if k in _flips.ALL:
            line["flip"] = _flips.ALL[k][1]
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
        cs = ctrl[k]
        line["ctrl"] = [len(cs), sum(1 for c in cs if lines[c]["a"][1])]
        line["verdict"] = verdict_of(line)
    cover = _coverage(Path(amici), A)
    pooled = ST.compare(b, a, cases, q=q)["pooled"]
    return {
        "records": {"bngsim": _head(rb.header), "amici": _head(ra.header)},
        "rule": {"q": q, "same_ratio": SAME_RATIO},
        "lines": lines,
        "coverage": cover,
        "pooled": pooled,
        "only_bngsim": sorted(set(b) - set(a)),
    }


def verdict_of(line: Mapping) -> str:
    """A line's verdict, from the fields it holds."""
    nb, fb = line["b"]
    na, fa = line["a"]
    credible = line["ctrl"][0] > 0 and line["ctrl"][1] == 0
    same = same_way(line.get("bk", ()), line.get("ak", ()), line.get("bm"), line.get("am"))
    return verdict((nb, fb), (na, fa), float(line.get("q", 1.0)), credible, same)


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
        f"- draw set {bn['set']['name']} ({bn['set']['n']} draws; runs per point: "
        + ", ".join(f"{n} on {c}" for n, c in sorted(draws.items(), reverse=True))
        + f"); suite {bn['suite']}; {bn['host']['cpu']}",
        f"- q = {data['rule']['q']}, same way within {data['rule']['same_ratio']:g}x",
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
        "Points whose verdict is `amici` or `no_oracle`, by case and AMICI's failure kinds.",
        "",
    ]
    where: dict[tuple[str, str], list[dict]] = {}
    for x in lines:
        if x["verdict"] in ("amici", "no_oracle"):
            case = x["key"].split("|", 1)[0].split("[", 1)[0]
            where.setdefault((case, ", ".join(x.get("ak", []))), []).append(x)
    rows = []
    for (case, ks), ls in sorted(where.items()):
        c = _counts(ls)
        rows.append([case, ks, len(ls), c.get("amici", 0), c.get("no_oracle", 0)])
    out += _table(["case", "AMICI's kinds", "points", "amici", "no_oracle"], rows)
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
    out += ["", *_table(["points left out", "why"], [[n, w] for w, n in sorted(why.items())])]
    if data.get("only_bngsim"):
        out += ["", f"{len(data['only_bngsim'])} points of the bngsim record have no AMICI run."]
    return "\n".join(out) + "\n"
