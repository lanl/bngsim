"""Reading a draw record (issue #2002): each point's distribution over its
draws, the convergence rows over the points the sweep keeps, and the comparison
of two records.

**A point's distribution.** For each point key (the nightly's ``model_id|method``):
how many draws ran it, how many passed, its outcomes, its failure types
((outcome, subclass) pairs), the signatures of its failing runs' notes (what
kind of failure each was, with one note each), and the quantiles of its ratio,
the larger of its species' and columns' errors over their tolerances, over the
runs judged by it: min, median, 99th percentile and max, raw and as a fraction
of the case's allowance.

**Re-judging.** A run whose outcome came from its ratio is judged again at the
case's current ``k_state`` and ``k_sens`` when those differ from the record's,
so a change of k needs no new draws. A change of the judge's ``peak`` changes
the ratios themselves, and needs them.

**Convergence rows** are recomputed draw by draw from the stored ratios, over
the groups of the points the sweep keeps (``Case.groups(case.points())``), by
the rule ``_sweep.converge_row`` applies, with the same rounded ratios. A row
whose points a draw did not all run is not judged at that draw.

**Comparing two records.** Per point, and per convergence row, held by both:

* **a changed failure rate**: Fisher's exact test, two-sided, on the two
  records' (failed, passed) counts, with Benjamini–Hochberg's false discovery
  rate over every point compared, at ``q`` (0.01 by default). At 480 draws a
  side, a point that never failed must fail on at least 8 of the other's for
  p < 0.01 on its own, and more once the rate is controlled over thousands of
  points;
* points that **now always pass**, or **now always fail**;
* **new failure types**: an (outcome, subclass) or a note's signature that one
  record shows at a point and the other never does, whatever its count. One
  failing run in 480 passes no test, but a new kind of failure is a change of
  kind;
* **the pooled rate of rare failures**, per family and for the suite: the
  failing runs over every point that failed on under 5% of either record's
  runs, by a binomial test conditional on their total. A rare flip moving from
  1 run in 250 to 1 in 100 shows here, where no point alone can show it;
* **a shifted ratio**: Mann–Whitney's test on the runs' log ratios, at the same
  false discovery rate, where the median or the 99th percentile also moved by
  2 times or more; and the points whose largest ratio now reaches half the
  allowance where it did not before.

No statistics library is needed: the tests are written out here, and a test
holds them to scipy's where scipy is installed.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import _draws as D
import numpy as np

#: The false discovery rate a comparison controls by default.
Q = 0.01
#: A point "rare" in the pooled test fails on under this share of its runs.
RARE = 0.05
#: A shift in a ratio's median or 99th percentile this many times or more.
SHIFT = 2.0
#: Each side needs this many judged runs for a shift test.
MIN_SHIFT_RUNS = 10
#: A tail "reaches the allowance" at this fraction of it (the near-miss rule).
NEAR = 0.5


# ── Reading ─────────────────────────────────────────────────────────────────


@dataclass
class Record:
    root: Path
    header: dict
    #: Lines whose build or suite is not the header's (an edit while it ran).
    foreign: list[tuple[str, int]]


def header_of(root: Path) -> dict:
    return json.loads((Path(root) / "record.json").read_text())


# ── Signatures ──────────────────────────────────────────────────────────────

_MOVED = re.compile(r"the row asked for at t=(\S+) came back at t=(\S+?)[ ,)]")
_WORST = re.compile(r"worst (\S+) at t=\S+?( \(at a crossing\))?:")


def signature(outcome: str, subclass: str | None, note: str) -> str:
    """What kind of failure a run's note describes, in a few words."""
    if outcome == "PASS":
        return subclass if subclass and subclass.startswith("refused:") else "pass"
    if subclass in ("job", "dead", "memory"):
        return f"lost:{subclass}"
    m = _MOVED.search(note)
    if m and "grid:" in note:
        try:
            return "short_row" if float(m.group(2)) < float(m.group(1)) else "late_row"
        except ValueError:
            return "moved_row"
    for flag, name in (
        ("CV_ERR_FAILURE", "cverr"),
        ("CV_TOO_CLOSE", "too_close"),
        ("CV_CONV_FAILURE", "conv"),
        ("CV_TOO_MUCH_WORK", "too_much_work"),
    ):
        if flag in note:
            return name
    if "no progress" in note:
        return "stall"
    if outcome == "TIMEOUT":
        return "timeout"
    if outcome == "DIFF":
        if "was expected" in note and "returned where" in note:
            return "owed_returned"
        w = _WORST.search(note)
        if w:
            return f"tol:{w.group(1)}" + ("@x" if w.group(2) else "")
        return "diff"
    return f"{outcome}:{subclass}"


# ── A point's distribution ──────────────────────────────────────────────────


@dataclass
class Point:
    key: str
    case: str
    n: int = 0
    passed: int = 0
    outcomes: Counter = field(default_factory=Counter)
    types: Counter = field(default_factory=Counter)  # failing (outcome, subclass)
    sigs: Counter = field(default_factory=Counter)  # failing runs' signatures
    example: dict = field(default_factory=dict)  # a note per signature
    ratios: list[float] = field(default_factory=list)  # judged runs, in draw order
    fracs: list[float] = field(default_factory=list)  # the same, over the allowance
    k: float = 0.0  # max(k_state, k_sens), the near-miss rule's k
    lost: int = 0  # runs a job lost (TIMEOUT job, EXCEPTION dead or memory)
    known: int | None = None
    converge: bool = False

    @property
    def failed(self) -> int:
        return self.n - self.passed

    def quantiles(self, frac: bool = False) -> dict | None:
        xs = np.asarray(self.fracs if frac else self.ratios, float)
        if not len(xs):
            return None
        return {
            "min": float(xs.min()),
            "median": float(np.median(xs)),
            "p99": float(np.quantile(xs, 0.99)),
            "max": float(xs.max()),
        }

    def to_json(self) -> dict:
        return {
            "n": self.n,
            "passed": self.passed,
            "outcomes": dict(self.outcomes),
            "types": {f"{o}/{s}": c for (o, s), c in self.types.items()},
            "signatures": {s: [c, self.example.get(s, "")] for s, c in self.sigs.items()},
            "ratio": self.quantiles(),
            "of_allowance": self.quantiles(frac=True),
            "known": self.known,
        }


def _judge_of(case, header: dict) -> tuple[float, float, bool]:
    """(k_state, k_sens, rejudge): the case's current k, and whether it
    differs from the record's."""
    was = header.get("judges", {}).get(case.name)
    k_state, k_sens = float(case.judge.k_state), float(case.judge.k_sens)
    if was is None:
        return k_state, k_sens, False
    if was.get("peak") != case.judge.peak:
        raise D.RecordError(
            f"{case.name}'s judge reads its peak over {case.judge.peak!r} now and "
            f"{was.get('peak')!r} in the record: its ratios need new draws"
        )
    rejudge = (k_state, k_sens) != (was["k_state"], was["k_sens"])
    if rejudge and getattr(case.reference, "kind", "") == "none":
        raise D.RecordError(
            f"{case.name}'s k changed, and its invariants' ratios are not in the record: "
            "it needs new draws"
        )
    return k_state, k_sens, rejudge


def _outcome(o, sr, cr, judged, k_state, k_sens, rejudge) -> str:
    if not (rejudge and judged):
        return o
    bad = sr > k_state or (cr is not None and cr > k_sens)
    if not math.isfinite(sr) or (cr is not None and not math.isfinite(cr)):
        bad = True
    return "DIFF" if bad else "PASS"


def points(
    root: Path,
    cases: dict,
    draws: tuple[int, int] | None = None,
    kept: dict | None = None,
    allow_foreign: bool = False,
) -> tuple[Record, dict[str, Point]]:
    """Every point a record holds, and the convergence row of every group of
    kept points it holds whole, keyed as the nightly's verdicts. ``draws``
    (A, B) reads draw indices A <= i < B only. ``kept`` (case name to its set
    of kept keys) stands in for each case's own ``points()`` when the
    convergence groups are formed: the flip table being regenerated, say.

    A record with lines from another build or version of the suite than its
    header's is refused, unless ``allow_foreign`` (``status`` reads it to say
    so). A draw a resumed record ran twice counts once, its first run; a lost
    draw run again counts as its run."""
    import _judge as J

    root = Path(root)
    head = header_of(root)
    keys_by_id = json.loads((root / "keys.json").read_text())
    n_set = int(head["set"]["n"])
    out: dict[str, Point] = {}
    seen: dict[str, bytearray] = {}
    #: draw -> ratio, for the points a convergence row may read.
    ratio_at: dict[str, dict[int, float | None]] = {}
    judges: dict[str, tuple[float, float, bool]] = {}
    foreign: list[tuple[str, int]] = []
    lost_lines: list[dict] = []

    def take(line: dict, case) -> None:
        i = int(line["i"])
        if case.name not in judges:
            judges[case.name] = _judge_of(case, head)
        k_state, k_sens, rejudge = judges[case.name]
        for j, key in enumerate(keys_by_id[line["keys"]]):
            mask = seen.setdefault(key, bytearray(n_set))
            if mask[i]:
                continue
            mask[i] = 1
            pt = out.get(key)
            if pt is None:
                pt = out[key] = Point(key, case.name, k=max(k_state, k_sens))
                pt.known = case.known[key].issue if key in case.known else None
            sr, cr, judged = line["sr"][j], line["cr"][j], line["j"][j] == "1"
            sub = line["sub"].get(str(j))
            o = _outcome(D.OUTCOME[line["o"][j]], sr, cr, judged, k_state, k_sens, rejudge)
            pt.n += 1
            pt.outcomes[o] += 1
            if sub in D.LOST:
                pt.lost += 1
            if o == "PASS":
                pt.passed += 1
            else:
                note = line["n"].get(str(j), "")
                pt.types[(o, sub)] += 1
                sg = signature(o, sub, note)
                pt.sigs[sg] += 1
                pt.example.setdefault(sg, note)
            if judged and sr is not None:
                pt.ratios.append(max(sr, cr or 0.0))
                pt.fracs.append(max(sr / k_state, (cr or 0.0) / k_sens))
            if case.judge.converge:
                ratio = max(sr, cr or 0.0) if o in ("PASS", "DIFF") and sr is not None else None
                ratio_at.setdefault(key, {})[i] = ratio

    for line in D.read_lines(root):
        i = int(line["i"])
        if draws is not None and not (draws[0] <= i < draws[1]):
            continue
        case = cases.get(line["case"])
        if case is None:
            continue
        if line.get("build_id") != head["build_id"] or line.get("suite") != head["suite"]:
            foreign.append((line["row"], i))
        if line.get("lost"):
            lost_lines.append(line)  # read last: a run of the same draw takes its place
            continue
        take(line, case)
    for line in lost_lines:
        take(line, cases[line["case"]])
    if foreign and not allow_foreign:
        raise D.RecordError(
            f"{root}: {len(foreign)} lines come from another build or version of the suite than "
            f"its header's (the first: {foreign[0][0]}, draw {foreign[0][1]}): it was changed while "
            "its draws ran. Make a new record."
        )
    for case in cases.values():
        if not case.judge.converge:
            continue
        keep = None if kept is None else kept.get(case.name)
        for row in case.rows():
            pts = (
                case.points(row)
                if keep is None
                else [p for p in case._product(row) if case.key(p) in keep]
            )
            for key, res in converge_outcomes(case, case.groups(pts), ratio_at, J).items():
                if not res:
                    continue
                pt = out[key] = Point(key, case.name, converge=True)
                pt.known = case.known[key].issue if key in case.known else None
                for o in res.values():
                    pt.n += 1
                    pt.outcomes[o] += 1
                    if o == "PASS":
                        pt.passed += 1
                    else:
                        pt.types[(o, None)] += 1
                        pt.sigs[f"converge:{o}"] += 1
    return Record(root, head, foreign), out


def converge_outcomes(case, groups, ratio_at, J) -> dict[str, dict[int, str]]:
    """Each group's convergence outcome at every draw that ran all of it."""
    out: dict[str, dict[int, str]] = {}
    for group, pts in groups.items():
        key = case.converge_key(group)
        keys = [case.key(p) for p in pts]
        draws = set.intersection(*(set(ratio_at.get(k, {})) for k in keys)) if keys else set()
        res = {}
        for i in sorted(draws):
            c = J.converge([(p.rtol, ratio_at[case.key(p)][i]) for p in pts])
            res[i] = c.outcome
        out[key] = res
    return out


def summary(root: Path, cases: dict, draws: tuple[int, int] | None = None) -> dict:
    rec, pts = points(root, cases, draws)
    return {
        "header": {
            k: rec.header[k] for k in ("label", "set", "build", "suite", "options", "host")
        },
        "foreign_lines": len(rec.foreign),
        "points": {k: p.to_json() for k, p in sorted(pts.items())},
    }


# ── Tests ───────────────────────────────────────────────────────────────────


def _lchoose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Fisher's exact test, two-sided, on [[a, b], [c, d]]: the probability,
    under the hypergeometric law with these margins, of a table as or less
    likely than this one (scipy's rule, to a relative 1e-7)."""
    n1, n2, m = a + b, c + d, a + c
    lo, hi = max(0, m - n2), min(m, n1)
    if hi == lo:
        return 1.0
    denom = _lchoose(n1 + n2, m)
    logp = {x: _lchoose(n1, x) + _lchoose(n2, m - x) - denom for x in range(lo, hi + 1)}
    cut = logp[a] + math.log1p(1e-7)
    return min(1.0, sum(math.exp(v) for v in logp.values() if v <= cut))


def binom_two_sided(k: int, n: int, p: float) -> float:
    """The two-sided binomial test of k successes in n at rate p (scipy's
    rule: the summed probability of outcomes no likelier than k)."""
    if n == 0:
        return 1.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0

    def lp(x):
        return _lchoose(n, x) + x * math.log(p) + (n - x) * math.log1p(-p)

    cut = lp(k) + math.log1p(1e-7)
    return min(1.0, sum(math.exp(v) for x in range(n + 1) if (v := lp(x)) <= cut))


def mann_whitney(x, y) -> float:
    """Mann–Whitney's U test, two-sided, by the normal approximation with
    the tie correction and a continuity correction (scipy's asymptotic
    method)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 1.0
    allv = np.concatenate([x, y])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    ties = 0.0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        ties += t**3 - t
        i = j + 1
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    return min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2)))


def bh(ps: dict) -> dict:
    """Benjamini–Hochberg's adjusted p values (q values), by key."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 1.0
    for rank in range(m, 0, -1):
        k, p = items[rank - 1]
        run = min(run, p * m / rank)
        out[k] = run
    return out


# ── Comparing two records ───────────────────────────────────────────────────


def family_of(key: str, cases: dict) -> str:
    case = cases.get(key.split("|", 1)[0].split("[", 1)[0])
    return case.family if case is not None else "?"


def compare(a: dict[str, Point], b: dict[str, Point], cases: dict, q: float = Q) -> dict:
    """Two records' points compared (see the module's docstring)."""
    both = sorted(set(a) & set(b))
    rate_p = {k: fisher(a[k].failed, a[k].passed, b[k].failed, b[k].passed) for k in both}
    rate_q = bh(rate_p)
    out: dict = {
        "q": q,
        "compared": len(both),
        "only_a": sorted(set(a) - set(b)),
        "only_b": sorted(set(b) - set(a)),
        "rate_changed": [],
        "now_always_pass": [],
        "now_always_fail": [],
        "new_types": [],
        "gone_types": [],
        "ratio_shift": [],
        "tail_reaches": [],
        "pooled": {},
    }
    for k in both:
        pa, pb = a[k], b[k]
        row = {
            "key": k,
            "a": f"{pa.failed}/{pa.n}",
            "b": f"{pb.failed}/{pb.n}",
            "p": rate_p[k],
            "q": rate_q[k],
        }
        if rate_q[k] < q:
            row["direction"] = "worse" if pb.failed / pb.n > pa.failed / pa.n else "better"
            out["rate_changed"].append(row)
        if pb.failed == 0 and pa.failed > 0:
            out["now_always_pass"].append(row)
        if pb.passed == 0 and pa.passed > 0:
            out["now_always_fail"].append(row)
        for x, y, name in ((pa, pb, "new_types"), (pb, pa, "gone_types")):
            kinds = {f"{o}/{s}" for o, s in y.types} | set(y.sigs)
            old = {f"{o}/{s}" for o, s in x.types} | set(x.sigs)
            fresh = sorted(kinds - old)
            if fresh:
                out[name].append({**row, "types": fresh})
        stable = not pa.converge and pa.passed == pa.n and pb.passed == pb.n
        if stable and pb.fracs and max(pb.fracs) >= NEAR > max(pa.fracs or [0.0]):
            out["tail_reaches"].append({**row, "max_of_allowance": max(pb.fracs)})
    shift_p = {
        k: mann_whitney(
            np.log10(np.maximum(a[k].ratios, 1e-300)), np.log10(np.maximum(b[k].ratios, 1e-300))
        )
        for k in both
        if len(a[k].ratios) >= MIN_SHIFT_RUNS and len(b[k].ratios) >= MIN_SHIFT_RUNS
    }
    shift_q = bh(shift_p) if shift_p else {}
    for k, qv in shift_q.items():
        qa, qb = a[k].quantiles(), b[k].quantiles()
        folds = {
            s: (qb[s] / qa[s]) if qa[s] > 0 else (math.inf if qb[s] > 0 else 1.0)
            for s in ("median", "p99")
        }
        if qv < q and any(f >= SHIFT or f <= 1 / SHIFT for f in folds.values()):
            out["ratio_shift"].append(
                {
                    "key": k,
                    "q": qv,
                    "median": [qa["median"], qb["median"]],
                    "p99": [qa["p99"], qb["p99"]],
                }
            )
    pooled: dict[str, list[int]] = {}
    for k in both:
        pa, pb = a[k], b[k]
        if pa.converge or pa.failed > RARE * pa.n or pb.failed > RARE * pb.n:
            continue
        for fam in (family_of(k, cases), "suite"):
            s = pooled.setdefault(fam, [0, 0, 0, 0, 0])
            s[0] += pa.failed
            s[1] += pa.n
            s[2] += pb.failed
            s[3] += pb.n
            s[4] += 1
    for fam, (fa, na, fb, nb, npts) in sorted(pooled.items()):
        t = fa + fb
        p = binom_two_sided(fb, t, nb / (na + nb)) if t else 1.0
        out["pooled"][fam] = {
            "points": npts,
            "a": f"{fa}/{na}",
            "b": f"{fb}/{nb}",
            "p": p,
            "changed": p < q,
        }
    return out


def report_md(cmp: dict, a_label: str, b_label: str) -> str:
    """The comparison as Markdown."""
    lines = [
        f"# Draw records compared: A = {a_label}, B = {b_label}",
        "",
        f"{cmp['compared']} points and convergence rows in both; false discovery rate q = {cmp['q']}.",
        f"Only in A: {len(cmp['only_a'])}. Only in B: {len(cmp['only_b'])}.",
        "",
    ]

    def table(title, rows, cols):
        lines.append(f"## {title} ({len(rows)})")
        lines.append("")
        if not rows:
            lines.append("None.")
            lines.append("")
            return
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        for r in rows:
            lines.append("| " + " | ".join(_cell(r.get(c)) for c in cols) + " |")
        lines.append("")

    table(
        "Failure rate changed beyond the draws",
        cmp["rate_changed"],
        ["key", "a", "b", "q", "direction"],
    )
    table("Now always pass", cmp["now_always_pass"], ["key", "a", "b", "q"])
    table("Now always fail", cmp["now_always_fail"], ["key", "a", "b", "q"])
    table("Failure types new in B", cmp["new_types"], ["key", "a", "b", "q", "types"])
    table("Failure types gone in B", cmp["gone_types"], ["key", "a", "b", "q", "types"])
    table("Ratio shifted", cmp["ratio_shift"], ["key", "q", "median", "p99"])
    table(
        "Tail now reaches half the allowance",
        cmp["tail_reaches"],
        ["key", "a", "b", "max_of_allowance"],
    )
    lines.append("## Pooled rare failures")
    lines.append("")
    lines.append("| family | points | A failed/runs | B failed/runs | p | changed |")
    lines.append("|---|---|---|---|---|---|")
    for fam, s in cmp["pooled"].items():
        lines.append(
            f"| {fam} | {s['points']} | {s['a']} | {s['b']} | {s['p']:.3g} | {s['changed']} |"
        )
    return "\n".join(lines) + "\n"


def _cell(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, list):
        return ", ".join(_cell(x) for x in v)
    return "" if v is None else str(v).replace("|", "\\|")
