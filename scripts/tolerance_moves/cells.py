"""Draft each tolerance-table row's 'pinned by' cell from exported results (#2072).

    python scripts/tolerance_moves/cells.py RESULTS.json [MORE.json ...] [--key k,k] [--json OUT]
    python scripts/tolerance_moves/cells.py RESULTS.json [MORE.json ...] --summary

Results files are read in order; a later one replaces an earlier one's results
for the test files it covers (a run of the newer tests on a later commit).
Prints each key's verdict and draft cell, or writes {key: cell} to OUT. A cell
is a draft: a constant that moves with another, or that cannot take a value,
needs a sentence the data cannot write. --summary prints the counts the page's
summary gives: pinned, both ways, near (a value within a factor of 10 of the
shipped one, on its side of 0, fails a test) and far, reached only and none.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

EPS = 2.220446049250313e-16
OUTSIDE_THE_COUNT = ("kMinAtolS", "kClampNoiseAtols", "kPutBackAtols", "kInfiniteAtItsValue")
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def number(t: str) -> float:
    t = t.strip()
    named = {
        "std::numeric_limits<double>::min()": 2.2250738585072014e-308,
        "std::numeric_limits<double>::epsilon()": EPS,
    }
    if t in named:
        return named[t]
    for op in ("/", "*"):
        if op in t:
            a, b = (number(x) for x in t.split(op, 1))
            return a / b if op == "/" else a * b
    return float.fromhex(t) if t.lower().startswith(("0x", "-0x")) else float(t)


def shipped(text: str):
    """The shipped value as moves.py's VALUES write values."""
    t = text.strip()
    if t.startswith("{"):
        return [number(x) for x in t.strip("{}").split(",")]
    return number(t)


def fmt(v) -> str:
    if isinstance(v, list):
        return "{" + ", ".join(fmt(x) for x in v) + "}" if v else "{} (none)"
    if v == 0:
        return "0"
    for k, name in ((1, "ε"), (16, "ε/16"), (4, "ε/4"), (2, "ε/2")):
        if v == EPS / k:
            return name
    for k in (2, 4, 16):
        if v == EPS * k:
            return f"{k}ε"
    if v == 2.2250738585072014e-308:
        return "the smallest normal double"
    if v == 5e-324:
        return "5e-324"
    if float(v).is_integer() and abs(v) < 1e5:
        return f"{int(v):,}"
    for p in range(-1074, 1024):
        if v == 2.0**p and (p < -20 or p > 30):
            return f"2⁻{str(-p).translate(SUP)}" if p < 0 else f"2^{p}"
    a = abs(v)
    for frac, name in (
        (1 / 64, "1/64"),
        (1 / 32, "1/32"),
        (1 / 256, "1/256"),
        (1 / 16, "1/16"),
        (1 / 8, "1/8"),
    ):
        if v == frac:
            return name
    if 1e-3 <= a < 1e5:
        return f"{v:.6g}"
    s = f"{v:.3g}"
    if "e" not in s:
        return s
    m, e = s.split("e")
    return f"{m}e{int(e)}"


def kind(now: str) -> str:
    return {"crashed": "crash", "hung": "hang", "xpassed": "pass where marked to fail"}.get(
        now, "fail"
    )


def verb(k: str, n: int) -> str:
    if n != 1:
        return k
    return {
        "fail": "fails",
        "hang": "hangs",
        "crash": "crashes",
        "pass where marked to fail": "passes where marked to fail",
    }[k]


def names(nids: list[str], most: int = 2) -> str:
    """`file::test`, `::other` and N more, by test function (cases folded)."""
    by: dict[str, list[str]] = defaultdict(list)
    for nid in nids:
        by[nid.removeprefix("python/tests/").split("[")[0]].append(nid)
    fns = sorted(by, key=lambda f: (-len(by[f]), f))
    shown, last = [], None
    for fn in fns[:most]:
        file, rest = fn.split("::", 1)
        s = f"`{file}::{rest}`" if file != last else f"`::{rest}`"
        last = file
        if len(by[fn]) > 1:
            s += f" ({len(by[fn])} cases)"
        shown.append(s)
    more = len(nids) - sum(len(by[f]) for f in fns[:most])
    return ", ".join(shown) + (f" and {more} more" if more else "")


def merge(paths: list[Path]) -> dict:
    """key -> {'shipped', 'readers', 'most_read_by', 'moves': {json(value): move}}."""
    out: dict[str, dict] = {}
    for path in paths:
        doc = json.loads(path.read_text())
        tests = doc["tests"]
        files = doc["files"]
        covers = (
            None
            if files == "python/tests"
            else {g.removeprefix("python/tests/") for f in files for g in f.split()}
        )
        if covers is not None and not all(f.endswith(".py") for f in covers):
            raise SystemExit(f"{path}: 'files' should list test files: {sorted(covers)[:3]}")

        def mine(nid: str, covers=covers) -> bool:
            return covers is None or nid.removeprefix("python/tests/").split("::")[0] in covers

        for key, c in doc["constants"].items():
            k = out.setdefault(
                key, {"shipped": c["shipped"], "readers": {}, "most_read_by": [], "moves": {}}
            )
            if covers is not None:
                k["readers"] = {f: n for f, n in k["readers"].items() if f not in covers}
                k["most_read_by"] = [n for n in k["most_read_by"] if not mine(n)]
                for m in k["moves"].values():
                    m["changed"] = [ch for ch in m["changed"] if not mine(ch[0])]
            k["readers"].update({doc["test_files"][f]: n for f, n in c["readers"]})
            k["most_read_by"] = [tests[i] for i in c["most_read_by"]] + k["most_read_by"]
            for m in c["moves"]:
                v = json.dumps(m["value"])
                prev = k["moves"].setdefault(
                    v, {"value": m["value"], "stopped": False, "covers": True, "changed": []}
                )
                prev["stopped"] |= m["stopped"]
                prev["covers"] &= m.get("covers", True)
                prev["hung"] = prev.get("hung", False) or m.get("hung", False)
                prev["changed"] += [[tests[c[0]], c[1]] for c in m["changed"]]
    return out


def failing(k: dict, v) -> bool:
    """Some test that passes at the shipped values fails, crashes or hangs at v."""
    m = k["moves"][json.dumps(v)]
    return any(c[1] != "xpassed" for c in m["changed"]) or bool(m.get("hung"))


def nearest(k: dict) -> float:
    """The least factor between the shipped value and a value that fails; a
    list is near when any list tried fails."""
    d = shipped(k["shipped"])
    best = math.inf
    for m in k["moves"].values():
        v = m["value"]
        if not failing(k, v):
            continue
        if isinstance(d, list):
            return 1.0
        if d != 0 and v != 0 and (v > 0) == (d > 0):
            best = min(best, max(v / d, d / v))
    return best


def summary(merged: dict) -> str:
    verdicts = {key: cell(key, k)[0] for key, k in merged.items()}
    pinned = [key for key, v in verdicts.items() if v == "pinned"]
    both = [key for key in pinned if cell(key, merged[key])[1].startswith("**pinned** both")]
    near = [key for key in pinned if nearest(merged[key]) <= 10]
    lists = [key for key in near if isinstance(shipped(merged[key]["shipped"]), list)]
    # The page counts the file's `constexpr … k…` declarations; these two
    # are a `const` and a header's, in its section of names outside the count.
    named = [key for key in merged if key.startswith("k") and key not in OUTSIDE_THE_COUNT]
    lines = [
        f"{len(named)} constexpr constants named k... "
        f"({len(merged) - len(named)} more, outside the count)",
        f"pinned {sum(1 for key in pinned if key in named)}, "
        f"both ways {sum(1 for key in both if key in named)}",
        f"  near {sum(1 for key in near if key in named)} "
        f"({sum(1 for key in lists if key in named)} lists), "
        f"far only {sum(1 for key in pinned if key in named and key not in near)}",
        f"reached only {sum(1 for key in named if verdicts[key] == 'reached only')}: "
        + ", ".join(key for key in named if verdicts[key] == "reached only"),
        f"none {sum(1 for key in named if verdicts[key] == 'none')}",
    ]
    for key in sorted(set(merged) - set(named)):
        lines.append(f"{key}: {verdicts[key]}")
    return "\n".join(lines)


def cell(key: str, k: dict) -> tuple[str, str]:
    d = shipped(k["shipped"])
    n_readers = sum(k["readers"].values())
    moves = k["moves"]
    vals = [m["value"] for m in moves.values()]
    if not vals:
        return "?", "not run"
    if n_readers == 0:
        return "none", "**none**: no test reads it"

    def split(v) -> tuple[dict, list, list]:
        """The move, its failures, and the cases marked to fail that pass at it:
        a strict xfail that passes fails the suite, but its test did not pass
        at the shipped value, so it is no pin. The move mends a known failure."""
        m = moves[json.dumps(v)]
        fails = [c for c in m["changed"] if c[1] != "xpassed"]
        return m, fails, [c for c in m["changed"] if c[1] == "xpassed"]

    def at(v) -> str:
        m, ch, _ = split(v)
        hang = " and the run hangs (stopped at its time cap)" if m.get("hung") else ""
        if not ch:
            return f"at {fmt(v)}, the run hangs (stopped at its time cap)"
        kd = Counter(kind(now) for _, now in ch).most_common(1)[0][0]
        # A run cut short, or one on only some of the tests the method asks
        # for there, counts its failures from below.
        n = f"at least {len(ch)}" if m["stopped"] or not m.get("covers", True) else str(len(ch))
        return f"at {fmt(v)}, {n} {verb(kd, len(ch))}: {names([c[0] for c in ch])}{hang}"

    def bad(v) -> bool:
        m, fails, _ = split(v)
        return bool(fails) or bool(m.get("hung"))

    def known(v) -> bool:
        """Where a side's end stopped at its 30th failure, a value between ran
        every reader only if the walk reached it: only there is a pass known."""
        return moves[json.dumps(v)].get("covers", True)

    def mended() -> str:
        at_v = [v for v in vals if split(v)[2]]
        if not at_v:
            return ""
        cases = sorted({c[0] for v in at_v for c in split(v)[2]})
        were = "passes" if len(cases) == 1 else "pass"
        return (
            f" Marked to fail, {names(cases)} {were} at "
            f"{', '.join(fmt(v) for v in at_v)}: no pin, a known failure mended."
        )

    def some_readers() -> str:
        seen, picked = set(), []
        for n in k["most_read_by"]:
            if n.split("[")[0] not in seen:
                seen.add(n.split("[")[0])
                picked.append(n)
        return names(picked[:2])

    if isinstance(d, list):
        bads = [v for v in vals if bad(v)]
        goods = [v for v in vals if not bad(v) and known(v)]
        if not bads:
            return "reached only", (
                f"**reached only**: {n_readers:,} tests read it, among them {some_readers()}; "
                f"every one passes at each value tried: {', '.join(fmt(v) for v in goods)}."
                + mended()
            )
        txt = "**pinned**: " + "; ".join(at(v) for v in bads)
        if goods:
            txt += f"; every test passes at {', '.join(fmt(v) for v in goods)}"
        return "pinned", txt + "." + mended()
    sides, pinned = [], []
    for side, word in (
        (sorted((v for v in vals if v < d), reverse=True), "down"),
        (sorted(v for v in vals if v > d), "up"),
    ):
        if not side:
            continue
        first = next((v for v in side if bad(v)), None)
        if first is None:
            sides.append(f"every test passes at each value tried {word} to {fmt(side[-1])}")
            continue
        pinned.append(word)
        ok = []
        for v in side[: side.index(first)]:
            if not known(v):
                break
            ok.append(v)
        s = (f"passes {word} to {fmt(ok[-1])}; " if ok else "") + at(first)
        back = [v for v in side[side.index(first) + 1 :] if not bad(v) and known(v)]
        if back:
            s += f" (but every test passes again at {', '.join(fmt(v) for v in back)})"
        sides.append(s)
    if not pinned:
        return "reached only", (
            f"**reached only**: {n_readers:,} tests read it, among them {some_readers()}; "
            f"every one passes at each value tried, {fmt(min(vals))} to {fmt(max(vals))}."
            + mended()
        )
    how = (
        "both ways"
        if len(pinned) == 2
        else ("against a fall" if pinned == ["down"] else "against a rise")
    )
    return "pinned", f"**pinned** {how}: " + "; ".join(sides) + "." + mended()


def main(argv: list[str]) -> None:
    def opt(name: str) -> str | None:
        return argv[argv.index(name) + 1] if name in argv else None

    out, only = opt("--json"), opt("--key")
    paths = [Path(a) for a in argv if a.endswith(".json") and a != out]
    if not paths:
        raise SystemExit(__doc__)
    if "--summary" in argv:
        print(summary(merge(paths)))
        return
    cells = {}
    for key, k in merge(paths).items():
        if only and key not in only.split(","):
            continue
        verdict, text = cell(key, k)
        cells[key] = text
        if out is None:
            print(f"{key}: [{verdict}]\n    {text}\n")
    if out is not None:
        Path(out).write_text(json.dumps(cells, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
