"""Regenerating ``_cases/_flips.py`` from draw records (issue #2002).

``_cases/_flips.py`` lists the points left out of the sweep because their
outcome rides on the step sequence, each with how many of its runs passed and
why the others failed. This writes it from what records measured, each case
from the record of its own draw set (``_flips_input.set_of``).

**Measured, per point** (marks aside), over the set's N draws:

* passed on some runs and failed on others, or failed on every run but as two
  types or more, which no one strict mark holds: a **flip**, its kind the one
  of ``_flips_input.KINDS`` that covers every failing run;
* passed on every run, but came close: a **near miss**. Some run's ratio is past
  the larger k over 1.5; or past half of it, from a median at most two thirds of
  that run's. Such a point could change outcome on another platform's last
  digits.

**Checked, and refused as problems**: a mark that passed on some run, failed as
two types, or came within 1.5 times of its allowance; a point that failed every
run by one type but is not marked; a convergence row of the kept points that
fails on some draw; a flip whose failing runs no kind covers (a new kind of
failure is a finding to file, not an entry to write blind); a record that lost
a run, was made with solver options, or is of another build than the others."""

from __future__ import annotations

from dataclasses import dataclass, field

import _draws_stats as ST
from _cases import _flips_input as I

#: The near-miss rule's fraction of k, and the cap on the median against the
#: run that came close.
NEAR_HALF = 0.5
NEAR_MEDIAN = 2 / 3
#: The band: within this factor of k, either side.
BAND = 1.5


@dataclass
class Generated:
    #: key -> (runs passed, runs, a kind or the reason itself)
    entries: dict[str, tuple[int, int, str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def kind_of(pt: ST.Point) -> str | None:
    """The kind that covers every failing run of a point, or None."""
    if any(s.startswith("lost:") for s in pt.sigs):
        return None
    for name, kind in I.KINDS.items():
        if kind.points(pt.key) and all(kind.failures(s) for s in pt.sigs):
            return name
    return None


# ── Near misses ─────────────────────────────────────────────────────────────


def _median(rs) -> float:
    s = sorted(rs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def near(pt: ST.Point) -> tuple[float, float] | None:
    """(largest, median) ratio of a point that passed every run but came close,
    or None. Each run is read against its own allowance (``Point.fracs``: its
    species' ratio over k_state or its columns' over k_sens, whichever is
    nearer), so the largest given is the run nearest its allowance's."""
    fs = pt.fracs
    if not fs or len(fs) != len(pt.ratios):
        return None
    top = max(range(len(fs)), key=fs.__getitem__)
    rose = fs[top] > NEAR_HALF and _median(fs) <= NEAR_MEDIAN * fs[top] and len(set(fs)) > 1
    if rose or fs[top] > 1 / BAND:
        return pt.ratios[top], _median(pt.ratios)
    return None


def near_mark(pt: ST.Point) -> bool:
    """Whether a point that failed every run came within ``BAND`` of its
    allowance on one of those its ratio judged."""
    return not pt.passed and any(f < BAND for f in pt.fracs)


# ── Generating ──────────────────────────────────────────────────────────────


def generate(records: dict[str, object], cases: dict) -> Generated:
    """The flip table from ``records`` (draw set name -> record directory).
    The records must be of one build, with no solver options and no other
    engine (an AMICI record, #2036), and every one of their runs must have
    run: a table describes bngsim's default engine of one build."""
    g = Generated()
    builds = {}
    for name, root in records.items():
        head = ST.header_of(root)
        builds[name] = head["build_id"]
        opts = head.get("options", {})
        if head["set"]["name"] != name:
            g.problems.append(f"the record given for {name!r} holds {head['set']['name']!r}")
        if opts.get("engine"):
            g.problems.append(
                f"the record of {name!r} ran on the {opts['engine']} engine, not bngsim"
            )
        elif opts.get("sim") or opts.get("run"):
            g.problems.append(f"the record of {name!r} ran with solver options {head['options']}")
    if len(set(builds.values())) > 1:
        g.problems.append(f"the records are of different builds: {builds}")
    for name in I.RUNS:
        mine = {n: c for n, c in cases.items() if I.set_of(n) == name}
        if not mine:
            continue
        if name not in records:
            g.problems.append(f"no record of draw set {name!r} was given")
            continue
        _, pts = ST.points(records[name], mine)
        kept = {n: _swept(c) for n, c in mine.items()}
        for n, case in mine.items():
            for key in sorted(kept[n]):
                _measure(g, key, pts.get(key), I.runs_of(n), key in case.known)
        _check_convergence(g, records[name], mine, kept)
    g.entries = dict(sorted(g.entries.items()))
    return g


def _swept(case) -> set[str]:
    """The keys the table is to judge: every point of the case's product but
    those the case itself leaves out."""
    from _cases._flips import FLIPS

    return {k for k in map(case.key, case._product()) if k not in case.exclude or k in FLIPS}


def _measure(g: Generated, key: str, pt: ST.Point | None, runs: int, marked: bool) -> None:
    """One point's entry, or its problem, or neither."""
    have = 0 if pt is None else pt.n
    if have != runs:
        g.problems.append(
            f"{key}: the record holds {have} runs of it, and the table counts {runs}"
        )
        return
    if pt.lost:
        g.problems.append(
            f"{key}: {pt.lost} of its runs were lost by their jobs; run them again "
            "(record --retry-lost)"
        )
        return
    if marked:
        if pt.passed:
            g.problems.append(f"{key}: marked, but passed {pt.passed} of {pt.n} runs")
        elif len(pt.types) > 1:
            g.problems.append(f"{key}: marked, but failed as {sorted(pt.types)}")
        elif near_mark(pt):
            g.problems.append(f"{key}: marked, but within {BAND} times of k on a run")
        return
    if pt.passed == pt.n:
        close = near(pt)
        if close:
            top, median = close
            g.entries[key] = (
                pt.n,
                runs,
                f"at up to {top:.0f} times its tolerance against a median of {median:.0f}: near "
                "enough its allowance to pass it on another step sequence",
            )
        return
    if not pt.passed and len(pt.types) == 1:
        g.problems.append(
            f"{key}: failed all {pt.n} runs as {sorted(pt.types)}, and is not marked"
        )
        return
    kind = kind_of(pt)
    if kind is None:
        g.problems.append(
            f"{key}: passed {pt.passed} of {pt.n}, failing as {dict(pt.sigs)}: no kind covers it"
        )
        return
    g.entries[key] = (pt.passed, runs, kind)


def _check_convergence(g: Generated, root, cases: dict, swept: dict[str, set[str]]) -> None:
    """Every convergence row of the points the generated table keeps must hold
    on every draw."""
    on = {n: c for n, c in cases.items() if c.judge.converge}
    _, pts = ST.points(root, on, kept={n: swept[n] - g.entries.keys() for n in on})
    for key, pt in pts.items():
        if pt.converge and pt.passed != pt.n and pt.known is None:
            g.problems.append(
                f"{key}: the convergence row of the kept points fails on {pt.failed} of {pt.n} "
                f"draws ({dict(pt.sigs)})"
            )


# ── Writing and checking ────────────────────────────────────────────────────


def tables(g: Generated) -> tuple[dict, dict]:
    """The module's ``WHY`` (the kinds in use) and ``FLIPS``."""
    used = {why for _, _, why in g.entries.values()}
    return {n: k.why for n, k in I.KINDS.items() if n in used}, dict(g.entries)


def render(g: Generated) -> str:
    """The module's text."""
    why, flips = tables(g)
    return (
        f'"""{I.DOC}"""\n\nfrom __future__ import annotations\n\n'
        "#: Why the failing runs failed, by kind.\n"
        f"WHY: dict[str, str] = {_dict(why)}\n\n"
        "#: key: (runs passed, runs, a kind of ``WHY`` or the reason itself).\n"
        f"FLIPS: dict[str, tuple[int, int, str]] = {_dict(flips)}\n"
    )


def _dict(d: dict) -> str:
    if not d:
        return "{}"
    return "{\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in d.items()) + "}"


def check(g: Generated, committed=None) -> list[str]:
    """How the generated table differs from the committed one."""
    if committed is None:
        from _cases import _flips as committed
    out = []
    for name, new in zip(("WHY", "FLIPS"), tables(g), strict=True):
        old = getattr(committed, name)
        for k in sorted(set(new) | set(old)):
            if new.get(k) != old.get(k):
                out.append(f"{name}[{k!r}]: {new.get(k)!r} for {old.get(k)!r}")
    return out
