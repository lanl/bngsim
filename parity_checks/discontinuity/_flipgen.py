"""Regenerating ``_cases/_flips.py`` from draw records (issue #2002).

``_cases/_flips.py`` lists the points left out of the sweep because their
outcome rides on the step sequence, each with how many of its runs passed and
why the others failed. This writes it from what records measured, section by
section (#1914's cases from a record of ``runs1914_1915``, #1915's, #1912's,
#1913's, #2046's parts 1, 2 and 3 and #2071's from one of ``runs1915``; part
3's section also claims every state-switch case's compiled twins of the cases
before it, the near ties' rows, and ``ode``'s plain points of every case that
sweeps columns, ``Section.claims``),
with ``_cases/_flips_input.py`` holding what a record cannot
give: the prose, the texts of each failure kind, and the entries no record of
these sets can reproduce.

**Measured, per point of a section's cases** (marks aside), over the
section's N draws:

* passed on some runs and failed on others: a **flip**, its kind from the
  signatures of its failing runs (``KIND_RULES``, or a per-key override);
* failed on every run, but as two types or more: a **type flip**, which no one
  strict mark holds;
* passed on every run, but came close: a **near miss**. The rule is #1915's:
  some run's ratio past half the larger k, from a median at most two thirds of
  that run's. From #1915's part 2 on (``Section.band``), also any run past
  k/1.5, and a point failing every run by its ratio with some run under 1.5k (a
  **near mark**): such a point could change outcome on another platform's last
  digits.

**Carried** (``CARRIED``): flips a review's own draws found, which these sets
do not hold, and the carriers, points left out so their group's convergence
row holds. Each is checked against the record: a review's find must have kept
one outcome on every run here, and a carrier must pass every run, its group's
convergence row failing on some draw with it kept and holding on all without.

**Checked, and refused as problems**: a mark that passed on some run, or failed
as two types; a point that failed every run by one type but is not marked; a
convergence row of the kept points that fails on some draw; a flip whose
signatures no rule names (a new kind of failure is a finding to file, not an
entry to write blind); a carried entry the record contradicts.

``check`` compares a generated module with the committed one by what it
means: ``RUNS``, ``RUNS_1915``, ``WHY``, each section's ``FLIPS`` dict, ``ALL``
and every case's ``for_case``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import _draws_stats as ST
from _cases import _flips_input as I

#: The near-miss rule's fraction of k, and the cap on the median against the
#: run that came close.
NEAR_HALF = 0.5
NEAR_MEDIAN = 2 / 3
#: The band from #1915's part 2 on: within this factor of k, either side.
BAND = 1.5


@dataclass
class Generated:
    #: Per section name: key -> (passed, kind).
    entries: dict[str, dict[str, tuple[int, str]]] = field(default_factory=dict)
    #: Per section name: the WHY texts generated from the record (near misses).
    why: dict[str, dict[str, str]] = field(default_factory=dict)
    #: How each entry came: "measured", "override", "carried", "near_text".
    source: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


# ── Kinds ───────────────────────────────────────────────────────────────────


def _only(pt: ST.Point, *sigs: str) -> bool:
    return bool(pt.sigs) and set(pt.sigs) <= set(sigs)


def _sens(key: str) -> str:
    return key.rsplit("sens=", 1)[1].split(",", 1)[0]


def _columns(pt: ST.Point) -> bool:
    """Every failing run failed by a sensitivity column's error."""
    return bool(pt.sigs) and all(s.startswith("tol:d") for s in pt.sigs)


def _species(pt: ST.Point) -> bool:
    """Every failing run failed by a species' error."""
    return bool(pt.sigs) and all(
        s.startswith("tol:") and not s.startswith("tol:d") for s in pt.sigs
    )


def _lost(pt: ST.Point) -> bool:
    return any(s.startswith("lost:") for s in pt.sigs)


def kind_1914(key: str, pt: ST.Point) -> str | None:
    """#1914's generator's rules, each held to the failure it names, read run
    by run as #1915's are, so a point whose failing runs failed two ways is
    named for both, most first (#2037; no entry of #1914's own runs failed two
    ways): CV_ERR_FAILURE (#1996 in a plain run), a row come back short
    (#1799), or a column's error, named by where it shows."""
    if _lost(pt):
        return None
    plain = _sens(key) == "none"

    def run(sig: str) -> str | None:
        if sig == "cverr":
            return "plain1996" if plain else "sens_cverr"
        if sig in ("short_row", "late_row"):
            return "short"
        if not sig.startswith("tol:d"):
            return None
        if key.startswith("abs_state"):
            return "abs"
        if key.startswith("step_clock[T0"):
            return "short_past"
        if key.startswith("pulse_clock[T0") and "rtol=1e-10" in key:
            return "lost"
        return "moved"

    return _most(pt, run)


def _case(key: str) -> str:
    return key.split("|", 1)[0].split("[", 1)[0]


#: Joins the kinds of a point whose failing runs failed in more than one way,
#: most first: ``short+moved``.
MIXED = "+"


def _most(pt: ST.Point, run_kind: Callable[[str], str | None]) -> str | None:
    """The kinds a point's failing runs show, each run's kind read from its
    signature, most first and joined by ``MIXED`` where there are several;
    None if any run's is unnamed, or if two kinds tie for the most."""
    kinds: dict[str, int] = {}
    for sig, n in pt.sigs.items():
        k = run_kind(sig)
        if k is None:
            return None
        kinds[k] = kinds.get(k, 0) + n
    order = sorted(kinds, key=lambda k: (-kinds[k], k))
    if len(order) > 1 and kinds[order[0]] == kinds[order[1]]:
        return None  # a tie: no kind failed on most of the runs
    return MIXED.join(order) if kinds else None


#: How a kind's text opens, which a mixed kind's text reads past.
ON_FAILED = "on the runs that failed, "


def mixed_why(kind: str, why: dict[str, str]) -> str | None:
    """The text of a mixed kind, from its parts' texts: the first on most of
    the runs that failed, the others on the rest. None where a part has no
    text that opens as ``ON_FAILED`` does."""
    parts = kind.split(MIXED)
    texts = [why.get(k, "") for k in parts]
    if any(not t.startswith(ON_FAILED) for t in texts):
        return None
    rest = [t[len(ON_FAILED) :] for t in texts]
    return f"on most of the runs that failed, {rest[0]}; on the others, " + ", or ".join(rest[1:])


def kind_1915_1(key: str, pt: ST.Point) -> str | None:
    """#1915 part 1's: a row on a stop come back short (#1799); in
    ``event_clock_reset`` a column past the pulse left with a residue (#1997)
    or, on a uniform grid, the row on the leading edge come back short with
    the columns past it; a species off where a crossing on the state was
    located off in time (#2005)."""
    if _lost(pt):
        return None
    if _only(pt, "short_row"):
        return "short"
    if _case(key) == "event_clock_reset" and _columns(pt):
        if "grid=u31" in key and all(s.endswith("@x") for s in pt.sigs):
            return "short_edge"
        cols = {s.split(":", 1)[1].split("@", 1)[0] for s in pt.sigs}
        if all(c.endswith(("/dw", "/dc")) for c in cols):
            return "residue"
    if _species(pt):
        return "located"
    return None


def _values(key: str) -> dict[str, float]:
    head = key.split("|", 1)[0]
    if "[" not in head:
        return {}
    return {
        k: float(v) for k, v in (kv.split("=", 1) for kv in head.split("[", 1)[1][:-1].split(","))
    }


#: #1779's weak couplings: a share of the residual's rate the clock carries of
#: 0.03 or less in size (a coupling row holds a = 1 - share).
WEAK_SHARE = 0.03


def _weak(key: str) -> bool:
    a = _values(key).get("a")
    return _case(key).startswith("coupling_") and a is not None and abs(1 - a) <= WEAK_SHARE + 1e-9


def kind_1915_2(key: str, pt: ST.Point) -> str | None:
    """#1915 part 2's, as most of a point's failing runs failed: a row on a
    stop come back short (#1799); a plain run's CV_ERR_FAILURE (#1996);
    ``coupling_step``'s k_clock column off at rtol 1e-12 (#1985); at a weak
    share a stall, time-out or wrong column (#1779); otherwise a column off at
    a crossing the clock carries (#1998's moved state). A type flip at a weak
    share is #1779's."""
    if _lost(pt):
        return None
    if pt.passed == 0 and len(pt.types) > 1:
        weak_ways = {"stall", "timeout", "short_row", "late_row"}
        return "weak_type" if _weak(key) and set(pt.sigs) <= weak_ways else None
    k_clock = _case(key) == "coupling_step" and "rtol=1e-12" in key

    def run(sig: str) -> str | None:
        if k_clock and sig.startswith("tol:d") and sig.split("@", 1)[0].endswith("/dk_clock"):
            return "k_clock"
        if sig in ("short_row", "late_row"):
            return "short"
        if sig == "cverr" and _sens(key) == "none":
            return "plain1996"
        if _weak(key) and (sig in ("timeout", "stall", "conv", "cverr") or sig.startswith("tol:")):
            return "weak"
        if sig.startswith("tol:d"):
            return "moved"
        return None

    return _most(pt, run)


def kind_1915_3(key: str, pt: ST.Point) -> str | None:
    """#1915 part 3's, by case, each held to the failure its text names: a
    parked state's Y short (#2020), and once CVODE gives out too a type flip;
    a curved slide's time-outs and CV_CONV_FAILURE (#2021); a slide's exit off
    (#2025) or its CV_CONV_FAILURE there; a slide's refusal given out instead
    (#2028); a slide end's CV_CONV_FAILURE (#2026); a slide on a line in time
    giving out (#2022), and on some runs coming off its end off as well."""
    if _lost(pt):
        return None
    name = _case(key)
    typeflip = pt.passed == 0 and len(pt.types) > 1
    conv = _only(pt, "conv")
    solver = {"conv", "cverr"}
    if name == "parked_event_onto":
        if (
            typeflip
            and pt.sigs.keys() & solver
            and all(
                s in solver or (s.startswith("tol:") and not s.startswith("tol:d"))
                for s in pt.sigs
            )
        ):
            return "onto_type"
        return "onto_short" if _species(pt) else None
    if name == "slide_curved" and typeflip and _only(pt, "timeout", "conv"):
        return "chatter_type"
    if name == "slide_exit":
        if _sens(key) == "none":
            return "exit_offset" if _species(pt) else "exit_conv" if conv else None
        return "refusal_conv" if conv else None
    if name == "slide_species":
        return "slide_end_conv" if conv else None
    if name == "slide_time":
        if conv:
            return "time_slide"
        if "conv" in pt.sigs and all(
            s == "conv" or (s.startswith("tol:") and not s.startswith("tol:d")) for s in pt.sigs
        ):
            return "time_slide_exit"
        return None
    return None


#: ``clock_step``'s c column at rtol 1e-12 is read as #1985's floor only on a
#: point whose judged runs all stay under this many times their tolerance: the
#: floor reads 69 to 191, and a lost jump (#1984) about 1e9 or more. The
#: signature does not say which, so a point past it is left for a hand read.
C_FLOOR_MAX = 1e3

#: #1912's weakly coupled clock cases: #1779's crossing, which the clock
#: carries far faster than its species.
WEAK_CLOCK = ("clock_step_weak", "clock_sawtooth_weak", "clock_triangle_weak")


def kind_1912(key: str, pt: ST.Point) -> str | None:
    """#1912's and #1913's, as most of a point's failing runs failed, each
    held to the failure its text names. ``clock_step``: a row on the crossing
    come back short (#1799); at rtol 1e-12 the k_clock column at the crossing
    past the allowance (#1985), or the c column beside it past it by its error
    alone, #1985's floor on the crossing's other column, and on the uniform
    grid a k_clock column off a row at the crossing either of those or a row
    a few ulps short holding it past (#1799); otherwise a column off past the crossing, its
    jump lost (#1984), except on the uniform grid, whose check lets a row on
    the crossing come back short by a few ulps, holding the column past it
    (#1799): there either, as a signature cannot tell them apart, and a point
    whose runs all show one is read by hand (``KIND_OVERRIDES``). The weakly coupled clock cases (#1779): a
    stall, cut off by the case's limit or giving out; a column wrong with no
    error; a plain run's species past the allowance."""
    if _lost(pt):
        return None
    name = _case(key)
    if name == "clock_step":
        rtol12 = "rtol=1e-12" in key
        uniform = "grid=u31" in key or "grid=u4" in key

        def run(sig: str) -> str | None:
            if sig in ("short_row", "late_row"):
                return "short"
            if not sig.startswith("tol:d"):
                return None
            col = sig.split("@", 1)[0]
            if rtol12:
                if col.endswith("/dk_clock"):
                    held = uniform and not sig.endswith("@x")
                    return "k_clock_or_short" if held else "k_clock"
                floor = col.endswith("/dc") and max(pt.ratios, default=0.0) < C_FLOOR_MAX
                return "c_floor" if floor else None
            return "lost1984_or_short" if uniform else "lost1984"

        return _most(pt, run)
    if name in WEAK_CLOCK:

        def weak(sig: str) -> str | None:
            if sig in ("timeout", "stall", "cverr", "conv"):
                return "weak_stall"
            if sig.startswith("tol:d") and sig.split("@", 1)[0].endswith("/dk_clock"):
                return {"clock_step_weak": "weak_twice", "clock_sawtooth_weak": "weak_cols"}.get(
                    name
                )
            if sig.startswith("tol:") and _sens(key) == "none":
                return "weak_plain"
            return None

        return _most(pt, weak)
    return None


def kind_2046_1(key: str, pt: ST.Point) -> str | None:
    """#2046 part 1's, each held to the failure its text names: a sensitivity
    run's row on a stop come back short (#1799); on the clamp's and the abs's
    difference quotient (#2081) X's own column off on one run, alone or beside
    short rows; and ``log_surface``'s columns, which fail every run but as
    run.failed on some and with a solver code on others, where D8 owes its
    refusal (#2055). A failure any text does not name, more runs of X's column
    among them, is a finding, not a kind."""
    if _lost(pt):
        return None
    name = _case(key)
    columns = _sens(key) != "none"
    sigs = set(pt.sigs)
    if pt.passed and columns and sigs == {"short_row"}:
        return "short"
    if name in ("clamp_pow", "abs_pow") and pt.passed and pt.sigs.get("tol:dX()/dkd") == 1:
        if sigs == {"tol:dX()/dkd"}:
            return "dq_column"
        if sigs == {"tol:dX()/dkd", "short_row"}:
            return "short_or_dq"
    if (
        name == "log_surface"
        and pt.passed == 0
        and len(pt.types) > 1
        and sigs <= {"EXCEPTION:SimulationError", "conv", "stall"}
        # the text names the run.failed it saw: an output time from a step that
        # does not span it, and not, say, #2079's come to rest. A point keeps the
        # first note of each signature only, so this reads that note; a point
        # whose run.failed runs mixed causes would pass on it, and #2046's
        # record was read in full (all 9,265 such notes span nothing)
        and "does not span it" in pt.example.get("EXCEPTION:SimulationError", "")
    ):
        return "d8_type"
    return None


#: #2046 part 2's tie rows, where both switches, or a state crossing and an
#: event or a time switch, share an instant.
JOINT_TIES = ("joint_pair|", "joint_pair[p=2.0,q=-0.5]|", "joint_pair[p=2.0,q=3.0]|")
EVENT_TIES = ("state_event_tie|", "state_time_and|")


def kind_2046_2(key: str, pt: ST.Point) -> str | None:
    """#2046 part 2's, run by run, each held to the failure its text names: a
    sensitivity run's row on a stop come back short (#1799); at ``joint_pair``'s
    tie, p's and q's columns refused where they have values, and c1's and c2's
    returned where their refusal is owed, or refused as during the run; at
    ``state_event_tie``'s and ``state_time_and``'s tie, the tie gone unseen and
    the columns returned; ``periodic_clock``'s X, or a column of it, off where
    the clock's windows are missed or located off. Any other failure is a
    finding, not a kind."""
    if _lost(pt):
        return None
    name, sens = _case(key), _sens(key)
    tie = key.startswith(JOINT_TIES)

    def run(sig: str) -> str | None:
        if sig == "short_row" and sens != "none":
            return "short"
        if name == "joint_pair" and tie and sens == "p+q":
            refused = (
                "UNSUPPORTED:SensitivityRefusedForParametersError",
                "UNSUPPORTED:SensitivityRefusedDuringRunError",
            )
            return "pq_refused" if sig in refused else None
        if name == "joint_pair" and tie and sens == "c1+c2":
            if sig == "owed_returned" and pt.passed:
                return "tie_returned"
            if sig == "UNSUPPORTED:SensitivityRefusedDuringRunError":
                return "tie_during"
            return None
        if key.startswith(EVENT_TIES) and sig == "owed_returned" and pt.passed:
            return "tie_missed"
        if name == "periodic_clock" and sig.startswith("tol:"):
            return "window"
        return None

    return _most(pt, run)


#: The refusal by parameters ``joint_corner``'s columns meet.
CORNER_REFUSED = "UNSUPPORTED:SensitivityRefusedForParametersError"


def kind_2046_3(key: str, pt: ST.Point) -> str | None:
    """#2046 part 3's, run by run. A compiled twin, or a near tie's row, fails
    as its case's own points do, by its case's section's rule; where that rule
    names no kind, and for part 3's own cases, each kind below is held to the
    failure its text names: at ``joint_corner`` the run chattering to its
    budget, returning one of the corner's two answers, or its columns refused
    by parameters, where D16 owes the run's own refusal (#2055); in
    ``many_switches_300`` a copy's k column past the judge at rtol 1e-10 or
    1e-12. Any other failure is a finding, not a kind."""
    if _lost(pt):
        return None
    home = next((s.name for s in I.SECTIONS if _case(key) in s.cases), None)
    rule = KIND_RULES.get(home) if home != "2046-3" else None
    got = rule(key, pt) if rule else None
    if got:
        return got
    name = _case(key)
    tight = "rtol=1e-10," in key or "rtol=1e-12," in key

    def run(sig: str) -> str | None:
        if name == "joint_corner":
            return {
                "timeout": "corner_stall",
                "owed_returned": "corner_returned",
                CORNER_REFUSED: "corner_refused",
            }.get(sig)
        if name == "many_switches_300" and tight and sig.startswith("tol:dY"):
            return "many_cols" if sig.split("@", 1)[0].endswith("/dk") else None
        return None

    return _most(pt, run)


#: #2071's band: a run whose error reached this over its rtol lost whole
#: windows. Its ratio is its error over about rtol times Y's peak of 0.3, and
#: each window is 0.03 of Y (0.038 of 0.35 on the other row), a tenth: half a
#: window off is a ratio of about 0.05/rtol, a crossing located off in time
#: (#2005) some 1e4 at any rtol.
HALF_WINDOW = 0.05


def kind_2071(key: str, pt: ST.Point) -> str | None:
    """#2071's, run by run, each held to the failure its text names: a
    sensitivity run's row on a stop come back short (#1799); Y, or a column of
    it, off by half a window or more, a pair of the band's crossings inside one
    step gone unread (#2055); off by less, a crossing located off in time
    (#2005). A point whose runs failed both ways is named for its largest. The
    event case's failures, and any other, are a finding, not a kind."""
    if _lost(pt) or _case(key) == "band_window_event":
        return None
    rtol = float(key.split("rtol=", 1)[1].split(",", 1)[0])
    whole = max(pt.ratios, default=0.0) * rtol >= HALF_WINDOW

    def run(sig: str) -> str | None:
        if sig == "short_row" and _sens(key) != "none":
            return "short"
        if not sig.startswith("tol:"):
            return None
        return "pair" if whole else "located"

    return _most(pt, run)


KIND_RULES: dict[str, Callable[[str, ST.Point], str | None]] = {
    "1914": kind_1914,
    "1915-1": kind_1915_1,
    "1915-2": kind_1915_2,
    "1915-3": kind_1915_3,
    "1912": kind_1912,
    "2046-1": kind_2046_1,
    "2046-2": kind_2046_2,
    "2046-3": kind_2046_3,
    "2071": kind_2071,
}


# ── Near misses ─────────────────────────────────────────────────────────────


def near(pt: ST.Point, band: bool) -> tuple[float, float] | None:
    """(max, median) of a point that passed every run but came close, or
    None. Each run is read against its own allowance (``Point.fracs``: its
    species' ratio over k_state or its columns' over k_sens, whichever is
    nearer), so a case whose two k differ (#2037: ``clock_step``'s k_sens of
    50 beside a k_state of 1e3) is read by the one its run is near; the
    numbers returned are that run's ratio and the median ratio. Where the two
    k are equal that run has the largest ratio, as a text's "at up to" says;
    where they differ it need not (no such case has a near entry yet)."""
    fs = pt.fracs
    if not fs or len(fs) != len(pt.ratios):
        return None
    top = max(range(len(fs)), key=fs.__getitem__)
    mx, med = pt.ratios[top], _median(pt.ratios)
    if fs[top] > NEAR_HALF and _median(fs) <= NEAR_MEDIAN * fs[top] and len(set(fs)) > 1:
        return mx, med
    if band and fs[top] > 1 / BAND:
        return mx, med
    return None


def _median(rs) -> float:
    s = sorted(rs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def near_mark(pt: ST.Point) -> tuple[float, float] | None:
    """(min, median), over the runs its ratio judged, of a point that failed
    every run but on one of those came within ``BAND`` of its allowance, each
    run read against its own (``near``)."""
    fs = pt.fracs
    if not fs or pt.passed or len(fs) != len(pt.ratios):
        return None
    low = min(range(len(fs)), key=fs.__getitem__)
    return (pt.ratios[low], _median(pt.ratios)) if fs[low] < BAND else None


def _beside_short(pt: ST.Point) -> ST.Point:
    """A point that failed for two reasons, its row come back short (#1799)
    on some runs and another bug on the rest, read as the other bug's, as
    #1915 marked such points."""
    rest = {s: n for s, n in pt.sigs.items() if s not in ("short_row", "late_row")}
    if not rest or len(rest) == len(pt.sigs):
        return pt
    other = ST.Point(pt.key, pt.case, n=pt.n, passed=pt.passed, k=pt.k)
    other.sigs.update(rest)
    other.types.update(pt.types)
    return other


def _n(x: float) -> str:
    return f"{x:.0f}"


# ── Generating ──────────────────────────────────────────────────────────────


def generate(records: dict[str, object], cases: dict) -> Generated:
    """The flip table from ``records`` (draw set name -> record directory).
    The records must be of one build, with no solver options and no other
    engine (an AMICI record, #2036), and every one of their runs must have
    run: a table describes bngsim's default engine of one build."""
    g = Generated()
    by_set: dict[str, dict[str, ST.Point]] = {}
    builds = {}
    for name, root in records.items():
        head = ST.header_of(root)
        builds[name] = head["build_id"]
        opts = head.get("options", {})
        if opts.get("engine"):
            g.problems.append(
                f"the record of {name!r} ran on the {opts['engine']} engine, not bngsim"
            )
        elif opts.get("sim") or opts.get("run"):
            g.problems.append(f"the record of {name!r} ran with solver options {head['options']}")
    if len(set(builds.values())) > 1:
        g.problems.append(f"the records are of different builds: {builds}")
    for sec in I.SECTIONS:
        if sec.set not in records:
            g.problems.append(f"section {sec.name}: no record of draw set {sec.set!r} was given")
            continue
        if sec.set not in by_set:
            head = ST.header_of(records[sec.set])
            if head["set"]["name"] != sec.set:
                g.problems.append(
                    f"the record given for {sec.set!r} holds {head['set']['name']!r}"
                )
                continue
            _, by_set[sec.set] = ST.points(records[sec.set], cases)
        _section(g, sec, by_set[sec.set], cases)
    _converge_check(g, records, cases)
    return g


def _measured(sec, cases: dict) -> list[tuple[object, str]]:
    """The (case, key) pairs a section measures: its cases' points that no
    other section claims, and the points of other cases it claims
    (``Section.claims``, #2046 part 3)."""
    out = []
    for name, case in cases.items():
        mine = name in sec.cases
        if not mine and sec.claims is None:
            continue
        for p in case._product():
            key = case.key(p)
            if _section_of(key) == sec.name:
                out.append((case, key))
    return out


def _section(g: Generated, sec, pts: dict[str, ST.Point], cases: dict) -> None:
    out: dict[str, tuple[int, str]] = {}
    why: dict[str, str] = {}
    n_runs = I.RUNS[sec.runs_name]
    rule = KIND_RULES.get(sec.name)
    for case, key in _measured(sec, cases):
        pt = pts.get(key)
        want = I.SHORT_RUNS if key in I.SHORT else n_runs
        if pt is None or pt.n != want:
            have = 0 if pt is None else pt.n
            g.problems.append(f"{key}: the record holds {have} runs of it, the section {want}")
            continue
        if key in I.SHORT and pt.passed:
            g.problems.append(
                f"{key}: run {want} times as a point that times out, but passed {pt.passed}"
            )
            continue
        if pt.lost:
            g.problems.append(
                f"{key}: {pt.lost} of its runs were lost by their jobs; run them again "
                "(record --retry-lost)"
            )
            continue
        if key in case.known:
            if pt.passed:
                g.problems.append(f"{key}: marked, but passed {pt.passed} of {pt.n} runs")
            elif len(pt.types) > 1:
                g.problems.append(f"{key}: marked, but failed as {sorted(pt.types)}")
            elif sec.band and near_mark(pt):
                g.problems.append(f"{key}: marked, but within {BAND} times of k on a run")
            continue
        if key in I.CARRIED:
            passed, kind = I.CARRIED[key]
            wrong = _carried_wrong(key, passed, kind, pt)
            if wrong:
                g.problems.append(wrong)
            out[key] = (passed, kind)
            g.source[key] = "carried"
            continue
        entry = None
        if 0 < pt.passed < pt.n or (pt.passed == 0 and len(pt.types) > 1):
            kind = _override(key) or (rule(key, pt) if rule else None)
            if kind is None:
                g.problems.append(
                    f"{key}: passed {pt.passed} of {pt.n}, failing as {dict(pt.sigs)}: no rule "
                    "names this kind"
                )
                continue
            if MIXED in kind:
                text = mixed_why(kind, {**_all_why(), **why})
                if text is None:
                    g.problems.append(f"{key}: its runs failed as {kind}, which no text joins")
                    continue
                why[kind] = text
            entry = (pt.passed, kind)
            g.source[key] = "override" if key in I.KIND_OVERRIDES else "measured"
        elif pt.passed == 0:
            nm = near_mark(pt) if sec.band else None
            tag = _override(key) or (rule(key, _beside_short(pt)) if rule else None)
            if nm and tag in I.NEAR_MARK_PHRASE:
                kind = f"nearmark_{tag}_{_n(nm[0])}"
                judged = len(pt.ratios)
                on = (
                    f"failed all {want} runs {I.NEAR_MARK_PHRASE[tag]}"
                    if judged == pt.n
                    else f"failed all {want} runs, {judged} of them {I.NEAR_MARK_PHRASE[tag]} "
                    f"and the rest with its row on a stop come back short (#1799)"
                )
                over = "" if judged == pt.n else f" over those {judged}"
                why[kind] = (
                    f"{on}, but at as little as {_n(nm[0])} times its tolerance against a median "
                    f"of {_n(nm[1])}{over}: within {BAND:g} times of the allowance"
                )
                entry = (0, kind)
                g.source[key] = "measured"
            else:
                g.problems.append(
                    f"{key}: failed all {pt.n} runs as {sorted(pt.types)}, and is not marked"
                )
                continue
        else:
            nr = near(pt, sec.band)
            if nr is None:
                continue
            if key in I.NEAR_TEXT:
                entry = (pt.n, I.NEAR_TEXT[key])
                g.source[key] = "near_text"
            elif sec.band:
                kind = f"near_{_n(nr[0])}_{_n(nr[1])}"
                why[kind] = (
                    f"passed all {want} runs, but at up to {_n(nr[0])} times its tolerance "
                    f"against a median of {_n(nr[1])}: within 2 times of the allowance from a "
                    f"low median, or within {BAND:g} times of it"
                )
                entry = (pt.n, kind)
                g.source[key] = "measured"
            else:
                g.problems.append(
                    f"{key}: passed all {pt.n} runs, but rose to {nr[0]:.4g} times its "
                    f"tolerance against a median of {nr[1]:.4g}: a near miss with no text"
                )
                continue
        out[key] = entry
    for key in I.CARRIED:
        if _section_of(key) == sec.name and key not in out:
            g.problems.append(f"{key}: carried, but not a point of the section's cases")
    for key in I.NEAR_TEXT:
        if _section_of(key) == sec.name and g.source.get(key) != "near_text":
            g.problems.append(f"{key}: has a near miss's text, but the record shows no near miss")
    g.entries[sec.name] = out
    g.why[sec.name] = why


def _override(key: str) -> str | None:
    """The kind a flip was given by reading its runs, where no rule tells it."""
    o = I.KIND_OVERRIDES.get(key)
    return o[0] if isinstance(o, tuple) else o


def _all_why() -> dict[str, str]:
    out: dict[str, str] = {}
    for sec in I.SECTIONS:
        out.update(sec.why)
    return out


def _section_of(key: str) -> str | None:
    """The section that measures ``key``: one that claims it, else its case's."""
    for sec in I.SECTIONS:
        if sec.claims is not None and sec.claims(key):
            return sec.name
    case = key.split("|", 1)[0].split("[", 1)[0]
    for sec in I.SECTIONS:
        if case in sec.cases:
            return sec.name
    return None


def _carried_wrong(key: str, passed: int, kind: str, pt: ST.Point) -> str | None:
    """Why the record contradicts a carried entry, or None."""
    if kind.startswith("carrier"):
        if pt.passed != pt.n:
            return f"{key}: a carrier, but failed {pt.failed} runs"
        if passed != pt.n:
            return f"{key}: carried as a carrier over {passed} runs, the record holds {pt.n}"
        return None
    if passed == pt.n and pt.passed != pt.n:
        return f"{key}: carried as passing every run here, but failed {pt.failed} of {pt.n}"
    if passed == 0 and pt.passed:
        return f"{key}: carried as failing every run here, but passed {pt.passed} of {pt.n}"
    if 0 < passed < pt.n:
        return f"{key}: carried with {passed} of {pt.n}; a record measures those"
    return None


def _converge_check(g: Generated, records: dict, cases: dict) -> None:
    """Every convergence row of the points the generated table keeps must
    hold on every draw; a carrier's row must fail on some draw with it kept."""
    left = {k for ents in g.entries.values() for k in ents}
    for sec in I.SECTIONS:
        if sec.set not in records:
            continue
        owned: dict[str, set[str]] = {}
        for case, key in _measured(sec, cases):
            if case.judge.converge:
                owned.setdefault(case.name, set()).add(key)
        if not owned:
            continue
        sub = {c: cases[c] for c in owned}
        kept = {
            c: {
                k
                for k in owned[c]
                if k not in left and (k not in cases[c].exclude or k in _flips_keys())
            }
            for c in owned
        }
        _, pts = ST.points(records[sec.set], sub, kept=kept)
        for key, pt in pts.items():
            if pt.converge and pt.passed != pt.n and pt.known is None:
                g.problems.append(
                    f"{key}: the convergence row of the kept points fails on {pt.failed} of {pt.n} "
                    f"draws ({dict(pt.sigs)})"
                )
        for key, (_, kind) in I.CARRIED.items():
            c = key.split("|", 1)[0].split("[", 1)[0]
            # A section that claims some of a case's points shares the case
            # with its home section: each carrier is judged by its own.
            if not kind.startswith("carrier") or c not in sub or _section_of(key) != sec.name:
                continue
            with_it = {**kept, c: kept[c] | {key}}
            _, pts2 = ST.points(records[sec.set], {c: sub[c]}, kept=with_it)
            point = next(p for p in sub[c]._product() if sub[c].key(p) == key)
            row = pts2.get(sub[c].converge_key(point.group))
            if row is None or row.passed == row.n:
                g.problems.append(f"{key}: a carrier, but its group's row holds with it kept")


def _flips_keys() -> set[str]:
    from _cases import _flips

    return set(_flips.ALL)


# ── Writing and checking ────────────────────────────────────────────────────


def render(g: Generated) -> str:
    """The module's text."""
    out = [f'"""{I.DOC}"""', "", "from __future__ import annotations", ""]
    declared: set[str] = set()
    for sec in I.SECTIONS:
        if sec.comment:
            out.append(sec.comment.rstrip("\n"))
        if sec.runs_name not in declared:
            out += [
                f"#: {I.RUNS_DOC[sec.runs_name]}",
                f"{sec.runs_name} = {I.RUNS[sec.runs_name]}",
                "",
            ]
            declared.add(sec.runs_name)
        why = {**sec.why, **g.why.get(sec.name, {})}
        if "WHY" not in declared:
            out.append("#: Why the failing runs failed, by kind.")
            out.append("WHY = " + _dict(why))
            declared.add("WHY")
        else:
            out.append("WHY.update(" + _dict(why) + ")")
        out.append("")
        ents = dict(sorted(g.entries.get(sec.name, {}).items()))
        if sec.flips_name not in declared:
            if sec.flips_doc:
                out.append(f"#: {sec.flips_doc}")
            out.append(f"{sec.flips_name} = " + _dict(ents))
            declared.add(sec.flips_name)
        else:
            out.append(f"{sec.flips_name}.update(" + _dict(ents) + ")")
        out.append("")
        out.append("")
    out.append(I.TAIL.strip("\n"))
    return "\n".join(out) + "\n"


def _dict(d: dict) -> str:
    if not d:
        return "{}"
    body = "".join(f"    {k!r}: {v!r},\n" for k, v in d.items())
    return "{\n" + body + "}"


def check(text: str, committed=None, cases=None) -> list[str]:
    """How a generated module differs from the committed one in what it means."""
    if committed is None:
        from _cases import _flips as committed
    ns: dict = {}
    exec(compile(text, "<generated _flips.py>", "exec"), ns)  # noqa: S102 - our own text
    out = []
    for name in ("RUNS", "RUNS_1915"):
        if ns.get(name) != getattr(committed, name):
            out.append(f"{name}: {ns.get(name)!r} for {getattr(committed, name)!r}")
    for name in ("WHY", *dict.fromkeys(sec.flips_name for sec in I.SECTIONS), "ALL"):
        a, b = ns.get(name, {}), getattr(committed, name, {})
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                out.append(f"{name}[{k!r}]: {_short(a.get(k))} for {_short(b.get(k))}")
    names = cases or sorted({k.split("|", 1)[0].split("[", 1)[0] for k in committed.ALL})
    for c in names:
        if ns["for_case"](c) != committed.for_case(c):
            out.append(f"for_case({c!r}) differs")
    return out


def _short(v) -> str:
    s = repr(v)
    return s if len(s) < 120 else s[:117] + "..."


def tally(g: Generated) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in g.source.values():
        out[s] = out.get(s, 0) + 1
    return out
