"""The discontinuity suite's draw records (issue #2002): the named draw sets,
the record's lines and resumption, each point's distribution, the convergence
rows recomputed over kept points, the comparison's statistics, and the
regeneration of ``_cases/_flips.py``."""

from __future__ import annotations

import dataclasses
import json
import math
import types
from pathlib import Path

import _draws as D
import _draws_stats as ST
import _flipgen as G
import _sweep as S
import pytest
from _case import Judge, SteadyState, Uniform, point
from _cases import BY_NAME, _flips
from _cases import _flips_input as I

# ── Draw sets ───────────────────────────────────────────────────────────────

#: Each named set's length and digest: a set may not drift, or a record made
#: from it would no longer be comparable with one made before.
SET_DIGESTS = {
    "d0": (1, "9ebe86bf8c4147a0"),
    "sym24": (24, "6b3cd3647f3654a2"),
    "up23": (23, "565790e2dd9c6684"),
    "m192": (192, "d565b34a172e6087"),
    "review23_1914": (23, "04271aa92b3d2612"),
    "runs1914": (263, "73f88d230e12611e"),
    "grid1915": (240, "8065a57b51b64ef2"),
    "random4242": (240, "e2e91a578e56c291"),
    "runs1915": (480, "6f86478f59a3cdc5"),
    "runs1914_1915": (545, "681276168a0dc381"),
}


@pytest.mark.parametrize("name", sorted(SET_DIGESTS))
def test_each_named_set_holds_its_values(name):
    ds = D.draw_set(name)
    assert (len(ds), D.set_digest(ds)) == SET_DIGESTS[name]
    assert all(abs(d) <= D.BOUND for d in ds)


def test_the_flip_tables_count_their_sets_runs():
    assert len(D.draw_set("runs1914_1915")) == _flips.RUNS == I.RUNS["RUNS"]
    assert len(D.draw_set("runs1915")) == _flips.RUNS_1915 == I.RUNS["RUNS_1915"]
    by_set = {sec.set: I.RUNS[sec.runs_name] for sec in I.SECTIONS}
    assert by_set == {"runs1914_1915": 545, "runs1915": 480}


def test_the_union_set_runs_each_atol_of_both_sets_once_past_1914s():
    """#2037: ``runs1914_1915`` is ``runs1914`` as it was, then each atol of
    ``runs1915`` that one does not run, once: a draw is told by ``1 + d``, so
    #1915's 192, whose d differ from #1914's in their last bits only, are not
    run again."""
    ds = D.draw_set("runs1914_1915")
    first = D.draw_set("runs1914")
    assert ds[: len(first)] == first
    rest = ds[len(first) :]
    seen = {1 + d for d in first}
    for d in rest:
        assert 1 + d not in seen
        seen.add(1 + d)
    assert seen == {1 + d for d in first} | {1 + d for d in D.draw_set("runs1915")}
    assert rest == [d for d in D.draw_set("runs1915") if 1 + d in {1 + x for x in rest}]
    grid = D.draw_set("grid1915")
    assert not set(grid[25:217]) & set(rest)
    # 136 of the 192 differ from #1914's in d, none in atol, and none runs again.
    assert len(rest) == 282 and len(set(grid[25:217]) - set(first)) == 136


def test_the_union_set_runs_an_atol_the_second_set_repeats_once(monkeypatch):
    sets = {
        "runs1914": lambda: [0.0, 1e-12, 1e-12],
        "runs1915": lambda: [0.0, 2e-12, 2e-12 + 1e-30, 3e-12, 2e-12],
    }
    monkeypatch.setattr(D, "SETS", {**D.SETS, **sets})
    assert 1 + 2e-12 == 1 + (2e-12 + 1e-30)
    assert D._runs1914_1915() == [0.0, 1e-12, 1e-12, 2e-12, 3e-12]


def test_1914s_set_runs_one_atol_twice_and_starts_at_the_nightlys():
    ds = D.draw_set("runs1914")
    assert ds[0] == 0.0
    ratios = [0.01 * (1 + d) for d in ds]
    assert len(set(ratios)) == 262  # d = 1e-12 ends sym24 and starts up23
    assert D.draw_set("sym24")[-1] == D.draw_set("up23")[0] == 1e-12
    # #1915's grid writes the 192 another way, which moves d's last bits but
    # gives the same atols as #1914's.
    grid = D.draw_set("grid1915")
    assert grid[0] == 0.0
    m192 = D.draw_set("m192")
    assert [0.01 * (1 + d) for d in grid[25:217]] == [0.01 * (1 + d) for d in m192]


def test_1915s_random_rule_draws_its_sign_first():
    import random

    rng = random.Random(4242)
    first = rng.uniform(-2.5e-11, 2.5e-11)
    sign = rng.choice((-1, 1))
    second = sign * 10 ** rng.uniform(-14, math.log10(2.5e-11))
    assert D.random_set(4242, 2) == [first, second]
    assert D.draw_set("random:4242:240") == D.draw_set("random4242")
    assert D.draw_set("runs1915") == D.draw_set("grid1915") + D.draw_set("random4242")


@pytest.mark.parametrize("bad", ["nope", "random:1", "random:x:3"])
def test_an_unknown_set_is_refused(bad):
    with pytest.raises(ValueError):
        D.draw_set(bad)


def test_a_draw_moves_atol_as_the_suite_computes_it(monkeypatch):
    """atol is ``rtol*(atol_ratio*(1 + d))`` to the bit: another rounding moves
    the step sequence (#2027 reproduces only with this form)."""
    case = BY_NAME["step_time"]
    d = next(x for x in D.draw_set("random4242") if 0.01 * (1 + x) != 0.01 + 0.01 * x)
    seen = []
    real = S.execute

    def spy(case_, model, p, request, atol, options=None):
        seen.append(atol)
        return real(case_, model, p, request, atol, options)

    monkeypatch.setattr(S, "execute", spy)
    p = point(1e-8, Uniform(4))
    rows = D.run_draw(case, [p], d)
    assert rows[0].outcome == "PASS"
    assert seen == [1e-8 * (case.atol_ratio * (1 + d))]
    assert D.drawn(case, d).exclude == {} and D.drawn(case, 0.0).atol_ratio == case.atol_ratio


# ── The options hook ────────────────────────────────────────────────────────


def test_options_reach_the_simulator_and_the_run():
    """Each option shows in the run's own work: a finite-difference Jacobian
    spends right-hand sides on it, and a smaller largest step takes more
    steps. Neither changes the verdict."""
    case = BY_NAME["step_time"]
    p = point(1e-8, Uniform(4))
    plain = S.run_point(case, p)
    fd = S.run_point(case, p, options=S.Options(sim={"jacobian": "fd"}))
    small = S.run_point(case, p, options=S.Options(run={"max_step": 0.01}))
    assert plain.outcome == fd.outcome == small.outcome == "PASS"
    assert plain.work["n_jac_rhs_evals"] == 0 < fd.work["n_jac_rhs_evals"]
    assert small.work["n_steps"] > 5 * plain.work["n_steps"]


def test_options_a_point_cannot_take_are_refused():
    diffrax = point(1e-6, Uniform(4), engine="diffrax")
    with pytest.raises(ValueError, match="diffrax"):
        S.Options(sim={"jacobian": "fd"}).check(diffrax)
    steady = point(1e-6, SteadyState("newton"))
    with pytest.raises(ValueError, match="steady"):
        S.Options(run={"max_steps": 9}).check(steady)
    S.Options(sim={"jacobian": "fd"}).check(steady)
    S.Options().check(diffrax)


# ── Lines and records ───────────────────────────────────────────────────────


def _row(outcome, note="", sub=None, sr=None, cr=None, seconds=0.01):
    r = S.Row("m", "x", outcome, note, sub, seconds)
    if sr is not None:
        r.extra["state_ratio"] = sr
        r.extra["sens_ratio"] = cr
    return r


def test_a_line_keeps_each_runs_outcome_ratios_and_failing_note():
    rows = [
        _row("PASS", "species 1x tol", sr=1.0, cr=2.0),
        _row("DIFF", "the u4 grid: the row asked for at t=25.0 came back at t=24.9, x"),
        _row("EXCEPTION", "SimulationError: CV_ERR_FAILURE\nmore", sub="solver"),
    ]
    keys = ["a", "b", "c"]
    line = D.encode("r", "c", 3, 1e-12, keys, rows, {"build_id": "b", "suite": "s"})
    assert line["o"] == "PDE" and line["j"] == "100"
    assert line["sub"] == {"2": "solver"} and line["n"]["2"] == "SimulationError: CV_ERR_FAILURE"
    assert "0" not in line["n"]
    assert float.fromhex(line["d"]) == 1e-12 and line["keys"] == D.keys_id(keys)
    lost = D.lost_line("r", "c", 4, 0.0, keys, "memory", {"build_id": "b", "suite": "s"})
    assert (
        lost["o"] == "EEE" and set(lost["sub"].values()) == {"memory"} and lost["lost"] == "memory"
    )


def test_a_lost_draw_reads_as_the_nightly_reads_a_lost_job_and_a_steady_state_as_unjudged():
    keys = ["a", "b"]
    stalled = D.lost_line("r", "c", 4, 0.0, keys, "job", {"build_id": "b", "suite": "s"})
    assert stalled["o"] == "TT" and set(stalled["sub"].values()) == {"job"}
    dead = D.lost_line("r", "c", 4, 0.0, keys, "dead", {"build_id": "b", "suite": "s"})
    assert dead["o"] == "EE" and set(dead["sub"].values()) == {"dead"}
    # A steady state that reports converged=False is DIFF whatever its ratio.
    ss = _row("DIFF", "steady_state reports converged=False; species 1x tol", sr=1.0, cr=None)
    assert D.encode("r", "c", 0, 0.0, ["a"], [ss], {})["j"] == "0"


def test_a_record_skips_a_line_its_job_died_writing_and_refuses_a_broken_one(tmp_path):
    (tmp_path / "runs").mkdir()
    f = tmp_path / "runs" / "a.jsonl"
    f.write_text(json.dumps({"i": 0}) + "\n" + '{"i": 1, "o": "P')
    assert [x["i"] for x in D.read_lines(tmp_path)] == [0]
    f.write_text('{"i": 1, "o\n' + json.dumps({"i": 0}) + "\n")
    with pytest.raises(D.RecordError):
        list(D.read_lines(tmp_path))


def test_a_record_refuses_another_build_or_set(tmp_path):
    head = {k: "x" for k in D.IDENTITY} | {"values": ["0x0p+0"]}
    D.open_record(tmp_path, head)
    assert D.open_record(tmp_path, dict(head))["build_id"] == "x"
    for k in (*D.IDENTITY, "values"):
        with pytest.raises(D.RecordError, match=k):
            D.open_record(tmp_path, {**head, k: "y"})


# ── Synthetic records ───────────────────────────────────────────────────────


def _record(tmp_path, cases, runs, set_name="random:7:10", judges=None):
    """A record of ``cases``' points, each over the set's draws: ``runs[key]``
    gives (outcome, subclass, state_ratio, sens_ratio, note) per draw, and
    every other point passes at a ratio of 1."""
    ds = D.draw_set(set_name)
    root = tmp_path / "rec"
    head = {
        "schema": D.SCHEMA,
        "label": "synthetic",
        "set": {"name": set_name, "n": len(ds), "digest": D.set_digest(ds)},
        "values": [d.hex() for d in ds],
        "build": {"bngsim": "0"},
        "build_id": "b",
        "suite": "s",
        "options": {"sim": {}, "run": {}},
        "env": {},
        "judges": judges or D._judges(cases),
        "host": {},
    }
    D.open_record(root, head)
    lists = []
    lines = []
    for case in cases:
        for row in case.rows():
            keys = [case.key(p) for p in case._product(row)]
            lists.append(keys)
            for i, d in enumerate(ds):
                o, sub, sr, cr, judged, notes = "", {}, [], [], "", {}
                for j, k in enumerate(keys):
                    out, s, a, b, n = runs.get(k, [("PASS", None, 1.0, None, "")] * len(ds))[i]
                    o += D.CODE[out]
                    if s:
                        sub[str(j)] = s
                    if n:
                        notes[str(j)] = n
                    sr.append(a)
                    cr.append(b)
                    judged += "1" if out in ("PASS", "DIFF") and a is not None else "0"
                lines.append(
                    {
                        "row": case.row_id(row),
                        "case": case.name,
                        "i": i,
                        "d": d.hex(),
                        "keys": D.keys_id(keys),
                        "build_id": "b",
                        "suite": "s",
                        "o": o,
                        "sub": sub,
                        "sr": sr,
                        "cr": cr,
                        "j": judged,
                        "s": [0.001] * len(keys),
                        "n": notes,
                    }
                )
    D.add_keys(root, lists)
    (root / "runs" / "x.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return root


def _pass(r=1.0):
    return ("PASS", None, r, None, "")


def _short():
    return (
        "DIFF",
        None,
        None,
        None,
        "the u4 grid: the row asked for at t=25.0 came back at t=24.9 (1 rows moved)",
    )


def test_a_points_distribution_counts_its_runs(tmp_path):
    case = BY_NAME["min_state"]
    k = case.key(case.points()[0])
    runs = {k: [_pass(10.0), _short(), _pass(30.0), _pass(20.0)] + [_pass(5.0)] * 6}
    rec, pts = ST.points(_record(tmp_path, [case], runs), {case.name: case})
    pt = pts[k]
    assert (pt.n, pt.passed, pt.failed) == (10, 9, 1)
    assert pt.sigs == {"short_row": 1} and pt.types == {("DIFF", None): 1}
    q = pt.quantiles()
    assert q["max"] == 30.0 and q["min"] == 5.0 and q["median"] == 5.0
    assert pt.quantiles(frac=True)["max"] == 30.0 / case.judge.k_state


def test_a_new_k_rejudges_a_record_and_a_new_peak_needs_new_draws(tmp_path):
    case = BY_NAME["min_state"]
    k = case.key(case.points()[0])
    runs = {k: [_pass(900.0)] * 5 + [("DIFF", None, 1200.0, None, "species 1.2e3x tol")] * 5}
    root = _record(tmp_path, [case], runs)
    assert ST.points(root, {case.name: case})[1][k].passed == 5
    looser = dataclasses.replace(case, judge=Judge(k_state=1500.0, converge=False, why="a test"))
    assert ST.points(root, {case.name: looser})[1][k].passed == 10
    tighter = dataclasses.replace(case, judge=Judge(k_state=800.0, converge=False, why="a test"))
    assert ST.points(root, {case.name: tighter})[1][k].passed == 0
    window = dataclasses.replace(case, judge=Judge(peak="window", converge=False, why="a test"))
    with pytest.raises(D.RecordError, match="peak"):
        ST.points(root, {case.name: window})


def test_a_ratio_rounded_onto_k_keeps_its_verdict_while_k_is_unchanged(tmp_path):
    case = BY_NAME["min_state"]
    k = case.key(case.points()[0])
    edge = {k: [("DIFF", None, 1000.0, None, "species 1e3x tol")] * 10}
    assert ST.points(_record(tmp_path, [case], edge), {case.name: case})[1][k].passed == 0


def test_a_convergence_row_reads_the_columns_ratio(tmp_path):
    case = BY_NAME["step_time"]
    group = case.groups(case.points())
    g, pts = next((g, ps) for g, ps in group.items() if ps[0].sens)
    # Species fall with rtol; the columns stop falling at 1e-10.
    runs = {}
    for p, (srat, crat) in zip(
        pts, [(5.0, 5.0), (4.0, 4.0), (3.0, 100.0), (2.0, 900.0)], strict=True
    ):
        runs[case.key(p)] = [("PASS", None, srat, crat, "")] * 10
    _, stats = ST.points(_record(tmp_path, [case], runs), {case.name: case})
    row = stats[case.converge_key(g)]
    assert row.converge and row.outcomes == {"DIFF": 10}


def test_a_draw_run_twice_counts_once(tmp_path):
    case = BY_NAME["min_state"]
    root = _record(tmp_path, [case], {})
    f = root / "runs" / "x.jsonl"
    first = f.read_text().splitlines()[0]
    (root / "runs" / "y.jsonl").write_text(first + "\n")
    _, pts = ST.points(root, {case.name: case})
    assert {p.n for p in pts.values()} == {10}


def test_convergence_rows_are_recomputed_as_the_sweep_judges_them(tmp_path):
    """A row run by the nightly's own path, written as a record's line, gives
    back the nightly's convergence rows."""
    case = BY_NAME["step_time"]
    row = case.rows()[0]
    got = S.run_row(case, row)
    pts = case.points(row)
    by_key = {r.key: r for r in got}
    keys = [case.key(p) for p in pts]
    root = tmp_path / "rec"
    ds = [0.0]
    head = {
        "schema": D.SCHEMA,
        "label": "",
        "set": {"name": "d0", "n": 1, "digest": D.set_digest(ds)},
        "values": ["0x0.0p+0"],
        "build": {},
        "build_id": "b",
        "suite": "s",
        "options": {},
        "env": {},
        "judges": D._judges([case]),
        "host": {},
    }
    D.open_record(root, head)
    D.add_keys(root, [keys])
    line = D.encode(
        case.row_id(row),
        case.name,
        0,
        0.0,
        keys,
        [by_key[k] for k in keys],
        {"build_id": "b", "suite": "s"},
    )
    (root / "runs" / "a.jsonl").write_text(json.dumps(line) + "\n")
    _, stats = ST.points(root, {case.name: case})
    conv = [r for r in got if r.method.startswith("converge")]
    assert conv
    for r in conv:
        assert stats[r.key].converge and stats[r.key].outcomes == {r.outcome: 1}, r.key


# ── Statistics ──────────────────────────────────────────────────────────────


def test_fisher_matches_scipy():
    st = pytest.importorskip("scipy.stats")
    for t in [
        (0, 480, 8, 472),
        (2, 478, 13, 467),
        (10, 470, 26, 454),
        (0, 10, 0, 10),
        (5, 0, 0, 5),
        (3, 7, 1, 9),
    ]:
        want = st.fisher_exact([[t[0], t[1]], [t[2], t[3]]])[1]
        assert math.isclose(ST.fisher(*t), want, rel_tol=1e-9, abs_tol=1e-300), t


def test_fisher_by_hand():
    # [[0, 1], [1, 0]]: two tables are possible, each with probability 1/2.
    assert math.isclose(ST.fisher(0, 1, 1, 0), 1.0)
    # [[3, 0], [0, 3]]: C(3,3)C(3,0)/C(6,3) = 1/20, and its mirror: 1/10.
    assert math.isclose(ST.fisher(3, 0, 0, 3), 0.1)
    assert ST.fisher(0, 5, 0, 5) == 1.0


def test_binomial_and_mann_whitney_match_scipy():
    st = pytest.importorskip("scipy.stats")
    for k, n, p in [(3, 10, 0.5), (0, 20, 0.3), (12, 30, 0.2), (50, 100, 0.5)]:
        assert math.isclose(
            ST.binom_two_sided(k, n, p), st.binomtest(k, n, p).pvalue, rel_tol=1e-9
        )
    x = [1.0, 2.0, 2.0, 3.0, 5.0, 8.0, 8.0, 9.0, 10.0, 11.0]
    y = [4.0, 6.0, 7.0, 8.0, 12.0, 13.0, 14.0, 15.0, 15.0, 16.0, 20.0]
    want = st.mannwhitneyu(
        x, y, alternative="two-sided", method="asymptotic", use_continuity=True
    ).pvalue
    assert math.isclose(ST.mann_whitney(x, y), want, rel_tol=1e-9)
    assert ST.mann_whitney([1.0] * 5, [1.0] * 5) == 1.0


def test_benjamini_hochberg_by_hand():
    q = ST.bh({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    # Sorted 0.01, 0.03, 0.04, 0.5 over m = 4: 0.04, 0.04*4/3 -> min(0.0533, 0.04*4/3), ...
    assert math.isclose(q["a"], 0.04)
    assert math.isclose(q["c"], 0.04 * 4 / 3) and math.isclose(q["b"], 0.04 * 4 / 3)
    assert math.isclose(q["d"], 0.5)


def _pt(key, failed, n, ratios=(), case="min_state"):
    p = ST.Point(key, case, n=n, passed=n - failed, k=1e3)
    if failed:
        p.types[("DIFF", None)] = failed
        p.sigs["short_row"] = failed
    p.ratios = list(ratios)
    p.fracs = [r / 1e3 for r in ratios]
    return p


def test_a_comparison_flags_a_rate_beyond_the_draws_and_not_one_within_them():
    a = {"x|1": _pt("x|1", 0, 480), "x|2": _pt("x|2", 1, 480), "x|3": _pt("x|3", 0, 480)}
    b = {"x|1": _pt("x|1", 30, 480), "x|2": _pt("x|2", 3, 480), "x|3": _pt("x|3", 0, 480)}
    c = ST.compare(a, b, BY_NAME)
    assert [r["key"] for r in c["rate_changed"]] == ["x|1"]
    assert c["rate_changed"][0]["direction"] == "worse"
    assert [r["key"] for r in c["now_always_fail"]] == []
    assert {r["key"] for r in c["new_types"]} == {"x|1"}
    back = ST.compare(b, a, BY_NAME)
    assert back["rate_changed"][0]["direction"] == "better"
    assert [r["key"] for r in back["now_always_pass"]] == ["x|1"]


def test_a_rate_change_is_judged_by_its_q_not_its_p():
    keys = [f"x|{i}" for i in range(300)]
    a = {k: _pt(k, 0, 480) for k in keys}
    b = {k: _pt(k, 9 if i == 0 else 0, 480) for i, k in enumerate(keys)}
    assert ST.fisher(0, 480, 9, 471) < 0.01
    c = ST.compare(a, b, BY_NAME)
    assert c["rate_changed"] == []  # p < 0.01 alone, but q over 300 points is not
    assert [r["key"] for r in c["new_types"]] == ["x|0"]


def test_the_pooled_rate_weighs_each_sides_runs_and_leaves_loud_points_out():
    keys = [f"min_state[k={i}]|m" for i in range(400)]
    a = {k: _pt(k, 1 if i < 100 else 0, 480) for i, k in enumerate(keys)}
    double = {k: _pt(k, 2 if i < 100 else 0, 960) for i, k in enumerate(keys)}
    assert not ST.compare(a, double, BY_NAME)["pooled"]["suite"]["changed"]
    twice = {k: _pt(k, 2 if i < 100 else 0, 480) for i, k in enumerate(keys)}
    assert ST.compare(a, twice, BY_NAME)["pooled"]["suite"]["changed"]
    loud = dict(a) | {"min_state[k=x]|m": _pt("min_state[k=x]|m", 400, 480)}
    loud_b = dict(a) | {"min_state[k=x]|m": _pt("min_state[k=x]|m", 300, 480)}
    c = ST.compare(loud, loud_b, BY_NAME)
    assert c["pooled"]["suite"]["points"] == 400 and not c["pooled"]["suite"]["changed"]


def test_a_shift_under_twofold_is_not_reported_however_significant():
    import random

    rng = random.Random(5)
    tight = [10 ** rng.uniform(1, 1.05) for _ in range(200)]
    moved = [r * 1.3 for r in tight]
    assert ST.mann_whitney(tight, moved) < 1e-10
    c = ST.compare({"x|1": _pt("x|1", 0, 200, tight)}, {"x|1": _pt("x|1", 0, 200, moved)}, BY_NAME)
    assert c["ratio_shift"] == []


def test_the_pooled_rate_sees_rare_failures_no_point_can():
    keys = [f"min_state[k={i}]|m" for i in range(400)]
    a = {k: _pt(k, 1 if i < 10 else 0, 480) for i, k in enumerate(keys)}
    b = {k: _pt(k, 1 if i < 60 else 0, 480) for i, k in enumerate(keys)}
    c = ST.compare(a, b, BY_NAME)
    assert not c["rate_changed"]
    assert c["pooled"]["suite"]["changed"] and c["pooled"]["bend"]["changed"]
    same = ST.compare(a, a, BY_NAME)
    assert not same["pooled"]["suite"]["changed"]


def test_a_ratio_shift_needs_significance_and_a_twofold_move():
    import random

    rng = random.Random(3)
    base = [10 ** rng.uniform(0, 2) for _ in range(200)]
    a = {"x|1": _pt("x|1", 0, 200, base), "x|2": _pt("x|2", 0, 200, base)}
    b = {
        "x|1": _pt("x|1", 0, 200, [r * 4 for r in base]),
        "x|2": _pt("x|2", 0, 200, [r * 1.3 for r in base]),
    }
    c = ST.compare(a, b, BY_NAME)
    assert [r["key"] for r in c["ratio_shift"]] == ["x|1"]


def test_a_signature_names_each_kind_of_failure():
    sig = ST.signature
    assert (
        sig(
            "DIFF",
            None,
            "the u4 grid: the row asked for at t=25.0 came back at t=24.99 (1 rows moved)",
        )
        == "short_row"
    )
    assert (
        sig(
            "DIFF",
            None,
            "the u4 grid: the row asked for at t=25.0 came back at t=25.01 (1 rows moved)",
        )
        == "late_row"
    )
    assert sig("EXCEPTION", "solver", "SimulationError: ... flag=-3 (CV_ERR_FAILURE)") == "cverr"
    assert sig("EXCEPTION", "solver", "SimulationError: ... (CV_CONV_FAILURE)") == "conv"
    assert sig("TIMEOUT", None, "SimulationTimeout: elapsed 2s") == "timeout"
    assert sig("TIMEOUT", "job", "the job made no progress") == "lost:job"
    worst = "species 2.1e3x tol (k 1e3); worst dX/dw at t=30 (at a crossing): 1 vs 0, 2e3x tol"
    assert sig("DIFF", None, worst) == "tol:dX/dw@x"
    assert (
        sig("PASS", "refused:SensitivityRefusedDuringRunError", "")
        == "refused:SensitivityRefusedDuringRunError"
    )


# ── Regeneration ────────────────────────────────────────────────────────────


def _input(section, carried=None, near_text=None, overrides=None, short=(), more=()):
    return types.SimpleNamespace(
        SECTIONS=(section, *more),
        RUNS={"RUNS": 10},
        RUNS_DOC={"RUNS": "How many runs."},
        SHORT_RUNS=3,
        SHORT=frozenset(short),
        CARRIED=carried or {},
        NEAR_TEXT=near_text or {},
        KIND_OVERRIDES=overrides or {},
        NEAR_MARK_PHRASE={"moved": "with #1998's moved state"},
        DOC="A test table.",
        TAIL=I.TAIL.split("#: Every case's flips, by key.\n", 1)[0]
        + "ALL = {k: (p, w, RUNS) for k, (p, w) in FLIPS.items()}\n\n\n"
        + I.TAIL[I.TAIL.index("def for_case") :],
    )


def _section(band=False):
    return I.Section(
        name="t",
        set="random:7:10",
        runs_name="RUNS",
        flips_name="FLIPS",
        cases=("min_state",),
        band=band,
        comment="",
        why={"short": "its row came back short"},
    )


def _gen(tmp_path, monkeypatch, runs, **kw):
    sec = kw.pop("section", _section())
    monkeypatch.setattr(G, "I", _input(sec, **kw))
    monkeypatch.setitem(
        G.KIND_RULES, "t", lambda key, pt: "short" if set(pt.sigs) <= {"short_row"} else None
    )
    root = _record(tmp_path, [BY_NAME["min_state"]], runs)
    return G.generate({"random:7:10": root}, {"min_state": BY_NAME["min_state"]})


def _keys(n):
    case = BY_NAME["min_state"]
    return [case.key(p) for p in case.points()[:n]]


def test_regeneration_measures_flips_type_flips_and_near_misses(tmp_path, monkeypatch):
    a, b, c, d = _keys(4)
    runs = {
        a: [_short()] * 4 + [_pass()] * 6,
        b: [_short()] * 5 + [("EXCEPTION", "solver", None, None, "CV_ERR_FAILURE")] * 5,
        c: [_pass(5.0)] * 9 + [_pass(900.0)],
        d: [_pass(5.0)] * 9 + [_pass(400.0)],
    }
    g = _gen(tmp_path, monkeypatch, runs, near_text={c: "came close once"}, overrides={b: "type"})
    assert g.problems == []
    assert g.entries["t"] == {a: (6, "short"), b: (0, "type"), c: (10, "came close once")}
    assert g.source == {a: "measured", b: "override", c: "near_text"}


def test_the_band_names_its_near_misses_from_the_record(tmp_path, monkeypatch):
    (a,) = _keys(1)
    runs = {a: [_pass(100.0)] * 9 + [_pass(700.0)]}
    g = _gen(tmp_path, monkeypatch, runs, section=_section(band=True))
    assert g.entries["t"] == {a: (10, "near_700_100")}
    assert "up to 700 times its tolerance against a median of 100" in g.why["t"]["near_700_100"]


def test_near_misses_follow_1915s_rules():
    def pt(rs, failed=0):
        return _pt("x|1", failed, len(rs), rs)

    assert G.near(pt([100.0] * 9 + [600.0]), band=False) == (600.0, 100.0)
    assert G.near(pt([500.0] * 9 + [600.0]), band=False) is None  # its median is high
    assert G.near(pt([500.0] * 9 + [700.0]), band=True) == (700.0, 500.0)  # past k/1.5
    assert G.near(pt([500.0] * 9 + [650.0]), band=True) is None
    assert G.near(pt([400.0] * 10), band=False) is None
    assert G.near_mark(pt([1200.0] + [3000.0] * 9, failed=10)) == (1200.0, 3000.0)
    assert G.near_mark(pt([1600.0] * 10, failed=10)) is None
    assert G.near_mark(pt([1200.0] * 10, failed=9)) is None
    # Over the runs its ratio judged: the rest came back short (#1799).
    assert G.near_mark(_pt("x|1", 10, 10, [1200.0, 3000.0])) == (1200.0, 2100.0)
    mixed = _pt("x|1", 10, 10, [1200.0, 3000.0])
    mixed.sigs.clear()
    mixed.sigs.update({"short_row": 8, "tol:dX()/dw": 2})
    assert set(G._beside_short(mixed).sigs) == {"tol:dX()/dw"}
    assert G._beside_short(pt([1.0])).sigs == {}


def test_1914s_and_1915s_kind_rules_read_their_keys():
    def pt(*sigs):
        p = _pt("x|1", 3, 10)
        p.sigs.clear()
        for s_ in sigs:
            p.sigs[s_] = 1
        return p

    assert (
        G.kind_1914("pulse_clock[c=12.5]|rtol=1e-12,grid=u4,sens=none", pt("cverr")) == "plain1996"
    )
    assert (
        G.kind_1914("pulse_clock[c=12.5]|rtol=1e-12,grid=u4,sens=kx", pt("cverr")) == "sens_cverr"
    )
    assert (
        G.kind_1914("step_clock[c=1.0]|rtol=1e-12,grid=u4,sens=k0", pt("tol:dX()/dc")) == "moved"
    )
    assert (
        G.kind_1914("step_clock[T0=-49.95]|rtol=1e-12,grid=u4,sens=k0", pt("tol:dX()/dc"))
        == "short_past"
    )
    assert (
        G.kind_1914("pulse_clock[T0=-49.95]|rtol=1e-10,grid=u4,sens=w", pt("tol:dX()/dw"))
        == "lost"
    )
    assert (
        G.kind_1914("pulse_clock[T0=-49.95]|rtol=1e-12,grid=u4,sens=w", pt("tol:dX()/dw"))
        == "moved"
    )
    assert G.kind_1914("step_time|rtol=1e-12,grid=u4,sens=k0", pt("timeout")) is None
    assert G.kind_1914("step_time|rtol=1e-12,grid=u4,sens=k0", pt("tol:X()")) is None
    assert G._weak("coupling_step[a=1.03,b=0.015]|m") and G._weak(
        "coupling_step[a=0.97,b=-0.015]|m"
    )
    assert not G._weak("coupling_step[a=1.1,b=0.05]|m") and not G._weak("step_clock[a=1.0]|m")
    key = "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=u31,sens=kx"
    assert G.kind_1915_2(key, pt("tol:dX()/dw@x")) == "moved"
    assert (
        G.kind_1915_2(key.replace("a=1.1,b=0.05", "a=1.01,b=0.005"), pt("tol:dX()/dw@x")) == "weak"
    )


def test_regeneration_refuses_what_it_cannot_read(tmp_path, monkeypatch):
    a, b, c = _keys(3)
    runs = {
        a: [("TIMEOUT", None, None, None, "")] * 3 + [_pass()] * 7,  # no rule names a stall
        b: [_short()] * 10,  # fails every run by one type, unmarked
        c: [_pass(5.0)] * 9 + [_pass(900.0)],  # a near miss with no text, outside the band
    }
    g = _gen(tmp_path, monkeypatch, runs)
    assert len(g.problems) == 3
    assert any("no rule names" in p for p in g.problems)
    assert any("is not marked" in p for p in g.problems)
    assert any("near miss with no text" in p for p in g.problems)


def test_a_near_misss_text_the_record_does_not_bear_out_is_refused(tmp_path, monkeypatch):
    a, b = _keys(2)
    runs = {a: [_short()] + [_pass()] * 9}
    g = _gen(tmp_path, monkeypatch, runs, near_text={a: "came close once", b: "came close once"})
    assert g.entries["t"] == {a: (9, "short")}
    assert sum("no near miss" in p for p in g.problems) == 2


def test_a_carried_entry_the_record_contradicts_is_refused(tmp_path, monkeypatch):
    a, b = _keys(2)
    runs = {a: [_short()] + [_pass()] * 9}
    g = _gen(
        tmp_path, monkeypatch, runs, carried={a: (10, "review_short"), b: (10, "review_short")}
    )
    assert g.entries["t"][b] == (10, "review_short") and g.source[b] == "carried"
    assert [p for p in g.problems if a in p] and not [p for p in g.problems if b in p]


def _gen_step(tmp_path, monkeypatch, runs, carried=None):
    sec = dataclasses.replace(_section(), cases=("step_time",))
    monkeypatch.setattr(G, "I", _input(sec, carried=carried))
    monkeypatch.setitem(G.KIND_RULES, "t", lambda key, pt: "short")
    root = _record(tmp_path, [BY_NAME["step_time"]], runs)
    return G.generate({"random:7:10": root}, {"step_time": BY_NAME["step_time"]})


def _fail_marks(case):
    return {
        k: [("DIFF", None, 5e3, None, "species 5e3x tol")] * 10
        for k in case.known
        if "|converge" not in k
    }


def test_a_mark_that_passes_is_refused(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    runs = _fail_marks(case)
    mark = next(iter(runs))
    runs[mark] = [_pass()] + runs[mark][1:]
    g = _gen_step(tmp_path, monkeypatch, runs)
    assert [p for p in g.problems if p.startswith(mark) and "marked, but passed 1" in p]


def test_a_carrier_carried_over_another_count_of_runs_is_refused():
    """A carrier's runs passed must be the record's: one carried over another
    set's count (545 over a section of 480) is stale."""
    pt = ST.Point("k", "c", n=480, passed=480)
    assert G._carried_wrong("k", 480, "carrier_x", pt) is None
    assert "the record holds 480" in G._carried_wrong("k", 545, "carrier_x", pt)
    pt.passed = 479
    assert "failed 1 runs" in G._carried_wrong("k", 480, "carrier_x", pt)


def test_a_carrier_is_judged_by_its_own_section_only(tmp_path, monkeypatch):
    """A section that claims some of a case's points shares the case with its
    home section; a carrier of the home section's is judged there alone, not
    by the claiming section, which holds none of its group."""
    case = BY_NAME["step_time"]
    group = case.groups(case.points())
    g, pts = next((g, ps) for g, ps in group.items() if ps[0].sens)
    runs = _fail_marks(case)
    for p, srat in zip(pts, [5.0, 4.0, 3.0, 700.0], strict=True):
        runs[case.key(p)] = [("PASS", None, srat, None, "")] * 10
    carrier = case.key(pts[-1])
    home = dataclasses.replace(_section(), cases=("step_time",))
    claims = dataclasses.replace(
        _section(), name="u", cases=(), claims=lambda k: ",sens=none" in k and "|converge" not in k
    )
    monkeypatch.setattr(G, "I", _input(home, carried={carrier: (10, "carrier_x")}, more=(claims,)))
    monkeypatch.setitem(G.KIND_RULES, "t", lambda key, pt: "short")
    monkeypatch.setitem(G.KIND_RULES, "u", lambda key, pt: "short")
    root = _record(tmp_path, [case], runs)
    gen = G.generate({"random:7:10": root}, {"step_time": case})
    assert G._section_of(carrier) == "t"
    assert gen.entries["t"][carrier] == (10, "carrier_x")
    assert not [p for p in gen.problems if p.startswith(carrier)], gen.problems


def test_a_point_run_short_must_fail_every_run(monkeypatch):
    """A point run ``SHORT_RUNS`` times (#2046 part 3's: one that timed out on
    its first run, each run waiting out its time limit) is read over those
    runs, and must fail every one; a short point read over the section's full
    count, or a point the section runs in full read short, is refused."""
    case = BY_NAME["step_time"]
    mark = next(k for k in case.known if "|converge" not in k)
    plain = next(case.key(p) for p in case._product() if case.key(p) not in case.known)
    sec = dataclasses.replace(_section(), cases=("step_time",))
    monkeypatch.setattr(G, "I", _input(sec, short=(mark, plain)))
    monkeypatch.setitem(G.KIND_RULES, "t", lambda key, pt: "short")

    def runs(key, n, passed):
        pt = ST.Point(key, "step_time", n=n, passed=passed)
        if n > passed:
            pt.types[("TIMEOUT", None)] = n - passed
            pt.sigs["timeout"] = n - passed
        return pt

    def problems(pts):
        g = G.Generated()
        G._section(g, sec, pts, {"step_time": case})
        return g.problems

    full = {case.key(p): runs(case.key(p), 10, 10) for p in case._product()}
    got = problems(full | {mark: runs(mark, 3, 0), plain: runs(plain, 3, 1)})
    assert not [p for p in got if p.startswith(mark)]
    assert [p for p in got if p.startswith(f"{plain}: run 3 times") and "passed 1" in p]
    got = problems(full | {mark: runs(mark, 10, 0), plain: runs(plain, 3, 0)})
    assert [
        p for p in got if p.startswith(f"{mark}: the record holds 10 runs of it, the section 3")
    ]
    other = next(k for k in full if k not in (mark, plain))
    got = problems(full | {mark: runs(mark, 3, 0), other: runs(other, 3, 0)})
    assert [
        p for p in got if p.startswith(f"{other}: the record holds 3 runs of it, the section 10")
    ]


def test_a_carrier_must_carry_its_group_across_the_rule(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    group = case.groups(case.points())
    g, pts = next((g, ps) for g, ps in group.items() if not ps[0].sens)
    runs = _fail_marks(case)
    for p, srat in zip(pts, [5.0, 4.0, 3.0, 700.0], strict=True):
        runs[case.key(p)] = [("PASS", None, srat, None, "")] * 10
    carrier = case.key(pts[-1])
    gen = _gen_step(tmp_path / "a", monkeypatch, runs, carried={carrier: (10, "carrier_x")})
    assert gen.entries["t"][carrier] == (10, "carrier_x") and gen.problems == []
    # Without the carrier left out, its row fails on every draw.
    gen = _gen_step(tmp_path / "b", monkeypatch, runs)
    assert any(
        p.startswith(case.converge_key(g)) and "fails on 10 of 10" in p for p in gen.problems
    )
    # A carrier whose own row would hold is refused, whatever another row does.
    other_g, other = next((h, ps) for h, ps in group.items() if h != g and not ps[0].sens)
    for p, srat in zip(other, [5.0, 4.0, 3.0, 700.0], strict=True):
        runs[case.key(p)] = [("PASS", None, srat, None, "")] * 10
    calm = dict(runs) | {carrier: [("PASS", None, 2.0, None, "")] * 10}
    gen = _gen_step(tmp_path / "c", monkeypatch, calm, carried={carrier: (10, "carrier_x")})
    assert any(p.startswith(carrier) and "holds with it kept" in p for p in gen.problems)


def test_the_rendered_table_reads_back_as_written(tmp_path, monkeypatch):
    a, b = _keys(2)
    runs = {a: [_short()] * 4 + [_pass()] * 6}
    g = _gen(tmp_path, monkeypatch, runs, carried={b: (10, "review_short")})
    ns: dict = {}
    exec(compile(G.render(g), "<t>", "exec"), ns)  # noqa: S102 - the generator's own text
    assert ns["FLIPS"] == {a: (6, "short"), b: (10, "review_short")}
    assert ns["RUNS"] == 10 and ns["WHY"] == {"short": "its row came back short"}
    assert set(ns["for_case"]("min_state")) == {a, b}


def test_the_input_describes_the_committed_table():
    """``_flips_input.py`` and the committed ``_flips.py`` say the same: the
    table rendered from the committed entries means what it does."""
    g = G.Generated()
    for sec in I.SECTIONS:
        g.entries[sec.name] = {}
        g.why[sec.name] = {}
    every = {n: getattr(_flips, n) for n in dict.fromkeys(s.flips_name for s in I.SECTIONS)}
    for k, v in {k: v for d in every.values() for k, v in d.items()}.items():
        g.entries[G._section_of(k)][k] = v  # a section's claims included
    generated_why = set(_flips.WHY) - {w for s in I.SECTIONS for w in s.why}
    for w in generated_why:
        assert w.startswith(("near_", "nearmark_")) or G.MIXED in w, w
        if G.MIXED in w:
            assert _flips.WHY[w] == G.mixed_why(
                w, {k: v for sec in I.SECTIONS for k, v in sec.why.items()}
            )
        user = next(k for k, (_, kind, _) in _flips.ALL.items() if kind == w)
        g.why[G._section_of(user)][w] = _flips.WHY[w]
    assert G.check(G.render(g)) == []
    for k, v in I.CARRIED.items():
        assert _flips.ALL[k][:2] == v, k
    for k, text in I.NEAR_TEXT.items():
        assert _flips.ALL[k][1] == text, k


def test_check_finds_a_changed_count():
    text = Path(_flips.__file__).read_text()
    key = next(iter(_flips.FLIPS))
    passed, kind = _flips.FLIPS[key]
    changed = (
        text
        + f"\nFLIPS[{key!r}] = ({passed - 1}, {kind!r})\nALL[{key!r}] = ({passed - 1}, {kind!r}, RUNS)\n"
    )
    assert G.check(text) == []
    diffs = G.check(changed)
    assert any(d.startswith(f"FLIPS[{key!r}]") for d in diffs)
    assert any(d.startswith("for_case(") for d in diffs)


# ── The command line ────────────────────────────────────────────────────────


def test_the_command_refuses_options_the_sweep_sets_itself(tmp_path):
    import discontinuity_draws as CLI

    with pytest.raises(SystemExit, match="itself"):
        CLI.main(
            [
                "record",
                str(tmp_path / "r"),
                "--set",
                "d0",
                "--cases",
                "step_time",
                "--run-option",
                "rtol=1e-3",
            ]
        )
    with pytest.raises(SystemExit, match="steady"):
        CLI.main(
            [
                "record",
                str(tmp_path / "r"),
                "--set",
                "d0",
                "--cases",
                "steady_counter_window",
                "--run-option",
                "max_steps=9",
            ]
        )


def test_draw_ranges_read_as_slices():
    import discontinuity_draws as CLI

    assert CLI._indices(None, 5) == [0, 1, 2, 3, 4]
    assert CLI._indices("2:4", 5) == [2, 3]
    assert CLI._indices(":2", 5) == [0, 1]
    assert CLI._indices("3:", 5) == [3, 4]
    with pytest.raises(SystemExit):
        CLI._indices("4:9", 5)


def test_a_record_selects_its_points():
    case = BY_NAME["step_clock"]
    every = D.select([case], "all")
    assert sum(len(p) for _, _, p in every.values()) == len(case._product())
    kept = D.select([case], "kept")
    assert sum(len(p) for _, _, p in kept.values()) == len(case.points())
    marked = D.select([case], "marked")
    assert {case.key(p) for _, _, ps in marked.values() for p in ps} == {
        k for k in case.known if "|converge" not in k
    }
    one = D.select([case], "all", "step_clock|rtol=1e-06,*")
    assert all(
        case.key(p).startswith("step_clock|rtol=1e-06,") for _, _, ps in one.values() for p in ps
    )


# ── The supervisor ──────────────────────────────────────────────────────────

FEW = "step_time|rtol=1e-06,grid=u4,*"


def _few():
    return D.select([BY_NAME["step_time"]], "all", FEW)


def test_a_record_runs_resumes_and_reruns_what_its_jobs_lost(tmp_path):
    root = tmp_path / "rec"
    rows = _few()
    n = sum(len(p) for _, _, p in rows.values())
    assert n >= 2
    out = D.run_record(root, rows, "runs1914", [0, 1], workers=1, chunk=2, log=lambda m: None)
    assert out == {"ran": 2, "lost": 0, "seconds": out["seconds"]}
    again = D.run_record(root, rows, "runs1914", [0, 1], workers=1, chunk=2, log=lambda m: None)
    assert again["ran"] == 0
    _, pts = ST.points(root, {"step_time": BY_NAME["step_time"]})
    assert {p.n for p in pts.values() if not p.converge} == {2}
    # The nightly's own run is draw 0.
    line = next(x for x in D.read_lines(root) if x["i"] == 0)
    keys = json.loads((root / "keys.json").read_text())[line["keys"]]
    for j, k in enumerate(keys):
        case = BY_NAME["step_time"]
        p = next(q for q in case._product() if case.key(q) == k)
        assert D.OUTCOME[line["o"][j]] == S.run_point(case, p).outcome


def test_a_job_past_its_memory_cap_loses_its_draw_and_a_retry_runs_it(tmp_path):
    root = tmp_path / "rec"
    rows = _few()
    out = D.run_record(
        root, rows, "runs1914", [0, 1], workers=1, chunk=2, job_gb=1e-6, log=lambda m: None
    )
    assert out["lost"] == 2
    _, pts = ST.points(root, {"step_time": BY_NAME["step_time"]})
    pt = next(p for p in pts.values() if not p.converge)
    assert pt.lost == 2 and pt.types == {("EXCEPTION", "memory"): 2}
    assert D.run_record(root, rows, "runs1914", [0, 1], workers=1, log=lambda m: None)["ran"] == 0
    out = D.run_record(
        root, rows, "runs1914", [0, 1], workers=1, retry_lost=True, log=lambda m: None
    )
    assert out["ran"] == 2 and out["lost"] == 0
    _, pts = ST.points(root, {"step_time": BY_NAME["step_time"]})
    assert all(p.lost == 0 and p.n == 2 for p in pts.values() if not p.converge)


def test_a_job_that_stalls_loses_its_draw(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "draw_cap", lambda case, n: 0.0)
    root = tmp_path / "rec"
    out = D.run_record(root, _few(), "runs1914", [0], workers=1, log=lambda m: None)
    assert out["lost"] == 1
    line = next(D.read_lines(root))
    assert line["lost"] == "job" and set(line["o"]) == {"T"}


def test_a_lost_line_never_lands_on_a_line_its_job_left_unfinished(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text(json.dumps({"i": 0}) + "\n" + '{"i": 1, "o": "PP')
    D._drop_unfinished(f)
    assert f.read_text() == json.dumps({"i": 0}) + "\n"
    D._drop_unfinished(tmp_path / "none.jsonl")


def test_a_draw_keeps_the_points_the_sweep_leaves_out():
    case = BY_NAME["pulse_clock"]
    assert case.exclude
    assert len(D.drawn(case, 1e-12).points()) == len(case._product()) > len(case.points())


# ── Identity ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "field", ["schema", "set", "build_id", "suite", "options", "env", "values"]
)
def test_a_record_holds_one_build_options_environment_and_suite(tmp_path, field):
    head = {k: "x" for k in D.IDENTITY} | {"values": ["0x0p+0"]}
    D.open_record(tmp_path, head)
    with pytest.raises(D.RecordError, match=field):
        D.open_record(tmp_path, {**head, field: "y"})


def test_lines_from_another_build_are_refused_unless_asked_for(tmp_path):
    case = BY_NAME["min_state"]
    root = _record(tmp_path, [case], {})
    f = root / "runs" / "x.jsonl"
    lines = f.read_text().splitlines()
    first = json.loads(lines[0])
    first["build_id"] = "other"
    f.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    with pytest.raises(D.RecordError, match="another build"):
        ST.points(root, {case.name: case})
    rec, _ = ST.points(root, {case.name: case}, allow_foreign=True)
    assert len(rec.foreign) == 1


def test_the_suite_digest_reads_every_module_that_decides_a_run(tmp_path):
    import shutil

    copy = tmp_path / "d"
    shutil.copytree(Path(D.__file__).parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    base = D.suite_digest(copy)
    assert base == D.suite_digest(Path(D.__file__).parent)
    (copy / "_cases" / "step.py").write_text((copy / "_cases" / "step.py").read_text() + "\n# x\n")
    assert D.suite_digest(copy) != base
    (copy / "_cases" / "step.py").write_text(
        (Path(D.__file__).parent / "_cases" / "step.py").read_text()
    )
    (copy / "_flipgen.py").write_text("# x\n")
    assert D.suite_digest(copy) == base


def test_options_are_kept_as_json_reads_them_back():
    head = D.header("d0", [0.0], {"sim": {"a": (1, 2)}, "run": {}}, [BY_NAME["step_time"]])
    assert head["options"] == {"sim": {"a": [1, 2]}, "run": {}}


# ── More of the comparison ──────────────────────────────────────────────────


def test_the_comparisons_other_lists():
    a = {
        "x|1": _pt("x|1", 0, 100, [100.0] * 100),
        "x|2": _pt("x|2", 5, 100),
        "x|3": _pt("x|3", 2, 100),
    }
    b = {
        "x|1": _pt("x|1", 0, 100, [100.0] * 99 + [600.0]),
        "x|2": _pt("x|2", 100, 100),
        "x|3": _pt("x|3", 0, 100),
    }
    b["x|2"].types.clear()
    b["x|2"].sigs.clear()
    b["x|2"].types[("TIMEOUT", None)] = 100
    b["x|2"].sigs["timeout"] = 100
    c = ST.compare(a, b, BY_NAME)
    assert [r["key"] for r in c["tail_reaches"]] == ["x|1"]
    assert [r["key"] for r in c["now_always_fail"]] == ["x|2"]
    assert [r["key"] for r in c["now_always_pass"]] == ["x|3"]
    assert {r["key"]: r["types"] for r in c["new_types"]} == {"x|2": ["TIMEOUT/None", "timeout"]}
    assert {r["key"] for r in c["gone_types"]} == {"x|2", "x|3"}
    # A tail that already reached half the allowance does not reach it anew.
    a2 = {"x|1": _pt("x|1", 0, 100, [100.0] * 99 + [550.0])}
    assert ST.compare(a2, {"x|1": b["x|1"]}, BY_NAME)["tail_reaches"] == []


def test_a_shift_in_the_tail_alone_is_reported():
    import random

    rng = random.Random(9)
    base = sorted(10 ** rng.uniform(0, 1) for _ in range(400))
    moved = [r * 1.5 for r in base[:392]] + [r * 6 for r in base[392:]]
    qa = ST.Point("x|1", "min_state", ratios=base).quantiles()
    qb = ST.Point("x|1", "min_state", ratios=moved).quantiles()
    assert qb["median"] / qa["median"] < 2 < qb["p99"] / qa["p99"]
    c = ST.compare({"x|1": _pt("x|1", 0, 400, base)}, {"x|1": _pt("x|1", 0, 400, moved)}, BY_NAME)
    assert [r["key"] for r in c["ratio_shift"]] == ["x|1"]


def test_the_pool_leaves_out_points_loud_in_either_record_and_convergence_rows():
    keys = [f"min_state[k={i}]|m" for i in range(300)]
    a = {k: _pt(k, 1 if i < 50 else 0, 480) for i, k in enumerate(keys)}
    b = {k: _pt(k, 1 if i < 50 else 0, 480) for i, k in enumerate(keys)}
    b[keys[0]] = _pt(keys[0], 300, 480)
    conv = _pt("min_state|converge,grid=u4,sens=none", 5, 480)
    conv.converge = True
    a[conv.key] = b[conv.key] = conv
    c = ST.compare(a, b, BY_NAME)
    assert c["pooled"]["suite"]["points"] == 299 and not c["pooled"]["suite"]["changed"]


def test_a_columns_k_is_its_own_when_a_record_is_rejudged(tmp_path):
    case = BY_NAME["min_state"]
    k = case.key(next(p for p in case.points() if p.sens))
    runs = {k: [("DIFF", None, 10.0, 1200.0, "columns 1.2e3x tol")] * 10}
    root = _record(tmp_path, [case], runs)
    looser_species = dataclasses.replace(
        case, judge=Judge(k_state=5e3, converge=False, why="a test")
    )
    assert ST.points(root, {case.name: looser_species})[1][k].passed == 0
    looser_cols = dataclasses.replace(case, judge=Judge(k_sens=5e3, converge=False, why="a test"))
    assert ST.points(root, {case.name: looser_cols})[1][k].passed == 10


def test_a_noreference_case_cannot_be_rejudged(tmp_path):
    case = BY_NAME["slide_pair_joint"]
    root = _record(tmp_path, [case], {})
    tighter = dataclasses.replace(case, judge=Judge(k_state=10.0, why="a test"))
    with pytest.raises(D.RecordError, match="invariants"):
        ST.points(root, {case.name: tighter})


def test_a_convergence_row_is_judged_only_at_draws_that_ran_its_whole_group(tmp_path):
    case = BY_NAME["step_time"]
    root = _record(tmp_path, [case], {})
    f = root / "runs" / "x.jsonl"
    lines = [json.loads(x) for x in f.read_text().splitlines()]
    base = next(x for x in lines if x["row"] == "step_time" and x["i"] == 9)
    keys = json.loads((root / "keys.json").read_text())[base["keys"]]
    group = case.groups(case.points(()))
    g, pts = next(iter(group.items()))
    drop = keys.index(case.key(pts[0]))
    keep = [j for j in range(len(keys)) if j != drop]
    short_keys = [keys[j] for j in keep]
    D.add_keys(root, [short_keys])
    base.update(
        keys=D.keys_id(short_keys),
        o="".join(base["o"][j] for j in keep),
        sr=[base["sr"][j] for j in keep],
        cr=[base["cr"][j] for j in keep],
        j="".join(base["j"][j] for j in keep),
        s=[base["s"][j] for j in keep],
        sub={},
        n={},
    )
    f.write_text("".join(json.dumps(x) + "\n" for x in lines))
    _, stats = ST.points(root, {case.name: case})
    assert stats[case.converge_key(g)].n == 9
    assert stats[case.key(pts[0])].n == 9


# ── More of the generator ───────────────────────────────────────────────────


def _band_section():
    return dataclasses.replace(_section(band=True), cases=("step_time",))


def _gen_case(tmp_path, monkeypatch, runs, case="step_time", band=True, carried=None, rule=None):
    sec = dataclasses.replace(_section(band=band), cases=(case,))
    monkeypatch.setattr(G, "I", _input(sec, carried=carried))
    monkeypatch.setitem(G.KIND_RULES, "t", rule or (lambda key, pt: "moved"))
    root = _record(tmp_path, [BY_NAME[case]], runs)
    return G.generate({"random:7:10": root}, {case: BY_NAME[case]})


def test_a_mark_must_fail_as_one_type_and_outside_the_band(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    runs = _fail_marks(case)
    two, near = list(runs)[:2]
    runs[two] = [("TIMEOUT", None, None, None, "")] + runs[two][1:]
    runs[near] = [("DIFF", None, 1200.0, None, "species 1.2e3x tol")] + runs[near][1:]
    g = _gen_case(tmp_path, monkeypatch, runs)
    assert any(p.startswith(two) and "failed as" in p for p in g.problems)
    assert any(p.startswith(near) and "within 1.5 times" in p for p in g.problems)


def test_a_near_mark_is_measured_and_named_by_its_failure(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    runs = _fail_marks(case)
    k = next(case.key(p) for p in case.points() if case.key(p) not in case.known)
    runs[k] = [("DIFF", None, 1300.0, None, "worst dX()/dc at t=1: 2 vs 1, 1.3e3x tol")] + [
        ("DIFF", None, 4000.0, None, "worst dX()/dc at t=1: 2 vs 1, 4e3x tol")
    ] * 9
    g = _gen_case(tmp_path, monkeypatch, runs)
    assert g.entries["t"][k] == (0, "nearmark_moved_1300")
    assert (
        "as little as 1300 times its tolerance against a median of 4000"
        in g.why["t"]["nearmark_moved_1300"]
    )


def test_carried_entries_the_record_contradicts_each_way(tmp_path, monkeypatch):
    a, b, c = _keys(3)
    runs = {a: [_pass()] * 10, b: [_short()] * 10, c: [_short()] + [_pass()] * 9}
    carried = {a: (0, "review_pass_weak"), b: (10, "carrier_x"), c: (5, "review_short")}
    g = _gen(tmp_path, monkeypatch, runs, carried=carried)
    assert any(p.startswith(a) and "failing every run" in p for p in g.problems)
    assert any(p.startswith(b) and "a carrier, but failed" in p for p in g.problems)
    assert any(p.startswith(c) and "a record measures" in p for p in g.problems)


def test_a_marked_convergence_row_is_not_refused(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    group = case.groups(case.points())
    g, pts = next((g, ps) for g, ps in group.items() if not ps[0].sens)
    runs = _fail_marks(case)
    for p, srat in zip(pts, [5.0, 4.0, 3.0, 700.0], strict=True):
        runs[case.key(p)] = [("PASS", None, srat, None, "")] * 10
    from _case import Known

    marked = dataclasses.replace(
        case, known={**case.known, case.converge_key(g): Known(1, reason="x")}
    )
    sec = dataclasses.replace(_section(), cases=("step_time",))
    monkeypatch.setattr(G, "I", _input(sec))
    monkeypatch.setitem(G.KIND_RULES, "t", lambda key, pt: "moved")
    root = _record(tmp_path, [marked], runs)
    gen = G.generate({"random:7:10": root}, {"step_time": marked})
    assert not [p for p in gen.problems if "convergence row" in p]


def test_regeneration_refuses_records_that_do_not_fit(tmp_path, monkeypatch):
    g = _gen(tmp_path / "a", monkeypatch, {})
    assert g.problems == []
    short = _record(tmp_path / "s", [BY_NAME["min_state"]], {})
    f = short / "runs" / "x.jsonl"
    f.write_text("".join(x + "\n" for x in f.read_text().splitlines() if '"i": 9,' not in x))
    gen = G.generate({"random:7:10": short}, {"min_state": BY_NAME["min_state"]})
    assert any("holds 9 runs of it, the section 10" in p for p in gen.problems)
    root = _record(tmp_path / "b", [BY_NAME["min_state"]], {}, set_name="random:7:9")
    gen = G.generate({"random:7:10": root}, {"min_state": BY_NAME["min_state"]})
    assert any("holds 'random:7:9'" in p for p in gen.problems)
    root = _record(tmp_path / "c", [BY_NAME["min_state"]], {})
    head = json.loads((root / "record.json").read_text())
    head["options"] = {"sim": {"jacobian": "fd"}, "run": {}}
    (root / "record.json").write_text(json.dumps(head))
    gen = G.generate({"random:7:10": root}, {"min_state": BY_NAME["min_state"]})
    assert any("solver options" in p for p in gen.problems)
    root2 = _record(tmp_path / "d", [BY_NAME["min_state"]], {})
    head = json.loads((root2 / "record.json").read_text())
    head["build_id"] = "other"
    (root2 / "record.json").write_text(json.dumps(head))
    for line_file in (root2 / "runs").glob("*.jsonl"):
        line_file.write_text(
            line_file.read_text().replace('"build_id": "b"', '"build_id": "other"')
        )
    gen = G.generate({"random:7:10": root, "other": root2}, {"min_state": BY_NAME["min_state"]})
    assert any("different builds" in p for p in gen.problems)


def test_a_lost_run_is_never_read_as_a_kind(tmp_path, monkeypatch):
    (a,) = _keys(1)
    runs = {a: [("TIMEOUT", "job", None, None, "the job made no progress")] + [_pass()] * 9}
    g = _gen(tmp_path, monkeypatch, runs)
    assert any(p.startswith(a) and "lost by their jobs" in p for p in g.problems)
    pt = ST.Point(a, "min_state", n=10, passed=9)
    pt.sigs["lost:job"] = 1
    for rule in G.KIND_RULES.values():
        assert rule(a, pt) is None


def test_part_rules_hold_each_kind_to_its_failure():
    def pt(key, sigs, passed=5, types=None):
        p = ST.Point(key, _case(key), n=10, passed=passed)
        p.sigs.update(sigs)
        for t in types or [("DIFF", None)]:
            p.types[t] += 1
        return p

    def _case(key):
        return key.split("|", 1)[0].split("[", 1)[0]

    k1 = "event_clock_reset[w=4.0]|rtol=1e-12,grid=u31,sens=kx+kc+c+w+tau"
    assert G.kind_1915_1(k1, pt(k1, {"tol:dX()/dkc@x": 3})) == "short_edge"
    k2 = "event_clock_reset|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau"
    assert G.kind_1915_1(k2, pt(k2, {"tol:dX()/dw": 3})) == "residue"
    assert G.kind_1915_1(k2, pt(k2, {"tol:X()": 3})) == "located"
    assert G.kind_1915_1(k2, pt(k2, {"short_row": 3})) == "short"
    assert G.kind_1915_1(k2, pt(k2, {"timeout": 3})) is None
    k3 = "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c"
    assert G.kind_1915_2(k3, pt(k3, {"tol:dX()/dk_clock": 3})) == "k_clock"
    assert G.kind_1915_2(k3, pt(k3, {"timeout": 3})) == "weak"
    two = [("TIMEOUT", None), ("EXCEPTION", "solver")]
    assert (
        G.kind_1915_2(k3, pt(k3, {"timeout": 5, "stall": 5}, passed=0, types=two)) == "weak_type"
    )
    strong = k3.replace("a=0.97,b=-0.015", "a=1.1,b=0.05")
    assert (
        G.kind_1915_2(strong, pt(strong, {"timeout": 5, "conv": 5}, passed=0, types=two)) is None
    )
    k4 = "slide_time[b=8.0]|rtol=1e-12,grid=u31,sens=none"
    assert G.kind_1915_3(k4, pt(k4, {"conv": 3})) == "time_slide"
    assert G.kind_1915_3(k4, pt(k4, {"tol:X()": 3})) is None
    k5 = "slide_exit|rtol=1e-12,grid=u31,sens=none"
    assert G.kind_1915_3(k5, pt(k5, {"tol:X()": 3})) == "exit_offset"
    k6 = "slide_exit[p2=0.02]|rtol=1e-10,grid=u31,sens=p1+p2+cY+k"
    assert G.kind_1915_3(k6, pt(k6, {"conv": 3})) == "refusal_conv"
    k7 = "parked_event_onto[q=1.0]|rtol=1e-12,grid=u4,sens=none"
    assert (
        G.kind_1915_3(
            k7,
            pt(
                k7,
                {"tol:Y()": 9, "conv": 1},
                passed=0,
                types=[("DIFF", None), ("EXCEPTION", "solver")],
            ),
        )
        == "onto_type"
    )
    assert G.kind_1915_3(k7, pt(k7, {"tol:Y()": 3})) == "onto_short"
    assert G.kind_1915_3(k5, pt(k5, {"conv": 1})) == "exit_conv"
    k9 = "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none"
    assert G.kind_1915_3(k9, pt(k9, {"conv": 4, "tol:X()": 4})) == "time_slide_exit"
    assert G.kind_1915_3(k9, pt(k9, {"conv": 4, "tol:dX()/dk": 4})) is None
    err = [("DIFF", None), ("EXCEPTION", "solver")]
    assert (
        G.kind_1915_3(k7, pt(k7, {"tol:Y()": 9, "cverr": 1}, passed=0, types=err)) == "onto_type"
    )
    assert G.kind_1915_3(k7, pt(k7, {"tol:dY()/dq": 9, "cverr": 1}, passed=0, types=err)) is None
    k8 = "slide_curved|rtol=1e-12,grid=u4,sens=none"
    assert (
        G.kind_1915_3(k8, pt(k8, {"timeout": 5, "conv": 5}, passed=0, types=two)) == "chatter_type"
    )


def test_every_kind_override_names_its_kind_and_what_its_runs_showed():
    kinds = {w for sec in I.SECTIONS for w in sec.why}
    for key, (kind, why) in I.KIND_OVERRIDES.items():
        assert kind in kinds and len(why) > 30, key
        assert _flips.ALL[key][1] == kind, key
        assert key not in I.CARRIED and key not in I.NEAR_TEXT


def test_check_reads_the_kinds_texts_too():
    text = Path(_flips.__file__).read_text()
    kind = next(iter(_flips.WHY))
    changed = text + f"\nWHY[{kind!r}] = 'another text'\n"
    assert any(d.startswith(f"WHY[{kind!r}]") for d in G.check(changed))


# ── Review round 2 ──────────────────────────────────────────────────────────


def _die(spec):
    """A job that dies at once, as a crash would."""
    import os

    os._exit(1)


def test_a_dead_job_has_its_draw_recorded_as_lost(tmp_path):
    root = tmp_path / "rec"
    out = D.run_record(
        root, _few(), "runs1914", [0, 1], workers=1, chunk=2, log=lambda m: None, target=_die
    )
    assert out == {"ran": 2, "lost": 2, "seconds": out["seconds"]}
    assert {x["lost"] for x in D.read_lines(root)} == {"dead"}


def test_a_flip_selection_is_the_cases_flips():
    case = BY_NAME["coupling_step"]
    chosen = {case.key(p) for _, _, ps in D.select([case], "flips").values() for p in ps}
    assert chosen == {
        k for k in _flips.ALL if k.split("|", 1)[0].split("[", 1)[0] == "coupling_step"
    }


def test_options_reach_a_steady_states_simulator(monkeypatch):
    seen = []
    real = S.bngsim.Simulator

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(S.bngsim, "Simulator", spy)
    case = BY_NAME["steady_counter_window"]
    p = case.points()[0]
    S.run_point(case, p, options=S.Options(sim={"jacobian": "fd"}))
    assert seen and seen[-1].get("jacobian") == "fd"


def test_a_columns_fraction_of_the_allowance_is_over_its_own_k(tmp_path):
    case = BY_NAME["min_state"]
    k = case.key(next(p for p in case.points() if p.sens))
    runs = {k: [("PASS", None, 10.0, 500.0, "")] * 10}
    split = dataclasses.replace(case, judge=Judge(k_sens=2000.0, converge=False, why="a test"))
    root = _record(tmp_path, [split], runs)
    pt = ST.points(root, {case.name: split})[1][k]
    assert pt.fracs == [0.25] * 10


def test_a_convergence_row_reads_no_ratio_from_a_run_that_raised(tmp_path):
    case = BY_NAME["step_time"]
    group = case.groups(case.points())
    g, pts = next((g, ps) for g, ps in group.items() if not ps[0].sens)
    runs = {}
    for p, srat in zip(pts, [5.0, 4.0, 3.0, 700.0], strict=True):
        runs[case.key(p)] = [("PASS", None, srat, None, "")] * 10
    runs[case.key(pts[-1])] = [("EXCEPTION", "solver", 700.0, None, "CV_ERR_FAILURE")] * 10
    _, stats = ST.points(_record(tmp_path, [case], runs), {case.name: case})
    assert stats[case.converge_key(g)].outcomes == {"PASS": 10}


def test_the_convergence_check_leaves_out_what_the_case_itself_excludes(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    group = case.groups(case.points())
    g, pts = next((g, ps) for g, ps in group.items() if not ps[0].sens)
    runs = _fail_marks(case)
    for p, srat in zip(pts, [5.0, 4.0, 3.0, 700.0], strict=True):
        runs[case.key(p)] = [("PASS", None, srat, None, "")] * 10
    left_out = dataclasses.replace(case, exclude={case.key(pts[-1]): "left out by the case"})
    sec = dataclasses.replace(_section(), cases=("step_time",))
    monkeypatch.setattr(G, "I", _input(sec))
    monkeypatch.setitem(G.KIND_RULES, "t", lambda key, pt: "moved")
    root = _record(tmp_path, [left_out], runs)
    gen = G.generate({"random:7:10": root}, {"step_time": left_out})
    assert not [p for p in gen.problems if "convergence row" in p]


def test_part_rules_refuse_failures_their_texts_do_not_name():
    def pt(key, sigs, passed=5, types=None):
        p = ST.Point(key, "x", n=10, passed=passed)
        p.sigs.update(sigs)
        for t in types or [("DIFF", None)]:
            p.types[t] += 1
        return p

    k1 = "slide_species[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none"
    assert G.kind_1915_3(k1, pt(k1, {"conv": 2})) == "slide_end_conv"
    assert G.kind_1915_3(k1, pt(k1, {"tol:X()": 2})) is None
    k2 = "slide_exit[p2=0.02]|rtol=1e-10,grid=u31,sens=p1+p2+cY+k"
    assert G.kind_1915_3(k2, pt(k2, {"tol:dX()/dk": 2})) is None
    k3 = "slide_curved|rtol=1e-12,grid=u4,sens=none"
    two = [("TIMEOUT", None), ("DIFF", None)]
    assert G.kind_1915_3(k3, pt(k3, {"timeout": 5, "tol:X()": 5}, passed=0, types=two)) is None
    k4 = "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c"
    stall_short = [("EXCEPTION", "SimulationError"), ("DIFF", None)]
    assert (
        G.kind_1915_2(k4, pt(k4, {"stall": 9, "short_row": 1}, passed=0, types=stall_short))
        == "weak_type"
    )
    assert G.kind_1915_2(k4, pt(k4, {"stall": 9, "conv": 1}, passed=0, types=stall_short)) is None


def test_a_near_mark_says_how_many_of_its_runs_its_ratio_judged(tmp_path, monkeypatch):
    case = BY_NAME["step_time"]
    runs = _fail_marks(case)
    k = next(case.key(p) for p in case.points() if case.key(p) not in case.known)
    runs[k] = [_short()] * 6 + [
        ("DIFF", None, 1300.0, None, "worst dX()/dc at t=1: 2 vs 1, 1e3x tol")
    ] * 4
    gen = _gen_case(
        tmp_path,
        monkeypatch,
        runs,
        rule=lambda key, pt: "moved" if "short_row" not in pt.sigs else "short",
    )
    assert gen.entries["t"][k] == (0, "nearmark_moved_1300")
    text = gen.why["t"]["nearmark_moved_1300"]
    assert "4 of them with #1998's moved state" in text and "over those 4" in text


def test_a_point_whose_runs_failed_two_ways_is_named_for_both():
    def pt(key, sigs):
        p = ST.Point(key, "x", n=10, passed=4)
        p.sigs.update(sigs)
        p.types[("DIFF", None)] = sum(sigs.values())
        return p

    key = "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=aligned31,sens=kx"
    assert G.kind_1915_2(key, pt(key, {"tol:dX()/dw@x": 5, "short_row": 1})) == "moved+short"
    assert G.kind_1915_2(key, pt(key, {"tol:dX()/dw@x": 1, "short_row": 5})) == "short+moved"
    assert G.kind_1915_2(key, pt(key, {"short_row": 6})) == "short"
    why = {
        "short": "on the runs that failed, its row came back short",
        "moved": "on the runs that failed, a moved state",
    }
    assert G.mixed_why("moved+short", why) == (
        "on most of the runs that failed, a moved state; on the others, its row came back short"
    )
    assert G.mixed_why("moved+lost", why) is None
    assert G.mixed_why("moved+short", {**why, "short": "passed all, but"}) is None


def test_a_mixed_kind_gets_its_joined_text_in_the_table(tmp_path, monkeypatch):
    a, b = _keys(2)
    runs = {
        a: [_short()] * 3
        + [("DIFF", None, 2e3, None, "worst dX()/dk at t=1: 2 vs 1, 2e3x tol")]
        + [_pass()] * 6
    }
    sec = dataclasses.replace(
        _section(),
        why={
            "short": "on the runs that failed, its row came back short",
            "moved": "on the runs that failed, a moved state",
        },
    )
    monkeypatch.setattr(G, "I", _input(sec))
    monkeypatch.setitem(
        G.KIND_RULES,
        "t",
        lambda key, pt: G._most(pt, lambda s: "short" if s == "short_row" else "moved"),
    )
    root = _record(tmp_path, [BY_NAME["min_state"]], runs)
    g = G.generate({"random:7:10": root}, {"min_state": BY_NAME["min_state"]})
    assert g.problems == [] and g.entries["t"] == {a: (6, "short+moved")}
    assert g.why["t"]["short+moved"].startswith(
        "on most of the runs that failed, its row came back short; on the others, a moved"
    )


def test_most_names_every_kind_by_its_runs_and_refuses_what_it_cannot():
    def pt(sigs):
        p = ST.Point("x|1", "x", n=20, passed=0)
        p.sigs.update(sigs)
        return p

    def run(s):
        return {"short_row": "short", "tol:dX/dw": "moved", "tol:dY/dw": "moved"}.get(s)

    # A kind spread over two signatures is summed: 3 + 3 moved runs beat 5 short.
    assert G._most(pt({"tol:dX/dw": 3, "tol:dY/dw": 3, "short_row": 5}), run) == "moved+short"
    # A run no rule names leaves the point unnamed, beside named ones too.
    assert G._most(pt({"short_row": 5, "timeout": 1}), run) is None
    # A tie names no kind as most.
    assert G._most(pt({"short_row": 3, "tol:dX/dw": 3}), run) is None
    assert G._most(pt({}), run) is None


def test_a_mixed_kind_no_text_joins_is_a_problem(tmp_path, monkeypatch):
    (a,) = _keys(1)
    runs = {a: [_short()] * 3 + [("TIMEOUT", None, None, None, "")] + [_pass()] * 6}
    sec = dataclasses.replace(
        _section(),
        why={"short": "on the runs that failed, its row came back short", "stall": "a stall"},
    )
    monkeypatch.setattr(G, "I", _input(sec))
    monkeypatch.setitem(
        G.KIND_RULES,
        "t",
        lambda key, pt: G._most(pt, lambda s: "short" if s == "short_row" else "stall"),
    )
    root = _record(tmp_path, [BY_NAME["min_state"]], runs)
    g = G.generate({"random:7:10": root}, {"min_state": BY_NAME["min_state"]})
    assert a not in g.entries["t"]
    assert any(p.startswith(a) and "which no text joins" in p for p in g.problems)


# ── #2037: #1912's and #1913's cases ────────────────────────────────────────


def _pt12(key, sigs, passed=5, types=None):
    p = ST.Point(key, key.split("|", 1)[0].split("[", 1)[0], n=10, passed=passed)
    p.sigs.update(sigs)
    for t in types or [("DIFF", None)]:
        p.types[t] += 1
    return p


def test_1912s_rule_names_clock_steps_kinds_by_tolerance_and_grid():
    k10 = "clock_step[a=2.5,b=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c"
    u10 = k10.replace("aligned31", "u31")
    u4 = k10.replace("aligned31", "u4")
    k12 = k10.replace("1e-10", "1e-12")
    rule = G.KIND_RULES["1912"]
    assert rule is G.kind_1912
    assert G.kind_1912(k10, _pt12(k10, {"short_row": 3})) == "short"
    assert G.kind_1912(k10, _pt12(k10, {"late_row": 3})) == "short"
    # A column off past the crossing is #1984's lost jump where the grid's
    # check catches a short row, and either where a uniform grid's does not.
    assert G.kind_1912(k10, _pt12(k10, {"tol:dX()/dc": 3})) == "lost1984"
    assert G.kind_1912(k10, _pt12(k10, {"tol:dX()/dk_clock@x": 3})) == "lost1984"
    assert G.kind_1912(u10, _pt12(u10, {"tol:dX()/dc": 3})) == "lost1984_or_short"
    assert G.kind_1912(u4, _pt12(u4, {"tol:dX()/dc": 3})) == "lost1984_or_short"
    # At rtol 1e-12 the k_clock column is #1985's; another column is not.
    assert G.kind_1912(k12, _pt12(k12, {"tol:dX()/dk_clock@x": 3})) == "k_clock"
    assert G.kind_1912(k12, _pt12(k12, {"tol:dY()/dk_clock": 3})) == "k_clock"
    # On the uniform grid a k_clock column off the crossing's row may be a row a
    # few ulps short holding it past (#1799); at the crossing it is #1985's.
    u12 = u10.replace("1e-10", "1e-12")
    assert G.kind_1912(u12, _pt12(u12, {"tol:dX()/dk_clock": 3})) == "k_clock_or_short"
    assert G.kind_1912(u12, _pt12(u12, {"tol:dX()/dk_clock@x": 3})) == "k_clock"
    assert G.kind_1912(u12, _pt12(u12, {"tol:dX()/dc": 3})) == "c_floor"
    # Its c column there is the same floor, not a lost jump; another, nothing.
    assert G.kind_1912(k12, _pt12(k12, {"tol:dX()/dc@x": 3})) == "c_floor"
    assert G.kind_1912(k12, _pt12(k12, {"tol:dY()/dc": 3})) == "c_floor"
    assert G.kind_1912(k12, _pt12(k12, {"tol:dX()/dkx": 3})) is None
    # A c column past the floor's size is no floor: left for a hand read.
    big = _pt12(k12, {"tol:dX()/dc@x": 3})
    big.ratios = [150.0, 2.7e10]
    assert G.kind_1912(k12, big) is None
    big.ratios = [150.0, 190.9]
    assert G.kind_1912(k12, big) == "c_floor"
    assert G.kind_1912(k12, _pt12(k12, {"short_row": 5, "tol:dX()/dk_clock@x": 2})) == (
        "short+k_clock"
    )
    assert G.kind_1912(k12, _pt12(k12, {"short_row": 2, "tol:dX()/dk_clock@x": 5})) == (
        "k_clock+short"
    )
    # A failure no text names is left unnamed: a finding, not an entry.
    assert G.kind_1912(k10, _pt12(k10, {"tol:X()": 3})) is None
    assert G.kind_1912(k10, _pt12(k10, {"cverr": 3})) is None
    assert G.kind_1912(k10, _pt12(k10, {"lost:job": 1, "short_row": 3})) is None


def test_1912s_rule_names_the_weak_clocks_kinds_by_case():
    step = "clock_step_weak[a=3.0,b=0.08]|rtol=1e-06,grid=u4,sens=kx+k_clock"
    saw = step.replace("clock_step_weak", "clock_sawtooth_weak")
    tri = step.replace("clock_step_weak", "clock_triangle_weak")
    plain = "clock_sawtooth_weak[a=3.0,b=0.001]|rtol=1e-09,grid=u4,sens=none"
    assert G.kind_1912(step, _pt12(step, {"tol:dX()/dk_clock": 3})) == "weak_twice"
    assert G.kind_1912(saw, _pt12(saw, {"tol:dY()/dk_clock": 3})) == "weak_cols"
    # The triangle's columns are not known to go wrong: unnamed.
    assert G.kind_1912(tri, _pt12(tri, {"tol:dX()/dk_clock": 3})) is None
    # Only the k_clock column is named.
    assert G.kind_1912(saw, _pt12(saw, {"tol:dX()/dkx": 3})) is None
    for sig in ("timeout", "stall", "cverr", "conv"):
        assert G.kind_1912(tri, _pt12(tri, {sig: 3})) == "weak_stall"
    assert G.kind_1912(saw, _pt12(saw, {"timeout": 2, "tol:dX()/dk_clock": 5})) == (
        "weak_cols+weak_stall"
    )
    assert G.kind_1912(plain, _pt12(plain, {"tol:Y()": 3})) == "weak_plain"
    # A species off in a run with columns is not the plain run's kind.
    assert G.kind_1912(saw, _pt12(saw, {"tol:Y()": 3})) is None
    assert G.kind_1912(plain, _pt12(plain, {"short_row": 3})) is None


def test_1912s_rule_names_no_kind_in_the_other_cases():
    for c in ("time_window", "decay_bend", "event_row_short", "clock_sawtooth_literal"):
        key = f"{c}|rtol=1e-10,grid=u4,sens=none"
        for sig in ("short_row", "tol:X()", "timeout", "tol:dX()/dk_clock"):
            assert G.kind_1912(key, _pt12(key, {sig: 3})) is None, (c, sig)


def test_1912s_section_is_measured_on_1915s_runs_with_its_texts():
    sec = next(s for s in I.SECTIONS if s.name == "1912")
    assert sec.set == "runs1915" and sec.runs_name == "RUNS_1915" and sec.band
    assert sec.flips_name == "FLIPS_1912"
    covered = {c for s in I.SECTIONS for c in s.cases}
    assert covered == set(BY_NAME), set(BY_NAME) - covered
    assert sum(len(s.cases) for s in I.SECTIONS) == len(BY_NAME)
    assert len(sec.cases) == 24
    why = {k: v for s in I.SECTIONS for k, v in s.why.items()}
    for kind in ("short", "k_clock", *sec.why):
        assert why[kind].startswith(G.ON_FAILED), kind
    for kind in ("weak_twice", "weak_cols", "weak_stall", "weak_plain"):
        assert "#1779" in sec.why[kind], kind
    for kind in ("weak_twice", "weak_cols"):
        assert "with no error" in sec.why[kind], kind


def test_2046s_section_is_measured_on_1915s_runs_in_a_dict_of_its_own():
    """#2046's part 1: the contract's gap cases, on #1915's 480 runs, band
    included, their flips in ``FLIPS_2046`` and through it in ``ALL``."""
    sec = next(s for s in I.SECTIONS if s.name == "2046-1")
    assert sec.set == "runs1915" and sec.runs_name == "RUNS_1915" and sec.band
    assert sec.flips_name == "FLIPS_2046"
    from _cases import gap

    assert set(sec.cases) == {c.name for c in gap.CASES}
    for k in _flips.FLIPS_2046:
        assert _flips.ALL[k][2] == _flips.RUNS_1915, k


def test_2046s_part_2_is_measured_on_1915s_runs_in_a_dict_of_its_own():
    """#2046's part 2: its eleven cases, on #1915's 480 runs, band included,
    their flips in ``FLIPS_2046_2`` and through it in ``ALL``."""
    sec = next(s for s in I.SECTIONS if s.name == "2046-2")
    assert sec.set == "runs1915" and sec.runs_name == "RUNS_1915" and sec.band
    assert sec.flips_name == "FLIPS_2046_2"
    from _cases import gap2

    assert set(sec.cases) == {c.name for c in gap2.CASES}
    for k in _flips.FLIPS_2046_2:
        assert _flips.ALL[k][2] == _flips.RUNS_1915, k
        assert k.split("|")[0].split("[")[0] in sec.cases, k


def test_2046s_part_2_rule_holds_each_kind_to_its_failure():
    """#2046 part 2's kinds, read run by run: #1799's short row on a
    sensitivity run; at ``joint_pair``'s tie p's and q's columns refused, and
    c1's and c2's returned (with some runs refusing them as owed) or refused as
    during the run; at the event and product ties the tie missed on some runs;
    ``periodic_clock``'s X off. Anything else is a finding, not a kind."""

    def pt(key, sigs, passed=5, types=(("DIFF", None),)):
        p = ST.Point(key, key.split("|", 1)[0].split("[", 1)[0], n=10, passed=passed)
        p.sigs.update(sigs)
        for t in types:
            p.types[t] += 1
        return p

    k = G.kind_2046_2
    refused = "UNSUPPORTED:SensitivityRefusedForParametersError"
    during = "UNSUPPORTED:SensitivityRefusedDuringRunError"
    pq = "joint_pair|rtol=1e-12,grid=u4,sens=p+q"
    assert k(pq, pt(pq, {refused: 3})) == "pq_refused"
    assert k(pq, pt(pq, {during: 2, refused: 1})) == "pq_refused"
    assert k(pq, pt(pq, {refused: 3, "short_row": 1})) == "pq_refused+short"
    assert k(pq, pt(pq, {"late_row": 1})) is None
    assert k(pq, pt(pq, {"owed_returned": 1})) is None
    off = "joint_pair[c2=2.05]|rtol=1e-12,grid=u4,sens=p+q"
    assert k(off, pt(off, {refused: 1})) is None  # off the tie p and q are owed and given
    assert k(off, pt(off, {"short_row": 1})) == "short"
    cc = "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=u4,sens=c1+c2"
    assert k(cc, pt(cc, {"owed_returned": 4})) == "tie_returned"
    assert k(cc, pt(cc, {"owed_returned": 4}, passed=0)) is None  # no run refused as owed
    assert k(cc, pt(cc, {"owed_returned": 3, during: 1})) == "tie_returned+tie_during"
    assert k(cc, pt(cc, {refused: 1})) is None
    for key in (
        "state_event_tie|rtol=1e-12,grid=u4,sens=tau+k+th",
        "state_time_and|rtol=1e-12,grid=aligned2,sens=thr+k+th",
    ):
        assert k(key, pt(key, {"owed_returned": 4})) == "tie_missed"
        assert k(key, pt(key, {"owed_returned": 4}, passed=0)) is None
    tsum = "state_time_sum|rtol=1e-12,grid=u4,sens=thr+k+th"
    assert k(tsum, pt(tsum, {"owed_returned": 1})) is None
    clock = "periodic_clock|rtol=1e-06,grid=aligned2,sens=none"
    assert k(clock, pt(clock, {"tol:X()@x": 4})) == "window"
    assert k(clock, pt(clock, {"timeout": 1})) is None
    assert k(clock, pt(clock, {"short_row": 1})) is None  # a plain run's row
    plain_short = "surface_start|rtol=1e-12,grid=u4,sens=k0+k1"
    assert k(plain_short, pt(plain_short, {"tol:Y()": 1})) is None
    assert G.KIND_RULES["2046-2"] is G.kind_2046_2
    why = next(s for s in I.SECTIONS if s.name == "2046-2").why
    for kind in ("pq_refused", "tie_returned", "tie_during", "tie_missed", "window"):
        assert why[kind].startswith(G.ON_FAILED), kind


def test_a_near_miss_is_read_against_each_runs_own_allowance():
    """#2037: ``clock_step`` holds species to k_state = 1e3 and columns to
    k_sens = 50. A run's column ratio of 45 is 0.9 of its allowance: near,
    though under a tenth of the larger k; a mark failing at 70 is within 1.5
    times of its allowance, and one at 80 is not."""

    def pt(cols, failed=0, state=1.0):
        p = ST.Point("x|1", "clock_step", n=len(cols), passed=len(cols) - failed, k=1e3)
        p.ratios = [max(state, c) for c in cols]
        p.fracs = [max(state / 1e3, c / 50.0) for c in cols]
        return p

    assert G.near(pt([45.0] * 10), band=True) == (45.0, 45.0)
    assert G.near(pt([45.0] * 10), band=False) is None  # its median is high
    assert G.near(pt([5.0] * 9 + [45.0]), band=False) == (45.0, 5.0)
    assert G.near(pt([5.0] * 9 + [20.0]), band=True) is None  # 0.4 of 50
    # A species ratio of 600 is 0.6 of k_state: under the band, beside columns at 5.
    assert G.near(pt([5.0] * 10, state=600.0), band=True) is None
    assert G.near_mark(pt([70.0] + [90.0] * 9, failed=10)) == (70.0, 90.0)
    assert G.near_mark(pt([80.0] * 10, failed=10)) is None


def test_1914s_rule_names_a_point_that_failed_two_ways_for_both():
    """#2037: on #1915's runs a #1914 point failed as #1799's short row on 9
    runs and as #2000's lost w column on 1; the rule reads each run, most
    first, and a run it cannot name leaves the point unnamed."""
    lost_key = "pulse_clock[T0=-49.95]|rtol=1e-10,grid=aligned31,sens=w"
    moved_key = "step_clock[k1=30.0]|rtol=1e-12,grid=aligned2,sens=k0"
    assert G.kind_1914(lost_key, _pt12(lost_key, {"short_row": 9, "tol:dY()/dw": 1})) == (
        "short+lost"
    )
    assert G.kind_1914(moved_key, _pt12(moved_key, {"tol:dX()/dk1": 5, "short_row": 2})) == (
        "moved+short"
    )
    assert G.kind_1914(moved_key, _pt12(moved_key, {"late_row": 3})) == "short"
    plain = "pulse_clock[c=12.5]|rtol=1e-12,grid=u4,sens=none"
    assert G.kind_1914(plain, _pt12(plain, {"cverr": 3, "short_row": 1})) == "plain1996+short"
    assert G.kind_1914(moved_key, _pt12(moved_key, {"short_row": 3, "timeout": 1})) is None
    assert G.kind_1914(moved_key, _pt12(moved_key, {"short_row": 2, "tol:dX()/dk1": 2})) is None
    # The texts of #1914's kinds a mixed kind joins all open alike.
    why = {k: v for s in I.SECTIONS for k, v in s.why.items()}
    for kind in ("short", "lost", "moved", "abs", "plain1996", "short_past"):
        assert why[kind].startswith(G.ON_FAILED), kind


def test_a_near_miss_reports_the_run_nearest_its_own_allowance():
    """A species ratio of 600 is 0.6 of k_state; a column ratio of 45 is 0.9 of
    k_sens = 50. The near miss is the column's run, and its ratio is 45."""
    p = ST.Point("x|1", "clock_step", n=10, passed=10, k=1e3)
    runs = [(600.0, 5.0), (1.0, 45.0)] + [(1.0, 5.0)] * 8
    p.ratios = [max(s, c) for s, c in runs]
    p.fracs = [max(s / 1e3, c / 50.0) for s, c in runs]
    assert G.near(p, band=False) == (45.0, 5.0)


def test_check_names_a_changed_count_of_1912s_cases():
    text = Path(_flips.__file__).read_text()
    key = next(iter(_flips.FLIPS_1912))
    passed, kind = _flips.FLIPS_1912[key]
    changed = text + f"\nFLIPS_1912[{key!r}] = ({passed - 1}, {kind!r})\n"
    assert any(d.startswith(f"FLIPS_1912[{key!r}]") for d in G.check(changed))


def test_check_names_a_changed_count_of_2046s_cases():
    """The check reads every section's dict, ``FLIPS_2046`` among them, not a
    fixed list of names."""
    text = Path(_flips.__file__).read_text()
    key = next(iter(_flips.FLIPS_2046))
    passed, kind = _flips.FLIPS_2046[key]
    changed = text + f"\nFLIPS_2046[{key!r}] = ({passed - 1}, {kind!r})\n"
    assert any(d.startswith(f"FLIPS_2046[{key!r}]") for d in G.check(changed))
    key = next(iter(_flips.FLIPS_2046_2))
    passed, kind = _flips.FLIPS_2046_2[key]
    changed = text + f"\nFLIPS_2046_2[{key!r}] = ({passed - 1}, {kind!r})\n"
    assert any(d.startswith(f"FLIPS_2046_2[{key!r}]") for d in G.check(changed))


def test_2046s_rule_holds_each_kind_to_its_failure():
    """#2046 part 1's kinds: #1799's short row; X's own column on the clamp's
    and the abs's difference quotient (#2081), alone or beside short rows; and
    ``log_surface``'s columns failing every run as two types, where D8 owes its
    refusal. Anything else is a finding, not a kind."""

    def pt(key, sigs, passed=5, types=(("DIFF", None),)):
        p = ST.Point(key, key.split("|", 1)[0].split("[", 1)[0], n=10, passed=passed)
        p.sigs.update(sigs)
        for t in types:
            p.types[t] += 1
        return p

    guard = "guard_pow|rtol=1e-12,grid=aligned2,sens=kd+x0"
    assert G.kind_2046_1(guard, pt(guard, {"short_row": 1})) == "short"
    assert G.kind_2046_1(guard, pt(guard, {"late_row": 1})) is None
    plain = guard.replace("sens=kd+x0", "sens=none")
    assert G.kind_2046_1(plain, pt(plain, {"short_row": 1})) is None
    assert G.kind_2046_1(guard, pt(guard, {"tol:dX()/dkd": 1})) is None
    assert G.kind_2046_1(guard, pt(guard, {"short_row": 10}, passed=0)) is None
    for name in ("clamp_pow", "abs_pow"):
        k = f"{name}[kd=0.4]|rtol=1e-10,grid=u31,sens=kd+x0"
        assert G.kind_2046_1(k, pt(k, {"tol:dX()/dkd": 1})) == "dq_column"
        assert G.kind_2046_1(k, pt(k, {"short_row": 15, "tol:dX()/dkd": 1})) == "short_or_dq"
        # The texts say one run: two are a finding.
        assert G.kind_2046_1(k, pt(k, {"tol:dX()/dkd": 2})) is None
        assert G.kind_2046_1(k, pt(k, {"short_row": 15, "tol:dX()/dkd": 2})) is None
        assert G.kind_2046_1(k, pt(k, {"tol:dY()/dkd": 1})) is None
        assert G.kind_2046_1(k, pt(k, {"tol:dX()/dkd": 1, "tol:dY()/dkd": 1})) is None
        assert G.kind_2046_1(k, pt(k, {"tol:dX()/dx0": 1})) is None
        assert G.kind_2046_1(k, pt(k, {"timeout": 1})) is None
    log = "log_surface|rtol=1e-08,grid=u31,sens=kd+x0"
    two = (("EXCEPTION", "SimulationError"), ("EXCEPTION", "solver"))
    sigs = {"EXCEPTION:SimulationError": 7, "conv": 2, "stall": 1}

    def d8(key, sigs=sigs, passed=0, types=two, note="CVODES returned ... that does not span it"):
        p = pt(key, sigs, passed=passed, types=types)
        if note is not None:
            p.example["EXCEPTION:SimulationError"] = note
        return p

    assert G.kind_2046_1(log, d8(log)) == "d8_type"
    # Held to the run.failed its text names, and with no note to read, not named.
    assert G.kind_2046_1(log, d8(log, note="the state has come to rest on the surface")) is None
    assert G.kind_2046_1(log, d8(log, note=None)) is None
    assert G.kind_2046_1(log, d8(log, types=two[:1])) is None
    assert G.kind_2046_1(log, d8(log, sigs={**sigs, "timeout": 1})) is None
    assert G.kind_2046_1(log, d8(log, passed=3)) is None
    other = log.replace("log_surface", "guard_pow")
    assert G.kind_2046_1(other, d8(other)) is None
    why = {k: v for s in I.SECTIONS for k, v in s.why.items()}
    for kind in ("short", "dq_column", "short_or_dq", "d8_type", "carrier_floor"):
        assert kind in why, kind
    assert G.KIND_RULES["2046-1"] is G.kind_2046_1


def test_the_near_rules_take_the_median_and_the_lowest_run_by_allowance():
    """Columns held to k_sens = 50 beside species to 1e3. A point whose species
    lead its ratios and whose columns lead its allowance is read by the
    allowance: its median there (0.6) is within two thirds of its nearest run
    (0.92), though its median ratio (100) is past two thirds of that run's 46.
    A mark failing every run is near by its run at 1.45 of its allowance (a
    species ratio of 1450), not by its lowest ratio (a column at 76, 1.52)."""

    def point(runs, passed):
        p = ST.Point("x|1", "clock_step", n=len(runs), passed=passed, k=1e3)
        p.ratios = [max(s, c) for s, c in runs]
        p.fracs = [max(s / 1e3, c / 50.0) for s, c in runs]
        return p

    near = point([(100.0, 30.0)] * 3 + [(1.0, 46.0), (1.0, 5.0)], passed=5)
    assert G.near(near, band=False) == (46.0, 100.0)
    mark = point([(1.0, 76.0), (1450.0, 1.0), (1.0, 90.0)], passed=0)
    assert G.near_mark(mark) == (1450.0, 90.0)


def test_2046s_part_3_claims_the_twins_and_the_near_ties_on_1915s_runs():
    """#2046's part 3: its eleven cases, and, wherever their case's section,
    the compiled twins of every state-switch case's plain points, the near
    ties' rows and ``ode``'s plain points of every case that sweeps columns
    (``Section.claims``), on #1915's 480 runs, band included. Every point of the
    sweep is measured by exactly one section, and the table's ``ALL`` holds
    part 3's entries over #1915's count."""
    sec = next(s for s in I.SECTIONS if s.name == "2046-3")
    assert sec.set == "runs1915" and sec.runs_name == "RUNS_1915" and sec.band
    assert sec.flips_name == "FLIPS_2046_3" and sec.claims is not None
    from _cases import gap3

    assert set(sec.cases) == {c.name for c in gap3.CASES}
    twin = "step_state|rtol=1e-08,grid=u4,sens=none,engine=ode-compiled"
    assert G._section_of(twin) == "2046-3"
    # ode's plain points of a case that sweeps columns are the interpreter's
    # since each run type has a model of its own: part 3 measures them again.
    assert G._section_of("step_state|rtol=1e-08,grid=u4,sens=none") == "2046-3"
    assert G._section_of("step_state|rtol=1e-08,grid=u4,sens=k1+k2+th") == "1914"
    # cube_switch runs both engines already, so its compiled points are its own.
    assert G._section_of("cube_switch|rtol=1e-10,grid=u2,sens=none,engine=ode-compiled") == "1912"
    assert G._section_of("state_event_tie[dtau=1e-06]|rtol=1e-06,grid=u31,sens=none") == "2046-3"
    assert G._section_of("state_time_and[dthr=-1e-06]|rtol=1e-12,grid=u4,sens=none") == "2046-3"
    assert G._section_of("state_event_tie[dtau=1.0]|rtol=1e-06,grid=u31,sens=tau+k+th") == "2046-2"
    counted: dict[str, int] = {}
    for s in I.SECTIONS:
        for _, key in G._measured(s, dict(BY_NAME)):
            counted[key] = counted.get(key, 0) + 1
    every = {c.key(p) for c in BY_NAME.values() for p in c._product()}
    assert set(counted) == every and set(counted.values()) == {1}
    from _cases import _flips

    assert _flips.FLIPS_2046_3
    for key, (passed, why) in _flips.FLIPS_2046_3.items():
        assert G._section_of(key) == "2046-3", key
        runs = I.SHORT_RUNS if key in I.SHORT else _flips.RUNS_1915
        assert _flips.ALL[key] == (passed, why, runs)
    # A point that times out was run SHORT_RUNS times: its entry says so.
    short = next(k for k in _flips.FLIPS_2046_3 if k in I.SHORT)
    assert _flips.for_case(short.split("[")[0])[short].startswith("failed all 24 runs")


def test_part_3s_own_kinds_name_only_the_failures_their_texts_name():
    """At ``joint_corner`` a run chattering to its budget, one returned where
    D16's refusal is owed and a column refused by parameters each have a
    kind, joined where a point fails more than one way; in
    ``many_switches_300`` a copy's k column past the judge at rtol 1e-10 or
    1e-12 does, and nothing else."""

    def kind(key, sigs, passed=0):
        pt = ST.Point(key, key.split("[")[0].split("|")[0], k=1e3)
        pt.n, pt.passed = 480, passed
        for sig, n in sigs.items():
            pt.sigs[sig] = n
        return G.kind_2046_3(key, pt)

    corner = "joint_corner|rtol=1e-10,grid=u4,sens=c1+c2"
    assert kind(corner, {"timeout": 300, G.CORNER_REFUSED: 180}) == "corner_stall+corner_refused"
    assert kind(corner, {"owed_returned": 300, G.CORNER_REFUSED: 180}) == (
        "corner_returned+corner_refused"
    )
    assert kind(corner, {"timeout": 300, "cverr": 180}) is None
    many = "many_switches_300|rtol=1e-10,grid=u4,sens=k+th"
    assert kind(many, {"tol:dY62()/dk": 2}, passed=478) == "many_cols"
    assert kind(many, {"tol:dY62()/dth": 2}, passed=478) is None
    assert kind(many.replace("1e-10", "1e-08"), {"tol:dY62()/dk": 2}, passed=478) is None
    assert kind("many_switches_30|rtol=1e-10,grid=u4,sens=k+th", {"tol:dY2()/dk": 2}, 478) is None


def test_part_3s_rule_reads_another_sections_case_by_that_sections_rule_first():
    """Part 3's rule reads a point of another section's case (a twin, a near
    tie's row) by that section's rule first: a short row on ``step_state`` is
    #1914's kind either way."""
    pt = ST.Point("step_state|rtol=1e-12,grid=aligned2,sens=k1+k2+th", "step_state", k=1e3)
    pt.n, pt.passed = 480, 470
    pt.sigs["short_row"] = 10
    own = G.KIND_RULES["1914"](pt.key, pt)
    assert own is not None
    assert G.kind_2046_3(pt.key, pt) == own


def test_2071s_section_is_measured_on_1915s_runs_in_a_dict_of_its_own():
    """#2071's band cases, on #1915's 480 runs, band included, their flips in
    ``FLIPS_2071`` and through it in ``ALL``."""
    sec = next(s for s in I.SECTIONS if s.name == "2071")
    assert sec.set == "runs1915" and sec.runs_name == "RUNS_1915" and sec.band
    assert sec.flips_name == "FLIPS_2071"
    from _cases import pair

    assert set(sec.cases) == {c.name for c in pair.CASES}
    assert _flips.FLIPS_2071
    for k in _flips.FLIPS_2071:
        assert _flips.ALL[k][2] == _flips.RUNS_1915, k
        assert k.split("|")[0].split("[")[0] in sec.cases, k


def test_2071s_rule_holds_each_kind_to_its_failure():
    """#2071's kinds, read run by run: Y, or a column of it, off by half a
    window or more is a pair of crossings gone unread inside one step (#2055),
    and off by less a crossing located off in time (#2005); a sensitivity run's
    row on a stop come back short is #1799's. The event case's failures, a plain
    run's short row and a lost run are findings, not kinds."""

    def pt(key, sigs, ratios=()):
        p = ST.Point(key, key.split("|", 1)[0].split("[", 1)[0], n=10, passed=5)
        p.sigs.update(sigs)
        p.ratios = list(ratios)
        return p

    k = G.kind_2071
    plain = "band_window|rtol=1e-10,grid=u31,sens=none"
    # The bar is half a window, 0.05 of Y's peak, over the rtol: 5e8 at 1e-10.
    assert k(plain, pt(plain, {"tol:Y()": 3}, (1.0, 5.05e8))) == "pair"
    assert k(plain, pt(plain, {"tol:Y()": 3}, (1.0, 4.95e8))) == "located"
    # At rtol 1e-12 it is 5e10; #2005's located crossings run to some 1e4.
    tight = "band_window_sbml|rtol=1e-12,grid=u4,sens=none"
    assert k(tight, pt(tight, {"tol:Y": 2}, (2.3e4,))) == "located"
    assert k(tight, pt(tight, {"tol:Y": 2}, (4.95e10,))) == "located"
    assert k(tight, pt(tight, {"tol:Y": 2}, (5.05e10,))) == "pair"
    cols = "band_window[V0=2.6,X0=2.5]|rtol=1e-10,grid=aligned2,sens=w+X0+V0"
    assert k(cols, pt(cols, {"short_row": 4}, (10.0,))) == "short"
    both = pt(cols, {"short_row": 1, "tol:dY()/dw": 3}, (2e3,))
    assert k(cols, both) == f"located{G.MIXED}short"
    assert k(plain, pt(plain, {"short_row": 1})) is None  # a plain run's row
    assert k(plain, pt(plain, {"timeout": 1})) is None
    assert k(plain, pt(plain, {"lost:TIMEOUT": 1, "tol:Y()": 1}, (1e9,))) is None
    event = "band_window_event|rtol=1e-06,grid=u4,sens=none"
    assert k(event, pt(event, {"tol:N": 3}, (1e6,))) is None
    assert G.KIND_RULES["2071"] is G.kind_2071
    sec = next(s for s in I.SECTIONS if s.name == "2071")
    assert sec.why["pair"].startswith(G.ON_FAILED)
    assert "#2055" in sec.why["pair"]
