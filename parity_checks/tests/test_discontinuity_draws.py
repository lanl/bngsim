"""The discontinuity suite's draw records (issue #2002): the named draw sets,
the record's lines and resumption, each point's distribution, the convergence
rows recomputed over kept points, the comparison's statistics, and the
regeneration of ``_cases/_flips.py``."""

from __future__ import annotations

import dataclasses
import json
import math
import time
import types
from pathlib import Path

import _draws as D
import _draws_stats as ST
import _flipgen as G
import _sweep as S
import pytest
from _case import Judge, Known, SteadyState, Uniform, point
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


# ── Regeneration ────────────────────────────────────────────────────────────


#: The set the synthetic records below stand for.
SET = "random:7:10"


def _short_row_kind():
    return I.Kind(
        points=lambda key: True, failures=lambda sig: sig == "short_row", why="its row came short"
    )


@pytest.fixture
def generator(monkeypatch):
    """The generator over one draw set, whose one kind is a short row."""
    monkeypatch.setattr(I, "RUNS", {SET: 10})
    monkeypatch.setattr(I, "set_of", lambda case: SET)
    monkeypatch.setattr(I, "KINDS", {"short": _short_row_kind()})


def _generate(tmp_path, case, runs):
    return G.generate({SET: _record(tmp_path, [case], runs)}, {case.name: case})


def _keys(n):
    case = BY_NAME["min_state"]
    return [case.key(p) for p in case.points()[:n]]


def _diff(ratio):
    return ("DIFF", None, ratio, None, f"species {ratio:g}x tol")


def test_a_table_holds_the_flips_the_type_flips_and_the_near_misses(tmp_path, generator):
    flip, types_, far, near, quiet = _keys(5)
    runs = {
        flip: [_short()] * 4 + [_pass()] * 6,
        types_: [_short()] * 5
        + [("EXCEPTION", "solver", None, None, "short, CV_ERR_FAILURE")] * 5,
        far: [_pass(5.0)] * 9 + [_pass(900.0)],
        near: [_pass(100.0)] * 9 + [_pass(700.0)],
        quiet: [_pass(5.0)] * 9 + [_pass(400.0)],
    }
    I.KINDS["two_ways"] = I.Kind(lambda key: key == types_, lambda sig: True, "both")
    g = _generate(tmp_path, BY_NAME["min_state"], runs)
    assert g.problems == []
    assert g.entries[flip] == (6, 10, "short") and g.entries[types_] == (0, 10, "two_ways")
    assert g.entries[far][:2] == g.entries[near][:2] == (10, 10)
    assert "up to 900 times its tolerance against a median of 5" in g.entries[far][2]
    assert "up to 700 times its tolerance against a median of 100" in g.entries[near][2]
    assert set(g.entries) == {flip, types_, far, near}


def test_a_flip_no_kind_covers_and_a_failure_no_mark_holds_are_problems(tmp_path, generator):
    stall, always, mixed = _keys(3)
    timeout = ("TIMEOUT", None, None, None, "")
    runs = {
        stall: [timeout] * 3 + [_pass()] * 7,
        always: [_short()] * 10,
        mixed: [_short(), timeout] + [_pass()] * 8,  # one of its failures is not a short row
    }
    g = _generate(tmp_path, BY_NAME["min_state"], runs)
    assert g.entries == {}
    points = [p.split(": ")[0] for p in g.problems if "|converge" not in p]
    assert sorted(points) == sorted([stall, always, mixed])
    assert sum("no kind covers it" in p for p in g.problems) == 2
    assert sum("is not marked" in p for p in g.problems) == 1


def _marked(case, *keys):
    return dataclasses.replace(case, known={k: Known(1, reason="a test") for k in keys})


def test_a_mark_must_fail_every_run_one_way_and_far_from_its_allowance(tmp_path, generator):
    good, passes, two, near = _keys(4)
    runs = {
        good: [_diff(5e3)] * 10,
        passes: [_pass()] + [_diff(5e3)] * 9,
        two: [("TIMEOUT", None, None, None, "")] + [_diff(5e3)] * 9,
        near: [_diff(1200.0)] + [_diff(5e3)] * 9,
    }
    g = _generate(tmp_path, _marked(BY_NAME["min_state"], good, passes, two, near), runs)
    assert g.entries == {} and len(g.problems) == 3
    assert any(p.startswith(passes) and "marked, but passed 1" in p for p in g.problems)
    assert any(p.startswith(two) and "failed as" in p for p in g.problems)
    assert any(p.startswith(near) and "within 1.5 times" in p for p in g.problems)


def _plateau():
    """``step_time`` with one plain group whose last ratio breaks the
    convergence rule: (the case, its group's convergence key, its points'
    keys, the runs)."""
    case = BY_NAME["step_time"]
    g, pts = next((g, ps) for g, ps in case.groups(case.points()).items() if not ps[0].sens)
    keys = [case.key(p) for p in pts]
    runs = {
        k: [("PASS", None, r, None, "")] * 10
        for k, r in zip(keys, [5.0, 4.0, 3.0, 400.0], strict=True)
    }
    return case, case.converge_key(g), keys, runs


def test_a_convergence_row_of_the_kept_points_must_hold_on_every_draw(tmp_path, generator):
    case, row, keys, runs = _plateau()
    g = _generate(tmp_path / "a", case, runs)
    assert [p.split(": ")[0] for p in g.problems] == [row] and "10 of 10 draws" in g.problems[0]
    # Read over the points the generated table keeps, and those the case does.
    flipped = {**runs, keys[-1]: [_short()] + runs[keys[-1]][1:]}
    g = _generate(tmp_path / "b", case, flipped)
    assert g.problems == [] and g.entries == {keys[-1]: (9, 10, "short")}
    left_out = dataclasses.replace(case, exclude={keys[-1]: "left out by the case"})
    g = _generate(tmp_path / "c", left_out, runs)
    assert g.problems == [] and g.entries == {}
    # A marked row is known to fail.
    assert _generate(tmp_path / "d", _marked(case, row), runs).problems == []


def test_near_misses_are_read_against_each_runs_own_allowance():
    """Columns held to 50 beside species to 1e3 (``Point.fracs``)."""

    def pt(runs, passed=True):
        p = ST.Point("x|1", "a", n=len(runs), passed=len(runs) if passed else 0, k=1e3)
        p.ratios = [max(s, c) for s, c in runs]
        p.fracs = [max(s / 1e3, c / 50.0) for s, c in runs]
        return p

    # Past k over 1.5, whatever the median.
    assert G.near(pt([(700.0, 1.0)] * 10)) == (700.0, 700.0)
    assert G.near(pt([(650.0, 1.0)] * 10)) is None
    assert G.near(pt([(1.0, 45.0)] * 10)) == (45.0, 45.0)
    # Past half of it, from a low median only.
    assert G.near(pt([(100.0, 1.0)] * 9 + [(600.0, 1.0)])) == (600.0, 100.0)
    assert G.near(pt([(500.0, 1.0)] * 9 + [(600.0, 1.0)])) is None
    assert G.near(pt([(100.0, 1.0)] * 9 + [(450.0, 1.0)])) is None
    assert G.near(pt([(5.0, 5.0)] * 9 + [(5.0, 20.0)])) is None  # 0.4 of 50
    # The run nearest its own allowance is the one told, not the largest ratio.
    assert G.near(pt([(600.0, 5.0), (1.0, 45.0)] + [(1.0, 5.0)] * 8)) == (45.0, 5.0)
    # A mark's: within 1.5 times of the allowance on the other side.
    assert G.near_mark(pt([(1.0, 70.0)] + [(1.0, 90.0)] * 9, passed=False))
    assert not G.near_mark(pt([(1.0, 80.0)] * 10, passed=False))
    assert not G.near_mark(pt([(1.0, 70.0)] * 10))


def test_regeneration_refuses_records_that_do_not_fit(tmp_path, generator):
    case = BY_NAME["min_state"]
    cases = {case.name: case}
    assert G.generate({SET: _record(tmp_path / "a", [case], {})}, cases).problems == []

    short = _record(tmp_path / "s", [case], {})
    f = short / "runs" / "x.jsonl"
    f.write_text("".join(x + "\n" for x in f.read_text().splitlines() if '"i": 9,' not in x))
    g = G.generate({SET: short}, cases)
    assert any("holds 9 runs of it, and the table counts 10" in p for p in g.problems)

    root = _record(tmp_path / "b", [case], {}, set_name="random:7:9")
    g = G.generate({SET: root}, cases)
    assert any("holds 'random:7:9'" in p for p in g.problems)

    def edited(name, **head):
        root = _record(tmp_path / name, [case], {})
        old = json.loads((root / "record.json").read_text())
        (root / "record.json").write_text(json.dumps({**old, **head}))
        runs = root / "runs" / "x.jsonl"
        runs.write_text(
            runs.read_text().replace(
                '"build_id": "b"', f'"build_id": "{head.get("build_id", "b")}"'
            )
        )
        return root

    options = {"sim": {"jacobian": "fd"}, "run": {}}
    g = G.generate({SET: edited("c", options=options)}, cases)
    assert any("solver options" in p for p in g.problems)
    g = G.generate({SET: edited("d", options={"engine": "amici"})}, cases)
    assert any("ran on the amici engine" in p for p in g.problems)
    other = edited("e", build_id="other")
    g = G.generate({SET: _record(tmp_path / "f", [case], {}), "other": other}, cases)
    assert any("different builds" in p for p in g.problems)
    assert any("no record of draw set" in p for p in G.generate({}, cases).problems)


def test_a_lost_run_is_never_read_as_a_kind(tmp_path, generator):
    (a,) = _keys(1)
    runs = {a: [("TIMEOUT", "job", None, None, "the job made no progress")] + [_pass()] * 9}
    g = _generate(tmp_path, BY_NAME["min_state"], runs)
    assert g.entries == {} and "lost by their jobs" in g.problems[0]
    pt = ST.Point(a, "min_state", n=10, passed=9)
    pt.sigs["lost:job"] = 1
    I.KINDS["any"] = I.Kind(lambda key: True, lambda sig: True, "any")
    assert G.kind_of(pt) is None


def test_the_rendered_table_reads_back_and_a_change_is_found(tmp_path, generator):
    a, b = _keys(2)
    runs = {a: [_short()] * 4 + [_pass()] * 6, b: [_pass(5.0)] * 9 + [_pass(900.0)]}
    g = _generate(tmp_path, BY_NAME["min_state"], runs)
    ns: dict = {}
    exec(compile(G.render(g), "<t>", "exec"), ns)  # noqa: S102 - the generator's own text
    assert ns["WHY"] == {"short": "its row came short"} and ns["FLIPS"] == g.entries
    table = types.SimpleNamespace(**ns)
    assert G.check(g, table) == []
    table.FLIPS = {**table.FLIPS, a: (5, 10, "short")}
    table.WHY = {"short": "another"}
    assert [d.split(":")[0] for d in G.check(g, table)] == ["WHY['short']", f"FLIPS[{a!r}]"]


def test_the_committed_table_agrees_with_what_it_was_written_from():
    assert _flips.FLIPS
    for key, (passed, runs, why) in _flips.FLIPS.items():
        case = key.split("|", 1)[0].split("[", 1)[0]
        assert runs == I.runs_of(case) and 0 <= passed <= runs, key
        reason = BY_NAME[case].exclude[key]
        if why in I.KINDS:
            assert passed < runs and I.KINDS[why].points(key), key
            assert _flips.WHY[why] == I.KINDS[why].why and reason.endswith(I.KINDS[why].why)
        else:
            assert passed == runs and "times its tolerance" in why, key
        assert (f"passed {passed} of {runs}" in reason) == (0 < passed < runs), key
    assert set(_flips.WHY) == {w for _, _, w in _flips.FLIPS.values()} & set(I.KINDS)


def test_each_set_holds_the_runs_the_table_counts_over():
    assert {name: len(D.draw_set(name)) for name in I.RUNS} == I.RUNS
    assert set(BY_NAME) >= I.CASES_1914
    assert I.set_of("step_time") == "runs1914_1915" and I.set_of("clock_step") == "runs1915"
    assert set(BY_NAME) >= set(I.FEW_RUNS)
    assert I.runs_of("step_time") == 545 and I.runs_of("clock_step") == 480
    assert I.runs_of("many_switches_3000") == 24


def test_a_record_of_the_table_runs_the_draws_the_table_counts():
    import discontinuity_draws as CLI

    def parts(cases, draws=None):
        args = types.SimpleNamespace(cases=cases, draws=draws, chunk=24)
        names = ("clock_step", "many_switches_3000")
        rows = D.select([BY_NAME[n] for n in names], "all")
        return {
            row[0].name: (len(indices), indices[-1:], chunk)
            for part, indices, chunk in CLI._by_draws(args, rows, 480)
            for row in part.values()
        }

    every = (480, [479], 24)
    assert parts("table") == {"clock_step": every, "many_switches_3000": (24, [23], 2)}
    assert parts("clock_step,many_switches_3000") == dict.fromkeys(parts("table"), every)
    assert parts("table", "20:40")["many_switches_3000"] == (4, [23], 2)
    assert parts("table", "24:48")["many_switches_3000"] == (0, [], 2)


def test_each_kind_covers_its_own_failures_only():
    def kind(key, *sigs):
        pt = _pt(key, 3, 10)
        pt.sigs.clear()
        pt.sigs.update(sigs)
        return G.kind_of(pt)

    log, sens = "log_surface[kd=0.4]|rtol=1e-12,grid=u4,sens=", "kd+x0"
    assert kind(log + sens, "stall", "EXCEPTION:SimulationError") == "log_code"
    assert kind(log + sens, "stall", "tol:dX()/dkd") is None  # an answer, and a wrong one
    assert kind(log + "none", "stall") is None
    assert kind("guard_pow|rtol=1e-12,grid=u4,sens=kd+x0", "stall") is None
    triangle = "triangle_clock[c={},k_clock=8.0]|rtol=1e-12,grid=u4,sens=kx+w"
    assert kind(triangle.format("200.0"), "tol:dX()/dw@x") == "width_floor"
    assert kind(triangle.format("200.0"), "tol:dX()/dkx") is None
    assert kind(triangle.format("12.5"), "tol:dX()/dw") is None
    gauss = "gauss_clock[T0=-49.95]|rtol={},grid=u31,sens=kx+w"
    assert kind(gauss.format("1e-12"), "tol:dX()/dw", "tol:dY()/dw@x") == "gauss_floor"
    assert kind(gauss.format("1e-10"), "tol:dX()/dw") is None
    assert kind(gauss.format("1e-12"), "tol:dX()/dw", "short_row") is None


def test_a_flip_selection_is_the_cases_flips():
    case = BY_NAME["log_surface"]
    chosen = {case.key(p) for _, _, ps in D.select([case], "flips").values() for p in ps}
    assert chosen and chosen == {k for k in _flips.FLIPS if k.startswith("log_surface")}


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


def _hang(job):
    """A job that is still running whenever the recorder looks, which it does every half
    second. A real one of these rows can be done before that."""
    time.sleep(60)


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
        root,
        rows,
        "runs1914",
        [0, 1],
        workers=1,
        chunk=2,
        job_gb=1e-6,
        log=lambda m: None,
        target=_hang,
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
    out = D.run_record(root, _few(), "runs1914", [0], workers=1, log=lambda m: None, target=_hang)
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
    case = BY_NAME["log_surface"]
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


# ── #2037: #1912's and #1913's cases ────────────────────────────────────────
