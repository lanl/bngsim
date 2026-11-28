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
}


@pytest.mark.parametrize("name", sorted(SET_DIGESTS))
def test_each_named_set_holds_its_values(name):
    ds = D.draw_set(name)
    assert (len(ds), D.set_digest(ds)) == SET_DIGESTS[name]
    assert all(abs(d) <= D.BOUND for d in ds)


def test_the_flip_tables_count_their_sets_runs():
    assert len(D.draw_set("runs1914")) == _flips.RUNS == I.RUNS["RUNS"]
    assert len(D.draw_set("runs1915")) == _flips.RUNS_1915 == I.RUNS["RUNS_1915"]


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


def _input(section, carried=None, near_text=None, overrides=None):
    return types.SimpleNamespace(
        SECTIONS=(section,),
        RUNS={"RUNS": 10},
        RUNS_DOC={"RUNS": "How many runs."},
        CARRIED=carried or {},
        NEAR_TEXT=near_text or {},
        KIND_OVERRIDES=overrides or {},
        NEAR_MARK_PHRASE={"moved": "with #1998's moved state"},
        DOC="A test table.",
        TAIL="ALL = {k: (p, w, RUNS) for k, (p, w) in FLIPS.items()}\n\n\n"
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
    # A carrier whose row would hold anyway is refused.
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
    sec_of = {}
    for sec in I.SECTIONS:
        for c in sec.cases:
            sec_of[c] = sec.name
    g = G.Generated()
    for sec in I.SECTIONS:
        g.entries[sec.name] = {}
        g.why[sec.name] = {}
    for k, v in {**_flips.FLIPS, **_flips.FLIPS_1915}.items():
        g.entries[sec_of[k.split("|", 1)[0].split("[", 1)[0]]][k] = v
    generated_why = set(_flips.WHY) - {w for s in I.SECTIONS for w in s.why}
    for w in generated_why:
        assert w.startswith(("near_", "nearmark_")), w
        user = next(k for k, (_, kind, _) in _flips.ALL.items() if kind == w)
        g.why[sec_of[user.split("|", 1)[0].split("[", 1)[0]]][w] = _flips.WHY[w]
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
