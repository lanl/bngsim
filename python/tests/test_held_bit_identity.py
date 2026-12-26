"""The tool that says whether a change moved a held run must not miss one (#2428).

The held engine's clean-up moves code and may not move a number. What shows that is
``parity_checks/held_engine/bit_identity.py``: it records what every held run gives, to
the last bit, in two checkouts, and compares the records. A recorder that wrote down too
little, or a comparison that looked past a difference, would call any change clean, so
these tests make small differences of each kind and check that each is seen.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _source_root import bngsim_source_root  # noqa: E402

_ROOT = bngsim_source_root()
_TOOL = _ROOT / "parity_checks" / "held_engine" if _ROOT else None
if _TOOL is None or not (_TOOL / "bit_identity.py").is_file():
    pytest.skip("parity_checks/held_engine is not in this checkout", allow_module_level=True)
sys.path.insert(0, str(_TOOL))

import bit_identity as B  # noqa: E402
import bngsim  # noqa: E402
import held_recorder as R  # noqa: E402

#: A dose window in time and a switch on the state, so a plan has instants and roots.
SWITCHES = """model m
  species A, B, C; A = 1; B = 0; C = 0
  k = 0.7; on = 1; thr = 0.4
  J1: -> A; 2*piecewise(1, time >= on && time < on + 1, 0)
  J2: A -> B; k*A
  J3: B -> ; k*B
  J4: -> C; piecewise(1, B > thr, 0.1)
end"""

#: An event on the state that restarts the clock a rate reads, so each fire replans.
EVENTS = """model m
  species X; X = 1; T0 = 0
  J: -> X; piecewise(1, time < T0 + 1, 0.5)
  E: at X >= 3: X = 1, T0 = time
end"""


@pytest.fixture
def record(tmp_path):
    """Records what ``runs()`` does into a folder, and reads it back."""
    made = []

    def make(runs, arrays=False) -> dict:
        folder = tmp_path / f"record{len(made)}"
        made.append(folder)
        R._counts.clear()
        recorder = R.install(folder, arrays)
        try:
            runs()
        finally:
            recorder.close()
            R.label("?")
        about = {"checkout": "here", "commit": str(len(made)), "core": "", "python": ""}
        (folder / "about.json").write_text(json.dumps(about | {"asked": {}, "passed": True}))
        make.folder = folder
        return B.read_record(folder)

    return make


def _switches(columns=(), **params):
    """A run of the first model, with ``params`` set on the model: Antimony would round
    them to 15 digits."""

    def go():
        R.label("switches")
        model = bngsim.Model.from_antimony_string(SWITCHES)
        for name, value in params.items():
            model.set_param(name, value)
        sim = bngsim.Simulator(model, switches="held", sensitivity_params=list(columns))
        sim.run(t_span=(0.0, 6.0), n_points=13)

    return go


def _events():
    def go():
        R.label("events")
        model = bngsim.Model.from_antimony_string(EVENTS)
        bngsim.Simulator(model, switches="held").run(t_span=(0.0, 9.0), n_points=19)

    return go


def _differ(a: dict, b: dict, ignore=()) -> list[str]:
    c = B.compare(a, b, ignore)
    assert not (c.missing or c.extra or c.new)
    return sorted({f for fields in c.differ.values() for f in fields})


# ── What a record holds ──────────────────────────────────────────────────────


def test_a_run_and_its_repeat_are_the_same(record):
    def both():
        _switches()()
        _switches(columns=("k", "on"))()
        _events()()

    a, b = record(both), record(both)
    c = B.compare(a, b)
    assert (c.ok, c.same) == (True, 9)
    # Each run, the call it came from and the simulator it ran on.
    runs = {("switches", 0), ("switches", 1), ("events", 0)}
    assert set(a) == {(who, n) for who, k in runs for n in (k, f"call{k}", f"built{k}")}
    assert a["switches", 0]["columns"] == 0 and a["switches", 1]["columns"] == 2
    assert a["events", 0]["replans"] > 1 and a["events", 0]["told"]
    # The parts a plan and a result are made of, each with a digest of its own.
    assert {"stops", "branches", "roots.gx", "instants.t"} <= set(a["switches", 0]["plan"])
    result = set(a["switches", 0]["result"])
    assert {
        "time",
        "species_data",
        "sensitivity_data",
        "solver_stats.n_steps",
    } <= result


def test_a_rate_one_bit_larger_is_seen_in_what_the_run_gave(record):
    a, b = record(_switches()), record(_switches(k=math.nextafter(0.7, 1)))
    fields = _differ(a, b)
    seen = {"result.species_data", "state.species", "given.species", "returned.species"}
    assert seen <= set(fields)
    assert not any(f.startswith("plan") for f in fields)  # the switches are where they were


def test_columns_one_bit_apart_are_seen(record):
    a = record(_switches(columns=("k",)))
    b = record(_switches(k=math.nextafter(0.7, 1), columns=("k",)))
    assert "result.sensitivity_data" in _differ(a, b)


def test_a_plan_one_bit_apart_is_seen_by_its_part(record):
    a, b = record(_switches()), record(_switches(on=math.nextafter(1.0, 2)))
    assert "plan.instants.t" in _differ(a, b)


def test_an_event_left_waiting_one_bit_later_is_seen(record):
    """In what the model carries to its next run, where the run itself gave the same."""

    def run(delay):
        def go():
            R.label("delayed")
            model = bngsim.Model.from_antimony_string(
                "species X; X = 1; d = 1; J: X -> ; 0.1*X; E: at d after (time > 2): X = 5"
            )
            model.set_param("d", delay)
            bngsim.Simulator(model, switches="held").run(t_span=(0.0, 6.0), n_points=7)

        return go

    fields = _differ(record(run(10.0)), record(run(math.nextafter(10.0, 11))))
    assert {"state.events", "given.events"} <= set(fields)
    assert not any(f.startswith("result") for f in fields)


def test_a_model_the_engine_does_not_hand_back_is_seen(record, monkeypatch):
    """The run's end is copied to the caller's model after the engine's part is over."""
    from bngsim._held_engine import HeldEngine

    a = record(_switches())
    monkeypatch.setattr(HeldEngine, "sync_out", lambda self: None)
    fields = _differ(a, record(_switches()))
    assert "given.species" in fields and all(f.startswith("given.") for f in fields)


@pytest.mark.parametrize("name", R._LEFT_ON_THE_MODEL)
def test_what_is_left_on_the_model_beside_its_core_is_seen(record, monkeypatch, name):
    from bngsim._held_engine import HeldEngine

    a = record(_switches())
    sync_out = HeldEngine.sync_out

    def another(self):
        sync_out(self)
        setattr(self.source, name, (1.0, "another", None))

    monkeypatch.setattr(HeldEngine, "sync_out", another)
    assert _differ(a, record(_switches())) == [f"given.{name.lstrip('_')}"]


def test_every_name_a_run_leaves_on_the_model_is_looked_at():
    """``sync_out`` gives them back one by one, and a new one is to be added here."""
    import ast
    import inspect
    import textwrap

    from bngsim._held_engine import HeldEngine

    tree = ast.parse(textwrap.dedent(inspect.getsource(HeldEngine.sync_out)))
    given = {
        target.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Attribute)
    }
    assert given == set(R._LEFT_ON_THE_MODEL)


def test_what_the_caller_got_is_looked_at_beside_what_the_core_gave(record, monkeypatch):
    """A part of the Result that is made in Python, and a notice's words."""
    from bngsim import _notices
    from bngsim._simulator import HeldSimulator

    def run():
        R.label("columns")
        model = bngsim.Model.from_antimony_string("species X; X = A; A = 1; J: X -> ; 0.1*X")
        sim = bngsim.Simulator(model, switches="held", sensitivity_params=["A"])
        return sim.run(t_span=(0.0, 1.0), n_points=3)

    a = record(run)
    assert _differ(a, record(run)) == []
    was = HeldSimulator.run

    def told(words):
        def go(self, *args, **kwargs):
            result = was(self, *args, **kwargs)
            result._notices = (_notices.Notice("UserWarning", "a.code", words),)
            return result

        return go

    monkeypatch.setattr(HeldSimulator, "run", told("words"))
    b = record(run)
    assert _differ(a, b) == ["returned.notices"]
    monkeypatch.setattr(HeldSimulator, "run", told("word"))
    assert _differ(b, record(run)) == ["returned.notices"]
    monkeypatch.setattr(HeldSimulator, "run", was)
    seed = HeldSimulator._apply_ic_param_sens_seed
    monkeypatch.setattr(
        HeldSimulator,
        "_apply_ic_param_sens_seed",
        lambda *args: seed(*args) and {},
    )
    assert _differ(a, record(run)) == ["returned.ic_sensitivity_seed"]


def test_a_replan_that_gives_something_else_is_seen(record, monkeypatch):
    from bngsim._held_engine import HeldEngine

    a = record(_events())
    reschedule = HeldEngine._reschedule

    def nudged(self, *args, **kwargs):
        res = reschedule(self, *args, **kwargs)
        res.stops = [*res.stops, math.nextafter(9.0, 0)]
        return res

    monkeypatch.setattr(HeldEngine, "_reschedule", nudged)
    assert "told.stops" in _differ(a, record(_events()))


def test_a_refusal_is_recorded_with_its_words(record, monkeypatch):
    from bngsim._held_engine import HeldEngine

    a = record(_switches())

    def refused(words):
        def plan(self, *args, **kwargs):
            raise bngsim.NotSupportedError(f"{R.ROOT}/m.net: {words}", code="held.slide")

        monkeypatch.setattr(HeldEngine, "plan", plan)
        with pytest.raises(bngsim.NotSupportedError):
            _switches()()

    b = record(lambda: refused("it slides"))
    raised = b["switches", 0]["raised"]
    assert raised["type"] == "NotSupportedError" and raised["code"] == "held.slide"
    assert raised["message"].startswith("<checkout>/m.net")  # the same in every checkout
    assert _differ(b, record(lambda: refused("it slides"))) == []
    assert _differ(b, record(lambda: refused("it slid"))) == ["raised.message"]
    # A run that returned and now refuses, and the other way round.
    assert "raised.code" in _differ(a, b) and "raised.code" in _differ(b, a)


def test_what_is_new_in_every_recording_is_left_out():
    """The names of temporary files, the order of a map that is filled from a set of names,
    and the time a run took."""
    where = Path(tempfile.gettempdir())
    errors = [
        OSError(f"{folder}/pytest-{n}/a.c:3: no")
        for n, folder in enumerate((where, where, where.resolve()))
    ]
    assert {R._read_error(e)["message"] for e in errors} == {"<temporary> no"}

    model = bngsim.Model.from_antimony_string("species A; A = 1; J: A -> ; 0.1*A")
    sim = bngsim.Simulator(model, switches="held")

    def returned(**how):
        model.reset()
        return R._read_returned(sim.run(t_span=(0, 1), n_points=3, **how))

    assert returned(timeout=60) == returned(timeout=50) != returned()
    model.reset()
    result = sim.run(t_span=(0, 1), n_points=3)
    for name in R._IN_NO_ORDER:
        read = []
        for value in ({"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 1, "b": 3}):
            setattr(result, name, value)
            read.append(R._read_returned(result)[name.lstrip("_")])
        assert read[0] == read[1] != read[2]


def _make(method="ode"):
    R.label("made")
    model = bngsim.Model.from_antimony_string("species A; A = 1; J: A -> ; 0.1*A")
    bngsim.Simulator(model, method=method, switches="held")


def test_a_simulator_that_is_refused_is_recorded_with_its_words(record, monkeypatch):
    """It has no run to be recorded with. One that was refused and is made now is a
    difference too."""
    from bngsim import _held_engine

    def refused():
        with pytest.raises(bngsim.NotSupportedError):
            _make("ssa")

    a, made = record(refused), record(_make)
    raised = a["made", "built0"]["raised"]
    assert raised["code"] == "held.not_supported" and "'ssa'" in raised["message"]
    assert _differ(a, record(refused)) == []
    assert "raised.code" in _differ(a, made) and "raised.code" in _differ(made, a)
    refuse = _held_engine._refuse
    monkeypatch.setattr(
        _held_engine, "_refuse", lambda code, text, **kw: refuse(code, text + " Sorry.", **kw)
    )
    assert _differ(a, record(refused)) == ["raised.message"]


def test_a_recorder_that_is_closed_leaves_the_engine_as_it_was(tmp_path):
    from bngsim._held_engine import HeldEngine
    from bngsim._simulator import HeldSimulator

    def calls():
        return [HeldEngine.run_core, HeldSimulator.run, HeldSimulator.__init__]

    before = calls()
    recorder = R.install(tmp_path)
    assert not any(now is was for now, was in zip(calls(), before, strict=True))
    recorder.close()
    assert all(now is was for now, was in zip(calls(), before, strict=True))


@pytest.mark.parametrize(
    "reads, part",
    [
        ("_read_plan", "plan"),
        ("_read_result", "result"),
        ("_read_model", "state"),
        ("_read_returned", "returned"),
        ("_read_given", "given"),
        ("_parts", "plan"),
    ],
)
def test_what_the_recorder_cannot_read_is_not_an_error_of_the_run(
    record, monkeypatch, reads, part
):
    """The caller of the run would take it for one, and a record would say the run raised
    it. The recording ends for it instead."""

    def cannot(*args):
        raise TypeError("a kind of its own")

    monkeypatch.setattr(R, reads, cannot)
    rows = record(_events())
    unread = [row for row in rows.values() if "unread" in row]
    assert unread and not any("raised" in row for row in rows.values())
    assert any(row["unread"].startswith(f"{part}: ") for row in unread)
    assert all("a kind of its own" in row["unread"] for row in unread)


def test_a_record_with_something_unread_is_refused(tmp_path, monkeypatch):
    def jobs(jobs, folder, *args):
        row = {"who": "suite::a", "n": 0, "result": {}, "unread": "plan: TypeError: it is new"}
        (folder / "1.jsonl").write_text(json.dumps(row) + "\n")
        return []

    monkeypatch.setattr(B, "_run_jobs", jobs)
    monkeypatch.setattr(B, "_build", lambda: {"commit": "1", "core": "2", "python": "3"})
    with pytest.raises(SystemExit, match="could not read 1 of the runs.*it is new"):
        B.main(["record", str(tmp_path / "r"), "--suite"])
    assert not (tmp_path / "r" / "about.json").exists()


@pytest.mark.parametrize(
    "tests, ended",
    [
        ("def test_a(): pass", True),
        ("def test_a(): assert False", False),
        ("import no_such_module", None),
        ("import os\ndef test_a(): os._exit(1)\ndef test_b(): pass", None),
    ],
)
def test_tests_that_were_not_all_run_end_the_recording(tmp_path, tests, ended):
    """pytest gives 1 for a file it could not read and for a process that died, as it does
    for a test that failed."""
    file = tmp_path / "test_recorded_here.py"
    file.write_text(tests)
    outcome = contextlib.nullcontext()
    if ended is None:
        outcome = pytest.raises(SystemExit, match="did not run the tests")
    with outcome:
        assert B._record_tests([str(file)], tmp_path / "r", 2, False) is ended


def test_a_test_named_by_a_file_has_one_name_in_every_checkout():
    class Item:
        nodeid = f"test_a.py::test_b[{_ROOT}/tests/data/m.net]"

    assert R._name(Item) == "test::test_a.py::test_b[<checkout>/tests/data/m.net]"


def test_a_value_the_digest_does_not_know_is_an_error():
    """Rather than a digest of its address, or of nothing."""
    with pytest.raises(TypeError, match="no digest"):
        R.digest([object()])


@pytest.mark.parametrize(
    "a, b",
    [
        (1.0, math.nextafter(1.0, 2)),
        (0.0, -0.0),
        (1, 1.0),
        (1, True),
        ("1", 1),
        ([1, 2], [2, 1]),
        ([[1], 2], [[1, 2]]),
        ({"a": 1}, {"a": 2}),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        (np.zeros((2, 3)), np.zeros((3, 2))),
        (np.zeros(2), np.zeros(2, dtype=np.float32)),
        (None, []),
    ],
)
def test_two_values_that_differ_have_two_digests(a, b):
    assert R.digest(a) != R.digest(b)
    assert R.digest(a) == R.digest(a)


# ── Comparing two records ────────────────────────────────────────────────────


def _record(**runs) -> dict:
    return {
        (who, n): {"who": who, "n": n, **row}
        for who, rows in runs.items()
        for n, row in enumerate(rows)
    }


def _gave(x="1", plan="p", **more) -> dict:
    return {"result": {"x": x}, "plan": {"stops": plan, "roots.gp": "g"}, **more}


def test_a_run_that_is_gone_or_extra_is_a_difference():
    a = _record(m=[_gave(), _gave()], other=[_gave()])
    gone = B.compare(a, _record(m=[_gave()], other=[_gave()]))
    assert (gone.ok, gone.missing) == (False, [("m", 1)])
    extra = B.compare(a, _record(m=[_gave()] * 3, other=[_gave()]))
    assert (extra.ok, extra.extra) == (False, [("m", 2)])


def test_a_test_or_model_that_only_the_second_record_has_is_no_difference():
    c = B.compare(_record(m=[_gave()]), _record(m=[_gave()], new=[_gave()]))
    assert (c.ok, c.new, c.extra) == (True, [("new", 0)], [])


def test_the_order_of_the_runs_does_not_matter():
    a = _record(m=[_gave("1")], other=[_gave("2")])
    assert B.compare(a, dict(reversed(a.items()))).ok


def test_nothing_the_same_is_not_a_pass():
    assert not B.compare({}, {}).ok


def test_only_the_field_that_is_named_is_left_out():
    a, b = _record(m=[_gave()]), _record(m=[_gave(plan="q")])
    assert B.compare(a, b).differ == {("m", 0): ["plan.stops"]}
    assert B.compare(a, b, ["plan.stops"]).ok and B.compare(a, b, ["plan"]).ok
    assert not B.compare(a, b, ["plan.roots", "plan.stop", "pla"]).ok


def test_a_field_only_one_record_has_is_a_difference():
    b = _record(m=[_gave()])
    b["m", 0]["plan"]["roots.new"] = "d"
    assert B.compare(_record(m=[_gave()]), b).differ == {("m", 0): ["plan.roots.new"]}


def test_a_run_out_of_time_on_one_side_only_is_a_difference():
    late = {"raised": {"code": "run.timeout", "type": "SimulationTimeout"}}
    c = B.compare(_record(m=[late, _gave()]), _record(m=[late, _gave()]))
    assert (c.ok, c.timed_out) == (True, [("m", 0)])
    assert not B.compare(_record(m=[late, _gave()]), _record(m=[_gave(), _gave()])).ok


def test_a_run_that_one_record_lacks_as_its_job_ran_out_of_time_in_both_is_no_difference():
    late = {("m", "job"): {"who": "m", "n": "job", "ended": {"lost": "took over 3 s"}}}
    more = _record(p=[_gave(job="m"), _gave(job="m")], q=[_gave(job="n")])
    less = _record(p=[_gave(job="m")], q=[_gave(job="n")])
    for a, b in ((more, less), (less, more)):
        c = B.compare(a | late, b | late)
        assert c.ok and sorted(c.timed_out) == [("m", "job"), ("p", 1)]
        assert not B.compare(a | late, b).ok and not B.compare(a, b).ok
    other = _record(p=[_gave(job="m")], q=[])
    assert B.compare(more | late, other | late).missing == [("q", 0)]


def test_not_a_number_is_equal_to_itself_in_a_record(tmp_path):
    line = json.dumps({"who": "m", "n": 0, "result": {"spacing": math.nan}})
    (tmp_path / "a.jsonl").write_text(line + "\n")
    a = B.read_record(tmp_path)
    assert B.compare(a, B.read_record(tmp_path)).ok


def test_a_run_that_is_there_twice_and_an_empty_record_are_errors(tmp_path):
    with pytest.raises(SystemExit, match="holds no record"):
        B.read_record(tmp_path)
    line = json.dumps({"who": "m", "n": 0}) + "\n"
    (tmp_path / "a.jsonl").write_text(line)
    (tmp_path / "b.jsonl").write_text(line)
    with pytest.raises(SystemExit, match="is there twice"):
        B.read_record(tmp_path)
    (tmp_path / "b.jsonl").write_text(line[:9])
    with pytest.raises(SystemExit, match=r"b\.jsonl:1 is damaged"):
        B.read_record(tmp_path)


def test_the_gap_between_two_arrays():
    x = np.array([[1.0, 1e-9], [100.0, 2e-9]])
    y = x.copy()
    assert B.gaps({"x": x}, {"x": y}) == {}
    y[0, 0] += 1e-3
    assert B.gaps({"x": x}, {"x": y}) == {"x": pytest.approx(1e-5)}  # of the column's 100
    y[1, 1] = 4e-9
    assert B.gaps({"x": x}, {"x": y}) == {"x": pytest.approx(0.5)}  # of the other's 4e-9
    y[0, 0] = math.nan
    assert B.gaps({"x": x}, {"x": y}) == {"x": math.inf}
    assert B.gaps({"x": x}, {"x": x[:1]}) == {"x": math.inf}
    assert B.gaps({"x": x}, {}) == {"x": math.inf}


# ── The command ──────────────────────────────────────────────────────────────


def test_the_report_says_what_moved_and_by_how_much(record, capsys):
    record(_switches(), arrays=True)
    before = record.folder
    record(_switches(), arrays=True)
    same = record.folder
    record(_switches(k=0.7 + 1e-6), arrays=True)
    moved = record.folder
    assert B.main(["compare", str(before), str(same)]) == 0
    out = capsys.readouterr().out
    assert "3 of 3 are the same to the last bit (1 held runs, 1 calls of run()" in out
    assert "both records are of the same build" in out
    assert B.main(["compare", str(before), str(moved)]) == 1
    out = capsys.readouterr().out
    assert "2 gave something else" in out and "differ in result.species_data" in out
    gap = float(out.split("as a share of the quantity's largest value:\n")[1].split()[0])
    assert 1e-8 < gap < 1e-4


def test_records_that_cannot_be_compared_are_refused(record, capsys):
    """Two that are not of the same runs, one in which a test failed, and one whose
    recording did not end."""
    record(_switches())
    one = record.folder
    record(_switches())
    two = record.folder
    about = json.loads((two / "about.json").read_text())
    (two / "about.json").write_text(json.dumps(about | {"asked": {"suite": True}}))
    with pytest.raises(SystemExit, match="not records of the same runs"):
        B.main(["compare", str(one), str(two)])
    (two / "about.json").write_text(json.dumps(about | {"passed": False}))
    assert B.main(["compare", str(one), str(two)]) == 1
    assert "PROBLEM a test failed" in capsys.readouterr().out
    (two / "about.json").unlink()
    with pytest.raises(SystemExit, match="did not end"):
        B.main(["compare", str(one), str(two)])


def test_a_folder_of_models_is_recorded_model_by_model(tmp_path, capsys):
    """Through the command and its worker processes, plain and with columns. A model that
    kills its process costs itself alone."""
    models = tmp_path / "models"
    models.mkdir()
    net = (_ROOT / "tests" / "data" / "hill_rewrite.net").read_text(encoding="utf-8")
    (models / "a.net").write_text(net)
    (models / "bad.net").write_text("begin parameters\n")
    out = tmp_path / "out"
    assert B.main(["record", str(out), "--net", str(models), "--workers", "2"]) == 0
    assert "2 held runs" in capsys.readouterr().out
    runs = B.read_record(out)
    assert runs[f"corpus::{models}/a.net|plain", 0]["columns"] == 0
    assert runs[f"corpus::{models}/a.net|columns", 0]["columns"] == 6
    assert runs[f"corpus::{models}/a.net|columns", 0]["job"] == f"corpus::{models}/a.net"
    asked = json.loads((out / "about.json").read_text())["asked"]
    assert asked["net"] == [str(models)] and not asked["suite"]
    assert runs[f"corpus::{models}/a.net", "job"]["ended"] == {
        "plain": "ran",
        "columns": "ran",
    }
    assert "ModelError" in runs[f"corpus::{models}/bad.net", "job"]["ended"]["plain"]
    with pytest.raises(SystemExit, match="not empty"):
        B.main(["record", str(out), "--net", str(models)])


def test_a_folder_with_no_model_is_an_error(tmp_path):
    """Two records of it would be the same."""
    for option in ("--net", "--sbml"):
        with pytest.raises(SystemExit, match="nothere has no"):
            B.main(["record", str(tmp_path / "out"), option, str(tmp_path / "nothere"), "--suite"])


def test_a_lost_job_costs_itself_alone(tmp_path):
    """One that takes too long, or whose process dies, is a line of the record."""
    died, slow = "__import__('os')._exit(3)", "__import__('time').sleep(600)"
    jobs = [("1 + 1",), (died,), (slow,), ("2 + 2",), ("3 + 3",), ("1 / 0",)]
    lost = B._run_jobs(jobs, tmp_path, workers=2, limit=3.0, run=eval)
    ended = {r["who"]: r["ended"] for r in lost}
    assert ended == {
        died: {"lost": "its process died"},
        slow: {"lost": "took over 3 s"},
    }
    runs = B.read_record(tmp_path)
    assert len(runs) == len(jobs)
    assert [runs[f"{k} + {k}", "job"]["ended"] for k in (1, 2, 3)] == [2, 4, 6]
    assert "ZeroDivisionError" in runs["1 / 0", "job"]["ended"]["error"]


def test_a_worker_that_does_not_start_ends_the_recording(tmp_path):
    """Here its folder cannot be made. The jobs left are not passed over in silence."""
    (tmp_path / "file").write_text("")
    with pytest.raises(RuntimeError, match="a worker did not start"):
        B._run_jobs([("1",)] * 9, tmp_path / "file", workers=2, limit=60.0, run=eval)


@pytest.mark.parametrize("code", ["core", "python"])
def test_code_that_changes_while_it_is_recorded_is_refused(tmp_path, monkeypatch, code):
    was = {"commit": "1", "core": "2", "python": "3"}
    builds = iter([was, was | {code: "4"}])
    monkeypatch.setattr(B, "_build", lambda: next(builds))
    monkeypatch.setattr(B, "_run_jobs", lambda *a: [])
    with pytest.raises(SystemExit, match="changed while it was recorded"):
        B.main(["record", str(tmp_path / "r"), "--suite"])
    assert not (tmp_path / "r" / "about.json").exists()


def test_the_command_records_the_files_that_use_the_held_engine():
    files = B.held_test_files()
    # The second names the engine in a default argument alone.
    for name in ("events", "clock_switches", "engine", "state_columns", "warm_runs"):
        assert f"python/tests/test_held_{name}.py" in files
    assert all((_ROOT / f).is_file() for f in files)
    assert "python/tests/test_held_bit_identity.py" not in files


def test_the_default_engines_files_are_those_with_an_event_or_a_switch():
    others = B.other_test_files()
    assert not set(others) & set(B.held_test_files())
    assert "python/tests/test_events.py" in others and len(others) > 300
    # Its one event is Antimony's ``at time > 1: c = 2``.
    assert "python/tests/test_varvol_species_reporting.py" in others
    assert "python/tests/test_held_bit_identity.py" not in others
    # What is left out is there to be left out.
    for test in B.OTHERS_LEFT_OUT:
        file, _, name = test.partition("::")
        assert file in others and f"def {name}" in (_ROOT / file).read_text(encoding="utf-8")


def test_a_simulator_whose_caller_did_not_choose_is_put_on_the_held_engine(monkeypatch):
    from bngsim._simulator import HeldSimulator, Simulator

    monkeypatch.setattr(Simulator, "__new__", Simulator.__new__)  # and back afterwards
    R.force_held()
    model = bngsim.Model.from_antimony_string(SWITCHES)
    assert type(bngsim.Simulator(model)) is HeldSimulator
    assert type(bngsim.Simulator(model, "ode", sensitivity_params=["k"])) is HeldSimulator
    assert type(bngsim.Simulator(model, method="ode", switches="live")) is Simulator
    assert type(bngsim.Simulator(model, switches="held")) is HeldSimulator
    assert type(bngsim.Simulator(model, method="ssa")) is Simulator
    with pytest.raises(bngsim.BngsimError, match="nonsense"):
        bngsim.Simulator(model, method="nonsense")
