"""Did a change to the held engine change any run? Two records, compared bit by bit (#2428).

``record FOLDER`` runs the held engine on these sets of runs and writes down what each
one gave, to the last bit (``held_recorder.py``):

* ``--tests``: every test file that uses the held engine, but for the few runs a test
  starts in a process of its own;
* ``--others``: the other test files that have an event or a switch, with the default
  engine's runs put on the held engine. Many of their checks fail there, as the two
  engines refuse different things and say so in other words, but each run counts here.
  They reach parts of the engine that its own tests do not;
* ``--suite``: the discontinuity suite (``parity_checks/discontinuity``), 21,000 runs
  against closed forms, with ``switches="held"``;
* ``--net DIR`` and ``--sbml DIR``: every model under a directory, plain and with six
  sensitivity columns, over the run ``corpus.py`` gives it.

``compare BEFORE AFTER`` reads two such folders, made in two checkouts on the same
machine, and says which runs differ and in what. It exits 1 if one does. A change that
only moves code has to give no difference. For one that is meant to move some runs, it
lists them, and with ``--arrays`` given to both records it says by how much.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import io
import json
import multiprocessing
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))


# ── Recording ────────────────────────────────────────────────────────────────


#: Tests that take many minutes on the held engine, which they are not written for. The
#: first fires 38,000 events that each change a parameter, and the engine works out the
#: rest of its plan again at each (#2435). The planner writes out in full the rules nested
#: 18 to 40 deep of the second, and the derived parameters nested 12 deep of the third.
OTHERS_LEFT_OUT = (
    "python/tests/test_delayed_event_priority.py"
    "::test_many_waiting_executions_are_not_passed_over_at_every_stop",
    "python/tests/test_jacobian_written_out_decline.py",
    "python/tests/test_sensitivity_derived_parameter_kink.py"
    "::test_a_bend_deep_in_a_derived_chain_is_judged_where_it_is_written",
)


def _test_files() -> dict[str, str]:
    return {
        file.relative_to(ROOT).as_posix(): file.read_text(encoding="utf-8")
        for file in sorted((ROOT / "python" / "tests").glob("test_*.py"))
    }


def other_test_files() -> list[str]:
    """The test files that have an event or a switch and do not run the held engine."""
    held = held_test_files()
    # The first is an event as Antimony has it, ``at time > 5: k = 1``.
    speaks = re.compile(
        r"""\bat\s+[^\n"']{1,150}:\s*\w+\s*=|at \(|<event|add_event|trigger|piecewise|\bif\("""
    )
    return [
        file
        for file, text in _test_files().items()
        if file not in held
        and not file.endswith("test_held_bit_identity.py")
        and speaks.search(text)
    ]


def held_test_files() -> list[str]:
    """The test files that run the held engine, but for the one that tests this tool, whose
    records of its own would mix with the one being made. A file can hand ``switches`` on
    from a list or a default, so one that has the word ``"held"`` and speaks of switches is
    taken. One too many costs its time alone."""
    return [
        file
        for file, text in _test_files().items()
        if "switches" in text
        and re.search(r"""["']held["']""", text)
        and not file.endswith("test_held_bit_identity.py")
    ]


def _record_tests(
    files: list[str], folder: Path, workers: int, arrays: bool, force: bool = False
) -> bool:
    """Runs the test files with the recorder in, and gives whether every test passed. A file
    or a process that is lost on the way ends it all (``pytest_sessionfinish``)."""
    env = {**os.environ, "HELD_RECORD_DIR": str(folder.resolve())}
    env["HELD_RECORD_ARRAYS"] = "1" if arrays else ""
    env["HELD_RECORD_FORCE"] = "1" if force else ""
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), *filter(None, [env.get("PYTHONPATH")])])
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-p",
        "held_recorder",
    ]
    # A file's tests all go to one process: those that share a model share its runs, which
    # are recorded under the test that is the first to ask for it.
    cmd += ["-q", "-n", str(workers), "--dist", "loadfile", *files]
    if force:
        # What fails is no news, so not a word of it.
        cmd += ["--tb=no", "-r", "N", *(f"--deselect={test}" for test in OTHERS_LEFT_OUT)]
    ended = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if ended not in (0, 1):  # 1 is a test that failed
        raise SystemExit(f"pytest did not run the tests: it ended with {ended}")
    return ended == 0


#: The suite's rows that take minutes each, left out unless ``--slow`` is given. This one
#: has 6,000 species; ``many_switches_300`` is the same model with 600.
SLOW = (("many_switches_3000", ()),)


def _suite_jobs(slow: bool) -> list[tuple]:
    _suite_path()
    from _cases import CASES

    rows = [(case.name, row) for case in CASES for row in case.rows()]
    # The longest first, so that the others run beside them.
    rows = [r for r in rows if slow and r in SLOW] + [r for r in rows if r not in SLOW]
    return [("suite", *r) for r in rows]


def _suite_path() -> None:
    for folder in ("rr_parity", "", "discontinuity"):
        path = str(ROOT / "parity_checks" / folder)
        if path not in sys.path:
            sys.path.insert(0, path)


def _corpus_jobs(net: Iterable[str], sbml: Iterable[str], every: int) -> list[tuple]:
    files: list[str] = []
    for folder, ending in [*((d, "*.net") for d in net), *((d, "*.xml") for d in sbml)]:
        found = [str(p) for p in sorted(Path(folder).rglob(ending))]
        if not found:  # nothing would be compared, and nothing would say so
            raise SystemExit(f"{folder} has no {ending} file")
        print(f"{folder}: {len(found)} models")
        files += found
    return [("corpus", f) for f in dict.fromkeys(files)][::every]


def _run_suite_job(name: str, row: tuple) -> list:
    """One parameter row of one case, each point's runs under the point's name."""
    import _sweep
    import held_recorder
    from _cases import BY_NAME

    case = BY_NAME[name]
    held_recorder.label(f"suite::{case.row_id(row)}#warm")
    run_point = _sweep.run_point

    def labelled(case, point, **kwargs):
        held_recorder.label(f"suite::{case.key(point)}")
        return run_point(case, point, **kwargs)

    _sweep.run_point = labelled
    try:
        rows = _sweep.run_row(case, row, options=_sweep.Options(sim={"switches": "held"}))
    finally:
        _sweep.run_point = run_point
    return [[r.model_id, r.method, r.outcome, r.subclass] for r in rows]


def _run_corpus_job(path: str) -> dict[str, str]:
    """One model from its start, plain and with columns."""
    import corpus
    import held_recorder

    out = {}
    for mode, columns in (("plain", 0), ("columns", 4)):
        held_recorder.label(f"corpus::{path}|{mode}")
        try:
            model = corpus._load(path)
            corpus._run(model, switches="held", **corpus._columns(model, columns))
            out[mode] = "ran"
        except Exception as e:  # noqa: BLE001 - a model that does not run is a row
            out[mode] = json.dumps(held_recorder._read_error(e), sort_keys=True)
    return out


def _run_job(kind: str, *what) -> object:
    return {"suite": _run_suite_job, "corpus": _run_corpus_job}[kind](*what)


def _worker(pipe, folder: str, arrays: bool, run: Callable[..., object]) -> None:
    """Runs jobs until it is told to stop. Each leaves its runs' lines, and one of its
    own with how it ended."""
    import logging

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _suite_path()
    import held_recorder

    logging.disable(logging.WARNING)
    recorder = held_recorder.install(folder, arrays)
    pipe.send("ready")
    while (job := pipe.recv()) is not None:
        recorder.job = _job_name(job)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                ended = run(*job)
        except Exception:  # noqa: BLE001 - reported, and compared
            ended = {"error": traceback.format_exc()}
        recorder.write({"who": recorder.job, "n": "job", "ended": ended})
        pipe.send(None)


def _job_name(job: tuple) -> str:
    return "::".join(str(x) for x in job)


#: A worker process is replaced after this many jobs, so that none grows for ever.
JOBS_EACH = 150


def _run_jobs(
    jobs: list[tuple],
    folder: Path,
    workers: int,
    limit: float,
    arrays: bool = False,
    run: Callable[..., object] = _run_job,
) -> list[dict]:
    """Runs ``run(*job)`` for each of ``jobs``, in ``workers`` processes that outlive a job.
    A job that kills its process, or takes over ``limit`` seconds, costs that job alone:
    these are given back, and are lines of the record too. A process that does not start,
    or dies between two jobs, ends it all."""
    context = multiprocessing.get_context("spawn")
    todo = collections.deque(enumerate(jobs, 1))
    lost: list[dict] = []
    failed: list[BaseException] = []
    began = time.monotonic()

    def start():
        mine, theirs = context.Pipe()
        process = context.Process(
            target=_worker, args=(theirs, str(folder), arrays, run), daemon=True
        )
        process.start()
        theirs.close()
        mine.recv()  # it is ready, so its first job's time is that job's
        return process, mine

    def serve() -> None:
        process, pipe, left = None, None, 0
        while todo and not failed:
            try:
                k, job = todo.popleft()
            except IndexError:  # another thread took the last one
                break
            if not left:
                if process is not None:
                    pipe.send(None)
                    process.join()
                (process, pipe), left = start(), JOBS_EACH
            pipe.send(job)
            left -= 1
            try:
                how = "" if pipe.poll(limit) else f"took over {limit:g} s"
                if not how:
                    pipe.recv()
            except EOFError:
                how = "its process died"
            if how:
                lost.append({"who": _job_name(job), "n": "job", "ended": {"lost": how}})
                process.kill()
                process, left = None, 0
            if k % 500 == 0:
                print(
                    f"{k} of {len(jobs)} jobs, {time.monotonic() - began:.0f} s",
                    flush=True,
                )
        if process is not None:
            pipe.send(None)
            process.join()

    def serve_or_say_why() -> None:
        try:
            serve()
        except BaseException as e:  # noqa: BLE001 - a thread's own is only printed
            failed.append(e)

    threads = [threading.Thread(target=serve_or_say_why) for _ in range(min(workers, len(jobs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise RuntimeError(
            "the jobs were not all run: a worker did not start, or died between two jobs"
        ) from failed[0]
    text = "".join(json.dumps(row) + "\n" for row in lost)
    (folder / "lost.jsonl").write_text(text, encoding="utf-8")
    return lost


def _build() -> dict[str, str]:
    """What is being recorded: this checkout's commit, and the bngsim that runs."""
    import bngsim
    import bngsim._bngsim_core as core

    if ROOT not in Path(bngsim.__file__).resolve().parents:
        raise SystemExit(
            f"`import bngsim` gives {bngsim.__file__}, which is not of this checkout ({ROOT}). "
            "The record would be of that one's engine."
        )

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    changed = " with uncommitted changes" if git("status", "--porcelain", "-uno") else ""
    python = hashlib.sha256()
    for file in sorted([*Path(bngsim.__file__).parent.rglob("*.py"), *HERE.glob("*.py")]):
        python.update(file.read_bytes())
    return {
        "checkout": str(ROOT),
        "commit": git("rev-parse", "HEAD") + changed,
        "core": hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        "python": python.hexdigest(),
    }


def record(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = _suite_jobs(args.slow) if args.suite else []
    jobs += _corpus_jobs(args.net, args.sbml, args.every)
    if not (jobs or args.tests or args.others):
        raise SystemExit(
            "nothing to record: give --tests, --others, --suite, --net DIR or --sbml DIR"
        )
    build = _build()
    passed = True
    if args.tests:
        passed = _record_tests(held_test_files(), folder, args.workers, args.arrays)
    if args.others:
        _record_tests(other_test_files(), folder, args.workers, args.arrays, force=True)
    lost = _run_jobs(jobs, folder, args.workers, args.limit, args.arrays) if jobs else []
    now = _build()
    if any(now[code] != build[code] for code in ("core", "python")):
        raise SystemExit("the code changed while it was recorded: record it again")
    runs = read_record(folder)
    if unread := [(key, row["unread"]) for key, row in runs.items() if "unread" in row]:
        raise SystemExit(
            f"held_recorder.py could not read {len(unread)} of the runs, and has to be taught "
            f"what is new in them. The first is {unread[0][0]}: {unread[0][1]}"
        )
    # Last, so that a recording that was cut short has none and is not compared.
    sets = ("tests", "others", "suite", "slow", "net", "sbml")
    asked = {name: getattr(args, name) for name in sets}
    about = {**build, "asked": {**asked, "every": args.every}, "passed": passed}
    (folder / "about.json").write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")
    returned = sum("result" in r for r in runs.values())
    print(f"{folder}: {_count(runs)}, {returned} returned")
    if args.suite and not args.slow:
        print(f"left out, as they take minutes each: {', '.join(name for name, _ in SLOW)}")
    for row in lost:
        print(f"LOST {row['who']}: {row['ended']['lost']}")
    if not passed:
        print("PROBLEM a test failed, so what it would have run after that is not in the record")
    return 0 if passed and returned else 1


# ── Comparing ────────────────────────────────────────────────────────────────

Key = tuple[str, object]


def _count(record: dict[Key, dict]) -> str:
    """What the lines of a record are, in words."""
    kinds = collections.Counter(
        "" if isinstance(n, int) else str(n).rstrip("0123456789") for _, n in record
    )
    names = {
        "": "held runs",
        "call": "calls of run()",
        "built": "simulators made or refused",
        "job": "models or cases",
    }
    return ", ".join(f"{kinds[k]} {name}" for k, name in names.items() if kinds[k])


def read_record(folder: Path) -> dict[Key, dict]:
    """Every line of a record, by whose run it is and its number."""
    out: dict[Key, dict] = {}
    for file in sorted(Path(folder).glob("*.jsonl")):
        for i, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            try:
                # NaN is kept as its name, since it is not equal to itself.
                row = json.loads(line, parse_constant=str)
            except json.JSONDecodeError:
                raise SystemExit(f"{file}:{i} is damaged: record it again") from None
            key = (row["who"], row["n"])
            if key in out:
                raise SystemExit(f"{folder}: {key} is there twice")
            out[key] = row
    if not out:
        raise SystemExit(f"{folder} holds no record")
    return out


def _flat(row: dict, before: str = "") -> Iterator[tuple[str, object]]:
    for name, value in row.items():
        if isinstance(value, dict):
            yield from _flat(value, f"{before}{name}.")
        elif name != "arrays":
            yield before + name, value


#: What a run was given or did on the way, where the rest is what it gave.
ON_THE_WAY = ("plan", "asked", "told", "replans")


def _under(field: str, names: Iterable[str]) -> bool:
    return any(field == name or field.startswith(name + ".") for name in names)


@dataclasses.dataclass
class Comparison:
    """Two records, matched run by run."""

    same: int = 0
    #: The runs that differ, each with the fields that do.
    differ: dict[Key, list[str]] = dataclasses.field(default_factory=dict)
    #: The runs the second record does not have.
    missing: list[Key] = dataclasses.field(default_factory=list)
    #: The runs only the second one has, of a test or model the first has too.
    extra: list[Key] = dataclasses.field(default_factory=list)
    #: The runs only the second one has, of a test or model the first does not have.
    new: list[Key] = dataclasses.field(default_factory=list)
    #: The runs that ran out of time in both, which says nothing, and those that only one
    #: record has of a job that did: it got further there.
    timed_out: list[Key] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.same > 0 and not (self.differ or self.missing or self.extra)


def _no_time_left(row: dict) -> bool:
    ended = row.get("ended")
    lost = ended.get("lost", "") if isinstance(ended, dict) else ""
    return row.get("raised", {}).get("code") == "run.timeout" or lost.startswith("took over")


def compare(
    before: dict[Key, dict], after: dict[Key, dict], ignore: Iterable[str] = ()
) -> Comparison:
    """``ignore`` names fields to leave out, a whole group (``plan``) or one of it
    (``plan.roots.gp``)."""
    ignore = tuple(ignore)
    out = Comparison()
    askers = {who for who, _ in before}
    late = {
        who
        for (who, n), a in before.items()
        if n == "job" and _no_time_left(a) and _no_time_left(after.get((who, n), {}))
    }
    for key, a in before.items():
        b = after.get(key)
        if b is None:
            (out.timed_out if a.get("job") in late else out.missing).append(key)
            continue
        if _no_time_left(a) and _no_time_left(b):
            out.timed_out.append(key)
            continue
        x, y = dict(_flat(a)), dict(_flat(b))
        fields = [
            f
            for f in sorted(x.keys() | y.keys())
            if not _under(f, ignore) and (f not in x or f not in y or x[f] != y[f])
        ]
        if fields:
            out.differ[key] = fields
        else:
            out.same += 1
    for key, b in after.items():
        if key not in before:
            known = out.extra if key[0] in askers else out.new
            (out.timed_out if b.get("job") in late else known).append(key)
    return out


def _arrays(folder: Path, row: dict) -> dict[str, np.ndarray]:
    name, start, size = row["arrays"]
    with open(folder / name, "rb") as f:
        f.seek(start)
        return dict(np.load(io.BytesIO(f.read(size))))


def gaps(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, float]:
    """How far apart two runs' arrays are: for each, the largest gap as a share of that
    quantity's largest value in the run. ``inf`` where one has a value, a shape or an
    array the other does not have."""
    out = {}
    for name in sorted(a.keys() | b.keys()):
        x, y = a.get(name), b.get(name)
        if x is None or y is None or x.shape != y.shape:
            out[name] = np.inf
            continue
        if x.dtype.kind not in "fiu":
            continue
        x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
        if not np.array_equal(x, y, equal_nan=True):
            if not np.array_equal(np.isfinite(x), np.isfinite(y)):
                out[name] = np.inf
                continue
            size = np.maximum(np.abs(x), np.abs(y))
            size = np.nanmax(np.where(np.isfinite(size), size, 0.0), axis=0)
            with np.errstate(all="ignore"):
                gap = np.where(x == y, 0.0, np.abs(x - y) / size)
            out[name] = float(np.nanmax(gap))
    return out


def _about(folder: Path) -> dict:
    file = folder / "about.json"
    if not file.is_file():
        raise SystemExit(f"{folder} is not a whole record: its recording did not end")
    return json.loads(file.read_text(encoding="utf-8"))


def report(before: Path, after: Path, ignore: Iterable[str] = (), show: int = 10) -> bool:
    """Prints how two records compare, and gives whether they are the same."""
    about = [_about(before), _about(after)]
    if about[0]["asked"] != about[1]["asked"]:
        raise SystemExit(
            f"the two are not records of the same runs: {before} has {about[0]['asked']}, "
            f"and {after} has {about[1]['asked']}"
        )
    a, b = read_record(before), read_record(after)
    for folder, what in zip((before, after), about, strict=True):
        print(f"{folder}: commit {what['commit']} in {what['checkout']}")
    if all(about[0][code] == about[1][code] for code in ("core", "python")):
        print("NOTE both records are of the same build")
    passed = all(what["passed"] for what in about)
    if not passed:
        print("PROBLEM a test failed in one of them, and what it had left to run is not there")
    c = compare(a, b, ignore)
    print(f"{c.same} of {len(a)} are the same to the last bit ({_count(a)})")
    if ignore:
        print(f"  not looked at: {', '.join(ignore)}")
    gave = {k for k, fields in c.differ.items() if any(not _under(f, ON_THE_WAY) for f in fields)}
    print(f"{len(gave)} gave something else")
    print(f"{len(c.differ) - len(gave)} gave the same, and differ in the plan or a replan alone")
    print(f"{len(c.missing)} are missing from {after}, and {len(c.extra)} there are extra")
    print(f"{len(c.new)} are of tests or models that only {after} has")
    if c.timed_out:
        print(f"{len(c.timed_out)} ran out of time in both, so they were not compared")
    for field, n in collections.Counter(f for fs in c.differ.values() for f in fs).most_common():
        print(f"  {n:6d} differ in {field}")
    measured = {
        k: gaps(_arrays(before, a[k]), _arrays(after, b[k]))
        for k in gave
        if "arrays" in a[k] and "arrays" in b[k]
    }
    if measured:
        print("the largest gap in each run, as a share of the quantity's largest value:")
        largest = {k: max(g.values(), default=0.0) for k, g in measured.items()}
        for k in sorted(largest, key=lambda k: -largest[k])[:show]:
            print(f"  {largest[k]:.2g}  {k}")
    for title, keys in (
        ("differs", c.differ),
        ("missing", c.missing),
        ("extra", c.extra),
    ):
        for k in list(keys)[:show]:
            print(f"{title}: {k}")
            if title == "differs":
                x, y = dict(_flat(a[k])), dict(_flat(b[k]))
                for f in c.differ[k][:show]:
                    print(f"    {f}: {x.get(f, 'not there')} -> {y.get(f, 'not there')}")
    return c.ok and passed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="run the held engine and write down what each run gives")
    rec.add_argument("folder", help="where the record goes: a new folder")
    rec.add_argument("--tests", action="store_true", help="the test files of the held engine")
    rec.add_argument(
        "--others",
        action="store_true",
        help="the default engine's test files that have an event or a switch, on the held one",
    )
    rec.add_argument("--suite", action="store_true", help="the discontinuity suite")
    rec.add_argument("--slow", action="store_true", help="the suite's rows that take minutes too")
    rec.add_argument("--net", action="append", default=[], help="a directory of .net files")
    rec.add_argument("--sbml", action="append", default=[], help="a directory of SBML .xml files")
    rec.add_argument("--every", type=int, default=1, help="only every Nth model")
    rec.add_argument("--workers", type=int, default=4)
    rec.add_argument("--limit", type=float, default=600.0, help="seconds a model or case may take")
    rec.add_argument("--arrays", action="store_true", help="keep each run's arrays too")
    com = sub.add_parser("compare", help="compare two records")
    com.add_argument("before", type=Path)
    com.add_argument("after", type=Path)
    com.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="FIELD",
        help="a field to leave out, as the report names it: plan, or plan.roots.gp",
    )
    com.add_argument("--show", type=int, default=10, help="how many runs to list")
    args = ap.parse_args(argv)
    if args.command == "record":
        return record(args)
    return 0 if report(args.before, args.after, args.ignore, args.show) else 1


if __name__ == "__main__":
    raise SystemExit(main())
