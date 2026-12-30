"""``--deadline`` bounds a whole ``bngsim`` command (issue #2016).

Before, ``--timeout`` bounded the run only, and loading the model, BNG2.pl, a
cold compile and a check's reruns each had a limit of their own or none, so a
command given ``--timeout 60`` could take half an hour. ``--deadline SECONDS``
counts from the command's start, over every phase. Past it the command exits 5
with ``run.timeout``, names the phase it was in and the seconds spent in each,
and stops BNG2.pl or the compiler first.

Each phase is made slow by a stand-in: a Python call made to sleep, a BNG2.pl
that sleeps, a compiler that sleeps. A stand-in child writes its pid, so the
test can see it is gone when the command is.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import types
from pathlib import Path

import bngsim
import pytest
from bngsim import _cli, _phases

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _codegen_backend import under_jit_no_cc_artifact  # noqa: E402

DECAY = str(bngsim.examples.path("decay", "sbml"))

#: Seconds past the deadline a command may take to report and end: starting
#: Python, the watchdog's report, and the children stopped.
ALLOWANCE = 8.0

#: The suffix this Python's pathlib reads in "..npz", as Result.save does.
_DOTS_SUFFIX = Path("..npz").suffix

posix_only = pytest.mark.skipif(
    os.name != "posix", reason="POSIX-specific: the stand-ins are /bin/sh scripts"
)


def _bngsim(*args: str, script: str = "", env: dict | None = None, cwd=None):
    code = script + f"\nfrom bngsim._cli import main\nraise SystemExit(main({list(args)!r}))\n"
    start = time.monotonic()
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=_env(env),
        cwd=cwd,
    )
    return run, time.monotonic() - start


def _env(extra: dict | None) -> dict:
    """The environment for a command: this one's, with *extra*. Where *extra*
    names a BNGPATH, a BNG2_PL of the caller's (which BNGsim reads first) is
    dropped, so the stand-in is the BNG2.pl run."""
    env = {**os.environ, **(extra or {})}
    if extra and "BNGPATH" in extra:
        env.pop("BNG2_PL", None)
    return env


def _deadline_error(run, deadline: float, elapsed: float, phase: str) -> dict:
    assert run.returncode == _cli.EXIT_TIMEOUT, (run.returncode, run.stderr)
    assert run.stdout == ""
    error = json.loads(run.stderr)
    assert error["code"] == "run.timeout"
    details = error["details"]
    assert details["limit"] == "--deadline"
    assert details["timeout"] == deadline
    assert details["phase"] == phase, error
    assert phase in details["phases"]
    assert sum(details["phases"].values()) == pytest.approx(details["elapsed"], abs=0.5)
    assert details["elapsed"] >= deadline
    assert "--deadline" in error["message"]
    assert error["remedies"] == [{"kind": "pass_argument", "argument": "--deadline"}]
    assert deadline <= elapsed < deadline + ALLOWANCE
    return error


def _gone(pid: int) -> bool:
    for _ in range(20):  # a killed child is reaped by init, not at once
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.1)
    return False


def _until_started(run_with, deadline: float, pidfile: Path):
    """Run ``run_with(deadline)`` until its patched step has started a child
    and written the child's pid to *pidfile* (or, with no child, any text that
    says it began); return the run, its time and the deadline it had.

    On a loaded machine a command can use up its whole deadline before the
    patched step begins: no child is started and the test checks nothing
    (#2419). Such a run, which must have ended at its deadline, is repeated
    with twice the deadline, twice at most.
    """
    for _ in range(3):
        run, elapsed = run_with(deadline)
        for _ in range(50):  # a shell writes the file after its child starts
            if pidfile.exists() and pidfile.read_text().strip():
                return run, elapsed, deadline
            time.sleep(0.1)
        assert run.returncode == _cli.EXIT_TIMEOUT, (run.returncode, run.stderr)
        deadline *= 2
    pytest.fail(f"the patched step began in none of three runs: {run.returncode} {run.stderr}")


# ─── Each phase ─────────────────────────────────────────────────────────────


def test_a_slow_load_is_stopped_and_named():
    slow = "import time, bngsim\nbngsim.Model.load = lambda *a, **k: time.sleep(60)\n"
    run, elapsed = _bngsim("inspect", DECAY, "--deadline", "2", "--json", script=slow)
    error = _deadline_error(run, 2.0, elapsed, "load")
    assert "while loading the model" in error["message"]


def test_a_slow_run_is_stopped_and_named():
    slow = "import time, bngsim\nbngsim.Simulator.run = lambda self, *a, **k: time.sleep(60)\n"
    run, elapsed = _bngsim("run", DECAY, "--t-end", "1", "--deadline", "4", "--json", script=slow)
    error = _deadline_error(run, 4.0, elapsed, "run")
    # And compile, where the model is compiled (BNGSIM_CODEGEN_THRESHOLD=1).
    assert {"load", "run"} <= set(error["details"]["phases"]) <= {"load", "run", "compile"}
    assert "while running" in error["message"]


def test_a_slow_check_is_stopped_and_named():
    slow = "import time, bngsim\nbngsim.Result.check = lambda self, *a, **k: time.sleep(60)\n"
    run, elapsed = _bngsim(
        "check", DECAY, "--t-end", "1", "--deadline", "4", "--json", script=slow
    )
    error = _deadline_error(run, 4.0, elapsed, "check")
    assert {"load", "run", "check"} <= set(error["details"]["phases"])
    assert set(error["details"]["phases"]) <= {"load", "run", "check", "compile"}
    # The run had finished: its output is not lost with the checks (round 8).
    finished = error["details"]["finished"]
    assert finished["record"]["run"]["method"] == "ode" and "digest" in finished
    assert "details.finished" in error["message"]


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_slow_bng2_is_stopped_with_the_command(tmp_path):
    bng = tmp_path / "bng"
    bng.mkdir()
    pidfile = tmp_path / "bng2.pid"
    (bng / "BNG2.pl").write_text(
        "open(my $f, '>', $ENV{FAKE_PIDFILE}); print $f $$; close $f; sleep 120;\n"
    )
    model = tmp_path / "m.bngl"
    model.write_text(
        "begin model\nbegin parameters\nk 1\nend parameters\n"
        "begin molecule types\nA()\nend molecule types\n"
        "begin seed species\nA() 10\nend seed species\n"
        "begin observables\nMolecules A A()\nend observables\n"
        "begin reaction rules\nA() -> 0 k\nend reaction rules\nend model\n"
    )
    env = {"BNGPATH": str(bng), "FAKE_PIDFILE": str(pidfile)}
    # 15 s, as the compile tests: on a loaded machine the stop can fall while
    # the model is still loading, before BNG2.pl has started.
    run, elapsed = _bngsim(
        "run", str(model), "--network", "--t-end", "1", "--deadline", "15", "--json", env=env
    )
    error = _deadline_error(run, 15.0, elapsed, "generate")
    assert "generating the network" in error["message"]
    assert _gone(int(pidfile.read_text()))


@posix_only
@under_jit_no_cc_artifact
@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_a_slow_compile_is_stopped_and_the_next_command_compiles(tmp_path):
    # The compiler sleeps until `fast` exists, then is cc. A sensitivity run
    # compiles the model's code, here from an empty cache.
    pids, fast, cache = tmp_path / "cc.pids", tmp_path / "fast", tmp_path / "cache"
    cc = tmp_path / "cc"
    cc.write_text(
        f'#!/bin/sh\n[ -e "{fast}" ] && exec cc "$@"\necho $$ >> "{pids}"\nexec sleep 120\n'
    )
    cc.chmod(0o755)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    env = {"CC": str(cc), "BNGSIM_CODEGEN_CACHE_DIR": str(cache), "TMPDIR": str(tmp)}
    args = ("run", DECAY, "--t-end", "1", "--sensitivity-params", "k", "--json")
    # 15 s, as the sharded test below: on a loaded machine the stop can fall
    # before the compiler has started.
    run, elapsed = _bngsim(*args, "--deadline", "15", env=env)
    error = _deadline_error(run, 15.0, elapsed, "compile")
    assert "compiling the model's code" in error["message"]
    # The stop is not a failed compile the run falls back from (round 3).
    assert "codegen failed" not in run.stderr
    started = [int(p) for p in pids.read_text().split()]
    assert started and all(_gone(p) for p in started)
    # Nothing half-built was left to be taken for a library.
    assert not [p for p in cache.iterdir() if p.suffix in (".so", ".dylib", ".dll", ".c")]
    # Nor a toolchain probe's folder, nor the compiler's own temp files (round 8).
    assert list(tmp.iterdir()) == []
    fast.touch()
    again, _ = _bngsim(*args, "--deadline", "120", env=env)
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout)["record"]["run"]["sensitivity_params"] == ["k"]


# ─── Everything else ────────────────────────────────────────────────────────


def test_a_command_inside_its_deadline_is_unchanged():
    plain, _ = _bngsim("run", DECAY, "--t-end", "10", "--n-points", "3", "--json")
    bounded, _ = _bngsim(
        "run", DECAY, "--t-end", "10", "--n-points", "3", "--deadline", "120", "--json"
    )
    assert plain.returncode == bounded.returncode == 0, bounded.stderr
    a, b = json.loads(plain.stdout), json.loads(bounded.stdout)
    assert a["digest"] == b["digest"]


def test_without_json_the_error_is_a_line_of_text():
    slow = "import time, bngsim\nbngsim.Simulator.run = lambda self, *a, **k: time.sleep(60)\n"
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--deadline", "4", script=slow)
    assert run.returncode == _cli.EXIT_TIMEOUT and run.stdout == ""
    assert "bngsim: error [run.timeout]: the command took longer than 4 s" in run.stderr


@pytest.mark.parametrize(
    "command",
    [
        "inspect",
        "run",
        "check",
        "run-until",
        "run-batch",
        "parameter-scan",
        "steady-state",
        "steady-state-batch",
        "steady-states",
        "run-bngl",
    ],
)
def test_every_command_that_loads_a_model_takes_it(command):
    _cli._build_parser()
    assert "--deadline" in _cli._SUBPARSERS[command].format_help()


@pytest.mark.parametrize("bad", ["0", "-1", "inf", "x"])
def test_the_deadline_is_a_positive_number_of_seconds(bad):
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--deadline", bad, "--json")
    assert run.returncode == _cli.EXIT_USAGE, run.stderr
    assert json.loads(run.stderr)["details"]["argument"] == "--deadline"


def test_timeout_still_bounds_the_run_alone():
    slow = (
        "import time, bngsim\nbngsim.Simulator.steady_state = lambda self, **k: time.sleep(60)\n"
    )
    run, _ = _bngsim(
        "steady-state", DECAY, "--timeout", "1", "--deadline", "60", "--json", script=slow
    )
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    error = json.loads(run.stderr)
    assert error["message"].startswith("steady_state took longer than 1 s")
    assert "limit" not in error["details"]
    assert error["remedies"] == [{"kind": "pass_argument", "argument": "--timeout"}]


# ─── The phase ledger ───────────────────────────────────────────────────────


def test_time_is_charged_to_the_innermost_phase(monkeypatch):
    # A clock the test moves, so a busy machine's sleeps cannot skew it.
    now = [100.0]
    monkeypatch.setattr(_phases.time, "monotonic", lambda: now[0])
    # The listing begin() makes counts as load; here it is made at once.
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    try:
        _phases.begin("load")
        now[0] += 0.05
        _phases.switch("run")
        with _phases.phase("compile"):
            now[0] += 0.1
        now[0] += 0.05
        current, spent = _phases.snapshot()
    finally:
        _phases.end()
    assert current == "run"
    assert list(spent) == ["load", "run", "compile"]
    assert spent == pytest.approx({"load": 0.05, "run": 0.05, "compile": 0.1})


def test_nothing_is_counted_unless_a_command_turns_it_on():
    with _phases.phase("compile"):
        pass
    assert _phases.snapshot() == (None, {})


def test_a_child_is_stopped_only_while_it_runs(monkeypatch):
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    stopped = []
    try:
        _phases.begin("run")
        with _phases.started(lambda: "one", stopped.append):
            pass
        with _phases.started(lambda: "two", stopped.append):
            _phases.stop_children()
    finally:
        _phases.end()
    assert stopped == ["two"]


# ─── Review round 1 ─────────────────────────────────────────────────────────


def _chain_net(path: Path, n: int = 6000) -> str:
    """A chain of n species: its code is compiled in shards."""
    lines = ["begin parameters", "1 k 1", "end parameters", "begin species"]
    lines += [f"{i} S{i}() {1 if i == 1 else 0}" for i in range(1, n + 1)]
    lines += ["end species", "begin reactions"]
    lines += [f"{i} {i} {i + 1} k" for i in range(1, n)]
    lines += ["end reactions", "begin groups", "1 S1 1", "end groups"]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _sleeping_cc(tmp_path: Path) -> tuple[Path, Path]:
    pids = tmp_path / "cc.pids"
    cc = tmp_path / "cc"
    cc.write_text(f'#!/bin/sh\necho $$ >> "{pids}"\nexec sleep 120\n')
    cc.chmod(0o755)
    return cc, pids


@posix_only
@under_jit_no_cc_artifact
@pytest.mark.parametrize("supervised", [True, False], ids=["supervised", "unsupervised"])
def test_a_sharded_compile_leaves_no_compiler_and_no_debris(tmp_path, supervised):
    # Unsupervised is the path Windows and a frozen Python take. There, a pool
    # thread that saw its compile killed started the next unit, which nothing
    # stopped, and the shard directory stayed in the cache.
    cc, pids = _sleeping_cc(tmp_path)
    cache = tmp_path / "cache"
    script = (
        ""
        if supervised
        else ("import bngsim._codegen as cg\ncg._compile_supervisor_python = lambda: None\n")
    )
    env = {"CC": str(cc), "BNGSIM_CODEGEN_CACHE_DIR": str(cache), "BNGSIM_CODEGEN_JOBS": "4"}
    net = _chain_net(tmp_path / "chain.net")
    run, elapsed = _bngsim(
        "run", net, "--t-end", "1", "--deadline", "15", "--json", script=script, env=env
    )
    # 15 s, not 6: in a loaded pre-push run (6 workers, 27k tests) writing the
    # 6,000 species' code took the whole of 6 s, the deadline fell in the
    # compile phase before any compiler started, and there was no cc.pids to
    # read. The compiler sleeps 120 s, so the stop is still mid-compile.
    _deadline_error(run, 15.0, elapsed, "compile")
    time.sleep(0.5)  # a unit a pool thread would start after the stop
    started = [int(p) for p in pids.read_text().split()]
    assert started and all(_gone(p) for p in started), started
    assert len(pids.read_text().split()) == len(started)  # and none since
    assert sorted(p.name for p in cache.iterdir() if not p.name.endswith(".json")) == []


@posix_only
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
def test_the_error_reaches_stderr_and_an_unregistered_child_is_stopped(tmp_path):
    # As AMICI's build does: standard error pointed at a log, and a child
    # process bngsim did not start itself.
    log, pidfile = tmp_path / "build.log", tmp_path / "child.pid"
    slow = f"""
import os, subprocess, time, bngsim
def run(self, *a, **k):
    child = subprocess.Popen(["sleep", "120"])
    open({str(pidfile)!r}, "w").write(str(child.pid))
    fd = os.open({str(log)!r}, os.O_WRONLY | os.O_CREAT)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    time.sleep(60)
bngsim.Simulator.run = run
"""
    for json_flag in (["--json"], []):
        run, _ = _bngsim("run", DECAY, "--t-end", "1", "--deadline", "4", *json_flag, script=slow)
        assert run.returncode == _cli.EXIT_TIMEOUT
        assert "the command took longer than 4 s" in run.stderr, (json_flag, run.stderr)
        assert _gone(int(pidfile.read_text()))


def test_out_is_written_whole_or_not_at_all(tmp_path):
    out = tmp_path / "run.csv"
    out.write_text("the file that was there\n")
    slow = """
import time, bngsim
def to_csv(self, path, **kw):
    open(path, "w").write("time,A\\n0,1\\n")
    time.sleep(60)
bngsim.Result.to_csv = to_csv
"""
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    env = {"TMPDIR": str(tmp)}
    run, elapsed = _bngsim(
        "run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", "4", "--json",
        script=slow, env=env,
    )  # fmt: skip
    _deadline_error(run, 4.0, elapsed, "run")
    assert out.read_text() == "the file that was there\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.csv", "tmp"]
    assert list(tmp.iterdir()) == []
    # Whole, it is put in place.
    done, _ = _bngsim(
        "run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", "120", "--json", env=env
    )
    assert done.returncode == 0, done.stderr
    assert out.read_text().startswith("time")
    assert list(tmp.iterdir()) == []


def _bng2_standin(tmp_path: Path, body: str, actions: str = "") -> tuple[dict, Path]:
    bng = tmp_path / "bng"
    bng.mkdir()
    (bng / "BNG2.pl").write_text(body)
    model = tmp_path / "m.bngl"
    model.write_text(
        "begin model\nbegin parameters\nk 1\nend parameters\n"
        "begin molecule types\nA()\nend molecule types\n"
        "begin seed species\nA() 10\nend seed species\n"
        "begin observables\nMolecules A A()\nend observables\n"
        "begin reaction rules\nA() -> 0 k\nend reaction rules\nend model\n" + actions
    )
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    env = {
        "BNGPATH": str(bng),
        "BNGSIM_BNGL_CACHE_DIR": str(tmp_path / "bnglcache"),
        "TMPDIR": str(tmp),
    }
    return env, model


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_bng2_that_fails_after_writing_part_of_a_network_is_refused(tmp_path):
    # On main this was a run of the part: exit 0, no observables, and cached.
    body = (
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
        "open(my $f, '>', \"$dir/$src.net\");\n"
        'print $f "begin parameters\\n1 k 1\\nend parameters\\nbegin species\\n'
        '1 A() 10\\nend species\\nbegin reactions\\n1 1 0 k\\nend reactions\\n";\n'
        "close $f; exit 1;\n"
    )
    env, model = _bng2_standin(tmp_path, body)
    run, _ = _bngsim("run", str(model), "--network", "--t-end", "1", "--json", env=env)
    assert run.returncode == _cli.EXIT_ERROR, run.stderr
    message = json.loads(run.stderr)["message"]
    assert (
        "BNG2.pl failed on m.bngl (exit 1), so no network it may have written is used" in message
    )
    cache = tmp_path / "bnglcache"
    assert not cache.exists() or list(cache.iterdir()) == []


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_bng2s_scratch_directory_is_removed_at_the_deadline(tmp_path):
    env, model = _bng2_standin(tmp_path, "sleep 120;\n")
    # 15 s, as the compile tests: on a loaded machine the stop can fall while
    # the model is still loading, before BNG2.pl has started.
    run, elapsed = _bngsim(
        "run", str(model), "--network", "--t-end", "1", "--deadline", "15", "--json", env=env
    )
    _deadline_error(run, 15.0, elapsed, "generate")
    assert [
        p.name for p in (tmp_path / "tmp").iterdir() if p.name.startswith("bngsim-bngl-")
    ] == []


def test_phases_are_marked_on_the_thread_that_began_counting():
    import threading

    seen = []

    def command():
        try:
            _phases.begin("load")
            with _phases.phase("generate"):
                seen.append(_phases.snapshot()[0])
        finally:
            _phases.end()

    t = threading.Thread(target=command)
    t.start()
    t.join()
    assert seen == ["generate"]


def test_no_child_starts_once_the_command_is_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    started = []
    junk = tmp_path / "half-built"
    junk.mkdir()
    try:
        _phases.begin("run")
        with _phases.scratch(junk):
            _phases.stop_children()
        assert not junk.exists()
        with (
            pytest.raises(_phases.Stopping),
            _phases.started(lambda: started.append("late"), lambda p: None),
        ):
            pass
        assert started == []
    finally:
        _phases.end()
    with _phases.started(lambda: started.append("after"), lambda p: None):
        pass
    assert started == ["after"]


#: The first run is real; every rerun a check makes takes 60 s unless its
#: timeout is shorter, and then raises at the timeout, as a run does.
_SLOW_RERUNS = """
import time, bngsim
from bngsim import SimulationTimeout
real = bngsim.Simulator.run
calls = []
def run(self, *a, timeout=None, **k):
    calls.append(1)
    if len(calls) == 1:
        return real(self, *a, timeout=timeout, **k)
    wait = 60.0 if timeout is None else min(60.0, timeout)
    time.sleep(wait)
    raise SimulationTimeout("stand-in rerun", timeout=wait, elapsed=wait)
bngsim.Simulator.run = run
"""


def test_check_fits_its_reruns_in_the_deadline_and_reports():
    # The default --budget is 600 s; the deadline leaves about 10.
    run, elapsed = _bngsim(
        "check", DECAY, "--t-end", "1", "--deadline", "12", "--json", script=_SLOW_RERUNS
    )
    assert run.returncode == _cli.EXIT_CHECK_FAILED, (run.returncode, run.stderr)
    assert elapsed < 12 + ALLOWANCE
    d = json.loads(run.stdout)
    assert d["record"]["run"]["method"] == "ode"
    statuses = {c["name"]: c["status"] for c in d["check"]["checks"]}
    assert "timeout" in statuses.values(), statuses


def test_check_keeps_its_budget_where_the_deadline_leaves_more():
    args = _cli._build_parser().parse_args(["check", DECAY, "--t-end", "1", "--budget", "30"])
    args.deadline = 1000.0
    try:
        _phases.begin("run")
        assert _cli._check_budget(args) == 30.0
        args.deadline = 20.0
        assert 0 < _cli._check_budget(args) <= 20.0 - 2.0
    finally:
        _phases.end()
    args.deadline = None
    assert _cli._check_budget(args) == 30.0


# ─── Review round 2 ─────────────────────────────────────────────────────────


@posix_only
@pytest.mark.parametrize("limit", ["--deadline", "--timeout"])
def test_a_process_the_command_inherited_is_left_alone(tmp_path, limit):
    # As `bash -c 'bngsim ... 2> >(tee log >&2)'` hands bngsim its tee: a child
    # the process had before the command began is not the command's to stop.
    pidfile = tmp_path / "inherited.pid"
    script = f"""
import subprocess, time, bngsim
inherited = subprocess.Popen(
    ["sleep", "120"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
)
open({str(pidfile)!r}, "w").write(str(inherited.pid))
bngsim.Simulator.steady_state = lambda self, **k: time.sleep(60)
"""
    run, _ = _bngsim("steady-state", DECAY, limit, "3", "--json", script=script)
    pid = int(pidfile.read_text())
    try:
        assert run.returncode == _cli.EXIT_TIMEOUT
        assert json.loads(run.stderr)["code"] == "run.timeout"
        os.kill(pid, 0)  # still running
    finally:
        with contextlib.suppress(OSError):
            os.kill(pid, 9)


def test_stopping_survives_a_cleanup_that_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    later = tmp_path / "later"
    later.mkdir()
    ran = []

    def boom(*a):
        raise OSError("ESTALE")

    try:
        _phases.begin("run")
        monkeypatch.setattr(_phases, "_at_stop", [boom, lambda: ran.append(1)])
        with (
            _phases.started(lambda: "c", boom),
            _phases.scratch(tmp_path / "gone"),
            _phases.scratch(later),
        ):
            _phases.stop_children()
    finally:
        _phases.end()
    assert not later.exists() and ran == [1]


def _run_out(out: Path, ok: bool = True) -> subprocess.CompletedProcess:
    # Under a deadline: without one, the file is written as it always was.
    run, _ = _bngsim(
        "run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", "120", "--json"
    )
    if ok:
        assert run.returncode == 0, run.stderr
    return run


@posix_only
def test_out_through_a_link_writes_the_file_it_names(tmp_path):
    target = tmp_path / "target.csv"
    target.write_text("old\n")
    link = tmp_path / "link.csv"
    link.symlink_to(target)
    _run_out(link)
    assert link.is_symlink() and target.read_text().startswith("time")


@posix_only
def test_out_with_a_second_hard_link_updates_both_names(tmp_path):
    one, two = tmp_path / "one.csv", tmp_path / "two.csv"
    one.write_text("old\n")
    os.link(one, two)
    _run_out(one)
    assert two.read_text() == one.read_text() and one.read_text().startswith("time")


@posix_only
def test_out_keeps_the_files_mode(tmp_path):
    out = tmp_path / "run.csv"
    out.write_text("old\n")
    out.chmod(0o600)
    _run_out(out)
    assert (out.stat().st_mode & 0o777) == 0o600


@posix_only
def test_out_in_a_folder_it_cannot_add_to_is_written_in_place(tmp_path):
    folder = tmp_path / "ro"
    folder.mkdir()
    out = folder / "run.csv"
    out.write_text("old\n")
    folder.chmod(0o555)
    try:
        _run_out(out)
        assert out.read_text().startswith("time")
    finally:
        folder.chmod(0o755)


def test_out_with_a_long_name_is_written(tmp_path):
    out = tmp_path / ("x" * 240 + ".csv")
    _run_out(out)
    assert out.read_text().startswith("time")
    assert sorted(p.name for p in tmp_path.iterdir()) == [out.name]


def test_check_says_the_deadline_cut_its_budget():
    run, _ = _bngsim(
        "check", DECAY, "--t-end", "1", "--deadline", "12", "--json", script=_SLOW_RERUNS
    )
    assert run.returncode == _cli.EXIT_CHECK_FAILED, run.stderr
    d = json.loads(run.stdout)
    assert d["budget"]["given"] == 600.0 and d["budget"]["cut_by"] == "--deadline"
    assert 0 < d["budget"]["limit"] < 12
    assert "a later --deadline gives the checks more time" in d["check"]["next"]
    plain, _ = _bngsim("check", DECAY, "--t-end", "1", "--json")
    assert "budget" not in json.loads(plain.stdout)


# ─── Review round 3 ─────────────────────────────────────────────────────────


@posix_only
def test_out_through_a_link_takes_the_format_of_the_name_given(tmp_path):
    import numpy as np

    target = tmp_path / "target.dat"
    target.write_text("old\n")
    link = tmp_path / "link.npz"
    link.symlink_to(target)
    _run_out(link)
    assert link.is_symlink()
    with np.load(link) as arrays:
        assert {"time", "species", "record"} <= set(arrays.files)


@posix_only
def test_out_that_is_not_writable_is_refused_and_kept(tmp_path):
    out = tmp_path / "keep.csv"
    out.write_text("precious\n")
    out.chmod(0o444)
    try:
        run = _run_out(out, ok=False)
        assert run.returncode == _cli.EXIT_ERROR, run.stderr
        assert "Permission denied" in run.stderr
        assert out.read_text() == "precious\n"
    finally:
        out.chmod(0o644)


@posix_only
def test_out_to_a_fifo_reaches_its_reader(tmp_path):
    import threading

    fifo = tmp_path / "pipe.csv"
    os.mkfifo(fifo)
    got = []
    reader = threading.Thread(target=lambda: got.append(fifo.read_text()), daemon=True)
    reader.start()
    try:
        _run_out(fifo)
        reader.join(30)
    finally:
        if reader.is_alive():  # the command never opened it: let the reader go
            with contextlib.suppress(OSError):
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            reader.join(5)
    assert got and got[0].startswith("time")
    assert stat.S_ISFIFO(os.stat(fifo).st_mode)


@pytest.mark.skipif(
    not hasattr(os, "setxattr") and shutil.which("xattr") is None,
    reason="POSIX-specific: os.setxattr (Linux) or the xattr command (macOS) sets it",
)
def test_out_keeps_extended_attributes(tmp_path):
    out = tmp_path / "a.csv"
    out.write_text("old\n")
    if hasattr(os, "setxattr"):  # Linux
        try:
            os.setxattr(out, "user.note", b"x")
        except OSError as error:  # a file system without user attributes
            pytest.skip(f"POSIX-specific: no user attributes here ({error})")
    else:  # macOS
        subprocess.run(["xattr", "-w", "user.note", "x", str(out)], check=True)
    _run_out(out)
    if hasattr(os, "getxattr"):
        assert os.getxattr(out, "user.note") == b"x"
    else:
        names = subprocess.run(["xattr", str(out)], capture_output=True, text=True).stdout
        assert "user.note" in names


def test_a_run_that_ends_after_the_deadline_writes_nothing(tmp_path):
    out = tmp_path / "run.csv"
    out.write_text("the file that was there\n")
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    late = """
import time, bngsim
from bngsim import _phases
real = bngsim.Simulator.run
def run(self, *a, **k):
    # Finished, but only once the deadline has fired: the write comes after.
    result = real(self, *a, **k)
    for _ in range(2000):
        if _phases._stopping[0]:
            break
        time.sleep(0.005)
    return result
bngsim.Simulator.run = run
"""
    run, _ = _bngsim(
        "run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", "4", "--json",
        script=late, env={"TMPDIR": str(tmp)},
    )  # fmt: skip
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    assert out.read_text() == "the file that was there\n"
    assert list(tmp.iterdir()) == []


def test_the_registry_takes_no_lock_without_a_deadline(tmp_path):
    import threading

    held, release = threading.Event(), threading.Event()

    def hold():
        with _phases._lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(10)
    entered = threading.Event()

    def use():
        with _phases.started(lambda: "c", lambda p: None), _phases.scratch(tmp_path):
            entered.set()

    user = threading.Thread(target=use, daemon=True)
    try:
        user.start()
        # Entered while the lock is still held: neither call waited for it.
        assert entered.wait(2), "started() or scratch() waited for the lock"
    finally:
        release.set()
        t.join()
        user.join(10)


@posix_only
def test_a_forked_child_gets_a_lock_of_its_own():
    import threading

    held, release = threading.Event(), threading.Event()

    def hold():
        with _phases._lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(10)
    try:
        pid = os.fork()
        if pid == 0:  # the child: the parent's lock is held by a thread it has not
            os._exit(0 if _phases._lock.acquire(timeout=5) else 1)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        release.set()
        t.join()


# ─── Review round 4 ─────────────────────────────────────────────────────────


def _perl_wrapper(tmp_path: Path) -> Path:
    """A ``perl`` that runs the real one without ``exec``, as a site wrapper does:
    BNG2.pl's perl is then its child, holding the pipes."""
    shim = tmp_path / "shim"
    shim.mkdir()
    perl = shim / "perl"
    perl.write_text(f'#!/bin/sh\n"{shutil.which("perl")}" "$@"\n')
    perl.chmod(0o755)
    return shim


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_bng2s_own_timeout_returns_at_the_timeout_through_a_perl_wrapper(tmp_path):
    # As on main: a timeout waits for BNG2.pl, not for pipes a process under it
    # holds open (round 4 found the load waiting 12 s for a 2 s timeout).
    pidfile = tmp_path / "perl.pid"
    env, model = _bng2_standin(
        tmp_path, f"open(my $f, '>', '{pidfile}'); print $f $$; close $f; sleep 60;\n"
    )
    env["PATH"] = f"{_perl_wrapper(tmp_path)}{os.pathsep}{os.environ['PATH']}"
    code = f"""
import time
from bngsim import _bngl_loader, ModelError
start = time.monotonic()
try:
    _bngl_loader.bngl_to_net({str(model)!r}, timeout=2, cache=False)
except ModelError as e:
    print("timed out" if "timed out after 2s" in str(e) else str(e))
print(round(time.monotonic() - start, 1))
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120, env=_env(env),
    )  # fmt: skip
    try:
        lines = run.stdout.split()
        assert lines[:2] == ["timed", "out"], (run.stdout, run.stderr)
        # Waiting on the perl's pipes would take its whole 60 s sleep; the
        # slack is for a loaded runner.
        assert float(lines[-1]) < 20
    finally:  # the perl under the wrapper, which a timeout leaves, as on main
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(pidfile.read_text()), 9)


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
def test_the_deadline_stops_the_perl_under_a_wrapper(tmp_path):
    pidfile = tmp_path / "perl.pid"
    env, model = _bng2_standin(
        tmp_path, f"open(my $f, '>', '{pidfile}'); print $f $$; close $f; sleep 120;\n"
    )
    env["PATH"] = f"{_perl_wrapper(tmp_path)}{os.pathsep}{os.environ['PATH']}"
    # 15 s, as the compile tests: on a loaded machine the stop can fall while
    # the model is still loading, before BNG2.pl has started.
    run, elapsed = _bngsim(
        "run", str(model), "--network", "--t-end", "1", "--deadline", "15", "--json", env=env
    )
    _deadline_error(run, 15.0, elapsed, "generate")
    assert _gone(int(pidfile.read_text()))


@posix_only
def test_outs_temporary_file_is_made_beside_the_file_it_names(tmp_path, monkeypatch):
    # Not in the temporary folder, which may have no room for the output.
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    there = tmp_path / "there"
    there.mkdir()
    (there / "target.dat").write_text("old\n")
    link = tmp_path / "link.npz"
    link.symlink_to(there / "target.dat")
    try:
        _phases.begin("run")
        # In a folder of its own, beside the file named (through a link).
        with _phases.scratch_file(str(tmp_path / "out.csv")) as plain:
            folder = os.path.dirname(plain)
            assert os.path.dirname(folder) == str(tmp_path) and plain.endswith(".csv")
        with _phases.scratch_file(str(link)) as through:
            assert os.path.dirname(os.path.dirname(through)) == os.path.realpath(there)
            assert through.endswith(".npz")  # the name's format, not the target's
    finally:
        _phases.end()
    assert not os.path.exists(folder) and not os.path.exists(os.path.dirname(through))


def test_a_deadline_during_the_copy_waits_and_says_the_file_was_written(tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    out = folder / "run.csv"
    out.write_text("old\n")
    copying = tmp_path / "copying"

    def run_with(deadline: float):
        # The copy outlasts the deadline, however late it began.
        slow = f"""
import shutil, time
real = shutil.copyfileobj
def copy(*a, **k):
    open({str(copying)!r}, "w").write("begun")
    time.sleep({deadline + 1})
    return real(*a, **k)
shutil.copyfileobj = copy
"""
        return _bngsim(
            "run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", str(deadline),
            "--json", script=slow,
        )  # fmt: skip

    # A loaded machine can reach the deadline before the copy: that run is repeated.
    run, _, _ = _until_started(run_with, 3, copying)
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    details = json.loads(run.stderr)["details"]
    assert details["written"] == [str(out)]
    assert out.read_text().startswith("time")
    assert sum(details["phases"].values()) == pytest.approx(details["elapsed"], abs=0.5)
    assert [p.name for p in folder.iterdir()] == ["run.csv"]


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_generating_the_source_counts_as_compiling(tmp_path):
    slow = """
import time
import bngsim._codegen as cg
real = cg.generate_combined_from_model
def slow(*a, **k):
    time.sleep(60)
    return real(*a, **k)
cg.generate_combined_from_model = slow
"""
    run, elapsed = _bngsim(
        "run", DECAY, "--t-end", "1", "--sensitivity-params", "k", "--deadline", "4", "--json",
        script=slow, env={"BNGSIM_CODEGEN_CACHE_DIR": str(tmp_path / "cache")},
    )  # fmt: skip
    # An empty cache: a library already built would skip generating the source.
    _deadline_error(run, 4.0, elapsed, "compile")


def test_inspect_names_its_describe_phase():
    slow = "import time, bngsim\nbngsim.Model.describe = lambda self, **k: time.sleep(60)\n"
    run, elapsed = _bngsim("inspect", DECAY, "--deadline", "3", "--json", script=slow)
    error = _deadline_error(run, 3.0, elapsed, "describe")
    assert "while describing the model" in error["message"]


_PERL_VALIDATE_STANDIN = (
    "my ($out) = grep {{ $ARGV[$_] eq '--outdir' }} 0..$#ARGV;\n"
    "my $dir = $ARGV[$out + 1];\n"
    "my ($src) = $ARGV[-1] =~ m{{([^/]+)\\.bngl$}};\n"
    "open(my $f, '>', \"$dir/$src.net\");\n"
    'print $f "begin parameters\\n1 k 1\\nend parameters\\nbegin species\\n'
    '1 A() 10\\n2 B() 0\\nend species\\n{reactions}";\n'
    "close $f;\n"
    "{said}"
    "exit 1;\n"
)


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_validation_refuses_a_bng2_that_failed(tmp_path):
    from bngsim import ConversionError
    from bngsim.convert import _bng2

    bng2 = tmp_path / "BNG2.pl"
    # Cut short after the species, and no "Wrote network" line.
    bng2.write_text(_PERL_VALIDATE_STANDIN.format(reactions="", said=""))
    net = tmp_path / "full.net"
    net.write_text(
        "begin parameters\n1 k 1\nend parameters\nbegin species\n1 A() 10\n2 B() 0\n"
        "end species\nbegin reactions\n1 1 2 k\nend reactions\n"
    )
    model = bngsim.Model.from_net(net)
    bngl = (
        "begin model\nbegin parameters\nk 1\nend parameters\nbegin molecule types\nA()\n"
        "B()\nend molecule types\nbegin seed species\nA() 10\nB() 0\nend seed species\n"
        "begin reaction rules\nA() -> B() k\nend reaction rules\nend model\n"
    )
    with pytest.raises(ConversionError, match=r"BNG2.pl failed \(exit 1\) before it said"):
        _bng2.roundtrip_deltas(model, bngl, bng2=bng2)


# ─── Review round 5 ─────────────────────────────────────────────────────────

_WRITES_NET_THEN_FAILS = (
    "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
    "my $dir = $ARGV[$out + 1];\n"
    "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
    "open(my $f, '>', \"$dir/$src.net\");\n"
    'print $f "begin parameters\\n1 k 1\\nend parameters\\nbegin species\\n'
    "1 A() 10\\nend species\\nbegin reactions\\n1 1 0 k\\nend reactions\\n"
    'begin groups\\n1 A 1\\nend groups\\n";\n'
    "close $f;\n"
    'print "Wrote network in net format to $dir/$src.net.\\n";\n'
    'print "ABORT: Could not find executable run_network\\n"; exit 1;\n'
)


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_failed_bng2_is_refused_though_it_said_it_wrote_a_network(tmp_path):
    # Nothing runs after the generate_network the loader appends, so a failure
    # means BNG2.pl never reached it: the network there came from an earlier
    # one (a read file's own, before its setParameter), so it is not the model
    # (round 10; main loaded it). validate="bng2", whose actions do run after
    # its network, takes it (test_validation_takes_a_network_bng2_said_it_wrote).
    env, model = _bng2_standin(tmp_path, _WRITES_NET_THEN_FAILS)
    run, _ = _bngsim("run", str(model), "--network", "--t-end", "1", "--json", env=env)
    assert run.returncode == _cli.EXIT_ERROR, run.stderr
    assert "BNG2.pl failed on m.bngl (exit 1)" in json.loads(run.stderr)["message"]
    cache = tmp_path / "bnglcache"
    assert not cache.exists() or list(cache.iterdir()) == []


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_validation_takes_a_network_bng2_said_it_wrote(tmp_path):
    from bngsim.convert import _bng2

    bng2 = tmp_path / "BNG2.pl"
    bng2.write_text(
        _PERL_VALIDATE_STANDIN.format(
            reactions="begin reactions\\n1 1 2 k\\nend reactions\\n",
            said='print "Wrote network in net format to $dir/$src.net.\\n";\n',
        )
    )
    net = tmp_path / "full.net"
    net.write_text(
        "begin parameters\n1 k 1\nend parameters\nbegin species\n1 A() 10\n2 B() 0\n"
        "end species\nbegin reactions\n1 1 2 k\nend reactions\n"
    )
    model = bngsim.Model.from_net(net)
    bngl = (
        "begin model\nbegin parameters\nk 1\nend parameters\nbegin molecule types\nA()\n"
        "B()\nend molecule types\nbegin seed species\nA() 10\nB() 0\nend seed species\n"
        "begin reaction rules\nA() -> B() k\nend reaction rules\nend model\n"
    )
    deltas = _bng2.roundtrip_deltas(model, bngl, bng2=bng2)
    assert deltas[0] == 0.0


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_validation_runs_a_bng2_without_its_execute_bit_as_loading_does(tmp_path):
    # Run through perl, as the loader runs it (round 9); main ran it directly
    # and raised PermissionError.
    from bngsim.convert import _bng2

    bng2 = tmp_path / "BNG2.pl"
    bng2.write_text(
        _PERL_VALIDATE_STANDIN.format(
            reactions="begin reactions\\n1 1 2 k\\nend reactions\\n",
            said='print "Wrote network in net format to $dir/$src.net.\\n";\n',
        )
    )
    bng2.chmod(0o644)
    net = tmp_path / "full.net"
    net.write_text(
        "begin parameters\n1 k 1\nend parameters\nbegin species\n1 A() 10\n2 B() 0\n"
        "end species\nbegin reactions\n1 1 2 k\nend reactions\n"
    )
    model = bngsim.Model.from_net(net)
    bngl = (
        "begin model\nbegin parameters\nk 1\nend parameters\nbegin molecule types\nA()\n"
        "B()\nend molecule types\nbegin seed species\nA() 10\nB() 0\nend seed species\n"
        "begin reaction rules\nA() -> B() k\nend reaction rules\nend model\n"
    )
    assert _bng2.roundtrip_deltas(model, bngl, bng2=bng2)[0] == 0.0


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
def test_a_child_started_in_the_commands_first_moments_is_stopped(tmp_path):
    # The check `perl -c BNG2.pl` starts about 15 ms in; a listing of the
    # inherited children made after that took it for one (round 5).
    pidfile = tmp_path / "check.pid"
    env, model = _bng2_standin(
        tmp_path, f"BEGIN {{ open(my $f, '>', '{pidfile}'); print $f $$; close $f; sleep 120; }}\n"
    )
    run, elapsed = _bngsim(
        "run", str(model), "--network", "--t-end", "1", "--deadline", "3", "--json", env=env
    )
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    assert _gone(int(pidfile.read_text()))


@posix_only
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
def test_a_ps_that_fails_once_kills_no_inherited_child(tmp_path):
    shim = tmp_path / "shim"
    shim.mkdir()
    flag = tmp_path / "failed-once"
    (shim / "ps").write_text(
        f'#!/bin/sh\nif [ ! -e "{flag}" ]; then touch "{flag}"; exit 1; fi\n'
        f'exec "{shutil.which("ps")}" "$@"\n'
    )
    (shim / "ps").chmod(0o755)
    pidfile = tmp_path / "inherited.pid"
    script = f"""
import subprocess, time, bngsim
inherited = subprocess.Popen(
    ["sleep", "120"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
)
open({str(pidfile)!r}, "w").write(str(inherited.pid))
bngsim.Simulator.steady_state = lambda self, **k: time.sleep(60)
"""
    env = {"PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}
    run, _ = _bngsim("steady-state", DECAY, "--deadline", "3", "--json", script=script, env=env)
    pid = int(pidfile.read_text())
    try:
        assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
        # No flag only where a loaded machine kept the shim from it within the
        # listing's time: a listing that times out is no listing either.
        os.kill(pid, 0)  # still running
    finally:
        with contextlib.suppress(OSError):
            os.kill(pid, 9)


def test_no_scratch_is_made_once_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    made = []
    try:
        _phases.begin("run")
        _phases.stop_children()
        with pytest.raises(_phases.Stopping), _phases.made(lambda: made.append(1) or "x"):
            pass
    finally:
        _phases.end()
    assert made == []
    with _phases.made(lambda: str(tmp_path)) as path:  # not counting: it is only made
        assert path == str(tmp_path)


@posix_only
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
def test_the_inherited_children_are_listed_before_begin_returns():
    child = None
    try:
        _phases.begin("load")
        # Started at once: the command's own, however soon after the start.
        child = subprocess.Popen(
            ["sleep", "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        assert _phases._inherited[0] is not None
        assert child.pid in _phases._started_since(_phases._inherited[0])
    finally:
        _phases.end()
        if child is not None:
            child.kill()
            child.wait()


# ─── Review round 6 ─────────────────────────────────────────────────────────


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_print_iter_snapshot_from_a_bng2_that_stopped_is_refused(tmp_path):
    # print_iter writes m_1.net, m_2.net, ... and says it wrote each; a BNG2.pl
    # that stops before m.net leaves only a network of the first iterations,
    # which was loaded and cached (on main too).
    body = (
        "$| = 1;\n"  # the "Wrote network" line reaches the loader before the kill
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
        "open(my $f, '>', \"$dir/${src}_1.net\");\n"
        'print $f "begin parameters\\n1 k 1\\nend parameters\\nbegin species\\n'
        "1 A() 10\\nend species\\nbegin reactions\\n1 1 0 k\\nend reactions\\n"
        'begin groups\\n1 A 1\\nend groups\\n";\n'
        "close $f;\n"
        'print "Wrote network in net format to $dir/${src}_1.net.\\n";\n'
        "kill 'KILL', $$;\n"
    )
    env, model = _bng2_standin(tmp_path, body)
    run, _ = _bngsim("run", str(model), "--network", "--t-end", "1", "--json", env=env)
    assert run.returncode == _cli.EXIT_ERROR, run.stderr
    assert "BNG2.pl failed on m.bngl" in json.loads(run.stderr)["message"]
    cache = tmp_path / "bnglcache"
    assert not cache.exists() or list(cache.iterdir()) == []


def test_a_network_is_finished_where_the_last_generate_said_so():
    from bngsim._bngl_loader import finished_network, last_network

    gen = "ACTION: generate_network( m )\n"
    said = "Wrote network in net format to /out/m.net.\n"
    later = 'ACTION: simulate( method=>"cvode" )\nABORT: no run_network\n'
    assert finished_network(gen + said + later, "m.net")  # a later action failed
    assert not finished_network(gen + said + gen, "m.net")  # rewritten, cut short
    snap = "Wrote network in net format to /out/m_1.net.\n"
    assert not finished_network(gen + snap, "m.net")  # a print_iter snapshot
    assert not finished_network(None, "m.net")
    assert last_network(said + "Wrote network in net format to /out/../x.net.\n") == (
        "/out/../x.net"
    )


@posix_only
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
def test_a_ps_that_writes_odd_bytes_to_stderr_breaks_nothing(tmp_path):
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "ps").write_text(
        f'#!/bin/sh\nprintf \'\\351\' >&2\nexec "{shutil.which("ps")}" "$@"\n'
    )
    (shim / "ps").chmod(0o755)
    env = {"PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}
    run, _ = _bngsim("inspect", DECAY, "--deadline", "60", "--json", env=env)
    assert run.returncode == 0, run.stderr


def test_a_listing_without_this_process_lists_nothing(monkeypatch):
    import subprocess as sp

    class Lister:
        """A ps whose listing lacks this process."""

        returncode = 0
        pid = 99999999

        def __init__(self, *a, **k):
            pass

        def communicate(self, timeout=None):
            return "1 0\n", ""

    monkeypatch.setattr(_phases.shutil, "which", lambda name: "/bin/ps")
    monkeypatch.setattr(sp, "Popen", Lister)
    assert _phases._parents() is None


def test_out_named_only_by_its_suffix_is_refused_before_the_run():
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--out", ".npz", "--json")
    assert run.returncode == _cli.EXIT_USAGE, run.stderr
    assert json.loads(run.stderr)["details"]["argument"] == "--out"


# ─── Review round 7 ─────────────────────────────────────────────────────────


@posix_only
@pytest.mark.skipif(shutil.which("ps") is None, reason="POSIX-specific: lists processes with ps")
@pytest.mark.parametrize("gap", ["0.002", "0.02"])
def test_the_sweep_stops_a_process_that_keeps_starting_others(tmp_path, gap):
    # As a build starts compilers: a shell no one registered that starts a new
    # process every few ms. One started between a listing and the kill was
    # orphaned and lived on (round 7).
    life = f"47.{os.getpid() % 1000}{len(gap)}"  # one per parameter
    shell_pid = tmp_path / "shell.pid"
    # Bounded, so a sweep that failed cannot leave it running for ever.
    loop = (
        f"echo $$ > {shell_pid}; i=0; while [ $i -lt 2500 ]; do /bin/sleep {life} & "
        f"/bin/sleep {gap}; i=$((i+1)); done"
    )
    spawner = f"""
import subprocess, bngsim
def run(self, *a, **k):
    subprocess.run(
        ["/bin/sh", "-c", {loop!r}],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
bngsim.Simulator.run = run
"""
    try:
        run, _ = _bngsim("run", DECAY, "--t-end", "1", "--deadline", "3", "--json", script=spawner)
        assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
        time.sleep(0.5)
        ps = subprocess.run(["ps", "-A", "-o", "pid=,command="], capture_output=True, text=True)
        left = [ln for ln in ps.stdout.splitlines() if ln.strip().endswith(f"sleep {life}")]
        assert left == []
    finally:  # whatever the sweep left: the shell, then its sleeps
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(shell_pid.read_text()), 9)
        ps = subprocess.run(["ps", "-A", "-o", "pid=,command="], capture_output=True, text=True)
        for line in ps.stdout.splitlines():
            if line.strip().endswith(f"sleep {life}"):
                with contextlib.suppress(OSError):
                    os.kill(int(line.split()[0]), 9)


#: The run takes 1.5 s; each rerun overruns its timeout by as long, as one whose
#: timeout is first tested after its setup and first steps does.
_RERUNS_THAT_OVERRUN = """
import time, bngsim
from bngsim import SimulationTimeout
real = bngsim.Simulator.run
calls = []
def run(self, *a, timeout=None, **k):
    calls.append(1)
    if len(calls) == 1:
        result = real(self, *a, timeout=timeout, **k)
        time.sleep(1.5)
        return result
    wait = (60.0 if timeout is None else min(60.0, timeout)) + 1.5
    time.sleep(wait)
    raise SimulationTimeout("stand-in rerun", timeout=wait, elapsed=wait)
bngsim.Simulator.run = run
"""


def test_check_keeps_back_time_for_a_rerun_that_overruns(tmp_path):
    run, elapsed = _bngsim(
        "check", DECAY, "--t-end", "1", "--deadline", "12", "--json", script=_RERUNS_THAT_OVERRUN
    )
    assert run.returncode == _cli.EXIT_CHECK_FAILED, (run.returncode, run.stderr)
    assert elapsed < 12 + ALLOWANCE
    assert "budget" in json.loads(run.stdout)


@pytest.mark.parametrize(
    ("command", "out", "code"),
    [
        (["run", DECAY, "--t-end", "1"], ".npz", 2),  # Result.save reads no suffix
        (["run", DECAY, "--t-end", "1"], ".csv", 0),  # as on main
        # Read as Result.save reads it, which may change between Pythons.
        (["run", DECAY, "--t-end", "1"], "..npz", 0 if _DOTS_SUFFIX == ".npz" else 2),
        (["steady-state", DECAY], ".npz", 0),  # np.savez takes any name
    ],
)
def test_out_names_are_taken_as_on_main_but_for_a_bare_suffix(tmp_path, command, out, code):
    run, _ = _bngsim(*command, "--out", out, "--json", cwd=tmp_path)
    assert run.returncode == code, run.stderr
    if code == 0:
        assert (tmp_path / out).is_file()


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_finished_print_iter_with_a_suffix_loads_the_network_it_wrote_last(tmp_path):
    # print_iter with suffix=> leaves the snapshots beside the network, so no
    # one .net is there to take (refused on main too).
    body = (
        "$| = 1;\n"
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "open(my $f, '>', \"$dir/snap_1.net\");\n"
        'print $f "begin parameters\\n1 k 1\\nend parameters\\nbegin species\\n'
        '1 A() 10\\nend species\\nbegin reactions\\nend reactions\\n";\n'
        'close $f; print "Wrote network in net format to $dir/snap_1.net.\\n";\n'
        "open($f, '>', \"$dir/final.net\");\n"
        'print $f "begin parameters\\n1 k 1\\nend parameters\\nbegin species\\n'
        "1 A() 10\\n2 B() 0\\nend species\\nbegin reactions\\n1 1 2 k\\nend reactions\\n"
        'begin groups\\n1 B 2\\nend groups\\n";\n'
        'close $f; print "Wrote network in net format to $dir/final.net.\\n"; exit 0;\n'
    )
    env, model = _bng2_standin(tmp_path, body)
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["counts"]["species"] == 2


# ─── Review round 8 ─────────────────────────────────────────────────────────


def test_out_of_leading_dots_under_a_deadline_is_an_npz_or_refused(tmp_path):
    # Read as Result.save reads it: where pathlib finds the suffix .npz in
    # "..npz", NumPy's file (not HDF5 under the .npz name); where it finds none,
    # a name that is only a suffix, refused before the run.
    import numpy as np

    out = tmp_path / "..npz"
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", "60", "--json")
    if _DOTS_SUFFIX != ".npz":
        assert run.returncode == _cli.EXIT_USAGE, run.stderr
        return
    assert run.returncode == 0, run.stderr
    with np.load(out) as arrays:
        assert "time" in arrays.files


@posix_only
def test_no_process_starts_once_the_command_is_stopping(tmp_path, monkeypatch):
    # The command's own main thread, past the sweep's listing, started one
    # that outlived the command (round 8). Asked in process: a command ends
    # too soon after its stop for a stand-in to reach its start (round 13).
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    monkeypatch.setattr(_phases, "_at_stop", [])
    monkeypatch.setattr(_phases, "_sweep", lambda inherited: None)
    started = []
    try:
        _phases.begin("run")
        _phases.stop_children()
        with pytest.raises(_phases.Stopping):
            started.append(subprocess.Popen(["sleep", "60"]))
    finally:
        _phases.end()
    assert started == []


@posix_only
def test_the_listing_at_the_start_counts_against_the_deadline(tmp_path):
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "ps").write_text(f'#!/bin/sh\nsleep 3\nexec "{shutil.which("ps")}" "$@"\n')
    (shim / "ps").chmod(0o755)
    env = {"PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}
    run, _ = _bngsim("inspect", DECAY, "--deadline", "2", "--json", env=env)
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr


def test_a_bare_h5_is_taken_as_on_main(tmp_path):
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--out", ".h5", "--json", cwd=tmp_path)
    assert run.returncode != _cli.EXIT_USAGE, run.stderr  # HDF5, or no h5py: as on main


def test_a_runs_own_timeout_names_the_commands_option():
    raising = """
import bngsim
from bngsim import SimulationTimeout
def run(self, *a, **k):
    raise SimulationTimeout("stand-in", timeout=1.0, elapsed=1.5)
bngsim.Simulator.run = run
"""
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--timeout", "1", "--json", script=raising)
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    assert json.loads(run.stderr)["remedies"] == [
        {"kind": "pass_argument", "argument": "--timeout"}
    ]


# ─── Review round 9 ─────────────────────────────────────────────────────────


@posix_only
def test_taskkill_starts_though_the_command_is_stopping(tmp_path, monkeypatch):
    # Windows stops a compile with taskkill, which the spawn guard refused once
    # the command was stopping, so nothing was stopped (round 9). A stand-in
    # taskkill on PATH notes that it ran.
    shim = tmp_path / "shim"
    shim.mkdir()
    ran = tmp_path / "ran"
    (shim / "taskkill").write_text(f'#!/bin/sh\necho "$@" > "{ran}"\n')
    (shim / "taskkill").chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    try:
        _phases.begin("run")
        _phases.stop_children()
        with pytest.raises(_phases.Stopping):
            subprocess.run(["true"])  # the guard holds for anything else
        _phases._taskkill(12345)
    finally:
        _phases.end()
    assert ran.read_text().split() == ["/F", "/T", "/PID", "12345"]


def test_finished_is_kept_when_a_checks_own_compile_meets_the_deadline():
    slow = """
import time, bngsim
from bngsim import _phases
def check(self, *a, **k):
    with _phases.phase("compile"):  # as the backend check's own compile
        time.sleep(60)
bngsim.Result.check = check
"""
    run, elapsed = _bngsim(
        "check", DECAY, "--t-end", "1", "--deadline", "4", "--json", script=slow
    )
    error = _deadline_error(run, 4.0, elapsed, "compile")
    assert error["details"]["finished"]["record"]["run"]["method"] == "ode"


def test_without_json_the_finished_run_is_printed_with_the_error():
    slow = "import time, bngsim\nbngsim.Result.check = lambda self, *a, **k: time.sleep(60)\n"
    run, _ = _bngsim("check", DECAY, "--t-end", "1", "--deadline", "4", script=slow)
    assert run.returncode == _cli.EXIT_TIMEOUT and run.stdout == ""
    assert "The run had finished, as `bngsim run` prints it:" in run.stderr
    assert "details.finished" not in run.stderr
    assert "A" in run.stderr.split("The run had finished", 1)[1]


def test_the_mir_fallback_check_compile_counts_as_compile():
    import inspect

    from bngsim import _codegen

    marked = _codegen.prepare_model_codegen_artifact
    assert hasattr(marked, "__wrapped__")
    assert inspect.getclosurevars(marked).nonlocals["name"] == "compile"


# ─── Review round 10 ────────────────────────────────────────────────────────


def _put(tmp_path, existing: bytes | None, mode: int = 0o640):
    """A whole temporary file and the file it is put at."""
    from bngsim import _cli as cli

    tmp = tmp_path / ".bngsim-out-x.csv"
    tmp.write_bytes(b"whole\n" * 1000)
    out = tmp_path / "run.csv"
    st = None
    if existing is not None:
        out.write_bytes(existing)
        out.chmod(mode)
        st = os.stat(out)
    return cli, tmp, out, st


def test_a_new_out_file_is_made_as_writing_it_directly_makes_it(tmp_path):
    # Written into, not renamed in from the temporary folder, so it gets the
    # mode (and the ACL) a file made here gets (round 12).
    cli, tmp, out, st = _put(tmp_path, None)
    cli._put_in_place(str(tmp), str(out), st)
    assert out.read_bytes() == b"whole\n" * 1000
    plain = tmp_path / "plain.csv"
    plain.write_bytes(b"")
    assert (out.stat().st_mode & 0o777) == (plain.stat().st_mode & 0o777)


def test_a_copy_that_runs_out_of_room_leaves_the_whole_file(tmp_path, monkeypatch):
    # The copy into the file that was there failed part way (no room), which
    # left it cut short and deleted the whole temporary file (round 10).
    cli, tmp, out, st = _put(tmp_path, b"old\n")

    def full(src, dst, length=0):
        dst.write(src.read(100))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(shutil, "copyfileobj", full)
    cli._put_in_place(str(tmp), str(out), st)
    assert out.read_bytes() == b"whole\n" * 1000
    assert (out.stat().st_mode & 0o777) == 0o640


@pytest.mark.parametrize("why", ["another file system", "a file size limit"])
def test_a_copy_out_of_room_that_removing_the_copy_cannot_help_is_raised(
    tmp_path, monkeypatch, why
):
    # Removing a temporary file on another file system, or under a file size
    # limit (EFBIG), frees no room for the file: it was read whole into memory
    # all the same, then failed again (review of round 15).
    cli, tmp, out, st = _put(tmp_path, b"old\n")
    code = errno.ENOSPC if why == "another file system" else errno.EFBIG

    def full(src, dst, length=0):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(shutil, "copyfileobj", full)
    if why == "another file system":
        real = os.stat

        def stat(name, *a, **k):
            got = real(name, *a, **k)
            if os.fspath(name) == str(tmp):
                return types.SimpleNamespace(st_dev=got.st_dev + 1)
            return got

        monkeypatch.setattr(os, "stat", stat)
    with pytest.raises(OSError) as raised:
        cli._put_in_place(str(tmp), str(out), st)
    assert raised.value.errno == code
    assert tmp.exists()  # not read in and removed for room it could not give


def test_a_temporary_write_that_fails_otherwise_is_not_tried_again(tmp_path, monkeypatch):
    # Any failure wrote the file again directly, as long again, with the
    # deadline waiting on it, to fail the same way (review of round 15).
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    out = tmp_path / "run.h5"
    out.write_text("old\n")
    names = []

    def write(name):
        names.append(name)
        raise TypeError("not data h5py can write")

    try:
        _phases.begin("run")
        with pytest.raises(TypeError):
            _cli._write_whole(str(out), write)
    finally:
        _phases.end()
    assert len(names) == 1 and out.read_text() == "old\n"


@posix_only
def test_a_copy_refused_for_permission_is_refused_not_renamed_over(tmp_path):
    cli, tmp, out, st = _put(tmp_path, b"precious\n", mode=0o444)
    try:
        with pytest.raises(PermissionError):
            cli._put_in_place(str(tmp), str(out), st)
        assert out.read_bytes() == b"precious\n"
    finally:
        out.chmod(0o644)


@posix_only
def test_the_sweep_lists_again_after_a_listing_fails(monkeypatch):
    listings = iter([None, None, []])
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: next(listings))
    monkeypatch.setattr(_phases, "_has_children", lambda: True)
    child = subprocess.Popen(["sleep", "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    listings = iter([None, [child.pid], []])
    try:
        _phases._sweep(set())
        assert child.wait(timeout=5) == -9  # killed though the first listing failed
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_the_deadline_ends_the_command_though_its_report_fails(monkeypatch):
    ended = []
    monkeypatch.setattr(_cli, "_deadline_error", lambda seconds, elapsed: 1 / 0)
    monkeypatch.setattr(_cli, "_end_with", ended.append)
    _cli._expire_command(3.0, 2.9)  # the inner timer starts after the listing
    (error,) = ended
    assert error.code == "run.timeout" and "--deadline" in str(error)
    assert error.elapsed >= error.timeout == 3.0


def test_a_writer_that_opens_its_temporary_file_after_the_stop_makes_none(tmp_path, monkeypatch):
    # The temporary file is in a folder of its own, which the stop removes: a
    # writer opening the file just after finds no folder to make it in (round
    # 11; a file beside --out was made again, and left).
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    try:
        _phases.begin("run")
        with _phases.scratch_file(str(tmp_path / "run.npz")) as tmp:
            _phases.stop_children()
            with pytest.raises(FileNotFoundError):
                open(tmp, "w").close()
    finally:
        _phases.end()
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_copy_that_runs_out_of_room_keeps_every_hard_link(tmp_path, monkeypatch):
    # The whole temporary file was renamed over the name, which left a second
    # hard link cut short (round 11): written in place again instead.
    cli, tmp, out, st = _put(tmp_path, b"old\n")
    other = tmp_path / "backup.csv"
    os.link(out, other)
    st = os.stat(out)

    def full(src, dst, length=0):
        dst.write(src.read(100))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(shutil, "copyfileobj", full)
    cli._put_in_place(str(tmp), str(out), st)
    assert out.read_bytes() == other.read_bytes() == b"whole\n" * 1000
    assert os.stat(out).st_ino == st.st_ino


def test_no_room_for_the_temporary_file_writes_the_file_directly(tmp_path, monkeypatch):
    # Room for the file but not for a temporary copy beside it (round 11): it is
    # written directly, as without --deadline.
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    out = tmp_path / "run.csv"
    out.write_text("old\n")
    names = []

    def write(name):
        names.append(name)
        if ".bngsim-out-" in name:
            raise OSError(errno.ENOSPC, "No space left on device")
        with open(name, "w") as f:
            f.write("new\n")

    try:
        _phases.begin("run")
        _cli._write_whole(str(out), write)
        assert _phases.written() == [str(out)]
    finally:
        _phases.end()
    assert out.read_text() == "new\n" and names[-1] == str(out)
    assert [p.name for p in tmp_path.iterdir()] == ["run.csv"]


def test_a_sub_millisecond_budget_is_kept():
    args = _cli._build_parser().parse_args(
        ["check", DECAY, "--t-end", "1", "--budget", "0.0002", "--deadline", "100"]
    )
    try:
        _phases.begin("run")
        assert _cli._check_budget(args) == 0.0002
    finally:
        _phases.end()


def test_the_fallback_deadline_error_names_the_deadline(monkeypatch):
    ended = []
    monkeypatch.setattr(_cli, "_deadline_error", lambda seconds, elapsed: 1 / 0)
    monkeypatch.setattr(_cli, "_end_with", ended.append)
    _cli._expire_command(3.0, 3.1)
    d = _cli.error_dict(ended[0])
    assert d["details"]["limit"] == "--deadline"
    assert d["remedies"] == [{"kind": "pass_argument", "argument": "--deadline"}]


def test_a_network_cached_before_the_exit_check_is_made_again(tmp_path, monkeypatch):
    # main cached networks from BNG2.pl runs that failed, which the branch's
    # exit check would refuse, and served them still (round 11): the key moved.
    from bngsim import _bngl_loader

    bng2 = tmp_path / "BNG2.pl"
    bng2.write_text("")
    (tmp_path / "VERSION").write_text("2.9.3\n")
    monkeypatch.setattr(_bngl_loader, "_bng2_library_root", lambda b, env=None: tmp_path)
    now = _bngl_loader._cache_key("begin model\nend model\n", bng2, {})
    monkeypatch.setattr(_bngl_loader, "_CACHE_GENERATION", b"")
    before = _bngl_loader._cache_key("begin model\nend model\n", bng2, {})
    assert now != before


# ─── Review round 12 ────────────────────────────────────────────────────────


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_the_network_is_the_last_one_bng2_says_it_wrote(tmp_path):
    # A read file's own generate_network writes m.net before the setParameter
    # after it; the appended one, with the source's suffix, writes m_v2.net
    # last. main took m.net, at the old value (round 12).
    def net(k):
        return (
            "begin parameters\\n1 k " + k + "\\nend parameters\\nbegin species\\n"
            "1 A() 10\\nend species\\nbegin reactions\\n1 1 0 k\\nend reactions\\n"
            "begin groups\\n1 A 1\\nend groups\\n"
        )

    body = (
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
        f'open(my $f, \'>\', "$dir/$src.net"); print $f "{net("1")}"; close $f;\n'
        'print "Wrote network in net format to $dir/$src.net.\\n";\n'
        f'open($f, \'>\', "$dir/${{src}}_v2.net"); print $f "{net("5")}"; close $f;\n'
        'print "Wrote network in net format to $dir/${src}_v2.net.\\n"; exit 0;\n'
    )
    env, model = _bng2_standin(tmp_path, body)
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert run.returncode == 0, run.stderr
    params = {p["name"]: p["value"] for p in json.loads(run.stdout)["parameters"]}
    assert params["k"] == 5.0


@pytest.mark.skipif(
    sys.platform != "darwin", reason="POSIX-specific: macOS's chmod +a sets an inherited ACL"
)
def test_a_new_out_file_takes_the_acl_its_folder_hands_down(tmp_path):
    folder = tmp_path / "shared"
    folder.mkdir()
    subprocess.run(
        ["chmod", "+a", "group:staff allow read,write,file_inherit", str(folder)], check=True
    )
    out = folder / "a.npz"
    run, _ = _bngsim("run", DECAY, "--t-end", "1", "--out", str(out), "--deadline", "60", "--json")
    assert run.returncode == 0, run.stderr
    acl = subprocess.run(["ls", "-le", str(out)], capture_output=True, text=True).stdout
    assert "group:staff inherited allow" in acl


def test_the_sweep_lists_nothing_where_the_process_has_no_child(monkeypatch):
    # A listing's ps costs time the report waits for (round 12): made only
    # where the process has a child, which the system is asked (round 13: a
    # flag the spawn guard set missed a child std::system started).
    listed = []
    monkeypatch.setattr(
        _phases, "_started_since", lambda inherited, timeout=5.0: listed.append(1) or []
    )
    monkeypatch.setattr(_phases, "_has_children", lambda: False)
    _phases._sweep(set())
    assert listed == []
    monkeypatch.setattr(_phases, "_has_children", lambda: True)
    _phases._sweep(set())
    assert listed == [1]


@posix_only
def test_a_child_is_seen_however_it_was_started():
    child = subprocess.Popen(["sleep", "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert _phases._has_children()
    finally:
        child.kill()
        child.wait()


def test_the_listing_asks_ps_for_each_column_apart(monkeypatch):
    import subprocess as sp

    seen = []

    class Lister:
        returncode = 0
        pid = 99999999

        def __init__(self, args, **kwargs):
            seen.append(args)

        def communicate(self, timeout=None):
            return f"{os.getpid()} 1\n", ""

    monkeypatch.setattr(_phases.shutil, "which", lambda name: "/bin/ps")
    monkeypatch.setattr(sp, "Popen", Lister)
    assert _phases._parents() == {os.getpid(): 1}
    assert seen == [["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "etime="]]


# ─── Review round 13 ────────────────────────────────────────────────────────


@posix_only
@pytest.mark.parametrize("how", ["posix_spawn", "system"])
def test_a_child_started_outside_subprocess_is_stopped(tmp_path, how):
    # Round 12's sweep ran only after a start through subprocess, so a compiler
    # std::system starts (the SSA propensity build), or an os.posix_spawn
    # child, outlived the command (round 13).
    pidfile = tmp_path / "child.pid"
    start = {
        "posix_spawn": 'pid = os.posix_spawnp("sleep", ["sleep", "120"], os.environ)\n'
        f"    open({str(pidfile)!r}, 'w').write(str(pid))",
        "system": f'os.system("sleep 120 & echo $! > {pidfile}; wait")',
    }[how]
    script = f"""
import os, time, threading, bngsim
def run(self, *a, **k):
    {start}
    time.sleep(60)
bngsim.Simulator.run = run
"""
    if how == "system":  # os.system blocks: start it beside the run
        script = f"""
import os, time, threading, bngsim
def run(self, *a, **k):
    threading.Thread(target=lambda: {start}, daemon=True).start()
    time.sleep(60)
bngsim.Simulator.run = run
"""
    run, _, _ = _until_started(
        lambda deadline: _bngsim(
            "run", DECAY, "--t-end", "1", "--deadline", str(deadline), "--json", script=script
        ),
        4,
        pidfile,
    )
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    pid = int(pidfile.read_text())
    try:
        assert _gone(pid)
    finally:
        with contextlib.suppress(OSError):
            os.kill(pid, 9)


def test_a_temporary_write_h5py_says_is_out_of_room_writes_the_file_directly(
    tmp_path, monkeypatch
):
    # h5py reports a full disk as a RuntimeError (round 13): that failure to
    # write the temporary file writes the file itself, as without --deadline.
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    out = tmp_path / "run.h5"
    out.write_text("old\n")

    def write(name):
        if ".bngsim-out-" in name:
            raise RuntimeError("unable to extend file properly, errno = 28")
        with open(name, "w") as f:
            f.write("new\n")

    try:
        _phases.begin("run")
        _cli._write_whole(str(out), write)
    finally:
        _phases.end()
    assert out.read_text() == "new\n"


# ─── Review of round 15 ─────────────────────────────────────────────────────


def test_a_stalled_lock_does_not_keep_the_stop_from_children_or_scratch(tmp_path, monkeypatch):
    # halt() waited a second for a lock a stalled call held, and stop_children
    # then waited for it without limit: the end gave up after 10 s with no
    # child stopped and no scratch removed. A path the stalled call registers
    # as it lets go is removed too.
    import subprocess as sp
    import threading
    from pathlib import Path

    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: [])
    monkeypatch.setattr(_phases, "_at_stop", [])
    folder, late = tmp_path / "scratch", tmp_path / "late"
    folder.mkdir()
    late.mkdir()
    _phases.begin("run")
    child = sp.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    stopped: list[float] = []
    registered = [
        _phases.started(lambda: child, lambda p: stopped.append(time.monotonic()) or p.kill()),
        _phases.scratch(folder),
    ]
    for cm in registered:
        cm.__enter__()
    held, release = threading.Event(), threading.Event()
    let_go: list[float] = []

    def stall():
        with _phases._lock:
            held.set()
            release.wait(_phases._HALT_WAIT + 0.5)
            _phases._scratch[-1] = Path(late)
            let_go.append(time.monotonic())

    t = threading.Thread(target=stall)
    t.start()
    held.wait(10)
    start = time.monotonic()
    try:
        _phases.stop_children()
        assert time.monotonic() - start < 2 * _phases._HALT_WAIT + 1.0
        assert child.wait(5) is not None
        # Stopped while the lock was still held, not once it was let go.
        assert stopped and let_go and stopped[0] < let_go[0]
        assert not folder.exists()
        assert not late.exists()
    finally:
        release.set()
        t.join()
        child.kill()
        child.wait()
        _phases.end()


def test_the_start_up_listing_waits_no_longer_than_the_deadline(monkeypatch):
    # A ps that hangs held a short --deadline unarmed for 5 s.
    asked = []
    monkeypatch.setattr(_phases, "_listing", lambda timeout=5.0: asked.append(timeout))
    try:
        _phases.begin("load", at=time.monotonic(), within=1.0)
        _phases.end()
        _phases.begin("load", at=time.monotonic() - 10, within=1.0)
    finally:
        _phases.end()
    assert asked[0] <= 1.0
    assert asked[1] == _phases._LIST_FLOOR


@posix_only
def test_a_child_that_took_an_inherited_pid_is_swept(monkeypatch):
    # The sweep spared any child whose pid had been an inherited one's: one
    # the command started after that process ended survived the deadline.
    me = os.getpid()
    ages = {4242: 1.0}
    monkeypatch.setattr(
        _phases, "_listing", lambda timeout=5.0: ({me: 1, 4242: me, 4343: 4242}, ages)
    )
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    _phases.begin("run", at=time.monotonic() - 30)
    try:
        assert sorted(_phases._started_since({4242})) == [4242, 4343]
        ages[4242] = 31.0  # the inherited process itself: still spared
        assert _phases._started_since({4242}) == []
        ages.clear()  # no ages listed: spared, as before
        assert _phases._started_since({4242}) == []
    finally:
        _phases.end()


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("00:07", 7.0),
        ("1:02:03", 3723.0),
        ("2-00:00:01", 172801.0),
        ("x", None),
        ("1:2:3:4", None),
    ],
)
def test_ps_elapsed_times_are_read(text, seconds):
    assert _phases._etime(text) == seconds


def test_the_deadline_waits_for_the_lock_no_longer_than_a_second():
    import threading

    held, release = threading.Event(), threading.Event()

    def hold():
        with _phases._lock:
            held.set()
            release.wait(10)

    # Counting begins first: begin() takes the lock itself, and would wait
    # for the holder (round 14: the test then could not fail).
    _phases.begin("run")
    t = threading.Thread(target=hold)
    t.start()
    held.wait(10)
    start = time.monotonic()
    try:
        _phases.halt()
        assert time.monotonic() - start < _phases._HALT_WAIT + 0.5
    finally:
        release.set()
        t.join()
        _phases.end()


def test_a_stop_that_stalls_does_not_hold_the_command_past_its_bound():
    stalled = """
import time
from bngsim import _phases
_phases.stop_children = lambda: time.sleep(60)
import bngsim
bngsim.Simulator.run = lambda self, *a, **k: time.sleep(60)
"""
    run, elapsed = _bngsim(
        "run", DECAY, "--t-end", "1", "--deadline", "2", "--json", script=stalled
    )
    assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
    assert elapsed < 2 + _cli._STOP_WAIT + ALLOWANCE
    assert json.loads(run.stderr)["details"]["limit"] == "--deadline"


def test_a_plain_timeout_leaves_atexits_work_as_main_does(monkeypatch):
    ran = []
    monkeypatch.setattr(_phases, "_at_stop", [lambda: ran.append(1)])
    monkeypatch.setattr(_phases, "_sweep", lambda inherited: None)
    try:
        _phases.stop_children()  # a --timeout expiry: nothing counting
        assert ran == []
    finally:
        _phases.end()  # the stop set, cleared whatever the assert found


def test_no_folder_for_the_process_is_made_once_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    monkeypatch.setattr(_phases, "_at_stop", [])
    monkeypatch.setattr(_phases, "_sweep", lambda inherited: None)
    made = []
    try:
        _phases.begin("run")
        _phases.stop_children()
        with pytest.raises(_phases.Stopping):
            _phases.made_for_the_process(lambda: made.append(1) or str(tmp_path))
    finally:
        _phases.end()
    assert made == []


# ─── Review round 14 ────────────────────────────────────────────────────────


@posix_only
def test_the_sweep_kills_what_it_paused_however_its_listing_stalls(monkeypatch):
    # A ps that took 3 s a listing ran the sweep past the end's bound between
    # its pause and its kill, and left the compiler paused (round 14).
    child = subprocess.Popen(["sleep", "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    calls = []

    def listing(inherited, timeout=5.0):
        calls.append(timeout)
        if len(calls) == 1:
            return [child.pid]
        time.sleep(timeout)  # a ps that answers only at the timeout
        return None

    monkeypatch.setattr(_phases, "_started_since", listing)
    monkeypatch.setattr(_phases, "_has_children", lambda: True)
    monkeypatch.setattr(_phases, "_SWEEP_BUDGET", 0.6)
    try:
        start = time.monotonic()
        _phases._sweep(set())
        assert time.monotonic() - start < 0.6 + 0.5
        assert child.wait(timeout=5) == -9  # killed, not left paused
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_at_the_thread_limit_the_deadline_still_reports():
    # The end's stop ran on a thread; with none to be had it exited with no
    # report, for a plain --timeout too (round 14).
    no_thread = """
import threading, types, time, bngsim
import bngsim._cli as cli
class NoThread:
    def __init__(self, *a, **k):
        pass
    def start(self):
        raise RuntimeError("can't start new thread")
real = {k: getattr(threading, k) for k in dir(threading) if not k.startswith("__")}
cli.threading = types.SimpleNamespace(**{**real, "Thread": NoThread})
bngsim.Simulator.steady_state = lambda self, **k: time.sleep(60)
"""
    for limit in ("--deadline", "--timeout"):
        run, _ = _bngsim("steady-state", DECAY, limit, "3", "--json", script=no_thread)
        assert run.returncode == _cli.EXIT_TIMEOUT, (limit, run.stderr)
        assert json.loads(run.stderr)["code"] == "run.timeout"


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_last_network_in_another_folder_is_the_one_loaded(tmp_path):
    # prefix=>"../x" writes the last network beside the work folder: it was
    # looked for inside, missed, and an earlier one stood in (round 14).
    def net(k):
        return (
            "begin parameters\\n1 k " + k + "\\nend parameters\\nbegin species\\n"
            "1 A() 10\\nend species\\nbegin reactions\\n1 1 0 k\\nend reactions\\n"
            "begin groups\\n1 A 1\\nend groups\\n"
        )

    body = (
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
        f'open(my $f, \'>\', "$dir/$src.net"); print $f "{net("1")}"; close $f;\n'
        'print "Wrote network in net format to $dir/$src.net.\\n";\n'
        f'open($f, \'>\', "$dir/../x.net"); print $f "{net("5")}"; close $f;\n'
        'print "Wrote network in net format to $dir/../x.net.\\n"; exit 0;\n'
    )
    env, model = _bng2_standin(tmp_path, body, 'generate_network({prefix=>"../x"})\n')
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert run.returncode == 0, run.stderr
    params = {p["name"]: p["value"] for p in json.loads(run.stdout)["parameters"]}
    assert params["k"] == 5.0
    # It was written inside the load's own work folder, not beside it in the
    # temporary folder, where every load with that prefix wrote the same file
    # and one could read another's (review of round 15). Nothing is left.
    assert list((tmp_path / "tmp").iterdir()) == []


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_network_written_outside_the_work_folder_is_refused(tmp_path):
    # An absolute prefix=> names a file every load of the model shares: by the
    # time it is read it may be another load's, or half written again.
    shared = tmp_path / "shared"
    shared.mkdir()
    body = _net_body((f"{shared}/x.net", "5"))
    env, model = _bng2_standin(tmp_path, body, f'generate_network({{prefix=>"{shared}/x"}})\n')
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert run.returncode != 0
    error = json.loads(run.stderr)
    assert "outside the loader's own folder" in error["message"], error


@pytest.mark.parametrize(
    ("text", "climb"),
    [
        ("generate_network({overwrite=>1})", 0),
        ('generate_network({prefix=>"x"})', 0),
        ('generate_network({prefix=>"../x"})', 1),
        ("generate_network({prefix => '../../a/../x'})", 3),
        ('generate_network({prefix=>"../x"})\ngenerate_network({prefix=>"..\\\\..\\\\y"})', 2),
    ],
)
def test_the_output_folder_is_as_deep_as_a_prefix_climbs(text, climb):
    from bngsim import _bngl_loader

    assert _bngl_loader._prefix_climb(text) == climb


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_a_last_network_that_is_not_there_is_refused(tmp_path):
    # BNG2.pl wrote two networks and the last is not where it said: the one
    # there is not taken for it (round 14; round 15 found the file by any
    # reading of the name first, and asks that it wrote another).
    body = (
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
        'open(my $f, \'>\', "$dir/$src.net"); print $f "begin species\\nend species\\n";'
        " close $f;\n"
        'print "Wrote network in net format to $dir/$src.net.\\n";\n'
        'print "Wrote network in net format to $dir/gone.net.\\n"; exit 0;\n'
    )
    env, model = _bng2_standin(tmp_path, body)
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert run.returncode == _cli.EXIT_ERROR, run.stderr
    assert "no file is there by that name" in json.loads(run.stderr)["message"]


def test_no_source_is_written_once_stopping(monkeypatch):
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    monkeypatch.setattr(_phases, "_at_stop", [])
    monkeypatch.setattr(_phases, "_sweep", lambda inherited: None)
    try:
        _phases.begin("compile")
        _phases.refuse_if_stopping()  # not yet
        _phases.stop_children()
        with pytest.raises(_phases.Stopping):
            _phases.refuse_if_stopping()
    finally:
        _phases.end()
    _phases.refuse_if_stopping()  # not counting: never


def test_the_check_reserve_reads_the_runs_own_time_not_the_write_after_it(monkeypatch):
    args = _cli._build_parser().parse_args(["check", DECAY, "--t-end", "1", "--deadline", "20"])
    # The run phase took 4 s, of which the run itself nothing: the rest was
    # writing --out (round 14 found that counted as the run's own time).
    monkeypatch.setattr(_phases, "snapshot", lambda: ("check", {"load": 0.0, "run": 4.0}))
    monkeypatch.setattr(_phases, "elapsed", lambda: 4.0)
    args.run_seconds = 0.0
    assert _cli._check_budget(args) == pytest.approx(20 - 4 - 2)


def test_amicis_staging_is_scratch_a_deadline_removes(tmp_path, monkeypatch):
    from bngsim import _check_amici

    seen = []

    class Importer:
        def __init__(self, sbml, from_file=False):
            pass

        def sbml2amici(self, name, where, **kw):
            paths = set(_phases._scratch.values())
            log = [p for p in paths if p.name.startswith(".building_") and p.suffix == ".log"]
            seen.append(Path(where) in paths and len(log) == 1)
            raise RuntimeError("stand-in build")

    fake = types.SimpleNamespace(SbmlImporter=Importer, __version__="0.0", __commit__="x")
    monkeypatch.setattr(_check_amici, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_check_amici, "amici_version", lambda amici: ("0.0", "x"))
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    try:
        _phases.begin("check")
        why = _check_amici.build_engine(fake, "<sbml/>")
    finally:
        _phases.end()
    assert seen == [True] and "stand-in build" in why


# ─── Review round 15 ────────────────────────────────────────────────────────


@posix_only
def test_bng2s_printed_path_is_read_back_to_the_file_it_names():
    from bngsim._bngl_loader import finished_network, net_files_written, printed_paths, shown

    real = "/tmp/dossier é/modèle.net"
    # perl that encodes its output (PERL_UNICODE=S, -CS) writes each byte of
    # the path it was given as a character of its own, in UTF-8.
    doubled = os.fsencode(real).decode("latin-1")
    assert doubled != real and real in printed_paths(doubled)
    assert printed_paths(real)[0] == real
    # A byte that is not UTF-8 is kept, and read back as this system names files.
    odd = b"/tmp/mod\xe8le.net".decode("utf-8", "surrogateescape")
    assert os.fsencode(printed_paths(odd)[0]) == b"/tmp/mod\xe8le.net"
    assert shown(odd) == "/tmp/mod\ufffdle.net"
    gen = "ACTION: generate_network\n"
    assert finished_network(gen + f"Wrote network in net format to {doubled}.\n", "modèle.net")
    assert not finished_network(gen + f"Wrote network in net format to {doubled}.\n", "m.net")
    assert net_files_written(
        "Wrote network in net format to a.net.\nWrote model and network in net format to b.net.\n"
        "Wrote model in net format to c.net.\nWrote model in bngl format to d.bngl.\n"
    ) == ["a.net", "b.net", "c.net"]


def _net_body(*writes: tuple[str, str]) -> str:
    """A stand-in BNG2.pl that writes, and says it wrote, each (path, k) in
    turn: the path in perl, with $dir the --outdir and $src the model's name."""
    body = (
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
    )
    for path, k in writes:
        net = (
            "begin parameters\\n1 k " + k + "\\nend parameters\\nbegin species\\n"
            "1 A() 10\\nend species\\nbegin reactions\\n1 1 0 k\\nend reactions\\n"
            "begin groups\\n1 A 1\\nend groups\\n"
        )
        body += (
            f'open(my $f, \'>\', "{path}") or die; print $f "{net}"; close $f;\n'
            f'print "Wrote network in net format to {path}.\\n";\n'
        )
    return body + "exit 0;\n"


def _accented(tmp_path: Path, body: str, perl: dict, actions: str = "") -> tuple[dict, Path]:
    """The stand-in, run on modèle.bngl with a temporary folder that has an
    accent too, and *perl*'s settings in the environment."""
    env, model = _bng2_standin(tmp_path, body, actions)
    tmp = tmp_path / "tmp é"
    tmp.mkdir()
    accented = model.rename(tmp_path / "modèle.bngl")
    return {**env, "TMPDIR": str(tmp), **perl}, accented


def _k(run) -> float:
    assert run.returncode == 0, run.stderr
    return {p["name"]: p["value"] for p in json.loads(run.stdout)["parameters"]}["k"]


_ENCODING_PERL = [{"PERL_UNICODE": "S"}, {"PERL_UNICODE": ""}, {"PERL5OPT": "-CS"}]


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
@pytest.mark.parametrize("perl", _ENCODING_PERL, ids=["S", "empty", "PERL5OPT"])
def test_a_network_perl_printed_encoded_is_loaded(tmp_path, perl):
    # The path BNG2.pl printed came back as mojibake, named no file, and the
    # load was refused where main loaded it (round 15).
    env, model = _accented(tmp_path, _net_body(("$dir/$src.net", "3")), perl)
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert _k(run) == 3.0


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_the_last_of_several_networks_perl_printed_encoded_is_loaded(tmp_path):
    # A print_iter snapshot first, and a last network beside the work folder.
    for writes, k in (
        ((("$dir/${src}_1.net", "1"), ("$dir/$src.net", "5")), 5.0),
        ((("$dir/$src.net", "1"), ("$dir/../x.net", "7")), 7.0),
    ):
        case = tmp_path / str(int(k))
        case.mkdir()
        actions = 'generate_network({prefix=>"../x"})\n' if k == 7.0 else ""
        env, model = _accented(case, _net_body(*writes), {"PERL_UNICODE": "S"}, actions)
        run, _ = _bngsim("inspect", str(model), "--json", env=env)
        assert _k(run) == k


@posix_only
@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl to run the stand-in BNG2.pl")
def test_one_network_whose_printed_name_names_no_file_is_found_as_main_finds_it(tmp_path):
    # A name no reading brings back (a code page this system does not name
    # files in): BNG2.pl wrote one network, so the one there is it.
    body = (
        "my ($out) = grep { $ARGV[$_] eq '--outdir' } 0..$#ARGV;\n"
        "my $dir = $ARGV[$out + 1];\n"
        "my ($src) = $ARGV[-1] =~ m{([^/]+)\\.bngl$};\n"
        'open(my $f, \'>\', "$dir/$src.net"); print $f "begin parameters\\n1 k 4\\n'
        'end parameters\\nbegin species\\n1 A() 10\\nend species\\n"; close $f;\n'
        'print "Wrote network in net format to $dir/\\xff$src.net.\\n"; exit 0;\n'
    )
    env, model = _bng2_standin(tmp_path, body)
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert _k(run) == 4.0


_BNG = None


def _real_bng2():
    global _BNG
    if _BNG is None:
        from bngsim._bngpath import resolve_bng

        _BNG = resolve_bng()
    return _BNG


@posix_only
@pytest.mark.skipif(not _real_bng2().ok, reason="needs BNG2.pl")
@pytest.mark.parametrize("perl", _ENCODING_PERL, ids=["S", "empty", "PERL5OPT"])
def test_a_real_bng2_printing_encoded_paths_loads_the_model(tmp_path, perl):
    model = tmp_path / "modèle.bngl"
    model.write_text(
        "begin model\nbegin parameters\nk 2\nend parameters\n"
        "begin molecule types\nA()\nend molecule types\n"
        "begin seed species\nA() 10\nend seed species\n"
        "begin observables\nMolecules A A()\nend observables\n"
        "begin reaction rules\nA() -> 0 k\nend reaction rules\nend model\n"
    )
    tmp = tmp_path / "tmp é"
    tmp.mkdir()
    env = {"TMPDIR": str(tmp), "BNGSIM_BNGL_CACHE_DIR": str(tmp_path / "cache"), **perl}
    run, _ = _bngsim("inspect", str(model), "--json", env=env)
    assert _k(run) == 2.0


@posix_only
def test_the_sweep_kills_only_what_it_paused(monkeypatch):
    # A pid gone before its pause may be another process's by the kill, up to
    # the sweep's 3 s later: it is not signalled again (round 15).
    sent = []
    real = os.kill

    def kill(pid, sig):
        if pid not in (999_001, 999_002):
            return real(pid, sig)
        sent.append((pid, sig))
        if pid == 999_001:
            raise ProcessLookupError

    listings = iter([[999_001, 999_002], [999_001, 999_002]])
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(_phases, "_started_since", lambda inherited, timeout=5.0: next(listings))
    monkeypatch.setattr(_phases, "_has_children", lambda: True)
    _phases._sweep(set())
    assert sent == [
        (999_001, signal.SIGSTOP),
        (999_002, signal.SIGSTOP),
        (999_002, signal.SIGKILL),
    ]


@posix_only
def test_the_sweep_kills_what_it_paused_when_its_listing_raises(monkeypatch):
    child = subprocess.Popen(["sleep", "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    calls = []

    def listing(inherited, timeout=5.0):
        calls.append(1)
        if len(calls) == 1:
            return [child.pid]
        raise RuntimeError("a listing that broke")

    monkeypatch.setattr(_phases, "_started_since", listing)
    monkeypatch.setattr(_phases, "_has_children", lambda: True)
    try:
        with pytest.raises(RuntimeError):
            _phases._sweep(set())
        assert child.wait(timeout=5) == -signal.SIGKILL  # killed, not left paused
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_nothing_is_paused_once_the_process_is_ending(monkeypatch):
    sent = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    try:
        _phases.kill_paused(seal=True)
        assert _phases._pause(999_003) is False
        assert sent == []
        _phases.begin("run")  # a command begun again pauses again
        assert _phases._pause(999_003) is True
        _phases.kill_paused()
        assert sent == [(999_003, signal.SIGSTOP), (999_003, signal.SIGKILL)]
    finally:
        _phases.end()
        with _phases._pause_lock:
            _phases._sealed[0] = False
            _phases._paused.clear()


@posix_only
def test_the_end_kills_what_the_sweep_paused_when_its_wait_gives_up(tmp_path):
    # The end's wait for the stop gave up with the sweep between its pause and
    # its kill, and os._exit left the child stopped (round 15).
    #
    # The child is started by the load, the command's first step, and not by
    # the run: on a loaded machine the load and the build took the command
    # past its 2 s before the run began, so no child was ever started, and a
    # command that is slow even to reach the load gets a longer deadline (#2419).
    pidfile = tmp_path / "pid"
    script = f"""
import subprocess, time, bngsim
import bngsim._cli as cli
from bngsim import _phases
cli._STOP_WAIT = 1.0
# The command inherits no child, so its start needs no ps either.
_phases._children_of = lambda pid, timeout=None: set()
child = []
calls = []
def listing(inherited, timeout=5.0):
    calls.append(1)
    if len(calls) == 1:
        # The child, as a listing finds it: ps itself can take longer than
        # the end's 1 s wait on a loaded machine (#2419).
        for _ in range(20):  # the load may not yet have noted the child
            if child:
                return list(child)
            time.sleep(0.05)
        return []
    time.sleep(30)  # a listing that stalls past the end's wait
    return None
_phases._started_since = listing
def slow(*a, **k):
    child.append(subprocess.Popen(["sleep", "60"]).pid)
    open({str(pidfile)!r}, "w").write(str(child[0]))
    time.sleep(60)
bngsim.Model.load = slow
"""
    run, elapsed, deadline = _until_started(
        lambda deadline: _bngsim(
            "steady-state", DECAY, "--deadline", str(deadline), "--json", script=script
        ),
        2,
        pidfile,
    )
    pid = int(pidfile.read_text())
    try:
        assert run.returncode == _cli.EXIT_TIMEOUT, run.stderr
        assert json.loads(run.stderr)["code"] == "run.timeout"
        assert _gone(pid)  # killed, not left stopped
        assert elapsed < deadline + ALLOWANCE
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def test_out_is_written_directly_where_no_folder_can_be_made(tmp_path, monkeypatch):
    # No folder beside the file and none in the temporary folder: the file is
    # written, as without --deadline, where the command failed after its run.
    import tempfile

    def no_folder(*args, **kwargs):
        raise FileNotFoundError(errno.ENOENT, "no such folder")

    monkeypatch.setattr(tempfile, "mkdtemp", no_folder)
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    target = tmp_path / "run.csv"
    try:
        _phases.begin("run")
        _cli._write_whole(str(target), lambda where: Path(where).write_text("a,b\n"))
        assert _phases.written() == [str(target)]
    finally:
        _phases.end()
    assert target.read_text() == "a,b\n"


def test_a_run_records_its_own_time_for_the_check_reserve():
    args = _cli._build_parser().parse_args(["check", DECAY, "--t-end", "1"])
    _cli._validate(args)
    start = time.monotonic()
    _cli._do_run(args)
    assert 0.0 <= args.run_seconds <= time.monotonic() - start


def test_no_c_source_is_written_once_stopping(tmp_path, monkeypatch):
    # The stop removed the source's registered path; written after it, it was
    # left in the cache when the process ended (round 14; round 15 found no
    # test of the call before the write).
    from bngsim import _codegen

    written = []
    real = Path.write_text

    def write_text(self, *args, **kwargs):
        written.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    monkeypatch.setattr(_codegen, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(_codegen._toolchain, "check", lambda: (["cc"], None))
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    monkeypatch.setattr(_phases, "_at_stop", [])
    monkeypatch.setattr(_phases, "_sweep", lambda inherited: None)
    try:
        _phases.begin("compile")
        _phases.stop_children()
        with pytest.raises(_phases.Stopping):
            _codegen._compile_rhs_uncached(
                "double x;\n", "m", tmp_path / "m.so", "t", tmp_path / "m.t.so"
            )
    finally:
        _phases.end()
    assert [p for p in written if p.suffix == ".c"] == []
    assert list(tmp_path.iterdir()) == []


def test_a_biomodels_cache_write_is_scratch_a_deadline_removes(tmp_path, monkeypatch):
    from bngsim import _biomodels

    seen = []
    real = Path.write_bytes

    def write_bytes(self, data):
        seen.append(self in set(_phases._scratch.values()))
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    monkeypatch.setattr(_phases, "_children_of", lambda pid, timeout=None: set())
    try:
        _phases.begin("load")
        _biomodels._write_atomic(tmp_path / "entry.json", b"{}")
    finally:
        _phases.end()
    assert seen == [True]
    assert [p.name for p in tmp_path.iterdir()] == ["entry.json"]


def _experiment_script(extra: str = "") -> str:
    """The command run on the tests' BioModels entry, served from memory."""
    return f"""
import os, sys
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
import _biomodels_entry
from bngsim import _biomodels
_biomodels._get = _biomodels_entry.FakeBioModels()
{extra}
"""


def _experiment_env(tmp_path: Path) -> dict:
    return {"BNGSIM_BIOMODELS_CACHE_DIR": str(tmp_path / "cache")}


def test_an_experiments_run_is_the_run_phase(tmp_path):
    # main's --experiment (#1972) ran its runs under the load's phase.
    from _biomodels_entry import ID

    slow = "import time, bngsim\nbngsim.run_protocol = lambda *a, **k: time.sleep(60)\n"
    run, elapsed = _bngsim(
        "run",
        ID,
        "--experiment",
        "figure1.sedml",
        "--deadline",
        "4",
        "--json",
        script=_experiment_script(slow),
        env=_experiment_env(tmp_path),
        cwd=tmp_path,
    )
    _deadline_error(run, 4.0, elapsed, "run")


def test_a_deadline_in_an_experiments_checks_keeps_its_runs(tmp_path):
    # main's --experiment wrote its arrays directly, and a deadline in its
    # checks lost its runs.
    from _biomodels_entry import ID

    slow = "import time, bngsim\nbngsim.Result.check = lambda *a, **k: time.sleep(60)\n"
    run, elapsed = _bngsim(
        "check",
        ID,
        "--experiment",
        "figure1.sedml",
        "--deadline",
        "6",
        "--json",
        "--out",
        "arrays",
        script=_experiment_script(slow),
        env=_experiment_env(tmp_path),
        cwd=tmp_path,
    )
    error = _deadline_error(run, 6.0, elapsed, "check")
    arrays = str(tmp_path / "arrays" / "0.npz")
    assert error["details"]["written"] == [arrays]
    finished = error["details"]["finished"]
    assert finished["experiment"]["file"] == "figure1.sedml"
    (only,) = finished["runs"]
    assert "check" not in only and only["out"] == arrays
    assert only["digest"]["observables"]["columns"][0]["last"] > 0
    assert np_load_time_end(arrays) == 4.0


def np_load_time_end(path: str) -> float:
    import numpy as np

    with np.load(path) as data:
        return float(data["time"][-1])


def test_an_experiments_check_budget_is_cut_by_the_deadline(tmp_path):
    from _biomodels_entry import ID

    log = tmp_path / "budgets"
    record = (
        "import bngsim\n"
        "real = bngsim.Result.check\n"
        "def check(self, *a, budget=None, **k):\n"
        f"    open({str(log)!r}, 'a').write(repr(budget) + '\\n')\n"
        "    return real(self, *a, budget=budget, **k)\n"
        "bngsim.Result.check = check\n"
    )
    run, _ = _bngsim(
        "check",
        ID,
        "--experiment",
        "figure1.sedml",
        "--deadline",
        "40",
        "--json",
        script=_experiment_script(record),
        env=_experiment_env(tmp_path),
        cwd=tmp_path,
    )
    assert run.returncode in (0, _cli.EXIT_CHECK_FAILED), run.stderr
    payload = json.loads(run.stdout)
    (given,) = [float(b) for b in log.read_text().split()]
    budget = payload["budget"]
    assert budget["given"] == 600.0 and budget["cut_by"] == "--deadline"
    assert budget["limit"] == pytest.approx(given) and 0 < given < 40 - 4
    # Without --deadline, --budget as main gives it.
    log.unlink()
    run, _ = _bngsim(
        "check",
        ID,
        "--experiment",
        "figure1.sedml",
        "--json",
        script=_experiment_script(record),
        env=_experiment_env(tmp_path),
        cwd=tmp_path,
    )
    assert "budget" not in json.loads(run.stdout)
    assert [float(b) for b in log.read_text().split()] == [600.0]


def test_a_many_run_experiments_checks_share_what_the_deadline_leaves(tmp_path):
    # The reserve for a rerun's overrun was 1.5 times the whole protocol's
    # time, though a rerun repeats one result, and each check's share was
    # fixed before the first ran, so one that overran its share left the later
    # ones theirs whole (review of round 15). Five results, 10 s of runs in
    # all: the reserve is now for one result's 2 s, and a first check that
    # takes 7 s leaves the next a smaller share.
    from _biomodels_entry import ID

    log = tmp_path / "budgets"
    record = (
        "import time, bngsim\n"
        "real_protocol = bngsim.run_protocol\n"
        "def protocol(*a, **k):\n"
        "    ran = real_protocol(*a, **k)\n"
        "    time.sleep(10)\n"
        "    return list(ran) * 5\n"
        "bngsim.run_protocol = protocol\n"
        "real = bngsim.Result.check\n"
        "def check(self, *a, budget=None, **k):\n"
        f"    open({str(log)!r}, 'a').write(repr(budget) + '\\n')\n"
        "    if len(open(" + repr(str(log)) + ").read().split()) == 1:\n"
        "        time.sleep(7)\n"
        "    return real(self, *a, budget=budget, **k)\n"
        "bngsim.Result.check = check\n"
    )
    run, _ = _bngsim(
        "check",
        ID,
        "--experiment",
        "figure1.sedml",
        "--deadline",
        "50",
        "--json",
        script=_experiment_script(record),
        env=_experiment_env(tmp_path),
        cwd=tmp_path,
    )
    assert run.returncode in (0, _cli.EXIT_CHECK_FAILED), run.stderr
    given = [float(b) for b in log.read_text().split()]
    assert len(given) == 5
    # About 50 - 12 spent - (5 + 1.5 * 2) reserved = 30 s for five checks;
    # the protocol's whole 10 s reserved 1.5 times left about 18.
    assert 5 * given[0] > 24, given
    assert given[1] < given[0], given
