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

import json
import os
import shutil
import subprocess
import sys
import time

import bngsim
import pytest
from bngsim import _cli, _phases

DECAY = str(bngsim.examples.path("decay", "sbml"))

#: Seconds past the deadline a command may take to report and end: starting
#: Python, the watchdog's report, and the children stopped.
ALLOWANCE = 8.0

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
        env={**os.environ, **(env or {})},
        cwd=cwd,
    )
    return run, time.monotonic() - start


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
    assert set(error["details"]["phases"]) == {"load", "run"}
    assert "while running" in error["message"]


def test_a_slow_check_is_stopped_and_named():
    slow = "import time, bngsim\nbngsim.Result.check = lambda self, *a, **k: time.sleep(60)\n"
    run, elapsed = _bngsim(
        "check", DECAY, "--t-end", "1", "--deadline", "4", "--json", script=slow
    )
    error = _deadline_error(run, 4.0, elapsed, "check")
    assert set(error["details"]["phases"]) == {"load", "run", "check"}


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
    run, elapsed = _bngsim(
        "run", str(model), "--network", "--t-end", "1", "--deadline", "4", "--json", env=env
    )
    error = _deadline_error(run, 4.0, elapsed, "generate")
    assert "generating the network" in error["message"]
    assert _gone(int(pidfile.read_text()))


@posix_only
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
    env = {"CC": str(cc), "BNGSIM_CODEGEN_CACHE_DIR": str(cache)}
    args = ("run", DECAY, "--t-end", "1", "--sensitivity-params", "k", "--json")
    run, elapsed = _bngsim(*args, "--deadline", "6", env=env)
    error = _deadline_error(run, 6.0, elapsed, "compile")
    assert "compiling the model's code" in error["message"]
    started = [int(p) for p in pids.read_text().split()]
    assert started and all(_gone(p) for p in started)
    # Nothing half-built was left to be taken for a library.
    assert not [p for p in cache.iterdir() if p.suffix in (".so", ".dylib", ".dll", ".c")]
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


# ─── The phase ledger ───────────────────────────────────────────────────────


def test_time_is_charged_to_the_innermost_phase():
    try:
        _phases.begin("load")
        time.sleep(0.05)
        _phases.switch("run")
        with _phases.phase("compile"):
            time.sleep(0.1)
        time.sleep(0.05)
        current, spent = _phases.snapshot()
    finally:
        _phases.end()
    assert current == "run"
    assert list(spent) == ["load", "run", "compile"]
    assert spent["compile"] == pytest.approx(0.1, abs=0.05)
    assert spent["load"] == pytest.approx(0.05, abs=0.04)
    assert spent["run"] == pytest.approx(0.05, abs=0.04)


def test_nothing_is_counted_unless_a_command_turns_it_on():
    with _phases.phase("compile"):
        pass
    assert _phases.snapshot() == (None, {})


def test_a_child_is_stopped_only_while_it_runs():
    stopped = []
    with _phases.child(lambda: stopped.append(1)):
        pass
    _phases.stop_children()
    assert stopped == []
    with _phases.child(lambda: stopped.append(2)):
        _phases.stop_children()
    assert stopped == [2]
