"""``ci/rerun_crashed_tests.py``: a test whose xdist worker died is run alone (#1901).

pytest-xdist keeps of a dead worker only "worker 'gwN' crashed while running
'ID'"; what the worker printed on its way out is gone. sanitizers.yml reruns
each such test alone, with capture off, so the log shows it under the test's
name. The end-to-end test below makes a worker die after writing to stderr, and
checks that the suite's log lacks the message and the rerun's output has it.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "ci" / "rerun_crashed_tests.py"

if not SCRIPT.is_file():  # an installed wheel carries no ci/ directory
    pytest.skip("ci/rerun_crashed_tests.py lives in the source root", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("bngsim_ci_rerun_crashed_tests", SCRIPT)
assert _spec and _spec.loader
rct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rct)

# Cut down from the log of the nightly that #1901 reports, plus a node id that
# holds a ' (repr then quotes it with ").
LOG = """\
python/tests/test_nfsim_a.py ..x..                                    [ 12%]
[gw3] node down: Not properly terminated
F
replacing crashed worker gw3
worker 'gw3' crashed while running 'python/tests/test_nfsim_a.py::test_one[case-1]'
[gw1] node down: Not properly terminated
worker 'gw1' crashed while running "python/tests/test_b.py::test_two[it's]"
=========================== short test summary info ============================
FAILED python/tests/test_nfsim_a.py::test_one[case-1] - worker 'gw3' crashed while running 'python/tests/test_nfsim_a.py::test_one[case-1]'
FAILED python/tests/test_b.py::test_two[it's] - worker 'gw1' crashed while running "python/tests/test_b.py::test_two[it's]"
"""  # noqa: E501 - lines of a real log


def test_crashed_tests_are_read_once_each_in_order():
    assert rct.crashed_ids(LOG) == [
        "python/tests/test_nfsim_a.py::test_one[case-1]",
        "python/tests/test_b.py::test_two[it's]",
    ]
    assert rct.crashed_ids("=== 2310 passed, 41 skipped in 2702.11s ===\n") == []


def test_a_rerun_runs_unsharded_preloaded_and_reports_to_stderr():
    env = rct.rerun_environment(
        {
            "BNGSIM_TEST_SHARD": "2/3",
            "SAN_PRELOAD": "/x/libasan.so /x/libubsan.so",
            "ASAN_OPTIONS": "abort_on_error=1:log_path=/t/san/asan",
            "UBSAN_OPTIONS": "halt_on_error=1:log_path=/t/san/ubsan",
            "PATH": "/usr/bin",
        }
    )
    assert env == {
        "SAN_PRELOAD": "/x/libasan.so /x/libubsan.so",
        "LD_PRELOAD": "/x/libasan.so /x/libubsan.so",
        "ASAN_OPTIONS": "abort_on_error=1:log_path=/t/san/asan:log_path=stderr",
        "UBSAN_OPTIONS": "halt_on_error=1:log_path=/t/san/ubsan:log_path=stderr",
        "PATH": "/usr/bin",
    }
    # Outside the sanitizer job: nothing added.
    assert rct.rerun_environment({"PATH": "/usr/bin"}) == {"PATH": "/usr/bin"}


def _child_env() -> dict[str, str]:
    # The pytest runs below are of their own: none of this session's settings.
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PYTEST_") and k != "BNGSIM_TEST_SHARD"
    }


def test_what_a_dead_worker_printed_reaches_the_rerun(tmp_path, monkeypatch, capsys):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_dies.py").write_text(
        "import os, sys\n"
        "def test_passes():\n"
        "    pass\n"
        "def test_dies():\n"
        "    sys.stderr.write('the cause, as the worker printed it\\n')\n"
        "    sys.stderr.flush()\n"
        "    os._exit(7)\n",
        encoding="utf-8",
    )
    env = _child_env()
    suite = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            "-n",
            "1",
            "test_dies.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    log = suite.stdout + suite.stderr
    assert suite.returncode == 1, log
    assert "crashed while running 'test_dies.py::test_dies'" in log
    assert "the cause, as the worker printed it" not in log  # what #1901 is about
    (tmp_path / "suite.log").write_text(log, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("PYTEST_") or k == "BNGSIM_TEST_SHARD"]:
        monkeypatch.delenv(k)
    out = tmp_path / "crashes.log"
    assert rct.main(["suite.log", "--python", sys.executable, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "1 test(s) crashed their worker; rerunning 1 alone." in printed
    assert "::group::test_dies.py::test_dies run alone: exit 7" in printed
    assert "the cause, as the worker printed it" in printed
    assert "the cause, as the worker printed it" in out.read_text(encoding="utf-8")


def test_reruns_stop_at_max_and_at_their_timeout(tmp_path, monkeypatch, capsys):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_hangs.py").write_text(
        "import time\ndef test_hangs():\n    time.sleep(60)\n", encoding="utf-8"
    )
    log = (
        "worker 'gw0' crashed while running 'test_hangs.py::test_hangs'\n"
        "worker 'gw1' crashed while running 'test_hangs.py::test_other'\n"
    )
    (tmp_path / "suite.log").write_text(log, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("PYTEST_") or k == "BNGSIM_TEST_SHARD"]:
        monkeypatch.delenv(k)
    args = ["suite.log", "--python", sys.executable, "--max", "1", "--timeout", "3"]
    assert rct.main(args) == 0
    printed = capsys.readouterr().out
    assert "::group::test_hangs.py::test_hangs run alone: stopped after 3 s" in printed
    assert "Not rerun (over --max 1): test_hangs.py::test_other" in printed


def test_a_suite_with_no_crash_reruns_nothing(tmp_path, capsys):
    (tmp_path / "suite.log").write_text("=== 1 failed, 2309 passed ===\n", encoding="utf-8")
    assert rct.main([str(tmp_path / "suite.log")]) == 0
    assert capsys.readouterr().out == "No worker crashed.\n"


def test_a_log_that_is_not_there_is_an_error(tmp_path, capsys):
    assert rct.main([str(tmp_path / "missing.log")]) == 2
    assert "cannot read" in capsys.readouterr().err
