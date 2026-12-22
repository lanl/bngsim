"""``ci/ubsan_report_path.py``: UBSan's reports reach the file log_path names (#1901).

sanitizers.yml preloads GCC's libasan and libubsan into the test interpreter.
Each has its own report file, and libubsan's call that sets its file from
UBSAN_OPTIONS's log_path binds to libasan's copy of the setter, so UBSan's
reports went to stderr, which pytest-xdist drops with a worker that dies. A .pth
in the job's environment calls libubsan's own setter at every interpreter start.

The workflow's guard step checks the whole on Linux with the real runtimes.
These tests check what can go wrong without them: which path and library are
read from the environment, that the setter is called on libubsan's handle, and
that an interpreter whose site directory holds the .pth still starts when the
call cannot be made.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "ci" / "ubsan_report_path.py"

if not SCRIPT.is_file():  # an installed wheel carries no ci/ directory
    pytest.skip("ci/ubsan_report_path.py lives in the source root", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("bngsim_ci_ubsan_report_path_test", SCRIPT)
assert _spec and _spec.loader
urp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(urp)

ASAN = "/usr/lib/gcc/x86_64-linux-gnu/15/libasan.so"
UBSAN = "/usr/lib/gcc/x86_64-linux-gnu/15/libubsan.so"
#: sanitizers.yml's settings, as the run step sees them.
CI_ENV = {
    "LD_PRELOAD": f"{ASAN} {UBSAN}",
    "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1:log_path=/runner/_temp/san/ubsan",
}


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (CI_ENV["UBSAN_OPTIONS"], "/runner/_temp/san/ubsan"),
        ("log_path=/a/ubsan", "/a/ubsan"),
        ("halt_on_error=1 log_path=/a/ubsan,print_stacktrace=1", "/a/ubsan"),
        # The last one is the one the sanitizer uses: rerun_crashed_tests.py
        # appends log_path=stderr to send a rerun's report to its output.
        ("log_path=/a/ubsan:log_path=stderr", "stderr"),
        ("log_path='/a b:c/ubsan':halt_on_error=1", "/a b:c/ubsan"),
        ('log_path="/a,b/ubsan"', "/a,b/ubsan"),
        ("halt_on_error=1:print_stacktrace=1", None),
        ("log_path=", None),
        ("log_path=/a/ubsan:log_path=", None),
        ("", None),
        # Another flag whose name ends in log_path is not log_path.
        ("xlog_path=/a/ubsan", None),
    ],
)
def test_the_log_path_is_read_as_the_sanitizers_read_it(options, expected):
    assert urp.log_path(options) == expected


@pytest.mark.parametrize(
    ("preload", "expected"),
    [
        (CI_ENV["LD_PRELOAD"], UBSAN),
        (f"{ASAN}:{UBSAN}", UBSAN),
        (f"  {UBSAN}  {ASAN} ", UBSAN),
        ("libasan.so.8 libubsan.so.1", "libubsan.so.1"),
        (ASAN, None),
        ("", None),
        # A directory named for it is not the library.
        ("/opt/libubsan/libasan.so", None),
    ],
)
def test_libubsan_is_found_in_ld_preload(preload, expected):
    assert urp.ubsan_library(preload) == expected


class _Library:
    """ctypes.CDLL as point() uses it: a library's functions by name. (By
    __getattr__: a name with two leading underscores written in a class body
    would be mangled.)"""

    calls: list[tuple[str, str, bytes]] = []

    def __init__(self, name):
        self.name = name

    def __getattr__(self, function):
        return lambda path: self.calls.append((self.name, function, path))


def test_the_setter_is_called_on_libubsans_handle(monkeypatch):
    # By the library's handle, not by name: by name the dynamic linker finds
    # libasan's copy first, which is the bug.
    _Library.calls = []
    monkeypatch.setattr(ctypes, "CDLL", _Library)
    assert urp.point(CI_ENV) is True
    assert _Library.calls == [(UBSAN, "__sanitizer_set_report_path", b"/runner/_temp/san/ubsan")]


@pytest.mark.parametrize(
    "environ",
    [
        {},
        {"UBSAN_OPTIONS": CI_ENV["UBSAN_OPTIONS"]},  # no sanitizer preloaded
        {"LD_PRELOAD": ASAN, "UBSAN_OPTIONS": CI_ENV["UBSAN_OPTIONS"]},
        {"LD_PRELOAD": CI_ENV["LD_PRELOAD"]},  # no log_path: stderr is right
        {"LD_PRELOAD": CI_ENV["LD_PRELOAD"], "UBSAN_OPTIONS": "halt_on_error=1"},
    ],
)
def test_nothing_is_called_without_both(monkeypatch, environ):
    _Library.calls = []
    monkeypatch.setattr(ctypes, "CDLL", _Library)
    assert urp.point(environ) is False
    assert _Library.calls == []


def test_a_failed_call_does_not_stop_the_interpreter(monkeypatch):
    def refuse(name):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(ctypes, "CDLL", refuse)
    monkeypatch.setenv("LD_PRELOAD", CI_ENV["LD_PRELOAD"])
    monkeypatch.setenv("UBSAN_OPTIONS", CI_ENV["UBSAN_OPTIONS"])
    with pytest.raises(OSError):
        urp.point()
    urp._point_quietly()  # what the .pth line calls: it returns


def test_install_writes_a_pth_that_runs_at_interpreter_start(tmp_path):
    assert urp.main(["--install", str(tmp_path)]) == 0
    assert (tmp_path / f"{urp.MODULE}.py").read_bytes() == SCRIPT.read_bytes()
    pth = (tmp_path / f"{urp.MODULE}.pth").read_text(encoding="utf-8")
    # site runs a .pth line only when it starts with "import".
    assert pth.startswith("import ") and pth.count("\n") == 1
    # site processes the directory as it does site-packages at start-up. The
    # probe stands in for libubsan: it records the call, then fails it. The .pth
    # must make the call with log_path, and the failure must leave no "Error
    # processing line" on stderr: every subprocess the suite starts carries the
    # .pth, and tests read what their subprocesses print there.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["LD_PRELOAD"] = "/nowhere/libubsan.so"
    # Quoted: a temp path can hold a colon (C:\ on Windows) or a space, and
    # either ends an unquoted option value.
    env["UBSAN_OPTIONS"] = f"halt_on_error=1:log_path='{tmp_path / 'ubsan'}'"
    probe = (
        "import ctypes, site, sys\n"
        "calls = []\n"
        "class Library:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "    def __getattr__(self, function):\n"
        "        def call(path):\n"
        "            calls.append((self.name, function, path))\n"
        "            raise OSError('refused')\n"
        "        return call\n"
        "ctypes.CDLL = Library\n"
        "site.addsitedir(sys.argv[1])\n"
        "print(repr(calls))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    path = str(tmp_path / "ubsan").encode()
    assert ast.literal_eval(done.stdout.strip()) == [
        ("/nowhere/libubsan.so", "__sanitizer_set_report_path", path)
    ]
    assert "Error processing" not in done.stderr, done.stderr


def test_install_refuses_a_directory_that_is_not_there(tmp_path, capsys):
    assert urp.main(["--install", str(tmp_path / "missing")]) == 2
    assert "is not a directory" in capsys.readouterr().err
