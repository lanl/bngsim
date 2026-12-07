"""`scripts/rebuild_editable.py` must answer ``--help`` instead of rebuilding.

The script took no arguments and read none, so any command line was ignored
rather than refused: ``--help``, the first thing anyone types at a script they
do not know, started a full configure and rebuild of the extension in the
shared build tree, and a mistyped flag did the same. The benchmark runners had
the same defect (GH #488, #489); this is the one script in ``scripts/`` that
the docs tell every contributor to run.

It now reads its command line first, before the bootstrap install or the
configure: ``--help`` prints the docstring, the build type and the feature and
tuning options an environment variable of the same name asks for, and anything
else is refused with exit 2.

Every test here makes each way the script starts work raise, or runs a copy of
the script from a directory that holds nothing else, so that a regression fails
the test instead of starting a real build or taking the shared tree's lock.
"""

from __future__ import annotations

import importlib.util
import os
import re
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _source_root import bngsim_source_root  # noqa: E402

# Through the rig where there is one (issue #594): under run_tests.sh this file
# runs from a copy, where a walk-up from __file__ finds no scripts/.
REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
REBUILD_EDITABLE = REPO_ROOT / "scripts" / "rebuild_editable.py"

pytestmark = pytest.mark.skipif(
    not REBUILD_EDITABLE.exists(),
    reason="scripts/rebuild_editable.py is not in this checkout (installed package)",
)


def _load_rebuild_editable() -> types.ModuleType:
    """Import rebuild_editable.py by path — scripts/ is not a package."""
    name = "_rebuild_editable_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REBUILD_EDITABLE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[name]
        raise
    return mod


class _Started(BaseException):
    """The script started work it should not have. Not an ``Exception``, so
    that the script's own ``except Exception`` (around ``xcrun``, for one)
    cannot swallow it and carry on."""


def _refuse(what: str):
    def refuse(*args: object, **kwargs: object) -> None:
        raise _Started(f"the script started {what}")

    return refuse


def _plain(text: str) -> str:
    """*text* without colour: Python 3.14's argparse colours help where
    ``FORCE_COLOR`` is set, even when it is captured."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.fixture
def nothing_runs(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The script, with every way it starts work made to raise: any process
    (``subprocess.Popen``, which ``run`` and the rest go through), the build
    metadata it reads first, and the bootstrap install."""
    mod = _load_rebuild_editable()
    monkeypatch.setattr(subprocess, "Popen", _refuse("a process"))
    monkeypatch.setattr(mod, "_run", _refuse("a command"))
    monkeypatch.setattr(mod, "_cmake_env", _refuse("to read the SDK"))
    monkeypatch.setattr(mod, "_load_build_info", _refuse("to read the build tree"))
    monkeypatch.setattr(mod, "_bootstrap_editable", _refuse("the bootstrap install"))
    return mod


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_prints_usage_and_builds_nothing(
    nothing_runs: types.ModuleType, flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_:
        nothing_runs.main([flag])
    assert exit_.value.code == 0
    out = _plain(capsys.readouterr().out)
    assert out.startswith("usage: rebuild_editable.py [-h]\n")
    assert "Reconfigure, rebuild, and reinstall the editable bngsim extension." in out
    assert "It takes no arguments." in out
    for name in (
        "CMAKE_BUILD_TYPE",
        *nothing_runs._FEATURE_OPTION_DEFAULTS,
        *nothing_runs._TUNING_SETTING_DEFAULTS,
    ):
        assert f"\n  {name}\n" in out, name


@pytest.mark.parametrize("argv", [["--bogus"], ["build"], ["--rebuild"], ["-j", "8"]])
def test_an_argument_is_refused_before_anything_runs(
    nothing_runs: types.ModuleType, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_:
        nothing_runs.main(argv)
    assert exit_.value.code == 2
    assert "rebuild_editable.py: error:" in _plain(capsys.readouterr().err)


def test_the_script_reads_its_own_command_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Run as a script, so the __main__ guard is what passes the command line.
    # A copy, in a directory that holds nothing else: a guard that dropped the
    # arguments would take that directory for the source tree, find no build
    # there, and start the bootstrap install, whose process raises. Run from
    # the real tree, it would read the shared build and take its lock first.
    script = tmp_path / "scripts" / "rebuild_editable.py"
    script.parent.mkdir()
    shutil.copy(REBUILD_EDITABLE, script)
    monkeypatch.setattr(subprocess, "Popen", _refuse("a process"))
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as exit_:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_.value.code == 0
    assert _plain(capsys.readouterr().out).startswith("usage: rebuild_editable.py [-h]\n")


def test_no_arguments_reads_none_from_the_callers_command_line(
    nothing_runs: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # main() called in-process with nothing passed reads no arguments, not the
    # caller's sys.argv: under pytest that holds pytest's own flags. So it gets
    # past the parse to its first piece of work, which raises.
    monkeypatch.setattr(sys, "argv", ["pytest", "--bogus", "-x"])
    with pytest.raises(_Started):
        nothing_runs.main()
