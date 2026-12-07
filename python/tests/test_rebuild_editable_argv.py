"""`scripts/rebuild_editable.py` must answer ``--help`` instead of rebuilding.

The script took no arguments and read none, so any command line was ignored
rather than refused: ``--help``, the first thing anyone types at a script they
do not know, started a full configure and rebuild of the extension in the
shared build tree, and a mistyped flag did the same. The benchmark runners had
the same defect (GH #488, #489); this is the one script in ``scripts/`` that
the docs tell every contributor to run.

It now reads its command line first, before the bootstrap install or the
configure: ``--help`` prints the docstring and the CMake settings an
environment variable can set, and anything else is refused with exit 2.

Every test here makes each way the script starts work raise, so that a
regression fails the test instead of starting a real build.
"""

from __future__ import annotations

import importlib.util
import runpy
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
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


class _Started(AssertionError):
    """The script started work it should not have."""


def _refuse(what: str):
    def refuse(*args: object, **kwargs: object) -> None:
        raise _Started(f"the script started {what}")

    return refuse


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
    out = capsys.readouterr().out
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
    assert "rebuild_editable.py: error:" in capsys.readouterr().err


def test_the_script_reads_its_own_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Run as a script, so the __main__ guard is what passes the command line.
    # Each process the script could start raises, so a guard that dropped the
    # arguments fails here at the first one instead of rebuilding.
    monkeypatch.setattr(subprocess, "Popen", _refuse("a process"))
    monkeypatch.setattr(sys, "argv", [str(REBUILD_EDITABLE), "--help"])
    with pytest.raises(SystemExit) as exit_:
        runpy.run_path(str(REBUILD_EDITABLE), run_name="__main__")
    assert exit_.value.code == 0
    assert capsys.readouterr().out.startswith("usage: rebuild_editable.py [-h]\n")


def test_no_arguments_reads_none_from_the_callers_command_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # main() called in-process with nothing passed reads no arguments, not the
    # caller's sys.argv: under pytest that holds pytest's own flags.
    mod = _load_rebuild_editable()
    monkeypatch.setattr(sys, "argv", ["pytest", "--bogus", "-x"])
    monkeypatch.setattr(mod, "_cmake_env", _refuse("to read the SDK"))
    with pytest.raises(_Started, match="to read the SDK"):
        mod.main()
