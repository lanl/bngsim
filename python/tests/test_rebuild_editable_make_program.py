"""A rebuild reuses a tree whose recorded build tool is gone.

uv builds the package in a throwaway environment that brings its own ``ninja``
and deletes it when the build ends. Every tree it configured names a
``CMAKE_MAKE_PROGRAM`` under ``~/.cache/uv/builds-v0/.tmpXXXX`` that no longer
exists, so ``scripts/rebuild_editable.py`` failed on its configure with cmake's
"'.../ninja' '--version' failed with: no such file or directory" — on a machine
with no ``ninja`` on ``PATH``, after every ``uv sync``, and with ``ninja``
installed in the venv too, since cmake reads the tool from its cache and looks
nowhere else.

The script now passes a live tool on the configure line where the cached one is
gone (``ninja`` on ``PATH``, or the ``ninja`` package's), keeps the cached one
where it exists, and where there is none stops with a message that names both
ways out.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
REBUILD_EDITABLE = REPO_ROOT / "scripts" / "rebuild_editable.py"

pytestmark = pytest.mark.skipif(
    not REBUILD_EDITABLE.exists(),
    reason="scripts/rebuild_editable.py is not in this checkout (installed package)",
)


def _rebuild_editable() -> types.ModuleType:
    """Import the script by path — ``scripts/`` is not a package."""
    name = "_rebuild_editable_make_program_under_test"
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


def _tree(tmp_path: Path, program: Path, generator: str = "Ninja") -> Path:
    """A build tree whose cache names ``program`` as the tool of ``generator``,
    in the entry types a uv-built tree has."""
    build_dir = tmp_path / "build" / "cp312-whatever"
    build_dir.mkdir(parents=True)
    (build_dir / "CMakeCache.txt").write_text(
        f"CMAKE_MAKE_PROGRAM:UNINITIALIZED={program}\n"
        f"CMAKE_GENERATOR:INTERNAL={generator}\n"
        "CMAKE_BUILD_TYPE:STRING=Release\n"
    )
    return build_dir


def _tool(tmp_path: Path, name: str) -> Path:
    """An executable ``name`` (``name.exe`` on Windows, which ``shutil.which``
    finds through PATHEXT)."""
    tool = tmp_path / "bin" / (name + (".exe" if sys.platform == "win32" else ""))
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    return tool


def _no_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing on PATH, and no importable ``ninja`` package."""
    monkeypatch.setenv("PATH", "")
    monkeypatch.setitem(sys.modules, "ninja", None)


# ── the decision ─────────────────────────────────────────────────────────────


def test_a_tool_that_is_still_there_is_kept(tmp_path: Path) -> None:
    mod = _rebuild_editable()
    build_dir = _tree(tmp_path, _tool(tmp_path, "ninja"))
    assert mod._make_program_override(build_dir) is None


def test_a_tree_never_configured_is_left_to_cmake(tmp_path: Path) -> None:
    mod = _rebuild_editable()
    assert mod._make_program_override(tmp_path / "never-configured") is None


def test_a_gone_ninja_is_replaced_by_the_one_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    live = _tool(tmp_path, "ninja")
    monkeypatch.setenv("PATH", str(live.parent))
    build_dir = _tree(tmp_path, tmp_path / "uv-build-env-gone" / "bin" / "ninja")
    assert mod._make_program_override(build_dir) == str(live)


def test_a_gone_ninja_is_replaced_by_the_ninja_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The case on a Mac with no system ninja: ``uv pip install ninja`` puts one
    in the venv, which is on ``PATH`` only under ``uv run``."""
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    live = _tool(tmp_path, "ninja")
    monkeypatch.setitem(sys.modules, "ninja", types.SimpleNamespace(BIN_DIR=str(live.parent)))
    build_dir = _tree(tmp_path, tmp_path / "uv-build-env-gone" / "bin" / "ninja")
    assert mod._make_program_override(build_dir) == str(live)


def test_a_gone_make_is_replaced_by_make_not_ninja(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree's generator cannot change in place, so its own tool is what is looked for."""
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    _tool(tmp_path, "ninja")
    live = _tool(tmp_path, "make")
    monkeypatch.setenv("PATH", str(live.parent))
    build_dir = _tree(tmp_path, tmp_path / "gone" / "make", generator="Unix Makefiles")
    assert mod._make_program_override(build_dir) == str(live)


def test_a_gone_tool_with_nothing_to_replace_it_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    gone = tmp_path / "uv-build-env-gone" / "bin" / "ninja"
    build_dir = _tree(tmp_path, gone)
    with pytest.raises(SystemExit) as raised:
        mod._make_program_override(build_dir)
    said = str(raised.value)
    assert str(gone) in said and str(build_dir) in said
    assert "uv pip install ninja" in said
    assert "--reinstall-package bngsim" in said


def test_each_makefiles_generator_gets_its_own_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An NMake tree is not handed GNU make, though make is on PATH too."""
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    _tool(tmp_path, "make")
    nmake = _tool(tmp_path, "nmake")
    mingw = _tool(tmp_path, "mingw32-make")
    monkeypatch.setenv("PATH", str(nmake.parent))
    for generator, want in (("NMake Makefiles", nmake), ("MinGW Makefiles", mingw)):
        build_dir = _tree(tmp_path / generator.split()[0], tmp_path / "gone" / "x", generator)
        assert mod._make_program_override(build_dir) == str(want), generator


def test_a_gone_make_with_none_to_replace_it_does_not_advise_ninja(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installing ninja cannot help a Makefiles tree, so the message does not say to."""
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    build_dir = _tree(tmp_path, tmp_path / "gone" / "make", generator="Unix Makefiles")
    with pytest.raises(SystemExit) as raised:
        mod._make_program_override(build_dir)
    said = str(raised.value)
    assert "put make on PATH" in said
    assert "ninja" not in said


@pytest.mark.parametrize("generator", ["Xcode", "Visual Studio 17 2022"])
def test_a_generator_that_finds_its_own_tool_is_left_to_cmake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generator: str
) -> None:
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    build_dir = _tree(tmp_path, tmp_path / "gone" / "xcodebuild", generator=generator)
    assert mod._make_program_override(build_dir) is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-specific: the executable bit")
def test_a_tool_that_exists_but_cannot_run_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    live = _tool(tmp_path, "ninja")
    monkeypatch.setenv("PATH", str(live.parent))
    not_executable = tmp_path / "plain-file"
    not_executable.write_text("")
    for n, cached in enumerate((not_executable, tmp_path)):  # a file without +x, a directory
        build_dir = _tree(tmp_path / f"tree{n}", cached)
        assert mod._make_program_override(build_dir) == str(live), cached


def test_a_bare_name_is_looked_up_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``-DCMAKE_MAKE_PROGRAM=ninja`` caches the bare name, which cmake finds on
    PATH: kept where it is there, wherever the script is run from."""
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    live = _tool(tmp_path, "ninja")
    monkeypatch.setenv("PATH", str(live.parent))
    monkeypatch.chdir(tmp_path)
    build_dir = _tree(tmp_path / "t", Path("ninja"))
    assert mod._make_program_override(build_dir) is None


def test_a_relative_path_is_read_from_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    build_dir = _tree(tmp_path, Path("tools") / "ninja")
    (build_dir / "tools").mkdir()
    rel = build_dir / "tools" / "ninja"
    rel.write_text("#!/bin/sh\n")
    rel.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    assert mod._make_program_override(build_dir) is None


# ── the configure line ───────────────────────────────────────────────────────


def _configure(mod: types.ModuleType, **kwargs: object) -> list[str]:
    return mod._configure_cmd(
        REPO_ROOT,
        REPO_ROOT / "build" / "whatever",
        settings=mod._resolve_cmake_settings(REPO_ROOT, environ={}),
        pybind11_cmake_dir=None,
        sdkroot=None,
        macos_architectures=None,
        **kwargs,
    )


def test_the_configure_line_names_the_replacement() -> None:
    mod = _rebuild_editable()
    assert "-DCMAKE_MAKE_PROGRAM=/usr/local/bin/ninja" in _configure(
        mod, make_program="/usr/local/bin/ninja"
    )


def test_the_configure_line_leaves_a_live_tool_alone() -> None:
    mod = _rebuild_editable()
    assert not [a for a in _configure(mod) if a.startswith("-DCMAKE_MAKE_PROGRAM")]


def test_main_configures_with_the_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() itself passes it: run up to the configure, and read what it ran."""
    mod = _rebuild_editable()
    _no_tools(monkeypatch)
    live = _tool(tmp_path, "ninja")
    monkeypatch.setenv("PATH", str(live.parent))
    build_dir = _tree(tmp_path, tmp_path / "uv-build-env-gone" / "bin" / "ninja")

    class _Configured(Exception):
        pass

    ran: list[list[str]] = []

    def _run(cmd: list[str], **_: object) -> None:
        ran.append(cmd)
        raise _Configured

    monkeypatch.setattr(mod, "_load_build_info", lambda _src: {"build_dir": str(build_dir)})
    monkeypatch.setattr(mod, "_install_prefix", lambda: tmp_path / "site-packages" / "bngsim")
    monkeypatch.setattr(mod, "_pybind11_cmake_dir", lambda: None)
    monkeypatch.setattr(mod, "_cmake_env", lambda: None)
    monkeypatch.setattr(
        mod,
        "_load_build_provenance",
        lambda _src: types.SimpleNamespace(source_digest=lambda _s: "digest"),
    )
    monkeypatch.setattr(mod, "_run", _run)
    with pytest.raises(_Configured):
        mod.main()
    assert ran and ran[0][0] == "cmake"
    assert f"-DCMAKE_MAKE_PROGRAM={live}" in ran[0]
