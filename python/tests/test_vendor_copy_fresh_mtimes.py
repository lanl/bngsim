"""A vendor refresh writes its files with the current time, so a build sees them.

`vendor_rulemonkey.py` and `vendor_nfsim.py` export the upstream tree with
``git archive``, which stamps every file with the commit's time, and their
``copy_tree`` copied it with ``shutil.copy2``, which keeps that stamp. When the
commit was older than the last build, an incremental build took the new sources
for unchanged and kept the old code compiled, with no warning; bngsim's stale-core
guard compares the same timestamps, so it did not notice either. Vendoring
RuleMonkey 3.14.2 (commit time 04:41) over a build made at 04:50 left RuleMonkey
3.14.1 running.

Oracle: every file ``copy_tree`` writes has a modification time no earlier than
the call, whatever the source's, and the same bytes and mode.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import sys
import time
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

pytestmark = pytest.mark.skipif(
    not (SCRIPTS_DIR / "vendor_rulemonkey.py").exists(),
    reason="scripts/ is not in this checkout (installed package)",
)

OLD = 946684800  # 2000-01-01T00:00:00Z


def _scripts_with_copy_tree() -> list[Path]:
    return sorted(
        path
        for path in SCRIPTS_DIR.glob("vendor_*.py")
        if "def copy_tree" in path.read_text(encoding="utf-8")
    )


def _load(path: Path) -> types.ModuleType:
    """Import a scripts/ module by path; scripts/ is not a package."""
    name = f"_{path.stem}_copy_tree_under_test"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_both_exporting_scripts_are_found():
    assert {p.name for p in _scripts_with_copy_tree()} >= {
        "vendor_rulemonkey.py",
        "vendor_nfsim.py",
    }


@pytest.mark.parametrize("script", _scripts_with_copy_tree(), ids=lambda p: p.name)
def test_copied_files_are_stamped_now(script: Path, tmp_path: Path):
    source = tmp_path / "src"
    (source / "cpp").mkdir(parents=True)
    files = {
        source / "CMakeLists.txt": b"project(X)\n",
        source / "cpp" / "engine.cpp": b"int f() { return 1; }\n",
    }
    for path, data in files.items():
        path.write_bytes(data)
        os.chmod(path, 0o644)
        os.utime(path, (OLD, OLD))
    tool = source / "cpp" / "run.sh"
    tool.write_bytes(b"#!/bin/sh\n")
    os.chmod(tool, 0o755)
    os.utime(tool, (OLD, OLD))
    files[tool] = b"#!/bin/sh\n"

    destination = tmp_path / "dst"
    destination.mkdir()
    (destination / "stale.txt").write_text("left from the last refresh")

    before = time.time() - 1.0
    _load(script).copy_tree(source, destination)

    assert not (destination / "stale.txt").exists()
    for path, data in files.items():
        copied = destination / path.relative_to(source)
        assert copied.read_bytes() == data
        assert stat.S_IMODE(copied.stat().st_mode) == stat.S_IMODE(path.stat().st_mode)
        assert copied.stat().st_mtime >= before, (
            f"{copied.relative_to(destination)} kept the source's time "
            f"{copied.stat().st_mtime:.0f}"
        )
