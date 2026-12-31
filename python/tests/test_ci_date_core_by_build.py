"""``ci/date_core_by_build.sh``: the core a CI job has just built gets that date.

uv installs a build whose bytes it already has in its cache as the copy it
kept, with that copy's date, and the stale-binary guard then refuses the suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ci_workflow import WORKFLOWS, strip_comments  # noqa: E402
from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "ci" / "date_core_by_build.sh"

if not SCRIPT.is_file():  # an installed wheel carries no ci/ directory
    pytest.skip("ci/date_core_by_build.sh lives in the source root", allow_module_level=True)

OLD = 1_000_000_000.0


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            f"GIT_{who}_{what}": "t@example.org"
            for who in ("AUTHOR", "COMMITTER")
            for what in ("NAME", "EMAIL")
        }
    )
    return env


def _dated(tmp_path, stamp):
    """Run the script beside a core that carries ``stamp`` (``None``: HEAD's
    own), and give whether it was dated now, and what the script printed."""

    def git(*args):
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path,
            env=_env(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--no-verify", "--allow-empty", "-m", "m")
    stamp = stamp or git("rev-parse", "--short=12", "HEAD")
    core = tmp_path / ".venv/lib/python3.12/site-packages/bngsim/_bngsim_core.cpython-312-x.so"
    core.parent.mkdir(parents=True)
    core.write_bytes(b"\x00\xff\xfe" + stamp.encode() + b"\x00")
    os.utime(core, (OLD, OLD))
    done = subprocess.run(
        ["bash", str(SCRIPT)], cwd=tmp_path, env=_env(), capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return core.stat().st_mtime > OLD, done.stdout


@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX-specific: ci/date_core_by_build.sh runs under bash"
)
def test_only_a_core_of_this_commit_is_dated(tmp_path):
    (tmp_path / "same").mkdir()
    (tmp_path / "other").mkdir()
    assert _dated(tmp_path / "same", None)[0]
    dated, said = _dated(tmp_path / "other", "0123456789ab")
    assert not dated
    assert "::warning::" in said


@pytest.mark.parametrize("name", ["python-tests", "forced-jit", "sanitizers", "golden-verify"])
def test_each_suite_job_dates_its_core_after_the_build(name):
    text = strip_comments((WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8"))
    assert text.rindex("uv sync --extra") < text.index("bash ci/date_core_by_build.sh")
