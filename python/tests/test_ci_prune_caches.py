"""``ci/prune_caches.py``: which Actions caches no run will restore again.

Past 10 GB GitHub drops the entry used least recently, so entries nothing reads
pushed out the ones the nightly workflows read once a day. A wrong "delete"
makes a run compile from nothing; a wrong "keep" fills the 10 GB again.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ci_workflow import strip_comments  # noqa: E402
from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "ci" / "prune_caches.py"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

if not SCRIPT.is_file():  # an installed wheel carries no ci/ directory
    pytest.skip("ci/prune_caches.py lives in the source root", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("bngsim_ci_prune_caches", SCRIPT)
assert _spec and _spec.loader
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

NOW = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
MAIN = "refs/heads/main"


def _stamp(hours_ago: float) -> str:
    # Nine digits after the point, as GitHub writes them.
    return (NOW - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")


def _cache(key: str, hours_ago: float, *, ref: str = MAIN, read: float | None = None, **more):
    saved = _stamp(hours_ago)
    if key.startswith("ccache-"):
        key = f"{key}-{saved[:19]}.123Z"
    return {"id": hash((key, ref)) % 10**9, "key": key, "ref": ref, "version": "v1",
            "size_in_bytes": 440_000_000, "created_at": saved,
            "last_accessed_at": _stamp(hours_ago if read is None else read), **more}  # fmt: skip


def _pruned(*caches, open_prs=(), branches=("main",)) -> dict[str, str]:
    found = pc.prunable(caches, set(open_prs), set(branches), NOW, timedelta(minutes=30))
    return {cache["key"]: why for cache, why in found}


def test_only_the_newest_entry_of_a_key_is_kept():
    old, older, new = (_cache("ccache-mir-ubuntu-build", h) for h in (24, 48, 2))
    assert _pruned(old, new, older) == dict.fromkeys(
        (old["key"], older["key"]), "a newer entry is restored"
    )


def test_a_nightlys_only_entry_is_kept_however_old():
    assert _pruned(_cache("ccache-sanitizers-python-build", 100), _cache("ccache-mir-x", 1)) == {}


def test_entries_of_another_key_ref_or_version_are_not_newer_ones():
    """``ccache-mir-x`` is a prefix of ``ccache-mir-x86``. A pull request's
    entry is no other ref's, and GitHub restores one of the same version only."""
    caches = [
        _cache("ccache-mir-x", 24),
        _cache("ccache-mir-x86", 2),
        _cache("ccache-mir-x", 2, ref="refs/pull/7/merge"),
        _cache("ccache-mir-x", 1, version="v2"),
    ]
    assert _pruned(*caches, open_prs=[7]) == {}


def test_an_entry_listed_twice_is_one_entry():
    """One used between two pages of the listing is on both."""
    only = _cache("ccache-sanitizers-cpp-build", 20)
    assert _pruned(only, dict(only)) == {}


def test_a_key_that_would_break_the_line_is_left_alone():
    """A fork's pull request chooses its keys, and the line after a newline in
    one would name another entry to delete."""
    forged = _cache("x\n12345\t1\twhy\tref\tkey", 5, ref="refs/pull/7/merge")
    assert _pruned(forged) == {}


def test_an_entry_in_use_is_kept():
    """A run that chose an entry before a newer one was saved is reading it."""
    old = _cache("ccache-mir-x", 24, read=0.2)
    assert _pruned(old, _cache("ccache-mir-x", 0.1)) == {}
    old["last_accessed_at"] = _stamp(0.6)
    assert list(_pruned(old, _cache("ccache-mir-x", 0.1))) == [old["key"]]


def test_a_closed_pull_requests_entries_go_and_an_open_ones_stay():
    kinds = ["ccache-mir-x", "setup-uv-1", "corpus-v5"]
    closed = [_cache(k, 5, ref="refs/pull/7/merge") for k in kinds]
    opened = [_cache(k, 6, ref="refs/pull/8/merge") for k in kinds]
    assert _pruned(*closed, *opened, open_prs=[8]) == {
        c["key"]: "pull request closed" for c in closed
    }


def test_a_deleted_branchs_entries_go():
    gone = _cache("setup-uv-1", 5, ref="refs/heads/fix/x")
    kept = [_cache("setup-uv-2", 5, ref="refs/heads/fix/y"), _cache("a", 5, ref="refs/tags/v1")]
    assert _pruned(gone, *kept, branches=["main", "fix/y"]) == {gone["key"]: "branch deleted"}


def test_an_entry_of_another_kind_is_kept_on_a_live_branch():
    assert _pruned(_cache("setup-uv-1", 500), _cache("setup-uv-1", 1, version="v2")) == {}


@pytest.fixture
def lists(tmp_path):
    stamp = "2020-01-0{}T00:00:00.000000Z"
    rows = [
        {
            "id": i,
            "key": f"ccache-k-{stamp.format(i)}",
            "ref": MAIN,
            "version": "v",
            "size_in_bytes": 10 * i,
            "created_at": stamp.format(i),
            "last_accessed_at": stamp.format(i),
        }  # fmt: skip
        for i in (1, 2)
    ]
    (tmp_path / "c").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "p").write_text("")
    (tmp_path / "b").write_text("main\n")
    return tmp_path


def _main(d: Path) -> int:
    return pc.main([str(d / "c"), "--open-prs", str(d / "p"), "--branches", str(d / "b")])


def test_the_command_prints_a_line_for_each(lists, capsys):
    assert _main(lists) == 0
    key = "ccache-k-2020-01-01T00:00:00.000000Z"
    assert capsys.readouterr().out == f"1\t10\ta newer entry is restored\t{MAIN}\t{key}\n"


def test_an_odd_character_in_a_key_does_not_stop_the_rest(lists, capsys):
    """U+0085 ends a line for str.splitlines, and ``gh`` prints it unescaped."""
    odd = {**json.loads((lists / "c").read_text().splitlines()[0]), "id": 9, "key": "a\x85b"}
    with (lists / "c").open("a", encoding="utf-8") as out:
        out.write(json.dumps(odd, ensure_ascii=False) + "\n")
    assert _main(lists) == 0
    assert [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()] == ["1"]


@pytest.mark.parametrize("name, text", [("b", ""), ("p", "not a number"), ("c", "{}\n")])
def test_a_list_that_cannot_be_read_deletes_nothing(lists, capsys, name, text):
    """With no branch listed, every branch's entries would look abandoned."""
    (lists / name).write_text(text)
    assert _main(lists) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_the_workflow_runs_after_every_workflow_that_saves_a_ccache_entry():
    text = strip_comments((WORKFLOWS / "prune-caches.yml").read_text(encoding="utf-8"))
    match = re.search(r"workflows: \[([^\]]*)\]", text)
    assert match
    after = {name.strip() for name in match.group(1).split(",")}
    savers = set()
    for path in WORKFLOWS.glob("*.yml"):
        body = strip_comments(path.read_text(encoding="utf-8"))
        if "hendrikmuhs/ccache-action@" in body:
            name = re.search(r"^name: (.+)$", body, re.M)
            assert name, path
            savers.add(name.group(1).strip())
    assert after == savers


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="POSIX-specific: the workflow's steps run under bash",
)
@pytest.mark.parametrize(
    ("answer", "code"),
    [("", 0), ("gh: Not Found (HTTP 404)", 0), ("gh: Forbidden (HTTP 403)", 1)],
    ids=["deleted", "already-gone", "refused"],
)
@pytest.mark.parametrize("broken", ["", "pulls", "branches", "caches"])
def test_the_workflows_own_shell(lists, answer, code, broken):
    """With a ``gh`` that answers from the lists and writes down what it deletes.
    A listing that fails deletes nothing, and one entry that cannot be deleted
    does not keep the rest."""
    text = (WORKFLOWS / "prune-caches.yml").read_text(encoding="utf-8")
    script = textwrap.dedent(text.split("        run: |\n", 1)[1])
    rows = [json.loads(line) for line in (lists / "c").read_text().splitlines()]
    gone = {**rows[0], "id": 7, "key": "setup-uv-1", "ref": "refs/pull/9/merge"}
    (lists / "c").write_text("".join(json.dumps(r) + "\n" for r in [*rows, gone]))
    (lists / "ci").mkdir()
    shutil.copy(SCRIPT, lists / "ci")
    gh = lists / "gh"
    gh.write_text(
        "#!/bin/sh\ncase $* in\n"
        '  *DELETE*) echo "$4" >> deleted; echo "$ANSWER"; [ -z "$ANSWER" ];;\n'
        '  *pulls*) cat p; [ -z "$BROKEN" ] || [ $BROKEN != pulls ];;\n'
        '  *branches*) cat b; [ -z "$BROKEN" ] || [ $BROKEN != branches ];;\n'
        '  *caches*) cat c; [ -z "$BROKEN" ] || [ $BROKEN != caches ];;\n'
        "esac\n"
    )
    gh.chmod(0o755)
    env = {
        "PATH": f"{lists}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "o/r",
        "BROKEN": broken,
        "ANSWER": answer,
    }
    done = subprocess.run(["bash", "-c", script], cwd=lists, env=env, capture_output=True)
    deleted = lists / "deleted"
    if broken:
        assert done.returncode != 0 and not deleted.exists()
        return
    assert done.returncode == code, done.stderr
    want = ["repos/o/r/actions/caches/7", "repos/o/r/actions/caches/1"]
    assert sorted(deleted.read_text().split()) == sorted(want)
