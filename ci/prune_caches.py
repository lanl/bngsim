#!/usr/bin/env python3
"""Which of the repository's Actions caches will no run restore again?

GitHub gives a repository 10 GB of Actions cache and, past that, drops the
entries used least recently. ``hendrikmuhs/ccache-action`` saves a new entry on
every run, under its key and the time (``ccache-<key>-<time>``), and restores
only the newest one, so the older entries only take up room. A pull request's
entries can be read by that pull request alone, so they are of no use once it
closes; a branch's, once it is deleted. Together they kept the cache over the
limit, and a workflow that runs once a day (sanitizers.yml, forced-jit.yml)
found its entry of the day before gone and compiled everything again.

    gh api --paginate "repos/OWNER/REPO/actions/caches?per_page=100" \\
      -q '.actions_caches[]' > caches.jsonl
    gh api --paginate "repos/OWNER/REPO/pulls?state=open&per_page=100" -q '.[].number' > prs.txt
    gh api --paginate "repos/OWNER/REPO/branches?per_page=100" -q '.[].name' > branches.txt
    python3 ci/prune_caches.py caches.jsonl --open-prs prs.txt --branches branches.txt

It prints one line per entry to delete: its id, its size in bytes, why, its ref
and its key, separated by tabs. It deletes nothing; prune-caches.yml does.

An entry read or saved in the last ``--grace`` minutes is kept, so that a run
that chose it just before a newer one was saved can finish reading it. An entry
of any other kind (uv's, the downloads', the corpus) is removed only with its
ref.

Exit status: 0 when the lists were read, whatever it prints; 2 when one could
not be.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Collection, Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

#: ccache-action's key: the workflow's own, then the time of the save.
_CCACHE_KEY = re.compile(r"(?P<key>ccache-.+)-\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")
_PULL_REF = re.compile(r"refs/pull/(\d+)/")
_BRANCH_REF = "refs/heads/"


def _time(stamp: str) -> datetime:
    """GitHub's time, whose fraction of a second has up to nine digits."""
    whole = re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", stamp)
    if whole is None:
        raise ValueError(f"not a time: {stamp!r}")
    return datetime.fromisoformat(whole.group()).replace(tzinfo=timezone.utc)


def _gone(ref: str, open_prs: Collection[int], branches: Collection[str]) -> str | None:
    """Why no run can read *ref*'s entries any more, or None."""
    if (pull := _PULL_REF.match(ref)) is not None:
        return None if int(pull.group(1)) in open_prs else "pull request closed"
    if ref.startswith(_BRANCH_REF):
        return None if ref[len(_BRANCH_REF) :] in branches else "branch deleted"
    return None  # a tag


def prunable(
    caches: Iterable[dict],
    open_prs: Collection[int],
    branches: Collection[str],
    now: datetime,
    grace: timedelta,
) -> list[tuple[dict, str]]:
    """The entries to delete, each with the reason."""
    out: list[tuple[dict, str]] = []
    series: dict[tuple[str, str, str], list[dict]] = {}
    # By id: an entry used while the listing's pages are read moves to another
    # page and is listed twice, and its copy would look like an older entry.
    for cache in {c["id"]: c for c in caches}.values():
        if not (cache["key"] + cache["ref"]).isprintable():
            continue  # it would break the lines printed; no workflow here writes one
        if now - max(_time(cache["created_at"]), _time(cache["last_accessed_at"])) < grace:
            recent = True
        else:
            recent = False
            why = _gone(cache["ref"], open_prs, branches)
            if why is not None:
                out.append((cache, why))
                continue
        named = _CCACHE_KEY.fullmatch(cache["key"])
        if named is not None:
            # GitHub restores only an entry of the same version, which it makes
            # from the paths saved and the compression.
            group = (cache["ref"], named["key"], cache.get("version", ""))
            series.setdefault(group, []).append({**cache, "_recent": recent})
    for entries in series.values():
        entries.sort(key=lambda c: (_time(c["created_at"]), c["id"]))
        out += [(c, "a newer entry is restored") for c in entries[:-1] if not c["_recent"]]
    return out


def _lines(path: Path) -> list[str]:
    """Its lines, cut at a newline only: str.splitlines cuts at U+0085 too, which
    ``gh`` leaves as it is inside a JSON string, and any key may hold one."""
    return [x for x in path.read_text("utf-8").split("\n") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("caches", type=Path, help="one cache's JSON object a line")
    parser.add_argument("--open-prs", type=Path, required=True, help="one number a line")
    parser.add_argument("--branches", type=Path, required=True, help="one name a line")
    parser.add_argument("--grace", type=float, default=30.0, help="minutes (default: 30)")
    args = parser.parse_args(argv)
    try:
        caches = [json.loads(x) for x in _lines(args.caches)]
        open_prs = {int(x) for x in args.open_prs.read_text("utf-8").split()}
        branches = set(_lines(args.branches))
        if not branches:
            # A repository has a branch, so this is a listing that failed, and
            # every branch would look deleted.
            raise ValueError("no branches listed")
        found = prunable(
            caches,
            open_prs,
            branches,
            datetime.now(timezone.utc),
            timedelta(minutes=args.grace),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"prune_caches: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for cache, why in found:
        print(cache["id"], cache["size_in_bytes"], why, cache["ref"], cache["key"], sep="\t")
    return 0


if __name__ == "__main__":
    sys.exit(main())
