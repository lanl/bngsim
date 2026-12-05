"""pytest plugin for the tolerance table's measurement build (see knobs.py).

Each worker records, per test, which constants the test read: the core's
``bngsim_tune_hits`` counters, read through ctypes, plus the counter files of
any process the test started. The controller (or the only process, without
xdist) records each test's outcome.

    BNGSIM_TUNE_OUT       directory for the records (required)
    BNGSIM_TUNE_ONLY      a file of node ids: every other collected test is deselected
    BNGSIM_TUNE_TIMEOUTS  a JSON file {nodeid: seconds}: each test's timeout

Load it with ``-p tunehits`` and this directory on ``PYTHONPATH``; moves.py
does both. On a build that knobs.py did not make, it records outcomes only.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import time
from pathlib import Path

import pytest

N = 512  # as knobs.py's build
OUT = Path(os.environ["BNGSIM_TUNE_OUT"])
_hits = None
_rec = None
_childdir: Path | None = None
_outcomes: dict[str, dict] = {}
_is_worker = False
_config = None


def _counters():
    import bngsim._bngsim_core as core

    try:
        return (ctypes.c_ulonglong * N).in_dll(ctypes.CDLL(core.__file__), "bngsim_tune_hits")
    except ValueError:  # a plain build
        return None


def _xdist_active(config) -> bool:
    try:
        return bool(config.getoption("numprocesses"))
    except (ValueError, AttributeError):
        return False


def pytest_configure(config):
    global _config, _hits, _rec, _childdir, _is_worker
    _config = config
    _is_worker = hasattr(config, "workerinput")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("PYTEST_XDIST_WORKER", "main")
    _hits = _counters()
    if _hits is None:
        return
    _childdir = OUT / f"children-{tag}-{os.getpid()}"
    _childdir.mkdir(exist_ok=True)
    os.environ["BNGSIM_TUNE_CHILD_DIR"] = str(_childdir)
    if _is_worker or not _xdist_active(config):
        _rec = open(OUT / f"hits-{tag}-{os.getpid()}.jsonl", "a", buffering=1)  # noqa: SIM115


def pytest_collection_modifyitems(config, items):
    only = os.environ.get("BNGSIM_TUNE_ONLY")
    if only:
        keep = set(Path(only).read_text().split("\n"))
        dropped = [i for i in items if i.nodeid not in keep]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
        items[:] = [i for i in items if i.nodeid in keep]
    tfile = os.environ.get("BNGSIM_TUNE_TIMEOUTS")
    if tfile:
        limits = json.loads(Path(tfile).read_text())
        for item in items:
            item.add_marker(pytest.mark.timeout(limits.get(item.nodeid, 600.0), method="thread"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if _rec is None:
        yield
        return
    for i in range(N):
        if _hits[i]:
            _hits[i] = 0
    t0 = time.time()
    yield
    hits = {i: int(_hits[i]) for i in range(N) if _hits[i]}
    for f in _childdir.glob("child-*.bin"):
        try:
            raw = f.read_bytes()
        except OSError:
            continue
        counts = (ctypes.c_ulonglong * N).from_buffer_copy(raw[4096 : 4096 + N * 8])
        for i in range(N):
            if counts[i]:
                hits[i] = hits.get(i, 0) + int(counts[i])
        with contextlib.suppress(OSError):
            f.unlink()
    _rec.write(json.dumps({"id": item.nodeid, "hits": hits, "dur": time.time() - t0}) + "\n")


def pytest_runtest_logreport(report):
    if _is_worker:
        return
    o = _outcomes.setdefault(report.nodeid, {"outcome": None, "msg": ""})
    xf = hasattr(report, "wasxfail")
    if report.when == "setup":
        if report.failed:
            o["outcome"] = "error"
        elif report.skipped:
            o["outcome"] = "xfailed" if xf else "skipped"
    elif report.when == "call":
        if report.failed:
            o["outcome"] = "failed"
        elif report.skipped:
            o["outcome"] = "xfailed" if xf else "skipped"
        else:
            o["outcome"] = "xpassed" if xf else "passed"
    elif report.when == "teardown" and report.failed and o["outcome"] in (None, "passed"):
        o["outcome"] = "error"
    elif report.when not in ("setup", "call", "teardown") and report.failed:
        # xdist's report for a test whose worker died. xdist does not count it
        # toward --maxfail, so a value that crashes every test would run them all.
        o["outcome"] = "crashed"
        ds = _config.pluginmanager.getplugin("dsession") if _config is not None else None
        if ds is not None and hasattr(ds, "_handlefailures"):
            ds._handlefailures(report)
    if report.failed and not o["msg"]:
        rc = getattr(report.longrepr, "reprcrash", None)
        o["msg"] = (rc.message if rc is not None else str(report.longrepr)[-400:])[:400]
    if report.when == "teardown" or o["outcome"] in ("error", "crashed"):
        # Each test as it ends: a run killed at its wall-clock cap, or whose
        # controller dies, keeps the outcomes it had.
        with open(OUT / f"stream-{os.getpid()}.jsonl", "a") as f:
            f.write(json.dumps({"id": report.nodeid, **o}) + "\n")


def pytest_sessionfinish(session, exitstatus):
    if _is_worker:
        return
    tag = os.environ.get("PYTEST_XDIST_WORKER", "main")
    with open(OUT / f"outcomes-{tag}-{os.getpid()}.json", "w") as f:
        json.dump(_outcomes, f)
