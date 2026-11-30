"""Where a command's wall clock goes, and the child processes that end with it
(issue #2016).

``bngsim --deadline`` bounds a whole command: loading the model, BNG2.pl's
network generation, a cold compile of the model's code, the run and a check's
reruns. When it runs out, the command reports which of those it was in and the
seconds spent in each, and stops the child processes it started (BNG2.pl, the
compiler) before it ends.

Nothing here is on unless the command turns it on with :func:`begin`, so a
library caller pays a flag test per phase. Phases nest: time is charged to the
innermost, so a compile inside a run is the compile's. Only the thread that
began counting marks phases; a worker thread's time is its caller's phase.

Once the command starts stopping its children, none may start (a pool thread
starting the next compile gets :class:`Stopping`), and the
scratch paths registered (a half-built library, BNG2.pl's working directory, a
file being written in place of ``--out``) are removed: the process ends with
``os._exit``, which runs no ``finally`` clause.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar

_lock = threading.RLock()
_active = [False]
#: The phases open, innermost last. The first is the command's own.
_stack: list[str] = []
#: Seconds charged to each phase, in the order each was first entered.
_spent: dict[str, float] = {}
#: When the innermost phase last started counting, and when counting began.
_since = [0.0]
_began = [0.0]
#: The stop of each child process running, by a key :func:`child` hands out.
_children: dict[int, Callable[[], None]] = {}
#: The scratch paths to remove when the command ends at its deadline.
_scratch: dict[int, Path] = {}
_keys = [0]
#: The thread that began counting: the only one that marks phases.
_owner = [0]
#: Set once the command is stopping its children: none may start after.
_stopping = [False]
#: The processes this one already had as children when counting began (a
#: shell's ``tee`` that ``exec`` handed it): not the command's to stop. ``None``
#: where nothing is counting, or they cannot be listed.
_inherited: list[set[int] | None] = [None]
#: What to do as the command ends at its deadline beyond removing scratch: the
#: cleanups an ``atexit`` handler would make, which ``os._exit`` skips.
_at_stop: list[Callable[[], None]] = []


def _charge(now: float) -> None:
    if _stack:
        _spent[_stack[-1]] = _spent.get(_stack[-1], 0.0) + now - _since[0]
    _since[0] = now


def begin(name: str) -> None:
    """Start counting, in phase *name*, from now."""
    with _lock:
        _active[0] = True
        _owner[0] = threading.get_ident()
        _stopping[0] = False
        _inherited[0] = _children_of(os.getpid())
        _stack[:] = [name]
        _spent.clear()
        _spent[name] = 0.0
        _since[0] = _began[0] = time.monotonic()


def end() -> None:
    """Stop counting."""
    with _lock:
        _active[0] = False
        _stopping[0] = False
        _inherited[0] = None
        _stack.clear()
        _spent.clear()


def switch(name: str) -> None:
    """Make *name* the command's own phase (the outermost) from now: a command
    that has loaded its model is running it."""
    with _lock:
        if not _active[0] or not _stack:
            return
        if len(_stack) == 1:
            _charge(time.monotonic())
            _spent.setdefault(name, 0.0)
        _stack[0] = name


@contextlib.contextmanager
def phase(name: str) -> Iterator[None]:
    """Charge the time inside to phase *name*."""
    if not _active[0] or threading.get_ident() != _owner[0]:
        yield
        return
    with _lock:
        _charge(time.monotonic())
        _stack.append(name)
        _spent.setdefault(name, 0.0)
    try:
        yield
    finally:
        with _lock:
            if _active[0] and _stack and _stack[-1] == name:
                _charge(time.monotonic())
                _stack.pop()


def elapsed() -> float | None:
    """Seconds since counting began, or ``None`` when nothing is counting."""
    with _lock:
        return time.monotonic() - _began[0] if _active[0] else None


def snapshot() -> tuple[str | None, dict[str, float]]:
    """The phase running now, and the seconds spent in each so far."""
    with _lock:
        if not _active[0]:
            return None, {}
        spent = dict(_spent)
        if _stack:
            spent[_stack[-1]] = spent.get(_stack[-1], 0.0) + time.monotonic() - _since[0]
        return (_stack[-1] if _stack else None), spent


class Stopping(RuntimeError):
    """The command is ending at its deadline: no child process may start."""


P = TypeVar("P")


@contextlib.contextmanager
def started(start: Callable[[], P], stop: Callable[[P], None]) -> Iterator[P]:
    """Start a child process with *start* and register *stop* for it, which ends
    it and every process it started, for as long as the block runs:
    :func:`stop_children` calls it.

    Starting and registering are one step under the registry's lock, so a
    child either is started before the command begins to stop, and is stopped
    with the rest, or is not started at all (:class:`Stopping`): a pool thread
    cannot start one in between that nothing stops."""
    with _lock:
        if _stopping[0]:
            raise Stopping("the command is ending at its --deadline")
        proc = start()
        _keys[0] += 1
        key = _keys[0]
        _children[key] = lambda: stop(proc)
    try:
        yield proc
    finally:
        with _lock:
            _children.pop(key, None)


@contextlib.contextmanager
def scratch(path: str | os.PathLike[str]) -> Iterator[None]:
    """Register *path*, a file or directory the caller removes when it is done,
    for :func:`stop_children` to remove if the command ends first."""
    with _lock:
        _keys[0] += 1
        key = _keys[0]
        _scratch[key] = Path(path)
    try:
        yield
    finally:
        with _lock:
            _scratch.pop(key, None)


def at_stop(cleanup: Callable[[], None]) -> None:
    """Run *cleanup* when the command ends at its deadline, as ``atexit`` would
    at a normal exit."""
    with _lock:
        _at_stop.append(cleanup)


def stop_children() -> None:
    """End every child process registered, and any registered after this, and
    remove the scratch paths registered: the command ends at its deadline.
    Where a command is counting, also kill what remains of the processes it
    started that no caller registered (AMICI's build), and nothing it
    inherited. Nothing here raises: the command must still end."""
    with _lock:
        _stopping[0] = True
        stops = list(_children.values())
        _children.clear()
        inherited = _inherited[0]
        paths = list(_scratch.values())
        _scratch.clear()
        cleanups = list(_at_stop)
    # Listed before the stops run: a stop that kills a parent (a compile's
    # supervisor) leaves a child the listing could no longer reach.
    started = _started_since(inherited)
    for stop in stops:
        with contextlib.suppress(Exception):
            stop()
    for pid in [*started, *_started_since(inherited)]:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    for path in paths:
        with contextlib.suppress(Exception):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()
    for cleanup in cleanups:
        with contextlib.suppress(Exception):
            cleanup()


def _children_of(pid: int) -> set[int] | None:
    """The processes whose parent is *pid*, or ``None`` where they cannot be
    listed (not POSIX, no ``pgrep``)."""
    if os.name != "posix" or shutil.which("pgrep") is None:
        return None
    try:
        out = subprocess.run(
            ["pgrep", "-P", str(pid)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return {int(word) for word in out.split()}


def _started_since(inherited: set[int] | None) -> list[int]:
    """This process's descendants, but for the children it had when counting
    began and theirs; empty where those were not listed."""
    if inherited is None:
        return []
    found: list[int] = []
    todo = [os.getpid()]
    while todo:
        parent = todo.pop()
        children = _children_of(parent)
        if children is None:
            break
        for pid in sorted(children):
            if parent == os.getpid() and pid in inherited:
                continue
            if pid not in found:
                found.append(pid)
                todo.append(pid)
    return found


def kill_group(proc: subprocess.Popen) -> None:
    """Kill ``proc`` and every process it spawned (GH #166). ``proc`` runs in a
    session (POSIX) or process group (Windows) of its own, so its whole tree can
    be torn down: ``subprocess``'s own kill signals the immediate child only."""
    if os.name == "posix":
        # already gone, or reaped between getpgid and killpg
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    else:
        # CREATE_NEW_PROCESS_GROUP only governs Ctrl-C/Ctrl-Break delivery, not
        # tree teardown: taskkill /T reaps the children.
        with contextlib.suppress(FileNotFoundError, OSError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()  # belt-and-suspenders for the direct child
