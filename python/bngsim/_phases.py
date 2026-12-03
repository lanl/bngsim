"""Where a command's wall clock goes, and the child processes that end with it
(issue #2016).

``bngsim --deadline`` bounds a whole command: loading the model, BNG2.pl's
network generation, a cold compile of the model's code, the run and a check's
reruns. When it runs out, the command reports which of those it was in and the
seconds spent in each, and stops the child processes it started (BNG2.pl, the
compiler) before it ends.

Nothing here is on unless the command turns it on with :func:`begin`, so a
library caller pays a flag test per phase, per child process it starts and per
scratch path, and takes no lock but once, where BNGL's session folder is made.
Phases nest: time is charged to the innermost, so a compile inside a run is
the compile's. Only the thread that
began counting marks phases; a worker thread's time is its caller's phase.

Once the command starts stopping its children, none may start and no scratch
may be made (a pool thread starting the next compile gets :class:`Stopping`),
and the scratch paths registered (a half-built library, BNG2.pl's working
directory, the temporary file ``--out`` is written to first) are removed: the
process ends with ``os._exit``, which runs no ``finally`` clause. A forked
child starts with nothing counting and a lock of its own.
"""

from __future__ import annotations

import contextlib
import functools
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar, cast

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
#: The files the command has written whole under its deadline (``--out``), so
#: a deadline that fires as the last is written can say it was.
_written: list[str] = []


def _charge(now: float) -> None:
    if _stack:
        _spent[_stack[-1]] = _spent.get(_stack[-1], 0.0) + now - _since[0]
    _since[0] = now


def begin(name: str, at: float | None = None, within: float | None = None) -> None:
    """Start counting, in phase *name*, from *at* (a ``time.monotonic()``
    reading; default now), and guard every process ``subprocess`` starts.
    *within*, the seconds the command has from *at*, bounds the listing of
    the processes it inherits: a ``ps`` that hangs must not keep a short
    deadline from being armed (it then lists nothing, and the sweep is off)."""
    start = time.monotonic() if at is None else at
    listing = _LIST_WAIT
    if within is not None:
        listing = max(min(listing, start + within - time.monotonic()), _LIST_FLOOR)
    with _pause_lock:
        _sealed[0] = False
        _paused.clear()
    with _lock:
        _active[0] = True
        _owner[0] = threading.get_ident()
        _stopping[0] = False
        _written.clear()
        _guard_spawns()
        _start_inherited(listing)
        _stack[:] = [name]
        _spent.clear()
        _spent[name] = 0.0
        _since[0] = _began[0] = start


def end() -> None:
    """Stop counting."""
    with _lock:
        _active[0] = False
        _stopping[0] = False
        _inherited[0] = None
        _stack.clear()
        _spent.clear()
        _unguard_spawns()


#: ``subprocess.Popen._execute_child`` as it was before :func:`begin` guarded it.
_real_execute: list[Any] = [None]
#: Set on a thread that stops the command (the sweep's ps, Windows' taskkill),
#: whose processes must start though the command is stopping.
_sweeping = threading.local()


@contextlib.contextmanager
def _unguarded() -> Iterator[None]:
    """Let this thread start processes though the command is stopping."""
    _sweeping.on = True
    try:
        yield
    finally:
        _sweeping.on = False


def _guard_spawns() -> None:
    """While a command counts, every process ``subprocess`` starts (registered
    or not: a check that runs a tool, a build no caller registers) is started
    under the registry's lock, and none once the command is stopping. So the
    sweep, which lists after the stop has begun, finds every process the
    command started: none can begin between its listing and the end."""
    if _real_execute[0] is not None:
        return
    real = subprocess.Popen._execute_child  # type: ignore[attr-defined]
    _real_execute[0] = real

    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not _active[0] or getattr(_sweeping, "on", False):
            return real(self, *args, **kwargs)
        with _lock:
            if _stopping[0]:
                raise Stopping("the command is ending at its --deadline")
            return real(self, *args, **kwargs)

    subprocess.Popen._execute_child = guarded  # type: ignore[attr-defined]


def _unguard_spawns() -> None:
    real = _real_execute[0]
    if real is not None:
        subprocess.Popen._execute_child = real  # type: ignore[attr-defined]
        _real_execute[0] = None


def switch(name: str) -> None:
    """Make *name* the command's own phase (the outermost) from now: a command
    that has loaded its model is running it."""
    if not _active[0]:
        return  # no lock where nothing is counting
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
    if not _active[0]:
        return None
    with _lock:
        return time.monotonic() - _began[0] if _active[0] else None


def marked(name: str) -> Callable[[F], F]:
    """A decorator: charge the time inside the function to phase *name*."""

    def mark(fn: F) -> F:
        @functools.wraps(fn)
        def inside(*args: Any, **kwargs: Any) -> Any:
            with phase(name):
                return fn(*args, **kwargs)

        return cast(F, inside)

    return mark


def halt() -> tuple[str | None, dict[str, float], float, list[str]]:
    """Begin stopping, so no child starts, no scratch is made and no file is
    written from now; and say, as of that instant, the phase running, the
    seconds spent in each, the seconds since counting began and the files
    written whole. Waits in full for a file being put in place to be whole;
    for anything else under the lock (a folder or a process being made) no
    longer than :data:`_HALT_WAIT`, since a stalled file system must not hold
    the report, and past it the instant is read without the lock."""
    held = _lock.acquire(timeout=_HALT_WAIT)
    if not held and _putting[0]:
        # A file being put in place: the deadline waits for it to be whole,
        # as the docs say, however long it takes.
        held = _lock.acquire()
    try:
        _stopping[0] = True
        now = time.monotonic()
        spent = dict(_spent)
        stack = list(_stack)
        if stack:
            spent[stack[-1]] = spent.get(stack[-1], 0.0) + now - _since[0]
        return (stack[-1] if stack else None), spent, now - _began[0], list(_written)
    finally:
        if held:
            _lock.release()


#: Seconds the deadline waits for the registry's lock where a folder or a
#: process is being made under it: a stalled file system must not hold the
#: report. A file being put in place is waited for in full.
_HALT_WAIT = 1.0
#: Set while a file is being put in place under the lock.
_putting = [False]


def snapshot() -> tuple[str | None, dict[str, float]]:
    """The phase running now, and the seconds spent in each so far."""
    with _lock:
        if not _active[0]:
            return None, {}
        spent = dict(_spent)
        if _stack:
            spent[_stack[-1]] = spent.get(_stack[-1], 0.0) + time.monotonic() - _since[0]
        return (_stack[-1] if _stack else None), spent


class Stopping(BaseException):
    """The command is ending at its deadline: no child process may start, and
    no scratch be made. A ``BaseException``, so code that recovers from an
    ``Exception`` (a failed compile falling back to the interpreter) does not
    carry on as if it were one."""


P = TypeVar("P")
F = TypeVar("F", bound=Callable[..., Any])


@contextlib.contextmanager
def started(start: Callable[[], P], stop: Callable[[P], None]) -> Iterator[P]:
    """Start a child process with *start* and register *stop* for it, which ends
    it and every process it started, for as long as the block runs:
    :func:`stop_children` calls it.

    Starting and registering are one step under the registry's lock, so a
    child either is started before the command begins to stop, and is stopped
    with the rest, or is not started at all (:class:`Stopping`): a pool thread
    cannot start one in between that nothing stops. Where nothing is
    counting (no --deadline), it starts the child and nothing else."""
    if not _active[0]:
        yield start()
        return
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
    for :func:`stop_children` to remove if the command ends first. Where nothing
    is counting it does nothing."""
    if not _active[0]:
        yield
        return
    with _lock:
        if _stopping[0]:
            raise Stopping("the command is ending at its --deadline")
        _keys[0] += 1
        key = _keys[0]
        _scratch[key] = Path(path)
    try:
        yield
    finally:
        with _lock:
            _scratch.pop(key, None)


def wrote(path: str) -> None:
    """Note that the command wrote *path* whole."""
    with _lock:
        _written.append(os.path.abspath(path))


def written() -> list[str]:
    """The files the command has written whole under its deadline."""
    with _lock:
        return list(_written)


def refuse_if_stopping() -> None:
    """Raise :class:`Stopping` where the command is stopping at its deadline."""
    if _active[0] and _stopping[0]:
        raise Stopping("the command is ending at its --deadline")


def stopping() -> bool:
    """Whether the command has begun to stop at its deadline."""
    return _stopping[0]


def counting() -> bool:
    """Whether a command is counting its phases: a --deadline is running."""
    return _active[0]


@contextlib.contextmanager
def made(make: Callable[[], str]) -> Iterator[str]:
    """Make a scratch path with *make* (``tempfile.mkdtemp``, say) and register
    it, as one step under the registry's lock, so a path is either made before
    the command begins to stop and removed with the rest, or not made at all.
    The caller removes it when done. Where nothing is counting, it only makes
    it."""
    if not _active[0]:
        yield make()
        return
    with _lock:
        if _stopping[0]:
            raise Stopping("the command is ending at its --deadline")
        path = make()
        _keys[0] += 1
        key = _keys[0]
        _scratch[key] = Path(path)
    try:
        yield path
    finally:
        with _lock:
            _scratch.pop(key, None)


@contextlib.contextmanager
def scratch_file(beside: str) -> Iterator[str]:
    """A path to write a temporary file at, ending in the suffix of *beside*
    (the file it stands in for), in a new folder of its own beside the file
    *beside* names through a link, or in the temporary folder where that one
    cannot take it. The folder is registered as scratch: removed when the block
    ends, or with the children if the command ends first; a writer that opens
    the file after that finds no folder to make it in. Made under the
    registry's lock, so none is made once stopping."""
    import tempfile

    real = os.path.realpath(beside)
    # The format is the name's, not the target's, and read as the writers read
    # it (Path.suffix: "..npz" is ".npz", where os.path.splitext finds none).
    suffix = Path(beside).suffix
    with _lock:
        if _stopping[0]:
            raise Stopping("the command is ending at its --deadline")
        try:
            folder = tempfile.mkdtemp(prefix=".bngsim-out-", dir=os.path.dirname(real) or ".")
        except OSError:
            folder = tempfile.mkdtemp(prefix="bngsim-out-")
        _keys[0] += 1
        key = _keys[0]
        _scratch[key] = Path(folder)
    try:
        yield os.path.join(folder, "out" + suffix)
    finally:
        # Removed, then let go of: a deadline that fires in between still has
        # it to remove, where the other order left it (round 12).
        shutil.rmtree(folder, ignore_errors=True)
        with _lock:
            _scratch.pop(key, None)


@contextlib.contextmanager
def unless_stopping() -> Iterator[None]:
    """Hold the registry's lock for the block, so a deadline that fires waits
    for it to end, however long (it is a file being put in place); and raise
    :class:`Stopping` instead once it has fired."""
    with _lock:
        if _stopping[0]:
            raise Stopping("the command is ending at its --deadline")
        _putting[0] = True
        try:
            yield
        finally:
            _putting[0] = False


def at_stop(cleanup: Callable[[], None]) -> None:
    """Run *cleanup* when the command ends at its deadline, as ``atexit`` would
    at a normal exit."""
    with _lock:
        _at_stop.append(cleanup)


def made_for_the_process(make: Callable[[], str]) -> str:
    """Make a folder that lasts as long as the process (removed at exit by
    ``atexit``) with *make*, and register its removal for a deadline, as one
    step under the registry's lock: none is made once the command is
    stopping, where a stop that had begun would not see it."""
    with _lock:
        if _active[0] and _stopping[0]:
            raise Stopping("the command is ending at its --deadline")
        path = make()
        _at_stop.append(functools.partial(shutil.rmtree, path, True))
        return path


def stop_children() -> None:
    """End every child process registered, and remove the scratch paths
    registered: the command ends at its deadline. After this none may start.
    Where a command is counting, also kill what remains of the processes it
    started that no caller registered (AMICI's build), and nothing it
    inherited. Nothing here raises: the command must still end.

    The registry's lock is waited for no longer than :data:`_HALT_WAIT`, as
    :func:`halt` waits: a call stalled under it (a folder or a process being
    made in a stalled file system) must not keep every stop and removal from
    running until the end gives up on them. Past the wait the registries are
    read without it, and what the stalled call registers once it lets go is
    stopped and removed after, if it lets go within another such wait."""
    held = _lock.acquire(timeout=_HALT_WAIT)
    try:
        _stopping[0] = True
        stops, paths = _take_registered()
        inherited = _inherited[0]
        # atexit's work, which os._exit skips, only where a deadline ends the
        # command: a plain --timeout leaves it as main does.
        cleanups = list(_at_stop) if _active[0] else []
    finally:
        if held:
            _lock.release()
    # The sweep first, while every process the command started is still there
    # to be found and none of them has been reaped: a stop that killed a
    # parent first (a compile's supervisor) would orphan its child out of reach.
    with contextlib.suppress(Exception):
        _sweep(inherited)
    _stop_and_remove(stops, paths)
    for cleanup in cleanups:
        with contextlib.suppress(Exception):
            cleanup()
    if not held and _lock.acquire(timeout=_HALT_WAIT):
        # The stalled call let go: what it made before it saw the stop.
        try:
            late = _take_registered()
        finally:
            _lock.release()
        _stop_and_remove(*late)


def _take_registered() -> tuple[list[Callable[[], None]], list[Path]]:
    """Empty the registries of child stops and scratch paths, and return what
    they held. Safe without the lock too: each entry is popped by its key, so
    one a stalled holder adds meanwhile is left for the next take, not lost,
    and a listing of the keys that meets such a change is made again."""

    def take(registry: dict[int, Any]) -> list[Any]:
        for _ in range(100):
            try:
                keys = list(registry)
            except RuntimeError:  # changed as it was listed
                continue
            return [v for k in keys if (v := registry.pop(k, None)) is not None]
        return []

    return take(_children), take(_scratch)


def _stop_and_remove(stops: list[Callable[[], None]], paths: list[Path]) -> None:
    for stop in stops:
        with contextlib.suppress(Exception):
            stop()
    _remove(paths)


#: How many listings the sweep makes at most, looking for processes started
#: since the last one; each pauses what it finds, so it ends well before this.
_SWEEP_ROUNDS = 20

#: How many listings that fail the sweep makes again before it gives up.
_SWEEP_RETRIES = 3

#: Seconds the sweep may take in all, its listings included.
_SWEEP_BUDGET = 3.0


def _remove(paths: list[Path]) -> None:
    for path in paths:
        with contextlib.suppress(Exception):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink()


def _sweep(inherited: set[int] | None) -> None:
    """Kill the processes the command started and all of theirs, but none it
    inherited (nothing where they could not be listed). Each process found is
    paused (SIGSTOP), parents first, and the listing is made again until it
    finds none new: a paused process starts no other, and cannot reap a child
    whose pid could then be given to another process. Then all are killed."""
    if inherited is None or not _has_children():
        # No listing where none can be made, or where this process has no
        # child at all: a listing's ps costs time the report should not wait
        # for. Asked of the system, so a child started any way counts (a
        # compiler std::system starts, os.posix_spawn, multiprocessing).
        return
    seen: set[int] = set()
    failed = 0
    # On a clock of its own, well inside the end's wait for the stop: a slow
    # ps must not leave the paused unkilled, nor keep the registered stops
    # from running (round 14).
    until = time.monotonic() + _SWEEP_BUDGET
    try:
        for _ in range(_SWEEP_ROUNDS):
            left = until - time.monotonic()
            if left <= 0:
                break
            listed = _started_since(inherited, timeout=left)
            if listed is None:
                # A listing that failed is no listing, not "nothing new": try
                # again, a few times, before leaving what it would have found.
                failed += 1
                if failed > _SWEEP_RETRIES:
                    break
                continue
            new = [pid for pid in listed if pid not in seen]
            if not new:
                break
            for pid in new:  # parents before their children, as listed
                seen.add(pid)  # paused or not, not tried again
                if not _pause(pid):
                    return  # the process is ending: kill_paused has run
    finally:
        # Whatever cut the sweep short, nothing it paused is left paused.
        kill_paused()


#: The processes the sweep has paused and not yet killed, which the end of the
#: process kills too (:func:`kill_paused`): ``os._exit`` cuts the sweep short
#: wherever it is, and runs no ``finally`` (round 15).
_paused: list[int] = []
#: Held across one pause and its record, and by :func:`kill_paused`; never
#: across anything that waits.
_pause_lock = threading.Lock()
#: Set by the end of the process: no process is paused after it.
_sealed = [False]


def _pause(pid: int) -> bool:
    """Pause *pid* (SIGSTOP) and record it to be killed; one that could not be
    paused (gone, or not this process's to signal) is not recorded, so no
    signal goes to a pid that may since be another process's. False once the
    process is ending, where nothing more may be paused."""
    with _pause_lock:
        if _sealed[0]:
            return False
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            return True
        _paused.append(pid)
        return True


def kill_paused(seal: bool = False) -> None:
    """Kill every process the sweep has paused and not yet killed. With
    *seal* (the process is about to end), none is paused after this. Killed
    under the lock, so a call that returns has seen every one killed, by
    itself or by the call before it, and the process can end."""
    with _pause_lock:
        if seal:
            _sealed[0] = True
        for pid in _paused:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        _paused.clear()


def _has_children() -> bool:
    """Whether this process has a child, running or not yet reaped. Asks
    without reaping one (``WNOWAIT``); where it cannot be asked, assumes so."""
    waitid = getattr(os, "waitid", None)
    if waitid is None:
        return True
    try:
        waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    except OSError:
        return True
    return True


#: Seconds the listing of the processes a command inherits may take, at most,
#: and at least, where the deadline leaves less (one shorter fails at once).
_LIST_WAIT = 5.0
_LIST_FLOOR = 0.25


def _start_inherited(timeout: float = _LIST_WAIT) -> None:
    """List this process's children into ``_inherited``, before the command
    starts any: called from :func:`begin`, under the lock. Done before the
    command goes on (about 30 ms where many processes run), since a child
    listed here is never stopped, and a listing made later would take the
    command's own first children for inherited ones."""
    _inherited[0] = _children_of(os.getpid(), timeout)


def _parents(timeout: float = 5.0) -> dict[int, int] | None:
    """Every process's parent, by pid, in one listing, or ``None`` where it
    cannot be made (not POSIX, no ``ps``, or not within *timeout* seconds)."""
    listing = _listing(timeout)
    return None if listing is None else listing[0]


def _listing(timeout: float = 5.0) -> tuple[dict[int, int], dict[int, float]] | None:
    """Every process's parent and, where ``ps`` gives it, its age in seconds,
    by pid, in one listing; ``None`` where it cannot be made."""
    if os.name != "posix" or shutil.which("ps") is None:
        return None
    try:
        with _unguarded():  # this ps starts though the command is stopping
            lister = subprocess.Popen(
                # One -o a column, not "pid=,ppid=": a ps of POSIX's or
                # BusyBox's reading takes the comma form as one column, and
                # lists nothing to go by. etime is POSIX's, BusyBox's too.
                ["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "etime="],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        try:
            out, _ = lister.communicate(timeout=timeout)
        except BaseException:
            lister.kill()
            lister.wait()
            raise
    except Exception:  # whatever went wrong, there is no listing
        return None
    if lister.returncode != 0:
        # No listing, not an empty one: an empty inherited set would put every
        # child the process had in the sweep's way.
        return None
    parents: dict[int, int] = {}
    ages: dict[int, float] = {}
    for line in out.splitlines():
        words = line.split()
        if len(words) in (2, 3) and words[0].isdigit() and words[1].isdigit():
            parents[int(words[0])] = int(words[1])
            age = _etime(words[2]) if len(words) == 3 else None
            if age is not None:
                ages[int(words[0])] = age
    # The listing's own ps is not one of the command's processes (and is gone).
    parents.pop(lister.pid, None)
    # A listing that misses this process lists nothing to go by.
    return (parents, ages) if os.getpid() in parents else None


def _etime(text: str) -> float | None:
    """Seconds from ps's etime, ``[[dd-]hh:]mm:ss``, or ``None``."""
    days, _, clock = text.rpartition("-")
    parts = clock.split(":")
    if not (days == "" or days.isdigit()) or not 2 <= len(parts) <= 3:
        return None
    if not all(part.isdigit() for part in parts):
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return float(seconds + 86400 * int(days or 0))


#: Seconds of slack in telling an inherited process from one that took its pid
#: since: etime counts whole seconds, and the listing is not instant.
_AGE_SLACK = 2.0


def _children_of(pid: int, timeout: float = _LIST_WAIT) -> set[int] | None:
    """The processes whose parent is *pid*, or ``None`` where they cannot be
    listed within *timeout* seconds."""
    parents = _parents(timeout)
    if parents is None:
        return None
    return {child for child, parent in parents.items() if parent == pid}


def _started_since(inherited: set[int] | None, timeout: float = 5.0) -> list[int] | None:
    """This process's descendants, but for the children it had when counting
    began and theirs: empty where those were not listed, ``None`` where this
    listing failed. One listing of every process, however many there are."""
    if inherited is None:
        return []
    listing = _listing(timeout)
    if listing is None:
        return None
    parents, ages = listing
    if ages and _active[0]:
        # A pid listed as inherited that is younger than the counting is not
        # that process: it exited, and the system gave its pid to one the
        # command started, which is the command's to stop (review of round 15).
        counted = time.monotonic() - _began[0]
        inherited = {pid for pid in inherited if ages.get(pid, counted) >= counted - _AGE_SLACK}
    by_parent: dict[int, list[int]] = {}
    for child, parent in parents.items():
        by_parent.setdefault(parent, []).append(child)
    me = os.getpid()
    found: list[int] = []
    todo = [c for c in sorted(by_parent.get(me, [])) if c not in inherited]
    while todo:
        pid = todo.pop()
        if pid in found or pid == me:
            continue
        found.append(pid)
        todo.extend(by_parent.get(pid, []))
    return found


def _after_fork_in_child() -> None:
    """A forked child starts with nothing counting and a lock of its own: the
    parent's may have been held by another thread at the fork."""
    global _lock, _pause_lock
    _lock = threading.RLock()
    _pause_lock = threading.Lock()
    _paused.clear()
    _sealed[0] = False
    _active[0] = False
    _stopping[0] = False
    _putting[0] = False
    _inherited[0] = None
    _written.clear()
    _stack.clear()
    _spent.clear()
    _children.clear()
    _scratch.clear()
    _at_stop.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _taskkill(pid: int) -> None:
    """``taskkill /F /T``: Windows' way to end a process and every process it
    started (CREATE_NEW_PROCESS_GROUP only governs Ctrl-C/Ctrl-Break delivery,
    not tree teardown). It must start though the command is stopping: it is
    how the stop is made."""
    with contextlib.suppress(FileNotFoundError, OSError), _unguarded():
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
        )


def kill_group(proc: subprocess.Popen) -> None:
    """Kill ``proc`` and every process it spawned (GH #166). ``proc`` runs in a
    session (POSIX) or process group (Windows) of its own, so its whole tree can
    be torn down: ``subprocess``'s own kill signals the immediate child only."""
    if os.name == "posix":
        # already gone, or reaped between getpgid and killpg
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    else:
        _taskkill(proc.pid)
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()  # belt-and-suspenders for the direct child
