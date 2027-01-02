"""Saying what a symbolic derivation is working on, where one part runs long (issue #2333).

The derivation budgets are asked between steps. A single SymPy call that runs long
holds the build until it returns, past any budget and with nothing said, and its
memory can grow meanwhile. Nothing here stops such a call. A thread says, after
:data:`FIRST_S` seconds on one part and at each doubling of that, which part it is, and
which setting leaves that derivation out.

A derivation is marked with :func:`watched`, and names each part as it comes to it with
:func:`at`. The thread starts at the first part, so a build that derives nothing starts
none, and ends with the derivation.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from bngsim import _notices

logger = logging.getLogger("bngsim")

#: Seconds one part may take before the first line is said.
FIRST_S = 30.0

_F = TypeVar("_F", bound=Callable[..., Any])
_here = threading.local()


def _short(law: str, limit: int = 80) -> str:
    return repr(law if len(law) <= limit else law[: limit - 3] + "...")


class _Watch:
    """One thread's derivations, outermost to innermost, and the part being worked on."""

    def __init__(self) -> None:
        # (what, way out, part, its law, when it began), replaced whole: the thread reads it
        # with no lock.
        self.now: tuple[str, str, str, str, float] | None = None
        self.done = threading.Event()
        self.started = False

    def start(self) -> None:
        self.started = True
        # In a copy of this thread's context, so a line is a notice of the same call.
        context = contextvars.copy_context()
        try:
            threading.Thread(
                target=context.run, args=(self.look,), name="bngsim-derivation", daemon=True
            ).start()
        except RuntimeError:  # no thread to be had: the derivation goes on unwatched
            logger.debug("a derivation is not watched: no thread could be started")

    def look(self) -> None:
        seen, due, wait = None, FIRST_S, FIRST_S
        while not self.done.wait(wait):
            now = self.now
            wait = FIRST_S
            if now is None:
                continue
            if now is not seen:
                seen, due = now, FIRST_S
            what, way_out, part, law, began = now
            took = time.monotonic() - began
            if took >= due:
                _notices.log(
                    logger,
                    "derivation.long_step",
                    "Deriving %s has spent %.0f s on %s so far and is still working. The "
                    "derivation's time budget is checked only between steps, so it does not "
                    "stop a long one, and memory can grow meanwhile. %s",
                    what,
                    took,
                    f"{part} {_short(law)}" if law else part,
                    way_out,
                )
                while due <= took:
                    due *= 2
            # A part that begins meanwhile is due FIRST_S after it does.
            wait = min(FIRST_S, due - took)


def watched(what: str, way_out: str) -> Callable[[_F], _F]:
    """Mark a function that derives *what*; *way_out* is a sentence on how to do
    without it. One called from another is said under its own name."""

    def mark(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            outer = getattr(_here, "stack", None)
            if outer is None:
                outer = _here.stack = []
                _here.watch = _Watch()
            watch = _here.watch
            held = watch.now
            outer.append((what, way_out))
            watch.now = None
            try:
                return fn(*args, **kwargs)
            finally:
                outer.pop()
                watch.now = held
                if not outer:
                    watch.done.set()
                    del _here.stack, _here.watch

        return wrapper  # type: ignore[return-value]

    return mark


def at(part: str, law: str = "") -> None:
    """Say that the derivation under way on this thread comes to *part*, whose text *law* is
    quoted, shortened, if a line is said. Outside a derivation, nothing."""
    stack = getattr(_here, "stack", None)
    if not stack:
        return
    watch = _here.watch
    watch.now = (*stack[-1], part, law, time.monotonic())
    if not watch.started:
        watch.start()
