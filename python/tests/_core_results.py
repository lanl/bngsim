"""The core result of a run, for a test that reads the core's own blocks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest import mock

from bngsim import _simulator


def core_of(run: Callable[[], Any]) -> Any:
    """The core result of *run*'s last solve, with its sensitivity blocks. The
    Simulator's own Result takes them out of the core (issue #2553)."""
    seen = []
    real = _simulator.Result

    def keep(core: Any, **kw: Any) -> Any:
        kw.pop("_take_sensitivities", None)
        seen.append(core)
        return real(core, **kw)

    with mock.patch.object(_simulator, "Result", keep):
        run()
    return seen[-1]
