"""The source files of the CVODE solver, for the tests that read its C++ as text.

``src/cvode_simulator.cpp`` held all of it until #2428, which moved the held engine's
classes, and the declarations both engines share, into files of their own. A test that
counts the solver's refusals or constants reads them all, in the order they include each
other, so that code moved between them is still counted.
"""

from __future__ import annotations

from pathlib import Path

SOLVER_SOURCES: tuple[str, ...] = (
    "src/cvode_impl.hpp",
    "src/held_roots.hpp",
    "src/held_screen.hpp",
    "src/held_columns.hpp",
    "src/held_integrator.hpp",
    "src/held_events.hpp",
    "src/held_columns_host.hpp",
    "src/held_host.hpp",
    "src/held_roots.cpp",
    "src/held_run.cpp",
    "src/held_host.cpp",
    "src/held_columns_host.cpp",
    "src/value_difference.cpp",
    "src/held_screen.cpp",
    "src/held_columns.cpp",
    "src/held_integrator.cpp",
    "src/cvode_simulator.cpp",
)


def solver_source(root: Path) -> str:
    """The text of every file of ``SOLVER_SOURCES``, one after another."""
    return "\n".join((root / file).read_text(encoding="utf-8") for file in SOLVER_SOURCES)
