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
    "src/held_timers.hpp",
    "src/held_columns.hpp",
    "src/held_integrator.hpp",
    "src/held_triggers.hpp",
    "src/held_crossing_sides.hpp",
    "src/held_pending_events.hpp",
    "src/held_size_jumps.hpp",
    "src/held_strict_twins.hpp",
    "src/held_repeat_guard.hpp",
    "src/held_flags.hpp",
    "src/held_resting_reads.hpp",
    "src/held_firing.hpp",
    "src/held_events.hpp",
    "src/held_hypot_corner.hpp",
    "src/held_columns_host.hpp",
    "src/held_host.hpp",
    "src/held_roots.cpp",
    "src/held_ends.hpp",
    "src/held_ends.cpp",
    "src/held_run_parts.hpp",
    "src/held_run.cpp",
    "src/held_march.hpp",
    "src/held_march.cpp",
    "src/held_host.cpp",
    "src/held_columns_host.cpp",
    "src/held_hypot_corner.cpp",
    "src/held_events.cpp",
    "src/held_event_start.cpp",
    "src/held_triggers.cpp",
    "src/held_crossing_sides.cpp",
    "src/held_pending_events.cpp",
    "src/held_size_jumps.cpp",
    "src/held_strict_twins.cpp",
    "src/held_repeat_guard.cpp",
    "src/held_flags.cpp",
    "src/held_resting_reads.cpp",
    "src/held_firing.cpp",
    "src/value_difference.cpp",
    "src/held_screen.cpp",
    "src/held_timers.cpp",
    "src/held_columns.cpp",
    "src/held_integrator.cpp",
    "src/cvode_simulator.cpp",
)


def solver_source(root: Path) -> str:
    """The text of every file of ``SOLVER_SOURCES``, one after another."""
    return "\n".join((root / file).read_text(encoding="utf-8") for file in SOLVER_SOURCES)
