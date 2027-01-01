"""What a draw record cannot give ``_cases/_flips.py`` (issue #2002): its
prose, which draws each case is run over, and the kinds of failure it may name.
``_flipgen.py`` writes ``_flips.py`` from these and the records
(``discontinuity_draws.py flips``); edit this, not ``_flips.py``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

DOC = """The points of the discontinuity suite whose outcome changes, or nearly
does, as the step sequence moves by an ulp or so: left out of the sweep and the
PR slice, with their counts.

Every point of every case is run at the committed atol and at ``atol_ratio*(1 +
d)`` for values of d up to 2.5e-11 in size, which moves the step sequence and
nothing else: 545 runs of each of #1914's 14 cases, 480 of every other but
``many_switches_3000``, whose runs take minutes: 24. A point is here if it
passed on some of those runs and failed on others, or passed them all but came
within 1.5 times its allowance, or within 2 times of it from a median at most
two thirds of that, so that another platform's last digits might carry it past.
Every other point kept its outcome on every run.

The list is what those runs found, not a bound: a point outside it can still
change outcome on another step sequence. A single new row of these kinds in the
nightly's diff, after a change that moves the step sequence, is that and not a
regression.

This table is written by ``discontinuity_draws.py flips`` from draw records of
the held engine, the default (#2060): edit ``_flips_input.py`` and regenerate
it, rather than editing it here.
"""

#: Each draw set the table is measured on, and how many runs it holds.
RUNS = {"runs1914_1915": 545, "runs1915": 480}

#: #1914's cases, measured on every atol they were ever run at (#2037); every
#: other case is measured on ``runs1915``.
CASES_1914 = frozenset(
    {
        "pulse_time",
        "pulse_clock",
        "gauss_time",
        "gauss_clock",
        "step_time",
        "step_clock",
        "step_state",
        "sawtooth_time",
        "sawtooth_clock",
        "sawtooth_coupled",
        "triangle_time",
        "triangle_clock",
        "min_state",
        "abs_state",
    }
)


#: Cases measured on the first draws of their set only, and how many: a run of
#: `many_switches_3000` takes 140 s beside eleven others, and its worst ratio is
#: the same to four digits on every draw, so 480 runs would cost an hour and a
#: half and tell nothing more.
FEW_RUNS = {"many_switches_3000": 24}


def set_of(case: str) -> str:
    """The draw set a case's points are measured on."""
    return "runs1914_1915" if case in CASES_1914 else "runs1915"


def runs_of(case: str) -> int:
    """How many draws of its set a case's points are measured on."""
    return FEW_RUNS.get(case, RUNS[set_of(case)])


@dataclass(frozen=True)
class Kind:
    """One way a point's runs may fail: the points it can happen at (by key),
    the signatures of a failing run it covers (``_draws_stats.signature``), and
    the reason the table gives. A flip whose failing runs no kind covers is a
    finding to file, not an entry to write."""

    points: Callable[[str], bool]
    failures: Callable[[str], bool]
    why: str


KINDS = {
    "log_code": Kind(
        points=lambda key: key.startswith("log_surface") and ",sens=none" not in key,
        failures=lambda sig: sig in ("stall", "conv", "cverr", "EXCEPTION:SimulationError"),
        why=(
            "every run refuses at log(X)'s surface, as D8 asks, but on the runs that failed "
            "CVODES gave out just before it, so the refusal names the solver's stop "
            "(solver.stalled or run.failed) and not solver.branch_not_finite"
        ),
    ),
    "gauss_floor": Kind(
        points=lambda key: key.startswith("gauss_clock") and "rtol=1e-12" in key,
        failures=lambda sig: sig.startswith("tol:d") and sig.split("@")[0].endswith("/dw"),
        why=(
            "on the runs that failed, the w column came back past its allowance at rtol 1e-12, at "
            "up to 3 times it: a solver that takes the narrow pulse in steps of its own "
            "choosing reaches a floor there, AMICI too (G11)"
        ),
    ),
    "width_floor": Kind(
        points=lambda key: key.startswith("triangle_clock[c=200.0,") and "rtol=1e-12" in key,
        failures=lambda sig: sig.startswith("tol:d") and sig.split("@")[0].endswith("/dw"),
        why=(
            "on the runs that failed, the w column came back past its allowance at rtol 1e-12, at "
            "up to 1.4 times it: the pulse is 0.003 wide where the counter is at 200, and the "
            "counter's rounding there is divided by the width twice in that column"
        ),
    ),
}


def reason(passed: int, runs: int, why: str) -> str:
    """An entry in words, as ``Case.exclude`` gives it."""
    if passed == 0:
        head = f"failed all {runs} runs, in more than one way,"
    elif passed < runs:
        head = f"a coin flip on the step sequence: passed {passed} of {runs} runs"
    else:
        head = f"rides on the step sequence: passed all {runs} runs"
    return f"{head} whose atol differed by up to 2.5 parts in 1e11; {why}"


def excluded(case: str) -> dict[str, str]:
    """The table's points of ``case``, as ``Case.exclude``."""
    from _cases._flips import FLIPS, WHY

    return {
        key: reason(passed, runs, WHY.get(why, why))
        for key, (passed, runs, why) in FLIPS.items()
        if key.split("|", 1)[0].split("[", 1)[0] == case
    }
