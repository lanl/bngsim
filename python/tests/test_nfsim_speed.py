"""Models that NFsim v2.0.2 slowed down run as fast as before it.

Each run goes in its own process, so that a return of the slow path fails the
test at a time limit instead of holding up the suite. The test holds the CPU
time the run takes to a bound far below the slow path's, as a wall-clock limit
alone would pass the slow path on a fast enough machine and fail the fast one on
a loaded one. The carries that keep these fast are listed in
``scripts/vendor_nfsim.py``.

``gel_without_compartments.xml``: NFsim v2.0.2 finds a molecule's species
compartment by walking the molecule's whole complex in search of a 2-D
compartment, and it asks on every attempt to fire a rule with two reactant
patterns. Here 500 trivalent monomers form one complex and the model has no
compartment at all. With bngsim's default complex bookkeeping, most attempts
pick two sites of that one complex and are turned down, each after two walks,
and a run to t = 50 ran past a minute instead of taking a fifth of a second.

``kinase_context_without_bonds.xml``: a kinase K() with no sites is a context
reactant of six rules, which BNG counts once per complex. NFsim v2.0.2
refreshes those rules after every bind or unbind anywhere in the model, and from
the first one on counted K's 50,000 matches by sorting them all at every
refresh and propensity update, although no two K can share a complex.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import bngsim
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

_RUN = """
import sys, time, bngsim
with bngsim.NfsimSession(sys.argv[1]) as s:
    cpu = time.process_time()
    s.initialize(seed=1)
    r = s.simulate(0.0, float(sys.argv[2]), 11)
    cpu = time.process_time() - cpu
    print(cpu, *(int(r.observables[name][-1]) for name in sys.argv[3:]))
"""

# Both runs take under a second of CPU on macOS arm64; without their carries
# the gel took 11 s to reach t = 5 (117 s to t = 50), and the kinase model 90 s
# to reach t = 50. The CPU bound is more than ten times what the fast path takes
# and a sixth of the slow path; the wall-clock limit only keeps a slow run from
# holding up the suite.
# The sanitizer job's build runs this code several times slower (17 s of CPU for
# the kinase model there), and it sets BNGSIM_TEST_TIMEOUT_SCALE for such
# bounds. Scaled, they still sit far below the slow path, which that build
# slows as much.
_SCALE = float(os.environ.get("BNGSIM_TEST_TIMEOUT_SCALE", "").strip() or 1)
_CPU_LIMIT_SECONDS = 15 * _SCALE
_WALL_LIMIT_SECONDS = 60 * _SCALE


def _final_counts(xml: Path, t_end: float, *observables: str) -> list[int]:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _RUN, str(xml), str(t_end), *observables],
            capture_output=True,
            text=True,
            timeout=_WALL_LIMIT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{xml.name} ran past {_WALL_LIMIT_SECONDS} s; it takes well under one")
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    cpu, *counts = proc.stdout.split()
    assert float(cpu) < _CPU_LIMIT_SECONDS, (
        f"{xml.name} took {float(cpu):.1f} s of CPU; it takes well under one"
    )
    return [int(x) for x in counts]


def test_a_gel_without_compartments_runs_in_seconds(data_dir: Path):
    monomers, free_a = _final_counts(
        data_dir / "nfsim" / "gel_without_compartments.xml", 50.0, "Monomers", "Free_a"
    )
    # Nearly every monomer has joined the gel (over 400 seeds, none was left
    # free in 385 runs and one in 15), and about a third of the a sites are
    # still free once binding and breaking balance.
    assert monomers <= 3
    assert 100 < free_a < 250


def test_a_kinase_that_never_binds_is_counted_in_seconds(data_dir: Path):
    phosphorylated, bound = _final_counts(
        data_dir / "nfsim" / "kinase_context_without_bonds.xml", 50.0, "Sp", "SB"
    )
    # 50,000 complexes of K phosphorylate each S at 0.5 against a
    # dephosphorylation rate of 1, so a third of 1,000 sites, sd 15; S and B
    # balance at 382 bound, from 1e-3 (1000 - x)^2 = x.
    assert 333 - 75 < phosphorylated < 333 + 75
    assert 382 - 60 < bound < 382 + 60
