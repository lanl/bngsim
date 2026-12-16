"""A firing that throws part way leaves nothing behind for the next run (GH #1810).

The embedded NFsim keeps the molecules a firing lists as its products in one
list for the whole process, and each firing empties it as it ends. A firing that
throws part way never reaches its end: here the rule keeps its reactant and
makes a molecule, so the reactant is listed before the new molecule passes the
molecule limit. Its products then stayed listed after bngsim had freed the
simulation they belonged to, and the next firing in the process wrote through
them: the last run below crashed the process. Each firing now empties the list
as it starts too.

The run is in a subprocess, so that a crash fails this test rather than pytest.
The sanitizer job runs it under AddressSanitizer, where the stale molecules are
a use after free however the allocator reuses their memory.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import bngsim
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False),
    reason="NFsim not compiled in",
)

_PROBE = """
import sys

import numpy as np

import bngsim

xml = sys.argv[1]


def run(**limit):
    with bngsim.NfsimSession(xml, **limit) as session:
        session.initialize(seed=7)
        return np.asarray(session.simulate(0.0, 10.0, 11).observables).copy()


before = run()
try:
    run(molecule_limit=25)
except bngsim.SimulationError as exc:
    # B, which only a firing makes: setup makes 10 A and no B.
    assert "molecule limit" in str(exc) and "MoleculeType: 'B'" in str(exc), exc
else:
    raise AssertionError("the run under the molecule limit did not stop")
after = run()
assert np.array_equal(before, after), (before, after)
print("same")
"""


def test_a_run_after_a_firing_that_threw_matches_one_before_it(data_dir: Path):
    """The model makes 112 B by t = 10 at seed 7; at a limit of 25 its run
    stops in a firing that has listed its A, as it makes a B. The run after it
    gives the same output as the run before it."""
    xml = data_dir / "nfsim" / "reactant_makes_a_molecule.xml"
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(xml)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    assert proc.stdout.strip().splitlines()[-1] == "same"
