"""Issue #183: sensitivity rows that no step size resolves to rtol.

An entry of a sensitivity column carries the rounding of the terms it is summed from.
Held to ``rtol·|s_i| + atolS_i`` under that, it fails CVODES' error test at every step
size, and CVODES shrinks ``h`` until it gives up. On ``Smith2013`` at
``extracellular_ROS = 15000`` the rows ``Akt_P2`` and ``PKC_P`` go quiet over t in
(12, 20) beside entries seven orders larger, and the columns of four parameters
failed there or did not finish.

The solver no longer estimates that rounding. It holds ``p·dy_i/dp`` no finer than a
hundredth of what it holds ``y_i`` itself to, which is over it (issue #2484), and the
columns finish.

A run with sensitivities also steps one step at a time in places, and a step that
passes a row must not apply an event before the row is recorded.
"""

from __future__ import annotations

import os
from pathlib import Path

import bngsim
import numpy as np
import pytest

_BNGSIM = Path(__file__).resolve().parents[2]
_SMITH = _BNGSIM / "benchmarks" / "models" / "sbml" / "Smith2013_BIOMD0000000474_petab.xml"

_env = os.environ.get("BNGSIM_TEST_DATA")
DATA_DIR = Path(_env) if _env else _BNGSIM / "tests" / "data"

# The four columns issue #183 was filed for. k7/kminus7a died with CV_ERR_FAILURE
# at t=23.2961; k8/kminus8 did not finish at all. All four fail on rows Akt_P2
# and PKC_P — the same two rows, which is what says the columns are not the
# variable.
SMITH_COLUMNS = ["k7", "kminus7a", "k8", "kminus8"]

# Wall clock, not steps: Smith has events, and CVodeGetNumSteps counts from the
# last re-initialization, so a step assertion on an event model measures only the
# final segment (#182). The budget is deliberately two orders above the ~0.14 s
# these columns take once fixed, because the failure it guards is not "slow" but
# "does not terminate" — on the frozen scale these run until something kills
# them.
SMITH_BUDGET_S = 20.0


def _smith_model(ros_molecules: float = 15000.0):
    """The issue's reproduction: Smith2013 at a ROS dose that turns the stall on."""
    import libsbml

    sm = libsbml.SBMLReader().readSBMLFromFile(str(_SMITH)).getModel()

    def conc_factor(sid: str) -> float:
        sp = sm.getSpecies(sid)
        if not sp.getHasOnlySubstanceUnits():
            return 1.0
        return 1.0 / sm.getCompartment(sp.getCompartment()).getSize()

    m = bngsim.Model.from_sbml(str(_SMITH))
    m.set_param("t_ins", 240.0)
    m.set_param("indicator_jnk", 1.0)
    m.set_param("indicator_foxo", 1.0)
    m.set_param("k4", 0.000333333)
    m.set_param("kminus4", 0.003)
    m.set_param("k_irs1_basal_syn", 130.0)
    m.set_concentration("Ins", 5.0 * conc_factor("Ins"))
    m.set_concentration("E2F1", 150.0 * conc_factor("E2F1"))
    m.set_concentration("extracellular_ROS", ros_molecules * conc_factor("extracellular_ROS"))
    m.save_concentrations()
    m.reset()
    return m


def _smith_column_finishes(column):
    sim = bngsim.Simulator(_smith_model(), method="ode", sensitivity_params=[column])
    r = sim.run(
        t_span=(0.0, 240.0),
        n_points=3,
        sample_times=[0.0, 120.0, 240.0],
        timeout=SMITH_BUDGET_S,
    )
    s = np.asarray(r.sensitivities)
    assert s.shape[0] == 3
    assert np.isfinite(s).all(), f"column {column} produced non-finite sensitivities"


@pytest.mark.skipif(not _SMITH.is_file(), reason="Smith2013 benchmark not present")
@pytest.mark.parametrize("column", SMITH_COLUMNS)
def test_smith_sensitivity_column_finishes(column):
    """The reported defect, one column at a time.

    Per column and not all sixteen at once, because the whole-model run says only
    "the sensitivity error test costs everything" and never which column pays:
    that distinction is what unstuck both #177 and this.
    """
    _smith_column_finishes(column)


@pytest.mark.previous_engine
@pytest.mark.skipif(not _SMITH.is_file(), reason="Smith2013 benchmark not present")
@pytest.mark.parametrize("column", SMITH_COLUMNS)
def test_smith_sensitivity_column_finishes_on_the_engine_it_was_reported_on(column):
    """The same on the engine before the held one. The held engine finishes them at
    a plain atol too; on this one each is refused there at some tolerances near the
    default, ``kminus7a`` at the default itself (``BNGSIM_SENS_ATOLS=flat``)."""
    _smith_column_finishes(column)


def test_event_at_a_sample_time_is_not_applied_early():
    """``CV_ONE_STEP`` does not stop short for ``tout``, so a step allowed to run
    past an output point can find a root sitting exactly there and apply the
    event *before* the sample is recorded, handing back a post-event state for a
    trigger that is strictly false at that instant. Caught on
    ``BIOMD0000000104`` (``time > 1``, sampled at t=1) as a 60% state difference
    at an identical step count.

    The plain run is the reference for what the sample should hold.
    """
    xml = DATA_DIR / "sens_ladder_event_ordering.xml"
    if not xml.is_file():
        pytest.skip(f"test data not found: {xml}")

    def run(sens: bool):
        kw = {"sensitivity_params": ["p"]} if sens else {}
        sim = bngsim.Simulator(bngsim.Model.from_sbml(str(xml)), method="ode", **kw)
        r = sim.run(t_span=(0.0, 10.0), n_points=11, timeout=120.0)
        return np.asarray(r.species)

    reference = run(False)
    x = run(True)
    assert np.abs(x - reference).max() / max(np.abs(reference).max(), 1e-300) < 1e-6, (
        "a sensitivity run's trajectory left the plain run's: an event was applied on "
        "the wrong side of a sample"
    )
