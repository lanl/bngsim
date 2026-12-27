"""A ``RuleMonkeySession`` fires at the right rates after its molecules are
edited, after a molecule-limit stop, and in a very short segment.

RuleMonkey 3.14.3 went on at old rates in each, with no error. The fixture is
``tests/data/nfsim/rm_session_edits.bngl``, whose pools start empty and are set
by the test. Every molecule in it acts on its own, so each count is a binomial
with the closed form the test gives; the bands are 5 standard errors.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from pathlib import Path

import bngsim
import numpy as np
import pytest

XML = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim" / "rm_session_edits.xml"


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")


def _count(session: bngsim.RuleMonkeySession, name: str) -> float:
    names = session.get_observable_names()
    return float(session.get_observable_values()[names.index(name)])


def _check_mean(counts: list[float], mean: float) -> None:
    """A sum of independent yes-or-no draws has a variance below its mean."""
    assert statistics.fmean(counts) == pytest.approx(mean, abs=5 * math.sqrt(mean / len(counts)))


ADD_V: dict[str, Callable[[bngsim.RuleMonkeySession], None]] = {
    "add_molecules": lambda s: s.add_molecules("V", 400),
    "add_species": lambda s: s.add_species("V()", 400),
    "set_species_count": lambda s: s.set_species_count("V()", 400),
}


@pytest.mark.parametrize("edit", ADD_V)
def test_a_local_rate_follows_a_global_count_an_edit_moves(edit):
    """Each U flips at ``kf*Vol*Uphos(x)``, where Vol counts every V. No V until
    t = 1 and 400 from then on, so at t = 3 a U has flipped with probability
    1 - exp(-0.8). After ``add_molecules`` RuleMonkey 3.14.3 kept the rate at
    0, and no U flipped."""
    flipped = []
    for seed in range(1, 21):
        with bngsim.RuleMonkeySession(str(XML)) as session:
            session.set_param("NU", 400)
            session.initialize(seed=seed)
            session.step_to(1.0)
            ADD_V[edit](session)
            session.step_to(3.0)
            flipped.append(_count(session, "U1"))
    _check_mean(flipped, 400 * (1 - math.exp(-0.8)))


@pytest.mark.parametrize("edit", ADD_V)
def test_an_edit_that_makes_a_local_rate_negative_is_refused_and_ends_the_session(edit):
    """At kf = -1 a V makes U's rate negative. RuleMonkey 3.14.3 took an
    ``add_molecules`` that did this and refused the next event. The refusal now
    comes from the call, as ``add_species``'s did, but only once the V are in
    the pool. A session that went on would hold 800 V after the parameter is
    mended and the call made again, with no error, so it ends at the refusal."""
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_params({"NU": 10, "NX": 100, "kf": -1})
        session.initialize(seed=1)
        with pytest.raises(
            bngsim.SimulationError, match="a rate must be a finite, non-negative number"
        ) as refused:
            ADD_V[edit](session)
        assert f"RuleMonkey {edit} failed: rule 'RR" in str(refused.value)
        assert "call initialize() to start it again" in str(refused.value)
        assert not session.initialized
        with pytest.raises(bngsim.SimulationError, match="not initialized"):
            ADD_V[edit](session)
        session.set_param("kf", 0.001)
        session.initialize(seed=1)
        ADD_V[edit](session)
        assert _count(session, "Vol") == 400


def test_a_removal_that_makes_a_rate_negative_ends_the_session():
    """B decays at ``kb*(A - thr)`` with thr = 50, so with 10 A left the rate is
    negative."""
    xml = XML.with_name("rate_goes_negative.xml")
    with bngsim.RuleMonkeySession(str(xml)) as session:
        session.initialize(seed=1)
        with pytest.raises(
            bngsim.SimulationError, match="a rate must be a finite, non-negative number"
        ):
            session.set_species_count("A()", 10)
        assert not session.initialized


@pytest.mark.parametrize(
    "refused",
    [
        lambda s: s.add_molecules("Nope", 1),
        lambda s: s.add_species("Nope()", 1),
        lambda s: s.remove_species("V()", 1),
    ],
    ids=["unknown-type", "unknown-species", "too-few-copies"],
)
def test_an_edit_refused_for_its_arguments_keeps_the_session(refused):
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_param("NX", 100)
        session.initialize(seed=1)
        session.step_to(0.5)
        before = session.get_observable_values()
        with pytest.raises(bngsim.SimulationError, match="failed: "):
            refused(session)
        assert session.get_observable_values() == before
        session.step_to(1.0)
        assert session.current_time == 1.0


def test_an_added_molecule_in_a_deleted_ones_place_has_its_own_local_rate():
    """An A is deleted at 5 and flips at ``k1*Aloc(x)`` = 1 while it lasts. Of
    1000 from the start and 500 added at t = 0.5, where nine in ten of the
    first are gone, 46.0 are flipped and still there at t = 0.55. RuleMonkey
    3.14.3 read the deleted molecules' counts for the added ones and gave
    27.4."""

    def flipped_after(t: float) -> float:
        return math.exp(-5 * t) * (1 - math.exp(-t))

    counts = []
    for seed in range(1, 41):
        with bngsim.RuleMonkeySession(str(XML)) as session:
            session.set_param("NA", 1000)
            session.initialize(seed=seed)
            session.step_to(0.5)
            session.add_molecules("A", 500)
            session.step_to(0.55)
            counts.append(_count(session, "A1"))
    _check_mean(counts, 1000 * flipped_after(0.55) + 500 * flipped_after(0.05))


def test_a_session_goes_on_from_a_molecule_limit_stop_at_the_current_rates():
    """``X() -> Z() + Z()`` at 1 per X from 200 X, with a limit of 1, stops
    after every event. Gone on with to t = 1 it leaves 200 exp(-1) = 73.6 X.
    RuleMonkey 3.14.3 took each step at the rates from before the stop and
    left 7.2."""
    left = []
    for seed in range(1, 21):
        with bngsim.RuleMonkeySession(str(XML), molecule_limit=1) as session:
            session.set_param("NX", 200)
            session.initialize(seed=seed)
            while session.current_time < 1.0:
                session.step_to(1.0)
            left.append(_count(session, "Xleft"))
    _check_mean(left, 200 * math.exp(-1))


def test_a_very_short_segment_is_sampled_as_any_other():
    """1000 X at 1e18 per unit time over 1e-18: exp(-t/1e-18) of them are left
    at each sample. RuleMonkey 3.14.3 took every sample of a run of 1e-15 or
    less before its first event, and read 1000 throughout."""
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_params({"NX": 1000, "kx": 1e18})
        session.initialize(seed=1)
        left = np.asarray(session.simulate(0.0, 1e-18, n_points=6).observables["Xleft"])
    expected = 1000 * np.exp(-np.linspace(0, 1, 6))
    assert left[0] == 1000
    np.testing.assert_allclose(left[1:], expected[1:], atol=5 * math.sqrt(1000 * 0.25))
