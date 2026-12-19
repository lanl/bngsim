"""A session's edits on a population type change the population's count.

A molecule type marked ``population`` stands for as many copies of its species
as one molecule's count says: NFsim keeps that one molecule, and the rules
change its count. ``NfsimSession`` treated it as a particle:

- ``get_molecule_count`` and ``get_species_count`` counted the molecule (1),
  not its copies;
- ``add_molecules`` and ``add_species`` added more molecules holding 0, which
  changed no observable and no rate;
- ``remove_species`` refused to take more copies than there were molecules,
  and ``set_species_count(..., 0)`` took the molecule out, after which the rule
  that makes the species added to a molecule no observable counted;
- ``restore_concentrations()`` left every population where the run had taken
  it, since NFsim's snapshot did not record the count
  (bngsim/carry-population-snapshot in ``scripts/vendor_nfsim.py``).

In ``tests/data/nfsim/population_type_without_a_seed_species.bngl`` each unit
of PN turns into QN at rate kf nE and back at kb nE on its own, so the count of
PN at t is a sum of two binomials, one for the units that start as PN and one
for those that start as QN (``_mean_pn``). Every firing of those two rules
moves one unit, so PN + QN stays at what the edits leave. The E also make RN,
which no rule consumes.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

N0, N_E, KF, KB = 40, 3, 0.05, 0.02
SEEDS = 200


def _p_pn(t: float, start_as_pn: bool) -> float:
    """Probability that a unit is PN after a time t."""
    a, b = KF * N_E, KB * N_E
    if start_as_pn:
        return (b + a * math.exp(-(a + b) * t)) / (a + b)
    return b * (1.0 - math.exp(-(a + b) * t)) / (a + b)


def _mean_pn(pn: int, qn: int, t: float) -> tuple[float, float]:
    """Mean and variance of PN after a time t, from pn PN and qn QN."""
    p, q = _p_pn(t, True), _p_pn(t, False)
    return pn * p + qn * q, pn * p * (1 - p) + qn * q * (1 - q)


def _xml(data_dir: Path) -> str:
    return str(data_dir / "nfsim" / "population_type_without_a_seed_species.xml")


def _obs(session: bngsim.NfsimSession) -> dict[str, float]:
    return dict(zip(session.get_observable_names(), session.get_observable_values(), strict=True))


def _assert_mean(total: float, mean: float, variance: float) -> None:
    """``total`` over SEEDS runs against SEEDS * mean, within 5 standard errors."""
    assert total == pytest.approx(SEEDS * mean, abs=5 * math.sqrt(SEEDS * variance))


def test_nfsim_counts_the_copies_a_population_stands_for(data_dir: Path) -> None:
    with bngsim.NfsimSession(_xml(data_dir)) as session:
        session.initialize(1)
        assert session.get_molecule_count("PN") == N0
        assert session.get_species_count("PN()") == N0
        assert session.get_molecule_count("QN") == 0
        assert session.get_species_count("QN()") == 0
        session.step_to(10.0)
        obs = _obs(session)
        assert 0 < obs["Qop"] < N0
        assert session.get_molecule_count("PN") == session.get_species_count("PN()") == obs["Pop"]
        assert session.get_molecule_count("QN") == session.get_species_count("QN()") == obs["Qop"]
        assert session.get_molecule_count("RN") == obs["Rop"]


@pytest.mark.parametrize(
    "add",
    [
        pytest.param(lambda s: s.add_molecules("QN", 5), id="add_molecules"),
        pytest.param(lambda s: s.add_species("QN()", 5), id="add_species"),
        pytest.param(lambda s: s.set_species_count("QN()", 5), id="set_species_count"),
    ],
)
def test_nfsim_adds_copies_to_a_population(data_dir: Path, add) -> None:
    """Five QN added at 0 to the 40 PN: QN reads 5, the five go back to PN at
    kb nE, and PN + QN stays at 45."""
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(_xml(data_dir)) as session:
            session.initialize(seed)
            add(session)
            assert _obs(session) == {"Pop": N0, "Qop": 5, "Qsp": 5, "Rop": 0}
            session.step_to(10.0)
            obs = _obs(session)
            assert obs["Pop"] + obs["Qop"] == N0 + 5
            assert obs["Qsp"] == obs["Qop"]
            total += obs["Pop"]
    _assert_mean(total, *_mean_pn(N0, 5, 10.0))


@pytest.mark.parametrize(
    "take",
    [
        pytest.param(lambda s: s.remove_species("PN()", 10), id="remove_species"),
        pytest.param(lambda s: s.set_species_count("PN()", 30), id="set_species_count"),
    ],
)
def test_nfsim_takes_copies_from_a_population(data_dir: Path, take) -> None:
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(_xml(data_dir)) as session:
            session.initialize(seed)
            take(session)
            assert _obs(session) == {"Pop": 30, "Qop": 0, "Qsp": 0, "Rop": 0}
            session.step_to(10.0)
            obs = _obs(session)
            assert obs["Pop"] + obs["Qop"] == 30
            total += obs["Pop"]
    _assert_mean(total, *_mean_pn(30, 0, 10.0))


def test_nfsim_refuses_to_take_more_copies_than_a_population_holds(data_dir: Path) -> None:
    with bngsim.NfsimSession(_xml(data_dir)) as session:
        session.initialize(1)
        with pytest.raises(bngsim.SimulationError, match=r"requested 41, found 40"):
            session.remove_species("PN()", N0 + 1)
        assert _obs(session)["Pop"] == N0
        session.step_to(1.0)


def test_nfsim_rates_follow_a_population_set_to_zero_and_back(data_dir: Path) -> None:
    """PN set to 0 makes nothing more: with a rate left at 40 copies the rule
    would fire on none and still make QN. The 25 PN added at t = 10 turn into
    QN again, at a rate taken from the 25."""
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(_xml(data_dir)) as session:
            session.initialize(seed)
            session.set_species_count("PN()", 0)
            session.step_to(10.0)
            obs = _obs(session)
            assert (obs["Pop"], obs["Qop"]) == (0, 0)
            session.add_species("PN()", 25)
            assert _obs(session)["Pop"] == session.get_species_count("PN()") == 25
            session.step_to(20.0)
            obs = _obs(session)
            assert obs["Pop"] + obs["Qop"] == 25
            total += obs["Pop"]
    _assert_mean(total, *_mean_pn(25, 0, 10.0))


def test_nfsim_keeps_making_a_population_set_to_zero(data_dir: Path) -> None:
    """QN set to 0 at t = 10 keeps the molecule the rule making QN adds to, so
    PN + QN stays at the PN left then, at every sample after."""
    total, expected, variance = 0.0, 0.0, 0.0
    p = _p_pn(10.0, True)
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(_xml(data_dir)) as session:
            session.initialize(seed)
            session.step_to(10.0)
            session.set_species_count("QN()", 0)
            left = _obs(session)["Pop"]
            result = session.simulate(10.0, 20.0, 21)
            pop, qop = result.observables["Pop"], result.observables["Qop"]
            assert set((pop + qop).tolist()) == {left}
            total += pop[-1]
            expected += left * p
            variance += left * p * (1 - p)
    assert total == pytest.approx(expected, abs=5 * math.sqrt(variance))


def test_nfsim_restores_a_population_saved(data_dir: Path) -> None:
    """Saved at the start and restored at t = 10, every population is back at
    its start, and PN turns into QN from there as from the start."""
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(_xml(data_dir)) as session:
            session.initialize(seed)
            start = _obs(session)
            session.save_concentrations()
            session.step_to(10.0)
            session.restore_concentrations()
            assert _obs(session) == start
            assert session.get_species_count("QN()") == 0
            session.step_to(20.0)
            obs = _obs(session)
            assert obs["Pop"] + obs["Qop"] == N0
            total += obs["Pop"]
    _assert_mean(total, *_mean_pn(N0, 0, 10.0))


def test_nfsim_adds_a_population_nothing_seeds_or_makes(data_dir: Path) -> None:
    """In ``population_type_only_consumed.bngl`` nothing seeds or makes SN, so
    NFsim has no molecule for it: adding 30 makes one holding 30, and the two E
    consume each unit at rate kd on its own."""
    xml = str(data_dir / "nfsim" / "population_type_only_consumed.xml")
    p = math.exp(-0.1 * 2 * 5.0)
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(xml) as session:
            session.initialize(seed)
            assert session.get_species_count("SN()") == 0
            session.add_species("SN()", 30)
            assert _obs(session) == {"Sop": 30, "Ssp": 30}
            assert session.get_molecule_count("SN") == 30
            session.step_to(5.0)
            obs = _obs(session)
            assert obs["Ssp"] == obs["Sop"]
            total += obs["Sop"]
    _assert_mean(total, 30 * p, 30 * p * (1 - p))


def test_nfsim_refuses_a_population_past_the_largest_count(data_dir: Path) -> None:
    """A count past 2**31 - 1 is refused before the edit, so the session goes
    on from the counts it had."""
    room = 2**31 - 1 - N0
    with bngsim.NfsimSession(_xml(data_dir)) as session:
        session.initialize(1)
        with pytest.raises(bngsim.SimulationError, match=r"would pass 2147483647"):
            session.add_species("PN()", room + 1)
        with pytest.raises(bngsim.SimulationError, match=r"would pass 2147483647"):
            session.add_molecules("PN", room + 1)
        assert _obs(session) == {"Pop": N0, "Qop": 0, "Qsp": 0, "Rop": 0}
        session.add_species("PN()", 5)
        session.step_to(1.0)
        obs = _obs(session)
        assert obs["Pop"] + obs["Qop"] == N0 + 5


def test_nfsim_restores_a_population_saved_before_anything_held_it(data_dir: Path) -> None:
    """Saved while nothing holds SN and restored after 30 were added, SN reads
    0 and nothing consumes it; 12 added after are consumed from 12."""
    xml = str(data_dir / "nfsim" / "population_type_only_consumed.xml")
    p = math.exp(-0.1 * 2 * 5.0)
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(xml) as session:
            session.initialize(seed)
            session.save_concentrations()
            session.add_species("SN()", 30)
            session.step_to(1.0)
            session.restore_concentrations()
            assert _obs(session) == {"Sop": 0, "Ssp": 0}
            assert session.get_species_count("SN()") == session.get_molecule_count("SN") == 0
            session.step_to(2.0)
            assert _obs(session) == {"Sop": 0, "Ssp": 0}
            session.add_species("SN()", 12)
            assert _obs(session) == {"Sop": 12, "Ssp": 12}
            session.step_to(7.0)
            total += _obs(session)["Sop"]
    _assert_mean(total, 12 * p, 12 * p * (1 - p))


def test_nfsim_pairs_copies_of_a_population_with_each_other(data_dir: Path) -> None:
    """In ``population_type_dimerizes.bngl`` two PN make a QN at k2 per pair.
    One PN has no pair, so nothing fires; one more makes a pair, which lasts a
    time exponential with mean 1 / k2."""
    xml = str(data_dir / "nfsim" / "population_type_dimerizes.xml")
    seeds, k2 = 400, 0.1
    still = 0
    for seed in range(1, seeds + 1):
        with bngsim.NfsimSession(xml) as session:
            session.initialize(seed)
            session.set_species_count("PN()", 1)
            session.step_to(10.0)
            assert _obs(session) == {"Pop": 1, "Qop": 0}
            session.add_species("PN()", 1)
            assert session.get_species_count("PN()") == 2
            session.step_to(15.0)
            obs = _obs(session)
            assert (obs["Pop"], obs["Qop"]) in {(2, 0), (0, 1)}
            still += obs["Pop"] == 2
    p = math.exp(-k2 * 5.0)
    assert still == pytest.approx(seeds * p, abs=5 * math.sqrt(seeds * p * (1 - p)))
