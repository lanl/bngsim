"""method="nf": a fixed ($) species is held as a species, not by its molecule
type (issue #2310).

NFsim marked a fixed species' molecule type fixed, and after each firing put
the type back at the species' count: it counted the free molecules of the type
in any state, made new ones, and took out free ones in any state when there
were more. A second fixed species of the type overwrote the first's count. The
new molecules came from NFsim's pool, which hands back a molecule a rule took
out in the states it had then, so they were in the default state only while
the pool had none. Each fixture below ran with no error and a wrong answer; the
numbers before the fix are in its .bngl.

bngsim/carry-fixed-species-by-species holds each fixed species: the free
molecules of its type in exactly its states (those of equivalent components
compared as a multiset), made in those states and taken out only when they are
over the count. A held species is checked at its count at every sample time of
every seed; what the rules make of it is checked against a closed form.

``add_molecules`` had the pool's fault too: it is checked at the end.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import NfsimSession, SimulationError

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

T_END = 10.0
N_POINTS = 11
N_SEEDS = 200


def _xml(data_dir: Path, name: str) -> str:
    return str(data_dir / "nfsim" / f"{name}.xml")


@functools.cache
def _runs(xml: str, n_seeds: int, bscb: bool = True) -> dict[str, np.ndarray]:
    """Each observable, seeds x sample times, and each seed's event count."""
    rows: list[dict[str, np.ndarray]] = []
    events = []
    with NfsimSession(xml, block_same_complex_binding=bscb) as nf:
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            result = nf.simulate(0.0, T_END, N_POINTS)
            names = result.observable_names
            rows.append({k: np.asarray(result.observables[k], float) for k in names})
            events.append(float(result.solver_stats["n_steps"]))
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out["events"] = np.asarray(events)
    return out


def _within_5_se(values: np.ndarray, expected: float) -> bool:
    se = float(values.std(ddof=1) / math.sqrt(values.size))
    return abs(float(values.mean()) - expected) < 5 * se


def test_a_rule_that_changes_the_fixed_species_does_not_drain_it(data_dir: Path) -> None:
    # $C(s~0) 100, C(s~0) -> C(s~1) at 0.05. Before: C0 61.1 at t = 10.
    runs = _runs(_xml(data_dir, "fixed_species_state_changed"), N_SEEDS)
    assert np.all(runs["C0"] == 100)
    # C(s~1) is made at 0.05*100 = 5 per unit time from C0 held at 100:
    # Poisson with mean 50 at t = 10 (38.9 before).
    assert _within_5_se(runs["C1"][:, -1], 5.0 * T_END), runs["C1"][:, -1].mean()


def test_free_molecules_of_its_type_in_other_states_are_left_alone(data_dir: Path) -> None:
    # $C(s~0) 100 beside a seeded C(s~1) 50, C(s~0) -> C(s~1) at 0.05,
    # C(s~1) -> 0 at 0.1 and 0 -> C(s~2) at 5. Before: the first firing took
    # the 50 C(s~1) out, each C(s~2) made was taken out again, and C0 fell
    # (61.0 at t = 10). C(s~1) is made at 5 and deleted at 0.1 each, so its
    # mean stays at 5/0.1 = 50, where it starts; C(s~2) is Poisson with mean 5*t.
    runs = _runs(_xml(data_dir, "fixed_species_beside_other_states"), N_SEEDS)
    assert np.all(runs["C0"] == 100)
    times = np.linspace(0.0, T_END, N_POINTS)
    for i in (1, N_POINTS - 1):
        assert _within_5_se(runs["C1"][:, i], 50.0), (times[i], runs["C1"][:, i].mean())
        assert _within_5_se(runs["C2"][:, i], 5.0 * times[i]), (times[i], runs["C2"][:, i].mean())


def test_two_fixed_species_of_one_type_are_each_held(data_dir: Path) -> None:
    # $C(s~0) 100 and $C(s~1) 50, turned into each other. Before: one count for
    # the type (50, the last read), and C0 31.9, C1 18.1 at t = 10.
    runs = _runs(_xml(data_dir, "fixed_species_two_of_a_type"), N_SEEDS)
    assert np.all(runs["C0"] == 100)
    assert np.all(runs["C1"] == 50)
    # Both rules fire, about 5 + 1 times per unit time.
    assert np.all(runs["events"] > 0)


def test_a_fixed_species_not_in_the_default_state_is_put_back_in_its_state(
    data_dir: Path,
) -> None:
    # $C(b,s~1) 100, bound by A(c) 200 at 0.001 and let go at 0.1; no rule
    # changes C's state. Before: a bound C was put back as C(b,s~0), which no
    # rule binds: free C(s~1) 44.6 and AC 55.4 at t = 10.
    runs = _runs(_xml(data_dir, "fixed_species_not_in_the_default_state"), N_SEEDS)
    assert np.all(runs["C1free"] == 100)
    assert np.all(runs["C0free"] == 0)
    # Each A is bound with probability 0.5*(1 - exp(-0.2*t)): on at 0.001*100,
    # off at 0.1. AC is binomial with mean 100*(1 - exp(-2)) = 86.5 at t = 10.
    expected = 200 * 0.5 * (1.0 - math.exp(-0.2 * T_END))
    assert _within_5_se(runs["AC"][:, -1], expected), runs["AC"][:, -1].mean()


def test_a_fixed_species_with_equivalent_sites_is_held_in_either_order(data_dir: Path) -> None:
    # $C(s~0,s~1) 100; C(s~0,s~1) -> C(s~1,s~1) at 0.05, and either s~1 of a
    # C(s~1,s~1) turned back at 0.2. Half the C(s~0,s~1) the second rule makes
    # hold their states as (s~1, s~0): the same species. Before: C01 89.2 at
    # t = 10, the run it makes with no $ at all.
    runs = _runs(_xml(data_dir, "fixed_species_symmetric_sites"), N_SEEDS)
    assert np.all(runs["C01"] == 100)
    assert np.all(runs["C00"] == 0)
    # Made at 5, each turned back at 2*0.2: C11 is Poisson with mean
    # 12.5*(1 - exp(-0.4*t)), 12.27 at t = 10.
    expected = 12.5 * (1.0 - math.exp(-0.4 * T_END))
    assert _within_5_se(runs["C11"][:, -1], expected), runs["C11"][:, -1].mean()


@pytest.mark.parametrize(
    ("name", "held"),
    [
        ("fixed_species_state_changed", {"C0": 100}),
        ("fixed_species_beside_other_states", {"C0": 100}),
        ("fixed_species_two_of_a_type", {"C0": 100, "C1": 50}),
        ("fixed_species_not_in_the_default_state", {"C1free": 100, "C0free": 0}),
        ("fixed_species_symmetric_sites", {"C01": 100, "C00": 0}),
    ],
)
def test_a_fixed_species_is_held_without_complex_bookkeeping(
    data_dir: Path, name: str, held: dict[str, int]
) -> None:
    # With block_same_complex_binding=False and no Species observable the
    # System keeps no complexes, and the top-up takes another path through
    # the observables. The symmetric fixture's Species observables keep them.
    runs = _runs(_xml(data_dir, name), 20, bscb=False)
    for observable, count in held.items():
        assert np.all(runs[observable] == count), observable
    assert np.all(runs["events"] > 0)


@pytest.mark.parametrize(
    ("fixture", "species", "why"),
    [
        # $A(a!1,b!1,s~0): a molecule bonded to itself. The top-up counts and
        # makes free molecules, so it cannot hold it. Before: 100 unbonded
        # A(s~0) were put back at the first firing (A0 191 at t = 1).
        ("fixed_species_with_a_bond", "A(a!1,b!1,s~0)", "has a bond"),
        # $P() 100 of a population type: one molecule carries the whole
        # count, and the top-up counts molecules. Before: P() -> B() drained
        # it to 62 at t = 10 (seed 1), where the network holds it at 100.
        ("fixed_species_of_a_population_type", "P()", "population molecule type"),
    ],
)
def test_a_fixed_species_the_top_up_cannot_hold_is_refused(
    data_dir: Path, fixture: str, species: str, why: str
) -> None:
    with (
        NfsimSession(_xml(data_dir, fixture)) as nf,
        pytest.raises(SimulationError) as err,
    ):
        nf.initialize(seed=1)
    text = " ".join(str(err.value).split())
    assert species in text and why in text, text


def test_add_molecules_adds_them_in_the_default_state(data_dir: Path) -> None:
    # The 20 C(s~1) are deleted at 100 each: all gone by t = 1. NFsim keeps
    # them to hand back, and add_molecules("C", 5) added five C(s~1).
    with NfsimSession(_xml(data_dir, "add_molecules_after_deletion")) as nf:
        nf.initialize(seed=1)
        nf.step_to(1.0)
        assert nf.get_species_count("C(s~1)") == 0
        nf.add_molecules("C", 5)
        assert nf.get_species_count("C(s~0)") == 5
        assert nf.get_species_count("C(s~1)") == 0
        values = dict(zip(nf.get_observable_names(), nf.get_observable_values(), strict=True))
        assert values == {"C0": 5.0, "C1": 0.0}
