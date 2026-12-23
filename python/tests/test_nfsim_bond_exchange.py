"""A rule that breaks a bond and gives its site a new one makes both changes.

NFsim applies a rule's changes reactant by reactant. Where the free molecule is
the first reactant, as in ``Z(l) + A(b!1).B(a!1) -> Z(l!1).A(b!1) + B(a)``, it
came to the new bond while A's site still held the old one, and it leaves out a
bond whose site is occupied. The rule then broke A-B and never made Z-A, with no
error. The same rule with the reactants in the other order ran right.

``tests/data/nfsim/bonds_moved_to_a_first_reactant.bngl`` has that rule, one that
puts a fourth X into a ring of three, and one that puts W into a chain of P. Each
starts with 20 complexes and 40 free molecules, and nothing else happens to
them, so after n firings of a rule every count follows from n: that must hold in
every run. The mean of n is compared with the exact one, which allows five
standard errors over 200 seeds.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

XML = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "data"
    / "nfsim"
    / "bonds_moved_to_a_first_reactant.xml"
)
SEEDS = range(1, 201)


@pytest.fixture(scope="module")
def ends() -> dict[str, np.ndarray]:
    """Each observable at t = 1, by seed."""
    rows = []
    with bngsim.NfsimSession(str(XML)) as session:
        for seed in SEEDS:
            session.initialize(seed=seed)
            result = session.simulate(0, 1, n_points=2)
            rows.append(np.asarray(result.observables)[-1])
    return dict(zip(result.observable_names, np.array(rows).T, strict=True))


def test_each_firing_makes_every_bond_it_should(ends):
    fired = 40 - ends["FreeZ"]
    np.testing.assert_array_equal(ends["AB"], 20 - fired)
    np.testing.assert_array_equal(ends["FreeB"], fired)
    np.testing.assert_array_equal(ends["AZ"], fired)

    fired = 40 - ends["FreeX"]
    np.testing.assert_array_equal(ends["OpenX"], 0)  # no ring is left open
    np.testing.assert_array_equal(ends["Ring4"], 4 * fired)

    fired = 40 - ends["FreeW"]
    np.testing.assert_array_equal(ends["PW"], fired)
    np.testing.assert_array_equal(ends["HalfW"], 0)


@pytest.mark.parametrize(("free", "k"), [("FreeZ", 0.02), ("FreeX", 0.06), ("FreeW", 0.02)])
def test_the_rules_fire_at_their_rate(ends, free, k):
    """n firings leave 20 - n complexes and 40 - n free molecules. The ring
    matches its rule in three ways, all of which make the same ring of four."""
    from scipy.linalg import expm

    n = np.arange(21)
    out = k * (20 - n) * (40 - n)
    p = expm(np.diag(-out) + np.diag(out[:-1], -1))[:, 0]
    mean = p @ n
    error = np.sqrt((p @ n**2 - mean**2) / len(SEEDS))
    assert abs((40 - ends[free]).mean() - mean) < 5 * error
