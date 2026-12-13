"""A session edit of a fixed ($) species sets the count held from then on
(issue #2327).

On the network, a fixed species keeps a value an action gives it: rules do not
change it, but ``set_concentration`` does, as BNG2.pl's ``setConcentration``
does. Both network-free engines held a fixed species at its seeded count and
put an edited one back there at the next event, with no error:
``set_species_count("C(s~0)", 50)`` on ``$C(s~0) 100`` read 100 again at
t = 1. The edits now set the count held, and so does a restore of a saved
state, to the count the state holds.

The model is ``$C(s~0) 100`` with ``C(s~0) -> C(s~1) 0.05`` (issue #2310's
fixture). A held species is checked at its count at every sample time, which
the top-up after each event makes exact.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import numpy as np
import pytest

XML = str(
    Path(__file__).resolve().parents[2]
    / "tests"
    / "data"
    / "nfsim"
    / "fixed_species_state_changed.xml"
)

ENGINES = [
    pytest.param(
        "NfsimSession",
        marks=pytest.mark.skipif(
            not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
        ),
    ),
    pytest.param(
        "RuleMonkeySession",
        marks=pytest.mark.skipif(
            not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
        ),
    ),
]


def _c0(result: bngsim.Result) -> np.ndarray:
    return np.asarray(result.observables["C0"], dtype=float)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("edit", "held"),
    [
        (lambda s: s.set_species_count("C(s~0)", 50), 50),
        (lambda s: s.set_species_count("C(s~0)", 150), 150),
        (lambda s: s.add_species("C(s~0)", 20), 120),
        (lambda s: s.remove_species("C(s~0)", 30), 70),
        (lambda s: s.add_molecules("C", 20), 120),  # C's default state is s~0
    ],
    ids=["set-down", "set-up", "add", "remove", "add-molecules"],
)
def test_an_edit_of_a_fixed_species_sets_the_count_held(engine, edit, held):
    """The count an edit leaves is held at every sample after it, and the next
    initialize() seeds the seeded count again. Before, every sample read 100."""
    with getattr(bngsim, engine)(XML) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        edit(s)
        np.testing.assert_array_equal(_c0(s.simulate(1.0, 10.0, n_points=10)), held)
        s.initialize(seed=2)
        np.testing.assert_array_equal(_c0(s.simulate(0.0, 10.0, n_points=11)), 100.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_edit_of_another_species_leaves_the_fixed_one_held(engine):
    """C(s~1) is a species of its own: adding some moves nothing held."""
    with getattr(bngsim, engine)(XML) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.add_species("C(s~1)", 10)
        np.testing.assert_array_equal(_c0(s.simulate(1.0, 10.0, n_points=10)), 100.0)


def _save_and_restore(engine: str, tmp_path: Path):
    """Save and restore calls for *engine*, and the session time after the
    restore: a restore of saved concentrations leaves NFsim's clock where it
    is (at 2), and a RuleMonkey state carries its own time (1)."""
    if engine == "NfsimSession":
        return (
            lambda s: s.save_concentrations("a"),
            lambda s: s.restore_concentrations("a"),
            2.0,
        )
    state = tmp_path / "state"
    return (lambda s: s.save_state(state), lambda s: s.load_state(state), 1.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_restored_state_holds_the_count_it_holds(engine, tmp_path):
    """A state saved at 100 and restored after an edit to 50 is held at 100:
    the count held is the state's, not the edit's."""
    save, restore, t = _save_and_restore(engine, tmp_path)
    with getattr(bngsim, engine)(XML) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        save(s)
        s.set_species_count("C(s~0)", 50)
        np.testing.assert_array_equal(_c0(s.simulate(1.0, 2.0, n_points=2)), 50.0)
        restore(s)
        assert s.get_species_count("C(s~0)") == 100
        np.testing.assert_array_equal(_c0(s.simulate(t, t + 9.0, n_points=10)), 100.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_add_molecules_of_an_unknown_type_raises_simulation_error(engine):
    """Both sessions raise SimulationError for an edit the engine refuses.
    RuleMonkey's add_molecules let the core's RuntimeError through (found in
    review of issue #2327, whose hold step runs after it)."""
    with getattr(bngsim, engine)(XML) as s:
        s.initialize(seed=1)
        with pytest.raises(bngsim.SimulationError, match="add_molecules failed"):
            s.add_molecules("Nope", 5)
