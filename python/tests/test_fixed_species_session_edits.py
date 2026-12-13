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

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
XML = str(DATA / "fixed_species_state_changed.xml")
# A(x) + X(a) -> A(x!1).X(a!1) from 100 A(x) and a fixed $X(a) at X0 = 50,
# read by Xfree.
FIXED_SEED = str(DATA / "fixed_seed.xml")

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


@pytest.mark.parametrize("engine", ENGINES)
def test_a_live_change_of_the_seed_parameter_keeps_the_count_held(engine):
    """After an edit to 30, set_param of the parameter the seed amount reads
    moves only the next initialize(), as before an edit."""
    with getattr(bngsim, engine)(FIXED_SEED) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.set_species_count("X(a)", 30)
        s.set_param("X0", 500.0)
        xfree = s.simulate(1.0, 2.0, n_points=11).observables["Xfree"]
        np.testing.assert_array_equal(np.asarray(xfree, dtype=float), 30.0)
        s.initialize(seed=2)
        xfree = s.simulate(0.0, 1.0, n_points=11).observables["Xfree"]
        np.testing.assert_array_equal(np.asarray(xfree, dtype=float), 500.0)


@pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)
def test_a_state_loaded_in_another_session_holds_its_count(tmp_path):
    """A RuleMonkey state saved after an edit to 30 holds 30 when another
    session, seeded at 500, loads it; that session's next initialize() seeds
    500 again. RuleMonkey's load read the loading session's seed amount."""
    with bngsim.RuleMonkeySession(FIXED_SEED) as a:
        a.initialize(seed=1)
        a.simulate(0.0, 1.0, n_points=2)
        a.set_species_count("X(a)", 30)
        a.save_state(tmp_path / "state")
    with bngsim.RuleMonkeySession(FIXED_SEED) as b:
        b.set_param("X0", 500.0)
        b.initialize(seed=2)
        b.load_state(tmp_path / "state")
        xfree = b.simulate(1.0, 2.0, n_points=11).observables["Xfree"]
        np.testing.assert_array_equal(np.asarray(xfree, dtype=float), 30.0)
        b.initialize(seed=3)
        xfree = b.simulate(0.0, 1.0, n_points=11).observables["Xfree"]
        np.testing.assert_array_equal(np.asarray(xfree, dtype=float), 500.0)


@pytest.mark.skipif(not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in")
def test_two_fixed_species_of_one_type_are_held_apart_after_an_edit():
    """NFsim holds $C(s~0) 100 and $C(s~1) 50 apart: an edit of one moves its
    count alone."""
    with bngsim.NfsimSession(str(DATA / "fixed_species_two_of_a_type.xml")) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.set_species_count("C(s~1)", 20)
        result = s.simulate(1.0, 10.0, n_points=10)
        np.testing.assert_array_equal(np.asarray(result.observables["C0"], dtype=float), 100.0)
        np.testing.assert_array_equal(np.asarray(result.observables["C1"], dtype=float), 20.0)


@pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)
@pytest.mark.parametrize(
    "refused",
    [lambda s: s.add_molecules("Nope", 1), lambda s: s.remove_species("A(s~0)", 10**9)],
    ids=["add-molecules", "remove-species"],
)
def test_a_refused_edit_leaves_an_unset_start_unset(refused):
    """initialize() without t_start leaves a clock model's start to the first
    segment. An edit RuleMonkey refuses changes nothing, so the first segment
    still sets the start; add_molecules and remove_species took it from the
    segment before the call (found in review of issue #2327)."""
    with bngsim.RuleMonkeySession(str(DATA / "time_switch.xml")) as s:
        s.initialize(seed=1)
        with pytest.raises(bngsim.SimulationError):
            refused(s)
        result = s.simulate(5.0, 7.0, n_points=3)
        np.testing.assert_array_equal(result.time, [5.0, 6.0, 7.0])


@pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)
def test_an_edit_that_cannot_move_a_fixed_species_skips_the_count(monkeypatch):
    """The hold counts each fixed species over the whole pool, which in a pool
    of 40000 molecules took longer than the edit. An edit of another type, or
    of a complex, cannot move a fixed species (one free molecule), so it does
    not count; Xfree stays held at 50 all the same."""

    def count(self):
        raise AssertionError("counted the fixed species")

    with bngsim.RuleMonkeySession(FIXED_SEED) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        monkeypatch.setattr(bngsim.RuleMonkeySession, "_hold_fixed_species", count)
        s.add_species("A(x)", 10)
        s.add_molecules("A", 10)
        s.add_species("A(x!1).X(a!1)", 5)
        s.remove_species("A(x!1).X(a!1)", 5)
        s.set_species_count("A(x)", 40)
        monkeypatch.undo()
        xfree = s.simulate(1.0, 2.0, n_points=11).observables["Xfree"]
        np.testing.assert_array_equal(np.asarray(xfree, dtype=float), 50.0)
