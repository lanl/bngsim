"""Issue #1482: ``RuleMonkeySession.set_param`` after ``initialize``.

RuleMonkey takes a parameter only while no session is live ("Cannot set_param
during active session"), so a protocol that equilibrates and then changes a
parameter could not run on ``nf_exact``. Its ``save_state``/``load_state``
carries a pool across a parameter change, and the session now does that itself:
it saves its state, closes, takes the value, and loads the state back. The pool,
the clock, the event count and the random stream go across, as they do for an
``NfsimSession``'s ``set_param`` after ``initialize``.

Oracles: the closed form of a birth-death process whose synthesis is switched on
mid-run, the save/new session/set/load route the session replaces, seed for
seed, and a change of a parameter to the value it has, which must leave the
trajectory as it was, bit for bit.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
# A() -> 0 at kdeg = 0.7, 0 -> A() at kp = 0 at load, 5000 A() (GH #854).
BIRTH_DEATH = DATA / "zero_order_switchable_rate.xml"
# X and Y bind and X is phosphorylated, with bonds (the session tests' model).
SIMPLE = DATA / "simple_system.xml"
# A(s~0) -> A(s~1) at if(time()>=6, k, 0), k = 0.5, 20000 A(s~0): a model whose
# functions read the clock, which the session runs on elapsed time (issue #1063).
SWITCH = DATA / "time_switch.xml"


def _has_rulemonkey() -> bool:
    try:
        from bngsim._bngsim_core import HAS_RULEMONKEY

        return bool(HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")


def _counts(result: bngsim.Result) -> np.ndarray:
    return np.asarray(result.observables, dtype=float).copy()


@pytest.mark.parametrize("session", [bngsim.RuleMonkeySession, bngsim.NfsimSession])
def test_a_parameter_set_after_initialize_holds_from_then_on(session):
    """Synthesis switched on at t = 1 of a pure death from 5000: A(1) is
    Binomial(5000, e^-0.7) and A(2) adds Poisson(kp/kdeg (1 - e^-0.7)) to the
    survivors of the first segment, which the second starts from."""
    kdeg, kp, n0, seeds = 0.7, 3500.0, 5000, range(1, 201)
    a1, a2 = [], []
    with session(str(BIRTH_DEATH)) as s:
        for seed in seeds:
            # One session for every replicate, as a protocol replay runs them:
            # the last one's change is cleared on its live session first.
            s.clear_param_overrides()
            s.initialize(seed=seed)
            first = _counts(s.simulate(0.0, 1.0, n_points=2))
            s.set_param("kp", kp)
            assert s.get_parameter("kp") == kp
            second = _counts(s.simulate(1.0, 2.0, n_points=2))
            # The pool goes across the change as it was.
            np.testing.assert_array_equal(second[0], first[-1])
            a1.append(first[-1, 0])
            a2.append(second[-1, 0])
    q1, q2 = math.exp(-kdeg), math.exp(-2 * kdeg)
    born = kp / kdeg * (1 - q1)
    for got, mean, var in (
        (a1, n0 * q1, n0 * q1 * (1 - q1)),
        (a2, n0 * q2 + born, n0 * q2 * (1 - q2) + born),
    ):
        z = (np.mean(got) - mean) / math.sqrt(var / len(got))
        assert abs(z) < 4.5, (np.mean(got), mean, z)


def test_it_matches_saving_the_state_and_loading_it_into_a_new_session(tmp_path):
    """The route the session takes, written out: save, a second session on the
    same XML, set_param there, load. Seed for seed, the same trajectory."""
    for seed in range(1, 11):
        with bngsim.RuleMonkeySession(str(BIRTH_DEATH)) as s:
            s.initialize(seed=seed)
            s.simulate(0.0, 1.0, n_points=2)
            s.save_state(tmp_path / "state")
            s.set_param("kp", 3500.0)
            live = s.simulate(1.0, 2.0, n_points=11)
        with bngsim.RuleMonkeySession(str(BIRTH_DEATH)) as s:
            s.set_param("kp", 3500.0)
            s.load_state(tmp_path / "state")
            loaded = s.simulate(1.0, 2.0, n_points=11)
        np.testing.assert_array_equal(_counts(live), _counts(loaded))
        assert live.solver_stats["n_steps"] == loaded.solver_stats["n_steps"]


@pytest.mark.parametrize("xml, name", [(BIRTH_DEATH, "kdeg"), (SIMPLE, "kon")])
def test_setting_a_parameter_to_its_value_changes_nothing(xml, name):
    """The pool, the clock, the event count and the random stream all go across:
    the trajectory goes on bit for bit as if nothing had been set, and the seed
    still reads the one initialize used."""
    for seed in range(1, 6):
        runs = []
        for change in (False, True):
            with bngsim.RuleMonkeySession(str(xml)) as s:
                s.initialize(seed=seed)
                s.simulate(0.0, 1.0, n_points=2)
                if change:
                    s.set_param(name, s.get_parameter(name))
                    assert s.current_time == 1.0
                    assert s.seed == seed
                after = s.simulate(1.0, 2.0, n_points=11)
                runs.append((_counts(after), after.solver_stats["n_steps"], after.seed))
        np.testing.assert_array_equal(runs[1][0], runs[0][0])
        assert runs[1][1:] == runs[0][1:]


@pytest.mark.parametrize("session", [bngsim.RuleMonkeySession, bngsim.NfsimSession])
def test_a_seed_amount_the_parameter_reaches_does_not_move_the_live_pool(session):
    """``Ntot = 100*scale`` seeds A(b) and B(b): after initialize, setting scale
    moves Ntot but not the molecules the session already has."""
    with session(str(DATA / "switchable_rate.xml")) as s:
        s.initialize(seed=1)
        s.set_param("scale", 0.5)
        assert s.get_parameter("Ntot") == 50.0
        assert s.get_species_count("A(b)") == s.get_species_count("B(b)") == 100


def test_an_unknown_parameter_leaves_the_live_session_as_it_was():
    with bngsim.RuleMonkeySession(str(SIMPLE)) as s:
        s.initialize(seed=3)
        first = _counts(s.simulate(0.0, 1.0, n_points=2))
        with pytest.raises(bngsim.ParameterError, match="no_such_parameter"):
            s.set_param("no_such_parameter", 1.0)
        assert s.initialized
        assert s.current_time == 1.0
        np.testing.assert_array_equal(s.get_observable_values(), first[-1])
        second = _counts(s.simulate(1.0, 2.0, n_points=2))
    np.testing.assert_array_equal(second[0], first[-1])


def test_clear_param_overrides_on_a_live_session():
    """Synthesis on, then cleared back to kp = 0 mid-run: the count only falls
    from there, from where the first segment left it."""
    with bngsim.RuleMonkeySession(str(BIRTH_DEATH)) as s:
        s.initialize(seed=5)
        s.set_param("kp", 3500.0)
        first = _counts(s.simulate(0.0, 1.0, n_points=2))
        s.clear_param_overrides()
        assert s.get_parameter("kp") == 0.0
        second = _counts(s.simulate(1.0, 2.0, n_points=51))[:, 0]
    assert second[0] == first[-1, 0]
    assert np.all(np.diff(second) <= 0) and second[-1] < second[0]


def test_a_session_on_elapsed_time_keeps_its_start_across_a_change():
    """A model whose functions read the clock runs on time elapsed since the
    session's start, which a parameter (``__bngsim_t0``) holds. A change keeps
    the clock on model time, and clearing the caller's overrides does not clear
    the start: the switch at t = 6 stays on after it."""
    with bngsim.RuleMonkeySession(str(SWITCH)) as s:
        s.initialize(seed=11, t_start=5.0)
        on = _counts(s.simulate(5.0, 7.0, n_points=3))[:, 0]
        assert on[0] == on[1] == 20000 and on[2] < on[1]
        s.set_param("k", 0.0)
        assert s.current_time == s.evaluate("time()") == 7.0
        off = _counts(s.simulate(7.0, 8.0, n_points=3))[:, 0]
        np.testing.assert_array_equal(off, on[-1])
        s.clear_param_overrides()
        assert s.get_parameter("k") == 0.5
        assert s.current_time == s.evaluate("time()") == 8.0
        again = _counts(s.simulate(8.0, 9.0, n_points=2))[:, 0]
    assert again[0] == off[-1] and again[-1] < again[0]
