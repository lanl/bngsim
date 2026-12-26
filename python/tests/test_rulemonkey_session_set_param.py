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


# ── Issue #2193: what the carry keeps besides the pool ─────────────────────
#
# A fixed ($) species is held at its seed amount, which RuleMonkey reads again
# when it loads a state, and a start initialize() left unset seeds again at the
# first segment's start. Both must keep the amounts initialize() seeded, as an
# NfsimSession and BNG2.pl's network SSA do. And a carry whose file does not
# load back must not leave the session stuck.

# A(x) + X(a) -> A(x!1).X(a!1) at k = 0.001 from A0 = 100 A(x) and a fixed
# $X(a) at X0 = 50: Xfree reads 50 at every row (issue #1373's fixture).
FIXED = DATA / "fixed_seed.xml"
# time_switch.xml with its 20000 A(s~0) read from a parameter, A0.
SWITCH_SEEDED = DATA / "time_switch_seeded.xml"


def _xfree(result: bngsim.Result) -> np.ndarray:
    return np.asarray(result.observables["Xfree"], dtype=float).copy()


@pytest.mark.parametrize("session", [bngsim.RuleMonkeySession, bngsim.NfsimSession])
def test_a_fixed_species_stays_at_its_seed_amount_across_a_live_change(session):
    """BNG2.pl's network SSA, setParameter("X0",500) between two simulate
    calls, keeps Xfree at 50. RuleMonkey's load re-read the target, 500, and
    the pool followed it at the first event of the next segment."""
    with session(str(FIXED)) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.set_param("X0", 500.0)
        assert s.get_parameter("X0") == 500.0
        np.testing.assert_array_equal(_xfree(s.simulate(1.0, 2.0, n_points=11)), 50.0)
        # The next initialize() seeds from the value set.
        s.initialize(seed=2)
        np.testing.assert_array_equal(_xfree(s.simulate(0.0, 1.0, n_points=11)), 500.0)


@pytest.mark.parametrize("session", [bngsim.RuleMonkeySession, bngsim.NfsimSession])
def test_clearing_an_override_on_a_live_session_keeps_a_fixed_species(session):
    """X0 = 500 seeds the fixed X(a) at 500: clearing it live keeps 500."""
    with session(str(FIXED)) as s:
        s.set_param("X0", 500.0)
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.clear_param_overrides()
        assert s.get_parameter("X0") == 50.0
        np.testing.assert_array_equal(_xfree(s.simulate(1.0, 2.0, n_points=11)), 500.0)


@pytest.mark.parametrize("t_span", [(0.0, 2.0), (5.0, 7.0)])
def test_an_unset_start_moves_the_seed_state_initialize_made(t_span):
    """initialize() without t_start, then a live set_param of the parameter the
    seed amount reads: the first segment keeps the pool of 20000 wherever it
    starts, bit for bit the run with no change. A first segment from t = 5 used
    to seed again from A0 = 100."""
    t0, t1 = t_span
    runs = []
    for change in (False, True):
        with bngsim.RuleMonkeySession(str(SWITCH_SEEDED)) as s:
            s.initialize(seed=1)
            if change:
                s.set_param("A0", 100.0)
                assert s.get_species_count("A(s~0)") == 20000
            result = s.simulate(t0, t1, n_points=5)
            runs.append((_counts(result), result.solver_stats["n_steps"]))
            if change:
                s.initialize(seed=1)
                assert s.get_species_count("A(s~0)") == 100
    np.testing.assert_array_equal(runs[1][0], runs[0][0])
    assert runs[1][1] == runs[0][1]
    assert runs[0][0][0, 0] == 20000


class _ProxyCore:
    """Forwards to a session's RuleMonkey core, but for the method it overrides."""

    def __init__(self, core):
        self.core = core

    def __getattr__(self, name):
        return getattr(self.core, name)


def test_a_state_file_cut_short_is_refused_before_the_live_session_is_closed():
    """RuleMonkey's save_state reports no error for a file a full disk cut
    short. The carry checks the file before it closes the session: the change
    is refused, and the session goes on as it was."""

    class CuttingCore(_ProxyCore):
        def save_state(self, path):
            self.core.save_state(path)
            text = Path(path).read_bytes()
            Path(path).write_bytes(text[: len(text) // 2])

    runs = []
    for cut in (False, True):
        with bngsim.RuleMonkeySession(str(FIXED)) as s:
            s.initialize(seed=1)
            s.simulate(0.0, 1.0, n_points=2)
            if cut:
                core, s._core = s._core, CuttingCore(s._core)
                with pytest.raises(bngsim.SimulationError, match="could not save.*incomplete"):
                    s.set_param("k", 0.01)
                s._core = core
                assert s.initialized and core.has_session()
                assert s.get_parameter("k") == 0.001
                assert s.current_time == 1.0
            runs.append(_counts(s.simulate(1.0, 2.0, n_points=11)))
    np.testing.assert_array_equal(runs[1], runs[0])


def test_a_carry_that_does_not_load_back_leaves_a_usable_session():
    """A state the core cannot load back used to leave its half-built session
    in the core: initialized read False, but the next set_param raised "Cannot
    set_param during active session" and clear_param_overrides a bare
    RuntimeError. The session is now uninitialized and nothing more."""

    class OldFormatCore(_ProxyCore):
        def load_state(self, path):
            Path(path).write_text("RM_STATE_V1\n")
            return self.core.load_state(path)

    with bngsim.RuleMonkeySession(str(FIXED)) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        core, s._core = s._core, OldFormatCore(s._core)
        with pytest.raises(bngsim.SimulationError, match="could not load.*initialize"):
            s.set_param("X0", 500.0)
        s._core = core
        assert not s.initialized
        assert not core.has_session()
        assert s.get_parameter("X0") == 500.0
        s.set_param("k", 0.002)
        # The change was made, and the amounts the carry pinned do not outlive it.
        s.initialize(seed=1)
        np.testing.assert_array_equal(_xfree(s.simulate(0.0, 1.0, n_points=3)), 500.0)
        s.clear_param_overrides()
        assert s.get_parameter("X0") == 50.0
        np.testing.assert_array_equal(_xfree(s.simulate(1.0, 2.0, n_points=3)), 500.0)


def test_a_save_and_load_after_a_live_change_go_on_as_the_session_would(tmp_path):
    """A snapshot saved and loaded back on the session keeps the fixed species
    where a plain continuation keeps it."""
    runs = []
    for reload in (False, True):
        with bngsim.RuleMonkeySession(str(FIXED)) as s:
            s.initialize(seed=1)
            s.simulate(0.0, 1.0, n_points=2)
            s.set_param("X0", 500.0)
            if reload:
                s.save_state(tmp_path / "state")
                s.load_state(tmp_path / "state")
            runs.append(_counts(s.simulate(1.0, 2.0, n_points=11)))
    np.testing.assert_array_equal(runs[1], runs[0])
    np.testing.assert_array_equal(runs[0][:, 1], 50.0)


def test_load_state_refuses_a_file_cut_short_and_keeps_the_live_session(tmp_path):
    """Half of a state file used to reach RuleMonkey's reader, which could
    crash the process on one before 3.15.0. RuleMonkey refuses it now, but only
    once it has replaced the live session."""
    with bngsim.RuleMonkeySession(str(BIRTH_DEATH)) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.save_state(tmp_path / "state")
        text = (tmp_path / "state").read_bytes()
        (tmp_path / "state").write_bytes(text[: len(text) // 2])
        before = s.get_observable_values()
        with pytest.raises(bngsim.SimulationError, match="incomplete"):
            s.load_state(tmp_path / "state")
        assert s.initialized and s.current_time == 1.0
        np.testing.assert_array_equal(s.get_observable_values(), before)


def test_a_load_state_rulemonkey_refuses_leaves_no_half_built_session(tmp_path):
    """RuleMonkey replaces the live session before it reads the file. A state
    of another model, refused for its schema, left a session at t = 1 that
    still read initialized, and whose next simulate ran from the seed state at
    t = 0."""
    with bngsim.RuleMonkeySession(str(BIRTH_DEATH)) as other:
        other.initialize(seed=1)
        other.save_state(tmp_path / "other")
    with bngsim.RuleMonkeySession(str(FIXED)) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        with pytest.raises(bngsim.SimulationError, match="fingerprint"):
            s.load_state(tmp_path / "other")
        assert not s.initialized
        assert not s._core.has_session()
        with pytest.raises(bngsim.SimulationError, match="not initialized"):
            s.simulate(1.0, 2.0, n_points=2)


@pytest.mark.parametrize("model", [BIRTH_DEATH, DATA / "time_switch.xml"], ids=lambda p: p.stem)
def test_a_damaged_state_is_refused_by_name_and_leaves_no_session(tmp_path, model):
    """A molecule count of -1 in a file that ends with END. RuleMonkey's reader
    raised a ValueError of one word on it before 3.15.0, and the session was
    left half built, so simulate ran from the seed state at t = 0. The error now
    names the fault and the file: the caller's, also where the model reads the
    clock and the core is given a copy with its time set back."""
    state = tmp_path / "state"
    with bngsim.RuleMonkeySession(str(model)) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.save_state(state)
        lines = state.read_text().split("\n")
        lines[5] = "-1"  # the pool's molecule count, after the five header lines
        state.write_text("\n".join(lines))
        with pytest.raises(bngsim.SimulationError) as caught:
            s.load_state(state)
        assert f"State file '{state}': the molecule count is -1" in str(caught.value)
        assert not s.initialized
        assert not s._core.has_session()


def test_a_state_may_end_with_white_space_after_its_end(tmp_path):
    with bngsim.RuleMonkeySession(str(BIRTH_DEATH)) as s:
        s.initialize(seed=1)
        s.simulate(0.0, 1.0, n_points=2)
        s.save_state(tmp_path / "state")
        text = (tmp_path / "state").read_bytes()
        (tmp_path / "state").write_bytes(text.rstrip() + b" \t\r\n\n")
        s.load_state(tmp_path / "state")
        assert s.current_time == 1.0


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_save_state_reports_a_file_a_full_disk_cut_short(tmp_path):
    """/dev/full fails every write with ENOSPC. RuleMonkey checks its stream
    before the last buffer is flushed, so a state that fits in one buffer (one
    A(s~0) and the random stream's state, about 6 kB) went unreported."""
    full = tmp_path / "state"
    full.symlink_to("/dev/full")
    with bngsim.RuleMonkeySession(str(DATA / "drifting_flip.xml")) as s:
        s.initialize(seed=1)
        with pytest.raises(bngsim.SimulationError, match="save_state failed"):
            s.save_state(full)
        assert s.initialized
