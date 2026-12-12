"""method="nfsim": no rate is checked at a count the system is never in (issue #2236).

NFsim counts molecules into the observables one at a time, and each count
recomputed every rate that reads that observable. ``FunctionalRxnClass`` stops
the run at a negative rate, so a rate law that is negative at some count
between the state before and the state after was refused, though no state the
model is in has it negative:

* setup counts the seed molecules in (``B() -> 0`` at ``kb*(A - thr)``, with
  A = 100 and thr = 50, +5 for the whole run, was refused at A = 1);
* a restore takes every molecule out before setup counts the saved ones back,
  so the same model with thr = 1 started but could not be restored;
* ``add_species``, ``remove_species``, ``set_species_count`` and
  ``add_molecules`` add or take out their molecules one at a time.

Within one molecule the observables are counted one after another too, so a
rate written as a difference of two of them (``kb*(Xtot - Xu)``, the count of
X(s~P)) was negative between the two whenever no X was phosphorylated.

The vendored NFsim holds those updates now (RuleWorld/nfsim#162, fixed by
#166), as it holds them while a firing is applied (RuleWorld/nfsim#117), and the
host holds them
for a session edit. A rate negative at the state the model is in is still
refused.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import NfsimSession, SimulationError


def _has_nfsim() -> bool:
    return getattr(bngsim, "HAS_NFSIM", False)


pytestmark = pytest.mark.skipif(not _has_nfsim(), reason="NFsim not compiled in")

# kb*(A - thr), A = 100 and constant: B decays at kb*(100 - thr) per molecule.
THRESHOLD = "rate_negative_below_the_seed_count.xml"
# kb*(Xtot - Xu) and kb*(Xtot - Xu_last): kb times the count of X(s~P).
DIFFERENCE = "rate_reads_a_difference_of_observables.xml"
# #2235's fixture: A() -> 0 at k1 = 1 beside B() -> 0 at kb*(A - thr).
GOES_NEGATIVE = "rate_goes_negative.xml"


def _xml(data_dir: Path, name: str) -> str:
    return str(data_dir / "nfsim" / name)


def _observables(nf: NfsimSession) -> dict[str, float]:
    return dict(zip(nf.get_observable_names(), nf.get_observable_values(), strict=True))


def _refused_for_a_negative_rate(err: BaseException, value: str | None = None) -> bool:
    """NFsim's own refusal, which the host relays from NFsim's log, and the
    rate's value there if *value* is given. A refusal after setup used to say
    "quitting" and nothing more."""
    text = " ".join(str(err).split())
    if "| NFsim log:" not in text or "evaluates to a value less than zero" not in text:
        return False
    return value is None or f"Function currently evaluates to: {value} " in text


# ─── Setup ─────────────────────────────────────────────────────────────────────


@functools.cache
def _b_at_half(xml: str, thr: float, n_seeds: int) -> tuple[float, ...]:
    values = []
    with NfsimSession(xml) as nf:
        nf.set_param("thr", thr)
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            values.append(float(nf.simulate(0.0, 0.5, 2).observables["B"][-1]))
    return tuple(values)


def test_the_issues_model_runs_at_its_rate(data_dir: Path) -> None:
    # Before: refused at setup, "here -4.9", g() at A = 1.
    b = np.asarray(_b_at_half(_xml(data_dir, THRESHOLD), 50.0, 1000))
    expected = 1000.0 * math.exp(-0.1 * (100 - 50) * 0.5)  # 82.085
    se = float(b.std(ddof=1) / math.sqrt(b.size))
    assert abs(b.mean() - expected) < 5 * se, (b.mean(), expected, se)
    # Each B decays on its own at rate 5: B(0.5) is binomial, 1000 trials.
    p = expected / 1000.0
    # 5 standard errors of a variance from 1000 runs, sqrt(2/999) each.
    assert b.var(ddof=1) == pytest.approx(1000 * p * (1 - p), rel=0.23)


@pytest.mark.parametrize("thr", [1.01, 2.0, 50.0, 99.0])
def test_a_rate_positive_at_the_start_runs_wherever_it_crosses_zero_below(
    data_dir: Path, thr: float
) -> None:
    # The issue's sweep: each of these was refused at setup; 0 to 1 ran.
    b = np.asarray(_b_at_half(_xml(data_dir, THRESHOLD), thr, 200))
    expected = 1000.0 * math.exp(-0.1 * (100 - thr) * 0.5)
    se = float(b.std(ddof=1) / math.sqrt(b.size))
    assert abs(b.mean() - expected) < 5 * max(se, 0.05), (thr, b.mean(), expected)


def test_a_rate_zero_at_the_start_runs_and_fires_nothing(data_dir: Path) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.set_param("thr", 100.0)
        nf.initialize(seed=1)
        result = nf.simulate(0.0, 10.0, 11)
    assert np.all(np.asarray(result.observables["B"]) == 1000)


@pytest.mark.parametrize("thr", [101.0, 1000.0])
def test_a_rate_negative_at_the_start_is_still_refused_at_setup(
    data_dir: Path, thr: float
) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.set_param("thr", thr)
        with pytest.raises(SimulationError, match="setup failed") as err:
            nf.initialize(seed=1)
    # At A = 100, where the model starts: before, NFsim refused it at A = 1.
    assert _refused_for_a_negative_rate(err.value, f"{0.1 * (100 - thr):g}")


def test_a_difference_of_observables_starts(data_dir: Path) -> None:
    # Xu is counted before Xtot: gB() was -kb between them at the first
    # X(s~U), and the model was refused at setup.
    with NfsimSession(_xml(data_dir, DIFFERENCE)) as nf:
        nf.initialize(seed=1)
        assert _observables(nf) == {"Xu": 10, "Xtot": 10, "Xu_last": 10, "B": 100, "C": 100}
        result = nf.simulate(0.0, 20.0, 3)
    # kp = 1: every X is phosphorylated well before t = 20, and B and C decay.
    assert result.observables["Xu"][-1] == 0
    assert result.observables["B"][-1] < 100 and result.observables["C"][-1] < 100


# ─── #2235's fixture ───────────────────────────────────────────────────────────


@functools.cache
def _refusal_times(xml: str, n_seeds: int, dt: float) -> tuple[tuple[float, float], ...]:
    """For each seed, the end of the step_to() span that was refused and A
    after the refusal."""
    out = []
    for seed in range(1, n_seeds + 1):
        with NfsimSession(xml) as nf:
            nf.initialize(seed=seed)
            t = 0.0
            while True:
                t += dt
                assert t < 5.0, "never refused"
                try:
                    nf.step_to(t)
                except SimulationError as err:
                    # g() at A = 49.
                    assert _refused_for_a_negative_rate(err, "-0.1"), str(err)
                    out.append((t, _observables(nf)["A"]))
                    break
    return tuple(out)


def test_2235s_fixture_runs_until_its_rate_goes_negative_and_is_refused_there(
    data_dir: Path,
) -> None:
    # Before: refused at setup, as the issue's model was. A falls at rate
    # k1*A = A from 100, and g() = kb*(A - 50) is first negative at A = 49,
    # after the 51st decay of A: at a time whose mean is the sum of 1/A over
    # A = 50 to 100, 0.7032 (ln 2 = 0.693 for the mean of A).
    dt = 0.01
    runs = _refusal_times(_xml(data_dir, GOES_NEGATIVE), 100, dt)
    assert all(a == 49 for _, a in runs)
    # The refusal came in the span (t - dt, t]: its middle is unbiased.
    times = np.asarray([t for t, _ in runs]) - dt / 2
    expected = sum(1.0 / a for a in range(50, 101))
    sd = math.sqrt(sum(1.0 / a**2 for a in range(50, 101)) + dt**2 / 12)
    assert abs(times.mean() - expected) < 5 * sd / math.sqrt(times.size), times.mean()


@pytest.mark.parametrize("call", ["run", "simulate", "step_to"])
def test_a_rate_refused_mid_run_says_which_and_its_value(data_dir: Path, call: str) -> None:
    # Before: "Simulation failed: quitting", "NFsim step_to failed: quitting".
    xml = _xml(data_dir, GOES_NEGATIVE)
    with pytest.raises(SimulationError) as err:
        if call == "run":
            model = bngsim.Model.from_net(str(Path(xml).with_suffix(".net")))
            bngsim.Simulator(model, method="nfsim", xml_path=xml).run(
                t_span=(0, 2), n_points=11, seed=1
            )
        else:
            with NfsimSession(xml) as nf:
                nf.initialize(seed=1)
                if call == "simulate":
                    nf.simulate(0.0, 2.0, 11)
                else:
                    nf.step_to(2.0)
    assert _refused_for_a_negative_rate(err.value, "-0.1"), str(err.value)
    assert "'_R2'" in str(err.value)  # NFsim's name for B() -> 0


def test_2235s_fixture_without_its_decay_runs_at_plus_5(data_dir: Path) -> None:
    # k1 = 0: A stays at 100 and g() at +5. Before: refused at setup too.
    with NfsimSession(_xml(data_dir, GOES_NEGATIVE)) as nf:
        nf.set_param("k1", 0.0)
        values = []
        for seed in range(1, 201):
            nf.initialize(seed=seed)
            result = nf.simulate(0.0, 0.5, 2)
            assert result.observables["A"][-1] == 100
            values.append(float(result.observables["B"][-1]))
    b = np.asarray(values)
    expected = 1000.0 * math.exp(-2.5)
    assert abs(b.mean() - expected) < 5 * b.std(ddof=1) / math.sqrt(b.size)


# ─── Restore ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("thr", [1.0, 50.0])
def test_a_restore_takes_the_molecules_out_without_checking_the_rate(
    data_dir: Path, thr: float
) -> None:
    # Before: the restore took the 100 A out one at a time and was refused at
    # the first count below thr, at A = 0 for thr = 1, which started.
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.set_param("thr", thr)
        nf.initialize(seed=1)
        nf.save_concentrations()
        first = nf.simulate(0.0, 0.5, 6)
        assert first.observables["B"][-1] < 1000
        nf.restore_concentrations()
        assert _observables(nf) == {"A": 100, "B": 1000}
        # The rate is computed at the state restored: B decays again.
        again = nf.simulate(0.0, 0.5, 6)
    assert again.observables["B"][0] == 1000
    assert again.observables["B"][-1] < 1000


def test_a_restore_to_a_state_where_the_rate_is_negative_is_refused(data_dir: Path) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        nf.remove_species("A()", 40)
        nf.save_concentrations()  # A = 60
        nf.add_species("A()", 40)
        nf.set_param("thr", 70.0)  # +3 at A = 100, -1 at the A = 60 saved
        with pytest.raises(SimulationError, match="restore_concentrations failed") as err:
            nf.restore_concentrations()
    assert _refused_for_a_negative_rate(err.value, "-1")


def test_a_set_param_that_makes_a_rate_negative_says_so(data_dir: Path) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        with pytest.raises(bngsim.ParameterError, match="Failed to set NFsim parameter") as err:
            nf.set_param("thr", 110.0)
    assert _refused_for_a_negative_rate(err.value, "-1")


def test_a_restore_to_a_difference_of_observables(data_dir: Path) -> None:
    with NfsimSession(_xml(data_dir, DIFFERENCE)) as nf:
        nf.initialize(seed=1)
        nf.save_concentrations()
        nf.simulate(0.0, 20.0, 3)
        nf.restore_concentrations()
        assert _observables(nf) == {"Xu": 10, "Xtot": 10, "Xu_last": 10, "B": 100, "C": 100}


# ─── Session edits ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "edit",
    [
        # Xu is counted before Xtot: gB() was -kb between them.
        pytest.param(lambda nf: nf.add_species("X(s~U)", 5), id="add_species"),
        pytest.param(lambda nf: nf.add_molecules("X", 5), id="add_molecules"),
        pytest.param(lambda nf: nf.set_species_count("X(s~U)", 15), id="set_species_count_up"),
        # Xtot is taken out before Xu_last: gC() was -kb between them.
        pytest.param(lambda nf: nf.remove_species("X(s~U)", 5), id="remove_species"),
        pytest.param(lambda nf: nf.set_species_count("X(s~U)", 5), id="set_species_count_down"),
    ],
)
def test_an_edit_with_nothing_phosphorylated_goes_through(data_dir: Path, edit) -> None:
    # kp = 0: no X is phosphorylated, so gB() = gC() = 0 before and after the
    # edit. Before: refused at the first molecule, which stayed in or out.
    with NfsimSession(_xml(data_dir, DIFFERENCE)) as nf:
        nf.set_param("kp", 0.0)
        nf.initialize(seed=1)
        edit(nf)
        n = _observables(nf)["Xtot"]
        assert n in (5, 15)
        assert _observables(nf) == {"Xu": n, "Xtot": n, "Xu_last": n, "B": 100, "C": 100}
        result = nf.simulate(0.0, 10.0, 3)
    # gB() and gC() are 0 still: nothing fires.
    assert result.observables["B"][-1] == 100 and result.observables["C"][-1] == 100


@functools.cache
def _after_adding_phosphorylated_x(xml: str, n_seeds: int) -> tuple[tuple[float, float], ...]:
    out = []
    with NfsimSession(xml) as nf:
        nf.set_param("kp", 0.0)
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            nf.add_species("X(s~U)", 5)
            nf.remove_species("X(s~U)", 5)
            # gB() and gC() rise from 0 to 5*kb = 0.5 here, and only here: a
            # held update the edit's end does not compute leaves them at 0.
            nf.add_species("X(s~P)", 5)
            result = nf.simulate(0.0, 2.0, 2)
            out.append((float(result.observables["B"][-1]), float(result.observables["C"][-1])))
    return tuple(out)


def test_the_rates_after_an_edit_are_the_rates_of_the_state_it_leaves(data_dir: Path) -> None:
    runs = np.asarray(_after_adding_phosphorylated_x(_xml(data_dir, DIFFERENCE), 300))
    expected = 100.0 * math.exp(-0.5 * 2.0)  # 36.79
    for column in runs.T:
        se = float(column.std(ddof=1) / math.sqrt(column.size))
        assert abs(column.mean() - expected) < 5 * se, (column.mean(), expected)


def test_an_edit_that_leaves_a_rate_negative_is_still_refused(data_dir: Path) -> None:
    # thr = 50 at A = 100: taking out 60 A leaves g() = kb*(40 - 50) < 0.
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        nf.remove_species("A()", 40)  # A = 60: +1, and above 50 throughout
        assert _observables(nf)["A"] == 60
        with pytest.raises(SimulationError, match="remove_species failed") as err:
            nf.remove_species("A()", 20)
    # Checked once, at the A = 40 it leaves, not at A = 49 on the way down.
    assert _refused_for_a_negative_rate(err.value, "-1")


def test_add_molecules_refused_by_nfsim_raises_simulation_error(data_dir: Path) -> None:
    # As add_species does. It raised a bare RuntimeError.
    for edit in ("add_molecules", "add_species"):
        with NfsimSession(_xml(data_dir, THRESHOLD), molecule_limit=1500) as nf:
            nf.initialize(seed=1)
            with pytest.raises(SimulationError, match=f"NFsim {edit} failed: .*molecule limit"):
                getattr(nf, edit)("A" if edit == "add_molecules" else "A()", 3000)


# ─── A call NFsim refuses partway stops the session ───────────────────────────


def _refuses_to_advance(nf: NfsimSession, call: str) -> None:
    stopped = rf"this session stopped when {call}\(\) was refused inside NFsim"
    with pytest.raises(SimulationError, match=stopped):
        nf.simulate(0.0, 0.5, 3)
    with pytest.raises(SimulationError, match=stopped):
        nf.step_to(1.0)


def test_a_refused_edit_stops_the_session(data_dir: Path) -> None:
    # The refused reaction kept the negative rate NFsim stored before it threw,
    # and the selector's total kept the old one. Before: with the 60 A put
    # back, A = 100 and B = 1 read as a sound state, and B decayed at
    # 5 + 1 + 5 = 11, not 5, with no error.
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        nf.remove_species("B()", 999)
        with pytest.raises(SimulationError, match="remove_species failed"):
            nf.remove_species("A()", 60)
        nf.add_species("A()", 60)
        assert _observables(nf) == {"A": 100, "B": 1}
        _refuses_to_advance(nf, "remove_species")
        nf.initialize(seed=1)
        assert nf.simulate(0.0, 0.5, 3).n_times == 3


def test_a_refused_restore_stops_the_session(data_dir: Path) -> None:
    # Before: the restore was done, at a rate of -1, and simulate() ran with B
    # frozen at 1000.
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        nf.remove_species("A()", 40)
        nf.save_concentrations()
        nf.add_species("A()", 40)
        nf.set_param("thr", 70.0)
        with pytest.raises(SimulationError, match="restore_concentrations failed"):
            nf.restore_concentrations()
        _refuses_to_advance(nf, "restore_concentrations")


def test_a_refused_set_param_stops_the_session(data_dir: Path) -> None:
    # Before: simulate() ran with B frozen at 1000.
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        with pytest.raises(bngsim.ParameterError):
            nf.set_param("thr", 110.0)
        _refuses_to_advance(nf, "set_param")
        # The override stays set, so a new session is refused at setup, and
        # what setup built before it refused is not a session either. Before,
        # step_to() went on from it with B frozen at 1000.
        with pytest.raises(SimulationError, match="setup failed"):
            nf.initialize(seed=1)
        assert not nf.initialized
        assert nf.seed is None
        not_initialized = "not initialized"
        with pytest.raises(SimulationError, match=not_initialized):
            nf.step_to(5.0)
        with pytest.raises(SimulationError, match=not_initialized):
            nf.simulate(0.0, 0.5, 3)
        # With no System, a write is kept for the next initialize(), as before
        # the first. Before, it went into the refused System, and NFsim
        # refused it there.
        nf.set_param("thr", 120.0)
        nf.set_param("thr", 50.0)
        nf.initialize(seed=1)
        assert nf.simulate(0.0, 0.5, 3).n_times == 3


def test_a_refused_clear_param_overrides_stops_the_session(data_dir: Path) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        nf.set_param("thr", 30.0)
        nf.remove_species("A()", 60)  # kb*(40 - 30) = +1
        with pytest.raises(bngsim.ParameterError, match="clear NFsim parameter overrides") as err:
            nf.clear_param_overrides()  # kb*(40 - 50) = -1
        assert _refused_for_a_negative_rate(err.value, "-1")
        _refuses_to_advance(nf, "clear_param_overrides")


def test_a_refused_set_species_count_stops_the_session_under_its_own_name(
    data_dir: Path,
) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        with pytest.raises(SimulationError, match="set_species_count failed"):
            nf.set_species_count("A()", 40)
        _refuses_to_advance(nf, "set_species_count")


def test_an_edit_stopped_at_the_molecule_limit_stops_the_session(data_dir: Path) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD), molecule_limit=1500) as nf:
        nf.initialize(seed=1)
        with pytest.raises(SimulationError, match="molecule limit"):
            nf.add_species("A()", 3000)
        _refuses_to_advance(nf, "add_species")


def test_an_edit_refused_before_nfsim_changes_anything_does_not_stop_the_session(
    data_dir: Path,
) -> None:
    with NfsimSession(_xml(data_dir, THRESHOLD)) as nf:
        nf.initialize(seed=1)
        with pytest.raises(SimulationError, match="insufficient matches"):
            nf.remove_species("A()", 101)
        with pytest.raises(SimulationError):
            nf.add_species("Q()", 1)
        assert nf.simulate(0.0, 0.5, 3).n_times == 3
