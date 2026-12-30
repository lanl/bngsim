"""GH #176: ``jacobian="auto"`` falls back to the finite-difference Jacobian when
the analytical Jacobian de-stabilizes CVODE on a rate law that is discontinuous
in a state variable.

l-type-calcium-channel-dynamics has ``v_rec = if((-70+V)<-20, 0.5, 0.05)`` — a
genuine value jump in the state ``V``, which relaxes towards the threshold 50 and
parks just below it. The exact analytical Jacobian's derivative of a step is 0,
so it cannot warn CVODE's implicit corrector about the jump the predictor keeps
landing on: the corrector meets an unanticipated jump, the local error test fails
repeatedly and the step collapses to hmin (flag=-3). The finite-difference
Jacobian perturbs ``V`` by ``srur*|V|`` = 7.4e-7, straddles the step and supplies
a regularizing slope, so it — and legacy run_network, which is always FD —
integrate this fixture.

**"Integrate this fixture", not "integrate such models."** The effect needs the
trajectory to PARK on the step: give the same model a threshold it crosses
transversally and the analytical Jacobian integrates it fine, because CVODE steps
over a lone value jump whatever the Jacobian says. And in the parked regime the
outcome is a rounding outcome — see lanl/bngsim#176, where the FD rescue held on
one platform and died at t≈34.6 on another with the same source. The fixture now
parks a defined 1e-11 below the step (its header derives the two margins) so that
particular coin flip is gone, but the regime is chaotic in general: sweeping the
parking gap over 23 values finds isolated gaps — 2e-12, 9e-11, 1e-10 — where the
steady-state march below stops converging while both neighbours converge in ~600
steps.

So the run-half tests assert the *policy*, against an explicit-FD reference taken
on the same host, rather than a hard-coded "this model integrates". The policy is
what bngsim controls; whether FD carries a given model to 150 s is the model's
business and the host's.

The fix is at the Simulator: ``jacobian="auto"`` (the default) is a bet, so on a
solver failure it transparently retries once with the FD Jacobian. An explicit
``jacobian="analytical"`` is *not* second-guessed.

Since issue #897 a plain run roots ``(-70+V) < -20`` as well, because it reads
the state. Here that root fires on the interpolant with V rising while
dV/dt < 0, so it is an artifact of the parked trajectory. The core restarts on
a lone state-switch root only where the flow clearly carries the residual
across, which leaves this run exactly as it was before the root existed.
Restarting there instead held the run on the wrong branch: the analytical
attempt no longer failed, took 2,019,910 steps, and came out 63% off. Every
test in this file guarded that rule until the fixture was refused (below); its
witness now is test_net_state_switch_stepping.py's grazed root, the one parked
twin that runs.

**Since issue #1548 the time course on this fixture is refused by name.** Its
state rests within the run's tolerance of the step from t ≈ 21, before the
analytical attempt fails at t ≈ 25, and which branch it reads from there is
rounding's call: the unparked rulehub model came back 0.633 off on some output
grids, and #176's own FD rescue held on one platform and died on another. So no
attempt, analytical, FD or compiled, returns a trajectory here, and the auto ->
FD retry is not reached. The retry's contract (``auto`` is the explicit FD run
bit for bit, an explicit ``analytical`` is not second-guessed, interpreted and
compiled) is held on #867's ``S -> ; k*sqrt(S)`` instead, where the analytical
Jacobian fails for its infinite slope at 0 with nothing parked
(test_nonfinite_jacobian_after_clamp.py), and the tests below that are about the
retry's memo and its compiled path run on that model too.

Issue #127 gave the steady-state solver the same bet — its march installs the
closed-form Jacobian too — and therefore needed the same way out. That half is
decided in C++ (a failed march is a flag on the result, not an exception) and is
covered by the second group of tests below, on this same fixture: it is the model
the failure is about, whichever entry point meets it.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


FIXTURE = "ltype_calcium_discontinuous_jacobian.net"
T_SPAN = (0.0, 150.0)
N_POINTS = 301
TOL = 1e-8


def _net(data_dir: Path) -> str:
    return str(data_dir / FIXTURE)


REFUSED = "come to rest.*set by rounding, not by the model"

# The warning the retry on the finite-difference Jacobian logs, a run's or a
# steady-state march's.
FALLBACK = re.compile(r"analytical Jacobian: (CVODE integration|the steady-state march) failed")

# #867's model, which the retry is held on here: S empties at t = 2, where
# d/dS sqrt(S) is infinite, so the analytical attempt fails with nothing parked.
SINK = "species S; S = 1; C = 1; k = 1;\nR1: S -> ; C*k*sqrt(S)\n"
SINK_WINDOW = dict(t_span=(0.0, 40.0), n_points=5)


def test_auto_is_exactly_the_fd_run(data_dir: Path) -> None:
    """The contract, and the one assertion that holds on every host: ``auto`` is
    "try analytical, then FD", so whatever explicit FD does here ``auto`` does.
    On this fixture both are refused by name (issue #1548)."""
    net = _net(data_dir)
    for jacobian in (None, "fd"):
        kwargs = {} if jacobian is None else {"jacobian": jacobian}
        sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode", **kwargs)
        with pytest.raises(SimulationError, match=REFUSED):
            sim.run(t_span=T_SPAN, n_points=N_POINTS, rtol=TOL, atol=TOL)


def test_the_refusal_is_not_retried(data_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The refusal is not a CVODE failure, so ``auto`` does not retry it on FD:
    a retry could return what the refusal withholds. The simulator is left on
    its own strategy, and nothing is logged as a fallback."""
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(data_dir)), method="ode")
    with (
        caplog.at_level("WARNING", logger="bngsim"),
        pytest.raises(SimulationError, match=REFUSED),
    ):
        sim.run(t_span=T_SPAN, n_points=N_POINTS, rtol=TOL, atol=TOL)
    assert sim._ode_jacobian_fell_back is False
    assert not [r for r in caplog.records if FALLBACK.search(r.getMessage())]


def test_auto_falls_back_to_fd_and_integrates() -> None:
    """The default config integrates the full horizon where the analytical
    attempt fails (it is retried with FD), and the run is the explicit FD one."""
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(SINK), method="ode")
    result = sim.run(**SINK_WINDOW)
    assert result.n_times == SINK_WINDOW["n_points"]
    assert sim.jacobian_strategy == "fd"
    fd = bngsim.Simulator(bngsim.Model.from_antimony_string(SINK), method="ode", jacobian="fd")
    assert np.array_equal(np.asarray(result.species), np.asarray(fd.run(**SINK_WINDOW).species))


def test_explicit_analytical_is_not_second_guessed(data_dir: Path) -> None:
    """An explicit ``jacobian="analytical"`` surfaces the failure rather than
    silently falling back — the user asked for analytical. On this fixture what
    it surfaces is the refusal (issue #1548), which comes first; #867's model has
    it surface the Jacobian's own failure."""
    m = bngsim.Model.from_net(_net(data_dir))
    sim = bngsim.Simulator(m, method="ode", jacobian="analytical")
    with pytest.raises(SimulationError, match=REFUSED):
        sim.run(t_span=T_SPAN, n_points=N_POINTS, rtol=TOL, atol=TOL)
    sink = bngsim.Simulator(
        bngsim.Model.from_antimony_string(SINK), method="ode", jacobian="analytical"
    )
    with pytest.raises(SimulationError, match="CVODE integration failed.*Jacobian"):
        sink.run(**SINK_WINDOW)


def _codes(result) -> list[str]:
    return [n["code"] for n in result.notices]


def _jacobian(result) -> tuple[str, bool]:
    backend = result.record["backend"]
    return backend["jacobian"], backend["jacobian_retried"]


def test_each_run_places_its_own_bet(caplog: pytest.LogCaptureFixture) -> None:
    """Issue #1722: a failed attempt is evidence about its own run only, so a
    later run on the Simulator tries the analytical Jacobian again, and is the
    run it would be first. The retry is logged once; each run's record keeps
    its own."""
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(SINK), method="ode")
    with caplog.at_level("WARNING", logger="bngsim"):
        first = sim.run(**SINK_WINDOW)
        assert sim._ode_jacobian_fell_back is True
        second = sim.run(**SINK_WINDOW, start="initial")
    assert _jacobian(first) == _jacobian(second) == ("difference_quotient", True)
    assert _codes(second) == ["jacobian.difference_quotient_retry"]
    assert np.array_equal(np.asarray(first.species), np.asarray(second.species))
    fallbacks = [r for r in caplog.records if FALLBACK.search(r.getMessage())]
    assert len(fallbacks) == 1


def test_a_run_until_step_that_continues_a_retried_run_stays_on_fd() -> None:
    """The one place the retry carries over: a step that continues the run that
    fell back, as the one run over both spans would have gone on, on FD. Then a
    run that starts over places its bet again."""
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(SINK), method="ode")
    assert _jacobian(sim.run(**SINK_WINDOW)) == ("difference_quotient", True)
    for t in (80.0, 120.0):  # the second continues the first: the memo moves on
        step = sim.run_until(t, n_points=5)
        assert _jacobian(step) == ("difference_quotient", False)
        assert _codes(step) == ["jacobian.difference_quotient_kept"]
    assert sim.jacobian_strategy == "fd"
    again = sim.run(**SINK_WINDOW, start="initial")
    assert _jacobian(again) == ("difference_quotient", True)


@pytest.mark.parametrize("between", ["reset", "set_param", "intervene", "set_time", "restore"])
def test_a_run_until_step_from_elsewhere_places_its_own_bet(between: str) -> None:
    """A step continues the run that fell back only from where it ended, at its
    values: an episode loop that resets between episodes, or a step after an
    intervention, does not inherit an earlier episode's retry. Each step here
    is the one a fresh Simulator takes from the same place."""
    sim = _root()
    snap = sim.snapshot()  # S0 = 1 at t = 0, which integrates analytically
    sim.model.set_param("S0", 0.0)
    sim.model.reset()
    assert _jacobian(sim.run_until(1.0, n_points=11)) == ("difference_quotient", True)
    if between == "reset":
        sim.model.set_param("S0", 1.0)
        sim.model.reset()
        sim.set_time(0.0)
    elif between == "set_param":
        sim.model.set_param("k", 0.25)
    elif between == "intervene":
        sim.intervene({"k": 0.25})
    elif between == "restore":
        sim.restore(snap)
    else:
        sim.set_time(0.5)
    t0 = sim.current_time
    start = sim.model.get_state().copy()
    params = {name: sim.model.get_param(name) for name in ("S0", "k")}
    step = sim.run_until(t0 + 1.0, n_points=11)
    assert "jacobian.difference_quotient_kept" not in _codes(step)
    fresh = _root()
    for name, value in params.items():
        fresh.model.set_param(name, value)
    fresh.model.set_state(start)
    fresh.set_time(t0)
    alone = fresh.run_until(t0 + 1.0, n_points=11)
    assert _jacobian(step) == _jacobian(alone)
    assert np.array_equal(_species(step), _species(alone))


# ── A batch row, a scan point and the runs after them (issue #1722) ──────────
#
# The retry used to set a memo on the Simulator that every later row, scan
# point and run read, so a row's numbers depended on the rows before it, and a
# threaded batch on which rows started before the memo was set. S -> P at
# k*sqrt(S): from S0 = 0 the analytical Jacobian is infinite (#867) and the row
# retries; from S0 = 1 it integrates on the analytical Jacobian alone.

ROOT = "model m\n S0 = 1; k = 0.5; species S, P; S = S0; P = 0;\n J: S -> P; k*sqrt(S);\nend"
ROOT_SPAN = dict(t_span=(0.0, 3.0), n_points=31)
ROW, FALLS_BACK = {"S0": 1.0}, {"S0": 0.0}


def _root(**kwargs) -> bngsim.Simulator:
    return bngsim.Simulator(bngsim.Model.from_antimony_string(ROOT), method="ode", **kwargs)


def _species(result) -> np.ndarray:
    return np.asarray(result.species)


def test_a_batch_row_does_not_depend_on_the_rows_before_it() -> None:
    alone = _root().run_batch(params=[ROW], **ROOT_SPAN)[0]
    assert _jacobian(alone) == ("analytical", False)
    sim = _root()
    falls_back, row = sim.run_batch(params=[FALLS_BACK, ROW], **ROOT_SPAN)
    assert _jacobian(falls_back) == ("difference_quotient", True)
    assert _jacobian(row) == ("analytical", False)
    assert np.array_equal(_species(row), _species(alone))
    # And the batch leaves the Simulator's own runs as it found them.
    assert sim.jacobian_strategy == "analytical"
    after = sim.run(**ROOT_SPAN)
    assert _jacobian(after) == ("analytical", False)
    assert np.array_equal(_species(after), _species(_root().run(**ROOT_SPAN)))


def test_a_threaded_batch_repeats(caplog: pytest.LogCaptureFixture) -> None:
    alone = _species(_root().run_batch(params=[ROW], **ROOT_SPAN)[0])
    for _ in range(5):
        caplog.clear()
        with caplog.at_level("WARNING", logger="bngsim"):
            rows = _root().run_batch(params=[FALLS_BACK, ROW] * 4, num_processors=4, **ROOT_SPAN)
        assert [_jacobian(r) for r in rows[::2]] == [("difference_quotient", True)] * 4
        assert [_jacobian(r) for r in rows[1::2]] == [("analytical", False)] * 4
        assert all(np.array_equal(_species(r), alone) for r in rows[1::2])
        # Every retried row records its retry; the Simulator logs it once.
        assert all(_codes(r) == ["jacobian.difference_quotient_retry"] for r in rows[::2])
        fallbacks = [r for r in caplog.records if FALLBACK.search(r.getMessage())]
        assert len(fallbacks) == 1


@pytest.mark.filterwarnings("ignore")
def test_a_retried_attempt_prints_nothing_on_stderr(
    capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #2276: SUNDIALS printed an [ERROR] line for each analytical attempt
    the retry replaced, so a batch whose every row retried printed one per row,
    of failures no caller saw. A run nobody retries still prints its own, on a
    thread whose earlier runs were quiet. BNGSIM_LOG_SPENT_BATCHES=1 would keep
    every line."""
    monkeypatch.delenv("BNGSIM_LOG_SPENT_BATCHES", raising=False)
    rows = _root().run_batch(params=[FALLS_BACK] * 4, num_processors=2, **ROOT_SPAN)
    assert [_jacobian(r) for r in rows] == [("difference_quotient", True)] * 4
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(SINK), method="ode")
    assert _jacobian(sim.run(**SINK_WINDOW)) == ("difference_quotient", True)
    assert "[ERROR]" not in capfd.readouterr().err
    analytical = bngsim.Simulator(
        bngsim.Model.from_antimony_string(SINK), method="ode", jacobian="analytical"
    )
    with pytest.raises(SimulationError, match="CVODE integration failed"):
        analytical.run(**SINK_WINDOW)
    assert "[ERROR]" in capfd.readouterr().err


def test_a_scan_point_does_not_depend_on_the_points_before_it() -> None:
    (alone,) = _root().parameter_scan("S0", [1.0], **ROOT_SPAN)
    falls_back, point = _root().parameter_scan("S0", [0.0, 1.0], **ROOT_SPAN)
    assert _jacobian(falls_back) == ("difference_quotient", True)
    assert _jacobian(point) == ("analytical", False)
    assert np.array_equal(_species(point), _species(alone))


# ── The compiled RHS (issue #874) ────────────────────────────────────────────
#
# The retry used to skip a compiled RHS. Since #825 a .net model at or above
# BNGSIM_CODEGEN_THRESHOLD species compiles by default, so that skip removed the
# retry from the default path of every large model. A threshold of 1 stands in
# for a 256-species model here, so this 10-species fixture takes the same
# auto-compile branch. The reference is explicit FD on the same compiled RHS.


def _compiled(net: str, **kwargs) -> bngsim.Simulator:
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode", **kwargs)
    assert sim.codegen_backend in ("cc", "mir")
    return sim


@pytest.mark.parametrize(
    "kwargs", [{}, {"codegen": True}], ids=["auto-compiled", "explicit-codegen"]
)
def test_a_compiled_rhs_falls_back_to_fd(monkeypatch: pytest.MonkeyPatch, kwargs: dict) -> None:
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    fd = bngsim.Simulator(
        bngsim.Model.from_antimony_string(SINK), method="ode", jacobian="fd", **kwargs
    )
    assert fd.codegen_backend in ("cc", "mir")
    fd_species = np.asarray(fd.run(**SINK_WINDOW).species)
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(SINK), method="ode", **kwargs)
    assert sim.codegen_backend in ("cc", "mir")
    result = sim.run(**SINK_WINDOW)
    assert sim.jacobian_strategy == "fd"
    assert np.array_equal(np.asarray(result.species), fd_species)


@pytest.mark.parametrize(
    "kwargs", [{}, {"codegen": True}], ids=["auto-compiled", "explicit-codegen"]
)
def test_a_compiled_rhs_refuses_the_parked_fixture(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict
) -> None:
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    sim = _compiled(_net(data_dir), **kwargs)
    with pytest.raises(SimulationError, match=REFUSED):
        sim.run(t_span=T_SPAN, n_points=N_POINTS, rtol=TOL, atol=TOL)


def test_a_compiled_explicit_analytical_is_not_second_guessed(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "1")
    sim = _compiled(_net(data_dir), codegen=True, jacobian="analytical")
    with pytest.raises(SimulationError, match=REFUSED):
        sim.run(t_span=T_SPAN, n_points=N_POINTS, rtol=TOL, atol=TOL)


# ── Which errors the retry is for ────────────────────────────────────────────
#
# Only a CVODE failure: anything else is bngsim refusing the model or the run,
# and an FD rerun could return what the refusal withholds. Both of the core's
# CVODE failure reports count, including the collapsed step (`retry_while_advancing`),
# which is the parked-on-a-step case this whole module is about.


class _FailsFirst:
    """Stands in for the core simulator: the first run raises ``message``."""

    def __init__(self, inner, message: str) -> None:
        self._inner, self._message, self.jacobians = inner, message, []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def run(self, times, opts, *args):
        self.jacobians.append(opts.jacobian)
        if len(self.jacobians) == 1:
            raise RuntimeError(self._message)
        return self._inner.run(times, opts, *args)


@pytest.mark.previous_engine
@pytest.mark.parametrize(
    ("message", "retried"),
    [
        ("CVODE integration failed at t=25.000000 with flag=-3 (CV_ERR_FAILURE).", True),
        ("CVODE made no progress while integrating to the next output point: ...", True),
        ("an event delay must be a finite, non-negative number", False),
    ],
    ids=["error-flag", "collapsed-step", "refusal"],
)
def test_the_retry_is_for_a_cvode_failure_only(
    data_dir: Path, message: str, retried: bool
) -> None:
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(data_dir)), method="ode")
    core = sim._sim = _FailsFirst(sim._sim, message)
    if retried:
        sim.run(t_span=(0.0, 1.0), n_points=3)
        assert core.jacobians == ["auto", "fd"]
    else:
        with pytest.raises(SimulationError, match="event delay"):
            sim.run(t_span=(0.0, 1.0), n_points=3)
        assert core.jacobians == ["auto"]


class _TimesOutAfterAdvancing(_FailsFirst):
    """The first run integrates for real and only then runs out of budget.

    A timeout mid-run leaves the model where the attempt stopped, as a CVODE
    failure does. A budget that expires before the first step leaves nothing to
    restore, so this stand-in advances the model to the end of the window first;
    the timeout is then the core's own, raised by a second call on a budget no
    step fits in, so the message the retry must not mistake for a CVODE failure
    is the real one.
    """

    def __init__(self, inner) -> None:
        super().__init__(inner, "")

    def run(self, times, opts, *args):
        self.jacobians.append(opts.jacobian)
        if len(self.jacobians) == 1:
            self._inner.run(times, opts, *args)
            opts.timeout_seconds = 1e-9
        return self._inner.run(times, opts, *args)


@pytest.mark.previous_engine
def test_a_timeout_is_not_retried(data_dir: Path) -> None:
    # Issue #691: SimulationTimeout is a RuntimeError, and the retry once caught
    # it and ran again on a fresh budget, so run(timeout=T) raised after about 2T
    # or, from the state the first attempt left, returned a Result whose t=0 row
    # was not the initial condition. The budget is the user's, not the Jacobian's.
    m = bngsim.Model.from_net(_net(data_dir))
    sim = bngsim.Simulator(m, method="ode")
    assert m._core.analytical_jacobian_complete  # the retry is open to this run
    start = m.get_state().copy()
    core = sim._sim = _TimesOutAfterAdvancing(sim._sim)
    with pytest.raises(bngsim.SimulationTimeout):
        sim.run(t_span=(0.0, 1.0), n_points=3)
    assert core.jacobians == ["auto"]
    assert sim._ode_jacobian_fell_back is False
    assert np.array_equal(m.get_state(), start)


@pytest.mark.previous_engine
def test_a_batch_row_timeout_is_not_retried(
    data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A run_batch row places the same bet through the same attempts (issue #867),
    # so its budget is the user's too.
    m = bngsim.Model.from_net(_net(data_dir))
    sim = bngsim.Simulator(m, method="ode")
    assert m._core.analytical_jacobian_complete
    with caplog.at_level("WARNING", logger="bngsim"), pytest.raises(bngsim.SimulationTimeout):
        sim.run_batch(t_span=(0.0, 150.0), n_points=3, params=[{}], timeout=1e-9)
    assert not [r for r in caplog.records if FALLBACK.search(r.getMessage())]
    assert sim._ode_jacobian_fell_back is False


class _FailsAfterAdvancing(_FailsFirst):
    """The first run integrates for real and only then raises ``message``.

    A real failure leaves the model where the attempt stopped: every stop on the
    way (an event, a switch crossing) writes x(t) back to the model, and the
    attempt spends the carry-over sensitivity seed. This stand-in leaves the
    model at the end of the window, which is the same hazard made deterministic.
    """

    def run(self, times, opts, *args):
        self.jacobians.append(opts.jacobian)
        result = self._inner.run(times, opts, *args)
        if len(self.jacobians) == 1:
            raise RuntimeError(self._message)
        return result


_FAILED = "CVODE integration failed at t=1.000000 with flag=-3 (CV_ERR_FAILURE)."


@pytest.mark.previous_engine
def test_the_retry_starts_where_the_failed_attempt_started(data_dir: Path) -> None:
    # Seen on a derived pulse onset with sensitivities: the analytical attempt
    # stalled at t=3 with x(3) written back, and the FD retry integrated from
    # x(3) as if it were t=0, returning a trajectory with X(0) = X(3) and a
    # sensitivity of -641 two time units before the pulse — beside only the
    # warning above, while explicit jacobian="fd" raised.
    net = _net(data_dir)
    window = dict(t_span=(0.0, 1.0), n_points=3, rtol=TOL, atol=TOL)
    reference = bngsim.Simulator(bngsim.Model.from_net(net), method="ode", jacobian="fd")
    expected = np.asarray(reference.run(**window).species)

    sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode")
    core = sim._sim = _FailsAfterAdvancing(sim._sim, _FAILED)
    result = sim.run(**window)
    assert core.jacobians == ["auto", "fd"]
    assert np.array_equal(np.asarray(result.species), expected)


def test_the_retry_keeps_the_carried_sensitivity_seed(data_dir: Path) -> None:
    # A measurement phase seeded from a pre-equilibration (GH #210): the failed
    # attempt spends the seed, and a retry without it has nothing to start from.
    def measure(fail: bool) -> np.ndarray:
        m = bngsim.Model.from_net(str(data_dir / "preequil_prod_deg.net"))
        m.set_param("k_prod", 5.0)
        m.set_param("k_deg", 0.5)
        m.set_param("extra_deg", 0.0)
        sim = bngsim.Simulator(m, method="ode", sensitivity_params=["k_prod", "k_deg"])
        sim.run(t_span=(0, 200), n_points=3, steady_state=True, steady_state_tol=1e-12)
        m.set_param("extra_deg", 2.0)
        if fail:
            sim._sim = _FailsAfterAdvancing(sim._sim, _FAILED)
        r = sim.run(t_span=(0.0, 3.0), n_points=4, carry_sensitivities=True)
        return np.asarray(r.sensitivities)[:, m.species_names.index("A()"), :]

    carried = measure(fail=False)
    # Seeded from dA_ss/dθ = (1/k_deg, -k_prod/k_deg²), not from zero.
    assert carried[0] == pytest.approx([2.0, -20.0], rel=1e-5)
    # Close rather than equal: the retry's measurement phase runs on the FD
    # Jacobian and the reference's on the analytical one.
    np.testing.assert_allclose(measure(fail=True), carried, rtol=1e-6)


# A switch that turns on a cubic blow-up at t=0.5, after an event at t=0.25 whose
# stop writes the state back: every attempt fails well past t_start.
_BLOWS_UP = """
species X = 1, Y = 1
k = 1
J: -> X; piecewise(k*X*X*X, time >= 0.5, 0)
J2: -> Y; 1
E: at (time >= 0.25): Y = Y + 10
"""


@pytest.mark.parametrize("sensitivity_params", [None, ["k"]], ids=["plain", "sens"])
@pytest.mark.parametrize("jacobian", ["auto", "fd", "analytical"])
def test_a_failed_run_leaves_the_model_where_it_found_it(jacobian, sensitivity_params) -> None:
    # The retry restoring the start is not enough on its own: when the error
    # propagates (the retry fails too, or there was no retry to make) the model
    # was left at the failure, X ~ 1e73, with the carried-state flag still clear.
    # The next run on it reported that state as its t=0 row, and nothing warned.
    pytest.importorskip("antimony")
    m = bngsim.Model.from_antimony_string(_BLOWS_UP)
    start = m.get_state().copy()
    sim = bngsim.Simulator(
        m, method="ode", jacobian=jacobian, sensitivity_params=sensitivity_params
    )
    with pytest.raises(SimulationError):
        sim.run(t_span=(0.0, 5.0), n_points=11)
    assert np.array_equal(m.get_state(), start)
    assert m._core.ic_state_dirty is False
    rerun = bngsim.Simulator(m, method="ode").run(t_span=(0.0, 0.2), n_points=2)
    assert np.array_equal(np.asarray(rerun.species)[0], start)


@pytest.mark.filterwarnings("ignore")
def test_a_retry_that_fails_too_prints_what_fd_prints(
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #2276: where the FD retry fails as well, its failure is the run's.
    Standard error carries SUNDIALS' line for it, as an explicit
    ``jacobian="fd"`` run prints, and none for the attempt it replaced."""
    pytest.importorskip("antimony")
    monkeypatch.delenv("BNGSIM_LOG_SPENT_BATCHES", raising=False)

    def stderr_of(jacobian: str) -> str:
        sim = bngsim.Simulator(
            bngsim.Model.from_antimony_string(_BLOWS_UP), method="ode", jacobian=jacobian
        )
        with pytest.raises(SimulationError, match="CVODE integration failed"):
            sim.run(t_span=(0.0, 5.0), n_points=11)
        return capfd.readouterr().err

    fd = stderr_of("fd").count("[ERROR]")
    assert fd >= 1
    with caplog.at_level("WARNING", logger="bngsim"):
        auto = stderr_of("auto").count("[ERROR]")
    assert [r for r in caplog.records if FALLBACK.search(r.getMessage())]
    assert auto == fd


def test_the_retry_matches_the_messages_the_core_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A reworded report in the core would silently turn the retry off.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    from _solver_sources import solver_source
    from _source_root import bngsim_source_root
    from bngsim._simulator import _CVODE_FAILURES

    root = bngsim_source_root()
    if root is None or not (root / "src" / "cvode_simulator.cpp").exists():
        pytest.skip("src/cvode_simulator.cpp is not in this checkout")
    src = solver_source(root)
    for prefix in _CVODE_FAILURES:
        assert f'"{prefix}' in src, prefix


# ── The steady-state half of the same policy (issue #127) ────────────────────
#
# Since #127 the march installs the closed-form Jacobian, so it meets this
# model's discontinuity exactly as run() does — CVODE gives up and the march
# returns unconverged. The retry is decided in the solver rather than in Python,
# because a failed march is a flag, not an exception.
#
# These four are NOT written against an explicit-FD reference the way the run
# half is, because on this fixture the march converges in ~600 steps and has no
# platform history: they passed on the Linux leg that reported lanl/bngsim#176
# even while the run half failed there. That is not a guarantee — the sweep in
# the module docstring found parking gaps where the march instead burns >100k
# steps and reports unconverged — but a march that chatters at a state
# discontinuity is its own defect with its own blast radius, so it is tracked in
# issue #235 rather than papered over here.
#
# The two that ask for `converged` name the residual test (issue #1001): what
# they pin is the march's own verdict, not the run the default criterion takes
# from the state it stops at.


@pytest.mark.previous_engine
def test_steady_state_auto_falls_back_and_converges(data_dir: Path) -> None:
    """The default config converges, on the difference quotient, and says so."""
    m = bngsim.Model.from_net(_net(data_dir))
    sim = bngsim.Simulator(m, method="ode")
    ss = sim.steady_state(method="integration", rtol=TOL, atol=TOL, criterion="residual")
    assert ss.converged
    assert ss.solver_jacobian_retried
    assert ss.solver_jacobian_source == "finite-difference"


@pytest.mark.previous_engine
def test_steady_state_fallback_matches_explicit_fd(data_dir: Path) -> None:
    """The retry selects the FD Jacobian and nothing else, so the retried solve
    is the explicit-FD solve — bit for bit, and to the same step count."""
    m_auto = bngsim.Model.from_net(_net(data_dir))
    auto = bngsim.Simulator(m_auto, method="ode").steady_state(
        method="integration", rtol=TOL, atol=TOL
    )
    m_fd = bngsim.Model.from_net(_net(data_dir))
    fd = bngsim.Simulator(m_fd, method="ode", jacobian="fd").steady_state(
        method="integration", rtol=TOL, atol=TOL
    )
    assert not fd.solver_jacobian_retried, "explicit fd never installed one to call off"
    assert auto.n_steps == fd.n_steps
    assert np.array_equal(np.asarray(auto.concentrations), np.asarray(fd.concentrations))


@pytest.mark.previous_engine
def test_steady_state_explicit_analytical_is_not_second_guessed(data_dir: Path) -> None:
    """``jacobian="analytical"`` surfaces the failure: the march does not retry,
    and reports the unconverged answer the closed form gave it. On the
    interpreter, whose closed form fails here."""
    m = bngsim.Model.from_net(_net(data_dir))
    sim = bngsim.Simulator(m, method="ode", jacobian="analytical", codegen=False)
    ss = sim.steady_state(method="integration", rtol=TOL, atol=TOL)
    assert not ss.converged
    assert not ss.solver_jacobian_retried
    assert ss.solver_jacobian_source == "analytical"


_SS = dict(method="integration", rtol=TOL, atol=TOL, criterion="residual")
# k_v_stim at 30 puts V's asymptote 20 below the step, which the march then
# never reaches: the closed form converges there with no retry.
_UNPARKED = {"k_v_stim": 30.0}


@pytest.mark.previous_engine
def test_steady_state_each_solve_places_its_own_bet(
    data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #1722: a solve's failed march is evidence about that solve only.
    A second solve of the same problem retries too, to the same answer, and
    only the first retry is logged; a dose-response point after it, at values
    where the closed form converges, is solved on it, as a fresh Simulator
    solves that point."""
    m = bngsim.Model.from_net(_net(data_dir))
    sim = bngsim.Simulator(m, method="ode")
    with caplog.at_level("WARNING", logger="bngsim"):
        first = sim.steady_state(**_SS)
        second = sim.steady_state(**_SS)
        m.set_param("k_v_stim", _UNPARKED["k_v_stim"])
        point = sim.steady_state(**_SS)
    assert first.converged and second.converged and point.converged
    assert first.solver_jacobian_retried and second.solver_jacobian_retried
    assert np.array_equal(np.asarray(first.concentrations), np.asarray(second.concentrations))
    assert not point.solver_jacobian_retried
    assert point.solver_jacobian_source != "finite-difference"
    fresh = bngsim.Model.from_net(_net(data_dir))
    fresh.set_param("k_v_stim", _UNPARKED["k_v_stim"])
    alone = bngsim.Simulator(fresh, method="ode").steady_state(**_SS)
    assert np.array_equal(np.asarray(point.concentrations), np.asarray(alone.concentrations))
    fallbacks = [r for r in caplog.records if FALLBACK.search(r.getMessage())]
    assert len(fallbacks) == 1


@pytest.mark.previous_engine
@pytest.mark.parametrize("n_workers", [None, 4], ids=["serial", "threaded"])
def test_a_steady_state_batch_entry_does_not_depend_on_the_entries_before_it(
    data_dir: Path, n_workers: int | None
) -> None:
    """The batch read and set the memo too, so an entry after one that retried
    was solved on difference quotients, and on worker threads only if it started
    after that retry finished."""
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(data_dir)), method="ode")
    (alone,) = sim.steady_state_batch([_UNPARKED], **_SS)
    assert not alone.solver_jacobian_retried
    parked = {"k_v_stim": 49.99999999999}
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(data_dir)), method="ode")
    first, *rest = sim.steady_state_batch([parked] + [_UNPARKED] * 5, n_workers=n_workers, **_SS)
    assert first.solver_jacobian_retried
    for entry in rest:
        assert not entry.solver_jacobian_retried
        assert entry.solver_jacobian_source == alone.solver_jacobian_source
        assert np.array_equal(np.asarray(entry.concentrations), np.asarray(alone.concentrations))


@pytest.mark.parametrize("n_workers", [None, 4], ids=["serial", "threaded"])
def test_the_held_engine_solves_these_steady_states_with_no_second_march(
    data_dir: Path, n_workers: int | None, caplog: pytest.LogCaptureFixture
) -> None:
    """It holds the branch of a step, so no step has the closed form of one branch and the rate
    of another. The answers are explicit FD's, whatever the entry before."""
    parked = {"k_v_stim": 49.99999999999}
    entries = [parked, _UNPARKED, {}, _UNPARKED]
    sim = bngsim.Simulator(bngsim.Model.from_net(_net(data_dir)), method="ode")
    with caplog.at_level("WARNING", logger="bngsim"):
        found = sim.steady_state_batch(entries, n_workers=n_workers, **_SS)
    fd = bngsim.Simulator(bngsim.Model.from_net(_net(data_dir)), method="ode", jacobian="fd")
    for got, want in zip(found, fd.steady_state_batch(entries, **_SS), strict=True):
        assert got.converged and not got.solver_jacobian_retried
        np.testing.assert_allclose(got.concentrations, want.concentrations, rtol=1e-5, atol=1e-7)
    assert np.array_equal(found[1].concentrations, found[3].concentrations)
    assert not [r for r in caplog.records if FALLBACK.search(r.getMessage())]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_retried_steady_state_prints_what_fd_prints(
    method: str, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #2276, in the solver's own retry: on #867's model the march fails
    on the closed form, and again on FD. Standard error carries SUNDIALS' line
    for the FD march, as ``jacobian="fd"`` prints, and none for the attempt
    the retry replaced."""
    monkeypatch.delenv("BNGSIM_LOG_SPENT_BATCHES", raising=False)

    def solve(jacobian: str):
        sim = bngsim.Simulator(
            bngsim.Model.from_antimony_string(SINK), method="ode", jacobian=jacobian
        )
        return sim.steady_state(method=method), capfd.readouterr().err.count("[ERROR]")

    auto, auto_lines = solve("auto")
    _, fd_lines = solve("fd")
    assert auto.solver_jacobian_retried
    assert fd_lines >= 1
    assert auto_lines == fd_lines


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["time_course", "steady_state"])
def test_log_spent_batches_keeps_the_replaced_attempts_line(
    kind: str, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """BNGSIM_LOG_SPENT_BATCHES=1 asks for everything SUNDIALS says, so it keeps
    the [ERROR] line of the attempt the retry replaced: more lines than an
    explicit ``jacobian="fd"`` run prints."""
    monkeypatch.setenv("BNGSIM_LOG_SPENT_BATCHES", "1")

    def lines(jacobian: str) -> int:
        sim = bngsim.Simulator(
            bngsim.Model.from_antimony_string(SINK), method="ode", jacobian=jacobian
        )
        if kind == "time_course":
            sim.run(**SINK_WINDOW)
        else:
            sim.steady_state(method="integration")
        return capfd.readouterr().err.count("[ERROR]")

    assert lines("auto") > lines("fd")
