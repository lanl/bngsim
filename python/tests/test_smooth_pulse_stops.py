"""Issue #1286: a smooth narrow bump of the clock in a rate law is not stepped over.

X -> Y at a Gaussian of area 0.5 in a counter T fed at rate 2, centred at T =
50 (t = 25): the exposure is 0.25, so Y(30) = 10·(1 - e^(-1/4)) = 2.211992
whatever the width. Away from the bump the rate is exactly 0 in doubles
(exp(-10^4) underflows), CVODE's error estimate is 0, and its step grew until
one spanned the bump: Y(30) came back 0 at every tolerance, on dense output and
in sensitivity runs, with no word. A stop at the bump's centre now lands the
step on its peak.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._smooth_pulses import smooth_pulse_stops

EXACT = 10.0 * (1.0 - math.exp(-0.25))
GAUSS = "kx*0.5/(s*sqrt(_pi))*exp(-((CLK-c)/s)^2)"
SECH2_COSH = "kx*0.25/s/cosh((CLK-c)/s)^2"
SECH2_TANH = "kx*0.25/s*(1-tanh((CLK-c)/s)^2)"


@pytest.fixture
def model(tmp_path):
    def build(
        law: str,
        s: float,
        *,
        clock: str = "Tobs",
        c: float = 50.0,
        feed: str = "k_clock",
        width: str = "s",
    ) -> bngsim.Model:
        path = tmp_path / "pulse.net"
        path.write_text(
            f"begin parameters\n 1 kx 1\n 2 k_clock 2\n 3 c {c!r}\n 4 {width} {s!r}\n"
            "end parameters\n"
            "begin species\n 1 T() 0\n 2 X() 10\n 3 Y() 0\nend species\n"
            f"begin functions\n 1 f() {law.replace('CLK', clock)}\nend functions\n"
            f"begin reactions\n 1 0 1 {feed}\n 2 2 3 f #_FUNC\nend reactions\n"
            "begin groups\n 1 Tobs 1\nend groups\n"
        )
        return bngsim.Model.from_net(str(path))

    return build


def _y_end(m, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = bngsim.Simulator(m, method="ode").run(t_span=(0, 30), **kw)
    return float(np.asarray(r.species)[-1, 2])


@pytest.mark.parametrize("law", [GAUSS, SECH2_COSH, SECH2_TANH], ids=["gauss", "sech2", "1-tanh2"])
@pytest.mark.parametrize("s", [0.005, 0.5])
@pytest.mark.parametrize("rtol", [1e-6, 1e-12])
def test_a_bump_in_a_counter_is_integrated(model, law, s, rtol):
    """On main, Y(30) = 0 in every one of these."""
    y = _y_end(model(law, s), n_points=3, rtol=rtol, atol=rtol * 1e-2)
    assert y == pytest.approx(EXACT, rel=max(1e2 * rtol, 1e-8))


def test_a_bump_in_literal_time_is_integrated(model):
    """The same bump in time(), centred at t = 25 (width 0.25 in time)."""
    m = model("kx*0.25/(s*sqrt(_pi))*exp(-((CLK-c)/s)^2)", 0.25, clock="time()", c=25.0)
    assert _y_end(m, n_points=3, rtol=1e-9, atol=1e-11) == pytest.approx(EXACT, rel=1e-6)


def test_dense_output_does_not_step_over_it_either(model):
    """CV_NORMAL interpolates output points and does not bound the step."""
    assert _y_end(model(GAUSS, 0.005), n_points=301, rtol=1e-9, atol=1e-11) == pytest.approx(
        EXACT, rel=1e-6
    )


def test_a_sensitivity_run_integrates_the_bump(model):
    """Y(30) = 10(1 - e^(-kx/4)), so dY/dkx = 2.5·e^(-kx/4) = 1.947 at kx = 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(model(GAUSS, 0.5), method="ode", sensitivity_params=["kx"])
        r = sim.run(t_span=(0, 30), n_points=3, rtol=1e-9, atol=1e-11)
    assert float(np.asarray(r.species)[-1, 2]) == pytest.approx(EXACT, rel=1e-6)
    assert float(np.asarray(r.sensitivities)[-1, 2, 0]) == pytest.approx(
        2.5 * math.exp(-0.25), rel=1e-5
    )


def test_the_stop_is_at_the_centre(model):
    """Centre T = 50 on a counter fed at rate 2 from 0: t = 25."""
    stops = smooth_pulse_stops(model(GAUSS, 0.5)._core, 0.0, 30.0)
    assert [s.time for s in stops] == pytest.approx([25.0])


def test_a_stop_outside_the_run_is_not_placed(model):
    assert smooth_pulse_stops(model(GAUSS, 0.5)._core, 0.0, 20.0) == []


@pytest.mark.parametrize(
    "law",
    [
        pytest.param("kx*0.5/(s*_pi)/(1+((CLK-c)/s)^2)", id="lorentzian (never underflows)"),
        pytest.param("kx*exp(-0.1*CLK)", id="an exponential decay of the clock"),
        pytest.param("kx*exp(-((Xo-c)/s)^2)", id="a bump of the state, not the clock"),
    ],
)
def test_no_stop_where_there_is_no_bump_of_a_clock(tmp_path, law):
    """Control: nothing placed, so the run steps as it did."""
    path = tmp_path / "none.net"
    path.write_text(
        "begin parameters\n 1 kx 1\n 2 k_clock 2\n 3 c 50\n 4 s 0.5\nend parameters\n"
        "begin species\n 1 T() 0\n 2 X() 10\n 3 Y() 0\nend species\n"
        f"begin functions\n 1 f() {law.replace('CLK', 'Tobs')}\nend functions\n"
        "begin reactions\n 1 0 1 k_clock\n 2 2 3 f #_FUNC\nend reactions\n"
        "begin groups\n 1 Tobs 1\n 2 Xo 2\nend groups\n"
    )
    assert smooth_pulse_stops(bngsim.Model.from_net(str(path))._core, 0.0, 30.0) == []


def _functions(tmp_path, *functions: str) -> bngsim.Model:
    path = tmp_path / "fns.net"
    path.write_text(
        "begin parameters\n 1 kx 1\n 2 k_clock 2\n 3 c 25\n 4 s 0.25\n 5 dG -3\n 6 RT 2.5\n"
        "end parameters\n"
        "begin species\n 1 T() 0\n 2 X() 10\n 3 Y() 0\nend species\n"
        "begin functions\n"
        + "".join(f" {i} {f}\n" for i, f in enumerate(functions, 1))
        + "end functions\n"
        "begin reactions\n 1 0 1 k_clock\n 2 2 3 f #_FUNC\nend reactions\n"
        "begin groups\n 1 Tobs 1\n 2 Xo 2\nend groups\n"
    )
    return bngsim.Model.from_net(str(path))


@pytest.mark.parametrize(
    "functions",
    [
        pytest.param(["f() kx*exp(-dG/RT)"], id="a Boltzmann factor: no clock"),
        pytest.param(["f() kx*exp(-((Xo-c)/s)^2)"], id="a bump of the state"),
        pytest.param(
            ["g() if(time()<1,Xo,7)", "f() kx*exp(0.9*g())"], id="the clock beside the state"
        ),
        pytest.param(["f() kx*_e^(-dG/RT)"], id="_e^ of no clock"),
    ],
)
def test_a_call_that_is_no_bump_of_a_clock_is_not_parsed(tmp_path, monkeypatch, functions):
    """MODEL1006230090's rate laws call exp 22 times, none of them on a clock.
    Inlining every rate law that held one and parsing it took over 7 minutes
    a run there. Read from the texts, such a call is answered at once."""

    def inlined(*a, **k):
        raise AssertionError("the rate laws were inlined")

    monkeypatch.setattr("bngsim._switch_sensitivity._rate_law_flat_parts", inlined)
    assert smooth_pulse_stops(_functions(tmp_path, *functions)._core, 0.0, 30.0) == []


@pytest.mark.parametrize(
    "functions",
    [
        pytest.param(["g() -((time()-c)/s)^2", "f() kx*exp(g())"], id="through a function"),
        pytest.param(["g() (Tobs-50)/0.5", "f() kx*exp(-g()^2)"], id="a counter, through one"),
    ],
)
def test_a_bump_named_through_another_function_is_found(tmp_path, functions):
    """The clock read through the functions a call names is still a clock."""
    stops = smooth_pulse_stops(_functions(tmp_path, *functions)._core, 0.0, 30.0)
    assert [s.time for s in stops] == pytest.approx([25.0])


def test_models_alike_but_for_the_feed_do_not_share_stops(model):
    """The same functions, values and state, with the counter fed at 1 (kx) in
    place of 2: the centre T = 50 is at t = 50. Asked after the model fed at 2,
    it was handed that model's stop at t = 25, and stepped over its own bump."""
    assert [s.time for s in smooth_pulse_stops(model(GAUSS, 0.05)._core, 0.0, 60.0)] == [25.0]
    fed_at_1 = model(GAUSS, 0.05, feed="kx")
    assert [s.time for s in smooth_pulse_stops(fed_at_1._core, 0.0, 60.0)] == [50.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = bngsim.Simulator(fed_at_1, method="ode").run(
            t_span=(0, 60), n_points=3, rtol=1e-9, atol=1e-11
        )
    # Area 0.5 in T, fed at 1: the exposure is 0.5.
    assert float(np.asarray(r.species)[-1, 2]) == pytest.approx(
        10.0 * (1.0 - math.exp(-0.5)), rel=1e-6
    )


def test_a_width_named_for_a_python_keyword(model):
    """`lambda` is parsed under an alias (GH #108), and was left in the argument
    as a second symbol: no stop, and Y(30) = 0."""
    law = "kx*0.5/(lambda*sqrt(_pi))*exp(-((CLK-c)/lambda)^2)"
    m = model(law, 0.005, width="lambda")
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
    assert _y_end(model(law, 0.005, width="lambda"), n_points=3, rtol=1e-9, atol=1e-11) == (
        pytest.approx(EXACT, rel=1e-6)
    )


def test_e_to_a_power_is_a_gaussian(model):
    """`_e^q` is parsed as exp(q), and was not read for a bump: Y(30) = 0."""
    law = "kx*0.5/(s*sqrt(_pi))*_e^(-((CLK-c)/s)^2)"
    assert _y_end(model(law, 0.005), n_points=3, rtol=1e-9, atol=1e-11) == pytest.approx(
        EXACT, rel=1e-6
    )


def test_a_width_of_zero_costs_no_other_bump_its_stop(tmp_path):
    """A width of 0 at a scan point puts zoo in its argument. It raised out of
    the whole model's stops, on every run, and the other bump's went with it."""
    path = tmp_path / "zero.net"
    path.write_text(
        "begin parameters\n 1 kx 1\n 2 k_clock 2\n 3 c 50\n 4 s 0.5\n 5 s0 0\n"
        "end parameters\n"
        "begin species\n 1 T() 0\n 2 X() 10\n 3 Y() 0\nend species\n"
        "begin functions\n 1 f() kx*exp(-((Tobs-c)/s)^2)\n"
        " 2 g() kx*exp(-((Tobs-20)/s0)^2)\nend functions\n"
        "begin reactions\n 1 0 1 k_clock\n 2 2 3 f #_FUNC\n 3 2 3 g #_FUNC\nend reactions\n"
        "begin groups\n 1 Tobs 1\nend groups\n"
    )
    core = bngsim.Model.from_net(str(path))._core
    assert [s.time for s in smooth_pulse_stops(core, 0.0, 30.0)] == [25.0]


def test_a_bump_centred_past_the_end_of_the_run(model):
    """Centred at t = 30.05, a width (0.05 in time) past the end: a fifth of
    its area is inside the run. With no stop there, the last step was taken
    over the rise and the peak, and Y(30) came back 0."""
    stops = smooth_pulse_stops(model(GAUSS, 0.1, c=60.1)._core, 0.0, 30.0)
    assert [s.time for s in stops] == [30.0]
    reference = _y_end(model(GAUSS, 0.1, c=60.1), n_points=3, rtol=1e-9, atol=1e-11, max_step=1e-3)
    assert reference == pytest.approx(10.0 * (1.0 - math.exp(-0.25 * 0.5 * math.erfc(1.0))))
    got = _y_end(model(GAUSS, 0.1, c=60.1), n_points=3, rtol=1e-9, atol=1e-11)
    assert got == pytest.approx(reference, rel=1e-6)


def test_a_counter_in_substance_units_is_read_as_its_amount():
    """In a compartment of size 2, a substance-units counter fed at 2 has a
    stored value moving at 1 and an amount, which the rate law reads, moving
    at 2. Read at the stored rate, the stop came at t = 50 for a bump at 25."""
    pytest.importorskip("antimony")
    src = """
      compartment C = 2
      substanceOnly species T in C; T = 0
      species X in C = 10; species Y in C = 0
      kx = 1; c = 50; s = 0.05; k_clock = 2
      J0: -> T; k_clock
      J1: X -> Y; kx*0.5/(s*sqrt(pi))*exp(-((T-c)/s)^2)*X
    """
    m = bngsim.Model.from_antimony_string(src)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == pytest.approx([25.0])
    y = list(m._core.species_names).index("Y")

    def y_end(**kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = bngsim.Simulator(bngsim.Model.from_antimony_string(src), method="ode").run(
                t_span=(0, 30), n_points=3, rtol=1e-9, atol=1e-11, **kw
            )
        return float(np.asarray(r.species)[-1, y])

    reference = y_end(max_step=2e-3)
    assert reference > 1.0
    assert y_end() == pytest.approx(reference, rel=1e-6)


def test_a_bump_elsewhere_keeps_the_refusal_of_an_event_on_two_switches():
    """An event moved by `tau` fires at t = 5, where a rate law reading X and
    one that does not switch: the first does not commute with the event, so
    the sensitivity does not exist there (#767). The probes that ask both are
    handed over where an instant has more than one crossing, and the bump's
    stop at t = 20, counted as one more switch instant, dropped them: the run
    returned a dX/dtau in place of the refusal."""
    pytest.importorskip("antimony")
    m = bngsim.Model.from_antimony_string(
        """
        species T = 0; species X = 10; species Y = 0; species Z = 0
        tau = 5; k1 = 1; k2 = 2; kz = 1; cc = 20; s = 0.05
        J0: -> T; 1
        J1: X -> Y; piecewise(k1, time > 5, 0)*X
        J2: -> Y; piecewise(k2, T > 5, 0)
        J3: -> Z; kz*exp(-((time-cc)/s)^2)
        E1: at time > tau: X = X + 5
        """
    )
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [20.0]
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=["tau"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            bngsim.SimulationError,
            match="which crosses first changes the result",
        ):
            sim.run(t_span=(0, 30), n_points=4, rtol=1e-10, atol=1e-12)


def test_e_to_a_power_written_as_pow_is_a_gaussian(model):
    """`pow(_e, q)` is parsed as exp(q), and was not read for a bump."""
    law = "kx*0.5/(s*sqrt(_pi))*pow(_e, -((CLK-c)/s)^2)"
    assert _y_end(model(law, 0.005), n_points=3, rtol=1e-9, atol=1e-11) == pytest.approx(
        EXACT, rel=1e-6
    )


def test_a_bump_on_a_switch_keeps_the_switch_s_stop(tmp_path):
    """A Gaussian centred on `time() >= 10`. At rtol 1e-2 the switch's stop is
    the double before its flip (#1226); merged as the later of two on literal
    time, the bump's stop at 10 took its place, and Y(20) was 10.0005."""
    path = tmp_path / "on_switch.net"
    path.write_text(
        "begin parameters\n 1 k 1\nend parameters\n"
        "begin species\n 1 Y() 0\n 2 Z() 0\nend species\n"
        "begin functions\n 1 f() if(time()>=10,k,0)\n"
        " 2 g() k*exp(-((time()-10)/0.3)^2)\nend functions\n"
        "begin reactions\n 1 0 1 f #_FUNC\n 2 0 2 g #_FUNC\nend reactions\n"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode").run(
            t_span=(0, 20), n_points=3, rtol=1e-2, atol=1e-4
        )
    assert float(np.asarray(r.species)[-1, 0]) == pytest.approx(10.0, rel=1e-12)


def test_a_counter_an_event_resets_is_stopped_on_once_and_says_so():
    """T fed at 2 and reset to 0 at 100: its bump at 50 comes at t = 25, 75 and
    125. The stop is placed from T's value at the start, so only the first is
    stopped on; the warning says the passes after a reset are not."""
    pytest.importorskip("antimony")
    m = bngsim.Model.from_antimony_string(
        """
        species T = 0; species X = 10; species Y = 0
        kx = 1; c = 50; s = 0.05; k_clock = 2
        J0: -> T; k_clock
        J1: X -> Y; kx*0.5/(s*sqrt(pi))*exp(-((T-c)/s)^2)*X
        E1: at T >= 100: T = 0
        """
    )
    with pytest.warns(UserWarning, match="an event assigns T"):
        stops = smooth_pulse_stops(m._core, 0.0, 40.0)
    assert [s.time for s in stops] == [25.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = bngsim.Simulator(m, method="ode").run(
            t_span=(0, 40), n_points=3, rtol=1e-9, atol=1e-11
        )
    y = list(m._core.species_names).index("Y")
    assert float(np.asarray(r.species)[-1, y]) == pytest.approx(EXACT, rel=1e-6)


class _CountingScan:
    """The bump-call pattern, counting the texts it is asked to search."""

    def __init__(self, pattern):
        self.pattern = pattern
        self.searched = 0

    def search(self, text):
        self.searched += 1
        return self.pattern.search(text)

    def finditer(self, text):
        return self.pattern.finditer(text)


@pytest.fixture
def scan(monkeypatch):
    import bngsim._smooth_pulses as spm

    counting = _CountingScan(spm._BUMP_CALL)
    monkeypatch.setattr(spm, "_BUMP_CALL", counting)
    return counting


def test_a_model_with_no_bump_call_is_scanned_once(tmp_path, scan):
    """Issue #2165: every run copied every function's text out of the core and
    searched it again, to find no pulse: 0.13 ms a run on BIOMD0000000575's 124
    functions and 0.73 ms on BIOMD0000001065's 966."""
    m = _functions(tmp_path, "g() kx*Xo", "f() g()/(1+Xo)")
    assert smooth_pulse_stops(m._core, 0.0, 30.0) == []
    assert scan.searched == 2
    assert smooth_pulse_stops(m._core, 0.0, 30.0) == []
    assert smooth_pulse_stops(m._core, 5.0, 60.0) == []
    assert scan.searched == 2


def test_runs_of_a_model_with_no_bump_call_scan_it_once(tmp_path, scan):
    m = _functions(tmp_path, "g() kx*Xo", "f() g()/(1+Xo)")
    sim = bngsim.Simulator(m, method="ode")
    first = sim.run(t_span=(0, 30), n_points=4)
    m.reset()
    second = sim.run(t_span=(0, 30), n_points=4)
    assert scan.searched == 2
    np.testing.assert_array_equal(first.species, second.species)


def test_a_model_with_a_bump_is_scanned_once_and_keeps_its_stop(model, scan):
    m = model(GAUSS, 0.5)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
    first = scan.searched
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
    assert scan.searched == first
    # Another span is resolved again, from the texts read the first time.
    assert smooth_pulse_stops(m._core, 0.0, 20.0) == []
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 40.0)] == [25.0]


def test_a_core_that_takes_no_weak_reference_is_scanned_each_time(scan):
    class Core:
        __slots__ = ("function_expressions",)

    core = Core()
    core.function_expressions = ["kx*Xo"]
    assert smooth_pulse_stops(core, 0.0, 30.0) == []
    assert smooth_pulse_stops(core, 0.0, 30.0) == []
    assert scan.searched == 2


def test_the_scan_keeps_no_model_alive(tmp_path):
    import gc
    import weakref

    import bngsim._smooth_pulses as spm

    m = _functions(tmp_path, "f() kx*Xo")
    smooth_pulse_stops(m._core, 0.0, 30.0)
    assert m._core in spm._TEXTS
    core = weakref.ref(m._core)
    del m
    gc.collect()
    assert core() is None


def _count_resolves(monkeypatch) -> list[tuple[float, float]]:
    """The windows the whole search runs for, from here on."""
    import bngsim._smooth_pulses as spm

    resolved: list[tuple[float, float]] = []
    real = spm._resolve

    def counted(core, t_start, t_end, *rest):
        resolved.append((t_start, t_end))
        return real(core, t_start, t_end, *rest)

    monkeypatch.setattr(spm, "_resolve", counted)
    return resolved


@pytest.mark.previous_engine
@pytest.mark.parametrize(
    "law",
    [
        pytest.param("kx*exp(-kx*time())", id="a decay of the clock"),
        pytest.param("kx*exp(0.1*time() - c)", id="a growth"),
        pytest.param("kx*(1 - tanh(c))*exp(-s*time())*cosh(2*s)", id="calls of constants"),
    ],
)
def test_a_law_that_is_no_bump_at_any_value_is_never_searched(tmp_path, monkeypatch, law):
    """Issue #2211: ``exp(-kd*time())`` is a decay at every kd, but each new
    value ran the whole search again to find no stop: 5 ms a point of a
    ``parameter_scan`` on a chain of 200 species, more than half the point."""
    import bngsim._smooth_pulses as spm

    resolved = _count_resolves(monkeypatch)
    m = _functions(tmp_path, f"f() {law}")
    sim = bngsim.Simulator(m, method="ode")
    for kx in (1.0, 2.0, 3.0):
        m.set_param("kx", kx)
        m.reset()
        sim.run(t_span=(0, 30), n_points=4)
    assert resolved == []
    assert spm._TEXTS[m._core] is None


@pytest.mark.previous_engine
@pytest.mark.parametrize("run_first", [True, False], ids=["after a run", "on a model never run"])
def test_run_batch_rows_are_not_scanned_again(tmp_path, monkeypatch, scan, run_first):
    """Each row runs on a clone, whose core is new, and read and scanned every
    function text again (issue #2211). A model never run is read at its first
    clone, so that every row after it is handed the answer too."""
    import bngsim._smooth_pulses as spm

    resolved = _count_resolves(monkeypatch)
    m = _functions(tmp_path, "f() kx*exp(-kx*time())", "g() kx*Xo")
    sim = bngsim.Simulator(m, method="ode")
    if run_first:
        sim.run(t_span=(0, 30), n_points=4)
    params = [{"kx": 1.0 + 0.5 * i} for i in range(4)]
    for _ in range(2):
        rows = sim.run_batch(params=params, t_span=(0, 30), n_points=4)
        assert len(rows) == 4
    assert scan.searched == 2  # the two texts, once
    assert resolved == []
    assert spm._TEXTS[m._core] is None
    assert spm._TEXTS[m.clone()._core] is None


def test_a_bump_of_literal_time_is_searched_again_only_for_what_it_reads(model, monkeypatch):
    """Keyed on every parameter and the whole state, a parameter the bump does
    not read, or a carried run's new state, ran the whole search again (issue
    #2211). The law reads c, s and kx; k_clock feeds T, which it does not."""
    import bngsim._smooth_pulses as spm

    resolved = _count_resolves(monkeypatch)
    m = model("kx*0.25/(s*sqrt(_pi))*exp(-((CLK-c)/s)^2)", 0.25, clock="time()", c=25.0)
    core = m._core
    assert [s.time for s in smooth_pulse_stops(core, 0.0, 30.0)] == [25.0]
    m.set_param("k_clock", 3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bngsim.Simulator(m, method="ode").run(t_span=(0, 30), n_points=3)
    assert [s.time for s in smooth_pulse_stops(core, 0.0, 30.0)] == [25.0]
    assert len(resolved) == 1
    m.set_param("c", 20.0)
    assert [s.time for s in smooth_pulse_stops(core, 0.0, 30.0)] == [20.0]
    assert len(resolved) == 2
    assert spm._KEYED_ON[core] == ("c", "kx", "s")
    clone = m.clone()
    clone.set_param("c", 15.0)
    assert [s.time for s in smooth_pulse_stops(clone._core, 0.0, 30.0)] == [15.0]
    assert [s.time for s in smooth_pulse_stops(core, 0.0, 30.0)] == [20.0]


def test_a_species_beside_a_bump_of_literal_time_is_not_read(tmp_path, monkeypatch):
    """``kx*Xo*exp(-((time()-c)/s)^2)``, as an SBML kinetic law names its
    species: the state is never put in, so Xo moves no stop, and the stops are
    keyed on the parameters (issue #2211)."""
    import bngsim._smooth_pulses as spm

    resolved = _count_resolves(monkeypatch)
    m = _functions(tmp_path, "f() kx*Xo*exp(-((time()-c)/s)^2)")
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
    assert spm._KEYED_ON[m._core] == ("c", "kx", "s")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bngsim.Simulator(m, method="ode").run(t_span=(0, 30), n_points=2)
    m.set_param("k_clock", 4.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
    assert len(resolved) == 1
    m.set_param("c", 20.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [20.0]


def test_a_bump_of_time_beside_a_bump_of_a_counter_reads_the_state(tmp_path):
    """The bump of time alone would key the stops on its parameters; the one
    of the counter T, fed at k_clock, is at the time the counter reaches 30,
    which a carried run's state and the feed move."""
    m = _functions(tmp_path, "f() kx*exp(-((time()-c)/s)^2) + kx*exp(-((Tobs-30)/0.5)^2)")
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [15.0, 25.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bngsim.Simulator(m, method="ode").run(t_span=(0, 10), n_points=2)
    t_now = float(np.asarray(m._core.get_state())[0])
    assert t_now == pytest.approx(20.0)
    stops = [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)]
    assert stops == pytest.approx([(30.0 - t_now) / 2.0, 25.0])
    m.set_param("k_clock", 4.0)
    stops = [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)]
    assert stops == pytest.approx([(30.0 - t_now) / 4.0, 25.0])


def test_a_bump_of_a_counter_is_keyed_on_every_value(model):
    """A counter's rate is read from the right-hand side, which any parameter
    can move: the feed k_clock is read by no rate law with a bump call."""
    m = model(GAUSS, 0.5)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
    m.set_param("k_clock", 4.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [12.5]


def _centred(tmp_path, *laws: str) -> bngsim.Model:
    path = tmp_path / "centred.net"
    path.write_text(
        "begin parameters\n 1 kx 1\n 2 c0 10\n 3 c 2*c0\n 4 s 0.25\nend parameters\n"
        "begin species\n 1 X() 10\n 2 Y() 0\nend species\n"
        "begin functions\n"
        + "".join(f" {i} f{i}() {law}\n" for i, law in enumerate(laws, 1))
        + "end functions\nbegin reactions\n"
        + "".join(f" {i} 1 2 f{i} #_FUNC\n" for i in range(1, len(laws) + 1))
        + "end reactions\n"
    )
    return bngsim.Model.from_net(str(path))


def test_a_centre_read_through_a_derived_parameter(tmp_path):
    """``c = 2*c0``: the key holds c, which a write detaches, and c0."""
    m = _centred(tmp_path, "kx*exp(-((time()-c)/s)^2)")
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 40.0)] == [20.0]
    m.set_param("c0", 5.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 40.0)] == [10.0]
    m.set_param("c", 12.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 40.0)] == [12.0]


def test_a_centre_written_against_a_number(tmp_path):
    """``3c0`` reads c0 as ExprTk's lexer splits it from the 3."""
    m = _centred(tmp_path, "kx*exp(-((time()-3c0)/s)^2)")
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 40.0)] == [30.0]
    m.set_param("c0", 5.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 40.0)] == [15.0]


def test_a_quadratic_that_is_no_bump_at_these_values_is_one_at_others(tmp_path):
    """``exp(-dG*(time()-c)^2)`` rises at dG = -3, and is a bump at dG = 4: the
    answer that a model has no bump is read from its structure, not its values."""
    m = _functions(tmp_path, "f() kx*exp(-dG*(time()-c)^2)")
    assert smooth_pulse_stops(m._core, 0.0, 30.0) == []
    m.set_param("dG", 4.0)
    assert [s.time for s in smooth_pulse_stops(m._core, 0.0, 30.0)] == [25.0]
