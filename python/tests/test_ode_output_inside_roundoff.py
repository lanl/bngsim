"""An ODE output point too close to the time a run stands at for CVODE.

CVODE does not integrate over less than about twice the doubles' spacing at
the time it stands at ("tout too close to t0"), and bngsim takes an output
point inside that band as reached, its row the state where the run stands
(issue #1501): replicate samples at t = 0, ``[0, 0, 0, 5]``. Far from 0 the band
is wide: at t = 1e17 the doubles are 16 apart and the band 44. A -> B at k = 1
over (1e17, 1e17 + 64) came back B = 0 at t0 + 16 and t0 + 32, where B is 1,
and over (1e17, 1e17 + 10) its 11 output times rounded onto t0 six times and
t0 + 16 five, every row B = 0: no error and no warning.

Such an output is refused where any species would move past its error weight,
atol_i + rtol·|y_i|, over the distance at its rate there; the closed form,
B = 1 - e^-(t - t0), is the oracle. An output inside the band where the model
barely moves keeps the row it had, as repeated samples do, and so does a grid
whose times round onto each other where the rows are right: each is the state
at the time it reports.
"""

from __future__ import annotations

import warnings

import bngsim
import numpy as np
import pytest

CANNOT = "CVODE cannot integrate over"
DECAY = "species A = 1, B = 0; k = 1; J1: A -> B; k*(1 + 0*time)*A;"  # reads the clock
EVENT = DECAY + " E1: at time > 2e17: A = 1;"


def _sim(text: str = DECAY, **kw) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(bngsim.Model.from_antimony_string(text), "ode", **kw)


@pytest.mark.parametrize(
    ("text", "times"),
    [
        (DECAY, {"t_span": (1e17, 1e17 + 64), "n_points": 5}),
        (DECAY, {"t_span": (1e17, 1e17 + 160), "n_points": 11}),
        (DECAY, {"sample_times": [1e17, 1e17 + 16, 1e17 + 64]}),
        (DECAY, {"t_span": (1e17, 1e17 + 10), "n_points": 2}),
        # Grids finer than the doubles: their times round onto t0 and t0 + 16,
        # and on main every row was B = 0.
        (DECAY, {"t_span": (1e17, 1e17 + 10), "n_points": 11}),
        (DECAY, {"t_span": (1e17, 1e17 + 16), "n_points": 5}),
        # An event takes the run down the other loop.
        (EVENT, {"sample_times": [1e17, 1e17 + 16, 1e17 + 64]}),
    ],
    ids=[
        "grid",
        "a longer grid",
        "sample times",
        "two points",
        "a grid finer than the doubles",
        "another grid finer than the doubles",
        "the event loop",
    ],
)
def test_an_output_inside_the_band_where_the_model_moves_is_refused(text, times):
    sim = _sim(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        says = "too coarse to place a switch or an event" if text is EVENT else CANNOT
        with pytest.raises(bngsim.UsageError, match=says) as info:
            sim.run(**times, start="initial")
    assert info.value.code == "usage.span_out_of_reach"
    assert "nearer t = 0" in str(info.value)
    assert not [w for w in caught if issubclass(w.category, bngsim.RoundoffStepWarning)]
    # And it moved nothing: the same Simulator runs a span inside reach.
    r = sim.run(t_span=(0.0, 5.0), n_points=6, start="initial")
    np.testing.assert_allclose(np.asarray(r.species)[:, 0], np.exp(-np.arange(6.0)), rtol=1e-5)


def test_repeated_samples_at_the_start_keep_their_rows():
    # Issue #1501: the start state at each time named again.
    r = _sim().run(sample_times=[0.0, 0.0, 0.0, 5.0], start="initial")
    s = np.asarray(r.species)
    np.testing.assert_array_equal(s[:3, 1], 0.0)
    np.testing.assert_allclose(s[3, 1], 1.0 - np.exp(-5.0), rtol=1e-6)


def test_an_output_inside_the_band_where_the_model_barely_moves_is_kept():
    # k = 1e-30: over 16 time units B moves 1.6e-29, under its error weight,
    # so the start state is the row there, as it was.
    r = _sim(DECAY.replace("k = 1;", "k = 1e-30;")).run(
        sample_times=[1e17, 1e17 + 16, 1e17 + 1e20], start="initial"
    )
    s = np.asarray(r.species)
    assert s[1, 1] == 0.0
    np.testing.assert_allclose(s[2, 1], 1e-10, rtol=1e-6)


def test_a_grid_whose_times_round_together_keeps_rows_that_are_right():
    # A model that reads no clock is run on its own from 0, where the band is
    # negligible: 11 points over (1e15, 1e15 + 1), the doubles 0.125 apart,
    # report the doubles nearest, some twice, each row the state at its time.
    r = _sim("species A = 1, B = 0; k = 1; J1: A -> B; k*A;").run(
        t_span=(1e15, 1e15 + 1.0), n_points=11, start="initial"
    )
    elapsed = np.asarray(r.time) - 1e15
    assert len(set(elapsed.tolist())) < len(elapsed)
    np.testing.assert_allclose(np.asarray(r.species)[:, 0], np.exp(-elapsed), rtol=0, atol=3e-6)


def _dosed(t_dose: float) -> str:
    # Molecules, hours: a ligand bolus on a measured time binds a receptor at
    # kon·R = 360 per hour.
    return (
        "species L = 0, R = 1e4, C = 0; kon = 3.6e-2; koff = 36; "
        "J1: L + R -> C; kon*L*R; J2: C -> L + R; koff*C; "
        f"E1: at time >= {t_dose}: L = 1e6;"
    )


@pytest.mark.parametrize(("t_dose", "t_end", "n_points"), [(0.3, 1.0, 11), (47.9, 48.0, 481)])
def test_a_sample_a_double_after_a_dose_keeps_its_row(t_dose, t_end, n_points):
    # A plotting grid merged with the measured times (np.union1d) holds both
    # 0.3 and 0.1 * 3 = 0.30000000000000004. The run restarts on the dose, and
    # the next sample is a double later: C moves by kon·L·R times that gap,
    # 2e-8 of the 1e4 it reaches at the first dose and 2.6e-6 at the second,
    # past its weight of atol alone where it stands at 0, but 2e-12 and 2.6e-10
    # of the model's time scale. The row there is the run's, as on main.
    grid = np.linspace(0.0, t_end, n_points)
    times = np.union1d(grid, [t_dose])
    i = int(np.searchsorted(times, t_dose))
    assert 0.0 < times[i + 1] - times[i] < 1e-14
    r = _sim(_dosed(t_dose)).run(sample_times=list(times), start="initial")
    s = np.asarray(r.species)
    np.testing.assert_array_equal(s[i], [1e6, 1e4, 0.0])
    assert s[i + 1, 2] < 1e-5
    # Every other row is the run's on the grid alone.
    on_grid = np.asarray(
        _sim(_dosed(t_dose)).run(sample_times=list(grid), start="initial").species
    )
    np.testing.assert_allclose(np.delete(s, i + 1, axis=0), on_grid, rtol=1e-5, atol=1e-3)


@pytest.mark.previous_engine
def test_an_output_inside_the_band_after_a_step_where_the_model_moves_is_refused():
    # The cold loop's other exit: a delayed bolus executes 32 before an output
    # at 1e17, where the doubles are 16 apart, and the row there was the state
    # the bolus left, A = 1 and B = 0, where B is 1 - e^-32.
    text = (
        "species A = 0, B = 0; k = 1; J1: A -> B; k*A; "
        "E1: at 2048 after (time >= 1e17 + 2048): A = 1;"
    )
    t0 = 1e17
    with pytest.raises(bngsim.UsageError, match=CANNOT) as info:
        _sim(text).run(sample_times=[t0, t0 + 4096 + 32, t0 + 8192], start="initial")
    assert info.value.code == "usage.span_out_of_reach"
    # 64 after it, outside the band, the output is integrated to.
    r = _sim(text).run(sample_times=[t0, t0 + 4096 + 64, t0 + 8192], start="initial")
    np.testing.assert_allclose(np.asarray(r.species)[1:, 1], 1.0, rtol=1e-6)


@pytest.mark.parametrize(("t_dose", "t_end", "n_points"), [(0.3, 1.0, 11), (47.9, 48.0, 481)])
def test_a_dose_a_double_before_its_grid_sample_keeps_its_row_at_a_tight_tolerance(
    t_dose, t_end, n_points
):
    # np.linspace(0, 1, 11)[3] is 0.30000000000000004 and np.linspace(0, 48,
    # 481)[479] is 47.900000000000006, each a double after the dose. At rtol
    # 1e-12 the gap is 2e-12 and 2.6e-10 of the model's time scale, more than
    # rtol of it, and main's row there is right to that: the band check holds
    # a row to no less than kInBandScales (1e-8) of the time scale.
    grid = np.linspace(0.0, t_end, n_points)
    i = int(np.searchsorted(grid, t_dose))
    assert 0.0 < grid[i] - t_dose < 1e-14
    r = _sim(_dosed(t_dose)).run(sample_times=list(grid), start="initial", rtol=1e-12, atol=1e-12)
    s = np.asarray(r.species)
    assert s[i, 2] < 1e-5
    default = np.asarray(
        _sim(_dosed(t_dose)).run(sample_times=list(grid), start="initial").species
    )
    np.testing.assert_allclose(s, default, rtol=1e-6, atol=1e-3)


def test_a_slow_model_far_out_is_refused_where_its_row_is_past_tolerance():
    # A -> B at k = 1e-7, an output 16 after t = 1e17: 1.6e-6 of the model's
    # time scale, 1e7. On main its row was the start state, B = 0, where B is
    # 1 - e^-1.6e-6 = 1.6e-6, 160 times atol.
    slow = DECAY.replace("k = 1;", "k = 1e-7;")
    with pytest.raises(bngsim.UsageError, match=CANNOT) as info:
        _sim(slow).run(sample_times=[1e17, 1e17 + 16, 1e17 + 64], start="initial")
    assert info.value.code == "usage.span_out_of_reach"
