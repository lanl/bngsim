"""An event on a clock trigger that no closed form solves fires in a run with
sensitivity columns, as it does in a plain run.

``at (floor((time % 24)/6) >= 2)`` changes at 12, 24, 36, ... and nothing but
reading the trigger places those times. A plain run stops on each. A run with
sensitivity columns was handed none of them for an event's trigger, because an
event has to be located as a root for its jump in the columns to be made, and a
stop ON its rise can hand the run a fire nobody located. So the event was found
only where a solver step happened to end while the trigger was true. With few
output rows the steps are long, a whole dose window fell inside one, and the
dose was skipped with nothing said: X(30) = 0 for 10 exp(-1.8), and a column of
zeros. A row in the window hid it, and so did a tight enough tolerance.

The run now stops a little PAST each change of such a trigger, which ends a
step where the trigger already reads its new value, and the root search finds
the change behind it.

Oracles: closed forms. Each event adds D to X, which decays at k, so

    X = sum over the doses of D exp(-k (t - t_dose)),
    dX/dk = -sum of (t - t_dose) D exp(-k (t - t_dose)),    dX/dD = X/D,

where the dose times are written out by hand, or, for a damped sine, solved for
here by bisection on the formula.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim import _switch_sensitivity

_K, _D = 0.1, 10.0
_DOSE = """\
species X; X = 0; k = 0.1; D = 10;
T = 0; T' = 1;
J: X -> ; k*X;
E: at ({trigger}): X = X + D;
"""
_TIGHT = {"rtol": 1e-9, "atol": 1e-11}


def _model(trigger, text=_DOSE):
    return bngsim.Model.from_antimony_string(text.format(trigger=trigger))


def _sim(trigger, params=("k", "D"), text=_DOSE, **kw):
    if params:
        kw["sensitivity_params"] = list(params)
    return bngsim.Simulator(_model(trigger, text), method="ode", **kw)


def _state(r, species="X"):
    return np.asarray(r.species)[:, list(r.species_names).index(species)]


def _columns(r, species="X"):
    return np.asarray(r.sensitivities)[:, list(r.species_names).index(species), :]


def _exact(times, doses, k=_K, D=_D):
    """X, dX/dk and dX/dD at each of *times*, one column each."""
    age = np.subtract.outer(np.asarray(times, float), np.asarray(doses, float))
    left = np.where(age >= 0.0, D * np.exp(-k * np.where(age >= 0.0, age, 0.0)), 0.0)
    x = left.sum(axis=1)
    return np.column_stack([x, -(age * left).sum(axis=1), x / D])


def _assert_exact(r, doses, rel=1e-6, **values):
    """Every row of the run is the closed form's, state and columns. (A row
    within 1e-9 of a dose may be read on either side of it.)"""
    times = np.asarray(r.time)
    away = np.abs(np.subtract.outer(times, np.asarray(doses, float))).min(axis=1) > 1e-9
    assert away.any()
    want = _exact(times, doses, **values)
    got = np.column_stack([_state(r), _columns(r)])
    assert got.shape == want.shape
    np.testing.assert_allclose(got[away], want[away], rtol=rel, atol=1e-7)


def _rises(value, threshold, t_end):
    """Where ``value(t) >= threshold`` becomes true in (0, t_end], by bisection
    from a grid of 0.01."""
    out = []
    grid = np.linspace(0.0, t_end, int(t_end * 100) + 1)
    for a, b in zip(grid, grid[1:], strict=False):
        if value(a) < threshold <= value(b):
            for _ in range(80):
                mid = 0.5 * (a + b)
                a, b = (a, mid) if value(mid) >= threshold else (mid, b)
            out.append(b)
    return out


def _damped(t):
    return math.exp(-t / 90.0) * math.sin(0.26 * t - 3.0)


_DAILY = [12.0, 36.0, 60.0, 84.0]
# trigger, and the times it becomes true in (0, 105]
_TRIGGERS = {
    "floor of a mod": ("floor(({t} % 24)/6) >= 2", _DAILY),
    "ceil of a mod": ("ceil(({t} % 24)/6) >= 3", _DAILY),
    "mod, strict": ("({t} % 24.5) > 12", [12.0, 36.5, 61.0, 85.5]),
    "mod squared": ("({t} % 24)*({t} % 24) >= 144", _DAILY),
    "mod of a floor": ("(floor({t}/6) % 4) >= 2", _DAILY),
    "exp of a mod": (
        "exp(({t} % 24)/10) >= 3.3",
        [24.0 * day + 10.0 * math.log(3.3) for day in range(4)],
    ),
    "negated": ("!(floor(({t} % 24)/6) < 2)", _DAILY),
    "two conditions": (
        "floor(({t} % 24)/6) >= 2 && ({t} % 24)*({t} % 24) < 400",
        _DAILY,
    ),
    "a short window": ("({t} % 24.5) > 12 && ({t} % 24.5) < 12.01", [12.0, 36.5, 61.0, 85.5]),
    # False for 0.2 in every 24.5, and the event is armed again only there.
    "a short gap": ("({t} % 24.5) > 0.2", [0.2, 24.7, 49.2, 73.7, 98.2]),
    # True at the multiples of 6 alone, one double each.
    "one instant": (
        "floor({t}/6)*6 >= {t} && {t} > 1",
        [6.0 * n for n in range(1, 18)],
    ),
    "damped sine": (
        "exp(-{t}/90)*sin(0.26*{t} - 3) >= 0.6",
        _rises(_damped, 0.6, 105.0),
    ),
}

# On a counter species these are refused, by name, before the run starts.
_ON_TIME_ALONE = {"negated", "two conditions", "a short window", "one instant"}


@pytest.mark.parametrize(("rows", "t_end"), [(2, 62.0), (5, 105.0), (2001, 105.0)])
@pytest.mark.parametrize(
    ("shape", "clock"),
    [(s, c) for s in _TRIGGERS for c in ("time", "T") if c == "time" or s not in _ON_TIME_ALONE],
)
def test_every_dose_is_given_in_a_run_with_columns(shape, clock, rows, t_end):
    """On literal time and on a counter species, with few rows and many. With
    2 rows to t = 62 and with 5 to t = 105 every shape lost doses, or came back
    as the undosed 0; with many rows all but "one instant" were right."""
    trigger, doses = _TRIGGERS[shape]
    r = _sim(trigger.format(t=clock)).run(t_span=(0.0, t_end), n_points=rows, **_TIGHT)
    _assert_exact(r, doses)


def test_the_reported_case():
    """X(30) was 0.0 and both columns 0, at the default tolerances."""
    r = _sim("floor((time % 24)/6) >= 2").run(t_span=(0.0, 30.0), n_points=2)
    assert _state(r)[-1] == pytest.approx(10.0 * math.exp(-1.8), rel=1e-5)
    assert _columns(r)[-1] == pytest.approx([-180.0 * math.exp(-1.8), math.exp(-1.8)], rel=1e-5)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e5])
def test_whatever_the_unit_of_time(scale):
    """The stop goes past the change by a share of the run's own times."""
    text = _DOSE.replace("k = 0.1", f"k = {0.1 / scale!r}")
    trigger = f"floor((time % {24 * scale!r})/{6 * scale!r}) >= 2"
    r = _sim(trigger, text=text).run(t_span=(0.0, 30.0 * scale), n_points=2, **_TIGHT)
    want = _exact([30.0], _DAILY)[0] * [1.0, scale, 1.0]
    got = [_state(r)[-1], *_columns(r)[-1]]
    assert got == pytest.approx(want.tolist(), rel=1e-6)


# ── The other ways to run with columns ──────────────────────────────────────
_FLOOR = "floor((time % 24)/6) >= 2"


def test_an_initial_value_column():
    """A run with that column alone is a run with columns too."""
    text = _DOSE + "species W; W = 2;\n"
    sim = bngsim.Simulator(_model(_FLOOR, text), method="ode", sensitivity_ic=["W"])
    r = sim.run(t_span=(0.0, 62.0), n_points=2, **_TIGHT)
    assert _state(r)[-1] == pytest.approx(_exact([62.0], _DAILY)[0][0], rel=1e-6)
    column = np.asarray(r.sensitivities_ic)[-1, :, 0]
    assert column[list(r.species_names).index("W")] == pytest.approx(1.0)
    assert column[list(r.species_names).index("X")] == 0.0


@pytest.mark.parametrize("trigger", [_FLOOR.replace("time", "T"), "exp((T % 24)/10) >= 3.3"])
@pytest.mark.parametrize("by", ["parameter", "initial value"])
def test_a_column_that_moves_the_dose_through_the_counter(trigger, by):
    """T starts at T0 and the dose comes when T reaches 12 (or 10 ln 3.3), so
    raising T0 brings it forward: dX/dT0 = -k X. Both came back as 0."""
    text = _DOSE.replace("T = 0;", "T0 = 0; T = T0;")
    asked = {"sensitivity_params": ["T0"]} if by == "parameter" else {"sensitivity_ic": ["T"]}
    sim = bngsim.Simulator(_model(trigger, text), method="ode", **asked)
    r = sim.run(t_span=(0.0, 30.0), n_points=2, **_TIGHT)
    dose = 12.0 if "floor" in trigger else 10.0 * math.log(3.3)
    x = _exact([30.0], [dose])[0][0]
    columns = r.sensitivities if by == "parameter" else r.sensitivities_ic
    assert _state(r)[-1] == pytest.approx(x, rel=1e-6)
    assert np.asarray(columns)[-1, list(r.species_names).index("X"), 0] == pytest.approx(
        -_K * x, rel=1e-6
    )


def test_a_batch_of_parameter_sets():
    """Each row's dose times are read from its own parameters."""
    text = _DOSE.replace("D = 10;", "D = 10; tau = 2;")
    sets = [
        {"k": k, "D": D, "tau": tau}
        for k, D, tau in [(0.1, 10.0, 2.0), (0.05, 5.0, 3.0), (0.2, 10.0, 1.0)]
    ]
    results = _sim("floor((time % 24)/6) >= tau", text=text).run_batch(
        t_span=(0.0, 62.0), n_points=2, params=sets, **_TIGHT
    )
    for given, r in zip(sets, results, strict=True):
        doses = [24.0 * day + 6.0 * given["tau"] for day in range(3)]
        _assert_exact(r, doses, k=given["k"], D=given["D"])


def test_columns_computed_in_chunks():
    r = _sim(_FLOOR).compute_all_sensitivities(
        t_span=(0.0, 62.0), n_points=2, params=["k", "D"], chunk_size=1, **_TIGHT
    )
    _assert_exact(r, _DAILY)


def test_a_run_in_legs():
    """Columns carried over legs that end past a dose, on one, and before one."""
    sim = _sim(_FLOOR)
    sim.run(t_span=(0.0, 30.0), n_points=2, **_TIGHT)
    for a, b in [(30.0, 60.0), (60.0, 83.0), (83.0, 100.0)]:
        r = sim.run(t_span=(a, b), n_points=2, carry_sensitivities=True, **_TIGHT)
    assert [_state(r)[-1], *_columns(r)[-1]] == pytest.approx(
        _exact([100.0], _DAILY)[0].tolist(), rel=1e-6
    )


def test_an_event_that_changes_another_species_rate():
    """The event sets a rate, not an amount: Y = r (t - 12) behind it, so
    dY/dr = t - 12. (Set again to the same at 60 and at 108.)"""
    text = (
        "species Y; Y = 0; rate = 0; r = 2;\nJ: -> Y; rate;\n"
        "On: at (floor((time % 48)/6) >= 2): rate = r;\n"
    )
    r = _sim("", ["r"], text=text).run(t_span=(0.0, 150.0), n_points=2, **_TIGHT)
    assert _state(r, "Y")[-1] == pytest.approx(276.0, rel=1e-7)
    assert _columns(r, "Y")[-1] == pytest.approx([138.0], rel=1e-7)


# ── Rows close to the dose ──────────────────────────────────────────────────
@pytest.mark.parametrize("ulps", [-5000, -200, -1, 0, 1, 50, 300, 5000])
@pytest.mark.parametrize("trigger", [_FLOOR, "ceil((time % 24)/6) >= 3"])
def test_a_row_close_to_the_dose_is_the_plain_runs(trigger, ulps):
    """A stop ON the change would be refused with a row a double before it (the
    integrator returns such a stop without searching for roots, issue #950).
    The rows here lie on both sides of the dose, by doubles; each is what the
    run without columns reports."""
    row = 12.0 + ulps * math.ulp(12.0)
    times = [0.0, row, 30.0]
    r = _sim(trigger).run(sample_times=times, **_TIGHT)
    plain = _sim(trigger, None).run(sample_times=times, **_TIGHT)
    np.testing.assert_allclose(_state(r), _state(plain), rtol=1e-7, atol=1e-12)
    assert _columns(r)[-1] == pytest.approx(_exact([30.0], [12.0])[0][1:].tolist(), rel=1e-6)


# ── Where the stops go ──────────────────────────────────────────────────────
class _Options:
    """What the core is handed."""

    rtol = 1e-8

    def set_crossing_stops(self, stops, restarts=()):
        self.stops = [time for time, _clock, _value in stops]
        self.restarts = list(restarts)

    def set_crossing_probes(self, probes):
        self.probes = list(probes)


def _handed(sim, t_end):
    opts = _Options()
    sim._apply_crossing_stops(opts, 0.0, t_end)
    return opts


@pytest.mark.previous_engine
def test_the_stops_are_a_little_past_each_change():
    """In a plain run they are the changes themselves, as they were. In a run
    with columns they are past them by more than CVODE's root search leaves out
    at a stop, 100 ulps of the time and the step together, and by no more than
    a rounding of the run; and the run restarts on them."""
    plain = _handed(_sim(_FLOOR, None), 60.0)
    assert plain.stops == [12.0, 24.0, 36.0, 48.0, 60.0][: len(plain.stops)]
    assert len(plain.stops) >= 4
    opts = _handed(_sim(_FLOOR), 60.0)
    past = np.subtract(opts.stops[:4], [12.0, 24.0, 36.0, 48.0])
    assert (past > 100 * np.finfo(float).eps * 120.0).all()
    assert (past < 1e-10).all()
    assert opts.restarts == [True] * len(opts.stops)


@pytest.mark.previous_engine
@pytest.mark.parametrize("rtol", [3e-2, 1e-2, 1e-4])
def test_as_accurate_as_a_trigger_with_a_closed_form(rtol):
    """`(time % 24) >= 12` gives the same doses, on stops of its own. Going on
    from the 1e-11 step to the stop, with no restart there, was 4.2% out
    for 0.2% at rtol 1e-2, and took twice the steps."""
    tol = {"rtol": rtol, "atol": 0.1 * rtol}
    ours, theirs = (
        _sim(trigger).run(t_span=(0.0, 105.0), n_points=2, **tol)
        for trigger in (_FLOOR, "(time % 24) >= 12")
    )
    np.testing.assert_allclose(_state(ours), _state(theirs), rtol=0.1 * rtol)
    np.testing.assert_allclose(_columns(ours), _columns(theirs), rtol=0.1 * rtol)
    # Two more steps at each of the 8 changes, and room for a platform that steps
    # a little differently. With no restart it was 72 more or over.
    assert ours.solver_stats["n_steps"] <= theirs.solver_stats["n_steps"] + 32


@pytest.mark.previous_engine
def test_the_stops_of_two_events_whose_changes_alternate():
    """Each is held to half the way to the next change of either, in time."""
    text = _DOSE + "E2: at (ceil((time % 16)/4) >= 3): X = X + 2*D;\n"
    opts = _handed(_sim(_FLOOR, text=text), 50.0)
    changes = [8.0, 12.0, 16.0, 24.0, 32.0, 36.0, 40.0, 48.0]
    past = np.subtract(opts.stops[: len(changes)], changes)
    assert ((past > 0) & (past < 1e-10)).all()
    r = _sim(_FLOOR, text=text).run(t_span=(0.0, 62.0), n_points=2, **_TIGHT)
    want = _exact([62.0], [12.0, 36.0, 60.0])[0] + 2.0 * _exact([62.0], [8.0, 24.0, 40.0, 56.0])[0]
    assert [_state(r)[-1], *_columns(r)[-1]] == pytest.approx(want.tolist(), rel=1e-6)


@pytest.mark.previous_engine
def test_a_trigger_with_a_closed_form_is_handed_what_it_was():
    """`time >= 12` and `(time % 24)/6 >= 2` are solved for exactly, and their
    stops stay on the crossing, with and without columns."""
    for trigger in ("time >= 12", "(time % 24)/6 >= 2"):
        assert _handed(_sim(trigger), 20.0).stops == _handed(_sim(trigger, None), 20.0).stops


def test_the_stop_stays_inside_the_window():
    """The stop is never past the middle of the way to the next change, or to
    the end of the run: past the next change the trigger can be false again."""
    eps = np.finfo(float).eps
    place = _switch_sensitivity._past_the_change
    far = place(12.0, [12.0, 24.0], 0.0, 30.0)
    assert far == pytest.approx(12.0 + 1024 * eps * 42.0, rel=4 * eps)
    half_way = pytest.approx(12.0 + 2e-12, rel=4 * eps)
    assert place(12.0, [12.0, 12.0 + 4e-12], 0.0, 30.0) == half_way
    assert place(12.0, [12.0], 0.0, 12.0 + 4e-12) == half_way
    # A change of another condition on the same instant is no next one.
    assert place(12.0, [12.0, 12.0 + 4 * math.ulp(12.0), 24.0], 0.0, 30.0) == far
    assert place(30.0, [12.0, 30.0], 0.0, 30.0) == 30.0


@pytest.mark.previous_engine
def test_a_window_a_few_thousand_doubles_wide():
    """True for 4e-12 from 12, less than the stop would go past the change."""
    trigger = "floor((time % 24)/6) >= 2 && (time % 24)*(time % 24) < 144.0000000001"
    r = _sim(trigger).run(t_span=(0.0, 30.0), n_points=2, **_TIGHT)
    _assert_exact(r, [12.0])


# ── What is refused stays refused ───────────────────────────────────────────
def test_a_requested_parameter_that_moves_the_dose_is_refused():
    """dX/dtau has no jump the run can make here, and it says so."""
    text = _DOSE.replace("D = 10;", "D = 10; tau = 2;")
    sim = _sim("floor((time % 24)/6) >= tau", ["tau"], text=text)
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        sim.run(t_span=(0.0, 30.0), n_points=2)


def test_an_event_on_two_switches_is_refused_beside_such_a_trigger():
    """E1 fires at t = 5, where a rate law that reads X switches, on literal
    time, and another, on a counter. `tau` moves E1 and neither switch, and the
    first does not commute with E1, so no dX/dtau exists (issue #767). The run
    asks both switches where an instant is known to have more than one. The
    stops past E2's changes cross nothing; counted with the instants something
    switches at, they hid the second crossing at 5 and a number came back."""
    text = """
        species T; T = 0; species X; X = 10; species Y; Y = 0; species Z; Z = 0;
        tau = 5; k1 = 1; k2 = 2;
        J0: -> T; 1
        J1: X -> Y; piecewise(k1, time > 5, 0)*X
        J2: -> Y; piecewise(k2, T > 5, 0)
        E1: at (time > tau): X = X + 5;
        E2: at (ceil((time % 24)/6) >= 4): Z = Z + 1;
    """
    sim = _sim("", ["tau"], text=text)
    with pytest.raises(bngsim.SimulationError, match="which crosses first changes the result"):
        sim.run(t_span=(0.0, 30.0), n_points=4, **_TIGHT)
