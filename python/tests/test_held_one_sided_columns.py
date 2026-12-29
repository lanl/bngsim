"""Sensitivity columns where a parameter's slope has two sides (contract D20, held engine).

A switch time is an adjustable parameter, and a fit puts it where it likes: a delay on its lower
bound of 0, two switches at one time, a lag of 0 in a run from time 0. With

    A' = a*[t >= t0]*[t >= t0 + d] - g*A

the rate comes on at the later of the two times. At d = 0 raising d delays it, and lowering d does
nothing: A has one slope for d increasing and another for d decreasing. The held engine returns the
first, names the column in ``Result.one_sided_sensitivities`` and warns.

The reference is A(T) in closed form, differenced one way at 60 digits: it shares nothing with the
engine's jumps, nor with the way they are put together.
"""

from __future__ import annotations

import math
import tempfile
import warnings
from pathlib import Path

import bngsim
import mpmath
import numpy as np
import pytest
from bngsim._exceptions import (
    OneSidedSensitivityWarning,
    SensitivityRefusedForParametersError,
)

TOL = {"rtol": 1e-10, "atol": 1e-13}
END = 10.0
G = 0.3

NET = """begin parameters
{params}
end parameters
begin functions
    1 rate() {law}
end functions
begin species
    1 A() 0
    2 T() {clock}
end species
begin reactions
    1 0 1 rate
    2 1 0 g
    3 0 2 one
end reactions
begin groups
    1 A 1
    2 T 2
end groups
"""


def _model(law: str, params: dict, clock: float | str = 0) -> bngsim.Model:
    listed = {**params, "g": G, "one": 1}
    text = NET.format(
        params="\n".join(f"    {i} {k} {v!r}" for i, (k, v) in enumerate(listed.items(), 1)),
        law=law,
        clock=clock,
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "m.net"
        path.write_text(text)
        return bngsim.Model.from_net(str(path))


# ── The reference ─────────────────────────────────────────────────────────────


def _end(rate, times, params: dict, start=0, end=END):
    """A(end), from A(start) = 0: ``rate(t, p)`` is constant between ``times(p)``."""
    p = {k: mpmath.mpf(v) for k, v in params.items()}
    g, start, end = mpmath.mpf(G), mpmath.mpf(start), mpmath.mpf(end)
    cuts = sorted({start, end, *(t for t in times(p) if start < t < end)})
    total = mpmath.mpf(0)
    for a, b in zip(cuts, cuts[1:], strict=False):
        total += rate((a + b) / 2, p) * (mpmath.exp(-g * (end - b)) - mpmath.exp(-g * (end - a)))
    return total / g


def _slopes(rate, times, params: dict, names, start=0) -> tuple[list[float], list[float]]:
    """The slope of A(end) in each of ``names``, for it increasing and for it decreasing."""
    with mpmath.workdps(60):
        h = mpmath.mpf(10) ** -30
        here = _end(rate, times, params, start)
        up, down = [], []
        for name in names:
            for out, step in ((up, h), (down, -h)):
                moved = dict(params, **{name: mpmath.mpf(params[name]) + step})
                out.append(float((_end(rate, times, moved, start) - here) / step))
    return up, down


def _two_sided(up, down, names) -> dict[str, str]:
    return {
        n: "increasing"
        for n, u, d in zip(names, up, down, strict=True)
        if abs(u - d) > 1e-12 * max(abs(u), abs(d), 1.0)
    }


def _run(model, names, t_span=(0.0, END), n=3, *, warned: bool | None = None, **kw):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=list(names), switches="held")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim.run(t_span, n, **TOL, **kw)
    got = [w for w in caught if w.category is OneSidedSensitivityWarning]
    if warned is not None:
        assert bool(got) == warned, [str(w.message) for w in caught]
    return result


def _column(result, species=0) -> list[float]:
    return np.asarray(result.sensitivities)[-1, species].tolist()


# ── Two and three switch times at one instant ─────────────────────────────────

#: Each law of two gates, as the model writes it (with ``{u}`` and ``{v}`` the two conditions'
#: times and ``{t}`` the clock), and its value from the two gates.
LAWS = {
    "product": ("a*if({t}>={u},1,0)*if({t}>={v},1,0)", lambda p, x, y: p["a"] * x * y),
    "and": ("if({t}>={u}&&{t}>={v},a,0)", lambda p, x, y: p["a"] * (x and y)),
    "or": ("if({t}>={u}||{t}>={v},a,0)", lambda p, x, y: p["a"] * (x or y)),
    "window": ("if({t}>={u}&&{t}<{v},a,0)", lambda p, x, y: p["a"] * (x and not y)),
    "nested": (
        "if({t}>={u},if({t}>={v},b,a),0)",
        lambda p, x, y: (p["b"] if y else p["a"]) if x else 0,
    ),
    "phases": (
        "if(({t}>={u})&&({t}<{v}),a,if({t}>={v},b,0))",
        lambda p, x, y: p["a"] if x and not y else (p["b"] if y else 0),
    ),
    "strict": ("if({t}>{u}&&{t}>{v},a,0)", lambda p, x, y: p["a"] * (x and y)),
    "sum": ("if({t}>={u},a,0)+if({t}>={v},b,0)", lambda p, x, y: p["a"] * x + p["b"] * y),
}

#: How the two times are written, and what they are at the values given: always one instant.
TIMES = {
    "a delay of 0": ("t0", "(t0+d)", lambda p: (p["t0"], p["t0"] + p["d"]), {"t0": 3, "d": 0}),
    "a delay taken off": (
        "t0",
        "(t0-d)",
        lambda p: (p["t0"], p["t0"] - p["d"]),
        {"t0": 3, "d": 0},
    ),
    "two of their own": ("t1", "t2", lambda p: (p["t1"], p["t2"]), {"t1": 3, "t2": 3}),
    "two equal delays": (
        "(t0+d)",
        "(t0+e)",
        lambda p: (p["t0"] + p["d"], p["t0"] + p["e"]),
        {"t0": 1, "d": 2, "e": 2},
    ),
    "one moves twice as fast": (
        "t0",
        "(2*t0-3)",
        lambda p: (p["t0"], 2 * p["t0"] - 3),
        {"t0": 3},
    ),
    "a number": ("3", "t2", lambda p: (mpmath.mpf(3), p["t2"]), {"t2": 3}),
}


def _case(law: str, times: str, clock: str):
    text, of_gates = LAWS[law]
    u, v, at, values = TIMES[times]
    params = {"a": 2, "b": 5, **values}

    def rate(t, p):
        tu, tv = at(p)
        return of_gates(p, int(t > tu), int(t > tv))

    return text.format(t=clock, u=u, v=v), rate, at, params


@pytest.mark.parametrize("clock", ["time()", "T"])
@pytest.mark.parametrize("times", TIMES)
@pytest.mark.parametrize("law", LAWS)
def test_a_tie_gives_the_slope_for_the_parameter_increasing(law, times, clock):
    text, rate, at, params = _case(law, times, clock)
    names = list(params)
    up, down = _slopes(rate, at, params, names)
    sided = _two_sided(up, down, names)
    r = _run(_model(text, params), names, warned=bool(sided))
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
    assert r.one_sided_sensitivities == ([(3.0, sided)] if sided else [])


def test_the_reference_has_ties_with_two_sides_and_without():
    # So that neither half of the test above is empty.
    sided = {
        (law, times): bool(_two_sided(*_slopes(rate, at, params, names := list(params)), names))
        for law in LAWS
        for times in TIMES
        for _, rate, at, params in [_case(law, times, "time()")]
    }
    assert sum(sided.values()) == len(sided) - len(TIMES)
    assert not any(sided["sum", times] for times in TIMES)


@pytest.mark.parametrize("name", ["d", "t0"])
def test_a_column_is_the_same_on_its_own(name):
    text, rate, at, params = _case("nested", "a delay of 0", "time()")
    (up,), (down,) = _slopes(rate, at, params, [name])
    r = _run(_model(text, params), [name], warned=up != pytest.approx(down))
    assert _column(r) == pytest.approx([up], rel=1e-8)


THREE = {
    "three phases": (
        "if(time()<t0,0,if(time()<t0+d,a,if(time()<t0+d+e,b,c)))",
        lambda t, p: 0
        if t < p["t0"]
        else (
            p["a"]
            if t < p["t0"] + p["d"]
            else (p["b"] if t < p["t0"] + p["d"] + p["e"] else p["c"])
        ),
    ),
    "all of them": (
        "a*if(time()>=t0,1,0)*if(time()>=t0+d,1,0)*if(time()>=t0+d+e,1,0)",
        lambda t, p: p["a"]
        if t > max(p["t0"], p["t0"] + p["d"], p["t0"] + p["d"] + p["e"])
        else 0,
    ),
}


@pytest.mark.parametrize("d, e", [(0, 0), (0, 2), (2, 0)])
@pytest.mark.parametrize("law", THREE)
def test_three_switch_times(law, d, e):
    text, rate = THREE[law]
    params = {"a": 2, "b": 5, "c": 11, "t0": 3, "d": d, "e": e}
    names = list(params)

    def times(p):
        return p["t0"], p["t0"] + p["d"], p["t0"] + p["d"] + p["e"]

    up, down = _slopes(rate, times, params, names)
    r = _run(_model(text, params), names)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
    named = {n: side for _, columns in r.one_sided_sensitivities for n, side in columns.items()}
    assert named == _two_sided(up, down, names)
    # `t0 + d + 2` is the last of the three on both sides of d = 0.
    assert bool(named) == ((law, d, e) != ("all of them", 0, 2))


def test_a_delay_a_hair_from_zero_is_an_ordinary_slope():
    # Two instants, however close: the slope is d's own, on both sides.
    text, rate, at, params = _case("nested", "a delay of 0", "time()")
    names = list(params)
    for d in (5e-15, 1e-12, 1e-6):
        up, _ = _slopes(rate, at, dict(params, d=d), names)
        r = _run(_model(text, dict(params, d=d)), names, warned=False)
        assert _column(r) == pytest.approx(up, rel=1e-7, abs=1e-9)
        assert r.one_sided_sensitivities == []


def test_the_rows_before_the_tie_and_after():
    text, rate, at, params = _case("product", "a delay of 0", "time()")
    r = _run(_model(text, params), ["d"], t_span=(0.0, 8.0), n=9)
    got = np.asarray(r.sensitivities)[:, 0, 0]
    t = np.asarray(r.time)
    assert got[t < 3].tolist() == [0.0, 0.0, 0.0]
    after = t[t > 3]
    assert got[t > 3] == pytest.approx(-2 * np.exp(-G * (after - 3)), rel=1e-8)


# ── A state that feeds the rates ──────────────────────────────────────────────

EPIDEMIC = """species S, I, R, P; S = 1000; I = 1; R = 0; P = 0
t0 = 30; d1 = 40; d2 = 40; beta = 0.0006; g = 0.1; lam0 = 0.05; lam1 = 0.02
sigma := t0 + d1; tau1 := sigma + d2
J0: S + I -> 2 I; piecewise(beta*S*I, time >= t0, 0)
J1: I -> R; g*I
J2: S -> P; S*piecewise(lam0, (time >= sigma) && (time < tau1), piecewise(lam1, time >= tau1, 0))
"""


def _epidemic(**values) -> bngsim.Model:
    m = bngsim.Model.from_antimony_string(EPIDEMIC)
    for name, value in values.items():
        m.set_param(name, value)
    return m


def _infected(**values) -> float:
    r = bngsim.Simulator(_epidemic(**values), method="ode", switches="held").run(
        (0.0, 100.0), 2, rtol=1e-12, atol=1e-12
    )
    return float(r.species[-1, list(r.species_names).index("I")])


@pytest.mark.parametrize("d1, d2", [(0.0, 40.0), (30.0, 0.0), (0.0, 0.0)])
def test_the_phases_of_an_epidemic_on_their_bounds(d1, d2):
    """The model shape of issue #1822: onset, distancing and relaxing, each a delay after the
    last, and a fit that puts either delay, or both, on its bound of 0. Onset changes the
    infection rate alone and distancing the movement of S alone, so their order does not matter;
    that of distancing and relaxing does."""
    names = ["t0", "d1", "d2", "beta", "lam0"]
    here = {"t0": 30.0, "d1": d1, "d2": d2, "beta": 0.0006, "lam0": 0.05}
    r = _run(_epidemic(d1=d1, d2=d2), names, t_span=(0.0, 100.0), n=2, warned=d2 == 0)
    got = _column(r, list(r.species_names).index("I"))
    for name, slope in zip(names, got, strict=True):
        h = 1e-2 if name[0] in "td" else 1e-4 * here[name]
        at = [_infected(**dict(here, **{name: here[name] + k * h})) for k in (0, 1, 2)]
        up = (4 * at[1] - at[2] - 3 * at[0]) / (2 * h)
        assert slope == pytest.approx(up, rel=1e-5, abs=1e-6), name


# ── A run that starts on a switch ─────────────────────────────────────────────

START = {
    "a lag": ("if(time()>=lag,a,0)", lambda t, p: p["a"] if t > p["lag"] else 0),
    "a strict lag": ("if(time()>lag,a,0)", lambda t, p: p["a"] if t > p["lag"] else 0),
    "a pulse's end": ("if(time()<lag,a,b)", lambda t, p: p["a"] if t < p["lag"] else p["b"]),
    "taken off": ("if(time()>=0-lag,a,b)", lambda t, p: p["a"] if t > -p["lag"] else p["b"]),
}


@pytest.mark.parametrize("clock", ["time()", "T"])
@pytest.mark.parametrize("law", START)
def test_a_run_that_starts_on_a_switch(law, clock):
    """A lag of 0 in a run from 0. A longer lag holds the rate off for a while; a shorter one is
    over before the run starts, and changes nothing."""
    text, rate = START[law]
    params = {"a": 2, "b": 5, "lag": 0}
    names = list(params)
    sign = -1 if law == "taken off" else 1
    up, down = _slopes(rate, lambda p: (sign * p["lag"],), params, names)
    sided = _two_sided(up, down, names)
    assert list(sided) == ["lag"]
    r = _run(_model(text.replace("time()", clock), params), names, warned=True)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
    assert r.one_sided_sensitivities == [(0.0, sided)]
    # The state at the start is given, whatever the lag.
    assert np.asarray(r.sensitivities)[0].tolist() == np.zeros((2, 3)).tolist()


def test_one_condition_with_two_parts_that_cross_on_the_start_and_move_alike():
    """T starts at -p, so both parts of the condition cross at p: a counter's crossing moves with
    where the counter starts. Taken without that, p would part the two, and be refused."""
    m = bngsim.Model.from_antimony_string(
        "species T, Y; T = -p; Y = 0; p = 0; a = 2\nJ0: -> T; 1\n"
        "J1: -> Y; piecewise(a, max(T, 0) + (time - p) > 0, 0)\n"
    )
    r = _run(m, ["p", "a"], (0.0, 6.0), warned=True)
    assert _column(r, 1) == pytest.approx([-2.0, 6.0], rel=1e-8)
    assert r.one_sided_sensitivities == [(0.0, {"p": "increasing"})]


@pytest.mark.parametrize("law", LAWS)
def test_a_run_that_starts_on_a_tie(law):
    text, of_gates = LAWS[law]
    params = {"a": 2, "b": 5, "t0": 4, "d": 0}
    names = list(params)

    def rate(t, p):
        return of_gates(p, int(t > p["t0"]), int(t > p["t0"] + p["d"]))

    def times(p):
        return p["t0"], p["t0"] + p["d"]

    up, down = _slopes(rate, times, params, names, start=4)
    r = _run(_model(text.format(t="time()", u="t0", v="(t0+d)"), params), names, (4.0, END))
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
    sided = _two_sided(up, down, names)
    assert r.one_sided_sensitivities == ([(4.0, sided)] if sided else [])


@pytest.mark.parametrize("clock", ["time()", "T"])
@pytest.mark.parametrize("law", ["and", "window", "nested", "sum"])
def test_a_run_that_goes_on_from_one_that_ended_on_the_switch(law, clock):
    """The first run ends on the crossing and has made its jump: the second makes none."""
    text, rate, at, params = _case(law, "a delay of 0", clock)
    names = list(params)
    up, _ = _slopes(rate, at, params, names)
    sim = bngsim.Simulator(
        _model(text, params), method="ode", sensitivity_params=names, switches="held"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        sim.run((0.0, 3.0), 2, **TOL)
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
    assert r.one_sided_sensitivities == []


def test_a_schedule_far_shorter_than_the_run_that_starts_on_a_switch():
    """What it holds just before the start is that of its last crossing before it, 1.5e-4 back."""
    every = 3e-4
    text = "if(time()-lag-every*floor((time()-lag)/every)<w,a,0)"
    m = _model(text, {"a": 2, "lag": 0, "every": every, "w": every / 2})

    def end(lag):
        total = mpmath.mpf(0)
        for k in range(-1, round(1 / every) + 1):
            on = lag + k * mpmath.mpf(every)
            a, b = max(on, 0), min(on + mpmath.mpf(every / 2), 1)
            total += mpmath.exp(-G * (1 - b)) - mpmath.exp(-G * (1 - a)) if b > a else 0
        return 2 * total / G

    with mpmath.workdps(50):
        h = mpmath.mpf(10) ** -20
        want = float((end(h) - end(0)) / h)
    r = _run(m, ["lag"], (0.0, 1.0))
    assert _column(r) == pytest.approx([want], rel=1e-6)
    assert r.one_sided_sensitivities[0] == (0.0, {"lag": "increasing"})


LAG = "b+a*if({t}>=lag,1,0)"


def _measured_after(params: dict, names):
    """The slopes of A(END) from a start at 0 in the steady state b/g."""

    def end(p):
        p = {k: mpmath.mpf(v) for k, v in p.items()}
        g = mpmath.mpf(G)
        on = 1 - mpmath.exp(-g * (END - max(p["lag"], 0)))
        return (p["b"] + p["a"] * on) / g

    with mpmath.workdps(60):
        h = mpmath.mpf(10) ** -30
        return [
            float((end(dict(params, **{n: mpmath.mpf(params[n]) + h})) - end(params)) / h)
            for n in names
        ]


@pytest.mark.parametrize("t_eq", [400.0, 1000.0])
@pytest.mark.parametrize("clock", ["time()", "T"])
def test_a_measurement_from_0_after_an_equilibration(clock, t_eq):
    """It carries the equilibration's columns on, and yet starts a time axis of its own: the lag of
    0 is on its start, and no run has made that jump."""
    params = {"a": 2, "b": 5, "lag": 0}
    names = ["b", "lag"]
    m = _model(LAG.format(t=clock), dict(params, a=0))
    sim = _held(m, names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        sim.run((0.0, t_eq), 2, **TOL)
    m.set_param("a", 2)
    if clock == "T":
        m.set_concentration("T()", 0.0)
        m.declare_ic_sensitivity({"T()": {}})
    m.save_concentrations("equilibrated")
    want = _measured_after(params, names)
    for how in ("at once", "from the saved state", "after a scan from it"):
        if how != "at once":
            m.restore_concentrations("equilibrated")
        if how == "after a scan from it":
            sim.parameter_scan("one", [1.0], t_span=(0.0, 1.0), n_points=2, **TOL)
        with pytest.warns(OneSidedSensitivityWarning, match=r"starts.*'lag' increasing"):
            r = sim.run((0.0, END), 2, carry_sensitivities=True, **TOL)
        assert _column(r) == pytest.approx(want, rel=1e-7, abs=1e-9), how
        assert r.one_sided_sensitivities == [(0.0, {"lag": "increasing"})], how


def test_a_scan_after_an_equilibration():
    params = {"a": 2, "b": 5, "lag": 0}
    names = ["b", "lag"]
    m = _model(LAG.format(t="time()"), dict(params, a=0))
    sim = _held(m, names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        sim.run((0.0, 400.0), 2, **TOL)
        points = sim.parameter_scan("a", [2.0, 3.0], t_span=(0.0, END), n_points=2, **TOL)
    for a, r in zip((2, 3), points, strict=True):
        want = _measured_after(dict(params, a=a), names)
        assert _column(r) == pytest.approx(want, rel=1e-7, abs=1e-9)
        assert r.one_sided_sensitivities == [(0.0, {"lag": "increasing"})]


def _at_the_tie(law="nested"):
    """A run that ends on the tie at 3, having made its jump."""
    text, rate, at, params = _case(law, "a delay of 0", "time()")
    names = list(params)
    m = _model(text, params)
    sim = _held(m, names)
    with pytest.warns(OneSidedSensitivityWarning):
        sim.run((0.0, 3.0), 2, **TOL)
    return m, sim, names, _slopes(rate, at, params, names)[0]


def _goes_on(sim, up):
    with warnings.catch_warnings():
        warnings.simplefilter("error", OneSidedSensitivityWarning)
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)


def test_a_run_from_a_state_saved_on_the_switch():
    m, sim, _, up = _at_the_tie()
    m.save_concentrations()
    _goes_on(sim, up)
    m.reset()
    _goes_on(sim, up)


def test_a_run_from_a_seed_given_with_no_time():
    """Where nothing says at what time the run that left the seed ended, it is taken to end where
    this one starts."""
    m, sim, names, up = _at_the_tie()
    core = m._core
    seed = np.array(core.pending_sensitivity_seed())
    core.set_pending_sensitivity_seed(np.zeros((0, 0)), [])
    assert math.isnan(core.pending_sensitivity_seed_end.time)
    core.set_pending_sensitivity_seed(seed, names)
    _goes_on(sim, up)


def test_a_run_of_a_clone_made_on_the_switch():
    m, _, names, up = _at_the_tie()
    _goes_on(_held(m.clone(), names), up)


def test_a_scan_from_a_run_that_ended_on_the_switch():
    _, sim, _, up = _at_the_tie()
    with warnings.catch_warnings():
        warnings.simplefilter("error", OneSidedSensitivityWarning)
        points = sim.parameter_scan("one", [1.0, 1.0], t_span=(3.0, END), n_points=2, **TOL)
    for r in points:
        assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)


# ── Two phases that meet on the switch time ───────────────────────────────────
#
# A usual protocol: a phase without the drug, a dose, and a measurement that goes on on the same
# clock. A delay from the dose has its switch where the two meet, at a delay of 0. With a longer
# delay the second phase makes the switch, with the dose, and with a shorter one the first did,
# without it.

PHASES = {"a": 1.0, "c": 3.0, "lag": 0.0}
CHANGES = {
    "nothing": lambda m: None,
    "a dose": lambda m: m.add_concentration("L", 10),
    "a wash-out": lambda m: _set(m, "L", 0),
    "a parameter": lambda m: m.set_param("a", 3),
    "the response is set": lambda m: _set(m, "A", 1),
    "the response is added to": lambda m: m.add_concentration("A", 1),
}


def _set(m, species, value):
    m.set_concentration(species, value)
    m.declare_ic_sensitivity({species: {}})


def _phases(law: str, drug: float):
    text = "\n".join(f"{k} = {v}" for k, v in PHASES.items())
    m = bngsim.Model.from_antimony_string(
        f"species A, L; A = 0; L = {drug}\n{text}\nJ0: -> A; a*L*({law})\nJ1: A -> ; {G}*A\n"
    )
    sim = _held(m, ["lag", "c"])
    sim.run((0.0, 3.0), 2, **TOL)
    return m, sim


def _over_two_phases(turned, m_before, m_after):
    """The slopes of A(END) in lag and c: ``m_*`` are (a, L, A at the start or None for as it is,
    what is added to it) of each phase."""

    def end(p):
        at = mpmath.mpf(0)
        for (a, drug, start, more), t0, t1 in ((m_before, 0, 3), (m_after, 3, END)):
            at = (at if start is None else mpmath.mpf(start)) + more
            on = _end(lambda t, q, a=a, drug=drug: a * drug * turned(t, q), _switch, p, t0, t1)
            at = at * mpmath.exp(-mpmath.mpf(G) * (mpmath.mpf(t1) - t0)) + on
        return at

    def _switch(p):
        return (p["c"] + p["lag"], p["c"] - p["lag"])

    with mpmath.workdps(60):
        h = mpmath.mpf(10) ** -30
        here = {k: mpmath.mpf(v) for k, v in PHASES.items()}
        out = [
            [float((end(dict(here, **{n: here[n] + e})) - end(here)) / e) for n in ("lag", "c")]
            for e in (h, -h)
        ]
    return out


SWITCHES = {
    "later": ("piecewise(1, time >= c + lag, 0)", lambda t, p: t > p["c"] + p["lag"]),
    "earlier": ("piecewise(1, time >= c - lag, 0)", lambda t, p: t > p["c"] - p["lag"]),
    "off": ("piecewise(0, time >= c + lag, 1)", lambda t, p: t < p["c"] + p["lag"]),
}


@pytest.mark.parametrize("drug", [0, 4])
@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("switch", SWITCHES)
def test_a_change_between_two_phases_that_meet_on_the_switch(switch, change, drug):
    law, turned = SWITCHES[switch]
    m, sim = _phases(law, drug)
    CHANGES[change](m)
    after = {
        "nothing": (1, drug, None, 0),
        "a dose": (1, drug + 10, None, 0),
        "a wash-out": (1, 0, None, 0),
        "a parameter": (3, drug, None, 0),
        "the response is set": (1, drug, 1, 0),
        "the response is added to": (1, drug, None, 1),
    }[change]
    up, down = _over_two_phases(turned, (1, drug, 0, 0), after)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        r = sim.run((3.0, END), 3, carry_sensitivities=True, **TOL)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
    sided = _two_sided(up, down, ["lag", "c"])
    assert r.one_sided_sensitivities == ([(3.0, sided)] if sided else [])


def test_a_response_set_between_the_phases_forgets_the_first():
    """lag had moved A, by a switch at 1, before A was set."""
    m, sim = _phases("piecewise(1, time >= 1 + lag, 0) + piecewise(1, time >= c + lag, 0)", 4)
    CHANGES["a dose"](m)
    CHANGES["the response is set"](m)
    with pytest.warns(OneSidedSensitivityWarning):
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
    switch = -14 * math.exp(-G * (END - 3))
    assert _column(r) == pytest.approx([switch, switch], rel=1e-8)


def _dosed(m, sim):
    CHANGES["a dose"](m)
    up, _ = _over_two_phases(SWITCHES["later"][1], (1, 4, 0, 0), (1, 14, None, 0))
    with pytest.warns(OneSidedSensitivityWarning):
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)


def test_a_dose_to_a_state_that_was_kept():
    m, sim = _phases(SWITCHES["later"][0], 4)
    m.save_concentrations("kept")
    m.save_concentrations()
    copy = m.clone()
    _dosed(copy, _held(copy, ["lag", "c"]))
    _dosed(m, sim)
    m.reset()
    _dosed(m, sim)
    m.restore_concentrations("kept")
    _dosed(m, sim)
    copy = m.clone()
    copy.reset()
    _dosed(copy, _held(copy, ["lag", "c"]))


def test_a_scan_of_a_parameter_from_the_switch():
    _, sim = _phases(SWITCHES["later"][0], 4)
    with pytest.warns(OneSidedSensitivityWarning):
        points = sim.parameter_scan("a", [1.0, 3.0], t_span=(3.0, END), n_points=2, **TOL)
    for a, r in zip((1, 3), points, strict=True):
        up, _ = _over_two_phases(SWITCHES["later"][1], (1, 4, 0, 0), (a, 4, None, 0))
        assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)
        both = {"lag": "increasing", "c": "increasing"}
        assert r.one_sided_sensitivities == ([] if a == 1 else [(3.0, both)])


@pytest.mark.parametrize("carried", [False, True])
def test_a_run_that_a_stop_condition_ends_on_its_first_row(carried):
    """The run after it makes the jump, or finds it made."""
    law, turned = SWITCHES["later"]
    m, sim = _phases(law, 4)
    first = (1, 4, 0, 0)
    if not carried:
        m.reset()
        first = (0, 0, 0, 0)
    CHANGES["a dose"](m)
    up, _ = _over_two_phases(turned, first, (1, 14, None, 0))
    sim.add_stop_condition("L > 1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        with pytest.raises(bngsim.StopConditionMet):
            sim.run((3.0, END), 2, carry_sensitivities=carried, **TOL)
        sim.clear_stop_conditions()
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
    assert _column(r) == pytest.approx(up, rel=1e-8, abs=1e-9)


@pytest.mark.parametrize("stopped", [False, True])
def test_an_event_on_the_row_where_two_phases_meet(stopped):
    """One of the limits of D20: the jump the first run made stands, that of a shorter lag, and is
    not listed. What the event did to the columns stands too. The same goes after a run that a stop
    condition ends on that row."""
    m = bngsim.Model.from_antimony_string(
        "species A, B, L; A = 0; B = 0; L = 4; c = 3; lag = 0\n"
        f"J0: -> A; L*piecewise(1, time >= c + lag, 0)\nJ1: A -> ; {G}*A\n"
        "J2: -> B; piecewise(5, time >= c - 2, 0)\nE: at (time >= 3): B = B/2\n"
    )
    sim = _held(m, ["lag", "c"])
    sim.run((0.0, 3.0), 2, **TOL)
    m.add_concentration("L", 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error", OneSidedSensitivityWarning)
        if stopped:
            sim.add_stop_condition("L > 1")
            with pytest.raises(bngsim.StopConditionMet):
                sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
            sim.clear_stop_conditions()
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)
    shorter = -4 * math.exp(-G * (END - 3))
    assert _column(r) == pytest.approx([shorter, shorter], rel=1e-8)
    assert _column(r, 1) == pytest.approx([0, -2.5], rel=1e-8, abs=1e-9)
    assert r.one_sided_sensitivities == []


@pytest.mark.parametrize("on", [1.0, 3.0])
@pytest.mark.parametrize("shape", [0.5, 1.5, 2.0])
def test_a_dose_beside_a_pulse_that_rises_as_a_power(shape, on):
    """The column of ``on`` is integrated in a frame that moves with the pulse."""
    names = ["lag", "c", "on"]
    m = bngsim.Model.from_antimony_string(
        f"species A, L; A = 0; L = 4\nc = 3; lag = 0; on = {on}; h = {shape}\n"
        "J0: -> A; L*(piecewise(1, time >= c + lag, 0)"
        f" + piecewise(((time - on)/2)^h, time >= on, 0))\nJ1: A -> ; {G}*A\n"
    )
    sim = _held(m, names)
    sim.run((0.0, 3.0), 2, **TOL)
    m.add_concentration("L", 10)
    with pytest.warns(OneSidedSensitivityWarning):
        r = sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)

    # From the pulse, a slope in `on` of -L*dg/dt, for the L there is then.
    def rise(t0, t1, more):
        def part(t):
            u = (t - on) / 2
            return mpmath.exp(-G * (END - t)) * mpmath.mpf(shape) / 2 * u ** (shape - 1)

        return -(4 + more) * mpmath.quad(part, [t0, t1]) if t1 > t0 else 0

    switch = -14 * math.exp(-G * (END - 3))
    pulse = float(rise(on, 3, 0) + rise(3, END, 10))
    assert _column(r) == pytest.approx([switch, switch, pulse], rel=2e-7)
    both = {"lag": "increasing", "c": "increasing"}
    assert r.one_sided_sensitivities == [(3.0, both)]


def test_doses_whose_time_is_written_between_the_runs():
    """Each dose is one run, and each run starts on its own dose time."""
    m = bngsim.Model.from_antimony_string(
        "species A, L; A = 0; L = 0\nT0 = 0; lag = 0\n"
        f"J0: -> A; L*piecewise(1, time >= T0 + lag, 0)\nJ1: A -> ; {G}*A\n"
    )
    sim = _held(m, ["lag"])
    slope = 0.0
    for i, t0 in enumerate((0.0, 3.0, 6.0)):
        m.set_param("T0", t0)
        m.add_concentration("L", 4)
        with pytest.warns(OneSidedSensitivityWarning):
            r = sim.run((t0, t0 + 3), 2, carry_sensitivities=i > 0, **TOL)
        slope = (slope - 4 * (i + 1)) * math.exp(-G * 3)
        assert _column(r) == pytest.approx([slope], rel=1e-8)
        assert r.one_sided_sensitivities == [(t0, {"lag": "increasing"})]


def test_a_dose_where_one_parameter_opens_and_closes_a_window():
    """Each phase makes one of its two crossings, and neither run knows the other's part."""
    law = "piecewise(1, (time >= c - lag) && (time < c + lag), 0)"
    m, sim = _phases(law, 4)
    CHANGES["a dose"](m)
    with pytest.raises(SensitivityRefusedForParametersError, match="column of lag"):
        sim.run((3.0, END), 2, carry_sensitivities=True, **TOL)


@pytest.mark.parametrize("engine", ["held", "live"])
def test_an_event_on_the_start_of_a_measurement_is_refused(engine):
    """The trigger's crossing is on the second run's own start, as in a fresh run."""
    m = bngsim.Model.from_antimony_string(
        "species A; A = 1; lag = 0; g = 0.3\nJ: A -> ; g*A\n"
        "E: at (time >= lag), t0=false: A = A + 1\n"
    )
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=["lag"], switches=engine)
    sim.run((-5.0, -1.0), 2, **TOL)
    with pytest.raises(SensitivityRefusedForParametersError, match="lag"):
        sim.run((0.0, END), 2, carry_sensitivities=True, **TOL)


# ── A time that an event sets ─────────────────────────────────────────────────

#: Each event, when it fires, and the time it sets. S falls from 1 at the rate k, and is c at
#: ln(1/c)/k.
SETS = {
    "at a time": ("at (time >= t1): P = time", lambda p: (p["t1"], p["t1"])),
    "at a state": ("at (S < c): P = time", lambda p: (mpmath.log(1 / p["c"]) / p["k"],) * 2),
    "at the start": ("at (time >= 0), t0=false: P = time", lambda p: (0, 0)),
    "after a time": ("at (time >= t1): P = time + 1", lambda p: (p["t1"], p["t1"] + 1)),
}
#: Each law, and its value where the event has set P to s. Before that P is far off.
SET_LAWS = {
    "from": (
        "piecewise(a, time >= P + lag, 0)",
        lambda t, p, s: p["a"] if t > s + p["lag"] else 0,
    ),
    "strict": (
        "piecewise(a, time - P > lag, 0)",
        lambda t, p, s: p["a"] if t > s + p["lag"] else 0,
    ),
    "until": (
        "piecewise(a, (time >= P) && (time < P + lag), b)",
        lambda t, p, s: p["a"] if s < t < s + p["lag"] else p["b"],
    ),
    "a window": (
        "piecewise(a, (time >= P + lag) && (time < P + lag + w), 0)",
        lambda t, p, s: p["a"] if s + p["lag"] < t < s + p["lag"] + p["w"] else 0,
    ),
}


def _set_by_an_event(law: str, sets: str, lag: float) -> tuple:
    text, rate = SET_LAWS[law]
    event, times_of = SETS[sets]
    params = {"a": 2, "b": 5, "t1": 3, "k": 0.5, "c": 0.3, "lag": lag, "w": 2}
    m = bngsim.Model.from_antimony_string(
        "species A, S; A = 0; S = 1; P = 1e9\n"
        + "".join(f"{n} = {v}\n" for n, v in params.items())
        + f"J0: -> A; {text}\nJ1: A -> ; {G}*A\nJ2: S -> ; k*S\nE: {event}\n"
    )

    def times(p):
        fired, s = times_of(p)
        return fired, s, s + p["lag"], s + p["lag"] + p["w"]

    def rate_at(t, p):
        fired, s = times_of(p)
        return rate(t, p, s if t > fired else mpmath.inf)

    return m, params, rate_at, times


@pytest.mark.parametrize("lag", [0, 1e-9, 0.5])
@pytest.mark.parametrize("sets", SETS)
@pytest.mark.parametrize("law", SET_LAWS)
def test_a_switch_a_lag_after_the_event_that_sets_its_time(law, sets, lag):
    """At a lag of 0 the event and the switch are one instant, and a longer lag parts them. What
    moves the event moves the switch with it, and has an ordinary slope."""
    m, params, rate, times = _set_by_an_event(law, sets, lag)
    names = list(params)
    up, down = _slopes(rate, times, params, names)
    sided = _two_sided(up, down, names)
    # A window that is open from P to P + lag has two switch times of its own at a lag of 0.
    assert list(sided) == (
        ["lag"] if lag == 0 and (sets != "after a time" or law == "until") else []
    )
    r = _run(m, names, warned=bool(sided))
    assert _column(r) == pytest.approx(up, rel=1e-7, abs=1e-8)
    assert [columns for _, columns in r.one_sided_sensitivities] == ([sided] if sided else [])


@pytest.mark.parametrize("lag", [0, 0.25])
def test_a_dose_a_lag_after_each_of_many_events(lag, monkeypatch):
    """Each event sets the time of the next as well: the plan is worked out again at each, and
    checked against a full one."""
    monkeypatch.setenv("BNGSIM_HELD_CHECK_REPLANS", "1")
    params = {"a": 2, "every": 2, "lag": lag, "w": 0.5}
    m = bngsim.Model.from_antimony_string(
        "species A; A = 0; P = 1e9; due = 1\n"
        + "".join(f"{n} = {v}\n" for n, v in params.items())
        + "J0: -> A; piecewise(a, (time >= P + lag) && (time < P + lag + w), 0)\n"
        f"J1: A -> ; {G}*A\nE: at (time >= due): P = time, due = time + every\n"
    )

    def times(p):
        return [1 + k * p["every"] + p["lag"] + w for k in range(5) for w in (0, p["w"])]

    def rate(t, p):
        cuts = times(p)
        return p["a"] if any(u < t < v for u, v in zip(cuts[::2], cuts[1::2], strict=True)) else 0

    names = list(params)
    up, _ = _slopes(rate, times, params, names)
    r = _run(m, names, warned=lag == 0)
    assert _column(r) == pytest.approx(up, rel=1e-7, abs=1e-8)
    marked = [(t, columns) for t, columns in r.one_sided_sensitivities]
    assert marked == ([(1.0 + 2 * k, {"lag": "increasing"}) for k in range(5)] if lag == 0 else [])


@pytest.mark.parametrize("lag", [0, 0.5])
def test_a_switch_on_the_instant_of_the_event_that_no_event_moves(lag):
    """It crosses with the event, at a time of its own, and has jumped before the switch that the
    event sets is looked at."""
    params = {"a": 2, "b": 5, "t1": 3, "c": 3, "lag": lag}
    m = bngsim.Model.from_antimony_string(
        "species A; A = 0; P = 1e9\n"
        + "".join(f"{n} = {v}\n" for n, v in params.items())
        + "J0: -> A; piecewise(a, time >= P + lag, 0) + piecewise(b, time >= c, 0)\n"
        f"J1: A -> ; {G}*A\nE: at (time >= t1): P = time\n"
    )
    names = list(params)
    up, _ = _slopes(
        lambda t, p: (p["a"] if t > p["t1"] + p["lag"] else 0) + (p["b"] if t > p["c"] else 0),
        lambda p: (p["t1"], p["t1"] + p["lag"], p["c"]),
        params,
        names,
    )
    r = _run(m, names, warned=lag == 0)
    assert _column(r) == pytest.approx(up, rel=1e-7, abs=1e-8)
    assert r.one_sided_sensitivities == ([(3.0, {"lag": "increasing"})] if lag == 0 else [])


@pytest.mark.parametrize("height", [0, 0.5])
def test_a_smooth_pulse_centered_on_the_event_that_sets_its_time(height):
    """The run stops at a pulse's center (D8's smooth pulses): here the replan starts on it. A
    switch turns there too, unless its height is 0."""
    switch = f" + piecewise({height}, time >= P + lag, 0)" if height else ""
    m = bngsim.Model.from_antimony_string(
        "species A; A = 0; P = 1e9; lag = 0; a = 2; t1 = 3; w = 0.05\n"
        f"J0: -> A; a*exp(-((time - P - lag)/w)^2){switch}\n"
        f"J1: A -> ; {G}*A\nE: at (time >= t1): P = time\n"
    )

    def end(lag, t1):
        def rate(t):
            return 2 * mpmath.exp(-(((t - t1 - lag) / 0.05) ** 2) - G * (END - t))

        return mpmath.quad(rate, [t1, t1 + 0.1, t1 + 0.3, t1 + 1])

    of_switch = -height * math.exp(-G * (END - 3))
    want = [
        float(mpmath.diff(lambda lag: end(lag, 3), 0)) + of_switch,
        float(mpmath.diff(lambda t1: end(0, t1), 3)) + of_switch,
    ]
    r = _run(m, ["lag", "t1"], warned=bool(height))
    assert _column(r) == pytest.approx(want, rel=1e-6)


def test_an_event_at_the_start_that_moves_the_switch_off_it():
    """The plan had the switch on the start. The event there puts it at 2, where it has an
    ordinary slope."""
    m = bngsim.Model.from_antimony_string(
        "species A; A = 0; P = 0; lag = 0; a = 2\n"
        "J0: -> A; piecewise(a, time >= P + lag, 0)\n"
        f"J1: A -> ; {G}*A\nE: at (time >= 0), t0=false: P = 2\n"
    )
    r = _run(m, ["lag", "a"], warned=False)
    left = math.exp(-G * (END - 2))
    assert _column(r) == pytest.approx([-2 * left, (1 - left) / G], rel=1e-8)


@pytest.mark.parametrize(
    "after",
    ["time >= P + lag", "time > P + lag", "S*piecewise(1, time >= P + lag, 0) > 0.01"],
)
@pytest.mark.parametrize("sets", ["at a time", "at a state", "at the start"])
def test_an_event_a_lag_of_0_after_another_is_refused(sets, after):
    """The second event fires with the first, and just after it with a longer lag."""
    text = (
        "species A, S; A = 1; S = 1; P = 1e9; lag = 0; t1 = 3; k = 0.5; c = 0.3\n"
        f"J1: A -> ; {G}*A\nJ2: S -> ; k*S\nE: {SETS[sets][0]}\nF: at ({after}): A = A + 1\n"
    )
    with pytest.raises(SensitivityRefusedForParametersError, match="lag"):
        _run(bngsim.Model.from_antimony_string(text), ["lag", "k"])
    # What moves the first event alone moves the second with it.
    s = {"at a time": 3, "at a state": math.log(1 / 0.3) / 0.5, "at the start": 0}[sets]
    r = _run(bngsim.Model.from_antimony_string(text), ["k"], warned=False)
    want = G * math.exp(-G * (END - s)) * (-s / 0.5 if sets == "at a state" else 0)
    assert _column(r) == pytest.approx([want], rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("initial", ["", ", t0=false"])
@pytest.mark.parametrize("above, refused", [(0.01, True), (2, False)])
def test_a_trigger_of_the_state_and_of_a_switch_at_the_start(above, refused, initial):
    """S is 1 at the start: past 0.01 as soon as the switch lets it be read, and never past 2."""
    m = bngsim.Model.from_antimony_string(
        f"species A, S; A = 1; S = 1; lag = 0; k = 0.5\nJ1: A -> ; {G}*A\nJ2: S -> ; k*S\n"
        f"F: at (S*piecewise(1, time >= lag, 0) > {above}){initial}: A = A + 1\n"
    )
    if refused:
        with pytest.raises(SensitivityRefusedForParametersError, match="refused for lag"):
            _run(m, ["lag"])
    else:
        assert _column(_run(m, ["lag"], warned=False)) == [0.0]


def test_a_switch_at_the_start_that_no_column_moves_gives_no_warning():
    r = _run(_model("if(time()>=lag,a,0)", {"a": 2, "b": 5, "lag": 0}), ["a"], warned=False)
    assert r.one_sided_sensitivities == []
    r = _run(_model("if(time()>=lag,a,a)", {"a": 2, "b": 5, "lag": 0}), ["a", "lag"], warned=False)
    assert _column(r)[1] == 0.0


# ── What stays refused ────────────────────────────────────────────────────────


@pytest.mark.parametrize("by", ["time >= te), t0=false", "N > 0.5), t0=false"])
def test_a_time_that_moves_the_event_and_more_of_the_switch(by):
    """``te`` moves the event, and the switch by half as much again: 1.5 later, and only 1 earlier.
    The event that sets the time fires on ``te`` itself, or as the one on ``te`` fires."""
    m = bngsim.Model.from_antimony_string(
        f"species A; A = 0; N = 0; P = 99; te = 2; w = 0.5\nJ1: A -> ; {G}*A\n"
        "J0: -> A; piecewise(1, time >= P + w*(te - 2), 0)\n"
        f"D: at (time >= te), t0=false: N = 1\nE: at ({by}: P = time\n"
    )
    r = _run(m, ["te", "w"], (0.0, END))
    assert _column(r) == pytest.approx([-1.5 * math.exp(-G * (END - 2)), 0], rel=1e-8)
    assert r.one_sided_sensitivities == [(2.0, {"te": "increasing"})]


# A model whose rate turns on where A leaves 0, and what starts it: `lag` then moves the instant A
# leaves by, and so when its own switch turns, which no column can follow from the start.
AT_REST = {
    "at 0": ("A = 0", True),
    "put there by an event": ("A = 5\nE: at (time >= 0), t0=false: A = 0", True),
    "taken off it by an event": ("A = 0\nE: at (time >= 0), t0=false: A = 5", False),
}


@pytest.mark.parametrize("start", AT_REST)
def test_a_start_where_the_state_rests_on_a_switch_of_its_own(start):
    text, refused = AT_REST[start]
    m = bngsim.Model.from_antimony_string(
        f"species A; {text}\nlag = 0\nJ1: A -> ; {G}*A\n"
        "J0: -> A; piecewise(1, time >= lag, 0) + piecewise(1, A > 0, 0)\n"
    )
    if refused:
        with pytest.raises(SensitivityRefusedForParametersError, match="column of lag"):
            _run(m, ["lag"], (0.0, END))
        return
    r = _run(m, ["lag"], (0.0, END), warned=True)
    assert _column(r) == pytest.approx([-math.exp(-G * END)], rel=1e-8)


@pytest.mark.parametrize("to", [5, -5])
def test_an_event_at_the_start_that_moves_one_of_two_switches(to):
    """The one it moves is on from the start, or later. The other turns on at the start still."""
    m = bngsim.Model.from_antimony_string(
        f"species A, B; A = 0; B = 0; P = 0; lag = 0; on = 0\nJ1: A -> ; {G}*A\nJ3: B -> ; {G}*B\n"
        "J0: -> A; piecewise(1, time >= P + lag, 0)\nJ2: -> B; piecewise(1, time >= on, 0)\n"
        f"E: at (time >= 0), t0=false: P = {to}\n"
    )
    r = _run(m, ["lag", "on"], (0.0, END), warned=True)
    moved = -math.exp(-G * (END - 5)) if to == 5 else 0
    assert _column(r, 0) == pytest.approx([moved, 0], rel=1e-8, abs=1e-12)
    assert _column(r, 1) == pytest.approx([0, -math.exp(-G * END)], rel=1e-8, abs=1e-12)
    assert r.one_sided_sensitivities == [(0.0, {"on": "increasing"})]


def test_a_crossing_of_the_state_on_the_very_instant_of_a_tie():
    """X follows the time to a rounding, so some of these fall on the tie's own instant."""
    for k in range(1, 21):
        c = 0.05 * k
        m = bngsim.Model.from_antimony_string(
            f"species A, X, B; A = 0; X = 0; B = 1; d = {c!r}; t1 = {c!r}; t2 = {c!r}\n"
            "J0: -> A; piecewise(1, (X >= d) && (time >= t1) && (time >= t2), 0)\n"
            "Jx: -> X; B\nJb: -> B; 0*B\n"
        )
        with pytest.raises(SensitivityRefusedForParametersError, match="t1 and t2"):
            _run(m, ["t1", "t2"], (0.0, 2.0))


REFUSED = {
    "a crossing of the state": "species X, Y; X = 1; Y = 0; t1 = 1; a = 2\n"
    "J0: X -> ; X\nJ1: -> Y; piecewise(a, (X < exp(-1)) && (time >= t1), 0)\n",
    "an event": "species X, Y; X = 3; Y = 0; c = 0.5; t1 = 1; a = 2; te = 1\n"
    "J1: X -> Y; piecewise(a*X, time >= t1, 0)\nE: at (time >= te): X = 1\n",
    "one comparison with two times": "species Y; Y = 0; t1 = 1; t2 = 1; a = 2\n"
    "J1: -> Y; piecewise(a, time >= max(t1, t2), 0)\n",
    # A longer t1 opens a window, and the condition is what it was on either side of the instant.
    "one comparison that touches its level": "species Y; Y = 0; t1 = 1; t2 = 1; a = 2\n"
    "J1: -> Y; piecewise(a, (time - t1)*(time - t2) < 0, 0)\n",
    "one that touches it on the run's start": "species Y; Y = 0; t1 = 0; t2 = 0; a = 2\n"
    "J1: -> Y; piecewise(a, (time - t1)*(time - t2) < 0, 0)\n",
    "one that touches it on the event that sets it": "species Y; Y = 0; t1 = 0; P = 9; a = 2\n"
    "J1: -> Y; piecewise(a, (time - P)*(time - P - t1) < 0, 0)\nE: at (time >= 2): P = time\n",
    "two events that set it, and move apart": "species Y; Y = 0; a = 2\n"
    "t1 = 2; t2 = 2; P = 9; Q = 9\n"
    "J1: -> Y; piecewise(a, time >= (P + Q)/2, 0)\n"
    "E: at (time >= t1): P = time\nF: at (time >= t2): Q = time\n",
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_tie_that_is_not_of_switch_times_alone_is_refused(case):
    m = bngsim.Model.from_antimony_string(REFUSED[case])
    with pytest.raises(SensitivityRefusedForParametersError, match="t1"):
        _run(m, ["t1"], (0.0, 5.0))


# ── The other calls ───────────────────────────────────────────────────────────


def _tied(d: float = 0.0):
    text, rate, at, params = _case("nested", "a delay of 0", "time()")
    names = list(params)
    up, _ = _slopes(rate, at, dict(params, d=d), names)
    return _model(text, dict(params, d=d)), names, up


def _held(model, names):
    return bngsim.Simulator(model, method="ode", sensitivity_params=names, switches="held")


SIDED = [(3.0, {"d": "increasing"})]


def test_every_other_call_gives_the_same_columns_and_marks():
    model, names, up = _tied()
    sim = _held(model, names)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        every = sim.compute_all_sensitivities((0.0, END), 2, params=names, **TOL)
    assert [w.category for w in caught].count(OneSidedSensitivityWarning) == 1
    assert _column(every) == pytest.approx(up, rel=1e-8, abs=1e-9)
    assert every.one_sided_sensitivities == SIDED

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OneSidedSensitivityWarning)
        rows = _held(model, names).run_batch(
            (0.0, END), 2, params=[{"d": 0.0}, {"d": 1.0}, {"d": 0.0}], num_processors=2, **TOL
        )
        again = _held(model.clone(), names).run((0.0, END), 2, **TOL)
    for k, r in enumerate(rows):
        assert r.one_sided_sensitivities == ([] if k == 1 else SIDED)
    assert _column(rows[0]) == pytest.approx(up, rel=1e-8, abs=1e-9)
    assert _column(rows[1]) == pytest.approx(_tied(1.0)[2], rel=1e-8, abs=1e-9)
    assert _column(again) == pytest.approx(up, rel=1e-8, abs=1e-9)


def test_the_columns_of_the_outputs():
    model, names, up = _tied()
    r = _run(model, names)
    k = list(r.observable_names).index("A")
    assert np.asarray(r.sensitivities_observables)[-1, k].tolist() == pytest.approx(
        up, rel=1e-8, abs=1e-9
    )


def test_an_initial_value_that_moves_one_of_the_two():
    """The clock T starts at its own initial value, whose column moves T's crossing alone."""
    params = {"a": 2, "b": 5, "t0": 3}
    m = _model("if(time()>=t0,if(T>=t0,b,a),0)", params)
    sim = bngsim.Simulator(
        m, method="ode", sensitivity_params=["t0"], sensitivity_ic=["T()"], switches="held"
    )
    with pytest.warns(OneSidedSensitivityWarning, match=r"T\(\)"):
        r = sim.run((0.0, END), 2, **TOL)
    # T higher at the start is at 3 before the time is: `a` is never seen.
    assert np.asarray(r.sensitivities_ic)[-1, 0, 0] == pytest.approx(0.0, abs=1e-9)
    assert np.asarray(r.sensitivities)[-1, 0, 0] == pytest.approx(
        -5 * math.exp(-G * (END - 3)), rel=1e-8
    )
    assert r.one_sided_sensitivities == [(3.0, {"T()": "increasing"})]


def test_the_warning_says_which_side():
    model, names, _ = _tied()
    with pytest.warns(OneSidedSensitivityWarning, match=r"t=3\b.*'d' increasing"):
        _held(model, names).run((0.0, END), 2, **TOL)
    model = _model("if(time()>=lag,a,0)", {"a": 2, "b": 5, "lag": 0})
    with pytest.warns(OneSidedSensitivityWarning, match=r"starts.*'lag' increasing"):
        _held(model, ["lag"]).run((0.0, END), 2, **TOL)
