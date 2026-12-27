"""Held engine (``switches='held'``): two rates that turn on and off at one threshold (#2059).

A flow that can go either way is often written as two rates, one for each way: ``if(a > b, a - b,
0)`` and ``if(a < b, b - a, 0)``, or ``max(a - b, 0)`` and ``max(b - a, 0)``. Together they are
the plain flow ``a - b``. A run that starts balanced, or comes to balance, stands on the threshold
of both. There the first pair is off twice as written, and the second on twice, and each rate is 0
either way. But the sensitivities read the slopes, and each pair has the right one only where one
of its rates is on and the other is off. The held engine gave a column of 0 for the first pair,
and one that is too large for the second.

Every expected value is exact: the model is linear with the pair written as the plain flow.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest
from scipy.linalg import expm

TIMES = np.array([0.0, 0.5, 1.0, 2.0, 3.0])

# The flow k*(a - b), as two rates.
_PAIRS = {
    "if": ("piecewise(k*({a} - {b}), {a} > {b}, 0)", "piecewise(k*({b} - {a}), {a} < {b}, 0)"),
    "max": ("k*max({a} - {b}, 0)", "k*max({b} - {a}, 0)"),
    "max of the flow": ("max(k*({a} - {b}), 0)", "max(k*({b} - {a}), 0)"),
    "if and max": ("max(k*({a} - {b}), 0)", "piecewise(k*({b} - {a}), 2*{a} < 2*{b}, 0)"),
    "if, scaled": (
        "piecewise(k*({a} - {b}), {a} > {b}, 0)",
        "piecewise(k*({b} - {a}), 2*{a} < 2*{b}, 0)",
    ),
    "if, on at the threshold": (
        "piecewise(k*({a} - {b}), {a} >= {b}, 0)",
        "piecewise(k*({b} - {a}), {a} <= {b}, 0)",
    ),
}


def _pair(name, a, b):
    return [rate.format(a=a, b=b) for rate in _PAIRS[name]]


def _run(text, params, times=TIMES, rtol=1e-10, atol=1e-12):
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ode", switches="held", sensitivity_params=params)
    return sim.run(sample_times=times, rtol=rtol, atol=atol)


def _columns(result, *species):
    at = [result.species_names.index(name) for name in species]
    return np.asarray(result.sensitivities)[:, at, :]


# X is drawn to `to`, from either side, and P adds it up.
_DRAWN = """
species X, P; X = {start}; P = 0; to = 2; k = 1.5; q = 0.5
-> X; {up}
X -> ; {down}
-> P; q*X
{more}
"""


@pytest.mark.parametrize("start", [2.0, 1.2, 2.7])
@pytest.mark.parametrize("name", _PAIRS)
def test_a_state_drawn_to_a_level(name, start):
    up, down = _pair(name, "to", "X")
    got = _run(_DRAWN.format(start=start, up=up, down=down, more=""), ["to", "k"])
    k, q, off, t = 1.5, 0.5, 2.0 - start, TIMES
    left = np.exp(-k * t)
    by_to = np.stack([1 - left, q * (t - (1 - left) / k)], axis=1)
    by_k = np.stack([off * t * left, q * off * ((1 - left) / k**2 - t * left / k)], axis=1)
    np.testing.assert_allclose(_columns(got, "X", "P"), np.stack([by_to, by_k], axis=2), atol=1e-7)


# An event reads the net flow, which is 0 at the level, through rules. That is what it writes, and
# the derivative is that of the plain flow.
_READ_BY_AN_EVENT = """
species X, N; X = 2; N = 7; to = 2; k = 1.5
up := {up}
down := {down}
-> X; up
X -> ; down
{event}: N = up - down
"""


@pytest.mark.parametrize(
    "event, read_at",
    [
        ("at (time > 1)", 1.0),
        ("at (time >= 0), t0=false", 0.0),
    ],
)
@pytest.mark.parametrize("name", _PAIRS)
def test_an_event_that_reads_both_rates(name, event, read_at):
    up, down = _pair(name, "to", "X")
    got = _run(_READ_BY_AN_EVENT.format(up=up, down=down, event=event), ["to", "k"])
    at = got.species_names.index("N")
    assert np.asarray(got.species)[-1, at] == 0.0
    np.testing.assert_allclose(
        _columns(got, "N")[-1, 0], [1.5 * np.exp(-1.5 * read_at), 0.0], atol=1e-6
    )


@pytest.mark.parametrize("name", _PAIRS)
def test_a_state_put_on_the_level_by_an_event(name):
    up, down = _pair(name, "to", "X")
    more = "at (time > 1): X = 2"
    got = _run(_DRAWN.format(start=1.2, up=up, down=down, more=more), ["to"])
    after = TIMES[TIMES > 1]
    x = _columns(got, "X")[TIMES > 1, 0, 0]
    np.testing.assert_allclose(x, 1 - np.exp(-1.5 * (after - 1)), atol=1e-7)


@pytest.mark.parametrize("n", [3, 12])
@pytest.mark.parametrize("name", _PAIRS)
def test_compartments_that_start_alike(name, n):
    """A row of compartments, filled alike, and an inflow to the first. With 12, the state stands
    on more thresholds at once than the engine solves together where rates jump."""
    lines = [f"species X{i}; X{i} = 1" for i in range(n)]
    lines += ["inflow = 0; k = 0.8", "-> X0; inflow"]
    for i in range(n - 1):
        there, back = _pair(name, f"X{i}", f"X{i + 1}")
        lines += [f"X{i} -> X{i + 1}; {there}", f"X{i + 1} -> X{i}; {back}"]
    got = _run("\n".join(lines), ["inflow"])
    # s' = m s + (1, 0, ...), with s = 0 at the start.
    m = np.zeros((n + 1, n + 1))
    for i in range(n - 1):
        m[i : i + 2, i : i + 2] += 0.8 * np.array([[-1, 1], [1, -1]])
    m[0, n] = 1
    exact = np.array([expm(m * t)[:n, n] for t in TIMES])
    columns = _columns(got, *(f"X{i}" for i in range(n)))
    np.testing.assert_allclose(columns[:, :, 0], exact, atol=1e-7)


def _alike(name):
    there, back = _pair(name, "X", "Y")
    return f"""
species X, Y; X = 2; Y = 0.5; a = 1; b = 1; d = 0.1; k = 3
-> X; a
X -> ; d*X
-> Y; b
Y -> ; d*Y
X -> Y; {there}
Y -> X; {back}
"""


@pytest.mark.parametrize("rtol", [1e-7, 1e-8, 1e-9])
@pytest.mark.parametrize("name", _PAIRS)
def test_two_states_that_become_alike(name, rtol):
    """X and Y settle at one level, and pass each other by the solver's error alone."""
    text = _alike(name)
    times = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0])
    got = _run(text, ["b"], times, rtol=rtol, atol=rtol * 1e-3)
    # The sum of the two columns follows d alone, their difference d + 2k.
    both, apart = 10 * (1 - np.exp(-0.1 * times)), (1 - np.exp(-6.1 * times)) / 6.1
    exact = np.stack([(both - apart) / 2, (both + apart) / 2], axis=1)
    np.testing.assert_allclose(_columns(got, "X", "Y")[:, :, 0], exact, atol=1e-5)


@pytest.mark.parametrize("name", _PAIRS)
def test_a_steady_state_where_two_states_are_alike(name):
    model = bngsim.Model.from_antimony_string(_alike(name))
    got = bngsim.Simulator(model, method="ode", switches="held").steady_state(
        sensitivity_params=["a", "b"]
    )
    near, far = (10 + 1 / 6.1) / 2, (10 - 1 / 6.1) / 2
    np.testing.assert_allclose(got.sensitivity, [[near, far], [far, near]], rtol=1e-6)


def test_a_jump_at_the_same_threshold_keeps_what_it_gives_there():
    """`X == to` holds for as long as the state stands there, whatever side the pair is on."""
    up, down = _pair("if", "to", "X")
    more = "species N; N = 0; -> N; piecewise(1, X == to, 0)"
    got = _run(_DRAWN.format(start=2.0, up=up, down=down, more=more), ["q"])
    n = got.species_names.index("N")
    np.testing.assert_allclose(np.asarray(got.species)[:, n], TIMES, atol=1e-8)


def test_one_rate_alone_is_on_the_side_its_condition_gives():
    """With one of the pair there is no derivative at the threshold: one side's is given."""
    up, _ = _pair("if", "to", "X")
    got = _run(_DRAWN.format(start=2.0, up=up, down="0", more=""), ["to"])
    np.testing.assert_array_equal(_columns(got, "X"), 0.0)


# P is moved by L, which stands on `b` for the whole run.
_STILL = {
    "fixed": "species $L, P; L = 2",
    "constant": "species L, P; L = 2",
    "rate 0": "species L, P; L = 2; z = 0; -> L; z",
    "fixed at 0": "species $L, P; L = 0",
}


@pytest.mark.parametrize("name", _PAIRS)
@pytest.mark.parametrize("still", _STILL)
def test_a_species_that_stands_still_on_the_threshold(still, name):
    up, down = _pair(name, "L", "b")
    b = 0 if still == "fixed at 0" else 2
    text = f"{_STILL[still]}; P = 0; b = {b}; k = 1.5\n-> P; {up}\nP -> ; {down}\n"
    got = _run(text, ["b", "k"])
    exact = np.stack([-1.5 * TIMES, 0 * TIMES], axis=1)
    np.testing.assert_allclose(_columns(got, "P")[:, 0, :], exact, atol=1e-9)


@pytest.mark.parametrize("name", _PAIRS)
def test_an_event_puts_a_fixed_species_on_the_threshold(name):
    up, down = _pair(name, "L", "b")
    text = f"""
species $L, P; L = 3; P = 0; b = 2; k = 1.5
-> P; {up}
P -> ; {down}
at time >= 1: L = 2
"""
    got = _run(text, ["b"])
    np.testing.assert_allclose(_columns(got, "P")[:, 0, 0], -1.5 * TIMES, atol=1e-8)


def test_a_jump_of_a_fixed_species_keeps_its_value():
    """The bend of `max(L - b, 0)` takes the side `L > b` is on, and N is not made."""
    text = """
species $L, P, N; L = 2; P = 0; N = 0; b = 2
-> P; max(L - b, 0)
-> N; piecewise(1, L > b, 0)
"""
    got = _run(text, ["b"])
    n = got.species_names.index("N")
    np.testing.assert_array_equal(np.asarray(got.species)[:, n], 0.0)
    np.testing.assert_array_equal(_columns(got, "P")[:, 0, 0], 0.0)


def test_two_thresholds_of_a_small_fixed_species_are_told_apart():
    text = """
species $L, P; L = 3e-20; P = 0; lo = 1e-20; hi = 5e-20
-> P; max(L - lo, 0)
-> P; max(hi - L, 0)
"""
    got = _run(text, ["lo", "hi"])
    np.testing.assert_allclose(
        _columns(got, "P")[:, 0, :], np.stack([-TIMES, TIMES], axis=1), atol=1e-9
    )


# Each condition with whether it holds at L = 2 and b = 2.
_AT_THRESHOLD = {"L > b": False, "L < b": False, "L >= b": True, "L <= b": True}


@pytest.mark.parametrize("pair", ["if", "if, on at the threshold"])
@pytest.mark.parametrize("species", ["$L", "L"])
def test_jumps_written_with_the_conditions_of_the_pair_keep_their_values(species, pair):
    """The pair is put on one side of `L = b`. Each jump there is still as its condition gives it,
    though the pair has the same condition, and is written first."""
    up, down = _pair(pair, "L", "b")
    names = [f"N{i}" for i in range(len(_AT_THRESHOLD))]
    lines = [
        f"species {species}, P, {', '.join(names)}; L = 2; P = 0; b = 2; k = 1.5",
        *(f"{name} = 0" for name in names),
        f"-> P; {up}",
        f"P -> ; {down}",
        *(f"-> {n}; piecewise(1, {c}, 2)" for n, c in zip(names, _AT_THRESHOLD, strict=True)),
    ]
    if species == "L":  # drawn to b, where it stands
        lines.append("-> L; 3*(b - L)")
    model = bngsim.Model.from_antimony_string("\n".join(lines))
    got = bngsim.Simulator(model, method="ode", switches="held").run(sample_times=TIMES)
    at_end = np.asarray(got.species)[-1, [got.species_names.index(n) for n in names]]
    rates = [1.0 if holds else 2.0 for holds in _AT_THRESHOLD.values()]
    np.testing.assert_allclose(at_end, 3 * np.array(rates), rtol=1e-9)


@pytest.mark.parametrize("name", _PAIRS)
def test_an_event_that_reads_both_rates_of_a_fixed_species(name):
    """The event reads the pair through rules that no rate reads. X falls by d."""
    up, down = _pair(name, "L", "b")
    text = f"""
species $L, X; L = 2; X = 1; b = 2; k = 1.5; d = 0.3
up := {up}
down := {down}
X -> ; d*X
at time > 1: X = X + up - down
"""
    got = _run(text, ["b"])
    exact = np.where(TIMES > 1, -1.5 * np.exp(-0.3 * (TIMES - 1)), 0.0)
    after = TIMES != 1  # the row at the event's own time is left out
    np.testing.assert_allclose(_columns(got, "X")[after, 0, 0], exact[after], atol=1e-8)
