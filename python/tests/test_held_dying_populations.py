"""A population that dies out under ``if(N > 0, b*S*I/N, 0)`` (issue #2060).

N falls by a constant share, so it is never 0: once it is under the tolerances, which side of
``N > 0`` a run reads is its error's to say, and I/N is whatever that error makes of it. The held
engine reads the guard as failed from a few absolute tolerances on, where every rate that reads
it goes to 0 with N. A run was refused there at most lengths before, or grew without bound.

S, I and R die at the rate mu, so their shares of N do not depend on it. With c the share of
S + I, the share of I is c/(1 + q*exp(-b*c*t)).
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest
from bngsim._switch_table import switch_table

B, MU, START = 2.0, 1.0, np.array([890.0, 10.0, 100.0])
SPELLINGS = {
    "N > 0": "piecewise(b*S*I/N, N > 0, 0)",
    "N >= 0": "piecewise(b*S*I/N, N >= 0, 0)",
    "N <= 0": "piecewise(0, N <= 0, b*S*I/N)",
    "0 < N": "piecewise(b*S*I/N, 0 < N, 0)",
    "the sum": "piecewise(b*S*I/(S + I + R), S + I + R > 0, 0)",
    "N == 0": "piecewise(0, N == 0, b*S*I/N)",
    "N != 0": "piecewise(b*S*I/N, N != 0, 0)",
    "0 >= N": "piecewise(0, 0 >= N, b*S*I/N)",
    "0 == N": "piecewise(0, 0 == N, b*S*I/N)",
    "-1*N < 0": "piecewise(b*S*I/N, -1*N < 0, 0)",
}
NET = f"""begin parameters
    1 b {B}
    2 mu {MU}
end parameters
begin functions
    1 lam() if(Ntot>0,b*Iobs/Ntot,0)
end functions
begin species
    1 S() 890
    2 I() 10
    3 R() 100
end species
begin reactions
    1 1 2 lam
    2 1 0 mu
    3 2 0 mu
    4 3 0 mu
end reactions
begin groups
    1 Ntot 1,2,3
    2 Iobs 2
end groups
"""


def _ant(text: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


def _epidemic(rate: str, more: str = "") -> bngsim.Model:
    return _ant(
        f"species S = 890, I = 10, R = 100; N := S + I + R; b = {B}; mu = {MU};\n{more}\n"
        f"S -> I; {rate}; S -> ; mu*S; I -> ; mu*I; R -> ; mu*R;"
    )


def _exact(t) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    share = START / START.sum()
    c = share[0] + share[1]
    i = c / (1 + (c / share[1] - 1) * np.exp(-B * c * t))
    left = START.sum() * np.exp(-MU * t)
    return np.column_stack([left * (c - i), left * i, left * share[2]])


@pytest.fixture(params=[*SPELLINGS, "a force of its own", "a network"])
def epidemic(request, tmp_path):
    """The model, however it is written."""
    if request.param == "a network":
        path = tmp_path / "die.net"
        path.write_text(NET)
        return bngsim.Model.from_net(str(path))
    if request.param == "a force of its own":
        return _epidemic("lam*S", "lam := piecewise(b*I/N, N > 0, 0);")
    return _epidemic(SPELLINGS[request.param])


@pytest.mark.parametrize("codegen", [False, None], ids=["interpreted", "default"])
def test_it_runs_to_any_time(epidemic, codegen):
    for end in range(18, 61, 3):
        epidemic.reset()
        r = bngsim.Simulator(epidemic, codegen=codegen).run((0, end), n_points=end + 1)
        np.testing.assert_allclose(r.species, _exact(r.time), atol=2e-4)
        assert r.solver_stats["n_steps"] < 1000


def test_it_runs_in_legs(epidemic):
    sim = bngsim.Simulator(epidemic)
    for start in range(0, 60, 4):
        r = sim.run((start, start + 4), n_points=5)
        np.testing.assert_allclose(r.species, _exact(r.time), atol=2e-4)


def test_its_columns_are_right(epidemic):
    for end in range(20, 61, 8):
        epidemic.reset()
        sim = bngsim.Simulator(epidemic, sensitivity_params=["mu", "b"])
        r = sim.run((0, end), n_points=end + 1)
        t = np.asarray(r.time)
        y = _exact(t)
        c = 0.9
        grown = (c / 0.01 - 1) * np.exp(-B * c * t)
        of_b = 1000 * np.exp(-MU * t) * c * c * t * grown / (1 + grown) ** 2
        columns = np.asarray(r.sensitivities)
        np.testing.assert_allclose(columns[:, :, 0], -t[:, None] * y, atol=2e-3)
        np.testing.assert_allclose(columns[:, 1, 1], of_b, atol=2e-3)
        np.testing.assert_allclose(columns[:, 0, 1], -of_b, atol=2e-3)


@pytest.mark.parametrize("unit", [1e-6, 1e-9, 1e-15])
def test_a_population_smaller_than_the_tolerances(unit):
    """Counted in moles, say. Nothing tells its guard from failed but the values themselves."""
    text = (
        "species S = {}, I = {}; N := S + I; b = 2; mu = 1; S -> I; {}; S -> ; mu*S; I -> ; mu*I;"
    )
    rate = SPELLINGS["N > 0"]
    r = bngsim.Simulator(_ant(text.format(99 * unit, unit, rate))).run((0, 3), n_points=4)
    left = 100 * unit * np.exp(-np.asarray(r.time))
    np.testing.assert_allclose(np.asarray(r.species).sum(axis=1), left, rtol=1e-5)
    share = 1 / (1 + 99 * np.exp(-2 * np.asarray(r.time)))
    np.testing.assert_allclose(np.asarray(r.species)[:, 1], left * share, rtol=1e-4)


@pytest.mark.parametrize("unit", [1e-9, 1e-15])
def test_an_event_leaves_a_population_smaller_than_the_tolerances_alone(unit):
    """The sides are read again there, and N is under the tolerances on both sides of it."""
    model = _ant(
        f"species S = {99 * unit}, I = {unit}, C = 0; N := S + I; b = 2; mu = 1;"
        f"S -> I; {SPELLINGS['N > 0']}; S -> ; mu*S; I -> ; mu*I; at (time >= 1): C = 1;"
    )
    r = bngsim.Simulator(model).run((0, 3), n_points=4)
    share = 1 / (1 + 99 * np.exp(-2 * np.asarray(r.time)))
    x = np.asarray(r.species)
    np.testing.assert_allclose(x[:, 1] / (x[:, 0] + x[:, 1]), share, rtol=1e-4)


@pytest.mark.parametrize("rtol, atol", [(1e-8, 1e-8), (1e-6, 1e-8), (1e-4, 1e-6)])
def test_a_run_goes_on_from_what_is_left_of_a_population(epidemic, rtol, atol):
    """Most first legs leave a species below 0."""
    sim = bngsim.Simulator(epidemic)
    for first in range(20, 61, 8):
        epidemic.reset()
        sim.run((0, first), n_points=2, rtol=rtol, atol=atol)
        r = sim.run((first, first + 40), n_points=41, rtol=rtol, atol=atol)
        np.testing.assert_allclose(r.species, _exact(r.time), atol=100 * atol)


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_a_population_that_an_event_puts_there_twice(spelling):
    """Empty up to t = 5, dead by t = 60, and there again from t = 60 on."""
    model = _ant(
        "species S = 0, I = 0, R = 0; N := S + I + R; b = 2; mu = 1;"
        f"S -> I; {SPELLINGS[spelling]}; S -> ; mu*S; I -> ; mu*I; R -> ; mu*R;"
        "at (time >= 5): S = 890, I = 10, R = 100; at (time >= 60): S = 890, I = 10, R = 100;"
    )
    r = bngsim.Simulator(model).run(sample_times=[0, 4, 7, 9, 40, 50, 59, 62, 64, 100])
    since = np.array([0, 0, 2, 4, 35, 45, 54, 2, 4, 40.0])
    expected = _exact(since)
    expected[:2] = 0
    np.testing.assert_allclose(r.species, expected, atol=2e-4)


def test_a_population_that_builds_up_from_none():
    """No event puts it there, so nothing but the rows of the run sees it grow."""
    model = _ant(
        "species P = 990, Q = 10, S = 0, I = 0; N := S + I; b = 2; mu = 1;"
        "share := piecewise(I/N, N > 0, -1);"
        f"P -> S; 5*P; Q -> I; 5*Q; S -> I; {SPELLINGS['N > 0']}; S -> ; mu*S; I -> ; mu*I;"
    )
    for end in range(30, 101, 10):
        model.reset()
        r = bngsim.Simulator(model).run((0, end), n_points=end + 1)
        t = np.asarray(r.time)
        x = np.asarray(r.species)
        there = 1250 * (np.exp(-t) - np.exp(-5 * t))
        np.testing.assert_allclose(x[:, 2] + x[:, 3], there, atol=1e-3)
        share = np.asarray(r.expressions)[:, list(r.expression_names).index("share")]
        assert set(share[36:]) <= {-1.0}


@pytest.mark.parametrize("small, atol", [(1e-9, 1e-8), (1e-15, 1e-12)])
def test_a_population_smaller_than_an_exact_tolerance_still_lives(small, atol):
    """The solver keeps next to nothing of it, but its guard has not failed."""
    model = _ant(
        f"species S = {99 * small}, I = {small}, C = 0; N := S + I; b = 2; mu = 1;"
        f"S -> I; {SPELLINGS['N > 0']}; S -> ; mu*S; I -> ; mu*I; at (time >= 1): C = 1;"
    )
    r = bngsim.Simulator(model).run((0, 3), n_points=4, atol=bngsim.ExactAtol(atol), max_step=0.02)
    x = np.asarray(r.species)
    assert x[3, 1] / (x[3, 0] + x[3, 1]) > 0.5


#: Each species also falls to the next, so two sums run out, one before the other.
PATCHES = """
species S1 = 990, I1 = 10, S2 = 0, I2 = 0; N1 := S1 + I1; N2 := S2 + I2; b = 2; m = 1.5;
S1 -> I1; piecewise(b*S1*I1/N1, N1 > 0, 0); S2 -> I2; piecewise(b*S2*I2/N2, N2 > 0, 0);
S1 -> S2; m*S1; I1 -> I2; m*I1; {}
"""


@pytest.mark.parametrize("rest", ["S2 -> ; 0.5*S2; I2 -> ; 0.5*I2;", "I2 -> S2; 0.7*I2;"])
def test_two_patches_one_of_which_empties_first(rest):
    """N1 = 1000*exp(-m*t). N2 is what N1 has lost, less what has died at the rate 0.5."""
    for end in range(12, 121, 12):
        r = bngsim.Simulator(_ant(PATCHES.format(rest))).run((0, end), n_points=13)
        t = np.asarray(r.time)
        n1 = 1000 * np.exp(-1.5 * t)
        n2 = 1500 * (np.exp(-0.5 * t) - np.exp(-1.5 * t)) if "S2 ->" in rest else 1000 - n1
        x = np.asarray(r.species)
        np.testing.assert_allclose(x[:, 0] + x[:, 1], n1, atol=1e-3)
        np.testing.assert_allclose(x[:, 2] + x[:, 3], n2, atol=1e-3)


# ── Which guards are read so ─────────────────────────────────────────────────


def _fading(text: str) -> dict[int, int]:
    model = _ant(
        "species S = 9, I = 1, X = 1, Y = 0; N := S + I; b = 2; mu = 1;"
        f"S -> ; mu*S; I -> ; mu*I; X -> ; X; -> Y; mu;\n{text}"
    )
    return dict(switch_table(model).fading)


@pytest.mark.parametrize(
    ("text", "way"),
    [
        ("S -> I; piecewise(b*S*I/N, N > 0, 0)", 1),
        ("S -> I; piecewise(0, 0 >= N, b*S*I/N)", -1),
        ("S -> I; piecewise(b*S*I/N, N != 0, 0)", 1),
        ("S -> I; piecewise(b*S*I/N^2, N > 0, 0)*N", 1),
        ("lam := piecewise(b*I/N, N > 0, 0); S -> I; lam*S", 1),
        ("lam := piecewise(b*I/N, N > 0, 0); share := lam/b; S -> I; lam*S", 1),
        ("S -> I; piecewise(b*S*ln(N)*I/N, N > 0, 0)", 1),
    ],
)
def test_a_guard_whose_rates_all_go_to_0_with_the_sum(text, way):
    found = _fading(text)
    assert found and set(found.values()) == {way}


@pytest.mark.parametrize(
    "text",
    [
        # The rate jumps where the guard fails, or goes to 0 more slowly than N.
        "X -> Y; piecewise(b*X*S/N, N > 0, 0)",
        "S -> I; piecewise(b*S*I/N, N > 0, 0) + piecewise(0, N > 0, X)",
        "S -> I; piecewise(b*S/sqrt(N), N > 0, 0)",
        # One rate fades, and another on the same guard does not.
        "S -> I; piecewise(b*S*I/N, N > 0, 0); X -> Y; piecewise(b*X*I/N, N > 0, 0)",
        # An event is on the same surface, or reads the guard's function.
        "S -> I; piecewise(b*S*I/N, N > 0, 0); at (N <= 0): X = 5",
        "lam := piecewise(b*I/N, N > 0, 0); S -> I; lam*S; at (lam > 1.9): X = 5",
        "lam := piecewise(b*I/N, N > 0, 0); S -> I; lam*S; at (time > 5): X = lam",
        # A switch's threshold reads it.
        "lam := piecewise(b*I/N, N > 0, 0); S -> I; lam*S; X -> Y; piecewise(1, X > lam, 0)",
        "share := piecewise(I/N, N > 0, 0);"
        "S -> I; piecewise(1, share > 0.1, 2)*piecewise(b*S*I/N, N > 0, 0)",
        # Not a sum of species: a difference, a sum less a threshold, one species.
        "S -> I; piecewise(b*S*I/(S - I), S - I > 0, 0)",
        "S -> I; piecewise(b*S*I/N, N > 0.5, 0)",
        "S -> I; piecewise(b*S*ln(3/S), S > 0, 0)",
        "S -> I; piecewise(b*S*S*S*I/(S*S + I*I), S*S + I*I > 0, 0)",
    ],
)
def test_a_guard_that_is_read_to_the_last_bit(text):
    assert _fading(text) == {}


def test_a_rate_that_jumps_where_the_population_ends_is_not_run_past_it():
    """Hosts die out and the insects that bite them do not: c*Sv*Ih/Nh is c*Sv times a share that
    stays, and 0 past the guard. Nothing but the solver's error says when that is."""
    model = _ant(
        "species Sh = 99, Ih = 1, Sv = 1000, Iv = 0; Nh := Sh + Ih;"
        "Sh -> Ih; piecewise(0.001*Iv*Sh/Nh, Nh > 0, 0);"
        "Sv -> Iv; piecewise(0.5*Sv*Ih/Nh, Nh > 0, 0);"
        "Sh -> ; Sh; Ih -> ; Ih; Iv -> Sv; 0.1*Iv;"
    )
    with pytest.raises(bngsim.SimulationError):
        bngsim.Simulator(model).run((0, 200), n_points=11)


SHARES = {
    "N > 0": "piecewise(I/N, N > 0, -1)",
    "0 >= N": "piecewise(-1, 0 >= N, I/N)",
    "N == 0": "piecewise(-1, N == 0, I/N)",
    "N != 0": "piecewise(I/N, N != 0, -1)",
    "0 == N": "piecewise(-1, 0 == N, I/N)",
    "-1*N < 0": "piecewise(I/N, -1*N < 0, -1)",
}


@pytest.mark.parametrize("spelling", list(SHARES))
def test_what_a_run_reports_of_such_a_guard_is_its_other_branch(spelling):
    """The share of the infected, to be plotted: right while there is a population to speak of,
    and what the model gives an empty one from there. A schedule and events read the sides again
    long after that, where only the solver's error is left of N."""
    model = _epidemic(
        SPELLINGS[spelling],
        f"share := {SHARES[spelling]}; species C = 0; week := piecewise(1, (time % 7) >= 5, 2);"
        "C -> ; week*C; at (time >= 41): C = 1; at (C < 0.5): C = 1;",
    )
    for end in range(50, 101, 10):
        model.reset()
        r = bngsim.Simulator(model).run((0, end), n_points=end + 1)
        share = np.asarray(r.expressions)[:, list(r.expression_names).index("share")]
        expected = _exact(r.time)[:, 1] / _exact(r.time).sum(axis=1)
        np.testing.assert_allclose(share[:16], expected[:16], atol=1e-3)
        assert set(share[36:]) == {-1.0}
