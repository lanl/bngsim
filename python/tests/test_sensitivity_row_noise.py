"""Issue #2484: a sensitivity is held to the run's own tolerances, where its species is.

Two things let a small entry of a column go unwatched, and what it was wrong by
came back with it when it grew:

* its absolute tolerance was ``atol·max(|y_i(0)|, 1)/|p|``, looser than the
  ``atol`` the caller asked for by the size the species starts at, and by
  ``1/|p|`` for a parameter under 1. BIOMD0000000810's T cells start at 5.6e4,
  fall to 7e-15 and grow back: ``dT/dlambda_Tc1`` came back 4e-3 off at rtol
  1e-9;
* every row was taken to carry ``eps`` of the column's largest entry (#177,
  #183), whether or not anything large feeds it. BIOMD0000000923's osteoclasts
  fall to 1e-10 between bursts beside an osteoblast entry of 1e2, had a tolerance
  as large as themselves there, and came back 1.3e-3 off.

The absolute tolerance is now ``atol_i/max(|p|, 1)``, or a hundredth of
``rtol·|y_i(t)|/|p|`` where that is larger (``|p|`` being 1 for a parameter at 0). It
follows the species down and up again. The second part is also what keeps it over the
rounding of a row: the terms a row is summed from are those of the species' own rate,
over p, and the run holds the species no finer than ``rtol``. The tests at the end
hold it from that side.

The oracles are closed forms, and for the two models without one, central
differences of plain runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from bngsim import Model, Simulator

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"


def _sens(model: Model, params, times, method: str = "staggered", **tol):
    r = Simulator(
        model, method="ode", sensitivity_params=list(params), sensitivity_method=method
    ).run(sample_times=list(times), timeout=120, **tol)
    return r, np.asarray(r.sensitivities), list(r.species_names)


def _off(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Each (species, parameter) series' largest error, as a share of its peak."""
    return np.abs(got - want).max(axis=0) / np.abs(want).max(axis=0)


def _differences(load, params, times, h: float):
    """Fourth-order central differences of plain runs at tight tolerances."""
    out = []
    for p in params:
        runs = {}
        for k in (-2, -1, 1, 2):
            m = load()
            p0 = m.get_param(p)
            m.set_param(p, p0 * (1 + k * h))
            runs[k] = np.asarray(
                Simulator(m, method="ode")
                .run(sample_times=list(times), rtol=1e-12, atol=1e-16, timeout=120)
                .species
            )
        d = (8 * (runs[1] - runs[-1]) - (runs[2] - runs[-2])) / (12 * h * p0)
        out.append(d)
    return np.stack(out, axis=-1)


# ── Out of a trough ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["staggered", "simultaneous"])
def test_a_species_that_falls_to_nothing_and_grows_back(method):
    """N = N0·exp(p·((t − t0)² − t0²)/2) falls from 1e8 to 1e-7 at t0 and is
    back at 1e8 at 2·t0; dN/dp is N times the exponent over p. It was held to
    1e8 times the atol asked for, 1e-4, all the way down, and was 1.4e-2 off at
    the top (4e-3 with the simultaneous corrector); it is 3e-4 off."""
    n0, p = 1e8, 1.0
    t0 = float(np.sqrt(2 * np.log(1e15) / p))
    t = np.linspace(0, 2 * t0, 41)
    m = Model.from_antimony_string(
        f"model trough\n  species N;\n  J1: N -> ; p*({t0!r} - time)*N;\n"
        f"  p = {p!r}; N = {n0!r};\nend"
    )
    _r, s, _names = _sens(m, ["p"], t, method, rtol=1e-9, atol=1e-12)
    g = ((t - t0) ** 2 - t0**2) / 2
    assert _off(s[:, 0, 0], n0 * np.exp(p * g) * g) < 1e-3


@pytest.mark.parametrize("method", ["staggered", "simultaneous"])
def test_a_small_parameter_s_column_is_held_to_the_atol_asked_for(method):
    """a = 1e-6 added to an input of 1, and X at its steady state 1 + a. X never
    moves, so the column alone sets the step: dX/da = 1 - exp(-t). ``atol/|a|``,
    which the column was held to, is 1e6 times the atol asked for (the default)."""
    t = np.linspace(0, 20, 21)
    m = Model.from_antimony_string(
        "model steady\n  species X;\n  J1: -> X; k*(1 + a);\n  J2: X -> ; k*X;\n"
        "  k = 1; a = 1e-6; X = 1 + 1e-6;\nend"
    )
    _r, s, _names = _sens(m, ["a"], t, method, rtol=1e-9, atol=1e-8)
    assert _off(s[:, 0, 0], 1 - np.exp(-t)) < 1e-4


BONE = """
model bone
  species C, B;
  J1: -> C; a1*C^1.1*B^g;
  J2: C -> ; b1*C;
  J3: -> B; a2*C;
  J4: B -> ; b2*B;
  a1 = 3; a2 = 4; b1 = 0.2; b2 = 0.02; g = -0.5; C = 15; B = 316;
end
"""


def test_a_small_row_beside_a_large_one_that_does_not_feed_it():
    """Bone remodelling in bursts, BIOMD0000000923's shape: between two, the
    osteoclasts C fall to 1e-8 while B's entries stay large. They were 1.1e-3
    to 1.5e-3 off at these tolerances, and are 2e-5 to 6e-5 off."""
    params = ["a1", "a2", "b1", "b2"]
    t = np.linspace(0, 1200, 241)
    _r, s, _names = _sens(Model.from_antimony_string(BONE), params, t, rtol=1e-9, atol=1e-12)
    want = _differences(lambda: Model.from_antimony_string(BONE), params, t, 1e-5)
    assert _off(s, want).max() < 3e-4


@pytest.mark.parametrize("method", ["staggered", "simultaneous"])
def test_biomd_810_as_the_issue_runs_it(method):
    """The cytotoxic T cells' column for lambda_Tc1, over every parameter: 4.3e-3
    off as filed, 4e-4 with the simultaneous corrector. The difference of two
    plain runs at h = 1e-3 is within 5e-5 of it."""
    path = DATA / "BIOMD0000000810.xml"
    t = np.linspace(0, 50, 101)
    m = Model.load(path)
    params = [p for p in m.primary_param_names if p not in {"compartment", "gamma_CR"}]
    _r, s, names = _sens(m, params, t, method, rtol=1e-9, atol=1e-12)
    want = _differences(lambda: Model.load(path), ["lambda_Tc1"], t, 1e-3)
    row = names.index("Cytotoxic_T_Cells_T_C")
    assert _off(s[:, row, params.index("lambda_Tc1")], want[:, row, 0]) < 3e-4


# ── Where rounding reaches a row ───────────────────────────────


def test_a_row_cleared_ever_faster_is_held_to_what_it_is():
    """V is made from I and cleared by A, which grows as e^t: at t = 60 the
    clearance is 1e26 a unit of time and V = q·I/(k·A) is 2e-21. Its tolerance
    was the rounding of the terms of dV/drho kept for a thousandth of the run,
    many times dV/drho itself, which came back 3e31 with no error raised."""
    m = Model.from_antimony_string(
        """
        model virus
          species A, V, I;
          J1: -> A; rho*A;
          J2: -> V; q*I;
          J3: V -> ; k*A*V;
          J4: I -> ; d*I;
          rho = 1; q = 5; k = 1; d = 0.05; A = 1; V = 100; I = 1e6;
        end
        """
    )
    t = np.linspace(0, 60, 31)
    r, s, names = _sens(m, ["rho", "q", "k", "d"], t)  # the default tolerances
    late = t > 10  # V is at q·I/(k·A) to 1e-4 from here on
    v = 5e6 * np.exp(-1.05 * t)
    want = np.stack([-t * v, v / 5, -v, -t * v], axis=-1)
    got = s[:, names.index("V"), :]
    peak = np.abs(got[~late]).max(axis=0)
    assert np.all(np.isfinite(got))
    assert np.all(np.abs(got - want)[late].max(axis=0) < 1e-6 * np.maximum(peak, 1e6))


@pytest.mark.parametrize(("rtol", "atol"), [(1e-9, 1e-12), (1e-10, 1e-14)])
def test_a_parameter_of_1e_minus_31_over_a_chain(rtol, atol):
    """A channel whose rates are all k_B·T/h times something, as in
    MODEL0848062679: dC_i/dh is of order 1e33 and its rounding 1e17. At t = 0
    the column is 0, so the rounding is not seen in it yet, only in the terms
    of the rows that are fed first; a row further down the chain held to its
    atol there would be held 1e29 times under what reaches it in the first step."""
    h = 6.62607e-31
    ahead, back = (4e3, 3e3, 2e3, 1e3), (1.0, 2.0, 3.0, 4.0)
    n = len(ahead)
    lines = ["model channel"]
    gen = np.zeros((n + 1, n + 1))
    for i, (a, b) in enumerate(zip(ahead, back, strict=True)):
        lines.append(
            f"  F{i}: C{i} -> C{i + 1}; (a{i}/h)*C{i}; B{i}: C{i + 1} -> C{i}; (b{i}/h)*C{i + 1};"
        )
        lines.append(f"  a{i} = {a * h!r}; b{i} = {b * h!r};")
        gen[i, i] -= a
        gen[i + 1, i] += a
        gen[i + 1, i + 1] -= b
        gen[i, i + 1] += b
    lines.append(f"  h = {h!r};")
    lines += [f"  C{i} = {float(i == 0)};" for i in range(n + 1)] + ["end"]
    t = np.array([0.0, 1e-4, 1e-3, 1e-2, 1.0, 10.0, 100.0])
    r, s, names = _sens(
        Model.from_antimony_string("\n".join(lines)), ["h"], t, rtol=rtol, atol=atol
    )
    w, v = np.linalg.eig(gen)
    c = np.linalg.solve(v, np.eye(n + 1)[0])
    # Every rate goes as 1/h: dy/dh = -(t/h)·gen·y.
    want = np.stack([-(q / h) * (gen @ (v @ (np.exp(w * q) * c))).real for q in t])
    order = [names.index(f"C{i}") for i in range(n + 1)]
    assert _off(s[:, order, 0], want).max() < 1e-6
    assert r.solver_stats["n_steps"] < 20_000


# ── A tolerance is not under the rounding of the species itself ──────────────


@pytest.mark.parametrize("method", ["staggered", "simultaneous"])
@pytest.mark.parametrize(
    "tol",
    [
        {},
        {"rtol": 1e-6, "atol": 1e-9},
        {"rtol": 1e-9, "atol": 1e-12},
        {"rtol": 1e-9, "atol": [1e-12, 1e-12]},
        {"rtol": 1e-11, "atol": 1e-14},
    ],
    ids=["default", "1e-6", "1e-9", "1e-9 per species", "1e-11"],
)
def test_a_fast_variable_over_a_small_capacitance(tol, method):
    """V' = (a·X - g·V)/C with C = 6.75e-6, as the membrane of BIOMD0000000232:
    dV/dC decays to 0 while V stays at 75, and V/C rounds to 2e-9 there. Held to
    atol alone, the run had no step small enough from rtol 3e-9 down."""
    c, a, g, k, x0, x1 = 6.75e-6, 150.0, 1.0, 1.0, 1.0, 0.5
    m = Model.from_antimony_string(
        "model cap\n  species X, V;\n  J1: -> X; k*(x1 - X);\n  J2: -> V; (a*X - g*V)/C;\n"
        f"  C = {c}; a = {a}; g = {g}; k = {k}; x1 = {x1}; X = {x0}; V = {a * x0 / g};\nend"
    )
    t = np.linspace(0, 40, 41)
    r, s, names = _sens(m, ["C"], t, method=method, **tol)
    # V = a·x1/g + a·(x0 - x1)·exp(-k·t)/(g - k·C) from the first output on.
    want = a * (x0 - x1) * k / (g - k * c) ** 2 * np.exp(-k * t[1:])
    got = s[1:, names.index("V"), 0]
    assert np.abs(got - want).max() < 1e-4 * want.max()
    assert r.solver_stats["n_steps"] < 2_000


@pytest.mark.parametrize("c", [6.75e-6, 1e-3])
def test_a_parameter_at_0_beside_a_small_capacitance(c):
    """The same with the capacitance C + p and p at 0, as an offset a model ships
    unused. 0 is no scale, so dV/dp is held as for a p of 1: held to atol alone, this
    took 116,595 steps at C = 1e-3, and had none small enough at C = 6.75e-6."""
    a, g, k, x0, x1 = 150.0, 1.0, 1.0, 1.0, 0.5
    m = Model.from_antimony_string(
        "model cap\n  species X, V;\n  J1: -> X; k*(x1 - X);\n"
        "  J2: -> V; (a*X - g*V)/(C + p);\n"
        f"  C = {c}; p = 0; a = {a}; g = {g}; k = {k}; x1 = {x1}; X = {x0}; V = {a * x0 / g};\nend"
    )
    t = np.linspace(0, 40, 41)
    r, s, names = _sens(m, ["p"], t, rtol=1e-8, atol=1e-11)
    want = a * (x0 - x1) * k / (g - k * c) ** 2 * np.exp(-k * t[1:])
    assert np.abs(s[1:, names.index("V"), 0] - want).max() < 1e-4 * want.max()
    assert r.solver_stats["n_steps"] < 2_000


def test_a_large_parameter_s_tolerance_follows_the_species_with_an_atol_tracked():
    """The same under the tracking rule for the state's atol (#213), which has an
    error-weight function of its own."""
    c, a = 6.75e-6, 150.0
    m = Model.from_antimony_string(
        "model cap\n  species X, V;\n  J1: -> X; k*(x1 - X);\n  J2: -> V; (a*X - g*V)/C;\n"
        f"  C = {c}; a = {a}; g = 1; k = 1; x1 = 0.5; X = 1; V = {a};\nend"
    )
    t = np.linspace(0, 40, 41)
    r, s, names = _sens(m, ["C"], t, rtol=1e-9, atol="tracking")
    want = a * 0.5 / (1 - c) ** 2 * np.exp(-t[1:])
    assert np.abs(s[1:, names.index("V"), 0] - want).max() < 1e-4 * want.max()
    assert r.solver_stats["n_steps"] < 2_000


def test_the_sensitivities_of_an_atol_per_species_follow_it():
    """Each row is held to its own species' atol (#196), and no looser for a
    species that starts large."""
    m = Model.from_antimony_string(
        "model two\n  J1: A -> B; k*A;\n  k = 0.5; A = 1e6; B = 0;\nend"
    )
    sim = Simulator(m, method="ode", sensitivity_params=["k"])
    t = np.linspace(0, 40, 21)
    want = -t * 1e6 * np.exp(-0.5 * t)
    tight = sim.run(sample_times=list(t), rtol=1e-4, atol=[1e-9, 1e-9])
    m.reset()
    loose = sim.run(sample_times=list(t), rtol=1e-4, atol=[1e3, 1e3])
    off = [np.abs(np.asarray(r.sensitivities)[:, 0, 0] - want)[-1] for r in (tight, loose)]
    assert off[0] < off[1]
    assert tight.solver_stats["n_steps"] > loose.solver_stats["n_steps"]
