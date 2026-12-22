"""dY_ss/dp of a species at trace level beside abundant ones (issue #2434).

The columns are solved by LU, whose rounding leaves an error in every entry the
size of 1e-16 of the largest ones. For a species at 1e-20 beside others at 30
that can be many times its own entry. ``steady_state()`` solves the columns a
second time a Newton step on and compares the two, each species over its own
concentration. Where the step moved the state in its last bits, the two solves
had different rounding, and the columns were refused though they exist
(12 of 50 conditions of Froehlich_CellSystems2018). Where the step left the
state as it was, both had the same rounding, the comparison was of a wrong
column with itself, and the column was returned.

The second solve is now a correction of the returned column, so that what is
compared is the error the column has, and a column with one is refined.

The oracle is the closed form of an enzyme E, made at a trace rate, that turns
an abundant substrate S into P: E = e/d, S = s/(g + k·E), P = k·E·S/h.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

PARAMS = ["e", "d", "s", "g", "k", "h"]


def _net(values, *, pool: bool = False, beside: int = 0) -> str:
    """The model. ``pool``: with a conserved pair, X -> Y at a·S and Y -> X at b,
    which moves with S. ``beside``: with that many species made and removed at
    rates of their own, which makes the system's factors sparse."""
    lines = [f"{name} {value!r}" for name, value in zip(PARAMS, values, strict=True)]
    species = ["E() 0", "S() 0", "P() 0"]
    reactions = ["0 1 e", "1 0 d", "0 2 s", "2 0 g", "1,2 1,3 k", "3 0 h"]
    if pool:
        lines += ["a 0.7", "b 2.0"]
        x, y = len(species) + 1, len(species) + 2
        species += ["X() 5", "Y() 0"]
        reactions += [f"2,{x} 2,{y} a", f"{y} {x} b"]
    for i in range(beside):
        lines += [f"in{i} {1.0 + 0.1 * i!r}", f"out{i} {0.5 + 0.01 * i!r}"]
        species.append(f"B{i}() 0")
        reactions += [f"0 {len(species)} in{i}", f"{len(species)} 0 out{i}"]

    def block(name, rows):
        numbered = "".join(f"    {i} {row}\n" for i, row in enumerate(rows, 1))
        return f"begin {name}\n{numbered}end {name}\n"

    return block("parameters", lines) + block("species", species) + block("reactions", reactions)


def _exact(values):
    """The steady state of E, S and P, and its derivatives (species by PARAMS)."""
    e, d, s, g, k, h = values
    E = e / d
    S = s / (g + k * E)
    P = k * E * S / h
    de, dd, ds, dg, dk, dh = np.eye(6)
    dE = de / d - dd * E / d
    dS = ds * S / s - (dg + k * dE + E * dk) * S / (g + k * E)
    dP = dk * P / k + dE * k * S / h + dS * k * E / h - dh * P / h
    return np.array([E, S, P]), np.array([dE, dS, dP])


def _off(result, values) -> float:
    """The largest error of an entry of E, S or P over the species' own
    concentration, as a fraction of its column's largest so taken."""
    y, exact = _exact(values)
    got = np.asarray(result.sensitivity)[:3, :6]
    np.testing.assert_allclose(np.asarray(result.concentrations)[:3], y, rtol=1e-4)
    over = np.abs(exact / y[:, None]).max(axis=0)
    return float((np.abs((got - exact) / y[:, None]).max(axis=0) / over).max())


def _simulator(tmp_path, text: str) -> bngsim.Simulator:
    path = tmp_path / "model.net"
    path.write_text(text)
    return bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode")


# Rates at which the columns were, before: refused for what a Newton step moved
# them by; refused for what they were where a run ends; and returned, wrong.
CASES = {
    "refused by the step": (2.6e-21, 5.7, 29.0, 0.049, 0.08, 0.18),
    "refused by the run": (6.7e-24, 0.08, 20.0, 19.0, 0.079, 9.2),
    "returned wrong": (1e-20, 1.0, 5.0, 10.0, 9.0, 0.1),
}


@pytest.mark.parametrize("method", ["integration", "newton"])
@pytest.mark.parametrize("values", CASES.values(), ids=CASES.keys())
def test_the_columns_of_a_trace_species_are_right(tmp_path, values, method):
    sim = _simulator(tmp_path, _net(values))
    out = sim.steady_state(sensitivity_params=PARAMS, tol=1e-13, method=method)
    assert _off(out, values) < 1e-6
    # The state was the root's already, and is the solver's own.
    assert out.sens_root_newton_steps == 0


def test_they_are_right_at_any_rates(tmp_path):
    """More than a third of these came back with a column more than 1% off, by up to 1e8
    times its size, and one in twenty was refused."""
    sim = _simulator(tmp_path, _net((1e-20, 1.0, 3.0, 0.1, 3.0, 0.1)))
    rng = np.random.default_rng(2434)
    for _ in range(300):
        values = 10 ** rng.uniform(-1.5, 1.5, 6)
        values[0] = 10 ** rng.uniform(-24, -14)
        for name, value in zip(PARAMS, values, strict=True):
            sim.model.set_param(name, float(value))
        sim.model.reset()
        out = sim.steady_state(sensitivity_params=PARAMS, tol=1e-13)
        assert _off(out, values) < 0.0101, values.tolist()


@pytest.mark.parametrize("values", CASES.values(), ids=CASES.keys())
def test_a_conserved_pair_beside_it_follows(tmp_path, values):
    """With a conservation law the columns are solved on a reduced system, and
    the pair's dependent species follows from the law. X = T·b/(b + a·S)."""
    sim = _simulator(tmp_path, _net(values, pool=True))
    assert sim.model.conservation_laws["n_laws"] == 1
    out = sim.steady_state(sensitivity_params=PARAMS, tol=1e-13)
    assert _off(out, values) < 1e-6
    (_, S, _), exact = _exact(values)
    dX = -5.0 * 2.0 * 0.7 / (2.0 + 0.7 * S) ** 2 * exact[1]
    got = np.asarray(out.sensitivity)[3:5, :6]
    np.testing.assert_allclose(got[0], dX, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(got[1], -dX, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("values", CASES.values(), ids=CASES.keys())
def test_so_are_they_in_a_network_whose_factors_are_sparse(tmp_path, values):
    """Sixty other species, whose own columns are 1/out and -in/out²."""
    sim = _simulator(tmp_path, _net(values, beside=60))
    out = sim.steady_state(sensitivity_params=[*PARAMS, "in7", "out7"], tol=1e-13)
    assert _off(out, values) < 1e-6
    got = np.asarray(out.sensitivity)
    np.testing.assert_allclose(got[10, 6:], [1 / 0.57, -1.7 / 0.57**2], rtol=1e-9)
    assert np.all(got[10, :6] == 0.0)


def test_columns_with_no_error_are_the_solvers_own(tmp_path):
    """Nothing at trace level: no column is refined, and none moves."""
    values = (2.0, 1.0, 3.0, 0.5, 0.3, 0.7)
    out = _simulator(tmp_path, _net(values)).steady_state(sensitivity_params=PARAMS, tol=1e-13)
    assert _off(out, values) < 1e-9
    assert out.sens_root_column_shift < 1e-12 and out.sens_root_hold_shift < 1e-9
