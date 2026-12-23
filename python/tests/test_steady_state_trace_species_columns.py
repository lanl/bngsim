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

A trace species of a conserved pool has the same trouble by another way. Where
the pool's law is solved for it, its column is minus the sum of the abundant
members', and what those cancel to is their rounding. The law is now solved for
a member that carries the total. The oracle is S1 <-> S2, S2 -> P by the same
enzyme, P -> S1.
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
    times its size, and one in twenty was refused. An error under the 1% that
    the check allows is corrected too."""
    sim = _simulator(tmp_path, _net((1e-20, 1.0, 3.0, 0.1, 3.0, 0.1)))
    rng = np.random.default_rng(2434)
    for _ in range(300):
        values = 10 ** rng.uniform(-1.5, 1.5, 6)
        values[0] = 10 ** rng.uniform(-24, -14)
        for name, value in zip(PARAMS, values, strict=True):
            sim.model.set_param(name, float(value))
        sim.model.reset()
        out = sim.steady_state(sensitivity_params=PARAMS, tol=1e-13)
        assert _off(out, values) < 1e-3, values.tolist()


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


def _blocks(rows) -> str:
    return "".join(
        f"begin {name}\n"
        + "".join(f"    {i} {row}\n" for i, row in enumerate(lines, 1))
        + f"end {name}\n"
        for name, lines in rows.items()
    )


# ── A trace member of an abundant pool ──────────────────────────────────────

POOL_PARAMS = ["n", "e", "d", "a", "b", "k", "h"]


def _pool_net(values, order, *, sink: bool = False) -> str:
    """S1 <-> S2 at a and b, S2 -> P by E at k, P -> S1 at h; n of S1 at the start.
    The species are read in ``order``: the law is solved for the first of the
    pool's. ``sink``: with a W that S2 makes and nothing removes."""
    species = [*order, "W"] if sink else list(order)
    at = {name: i for i, name in enumerate(species, 1)}
    start = {"S1": "n"}
    pairs = {name: ",".join(map(str, sorted((at["E"], at[name])))) for name in ("S2", "P")}
    reactions = [
        f"0 {at['E']} e",
        f"{at['E']} 0 d",
        f"{at['S1']} {at['S2']} a",
        f"{at['S2']} {at['S1']} b",
        f"{pairs['S2']} {pairs['P']} k",
        f"{at['P']} {at['S1']} h",
    ]
    if sink:
        reactions.append(f"{at['S2']} {at['S2']},{at['W']} h")
    rows = {
        "parameters": [f"{p} {v!r}" for p, v in zip(POOL_PARAMS, values, strict=True)],
        "species": [f"{name}() {start.get(name, 0)}" for name in species],
        "reactions": reactions,
    }
    return _blocks(rows)


def _pool_exact(values):
    """E, S1, S2 and P, and their derivatives over themselves, by POOL_PARAMS,
    written so that nothing in them cancels."""
    n, e, d, a, b, k, h = values
    dn, de, dd, da, db, dk, dh = np.eye(7)
    E, q = e / d, k * e / d
    dq = q * (dk / k + de / e - dd / d)
    D = 1 + (b + q) / a + q / h
    dD = (db + dq) / a - da * (b + q) / a**2 + dq / h - dh * q / h**2
    S2 = n / D
    over_S2 = dn / n - dD / D
    over = np.array(
        [
            de / e - dd / d,
            over_S2 + (db + dq) / (b + q) - da / a,
            over_S2,
            over_S2 + dq / q - dh / h,
        ]
    )
    return np.array([E, S2 * (b + q) / a, S2, q * S2 / h]), over


def _pool_off(result, order, values) -> float:
    y, over = _pool_exact(values)
    at = [list(order).index(name) for name in ("E", "S1", "S2", "P")]
    np.testing.assert_allclose(np.asarray(result.concentrations)[at], y, rtol=1e-4)
    got = np.asarray(result.sensitivity)[at] / y[:, None]
    return float((np.abs(got - over).max(axis=0) / np.abs(over).max(axis=0)).max())


ORDERS = [("E", "P", "S1", "S2"), ("E", "S1", "S2", "P"), ("S2", "P", "E", "S1")]


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_a_trace_member_of_an_abundant_pool(tmp_path, order):
    """Read first of the pool's, P was refused in nine of ten of these and wrong in
    the rest, by up to 1e7 times. Whatever the order, none is now."""
    sim = _simulator(tmp_path, _pool_net((10.0, 1e-20, 1.0, 1.0, 1.0, 1.0, 1.0), order))
    assert sim.model.conservation_laws["n_laws"] == 1
    rng = np.random.default_rng(2434)
    for _ in range(100):
        values = 10 ** rng.uniform(-1.3, 1.3, 7)
        values[1] = 10 ** rng.uniform(-24, -14)
        for name, value in zip(POOL_PARAMS, values, strict=True):
            sim.model.set_param(name, float(value))
        sim.model.reset()
        out = sim.steady_state(sensitivity_params=POOL_PARAMS, tol=1e-13)
        assert _pool_off(out, order, values) < 1e-3, values.tolist()


def test_and_with_a_sink_the_mask_leaves_out(tmp_path):
    values = (10.0, 1e-20, 20.0, 1.0, 4.0, 0.06, 0.9)
    order = ORDERS[0]
    sim = _simulator(tmp_path, _pool_net(values, order, sink=True))
    out = sim.steady_state(sensitivity_params=POOL_PARAMS, tol=1e-13, mask=[True] * 4 + [False])
    assert _pool_off(out, order, values) < 1e-6
    assert np.all(np.isnan(np.asarray(out.sensitivity)[4]))


def test_a_pool_with_no_trace_member_keeps_its_law(tmp_path):
    """The law is solved for P, at a thousandth of the pool, as it was."""
    values = (10.0, 1e-3, 1.0, 1.0, 1.0, 1.0, 1.0)
    out = _simulator(tmp_path, _pool_net(values, ORDERS[0])).steady_state(
        sensitivity_params=POOL_PARAMS, tol=1e-13
    )
    assert _pool_off(out, ORDERS[0], values) < 1e-9


# ── Beyond what refinement reaches ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("kr3", "order"),
    [(0.12499939568026926, (2, 3, 1, 0, 4)), (20.0, (1, 0, 4, 3, 2))],
    ids=["kr3=0.125", "kr3=20"],
)
def test_a_column_no_pass_can_correct_is_refused(tmp_path, kr3, order):
    """X0 <-> X1 <-> X2 <-> X3 <-> X4 with X0 at 1e-34 of the pool. A pass of
    refinement leaves 1e-32 of the abundant entries in every other, the same at
    each pass, so that none moves dX0/dT0 from -2.1e-35, where it is 6.6e-36.
    Its equation is not met, and says so."""
    pairs = [
        (4.46430611104423, 5.3e-12),
        (0.18096012040942022, 4e-22),
        (5.092408272508035, 2.784565903356776),
        (27.020485001384806, kr3),
    ]
    at = {i: k for k, i in enumerate(order, 1)}
    rows = {
        "parameters": ["T0 11.657548180884424"]
        + [
            f"k{way}{i} {v!r}" for i, p in enumerate(pairs) for way, v in zip("fr", p, strict=True)
        ],
        "species": [f"X{i}() {'T0' if i == 0 else 0}" for i in order],
        "reactions": [
            row
            for i in range(4)
            for row in (f"{at[i]} {at[i + 1]} kf{i}", f"{at[i + 1]} {at[i]} kr{i}")
        ],
    }
    sim = _simulator(tmp_path, _blocks(rows))
    with pytest.raises(bngsim.SimulationError, match="does not return dY_ss/dp"):
        sim.steady_state(sensitivity_params=["T0", "kf0", "kr0"], tol=1e-13)


@pytest.mark.parametrize("h", [1e-7, 1e-6])
def test_a_column_the_run_does_not_reach_is_refused_however_wrong_it_was(tmp_path, h):
    """P settles at h, which leaves e^(-h·max_time) of dP/ds unestablished: most
    of it. The solver's column is a thousand times what it is and more, and as a
    share of that one what is left is nothing."""
    values = (*CASES["returned wrong"][:5], h)
    with pytest.raises(bngsim.SimulationError, match="does not reach in the time"):
        _simulator(tmp_path, _net(values)).steady_state(sensitivity_params=["s"], tol=1e-13)


def test_a_column_of_zeros_stays_one(tmp_path):
    """No column but P's reads h, and one that had no error is not touched."""
    values = CASES["returned wrong"]
    out = _simulator(tmp_path, _net(values)).steady_state(sensitivity_params=PARAMS, tol=1e-13)
    assert np.all(np.asarray(out.sensitivity)[:2, PARAMS.index("h")] == 0.0)
