"""A table in the held engine is parted at the knots it breaks at (issue #2058).

The run stops where a table on the time or a clock passes a knot it bends or jumps at,
and nowhere else, while the held copy numbered its pieces by every knot. So a linear
table with a knot on a straight stretch, as one that is flat for a while has, was
refused: the piece changed between two stops. Both now read
``_switch_table.breaking_knots``.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._expr_tree import If, Num
from bngsim._held import _by_halves
from bngsim._switch_table import breaking_knots

# ── Which knots a table breaks at ───────────────────────────────────────────


@pytest.mark.parametrize(
    "xs, ys, at",
    [
        ([0, 1, 2, 3], [1, 3, 2, 1], (0, 1, 3)),  # 2 is on the way down
        ([0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 1], (2, 3)),
        ([0, 1, 2, 3], [0, 1, 2, 3], (0, 3)),  # its ends alone: it is flat outside them
        ([0, 1, 2, 50], [0, 0.5, 1, 1], (0, 2)),
        ([0, 1, 2], [4, 4, 4], ()),
        ([0, 1], [1, 2], (0, 1)),
        ([0, 0.1, 0.2, 0.7], [0, 0.03, 0.06, 0.21], (0, 3)),  # a line to rounding
    ],
)
def test_where_a_linear_table_bends(xs, ys, at) -> None:
    assert breaking_knots("linear", xs, ys) == at


@pytest.mark.parametrize(
    "ys, at",
    [
        ([1, 1, 2, 2], (2,)),
        ([1, 2, 3, 4], (1, 2, 3)),
        ([5, 5, 5, 5], ()),
        # Below its first knot it holds its first value, so it never jumps there.
        ([7, 0, 0, 7], (1, 3)),
    ],
)
def test_where_a_step_table_jumps(ys, at) -> None:
    assert breaking_knots("step", [1, 2, 3, 4], ys) == at


def test_a_table_with_a_value_that_is_no_number_breaks_everywhere() -> None:
    for bad in (math.nan, math.inf):
        assert breaking_knots("linear", [0, 1, 2], [1, bad, 1]) == (0, 1, 2)
        assert breaking_knots("step", [0, 1, 2], [1, bad, 1]) == (1, 2)


@pytest.mark.parametrize("method", ["linear", "step"])
def test_turns_that_add_up_break_at_every_knot(method) -> None:
    # Each step or turn is a few last digits, and 4000 of them are not: read as one
    # piece, the table would be off by all of them together.
    ulp = math.ulp(1.0)
    n = 4001
    xs = [float(i) for i in range(n)]
    ys = [1.0 + 4 * ulp * i for i in range(n)]
    if method == "linear":
        ys = [1.0 + (4 * ulp * (i * i) / n) for i in range(n)]
    found = breaking_knots(method, xs, ys)
    assert len(found) > n - 3

    # What the pieces read is the table to its rounding.
    ends = sorted({0, *found, n - 1})
    level = np.asarray(ys)
    if method == "linear":
        read = np.interp(xs, [xs[j] for j in ends], [ys[j] for j in ends])
    else:
        read = np.asarray([ys[max(j for j in ends if j <= i)] for i in range(0, n, 97)])
        level = level[::97]
    assert np.abs(read - level).max() <= 16 * ulp


def test_a_table_is_flat_before_its_first_break() -> None:
    # The first 4000 knots go up in a line, by a few last digits each, and the piece
    # before the first break holds the first value.
    ulp = math.ulp(1.0)
    ys = [1.0 + 4 * ulp * i for i in range(4000)] + [2.0]
    assert len(breaking_knots("linear", [float(i) for i in range(4001)], ys)) > 3990


# ── A run and a steady state on such tables ─────────────────────────────────

_NET = """begin parameters
    1 k 1
    2 kr 0.5
end parameters
begin functions
    1 t() tfun({xs},{ys},{index}{method})
end functions
begin species
    1 A() 1
    2 B() 0
    3 C() 0
end species
begin reactions
    1 1 2 t
    2 2 1 kr
    3 0 3 k
end reactions
begin groups
    1 Atot 1
    2 Ctot 3
end groups
"""

SHAPES = {
    "flat, then flat": ("[0,1,2,3,4,5]", "[0,0,0,1,1,1]"),
    "a line": ("[0,1,2,3]", "[0,1,2,3]"),
    "flat to its end": ("[0,1,2,50]", "[0,0.5,1,1]"),
    "bends": ("[0,1,2,3]", "[1,3,2,1]"),
    "from past the start": ("[0.5,1,2,3]", "[2,2,1,0.5]"),
}


def test_a_line_is_drawn_between_two_breaks(tmp_path) -> None:
    # The second knot is off the line 0 to 2 by the rounding of its value. Drawn through
    # the first two, 1e-6 apart, the line would be off by 1e-9 where it ends.
    path = tmp_path / "m.net"
    ys = f"[1,{1.000001 + 8 * math.ulp(1.0)!r},3,0]"
    path.write_text(_NET.format(xs="[0,1e-6,2,3]", ys=ys, index="time", method=""))
    r = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode", switches="held").run(
        t_span=(0.0, 1.9), n_points=2
    )
    assert abs(r.expressions["t"][-1] - 2.9) < 1e-12


@pytest.mark.parametrize("method", ["", ',method=>"step"'], ids=["linear", "step"])
@pytest.mark.parametrize("index", ["time", "Ctot", "Atot"])
@pytest.mark.parametrize("xs, ys", list(SHAPES.values()), ids=list(SHAPES))
def test_a_run_reads_such_a_table_as_todays_engine_does(tmp_path, xs, ys, index, method) -> None:
    # Before: "cannot place every crossing" for the first three on time and the counter.
    path = tmp_path / "m.net"
    path.write_text(_NET.format(xs=xs, ys=ys, index=index, method=method))
    got = [
        bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode", switches=switches).run(
            t_span=(0.0, 6.0), n_points=13, rtol=1e-10, atol=1e-12
        )
        for switches in ("live", "held")
    ]
    np.testing.assert_allclose(got[1].species, got[0].species, atol=1e-8)
    np.testing.assert_allclose(got[1].expressions["t"], got[0].expressions["t"], atol=1e-7)


def test_a_run_stops_only_where_a_table_breaks(tmp_path) -> None:
    # A flat table of 2001 knots with one ramp in it: two stops, not two thousand.
    xs = [i / 1000 for i in range(2001)]
    ys = [0 if x <= 1.0 else 1 if x >= 1.5 else 2 * (x - 1.0) for x in xs]
    path = tmp_path / "m.net"
    path.write_text(_NET.format(xs=str(xs), ys=str(ys), index="time", method=""))
    r = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode", switches="held").run(
        t_span=(0.0, 3.0), n_points=4, rtol=1e-8, atol=1e-10
    )
    assert r.solver_stats["n_steps"] < 300
    ref = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode", switches="live").run(
        t_span=(0.0, 3.0), n_points=4, rtol=1e-11, atol=1e-13
    )
    np.testing.assert_allclose(r.species, ref.species, atol=1e-6)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 9, 1000])
def test_the_piece_is_found_by_halves(n) -> None:
    # Each leaf is reached by the branch of its number, in no more tests than halving takes.
    tree = _by_halves([Num(str(i)) for i in range(n)], lambda j: Num(str(j)))
    for b in {0, 1, n // 2, n - 2, n - 1} & set(range(n)):
        node, tests = tree, 0
        while isinstance(node, If):
            node, tests = node.then if b >= int(node.cond.text) else node.otherwise, tests + 1
        assert node.text == str(b)
        assert tests <= math.ceil(math.log2(n))


@pytest.mark.parametrize("method", ["linear", "step"])
def test_a_table_of_thousands_of_points_runs(tmp_path, method) -> None:
    """Oracle: the integral of the table itself. Before: one if() for each point, inside the
    one before it, so 5000 points were "ExprTk compilation failed", and 1000 took a Simulator
    12 s to make and ran a build with large stack frames out of stack."""
    n = 5000 if method == "step" else 700
    xs = np.linspace(0.0, 10.0, n)
    ys = 2.0 + np.sin(xs)
    area = np.sum(ys[:-1] * np.diff(xs)) if method == "step" else np.trapezoid(ys, xs)
    data = ",".join(f"[{','.join(repr(float(v)) for v in vs)}]" for vs in (xs, ys))
    path = tmp_path / "m.net"
    path.write_text(
        "begin parameters\n    1 k 1\nend parameters\n"
        f'begin functions\n    1 F() tfun({data},time,method=>"{method}")\nend functions\n'
        "begin species\n    1 A() 0\nend species\n"
        "begin reactions\n    1 0 1 F\nend reactions\n"
    )
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", switches="held", codegen=False
    )
    r = sim.run(t_span=(0.0, 10.0), n_points=3, rtol=1e-9, atol=1e-11)
    assert r.species[-1, 0] == pytest.approx(area, rel=1e-12 if method == "step" else 1e-6)


def test_a_table_only_a_report_reads_before_a_time_is_known(tmp_path) -> None:
    # steady_state() has no time, so what a table on the time reports there is no
    # number, and the solve goes on.
    text = _NET.format(xs="[0,1,2,3,4,5]", ys="[0,0,0,1,1,1]", index="time", method="")
    path = tmp_path / "m.net"
    path.write_text(text.replace("    1 1 2 t\n", "    1 1 2 k\n").replace("    3 0 3 k\n", ""))
    r = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", switches="held"
    ).steady_state()
    assert r.converged
    np.testing.assert_allclose(r.concentrations[:2], [1.0 / 3.0, 2.0 / 3.0], rtol=1e-8)
    assert np.isnan(r._expression_values[r.expression_names.index("t")])
