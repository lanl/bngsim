"""The verdict on a steady state that is on the surface of a switch (issue #2060).

``root_stability`` was read off the Jacobian on the branch the held engine stood on.
A state beside the surface can be on the other branch, where the root repels it. Each
verdict here is worked out by hand from the slopes of the rates on both sides.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

JACOBIANS = pytest.mark.parametrize("jacobian", ["auto", "fd"])


def root(text: str, jacobian: str = "auto", **asked) -> bngsim.SteadyStateResult:
    model = bngsim.Model.from_antimony_string(text)
    simulator = bngsim.Simulator(model, switches="held", jacobian=jacobian)
    result = simulator.steady_state(method="newton", **asked)
    assert result.converged
    return result


@JACOBIANS
@pytest.mark.parametrize(
    "law",
    [
        "piecewise(2*S/(1 + S), S > 0, 0)",
        "piecewise(2*S/(1 + S), S >= 0, 0)",
        "piecewise(0, S <= 0, 2*S/(1 + S))",
        "piecewise(2/(1 + 1/S), S > 0, 0)",
        "2*max(S, 0)/(1 + max(S, 0))",
        "2*S/(1 + S)",
    ],
)
def test_an_empty_pool_that_grows_from_any_amount(law, jacobian):
    """S' = 2S/(1 + S) - S: of slope 1 at S = 0, whichever way the guard is written."""
    result = root(f"species S = 0; J: -> S; {law}; D: S -> ; S;", jacobian)
    assert result.concentrations == pytest.approx([0.0], abs=1e-12)
    assert result.root_stability == "unstable"
    assert np.real(result.eigenvalues) == pytest.approx([1.0], rel=1e-5)


@JACOBIANS
@pytest.mark.parametrize(
    ("law", "verdict", "slope"),
    [
        # The slopes above and below, and the larger of the two.
        ("-0.5*abs(S - 1)", "unstable", 0.5),
        ("piecewise(-(S - 1), S >= 1, 2*(S - 1))", "unstable", 2.0),
        ("piecewise(2*(S - 1), S < 1, -(S - 1))", "unstable", 2.0),
        ("piecewise(3*(S - 1), S > 1, -(S - 1))", "unstable", 3.0),
        ("piecewise(-(S - 1), S >= 1, -2*(S - 1))", "stable", -1.0),
        ("piecewise(S - 1, S >= 1, 2*(S - 1))", "unstable", None),
        # The same surface, written twice.
        ("-max(S - 1, 0) + 2*max(1 - S, 0)", "stable", -1.0),
        ("-max(S - 1, 0) - 2*max(1 - S, 0)", "unstable", 2.0),
        ("piecewise(-(S - 1), S > 1, 0) + piecewise(2*(S - 1), 2*S < 2, 0)", "unstable", 2.0),
    ],
)
def test_both_sides_of_a_kink(law, verdict, slope, jacobian):
    result = root(f"species S = 1; S' = {law};", jacobian)
    assert result.concentrations == pytest.approx([1.0], rel=1e-12)
    assert result.root_stability == verdict
    if slope is not None:
        assert np.real(result.eigenvalues) == pytest.approx([slope], rel=1e-5)


@JACOBIANS
@pytest.mark.parametrize(
    ("law", "verdict"),
    [
        # S = 0 is at rest, and any S at all is made at rate 1.
        ("-> S; piecewise(1, S > 0, 0)", "unstable"),
        # Any S at all is used up again at rate 1. B sets the rest of the matrix.
        ("S -> ; piecewise(1, S > 0, 0)", "stable"),
    ],
)
def test_a_side_whose_rates_are_not_zero(law, verdict, jacobian):
    result = root(f"species S = 0, B = 2; J: {law}; B' = 2 - B;", jacobian)
    assert result.concentrations == pytest.approx([0.0, 2.0], abs=1e-12)
    assert result.root_stability == verdict


@JACOBIANS
@pytest.mark.parametrize(
    ("a_law", "b_law", "verdict"),
    [
        # Each pool can only grow, so each surface has one side to read.
        ("A -> ; piecewise(A, A > 0, 0)", "B -> ; piecewise(2*B, B > 0, 0)", "stable"),
        ("A -> ; piecewise(A, A > 0, 0)", "-> B; piecewise(2*B, B > 0, 0)", "unstable"),
        ("A -> ; piecewise(1, A > 0, 0)", "-> B; piecewise(2*B, B > 0, 0)", "unstable"),
        ("A -> ; piecewise(1, A > 0, 0)", "B -> ; piecewise(2*B, B > 0, 0)", "stable"),
    ],
)
def test_two_empty_pools(a_law, b_law, verdict, jacobian):
    result = root(f"species A = 0, B = 0; JA: {a_law}; JB: {b_law};", jacobian)
    assert result.concentrations == pytest.approx([0.0, 0.0], abs=1e-12)
    assert result.root_stability == verdict


@JACOBIANS
@pytest.mark.parametrize(
    ("model", "verdict", "slope"),
    [
        ("x = 0; x' = piecewise(-x, x > 0, 2*x);", "unstable", 2.0),
        ("x = 0; x' = piecewise(-x, x > 0, -2*x);", "stable", -1.0),
        # A leak, and a current that takes the voltage further down once it is below rest.
        ("V = 0; V' = -V - 3*max(-V, 0);", "unstable", 2.0),
        ("e = 0; u = 0; e' = piecewise(-e, e >= 0, e); u' = e - u;", "unstable", 1.0),
    ],
)
def test_a_variable_with_a_sign_has_both_sides_of_0(model, verdict, slope, jacobian):
    """Only a species that reactions move stays at 0 or above it. What a rate rule moves, such as a
    voltage or an error signal, can be below 0, where the root here repels it."""
    result = root(model, jacobian)
    assert result.root_stability == verdict
    assert np.real(result.eigenvalues[0]) == pytest.approx(slope, rel=1e-5)


@JACOBIANS
def test_a_rate_that_jumps_beside_the_root_and_not_across_it(jacobian):
    """Any S at all has B made at rate 1, for as long as S is above 0, which is for ever: a run
    from S = 1e-9 goes to B = 1. That is not what the matrix at the root says, on either branch."""
    text = "species S = {}, B = 0; S -> ; S; -> B; piecewise(1, S > 0, 0); B -> ; B;"
    assert root(text.format(0), jacobian).root_stability == "undetermined"
    model = bngsim.Model.from_antimony_string(text.format(1e-9))
    run = bngsim.Simulator(model, switches="held").run((0.0, 20.0), n_points=2, rtol=1e-9)
    assert run.species[-1, 1] == pytest.approx(1.0, rel=1e-6)


@JACOBIANS
@pytest.mark.parametrize(
    ("b_slope", "verdict"), [(-2, "stable"), (3, "undetermined")], ids=["agree", "differ"]
)
def test_two_surfaces_a_state_crosses(b_slope, verdict, jacobian):
    """Four corners: where their matrices do not agree, no verdict is made up."""
    result = root(
        "species A = 1, B = 1;"
        "A' = piecewise(-(A - 1), A > 1, -3*(A - 1));"
        f"B' = piecewise(-(B - 1), B > 1, {b_slope}*(B - 1));",
        jacobian,
    )
    assert result.root_stability == verdict


@pytest.mark.parametrize(("n", "verdict"), [(3, "stable"), (4, "undetermined")])
def test_more_surfaces_than_are_read(n, verdict):
    """Each S goes back to 1 from either side. Of more than 3 none is asked for."""
    pools = "".join(
        f"species S{i} = 1; S{i}' = piecewise(-(S{i} - 1), S{i} > 1, -2*(S{i} - 1));"
        for i in range(n)
    )
    assert root(pools).root_stability == verdict


def test_a_species_left_out_of_the_solve_is_on_no_side():
    """M is held at its threshold, and S decays whatever M would do."""
    result = root("species S = 0, M = 1; S' = 1 - S*piecewise(2, M > 1, 1); M' = 0*S;", mask=["S"])
    assert result.root_stability == "stable"
    assert np.real(result.eigenvalues) == pytest.approx([-1.0])


def test_the_verdict_is_what_a_run_does():
    """A run from beside each root leaves it, or comes back."""
    text = "species S = {}; J: -> S; piecewise(2*S/(1 + S), S > 0, 0); D: S -> ; S;"
    model = bngsim.Model.from_antimony_string(text.format(1e-6))
    run = bngsim.Simulator(model, switches="held").run((0.0, 60.0), n_points=2, rtol=1e-9)
    assert run.species[-1, 0] == pytest.approx(1.0, rel=1e-6)
    # The other root, S = 1, with slope 2/(1 + 1)**2 - 1 = -1/2.
    result = root(text.format(0.7))
    assert result.concentrations == pytest.approx([1.0])
    assert result.root_stability == "stable"
    assert np.real(result.eigenvalues) == pytest.approx([-0.5], rel=1e-6)
