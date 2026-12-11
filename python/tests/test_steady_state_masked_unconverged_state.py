"""An unconverged masked solve returns where the march got to (issue #2042).

Under the default criterion a march remembers the last state the kept species
passed the residual test at, and one that stops unconverged at a state the test
refuses returns that remembered state (issue #1001: a species at 2e12 whose
rate is rounding, 0 at one step and 2.6e-6 at the next). With a mask, the kept
species can pass where they are at rest only for now: a masked species they
read (an input, #2040) is still moving. With 0 -> M, M -> 0, M -> M + X,
X -> 0 and only X kept, X' = M passed in the first steps, and an unconverged
solve returned a state from those steps at every max_time short of
convergence: at max_time = 1, M = 1.9e-10 and X = 3.7e-20 after 48 steps,
where the model is at M = 0.632, X = 0.310; at max_time = 3, M = 2.5e-10 and
X = 6.5e-20 after 80. The state passed is now returned only where the
criterion takes it, where the march ended on a failed step or a state that is
no number, or where the inputs are at rest there too; otherwise the solve
returns where it stopped, as the "newton" route did on the models below.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

NET = """\
begin parameters
    1 k0 1.0
    2 k1 1.0
    3 ks 1.0
    4 kd 0.5
end parameters
begin species
    1 M() 0
    2 X() 0
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 1 1,2 ks
    4 2 0 kd
end reactions
"""


def _exact(t: float) -> tuple[float, float]:
    """M and X at t: M = 1 - exp(-t), X = 2 + 2 exp(-t) - 4 exp(-t/2)."""
    return 1 - math.exp(-t), 2 + 2 * math.exp(-t) - 4 * math.exp(-t / 2)


@pytest.fixture
def net(tmp_path):
    path = tmp_path / "m.net"
    path.write_text(NET, encoding="utf-8")
    return str(path)


def _solve(net, **kwargs):
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode")
    return sim.steady_state(**kwargs)


@pytest.mark.parametrize("max_time", [1.0, 3.0, 10.0])
def test_an_unconverged_masked_march_returns_the_state_it_reached(net, max_time):
    """The issue's rows: the state at max_time, unconverged, as the same solve
    with no mask returns it, and as the closed form has it."""
    masked = _solve(net, method="integration", max_time=max_time, mask=[False, True])
    unmasked = _solve(net, method="integration", max_time=max_time)
    assert not masked.converged and not unmasked.converged
    np.testing.assert_allclose(masked.concentrations, unmasked.concentrations, rtol=1e-6)
    np.testing.assert_allclose(masked.concentrations, _exact(max_time), rtol=1e-5)


@pytest.mark.parametrize("by_name", [False, True])
def test_the_mask_by_name_is_the_same_solve(net, by_name):
    """The mask's two spellings (issue #74) reach the same march."""
    mask = ["X()"] if by_name else [False, True]
    ss = _solve(net, method="integration", max_time=3.0, mask=mask)
    assert not ss.converged
    np.testing.assert_allclose(ss.concentrations, _exact(3.0), rtol=1e-5)


def test_the_converged_solve_is_unchanged(net):
    """The control: given time to converge, the masked solve converges at the
    steady state, M = 1 and X = 2, as it did."""
    ss = _solve(net, method="integration", max_time=100.0, mask=[False, True])
    assert ss.converged
    np.testing.assert_allclose(ss.concentrations, [1.0, 2.0], rtol=1e-5)


def test_a_mask_that_keeps_the_input_is_unchanged(net):
    """The control the other way: M kept and X masked. M reads no masked
    species, so it has no inputs, and the march remembers what it did: the
    state at max_time, M passed nowhere short of it."""
    ss = _solve(net, method="integration", max_time=3.0, mask=[True, False])
    assert not ss.converged
    np.testing.assert_allclose(ss.concentrations, _exact(3.0), rtol=1e-5)


def _masked(path, method, max_time, keep):
    model = bngsim.Model.from_sbml(str(path))
    mask = [i == keep % model.n_species for i in range(model.n_species)]
    sim = bngsim.Simulator(model, method="ode")
    return sim.steady_state(method=method, max_time=max_time, mask=mask)


@pytest.mark.parametrize(
    ("name", "max_time"),
    [
        ("MODEL1812040006.xml", 10.0),
        ("MODEL1812040006.xml", 1000.0),
        ("MODEL2003040001.xml", 10.0),
    ],
)
def test_integration_returns_the_state_the_newton_route_does(data_dir, name, max_time):
    """On models from BioModels, with the last species kept: the march under
    "integration" stopped unconverged and returned a state its kept species
    had passed at early on (residual 2.2e-10, 7.7e-10 and 8.9e-10), where the
    "newton" route returned the state it reached
    (residual 26.6, 81.8 and 66.2). The two now agree."""
    path = data_dir / name
    by_march = _masked(path, "integration", max_time, keep=-1)
    by_newton = _masked(path, "newton", max_time, keep=-1)
    assert not by_march.converged and not by_newton.converged
    # The state reached, not one under tol that passed early on.
    assert by_march.residual > 1.0
    np.testing.assert_allclose(by_march.concentrations, by_newton.concentrations, rtol=1e-9)


def test_a_passed_state_the_criterion_takes_is_converged(data_dir):
    """The other way: where the state passed is one the criterion takes,
    asked first where the march stops, the masked solve still returns it
    converged (Mahasa2016, the last species kept, max_time = 1000)."""
    ss = _masked(data_dir / "MODEL2003040001.xml", "integration", 1000.0, keep=-1)
    assert ss.converged
    assert ss.residual < 1e-9


def test_the_newton_route_gives_the_march_its_verdict(data_dir):
    """The same solve under "newton" ends on the same march, and came back
    unconverged where "integration" converged (issue #2132): at max_time =
    1000 at a residual of 8.3e-8 for 6.6e-10, and at each of the other three
    settings here. Since the changes to the polish for issue #2198 the two
    routes give one verdict at all four.

    The march on this model is a knife edge (at max_time = 999 or 2000 both
    routes stop unconverged), so what is held is that the verdicts are the
    same, and that the settings have not all moved off the converged side,
    where the test would hold nothing. The kept species agreed before, to
    1e-14 of it, and still must. The masked species are held to nothing and
    differ; so does the residual, which moves 5.5e-9 for one double of the
    kept species."""
    path = data_dir / "MODEL2003040001.xml"
    model = bngsim.Model.from_sbml(str(path))
    mask = [i == model.n_species - 1 for i in range(model.n_species)]
    converged = []
    for kwargs in (
        {"max_time": 1000.0},
        {"max_time": 1000.0000001},
        {"max_time": 1100.0},
        {"max_time": 1000.0, "rtol": 1.001e-8},
    ):
        by = {}
        for method in ("integration", "newton"):
            sim = bngsim.Simulator(bngsim.Model.from_sbml(str(path)), method="ode")
            by[method] = sim.steady_state(method=method, mask=mask, **kwargs)
        assert by["newton"].converged == by["integration"].converged, kwargs
        assert by["newton"].concentrations[-1] == pytest.approx(
            by["integration"].concentrations[-1], rel=1e-12, abs=0.0
        ), kwargs
        converged.append(by["integration"].converged)
    assert any(converged)


def test_a_passed_state_whose_inputs_rest_is_returned_as_before(data_dir):
    """Where the masked species the kept ones read are at rest too at the
    state passed, by the Newton step, a march that stops unconverged returns
    that state, as with no mask (issue #1001). Karagiannis2004 with every
    species but its pure sinks kept stops at max_time = 1000 at a residual of
    3.9e-9; the state passed, under tol by the residual test it passed, is
    returned."""
    path = data_dir / "MODEL0911270007.xml"
    model = bngsim.Model.from_sbml(str(path))
    mask = ~np.asarray(model.is_pure_sink(), dtype=bool)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        method="integration", max_time=1000.0, mask=[bool(v) for v in mask]
    )
    assert not ss.converged
    assert ss.residual < 1e-9
