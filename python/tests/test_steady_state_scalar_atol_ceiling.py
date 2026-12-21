"""steady_state() reads a scalar atol as run() does: a ceiling per species.

Under ``criterion="scaled"`` a scalar ``atol`` (the call's, the one
:meth:`Simulator.set_tolerances` gave, or the default) is a ceiling: each
species is marched at the smaller of it and ``rtol`` of its own scale at the
start. Taken as given, a scalar coarser than the model held no species' error:
BIOMD0000000609, every species under 1.4e-13, asked at its SED-ML file's
``rtol=1e-6`` and ``atol=1e-9``, stopped on a root of ``f`` with species below
zero and its adduct accumulator at 3.9e-9, and ``method="newton"`` ended at
-3.6e3. :class:`bngsim.ExactAtol` still holds every species to the number, and
``criterion="residual"`` (BNG2.pl's test) still takes a scalar as given.

The models are the reductions of BIOMD0000000609 in
``test_steady_state_run_test_start_scale.py``. The oracles: the closed-form
steady state (``S = bS/dS``, ``P = 0``, and for the full model ``G = bG/dG``,
``N = 0``) and a mass bound on the accumulator. In ``SPA_NET``,
``P' = -(kG + kA)·P - kS·P·S <= 0`` while ``P, S >= 0``, so
``A(inf) = kA·∫P dt <= kA·P0/(kG + kA)``; in ``APAP_NET``,
``P + N + A`` never grows, so ``A <= P0``. A march at the coarse scalar put
the accumulator at 1.5e-8 and 3.9e-9, five orders past either bound.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_steady_state_run_test_start_scale import APAP_NET, SPA_NET  # noqa: E402

RTOL, ATOL, HORIZON = 1e-6, 1e-9, 1e6
P0 = 1.32e-13
SCALE = 1.4e-13  # the models' largest species, at the start

# The closed form of each species that has one, and the bound on the
# accumulator, per unit of P's start.
SPA = {
    "text": SPA_NET,
    "root": {"S()": 2.65e-14 / 2.0, "P()": 0.0},
    "a_share": 0.5 / (2.99 + 0.5),
}
APAP = {
    "text": APAP_NET,
    "root": {"S()": 2.65e-14 / 2.0, "G()": 1.374e-14 / 2.0, "N()": 0.0, "P()": 0.0},
    "a_share": 1.0,
}
MODELS = {"spa": SPA, "apap": APAP}


def _model(tmp_path: Path, name: str) -> bngsim.Model:
    p = tmp_path / f"{name}.net"
    p.write_text(MODELS[name]["text"])
    return bngsim.Model.from_net(str(p))


def _solve(model: bngsim.Model, method: str, how: str, **kw):
    sink = np.asarray(model.is_pure_sink(), dtype=bool)
    sim = bngsim.Simulator(model, method="ode")
    if how == "set_tolerances":
        sim.set_tolerances(rtol=RTOL, atol=ATOL)
    else:
        kw["atol"] = ATOL
    return sim.steady_state(method=method, rtol=RTOL, max_time=HORIZON, mask=~sink, **kw)


def _assert_at_the_steady_state(name: str, ss, p0: float = P0) -> None:
    """Converged, at the closed form to ``rtol`` of the model's scale, and
    the accumulator within its mass bound."""
    assert ss.converged, (ss.concentrations, ss.continued_run_distance)
    at = dict(zip(ss.species_names, np.asarray(ss.concentrations, dtype=float), strict=True))
    for species, value in MODELS[name]["root"].items():
        assert abs(at[species] - value) <= RTOL * (abs(value) + SCALE), (species, at[species])
    bound = MODELS[name]["a_share"] * p0
    assert -RTOL * SCALE <= at["A()"] <= bound * (1.0 + RTOL), (at["A()"], bound)


@pytest.mark.parametrize("how", ["call", "set_tolerances"])
@pytest.mark.parametrize("method", ["integration", "newton"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_coarse_scalar_finds_the_steady_state(tmp_path, name, method, how):
    """At ``atol=1e-9``, coarser than every species, the solve reaches the
    steady state by either method, the scalar given to the call or to
    set_tolerances. Before, spa by integration came back converged with A at
    1.5e-8 (a hundred thousand times its bound), and by Newton on a root
    with S at -1.54e-14; apap by integration converged on S at -1.46e-14."""
    ss = _solve(_model(tmp_path, name), method, how)
    _assert_at_the_steady_state(name, ss)


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_the_default_scalar_given_is_the_default(tmp_path, method):
    """The default is the scalar ``1e-8`` read as a ceiling, so passing
    ``atol=1e-8`` is the same solve, to the bit."""
    model = _model(tmp_path, "apap")
    sink = np.asarray(model.is_pure_sink(), dtype=bool)
    sim = bngsim.Simulator(model, method="ode")
    solves = [
        sim.steady_state(method=method, rtol=RTOL, max_time=HORIZON, mask=~sink, **kw)
        for kw in ({}, {"atol": 1e-8})
    ]
    assert solves[0].converged
    assert np.array_equal(solves[0].concentrations, solves[1].concentrations)
    assert solves[0].n_steps == solves[1].n_steps


@pytest.mark.parametrize("criterion", ["scaled", "residual"])
def test_exact_atol_and_residual_take_the_scalar_as_given(tmp_path, criterion):
    """An ExactAtol holds every species to the number itself, and under
    ``criterion="residual"`` a plain scalar is held so too: there the two
    are one solve, to the bit. Under ``"scaled"`` they are not, since the
    scalar is a ceiling there and the march holds these species far tighter
    than 1e-9."""
    model = _model(tmp_path, "spa")
    sim = bngsim.Simulator(model, method="ode")
    solves = [
        sim.steady_state(rtol=RTOL, atol=atol, max_time=HORIZON, criterion=criterion)
        for atol in (ATOL, bngsim.ExactAtol(ATOL))
    ]
    same = np.array_equal(solves[0].concentrations, solves[1].concentrations) and (
        solves[0].n_steps == solves[1].n_steps
    )
    assert same == (criterion == "residual")


def test_each_batch_entry_reads_the_ceiling_from_its_own_start(tmp_path):
    """A batch entry started a million times larger than the model takes the
    scalar's ceiling from its own start: it is steady_state()'s solve from
    that start, to the bit, and at its steady state with A within its own
    bound. The entry at the model's start is steady_state()'s solve from it."""
    model = _model(tmp_path, "spa")
    sink = np.asarray(model.is_pure_sink(), dtype=bool)
    names = list(model.species_names)
    base = np.asarray(model.get_state(), dtype=float)
    large = base.copy()
    large[names.index("P()")] = P0 * 1e6
    sim = bngsim.Simulator(model, method="ode")
    batch = sim.steady_state_batch(
        params=[{}, {}],
        states=[base, large],
        rtol=RTOL,
        atol=ATOL,
        max_time=HORIZON,
        mask=~sink,
    )
    for start, entry, p0 in zip((base, large), batch, (P0, P0 * 1e6), strict=True):
        single_model = _model(tmp_path, "spa")
        single_model.set_state(start)
        single = bngsim.Simulator(single_model, method="ode").steady_state(
            rtol=RTOL, atol=ATOL, max_time=HORIZON, mask=~sink
        )
        assert np.array_equal(entry.concentrations, single.concentrations)
        assert entry.n_steps == single.n_steps
        at = dict(zip(names, np.asarray(entry.concentrations, dtype=float), strict=True))
        assert entry.converged
        assert abs(at["S()"] - 2.65e-14 / 2.0) <= RTOL * (2.65e-14 / 2.0 + p0)
        assert at["A()"] <= SPA["a_share"] * p0 * (1.0 + RTOL)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
@pytest.mark.parametrize("criterion", ["scaled", "residual"])
@pytest.mark.parametrize("where", ["steady_state", "steady_state_batch", "set_tolerances"])
def test_a_scalar_atol_that_is_no_tolerance_is_refused(tmp_path, where, criterion, value):
    """A scalar that is not finite and >= 0 is refused by name, as an
    ExactAtol's value is. A NaN came back from ``criterion="residual"`` as
    a plain ``converged=False``, and from ``"scaled"`` as the core's error
    about a per-species vector the caller never passed."""
    sim = bngsim.Simulator(_model(tmp_path, "spa"), method="ode")
    with pytest.raises(bngsim.UsageError, match=rf"{where}\(atol=\.\.\.\): atol must be finite"):
        if where == "set_tolerances":
            sim.set_tolerances(atol=value)
        elif where == "steady_state":
            sim.steady_state(atol=value, criterion=criterion)
        else:
            sim.steady_state_batch(params=[{}], atol=value, criterion=criterion)
