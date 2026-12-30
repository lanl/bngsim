"""Switches far below where a run starts, with ``atol="tracking"`` (issues #213, #2060).

A tracked tolerance falls with the species, by up to twelve decades. How near its surface a state
is taken to be is measured with the same tolerance. The held engine measured it with the one the
run starts with, about 6e-5 for a species of 1000: a state at rest 1e-6 above its threshold was
refused as on it, and the guard of an epidemic in a dying population turned off with the epidemic
going on.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest


def _run(text: str, end: float, atol="tracking", **kw):
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), **kw)
    return sim.run((0, end), n_points=21, atol=atol)


@pytest.mark.parametrize("atol", ["tracking", bngsim.TrackingAtol(decades=8)])
@pytest.mark.parametrize("guard", ["N > 0", "N != 0"])
def test_an_epidemic_goes_on_in_a_population_that_dies_out(guard, atol):
    """The infected share is 0.9/(1 + 89*exp(-0.18*t)) however few are left."""
    r = _run(
        "species S = 890, I = 10, R = 100; N := S + I + R; b = 0.2; mu = 1;"
        f"S -> I; piecewise(b*S*I/N, {guard}, 0); S -> ; mu*S; I -> ; mu*I; R -> ; mu*R;",
        28,
        atol,
    )
    x = np.asarray(r.species)
    t = np.asarray(r.time)
    np.testing.assert_allclose(x.sum(axis=1), 1000 * np.exp(-t), rtol=1e-4)
    np.testing.assert_allclose(
        x[:, 1] / x.sum(axis=1), 0.9 / (1 + 89 * np.exp(-0.18 * t)), rtol=1e-4
    )


@pytest.mark.parametrize("kw", [{}, {"sensitivity_params": ["k"]}], ids=["plain", "columns"])
def test_a_state_at_rest_a_little_above_its_threshold(kw):
    r = _run(
        "species X = 1000, Y = 1; k = 1; X -> ; k*(X - 2e-6); -> Y; piecewise(1, X > 1e-6, 0);",
        40,
        **kw,
    )
    t = np.asarray(r.time)
    x = np.asarray(r.species)
    np.testing.assert_allclose(x[:, 0], 2e-6 + (1000 - 2e-6) * np.exp(-t), rtol=1e-4)
    np.testing.assert_allclose(x[:, 1], 1 + t, rtol=1e-6)


def test_a_rate_that_halves_at_a_low_threshold():
    r = _run("species X = 1000; X -> ; X*piecewise(1, X > 1e-6, 0.5);", 40)
    t = np.asarray(r.time)
    at = np.log(1e9)
    exact = np.where(t < at, 1000 * np.exp(-t), 1e-6 * np.exp(-(t - at) / 2))
    np.testing.assert_allclose(np.asarray(r.species)[:, 0], exact, rtol=1e-4)
