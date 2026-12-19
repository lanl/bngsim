"""RuleMonkey counts an unchanged reactant beside a local function once per complex.

The rules of ``tests/data/nfsim/local_function_context_reactant.bngl`` are the
ones ``method="nf"`` refused before NFsim v2.0.2 (issue #1955): a rate that is a
local function read on the substrate, beside a catalyst the rule does not change
whose complex holds two or three matches of its pattern. NFsim ran them at 2k
and 3k. RuleMonkey runs each as BNG2.pl's network does, X0 exp(-0.5) = 2426.1 of
4000 substrates left at t = 2000; the bands are 5 standard errors over three
seeds (89).

This is the engine's counting on these five rules, not a promise for every rule
of the kind: RuleMonkey refuses a function rate on three reactants.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)

BASE = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "data"
    / "nfsim"
    / "local_function_context_reactant"
)
X0, RATE, T_END = 4000.0, 2.5e-4, 2000.0
SEEDS = (1, 2, 3)
SURVIVE = math.exp(-RATE * T_END)
BAND = 5 * math.sqrt(X0 * SURVIVE * (1 - SURVIVE) / len(SEEDS))
POOLS = ["DorSub", "DorRing", "PlusDor", "HetTwice", "HetPart"]


def test_rulemonkey_runs_the_rules_nfsim_once_refused_as_the_network_does():
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        sim = bngsim.Simulator(
            bngsim.Model.from_net(f"{BASE}.net"), method="rm", xml_path=f"{BASE}.xml"
        )
        r = sim.run(t_span=(0, T_END), n_points=2, seed=seed)
        for pool in POOLS:
            runs.setdefault(pool, []).append(float(r.observables[pool][-1]))
    for pool in POOLS:
        assert statistics.fmean(runs[pool]) == pytest.approx(X0 * SURVIVE, abs=BAND), pool


def test_rulemonkey_draws_each_kind_at_its_own_rate():
    """``local_function_context_reactant_varying.bngl``: a local function that
    differs between substrates, beside a catalyst whose complex holds two or
    three matches. The network keeps N exp(-k E0 w t) of each kind of
    substrate; the bands are 5 standard errors over three seeds."""
    base = BASE.with_name("local_function_context_reactant_varying")
    r = bngsim.Simulator(bngsim.Model.from_net(f"{base}.net"), method="ode").run(
        t_span=(0, T_END), n_points=2, rtol=1e-10, atol=1e-10
    )
    expected = {name: float(r.observables[name][-1]) for name in r.observable_names}
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        sim = bngsim.Simulator(
            bngsim.Model.from_net(f"{base}.net"), method="rm", xml_path=f"{base}.xml"
        )
        r = sim.run(t_span=(0, T_END), n_points=2, seed=seed)
        for name in r.observable_names:
            runs.setdefault(name, []).append(float(r.observables[name][-1]))
    for pool in ["Dimer", "Ring", "EFE", "Whole", "Mono"]:
        for kind, n0 in {"a": 2000.0, "b": 1200.0, "c": 800.0}.items():
            name = f"{pool}_{kind}"
            survive = expected[name] / n0
            band = 5 * math.sqrt(n0 * survive * (1 - survive) / len(SEEDS))
            assert statistics.fmean(runs[name]) == pytest.approx(expected[name], abs=band), name
