"""method="rm" reads species and components by BioNetGen's identity.

Three RuleMonkey 3.14.2 fixes, each checked against BNG2.pl's network:

- A fixed (``$``) species is held at its count when its copies hold equivalent
  components' states in another order. And a molecule whose bond joins two of
  its own components is not a copy of a fixed species with no bonds.
  RuleMonkey 3.14.1 missed the ``(s~1,s~0)`` copies of ``$C(s~0,s~1)`` and
  topped it up to 116.8 by t = 10. It took ``A(a!1,b!1)`` for a copy of
  ``$A(a,b)`` and let it fall to 68.5. The network holds both at 100.
  ``tests/data/nfsim/rm_fixed_species_identity.bngl``; NFsim holds both too.
- A pattern naming component ``s1`` no longer also matches the type's ``s``.
  RuleMonkey 3.14.1 read ``Molecules C(s1~1)`` as 150 at t = 0 where
  BioNetGen reads 50, and its rules on ``s1`` turned ``s`` over too.
  ``tests/data/nfsim/rm_component_name_digits.bngl``.
- Equivalent components share one state list when BNG2.pl infers the molecule
  type, in a model with no ``molecule types`` block. BNG2.pl can list their
  states apart; RuleMonkey 3.14.1 then read the seed's states as other states,
  and ``C(s~0,s~1)`` read 0 at t = 0 where BioNetGen reads 100.
  ``tests/data/nfsim/rm_inferred_state_lists.bngl``.

Oracles: the network holds each fixed species, and ``s`` in the second model,
at its count at every time, so those are checked exactly at every sample of
every seed; a seed's count at t = 0 is checked exactly too. The other species
are checked at the end against the network's ODE, within five standard errors
of the mean over the seeds.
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

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
FIXED = DATA / "rm_fixed_species_identity"
DIGITS = DATA / "rm_component_name_digits"
INFERRED = DATA / "rm_inferred_state_lists"

T_END, N_POINTS = 20.0, 11
SEEDS = range(1, 41)
NF_SEEDS = range(1, 11)


def _ode_at_end(base: Path) -> dict[str, float]:
    r = bngsim.Simulator(bngsim.Model.from_net(f"{base}.net"), method="ode").run(
        t_span=(0, T_END), n_points=2, rtol=1e-10, atol=1e-10
    )
    return {name: float(r.observables[name][-1]) for name in r.observable_names}


def _runs(base: Path, method: str, seeds: range) -> dict[str, list[list[float]]]:
    """Each observable's samples on each seed. A fresh Model per run: a Model
    keeps the state a run leaves it in."""
    runs: dict[str, list[list[float]]] = {}
    for seed in seeds:
        sim = bngsim.Simulator(
            bngsim.Model.from_net(f"{base}.net"), method=method, xml_path=f"{base}.xml"
        )
        r = sim.run(t_span=(0, T_END), n_points=N_POINTS, seed=seed)
        for name in r.observable_names:
            runs.setdefault(name, []).append([float(v) for v in r.observables[name]])
    return runs


@pytest.fixture(scope="module")
def fixed_runs() -> dict[str, list[list[float]]]:
    return _runs(FIXED, "rm", SEEDS)


@pytest.fixture(scope="module")
def digits_runs() -> dict[str, list[list[float]]]:
    return _runs(DIGITS, "rm", SEEDS)


@pytest.fixture(scope="module")
def inferred_runs() -> dict[str, list[list[float]]]:
    return _runs(INFERRED, "rm", SEEDS)


def _assert_mean_matches_ode(runs: dict[str, list[list[float]]], ode: dict[str, float], name: str):
    ends = [series[-1] for series in runs[name]]
    mean = statistics.fmean(ends)
    se = statistics.stdev(ends) / math.sqrt(len(ends))
    assert abs(mean - ode[name]) <= 5 * se, (
        f"{name}: mean {mean:.3f}, ODE {ode[name]:.4f}, SE {se:.3f}"
    )


def _assert_held(runs: dict[str, list[list[float]]], name: str, seeds: range):
    for seed, series in zip(seeds, runs[name], strict=True):
        assert series == [100.0] * N_POINTS, f"{name}, seed {seed}: {series}"


def test_the_network_holds_each_fixed_species():
    """The reference: BNG2.pl's network holds C01 and A0 at 100."""
    ode = _ode_at_end(FIXED)
    assert ode["C01"] == pytest.approx(100.0, abs=1e-8)
    assert ode["A0"] == pytest.approx(100.0, abs=1e-8)


@pytest.mark.parametrize("name", ["C01", "A0"])
def test_a_fixed_species_is_held_at_every_sample(fixed_runs, name):
    """Rules make molecules that hold C01's equivalent components' states as
    (s~1,s~0), which are copies of C01, and molecules of A whose a and b are
    bonded to each other, which are not copies of A0. Each is held at exactly
    100."""
    _assert_held(fixed_runs, name, SEEDS)


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
@pytest.mark.parametrize("name", ["C01", "A0"])
def test_nfsim_holds_the_same_fixed_species(name):
    """The user guide says both engines identify these copies as BioNetGen
    does."""
    _assert_held(_runs(FIXED, "nf", NF_SEEDS), name, NF_SEEDS)


@pytest.mark.parametrize("name", ["C11", "A1"])
def test_what_a_fixed_species_feeds_follows_the_network(fixed_runs, name):
    """C11 is fed by C01 at kf and returns at 2*kr (the network's symmetry
    factor); A1 is fed by A0. Their means at t = 20 match the ODE."""
    _assert_mean_matches_ode(fixed_runs, _ode_at_end(FIXED), name)


def test_s1_is_read_apart_from_s(digits_runs):
    """S1on is 50 at t = 0, as the seed writes it, and no rule turns s over:
    Son stays at exactly 100."""
    for seed, (s1on, son) in enumerate(
        zip(digits_runs["S1on"], digits_runs["Son"], strict=True), start=1
    ):
        assert s1on[0] == 50.0, f"seed {seed}: S1on starts at {s1on[0]}"
        assert son == [100.0] * N_POINTS, f"seed {seed}: Son {son}"


def test_the_rules_on_s1_follow_the_network(digits_runs):
    _assert_mean_matches_ode(digits_runs, _ode_at_end(DIGITS), "S1on")


def test_an_inferred_type_reads_the_seed_as_written(inferred_runs):
    """BNG2.pl lists the two s components' states as 0 1 and 1. The seed
    C(s~1,s~0) is C01, so C01 is 100 and C11 is 0 at t = 0."""
    for seed, (c01, c11) in enumerate(
        zip(inferred_runs["C01"], inferred_runs["C11"], strict=True), start=1
    ):
        assert (c01[0], c11[0]) == (100.0, 0.0), f"seed {seed}: C01 {c01[0]}, C11 {c11[0]}"


@pytest.mark.parametrize("name", ["C01", "C11"])
def test_an_inferred_type_follows_the_network(inferred_runs, name):
    _assert_mean_matches_ode(inferred_runs, _ode_at_end(INFERRED), name)
