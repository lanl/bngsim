"""NFsim (method='nf') runs Arrhenius (energy) rules at BioNetGen's rates.

bngsim refused every Arrhenius rule on NFsim until the vendored NFsim carried
upstream's v2.0.2 fix for RuleWorld/nfsim#183. On 1c45c85 NFsim misread rule and
energy-pattern contexts: 13 of the 24 models in tests/data/nfsim/arrhenius
disagreed with their networks under SSA, and a set_param of phi, Ea0 or an
energy after initialize() changed no rate.

The oracle is network SSA on the .net BioNetGen generated beside each XML. Each
model's mean observables over NFsim runs must agree with the network's at five
sample times, and a parameter written mid-run must agree with the network given
the same write.

Checking v2.0.2 against those networks and 19 probe models found three faults,
and a review's 60 more probes four more, each now a carry, and each with a
model here:

* strong_coop: a reactant tree kept its total as a running sum, so after the
  cooperative B (factor e^30) had bound, the 100 lone B (factor 1) were lost in
  the rounding and never bound; at G_coop = -50 or -70 the process crashed
  (bngsim/carry-reactant-tree-resum).
* refused/unjoined_pattern*: an energy pattern whose molecules are joined only
  by '.', such as B().C(), was left out of a binding rule's energy change,
  with no error (z = 44). NFsim now refuses it at load
  (bngsim/carry-refuse-unjoined-energy-pattern).
* group_two_coop: the compact partner-pool coefficient sums drifted, putting up
  to 54% into the total propensity for a few steps
  (bngsim/carry-compact-coefficient-resum). No observable here moves without
  that carry; the model is a control for the grouped sparse selector, which no
  other model reaches.
* state_center_bound: a state-change rule on a bound site counted a pattern
  that needs the site free (z = 115); the expansion now keeps that condition
  (bngsim/carry-state-change-unbound-condition).
* refused/homodimer_context, homodimer_twin_site*, neighbor_state_unbound,
  spectator_state_unbound, twin_site_free, twin_site_wildcard: four shapes the
  expansion counted wrong with no error (z = 52 to 125). NFsim now refuses
  each at load with its reason (bngsim/carry-refuse-miscounted-energy-shapes);
  neighbor_state_any_bond and spectator_state_any_bond write that shape as
  y~P!?, which still runs. state_only_site writes it on sites no rule binds,
  where "free" always holds; NFsim drops it there and runs the model.
"""

from __future__ import annotations

import functools
import math
import os
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError

ARR = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim" / "arrhenius"

T = [0.1, 0.3, 1.0, 3.0, 10.0]
# Under ASan + UBSan (sanitizers.yml preloads libasan) NFsim runs many times
# slower, and at full size this file alone ran that job's shard past its 80
# minutes. A memory checker catches a bad access in 25 runs as in 100, so the
# file draws a quarter of the samples there; the z-test stays valid, with less
# power, and python-tests.yml runs every comparison at full size.
_UNDER_ASAN = "libasan" in os.environ.get("LD_PRELOAD", "")
N_NF, N_SSA = (25, 100) if _UNDER_ASAN else (100, 400)
Z_MAX = 4.5

# Every model that runs: the folder, its misread/ cases, and the probes added
# with the lift. NFsim refuses two misread/ cases at load: chain2ctx has an
# energy pattern two bonds from the reaction center, and samename writes the
# site the rule unbinds twice (see _MISCOUNTED). arrhenius_full_values turns on
# more digits of its parameters than the XML's eight, which are all NFsim reads:
# it holds 256 of AB there, and the network 151.
MODELS = sorted(
    p.relative_to(ARR).with_suffix("").as_posix()
    for p in [*ARR.glob("*.xml"), *ARR.glob("misread/*.xml")]
    if p.stem not in ("chain2ctx", "samename", "arrhenius_full_values")
)


def _nf(
    xml: Path, n: int, times: list[float], *, bscb: bool = True, write: tuple | None = None
) -> dict[str, np.ndarray]:
    """observable -> replicates x times, an NfsimSession per replicate. *write*
    is (name, value, t): a set_param at time t."""
    out: dict[str, list] = {}
    for seed in range(1, n + 1):
        with bngsim.NfsimSession(str(xml), block_same_complex_binding=bscb) as s:
            s.initialize(seed=seed)
            if write is not None:
                name, value, t_w = write
                if t_w > 0:
                    s.step_to(t_w)
                s.set_param(name, value)
            rows = []
            for t in times:
                s.step_to(t)
                rows.append(s.get_observable_values())
            names = s.get_observable_names()
        for k, col in zip(names, np.asarray(rows, dtype=float).T, strict=True):
            out.setdefault(k, []).append(col)
    return {k: np.asarray(v) for k, v in out.items()}


def _ssa(net: Path, n: int, times: list[float], *, write: tuple | None = None) -> dict:
    out: dict[str, list] = {}
    for seed in range(1, n + 1):
        m = bngsim.Model.from_net(str(net))
        if write is None:
            r = bngsim.Simulator(m, method="ssa").run(sample_times=[0.0, *times], seed=seed)
        else:
            name, value, t_w = write
            if t_w > 0:
                bngsim.Simulator(m, method="ssa").run(t_span=(0, t_w), n_points=2, seed=seed)
            m.set_param(name, value)
            r = bngsim.Simulator(m, method="ssa").run(sample_times=[t_w, *times], seed=seed + 7919)
        for k in r.observable_names:
            out.setdefault(k, []).append(np.asarray(r.observables[k], dtype=float)[1:])
    return {k: np.asarray(v) for k, v in out.items()}


@functools.cache
def _ssa_cached(name: str) -> dict:
    return _ssa(ARR / f"{name}.net", N_SSA, T)


def _assert_same_mean(nf: dict, ssa: dict, label: str) -> None:
    """Two-sample z-test per observable and time; both exactly equal where
    neither varies."""
    assert set(nf) == set(ssa), label
    for k in nf:
        a, b = nf[k], ssa[k]
        se = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
        diff = a.mean(axis=0) - b.mean(axis=0)
        fixed = se == 0
        assert np.all(diff[fixed] == 0), f"{label} {k}: {diff}"
        z = diff[~fixed] / se[~fixed]
        assert np.all(np.abs(z) < Z_MAX), f"{label} {k}: z = {np.round(z, 1)}"


@pytest.mark.parametrize("name", MODELS)
def test_nfsim_agrees_with_the_network(name: str) -> None:
    """Each model's NFsim means agree with network SSA at every sample time.
    On main bngsim refuses the model."""
    nf = _nf(ARR / f"{name}.xml", N_NF, T)
    _assert_same_mean(nf, _ssa_cached(name), name)


@pytest.mark.parametrize(
    "name",
    ["arrhenius_coop", "bivalent_pair", "misread/two_leaves", "state_pattern", "strong_coop"],
)
def test_nfsim_agrees_with_the_network_without_complex_bookkeeping(name: str) -> None:
    """As above with block_same_complex_binding=False, on a compact, an
    equivalent-site, a two-context, a state-pattern and the strong-cooperativity
    model."""
    nf = _nf(ARR / f"{name}.xml", N_NF, T, bscb=False)
    _assert_same_mean(nf, _ssa_cached(name), name)


def test_an_energy_pattern_two_bonds_from_the_center_is_refused_at_load() -> None:
    with (
        bngsim.NfsimSession(str(ARR / "misread" / "chain2ctx.xml")) as s,
        pytest.raises(SimulationError, match=r"multi-hop"),
    ):
        s.initialize(seed=1)


# Bound to C with or without A: (100 - x)(500 - x) = x at equilibrium, every
# rate 1 (Ea0 = 0, G_BC = 0); x = 99.75.
_LONE_BOUND = (601 - math.sqrt(601**2 - 4 * 50_000)) / 2


@pytest.mark.parametrize("g_coop", [-60.0, -70.0, -100.0])
def test_a_strong_cooperativity_leaves_the_lone_partners_their_rate(
    tmp_path: Path, g_coop: float
) -> None:
    """In strong_coop, the 1000 B bound to A bind C first, factor e^(-g_coop/2),
    and then the 100 lone B bind the 500 C left, to x = 99.75 of them. Without
    the tree's resum NFsim held BC at exactly 1000 (G_coop = -60, -100) or
    crashed (-70). G_coop = -50 crashed too, but not in 10 seeds, so it is not
    a case here."""
    xml = ARR / "strong_coop.xml"
    text = xml.read_text()
    pattern = r'<Parameter id="G_coop" type="Constant" value="[^"]*" expr="[^"]*"/>'
    assert len(re.findall(pattern, text)) == 1, "the fixture's G_coop is not as this test reads it"
    line = f'<Parameter id="G_coop" type="Constant" value="{g_coop:g}" expr="{g_coop:g}"/>'
    written = tmp_path / "strong_coop.xml"
    written.write_text(re.sub(pattern, line, text))
    nf = _nf(written, 10, [10.0])
    assert nf["ABC"].mean() == 1000
    assert nf["BC"].mean() == pytest.approx(1000 + _LONE_BOUND, abs=1.0)
    assert nf["FreeC"].mean() == pytest.approx(500 - _LONE_BOUND, abs=1.0)


_UNJOINED = (
    r"Energy rule expansion cannot represent energy pattern 'EP\d+' "
    r"\(molecules not all joined by bonds"
)


@pytest.mark.parametrize("name", ["unjoined_pattern", "unjoined_pattern_compact"])
def test_an_energy_pattern_joined_only_by_a_dot_is_refused(name: str) -> None:
    """B().C() (or A().C()) beside a binding rule: the session and the
    simulator refuse it when the run starts, naming the pattern. The first
    model's rules take the materialized expansion, the second's the compact
    one."""
    xml = ARR / "refused" / f"{name}.xml"
    with (
        bngsim.NfsimSession(str(xml)) as s,
        pytest.raises(SimulationError, match=_UNJOINED),
    ):
        s.initialize(seed=1)
    m = bngsim.Model.from_net(str(xml.with_suffix(".net")))
    with pytest.raises(SimulationError, match=_UNJOINED):
        bngsim.Simulator(m, method="nf", xml_path=str(xml)).run(t_span=(0, 1), n_points=2, seed=1)


# Each shape the expansion counted wrong, the message NFsim refuses it with.
_MISCOUNTED = [
    (
        "refused/homodimer_context",
        r"Arrhenius rule '_R1' joins or separates two molecules of type A at site a, and its "
        r"energy patterns give the binding a context",
    ),
    (
        "refused/homodimer_twin_site",
        r"Arrhenius rule _R1_sym1 joins or separates two molecules of type A at site a, which A "
        r"has more than once",
    ),
    (
        "refused/homodimer_twin_site_one_written",
        r"Arrhenius rule _R1_sym1 joins or separates two molecules of type A at site a, which A "
        r"has more than once",
    ),
    (
        "refused/neighbor_state_unbound",
        r"energy pattern 'EP2' \(site C\.y on a molecule next to the reaction center has a "
        r"state and is written unbound",
    ),
    (
        "refused/spectator_state_unbound",
        r"Arrhenius rule _R1 writes site C\.y of a spectator molecule with a state and unbound",
    ),
    (
        "refused/twin_site_free",
        r"energy pattern 'EP2' for Arrhenius rule '_R1_sym1' \(it writes B\.a both with the "
        r"rule's bond and free",
    ),
    (
        "refused/twin_site_wildcard",
        r"energy pattern 'EP2' for Arrhenius rule '_R1_sym1' \(it writes L\.r both with the "
        r"rule's bond and bound to anything",
    ),
    (
        "misread/samename",
        r"energy pattern 'EP2' for Arrhenius rule '_R1_sym1' \(it writes L\.r both with the "
        r"rule's bond and bound to anything",
    ),
]


@pytest.mark.parametrize(("name", "message"), _MISCOUNTED)
def test_a_shape_the_expansion_counted_wrong_is_refused(name: str, message: str) -> None:
    """Each ran on v2.0.2 with no error, z = 52 to 125 against network SSA
    over 300 seeds (against NFsim with a plain rate law for the chain, which
    has no finite network): a homodimer binding with an energy context, at
    twice the rate; a homodimer binding at a site its type has twice, at about
    1.5 times the rate; a free site with a state next to the reaction center,
    in an energy pattern or the rule, counted bound; a pattern that writes the
    binding site twice, one of its two matches left out. misread/samename unbinds from L
    bound once, where that shape gives the right rate, but NFsim cannot tell
    it will never meet L bound twice. The session and the simulator refuse
    each when the run starts, with the reason."""
    xml = ARR / f"{name}.xml"
    with (
        bngsim.NfsimSession(str(xml)) as s,
        pytest.raises(SimulationError, match=message),
    ):
        s.initialize(seed=1)
    m = bngsim.Model.from_net(str(xml.with_suffix(".net")))
    with pytest.raises(SimulationError, match=message):
        bngsim.Simulator(m, method="nf", xml_path=str(xml)).run(t_span=(0, 1), n_points=2, seed=1)


# arrhenius_coop's rule B(c)+C(b) is one compact energy reaction (its context,
# A on B, is on its first reactant); state_pattern's rules are materialized.
_WRITES = [
    ("arrhenius_coop", "Ea0", 1.5),
    ("arrhenius_coop", "phi", 0.8),
    ("arrhenius_coop", "Gf_BC", 1.0),
    ("arrhenius_coop", "Gf_coop", -5.0),
    ("state_pattern", "G_S1", 2.0),
]


@pytest.mark.parametrize(("name", "param", "value"), _WRITES)
@pytest.mark.parametrize("t_write", [0.0, 0.05])
def test_a_write_reaches_the_energy_rules(
    name: str, param: str, value: float, t_write: float
) -> None:
    """A set_param after initialize(), at t = 0 or mid-run, agrees with the
    network given the same write, and the write moves the network's result
    (so the agreement is not the unwritten model's)."""
    times = [t_write + d for d in (0.05, 0.2, 1.0, 3.0)]
    write = (param, value, t_write)
    nf = _nf(ARR / f"{name}.xml", N_NF, times, write=write)
    ssa = _ssa(ARR / f"{name}.net", N_SSA, times, write=write)
    _assert_same_mean(nf, ssa, f"{name} {param}={value} at t={t_write}")
    unwritten = _ssa(ARR / f"{name}.net", N_SSA, times)
    # z grows as the square root of the samples: the same effect at a quarter of
    # them reads half as large.
    moved = 10 * math.sqrt(N_SSA / 400)
    assert _largest_z(ssa, unwritten) > moved, "the write hardly moved the network"


def _largest_z(a: dict, b: dict) -> float:
    zs = []
    for k in a:
        se = np.sqrt(a[k].var(axis=0, ddof=1) / len(a[k]) + b[k].var(axis=0, ddof=1) / len(b[k]))
        diff = np.abs(a[k].mean(axis=0) - b[k].mean(axis=0))
        zs.extend(diff[se > 0] / se[se > 0])
    return float(max(zs))
