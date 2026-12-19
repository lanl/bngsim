"""Issue #1525: NFsim deletes a whole complex once per complex, not once per match.

A rule that deletes a whole species (no DeleteMolecules) removes the complex the
match sits in, and BNG2.pl's network gives it one reaction per complex at the
rule's rate, however many matches the complex holds. NFsim's reactant list holds
one entry per match, so ``method="nf"`` fired the rule once per match: a homodimer
at 2k, a 4-ring at 4k, the asymmetric M.N.M under ``M() -> 0`` at 2k, with no
error. NFsim now fires such a pick with probability 1/m, m the matches in the
picked complex. MatchOnce asks for the same counting, and NFsim's own per-complex
count for it never took effect, so a MatchOnce reactant is thinned the same way.

``tests/data/nfsim/whole_complex_deletion.bngl`` holds the pools: X0 = 2000
complexes each, k = 1e-3, so the count left at t = 500 is Binomial(X0, exp(-k t)),
mean 1213.1. Each test averages three seeds; the bands are 5 standard errors
(12.6 complexes), and the rate before the fix (2k: 735.8, 4k: 270.7) is 38 and
more standard errors outside them.
"""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, NfsimSession

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
NET = DATA / "whole_complex_deletion.net"
XML = DATA / "whole_complex_deletion.xml"
# The same pools without HH, whose catalyst X is a reactant the rule leaves
# unchanged: NFsim tracks complexes for such a rule whatever
# block_same_complex_binding says, so only this copy runs untracked.
UNTRACKED = DATA / "whole_complex_deletion_untracked"

X0, K, KT, T_END = 2000.0, 1e-3, 2.0, 500.0
SEEDS = (1, 2, 3)
SURVIVE = math.exp(-K * T_END)
EXACT = X0 * SURVIVE  # 1213.1
SE = math.sqrt(X0 * SURVIVE * (1 - SURVIVE) / len(SEEDS))

# observable -> (molecules per complex, the complexes left by BNG2.pl's network)
POOLS = {
    "A_m": (2, EXACT),  # homodimer A(d!1).A(d!1) -> 0
    "R_m": (4, EXACT),  # 4-ring
    "N_m": (1, EXACT),  # M() -> 0 on asymmetric M(s~a).N.M(s~b)
    "Qbound": (2, EXACT),  # Q() -> 0 on a dimer, beside monomers
    "G_m": (2, EXACT),  # homodimer, global function rate
    "H_m": (2, EXACT),  # homodimer + catalyst X, bimolecular
    "K_m": (1, X0 * math.exp(-3 * K * T_END)),  # local function, 3k for this species
    "J_m": (2, EXACT),  # {MatchOnce} homodimer
}
# Already right before the fix: one match per complex, DeleteMolecules (which
# BNG2.pl writes with symmetry factor 0.5), and a total rate.
CONTROLS = {
    "Qfree": (1, EXACT),  # Q() -> 0 on monomers
    "C_m": (1, EXACT),  # heterodimer
    "B_m": (2, EXACT),  # homodimer with DeleteMolecules
    "Z_m": (1, EXACT),  # Z(s!1,s!2).P(z!1).P(z!2), written centre first
    # M2(s~a) -> 0 on M2(s~a).N2.M2(s~b): one match, beside an M2 it does not match
    "N2_m": (1, EXACT),
}


def _band(name: str, expected: float) -> float:
    if name == "K_m":
        q = expected / X0
        return 5 * math.sqrt(X0 * q * (1 - q) / len(SEEDS))
    return 5 * SE


def _complexes(observables, per: int) -> float:
    return float(observables[-1]) / per


def _means(net: Path, xml: Path, bscb: bool, names) -> dict[str, float]:
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)),
            method="nf",
            xml_path=str(xml),
            block_same_complex_binding=bscb,
        )
        r = sim.run(t_span=(0, T_END), n_points=2, seed=seed)
        for name, (per, _) in names.items():
            runs.setdefault(name, []).append(_complexes(r.observables[name], per))
    return {name: statistics.fmean(v) for name, v in runs.items()}


@pytest.fixture(scope="module", params=[True, False], ids=["bscb", "no-bscb"])
def simulator_means(request) -> dict[str, float]:
    """Pool means over SEEDS from Simulator(method='nf'). NFsim tracks
    complexes with either setting here (HH's catalyst); see
    test_without_complex_bookkeeping_the_count_comes_from_bonds for a run that
    tracks none."""
    return _means(NET, XML, request.param, {**POOLS, **CONTROLS, "T_m": (2, 0.0)})


@pytest.mark.parametrize("name", list(POOLS))
def test_a_complex_is_deleted_once_at_the_rules_rate(simulator_means, name):
    """Before the fix every pool here left 2k's or 4k's count (735.8, 270.7)."""
    per, expected = POOLS[name]
    assert simulator_means[name] == pytest.approx(expected, abs=_band(name, expected))


@pytest.mark.parametrize("name", list(CONTROLS))
def test_a_complex_with_one_match_is_deleted_as_before(simulator_means, name):
    """Control: one match per complex, or DeleteMolecules' symmetry factor."""
    per, expected = CONTROLS[name]
    assert simulator_means[name] == pytest.approx(expected, abs=_band(name, expected))


def test_a_total_rate_is_not_thinned(simulator_means):
    """Control: a TotalRate rule's rate is the rule's whole rate, kT = 2 complexes
    per unit time, so 1000 of the 2000 are gone at t = 500 (Poisson, sd 18.3 over
    three seeds)."""
    assert simulator_means["T_m"] == pytest.approx(
        X0 - KT * T_END, abs=5 * math.sqrt(KT * T_END / 3)
    )


def test_without_complex_bookkeeping_the_count_comes_from_bonds():
    """With block_same_complex_binding=False, only Molecules observables and no
    reactant a rule leaves unchanged, NFsim tracks no complexes, and the count of
    matches in a complex comes from its bonds. Every pool but HH, which the copy
    drops, is deleted once per complex as above."""
    names = {n: v for n, v in {**POOLS, **CONTROLS}.items() if n != "H_m"}
    means = _means(UNTRACKED.with_suffix(".net"), UNTRACKED.with_suffix(".xml"), False, names)
    for name, (_, expected) in names.items():
        assert means[name] == pytest.approx(expected, abs=_band(name, expected)), name


def test_the_network_bng2pl_generates_runs_each_complex_at_k():
    """Control: the reference. BNG2.pl's network for the same rules gives every
    complex one reaction at k (the local-function species 3k), so its ODE run
    leaves X0*exp(-k*t) of each."""
    r = bngsim.Simulator(bngsim.Model.from_net(str(NET)), method="ode").run(
        t_span=(0, T_END), n_points=2
    )
    for name, (per, expected) in {**POOLS, **CONTROLS}.items():
        assert _complexes(r.observables[name], per) == pytest.approx(expected, rel=1e-6), name


def test_an_nfsim_session_deletes_a_complex_once():
    """The session path showed the same 2k and 4k."""
    runs: dict[str, list[float]] = {}
    for seed in SEEDS:
        with NfsimSession(str(XML), molecule_limit=1_000_000) as nf:
            nf.initialize(seed=seed)
            nf.simulate(0.0, T_END, 2)
            values = dict(zip(nf.get_observable_names(), nf.get_observable_values(), strict=False))
        for name in ("A_m", "R_m", "N_m"):
            runs.setdefault(name, []).append(values[name] / POOLS[name][0])
    for name, values in runs.items():
        assert statistics.fmean(values) == pytest.approx(EXACT, abs=5 * SE), name


# ─── MatchOnce on a rule that changes a state ───────────────────────────────


def test_match_once_counts_a_complex_once_on_a_state_change():
    """Jmo ({MatchOnce}) flips one subunit of a homodimer at k per complex, as
    BNG2.pl's network has it, and Wpl (no MatchOnce) at 2k. Jmo ran at 2k too:
    1264 flipped at t = 500 where 786.9 is the mean."""
    net, xml = DATA / "match_once_state_change.net", DATA / "match_once_state_change.xml"
    flipped: dict[str, list[float]] = {}
    for seed in SEEDS:
        sim = bngsim.Simulator(bngsim.Model.from_net(str(net)), method="nf", xml_path=str(xml))
        r = sim.run(t_span=(0, T_END), n_points=2, seed=seed)
        for name in ("J1", "W1", "JL1"):
            flipped.setdefault(name, []).append(float(r.observables[name][-1]))
    once, twice = X0 * (1 - SURVIVE), X0 * (1 - SURVIVE**2)
    assert statistics.fmean(flipped["J1"]) == pytest.approx(once, abs=5 * SE)
    assert statistics.fmean(flipped["W1"]) == pytest.approx(twice, abs=5 * SE)
    # JLmo: the same with a local-function rate read on the whole species. NFsim
    # ignored MatchOnce on a local-function rule, so it ran at 2k too.
    assert statistics.fmean(flipped["JL1"]) == pytest.approx(once, abs=5 * SE)


@pytest.mark.parametrize("bscb", [True, False], ids=["bscb", "no-bscb"])
def test_match_once_on_a_context_reactant_is_not_counted_down_twice(bscb):
    """Uctx makes Z at k per U homodimer, the dimer pure context, so Z = k*X0*t =
    1000 at t = 500. NFsim counts a context reactant once per complex, tracking
    complexes for it whatever block_same_complex_binding says, and thinning it
    as well would halve Z. Before NFsim tracked complexes for such a reactant
    with the flag off, it counted the dimer per match there (2000), and the
    thinning was what counted it once."""
    net, xml = DATA / "match_once_state_change.net", DATA / "match_once_state_change.xml"
    made = []
    for seed in SEEDS:
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)),
            method="nf",
            xml_path=str(xml),
            block_same_complex_binding=bscb,
        )
        made.append(float(sim.run(t_span=(0, T_END), n_points=2, seed=seed).observables["Zt"][-1]))
    expected = K * X0 * T_END
    assert statistics.fmean(made) == pytest.approx(
        expected, abs=5 * math.sqrt(expected / len(SEEDS))
    )


# ─── Michaelis-Menten ────────────────────────────────────────────────────────


def test_a_michaelis_menten_rule_counted_per_complex_is_refused():
    """The substrate total counts a dimer twice and the law is not linear in it,
    so no thinning corrects it: 417.5 dimers were left at t = 500 where BNG2.pl's
    network leaves 629.7. SS_mm deletes the whole dimer and Tmo_mm's substrate
    carries MatchOnce; both are refused, by name. Q_mm, whose substrate is one
    molecule with no components, is not named."""
    net, xml = DATA / "mm_whole_complex_deletion.net", DATA / "mm_whole_complex_deletion.xml"
    with pytest.raises(
        ModelError, match=r"rules 'SS_mm', 'Tmo_mm'\. NFsim counts each match"
    ) as exc:
        bngsim.Simulator(bngsim.Model.from_net(str(net)), method="nf", xml_path=str(xml))
    assert "Q_mm" not in str(exc.value)
    with pytest.raises(
        ModelError, match="NFsim counts each match.*cannot be corrected as the rule fires"
    ):
        NfsimSession(str(xml))


def test_a_matchonce_on_the_whole_rule_counts_as_one_on_its_patterns(tmp_path):
    """NFsim also reads matchOnce on the ReactionRule element, for every
    reactant; the refusal reads it there too."""
    from bngsim._network_free_checks import mm_rules_counted_per_complex

    xml = (DATA / "mm_whole_complex_deletion.xml").read_text()
    on_pattern = '<ReactantPattern id="RR3_RP1" matchOnce="1">'
    assert xml.count(on_pattern) == 1
    moved = xml.replace(on_pattern, '<ReactantPattern id="RR3_RP1">').replace(
        'name="Tmo_mm"', 'name="Tmo_mm" matchOnce="1"'
    )
    path = tmp_path / "rule_level.xml"
    path.write_text(moved)
    assert mm_rules_counted_per_complex(path) == ["SS_mm", "Tmo_mm"]


def test_a_michaelis_menten_monomer_deletion_runs():
    """Control: a substrate of one molecule that only ever matches a free molecule
    is always a complex of its own: Q() with no components, S(p~0~1) with a state
    but no bond, and S2(b), which lists free the one site T binds. Earlier forms
    of the refusal took any component, then any type a bond touches, as able to
    hold two matches, and refused S_mm and S2_mm."""
    net, xml = DATA / "mm_monomer_deletion.net", DATA / "mm_monomer_deletion.xml"
    sim = bngsim.Simulator(bngsim.Model.from_net(str(net)), method="nf", xml_path=str(xml))
    r = sim.run(t_span=(0, 10), n_points=2, seed=1)
    assert float(r.observables["Qt"][-1]) <= 100.0
    assert float(r.observables["St"][-1]) <= 100.0
    assert float(r.observables["S2t"][-1]) <= 100.0


def test_the_refusal_names_no_substrate_that_is_always_free():
    from bngsim._network_free_checks import mm_rules_counted_per_complex

    assert mm_rules_counted_per_complex(DATA / "mm_monomer_deletion.xml") == []
    assert mm_rules_counted_per_complex(DATA / "mm_whole_complex_deletion.xml") == [
        "SS_mm",
        "Tmo_mm",
    ]


def test_a_site_the_type_repeats_is_free_only_if_every_copy_is():
    """S(b,b): Sb_mm's substrate S(b) lists one b free, so an S bound to another S
    through its other b matches, and an S dimer holds two matches. Refused. The
    first S the XML writes is that pattern's, so how many b an S has is read from
    the molecule that lists the most (Ssyn's product). Control: Dmol_mm, DD_mm,
    Lmol and LL carry DeleteMolecules, which deletes the matched molecules, one
    reaction per match, so none is counted per complex."""
    from bngsim._network_free_checks import (
        local_functions_on_one_match,
        mm_rules_counted_per_complex,
    )

    xml = DATA / "per_complex_refusal_edges.xml"
    assert mm_rules_counted_per_complex(xml) == ["Sb_mm"]
    assert local_functions_on_one_match(xml) == []


def test_match_once_on_a_component_the_type_repeats_flips_one_per_molecule():
    """{MatchOnce}S(b~0) -> S(b~1) at k on S(b~0~1,b~0~1)
    (match_once_repeated_component.bngl): S(b~0,b~0) holds two matches on one
    molecule, and BNG2.pl's network flips its first b at k, then the second at k.
    Sb1 counts b~1 sites: X0*(P(S01) + 2*P(S11)), with P(S01) = t*exp(-t) and
    P(S11) = 1 - exp(-t) - t*exp(-t) at k = 1: 483.7 at t = 0.5. NFsim before the
    refresh to upstream 1c45c85 counted the rule once per match there, at 2k on
    S(b~0,b~0), with no error: 787.6 (40 seeds). Upstream counts MatchOnce
    across a molecule's own components since RuleWorld/nfsim#149 (issue #519)."""
    t, x0 = 0.5, 1000.0
    one, two = t * math.exp(-t), 1.0 - math.exp(-t) - t * math.exp(-t)
    expected = x0 * (one + 2.0 * two)
    xml = DATA / "match_once_repeated_component.xml"
    sb1 = []
    for seed in range(1, 201):
        with NfsimSession(str(xml)) as nf:
            nf.initialize(seed=seed)
            sb1.append(float(nf.simulate(0.0, t, 2).observables["Sb1"][-1]))
    se = statistics.stdev(sb1) / math.sqrt(len(sb1))
    assert statistics.fmean(sb1) == pytest.approx(expected, abs=5 * se)


def test_two_matches_on_one_molecule_are_refused():
    """{MatchOnce}S(p~u) on S(q,p,p), which no bond touches: S(p~u,p~u) is a
    complex of its own that holds two matches, one at each p, so Rep_mm is
    refused. Once_mm's S(q~u) names q, which S has once, and is not named."""
    from bngsim._network_free_checks import mm_rules_counted_per_complex

    xml = DATA / "mm_match_once_repeated_site.xml"
    assert mm_rules_counted_per_complex(xml) == ["Rep_mm"]
    with pytest.raises(ModelError, match=r"rules 'Rep_mm'\. NFsim counts each match") as exc:
        NfsimSession(str(xml))
    assert "unless one molecule can match it twice" in " ".join(str(exc.value).split())


def test_every_copy_named_alike_is_one_match_and_runs():
    """Del_mm deletes S(p~u,p~u), and Full_mm flips q on {MatchOnce}T(q~u,p~u,p~u):
    each names every p alike, so a molecule matches it once, and neither is
    refused. NFsim agrees: its stop for a complex holding two matches of the
    pattern never fires, and both rules fire."""
    from bngsim._network_free_checks import mm_rules_counted_per_complex

    xml = DATA / "mm_match_once_every_copy.xml"
    assert mm_rules_counted_per_complex(xml) == []
    deleted = flipped = 0.0
    for seed in range(1, 21):
        with NfsimSession(str(xml)) as nf:
            nf.initialize(seed=seed)
            obs = nf.simulate(0.0, 5.0, 2).observables
            deleted += 50.0 - float(obs["Stot"][-1])
            flipped += float(obs["Tq"][-1])
    assert deleted > 0 and flipped > 0


def test_two_matches_the_refusal_misses_stop_the_run_not_the_process():
    """Behind the refusal: since the refresh to upstream 1c45c85, NFsim stops a
    Michaelis-Menten rule that picks a complex holding two matches
    (RuleWorld/nfsim#149). Upstream calls exit(1) there; the vendored NFsim
    throws, so a model the refusal misses fails the run with an error (issue
    #519). In a child process, with the refusal switched off: an exit(1) would
    end this test run, not fail one test."""
    xml = DATA / "mm_match_once_repeated_site.xml"
    script = (
        "import sys, bngsim\n"
        "import bngsim._network_free_checks as checks\n"
        "checks.refuse_nfsim_rate_laws = lambda path: None\n"
        "s = bngsim.NfsimSession(sys.argv[1])\n"
        "try:\n"
        "    s.initialize(seed=1)\n"
        "    s.simulate(0.0, 5.0, 2)\n"
        "except bngsim.BngsimError as e:\n"
        "    print('RAISED', type(e).__name__, ' '.join(str(e).split()))\n"
        "else:\n"
        "    print('RAN')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(xml)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith("RAISED SimulationError"), proc.stdout
    assert "but a complex holds 2 matches of that pattern" in proc.stdout, proc.stdout


def test_a_local_function_on_one_match_of_a_deleted_complex_is_refused():
    """fl(x) reads L(s~a) on the tagged molecule: k on one match of
    L(s~a).K.L(s~b), 0 on the other. BNG2.pl's network takes its first embedding's
    value, k; NFsim's thinning would take the mean, k/2. Refused, by name."""
    net, xml = DATA / "local_function_on_one_match.net", DATA / "local_function_on_one_match.xml"
    with pytest.raises(ModelError, match=r"read on one molecule .* rules 'Ldel'"):
        bngsim.Simulator(bngsim.Model.from_net(str(net)), method="nf", xml_path=str(xml))
