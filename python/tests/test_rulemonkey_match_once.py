"""MatchOnce on method="rm" and RuleMonkeySession (bngsim issue #1525).

BioNetGen makes one reaction per species from a ``{MatchOnce}`` reactant, however
many matches of it the species holds. RuleMonkey up to 3.13.0 read no MatchOnce
and fired such a rule once per match, so bngsim refused, in Python, every
MatchOnce reactant of two or more molecules that the rule changes. That check
refused models RuleMonkey runs right and passed one it ran at twice the rate (a
component the type declares twice).

RuleMonkey 3.14.0 reads MatchOnce (richardposner/RuleMonkey#153). It refuses a
MatchOnce reactant the rule changes when a complex may hold two matches of it,
from the bonds the seed species and rules can make, and runs the rest. bngsim's
check is gone; these tests pin RuleMonkey's refusal as bngsim raises it, a
ModelError at load and a SimulationError from a session call that would bring in
such a species, and a run where no complex holds two matches.

The fixtures are in ``tests/data/nfsim/``. X0 = 2000 L.R complexes at k = 1e-3 to
t = 500 leave RP ~ Binomial(X0, 1 - exp(-k t)), mean 786.9; the bands are 5
standard errors, and twice the rate (1264) is 22 and more outside them.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, SimulationError


def _has_rulemonkey() -> bool:
    try:
        from bngsim._bngsim_core import HAS_RULEMONKEY

        return bool(HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"

X0, K, T_END = 2000.0, 1e-3, 500.0
SEEDS = (1, 2, 3)
ONCE = X0 * (1 - math.exp(-K * T_END))  # 786.9
SD = math.sqrt(ONCE * math.exp(-K * T_END))  # one run's binomial sd, 21.8

# match_once_session: X0 = 1000 A.B at k = 1; the trimer holds two matches.
TRIMER = "A(b!1,s~0).B(a1!1,a2!2).A(b!2,s~0)"


def _simulator(name: str) -> bngsim.Simulator:
    net, xml = DATA / f"{name}.net", DATA / f"{name}.xml"
    return bngsim.Simulator(bngsim.Model.from_net(str(net)), method="rm", xml_path=str(xml))


def test_a_complex_with_two_matches_is_refused():
    """RuleMonkey 3.13.0 read no MatchOnce: Jmo flipped 1260.7 where the network
    gives 786.9. Jmo and JLmo are refused, in the simulator and the session, as
    a ModelError that names them and says what to run instead. Uctx, whose
    MatchOnce reactant the rule only reads, is not named."""
    refusal = r"ReactantPattern@matchOnce: Rule 'RR1' \(Jmo\)"
    with pytest.raises(ModelError, match=refusal) as exc:
        _simulator("match_once_state_change")
    message = str(exc.value)
    assert "(JLmo) marks its reactant" in message
    assert "Uctx" not in message
    assert message.endswith("or with method='nf' where NFsim runs it.")
    assert "--ignore-unsupported" not in message
    with pytest.raises(ModelError, match=refusal):
        bngsim.RuleMonkeySession(str(DATA / "match_once_state_change.xml"))


def test_a_component_the_type_declares_twice_is_refused():
    """{MatchOnce}S(b~0) matches S(b~0,b~0) twice on one molecule. bngsim's own
    check passed it, and RuleMonkey 3.13.0 ran Smo at 2k with no error: Sb1 = 790
    at t = 0.5 (40 runs) where the network gives 484."""
    refusal = r"\(Smo\) marks its reactant S\(b~0\) MatchOnce.*which S declares 2 times"
    with pytest.raises(ModelError, match=refusal):
        _simulator("match_once_repeated_component")
    with pytest.raises(ModelError, match=refusal):
        bngsim.RuleMonkeySession(str(DATA / "match_once_repeated_component.xml"))


def test_matchonce_on_the_rule_element_is_read_too(tmp_path):
    """BNG2.pl writes matchOnce on the ReactantPattern; RuleMonkey also reads it on
    the ReactionRule, for every reactant, as NFsim does."""
    xml = (DATA / "match_once_repeated_component.xml").read_text()
    on_pattern = '<ReactantPattern id="RR1_RP1" matchOnce="1">'
    assert xml.count(on_pattern) == 1
    moved = xml.replace(on_pattern, '<ReactantPattern id="RR1_RP1">').replace(
        'name="Smo"', 'name="Smo" matchOnce="1"'
    )
    assert moved.count('matchOnce="1"') == 1
    path = tmp_path / "rule_level.xml"
    path.write_text(moved)
    with pytest.raises(ModelError, match=r"\(Smo\) marks its reactant S\(b~0\) MatchOnce"):
        bngsim.RuleMonkeySession(str(path))


def test_no_complex_with_two_matches_runs():
    """An L.R complex holds one match of Phos's pattern, so the network
    phosphorylates each R at k: RP = 786.9 at t = 500. bngsim refused it on
    RuleMonkey before 3.14.0. It runs, in the simulator and the session."""
    made = [
        float(
            _simulator("match_once_one_placement")
            .run(t_span=(0, T_END), n_points=2, seed=seed)
            .observables["RP"][-1]
        )
        for seed in SEEDS
    ]
    assert statistics.fmean(made) == pytest.approx(ONCE, abs=5 * SD / math.sqrt(len(SEEDS)))
    with bngsim.RuleMonkeySession(str(DATA / "match_once_one_placement.xml")) as session:
        session.initialize(seed=1)
        rp = float(session.simulate(0.0, T_END, n_points=2).observables["RP"][-1])
    assert rp == pytest.approx(ONCE, abs=5 * SD)


def test_a_session_refuses_a_species_with_two_matches_and_changes_nothing():
    """add_species and set_species_count refuse the trimer and leave the pool
    as it was. The session's start stays unset, so a first segment from t = 5
    still moves it there: a refused call once fixed the start at 0, and the
    segment was refused."""
    with bngsim.RuleMonkeySession(str(DATA / "match_once_session.xml")) as session:
        session.initialize(seed=1)
        with pytest.raises(SimulationError, match="add_species.*holds a kind of bond"):
            session.add_species(TRIMER, 100)
        with pytest.raises(SimulationError, match="set_species_count.*holds a kind of bond"):
            session.set_species_count(TRIMER, 100)
        assert session.get_species_count(TRIMER) == 0
        assert session.get_molecule_count("A") == 1000
        r = session.simulate(5.0, 5.5, n_points=2)
    assert list(r.time) == [5.0, 5.5]
    once = 1000 * (1 - math.exp(-0.5))  # 393.5
    assert float(r.observables["A1"][-1]) == pytest.approx(
        once, abs=5 * math.sqrt(once * math.exp(-0.5))
    )


def test_a_session_refuses_a_saved_state_with_two_matches(tmp_path):
    """A state saved from the same model without MatchOnce, holding trimers, is
    refused by load_state. The session is left uninitialized, and
    initialize() brings it back."""
    xml = (DATA / "match_once_session.xml").read_text()
    assert xml.count(' matchOnce="1"') == 1
    plain = tmp_path / "plain.xml"
    plain.write_text(xml.replace(' matchOnce="1"', ""))
    state = tmp_path / "trimers.state"
    with bngsim.RuleMonkeySession(str(plain)) as twin:
        twin.initialize(seed=2)
        twin.add_species(TRIMER, 100)
        twin.save_state(state)
    with bngsim.RuleMonkeySession(str(DATA / "match_once_session.xml")) as session:
        session.initialize(seed=3)
        with pytest.raises(SimulationError, match="load_state.*holds a kind of bond"):
            session.load_state(state)
        assert not session.initialized
        session.initialize(seed=4)
        a1 = float(session.simulate(0.0, 0.5, n_points=2).observables["A1"][-1])
    assert 0 < a1 < 1000
