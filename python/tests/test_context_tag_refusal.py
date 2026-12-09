"""Local-function tags on a molecule the rule does not change, on method="nf"
and method="rm" and their sessions.

BioNetGen's network makes one reaction for each place a rule acts (the
molecules it changes), however many ways the rest of the pattern matches
there. NFsim and RuleMonkey count each molecule a local function's tag
(``B%x``) can land on. Where the changed molecules fix the tagged one, the two
agree. Where they do not, as in ``A(b!1,s~0).B%x(a!1)`` on
``A(b!1,b!2,s~0).B(a!1).B(a!2)``, the engines act on such an A once per B:
630 / 640 (rm / nf) where the network gives 393.5, with no error. bngsim now
refuses such a rule on both engines.

The fixtures are in ``tests/data/nfsim/``; their headers give the counts
measured on bngsim main. Each subsystem holds 1000 complexes at k = 1, so the
changed count at t = 0.5 is 1000 (1 - exp(-0.5)) = 393.5 with a binomial sd of
15.4 per run; the bands are 5 standard errors.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
REFUSED = DATA / "context_tag_two_molecules"
FIXED = DATA / "context_tag_fixed"

ONCE = 1000 * (1 - math.exp(-0.5))  # 393.5
SD = math.sqrt(ONCE * math.exp(-0.5))  # one run's binomial sd, 15.4
SEEDS = (1, 2, 3)
REFUSED_RULES = [("R1", "B1"), ("R2", "B2"), ("R3", "B3"), ("R4", "B4"), ("R5", "B5")]
FIXED_COUNTS = ["P1on", "P2on", "P3on", "P4on", "S5on", "P6on", "P7on"]


def _has(flag: str) -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(getattr(_bngsim_core, flag))
    except ImportError:
        return False


ENGINES = [
    pytest.param(
        "nf",
        "NFsim (method='nf' / 'nf_reject')",
        marks=pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in"),
        id="nf",
    ),
    pytest.param(
        "rm",
        "RuleMonkey (method='rm' / 'nf_exact')",
        marks=pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in"),
        id="rm",
    ),
]


def _simulator(stem: Path, method: str) -> bngsim.Simulator:
    model = bngsim.Model.from_net(str(stem.with_suffix(".net")))
    return bngsim.Simulator(model, method=method, xml_path=str(stem.with_suffix(".xml")))


@pytest.mark.parametrize(("method", "label"), ENGINES)
def test_a_tag_the_changed_molecules_do_not_fix_is_refused(method, label):
    """Each of R1-R5 runs too fast on main (the fixture's header): a tag off a
    doubled component, the same in a bimolecular rule, a tag joined by '.'
    alone, a doubled component one bond further on, and a binding rule. The
    refusal names every rule and says what to run instead."""
    with pytest.raises(ModelError) as exc:
        _simulator(REFUSED, method)
    message = str(exc.value)
    assert message.startswith(f"{label} cannot run a rule whose rate law is a local function")
    for rule, molecule in REFUSED_RULES:
        assert f"rule '{rule}' ({molecule}%x)" in message
    assert message.endswith(
        "or simulate the model with method='ode' or method='ssa' on the network BNG2.pl generates."
    )


@pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in")
def test_an_nfsim_session_refuses_it():
    with pytest.raises(ModelError, match=r"NFsim .*rule 'R1' \(B1%x\)"):
        bngsim.NfsimSession(str(REFUSED.with_suffix(".xml")))


@pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
def test_a_rulemonkey_session_refuses_it():
    with pytest.raises(ModelError, match=r"RuleMonkey .*rule 'R1' \(B1%x\)"):
        bngsim.RuleMonkeySession(str(REFUSED.with_suffix(".xml")))


def test_the_network_gives_one_reaction_per_place():
    """Control. The fixtures' networks give every subsystem the closed form."""
    for stem, counts in ((REFUSED, ["A1on", "A2on", "A3on", "A4on"]), (FIXED, FIXED_COUNTS)):
        result = bngsim.Simulator(
            bngsim.Model.from_net(str(stem.with_suffix(".net"))), method="ode"
        ).run(t_span=(0, 0.5), n_points=2)
        for name in counts:
            assert float(result.observables[name][-1]) == pytest.approx(ONCE, rel=1e-4), name


@pytest.mark.parametrize(("method", "label"), ENGINES)
def test_a_tag_the_changed_molecules_fix_runs_at_the_network_rate(method, label):
    """Control. C1-C7 run as the network does on both engines: the other copy
    of a doubled component listed free, a single component, a tag on the whole
    pattern, a tag on the changed molecule, a tag in a catalyst the rule does
    not change, a tagged molecule that declares a component twice, and a rule
    whose product drops the tag."""
    runs = [
        _simulator(FIXED, method).run(t_span=(0, 0.5), n_points=2, seed=seed).observables
        for seed in SEEDS
    ]
    for name in FIXED_COUNTS:
        mean = statistics.fmean(float(r[name][-1]) for r in runs)
        assert mean == pytest.approx(ONCE, abs=5 * SD / math.sqrt(len(SEEDS))), name


def test_a_pattern_that_leaves_the_other_copy_unlisted_is_reported(tmp_path):
    """C1 lists P1's other b free, which fixes the tagged Q1. With that
    component dropped from the pattern, a P1 may hold a Q1 on each b, and C1 is
    reported."""
    from bngsim._network_free_checks import context_tags_on_two_molecules

    xml = FIXED.with_suffix(".xml").read_text()
    free_b = '<Component id="RR1_RP1_M1_C2" name="b" numberOfBonds="0"/>'
    assert xml.count(free_b) == 1
    path = tmp_path / "unlisted.xml"
    path.write_text(xml.replace(free_b, ""))
    assert context_tags_on_two_molecules(path) == [("C1", "x", "Q1")]
    assert context_tags_on_two_molecules(FIXED.with_suffix(".xml")) == []
