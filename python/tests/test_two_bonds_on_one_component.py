"""A component with two bonds on method="rm" and method="nf" and their
sessions, and other XML RuleMonkey will not read.

BioNetGen allows a component more than one bond (``A(b!1!2)``), and a rule
whose reactant does not write the component free, such as
``A(b!?) + C(a) -> A(b!1).C(a!1)``, makes one on an A that is bound already.
Neither engine holds more than one bond per component.

RuleMonkey 3.14.0 ran such a rule with no error and lost track of the
complexes: B().C() came out 0.0 where the network gives 68.2. RuleMonkey
3.14.1 stops the run at that firing, and refuses a species or pattern that
holds such a component when it reads the XML (richardposner/RuleMonkey#171).
It raises the load refusal, like its other errors in reading the XML, as a
plain error that starts "XML: "; bngsim raises those as a ModelError.

NFsim never fires the rule on a bound A (AC 0.0 where the network gives 99.9),
drops a rule whose product writes ``A(b!1!2)`` (0.0 where the network gives
90.9), and ends the Python process when it reads such a seed species (exit code
1) or observable (exit code 0, with no error). bngsim refuses each on NFsim
before NFsim reads the XML.

The fixtures are in ``tests/data/nfsim/``.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, SimulationError


def _has(flag: str) -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(getattr(_bngsim_core, flag))
    except ImportError:
        return False


needs_rulemonkey = pytest.mark.skipif(
    not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in"
)
needs_nfsim = pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in")

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
SEEDED = DATA / "two_bonds_in_a_seed_species"
AT_RUN_TIME = DATA / "two_bonds_at_run_time"
IN_A_PRODUCT = DATA / "two_bonds_in_a_product"
IN_AN_OBSERVABLE = DATA / "two_bonds_in_an_observable"


def _simulator(stem: Path, method: str, xml: Path | None = None) -> bngsim.Simulator:
    model = bngsim.Model.from_net(str(stem.with_suffix(".net")))
    xml = xml or stem.with_suffix(".xml")
    return bngsim.Simulator(model, method=method, xml_path=str(xml))


@needs_rulemonkey
def test_rulemonkey_refuses_a_seed_species_with_two_bonds_on_one_component():
    """RuleMonkey 3.14.1 refuses A(b!1!2).B(a!1).C(a!2) when it reads the XML.
    bngsim raised that as a bare RuntimeError; it is a ModelError, in the
    simulator and the session, naming the species and the component."""
    refusal = (
        r"^RuleMonkey cannot read this BNG XML: species 'S1' \(A\(b!1!2\)\.B\(a!1\)\.C\(a!2\)\)"
    )
    with pytest.raises(ModelError, match=refusal) as exc:
        _simulator(SEEDED, "rm")
    assert "a component with more than one bond (A(b!1!2) in BNGL) is not supported" in str(
        exc.value
    )
    with pytest.raises(ModelError, match=refusal):
        bngsim.RuleMonkeySession(str(SEEDED.with_suffix(".xml")))


@needs_rulemonkey
def test_rulemonkey_refuses_a_product_with_two_bonds_on_one_component():
    """R1 writes A(b!1!2) in its product. RuleMonkey 3.14.0 ran it, and 3.14.1
    refuses the pattern when it reads the XML, as a ModelError naming the
    rule."""
    refusal = r"^RuleMonkey cannot read this BNG XML: rule 'RR1' \(R1\)"
    with pytest.raises(ModelError, match=refusal):
        _simulator(IN_A_PRODUCT, "rm")
    with pytest.raises(ModelError, match=refusal):
        bngsim.RuleMonkeySession(str(IN_A_PRODUCT.with_suffix(".xml")))


@needs_rulemonkey
def test_rulemonkey_refuses_malformed_xml_as_a_model_error(tmp_path):
    """XML that RuleMonkey cannot parse is a ModelError too."""
    text = SEEDED.with_suffix(".xml").read_text()
    cut = tmp_path / "cut.xml"
    cut.write_text(text[: len(text) // 2])
    refusal = r"^RuleMonkey cannot read this BNG XML: XML parse error"
    with pytest.raises(ModelError, match=refusal):
        _simulator(SEEDED, "rm", cut)
    with pytest.raises(ModelError, match=refusal):
        bngsim.RuleMonkeySession(str(cut))


@needs_rulemonkey
def test_rulemonkey_stops_a_run_that_bonds_a_bound_component():
    """A(b!?) + C(a) binds a C to the A of A(b!1).B(a!1). RuleMonkey 3.14.0 ran
    it with no error, and B().C() came out 0.0 at t = 100 where the network
    gives 68.2. The run now fails at the first such firing, in the simulator
    and the session, with a message that names the rule and the rewrite."""
    with pytest.raises(
        SimulationError, match=r"makes a bond on A\(b\), which is bound already"
    ) as exc:
        _simulator(AT_RUN_TIME, "rm").run(t_span=(0, 100), n_points=2, seed=1)
    assert "Write the component free on the reactant, A(b), to bind only a free one" in str(
        exc.value
    )
    with bngsim.RuleMonkeySession(str(AT_RUN_TIME.with_suffix(".xml"))) as session:
        session.initialize(seed=1)
        with pytest.raises(SimulationError, match=r"which is bound already"):
            session.simulate(0.0, 100.0, n_points=2)


@needs_nfsim
def test_nfsim_refuses_a_seed_species_with_two_bonds_on_one_component():
    """NFsim ends the Python process, with exit code 1 and no error, when it
    reads A(b!1!2).B(a!1).C(a!2). It is refused before NFsim reads the XML, in
    the simulator and the session."""
    refusal = (
        r"^NFsim \(method='nf' / 'nf_reject'\) cannot run a component with two bonds "
        r"\(A\(b!1!2\) in BNGL\): species A\(b!1!2\)\.B\(a!1\)\.C\(a!2\)\. "
    )
    with pytest.raises(ModelError, match=refusal):
        _simulator(SEEDED, "nf")
    with pytest.raises(ModelError, match=refusal):
        bngsim.NfsimSession(str(SEEDED.with_suffix(".xml")))


@needs_nfsim
def test_nfsim_refuses_a_rule_that_bonds_a_component_that_may_be_bound():
    """NFsim never fires A(b!?) + C(a) on an A that is bound already: AC came
    out 0.0 at t = 100 where the network gives 99.9, with no error. It is
    refused, in the simulator and the session, naming the rule and the
    component, with the rewrite."""
    refusal = (
        r"^NFsim \(method='nf' / 'nf_reject'\) cannot run a component with two bonds "
        r"\(A\(b!1!2\) in BNGL\): rule 'R1', which binds A\(b!\?\)\. NFsim reads none "
    )
    with pytest.raises(ModelError, match=refusal) as exc:
        _simulator(AT_RUN_TIME, "nf")
    assert "write a component a rule binds free on its reactant (A(b))" in str(exc.value)
    with pytest.raises(ModelError, match=refusal):
        bngsim.NfsimSession(str(AT_RUN_TIME.with_suffix(".xml")))


@needs_nfsim
def test_nfsim_refuses_a_product_with_two_bonds_on_one_component():
    """NFsim drops R1, whose product writes A(b!1!2), with a message only its
    log holds: AC came out 0.0 at t = 100 where the network gives 90.9. It is
    refused, in the simulator and the session."""
    refusal = r"\): rule 'R1', which writes two bonds on A\(b\)\. NFsim reads none "
    with pytest.raises(ModelError, match=refusal):
        _simulator(IN_A_PRODUCT, "nf")
    with pytest.raises(ModelError, match=refusal):
        bngsim.NfsimSession(str(IN_A_PRODUCT.with_suffix(".xml")))


@needs_nfsim
def test_nfsim_refuses_an_observable_with_two_bonds_on_one_component():
    """NFsim ended the Python process, with exit code 0 and no error, on a model
    whose observable ABB writes A(b!1!2). It is refused, in the simulator and
    the session."""
    refusal = r"\(A\(b!1!2\) in BNGL\): observable 'ABB'\. NFsim reads none of these"
    with pytest.raises(ModelError, match=refusal):
        _simulator(IN_AN_OBSERVABLE, "nf")
    with pytest.raises(ModelError, match=refusal):
        bngsim.NfsimSession(str(IN_AN_OBSERVABLE.with_suffix(".xml")))


@needs_rulemonkey
def test_rulemonkey_refuses_an_observable_with_two_bonds_on_one_component():
    """RuleMonkey 3.14.0 ran the model; 3.14.1 refuses ABB's pattern when it
    reads the XML, as a ModelError naming the observable."""
    refusal = r"^RuleMonkey cannot read this BNG XML: observable 'O2' \(ABB\)"
    with pytest.raises(ModelError, match=refusal):
        _simulator(IN_AN_OBSERVABLE, "rm")
    with pytest.raises(ModelError, match=refusal):
        bngsim.RuleMonkeySession(str(IN_AN_OBSERVABLE.with_suffix(".xml")))


def test_which_places_are_reported(tmp_path):
    from bngsim._network_free_checks import components_with_two_bonds

    assert components_with_two_bonds(SEEDED.with_suffix(".xml")) == [
        "species A(b!1!2).B(a!1).C(a!2)"
    ]
    assert components_with_two_bonds(AT_RUN_TIME.with_suffix(".xml")) == [
        "rule 'R1', which binds A(b!?)"
    ]
    bound = tmp_path / "bound.xml"
    bound.write_text(
        AT_RUN_TIME.with_suffix(".xml")
        .read_text()
        .replace('name="b" numberOfBonds="?"', 'name="b" numberOfBonds="+"')
    )
    assert components_with_two_bonds(bound) == ["rule 'R1', which binds A(b!+)"]
    assert components_with_two_bonds(IN_A_PRODUCT.with_suffix(".xml")) == [
        "rule 'R1', which writes two bonds on A(b)"
    ]
    assert components_with_two_bonds(IN_AN_OBSERVABLE.with_suffix(".xml")) == ["observable 'ABB'"]
    # A rule that moves a bond, breaking it and making another at the same
    # component, runs.
    assert components_with_two_bonds(DATA / "split_rejoined_by_added_bond.xml") == []
