"""GH #1067, #519: NFsim refuses a compartment model.

NFsim's compartment support ran compartment models wrong with no error, in ways
a narrower check kept missing. The vendored NFsim carries upstream's fixes for
every case GH #1067 listed (RuleWorld/nfsim#106, #108, #109, #110), and
BioNetGen 2.9.4 writes NumberPerQuantityUnit into the XML
(RuleWorld/bionetgen#348). On 1c45c85 NFsim still ran other compartment models
wrong:

* a species-level compartment on a pattern (``@PM:L().R()``) was read as the
  compartment of every molecule, so on a complex that spans a membrane NFsim
  counted the wrong species, and a rule written with such a prefix never fired;
* species transport (``@PM:R() -> @EM:R()``) left a bound partner in the old
  compartment, and molecule transport moved a molecule bound to one in a
  compartment its new one does not touch, which BNG does not;
* NumberPerQuantityUnit multiplied zero-order synthesis, which BNG's network
  does not do;
* zero-order synthesis into two compartments ran at one compartment's volume,
  where BNG applies none.

Reported upstream as RuleWorld/nfsim#184 (the first two) and
RuleWorld/nfsim#185 (the last two), both fixed in v2.0.2: with the refusal
lifted, the vendored NFsim runs each of those cases as BNG's network does
(test_with_the_refusal_lifted_nfsim_runs_these_as_bng_does).

NfsimSession and Simulator(method='nf') still refuse every model that declares
compartments, naming them, until a change of its own lifts the refusal after
the checks scripts/NFSIM_VENDORING.md lists. #854's zero-order volume refresh is
still tested through the core NfsimSimulator (test_nfsim_session.py,
test_nfsim_rate_refresh.py).
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ModelError
from bngsim import _network_free_checks as checks
from bngsim._network_free_checks import compartments

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False),
    reason="NFsim not compiled in",
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"

COMPARTMENT_MODELS = [
    ("pattern_compartment_observable.xml", "'EC', 'PM', 'CP'"),
    ("pattern_compartment_rule.xml", "'EC', 'PM', 'CP'"),
    ("pattern_compartment_synthesis.xml", "'EC'"),
    ("compartment_bimolecular_size2.xml", "'EC'"),
    ("compartment_created_molecule.xml", "'EC', 'PM', 'CP'"),
    ("molecule_compartment_degradation.xml", "'EC', 'PM', 'CP'"),
    ("compartment_species_prefix.xml", "'EC', 'PM', 'CP'"),
    ("compartment_transport_bound.xml", "'EC', 'PM', 'CP', 'EM', 'EN'"),
    ("compartment_npqu_zero_order.xml", "'EC'"),
    ("compartment_synthesis_two_compartments.xml", "'EC', 'PM', 'CP'"),
    ("zero_order_switchable_rate_compartment.xml", "'c'"),
    ("compartment_test/simple_compartment_system.xml", None),
]


@pytest.mark.parametrize("fixture, names", COMPARTMENT_MODELS)
def test_the_session_refuses_a_compartment_model(fixture, names):
    named = rf"compartments {names}\)" if names else "compartments "
    match = (
        rf"cannot run a compartment model \({named}.*NFsim still runs such models wrong "
        r"without an error.*where BioNetGen applies none\. Simulate the network"
    )
    with pytest.raises(ModelError, match=match):
        bngsim.NfsimSession(str(DATA / fixture))


@pytest.mark.parametrize("fixture, names", COMPARTMENT_MODELS)
def test_the_simulator_refuses_a_compartment_model(fixture, names, simple_decay_net):
    m = bngsim.Model.from_net(str(simple_decay_net))
    with pytest.raises(ModelError, match="cannot run a compartment model"):
        bngsim.Simulator(m, method="nf", xml_path=str(DATA / fixture))


def test_a_model_without_compartments_runs():
    xml = DATA / "zero_order_switchable_rate.xml"
    assert compartments(xml) == []
    bngsim.NfsimSession(str(xml)).destroy()


def test_with_the_refusal_lifted_nfsim_runs_these_as_bng_does(monkeypatch):
    """With the refusal lifted, the vendored NFsim runs each of these models as
    BNG's network does (the fixtures' headers give both sides). On 1c45c85 it
    ran each one wrong:

    * L in EC bound to R on PM is a PM species. BNG counts 200 under
      ``@PM:L().R()`` and ``@PM:L()``, and 0 under ``@EC:L()``; NFsim counted
      0, 0 and 200, and ``@PM:L(r!1).R(l!1) -> ...`` never fired (LR 3.7 at
      t = 20 on BNG's network, 200 on NFsim).
    * ``@PM:R() -> @EM:R()`` takes the bound L into EN (L in EN equals R in
      EM), where NFsim left it in EC; BNG rejects ``Q()@PM -> Q()@EM`` for a Q
      bound to K in EC (Q in EM stays 0), where NFsim moved it.
    * NumberPerQuantityUnit 3 leaves zero-order synthesis at its rate (A 100 at
      t = 10), where NFsim tripled it.
    * Zero-order synthesis into EC and CP runs with no volume (C 25), where
      NFsim applied EC's, 4.

    When this fails, a refresh has brought one of those faults back."""
    monkeypatch.setattr(checks, "refuse_nfsim_compartments", lambda _: None)

    def counts(name: str, seed: int, t_end: float) -> dict[str, float]:
        with bngsim.NfsimSession(str(DATA / f"{name}.xml")) as s:
            s.initialize(seed=seed)
            if t_end:
                s.step_to(t_end)
            return dict(zip(s.get_observable_names(), s.get_observable_values(), strict=True))

    prefix = counts("compartment_species_prefix", 1, 0.0)
    assert (prefix["SLRpm"], prefix["MLpm"], prefix["SLec"]) == (200, 200, 0)

    # Counts at t = 10 or 20: the mean of three seeds, within 5 SE of BNG's
    # value, each count taken as Poisson.
    def mean(name: str, obs: str, t_end: float) -> float:
        return float(np.mean([counts(name, seed, t_end)[obs] for seed in (1, 2, 3)]))

    assert mean("compartment_species_prefix", "LR", 20.0) == pytest.approx(
        3.7, abs=5 * math.sqrt(3.7 / 3)
    )

    for seed in (1, 2, 3):
        moved = counts("compartment_transport_bound", seed, 20.0)
        assert moved["Len"] == moved["Rem"] > 0
        assert moved["Qem"] == 0

    for name, obs, bng in (
        ("compartment_npqu_zero_order", "Aec", 100.0),
        ("compartment_synthesis_two_compartments", "Cec", 25.0),
    ):
        assert mean(name, obs, 10.0) == pytest.approx(bng, abs=5 * math.sqrt(bng / 3))
