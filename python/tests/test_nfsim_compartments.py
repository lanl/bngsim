"""GH #1067, #519: NFsim refuses a compartment model.

NFsim's compartment support ran compartment models wrong with no error, in ways
a narrower check kept missing. The vendored NFsim now carries upstream's fixes
for every case GH #1067 listed (RuleWorld/nfsim#106, #108, #109, #110), and
BioNetGen 2.9.4 writes NumberPerQuantityUnit into the XML
(RuleWorld/bionetgen#348). Each of those cases agrees with BNG's network on
1c45c85, but NFsim still runs other compartment models wrong
(test_what_the_compartment_refusal_keeps_out):

* a species-level compartment on a pattern (``@PM:L().R()``) is read as the
  compartment of every molecule, so on a complex that spans a membrane NFsim
  counts the wrong species, and a rule written with such a prefix never fires;
* species transport (``@PM:R() -> @EM:R()``) leaves a bound partner in the old
  compartment, and molecule transport moves a molecule bound to one in a
  compartment its new one does not touch, which BNG does not;
* NumberPerQuantityUnit multiplies zero-order synthesis, which BNG's network
  does not do;
* zero-order synthesis into two compartments runs at one compartment's volume,
  where BNG applies none.

Reported upstream as RuleWorld/nfsim#184 (the first two) and
RuleWorld/nfsim#185 (the last two).

So NfsimSession and Simulator(method='nf') still refuse every model that
declares compartments, naming them. #854's zero-order volume refresh is still
tested through the core NfsimSimulator (test_nfsim_session.py,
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


def test_what_the_compartment_refusal_keeps_out(monkeypatch):
    """With the refusal lifted, the vendored NFsim still runs these models wrong,
    each against BNG's network (the fixtures' headers give both sides):

    * L in EC bound to R on PM is a PM species. NFsim counts it 0 under
      ``@PM:L().R()`` and ``@PM:L()``, and 200 under ``@EC:L()``; BNG counts 200,
      200 and 0. ``@PM:L(r!1).R(l!1) -> ...`` never fires (LR 3.7 at t = 20 on
      BNG's network).
    * ``@PM:R() -> @EM:R()`` leaves the bound L in EC, where BNG takes it into EN
      (L in EN equals R in EM); ``Q()@PM -> Q()@EM`` moves a Q bound to K in EC,
      a reaction BNG rejects (Q in EM stays 0).
    * NumberPerQuantityUnit 3 triples zero-order synthesis (BNG: A 100 at t = 10).
    * Zero-order synthesis into EC and CP runs at EC's volume, 4 (BNG: C 25).

    When this fails, run NFsim against BNG's network on these fixtures and on
    #1067's cases (scripts/NFSIM_VENDORING.md): the refusal may go."""
    monkeypatch.setattr(checks, "refuse_nfsim_compartments", lambda _: None)

    def counts(name: str, seed: int, t_end: float) -> dict[str, float]:
        with bngsim.NfsimSession(str(DATA / f"{name}.xml")) as s:
            s.initialize(seed=seed)
            if t_end:
                s.step_to(t_end)
            return dict(zip(s.get_observable_names(), s.get_observable_values(), strict=True))

    prefix = counts("compartment_species_prefix", 1, 0.0)
    assert (prefix["SLRpm"], prefix["MLpm"], prefix["SLec"]) == (0, 0, 200)  # BNG: 200, 200, 0
    assert counts("compartment_species_prefix", 1, 20.0)["LR"] == 200  # BNG: 3.7

    moved = counts("compartment_transport_bound", 1, 20.0)
    assert moved["Len"] == 0 < moved["Rem"]  # BNG: Len == Rem
    assert moved["Qem"] > 0  # BNG: 0

    # Poisson counts at t = 10: the mean of three seeds, within 5 SE of NFsim's rate.
    def mean(name: str, obs: str) -> float:
        return float(np.mean([counts(name, seed, 10.0)[obs] for seed in (1, 2, 3)]))

    for name, obs, nfsim in (
        ("compartment_npqu_zero_order", "Aec", 300.0),  # BNG: 100
        ("compartment_synthesis_two_compartments", "Cec", 100.0),  # BNG: 25
    ):
        assert mean(name, obs) == pytest.approx(nfsim, abs=5 * math.sqrt(nfsim / 3))
