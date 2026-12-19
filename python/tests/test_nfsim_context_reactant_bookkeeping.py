"""NFsim counts a reactant the rule does not change once per complex, with
``block_same_complex_binding=False`` too.

BioNetGen counts a reactant pattern the rule does not change once per complex:
every match in one complex gives the same reaction. NFsim's ``ReactionClass``
counts it that way only while the System tracks complexes, and under
``-no-bscb`` (``block_same_complex_binding=False``) the reader turned tracking
on only for a Species observable or a pattern that needs it. Without either,
NFsim counted each match, so a complex holding the pattern twice gave the rule
twice the rate. bngsim carries a fix (bngsim/carry-context-reactant-bookkeeping
in ``scripts/vendor_nfsim.py``) that turns tracking on for a rule with such a
reactant.

In ``tests/data/nfsim/context_reactant_twice_in_a_complex.bngl`` four hubs hold
two catalysts C each and two C are free. ``C() + S(s~0) -> C() + S(s~1)`` does
not change C, so the network counts the six complexes that hold a C: each S
flips to s~1 at a = 6 k1 and back at kb on its own, and an S that starts in s~0
is in s~0 at t with probability (kb + a exp(-(a + kb) t)) / (a + kb), 30 of
them 16.36 at t = 4. Counted per match, a = 10 k1 and 12.01. RuleMonkey gives
16.24 over seeds 1-300 with either setting. ``..._second_...`` writes C second in
the rule, so the reader has to look past the first reactant to find it.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

K1, KB, T_END, N_S = 0.05, 0.3, 4.0, 30
SEEDS = 200


def _p0(a: float) -> float:
    """Probability that an S that starts in s~0 is in s~0 at T_END."""
    return (KB + a * math.exp(-(a + KB) * T_END)) / (a + KB)


@pytest.mark.parametrize("bscb", [True, False], ids=["bscb", "no_bscb"])
@pytest.mark.parametrize(
    "stem", ["context_reactant_twice_in_a_complex", "context_reactant_second_twice_in_a_complex"]
)
def test_nfsim_counts_a_context_reactant_once_per_complex(
    data_dir: Path, stem: str, bscb: bool
) -> None:
    """S0 at t = 4 against the network's six complexes. The ``bscb`` cases are
    controls: they track complexes anyway."""
    xml = str(data_dir / "nfsim" / f"{stem}.xml")
    total = 0.0
    for seed in range(1, SEEDS + 1):
        with bngsim.NfsimSession(xml, block_same_complex_binding=bscb) as session:
            session.initialize(seed)
            session.step_to(T_END)
            values = dict(
                zip(session.get_observable_names(), session.get_observable_values(), strict=True)
            )
            total += values["S0"]
    p = _p0(6 * K1)
    assert total == pytest.approx(SEEDS * N_S * p, abs=5 * math.sqrt(SEEDS * N_S * p * (1 - p)))


def test_nfsim_tracking_complexes_leaves_same_complex_binding_to_the_flag(data_dir: Path) -> None:
    """Control. In ``context_reactant_beside_same_complex_binding.bngl`` the one
    P.Q complex can bind its own P(x) and Q(y) only if same-complex binding is
    allowed, beside a rule with a context reactant, for which NFsim now tracks
    complexes under ``block_same_complex_binding=False``. The bond forms at
    kon = 1 there, and never with the flag on."""
    xml = str(data_dir / "nfsim" / "context_reactant_beside_same_complex_binding.xml")
    for bscb, bound in ((True, 0.0), (False, 1.0)):
        for seed in (1, 2, 3):
            with bngsim.NfsimSession(xml, block_same_complex_binding=bscb) as session:
                session.initialize(seed)
                session.step_to(20.0)
                values = dict(
                    zip(
                        session.get_observable_names(),
                        session.get_observable_values(),
                        strict=True,
                    )
                )
                assert values["Bound"] == bound
