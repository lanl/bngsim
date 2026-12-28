"""RuleMonkey refuses a table function BNG2.pl wrote with a table missing.

The twin of test_nfsim_repeated_table_lookups.py, which says what BNG2.pl
writes, for ``method="rm"`` and ``RuleMonkeySession``: a second ``tfun()``
written ``0.0`` and a ``tfun()`` written as a rule's rate ran on the wrong
values with no message, and are refused when the simulator or session is
built. RuleMonkey refuses two placeholders in one expression itself.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
TWO = DATA / "tfun_two_calls"
SPLIT = DATA / "tfun_split_calls"
IF_BRANCHES = DATA / "tfun_if_branches.xml"
AS_RATE = DATA / "tfun_as_rate.xml"

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)

_BESIDE = r"holds a 0\.0 beside\s+the table: 'f'.*write 0 for a 0\.0"
_RATE = r"tfun\(\) outside a function.*'_rateLaw1'.*give the rule f\(\)"


@pytest.mark.parametrize(
    ("xml", "message"), [(IF_BRANCHES, _BESIDE), (AS_RATE, _RATE)], ids=["if", "rate"]
)
def test_rulemonkey_refuses_the_other_two_shapes(xml, message):
    with pytest.raises(ModelError, match="RuleMonkey.*" + message):
        bngsim.RuleMonkeySession(str(xml))
    model = bngsim.Model.from_net(str(TWO.with_suffix(".net")))
    with pytest.raises(ModelError, match="RuleMonkey.*" + message):
        bngsim.Simulator(model, method="rm", xml_path=str(xml))


def test_rulemonkey_still_gives_its_own_refusal_of_two_calls():
    with pytest.raises(ModelError, match=r"2 tfun\(\) calls in one expression"):
        bngsim.RuleMonkeySession(str(TWO.with_suffix(".xml")))


def test_rulemonkey_runs_one_function_per_table():
    with bngsim.RuleMonkeySession(str(SPLIT.with_suffix(".xml"))) as rm:
        rm.initialize(seed=1)
        rm.simulate(0, 100, n_points=2)
        assert abs(rm.get_molecule_count("B") - 11000.0) < 5 * 105


def test_a_table_function_typed_in_lower_case_is_refused_too(tmp_path):
    """RuleMonkey reads ``type="tfun"`` as a table function; NFsim does not."""
    text = IF_BRANCHES.read_text()
    assert text.count(' type="TFUN"') == 1
    path = tmp_path / "m.xml"
    path.write_text(text.replace(' type="TFUN"', ' type="tfun"'))
    with pytest.raises(ModelError, match="RuleMonkey.*" + _BESIDE):
        bngsim.RuleMonkeySession(str(path))


def test_the_label_names_both_spellings_of_the_method():
    with pytest.raises(ModelError, match=r"RuleMonkey \(method='rm' / 'nf_exact'\)"):
        bngsim.RuleMonkeySession(str(AS_RATE))
