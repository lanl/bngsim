"""RuleMonkey's refusals of XML BNG2.pl does not write, each a ``ModelError``
that names what is wrong, from ``Simulator(method="rm")`` and
``RuleMonkeySession``.

RuleMonkey 3.14.3 loaded every one of these and said nothing. It read
``time()`` as 0 in a value it works out when it loads the model, made a seed
molecule with an undeclared component or state in its first declared state,
dropped the third of two declared components from a product, counted nothing
for an unknown quantity relation, and read out of bounds for a seed species of
an undeclared molecule type, which crashed or failed differently from seed to
seed. RuleMonkey 3.15.0 refuses each.

BNG2.pl refuses the models, so the test edits the XML it wrote for
``tests/data/nfsim/rm_counts_as_the_network.bngl``.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

STEM = (
    Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim" / "rm_counts_as_the_network"
)


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")

CLOCK = r"reads time\(\), but RuleMonkey fixes this value when it loads the model"
KMAKE = '<Parameter id="kmake" type="Constant" value="0.05" expr="0.05"/>'
FREE_L = '<Molecule id="S3_M1" name="L">'
SPECIES_H = r"species 'S6' \(H\(s~p,t~0\)\): "
D_X2 = '<Component id="RR4_PP1_M1_C2" name="x" state="1" numberOfBonds="0"/>'
SEED_H = '<Component id="S6_M1_C1" name="s" state="p" numberOfBonds="0"/>'


@pytest.mark.parametrize(
    ("text", "replacement", "expected"),
    [
        pytest.param(
            KMAKE,
            KMAKE.replace('value="0.05"', 'value="0.05*time()"'),
            r"parameter 'kmake' \(0\.05\*time\(\)\) " + CLOCK,
            id="time-in-a-parameter-value",
        ),
        pytest.param(
            KMAKE,
            KMAKE.replace('expr="0.05"', 'expr="0.05*time()"'),
            r"parameter 'kmake' expr \(0\.05\*time\(\)\) " + CLOCK,
            id="time-in-a-parameter-expression",
        ),
        pytest.param(
            '<RateConstant value="kmake"/>',
            '<RateConstant value="kmake*time()"/>',
            r"rule 'RR\d+' \(R_make\): rate constant \(kmake\*time\(\)\) " + CLOCK,
            id="time-in-a-rate-constant",
        ),
        pytest.param(
            'concentration="100" name="L(r)"',
            'concentration="100+time()" name="L(r)"',
            r"species 'S3' \(L\(r\)\): amount \(100\+time\(\)\) " + CLOCK,
            id="time-in-a-seed-amount",
        ),
        pytest.param(
            FREE_L,
            FREE_L.replace('"L"', '"Zed"'),
            r"species 'S3' \(L\(r\)\): molecule 'S3_M1' is of type 'Zed', which the model does "
            r"not declare",
            id="seed-of-an-undeclared-type",
        ),
        pytest.param(
            SEED_H,
            SEED_H.replace('name="s"', 'name="q"'),
            SPECIES_H + r"molecule 'S6_M1' has a component 'q', which molecule type 'H' does not "
            r"declare",
            id="seed-with-an-undeclared-component",
        ),
        pytest.param(
            SEED_H,
            SEED_H.replace('state="p"', 'state="9"'),
            SPECIES_H + r"molecule 'S6_M1' gives component 's' the state '9', but molecule type "
            r"'H' declares only s~p~u",
            id="seed-with-an-undeclared-state",
        ),
        pytest.param(
            D_X2 + "\n",
            D_X2 + "\n" + D_X2.replace("_C2", "_C3") + "\n",
            r"rule 'RR4' \(R_repeat\): <Add id=\"RR4_PP1_M1\"> makes D with 3 components "
            r"D\(x\), and its type declares 2",
            id="product-with-a-component-too-many",
        ),
        pytest.param(
            'relation="&lt;" quantity="1"',
            'relation="!=" quantity="1"',
            r"observable 'O2' \(NoR\): unknown quantity relation '!='",
            id="unknown-quantity-relation",
        ),
    ],
)
def test_a_model_bng2_does_not_write_is_refused(tmp_path, text, replacement, expected):
    xml = STEM.with_suffix(".xml").read_text()
    assert text in xml
    path = tmp_path / "edited.xml"
    path.write_text(xml.replace(text, replacement, 1))
    match = "RuleMonkey cannot read this BNG XML: " + expected
    with pytest.raises(ModelError, match=match):
        bngsim.Simulator(
            bngsim.Model.from_net(str(STEM.with_suffix(".net"))), method="rm", xml_path=str(path)
        )
    with pytest.raises(ModelError, match=match):
        bngsim.RuleMonkeySession(str(path))
