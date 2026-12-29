"""RuleMonkey: a function whose ``<Expression>`` holds more than text is refused.

bngsim checks each function's expression for the operators BNG2.pl and the
engine read differently (``-2^k`` is ``-(2^k)`` to one and ``(-2)^k`` to the
other) before RuleMonkey loads the XML. It read the expression's text up to
the first ``<`` and expected the end tag there. With a comment after the text,
or the text in a CDATA section, it found something else and passed the file on
unchecked: RuleMonkey's reader takes both, and ran ``20+(-2^k)`` at its own
reading with no message. BNG2.pl writes neither.

Outside ``test_nfsim*.py``: the Windows NFsim leg does not build RuleMonkey.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
XML = DATA / "xml_layout.xml"
WRITTEN = "<Expression> 3*A_left </Expression>"

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)


def _with_expression(tmp_path: Path, body: str) -> str:
    text = XML.read_text()
    assert text.count(WRITTEN) == 1
    path = tmp_path / "m.xml"
    path.write_text(text.replace(WRITTEN, f"<Expression>{body}</Expression>"))
    return str(path)


def _f_at_0(xml: str, **params) -> float:
    with bngsim.RuleMonkeySession(xml) as session:
        for name, value in params.items():
            session.set_param(name, value)
        session.initialize(seed=1)
        result = session.simulate(0, 1, 2)
        return float(result.expressions[0][list(result.expression_names).index("f")])


def test_plain_text_is_read_and_checked(tmp_path):
    assert _f_at_0(_with_expression(tmp_path, " 3*A_left ")) == 6000.0
    assert _f_at_0(_with_expression(tmp_path, "20+((-2)^k)+0*(5%3)"), k=2.0) == 24.0
    with pytest.raises(ModelError, match="'f'"):
        _f_at_0(_with_expression(tmp_path, "20+(-2^k)+0*(5%3)"), k=2.0)


@pytest.mark.parametrize(
    "body",
    [
        "20+(-2^k)+0*(5%3)<!-- c -->",
        "<![CDATA[20+(-2^k)+0*(5%3)]]>",
        "<!-- c -->20+(-2^k)+0*(5%3)",
        "3*A_left<!-- c -->",
        "3*A_left<?x y?>",
    ],
    ids=["comment after", "CDATA", "comment before", "comment, plain", "instruction"],
)
def test_an_expression_holding_more_than_text_is_refused_by_name(tmp_path, body):
    with pytest.raises(ModelError, match=r"function 'f'.*<Expression>.*plain text"):
        bngsim.RuleMonkeySession(_with_expression(tmp_path, body))


def test_simulator_refuses_it_too(tmp_path):
    xml = _with_expression(tmp_path, "3*A_left<!-- c -->")
    model = bngsim.Model.from_net(str(DATA / "xml_layout.net"))
    with pytest.raises(ModelError, match=r"function 'f'.*<Expression>"):
        bngsim.Simulator(model, method="rm", xml_path=xml).run(t_span=(0, 1), n_points=2, seed=1)
