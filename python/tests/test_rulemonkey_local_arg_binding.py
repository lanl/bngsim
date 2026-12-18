"""RuleMonkey 3.14.3 on a local function's arguments and on a parameter it
cannot evaluate, each checked against BNG2.pl.

- A function called at two tags under one argument name reads each tag.
  ``k*f1(x)*f1(y)`` with ``f1(x)`` declared reads ``f1(y)`` at ``y``, as
  BioNetGen 2.9.6 does. RuleMonkey 3.14.2 read it at ``x``, as BioNetGen 2.9.5
  and earlier do (RuleWorld/bionetgen#376): 441.3 bound at t = 2 where the
  2.9.6 network binds 615.4.
- An observable read through an argument that names no tag (``nA(1)``) is
  refused when RuleMonkey reads the XML. BioNetGen reads ``SA(1)`` in species
  1 of its network; RuleMonkey 3.14.2 read it at the law's other tag and bound
  282.5 where the network binds 444.4.
- A ``<Parameter value=>`` RuleMonkey cannot evaluate, or a cycle among
  parameters, is refused when it reads the XML. RuleMonkey 3.14.2 ran such a
  parameter at 0, so the rule never fired, with at most a line on stderr.
  BNG2.pl refuses both, so the test writes them into a copy of the XML.
- So is a parameter that evaluates to NaN, which BNG2.pl writes for
  ``k^0.5`` at ``k = -1``. RuleMonkey refused it before 3.14.3 too, but
  bngsim passed the refusal on as a bare RuntimeError, not a ModelError.

The fixtures are in ``tests/data/nfsim/`` and were written by BioNetGen
2.9.6; their headers give the rates.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
BY_POSITION = DATA / "rm_local_arg_by_position"
UNTAGGED = DATA / "rm_untagged_argument_read"

SEEDS = range(1, 6)
# The bound count at t = 2 of 1000 A's and 1000 B's binding at 8k per pair,
# k = 1e-4, from the network's ODE: 1000 - 1000/(1 + 1000*8e-4*2).
BOUND = 1000 - 1000 / (1 + 1000 * 8e-4 * 2)  # 615.4
# One run's sd, rounded up from 20 seeds on RuleMonkey 3.14.3 (10.7).
BOUND_SD = 11.0


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")


def _simulator(stem: Path, xml: Path | None = None) -> bngsim.Simulator:
    model = bngsim.Model.from_net(str(stem.with_suffix(".net")))
    return bngsim.Simulator(model, method="rm", xml_path=str(xml or stem.with_suffix(".xml")))


def test_the_network_binds_each_pair_at_8k():
    """The oracle: BioNetGen 2.9.6's network for the fixture, run as an ODE."""
    model = bngsim.Model.from_net(str(BY_POSITION.with_suffix(".net")))
    ab = bngsim.Simulator(model, method="ode").run(t_span=(0, 2), n_points=2).observables["AB"]
    assert float(ab[-1]) == pytest.approx(BOUND, rel=1e-6)


def test_a_function_called_at_two_tags_reads_each_tag():
    """f1 is 2 at an A and 4 at a B, so the network binds at k*2*4 = 8k.
    RuleMonkey 3.14.2 read f1(y) at x and bound at 4k: 441.3 at t = 2, 174
    below the network's 615.4, where this test allows the mean 24.6."""
    bound = [
        float(_simulator(BY_POSITION).run(t_span=(0, 2), n_points=2, seed=s).observables["AB"][-1])
        for s in SEEDS
    ]
    assert statistics.fmean(bound) == pytest.approx(
        BOUND, abs=5 * BOUND_SD / math.sqrt(len(SEEDS))
    )
    with bngsim.RuleMonkeySession(str(BY_POSITION.with_suffix(".xml"))) as session:
        session.initialize(seed=1)
        ab = float(session.simulate(0.0, 2.0, n_points=2).observables["AB"][-1])
    assert ab == pytest.approx(BOUND, abs=5 * BOUND_SD)


def test_an_observable_read_at_an_argument_naming_no_tag_is_refused():
    """R1 calls nA(1). RuleMonkey 3.14.2 ran it at 2k where the network binds
    at 4k, with no error; 3.14.3 refuses it in the simulator and the session."""
    expected = (
        r"\(R1\) has a rate law that reads SA\(x\) in function 'nA', "
        r"whose argument names no tag"
    )
    with pytest.raises(ModelError, match=expected):
        _simulator(UNTAGGED)
    with pytest.raises(ModelError, match=expected):
        bngsim.RuleMonkeySession(str(UNTAGGED.with_suffix(".xml")))


def _with_parameters(tmp_path: Path, name: str, replacement: str) -> Path:
    """A copy of the by-position fixture's XML with k's element replaced."""
    text = BY_POSITION.with_suffix(".xml").read_text()
    element = '<Parameter id="k" type="Constant" value="0.0001" expr="1e-4"/>'
    assert text.count(element) == 1
    path = tmp_path / f"{name}.xml"
    path.write_text(text.replace(element, replacement))
    return path


@pytest.mark.parametrize(
    ("name", "replacement", "expected"),
    [
        pytest.param(
            "undefined",
            '<Parameter id="k" type="Constant" value="0.0001*foo"/>',
            r"parameter 'k' \(0\.0001\*foo\) cannot be evaluated: .*Undefined symbol: 'foo'",
            id="undefined-symbol",
        ),
        pytest.param(
            "cycle",
            '<Parameter id="k" type="Constant" value="k2"/>\n'
            '      <Parameter id="k2" type="Constant" value="k"/>',
            r"parameter 'k' \(k2\) depends on itself: k -> k2 -> k",
            id="cycle",
        ),
        pytest.param(
            "nan",
            '<Parameter id="kneg" type="Constant" value="-1" expr="-1"/>\n'
            '      <Parameter id="k" type="Constant" value="NaN" expr="kneg^0.5"/>',
            r"parameter 'k' \(kneg\^0\.5\) evaluates to NaN$",
            id="nan",
        ),
    ],
)
def test_a_parameter_rulemonkey_cannot_evaluate_is_refused(tmp_path, name, replacement, expected):
    """RuleMonkey 3.14.2 loaded k as 0 in the first two, and the rule never
    fired: AB stayed 0. It refused the third, which bngsim raised as a bare
    RuntimeError. 3.14.3 refuses all three, which bngsim raises as a
    ModelError, in the simulator and the session."""
    xml = _with_parameters(tmp_path, name, replacement)
    match = "RuleMonkey cannot read this BNG XML: " + expected
    with pytest.raises(ModelError, match=match):
        _simulator(BY_POSITION, xml)
    with pytest.raises(ModelError, match=match):
        bngsim.RuleMonkeySession(str(xml))
