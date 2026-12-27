"""A parameter change on ``method="rm"`` reaches a derived parameter written
with an operator BNG2.pl takes and ExprTk does not: ``**``, ``!``, ``~``, ``~=``.

BNG2.pl copies those operators into the XML's ``<Parameter expr=>``.
RuleMonkey 3.14.3 dropped the ones its evaluator refuses, so such a parameter,
and every rate and seed amount that reads it, kept the value it was loaded
with, with no error: in ``tests/data/nfsim/rm_param_operators.bngl`` a
``RuleMonkeySession``'s ``set_param("k", 3)`` left ``chain = 10*k**2`` at 10
where BNG2.pl gives 90. RuleMonkey 3.15.0 reads them as BNG2.pl does, and
refuses a change that reaches an expression it still cannot evaluate.

The values at k = 3 are the ones BNG2.pl 2.9.6 writes for the fixture with
``k 3``.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ParameterError, SimulationError

XML = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim" / "rm_param_operators.xml"

# parameter -> its value at k = 1, as loaded, and at k = 3
VALUES = {
    "sq": (1, 9),
    "nt": (3, 0),
    "ne": (7, 5),
    "n": (0, 1),
    "chain": (10, 90),
    "mr": (0.13232664, 0.12429472),
}
# The fixture's network, with the operators Model.from_net takes. BNG2.pl writes
# the model's own there, and Model.from_net refuses them.
NET = """begin parameters
    1 k              1  # Constant
    2 sq             k^2  # ConstantExpression
    3 nt             3*not(k>1)  # ConstantExpression
    4 ne             if((k!=1),5,7)  # ConstantExpression
    5 n              not(k==1)  # ConstantExpression
    6 chain          10*sq  # ConstantExpression
    7 mr             mratio(2.5,0.3,(20*k))  # ConstantExpression
    8 _InitialConc1  5*(k^2)  # ConstantExpression
end parameters
begin species
    1 A() 10
    2 B() _InitialConc1
end species
begin reactions
    1 0 1 chain #R_birth
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""
SEEDS = range(1, 21)


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")


def _check_values(session: bngsim.RuleMonkeySession, k: int) -> None:
    assert session.get_parameter("k") == k
    for name, at in VALUES.items():
        # BNG2.pl writes 8 significant digits.
        want = at[k == 3]
        assert session.get_parameter(name) == pytest.approx(want, rel=1e-7, abs=1e-12), name


@pytest.mark.parametrize("live", [False, True], ids=["before-initialize", "live"])
def test_a_session_change_reaches_every_operator(live):
    with bngsim.RuleMonkeySession(str(XML)) as session:
        if live:
            session.initialize(seed=1)
        _check_values(session, 1)
        session.set_param("k", 3)
        _check_values(session, 3)
        session.clear_param_overrides()
        _check_values(session, 1)
        session.set_params({"k": 3})
        _check_values(session, 3)


def _check_counts(a: list[float], b: list[float]) -> None:
    """10 A and 5*k**2 B to start, and A made at chain = 10*k**2: at k = 3 and
    t = 1, 45 B and 10 + Poisson(90) A."""
    assert set(b) == {45.0}
    assert statistics.fmean(a) == pytest.approx(100, abs=5 * math.sqrt(90 / len(a)))


def test_a_session_runs_at_the_changed_rate_and_seed_amount():
    """RuleMonkey 3.14.3 ran at chain = 10 from 5 B: 20 A at t = 1."""
    ends = []
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_param("k", 3)
        for seed in SEEDS:
            session.initialize(seed=seed)
            ends.append(session.simulate(0.0, 1.0, n_points=2).observables)
    _check_counts([float(o["Atot"][-1]) for o in ends], [float(o["Btot"][-1]) for o in ends])


def test_a_run_uses_the_models_changed_parameter(tmp_path):
    """``Simulator.run`` hands RuleMonkey the model's own value of each parameter
    that has moved, the derived ones with it, so this path never had the
    fault. The XML keeps BNG2.pl's operators."""
    path = tmp_path / "exprtk.net"
    path.write_text(NET)
    model = bngsim.Model.from_net(str(path))
    sim = bngsim.Simulator(model, method="rm", xml_path=str(XML))
    model.set_param("k", 3)
    model.reset()
    ends = [sim.run(t_span=(0, 1), n_points=2, seed=seed).observables for seed in SEEDS]
    _check_counts([float(o["Atot"][-1]) for o in ends], [float(o["Btot"][-1]) for o in ends])


@pytest.mark.parametrize("live", [False, True], ids=["before-initialize", "live"])
def test_a_change_that_reaches_a_parameter_with_no_value_is_refused(tmp_path, live):
    """ExprTk does not read the number 1D3. RuleMonkey 3.14.3 took the change
    and left sq at 1. The refusal names the parameter, and leaves the
    parameters, and a live session, as they were."""
    text = XML.read_text()
    assert text.count('expr="k**2"') == 1
    path = tmp_path / "no_value.xml"
    path.write_text(text.replace('expr="k**2"', 'expr="1D3*k"'))
    with bngsim.RuleMonkeySession(str(path)) as session:
        if live:
            session.initialize(seed=1)
        refused = r"parameter 'sq' \(1D3\*k\) depends on an overridden parameter and cannot be"
        with pytest.raises(ParameterError, match=refused):
            session.set_param("k", 3)
        _check_values(session, 1)
        assert session.initialized is live


def test_a_run_is_refused_where_a_change_reaches_a_parameter_with_no_value(tmp_path):
    """The run is refused by name where the XML has such a parameter and the
    network does not, so that the model holds no value of it to hand over. The
    simulator runs again once the change is taken back."""
    line = "    3 nt             3*not(k>1)  # ConstantExpression\n"
    assert line in NET
    (tmp_path / "m.net").write_text(NET.replace(line, ""))
    text = XML.read_text()
    assert text.count('expr="3*(!(k&gt;1))"') == 1
    (tmp_path / "m.xml").write_text(text.replace('expr="3*(!(k&gt;1))"', 'expr="1D3*k"'))
    model = bngsim.Model.from_net(str(tmp_path / "m.net"))
    sim = bngsim.Simulator(model, method="rm", xml_path=str(tmp_path / "m.xml"))
    model.set_param("k", 3)
    with pytest.raises(
        SimulationError, match=r"parameter 'nt' \(1D3\*k\) depends on an overridden"
    ):
        sim.run(t_span=(0, 1), n_points=2, seed=1)
    model.set_param("k", 1)
    assert sim.run(t_span=(0, 1), n_points=2, seed=1).observables["Btot"][-1] == 5
