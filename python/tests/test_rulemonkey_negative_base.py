"""``method="rm"`` and ``RuleMonkeySession`` read a negative number raised to a
power in BioNetGen 2.9.3's XML as BNG2.pl means it.

BNG2.pl 2.9.3 leaves out the brackets and writes ``(-2)^k`` as ``-2^k``. In a
function's body and an energy pattern's energy, RuleMonkey 3.15.0 read that as
``-(2^k)`` with no error, so bngsim refused such an XML. RuleMonkey 3.15.1 reads
it as ``(-2)^k``, and the refusal is gone from RuleMonkey. (NFsim still reads it
the other way, and bngsim still refuses it there: test_bng2_operators.py.)

``tests/data/nfsim/rm_negative_base.xml`` is 2.9.3's. The reference is the
network BNG2.pl 2.9.7 writes for the same model, which keeps the brackets.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
XML = DATA / "rm_negative_base.xml"
NET = DATA / "rm_negative_base.net"

# k -> the rate at which D is made, 20+(-2)^k
MAKES = {2: 24, 4: 36}
T_END = 2.0
SEEDS = range(1, 41)


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")


def _model(k: int) -> bngsim.Model:
    model = bngsim.Model.from_net(str(NET))
    model.set_param("k", k)
    model.reset()
    return model


def _session_ends(k: int) -> list[bngsim.Result]:
    ends = []
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_param("k", k)
        for seed in SEEDS:
            session.initialize(seed=seed)
            ends.append(session.simulate(0.0, T_END, n_points=2))
    return ends


def _run_ends(k: int) -> list[bngsim.Result]:
    sim = bngsim.Simulator(_model(k), method="rm", xml_path=str(XML))
    return [sim.run(t_span=(0, T_END), n_points=2, seed=seed) for seed in SEEDS]


@pytest.mark.parametrize("k", sorted(MAKES))
@pytest.mark.parametrize("ends", [_session_ends, _run_ends], ids=["session", "run"])
def test_the_run_is_the_networks(ends, k):
    """The global function, the local one, which decides how fast C(s~1) is
    lost, and the energy, which decides how much AB forms."""
    results = ends(k)
    for result in results:
        assert set(result.expressions["makes"]) == {MAKES[k]}
    network = bngsim.Simulator(_model(k), method="ode").run(
        t_span=(0, T_END), n_points=2, rtol=1e-9, atol=1e-9
    )
    for name in ("AB", "C0", "C1", "Dtot"):
        want = float(network.observables[name][-1])
        got = [float(r.observables[name][-1]) for r in results]
        error = max(statistics.stdev(got), 1.0) / math.sqrt(len(got))
        assert abs(statistics.fmean(got) - want) < 5 * error, name


@pytest.mark.parametrize(
    ("written", "edited", "named"),
    [
        ("20+(-2^k)", "20+(-2^k)+1D3", r"function 'makes' \(20\+\(-2\^k\)\+1D3\)"),
        ('expression="4+(-1.5^k)"', 'expression="1D3+(-1.5^k)"', r"energy pattern 'EP1'"),
    ],
    ids=["function", "energy-pattern"],
)
def test_a_number_only_bng2_reads_is_refused_beside_one(tmp_path, written, edited, named):
    """BNG2.pl reads ``1D3`` as 1 and RuleMonkey does not read it, so it cannot
    tell where the power is. The refusal names the text it is in."""
    text = XML.read_text()
    assert text.count(written) == 1
    path = tmp_path / "m.xml"
    path.write_text(text.replace(written, edited))
    refused = rf"RuleMonkey cannot read this BNG XML: {named}.* cannot be evaluated: .*'1D3'"
    with pytest.raises(ModelError, match=refused):
        bngsim.RuleMonkeySession(str(path))
    with pytest.raises(ModelError, match=refused):
        bngsim.Simulator(_model(2), method="rm", xml_path=str(path))
