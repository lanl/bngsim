"""A parameter change on ``method="rm"`` that reaches a derived parameter whose
value BNG2.pl and RuleMonkey work out differently is refused.

BNG2.pl writes each parameter into the XML as its text and its number. In
``tests/data/nfsim/rm_param_disagreement.bngl`` it counts a zero written ``0.0``
as true, so ``p if(x,c,7)`` is 5 there and 7 in RuleMonkey, and it has
``third*3 == 1`` for ``third 1/3``, which the eight digits in the XML do not.
RuleMonkey 3.15.0 left such a parameter at the number it was loaded with, with
no error: after ``set_param("c", 4)``, ``p`` was 5 and ``chain = 2*p``, a rate,
was 10, where BNG2.pl gives 4 and 8.

Where the two agree at the loaded values by chance, RuleMonkey does not find it
(third_party/rulemonkey/docs/model_semantics.md, "Parameter overrides").
"""

from __future__ import annotations

import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ParameterError, SimulationError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
XML = DATA / "rm_param_disagreement.xml"
NET = DATA / "rm_param_disagreement.net"
LOADED = {"x": 0, "c": 5, "e": 5, "u": 3, "p": 5, "chain": 10, "edge": 5, "w": 6}


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")
LIVE = pytest.mark.parametrize("live", [False, True], ids=["before-initialize", "live"])


def _refused(name: str, text: str) -> str:
    return re.escape(
        f"parameter '{name}' ({text}) depends on an overridden parameter and cannot be "
        "worked out: at the loaded parameters its expression gives 7 in RuleMonkey, and "
        'the XML has value="5"'
    )


P = _refused("p", "if(x,c,7)")
EDGE = _refused("edge", "if(((third*3)==1),e,7)")


def _values(session: bngsim.RuleMonkeySession) -> dict[str, float]:
    return {name: session.get_parameter(name) for name in LOADED}


def _rest(session: bngsim.RuleMonkeySession, live: bool) -> np.ndarray:
    if not live:
        session.initialize(seed=1)
    ran = session.simulate(0.0, 5.0, n_points=6).observables
    return np.column_stack([ran["Atot"], ran["Btot"]])


@LIVE
@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({"c": 4}, P),
        ({"x": 1}, P),
        ({"u": 6, "c": 4}, P),
        ({"e": 4}, EDGE),
        ({"third": 0.5}, EDGE),
    ],
    ids=lambda v: "+".join(v) if isinstance(v, dict) else "",
)
def test_a_session_refuses_the_change_and_sets_nothing(live, change, refused):
    """Not ``u`` either, which was set in the same call and reaches nothing the
    two read differently. The session then runs as one never asked."""
    with bngsim.RuleMonkeySession(str(XML)) as session:
        if live:
            session.initialize(seed=1)
        with pytest.raises(ParameterError, match=refused):
            session.set_params(change)
        if len(change) == 1:
            ((name, value),) = change.items()
            with pytest.raises(ParameterError, match=refused):
                session.set_param(name, value)
        assert _values(session) == LOADED
        assert session.initialized is live
        after = _rest(session, live)
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.initialize(seed=1)
        np.testing.assert_array_equal(after, _rest(session, live=True))


@LIVE
def test_a_session_takes_every_other_change(live):
    """One that reaches no such parameter, and one that says what it is."""
    with bngsim.RuleMonkeySession(str(XML)) as session:
        if live:
            session.initialize(seed=1)
        session.set_param("u", 6)
        assert _values(session) == LOADED | {"u": 6, "w": 12}
        session.set_params({"c": 4, "p": 4})
        assert _values(session) == LOADED | {"u": 6, "w": 12, "c": 4, "p": 4, "chain": 8}
        session.clear_param_overrides()
        assert _values(session) == LOADED


def test_a_run_refuses_the_change_until_the_model_says_what_it_is():
    """``Simulator.run`` hands RuleMonkey the parameters whose value in the
    model has moved. ``c`` moves, and bngsim's own ``p`` does not, since it reads
    ``0.0`` as RuleMonkey does."""
    model = bngsim.Model.from_net(str(NET))
    sim = bngsim.Simulator(model, method="rm", xml_path=str(XML))

    def run() -> np.ndarray:
        model.reset()
        ran = sim.run(t_span=(0, 5), n_points=6, seed=1).observables
        return np.column_stack([ran["Atot"], ran["Btot"]])

    loaded = run()
    model.set_param("c", 4)
    with pytest.raises(SimulationError, match=P):
        run()
    model.set_param("p", 4)
    told = run()
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_params({"c": 4, "p": 4})
        np.testing.assert_array_equal(told, _rest(session, live=False))
    assert not np.array_equal(told, loaded)

    model = bngsim.Model.from_net(str(NET))
    sim = bngsim.Simulator(model, method="rm", xml_path=str(XML))
    model.set_param("c", 4)
    model.set_param("c", 5)
    np.testing.assert_array_equal(run(), loaded)
