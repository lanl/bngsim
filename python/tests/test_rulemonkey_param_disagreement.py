"""A parameter change on ``method="rm"`` where BNG2.pl's XML and its ``.net`` do
not agree on a derived parameter, or the XML's eight digits are not enough.

BNG2.pl writes each parameter into the XML as its text and its number. In
``tests/data/nfsim/rm_param_disagreement.bngl`` it counts a zero written ``0.0``
as true, so ``p if(x,c,7)`` is 5 there, and it works from ``third`` = 1/3, for
which the XML has 0.33333333. RuleMonkey 3.15.1 refused a change that reached
such a parameter. 3.16.0 works it out as BNG2.pl does. The numbers here are
BNG2.pl's own, from ``setParameter`` and ``writeXML``.

run_network and bngsim's ``Model``, which read the ``.net``, count ``0.0`` as
false: ``p`` is 7 for them, whatever ``c`` is. A run is refused where the two hold a
parameter apart, from the start (test_network_free_model_parameters.py) or, here,
after a change: with ``set_param("c", 4)`` on a model, ``method="rm"`` would run on 4
and ``method="ode"`` on 7.
"""

from __future__ import annotations

import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ModelError, ParameterError, SimulationError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
NET = DATA / "rm_param_disagreement.net"
XML = DATA / "rm_param_disagreement.xml"
XML_295 = DATA / "rm_param_disagreement_bng295.xml"
LOADED = {
    **{"x": 0, "z": 0, "a": 2, "one": 1, "c": 5, "e": 5, "u": 3, "p": 5, "chain": 10, "y": 0},
    **{"via": 5, "both": 7, "not_x": 10, "off": 7, "and_c": 1, "and_one": 1, "big": 1},
    **{"third": 0.33333333, "sixth": 0.16666667, "edge": 5, "rest": 0, "mag": 1, "w": 6},
}
FUNCTIONS = ["f_p", "f_x", "f_edge", "f_mag"]


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")
LIVE = pytest.mark.parametrize("live", [False, True], ids=["before-initialize", "live"])


def _name(value: object) -> str | None:
    return "+".join(value) if isinstance(value, dict) else None


def _values(session: bngsim.RuleMonkeySession) -> dict[str, float]:
    return {name: session.get_parameter(name) for name in LOADED}


# What each change moves, by BNG2.pl 2.9.7. 2.9.6 gives the same.
CHANGES = [
    ({"c": 4}, {"p": 4, "chain": 8, "via": 4}),
    ({"x": 1}, {"y": 1}),
    ({"z": 1}, {"both": 5}),
    ({"a": 0}, {"and_c": 0, "and_one": 0}),
    ({"one": 3}, {}),
    ({"e": 4}, {"edge": 4}),
    ({"third": 0.5}, {"edge": 7, "rest": -0.5, "mag": 1.1666667}),
    ({"third": 0.3}, {"edge": 7, "rest": 0.1, "mag": 0.96666667}),
    ({"big": 1e9}, {}),
    ({"u": 6}, {"w": 12}),
    ({"u": 6, "c": 4}, {"p": 4, "chain": 8, "via": 4, "w": 12}),
    ({"c": 4, "z": 1}, {"p": 4, "chain": 8, "via": 4, "both": 4}),
    ({"c": 4, "p": 4}, {"chain": 8, "via": 4}),
]


@LIVE
@pytest.mark.parametrize(("change", "moved"), CHANGES, ids=_name)
def test_a_session_gives_what_bng2_gives(live, change, moved):
    """Every parameter, those the change does not reach among them. 3.15.1
    refused the changes of c, x, e and third."""
    with bngsim.RuleMonkeySession(str(XML)) as session:
        if live:
            session.initialize(seed=1)
        session.set_params(change)
        assert _values(session) == pytest.approx(LOADED | change | moved, rel=1e-7, abs=1e-12)
        session.clear_param_overrides()
        assert _values(session) == LOADED


@pytest.mark.parametrize(
    ("change", "moved"),
    [
        ({"c": 4}, {"p": 4, "chain": 8, "via": 4, "and_c": 4}),
        ({"a": 0}, {"and_c": 0, "and_one": 0}),
        ({"one": 3}, {"and_one": 3}),
    ],
    ids=_name,
)
def test_a_session_reads_and_as_the_bng2_that_wrote_the_xml(change, moved):
    """BNG2.pl 2.9.5 gives ``x && y`` the value of y. ``and_one`` is 1 at load
    either way, so only the version the XML names tells them apart."""
    loaded = LOADED | {"and_c": 5}
    with bngsim.RuleMonkeySession(str(XML_295)) as session:
        assert _values(session) == loaded
        session.set_params(change)
        assert _values(session) == pytest.approx(loaded | change | moved)


#: The parameters the XML and the model have two numbers for, with the model's.
APART = {"p": 7, "via": 7, "not_x": 11, "off": 5}


def _model(change: dict[str, float], *, unsaid: tuple[str, ...] = ()) -> bngsim.Model:
    """The model changed, and told what each of ``APART`` is but the *unsaid*."""
    model = bngsim.Model.from_net(str(NET))
    for name in APART.keys() - unsaid - change.keys():
        model.set_param(name, APART[name], force_override=True)
    model.set_params(change)
    return model


def _first_row(result: bngsim.Result) -> dict[str, float]:
    return {name: float(result.expressions[name][0]) for name in FUNCTIONS}


def _rm(model: bngsim.Model, xml: Path = XML) -> bngsim.Result:
    sim = bngsim.Simulator(model, method="rm", xml_path=str(xml))
    return sim.run(t_span=(0, 5), n_points=6, seed=1)


def _refused(name: str, text: str, ours: str, theirs: str) -> str:
    return re.escape(
        f"parameter '{name}' ({text}) reads a parameter the model has changed, and RuleMonkey "
        f"and the model do not agree on what it is now: {ours} in RuleMonkey, which reads it "
        f"as BNG2.pl does, and {theirs} in the model"
    )


@pytest.mark.parametrize(
    ("xml", "change", "refused"),
    [
        (XML, {"c": 4}, _refused("p", "if(x,c,7)", "4", "7")),
        (XML, {"z": 1}, _refused("both", "if((x&&z),c,7)", "5", "7")),
        (XML_295, {"one": 3}, _refused("and_one", "(a>1)&&one", "3", "1")),
    ],
    ids=["zero", "zero-that-does-not-show-at-load", "and"],
)
def test_a_run_is_refused_where_the_model_holds_another_number(xml, change, refused):
    """``method="ode"`` runs on the model's. On 3.15.1 the second and the third
    ran, with no error, on the model's number too, which is not BNG2.pl's."""
    model = _model(change, unsaid=("p",) if "c" in change else ())
    if xml == XML_295:
        model.set_param("and_c", 1, force_override=True)
    with pytest.raises(SimulationError, match=refused):
        _rm(model, xml)


def test_a_refused_run_leaves_the_simulator_usable():
    """Saying what the parameter is gets past it: BNG2.pl's number, or the
    model's own, which takes ``force_override`` since the model holds it."""
    model = _model({}, unsaid=("p",))
    sim = bngsim.Simulator(model, method="rm", xml_path=str(XML))

    def run() -> bngsim.Result:
        model.reset()
        return sim.run(t_span=(0, 5), n_points=6, seed=1)

    for change in ({}, {"c": 4}):
        model.set_params(change)
        with pytest.raises(SimulationError, match="parameter 'p'"):
            run()
    model.set_param("p", 4)
    assert _first_row(run())["f_p"] == 4
    model.set_param("p", 7, force_override=True)
    assert _first_row(run())["f_p"] == 7
    model.set_param("c", 5)
    np.testing.assert_array_equal(run().observables, _rm(_model({})).observables)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"x": 1},
        {"a": 0},
        {"e": 4},
        {"u": 6},
        {"third": 0.5},
        {"third": 0.3},
        {"third": 0.333333334},
        {"third": 0.33333333},
        {"third": 0.33333333, "big": 1e9},
        {"sixth": 0.16666667, "big": 1e9},
        {"third": 1 / 3, "big": 1e9},
        {"big": 1e9},
    ],
    ids=lambda c: "+".join(f"{k}={v:.10g}" for k, v in c.items()) or "none",
)
def test_a_function_reads_the_models_number(change):
    """``f_edge`` and ``f_mag`` turn on more than eight digits of ``third``. With
    3.15.1 they were 10 and 90 at ``big`` = 1e9, for 100 and 100. A model set to
    the XML's own eight digits has just those, as BNG2.pl has after
    ``setParameter("third",0.33333333)``: RuleMonkey takes that for no change."""
    model = _model(change)
    ode = bngsim.Simulator(model.clone(), method="ode").run(t_span=(0, 1), n_points=2)
    want = _first_row(ode)
    got = _first_row(_rm(model))
    # 1e-9: such a value is handed over one step of a double off, times 1e9 here.
    assert got == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize(
    ("off", "at_load", "f_x", "change", "want"),
    [
        ("if(x,(c/3),7)", "1.6666667", "if(((off*3)==c),100,10)", 1.6666667, 10),
        ("if((!x),c,7)", "7", "if((off==7),100,10)", 7, 100),
    ],
    ids=["eight-digits", "whole"],
)
def test_a_parameter_read_two_ways_set_to_the_xmls_number(
    tmp_path, off, at_load, f_x, change, want
):
    """The model starts ``off`` at its own number, 7 or 5, so what the XML rounds
    is not known from it. 1.6666667 is a rounded 5/3, and a function has to read
    what was set. 7 is itself."""
    for source, edits in (
        (NET, [("if((!x),c,7)", off), ("if(x,100,10)", f_x)]),
        (
            XML,
            [('value="7" expr="if((!x),c,7)"', f'value="{at_load}" expr="{off}"')]
            + [("if(x,100,10)", f_x)],
        ),
    ):
        text = source.read_text()
        for old, new in edits:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        (tmp_path / f"m{source.suffix}").write_text(text)
    model = bngsim.Model.from_net(str(tmp_path / "m.net"))
    for name in ("p", "via", "not_x"):
        model.set_param(name, APART[name], force_override=True)
    assert model.get_param("off") != change
    model.set_param("off", change)
    ode = bngsim.Simulator(model.clone(), method="ode").run(t_span=(0, 1), n_points=2)
    assert _first_row(ode)["f_x"] == want
    assert _first_row(_rm(model, tmp_path / "m.xml"))["f_x"] == want


def test_bng2s_numbers_for_those_functions():
    """run_network's, from BNG2.pl 2.9.7: the model's are the same."""
    for change, f_edge, f_mag in [
        ({}, 100, 100),
        ({"third": 0.3}, 10, 99.96666666667),
        ({"third": 0.33333333}, 10, 99.99999999667),
        ({"big": 1e9}, 100, 100),
    ]:
        row = _first_row(_rm(_model(change)))
        assert (row["f_edge"], row["f_mag"]) == pytest.approx((f_edge, f_mag), rel=1e-12)


def test_a_session_set_to_the_number_it_shows_does_not_move():
    """``get_parameter`` gives the XML's eight digits. Written back, they are no
    change, and the functions go on reading 1/3."""
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.set_param("third", session.get_parameter("third"))
        session.initialize(seed=1)
        assert session.evaluate("third*3 == 1") == 1
        assert session.evaluate("f_edge()") == 100
        assert _values(session) == LOADED


@LIVE
@pytest.mark.parametrize(
    ("changes", "moved"),
    [
        ([{"x": 0}], {"off": 5}),
        ([{"x": 1}, {"x": 0}], {"off": 5}),
        ([{"x": 0, "c": 4}], {"c": 4, "off": 4}),
        ([{"c": 4}, {"x": 0}], {"c": 4, "off": 4}),
    ],
    ids=["x=0", "x=1,x=0", "x=0+c=4", "c=4,x=0"],
)
def test_a_zero_written_with_a_point_is_false_once_set_to_0(live, changes, moved):
    """``x 0.0`` counts as true as loaded, and as false after ``x`` is set to 0,
    although that is the number it was loaded with. The values are those of
    BNG2.pl 2.9.7 after ``setParameter``. 3.16.0 left ``x`` true: ``p`` was 5,
    and 4 with ``c`` at 4."""
    false = {"p": 7, "chain": 14, "via": 7, "not_x": 11}
    with bngsim.RuleMonkeySession(str(XML)) as session:
        if live:
            session.initialize(seed=1)
        for change in changes:
            session.set_params(change)
        assert _values(session) == pytest.approx(LOADED | false | moved, rel=1e-7, abs=1e-12)
        session.clear_param_overrides()
        assert _values(session) == LOADED


# --------------------------------------------------------------------------- #
# What is still refused
# --------------------------------------------------------------------------- #


def _edited(tmp_path: Path, old: str, new: str) -> str:
    text = XML.read_text()
    assert text.count(old) == 1, old
    path = tmp_path / "edited.xml"
    path.write_text(text.replace(old, new))
    return str(path)


@LIVE
def test_a_number_edited_by_hand_is_refused_and_nothing_is_set(tmp_path, live):
    """``edge`` is 5 at ``e`` = 5, and this XML has 6 for it. Not ``c`` either,
    which was set in the same call. The session then runs as one never asked."""
    xml = _edited(
        tmp_path, 'id="edge" type="Constant" value="5"', 'id="edge" type="Constant" value="6"'
    )
    refused = re.escape(
        "parameter 'edge' (if(((third*3)==1),e,7)) depends on an overridden parameter and cannot "
        "be worked out: at the loaded parameters its expression gives 5 in RuleMonkey, and the "
        'XML has value="6"'
    )

    def rest(session: bngsim.RuleMonkeySession) -> np.ndarray:
        if not session.initialized:
            session.initialize(seed=1)
        return np.asarray(session.simulate(0.0, 5.0, n_points=6).observables)

    with bngsim.RuleMonkeySession(xml) as session:
        if live:
            session.initialize(seed=1)
        with pytest.raises(ParameterError, match=refused):
            session.set_params({"e": 4, "c": 4})
        with pytest.raises(ParameterError, match=refused):
            session.set_param("e", 4)
        assert _values(session) == LOADED | {"edge": 6}
        assert session.initialized is live
        after = rest(session)
        session.destroy()
    with bngsim.RuleMonkeySession(xml) as session:
        np.testing.assert_array_equal(after, rest(session))
        session.set_params({"e": 4, "edge": 4})
        assert session.get_parameter("edge") == 4
    # A run hands edge over with e, so RuleMonkey has nothing to work out.
    _rm(_model({"e": 4}), Path(xml))


BAD = "the exponent of the number '1D3' is not marked by e or E"


@pytest.mark.parametrize(
    ("old", "new", "subject"),
    [
        (
            "<Expression> if(x,100,10) </Expression>",
            "<Expression> 1D3*c </Expression>",
            "function 'f_x'",
        ),
        (
            'id="e" type="Constant" value="5"',
            'id="e" type="Constant" value="1D3"',
            "parameter 'e'",
        ),
    ],
    ids=["function", "value"],
)
def test_a_number_only_bng2_reads_is_refused_at_load(tmp_path, old, new, subject):
    """RuleMonkey read ``1D3`` as 1 times ``D3``: with a parameter of that name
    in the model, 3.15.1 ran a function so at a wrong value, with no error."""
    xml = _edited(tmp_path, old, new)
    text = Path(xml).read_text()
    D3 = '<Parameter id="D3" type="Constant" value="2" expr="2"/>'
    Path(xml).write_text(text.replace("<ListOfParameters>", "<ListOfParameters>" + D3))
    for load in (
        lambda: bngsim.RuleMonkeySession(xml),
        lambda: bngsim.Simulator(_model({}), method="rm", xml_path=xml),
    ):
        with pytest.raises(ModelError, match=f"{re.escape(subject)} .*{re.escape(BAD)}"):
            load()


def test_evaluate_refuses_a_number_only_bng2_reads():
    with bngsim.RuleMonkeySession(str(XML)) as session:
        session.initialize(seed=1)
        with pytest.raises(ParameterError, match=re.escape(BAD)):
            session.evaluate("1D3*c")
        assert session.evaluate("1E3*c") == 5000
