"""A BNG XML whose line breaks are not BNG2.pl's is read as NFsim reads it.

``NfsimSession`` read the XML's parameters, their expressions, its seed
amounts and its function names one line at a time, expecting one whole tag on
each as BNG2.pl writes them. A file with the same content and other line
breaks (through an XML formatter or a minifier, or edited by hand) loaded and
ran, and a ``set_param`` then did not reach the parameters that depend on the
one set: ``kd = 2*k`` stayed at its old value and the run was the unchanged
model's, with no message. With no line breaks at all the function column went
missing too, and a seed amount that is a parameter was not rounded.

The fixture is BNG2.pl 2.9.6's XML for ``xml_layout.bngl``: ``kd = 2*k`` is
the rate of ``A(s~0) -> A(s~1)`` and ``A0 = 2*n`` seeds ``A(s~0)``.
"""

from __future__ import annotations

import re
from pathlib import Path

import bngsim
import pytest
from bngsim import ParameterError, SimulationError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
XML = DATA / "xml_layout.xml"
NET = DATA / "xml_layout.net"

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

K = '<Parameter id="k" type="Constant" value="0.1" expr="0.1"/>'
KD = '<Parameter id="kd" type="Constant" value="0.2" expr="2*k"/>'
A0 = '<Parameter id="A0" type="Constant" value="2000" expr="2*n"/>'
SEED = '<Species id="S1"  concentration="A0" name="A(s~0)">'


def _swap(old: str, new: str):
    def edit(text: str) -> str:
        assert text.count(old) == 1, old
        return text.replace(old, new)

    return edit


def _each_tag_over_lines(text: str) -> str:
    """Every attribute of every tag on a line of its own."""
    return re.sub(r'(?<=") (?=[A-Za-z]+=")', "\n        ", text)


LAYOUTS = {
    "as BNG2.pl writes it": lambda t: t,
    "no line breaks": lambda t: re.sub(r">\s+<", "><", t),
    "two parameters on one line": _swap(K + "\n", K),
    "the dependent after another tag on its line": _swap(
        KD, '<Parameter id="unused" value="1" expr="1"/> ' + KD
    ),
    "one tag split over two lines": _swap(KD, KD.replace(" value=", "\n         value=")),
    "every attribute on its own line": _each_tag_over_lines,
    "spaces round the equals sign": _swap('expr="2*k"', 'expr = "2*k"'),
    "spaces round every equals sign": lambda t: (
        t.replace(K, K.replace("=", " = "))
        .replace(KD, KD.replace("=", " = "))
        .replace(A0, A0.replace("=", " = "))
    ),
    "single quotes": lambda t: t.replace(KD, KD.replace('"', "'")).replace(
        A0, A0.replace('"', "'")
    ),
    "an id by character reference": _swap('<Parameter id="k"', '<Parameter id="&#107;"'),
    "a > inside a quoted value": _swap('expr="2*k"', 'expr="if(k>0,2*k,0)"'),
    "a commented-out parameter before it": _swap(
        KD, '<!-- <Parameter id="kd" value="9" expr="9"/> -->\n      ' + KD
    ),
    "the list's end tag in a comment": _swap(KD, "<!-- </ListOfParameters> -->\n      " + KD),
    "CRLF line endings": lambda t: t.replace("\n", "\r\n"),
    "tabs for spaces in the tags": lambda t: t.replace(KD, KD.replace(" ", "\t")).replace(
        SEED, SEED.replace("  ", "\t").replace(" ", "\t")
    ),
    "the seed's tag split over lines": _swap(SEED, SEED.replace(" name=", "\n         name=")),
    "the seed's amount first": _swap(SEED, '<Species concentration="A0" id="S1" name="A(s~0)">'),
}
REWRITTEN = [name for name in LAYOUTS if name != "as BNG2.pl writes it"]


def _written(tmp_path: Path, layout: str) -> Path:
    path = tmp_path / "m.xml"
    path.write_bytes(LAYOUTS[layout](XML.read_text()).encode())
    return path


def _session(xml: Path, name: str | None, value: float, *, before: bool = True):
    """A_left at t = 0 and 1, and the function columns, with *name* set to
    *value* before ``initialize`` or after it."""
    with bngsim.NfsimSession(str(xml)) as session:
        if name is not None and before:
            session.set_param(name, value)
        session.initialize(seed=1)
        if name is not None and not before:
            session.set_param(name, value)
        result = session.simulate(0, 1, 2)
        return [float(x) for x in result.observables["A_left"]], list(result.expression_names)


@pytest.fixture(scope="module")
def as_written(tmp_path_factory):
    """What BNG2.pl's own file gives, for each change."""
    xml = _written(tmp_path_factory.mktemp("written"), "as BNG2.pl writes it")
    return {
        (name, before): _session(xml, name, value, before=before)
        for name, value in ((None, 0.0), ("k", 1.0), ("n", 5.0))
        for before in (True, False)
    }


def test_the_file_as_written_moves_with_its_parameters(as_written):
    """The numbers every layout below is held to are the model's."""
    unchanged, columns = as_written[(None, True)]
    assert columns == ["f"]
    assert unchanged[0] == 2000 and 1550 < unchanged[1] < 1750  # 2000*exp(-0.2) = 1637
    for before in (True, False):
        faster, _ = as_written[("k", before)]
        assert faster[0] == 2000 and 200 < faster[1] < 350  # 2000*exp(-2) = 271
    fewer, _ = as_written[("n", True)]
    assert fewer[0] == 10
    # A seed is laid down at initialize(): a later change does not move it.
    assert as_written[("n", False)][0] == unchanged


@pytest.mark.parametrize("layout", REWRITTEN)
@pytest.mark.parametrize(
    "name, value, before",
    [("k", 1.0, True), ("k", 1.0, False), ("n", 5.0, True)],
    ids=["k before initialize", "k after initialize", "n before initialize"],
)
def test_a_parameter_change_reaches_what_depends_on_it(
    tmp_path, as_written, layout, before, name, value
):
    """``n`` after ``initialize`` moves nothing a run shows (the seed is laid
    down already), so it is not a case here."""
    xml = _written(tmp_path, layout)
    assert _session(xml, name, value, before=before) == as_written[(name, before)]


@pytest.mark.parametrize("layout", REWRITTEN)
def test_the_unchanged_run_and_its_function_column(tmp_path, as_written, layout):
    assert _session(_written(tmp_path, layout), None, 0.0) == as_written[(None, True)]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_seed_amount_from_a_parameter_is_reported_as_rounded(tmp_path, layout):
    """``A0 = 2*n`` at n = 2.25 is 4.5 molecules, seeded as 5. NFsim rounds half
    up itself, so the count is 5 either way; what bngsim's reading of the seed
    gives is the warning that says so, which a file it could not read lost."""
    xml = _written(tmp_path, layout)
    with pytest.warns(bngsim.SsaRoundingWarning, match=r"A\(s~0\)"):
        observed, _ = _session(xml, "n", 2.25)
    assert observed[0] == 5


def test_a_seed_token_by_character_reference_is_its_parameter(tmp_path):
    """Ids are decoded as NFsim decodes them, and so is the seed's token."""
    xml = tmp_path / "m.xml"
    text = _swap('<Parameter id="A0"', '<Parameter id="A&#48;"')(XML.read_text())
    xml.write_text(_swap('concentration="A0"', 'concentration="A&#48;"')(text))
    with pytest.warns(bngsim.SsaRoundingWarning, match=r"A\(s~0\)"):
        observed, _ = _session(xml, "n", 2.25)
    assert observed[0] == 5


@pytest.mark.parametrize(
    "body",
    [
        "3*A_left<!-- c -->",
        "<![CDATA[3*A_left]]>",
        "<!-- c -->3*A_left",
        "3*A_left<?x y?>",
        "3*A_left <b/>",
    ],
    ids=["comment after", "CDATA", "comment before", "instruction after", "an element"],
)
def test_an_expression_holding_more_than_text_is_refused_by_name(tmp_path, body):
    """NFsim's reader takes the text beside a comment, or in a CDATA section,
    and bngsim's check of it for BNG2.pl's operators did not: ``20+(-2^k)``
    ran at 16 with no message. With the comment first the function's column
    went missing instead."""
    xml = tmp_path / "m.xml"
    written = "<Expression> 3*A_left </Expression>"
    xml.write_text(_swap(written, f"<Expression>{body}</Expression>")(XML.read_text()))
    refused = pytest.raises(SimulationError, match=r"function 'f'.*<Expression>.*plain text")
    with bngsim.NfsimSession(str(xml)) as session, refused:
        session.initialize(seed=1)


def test_an_expression_that_is_no_functions_is_not_refused(tmp_path, as_written):
    """NFsim reads a function's own <Expression>; one elsewhere in the file is
    not an expression it runs."""
    xml = tmp_path / "m.xml"
    stray = "</ListOfFunctions>\n    <Annotation><Expression><b>x</b></Expression></Annotation>"
    xml.write_text(_swap("</ListOfFunctions>", stray)(XML.read_text()))
    assert _session(xml, None, 0.0) == as_written[(None, True)]


def test_a_directory_for_the_xml_is_refused_as_a_file_that_cannot_be_opened(tmp_path):
    with bngsim.NfsimSession(str(tmp_path)) as session, pytest.raises(SimulationError):
        session.initialize(seed=1)


def test_plain_text_over_several_lines_is_not_refused(tmp_path, as_written):
    xml = tmp_path / "m.xml"
    spread = "<Expression>\n          3*A_left\n        </Expression>"
    xml.write_text(_swap("<Expression> 3*A_left </Expression>", spread)(XML.read_text()))
    assert _session(xml, None, 0.0) == as_written[(None, True)]


@pytest.mark.parametrize("layout", REWRITTEN)
@pytest.mark.parametrize("name, value, start", [("k", 1.0, 2000), ("n", 5.0, 10)])
def test_simulator_gives_the_same_numbers(tmp_path, layout, name, value, start):
    """``Simulator(model, method="nf", xml_path=...)``. With no line breaks it
    refused a changed parameter: "could not seed species S1"."""

    def run(xml: Path):
        model = bngsim.Model.from_net(str(NET))
        model.set_param(name, value)
        sim = bngsim.Simulator(model, method="nf", xml_path=str(xml))
        return [float(x) for x in sim.run(t_span=(0, 1), n_points=2, seed=1).observables["A_left"]]

    written = run(_written(tmp_path / "..", "as BNG2.pl writes it"))
    assert written[0] == start
    assert run(_written(tmp_path, layout)) == written


@pytest.mark.parametrize("layout", ["as BNG2.pl writes it", "no line breaks"])
def test_a_rule_at_rate_zero_at_load_can_be_switched_on(tmp_path, layout):
    """NFsim keeps a rule whose rate is zero at the load only when its rate's
    parameter is one bngsim names to it as able to change: the names come
    from the same reading of the file."""
    text = _swap(K, K.replace('"0.1"', '"0"'))(XML.read_text())
    text = _swap(KD, KD.replace('"0.2"', '"0"'))(text)
    xml = tmp_path / "m.xml"
    xml.write_bytes(LAYOUTS[layout](text).encode())
    assert _session(xml, None, 0.0)[0] == [2000.0, 2000.0]
    switched_on, _ = _session(xml, "k", 1.0, before=False)
    assert switched_on[0] == 2000 and 200 < switched_on[1] < 350


def test_a_changed_file_is_not_what_the_layout_tests_compare(tmp_path, as_written):
    """A control: a file whose dependent parameter lost its expression runs
    the unchanged rate, which the comparisons above would catch."""
    xml = tmp_path / "m.xml"
    xml.write_text(XML.read_text().replace('expr="2*k"', 'expr="0.2"'))
    assert _session(xml, "k", 1.0) != as_written[("k", True)]
    assert _session(xml, "k", 1.0) == as_written[(None, True)]


# --- a file bngsim's reading and NFsim's still differ on ------------------------


def _decoy_list(tmp_path: Path) -> Path:
    """A parameter list that is not the model's ahead of the one NFsim reads
    (the model's own child): bngsim's reading stops at the first."""
    path = tmp_path / "m.xml"
    decoy = "<Annotation><ListOfParameters></ListOfParameters></Annotation>\n    "
    path.write_text(_swap("<ListOfParameters>", decoy + "<ListOfParameters>")(XML.read_text()))
    return path


def test_a_parameter_only_nfsim_reads_is_refused_by_name_at_initialize(tmp_path):
    with bngsim.NfsimSession(str(_decoy_list(tmp_path))) as session:
        session.set_param("k", 1.0)
        with pytest.raises(SimulationError, match=r"cannot set parameter 'k'.*<ListOfParameters>"):
            session.initialize(seed=1)


def test_a_parameter_only_nfsim_reads_is_refused_on_a_live_session(tmp_path, as_written):
    """Refused before anything is written: the session goes on as it was."""
    with bngsim.NfsimSession(str(_decoy_list(tmp_path))) as session:
        session.initialize(seed=1)
        with pytest.raises(ParameterError, match=r"cannot set parameter 'k'"):
            session.set_param("k", 1.0)
        result = session.simulate(0, 1, 2)
        assert [float(x) for x in result.observables["A_left"]] == as_written[(None, True)][0]
        # The refused override is not kept: the next refusal is of its own name.
        with pytest.raises(ParameterError) as raised:
            session.set_param("n", 5.0)
        assert "cannot set parameter 'n'" in str(raised.value)
        assert "'k'" not in str(raised.value)


def test_a_name_neither_reads_is_left_to_nfsim(tmp_path, as_written):
    """As before: NFsim ignores a parameter it does not hold."""
    xml = _written(tmp_path, "no line breaks")
    assert _session(xml, "nope", 3.0) == as_written[(None, True)]
    assert _session(xml, "nope", 3.0, before=False) == as_written[(None, True)]


def test_a_file_python_cannot_parse_refuses_a_change_by_name(tmp_path, as_written):
    """An unquoted value, which NFsim's reader takes: the unchanged model runs,
    and a parameter change is refused before the engine sees it."""
    xml = tmp_path / "m.xml"
    xml.write_text(_swap('value="0.2" expr="2*k"', 'value=0.2 expr="2*k"')(XML.read_text()))
    assert _session(xml, None, 0.0) == as_written[(None, True)]
    for before in (True, False):
        with pytest.raises(ParameterError, match="'k'.*could not be read"):
            _session(xml, "k", 1.0, before=before)
