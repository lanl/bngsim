"""NFsim and RuleMonkey refuse a table function BNG2.pl wrote with a table
missing or misplaced.

BNG2.pl 2.9.5 to 2.9.7 write ``f() = 2*(tfun(a) + tfun(b))`` into the XML as
``2*(__TFUN_VAL__+__TFUN_VAL__)`` with the first table's data alone. NFsim bound
the placeholder to that one table and ran the function at 2*(5 + 5) = 20 where
the model says 2*(5 + 50) = 110, with no message. The second table is not in
the file, so the function is refused by name when the simulator or the session
is built. One function per table, combined in a third, runs at 110.

Two more shapes lose a table the same way, and ran wrong on both engines:

- ``if(c, tfun(a), tfun(b))`` is written ``if(c,__TFUN_VAL__,0.0)``: the second
  call stays the ``0.0`` BNG2.pl reads a call as. A ``0.0`` of the model's own
  looks the same, and may have traded places with the table.
- ``0 -> B() 2*tfun(a)``, a call as a rule's rate with no function around it,
  is written as a parameter of value 0 and no table: the rule never fired.

``tests/data/nfsim/tfun_two_calls.*``, ``tfun_split_calls.*``,
``tfun_if_branches.*`` and ``tfun_as_rate.*`` are BNG2.pl 2.9.6's output.
RuleMonkey's own refusal of two calls is checked in
test_rulemonkey_table_expression.py.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError
from bngsim._network_free_checks import (
    refuse_lost_tables,
    repeated_table_lookups,
    table_rate_parameters,
    tables_beside_zero_point_zero,
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
TWO = DATA / "tfun_two_calls"
SPLIT = DATA / "tfun_split_calls"
# What BNG2.pl writes for f() = 2*(tfun([0,200],[0,10],A_n) + tfun([0,200],[0,100],A_n)).
WRITTEN = "<Expression> 2*(__TFUN_VAL__+__TFUN_VAL__) </Expression>"

IF_BRANCHES = DATA / "tfun_if_branches.xml"
AS_RATE = DATA / "tfun_as_rate.xml"

needs_nfsim = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)


def _edited(tmp_path: Path, *edits: tuple[str, str]) -> Path:
    text = TWO.with_suffix(".xml").read_text()
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = tmp_path / "m.xml"
    path.write_text(text)
    return path


def _expression(tmp_path: Path, expression: str) -> Path:
    return _edited(tmp_path, (WRITTEN, f"<Expression> {expression} </Expression>"))


def _b_at_100(xml: Path, net: Path) -> tuple[float, float]:
    """B at t = 100 from the network by ODE and from NFsim through a session."""
    ode = bngsim.Simulator(bngsim.Model.from_net(str(net)), method="ode")
    network = float(ode.run(t_span=(0, 100), n_points=2).species[-1][1])
    with bngsim.NfsimSession(str(xml)) as nf:
        nf.initialize(seed=1)
        nf.simulate(0, 100, n_points=2)
        return network, float(nf.get_molecule_count("B"))


# --- the scan -----------------------------------------------------------------


def test_the_fixture_is_what_bng2_writes():
    assert TWO.with_suffix(".xml").read_text().count(WRITTEN) == 1


def test_the_scan_names_the_function_and_counts_the_calls():
    assert repeated_table_lookups(TWO.with_suffix(".xml")) == [("f", 2)]


def test_one_table_to_a_function_is_not_reported():
    assert repeated_table_lookups(SPLIT.with_suffix(".xml")) == []


@pytest.mark.parametrize(
    "xml", sorted((DATA / "tfun_new_format").glob("valid_*.xml")), ids=lambda p: p.stem
)
def test_no_table_fixture_that_runs_is_reported(xml):
    assert repeated_table_lookups(xml) == []


@pytest.mark.parametrize(
    ("expression", "found"),
    [
        ("__TFUN_VAL__", []),
        ("(2*__TFUN_VAL__)+1", []),
        ("__TFUN_VAL__*__TFUN_VAL__", [("f", 2)]),
        ("__TFUN_VAL__+__TFUN_VAL__+__TFUN_VAL__", [("f", 3)]),
        # The spelling BNG2.pl 2.9.3 wrote, which NFsim reads where the other is absent.
        ("__TFUN__VAL__", []),
        ("2*(__TFUN__VAL__+__TFUN__VAL__)", [("f", 2)]),
        # Both spellings: NFsim refuses the file itself, and reads neither twice.
        ("__TFUN_VAL__+__TFUN__VAL__", []),
        # A longer name is another name, not the placeholder.
        ("__TFUN_VAL__+x__TFUN_VAL__", []),
        ("__TFUN_VAL__+__TFUN_VAL__2", []),
    ],
)
def test_the_scan_reads_the_placeholder_as_nfsim_does(tmp_path, expression, found):
    assert repeated_table_lookups(_expression(tmp_path, expression)) == found


def test_a_function_that_is_not_a_table_is_not_reported(tmp_path):
    """NFsim reads a placeholder only in a ``type="TFUN"`` function, spelled so."""
    plain = _edited(tmp_path, (' type="TFUN"', ""))
    assert repeated_table_lookups(plain) == []
    lower = _edited(tmp_path, (' type="TFUN"', ' type="tfun"'))
    assert repeated_table_lookups(lower) == []


def test_every_function_at_fault_is_named(tmp_path):
    text = TWO.with_suffix(".xml").read_text()
    start = text.index('<Function id="f"')
    end = text.index("</Function>", start) + len("</Function>")
    second = text[start:end].replace('<Function id="f"', '<Function id="g"')
    second = second.replace(
        "2*(__TFUN_VAL__+__TFUN_VAL__)", "__TFUN_VAL__^2+__TFUN_VAL__+__TFUN_VAL__"
    )
    path = tmp_path / "m.xml"
    path.write_text(text[:end] + "\n" + second + text[end:])
    assert repeated_table_lookups(path) == [("f", 2), ("g", 3)]


def test_a_file_that_cannot_be_parsed_is_left_to_the_engine(tmp_path):
    path = tmp_path / "m.xml"
    path.write_text("<sbml><model>")
    assert repeated_table_lookups(path) == []
    assert repeated_table_lookups(tmp_path / "absent.xml") == []


# --- the refusal ----------------------------------------------------------------

_MESSAGE = r"more than one tfun\(\) call: 'f' \(2 calls\).*function of\s+its own"


@needs_nfsim
def test_a_session_refuses_the_model():
    with pytest.raises(ModelError, match=_MESSAGE):
        bngsim.NfsimSession(str(TWO.with_suffix(".xml")))


@needs_nfsim
@pytest.mark.parametrize("method", ["nf", "nf_reject"])
def test_the_simulator_refuses_the_model(method):
    model = bngsim.Model.from_net(str(TWO.with_suffix(".net")))
    with pytest.raises(ModelError, match=_MESSAGE):
        bngsim.Simulator(model, method=method, xml_path=str(TWO.with_suffix(".xml")))


@needs_nfsim
def test_the_legacy_spelling_is_refused_too(tmp_path):
    xml = _expression(tmp_path, "2*(__TFUN__VAL__+__TFUN__VAL__)")
    with pytest.raises(ModelError, match=r"'f' \(2 calls\)"):
        bngsim.NfsimSession(str(xml))


def test_this_network_is_right_because_a_sum_commutes():
    """The .net holds both tables, and BNG2.pl may write them in each other's
    places; a sum reads the same either way: 110 per unit of time."""
    model = bngsim.Model.from_net(str(TWO.with_suffix(".net")))
    ode = bngsim.Simulator(model, method="ode").run(t_span=(0, 100), n_points=2)
    assert float(ode.species[-1][1]) == pytest.approx(11000.0, rel=1e-6)


def test_the_message_does_not_send_the_reader_to_the_network():
    """BNG2.pl's network may hold the two tables in each other's places."""
    with pytest.raises(ModelError) as raised:
        refuse_lost_tables(TWO.with_suffix(".xml"), "nfsim")
    assert "method='ode'" not in str(raised.value)
    assert "function of its own" in " ".join(str(raised.value).split())


# --- a second call written 0.0, and a call written as a rate --------------------


def test_the_other_fixtures_are_what_bng2_writes():
    assert (
        "<Expression> if((B_n&gt;500),__TFUN_VAL__,0.0) </Expression>" in IF_BRANCHES.read_text()
    )
    assert 'value="0" expr="2*__TFUN_VAL__"' in AS_RATE.read_text()


def test_the_scans_name_the_function_and_the_parameter():
    assert tables_beside_zero_point_zero(IF_BRANCHES) == ["f"]
    assert table_rate_parameters(AS_RATE) == ["_rateLaw1"]
    for clean in (TWO, SPLIT):
        assert tables_beside_zero_point_zero(clean.with_suffix(".xml")) == []
        assert table_rate_parameters(clean.with_suffix(".xml")) == []
    assert repeated_table_lookups(IF_BRANCHES) == []
    assert repeated_table_lookups(AS_RATE) == []


@pytest.mark.parametrize(
    ("expression", "found"),
    [
        ("if((A_n&gt;500),__TFUN_VAL__,0.0)", ["f"]),
        ("2*(__TFUN_VAL__+0.0)", ["f"]),
        ("max(__TFUN_VAL__,(0.0-15))", ["f"]),
        # BioNetGen 2.9.3's spelling, written where the table stands: the 0.0 is the model's.
        ("max((__TFUN__VAL__-3),0.0)", []),
        ("__TFUN__VAL__+0.0", []),
        # 0 is written as given, and is not a call.
        ("2*(__TFUN_VAL__+0)", []),
        # Other numbers that hold the digits.
        ("__TFUN_VAL__+10.0", []),
        ("__TFUN_VAL__+0.05", []),
        ("__TFUN_VAL__+0.00", []),
        ("__TFUN_VAL__+0.0e3", []),
        ("__TFUN_VAL__*k0.0", []),
        # No table read at all: NFsim refuses the function itself.
        ("0.0", []),
    ],
)
def test_a_zero_point_zero_is_read_as_bng2_writes_one(tmp_path, expression, found):
    assert tables_beside_zero_point_zero(_expression(tmp_path, expression)) == found


def test_a_zero_point_zero_bionetgen_2_9_7_wrote_is_the_models(tmp_path):
    """BNG2.pl 2.9.7 writes a placeholder for each tfun() where it stands."""
    path = _expression(tmp_path, "max(0.0,(__TFUN_VAL__-15))")
    text = path.read_text()
    for version, found in (("2.9.6", ["f"]), ("2.9.7", []), ("2.10.0", [])):
        path.write_text(re.sub(r"(Created by BioNetGen )[\d.]+", rf"\g<1>{version}", text))
        assert f"BioNetGen {version} " in path.read_text()
        assert tables_beside_zero_point_zero(path) == found
        assert tables_beside_zero_point_zero(path, "rulemonkey") == found


@pytest.mark.parametrize("backend", ["nfsim", "rulemonkey"])
def test_a_seed_amount_that_is_a_function_is_refused(tmp_path, backend):
    """BNG2.pl 2.9.7 writes ``A() 2*tfun(...)`` as the function _InitialConc1.
    NFsim stopped with "Could not find parameter", RuleMonkey with an undefined
    symbol."""
    path = _expression(tmp_path, "2*__TFUN_VAL__")
    text, n = re.subn(r'(<Species id="S1"[^>]*concentration=)"[^"]*"', r'\1"f"', path.read_text())
    assert n == 1
    path.write_text(text)
    with pytest.raises(ModelError, match="seed species at the value of a function"):
        refuse_lost_tables(path, backend)


def test_rulemonkey_reads_the_type_in_any_case(tmp_path):
    lower = _edited(
        tmp_path,
        (' type="TFUN"', ' type="tfun"'),
        (WRITTEN, "<Expression> __TFUN_VAL__+0.0 </Expression>"),
    )
    assert tables_beside_zero_point_zero(lower, "nfsim") == []
    assert tables_beside_zero_point_zero(lower, "rulemonkey") == ["f"]


def test_the_older_syntax_beside_a_zero_point_zero_is_reported_too(tmp_path):
    """BNG2.pl 2.9.6 writes ``if(A_n>500, TFUN(A_n,"a.tfun"), tfun(b))`` as a
    ``file=`` element with no ``method=`` and ``if((A_n>500),__TFUN_VAL__,0.0)``:
    the tfun()'s table is lost, and both engines ran it at 0 for 5000. With a
    0.0 of the model's own in the tfun()'s place the file is the same."""
    mixed = _edited(
        tmp_path,
        (' mode="inline"', ' file="a.tfun"'),
        (' xData="0,200" yData="0,10" method="linear"', ""),
        (WRITTEN, "<Expression> if((A_n&gt;500),__TFUN_VAL__,0.0) </Expression>"),
    )
    assert "method=" not in mixed.read_text().split('<Function id="f"')[1].split(">")[0]
    assert tables_beside_zero_point_zero(mixed) == ["f"]
    assert tables_beside_zero_point_zero(mixed, "rulemonkey") == ["f"]
    for backend in ("nfsim", "rulemonkey"):
        with pytest.raises(ModelError, match=r"0\.0 beside\s+the table: 'f'"):
            refuse_lost_tables(mixed, backend)


def test_a_seed_amount_written_as_a_table_is_named_as_one(tmp_path):
    """``A() 20*tfun(...)`` is written as ``_InitialConc1`` of value 0."""
    path = tmp_path / "m.xml"
    path.write_text(AS_RATE.read_text().replace('id="_rateLaw1"', 'id="_InitialConc1"'))
    assert table_rate_parameters(path) == ["_InitialConc1"]
    with pytest.raises(ModelError, match=r"'_InitialConc1'.*would\s+start at 0.*give it a number"):
        refuse_lost_tables(path, "nfsim")


def _unparseable(tmp_path, source, name="r&d.xml", *edits):
    """*source* as BNG2.pl writes it for a model file named ``r&d.bngl``: the
    name goes into the XML as it is, which NFsim's reader takes."""
    text = source.read_text()
    assert text.count('<model id="') == 1
    head, _, rest = text.partition('<model id="')
    text = head + '<model id="r&d' + rest[rest.index('"') :]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ET.ParseError):
        ET.parse(path)
    return path


def test_a_file_python_cannot_parse_is_read_from_its_text(tmp_path):
    """NFsim ran this file's two-call function at 20 for 110."""
    path = _unparseable(tmp_path, TWO.with_suffix(".xml"))
    assert repeated_table_lookups(path) == [("f", 2)]
    with pytest.raises(ModelError, match=r"more than one tfun\(\) call: 'f' \(2 calls\)"):
        refuse_lost_tables(path, "nfsim")
    refuse_lost_tables(path, "rulemonkey")  # which refuses two calls itself


def test_the_other_shapes_are_read_from_an_unparseable_file_too(tmp_path):
    for backend in ("nfsim", "rulemonkey"):
        with pytest.raises(ModelError, match=r"0\.0 beside\s+the table: 'f'"):
            refuse_lost_tables(_unparseable(tmp_path, IF_BRANCHES), backend)
        with pytest.raises(ModelError, match="'_rateLaw1'"):
            refuse_lost_tables(_unparseable(tmp_path, AS_RATE), backend)


def test_an_unparseable_file_whose_tables_are_whole_is_not_refused(tmp_path):
    """One table to a function, and a comment holding a two-call function."""
    split = DATA / "tfun_split_calls.xml"
    refuse_lost_tables(_unparseable(tmp_path, split), "nfsim")
    refuse_lost_tables(_unparseable(tmp_path, split), "rulemonkey")
    commented = (
        "<ListOfFunctions>",
        '<ListOfFunctions><!-- <Function id="old" type="TFUN"><Expression>'
        "__TFUN_VAL__+__TFUN_VAL__</Expression></Function> -->",
    )
    refuse_lost_tables(_unparseable(tmp_path, split, "c.xml", commented), "nfsim")


def test_a_loosely_written_function_is_still_read(tmp_path):
    """Unquoted and single-quoted attributes on the element with two calls."""
    source = TWO.with_suffix(".xml")
    for edit in (('type="TFUN"', "type=TFUN"), ('type="TFUN"', "type = 'TFUN'")):
        path = _unparseable(tmp_path, source, "q.xml", edit)
        with pytest.raises(ModelError, match=r"'f' \(2 calls\)"):
            refuse_lost_tables(path, "nfsim")
    lower = _unparseable(tmp_path, IF_BRANCHES, "l.xml", ('type="TFUN"', "type=tfun"))
    refuse_lost_tables(lower, "nfsim")
    with pytest.raises(ModelError, match="0\\.0 beside"):
        refuse_lost_tables(lower, "rulemonkey")


def test_a_placeholder_spelled_with_a_character_reference_is_read(tmp_path):
    """Both engines' readers decode one: NFsim ran this at 20 for 110."""
    for reference in ("&#95;", "&#x5F;"):
        spelled = f"{reference}_TFUN_VAL__"
        edit = (WRITTEN, f"<Expression> 2*({spelled}+{spelled}) </Expression>")
        path = _edited(tmp_path, edit)
        assert b"__TFUN" not in path.read_bytes()
        with pytest.raises(ModelError, match=r"'f' \(2 calls\)"):
            refuse_lost_tables(path, "nfsim")
        with pytest.raises(ModelError, match=r"'f' \(2 calls\)"):
            refuse_lost_tables(_unparseable(tmp_path, path, "r.xml"), "nfsim")


def test_a_loose_read_ends_a_tag_where_the_engine_does(tmp_path):
    """A ``>`` in a quoted value does not end the tag, and an empty
    ``<Function/>`` does not take the next function's body."""
    source = TWO.with_suffix(".xml")
    quoted = ('type="TFUN"', 'note="a>b" type="TFUN"')
    empty = ('<Function id="f"', '<Function id="g"/> <Function id="f"')
    for edit in (quoted, empty):
        with pytest.raises(ModelError, match=r"'f' \(2 calls\)"):
            refuse_lost_tables(_unparseable(tmp_path, source, "t.xml", edit), "nfsim")
    rate = ('expr="2*__TFUN_VAL__"', 'expr="if(3>2,2*__TFUN_VAL__,1)"')
    with pytest.raises(ModelError, match="'_rateLaw1'"):
        refuse_lost_tables(_unparseable(tmp_path, AS_RATE, "p.xml", rate), "nfsim")


def test_a_loose_read_takes_each_function_by_itself(tmp_path):
    """A whole function ahead of the faulty one, and the other way round."""
    source = TWO.with_suffix(".xml")
    whole = (
        '<Function id="w" type="TFUN" method="linear">'
        "<Expression>__TFUN_VAL__</Expression></Function>"
    )
    before = ('<Function id="f"', whole + ' <Function id="f"')
    with pytest.raises(ModelError, match=r": 'f' \(2 calls\)\."):
        refuse_lost_tables(_unparseable(tmp_path, source, "b.xml", before), "nfsim")
    # A table function with no expression, or no body, takes none of the next one's.
    for bare in ('<Function id="g" type="TFUN"></Function>', '<Function id="g" type="TFUN"/>'):
        ahead = ('<Function id="f"', bare + ' <Function id="f"')
        with pytest.raises(ModelError, match=r": 'f' \(2 calls\)\."):
            refuse_lost_tables(_unparseable(tmp_path, source, "g.xml", ahead), "nfsim")
    after = ("</ListOfFunctions>", whole + "</ListOfFunctions>")
    with pytest.raises(ModelError, match=r": 'f' \(2 calls\)\."):
        refuse_lost_tables(_unparseable(tmp_path, source, "a.xml", after), "nfsim")


def test_a_file_with_no_table_is_not_read_as_xml(tmp_path, monkeypatch):
    """No placeholder in its bytes: left to the engine, and never parsed."""
    from bngsim import _network_free_checks as checks

    def parsed(*_args, **_kwargs):
        raise AssertionError("parsed a file that holds no table")

    monkeypatch.setattr(checks.ET, "parse", parsed)
    monkeypatch.setattr(checks, "_read_loosely", parsed)
    refuse_lost_tables(DATA / "simple_system.xml", "nfsim")
    refuse_lost_tables(DATA / "simple_system.xml", "rulemonkey")
    refuse_lost_tables(tmp_path / "absent.xml", "nfsim")
    with pytest.raises(AssertionError):
        refuse_lost_tables(TWO.with_suffix(".xml"), "nfsim")


@needs_nfsim
def test_a_session_refuses_the_unparseable_file(tmp_path):
    with pytest.raises(ModelError, match=r"more than one tfun\(\) call"):
        bngsim.NfsimSession(str(_unparseable(tmp_path, TWO.with_suffix(".xml"))))


@needs_nfsim
def test_a_session_runs_an_unparseable_file_whose_tables_are_whole(tmp_path):
    path = _unparseable(tmp_path, DATA / "tfun_split_calls.xml")
    network, nfsim = _b_at_100(path, DATA / "tfun_split_calls.net")
    assert nfsim == pytest.approx(network, rel=0.05)


def test_the_nfsim_message_says_what_its_remedy_needs_there():
    with pytest.raises(ModelError, match=r"fc\(\) = A_n"):
        refuse_lost_tables(IF_BRANCHES, "nfsim")
    with pytest.raises(ModelError) as raised:
        refuse_lost_tables(IF_BRANCHES, "rulemonkey")
    assert "fc()" not in str(raised.value)


def test_an_expression_under_another_name_is_not_the_expression(tmp_path):
    """NFsim reads the child named Expression, not one whose name ends so."""
    path = _edited(tmp_path, (WRITTEN, "<OldExpression> __TFUN_VAL__ </OldExpression>" + WRITTEN))
    assert repeated_table_lookups(path) == [("f", 2)]


def test_a_parameter_with_no_placeholder_is_not_reported(tmp_path):
    text = AS_RATE.read_text().replace('expr="2*__TFUN_VAL__"', 'expr="2*k"')
    path = tmp_path / "m.xml"
    path.write_text(text)
    assert table_rate_parameters(path) == []
    path.write_text(AS_RATE.read_text().replace("__TFUN_VAL__", "__TFUN__VAL__"))
    assert table_rate_parameters(path) == ["_rateLaw1"]


_BESIDE = r"holds a 0\.0 beside\s+the table: 'f'.*write 0 for a 0\.0"
_RATE = r"tfun\(\) outside a function.*'_rateLaw1'.*give the rule f\(\)"


@needs_nfsim
@pytest.mark.parametrize(
    ("xml", "message"), [(IF_BRANCHES, _BESIDE), (AS_RATE, _RATE)], ids=["if", "rate"]
)
def test_nfsim_refuses_the_other_two_shapes(xml, message):
    with pytest.raises(ModelError, match=message):
        bngsim.NfsimSession(str(xml))
    model = bngsim.Model.from_net(str(TWO.with_suffix(".net")))
    with pytest.raises(ModelError, match=message):
        bngsim.Simulator(model, method="nf", xml_path=str(xml))


# --- what still runs ------------------------------------------------------------


@needs_nfsim
def test_one_function_per_table_runs_at_the_models_rate():
    """fa() and fb() each hold a table and f() = 2*(fa() + fb()): B is made at
    110 per unit of time, 11,000 by t = 100 with a spread of about 105."""
    network, nfsim = _b_at_100(SPLIT.with_suffix(".xml"), SPLIT.with_suffix(".net"))
    assert network == pytest.approx(11000.0, rel=1e-6)
    assert abs(nfsim - 11000.0) < 5 * 105


@needs_nfsim
def test_one_call_inside_arithmetic_runs(tmp_path):
    """(2*tfun)+1 with the table at 5: 11 per unit of time, 1,100 by t = 100."""
    xml = _expression(tmp_path, "(2*__TFUN_VAL__)+1")
    with bngsim.NfsimSession(str(xml)) as nf:
        nf.initialize(seed=1)
        nf.simulate(0, 100, n_points=2)
        assert abs(nf.get_molecule_count("B") - 1100.0) < 5 * 34
