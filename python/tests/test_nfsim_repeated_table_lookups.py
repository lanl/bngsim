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
        ("max(__TFUN__VAL__,(0.0-15))", ["f"]),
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
    with pytest.raises(
        ModelError, match=r"rule's\s+rate or a seed species' amount.*'_InitialConc1'"
    ):
        refuse_lost_tables(path, "nfsim")


def test_a_file_that_cannot_be_parsed_is_not_refused(tmp_path):
    path = tmp_path / "m.xml"
    path.write_text("<sbml><model>")
    refuse_lost_tables(path, "nfsim")
    refuse_lost_tables(path, "rulemonkey")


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
_RATE = r"tfun\(\) outside a function.*'_rateLaw1'.*in a function"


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
