"""NFsim refuses a function with more than one ``tfun()`` call.

BNG2.pl 2.9.5 to 2.9.7 write ``f() = 2*(tfun(a) + tfun(b))`` into the XML as
``2*(__TFUN_VAL__+__TFUN_VAL__)`` with the first table's data alone. NFsim bound
the placeholder to that one table and ran the function at 2*(5 + 5) = 20 where
the model says 2*(5 + 50) = 110, with no message. The second table is not in
the file, so the function is refused by name when the simulator or the session
is built. One function per table, combined in a third, runs at 110.

``tests/data/nfsim/tfun_two_calls.*`` and ``tfun_split_calls.*`` are BNG2.pl
2.9.6's output for the two models. RuleMonkey's own refusal is checked in
test_rulemonkey_table_expression.py.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError
from bngsim._network_free_checks import repeated_table_lookups

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
TWO = DATA / "tfun_two_calls"
SPLIT = DATA / "tfun_split_calls"
# What BNG2.pl writes for f() = 2*(tfun([0,200],[0,10],A_n) + tfun([0,200],[0,100],A_n)).
WRITTEN = "<Expression> 2*(__TFUN_VAL__+__TFUN_VAL__) </Expression>"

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

_MESSAGE = r"more than one tfun\(\) call: 'f' \(2 calls\).*function of\s+its own.*method='ode'"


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


def test_the_network_holds_both_tables():
    """ODE and SSA read the .net, which has every table: 110 per unit of time."""
    model = bngsim.Model.from_net(str(TWO.with_suffix(".net")))
    ode = bngsim.Simulator(model, method="ode").run(t_span=(0, 100), n_points=2)
    assert float(ode.species[-1][1]) == pytest.approx(11000.0, rel=1e-6)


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
