"""``method="rm"`` and ``RuleMonkeySession`` refuse a table function whose
expression RuleMonkey cannot work out.

BNG2.pl writes ``pair() = 100*(tfun(...)+tfun(...))`` into the XML as
``100*(__TFUN_VAL__+__TFUN_VAL__)`` with the first table's data alone. RuleMonkey
3.15.0 could not compile that, nor an expression with a name or a number it does
not know, and ran the function as the bare table value with no error: 5 for 510
in ``tests/data/nfsim/rm_table_expression.bngl``.

A function that reads the clock beside a table goes to RuleMonkey through a copy
with the clock offset (bngsim/_rulemonkey_clock.py), so each check runs there too.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, SimulationError

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
XML = DATA / "rm_table_expression.xml"
NET = DATA / "rm_table_expression.net"

SCALED = "(k*__TFUN_VAL__)+1"
# The text BNG2.pl 2.9.7 writes for `pair` with both calls in it.
TWO_TABLES = "100*(__TFUN_VAL__+__TFUN_VAL__)"
# `scaled`, indexed by the clock: 2 at t = 0 and 8 at t = 200.
BY_A = '<Function id="scaled" type="TFUN" mode="inline" ctrName="A_n"'
BY_TIME = BY_A.replace("A_n", "time")


def _has_rulemonkey() -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(_bngsim_core.HAS_RULEMONKEY)
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _has_rulemonkey(), reason="RuleMonkey not compiled in")
BY_THE_CLOCK = pytest.mark.parametrize("index", [BY_A, BY_TIME], ids=["by-count", "by-time"])


def _xml(tmp_path: Path, scaled: str, index: str = BY_A) -> str:
    text = XML.read_text()
    for old, new in ((f" {SCALED} ", f" {scaled} "), (BY_A, index)):
        assert text.count(old) == 1
        text = text.replace(old, new)
    path = tmp_path / "m.xml"
    path.write_text(text)
    return str(path)


def _simulator(path: str) -> bngsim.Simulator:
    return bngsim.Simulator(bngsim.Model.from_net(str(NET)), method="rm", xml_path=path)


def test_a_table_in_an_expression_runs_as_the_networks():
    """Two tables each in a function of its own, as the refusal advises. B, C and
    D are made at 5, 11 and 510."""
    rates = {"B_n": ("one", 5), "C_n": ("scaled", 11), "D_n": ("pair", 510)}
    network = bngsim.Simulator(bngsim.Model.from_net(str(NET)), method="ode").run(
        t_span=(0, 1), n_points=2
    )
    sim = _simulator(str(XML))
    runs = [sim.run(t_span=(0, 1), n_points=2, seed=seed) for seed in range(1, 41)]
    for made, (function, rate) in rates.items():
        assert float(network.observables[made][-1]) == pytest.approx(rate, rel=1e-6)
        for run in runs:
            assert run.expressions[function] == pytest.approx([rate, rate], rel=1e-12)
        mean = statistics.fmean(float(run.observables[made][-1]) for run in runs)
        assert mean == pytest.approx(rate, abs=5 * math.sqrt(rate / len(runs)))


@BY_THE_CLOCK
@pytest.mark.parametrize("beside", ["", "+time()"], ids=["", "reads-the-clock"])
def test_two_tables_in_one_expression_are_refused(tmp_path, index, beside):
    path = _xml(tmp_path, TWO_TABLES + beside, index)
    refused = r"function 'scaled' has 2 tfun\(\) calls in one expression.*function of its own"
    with pytest.raises(ModelError, match=refused):
        bngsim.RuleMonkeySession(path)
    with pytest.raises(ModelError, match=refused):
        _simulator(path)


@BY_THE_CLOCK
@pytest.mark.parametrize(
    "text",
    [
        "nosuch*__TFUN_VAL__",
        "nosuch(__TFUN_VAL__)",
        "nosuch*__TFUN_VAL__+time()",
    ],
)
def test_an_expression_that_does_not_compile_is_refused(tmp_path, index, text):
    path = _xml(tmp_path, text, index)
    with (
        bngsim.RuleMonkeySession(path) as session,
        pytest.raises(SimulationError, match="Undefined symbol: 'nosuch'"),
    ):
        session.initialize(seed=1)
    with pytest.raises(SimulationError, match="Undefined symbol: 'nosuch'"):
        _simulator(path).run(t_span=(0, 1), n_points=2, seed=1)


@BY_THE_CLOCK
def test_a_number_only_bng2_reads_is_refused_at_load(tmp_path, index):
    path = _xml(tmp_path, "__TFUN_VAL__+1D3", index)
    refused = r"function 'scaled' .*the number '1D3' is not marked by e or E"
    with pytest.raises(ModelError, match=refused):
        bngsim.RuleMonkeySession(path)
    with pytest.raises(ModelError, match=refused):
        _simulator(path)


@pytest.mark.parametrize("clock", ["time()", "time", "t"])
@pytest.mark.parametrize(
    ("index", "table"), [(BY_A, (5, 5)), (BY_TIME, (3.5, 3.53))], ids=["by-count", "by-time"]
)
def test_a_clock_beside_a_table_reads_model_time(tmp_path, index, table, clock):
    """From t = 50, on elapsed time where the table reads a count and on model
    time where it reads the clock."""
    path = _xml(tmp_path, f"k*__TFUN_VAL__+{clock}", index)
    want = [2 * table[0] + 50, 2 * table[1] + 51]
    run = _simulator(path).run(t_span=(50, 51), n_points=2, seed=1)
    assert run.expressions["scaled"] == pytest.approx(want, rel=1e-12)
    with bngsim.RuleMonkeySession(path) as session:
        session.initialize(seed=1, t_start=50)
        segment = session.simulate(50, 51, n_points=2)
    assert segment.expressions["scaled"] == pytest.approx(want, rel=1e-12)
