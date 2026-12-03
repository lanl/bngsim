"""A ``.net`` value that is a declared parameter's name is that parameter, also
where the name reads as a number (issue #1856).

BNG2.pl accepts a parameter named ``inf``, ``nan`` or ``Infinity``, and writes
the name into the ``.net`` for a parameter or a seed species set to it alone
(``k2 inf``, ``2 B() inf``). The loader tried the text as a number first, and
``strtod`` reads those words as infinity or NaN: k2 and B(0) were infinite
where BNG2.pl holds 5, and ``k4 1/k2`` was 0 with nothing said, so
``A() -> B() k4`` gave B(1) = 0 for BNG2.pl's 23.1269.

The ``.net`` text below is what BNG2.pl 2.9.3 writes for the issue's model.
The last test has BNG2.pl write it, and skips without one.
"""

from __future__ import annotations

import math
import shutil
import warnings

import bngsim
import pytest
from bngsim.convert._bng2 import find_bng2

# B(1) under BNG2.pl for every name: 5 + 100 * (1 - exp(-0.2)).
B_AT_1 = 5.0 + 100.0 * (1.0 - math.exp(-0.2))

NAMES = ["inf", "nan", "Infinity", "infinity", "INF", "NaN", "true", "q"]


def _net(name: str, parameters: str | None = None, b0: str | None = None) -> str:
    block = parameters or (
        f"    1 {name}   5  # Constant\n"
        f"    2 k2    {name}  # ConstantExpression\n"
        f"    3 k3    2*{name}  # ConstantExpression\n"
        "    4 k4    1/k2  # ConstantExpression\n"
    )
    return (
        "# Created by BioNetGen 2.9.3\n"
        f"begin parameters\n{block}end parameters\n"
        "begin species\n"
        "    1 A() 100\n"
        f"    2 B() {b0 or name}\n"
        "end species\n"
        "begin reactions\n"
        "    1 1 2 k4 #_R1\n"
        "end reactions\n"
        "begin groups\n"
        "    1 Atot                 1\n"
        "    2 Btot                 2\n"
        "end groups\n"
    )


def _load(tmp_path, text: str) -> bngsim.Model:
    path = tmp_path / "m.net"
    path.write_text(text, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(path)


def _b_at_1(model: bngsim.Model) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=2)
    return float(result.observables[-1, list(result.observable_names).index("Btot")])


@pytest.mark.parametrize("name", NAMES)
def test_a_value_that_is_a_parameters_name_is_that_parameter(tmp_path, name):
    model = _load(tmp_path, _net(name))
    assert model.get_param(name) == 5.0
    assert model.get_param("k2") == 5.0
    assert model.get_param("k3") == 10.0
    assert model.get_param("k4") == 0.2
    assert model.get_concentration("B()") == 5.0


@pytest.mark.parametrize("name", NAMES)
def test_the_run_is_bng2s(tmp_path, name):
    """k4 = 1/k2 was 0 for ``inf``, and B stayed where it started."""
    assert _b_at_1(_load(tmp_path, _net(name))) == pytest.approx(B_AT_1, rel=1e-6)


@pytest.mark.parametrize("name", ["inf", "nan", "q"])
def test_the_name_may_be_declared_after_the_value_that_reads_it(tmp_path, name):
    parameters = f"    1 k2    {name}\n    2 k3    2*{name}\n    3 k4    1/k2\n    4 {name}   5\n"
    model = _load(tmp_path, _net(name, parameters))
    assert model.get_param("k2") == 5.0
    assert model.get_param("k4") == 0.2
    assert model.get_concentration("B()") == 5.0


@pytest.mark.parametrize("name", ["inf", "nan", "q"])
def test_the_value_follows_the_parameter(tmp_path, name):
    """It is a reference, as ``k2 q`` has always been: a new value reaches it."""
    model = _load(tmp_path, _net(name))
    model.set_param(name, 8.0)
    assert model.get_param("k2") == 8.0
    assert model.get_param("k4") == 0.125


@pytest.mark.parametrize("word", ["inf", "Infinity", "INF"])
def test_the_word_with_no_parameter_of_that_name_is_still_the_number(tmp_path, word):
    """No parameter is named so: the value is the number it was read as."""
    parameters = f"    1 k2    {word}\n    2 k4    0.2\n"
    model = _load(tmp_path, _net(word, parameters, b0="5"))
    assert model.get_param("k2") == math.inf
    assert model.get_param("k4") == 0.2


def test_nan_with_no_parameter_of_that_name_is_still_the_number(tmp_path):
    model = _load(tmp_path, _net("nan", "    1 k2    nan\n    2 k4    0.2\n", b0="5"))
    assert math.isnan(model.get_param("k2"))


def test_a_name_in_another_case_is_not_the_parameter(tmp_path):
    """BNGL names are case-sensitive: ``INF`` beside a parameter ``inf`` is not
    its name, and reads as the number."""
    parameters = "    1 inf   5\n    2 k2    INF\n    3 k4    0.2\n"
    model = _load(tmp_path, _net("inf", parameters, b0="5"))
    assert model.get_param("inf") == 5.0
    assert model.get_param("k2") == math.inf


def test_a_parameter_whose_value_is_its_own_name_is_still_the_number(tmp_path):
    """``inf inf`` cannot read itself: it stays the infinity it was."""
    parameters = "    1 inf   inf\n    2 k4    0.2\n"
    model = _load(tmp_path, _net("inf", parameters, b0="5"))
    assert model.get_param("inf") == math.inf


@pytest.mark.parametrize("value", ["5", "5.0", "5e0", "0x5", " 5 "])
def test_a_number_is_read_as_before(tmp_path, value):
    parameters = f"    1 k2    {value}\n    2 k4    1/k2\n"
    model = _load(tmp_path, _net("q", parameters, b0=value.strip()))
    assert model.get_param("k2") == 5.0
    assert model.get_concentration("B()") == 5.0


_BNG2 = find_bng2()


@pytest.mark.skipif(
    _BNG2 is None or shutil.which("perl") is None, reason="BNG2.pl / perl not available"
)
@pytest.mark.parametrize("name", ["inf", "nan", "Infinity", "true", "q"])
def test_from_bngl_reads_what_bng2_wrote(tmp_path, name):
    """The issue's table, through BNG2.pl: B(0), k2 and k3, and the run."""
    path = tmp_path / "m.bngl"
    path.write_text(
        "begin model\nbegin parameters\n"
        f"  {name} 5\n  k2  {name}\n  k3  2*{name}\n  k4  1/k2\n"
        "end parameters\nbegin molecule types\n  A()\n  B()\nend molecule types\n"
        f"begin seed species\n  A() 100\n  B() {name}\nend seed species\n"
        "begin observables\n  Molecules Atot A()\n  Molecules Btot B()\nend observables\n"
        "begin reaction rules\n  A() -> B() k4\nend reaction rules\nend model\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_bngl(path)
    assert model.get_param("k2") == 5.0
    assert model.get_param("k3") == 10.0
    assert model.get_concentration("B()") == 5.0
    assert _b_at_1(model) == pytest.approx(B_AT_1, rel=1e-6)
