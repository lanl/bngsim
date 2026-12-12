"""The molecule limit (``gml``, ``molecule_limit``) and NFsim's traversal limit
are whole numbers, refused by name where they are not.

The NFsim and RuleMonkey engines take both as a C++ int. bngsim took them with
``int()``, which dropped a fraction (``traversal_limit=4.9`` was refused as 4,
5.9 ran as 5), read a string (``"6"``), and passed a value past the int to the
bindings, where pybind11 raised its ``TypeError: incompatible function
arguments``. ``int_argument`` now takes a whole number, a float, Fraction or
Decimal that is one included (``gml=1e6``), and refuses the rest naming the
argument. It decides wholeness exactly: a Decimal or Fraction a hair off a
whole number is refused, not rounded to it through a float.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ArgumentTypeError, UsageError
from bngsim._network_free_checks import int_argument

CHAIN = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim" / "traversal_bonded_chain"
SESSIONS = [
    pytest.param("NfsimSession", "HAS_NFSIM", "nf", id="nfsim"),
    pytest.param("RuleMonkeySession", "HAS_RULEMONKEY", "rm", id="rulemonkey"),
]


class _Index:
    """An object that is a whole number by ``__index__`` alone."""

    def __init__(self, number: int) -> None:
        self._number = number

    def __index__(self) -> int:
        return self._number


def _need(flag: str, cls_name: str) -> None:
    if getattr(bngsim._bngsim_core, flag, False):
        return
    if cls_name == "NfsimSession":
        pytest.skip("NFsim not compiled in")
    pytest.skip("RuleMonkey not compiled in")


@pytest.mark.parametrize(
    ("value", "taken"),
    [
        (5, 5),
        (np.int64(5), 5),
        (5.0, 5),
        (1e6, 1_000_000),
        (Fraction(10, 2), 5),
        (Decimal("5"), 5),
        (Decimal("5.000"), 5),
        (np.longdouble(5), 5),
        (np.array(5), 5),
        (np.array(5.0), 5),
        (_Index(5), 5),
        (-1, -1),
        (2**31 - 1, 2**31 - 1),
        (-(2**31), -(2**31)),
    ],
    ids=[
        "int",
        "numpy-int",
        "whole-float",
        "1e6",
        "fraction-5",
        "decimal-5",
        "decimal-5.000",
        "longdouble-5",
        "0-d-array",
        "0-d-float-array",
        "index-object",
        "negative",
        "int-max",
        "int-min",
    ],
)
def test_a_whole_number_in_the_int_is_taken(value, taken):
    number = int_argument("gml", value)
    assert number == taken
    assert type(number) is int


@pytest.mark.parametrize(
    "value",
    [
        4.9,
        np.float64(0.5),
        float("nan"),
        float("inf"),
        2**31,
        -(2**31) - 1,
        Fraction(9, 2),
        Fraction(10**400),
        Fraction(10**400 + 1, 3),
        Decimal("4.5"),
        Decimal("sNaN"),
        Decimal("NaN"),
        Decimal("-Infinity"),
        Decimal("1E+400"),
        Decimal("1E+100000000"),
        Decimal("1E-100000000"),
        Decimal("4.9999999999999999999"),
        Fraction(49_999_999_999_999_999_999, 10**19),
        np.longdouble(5) + 4 * np.finfo(np.longdouble).eps,
        np.array(4.5),
    ],
    ids=[
        "fraction",
        "numpy-fraction",
        "nan",
        "inf",
        "past-int-max",
        "past-int-min",
        "Fraction-9/2",
        "Fraction-past-float",
        "Fraction-past-float-not-whole",
        "Decimal-4.5",
        "Decimal-sNaN",
        "Decimal-NaN",
        "Decimal-minus-inf",
        "Decimal-past-int",
        "Decimal-huge-exponent",
        "Decimal-tiny-exponent",
        "Decimal-a-hair-below-5",
        "Fraction-a-hair-below-5",
        "longdouble-a-hair-above-5",
        "0-d-fraction-array",
    ],
)
def test_a_fraction_or_a_number_past_the_int_is_refused(value):
    """Wholeness is exact: a Decimal, Fraction or long double a hair off 5 was
    rounded to 5 through a float, and so taken."""
    with pytest.raises(UsageError, match="gml must be a whole number from") as info:
        int_argument("gml", value)
    assert info.value.code == "usage.invalid_argument"
    assert info.value.details["argument"] == "gml"
    assert "gml" in str(info.value)


class _IntOnly:
    """An object ``int()`` takes but that is not a number."""

    def __int__(self) -> int:
        return 5


@pytest.mark.parametrize(
    "value",
    [
        "6",
        True,
        np.True_,
        np.array(True),
        None,
        [5],
        np.array([5]),
        np.timedelta64(5, "s"),
        np.timedelta64(5, "ns"),
        np.datetime64(5, "ns"),
        np.array(np.timedelta64(5, "ns")),
        _IntOnly(),
    ],
    ids=[
        "string",
        "bool",
        "numpy-bool",
        "0-d-bool-array",
        "none",
        "list",
        "1-d-array",
        "timedelta-s",
        "timedelta-ns",
        "datetime-ns",
        "0-d-timedelta-array",
        "int-only",
    ],
)
def test_a_value_that_is_not_a_number_is_refused(value):
    """A timedelta or datetime in ns has an int ``.item()``, its count; it is
    still not a number of molecules."""
    with pytest.raises(ArgumentTypeError) as info:
        int_argument("gml", value)
    assert info.value.details == {"argument": "gml"}


@pytest.mark.parametrize(("cls_name", "flag", "method"), SESSIONS)
def test_the_sessions_take_a_whole_molecule_limit_only(cls_name, flag, method):
    _need(flag, cls_name)
    cls = getattr(bngsim, cls_name)
    xml = str(CHAIN.with_suffix(".xml"))
    with pytest.raises(UsageError, match="molecule_limit must be a whole number from .* got 4.9"):
        cls(xml, molecule_limit=4.9)
    with pytest.raises(ArgumentTypeError, match="molecule_limit takes a whole number"):
        cls(xml, molecule_limit="10000")
    with cls(xml, molecule_limit=1e4) as session:
        with pytest.raises(ArgumentTypeError, match="limit takes a whole number"):
            session.set_molecule_limit(True)
        with pytest.raises(
            UsageError, match="limit must be a whole number from .* got 2147483648"
        ):
            session.set_molecule_limit(2**31)
        session.initialize(seed=1)
        assert session.initialized


@pytest.mark.parametrize(("cls_name", "flag", "method"), SESSIONS)
def test_the_simulator_takes_a_whole_gml_only(cls_name, flag, method):
    _need(flag, cls_name)
    model = bngsim.Model.load(str(CHAIN.with_suffix(".net")))
    xml = str(CHAIN.with_suffix(".xml"))
    with pytest.raises(UsageError, match="gml must be a whole number from .* got 2.5"):
        bngsim.Simulator(model, method=method, xml_path=xml, gml=2.5)
    sim = bngsim.Simulator(model, method=method, xml_path=xml, gml=1e4)
    assert sim.run(t_span=(0, 1), n_points=2, seed=1).observables["AP"].shape == (2,)


def test_a_whole_number_past_the_int_is_shown_as_that_number():
    with pytest.raises(UsageError, match="got 2147483648[.]") as info:
        int_argument("gml", _Index(2**31))
    assert info.value.details == {"argument": "gml", "value": 2**31}
