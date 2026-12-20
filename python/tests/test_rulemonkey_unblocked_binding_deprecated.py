"""``block_same_complex_binding=False`` on RuleMonkey warns from Python.

RuleMonkey 3.13.0 deprecates the mode and says so only in one line on stderr,
the first time in a process, which ``warnings`` filters, ``-W error`` and
pytest never see. RuleMonkey 4.0 removes it. bngsim raises a ``FutureWarning``
on both RuleMonkey paths, and on neither NFsim path, whose option of the same
name is not deprecated.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import pytest

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
NAME = "two_params_one_sqrt"


def _has(flag: str) -> bool:
    try:
        from bngsim import _bngsim_core

        return bool(getattr(_bngsim_core, flag))
    except ImportError:
        return False


needs_rm = pytest.mark.skipif(not _has("HAS_RULEMONKEY"), reason="RuleMonkey not compiled in")
needs_nf = pytest.mark.skipif(not _has("HAS_NFSIM"), reason="NFsim not compiled in")


def _model() -> bngsim.Model:
    return bngsim.Model.from_net(str(DATA / f"{NAME}.net"))


def _xml() -> str:
    return str(DATA / f"{NAME}.xml")


def _deprecations(record) -> list[warnings.WarningMessage]:
    return [
        w
        for w in record
        if issubclass(w.category, FutureWarning) and "block_same_complex_binding" in str(w.message)
    ]


@needs_rm
def test_the_simulator_warns_where_the_caller_turns_it_off():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        bngsim.Simulator(_model(), method="rm", xml_path=_xml(), block_same_complex_binding=False)
    found = _deprecations(record)
    assert len(found) == 1
    assert "RuleMonkey 4.0" in str(found[0].message)
    assert found[0].filename == __file__


@needs_rm
def test_the_session_warns_where_the_caller_turns_it_off():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with bngsim.RuleMonkeySession(_xml(), block_same_complex_binding=False):
            pass
    found = _deprecations(record)
    assert len(found) == 1
    assert found[0].filename == __file__


@needs_rm
def test_the_default_does_not_warn():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        bngsim.Simulator(_model(), method="rm", xml_path=_xml())
        bngsim.Simulator(_model(), method="rm", xml_path=_xml(), block_same_complex_binding=True)
        with bngsim.RuleMonkeySession(_xml()):
            pass
    assert _deprecations(record) == []


@needs_nf
def test_nfsim_keeps_the_option_without_a_warning():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        bngsim.Simulator(_model(), method="nf", xml_path=_xml(), block_same_complex_binding=False)
        with bngsim.NfsimSession(_xml(), block_same_complex_binding=False):
            pass
    assert _deprecations(record) == []
