"""``block_same_complex_binding=False`` is refused on RuleMonkey.

RuleMonkey 3.17.0 removed the mode and always runs as ``True`` does, so both
RuleMonkey paths raise a ``UsageError`` for ``False`` that names ``method="nf"``,
and take ``True``. Both NFsim paths keep the option.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import numpy as np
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


def _xml() -> str:
    return str(DATA / f"{NAME}.xml")


def _simulator(method: str, **options) -> bngsim.Simulator:
    model = bngsim.Model.from_net(str(DATA / f"{NAME}.net"))
    return bngsim.Simulator(model, method=method, xml_path=_xml(), **options)


def _run(method: str, **options) -> np.ndarray:
    result = _simulator(method, **options).run(t_span=(0, 5), n_points=6, seed=1)
    return np.asarray(result.observables)


def _session_run(session_type: type, **options) -> np.ndarray:
    with session_type(_xml(), **options) as session:
        session.initialize(seed=1)
        return np.asarray(session.simulate(0.0, 5.0, n_points=6).observables)


@needs_rm
@pytest.mark.parametrize(
    "build",
    [
        lambda: _simulator("rm", block_same_complex_binding=False),
        lambda: _simulator("nf_exact", block_same_complex_binding=False),
        lambda: bngsim.RuleMonkeySession(_xml(), block_same_complex_binding=False),
    ],
    ids=["rm", "nf_exact", "session"],
)
def test_false_is_refused_and_the_error_names_nf(build):
    with pytest.raises(
        bngsim.UsageError, match=r'block_same_complex_binding=False .* method="nf"'
    ) as caught:
        build()
    assert caught.value.code == "usage.method_unsupported"
    assert {"kind": "use_method", "method": "nf"} in caught.value.remedies


@needs_rm
def test_true_runs_as_the_default_does():
    """The trajectory of a seed is the default's, and nothing is warned of."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = _run("rm")
        assert default[0].tolist() != default[-1].tolist()
        np.testing.assert_array_equal(_run("rm", block_same_complex_binding=True), default)
        session = _session_run(bngsim.RuleMonkeySession)
        np.testing.assert_array_equal(
            _session_run(bngsim.RuleMonkeySession, block_same_complex_binding=True), session
        )


@needs_nf
def test_nfsim_still_runs_with_false():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for counts in (
            _run("nf", block_same_complex_binding=False),
            _session_run(bngsim.NfsimSession, block_same_complex_binding=False),
        ):
            assert counts.shape[0] == 6
            assert counts[0].tolist() != counts[-1].tolist()
