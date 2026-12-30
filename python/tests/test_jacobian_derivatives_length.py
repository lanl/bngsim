"""The derivatives of a model's rate laws can be too long together, though each
law is under the limit of issue #1255 (``test_jacobian_written_out_decline``).

BIOMD0000000628 has one function that sums 46 observables and is read by the
laws of many reactions. On the previous engine it writes out to 21 thousand
characters, past the limit for one law, so the model ran on the finite-difference
Jacobian. The held engine's copy of it, with the pulse's conditions as flags, is
17.8 thousand, just under. So it was derived, and its Jacobian was one C function
of 11 MB: a first result took 34 s and 12 GB under MIR, and 24 s and 2.4 GB under
cc. The finite-difference Jacobian takes as many steps, and 2.5 s and 0.3 GB.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _codegen
from bngsim import _jacobian as J

#: Three laws. The engine carries v2, whose stoichiometry is not whole, as one
#: reaction for each of its species, all with the one law.
_MODEL = """
compartment c = 1;
species A in c = 3, B in c = 2, C in c = 1, D in c = 0;
k1 = 0.5; k2 = 0.3; k3 = 0.2; K = 1.5;
v1: A -> B; c*k1*A/(K + A + B);
v2: B -> 1.5 C + 0.5 D; c*k2*B/(K + B + C);
v3: C -> A; c*k3*C/(K + C + A);
"""


@pytest.fixture(autouse=True)
def _default_budget(monkeypatch, tmp_path):
    monkeypatch.delenv("BNGSIM_JAC_DERIV_BUDGET_S", raising=False)
    monkeypatch.delenv("BNGSIM_JAC_TERMS_CACHE", raising=False)
    monkeypatch.setattr(J, "_TERMS_CACHE_DIR", tmp_path / "records")


@pytest.fixture
def derived(monkeypatch):
    """The laws derived, with the length of each one's derivatives."""
    seen: list[tuple[str, int]] = []
    real = J.build_per_species_terms

    def deriving(rate_expr, *a, **k):
        terms = real(rate_expr, *a, **k)
        seen.append((rate_expr, sum(len(e) for _j, e in terms)))
        return terms

    monkeypatch.setattr(J, "build_per_species_terms", deriving)
    return seen


def _model():
    return bngsim.Model.from_antimony_string(_MODEL)


def _attach():
    model = _model()
    model.prepare_analytical_jacobian()
    return model


def _run(**kw):
    model = _model()
    sim = bngsim.Simulator(model, method="ode", **kw)
    r = sim.run(t_span=(0.0, 10.0), n_points=11, rtol=1e-9, atol=1e-12)
    return model, np.asarray(r.species)


def test_the_length_is_counted_once_a_law(derived, monkeypatch):
    """At the limit the Jacobian is kept and one character under it is not. The
    law of v2 counts once, as the compiled Jacobian writes it once."""
    model = _attach()
    assert model.analytical_jacobian_status == "complete"
    assert len(model._core.functional_jacobian_context()["functional_reactions"]) > 3
    assert len(derived) == 3
    total = sum(n for _law, n in derived)

    monkeypatch.setenv("BNGSIM_JAC_TERMS_CACHE", "0")
    monkeypatch.setattr(J, "_DERIVATIVES_TEXT_LIMIT", total)
    assert _attach().analytical_jacobian_status == "complete"
    monkeypatch.setattr(J, "_DERIVATIVES_TEXT_LIMIT", total - 1)
    decline = _attach().analytical_jacobian_decline
    assert decline["kind"] == "derivatives_too_long"
    assert f"{total:,}" in decline["reason"]
    assert "BNGSIM_JAC_DERIV_BUDGET_S=inf" in decline["reason"]


def test_a_declined_model_runs_as_fd(monkeypatch):
    monkeypatch.setattr(J, "_DERIVATIVES_TEXT_LIMIT", 10)
    model, y = _run()
    assert model.analytical_jacobian_decline["kind"] == "derivatives_too_long"
    _fd, y_fd = _run(jacobian="fd")
    np.testing.assert_array_equal(y, y_fd)


def test_it_stops_at_the_law_that_passes_and_the_next_attach_derives_nothing(
    derived, monkeypatch, caplog
):
    monkeypatch.setattr(J, "_DERIVATIVES_TEXT_LIMIT", 10)
    with caplog.at_level(logging.INFO, logger="bngsim"):
        cold = _attach()
        lines = [r.getMessage() for r in caplog.records if "derivatives" in r.getMessage()]
        assert len(lines) == 1, lines
        assert len(derived) == 1
        caplog.clear()
        warm = _attach()
        assert len(derived) == 1, "the kept decline derived a law again"
        assert [r.getMessage() for r in caplog.records if "derivatives" in r.getMessage()] == lines
    assert warm.analytical_jacobian_decline == cold.analytical_jacobian_decline
    assert warm.analytical_jacobian_decline["kind"] == "derivatives_too_long"


def test_the_limit_goes_with_the_budget(monkeypatch):
    base = J._DEFAULT_DERIVATION_BUDGET_S
    assert J._derivatives_text_limit(base) == J._DERIVATIVES_TEXT_LIMIT
    assert J._derivatives_text_limit(base / 100) == J._DERIVATIVES_TEXT_LIMIT
    assert J._derivatives_text_limit(3 * base) == 3 * J._DERIVATIVES_TEXT_LIMIT
    assert J._derivatives_text_limit(None) == math.inf


@pytest.mark.parametrize("raised", ["1e6", "inf"])
def test_a_kept_record_answers_only_for_the_limit_it_was_written_under(monkeypatch, raised):
    """A decline kept under the base budget must not answer for a budget that
    allows the length, nor terms kept under that one for the base budget."""
    monkeypatch.setattr(J, "_DERIVATIVES_TEXT_LIMIT", 10)
    assert _attach().analytical_jacobian_decline["kind"] == "derivatives_too_long"
    monkeypatch.setenv("BNGSIM_JAC_DERIV_BUDGET_S", raised)
    assert _attach().analytical_jacobian_status == "complete"
    monkeypatch.delenv("BNGSIM_JAC_DERIV_BUDGET_S")
    assert _attach().analytical_jacobian_decline["kind"] == "derivatives_too_long"


def test_biomd0000000628_is_not_handed_a_jacobian_of_megabytes(monkeypatch):
    """The model that set the limit: its source for the compiler, which was 11.4
    million characters, and the previous engine's 0.17 million."""
    path = Path(__file__).resolve().parents[2] / "benchmarks/sbml_events/BIOMD0000000628.xml"
    if not path.exists():
        pytest.skip("benchmarks/sbml_events is not in this checkout")
    monkeypatch.setenv("BNGSIM_CODEGEN_JIT", "mir")
    sources = []
    real = _codegen.prepare_model_codegen_source

    def preparing(model):
        sources.append(real(model))
        return sources[-1]

    monkeypatch.setattr(_codegen, "prepare_model_codegen_source", preparing)
    bngsim.Simulator(bngsim.Model.from_sbml(str(path)), method="ode")
    if not bngsim.HAS_MIR:
        return
    assert sources and all(sources)
    assert max(map(len, sources)) < 1_000_000
