"""#1818, #2173: NF models the nightly runs neither engine on.

Legacy NFsim v1.14.3 stopped firing partway through every run of
AMPK_MTORC1_ULK1_v2, and bngsim-NF did too until #1821. The nightly's PASS on
that row compared two frozen ensembles, and ``NF_INVALID_REF`` held the model:
its row was REFERENCE_FAILED with ``reference_refusal="known_invalid"``. NFsim 2.0.1
runs it to the end, as bngsim-NF does, but neither finishes 10 replicates within the
nightly's caps (#2173). So the model is now in ``NF_OVER_BUDGET``, whose rows are
REFERENCE_FAILED with ``reference_refusal="over_budget"``: the reference is valid, the
budget is what stops the comparison. These tests pin both catalogues, the rows and
the worker's early return without running any engine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bng_parity"))

import bng_stoch_run as bsr  # noqa: E402
from _core import Outcome  # noqa: E402

AMPK = "AMPK_MTORC1_ULK1_v2"


def _nf_job_stems() -> dict[str, list[str]]:
    jobs = json.loads((HERE.parent / "bng_parity" / "jobs.json").read_text())
    jobs = jobs["jobs"] if isinstance(jobs, dict) else jobs
    stems: dict[str, list[str]] = {}
    for job in jobs:
        if job.get("method") == "stochastic" and "nf" in (job["params"].get("methods") or []):
            stems.setdefault(Path(job["model_id"]).stem, []).append(job["model_id"])
    return stems


def test_ampk_is_catalogued_over_budget_with_its_evidence():
    art = bsr.NF_OVER_BUDGET.get(AMPK)
    assert art is not None
    assert art["issue"] == "#2173"
    # The entry says that NFsim 2.0.1 runs the model, what each engine costs against
    # which cap, and why the model was in NF_INVALID_REF before.
    for fact in ("NFsim 2.0.1", "190 s", "180 s", "88.5 s", "1,800 s", "#1818", "#1821"):
        assert fact in art["reason"], fact
    # A valid reference is not catalogued as an invalid one (#2173).
    assert AMPK not in bsr.NF_INVALID_REF


@pytest.mark.parametrize(
    ("stem", "facts"),
    [
        ("nfsim_aggregation_gelation", ("NFsim 2.0.1", "NFsim 2.0.2", "0.74 s", "270 s")),
        ("Model_ZAP", ("NFsim 2.0.1", "NFsim 2.0.2", "61 s", "3.5 s")),
    ],
)
def test_the_models_nfsim_2_0_2_walks_are_over_budget(stem, facts):
    """NFsim 2.0.2 (BioNetGen 2.9.6) slows on a growing complex that bngsim's
    vendored NFsim walks no more: the reference stays valid, and only the budget
    stops it, so the row is over_budget and runs neither engine."""
    art = bsr.NF_OVER_BUDGET.get(stem)
    assert art is not None and art["issue"] == "#2135"
    for fact in (*facts, "getSpeciesCompartment" if "gel" in stem else "complex walk", "1,800 s"):
        assert fact in art["reason"], fact
    assert stem not in bsr.NF_INVALID_REF
    row = bsr.not_run_reference("nf", stem)
    assert row is not None and row["reference_refusal"] == "over_budget"
    assert bsr._OUTCOME[row["status"]] is Outcome.REFERENCE_FAILED


def test_every_entry_names_one_nf_job_and_is_in_one_table():
    """A stale entry, or one that matches two models, would hide a row silently."""
    stems = _nf_job_stems()
    tables = (bsr.NF_INVALID_REF, bsr.NF_OVER_BUDGET, bsr.NF_KNOWN_REF)
    for table in tables[:2]:
        for stem in table:
            assert len(stems.get(stem, [])) == 1, (stem, stems.get(stem))
            assert sum(stem in t for t in tables) == 1, stem


def test_an_over_budget_row_is_reference_failed_and_its_note_says_why():
    row = bsr.not_run_reference("nf", AMPK)
    assert row is not None
    assert bsr._OUTCOME[row["status"]] is Outcome.REFERENCE_FAILED
    assert row["reference_refusal"] == "over_budget"
    assert row["value"] is None
    # A verdict file keeps the first 200 characters of the exception as the note.
    note = row["exception"][:200]
    assert "over_budget" in note and "#2173" in note and "NF_OVER_BUDGET" in note
    assert "known_invalid" not in note and "valid" in note
    assert "Neither engine ran" in note
    assert bsr.NF_OVER_BUDGET[AMPK]["reason"] in row["comment"]


def test_an_invalid_reference_row_is_still_known_invalid(monkeypatch):
    monkeypatch.setitem(bsr.NF_INVALID_REF, "m", {"issue": "#1", "reason": "It froze."})
    row = bsr.not_run_reference("nf", "m")
    assert bsr._OUTCOME[row["status"]] is Outcome.REFERENCE_FAILED
    assert row["reference_refusal"] == "known_invalid"
    note = row["exception"][:200]
    assert "known_invalid" in note and "#1" in note and "NF_INVALID_REF" in note
    assert "Neither engine ran" in note
    assert "It froze." in row["comment"]


def test_only_a_catalogued_model_on_the_nf_track_is_refused():
    assert bsr.not_run_reference("ssa", AMPK) is None
    assert bsr.not_run_reference("nf", "some_other_model") is None


def test_the_worker_runs_neither_engine_nor_reads_the_archive(tmp_path, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("an engine, a build or the archive was reached")

    monkeypatch.setattr(bsr, "Legacy", must_not_run)
    for name in ("generate_xml", "generate_network", "bn_nf_xml", "nfsim_run"):
        monkeypatch.setattr(bsr.bc, name, must_not_run)

    bngl = tmp_path / f"{AMPK}.bngl"
    bngl.write_text("begin model\nend model\n")
    spec = {
        "key": f"{AMPK}|stochastic",
        "model_id": f"original/bngl_models/my_models/ode/{AMPK}.bngl",
        "method": "stochastic",
        "metric": "mean_zscore",
        "tol": 5.0,
        "track": "nf",
        "bngl": str(bngl),
        "legacy_bin": None,
        "legacy_label": "NFsim",
        # A replay night, as six nights a week are: the archive is not opened.
        "reference_archive": str(tmp_path / "archive"),
    }
    out: list[dict] = []

    class Q:
        def put(self, item):
            out.append(item)

    bsr._worker(spec, Q())
    assert len(out) == 1
    assert out[0]["status"] == "reference_failed"
    assert out[0]["reference_refusal"] == "over_budget"
    assert out[0]["model_id"] == spec["model_id"]
    assert set(out[0]["timing"]) == {"warmup"}  # no build, no ensemble


def test_the_committed_baseline_holds_the_row_the_nightly_extracts():
    """The baseline's line for AMPK is what verdicts.py makes of this row, so an
    edit to the row's text that the baseline did not follow fails here, not on
    the next night."""
    import verdicts

    model_id = f"original/bngl_models/my_models/ode/{AMPK}.bngl"
    row = bsr.not_run_reference("nf", AMPK)
    report = {
        "results": [
            {
                "model_id": model_id,
                "method": "stochastic",
                "outcome": bsr._OUTCOME[row["status"]].value,
                "subclass": None,
                "exception": row["exception"],
                "comment": row["comment"],
                "timing": {"warmup": {}},
            }
        ]
    }
    got = verdicts.extract_core(report)[f"{model_id}|stochastic"]
    baseline = json.loads((HERE.parent / "nightly" / "baselines" / "bng_nf.json").read_text())
    assert baseline["cases"][f"{model_id}|stochastic"] == got


def test_the_matrix_does_not_show_bngsim_as_run():
    import generate_bng_matrix as gbm

    timing = {"warmup": {}}
    bn_cell = gbm.render_bngsim_stoch_cell("REFERENCE_FAILED", timing, "nf")
    leg_cell = gbm.render_legacy_stoch_cell("REFERENCE_FAILED", timing, "nf", "NFsim")
    assert "NOT RUN" in bn_cell and "verdict-pass" not in bn_cell
    assert "bngsim ran fine" not in leg_cell and "neither engine ran" in leg_cell
    assert "no usable NFsim reference" in leg_cell
    # An over-budget row says it is the budget, not the reference.
    bn_cell = gbm.render_bngsim_stoch_cell("REFERENCE_FAILED", timing, "nf", None, "over_budget")
    leg_cell = gbm.render_legacy_stoch_cell(
        "REFERENCE_FAILED", timing, "nf", "NFsim", None, "over_budget"
    )
    assert "NOT RUN" in bn_cell and "budget" in bn_cell and "no usable" not in bn_cell
    assert "budget" in leg_cell and "no usable" not in leg_cell
    assert "neither engine ran" in leg_cell
    # A row where bngsim did run and the legacy engine errored still reads as before.
    ran = {"bngsim": {"rep_median_sec": 1.0, "n_rep": 10}}
    assert "NOT RUN" not in gbm.render_bngsim_stoch_cell("REFERENCE_FAILED", ran, "nf")
    assert "bngsim ran fine" in gbm.render_legacy_stoch_cell(
        "REFERENCE_FAILED", ran, "nf", "NFsim"
    )
