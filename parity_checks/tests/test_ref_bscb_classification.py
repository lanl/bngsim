"""GH #183 / #1549 / #2173: known reference-side NF divergences.

A DIFF on a catalogued NF model, where legacy NFsim is the outlier against an
independent oracle (BNG2.pl's network, RuleMonkey, an analytic answer), is a
reference-side bug, not a bngsim defect. The stochastic matrix keeps the honest
DIFF verdict but tags the row ``subclass="ref_bscb"`` so it renders KNOWN REF
(non-scoring) instead of being read as a bngsim bug. These tests pin that tagging and
its rendering without running any engine. NFsim 2.0.1 fixed every fault the
catalogue held against NFsim 1.14.3 (#2173), so the tagging is tested on an entry
the test installs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bng_parity"))

import bng_stoch_run as bsr  # noqa: E402
import generate_bng_matrix as gbm  # noqa: E402

# NFsim 1.14.3's faults, each fixed in NFsim 2, on the models the catalogue excused
# for them. Against NFsim 2.0.1 every one passes, with bngsim-NF's trajectories.
FIXED_IN_NFSIM_2 = (
    "ode_vs_nf_discrepancy",
    "debug",
    "debug_v3",
    "overlap_rules2",
    "testrings_wsh",
    "blbr_rings_posner1995",
    "bench_blbr_rings_posner1995",
    "ft_clamped_species_strict",
    "ft_cooperative_binding",
    "error",
)


@pytest.fixture
def catalogued(monkeypatch):
    """A catalogue entry, as one against the current reference would read."""
    monkeypatch.setitem(
        bsr.NF_KNOWN_REF,
        "ring_model",
        {
            "issue": "GH #1549",
            "reason": "Legacy NFsim breaks a ring bond through A.B -> A + B, which BNG2.pl's "
            "network keeps.",
        },
    )
    return "ring_model"


def test_no_model_nfsim_2_runs_right_is_still_excused():
    """A model whose fault NFsim 2 fixed scores again: a DIFF there is bngsim's."""
    assert not set(FIXED_IN_NFSIM_2) & set(bsr.NF_KNOWN_REF)


def test_no_entry_blames_same_complex_binding():
    """Legacy NFsim blocks same-complex binding under -cb, which every job now gets
    (#1549), so no entry may still give that as its cause."""
    for stem, art in bsr.NF_KNOWN_REF.items():
        assert "-bscb" not in art["reason"] and "no -bscb" not in art["issue"], stem


def test_annotate_tags_known_nf_diff_keeps_verdict(catalogued):
    res = {"comment": "frac_pass 0.93", "status": "diff"}
    out = bsr.annotate_ref_bscb(res, "diff", "nf", catalogued)
    # Verdict is unchanged — still an honest DIFF.
    assert out["status"] == "diff"
    # But sub-classified non-scoring (the "KNOWN REF" label is rendered from this
    # subclass, not spelled into the comment), with a plain-English explanation that
    # attributes the difference to the legacy engine, and the original comment preserved.
    assert out["subclass"] == "ref_bscb"
    assert "NFsim" in out["comment"] and "bngsim is correct" in out["comment"]
    assert "frac_pass 0.93" in out["comment"]  # original comment preserved


def test_annotate_is_noop_for_uncatalogued_or_wrong_track(catalogued):
    # Uncatalogued model: untouched.
    r1 = bsr.annotate_ref_bscb({"comment": "c"}, "diff", "nf", "some_other_model")
    assert "subclass" not in r1
    # Catalogued model but SSA track (NF_KNOWN_REF is NF-only): untouched.
    r2 = bsr.annotate_ref_bscb({"comment": "c"}, "diff", "ssa", catalogued)
    assert "subclass" not in r2
    # Catalogued NF model but a PASS (not a DIFF): untouched.
    r3 = bsr.annotate_ref_bscb({"comment": "c"}, "pass", "nf", catalogued)
    assert "subclass" not in r3
    # A model NFsim 2 fixed, once catalogued: a DIFF there scores.
    r4 = bsr.annotate_ref_bscb({"comment": "c"}, "diff", "nf", "overlap_rules2")
    assert "subclass" not in r4


def test_classify_row_stoch_renders_known_ref_distinctly():
    # ref_bscb DIFF -> KNOWN REF in the TRIAGED (yellow) bucket, NOT FAILED (red) --
    # a DIFF explained away from bngsim, grouped with the other attributed-away cases
    # (matches the docstring/legend and the rr_parity/amici sibling matrices).
    cls, cat = gbm.classify_row_stoch("DIFF", "ref_bscb")
    assert (cls, cat) == ("status-triaged", "KNOWN REF")
    # A plain DIFF is still FAILED — the change is scoped to the tagged subclass.
    assert gbm.classify_row_stoch("DIFF", None) == ("status-failed", "FAILED")
    assert gbm.classify_row_stoch("DIFF") == ("status-failed", "FAILED")
    # An unrelated subclass on a DIFF does not get the KNOWN REF treatment.
    assert gbm.classify_row_stoch("DIFF", "something_else") == ("status-failed", "FAILED")
