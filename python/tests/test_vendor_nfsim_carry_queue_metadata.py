"""``vendor_nfsim.py --verify-clean`` checks that VENDOR.json copies CARRY_QUEUE.

A refresh writes CARRY_QUEUE into ``third_party/nfsim/VENDOR.json``. The
byte-match tripwire leaves VENDOR.json out, and the queue was checked only
against the patch series, so an edit to CARRY_QUEUE without a refresh left
VENDOR.json describing the old queue with every check passing.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_NFSIM = REPO_ROOT / "scripts" / "vendor_nfsim.py"

pytestmark = pytest.mark.skipif(
    not VENDOR_NFSIM.exists(),
    reason="scripts/ is not in this checkout (installed package)",
)


@pytest.fixture(scope="module")
def vendor() -> types.ModuleType:
    name = "_vendor_nfsim_carry_queue_metadata_under_test"
    spec = importlib.util.spec_from_file_location(name, VENDOR_NFSIM)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[name]
        raise
    return mod


def _metadata_problems(vendor) -> list[str]:
    return [p for p in vendor.verify_carry_queue_matches_patches() if "VENDOR.json" in p]


def test_the_vendored_tree_copies_the_queue(vendor):
    assert _metadata_problems(vendor) == []


def test_a_queue_edited_without_a_refresh_is_caught(vendor, monkeypatch):
    queue = copy.deepcopy(list(vendor.CARRY_QUEUE))
    queue[-1]["status"] += " Edited."
    monkeypatch.setattr(vendor, "CARRY_QUEUE", tuple(queue))
    problems = _metadata_problems(vendor)
    assert len(problems) == 1
    assert "records a carry_queue that differs from CARRY_QUEUE" in problems[0]


def test_a_tree_with_no_metadata_is_left_to_the_other_checks(vendor, monkeypatch, tmp_path):
    monkeypatch.setattr(vendor, "VENDOR_DIR", tmp_path)
    assert _metadata_problems(vendor) == []


def test_the_queue_written_at_a_refresh_reads_back_equal(vendor, monkeypatch, tmp_path):
    """The comparison holds through the JSON a refresh writes (tuples become lists)."""
    (tmp_path / vendor.METADATA_NAME).write_text(
        json.dumps({"carry_queue": list(vendor.CARRY_QUEUE)}, indent=2) + "\n"
    )
    monkeypatch.setattr(vendor, "VENDOR_DIR", tmp_path)
    assert _metadata_problems(vendor) == []
