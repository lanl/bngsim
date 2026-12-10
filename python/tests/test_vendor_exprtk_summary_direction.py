"""``vendor_exprtk.py --summary`` counts the header diff in the direction a
refresh changes the file.

The summary ran ``git diff --no-index`` from the candidate header to the
vendored one, so it reported the reverse of the refresh: moving from upstream
66883f0 to 1e4a80b, which adds 192 lines and removes 63, it printed "63
insertions(+), 192 deletions(-)".
"""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "vendor_exprtk.py"


def _load() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_vendor_exprtk_summary_direction", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_summary_counts_the_lines_a_refresh_adds_as_insertions(tmp_path):
    vendored = tmp_path / "exprtk.hpp"
    vendored.write_text("one\ntwo\n")
    candidate = b"one\ntwo\nthree\nfour\nfive\n"
    summary = _load().header_diff_summary(vendored, candidate)
    assert "3 insertions(+)" in summary
    assert "deletion" not in summary


def test_the_summary_counts_the_lines_a_refresh_removes_as_deletions(tmp_path):
    vendored = tmp_path / "exprtk.hpp"
    vendored.write_text("one\ntwo\nthree\n")
    summary = _load().header_diff_summary(vendored, b"one\n")
    assert "2 deletions(-)" in summary
    assert "insertion" not in summary
