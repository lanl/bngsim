"""A stack's record merge takes its rows column by column (issue #2349).

``Result.squeeze`` merges its rows' records key by key (``_record._agree``):
what they all hold alike, and ``None`` with the path where they differ. It
looked every key up in every row, and on an ensemble of short replicates (the
DSMTS dimerisation's 100) that merge was a third of the run. Rows of one call
have one key order, so the merge now takes them column by column, and a column
of plain values of one type that are all equal is taken whole. The oracle is
the merge before the change, kept here: the same merged record and the same
paths for every input, NaNs, -0.0, bools beside ints and keys in another order
or missing included.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import bngsim
import pytest
from bngsim import _record

_DIFFER = _record._DIFFER


def _agree_before(values: list[Any], path: str, differ: list[str]) -> Any:
    """_record._agree as it was before issue #2349."""
    first = values[0]
    if all(isinstance(v, dict) for v in values):
        keys = list(dict.fromkeys(k for v in values for k in v))
        return {
            k: _agree_before(
                [v.get(k, _DIFFER) for v in values], f"{path}.{k}" if path else k, differ
            )
            for k in keys
        }
    if any(v is _DIFFER for v in values) or not all(_record._same(v, first) for v in values[1:]):
        differ.append(path)
        return None
    return first


def _both(values: list[Any]) -> None:
    got_differ: list[str] = []
    want_differ: list[str] = []
    got = _record._agree(copy.deepcopy(values), "", got_differ)
    want = _agree_before(copy.deepcopy(values), "", want_differ)
    assert repr(got) == repr(want)
    assert got_differ == want_differ


NAN = float("nan")

CASES = {
    "alike": [{"a": 1, "b": "x", "c": None, "d": 2.5}] * 3,
    "one_differs": [{"a": 1, "b": 2.0}, {"a": 1, "b": 2.0}, {"a": 1, "b": 3.0}],
    "nan_objects": [{"a": NAN}, {"a": float("nan")}, {"a": math.nan}],
    "nan_and_number": [{"a": NAN}, {"a": 1.0}],
    "signed_zero": [{"a": 0.0}, {"a": -0.0}],
    "bool_and_int": [{"a": True}, {"a": 1}],
    "int_and_float": [{"a": 1}, {"a": 1.0}],
    "key_order": [{"a": 1, "b": 2}, {"b": 2, "a": 1}],
    "missing_key": [{"a": 1, "b": 2}, {"a": 1}],
    "extra_key": [{"a": 1}, {"a": 1, "c": 3}],
    "nested": [
        {"run": {"x": [1.0, 2.0], "y": {"z": NAN}}},
        {"run": {"x": [1.0, 2.0], "y": {"z": NAN}}},
    ],
    "lists_differ": [{"a": [1.0, 2.0]}, {"a": [1.0, 3.0]}],
    "dict_beside_value": [{"a": {"b": 1}}, {"a": 1}],
    "one_row": [{"a": 1, "b": [NAN]}],
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_merge_is_the_one_before(name):
    _both(CASES[name])


def test_the_records_of_an_ensemble_merge_as_before():
    model = bngsim.Model.from_antimony_string(
        "species A = 30, B = 0; J1: A => B; 0.1*A; J2: B => A; 0.05*B;"
    )
    rows = bngsim.Simulator(model, method="ssa").run_replicates(
        5, seed=3, t_span=(0.0, 10.0), n_points=6
    )
    parts = [_record.run_and_backend(r._run_info) for r in rows]
    _both([p[0] for p in parts])
    _both([p[1] for p in parts])
    stack = bngsim.Result.squeeze(rows)
    assert "run.wall_time_s" in stack._record_differs
    assert stack._run_info["run"]["method"] == "ssa"
