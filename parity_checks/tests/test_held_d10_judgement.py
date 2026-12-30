"""The committed comparison of the held engine with the previous engine (#2059): the
report is the one its data gives, and the data holds what the verdicts say."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HELD = Path(__file__).resolve().parent.parent / "held_engine"
sys.path.insert(0, str(HELD))

import d10_judgement as J  # noqa: E402


@pytest.fixture(scope="module")
def points():
    return J._lines("points.jsonl")


def test_the_report_is_the_one_the_data_gives():
    assert J.REPORT.read_text() == J.render(), "run: python d10_judgement.py render"


def test_every_listed_point_failed_on_some_draw(points):
    assert len({p["key"] for p in points}) == len(points)
    for p in points:
        assert p["default"]["failed"] or p["held"]["failed"], p["key"]
        assert p["default"]["n"] == p["held"]["n"], p["key"]


def test_amicis_points_pass_on_every_draw():
    known = J.facts()
    assert known["design"] == 818
    assert known["design_failed"] == 0


def test_no_family_fails_more_often_on_the_held_engine():
    for family, v in J._json("records.json")["pooled"].items():
        default, held = (int(v[side].split("/")[0]) for side in "ab")
        assert held <= default, family


def test_a_point_that_fails_more_often_is_a_convergence_row(points):
    worse = {p["key"] for p in points if p["held"]["failed"] > p["default"]["failed"]}
    assert worse == set(J._json("records.json")["worse"])
    assert all("|converge," in key for key in worse)


def test_the_two_records_are_of_one_draw_set_and_suite():
    rec = J._json("records.json")
    for name in ("set", "suite", "host"):
        assert rec["default"][name] == rec["held"][name]
    assert "switches" not in rec["default"]["options"]["sim"]
    assert rec["held"]["options"]["sim"] == {"switches": "held"}


def test_the_slow_points_are_the_ones_run_on_24_draws(points):
    slow = set((J.DATA / "slow.keys").read_text().splitlines())
    for p in points:
        if "|converge," not in p["key"]:
            assert (p["default"]["n"] == 24) == (p["key"] in slow), p["key"]
