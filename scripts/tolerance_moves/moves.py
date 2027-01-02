"""Move each constant of the tolerance table and run the tests that read it (#2072).

Works on a measurement build that knobs.py made, in a state directory that
holds knobs.py's keys.json and everything this script writes:

    moves.py baseline   <state> <checkout> NAME [-n N] [files...]
        Run the suite (or the files given) at the shipped values, recording each
        test's outcome and which constants it read: <state>/baselines/NAME.
        Run it more than once; a test whose outcome differs between runs is
        left out of every move. On a plain build (main, no knobs) it records
        outcomes only: <state>/plain/NAME, which must agree too.
    moves.py readers    <state>
        How many tests read each constant, and how long they take.
    moves.py run        <state> <checkout> --phase A|B [--slots N] [--only k,k]
        Phase A moves each constant to the two ends of its VALUES, on every
        test that read it, to the 30th failure. Phase B moves it to each value
        between, on the tests that failed at either end and those its row of
        the table names (--table, default docs/development/tolerance-table.md
        of the checkout). Where an end stopped at its 30th failure, the tests
        that failed there are not all known, so phase B first walks that side
        from the shipped value out, on every test that reads the constant,
        until a value fails again. Results: <state>/results/<key>/<value>.json.
    moves.py confirm    <state> <checkout> [--slots N]
        Run every failure again at its value; then (control) every test that
        failed anywhere once at the shipped values. A failure counts only if it
        fails again and its test passes in the control. A test whose worker
        dies counts as failed ("crashed"), one past its own time limit as
        "hung"; a run past its wall-clock cap is killed and counts as a hang,
        keeping the outcomes it had. Only a test that passes at the shipped
        values can fail at a moved one: a case marked to fail that fails some
        other way is no failure, and one that passes is a known failure mended.
    moves.py export     <state> OUT.json --commit C --platform P [--files ...]
        The confirmed results, compactly, for cells.py and for the record.

Every pytest run gets BNGPATH from the environment, else
~/Simulations/BioNetGen-2.9.5, and a persistent artifact cache in
<state>/testcache (a new cache per run would compile every model again).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import cells

HERE = Path(__file__).resolve().parent
EPS = 2.220446049250313e-16
MAXFAIL_A = 30
EXCLUDE_FILES = ("python/tests/test_tolerance_table_ratchet.py",)

# The values each constant is moved to: each way by a nearby factor, toward
# the far limits its row names (0, 1 or large), and around any margin its row
# claimed. A new constant needs its list here.
VALUES: dict[str, list] = {
    "kAtAPole": [1, 1e10, 1e50, 1e100, 1e200, 1e300],
    "kFarStartScales": [0, 1e20, 5e24, 1e25, 5e25, 1.5e26, 2e26, 1e30, 1e300],
    "kFarStartFloor": [0, 1e3, 1e5, 1e7, 1e12, 1e20, 1e25, 1e300],
    "kStepsNeverTaken": [0, 1e6, 1e14, 1e17, 1e300],
    "kCreepingSteps": [0, 1000, 10000, 1000000],
    "kInBandScales": [0, 1e-12, 1e-10, 3e-10, 1e-6, 2e-6, 1e-3, 100],
    "kFarAtStepStart": [0, 2, 3, 5],
    "kAtPole": [0, 1, 3, 5],
    "kCarriedToOverflow": [0, 1, 2, 5],
    "kPoleBoxWorth": [0, 1, 4, 16, 64, 1e6],
    "kPoleHalvings": [0, 1, 16, 64, 96, 256, 1e6],
    "kPoleRungs": [0, 1, 2, 3, 4, 8, 16, 48, 1000],
    "kPoleRungShrink": [1, 2, 4, 8, 32, 64, 256, 1e6],
    "kPoleRungGrowth": [1, 2, 4, 6, 10, 12, 15, 32, 1e6],
    "kPoleRungFlat": [0, 1, 1.5, 3, 4, 8, 1e6],
    "kPoleTrust": [0, 1, 2, 4, 8, 32, 64, 1e6],
    "kMaxNamed_1": [0, 1, 2, 10, 1e6],
    "kMaxNamed_2": [0, 1, 2, 10, 1e6],
    "kMaxNamed_3": [0, 1, 2, 10, 1e6],
    "kMaxNamed_4": [0, 1, 2, 10, 1e6],
    "kMaxNamed_5": [0, 1, 2, 10, 1e6],
    "kMaxNamed_6": [0, 1, 2, 10, 1e6],
    "kRhsCallsPerBudgetRead": [1, 16, 128, 512, 4096, 1e5, 1e6, 5e6, 1e7, 1e8, 4e9],
    "kSwitchInstantUlps": [0, 1, 4, 16, 32, 48, 80, 84, 90, 128, 256, 1024, 1e4],
    "kHeldProbeDoublings": [0, 1, 2, 10, 40, 1000],
    "kOrderWindowTolerances": [0, 1, 5, 7, 10, 30, 50, 200, 1000, 1e4, 1e6],
    "kOrderTighten": [1, 2, 5, 10, 30, 50, 200, 1000, 1e4],
    "kOrderConfirmMargin": [0, 0.1, 0.17, 0.5, 1, 1.5, 3, 4, 5, 10, 1e3],
    "kStopLossShare": [0, 1e-3, 0.01, 0.05, 0.2, 1, 2, 2.5, 5, 100],
    "kFirstStepGrowth": [1, 10, 100, 1e3, 5e3, 2e4, 1e5, 1e8],
    "kStepGrowth": [1, 2, 5, 20, 100, 1e4],
    "kSpansAStretch": [0, 0.01, 0.1, 0.125, 0.2, 0.3, 0.4, 0.5, 1, 2],
    "kLookWindow": [0, 1e-4, 1e-3, 0.01, 0.04, 0.1, 0.25, 1],
    "kLookFails": [0, 1, 2, 3, 5, 20, 100, 1e4],
    "kFirstStepRoom": [0, 1, 100, 1000, 4000, 1e5, 1e10],
    "kLooksInsideAt": [
        [],
        [0.5],
        [0.25],
        [0.75],
        [0.1, 0.5, 0.9],
        [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
    ],
    "kLookWatchMost": [0, 1, 10, 100, 1000, 4000, 1e6],
    "kPlainInstantFloor": [
        0,
        1e-320,
        4e-308,
        1e-307,
        1e-200,
        1e-100,
        1e-96,
        1e-90,
        1e-50,
        1e-20,
        1e-10,
        1,
    ],
    "kComovingEntryFraction": [0, 1e-3, 1 / 64, 1 / 32, 1 / 8, 1 / 4, 1 / 2, 0.9, 1],
    "kComovingApproached": [0, 2, 8],
    "kComovingIdle": [0, 1, 8],
    "kComovingPlainFails": [0, 1, 8],
    "kComovingMinStretch": [0, 1e5, 2e6, 2.4e6, 3e6, 3.6e6, 4.5e6, 1e7, 1e10],
    "kLeftBehind": [0, 1, 100, 300, 512, 3000, 4096, 1e5, 1e10],
    "kNoStep": [0, 1e-15, 1e-12, 1e-8, 1e-6, 1e-4, 1e-2, 0.5, 2],
    "kEventJumpRelTol": [0, 1e-12, 1e-10, 1e-9, 1e-7, 1e-6, 1e-4, 1e-2, 1],
    "kEventJumpUlps": [0, 1, 100, 1e4, 1e6, 1e8, 1.35e8, 1e9, 1e12],
    "kEventLimitRatio": [0, 0.5, 0.7, 0.72, 0.8, 0.95, 0.99, 1, 2],
    "kAssignedDerivativeRelTol": [0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 2e-5, 1e-4, 1e-2],
    "kAssignedSmoothRelTol": [0, 1e-6, 1e-4, 5e-4, 2e-3, 1e-2, 0.1, 1],
    "kAssignedFlatSlope": [0, 1e-10, 1e-8, 1e-7, 1e-5, 1e-4, 1e-2, 1],
    "kAssignedDifferenceStep": [2e-7, 5e-7, 2e-6, 1e-5],
    "kEventShiftRelTol": [0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-5, 1e-4, 1e-2, 1],
    "kEventShiftFloor": [0, 1e-15, 1e-12, 1e-10, 1e-8, 1e-6, 1e-3, 1],
    "kEventRootSlack": [0, 0.25, 0.5, 0.55, 1, 2, 8, 16, 100, 1e4],
    "kFiresKept": [0, 1, 2, 8, 32, 128, 4096, 1e6],
    "kCrossingsKept": [0, 1, 1000, 3900, 3990, 4200, 4300, 8192, 1e6],
    "kMarksKept": [0, 1, 1000, 3900, 4200, 8192, 1e6],
    "kOrdersKept": [0, 1, 16, 256, 4096, 1e5, 1e7],
    "kHiddenJumpRelTol": [0, 1e-12, 1e-10, 1e-9, 3e-9, 3e-8, 1e-7, 1e-6, 1e-4, 1e-2, 1],
    "kReadsTime": [-2, -100, 0],
    "kSensFloorEps": [0, EPS / 16, EPS / 4, EPS / 2, 2 * EPS, 4 * EPS, 16 * EPS, 1e-12, 1e-8],
    "kSensFloorTauFraction": [0, 1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 0.1, 1],
    "kSensUnresolvableRelease": [0, 1, 1e2, 1e4, 1e5, 1e7, 1e8, 1e10, 1e15],
    "kSensNoiseRaise": [1, 1.1, 1.5, 3, 10, 100, 1e3, 1e6, 1e12, 1e300],
    "kSensStateShare": [0, 1e-6, 1e-4, 1e-3, 3e-3, 3e-2, 0.1, 1, 100],
    "kTransversalityRelFloor": [0, 1e-12, 1e-10, 1e-9, 4e-9, 6e-9, 2e-8, 1e-7, 1e-6, 1e-4, 1e-2],
    "kRestartMoveReach": [0, 1, 10, 14, 15, 15.5, 20, 32, 100, 1000, 1400, 1600, 1e4, 1.6e4, 1e6],
    "kStateSwitchNudgeStart": [0, 1, 8, 16, 32, 48, 64, 128, 512, 1024, 4096, 1e5],
    "kStateSwitchNudgeGrowth": [1.5, 2, 4, 6, 10, 10.5, 11, 12, 16, 64],
    "kStateSwitchNudgeTries": [0, 1, 3, 5, 7, 8, 12, 20],
    "kStateSwitchContinuousRelTol": [0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-5, 1e-4, 1e-2, 1],
    "kStateSwitchExtendedRoundoff": [0, 1, 4, 8, 32, 64, 1e3, 1e6],
    "kStateSwitchBend": [0, 0.125, 0.5, 1, 4, 16, 64, 1e4],
    "kStateSwitchApartUlps": [0, 1, 4, 8, 32, 64, 1e3, 1e6],
    "kStateSwitchTreadDoublings": [0, 1, 2, 4, 8, 12, 15, 32],
    "kStateSwitchSumRoundoff": [0, 0.5, 1, 4, 16, 64, 1024, 1e6],
    "kStateSwitchAgreeRoundoff": [0, 1, 4, 6, 7, 8, 12, 32, 64, 1024, 1e6],
    "kStateSwitchLandingSteps": [
        [],
        [0.8],
        [1.25, 1.5625, 0.8, 0.64],
        [0.9, 0.81, 1.1, 1.21],
        [0.5, 0.25, 2, 4],
    ],
    "kStateSwitchRememberSteps": [0, 1, 2, 8, 16, 32, 128, 1024, 1e6],
    "kStateSwitchRootSlack": [0, 0.5, 1, 2, 8, 16, 64, 1e4],
    "kComovingStateSwitchRelTol": [0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 1e-3, 1e-2, 1],
    "kStateSwitchGapRatio": [0, 0.25, 0.5, 0.55, 0.6, 0.65, 0.75, 0.8, 0.9, 1, 1.5],
    "kStateSwitchTauAgreeTol": [0, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 0.5, 1, 10],
    "kStateSwitchZeroHold": [
        0,
        5e-324,
        2.0**-1022,
        2.0**-200,
        2.0**-60,
        2.0**-52,
        2.0**-45,
        2.0**-30,
        1e-6,
        1,
    ],
    "kStateSwitchResolveMargin": [0, 0.5, 1, 2, 3, 3.5, 4.5, 5, 6, 8, 16, 100],
    "kStateSwitchResolveSamples": [0, 1, 2, 4, 8, 32, 64],
    "kStateSwitchResolveHalvings": [4, 5, 8, 16, 30, 60, 1000],
    "kStateSwitchResolveRefineShare": [0, 0.01, 0.1, 0.5, 0.75, 1, 2],
    "kStateSwitchResolveRefinements": [0, 1, 4, 8, 16, 32, 100],
    "kStateSwitchSmoothShare": [0, 1e-6, 1e-4, 1e-3, 0.01, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 1],
    "kCrossingStepShare": [0, 0.01, 0.1, 0.5, 2, 10, 100, 300, 500, 1e4, 1e8],
    "kCrossingRetakesMost": [0, 1, 2, 10, 1e6],
    "kScreenSpan": [0, 1e-4, 1 / 256, 1 / 32, 1 / 16, 0.25, 0.5, 0.8, 1, 2],
    "kNothing": [0, 1e-300, 1e-200, 1e-100, 1e-20, 1e-6, 1],
    "kColumnStill": [0, 1e-12, 1e-9, 1e-3, 1e-2, 0.1, 1, 10],
    "kColumnStillTolerances": [0, 1, 10, 30, 1e3, 1e5, 1e6, 1e8],
    "kExactSpeciesUlps": [0, 1, 8, 16, 256, 1e3, 1e6, 1e9, 1e10, 1e12],
    "kStateSwitchHoldAfter": [0, 1, 2, 3, 8, 1e6],
    "kStateSwitchHoldStepGap": [0, 1, 4, 100],
    "kStateSwitchHoldShare": [0, 0.1, 0.25, 1, 2, 10],
    "kStateSwitchHoldGradKept": [0, 0.25, 0.5, 0.9, 1, 2],
    "kStateSwitchHoldMaxSpecies": [0, 1, 2, 8, 64, 1e6],
    "kSameTurn": [0, 1e-14, 1e-12, 1e-6, 1e-2, 1, 1e6],
    "kHeldSlideOffset": [0, 0.01, 0.1, 0.5, 1, 2, 10],
    "kHeldSlideFlowKept": [0, 0.01, 0.1, 0.5, 1, 10],
    "kHeldSlideCheckSteps": [0, 1, 4, 16, 32, 128, 256, 1000, 4000, 1e6],
    "kHeldSlideFailShare": [0, 0.01, 0.1, 0.5, 0.75, 1, 1.01, 10],
    "kHeldSlideCrawl": [0, 1e-5, 1e-4, 2.5e-4, 5e-4, 7e-4, 2e-3, 1e-2, 0.1, 1],
    "kColumnStartSteps": [0, 1, 100, 250, 600, 1000, 1e6, 1e8],
    "kTooShort": [0, 1e-30, 1e-16, 1e-9, 1e-6, 1e-3, 1],
    "kTooShortInARow": [1, 30, 300, 1000, 1e5, 1e7, 1e9],
    "kTimeIsFine": [0, 1e-4, 1e-3, 3e-3, 0.1, 1, 10, 30, 100, 1e3, 1e6],
    "kMostSlides": [0, 1, 2, 3, 8, 100],
    "kSlidesApart": [0, 1e-12, 1e-9, 1e-4, 1e-2, 1, 1e6],
    "kGolden_1": [0, 0.25, 0.5, 0.55, 0.7, 0.9, 0.99, 1],
    "kStateSwitchSlideRelTol": [0, 1e-12, 1e-9, 1e-4, 1e-2, 0.5, 0.99, 1, 2],
    "kStateSwitchSlideUlps": [0, 1, 4, 8, 16, 256, 512, 4096, 1e6],
    "kStateSwitchSlideWidenings": [0, 1, 3, 4, 5, 6, 8, 10, 16, 30],
    "kStateSwitchHeld": [0, 0.01, 0.1, 0.5, 0.75, 0.9, 1, 1.1, 1.5, 2, 10],
    "kRestReadShare": [0, 1e-6, 1e-5, 4e-5, 1e-4, 4e-4, 2e-3, 1e-2, 0.1, 1],
    "kRestReadFiner": [1, 1.2, 1.5, 2, 4, 64, 1e3, 1e6],
    "kStalledSwitchUlps": [0, 0.5, 1, 2, 4, 8, 32, 64, 256, 1e4],
    "kStalledRefuseSteps": [0, 1, 2, 3, 5, 10, 50, 100, 400, 1e4, 1e8],
    "kWatchSteps": [1, 2, 4, 16, 64, 1000, 1e6],
    "kRootStepGrid": [1, 4, 16, 32, 64],
    "kMostAhead": [0, 1, 100, 700, 900, 1900, 2100, 1e4, 1e6],
    "kPoint_1": [[], [-1, 1], [-2, 2], [-4, -2, -1, 1, 2, 4]],
    "kPoint_2": [[-4, -2, 2, 4], [-1, -0.5, 0.5, 1], [-8, -4, 4, 8], [-3, -1, 1, 3]],
    "CHATTER_LIMIT": [0, 1, 5, 10, 25, 100, 1000, 1e5, 2e5],
    "REARM_TOL_FACTOR": [0, 1, 32, 1e4, 1e6, 1e12],
    "CASCADE_LIMIT": [0, 1, 100, 1e4, 5e4, 2e5, 1e6],
    "kStartHoldUlps": [0, 1, 100, 1e3, 3e3, 3e4, 1e5, 5e5, 7e5, 1e6, 1e8],
    "kEven": [1, 2, 3, 4, 8, 32, 64],
    "kGolden_2": [0, 0.25, 0.5, 0.55, 0.7, 0.9, 0.99, 1],
    "floor_unresolvable_cap": [0, 1, 10, 50, 100, 200, 1e4, 1e6, 1e10],
    "kMinAtolS": [0, 5e-324, 1e-300, 1e-100, 1e-20],
    "ladder_first": [1e-12, 1e-9, 1e-8, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1],
    "ladder_ratio": [1.05, 1.1, 1.5, 3, 3.16, 5, 10, 100],
    "kClampNoiseAtols": [0, 1, 1e2, 1e4, 1e5, 1e7, 1e8, 5e8, 2e9, 1e12, 1e300],
}


def _norm(nid: str) -> str:
    """A node id with any checkout's path in its parameters made the same:
    a plain build and the measurement build run from different checkouts."""
    return re.sub(r"(?:/[\w.+-]+)+?/(?=(?:tests|python)/)", "<root>/", nid)


def fname(v) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]", "_", str(v))


def far_values(values: list) -> list:
    if values and isinstance(values[0], list):
        return [values[0], values[-1]]
    return [min(values), max(values)]


class State:
    """A state directory: keys.json, baselines/, plain/, results/."""

    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.keys = [
            m for m in json.loads((self.dir / "keys.json").read_text()) if m["type"] != "event"
        ]
        self.id = {m["key"]: m["id"] for m in self.keys}
        self.default = {m["key"]: m["default"] for m in self.keys}
        missing = sorted(set(self.id) - set(VALUES))
        if missing:
            raise SystemExit(f"no VALUES for {missing}: add them to {Path(__file__).name}")
        self.results = self.dir / "results"
        self._base: tuple[dict, set] | None = None

    @staticmethod
    def load_run(d: Path) -> tuple[dict, dict]:
        hits: dict[str, dict] = {}
        for f in d.glob("hits-*.jsonl"):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                hits[r["id"]] = r
        outcomes: dict[str, dict] = {}
        for f in d.glob("stream-*.jsonl"):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                outcomes[r.pop("id")] = r
        for f in d.glob("outcomes-*.json"):
            outcomes.update(json.loads(f.read_text()))
        # A test past its time limit: its worker died, which xdist reports as
        # a crash, but the watchdog wrote "Timeout" under its name first.
        for f in d.glob("hang-*.txt"):
            lines = f.read_text(errors="replace").splitlines()
            if len(lines) > 1 and any(x.startswith("Timeout (") for x in lines[1:]):
                outcomes[lines[0]] = {"outcome": "hung", "msg": "past its time limit"}
        return hits, outcomes

    def baseline(self) -> tuple[dict, set]:
        """nodeid -> {'outcome', 'hits': {id: n}, 'dur'}, and the tests whose
        outcome is not the same in every run, plain runs included."""
        if self._base is not None:
            return self._base
        runs = [self.load_run(d) for d in sorted((self.dir / "baselines").iterdir()) if d.is_dir()]
        if not runs:
            raise SystemExit(f"no baseline runs in {self.dir / 'baselines'}")
        tests: dict[str, dict] = {}
        for hits, outcomes in runs:
            for nid, o in outcomes.items():
                tests.setdefault(nid, {"outcomes": [], "hits": {}, "dur": 0.0})["outcomes"].append(
                    o["outcome"]
                )
            for nid, r in hits.items():
                t = tests.setdefault(nid, {"outcomes": [], "hits": {}, "dur": 0.0})
                for k, v in r["hits"].items():
                    t["hits"][int(k)] = max(t["hits"].get(int(k), 0), v)
                t["dur"] = max(t["dur"], r["dur"])
        plain = [
            {_norm(n): o for n, o in self.load_run(d)[1].items()}
            for d in sorted((self.dir / "plain").glob("*"))
            if d.is_dir()
        ]
        unstable = set()
        for nid, t in tests.items():
            key = _norm(nid)
            outs = set(t["outcomes"]) | {p[key]["outcome"] for p in plain if key in p}
            if (
                len(outs) != 1
                or len(t["outcomes"]) != len(runs)
                or any(key not in p for p in plain)
            ):
                unstable.add(nid)
            t["outcome"] = t["outcomes"][0] if t["outcomes"] else None
        self._base = (tests, unstable)
        return self._base

    def readers(self, key: str) -> list[str]:
        tests, unstable = self.baseline()
        i = self.id[key]
        return sorted(
            n
            for n, t in tests.items()
            if t["hits"].get(i, 0) > 0 and n not in unstable and not n.startswith(EXCLUDE_FILES)
        )

    def workers_for(self, nodeids: list[str]) -> int:
        tests, _ = self.baseline()
        return max(
            1, min(8, math.ceil(sum(tests[n]["dur"] for n in nodeids if n in tests) / 25.0))
        )


def pytest_env(state_dir: Path, out: Path) -> dict:
    env = dict(os.environ)
    env.setdefault("BNGPATH", str(Path.home() / "Simulations" / "BioNetGen-2.9.5"))
    env.update(
        BNGSIM_TUNE_OUT=str(out),
        PYTHONPATH=str(HERE),
        BNGSIM_TEST_CACHE_DIR=str(state_dir / "testcache"),
    )
    return env


def pytest_cmd(checkout: Path, workers: int, extra: list[str]) -> list[str]:
    return [
        str(checkout / ".venv" / "bin" / "python"),
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-p",
        "tunehits",
        "-n",
        str(workers),
        "--max-worker-restart=1000",
        "-o",
        "addopts=--import-mode=importlib",
        *extra,
    ]


def baseline(state_dir: Path, checkout: Path, name: str, workers: int, files: list[str]) -> None:
    probe = (
        "import ctypes, bngsim._bngsim_core as c; "
        "ctypes.c_ulonglong.in_dll(ctypes.CDLL(c.__file__), 'bngsim_tune_hits')"
    )
    built = (
        subprocess.run(
            [str(checkout / ".venv" / "bin" / "python"), "-c", probe], capture_output=True
        ).returncode
        == 0
    )
    out = state_dir / ("baselines" if built else "plain") / name
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".log", "w") as log:
        p = subprocess.run(
            pytest_cmd(checkout, workers, files or ["python/tests"]),
            cwd=checkout,
            env=pytest_env(state_dir, out),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(f"{out}: pytest exit {p.returncode}")


def run_move(
    state: State,
    checkout: Path,
    key: str,
    value,
    nodeids: list[str],
    workers: int,
    tag: str = "",
    maxfail: int = 0,
) -> dict:
    tests, _ = state.baseline()
    stem = state.results / key / f"{fname(value)}{tag}"
    out_json = Path(str(stem) + ".json")
    if out_json.exists():
        return json.loads(out_json.read_text())
    rec = Path(str(stem) + ".rec")
    subprocess.run(["rm", "-rf", str(rec)])
    rec.mkdir(parents=True)
    (rec / "only.txt").write_text("\n".join(nodeids))
    limits = {n: max(90.0, 8.0 * tests[n]["dur"] + 60.0) for n in nodeids if n in tests}
    (rec / "timeouts.json").write_text(json.dumps(limits))
    env = pytest_env(state.dir, rec)
    env.update(
        BNGSIM_TUNE_ONLY=str(rec / "only.txt"), BNGSIM_TUNE_TIMEOUTS=str(rec / "timeouts.json")
    )
    if key != "_control":
        if isinstance(value, list):
            env[f"BNGSIM_TUNE_{key}"] = (
                ",".join(repr(float(x)) for x in value) if value else "none"
            )
        else:
            env[f"BNGSIM_TUNE_{key}"] = repr(value)
    files = sorted({n.split("::")[0] for n in nodeids})
    cmd = pytest_cmd(checkout, workers, [*([f"--maxfail={maxfail}"] if maxfail else []), *files])
    t0 = time.time()
    with open(rec / "pytest.log", "w") as log:
        p = subprocess.Popen(
            cmd,
            cwd=checkout,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        work = sum(tests[n]["dur"] for n in nodeids if n in tests)
        killed = watch(p, max(1800.0, 3.0 * work / workers + 900.0))
    _, outcomes = State.load_run(rec)
    res = {
        "key": key,
        "value": value,
        "n": len(nodeids),
        "secs": time.time() - t0,
        "killed": killed,
        "changed": {},
        "missing": [],
        "maxfail": maxfail,
        "tag": tag,
        **({"ran": sorted(nodeids)} if key == "_control" else {}),
    }
    for nid in nodeids:
        o = outcomes.get(nid)
        if o is None or o["outcome"] is None:
            res["missing"].append(nid)
        elif o["outcome"] != tests[nid]["outcome"]:
            res["changed"][nid] = {
                "base": tests[nid]["outcome"],
                "now": o["outcome"],
                "msg": o["msg"][:300],
            }
    out_json.write_text(json.dumps(res, indent=1))
    if not killed:  # keep a killed run's pytest.log
        subprocess.run(["rm", "-rf", str(rec)])
    return res


MEM_LIMIT = 10e9  # bytes, per move's process tree


def watch(p: subprocess.Popen, limit: float) -> str:
    """Wait for the run. Kill it if it runs past `limit` seconds: a value that
    sends a loop round forever, which no test's own timeout can stop while the
    loop holds the GIL. With psutil installed, also if its processes pass
    MEM_LIMIT together."""
    try:
        import psutil  # noqa: PLC0415
    except ImportError:
        psutil = None
    t0 = time.time()
    while p.poll() is None:
        time.sleep(2)
        procs = []
        if psutil is not None:
            with contextlib.suppress(psutil.Error):
                root = psutil.Process(p.pid)
                procs = [root, *root.children(recursive=True)]
        rss = 0
        for q in procs:
            with contextlib.suppress(psutil.Error):
                rss += q.memory_info().rss
        why = ""
        if rss > MEM_LIMIT:
            why = f"memory {rss / 1e9:.1f} GB"
        elif time.time() - t0 > limit:
            why = f"wall clock {limit:.0f} s"
        if why:
            for q in procs:
                with contextlib.suppress(psutil.Error):
                    q.kill()
            # The run is its own process group (start_new_session), workers included.
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return why
    # A test's own child whose worker a test timeout ended outlives the run in
    # its process group, still stepping the value that hung it.
    with contextlib.suppress(OSError):
        os.killpg(p.pid, signal.SIGKILL)
    return ""


def named_tests(table: Path) -> dict[str, list[str]]:
    """key -> the python tests its row's 'pinned by' cell names (node id prefixes)."""
    sys.path.insert(0, str(table.parents[2] / "python" / "tests"))
    import test_tolerance_table_ratchet as ratchet  # noqa: PLC0415

    rows, problems = ratchet.read_table(table.read_text())
    if problems:
        raise SystemExit(f"{table}: {problems}")
    count: dict[str, int] = {}
    for r in rows:
        if r.kind == "constant":
            count[r.name] = count.get(r.name, 0) + 1
    seen: dict[str, int] = {}
    out: dict[str, list[str]] = {}
    for r in rows:
        if r.kind != "constant":
            continue
        seen[r.name] = seen.get(r.name, 0) + 1
        key = r.name if count[r.name] == 1 else f"{r.name}_{seen[r.name]}"
        refs, _ = ratchet.named_tests(r)
        out[key] = sorted(
            {
                "python/tests/" + f + "".join("::" + p for p in parts)
                for col, f, parts in refs
                if col == r.pinned_col and f.endswith(".py")
            }
        )
    return out


def is_pin(d: dict) -> bool:
    """A change that is a failure: a test that passes at the shipped values
    and fails, crashes or hangs at the moved one."""
    return d["base"] == "passed" and d["now"] in ("failed", "error", "crashed", "hung")


def is_mend(d: dict) -> bool:
    """A case marked to fail that passes at the moved value."""
    return d["base"] == "xfailed" and (d["now"] == "xpassed" or "XPASS" in d["msg"])


def stopped(r: dict) -> bool:
    return bool(r["maxfail"] and r["missing"]) or bool(r["killed"])


def sides(state: State, key: str) -> list[list]:
    """The values between the ends, each side ordered from the shipped value
    out, with the end that closes it last; a list-valued constant is one side."""
    values = VALUES[key]
    far = far_values(values)
    if isinstance(values[0], list):
        return [[v for v in values if v not in far] + [far[0]]]
    d = cells.shipped(state.default[key])
    return [
        sorted((v for v in values if v < d), reverse=True),
        sorted(v for v in values if v > d),
    ]


def walks(state: State, only: set[str] | None) -> list:
    """(key, values) for each side whose end stopped at its 30th failure: its
    values between, from the shipped value out."""
    out = []
    for key in state.id:
        if only and key not in only:
            continue
        for side in sides(state, key):
            if not side:
                continue
            f = state.results / key / f"{fname(side[-1])}.json"
            if f.exists() and stopped(json.loads(f.read_text())) and side[:-1]:
                out.append((key, side[:-1]))
    return out


def walk(state: State, checkout: Path, key: str, values: list) -> str:
    """Run every reader at each value in turn until one fails again."""
    nodes = state.readers(key)
    w = state.workers_for(nodes)
    for v in values:
        f = state.results / key / f"{fname(v)}.json"
        if f.exists() and json.loads(f.read_text())["n"] < len(nodes):
            # A run on fewer tests, from before the walk: set it aside.
            for tag in ("", ".confirm"):
                g = state.results / key / f"{fname(v)}{tag}.json"
                if g.exists():
                    g.rename(g.with_name(f"{fname(v)}.partial{tag}.json"))
        r = run_move(state, checkout, key, v, nodes, w, maxfail=MAXFAIL_A)
        if not any(is_pin(d) for d in r["changed"].values()):
            continue
        c = run_move(state, checkout, key, v, sorted(r["changed"]), w, tag=".confirm")
        if any(n in c["changed"] and is_pin(c["changed"][n]) for n in r["changed"]):
            return f"fails at {v}"
    return "passes throughout"


def run_walks(state: State, checkout: Path, todo: list, slots: int) -> None:
    """The walks, side by side within `slots` workers."""
    print(f"{len(todo)} walks", flush=True)
    lock = threading.Lock()
    used = [0]

    def go(key, values, w):
        try:
            print(f"walk {key} {values}: {walk(state, checkout, key, values)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR walk {key}: {e!r}", flush=True)
        finally:
            with lock:
                used[0] -= w

    threads = []
    for key, values in todo:
        w = state.workers_for(state.readers(key))
        while True:
            with lock:
                if used[0] + w <= slots or used[0] == 0:
                    used[0] += w
                    break
            time.sleep(1)
        (state.results / key).mkdir(parents=True, exist_ok=True)
        t = threading.Thread(target=go, args=(key, values, w))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


def plan(state: State, phase: str, only: set[str] | None, table: Path) -> list:
    out = []
    rows = named_tests(table) if phase == "B" else {}
    for key in state.id:
        if only and key not in only:
            continue
        values = VALUES[key]
        far = far_values(values)
        if phase == "A":
            nodes = state.readers(key)
            out += [(key, v, nodes, MAXFAIL_A) for v in far]
            continue
        readers = set(state.readers(key))
        named = rows.get(key, [])
        universe = {
            n for n in readers if any(n == t or n.startswith((t + "::", t + "[")) for t in named)
        }
        for v in far:
            f = state.results / key / f"{fname(v)}.json"
            if not f.exists():
                raise SystemExit(f"phase A not done for {key}={v}")
            universe |= set(json.loads(f.read_text())["changed"])
        out += [(key, v, sorted(universe), 0) for v in values if v not in far]
    return out


def run_jobs(state: State, checkout: Path, jobs: list, slots: int, tag: str = "") -> None:
    """jobs: (key, value, nodeids, maxfail). Largest first, within `slots` workers."""
    tests, _ = state.baseline()
    queue = []
    for key, v, nodes, maxfail in jobs:
        out = state.results / key / f"{fname(v)}{tag}.json"
        if out.exists():
            continue
        if not nodes:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "key": key,
                        "value": v,
                        "n": 0,
                        "changed": {},
                        "missing": [],
                        "secs": 0,
                        "killed": "",
                        "maxfail": maxfail,
                        "tag": tag,
                    }
                )
            )
            continue
        queue.append((key, v, nodes, state.workers_for(nodes), maxfail))
    queue.sort(key=lambda q: -sum(tests[n]["dur"] for n in q[2]))
    print(f"{len(queue)} moves queued", flush=True)
    lock = threading.Lock()
    used, done = [0], [0]

    def go(item):
        key, v, nodes, w, maxfail = item
        try:
            r = run_move(state, checkout, key, v, nodes, w, tag=tag, maxfail=maxfail)
            with lock:
                done[0] += 1
                print(
                    f"[{done[0]}/{len(queue)}] {key}={v}{tag}: {len(r['changed'])} changed, "
                    f"{len(r['missing'])} missing, {r['secs']:.0f}s {r['killed']}",
                    flush=True,
                )
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {key}={v}: {e!r}", flush=True)
        finally:
            with lock:
                used[0] -= w

    threads = []
    for item in queue:
        while True:
            with lock:
                if used[0] + item[3] <= slots or used[0] == 0:
                    used[0] += item[3]
                    break
            time.sleep(1)
        (state.results / item[0]).mkdir(parents=True, exist_ok=True)
        t = threading.Thread(target=go, args=(item,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


def confirm(state: State, checkout: Path, slots: int) -> None:
    jobs = []
    every: set[str] = set()
    for f in sorted(state.results.glob("*/*.json")):
        if f.name.endswith((".confirm.json", ".partial.json", ".old.json")) or (
            f.parent.name == "_control"
        ):
            continue
        r = json.loads(f.read_text())
        if r["changed"]:
            jobs.append((r["key"], r["value"], sorted(r["changed"]), 0))
            every |= set(r["changed"])
    run_jobs(state, checkout, jobs, slots, tag=".confirm")
    ctl = state.results / "_control" / "shipped.json"
    if ctl.exists() and not every <= set(json.loads(ctl.read_text()).get("ran", [])):
        # Moves run since the control failed tests it did not run again.
        ctl.rename(ctl.with_name(f"shipped.{int(time.time())}.old.json"))
    r = run_move(
        state, checkout, "_control", "shipped", sorted(every), state.workers_for(sorted(every))
    )
    print(f"control: {len(r['changed'])} of {len(every)} change at the shipped values")


def confirmed(state: State, key: str, value) -> dict | None:
    """The move's result with only the failures that held: failed again, and
    passed at the shipped values in the control."""
    f = state.results / key / f"{fname(value)}.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    c = state.results / key / f"{fname(value)}.confirm.json"
    ctl = state.results / "_control" / "shipped.json"
    if r["changed"]:
        if not c.exists() or not ctl.exists():
            raise SystemExit(f"{key}={value}: not confirmed yet; run confirm")
        again = json.loads(c.read_text())["changed"]
        control = json.loads(ctl.read_text())
        if not set(r["changed"]) <= set(control.get("ran", r["changed"])):
            raise SystemExit(f"{key}={value}: the control is older than this move; run confirm")
        # A test the control did not finish is not known to pass at the shipped values.
        flaky = set(control["changed"]) | set(control["missing"])
        kept = {}
        for n, d in r["changed"].items():
            if n not in again or n in flaky or again[n]["now"] == "passed":
                continue
            if d["now"] == "crashed" and again[n]["now"] == "hung":
                d = {**d, "now": "hung"}  # its worker died at the time limit
            kept[n] = d
        r["changed"] = kept
    return r


def export(state: State, out: Path, commit: str, platform: str, files: list[str]) -> None:
    tests, _ = state.baseline()
    # Test ids under python/tests/ without that prefix, and each constant's
    # readers counted by file, as indexes into two lists: the file stays small.
    index: dict[str, int] = {}
    file_index: dict[str, int] = {}

    def ix(nid: str) -> int:
        return index.setdefault(nid.removeprefix("python/tests/"), len(index))

    consts = {}
    for m in state.keys:
        key = m["key"]
        readers = state.readers(key)
        top = sorted(readers, key=lambda n: (-tests[n]["hits"].get(m["id"], 0), n))[:8]
        # A value between the ends covers what the method asks of it unless
        # the end of its side stopped at its 30th failure and the walk did not
        # run every reader there.
        cut: set[str] = set()
        for side in sides(state, key):
            ends = far_values(VALUES[key]) if isinstance(VALUES[key][0], list) else side[-1:]
            res = [state.results / key / f"{fname(e)}.json" for e in ends]
            if any(f.exists() and stopped(json.loads(f.read_text())) for f in res):
                cut |= {json.dumps(v) for v in side[:-1]}
        moves = []
        for v in VALUES[key]:
            r = confirmed(state, key, v)
            if r is None:
                continue
            moves.append(
                {
                    "value": v,
                    "ran": r["n"],
                    "to_failure": r["maxfail"] or None,
                    "stopped": stopped(r),
                    "covers": json.dumps(v) not in cut
                    or (r["n"] >= len(readers) and not stopped(r)),
                    **({"hung": True} if r["killed"].startswith("wall clock") else {}),
                    # A test that did not pass at the shipped values is no
                    # failure; one marked to fail that passes is a mend.
                    "changed": [
                        [ix(n), "xpassed" if is_mend(d) else d["now"]]
                        for n, d in sorted(r["changed"].items())
                        if is_pin(d) or is_mend(d)
                    ],
                }
            )
        by_file: dict[int, int] = {}
        for n in readers:
            f = file_index.setdefault(
                n.split("::")[0].removeprefix("python/tests/"), len(file_index)
            )
            by_file[f] = by_file.get(f, 0) + 1
        consts[key] = {
            "shipped": m["default"],
            "file": m.get("file"),
            "line": m["line"],
            "readers": sorted(by_file.items()),
            "most_read_by": [ix(n) for n in top],
            "moves": moves,
        }
    files = [g for f in files for g in f.split()]
    doc = {
        "commit": commit,
        "platform": platform,
        "files": files or "python/tests",
        "tests": sorted(index, key=index.get),
        "test_files": sorted(file_index, key=file_index.get),
        "constants": consts,
    }
    out.write_text(json.dumps(doc, indent=0, separators=(",", ":")) + "\n")
    print(f"{out}: {len(consts)} constants, {len(index)} tests named")


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    # Resolved: each run starts pytest in the checkout, not here.
    cmd, state_dir = argv[0], Path(argv[1]).resolve()

    def opt(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    if cmd == "baseline":
        files = [a for a in argv[4:] if not a.startswith("-") and a != opt("-n")]
        baseline(state_dir, Path(argv[2]).resolve(), argv[3], int(opt("-n", "8")), files)
        return
    state = State(state_dir)
    if cmd == "readers":
        tests, unstable = state.baseline()
        print(f"{len(tests)} tests; {len(unstable)} left out as unstable")
        for m in state.keys:
            r = state.readers(m["key"])
            print(f"{m['key']:36s} {len(r):6d} tests {sum(tests[n]['dur'] for n in r):8.0f} s")
    elif cmd == "run":
        checkout = Path(argv[2]).resolve()
        only = set(opt("--only").split(",")) if opt("--only") else None
        table = Path(opt("--table", checkout / "docs" / "development" / "tolerance-table.md"))
        phase, slots = opt("--phase", "A"), int(opt("--slots", "8"))
        if phase == "B":
            run_walks(state, checkout, walks(state, only), slots)
        run_jobs(state, checkout, plan(state, phase, only, table), slots)
    elif cmd == "confirm":
        confirm(state, Path(argv[2]).resolve(), int(opt("--slots", "8")))
    elif cmd == "export":
        files = argv[argv.index("--files") + 1 :] if "--files" in argv else []
        export(state, Path(argv[2]), opt("--commit", "?"), opt("--platform", "?"), files)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
