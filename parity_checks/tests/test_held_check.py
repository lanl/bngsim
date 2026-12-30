"""The previous engine against the held one (``differential/_held_check.py``).

The check runs each model the differential harness runs on the engine that was
the default before issue #2060, plain and with sensitivity columns, and judges
it against the held engine by the harness's rule. These test its judging on
arrays whose answer is worked out by hand from the rule's formula, what it
calls a refusal, its counts, and the check end to end on small pulse models:
ones both engines get right, and right runs made wrong on purpose.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

bngsim = pytest.importorskip("bngsim")

_DIFF = Path(__file__).resolve().parent.parent / "differential"
if str(_DIFF) not in sys.path:
    sys.path.insert(0, str(_DIFF))

import _differential as D  # noqa: E402
import _held_check as H  # noqa: E402
from bngsim import _check  # noqa: E402
from bngsim._exceptions import (  # noqa: E402
    NotSupportedError,
    SensitivityRefusedForParametersError,
    SimulationError,
    SimulationTimeout,
)

# A pulse ``k1·s·(1-s)^(a-1)`` for ``on <= t <= on + D``, ``s = (t - on)/D``:
# BNG 2.9.3's network of the held engine corpus's close_time model, its
# exponent a parameter. With a = 2 the pulse is continuous; with a = 1.1 the
# right-hand side of the columns of ``on`` and ``D`` is infinite at the pulse's
# end. Both engines' columns are right on both.
PULSE_NET = """\
begin parameters
    1 k0         0.1
    2 k1         2.0
    3 a          {a}
    4 on         3.0
    5 D          4.0
    6 kdeg       0.3
    7 _rateLaw1  1
end parameters
begin functions
    1 s() (time()-on)/D
    2 prod() k0+if((time()>=on),if((time()<=(on+D)),((k1*s())*((1-s())^(a-1))),0),0)
end functions
begin species
    1 X() 0
    2 Tc() 0
end species
begin reactions
    1 0 1 prod #_R1
    2 1 0 kdeg #_R2
    3 0 2 _rateLaw1 #_R3
end reactions
begin groups
    1 Xo                   1
    2 t                    2
end groups
"""

# The same model with no switch: the two engines run it alike.
SMOOTH_NET = PULSE_NET.replace(
    "k0+if((time()>=on),if((time()<=(on+D)),((k1*s())*((1-s())^(a-1))),0),0)", "k0+k1*a"
)

# The same production switched on the state.
STATE_NET = PULSE_NET.replace("if((time()>=on),", "if((Xo>=on),").replace("(1-s())^(a-1)", "1")


def _job(tmp_path: Path, text: str, name: str = "m") -> D.Job:
    path = tmp_path / f"{name}.net"
    path.write_text(text)
    return D.Job(name, path, 0.0, 10.0, 21, rtol=1e-8, atol=1e-10)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# --------------------------------------------------------------------------- #
# Judging: column_margins, worked out from the rule's formula
# --------------------------------------------------------------------------- #
RTOL, ATOL = 1e-6, 1e-8


def _allowance(peak: float, atol: float, drift: float) -> float:
    """The harness's allowance for a series it resolves and converges,
    written out from the rule (``_differential``'s module docstring)."""
    return max(
        min(_check.PATH_RTOL_FACTOR * (atol + RTOL * peak), max(_check.PATH_CEILING * peak, atol)),
        _check.PATH_ATOL_FACTOR * atol,
        _check.DRIFT_FACTOR * drift,
    )


def _ramp(n_t: int = 5) -> np.ndarray:
    """Columns ``(n_t, 2 species, 2 columns)``, each series a ramp to its own
    peak: 1, 2 for species 0, 1e3, 4 for species 1."""
    t = np.linspace(0.0, 1.0, n_t)[:, None, None]
    return t * np.array([[1.0, 2.0], [1e3, 4.0]])[None]


def _margins(S, S_ref, S_tight, *, loose=None, floors=ATOL, judged=True):
    n = S_ref.shape[1] * S_ref.shape[2]
    return H.column_margins(
        S,
        S_ref,
        S_tight,
        loose,
        np.broadcast_to(np.asarray(floors, dtype=float), (n,)).copy(),
        RTOL,
        np.broadcast_to(np.asarray(judged, dtype=bool), (n,)).copy(),
    )


def test_the_same_columns_have_no_difference():
    ref = _ramp()
    ratio, rel, no_ref = _margins(ref.copy(), ref, ref.copy())
    assert ratio.shape == rel.shape == (2, 2)
    assert not ratio.any() and not rel.any() and not no_ref.any()


@pytest.mark.parametrize("share", [0.5, 2.0])
def test_a_series_is_held_to_its_own_allowance(share):
    # Series (1, 0) peaks at 1e3: its allowance is 1e3·(atol + rtol·peak),
    # its peak the larger of the two runs' (the moved one's, here).
    ref = _ramp()
    d = share * _allowance(1e3, ATOL, 0.0)
    S = ref.copy()
    S[-1, 1, 0] += d
    ratio, rel, _ = _margins(S, ref, ref.copy())
    assert ratio[1, 0] == pytest.approx(d / _allowance(1e3 + d, ATOL, 0.0))
    assert rel[1, 0] == pytest.approx(d / (1e3 + d))
    assert bool(ratio[1, 0] > 1) is (share > 1)
    ratio[1, 0] = 0.0
    assert not ratio.any()  # no other series moved


def test_a_small_series_is_not_judged_by_a_large_ones_scale():
    # The same absolute difference is half of series (1, 0)'s allowance and
    # hundreds of times series (0, 0)'s: each is judged on its own scale.
    ref = _ramp()
    d = 0.5 * _allowance(1e3, ATOL, 0.0)
    S = ref.copy()
    S[-1, 0, 0] += d
    ratio, _, _ = _margins(S, ref, ref.copy())
    assert ratio[0, 0] == pytest.approx(d / _allowance(1.0 + d, ATOL, 0.0))
    assert ratio[0, 0] > 100


def test_the_references_own_drift_widens_the_allowance():
    # Series (0, 1), peak 2: its allowance is 1e3·(atol + rtol·peak), about
    # 2e-3, until the reference's own column moves 1e-3 at rtol/10 (5e-4 of its peak:
    # converged), which widens it to DRIFT_FACTOR·1e-3.
    ref = _ramp()
    d = 5e-3
    S = ref.copy()
    S[-1, 0, 1] += d
    still, _, _ = _margins(S, ref, ref.copy())
    assert still[0, 1] == pytest.approx(d / _allowance(2.0 + d, ATOL, 0.0)) and still[0, 1] > 1
    tight = ref.copy()
    tight[-1, 0, 1] += 1e-3
    moved, _, _ = _margins(S, ref, tight)
    assert moved[0, 1] == pytest.approx(d / (_check.DRIFT_FACTOR * 1e-3)) and moved[0, 1] < 1


def test_the_looser_run_widens_the_drift_by_half_its_move():
    ref = _ramp()
    d = 5e-3
    S = ref.copy()
    S[-1, 0, 1] += d
    loose = ref.copy()
    loose[-1, 0, 1] += 2e-3  # half of it, 1e-3, is the drift (under TOLERANCE_MOVE·peak)
    ratio, _, _ = _margins(S, ref, ref.copy(), loose=loose)
    assert ratio[0, 1] == pytest.approx(d / (_check.DRIFT_FACTOR * 1e-3))
    # A looser run that moves past TOLERANCE_MOVE·peak widens it by that much only.
    loose[-1, 0, 1] = ref[-1, 0, 1] + 1.0
    capped, _, _ = _margins(S, ref, ref.copy(), loose=loose)
    cap = _check.TOLERANCE_MOVE * (2.0 + d)
    assert capped[0, 1] == pytest.approx(d / _allowance(2.0 + d, ATOL, cap))


def test_a_series_not_converged_is_held_to_the_columns_whole_scale():
    # Series (0, 0) moves 1e-2 of its peak at rtol/10, past TOLERANCE_MOVE: it
    # is not held to its own allowance but to that of the largest series, so a
    # difference 100 times its own allowance is within it ...
    ref = _ramp()
    tight = ref.copy()
    tight[-1, 0, 0] += 1e-2
    whole = _allowance(1e3, ATOL, 0.0)
    S = ref.copy()
    d = 100 * _allowance(1.0, ATOL, 0.0)
    S[-1, 0, 0] += d
    ratio, rel, no_ref = _margins(S, ref, tight)
    assert ratio[0, 0] == pytest.approx(d / whole) and ratio[0, 0] < 1
    assert rel[0, 0] == pytest.approx(d / 1e3)  # read on the largest peak
    assert not no_ref.any()  # column 0's other series, (1, 0), converges
    # ... and past it, a finding.
    S[-1, 0, 0] = ref[-1, 0, 0] + 3 * whole
    ratio, _, _ = _margins(S, ref, tight)
    assert ratio[0, 0] == pytest.approx(3.0)


def test_a_series_not_converged_gets_no_drift_of_its_own():
    # Series (1, 0), peak 1e3, moves 1% of its peak at rtol/10: not converged,
    # so its move does not widen its allowance (DRIFT_FACTOR·10 would be 100);
    # it is held to the largest of the column's own allowances, about 1.
    ref = _ramp()
    tight = ref.copy()
    tight[-1, 1, 0] += 10.0
    S = ref.copy()
    S[-1, 1, 0] += 5.0
    ratio, _, no_ref = _margins(S, ref, tight)
    assert ratio[1, 0] == pytest.approx(5.0 / _allowance(1e3 + 5.0, ATOL, 0.0))
    assert ratio[1, 0] > 1
    assert not no_ref.any()  # column 0's other series, (0, 0), converges


def test_a_column_whose_only_converged_series_is_not_judged_has_no_reference():
    # Column 1: series (1, 1) does not converge, and (0, 1), which does, is
    # refused by design: nothing in it is held to its own allowance.
    ref = _ramp()
    tight = ref.copy()
    tight[-1, 1, 1] *= 1.1
    judged = np.array([True, False, True, True])  # (0, 1) refused by design
    _, _, no_ref = _margins(ref.copy(), ref, tight, judged=judged)
    assert list(no_ref) == [False, True]


def test_a_column_with_no_converged_series_has_no_reference():
    ref = _ramp()
    tight = ref.copy()
    tight[-1, :, 1] *= 1.1  # every series of column 1 moves 10% at rtol/10
    S = ref.copy()
    S[-1, :, 1] *= 2.0
    _, _, no_ref = _margins(S, ref, tight)
    assert list(no_ref) == [False, True]


def test_a_series_not_judged_is_left_out():
    ref = _ramp()
    S = ref.copy()
    S[-1, 1, 1] += 1.0  # far past series (1, 1)'s allowance
    judged = np.array([True, True, True, False])  # (1, 1) refused by design
    ratio, rel, _ = _margins(S, ref, ref.copy(), judged=judged)
    assert ratio[1, 1] == 0.0 and rel[1, 1] == 0.0


def test_a_value_not_finite_where_the_references_is_finite_is_a_finding():
    ref = _ramp()
    S = ref.copy()
    S[2, 0, 1] = np.nan
    ratio, _, _ = _margins(S, ref, ref.copy())
    assert ratio[0, 1] > 1e300  # path_margins writes inf as the largest float


def test_columns_of_another_shape_differ_everywhere():
    ref = _ramp()
    ratio, _, _ = _margins(ref[:-1], ref, ref.copy())
    assert (ratio > 1e300).all()


# --------------------------------------------------------------------------- #
# What a refusal is
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (NotSupportedError("events", code="held.event"), "unsupported", "held.event"),
        (NotSupportedError("not yet"), "unsupported", "usage.not_supported"),
        (
            SensitivityRefusedForParametersError("x^hh", code="sens.refused_for_parameters"),
            "unsupported",
            "sens.refused_for_parameters",
        ),
        (
            SimulationError("not finite", code="solver.branch_not_finite"),
            "unsupported",
            "solver.branch_not_finite",
        ),
        (SimulationError("chatter", code="solver.chattering"), "unsupported", "solver.chattering"),
        (
            SimulationError("not settled", code="solver.branches_not_settled"),
            "unsupported",
            "solver.branches_not_settled",
        ),
        (SimulationError("stalled", code="solver.stalled"), "exception", "solver.stalled"),
        (SimulationError("failed"), "exception", "run.failed"),
        (RuntimeError("a bug"), "exception", "RuntimeError"),
    ],
)
def test_a_refusal_by_name_is_unsupported_and_any_other_failure_a_finding(error, status, code):
    v = H.held_failed(error, {"params": ["k"]})
    assert (v.status, v.extra["code"], v.extra["params"]) == (status, code, ["k"])
    assert (H.refusal_code(error) is not None) is (status == "unsupported")


@pytest.mark.parametrize("failed", [H.held_failed, H.live_failed])
def test_a_run_past_the_cap_is_a_timeout(failed):
    v = failed(SimulationTimeout("over", timeout=1.0, elapsed=2.0))
    assert v.status == "timeout"


@pytest.mark.parametrize(
    "error",
    [
        NotSupportedError("not taken", code="held.not_supported"),
        SimulationError("stalled", code="solver.stalled"),
        RuntimeError("a bug"),
    ],
)
def test_what_only_the_previous_engine_cannot_run_is_a_skip_that_says_why(error):
    """That engine is to be removed (#2064): its failure is no finding."""
    v = H.live_failed(error, {"params": ["k"]}, "these columns")
    code = getattr(error, "code", "RuntimeError")
    assert (v.status, v.extra) == ("skip", {"params": ["k"]})
    assert v.note.startswith(f"the previous engine does not run these columns ({code}): ")


# --------------------------------------------------------------------------- #
# The counts, and the report's rows
# --------------------------------------------------------------------------- #
ROWS = [
    ("held_vs_live", "PASS", None),
    ("held_vs_live", "PASS", None),
    ("held_vs_live", "DIFF", None),
    ("held_vs_live", "UNSUPPORTED", "held.event"),
    ("held_vs_live", "UNSUPPORTED", "held.event"),
    ("held_vs_live", "UNSUPPORTED", "held.state_switch"),
    ("held_sens_vs_live", "EXCEPTION", "solver.stalled"),
    ("held_sens_vs_live", "SKIP", None),
    ("held_sens_vs_live", "TIMEOUT", None),
    ("klu_vs_dense", "DIFF", None),  # not a held check
]


def test_the_counts_give_agree_differ_and_refused_by_code():
    c = H.counts(ROWS)
    assert c["held_vs_live"] == {
        "agree": 2,
        "differ": 1,
        "refused": {"held.event": 2, "held.state_switch": 1},
        "other": {},
    }
    assert c["held_sens_vs_live"] == {
        "agree": 0,
        "differ": 0,
        "refused": {},
        "other": {"EXCEPTION (solver.stalled)": 1, "SKIP": 1, "TIMEOUT": 1},
    }
    table = H.table(c)
    assert "| `held_vs_live` | 2 | 1 | 2 held.event, 1 held.state_switch | 0 |" in table


def test_the_counts_read_a_report_and_a_verdict_file_alike(tmp_path, capsys):
    report = {
        "results": [
            {"model_id": f"m{i}", "method": c, "outcome": o, "subclass": s}
            for i, (c, o, s) in enumerate(ROWS)
        ]
    }
    cases = {
        "cases": {f"m{i}|{c}": {"outcome": o, "subclass": s} for i, (c, o, s) in enumerate(ROWS)}
    }
    assert H.counts(H.rows_of(report)) == H.counts(H.rows_of(cases)) == H.counts(ROWS)
    path = tmp_path / "verdicts.json"
    path.write_text(json.dumps(cases))
    assert H.main([str(path)]) == 0
    assert "2 held.event, 1 held.state_switch" in capsys.readouterr().out


def _runner():
    spec = importlib.util.spec_from_file_location(
        "differential_run", _DIFF / "differential_run.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_held_rows_code_is_its_subclass_and_no_other_checks_is():
    R = _runner()
    job = D.Job("m", Path("m.net"))
    spec = {"key": "m", "job": job.as_dict(), "timeout": 300.0}
    extra = {"code": "held.event", "slots": None}
    rows = {
        "held_vs_live": {
            "status": "unsupported",
            "value": None,
            "note": "refused",
            "extra": extra,
        },
        "sens_runs": {"status": "unsupported", "value": None, "note": "x", "extra": extra},
    }
    out = {r.method: r for r in R.to_results({**spec, "checks": list(rows)}, {"rows": rows}, {})}
    assert out["held_vs_live"].outcome == "UNSUPPORTED"
    assert out["held_vs_live"].subclass == "held.event"
    assert out["sens_runs"].subclass is None
    assert "slots" not in out["held_vs_live"].extra  # a None is not written


def test_the_held_checks_run_last():
    assert D.CHECKS[-len(D.HELD_CHECKS) :] == D.HELD_CHECKS


# --------------------------------------------------------------------------- #
# End to end, on small models
# --------------------------------------------------------------------------- #
def test_a_pulse_both_engines_get_right_agrees(tmp_path):
    base = D.Base(_job(tmp_path, PULSE_NET.format(a="2.0")))
    plain = H.check_held(base)
    assert plain.status == "pass", plain.note
    assert plain.extra["slots"] == 2
    sens = H.check_held_sens(base)
    assert sens.status == "pass", sens.note
    # The crossings are set by on and D, the model's fourth and fifth knobs:
    # the harness's own choice (its first three) would miss them.
    assert sens.extra["movers"] == ["on", "D"]
    assert sens.extra["params"][:2] == ["on", "D"]
    assert 0.0 <= sens.extra["margin"] <= 1.0


def test_a_singular_close_s_columns_agree(tmp_path):
    """The pulse closes as (1 - s)^0.1, whose columns are unbounded just
    before the close. Both engines carry them across it in a frame that
    moves with the close, and agree. The check's findings are tested on moved
    columns below."""
    base = D.Base(_job(tmp_path, PULSE_NET.format(a="1.1"), "close_time"))
    assert H.check_held(base).status == "pass"
    sens = H.check_held_sens(base)
    assert sens.status == "pass", sens.note
    assert sens.extra["movers"] == ["on", "D"]
    assert sens.extra["bits"] or sens.extra["margin"] <= 1.0


def test_a_switch_on_the_state_passes_plain_and_sens(tmp_path):
    """Plain and sensitivity runs on state switches both pass (#2055)."""
    base = D.Base(_job(tmp_path, STATE_NET.format(a="2.0")))
    assert H.check_held(base).status == "pass"
    sens = H.check_held_sens(base)
    assert sens.status == "pass", sens.note


class _Off:
    """A run's Result with its species or its columns moved by ``share``
    of each series' peak, at its last row."""

    def __init__(self, result, share: float, what: str):
        self._r = result
        name = "_species" if what == "state" else "_sensitivities"
        a = np.array(getattr(result, name), dtype=float)
        peak = np.abs(a).max(axis=0)
        a[-1] = a[-1] + share * peak
        self._moved = {name: a}
        if what == "state":
            self._moved["species"] = a

    def __getattr__(self, name):
        return self._moved[name] if name in self._moved else getattr(self._r, name)


@pytest.fixture
def live_off(monkeypatch):
    """Move the previous engine's runs, never the held engine's, by ``share`` of a
    peak."""

    def arm(share: float, what: str, *, sens: bool | None = None):
        """``sens``: move the sensitivity run (default: for the columns only)."""
        real = D.run
        sens = what == "columns" if sens is None else sens

        def run(job, nudge=0.0, **kw):
            result, sim = real(job, nudge, **kw)
            if kw.get("switches") == "live" and sens == ("sensitivity_params" in kw):
                result = _Off(result, share, what)
            return result, sim

        monkeypatch.setattr(D, "run", run)

    return arm


@pytest.mark.parametrize(("share", "status"), [(1e-7, "pass"), (1e-2, "diff")])
def test_a_plain_run_moved_past_the_rule_differs(tmp_path, live_off, share, status):
    base = D.Base(_job(tmp_path, PULSE_NET.format(a="2.0")))
    live_off(share, "state")
    v = H.check_held(base)
    assert v.status == status, v.note
    assert v.extra["bits"] is False


@pytest.mark.parametrize(("share", "status"), [(1e-7, "pass"), (1e-2, "diff")])
def test_columns_moved_past_the_rule_differ(tmp_path, live_off, share, status):
    base = D.Base(_job(tmp_path, PULSE_NET.format(a="2.0")))
    live_off(share, "columns")
    v = H.check_held_sens(base)
    assert v.status == status, v.note
    assert v.extra["bits"] is False


# --------------------------------------------------------------------------- #
# From the margins to the row (check_held_sens's verdict)
# --------------------------------------------------------------------------- #
@pytest.fixture
def pulse(tmp_path):
    return D.Base(_job(tmp_path, PULSE_NET.format(a="2.0")))


@pytest.fixture
def runs(monkeypatch):
    """Record every run's options, and raise ``fail[0]`` from the runs
    ``fail[1](job, kw)`` picks."""
    real = D.run
    seen: list[tuple[D.Job, dict]] = []
    fail: list = []

    def run(job, nudge=0.0, **kw):
        seen.append((job, kw))
        if fail and fail[1](job, kw):
            raise fail[0]
        return real(job, nudge, **kw)

    monkeypatch.setattr(D, "run", run)
    return seen, fail


def _held_sens(kw) -> bool:
    return kw.get("switches") != "live" and "sensitivity_params" in kw


def test_the_columns_reference_runs_at_a_tenfold_tighter_and_a_twofold_looser_tolerance(
    pulse, runs, live_off, monkeypatch
):
    seen, _ = runs
    got = {}
    real = H.column_margins

    def margins(S, S_ref, S_tight, S_loose, floors, rtol, judged):
        got.update(S_loose=S_loose, judged=judged)
        return real(S, S_ref, S_tight, S_loose, floors, rtol, judged)

    floors_of = H.column_floors

    def floors(*a):
        # A series the held engine gives as not finite by design is not judged.
        atol, refused, label = floors_of(*a)
        refused = refused.copy()
        refused.flat[0] = True
        got["refused"] = refused
        return atol, refused, label

    monkeypatch.setattr(H, "column_margins", margins)
    monkeypatch.setattr(H, "column_floors", floors)
    live_off(1e-7, "columns")  # off the reference's bits, so the columns are judged
    v = H.check_held_sens(pulse)
    assert v.status == "pass", v.note
    tols = sorted((j.rtol, j.atol) for j, kw in seen if _held_sens(kw))
    job = pulse.job
    assert tols == [
        (job.rtol / 10, job.atol / 10),
        (job.rtol, job.atol),
        (job.rtol * _check.SPREAD_FACTOR, job.atol * _check.SPREAD_FACTOR),
    ]
    assert got["S_loose"] is not None
    assert got["refused"].any() and np.array_equal(got["judged"], ~got["refused"])


def test_a_model_with_no_column_to_ask_for_is_a_skip(pulse, monkeypatch):
    monkeypatch.setattr(H, "columns_of", lambda job: ([], []))
    v = H.check_held_sens(pulse)
    assert (v.status, v.note) == ("skip", "no parameter to differentiate")


@pytest.mark.parametrize(("margin", "status"), [(0.5, "pass"), (2.0, "diff")])
def test_a_column_past_its_allowance_differs(pulse, live_off, monkeypatch, margin, status):
    real = H.column_margins

    def margins(*a):
        ratio, rel, no_ref = real(*a)
        ratio[0, 0] = margin
        return ratio, rel, no_ref

    monkeypatch.setattr(H, "column_margins", margins)
    live_off(1e-9, "columns")
    v = H.check_held_sens(pulse)
    assert v.status == status, v.note
    assert v.extra["margin"] == margin


def test_columns_with_no_reference_are_a_skip(pulse, live_off, monkeypatch):
    real = H.column_margins

    def margins(*a):
        ratio, rel, no_ref = real(*a)
        return np.zeros_like(ratio), np.zeros_like(rel), np.ones_like(no_ref)

    monkeypatch.setattr(H, "column_margins", margins)
    live_off(1e-9, "columns")
    v = H.check_held_sens(pulse)
    assert v.status == "skip", v.note
    assert v.extra["n_columns_unjudged"] == len(v.extra["params"])


def test_the_same_columns_with_a_state_past_the_rule_differ(tmp_path, live_off):
    # With no switch the two sensitivity runs' columns are the same to the bit;
    # the state, moved, is not.
    base = D.Base(_job(tmp_path, SMOOTH_NET.format(a="2.0")))
    assert H.check_held_sens(base).note == "the default's columns to the bit"
    live_off(1e-2, "state", sens=True)
    v = H.check_held_sens(base)
    assert v.status == "diff", v.note
    assert v.extra["bits"] is False and v.extra["margin"] == 0.0


def test_a_model_the_previous_engine_does_not_run_is_a_skip(pulse, runs):
    _, fail = runs
    fail[:] = [
        SimulationError("stalled", code="solver.stalled"),
        lambda job, kw: kw.get("switches") == "live",
    ]
    v = H.check_held(pulse)
    assert v.status == "skip", v.note
    assert "the previous engine does not run this model (solver.stalled)" in v.note


def test_columns_the_previous_engine_refuses_are_a_skip(pulse, runs):
    _, fail = runs
    fail[:] = [
        SimulationError("not finite", code="sens.not_finite"),
        lambda job, kw: "sensitivity_params" in kw and kw.get("switches") == "live",
    ]
    v = H.check_held_sens(pulse)
    assert v.status == "skip", v.note
    assert "the previous engine does not run these columns (sens.not_finite)" in v.note


def test_columns_the_held_engine_refuses_are_counted_by_their_code(pulse, runs):
    _, fail = runs
    refusal = SensitivityRefusedForParametersError("x", code="sens.refused_for_parameters")
    fail[:] = [refusal, lambda job, kw: _held_sens(kw)]
    v = H.check_held_sens(pulse)
    assert (v.status, v.extra["code"]) == ("unsupported", "sens.refused_for_parameters"), v.note


def test_columns_with_no_tighter_reference_are_a_skip(pulse, runs, live_off):
    _, fail = runs
    live_off(1e-9, "columns")
    fail[:] = [
        SimulationError("stalled", code="solver.stalled"),
        lambda job, kw: "sensitivity_params" in kw and job.rtol < pulse.job.rtol,
    ]
    v = H.check_held_sens(pulse)
    assert v.status == "skip", v.note
    assert "no reference" in v.note


def test_a_held_sensitivity_run_that_fails_is_a_finding(pulse, runs):
    _, fail = runs
    fail[:] = [RuntimeError("a bug"), lambda job, kw: _held_sens(kw)]
    v = H.check_held_sens(pulse)
    assert (v.status, v.extra["code"]) == ("exception", "RuntimeError"), v.note
    assert v.extra["movers"] == ["on", "D"]


def _sens(kw) -> bool:
    return "sensitivity_params" in kw


def test_columns_the_solver_gives_up_on_under_both_engines_are_a_skip(pulse, runs):
    """BIOMD0000000451's columns are not finite at t = 0 on either engine."""
    seen, fail = runs
    fail[:] = [SimulationError("not finite", code="solver.failed"), lambda job, kw: _sens(kw)]
    v = H.check_held_sens(pulse)
    assert v.status == "skip", v.note
    assert "neither engine runs these columns (held solver.failed, live solver.failed)" in v.note
    assert v.extra["movers"] == ["on", "D"]
    assert [kw.get("switches") for _, kw in seen if _sens(kw)] == [None, "live"]


def test_columns_the_solver_gives_up_on_under_the_held_engine_alone_are_a_finding(pulse, runs):
    _, fail = runs
    fail[:] = [
        SimulationError("not finite", code="solver.failed"),
        lambda job, kw: _held_sens(kw),
    ]
    v = H.check_held_sens(pulse)
    assert (v.status, v.extra["code"]) == ("exception", "solver.failed"), v.note


@pytest.mark.parametrize(
    "error", [RuntimeError("a bug"), SimulationError("lost carry", code="run.failed")]
)
def test_a_failure_that_is_not_the_solvers_is_a_finding_whatever_the_other_engine_does(
    pulse, runs, error
):
    _, fail = runs
    fail[:] = [error, lambda job, kw: _sens(kw)]
    assert H.check_held_sens(pulse).status == "exception"


@pytest.mark.parametrize(
    ("live", "status"),
    [
        (RuntimeError("a bug"), "exception"),
        (
            SensitivityRefusedForParametersError("x", code="sens.refused_for_parameters"),
            "exception",
        ),
        (SimulationTimeout("over", timeout=1.0, elapsed=2.0), "timeout"),
    ],
)
def test_only_a_solver_that_gives_up_on_both_is_no_finding(pulse, monkeypatch, live, status):
    real = D.run

    def run(job, nudge=0.0, **kw):
        if _held_sens(kw):
            raise SimulationError("not finite", code="solver.failed")
        if _sens(kw):
            raise live
        return real(job, nudge, **kw)

    monkeypatch.setattr(D, "run", run)
    assert H.check_held_sens(pulse).status == status


# --------------------------------------------------------------------------- #
# A row exactly on a crossing (contract D1)
# --------------------------------------------------------------------------- #
# A species an assignment gives, Y = 2 while t <= on and 0 after, feeding X.
# On the row at t = on both engines read the condition there (Y = 2), and the
# row is judged. CLOCK_SIDE_SBML switches on a clock C, C' = 1, instead: the held
# engine reads C <= on at the crossing itself (D7), the previous one at its
# integrated C, a rounding off, so the two can differ there and Y is not judged on
# that row.
SIDE_SBML = """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="side">
    <listOfCompartments>
      <compartment id="c" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="c" initialConcentration="0"
        hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialConcentration="0"
        hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="on" value="5" constant="true"/>
      <parameter id="kdeg" value="0.3" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="Y">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <piecewise>
            <piece><cn>2</cn><apply><leq/><csymbol encoding="text"
              definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol><ci>on</ci></apply></piece>
            <otherwise><cn>0</cn></otherwise>
          </piecewise>
        </math>
      </assignmentRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="make" reversible="false">
        <listOfProducts><speciesReference species="X" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>c</ci><ci>Y</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="lose" reversible="false">
        <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>c</ci><ci>kdeg</ci><ci>X</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""
ON_ROW = 10  # t = 5 on the grid of 21 points over (0, 10)
CLOCK_SIDE_SBML = (
    SIDE_SBML.replace(
        '<csymbol encoding="text"\n'
        '              definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>',
        "<ci>C</ci>",
    )
    .replace(
        "    </listOfSpecies>",
        '      <species id="C" compartment="c" initialConcentration="0"\n'
        '        hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>\n'
        "    </listOfSpecies>",
    )
    .replace(
        "    </listOfReactions>",
        '      <reaction id="tick" reversible="false">\n'
        '        <listOfProducts><speciesReference species="C" stoichiometry="1"'
        ' constant="true"/></listOfProducts>\n'
        '        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<ci>c</ci></math></kineticLaw>\n"
        "      </reaction>\n"
        "    </listOfReactions>",
    )
)


@pytest.fixture
def side(tmp_path):
    path = tmp_path / "side.xml"
    path.write_text(SIDE_SBML)
    return D.Base(D.Job("side", path, 0.0, 10.0, 21, rtol=1e-8, atol=1e-10))


@pytest.fixture
def side_clock(tmp_path):
    assert CLOCK_SIDE_SBML.count("<ci>C</ci>") == 1 and 'id="tick"' in CLOCK_SIDE_SBML
    path = tmp_path / "side_clock.xml"
    path.write_text(CLOCK_SIDE_SBML)
    return D.Base(D.Job("side_clock", path, 0.0, 10.0, 21, rtol=1e-8, atol=1e-10))


class _Cell:
    """A run's Result with one cell moved by ``share`` of its series'
    peak: a species at ``row``, or with ``col``, that column of it."""

    def __init__(self, result, share: float, row: int, species: str, col: str | None = None):
        self._r = result
        sp = list(result.species_names).index(species)
        if col is None:
            a = np.array(result.species, dtype=float)
            a[row, sp] += share * np.abs(a[:, sp]).max()
            self._moved = {"species": a, "_species": a}
        else:
            a = np.array(result._sensitivities, dtype=float)
            j = list(result._sensitivity_params).index(col)
            a[row, sp, j] += share * np.abs(a[:, sp, j]).max()
            self._moved = {"_sensitivities": a}

    def __getattr__(self, name):
        return self._moved[name] if name in self._moved else getattr(self._r, name)


def _move_cell(monkeypatch, *, sens: bool, **cell):
    real = D.run

    def run(job, nudge=0.0, **kw):
        result, sim = real(job, nudge, **kw)
        if kw.get("switches") == "live" and sens == ("sensitivity_params" in kw):
            result = _Cell(result, **cell)
        return result, sim

    monkeypatch.setattr(D, "run", run)


def test_a_row_on_a_time_crossing_is_judged_in_a_species_an_assignment_gives(side):
    live, _ = D.run(side.job, switches="live")
    y = side.species_names.index("Y")
    assert (side.x[ON_ROW, y], np.asarray(live.species)[ON_ROW, y]) == (2.0, 2.0)
    v = H.check_held(side)
    assert v.status == "pass", v.note
    assert "rows_on_crossings" not in v.extra and "on a crossing" not in v.note
    sens = H.check_held_sens(side)
    assert sens.status == "pass", sens.note
    assert "rows_on_crossings" not in sens.extra
    # Y's columns, through the switch, are finite on neither engine.
    for switches in ("live", "held"):
        r, _ = D.run(side.job, switches=switches, sensitivity_params=["on", "kdeg"])
        assert np.isnan(np.asarray(r._sensitivities)[:, y, :]).all()


def test_a_row_on_a_clock_crossing_reports_either_side_in_a_species_an_assignment_gives(
    side_clock,
):
    live, _ = D.run(side_clock.job, switches="live")
    y = side_clock.species_names.index("Y")
    # The held engine reads C <= on with C on the crossing; the previous one at
    # its integrated C, 5 or a rounding past it.
    assert side_clock.x[ON_ROW, y] == 2.0
    assert np.asarray(live.species)[ON_ROW, y] in (0.0, 2.0)
    v = H.check_held(side_clock)
    assert v.status == "pass", v.note
    assert v.extra["rows_on_crossings"] == 1
    assert "1 row exactly on a crossing" in v.note
    sens = H.check_held_sens(side_clock)
    assert sens.status == "pass", sens.note
    assert sens.extra["rows_on_crossings"] == 1


def test_a_switch_only_an_assignment_reads_is_found_on_its_row(tmp_path):
    # X made at a constant rate: the switch is in Y's assignment alone, which
    # no rate law reads.
    text = CLOCK_SIDE_SBML.replace("<ci>c</ci><ci>Y</ci>", "<ci>c</ci><ci>kdeg</ci>")
    assert text != CLOCK_SIDE_SBML
    path = tmp_path / "side_out.xml"
    path.write_text(text)
    base = D.Base(D.Job("side_out", path, 0.0, 10.0, 21, rtol=1e-8, atol=1e-10))
    v = H.check_held(base)
    assert (v.status, v.extra["rows_on_crossings"]) == ("pass", 1), v.note


def test_the_cells_a_row_on_a_crossing_may_report_either_side_in(
    side, side_clock, pulse, tmp_path
):
    held, _ = D.run(side_clock.job, switches="held")
    assert [tuple(c) for c in np.argwhere(H.on_crossings(side_clock.job, held))] == [(ON_ROW, 1)]
    # On a time crossing, none: both engines read the condition there (D1).
    held, _ = D.run(side.job, switches="held")
    assert not H.on_crossings(side.job, held).any()
    # With no row on the crossing, none.
    off = D.Job("side_clock", side_clock.job.path, 0.0, 10.0, 20, rtol=1e-8, atol=1e-10)
    held, _ = D.run(off, switches="held")
    assert not H.on_crossings(off, held).any()
    # The pulse's crossings, at rows 6 and 14, move only species the
    # integrator carries.
    held, _ = D.run(pulse.job, switches="held")
    assert not H.on_crossings(pulse.job, held).any()


@pytest.mark.parametrize("sens", [False, True])
@pytest.mark.parametrize(
    ("species", "row", "status"),
    [("Y", ON_ROW, "pass"), ("Y", ON_ROW - 1, "diff"), ("X", ON_ROW, "diff")],
)
def test_on_a_crossing_s_row_a_species_the_integrator_carries_is_judged(
    side_clock, monkeypatch, sens, species, row, status
):
    _move_cell(monkeypatch, sens=sens, share=1e-2, row=row, species=species)
    v = (H.check_held_sens if sens else H.check_held)(side_clock)
    assert v.status == status, v.note


@pytest.mark.parametrize("sens", [False, True])
def test_on_a_time_crossing_s_row_a_species_an_assignment_gives_is_judged(side, monkeypatch, sens):
    _move_cell(monkeypatch, sens=sens, share=1e-2, row=ON_ROW, species="Y")
    v = (H.check_held_sens if sens else H.check_held)(side)
    assert v.status == "diff", v.note


@pytest.mark.parametrize(("col", "row"), [("on", 6), ("on", 14), ("D", 14), ("k0", 6), ("on", 5)])
def test_on_a_crossing_s_row_each_column_of_a_species_the_integrator_carries_is_judged(
    pulse, monkeypatch, col, row
):
    # Both engines report the side after a time crossing in these columns
    # (contract G6), so an engine that lost the jump there differs.
    _move_cell(monkeypatch, sens=True, share=1e-2, row=row, species="X()", col=col)
    v = H.check_held_sens(pulse)
    assert v.status == "diff", v.note
