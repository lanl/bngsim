"""Held engine (``switches='held'``): five bugs a reading of the whole engine
found, before its clean-up (#2428).

Each case was right on today's engine and not on the held one:

- an event that fires in the same instant as a compartment's size jump had the
  jump left out of the sensitivities its values read: dB/dk came back -4.39
  for the -2.20 of finite differences;
- a run whose last output lies on a switch into a branch that is not finite
  there ended in an untyped ``ValueError`` once the model had an event;
- a run with a switch or an event over a span beyond what CVODE can start on
  (1e30 time units for a rate of 1) returned a state of zeros;
- ``%``, ``equal()`` and ``not_equal()`` of a value that switches were read by a
  rule of their own at the switch, not the engine's: ``if(X > 0.5, 2, 1) % 0.1``
  came out 0 for 0.1;
- a stop two doubles after the end of a CVODE step ended the run with
  CVODE's "tout too close to t0".

Expected values are closed forms, finite differences of runs without
sensitivities, and today's engine.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest

ENGINES = ["held", "live"]


def _run(text, times, *, switches="held", params=(), rtol=1e-10, atol=1e-12, **kw):
    model = bngsim.Model.from_antimony_string(text)
    columns = {"sensitivity_params": list(params)} if params else {}
    sim = bngsim.Simulator(model, method="ode", switches=switches, **columns)
    return sim.run(sample_times=list(times), rtol=rtol, atol=atol, **kw)


# ── An event in the same instant as a compartment's size jump ───────────────

K, S0 = 0.3, 4.0


def _resized(rhs, trigger, options="", k=K):
    return (
        f"compartment cv; species S in cv; species B; B = 0; k = {k!r}; S = {S0}\n"
        "cv := piecewise(1, time < 2, 2)\n"
        "J1: S -> ; k*S*cv\n"
        f"E2: at {trigger}{options}: B = {rhs}\n"
    )


@pytest.mark.parametrize("switches", ENGINES)
@pytest.mark.parametrize(
    ("rhs", "trigger", "options", "factor"),
    [
        ("S", "(time >= 2)", "", 0.5),
        ("3*S", "(time >= 2)", "", 1.5),
        ("S*cv", "(time >= 2)", "", 1.0),
        ("S", "(time > 2)", "", 0.5),
        ("S", "(time >= 2)", ", fromTrigger=false", 0.5),
    ],
    ids=["value", "scaled", "amount", "strict", "at-execution"],
)
def test_an_event_reads_columns_a_size_jump_rescaled_once(rhs, trigger, options, factor, switches):
    """cv doubles at t = 2 and halves [S] = S0·e^(−2k), and the event sets B from
    the halved value: dB/dk = −2·B. The held engine read the columns from before
    the jump."""
    out = _run(_resized(rhs, trigger, options), [0.0, 1.0, 3.0], switches=switches, params=["k"])
    b = list(out.species_names).index("B")
    expected = factor * S0 * math.exp(-2 * K)
    assert out.species[-1, b] == pytest.approx(expected, rel=1e-7)
    assert np.asarray(out.sensitivities)[-1, b, 0] == pytest.approx(-2 * expected, rel=1e-6)


# ── A last output on a switch into a branch that is not finite there ────────


def _log_branch(event):
    return (
        "species X, Y; X = 1; Y = 0; k = 1; c = 1\n"
        "J0: -> X; piecewise(k, time < c, k*(time - c)*ln(time - c))\n"
        + ("E1: at (time >= 5): Y = 1\n" if event else "")
    )


@pytest.mark.parametrize("event", [False, True])
def test_a_last_output_on_a_branch_not_finite_there_keeps_its_row(event):
    """X = 1 + k·t up to t = c, where the next branch reads 0·ln 0. The run ends
    there, and no column of ``k`` reads that branch: dX/dk = 1."""
    out = _run(_log_branch(event), [0.0, 0.5, 1.0], params=["k"])
    assert out.species[-1, 0] == pytest.approx(2.0, rel=1e-9)
    assert np.asarray(out.sensitivities)[-1, 0, 0] == pytest.approx(1.0, rel=1e-8)


@pytest.mark.parametrize("event", [False, True])
def test_a_column_that_reads_the_branch_is_refused_by_its_code(event):
    """``c`` moves the switch, so its column does read the branch past it."""
    with pytest.raises(bngsim.BngsimError) as err:
        _run(_log_branch(event), [0.0, 0.5, 1.0], params=["k", "c"])
    assert err.value.code == "solver.branch_not_finite"


# ── Spans CVODE cannot start on ─────────────────────────────────────────────

FAR = {
    "event": "species A, B; A = 1; B = 0; k = 1\nJ1: A -> B; k*A\nE: at (time > 2): A = 1\n",
    "state": (
        "species A, B, C; A = 1; B = 0; C = 0; k = 1\n"
        "J1: A -> B; k*A\nJ2: -> C; piecewise(1, (B > 0.5) && (C < 1), 0)\n"
    ),
    "time": "species A, B; A = 1; B = 0; k = 1\nJ1: A -> B; k*A*piecewise(1, time < 2, 2)\n",
}
# At t = 2 the event fills A again, B having e^(−2) short of the first 1.
FAR_END = {"event": [0.0, 2.0 - math.exp(-2.0)], "state": [0.0, 1.0, 1.0], "time": [0.0, 1.0]}


@pytest.mark.parametrize("params", [(), ("k",)], ids=["plain", "columns"])
@pytest.mark.parametrize("kind", sorted(FAR))
def test_a_restart_over_a_span_cvode_loses_is_refused(kind, params):
    """1e60 time units past a rate of 1: CVODE's first step after the switch is
    sized for the span, and the held engine returned zeros."""
    with pytest.raises(bngsim.UsageError, match="time scale"):
        _run(FAR[kind], [0.0, 1.0, 1e60], params=params)


@pytest.mark.parametrize("params", [(), ("k",)], ids=["plain", "columns"])
@pytest.mark.parametrize("kind", sorted(FAR))
def test_a_far_end_behind_near_rows_is_reached(kind, params):
    """Control, and the way out the refusal names: near rows let CVODE's steps
    grow, and the run then reaches 1e60."""
    out = _run(FAR[kind], [0.0, 1.0, 3.0, 10.0, 1e3, 1e60], params=params, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(out.species[-1], FAR_END[kind], rtol=1e-5, atol=1e-6)


def test_near_rows_do_not_move_the_steps_of_a_span_cvode_takes():
    """Control (contract G6). Inside CVODE's reach the first step is still sized
    for the span, whatever rows are asked for."""
    few = _run(FAR["state"], [0.0, 1e6])
    many = _run(FAR["state"], [0.0, 1.0, 3.0, 10.0, 1e3, 1e6])
    assert few.solver_stats["n_steps"] == many.solver_stats["n_steps"]
    np.testing.assert_array_equal(few.species[-1], many.species[-1])


# ── %, equal() and not_equal() of a value that switches ─────────────────────


def _net(tmp_path, law, x0="1", decay=True):
    path = tmp_path / "model.net"
    path.write_text(
        "begin parameters\n 1 one 1\n 2 kd 1\nend parameters\n"
        f"begin functions\n 1 f() {law}\nend functions\n"
        f"begin species\n 1 Z() 0\n 2 X() {x0}\nend species\n"
        "begin reactions\n 1 0 1 f\n" + (" 2 2 0 kd\n" if decay else "") + "end reactions\n"
        "begin groups\n 1 Zobs 1\n 2 Xobs 2\nend groups\n"
    )
    return bngsim.Model.from_net(str(path))


@pytest.mark.parametrize(
    ("law", "before", "after"),
    [
        ("(if(Xobs > 0.5, 2, 1)) % 0.1", math.fmod(2, 0.1), math.fmod(1, 0.1)),
        ("mod(if(Xobs > 0.5, 2, 1), 0.1)", math.fmod(2, 0.1), math.fmod(1, 0.1)),
        ("(if(Xobs > 0.5, 2, -1)) % 0.3", math.fmod(2, 0.3), math.fmod(-1, 0.3)),
        ("equal(if(Xobs > 0.5, 1, 0.1+0.2), 0.3)", 0.0, 1.0),
        ("not_equal(if(Xobs > 0.5, 1, 0.1+0.2), 0.3)", 1.0, 0.0),
    ],
    ids=["percent", "mod", "negative", "equal", "not_equal"],
)
@pytest.mark.parametrize("switches", ENGINES)
def test_a_construct_of_a_switched_value_reads_as_the_engine_does(
    tmp_path, law, before, after, switches
):
    """X = e^(−t) passes 0.5 at t = ln 2, so Z = before·ln 2 + after·(2 − ln 2)
    at t = 2. 1/0.1 rounds to 10, but 1 % 0.1 is 0.09999999999999995; and
    ``equal`` and ``not_equal`` compare within a tolerance, which 0.1 + 0.2 and
    0.3 are inside."""
    sim = bngsim.Simulator(_net(tmp_path, law), method="ode", switches=switches)
    out = sim.run(sample_times=[0.0, 0.5, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    cross = math.log(2.0)
    expected = before * cross + after * (2.0 - cross)
    assert out.species[-1, 0] == pytest.approx(expected, rel=1e-7, abs=1e-9)


@pytest.mark.parametrize(
    ("law", "x0"),
    [("Xobs % 0.1", "1"), ("equal(Xobs, 0.3)", "0.30000000000000004")],
    ids=["percent", "equal"],
)
def test_a_construct_of_a_state_that_stands_still_reads_as_the_engine_does(tmp_path, law, x0):
    """X does not move, so the construct keeps the value it has at the start."""
    out = {
        sw: np.asarray(
            bngsim.Simulator(_net(tmp_path, law, x0, decay=False), method="ode", switches=sw)
            .run(sample_times=[0.0, 1.0, 2.0], rtol=1e-10, atol=1e-12)
            .species
        )
        for sw in ENGINES
    }
    assert out["live"][-1, 0] > 0.1
    np.testing.assert_allclose(out["held"], out["live"], rtol=1e-9)


# ── A stop just past the end of a CVODE step ────────────────────────────────


@pytest.mark.parametrize("switches", ENGINES)
def test_a_stop_just_past_the_end_of_a_step_is_reached(switches):
    """T1 = t passes b on CVODE's own step, whose end is a double or two short
    of the events' stop at t = 3. The held engine asked CVODE to go on over
    those doubles, and it will not. S = 0.25·t up to 3, then t − 2.25."""
    out = _run(
        "species S, T1; S = 0; T1 = 0; a = 1; b = 3\n"
        "Jc: -> T1; 1\n"
        "Js: -> S; piecewise(1, T1 > b, 0.25)\n"
        "E0: at 1 after (time > 3 && S > 0.25): a = a + 1\n"
        "E2: at 0.5 after (time > a): a = time\n",
        range(7),
        switches=switches,
    )
    np.testing.assert_allclose(out.species[-1], [3.75, 6.0], rtol=1e-9)
