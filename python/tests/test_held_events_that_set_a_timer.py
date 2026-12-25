"""Held engine (``switches='held'``): events that set a timer onto another event's threshold.

A countdown that runs from 2 to 0 and is set back to 2 makes ``T >= 2`` true for that instant
alone: it runs down again at once. The engine took the value read there for the rounding of the
timer, kept the trigger false, and the event never fired. The reference here is what the text of
the model says: counts worked out by hand, and a simulator that keeps each timer as an exact
fraction.

The last part is an event that guards a state coming to rest on its threshold, ``at (V < 0): V =
0`` for a V that decays to 0. The solver's error alone takes V across, at a time with no
derivative, and the sensitivities were refused, though the event changes nothing.
"""

from __future__ import annotations

import random
from fractions import Fraction

import bngsim
import numpy as np
import pytest


def _run(text, cuts, between=None, rtol=1e-8, engine="held", **options):
    """The runs between the times ``cuts``, each from where the last ended, with the species in
    ``between[i]`` set before the i-th. The last one's result."""
    model = bngsim.Model.from_antimony_string(text)
    if engine == "held":
        options["switches"] = "held"
    sim = bngsim.Simulator(model, method="ode", **options)
    result = None
    for i, span in enumerate(zip(cuts, cuts[1:], strict=False)):
        for name, value in (between or {}).get(i, {}).items():
            model.set_concentration(name, value)
        live = {"start": "live"} if i else {}
        result = sim.run(t_span=span, n_points=5, rtol=rtol, atol=rtol * 1e-2, **live)
    return result


def _timer(start, rate, *events, more=""):
    species = "species T, N; N = 0;" + more
    return "\n".join([species, f"T = {start}; w = {rate};", "T' = w;", *events]) + "\n"


SET = "S: at (time >= 1): T = 5;"
COUNT = "E: at ({}): N = N + 1;".format
BACK = "R: at (T <= 0): T = 2;"

#: By name: a model, its cuts, what is set between runs, and how often E fires.
TIMERS = {
    "countdown set to its full time": (_timer(2, -1, BACK, COUNT("T >= 2")), (0, 9), {}, 4),
    "the same, beside a fast exchange": (
        _timer(
            2, -1, BACK, COUNT("T >= 2"), "A -> B; 2000*A - 1000*B;", more="species A = 1, B = 0;"
        ),
        (0, 9),
        {},
        4,
    ),
    "a third of a unit long": (
        _timer("1/3", -1, "R: at (T <= 0): T = 1/3;", COUNT("T >= 1/3")),
        (0, 10.1),
        {},
        30,
    ),
    "runs down through it": (_timer(0, -1, SET, COUNT("T >= 5")), (0, 3), {}, 1),
    "runs down, strict": (_timer(0, -1, SET, COUNT("T > 5")), (0, 3), {}, 0),
    "runs up through it": (_timer(9, 1, SET, COUNT("T <= 5")), (0, 3), {}, 1),
    "runs up, strict": (_timer(9, 1, SET, COUNT("T < 5")), (0, 3), {}, 0),
    "runs on past it, strict": (_timer(0, 1, SET, COUNT("T > 5")), (0, 3), {}, 1),
    "on it already": (_timer(6, -1, SET, COUNT("T >= 5")), (0, 3), {}, 0),
    "a floor under the timer": (
        _timer(6, -1, "S: at (T <= 5): T = 5;", COUNT("T >= 5")),
        (0, 3),
        {},
        0,
    ),
    "the threshold set to the timer": (
        _timer(5, -1, "S: at (time >= 1): L = T;", COUNT("T >= L"), more="species L = 9;"),
        (0, 3),
        {},
        1,
    ),
    "the threshold set to the time": (
        _timer(5, -1, "S: at (time >= 1): L = time;", COUNT("time <= L"), more="species L = -1;"),
        (0, 3),
        {},
        1,
    ),
    "set by a delayed event": (
        _timer(0, -1, "S: at 1 after (time >= 1): T = 5;", COUNT("T >= 5")),
        (0, 3),
        {},
        1,
    ),
    "a delayed event of its own": (
        _timer(0, -1, SET, "E: at 1 after (T >= 5): N = N + 1;"),
        (0, 3),
        {},
        1,
    ),
    "a delayed one that needs it to last": (
        _timer(0, -1, SET, "E: at 1 after (T >= 5), persistent=false: N = N + 1;"),
        (0, 3),
        {},
        0,
    ),
    "set between two runs, down": (_timer(3, -1, COUNT("T >= 5")), (0, 1, 3), {1: {"T": 5}}, 1),
    "set between two runs, up": (_timer(8, 1, COUNT("T <= 5")), (0, 1, 3), {1: {"T": 5}}, 1),
    "strict, set between two runs": (
        _timer(3, -1, COUNT("T < 5")),
        (0, 1, 3),
        {1: {"T": 5}},
        1,
    ),
    "strict, set after the runs' start": (
        # The trigger falls as T is set to 5, and again to 4 by the event that fires there.
        _timer(3, -1, "S: at (T >= 5): T = 4;", COUNT("T < 4")),
        (0, 1, 3),
        {1: {"T": 5}},
        1,
    ),
    "runs cut where it is set back": (
        _timer(2, -1, BACK, COUNT("T >= 2")),
        (0, 2, 4, 7),
        {},
        3,
    ),
    # A write that turns the trigger off, and one that turns it on where it has just fallen.
    "set onto it from above, strict": (
        # At 0, 1/3, 2/3 and so on to 2, as each round takes T from 1/3 to 1.
        _timer(
            1,
            2,
            "S: at (T > 1), priority=9: T = 0;",
            "U: at (T <= 1), priority=7: T = 1;",
            "E: at (T > 0), priority=8: N = N + 1, T = 1/3;",
        ),
        (0, 2.25),
        {},
        7,
    ),
    "set back onto it as it falls": (
        _timer(
            2,
            -1,
            "S: at (T < 1), priority=9: T = 0;",
            "U: at (T <= 0), priority=8: T = 1;",
            "E: at (T >= 1), priority=7: N = N + 1, T = 2;",
        ),
        (0, 5.5),
        {},
        5,
    ),
    # What holds on the threshold of a timer the run has integrated, a rounding error off it.
    "holds as it is set back": (_timer(2, -0.3, BACK, COUNT("T >= 0")), (0, 40), {}, 0),
    "holds as it is set up": (
        _timer(0, 0.3, "R: at (T >= 2): T = 0;", COUNT("T <= 2")),
        (0, 40),
        {},
        0,
    ),
    "a cap over a dose, strict": (
        _timer(1.95, 0.1, "S: at (time >= 1): T = 5;", "E: at (T > 2): N = N + 1, T = 2;"),
        (0, 0.4, 4),
        {1: {"T": 3}},
        1,
    ),
    "a delayed cap, strict": (
        _timer(1.95, 0.1, "E: at 1 after (T > 2): N = N + 1, T = 2;"),
        (0, 4),
        {},
        3,
    ),
    "a delayed cap": (
        _timer(1.95, 0.1, "E: at 1 after (T >= 2): N = N + 1, T = 2;"),
        (0, 4),
        {},
        1,
    ),
    "a cap, and one that sets it under": (
        _timer(
            1.95,
            0.1,
            "E: at (T > 2), priority=2: N = N + 1, T = 2;",
            "S: at (T <= 2), priority=1: T = 1.9;",
        ),
        (0, 4),
        {},
        4,
    ),
}


@pytest.mark.parametrize("name", TIMERS)
def test_an_event_that_sets_a_timer_turns_the_triggers_that_read_it(name):
    text, cuts, between, fires = TIMERS[name]
    for rtol in (1e-5, 1e-8, 1e-11):
        assert _run(text, cuts, between, rtol).species["N"][-1] == fires


@pytest.mark.parametrize("rate", [1, 0.5, 1 / 3, 0.3, 0.7])
@pytest.mark.parametrize("at", [0.3, 0.7, 1.1, 5])
def test_a_trigger_that_falls_as_the_timers_rate_is_set_rises_again(rate, at):
    """T runs from 0 to 1.6*at and is set back, four times, and S sets its rate as it passes at."""
    text = f"""species T, N, w; T = 0; N = 0; w = {rate!r}; T' = w;
    R: at (T >= {1.6 * at!r}), priority=3: T = 0;
    S: at (T >= {at!r}), priority=2: w = {rate!r};
    E: at (T <= {at!r}), priority=1: N = N + 1;
    """
    assert _run(text, (0, 4.9 * 1.6 * at / rate)).species["N"][-1] == 4


#: By name: an event that gives T back what T held, and how often E, on another trigger, fires.
#: T runs up from 0, and passes c at {t}.
GIVEN_BACK = {
    "at once": ("at (time >= {t})", "T >= {c}", 1),
    "at once, strict": ("at (time > {t})", "T > {c}", 1),
    "after a delay": ("at 2 after (T >= {c}), fromTrigger=true", "T >= {c}", 1),
    "after a delay, from below": ("at 2 after (T >= {c}), fromTrigger=true", "T < {c}", 0),
    "strict, after a delay": ("at 2 after (T > {c}), fromTrigger=true", "T > {c}", 1),
    "strict, `>=` reads it": ("at 2 after (T > {c}), fromTrigger=true", "T >= {c}", 1),
    "strict, from below": ("at 2 after (T > {c}), fromTrigger=true", "T <= {c}", 0),
}


@pytest.mark.parametrize("value", ["T", "piecewise(0, N > 50, T)"])
@pytest.mark.parametrize("name", GIVEN_BACK)
def test_an_event_that_gives_a_timer_back_what_it_held_turns_nothing(name, value):
    """``T = T`` sets nothing at once, and after a delay gives T back what it held at the event's
    trigger: its threshold (``>=``), or a hair past it (``>``)."""
    event, trigger, fires = GIVEN_BACK[name]
    for rate in (1, 0.1, 0.3, 1 / 3, 0.7, 2.2, 3):
        for c in (0.3, 1.1, 1.5, 7.7):
            text = _timer(
                0,
                rate,
                f"G: {event}: T = {value};".format(t=repr(c / rate), c=c),
                COUNT(trigger.format(c=c)),
            )
            assert _run(text, (0, c / rate + 2.5)).species["N"][-1] == fires, text


@pytest.mark.parametrize("trigger", ["T >= 5 && U >= {}", "T >= 5 && U > {}"])
def test_a_timer_set_between_runs_leaves_another_on_its_crossing(trigger):
    """The first run ends where U crosses and E fires. T is set from 6 to 7 before the second."""
    for rate in (1, 0.1, 0.3, 1 / 3, 0.7, 2.2, 3.3):
        for c in (0.7, 1.1, 3, 33.3):
            text = f"species T, U, N; T = 6; U = 0; N = 0; T' = 0.001; U' = {rate!r};\n"
            text += COUNT(trigger.format(c))
            out = _run(text, (0, c / rate, c / rate + 1), {1: {"T": 7}})
            assert out.species["N"][-1] == 1, text


#: A trigger on T, which runs up to its threshold at a row, and whether the row is after its event.
ON_A_ROW = {
    "T >= {}": 1,
    "T > {}": 0,
    "!(T < {})": 1,
    "!(T <= {})": 0,
    "T >= {} && T < 1000": 1,
    "T > {} || T < -1": 0,
}


@pytest.mark.parametrize("trigger", ON_A_ROW)
def test_a_row_on_a_timers_threshold_shows_what_its_event_did(trigger):
    tried = 0
    for rate in (0.1, 0.2, 0.3, 0.6, 0.7, 1.1):
        for t in (1, 2, 3, 5, 6, 7, 10):
            at = float(f"{rate * t:.12g}")
            if not at / rate == at * (1 / rate) == t:
                continue  # the crossing is a rounding error before the row, or after it
            tried += 1
            text = _timer(0, rate, COUNT(trigger.format(repr(at))))
            sim = bngsim.Simulator(
                bngsim.Model.from_antimony_string(text), method="ode", switches="held"
            )
            out = sim.run(sample_times=[0, t, t + 1], rtol=1e-8, atol=1e-10)
            assert list(out.species["N"]) == [0, ON_A_ROW[trigger], 1], text
    assert tried > 20


# ── Random timers, beside exact fractions ───────────────────────────────────

OPS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


class _NoAnswer(Exception):
    """A model whose events fire without end, or whose cuts or crossings meet."""


def _timer_model(seed):
    """A timer that two to four events watch and set, and that is set between runs."""
    pick = random.Random(seed)
    scale = Fraction(pick.choice(["1", "1/10", "1/3", "7"]))
    values = [scale * n for n in (0, 1, 2, 3, 5)]
    events = [
        (pick.choice(list(OPS)), pick.choice(values), pick.choice([None, *values]))
        for _ in range(pick.choice([2, 3, 3, 4]))
    ]
    legs = pick.choice([1, 1, 2, 3])
    cuts = [Fraction(0)]
    for _ in range(legs):
        cuts.append(cuts[-1] + Fraction(pick.randint(5, 40), 13))
    return {
        "start": pick.choice(values),
        "rate": Fraction(pick.choice(["1", "-1", "2", "-2", "1/3", "-1/3", "3/10", "-3/10"])),
        "events": events,
        "alarm": (Fraction(pick.randint(3, 40), 7), pick.choice(values)),
        "cuts": cuts,
        "between": {i: {"T": pick.choice(values)} for i in range(1, legs) if pick.random() < 0.7},
    }


def _well_posed(m):
    """Not so with an event that sets the timer onto its own strict threshold, and fires again just
    past it without end."""
    return all(op in ("<=", ">=") or to != at for op, at, to in m["events"])


def _exact_counts(m):
    """How often each event fires, the last of them the alarm's."""
    alarm, alarm_to = m["alarm"]
    events = [*m["events"], (">=", None, alarm_to)]
    t, timer, rate = Fraction(0), m["start"], m["rate"]
    fires = [0] * len(events)

    def holds(i, past, wrote):
        op, at, _ = events[i]
        if at is None:
            return t >= alarm
        return OPS[op](rate, 0) if past and not wrote and timer == at else OPS[op](timer, at)

    def settle(held):
        """Fires what turns true at t, and then what does just past it."""
        nonlocal timer
        for past in (False, True):
            wrote = False
            queue = []
            while True:
                now = [holds(i, past, wrote) for i in range(len(events))]
                queue += [i for i, yes in enumerate(now) if yes and not held[i]]
                held = now
                if not queue:
                    if not (past and wrote):
                        break
                    wrote = False
                    continue
                queue.sort()  # the events' priorities fall in their order
                i = queue.pop(0)
                fires[i] += 1
                if sum(fires) > 120:
                    raise _NoAnswer
                if events[i][2] is not None:
                    timer, wrote = events[i][2], True
        return held

    held = [True] * len(events)
    for leg, end in enumerate(m["cuts"][1:]):
        timer = m["between"].get(leg, {}).get("T", timer)
        held = settle(held)
        while True:
            ahead = [(at - timer) / rate for _, at, _ in m["events"]]
            ahead = sorted({d for d in [*ahead, alarm - t] if d > 0})
            if any(0 < abs(d - (end - t)) < Fraction(1, 10**6) or d == end - t for d in ahead):
                raise _NoAnswer
            if not ahead or ahead[0] > end - t:
                break
            t, timer = t + ahead[0], timer + rate * ahead[0]
            held = settle(held)
        t, timer = end, timer + rate * (end - t)
    return fires


def _timer_text(m):
    n = len(m["events"])
    counts = [f"N{i}" for i in range(n + 1)]
    lines = [f"species T, {', '.join(counts)};", f"T = {m['start']};", f"T' = {m['rate']};"]
    lines += [f"{name} = 0;" for name in counts]
    triggers = [(f"T {op} {at}", to) for op, at, to in m["events"]]
    triggers.append((f"time >= {m['alarm'][0]}", m["alarm"][1]))
    for i, (trigger, to) in enumerate(triggers):
        sets = "" if to is None else f", T = {to}"
        # The counts are read as the event is carried out: one that turns true twice counts twice.
        lines.append(
            f"E{i}: at ({trigger}), priority={n - i}, fromTrigger=false: N{i} = N{i} + 1{sets};"
        )
    return "\n".join(lines) + "\n"


def _with_answers(wanted):
    seed, found = 0, []
    while len(found) < wanted:
        m = _timer_model(seed)
        try:
            if _well_posed(m) and sum(_exact_counts(m)) > 2:
                found.append(seed)
        except _NoAnswer:
            pass
        seed += 1
    return found


@pytest.mark.parametrize("seed", _with_answers(60))
def test_random_timers_fire_as_often_as_in_exact_fractions(seed):
    m = _timer_model(seed)
    cuts = [float(t) for t in m["cuts"]]
    between = {i: {"T": float(v["T"])} for i, v in m["between"].items()}
    out = _run(_timer_text(m), cuts, between)
    counted = [out.species[f"N{i}"][-1] for i in range(len(m["events"]) + 1)]
    assert counted == _exact_counts(m), _timer_text(m)


# ── With sensitivities ──────────────────────────────────────────────────────


def test_a_dose_given_as_the_timer_is_set_back_has_its_sensitivities():
    """Doses at 2, 4, 6 and 8, as T is set back to ``full``, washed out at the rate d: X(9) is the
    sum of exp(-d*(9 - j*full))."""
    text = """species T, X; full = 2; d = 0.3; dose = 1.5; T = full; X = 0;
    T' = -1; X' = -d*X;
    R: at (T <= 0): T = full;
    E: at (T >= full): X = X + dose;
    """
    out = _run(text, (0, 9), rtol=1e-10, sensitivity_params=["full", "d", "dose"])
    j = np.arange(1, 5)
    left = np.exp(-0.3 * (9 - 2.0 * j))
    want = [1.5 * (0.3 * j * left).sum(), -1.5 * ((9 - 2.0 * j) * left).sum(), left.sum()]
    x = list(out.species_names).index("X")
    assert out.species["X"][-1] == pytest.approx(1.5 * left.sum(), rel=1e-7)
    np.testing.assert_allclose(np.asarray(out.sensitivities)[-1, x], want, rtol=1e-6)


# ── A guard on a state that comes to rest ───────────────────────────────────

GUARDED = """species V, U, W, X; V = 1; U = 2; W = 0; X = 1; T = {timer}; k = {k!r}; q = 0.4;
U' = -q*U; V' = {rate}; W' = V - 0.3*W; X' = -0.1*X;
"""
RATES = {"decay": "-k*V", "saturating": "-k*V/(0.1 + V)", "driven": "-k*V*(1 + U)"}
RESTS = 25  # how many rates k each guard is tried at: whether it fires is up to the steps


def _guarded(guard, rate, k, rtol, timer=0):
    text = GUARDED.format(rate=RATES[rate], k=k, timer=timer) + guard + "\n"
    return _run(text, (0, 30), rtol=rtol, sensitivity_params=["k", "q"])


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("guard", ["G: at (V < 0): V = 0;", "G: at (V <= 0): V = 0;"])
def test_a_guard_that_changes_nothing_leaves_the_sensitivities(rate, guard):
    """V decays to 0 and the solver's error takes it below. The guard sets it back: every
    quantity and every sensitivity is that of the model with no guard."""
    for i in range(RESTS):
        k = 1.3 * (1 + i / 40)
        rtol = (1e-5, 1e-7, 1e-9)[i % 3]
        out, bare = _guarded(guard, rate, k, rtol), _guarded("", rate, k, rtol)
        for got, want in (
            (np.asarray(out.species), np.asarray(bare.species)),
            (np.asarray(out.sensitivities), np.asarray(bare.sensitivities)),
        ):
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, want, rtol=300 * rtol, atol=100 * rtol)


@pytest.mark.parametrize(
    "guard",
    [
        "G: at (V < 0): V = 0; E: at (V < 0): X = 5;",
        "G: at (V < 0): V = 0; E: at (V >= 0): X = 5;",
        "G: at (V < 0): V = 0, X = X*1.001;",
        "N = 0; G: at (V < 0): V = 0, N = N + 1;",
        "G: at (V < 0): V = 0, T = 0; E: at (time - T > 25): X = 5;",
    ],
    ids=["a dose", "a dose as it is set back", "a small dose", "a count", "a timer"],
)
def test_a_guard_whose_fire_is_in_the_result_is_refused(guard):
    """Whether V crosses 0 is up to the solver's steps, and here the result depends on it: where
    the event fires, k's column is refused, not answered as if it did not depend on k."""
    refused = 0
    for i in range(RESTS):
        k = 1.3 * (1 + i / 40)
        try:
            out = _guarded(guard, "saturating", k, 1e-6, timer=3)
        except bngsim.SensitivityRefusedForParametersError as refusal:
            assert "k" in str(refusal)
            refused += 1
        else:
            if "T = 0" not in guard:
                assert out.species["X"][-1] == pytest.approx(np.exp(-3.0), rel=1e-4)
    assert refused >= RESTS // 2
