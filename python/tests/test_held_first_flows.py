"""Where a held run goes from an instant whose own flows do not say (#2060, contract D8).

``if(A + B > 0, A/(A + B), 0)`` is 0/0 where both pools are empty and begin to fill, and
``if(time > on, (time - on)^(-0.3), 0)`` is infinite at ``on``. The held engine holds the side of
each switch past an instant, so it read those there and refused the run. It now reads them a little
later along the run's own path. Every run here has an exact answer.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError


def _run(text: str, end: float, params=(), rtol: float = 1e-8, atol: float = 1e-11):
    model = bngsim.Model.from_antimony_string(text)
    more = {"sensitivity_params": list(params)} if params else {}
    sim = bngsim.Simulator(model, switches="held", **more)
    return sim.run(t_span=(0.0, end), n_points=6, rtol=rtol, atol=atol, timeout=30)


def _last(result, name: str = "C") -> float:
    return float(np.asarray(result.species)[-1][list(result.species_names).index(name)])


def _columns(result, name: str = "C") -> np.ndarray:
    return np.asarray(result.sensitivities)[-1, list(result.species_names).index(name), :]


def _refused(text: str, end: float, params=()) -> str:
    with pytest.raises(SimulationError) as e:
        _run(text, end, params)
    assert e.value.code == "solver.branch_not_finite", e.value
    return str(e.value)


# ── The share of a pool that fills from nothing ─────────────────────────────

GUARDS = {
    "above 0": "piecewise(A/T, T > 0, 0)",
    "not at 0": "piecewise(A/T, T != 0, 0)",
    "else": "piecewise(0, T <= 0, A/T)",
    "both": "piecewise(A/T, A > 0 && B > 0, 0)",
    "one less the other": "piecewise(1 - B/T, T > 0, 0)",
    "by a root": "piecewise(sqrt(A/T)*sqrt(A/T), T > 0, 0)",
}
# What fills the pools, from when, and what else the model needs.
FEEDS = {
    "from the start": ("ka", "kb", 0.0, ""),
    "from a time": ("piecewise(ka, time >= t0, 0)", "piecewise(kb, time >= t0, 0)", 1.25, ""),
    "from an event": ("on*ka", "on*kb", 1.25, "on = 0; at (time >= t0): on = 1;"),
}
DRAINS = {"none": "", "decay": "A -> ; kd*A; B -> ; kd*B;"}


def _shares(guard: str, feed: str, drain: str) -> tuple[str, float]:
    a, b, start, more = FEEDS[feed]
    return (
        f"ka = 1; kb = 2; kd = 0.5; t0 = {start}; species A = 0; B = 0; C = 0; -> A; {a}; -> B;"
        f" {b}; {DRAINS[drain]} T := A + B; {more} -> C; {GUARDS[guard]};"
    ), 5.0 - start


@pytest.mark.parametrize("drain", DRAINS)
@pytest.mark.parametrize("feed", FEEDS)
@pytest.mark.parametrize("guard", GUARDS)
def test_the_share_of_pools_that_fill_from_nothing(guard: str, feed: str, drain: str) -> None:
    text, long = _shares(guard, feed, drain)
    for rtol in (1e-6, 1.03e-8):
        assert _last(_run(text, 5.0, rtol=rtol)) == pytest.approx(long / 3, rel=max(rtol, 1e-7))


@pytest.mark.parametrize("drain", DRAINS)
@pytest.mark.parametrize("feed", FEEDS)
@pytest.mark.parametrize("guard", ["above 0", "else"])
def test_the_columns_of_such_a_share(guard: str, feed: str, drain: str) -> None:
    text, long = _shares(guard, feed, drain)
    late = feed != "from the start"
    got = _run(text, 5.0, ["ka", "kb"] + (["t0"] if late else []))
    want = [2 / 9 * long, -1 / 9 * long] + ([-1 / 3] if late else [])
    assert _last(got) == pytest.approx(long / 3, rel=1e-7)
    np.testing.assert_allclose(_columns(got), want, rtol=1e-6)


# C(5) for a chain a0' = 1 - a0, a1' = a0 - a1, ..., from the series of each pool near 0 and
# scipy's DOP853 at rtol 1e-12 after it: the pools the share is of, and those it is among.
CHAINS = {
    ((1,), (1,)): (5.0, 3.75),
    ((2,), (1, 2)): (1.72497947, 1.14422665),
    ((1,), (1, 2)): (3.27502053, 2.60577335),
    ((3,), (2, 3)): (1.5505901, 1.00259699),
    ((4,), (3, 4)): (1.40059414, 0.887902582),
}


@pytest.mark.parametrize("t0", [0.0, 1.25])
@pytest.mark.parametrize("part, whole", CHAINS)
def test_pools_that_fill_through_others(part, whole, t0: float) -> None:
    """The pool at the end of a chain has h^4 where the first has h, so a first step that leaves
    it at 0 gives 0/0 again. The share is the same at every size, so its column for k is 0."""
    feed = "piecewise(k, time >= t0, 0)" if t0 else "k"
    chain = f"-> a0; {feed};" + "".join(f"-> a{i}; a{i - 1};" for i in range(1, 5))
    chain += "".join(f"a{i} -> ; a{i};" for i in range(5))
    top, all_of = ("+".join(f"a{i}" for i in which) for which in (part, whole))
    text = (
        f"k = 1; t0 = {t0}; species C = 0;"
        + "".join(f"species a{i} = 0;" for i in range(5))
        + f"{chain} T := {all_of}; -> C; piecewise(({top})/T, T > 0, 0);"
    )
    want = CHAINS[part, whole][1 if t0 else 0]
    got = _run(text, 5.0, ["k"], rtol=1e-9, atol=1e-14)
    assert _last(_run(text, 5.0, rtol=1e-9, atol=1e-14)) == pytest.approx(want, rel=1e-7)
    assert _last(got) == pytest.approx(want, rel=1e-7)
    assert abs(_columns(got)[0]) < 1e-7


@pytest.mark.parametrize("t0", [0.0, 1.25])
@pytest.mark.parametrize("v", [0.5, 1.5, 2.5, 2.9])
def test_pools_taken_up_by_their_share_of_the_total(v: float, t0: float) -> None:
    """Two substrates of one saturated enzyme. Each flow hangs on the share itself, so the first
    step's stages have to be found and not only read: taken as they come they go to and fro,
    further each time. A(t) = (ka/S)(S - v)(t - t0), with S = ka + kb."""
    ka, kb, total, long = 1.0, 2.0, 3.0, 5.0 - t0
    on = "piecewise({}, time >= t0, 0)" if t0 else "{}"
    text = (
        f"ka = 1; kb = 2; v = {v}; t0 = {t0}; species A = 0; B = 0; T := A + B;"
        f" -> A; {on.format('ka')}; -> B; {on.format('kb')};"
        " A -> ; piecewise(v*A/T, T > 0, 0); B -> ; piecewise(v*B/T, T > 0, 0);"
    )
    want = ka / total * (total - v) * long
    got = _run(text, 5.0, rtol=1e-9, atol=1e-12)
    assert _last(got, "A") == pytest.approx(want, rel=1e-7)
    params = ["ka", "kb", "v"] + (["t0"] if t0 else [])
    columns = [(kb / total**2 * (total - v) + ka / total) * long]
    columns += [(-ka / total**2 * (total - v) + ka / total) * long, -ka / total * long]
    columns += [-ka / total * (total - v)] if t0 else []
    try:
        got = _run(text, 5.0, params, rtol=1e-9, atol=1e-12)
    except SimulationError as e:  # the columns' stages may not be found so near a balance
        assert v > 2.6 and e.code == "solver.branch_not_finite", e
        return
    assert _last(got, "A") == pytest.approx(want, rel=1e-7)
    np.testing.assert_allclose(_columns(got, "A"), columns, rtol=1e-5)


# ── A rate that grows without end toward its onset ──────────────────────────


@pytest.mark.parametrize("on", [0.0, 1.1, 1.25])
@pytest.mark.parametrize("b", [0.4, 0.7, 1.5])
def test_absorption_by_a_weibull_function(b: float, on: float) -> None:
    """The usual law of drug release, whose rate is infinite at the dose for a shape below 1. What
    has been released by t is 1 - exp(-((t - on)/a)^b)."""
    u = "((time - on_)/a)"
    text = (
        f"on_ = {on}; a = 2; b = {b}; species C = 0;"
        f" -> C; piecewise((b/a)*{u}^(b - 1)*exp(-{u}^b), time > on_, 0);"
    )
    x = (10.0 - on) / 2.0
    left = math.exp(-(x**b))
    got = _run(text, 10.0, ["a", "b"])
    assert _last(_run(text, 10.0, rtol=1.03e-6)) == pytest.approx(1 - left, rel=1e-4)
    for result in (_run(text, 10.0), got):
        assert _last(result) == pytest.approx(1 - left, rel=1e-6)
    want = [-left * b * x**b / 2.0, left * x**b * math.log(x)]
    np.testing.assert_allclose(_columns(got), want, rtol=2e-4)
    if b < 1.0:  # d(rate)/d(on) has no finite integral
        _refused(text, 10.0, ["on_"])
    elif on > 0.0:
        by_onset = _columns(_run(text, 10.0, ["on_"]))
        np.testing.assert_allclose(by_onset, [-left * b * x ** (b - 1) / 2.0], rtol=1e-2)


# The law of x past its guard, and its integral over x from 0 to 1. None: it has none.
LAWS = {
    "log": ("ln(x)", -1.0),
    "one over the root": ("x^(-0.5)", 2.0),
    "a power near -1": ("x^(-0.9)", 10.0),
    "the root": ("x^0.5", 2 / 3),
    "a quotient": ("x^1.5/x", 2 / 3),
    "x log x": ("x*ln(x)", -0.25),
    "one over x": ("1/x", None),
    "a power past -1": ("x^(-1.1)", None),
}
PASSED = {
    "the start": ("piecewise({}, time > 0, 0)", "time", 1.0, ""),
    "a time": ("piecewise({}, time > c, 0)", "(time - c)", 1.5, ""),
    "an event": ("piecewise({}, g > 0.5, 0)", "(time - c)", 1.5, "g = 0; at (time >= c): g = 1;"),
    "a dose an event times": (
        "piecewise({}, time > at_, 0)",
        "(time - at_)",
        1.5,
        "at_ = 9; at (time >= c): at_ = time;",
    ),
    "a state": ("piecewise({}, X > 0, 0)", "X", 1.0, "species X = 0; -> X; 1;"),
}


@pytest.mark.parametrize("onset", PASSED)
@pytest.mark.parametrize("law", LAWS)
def test_a_rate_past_its_onset_is_right_or_refused(law: str, onset: str) -> None:
    text, integral = LAWS[law]
    guard, x, end, more = PASSED[onset]
    model = f"c = 0.5; {more} species C = 0; -> C; {guard.format(text.replace('x', x))};"
    if integral is None:
        assert "not finite at t = " in _refused(model, end)
        return
    for rtol in (1e-8, 1.03e-9):
        assert _last(_run(model, end, rtol=rtol)) == pytest.approx(integral, rel=2e-6)


def test_a_log_beside_a_large_rate_keeps_its_part() -> None:
    """Y' = 1e5 + 1e-7*log(X) past X = 0: the limit is not taken for 1e5, nor the run refused."""
    text = (
        "species X = 0; C = 0; -> X; 1; -> C; piecewise(1e5 + 1e-7*ln(X), X > 0, 0);"
        " species D = 0; -> D; piecewise(1e-7*ln(X), X > 0, 0);"
    )
    got = _run(text, 1.0, rtol=1e-9, atol=1e-16)
    assert _last(got) == pytest.approx(1e5, rel=1e-9)
    assert _last(got, "D") == pytest.approx(-1e-7, rel=1e-5)
