"""Closed forms for the suite's references (issue #1912).

Each function here returns a ``ClosedForm``: species and sensitivity columns at
any times, written by hand, with every indicator read through ``past()`` so a
sample at a crossing time has both of its limits. No bngsim here.

* ``window_decay``: a species decaying at a rate switched on at ``t_on`` and
  off at ``t_off`` (two time switches; the columns of both times jump).
* ``clock_exposure``: #1776's pulses on ``u = a*time() - b*Tobs``, where
  ``Tobs`` counts a clock ``0 -> T`` at ``k_clock``, so u runs at
  ``r = a - b*k_clock`` and the exposure is ``kx·H(r·t)/r``. Lifted from
  ``python/tests/test_clock_carried_crossing.py``'s ``_exact``, which gave the
  end point only, and extended to every time and to the columns of a, b and c.
* ``decay_bend``: a source ``kp*max(0, th - X)`` on a decaying X: a bend on
  the state, whose crossing time ``ln(X0/th)/kd`` is known.

Below those, one closed form per #1913 case, each its case's model written
out (an event as a jump of the species it resets), and two (``cube_switch``,
``counter_onset``) taken at 30 digits by mpmath where a double would not do.

Last, #1914's families: ``pulse_exposure`` (the pulse shapes on a condition
that reads ``time()``, a counter clock, or #1776's residual), ``level_step``,
and three on a decaying state (``state_step``, ``min_bend``, ``abs_bend``).
"""

from __future__ import annotations

import functools
import math

import numpy as np
from _reference import ClosedForm, Owed, Permitted, ReferenceUnavailable, past


def window_decay(
    src: str, dst: str, x0: float, k: str = "kx", on: str = "t_on", off: str = "t_off"
):
    """``src -> dst`` at ``k·(if(time()>on,1,0) - if(time()>off,1,0))``, from
    ``src = x0``, ``dst = 0``."""

    def fn(p, t, side):
        kv, t_on, t_off = p[k], p[on], p[off]
        a, b = past(t, t_on, side), past(t, t_off, side)
        span = np.where(a, np.minimum(t, t_off) - t_on, 0.0)
        X = x0 * np.exp(-kv * span)
        dE = {k: span, on: np.where(a, -kv, 0.0), off: np.where(b, kv, 0.0)}
        cols = {}
        for q, d in dE.items():
            cols[(src, q)] = -X * d
            cols[(dst, q)] = X * d
        return {src: X, dst: x0 - X}, cols

    return ClosedForm(fn, lambda p: (p[on], p[off]))


#: The pulse shapes on u - c, each as (density h, its integral H, the offsets
#: of u - c where a switch sits, the offset where h jumps or None).
def _h_step(v, on, w):
    return np.where(on, 1.0, 0.0)


def _H_step(v, on, w):
    return np.where(on, np.maximum(v, 0.0), 0.0)


def _h_triangle(v, on, w):
    return np.maximum(0.0, 1.0 - np.abs(v) / (w / 2)) / w


def _H_triangle(v, on, w):
    lo = ((v + w / 2) / w) ** 2
    hi = 0.25 + v / w - (v / w) ** 2
    return np.where(v <= -w / 2, 0.0, np.where(v <= 0, lo, np.where(v <= w / 2, hi, 0.5)))


def _h_sawtooth(v, on, w):
    return np.where(on & (v < w), (2.0 / w) * (1.0 - np.clip(v, 0.0, w) / w), 0.0)


def _H_sawtooth(v, on, w):
    vv = np.clip(v, 0.0, w)
    return np.where(on, 2 * vv / w - (vv / w) ** 2, 0.0)


SHAPES = {
    # name: (h, H, switch offsets in u - c, in units of w where given as a pair)
    "step": (_h_step, _H_step, lambda w: (0.0,)),
    "triangle": (_h_triangle, _H_triangle, lambda w: (-w / 2, 0.0, w / 2)),
    "sawtooth": (_h_sawtooth, _H_sawtooth, lambda w: (0.0, w)),
}


def clock_exposure(shape: str, x0: float = 10.0):
    """``X -> Y`` at ``kx·h(u)`` with ``u = a*time() - b*Tobs``, the clock
    ``0 -> T`` at ``k_clock`` from ``T = 0``, and ``X = x0``. The pulse must
    lie wholly ahead of the start (its first switch at ``u = c + offset > 0``;
    the integrals start from 0 there), the clock must carry u forward
    (``r = a - b*k_clock > 0``), and a triangle or sawtooth needs ``w > 0``."""
    h, H, offsets = SHAPES[shape]

    def fn(p, t, side):
        kx, kc, a, b, c = (p[q] for q in ("kx", "k_clock", "a", "b", "c"))
        w = p.get("w", 0.0)
        r = a - b * kc
        if shape != "step" and not w > 0:
            raise ValueError(f"a {shape} needs w > 0, not {w}")
        if r <= 0 or not c + min(offsets(w)) > 0:
            raise ValueError(
                f"clock_exposure needs r > 0 and the pulse ahead of t = 0, not r = {r}, "
                f"c = {c}, w = {w}"
            )
        on = past(t, c / r, side)
        v = r * t - c
        hv, Hv = h(v, on, w), H(v, on, w)
        E = kx * Hv / r
        dE_dr = -kx * Hv / r**2 + kx * hv * t / r
        dE = {
            "kx": Hv / r,
            "k_clock": dE_dr * -b,
            "a": dE_dr,
            "b": dE_dr * -kc,
            "c": -kx * hv / r,
        }
        X = x0 * np.exp(-E)
        cols = {}
        for q, d in dE.items():
            cols[("X()", q)] = -X * d
            cols[("Y()", q)] = X * d
            cols[("T()", q)] = t if q == "k_clock" else np.zeros_like(t)
        return {"T()": kc * t, "X()": X, "Y()": x0 - X}, cols

    def crossings(p):
        r = p["a"] - p["b"] * p["k_clock"]
        return tuple((p["c"] + o) / r for o in offsets(p.get("w", 0.0)))

    return ClosedForm(fn, crossings)


def decay_bend(x0: float = 10.0):
    """``X -> 0`` at ``kd``, and ``0 -> Y`` at ``kp*max(0, th - X)``, from
    ``X = x0 > th``: Y starts once X falls through ``th``, at
    ``t* = ln(x0/th)/kd``, with no jump (a bend)."""

    def fn(p, t, side):
        kd, kp, th = p["kd"], p["kp"], p["th"]
        ts = np.log(x0 / th) / kd
        on = past(t, ts, side)
        X = x0 * np.exp(-kd * t)
        Y = np.where(on, kp * (th * (t - ts) + (X - th) / kd), 0.0)
        cols = {
            ("X()", "kd"): -t * X,
            ("X()", "kp"): np.zeros_like(t),
            ("X()", "th"): np.zeros_like(t),
            ("Y()", "kp"): np.where(on, Y / kp, 0.0),
            ("Y()", "th"): np.where(on, kp * (t - ts), 0.0),
            ("Y()", "kd"): np.where(on, kp * (th * ts / kd - t * X / kd - (X - th) / kd**2), 0.0),
        }
        return {"X()": X, "Y()": Y}, cols

    return ClosedForm(fn, lambda p: (np.log(x0 / p["th"]) / p["kd"],))


# ── #1913's cases: one closed form per filed bug's model ────────────────────
#
# Each is the model of its case in ``_cases``, written out by hand. Events are
# written in as jumps of the species they reset, through ``past()``, so a
# sample at an event's time has both of its limits.


def _ind(t, t_star, side, ulps=None):
    """1 from ``t_star`` on (a trigger that holds at ``t_star`` itself), as a
    float array; the left limit at ``t_star`` is 0, the right 1."""
    kw = {} if ulps is None else {"ulps": ulps}
    return past(t, t_star, side, **kw).astype(float)


def event_touch_tie():
    """``X' = -k X`` from 1; E1 adds 1 at ``tau``, E2 doubles X at 2.5, where
    ``sin(2πt/10)`` touches 1. Off the tie, the closed form; at ``tau = 2.5`` the
    order decides X(6), which jumps by 0.70 as tau passes it, so dX/dtau has no
    value there and a refusal is owed (``owes``)."""
    T2 = 2.5

    def fn(p, t, side):
        k, tau = p["k"], p["tau"]
        e = np.exp(-k * t)
        a, b = _ind(t, tau, side), _ind(t, T2, side)
        boost = np.exp(-k * (t - tau))
        if tau < T2:  # E1 first: (e + boost) once past tau, doubled from 2.5
            X = (e + a * boost) * (1 + b)
            dtau = a * (1 + b) * k * boost
        else:  # E2 first: doubled from 2.5, then plus boost from tau
            X = e * (1 + b) + a * boost
            dtau = a * k * boost
        return {"X": X}, {("X", "tau"): dtau}

    def owes(p, sens):
        if sens and abs(p["tau"] - T2) <= 4 * np.spacing(T2):
            return Owed(
                "E1 at tau and E2 at 2.5 fire on one instant, and X(6) jumps by 0.70 as "
                "tau passes 2.5: dX/dtau has no value"
            )
        return None

    return ClosedForm(fn, lambda p: (p["tau"], T2), owes=owes)


def event_unlisted_value():
    """``Y' = 1`` while ``time - y*floor(time/y) < 0.05``, with ``y = 100`` until F
    sets it to ``x + 3 = 3`` at 1.5 (F's value is read at its trigger, t = 1,
    before F2 sets x at 1.2). So Y gains 0.05 in each window: [0, 0.05), then
    [3j, 3j + 0.05) from 3 on."""

    def windows(t1):
        out = [(0.0, 0.05)]
        j = 1
        while 3.0 * j < t1:
            out.append((3.0 * j, 3.0 * j + 0.05))
            j += 1
        return out

    def fn(p, t, side):
        Y = np.zeros_like(t, dtype=float)
        for lo, hi in windows(float(np.max(t)) if t.size else 0.0):
            Y += np.clip(t - lo, 0.0, hi - lo)
        return {"Y": Y}, {}

    def crossings(p):
        return (0.05, 1.0, 1.2, 1.5, *(x for w in windows(20.0)[1:] for x in w))

    return ClosedForm(fn, crossings)


def event_double_apart():
    """G adds 1 to g at ``time == 0.3``, H to h at ``time == 0.1*k``, E adds amt
    to D at ``time == 0.1*j``, and F sets amt from 1 to 2 at ``time >= 0.3``.
    Each trigger holds at its own double (0.1*3 is 0.30000000000000004, beside
    0.3), and they fire in time order, so F precedes E. The indicators are
    exact (``ulps=0``): a sample on 0.3 has G fired and H not yet."""

    def fn(p, t, side):
        th, te = 0.1 * p["k"], 0.1 * p["j"]
        amt = 2.0 if te >= 0.3 else 1.0
        return {
            "g": _ind(t, 0.3, side, ulps=0),
            "h": _ind(t, th, side, ulps=0),
            "D": amt * _ind(t, te, side, ulps=0),
        }, {}

    return ClosedForm(fn, lambda p: (0.3, 0.1 * p["k"], 0.1 * p["j"]))


def event_row_short(t_event: float = 2.95e-11):
    """#765's model: ``X' = -k X`` from 1, and an event sets Y = 1 at
    ``time >= t_event``."""

    def fn(p, t, side):
        k = p["k"]
        X = np.exp(-k * t)
        Y = _ind(t, t_event, side)
        return {"X": X, "Y": Y}, {("X", "k"): -t * X, ("Y", "k"): np.zeros_like(t)}

    return ClosedForm(fn, lambda p: (t_event,))


def event_trigger_step():
    """``B' = C' = 1`` from 0; the event resets B to 0 when
    ``C + piecewise(0, time < T0 + 1, 5) >= T0 + 1``, which first holds at
    ``t* = T0 + 1`` (C reaches it there, and the step lifts the left side by 5
    at the same instant). So B = t - t* past t*, and dB/dT0 = -1 there."""

    def fn(p, t, side):
        ts = p["T0"] + 1.0
        on = _ind(t, ts, side)
        return {"B": t - on * ts, "C": t}, {("B", "T0"): -on, ("C", "T0"): np.zeros_like(t)}

    return ClosedForm(fn, lambda p: (p["T0"] + 1.0,))


def table_pulse(height: float = 5.0, t_on: float = 10.0, t_off: float = 12.0):
    """``A' = F``, a step table that is ``height`` on [t_on, t_off) and 0
    elsewhere."""

    def fn(p, t, side):
        return {"A()": height * np.clip(t - t_on, 0.0, t_off - t_on)}, {}

    return ClosedForm(fn, lambda p: (t_on, t_off))


def periodic_window(thr: float = 0.99, omega: float = 10.0):
    """``X' = c·[sin(ω t) > thr] - kd X`` from 0. The window's edges are fixed
    numbers, (asin(thr) + 2πm)/ω and (π - asin(thr) + 2πm)/ω, so every column
    exists: no parameter moves a crossing."""
    a0 = math.asin(thr)

    def edges(t1):
        out, m = [], 0
        while True:
            lo = (a0 + 2 * math.pi * m) / omega
            if lo >= t1:
                return out
            out.append((lo, (math.pi - a0 + 2 * math.pi * m) / omega))
            m += 1

    def fn(p, t, side):
        c, kd = p["c"], p["kd"]
        X = np.zeros_like(t, dtype=float)
        dkd = np.zeros_like(t, dtype=float)

        def G(u):
            return u * np.exp(-kd * u) / kd + np.exp(-kd * u) / kd**2

        for lo, hi in edges(float(np.max(t)) if t.size else 0.0):
            inside = t > lo
            b = np.minimum(hi, t)
            X += np.where(inside, c * (np.exp(-kd * (t - b)) - np.exp(-kd * (t - lo))) / kd, 0.0)
            dkd += np.where(inside, c * (G(t - lo) - G(t - b)), 0.0)
        return {"X()": X}, {("X()", "c"): X / c, ("X()", "kd"): dkd}

    return ClosedForm(fn, lambda p: tuple(x for e in edges(10.0) for x in e))


def gaussian_pulse():
    """``X' = kx/(s√π)·exp(-((t - c)/s)²)`` from 0: a pulse of area kx, so
    ``X = kx/2·(erf((t - c)/s) + erf(c/s))``. It has no switch, and no crossing."""
    erf = np.vectorize(math.erf)

    def fn(p, t, side):
        kx, c, s = p["kx"], p["c"], p["s"]
        return {"X()": kx / 2 * (erf((t - c) / s) + math.erf(c / s))}, {}

    return ClosedForm(fn, lambda p: ())


def table_step_switch_time():
    """``X' = a``; Y is made at ``k X`` from ``tau`` on, and W at ``q X tf``, where
    the step table tf is 0 before 3 and 1 from 3. W does not read tau, so its
    column is 0 everywhere, also with tau on the table's breakpoint."""

    def fn(p, t, side):
        a, k, q, tau = p["a"], p["k"], p["q"], p["tau"]
        y_on, w_on = _ind(t, tau, side), _ind(t, 3.0, side)
        X = a * t
        Y = y_on * k * a * (t**2 - tau**2) / 2
        W = w_on * q * a * (t**2 - 9.0) / 2
        zero = np.zeros_like(t)
        return {"X()": X, "Y()": Y, "W()": W}, {
            ("X()", "tau"): zero,
            ("Y()", "tau"): -y_on * k * a * tau,
            ("W()", "tau"): zero,
        }

    return ClosedForm(fn, lambda p: (p["tau"], 3.0))


def table_kink_switch_time():
    """``Y' = r·gate·g``, with gate 0.25 before ``tau`` and 1 from it, and the step
    table g 0.5 before 3 and 1 from 3. Past tau, dY/dtau = -0.75·r·g(tau): -0.375
    for tau < 3 and -0.75 for tau > 3. At tau = 3 the two sides differ, and the
    value here is the one for tau increasing (the contract's D20)."""

    def G(x):  # the integral of g from 0
        return 0.5 * np.minimum(x, 3.0) + np.maximum(x - 3.0, 0.0)

    def fn(p, t, side):
        r, tau = p["r"], p["tau"]
        on = _ind(t, tau, side)
        Y = r * (0.25 * G(np.minimum(t, tau)) + on * (G(t) - G(np.minimum(t, tau))))
        g_tau = 1.0 if tau >= 3.0 else 0.5
        return {"Y()": Y}, {("Y()", "tau"): -0.75 * r * g_tau * on}

    def permits(p, sens):
        if sens and p["tau"] == 3.0:
            return Permitted(
                "tau sits on the table's breakpoint, where dY/dtau is -0.375 from below "
                "and -0.75 from above",
                TIE_REFUSAL,
                one_sided=True,
            )
        return None

    return ClosedForm(fn, lambda p: (p["tau"], 3.0), permits=permits)


def parked_zero_window(a0: float = 10.0):
    """``A' = -a A`` from a0; B is made at ``kp·max(0, q - A)``, so it sits at
    exactly 0 until ``t* = ln(a0/q)/a``; Y is made at kb while B is 0. So
    ``Y = kb·min(t, t*)``, and the exit time's columns reach Y through t*."""

    def fn(p, t, side):
        a, q, kb, kp = p["a"], p["q"], p["kb"], p["kp"]
        ts = math.log(a0 / q) / a
        on = past(t, ts, side)
        A = a0 * np.exp(-a * t)
        B = np.where(on, kp * (q * (t - ts) + (A - q) / a), 0.0)
        Y = kb * np.minimum(t, ts)
        dts_da, dts_dq = -math.log(a0 / q) / a**2, -1.0 / (q * a)
        zero = np.zeros_like(t)
        return {"A()": A, "B()": B, "Y()": Y}, {
            ("A()", "a"): -t * A,
            ("A()", "q"): zero,
            ("A()", "kb"): zero,
            ("B()", "a"): np.where(on, kp * (q * ts / a - t * A / a - (A - q) / a**2), 0.0),
            ("B()", "q"): np.where(on, kp * (t - ts), 0.0),
            ("B()", "kb"): zero,
            ("Y()", "a"): np.where(on, kb * dts_da, 0.0),
            ("Y()", "q"): np.where(on, kb * dts_dq, 0.0),
            ("Y()", "kb"): np.minimum(t, ts),
        }

    return ClosedForm(fn, lambda p: (math.log(a0 / p["q"]) / p["a"],))


def cube_switch():
    """``A = 1 + eps·t``; Y is made at kb once ``A³ > c``, at
    ``t* = (c^(1/3) - 1)/eps``. The cube root is taken at 30 digits. In doubles
    its rounding would move t* by up to 2e-8 at eps = 1e-8: inside the case's
    k_state allowance, but the reference need not spend any of it."""
    import mpmath

    def t_star(p):
        with mpmath.workdps(30):
            return float((mpmath.cbrt(mpmath.mpf(p["c"])) - 1) / mpmath.mpf(p["eps"]))

    def fn(p, t, side):
        ts = t_star(p)
        return {
            "A()": 1.0 + p["eps"] * t,
            "Y()": np.where(past(t, ts, side), p["kb"] * (t - ts), 0.0),
        }, {}

    return ClosedForm(fn, lambda p: (t_star(p),))


def late_switch():
    """A counter ``C' = rc`` from c0, and ``X' = k(1 - X)`` once ``C >= sigma``, at
    ``t* = (sigma - c0)/rc``."""

    def fn(p, t, side):
        c0, sigma, k, rc = p["c0"], p["sigma"], p["k"], p["rc"]
        ts = (sigma - c0) / rc
        on = past(t, ts, side)
        e = np.exp(-k * np.where(on, t - ts, 0.0))
        return {"C()": c0 + rc * t, "X()": np.where(on, 1.0 - e, 0.0)}, {
            ("C()", "sigma"): np.zeros_like(t),
            ("X()", "sigma"): np.where(on, -k * e / rc, 0.0),
        }

    return ClosedForm(fn, lambda p: ((p["sigma"] - p["c0"]) / p["rc"],))


def counter_onset():
    """``Tc' = 1`` from 0 (so Tc = t); ``X' = k0 + P - kdeg X`` from 0, where the
    pulse ``P = k1 s^(a-1)(1 - s)``, ``s = (Tc - on)/D``, runs while
    ``on <= Tc <= on + D``. The pulse's integral is taken by mpmath's quadrature
    at 30 digits (s^(a-1) defeats a Taylor method at the onset). Moving ``on``
    moves the whole pulse, so ``dX/don = kdeg·X_pulse - P(t)``: the pulse's part
    of X grows with kdeg for each unit it starts later, less the rate it adds at
    the moving front."""
    import mpmath

    def pulse_part(p, t):
        a, D, k1, kdeg, on = (mpmath.mpf(p[q]) for q in ("a", "D", "k1", "kdeg", "on"))
        tt = mpmath.mpf(float(t))
        if tt <= on:
            return mpmath.mpf(0)
        sig = min((tt - on) / D, mpmath.mpf(1))
        f = lambda s: mpmath.exp(-kdeg * (tt - on - D * s)) * k1 * s ** (a - 1) * (1 - s) * D  # noqa: E731
        return mpmath.quad(f, [0, sig])

    def fn(p, t, side):
        k0, kdeg, a, D, k1, on = (p[q] for q in ("k0", "kdeg", "a", "D", "k1", "on"))
        with mpmath.workdps(30):
            xp = np.array([float(pulse_part(p, ti)) for ti in np.ravel(t)]).reshape(np.shape(t))
        s = (t - on) / D
        inside = (t > on) & (t < on + D)
        P = np.where(inside, k1 * np.clip(s, 0.0, 1.0) ** (a - 1) * (1 - s), 0.0)
        X = k0 * (1 - np.exp(-kdeg * t)) / kdeg + xp
        return {"Tc": t, "X": X}, {("Tc", "on"): np.zeros_like(t), ("X", "on"): kdeg * xp - P}

    return ClosedForm(fn, lambda p: (p["on"], p["on"] + p["D"]))


def slow_threshold():
    """A rises at r from a0 while A < 5, reaching it at ``t* = (5 - a0)/r``; past
    5, ``A' = kf - kf/6·A`` relaxes it to 6. Y sits at its rest value 0.01 while
    A < 5 and decays at ky past t*."""

    def fn(p, t, side):
        r, kf, ky, a0 = p["r"], p["kf"], p["ky"], p["a0"]
        ts = (5.0 - a0) / r
        on = past(t, ts, side)
        dt = np.where(on, t - ts, 0.0)
        A = np.where(on, 6.0 - np.exp(-kf / 6 * dt), a0 + r * t)
        Y = np.where(on, 0.01 * np.exp(-ky * dt), 0.01)
        return {"A()": A, "Y()": Y}, {}

    return ClosedForm(fn, lambda p: ((5.0 - p["a0"]) / p["r"],))


# ── #1914: the families, each swept ─────────────────────────────────────────
#
# Every pulse, step and sawtooth case reads one condition variable that is
# linear in t: u = a*t - b*T, with a clock T = T0 + k_clock*t. So u runs at
# r = a - b*k_clock from u(0) = -b*T0, and u - c reaches an offset o at
# t = (c + b*T0 + o)/r, a formula. What the condition reads fixes a and b. A
# case that reads time() keeps the clock as a witness: T's exact value says
# which time the state the run reports belongs to.
#
# The pulse a shape h makes on X -> Y is an exposure E = kx*(H(v) - H(v0))/r
# over v = u - c, from v0 = -c - b*T0 at t = 0, with H the integral of h. Every
# shape with a width w is a scale family in it, h(v) = phi(v/w)/w, so
# dH/dw = -(v/w)*h(v). Each column is the chain rule through v, v0 and r.

#: What a condition reads: (a, b), or None where the case's parameters a and b
#: give them (#1776's residual a*time() - b*Tobs).
LINES = {"time": (1.0, 0.0), "clock": (0.0, -1.0), "coupled": None}


class _Line:
    """u = a*t - b*(T0 + k_clock*t) at a row's values, and the derivatives of
    v = u - c, v0 = v(0) and r along it, by parameter."""

    def __init__(self, p: dict, reads: str):
        fixed = LINES[reads]
        self.reads = reads
        self.a, self.b = fixed if fixed is not None else (p["a"], p["b"])
        self.kc, self.T0, self.c = p.get("k_clock", 0.0), p.get("T0", 0.0), p["c"]
        self.r = self.a - self.b * self.kc
        # The parameters the line moves with: a and b only where they are
        # the case's; k_clock and T0 where the model has a clock.
        self.params = ["c"] + [q for q in ("k_clock", "T0") if q in p]
        if fixed is None:
            self.params += ["a", "b"]

    def at(self, o: float) -> float:
        """The time u - c reaches o."""
        return (self.c + self.b * self.T0 + o) / self.r

    def v(self, t):
        return self.r * t - (self.c + self.b * self.T0)

    @property
    def v0(self) -> float:
        return -(self.c + self.b * self.T0)

    def dv(self, q: str, t):
        zero = np.zeros_like(t)
        return {
            "c": zero - 1.0,
            "k_clock": -self.b * t,
            "T0": zero - self.b,
            "a": t,
            "b": -(self.T0 + self.kc * t),
        }[q]

    def dv0(self, q: str) -> float:
        return {"c": -1.0, "k_clock": 0.0, "T0": -self.b, "a": 0.0, "b": -self.T0}[q]

    def dr(self, q: str) -> float:
        return {"c": 0.0, "k_clock": -self.b, "T0": 0.0, "a": 1.0, "b": -self.kc}[q]


def _p_window(v, at, w):
    return np.where(at(0.0) & ~at(w), 1.0 / w, 0.0)


def _P_window(v, at, w):
    return np.clip(v, 0.0, w) / w


def _p_gauss(v, at, w):
    s = w / 4
    return np.exp(-((v / s) ** 2)) / (2 * s * math.sqrt(math.pi))


_erf = np.vectorize(math.erf, otypes=[float])


def _P_gauss(v, at, w):
    return (1.0 + _erf(np.asarray(v, dtype=float) / (w / 4))) / 4


#: Each shape over v = u - c: (h, H, the offsets of v where a switch sits, the
#: offset of its middle, whether it has a width). ``at(o)`` is the indicator
#: that the crossing at offset o is past, read through ``past()`` so a sample
#: on it has both limits. The step, triangle and sawtooth are #1776's
#: (``SHAPES``); the window is a rectangle of area 1 on [0, w), and the
#: Gaussian has the triangle's area, 1/2, and s = w/4: the corner-free control.
PULSES = {
    "step": (
        lambda v, at, w: np.where(at(0.0), 1.0, 0.0),
        lambda v, at, w: np.where(at(0.0), np.maximum(v, 0.0), 0.0),
        lambda w: (0.0,),
        None,
        False,
    ),
    "window": (_p_window, _P_window, lambda w: (0.0, w), lambda w: w / 2, True),
    "triangle": (
        lambda v, at, w: _h_triangle(v, None, w),
        lambda v, at, w: _H_triangle(v, None, w),
        lambda w: (-w / 2, 0.0, w / 2),
        lambda w: 0.0,
        True,
    ),
    "sawtooth": (
        lambda v, at, w: _h_sawtooth(v, at(0.0), w),
        lambda v, at, w: _H_sawtooth(v, at(0.0), w),
        lambda w: (0.0, w),
        lambda w: w / 2,
        True,
    ),
    "gauss": (_p_gauss, _P_gauss, lambda w: (), lambda w: 0.0, True),
}


def _unit_exposure(p: dict, t, side: str, shape: str, reads: str):
    """``U = (H(v) - H(v0))/r`` and its derivatives by every parameter it
    moves with (the line's, and w), so that a pulse of height kx is ``kx*U``."""
    h, H, offsets, _, has_w = PULSES[shape]
    L = _Line(p, reads)
    w = float(p.get("w", 0.0))
    if has_w and not w > 0:
        raise ValueError(f"a {shape} needs w > 0, not {w}")
    if not L.r > 0:
        raise ValueError(f"the condition must move forward: r = {L.r}")
    offs = offsets(w)
    if offs and not L.v0 < min(offs):
        raise ValueError(
            f"the {shape} must lie wholly ahead of t = 0: it starts at v = {min(offs)}, "
            f"and v(0) = {L.v0}"
        )

    def at(o):
        return past(t, L.at(o), side)

    def never(o):
        return np.zeros(np.shape(L.v0), dtype=bool)

    v, v0 = L.v(t), np.asarray(L.v0)
    hv, h0 = h(v, at, w), h(v0, never, w)
    U = (H(v, at, w) - H(v0, never, w)) / L.r
    dU = {q: (hv * L.dv(q, t) - h0 * L.dv0(q)) / L.r - U / L.r * L.dr(q) for q in L.params}
    if has_w:
        dU["w"] = (-(v / w) * hv + (v0 / w) * h0) / L.r
    return L, U, dU


def _xy(p, t, L, E, dE, x0):
    """X -> Y at exposure E, and the witness clock T where the model has one."""
    X = x0 * np.exp(-E)
    species = {"X()": X, "Y()": x0 - X}
    cols = {}
    for q, d in dE.items():
        cols[("X()", q)] = -X * d
        cols[("Y()", q)] = X * d
    if "k_clock" in p:
        species["T()"] = L.T0 + L.kc * t
        for q in dE:
            cols[("T()", q)] = t if q == "k_clock" else np.ones_like(t) if q == "T0" else 0 * t
    return species, cols


def pulse_exposure(shape: str, reads: str, x0: float = 10.0):
    """``X -> Y`` at ``kx*h(u - c)`` for one of ``PULSES``, on a condition that
    reads ``time()``, the clock ``Tobs`` (from ``T0`` at ``k_clock``), or
    #1776's ``a*time() - b*Tobs``, from ``X = x0``. A shape of compact support
    must lie wholly ahead of t = 0; the Gaussian's tail before 0 is taken off.
    Agrees with ``clock_exposure`` where both apply (a frame test holds them
    together), and names the stretch around each pulse's middle for
    ``window_peak``, which a Gaussian narrower than its uniform scan needs."""
    _, _, offsets, centre, has_w = PULSES[shape]

    def fn(p, t, side):
        L, U, dU = _unit_exposure(p, t, side, shape, reads)
        kx = p["kx"]
        dE = {"kx": U, **{q: kx * d for q, d in dU.items()}}
        return _xy(p, t, L, kx * U, dE, x0)

    def crossings(p):
        L = _Line(p, reads)
        return tuple(L.at(o) for o in offsets(p.get("w", 0.0)))

    def peaks(p):
        L, w = _Line(p, reads), p.get("w", 0.0)
        return ((L.at(centre(w) - 2 * w), L.at(centre(w) + 2 * w)),)

    return ClosedForm(fn, crossings, peaks_fn=peaks if has_w else None)


def level_step(reads: str, x0: float = 10.0):
    """``X -> Y`` at ``if(u > c, k1, k0)``: a rate that steps from k0 to k1
    (up or down) as the condition crosses c. E = k0*t + (k1 - k0)*U, with U
    the unit step's exposure."""

    def fn(p, t, side):
        L, U, dU = _unit_exposure(p, t, side, "step", reads)
        k0, k1 = p["k0"], p["k1"]
        dE = {"k0": t - U, "k1": U, **{q: (k1 - k0) * d for q, d in dU.items()}}
        return _xy(p, t, L, k0 * t + (k1 - k0) * U, dE, x0)

    return ClosedForm(fn, lambda p: (_Line(p, reads).at(0.0),))


def state_step(x0: float = 10.0):
    """``X -> Y`` at ``if(X > th, k1, k2)``: X switches its own decay rate as
    it falls through th, at ``t* = ln(x0/th)/k1``. Past t*,
    ``X = th*exp(-k2(t - t*))``, so its k1 column jumps there by the saltation
    term, ``-th*t*(k2/k1 - 1)``, unless k1 = k2."""

    def fn(p, t, side):
        k1, k2, th = p["k1"], p["k2"], p["th"]
        ts = math.log(x0 / th) / k1
        on = past(t, ts, side)
        X = np.where(on, th * np.exp(-k2 * (t - ts)), x0 * np.exp(-k1 * t))
        dX = {
            "k1": np.where(on, -X * k2 * ts / k1, -t * X),
            "k2": np.where(on, -(t - ts) * X, 0.0),
            "th": np.where(on, X / th * (1 - k2 / k1), 0.0),
        }
        cols = {}
        for q, d in dX.items():
            cols[("X()", q)] = d
            cols[("Y()", q)] = -d
        return {"X()": X, "Y()": x0 - X}, cols

    return ClosedForm(fn, lambda p: (math.log(x0 / p["th"]) / p["k1"],))


def min_bend(x0: float = 10.0):
    """``X -> 0`` at kd, and ``0 -> Y`` at ``min(vmax, k*X)``: Y is made at
    vmax until k*X falls through it at ``t* = ln(k*x0/vmax)/kd``, then at k*X.
    Where k*x0 <= vmax there is no crossing, and Y is made at k*X throughout.
    The rate has a corner at t*, not a jump, so every column is continuous."""

    def t_star(p):
        k, kd, vmax = p["k"], p["kd"], p["vmax"]
        return math.log(k * x0 / vmax) / kd if k * x0 > vmax else None

    def fn(p, t, side):
        k, kd, vmax = p["k"], p["kd"], p["vmax"]
        X = x0 * np.exp(-kd * t)
        ts = t_star(p)
        zero = np.zeros_like(t)
        if ts is None:  # k*X stays below vmax: Y' = k*X throughout
            Y = k * (x0 - X) / kd
            dY = {
                "vmax": zero,
                "k": Y / k,
                "kd": k * (X * (t / kd + 1 / kd**2) - x0 / kd**2),
            }
        else:
            on = past(t, ts, side)
            Y = np.where(on, vmax * ts + (vmax - k * X) / kd, vmax * t)
            dY = {
                "vmax": np.where(on, ts, t),
                "k": np.where(on, (vmax / k - X) / kd, 0.0),
                "kd": np.where(
                    on, k * X * (t / kd + 1 / kd**2) - vmax * (ts / kd + 1 / kd**2), 0.0
                ),
            }
        cols = {("Y()", q): d for q, d in dY.items()}
        cols.update({("X()", "kd"): -t * X, ("X()", "k"): zero, ("X()", "vmax"): zero})
        return {"X()": X, "Y()": Y}, cols

    return ClosedForm(fn, lambda p: () if t_star(p) is None else (t_star(p),))


def abs_bend(x0: float = 10.0):
    """``X -> 0`` at kd, and ``0 -> Y`` at ``kx*abs(X - th)``, from ``X = x0 > th``:
    the rate falls to 0 as X passes th at ``t* = ln(x0/th)/kd`` and rises again,
    a corner of abs. So ``Y = kx*((x0 - X)/kd - th*t)`` before t* and
    ``kx*((x0 - 2*th + X)/kd + th*(t - 2*t*))`` after it."""

    def fn(p, t, side):
        kx, th, kd = p["kx"], p["th"], p["kd"]
        ts = math.log(x0 / th) / kd
        on = past(t, ts, side)
        X = x0 * np.exp(-kd * t)
        inner = np.where(on, (x0 - 2 * th + X) / kd + th * (t - 2 * ts), (x0 - X) / kd - th * t)
        dY = {
            "kx": inner,
            "th": kx * np.where(on, t - 2 * ts, -t),
            "kd": kx
            * np.where(
                on,
                -(x0 - 2 * th + X) / kd**2 - t * X / kd + 2 * th * ts / kd,
                -(x0 - X) / kd**2 + t * X / kd,
            ),
        }
        zero = np.zeros_like(t)
        cols = {("Y()", q): d for q, d in dY.items()}
        cols.update({("X()", "kd"): -t * X, ("X()", "kx"): zero, ("X()", "th"): zero})
        return {"X()": X, "Y()": kx * inner}, cols

    return ClosedForm(fn, lambda p: (math.log(x0 / p["th"]) / p["kd"],))


# ── #1915: coincident surfaces and events that set or move the state ────────
#
# An indicator on time alone is exact (``past(..., ulps=0)``): instants a double
# apart (#1627) are two instants, so a sample on one is not taken to be on the
# other. An indicator on the state reads ``past()``'s default blur, since the
# run locates such a crossing only to its own accuracy.
# Each model keeps the witness clock T = k_clock*t (kc in the Antimony ones).

#: Two instants this many ulps apart or fewer are an ulp from a tie: where the
#: tie's columns have no value, a run may decline the columns there too
#: (``Permitted``); whether such instants are kept apart is #1916's to say.
NEAR_TIE_ULPS = 4
#: The refusal a run may give an ulp from such a tie: bngsim's refusal of the
#: parameters whose columns two switches on one instant leave without a value,
#: and no other (#2004's refusal, of columns that do have one, is not excused).
TIE_REFUSAL = "SensitivityRefusedForParametersError"


def _exact(t, t_star, side):
    return past(t, t_star, side, ulps=0)


def _near_tie(u: float, v: float) -> bool:
    return 0 < abs(u - v) <= NEAR_TIE_ULPS * np.spacing(max(abs(u), abs(v)))


def _xy_witness(p, t, E, dE, x0, kc="k_clock", x="X()", y="Y()", T="T()"):
    """X -> Y at exposure E, beside the witness clock T = kc*t."""
    X = x0 * np.exp(-E)
    species = {x: X, y: x0 - X, T: p[kc] * t}
    cols = {}
    for q, d in dE.items():
        cols[(x, q)] = -X * d
        cols[(y, q)] = X * d
        cols[(T, q)] = np.zeros_like(t)
    return species, cols


def coincident_time(interacting: bool, x0: float = 10.0):
    """``X -> Y`` at ``k0 + d1*[t>c1] + d2*[t>c2]`` (additive), or at
    ``k0 + d1*[t>c1 && t>c2]`` (interacting). At c1 = c2 the additive law's
    columns exist: each switch adds its own term, so the order of the two does
    not matter. The interacting law's are one-sided: dX/dc1 is 0 from below and
    X*d1 from above. The value here is the one from above, for c1 increasing
    (the contract's D20). A run may decline the c columns there, as the previous
    engine does, and an ulp from it."""

    def fn(p, t, side):
        k0, d1, c1, c2 = p["k0"], p["d1"], p["c1"], p["c2"]
        i1, i2 = _exact(t, c1, side), _exact(t, c2, side)
        if interacting:
            m = max(c1, c2)
            on = i1 & i2
            E = k0 * t + d1 * np.where(on, t - m, 0.0)
            dE = {
                "k0": t,
                "d1": np.where(on, t - m, 0.0),
                "c1": np.where(on & (c1 >= c2), -d1, 0.0),
                "c2": np.where(on & (c2 >= c1), -d1, 0.0),
            }
        else:
            d2 = p["d2"]
            E = k0 * t + d1 * np.where(i1, t - c1, 0.0) + d2 * np.where(i2, t - c2, 0.0)
            dE = {
                "k0": t,
                "d1": np.where(i1, t - c1, 0.0),
                "d2": np.where(i2, t - c2, 0.0),
                "c1": np.where(i1, -d1, 0.0),
                "c2": np.where(i2, -d2, 0.0),
            }
        return _xy_witness(p, t, E, dE, x0)

    def permits(p, sens):
        c1, c2 = p["c1"], p["c2"]
        if not (interacting and p["d1"] != 0 and {"c1", "c2"} & set(sens)):
            return None
        if c1 == c2:
            return Permitted(
                "both switches turn the one term on at the same instant: dX/dc1 is 0 from "
                "below and X*d1 from above",
                TIE_REFUSAL,
                one_sided=True,
            )
        if _near_tie(c1, c2):
            return Permitted("an ulp from a tie at which the c columns are one-sided", TIE_REFUSAL)
        return None

    return ClosedForm(fn, lambda p: (p["c1"], p["c2"]), permits=permits)


def coincident_state(x0: float = 10.0):
    """``X -> Y`` at ``k0 + d1*[X>th1] + d2*[X>th2]`` from ``X = x0`` above both:
    X falls through the higher threshold first, at ``t_hi = ln(x0/hi)/kA``,
    then through the lower at ``t_lo = t_hi + ln(hi/lo)/kB``, where kA is the
    rate above both, kB between and kC = k0 below. At th1 = th2 the run goes
    from kA to kC at once, and the th columns have no value there (from either
    side the crossing time moves with the rate between, which differs), so a
    run owes their refusal; the rate columns exist.

    Unlike the time switches, a state switch's crossing is located only to the
    run's own accuracy, about rtol*X/|X'|, far wider than a double: two crossings
    within ``AT_CROSSING_ULPS`` of a row are one instant on it, so its limits
    there are before both and after both."""

    def parts(p):
        k0, d1, d2, th1, th2 = (p[q] for q in ("k0", "d1", "d2", "th1", "th2"))
        if not x0 > max(th1, th2):
            raise ValueError(f"x0 = {x0} must lie above both thresholds")
        first1 = th1 >= th2  # th1 is crossed first (or with th2)
        hi, lo = (th1, th2) if first1 else (th2, th1)
        kA, kC = k0 + d1 + d2, k0
        kB = k0 + (d2 if first1 else d1)  # above the lower threshold only
        t_hi = math.log(x0 / hi) / kA
        t_lo = t_hi + math.log(hi / lo) / kB
        # d/dq of (ln hi, ln lo, kA, kB, kC), by parameter.
        dhi = {"th1": 1 / hi if first1 else 0.0, "th2": 0.0 if first1 else 1 / hi}
        dlo = {"th1": 0.0 if first1 else 1 / lo, "th2": 1 / lo if first1 else 0.0}
        dkA = {"k0": 1.0, "d1": 1.0, "d2": 1.0}
        dkB = {"k0": 1.0, "d2" if first1 else "d1": 1.0}
        dkC = {"k0": 1.0}
        return hi, lo, kA, kB, kC, t_hi, t_lo, dhi, dlo, dkA, dkB, dkC

    def fn(p, t, side):
        hi, lo, kA, kB, kC, t_hi, t_lo, dhi, dlo, dkA, dkB, dkC = parts(p)
        a, b = past(t, t_hi, side), past(t, t_lo, side)
        X = np.where(
            b,
            lo * np.exp(-kC * (t - t_lo)),
            np.where(a, hi * np.exp(-kB * (t - t_hi)), x0 * np.exp(-kA * t)),
        )
        dE = {}
        for q in ("k0", "d1", "d2", "th1", "th2"):
            g_hi, g_lo = dhi.get(q, 0.0), dlo.get(q, 0.0)
            a_, b_, c_ = dkA.get(q, 0.0), dkB.get(q, 0.0), dkC.get(q, 0.0)
            dt_hi = -g_hi / kA - t_hi * a_ / kA
            dt_lo = dt_hi + ((g_hi - g_lo) * kB - math.log(hi / lo) * b_) / kB**2
            dlnX = np.where(
                b,
                g_lo - c_ * (t - t_lo) + kC * dt_lo,
                np.where(a, g_hi - b_ * (t - t_hi) + kB * dt_hi, -a_ * t),
            )
            dE[q] = -dlnX  # X = x0*exp(-E)
        return _xy_witness(p, t, -np.log(X / x0), dE, x0)

    def owes(p, sens):
        if p["d1"] != 0 and p["d2"] != 0 and p["th1"] == p["th2"] and {"th1", "th2"} & set(sens):
            return Owed(
                "both thresholds are crossed at one instant: from either side the crossing "
                "time moves with the rate between them, which differs, so dX/dth has no value"
            )
        return None

    def permits(p, sens):
        if (
            p["d1"] != 0
            and p["d2"] != 0
            and _near_tie(p["th1"], p["th2"])
            and {"th1", "th2"} & set(sens)
        ):
            return Permitted(
                "an ulp from a tie at which the th columns have no value", TIE_REFUSAL
            )
        return None

    def crossings(p):
        return parts(p)[5:7]

    return ClosedForm(fn, crossings, owes=owes, permits=permits)


def switch_event(x0: float = 10.0):
    """``X' = -piecewise(k1, time > c, k0)*X`` from x0, and an event at
    ``time >= te`` that sets ``X = a*X + d`` (a = 1 adds d, a = 0 sets X to d).
    With R(t) = k0*min(t, c) + k1*(t - c)+, X = x0*exp(-R(t)) before te and
    ``a*x0*exp(-R(t)) + d*exp(-(R(t) - R(te)))`` after it. At te = c, dX/dte
    is d*e^(..)*k0 from below and *k1 from above, so the c and te columns have
    no value: a run owes their refusal, and may decline them an ulp from it."""

    def fn(p, t, side):
        k0, k1, c, te, a, d = (p[q] for q in ("k0", "k1", "c", "te", "a", "d"))
        ic, ie = _exact(t, c, side), _exact(t, te, side)
        R = k0 * np.minimum(t, c) + k1 * np.where(ic, t - c, 0.0)
        dR = {
            "k0": np.minimum(t, c),
            "k1": np.where(ic, t - c, 0.0),
            "c": np.where(ic, k0 - k1, 0.0),
        }
        Re = k0 * min(te, c) + k1 * max(te - c, 0.0)
        dRe = {"k0": min(te, c), "k1": max(te - c, 0.0), "c": (k0 - k1) if te > c else 0.0}
        dRe["te"] = k1 if te >= c else k0
        A = a * x0 * np.exp(-R)
        B = d * np.exp(-(R - Re))
        X = np.where(ie, A + B, x0 * np.exp(-R))
        cols = {}
        for q in ("k0", "k1", "c", "te", "a", "d"):
            r_t = dR.get(q, 0.0)
            before = -X * r_t
            after = -(A + B) * r_t + B * dRe.get(q, 0.0)
            if q == "a":
                after = after + x0 * np.exp(-R)
            if q == "d":
                after = after + np.exp(-(R - Re))
            cols[("X", q)] = np.broadcast_to(np.where(ie, after, before), t.shape) * 1.0
            cols[("T", q)] = np.zeros_like(t)
        return {"X": X, "T": p["kc"] * t}, cols

    def owes(p, sens):
        if p["d"] != 0 and p["k0"] != p["k1"] and p["c"] == p["te"] and {"c", "te"} & set(sens):
            return Owed(
                "the event and the switch share their instant: dX/dte is d*k0*e^(..) from "
                "below and d*k1*e^(..) from above, so it has no value"
            )
        return None

    def permits(p, sens):
        if (
            p["d"] != 0
            and p["k0"] != p["k1"]
            and _near_tie(p["c"], p["te"])
            and {"c", "te"} & set(sens)
        ):
            return Permitted(
                "an ulp from a tie at which the c and te columns have no value", TIE_REFUSAL
            )
        return None

    return ClosedForm(fn, lambda p: (p["c"], p["te"]), owes=owes, permits=permits)


def state_reset(t_end: float, x0: float = 10.0):
    """``X' = -k*X`` from x0, and an event that sets ``X = a*X + d`` each time X
    falls through th: at ``t1 = ln(x0/th)/k`` and every ``D = ln(P/th)/k`` after
    it, ``P = a*th + d`` being X just past each firing. Between firings j and
    j + 1, ``X = P*exp(-k(t - t_j))``, so each column is X times
    d(ln P)/dq - (dk/dq)(t - t_j) + k*dt_j/dq. ``t_end`` bounds the firings
    listed as crossings."""

    def times(p):
        k, th, a, d = p["k"], p["th"], p["a"], p["d"]
        P = a * th + d
        if not (x0 > th and th < P):
            raise ValueError(f"needs x0 > th and a*th + d > th, not x0 = {x0}, P = {P}, th = {th}")
        t1, D = math.log(x0 / th) / k, math.log(P / th) / k
        out, j = [], 0
        while t1 + j * D <= t_end:
            out.append(t1 + j * D)
            j += 1
        return P, t1, D, out

    def fn(p, t, side):
        k, th, a = p["k"], p["th"], p["a"]
        P, t1, D, fire = times(p)
        dt1 = {"k": -t1 / k, "th": -1 / (k * th)}
        dD = {"k": -D / k, "th": (a / P - 1 / th) / k, "a": (th / P) / k, "d": (1 / P) / k}
        dlnP = {"th": a / P, "a": th / P, "d": 1 / P}
        n = sum(past(t, tj, side).astype(int) for tj in fire) if fire else np.zeros(t.shape, int)
        n = np.asarray(n)
        tj = np.where(n > 0, t1 + (n - 1) * D, 0.0)
        X = np.where(n > 0, P * np.exp(-k * (t - tj)), x0 * np.exp(-k * t))
        cols = {}
        for q in ("k", "th", "a", "d"):
            dtj = dt1.get(q, 0.0) + (n - 1) * dD.get(q, 0.0)
            after = X * (dlnP.get(q, 0.0) - (t - tj) * (q == "k") + k * dtj)
            before = -t * X if q == "k" else np.zeros_like(t)
            cols[("X", q)] = np.where(n > 0, after, before)
            cols[("T", q)] = np.zeros_like(t)
        return {"X": X, "T": p["kc"] * t}, cols

    return ClosedForm(fn, lambda p: tuple(times(p)[3]))


def cross_switch(x0: float = 10.0):
    """``X' = -piecewise(k1, X > th, k2)*X`` from x0 > th, and an event at
    ``time >= tau`` that sets ``X = xr``. Before tau, X falls through th at
    ``t1 = ln(x0/th)/k1`` if that comes first. From tau, X starts again at xr:
    above th it falls through th again at ``t2 = tau + ln(xr/th)/k1``; below it,
    it stays below. The event moves the state across the surface with no root,
    so the branch it lands on is read from the state it sets."""

    def parts(p):
        k1, th, tau, xr = p["k1"], p["th"], p["tau"], p["xr"]
        if not x0 > th or xr == th:
            raise ValueError(f"needs x0 > th and xr off th, not x0 = {x0}, xr = {xr}, th = {th}")
        t1 = math.log(x0 / th) / k1
        t2 = tau + math.log(xr / th) / k1 if xr > th else None
        return t1, t2

    def fn(p, t, side):
        k1, k2, th, tau, xr = (p[q] for q in ("k1", "k2", "th", "tau", "xr"))
        t1, t2 = parts(p)
        ie = _exact(t, tau, side)
        i1 = past(t, t1, side) & (t1 < tau)
        X_pre = np.where(i1, th * np.exp(-k2 * (t - t1)), x0 * np.exp(-k1 * t))
        if t2 is not None:
            i2 = past(t, t2, side)
            X_post = np.where(i2, th * np.exp(-k2 * (t - t2)), xr * np.exp(-k1 * (t - tau)))
        else:
            i2 = np.zeros(t.shape, bool)
            X_post = xr * np.exp(-k2 * (t - tau))
        X = np.where(ie, X_post, X_pre)
        dt1 = {"k1": -t1 / k1, "th": -1 / (k1 * th)}
        dt2 = (
            {}
            if t2 is None
            else {
                "k1": -math.log(xr / th) / k1**2,
                "th": -1 / (k1 * th),
                "tau": 1.0,
                "xr": 1 / (k1 * xr),
            }
        )
        cols = {}
        for q in ("k1", "k2", "th", "tau", "xr"):
            pre = np.where(
                i1,
                X * ((q == "th") / th - (q == "k2") * (t - t1) + k2 * dt1.get(q, 0.0)),
                -(q == "k1") * t * X,
            )
            if t2 is not None:
                post = np.where(
                    i2,
                    X * ((q == "th") / th - (q == "k2") * (t - t2) + k2 * dt2.get(q, 0.0)),
                    X * ((q == "xr") / xr - (q == "k1") * (t - tau) + k1 * (q == "tau")),
                )
            else:
                post = X * ((q == "xr") / xr - (q == "k2") * (t - tau) + k2 * (q == "tau"))
            cols[("X", q)] = np.where(ie, post, pre)
            cols[("T", q)] = np.zeros_like(t)
        return {"X": X, "T": p["kc"] * t}, cols

    def crossings(p):
        t1, t2 = parts(p)
        return tuple(c for c in ((t1 if t1 < p["tau"] else None), p["tau"], t2) if c is not None)

    return ClosedForm(fn, crossings)


def clock_reset(x0: float = 10.0):
    """A counter ``T' = kc`` from 0, ``X -> Y`` at ``kx/w`` while
    ``c < T < c + w``, and an event at ``time >= tau`` that sets T back to 0.
    So T = kc*(t - o), o = 0 before tau and tau after, and the window lies at
    ``(o + c/kc, o + (c + w)/kc)`` on each stretch, cut short by the reset
    where tau falls inside it. The exposure is kx/w times the time spent
    inside: the reset moves the crossings the clock carries."""

    def spans(p):
        kc, c, w, tau = p["kc"], p["c"], p["w"], p["tau"]
        out = []
        for s, o in enumerate((0.0, tau)):
            lo, hi = o + c / kc, o + (c + w) / kc
            end = tau if s == 0 else math.inf
            cut = s == 0 and hi > tau
            up = min(hi, end)
            if up > lo:
                dlo = {"c": 1 / kc, "kc": -c / kc**2, "tau": float(s == 1)}
                dup = (
                    {"tau": 1.0}
                    if cut
                    else {"c": 1 / kc, "w": 1 / kc, "kc": -(c + w) / kc**2, "tau": float(s == 1)}
                )
                # The time spent inside once the window has passed: w/kc, taken
                # as it is, so that past the pulse the w and c columns cancel
                # to 0 exactly rather than to the rounding of up - lo.
                width = tau - lo if cut else w / kc
                out.append((lo, up, dlo, dup, cut, width))
        return out

    def fn(p, t, side):
        kx, kc, w, tau = p["kx"], p["kc"], p["w"], p["tau"]
        E = np.zeros_like(t, dtype=float)
        dE = {q: np.zeros_like(t, dtype=float) for q in ("kx", "kc", "c", "w", "tau")}
        for lo, up, dlo, dup, _, width in spans(p):
            a, b = past(t, lo, side), past(t, up, side)
            inside = np.where(b, width, np.where(a, t - lo, 0.0))
            E += kx / w * inside
            for q in dE:
                dE[q] += (
                    kx
                    / w
                    * (np.where(b, dup.get(q, 0.0), 0.0) - np.where(a, dlo.get(q, 0.0), 0.0))
                )
        dE["kx"] = E / kx
        dE["w"] = dE["w"] - E / w
        X = x0 * np.exp(-E)
        it = _exact(t, tau, side)
        T = kc * np.where(it, t - tau, t)
        cols = {}
        for q, d in dE.items():
            cols[("X", q)] = -X * d
            cols[("Y", q)] = X * d
            cols[("T", q)] = (
                np.where(it, t - tau, t)
                if q == "kc"
                else np.where(it, -kc, 0.0)
                if q == "tau"
                else 0 * t
            )
        return {"X": X, "Y": x0 - X, "T": T}, cols

    def crossings(p):
        out = {p["tau"]}
        for lo, up, _, _, cut, _ in spans(p):
            out.add(lo)
            if not cut:
                out.add(up)
        return tuple(sorted(out))

    return ClosedForm(fn, crossings)


# ── #1915: residuals that read several species ──────────────────────────────
#
# A switch whose surface reads more than one species: a weighted difference, a
# product, a sum. Each species the surface reads decays at its own rate, so the
# crossing time is a formula (or, for the sum, a root at 30 digits), and X -> Y
# switches its rate there. Every model keeps the witness clock T = k_clock*t.


def _switched_exposure(t, on, ts, k1, k2, dts):
    """E = k1*min(t, t*) + k2*(t - t*)+, and its derivatives: by k1, k2 and,
    through t*, by each parameter ``dts`` names."""
    E = np.where(on, k1 * ts + k2 * (t - ts), k1 * t)
    dE = {"k1": np.where(on, ts, t), "k2": np.where(on, t - ts, 0.0)}
    for q, d in dts.items():
        dE[q] = dE.get(q, 0.0) + np.where(on, (k1 - k2) * d, 0.0)
    return E, dE


def _decays(p, t, names):
    """Species that decay apart: {name: (amount, rate)} -> values and columns."""
    out, cols = {}, {}
    for s, (amount, rate) in names.items():
        v = p[amount] * np.exp(-p[rate] * t)
        out[s] = v
        cols[(s, rate)] = -t * v
    return out, cols


def _gated(p, t, side, ts, dts, decays, x0, params):
    on = past(t, ts, side)
    E, dE = _switched_exposure(t, on, ts, p["k1"], p["k2"], dts)
    X = x0 * np.exp(-E)
    species, dec = _decays(p, t, decays)
    species.update({"T()": p["k_clock"] * t, "X()": X, "Y()": x0 - X})
    cols = {}
    for q in params:
        d = dE.get(q, 0.0)
        cols[("X()", q)] = np.broadcast_to(-X * d, t.shape) * 1.0
        cols[("Y()", q)] = np.broadcast_to(X * d, t.shape) * 1.0
        cols[("T()", q)] = np.zeros_like(t)
        for s in decays:
            cols[(s, q)] = dec.get((s, q), np.zeros_like(t))
    return species, cols


def residual_diff(x0: float = 10.0):
    """A = a0*exp(-ka t) and B = b0*exp(-kb t) decay apart, and X -> Y at
    ``if(Aobs > w*Bobs, k1, k2)``: a surface A - w*B on two species, of scales
    w apart. A falls through w*B at ``t* = ln(a0/(w*b0))/(ka - kb)``."""

    def tstar(p):
        return math.log(p["a0"] / (p["w"] * p["b0"])) / (p["ka"] - p["kb"])

    def fn(p, t, side):
        ts, r = tstar(p), p["ka"] - p["kb"]
        dts = {"ka": -ts / r, "kb": ts / r, "w": -1.0 / (p["w"] * r)}
        return _gated(
            p,
            t,
            side,
            ts,
            dts,
            {"A()": ("a0", "ka"), "B()": ("b0", "kb")},
            x0,
            ("ka", "kb", "w", "k1", "k2"),
        )

    return ClosedForm(fn, lambda p: (tstar(p),))


def residual_product(x0: float = 10.0):
    """A and B decay apart, and X -> Y at ``if(Aobs*Bobs > th, k1, k2)``: the
    product a0*b0*exp(-(ka + kb) t) falls through th at
    ``t* = ln(a0*b0/th)/(ka + kb)``. The surface's gradient (B, A) reads both."""

    def tstar(p):
        return math.log(p["a0"] * p["b0"] / p["th"]) / (p["ka"] + p["kb"])

    def fn(p, t, side):
        ts, r = tstar(p), p["ka"] + p["kb"]
        dts = {"ka": -ts / r, "kb": -ts / r, "th": -1.0 / (p["th"] * r)}
        return _gated(
            p,
            t,
            side,
            ts,
            dts,
            {"A()": ("a0", "ka"), "B()": ("b0", "kb")},
            x0,
            ("ka", "kb", "th", "k1", "k2"),
        )

    return ClosedForm(fn, lambda p: (tstar(p),))


#: residual_sum's species: (amount, rate) parameter names, A1 to A5.
SUM_SPECIES = {f"A{i}()": (f"a{i}", f"kd{i}") for i in range(1, 6)}


def residual_sum(x0: float = 10.0):
    """Five species decaying apart, A_i = a_i*exp(-kd_i t), and X -> Y at
    ``if(Sobs > th, k1, k2)`` with S their sum: a surface on five species. S
    falls through th at t*, the root of S(t) = th, taken at 30 digits; then
    dt*/dq = -(dS/dq)/S'(t*): 1/S' for th, t*·A_j(t*)/S' for kd_j."""
    import mpmath

    def tstar(p):
        with mpmath.workdps(30):
            terms = [(mpmath.mpf(p[a]), mpmath.mpf(p[k])) for a, k in SUM_SPECIES.values()]
            th = mpmath.mpf(p["th"])
            S = lambda t: sum(a * mpmath.exp(-k * t) for a, k in terms) - th  # noqa: E731
            if not (S(0) > 0 and S(1000) < 0):
                raise ValueError("S must start above th and fall through it")
            return float(mpmath.findroot(S, (mpmath.mpf(0), mpmath.mpf(1000)), solver="anderson"))

    def fn(p, t, side):
        ts = tstar(p)
        A = {s: p[a] * math.exp(-p[k] * ts) for s, (a, k) in SUM_SPECIES.items()}
        dS = -sum(p[k] * A[s] for s, (_, k) in SUM_SPECIES.items())
        dts = {"th": 1.0 / dS}
        dts.update({k: ts * A[s] / dS for s, (_, k) in SUM_SPECIES.items()})
        params = ("th", "k1", "k2", *(k for _, k in SUM_SPECIES.values()))
        return _gated(p, t, side, ts, dts, SUM_SPECIES, x0, params)

    return ClosedForm(fn, lambda p: (tstar(p),))


def residual_feedback():
    """A decays at ``if(Aobs > w*Bobs, k1, k2)`` and B at kb: A switches its own
    rate on a surface it shares with B. With k1 > kb it falls through w*B at
    ``t* = ln(a0/(w*b0))/(k1 - kb)``, and with k2 > kb it stays below, so
    ``ln A = ln(w*b0) - kb*t* - k2*(t - t*)`` past t*."""

    def tstar(p):
        return math.log(p["a0"] / (p["w"] * p["b0"])) / (p["k1"] - p["kb"])

    def fn(p, t, side):
        k1, k2, kb, w = p["k1"], p["k2"], p["kb"], p["w"]
        ts, r = tstar(p), k1 - kb
        dts = {"k1": -ts / r, "kb": ts / r, "w": -1.0 / (w * r), "k2": 0.0}
        on = past(t, ts, side)
        lnA_after = math.log(w * p["b0"]) - kb * ts - k2 * (t - ts)
        A = np.where(on, np.exp(lnA_after), p["a0"] * np.exp(-k1 * t))
        B = p["b0"] * np.exp(-kb * t)
        cols = {}
        for q in ("k1", "k2", "kb", "w"):
            after = (
                (q == "w") / w
                - (q == "kb") * ts
                - kb * dts[q]
                - (q == "k2") * (t - ts)
                + k2 * dts[q]
            )
            before = -(q == "k1") * t
            cols[("A()", q)] = A * np.where(on, after, before)
            cols[("B()", q)] = -t * B if q == "kb" else np.zeros_like(t)
            cols[("T()", q)] = np.zeros_like(t)
        return {"T()": p["k_clock"] * t, "A()": A, "B()": B}, cols

    return ClosedForm(fn, lambda p: (tstar(p),))


# ── #1915: slides along a surface, by Filippov's rule ───────────────────────
#
# Where the flows on both sides of a surface point into it, the state slides
# along it on the convex blend of the two that keeps it there. Each closed form
# below is that sliding solution written by hand (#1331's list, #926, #1634),
# with the columns of the parameters that move it. A quantity that reads the
# switch's branch reads Filippov's weight of that branch while the state slides.


def slide_constant(sfx: str = "()"):
    """``S' = if(Sobs < lv, amp, -dn)`` from 0, and Y' = [S < lv]: S rises at amp
    to lv at ``te = lv/amp`` and slides there (the flows amp and -dn point into
    the surface from both sides), so S = lv. Y reads the branch: past te it
    grows at Filippov's weight of the lower side, ``w = dn/(amp + dn)``."""

    def fn(p, t, side):
        amp, dn, lv = p["amp"], p["dn"], p["lv"]
        te = lv / amp
        on = past(t, te, side)
        w = dn / (amp + dn)
        S = np.where(on, lv, amp * t)
        Y = np.where(on, te + w * (t - te), t)
        dte = {"amp": -lv / amp**2, "dn": 0.0, "lv": 1 / amp}
        dw = {"amp": -dn / (amp + dn) ** 2, "dn": amp / (amp + dn) ** 2, "lv": 0.0}
        cols = {}
        for q in ("amp", "dn", "lv"):
            cols[(f"S{sfx}", q)] = np.where(on, float(q == "lv"), t * (q == "amp"))
            cols[(f"Y{sfx}", q)] = np.where(on, dte[q] * (1 - w) + (t - te) * dw[q], 0.0)
            cols[(f"T{sfx}", q)] = np.zeros_like(t)
        return {f"S{sfx}": S, f"Y{sfx}": Y, f"T{sfx}": p["kc"] * t}, cols

    return ClosedForm(fn, lambda p: (p["lv"] / p["amp"],))


def slide_line(reads: str, sfx: str = "()"):
    """X' = b below a line L(t) = L0 + c*t and -k*X above it, from X = x0 under
    it; ``reads`` is "species" (L is a species Y = y0 + c*t, L0 = y0, a start
    and so no column) or "time" (L = a + c*t, L0 = a). X catches the line at
    ``tc = (L0 - x0)/(b - c)`` and slides on it, X = L, while the upper flow
    points into it, -k*X < c: for c < 0 until X = -c/k, at ``te = (-c/k - L0)/c``,
    and from there X = (-c/k)*exp(-k(t - te)) above the line."""
    L0n = "y0" if reads == "species" else "a"

    def parts(p):
        L0, c, b, k, x0 = p[L0n], p["c"], p["b"], p["k"], p["x0"]
        if not (x0 < L0 and b > c):
            raise ValueError("X must start under the line and rise faster than it")
        tc = (L0 - x0) / (b - c)
        te = (-c / k - L0) / c if c < 0 else math.inf
        if not te > tc:
            raise ValueError("the slide must begin before it ends")
        return L0, c, b, k, x0, tc, te

    def fn(p, t, side):
        L0, c, b, k, x0, tc, te = parts(p)
        ic, ie = (
            past(t, tc, side),
            past(t, te, side) if math.isfinite(te) else np.zeros(t.shape, bool),
        )
        L = L0 + c * t
        Xe = -c / k
        X = np.where(
            ie,
            Xe * np.exp(-k * (t - te)) if math.isfinite(te) else 0.0,
            np.where(ic, L, x0 + b * t),
        )
        names = ("c", "b", "k") + (("a",) if reads == "time" else ())
        cols = {}
        for q in names:
            dL = {"c": t, "a": np.ones_like(t)}.get(q, 0.0 * t)
            if math.isfinite(te):
                # te = -1/k - L0/c: dte/dc = L0/c^2, dte/dk = 1/k^2, dte/da = -1/c
                dte_q = {"c": L0 / c**2, "k": 1 / k**2, "a": -1 / c, "b": 0.0}[q]
                dlnXe = {"c": 1 / c, "k": -1 / k, "a": 0.0, "b": 0.0}[q]
                after = X * (dlnXe - (q == "k") * (t - te) + k * dte_q)
            else:
                after = 0.0 * t
            before = t * (q == "b") * np.ones_like(t)
            cols[(f"X{sfx}", q)] = np.where(ie, after, np.where(ic, dL, before))
            cols[(f"T{sfx}", q)] = np.zeros_like(t)
            if reads == "species":
                cols[(f"Y{sfx}", q)] = t if q == "c" else np.zeros_like(t)
        out = {f"X{sfx}": X, f"T{sfx}": p["kc"] * t}
        if reads == "species":
            out[f"Y{sfx}"] = L
        return out, cols

    def crossings(p):
        *_, tc, te = parts(p)
        return (tc,) if not math.isfinite(te) else (tc, te)

    return ClosedForm(fn, crossings)


def slide_exit(sfx: str = "()"):
    """X' = -k*X above Y and ``p1 - p2*t`` below it, Y' = cY, X under Y at the
    start. X catches Y at tc, the smaller root of x0 + p1*t - p2*t^2/2 = y0 + cY*t,
    slides on it while its lower flow outruns Y's, and leaves it downward where
    that flow runs out, at ``te = (p1 - cY)/p2``: past te,
    ``X = Y(te) + p1*(t - te) - p2*(t^2 - te^2)/2``."""

    def parts(p):
        p1, p2, cY, x0, y0 = p["p1"], p["p2"], p["cY"], p["x0"], p["y0"]
        disc = (p1 - cY) ** 2 - 2 * p2 * (y0 - x0)
        if not (x0 < y0 and p1 > cY and disc > 0):
            raise ValueError("X must start under Y and catch it")
        # The smaller root, written without cancelling (p1 - cY against sqrt(disc)).
        tc = 2 * (y0 - x0) / ((p1 - cY) + math.sqrt(disc))
        te = (p1 - cY) / p2
        return p1, p2, cY, x0, y0, tc, te

    def fn(p, t, side):
        p1, p2, cY, x0, y0, tc, te = parts(p)
        ic, ie = past(t, tc, side), past(t, te, side)
        Y = y0 + cY * t
        Ye = y0 + cY * te
        X = np.where(
            ie,
            Ye + p1 * (t - te) - p2 * (t**2 - te**2) / 2,
            np.where(ic, Y, x0 + p1 * t - p2 * t**2 / 2),
        )
        cols = {}
        for q in ("p1", "p2", "cY", "k"):
            before = {"p1": t, "p2": -(t**2) / 2}.get(q, 0.0 * t)
            on = t if q == "cY" else 0.0 * t
            # Past te the dte terms cancel: there p1 - p2*te = cY.
            after = {"cY": te + 0.0 * t, "p1": t - te, "p2": -(t**2 - te**2) / 2}.get(q, 0.0 * t)
            cols[(f"X{sfx}", q)] = np.where(ie, after, np.where(ic, on, before))
            cols[(f"Y{sfx}", q)] = t if q == "cY" else np.zeros_like(t)
            cols[(f"T{sfx}", q)] = np.zeros_like(t)
        return {f"X{sfx}": X, f"Y{sfx}": Y, f"T{sfx}": p["kc"] * t}, cols

    return ClosedForm(fn, lambda p: parts(p)[5:7])


def slide_curved(sfx: str = "()"):
    """X' = -k*X above Y^2/q and b below it, Y' = cY, X under the curve at the
    start. X catches it at tc, the smaller root of x0 + b*t = (y0 + cY*t)^2/q,
    slides on X = Y^2/q while b outruns the curve's slope 2*Y*cY/q, and leaves
    it downward where they match, at Y = q*b/(2*cY): past te,
    ``X = Y(te)^2/q + b*(t - te)``. A curved surface: its gradient reads Y."""

    def parts(p):
        b, cY, q, x0, y0 = p["b"], p["cY"], p["q"], p["x0"], p["y0"]
        A, B, C = cY**2, 2 * y0 * cY - q * b, y0**2 - q * x0
        disc = B * B - 4 * A * C
        if not (C > 0 and B < 0 and disc > 0):
            raise ValueError("X must start under the curve and catch it")
        # The smaller root, written without cancelling (-B against sqrt(disc)).
        tc = 2 * C / (-B + math.sqrt(disc))
        te = (q * b / (2 * cY) - y0) / cY
        return b, cY, q, x0, y0, tc, te

    def fn(p, t, side):
        b, cY, q, x0, y0, tc, te = parts(p)
        ic, ie = past(t, tc, side), past(t, te, side)
        Y = y0 + cY * t
        Ye = y0 + cY * te
        X = np.where(ie, Ye**2 / q + b * (t - te), np.where(ic, Y**2 / q, x0 + b * t))
        cols = {}
        for v in ("b", "cY", "q", "k"):
            before = t if v == "b" else 0.0 * t
            on = {"cY": 2 * Y * t / q, "q": -(Y**2) / q**2}.get(v, 0.0 * t)
            after = {
                "cY": 2 * Ye * te / q + 0.0 * t,
                "q": -(Ye**2) / q**2 + 0.0 * t,
                "b": t - te,
            }.get(v, 0.0 * t)
            cols[(f"X{sfx}", v)] = np.where(ie, after, np.where(ic, on, before))
            cols[(f"Y{sfx}", v)] = t if v == "cY" else np.zeros_like(t)
            cols[(f"T{sfx}", v)] = np.zeros_like(t)
        return {f"X{sfx}": X, f"Y{sfx}": Y, f"T{sfx}": p["kc"] * t}, cols

    return ClosedForm(fn, lambda p: parts(p)[5:7])


def slide_pair(sfx: str = "()"):
    """#1634's two slides that act on each other: S1' = if(S1 < 1, up1, -dn1),
    S2' = if(S2 < 2, up2, -dn2) + k12*if(S1 < 1, 1, -1), Y1' = [S1 < 1],
    Y2' = [S2 < 2], all from 0. S1 reaches 1 at t1 = 1/up1 and slides there with
    weight w1 = dn1/(up1 + dn1) on its lower side; S2 rises at up2 + k12, then at
    up2 + k12*(2*w1 - 1) from t1, reaches 2 at t2 and slides there too, with
    w2 from S2' = 0: w2*up2 - (1 - w2)*dn2 + k12*(2*w1 - 1) = 0. Each Y grows at
    its weight. Both weights are fixed by their own slide, since each flow is
    a sum of terms in one branch alone, so Filippov's blend is unique here.
    Species only: its columns are not written."""

    def parts(p):
        up1, dn1, up2, dn2, k12 = (p[q] for q in ("up1", "dn1", "up2", "dn2", "k12"))
        t1 = 1 / up1
        w1 = dn1 / (up1 + dn1)
        r_before, r_during = up2 + k12, up2 + k12 * (2 * w1 - 1)
        if r_before * t1 >= 2:
            raise ValueError("S2 must reach 2 after S1 starts to slide")
        t2 = t1 + (2 - r_before * t1) / r_during
        w2 = (dn2 - k12 * (2 * w1 - 1)) / (up2 + dn2)
        if not (0 < w1 < 1 and 0 < w2 < 1 and r_during > 0):
            raise ValueError("both slides must hold")
        return t1, w1, t2, w2, r_before, r_during

    def fn(p, t, side):
        t1, w1, t2, w2, rb, rd = parts(p)
        a, b = past(t, t1, side), past(t, t2, side)
        S1 = np.where(a, 1.0, p["up1"] * t)
        Y1 = np.where(a, t1 + w1 * (t - t1), t)
        S2 = np.where(b, 2.0, np.where(a, rb * t1 + rd * (t - t1), rb * t))
        Y2 = np.where(b, t2 + w2 * (t - t2), t)
        return {f"S1{sfx}": S1, f"Y1{sfx}": Y1, f"S2{sfx}": S2, f"Y2{sfx}": Y2}, {}

    return ClosedForm(fn, lambda p: parts(p)[0:3:2])


# ── #1915: states parked on a surface ───────────────────────────────────────
#
# A state that sits exactly on a switch's surface, held there by its own
# branch's flow being zero (the #1279 and #1451 line). Which branch holds there is
# the expression's: ``if(X > th, ...)`` is false at X = th.


def parked_on_surface():
    """X starts on its surface, X = th, where ``out = if(Xobs > th, k, 0)`` is 0, so
    it stays there; Y is made at ``if(Xobs > th, 0, kb)`` meanwhile. At tp the
    push ``if(time() > tp, kp, 0)`` lifts X off it, and past tp
    ``X = A + (th - A)*exp(-k(t - tp))`` with A = kp/k > th, while Y stops at
    kb*tp. A window that ends before tp holds the stay throughout."""

    def fn(p, t, side):
        th, k, kb, tp, kp = (p[q] for q in ("th", "k", "kb", "tp", "kp"))
        A = kp / k
        if not th < A:
            raise ValueError("the push must carry X above th: kp/k > th")
        on = past(t, tp, side, ulps=0)
        E = np.exp(-k * np.where(on, t - tp, 0.0))
        X = np.where(on, A + (th - A) * E, th)
        Y = kb * np.where(on, tp, t)
        cols = {
            ("X()", "th"): np.where(on, E, 1.0),
            ("X()", "kp"): np.where(on, (1 - E) / k, 0.0),
            ("X()", "k"): np.where(on, -kp / k**2 * (1 - E) - (th - A) * (t - tp) * E, 0.0),
            ("X()", "tp"): np.where(on, (th - A) * k * E, 0.0),
            ("X()", "kb"): np.zeros_like(t),
            ("Y()", "kb"): np.where(on, tp, t),
            ("Y()", "tp"): np.where(on, kb, 0.0),
        }
        for q in ("th", "kp", "k"):
            cols[("Y()", q)] = np.zeros_like(t)
        for q in ("th", "kp", "k", "tp", "kb"):
            cols[("T()", q)] = np.zeros_like(t)
        return {"T()": p["kc"] * t, "X()": X, "Y()": Y}, cols

    return ClosedForm(fn, lambda p: (p["tp"],))


def parked_event_onto(a0: float = 10.0):
    """#1279's first row: A decays from a0 at a, B starts at 1 and is made at
    ``kp*max(0, q - A)``, an event at te sets B = 0, and Y is made at kb while
    ``B == 0``. B sits on that equality from te until A falls through q at
    ``t* = ln(a0/q)/a``, so ``Y = kb*(min(t, t*) - te)`` past te."""

    def fn(p, t, side):
        a, q, kb, te = p["a"], p["q"], p["kb"], p["te"]
        ts = math.log(a0 / q) / a
        if not te < ts:
            raise ValueError("the event must set B on the surface before A reaches q")
        ie, i2 = past(t, te, side, ulps=0), past(t, ts, side)
        A = a0 * np.exp(-a * t)
        Y = np.where(ie, kb * (np.minimum(t, ts) - te), 0.0)
        dts = {"a": -math.log(a0 / q) / a**2, "q": -1 / (q * a)}
        cols = {
            ("A", "a"): -t * A,
            ("Y", "a"): np.where(i2, kb * dts["a"], 0.0),
            ("Y", "q"): np.where(i2, kb * dts["q"], 0.0),
            ("Y", "kb"): np.where(ie, np.minimum(t, ts) - te, 0.0),
            ("Y", "te"): np.where(ie, -kb, 0.0),
        }
        for qq in ("q", "kb", "te"):
            cols[("A", qq)] = np.zeros_like(t)
        return {"A": A, "Y": Y}, cols

    return ClosedForm(fn, lambda p: (p["te"], math.log(a0 / p["q"]) / p["a"]))


def parked_asymptote():
    """X is made at ``k*(th - dl)`` and decays at k from 0, so it rises to
    ``th - dl`` and never reaches th; Y is made at ``if(Xobs >= th, k1, k2)``, so
    ``Y = k2*t`` throughout. With dl = 0 X approaches th itself, and in doubles
    rounds onto it in finite time, where ``Xobs >= th`` would read true: the
    exact answer stays k2*t."""

    def fn(p, t, side):
        k, th, dl, k2 = p["k"], p["th"], p["dl"], p["k2"]
        E = np.exp(-k * t)
        X = (th - dl) * (1 - E)
        cols = {
            ("X()", "k"): (th - dl) * t * E,
            ("X()", "th"): 1 - E,
            ("X()", "dl"): -(1 - E),
            ("X()", "k1"): np.zeros_like(t),
            ("X()", "k2"): np.zeros_like(t),
            ("Y()", "k2"): t,
        }
        for q in ("k", "th", "dl", "k1"):
            cols[("Y()", q)] = np.zeros_like(t)
        return {"X()": X, "Y()": k2 * t}, cols

    return ClosedForm(fn, lambda p: ())


# ── #2046, part 1: grazing, Zeno, many crossings, and branches not finite ───
#
# The contract's gaps G5 (a grazing jump), G10 (Zeno behaviour, and a switch
# crossed many times), and D8 (a branch not finite past, or on, its surface).

#: The refusal a column of a grazing jump that it moves owes (G5, D12).
GRAZE_REFUSAL = "SensitivityRefusedForParametersError"


def _graze_cross(p: dict):
    """``X = a*(T*t - t**2/2)`` meets ``c`` at ``T -+ D``, ``D = sqrt(T**2 - 2c/a)``:
    the two crossings and D, or None where X stays at or below c."""
    a, T, c = p["a"], p["T"], p["c"]
    disc = T * T - 2 * c / a
    if disc <= 0:
        return None
    D = math.sqrt(disc)
    return T - D, T + D, D


def graze_window(t_end: float = 30.0):
    """``0 -> X`` at ``a*(T - time())`` from X = 0, so ``X = a*(T*t - t**2/2)``,
    which peaks at ``a*T**2/2`` at t = T; and ``0 -> Y`` at k while ``X > c``.
    Where c is under the peak, X crosses it rising at ``t1 = T - D`` and falling
    at ``t2 = T + D``, ``D = sqrt(T**2 - 2c/a)``, and ``Y = k*(min(t, t2) - t1)``
    past t1; where it is over, Y stays 0. Near the peak D is small and the
    crossings nearly graze: ``|X'| = a*D`` at each."""

    def fn(p, t, side):
        a, T, k = p["a"], p["T"], p["k"]
        t = np.asarray(t, dtype=float)
        zero = np.zeros_like(t)
        X = a * (T * t - t * t / 2)
        cols = {
            ("X()", "a"): T * t - t * t / 2,
            ("X()", "T"): a * t,
            ("X()", "c"): zero,
            ("X()", "k"): zero,
        }
        cr = _graze_cross(p)
        if cr is None:
            cols.update({("Y()", q): zero for q in ("a", "T", "c", "k")})
            return {"X()": X, "Y()": zero}, cols
        t1, t2, D = cr
        c = p["c"]
        dD = {"a": c / (a * a * D), "T": T / D, "c": -1 / (a * D)}
        dt1 = {"a": -dD["a"], "T": 1 - dD["T"], "c": -dD["c"]}
        dt2 = {"a": dD["a"], "T": 1 + dD["T"], "c": dD["c"]}
        on1, on2 = past(t, t1, side), past(t, t2, side)
        inner = np.where(on2, t2 - t1, np.where(on1, t - t1, 0.0))
        cols[("Y()", "k")] = inner
        for q in ("a", "T", "c"):
            cols[("Y()", q)] = k * np.where(on2, dt2[q] - dt1[q], np.where(on1, -dt1[q], 0.0))
        return {"X()": X, "Y()": k * inner}, cols

    def crossings(p):
        cr = _graze_cross(p)
        return () if cr is None else tuple(x for x in cr[:2] if 0 < x < t_end)

    return ClosedForm(fn, crossings)


def graze_exact():
    """``graze_window`` with c at X's peak, ``c = a*T**2/2`` (the case derives
    it): X meets c tangentially at t = T, ``X' = 0`` there. A column of a, T or
    c moves the graze into two crossings or none, so Y has no derivative in it
    there, and the run owes that column's refusal (G5, D12). A plain run, and a
    column of k alone, are not swept: their Y is the time X spends above c, so
    an error e in X near the peak gives ``2*sqrt(2e/a)``, which no tolerance on
    Y can hold."""
    base = graze_window()

    def owes(p, sens):
        moving = {"a", "T", "c"} & set(sens)
        if moving:
            return Owed(
                f"a column of a grazing jump that it moves has no derivative (G5): "
                f"{', '.join(sorted(moving))}",
                GRAZE_REFUSAL,
            )
        return None

    return ClosedForm(base.fn, lambda p: (p["T"],), owes=owes)


#: The code a run owes where a switch's crossings accumulate toward an instant
#: (the contract's D6, Zeno behaviour).
CHATTERING_CODE = "solver.chattering"


def zeno_time():
    """``0 -> Y`` at k while ``sin(1/(T - time())) > 0``: the condition changes
    at ``t = T - 1/(n*pi)`` for every n, so its crossings accumulate at t = T
    from both sides. Y is still defined (its flow is bounded), but no run can
    take each crossing one by one, and every point owes the contract's D6 refusal: a ``SimulationError`` with the code
    ``solver.chattering``, naming the switch, the instant and the count."""

    def fn(p, t, side):
        raise ReferenceUnavailable("crossings that accumulate at t = T have no answer (D6)")

    def owes(p, sens):
        return Owed(
            "the switch's crossings accumulate at t = T: Zeno behaviour (D6)",
            "SimulationError",
            CHATTERING_CODE,
        )

    return ClosedForm(fn, lambda p: (), owes=owes)


def periodic_crossings(t_end: float = 30.0):
    """``0 -> X`` at kx from X = 0, so ``X = kx*t`` (a clock, which a restart
    cannot move: BDF integrates it exactly), and ``0 -> Y`` at k while
    ``cos(w*X) > c``: a switch on the state, crossed every time ``w*kx*t``
    passes ``theta + 2*pi*n`` (X falling out of the window) or ``2*pi - theta +
    2*pi*n`` (back in), ``theta = acos(c)``, so ``w*kx*t_end/pi`` times, spread
    out (evenly at c = 0; at c = 0.5 the gaps alternate two thirds and one third
    of a period of cos(w*kx*t)).
    Y is k times the time ``cos(w*X)`` spends above c, and each crossing moves
    Y's columns by ``d t_c``: ``-t_c/w``, ``-t_c/kx``, or ``+-1/(w*kx)`` times
    ``d theta``."""

    def cross(p, t_last):
        r = p["w"] * p["kx"]
        th = math.acos(p["c"])
        out = []
        n = 0
        while True:
            for u, sign in ((th + 2 * math.pi * n, 1), (2 * math.pi - th + 2 * math.pi * n, -1)):
                tc = u / r
                if tc > t_last:
                    return out, th
                out.append((tc, sign))
            n += 1

    def fn(p, t, side):
        kx, w, c, k = p["kx"], p["w"], p["c"], p["k"]
        t = np.asarray(t, dtype=float)
        zero = np.zeros_like(t)
        cr, th = cross(p, float(t.max()) + 1.0)
        dth_dc = -1 / math.sqrt(1 - c * c)
        r = w * kx
        # m(t), the time cos(w*X) spends above c up to t: t, less (t - tc) past
        # a fall out of the window (sign +1), plus (t - tc) past a rise (sign -1).
        m = t.copy()
        dm = {"kx": zero.copy(), "w": zero.copy(), "c": zero.copy()}
        for tc, sign in cr:
            on = past(t, tc, side)
            m = m - sign * np.where(on, t - tc, 0.0)
            dtc = {"kx": -tc / kx, "w": -tc / w, "c": (1 / r if sign > 0 else -1 / r) * dth_dc}
            for q in dm:
                dm[q] = dm[q] + np.where(on, sign * dtc[q], 0.0)
        cols = {("Y()", "k"): m}
        cols.update({("Y()", q): k * dm[q] for q in dm})
        cols.update({("X()", "kx"): t, ("X()", "w"): zero, ("X()", "c"): zero, ("X()", "k"): zero})
        return {"X()": kx * t, "Y()": k * m}, cols

    return ClosedForm(fn, lambda p: tuple(tc for tc, _ in cross(p, t_end)[0]))


#: The code a run owes where a branch is not finite on its own surface (the
#: contract's D8): a log, or a division by what vanishes there.
BRANCH_NOT_FINITE_CODE = "solver.branch_not_finite"


def power_drain(kind: str, q: float = 0.5, t_end: float = 30.0):
    """``0 -> X`` at ``-kd`` (a zero-order drain) from ``X = x0``, so X reaches 0 at ``t* = x0/kd``
    and goes on below; and ``0 -> Y`` at ``X^q`` on its own side: ``kind``
    ``"guard"`` (``if(X > 0, X^q, 0)``) and ``"clamp"`` (``max(X, 0)^q``) stop at
    t*, and ``"abs"`` (``abs(X)^q``; BIOMD0000000373's ``sqrt(abs(x))`` at q =
    1/2) turns to ``(-X)^q`` past it. Below t*, ``Y = (x0^(q+1) - X^(q+1))/((q+1)kd)``;
    past it Y holds ``x0^(q+1)/((q+1)kd)``, plus, for abs, ``(-X)^(q+1)/((q+1)kd)``.
    For q not an integer (q = 1/2 and 3/2 here), each branch is finite on its own
    side and not past it (D8): the run reads it there only if it evaluates the old branch
    beyond the crossing."""
    if kind not in ("guard", "clamp", "abs"):
        raise ValueError(f"kind {kind!r} is not guard, clamp or abs")

    def fn(p, t, side):
        kd, x0 = p["kd"], p["x0"]
        t = np.asarray(t, dtype=float)
        ts = x0 / kd
        X = x0 - kd * t
        on = past(t, ts, side)
        before = np.maximum(X, 0.0)
        after = np.maximum(-X, 0.0)
        r = (q + 1) * kd
        top = x0 ** (q + 1) / r
        Y_in = (x0 ** (q + 1) - before ** (q + 1)) / r
        dYx0_in = (x0**q - before**q) / kd
        dYkd_in = -Y_in / kd + t * before**q / kd
        if kind == "abs":
            Y_out = top + after ** (q + 1) / r
            dYx0_out = (x0**q - after**q) / kd
            dYkd_out = -Y_out / kd + t * after**q / kd
        else:
            Y_out = np.full_like(t, top)
            dYx0_out = np.full_like(t, x0**q / kd)
            dYkd_out = -Y_out / kd
        Y = np.where(on, Y_out, Y_in)
        cols = {
            ("X()", "kd"): -t,
            ("X()", "x0"): np.ones_like(t),
            ("Y()", "kd"): np.where(on, dYkd_out, dYkd_in),
            ("Y()", "x0"): np.where(on, dYx0_out, dYx0_in),
        }
        return {"X()": X, "Y()": Y}, cols

    def crossings(p):
        ts = p["x0"] / p["kd"]
        return (ts,) if 0 < ts < t_end else ()

    return ClosedForm(fn, crossings)


def log_drain(t_end: float = 30.0):
    """``power_drain``'s X, with ``0 -> Y`` at ``if(X > 0, log(X), 0)``: the
    branch is not finite on its own surface, where log goes to minus infinity,
    so evaluating it at the surface cannot help, and every point whose window
    reaches t* owes the contract's D8 refusal by name: a ``SimulationError``
    with the code ``solver.branch_not_finite``. Where X stays above 0 in the
    window, ``Y = (x0*ln(x0) - X*ln(X))/kd - t`` and is owed as a value."""

    def fn(p, t, side):
        kd, x0 = p["kd"], p["x0"]
        t = np.asarray(t, dtype=float)
        X = x0 - kd * t
        Y = (x0 * math.log(x0) - X * np.log(X)) / kd - t
        cols = {
            ("X()", "kd"): -t,
            ("X()", "x0"): np.ones_like(t),
            # dY/dx0 = (ln(x0) + 1 - ln(X) - 1)/kd = (ln(x0) - ln(X))/kd;
            # dY/dkd = -(Y + t)/kd + (ln(X) + 1)*t/kd
            ("Y()", "x0"): (math.log(x0) - np.log(X)) / kd,
            ("Y()", "kd"): -(Y + t) / kd + (np.log(X) + 1) * t / kd,
        }
        return {"X()": X, "Y()": Y}, cols

    def reaches(p):
        return p["x0"] / p["kd"] < t_end

    def owes(p, sens):
        if reaches(p):
            return Owed(
                "log(X) is not finite on its own surface, which the window reaches (D8)",
                "SimulationError",
                BRANCH_NOT_FINITE_CODE,
            )
        return None

    # t* is a crossing where the window reaches it, so that the aligned and
    # offset grids put a row on it and beside it, as for every other switch.
    return ClosedForm(fn, lambda p: (p["x0"] / p["kd"],) if reaches(p) else (), owes=owes)


# ── #2046, part 2: states on a surface, switches classified together, time
#    conditions with no closed form, ties with an event or a time switch, and
#    periodic and integer conditions ─────────────────────────────────────────
#
# The contract's gaps G9 (a state that starts on a surface or that an event
# leaves on one, D13, and two switches classified together), D11 (a time
# condition with no closed form), G7 (a state switch on one instant with an
# event or a time switch, #945 and #946) and G2 (a periodic condition on a
# clock; ``floor`` and ``%`` of a state).
#
# Several crossing times here are found by a solve, not a formula, and their
# columns come from the implicit function's derivative. ``_D`` carries a value
# and its derivatives by parameter through the arithmetic, so each closed form
# states its crossings once and the columns follow from them.


class _D:
    """A number and its derivatives by parameter name (forward mode)."""

    __slots__ = ("v", "g")

    def __init__(self, v: float, g: dict | None = None):
        self.v = float(v)
        self.g = dict(g or {})

    @staticmethod
    def var(p: dict, q: str) -> _D:
        return _D(p[q], {q: 1.0})

    def d(self, q: str) -> float:
        return self.g.get(q, 0.0)

    def _comb(self, o, a: float, b: float) -> dict:
        out = {k: a * x for k, x in self.g.items()}
        for k, x in o.g.items():
            out[k] = out.get(k, 0.0) + b * x
        return out

    def __add__(self, o):
        o = _lift(o)
        return _D(self.v + o.v, self._comb(o, 1.0, 1.0))

    __radd__ = __add__

    def __sub__(self, o):
        o = _lift(o)
        return _D(self.v - o.v, self._comb(o, 1.0, -1.0))

    def __rsub__(self, o):
        return _lift(o) - self

    def __mul__(self, o):
        o = _lift(o)
        return _D(self.v * o.v, self._comb(o, o.v, self.v))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _lift(o)
        return _D(self.v / o.v, self._comb(o, 1.0 / o.v, -self.v / o.v**2))

    def __rtruediv__(self, o):
        return _lift(o) / self

    def __neg__(self):
        return _D(-self.v, {k: -x for k, x in self.g.items()})

    def apply(self, f: float, df: float) -> _D:
        """f(self), given f and f' at self.v."""
        return _D(f, {k: df * x for k, x in self.g.items()})


def _lift(o) -> _D:
    return o if isinstance(o, _D) else _D(o)


def _dlog(x: _D) -> _D:
    return x.apply(math.log(x.v), 1.0 / x.v)


def _implicit(root: float, dfdt: float, dfdq: dict[str, float]) -> _D:
    """A root ``t`` of ``f(t; q) = 0`` and its derivatives, ``-df/dq / df/dt``."""
    return _D(root, {q: -v / dfdt for q, v in dfdq.items()})


#: A piece of a path: from ``tau`` on, ``A + B*(t - tau)``, each a ``_D``.
Piece = tuple


def _linear(t, side: str, pieces: list[Piece], names) -> tuple[np.ndarray, dict]:
    """A piecewise-linear path at ``t``, and its column by each of ``names``:
    each piece holds from its ``tau`` (read through ``past()``, so a time on a
    boundary takes the piece its side gives) to the next one's."""
    t = np.asarray(t, dtype=float)
    idx = np.zeros(t.shape, dtype=int)
    for i, (tau, _, _) in enumerate(pieces[1:], start=1):
        idx = np.where(past(t, tau.v, side), i, idx)
    val = np.zeros_like(t)
    cols = {q: np.zeros_like(t) for q in names}
    for i, (tau, A, B) in enumerate(pieces):
        on = idx == i
        dt = t - tau.v
        val = np.where(on, A.v + B.v * dt, val)
        for q in names:
            cols[q] = np.where(on, A.d(q) + B.d(q) * dt - B.v * tau.d(q), cols[q])
    return val, cols


def _exp_decay(t, side: str, pieces: list[Piece], x0: float, names):
    """``x0*exp(-E)`` and ``x0 - x0*exp(-E)``, E piecewise linear (``_linear``):
    a species drained at a switched rate into another, and their columns."""
    E, dE = _linear(t, side, pieces, names)
    X = x0 * np.exp(-E)
    colX = {q: -X * dE[q] for q in names}
    colY = {q: X * dE[q] for q in names}
    return X, x0 - X, colX, colY


# ── G9: a state on its surface, at the start and after an event ───────────

#: G9's six kinds, for ``if(X > th, a, b)`` with X on th: W is b's branch (the
#: condition as written is false on the surface), O is a's.
G9_KINDS = ("cross", "slide", "park_o", "leave_w", "park_w", "d13")

#: The refusal a column owes where it has no derivative because it moves a
#: state on its surface off it: the jump at D13's surface, and the kink of the
#: other kinds, whose one-sided derivatives differ (D12's class).
SURFACE_REFUSAL = "SensitivityRefusedForParametersError"
#: A slide's columns may be refused by name until the engine computes them (D4):
#: this class, with this text in its message. The class alone is too broad:
#: ``SensitivityRefusedForParametersError`` is a subclass of it.
SLIDE_REFUSAL = "SensitivityRefusedDuringRunError"
SLIDE_MATCH = "held on the surface of a state-dependent rate-law switch"


def g9_kind(a: float, b: float) -> str:
    """Which of G9's kinds a state on ``X = th`` falls in, for ``X' = if(X >
    th, a, b)``: 1 ``cross`` (W's flow carries it to O's side, O's on into it),
    2 ``slide`` (O's points back into the surface), 3 ``park_o`` (O's holds it),
    4 ``leave_w`` (W's carries it into W's side, O's into the surface), 5
    ``park_w`` (W's holds it, O's into the surface or holds it), 6 ``d13`` (O's
    carries it into O's side while W's carries it into W's or holds it: more
    than one solution leaves, and the condition as written, W, decides)."""
    if b > 0:
        return "cross" if a > 0 else "slide" if a < 0 else "park_o"
    if a > 0:
        return "d13"
    return "leave_w" if b < 0 else "park_w"


def _settle(p: dict) -> tuple[str, _D, _D]:
    """The kind of a state on the surface, and X's and Y's rates from there:
    O's branch (a, k1), W's (b, k0), or Filippov's blend on a slide (X held,
    Y at ``lam*k1 + (1 - lam)*k0``, ``lam = b/(b - a)``)."""
    a, b, k0, k1 = (_D.var(p, q) for q in ("a", "b", "k0", "k1"))
    kind = g9_kind(a.v, b.v)
    if kind in ("cross", "park_o"):
        return kind, a, k1
    if kind == "slide":
        lam = b / (b - a)
        return kind, _D(0.0), lam * k1 + (1 - lam) * k0
    return kind, b, k0


def _surface_pieces(p: dict, ts: _D, xs: _D, ys: _D):
    """X's and Y's pieces from X = xs, Y = ys at time ts, for ``X' = if(X > th,
    a, b)`` and ``Y' = if(X > th, k1, k0)``: off the surface, the branch the
    condition gives until X reaches th (if its flow carries it there); on it,
    G9's kind. Returns the pieces, the kind it settles in (None if it never
    reaches the surface), and the time it reaches it (None likewise)."""
    a, b, th, k0, k1 = (_D.var(p, q) for q in ("a", "b", "th", "k0", "k1"))
    xp, yp = [], []
    if xs.v == th.v:
        # On the surface already. Where W's flow carries the state to O's side
        # (b > 0), t1 keeps the derivatives of the time it would take from W's
        # side: on a slide, the one kind whose columns of xs and th have a
        # value, both sides draw the state in and agree with it; the other
        # kinds owe those columns' refusal (``_surface_owes``).
        t1 = ts + (th - xs) / b if b.v > 0 else ts
        ys = ys + k0 * (t1 - ts)
    else:
        rx, ry = (b, k0) if xs.v < th.v else (a, k1)
        xp.append((ts, xs, rx))
        yp.append((ts, ys, ry))
        if (th.v - xs.v) * rx.v <= 0:
            return xp, yp, None, None
        t1 = ts + (th - xs) / rx
        ys = ys + ry * (t1 - ts)
    kind, rx, ry = _settle(p)
    xp.append((t1, th, rx))
    yp.append((t1, ys, ry))
    return xp, yp, kind, t1


def _surface_owes(kind: str | None, moving: set, sens) -> Owed | None:
    """What a state left on its surface owes: a column of a parameter that
    moves it off has no derivative, except on a slide, where the state is
    drawn back from either side; at D13's surface it jumps, elsewhere the two
    one-sided derivatives differ. On a kind's border (a = 0 or b = 0) the flow
    that moves sorts it into a neighbour: b at ``park_w`` and at ``d13`` with b
    = 0, a at ``park_o``."""
    if kind is None or kind == "slide":
        return None
    hit = moving & set(sens)
    if not hit:
        return None
    off = hit - {"a", "b"}
    if off:
        why = (
            "more than one solution leaves the surface (D13), so the run's answer jumps as it moves"
            if kind == "d13"
            else f"its one-sided derivatives differ (G9's {kind})"
        )
        what = f"a column that moves a state on its surface off it ({', '.join(sorted(off))})"
    else:
        why = "its one-sided derivatives differ, or the answer jumps as it moves"
        what = (
            f"a flow's column on a border of G9's kinds ({', '.join(sorted(hit))}), which sorts "
            f"the state on its surface into a neighbour of {kind}"
        )
    return Owed(f"{what}: {why}", SURFACE_REFUSAL)


def _border(p: dict, kind: str | None) -> set:
    """The flow parameters that sort a state on its surface into another kind."""
    if kind == "park_o":
        return {"a"}
    if kind == "park_w" or (kind == "d13" and p["b"] == 0):
        return {"b"}
    return set()


def surface_start(t_end: float = 30.0):
    """``X' = if(X > th, a, b)``, ``Y' = if(X > th, k1, k0)``, from X = x0, Y = 0
    (G9 at the start). At x0 = th the state starts on the surface and settles
    by G9's kind (``g9_kind``): it crosses to O's side at a, slides (X held, Y
    at Filippov's blend), parks on O's or W's branch, or leaves on W's side at
    b. Off th, it takes the branch the condition gives until its flow carries
    it onto th, where it settles the same way.

    A column of x0 or th moves a state on the surface off it, and owes its
    refusal (``_surface_owes``); so do a's and b's on a kind's border. On a
    slide every column has a value, and may be refused by name (D4)."""
    names = ("a", "b", "k0", "k1", "x0", "th")

    def path(p):
        xs, ys = _D.var(p, "x0"), _D(0.0)
        return _surface_pieces(p, _D(0.0), xs, ys)

    def fn(p, t, side):
        xp, yp, _, _ = path(p)
        X, cx = _linear(t, side, xp, names)
        Y, cy = _linear(t, side, yp, names)
        # At t = 0 itself the state is the start, X = x0, whatever it settles
        # into after: on a slide dX/dx0 is 1 there and 0 at any later time.
        start = np.asarray(t, dtype=float) == 0.0
        X, Y = np.where(start, p["x0"], X), np.where(start, 0.0, Y)
        for q in names:
            cx[q] = np.where(start, float(q == "x0"), cx[q])
            cy[q] = np.where(start, 0.0, cy[q])
        cols = {("X()", q): cx[q] for q in names}
        cols.update({("Y()", q): cy[q] for q in names})
        return {"X()": X, "Y()": Y}, cols

    def kind_at_start(p):
        return g9_kind(p["a"], p["b"]) if p["x0"] == p["th"] else None

    def owes(p, sens):
        kind = kind_at_start(p)
        return _surface_owes(kind, {"x0", "th"} | _border(p, kind), sens)

    def permits(p, sens):
        if sens and path(p)[2] == "slide":
            return Permitted(
                "a slide, whose columns an engine may refuse by name until it computes them (D4)",
                SLIDE_REFUSAL,
                match=SLIDE_MATCH,
            )
        return None

    def crossings(p):
        _, _, _, t1 = path(p)
        return () if t1 is None or not 0 < t1.v < t_end else (t1.v,)

    return ClosedForm(fn, crossings, owes=owes, permits=permits)


def surface_event(t_end: float = 30.0, x_init: float = 1.0):
    """``surface_start``'s flows from X = ``x_init`` (below th), with an event
    at ``time >= te`` that sets X = xr: before te, X = x_init + b*t and Y =
    k0*t (X stays below th: the rows keep ``x_init + b*te < th``); from te, the
    path ``surface_start`` takes from X = xr. At xr = th the event leaves the
    state on its surface, and G9's kind decides (gap 7 is ``cross``: its flows
    carry it across; gap 3's D13 is ``d13``). A column of xr or th moves it
    off, and owes its refusal as at the start; te's moves only when it lands."""
    names = ("a", "b", "k0", "k1", "te", "xr", "th")

    def path(p):
        b, k0, te = _D.var(p, "b"), _D.var(p, "k0"), _D.var(p, "te")
        if not x_init + p["b"] * p["te"] < p["th"]:
            raise ValueError("X must stay below th until the event")
        xp, yp, kind, t1 = _surface_pieces(p, te, _D.var(p, "xr"), k0 * te)
        return [(_D(0.0), _D(x_init), b), *xp], [(_D(0.0), _D(0.0), k0), *yp], kind, t1

    def fn(p, t, side):
        xp, yp, _, _ = path(p)
        X, cx = _linear(t, side, xp, names)
        Y, cy = _linear(t, side, yp, names)
        cols = {("X", q): cx[q] for q in names}
        cols.update({("Y", q): cy[q] for q in names})
        return {"X": X, "Y": Y}, cols

    def kind_on_landing(p):
        return g9_kind(p["a"], p["b"]) if p["xr"] == p["th"] else None

    def owes(p, sens):
        kind = kind_on_landing(p)
        return _surface_owes(kind, {"xr", "th"} | _border(p, kind), sens)

    def permits(p, sens):
        if sens and path(p)[2] == "slide":
            return Permitted(
                "a slide, whose columns an engine may refuse by name until it computes them (D4)",
                SLIDE_REFUSAL,
                match=SLIDE_MATCH,
            )
        return None

    def crossings(p):
        _, _, _, t1 = path(p)
        out = {p["te"]}
        if t1 is not None and 0 < t1.v < t_end:
            out.add(t1.v)
        return tuple(sorted(out))

    return ClosedForm(fn, crossings, owes=owes, permits=permits)


def _ramp(rate0: _D, changes: list[tuple[_D, _D]]) -> list[Piece]:
    """The pieces of ``int_0^t rate``, from 0 at rate ``rate0``, the rate
    changing to each ``(time, rate)`` in turn (times in order; a tie keeps the
    order given, which a tie's owed refusal makes moot for its columns)."""
    pieces = [(_D(0.0), _D(0.0), rate0)]
    for tau, r in changes:
        t0, A, B = pieces[-1]
        pieces.append((tau, A + B * (tau - t0), r))
    return pieces


# ── G9: two switches located together ───────────────────────────────────────

#: The most crossings ``joint_pair`` follows before it calls the path
#: chattering and refuses.
JOINT_MAX = 16


def joint_pair(t_end: float = 5.0):
    """``X' = if(Z > c2, p, 1)``, ``Z' = if(X > c1, q, 1)`` from X = Z = 0:
    each species' flow reads the other's switch. At c1 = c2 both reach their
    thresholds at t = c1, one instant, and the two are classified together
    (G9): each switch's flows are read with the other on the branch the rule
    gives it, so ``s1 = [X' > 0]`` and ``s2 = [Z' > 0]`` with X' read at s2 and
    Z' at s1. The rows take (p, q) where that has one solution: (-2, 0.5) gives
    (W, O), X turning back at p while Z goes on at 1, where reading each switch
    with the other on its old branch would flip both. Off the tie each crossing
    is taken alone. A column of c1 or c2 at the tie moves one crossing past the
    other, and owes its refusal (D12); p's and q's have values."""
    names = ("c1", "c2", "p", "q")

    def path(pv: dict):
        P = {q_: _D.var(pv, q_) for q_ in names}
        one = _D(1.0)

        def flows(s1, s2):
            return (P["p"] if s2 else one), (P["q"] if s1 else one)

        t, X, Z = _D(0.0), _D(0.0), _D(0.0)
        s1 = s2 = False
        if not (pv["c1"] > 0 and pv["c2"] > 0):
            raise ValueError("both thresholds must lie above the start")

        def reach(t, v, c, f, s):
            # The time a species reaches its threshold moving toward it.
            if (not s and f.v > 0) or (s and f.v < 0):
                return t + (c - v) / f
            return None

        xp, zp, cross, tie = [], [], [], False
        for _ in range(JOINT_MAX):
            fX, fZ = flows(s1, s2)
            xp.append((t, X, fX))
            zp.append((t, Z, fZ))
            tx, tz = reach(t, X, P["c1"], fX, s1), reach(t, Z, P["c2"], fZ, s2)
            hits = [h for h in (tx, tz) if h is not None and h.v <= t_end]
            if not hits:
                return xp, zp, cross, tie
            tn = min(hits, key=lambda h: h.v)
            both = tx is not None and tz is not None and _near(tx.v, tz.v)
            X, Z, t = X + fX * (tn - t), Z + fZ * (tn - t), tn
            cross.append(t.v)
            if both:
                tie = True
                X, Z = P["c1"], P["c2"]
                sols = [
                    (a, b)
                    for a in (False, True)
                    for b in (False, True)
                    if a == (flows(a, b)[0].v > 0) and b == (flows(a, b)[1].v > 0)
                ]
                if len(sols) != 1 or 0 in (flows(*sols[0])[0].v, flows(*sols[0])[1].v):
                    raise ReferenceUnavailable(
                        f"the joint classification at t = {t.v} has {len(sols)} solutions"
                    )
                s1, s2 = sols[0]
            elif tn is tx:
                X, s1 = P["c1"], fX.v > 0
            else:
                Z, s2 = P["c2"], fZ.v > 0
        raise ReferenceUnavailable(f"more than {JOINT_MAX} crossings")

    def fn(pv, t, side):
        xp, zp, _, _ = path(pv)
        X, cx = _linear(t, side, xp, names)
        Z, cz = _linear(t, side, zp, names)
        cols = {("X()", q_): cx[q_] for q_ in names}
        cols.update({("Z()", q_): cz[q_] for q_ in names})
        return {"X()": X, "Z()": Z}, cols

    def owes(pv, sens):
        hit = {"c1", "c2"} & set(sens)
        if hit and path(pv)[3]:
            return Owed(
                "both switches are located at one instant, and moving a threshold moves one "
                "crossing past the other, whose order decides the path: no derivative (D12)",
                SURFACE_REFUSAL,
            )
        return None

    def crossings(pv):
        return tuple(sorted(set(path(pv)[2])))

    return ClosedForm(fn, crossings, owes=owes)


def _near(u: float, v: float) -> bool:
    """Two times within ``AT_CROSSING_ULPS``-style roundoff: one instant."""
    return abs(u - v) <= 4 * np.spacing(max(abs(u), abs(v)))


# ── D11: time conditions with no closed form ───────────────────────────────


def kepler_time(x0: float = 10.0, t_end: float = 30.0):
    """``X -> Y`` at ``if(time() - e*sin(time()) > M, k1, k0)`` from X = x0:
    the condition crosses once, at Kepler's equation's root ``t* - e*sin(t*) =
    M``, which has no closed form; ``t - e*sin(t)`` rises monotonically for |e| <
    1, so a pass can bracket the root and solve it before the run (D11 (b)).
    t* is taken at 30 digits; ``dt*/de = sin(t*)/(1 - e*cos(t*))`` and
    ``dt*/dM = 1/(1 - e*cos(t*))``."""
    import mpmath

    names = ("e", "M", "k0", "k1")

    def tstar(p):
        e, M = p["e"], p["M"]
        if not abs(e) < 1:
            raise ValueError(f"|e| = {abs(e)} must be under 1, where t - e*sin(t) rises")
        with mpmath.workdps(30):
            E, MM = mpmath.mpf(e), mpmath.mpf(M)
            r = float(mpmath.findroot(lambda s: s - E * mpmath.sin(s) - MM, MM))
        return _implicit(r, 1 - e * math.cos(r), {"e": -math.sin(r), "M": -1.0})

    def fn(p, t, side):
        k0, k1 = _D.var(p, "k0"), _D.var(p, "k1")
        E = _ramp(k0, [(tstar(p), k1)])
        X, Y, cx, cy = _exp_decay(t, side, E, x0, names)
        cols = {("X()", q): cx[q] for q in names}
        cols.update({("Y()", q): cy[q] for q in names})
        return {"X()": X, "Y()": Y}, cols

    def crossings(p):
        ts = tstar(p).v
        return (ts,) if 0 < ts < t_end else ()

    return ClosedForm(fn, crossings)


#: ``quasi_time``'s scan step. Two roots inside one cell of it put g within
#: ``max|g''|*h^2/2`` of 0 at both of the cell's samples, ``max|g''| = 1 + w^2``,
#: so where every sample beside an extremum lies twice that from 0, none can
#: hide between samples.
QUASI_SCAN = 1e-3


def quasi_time(x0: float = 10.0, t_end: float = 30.0):
    """``X -> Y`` at ``if(sin(time()) + sin(w*time()) > c, k1, k0)`` from X =
    x0, w irrational: a quasi-periodic condition, neither periodic nor monotone,
    so a pass cannot bracket its crossings and they are roots on t (D11 (a)).
    The reference finds every one by a scan fine enough that no pair can hide
    (``QUASI_SCAN``, and the margin it checks), each refined at 30 digits. With ``g = sin(t) + sin(w*t) -
    c``, each crossing moves by ``dt/dc = 1/g'`` and ``dt/dw = -t*cos(w*t)/g'``."""
    import mpmath

    names = ("c", "w", "k0", "k1")

    @functools.lru_cache(maxsize=64)
    def roots(c: float, w: float) -> tuple[float, ...]:
        n = int(round(t_end / QUASI_SCAN))
        ts = np.linspace(0.0, t_end, n + 1)
        g = np.sin(ts) + np.sin(w * ts) - c
        dg = np.cos(ts) + w * np.cos(w * ts)
        ext = np.nonzero(np.sign(dg[:-1]) != np.sign(dg[1:]))[0]
        margin = (1 + w * w) * QUASI_SCAN**2
        beside = np.concatenate([g[ext], g[ext + 1], g[:1]])
        if np.any(np.abs(beside) < margin):
            raise ReferenceUnavailable("the condition comes within the scan's margin of 0")
        cells = np.nonzero((g[:-1] > 0) != (g[1:] > 0))[0]
        out = []
        with mpmath.workdps(30):
            C, W = mpmath.mpf(c), mpmath.mpf(w)
            for i in cells:
                lo, hi = mpmath.mpf(float(ts[i])), mpmath.mpf(float(ts[i + 1]))
                r = mpmath.findroot(
                    lambda s: mpmath.sin(s) + mpmath.sin(W * s) - C, (lo, hi), solver="anderson"
                )
                out.append(float(r))
        return tuple(out)

    def cross(p):
        c, w = p["c"], p["w"]
        return [
            _implicit(r, math.cos(r) + w * math.cos(w * r), {"c": -1.0, "w": r * math.cos(w * r)})
            for r in roots(c, w)
        ]

    def fn(p, t, side):
        k0, k1 = _D.var(p, "k0"), _D.var(p, "k1")
        on = p["c"] < 0.0  # g(0) = -c
        start = k1 if on else k0
        changes = []
        for r in cross(p):
            on = not on
            changes.append((r, k1 if on else k0))
        E = _ramp(start, changes)
        X, Y, cx, cy = _exp_decay(t, side, E, x0, names)
        cols = {("X()", q): cx[q] for q in names}
        cols.update({("Y()", q): cy[q] for q in names})
        return {"X()": X, "Y()": Y}, cols

    return ClosedForm(fn, lambda p: tuple(r.v for r in cross(p)))


# ── G7: a state switch on one instant with an event, or with a time switch ──
#
# X decays from x0 at k, so it falls through th at t* = ln(x0/th)/k, a state
# crossing located only to the run's own accuracy. The rows place the event or
# the time switch exactly on t* (a derived parameter), or well apart from it.


def _decay_cross(p: dict, x0: float) -> _D:
    """t* = ln(x0/th)/k, where X = x0*exp(-k*t) falls through th."""
    k, th = _D.var(p, "k"), _D.var(p, "th")
    return (math.log(x0) - _dlog(th)) / k


def _decay(p: dict, t, x0: float, name: str) -> tuple[dict, dict]:
    X = x0 * np.exp(-p["k"] * t)
    return {name: X}, {(name, "k"): -t * X}


#: How near an instant a state crossing may fall, relatively, for the columns
#: whose order it decides to be refused by name (D15, #2046 part 3's decision): far
#: wider than any band of the run's own tolerance the suite sweeps (main's,
#: measured at t* = 4.58, reaches 1e-5 at rtol 1e-6 and 2e-8 to 5e-8 at 1e-8,
#: from 100 times the run's tolerance on the residual), and far narrower than a
#: time unit. The band itself is
#: #1917's table's to set; inside this one a refusal is permitted at every rtol,
#: and a column returned must be the true order's.
TIE_BAND = 1e-4


def _in_tie_band(ts: float, at: float) -> bool:
    """A state crossing at ``ts`` within ``TIE_BAND`` of the instant ``at``,
    relatively, but not on it."""
    return not _near(ts, at) and abs(ts - at) <= TIE_BAND * max(1.0, abs(at))


def state_event_tie(x0: float = 10.0):
    """#945's shape on a state that is no clock: X decays through th at t*, W
    grows at ``q*Z`` while ``X < th``, and an event at ``time >= tau`` sets Z =
    r*Z. ``W = q*((min(t, tau) - t*)+ + r*(t - max(tau, t*))+)``. At tau = t*
    the order of the two decides W's columns: from above dW/dtau is q*(1 - r),
    from below 0, so a column of tau, or of k or th (which move t*), owes its
    refusal (D12). q's and r's have values, and so does every column off the
    tie."""
    names = ("k", "th", "q", "r", "tau")

    def parts(p):
        ts, tau = _decay_cross(p, x0), _D.var(p, "tau")
        q, r = _D.var(p, "q"), _D.var(p, "r")
        if tau.v < ts.v:
            return _ramp(_D(0.0), [(tau, _D(0.0)), (ts, q * r)]), ts, tau
        return _ramp(_D(0.0), [(ts, q), (tau, q * r)]), ts, tau

    def fn(p, t, side):
        pieces, ts, tau = parts(p)
        W, cw = _linear(t, side, pieces, names)
        sp, cols = _decay(p, t, x0, "X")
        # The event's row owes its right-hand limit (D1 (a)); at the tie the
        # row's two limits are the state crossing's, the event applied on each.
        ie = past(t, tau.v, "right" if _near(ts.v, tau.v) else side, ulps=0)
        Z = np.where(ie, p["r"], 1.0)
        zero = np.zeros_like(t)
        cols.update({("X", q): zero for q in names if q != "k"})
        cols.update({("Z", q): zero for q in names})
        cols[("Z", "r")] = np.where(ie, 1.0, 0.0)
        cols.update({("W", q): cw[q] for q in names})
        return {**sp, "Z": Z, "W": W}, cols

    def owes(p, sens):
        hit = {"tau", "k", "th"} & set(sens)
        _, ts, tau = parts(p)
        if hit and p["r"] != 1 and _near(ts.v, tau.v):
            return Owed(
                "the event and the state crossing share their instant, and their order decides "
                f"W: no derivative in {', '.join(sorted(hit))} (D12)",
                SURFACE_REFUSAL,
            )
        return None

    def permits(p, sens):
        hit = {"tau", "k", "th"} & set(sens)
        _, ts, tau = parts(p)
        if hit and p["r"] != 1 and _in_tie_band(ts.v, tau.v):
            return Permitted(
                "the state crossing falls within the run's own accuracy of the event's "
                "instant, so the run may not know their order, which decides W's columns of "
                f"{', '.join(sorted(hit))}: a refusal is permitted, a wrong order never "
                "(#2046's near tie)",
                TIE_REFUSAL,
            )
        return None

    def crossings(p):
        _, ts, tau = parts(p)
        return tuple(sorted({ts.v, tau.v}))

    return ClosedForm(fn, crossings, owes=owes, permits=permits)


def state_time(product: bool, x0: float = 10.0):
    """#946's shape on a state that is no clock: X decays through th at t*, U
    grows at k2 once ``time() > thr``, and V at k3 once ``X < th`` (``product``
    False: the two in separate rate laws) or once both hold (``product``: their
    product in one). Additive, the order of the two at thr = t* does not matter
    and every column is owed (G7, as ``coincident_sum``); as a product, V's
    column of thr is -k3 from above and 0 from below, so a column of thr, k or th
    owes its refusal there (D12)."""
    names = ("k", "th", "thr", "k2", "k3")

    def parts(p):
        ts, thr = _decay_cross(p, x0), _D.var(p, "thr")
        k2, k3 = _D.var(p, "k2"), _D.var(p, "k3")
        U = _ramp(_D(0.0), [(thr, k2)])
        if product:
            on = ts if ts.v >= thr.v else thr
            V = _ramp(_D(0.0), [(on, k3)])
        else:
            V = _ramp(_D(0.0), [(ts, k3)])
        return U, V, ts, thr

    def fn(p, t, side):
        U, V, ts, thr = parts(p)
        # A row on a time crossing owes its right-hand limit (D1 (a)); one on a
        # state crossing may give either (D1). At the tie both are on one row,
        # so its two limits are the state crossing's, with the time switch's
        # jump taken on each.
        u, cu = _linear(t, "right" if _near(ts.v, thr.v) else side, U, names)
        v, cv = _linear(t, side, V, names)
        sp, cols = _decay(p, t, x0, "X()")
        zero = np.zeros_like(t)
        cols.update({("X()", q): zero for q in names if q != "k"})
        cols.update({("U()", q): cu[q] for q in names})
        cols.update({("V()", q): cv[q] for q in names})
        return {**sp, "U()": u, "V()": v}, cols

    def owes(p, sens):
        hit = {"thr", "k", "th"} & set(sens)
        _, _, ts, thr = parts(p)
        if product and hit and _near(ts.v, thr.v):
            return Owed(
                "the time switch and the state crossing share their instant in one product, "
                f"whose order decides V: no derivative in {', '.join(sorted(hit))} (D12)",
                SURFACE_REFUSAL,
            )
        return None

    def permits(p, sens):
        hit = {"thr", "k", "th"} & set(sens)
        _, _, ts, thr = parts(p)
        if product and hit and _in_tie_band(ts.v, thr.v):
            return Permitted(
                "the state crossing falls within the run's own accuracy of the time switch's "
                "instant, so the run may not know their order, which decides V's columns of "
                f"{', '.join(sorted(hit))}: a refusal is permitted, a wrong order never "
                "(#2046's near tie)",
                TIE_REFUSAL,
            )
        return None

    def crossings(p):
        _, _, ts, thr = parts(p)
        return tuple(sorted({ts.v, thr.v}))

    return ClosedForm(fn, crossings, owes=owes, permits=permits)


# ── G2: a periodic condition on a clock; floor and % of a state ─────────────


def periodic_clock(t_end: float = 10.0):
    """``periodic_window`` on a counter clock: T' = kc from T0, and ``X' =
    c*[sin(w*T) > thr] - kd*X`` from 0. The windows lie at ``T`` in
    ``((a0 + 2*pi*m)/w, (pi - a0 + 2*pi*m)/w)``, ``a0 = asin(thr)``, so in time at
    ``(T - T0)/kc``: a periodic condition whose crossings the clock carries,
    each moved by kc, T0, w and thr. Each window [lo, hi] adds
    ``c*(exp(-kd*(t - min(t, hi))) - exp(-kd*(t - lo)))/kd`` past lo."""
    names = ("c", "kd", "kc", "T0", "w", "thr")

    def windows(p, t_last: float):
        kc, T0, w, thr = (_D.var(p, q) for q in ("kc", "T0", "w", "thr"))
        a0 = thr.apply(math.asin(thr.v), 1 / math.sqrt(1 - thr.v**2))
        out, m = [], 0
        while True:
            lo = ((a0 + 2 * math.pi * m) / w - T0) / kc
            hi = ((math.pi - a0 + 2 * math.pi * m) / w - T0) / kc
            m += 1
            if hi.v <= 0:
                continue
            if lo.v >= t_last:
                return out
            if lo.v <= 0:
                raise ValueError("a window straddles the start; move T0")
            out.append((lo, hi))

    def fn(p, t, side):
        c, kd = p["c"], p["kd"]
        t = np.asarray(t, dtype=float)
        X = np.zeros_like(t)
        cols = {q: np.zeros_like(t) for q in names}

        def G(u):
            return u * np.exp(-kd * u) / kd + np.exp(-kd * u) / kd**2

        for lo, hi in windows(p, float(t.max()) + 1.0 if t.size else 0.0):
            a, b = past(t, lo.v, side), past(t, hi.v, side)
            u = np.where(b, hi.v, t)
            el = np.exp(-kd * (t - lo.v))
            eu = np.exp(-kd * (t - u))
            inc = np.where(a, c * (eu - el) / kd, 0.0)
            X += inc
            cols["kd"] += np.where(a, c * (G(t - lo.v) - G(t - u)), 0.0)
            dlo, dhi = np.where(a, -c * el, 0.0), np.where(b, c * eu, 0.0)
            for q in ("kc", "T0", "w", "thr"):
                cols[q] += dlo * lo.d(q) + dhi * hi.d(q)
        cols["c"] = X / c
        return {"X()": X, "T()": p["T0"] + p["kc"] * t}, {
            **{("X()", q): v for q, v in cols.items()},
            **{("T()", q): np.zeros_like(t) for q in names if q not in ("kc", "T0")},
            ("T()", "kc"): t,
            ("T()", "T0"): np.ones_like(t),
        }

    def crossings(p):
        return tuple(x.v for lo_hi in windows(p, t_end) for x in lo_hi if x.v < t_end)

    return ClosedForm(fn, crossings)


def floor_state(t_end: float = 20.0):
    """``Y' = ky*floor(X)``, X decaying from x0 at k: floor(X) drops by 1 each
    time X falls through an integer n, at ``t_n = ln(x0/n)/k``, a state crossing
    whose rate law jumps by ky (a surface per integer). ``Y = ky*(n0*t - sum of
    (t - t_n)+)``, n0 = floor(x0), x0 not an integer."""
    names = ("k", "x0", "ky")

    def crosses(p):
        x0, k, ky = _D.var(p, "x0"), _D.var(p, "k"), _D.var(p, "ky")
        n0 = math.floor(x0.v)
        if n0 == x0.v:
            raise ValueError("x0 must not be an integer: X would start on a surface")
        out = []
        for n in range(n0, 0, -1):
            tn = (_dlog(x0) - math.log(n)) / k
            if tn.v >= t_end:
                break
            out.append((tn, ky * (n - 1)))
        return ky * n0, out

    def fn(p, t, side):
        r0, ch = crosses(p)
        Y, cy = _linear(t, side, _ramp(r0, ch), names)
        X = p["x0"] * np.exp(-p["k"] * t)
        zero = np.zeros_like(t)
        cols = {("X()", "k"): -t * X, ("X()", "x0"): X / p["x0"], ("X()", "ky"): zero}
        cols.update({("Y()", q): cy[q] for q in names})
        return {"X()": X, "Y()": Y}, cols

    return ClosedForm(fn, lambda p: tuple(tn.v for tn, _ in crosses(p)[1]))


def mod_state(t_end: float = 20.0):
    """``Y' = if(X % 1 < 0.5, ky, 0)``, X decaying from x0 at k: Y grows while
    X lies in (n, n + 1/2). Falling through n + 1/2 turns it on, falling through
    n turns it off (``X % 1`` jumps from 0 to near 1 there): a surface per half
    integer, each at ``ln(x0/v)/k``. ``x0 % 1`` must not be 0 or 1/2."""
    names = ("k", "x0", "ky")

    def crosses(p):
        x0, k, ky = _D.var(p, "x0"), _D.var(p, "k"), _D.var(p, "ky")
        frac = x0.v % 1
        if frac in (0.0, 0.5):
            raise ValueError("x0 must not start on a surface")
        on = frac < 0.5
        r0 = ky if on else _D(0.0)
        levels = sorted(
            (v for n in range(math.floor(x0.v) + 1) for v in (n + 0.5, float(n)) if 0 < v < x0.v),
            reverse=True,
        )
        out = []
        for v in levels:
            tv = (_dlog(x0) - math.log(v)) / k
            if tv.v >= t_end:
                break
            on = v % 1 == 0.5
            out.append((tv, ky if on else _D(0.0)))
        return r0, out

    def fn(p, t, side):
        r0, ch = crosses(p)
        Y, cy = _linear(t, side, _ramp(r0, ch), names)
        X = p["x0"] * np.exp(-p["k"] * t)
        zero = np.zeros_like(t)
        cols = {("X()", "k"): -t * X, ("X()", "x0"): X / p["x0"], ("X()", "ky"): zero}
        cols.update({("Y()", q): cy[q] for q in names})
        return {"X()": X, "Y()": Y}, cols

    return ClosedForm(fn, lambda p: tuple(tv.v for tv, _ in crosses(p)[1]))


# ── #2046 part 3: many switches, Zeno on a state switch, a joint corner ─────


def many_switches(n: int):
    """N independent copies of one step switch (#2046's gap 12, #1781's "many
    switches" risk): ``X_i -> 0`` at k from ``x0*exp(s*i/n)``, and ``0 -> Y_i``
    at k1 once ``X_i < th``, so copy i crosses at ``t_i = (ln(x0/th) +
    s*i/n)/k``: spread evenly over ``s*(n - 1)/(n*k)`` at s > 0, and all at one
    instant at s = 0, one batch of n crossings. ``Y_i = k1*(t - t_i)`` past t_i, so the
    columns of k and th, which move every crossing, are ``k1*t_i/k`` and
    ``k1/(k*th)`` there; k1's is ``t - t_i``."""

    def times(p):
        return (math.log(p["x0"] / p["th"]) + p["s"] * np.arange(n) / n) / p["k"]

    def fn(p, t, side):
        t = np.asarray(t, dtype=float)
        k, th, k1 = p["k"], p["th"], p["k1"]
        zero = np.zeros_like(t)
        sp, cols = {}, {}
        for i, ti in enumerate(times(p)):
            X = p["x0"] * math.exp(p["s"] * i / n) * np.exp(-k * t)
            on = past(t, float(ti), side)
            sp[f"X{i}()"], sp[f"Y{i}()"] = X, np.where(on, k1 * (t - ti), 0.0)
            cols.update(
                {
                    (f"X{i}()", "k"): -t * X,
                    (f"X{i}()", "th"): zero,
                    (f"X{i}()", "k1"): zero,
                    (f"Y{i}()", "k"): np.where(on, k1 * ti / k, 0.0),
                    (f"Y{i}()", "th"): np.where(on, k1 / (k * th), 0.0),
                    (f"Y{i}()", "k1"): np.where(on, t - ti, 0.0),
                }
            )
        return sp, cols

    return ClosedForm(fn, lambda p: tuple(sorted(set(map(float, times(p))))))


def _twist(p: dict) -> tuple[list[float], float]:
    """The twisting oscillator's crossings and the instant they accumulate at:
    ``x'' = -a*sign(x) - b*sign(x')``, a > b > 0, from x = x0 > 0 and x' = v0 >
    0. Each half turn, x' meets 0 at x's peak or trough, and x meets 0 at a
    speed q = sqrt((a - b)/(a + b)) times its last, so the gaps shrink
    geometrically by q and the crossings accumulate at t_inf. Listed until a
    gap falls under 1e-13 of t_inf, past a double's resolution of the time."""
    a, b, x0, v0 = p["a"], p["b"], p["x0"], p["v0"]
    if not (a > b > 0 and x0 > 0 and v0 > 0):
        raise ValueError(f"the twisting oscillator needs a > b > 0, x0 > 0, v0 > 0, not {p}")
    q = math.sqrt((a - b) / (a + b))
    t = v0 / (a + b)  # x' meets 0 at x's first peak
    out = [t]
    t += math.sqrt(2 * (x0 + v0 * v0 / (2 * (a + b))) / (a - b))  # x meets 0 at speed u
    out.append(t)
    u = math.sqrt(2 * (a - b) * (x0 + v0 * v0 / (2 * (a + b))))
    t_inf = t + u * (1 / (a + b) + q / (a - b)) / (1 - q)
    while True:
        for gap in (u / (a + b), u * q / (a - b)):
            if gap < 1e-13 * t_inf:
                return out, t_inf
            t += gap
            out.append(t)
        u *= q


def twisting_tinf(p: dict) -> float:
    """When the twisting oscillator's crossings accumulate (``_twist``)."""
    return _twist(p)[1]


def twisting():
    """The twisting oscillator (#2046's Zeno on a state switch): ``P' = Q - cQ``
    and ``Q' = -a*sign(P - cP) - b*sign(Q - cQ)``, x = P - cP and x' = Q - cQ
    shifted so the species stay positive. Its crossings of both surfaces come
    geometrically faster, each gap q = sqrt((a - b)/(a + b)) times the last of
    its kind (the gap two before it), and accumulate at t_inf (``_twist``), past which the
    state rests at the origin. A window that reaches t_inf owes D6's refusal,
    ``solver.chattering``: Zeno behaviour on a state switch, with gaps that
    shrink geometrically (D6 (b)'s first clause). Every window reaches it, since
    K and the floor are #1917's to set: a window that ended short of t_inf would
    owe a value or the refusal by them."""

    def fn(p, t, side):
        raise ReferenceUnavailable("crossings that accumulate at t_inf have no answer (D6)")

    def owes(p, sens):
        return Owed(
            "the state's crossings of both surfaces accumulate at t_inf, each gap a fixed "
            "fraction of the last: Zeno behaviour on a state switch (D6)",
            "SimulationError",
            CHATTERING_CODE,
        )

    return ClosedForm(fn, lambda p: tuple(_twist(p)[0]), owes=owes)


#: The code a run owes where two switches located together have more than one
#: joint classification (D16, #2046 part 3's decision, as D5 refuses two slides'
#: joint branch).
BRANCH_NOT_UNIQUE_CODE = "solver.branch_not_unique"


def joint_corner():
    """``joint_pair``'s model where both p and q are negative and c1 = c2: X and
    Z reach their thresholds together, at t = c1, and reading each switch with
    the other on the branch the rule gives has two solutions, X on and Z back,
    or Z on and X back (and a third, both held at the corner, Filippov's slide
    on both surfaces). The condition as written reads both below, whose flows
    carry both across, so it picks none. The model's answer is not unique, and
    every point owes a refusal by name: a ``SimulationError`` with the code
    ``solver.branch_not_unique``, naming both switches and the instant."""

    def check(p):
        if not (p["p"] < 0 and p["q"] < 0 and p["c1"] == p["c2"] > 0):
            raise ValueError(f"joint_corner needs p, q < 0 and c1 = c2 > 0, not {p}")

    def fn(p, t, side):
        raise ReferenceUnavailable("two joint classifications leave the corner: no one answer")

    def owes(p, sens):
        check(p)
        return Owed(
            "both switches are located at one instant, and their joint classification has two "
            "solutions: no one answer (D16, as D5 for two slides' joint branch)",
            "SimulationError",
            BRANCH_NOT_UNIQUE_CODE,
        )

    def crossings(p):
        check(p)
        return (p["c1"],)

    return ClosedForm(fn, crossings, owes=owes)


# ── #2071 (D14): a pair of crossings inside one step ────────────────────────


def _dsqrt(x: _D) -> _D:
    r = math.sqrt(x.v)
    return x.apply(r, 0.5 / r)


def _dacos(x: _D) -> _D:
    return x.apply(math.acos(x.v), -1.0 / math.sqrt(1.0 - x.v**2))


def _datan2(y: _D, x: _D) -> _D:
    """``atan2(y, x)`` and its derivatives."""
    r2 = x.v**2 + y.v**2
    return _D(math.atan2(y.v, x.v), {q: (x.v * y.d(q) - y.v * x.d(q)) / r2 for q in {*x.g, *y.g}})


#: ``band_oscillator``'s parameters.
BAND_NAMES = ("m", "w", "c1", "c2", "k", "X0", "V0")


def band_windows(p: dict, t_last: float) -> list[tuple[_D, _D]]:
    """The times ``band_oscillator``'s X lies in the band (c1, c2), as
    (opening, closing) pairs of ``_D``, up to the first that opens past
    ``t_last``. With ``a = X0 - m`` and ``s = V0 - m``, ``X = m + A*cos(theta)``,
    ``theta = w*t - psi``, ``A = sqrt(a^2 + s^2)`` and ``psi = atan2(s, a)``. X
    falls through the band while theta runs from ``acos((c2 - m)/A)`` to
    ``acos((c1 - m)/A)``, and rises through it from ``2*pi`` less the second to
    ``2*pi`` less the first, once a period each."""
    m, w = _D.var(p, "m"), _D.var(p, "w")
    a, s = _D.var(p, "X0") - m, _D.var(p, "V0") - m
    amp = _dsqrt(a * a + s * s)
    psi = _datan2(s, a)
    u1, u2 = (_D.var(p, "c1") - m) / amp, (_D.var(p, "c2") - m) / amp
    if not -1.0 < u1.v < u2.v < 1.0:
        raise ValueError("the band (c1, c2) must lie inside the oscillation, c1 < c2")
    top, bottom = _dacos(u2), _dacos(u1)  # theta where X is at c2, and at c1, falling
    shapes = ((top, bottom), (2 * math.pi - bottom, 2 * math.pi - top))
    out = []
    n = math.floor(-psi.v / (2 * math.pi)) - 1
    while True:
        for lo_angle, hi_angle in shapes:
            lo = (lo_angle + 2 * math.pi * n + psi) / w
            hi = (hi_angle + 2 * math.pi * n + psi) / w
            if hi.v <= 0:
                continue
            if lo.v <= 0:
                raise ValueError("a window straddles the start; move X0 or V0")
            if lo.v >= t_last:
                return out
            out.append((lo, hi))
        n += 1


def band_oscillator(species=("X()", "V()", "Y()"), count: bool = False, t_end: float = 30.0):
    """#2071's case: a harmonic oscillator about m, ``X' = w*(V - m)`` and
    ``V' = -w*(X - m)`` from (X0, V0), and a third species that reads whether X
    lies in the band (c1, c2), as one product, ``(X - c1)*(c2 - X) > 0``. Each
    time X runs through the band that product crosses 0 twice, a window as
    narrow as ``(c2 - c1)/(A*w)`` at the band's middle, where X is fastest. With
    ``count`` False the species grows at k inside each window, so it is k times
    the time X has spent in the band; with ``count`` True it is the number of
    windows opened, an event that adds 1 as each opens, and its columns are 0.
    A window's edges move with every parameter but k (``band_windows``)."""
    sx, sv, sy = species

    def fn(p, t, side):
        t = np.asarray(t, dtype=float)
        m, w, k = p["m"], p["w"], p["k"]
        a, s = p["X0"] - m, p["V0"] - m
        cos, sin = np.cos(w * t), np.sin(w * t)
        zero = np.zeros_like(t)
        cols = {(sp, q): zero for sp in (sx, sv) for q in ("c1", "c2", "k")}
        cols.update(
            {
                (sx, "m"): 1 - cos - sin,
                (sx, "X0"): cos,
                (sx, "V0"): sin,
                (sx, "w"): t * (s * cos - a * sin),
                (sv, "m"): 1 - cos + sin,
                (sv, "X0"): -sin,
                (sv, "V0"): cos,
                (sv, "w"): -t * (s * sin + a * cos),
            }
        )
        Y = np.zeros_like(t)
        cy = {q: np.zeros_like(t) for q in BAND_NAMES}
        for lo, hi in band_windows(p, float(t.max()) + 1.0 if t.size else 0.0):
            on, off = past(t, lo.v, side), past(t, hi.v, side)
            if count:
                Y += np.where(on, 1.0, 0.0)
                continue
            Y += np.where(on, k * (np.where(off, hi.v, t) - lo.v), 0.0)
            for q in BAND_NAMES:
                cy[q] += np.where(on, k * (np.where(off, hi.d(q), 0.0) - lo.d(q)), 0.0)
        if not count:
            cy["k"] = Y / k
        cols.update({(sy, q): v for q, v in cy.items()})
        return {sx: m + a * cos + s * sin, sv: m + s * cos - a * sin, sy: Y}, cols

    def crossings(p):
        edges = band_windows(p, t_end)
        return tuple(
            x.v for lo, hi in edges for x in ((lo,) if count else (lo, hi)) if x.v < t_end
        )

    return ClosedForm(fn, crossings)
