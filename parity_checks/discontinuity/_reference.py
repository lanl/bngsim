"""What a reference gives, and the two simplest kinds (issue #1912).

Every reference answers ``solve(params, t_span, times, observe, sens)`` with
a ``Solution``: the observed species and their sensitivity columns at those
times, each as a band ``[lo, hi]`` (a point reference has ``lo == hi``; a
validated enclosure does not), the crossing times, and the reference's own
accuracy floor.

**Both sides of a crossing.** At a crossing time the columns jump (and a
species does at an event), so the value of a sample taken exactly there depends
on which side is reported. Each solution gives both limits at such a time,
``*_left`` and the plain fields (the right-hand limit). The contract (D1) owes
the right-hand one where the crossing's instant is known to the bit, and
accepts either where the run locates the crossing itself; the judge records
which one bngsim gave. Away from a crossing the two are the same.

**Independence.** No reference imports bngsim (a frame test checks this in
a clean interpreter), and bngsim must never import one: the phase-3 engine's
saltation code in particular must not reuse ``_branchwise.saltation``, or the
reference would stop being a second opinion.

The kinds:

* ``ClosedForm`` (here): formulas written by hand, evaluated live. Events
  are written into them too: a species an event resets jumps at the event's
  time, read through ``past()`` like any other indicator, so both of its limits
  are there.
* ``Limit`` (here): a steady state written by hand, for ``SteadyState`` grids.
* ``Branchwise`` (``_branchwise.py``): the case's spec integrated one smooth
  branch at a time at 30 digits, with crossings located on each branch.
* ``Frozen`` (``_frozen.py``): committed enclosures from validated
  integrators (CAPD, Ariadne), recorded offline.
* ``NoReference`` (here): no reference exists yet; only invariants and an
  expected refusal are checked.

**A refusal owed.** Where a column has no derivative (the run's answer jumps
as the parameter crosses a value, or has a kink there), or a run has no answer
the contract owes (D6's Zeno behaviour, D8's branch not finite on its own
surface), no number is right, and the run owes a typed refusal. A
``ClosedForm`` says where with ``owes``, an ``Owed`` naming the refusal by its
class name, since no reference imports bngsim, and, where that class is a plain
``SimulationError``, by the stable code it must carry (``Owed.code``, #2046);
the driver resolves the name and holds the run to both.

**A refusal permitted.** Where a column has a value but the run may decline
it (``Permitted``, #1915): an instant an ulp from a tie whose columns have none
there, or, later, a slide, which #1781 lets an engine refuse by name. Such a
point passes when the run raises that refusal, and its row says so in its
subclass (``refused:<class>``), so the nightly sees a run that stops refusing,
or starts. An answer is judged as at any other point.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

#: A sample within this many ulps of a crossing time is taken to be at it.
AT_CROSSING_ULPS = 4
#: The relative accuracy, against a column's peak, of a formula evaluated in
#: doubles: a few roundings of an exponential of an exposure. The seed cases'
#: closed forms agree with the 30-digit branchwise reference to about 2e-16.
CLOSED_FORM_FLOOR = 1e-15
#: The uniform times a window peak is scanned at, beside both limits at every
#: crossing (``window_peak``).
PEAK_SCAN = 2001
#: The refusal a column owes where it has no derivative, unless said otherwise:
#: bngsim's base class of every sensitivity refusal.
SENSITIVITY_REFUSAL = "SensitivityUnsupportedError"


class ReferenceUnavailable(RuntimeError):
    """The reference cannot answer at this point (a sliding surface, a stale
    record, an unrecorded time). The row is REFERENCE_FAILED, not a finding."""


@dataclass
class Band:
    """``lo <= true value <= hi``, elementwise."""

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def point(cls, a) -> Band:
        a = np.asarray(a, dtype=float)
        return cls(a, a)

    @property
    def shape(self):
        return self.lo.shape

    def distance(self, x) -> np.ndarray:
        """How far ``x`` lies outside the band (0 inside); inf where either is
        not finite."""
        x = np.asarray(x, dtype=float)
        d = np.maximum(np.maximum(self.lo - x, x - self.hi), 0.0)
        ok = np.isfinite(x) & np.isfinite(self.lo) & np.isfinite(self.hi)
        return np.where(ok, d, np.inf)

    def magnitude(self) -> np.ndarray:
        return np.maximum(np.abs(self.lo), np.abs(self.hi))


@dataclass
class Solution:
    """A reference at the run's sample times.

    ``species``: (n_t, n_obs); ``sens``: (n_t, n_obs, n_cols) or None. The
    plain fields are right-hand limits, ``*_left`` the left-hand ones; they
    differ only on the rows ``at_crossing`` marks."""

    times: np.ndarray
    species: Band
    species_left: Band
    sens: Band | None
    sens_left: Band | None
    crossings: tuple[float, ...]
    at_crossing: np.ndarray
    floor: float
    kind: str
    note: str = ""


def at_crossing(times, crossings) -> np.ndarray:
    """Which sample times lie within ``AT_CROSSING_ULPS`` of a crossing."""
    t = np.asarray(times, dtype=float)
    out = np.zeros(t.shape, dtype=bool)
    for c in crossings:
        out |= np.abs(t - float(c)) <= AT_CROSSING_ULPS * np.spacing(abs(float(c)))
    return out


def past(t, t_star: float, side: str, ulps: int = AT_CROSSING_ULPS) -> np.ndarray:
    """``t > t*``, with a time at ``t*`` itself on the side asked for:
    ``"right"`` counts it as past, ``"left"`` does not. A closed form reads
    every indicator through this, so its two limits at a crossing are the two
    sides of that indicator. A time within ``ulps`` of ``t*`` is at it. A model
    whose instants lie a double apart (#1627: 0.3 and 0.1*3) passes 0, so that
    a sample on one of them is not taken to be on the other too."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', not {side!r}")
    t = np.asarray(t, dtype=float)
    near = np.abs(t - t_star) <= ulps * np.spacing(abs(float(t_star)))
    return np.where(near, side == "right", t > t_star)


# ── Closed forms ────────────────────────────────────────────────────────────

#: ``fn(params, t, side) -> (species, columns)``: ``species`` maps a species
#: name to its values at ``t``; ``columns`` maps ``(species, parameter)`` to
#: d(species)/d(parameter). ``side`` is passed to every ``past()``.
ClosedFormFn = Callable[
    [dict, np.ndarray, str], tuple[dict[str, np.ndarray], dict[tuple[str, str], np.ndarray]]
]


@dataclass(frozen=True)
class Owed:
    """No column has a derivative here, or the run has no answer, so the run
    owes a refusal: one of bngsim's exception classes by name, or a class (it
    or a subclass of it). ``code``, where the class alone is too broad (a plain
    ``SimulationError``, as the contract's D6 and D8 owe, #2046), is the stable
    code (``BngsimError.code``) the refusal must carry as well."""

    reason: str
    refusal: str | type = SENSITIVITY_REFUSAL
    code: str = ""


#: ``owes(params, sens) -> Owed | None``: whether a point with these values and
#: columns owes a refusal (``sens`` is ``()`` for a plain run).
OwesFn = Callable[[dict, tuple[str, ...]], "Owed | None"]


@dataclass(frozen=True)
class Permitted:
    """The columns have values here, but the run may refuse them by name:
    one of bngsim's exception classes, or a class (it or a subclass)."""

    reason: str
    refusal: str | type = SENSITIVITY_REFUSAL
    #: Text the refusal's message must hold, where its class alone is too broad
    #: (a refusal that is a plain SimulationError, as #1548's rest is).
    match: str = ""
    #: Whether the values are one-sided derivatives, for the parameter increasing, that a run
    #: must warn of where it returns them (the contract's D20).
    one_sided: bool = False


#: ``permits(params, sens) -> Permitted | None``.
PermitsFn = Callable[[dict, tuple[str, ...]], "Permitted | None"]


@dataclass
class ClosedForm:
    """Formulas written by hand. ``crossings(params)`` lists the crossing
    times, which the grids and the two-sided rows need. ``owes`` says where a
    point owes a refusal instead of a value (``Owed``), and ``permits`` where
    it may refuse one it has (``Permitted``). ``peaks(params)`` lists
    stretches of time where a column may peak away from every crossing (a
    smooth pulse's middle), which ``window_peak`` scans densely."""

    fn: ClosedFormFn
    crossings_fn: Callable[[dict], Sequence[float]]
    floor: float = CLOSED_FORM_FLOOR
    owes: OwesFn | None = None
    peaks_fn: Callable[[dict], Sequence[tuple[float, float]]] | None = None
    permits: PermitsFn | None = None
    kind: str = field(default="closed", init=False)

    def crossings(self, params: dict, t_span) -> tuple[float, ...]:
        t0, t1 = map(float, t_span)
        return tuple(sorted(c for c in map(float, self.crossings_fn(params)) if t0 < c <= t1))

    def owed(self, params: dict, sens: Sequence[str]) -> Owed | None:
        return None if self.owes is None else self.owes(dict(params), tuple(sens))

    def permitted(self, params: dict, sens: Sequence[str]) -> Permitted | None:
        return None if self.permits is None else self.permits(dict(params), tuple(sens))

    def peaks(self, params: dict, t_span) -> tuple[tuple[float, float], ...]:
        """The stretches ``peaks_fn`` names, clipped to the window."""
        if self.peaks_fn is None:
            return ()
        t0, t1 = map(float, t_span)
        out = []
        for lo, hi in self.peaks_fn(dict(params)):
            lo, hi = max(t0, float(lo)), min(t1, float(hi))
            if hi > lo:
                out.append((lo, hi))
        return tuple(out)

    def solve(
        self, params: dict, t_span, times, observe: Sequence[str], sens: Sequence[str]
    ) -> Solution:
        t = np.asarray(times, dtype=float)
        cross = self.crossings(params, t_span)
        sides = {}
        for side in ("left", "right"):
            x, cols = self.fn(dict(params), t, side)
            missing = [s for s in observe if s not in x]
            if missing:
                raise ReferenceUnavailable(f"the closed form gives no value for {missing}")
            sp = np.stack([np.broadcast_to(np.asarray(x[s], float), t.shape) for s in observe], -1)
            if sens:
                gone = [(s, q) for s in observe for q in sens if (s, q) not in cols]
                if gone:
                    raise ReferenceUnavailable(f"the closed form gives no column {gone[0]}")
                se = np.stack(
                    [
                        np.stack(
                            [
                                np.broadcast_to(np.asarray(cols[(s, q)], float), t.shape)
                                for q in sens
                            ],
                            -1,
                        )
                        for s in observe
                    ],
                    -2,
                )
            else:
                se = None
            sides[side] = (sp, se)
        (spl, sel), (spr, ser) = sides["left"], sides["right"]
        return Solution(
            times=t,
            species=Band.point(spr),
            species_left=Band.point(spl),
            sens=None if ser is None else Band.point(ser),
            sens_left=None if sel is None else Band.point(sel),
            crossings=cross,
            at_crossing=at_crossing(t, cross),
            floor=self.floor,
            kind=self.kind,
        )


# ── The peak over the window ────────────────────────────────────────────────


def window_peak(
    ref, params: dict, t_span, observe: Sequence[str], sens: Sequence[str], n: int = PEAK_SCAN
) -> tuple[np.ndarray, np.ndarray | None]:
    """Each column's largest magnitude over the whole window, from the
    reference alone: at ``n`` uniform times, at both limits of every
    crossing, and at ``n`` times across each stretch the reference names as a
    possible peak away from its crossings (``ClosedForm.peaks``). A column
    whose peak lies at a crossing (a triangle's apex, a sawtooth's jump) is
    caught there, however narrow its pulse; a smooth peak is caught to the
    resolution of the scan that covers it, so a smooth pulse narrower than
    the uniform scan (a Gaussian 1e-3 wide) needs its stretch named. Returns
    ``(species (n_obs,), columns (n_obs, n_cols) or None)``."""
    t0, t1 = map(float, t_span)
    cross = [c for c in ref.crossings(params, t_span) if t0 <= c <= t1]
    peaks = getattr(ref, "peaks", None)
    dense = [np.linspace(lo, hi, n) for lo, hi in (peaks(params, t_span) if peaks else ())]
    times = np.unique(np.concatenate([np.linspace(t0, t1, n), np.asarray(cross, float), *dense]))
    sol = ref.solve(params, t_span, times, observe, sens)
    sp = np.maximum(sol.species.magnitude(), sol.species_left.magnitude()).max(axis=0)
    if sol.sens is None:
        return sp, None
    se = np.maximum(sol.sens.magnitude(), sol.sens_left.magnitude()).max(axis=0)
    return sp, se


# ── Steady states ───────────────────────────────────────────────────────────


@dataclass
class Limit:
    """A steady state written by hand, for ``SteadyState`` grids:
    ``fn(params) -> {species: value}``, the state as t goes to infinity. It
    answers at the one "time" a steady-state run reports, infinity. ``owes``
    says where a point owes a refusal instead (``Owed``): Newton's, where the
    branches its root's signs give do not settle (the contract's D9, #2046)."""

    fn: Callable[[dict], dict[str, float]]
    floor: float = CLOSED_FORM_FLOOR
    owes: OwesFn | None = None
    kind: str = field(default="limit", init=False)

    def crossings(self, params: dict, t_span) -> tuple[float, ...]:
        return ()

    def owed(self, params: dict, sens: Sequence[str]) -> Owed | None:
        return self.owes(params, tuple(sens)) if self.owes is not None else None

    def solve(
        self, params: dict, t_span, times, observe: Sequence[str], sens: Sequence[str]
    ) -> Solution:
        if sens:
            raise ReferenceUnavailable("a Limit gives no sensitivity columns")
        x = self.fn(dict(params))
        missing = [s for s in observe if s not in x]
        if missing:
            raise ReferenceUnavailable(f"the limit gives no value for {missing}")
        sp = np.array([[float(x[s]) for s in observe]])
        if not all(math.isfinite(v) for v in sp.ravel()):
            raise ReferenceUnavailable("the limit is not finite")
        return Solution(
            times=np.array([np.inf]),
            species=Band.point(sp),
            species_left=Band.point(sp),
            sens=None,
            sens_left=None,
            crossings=(),
            at_crossing=np.zeros(1, dtype=bool),
            floor=self.floor,
            kind=self.kind,
        )


# ── No reference ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Invariant:
    """A quantity the run must keep whatever its trajectory: ``fn(times,
    species, params)`` returns the residual over time and the scale it is
    judged against (a conserved total, say). ``species`` maps every model
    species name to its column."""

    name: str
    fn: Callable[[np.ndarray, dict[str, np.ndarray], dict], tuple[np.ndarray, float]]


@dataclass
class NoReference:
    """No independent reference exists yet (some slides, #1915). The case
    checks only what can be checked, and says so: invariants, each judged to
    ``k_state·(atol + rtol·scale)``, and a refusal the run must raise, at
    every point (a class, or its name in bngsim, since ``_cases`` imports none
    of bngsim). Never invent a reference to fill the gap."""

    why: str
    invariants: tuple[Invariant, ...] = ()
    expect_refusal: type[BaseException] | str | None = None
    #: The stable code ``expect_refusal`` must carry as well, where its class alone
    #: is too broad (``Owed.code``).
    refusal_code: str = ""
    #: The refusal owed by a point with columns, in place of ``expect_refusal``. On
    #: its own it is owed by those points only: the species can be checked where the
    #: columns have no value.
    columns_refusal: type[BaseException] | str | None = None
    kind: str = field(default="none", init=False)

    def crossings(self, params: dict, t_span) -> tuple[float, ...]:
        return ()

    def owed(self, params: dict, sens: Sequence[str]) -> Owed | None:
        if sens and self.columns_refusal is not None:
            return Owed(self.why, self.columns_refusal)
        if self.expect_refusal is not None:
            return Owed(self.why, self.expect_refusal, self.refusal_code)
        return None

    def check_case(self, case) -> None:
        from _case import CaseError

        if not self.why:
            raise CaseError(f"case {case.name!r}: NoReference must say why there is none")
        if not self.invariants and self.expect_refusal is None and self.columns_refusal is None:
            raise CaseError(f"case {case.name!r}: NoReference checks nothing")
