"""Paths that should give the same answer, run and compared (issue #1257).

A recurring kind of bngsim bug is two code paths that should agree and do not:
a plain run and a sensitivity run recording an event's row on different sides
of it (#1182), the same ``.net`` file under ``LC_NUMERIC=C`` and ``de_DE``
(#1235), KLU and the dense solver on an equality the state sits on (#1254).
Each was found by a one-off probe. This runs those probes for any model.

One model, one plain run (the *base*), and each check against it:

=======================  ========================================  ========================
check                    path                                      reference
=======================  ========================================  ========================
``sens_vs_plain``        the state of a sensitivity run            the base
``ajac_vs_fdjac``        ``jacobian="fd"``                         the base (``"auto"``)
``klu_vs_dense``         ``force_sparse_linear_solver=True``       the base (dense)
``cc_vs_interp``         ``codegen=True``                          ``codegen=False``
``cc_vs_mir``            ``BNGSIM_CODEGEN_JIT=mir``                ``codegen=True`` (cc)
``locale``               the run under a comma-decimal locale      the base, under ``C``
``grid``                 the run at 8x the output points, read     the base
                         at the base's own sample times
``steady_vs_run``        ``steady_state()``                        a run to equilibrium
                                                                   from the same state
``newton_vs_run``        ``steady_state(method="newton")``         the same run
``held_vs_live``         ``switches="live"``                       the base (the held engine)
``held_sens_vs_live``    the sensitivity columns under             the held engine's columns
                         ``switches="live"``
=======================  ========================================  ========================

and three rules for bugs whose answers are right, which no comparison of
answers sees:

* ``sens_runs``: the sensitivity run is refused while the plain run completes
  (#1229 refused a bend for a jump that did not exist). A refusal is
  UNSUPPORTED, not a finding: many are deliberate, by name. The nightly's
  baseline is what makes one a finding, when a model that ran is refused.
* ``sparsity_covers_jacobian``: every entry central differences of the
  right-hand side find nonzero has a slot in ``jacobian_sparsity`` (#1239: KLU
  factored a pattern that missed entries, and still agreed within tolerance).
* ``backend_as_asked``: ``codegen=False`` runs the interpreter, and
  ``codegen=True`` compiled code (#1213: ``codegen=False`` was ignored on MIR
  builds; same answers either way).

The last two run the model again on the engine that was the default before
issue #2060 (``_held_check``). ``held_vs_live`` judges its plain run against
the base, and ``held_sens_vs_live`` its sensitivity columns against the held
engine's, each column of each species on its own scale (the floors
``Result.check_sensitivities`` uses), past how far the held engine's columns
move themselves at a tenfold tighter tolerance. The columns are those of the
parameters a crossing of the model's switches moves, where the two engines
work differently, then the sensitivity checks' own. Columns the held engine
refuses by name are UNSUPPORTED, and the refusal's code is the row's subclass:
a ``NotSupportedError``, a sensitivity refusal, or a branch the integrator
contract lets it refuse. Any other failure of the held engine is an exception,
a finding; what only the previous engine cannot run is a skip.

Each returns a :class:`Verdict`: ``pass``, ``diff`` (a finding, with its size),
``unsupported`` (the path declined by type: not a wrong answer), ``skip`` (the
path does not apply here, said why), ``exception`` (a path raised where the base
ran: a finding; but a solver failure in ``stable``'s reruns marks the model
contested, and one in ``restart``'s run after the stop is not judged against a
base with no reference, :func:`_failed_path`), ``no_base`` (the model does not load or its plain run does
not complete, so there is nothing to compare against: the parity suites own
that) or ``timeout`` (not finished within the model's cap, or a compile past
bngsim's own limit: that row only).

The oracle has to be careful
----------------------------
Every false positive three rounds of triage found came from the checking, not
from bngsim. So a disagreement between two paths counts only past how far the
reference moves by itself at a tenfold tighter tolerance (:func:`own_drift`):
a model that amplifies every difference, a fast oscillator, makes two correct
paths disagree by that much, and so does one path against a tighter self
(``LV``: 3e-6 apart at rtol 1e-12, 76% at 1e-8).

Each species is judged on its own scale, by :meth:`bngsim.Result.check`'s rule
(``bngsim._check``, issue #1887), so a verdict here means what it means in a
user's session. A species' path may differ from its reference by its
allowance, ``max(min(PATH_RTOL_FACTOR·(atol_j + rtol·peak_j),
max(1%·peak_j, atol_j)), 100·atol_j, DRIFT_FACTOR·d_j)``: ``atol_j`` the atol
the run applied to that species (#1420), ``peak_j`` its peak, ``d_j`` how far
it moves itself at the tenfold tighter tolerance. The trajectory's largest
species sets no one else's bound: judged against it, a species at 1e-3 beside
one at 1e3 could be wrong a hundredfold and pass. A species that moves by more
than :data:`UNJUDGEABLE_DRIFT` of its peak at the tighter tolerance is not
converged and is not judged. One within 100 times its atol of zero, where
that atol, not rtol, holds it, is not resolved: it is judged on the run's
whole scale alone, so its noise is no finding and a departure from zero as
large as the run's species is one. A base with no resolved species converged
is no reference: its paths are SKIP, said why. The per-species atols are the
run's own (rtol of each species' scale, under the scalar), so a model in
molar units, which no path could fail against the old absolute floor of
``1e3·atol``, is judged.

Sensitivities against central differences are ``fd_sens``'s, not this module's:
one oracle with one set of rules (``parity_checks/fd_sens``).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from _transforms import TRANSFORMS, Inapplicable, transform
from bngsim import _check

#: How many times the run's tolerance two correct paths may differ by, before
#: the reference's own drift is counted: their errors are each about the
#: tolerance, scaled by the problem's conditioning, which a tolerance does not
#: bound. ``bngsim._check``'s, which judges a path by it (issue #1887).
PATH_RTOL_FACTOR = _check.PATH_RTOL_FACTOR
#: And how far past a species' own drift at a tenfold tighter tolerance.
DRIFT_FACTOR = _check.DRIFT_FACTOR
#: A species that moves by more than this share of its peak at a tenfold
#: tighter tolerance is not converged at the run's own: no path is judged on
#: it, and a base with none left is no reference. MODEL2310250001 drives a
#: species through a pole of its uptake law; its plain run moves 2.6% at a
#: tighter tolerance, libRoadRunner's -1.4 to -4.6 across three, and its
#: sensitivity run 359 times the trajectory's peak.
UNJUDGEABLE_DRIFT = _check.TOLERANCE_MOVE
#: The parameters a sensitivity run takes, at most.
MAX_SENS_PARAMS = 3
#: The grid check's output points, as a multiple of the base's intervals.
GRID_FACTOR = _check.GRID_FACTOR
#: How long the steady-state checks' run is taken: ``steady_state()``'s own
#: default ``max_time``, so the run has the time the solve has.
STEADY_HORIZON = 1e6
#: steady_state()'s least rtol in its scaled tolerance (ss_scaled_tolerance).
SOLVE_RTOL_LEAST = 1e-10
#: A root is unstable where its Jacobian has an eigenvalue whose real part is
#: past this share of the spectrum's largest magnitude: a conservation law's
#: zero is rounding, nowhere near it.
UNSTABLE_SHARE = 1e-6
#: The ``steady_state()`` methods judged, each against the same run.
STEADY_METHODS = {"steady_vs_run": "integration", "newton_vs_run": "newton"}
#: Comma-decimal locales, in the order tried.
COMMA_LOCALES = ("de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR.utf8", "fr_FR")

#: The ``time.monotonic()`` every run of the model being checked must finish
#: by, which :func:`check_all` sets: None outside it, or with no cap.
_DEADLINE: float | None = None

#: The previous engine against the held one (#2053, #2060, ``_held_check``),
#: plain and with columns: last of every model's checks.
HELD_CHECKS = ("held_vs_live", "held_sens_vs_live")

CHECKS = (
    "sens_runs",
    "sens_vs_plain",
    "ajac_vs_fdjac",
    "klu_vs_dense",
    "cc_vs_interp",
    "cc_vs_mir",
    "locale",
    "grid",
    "steady_vs_run",
    "newton_vs_run",
    "sparsity_covers_jacobian",
    "jacobian_values",
    "backend_as_asked",
    # The SSA arm (#1310), on SSA jobs only.
    "ssa_cc_vs_interp",
    "ssa_backend_as_asked",
    # The NF arm (#1312), on NF jobs only.
    "nf_reject_vs_exact",
    # Metamorphic (#1305): the model file transformed, the answer known.
    "reorder",
    "rename",
    "split",
    "rescale_time",
    # State leaks (#1307): a restarted run, a reused Model or Simulator, a batch.
    "restart",
    "reuse",
    "batch",
    # #1309: the base's answer under a jittered grid and tolerance.
    "stable",
    # #2053: the previous engine against the held one (_held_check), last.
    *HELD_CHECKS,
)


@dataclass
class Verdict:
    status: str  # pass | diff | unsupported | skip | exception | no_base | timeout
    value: float | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)
    # The two trajectories a comparison judged, kept for attribution (#1309)
    # and never written to a report.
    ref_x: np.ndarray | None = field(default=None, repr=False, compare=False)
    path_x: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass
class Job:
    """One model and how to run it: its window, grid and tolerances, and any
    Simulator options every run of it takes (``sim``)."""

    model_id: str
    path: Path
    t_start: float = 0.0
    t_end: float = 10.0
    n_points: int = 21
    rtol: float = 1e-8
    atol: float = 1e-10
    max_steps: int = 100_000
    sim: dict = field(default_factory=dict)
    # "ode", "ssa" for the stochastic arm (#1310) or "nf" for the network-free
    # one (#1312, ``path`` a BNG-XML), whose replicates run at seeds seed,
    # seed + 1, ... seed + n_rep - 1.
    method: str = "ode"
    n_rep: int = 0
    seed: int = 1

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "path": str(self.path),
            "t_start": self.t_start,
            "t_end": self.t_end,
            "n_points": self.n_points,
            "rtol": self.rtol,
            "atol": self.atol,
            "max_steps": self.max_steps,
            "sim": self.sim,
            "method": self.method,
            "n_rep": self.n_rep,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Job:
        return cls(**{**d, "path": Path(d["path"])})


def load(path: Path):
    import bngsim

    path = Path(path)
    if path.suffix == ".net":
        return bngsim.Model.from_net(str(path))
    return bngsim.Model.from_sbml(str(path))


def sens_params(model) -> list[str]:
    """The first few of the model's knobs, less those a sensitivity is refused for
    by construction (compartment sizes, frozen parameters): fd_sens's choice."""
    excluded = set(getattr(model, "compartment_size_params", None) or ())
    excluded |= set(getattr(model, "frozen_params", None) or ())
    return [p for p in model.primary_param_names if p not in excluded][:MAX_SENS_PARAMS]


def _left() -> float | None:
    """The seconds to :data:`_DEADLINE`, a run's ``timeout``: None for none. Past
    it no run starts (``SimulationTimeout``)."""
    if _DEADLINE is None:
        return None
    left = _DEADLINE - time.monotonic()
    if left <= 0:
        import bngsim

        raise bngsim.SimulationTimeout("the model's cap is spent")
    return left


def _trigger_reads(model) -> set[str] | None:
    """The species an event trigger reads, through the functions it calls by
    name: None where one reads an observable that is not a species of its
    name (a ``.net`` group), whose species are not to be had here."""
    core = model._core
    todo = list(core.event_trigger_sources())
    if not todo:
        return set()
    bodies = dict(zip(core.function_names, core.function_expressions, strict=True))
    species, observables = set(model.species_names), set(core.observable_names)
    seen: set[str] = set()
    reads: set[str] = set()
    while todo:
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", todo.pop()):
            if name in seen:
                continue
            seen.add(name)
            if name in bodies:
                todo.append(bodies[name])
            elif name in species:
                reads.add(name)
            elif name in observables:
                return None
    return reads


def held_at_start(model, t: float) -> np.ndarray:
    """The species the model's equations hold still at its start: a derivative
    of exactly 0 there, on a species something in the equations can move (a
    row of the Jacobian's pattern with an entry, and not fixed), and that no
    event trigger reads. A value held exactly is what rounding alone can
    break, as BIOMD0000000908's S = 0 is broken. The rest are not a rounding's
    to move:

    * a species already moving, which the nudge only shifts in time;
    * a species nothing moves, an input: BIOMD0000000265's switches, which
      only its events write;
    * a species a trigger reads, which the nudge can carry across the
      trigger's threshold at the start, where no rounding reaches: in
      BIOMD0000000285, ``PIdeath > 0`` and ``p38death > 0`` both true at
      t = 0 fire neither (initialValue true, as a Level 2 trigger is), and
      the cell they kill at once lives. A model whose triggers read
      observables that are not plain species is not nudged at all.
    """
    x0 = model.get_state()
    held = (np.asarray(model.rhs(x0, t)) == 0.0) & ~np.asarray(model._core.species_is_fixed, bool)
    pattern = model._core.jacobian_sparsity
    moved = np.zeros(len(x0), dtype=bool)
    moved[np.asarray(pattern["row_indices"], dtype=int)] = True
    reads = _trigger_reads(model)
    if reads is None:
        return np.zeros(len(x0), dtype=bool)
    read = np.array([name in reads for name in model.species_names], dtype=bool)
    return held & moved & ~read


def run(job: Job, nudge: float = 0.0, **kw):
    """A run of a fresh model (a run leaves its state on the Model it was given):
    the Result and the Simulator. It has until :data:`_DEADLINE`. ``nudge``
    moves the start of each species :func:`held_at_start` up by that share of
    what a step may err by in it, ``rtol·|x| + atol`` (:data:`START_NUDGE`),
    its atol the one the run holds it to (:func:`step_atol`)."""
    import bngsim

    model = load(job.path)
    sim = bngsim.Simulator(model, method="ode", **{**job.sim, **kw})
    if nudge:
        x0 = model.get_state()
        held = held_at_start(model, job.t_start)
        model.set_state(x0 + held * nudge * (job.rtol * np.abs(x0) + step_atol(sim, job)))
    result = sim.run(
        t_span=(job.t_start, job.t_end),
        n_points=job.n_points,
        rtol=job.rtol,
        atol=job.atol,
        max_steps=job.max_steps,
        timeout=_left(),
    )
    return result, sim


def step_atol(sim, job: Job) -> float | np.ndarray:
    """The atol ``sim`` holds each species to under ``job.atol``: a scalar is a
    ceiling, each species taking at most ``rtol`` of its own scale (#1420). A
    nudge read from the scalar is no rounding there: BIOMD0000000951's thrombin
    at 0, held to 5e-18, took 1e-12 M, and the answer moved by 11% of its peak."""
    own = sim._run_atol(job.atol, job.rtol)
    vector = getattr(own, "vector", None)
    return job.atol if vector is None else np.asarray(vector, dtype=float)


def own_spread(job: Job, base: np.ndarray) -> np.ndarray:
    """How far each species of the base moves at ``_check.SPREAD_FACTOR``
    times the tolerance: what a correct run strays by there, which the tighter
    run alone can understate (``_check.spread``)."""
    f = _check.SPREAD_FACTOR
    loose = Job(**{**job.__dict__, "rtol": job.rtol * f, "atol": job.atol * f, "sim": job.sim})
    x, _ = run(loose)
    return _check.differences(np.asarray(x.species, dtype=float), base)[0]


def own_drift(job: Job, base: np.ndarray) -> np.ndarray:
    """How far each species of the base moves at a tenfold tighter tolerance:
    its largest absolute difference over the trajectory (``inf`` where the two
    are not finite at the same cells, or a shape differs)."""
    tight = Job(
        **{**job.__dict__, "rtol": job.rtol / 10.0, "atol": job.atol / 10.0, "sim": job.sim}
    )
    x, _ = run(tight)
    return _check.differences(np.asarray(x.species, dtype=float), base)[0]


def gap(x: np.ndarray, ref: np.ndarray, atol: float) -> float:
    """``max |x - ref|`` over the reference's peak, past an absolute floor of
    ``atol``: 0 where every cell is within atol. A shape or finiteness mismatch
    is ``inf``."""
    x, ref = np.asarray(x, dtype=float), np.asarray(ref, dtype=float)
    if x.shape != ref.shape or not np.array_equal(np.isfinite(x), np.isfinite(ref)):
        return float("inf")
    finite = np.isfinite(ref)
    if not finite.any():
        return 0.0
    over = np.abs(x - ref)[finite] - atol
    peak = float(np.abs(ref[finite]).max())
    return float(max(over.max(), 0.0) / max(peak, atol))


class Base:
    """The base run, and what each species of it may differ by, computed once:
    the atol the run applied to it, its peak, and how far it moves at a
    tenfold tighter tolerance (``bngsim._check``'s rule, issue #1887)."""

    def __init__(self, job: Job):
        result, sim = run(job)
        self.job = job
        self.x = np.asarray(result.species, dtype=float)
        # The columns of x, by name: a Result's species, which leave out a
        # parameter an event promotes into the state (Model.species_names has it).
        self.species_names = list(result.species_names)
        # The linear solver the base ran on (0 dense, 1 KLU, 2 BLAS dense), so
        # attribution can run it on the other one (#1309).
        self.linear_solver = int(result.solver_stats.get("linear_solver", 0))
        self.backend = sim.codegen_backend
        self.n_steps = result.solver_stats.get("n_steps")
        # How many switches the held engine holds a branch of (held_vs_live's).
        held = getattr(sim, "_held", None)
        self.switch_slots = None if held is None else len(held.slots)
        # The sensitivity runs of this model, by their columns: a Result,
        # or the failure that refused them (check_sens's, held_sens_vs_live's).
        self.sens_runs: dict[tuple[str, ...], object] = {}
        # Each species' atol as the run applied it: a scalar is a ceiling, each
        # species taking at most rtol of its own scale (#1420), and judged past
        # the ceiling, a species at 1e-12 has nothing to fail.
        self.atols = _check.column_atols(
            result, self.species_names, getattr(result, "_run_atol", None), job.atol
        )
        # A tenfold tighter run that does not complete leaves the base no
        # reference, not the model unrun: the checks that compare no answers
        # (sparsity, backend, a sensitivity run's refusal) still apply.
        self.drift_error = ""
        try:
            self.drift_abs = np.asarray(own_drift(job, self.x), dtype=float)
        except Exception as e:  # noqa: BLE001 - recorded on every comparison's note
            self.drift_abs = np.full(self.x.shape[-1] if self.x.ndim == 2 else 0, np.inf)
            self.drift_error = f"{type(e).__name__}: {_first_line(e)}"
        # What a path's allowance reads: the tighter run's drift, or half the
        # move at twice the tolerance where that is larger. A looser run that
        # fails leaves the tighter run's; one past the model's cap is its row's
        # TIMEOUT, as any run of the base's is.
        self.spread_abs = self.drift_abs
        if not self.drift_error:
            try:
                self.spread_abs = _check.spread(self.drift_abs, own_spread(job, self.x), self.peak)
            except Exception as e:  # noqa: BLE001 - the tighter run's drift stands
                if _timed_out(e):
                    raise

    # -- each species' standing, against the reference ``x`` -----------------

    @property
    def peak(self) -> np.ndarray:
        """Each species' peak ``|x|`` over the reference's finite cells."""
        return _check.differences(self.x, self.x)[1]

    def resolved(self, peak: np.ndarray | None = None) -> np.ndarray:
        """The species the run resolves: not within ``TRACE_ATOLS`` of their
        atol of zero where that atol, not rtol, holds them."""
        peak = self.peak if peak is None else peak
        return _check.resolved(peak, self.atols, self.job.rtol)

    def moved(self, peak: np.ndarray | None = None) -> np.ndarray:
        """Each species' move at the tenfold tighter tolerance, past its atol,
        over its peak: 0 for one not resolved."""
        peak = self.peak if peak is None else peak
        return np.where(self.resolved(peak), _check.moves(self.drift_abs, peak, self.atols), 0.0)

    @property
    def drift(self) -> float:
        """The largest move of a resolved species at the tighter tolerance:
        ``inf`` where that run failed, 0 where nothing is resolved."""
        if self.drift_error:
            return float("inf")
        m = self.moved()
        return float(m.max()) if m.size else 0.0

    def converged(self, peak: np.ndarray | None = None) -> np.ndarray:
        """The species the run resolves that are converged at its tolerance (a
        move of at most :data:`UNJUDGEABLE_DRIFT`), at the base's peaks or at
        ``peak``."""
        if self.drift_error:
            return np.zeros(self.atols.shape, dtype=bool)
        return self.resolved(peak) & (self.moved(peak) <= UNJUDGEABLE_DRIFT)

    def judged(self, peak: np.ndarray | None = None) -> np.ndarray:
        """The species a path is judged on: every one, the converged ones on
        their own allowance and the rest on the run's whole scale
        (``_check.path_margins``), so a path on which an unconverged species
        blows up still fails; none where the base is no reference."""
        if self.drift_error or not self.converged(peak).any():
            return np.zeros(self.atols.shape, dtype=bool)
        return np.ones(self.atols.shape, dtype=bool)

    @property
    def unjudgeable(self) -> str:
        """Why no path is judged against this base, or ``""``."""
        if self.drift_error:
            return f"the base at a tenfold tighter tolerance did not complete ({self.drift_error})"
        if self.converged().any():
            return ""
        if not self.resolved().any():
            return (
                f"every species is within {_check.TRACE_ATOLS:g} times its atol of zero, "
                f"which resolves it no better"
            )
        return (
            f"the base itself moves by {self.drift:.1e} at a tenfold tighter tolerance "
            f"in every species it resolves"
        )

    def margin(
        self,
        x,
        ref=None,
        *,
        peak: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        scale: float = 1.0,
        drift: np.ndarray | None = None,
        own: np.ndarray | None = None,
    ) -> tuple[float, float, int | None]:
        """How far ``x`` is from ``ref`` (default the base's trajectory; or a
        slice of it, of the same columns), as the largest ratio of a species'
        difference to its allowance over the species in ``mask`` (default
        :meth:`judged` at ``peak``); its difference over its peak; and which
        species. ``peak`` is each species' peak, by default the base's over its
        whole trajectory, also where ``ref`` is a slice of it: a row's own
        values would hold a species to its value at that row. ``scale`` widens
        every allowance (a rerun at a looser tolerance). ``drift`` is each
        species' drift the allowance reads, by default the spread
        (``_check.spread``); ``stable`` reads the tighter run's alone, as the
        looser run is one of its own jitters. A margin over 1 is a difference
        past the bound; a shape or finiteness mismatch is ``inf``."""
        ref = self.x if ref is None else np.asarray(ref, dtype=float)
        d, _ = _check.differences(np.asarray(x, dtype=float), ref)
        peak = self.peak if peak is None else peak
        mask = self.judged(peak) if mask is None else mask
        drift = self.spread_abs if drift is None else drift
        own = self.converged(peak) if own is None else own
        ratio, rel = _check.path_margins(
            d / scale, peak, self.atols, self.job.rtol, drift, mask, own=own
        )
        if not ratio.size:
            return 0.0, 0.0, None
        j = int(np.argmax(ratio))
        return float(ratio[j]), float(rel.max()), (j if ratio[j] > 0 else None)

    def against(self, x) -> Base:
        """This base's atols and drift, with ``x`` as the reference: another path
        of the same model (the dense solver, the interpreter, cc)."""
        ref = Base.__new__(Base)
        ref.__dict__.update(self.__dict__, x=np.asarray(x, dtype=float))
        return ref

    def compare(self, x, label: str = "") -> Verdict:
        why = self.unjudgeable
        try:
            m, rel, j = self.margin(x)
        except ValueError:  # a ragged or wrongly shaped path
            m, rel, j = float("inf"), float("inf"), None
        note = self._note(m, rel, j)
        if why:
            return Verdict("skip", rel, f"{label}no reference: {why}; {note}")
        status = "pass" if m <= 1.0 else "diff"
        extra = {"margin": m, "worst": None if j is None else self.species_names[j]}
        n_out = int((self.resolved() & ~self.converged()).sum())
        if n_out:
            extra["n_not_converged"] = n_out
        return Verdict(
            status,
            rel,
            f"{label}{note}",
            extra,
            ref_x=self.x,
            path_x=np.asarray(x, dtype=float),
        )

    def _note(self, m: float, rel: float, j: int | None) -> str:
        who = (
            f" ({self.species_names[j]})" if j is not None and j < len(self.species_names) else ""
        )
        note = (
            f"{rel:.2e} of a species' peak at most; the largest difference is {m:.2g} of its "
            f"allowance{who} (own drift {self.drift:.1e})"
        )
        n_out = int((self.resolved() & ~self.converged()).sum()) if not self.drift_error else 0
        if n_out:
            note += (
                f"; {n_out} species not converged at the run's tolerance, judged on the "
                f"run's whole scale"
            )
        n_trace = int((~self.resolved()).sum())
        if n_trace:
            note += (
                f"; {n_trace} within {_check.TRACE_ATOLS:g} atol of zero, judged on the "
                f"run's whole scale"
            )
        return note


def _first_line(e: BaseException) -> str:
    return str(e).splitlines()[0][:300] if str(e) else ""


def _declined(e: Exception) -> bool:
    """A refusal by type: SensitivityUnsupportedError, raised before a run or by
    the solver partway through one (an event not smooth in its parameter, a
    trigger that starts on its threshold, a delay; #1229's class). Each refusal
    the solver reaches has a type since #1577 and #1435, so its message is not
    read: a reworded one cannot turn it into a crash, and a failure that names
    forward sensitivity (a non-finite seed, a fire the solver did not locate)
    is not taken for a refusal."""
    import bngsim

    return isinstance(e, bngsim.SensitivityUnsupportedError)


#: The words bngsim's compile timeout is reported in (``_codegen``), where
#: ``codegen=True``'s refusal carries it in its text and not as its cause.
_COMPILE_TIMED_OUT = "Codegen compilation timed out"


def _timed_out(e: BaseException) -> bool:
    """A run stopped by the model's cap, or a compile by bngsim's own limit
    (BIOMD0000000385's 4.2 MB of C past 600 s): a timeout, whatever wraps it,
    and never a crash."""
    import bngsim

    seen, depth = e, 0
    while seen is not None and depth < 16:
        if isinstance(seen, bngsim.SimulationTimeout | subprocess.TimeoutExpired):
            return True
        seen, depth = seen.__cause__ or seen.__context__, depth + 1
    return _COMPILE_TIMED_OUT in str(e)


def _verdict_of(e: Exception) -> Verdict:
    if _timed_out(e):
        # A cap reached in this check: its own row, not every row.
        if _COMPILE_TIMED_OUT in str(e):
            why = f"the compile timed out: {type(e).__name__}: {_first_line(e)}"
        else:
            why = f"not finished within the model's cap: {_first_line(e)}"
        return Verdict("timeout", None, why)
    status = "unsupported" if _declined(e) or isinstance(e, _Declined) else "exception"
    return Verdict(status, None, f"{type(e).__name__}: {_first_line(e)}")


def _guard(fn) -> Verdict:
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - a path's failure is that check's verdict
        return _verdict_of(e)


def check_sens(base: Base) -> dict[str, Verdict]:
    """``sens_runs`` and ``sens_vs_plain``: a sensitivity run's state is the plain
    run's. Its sensitivity RHS (analytic or CVODES' difference quotient) is
    recorded, the #1214 class: a slow fallback with right answers."""
    params = sens_params(load(base.job.path))
    if not params:
        skip = Verdict("skip", note="no parameter to differentiate")
        return {"sens_runs": skip, "sens_vs_plain": skip}
    try:
        result, sim = run(base.job, sensitivity_params=params)
    except Exception as e:  # noqa: BLE001 - that it did not complete is the verdict
        if _timed_out(e):
            v = _verdict_of(e)
            return {"sens_runs": v, "sens_vs_plain": v}
        base.sens_runs[tuple(params)] = e
        # Where the plain run completes and the sensitivity run does not: a
        # refusal by name, or a derivative that does not exist at the start
        # (a power of a species at 0), or a crash. The rule records it; the
        # baseline makes a new one a finding. Telling them apart by the text
        # of the message would be guesswork.
        skip = Verdict("skip", note="the sensitivity run did not complete")
        why = f"{type(e).__name__}: {_first_line(e)}"
        return {"sens_runs": Verdict("unsupported", None, why), "sens_vs_plain": skip}
    base.sens_runs[tuple(params)] = result
    rhs = "analytic" if sim.has_analytic_sens_rhs else "difference_quotient"
    extra = {"sens_rhs": rhs, "params": params}
    if not sim.has_analytic_sens_rhs:
        extra["sens_rhs_decline_reason"] = str(sim.sens_rhs_decline_reason)[:300]
    v = base.compare(result.species)
    v.extra = extra
    return {"sens_runs": Verdict("pass", note=rhs, extra=extra), "sens_vs_plain": v}


def check_ajac(base: Base) -> Verdict:
    if base.job.sim.get("jacobian") == "fd":
        return Verdict("skip", note='the model runs on jacobian="fd"')
    return _guard(lambda: base.compare(run(base.job, jacobian="fd")[0].species))


def _sparse_declined(e: Exception) -> bool:
    # bngsim's own refusal of the option, by name: a model with no sparse
    # Jacobian to hand KLU under the asked strategy, its own type (#1313).
    import bngsim

    return isinstance(e, bngsim.SparseJacobianUnavailableError)


def check_klu(base: Base) -> Verdict:
    """KLU against the dense solver on the same Jacobian, so the one thing that
    differs is the linear solver and the Jacobian it is handed (KLU's FD
    Jacobian is colored over ``jacobian_sparsity``; the dense one differences
    every column). The FD Jacobian first, where #1254 was found; the analytic
    one where bngsim declines KLU with the FD one.

    The reference is forced dense, not left to the automatic rule: that rule
    sends a model of 50 species or more with a sparse Jacobian to KLU, and the
    base with it, so an unforced reference there is KLU against KLU."""
    import bngsim

    if not bngsim._bngsim_core.HAS_KLU:
        return Verdict("skip", note="a build without KLU")

    def go():
        for jac in ("fd", "auto"):
            try:
                x, _ = run(base.job, force_sparse_linear_solver=True, jacobian=jac)
            except bngsim.SimulationError as e:
                if _sparse_declined(e):
                    continue
                raise
            dense, _ = run(base.job, force_dense_linear_solver=True, jacobian=jac)
            return base.against(dense.species).compare(
                x.species, f'jacobian="{jac}", KLU against dense: '
            )
        return Verdict("unsupported", None, "bngsim declines KLU on either Jacobian, by name")

    return _guard(go)


#: How a machine without a C compiler shows through bngsim's build: Windows'
#: compiler lookup, a ``cc`` that is not there (FileNotFoundError), and macOS's
#: ``cc`` shim without the Command Line Tools.
_NO_COMPILER = ("No C compiler found", "C compiler not found", "invalid active developer path")


def _compiled(job: Job):
    """A ``codegen=True`` run: the Result and the Simulator. Which backend ran is
    the caller's to judge: ``codegen=True`` builds compiled code or raises, so
    one that ran the interpreter is ``backend_as_asked``'s finding, not a
    machine without a compiler."""
    import bngsim

    try:
        return run(job, codegen=True)
    except bngsim.CodegenDeclinedError as e:  # its own type (#1313)
        raise _Declined(_first_line(e)) from e
    except RuntimeError as e:
        if any(s in str(e) for s in _NO_COMPILER):  # a machine without cc: no cc path here
            raise _NoCompiler("codegen=True found no C compiler") from e
        raise


def _paths(base: Base, key: str, fn):
    """``fn()`` once per base: ``cc_vs_interp`` and ``backend_as_asked`` ask for
    the same two runs. A path that raised raises again."""
    memo = base.__dict__.setdefault("_paths", {})
    if key not in memo:
        try:
            memo[key] = (fn(), None)
        except Exception as e:  # noqa: BLE001 - re-raised to each caller
            memo[key] = (None, e)
    value, err = memo[key]
    if err is not None:
        raise err
    return value


def _interpreted(base: Base):
    return _paths(base, "codegen=False", lambda: run(base.job, codegen=False))


def _compiled_of(base: Base):
    return _paths(base, "codegen=True", lambda: _compiled(base.job))


class _NoCompiler(RuntimeError):
    pass


class _Declined(RuntimeError):
    """Codegen's refusal of a model, by name ("codegen declined this model:
    ..."), as against a build that failed."""


def check_cc_vs_interp(base: Base) -> Verdict:
    def go():
        interp, _ = _interpreted(base)
        try:
            compiled, sim = _compiled_of(base)
        except _NoCompiler as e:
            return Verdict("skip", note=str(e))
        if sim.codegen_backend == "exprtk":
            # backend_as_asked's finding; here, the interpreter against itself
            return Verdict("skip", note="codegen=True ran exprtk: no compiled path to compare")
        return base.against(interp.species).compare(
            compiled.species, f"{sim.codegen_backend} against exprtk: "
        )

    return _guard(go)


@contextlib.contextmanager
def _env(name: str, value: str | None):
    """``name`` set to ``value`` (unset for None) for the block."""
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def check_cc_vs_mir(base: Base) -> Verdict:
    import bngsim

    if not bngsim.HAS_MIR:
        return Verdict("skip", note="a build without MIR")

    def go():
        # cc with the selector cleared: a run under BNGSIM_CODEGEN_JIT=mir (the
        # MIR leg sets it for its whole suite) would compare MIR with itself.
        try:
            with _env("BNGSIM_CODEGEN_JIT", None):
                cc, cc_sim = _compiled(base.job)
        except _NoCompiler as e:
            return Verdict("skip", note=str(e))
        if cc_sim.codegen_backend != "cc":
            return Verdict(
                "diff",
                None,
                f"codegen=True without BNGSIM_CODEGEN_JIT ran {cc_sim.codegen_backend}",
            )
        with _env("BNGSIM_CODEGEN_JIT", "mir"):
            mir, sim = run(base.job, codegen=True)
        if sim.codegen_backend != "mir":
            return Verdict("diff", None, f"BNGSIM_CODEGEN_JIT=mir ran {sim.codegen_backend}")
        return base.against(cc.species).compare(mir.species, "mir against cc: ")

    return _guard(go)


def check_grid(base: Base) -> Verdict:
    """The answer must not depend on where it is read: a run asked for 8x the
    output points, read at the base's own sample times, is the base. #1244 was a
    pulse train stepped over at one grid and caught at another: each output
    point is a stop the integrator lands on, and a schedule's stops moved with
    them."""

    def go():
        fine = Job(**{**base.job.__dict__, "n_points": (base.job.n_points - 1) * GRID_FACTOR + 1})
        x, _ = run(fine)
        return base.compare(
            np.asarray(x.species, dtype=float)[::GRID_FACTOR], f"{GRID_FACTOR}x the points: "
        )

    return _guard(go)


def _steady_run(job: Job, state=None, rtol_scale: float = 1.0, with_atols: bool = False):
    """A run to :data:`STEADY_HORIZON` from the model's initial state, or from
    ``state``: its samples at 0, 1/4, ..., all of the horizon; with
    ``with_atols``, also each species' atol as the run applied it, and the
    columns' names."""
    import bngsim

    model = load(job.path)
    if state is not None:
        model.set_state(np.asarray(state, dtype=float))
    sim = bngsim.Simulator(model, method="ode", **job.sim)
    r = sim.run(
        t_span=(0.0, STEADY_HORIZON),
        n_points=5,
        rtol=job.rtol * rtol_scale,
        atol=job.atol * rtol_scale,
        max_steps=job.max_steps,
        timeout=_left(),
    )
    y = np.asarray(r.species, dtype=float)
    if not with_atols:
        return y
    names = list(r.species_names)
    atols = _check.column_atols(r, names, getattr(r, "_run_atol", None), job.atol * rtol_scale)
    return y, atols, names


def _fixed(model, names) -> np.ndarray:
    """Which of ``names`` the model holds fixed (a boundary or constant
    species): none where ``describe()`` does not say."""
    try:
        rows = model.describe(limit=None)["species"]
        fixed = {r["name"] for r in rows if r.get("fixed")}
    except Exception:  # noqa: BLE001 - a model that cannot describe itself
        fixed = set()
    return np.array([n in fixed for n in names], dtype=bool)


def _judged(model) -> np.ndarray:
    """The species a steady state is judged on: all but the write-only
    accumulators, which settle nowhere (all of them, where nothing else is)."""
    sink = np.asarray(model.is_pure_sink(), dtype=bool)
    return ~sink if not sink.all() else np.ones_like(sink)


class _Unsettled(RuntimeError):
    """The run has no state to compare against: it has not settled."""


class _Rest:
    """Where the run to equilibrium comes to rest, and what each species may be
    off by there: ``bngsim._check``'s rule, on the end state (issue #1887)."""

    def __init__(self, y: np.ndarray, atols: np.ndarray, tight: np.ndarray, keep, rtol: float):
        self.end, self.start, self.atols, self.rtol = y[-1], y[0], atols, rtol
        # Each species' scale is its value at rest, or over the last quarter.
        self.peak = np.maximum(np.abs(y[-1]), np.abs(y[-2]))
        self.settle_abs = np.abs(y[-1] - y[-2])
        self.drift_abs = np.abs(tight - y[-1])
        # A species that moves past its allowance over the last quarter has not
        # settled: it is judged on the run's whole scale (and its own move),
        # as a path judges a species that is not converged, so that a solve
        # that blows up in it still fails; the settled ones on their own.
        self.keep = np.asarray(keep, dtype=bool)
        still = np.zeros_like(self.settle_abs)
        ratio, _ = _check.path_margins(
            self.settle_abs, self.peak, atols, rtol, still, np.ones_like(self.keep)
        )
        settled = ratio <= 1.0
        self.n_unsettled = int((self.keep & ~settled).sum())
        self.settle = float(ratio[self.keep].max()) if self.keep.any() else 0.0
        self.own = self.keep & settled
        self.spread = np.maximum(self.settle_abs, self.drift_abs)

    def margin(self, x, ref=None, drift=None) -> tuple[float, int | None]:
        """The largest ratio of a judged species' difference from ``ref`` (the
        end) to its allowance, and which species. Against another state (the
        solve's, the start), each species is read on that state's scale: a run
        from a second stable state at 1e3 is not held to the 1e-3 the run
        rests at."""
        x = np.asarray(x, dtype=float)
        if ref is None:
            ref, peak = self.end, self.peak
        else:
            ref = np.asarray(ref, dtype=float)
            peak = np.maximum(np.abs(ref), np.where(np.isfinite(x), np.abs(x), 0.0))
        d = np.abs(x - ref)
        d = np.where(np.isfinite(d), d, np.inf)
        drift = self.spread if drift is None else drift
        own = self.own & _check.resolved(peak, self.atols, self.rtol)
        ratio, _ = _check.path_margins(d, peak, self.atols, self.rtol, drift, self.keep, own=own)
        if not ratio.size:
            return 0.0, None
        j = int(np.argmax(ratio))
        return float(ratio[j]), (j if ratio[j] > 0 else None)


def _settled_run(base: Base):
    """The run to equilibrium, once per base: a :class:`_Rest` (its end, the
    species judged, those not write-only accumulators, which settle nowhere,
    and each species' allowance there, past how far it moves at a tenfold
    tighter tolerance and over the horizon's last quarter), the conserved
    totals' bound, and the start."""
    if not hasattr(base, "_steady"):
        try:
            job = base.job
            model = load(job.path)
            keep = _judged(model)

            try:
                y, atols, names = _steady_run(job, with_atols=True)
                tight = _steady_run(job, rtol_scale=0.1)[-1]
            except Exception as e:  # noqa: BLE001 - the parity suites own a run that fails
                if _timed_out(e):
                    raise  # the model's cap, this check's TIMEOUT: not a missing reference
                raise _Unsettled(
                    f"no reference: the run to t={STEADY_HORIZON:g}, or at a tenfold tighter "
                    f"tolerance, did not complete ({type(e).__name__}: {_first_line(e)})"
                ) from e
            # steady_state() solves to rtol·|y| + min(atol_i, rtol·largest)
            # (steady_state.cpp's ss_scaled_tolerance, rtol at least 1e-10),
            # its atol_i the scalar read as a ceiling from the solve's start,
            # with a floor finer than a run's (machine epsilon of the largest
            # species, not a millionth), so not the per-species atols a run
            # applies: a species may be resolved by one and not the other, and
            # each is held to the coarser of the two. Held exactly to the
            # scalar, as steady_state() once held it, BIOMD0000000609's
            # Sulphate_PAPS at 1.3e-14, which the run holds to 1.3e-20, came
            # back -1.5e-14 from a solve whose floor was 1e-9.
            # ss_largest_species: the start's and the state's, fixed species
            # left out.
            fixed = _fixed(model, names)
            both = np.abs(np.concatenate([y[0][~fixed], y[-1][~fixed]]))
            largest = float(both[np.isfinite(both)].max(initial=0.0))
            floor = min(job.atol, max(job.rtol, SOLVE_RTOL_LEAST) * largest)
            rest = _Rest(y, np.maximum(atols, floor), tight, keep, job.rtol)
            if not rest.own.any():
                raise _Unsettled(
                    f"the run has not settled by t={STEADY_HORIZON:g}: over the last "
                    f"quarter a species moves {rest.settle:.1e} times its allowance"
                )
            # The conserved totals are no species: judged as before, on the
            # whole state's scale.
            floor = PATH_RTOL_FACTOR * job.atol
            settle = gap(y[-1][keep], y[-2][keep], floor)
            drift = gap(tight[keep], y[-1][keep], floor)
            limit = max(PATH_RTOL_FACTOR * job.rtol, DRIFT_FACTOR * max(settle, drift))
            base._steady = (rest, limit)
        except Exception as e:  # noqa: BLE001 - every steady check reads it
            base._steady = e
    if isinstance(base._steady, Exception):
        raise base._steady
    return base._steady


def _refused(e: Exception) -> bool:
    """steady_state() refusing a model by name: one with an event, one that reads
    the time, or one whose conservation law its right-hand side breaks (#710,
    #758), each of which says it is not supported for this model; or one the
    held engine cannot carry on, by the refusal's code (``_held_check``):
    BIOMD0000000336, whose ``I`` has no steady state and falls past -8e307."""
    import _held_check as H
    import bngsim

    unsupported = "is not supported for this model" in str(e)
    return H.refusal_code(e) is not None or (isinstance(e, bngsim.SimulationError) and unsupported)


def _largest(x: np.ndarray, ref: np.ndarray, names, keep) -> str:
    i = int(np.argmax(np.where(keep, np.abs(x - ref), -1.0)))
    return f"{names[i]} at {x[i]:.6g} against {ref[i]:.6g}"


def check_steady(base: Base, method: str) -> Verdict:
    """``steady_state(method=...)`` is where a long run from the same initial
    state comes to rest (#1311). Judged only where both say they have arrived:
    the solve's ``converged``, and the run's last quarter of
    :data:`STEADY_HORIZON` moving no species by more than its allowance
    (``bngsim._check``'s, on its value at rest, issue #1887). Each species is
    judged on its own scale, past how far it moves over that quarter and at a
    tenfold tighter tolerance. Where the two differ, a run from
    the solve's state says which it is: one a run leaves is a ``converged`` that
    is not (DIFF), and so is one off the initial state's conserved totals or an
    unstable root; one the system rests at too is another stable state, the
    model's multistability or a tail slower than the horizon (SKIP, both named,
    for the baseline to hold)."""

    def go():
        import bngsim

        job = base.job
        model = load(job.path)
        keep = _judged(model)
        sim = bngsim.Simulator(model, method="ode", **job.sim)
        try:
            ss = sim.steady_state(
                method=method,
                rtol=job.rtol,
                atol=job.atol,
                max_time=STEADY_HORIZON,
                mask=None if keep.all() else keep,
            )
        except Exception as e:
            if _refused(e):
                return Verdict("unsupported", note=f"{type(e).__name__}: {_first_line(e)}")
            raise
        if not ss.converged:
            # The run test's measure where it was taken (NaN where the residual
            # test refused first): a solve under tol that a run from it leaves
            # is refused by that (issue #1895, BIOMD0000000609), and the
            # residual alone would read as converged.
            run = ss.continued_run_distance
            why = f"residual {ss.residual:.1e}" + (
                "" if np.isnan(run) else f", run test {run:.1e}"
            )
            return Verdict(
                "skip",
                note=f"steady_state(method={method!r}) did not converge ({why})",
            )
        try:
            rest, limit = _settled_run(base)
        except _Unsettled as e:
            return Verdict("skip", note=str(e))
        end, start = rest.end, rest.start
        x = np.asarray(ss.concentrations, dtype=float)
        floor = PATH_RTOL_FACTOR * job.atol
        g, j = rest.margin(x)
        who = f" ({ss.species_names[j]})" if j is not None else ""
        note = (
            f"{g:.2g} of a species' allowance at most{who}, past how far it moves over "
            f"the run's last quarter and at a tenfold tighter tolerance"
        )
        if rest.n_unsettled:
            note += f"; {rest.n_unsettled} species still moving over the last quarter, judged on the run's whole scale"
        if g <= 1.0:
            return Verdict("pass", g, note)
        where = _largest(x, end, ss.species_names, rest.keep)
        try:
            stays = rest.margin(_steady_run(job, state=x)[-1], ref=x)[0]
        except Exception as e:
            # A run from the solve's state that the solver cannot carry on
            # (bngsim's solver.* codes) does not rest there either:
            # BIOMD0000000609's solve came back with four species below zero,
            # from which paracetamol ran to -5e133. Since issue #1895 the
            # solve's own run test sees that, and the solve is not converged.
            if _timed_out(e) or not _solver_failed(e):
                raise
            return Verdict(
                "diff",
                g,
                f"steady_state() converged where a run fails ({e.code}; "
                f"{_first_line(e)[:160]}); {where} at the run's end; {note}",
            )
        if not stays <= 1.0:
            return Verdict(
                "diff",
                g,
                f"steady_state() converged where a run does not rest: a run from its state "
                f"moves {stays:.1e} times a species' allowance; {where} at the run's end; {note}",
            )
        # Another state of the same system keeps the initial state's conserved
        # totals, which the run keeps: one that does not is another system's.
        model = load(job.path)
        laws = np.asarray(model.conservation_laws["coefficients"], dtype=float).reshape(-1, x.size)
        moved = np.abs(laws @ x - laws @ end) / np.maximum(np.abs(laws) @ np.abs(end), floor)
        if moved.size and not moved.max() <= limit:
            k = int(np.argmax(moved))
            return Verdict(
                "diff",
                g,
                f"steady_state() converged off the initial state's conservation law {k} "
                f"(total {laws[k] @ x:.6g} against the run's {laws[k] @ end:.6g}); "
                f"{where} at the run's end; {note}",
            )
        # A run from a root does not leave it, stable or not, if nothing pushes it
        # off: zero for an autocatalyst. Its spectrum says which.
        try:
            jac = np.asarray(model.jacobian(x), dtype=float)
        except bngsim.SimulationError as e:
            # Model.jacobian() refuses a difference quotient whose step decides
            # an entry (#1002): no spectrum, so stable or not is not judged, and
            # its refusal is no finding against steady_state().
            return Verdict(
                "skip",
                g,
                f"steady_state() rests where a run from it stays, apart from the run's "
                f"end, and its stability is not judged: {_first_line(e)}; {where} at the "
                f"run's end; {note}",
            )
        lam = np.linalg.eigvals(jac)
        top = float(lam.real.max()) if lam.size else 0.0
        if top > UNSTABLE_SHARE * float(np.abs(lam).max()):
            if rest.margin(x, ref=start)[0] <= 1.0:
                # The initial state is that root: the solve stays, as the
                # trajectory does in exact arithmetic, and the run leaves it on
                # rounding alone (BIOMD0000000518, at an eigenvalue of 5.6e-4).
                return Verdict(
                    "skip",
                    g,
                    f"the initial state is an unstable root (an eigenvalue of {top:.2e}): "
                    f"the solve stays on it, the run leaves it on rounding; {where} at "
                    f"the run's end; {note}",
                )
            return Verdict(
                "diff",
                g,
                f"steady_state() converged on an unstable root (an eigenvalue of {top:.2e}), "
                f"where the run comes to rest elsewhere; {where} at the run's end; {note}",
            )
        return Verdict(
            "skip",
            g,
            f"two stable states over the horizon: steady_state()'s, where a run from it "
            f"rests (moves {stays:.1e}), and the run's; the model's multistability, or a "
            f"tail slower than t={STEADY_HORIZON:g}; {where} at the run's end; {note}",
        )

    return _guard(go)


def check_backend(base: Base) -> Verdict:
    """codegen=False runs the interpreter; codegen=True compiled code."""

    def go():
        _, interp = _interpreted(base)
        asked = {"codegen=False": interp.codegen_backend}
        if interp.codegen_backend != "exprtk":
            return Verdict("diff", None, f"codegen=False ran {interp.codegen_backend}", asked)
        try:
            _, sim = _compiled_of(base)
        except _NoCompiler as e:
            return Verdict("skip", note=str(e), extra=asked)
        asked["codegen=True"] = sim.codegen_backend
        if sim.codegen_backend == "exprtk":
            return Verdict("diff", None, "codegen=True ran exprtk", asked)
        return Verdict("pass", note=", ".join(f"{k}: {v}" for k, v in asked.items()), extra=asked)

    return _guard(go)


def sparsity_misses(model, states, t=0.0, rel=1e-6, floor=1e-8) -> list[tuple[int, int]]:
    """The (row, column) entries central differences of the right-hand side find
    nonzero at any of ``states``, which ``jacobian_sparsity`` has no slot for.

    An entry is nonzero when, at both steps ``h`` and ``h/2`` (``rel`` of the
    state's own size, or of 1e-3 of the largest state where it is smaller), its
    contribution ``|J_ij|·scale_j`` clears ``floor`` of the largest one, and the
    two steps agree to 10%: an entry the differences cannot resolve is not
    asked of the pattern.
    """
    pat = model._core.jacobian_sparsity
    n = int(pat["n"])
    if n == 0:
        return []
    cols, rows = np.asarray(pat["col_ptrs"]), np.asarray(pat["row_indices"])
    slots = np.zeros((n, n), dtype=bool)
    for j in range(n):
        slots[rows[cols[j] : cols[j + 1]], j] = True
    missed: set[tuple[int, int]] = set()
    for y in states:
        y = np.asarray(y, dtype=float)
        big = float(np.abs(y).max()) if y.size else 0.0
        # On the state's own scale: a floor of 1e-3 absolute stepped a nanomolar
        # state by its whole size, past what a nonlinear law's two steps agree on
        scale = np.maximum(np.abs(y), (big if big > 0.0 else 1.0) * 1e-3)
        jac = []
        for h_rel in (rel, rel / 2.0):
            cols_ = []
            for j in range(n):
                h = h_rel * scale[j]
                up, dn = y.copy(), y.copy()
                up[j] += h
                dn[j] -= h
                cols_.append(
                    (np.asarray(model.rhs(up, t)) - np.asarray(model.rhs(dn, t))) / (2 * h)
                )
            jac.append(np.stack(cols_, axis=1) * scale[np.newaxis, :])
        c1, c2 = np.abs(jac[0]), np.abs(jac[1])
        top = max(float(c1.max()), float(c2.max()))
        if top == 0.0 or not np.isfinite(top):
            continue
        sure = (c1 > floor * top) & (c2 > floor * top) & (np.abs(c1 - c2) <= 0.1 * c2)
        missed |= {(int(i), int(j)) for i, j in zip(*np.nonzero(sure & ~slots), strict=True)}
    return sorted(missed)


def _states(job: Job) -> list[tuple[float, np.ndarray]]:
    """The engine's whole state, at the start, the middle and the end of the
    window: ``Model.get_state()`` after a run to each, which holds what the
    right-hand side reads, a parameter an event promotes included (a Result's
    species do not)."""
    import bngsim

    out = []
    for t in (job.t_start, 0.5 * (job.t_start + job.t_end), job.t_end):
        model = load(job.path)
        if t > job.t_start:
            try:
                bngsim.Simulator(model, method="ode", **job.sim).run(
                    t_span=(job.t_start, t),
                    n_points=2,
                    rtol=job.rtol,
                    atol=job.atol,
                    timeout=_left(),
                )
            except bngsim.SimulationError:
                # A state this one-interval run does not reach, where the base's
                # grid does (MODEL1112050001: CV_CONV_FAILURE before t = 50), is
                # not asked of the pattern, as a non-finite one is not: whether a
                # run completes is the comparisons' question, not the pattern's.
                continue
        y = np.asarray(model.get_state(), dtype=float)
        if np.all(np.isfinite(y)):
            out.append((t, y))
    return out


def check_sparsity(base: Base) -> Verdict:
    def go():
        model = load(base.job.path)
        states = _states(base.job)
        misses = sorted({m for t, y in states for m in sparsity_misses(model, [y], t=t)})
        if misses:
            names = list(model.species_names)
            shown = ", ".join(f"d{names[i]}/d{names[j]}" for i, j in misses[:5])
            return Verdict(
                "diff",
                float(len(misses)),
                f"{len(misses)} entries the differences find nonzero have no slot: {shown}",
                {"missed": misses[:50]},
            )
        return Verdict("pass", 0.0, f"pattern covers every entry at {len(states)} states")

    return _guard(go)


# jacobian_values (issue #1308). Each entry is differenced over a ladder of
# steps, JAC_STEPS of its column's scale, and each step's difference carries
# its own error bound: the larger of its gaps to the neighbouring steps', which
# moves with truncation at the coarse end and with rounding at the fine end,
# the steps being a decade apart. A step is resolvable where
# that bound is under JAC_AGREE of the entry, and has a say where it is under
# JAC_HEARD. The entry is off only where the analytic one contradicts the
# difference at every resolvable step, by more than ten times that step's bound
# plus JAC_TOL of its column's peak and JAC_FLOOR of the whole matrix's, and no
# step with a say bears it out (within twice its bound).
#
# A say for a step a little noisier than a resolvable one, because rounding
# can make a fine step look resolved and be wrong: in sqrt(1 + u) - 1 with
# u ≈ 1e-6 (BIOMD0000000393's quadratic roots, #533), a step under
# ulp(1)·N/4 leaves 1 + u as it was, so the term's whole slope rounds away and
# the fine steps agree, from 1e-8 to 1e-10, on 0.661 where the entry is
# -1.96e-4. The coarse steps, 2-3% apart from one another, read -1.96e-4. No
# bound on rounding from |f| could see that loss, which happens inside the law.
#
# Every step, and not the best one: a feature narrower than the coarser steps
# (a saturation k·s/(Km + s) with a Km far under the species' scale) holds two
# plateaus, the secant across it at coarse steps and the slope at the point at
# fine ones, and the analytic entry is the second. BIOMD0000000498's dS26/dS26
# is -13.74 to 1e-6 and -13.11 at 1e-8, the analytic -13.11; BIOMD0000000480's
# s1 sits at -1e-14 under a saturation with Km 1e-3, its analytic entry 2,000
# off the coarse secant. A wrong entry is wrong at every scale.
#
# Rounding in a large f is what the gaps bound: blbr's f is 1e11, and at a
# step of 1e-6 its differences came out 2.0345 at two steps a factor of two
# apart, alike, where the entry is 2; a decade either side they do not. The
# floor is what a near-zero column costs: mm_tqssa_stiff's carries
# 2e-19 against entries of order 1, which on its own peak reads 100% off.
JAC_STEPS = tuple(10.0**-k for k in range(2, 11))
JAC_AGREE = 1e-2
JAC_HEARD = 1e-1
JAC_SMOOTH = 1e-3
JAC_TOL = 1e-4
JAC_FLOOR = 1e-8


def jacobian_misfits(model, states, t=0.0, steps=JAC_STEPS) -> list[dict] | None:
    """The entries of the analytic Jacobian that central differences of the
    right-hand side contradict, at any of ``states``; ``None`` when
    ``Model.jacobian`` does not give the analytic one there (nothing of the
    closed form to judge).

    Each column is scaled by the state's own size, as :func:`sparsity_misses`
    scales it, and judged on its own peak (the larger of the analytic one and
    the difference's), so an entry in units of one species is never held to
    another's. An entry the differences cannot resolve at any step, or one on a
    kink, is not judged (see the constants above). A non-finite analytic entry
    is off wherever some step resolves the entry.
    """
    # Asked before Model.jacobian(), which refuses a difference quotient whose
    # step decides an entry (#1002) where it returned one: a model without the
    # closed form has nothing of it to judge, whichever it would do.
    prepare = getattr(model, "prepare_analytical_jacobian", None)
    if prepare is not None and not prepare():
        return None
    out: dict[tuple[int, int], dict] = {}
    for y in states:
        y = np.asarray(y, dtype=float)
        n = y.size
        if n == 0:
            continue
        J = model.jacobian(y, t)
        if getattr(J, "source", None) != "analytical":
            return None
        big = float(np.abs(y).max())
        scale = np.maximum(np.abs(y), max(big, 1.0) * 1e-3)
        f0 = np.asarray(model.rhs(y, t))
        cen, fwd, bwd = [], [], []
        for h_rel in steps:
            c_, f_, b_ = [], [], []
            for j in range(n):
                h = h_rel * scale[j]
                up, dn = y.copy(), y.copy()
                up[j] += h
                dn[j] -= h
                f_up, f_dn = np.asarray(model.rhs(up, t)), np.asarray(model.rhs(dn, t))
                c_.append((f_up - f_dn) / (2 * h))
                f_.append((f_up - f0) / h)
                b_.append((f0 - f_dn) / h)
            sc = scale[np.newaxis, :]
            cen.append(np.stack(c_, axis=1) * sc)
            fwd.append(np.stack(f_, axis=1) * sc)
            bwd.append(np.stack(b_, axis=1) * sc)
        cen, fwd, bwd = map(np.stack, (cen, fwd, bwd))  # (n_steps, n, n)
        finite = np.isfinite(cen)
        k_steps = len(steps)
        # The truncation bound: the larger gap to a neighbouring step.
        trunc = np.full_like(cen, np.inf)
        for k in range(k_steps):
            gaps = [np.abs(cen[k] - cen[m]) for m in (k - 1, k + 1) if 0 <= m < k_steps]
            trunc[k] = np.max(np.stack(gaps), axis=0)
        err = np.where(finite, trunc, np.inf)
        a = np.asarray(J, dtype=float) * scale[np.newaxis, :]
        mag = np.where(finite, np.abs(cen), 0.0)
        peak = np.maximum(
            mag.max(axis=(0, 1)), np.where(np.isfinite(a), np.abs(a), 0.0).max(axis=0)
        )
        top = float(peak.max()) if peak.size else 0.0
        size = np.maximum(mag, JAC_FLOOR * peak[np.newaxis, np.newaxis, :])
        resolvable = finite & (err <= JAC_AGREE * size)
        any_res = resolvable.any(axis=0)
        # A kink in the state (max(0, x) at x = 0, an if() on a species on its
        # threshold) is the #368 trap: the central differences converge, at
        # every step, to the mean of the two one-sided slopes, which no analytic
        # entry is. The one-sided differences tell it at the finest resolvable
        # step: they differ there by the slope's jump, and by O(h) where the law
        # is smooth. MODEL2105110001's NEU sits at -4e-216 on a kink whose sides
        # are 0.3% apart, and its analytic entry is the side it is on.
        finest = np.where(any_res, k_steps - 1 - np.argmax(resolvable[::-1], axis=0), 0)
        at = finest[np.newaxis]
        fwd_f, bwd_f, size_f, err_f = (
            np.take_along_axis(x, at, axis=0)[0] for x in (fwd, bwd, size, err)
        )
        kink = np.abs(fwd_f - bwd_f) > JAC_SMOOTH * size_f + 4.0 * err_f
        slack = JAC_TOL * peak[np.newaxis, :] + JAC_FLOOR * top
        contradicts = np.abs(a[np.newaxis] - cen) > 10.0 * err + slack[np.newaxis]
        everywhere = np.all(~resolvable | contradicts, axis=0)
        # A noisier step's say is a veto, and only where it bears the analytic
        # entry out, within twice its own bound: one that merely fails to
        # contradict it at ten times that bound would excuse any error.
        heard = finite & (err <= JAC_HEARD * size)
        vetoed = np.any(
            heard & (np.abs(a[np.newaxis] - cen) <= 2.0 * err + slack[np.newaxis]), axis=0
        )
        off = any_res & (~np.isfinite(a) | (~kink & everywhere & ~vetoed))
        best = np.argmin(np.where(resolvable, err, np.inf), axis=0)
        d_best = np.take_along_axis(cen, best[np.newaxis], axis=0)[0]
        for i, j in zip(*np.nonzero(off), strict=True):
            finite_a = np.isfinite(a[i, j]) and peak[j] > 0
            e = float(abs(a[i, j] - d_best[i, j]) / peak[j]) if finite_a else float("inf")
            key = (int(i), int(j))
            if key not in out or e > out[key]["off"]:
                out[key] = {
                    "entry": key,
                    "t": float(t),
                    "analytic": float(J[i, j]),
                    "difference": float(d_best[i, j] / scale[j]),
                    "off": e,
                }
    return sorted(out.values(), key=lambda m: -m["off"])


def check_jacobian_values(base: Base) -> Verdict:
    def go():
        model = load(base.job.path)
        states = _states(base.job)
        worst: dict[tuple[int, int], dict] = {}
        for t, y in states:
            found = jacobian_misfits(model, [y], t=t)
            if found is None:
                return Verdict(
                    "skip", note="no analytic Jacobian: Model.jacobian differences the RHS"
                )
            for m in found:
                if m["entry"] not in worst or m["off"] > worst[m["entry"]]["off"]:
                    worst[m["entry"]] = m
        if worst:
            names = list(model.species_names)
            ranked = sorted(worst.values(), key=lambda m: -m["off"])
            shown = ", ".join(
                f"d{names[m['entry'][0]]}/d{names[m['entry'][1]]} {m['off']:.1e}"
                for m in ranked[:5]
            )
            return Verdict(
                "diff",
                ranked[0]["off"],
                f"{len(ranked)} analytic entries off the differences (of their column's peak): {shown}",
                {"off": [{**m, "entry": list(m["entry"])} for m in ranked[:50]]},
            )
        return Verdict("pass", 0.0, f"every judged entry agrees at {len(states)} states")

    return _guard(go)


def check_transform(base: Base, kind: str) -> Verdict:
    """The model file transformed (``_transforms.py``, #1305) and run again: the
    answer must transform with it. Every other check here starts from the one
    loaded model, so a bug in the loader, the model build or the parser makes
    them agree on the wrong answer; this one reads the file a second way. Its
    trajectories are taken by name and judged as every path is, with
    ``Base.compare``: a transform changes the order of floating-point sums, so
    equality is not what is asked."""

    def go():
        with tempfile.TemporaryDirectory(prefix=f"differential_{kind}_") as d:
            try:
                tr = transform(kind, base.job.path, Path(d))
            except Inapplicable as e:
                return Verdict("skip", note=f"{kind} does not apply: {e}")
            c = tr.time_scale
            job = Job(
                **{
                    **base.job.__dict__,
                    "path": tr.path,
                    "t_start": base.job.t_start / c,
                    "t_end": base.job.t_end / c,
                }
            )
            result, _ = run(job)
        want = base.species_names
        # An SBML id bngsim cannot spell as it is (null, In, time, NaN: a word
        # its expressions reserve) is reported as _ant_<id>, and the map back
        # from a fresh name gives the id itself.
        spelled = {w[len("_ant_") :]: w for w in want if w.startswith("_ant_")}
        got = [tr.names.get(n, n) for n in result.species_names]
        got = [g if g in want else spelled.get(g, g) for g in got]
        if sorted(got) != sorted(want):
            odd = sorted(set(got) ^ set(want))[:5]
            return Verdict("diff", None, f"{kind}: the species are not the base's: {odd}")
        at = {n: i for i, n in enumerate(got)}
        x = np.asarray(result.species, dtype=float)[:, [at[n] for n in want]]
        return base.compare(x, f"{kind} ({tr.note}): ")

    return _guard(go)


# State-leak checks (issue #1307). Every other check runs a fresh model, by
# design; callers reuse one, and "the solver leaves scratch state in the
# user's Model, or drops state it should carry" is a family of its own (#786;
# #748, #705, #693). Each run here is compared with the base as every path is.

BATCH_FACTORS = (1.0, 1.1, 0.9, 1.05)
BATCH_THREADS = 4
# Attribution and branch stability (issue #1309). A DIFF says two paths
# disagree, not which is wrong, and a small own drift does not make an answer
# uncontested: on #1304's BIOMD0000000338 the KLU base moved 1e-7 at a tenfold
# tighter tolerance while dense and libRoadRunner sat 3.5% away, and dense once
# landed on KLU's branch. (KLU was right: it kept an exact, unstable 0 that the
# dense LU's rounding left. Since #1485 the dense solve keeps it too.)

ATTRIBUTION_TIGHTEN = 100.0
JITTER_RTOL = (0.5, 2.0)
#: The share of what a step may err by, ``rtol·|x| + atol``, that the stable
#: check moves each species' start up by: a start the solver cannot tell from
#: the base's. An answer that moves past its bound from it holds an unstable
#: solution by its rounding alone, which no jittered grid or tolerance shows
#: where the rounding keeps it exactly. BIOMD0000000908's S = 0 is one: its
#: clearance law is -n·S on a reaction that consumes S, so S' = +0.277·S. The
#: file's species order kept S at 0; reversed, the dense solve's rounding left
#: 3.6e-19 at t = 10, which grew to 1.09e+134 of the peak by t = 300. The dense
#: solve now reads S's row, which holds S alone while S = 0, on its own, so both
#: orders keep it; a start moved off 0 still grows.
START_NUDGE = 1e-3


def _arm_runs(base: Base) -> dict[str, np.ndarray]:
    """The third arms, each a trajectory in the base's columns: the base's own
    route at ``ATTRIBUTION_TIGHTEN`` x tighter tolerances, the base on the
    other linear solver, and libRoadRunner for SBML where it is installed. An
    arm that does not run, does not apply, or does not finish in what is left
    of the model's cap is left out."""
    import bngsim

    job, out = base.job, {}

    def take(name, fn):
        # An arm that cannot run (libRoadRunner gives up, KLU is declined) says
        # nothing, and is left out of the attribution.
        with contextlib.suppress(Exception):
            out[name] = fn()

    f = ATTRIBUTION_TIGHTEN
    tight = Job(**{**job.__dict__, "rtol": job.rtol / f, "atol": job.atol / f})
    take("tighter", lambda: _species(run(tight)[0], base))
    if base.linear_solver == 1:
        take(
            "dense",
            lambda: _species(run(job, force_dense_linear_solver=True)[0], base),
        )
    elif bngsim._bngsim_core.HAS_KLU:
        take(
            "klu",
            lambda: _species(run(job, force_sparse_linear_solver=True)[0], base),
        )
    # libRoadRunner takes no wall-clock budget: past the deadline it is not asked.
    if Path(job.path).suffix != ".net" and (_DEADLINE is None or time.monotonic() < _DEADLINE):
        take("roadrunner", lambda: _roadrunner(base))
    return out


def _roadrunner(base: Base) -> np.ndarray:
    import roadrunner

    job = base.job
    r = roadrunner.RoadRunner(str(job.path))
    r.integrator.relative_tolerance = job.rtol
    r.integrator.absolute_tolerance = job.atol
    # A species' concentration, as bngsim reports it, is [id] in libRoadRunner
    # (the bare id is its amount); a rate rule's parameter is its id. As
    # rr_parity selects them.
    species = set(r.model.getFloatingSpeciesIds()) | set(r.model.getBoundarySpeciesIds())
    sel = [f"[{n}]" if n in species else n for n in base.species_names]
    out = r.simulate(job.t_start, job.t_end, job.n_points, sel)
    return np.asarray(out, dtype=float)


def _species(result, base: Base) -> np.ndarray:
    """A Result's species in the base's column order."""
    names = list(result.species_names)
    x = np.asarray(result.species, dtype=float)
    return x[:, [names.index(n) for n in base.species_names]]


def _worst(verdicts: list[tuple[str, Verdict]]) -> Verdict:
    """The verdict of several comparisons: the first DIFF if any is, else the
    first that is not a PASS, else a PASS. A SKIP of one (point 0 against a
    base too unconverged to judge) must not hide another's DIFF (a threaded
    point against the same point run alone, which needs no base)."""
    bad = [v for _label, v in verdicts if v.status != "pass"]
    if bad:
        return next((v for v in bad if v.status == "diff"), bad[0])
    return Verdict(
        "pass", max(v.value or 0.0 for _, v in verdicts), "; ".join(v.note for _, v in verdicts)
    )


def _solver(job: Job) -> dict:
    return {"rtol": job.rtol, "atol": job.atol, "max_steps": job.max_steps}


def _timeout() -> dict:
    """What is left of the model's cap, for a ``run`` or ``run_batch`` (``run_until``
    takes none: a kill at the cap still leaves the model's other rows)."""
    return {"timeout": _left()}


def _solver_failed(e: BaseException) -> bool:
    """A run the solver could not carry on: a ``SimulationError`` whose code
    bngsim files under ``solver.`` (#1702), as #1751's blow-ups are. Not a
    fault of the machinery around the solve (a lost event carry, a failed
    re-init), which ``Simulator.run`` also raises as a ``SimulationError``
    (``run.failed``), and which the checks report as EXCEPTION."""
    import bngsim

    return isinstance(e, bngsim.SimulationError) and str(e.code or "").startswith("solver.")


def _failed_path(base: Base, label: str, e: Exception) -> Verdict:
    """The row of a path that raised where the base ran, against a base with
        no reference (where ``Base.compare`` says SKIP: its tenfold tighter run
        failed, or no species it resolves moves by at most
    :data:`UNJUDGEABLE_DRIFT` at it). Its answer would not
        be judged there, so neither is its failure: SKIP, saying both. Since #1751
        a run that leaves through minus infinity raises where it returned the
        blown-up values, and BIOMD0000000758's second restart leg at rtol 1e-6 is
        one, on a base that moves by 0.41 at a tenfold tighter tolerance: its row
        was that SKIP until then. Asked only of a run after the restart's stop, a
        path the base's own run is not: a reused run repeats the base's, so its
        failure is a finding whatever the base's reference (check_reuse). Against
        a judged base, and for a timeout, a refusal or an error that is not a
        solver failure (:func:`_solver_failed`), ``e`` is raised again: the row's,
        as before."""
    if _timed_out(e) or _declined(e) or not _solver_failed(e):
        raise e
    # Short, so that the verdict file's 200 characters keep both halves.
    if base.drift_error:
        why = "the base's run at a tenfold tighter tolerance did not complete"
    elif not base.resolved().any():
        why = "every species of the base is within its atol of zero"
    elif not base.judged().any():
        why = f"the base moves by {base.drift:.1e} at a tenfold tighter tolerance"
    else:
        raise e
    return Verdict(
        "skip",
        None,
        f"{label}no reference ({why}), and this path fails ({e.code}; {_first_line(e)[:200]})",
    )


def check_restart(base: Base) -> Verdict:
    """A run to the middle sample, continued to the end, is the base. Leg by
    leg with ``run_until`` on one Simulator, which carries the events' trigger
    state and pending delays across the stop (#693); and, for a model without
    events, a fresh Model given the state saved at the middle, which cannot
    know which triggers were already true and so is not asked to."""
    import bngsim

    def go():
        job = base.job
        n = job.n_points
        m = (n - 1) // 2
        t_mid = job.t_start + (job.t_end - job.t_start) * m / (n - 1)
        out = []

        # Only the run after the stop is a path the base's run is not: a
        # failure there is _failed_path's to judge; anywhere else it is the row's.
        sim = bngsim.Simulator(load(job.path), method="ode", **job.sim)
        if job.t_start != 0.0:
            sim.set_time(job.t_start)
        first = sim.run_until(t_mid, n_points=m + 1, **_solver(job))
        label = "run_until to the middle and on: "
        try:
            second = sim.run_until(job.t_end, n_points=n - m, **_solver(job))
        except Exception as e:
            out.append(("run_until", _failed_path(base, label, e)))
        else:
            legs = np.vstack([_species(first, base), _species(second, base)[1:]])
            out.append(("run_until", base.compare(legs, label)))

        model = load(job.path)
        if model._core.n_events == 0:
            sim = bngsim.Simulator(model, method="ode", **job.sim)
            head = sim.run(
                t_span=(job.t_start, t_mid), n_points=m + 1, **_solver(job), **_timeout()
            )
            state = np.asarray(sim.get_state(), dtype=float)
            fresh = bngsim.Simulator(load(job.path), method="ode", **job.sim)
            fresh.set_state(state, time=t_mid)
            label = "a fresh model from the middle's state: "
            try:
                tail = fresh.run(
                    t_span=(t_mid, job.t_end), n_points=n - m, **_solver(job), **_timeout()
                )
            except Exception as e:
                out.append(("fresh", _failed_path(base, label, e)))
            else:
                joined = np.vstack([_species(head, base), _species(tail, base)[1:]])
                out.append(("fresh", base.compare(joined, label)))
        return _worst(out)

    return _guard(go)


def check_reuse(base: Base) -> Verdict:
    """A second run is the base: a second ``run()`` on the same Simulator, and
    a first one on a second Simulator over the same Model, each after the
    first run is undone with ``snapshot()``/``restore()`` (species, parameters,
    and the events' trigger state, #693). ``Model.reset()`` restores species
    only, so an event that writes a parameter would leave it written; restore
    is the documented way back."""
    import bngsim

    def go():
        job = base.job
        span = {"t_span": (job.t_start, job.t_end), "n_points": job.n_points, **_solver(job)}
        out = []

        sim = bngsim.Simulator(load(job.path), method="ode", **job.sim)
        snap = sim.snapshot()
        sim.run(**span, **_timeout())
        sim.restore(snap)
        again = sim.run(**span, **_timeout())
        out.append(
            ("run", base.compare(_species(again, base), "a second run() on one Simulator: "))
        )

        model = load(job.path)
        first = bngsim.Simulator(model, method="ode", **job.sim)
        snap = first.snapshot()
        first.run(**span, **_timeout())
        first.restore(snap)
        second = bngsim.Simulator(model, method="ode", **job.sim).run(**span, **_timeout())
        out.append(
            ("model", base.compare(_species(second, base), "a second Simulator on one Model: "))
        )
        return _worst(out)

    return _guard(go)


def check_batch(base: Base) -> Verdict:
    """``run_batch`` on ``BATCH_THREADS`` threads is the same points run one
    at a time, and its unchanged point is the base. The points scale the
    first parameter a sensitivity run would take (``sens_params``); a model
    with none runs the same point four times, which still asks whether the
    threads share anything."""
    import bngsim

    def go():
        job = base.job
        model = load(job.path)
        knobs = sens_params(model)
        if knobs:
            p, v = knobs[0], float(model.get_param(knobs[0]))
            points = [{p: v * f} for f in BATCH_FACTORS]
        else:
            points = [{} for _ in BATCH_FACTORS]
        kw = {
            "t_span": (job.t_start, job.t_end),
            "n_points": job.n_points,
            "params": points,
            **_solver(job),
        }
        # One at a time first: a point that does not integrate alone (a model
        # at the edge of its domain, moved 10% off its own parameter) is not
        # the batch's to judge. Threads failing where it runs is.
        try:
            serial = bngsim.Simulator(load(job.path), method="ode", **job.sim).run_batch(
                **kw, **_timeout()
            )
        except bngsim.SimulationError as e:
            first = str(e).splitlines()[0][:200]
            return Verdict(
                "skip", note=f"a point of the sweep does not run one at a time: {first}"
            )
        sim = bngsim.Simulator(model, method="ode", **job.sim)
        threaded = sim.run_batch(num_processors=BATCH_THREADS, **kw, **_timeout())
        out = [("point 0", base.compare(_species(threaded[0], base), "the batch's own point: "))]
        for i, (a, b) in enumerate(zip(threaded, serial, strict=True)):
            # Each point on its own species' peaks: a point is the base's model
            # at another parameter, so its own values, not the base's, are the
            # scale a difference is read on.
            # Every species, on its own move at the tighter tolerance: this
            # needs no converged base, only the two runs of one point.
            ref = _species(b, base)
            peak = _check.differences(ref, ref)[1]
            every = np.full(peak.shape, not base.drift_error)
            m, rel, j = base.margin(
                _species(a, base), ref, peak=peak, mask=every, own=base.resolved(peak)
            )
            who = f" ({base.species_names[j]})" if j is not None else ""
            note = (
                f"point {i} on {BATCH_THREADS} threads against one at a time: {rel:.2e} of a "
                f"species' peak, {m:.2g} of its allowance{who}"
            )
            out.append((f"point {i}", Verdict("pass" if m <= 1.0 else "diff", rel, note)))
        return _worst(out)

    return _guard(go)


def contested(rows: dict[str, dict]) -> bool:
    """Whether a model's rows mark it contested: its ``stable`` row reads DIFF
    (the answer jumps under a jittered grid, tolerance or start), or a DIFF's third
    arms split between its two sides (#1304's BIOMD0000000339 before #1485: KLU
    at a hundredfold tighter tolerance sided with KLU, the dense solver with
    dense). Its DIFFs are real but unattributed, its PASSes
    luck. ``rows`` maps a check to ``{"status", "extra"}``, as a report holds
    them."""
    for check, row in rows.items():
        extra = row.get("extra") or {}
        if check == "stable" and row.get("status") == "diff":
            return True
        if (extra.get("attribution") or {}).get("verdict") == "split":
            return True
    return False


def attribute(base: Base, v: Verdict, arms: dict[str, np.ndarray] | None = None) -> dict:
    """Which side of a DIFF each third arm agrees with: the comparison's
    ``reference`` (the base, or the path it was judged against), its
    ``path``, ``both`` (the arm is within every species' allowance of each), or
    ``neither``. Its ``verdict`` is the one side every arm that took one
    took, ``split`` where they differ (the model is contested), or
    ``unattributed``."""
    arms = _arm_runs(base) if arms is None else arms
    sides = {}
    for name, x in arms.items():
        # Each as a share of the species' allowance, the comparison's own bound.
        to_ref, to_path = base.margin(x, v.ref_x)[0], base.margin(x, v.path_x)[0]
        near_ref, near_path = to_ref <= 1.0, to_path <= 1.0
        side = {(True, False): "reference", (False, True): "path", (True, True): "both"}.get(
            (near_ref, near_path), "neither"
        )
        sides[name] = {"side": side, "to_reference": to_ref, "to_path": to_path}
    taken = {a["side"] for a in sides.values() if a["side"] in ("reference", "path")}
    verdict = taken.pop() if len(taken) == 1 else ("split" if taken else "unattributed")
    return {"verdict": verdict, "arms": sides}


def check_stable(base: Base) -> Verdict:
    """The base's answer under a jittered grid (one point fewer, one more,
    twice as many) and tolerance (rtol x0.5, x2), and from a start moved by
    :data:`START_NUDGE` of what a step may err by: a jump past the bound marks
    the model contested, its DIFFs real but unattributed and its PASSes luck.
    So does any of these reruns that the solver cannot carry on where the base
    ran (bngsim's ``solver.*`` error codes, :func:`_solver_failed`): since
    #1751 a run that leaves through minus infinity raises where it returned the
    blown-up values, and MODEL1911100005's at rtol x2 is one, on a base that
    runs. Any other error is the check's own, EXCEPTION. The nudged start's jump counts only where its first row after the
    start is still within the bound: the perturbation grew.
    A grid of another length is read at its last point, which every grid
    shares; twice as many at every other point, which are the base's. Each
    rerun has what is left of the model's cap: one it stops makes the check
    TIMEOUT, its own row only."""

    def go():
        # Where nothing could jump past the bound, SKIP, said why, as
        # Base.compare says it: a base whose tighter run failed (every
        # allowance is inf) or one whose every species is within its atol of
        # zero. Every species is judged here, one that moves past
        # UNJUDGEABLE_DRIFT on an allowance of ten times its move, one the run
        # does not resolve on the run's whole scale: a jump past that is
        # contested.
        if base.drift_error or not base.resolved().any():
            return base.compare(base.x, "stable: ")
        job, jumps = base.job, {}
        n = job.n_points
        every = np.ones(base.atols.shape, dtype=bool)
        # The tighter run's drift alone: the spread reads the run at twice the
        # tolerance, one of this check's own jitters, which would forgive it.
        tight = base.drift_abs
        mine = base.resolved()

        def rerun(label: str, fn):
            """The rerun's species, or None where it fails where the base ran,
            which is recorded as a jump. A timeout or any other error is the
            check's own (TIMEOUT, EXCEPTION)."""
            try:
                return _species(fn()[0], base)
            except Exception as e:
                if _timed_out(e) or not _solver_failed(e):
                    raise
                jumps[f"{label}, from which the run fails ({e.code}; {_first_line(e)[:160]})"] = (
                    float("inf")
                )
                return None

        for label, m in (
            ("n_points-1", n - 1),
            ("n_points+1", n + 1),
            ("2x the points", 2 * n - 1),
        ):
            if m < 2:
                continue
            x = rerun(label, lambda m=m: run(Job(**{**job.__dict__, "n_points": m})))
            if x is None:
                continue
            if m == 2 * n - 1:
                g = base.margin(x[::2], mask=every, drift=tight, own=mine)[0]
            else:
                g = base.margin(x[-1:], base.x[-1:], mask=every, drift=tight, own=mine)[0]
            if g > 1.0:
                jumps[label] = g
        # Each tolerance jitter is read against the scatter the OTHER one
        # shows (_check.spread): one tighter run understates what a correct run
        # strays by, and a jitter read against its own move forgives itself.
        # Where the other jitter moves less than the tighter run, the tighter
        # run's drift stands: BIOMD0000000787 at rtol x2 moves 3.0e-3 of a
        # species' peak where the x0.5 run moves 9e-5 and the tighter 1.2e-4,
        # and stays contested (runs at x1.5 and x3 do not clear it either).
        runs = {}
        for f in JITTER_RTOL:
            jittered = Job(**{**job.__dict__, "rtol": job.rtol * f, "atol": job.atol * f})
            runs[f] = rerun(f"rtol x{f:g}", lambda j=jittered: run(j))
        for f, x in runs.items():
            if x is None:
                continue
            drift = tight
            for g_, other in runs.items():
                if g_ != f and other is not None:
                    d_other, _ = _check.differences(other, base.x)
                    # the other run's move, as a scatter at the base's tolerance
                    drift = _check.spread(
                        drift, d_other * _check.SPREAD_FACTOR / max(g_, 1.0), base.peak
                    )
            g = base.margin(x, mask=every, scale=max(1.0, f), drift=drift, own=mine)[0]
            if g > 1.0:
                jumps[f"rtol x{f:g}"] = g
        nudged = f"a start nudged by {START_NUDGE:g} of a step's allowance"
        x = rerun(nudged, lambda: run(job, nudge=START_NUDGE))
        if x is not None:
            # Only a departure the nudge grew into counts. One already past the
            # bound at the first row after the start is the model's own laws
            # telling the two starts apart, `if(Bobs==0, kb, 0)` on a B its law
            # holds at exactly 0 (#1228), which no rounding breaks.
            g = base.margin(x, mask=every, drift=tight, own=mine)[0]
            if (
                g > 1.0
                and base.margin(x[1:2], base.x[1:2], mask=every, drift=tight, own=mine)[0] <= 1.0
            ):
                jumps[nudged] = g
        if jumps:
            shown = ", ".join(f"{k} {g:.1e}" if np.isfinite(g) else k for k, g in jumps.items())
            return Verdict(
                "diff",
                max(jumps.values()),
                f"contested: the answer jumps past its allowance (times it) under {shown}",
                {"contested": True, "jumps": jumps},
            )
        return Verdict("pass", 0.0, "the answer holds under a jittered grid, tolerance and start")

    return _guard(go)


def comma_locale() -> str | None:
    """A comma-decimal LC_NUMERIC this machine has, or None. Asked of a child
    process, so this one's locale is never set."""
    probe = (
        "import locale, sys\n"
        "for name in sys.argv[1:]:\n"
        "    try:\n"
        "        locale.setlocale(locale.LC_NUMERIC, name)\n"
        "    except locale.Error:\n"
        "        continue\n"
        "    if locale.localeconv()['decimal_point'] == ',':\n"
        "        print(name); break\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe, *COMMA_LOCALES], capture_output=True, text=True, timeout=60
    )
    return out.stdout.strip() or None


_LOCALE_PROBE = """
import json, locale, logging, sys, warnings
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
locale.setlocale(locale.LC_NUMERIC, sys.argv[1])
sys.path.insert(0, sys.argv[3])
import numpy as np
from _differential import Job, run
r, _ = run(Job.from_dict(json.loads(sys.argv[2])))
print(json.dumps(np.asarray(r.species, dtype=float).tolist()))
"""


def check_locale(base: Base, name: str | None, timeout: float = 600.0) -> Verdict:
    """The run in a child process under the comma-decimal locale ``name``."""
    if name is None:
        return Verdict("skip", note="no comma-decimal locale on this machine")

    def go():
        here = str(Path(__file__).resolve().parent)
        # The model's cap, where less of it is left than this run's own limit.
        limit = timeout if _DEADLINE is None else min(timeout, _left())
        try:
            out = subprocess.run(
                [sys.executable, "-c", _LOCALE_PROBE, name, json.dumps(base.job.as_dict()), here],
                capture_output=True,
                text=True,
                timeout=limit,
            )
        except subprocess.TimeoutExpired as e:
            if limit < timeout:  # the model's cap: TIMEOUT, this row only
                raise
            # Its own limit, where the run under C finished: a crash, as it read
            # before the cap. A run the locale stalls is this check's finding.
            return Verdict("exception", None, f"{type(e).__name__}: {_first_line(e)}")
        if out.returncode != 0:
            last = (out.stderr.strip().splitlines() or ["?"])[-1][:300]
            return Verdict("diff", None, f"runs under C, fails under {name}: {last}")
        return base.compare(json.loads(out.stdout.strip().splitlines()[-1]), f"{name}: ")

    return _guard(go)


# The SSA arm (issue #1310): checks that apply to an SSA job, and only to one.
SSA_CHECKS = ("ssa_cc_vs_interp", "ssa_backend_as_asked")


# The NF arm (issue #1312): checks that apply to an NF job, and only to one.
NF_CHECKS = ("nf_reject_vs_exact",)


def checks_for(job: Job, checks=CHECKS) -> tuple[str, ...]:
    """The checks of ``checks`` that apply to ``job``'s method."""
    if job.method == "ssa":
        return tuple(c for c in checks if c in SSA_CHECKS)
    if job.method == "nf":
        return tuple(c for c in checks if c in NF_CHECKS)
    return tuple(c for c in checks if c not in SSA_CHECKS + NF_CHECKS)


def _ssa_replicate(job: Job, compiled: bool, seed: int):
    """One replicate over ``job``'s grid, run a sample interval at a time from
    where the last stopped, the interval ``i`` at seed ``seed * 1_000_003 + i``
    (the same on both sides, so equal propensities give equal draws). Returns
    the species at each sample time (``None`` for a replicate left out), the
    propensity backend, the firings so far, and whether the clock stopped it.
    A replicate is left out once it has fired more than
    ``SSA_REPLICATE_MAX_FIRINGS``, or once one interval runs past
    ``SSA_REPLICATE_TIMEOUT``, where the count is never looked at."""
    import bngsim

    kw = {} if compiled else {"codegen": False}
    sim = bngsim.Simulator(load(job.path), method="ssa", **kw)
    times = np.linspace(job.t_start, job.t_end, job.n_points)
    rows, fired, backend = [], 0, None
    for i in range(len(times) - 1):
        try:
            r = sim.run(
                t_span=(float(times[i]), float(times[i + 1])),
                n_points=2,
                seed=seed * 1_000_003 + i,
                timeout=SSA_REPLICATE_TIMEOUT,
            )
        except bngsim.SimulationTimeout:
            return None, backend, fired, True
        species = np.asarray(r.species, dtype=float)
        rows.extend(species if i == 0 else species[1:])
        backend = r.ssa_diagnostics.get("propensity_backend", "unknown")
        fired += int(r.solver_stats.get("n_steps", 0))
        if fired > SSA_REPLICATE_MAX_FIRINGS:
            return None, backend, fired, False
    return np.asarray(rows), backend, fired, False


def _ssa_runs(
    job: Job,
    compiled: bool,
    n: int | None = None,
    *,
    seeds=None,
    give_up: int | None = None,
    give_up_clocked: int | None = None,
) -> tuple[list[np.ndarray], set[str], list[int], list[int], list[int]]:
    """Replicates (``_ssa_replicate``) at ``seeds`` (``n``, or ``job.n_rep``,
    of them from ``job.seed`` on): the species trajectories of those kept, the
    propensity backends reported, each kept one's firings, the seeds left out,
    and those of them the clock stopped. It stops at ``give_up`` seeds left
    out, or ``give_up_clocked`` stopped by the clock. ``compiled`` is the
    default Simulator (``codegen=True`` is refused for SSA: the default builds
    cc, or mir, where a compiler is), the other ``codegen=False``."""
    if seeds is None:
        seeds = range(job.seed, job.seed + (job.n_rep if n is None else n))
    out, backends, fired, over, clocked = [], set(), [], [], []
    for seed in seeds:
        traj, backend, count, clock = _ssa_replicate(job, compiled, seed)
        if backend is not None:
            backends.add(backend)
        if traj is None:
            over.append(seed)
            if clock:
                clocked.append(seed)
            if (give_up is not None and len(over) >= give_up) or (
                give_up_clocked is not None and len(clocked) >= give_up_clocked
            ):
                break
            continue
        out.append(traj)
        fired.append(count)
    return out, backends, fired, over, clocked


def _all_elementary(job: Job) -> bool:
    """Every reaction mass action: the compiled and interpreted propensities
    then compute the same doubles, and a seed's draws must agree one for one."""
    reactions = load(job.path)._core.codegen_data()["reactions"]
    return all(r["type"] == "elementary" for r in reactions)


# Compiled propensities serve exact SSA on mass-action models without events,
# up to a size (GH #190), and since #2363 on laws that read functions, less
# those _ssa_rate_c declines (a table function, a rate rule, a function of the
# clock); bngsim runs every other model interpreted whatever is asked, and a
# machine without a compiler runs them all so. Before #2363 the rr_ssa corpus
# had 23 models compiled, 8 mass-action models not, and 235 with functional
# laws not.
_NOT_COMPILED = (
    "the default ran interpreted as well: compiled propensities serve exact SSA on "
    "models the engine and the propensity compiler both take, on a machine with a "
    "compiler"
)


#: The most firings a replicate of the compiled-against-interpreted check runs:
#: a count, not seconds, so a runner's speed does not decide a row (#1555).
#: Since #2363 compiles rate laws that read functions, the check runs an
#: ensemble each way on most of rr_ssa's models, where it skipped all but 23.
#: Over their own windows the busiest fire 10^8 to 10^9 times a replicate
#: (BIOMD0000000762: 1.2 billion; 67 s compiled and 202 s interpreted on an M1
#: Max), so eleven rows passed the nightly's 1500 s cap and the path-agreement
#: job its 180 minutes from 2026-12-17, with no report. A job that fires more
#: than this over its window runs both ensembles over the start of it that
#: holds about this many firings (``_ssa_probe``), and its rows say so.
SSA_CHECK_MAX_FIRINGS = 5_000_000

#: The probe's first segment is this many decades short of the whole window.
SSA_PROBE_DECADES = 4

#: The most firings a replicate of the ensembles may take over the window
#: before it is left out: a count, so the seeds a row keeps do not depend on
#: the runner. The probe sizes the window from one replicate, and other seeds
#: of the same model can fire far more over it: BIOMD0000000760's about 1e7
#: where the probe's fired under 5e6; BIOMD0000000886, bistable, 7,421 at seed 1
#: and 1.42e9 at seed 12 over t=0->16; BIOMD0000000687 about 100 over t=0->3.5
#: at most seeds and past 1e7 at about one in four. A burst at the start can
#: also put a replicate's firings before the probe's first look
#: (BIOMD0000000885: 1e8 by t = 5e-8).
SSA_REPLICATE_MAX_FIRINGS = 4 * SSA_CHECK_MAX_FIRINGS

#: The wall time one sample interval of a replicate may take: a backstop for a
#: replicate that fires without bound inside one interval, where the count is
#: never looked at (BIOMD0000000552 fires 129 times to t = 150 at seed 1 and
#: never reaches it at seed 10, interpreted or compiled; #1603 describes the
#: kind). bngsim's SSA takes no firing cap, so seconds are the only bound
#: inside a run. An interval that takes this long has fired past
#: SSA_REPLICATE_MAX_FIRINGS on any model that costs under 6 us a firing, so it
#: leaves out only seeds the count would: interpreted, rr_ssa's models cost
#: 0.15 us a firing at the median and 2.9 us at most among those that fire
#: more than 1e5 times over their window (M1 Max; eight whose runs ran away
#: were not timed).
SSA_REPLICATE_TIMEOUT = 120.0

#: Seeds the clock stops before the row compares nothing: each costs
#: SSA_REPLICATE_TIMEOUT, so they bound the row's wall time. A model with
#: seeds that fire without bound has three such within its first few.
SSA_MAX_RUNAWAY_SEEDS = 3

#: Where the interpreter leaves out more than half the seeds, the window
#: shrinks tenfold, at most this many times; past that the row compares
#: nothing.
SSA_WINDOW_SHRINKS = 2


def _ssa_probe(job: Job) -> tuple[Job | None, set[str], str]:
    """The window the check's ensembles run over (``None`` for none), the
    propensity backends the default reported, and why the window is short of
    the job's ("" where it is not).

    One replicate of the default at ``job.seed`` runs on from where it stopped
    over segments that double, the first ``SSA_PROBE_DECADES`` decades short of
    the window, until it has fired more than ``SSA_CHECK_MAX_FIRINGS`` or
    reached the window's end. A rate that grows tenfold in a time unit
    (BIOMD0000000783 fires 526 times to t = 10 and does not reach t = 100 in a
    minute) is followed segment by segment, where a prefix grown tenfold at a
    time overshoots the budget without bound. The window ends where the count
    reached the budget, interpolated in the last segment, to two significant
    figures, so a count that moves in its last digits across platforms leaves
    it where it was. A segment past ``SSA_REPLICATE_TIMEOUT`` ends the window
    where the one before it did."""
    import bngsim

    sim = bngsim.Simulator(load(job.path), method="ssa")
    backends: set[str] = set()
    t, total, k = job.t_start, 0, 0
    step = (job.t_end - job.t_start) * 10.0**-SSA_PROBE_DECADES
    while t < job.t_end:
        end = min(t + step, job.t_end)
        try:
            r = sim.run(
                t_span=(t, end), n_points=2, seed=job.seed + k, timeout=SSA_REPLICATE_TIMEOUT
            )
        except bngsim.SimulationTimeout:
            why = (
                f"a replicate's run from t={t:g} to t={end:g} took past "
                f"{SSA_REPLICATE_TIMEOUT:g} s, firing without bound"
            )
            return (replace(job, t_end=t) if t > job.t_start else None), backends, why
        backends.add(r.ssa_diagnostics.get("propensity_backend", "unknown"))
        fired = int(r.solver_stats.get("n_steps", 0))
        if total + fired > SSA_CHECK_MAX_FIRINGS:
            at = t + (end - t) * (SSA_CHECK_MAX_FIRINGS - total) / fired
            span = min(float(f"{at - job.t_start:.2g}"), job.t_end - job.t_start)
            why = (
                f"a replicate fired {total + fired:.3g} times to t={end:g}, past the "
                f"check's {SSA_CHECK_MAX_FIRINGS:.3g} a replicate"
            )
            return replace(job, t_end=job.t_start + span), backends, why
        total, t, k, step = total + fired, end, k + 1, 2 * step
    return job, backends, ""


def check_ssa(job: Job, checks=SSA_CHECKS) -> dict[str, Verdict]:
    """Compiled propensities against interpreted ones, seed for seed (#1310).

    Every seed's trajectory equal is a PASS. Where they are not, a model of
    mass-action laws alone is a DIFF (both compute the same doubles there, so
    the event sequence must match draw for draw); any other, where rounding in
    a functional law can change a selection, is judged in distribution, by the
    ensemble verdict the SSA parity suites use (``differ.ensemble_verdict`` at
    ``ensemble_k_for(n_rep)``). ``ssa_backend_as_asked`` asks that
    ``codegen=False`` ran the interpreter and the default compiled code, as
    ``backend_as_asked`` does for ODE."""
    # _core, the SSA suites' statistics, sits beside this directory, which a
    # caller that put only this one on the path does not reach.
    parity = str(Path(__file__).resolve().parents[1])
    if parity not in sys.path:
        sys.path.insert(0, parity)
    from _core import differ, oracles

    out: dict[str, Verdict] = {}
    if job.n_rep < 1:
        # No seed to compare: no ensemble is a PASS of nothing, and no backend
        # is a "codegen=False ran []" that is no finding either.
        v = Verdict("skip", note=f"no replicates asked (n_rep {job.n_rep})")
        return {c: v for c in checks}
    try:
        # The Simulator builds a propensity library only for a model it finds
        # eligible, before any run: without one there is nothing compiled to tell
        # apart, and no replicate is run (the corpus's slowest take one past the
        # nightly's cap). #1213's class, codegen=False ignored, needs a default
        # that compiles, so ssa_backend_as_asked has nothing to ask either.
        import bngsim

        if not getattr(bngsim.Simulator(load(job.path), method="ssa"), "_ssa_propensity_lib", ""):
            v = Verdict("skip", note=_NOT_COMPILED)
            return {c: v for c in checks}
        # The probe's replicate says whether the default compiles: where the
        # engine declines the library, one codegen=False run over its first
        # segment is all either check reads, not an ensemble of each.
        part, probe_backends, why = _ssa_probe(job)
        if part is None:
            v = Verdict("skip", note=f"no window to compare: {why}")
            return {c: v for c in checks}
        comp_backends = set(probe_backends)
        over, clocked, runaway, unmatched, dropped, shrunk = [], [], [], [], [], 0
        seeds = list(range(part.seed, part.seed + part.n_rep))
        if probe_backends == {"interpreted"}:
            comp = []
            first = (job.t_end - job.t_start) * 10.0**-SSA_PROBE_DECADES
            first_job = replace(job, t_end=job.t_start + first, n_points=2)
            interp, interp_backends, _, _, _ = _ssa_runs(first_job, compiled=False, n=1)
        else:
            # The interpreter is the reference: a seed it leaves out fires far
            # past the window's budget, and both sides leave it out. Where it
            # leaves out more than half, the window shrinks tenfold.
            while True:
                interp, interp_backends, _, over, now = _ssa_runs(
                    part,
                    compiled=False,
                    give_up=part.n_rep // 2 + 1,
                    give_up_clocked=SSA_MAX_RUNAWAY_SEEDS - len(clocked),
                )
                clocked += now
                if len(clocked) >= SSA_MAX_RUNAWAY_SEEDS:
                    v = Verdict(
                        "skip",
                        note=f"no window to compare: seeds {clocked} each ran past "
                        f"{SSA_REPLICATE_TIMEOUT:g} s interpreted in one sample interval, "
                        "firing without bound",
                    )
                    return {c: v for c in checks}
                if interp and 2 * len(over) <= part.n_rep:
                    break
                if shrunk == SSA_WINDOW_SHRINKS:
                    v = Verdict(
                        "skip",
                        note=f"no window to compare: over t={part.t_start:g}->"
                        f"{part.t_end:g}, the interpreter left out {len(over)} seeds "
                        f"{over}, more than half, each past "
                        f"{SSA_REPLICATE_MAX_FIRINGS:.3g} firings",
                    )
                    return {c: v for c in checks}
                span = float(f"{(part.t_end - part.t_start) / 10:.2g}")
                part, shrunk = replace(part, t_end=part.t_start + span), shrunk + 1
            seeds = [s for s in range(part.seed, part.seed + part.n_rep) if s not in over]
            comp, backends, _, comp_over, runaway = _ssa_runs(
                part, compiled=True, seeds=seeds, give_up_clocked=1
            )
            comp_backends |= backends
            # A seed the compiled side alone leaves out by its count fired
            # differently: a finding where the draws must agree one for one,
            # and otherwise a seed left out of both sides.
            unmatched = [s for s in comp_over if s not in runaway]
            if unmatched and not runaway and not _all_elementary(part):
                dropped = unmatched
                interp = [t for s, t in zip(seeds, interp, strict=True) if s not in dropped]
                seeds = [s for s in seeds if s not in dropped]
    except Exception as e:  # noqa: BLE001 - no base, as for ODE
        v = Verdict("no_base", None, f"the SSA runs: {type(e).__name__}: {_first_line(e)}")
        return {c: v for c in checks}
    no_compiler = comp_backends == {"interpreted"}
    if "ssa_backend_as_asked" in checks:
        asked = {"codegen=False": sorted(interp_backends), "default": sorted(comp_backends)}
        if interp_backends != {"interpreted"}:
            out["ssa_backend_as_asked"] = Verdict(
                "diff", None, f"codegen=False ran {sorted(interp_backends)}", asked
            )
        elif no_compiler:
            out["ssa_backend_as_asked"] = Verdict("skip", note=_NOT_COMPILED, extra=asked)
        else:
            out["ssa_backend_as_asked"] = Verdict(
                "pass",
                note=f"codegen=False interpreted; default {sorted(comp_backends)}",
                extra=asked,
            )
    if "ssa_cc_vs_interp" in checks:
        if runaway:
            out["ssa_cc_vs_interp"] = Verdict(
                "diff",
                float(len(runaway)),
                f"seeds {runaway} kept interpreted and ran past "
                f"{SSA_REPLICATE_TIMEOUT:g} s compiled in one sample interval",
                {"seeds_past_timeout_compiled": runaway},
            )
        elif unmatched and not dropped:
            out["ssa_cc_vs_interp"] = Verdict(
                "diff",
                float(len(unmatched)),
                f"mass-action laws alone, and seeds {unmatched} fired past "
                f"{SSA_REPLICATE_MAX_FIRINGS:.3g} times compiled and not interpreted",
                {"seeds_differing": unmatched},
            )
        elif not interp and not no_compiler:
            out["ssa_cc_vs_interp"] = Verdict(
                "skip", note="no seed kept on both sides", extra={"seeds_left_out": over}
            )
        else:
            out["ssa_cc_vs_interp"] = _guard(
                lambda: _ssa_verdict(part, interp, comp, no_compiler, differ, oracles, seeds)
            )
    said, extra = "", {}
    if over:
        said += (
            f"; seeds {over} left out: each fired past {SSA_REPLICATE_MAX_FIRINGS:.3g} "
            "times interpreted"
        )
        timed = [s for s in clocked if s in over]
        if timed:
            said += f" ({timed} ran past {SSA_REPLICATE_TIMEOUT:g} s in one sample interval)"
        extra["seeds_left_out"] = over
    if dropped:
        said += (
            f"; seeds {dropped} left out: each fired past "
            f"{SSA_REPLICATE_MAX_FIRINGS:.3g} times compiled and not interpreted "
            "(functional laws)"
        )
        extra["seeds_left_out_compiled"] = dropped
    if why or shrunk:
        said += f"; over t={part.t_start:g}->{part.t_end:g} of the job's {job.t_end:g}"
        said += f": {why}" if why else ""
        if shrunk:
            said += (
                f"; the window shrunk tenfold {shrunk} time(s), where the interpreter "
                "left out more than half the seeds"
            )
        extra["window"] = [part.t_start, part.t_end]
    if said:
        out = {
            c: replace(v, note=v.note + said, extra={**v.extra, **extra}) for c, v in out.items()
        }
    return out


def _furthest_apart(mean_a, mean_b, names, differ) -> str:
    """The observable whose ensemble means are furthest apart, ``(n_time, n_obs)``
    each, on its own peak over finite means (at least 1). A non-finite
    disagreement (``differ.nonfinite_cells``) is furthest of all and the same
    blow-up on both sides is 0 (issue #2304); ``np.nanmax`` over the raw
    differences skipped a NaN and named another observable."""
    both = np.abs(np.stack([mean_a, mean_b]))
    peak = np.maximum(np.where(np.isfinite(both), both, 0.0).max(axis=(0, 1)), 1.0)
    same, disagree = differ.nonfinite_cells(mean_a, mean_b)
    with np.errstate(invalid="ignore"):
        gap = np.abs(mean_a - mean_b)
    gap = np.where(same, 0.0, np.where(disagree, np.inf, gap))
    return names[int(np.argmax(gap.max(axis=0) / peak))]


def _nonfinite_note(v: dict) -> str:
    """The cells an ensemble verdict counted as failing for the share of their
    replicates that is not finite (issues #2304, #2314), for a note that
    otherwise gives only the fraction of cells within K standard errors."""
    n = v.get("n_nonfinite_diff", 0)
    return f", {n} cell(s) disagreeing on how many replicates are not finite" if n else ""


def _ssa_verdict(job, interp, comp, no_compiler, differ, oracles, seeds=None) -> Verdict:
    """``interp`` and ``comp`` are the trajectories at ``seeds`` (``job.seed``
    on), in order."""
    if no_compiler:
        return Verdict("skip", note=_NOT_COMPILED)
    if seeds is None:
        seeds = range(job.seed, job.seed + len(interp))
    seeds = list(seeds)
    differing = [
        i for i, (a, b) in enumerate(zip(interp, comp, strict=True)) if not np.array_equal(a, b)
    ]
    n = len(interp)
    if not differing:
        return Verdict("pass", 0.0, f"all {n} seeds identical, draw for draw")
    if _all_elementary(job):
        return Verdict(
            "diff",
            float(len(differing)),
            f"mass-action laws alone, and {len(differing)} of {n} seeds differ "
            f"(first at seed {seeds[differing[0]]})",
            {"seeds_differing": [seeds[j] for j in differing]},
        )
    mean_a, sem_a, counts_a = oracles.ensemble_stats_finite(np.stack(interp))
    mean_b, sem_b, counts_b = oracles.ensemble_stats_finite(np.stack(comp))
    k = differ.ensemble_k_for(n)
    v = differ.ensemble_verdict(
        mean_a, sem_a, mean_b, sem_b, k=k, counts_a=counts_a, counts_b=counts_b
    )
    note = (
        f"{len(differing)} of {n} seeds differ draw for draw (functional laws); in "
        f"distribution {v['frac_pass']:.3f} of cells within {k:.2f} SE, max z {v['max_z']:.2f}"
        + _nonfinite_note(v)
    )
    extra = {"seeds_differing": len(differing), "frac_pass": v["frac_pass"], "max_z": v["max_z"]}
    return Verdict("pass" if v["passed"] else "diff", v["max_z"], note, extra)


#: The most replicates of each engine an NF check pools escalating a DIFF, the
#: way the stochastic suites do (30, then 100 each): a rung past it is not
#: walked, and the row says so. 30 walks the 30-replicate rung and not the 100
#: one, whatever the base. It's a count, not seconds (#1555). The budget was 300
#: wall seconds, which made the runner decide: IL7_Carmen's 30-replicate rung
#: took 174-334 s across runners, so it read PASS on most nights and DIFF on the
#: slowest. No row walked to 100 in eleven nightly-parity runs to 2026-11-08,
#: and the slowest rows' 70 more replicates (about 58 s each for
#: population_scaling) would be past any cap. The per-model cap (the NF arm's
#: ``--timeout`` in nightly-parity.yml, at which the pool kills the row) is the
#: only wall-clock limit left, a backstop sized above the slowest row's base
#: run plus this rung.
NF_ESCALATION_MAX_REPLICATES = 30


def _nf_runs(
    job: Job, engine: str, n: int | None = None, seed: int | None = None
) -> tuple[np.ndarray, list[str]]:
    """``n`` (``job.n_rep``) replicates of the BNG-XML at ``job.path`` on one
    network-free engine, ``nf_reject`` (NFsim) or ``nf_exact`` (RuleMonkey), at
    seeds ``seed`` (``job.seed``) on: the observables, ``(n, n_time, n_obs)``,
    and their names. ``job.sim`` is the sessions' options
    (``block_same_complex_binding``, ``molecule_limit``), the same for both.
    RuleMonkey does not take ``block_same_complex_binding=False``
    (:func:`check_nf` leaves it out of such a job)."""
    import bngsim

    cls = bngsim.NfsimSession if engine == "nf_reject" else bngsim.RuleMonkeySession
    sess = cls(str(job.path), **job.sim)
    out, names = [], []
    first = job.seed if seed is None else seed
    try:
        for i in range(job.n_rep if n is None else n):
            sess.initialize(seed=first + i)
            r = sess.simulate(job.t_start, job.t_end, job.n_points)
            out.append(np.asarray(r.observables, dtype=float))
            names = list(r.observable_names)
    finally:
        sess.destroy()
    return np.stack(out), names


class _OverBudget(RuntimeError):
    """A rung of escalation past :data:`NF_ESCALATION_MAX_REPLICATES`."""


def check_nf(job: Job, checks=NF_CHECKS) -> dict[str, Verdict]:
    """NFsim against RuleMonkey, in distribution (#1312).

    The two engines sample the same process by different algorithms, so their
    draws never match and their ensembles must: each observable's mean at each
    sample, against the ensemble verdict the SSA parity suites use
    (``differ.ensemble_verdict`` at ``ensemble_k_for(n_rep)``). A DIFF is
    escalated as bng_parity's NF track escalates one (``_run_escalation``: 30,
    then 100 replicates each, stopping where agreement stalls), within
    :data:`NF_ESCALATION_MAX_REPLICATES`, so finite-sample scatter clears and a
    real divergence stays. The limit counts replicates, so a seeded model reads
    the same on any runner. A known difference (the context symmetry factor of #281,
    #298, #300, #301) is a DIFF the baseline holds, so a new one alerts.

    A job recorded with ``block_same_complex_binding=False`` is a SKIP: RuleMonkey
    always blocks, so NFsim's runs of it have nothing to be compared with."""
    parity = str(Path(__file__).resolve().parents[1])
    if parity not in sys.path:
        sys.path.insert(0, parity)
    import bngsim
    from _core import differ, oracles

    # The stochastic suites' escalation of a DIFF, which bng_parity's NF track
    # walks (GH #69, #185): bng_stoch_run's, so the two read a DIFF alike.
    bng = str(Path(parity) / "bng_parity")
    if bng not in sys.path:
        sys.path.insert(0, bng)
    import bng_stoch_run as stoch

    if "nf_reject_vs_exact" not in checks:
        return {}
    if job.n_rep < 1:
        # No replicates: nothing to compare, and no NFsim run to be the base.
        return {
            "nf_reject_vs_exact": Verdict("skip", note=f"no replicates asked (n_rep {job.n_rep})")
        }
    if not job.sim.get("block_same_complex_binding", True):
        why = (
            "RuleMonkey left out: the job runs with block_same_complex_binding=False, which "
            "RuleMonkey does not take, so NFsim has nothing to be compared with"
        )
        return {"nf_reject_vs_exact": Verdict("skip", note=why)}
    try:
        reject, names_r = _nf_runs(job, "nf_reject")
    except Exception as e:  # noqa: BLE001 - no base, as for ODE
        v = Verdict("no_base", None, f"the NFsim runs: {type(e).__name__}: {_first_line(e)}")
        return {"nf_reject_vs_exact": v}

    def go():
        try:
            exact, names_e = _nf_runs(job, "nf_exact")
        except bngsim.ModelError as e:
            # RuleMonkey refuses by name what it does not model (compartments).
            raise _Declined(f"{type(e).__name__}: {_first_line(e)}") from e
        except RuntimeError as e:
            if "RuleMonkey support is not present" in str(e):
                return Verdict("skip", note=_first_line(e))
            if "RuleMonkey cannot honor this BNG XML" in str(e):
                # a refusal by name: a rule whose rate the two engines define
                # apart (TotalRate over a repeated component, ft_total_rate)
                raise _Declined(f"{type(e).__name__}: {_first_line(e)}") from e
            raise
        if not names_r:
            return Verdict("skip", note="the model has no observables to compare")
        if names_e != names_r:
            return Verdict(
                "diff", None, f"the observables differ: NFsim {names_r}, RuleMonkey {names_e}"
            )

        def judge(a, b):
            mean_a, sem_a, counts_a = oracles.ensemble_stats_finite(a[1])
            mean_b, sem_b, counts_b = oracles.ensemble_stats_finite(b[1])
            n = a[1].shape[0]
            k = differ.ensemble_k_for(n)
            v = differ.ensemble_verdict(
                mean_a, sem_a, mean_b, sem_b, k=k, counts_a=counts_a, counts_b=counts_b
            )
            worst = _furthest_apart(mean_a, mean_b, names_r, differ)
            judged[:] = [v, worst]
            note = (
                f"{n} replicates each: {v['frac_pass']:.3f} of cells within {k:.2f} SE, "
                f"max z {v['max_z']:.2f}" + _nonfinite_note(v) + f"; furthest apart: {worst}"
            )
            status = "pass" if v["passed"] else "diff"
            return status, v["frac_pass"], note, "frac_pass", differ.ENSEMBLE_PASS_FRAC

        def escalate(delta, seed, rung):
            # ``rung`` is the replicates each the pooled ensemble would hold
            if rung > NF_ESCALATION_MAX_REPLICATES:
                raise _OverBudget(
                    f"{rung} replicates each, past the most of {NF_ESCALATION_MAX_REPLICATES}"
                )
            more = [_nf_runs(job, e, delta, seed)[0] for e in ("nf_reject", "nf_exact")]
            return [(None, x, names_r) for x in more]

        judged: list = []
        pair = ((None, reject, names_r), (None, exact, names_e))
        status, frac, note, *_ = judge(*pair)
        status, frac, note, _, _, rungs, stalled = stoch._run_escalation(
            *pair,
            status,
            frac,
            note,
            "frac_pass",
            differ.ENSEMBLE_PASS_FRAC,
            n_rep_base=job.n_rep,
            seed_base=job.seed,
            compare=judge,
            escalate=escalate,
        )
        v, worst = judged
        extra = {
            "frac_pass": v["frac_pass"],
            "max_z": v["max_z"],
            "worst_observable": worst,
            "rungs": [list(r) for r in rungs],
            "stalled": stalled,
        }
        return Verdict(status, v["max_z"], note, extra)

    return {"nf_reject_vs_exact": _guard(go)}


def check_all(
    job: Job,
    locale_name: str | None,
    checks=CHECKS,
    deadline: float | None = None,
    on_verdict=None,
) -> dict[str, Verdict]:
    """Every check of ``checks`` on one model. A base that does not run is no
    reference: each check is then an exception on the base. Every run has
    until ``deadline`` (a ``time.monotonic()``): a check that has not finished
    by then is TIMEOUT, its own row only, where the runner's cap would take
    every row of the model (MODEL1006230049, 0053 and 0077 take 716-751 s of
    the nightly's 900 s, so any check added to every model tipped them over).
    ``on_verdict(check, verdict)`` hears each as it is reached, so a caller
    killed at the cap still has those."""
    global _DEADLINE
    _DEADLINE = deadline
    try:
        # Only the checks the job's method has: an SSA job the SSA arm's, an NF
        # job the NF arm's.
        checks = checks_for(job, checks)
        return _check_all(job, locale_name, checks, on_verdict or (lambda c, v: None))
    finally:
        _DEADLINE = None


class _Heard(dict):
    """The verdicts so far, each told to ``on_verdict`` as it is set."""

    def __init__(self, on_verdict):
        super().__init__()
        self.on_verdict = on_verdict

    def __setitem__(self, check, verdict):
        super().__setitem__(check, verdict)
        self.on_verdict(check, verdict)

    def update(self, other):
        for check, verdict in other.items():
            self[check] = verdict


def _check_all(job: Job, locale_name: str | None, checks, on_verdict) -> dict[str, Verdict]:
    if job.method in ("ssa", "nf"):
        heard = _Heard(on_verdict)
        heard.update((check_ssa if job.method == "ssa" else check_nf)(job, checks))
        return dict(heard)
    try:
        base = Base(job)
    except Exception as e:  # noqa: BLE001
        # No base, no reference: not a finding of this suite's (the parity suites
        # own a model that does not load or run), and not a pass either.
        v = Verdict("no_base", None, f"the base run: {type(e).__name__}: {str(e)[:300]}")
        return {c: _verdict_of(e) if _timed_out(e) else v for c in checks}
    out: dict[str, Verdict] = _Heard(on_verdict)

    def spent() -> Verdict | None:
        # No check starts past the deadline: one that builds and compiles
        # Simulators without running them (backend_as_asked) has no run to bound.
        try:
            _left()
        except Exception as e:  # noqa: BLE001 - SimulationTimeout, the cap spent
            return _verdict_of(e)
        return None

    if {"sens_runs", "sens_vs_plain"} & set(checks):
        v = spent()
        out.update({"sens_runs": v, "sens_vs_plain": v} if v else check_sens(base))
    one = {
        "ajac_vs_fdjac": check_ajac,
        "klu_vs_dense": check_klu,
        "cc_vs_interp": check_cc_vs_interp,
        "cc_vs_mir": check_cc_vs_mir,
        "grid": check_grid,
        "sparsity_covers_jacobian": check_sparsity,
        "backend_as_asked": check_backend,
    }
    for name, fn in one.items():
        if name in checks:
            out[name] = spent() or fn(base)
    if "locale" in checks:
        out["locale"] = spent() or check_locale(base, locale_name)
    # After every check main runs (#1308), in what is left of the model's cap.
    if "jacobian_values" in checks:
        out["jacobian_values"] = spent() or check_jacobian_values(base)
    # After every check main runs (#1305), in what is left of the model's cap:
    # four more runs ahead of locale could tip a slow model's locale row, which
    # the baseline holds, to TIMEOUT.
    for kind in TRANSFORMS:
        if kind in checks:
            out[kind] = spent() or check_transform(base, kind)
    # After every check main runs (#1307), in what is left of the model's cap.
    for name, fn in (("restart", check_restart), ("reuse", check_reuse), ("batch", check_batch)):
        if name in checks:
            out[name] = spent() or fn(base)
    # After every check main runs (#1311), in what is left of the model's cap:
    # steady_state() takes no timeout, and a kill still leaves the other rows.
    for name, method in STEADY_METHODS.items():
        if name in checks:
            out[name] = spent() or check_steady(base, method)
    # Every DIFF with two trajectories says which side the third arms take
    # (#1309), the arms run once per model however many DIFFs it has, each in
    # what is left of the model's cap; one that does not finish is left out.
    diffs = [v for v in out.values() if v.status == "diff" and v.path_x is not None]
    if diffs:
        try:
            arms = _arm_runs(base)
            for v in diffs:
                v.extra["attribution"] = attribute(base, v, arms)
        except Exception as e:  # noqa: BLE001 - attribution is advice, never a verdict
            for v in diffs:
                v.extra["attribution"] = {"verdict": "unattributed", "error": str(e)[:300]}
    # Last: five reruns of the base, the costliest of what #1309 adds, in what
    # is left once the DIFFs are attributed (a stable row carries no trajectory).
    if "stable" in checks:
        out["stable"] = spent() or check_stable(base)
    # After every check main runs (#2053), in what is left of the model's cap:
    # the previous engine against the held one, so that past the cap only their
    # own rows are TIMEOUT.
    if set(checks) & set(HELD_CHECKS):
        import _held_check as H

        for name, fn in zip(HELD_CHECKS, (H.check_held, H.check_held_sens), strict=True):
            if name in checks:
                out[name] = spent() or _guard(lambda fn=fn: fn(base))
    return {c: out[c] for c in checks if c in out}
