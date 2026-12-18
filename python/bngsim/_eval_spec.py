"""bngsim._eval_spec — serializable single-evaluation kernel (GH #203).

The HPC scheduler-free contract: bngsim is a clean, *stateless* single-evaluation
kernel; PyBNF (or any other frontend) owns the scheduler — multistart, bootstrap,
profile likelihood, Slurm/MPI fan-out. To distribute thousands of independent
evaluations, the driver needs a serializable description of *one* evaluation that
any worker process can materialize and run deterministically, plus checkpoint and
restart support.

:class:`EvaluationSpec` is that description: a frozen, JSON-serializable record of
``(model source, parameter vector, time grid, sensitivity set, solver options,
output selectors)``. It carries no live objects, no mutable optimization state,
and no objective/noise/loss layer (those are the frontend's — bngsim returns the
raw output + sensitivity *primitives*; see GH #194). ``evaluate()`` reconstructs a
:class:`~bngsim.Simulator` and runs it; for fixed inputs the result is
deterministic, so the same spec evaluated on any node yields the same arrays.
For a stochastic method (``method="ssa"``) the seed is one of those inputs: a
spec with ``seed`` set runs one trajectory everywhere, and a spec without one
draws a fresh seed from entropy on each :meth:`~EvaluationSpec.evaluate`, as
:meth:`bngsim.Simulator.run` does, and reports it on ``Result.seed`` (issue
#1517).

Pair a spec with :meth:`bngsim.Result.summary` for a compact what-came-back record
(full arrays persist via :meth:`bngsim.Result.save`).

Example
-------
>>> import bngsim
>>> spec = bngsim.EvaluationSpec(
...     model_source="model.net",
...     model_format="net",
...     t_span=(0.0, 100.0),
...     n_points=101,
...     params={"k1": 0.5},
...     sensitivity_params=("k1",),
...     outputs=("observable:Atot",),
... )
>>> blob = spec.to_json()                 # ship to a worker / checkpoint
>>> same = bngsim.EvaluationSpec.from_json(blob)
>>> result = same.evaluate()              # deterministic for fixed inputs
                                          # (and a seed, for method="ssa")
>>> grad = result.output_sensitivities(same.outputs)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bngsim._atol import ExactAtol
from bngsim._seed import _resolve_seed, derived_seeds

if TYPE_CHECKING:  # avoid import cycles at module load
    from bngsim._model import Model
    from bngsim._result import Result
    from bngsim._simulator import Simulator

# Model-source kinds EvaluationSpec knows how to materialize. The ``*_string``
# variants carry the model text inline in ``model_source`` (no filesystem); the
# others carry a path. Kept in lock-step with the Model.from_* loaders.
_PATH_FORMATS: frozenset[str] = frozenset({"net", "sbml", "antimony"})
_STRING_FORMATS: frozenset[str] = frozenset({"sbml_string", "antimony_string"})
_VALID_FORMATS: frozenset[str] = _PATH_FORMATS | _STRING_FORMATS


@dataclass(frozen=True)
class EvaluationSpec:
    """A serializable, stateless description of one bngsim evaluation.

    Parameters
    ----------
    model_source : str or os.PathLike
        For a path format (``net``/``sbml``/``antimony``), the model file path,
        a ``str`` or a :class:`os.PathLike` (stored as its ``str``, so the spec
        serializes as one built from the ``str`` does).
        For a ``*_string`` format, the inline model text.
    model_format : str
        One of ``"net"``, ``"sbml"``, ``"antimony"``, ``"sbml_string"``,
        ``"antimony_string"``.
    method : str
        Simulation method. Default ``"ode"`` (the only method with sensitivities).
    t_span : tuple[float, float]
        ``(t_start, t_end)`` integration interval.
    n_points : int
        Number of output time points (including ``t_start``, or
        ``output_start`` when one is set).
    output_start : float, optional
        Where the output starts, when that is after ``t_start``: the run
        integrates from ``t_start`` and returns ``n_points`` even times over
        ``(output_start, t_end)``. This is a SED-ML uniform time course whose
        ``outputStartTime`` is past its ``initialTime`` (issue #1493). ``None``
        (the default) outputs from ``t_start``. It takes
        ``sensitivity_params`` across the unreported part as
        ``carry_sensitivities`` does, and refuses ``sensitivity_ic``, which
        does not cross it.
    params : Mapping[str, float]
        Parameter overrides applied to the model before running (the θ vector).
    sensitivity_params : Sequence[str]
        Parameter names to compute forward output sensitivities for. Empty
        disables parameter sensitivities.
    sensitivity_ic : Sequence[str]
        Species names whose initial conditions to differentiate against.
    sensitivity_method : str
        CVODES sensitivity method (``"staggered"`` / ``"simultaneous"``).
    outputs : Sequence[str]
        Output selectors (``species:``/``observable:``/``expression:`` …) that
        the caller intends to read off the result. Recorded for provenance; not
        applied during integration.
    rtol : float, optional
        Relative solver tolerance. ``None`` uses the Simulator default.
    atol : float, sequence of float, ``"auto"`` or ``"tracking"``, optional
        Absolute solver tolerance. ``None`` uses the Simulator default. A
        sequence is the per-species tolerance of issue #196, ordered like
        ``Model.species_names`` and normalized to a tuple so the spec stays
        hashable and byte-stable; ``"auto"`` asks the worker to derive one from
        the model it materializes. Both survive the JSON round trip, so a
        decade-spanning model can be distributed at a tolerance that means
        something for every species. ``"tracking"`` is the over-time mode of
        issue #213 at its default depth — a token, so it round-trips too.
        A :class:`bngsim.TrackingAtol` with a non-default depth or an explicit
        ceiling does **not**: it is not JSON, and a spec is a wire format.
        A float is read as a ceiling, as :meth:`bngsim.Simulator.run` reads
        one (issue #1420); a :class:`bngsim.ExactAtol` holds every species to
        it exactly, and goes out as ``{"exact": value}``.
        Distribute the token, or the ceiling as a plain sequence.
    max_steps : int, optional
        Max internal solver steps per output point. ``None`` uses the default.
    model_sha256 : str, optional
        Hex SHA-256 of the model source (file bytes for a path format, the
        UTF-8 text for a ``*_string`` format). When set, :meth:`build_model`
        verifies the live source matches and raises on mismatch — a cluster
        integrity guard against a stale/edited model file on a shared filesystem.
    seed : int, optional
        The run's random seed, from 0 to 2**64 - 1, passed to
        :meth:`bngsim.Simulator.run` (issue #1517). A stochastic spec with a
        seed gives one trajectory on every node; without one, each
        :meth:`evaluate` draws a fresh seed and reports it on ``Result.seed``,
        so ``replace(spec, seed=result.seed)`` reruns that trajectory. An ODE
        spec reads it only to order simultaneous equal-priority events (GH
        #242). With ``output_start``, the output leg runs at ``seed``, which
        ``Result.seed`` reports, and the leg up to the output start at the
        second seed drawn from it, as :meth:`bngsim.Simulator.run_batch` draws
        its row seeds (issue #1365), so the two legs do not replay one stream.
        An unseeded stochastic spec draws that seed before the first leg, so
        its ``Result.seed`` reruns both. Emitted by :meth:`to_dict`
        only when set, so a spec without one keeps its bytes. SED-ML carries it
        as ``KISAO:0000488``.
    """

    model_source: str
    model_format: str = "net"
    method: str = "ode"
    t_span: tuple[float, float] = (0.0, 100.0)
    n_points: int = 101
    params: Mapping[str, float] = field(default_factory=dict)
    sensitivity_params: Sequence[str] = ()
    sensitivity_ic: Sequence[str] = ()
    sensitivity_method: str = "staggered"
    outputs: Sequence[str] = ()
    rtol: float | None = None
    atol: float | Sequence[float] | str | ExactAtol | None = None
    max_steps: int | None = None
    model_sha256: str | None = None
    output_start: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        # Normalize to canonical, immutable container types so two specs built
        # from a dict vs from kwargs compare equal and serialize identically.
        # Frozen dataclass ⇒ assign via object.__setattr__.
        if self.model_format not in _VALID_FORMATS:
            from bngsim._exceptions import UsageError

            raise UsageError(
                f"Unknown model_format {self.model_format!r}. "
                f"Expected one of {sorted(_VALID_FORMATS)}."
            )
        # A Path was accepted here and failed only at to_json() (issue #1924): read
        # it as its str, so the spec serializes, compares and hashes as one built
        # from the str does.
        source: object = self.model_source
        if isinstance(source, os.PathLike):
            if self.model_format in _STRING_FORMATS:
                from bngsim._exceptions import UsageError

                raise UsageError(
                    f"model_format={self.model_format!r} carries the model text in "
                    f"model_source, and got a path, {source!r}. Pass the file's "
                    "format instead (" + ", ".join(sorted(_PATH_FORMATS)) + ").",
                    code="usage.invalid_argument",
                    details={"argument": "model_source", "model_format": self.model_format},
                )
            source = os.fspath(source)
        if not isinstance(source, str):
            from bngsim._exceptions import UsageError

            raise UsageError(
                "model_source must be a str (a path, or the model text for a *_string "
                f"format) or an os.PathLike, got {type(source).__name__}: {source!r}",
                code="usage.invalid_argument",
                details={"argument": "model_source", "type": type(source).__name__},
            )
        object.__setattr__(self, "model_source", source)
        ts = tuple(float(x) for x in self.t_span)
        if len(ts) != 2:
            from bngsim._exceptions import UsageError

            raise UsageError(f"t_span must be a 2-tuple (t_start, t_end), got {self.t_span!r}.")
        object.__setattr__(self, "t_span", ts)
        object.__setattr__(self, "n_points", int(self.n_points))
        if self.output_start is not None:
            start = float(self.output_start)
            if not (math.isfinite(start) and ts[0] <= start <= ts[1]):
                from bngsim._exceptions import UsageError

                raise UsageError(
                    f"output_start={self.output_start!r} must lie in t_span {ts!r}: the "
                    "run integrates from t_span[0] and outputs from output_start to t_span[1]"
                )
            # An output that starts where the run does is the plain spec.
            object.__setattr__(self, "output_start", None if start == ts[0] else start)
        object.__setattr__(
            self, "params", {str(k): float(v) for k, v in dict(self.params).items()}
        )
        object.__setattr__(self, "sensitivity_params", tuple(self.sensitivity_params))
        object.__setattr__(self, "sensitivity_ic", tuple(self.sensitivity_ic))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        if self.seed is not None:
            try:
                seed = int(self.seed)
                integral = not isinstance(self.seed, bool) and seed == self.seed
            except (TypeError, ValueError, OverflowError):  # "abc", nan, inf
                integral = False
            if not integral:
                from bngsim._exceptions import UsageError

                raise UsageError(f"seed must be an integer, got {self.seed!r}")
            if not 0 <= seed <= 2**64 - 1:
                from bngsim._exceptions import UsageError

                raise UsageError(f"seed must be an integer from 0 to 2**64 - 1, got {seed}")
            object.__setattr__(self, "seed", seed)
        # A per-species atol (issue #196) arrives as a list from JSON and as a
        # list/array from a caller; canonicalize to a tuple of floats so a spec
        # built either way compares equal and hashes the same. A float or the
        # "auto" token passes through untouched.
        if self.atol is not None and not isinstance(self.atol, (str, int, float, ExactAtol)):
            object.__setattr__(self, "atol", tuple(float(v) for v in self.atol))

    # ─── Serialization ─────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-encodable dict of this spec.

        ``params`` is emitted sorted by name and sequences as lists, so the dict
        (and :meth:`to_json`) is byte-stable for a fixed spec — usable directly
        as a content key for caching/deduplication. ``output_start`` and
        ``seed`` are emitted only when set, so a spec without them keeps the
        bytes it always had. A stochastic spec without a seed is one key for
        many trajectories: set ``seed`` for a key that names one run.
        """
        out = {
            "model_source": self.model_source,
            "model_format": self.model_format,
            "method": self.method,
            "t_span": list(self.t_span),
            "n_points": self.n_points,
            "params": {k: self.params[k] for k in sorted(self.params)},
            "sensitivity_params": list(self.sensitivity_params),
            "sensitivity_ic": list(self.sensitivity_ic),
            "sensitivity_method": self.sensitivity_method,
            "outputs": list(self.outputs),
            "rtol": self.rtol,
            # A per-species atol goes out as a JSON array; from_dict's tuple
            # normalization is what brings it back identical (issue #196).
            "atol": (
                list(self.atol)
                if isinstance(self.atol, tuple)
                else {"exact": self.atol.value}
                if isinstance(self.atol, ExactAtol)
                else self.atol
            ),
            "max_steps": self.max_steps,
            "model_sha256": self.model_sha256,
        }
        if self.output_start is not None:
            out["output_start"] = self.output_start
        if self.seed is not None:
            out["seed"] = self.seed
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationSpec:
        """Reconstruct a spec from a :meth:`to_dict` mapping (extra keys rejected)."""
        known = {
            "model_source",
            "model_format",
            "method",
            "t_span",
            "n_points",
            "params",
            "sensitivity_params",
            "sensitivity_ic",
            "sensitivity_method",
            "outputs",
            "rtol",
            "atol",
            "max_steps",
            "model_sha256",
            "output_start",
            "seed",
        }
        unknown = set(data) - known
        if unknown:
            from bngsim._exceptions import UsageError

            raise UsageError(f"Unknown EvaluationSpec field(s): {sorted(unknown)}")
        kwargs = {k: data[k] for k in known if k in data}
        if isinstance(kwargs.get("atol"), Mapping):
            atol = kwargs["atol"]
            if set(atol) != {"exact"}:
                from bngsim._exceptions import UsageError

                raise UsageError(
                    f"Unknown atol mapping {dict(atol)!r}; expected {{'exact': value}}."
                )
            kwargs["atol"] = ExactAtol(atol["exact"])
        if "t_span" in kwargs:
            kwargs["t_span"] = tuple(kwargs["t_span"])
        return cls(**kwargs)

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize to a JSON string (keys sorted for byte-stability)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> EvaluationSpec:
        """Deserialize from a :meth:`to_json` string."""
        return cls.from_dict(json.loads(text))

    def with_params(self, params: Mapping[str, float], *, merge: bool = False) -> EvaluationSpec:
        """Return a copy with ``params`` replaced (or merged when ``merge=True``).

        The ergonomic path for a parameter sweep / multistart: serialize one base
        spec, then stamp each θ row through ``with_params`` on the worker. Returns
        a new frozen instance; the original is untouched.
        """
        new_params = {**self.params, **dict(params)} if merge else dict(params)
        return replace(self, params=new_params)

    # ─── Source integrity ──────────────────────────────────────────

    def compute_source_sha256(self) -> str:
        """SHA-256 of the model source (file bytes for a path, UTF-8 text inline)."""
        h = hashlib.sha256()
        if self.model_format in _PATH_FORMATS:
            h.update(Path(self.model_source).read_bytes())
        else:
            h.update(self.model_source.encode("utf-8"))
        return h.hexdigest()

    # ─── Materialization ───────────────────────────────────────────

    def build_model(self) -> Model:
        """Load the model from :attr:`model_source` per :attr:`model_format`.

        When :attr:`model_sha256` is set, the live source is hashed and compared
        first; a mismatch raises :class:`ValueError` (cluster integrity guard).
        """
        from bngsim._model import Model

        if self.model_sha256 is not None:
            actual = self.compute_source_sha256()
            if actual != self.model_sha256:
                from bngsim._exceptions import UsageError

                raise UsageError(
                    "EvaluationSpec model source SHA-256 mismatch: expected "
                    f"{self.model_sha256}, got {actual}. The model at "
                    f"{self.model_source!r} differs from the one this spec was "
                    "built against (stale or edited artifact on a shared filesystem)."
                )

        if self.model_format == "net":
            return Model.from_net(self.model_source)
        if self.model_format == "sbml":
            return Model.from_sbml(self.model_source)
        if self.model_format == "antimony":
            return Model.from_antimony(self.model_source)
        if self.model_format == "sbml_string":
            return Model.from_sbml_string(self.model_source)
        if self.model_format == "antimony_string":
            return Model.from_antimony_string(self.model_source)
        # __post_init__ already validated the format; defensive only.
        raise ValueError(f"Unknown model_format {self.model_format!r}.")

    def build_simulator(self) -> Simulator:
        """Build a :class:`~bngsim.Simulator` with θ applied and sensitivities wired."""
        from bngsim._simulator import Simulator

        model = self.build_model()
        if self.params:
            model.set_params(dict(self.params))
        return Simulator(
            model,
            method=self.method,
            sensitivity_params=list(self.sensitivity_params) or None,
            sensitivity_ic=list(self.sensitivity_ic) or None,
            sensitivity_method=self.sensitivity_method,
        )

    def evaluate(self) -> Result:
        """Materialize and run this evaluation, returning the :class:`~bngsim.Result`.

        Deterministic for fixed inputs (model, θ, sensitivity set, solver
        options, and :attr:`seed` for a stochastic method). Read named outputs
        via :meth:`Result.outputs` and gradients via
        :meth:`Result.output_sensitivities` with :attr:`outputs` as selectors.
        """
        if self.output_start is not None and self.sensitivity_ic:
            from bngsim._exceptions import UsageError

            raise UsageError(
                f"sensitivity_ic={list(self.sensitivity_ic)!r} with output_start="
                f"{self.output_start!r}: the run integrates from t_span[0] to output_start "
                "before it outputs anything, and IC sensitivities are not carried across "
                "that boundary. Use sensitivity_params, or no output_start.",
                code="usage.conflicting_arguments",
            )
        sim = self.build_simulator()
        solver: dict[str, Any] = {}
        if self.rtol is not None:
            solver["rtol"] = self.rtol
        if self.atol is not None:
            solver["atol"] = self.atol
        if self.max_steps is not None:
            solver["max_steps"] = self.max_steps
        if self.output_start is None:
            return sim.run(t_span=self.t_span, n_points=self.n_points, seed=self.seed, **solver)
        # Issue #1493: integrate up to the output start with nothing returned,
        # then output from there, on the state (and sensitivities) it left.
        # Each leg seeds its generator afresh (issue #1517). The output leg runs
        # at the seed, so Result.seed is the spec's, and the leg before it at
        # the second seed derived from it. An unseeded stochastic spec draws
        # its seed first, so the seed it reports reruns both legs; an unseeded
        # ODE spec leaves both to run(): the fixed event seed, which the output
        # leg of a model that draws continues from the leg before (#2351).
        seed = self.seed
        if seed is None and sim.method != "ode":
            seed = _resolve_seed(None)
        before = None if seed is None else derived_seeds(seed, 2)[1]
        sim.run(t_span=(self.t_span[0], self.output_start), n_points=2, seed=before, **solver)
        return sim.run(
            t_span=(self.output_start, self.t_span[1]),
            n_points=self.n_points,
            carry_sensitivities=bool(self.sensitivity_params),
            seed=seed,
            **solver,
        )
