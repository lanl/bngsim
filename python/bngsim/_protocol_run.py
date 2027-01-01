"""Run a BNGL protocol: a ``.bngl`` file's actions, in order, as BNG2.pl runs them.

:meth:`Model.from_bngl` loads a file's network and drops its experiment, and
``protocol=True`` hands the experiment back as a
:class:`~bngsim.convert.ProtocolSpec`. :func:`run_protocol` runs that spec on the
model, and :func:`run_bngl` does all three for a path (issue #1366).

The semantics are BNG2.pl's (``Perl2/BNGModel.pm`` and ``BNGAction.pm``, 2.9.3):

* Every run starts from the state the last one left. ``continue=>1`` also starts
  at the time it left; any other run starts at its ``t_start``, 0 by default.
* ``setParameter`` and ``setConcentration`` change the live model, and
  ``addConcentration`` adds to a species. A species whose amount is a parameter,
  or an expression, follows it until a run makes it a number: BNG2.pl writes the
  expression into the network each run reads. A parameter set to an expression
  of other parameters stays that expression, and follows them through later
  actions, scans and resets, until it is set to a number (issue #1682).
* ``saveConcentrations``/``resetConcentrations`` and
  ``saveParameters``/``resetParameters`` keep one saved state per label.
  ``resetConcentrations()`` with nothing saved goes back to the model as
  declared, and any other reset with nothing saved is an error, as in BNG2.pl.
* ``parameter_scan`` saves the state as ``"SCAN"``, sets the parameter to each
  value, resets to ``"SCAN"`` before each point when ``reset_conc`` is on (the
  default), and again at the end. The parameter keeps its last value.
* ``bifurcate`` scans up and then back down, never resetting, so each point
  starts where the one before ended.
* ``parallel=>1`` runs a scan's points in ``num_cores`` forked processes, each
  a batch of consecutive points from the state before the scan, and leaves that
  state as it was: the parameter, the amounts and the clock (issue #2261).
* Tolerances default to ``run_network``'s, 1e-8 absolute and relative, held
  exactly (:class:`~bngsim.ExactAtol`).
* ``max_sim_steps`` caps the reactions an SSA or PSA ``simulate`` fires, as
  ``run_network -M`` does (issue #2352): the run that reaches it ends at that
  firing, its result's last row at the firing's time, and the next action
  starts from that state and time. ``"INFINITY"`` is no cap, and ``"INT_MAX"``
  and ``"LONG_MAX"`` are those numbers, and a fraction is floored, as
  ``run_network`` reads them. A value below 1 once floored, or text that is not
  a number, is refused (``run_network`` fires nothing there), as is the
  argument on an ODE run or a scan.
* ``stop_if`` ends an SSA or PSA ``simulate`` where its condition holds, as
  ``run_network --stop_cond`` does (issue #2352): it is asked before the first
  firing and after each one, the run ends there with its result's last row at
  that time, and the next action starts from that state and time. A
  ``stop_if`` that is false in Perl (empty, 0 or ``"0"``) is not given, as
  BNG2.pl reads it, and ``print_on_stop`` without a ``stop_if`` is ignored, as
  BNG2.pl ignores it. With one, ``print_on_stop`` is taken and changes nothing
  here: the result keeps the row the run ended at whatever it says, where
  BNG2.pl leaves that row out of the ``.gdat`` file (and not out of the
  ``.cdat``) for a value that is true in Perl and that ``run_network`` reads
  as a whole number of 0 or less. BNG2.pl also adds the condition to the
  model as a function, ``_stop_if()``, which the replay's model does not get.
  The argument is refused on an ODE run or a scan.
* ``output_step_interval`` has an SSA or PSA ``simulate`` write a row every so
  many firings, as ``run_network -I`` does (issue #2352): counted from the
  start of that ``simulate``, each at its firing's time, between the rows at
  the grid's times. ``"INFINITY"`` is no such rows, ``"INT_MAX"`` and
  ``"LONG_MAX"`` are those numbers, and a fraction is floored, as
  ``run_network`` reads them. A value below 1 once floored, or text that is not
  a number, is refused (``run_network`` reads a step limit that never advances
  there), as is the argument on an ODE run or a scan. The rows at the grid's
  times are those of the run without the argument.

What bngsim cannot run as written is refused before anything runs: a
network-free (NFsim) step, which needs a live NFsim session; PLA, which bngsim
does not have; an action that changes results but has no step to run
(``setVolume``, a result-changing ``setOption``, ``simulate_protocol``); and a run
argument the protocol holds only approximately. ``allow_lossy=True`` runs the
last two as nearly as the protocol holds them, with a warning.

A run has the method its action names, and a ``poplevel`` does not make it PSA
(issue #2536). BNG2.pl's ``simulate`` ran PSA whenever a ``poplevel`` was given
through 2.9.3, whatever ``method`` was written, and since 2.9.4 runs the method
as written and ignores the ``poplevel``, as a replay does. A file written for
2.9.3 that relied on the old rule therefore runs the method it names: the replay
warns once, before anything runs, naming each such run, and
``method=>"psa"`` makes it PSA. Where the method named is one a replay refuses
(``nf``, ``pla``), the refusal says the same.

Two things BNG2.pl refuses run here instead. A run that names no ``method`` runs
as ODE, the parser's default; with a ``poplevel``, which BNG2.pl 2.9.3 ran as PSA,
it is a run the protocol holds only approximately, refused unless
``allow_lossy=True``, which runs it as PSA. A
``steady_state=>1`` run that does not reach a
steady state is warned about and the protocol goes on, where BNG2.pl stops it:
bngsim never calls a model that reads the time steady (issue #710), so stopping
would refuse protocols BNG2.pl finishes.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bngsim import _notices
from bngsim._exceptions import (
    ConversionError,
    ConversionWarning,
    ModelError,
    NotFoundError,
    UsageError,
)
from bngsim._seed import derived_seeds

if TYPE_CHECKING:
    from bngsim._model import Model
    from bngsim._result import Result
    from bngsim.convert._protocol import Experiment, ProtocolSpec, StateChange

__all__ = ["ProtocolResult", "ProtocolRun", "run_bngl", "run_protocol"]

# BNG2.pl's label for an unlabeled save or reset (``Perl2/Cache.pm``).
_DEFAULT_LABEL = "DEFAULT"
# run_network's tolerances, as BNG2.pl's simulate passes them when a run gives none.
_BNG_ATOL = 1e-8
_BNG_RTOL = 1e-8
# BNG2.pl's poplevel when a PSA run gives none (it warns, and uses this).
_BNG_POPLEVEL = 100.0
# The methods a protocol step can run here, and what refuses the others.
_NETWORK_METHODS = frozenset({"ode", "ssa", "psa"})
_REFUSED_METHODS = {
    "nf": (
        "a network-free (NFsim) run needs a live NFsim session to carry its state, "
        "which a protocol replay does not run yet"
    ),
    "rm": (
        "a network-free (RuleMonkey) run needs a live session to carry its state, "
        "which a protocol replay does not run yet"
    ),
    "pla": "bngsim has no PLA (partitioned-leaping) method",
}
# Hash keys a run reads here.
_RUN_KEYS = frozenset({"continue", "t_start", "atol", "rtol", "seed", "steady_state", "poplevel"})
# Hash keys that only shape the files BNG2.pl writes, or the solver it uses.
_OUTPUT_KEYS = frozenset(
    {
        "print_functions",
        "print_cdat",
        "print_end",
        "print_net",
        "save_progress",
        "print_n_species_active",
        "verbose",
        "prefix",
        "get_final_state",
        "sparse",
        "update_interval",
        "expand",
        "gml",
        "complex",
    }
)
# Hash keys that change what a run does, which a replay does not do here.
_REFUSED_KEYS = {
    "netfile": "netfile runs a different network file",
    "argfile": "argfile reads the run's arguments from a file",
    "check_product_scale": "check_product_scale changes how PSA scales products",
}
# ``max_sim_steps`` (issue #2352): read for an SSA or PSA ``simulate``, where it
# is ``Simulator.run(max_sim_steps=)``, and refused for any other run.
_MAX_SIM_STEPS = "max_sim_steps"
# The words run_network's -M takes beside a number (run_network.cpp), and the
# cap each is: INFINITY is its default, no cap.
_MAX_SIM_STEPS_WORDS: dict[str, int | None] = {
    "INT_MAX": 2**31 - 1,
    "LONG_MAX": 2**63 - 1,
    "INFINITY": None,
}
# ``output_step_interval`` (issue #2352): read for an SSA or PSA ``simulate``,
# where it is ``Simulator.run(output_step_interval=)``, and refused for any
# other run. run_network's -I takes the words its -M takes.
_OUTPUT_STEP_INTERVAL = "output_step_interval"
# ``stop_if`` (issue #2352): read for an SSA or PSA ``simulate``, where it is
# ``Simulator.run(stop_if=)``, and refused for any other run, unless it is
# false in Perl, which BNG2.pl reads as not given. ``print_on_stop`` goes with
# it and changes only what BNG2.pl prints.
_STOP_IF = "stop_if"
_PRINT_ON_STOP = "print_on_stop"
# Hash keys a scan reads here: ``parallel=>1`` runs its points in ``num_cores``
# forked processes (issue #2261), which :meth:`_Runner._scan` replays.
_SCAN_KEYS = frozenset({"parallel", "num_cores"})
# The verbs a ProtocolSpec carries as an Experiment, and the build/IO verbs it
# drops cleanly: anything else in ``dropped`` was an unrecognized action.
_EXPERIMENT_VERBS = frozenset(
    {
        "simulate",
        "simulate_ode",
        "simulate_ssa",
        "simulate_nf",
        "simulate_psa",
        "simulate_pla",
        "parameter_scan",
        "bifurcate",
    }
)


@dataclass(frozen=True)
class ProtocolRun:
    """One experiment of a protocol, as it ran.

    A ``simulate`` has its time course in :attr:`result`. A ``parameter_scan``
    has one :class:`~bngsim.Result` per value in :attr:`scan_results`, in the
    order they ran, each carrying ``custom_attrs["scan_parameter"]`` and
    ``custom_attrs["scan_value"]`` as :meth:`Simulator.parameter_scan`'s do. A
    ``bifurcate`` has its upward sweep there and the sweep back down in
    :attr:`backward_results`.
    """

    experiment: Experiment
    result: Result | None = None
    scan_values: tuple[float, ...] = ()
    scan_results: tuple[Result, ...] = ()
    backward_values: tuple[float, ...] = ()
    backward_results: tuple[Result, ...] = ()

    @property
    def kind(self) -> str:
        """``"simulate"``, ``"scan"`` or ``"bifurcate"``."""
        return self.experiment.kind

    @property
    def label(self) -> str | None:
        """The run's ``suffix``, if it has one."""
        return self.experiment.label

    @property
    def method(self) -> str:
        return self.experiment.method


class ProtocolResult(Sequence[ProtocolRun]):
    """What :func:`run_protocol` ran: one :class:`ProtocolRun` per experiment.

    Index it by position, or by a run's ``suffix``. ``model`` is the model in
    the state the protocol left it; ``protocol`` is the spec that ran.

    ``model`` holds the values the protocol left, not what the replay kept
    beside it: a parameter a ``setParameter`` set to an expression is a number
    there, and one it set to the very number its network expression gives
    still follows that expression under :meth:`Model.set_param` (issue #188).
    Running a further protocol on it starts from the values alone.
    """

    def __init__(self, runs: Sequence[ProtocolRun], model: Model, protocol: ProtocolSpec):
        self._runs = tuple(runs)
        self.model = model
        self.protocol = protocol

    @property
    def runs(self) -> tuple[ProtocolRun, ...]:
        return self._runs

    @property
    def labels(self) -> list[str | None]:
        """Each run's ``suffix``, in order (``None`` where it has none)."""
        return [r.label for r in self._runs]

    def __len__(self) -> int:
        return len(self._runs)

    def __iter__(self) -> Iterator[ProtocolRun]:
        return iter(self._runs)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            hits = [r for r in self._runs if r.label == key]
            if len(hits) == 1:
                return hits[0]
            if not hits:
                raise NotFoundError(
                    f"no run has the suffix {key!r}; suffixes: {self.labels}",
                    details={"name": key},
                )
            raise NotFoundError(
                f"{len(hits)} runs have the suffix {key!r}; index them by position",
                code="name.ambiguous",
                details={"name": key, "matches": len(hits)},
            )
        return self._runs[key]

    def __repr__(self) -> str:
        parts = [r.label or r.kind for r in self._runs]
        return f"ProtocolResult({len(self._runs)} runs: {', '.join(parts)})"


def run_protocol(
    model: Model,
    protocol: ProtocolSpec,
    *,
    seed: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    allow_lossy: bool = False,
) -> ProtocolResult:
    """Run a BNGL protocol's steps on *model*, in order, as BNG2.pl runs them.

    A protocol :meth:`Model.from_biomodels` read from a BioModels entry's SED-ML
    file (``experiment=``) names the experiment in the record of each run it
    makes (``result.record["run"]["experiment"]``) where it runs as the file is
    written: the protocol as returned, on the model returned with it, unchanged,
    with no ``rtol``, ``atol`` or lossy step, and with an algorithm BNGsim has.
    Otherwise its runs name none, and it warns why (issue #1972).

    Parameters
    ----------
    model : Model
        The protocol's network, as :meth:`Model.from_bngl` loads it from the same
        file: the state at the file's ``generate_network``, which already holds
        the actions before it. It is not changed; the protocol runs on a clone.
    protocol : ProtocolSpec
        The steps, from ``Model.from_bngl(path, protocol=True)`` or
        :func:`~bngsim.convert.parse_bngl_protocol`. A spec with no generation
        point (``generation_step`` ``None``: SED-ML, SBML events) runs from its
        first step.
    seed : int, optional
        Seeds the stochastic runs that do not name their own ``seed``: each draws
        its seed from this one, in order. ``None`` draws fresh seeds.
    rtol, atol : float, optional
        Override every ODE run's tolerances. By default a run uses its own
        ``rtol``/``atol``, or ``run_network``'s 1e-8; ``atol`` is held exactly.
    allow_lossy : bool
        Run a protocol that has an action bngsim cannot apply, or a run argument
        it holds only approximately, as nearly as it can, with a
        :class:`~bngsim.ConversionWarning`, instead of refusing it.

    Returns
    -------
    ProtocolResult
        One :class:`ProtocolRun` per experiment, and the model as the protocol
        left it.

    Raises
    ------
    ConversionError
        Before anything runs, if a step cannot be run here: a network-free or PLA
        run, a run argument such as ``netfile``, a ``max_sim_steps`` or an
        ``output_step_interval`` that is not a number of 1 or more or that an
        ODE run or a scan gives, a
        ``stop_if`` that an ODE run or a scan gives, an action
        that changes results but carries no step (unless ``allow_lossy``), or an
        argument the protocol holds only approximately (unless ``allow_lossy``).
        While running, if a
        step names a parameter or species the model does not have, or resets to
        a state nothing saved, which BNG2.pl refuses too.
    """
    _check_runnable(protocol, allow_lossy=allow_lossy)
    origin = protocol._origin
    stamp = None
    if origin is not None:
        why = _not_the_experiment(model, protocol, origin, rtol=rtol, atol=atol)
        if why is None:
            stamp = {
                k: origin[k] for k in ("biomodels_id", "version", "file", "sha256", "template")
            }
        else:
            warnings.warn(
                f"run_protocol ran the protocol read from {origin['file']} of BioModels "
                f"{origin['biomodels_id']}, but {why}, so its runs are not recorded as that "
                "experiment as it is written. A run is recorded as the experiment only where "
                "run_protocol runs the protocol Model.from_biomodels(id, experiment=...) "
                "returned, on the model it returned with it, unchanged, with no rtol=, atol= "
                "or lossy step.",
                UserWarning,
                stacklevel=2,
            )
    runner = _Runner(model.clone(), protocol, seed=seed, rtol=rtol, atol=atol)
    runs = runner.run()
    if stamp is not None:
        _stamp(runs, protocol, stamp)
    return ProtocolResult(runs, runner.model, protocol)


def _not_the_experiment(
    model: Model,
    protocol: ProtocolSpec,
    origin: dict[str, Any],
    *,
    rtol: float | None = None,
    atol: float | None = None,
) -> str | None:
    """Why a run of *protocol* on *model* is not the BioModels experiment
    *origin* names, as the file is written (issue #1972), or ``None`` where it
    is: the protocol as it was read, every step of it run as written, with the
    file's own tolerances and an algorithm BNGsim has, on the model loaded from
    the SBML file the experiment runs, with nothing changed since its load. A
    seed is not one of these: it seeds only the runs the file names none for."""
    import hashlib

    if hashlib.sha256(protocol.to_json().encode()).hexdigest() != origin["spec_sha256"]:
        return "the protocol has changed since it was read"
    if protocol.lossy:
        return f"it ran steps BNGsim holds only approximately ({'; '.join(protocol.lossy)})"
    if rtol is not None or atol is not None:
        return "rtol= or atol= replaced the tolerances the file gives"
    if origin.get("unmapped_algorithms"):
        return (
            f"the file's algorithm ({', '.join(origin['unmapped_algorithms'])}) is not one "
            "BNGsim has, and its runs used another method"
        )
    source = model._source or {}
    if (
        source.get("format") != "sbml"
        or source.get("sha256") is None
        or source.get("sha256") != origin["model_sha256"]
    ):
        return "the model is not the SBML file the experiment runs"
    if source.get("compartment_sizes"):
        return "the model's compartment sizes were set at its load"
    if model._edits:
        return f"the model was changed since its load ({', '.join(model._edits)})"
    core = model._core
    for name, value in model._loaded_params.items():
        now = float(core.get_param(name))
        if now != value and not (np.isnan(now) and np.isnan(value)):
            return f"its parameter {name} has changed since the model was loaded"
    attached = tuple(bool(x) for x in getattr(core, "param_is_expression", ()))
    if (attached if any(attached) else ()) != model._loaded_attachment:
        return "a parameter set since the model was loaded no longer follows its expression"
    state = np.asarray(core.get_state(), dtype=float)
    if not np.array_equal(state, np.asarray(model._loaded_state, dtype=float), equal_nan=True):
        return "the model's species have changed since it was loaded"
    return None


def _stamp(runs: list[ProtocolRun], protocol: ProtocolSpec, stamp: dict[str, Any]) -> None:
    """Name the experiment in the record of each result of *runs*, with the
    index of its step in *protocol*, and give a template's results a notice."""
    from bngsim import _record

    notes: list[_notices.Notice] = []
    if stamp["template"]:
        with _notices.collecting() as notes:
            _notices.note(
                "UserWarning",
                "biomodels.template",
                f"{stamp['file']} of BioModels {stamp['biomodels_id']} is the generic template "
                "the CRBM generated for most entries, not an experiment of the reference "
                "publication.",
            )
    for run in runs:
        step = next((i for i, s in enumerate(protocol.steps) if s is run.experiment), None)
        for result in (run.result, *run.scan_results, *run.backward_results):
            if result is None:
                continue
            info = result._run_info
            if isinstance(info, _record.RunCapture):
                result._run_info = info._replace(experiment={**stamp, "step": step})
            elif isinstance(info, dict):
                info["run"]["experiment"] = {**stamp, "step": step}
            else:
                continue
            _notices.attach(result, notes)


def run_bngl(
    path: str | Path,
    *,
    seed: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    allow_lossy: bool = False,
    bng2_pl: str | Path | None = None,
    net_out: str | Path | None = None,
    timeout: int = 600,
    cache: bool = True,
) -> ProtocolResult:
    """Load a ``.bngl`` file and run its actions, as BNG2.pl runs the file.

    The network comes from :meth:`Model.from_bngl` (``bng2_pl``, ``net_out``,
    ``timeout`` and ``cache`` are its arguments), the actions from
    :func:`~bngsim.convert.parse_bngl_protocol`, and they run through
    :func:`run_protocol` (``seed``, ``rtol``, ``atol``, ``allow_lossy``).

    Examples
    --------
    >>> out = bngsim.run_bngl("egfr_path.bngl")             # doctest: +SKIP
    >>> [run.experiment.t_span for run in out]               # doctest: +SKIP
    [(0.0, 100000.0), (0.0, 120.0)]
    >>> out[1].result.observables["Sos_act"][-1]             # doctest: +SKIP
    """
    from bngsim._bngl_loader import load_bngl
    from bngsim.convert._protocol import parse_bngl_protocol

    model = load_bngl(
        path, bng2_pl=bng2_pl, net_out=net_out, timeout=timeout, cache=cache, defer_jacobian=None
    )
    with warnings.catch_warnings():
        # run_protocol says what it cannot run, once; the parse would say it too.
        warnings.simplefilter("ignore", ConversionWarning)
        protocol = parse_bngl_protocol(Path(path), strict=False)
    return run_protocol(model, protocol, seed=seed, rtol=rtol, atol=atol, allow_lossy=allow_lossy)


def _check_runnable(protocol: ProtocolSpec, *, allow_lossy: bool) -> None:
    """Refuse, before anything runs, a protocol this replay cannot run as written."""
    from bngsim.convert._protocol import (
        _BUILD_VERBS,
        _POPLEVEL_HISTORY,
        Experiment,
        _as_bool,
        _ignored_poplevel,
    )

    problems: list[str] = []
    lossy_problems: list[str] = []
    unread_poplevel: list[str] = []  # the runs whose poplevel their method ignores
    # An action before the generation point is in the network the model holds
    # (generation_source keeps it for BNG2.pl), so only those after it count.
    for verb in protocol.lossy[protocol.lossy_before_generation :]:
        if verb.lower() not in _EXPERIMENT_VERBS:
            lossy_problems.append(f"{verb} changes results, and the protocol has no step for it")
    clean = _BUILD_VERBS | {"quit", "setoption"}
    for verb in protocol.dropped[protocol.dropped_before_generation :]:
        if verb.lower() not in clean:
            lossy_problems.append(f"{verb} is not an action the protocol recognizes")
    steps = protocol.steps[protocol.generation_step or 0 :]
    runs = [step for step in steps if isinstance(step, Experiment)]
    for i, step in enumerate(runs):
        where = f"run {i + 1} ({_describe(step)})"
        method = _method_of(step)
        # Through BNG2.pl 2.9.3 a poplevel made any of these a PSA run, which
        # ran here; the refusal says why it no longer does (issue #2536).
        once_psa = (
            f' (its poplevel does not make it a PSA run; method=>"psa" does. {_POPLEVEL_HISTORY})'
            if _ignored_poplevel(step)
            else ""
        )
        if once_psa and method == "nf":
            # The step does not say which action it came from.
            once_psa = once_psa[:-1] + "; simulate_nf never read one)"
        if method in _REFUSED_METHODS:
            problems.append(f"{where}: {_REFUSED_METHODS[method]}{once_psa}")
        elif method not in _NETWORK_METHODS:
            problems.append(f"{where}: method {method!r} is not one bngsim runs{once_psa}")
        elif once_psa:
            unread_poplevel.append(where)
        for key in step.extra:
            low = str(key).lower()
            if low in _REFUSED_KEYS:
                problems.append(f"{where}: {_REFUSED_KEYS[low]}, which a replay does not do")
            elif low == _MAX_SIM_STEPS:
                why = _max_sim_steps_problem(step, step.extra[key])
                if why is not None:
                    problems.append(f"{where}: {why}")
            elif low == _STOP_IF:
                why = _stop_if_problem(step, step.extra[key])
                if why is not None:
                    problems.append(f"{where}: {why}")
            elif low == _OUTPUT_STEP_INTERVAL:
                why = _output_step_interval_problem(step, step.extra[key])
                if why is not None:
                    problems.append(f"{where}: {why}")
        if step.is_scan:
            problems.extend(f"{where}: {why}" for why in _parallel_problems(step))
        if step.is_scan and not step.scan_parameter:
            problems.append(f"{where}: a scan needs a parameter; BNG2.pl refuses one without")
        if step.sample_times is None and step.n_points < 2:
            problems.append(f"{where}: n_steps must be 1 or more; BNG2.pl cannot run 0")
        if step.output_start is not None and _as_bool(step.extra.get("continue", 0)):
            problems.append(
                f"{where}: an output start past t_start={step.t_span[0]:g} needs the run to "
                "start there, and continue=>1 starts it at the model time"
            )
        for note in step.approximations:
            lossy_problems.append(f"{where}: {note}")
    if problems:
        raise ConversionError(
            "this protocol has steps bngsim cannot run: " + "; ".join(problems) + "."
        )
    if lossy_problems:
        text = "; ".join(lossy_problems)
        if not allow_lossy:
            raise ConversionError(
                f"this protocol is not exactly what bngsim would run: {text}. "
                "Pass allow_lossy=True to run it as nearly as the protocol holds it."
            )
        warnings.warn(
            f"running the protocol as nearly as it holds it: {text}",
            ConversionWarning,
            stacklevel=3,
        )
    if unread_poplevel:
        # Once for the protocol, before anything runs, and not at each run: a
        # scan makes one run a point (issue #2536).
        from bngsim._simulator import _stacklevel_outside_bngsim

        one = len(unread_poplevel) == 1
        warnings.warn(
            f"{'; '.join(unread_poplevel)}: {'this run gives' if one else 'these runs give'} "
            f'a poplevel, which only method=>"psa" reads. '
            f"{'It runs' if one else 'Each runs'} the method it names, and the poplevel is "
            f'ignored. {_POPLEVEL_HISTORY}. Name method=>"psa" for a PSA run.',
            ConversionWarning,
            # The caller's line, through run_protocol or run_bngl alike.
            stacklevel=_stacklevel_outside_bngsim(),
        )


def _whole_steps(name: str, raw: Any, at_zero: str, below_one: str) -> int | None:
    """A hash value that ``run_network`` reads as a count of steps (``-M``,
    ``-I``), as a whole number of 1 or more, or ``None`` for its ``INFINITY``.

    ``run_network`` reads the words ``INT_MAX``, ``LONG_MAX`` and ``INFINITY``
    and otherwise takes ``floor(atof(value))``: a fraction floored, and text
    that is not a number, a parameter's name included, read as 0. A number is
    floored as it floors it, and taken if it is then 1 or more, as is one of
    the words; anything else raises ``ValueError``. *at_zero* says what
    ``run_network`` makes of a 0, and *below_one* ends the message for a value
    below 1 (issue #2352)."""
    if isinstance(raw, str):
        word = raw.strip()
        if word in _MAX_SIM_STEPS_WORDS:
            return _MAX_SIM_STEPS_WORDS[word]
        # A plain decimal number in ASCII, all of the value: Python's float()
        # also reads 1_000 and other scripts' digits, which atof does not, and
        # atof reads the number a value starts with and drops the rest.
        if not re.fullmatch(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?", word):
            raise ValueError(
                f"{name}=>{raw!r} is not a plain number: run_network does not evaluate "
                "it in the model, and its atof reads only the number the text starts with (0 "
                f"where there is none, {at_zero}), so a replay takes a plain "
                "number or one of INT_MAX, LONG_MAX and INFINITY only"
            )
        value: float = float(word)
        # The integer it spells, where it spells one: through a float, a count
        # past 2**53 would change.
        raw = int(word) if re.fullmatch(r"[+-]?[0-9]+", word) else value
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name}=>{raw!r} is not a number")
    given = raw
    if isinstance(raw, float):
        if math.isnan(raw):
            raise ValueError(f"{name}=>nan is not a number of steps")
        if math.isinf(raw):
            if raw > 0:
                return None  # past every count, as run_network's INFINITY
        else:
            raw = math.floor(raw)  # run_network's floor(atof(value))
    if raw < 1:
        raise ValueError(f"{name}=>{given!r}: {below_one}")
    return min(int(raw), 2**63 - 1)


def _max_sim_steps(raw: Any) -> int | None:
    """A ``max_sim_steps`` hash value as :meth:`Simulator.run` takes it: the
    cap, or ``None`` for run_network's ``INFINITY``, which is no cap.

    BNG2.pl hands the value to ``run_network -M`` as written, which reads the
    words ``INT_MAX``, ``LONG_MAX`` and ``INFINITY`` and otherwise takes
    ``floor(atof(value))``: a fraction floored, and 0 or less (text that is not
    a number, a parameter's name included, reads as 0) for a run that fires
    nothing. A number is floored as run_network floors it, and taken if it is
    then 1 or more, as is one of the words; anything else raises
    ``ValueError`` saying what run_network would make of it (issue #2352)."""
    return _whole_steps(
        "max_sim_steps",
        raw,
        "a run that fires nothing",
        "run_network floors a cap and fires nothing for 0 "
        "or less, and bngsim takes a cap of 1 or more only (leave the argument out for "
        "no cap)",
    )


def _output_step_interval(raw: Any) -> int | None:
    """An ``output_step_interval`` hash value as :meth:`Simulator.run` takes
    it: the firings between two rows, or ``None`` for run_network's
    ``INFINITY``, which writes no such row.

    BNG2.pl hands the value to ``run_network -I`` as written, which reads it
    as it reads ``-M`` (:func:`_whole_steps`). A value of 0 or less is a step
    limit ``run_network`` never gets past, and is refused (issue #2352)."""
    return _whole_steps(
        "output_step_interval",
        raw,
        "a step limit that never advances",
        "run_network floors an interval and takes 0 or less for a step limit that "
        "never advances, and bngsim takes an interval of 1 or more only (leave the "
        "argument out for the grid's rows alone)",
    )


def _output_step_interval_problem(exp: Experiment, raw: Any) -> str | None:
    """Why a replay does not run *exp* with its ``output_step_interval`` (issue
    #2352), or ``None`` where it does: an SSA or PSA ``simulate`` with an
    interval :func:`_output_step_interval` reads."""
    if exp.is_scan:
        return (
            "output_step_interval writes rows between the grid's times, which a replay "
            "does not do for the runs of a scan"
        )
    method = _method_of(exp)
    if method == "ode":
        return (
            "output_step_interval writes rows between the grid's times, which a replay "
            "does only for an SSA or PSA run: run_network writes an ODE run's every so "
            "many CVODE steps, which bngsim's solver does not take one for one"
        )
    if method not in ("ssa", "psa"):
        return (
            "output_step_interval writes rows between the grid's times, which a replay "
            "does only for an SSA or PSA run"
        )
    if exp.output_start is not None:
        return (
            "output_step_interval counts a run's steps from its start, and the part "
            "before the output start is run apart from the part that is output"
        )
    try:
        _output_step_interval(raw)
    except ValueError as e:
        return str(e)
    return None


def _max_sim_steps_problem(exp: Experiment, raw: Any) -> str | None:
    """Why a replay does not run *exp* with its ``max_sim_steps`` (issue
    #2352), or ``None`` where it does: an SSA or PSA ``simulate`` with a cap
    :func:`_max_sim_steps` reads."""
    if exp.is_scan:
        return (
            "max_sim_steps ends a run after a number of steps, which a replay does not do "
            "for the runs of a scan"
        )
    method = _method_of(exp)
    if method == "ode":
        return (
            "max_sim_steps ends a run after a number of steps, which a replay does only "
            "for an SSA or PSA run: run_network caps an ODE run's CVODE steps, which "
            "bngsim's solver does not take one for one"
        )
    if method not in ("ssa", "psa"):
        return (
            "max_sim_steps ends a run after a number of steps, which a replay does only "
            "for an SSA or PSA run"
        )
    if exp.output_start is not None:
        return (
            "max_sim_steps counts a run's steps from its start, and the part before the "
            "output start is run apart from the part that is output"
        )
    try:
        _max_sim_steps(raw)
    except ValueError as e:
        return str(e)
    return None


def _stop_if(raw: Any) -> str | None:
    """A ``stop_if`` hash value as :meth:`Simulator.run` takes it: the
    condition's text, or ``None`` where BNG2.pl reads the value as not given.

    BNG2.pl tests the value for truth (``if ($stop_if)``, ``BNGAction.pm``)
    before it does anything with it, so one that is false in Perl, the empty
    string, the number 0 or the string ``"0"``, is a run with no condition.
    Any other value is handed to ``run_network --stop_cond`` as text: a number
    other than 0 is then a condition that always holds (issue #2352)."""
    from bngsim.convert._protocol import _perl_false

    if _perl_false(raw):
        return None
    if isinstance(raw, bool):
        return "1"
    if isinstance(raw, float) and raw.is_integer():
        return str(int(raw))  # as Perl prints a whole number
    return str(raw)


def _stop_if_problem(exp: Experiment, raw: Any) -> str | None:
    """Why a replay does not run *exp* with its ``stop_if`` (issue #2352), or
    ``None`` where it does: an SSA or PSA ``simulate``, or a value BNG2.pl
    reads as not given. Whether the text is an expression of the model is the
    run's to say (:meth:`_Runner._run`)."""
    text = _stop_if(raw)
    if text is None:
        return None
    if not text.strip():
        return (
            f"stop_if=>{raw!r} is blank but true in Perl, so BNG2.pl takes it for a "
            "condition, and it is not an expression"
        )
    if exp.is_scan:
        return (
            "stop_if ends a run when a condition holds, which a replay does not do for "
            "the runs of a scan"
        )
    method = _method_of(exp)
    if method not in ("ssa", "psa"):
        return (
            "stop_if ends a run when a condition holds, which a replay does only for an "
            "SSA or PSA run"
            + (
                ": run_network asks an ODE run's condition after each CVODE step, which "
                "bngsim's solver does not take one for one"
                if method == "ode"
                else ""
            )
        )
    if exp.output_start is not None:
        return (
            "stop_if is asked from a run's start, and the part before the output start "
            "is run apart from the part that is output"
        )
    return None


def _parallel_of(exp: Experiment) -> bool:
    """Whether a scan runs its points as BNG2.pl's ``parallel=>1`` does, in
    forked processes (``BNGAction.pm``, ``parameter_scan``)."""
    from bngsim.convert._protocol import _num_or

    return exp.is_scan and _num_or(exp.extra.get("parallel"), 0.0) == 1


def _parallel_problems(exp: Experiment) -> list[str]:
    """Why BNG2.pl cannot run a scan's ``parallel``/``num_cores`` as written."""
    from bngsim.convert._protocol import _num_or

    if "parallel" not in exp.extra:
        return []
    raw = exp.extra["parallel"]
    value = _num_or(raw, None)
    if value is None:
        return []  # Perl's == reads text that is not a number as 0: a serial scan
    if value not in (0, 1):
        # BNG2.pl runs the points serially for 0 and forked for 1, and for any
        # other value runs none, then fails to read their output.
        return [f"parallel=>{raw}: BNG2.pl runs a scan's points only for 0 or 1"]
    if not _parallel_of(exp):
        return []
    cores = exp.extra.get("num_cores")
    if cores is None:
        # BNGAction.pm divides the points by num_cores: "Illegal division by zero".
        return ["parallel=>1 needs num_cores; BNG2.pl aborts without it"]
    # BNG2.pl does not evaluate it: text that is not a number divides as 0.
    n = _num_or(cores, None)
    if n is None or n < 1 or not float(n).is_integer():
        return [f"num_cores=>{cores}: BNG2.pl needs a whole number of processes, 1 or more"]
    return []


def _method_of(exp: Experiment) -> str:
    """The method *exp* runs with: the one it names. A ``poplevel`` does not make
    it PSA, as it did through BNG2.pl 2.9.3 (issue #2536); only ``psa`` reads one,
    and :func:`_check_runnable` says of any other run that its own is ignored."""
    return exp.method.lower()


def _describe(exp: Experiment) -> str:
    verb = {"scan": "parameter_scan", "bifurcate": "bifurcate"}.get(exp.kind, "simulate")
    tag = f' suffix=>"{exp.label}"' if exp.label else ""
    return f'{verb} method=>"{exp.method}"{tag}'


def _scan_values(exp: Experiment, *, backward: bool = False) -> list[float]:
    """The values BNG2.pl's ``parameter_scan`` runs, in its order and arithmetic.

    ``par_scan_vals`` runs as given (and a bifurcation runs them in that order
    both ways, since BNG2.pl swaps only ``par_min`` and ``par_max``); a range is
    ``par_min + k*delta`` for ``delta = (par_max - par_min)/(n_scan_pts - 1)``,
    in natural log for ``log_scale``, from ``par_max`` down for the backward
    sweep of a bifurcation."""
    if exp.scan_values is not None:
        return list(exp.scan_values)
    lo, hi, n = exp.scan_min, exp.scan_max, exp.scan_points
    if lo is None or hi is None or not n:
        raise ConversionError(
            f"{_describe(exp)}: a scan needs par_min, par_max and n_scan_pts, or "
            "par_scan_vals; BNG2.pl refuses one without"
        )
    if n < 1 or (n == 1 and lo != hi):
        raise ConversionError(
            f"{_describe(exp)}: n_scan_pts={n} over par_min={lo:g}, par_max={hi:g}; BNG2.pl "
            "needs more than one point between two values, and at least one"
        )
    if backward:
        lo, hi = hi, lo
    if exp.scan_log:
        lo, hi = math.log(lo), math.log(hi)
    delta = 0.0 if n == 1 else (hi - lo) / (n - 1)
    values = [lo + k * delta for k in range(n)]
    return [math.exp(v) for v in values] if exp.scan_log else values


class _Runner:
    """The live state of one replay: the model, the saved states, the clock."""

    def __init__(
        self,
        model: Model,
        protocol: ProtocolSpec,
        *,
        seed: int | None,
        rtol: float | None,
        atol: float | None,
    ):
        self.model = model
        self.protocol = protocol
        self._rtol = rtol
        self._atol = atol
        self._seeds = np.random.SeedSequence(seed)
        self._sims: dict[tuple[str, float | None], Any] = {}
        self.now = 0.0
        # Issue #1701: whether the replay's first run has been asked where it
        # starts. Every later one continues the replay on purpose.
        self._start_asked = False
        # Set while actions from before generate_network are replayed (#2090).
        self._before_network = False
        # Why a save made before generation could not be made again, by kind
        # and label: what replaying its actions raised.
        self.unmade: dict[tuple[str, str], str] = {}
        # Species whose amount is still an expression BNG2.pl writes into the
        # network each run reads: index → ("param", name, divisor) or ("expr", text).
        self.symbolic: dict[int, tuple] = {
            int(i): ("param", self.model.param_names[int(p)], float(d))
            for (i, p), d in zip(
                self.model._core.species_ic_param_refs,
                self.model._core.species_ic_param_ref_divisors,
                strict=True,
            )
        }
        self.index = {name: i for i, name in enumerate(self.model.species_names)}
        # The model as declared, for a resetConcentrations() with nothing saved:
        # what the network holds, unless an action before generation changed it.
        self.declared: tuple[np.ndarray, dict] | None = (self._state(), dict(self.symbolic))
        self._weights: dict[str, list[tuple[int, float]]] | None = None
        # Parameters a setParameter set to an expression of other parameters:
        # name → the expression. BNG2.pl keeps such a parameter as that
        # expression, so it follows what it reads (issue #1682).
        self.param_exprs: dict[str, str] = {}
        # Derived parameters a setParameter (or a scan) set to a number: name →
        # the number. BNG2.pl's setParameter replaces the network's expression
        # whatever the value (issue #1738), but bngsim's set_param overrides a
        # derived parameter only while the value differs from its expression's
        # (#188), so a number equal to it left the expression live. Each write
        # holds these at their numbers (:meth:`_hold_pinned`).
        self.pinned: dict[str, float] = {}
        # The parameters with an expression a number could leave live: those
        # derived now, and those a write before the replay overrode, whose
        # expression a number equal to it would bring back (#188). A primary
        # is not one: a .net keeps its number as its text (`k1 1`), which
        # reads no parameter.
        from bngsim.convert._protocol import _network_expressions

        self.network_expressions = _network_expressions(self.model)
        self.declared_exprs = set(self.network_expressions)
        self.saved_conc: dict[str, tuple[np.ndarray, dict] | None] = {}
        self.saved_params: dict[
            str, tuple[dict[str, float], set[str], dict[str, str], dict[str, float]] | None
        ] = {}
        from bngsim.convert._protocol import _observables_are_zero_before_generation

        self._zero_before = _observables_are_zero_before_generation(protocol)
        self._before_generation(protocol.steps[: protocol.generation_step or 0])

    # ── bookkeeping ───────────────────────────────────────────────────────
    def _state(self) -> np.ndarray:
        return np.asarray(self.model.get_state(), dtype=float).copy()

    def _before_generation(self, steps: Sequence[Any]) -> None:
        """What the actions before generation left saved. The network holds the
        state they left, so a save among them holds the loaded state where that
        is the state it saved. Where an action between the save and generation
        changed it, the save is the loaded state with the actions that made the
        saved values applied again (issue #1668): a ``setParameter("k2",0)``
        saved and then undone is k2 = 0 again. A saved value that is the one
        declared, which the loaded network no longer holds, is unknown, and so
        is a declared seed the network does not hold; a reset to either is
        refused rather than guessed."""
        from bngsim.convert._protocol import (
            _function_bodies,
            _held_as_numbers,
            _puts_back_at_a_moment,
            _saved_before_generation,
        )

        # A saved addConcentration is put back with the parameters of its moment
        # (issue #1829), through the expressions the network declares them by.
        # A function a value calls reads the parameters of its body (f() = 2*q),
        # read only where a save can be put back at a moment: codegen_data costs
        # a large model 0.3 s, which every run_protocol call would pay.
        functions = _function_bodies(self.model) if _puts_back_at_a_moment(steps) else {}
        before = _saved_before_generation(
            steps,
            expressions={**functions, **self.network_expressions},
            fixed=_held_as_numbers(self.model),
        )
        if not before.declared:
            self.declared = None
        # These actions ran before the network existed, where BNG2.pl reads every
        # observable as 0 (and every function through one): read them so here
        # too, not from the loaded network's amounts (issue #2090).
        # Not where an action BNG2.pl builds the network at came first: the
        # observables were the network's from there on, as main read them.
        self._before_network = self._zero_before
        try:
            for label, back in before.conc.items():
                self.saved_conc[label] = self._reached(back, conc=True, label=label)
            for label, back in before.params.items():
                self.saved_params[label] = self._reached(back, conc=False, label=label)
        finally:
            self._before_network = False

    def _reached(self, back: tuple | None, *, conc: bool, label: str | None = None) -> Any:
        """The concentrations (or the parameters) the loaded model reaches with
        the actions *back* applied, which leaves the model as it was; ``None``
        where *back* is unknown or cannot be applied."""
        if back is None:
            return None
        frozen = set(self.model.frozen_params)
        if conc and any(s.kind == "set_parameter" and s.target in frozen for s in back):
            # A put-back sets a parameter folded at load around an add (issue
            # #1829), which the model refuses: the save cannot be made again.
            return None
        from bngsim.convert._protocol import _NETWORK_LABEL

        state, symbolic = self._state(), dict(self.symbolic)
        params = self._param_state()
        had_label = _NETWORK_LABEL in self.saved_params
        was_label = self.saved_params.get(_NETWORK_LABEL)
        try:
            for step in back:
                self._change(step)
            return (self._state(), dict(self.symbolic)) if conc else self._param_state()
        except ConversionError as exc:
            if label is not None:
                # Said where the protocol goes back to it, beside why it cannot.
                self.unmade[("conc" if conc else "params", label)] = str(exc)
            return None
        finally:
            self._restore_params(*params)
            self.model.set_state(state)
            # The save a put-back makes of the network's parameters (#1829):
            # what the protocol itself saved under that label comes back.
            if had_label:
                self.saved_params[_NETWORK_LABEL] = was_label
            else:
                self.saved_params.pop(_NETWORK_LABEL, None)
            self.symbolic = symbolic

    def _value(self, change: StateChange) -> float:
        """A step's value: its number, or its expression in the live model, with
        its observables and functions as they are now (:meth:`_freeze`)."""
        from bngsim._bngl_loader import _value

        if change.value is not None:
            return float(change.value)
        if change.value_expr is None:
            raise ConversionError(f"{_action(change)}: no value to set")
        v = _value(self.model, self._freeze(change.value_expr))
        if v is None:
            raise ConversionError(
                f"{_action(change)}: {change.value_expr!r} does not evaluate in the model"
            )
        return v

    def _observable_weights(self) -> dict[str, list[tuple[int, float]]]:
        if self._weights is None:
            data = self.model._core.codegen_data()
            self._weights = {
                o["name"]: [(int(i), float(f)) for i, f in o["entries"]]
                for o in data["observables"]
            }
        return self._weights

    def _reads_now(self, state: np.ndarray) -> tuple[list[float], dict[str, float]]:
        """The observables, in order, and the functions, at *state* now."""
        weights = self._observable_weights()
        observables = [
            float(sum(f * float(state[i]) for i, f in weights.get(name, [])))
            for name in self.model.observable_names
        ]
        functions = dict(self.model._core._eval_functions(self.now, [float(x) for x in state]))
        return observables, {str(k): float(v) for k, v in functions.items()}

    def _state_reads(self, text: str) -> list[str]:
        """The observables and functions *text* names."""
        names = [*self.model.observable_names, *self.model.function_names]
        return [n for n in names if re.search(rf"(?<![\w.]){re.escape(n)}(?!\w)", text)]

    def _freeze(self, text: str) -> str:
        """*text* with each observable and function it reads replaced by its value
        now. BNG2.pl substitutes them when the action runs, from the amounts of
        the moment (BNGModel.pm, setConcentration; Observable.pm, evaluate), and
        keeps only the parameters as names. An amount that is still an
        expression is a string there, which Perl reads as 0, so it counts as 0
        here too. An action replayed from before ``generate_network`` reads
        every observable as 0, as BNG2.pl does with no network yet."""
        found = self._state_reads(text)
        if not found:
            return text
        state = self._state()
        for i in self.symbolic:
            state[i] = 0.0  # as BNG2.pl's numification reads it; see the docstring
        if self._before_network:
            # Replayed from before generate_network, where BNG2.pl has no network
            # to read an observable from: every one is 0 (issue #2090).
            state[:] = 0.0
        observables, functions = self._reads_now(state)
        values = dict(zip(self.model.observable_names, observables, strict=True))
        values.update(functions)
        for name in sorted(found, key=len, reverse=True):
            pattern = rf"(?<![\w.]){re.escape(name)}(?:\(\s*\))?(?!\w)"
            text = re.sub(pattern, f"({float(values[name])!r})", text)
        return text

    def _species(self, change: StateChange) -> int:
        from bngsim._bngl_loader import _species_name

        try:
            name = _species_name(self.model, change.target or "")
        except ModelError as e:
            raise ConversionError(f"{_action(change)}: {e}") from e
        if name is None:
            raise ConversionError(
                f"{_action(change)}: the network has no species {change.target!r}"
            )
        return self.index[name]

    def _symbolic_value(self, entry: tuple) -> float:
        from bngsim._bngl_loader import _value

        if entry[0] == "param":
            return float(self.model.get_param(entry[1])) / entry[2]
        v = _value(self.model, entry[1])
        if v is None:
            raise ConversionError(f"{entry[1]!r} does not evaluate in the model")
        return v

    def _resolve_symbolic(self) -> None:
        """Write each expression-valued amount as its value now, as BNG2.pl writes
        the network a run reads."""
        if not self.symbolic:
            return
        state = self._state()
        for i, entry in self.symbolic.items():
            state[i] = self._symbolic_value(entry)
        self.model.set_state(state)

    def _set_params(self, values: dict[str, float]) -> None:
        """Set parameters and nothing else. bngsim's ``set_param`` moves a species
        whose amount names the parameter while it is still at its initial
        amount; BNG2.pl moves it only while its amount is still that expression,
        which :attr:`symbolic` tracks and each run reads."""
        missing = [n for n in values if n not in self.model.param_names]
        if missing:
            raise ConversionError(
                f"setParameter: the model has no parameter {missing[0]!r}; BNG2.pl refuses it too"
            )
        state = self._state()
        self.model.set_params(values)
        self._hold_pinned()
        self.model.set_state(state)

    def _hold_pinned(self) -> None:
        """Write each pinned parameter back to its number where a write moved it:
        its expression followed what it reads, which BNG2.pl's would not have.
        Once it differs from its expression, set_param overrides it (#188)."""
        # More than once: writing one back can move another that sat on its
        # number only because of what the first had become (``k3 k2/k1`` at 0.5
        # while k2 followed k1; with k2 back at 0.5 it is 0.5/k1). A network's
        # expressions read no parameter through itself, so each pass settles at
        # least one more of them, and the bound is not reached.
        for _ in range(len(self.pinned) + 1):
            moved = {n: v for n, v in self.pinned.items() if float(self.model.get_param(n)) != v}
            if not moved:
                return
            self.model.set_params(moved)
        # Reached anyway: a run now would read a parameter off its number, with
        # no word of it. Say so, as _follow does where its chain does not settle.
        unsettled = sorted(
            n for n, v in self.pinned.items() if float(self.model.get_param(n)) != v
        )
        if unsettled:
            raise ConversionError(
                f"the parameters {unsettled}, each set to a number, do not hold it: writing "
                "them back keeps moving them"
            )

    def _pin(self, name: str, value: float | None) -> None:
        """Record that *name* now holds *value* as a number (``None``: it holds an
        expression an action set, or nothing an action set)."""
        if value is not None and name in self.declared_exprs:
            self.pinned[name] = float(value)
        else:
            self.pinned.pop(name, None)

    def _param_state(
        self,
    ) -> tuple[dict[str, float], set[str], dict[str, str], dict[str, float]]:
        """The parameters a ``saveParameters`` keeps: constants and constant
        expressions (BNG2.pl's ``copyConstant``), not the slots bngsim keeps for
        a function's or an observable's value. An expression an action set
        is kept as the expression, as BNG2.pl's copy keeps it (issue #1682)."""
        names = list(self.model.param_names)
        derived = {n for n, e in zip(names, self.model.param_is_expression, strict=True) if e}
        computed = set(self.model.function_names) | set(self.model.observable_names)
        kept = [n for n in names if n not in computed]
        values = {n: float(self.model.get_param(n)) for n in kept}
        # The pins too: a parameter a number ended is a constant in BNG2.pl's
        # copy, even where that number is what its expression gives (#1738).
        return values, derived, dict(self.param_exprs), dict(self.pinned)

    def _param_reads(self, text: str) -> list[str]:
        """The parameters *text* names, the slots of functions and observables
        aside (a value that reads those is refused, :meth:`_change`)."""
        computed = set(self.model.function_names) | set(self.model.observable_names)
        names = [n for n in self.model.param_names if n not in computed]
        return [n for n in names if re.search(rf"(?<![\w.]){re.escape(n)}(?!\w)", text)]

    def _defines_recursively(self, name: str, text: str) -> bool:
        """Whether setting *name* to *text* defines it through itself, directly
        or through the expressions it reads, which BNG2.pl refuses ("Parameter
        k2 is defined recursively"): those an action set, and those the
        network declares, ``k3 2*k1`` (BNG2.pl: "Max recursion depth"). A
        parameter a number ended reads nothing, even where the model still
        holds its expression because the number is what it gives (#1738)."""
        names = list(self.model.param_names)
        declared = {
            n: e
            for n, e, live in zip(
                names,
                self.model.param_expressions,
                self.model.param_is_expression,
                strict=True,
            )
            if live and e and n not in self.pinned
        }
        seen: set[str] = set()
        stack = self._param_reads(text)
        while stack:
            read = stack.pop()
            if read == name:
                return True
            if read in seen:
                continue
            seen.add(read)
            if read in self.param_exprs:
                stack.extend(self._param_reads(self.param_exprs[read]))
            elif read in declared:
                stack.extend(self._param_reads(declared[read]))
        return False

    def _follow(self) -> None:
        """Bring each parameter an action set to an expression up to what it
        reads now, as BNG2.pl evaluates it where it is used (issue #1682). An
        expression may read another, so this repeats until none moves; none
        reads itself, which :meth:`_change` refuses. One that does not evaluate
        is refused only once none moves: what it reads may still be on its way
        to the value it settles at (issue #1876)."""
        from bngsim._bngl_loader import _value

        for _ in range(len(self.param_exprs) + 2):
            moved = False
            unsettled: tuple[str, str] | None = None
            for name, text in self.param_exprs.items():
                value = _value(self.model, text)
                if value is None or math.isnan(value):
                    unsettled = unsettled or (name, text)
                    continue
                if float(self.model.get_param(name)) != value:
                    self._set_params({name: value})
                    moved = True
            if not moved:
                if unsettled is not None:
                    name, text = unsettled
                    raise ConversionError(
                        f'setParameter("{name}","{text}"): the value does not evaluate '
                        "in the model"
                    )
                return
        # A chain settles in one pass per expression; one that does not reads
        # itself, which the check at the setParameter is meant to have refused.
        raise ConversionError(
            f"the parameters {sorted(self.param_exprs)} set to expressions do not settle: "
            "they are defined through each other, which BNG2.pl refuses"
        )

    # ── steps ─────────────────────────────────────────────────────────────
    def run(self) -> list[ProtocolRun]:
        from bngsim.convert._protocol import Experiment, StateChange

        runs: list[ProtocolRun] = []
        for step in self.protocol.steps[self.protocol.generation_step or 0 :]:
            if isinstance(step, Experiment):
                runs.append(self._experiment(step))
            elif isinstance(step, StateChange):
                self._change(step)
        return runs

    def _change(self, change: StateChange) -> None:
        kind = change.kind
        label = change.label or _DEFAULT_LABEL
        if kind == "set_parameter":
            name = change.target or ""
            if change.value_expr is not None and self._state_reads(change.value_expr):
                # BNG2.pl makes such a parameter a function of the state, read
                # anew through every later run (BNGModel.pm, setParameter
                # substitutes nothing); bngsim cannot turn a parameter into one.
                raise ConversionError(
                    f"{_action(change)}: the value reads "
                    f"{', '.join(self._state_reads(change.value_expr))}, which makes the "
                    "parameter a function of the state in BNG2.pl; bngsim cannot do that"
                )
            reads = (
                self._param_reads(change.value_expr)
                if change.value_expr is not None and not change.evaluated_once
                else []
            )
            if reads and self._defines_recursively(name, change.value_expr or ""):
                raise ConversionError(
                    f"{_action(change)}: the value reads {name} through itself; BNG2.pl "
                    f'refuses it too ("Parameter {name} is defined recursively")'
                )
            value = self._value(change)
            # A number replaces the network's expression, whatever it is (#1738).
            self._pin(name, None if reads else value)
            self._set_params({name: value})
            # BNG2.pl keeps a value that reads other parameters as that
            # expression (BNGModel.pm, setParameter: the .net it writes lists
            # `k2 k1*3`), so the parameter follows them; a number ends that.
            self.param_exprs.pop(name, None)
            if reads:
                self.param_exprs[name] = change.value_expr or ""
            self._follow()
        elif kind == "set_concentration":
            i = self._species(change)
            if (
                change.value is None
                and change.value_expr is not None
                and not change.evaluated_once
            ):
                # BNG2.pl keeps an expression amount as one: it follows its
                # parameters until a run (BNGModel.pm, setConcentration's NewConc),
                # with its observables and functions read now. A SED-ML change
                # is evaluated once, here, and holds (issue #1737).
                self.symbolic[i] = ("expr", self._freeze(change.value_expr))
                value = self._value(change)
            else:
                self.symbolic.pop(i, None)
                value = self._value(change)
            state = self._state()
            state[i] = value
            self.model.set_state(state)
        elif kind == "add_concentration":
            i = self._species(change)
            state = self._state()
            if self.symbolic.pop(i, None) is None:
                base = state[i]
            else:
                # Not a number yet: BNG2.pl adds to the species' own declared
                # amount (BNGModel.pm, addConcentration: evaluate
                # $spec->Concentration), not to what a setConcentration left.
                if self.declared is None:
                    raise ConversionError(
                        f"{_action(change)}: BNG2.pl adds to the species' declared amount, "
                        "which an action before generation changed, and the loaded network "
                        "holds only the changed one"
                    )
                declared = self.declared[1].get(i)
                base = (
                    self._symbolic_value(declared)
                    if declared is not None
                    else float(self.declared[0][i])
                )
            state[i] = base + self._value(change)
            self.model.set_state(state)
        elif kind == "save_concentrations":
            self.saved_conc[label] = (self._state(), dict(self.symbolic))
        elif kind == "reset_concentrations":
            self._reset_concentrations(label, change)
        elif kind == "save_parameters":
            self.saved_params[label] = self._param_state()
        elif kind == "reset_parameters":
            if label not in self.saved_params:
                raise ConversionError(
                    f"{_action(change)}: nothing saved under {label!r}; BNG2.pl stops here"
                )
            saved = self.saved_params[label]
            if saved is None:
                why = self.unmade.get(("params", label))
                raise ConversionError(
                    f"{_action(change)}: the parameters saved under {label!r} before the "
                    "network was generated were changed before it too, so the loaded "
                    "model does not hold them"
                    + (f", and making them again from the actions failed: {why}" if why else "")
                )
            # The saved values agree with the saved expressions: every change
            # brought those up to date before the save.
            self._restore_params(*saved)
        else:  # pragma: no cover — the parser makes no other kind
            raise ConversionError(f"unknown protocol step {kind!r}")

    def _reset_concentrations(self, label: str, change: StateChange | None = None) -> None:
        where = _action(change) if change is not None else "resetConcentrations"
        if label in self.saved_conc:
            snap = self.saved_conc[label]
            if snap is None:
                why = self.unmade.get(("conc", label))
                raise ConversionError(
                    f"{where}: the concentrations saved under {label!r} before the network "
                    "was generated were changed before it too, so the loaded model does "
                    "not hold them"
                    + (f", and making them again from the actions failed: {why}" if why else "")
                )
        elif label == _DEFAULT_LABEL:
            snap = self.declared
            if snap is None:
                raise ConversionError(
                    f"{where}: with nothing saved, BNG2.pl goes back to the seed species "
                    "as declared, but an action before generation changed them, and the "
                    "loaded network holds only the changed amounts"
                )
        else:
            raise ConversionError(f"{where}: nothing saved under {label!r}; BNG2.pl stops here")
        state, symbolic = snap
        self.model.set_state(state.copy())
        self.symbolic = dict(symbolic)

    def _restore_params(
        self,
        values: dict[str, float],
        derived: set[str],
        exprs: dict[str, str],
        pinned: dict[str, float],
    ) -> None:
        self.param_exprs = dict(exprs)
        self.pinned = dict(pinned)
        names = list(self.model.param_names)
        now = {n: float(self.model.get_param(n)) for n in names}
        primary = {n: v for n, v in values.items() if n not in derived and now.get(n) != v}
        if primary:
            self._set_params(primary)
        # A derived parameter a setParameter overrode since the save: writing back
        # the value its expression gives re-attaches it (issue #188). Its
        # expression gives that value only once what it reads is back, so one
        # written before a parameter it reads stays a number, at the saved
        # value. Hence twice, in the model's order (a set's follows the hash
        # seed, issue #1870), with every value back before the second.
        expr_now = dict(zip(names, self.model.param_is_expression, strict=True))
        overridden = {
            n: values[n] for n in names if n in derived and n in values and not expr_now[n]
        }
        if overridden:
            self._set_params(overridden)
        # A parameter an action set to an expression is written back with the
        # constants, as its saved number, which re-attaches it to its declared
        # expression where the two agree before what the declared one reads is
        # back; it then follows that one. Its own expression puts it back,
        # overridden values or not (issue #1876).
        self._follow()
        if overridden:
            self._set_params(overridden)

    # ── runs ──────────────────────────────────────────────────────────────
    def _experiment(self, exp: Experiment) -> ProtocolRun:
        if exp.kind == "simulate":
            return ProtocolRun(experiment=exp, result=self._run(exp))
        values = _scan_values(exp)
        results = self._scan(exp, values, reset=exp.reset_between)
        if exp.kind == "bifurcate":
            back = _scan_values(exp, backward=True)
            back_results = self._scan(exp, back, reset=False)
            return ProtocolRun(
                experiment=exp,
                scan_values=tuple(values),
                scan_results=results,
                backward_values=tuple(back),
                backward_results=back_results,
            )
        return ProtocolRun(experiment=exp, scan_values=tuple(values), scan_results=results)

    def _scan(self, exp: Experiment, values: list[float], *, reset: bool) -> tuple[Result, ...]:
        """BNG2.pl's ``parameter_scan``: save as "SCAN", then per value set the
        parameter, reset to "SCAN" if resetting, and run; reset once more at the
        end if resetting. The parameter keeps its last value.

        With ``parallel=>1`` BNG2.pl forks ``num_cores`` processes, each running
        a batch of ``ceil(n/num_cores)`` consecutive points from the state
        before the scan, and the scan leaves that state as it was: the
        parameter, the clock and the amounts (issue #2261). Each batch here
        starts from that state, and the scan ends back at it."""
        parameter = exp.scan_parameter or ""
        self.saved_conc["SCAN"] = (self._state(), dict(self.symbolic))
        if not _parallel_of(exp):
            return self._scan_points(exp, parameter, values, reset=reset)
        from bngsim.convert._protocol import _num_or

        # _check_runnable refused any other: a whole number, 1 or more.
        cores = _num_or(exp.extra.get("num_cores"), 1.0)
        batch = max(1, math.ceil(len(values) / int(cores)))
        before = (
            self._state(),
            dict(self.symbolic),
            self._param_state(),
            self.now,
        )
        results: list[Result] = []
        for start in range(0, len(values), batch):
            self._back_to(before)
            results.extend(
                self._scan_points(exp, parameter, values[start : start + batch], reset=reset)
            )
        self._back_to(before)
        return tuple(results)

    def _back_to(self, before: tuple) -> None:
        """Put back the state a parallel scan's forked processes start from."""
        state, symbolic, params, now = before
        self._restore_params(*params)
        self.model.set_state(state.copy())
        self.symbolic = dict(symbolic)
        self.now = now

    def _scan_points(
        self, exp: Experiment, parameter: str, values: list[float], *, reset: bool
    ) -> tuple[Result, ...]:
        """Run *values* one after another, as one BNG2.pl process does."""
        results: list[Result] = []
        for value in values:
            # BNG2.pl sets each point with setParameter: a number, which ends an
            # expression the parameter held, and which those that read it follow.
            self._pin(parameter, float(value))
            self._set_params({parameter: float(value)})
            self.param_exprs.pop(parameter, None)
            self._follow()
            if reset:
                self._reset_concentrations("SCAN")
            result = self._run(exp)
            result.custom_attrs["scan_parameter"] = parameter
            result.custom_attrs["scan_value"] = float(value)
            results.append(result)
        if reset:
            self._reset_concentrations("SCAN")
        return tuple(results)

    def _number(self, exp: Experiment, key: str) -> float | None:
        """A hash value as a number: as written, or evaluated in the live model."""
        from bngsim._bngl_loader import _value

        raw = exp.extra.get(key)
        if raw is None:
            return None
        if isinstance(raw, bool):
            return float(raw)
        if isinstance(raw, (int, float)):
            return float(raw)
        v = _value(self.model, str(raw))
        if v is None:
            raise ConversionError(f"{_describe(exp)}: {key}=>{raw} does not evaluate in the model")
        return v

    def _own_seed(self, exp: Experiment) -> int | None:
        """The experiment's ``seed``, if it names one. An int is taken as it
        is: through :meth:`_number`'s float, a seed past 2**53 ran rounded
        (issue #1517)."""
        raw = exp.extra.get("seed")
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        value = self._number(exp, "seed")
        return None if value is None else int(value)

    def _simulator(self, exp: Experiment):
        from bngsim._simulator import Simulator

        method = _method_of(exp)
        poplevel = None
        if method == "psa":
            poplevel = self._number(exp, "poplevel")
            if poplevel is None:
                warnings.warn(
                    f"{_describe(exp)} names no poplevel; BNG2.pl's default, "
                    f"{_BNG_POPLEVEL:g}, is used",
                    ConversionWarning,
                    stacklevel=5,
                )
                poplevel = _BNG_POPLEVEL
        key = (method, poplevel)
        if key not in self._sims:
            self._sims[key] = Simulator(self.model, method=method, poplevel=poplevel)
        return method, self._sims[key]

    def _run(self, exp: Experiment) -> Result:
        """One BNG2.pl ``simulate``: from the state the last run left, from the
        model time for ``continue=>1``, else from ``t_start``."""
        from bngsim.convert._protocol import _as_bool

        for key in exp.extra:
            low = str(key).lower()
            if (
                low not in _RUN_KEYS
                and low not in _OUTPUT_KEYS
                and low not in _REFUSED_KEYS
                and low not in _SCAN_KEYS
                and low != _MAX_SIM_STEPS
                and low not in (_STOP_IF, _PRINT_ON_STOP, _OUTPUT_STEP_INTERVAL)
            ):
                warnings.warn(
                    f"{_describe(exp)}: {key} is not an argument this replay reads; it is ignored",
                    ConversionWarning,
                    stacklevel=5,
                )
        method, sim = self._simulator(exp)
        continued = _as_bool(exp.extra.get("continue", 0))
        named_start = self._number(exp, "t_start") if continued else None
        if named_start is not None and not math.isclose(
            named_start, self.now, rel_tol=1e-9, abs_tol=1e-12
        ):
            # The parse checks this where it knows the model time; after a run
            # that can stop early only the replay does (BNGAction.pm, simulate).
            raise ConversionError(
                f"{_describe(exp)}: continue=>1 with t_start={named_start:g}, but the model "
                f"time is {self.now:g}; BNG2.pl refuses a continuation that does not start there"
            )
        t0 = self.now if continued else float(exp.t_span[0])
        self._ask_where_it_starts(t0)
        if exp.output_start is not None:
            # A SED-ML run whose output starts after it does (issue #1493): the
            # part before outputStartTime is integrated and not output.
            self._run_to(exp, method, sim, t0, float(exp.output_start))
            t0 = float(exp.output_start)
        if exp.sample_times is not None:
            times = [t0, *(t for t in exp.sample_times[1:] if t > t0)]
            t_end = times[-1]
        else:
            t_end = float(exp.t_span[1])
            times = None
        if t_end <= t0:
            warnings.warn(
                f"{_describe(exp)}: t_end ({t_end:g}) is not past t_start ({t0:g}); "
                "BNG2.pl warns too, and writes the one row at t_start",
                ConversionWarning,
                stacklevel=5,
            )
            return self._one_row(t0)
        kwargs: dict[str, Any] = {}
        steady = method == "ode" and _as_bool(exp.extra.get("steady_state", 0))
        if method == "ode":
            kwargs.update(self._tolerances(exp))
            if steady:
                kwargs["steady_state"] = True
        else:
            seed = self._own_seed(exp)
            kwargs["seed"] = (
                seed
                if seed is not None
                else int(self._seeds.spawn(1)[0].generate_state(1)[0] >> 1)
            )
            # Issue #2352: the cap on the run's firings, checked before any
            # step ran (_check_runnable). The run that reaches it ends there,
            # and the next action starts from that state and time.
            for key, raw in exp.extra.items():
                if str(key).lower() == _MAX_SIM_STEPS:
                    cap = _max_sim_steps(raw)
                    if cap is not None:
                        kwargs["max_sim_steps"] = cap
                elif str(key).lower() == _STOP_IF:
                    # The condition the run ends at, where BNG2.pl reads one
                    # (issue #2352). print_on_stop changes no row here.
                    condition = _stop_if(raw)
                    if condition is not None:
                        kwargs["stop_if"] = condition
                elif str(key).lower() == _OUTPUT_STEP_INTERVAL:
                    # The rows the run writes at its firings (issue #2352),
                    # counted from this action's start.
                    interval = _output_step_interval(raw)
                    if interval is not None:
                        kwargs["output_step_interval"] = interval
        self._resolve_symbolic()
        # A simulate action runs from the state the protocol left, as BNG2.pl's
        # does, from whatever time it names; the first was asked above (#1701).
        try:
            if times is not None:
                result = sim.run(sample_times=times, start="live", **kwargs)
            else:
                result = sim.run(
                    t_span=(t0, t_end), n_points=int(exp.n_points), start="live", **kwargs
                )
        except UsageError as e:
            # A stop_if the model cannot read is the protocol's to answer for
            # (issue #2352); BNG2.pl refuses it too, at this action.
            if "stop_if" in kwargs and "stop_if" in str(e):
                raise ConversionError(f"{_describe(exp)}: {e}") from None
            raise
        if steady and not result.solver_stats.get("steady_state_reached"):
            message = (
                f"{_describe(exp)} did not reach a steady state by t_end={t_end:g}; "
                "BNG2.pl stops the protocol there"
            )
            # A notice of the run, which it says of itself (issue #1703).
            _notices.add(
                result,
                _notices.Notice(
                    ConversionWarning.__name__, "protocol.steady_state_not_reached", message
                ),
            )
            _notices.warn(
                message,
                ConversionWarning,
                code="protocol.steady_state_not_reached",
                stacklevel=5,
                record=False,
            )
        # A run reads every amount as a number, and leaves them so (the run
        # writes its end state back to the model).
        self.symbolic.clear()
        self.now = float(result.time[-1])
        return result

    def _ask_where_it_starts(self, t0: float) -> None:
        """Warn where the replay's first run, at *t0*, starts from the end of a run
        made on the model before the replay, with the clock set back (issue
        #1701), as a second ``Simulator.run`` is warned. The replay runs on a
        clone, which holds that state and its record. Its own runs continue the
        state on purpose, as BNG2.pl's successive ``simulate`` actions do, and
        pass ``start="live"``."""
        if self._start_asked:
            return
        self._start_asked = True
        from bngsim._simulator import _MODEL_REMEDY, _warn_if_start_restarts_the_clock

        _warn_if_start_restarts_the_clock(
            self.model, t0, what="This protocol's first run", remedy=_MODEL_REMEDY
        )

    def _tolerances(self, exp: Experiment) -> dict[str, Any]:
        """An ODE run's rtol and atol: the replay's, else the action's, else
        run_network's, with the atol exact as run_network holds it."""
        from bngsim._atol import ExactAtol

        rtol = self._rtol if self._rtol is not None else self._number(exp, "rtol")
        atol = self._atol if self._atol is not None else self._number(exp, "atol")
        return {
            "rtol": _BNG_RTOL if rtol is None else rtol,
            "atol": ExactAtol(_BNG_ATOL if atol is None else atol),
        }

    def _run_to(self, exp: Experiment, method: str, sim: Any, t0: float, t1: float) -> None:
        """Integrate from *t0* to *t1* and output nothing: the part of a SED-ML
        run before its outputStartTime (issue #1493). The run that outputs then
        starts from the state this leaves, at *t1*."""
        if t1 <= t0:
            return
        kwargs: dict[str, Any] = {}
        if method == "ode":
            kwargs.update(self._tolerances(exp))
        else:
            # The run that outputs takes the action's seed. This leg takes the
            # second seed derived from it, as EvaluationSpec.evaluate does, so
            # a seeded run is one run on every replay; on a seed of its own,
            # two runs reported one seed (issue #1517). Unseeded, its own.
            seed = self._own_seed(exp)
            kwargs["seed"] = (
                derived_seeds(seed, 2)[1]
                if seed is not None
                else int(self._seeds.spawn(1)[0].generate_state(1)[0] >> 1)
            )
        self._resolve_symbolic()
        sim.run(t_span=(t0, t1), n_points=2, start="live", **kwargs)
        self.symbolic.clear()
        self.now = t1

    def _one_row(self, t0: float) -> Result:
        """A run that runs no time, as BNG2.pl's does: one row, the state at *t0*,
        whose amounts it then reads back as numbers."""
        from bngsim._result import Result, _is_internal_name, _is_user_function

        self.now = t0
        self._resolve_symbolic()
        self.symbolic.clear()
        state = self._state()
        observables, functions = self._reads_now(state)
        # As a run's Result reports them, by the same rules: the auto-generated
        # _rateLawN functions and bngsim's own __bngsim_* observables and
        # functions (a legacy .net Sat/Hill law's rewrite, issues #61 and #2239)
        # are left out.
        kept = [
            (n, v)
            for n, v in zip(self.model.observable_names, observables, strict=True)
            if not _is_internal_name(n)
        ]
        names = [n for n in functions if _is_user_function(n)]
        result = Result(
            _time=np.array([t0]),
            _species=state[None, :],
            _observables=np.array([[v for _, v in kept]]),
            _expressions=np.array([[functions[n] for n in names]]) if names else None,
            _species_names=list(self.model.species_names),
            _observable_names=[n for n, _ in kept],
            _expression_names=names,
        )
        # Its one row is its start, recorded as a run's is (issue #1701).
        from bngsim._simulator import _start_record

        result._started_from, result._start_state = _start_record(self.model._core, state)
        return result


def _action(change: StateChange | None) -> str:
    if change is None:
        return "the protocol"
    from bngsim.convert._protocol import _state_change_action

    return _state_change_action(change)
