"""bngsim.pysb — run a PySB model on BNGsim, through PySB's own simulator interface.

:class:`BngsimSimulator` is a `PySB <https://pysb.org>`_ simulator, used as
``ScipyOdeSimulator`` and ``BngSimulator`` are: it takes a PySB model, and
``run()`` returns a PySB ``SimulationResult``. It runs ODE and exact stochastic
(SSA) simulations in this process. ``run()`` is an ODE run unless
``method="ssa"`` is given, where ``BngSimulator`` runs SSA by default.

PySB writes the model's reaction network with BioNetGen (``BNG2.pl``, found
through ``$BNGPATH``), once, when the simulator is made. BNGsim loads that
network and compiles it once, and every parameter set, starting state and
repeat then runs on it.

This module needs PySB, which is not a dependency of bngsim::

    pip install bngsim pysb python-dateutil

(``pysb.simulator`` imports ``dateutil``, which PySB 1.17.0 does not declare.)
Importing the module without them raises :class:`bngsim.DependencyError`, an
``ImportError``. ``import bngsim`` never imports PySB; :data:`bngsim.HAS_PYSB`
says whether it is installed.

Example
-------
>>> import numpy as np
>>> from bngsim.pysb import BngsimSimulator
>>> from pysb.examples.michment import model
>>> sim = BngsimSimulator(model, tspan=np.linspace(0, 50, 101))
>>> ode = sim.run()
>>> ssa = sim.run(method="ssa", n_runs=100, seed=1)
"""

from __future__ import annotations

import queue
import tempfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from bngsim._atol import AtolLike
from bngsim._error_codes import install, use_method
from bngsim._exceptions import DependencyError, InvalidModelError, ParameterError, UsageError
from bngsim._model import Model
from bngsim._seed import _resolve_seed, derived_seeds
from bngsim._simulator import Simulator

_INSTALL = "pip install pysb python-dateutil"

try:
    from pysb.bng import _parse_group, _parse_species, generate_network, load_equations
    from pysb.core import as_complex_pattern
    from pysb.generator.bng import format_complexpattern
    from pysb.simulator.base import SimulationResult
    from pysb.simulator.base import Simulator as _PysbSimulator
except ModuleNotFoundError as exc:
    raise DependencyError(
        f"bngsim.pysb needs PySB and python-dateutil, and {exc.name!r} is not installed. "
        f"Install them with: {_INSTALL}",
        remedies=[install("pysb", command=_INSTALL)],
    ) from exc

__all__ = ["BngsimSimulator"]

#: Why a method another PySB simulator has is refused here, and what to use.
_REFUSED = {
    "nf": (
        "network-free simulation of a PySB model is not supported by bngsim.pysb yet. "
        "PySB's BngSimulator runs it"
    ),
    "pla": (
        "BNGsim has no partitioned-leaping algorithm. Its own approximate method, PSA, is a "
        "different approximation, and is not run in its place. Use method='ssa' for an "
        "exact run; PySB's BngSimulator runs 'pla'"
    ),
}


class BngsimSimulator(_PysbSimulator):
    """Simulate a PySB model with BNGsim.

    Parameters
    ----------
    model : pysb.Model
        The model. Its reaction network is generated here, by BioNetGen.
    tspan : array_like, optional
        The output times, in increasing order; they need not be evenly spaced.
        The run starts at the first one, from the initial conditions, as in
        PySB's other simulators. May be given to :meth:`run` instead.
    initials : array_like, dict or pandas.DataFrame, optional
        Initial amounts in place of the model's, as PySB takes them: one row
        per simulation in the order of ``model.species``, or a dict of species
        pattern to amount or list of amounts.
    param_values : array_like, dict or pandas.DataFrame, optional
        Parameter values in place of the model's, as PySB takes them: one row
        per simulation in the order of ``model.parameters``, or a dict of
        parameter name to value or list of values.
    verbose : bool or int, optional
        PySB's logging level.

    Raises
    ------
    bngsim.InvalidModelError
        If the model's species or observables were filled earlier from another
        network than the one BioNetGen generates now.

    Notes
    -----
    BNGsim's errors and warnings reach the caller as they are. In particular a
    run that fails raises, where ``ScipyOdeSimulator`` fills the rest of the
    trajectory with NaN.

    BioNetGen writes a compartment's volume into the rate constants as a
    number, so the size of a compartment cannot vary between the runs of one
    simulator: BNGsim refuses it with a :class:`bngsim.ParameterError`. Set the
    size on the PySB model and make a new simulator.

    A simulator keeps the network it was made with. New values of the model's
    parameters are used by the next run; after any other change to the model,
    call ``model.reset_equations()`` and make a new simulator.

    Examples
    --------
    >>> sim = BngsimSimulator(model, tspan=np.linspace(0, 50, 101))
    >>> scan = sim.run(param_values={"kf": [0.1, 1.0, 10.0]})
    >>> [y[-1] for y in scan.observables]          # doctest: +SKIP
    """

    _supports = {"multi_initials": True, "multi_param_values": True}
    _run_params: Any  # PySB's, which has no types

    def __init__(
        self,
        model: Any,
        tspan: Any = None,
        initials: Any = None,
        param_values: Any = None,
        verbose: bool | int = False,
    ) -> None:
        # Before PySB's own __init__, which checks an array of initials against
        # model.species: load_equations fills that where the model has none yet.
        network = generate_network(model, verbose=verbose)
        with tempfile.TemporaryDirectory(prefix="bngsim_pysb_") as folder:
            path = Path(folder) / "model.net"
            path.write_text(network, encoding="utf-8")
            self._network = Model.from_net(path)
            # Not where only model.reactions is empty: a model whose rules never
            # fire has species and no reactions, and reading its network twice
            # counts every observable twice.
            if not model.species:
                try:
                    load_equations(model, str(path))
                except Exception:
                    # It fills the species first. A model left with those alone
                    # would be taken for loaded the next time.
                    model.reset_equations()
                    raise
        # By method, the copies of the network that runs use, one per thread.
        # They are kept from call to call: a fit makes thousands of short ones.
        self._workers: dict[str, list[_Worker]] = {}
        # The network's own parameters. A worker made later must not look for
        # one added to the model since.
        self._names = [p.name for p in model.parameters]
        self._check_equations(model, network)
        self._species = model.species
        super().__init__(
            model,
            tspan=tspan,
            initials=initials,
            param_values=param_values,
            verbose=verbose,
        )

    def _check_equations(self, model: Any, text: str) -> None:
        """Refuse a model whose species are not the loaded network's, in order,
        or whose observables do not count the ones they do in *text*, its file.

        Every state passed to BNGsim and every trajectory passed back is a bare
        array in this order, so two species swapped would give each the other's
        numbers. PySB computes the observables from it, and one with no species
        yet, as after generate_equations() failed part-way, would be 0.
        """
        loaded = self._network.species_names
        # BioNetGen's text for a species is not PySB's, so PySB reads both.
        reader = SimpleNamespace(
            monomers=model.monomers,
            compartments=model.compartments,
            species=[],
            observables={
                o.name: SimpleNamespace(species=[], coefficients=[]) for o in model.observables
            },
        )
        for name in loaded:
            _parse_species(reader, f"1 {name} 0")
        for line in text.partition("begin groups\n")[2].partition("end groups")[0].splitlines():
            _parse_group(reader, line)
        where = None
        if len(loaded) != len(model.species):
            where = f"it has {len(model.species)} species and the network has {len(loaded)}"
        else:
            for i, (ours, theirs) in enumerate(zip(reader.species, model.species, strict=True)):
                # The text first: matching two patterns as graphs is slow.
                if format_complexpattern(ours) != format_complexpattern(
                    theirs
                ) and not ours.is_equivalent_to(theirs):
                    where = f"species {i} is {theirs} in the model and {ours} in the network"
                    break
            for observable in model.observables if where is None else ():
                counted = reader.observables[observable.name]
                if (observable.species, observable.coefficients) != (
                    counted.species,
                    counted.coefficients,
                ):
                    where = (
                        f"observable {observable.name} counts {len(observable.species)} species "
                        f"in the model and {len(counted.species)} in the network"
                    )
                    break
        if where is not None:
            raise InvalidModelError(
                "The model's equations are not the network BioNetGen generates for it now: "
                f"{where}. The model was probably changed after its equations were generated, "
                "or they were loaded from another network, or generating them failed "
                "part-way. Call model.reset_equations() and make a new BngsimSimulator."
            )

    @property
    def param_values(self) -> Any:
        """The parameter values of each simulation, one row each: those of
        ``model.parameters``, then those of the parameters BioNetGen added."""
        run = self._run_params
        if self._model._derived_parameters and isinstance(run, np.ndarray):
            # For a model with such parameters PySB pairs the names with the
            # rows of this array where it means the columns, and gives a
            # parameter another one's value. A dict of columns is read right.
            names = self._model.parameters.keys()
            self._run_params = dict(zip(names, run.T, strict=False))
        return super().param_values

    @param_values.setter
    def param_values(self, new_params: Any) -> None:
        self._params = self._process_incoming_params(new_params)

    def run(
        self,
        tspan: Any = None,
        initials: Any = None,
        param_values: Any = None,
        n_runs: int = 1,
        method: str = "ode",
        seed: int | None = None,
        num_processors: int = 1,
        *,
        rtol: float | None = None,
        atol: AtolLike | None = None,
        max_steps: int | None = None,
        max_step: float | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Run every parameter set and starting state, and return PySB's result.

        Parameters
        ----------
        tspan, initials, param_values
            As for the class, for this call only.
        n_runs : int
            SSA only: how many times to run each parameter set.
        method : {"ode", "ssa"}
            ``"ode"``, the default, integrates with CVODE. ``"ssa"``, which is
            ``BngSimulator``'s default, is exact stochastic simulation. PySB's
            ``"nf"`` and ``"pla"`` are refused.
        seed : int, optional
            SSA only. Each run has a stream of its own drawn from this seed, so
            the same call with the same seed gives the same trajectories,
            whatever ``num_processors`` is. Without one a seed is drawn, and
            ``result.run_kwargs["seed"]`` holds it either way.
        num_processors : int
            How many simulations to run at once, on threads. The results do not
            depend on it.
        rtol, atol, max_steps, max_step, timeout
            As in :meth:`bngsim.Simulator.run`: the ODE solver's tolerances and
            limits, and a limit in seconds on each simulation.

        Returns
        -------
        pysb.simulator.SimulationResult
            The simulations in order of parameter set, then repeat. PySB
            computes the observables and expressions from the species.

        Raises
        ------
        bngsim.UsageError
            For a method that is not run here, a ``tspan`` that is not in
            increasing order, an initial amount for a species that is not in
            the network, or ``n_runs`` other than 1 with ``method="ode"``.
        bngsim.InvalidModelError
            If the model's equations were reset after the simulator was made.
        bngsim.BngsimError
            What BNGsim raises for a run that fails. No partial result is
            returned.

        Notes
        -----
        An SSA run counts whole molecules. An initial amount that is not a whole
        number is rounded to the nearest one, as BioNetGen does, with a
        :class:`bngsim.SsaRoundingWarning`; ``result.initials`` keeps the
        amount asked for, and the first row of the trajectory the one used.
        """
        method = self._checked_method(method)
        n_runs = _positive_int("n_runs", n_runs)
        num_processors = _positive_int("num_processors", num_processors)
        if method == "ode" and n_runs != 1:
            raise UsageError(
                f"n_runs={n_runs} repeats a stochastic run, and every ODE run of a "
                "parameter set is the same. Use method='ssa', or leave n_runs out.",
                code="usage.conflicting_arguments",
                remedies=[use_method("ssa")],
            )
        base_seed = _resolve_seed(seed) if method == "ssa" else None
        if self._model.species is not self._species:
            # Only reset_equations() replaces the list. The rates may differ
            # where the species do not, so comparing those would not be enough.
            raise InvalidModelError(
                "The model's equations were reset after this BngsimSimulator was made, and it "
                "still has the network from before. Make a new BngsimSimulator."
            )

        options = {
            "rtol": rtol,
            "atol": atol,
            "max_steps": max_steps,
            "max_step": max_step,
            "timeout": timeout,
        }
        try:
            super().run(
                tspan=tspan,
                initials=initials,
                param_values=param_values,
                _run_kwargs={
                    "self": self,
                    "n_runs": n_runs,
                    "method": method,
                    "seed": base_seed,
                    "num_processors": num_processors,
                    **options,
                },
            )
            return self._run_all(method, n_runs, num_processors, base_seed, options)
        finally:
            # PySB does this when it makes a result, which a run that raises
            # does not reach: this call's values would stay on the simulator.
            self._reset_run_overrides()

    def _run_all(
        self,
        method: str,
        n_runs: int,
        num_processors: int,
        base_seed: int | None,
        options: dict[str, Any],
    ) -> Any:
        """Run what PySB's ``run`` has just set on the simulator."""
        times = self._checked_times()
        self._check_initials()
        values, starts = self.param_values, self.initials

        n_sims = len(values) * n_runs
        seeds = [None] * n_sims if base_seed is None else derived_seeds(base_seed, n_sims)
        given = {name: value for name, value in options.items() if value is not None}
        n_threads = min(num_processors, n_sims)
        idle: queue.SimpleQueue[_Worker] = queue.SimpleQueue()
        # Taken out for the call: a run that raises leaves a worker half set,
        # and the next call then starts on new ones.
        workers = self._workers.pop(method, [])
        while len(workers) < n_threads:
            # The first compiles the model, and a copy of it carries that along.
            source = workers[0].model if workers else self._network
            workers.append(_Worker(source.clone(), method, self._names))
        for worker in workers[:n_threads]:
            idle.put(worker)

        def simulate(i: int) -> tuple[np.ndarray, np.ndarray]:
            which = i // n_runs
            worker = idle.get()
            try:
                return worker.run(values[which], starts[which], times, seeds[i], given)
            except Exception as exc:
                if n_sims > 1:
                    _add_note(exc, f"In simulation {i}: parameter set {which}, run {i % n_runs}.")
                raise
            finally:
                idle.put(worker)

        self._logger.info("Running %d BNGsim %s simulation(s)", n_sims, method)
        if n_threads == 1:
            done = [simulate(i) for i in range(n_sims)]
        else:
            with ThreadPoolExecutor(n_threads) as pool:
                done = list(pool.map(simulate, range(n_sims)))
        self._workers[method] = workers
        self._logger.info("All simulation(s) complete")
        return SimulationResult(
            self,
            tout=[time for time, _ in done],
            trajectories=[species for _, species in done],
            simulations_per_param_set=n_runs,
        )

    @staticmethod
    def _checked_method(method: str) -> str:
        """``"ode"`` or ``"ssa"``, or a refusal that says what runs the method."""
        token = str(method).strip().lower()
        if token in ("ode", "ssa"):
            return token
        if token in _REFUSED:
            raise UsageError(
                f"method={token!r}: {_REFUSED[token]}.",
                code="usage.not_supported",
                details={"method": token},
                remedies=[use_method("ssa")] if token == "pla" else [],
            )
        raise UsageError(
            f"Unknown method {method!r}: BngsimSimulator runs 'ode' and 'ssa'.",
            code="usage.unknown_method",
            details={"method": str(method)},
        )

    def _checked_times(self) -> np.ndarray:
        """``tspan`` as an array, refused where BNGsim would sort it: the rows
        of the result would then not be the times the caller listed."""
        times = np.asarray(self.tspan, dtype=float)
        if times.ndim != 1 or times.size < 2 or bool(np.any(np.diff(times) < 0)):
            raise UsageError(
                "tspan must be a one-dimensional sequence of at least two times, in "
                "increasing order.",
                code="usage.invalid_argument",
                details={"argument": "tspan"},
            )
        return times

    def _check_initials(self) -> None:
        """Refuse an initial amount for a species the network does not have.
        PySB writes such an amount over those of other species."""
        for given in (self._initials, self._run_initials):
            for pattern in given if isinstance(given, Mapping) else ():
                if self._model.get_species_index(as_complex_pattern(pattern)) is None:
                    raise UsageError(
                        f"initials has an amount for {pattern}, which is not a species of "
                        "the model's reaction network. model.species lists them.",
                        code="usage.invalid_argument",
                        details={"argument": "initials", "value": str(pattern)},
                    )


class _Worker:
    """A copy of the network for one thread, and the parameter values it holds."""

    def __init__(self, model: Model, method: str, names: list[str]) -> None:
        self.model = model
        self._simulator = Simulator(model, method=method)
        self._stochastic = method == "ssa"
        self._names = names
        self._held = np.array([model.get_param(name) for name in names], dtype=float)

    def run(
        self,
        values: np.ndarray,
        start: np.ndarray,
        times: np.ndarray,
        seed: int | None,
        options: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """The output times and the species at each, for one simulation."""
        # Only the model's own parameters: the ones BioNetGen added are numbers
        # it computed, or follow these, and writing one would pin it.
        values = np.asarray(values, dtype=float)[: len(self._names)]
        for i in np.flatnonzero(values != self._held):
            try:
                self.model.set_param(self._names[i], float(values[i]))
            except ParameterError as exc:
                if self._names[i] in self.model.frozen_params:
                    _add_note(
                        exc,
                        "For a PySB model: set the parameter's value on the model, and make "
                        "a new BngsimSimulator.",
                    )
                raise
        self._held = values.copy()
        self.model.reset()
        self.model.set_state(np.asarray(start, dtype=float))
        if self._stochastic:
            options = {**options, "seed": seed}
        else:
            # PySB computes the observables and expressions itself.
            options = {**options, "record": "species"}
        result = self._simulator.run(sample_times=times.tolist(), start="live", **options)
        return np.asarray(result.time), np.asarray(result.species)


def _add_note(exc: Exception, note: str) -> None:
    """Python 3.11's ``add_note``, which mypy's 3.10 target does not know."""
    exc.add_note(note)  # type: ignore[attr-defined]


def _positive_int(name: str, value: Any) -> int:
    """*value* as an int of at least 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise UsageError(
            f"{name} must be a whole number of at least 1, got {value!r}.",
            code="usage.invalid_argument",
            details={"argument": name, "value": repr(value)},
        )
    return int(value)
