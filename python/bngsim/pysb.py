"""bngsim.pysb — run a PySB model on BNGsim, through PySB's own simulator interface.

:class:`BngsimSimulator` is a `PySB <https://pysb.org>`_ simulator, used as
``ScipyOdeSimulator`` and ``BngSimulator`` are: it takes a PySB model, and
``run()`` returns a PySB ``SimulationResult``. It runs ODE, exact stochastic
(SSA) and network-free simulations in this process. ``run()`` is an ODE run
unless ``method`` says otherwise, where ``BngSimulator`` runs SSA by default.

PySB writes the model's reaction network with BioNetGen (``BNG2.pl``, found
through ``$BNGPATH``), once, at the first ODE or SSA run. BNGsim loads that
network and compiles it once, and every parameter set, starting state and
repeat then runs on it. A network-free run never generates the network, so it
also runs a model whose network is too large to write out, or has no end.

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
>>> nf = sim.run(method="nf", n_runs=100, seed=1)
"""

from __future__ import annotations

import queue
import shutil
import tempfile
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from bngsim._atol import AtolLike
from bngsim._error_codes import install, use_method
from bngsim._exceptions import DependencyError, InvalidModelError, ParameterError, UsageError
from bngsim._model import Model
from bngsim._network_free_params import past_the_xmls_digits, xml_seed_species
from bngsim._nfsim_session import NfsimSession
from bngsim._rulemonkey_session import RuleMonkeySession
from bngsim._seed import _resolve_seed, derived_seeds
from bngsim._simulator import Simulator

_INSTALL = "pip install pysb python-dateutil"

try:
    from pysb.bng import (
        BngFileInterface,
        _parse_group,
        _parse_species,
        generate_network,
        load_equations,
    )
    from pysb.core import as_complex_pattern
    from pysb.generator.bng import BngGenerator, format_complexpattern
    from pysb.simulator.base import SimulationResult, SimulatorException
    from pysb.simulator.base import Simulator as _PysbSimulator
except ModuleNotFoundError as exc:
    raise DependencyError(
        f"bngsim.pysb needs PySB and python-dateutil, and {exc.name!r} is not installed. "
        f"Install them with: {_INSTALL}",
        remedies=[install("pysb", command=_INSTALL)],
    ) from exc

__all__ = ["BngsimSimulator"]

#: The network-free methods, and the session that runs each.
_ENGINES: dict[str, type[NfsimSession] | type[RuleMonkeySession]] = {
    "nf": NfsimSession,
    "rm": RuleMonkeySession,
}

#: Why a method another PySB simulator has is refused here, and what to use.
_REFUSED = {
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
        The model. BioNetGen generates its reaction network at the first ODE or
        SSA run, and not at all for a network-free run.
    tspan : array_like, optional
        The output times, in increasing order; they need not be evenly spaced.
        The run starts at the first one, from the initial conditions, as in
        PySB's other simulators. May be given to :meth:`run` instead.
    initials : array_like, dict or pandas.DataFrame, optional
        Initial amounts in place of the model's, as PySB takes them: one row
        per simulation in the order of ``model.species``, or a dict of species
        pattern to amount or list of amounts. An array needs the species, so
        the network is generated for it where ``model.species`` is empty.
    param_values : array_like, dict or pandas.DataFrame, optional
        Parameter values in place of the model's, as PySB takes them: one row
        per simulation in the order of ``model.parameters``, or a dict of
        parameter name to value or list of values.
    verbose : bool or int, optional
        PySB's logging level.

    Notes
    -----
    BNGsim's errors and warnings reach the caller as they are. In particular a
    run that fails raises, where ``ScipyOdeSimulator`` fills the rest of the
    trajectory with NaN.

    BioNetGen writes a compartment's volume into the rate constants as a
    number, so the size of a compartment cannot vary between the ODE or SSA
    runs of one simulator: BNGsim refuses it with a
    :class:`bngsim.ParameterError`. Set the size on the PySB model and make a
    new simulator.

    A simulator keeps the network its first ODE or SSA run generated. New
    values of the model's parameters are used by the next run; after any other
    change to the model, call ``model.reset_equations()`` and make a new
    simulator. A network-free run always runs the model as it is.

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
        # Before PySB's own __init__, which reads and sets several of these.
        self._model = model
        self.verbose = verbose
        self._network: Model | None = None
        self._species: Any = None  # model.species, as the network was loaded
        self._counted: dict[str, Any] = {}  # and what each observable counts
        # What runs use is kept from call to call: a fit makes thousands of short
        # ones. By method, the copies of the network; and by the text of the
        # model, the XML that network-free runs read.
        self._pools: dict[str, _Pool] = {}
        self._exports: dict[str, _Export] = {}
        # Of the call to run() that is under way: whether it is network-free, and
        # whether PySB's part of it, which checks the arguments, is done.
        self._network_free = self._running = False
        super().__init__(
            model,
            tspan=tspan,
            initials=initials,
            param_values=param_values,
            verbose=verbose,
        )

    def _load_network(self) -> Model:
        """The model's reaction network, generated at the first call."""
        model = self._model
        if self._network is not None:
            if model.species is not self._species:
                # Only reset_equations() replaces the list. The rates may differ
                # where the species do not, so comparing those would not be enough.
                raise InvalidModelError(
                    "The model's equations were reset after this BngsimSimulator generated "
                    "its network, and it still has the network from before. Make a new "
                    "BngsimSimulator."
                )
            for o in model.observables:
                if self._counted.get(o.name) != (o.species, o.coefficients):
                    raise InvalidModelError(
                        f"Observable {o.name} was added or changed after this BngsimSimulator "
                        "generated its network. Call model.reset_equations() and make a new "
                        "BngsimSimulator."
                    )
            return self._network
        text = generate_network(model, verbose=self.verbose)
        with tempfile.TemporaryDirectory(prefix="bngsim_pysb_") as folder:
            path = Path(folder) / "model.net"
            path.write_text(text, encoding="utf-8")
            network = Model.from_net(path)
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
        self._check_equations(network, text)
        # The network's own parameters. A worker made later must not look for
        # one added to the model since.
        self._names = [p.name for p in model.parameters]
        self._species = model.species
        self._counted = {
            o.name: (list(o.species), list(o.coefficients)) for o in model.observables
        }
        self._network = network
        return network

    def _check_equations(self, network: Model, text: str) -> None:
        """Refuse a model whose species are not the loaded network's, in order,
        or whose observables do not count the ones they do in *text*, its file.

        Every state passed to BNGsim and every trajectory passed back is a bare
        array in this order, so two species swapped would give each the other's
        numbers. PySB computes the observables from it, and one with no species
        yet, as after generate_equations() failed part-way, would be 0.
        """
        model, loaded = self._model, network.species_names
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
        elif network.n_reactions and not model.reactions:
            where = f"it has no reactions and the network has {network.n_reactions}"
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

    @property
    def initials(self) -> Any:
        """The initial amounts of each simulation, one row each, in the order of
        ``model.species``. ``initials_dict`` has them without a network."""
        if self._network_free:
            if self._model.species and not self._running:
                # Another run filled the list. PySB's run() checks the shape
                # against it, and reads nothing else.
                return np.broadcast_to(0.0, (self.initials_length, len(self._model.species)))
            # What PySB expects of a run without species. Its result then keeps
            # initials_dict, which may have a species the list has not.
            raise SimulatorException("A network-free run has no species list. Use initials_dict.")
        return super().initials

    @initials.setter
    def initials(self, new_initials: Any) -> None:
        self._initials = self._process_incoming_initials(new_initials)

    @property
    def initials_length(self) -> int:
        """How many simulations the initial amounts ask for."""
        if self._network_free:
            # PySB's own answer here is 1 for one set of initial amounts, which
            # it then refuses beside several parameter sets.
            asked: int = self._check_run_initials_vs_base_initials_length()
            return len(self.param_values) if asked == 1 else asked
        length: int = super().initials_length
        return length

    def _process_incoming_initials(self, new_initials: Any) -> Any:
        """PySB's, with the species it checks an array against."""
        if isinstance(new_initials, (list, np.ndarray)) and not self._model.species:
            if self._network_free:
                raise UsageError(
                    "initials as an array is in the order of model.species, which is empty: a "
                    "network-free run does not generate the network. Give a dict of species "
                    "pattern to amount.",
                    code="usage.invalid_argument",
                    details={"argument": "initials"},
                )
            self._load_network()
        return super()._process_incoming_initials(new_initials)

    def _update_initials_dict(
        self, initials_dict: Any, initials_source: Any, subs: Any = None
    ) -> Any:
        """PySB's, but for an array, which has each species of the network once.
        PySB compares every two of them as graphs, minutes for a few hundred."""
        if isinstance(initials_source, np.ndarray) and not initials_dict and self._model.species:
            return dict(zip(self._model.species, initials_source.T.copy(), strict=True))
        return super()._update_initials_dict(initials_dict, initials_source, subs)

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
        population_maps: Any = None,
    ) -> Any:
        """Run every parameter set and starting state, and return PySB's result.

        Parameters
        ----------
        tspan, initials, param_values
            As for the class, for this call only.
        n_runs : int
            How many times to run each parameter set. Not for an ODE run, which
            would repeat itself.
        method : {"ode", "ssa", "nf", "rm"}
            ``"ode"``, the default, integrates with CVODE. ``"ssa"``, which is
            ``BngSimulator``'s default, is exact stochastic simulation of the
            network. ``"nf"`` and ``"rm"`` are stochastic too and need no
            network: ``"nf"`` runs NFsim, as ``BngSimulator``'s does, and
            ``"rm"`` RuleMonkey. PySB's ``"pla"`` is refused.
        seed : int, optional
            Not for an ODE run. Each run has a stream of its own drawn from this
            seed, so the same call with the same seed gives the same
            trajectories, whatever ``num_processors`` is. Without one a seed is
            drawn, and ``result.run_kwargs["seed"]`` holds it either way.
        num_processors : int
            How many simulations to run at once, on threads. The results do not
            depend on it. NFsim runs one at a time in a process, so it makes
            ``method="nf"`` no faster.
        rtol, atol, max_steps, max_step, timeout
            As in :meth:`bngsim.Simulator.run`: the ODE solver's tolerances and
            limits, and a limit in seconds on each simulation.
        population_maps : list of pysb.simulator.PopulationMap, optional
            ``method="nf"`` only: the species to hold as counts rather than as
            particles, as ``BngSimulator`` takes them.

        Returns
        -------
        pysb.simulator.SimulationResult
            The simulations in order of parameter set, then repeat. PySB
            computes the observables and expressions from the species. A
            network-free run has no species, only observables and expressions,
            which the engine computes; ``result.initials`` is then a dict.

        Raises
        ------
        bngsim.UsageError
            For a method that is not run here, a ``tspan`` that is not in
            increasing order, an initial amount for a species that is not in
            the network, or ``n_runs`` other than 1 with ``method="ode"``.
            Network-free, for an initial amount of a pattern that is not one
            whole species, or a model with no observables or expressions.
        bngsim.InvalidModelError
            For an ODE or SSA run, if the model's species or observables were
            filled from another network than the one BioNetGen generates now, or
            if the equations were reset, or an observable added, after this
            simulator generated its network.
        bngsim.BngsimError
            What BNGsim raises for a run that fails. No partial result is
            returned.

        Notes
        -----
        A stochastic run counts whole molecules. An initial amount that is not a
        whole number is rounded to the nearest one, as BioNetGen does, with a
        :class:`bngsim.SsaRoundingWarning`; ``result.initials`` keeps the
        amount asked for, and the first row of the trajectory the one used.

        NFsim and RuleMonkey each refuse the models they would run wrong, with
        an error that names the rule or function.

        Network-free, BioNetGen writes the model out once and later calls use
        that again. A model with compartments is written once for each parameter
        set, about a second each, because the volumes in it are numbers.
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
        base_seed = None if method == "ode" else _resolve_seed(seed)
        if population_maps and method != "nf":
            raise UsageError(
                f"population_maps is for method='nf' only, and this is method={method!r}.",
                code="usage.conflicting_arguments",
                remedies=[use_method("nf")],
            )
        options = {
            "rtol": rtol,
            "atol": atol,
            "max_steps": max_steps,
            "max_step": max_step,
            "timeout": timeout,
        }
        self._network_free = method in _ENGINES
        try:
            if not self._network_free:
                self._load_network()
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
                    **({"population_maps": population_maps} if population_maps else {}),
                },
            )
            self._running = True
            return self._run_all(
                method, n_runs, num_processors, base_seed, options, population_maps or None
            )
        finally:
            self._network_free = self._running = False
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
        population_maps: Any,
    ) -> Any:
        """Run what PySB's ``run`` has just set on the simulator."""
        times = self._checked_times()
        values = self.param_values
        n_sims = len(values) * n_runs
        n_threads = min(num_processors, n_sims)
        seeds = [None] * n_sims if base_seed is None else derived_seeds(base_seed, n_sims)
        given = {name: value for name, value in options.items() if value is not None}
        # For each parameter set, the workers that run it and where they start.
        pools: list[_Pool]
        starts: Any
        if self._network_free:
            pools, starts = self._particles(method, values, population_maps)
        else:
            self._check_initials()
            # Taken out for the call: a run that raises leaves a worker half set,
            # and the next call then starts on new ones.
            pool = self._pools.pop(method, None) or self._network_pool(method)
            pool.fill(n_threads)
            pools, starts = [pool] * len(values), self.initials

        def simulate(i: int) -> tuple[np.ndarray, np.ndarray]:
            which = i // n_runs
            worker = pools[which].take()
            try:
                return worker.run(values[which], starts[which], times, seeds[i], given)
            except Exception as exc:
                if n_sims > 1:
                    _add_note(exc, f"In simulation {i}: parameter set {which}, run {i % n_runs}.")
                raise
            finally:
                pools[which].put(worker)

        self._logger.info("Running %d BNGsim %s simulation(s)", n_sims, method)
        if n_threads == 1:
            done = [simulate(i) for i in range(n_sims)]
        else:
            with ThreadPoolExecutor(n_threads) as executor:
                done = list(executor.map(simulate, range(n_sims)))
        self._logger.info("All simulation(s) complete")
        rows = [columns for _, columns in done]
        if self._network_free:
            recorded = {"trajectories": [], "observables_and_expressions": rows}
        else:
            self._pools[method] = pools[0]
            recorded = {"trajectories": rows}
        return SimulationResult(
            self, tout=[time for time, _ in done], simulations_per_param_set=n_runs, **recorded
        )

    def _network_pool(self, method: str) -> _Pool:
        """Copies of the network. The first compiles the model, and a copy of
        that one carries the compiled code along."""
        first = _Worker(self._load_network().clone(), method, self._names)
        return _Pool(lambda: _Worker(first.model.clone(), method, self._names), first)

    def _particles(
        self, method: str, values: np.ndarray, population_maps: Any
    ) -> tuple[list[_Pool], list[dict[str, float]]]:
        """For each parameter set, the sessions that run it and the initial
        amounts that are not the model's, by the ``<Species id=>`` of the XML."""
        model = self._model
        recorded = [*model.observables.keys()]
        recorded += [e.name for e in model.expressions_dynamic(include_local=False)]
        if not recorded:
            raise UsageError(
                "A network-free run records the model's observables and expressions, and this "
                "model has none. Add an Observable.",
                code="usage.invalid_argument",
                details={"argument": "method", "value": method},
            )
        given, extra = self._given_amounts()
        text = BngGenerator(
            model, additional_initials=extra, population_maps=population_maps
        ).get_content()

        names = [p.name for p in model.parameters]
        # BioNetGen writes the size of a compartment as a number, and NFsim takes
        # no parameter after that, so there each parameter set has its own XML.
        # Elsewhere one XML does for every value of the parameters.
        own = np.array([p.value for p in model.parameters], dtype=float)
        written = values if model.compartments else [own]
        former, self._exports = self._exports, {}
        exports = []
        for row in written:
            bngl = _with_values(text, names, [f"{value:.17g}" for value in row[: len(names)]])
            key = bngl if model.compartments else _with_values(text, names, names)
            if key not in self._exports:
                self._exports[key] = former.get(key) or _Export(
                    bngl,
                    dict(zip(names, row, strict=False)),
                    recorded,
                    hybrid=bool(population_maps),
                    verbose=self.verbose,
                )
            exports.append(self._exports[key])
        if not model.compartments:
            exports *= len(values)

        starts: list[dict[str, float]] = [{} for _ in values]
        if given and not model.initials:
            raise InvalidModelError(
                "initials cannot be used in a network-free run of a model that has no Initial: "
                "PySB then writes no starting species for BioNetGen. Add an Initial, of 0 if "
                "the model starts empty."
            )
        n_species = len(model.initials) + len(extra)
        for index, amounts in given.items():
            for start, export, amount in zip(
                starts, exports, np.broadcast_to(amounts, len(values)), strict=True
            ):
                # A hybrid model has more after them: the count of each population
                # that is not there at the start.
                found = len(export.species_ids)
                if found < n_species or (found > n_species and not population_maps):
                    raise InvalidModelError(
                        f"initials cannot be used: BioNetGen wrote {found} starting species "
                        f"for this model and not {n_species}."
                    )
                start[export.species_ids[index]] = float(amount)
        return [export.pool(method) for export in exports], starts

    def _given_amounts(self) -> tuple[dict[int, np.ndarray], list[Any]]:
        """The amounts in ``initials``, one for each simulation or one for all,
        and the species in it that the model does not start with. The amounts are
        by the place of the species in the XML, which has those after the
        model's own, in order."""
        given: dict[Any, Any] = {}
        for source in (self._run_initials, self._initials):
            # PySB's, which leaves a species that is there already as it is.
            given = self._update_initials_dict(given, source)
        own = [ic.pattern for ic in self._model.initials]
        checked: dict[int, np.ndarray] = {}
        extra: list[Any] = []
        for pattern, amounts in given.items():
            amounts = np.asarray(amounts, dtype=float)
            if not pattern.is_concrete():
                raise UsageError(
                    f"initials has an amount for {pattern}, which is not one whole species. "
                    "Give the state of every site, and the compartment if the model has them.",
                    code="usage.invalid_argument",
                    details={"argument": "initials", "value": str(pattern)},
                )
            # An ODE run can leave -1e-17, which is no molecules.
            if np.any(amounts <= -0.5):
                raise UsageError(
                    f"initials has a negative amount for {pattern}.",
                    code="usage.invalid_argument",
                    details={"argument": "initials", "value": str(pattern)},
                )
            place = next((i for i, cp in enumerate(own) if pattern.is_equivalent_to(cp)), None)
            if place is None:
                if not amounts.any():
                    continue  # it starts at 0 without being named
                place = len(own) + len(extra)
                extra.append(pattern)
            checked[place] = np.maximum(amounts, 0.0)
        return checked, extra

    @staticmethod
    def _checked_method(method: str) -> str:
        """The method in lower case, or a refusal that says what runs it."""
        token = str(method).strip().lower()
        if token in ("ode", "ssa", *_ENGINES):
            return token
        if token in _REFUSED:
            raise UsageError(
                f"method={token!r}: {_REFUSED[token]}.",
                code="usage.not_supported",
                details={"method": token},
                remedies=[use_method("ssa")],
            )
        raise UsageError(
            f"Unknown method {method!r}: BngsimSimulator runs 'ode', 'ssa', 'nf' and 'rm'.",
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
        PySB writes such an amount over those of other species. A network-free
        run has no such list: it starts any species it is given."""
        for given in (self._initials, self._run_initials):
            for pattern in given if isinstance(given, Mapping) else ():
                if self._model.get_species_index(as_complex_pattern(pattern)) is None:
                    raise UsageError(
                        f"initials has an amount for {pattern}, which is not a species of "
                        "the model's reaction network. model.species lists them.",
                        code="usage.invalid_argument",
                        details={"argument": "initials", "value": str(pattern)},
                    )


class _Pool:
    """Workers that no thread is using."""

    def __init__(self, make: Callable[[], Any], *workers: Any) -> None:
        self._make = make
        self._idle: queue.SimpleQueue[Any] = queue.SimpleQueue()
        for worker in workers:
            self._idle.put(worker)

    def fill(self, n: int) -> None:
        """Make workers until there are *n*."""
        while self._idle.qsize() < n:
            self._idle.put(self._make())

    def take(self) -> Any:
        """A worker, for this thread until it calls :meth:`put`."""
        try:
            return self._idle.get_nowait()
        except queue.Empty:
            return self._make()

    def put(self, worker: Any) -> None:
        self._idle.put(worker)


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


class _Export:
    """The model in the XML that NFsim and RuleMonkey read, and the sessions
    that run it."""

    def __init__(
        self,
        bngl: str,
        values: dict[str, float],
        recorded: list[str],
        *,
        hybrid: bool,
        verbose: bool | int,
    ) -> None:
        # Deleted with this object: a session reads its XML at every start.
        folder = tempfile.mkdtemp(prefix="bngsim_pysb_")
        weakref.finalize(self, shutil.rmtree, folder, ignore_errors=True)
        self.path = path = Path(folder) / "model.xml"
        with BngFileInterface(None, verbose=verbose) as bng:
            source = Path(bng.base_directory) / "model.bngl"
            source.write_text(bngl, encoding="utf-8")
            if hybrid:
                # Its own default action on the model it writes is writeXML().
                bng.action("generate_hybrid_model", overwrite=True, execute=True, suffix="hpp")
            else:
                bng.action("writeXML")
            bng.execute(reload_netfile=source.as_posix(), skip_file_actions=True)
            written = Path(f"{bng.base_filename}{'_hpp' if hybrid else ''}.xml")
            path.write_bytes(written.read_bytes())
        self.species_ids = [sid for sid in (xml_seed_species(path) or {}).values() if sid]
        self._pools = {
            method: _Pool(partial(_ParticleWorker, engine, path, values, recorded))
            for method, engine in _ENGINES.items()
        }

    def pool(self, method: str) -> _Pool:
        return self._pools[method]


class _ParticleWorker:
    """A network-free session for one thread."""

    def __init__(
        self,
        engine: type[NfsimSession] | type[RuleMonkeySession],
        path: Path,
        values: dict[str, float],
        recorded: list[str],
    ) -> None:
        self._session = engine(path)
        self._written = values
        self._recorded = recorded

    def run(
        self,
        values: np.ndarray,
        start: dict[str, float],
        times: np.ndarray,
        seed: int,
        options: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """The output times, and the observables and expressions at each."""
        session = self._session
        session.clear_param_overrides()
        # Only where they differ, as in _Worker. The ones BioNetGen added are
        # past the end of the model's own.
        changed = {
            name: float(value)
            for (name, written), value in zip(self._written.items(), values, strict=False)
            if value != written
        }
        if isinstance(session, RuleMonkeySession):
            # At once: a parameter derived from two of them may have no value
            # between the first and the second.
            loaded = {name: session.get_parameter(name) for name in changed}
            session.set_params(past_the_xmls_digits(changed, loaded, self._written))
        else:
            for name, value in changed.items():
                session.set_param(name, value)
        session._core.set_species_amounts(start)
        try:
            session.initialize(seed)
            result = session.simulate(sample_times=times.tolist(), timeout=options.get("timeout"))
        finally:
            # Lets the molecules go, and only then does an engine take the next
            # run's amounts.
            session._core.destroy_session()
            session._initialized = False
        found = dict(zip(result.observable_names, np.asarray(result.observables).T, strict=True))
        found |= zip(result.expression_names, np.asarray(result.expressions).T, strict=True)
        return np.asarray(result.time), np.column_stack([found[name] for name in self._recorded])


def _with_values(bngl: str, names: list[str], values: list[str]) -> str:
    """The text of a model as PySB writes it, with other values of its
    parameters. They are the first lines of its first block, in order."""
    lines = bngl.split("\n")
    block = lines[2 : 2 + len(names)]
    if [line.split()[0] for line in block] != names:
        raise RuntimeError("PySB wrote the model's parameters in a form bngsim does not know.")
    lines[2 : 2 + len(names)] = [
        f"  {name}  {value}" for name, value in zip(names, values, strict=True)
    ]
    return "\n".join(lines)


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
