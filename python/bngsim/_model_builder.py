"""Build a model in Python, one species, parameter and reaction at a time (issue #1706).

Every loader builds its model through the C++ ``ModelBuilder``.
:class:`ModelBuilder` is the same builder for a model written in Python: it
names species by name, gives each species an observable of the same name, and
returns a :class:`bngsim.Model` that runs like a loaded one.

Every public call takes plain data, so the calls a builder took, with their
arguments, are the model's source (issue #2013): :meth:`ModelBuilder.build`
records them as JSON text, as a string load records its text, with its
sha256, and :func:`replay` builds the same model from that text. So
:meth:`bngsim.Result.rerun` and :meth:`bngsim.Result.check` work on a built
model as on a loaded one, a saved Result included. A call that raised after
it had changed the model under construction leaves no source that could
build it again, and the model then has none.
"""

from __future__ import annotations

import json
import numbers
import re
from collections.abc import Iterable, Mapping
from typing import Any

from bngsim._bngsim_core import ModelBuilder as _CoreBuilder
from bngsim._model import Model

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")

#: The record's ``model.format`` of a model a :class:`ModelBuilder` built.
SOURCE_FORMAT = "builder"
#: The version of the source text's layout.
SOURCE_VERSION = 1
#: The calls a source may hold, the public ones that change the model.
_CALLS = (
    "add_parameter",
    "add_species",
    "add_observable",
    "add_function",
    "add_reaction",
    "add_event",
)


class ModelBuilder:
    """Build a reaction network in Python.

    Add parameters, species, reactions, and optionally observables, functions,
    and events, then call :meth:`build` for a :class:`bngsim.Model`. Every
    species gets an observable of the same name, so an expression can name a
    species.

    Examples
    --------
    A + B <-> C:

    >>> import bngsim
    >>> b = bngsim.ModelBuilder()
    >>> b.add_parameter("kf", 0.01)
    >>> b.add_parameter("kr", 0.1)
    >>> b.add_species("A", 100)
    >>> b.add_species("B", 80)
    >>> b.add_species("C", 0)
    >>> b.add_reaction(["A", "B"], ["C"], rate="kf")
    >>> b.add_reaction(["C"], ["A", "B"], rate="kr")
    >>> model = b.build()
    >>> model.species_names
    ['A', 'B', 'C']
    """

    def __init__(self) -> None:
        self._core = _CoreBuilder()
        self._species: dict[str, int] = {}
        self._names: set[str] = set()
        # Names a reaction's rate can name directly: parameters and functions.
        self._rate_names: set[str] = set()
        self._n_hidden = 0
        # Each hidden function's name, and the rate= or law= it was made from.
        self._hidden: dict[str, str] = {}
        self._built = False
        # Each call that changed the model, as [name, args, kwargs] of plain
        # data; None once a call raised partway, which no record replays.
        self._calls: list[list[Any]] | None = []

    def _changing(self, call: list[Any], change: Any) -> None:
        """Run *change*, which changes the model under construction, and keep
        *call* once it has; a change that raises partway leaves the builder
        with no source. A call changes nothing of the builder's before it gets
        here (no name kept, no hidden name drawn), so a call that raises
        before it leaves the names a replay draws as they were."""
        try:
            change()
        except BaseException:
            self._calls = None
            raise
        if self._calls is not None:
            self._calls.append(call)

    def _new_name(self, name: str, what: str) -> None:
        """Refuse *name* where a call may not add it; the call keeps it in
        its change, once the core has taken it."""
        if self._built:
            from bngsim._exceptions import NotSupportedError

            raise NotSupportedError(
                "this ModelBuilder has built its model; start a new one",
            )
        if not isinstance(name, str) or not _NAME.match(name):
            from bngsim._exceptions import InvalidModelError

            raise InvalidModelError(
                f"{what} name {name!r} is not a name: use letters, digits and "
                "underscores, starting with a letter or underscore"
            )
        if name in self._names:
            from bngsim._exceptions import InvalidModelError

            raise InvalidModelError(f"{name!r} is already defined")

    def _index(self, name: str) -> int:
        try:
            return self._species[name]
        except KeyError:
            from bngsim._exceptions import InvalidModelError

            raise InvalidModelError(
                f"no species named {name!r}; add it with add_species"
            ) from None

    def _hidden_name(self, stem: str) -> str:
        while True:
            self._n_hidden += 1
            name = f"_{stem}{self._n_hidden}"
            if name not in self._names:
                self._names.add(name)
                return name

    def _hidden_function(self, expression: str, what: str) -> str:
        name = self._hidden_name("rate")
        self._core.add_function(name, expression)
        self._hidden[name] = f"{what}={expression!r}"
        return name

    def add_parameter(self, name: str, value: float) -> None:
        """Add a parameter with a value."""
        self._new_name(name, "parameter")
        value = float(value)

        def change() -> None:
            self._core.add_parameter(name, value)
            self._names.add(name)
            self._rate_names.add(name)

        self._changing(["add_parameter", [name, value], {}], change)

    def add_species(self, name: str, initial: float = 0.0, *, fixed: bool = False) -> None:
        """Add a species with its initial amount, and an observable of the same name.

        A ``fixed`` species keeps its amount: reactions read it but don't change it.
        """
        self._new_name(name, "species")
        initial, fixed = float(initial), bool(fixed)

        def change() -> None:
            index = self._core.add_species(name, initial, fixed)
            self._names.add(name)
            self._species[name] = index
            self._core.add_observable(name, [(index, 1.0)])

        self._changing(["add_species", [name, initial], {"fixed": fixed}], change)

    def add_observable(self, name: str, species: Iterable[str] | Mapping[str, float]) -> None:
        """Add an observable: a sum of species, or a weighted sum given as a dict."""
        self._new_name(name, "observable")
        given = species if isinstance(species, Mapping) else {s: 1.0 for s in species}
        weights = {str(s): float(w) for s, w in given.items()}
        pairs = [(self._index(s), w) for s, w in weights.items()]

        def change() -> None:
            self._core.add_observable(name, pairs)
            self._names.add(name)

        self._changing(["add_observable", [name, weights], {}], change)

    def add_function(self, name: str, expression: str) -> None:
        """Add a function of parameters, species, observables, other functions and ``time()``."""
        self._new_name(name, "function")
        expression = _text(expression, "add_function takes an expression")

        def change() -> None:
            self._core.add_function(name, expression)
            self._names.add(name)
            self._rate_names.add(name)

        self._changing(["add_function", [name, expression], {}], change)

    def add_reaction(
        self,
        reactants: Iterable[str],
        products: Iterable[str],
        *,
        rate: str | float | None = None,
        law: str | float | None = None,
    ) -> None:
        """Add a reaction. Give either ``rate`` or ``law``.

        ``rate`` is a mass-action rate constant: the reaction's rate is ``rate``
        times the amount of each reactant, so ``A + A`` at ``rate="k"`` runs at
        ``k*A*A`` (``k*A*(A - 1)`` in a stochastic run, as stochastic mass
        action counts pairs). It can be a number, name a parameter, function,
        observable or species, or be an expression.

        ``law`` is the whole rate, as an expression, not multiplied by the
        reactants: ``law="Vmax*S/(Km + S)"``. A stochastic run uses it as
        written, so a law that stays above zero when too few reactants remain
        can fire anyway and drive a count below zero. Use ``rate`` for mass
        action.

        A species listed twice is a reactant or product twice. An empty list is
        nothing: ``add_reaction([], ["A"], rate="k")`` makes A at rate ``k``.
        """
        if (rate is None) == (law is None):
            from bngsim._exceptions import UsageError

            if rate is None:  # neither given
                raise UsageError(
                    "give add_reaction either rate= or law=, not both",
                    code="usage.missing_argument",
                    details={"argument": "rate"},
                )
            raise UsageError(
                "give add_reaction either rate= or law=, not both",
                code="usage.conflicting_arguments",
            )
        # A number of any kind (NumPy's too) is a number, kept as a float in
        # the source and given to the core as its repr; anything else is an
        # expression, which must be a string.
        key, value = ("rate", rate) if law is None else ("law", law)
        given: dict[str, Any]
        if isinstance(value, numbers.Real):
            given, text = {key: float(value)}, repr(float(value))
        else:
            given, text = {key: value}, _text(value, f"{key}= takes a number or an expression")
        if self._built:
            from bngsim._exceptions import NotSupportedError

            raise NotSupportedError(
                "this ModelBuilder has built its model; start a new one",
            )
        reactant_names = _names(reactants, "reactants")
        product_names = _names(products, "products")
        r = [self._index(s) for s in reactant_names]
        p = [self._index(s) for s in product_names]

        def change() -> None:
            if key == "law":
                self._core.add_reaction(
                    r,
                    p,
                    "functional",
                    self._hidden_function(text, "law"),
                    apply_species_factor=False,
                )
                return
            if text in self._rate_names:
                # A parameter or a function: the core reads either by its name.
                self._core.add_reaction(r, p, "elementary", text)
            else:
                self._core.add_reaction(r, p, "functional", self._hidden_function(text, "rate"))

        self._changing(["add_reaction", [reactant_names, product_names], given], change)

    def add_event(
        self,
        trigger: str,
        assignments: Mapping[str, str | float],
        *,
        delay: float = 0.0,
        name: str | None = None,
    ) -> None:
        """Add an event: when ``trigger`` becomes true, set species to new values.

        ``trigger`` is a condition such as ``"time() >= 5"``. Each assignment
        sets a species to an expression, which can read the species' own value:
        ``{"A": "A + 100"}`` adds 100 to A.
        """
        if self._built:
            from bngsim._exceptions import NotSupportedError

            raise NotSupportedError(
                "this ModelBuilder has built its model; start a new one",
            )
        if name is not None:
            self._new_name(name, "event")
        trigger = _text(trigger, "add_event takes a trigger, an expression")
        values = {str(s): str(v) for s, v in assignments.items()}
        pairs = [(self._index(s), v) for s, v in values.items()]
        delay = float(delay)

        def change() -> None:
            # A hidden name is drawn here, once every argument is read.
            event = name if name is not None else self._hidden_name("event")
            self._core.add_event(event, trigger, pairs, delay=delay)
            if name is not None:
                self._names.add(name)

        self._changing(["add_event", [trigger, values], {"delay": delay, "name": name}], change)

    def build(self) -> Model:
        """The model. A builder builds one model."""
        if self._built:
            from bngsim._exceptions import NotSupportedError

            raise NotSupportedError(
                "this ModelBuilder has built its model; start a new one",
            )
        self._built = True
        try:
            core = self._core.build()
        except RuntimeError as exc:
            message = str(exc)
            for name, source in self._hidden.items():
                if f"'{name}'" in message:
                    from bngsim._exceptions import InvalidModelError

                    if "draws a random number" in message:
                        # A draw in a rate law (issue #2351): the engine's
                        # refusal, about the rate it was written in.
                        raise InvalidModelError(
                            f"a reaction's {source}: {message.split(' — ', 1)[-1]}"
                        ) from None
                    symbol = re.search(r"Undefined symbol: '([^']+)'", message)
                    what = f"{symbol.group(1)!r}, which is" if symbol else "something"
                    raise InvalidModelError(
                        f"a reaction's {source} names {what} not defined: add it as a "
                        "parameter, species, observable or function"
                    ) from None
            raise
        model = Model(_core=core)
        if self._calls is not None:
            from bngsim._model import _record_source

            try:
                text = source_text(self._calls)
            except (TypeError, ValueError):
                # An argument the core took that JSON cannot hold: the model
                # stands, with no source to build it again from.
                return model
            _record_source(model, SOURCE_FORMAT, text=text)
        return model


def source_text(calls: list[list[Any]]) -> str:
    """The source text of a builder that took *calls*: JSON, each dict in the
    order it was given (an event's assignments, an observable's species), so
    the calls made again build the model with its parts in their order, and
    the same calls give the same text and sha256."""
    return json.dumps(
        {"format": SOURCE_FORMAT, "version": SOURCE_VERSION, "calls": calls},
        separators=(",", ":"),
    )


def replay(text: str | bytes) -> Model:
    """The model a builder's source *text* (:func:`source_text`) builds: each
    call made again, in order, on a new :class:`ModelBuilder`."""
    from bngsim._exceptions import UsageError

    try:
        doc = json.loads(text)
        ok = (
            doc.get("format") == SOURCE_FORMAT
            and doc.get("version") == SOURCE_VERSION
            and isinstance(doc.get("calls"), list)
        )
    except (ValueError, AttributeError, RecursionError):
        ok = False
    if not ok:
        raise UsageError(
            "This is not the source of a model a ModelBuilder built, in a layout this "
            "bngsim reads.",
            code="rerun.unsupported",
            details={"reason": "builder_source"},
            remedies=[],
        )
    b = ModelBuilder()
    for entry in doc["calls"]:
        try:
            name, args, kwargs = entry
            known = isinstance(name, str) and name in _CALLS
            known = known and isinstance(args, list) and isinstance(kwargs, dict)
        except (TypeError, ValueError):
            name, known = entry, False
        if not known:
            raise UsageError(
                f"A ModelBuilder source names a call {name!r} that is not one of its own.",
                code="rerun.unsupported",
                details={"reason": "builder_source", "call": repr(name)},
                remedies=[],
            )
        try:
            getattr(b, name)(*args, **kwargs)
        except Exception as e:
            raise _unreplayable(name, e) from e
    try:
        return b.build()
    except Exception as e:
        raise _unreplayable("build", e) from e


def _unreplayable(call: str, e: Exception) -> Exception:
    """The refusal of a source whose *call* (or the build) raised *e* when
    made again. A source this bngsim wrote replays whole, so one that does not
    was written otherwise (by hand, or in another layout), or meets a defect
    here; either way no model it describes can be promised to be the run's,
    and the error is named."""
    from bngsim._exceptions import UsageError

    return UsageError(
        f"A ModelBuilder source's {call} call could not be made again ({type(e).__name__}: {e}).",
        code="rerun.unsupported",
        details={"reason": "builder_source", "call": call},
        remedies=[],
    )


def _text(value: Any, takes: str) -> str:
    """*value*, an expression, as a call takes it: a string. *takes* says
    what the call takes ("add_function takes an expression"). Checked before
    the call changes anything, so a value of another type costs the builder
    nothing, not its source."""
    if not isinstance(value, str):
        from bngsim._exceptions import ArgumentTypeError

        raise ArgumentTypeError(
            f'{takes} given as a string such as "2*k", not a value of type {type(value).__name__}'
        )
    return value


def _names(species: Iterable[str], what: str) -> list[str]:
    if isinstance(species, str):
        from bngsim._exceptions import ArgumentTypeError

        raise ArgumentTypeError(
            f"{what} is a list of species names, such as ['A', 'B'], not a string"
        )
    return list(species)
