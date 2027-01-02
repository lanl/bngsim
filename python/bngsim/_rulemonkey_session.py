"""bngsim.RuleMonkeySession — Stateful session API for RuleMonkey simulation."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NoReturn

from bngsim import _notices
from bngsim._error_codes import pass_argument, use_method
from bngsim._exceptions import (
    BngsimError,
    ModelError,
    ParameterError,
    RuleMonkeyWarning,
    SimulationError,
    SimulationTimeout,
    UsageError,
)
from bngsim._extension_handle import raise_cannot_pickle, raise_cannot_shallow_copy
from bngsim._result import Result
from bngsim._rounding import round_half_up, warn_rounded_seeds
from bngsim._sample_times import (
    drop_added_rows,
    normalize_sample_times,
    sample_grid,
    segment_text,
)

logger = logging.getLogger("bngsim")


def _molecule_type(species: str) -> str:
    """The molecule type of a one-molecule species pattern, ``$`` and spaces
    dropped: ``"C"`` for ``"$C(s~0)"``. Empty if it names none."""
    match = re.match(r"\s*\$?\s*([A-Za-z_]\w*)", species)
    return match.group(1) if match else ""


def warn_rulemonkey_diagnostics(core: Any, stacklevel: int = 1) -> None:
    """Emit a :class:`bngsim.RuleMonkeyWarning` for each warning-level
    diagnostic RuleMonkey reported loading *core*'s XML (issue #1022).

    *stacklevel* counts from the caller of this function, as for
    :func:`warnings.warn`: 1 points at that caller, 2 at its caller.
    """
    for message in core.unsupported_warnings():
        _notices.warn(
            f"RuleMonkey: {message}",
            RuleMonkeyWarning,
            code="rulemonkey.unsupported",
            stacklevel=stacklevel + 1,
        )


def refuse_unblocked_same_complex_binding(block_same_complex_binding: bool) -> None:
    """Raise :class:`UsageError` where ``block_same_complex_binding`` is
    ``False`` on a RuleMonkey run. RuleMonkey 3.17.0 removed the mode and always
    runs as ``True`` does. NFsim's option of the same name is not affected."""
    if block_same_complex_binding:
        return
    raise UsageError(
        'block_same_complex_binding=False is not available with method="rm" or '
        "RuleMonkeySession: RuleMonkey 3.17.0 removed the mode. RuleMonkey always applies "
        "BNGL's +, so the reactants of a rule come from different complexes, and its "
        "products end in different complexes. Leave the option at its default, True, or use "
        'method="nf" or NfsimSession, which keep it.',
        code="usage.method_unsupported",
        details={"argument": "block_same_complex_binding", "value": False},
        remedies=[pass_argument("block_same_complex_binding", True), use_method("nf")],
    )


#: The warning RuleMonkey gives for a function that reads one observable both
#: through its tag and bare, as in ``k*(Aon + Aon(x))``
#: (third_party/rulemonkey/cpp/rulemonkey/simulator.cpp). RuleMonkey reads both
#: at the tagged molecule, so the bare read is not the system-wide count the
#: network reads: the rule of tests/data/nfsim/mixed_scope_observable never
#: fired (Aon 500.0 at t = 1, where the network gives 1037.2).
_RULEMONKEY_MIXED_SCOPE = "is referenced both applied to the function's tag and bare"


def refuse_rulemonkey_mixed_scope(core: Any) -> None:
    """Raise :class:`ModelError` if RuleMonkey, loading *core*'s XML, reported a
    function that reads one observable both through its tag and bare. It runs
    such a function wrong, with only a warning."""
    found = [
        m.removeprefix("Function/Expression: ")
        for m in core.unsupported_warnings()
        if _RULEMONKEY_MIXED_SCOPE in m
    ]
    if not found:
        return
    raise ModelError(
        "RuleMonkey (method='rm' / 'nf_exact') cannot run a function that reads one "
        "observable both through its tag and bare: "
        + " ".join(found)
        + " Simulate the network BNG2.pl generates with method='ode' or method='ssa'."
    )


#: The start of the message the core raises when RuleMonkey refuses a model at
#: load (src/rulemonkey_simulator.cpp, reject_unsupported_errors).
_RULEMONKEY_REFUSAL = "RuleMonkey cannot honor this BNG XML"

#: The starts of the messages RuleMonkey's XML reader raises for a file it
#: will not read (third_party/rulemonkey/cpp/rulemonkey/simulator.cpp): a
#: construct it does not run, such as a component with two bonds
#: (``A(b!1!2)``), or XML that is malformed.
_RULEMONKEY_XML_ERRORS = ("XML: ", "XML parse error: ")

#: RuleMonkey's refusal, at load, of a ``<Parameter value=>`` it cannot
#: evaluate (an undefined symbol, a syntax error), one that depends on itself
#: (``a = b; b = a``), one that reads ``time()`` in its ``value=`` or
#: ``expr=``, or one that evaluates to NaN
#: (third_party/rulemonkey/cpp/rulemonkey/simulator.cpp). RuleMonkey 3.14.2
#: and earlier loaded the first two as 0, and 3.14.3 and earlier read
#: ``time()`` as 0; BNG2.pl refuses all three, so only hand-written XML
#: reaches them. BNG2.pl writes the last, for ``k^0.5`` at ``k = -1``, as
#: ``value="NaN"``.
_RULEMONKEY_PARAMETER_ERROR = re.compile(
    r"parameter '[^']+'(?: expr)? \(.*\) "
    r"(?:cannot be evaluated: |depends on itself: |reads time\(\), but |evaluates to NaN\Z)",
    re.DOTALL,
)


#: RuleMonkey's refusal, at load, of a function it cannot work out
#: (third_party/rulemonkey/cpp/rulemonkey/simulator.cpp): one with a number such
#: as ``1D3``, which BNG2.pl takes, or with more than one ``tfun()``, since
#: BNG2.pl writes only the first one's table into the XML.
_RULEMONKEY_FUNCTION_ERROR = re.compile(
    r"function '[^']*' (?:\(.*\) cannot be evaluated: |has \d+ tfun\(\) calls in one expression)",
    re.DOTALL,
)


def load_rulemonkey(core_cls: Any, xml_path: str) -> Any:
    """``core_cls(xml_path)``, with RuleMonkey's refusal of a model it cannot
    run, such as a ``MatchOnce`` reactant a complex may hold twice, a
    component with two bonds or a parameter or function it cannot evaluate,
    raised as the :class:`ModelError` bngsim's own refusals are: a
    traceback-free error with code ``model.error`` from the command line. Any
    other failure is raised as it was."""
    try:
        return core_cls(xml_path)
    except RuntimeError as e:
        if isinstance(e, BngsimError):
            raise
        message = str(e)
        if message.startswith(_RULEMONKEY_REFUSAL):
            raise ModelError(message) from e
        if message.startswith(_RULEMONKEY_XML_ERRORS):
            raise ModelError(
                f"RuleMonkey cannot read this BNG XML: {message.removeprefix('XML: ')}"
            ) from e
        if _RULEMONKEY_PARAMETER_ERROR.match(message) or _RULEMONKEY_FUNCTION_ERROR.match(message):
            raise ModelError(f"RuleMonkey cannot read this BNG XML: {message}") from e
        raise


def _require_whole_state(path: str | Path) -> None:
    """Raise ``RuntimeError`` unless the RuleMonkey state file at *path* ends
    with the ``END`` line RuleMonkey writes last (``Engine::write_state``).
    RuleMonkey checks its stream before the last buffer is flushed, so a file
    cut short by a full disk comes out with no error (issue #2193). RuleMonkey
    refuses to load one, but only once it has replaced the live session, which
    this check keeps."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 64))
        # A bounded read: a device such as /dev/full never ends.
        tail = f.read(64).rstrip()
    # RuleMonkey reads the marker as a word, so any white space may follow it.
    if not (tail.endswith(b"END") and tail[-4:-3].isspace()):
        raise RuntimeError(f"the state file {path} is incomplete: it does not end with END")


def _on_session_clock(t: float, session_t: float) -> bool:
    """Whether a segment starting at *t* starts on the session clock: the
    tolerance upstream's session ``simulate()`` allows (``on_session_clock`` in
    ``src/rulemonkey_simulator.cpp``)."""
    return abs(t - session_t) <= 1e-9 * max(1.0, abs(session_t))


class RuleMonkeySession:
    """Stateful RuleMonkey simulation session with per-step control.

    RuleMonkey reads BNG XML and implements the ``nf_exact`` network-free
    backend. Use this class for multi-action workflows that need to initialize,
    simulate, change parameters or add molecules, and simulate again.

    The session clock is the model's clock: a rate law that reads ``time()``,
    or a table function indexed by time, reads absolute model time, as
    ``method="ode"`` and ``method="ssa"`` do (issue #1022). See
    :meth:`initialize` for where it starts and :meth:`simulate` for a segment
    that starts elsewhere.

    Events are placed on time elapsed since the session's start wherever the
    model allows, which keeps their waiting times from rounding away at a large
    start (issue #1063): RuleMonkey reads a copy of the XML whose clock is
    ``time()`` plus the start, as ``Simulator.run`` does, and every time this
    class takes or reports is model time. A model with a table function
    indexed by time runs on model time itself (see
    ``bngsim/_rulemonkey_clock.py``).

    ``block_same_complex_binding`` is ``True`` and can be left out: RuleMonkey
    always applies BNGL's ``+``, by which the reactants it joins come from
    different complexes and the products it joins end in different ones.
    ``False`` raises a :class:`~bngsim.UsageError`: only ``method="nf"`` and
    :class:`~bngsim.NfsimSession` take it.
    """

    __slots__ = (
        "_core",
        "_xml_path",
        "_initialized",
        "_destroyed",
        "_seed",
        "_clock_readers",
        "_start_unset",
        "_held_seeds",
        "_fixed",
        "_fixed_types",
        "_offset",
        "_t0",
        "_eval_symbols",
    )

    def __init__(
        self,
        xml_path: str | Path,
        *,
        molecule_limit: int | None = None,
        block_same_complex_binding: bool = True,
    ) -> None:
        from bngsim._bngsim_core import HAS_RULEMONKEY

        if not HAS_RULEMONKEY:
            raise BngsimError(
                "RuleMonkey support is not present in this bngsim install. "
                "The vendored RuleMonkey backend at third_party/rulemonkey/ "
                "is built by default; this install was either configured "
                "with -DBNGSIM_BUILD_RULEMONKEY=OFF or installed from a "
                "wheel that excludes RuleMonkey.",
                code="env.feature_not_built",
            )

        refuse_unblocked_same_complex_binding(block_same_complex_binding)

        from bngsim._bngsim_core import RuleMonkeySimulator

        self._xml_path = str(xml_path)
        self._initialized = False
        self._destroyed = False

        from bngsim._network_free_checks import (
            fixed_species,
            int_argument,
            refuse_context_tags,
            refuse_lost_tables,
            refuse_rulemonkey_compartments,
            refuse_rulemonkey_filtered_rates,
            rulemonkey_clock,
        )

        refuse_rulemonkey_compartments(self._xml_path)
        refuse_rulemonkey_filtered_rates(self._xml_path)
        refuse_context_tags(self._xml_path, "rulemonkey")
        refuse_lost_tables(self._xml_path, "rulemonkey")
        # The functions that read the clock, for which a segment's labels must
        # be the session clock (see simulate). Where the model reads it through
        # its functions alone, the core reads it as time() + __bngsim_t0, set
        # to the session's start, and runs on elapsed time (issue #1063).
        self._clock_readers, tables = rulemonkey_clock(self._xml_path)
        self._offset = bool(self._clock_readers) and not tables
        self._t0 = 0.0
        self._eval_symbols: set[str] | None = None  # read on the first evaluate()
        if self._offset:
            from bngsim._rulemonkey_clock import offset_clock_xml

            with offset_clock_xml(self._xml_path) as rm_xml:
                self._core = load_rulemonkey(RuleMonkeySimulator, rm_xml)
        else:
            self._core = load_rulemonkey(RuleMonkeySimulator, self._xml_path)
        refuse_rulemonkey_mixed_scope(self._core)
        warn_rulemonkey_diagnostics(self._core, stacklevel=2)
        if molecule_limit is not None:
            self._core.set_molecule_limit(int_argument("molecule_limit", molecule_limit))
        self._core.set_reads_clock(bool(self._clock_readers) and not self._offset)

        self._seed: int | None = None
        # Whether the session's start is still the first segment's to set (see
        # initialize).
        self._start_unset = False
        # The seed amounts a change on the live session pinned where it moved
        # them, by <Species id=>, as the session was seeded (see _carry_across).
        self._held_seeds: dict[str, float] = {}
        # The fixed ($) seed species, by <Species id=>, each as a pattern the
        # core counts (see _hold_fixed_species).
        self._fixed = fixed_species(self._xml_path)
        # Their molecule types: an edit of no other type moves none (see
        # _edits_a_fixed_type).
        self._fixed_types = {_molecule_type(name) for name in self._fixed.values()}

        logger.debug("RuleMonkeySession created: %s", self._xml_path)

    def __enter__(self) -> RuleMonkeySession:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.destroy()

    def set_molecule_limit(self, limit: int) -> None:
        """Set the global molecule limit before initialization."""
        from bngsim._network_free_checks import int_argument

        self._require_alive()
        self._core.set_molecule_limit(int_argument("limit", limit))

    def set_param(self, name: str, value: float) -> None:
        """Set a parameter value, before or after :meth:`initialize`.

        The value reaches every parameter whose BNG XML ``expr=`` reads *name*,
        and the rate constants and functions that read them. Before
        :meth:`initialize` it also reaches a seed species whose amount reads it,
        when the session starts. Each such parameter is worked out as BNG2.pl
        does: from full values, where the XML has eight digits (1/3, not
        0.33333333), and with a zero written ``0.0`` counted as true. Setting
        *name* to the number it was loaded with changes nothing, except for such
        a zero: set to 0 it counts as false, as after BNG2.pl's
        ``setParameter``, until :meth:`clear_param_overrides`.

        After :meth:`initialize` the live pool is kept, and the new value holds
        from :attr:`current_time` on, as for
        :meth:`bngsim.NfsimSession.set_param`. RuleMonkey takes a parameter
        only while no session is live, so the session saves its state, closes,
        takes the value, and loads the state back (issue #1482), as RuleMonkey's
        own carry-over scans do. The pool, the clock, the event count and the
        random stream go across unchanged, and :attr:`seed` still reads the
        seed :meth:`initialize` used. So do the seed amounts, until the next
        :meth:`initialize` (issue #2193): a fixed (``$``) species stays held at
        the count it has, as on NFsim and in BNG2.pl's network
        SSA, also through a :meth:`save_state` and :meth:`load_state` on this
        session, and a start that :meth:`initialize` left unset moves the seed
        state it made.

        To move several parameters to a new point, use :meth:`set_params`.
        One at a time, the way there can pass through a NaN that the point
        itself does not have, and that is refused.

        Raises
        ------
        ParameterError
            If the model has no parameter *name*, if *value* is NaN, or if it
            makes a parameter evaluate to NaN or reaches one RuleMonkey cannot
            evaluate, or one whose ``value=`` was edited by hand and is not
            what its ``expr=`` gives. The parameters are left as they were, and
            a live session as it was.
        SimulationError
            If the live session's state cannot be saved, which leaves the
            session as it was, or loaded back, which leaves it uninitialized
            with the value set: :meth:`initialize` starts it again.
        """
        self._require_alive()

        def set_value() -> None:
            try:
                self._core.set_param(name, float(value))
            except (RuntimeError, ValueError) as e:
                raise ParameterError(f"Failed to set RuleMonkey parameter '{name}': {e}") from e

        if self._initialized:
            self._carry_across(set_value)
        else:
            set_value()

    def set_params(self, values: Mapping[str, float]) -> None:
        """Set several parameter values as one change, before or after
        :meth:`initialize`.

        Each value reaches what it would reach from :meth:`set_param`. The
        difference is when RuleMonkey checks the parameters derived from them:
        once, on the result. RuleMonkey refuses a parameter that evaluates to
        NaN, so one :meth:`set_param` at a time can be refused on the way to a
        valid point. With ``d = sqrt(b - a)`` at a = 1, b = 2, ``set_param("a",
        5)`` is refused while b is still 2, and ``set_params({"a": 5, "b":
        10})`` sets d to sqrt(5). For some points no order works: with ``e =
        sqrt(a*b)``, a move from (1, 1) to (-1, -1) passes a NaN whichever
        parameter goes first (issue #1788).

        On a live session the change is carried across as for
        :meth:`set_param`, once for all the values.

        Raises
        ------
        ParameterError
            If the model has no parameter by one of the names, if a value is
            NaN, or if the values together make a parameter evaluate to NaN or
            reach one RuleMonkey cannot evaluate, or cannot work out (see
            :meth:`set_param`). A parameter set in the same call is what it is
            set to, and is not refused, though one worked out from it can be.
            None is set, and a live session is left as it was.
        SimulationError
            As for :meth:`set_param`.
        """
        self._require_alive()
        overrides = {str(name): float(value) for name, value in values.items()}

        def set_values() -> None:
            try:
                self._core.set_params(overrides)
            except (RuntimeError, ValueError) as e:
                raise ParameterError(f"Failed to set RuleMonkey parameters: {e}") from e

        if self._initialized:
            self._carry_across(set_values)
        else:
            set_values()

    def clear_param_overrides(self) -> None:
        """Clear all parameter overrides set via ``set_param``.

        On a live session, parameters go back to their XML values from
        :attr:`current_time` on, and the pool and the seed amounts are kept, as
        for :meth:`set_param`.
        """
        self._require_alive()
        if not self._initialized:
            self._core.clear_param_overrides()
            return

        def clear() -> None:
            self._core.clear_param_overrides()
            if self._offset:
                from bngsim._rulemonkey_clock import OFFSET_PARAM

                # Not the caller's: the start the session's elapsed clock counts from.
                self._core.set_param(OFFSET_PARAM, self._t0)

        self._carry_across(clear)

    def initialize(self, seed: int | None = None, t_start: float | None = None) -> None:
        """Initialize the RuleMonkey session.

        Parameters
        ----------
        seed : int, optional
            RNG seed. ``None`` (default) draws a fresh seed; pass an
            integer from 0 to 2**64 - 1 for reproducibility (a seed outside
            that range raises ``ValueError``). The actual seed used is
            exposed via the :attr:`seed` property and stamped onto every
            ``Result`` returned by :meth:`simulate`.
        t_start : float, optional
            For a model that reads the clock (``time()``, or a table function
            indexed by time), where the seed state sits on the model's clock:
            :attr:`current_time` reads it, and a rate law that reads ``time()``
            starts from its value there. ``None`` (default) starts the clock at
            0, and lets the first :meth:`simulate` move the seed state to its
            own start if nothing has moved the session first (:meth:`step_to`,
            or a change to its molecules), so that ``initialize(seed)`` then
            ``simulate(5, 7, ...)`` runs the model from its initial state at
            t = 5, as ``Simulator.run(t_span=(5, 7))`` does (issue #1022). A
            model that reads no clock cannot tell, and its session always
            starts at 0, which keeps event times small; a segment from
            ``t_start`` is labelled with its own times.
        """
        from bngsim._seed import _resolve_seed

        self._require_alive()
        used_seed = _resolve_seed(seed)
        t0 = 0.0 if t_start is None else float(t_start)
        if not math.isfinite(t0):
            raise UsageError(f"t_start must be finite, got {t_start!r}")
        try:
            self._seed_afresh()
            self._start_core(used_seed, t0)
        except RuntimeError as e:
            raise SimulationError(f"RuleMonkey initialization failed: {e}") from e
        self._initialized = True
        self._seed = used_seed
        self._start_unset = t_start is None
        warn_rounded_seeds(self._core, "RuleMonkey")
        logger.info("RuleMonkeySession initialized (seed=%d, t_start=%g)", used_seed, t0)

    def destroy(self) -> None:
        """Destroy the session and release C++ resources."""
        if self._destroyed:
            return
        with contextlib.suppress(Exception):
            self._core.destroy_session()
        self._destroyed = True
        self._initialized = False
        logger.debug("RuleMonkeySession destroyed")

    def simulate(
        self,
        t_start: float | None = None,
        t_end: float | None = None,
        n_points: int | None = None,
        *,
        timeout: float | None = None,
        sample_times: list[float] | None = None,
    ) -> Result:
        """Run a simulation segment and return a Result.

        A segment that starts at :attr:`current_time` runs on the session
        clock, the model's. One that starts elsewhere continues from
        :attr:`current_time` by the same span and is labelled with the times
        asked for, which a model that does not read the clock cannot tell
        apart. For a model that reads the clock (``time()``, or a table
        function indexed by time) the labels would not be the times it read,
        so such a segment raises :class:`bngsim.SimulationError`, unless
        :meth:`initialize` left the start unset and nothing has moved the
        session since: the seed state then moves to the segment's start.

        The result's ``solver_stats["n_steps"]`` counts the events since
        :meth:`initialize`, not this segment's alone, as an
        :class:`bngsim.NfsimSession`'s does.

        Parameters
        ----------
        t_start, t_end, n_points
            Segment endpoints and number of output samples. Required unless
            ``sample_times`` is given.
        sample_times : list[float], optional
            Explicit output instants (GH #184), in place of ``n_points``:
            the returned :attr:`Result.time` array equals these times
            exactly (sorted ascending, treated as absolute), instead of a
            uniform grid. The segment runs from ``t_start`` to ``t_end``
            where they are given, and each sample time must lie between
            them (issue #2012): ``simulate(0, 10, sample_times=[5, 10])``
            reports at 5 and at 10 of a segment from 0. An end left out is
            the sample times' own, so without either the segment starts at
            the first sample time and ends at the last. The live session
            advances from its current time by the span of the segment, so
            this works mid-protocol (after a prior segment or
            ``setConcentration``), continuing the same trajectory. Must
            contain at least two finite points.
        timeout : float, optional
            Wall-clock budget in seconds. ``None`` or ``0`` disables the
            budget. Positive values arm a check polled by upstream every
            ~1024 SSA events; on overrun this method raises
            :class:`bngsim.SimulationTimeout` and the session should be
            destroyed (or the context manager exited) before reuse — the
            live RuleMonkey session sits at the last completed event and
            subsequent state is undefined for bngsim purposes.

        Raises
        ------
        SimulationError
            If a rate law evaluates to NaN, an infinity or a negative number
            during the segment. The message names the rule, its rate function,
            the value and the time. RuleMonkey ends the session there, so the
            session is then uninitialized: call :meth:`initialize` to run
            again. :meth:`step_to` does the same.
        """
        self._require_initialized()

        timeout_seconds: float = 0.0
        if timeout is not None:
            timeout_seconds = float(timeout)
            if timeout_seconds < 0.0:
                raise UsageError(f"timeout must be non-negative or None, got {timeout!r}")

        # Resolve the output schedule. Explicit sample_times (GH #184) take
        # n_points' place; the C++ core ignores t_start/t_end/n_points in that
        # branch but still takes them as positional args, so pass the grid's.
        # A t_start or t_end given beside them is the segment (issue #2012),
        # walked as part of the grid and dropped from the result after.
        explicit_times: list[float] = []
        lead = trail = 0
        if sample_times is not None:
            explicit_times, lead, trail = sample_grid(
                normalize_sample_times(sample_times),
                t_start,
                t_end,
                span=segment_text(t_start, t_end),
            )
            t_start = explicit_times[0]
            t_end = explicit_times[-1]
            n_points = len(explicit_times)
        elif t_start is None or t_end is None or n_points is None:
            raise UsageError(
                "t_start, t_end and n_points are required unless sample_times is given.",
                code="usage.missing_argument",
            )

        moved = self._place_segment(float(t_start))
        try:
            try:
                core_result = self._core.simulate(
                    float(t_start), float(t_end), int(n_points), timeout_seconds, explicit_times
                )
            except BaseException:
                if moved:
                    # A segment that fails leaves the start where initialize() left it.
                    self._restore_unset_start()
                raise
        except SimulationTimeout:
            raise
        except RuntimeError as e:
            raise self._call_failed("simulation", e) from e
        drop_added_rows(core_result, len(explicit_times), lead, trail)
        result = Result(core_result)
        result._seed = self._seed
        return result

    def step_to(self, time: float, *, timeout: float | None = None) -> None:
        """Advance the simulation to *time* without recording output.

        Parameters
        ----------
        time : float
            Target time to advance to.
        timeout : float, optional
            Wall-clock budget; see :meth:`simulate` for semantics.
        """
        self._require_initialized()

        timeout_seconds: float = 0.0
        if timeout is not None:
            timeout_seconds = float(timeout)
            if timeout_seconds < 0.0:
                raise UsageError(f"timeout must be non-negative or None, got {timeout!r}")

        self._start_unset = False
        try:
            self._core.step_to(float(time) - self._t0, timeout_seconds)
        except SimulationTimeout:
            raise
        except RuntimeError as e:
            raise self._call_failed("step_to", e) from e

    def get_molecule_count(self, mol_type: str) -> int:
        """Get the current count of a molecule type."""
        self._require_initialized()
        return self._core.get_molecule_count(mol_type)

    def add_molecules(self, mol_type: str, count: int) -> None:
        """Add molecules of a given type in their default unbound state.

        A fractional *count* is rounded to the nearest integer (round-half-up,
        GH #51), matching bngsim SSA and the cold-start seed.

        A fixed (``$``) species is held from then on at the count the edit
        leaves, as the network keeps one at a value ``set_concentration``
        gives it (issue #2327).
        """
        self._require_initialized()
        count = round_half_up(count)
        if count <= 0:
            raise UsageError(f"count must be positive, got {count}")
        try:
            self._core.add_molecules(mol_type, count)
        except RuntimeError as e:
            raise self._call_failed("add_molecules", e) from e
        # After the call: one RuleMonkey refuses leaves an unset start as it was
        # (see _place_segment).
        self._start_unset = False
        if mol_type in self._fixed_types:
            self._hold_fixed_species()

    def get_parameter(self, name: str) -> float:
        """Return a parameter value from the loaded XML plus overrides."""
        self._require_alive()
        return self._core.get_parameter(name)

    def get_observable_names(self) -> list[str]:
        """Return observable names from the loaded XML."""
        self._require_alive()
        return self._core.get_observable_names()

    def get_observable_values(self) -> list[float]:
        """Return current observable values from the live session."""
        self._require_initialized()
        return self._core.get_observable_values()

    # ── Exact-species queries & mutations ────────────────────────

    def get_species_count(self, pattern: str) -> int:
        """Get the current count of an exact BNGL species pattern.

        Peer of :meth:`bngsim.NfsimSession.get_species_count`. *pattern* is
        parsed and canonicalized by RuleMonkey's runtime species-pattern
        parser, so it need not be byte-identical to a label RuleMonkey emits.
        Scope is exact, fully-specified, connected species: every molecule
        lists every component, every stateful component carries a concrete
        ``~state``, and bonds are numeric labels. Wildcards (``!+``, ``!?``)
        or omitted components raise.

        Parameters
        ----------
        pattern : str
            Exact BNGL species pattern.

        Returns
        -------
        int
            Current exact species count.
        """
        self._require_initialized()
        try:
            return self._core.get_species_count(pattern)
        except RuntimeError as e:
            raise SimulationError(f"RuleMonkey get_species_count failed: {e}") from e

    def add_species(self, pattern: str, count: int) -> None:
        """Add exact BNGL species instances to the live RuleMonkey session.

        Parameters
        ----------
        pattern : str
            Exact, fully-specified, connected BNGL species pattern.
        count : int
            Number of instances to add. Must be > 0. A fractional value is
            rounded to the nearest integer (round-half-up, GH #51).

        Notes
        -----
        A fixed (``$``) species is held from then on at the count the edit
        leaves, as the network keeps one at a value ``set_concentration``
        gives it (issue #2327).
        """
        self._require_initialized()
        count = round_half_up(count)
        if count <= 0:
            raise UsageError(f"count must be positive, got {count}")
        try:
            self._core.add_species(pattern, count)
        except RuntimeError as e:
            raise self._call_failed("add_species", e) from e
        # After the call: one RuleMonkey refuses leaves an unset start as it was
        # (see _place_segment).
        self._start_unset = False
        if self._edits_a_fixed_type(pattern):
            self._hold_fixed_species()

    def remove_species(self, pattern: str, count: int) -> None:
        """Remove exact BNGL species instances from the live RuleMonkey session.

        Parameters
        ----------
        pattern : str
            Exact, fully-specified, connected BNGL species pattern.
        count : int
            Number of instances to remove. Must be > 0. A fractional value is
            rounded to the nearest integer (round-half-up, GH #51). Raises if
            fewer than *count* copies are live.

        Notes
        -----
        A fixed (``$``) species is held from then on at the count the edit
        leaves, as the network keeps one at a value ``set_concentration``
        gives it (issue #2327).
        """
        self._require_initialized()
        count = round_half_up(count)
        if count <= 0:
            raise UsageError(f"count must be positive, got {count}")
        try:
            self._core.remove_species(pattern, count)
        except RuntimeError as e:
            raise self._call_failed("remove_species", e) from e
        # After the call: one RuleMonkey refuses leaves an unset start as it was
        # (see _place_segment).
        self._start_unset = False
        if self._edits_a_fixed_type(pattern):
            self._hold_fixed_species()

    def set_species_count(self, pattern: str, count: int) -> None:
        """Set the live count for an exact BNGL species pattern.

        Drives the live count of *pattern* to exactly *count*, adding or
        removing the difference. A fractional *count* is rounded to the nearest
        integer (round-half-up, GH #51). Mirrors
        :meth:`bngsim.NfsimSession.set_species_count`; PyBioNetGen's
        ``_apply_nfsim_concentration_changes`` probes this method via
        ``getattr`` to propagate ``setConcentration`` to ``rm`` runs.

        A fixed (``$``) species is held from then on at the count the edit
        leaves, as the network keeps one at a value ``set_concentration``
        gives it (issue #2327).
        """
        self._require_initialized()
        count = round_half_up(count)
        if count < 0:
            raise UsageError(f"count must be nonnegative, got {count}")
        try:
            self._core.set_species_count(pattern, count)
        except RuntimeError as e:
            raise self._call_failed("set_species_count", e) from e
        # After the call: one RuleMonkey refuses leaves an unset start as it was
        # (see _place_segment).
        self._start_unset = False
        if self._edits_a_fixed_type(pattern):
            self._hold_fixed_species()

    def evaluate(self, expr: str, overrides: dict[str, float] | None = None) -> float:
        """Evaluate a BNG expression against the live session's current state.

        Resolvable symbols: every declared parameter, the clock ``t`` /
        ``time()``, every observable, and every global function — all
        settled against the current pool, exactly as a rate law would see
        them between events. *overrides* supplies extra ``name → value``
        bindings layered on top for a single evaluation; an override name
        shadows a model symbol on a clash. BNG2.pl's ``**``, ``!``, ``~`` and
        ``~=`` have its meaning, so ``-x**2`` is ``(-x)**2``.

        Note
        ----
        Unlike :meth:`bngsim.NfsimSession.evaluate` (which only requires a
        live simulator), the RuleMonkey engine resolves expressions against
        the active session's pool, so this method requires an **initialized**
        session — call :meth:`initialize` first.

        Parameters
        ----------
        expr : str
            Expression string.
        overrides : dict[str, float], optional
            Extra ``name → value`` bindings for this evaluation only.

        Returns
        -------
        float
            Numeric value of the expression.

        Raises
        ------
        ParameterError
            If the expression fails to compile or reference an unknown symbol.
        """
        self._require_initialized()
        if self._offset:
            from bngsim._network_free_checks import rulemonkey_clock_ref
            from bngsim._rulemonkey_clock import OFFSET_PARAM, evaluate_symbols

            # The engine's clock is elapsed time: read the model's where the
            # expression reads the clock, as the model's own functions do.
            if self._eval_symbols is None:
                self._eval_symbols = evaluate_symbols(self._xml_path)
            clock = rulemonkey_clock_ref(self._eval_symbols | set(overrides or ()))
            expr = clock.sub(f"(time()+{OFFSET_PARAM})", expr)
        try:
            return self._core.evaluate_expression(expr, overrides or {})
        except (RuntimeError, ValueError) as e:
            raise ParameterError(f"Failed to evaluate expression '{expr}': {e}") from e

    # ── State persistence ────────────────────────────────────────

    def save_species(self, path: str | Path) -> None:
        """Write the live session's molecular species to a BNG ``.species`` file.

        Exact peer of :meth:`bngsim.NfsimSession.save_species`. Enumerates
        the live complex pool, deduplicates by graph isomorphism, and writes
        a BNG-format ``.species`` file (``#`` comment header followed by one
        ``<pattern>  <count>`` line per species) readable by BNG2.pl's
        ``readNFspecies``. This is the artifact PyBioNetGen's ``simulate_nf``
        hook reads to thread ``get_final_state`` continuation across
        ``saveConcentrations`` / ``resetConcentrations`` segments — binding
        it makes multi-segment ``method=>"rm"`` runs reproduce the subprocess
        trajectory with no PyBioNetGen change.

        Parameters
        ----------
        path : str or Path
            Output file path. Overwritten if it exists.

        Raises
        ------
        SimulationError
            If the session is not initialized or the file cannot be written.
        """
        self._require_initialized()
        try:
            self._core.save_species(str(path))
        except RuntimeError as e:
            raise SimulationError(f"RuleMonkey save_species failed: {e}") from e

    def save_state(self, path: str | Path) -> None:
        """Save the active session state to a binary snapshot file.

        Serializes the full molecular pool plus the RNG state, keyed by a
        fingerprint of the molecule-type schema. A later :meth:`load_state`
        (on a session built from the same XML) resumes the trajectory
        exactly. This is RuleMonkey's in-process state-continuation path;
        NFsim has no equivalent (here RuleMonkey is ahead).

        For threading state into a BNG2.pl-driven host like PyBioNetGen,
        prefer :meth:`save_species` — that goes through BNG's text
        ``.species`` + ``readNFspecies`` mechanism, which is what the
        backend hook actually calls.

        Caveats
        -------
        - The schema fingerprint covers **molecule-type schema only**
          (molecule types, components, allowed states) — not ReactionRule or
          Observable patterns. Loading into a simulator built from a
          different XML that keeps the molecule schema but changes rules /
          observables succeeds silently and continues with the *new* rules.
        - The RNG state is serialized via the C++ stdlib's ``mt19937_64``
          stream operator, which is **not** specified to be byte-identical
          across stdlib implementations. Save/load is reliable only between
          binaries built against the same toolchain.

        Parameters
        ----------
        path : str or Path
            Output snapshot path. Overwritten if it exists.

        Raises
        ------
        SimulationError
            If the session is not initialized or the file cannot be written.
        """
        self._require_initialized()
        try:
            self._core.save_state(str(path))
            _require_whole_state(path)
            if self._offset:
                from bngsim._rulemonkey_clock import state_to_model_time

                # The snapshot holds the model's time, as one on model time does.
                state_to_model_time(path, self._t0)
        except (RuntimeError, OSError, ValueError) as e:
            raise SimulationError(f"RuleMonkey save_state failed: {e}") from e

    def load_state(self, path: str | Path) -> None:
        """Load session state from a snapshot written by :meth:`save_state`.

        Creates a new live session from the snapshot, replacing any existing
        one. The snapshot's schema fingerprint must match this session's XML
        (see :meth:`save_state` caveats). On success the session is
        initialized and :attr:`current_time` reflects the snapshot's logical
        time — feed it to ``simulate(t_start, ...)`` to resume sampling.

        The RNG seed is **not** recoverable from a snapshot, so
        :attr:`seed` reads back ``None`` after :meth:`load_state` even though
        the underlying RNG stream is restored.

        Parameters
        ----------
        path : str or Path
            Snapshot path written by :meth:`save_state`.

        Raises
        ------
        SimulationError
            If the snapshot cannot be read or its schema fingerprint does not
            match this session's model. A snapshot that does not end where
            RuleMonkey ends one, such as one cut short by a full disk, is
            refused before a live session is touched; any other failure leaves
            the session uninitialized (issue #2193).

        Notes
        -----
        A fixed (``$``) species is held from then on at the count the snapshot
        holds, as after an edit (issue #2327). RuleMonkey holds one at its seed
        amount, which it reads again here, so the session pins the amount of
        each whose count differs.
        """
        self._require_alive()
        try:
            _require_whole_state(path)
        except (RuntimeError, OSError) as e:
            raise SimulationError(f"RuleMonkey load_state failed: {e}") from e
        read_from = str(path)
        try:
            if self._offset:
                from bngsim._rulemonkey_clock import OFFSET_PARAM, state_at_elapsed_zero

                # The session restarts its elapsed clock at the snapshot's time.
                with state_at_elapsed_zero(path) as (at_zero, t0):
                    read_from = at_zero
                    self._core.destroy_session()  # no set_param while a session lives
                    self._core.set_param(OFFSET_PARAM, t0)
                    self._core.load_state(at_zero)
                self._t0 = t0
            else:
                self._core.load_state(str(path))
        except Exception as e:
            # RuleMonkey replaces the live session before it reads the file, so
            # a file it refuses leaves none.
            self._core.destroy_session()
            self._initialized = False
            # Its error names the file it read: a copy of the caller's, removed
            # by now, where the session runs on elapsed time.
            message = str(e).replace(read_from, str(path))
            raise SimulationError(f"RuleMonkey load_state failed: {message}") from e
        self._initialized = True
        self._seed = None
        self._start_unset = False
        self._hold_fixed_species()
        logger.debug("RuleMonkeySession state loaded from %s", path)

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def seed(self) -> int | None:
        """The integer RNG seed used by ``initialize()``, or ``None`` if
        the session has not been initialized yet."""
        return self._seed

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def current_time(self) -> float:
        self._require_initialized()
        return self._t0 + self._core.current_time()

    def _start_core(self, seed: int, t_start: float) -> None:
        """Start the core's session with the seed state at *t_start* on the
        model's clock: on elapsed time from 0 with ``__bngsim_t0`` at *t_start*
        where the model is offset, at *t_start* itself where it reads the clock
        otherwise, and at 0 where it reads none."""
        if self._offset:
            from bngsim._rulemonkey_clock import OFFSET_PARAM

            self._core.destroy_session()  # no set_param while a session lives
            self._core.set_param(OFFSET_PARAM, t_start)
            self._core.initialize(seed, 0.0)
            self._t0 = t_start
        else:
            self._core.initialize(seed, t_start if self._clock_readers else 0.0)

    def _carry_across(
        self, change: Callable[[], None], hold: dict[str, float] | None = None
    ) -> None:
        """Make *change*, which RuleMonkey takes only while no session is live,
        on the live session: save its state, close it, make the change, and load
        the state back (issue #1482). The state is the core's, on the core's
        clock, so an offset session's start stays where it is. A change that
        raises leaves the session as it was.

        The seed amounts go across too (issue #2193): those the change moves
        are pinned where they were. RuleMonkey holds a fixed (``$``) species at
        its seed amount, which it reads again at every load: a change to a
        parameter the amount reads moved the species to the new amount at the
        next event. And a start that initialize() left unset seeds again at the
        first segment's start (_place_segment), which must give the seed state
        initialize() made. :meth:`_seed_afresh` releases them.

        *hold* pins more seed amounts, by ``<Species id=>``: the counts
        :meth:`_hold_fixed_species` holds fixed species at.

        The file is checked before the session is closed, and a failed load
        leaves no session behind: the session is then uninitialized, with the
        change made."""
        with tempfile.TemporaryDirectory(prefix="bngsim-rm-carry-") as tmp:
            state = os.path.join(tmp, "state")
            try:
                self._core.save_state(state)
                _require_whole_state(state)
            except (RuntimeError, OSError) as e:
                raise SimulationError(f"RuleMonkey could not save the session's state: {e}") from e
            seeded = self._core.seed_amounts()
            self._core.destroy_session()
            try:
                change()
            finally:
                try:
                    now = self._core.seed_amounts()
                    moved = {
                        sid: amount
                        for sid, amount in seeded.items()
                        if math.isfinite(amount) and amount >= 0.0 and now.get(sid) != amount
                    }
                    if moved or hold:
                        # Only those: each pin costs every later change a pass
                        # over the parameters.
                        self._held_seeds.update(moved)
                        self._held_seeds.update(hold or {})
                        self._core.set_species_amounts(self._held_seeds)
                    self._core.load_state(state)
                except Exception as e:
                    # RuleMonkey builds the new session before it reads the file.
                    self._core.destroy_session()
                    self._initialized = False
                    raise SimulationError(
                        f"RuleMonkey could not load the session's state back: {e}. The "
                        "session is no longer initialized: call initialize() to start it "
                        "again."
                    ) from e

    def _edits_a_fixed_type(self, pattern: str) -> bool:
        """Whether an edit of the species *pattern* can move a fixed species'
        count. A fixed species is one free molecule (RuleMonkey refuses any
        other), so an edit of a complex, of a molecule bonded to itself, or of
        a molecule of another type cannot. :meth:`_hold_fixed_species` counts
        each fixed species over the whole pool, which in a large pool costs
        more than the edit itself."""
        if not self._fixed_types or "." in pattern or "!" in pattern:
            return False
        return _molecule_type(pattern) in self._fixed_types

    def _hold_fixed_species(self) -> None:
        """Hold each fixed (``$``) species from now on at the count it has now,
        after an edit or a load (issue #2327), as the network keeps a fixed
        species at a value ``set_concentration`` gives it. RuleMonkey holds one
        at its seed amount, which it reads at every load, and put an edited
        one back at that amount at the next event. So the seed amount of each
        fixed species whose count is not its amount is pinned at its count,
        and the state carried across (see :meth:`_carry_across`)."""
        if not self._fixed:
            return
        amounts = self._core.seed_amounts()
        hold = {}
        for sid, pattern in self._fixed.items():
            try:
                count = float(self._core.get_species_count(pattern))
            except RuntimeError as e:
                raise SimulationError(
                    f"RuleMonkey could not count the fixed species {pattern!r}: {e}"
                ) from e
            if amounts.get(sid) != count:
                hold[sid] = count
        if hold:
            self._carry_across(lambda: None, hold)

    def _call_failed(self, what: str, e: RuntimeError) -> SimulationError:
        """The error for a segment, a step or an edit of the molecules that the
        core raised in. RuleMonkey ends its session when it refuses a rate (a
        NaN, infinite or negative one) partway through an advance or an edit,
        since what it stopped in is half applied. The session is then
        uninitialized here too, and the error says so, where every later call
        would have failed with RuleMonkey's bare "No active session". An edit
        refused for its arguments (an unknown type, too few copies) changes
        nothing, and the session goes on."""
        if self._core.has_session():
            return SimulationError(f"RuleMonkey {what} failed: {e}")
        self._initialized = False
        return SimulationError(
            f"RuleMonkey {what} failed: {e}. The session is no longer initialized: "
            "call initialize() to start it again."
        )

    def _seed_afresh(self) -> None:
        """Release the seed amounts a change on the live session pinned (see
        _carry_across), so that the next session is seeded from the parameters
        as they are now. Closes the live session if it does."""
        if self._held_seeds:
            self._core.destroy_session()  # no seed amounts while a session lives
            self._core.set_species_amounts({})
            self._held_seeds = {}

    def _place_segment(self, start: float) -> bool:
        """Check a segment starting at *start* against the session clock, for a
        model that reads it, and move an unset start there (see simulate).
        Whether it moved the start."""
        start_unset, self._start_unset = self._start_unset, False
        if not self._clock_readers:
            return False
        now = self.current_time
        if _on_session_clock(start, now):
            return False
        # Only initialize() leaves the start unset (at 0), and it sets the seed.
        if start_unset and self._seed is not None:
            try:
                self._start_core(self._seed, start)
            except RuntimeError as e:
                # A failed initialize() leaves no session: put back the one there was.
                self._restore_unset_start()
                raise SimulationError(f"RuleMonkey initialization failed: {e}") from e
            return True
        raise SimulationError(
            f"RuleMonkeySession cannot run a segment from t = {start:g}: the session "
            f"clock is at {now:g}, and the model reads the clock in "
            + ", ".join(f"'{n}'" for n in self._clock_readers)
            + ", so the rows would not be labelled with the times it read. Start the "
            "segment at current_time, or pass t_start to initialize()."
        )

    def _restore_unset_start(self) -> None:
        """Put the session back as initialize() left it, with its start unset."""
        assert self._seed is not None
        self._start_core(self._seed, 0.0)
        self._start_unset = True

    def _require_alive(self) -> None:
        if self._destroyed:
            raise SimulationError(
                "RuleMonkeySession has been destroyed. Create a new session to continue."
            )

    def _require_initialized(self) -> None:
        self._require_alive()
        if not self._initialized:
            raise SimulationError(
                "RuleMonkeySession is not initialized. Call initialize(seed) first."
            )

    def __del__(self, _at_exit: Callable[[], bool] = sys.is_finalizing) -> None:
        # At exit the modules destroy() uses may be gone, and the engine's own
        # destructor releases what this would.
        if _at_exit():
            return
        # A constructor that raised before it set _destroyed (an unknown
        # keyword, which never enters __init__, or a build without this
        # engine) left nothing to release; reading the unset slot raised
        # AttributeError here, printed beside the real error.
        if not getattr(self, "_destroyed", True):
            self.destroy()

    def __reduce__(self) -> NoReturn:
        raise_cannot_pickle(
            "RuleMonkeySession",
            "Build a RuleMonkeySession(xml_path) in each worker, initialize() it there, and send "
            "results back as arrays or as files written with Result.save(path).",
        )

    def __copy__(self) -> NoReturn:
        # The default copy shared this session's handle into the RuleMonkey engine:
        # a simulate() through the copy advanced the original's system, and
        # dropping the copy destroyed the original's session, whose next
        # simulate() then failed with "No active session". As Model and
        # Simulator refuse (issue #643, bngsim._extension_handle).
        raise_cannot_shallow_copy(
            "RuleMonkeySession",
            "this session's RuleMonkey system, and destroys it when the copy goes",
            "Build a second RuleMonkeySession(xml_path) and initialize() it for an independent "
            "session.",
        )

    def __repr__(self) -> str:
        # getattr: a traceback that shows locals can repr a session whose
        # constructor raised before these were set.
        if getattr(self, "_destroyed", True):
            state = "destroyed"
        else:
            state = "initialized" if getattr(self, "_initialized", False) else "created"
        return f"RuleMonkeySession(xml_path={getattr(self, '_xml_path', None)!r}, state={state})"
