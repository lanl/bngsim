"""Write down, to the last bit, what every held run was given and what it gave (#2428).

``install(folder)`` wraps ``HeldEngine.run_core``, ``HeldSimulator.run`` and
``HeldSimulator.__init__``, and from then on the process adds JSON lines to a file of
its own in ``folder``. Each held run has a line with

* ``who`` and ``n``: whose run it is (the label set with ``label``) and which of that
  label's runs, so that the same run can be found in another record; and ``job``, the
  job of ``bit_identity.py`` it was part of, if it was;
* ``result``: a digest of every array and name the engine's result holds, and its
  solver counters as numbers; or ``raised``: the error's type, code, message, details;
* ``state``: digests of what the engine's copy of the model holds after the run: its
  species, parameters, clock, waiting events and carried sensitivities;
* ``plan``: a digest of each part of the plan the run was given;
* ``replans``, ``asked`` and ``told``: how many times the engine asked for a new
  schedule in the run, what it handed over each time, and what it got back;
* ``unread``, where this file could not read one of these. That is an error of its own,
  which the run never sees, and ``bit_identity.py`` refuses the record.

Each call of ``run()`` has one, ``n`` being ``call0``, ``call1``, …, with the same digests
of the caller's own model (``given``), each part of the ``Result`` that the caller got
(``returned``), the notices that came with it among them, and the error that reached the
caller, if one did (``raised``). Each simulator that is made, or refused, has one too (``built0``, …).

A digest covers the full bytes of each number, so two that agree came from the same
bits. ``arrays=True`` keeps the arrays of each result as well, so that
``bit_identity.py compare`` can say how far apart two runs that differ are.

Of the engine's inside this file knows the three calls it wraps, the one ``run_core``
makes into C++, ``run_held(times, opts, plan, reschedule)``, and the names in
``_LEFT_ON_THE_MODEL``, ``_NOT_OF_THE_RUN``, ``_IN_NO_ORDER``, ``_read_returned``,
``_read_given`` and ``force_held``. The planner's functions and the C++ engine can change
as they like without a change here.

It is also a pytest plugin: ``pytest -p held_recorder`` records each test's held runs
under the test's name, into the folder ``$HELD_RECORD_DIR``. With ``$HELD_RECORD_FORCE``
set, a test's ``Simulator(model)`` is on the held engine where the test did not choose.
"""

from __future__ import annotations

import contextlib
import enum
import functools
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

#: This checkout. Its path is cut from messages, so that a file's name reads the same in
#: a record of another checkout.
ROOT = Path(__file__).resolve().parents[2]

#: A file in the folder for temporary files, whose name is new each time.
_TEMPORARY = re.compile(rf"(/private)?{re.escape(tempfile.gettempdir())}[^\s'\"]*")

_LOCK = threading.Lock()
_label = "?"
_counts: Counter[tuple[str, str]] = Counter()


def label(name: str) -> None:
    """Whose runs the next ones are."""
    global _label
    _label = name


def _next(kind: str = "") -> tuple[str, int]:
    """Whose the next run, or thing of another ``kind``, is, and which of theirs."""
    with _LOCK:
        who, n = _label, _counts[_label, kind]
        _counts[_label, kind] += 1
    return who, n


# ── Digests ──────────────────────────────────────────────────────────────────

_FIELDS: dict[type, tuple[str, ...]] = {}


def _fields(kind: type) -> tuple[str, ...]:
    """The names of the values an object of the C++ core holds."""
    if kind not in _FIELDS:
        _FIELDS[kind] = tuple(
            a for a in dir(kind) if a[0] != "_" and isinstance(getattr(kind, a), property)
        )
    return _FIELDS[kind]


def _is_core_enum(v) -> bool:
    return hasattr(type(v), "__members__") and hasattr(v, "name")


def _feed(h, v) -> None:
    """Add ``v`` to the hash ``h``, its type and shape included."""
    if v is None or isinstance(v, (bool, int, str, bytes)):
        h.update(repr(v).encode("utf-8", "surrogatepass") + b"\0")
    elif isinstance(v, (float, np.generic)):
        a = np.asarray(v)
        h.update(a.dtype.str.encode() + a.tobytes())
    elif isinstance(v, np.ndarray):
        h.update(f"array{v.dtype.str}{v.shape}".encode() + np.ascontiguousarray(v).tobytes())
    elif isinstance(v, dict):
        h.update(b"{%d" % len(v))
        for item in v.items():
            _feed(h, item)
    elif isinstance(v, (set, frozenset)):
        h.update(b"<%d" % len(v))
        for d in sorted(digest(x) for x in v):
            h.update(d.encode())
    elif isinstance(v, (list, tuple)):
        h.update(b"[%d" % len(v))
        for x in v:
            _feed(h, x)
    elif isinstance(v, enum.Enum) or _is_core_enum(v):
        h.update(f"{type(v).__name__}.{v.name}".encode())
    elif _fields(type(v)):
        h.update(type(v).__name__.encode())
        for a in _fields(type(v)):
            h.update(a.encode())
            _feed(h, getattr(v, a))
    else:
        raise TypeError(f"held_recorder has no digest for a {type(v)}")


def digest(v) -> str:
    h = hashlib.blake2b(digest_size=12)
    _feed(h, v)
    return h.hexdigest()


def _parts(v) -> Iterator[tuple[str, object]]:
    """The parts of a plan, or of what a replan gave. A list of objects is given field
    by field (``roots.gp``), so that a comparison can name the field that differs."""
    for a in _fields(type(v)):
        value = getattr(v, a)
        kinds = {type(x) for x in value} if isinstance(value, list) else set()
        inner = _fields(next(iter(kinds))) if len(kinds) == 1 else ()
        if not inner:
            yield a, value
        for b in inner:
            yield f"{a}.{b}", [getattr(x, b) for x in value]


# ── What a run gave ──────────────────────────────────────────────────────────


def _read_result(r) -> tuple[dict, dict[str, np.ndarray]]:
    """What a run returned: its digests with its counters, and its arrays."""
    out: dict = {}
    arrays: dict[str, np.ndarray] = {}
    for a in _fields(type(r)):
        try:
            value = getattr(r, a)
        except Exception as e:  # noqa: BLE001 - a part this run does not have
            out[a] = type(e).__name__
            continue
        if a == "solver_stats":
            out.update((f"{a}.{k}", x) for k, x in value.to_dict().items())
        else:
            out[a] = digest(value)
            if isinstance(value, np.ndarray) and value.size:
                arrays[a] = value
    return out, arrays


def _same_everywhere(text: str) -> str:
    """``text`` as every checkout and every recording has it."""
    return _TEMPORARY.sub("<temporary>", text.replace(str(ROOT), "<checkout>"))


def _read_error(e: BaseException) -> dict:
    code = getattr(e, "code", None)
    row = {"type": type(e).__name__, "code": code}
    if code != "run.timeout":  # whose text holds the seconds it took
        row["message"] = _same_everywhere(str(e))
        row["details"] = _same_everywhere(repr(getattr(e, "details", None)))
    return row


def _read_model(core) -> dict[str, str]:
    """What a model holds that its next run could start from."""
    return {
        "species": digest(core.get_state()),
        "parameters": digest(core.get_param_values()),
        "clock": digest([core.current_time, core.ic_state_dirty, core.advanced_since_baseline]),
        "events": digest(core.event_carry_state()),
        "sensitivities": digest(
            [core.pending_sensitivity_seed(), list(core.pending_sensitivity_seed_param_names)]
        ),
        "off_their_start": digest(core.ic_superseded_species),
    }


#: What a run leaves on the caller's ``Model`` beside its C++ core.
_LEFT_ON_THE_MODEL = (
    "_last_run_end",
    "_last_run_reached",
    "_conc_set",
    "_baseline_conc_set",
    "_event_seed_next",
)

#: The parts of a ``Result`` that are not digested: the core's, which ``run_core``'s own
#: line has, and what the model is, which no run changes.
_NOT_OF_THE_RUN = ("_core", "_model_info")

#: The maps of a ``Result`` that are filled from a set of names, whose order is new in each
#: process. What they hold counts, and in which order does not.
_IN_NO_ORDER = ("_ar_sens_map", "_varvol_amount_factor")


def _read_returned(result) -> dict[str, str]:
    """Each part of what ``run()`` returned, but for the time it took and the time it was
    allowed, which can be what is left of a longer one."""
    out = {}
    for name in sorted({name for kind in type(result).__mro__ for name in _slots(kind)}):
        value = getattr(result, name, "not set")
        if name in _NOT_OF_THE_RUN or name.startswith("__"):
            continue
        if name == "_run_info" and value is not None:
            value = value._replace(wall_time_s=0.0, timeout=value.timeout is not None)
        if name == "_notices":
            value = [_same_everywhere(repr(notice)) for notice in value]
        if name in _IN_NO_ORDER and value is not None:
            value = sorted(value.items(), key=lambda item: repr(item[0]))
        out[name.lstrip("_")] = digest(value)
    return out


def _read_given(sim) -> dict[str, str]:
    """The caller's own model after a call of ``run()``."""
    model = sim.model
    out = _read_model(model._core)
    for name in _LEFT_ON_THE_MODEL:
        value = getattr(model, name)
        if name == "_last_run_end" and value is not None:
            # Its last part marks the Simulator it belongs to, by an object's identity.
            value = (*value[:2], value[2] is sim._clock_token)
        out[name.lstrip("_")] = digest(value)
    return out


def _slots(kind: type) -> tuple[str, ...]:
    own = vars(kind).get("__slots__", ())
    return (own,) if isinstance(own, str) else tuple(own)


def _read(row: dict, part: str, read: Callable[..., object], *what) -> None:
    """Puts ``read(*what)`` in ``row[part]``. What goes wrong here is this file's doing, and
    the run is not told of it: the caller would take it for the run's own error."""
    try:
        row[part] = read(*what)
    except Exception:  # noqa: BLE001 - the record is refused for it
        row.setdefault("unread", f"{part}: {traceback.format_exc()}")


def _read_plan(plan) -> dict[str, str]:
    return {name: digest(value) for name, value in _parts(plan)}


class _Watched:
    """The C++ simulator as ``run_core`` sees it, with ``run_held`` written down."""

    def __init__(self, sim, row: dict):
        self._sim, self._row = sim, row

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def run_held(self, times, opts, plan, reschedule):
        row = self._row
        _read(row, "plan", _read_plan, plan)
        if reschedule is None:
            return self._sim.run_held(times, opts, plan, None)
        row["asked"], row["told"] = digest(None), {}

        def told(res) -> dict[str, str]:
            was = row["told"]
            return {**was, **{a: digest([was.get(a), value]) for a, value in _parts(res)}}

        def watched(*args):
            _read(row, "asked", digest, [row["asked"], args])
            row["replans"] += 1
            res = reschedule(*args)
            _read(row, "told", told, res)
            return res

        return self._sim.run_held(times, opts, plan, watched)


# ── The hook ─────────────────────────────────────────────────────────────────


class Recorder:
    """Writes this process's held runs into ``folder`` until ``close``."""

    def __init__(self, folder: str | os.PathLike, arrays: bool = False):
        from bngsim._held_engine import HeldEngine
        from bngsim._simulator import HeldSimulator

        Path(folder).mkdir(parents=True, exist_ok=True)
        self._path = Path(folder) / f"{os.getpid()}-{id(self):x}.jsonl"
        # Unbuffered, so that a process that is killed leaves whole lines.
        self._lines = open(self._path, "wb", buffering=0)  # noqa: SIM115 - closed by close
        self._arrays = open(self._path.with_suffix(".arrays"), "wb") if arrays else None  # noqa: SIM115
        self.job: str | None = None
        self._wrapped = [
            (kind, name, vars(kind)[name])
            for kind, name in (
                (HeldEngine, "run_core"),
                (HeldSimulator, "run"),
                (HeldSimulator, "__init__"),
            )
        ]
        run_core, run, init = (was for _, _, was in self._wrapped)
        recorder = self

        def recorded_run_core(engine, sim, times, opts, **kwargs):
            return recorder._record(run_core, engine, sim, times, opts, kwargs)

        @functools.wraps(run)
        def recorded_run(sim, *args, **kwargs):
            with recorder._line("call") as row:
                try:
                    result = run(sim, *args, **kwargs)
                    _read(row, "returned", _read_returned, result)
                    return result
                finally:
                    _read(row, "given", _read_given, sim)

        @functools.wraps(init)
        def recorded_init(sim, *args, **kwargs):
            with recorder._line("built"):
                init(sim, *args, **kwargs)

        HeldEngine.run_core = recorded_run_core
        HeldSimulator.run = recorded_run
        HeldSimulator.__init__ = recorded_init

    @contextlib.contextmanager
    def _line(self, kind: str) -> Iterator[dict]:
        """A line for one thing of ``kind``, with the error that came of it, if one did."""
        who, n = _next(kind)
        row: dict = {"who": who, "n": f"{kind}{n}"}
        try:
            yield row
        except BaseException as e:
            row["raised"] = _read_error(e)
            raise
        finally:
            self.write(row)

    def _record(self, run_core, engine, sim, times, opts, kwargs):
        who, n = _next()
        row: dict = {"who": who, "n": n, "replans": 0}
        row["columns"] = sum(len(kwargs.get(k, ())) for k in ("columns", "ic"))
        try:
            r = run_core(engine, _Watched(sim, row), times, opts, **kwargs)
            _read(row, "result", self._read_result, row, r)
            return r
        except BaseException as e:
            row["raised"] = _read_error(e)
            raise
        finally:
            _read(row, "state", lambda: _read_model(engine.model._core))
            self.write(row)

    def _read_result(self, row: dict, r) -> dict:
        digests, arrays = _read_result(r)
        self._keep(row, arrays)
        return digests

    def _keep(self, row: dict, arrays: dict[str, np.ndarray]) -> None:
        if self._arrays is None:
            return
        held = io.BytesIO()
        np.savez_compressed(held, **arrays)
        with _LOCK:
            row["arrays"] = [
                Path(self._arrays.name).name,
                self._arrays.tell(),
                held.tell(),
            ]
            self._arrays.write(held.getbuffer())
            self._arrays.flush()

    def write(self, row: dict) -> None:
        if self.job is not None:
            row["job"] = self.job
        with _LOCK:
            self._lines.write(f"{json.dumps(row, sort_keys=True)}\n".encode())

    def close(self) -> None:
        for kind, name, was in self._wrapped:
            setattr(kind, name, was)
        self._lines.close()
        if self._arrays is not None:
            self._arrays.close()


def install(folder: str | os.PathLike, arrays: bool = False) -> Recorder:
    """Record every held run of this process from now on into ``folder``."""
    return Recorder(folder, arrays)


# ── The pytest plugin ────────────────────────────────────────────────────────


def force_held() -> None:
    """From now on ``Simulator(model)`` runs an ODE model on the held engine, unless the
    caller says ``switches=``."""
    from bngsim._simulator import HeldSimulator, Simulator, normalize_method

    new = Simulator.__new__

    def held_unless_chosen(cls, model=None, method="ode", *args, switches=None, **kwargs):
        if cls is Simulator and switches is None:
            with contextlib.suppress(Exception):  # a bad method is the constructor's to refuse
                if normalize_method(method)[1] == "ode":
                    return object.__new__(HeldSimulator)
        return new(cls, model, method, *args, switches=switches or "live", **kwargs)

    Simulator.__new__ = held_unless_chosen


#: What kept a test from being run to its end: a file that could not be read, or a process
#: that died.
_not_run: list[str] = []


def pytest_configure(config) -> None:
    folder = os.environ["HELD_RECORD_DIR"]
    if os.environ.get("HELD_RECORD_FORCE"):
        force_held()
    install(folder, arrays=bool(os.environ.get("HELD_RECORD_ARRAYS")))


def _name(item) -> str:
    """The test's name as every checkout has it: some tests are named by a file's path."""
    return "test::" + item.nodeid.replace(str(ROOT), "<checkout>")


def pytest_runtest_setup(item) -> None:
    label(f"{_name(item)}#setup")


def pytest_runtest_call(item) -> None:
    label(_name(item))


def pytest_runtest_teardown(item) -> None:
    label(f"{_name(item)}#teardown")


def pytest_collectreport(report) -> None:
    if report.failed:
        _not_run.append(f"{report.nodeid} could not be collected")


def pytest_runtest_logreport(report) -> None:
    if report.when not in ("setup", "call", "teardown"):  # xdist's word for a dead process
        _not_run.append(f"{report.nodeid} ended its process")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session) -> None:
    """pytest ends with 1 where a test failed, which a recording can live with, and where
    a file or a process was lost, which it cannot. The second ends with 3 here."""
    if _not_run and not hasattr(session.config, "workerinput"):
        print("\nNOT RECORDED:", *_not_run, sep="\n  ")
        session.exitstatus = pytest.ExitCode.INTERNAL_ERROR
