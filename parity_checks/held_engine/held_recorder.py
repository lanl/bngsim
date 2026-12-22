"""Write down, to the last bit, what every held run was given and what it gave (#2428).

``install(folder)`` wraps ``HeldEngine.run_core``, and from then on each held run of
the process adds one JSON line to a file of its own in ``folder``. The line holds

* ``who`` and ``n``: whose run it is (the label set with ``label``) and which of that
  label's runs, so that the same run can be found in another record; and ``job``, the
  job of ``bit_identity.py`` it was part of, if it was;
* ``result``: a digest of every array and name the engine's result holds, and its
  solver counters as numbers; or ``raised``: the error's type, code, message, details;
* ``state``: a digest of the model's state after the run;
* ``plan``: a digest of each part of the plan the run was given;
* ``replans``, ``asked`` and ``told``: how many times the engine asked for a new
  schedule in the run, what it handed over each time, and what it got back.

A digest covers the full bytes of each number, so two that agree came from the same
bits. ``arrays=True`` keeps the arrays of each result as well, so that
``bit_identity.py compare`` can say how far apart two runs that differ are.

The only things this file knows of the engine are ``HeldEngine.run_core`` and the call
it makes into C++, ``run_held(times, opts, plan, reschedule)``. Neither the planner nor
the C++ engine can change its inside in a way this file would need to follow.

It is also a pytest plugin: ``pytest -p held_recorder`` records each test's held runs
under the test's name, into the folder ``$HELD_RECORD_DIR``.
"""

from __future__ import annotations

import enum
import hashlib
import io
import json
import os
import threading
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np

#: This checkout. Its path is cut from messages, so that a file's name reads the same in
#: a record of another checkout.
ROOT = Path(__file__).resolve().parents[2]

_LOCK = threading.Lock()
_label = "?"
_runs: Counter[str] = Counter()


def label(name: str) -> None:
    """Whose runs the next ones are."""
    global _label
    _label = name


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
        for key, value in v.items():
            _feed(h, key)
            _feed(h, value)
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


def _read_error(e: BaseException) -> dict:
    code = getattr(e, "code", None)
    row = {"type": type(e).__name__, "code": code}
    if code != "run.timeout":  # whose text holds the seconds it took
        row["message"] = str(e).replace(str(ROOT), "<checkout>")
        row["details"] = repr(getattr(e, "details", None)).replace(str(ROOT), "<checkout>")
    return row


class _Watched:
    """The C++ simulator as ``run_core`` sees it, with ``run_held`` written down."""

    def __init__(self, sim, row: dict):
        self._sim, self._row = sim, row

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def run_held(self, times, opts, plan, reschedule):
        row = self._row
        row["plan"] = {name: digest(value) for name, value in _parts(plan)}
        if reschedule is None:
            return self._sim.run_held(times, opts, plan, None)
        asked = hashlib.blake2b(digest_size=12)
        told: dict[str, hashlib.blake2b] = {}

        def watched(*args):
            _feed(asked, args)
            row["replans"] += 1
            res = reschedule(*args)
            for name, value in _parts(res):
                _feed(told.setdefault(name, hashlib.blake2b(digest_size=12)), value)
            return res

        try:
            return self._sim.run_held(times, opts, plan, watched)
        finally:
            row["asked"] = asked.hexdigest()
            row["told"] = {name: h.hexdigest() for name, h in told.items()}


# ── The hook ─────────────────────────────────────────────────────────────────


class Recorder:
    """Writes this process's held runs into ``folder`` until ``close``."""

    def __init__(self, folder: str | os.PathLike, arrays: bool = False):
        from bngsim._held_engine import HeldEngine

        Path(folder).mkdir(parents=True, exist_ok=True)
        self._path = Path(folder) / f"{os.getpid()}-{id(self):x}.jsonl"
        # Unbuffered, so that a process that is killed leaves whole lines.
        self._lines = open(self._path, "wb", buffering=0)  # noqa: SIM115 - closed by close
        self._arrays = open(self._path.with_suffix(".arrays"), "wb") if arrays else None  # noqa: SIM115
        self.job: str | None = None
        self._engine, self._run_core = HeldEngine, HeldEngine.run_core
        recorder, run_core = self, HeldEngine.run_core

        def recorded(engine, sim, times, opts, **kwargs):
            return recorder._record(run_core, engine, sim, times, opts, kwargs)

        HeldEngine.run_core = recorded

    def _record(self, run_core, engine, sim, times, opts, kwargs):
        with _LOCK:
            who, n = _label, _runs[_label]
            _runs[_label] += 1
        row: dict = {"who": who, "n": n, "replans": 0}
        if self.job is not None:
            row["job"] = self.job
        row["columns"] = sum(len(kwargs.get(k, ())) for k in ("columns", "ic"))
        try:
            r = run_core(engine, _Watched(sim, row), times, opts, **kwargs)
            row["result"], arrays = _read_result(r)
            self._keep(row, arrays)
            return r
        except BaseException as e:
            row["raised"] = _read_error(e)
            raise
        finally:
            row["state"] = digest(list(engine.model._core.get_state()))
            self.write(row)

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
        with _LOCK:
            self._lines.write(f"{json.dumps(row, sort_keys=True)}\n".encode())

    def close(self) -> None:
        self._engine.run_core = self._run_core
        self._lines.close()
        if self._arrays is not None:
            self._arrays.close()


def install(folder: str | os.PathLike, arrays: bool = False) -> Recorder:
    """Record every held run of this process from now on into ``folder``."""
    return Recorder(folder, arrays)


# ── The pytest plugin ────────────────────────────────────────────────────────


def pytest_configure(config) -> None:
    folder = os.environ["HELD_RECORD_DIR"]
    install(folder, arrays=bool(os.environ.get("HELD_RECORD_ARRAYS")))


def pytest_runtest_setup(item) -> None:
    label(f"test::{item.nodeid}#setup")


def pytest_runtest_call(item) -> None:
    label(f"test::{item.nodeid}")


def pytest_runtest_teardown(item) -> None:
    label(f"test::{item.nodeid}#teardown")
