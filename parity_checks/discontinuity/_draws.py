"""Atol draws of the discontinuity suite, and the record they write (issue
#2002, phase 0 of #1781).

A single run of the suite is one step sequence. Moving atol in its last digits,
``atol_ratio*(1 + d)`` with |d| up to 2.5e-11, changes the step sequence and
nothing else, and #1914 and #1915 found points whose outcome rides on it. This
module runs chosen points under a named set of such draws and records every
run, so that two builds, or one build under two solver options, can be compared
by outcome distributions rather than by one run's rows
(``_draws_stats.py``), and so that ``_cases/_flips.py`` can be regenerated from
what was measured (``_flipgen.py``).

**A draw.** Point p at draw d runs exactly as the nightly runs it, on the case
``dataclasses.replace(case, atol_ratio=case.atol_ratio * (1 + d), exclude={})``:
``_sweep.run_point`` then computes atol as ``rtol*(atol_ratio*(1 + d))``. That
form matters to the last bit (#2027 reproduces only with it). Excluded points
run too. d = 0 is the nightly's own run.

**A record** is a directory:

* ``record.json``: the header. The draw set (name, values as ``float.hex``,
  digest), the build (bngsim's version, a digest of its core and of its Python
  package, the checkout's git revision), the suite's digest, the solver
  options, the ``BNGSIM_*`` environment, each case's judge, and the host.
* ``keys.json``: each case row's point keys, in run order, by a short id.
* ``runs/*.jsonl``: one line per case row and draw, written by the job that ran
  it as soon as the draw is done. A line holds the row's outcomes, subclasses,
  ratios, whether each outcome came from the ratio, seconds, and the first line
  of each failing run's note, aligned with its keys.

**Resuming.** ``record`` reads every line already written and runs only the
(row, draw) pairs that are missing. A record holds one build, one set of
options and one version of the suite: a header that differs is refused, and
every line carries the build and suite digests its job saw, so a change made
while the draws run shows when the record is read. A record may be extended
with more cases, points or draws of the same set.

**Jobs.** A job is one case row over a chunk of draws, in a fresh process (the
'spawn' method, as the nightly's jobs). The supervisor caps each job's memory
and the time between its draws. A job killed or dead at a draw has that draw
recorded as lost for each of its points (TIMEOUT ``job``, EXCEPTION ``memory``
or ``dead``, as ``discontinuity_run.py`` reports a lost job), and the rest of
its chunk runs in a new job. Run the whole command under the memory watchdog
as well.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import hashlib
import json
import math
import os
import platform
import random
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = 1

# ── Draw sets ───────────────────────────────────────────────────────────────
#
# Each set is the exact list of d values, in run order. #1914's and #1915's are
# the sets their stability runs used, recovered from those sessions' scripts.


def _sym24() -> list[float]:
    """#1914: 24 spread over |d| <= 1e-12, both ends included, no zero."""
    return [(j - 11.5) / 11.5 * 1e-12 for j in range(24)]


def _up23() -> list[float]:
    """#1914: 23 upward from 1e-12 to 2.3e-11."""
    return [j * 1e-12 for j in range(1, 24)]


def _m192() -> list[float]:
    """#1914: 192 at +-(m*0.2603e-12 + 0.0137e-12), m = 1..96."""
    return [s * (m * 0.2603e-12 + 0.0137e-12) for m in range(1, 97) for s in (1, -1)]


def _review23_1914() -> list[float]:
    """#1914: the 23 its blind review's second round drew."""
    return [-(j + 1) * 0.37e-12 for j in range(12)] + [
        (j + 1) * 0.83e-12 + 0.011e-12 for j in range(11)
    ]


def _grid1915() -> list[float]:
    """#1915's 240-value grid, d = 0 first, as its scripts wrote it: its 24
    and its 23 differ from #1914's, and its 192 give #1914's atols."""
    out = [0.0]
    out += [x * 1e-12 for x in [i / 12 - 1 for i in range(25)] if x != 0][:24]
    for m in range(1, 97):
        v = (m * 0.2603 + 0.0137) * 1e-12
        out += [v, -v]
    for i in range(23):
        v = 1e-12 * (25 ** (i / 22))
        out.append(v if i % 2 == 0 else -v)
    return out


def random_set(seed: int, n: int) -> list[float]:
    """#1915's random rule: even indices uniform in +-2.5e-11, odd indices a
    random sign (drawn first) times 10**uniform(-14, log10(2.5e-11))."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append(rng.uniform(-2.5e-11, 2.5e-11))
        else:
            out.append(rng.choice((-1, 1)) * 10 ** rng.uniform(-14, math.log10(2.5e-11)))
    return out


def _runs1914_1915() -> list[float]:
    """#2037: ``runs1914``, then each draw of ``runs1915`` whose atol it does
    not run, in that set's order: 263 + 282 = 545 runs, every atol either set
    ever ran #1914's cases at. Two draws give one atol when ``1 + d`` rounds to
    one double, as #1915's 192 and #1914's do (``_grid1915``), so a draw is
    told by ``1 + d``, not by d. A case's atol, ``rtol*(atol_ratio*(1 + d))``,
    rounds again, so two values of ``1 + d`` can still give one atol at some
    rtol: at rtol 1e-10, draws 11 and 484 do, and there a point has 543
    distinct runs. No distinct atol is dropped."""
    first = SETS["runs1914"]()
    held = {1 + d for d in first}
    rest = []
    for d in SETS["runs1915"]():
        if 1 + d not in held:
            held.add(1 + d)
            rest.append(d)
    return first + rest


#: The named sets. ``runs1914`` is the 263 runs #1914's flips were first counted
#: over (d = 1e-12 is in both ``sym24`` and ``up23``, so it runs twice);
#: ``runs1915`` the 480 that ``_flips.FLIPS_1915``, ``_flips.FLIPS_1912``,
#: ``_flips.FLIPS_2046`` and ``_flips.FLIPS_2046_2`` count; ``runs1914_1915`` the 545
#: that ``_flips.FLIPS`` counts (#2037).
SETS: dict[str, Callable[[], list[float]]] = {
    "d0": lambda: [0.0],
    "sym24": _sym24,
    "up23": _up23,
    "m192": _m192,
    "review23_1914": _review23_1914,
    "runs1914": lambda: [0.0] + _sym24() + _up23() + _m192() + _review23_1914(),
    "grid1915": _grid1915,
    "random4242": lambda: random_set(4242, 240),
    "runs1915": lambda: _grid1915() + random_set(4242, 240),
    "runs1914_1915": _runs1914_1915,
}
#: No draw moves atol by more than this (#1914's largest is 2.50025e-11).
BOUND = 2.5003e-11


def draw_set(name: str) -> list[float]:
    """A named set, or ``random:SEED:N``: N draws by ``random_set``."""
    if name.startswith("random:"):
        try:
            _, seed, n = name.split(":")
            ds = random_set(int(seed), int(n))
        except ValueError as e:
            raise ValueError(f"{name!r}: a random set is random:SEED:N") from e
    elif name in SETS:
        ds = SETS[name]()
    else:
        raise ValueError(f"no draw set {name!r}; the named sets are {sorted(SETS)}")
    if not ds or any(not math.isfinite(d) or abs(d) > BOUND for d in ds):
        raise ValueError(f"{name!r}: every draw must be finite and within {BOUND:g}")
    return ds


def set_digest(ds: Iterable[float]) -> str:
    return _sha(",".join(float(d).hex() for d in ds))


# ── Points ──────────────────────────────────────────────────────────────────

#: Which points of a case a record runs: every point the sweep could hold
#: (exclusions included), the points it keeps, its marks, its flips, or its
#: PR slice.
POINTS = ("all", "kept", "marked", "flips", "slice")


def select(cases, points: str = "all", keys: str | None = None) -> dict[str, tuple]:
    """``{row_id: (case, row, [Point, ...])}``, each row's points in the
    sweep's order. ``keys`` is a glob on the point's key."""
    from _cases import _flips

    if points not in POINTS:
        raise ValueError(f"--points {points!r} is not one of {POINTS}")
    out: dict[str, tuple] = {}
    for case in cases:
        kept = {case.key(p) for p in case.points()}
        sliced = {case.key(p) for p in case.slice}
        for row in case.rows():
            chosen = []
            for p in case._product(row):
                k = case.key(p)
                take = {
                    "all": True,
                    "kept": k in kept,
                    "marked": k in case.known,
                    "flips": k in _flips.ALL,
                    "slice": k in sliced,
                }[points]
                if take and (keys is None or fnmatch.fnmatchcase(k, keys)):
                    chosen.append(p)
            if chosen:
                out[case.row_id(row)] = (case, row, chosen)
    return out


# ── Identity of a build, a suite and a header ───────────────────────────────


def _sha(text: str | bytes) -> str:
    data = text.encode() if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()[:16]


def _tree_digest(root: Path, files: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


#: The suite's modules that decide no bngsim run's outcome: the record's own
#: analysis, the CLI, the flip table (draws run with ``exclude={}``), and the
#: AMICI arm, which is part of an AMICI record's build instead (#2036).
NOT_IN_SUITE_DIGEST = frozenset(
    {
        "_draws_stats.py",
        "_flipgen.py",
        "discontinuity_draws.py",
        "discontinuity_run.py",
        "_cases/_flips.py",
        "_cases/_flips_input.py",
        "_amici.py",
        "_attribute.py",
        "discontinuity_amici.py",
    }
)


def suite_digest(root: Path = HERE) -> str:
    """A digest of every module of the suite that can decide a run's outcome."""
    files = [
        f
        for f in [*root.glob("*.py"), *root.glob("_cases/*.py")]
        if str(f.relative_to(root)) not in NOT_IN_SUITE_DIGEST
    ]
    return _tree_digest(root, files)


def build_identity() -> dict:
    """The bngsim this process imports: its version, a digest of its core
    extension's bytes and of its Python package's sources, and the git state
    of the checkout it lives in (unknown for an installed wheel)."""
    import bngsim

    pkg = Path(bngsim.__file__).resolve().parent
    core = Path(bngsim._bngsim_core.__file__).resolve()
    out = {
        "bngsim": getattr(bngsim, "__version__", "?"),
        "package": str(pkg),
        "package_digest": _tree_digest(pkg, pkg.rglob("*.py")),
        "core": core.name,
        "core_sha256": hashlib.sha256(core.read_bytes()).hexdigest()[:16],
    }
    try:
        rev = subprocess.run(
            ["git", "-C", str(pkg), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        dirty = subprocess.run(
            [
                "git",
                "-C",
                str(pkg),
                "status",
                "--porcelain",
                "--",
                ".",
                "../../src",
                "../../include",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        out["git_rev"], out["git_dirty"] = rev or None, bool(dirty)
    except (OSError, subprocess.SubprocessError):
        out["git_rev"], out["git_dirty"] = None, None
    out["id"] = _sha(f"{out['bngsim']}|{out['package_digest']}|{out['core_sha256']}")
    return out


def _env() -> dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("BNGSIM_")}


def _judges(cases) -> dict[str, dict]:
    return {
        c.name: {
            "k_state": c.judge.k_state,
            "k_sens": c.judge.k_sens,
            "peak": c.judge.peak,
            "converge": c.judge.converge,
        }
        for c in cases
    }


#: The header fields a resumed or extended record must share with its own.
IDENTITY = ("schema", "set", "build_id", "suite", "options", "env")


def engine_identity(engine: str | None) -> dict:
    """The build a record's runs depend on: bngsim's (``build_identity``), or
    for another engine its arm's (``_amici.identity``, which holds bngsim's
    too: its converter writes the SBML, and its judge reads the runs)."""
    if engine is None:
        return build_identity()
    if engine == "amici":
        import _amici

        return _amici.identity()
    raise ValueError(f"no engine {engine!r}")


def record_options(options: Mapping) -> dict:
    """A record's options as its header holds them: ``sim`` and ``run``, and
    ``engine`` only where one is named, so a bngsim record's header is as it
    was before engines (#2036)."""
    out = {"sim": dict(options.get("sim") or {}), "run": dict(options.get("run") or {})}
    if options.get("engine") is not None:
        out["engine"] = str(options["engine"])
    return json.loads(json.dumps(out))


def header(set_name: str, ds: list[float], options: Mapping, cases, label: str = "") -> dict:
    build = engine_identity(options.get("engine"))
    return {
        "schema": SCHEMA,
        "label": label,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "set": {"name": set_name, "n": len(ds), "digest": set_digest(ds)},
        "values": [float(d).hex() for d in ds],
        "build": build,
        "build_id": build["id"],
        "suite": suite_digest(),
        "options": record_options(options),
        "env": _env(),
        "judges": _judges(cases),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu": _cpu(),
        },
    }


def _cpu() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            ).stdout.strip()
    except OSError:
        pass
    return platform.processor()


class RecordError(RuntimeError):
    """A record that cannot be written or read as asked: a different build,
    options or suite, or a malformed line. A fault of the tool's use, not a
    finding."""


# ── Lines ───────────────────────────────────────────────────────────────────

#: One letter per outcome in a line.
CODE = {
    "PASS": "P",
    "DIFF": "D",
    "EXCEPTION": "E",
    "TIMEOUT": "T",
    "UNSUPPORTED": "U",
    "REFERENCE_FAILED": "R",
    "SKIP": "S",
}
OUTCOME = {v: k for k, v in CODE.items()}
#: How much of a failing run's note a line keeps.
NOTE_CHARS = 300


def keys_id(keys: list[str]) -> str:
    return _sha("\n".join(keys))


def encode(row_id: str, case: str, i: int, d: float, keys: list[str], rows, ids: dict) -> dict:
    """One line: the row's runs at draw i, aligned with ``keys``."""
    sub, notes = {}, {}
    sr, cr, judged, secs = [], [], [], []
    for j, r in enumerate(rows):
        if r.subclass is not None:
            sub[str(j)] = r.subclass
        if r.outcome != "PASS" and r.note:
            notes[str(j)] = r.note.splitlines()[0][:NOTE_CHARS]
        s = r.extra.get("state_ratio")
        c = r.extra.get("sens_ratio")
        sr.append(s)
        cr.append(c)
        judged.append(
            "1"
            if r.outcome in ("PASS", "DIFF")
            and s is not None
            and "converged=False" not in (r.note or "")
            else "0"
        )
        secs.append(None if r.seconds is None else float(f"{r.seconds:.4g}"))
    return {
        "row": row_id,
        "case": case,
        "i": i,
        "d": float(d).hex(),
        "keys": keys_id(keys),
        **ids,
        "o": "".join(CODE[r.outcome] for r in rows),
        "sub": sub,
        "sr": sr,
        "cr": cr,
        "j": "".join(judged),
        "s": secs,
        "n": notes,
    }


#: The subclasses a lost draw's runs carry, one per way a job is lost.
LOST = ("job", "memory", "dead")


def lost_line(row_id: str, case: str, i: int, d: float, keys: list[str], why: str, ids: dict):
    """A draw its job did not finish: every point lost, as the nightly reports
    a lost job's rows."""
    outcome, sub, note = {
        "job": ("TIMEOUT", "job", "the job made no progress past its cap at this draw"),
        "memory": ("EXCEPTION", "memory", "the job passed its memory cap at this draw"),
        "dead": ("EXCEPTION", "dead", "the job's process died at this draw"),
    }[why]
    n = len(keys)
    return {
        "row": row_id,
        "case": case,
        "i": i,
        "d": float(d).hex(),
        "keys": keys_id(keys),
        **ids,
        "o": CODE[outcome] * n,
        "sub": {str(j): sub for j in range(n)},
        "sr": [None] * n,
        "cr": [None] * n,
        "j": "0" * n,
        "s": [None] * n,
        "n": {str(j): note for j in range(n)},
        "lost": why,
    }


def read_lines(root: Path) -> Iterable[dict]:
    """Every complete line of a record. A last line its job did not finish
    writing is skipped; a malformed line anywhere else is a ``RecordError``."""
    for f in sorted((root / "runs").glob("*.jsonl")):
        text = f.read_text()
        parts = text.split("\n")
        for n, line in enumerate(parts):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                if n == len(parts) - 1:  # unterminated: the job died writing it
                    continue
                raise RecordError(f"{f.name}, line {n + 1}: {e}") from e


# ── The record ──────────────────────────────────────────────────────────────


def open_record(root: Path, head: dict) -> dict:
    """Create the record, or check a resumed one against its own header."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    path = root / "record.json"
    if not path.exists():
        path.write_text(json.dumps(head, indent=1) + "\n")
        return head
    old = json.loads(path.read_text())
    differ = [k for k in IDENTITY if old.get(k) != head.get(k)]
    if old.get("values") != head.get("values"):
        differ.append("values")
    if differ:
        raise RecordError(
            f"{root} was recorded with another {', '.join(differ)}; a record holds one build, "
            "one set of options and one version of the suite. Start a new record."
        )
    return old


def add_keys(root: Path, lists: Iterable[list[str]]) -> None:
    path = root / "keys.json"
    have = json.loads(path.read_text()) if path.exists() else {}
    for keys in lists:
        have.setdefault(keys_id(keys), keys)
    path.write_text(json.dumps(have) + "\n")


def done_pairs(root: Path, retry_lost: bool = False) -> dict[tuple[str, int], set[str]]:
    """The keys each (row, draw) already holds. With ``retry_lost`` a draw
    recorded as lost counts as not run, so it runs again; a reader then takes
    the run in place of the lost one."""
    keys = json.loads((root / "keys.json").read_text()) if (root / "keys.json").exists() else {}
    out: dict[tuple[str, int], set[str]] = {}
    for line in read_lines(root):
        if retry_lost and line.get("lost"):
            continue
        out.setdefault((line["row"], line["i"]), set()).update(keys.get(line["keys"], ()))
    return out


# ── Running ─────────────────────────────────────────────────────────────────


def _paths() -> list[str]:
    return [str(HERE), str(HERE.parent), str(HERE.parent / "rr_parity")]


def drawn(case, d: float):
    """The case at draw d: atol moved to ``atol_ratio*(1 + d)``, which the
    sweep turns into ``rtol*(atol_ratio*(1 + d))``, and nothing left out."""
    return dataclasses.replace(case, atol_ratio=case.atol_ratio * (1 + d), exclude={})


def run_draw(case, pts, d: float, options=None) -> list:
    """Every point of ``pts`` (one case row's, in the sweep's order) at draw
    d, as the nightly runs each."""
    import _sweep as S

    c = drawn(case, d)
    return [S.run_point(c, p, options=options) for p in pts]


def _job(spec: dict) -> None:
    """A job's process: one case row over its chunk of draws, one line per
    draw, appended and flushed as each draw finishes."""
    try:
        for p in reversed(spec["paths"]):
            if p not in sys.path:
                sys.path.insert(0, p)
        import _sweep as S
        from _cases import BY_NAME

        case = BY_NAME[spec["case"]]
        row = tuple((k, float(v)) for k, v in spec["row"])
        by_key = {case.key(p): p for p in case._product(row)}
        pts = [by_key[k] for k in spec["keys"]]
        engine = spec["options"].get("engine")
        options = S.Options(sim=spec["options"]["sim"], run=spec["options"]["run"], engine=engine)
        ids = {
            "build_id": engine_identity(engine)["id"],
            "suite": suite_digest(Path(spec["paths"][0])),
        }
        S.warm(case, row, options)
        with open(spec["out"], "a") as f:
            for i, dhex in zip(spec["indices"], spec["ds"], strict=True):
                d = float.fromhex(dhex)
                rows = run_draw(case, pts, d, options)
                line = encode(spec["row_id"], case.name, i, d, spec["keys"], rows, ids)
                f.write(json.dumps(line) + "\n")
                f.flush()
    except BaseException:  # noqa: BLE001 - a harness fault stops the record, loudly
        Path(spec["out"] + ".err").write_text(traceback.format_exc())
        os._exit(3)


def _processes() -> dict[int, tuple[int, int]]:
    """``{pid: (ppid, rss_kb)}`` for every process."""
    ps = subprocess.run(["ps", "-Ao", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    out = {}
    for line in ps.splitlines():
        parts = line.split()
        if len(parts) == 3:
            out[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return out


def _tree(pid: int, procs: dict[int, tuple[int, int]]) -> list[int]:
    """``pid`` and its descendants (a job's compiler runs among them). Jobs
    stay in the supervisor's process group, so a watchdog around the whole
    command sees and kills them too."""
    kids: dict[int, list[int]] = {}
    for c, (pp, _) in procs.items():
        kids.setdefault(pp, []).append(c)
    out, stack = [], [pid]
    while stack:
        q = stack.pop()
        out.append(q)
        stack.extend(kids.get(q, ()))
    return out


def _lines_in(path: Path) -> list[int]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().split("\n"):
        try:
            out.append(json.loads(line)["i"])
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def _drop_unfinished(path: Path) -> None:
    """Cut a job's file back to its last whole line: a job killed while it
    wrote a line leaves text a lost line must not be appended to."""
    if not path.exists():
        return
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end != len(data):
        with open(path, "r+b") as f:
            f.truncate(end)


def draw_cap(case, n_points: int) -> float:
    """The longest a job may go without finishing a draw: every point cut at
    the case's timeout twice over, and five minutes for the references."""
    return 2.0 * n_points * float(case.timeout) + 300.0


def run_record(
    root: Path,
    rows: dict[str, tuple],
    set_name: str,
    indices: list[int],
    *,
    workers: int,
    chunk: int = 24,
    job_gb: float = 4.0,
    options: Mapping | None = None,
    label: str = "",
    retry_lost: bool = False,
    log=print,
    target=None,
) -> dict:
    """Run every (row, draw) of the selection the record lacks. Returns a
    tally: draws run, lost, and how long it took."""
    import multiprocessing as mp

    options = record_options(options or {})
    ds = draw_set(set_name)
    cases = {case.name: case for case, _, _ in rows.values()}
    head = header(set_name, ds, options, cases.values(), label)
    head = open_record(root, head)
    add_keys(root, ([case.key(p) for p in pts] for case, _, pts in rows.values()))
    done = done_pairs(root, retry_lost)
    todo: list[dict] = []
    for row_id, (case, row, pts) in rows.items():
        keys = [case.key(p) for p in pts]
        missing = [i for i in indices if not set(keys) <= done.get((row_id, i), set())]
        for a in range(0, len(missing), chunk):
            part = missing[a : a + chunk]
            todo.append(
                {
                    "row_id": row_id,
                    "case": case.name,
                    "row": [list(x) for x in row],
                    "keys": keys,
                    "indices": part,
                    "ds": [float(ds[i]).hex() for i in part],
                    "options": options,
                    "paths": _paths(),
                    "cap": draw_cap(case, len(keys)),
                }
            )
    # The cases whose points are cut by short budgets take the longest per
    # point; start them first, so the last jobs to finish are short ones.
    todo.sort(key=lambda s: cases[s["case"]].timeout > 10)
    total = sum(len(s["indices"]) for s in todo)
    log(
        f"record {root}: {total} (row, draw) pairs to run in {len(todo)} jobs on {workers} workers"
    )
    ctx = mp.get_context("spawn")
    running: list[dict] = []
    finished = lost = 0
    t0 = time.monotonic()
    seq = 0

    def start(spec):
        nonlocal seq
        seq += 1
        out = root / "runs" / f"{os.getpid()}-{seq:06d}.jsonl"
        job = {**spec, "out": str(out)}
        p = ctx.Process(target=target or _job, args=(job,), daemon=False)
        p.start()
        running.append({"spec": job, "proc": p, "last": time.monotonic(), "n": 0})

    def requeue(r, why: str | None):
        nonlocal finished, lost
        spec = r["spec"]
        got = set(_lines_in(Path(spec["out"])))
        rest = [i for i in spec["indices"] if i not in got]
        finished += len(spec["indices"]) - len(rest)
        if why and rest:
            i = rest.pop(0)
            line = lost_line(
                spec["row_id"],
                spec["case"],
                i,
                float.fromhex(spec["ds"][spec["indices"].index(i)]),
                spec["keys"],
                why,
                {"build_id": head["build_id"], "suite": head["suite"]},
            )
            _drop_unfinished(Path(spec["out"]))
            with open(spec["out"], "a") as f:
                f.write(json.dumps(line) + "\n")
            finished += 1
            lost += 1
            log(f"  lost {spec['row_id']} at draw {i}: {why}")
        if rest:
            todo.insert(
                0,
                {
                    **{k: v for k, v in spec.items() if k != "out"},
                    "indices": rest,
                    "ds": [spec["ds"][spec["indices"].index(i)] for i in rest],
                },
            )

    try:
        while todo or running:
            while todo and len(running) < workers:
                start(todo.pop(0))
            time.sleep(0.5)
            procs = _processes()
            for r in list(running):
                p, spec = r["proc"], r["spec"]
                n = len(_lines_in(Path(spec["out"])))
                now = time.monotonic()
                if n > r["n"]:
                    r["n"], r["last"] = n, now
                why = None
                if not p.is_alive():
                    p.join()
                    if p.exitcode == 3:
                        err = Path(spec["out"] + ".err")
                        raise RecordError(
                            f"job {spec['row_id']} failed in the harness:\n{err.read_text()}"
                        )
                    if p.exitcode != 0:
                        why = "dead"
                elif sum(procs.get(q, (0, 0))[1] for q in _tree(p.pid, procs)) > job_gb * 1048576:
                    why = "memory"
                elif now - r["last"] > spec["cap"]:
                    why = "job"
                if why in ("memory", "job"):
                    _kill(p)
                if why or not p.is_alive():
                    running.remove(r)
                    requeue(r, why)
                    el = now - t0
                    eta = el / finished * (total - finished) if finished else float("nan")
                    log(
                        f"  [{finished}/{total}] {spec['row_id']} draws "
                        f"{spec['indices'][0]}..{spec['indices'][-1]}  {el / 60:.1f} min, "
                        f"~{eta / 60:.0f} min left"
                    )
    finally:
        for r in running:
            _kill(r["proc"])
    return {"ran": finished, "lost": lost, "seconds": round(time.monotonic() - t0, 1)}


def _kill(p) -> None:
    """Kill a job and everything it started."""
    for q in reversed(_tree(p.pid, _processes())):
        with contextlib.suppress(OSError):
            os.kill(q, signal.SIGKILL)
    p.join(timeout=10)
