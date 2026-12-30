"""The time of one run where a fit makes many, on both engines (issues #2059, #2060).

``python repeated_runs.py FILE_OR_DIR ... --out runs/timing.jsonl`` takes each model
(a ``.net`` file or an SBML ``.xml``) and writes one line for it, with the previous
engine's and the held engine's milliseconds for each kind of run (``KINDS``). One
``Simulator`` is kept and run again and again, and the least time counts. "New" moves
every parameter that is not 0 or 1 by up to 0.1% before each run, and "same" leaves them.
``--models FILE`` names the models to take, one file name a line, or as the ``file`` of
each line of an earlier record.

Each model runs in a process of its own, one after the other: a time is worth nothing
beside another busy process. The first run of each kind is not counted, since it may
compile the model. A run that fails or is over its limit leaves its kind out.
``d10_judgement.py render`` reads the record as ``d10-judgement/timing.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

#: name -> (end of the run, new parameter values, with sensitivities, most repeats)
KINDS = {
    "new": (10.0, True, False, 40),
    "same": (10.0, False, False, 40),
    "sens": (10.0, True, True, 40),
    "long": (100.0, True, False, 40),
    "new1000": (1e3, True, False, 12),
    "same1000": (1e3, False, False, 12),
    "new10000": (1e4, True, False, 12),
    "same10000": (1e4, False, False, 12),
}
ENGINES = ("live", "held")
#: Seconds: what the repeats of one kind may take together, one run, and one model.
SHARE, LIMIT, MODEL_LIMIT = 1.0, 15.0, 600.0


def _load(path: str):
    import bngsim

    return bngsim.Model.from_net(path) if path.endswith(".net") else bngsim.Model.from_sbml(path)


def _parameters(model) -> dict[str, float]:
    """The parameters a fit could move, with their values."""
    core = model._core
    free = zip(model.param_names, core.param_is_internal, core.param_is_expression, strict=True)
    values = {p: model.get_param(p) for p, internal, law in free if not internal and not law}
    return {p: v for p, v in values.items() if v not in (0.0, 1.0) and _moves(model, p, v)}


def _moves(model, name: str, value: float) -> bool:
    """Whether a parameter can change once the model is loaded. (Some are read for a starting
    value or a size alone.)"""
    try:
        model.set_param(name, value * 1.001)
        model.set_param(name, value)
    except (ValueError, RuntimeError):
        return False
    return math.isfinite(value)


def _simulator(model, engine: str, sens: bool, parameters: dict[str, float]):
    import bngsim

    if not sens:
        return bngsim.Simulator(model, method="ode", switches=engine)
    kw = {"sensitivity_params": list(parameters)[:4]}
    try:
        return bngsim.Simulator(
            model,
            method="ode",
            switches=engine,
            sensitivity_ic=[str(s) for s in model.species_names[:2]],
            **kw,
        )
    except (ValueError, bngsim.BngsimError):
        return bngsim.Simulator(model, method="ode", switches=engine, **kw)


def _least(sim, model, base: dict[str, float], kind: str) -> float:
    """The least time of a run of this kind, in milliseconds."""
    t_end, moved, _, repeats = KINDS[kind]
    draw = random.Random(1)
    best, spent = float("inf"), 0.0
    for k in range(repeats + 1):
        model.reset()
        for name, value in base.items():
            if moved or not k:
                model.set_param(name, value * (1 + 1e-3 * draw.random() if moved else 1))
        start = time.perf_counter()
        sim.run(t_span=(0.0, t_end), n_points=101, timeout=LIMIT)
        took = time.perf_counter() - start
        spent += took
        if k:
            best = min(best, took)
            if spent > SHARE:
                break
    return best * 1e3


def _build(path: str, engine: str) -> float:
    """The least time to build the Simulator, once the model's code is compiled."""
    best = float("inf")
    for _ in range(3):
        model = _load(path)
        start = time.perf_counter()
        _simulator(model, engine, False, {})
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def one(path: str) -> dict:
    """The record's line for one model."""
    warnings.simplefilter("ignore")
    times: dict[str, list[float]] = {}
    left_out: dict[str, str] = {}
    for engine in ENGINES:
        sims: dict[bool, tuple] = {}
        for kind in (*KINDS, "build"):
            try:
                if kind == "build":
                    took = _build(path, engine)
                else:
                    sens = KINDS[kind][2]
                    if sens not in sims:
                        model = _load(path)
                        base = _parameters(model)
                        sims[sens] = (_simulator(model, engine, sens, base), model, base)
                    took = _least(*sims[sens], kind)
                times.setdefault(kind, []).append(float(f"{took:.4g}"))
            except Exception as exc:  # noqa: BLE001 - a model that fails is left out of this kind
                left_out[kind] = f"{engine}: {type(exc).__name__}: {str(exc)[:120]}"
    row = {"file": Path(path).name} | {k: v for k, v in times.items() if k not in left_out}
    return row | ({"left_out": left_out} if left_out else {})


def _names(path: str) -> set[str]:
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    return {json.loads(x)["file"] if x.startswith("{") else x for x in lines}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="model files, or directories of them")
    parser.add_argument("--models", dest="only", help="take the models named in this file alone")
    parser.add_argument("--out", help="the record; models already in it are skipped")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        print("\n" + json.dumps(one(args.models[0]), separators=(",", ":")))
        return 0
    if not args.out:
        parser.error("--out is needed")
    files: dict[str, Path] = {}
    for given in map(Path, args.models):
        found = sorted(given.rglob("*")) if given.is_dir() else [given]
        for f in found:
            if f.suffix in (".net", ".xml"):
                files.setdefault(f.name, f)
    if args.only:
        wanted = _names(args.only)
        if missing := wanted - files.keys():
            print(f"{len(missing)} models not found, {sorted(missing)[0]} first", file=sys.stderr)
        files = {name: f for name, f in files.items() if name in wanted}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _names(args.out) if out.exists() else set()
    with out.open("a") as record:
        for name, f in sorted(files.items()):
            if name in done:
                continue
            command = [sys.executable, __file__, str(f), "--one"]
            try:
                got = subprocess.run(command, capture_output=True, text=True, timeout=MODEL_LIMIT)
                line = got.stdout.strip().splitlines()[-1]
                json.loads(line)
            except (subprocess.TimeoutExpired, IndexError, json.JSONDecodeError) as exc:
                line = json.dumps({"file": name, "left_out": {"all": type(exc).__name__}})
            record.write(line + "\n")
            record.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
