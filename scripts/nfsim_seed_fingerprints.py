#!/usr/bin/env python3
"""Seed-for-seed fingerprints of NFsim runs, to compare two builds (GH #519).

A refresh of the vendored NFsim that should not change behavior is held to the
strongest test there is: every model gives the same output at the same seed,
bit for bit, before and after. Record the fingerprints with each build and
compare them:

    python scripts/nfsim_seed_fingerprints.py xml CORPUS_XML model.bngl ...
    python scripts/nfsim_seed_fingerprints.py record before.json tests/data/nfsim CORPUS_XML
    (rebuild with the other NFsim)
    python scripts/nfsim_seed_fingerprints.py record after.json tests/data/nfsim CORPUS_XML
    python scripts/nfsim_seed_fingerprints.py compare before.json after.json

``xml`` writes each BNGL model's XML once with BioNetGen (``$BNGPATH/BNG2.pl``),
with the model's actions taken out and ``writeXML()`` put in their place, plus
the horizon of its first network-free ``simulate``, so both recordings read the
same input. The XML is the model as its blocks define it: an action that
changes it before the simulate (``setParameter``, ``setConcentration``) is not
replayed.

``record`` runs each XML at seed 1 in a process of its own, to that horizon or
to ``--t-end`` with ``--n-points`` where none was found, and stores a SHA-256
of the observables, the error that stopped the run, a timeout, or the exit
status of a process that NFsim ended (an ``exit()`` or a crash). ``compare``
lists every model whose fingerprint or outcome changed and exits 1 unless each
one is named with ``--expect``. Both recordings must come from the same
machine: across platforms the floating-point results differ, and so do the
trajectories.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

BNGSIM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS = [BNGSIM_ROOT / "tests" / "data" / "nfsim"]
HORIZONS = "horizons.json"
OUTCOMES = ("ran", "stopped", "timeout", "crashed")
PARITY_MODELS = "parity_checks/bng_parity/models/"
# The one-model run in a process of its own: ``record`` starts this script
# with these arguments, and reads the line that starts with RESULT_PREFIX.
CHILD = "_one"
RESULT_PREFIX = "FINGERPRINT "
# Wall-clock seconds a model's process gets beyond --timeout, to import bngsim
# and read the XML, before it is killed and recorded as a timeout.
CHILD_GRACE = 60.0
# Statements BioNetGen reads outside the blocks that are part of the model,
# not actions. Every other top-level statement is an action and is dropped.
MODEL_STATEMENTS = ("setOption", "version", "setModelName")
_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def model_key(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(BNGSIM_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def model_names(key: str) -> set[str]:
    """The names ``--expect`` matches a model by: its key, file name, stem, and BNGL name.

    ``xml`` names a corpus model's XML for its path, with ``__`` for ``/``, so
    the last ``__`` part of the stem is the BNGL file's own name.
    """
    path = PurePosixPath(key)
    return {key, path.name, path.stem, path.stem.rsplit("__", 1)[-1]}


def _strip_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def _number(expr: str) -> float | None:
    """The value of a number or of plain arithmetic on numbers, else None."""
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None

    def value(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _ARITHMETIC:
            return _ARITHMETIC[type(n.op)](value(n.left), value(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ARITHMETIC:
            return _ARITHMETIC[type(n.op)](value(n.operand))
        raise ValueError(n)

    try:
        return value(node)
    except (ValueError, ArithmeticError, TypeError):
        return None


def simulate_horizon(text: str) -> tuple[float, int] | None:
    """The horizon of the model's first network-free simulate, else of its first.

    A simulate in a comment does not count, and neither does one whose
    ``t_end`` names a parameter rather than a number.
    """
    found: list[tuple[bool, float, int]] = []
    for match in re.finditer(r"(simulate\w*)\s*\(\s*\{([^}]*)\}", _strip_comments(text)):
        name, body = match.groups()
        t_end = re.search(r"t_end\s*=>\s*([^,}]+)", body)
        end = _number(t_end.group(1)) if t_end else None
        if end is None:
            continue
        n_steps = re.search(r"n_steps\s*=>\s*([^,}]+)", body)
        steps = _number(n_steps.group(1)) if n_steps else None
        nf = name == "simulate_nf" or bool(re.search(r"method\s*=>\s*[\"']nf[\"']", body))
        found.append((nf, end, int(steps) if steps else 100))
    for nf, t_end, n_steps in found:
        if nf:
            return t_end, n_steps
    return (found[0][1], found[0][2]) if found else None


def model_only(text: str) -> str:
    """The BNGL with its actions taken out and every block of the model kept.

    Blocks come in any order, and many models put ``begin observables`` after
    ``end reaction rules`` with no ``begin model`` around them, so the model
    cannot be cut at a block's end. Drops the ``actions`` block and every
    top-level statement but those in MODEL_STATEMENTS, with the lines a dropped
    statement's parentheses or a trailing backslash carry it onto.
    """
    out: list[str] = []
    blocks: list[str] = []
    dropping = False  # inside a dropped statement that continues
    depth = 0
    for line in text.splitlines():
        code = line.split("#", 1)[0].strip()
        if dropping:
            depth += code.count("(") - code.count(")")
            dropping = depth > 0 or code.endswith("\\")
            continue
        begin = re.match(r"begin\s+(\w+)", code)
        if begin:
            blocks.append(begin.group(1))
            if "actions" not in blocks:
                out.append(line)
            continue
        if re.match(r"end\s+\w+", code) and blocks:
            name = blocks.pop()
            if name != "actions" and "actions" not in blocks:
                out.append(line)
            continue
        if "actions" in blocks:
            continue
        if blocks or not line.strip() or code.startswith(MODEL_STATEMENTS):
            out.append(line)
            continue
        depth = code.count("(") - code.count(")")
        dropping = depth > 0 or code.endswith("\\")
    return "\n".join(out) + "\n"


def _declares_observables(text: str) -> bool:
    body = re.search(
        r"^\s*begin\s+observables\b(.*?)^\s*end\s+observables\b",
        _strip_comments(text),
        re.M | re.S,
    )
    return bool(body and body.group(1).strip())


def nf_job_models(jobs_json: Path) -> list[Path]:
    """The BNGL models of a parity job list's network-free jobs."""
    jobs = json.loads(jobs_json.read_text())["jobs"]
    models_dir = jobs_json.parent / "models"
    picked = {j["model"] for j in jobs if "nf" in j.get("params", {}).get("methods", [])}
    return [models_dir / m for m in sorted(picked)]


def write_xml(out_dir: Path, models: list[Path]) -> int:
    if not models:
        print("xml: no models given", file=sys.stderr)
        return 1
    bng = Path(os.environ.get("BNGPATH", "")) / "BNG2.pl"
    if not bng.is_file():
        print("xml: set BNGPATH to a BioNetGen install (BNG2.pl not found)", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    horizons_path = out_dir / HORIZONS
    horizons = json.loads(horizons_path.read_text()) if horizons_path.exists() else {}
    failed: list[str] = []
    no_horizon: list[str] = []
    for model in models:
        text = model.read_text()
        # Two corpus models can share a file name, so name each XML for its
        # path in the checkout.
        name = model_key(model).removeprefix(PARITY_MODELS).removesuffix(".bngl")
        name = name.replace("/", "__")
        with tempfile.TemporaryDirectory(prefix="nfsim-fingerprint-xml-") as tmp:
            source = Path(tmp) / model.name
            source.write_text(model_only(text) + "writeXML()\n")
            done = subprocess.run(
                ["perl", str(bng), "--outdir", tmp, str(source)],
                capture_output=True,
                text=True,
                check=False,
            )
            xml = source.with_suffix(".xml")
            if done.returncode or not xml.exists():
                failed.append(f"{model}: BNG2.pl failed (exit status {done.returncode})")
                continue
            if _declares_observables(text) and "<Observable " not in xml.read_text():
                failed.append(f"{model}: the XML has none of the model's observables")
                continue
            shutil.copy(xml, out_dir / f"{name}.xml")
        horizon = simulate_horizon(text)
        if horizon is None:
            horizons.pop(name, None)
            no_horizon.append(str(model))
        else:
            horizons[name] = list(horizon)
    horizons_path.write_text(json.dumps(horizons, indent=1, sort_keys=True) + "\n")
    for path in no_horizon:
        print(f"no simulate horizon (record uses --t-end and --n-points): {path}")
    for problem in failed:
        print(f"not written: {problem}", file=sys.stderr)
    print(f"{len(models) - len(failed)} of {len(models)} models written to {out_dir}")
    return 1 if failed else 0


def xml_jobs(paths: list[Path], t_end: float, n_points: int) -> list[tuple[Path, float, int]]:
    jobs: list[tuple[Path, float, int]] = []
    for path in paths:
        files = sorted(path.glob("*.xml")) if path.is_dir() else [path]
        horizons_path = (path if path.is_dir() else path.parent) / HORIZONS
        horizons = json.loads(horizons_path.read_text()) if horizons_path.exists() else {}
        for xml in files:
            end, steps = horizons.get(xml.stem, (t_end, n_points - 1))
            jobs.append((xml, float(end), int(steps) + 1))
    return jobs


def _without_path(message: str, xml: Path) -> str:
    """The message with the model's own path replaced by its key.

    NFsim names the file it failed to read, and the path depends on where the
    checkout is, so two recordings made from two checkouts would differ. The
    longest form goes first: a relative path is the tail of the absolute one,
    and replaced first it would leave the rest of the absolute path behind.
    """
    forms = {str(xml.resolve()), str(xml.absolute()), str(xml), xml.resolve().as_posix()}
    for form in sorted(forms, key=len, reverse=True):
        message = message.replace(form, model_key(xml))
    return message


def fingerprint(xml: Path, t_end: float, n_points: int, seed: int, timeout: float) -> dict:
    """One model's run in this process: its observables' hash, or why it has none."""
    import warnings

    import numpy as np
    from bngsim import BngsimError, NfsimSession, SimulationTimeout

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            session = NfsimSession(xml)
            session.initialize(seed=seed)
            result = session.simulate(0.0, t_end, n_points, timeout=timeout)
    except SimulationTimeout:
        # Its message holds the elapsed time, which differs from run to run.
        return {"outcome": "timeout"}
    except BngsimError as exc:
        error = _without_path(f"{type(exc).__name__}: {exc}", xml)
        return {"outcome": "stopped", "error": error[:400]}
    values = np.ascontiguousarray(np.asarray(result.observables, dtype=np.float64))
    return {
        "outcome": "ran",
        "shape": list(values.shape),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "t_end": t_end,
        "n_points": n_points,
    }


def fingerprint_in_own_process(
    xml: Path, t_end: float, n_points: int, seed: int, timeout: float
) -> dict:
    """``fingerprint`` in a process of its own.

    An ``exit()`` NFsim reaches, or a crash, ends that process and not the
    recording. NFsim checks the time budget only between output points, so a
    model with few of them can run far past ``timeout``; the process is killed
    CHILD_GRACE seconds after it.
    """
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        CHILD,
        str(xml),
        repr(t_end),
        str(n_points),
        str(seed),
        repr(timeout),
    ]
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout + CHILD_GRACE, check=False
        )
    except subprocess.TimeoutExpired:
        return {"outcome": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    said = [s.strip() for s in (done.stdout + "\n" + done.stderr).splitlines() if s.strip()]
    error = f"exit status {done.returncode}: {said[-1] if said else '(no output)'}"
    return {"outcome": "crashed", "error": _without_path(error, xml)[:400]}


def _vendored_nfsim() -> tuple[str, str]:
    """The NFsim commit and base of the bngsim that ``import bngsim`` loads.

    Read beside the imported package rather than this script, so a recording
    made with another checkout's build names that build's NFsim.
    """
    import bngsim

    vendor = Path(bngsim.__file__).resolve().parents[2] / "third_party" / "nfsim" / "VENDOR.json"
    if not vendor.is_file():
        return "unknown (bngsim is not imported from a checkout)", "unknown"
    source = json.loads(vendor.read_text())["source"]
    return source["commit"], source["base_commit"]


def record(out: Path, paths: list[Path], args: argparse.Namespace) -> int:
    import bngsim

    models = {}
    for xml, t_end, n_points in xml_jobs(paths, args.t_end, args.n_points):
        key = model_key(xml)
        models[key] = fingerprint_in_own_process(xml, t_end, n_points, args.seed, args.timeout)
        print(f"{models[key]['outcome']:7s} {key}", flush=True)
    commit, base = _vendored_nfsim()
    meta = {
        "bngsim": bngsim.__version__,
        "core": str(Path(bngsim._bngsim_core.__file__).resolve()),
        "nfsim_commit": commit,
        "nfsim_base_commit": base,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "seed": args.seed,
    }
    out.write_text(json.dumps({"meta": meta, "models": models}, indent=1, sort_keys=True) + "\n")
    counts = {o: sum(m["outcome"] == o for m in models.values()) for o in OUTCOMES}
    print(", ".join(f"{n} {o}" for o, n in counts.items()) + f"; wrote {out}")
    return 0


def compare(before_path: Path, after_path: Path, expect: list[str]) -> int:
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())
    a_meta, b_meta = before["meta"], after["meta"]
    if a_meta["seed"] != b_meta["seed"]:
        print(f"compare: recorded at seed {a_meta['seed']} and seed {b_meta['seed']}")
        return 1
    if a_meta["platform"] != b_meta["platform"]:
        print(
            f"warning: recorded on {a_meta['platform']} and "
            f"{b_meta['platform']}; trajectories differ across platforms",
            file=sys.stderr,
        )
    if a_meta.get("nfsim_commit") == b_meta.get("nfsim_commit"):
        print(
            f"note: both recordings name NFsim {a_meta.get('nfsim_commit')}; "
            "was the core rebuilt between them?",
            file=sys.stderr,
        )
    old, new = before["models"], after["models"]
    changed: list[tuple[str, str]] = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if a is None or b is None:
            changed.append(
                (key, "only in " + (after_path.name if a is None else before_path.name))
            )
        elif a["outcome"] != b["outcome"]:
            changed.append((key, f"{a['outcome']} -> {b['outcome']}"))
        elif a["outcome"] == "ran" and (a["sha256"], a["shape"]) != (b["sha256"], b["shape"]):
            changed.append((key, "trajectory differs"))
        elif a["outcome"] in ("stopped", "crashed") and a["error"] != b["error"]:
            changed.append((key, f"{a['outcome']} with a different error"))
    wanted = set(expect)
    unexpected = [(k, why) for k, why in changed if not model_names(k) & wanted]
    unused = sorted(e for e in wanted if not any(e in model_names(k) for k, _ in changed))
    slow = [k for k in set(old) & set(new) if old[k]["outcome"] == new[k]["outcome"] == "timeout"]
    same = (
        len(set(old) & set(new)) - len(slow) - sum(1 for k, _ in changed if k in old and k in new)
    )
    print(
        f"{same} the same, {len(changed)} changed ({len(changed) - len(unexpected)} expected), "
        f"{len(slow)} not compared (timed out in both)"
    )
    for key, why in changed:
        mark = " " if (key, why) in unexpected else "~"
        print(f" {mark} {key}: {why}")
    for name in unused:
        print(f" ? --expect {name} names no model that changed")
    return 1 if unexpected else 0


def _one(args: list[str]) -> int:
    xml, t_end, n_points, seed, timeout = args
    result = fingerprint(Path(xml), float(t_end), int(n_points), int(seed), float(timeout))
    print(RESULT_PREFIX + json.dumps(result), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == [CHILD]:
        return _one(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_xml = sub.add_parser("xml", help="write each BNGL model's XML and horizon once")
    p_xml.add_argument("out_dir", type=Path)
    p_xml.add_argument("models", type=Path, nargs="*", help="BNGL files")
    p_xml.add_argument(
        "--nf-jobs",
        type=Path,
        help="also every network-free model of this parity job list "
        "(parity_checks/bng_parity/jobs.json)",
    )
    p_rec = sub.add_parser("record", help="fingerprint each model's run at one seed")
    p_rec.add_argument("out", type=Path)
    p_rec.add_argument("paths", type=Path, nargs="*", help="XML files or directories")
    p_rec.add_argument("--seed", type=int, default=1)
    p_rec.add_argument("--t-end", type=float, default=10.0)
    p_rec.add_argument("--n-points", type=int, default=51)
    p_rec.add_argument("--timeout", type=float, default=120.0, help="wall-clock seconds per model")
    p_cmp = sub.add_parser("compare", help="list what changed between two recordings")
    p_cmp.add_argument("before", type=Path)
    p_cmp.add_argument("after", type=Path)
    p_cmp.add_argument(
        "--expect",
        action="append",
        default=[],
        help="a model whose change is expected, named by its key, file name, stem, or "
        "BNGL file name without .bngl; once per model",
    )
    args = parser.parse_args(argv)
    if args.command == "xml":
        models = list(args.models) + (nf_job_models(args.nf_jobs) if args.nf_jobs else [])
        return write_xml(args.out_dir, models)
    if args.command == "record":
        return record(args.out, args.paths or DEFAULT_PATHS, args)
    return compare(args.before, args.after, args.expect)


if __name__ == "__main__":
    raise SystemExit(main())
