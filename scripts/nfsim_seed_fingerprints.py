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

``xml`` writes each BNGL model's XML once with BioNetGen (``$BNGPATH/BNG2.pl``,
``writeXML()`` in place of the model's actions), plus the horizon of its first
``simulate``, so both recordings read the same input. ``record`` runs each XML
in an ``NfsimSession`` at seed 1, to that horizon or to ``--t-end`` with
``--n-points`` where a directory gives none, and stores a SHA-256 of the
observables, or the error that stopped the run. ``compare`` lists every model
whose fingerprint or outcome changed and exits 1 unless each one is named with
``--expect``. Both recordings must come from the same machine: across
platforms the floating-point results differ, and so do the trajectories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BNGSIM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS = [BNGSIM_ROOT / "tests" / "data" / "nfsim"]
HORIZONS = "horizons.json"
OUTCOMES = ("ran", "stopped", "timeout")
PARITY_MODELS = "parity_checks/bng_parity/models/"


def model_key(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(BNGSIM_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def simulate_horizon(text: str) -> tuple[float, int] | None:
    """The horizon of the model's first network-free simulate, else of its first."""
    found: list[tuple[bool, float, int]] = []
    for match in re.finditer(r"(simulate\w*)\s*\(\s*\{([^}]*)\}", text):
        name, body = match.groups()
        t_end = re.search(r"t_end\s*=>\s*([-+0-9.eE]+)", body)
        if t_end:
            n_steps = re.search(r"n_steps\s*=>\s*([0-9]+)", body)
            nf = name == "simulate_nf" or bool(re.search(r"method\s*=>\s*[\"']nf[\"']", body))
            found.append((nf, float(t_end.group(1)), int(n_steps.group(1)) if n_steps else 100))
    for nf, t_end, n_steps in found:
        if nf:
            return t_end, n_steps
    return (found[0][1], found[0][2]) if found else None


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
    for model in models:
        text = model.read_text()
        lines = text.splitlines()
        ends = [
            i
            for i, line in enumerate(lines)
            if re.match(r"\s*end\s+(model|reaction\s+rules|reaction_rules)\b", line)
        ]
        horizon = simulate_horizon(text)
        if not ends or horizon is None:
            print(f"skipped {model}: no model block end or no simulate horizon")
            continue
        with tempfile.TemporaryDirectory(prefix="nfsim-fingerprint-xml-") as tmp:
            source = Path(tmp) / model.name
            source.write_text("\n".join(lines[: ends[-1] + 1]) + "\nwriteXML()\n")
            done = subprocess.run(
                ["perl", str(bng), "--outdir", tmp, str(source)],
                capture_output=True,
                text=True,
                check=False,
            )
            xml = source.with_suffix(".xml")
            if done.returncode or not xml.exists():
                print(f"skipped {model}: BNG2.pl failed")
                continue
            # Two corpus models can share a file name, so name each XML for
            # its path in the checkout.
            name = model_key(model).removeprefix(PARITY_MODELS).removesuffix(".bngl")
            name = name.replace("/", "__")
            shutil.copy(xml, out_dir / f"{name}.xml")
        horizons[name] = list(horizon)
    horizons_path.write_text(json.dumps(horizons, indent=1, sort_keys=True) + "\n")
    print(f"{len(horizons)} models in {out_dir}")
    return 0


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


def fingerprint(xml: Path, t_end: float, n_points: int, seed: int, timeout: float) -> dict:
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
        return {"outcome": "stopped", "error": f"{type(exc).__name__}: {exc}"[:400]}
    values = np.ascontiguousarray(np.asarray(result.observables, dtype=np.float64))
    return {
        "outcome": "ran",
        "shape": list(values.shape),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "t_end": t_end,
        "n_points": n_points,
    }


def record(out: Path, paths: list[Path], args: argparse.Namespace) -> int:
    import bngsim

    vendor = json.loads((BNGSIM_ROOT / "third_party" / "nfsim" / "VENDOR.json").read_text())
    models = {}
    for xml, t_end, n_points in xml_jobs(paths, args.t_end, args.n_points):
        models[model_key(xml)] = fingerprint(xml, t_end, n_points, args.seed, args.timeout)
        print(f"{models[model_key(xml)]['outcome']:7s} {model_key(xml)}", flush=True)
    meta = {
        "bngsim": bngsim.__version__,
        "core": str(Path(bngsim._bngsim_core.__file__).resolve()),
        "nfsim_commit": vendor["source"]["commit"],
        "nfsim_base_commit": vendor["source"]["base_commit"],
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
    if before["meta"]["platform"] != after["meta"]["platform"]:
        print(
            f"warning: recorded on {before['meta']['platform']} and "
            f"{after['meta']['platform']}; trajectories differ across platforms",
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
        elif a["outcome"] == "stopped" and a["error"] != b["error"]:
            changed.append((key, "stops with a different error"))
    unexpected = [(k, why) for k, why in changed if not any(e in k for e in expect)]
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
    return 1 if unexpected else 0


def main(argv: list[str] | None = None) -> int:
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
        help="a model key, or part of one, whose change is expected (repeatable)",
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
