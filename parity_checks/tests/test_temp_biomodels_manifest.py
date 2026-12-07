"""The temp-biomodels manifest pins every file the rr_parity jobs fetch from there.

``temp_biomodels_manifest.json`` records the upstream commit, path and sha256 of
each SED-ML and SBML file that ``ode_jobs.json`` and ``ssa_jobs.json`` take from
sys-bio/temp-biomodels, and ``fetch_sedml.py --verify-manifest`` checks the
fetched corpus against it. That check covers only the files the manifest lists,
so a missing record is a file nothing verifies. The committed manifest was one
record short, the SBML of BIOMD0000000883 (issue #1832), because the generator
wrote the manifest before it reported the file it could not read.
``test_corpus_manifest_schema.py`` checks each record's shape, not that the set
is complete.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

_RR = Path(__file__).resolve().parent.parent / "rr_parity"
_GENERATOR = _RR / "generate_sedml_manifest.py"


def _jobs(name: str) -> list[dict]:
    return json.loads((_RR / name).read_text())["jobs"]


def _referenced(jobs: list[dict]) -> set[str]:
    """``<model_id>/<file>`` for every temp-biomodels file the jobs read: the
    SED-ML a job names, and the SBML of a job whose ``sbml_origin`` is
    temp-biomodels. Read off the job fields here rather than through the
    generator, so a generator that drops a file cannot also excuse it."""
    out = set()
    for job in jobs:
        params = job.get("params", {})
        if params.get("sedml"):
            out.add(f"{job['model_id']}/{params['sedml']}")
        if params.get("sbml_origin") == "temp-biomodels":
            out.add(f"{job['model_id']}/{Path(job['model']).name}")
    return out


def _manifest() -> dict:
    return json.loads((_RR / "temp_biomodels_manifest.json").read_text())


def test_every_file_the_ode_jobs_fetch_has_a_record_and_no_other_does():
    ids = {r["id"] for r in _manifest()["records"]}
    wanted = _referenced(_jobs("ode_jobs.json"))
    assert not wanted - ids, f"referenced but not pinned: {sorted(wanted - ids)}"
    assert not ids - wanted, f"pinned but no ODE job reads it: {sorted(ids - wanted)}"


def test_every_file_the_ssa_jobs_fetch_has_a_record():
    """The SSA jobs are drawn from the ODE jobs' models, so their files are a
    subset; the generator reads only ``ode_jobs.json``, and this says when that
    stops being enough."""
    ids = {r["id"] for r in _manifest()["records"]}
    wanted = _referenced(_jobs("ssa_jobs.json"))
    assert not wanted - ids, f"referenced but not pinned: {sorted(wanted - ids)}"


def test_the_notes_count_the_records():
    manifest = _manifest()
    m = re.match(r"(\d+) SED-ML \+ (\d+) SBML", manifest["notes"])
    assert m, manifest["notes"]
    kinds = [r["artifact"] for r in manifest["records"]]
    assert (int(m[1]), int(m[2])) == (kinds.count("sedml"), kinds.count("sbml"))


def _run_generator(tmp_path: Path, present: list[str]) -> tuple[subprocess.CompletedProcess, Path]:
    """Run the generator in its plain-file mode over one job that reads a SED-ML
    and an SBML from temp-biomodels, with only ``present`` of the two on disk,
    into an output that already holds a manifest."""
    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "model_id": "BIOMD0000000001",
                        "model": "models/BIOMD0000000001/m.xml",
                        "params": {
                            "sedml": "m.sedml",
                            "sbml_origin": "temp-biomodels",
                            "horizon_source": "figure_sedml",
                        },
                    }
                ]
            }
        )
    )
    source = tmp_path / "final"
    (source / "BIOMD0000000001").mkdir(parents=True)
    for name in present:
        (source / "BIOMD0000000001" / name).write_text(name)
    out = tmp_path / "manifest.json"
    out.write_text("the manifest committed before this run\n")
    run = subprocess.run(
        [
            sys.executable,
            str(_GENERATOR),
            "--jobs",
            str(jobs),
            "--source-dir",
            str(source),
            "--out",
            str(out),
            "--generated",
            "2026-01-01",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return run, out


def test_the_generator_writes_nothing_when_a_file_is_missing(tmp_path):
    """It used to write the manifest without the record, then exit 1, so the
    run left a short manifest in place of the old one (issue #1832)."""
    run, out = _run_generator(tmp_path, present=["m.sedml"])
    assert run.returncode == 1
    assert "BIOMD0000000001/m.xml" in run.stderr
    assert out.read_text() == "the manifest committed before this run\n"


def test_the_generator_writes_every_record_when_nothing_is_missing(tmp_path):
    run, out = _run_generator(tmp_path, present=["m.sedml", "m.xml"])
    assert run.returncode == 0, run.stderr
    manifest = json.loads(out.read_text())
    assert sorted(r["id"] for r in manifest["records"]) == [
        "BIOMD0000000001/m.sedml",
        "BIOMD0000000001/m.xml",
    ]
    assert manifest["notes"].startswith("1 SED-ML + 1 SBML")
