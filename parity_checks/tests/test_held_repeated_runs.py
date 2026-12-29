"""The script behind ``d10-judgement/timing.jsonl``: a line for each model, with both
engines' times, which the report reads."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HELD = Path(__file__).resolve().parent.parent / "held_engine"
sys.path.insert(0, str(HELD))

import d10_judgement as J  # noqa: E402
import repeated_runs as R  # noqa: E402

NET = """begin parameters
    1 k 2.0
    2 th 0.5
    3 one 1
end parameters
begin functions
    1 r() if(Ao>th,k,k*Ao)*one
end functions
begin species
    1 A() {start}
end species
begin reactions
    1 1 0 r
end reactions
begin groups
    1 Ao 1
end groups
"""


def test_the_report_reads_every_kind_of_run():
    assert set(R.KINDS) == set(J._KINDS)


def test_a_model_gets_a_line_and_is_not_run_twice(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "one.net").write_text(NET.format(start=3))
    (tmp_path / "models" / "other.net").write_text(NET.format(start=4))
    out = tmp_path / "timing.jsonl"
    (tmp_path / "names").write_text("one.net\n")
    command = [sys.executable, str(HELD / "repeated_runs.py"), str(tmp_path / "models")]
    command += ["--models", str(tmp_path / "names"), "--out", str(out)]
    for _ in range(2):
        subprocess.run(command, check=True, timeout=300)
        (line,) = out.read_text().splitlines()
    row = json.loads(line)
    assert row.pop("file") == "one.net"
    assert set(row) == {*R.KINDS, "build"}
    assert all(len(times) == 2 and min(times) > 0 for times in row.values())
    assert R._names(str(out)) == {"one.net"}
