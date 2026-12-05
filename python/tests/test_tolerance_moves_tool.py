"""The tolerance table's measurement tool still reads the integrator (#2072).

``scripts/tolerance_moves/knobs.py`` rewrites a checkout so that each constant
of the tolerance table reads its value from the environment and counts its
reads; ``moves.py`` moves each one and runs the tests that read it. The table's
pins were measured that way, and "Keeping it current" sends the next
measurement there. A rewriter that misses a constant would measure a table with
a hole in it, silently, so these tests hold it to the ratchet's own count of
``src/cvode_simulator.cpp``. They rewrite text in memory; nothing is built.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _source_root import bngsim_source_root  # noqa: E402

ROOT = bngsim_source_root()
if ROOT is None or not (ROOT / "scripts" / "tolerance_moves" / "knobs.py").is_file():
    pytest.skip("scripts/tolerance_moves is not in this checkout", allow_module_level=True)
sys.path.insert(0, str(ROOT / "scripts" / "tolerance_moves"))

import cells  # noqa: E402
import knobs  # noqa: E402
import moves  # noqa: E402
import test_tolerance_table_ratchet as ratchet  # noqa: E402

CPP = (ROOT / knobs.CPP_REL).read_text()


@pytest.fixture(scope="module")
def rewritten():
    return knobs.rewrite_cpp(CPP, probes=True)


def test_every_constant_the_ratchet_counts_becomes_a_knob(rewritten):
    _, meta, _ = rewritten
    counted = Counter(ratchet.named_constants(ratchet.strip_cpp(CPP)))
    knobs_made = Counter(
        m["name"] for m in meta if m["type"] != "event" and m["name"].startswith("k")
    )
    # kMinAtolS and kClampNoiseAtols are not `constexpr` in this file; the
    # ratchet does not count them, and the rewriter adds them by name.
    knobs_made -= Counter({"kMinAtolS": 1, "kClampNoiseAtols": 1})
    assert knobs_made == counted


def test_every_knob_has_values_to_move_to(rewritten):
    _, meta, _ = rewritten
    keys = {m["key"] for m in meta if m["type"] != "event"}
    assert keys - set(moves.VALUES) == set(), "add their values to moves.VALUES"
    assert set(moves.VALUES) - keys == set(), "a constant moves.VALUES names is gone"


def test_each_shipped_value_reads_as_a_number(rewritten):
    _, meta, _ = rewritten
    for m in meta:
        if m["type"] != "event":
            assert cells.shipped(m["default"]) is not None, m


def test_every_read_is_counted_and_no_literal_is_touched(rewritten):
    text, meta, _ = rewritten
    # The declared constants: each use counts. (A runtime default counts where
    # it is set, and kClampNoiseAtols through its header's macro.)
    names = {m["name"] for m in meta if m["type"] != "event" and m["line"] is not None}
    # A use left bare would read the value without counting it.
    use = re.compile(r"(?<![\w:])(" + "|".join(sorted(names, key=len, reverse=True)) + r")\b")
    for line in ratchet.strip_cpp(text).split("\n"):
        if "bngsim_tune_get" in line or "bngsim_tune_vec" in line or "static_assert" in line:
            continue
        for mo in use.finditer(line):
            before, after = line[: mo.start()], line[mo.end() : mo.end() + 1]
            assert re.search(r"\(bngsim_tune_hit\(\d+\), $", before) and after == ")", line
    # A message that names a constant keeps its words.
    assert "Event cascade exceeded CASCADE_LIMIT at t=" in text


def test_the_probes_find_their_anchors(rewritten):
    _, _, skipped = rewritten
    assert skipped == [], "a probe's anchor moved: update knobs.add_probes"


def test_the_header_and_the_python_copies_are_rewritten(rewritten):
    _, meta, _ = rewritten
    ids = {m["key"]: m["id"] for m in meta}
    hdr = knobs.rewrite_header((ROOT / knobs.HDR_REL).read_text(), ids["kClampNoiseAtols"])
    assert "bngsim_tune_clamp_noise_atols()" in hdr
    py = knobs.rewrite_py((ROOT / knobs.PY_REL).read_text(), ids)
    for name, key, _ in knobs.PY_COPIES:
        reads = f'environ.get("BNGSIM_TUNE_{key}")'
        assert f'{name} = _TunedFloat(float(__import__("os").{reads}' in py
    compile(py, str(knobs.PY_REL), "exec")


def test_the_plugin_keeps_each_outcome_as_it_comes_a_crash_included(tmp_path):
    # A worker that dies is xdist's report of phase "???", which the plugin
    # once dropped: a value that crashed every test read as one that changed
    # none. And a run killed at its wall-clock cap never reaches the end of
    # the session, where the outcomes were written, so each is kept as it comes.
    (tmp_path / "test_three.py").write_text(
        "import os\n"
        "def test_passes(): pass\n"
        "def test_fails(): assert False\n"
        "def test_crashes(): os._exit(1)\n"
    )
    out = tmp_path / "out"
    env = dict(
        os.environ, BNGSIM_TUNE_OUT=str(out), PYTHONPATH=str(ROOT / "scripts" / "tolerance_moves")
    )
    for k in ("BNGSIM_TUNE_ONLY", "BNGSIM_TUNE_TIMEOUTS"):
        env.pop(k, None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tunehits"]
    cmd += ["-n", "1", "--max-worker-restart=2", "test_three.py"]
    subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, timeout=300)
    for f in out.glob("outcomes-*.json"):
        f.unlink()  # as if the run had been killed before its end
    _, outcomes = moves.State.load_run(out)
    got = {n.split("::")[1]: o["outcome"] for n, o in outcomes.items()}
    assert got == {"test_passes": "passed", "test_fails": "failed", "test_crashes": "crashed"}
