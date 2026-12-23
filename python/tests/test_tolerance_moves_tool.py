"""The tolerance table's measurement tool still reads the integrator (#2072).

``scripts/tolerance_moves/knobs.py`` rewrites a checkout so that each constant
of the tolerance table reads its value from the environment and counts its
reads; ``moves.py`` moves each one and runs the tests that read it. The table's
pins were measured that way, and "Keeping it current" sends the next
measurement there. A rewriter that misses a constant would measure a table with
a hole in it, silently, so these tests hold it to the ratchet's own count of the
solver's files. They rewrite text in memory; nothing is built.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _solver_sources import SOLVER_SOURCES  # noqa: E402
from _source_root import bngsim_source_root  # noqa: E402

ROOT = bngsim_source_root()
if ROOT is None or not (ROOT / "scripts" / "tolerance_moves" / "knobs.py").is_file():
    pytest.skip("scripts/tolerance_moves is not in this checkout", allow_module_level=True)
sys.path.insert(0, str(ROOT / "scripts" / "tolerance_moves"))

import cells  # noqa: E402
import knobs  # noqa: E402
import moves  # noqa: E402
import test_tolerance_table_ratchet as ratchet  # noqa: E402

CPP = knobs.read_solver(ROOT)


@pytest.fixture(scope="module")
def rewritten():
    return knobs.rewrite_cpp(CPP, probes=True)


def test_the_rewriter_reads_every_file_of_the_solver():
    assert sorted(rel.as_posix() for rel in knobs.CPP_RELS) == sorted(SOLVER_SOURCES)


def test_only_the_lines_that_hold_a_constant_are_rewritten(rewritten):
    """The files are rewritten as one text and parted again, so none may gain a line of
    another, or lose one of its own."""
    texts, meta, _ = rewritten
    assert list(texts) == list(knobs.CPP_RELS)
    events = {m["id"] for m in meta if m["type"] == "event"}
    for rel, text in texts.items():
        # The first file also takes the code that reads the environment, and a probe adds
        # lines of its own.
        kept = [line for line in text.split("\n") if "bngsim_tune" not in line]
        was = CPP[rel].split("\n")
        assert set(was) - set(text.split("\n")) <= {
            line for line in was if re.search(r"\bk[A-Z]|_LIMIT|_FACTOR|ladder_|floor_unres", line)
        }
        if rel != knobs.CPP_RELS[0] and not any(f"({n})" in text for n in events):
            assert set(kept) <= set(was), rel
    assert "bngsim_tune_env" in texts[knobs.CPP_RELS[0]]


def test_every_constant_the_ratchet_counts_becomes_a_knob(rewritten):
    _, meta, _ = rewritten
    counted = Counter(
        name for text in CPP.values() for name in ratchet.named_constants(ratchet.strip_cpp(text))
    )
    knobs_made = Counter(
        m["name"] for m in meta if m["type"] != "event" and m["name"].startswith("k")
    )
    # kMinAtolS and kClampNoiseAtols are not `constexpr` in these files; the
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
    texts, meta, _ = rewritten
    text = "\n".join(texts.values())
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


def test_a_shared_fixture_s_reads_count_for_each_test_using_it_and_a_hang_is_a_hang(tmp_path):
    # A module fixture is set up inside its first test, so its reads once
    # counted for that test alone, and a move ran none of the others; a read
    # as the module is imported counted for none. And a test past its time
    # limit ended its worker, which read as a crash.
    (tmp_path / "conftest.py").write_text(
        "import ctypes, tunehits\n"
        "FAKE = (ctypes.c_ulonglong * tunehits.N)()\n"
        "tunehits._counters = lambda: FAKE\n"
    )
    (tmp_path / "test_shared.py").write_text(
        "import time, pytest, conftest\n"
        "conftest.FAKE[7] += 1  # read as the module is imported\n"
        "@pytest.fixture(scope='module')\n"
        "def shared():\n"
        "    conftest.FAKE[3] += 1\n"
        "def test_first(shared): pass\n"
        "def test_second(shared): pass\n"
        "def test_own():\n"
        "    conftest.FAKE[5] += 1\n"
        "def test_hangs(): time.sleep(60)\n"
    )
    out = tmp_path / "out"
    limits = tmp_path / "limits.json"
    limits.write_text('{"test_shared.py::test_hangs": 2}')
    env = dict(
        os.environ,
        BNGSIM_TUNE_OUT=str(out),
        BNGSIM_TUNE_TIMEOUTS=str(limits),
        PYTHONPATH=os.pathsep.join([str(ROOT / "scripts" / "tolerance_moves"), str(tmp_path)]),
    )
    env.pop("BNGSIM_TUNE_ONLY", None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tunehits"]
    cmd += ["-n", "1", "--max-worker-restart=2", "-p", "no:randomly", "test_shared.py"]
    subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, timeout=300)
    hits, outcomes = moves.State.load_run(out)
    read = {n.split("::")[1]: sorted(int(i) for i in r["hits"]) for n, r in hits.items()}
    # The hung test's worker died before it could write what the test read.
    assert read == {"test_first": [3, 7], "test_second": [3, 7], "test_own": [5, 7]}
    got = {n.split("::")[1]: o["outcome"] for n, o in outcomes.items()}
    assert got == {
        "test_first": "passed",
        "test_second": "passed",
        "test_own": "passed",
        "test_hangs": "hung",
    }


@pytest.mark.parametrize(
    ("base", "now", "msg", "pin", "mend"),
    [
        ("passed", "failed", "", True, False),
        ("passed", "crashed", "", True, False),
        ("passed", "hung", "", True, False),
        # A case marked to fail that fails some other way did not pass at the
        # shipped values, so its failure at a moved one pins nothing.
        ("xfailed", "failed", "CV_CONV_FAILURE", False, False),
        ("xfailed", "crashed", "", False, False),
        ("xfailed", "failed", "[XPASS(strict)] #2091", False, True),
        ("xfailed", "xpassed", "", False, True),
        ("passed", "skipped", "", False, False),
    ],
)
def test_only_a_test_that_passes_at_the_shipped_values_fails_at_a_moved_one(
    base, now, msg, pin, mend
):
    d = {"base": base, "now": now, "msg": msg}
    assert (moves.is_pin(d), moves.is_mend(d)) == (pin, mend)


def _doc(files, changed, covers=True, stopped=False):
    return {
        "files": files,
        "tests": ["test_a.py::test_x", "test_b.py::test_y"],
        "test_files": ["test_a.py", "test_b.py"],
        "constants": {
            "kOne": {
                "shipped": "4",
                "readers": [[0, 1], [1, 1]],
                "most_read_by": [0],
                "moves": [
                    {"value": 1, "stopped": False, "covers": covers, "changed": []},
                    {"value": 2, "stopped": False, "covers": covers, "changed": []},
                    {"value": 0, "stopped": stopped, "covers": not stopped, "changed": changed},
                ],
            }
        },
    }


def test_a_later_results_file_takes_the_place_of_each_file_it_names(tmp_path):
    first, later = tmp_path / "first.json", tmp_path / "later.json"
    first.write_text(json.dumps(_doc("python/tests", [[0, "failed"], [1, "failed"]])))
    # The file list as a shell passes it in one argument, space-joined.
    later.write_text(json.dumps(_doc(["test_a.py test_b.py"], [[0, "failed"]])))
    k = cells.merge([first, later])["kOne"]
    assert sorted(c[0] for c in k["moves"]["0"]["changed"]) == ["test_a.py::test_x"]
    assert sum(k["readers"].values()) == 2


def test_a_side_cut_short_claims_a_pass_only_where_every_reader_ran(tmp_path):
    # The end at 0 stopped at its 30th failure; at 1 and 2 only some tests ran.
    f = tmp_path / "r.json"
    f.write_text(json.dumps(_doc("python/tests", [[0, "failed"]], covers=False, stopped=True)))
    verdict, text = cells.cell("kOne", cells.merge([f])["kOne"])
    assert verdict == "pinned"
    assert "passes down to" not in text
    f.write_text(json.dumps(_doc("python/tests", [[0, "failed"]], covers=True, stopped=True)))
    _, text = cells.cell("kOne", cells.merge([f])["kOne"])
    assert "passes down to 1; at 0, at least 1 fails" in text


def test_each_results_file_answers_for_its_own_values_between(tmp_path):
    # The first file walked its stopped side; the later one, for other test
    # files, ran its values between on the tests its ends failed, as the
    # method asks where an end did not stop. Together they know 1 passes.
    first, later = tmp_path / "first.json", tmp_path / "later.json"
    first.write_text(json.dumps(_doc("python/tests", [[0, "failed"]], covers=True, stopped=True)))
    later.write_text(json.dumps(_doc(["test_b.py"], [[1, "failed"]], covers=True, stopped=False)))
    _, text = cells.cell("kOne", cells.merge([first, later])["kOne"])
    assert "passes down to 1; at 0, at least 2 fail" in text


def test_a_count_from_a_run_on_some_of_the_tests_is_a_lower_bound(tmp_path):
    # Past the walk's first failure, a value ran only the tests known to fail
    # at the end, so it can fail more tests than it names.
    doc = _doc("python/tests", [[0, "failed"]], covers=False, stopped=True)
    doc["constants"]["kOne"]["moves"][0]["changed"] = [[1, "failed"]]
    f = tmp_path / "r.json"
    f.write_text(json.dumps(doc))
    _, text = cells.cell("kOne", cells.merge([f])["kOne"])
    assert "at 1, at least 1 fails" in text
