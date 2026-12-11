"""Every test sanitizers.yml deselects is a test that exists.

sanitizers.yml leaves some tests out of the ASan + UBSan run by node id: the
ones that time themselves against a cap, which the slower build fails on the
slowdown alone, and a few that cannot run under ASan at all. pytest takes a
``--deselect`` id that names no test without a word and runs the suite as if it
were not there. Four entries were written without the class their test is a
method of, so those four tests ran every night, and a test that is renamed or
moved into a class drops out of the list the same way.

The ids are checked against the test files' syntax trees, which needs no
collection and runs wherever the suite does. That reads top-level tests and the
methods written in a top-level ``Test*`` class, which is every entry's shape; an
inherited method or a nested class is refused, loudly.

An entry may name one parameter set (``test_x[case-1]``), to leave out the one
long case of a test and keep the rest. Such an id is made at collection, and a
misspelt one deselects nothing as quietly as a missing class does, so those
entries' tests are collected here and each id is looked for among them.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ci_workflow import TESTS_DIR, WORKFLOWS, strip_comments  # noqa: E402

_WORKFLOW = WORKFLOWS / "sanitizers.yml"

pytestmark = pytest.mark.skipif(
    not _WORKFLOW.is_file(), reason=".github/workflows/sanitizers.yml not in this checkout"
)


def _deselected(text: str) -> list[str]:
    """The lines of the workflow's ``DESELECT: |`` block, as the run step reads
    them: a ``#`` line inside a YAML literal block is content, not a comment,
    and the step would hand it to pytest as an id."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == "DESELECT: |"]
    assert len(starts) == 1, f"expected one DESELECT block, found {len(starts)}"
    indent = len(lines[starts[0]]) - len(lines[starts[0]].lstrip())
    entries = []
    for line in lines[starts[0] + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        if line.strip():
            entries.append(line.strip())
    return entries


def _node_ids(path: Path) -> set[str]:
    """The node ids pytest gives a file's tests, without the file and without a
    parameter set: ``test_name`` or ``TestClass::test_name``."""
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def tests_of(body: list[ast.stmt]) -> list[str]:
        return [n.name for n in body if isinstance(n, functions) and n.name.startswith("test")]

    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set(tests_of(tree.body))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            found.update(f"{node.name}::{name}" for name in tests_of(node.body))
    return found


def _why_not_a_test(
    entry: str, tests_dir: Path, listed: frozenset[str] = frozenset()
) -> str | None:
    """Why ``entry`` deselects nothing, or more than it names, or None when it
    names a test. ``listed`` is the whole list: a second test the entry takes
    with it by its prefix is no fault where that test is listed too."""
    filename, sep, rest = entry.partition("::")
    if not sep or not rest:
        return "names a file, not a test (the list holds node ids)"
    path = tests_dir / filename
    if not path.is_file():
        return f"{filename} is not a file of python/tests"
    ids = _node_ids(path)
    # A parameter set's id starts at the first bracket and may hold more.
    name, bracket, parameters = rest.partition("[")
    if bracket:
        if not parameters.endswith("]") or parameters == "]":
            return "has a bracket and no parameter set's id inside a closing one"
        if name in ids:
            # Whether the set exists is the collection's to say
            # (test_every_deselected_parameter_set_is_collected).
            return None
    if name in ids:
        # pytest deselects every id that starts with the entry.
        also = sorted(
            i for i in ids if i != name and i.startswith(name) and f"{filename}::{i}" not in listed
        )
        if also:
            return f"also deselects {filename}::{also[0]}, whose id starts with it"
        return None
    inside = sorted(i for i in ids if i.endswith("::" + name))
    if inside:
        return f"is a method: write {filename}::{inside[0]}"
    return f"{filename} has no test {name}"


def test_every_deselected_id_names_a_test():
    entries = _deselected(_WORKFLOW.read_text(encoding="utf-8"))
    assert len(entries) >= 20, entries  # the block was read, not an empty one
    listed = frozenset(entries)
    wrong = {e: why for e in entries if (why := _why_not_a_test(e, TESTS_DIR, listed))}
    assert not wrong, "sanitizers.yml deselects ids that name no test:\n" + "\n".join(
        f"  {e}: {why}" for e, why in wrong.items()
    )


def _parameter_sets(entries: list[str]) -> list[str]:
    return [e for e in entries if "[" in e.partition("::")[2]]


def _collected(tests: list[str], tests_dir: Path, *more: str) -> tuple[set[str], str]:
    """The node ids pytest collects for ``tests`` (ids relative to
    ``tests_dir``), relative to it as the entries are, and what pytest said.

    Every shard's, in one process, and printed one id a line whatever the
    caller's options: ``-o addopts=`` drops pyproject's ``-v`` and keeps its
    import mode, which is what lets an installed bngsim be the one imported."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("BNGSIM_TEST_SHARD", "PYTEST_ADDOPTS") and not k.startswith("PYTEST_XDIST")
    }
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + ["-p", "no:xdist", "-o", "addopts=--import-mode=importlib", *more, *tests],
        cwd=tests_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    said = done.stdout + done.stderr
    # 0: collected; 5: nothing collected, which the caller's assertion reports.
    assert done.returncode in (0, 5), said[-3000:]
    ids = set()
    for line in done.stdout.splitlines():
        path, sep, rest = line.strip().partition("::")
        if sep:  # the path is from pytest's rootdir, wherever that is
            ids.add(path.rsplit("/", 1)[-1] + sep + rest)
    return ids, said


def test_every_deselected_parameter_set_is_collected():
    entries = _parameter_sets(_deselected(_WORKFLOW.read_text(encoding="utf-8")))
    if not entries:
        return
    tests = sorted({e.partition("[")[0] for e in entries})
    collected, said = _collected(tests, TESTS_DIR)
    missing = [e for e in entries if e not in collected]
    assert not missing, (
        "sanitizers.yml deselects parameter sets pytest does not collect:\n"
        + "\n".join(f"  {e}" for e in missing)
        + "\n"
        + said[-2000:]
    )


def test_a_parameter_set_that_does_not_exist_is_not_collected(tmp_path):
    """The check above can fail: a set's id that is misspelt is not among the
    ids collected, and one that is right is."""
    (tmp_path / "test_mod.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize('case', ['a[s=0.0]|b', 'c'])\n"
        "def test_cases(case):\n    pass\n",
        encoding="utf-8",
    )
    collected, said = _collected(["test_mod.py::test_cases"], tmp_path)
    assert "test_mod.py::test_cases[a[s=0.0]|b]" in collected, said
    assert "test_mod.py::test_cases[c]" in collected, said
    assert "test_mod.py::test_cases[d]" not in collected


def test_the_k_expression_still_leaves_tests_out():
    """The run step leaves a second set out by a ``-k`` expression, which
    matches nothing as quietly as a wrong id once its tests are renamed. It is
    read off the workflow and given to a collection of the file it names: it
    must take tests out, and leave some in."""
    text = strip_comments(_WORKFLOW.read_text(encoding="utf-8"))
    (expression,) = re.findall(r'^\s+-k "([^"]+)" \\$', text, flags=re.M)
    files = sorted(
        set(re.findall(r"\btest_\w+", expression)) & {p.stem for p in TESTS_DIR.glob("test_*.py")}
    )
    assert files, expression  # the expression names a file of python/tests
    tests = [f"{name}.py" for name in files]
    every, said = _collected(tests, TESTS_DIR)
    kept, _ = _collected(tests, TESTS_DIR, "-k", expression)
    assert every, said
    assert kept < every, (expression, len(kept), len(every))
    assert kept, expression


def test_an_entry_may_take_a_listed_test_with_it(tmp_path):
    """pytest deselects every id an entry is the start of. That is refused
    where the second test is not meant to go, and no fault where it is listed."""
    (tmp_path / "test_mod.py").write_text(
        "def test_short():\n    pass\n\ndef test_short_and_more():\n    pass\n", encoding="utf-8"
    )
    both = frozenset({"test_mod.py::test_short", "test_mod.py::test_short_and_more"})
    assert _why_not_a_test("test_mod.py::test_short", tmp_path, both) is None
    alone = frozenset({"test_mod.py::test_short"})
    assert _why_not_a_test("test_mod.py::test_short", tmp_path, alone) is not None


def test_no_id_is_deselected_twice():
    entries = _deselected(_WORKFLOW.read_text(encoding="utf-8"))
    assert len(entries) == len(set(entries)), sorted(e for e in entries if entries.count(e) > 1)


def test_the_run_step_deselects_each_entry_under_python_tests():
    """The ids are relative to python/tests; the step that reads them is what
    puts that in front, and what this module resolves them against."""
    text = strip_comments(_WORKFLOW.read_text(encoding="utf-8"))
    assert 'deselect+=(--deselect "python/tests/$t")' in text
    assert '<<< "$DESELECT"' in text
    assert '"${deselect[@]}"' in text


@pytest.mark.parametrize(
    ("entry", "why"),
    [
        ("test_mod.py::test_plain", None),
        ("test_mod.py::TestGroup::test_inside", None),
        ("test_mod.py::test_plain[a-1]", None),  # whether the set exists: by collection
        ("test_mod.py::test_plain[a[s=0.0]|b]", None),
        ("test_mod.py::TestGroup::test_inside[a-1]", None),
        (
            "test_mod.py::test_plain[",
            "has a bracket and no parameter set's id inside a closing one",
        ),
        (
            "test_mod.py::test_plain[]",
            "has a bracket and no parameter set's id inside a closing one",
        ),
        ("test_mod.py::test_gone[a-1]", "test_mod.py has no test test_gone"),
        (
            "test_mod.py::test_inside[a-1]",
            "is a method: write test_mod.py::TestGroup::test_inside",
        ),
        (
            "test_mod.py::test_pla",
            "test_mod.py has no test test_pla",
        ),
        (
            "test_mod.py::test_short",
            "also deselects test_mod.py::test_short_and_more, whose id starts with it",
        ),
        ("test_mod.py::test_short_and_more", None),
        ("test_mod.py::test_inside", "is a method: write test_mod.py::TestGroup::test_inside"),
        ("test_mod.py::TestGroup::test_plain", "test_mod.py has no test TestGroup::test_plain"),
        ("test_mod.py::test_gone", "test_mod.py has no test test_gone"),
        ("test_mod.py::helper", "test_mod.py has no test helper"),
        ("test_mod.py", "names a file, not a test (the list holds node ids)"),
        ("test_other.py::test_plain", "test_other.py is not a file of python/tests"),
    ],
)
def test_the_check_tells_a_test_from_an_id_that_names_none(tmp_path, entry, why):
    (tmp_path / "test_mod.py").write_text(
        "def helper():\n    pass\n\n"
        "def test_plain():\n    pass\n\n"
        "def test_short():\n    pass\n\n"
        "def test_short_and_more():\n    pass\n\n"
        "class TestGroup:\n"
        "    def test_inside(self):\n        pass\n\n"
        "class Helper:\n"
        "    def test_not_collected(self):\n        pass\n",
        encoding="utf-8",
    )
    assert _why_not_a_test(entry, tmp_path) == why


def test_the_block_reader_stops_at_the_blocks_end():
    text = (
        "        env:\n"
        "          DESELECT: |\n"
        "            test_a.py::test_one\n"
        "            # a note\n"
        "\n"
        "            test_b.py::TestC::test_two\n"
        "        run: |\n"
        "          test_not_an_entry.py::test_x\n"
    )
    assert _deselected(text) == ["test_a.py::test_one", "# a note", "test_b.py::TestC::test_two"]


def test_a_line_that_is_no_id_is_refused(tmp_path):
    """An entry 'commented out' inside the block still reaches pytest."""
    assert _why_not_a_test("# test_a.py::test_one", tmp_path) is not None
    assert _why_not_a_test("# a note", tmp_path) is not None


def test_the_matrix_runs_every_shard_the_variable_names():
    """The job runs shards 1..n and hands conftest ``k/n`` with the same n. With
    a matrix of two beside ``/3``, both jobs pass and a third of the suite never
    runs under the sanitizers. test_ci_shards.py holds python-tests.yml to this."""
    text = strip_comments(_WORKFLOW.read_text(encoding="utf-8"))
    (matrix,) = re.findall(r"^\s+shard: \[([0-9, ]+)\]\s*$", text, flags=re.M)
    shards = [int(k) for k in matrix.split(",")]
    (n,) = re.findall(r"BNGSIM_TEST_SHARD: \$\{\{ matrix\.shard \}\}/(\d+)\s*$", text, flags=re.M)
    assert shards == list(range(1, int(n) + 1)), (shards, n)
    (named,) = re.findall(
        r"^\s+name: Python suite .* \$\{\{ matrix\.shard \}\}/(\d+)\s*$", text, re.M
    )
    assert named == n
