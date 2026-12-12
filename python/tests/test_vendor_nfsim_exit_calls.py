"""``vendor_nfsim.py --verify-clean`` counts the exit() calls left in NFsim (GH #519).

NFsim reports most errors by printing a message and calling ``exit(1)``, which
ends the Python process bngsim runs in. The exit-to-exception carries turn the
calls a model can reach into throws. Upstream keeps adding calls: 168 at
``1a54f387``, 174 at our base ``9b00d42`` and 183 at ``4041fbd``, over the
files vendored here. A refresh copies upstream's files
byte for byte, so a new call arrives silently, and the byte-match tripwire,
which compares the tree with what the carries produce, cannot see it.
``EXIT_CALL_COUNTS`` pins the count in each file, and ``--verify-clean`` fails
when one moves.

The count has to ignore comments and string literals. nauty's sources say
"call exit(1)" in comments, and NFsim prints messages that name the call. So
the counting rules are tested on snippets here, beside the pin on the real tree
and the wiring into ``run_verify_clean``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_NFSIM = REPO_ROOT / "scripts" / "vendor_nfsim.py"

pytestmark = pytest.mark.skipif(
    not VENDOR_NFSIM.exists(),
    reason="scripts/ is not in this checkout (installed package)",
)


@pytest.fixture(scope="module")
def vendor() -> types.ModuleType:
    name = "_vendor_nfsim_exit_calls_under_test"
    spec = importlib.util.spec_from_file_location(name, VENDOR_NFSIM)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[name]
        raise
    return mod


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_the_vendored_tree_holds_the_calls_the_table_counts(vendor) -> None:
    assert vendor.verify_exit_call_counts() == []
    # The pin is not empty, so the check above compared something.
    assert sum(vendor.EXIT_CALL_COUNTS.values()) == 100


@pytest.mark.parametrize(
    ("source", "calls"),
    [
        ("exit(1);", 1),
        ("if (bad) { exit (1); }", 1),
        ("std::exit(2);", 1),
        ("_exit(1); on_exit(f, 0); quick_exit(0); my_exit(1);", 0),
        ("// exit(1)\n", 0),
        ("/* exit(1)\n   exit(1) */ x = 1;", 0),
        ('cout << "call exit(1)" << endl;', 0),
        ('cout << "a \\" exit(1) b";', 0),
        ("char q = '\"'; exit(1);", 1),
        ("char s = '\\''; exit(1);", 1),
        ('s = "//"; exit(1);', 1),
        ('s = "/*"; exit(1); t = "*/";', 1),
        ("x = a / b; exit(1);", 1),
        # An apostrophe outside a literal opens one that ends with its line,
        # so the call on the next line still counts.
        ("#warning don't\nexit(1);", 1),
    ],
)
def test_counting_skips_comments_and_literals(vendor, tmp_path, source, calls) -> None:
    root = _tree(tmp_path, {"src/a.cpp": source})
    assert sum(len(v) for v in vendor.exit_call_lines(root).values()) == calls


def test_a_call_is_reported_at_its_line(vendor, tmp_path) -> None:
    source = "/* one\n   two */\nint f() {\n  exit(1);\n}\n// exit(1)\nvoid g() { exit(2); }\n"
    root = _tree(tmp_path, {"src/NFcore/a.cpp": source})
    assert vendor.exit_call_lines(root) == {"src/NFcore/a.cpp": [4, 7]}


def test_only_c_and_cpp_sources_are_read(vendor, tmp_path) -> None:
    root = _tree(
        tmp_path,
        {
            "src/a.hh": "exit(1);",
            "src/b.c": "exit(1);",
            "src/notes.txt": "exit(1);",
            "src/CMakeLists.txt": "exit(1)",
            "CMakeLists.txt": "exit(1)",
        },
    )
    assert vendor.exit_call_lines(root) == {"src/a.hh": [1], "src/b.c": [1]}


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"src/a.cpp": "exit(1);\nexit(1);"}, "src/a.cpp: 2 exit() calls (line 1, 2); "),
        ({"src/a.cpp": ""}, "src/a.cpp: 0 exit() calls; EXIT_CALL_COUNTS says 1"),
        (
            {"src/a.cpp": "exit(1);", "src/b.cpp": "\nexit(1);"},
            "src/b.cpp: 1 exit() calls (line 2); EXIT_CALL_COUNTS says 0",
        ),
    ],
    ids=["a call added", "a call gone", "a call in a new file"],
)
def test_a_count_that_moves_either_way_is_reported(
    vendor, tmp_path, monkeypatch, files, message
) -> None:
    monkeypatch.setattr(vendor, "EXIT_CALL_COUNTS", {"src/a.cpp": 1})
    root = _tree(tmp_path, files)
    problems = vendor.verify_exit_call_counts(root)
    assert len(problems) == 1
    assert problems[0].startswith(message)


@pytest.mark.parametrize("extra_call", [False, True])
def test_verify_clean_fails_on_a_new_call(
    vendor, tmp_path, monkeypatch, capsys, extra_call
) -> None:
    """The check runs inside ``--verify-clean``; the matching tree is the control."""
    tree = _tree(
        tmp_path / "vendored", {"src/a.cpp": "exit(1);" + ("exit(2);" if extra_call else "")}
    )
    export = tmp_path / "export"
    export.mkdir()
    monkeypatch.setattr(vendor, "BNGSIM_ROOT", tmp_path)
    monkeypatch.setattr(vendor, "VENDOR_DIR", tree)
    monkeypatch.setattr(vendor, "EXIT_CALL_COUNTS", {"src/a.cpp": 1})
    monkeypatch.setattr(vendor, "resolve_ref", lambda repo, ref: (ref, "0" * 40))
    monkeypatch.setattr(vendor, "export_nfsim_tree", lambda repo, commit, dest: export)
    monkeypatch.setattr(vendor, "compare_trees", lambda expected, actual: [])
    monkeypatch.setattr(vendor, "verify_carry_queue_matches_patches", lambda: [])
    monkeypatch.setattr(vendor, "patch_series_files", lambda: [])
    args = argparse.Namespace(nfsim_repo=tmp_path, ref="bngsim/vendor", strict=False)

    status = vendor.run_verify_clean(args)

    err = capsys.readouterr().err
    if extra_call:
        assert status == 1
        assert "exit() CALLS CHANGED" in err
        assert "src/a.cpp: 2 exit() calls (line 1, 1); EXIT_CALL_COUNTS says 1" in err
    else:
        assert status == 0, err
