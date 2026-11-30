"""The engine reads none of the discontinuity suite's references (#2049).

The suite's closed forms and branch-by-branch reference (``parity_checks/discontinuity``)
judge the engine's crossings, and its ``_branchwise.saltation`` applies the contract's
column jump by its own code. They stay a second opinion only while nothing the engine
runs reads them, and while the tests of the engine's own jump (``tests/test_crossing_record.cpp``)
do not borrow them. The other direction, that no reference imports bngsim, is
``test_discontinuity_references.py::test_no_reference_module_imports_bngsim``.

A file reads the suite where it imports one of its modules, or names its directory in
code: a string, an include or a path. A comment that names it reads nothing.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "parity_checks" / "discontinuity"
ENGINE = ("src", "include", "python/bngsim")
OWN_TESTS = ("tests/test_crossing_record.cpp",)
C_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
#: Where the suite's references are, as code would name them.
DIRECTORY = re.compile(r"parity_checks[/\\.]discontinuity|\bdiscontinuity[/\\]_")


def _suite_modules() -> set[str]:
    names = {p.stem for p in SUITE.glob("*.py")} | {"_cases"}
    return names - {"__init__"}


def _python_reads(source: str, modules: set[str]) -> list[str]:
    """What a Python file reads of the suite: its imports, and its strings past docstrings."""
    tree = ast.parse(source)
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and DIRECTORY.search(node.value)
        ):
            found.append(f"line {node.lineno}: names {node.value!r}")
            continue
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top in modules or name.startswith("parity_checks.discontinuity"):
                found.append(f"line {node.lineno}: imports {name}")
    return found


def _c_reads(source: str, modules: set[str]) -> list[str]:
    """What a C or C++ file reads of the suite, its comments taken out."""
    code = re.sub(r"/\*.*?\*/", " ", source, flags=re.S)
    code = re.sub(r"//[^\n]*", " ", code)
    found = [f"names {m.group(0)!r}" for m in DIRECTORY.finditer(code)]
    for name in sorted(modules):
        if re.search(rf"\b{re.escape(name)}\.py\b", code):
            found.append(f"names {name}.py")
    return found


def _reads(path: Path, modules: set[str]) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in (".py", ".pyi"):
        return _python_reads(text, modules)
    return _c_reads(text, modules)


def _scanned() -> list[Path]:
    files = []
    for top in ENGINE:
        for path in sorted((ROOT / top).rglob("*")):
            if path.is_file() and (path.suffix in C_SUFFIXES or path.suffix in (".py", ".pyi")):
                files.append(path)
    return files + [ROOT / p for p in OWN_TESTS]


def test_no_engine_file_reads_the_suites_references():
    if not SUITE.is_dir() or not (ROOT / "src").is_dir():
        pytest.skip("the C++ sources are not in this checkout (installed package)")
    modules = _suite_modules()
    assert {"_branchwise", "_closed_forms", "_reference"} <= modules
    files = _scanned()
    assert sum(p.suffix == ".py" for p in files) > 50
    assert sum(p.suffix in C_SUFFIXES for p in files) > 20
    offenders = {str(p.relative_to(ROOT)): hits for p in files if (hits := _reads(p, modules))}
    assert offenders == {}


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".py", "from _branchwise import saltation\n"),
        (".py", "import _closed_forms as cf\n"),
        (".py", "import parity_checks.discontinuity._branchwise\n"),
        (".py", "from parity_checks.discontinuity import _reference\n"),
        (".py", "import sys\nsys.path.insert(0, 'parity_checks/discontinuity')\n"),
        (".cpp", '#include "../parity_checks/discontinuity/ref.hpp"\n'),
        (".cpp", 'auto f = fopen("parity_checks/discontinuity/_frozen.py", "r");\n'),
    ],
)
def test_the_scan_sees_a_read(tmp_path, suffix, source):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    assert _reads(path, _suite_modules())


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".py", '"""Judged by parity_checks/discontinuity/_branchwise.py."""\n'),
        (".py", "# parity_checks/discontinuity holds the cases\nx = 1\n"),
        (".py", "from ._case import thing\n"),  # a relative import is the package's own
        (".cpp", "// checked by parity_checks/discontinuity's slide cases\nint x;\n"),
        (".cpp", "/* see _branchwise.py */ int y;\n"),
    ],
)
def test_the_scan_passes_a_mention(tmp_path, suffix, source):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    assert _reads(path, _suite_modules()) == []
