"""The engine reads none of the discontinuity suite's references (#2049).

The suite's closed forms and branch-by-branch reference (``parity_checks/discontinuity``)
judge the engine's crossings, and its ``_branchwise.saltation`` applies the contract's
column jump by its own code. They stay a second opinion only while nothing the engine runs
reads them. The other direction, that no reference imports bngsim, is
``test_discontinuity_references.py::test_no_reference_module_imports_bngsim``.

A file reads the suite where it imports ``parity_checks``, imports one of the suite's
modules by its own top-level name (as the suite's scripts do, from their own directory) or
one of its distinctive modules from anywhere, or names in code the suite's directory or one
of its modules' files: a string, an include, a path built from pieces. A comment or a
docstring that names them reads nothing, and neither does a name of the engine's own that
happens to be ``discontinuity`` or one of the suite's generic module names (``_case``,
``_judge``): phase 3's engine may well have a ``discontinuity`` module. The engine's own
tests of the jump (``tests/test_crossing_record.cpp``) are held to the same rule.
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
#: The suite's directory, as a path or a dotted name would spell it from the engine: through
#: parity_checks, or one level up from a sibling directory, and its AMICI records.
DIRECTORY = re.compile(
    r"parity_checks[/\\.]discontinuity|(?:^|[/\\])\.\.[/\\]discontinuity[/\\]|amici-verdicts"
)
#: A path's piece that names the suite's tree on its own, as os.path.join would take it.
PIECES = {"parity_checks"}
#: Suite modules too generic in name to flag where a string merely equals one; they are
#: flagged where imported, or named as a file.
GENERIC = {"_case", "_cases", "_judge", "_sweep", "_draws", "_attribute", "_amici"}
#: C and C++ string and character literals, kept, and comments, taken out.
C_TOKENS = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)


def _suite_modules() -> set[str]:
    """The suite's module names that no engine file shares (``bngsim.convert._frozen`` does)."""
    names = ({p.stem for p in SUITE.glob("*.py")} | {"_cases"}) - {"__init__"}
    engine = {p.stem for top in ENGINE for p in (ROOT / top).rglob("*") if p.is_file()}
    return names - engine


def _names_the_suite(text: str, modules: set[str]) -> bool:
    if DIRECTORY.search(text) or text in PIECES or text in modules - GENERIC:
        return True
    return any(re.search(rf"(?:^|[/\\]){re.escape(m)}\.py\b", text) for m in modules)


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
            for alias in node.names:
                parts = alias.name.split(".")
                through = any(
                    a == "discontinuity" and b in modules
                    for a, b in zip(parts, parts[1:], strict=False)
                )
                if parts[0] == "parity_checks" or parts[0] in modules or through:
                    found.append(f"line {node.lineno}: imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = module.split(".") if module else []
            names = {alias.name for alias in node.names}
            if node.level == 0 and parts and (parts[0] == "parity_checks" or parts[0] in modules):
                found.append(f"line {node.lineno}: imports from {module}")
            elif names & (modules - GENERIC | PIECES) or (
                parts and parts[-1] == "discontinuity" and names & modules
            ):
                found.append(f"line {node.lineno}: imports {sorted(names)} from {module}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and _names_the_suite(node.value, modules)
        ):
            found.append(f"line {node.lineno}: names {node.value!r}")
    return found


def _c_reads(source: str, modules: set[str]) -> list[str]:
    """What a C or C++ file reads of the suite: its includes and literals, comments out."""
    found = []
    for m in C_TOKENS.finditer(source):
        token = m.group(0)
        if token[0] in "\"'" and _names_the_suite(token[1:-1], modules):
            found.append(f"names {token}")
    code = C_TOKENS.sub(lambda m: m.group(0) if m.group(0)[0] in "\"'" else " ", source)
    for m in re.finditer(r"#\s*include\s*<([^>\n]*)>", code):
        if _names_the_suite(m.group(1), modules):
            found.append(f"includes <{m.group(1)}>")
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
        (".py", "from parity_checks import discontinuity\n"),
        (".py", "import parity_checks\nx = parity_checks.discontinuity\n"),
        (".py", "from ..discontinuity import _branchwise\n"),
        (".py", "from .. import parity_checks\n"),
        (".py", "import importlib\nm = importlib.import_module('_reference')\n"),
        (".py", "import importlib\nm = importlib.import_module('discontinuity_run')\n"),
        (".py", "from ..discontinuity import _reference\n"),
        (".py", "from discontinuity import _case\n"),
        (".py", "import discontinuity._branchwise\n"),
        (".py", "import runpy\nrunpy.run_path(SUITE_DIR + '/_reference.py')\n"),
        (".cpp", 'auto f = fopen("_reference.py", "r");\n'),
        (".py", "import importlib\nm = importlib.import_module('_branchwise')\n"),
        (".py", "import os\np = os.path.join('parity_checks', 'discontinuity', 'x')\n"),
        (".py", "import sys\nsys.path.insert(0, 'parity_checks/discontinuity')\n"),
        (".py", "f = open('../discontinuity/amici-verdicts/x.json')\n"),
        (".cpp", '#include "../parity_checks/discontinuity/ref.hpp"\n'),
        (".cpp", "#include <parity_checks/discontinuity/ref.hpp>\n"),
        (".cpp", 'auto f = fopen("parity_checks/discontinuity/_frozen.py", "r");\n'),
        (".cpp", 'const char *u = "http://x"; auto f = fopen("../discontinuity/x.json", "r");\n'),
        (".cpp", 'auto f = fopen("_branchwise.py", "r");\n'),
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
        (".py", "msg = 'a discontinuity trigger at t'\n"),
        (".py", "kinds = {'discontinuity': 1}\n__all__ = ['_judge']\n"),
        (".py", "x = getattr(obj, '_case')\n"),
        (".py", "from .discontinuity import locate\n"),
        (".py", "from bngsim.discontinuity import locate\n"),
        (".cpp", 'const char *k = "discontinuity";\n'),
        (".cpp", "// checked by parity_checks/discontinuity's slide cases\nint x;\n"),
        (".cpp", "/* see _branchwise.py */ int y;\n"),
        (".cpp", 'throw std::runtime_error("a discontinuity trigger failed"); // _frozen.py\n'),
    ],
)
def test_the_scan_passes_a_mention(tmp_path, suffix, source):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    assert _reads(path, _suite_modules()) == []
