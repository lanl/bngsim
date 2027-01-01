"""Every tuning constant of the integrator has its row in the tolerance table (#2045).

``docs/development/tolerance-table.md`` (#1917) gives each named constant of the
ODE integrator a row: its value and scale, what it guards, how it was set, the
case that first needed it, the test that pins it, and what phase 3 of the
engine refactor (#1781) does with it. #1781's rules ask that no new tuning
constant land without that row and a test that pins it. This file is the
ratchet that keeps the table whole. It fails when:

* a ``constexpr`` constant named ``k…``, of any type, in one of the
  integrator's sources, or in the part of a file the integrator reads
  (``INTEGRATOR_PARTS``), has no row, or has a different number of rows from its
  declarations (``kGolden`` is declared twice, and has a row for each);
* a row names a test that does not exist, or a name that is not a test's (one
  that begins with neither ``test`` nor ``Test``): a ``python/tests`` file, a
  test in it (``file.py::Class::test``, or ``::Class::test`` in the file named
  before it in the row), or a C++ test under ``tests/``
  (``tests/file.cpp::test``);
* a row says **pinned** or **reached only** and its "pinned by" cell names no
  test;
* a row's constant is gone from the integrator's sources and the row is not
  marked removed. A removed constant keeps its row, with ``removed`` in place of
  its line, so the table keeps its history. A row marked removed whose constant
  is still there with no live row of its name is an error too (one of
  ``kGolden``'s two declarations can go, its row marked removed, while the other
  keeps its row);
* a ``constexpr`` constant's row does not say **pinned**, and the constant is not
  one of ``NOT_YET_PINNED``, those no run pins: #2072 moved each constant and
  ran the tests that read it. A new constant needs a test that pins it. The
  list shrinks as tests come to pin its constants, and grows only where a run
  disproves a row's pin, as #2072's runs did;
* a file under ``src/`` or ``include/`` declares a ``constexpr`` constant named
  ``k…`` and is neither one of the integrator's sources nor listed, with its
  reason, as outside them. Phase 3 builds its engine in new files, and a new
  file is not a way around the table.

A row this file cannot read is an error as well: the table is made readable
rather than the reader loosened.

#2045 asks for the ``constexpr`` doubles. The table counts every ``constexpr``
named ``k…``, the counts and caps among them (107 declarations at 1627a15c, 72
of them doubles), so this ratchet does as well: phase 3's numbers include
counts, such as D6's K.

What it cannot see: a row deleted together with its constant leaves nothing to
compare, so that is for review; a parametrized test's id (``[b=0.1]``) is not
checked, only the test it belongs to; and a tuning number not written as a
``constexpr`` named ``k…`` with ``=`` or braces (a ``const``, a macro, a bare
literal, ``constexpr double kX(1.0)``, which reads as a function) is not one
this ratchet counts, as the table's own count does not.

The other two ratchets of #1781, a size cap for new functions and a tracked
trend for file size, are phase 4's (#2068).
"""

from __future__ import annotations

import ast
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _solver_sources import SOLVER_SOURCES  # noqa: E402
from _source_root import bngsim_source_root  # noqa: E402

_FOUND = bngsim_source_root()
if _FOUND is None or not (_FOUND / "src" / "cvode_simulator.cpp").is_file():
    pytest.skip("src/cvode_simulator.cpp is not in this checkout", allow_module_level=True)
ROOT: Path = _FOUND
TABLE = ROOT / "docs" / "development" / "tolerance-table.md"

#: The files whose ``constexpr`` constants named ``k…`` each need a row: the CVODE
#: solver's, phase 3's engine (the crossing record, #2049, is its first file), and
#: the one header whose constant the table lists from outside
#: ``cvode_simulator.cpp``. Each new file of phase 3's engine joins this list.
INTEGRATOR_SOURCES: tuple[str, ...] = (
    *SOLVER_SOURCES,
    "src/crossing_record.hpp",
    "include/bngsim/nonneg_clamp.hpp",
    # The held engine (#2052): its run loop, the integrator interface it is
    # written against, and its plan.
    "src/held_engine.cpp",
    "src/held_engine.hpp",
    "src/held_loop.hpp",
    "src/held_start.cpp",
    "src/held_batch.cpp",
    "src/held_columns_batch.hpp",
    "src/held_columns_batch.cpp",
    "src/held_event_columns.cpp",
    "src/held_event_jump.hpp",
    "src/held_event_jump.cpp",
    "src/held_tied_fires.hpp",
    "src/held_tied_fires.cpp",
    "src/held_order.hpp",
    "src/held_order.cpp",
    "src/held_as_written.hpp",
    "src/held_as_written.cpp",
    "src/held_schedule.hpp",
    "src/held_schedule.cpp",
    "src/held_first_flows.hpp",
    "src/held_first_flows.cpp",
    "src/held_settle.hpp",
    "src/held_settle.cpp",
    "src/held_classify.hpp",
    "src/held_classify.cpp",
    "src/held_surfaces.hpp",
    "src/held_surfaces.cpp",
    "src/held_column_jump.hpp",
    "src/held_column_jump.cpp",
    "src/held_followers.hpp",
    "src/held_followers.cpp",
    "src/held_turn_search.hpp",
    "src/held_turn_search.cpp",
    "src/held_clock.hpp",
    "src/held_clock.cpp",
    "src/held_clock_search.hpp",
    "src/held_clock_search.cpp",
    "src/held_guard.hpp",
    "src/held_guard.cpp",
    "src/integrator.hpp",
    "include/bngsim/held.hpp",
)

#: Files the integrator reads part of, each with the line its part starts at:
#: every ``constexpr`` named ``k…`` from that line to the file's end needs a
#: row, and those above it are outside, but for a name of the part's own
#: (``INTEGRATOR_PART_NAMES``), which needs its row wherever it is declared.
#: The integrator's two difference-quotient Jacobians (``dq_jacobian.hpp``,
#: ``sparse_jacobian.hpp``) read #1002's jump mend from ``fd_jacobian.hpp``
#: (#2150); the file's step rule above it is the steady-state solver's and
#: ``Model.jacobian()``'s.
INTEGRATOR_PARTS: Mapping[str, str] = {
    "include/bngsim/fd_jacobian.hpp": ("// ─── A quotient that steps across a jump (issue #1002)"),
}

#: For each file of ``INTEGRATOR_PARTS``, the names its part's constants take.
INTEGRATOR_PART_NAMES: Mapping[str, str] = {
    "include/bngsim/fd_jacobian.hpp": r"kFdJump\w*",
}

#: Files under ``src/`` and ``include/`` that declare ``constexpr`` constants
#: named ``k…`` and are not the integrator's, each with why.
OUTSIDE_THE_INTEGRATOR: Mapping[str, str] = {
    "src/steady_state.cpp": "the steady-state solver's own criteria",
    "src/ssa_simulator.cpp": "the stochastic simulator's firing guard",
    "src/model.cpp": "the network model's algebraic-loop solve, which every method shares",
    "include/bngsim/types.hpp": "the run clock's origin, which the stochastic simulator reads",
    "include/bngsim/model.hpp": (
        "how many carried marks and event carries the model keeps between runs, "
        "a history's length rather than a decision of the integrator's"
    ),
    "src/lapack_dense_linsol.cpp": (
        "the dense linear solver's BLAS crossover and its bound on the rows it reads "
        "alone: linear algebra, which decides no crossing"
    ),
    "include/bngsim/cc_jit.hpp": "the compiled-code cache's format tag",
    "include/bngsim/mir_jit.hpp": "the MIR compiler's choice of optimization level",
    "include/bngsim/mir_jit_cache.hpp": "the memory the cache of MIR builds keeps by default",
    "src/newton_guard.cpp": (
        "the nonlinear solver's check that a step is solved where a pool runs out (#1630): "
        "it takes the step or gives it back to CVODES, and decides no crossing"
    ),
    "src/_bngsim_core.cpp": "the Python binding's compile-time switches",
    "src/bng2_operators.cpp": "the operator rewriter's sentinel for no position in a text",
    "src/expression.cpp": "the expression parser's sentinels",
    "src/model_builder.cpp": "the model builder's bound on a scan",
    "src/net_file_loader.cpp": "the .net loader's cap on a message's length",
    "src/nfsim_simulator.cpp": "the network-free simulator's message cap and seed range",
    "src/smooth_term.cpp": (
        "the crossing schedule's reading of a smooth function of the time, which places "
        "stops before a run and decides no crossing (docs/development/crossing-schedule.md, "
        "product 3, has how its numbers were set)"
    ),
}

#: The ``constexpr`` constants whose rows do not say **pinned**: moving each one
#: (#2072) failed no test, at any value tried. A new constant is not added here:
#: it lands with a test that pins it. A name leaves once its rows say **pinned**
#: or it is removed, and joins only where a run shows that its row's pin is not one.
NOT_YET_PINNED: frozenset[str] = frozenset(
    {
        "kComovingStateSwitchRelTol",
        "kFirstStepGrowth",
        "kFirstStepRoom",
        "kGolden",
        "kHeldProbeDoublings",
        "kPoleBoxWorth",
        "kSensUnresolvableRelease",
        "kSlidesApart",
        "kStateSwitchHoldAfter",
        "kStateSwitchHoldGradKept",
        "kStateSwitchHoldMaxSpecies",
        "kStateSwitchHoldShare",
        "kStateSwitchHoldStepGap",
        "kStateSwitchResolveHalvings",
        "kStateSwitchResolveRefineShare",
        "kStateSwitchResolveRefinements",
        "kStateSwitchSumRoundoff",
    }
)

# --- reading C++ --------------------------------------------------------------

#: A comment, a string or a character literal, with its encoding prefix. A
#: quote after any other letter or digit is not a literal's: ``1'000`` is a
#: digit separator.
_NOT_CODE = re.compile(
    r"""//[^\n]*
      | /\*.*?\*/
      | (?<!\w)(?:u8|u|U|L)?R"(?P<delim>[^()\\\s"]{0,16})\(.*?\)(?P=delim)"
      | "(?:\\.|[^"\\\n])*"
      | (?<!\w)(?:u8|u|U|L)?'(?:\\.|[^'\\\n])*'
    """,
    re.S | re.X,
)
_K_NAME = re.compile(r"k[A-Z0-9]\w*")
_ATTRIBUTE = re.compile(r"\[\[.*?\]\]", re.S)


@lru_cache(maxsize=256)
def strip_cpp(text: str) -> str:
    """``text`` with its comments and literals blanked, its newlines kept."""
    return _NOT_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def _later_declarators(code: str, start: int) -> list[str]:
    """The names a declaration declares after its first, read from ``start``,
    inside the first declarator, to the declaration's ``;``."""
    names: list[str] = []
    depth = 0
    piece: list[str] | None = None  # None while still in the first declarator
    for i in range(start, len(code)):
        c = code[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if depth == 0 and c in ",;":
            m = re.match(r"\s*([A-Za-z_]\w*)", "".join(piece or []))
            if piece is not None and m:
                names.append(m.group(1))
            if c == ";":
                break
            piece = []
            continue
        if piece is not None:
            piece.append(c)
    return names


def named_constants(code: str) -> list[str]:
    """Each ``constexpr`` constant named ``k…``, of any type, that
    comment-stripped ``code`` declares, a name declared twice listed twice.

    A declaration's head runs from ``constexpr`` to the first ``{``, ``;`` or
    ``(``, or ``=``, ``[`` or ``,`` outside its template's angle brackets, and
    its last word is the first name declared. A ``(`` there first is a
    function, a constructor or ``if constexpr``, none of which is a constant.
    """
    code = _ATTRIBUTE.sub(lambda m: " " * len(m.group()), code)
    found: list[str] = []
    for m in re.finditer(r"\bconstexpr\b", code):
        i, angle = m.end(), 0
        while i < len(code) and code[i] not in "{;(" and not (angle == 0 and code[i] in "=[,"):
            angle += {"<": 1, ">": -1}.get(code[i], 0)
            i += 1
        words = re.findall(r"[A-Za-z_]\w*", code[m.end() : i])
        if i == len(code) or code[i] == "(" or not words:
            continue
        names = [words[-1]] + _later_declarators(code, i)
        found += [name for name in names if _K_NAME.fullmatch(name)]
    return found


# --- reading the table --------------------------------------------------------

_VERDICTS = ("pinned", "reached only", "none")


@dataclass(frozen=True)
class Row:
    line: int  # in the table's file
    kind: str  # "constant" or "variable"
    cells: tuple[str, ...]
    name: str
    removed: bool
    declared_in: str | None  # the file a "constant (file)" row names
    verdict: str | None  # a constant's; None for a variable's
    pinned_col: int | None


def _cells(line: str) -> list[str]:
    """A markdown table row's cells, split at the pipes outside backticks."""
    cells: list[str] = []
    cur: list[str] = []
    in_code = False
    for c in line.strip().removeprefix("|").removesuffix("|"):
        if c == "`":
            in_code = not in_code
        if c == "|" and not in_code:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    cells.append("".join(cur).strip())
    return cells


def read_table(md: str) -> tuple[list[Row], list[str]]:
    """The rows of the table's constant and variable tables, and what in them
    could not be read."""
    rows: list[Row] = []
    problems: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].startswith("|"):
            i += 1
            continue
        end = i
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        header = _cells(lines[i])
        kind = {"constant": "constant", "variable": "variable"}.get(header[0].split(" (")[0])
        if kind is None:
            i = end
            continue
        pinned_col = header.index("pinned by") if kind == "constant" else None
        for k in range(i + 2, end):  # past the header and its rule
            at = f"tolerance-table.md:{k + 1}"
            cells = _cells(lines[k])
            if len(cells) != len(header):
                problems.append(f"{at}: {len(cells)} cells, where its table has {len(header)}")
                continue
            m = re.fullmatch(r"`([A-Za-z_]\w*)`\s*\((.*)\)", cells[0])
            if not m:
                problems.append(
                    f"{at}: the first cell is not `name` (line), `name` (`file`) or "
                    f"`name` (removed …): {cells[0]!r}"
                )
                continue
            name, paren = m.groups()
            removed = paren.startswith("removed")
            in_file = re.fullmatch(r"`((?:src|include)/[^`]+)`", paren)
            if not (removed or in_file or paren[:1].isdigit()):
                problems.append(f"{at}: `{name}` gives no line, file or 'removed': ({paren})")
                continue
            verdict = None
            if pinned_col is not None:
                v = re.match(r"\*\*(pinned|reached only|none)\*\*", cells[pinned_col])
                if not v:
                    problems.append(
                        f"{at}: `{name}`'s 'pinned by' cell does not begin with "
                        + ", ".join(f"**{v}**" for v in _VERDICTS)
                    )
                    continue
                verdict = v.group(1)
            declared_in = in_file.group(1) if in_file else None
            rows.append(
                Row(k + 1, kind, tuple(cells), name, removed, declared_in, verdict, pinned_col)
            )
        i = end
    return rows, problems


# --- the tests a row names ----------------------------------------------------

_PY_REF = re.compile(r"(test_\w+\.py)?((?:::\w+)*)(?:\[[^\]]*\])?")
_CPP_REF = re.compile(r"(tests/\w+\.cpp)((?:::\w+)*)")
_LOOKS_LIKE_A_TEST = re.compile(r"test_|Test|::|tests/\w+\.cpp|[\w/]*\.py::|[\w/]*/test_\w+\.py")


def named_tests(row: Row) -> tuple[list[tuple[int, str, tuple[str, ...]]], list[str]]:
    """The tests ``row`` names, as (cell, file, path inside the file), and the
    spans that read as a test and are not one a reader can find.

    ``::name`` is in the file named before it in the row, at the file's top
    level: a test inside a class is ``::Class::name``.
    """
    refs: list[tuple[int, str, tuple[str, ...]]] = []
    problems: list[str] = []
    current: str | None = None
    for col, cell in enumerate(row.cells):
        for span in re.findall(r"`([^`]+)`", cell):
            ref = _CPP_REF.fullmatch(span) or _PY_REF.fullmatch(span)
            if ref is None or not (ref.group(1) or ref.group(2)):
                if _LOOKS_LIKE_A_TEST.match(span):
                    problems.append(
                        f"tolerance-table.md:{row.line}: `{span}` reads as a test but is not "
                        "`file.py::name`, `::name` or `tests/file.cpp::name`"
                    )
                continue
            if ref.group(1):
                current = ref.group(1)
            elif current is None:
                problems.append(f"tolerance-table.md:{row.line}: `{span}` follows no file")
                continue
            refs.append((col, current, tuple(p for p in ref.group(2).split("::") if p)))
    return refs, problems


@cache
def _python_module(path: Path) -> ast.Module | None:
    return ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else None


def _defined(body: list[ast.stmt], name: str) -> ast.stmt | None:
    for node in body:
        defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        if isinstance(node, defs) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node
    return None


def _resolves(module: ast.Module, parts: tuple[str, ...]) -> bool:
    node: ast.AST = module
    for part in parts:
        if not isinstance(node, (ast.Module, ast.ClassDef)):
            return False
        found = _defined(node.body, part)
        # A method a test class inherits from a class of the same file.
        for base in node.bases if found is None and isinstance(node, ast.ClassDef) else []:
            parent = _defined(module.body, base.id) if isinstance(base, ast.Name) else None
            if isinstance(parent, ast.ClassDef):
                found = found or _defined(parent.body, part)
        if found is None:
            return False
        node = found
    return True


def exists_in_tests(root: Path, file: str, parts: tuple[str, ...]) -> bool:
    if file.endswith(".cpp"):
        path = root / file
        code = strip_cpp(path.read_text(encoding="utf-8")) if path.is_file() else None
        return code is not None and all(re.search(rf"\b{p}\s*\(", code) for p in parts)
    module = _python_module(root / "python" / "tests" / file)
    return module is not None and _resolves(module, parts)


# --- the audit ----------------------------------------------------------------


def audit(
    integrator: Mapping[str, str],
    elsewhere: Mapping[str, str],
    table_md: str,
    *,
    root: Path = ROOT,
    not_yet_pinned: frozenset[str] = NOT_YET_PINNED,
    outside: Mapping[str, str] = OUTSIDE_THE_INTEGRATOR,
    parts: Mapping[str, str] = INTEGRATOR_PARTS,
    part_names: Mapping[str, str] = INTEGRATOR_PART_NAMES,
) -> list[str]:
    """What keeps the table from being whole, a line each; empty when it is.

    ``integrator`` maps each of the integrator's sources, and each file of
    ``parts``, to its text, and ``elsewhere`` every other C or C++ file under
    ``src/`` and ``include/``. Of a file of ``parts`` only what follows its
    line is read.
    """
    rows, problems = read_table(table_md)
    code: dict[str, str] = {}
    for path, text in integrator.items():
        if path in parts:
            start = text.find(parts[path])
            if start < 0:
                problems.append(
                    f"{path} no longer has the line {parts[path]!r}, where the part of it "
                    "the integrator reads starts: mark that part again in INTEGRATOR_PARTS"
                )
                continue
            above = strip_cpp(text[:start])
            text = text[start:]
            # A constant of the part's own name, declared above its line, is its too.
            own = part_names.get(path)
            for name in named_constants(above) if own else []:
                if re.fullmatch(own, name):
                    problems.append(
                        f"`{name}` ({path}) is declared above the line its part starts at: "
                        "declare it in the part, with its row"
                    )
        code[path] = strip_cpp(text)
    declared: dict[str, list[str]] = {}  # name -> the file of each declaration
    for path, text in code.items():
        for name in named_constants(text):
            declared.setdefault(name, []).append(path)
    identifiers = set(re.findall(r"[A-Za-z_]\w*", "\n".join(code.values())))
    constants = [r for r in rows if r.kind == "constant"]
    live = Counter(r.name for r in constants if not r.removed)

    for name, files in sorted(declared.items()):
        where = ", ".join(sorted(set(files)))
        if live[name] == 0:
            problems.append(
                f"`{name}` ({where}) has no row in the tolerance table: give it one, "
                "with the test that pins it"
            )
        elif live[name] != len(files):
            problems.append(
                f"`{name}` is declared {len(files)} times ({where}) and has {live[name]} rows: "
                "a row for each declaration, a removed one marked removed, not deleted"
            )

    for row in constants:
        at = f"tolerance-table.md:{row.line}"
        here = row.name in declared or row.name in identifiers
        if row.removed:
            if here and live[row.name] == 0:
                problems.append(f"{at}: `{row.name}` is marked removed but is still there")
            continue
        if not here:
            problems.append(
                f"{at}: `{row.name}` is in none of the integrator's sources: mark its row "
                "removed, with the PR that removed it, rather than deleting it"
            )
        if row.declared_in and row.declared_in not in code:
            problems.append(
                f"{at}: {row.declared_in} is not one of INTEGRATOR_SOURCES or INTEGRATOR_PARTS"
            )
        elif row.declared_in and not re.search(rf"\b{row.name}\b", code[row.declared_in]):
            problems.append(f"{at}: `{row.name}` is not in {row.declared_in}, which its row names")

    verdicts: dict[str, set[str]] = {}
    for row in constants:
        if not row.removed and row.name in declared:
            verdicts.setdefault(row.name, set()).add(row.verdict or "")
    for name, said in sorted(verdicts.items()):
        if said == {"pinned"} and name in not_yet_pinned:
            problems.append(f"`{name}`'s row says **pinned**: take it out of NOT_YET_PINNED")
        elif said != {"pinned"} and name not in not_yet_pinned:
            shown = " and ".join(sorted(f"**{v}**" for v in said))
            problems.append(
                f"`{name}`'s row says {shown}: a new constant needs a test that pins it"
            )
    for name in sorted(not_yet_pinned - set(verdicts)):
        problems.append(f"`{name}` is in NOT_YET_PINNED but is no live constant: take it out")

    for row in rows:
        if row.removed:
            continue  # its tests may have gone with it
        refs, unreadable = named_tests(row)
        problems += unreadable
        if row.verdict in ("pinned", "reached only") and not any(
            col == row.pinned_col for col, _, _ in refs
        ):
            problems.append(
                f"tolerance-table.md:{row.line}: `{row.name}` is **{row.verdict}** "
                "but its 'pinned by' cell names no test"
            )
        for _, file, parts in refs:
            shown = file + "".join("::" + p for p in parts)
            if parts and not parts[-1].startswith(("test", "Test")):
                problems.append(
                    f"tolerance-table.md:{row.line}: `{row.name}` names `{shown}`, "
                    "which is not a test: a test's name begins with test or Test"
                )
            elif not exists_in_tests(root, file, parts):
                problems.append(
                    f"tolerance-table.md:{row.line}: `{row.name}` names `{shown}`, "
                    "which does not exist"
                )

    for path, text in sorted(elsewhere.items()):
        names = named_constants(strip_cpp(text))
        if names and path not in outside:
            problems.append(
                f"{path} declares {', '.join(f'`{n}`' for n in names)}: add it to "
                "INTEGRATOR_SOURCES, with a row for each, or to OUTSIDE_THE_INTEGRATOR, with why"
            )
    for path in sorted(set(outside) - set(elsewhere)):
        problems.append(
            f"{path} is in OUTSIDE_THE_INTEGRATOR but is no file under src/ or include/"
        )
    return problems


@lru_cache(maxsize=1)
def _tree() -> tuple[dict[str, str], dict[str, str]]:
    integrator = {
        p: (ROOT / p).read_text(encoding="utf-8") for p in (*INTEGRATOR_SOURCES, *INTEGRATOR_PARTS)
    }
    elsewhere = {
        path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
        for top in ("src", "include")
        for path in sorted((ROOT / top).rglob("*"))
        if path.suffix in {".c", ".cpp", ".h", ".hpp"}
        and path.relative_to(ROOT).as_posix() not in integrator
    }
    return integrator, elsewhere


def _audit_with(*, add: str = "", table: str | None = None, **kw) -> list[str]:
    """The audit of the tree as it is, with ``add`` appended to
    ``cvode_simulator.cpp`` and ``table`` for the table's text."""
    integrator, elsewhere = _tree()
    integrator = dict(integrator)
    integrator["src/cvode_simulator.cpp"] += add
    md = TABLE.read_text(encoding="utf-8") if table is None else table
    return audit(integrator, dict(elsewhere, **kw.pop("elsewhere", {})), md, **kw)


def _table_with_row(cells: str) -> str:
    """The table with one more row, after ``kTermEps``'s."""
    md = TABLE.read_text(encoding="utf-8")
    line = next(ln for ln in md.splitlines() if ln.startswith("| `kTermEps` "))
    return md.replace(line, line + "\n" + cells)


def _edited(old: str, new: str) -> str:
    md = TABLE.read_text(encoding="utf-8")
    assert md.count(old) == 1, old
    return md.replace(old, new)


PINS = "`test_ode_step_overflow.py::test_a_far_start_inside_reach_still_returns`"

# --- the tests ----------------------------------------------------------------


def test_every_constant_has_its_row_and_every_test_a_row_names_exists():
    integrator, elsewhere = _tree()
    problems = audit(integrator, elsewhere, TABLE.read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    "added, name",
    [
        ("constexpr double kAddedWithoutARow = 1e-3;", "kAddedWithoutARow"),
        ("static constexpr double kAddedWithoutARow[2] = {1.0, 2.0};", "kAddedWithoutARow"),
        ("void f() { constexpr const double kAddedWithoutARow = 1; }", "kAddedWithoutARow"),
        ("constexpr double kFirstOfTwo = 1.0, kSecondOfTwo = 2.0;", "kSecondOfTwo"),
        ("constexpr double kGolden = 0.6180339887498949;", "kGolden"),
        ("static constexpr int kChatterMost = 8;", "kChatterMost"),
        ("constexpr std::size_t kNewKept{64};", "kNewKept"),
        ("constexpr std::array<double, 2> kNewSteps = {0.8, 1.25};", "kNewSteps"),
        ("constexpr double const kAddedWithoutARow = 1;", "kAddedWithoutARow"),
        ("constexpr [[maybe_unused]] sunrealtype kAddedWithoutARow = 1;", "kAddedWithoutARow"),
        ("constexpr double k2Pi = 6.283185307179586;", "k2Pi"),
    ],
    ids=[
        "a-new-name",
        "an-array-in-a-function",
        "a-const-one",
        "a-second-declarator",
        "a-third-kGolden",
        "a-count",
        "a-size-in-braces",
        "a-std-array",
        "const-after-the-type",
        "an-attribute-and-a-typedef",
        "a-digit-after-the-k",
    ],
)
def test_a_constant_added_without_a_row_fails(added, name):
    problems = _audit_with(add="\n" + added + "\n")
    assert any(p.startswith(f"`{name}`") for p in problems), problems


def test_a_constant_in_a_new_file_of_the_engine_needs_its_row_too():
    integrator, elsewhere = _tree()
    engine = dict(integrator, **{"src/held_engine.cpp": "constexpr double kHeldNew = 1.0;\n"})
    problems = audit(engine, elsewhere, TABLE.read_text(encoding="utf-8"))
    assert problems == [
        "`kHeldNew` (src/held_engine.cpp) has no row in the tolerance table: "
        "give it one, with the test that pins it"
    ]


def test_a_new_file_that_is_neither_the_integrators_nor_outside_it_fails():
    problems = _audit_with(elsewhere={"src/new_solver.cpp": "constexpr double kNewTol = 1e-9;"})
    assert len(problems) == 1 and problems[0].startswith("src/new_solver.cpp declares `kNewTol`")


def test_a_constant_only_in_a_comment_or_a_string_is_not_one():
    added = (
        "\n// constexpr double kOnlyInAComment = 1;\n/* constexpr double kInABlock = 1; */\n"
        'const char *s = "constexpr double kOnlyInAString = 1;";\nint n = 1\'000;\n'
        'auto r = R"x(constexpr double kOnlyInARawString = 1;)x";\n'
        'auto w = LR"(constexpr double kInAWideRawString = 1;)";\n'
        'char32_t c = U\'"\'; const char *t = "constexpr double kAfterAPrefixedQuote = 1;";\n'
    )
    assert _audit_with(add=added) == []


def test_a_function_or_an_if_constexpr_is_not_a_constant():
    added = (
        "\nconstexpr double kHalf(double x) { return x / 2; }\n"
        "static int n = 0, kNotAConstant = 1;\n"
        "constexpr bool operator<(int a) const { return a < 1; }\nint kAfterIt = 2;\n"
        "void g() { if constexpr (kOn) { int kInside = 1, kToo = 2; } }\n"
        "auto f = []() constexpr { return 1; };\n"
    )
    assert _audit_with(add=added) == []


def test_a_declaration_gone_from_a_constant_declared_many_times_fails():
    integrator, elsewhere = _tree()
    lines = integrator["src/cvode_simulator.cpp"].splitlines()
    declared = [i for i, ln in enumerate(lines) if re.search(r"constexpr.*\bkMaxNamed\b", ln)]
    assert len(declared) > 2, declared
    lines[declared[-1]] = re.sub(r"\bconstexpr\b", "const", lines[declared[-1]])
    one_less = dict(integrator, **{"src/cvode_simulator.cpp": "\n".join(lines)})
    problems = audit(one_less, elsewhere, TABLE.read_text(encoding="utf-8"))
    expected = f"`kMaxNamed` is declared {len(declared) - 1} times"
    assert len(problems) == 1 and expected in problems[0], problems


@pytest.mark.parametrize(
    "old, new",
    [
        (
            "`test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_one_cvode_call`",
            "`test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_two_cvode_calls`",
        ),
        (
            "`test_clamp_far_below_zero.py::test_338_carried_to_its_pole_raises_rather_than"
            "_returning_it` (3 cases); every test passes at each value tried up to 5",
            "`test_clamp_far_below_zero_gone.py::test_338_carried_to_its_pole_raises_rather_than"
            "_returning_it` (3 cases); every test passes at each value tried up to 5",
        ),
        (
            "`test_event_sensitivity.py::TestStateDependentTrigger::test_unresolvable_crossing"
            "_rate_refuses_rather_than_dividing`",
            "`test_event_sensitivity.py::test_unresolvable_crossing_rate_refuses_rather_than"
            "_dividing`",
        ),
        (
            "`tests/test_crossing_record.cpp::test_an_exact_zero_with_each_factor_eight_ulps_off"
            "_reads_as_zero`",
            "`tests/test_crossing_record.cpp::test_an_exact_zero_with_each_factor_nine_ulps_off"
            "_reads_as_zero`",
        ),
    ],
    ids=[
        "a-misspelled-test",
        "a-missing-file",
        "a-method-named-as-a-function",
        "a-missing-cpp-test",
    ],
)
def test_a_row_whose_named_test_does_not_exist_fails(old, new):
    problems = _audit_with(table=_edited(old, new))
    assert len(problems) == 1 and problems[0].endswith("which does not exist"), problems


def test_a_removed_constant_keeps_its_row_marked_removed():
    integrator, elsewhere = _tree()
    gone = {
        path: "\n".join(ln for ln in text.splitlines() if "kHeldProbeDoublings" not in ln)
        for path, text in integrator.items()
    }
    md = TABLE.read_text(encoding="utf-8")
    left = audit(gone, elsewhere, md, not_yet_pinned=NOT_YET_PINNED - {"kHeldProbeDoublings"})
    assert (
        len(left) == 1
        and "`kHeldProbeDoublings` is in none of the integrator's sources" in left[0]
    )

    marked = _edited(
        "| `kHeldProbeDoublings` (4026) |", "| `kHeldProbeDoublings` (removed in PR #1) |"
    )
    kept = NOT_YET_PINNED - {"kHeldProbeDoublings"}
    assert audit(gone, elsewhere, marked, not_yet_pinned=kept) == []
    # Marked removed while it is still declared.
    still = audit(integrator, elsewhere, marked, not_yet_pinned=kept)
    assert any("`kHeldProbeDoublings` is marked removed but is still there" in p for p in still)
    # NOT_YET_PINNED lets go of it once it is gone.
    assert any(
        "`kHeldProbeDoublings` is in NOT_YET_PINNED" in p for p in audit(gone, elsewhere, marked)
    )


def test_one_of_two_declarations_removed_keeps_its_row_marked_removed():
    # kGolden is declared twice, a row each. Dropping one declaration and
    # marking its row removed is what the table asks, and passes; a row marked
    # removed while both declarations stay is one row short of them.
    integrator, elsewhere = _tree()
    lines = integrator["src/cvode_simulator.cpp"].splitlines()
    last = max(i for i, ln in enumerate(lines) if "constexpr double kGolden" in ln)
    lines[last] = lines[last].replace("constexpr double kGolden", "const double kGolden")
    one = dict(integrator, **{"src/cvode_simulator.cpp": "\n".join(lines)})
    md = TABLE.read_text(encoding="utf-8")
    assert audit(one, elsewhere, md) == [
        "`kGolden` is declared 1 times (src/cvode_simulator.cpp) and has 2 rows: "
        "a row for each declaration, a removed one marked removed, not deleted"
    ]
    marked = _edited("| `kGolden` (21823, in `run`) |", "| `kGolden` (removed in PR #1) |")
    assert audit(one, elsewhere, marked) == []
    both = audit(integrator, elsewhere, marked)
    assert len(both) == 1 and "is declared 2 times" in both[0], both


def test_a_new_constant_needs_a_test_that_pins_it():
    added = "\nconstexpr double kAddedReached = 1.0;\n"
    cells = (
        "| `kAddedReached` (`src/cvode_simulator.cpp`) | 1 | x | **derived** | x | {} | stays |"
    )
    reached = _table_with_row(cells.format("**reached only**: " + PINS))
    problems = _audit_with(add=added, table=reached)
    assert problems == [
        "`kAddedReached`'s row says **reached only**: a new constant needs a test that pins it"
    ]
    pinned = _table_with_row(cells.format("**pinned** both ways: " + PINS))
    assert _audit_with(add=added, table=pinned) == []
    # A row that says **pinned** names the test that pins it.
    unnamed = _table_with_row(cells.format("**pinned** both ways: the test above"))
    problems = _audit_with(add=added, table=unnamed)
    assert len(problems) == 1 and "names no test" in problems[0], problems


def test_not_yet_pinned_holds_exactly_the_rows_not_pinned():
    problems = _audit_with(not_yet_pinned=NOT_YET_PINNED | {"kFarStartScales", "kNoSuch"})
    assert problems == [
        "`kFarStartScales`'s row says **pinned**: take it out of NOT_YET_PINNED",
        "`kNoSuch` is in NOT_YET_PINNED but is no live constant: take it out",
    ]


@pytest.mark.parametrize(
    "file, says",
    [
        ("src/cvode_simulator.cpp", "`kTermEps` is not in src/cvode_simulator.cpp"),
        ("src/steady_state.cpp", "src/steady_state.cpp is not one of INTEGRATOR_SOURCES"),
    ],
    ids=["a-file-it-is-not-in", "a-file-outside-the-list"],
)
def test_a_row_that_names_the_wrong_file_fails(file, says):
    md = _edited("| `kTermEps` (`src/crossing_record.hpp`) |", f"| `kTermEps` (`{file}`) |")
    problems = _audit_with(table=md)
    assert any(says in p for p in problems), problems


@pytest.mark.parametrize(
    "old, new, says",
    [
        (
            "| 1e6, a time in the model's own units |",
            "| 1e6, a time in the model's own units | x |",
            "cells, where its table has",
        ),
        (
            "| **pinned** against a rise: every test passes at each value tried down to 0; "
            "passes up to 1e25;",
            "| pinned against a rise: every test passes at each value tried down to 0; "
            "passes up to 1e25;",
            "does not begin with",
        ),
        ("| `kFarStartFloor` (230) |", "| kFarStartFloor (230) |", "the first cell is not"),
        (
            "`::test_a_large_species_at_rest_does_not_stretch_the_time_scale`",
            "`test_a_large_species_at_rest_does_not_stretch_the_time_scale`",
            "reads as a test",
        ),
        (
            "`test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_one_cvode_call`",
            "`python/tests/test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_one"
            "_cvode_call`",
            "reads as a test",
        ),
        (
            "`test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_one_cvode_call`",
            "`python/tests/test_ode_step_overflow.py`",
            "reads as a test",
        ),
        (
            "`test_ode_step_overflow.py::test_a_timeout_stops_a_run_inside_one_cvode_call`",
            "`test_ode_step_overflow.py::_net`",
            "which is not a test",
        ),
    ],
    ids=[
        "a-cell-too-many",
        "no-verdict",
        "no-backticked-name",
        "a-bare-test-name",
        "a-path-before-the-file",
        "a-path-before-a-file-alone",
        "a-helper-not-a-test",
    ],
)
def test_a_row_the_reader_cannot_read_fails(old, new, says):
    problems = _audit_with(table=_edited(old, new))
    assert any(says in p for p in problems), problems


def test_a_row_is_read_with_or_without_its_closing_pipe():
    assert _cells("| `a|b` | stays |") == ["`a|b`", "stays"]
    assert _cells("| `a|b` | stays") == ["`a|b`", "stays"]


_MEND = "include/bngsim/fd_jacobian.hpp"


@pytest.mark.parametrize("name", ["kFdJumpSlack", "kTwoSteps"])
def test_a_constant_added_to_the_jump_mend_without_a_row_fails(name):
    # Any name, at the end of fd_jacobian.hpp: inside the part the integrator reads.
    integrator, elsewhere = _tree()
    added = dict(integrator, **{_MEND: integrator[_MEND] + f"\nconstexpr int {name} = 2;\n"})
    assert audit(added, elsewhere, TABLE.read_text(encoding="utf-8")) == [
        f"`{name}` ({_MEND}) has no row in the tolerance table: "
        "give it one, with the test that pins it"
    ]


def test_a_constant_of_the_step_rule_above_the_mend_needs_no_row():
    integrator, elsewhere = _tree()
    text = integrator[_MEND]
    at = text.index(INTEGRATOR_PARTS[_MEND])
    above = text[:at] + "constexpr double kFdNewStepRule = 1e-8;\n" + text[at:]
    md = TABLE.read_text(encoding="utf-8")
    assert audit(dict(integrator, **{_MEND: above}), elsewhere, md) == []


def test_a_constant_of_the_mends_name_above_its_line_fails():
    integrator, elsewhere = _tree()
    text = integrator[_MEND]
    at = text.index(INTEGRATOR_PARTS[_MEND])
    above = text[:at] + "constexpr double kFdJumpSlack = 4.0;\n" + text[at:]
    md = TABLE.read_text(encoding="utf-8")
    assert audit(dict(integrator, **{_MEND: above}), elsewhere, md) == [
        f"`kFdJumpSlack` ({_MEND}) is declared above the line its part starts at: "
        "declare it in the part, with its row"
    ]


def test_the_line_the_mend_starts_at_gone_fails():
    integrator, elsewhere = _tree()
    text = integrator[_MEND].replace(INTEGRATOR_PARTS[_MEND], "// ─── The jump mend")
    md = TABLE.read_text(encoding="utf-8")
    problems = audit(dict(integrator, **{_MEND: text}), elsewhere, md)
    assert any(p.startswith(f"{_MEND} no longer has the line") for p in problems), problems
