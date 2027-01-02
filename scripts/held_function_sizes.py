"""How long each function of the held engine is, and which are over the limit (#2428).

``python scripts/held_function_sizes.py`` lists every function and lambda of the
held engine that is longer than ``LIMIT`` lines of code, and exits 1 if one is
over it without being in ``OVER_THE_LIMIT``, or if a number there is out of date.
``--all`` lists every function. ``python/tests/test_held_function_sizes.py`` runs
the same check on every pull request.

Which functions are counted: all in the files of ``HELD_FILES``, and those named after
the engine in any other. A file that has code of the engine and is in no list fails the
check, so a function that moves is still counted.
A file is known for the engine's by its names: a Python function without ``held`` in its
name, moved alone to a file outside the lists, is the one that would go unseen.

What is counted: the lines of a function that hold code, from its first line to
its closing brace. Blank lines, comments and docstrings are free, so explaining a
step costs nothing. A lambda or a nested function has a size of its own and also
counts in the function around it, so a long function does not get shorter by being
cut into lambdas.

``OVER_THE_LIMIT`` held the functions that were over the limit when it was set, each
with its size, and #2428 emptied it. Split a function that grows over the limit; do
not add it there. For a function that is in the list the number only goes down: when
a change makes it shorter, the check asks for the new number, and at the limit it
leaves the list.

The C++ is read as text, without a compiler. The reader knows comments, strings,
raw strings and preprocessor branches, tells a function's braces from a class's, a
loop's and an initializer's, and stops with an error on a file whose brackets do not
match, rather than count half of it.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import io
import re
import sys
import tokenize
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

#: The most lines of code a function of the held engine may have.
LIMIT = 100

#: The files that are the held engine's from end to end.
HELD_FILES: tuple[str, ...] = (
    "include/bngsim/held.hpp",
    "src/crossing_record.hpp",
    "src/held_as_written.cpp",
    "src/held_as_written.hpp",
    "src/held_batch.cpp",
    "src/held_column_jump.cpp",
    "src/held_column_jump.hpp",
    "src/held_classify.cpp",
    "src/held_classify.hpp",
    "src/held_columns.cpp",
    "src/held_columns.hpp",
    "src/held_columns_batch.cpp",
    "src/held_columns_batch.hpp",
    "src/held_columns_host.cpp",
    "src/held_columns_host.hpp",
    "src/held_comparisons.cpp",
    "src/held_comparisons.hpp",
    "src/held_crossing_sides.cpp",
    "src/held_crossing_sides.hpp",
    "src/held_ends.cpp",
    "src/held_ends.hpp",
    "src/held_engine.cpp",
    "src/held_engine.hpp",
    "src/held_event_columns.cpp",
    "src/held_event_jump.cpp",
    "src/held_event_jump.hpp",
    "src/held_event_start.cpp",
    "src/held_events.cpp",
    "src/held_events.hpp",
    "src/held_execution.hpp",
    "src/held_firing.cpp",
    "src/held_firing.hpp",
    "src/held_first_flows.cpp",
    "src/held_first_flows.hpp",
    "src/held_flags.cpp",
    "src/held_flags.hpp",
    "src/held_followers.cpp",
    "src/held_followers.hpp",
    "src/held_clock.cpp",
    "src/held_clock.hpp",
    "src/held_clock_search.cpp",
    "src/held_clock_search.hpp",
    "src/held_guard.cpp",
    "src/held_guard.hpp",
    "src/held_replay.cpp",
    "src/held_replay.hpp",
    "src/held_host.cpp",
    "src/held_host.hpp",
    "src/held_hypot_corner.cpp",
    "src/held_hypot_corner.hpp",
    "src/held_integrator.cpp",
    "src/held_integrator.hpp",
    "src/held_loop.hpp",
    "src/held_march.cpp",
    "src/held_march.hpp",
    "src/held_normal.cpp",
    "src/held_normal.hpp",
    "src/held_order.cpp",
    "src/held_order.hpp",
    "src/held_pending_events.cpp",
    "src/held_pending_events.hpp",
    "src/held_repeat_guard.cpp",
    "src/held_repeat_guard.hpp",
    "src/held_resting_reads.cpp",
    "src/held_resting_reads.hpp",
    "src/held_roots.cpp",
    "src/held_roots.hpp",
    "src/held_run.cpp",
    "src/held_run_parts.hpp",
    "src/held_schedule.cpp",
    "src/held_schedule.hpp",
    "src/held_screen.cpp",
    "src/held_screen.hpp",
    "src/held_settle.cpp",
    "src/held_settle.hpp",
    "src/held_size_jumps.cpp",
    "src/held_size_jumps.hpp",
    "src/held_slid_triggers.cpp",
    "src/held_slid_triggers.hpp",
    "src/held_slides.cpp",
    "src/held_slides.hpp",
    "src/held_start.cpp",
    "src/held_strict_twins.cpp",
    "src/held_strict_twins.hpp",
    "src/held_surfaces.cpp",
    "src/held_surfaces.hpp",
    "src/held_tied_fires.cpp",
    "src/held_tied_fires.hpp",
    "src/held_timers.cpp",
    "src/held_timers.hpp",
    "src/held_triggers.cpp",
    "src/held_triggers.hpp",
    "src/held_turn_search.cpp",
    "src/held_turn_search.hpp",
    "src/held_turns.cpp",
    "src/held_turns.hpp",
    "src/integrator.hpp",
    "python/bngsim/_held.py",
    "python/bngsim/_held_engine.py",
    "python/bngsim/_held_plan.py",
    "python/bngsim/_held_replan.py",
    "python/bngsim/_held_roots.py",
    "python/bngsim/_held_timers.py",
)

#: What code of the held engine is written with. A file that uses one of these names is
#: in a list here, so that code which moves to a new file is still counted.
_ITS_NAMES = re.compile(
    r"\bheld::|\bnamespace\s+(?:\w+\s*::\s*)*held\b|\bHeld[A-Z]\w*|\brun_held\w*"
)

#: The files that use those names for something else: they declare the engine's entry
#: points, bind its types to Python or call it.
ONLY_CALL_IT: tuple[str, ...] = (
    "include/bngsim/model.hpp",
    "include/bngsim/simulator.hpp",
    "src/_bngsim_core.cpp",
    "src/cvode_impl.hpp",
    "src/cvode_simulator.cpp",
    "src/model.cpp",
    "python/bngsim/_diffrax_solver.py",
    "python/bngsim/_model.py",
    "python/bngsim/_simulator.py",
)

#: A function whose name, or whose class's, is like this is the held engine's in any file.
_A_HELD_NAME = re.compile(r"Held[A-Z]\w*|held|held_\w+|run_held\w*")

#: The functions that are over the limit, with their size: by file, then by name.
#: Numbers only go down, and a name leaves once it is under the limit. Nothing is
#: added.
OVER_THE_LIMIT: Mapping[str, Mapping[str, int]] = {}


# ── Reading C++ ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Function:
    """A function or lambda: its name with the scopes around it, its first and last
    line, and how many lines of code lie between them."""

    file: str
    name: str
    first: int
    last: int
    code: int


class UnreadableSource(ValueError):
    """The text of a file is not what this reader can follow."""


_RAW = re.compile(r'(?:u8|u|U|L)?R"([^()\\\s]{0,16})\(')
_WORD = re.compile(r"[A-Za-z_]\w*")
_TOKEN = re.compile(r"[A-Za-z_]\w*|\d(?:[\w.']|(?<=[eEpP])[+-])*|::|->|&&|\|\||[<>=!]=|\S")

_CONTROL = frozenset({"if", "for", "while", "switch", "do", "else", "try", "catch"})
_SCOPES = frozenset({"namespace", "class", "struct", "union", "enum", "extern"})
_BEFORE_A_SCOPE = frozenset({"inline", "typedef", "static", "const", "constexpr", "export"})
#: Words that take a parenthesis without being the name of a function.
_NOT_A_NAME = frozenset(
    {"alignas", "decltype", "noexcept", "requires", "explicit", "sizeof", "__attribute__"}
    | {"__declspec", "throw", "return", "typeid", "static_assert"}
)


def _spaces(text: str) -> str:
    """``text`` with everything but its line breaks blanked."""
    return re.sub(r"[^\n]", " ", text)


def _in_a_number(text: str, i: int) -> bool:
    """Whether the ``'`` at ``i`` parts the digits of a number, as in ``1'000``. After a
    letter that is no digit's it opens a character: ``L'{'``."""
    j = i
    while j and (text[j - 1].isalnum() or text[j - 1] in "_'."):
        j -= 1
    return text[j:i][:1].isdigit()


def blank_cpp(text: str, file: str = "") -> str:
    """The text with its comments, and the insides of its strings, turned to spaces.
    Its length and its line breaks stay as they are."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            while j < n and text[j - 1] == "\\":  # the comment goes on
                k = text.find("\n", j + 1)
                j = n if k < 0 else k
            out.append(_spaces(text[i:j]))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise UnreadableSource(f"{file}: a comment that does not end")
            out.append(_spaces(text[i : j + 2]))
            i = j + 2
        elif c in "uULR" and not (i and (text[i - 1].isalnum() or text[i - 1] == "_")):
            raw = _RAW.match(text, i)
            if raw is None:
                out.append(c)
                i += 1
                continue
            end = text.find(f'){raw.group(1)}"', raw.end())
            if end < 0:
                raise UnreadableSource(f"{file}: a raw string that does not end")
            j = end + len(raw.group(1)) + 2
            out.append('"' + _spaces(text[i + 1 : j - 1]) + '"')
            i = j
        elif c == '"' or (c == "'" and not _in_a_number(text, i)):
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\n":
                    line = text.count("\n", 0, i) + 1
                    raise UnreadableSource(f"{file}:{line}: a string that does not end")
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                raise UnreadableSource(f"{file}: a string that does not end")
            out.append(c + _spaces(text[i + 1 : j]) + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _one_branch(blanked: str, file: str) -> str:
    """The text a brace matcher can follow: no directives, and of each ``#if`` only its
    first branch, since the branches may each open or close the same brace."""
    out: list[str] = []
    dropping: list[bool] = []
    goes_on = False
    for line in blanked.split("\n"):
        word = re.match(r"\s*#\s*(\w*)", line)
        if goes_on or word:
            name = word.group(1) if word and not goes_on else ""
            if name in ("if", "ifdef", "ifndef"):
                dropping.append(False)
            elif name in ("else", "elif", "elifdef", "elifndef"):
                if not dropping:
                    raise UnreadableSource(f"{file}: #{name} with no #if")
                dropping[-1] = True
            elif name == "endif":
                if not dropping:
                    raise UnreadableSource(f"{file}: #endif with no #if")
                dropping.pop()
            goes_on = line.rstrip().endswith("\\")
            out.append(" " * len(line))
        else:
            out.append(" " * len(line) if any(dropping) else line)
    if dropping:
        raise UnreadableSource(f"{file}: an #if that does not end")
    return "\n".join(out)


@dataclass
class _Open:
    """An open bracket: what it opens, and the statement it interrupts."""

    bracket: str
    kind: str = "group"  # group, block, scope, function or initializer
    name: str = ""
    start: int = 0
    head: list[tuple[str, int]] = field(default_factory=list)


def _skip_template(head: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """``head`` without a leading ``template <...>``."""
    while head and head[0][0] == "template":
        depth, k = 0, 1
        while k < len(head):
            depth += {"<": 1, ">": -1}.get(head[k][0], 0)
            k += 1
            if depth == 0:
                break
        head = head[k:]
    return head


def _lambda_at(head: list[tuple[str, int]]) -> int | None:
    """Where the introducer of the lambda whose body follows ``head`` is, if one does."""
    for k in range(len(head) - 1, -1, -1):
        word = head[k][0]
        if word in ("=", "return", ","):
            return None
        if word != "[]":
            continue
        before = head[k - 1][0] if k else ""
        if before in (")", "()", "[]", "]") or (_WORD.fullmatch(before) and before != "return"):
            return None  # a subscript, or an array
        after = head[k + 1][0] if k + 1 < len(head) else "()"
        return k if after in ("()", "mutable", "noexcept", "->", "constexpr") else None
    return None


def _may_follow_parameters(words: list[str]) -> bool:
    """Whether ``words`` can stand between a function's parameters and its body. If not,
    the parameters are the arguments of a call: ``g(x), Pair{1}``."""
    if words and words[0] in ("&", "&&"):
        return words[1:2] in ([], ["noexcept"], ["override"], ["final"], ["requires"], ["->"])
    return not words or words[0] in ("->", ":", "[]") or _WORD.fullmatch(words[0]) is not None


def _function_name(head: list[tuple[str, int]]) -> str | None:
    """The name of the function whose body follows ``head``, if one does."""
    words = [w for w, _ in _skip_template(head)]
    if "operator" in words:
        k = words.index("operator")
        rest = words[k + 1 :]
        name = "operator" + (rest[0] if rest else "")
        return name if "()" in rest else None
    for k, word in enumerate(words):
        if word == "=":
            return None
        if word != "()" or k == 0:
            continue
        name = words[k - 1]
        if not _WORD.fullmatch(name) or name in _NOT_A_NAME:
            continue
        j = k - 1
        if j and words[j - 1] == "~":
            name, j = "~" + name, j - 1
        while j >= 2 and words[j - 1] == "::" and _WORD.fullmatch(words[j - 2]):
            name, j = f"{words[j - 2]}::{name}", j - 2
        # In a constructor's list of initializers, `member{value}` is no body, and nor is
        # `Base<int>{value}`.
        if ":" in words[k:] and (_WORD.fullmatch(words[-1]) or words[-1] == ">"):
            return None
        return name if _may_follow_parameters(words[k + 1 :]) else None
    return None


def _opens(head: list[tuple[str, int]], pos: int) -> tuple[str, str, int]:
    """What the ``{`` at ``pos`` after ``head`` opens: its kind, its name and its start."""
    if not head:
        return "block", "", pos
    k = _lambda_at(head)
    if k is not None:
        named = k >= 2 and head[k - 1][0] == "=" and _WORD.fullmatch(head[k - 2][0])
        return "function", head[k - 2][0] if named else "<lambda>", head[k][1]
    if head[0][0] in _CONTROL:
        return "block", "", pos
    if head[-1][0] in (",", ":", "?") or any(w in ("?", "return") for w, _ in head):
        return "initializer", "", pos  # a value in an expression: `f(a, g(b), {})`
    plain = _skip_template(head)
    while plain and plain[0][0] in _BEFORE_A_SCOPE:
        plain = plain[1:]
    words = [w for w, _ in plain]
    if words and words[0] in _SCOPES and "()" not in words and "=" not in words:
        names = []
        for word in words[1:]:
            if word in (":", "final"):
                break
            if _WORD.fullmatch(word) and word not in ("class", "struct"):
                names.append(word)
        return "scope", "" if words[0] in ("namespace", "extern") else "::".join(names), pos
    name = _function_name(head)
    if name is not None:
        return "function", name, head[0][1]
    return "initializer", "", pos


def _is_label(head: list[tuple[str, int]]) -> bool:
    """Whether a ``:`` after ``head`` ends a ``case``, a ``default`` or an access label."""
    words = [w for w, _ in head]
    return words[:1] in (["case"], ["default"]) or words in (
        ["public"],
        ["private"],
        ["protected"],
    )


def cpp_functions(text: str, file: str = "") -> list[Function]:
    """Every function and lambda of C++ ``text``, in the order their bodies end."""
    blanked = blank_cpp(text, file)
    starts = [0] + [m.end() for m in re.finditer("\n", blanked)]
    has_code = [bool(line.strip()) for line in blanked.split("\n")]

    def line_of(pos: int) -> int:
        return bisect.bisect_right(starts, pos)

    out: list[Function] = []
    stack: list[_Open] = []
    head: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for m in _TOKEN.finditer(_one_branch(blanked, file)):
        word, pos = m.group(), m.start()
        if word in ("(", "["):
            stack.append(_Open(word, start=pos, head=head))
            head = []
        elif word == "{":
            kind, name, start = _opens(head, pos)
            stack.append(_Open(word, kind, name, start, head))
            head = []
        elif word in pairs:
            if not stack or stack[-1].bracket != pairs[word]:
                raise UnreadableSource(f"{file}:{line_of(pos)}: a {word!r} that closes nothing")
            top = stack.pop()
            if word != "}":
                head = [*top.head, (top.bracket + word, top.start)]
                continue
            if top.kind == "function":
                first, last = line_of(top.start), line_of(pos)
                around = [o.name for o in stack if o.kind in ("scope", "function") and o.name]
                out.append(
                    Function(
                        file,
                        "::".join([*around, top.name]),
                        first,
                        last,
                        sum(has_code[first - 1 : last]),
                    )
                )
            # An initializer or a lambda is part of the statement it stands in.
            goes_on = top.kind == "initializer" or _lambda_at(top.head) is not None
            head = [*top.head, ("{}", top.start)] if goes_on else []
        elif word == ";" or (word == ":" and _is_label(head)):
            head = []
        else:
            head.append((word, pos))
    if stack:
        raise UnreadableSource(
            f"{file}:{line_of(stack[-1].start)}: a {stack[-1].bracket!r} that nothing closes"
        )
    return out


# ── Reading Python ───────────────────────────────────────────────────────────


def python_functions(text: str, file: str = "") -> list[Function]:
    """Every ``def`` of Python ``text``."""
    has_code = [False] * (text.count("\n") + 2)
    layout = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
    }
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type not in layout:
            for line in range(token.start[0], token.end[0] + 1):
                has_code[line - 1] = True
    out: list[Function] = []
    defs = (ast.FunctionDef, ast.AsyncFunctionDef)

    def docstrings(node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, (*defs, ast.ClassDef)) and ast.get_docstring(child) is not None:
                doc = child.body[0]
                for line in range(doc.lineno, (doc.end_lineno or doc.lineno) + 1):
                    has_code[line - 1] = False

    def walk(node: ast.AST, around: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            inside = around
            if isinstance(child, (*defs, ast.ClassDef)):
                inside = (*around, child.name)
            if isinstance(child, defs):
                last = child.end_lineno or child.lineno
                code = sum(has_code[child.lineno - 1 : last])
                out.append(Function(file, ".".join(inside), child.lineno, last, code))
            walk(child, inside)

    tree = ast.parse(text)
    docstrings(tree)
    walk(tree, ())
    return out


# ── The held engine's functions, and the check ───────────────────────────────


def _sources(root: Path) -> dict[str, str]:
    """The text of every source file of the checkout at ``root``, by its path there."""
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for folder, ending in (("include", "*.h*"), ("src", "*.[ch]*"), ("python/bngsim", "*.py"))
        for path in sorted((root / folder).rglob(ending))
    }


def held_functions(root: Path) -> list[Function]:
    """Every function and lambda of the held engine in the checkout at ``root``: all in
    ``HELD_FILES``, and those named after it anywhere else."""
    sources = _sources(root)
    out: list[Function] = []
    for file in sorted({*sources, *HELD_FILES}):
        if file not in sources:
            raise UnreadableSource(f"{file} is gone; take it out of the lists of files")
        text = sources[file]
        if file not in HELD_FILES and not _ITS_NAMES.search(text) and "held_" not in text:
            continue
        functions = (python_functions if file.endswith(".py") else cpp_functions)(text, file)
        out += [
            f
            for f in functions
            if file in HELD_FILES
            or any(_A_HELD_NAME.fullmatch(part) for part in re.split(r"::|\.", f.name))
        ]
    return out


def unlisted_files(root: Path) -> list[str]:
    """The files that are named after the held engine, or written with its types, and are
    in none of the lists above."""
    out = []
    for file, text in _sources(root).items():
        if "held" not in file and not _ITS_NAMES.search(text):
            continue  # not even in a comment
        if file.endswith(".py"):
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            code = " ".join(t.string for t in tokens if t.type == tokenize.NAME)
        else:
            code = blank_cpp(text, file)
        if "held" in file or _ITS_NAMES.search(code):
            out.append(file)
    return sorted(set(out) - {*HELD_FILES, *ONLY_CALL_IT})


def problems(
    functions: Iterable[Function],
    listed: Mapping[str, Mapping[str, int]],
    limit: int = LIMIT,
) -> list[str]:
    """What is wrong with the sizes of ``functions``, a sentence each. ``listed`` holds
    those allowed over ``limit``."""
    over: dict[tuple[str, str], list[Function]] = defaultdict(list)
    seen: dict[tuple[str, str], int] = {}
    for f in functions:
        key = (f.file, f.name)
        seen[key] = max(seen.get(key, 0), f.code)
        if f.code > limit:
            over[key].append(f)
    out = []
    for key, fs in sorted(over.items()):
        file, name = key
        allowed = listed.get(file, {}).get(name)
        for k, f in enumerate(sorted(fs, key=lambda f: -f.code)):
            at = f"{file}:{f.first}: {name}"
            if allowed is None or k > 0:  # a second function of a listed name is new
                out.append(
                    f"{at} has {f.code} lines of code, and a function of the held engine may "
                    f"have {limit}. Split it into functions that each do one step."
                )
            elif f.code > allowed:
                out.append(
                    f"{at} grew from {allowed} lines of code to {f.code}. It is over the limit "
                    f"of {limit} already, so it may only get shorter."
                )
            elif f.code < allowed:
                out.append(
                    f"{at} is down to {f.code} lines of code. Lower its number in "
                    f"OVER_THE_LIMIT from {allowed}, so that it stays down."
                )
    for file, names in sorted(listed.items()):
        for name in sorted(names):
            if (file, name) not in over:
                now = seen.get((file, name))
                state = (
                    "is not among the functions counted. If it was split or removed, take"
                    if now is None
                    else f"is down to {now} lines of code. Take"
                )
                out.append(
                    f"{file}: {name} {state} it out of OVER_THE_LIMIT."
                    + (" If it moved, its new place needs an entry." if now is None else "")
                )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--all", action="store_true", help="list every function, not only the long")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args(argv)
    functions = held_functions(args.root)
    over = [f for f in functions if f.code > LIMIT]
    for f in sorted(functions if args.all else over, key=lambda f: (-f.code, f.file, f.first)):
        print(f"{f.code:6d}  {f.file}:{f.first}  {f.name}")
    found = problems(functions, OVER_THE_LIMIT)
    found += [
        f"{file} has code of the held engine, by its name or the types it uses, and is not "
        "in HELD_FILES, so its functions are not counted. Add it, or if it only calls the "
        "engine, add it to ONLY_CALL_IT."
        for file in unlisted_files(args.root)
    ]
    print(f"{len(functions)} functions, {len(over)} over {LIMIT} lines of code")
    for problem in found:
        print("PROBLEM", problem)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
