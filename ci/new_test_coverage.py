#!/usr/bin/env python3
"""Warn when a pull request adds a test file that no check on it runs (#1764).

    python3 ci/new_test_coverage.py --reports DIR --base SHA [--head SHA]

Several workflows run a hand-picked list of test files, and only when certain
paths change: mir.yml, windows-klu.yml, windows-nfsim.yml, windows-tail.yml.
The python-tests legs build without some of what those have (MIR, KLU on
Windows, MSVC), so the tests for it skip there. A test file a pull request adds
is on none of those lists unless someone edits the workflow, so a file that
only does real work under one of them skips in python-tests, runs nowhere else,
and every check is green. Review caught one such MIR check on #1359.

This reads the JUnit reports every python-tests leg wrote, and, for each test
file the change adds, asks two things:

* Did every test in it skip on every leg? A file not collected at all counts:
  nothing in it ran. A file with any test that ran is left alone; partly
  skipped files are out of scope.
* Does another workflow that runs on this pull request run it? A workflow runs
  on it when its ``on: pull_request`` trigger fires for the files the change
  touches (its ``paths:`` or ``paths-ignore:`` filter, read in order, ``!``
  entries included). It runs the file when one of its pytest commands names
  it, by a glob, a directory (one a shell glob expands to included) or as
  written, or runs the whole of python/tests, and no ``--deselect``/``--ignore``
  argument of that same command leaves it out: each command is a pytest run of
  its own, and a line may hold several (``a && b``). One after ``||`` runs only
  where the one before it fails, and one that only reports (``--collect-only``)
  runs no test, so neither counts. forced-jit.yml and sanitizers.yml run the
  whole suite nightly, and on a pull request only when their own files change.

What a text read cannot settle never counts as running the file: a pytest
argument that is a shell variable or array or a matrix value, a ``-k``/``-m``
expression, a trigger filter this does not read (``branches:``, or ``types:``
without ``synchronize``), a trigger written as a flow mapping
(``pull_request: {...}``). The warning names such a workflow as one it could not
read. Dispatch inputs (``inputs.pytest_args``, and an env var set from one) are
empty on a pull request, so they are read as nothing.

A file that skipped everywhere and that no running workflow runs gets a
``::warning::``. So does one that only a list runs, where that workflow runs on
this pull request for its other changes and its paths filter does not match the
file: the next change to the file alone would run it nowhere. A warning, not a
failure: a new file may skip everywhere for a reason (a quarantine, an optional
dependency no leg installs). Nothing here fails the job: a missing or
unreadable report is itself a warning, and so is a ``git diff`` that fails.

Stdlib only, like the rest of ci/, plus ``git`` for the changed files.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import posixpath
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_file_counts import Counts, count_reports  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

#: The workflow whose legs' reports are read; its own pytest commands run the
#: whole suite, so they name nothing.
SUITE_WORKFLOW = "python-tests.yml"

#: A shard's artifact directory: ``python-tests-log-<leg>-<shard>``.
SHARD_DIR = re.compile(r"^python-tests-log-(?P<leg>.+)-(?P<shard>\d+)$")

#: pytest options whose argument is a path or node id it does not run.
_EXCLUDING = frozenset({"--deselect", "--ignore", "--ignore-glob"})
#: pytest's (and xdist's) one-letter options that take an argument, joined to
#: them (``-kfoo``) or the next word. ``-k`` and ``-m`` narrow the run by an
#: expression this does not evaluate.
_SHORT_TAKES_ARG = "kmrpcoWn"
#: Other pytest options that take a separate argument, which is not a test path.
_TAKES_ARG = frozenset(
    {"--rootdir", "--confcutdir", "--basetemp", "--junitxml"}
    | {"--dist", "--tb", "--durations", "--maxfail", "--max-worker-restart", "--cov"}
    | {"--cov-report", "--override-ini", "--config-file", "--log-file", "--import-mode"}
    # A path each, which is no test path: ``.`` or ``python`` after one is not
    # the suite.
    | {"--junit-xml", "--rsyncdir", "--cov-config"}
)
#: pytest options with which it runs no test, whatever else the command names:
#: it reports and stops. ``-h`` and ``-V`` are read with the one-letter options.
_RUNS_NONE = frozenset(
    {"--version", "--help", "--fixtures", "--funcargs", "--fixtures-per-test", "--markers"}
    | {"--co", "--collect-only", "--collectonly", "--setup-plan", "--setup-only", "--cache-show"}
)
#: pyproject.toml's ``testpaths`` (a test pins it): what pytest runs when its
#: command names no path.
_TESTPATHS = ("python/tests",)
#: bash's operators between words, longest first: what ends a command, and the
#: redirects.
_OPERATOR = re.compile(r"&>>|<<<|&>|>>|<<|<>|<&|>&|>\||&&|\|\||\|&|[;&|<>]")
#: Commands that print their arguments: a pytest command after one is not run.
_PRINTS = frozenset({"echo", "printf"})

#: pytest's default ``python_files`` (pyproject.toml sets none; a test pins it).
_TEST_FILE = re.compile(r"^python/tests/(?:.+/)?(?:test_[^/]*|[^/]*_test)\.py$")

#: Characters of GitHub's filter patterns this does not read as GitHub does:
#: ``?`` is zero or one of the character before it there (one character to
#: bash), ``+`` is one or more of it, and ``[...]`` is a class. A filter that
#: uses one is not evaluated: a ``?`` read as bash reads it can say a workflow
#: runs on a change it does not run on.
_FILTER_UNREAD = re.compile(r"[?+\[\]]")
#: A ``[...]`` class of a shell glob. A ``]`` right after the ``[`` (or after the
#: ``!`` or ``^`` that negates it) is one of its characters.
_CLASS = re.compile(r"\[[!^]?\]?[^]/]*\]")

#: A ``${{ ... }}`` expression.
_EXPR = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
#: A glob character or brace in quotes or after a backslash is one bash leaves as
#: it is. Such a character is held as a stand-in, so that ``_GLOB`` and ``_BRACES``
#: find only those bash expands; :func:`_literal` gives back the word pytest receives.
_GLOB = re.compile(r"[*?[]")
_BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")
_STAND_INS = "\ue000\ue001\ue002\ue003"
_HIDE = str.maketrans("*?[{", _STAND_INS)
_SHOW = str.maketrans(_STAND_INS, "*?[{")
#: An ``--ignore`` path in ``Workflow.excluded``. pytest leaves it out only where
#: it finds it walking down a directory it was given, as with ``--ignore-glob``.
_IGNORE = "ignore:"
#: A ``--deselect`` argument in ``Workflow.excluded``, as written: pytest leaves
#: out each test whose node id starts with it, wherever the test came from.
_PREFIX = "prefix:"
#: An ``--ignore-glob`` pattern in ``Workflow.excluded``: pytest matches it with
#: fnmatch, whose ``*`` and ``?`` cross directories and whose ``[...]`` is a class.
_FNMATCH = "fnmatch:"
#: A dispatch input: empty on a pull request.
_INPUT = re.compile(r"^(?:github\.event\.)?inputs\.[\w-]+$")


def glob_re(pattern: str) -> re.Pattern[str]:
    """A path glob: ``*`` and ``?`` stay within one directory, ``**`` crosses
    directories, as GitHub reads ``*`` and ``**`` in a paths filter: ``**/``
    where a path part starts is any number of directories, none included. A
    pytest argument reaches it with ``**`` already read as ``*``, as bash
    without globstar reads it. ``[...]`` is bash's class. GitHub's other filter
    characters, its own ``[...]`` among them, are not read here (see
    :data:`_FILTER_UNREAD`)."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i) and (i == 0 or pattern[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        elif cls := _CLASS.match(pattern, i):
            # Asked of fnmatch character by character, so that a range bash
            # takes for empty (``[9-1]``) is empty here too, not an error.
            one = cls[0].replace("[^", "[!", 1)
            held = [
                c for c in map(chr, range(32, 127)) if c != "/" and fnmatch.fnmatchcase(c, one)
            ]
            out.append(f"[{re.escape(''.join(held))}]" if held else r"(?!)")
            i = cls.end()
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def matches(path: str, pattern: str) -> bool:
    return bool(glob_re(pattern).match(path))


# --- the workflows ----------------------------------------------------------


@dataclass
class Workflow:
    """What one workflow other than python-tests runs, as far as its text says."""

    name: str
    selectors: list[str] = field(default_factory=list)  # globs over file paths
    node_ids: list[str] = field(default_factory=list)  # files a node id names
    whole: bool = False  # a command runs the whole of python/tests
    #: Named directories above python/tests (``.``, ``python``): walked from there.
    above: list[str] = field(default_factory=list)
    #: A command passes ``--keep-duplicates``: pytest keeps every path it is
    #: given, so a named path under a named directory is not dropped.
    keep_duplicates: bool = False
    excluded: list[str] = field(default_factory=list)  # --deselect/--ignore files
    unreadable: list[str] = field(default_factory=list)  # why its commands are unknown
    #: Whether it runs on this pull request: True, False, or None (cannot tell).
    fires: bool | None = None
    why_not: str = ""  # why it does not (or may not) run on this pull request
    #: The workflow file's text, when it was read from one.
    text: str | None = field(default=None, repr=False)
    #: Each pytest command, read into a Workflow of its own. The fields above
    #: pool every command's; whether a file runs is asked of each command apart, as
    #: each is a pytest run of its own (one built by hand, with none, is one).
    commands: list[Workflow] = field(default_factory=list, repr=False)

    def names(self, path: str) -> bool:
        """A command names ``path``, or a directory that holds it."""
        return path in self.node_ids or any(
            matches(path, g) or _named_dirs(path, g) for g in self.selectors
        )

    def runs(self, path: str) -> bool:
        """It runs on the pull request, its commands read in full, and one runs ``path``."""
        if self.fires is not True or self.unreadable:
            return False
        # One command's --deselect, --ignore, named directories and
        # --keep-duplicates say nothing of what another runs.
        return any(c._runs(path) for c in self.commands or [self])

    def _runs(self, path: str) -> bool:
        """This one command runs ``path``."""
        if any(_deselects(path, g) for g in self.excluded):
            return False
        named = path in self.node_ids or any(
            not g.endswith("/**") and matches(path, g) for g in self.selectors
        )
        roots = list(self.above) + (["python/tests"] if self.whole else [])
        roots += [d for g in self.selectors for d in _named_dirs(path, g)]
        if not roots or (named and self.keep_duplicates):
            # pytest collects a path it is given even where --ignore or
            # --ignore-glob matches it.
            return path in self.node_ids or any(matches(path, g) for g in self.selectors)
        # They leave out what pytest finds walking down a directory it was
        # given, below that directory. A path given as well that lies under
        # that directory is dropped as a duplicate of it (pytest 9), so they
        # apply to it like the rest; of two directories, the outer is walked.
        outer = min(roots, key=len)
        return not any(_ignores(path, outer, g) for g in self.excluded)

    def fires_for(self, path: str) -> bool:
        """Its trigger fires for a change to ``path`` alone (true where no
        workflow text was read, so there is no trigger to ask). Asked only of a
        workflow that runs on this pull request, whose trigger was read."""
        return self.text is None or fires_on(self.text, [path])[0] is True


def _named_dirs(path: str, selector: str) -> list[str]:
    """The directories holding ``path`` that ``selector`` names: one written as
    a directory (``d/**``), or each one a shell glob expands to (``su?``,
    ``s*``), which pytest walks as it walks one written out."""
    selector = selector.removesuffix("/**")
    return [path[:k] for k in range(len(path)) if path[k] == "/" and matches(path[:k], selector)]


def _may_reach_suite(path: str) -> bool:
    """``path``, a test path, is python, python/tests or under it, or is a shell
    glob whose first two parts can expand to them (``pyth*``, ``python/te*/sub``,
    ``*/tests``)."""
    if path.startswith("python/tests"):
        return True
    parts = zip(("python", "tests"), path.split("/"), strict=False)
    return all(matches(n, p) for n, p in parts)


def _deselects(path: str, entry: str) -> bool:
    """``entry``, of ``Workflow.excluded``, is a ``--deselect`` that leaves ``path`` out."""
    # Every node id of the file starts with ``path::``.
    return entry.startswith(_PREFIX) and (path + "::").startswith(entry[len(_PREFIX) :])


def _ignores(path: str, root: str, entry: str) -> bool:
    """``entry``, an ``--ignore`` or ``--ignore-glob`` entry of ``Workflow.excluded``,
    leaves ``path`` out of a walk down the directory ``root``. pytest asks it of
    each directory on the way down as well, so one that matches a directory
    leaves out everything under it; ``root`` itself, a path it was given, is
    not asked."""
    parts = path.split("/")
    below = 0 if root == "." else len(root.split("/"))
    tops = ["/".join(parts[:k]) for k in range(below + 1, len(parts) + 1)]
    if entry.startswith(_FNMATCH):
        pattern = entry[len(_FNMATCH) :]
        return any(fnmatch.fnmatchcase(top, pattern) for top in tops)
    return entry.startswith(_IGNORE) and entry[len(_IGNORE) :] in tops


def _strip_comments(text: str) -> str:
    """Whole-line ``#`` comments dropped: these files explain themselves in
    comments that name the very files being looked for."""
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def _unfold(lines: list[str]) -> list[str]:
    """Each folded block (``run: >``) as YAML folds it: its lines joined with
    spaces, and a blank one a line's end."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        out.append(lines[i])
        i += 1
        head = re.match(r"(\s*(?:-\s+)?)run:\s*>[-+\d]*\s*(?:#.*)?$", out[-1])
        if not head:
            continue
        folded: list[list[str]] = [[]]
        while i < len(lines) and re.match(rf"\s{{{len(head[1]) + 1}}}|\s*$", lines[i]):
            if lines[i].strip():
                folded[-1].append(lines[i].strip())
            else:
                folded.append([])
            i += 1
        out += [" ".join(part) for part in folded]
    return out


def pytest_commands(text: str) -> list[str]:
    """Each line of a workflow that holds a pytest command, continuation lines joined."""
    lines = _unfold(_strip_comments(text).splitlines())
    out: list[str] = []
    for i, line in enumerate(lines):
        # ``python -m pytest``, or ``pytest`` as the line's first word: not a
        # step name or an input's description that mentions pytest.
        if not re.search(r"-m\s+pytest\b|^\s*(?:-\s*run:\s*)?pytest(?:\s|$)", line):
            continue
        block = [line]
        while block[-1].rstrip().endswith("\\") and i + len(block) < len(lines):
            block.append(lines[i + len(block)])
        out.append(" ".join(ln.rstrip().rstrip("\\") for ln in block))
    return out


def dispatch_env(text: str) -> set[str]:
    """Env vars the workflow sets from a dispatch input: empty on a pull request."""
    pat = r"^\s*(\w+):\s*\$\{\{\s*(?:github\.event\.)?inputs\.[\w-]+\s*\}\}\s*$"
    return set(re.findall(pat, text, re.M))


def _selector(path: str) -> str:
    """A path argument as a glob over file paths: a file or glob as written, a
    directory, or a glob's directories (``su?/``), as everything under it."""
    if path.endswith("/"):
        return f"{path}**"
    if path.endswith(".py") or _GLOB.search(path):
        return path
    return f"{path}/**"


class _Operator(str):
    """A word of a shell line that is one of bash's operators. A ``";"`` in
    quotes is a word like any other."""


def _literal(word: str) -> str:
    """``word`` as pytest receives it where bash expands nothing in it."""
    return word.translate(_SHOW)


def _shell_words(line: str) -> list[str]:
    """``line`` split into words and operators as bash splits it, quotes read
    and a comment dropped. Raises ``ValueError`` on an unclosed quote."""
    out: list[str] = []
    word: str | None = None  # the word being read: None between words
    quote = ""
    i = 0
    while i < len(line):
        c = line[i]
        if expr := _EXPR.match(line, i):
            # GitHub puts its value in before bash reads the line. A dispatch
            # input has none on a pull request; any other is kept as written,
            # for its ``$`` to be seen.
            i = expr.end()
            if not _INPUT.match(expr[1]):
                word = (word or "") + expr[0]
            continue
        i += 1
        if quote:
            if c == quote:
                quote = ""
            elif quote == '"' and c == "\\" and i < len(line) and line[i] in '"\\$`':
                word = (word or "") + line[i]
                i += 1
            else:
                word = (word or "") + c.translate(_HIDE)
        elif c in "'\"":
            quote, word = c, word or ""
        elif c == "\\" and i < len(line):
            word = (word or "") + line[i].translate(_HIDE)
            i += 1
        elif c == "#" and word is None:
            break  # a # starts a comment only where a word would start
        elif (op := _OPERATOR.match(line, i - 1)) or c.isspace():
            # The digit joined to a redirect (``2>&1``) is its file descriptor.
            if word is not None and not (op and c in "<>" and word.isdigit()):
                out.append(word)
            word = None
            if op:
                out.append(_Operator(op[0]))
                i = op.end()
        else:
            word = (word or "") + c
    if quote:
        raise ValueError("No closing quotation")
    return out if word is None else [*out, word]


def _commands(words: list[str]) -> list[list[str]]:
    """The commands on a shell line, redirects dropped. One after a pytest
    command and ``||``, with the rest of its pipeline, runs only where pytest
    fails: on a check that passes it ran nothing, so it is left out."""
    out: list[list[str]] = [[]]
    fallback = False
    it = iter(words)
    for word in it:
        if not isinstance(word, _Operator):
            if not fallback:
                out[-1].append(word)
        elif "<" in word or ">" in word:
            next(it, None)
        else:
            if word not in ("|", "|&"):
                fallback = word == "||" and any(_pytest_args(c) is not None for c in out)
            out.append([])
    return out


def _pytest_args(command: list[str]) -> list[str] | None:
    """What ``command`` passes to pytest, or None where it runs no pytest:
    ``pip install pytest`` and ``echo python -m pytest`` do not."""
    if not command or command[0] in _PRINTS:
        return None
    if command[0] == "pytest" or command[0].endswith("/pytest"):
        return command[1:]
    for i in range(2, len(command) + 1):
        if command[i - 2 : i] == ["-m", "pytest"]:
            return command[i:]
    return None


def _braces(word: str) -> list[str]:
    """The words bash makes of a brace list: ``test_{a,b}.py`` is two."""
    m = None if "$" in word else _BRACES.search(word)
    if not m:
        return [word]
    made = (word[: m.start()] + part + word[m.end() :] for part in m[1].split(","))
    return [w for one in made for w in _braces(one)]


def _expand(word: str, tree: Path) -> list[str]:
    """What bash makes of ``word`` in the directory ``tree``: the paths a glob
    matches there, in order, or the word as it is where it matches none."""
    if "$" in word or not _GLOB.search(word):
        return [word]
    # glob.glob negates a class with ``!`` only, and takes ``[*]`` for a plain ``*``.
    pattern = word.replace("[^", "[!")
    pattern = re.sub(f"[{_STAND_INS}]", lambda m: f"[{_literal(m[0])}]", pattern)
    return sorted(p.translate(_HIDE) for p in glob.glob(pattern, root_dir=tree)) or [word]


def read_command(
    command: str, wf: Workflow, empty: Iterable[str] = (), tree: Path = REPO_ROOT
) -> None:
    """Add the selectors, exclusions and unknowns of each pytest command on the
    line ``command`` to ``wf``, and each command, read on its own, to
    ``wf.commands``.

    ``empty`` names the shell variables that are empty on a pull request.
    ``tree`` is the checkout the command runs in: bash expands a glob there.
    ``python/tests`` is the whole suite; a node id selects its file.
    """
    # The line as the shell gets it, without YAML's ``- run:``.
    line = re.sub(r"^\s*(?:-\s+)?(?:run:\s+)?", "", command)
    try:
        commands = [_pytest_args(c) for c in _commands(_shell_words(line))]
    except ValueError as e:  # an unclosed quote
        wf.unreadable.append(f"it does not split as shell words ({e})")
        return
    for args in commands:
        one = Workflow(wf.name)
        words = deque(w for arg in args or () for w in _braces(arg))
        if args is None or not _read_args(words, one, set(empty), tree):
            continue
        wf.commands.append(one)
        for pooled in ("selectors", "node_ids", "above", "excluded", "unreadable"):
            getattr(wf, pooled).extend(getattr(one, pooled))
        wf.whole = wf.whole or one.whole
        wf.keep_duplicates = wf.keep_duplicates or one.keep_duplicates


def _read_args(args: deque[str], wf: Workflow, empty: set[str], tree: Path) -> bool:
    """Read one pytest command's arguments into ``wf``. False where it runs no test."""

    def take() -> str:
        """The next word, as an option's argument. bash expands a glob there
        like any other: its first match is the argument, and the others are
        words after it, which pytest reads as test paths."""
        if not args:
            return ""
        first, *rest = _expand(args.popleft(), tree)
        args.extendleft(reversed(rest))
        return _literal(first)

    # Whether the command names a path, or something that may be one; with
    # none, pytest runs testpaths. An empty input or variable names none.
    named = False
    while args:
        tok = args.popleft()
        if _literal(tok).lstrip("$").strip("{}") in empty:
            continue
        opt, eq, val = tok.partition("=")
        if opt in _RUNS_NONE:
            return False
        if opt in _EXCLUDING:
            arg = _literal(val) if eq else take()
            if "$" in arg:
                wf.unreadable.append(f"`{opt} {arg}` is not read")
            elif opt == "--ignore-glob":
                # Whatever it starts with: ``*/tests/test_h*.py`` matches too.
                # pytest makes it absolute first, which drops ``./``, ``//``
                # and a trailing ``/``.
                wf.excluded.append(_FNMATCH + posixpath.normpath(arg))
            elif "::" in arg.rstrip(":") or _GLOB.search(arg):
                # A node id deselects one test, not the file. Both options take
                # a path as written: a glob the shell left alone (in quotes,
                # after ``=``, or with no match) names none, and leaves nothing
                # out.
                pass
            elif opt == "--ignore":
                # Made absolute by pytest as well (``./python/tests/x.py``).
                wf.excluded.append(_IGNORE + posixpath.normpath(arg))
            else:
                # A prefix of the node ids as written, whatever it starts with.
                wf.excluded.append(_PREFIX + arg)
            continue
        if opt in _TAKES_ARG:
            if not eq:
                take()
            continue
        if tok == "--keep-duplicates":
            wf.keep_duplicates = True
            continue
        if re.match(r"-[^-]", tok):
            # One-letter options may be joined (``-xq``), the last one's
            # argument as well (``-xkfoo``).
            at = next((i for i, c in enumerate(tok) if c in _SHORT_TAKES_ARG), len(tok))
            if set("hV") & set(tok[:at]):
                return False
            if at == len(tok) - 1:
                take()
            if tok[at : at + 1] in ("k", "m"):
                wf.unreadable.append(
                    f"it narrows the run with `-{tok[at]}`, which is not evaluated"
                )
            continue
        if tok.startswith("-"):
            continue
        named = True
        if "$" in tok:
            wf.unreadable.append(f"it passes `{_literal(tok)}`, which is not read")
            continue
        file, node, _ = tok.partition("::")
        # Made absolute by pytest, so ``./python/tests`` and ``python//tests`` are
        # python/tests, and ``.`` or ``python`` is a directory above it.
        path = posixpath.normpath(file)
        if path in (".", "python"):
            wf.whole = True
            wf.above.append(path)
            continue
        # A shell glob may expand to python, python/tests or a directory under
        # it (``pyth*``, ``python/te*``, ``*/tests/sub``): each such directory
        # is one named, and is walked. A glob character bash leaves alone is in
        # no file's name, so pytest stops on the path it cannot find.
        if not _may_reach_suite(path) or path != _literal(path):
            continue
        globbed = _GLOB.search(path) is not None
        if path == "python/tests":
            wf.whole = True
        elif node:
            # A node id's file; as a glob it matches no file, so names none.
            if not globbed:
                wf.node_ids.append(path)
        elif globbed and matches("python/tests", path):
            wf.whole = True  # ``python/te*`` gives python/tests: the whole suite
        elif globbed and matches("python", path):
            # ``pyth*`` gives python, walked from there as ``python`` is.
            wf.whole = True
            wf.above.append("python")
        else:
            # The shell's glob, not GitHub's: without globstar, bash reads ``**``
            # as ``*``, which stays within one directory. One that ends in ``/``
            # matches directories only.
            only_dirs = "/" if globbed and file.endswith("/") else ""
            wf.selectors.append(_selector(re.sub(r"\*\*+", "*", path) + only_dirs))
    if not named:
        # ``pytest -x`` alone runs testpaths, from the repository's root
        # (where a step runs unless it says otherwise).
        for path in _TESTPATHS:
            if path == "python/tests":
                wf.whole = True
            else:
                wf.selectors.append(_selector(path))
    return True


# --- does a workflow run on this pull request -------------------------------


#: The key :func:`pull_request_trigger` gives a trigger it does not read.
_UNREAD = "{...}"


def _uncommented(line: str) -> str:
    """``line`` less a trailing comment."""
    return re.sub(r"(?:^|\s)#.*", "", line).strip()


def _value(line: str) -> str:
    """What follows the key on ``line``, less an anchor and a trailing comment."""
    return re.sub(r"^&[\w-]+\s*", "", _uncommented(line.split(":", 1)[1]))


def _block(lines: list[str], i: int) -> list[str]:
    """The lines nested under the key ``lines[i]``. YAML lets a list's items
    stand in the same column as their key."""
    indent = len(lines[i]) - len(lines[i].lstrip())
    out = []
    for nxt in lines[i + 1 :]:
        item = re.match(r"\s*-\s", nxt) is not None
        if nxt.strip() and len(nxt) - len(nxt.lstrip()) < indent + (not item):
            break
        out.append(nxt)
    return out


def _items(lines: list[str], i: int, every: list[str]) -> list[str]:
    """The list under key ``lines[i]``: block items, a flow list, or an alias
    to a list anchored anywhere in ``every``."""
    rest = _value(lines[i])
    alias = re.fullmatch(r"\*([\w-]+)", rest)
    if alias:
        for j, ln in enumerate(every):
            if re.match(rf"^\s*[\w-]+:\s*&{re.escape(alias[1])}(?:\s|$)", ln):
                return _items(every, j, every)
        return []
    if rest.startswith("["):  # on one line, or closed on a later one
        rest = " ".join([rest, *map(_uncommented, _block(lines, i))])
        return [s.strip().strip("\"'") for s in rest.strip("[] ").split(",") if s.strip()]
    out = []
    for ln in _block(lines, i):
        m = re.match(r"""^\s*-\s*["']?([^"'#]+?)["']?\s*(?:#.*)?$""", ln)
        if m:
            out.append(m[1])
    return out


def pull_request_trigger(text: str) -> dict[str, list[str]] | None:
    """``None`` when the workflow has no ``pull_request`` trigger, else its
    filters by key (``paths``, ``paths-ignore``, ``branches``, ``types`` ...),
    empty when it fires on every pull request. One written as a flow mapping
    (``{paths: [...]}``) or an alias is not read: its one key is ``_UNREAD``."""
    lines = _strip_comments(text).splitlines()
    on = next((i for i, ln in enumerate(lines) if re.match(r"^[\"']?on[\"']?:", ln)), None)
    if on is None:
        return None
    inline = _value(lines[on])
    block = _block(lines, on)
    if inline.startswith("{"):
        flow = " ".join([inline, *block])
        return {_UNREAD: []} if re.search(r"\bpull_request\b(?!_)", flow) else None
    first = next((ln.lstrip() for ln in block if ln.strip()), "")
    if inline.startswith("[") or first.startswith("- "):
        return {} if "pull_request" in _items(lines, on, lines) else None
    if inline:
        return {} if inline.strip("\"'") == "pull_request" else None
    for j, ln in enumerate(block):
        if not re.match(r"^\s+pull_request:", ln):
            continue
        if _value(ln).replace(" ", "") not in ("", "{}", "null", "~"):
            return {_UNREAD: []}
        depth = len(ln) - len(ln.lstrip())
        sub = _block(block, j)
        filters = {}
        for k, s in enumerate(sub):
            key = re.match(r"^\s*[\"']?([\w-]+)[\"']?:", s)
            if key and len(s) - len(s.lstrip()) > depth:
                filters[key[1]] = _items(sub, k, lines)
        return filters
    return None


def fires_on(text: str, changed: list[str]) -> tuple[bool | None, str]:
    """Whether a workflow's ``pull_request`` trigger fires for ``changed``, and
    if not (or not knowably), why."""
    trig = pull_request_trigger(text)
    if trig is None:
        return False, "it has no pull_request trigger"
    if _UNREAD in trig:
        return None, "its pull_request trigger is a flow mapping or an alias, which is not read"
    if "paths" in trig and "paths-ignore" in trig:
        return (
            False,
            "its pull_request trigger has both paths and paths-ignore, which GitHub refuses",
        )
    if "branches" in trig or "branches-ignore" in trig:
        return None, "its pull_request trigger has a branches filter, which is not read"
    if "types" in trig and "synchronize" not in trig["types"]:
        return None, "its pull_request types leave out synchronize"
    for key in ("paths", "paths-ignore"):
        odd = next((p for p in trig.get(key, []) if _FILTER_UNREAD.search(p)), None)
        if odd is not None:
            return None, f"its {key} filter has a pattern that is not read (`{odd}`)"
    if "paths" in trig:
        for f in changed:
            on = False
            for p in trig["paths"]:  # in order: a later ``!`` entry takes a file back out
                negated = p.startswith("!")
                if matches(f, p[1:] if negated else p):
                    on = not negated
            if on:
                return True, ""
        return False, "its paths filter matches no file the pull request changes"
    if "paths-ignore" in trig:
        if any(not any(matches(f, p) for p in trig["paths-ignore"]) for f in changed):
            return True, ""
        return False, "its paths-ignore filter covers every file the pull request changes"
    return True, ""


def read_workflows(changed: list[str], root: Path = WORKFLOWS) -> dict[str, Workflow]:
    """Every workflow but python-tests that has a pytest command over python/tests."""
    out: dict[str, Workflow] = {}
    for path in sorted(root.glob("*.yml")):
        if path.name == SUITE_WORKFLOW:
            continue
        # A byte that is not UTF-8 is replaced, not raised on: the job warns only.
        text = path.read_text(encoding="utf-8", errors="replace")
        wf = Workflow(path.name, text=text)
        for command in pytest_commands(text):
            read_command(command, wf, dispatch_env(text))
        if not (wf.selectors or wf.node_ids or wf.whole or wf.unreadable):
            continue
        wf.fires, wf.why_not = fires_on(text, changed)
        out[wf.name] = wf
    return out


# --- the legs' reports ------------------------------------------------------


def read_reports(
    reports: Path, root: Path | None = None
) -> tuple[dict[str, Counts], list[tuple[str, str]]]:
    """Each python-tests leg's per-file counts, its shards' reports summed, and
    ``(shard, reason)`` for each report that could not be read. A missing
    directory is no reports, not an error."""
    legs: dict[str, Counts] = {}
    unread: list[tuple[str, str]] = []
    if not reports.is_dir():
        return legs, unread
    for d in sorted(p for p in reports.iterdir() if p.is_dir()):
        m = SHARD_DIR.match(d.name)
        if not m:
            continue
        counts = legs.setdefault(m["leg"], {})
        for xml in sorted(d.rglob("*.xml")):
            try:
                one = count_reports([xml], root)
            # LookupError: an encoding the declaration names that Python lacks;
            # ValueError: bytes that are not of the declared encoding.
            except (ET.ParseError, OSError, LookupError, ValueError) as e:
                unread.append((f"{m['leg']} {m['shard']}", f"{xml.name}: {e}"))
                continue
            for f, c in one.items():
                entry = counts.setdefault(f, {"collected": 0, "skipped": 0})
                entry["collected"] += c["collected"]
                entry["skipped"] += c["skipped"]
    return legs, unread


def expected_shards(text: str) -> set[str]:
    """``"<leg label> <shard>"`` for every job of python-tests.yml's suite
    matrices: python-tests has the Linux legs, python-tests-macos the macOS one."""
    out: set[str] = set()
    job = r"^  python-tests(?:-macos)?:\n(.*?)(?=^  [\w-]+:\s*$|\Z)"
    for body in re.findall(job, _strip_comments(text), re.M | re.S):
        shards = re.search(r"^\s+shard:\s*\[([^\]]*)\]", body, re.M)
        labels = re.findall(r"^\s+label:\s*[\"']?([\w.-]+)", body, re.M)
        if shards:
            out |= {
                f"{lab} {s.strip()}" for lab in labels for s in shards[1].split(",") if s.strip()
            }
    return out


def missing_shards(reports: Path, expected: set[str], unread: Iterable[str] = ()) -> list[str]:
    """The expected shards with no report read: none downloaded, or unreadable."""
    present = set()
    if reports.is_dir():
        for d in reports.iterdir():
            m = SHARD_DIR.match(d.name)
            if m and d.is_dir() and any(d.rglob("*.xml")):
                present.add(f"{m['leg']} {m['shard']}")
    return sorted((expected - present) | set(unread))


def ran_nothing(path: str, legs: dict[str, Counts]) -> bool:
    """Every test in ``path`` skipped on every leg, or the file was not collected."""
    for counts in legs.values():
        c = counts.get(path, {"collected": 0, "skipped": 0})
        if c["collected"] > c["skipped"]:
            return False
    return True


# --- the check --------------------------------------------------------------


def changed_files(base: str, head: str, cwd: Path = REPO_ROOT) -> list[tuple[str, str]]:
    """``(status, path)`` for each file ``head`` changes over ``base``. A rename
    is a deletion and an addition (``--no-renames``), so a renamed file is
    checked as new: whatever ran it under its old name will not under the new
    one. ``-z``, so a path with a space or a non-ASCII name comes back whole."""
    out = subprocess.run(
        ["git", "diff", "--no-renames", "--name-status", "-z", base, head],
        check=True,
        capture_output=True,
        cwd=cwd,
    ).stdout.decode("utf-8", "surrogateescape")
    fields = out.split("\0")
    return [(fields[i], fields[i + 1]) for i in range(0, len(fields) - 1, 2)]


def added_tests(changed: Iterable[tuple[str, str]]) -> list[str]:
    """The python/tests test files among ``changed`` that the change adds."""
    return sorted(f for s, f in changed if s == "A" and _TEST_FILE.match(f))


def added_test_files(base: str, head: str, cwd: Path = REPO_ROOT) -> list[str]:
    """The python/tests test files ``head`` adds over ``base``."""
    return added_tests(changed_files(base, head, cwd))


def _what_ran(path: str, legs: dict[str, Counts]) -> str:
    per = {leg: legs[leg].get(path, {}).get("collected", 0) for leg in sorted(legs)}
    names = ", ".join(per)
    if len(set(per.values())) == 1:
        n = next(iter(per.values()))
        if n == 0:
            return f"no python-tests leg ({names}) collects it"
        tests = "its one test skips" if n == 1 else f"all {n} of its tests skip"
        return f"{tests} on every python-tests leg ({names})"
    each = "; ".join(
        f"{leg}: {f'{n} skipped' if n else 'not collected'}" for leg, n in per.items()
    )
    return f"nothing in it runs on any python-tests leg ({each})"


def _note(w: Workflow, path: str) -> str:
    """Why workflow ``w`` does not count as running ``path``, or ``""``."""
    if w.fires is None:
        return f"Whether {w.name} runs on this pull request is not known: {w.why_not}."
    if w.fires is False:
        if w.whole or w.names(path):
            what = "runs the whole suite" if w.whole else "names it"
            return f"{w.name} {what}, but not on this pull request: {w.why_not}."
        return ""
    if w.unreadable:
        return (
            f"{w.name} runs on this pull request, but its pytest list could not be read: "
            f"{w.unreadable[0]}."
        )
    if w.whole or w.names(path):
        return (
            f"{w.name} runs on this pull request, but leaves it out with --deselect or --ignore."
        )
    return ""


def _trigger_gap(w: Workflow, path: str) -> tuple[str, str] | None:
    """Why a change to ``path`` alone does not fire ``w``, and what would make
    it, when that is not simply a paths filter that matches nothing of it."""
    trig = pull_request_trigger(w.text or "") or {}
    if "paths" in trig:
        last = None  # the last entry that matches it decides, in order
        for p in trig["paths"]:
            negated = p.startswith("!")
            if matches(path, p[1:] if negated else p):
                last = p
        if last is not None and last.startswith("!"):
            return (
                f"its paths filter takes it back out with `{last}`",
                "Take it out of that `!` entry",
            )
        return None
    hit = next((p for p in trig.get("paths-ignore", []) if matches(path, p)), None)
    if hit is not None:
        return (
            f"its paths-ignore filter leaves it out (`{hit}`)",
            "Take it out of that paths-ignore filter",
        )
    return None


def _late_message(
    path: str, legs: dict[str, Counts], late: list[Workflow], missing: list[str]
) -> str:
    one = len(late) == 1
    unread = f" (no report was read from {', '.join(missing)})" if missing else ""
    head = (
        f"{path} is new, and {_what_ran(path, legs)}{unread}. {', '.join(w.name for w in late)} "
        f"{'runs' if one else 'run'} it on this pull request only for the pull request's "
        "other changes"
    )
    gaps = [(w.name, _trigger_gap(w, path)) for w in late]
    if all(gap is None for _, gap in gaps):
        unmatched = (
            "its paths filter does not match" if one else "no paths filter of those matches"
        )
        return (
            f"{head}: {unmatched} it, so a later change to it alone will run it nowhere. "
            f"Add it to {'that paths filter' if one else 'those paths filters'}."
        )
    each = " ".join(
        f"{name}: {gap[0]}. {gap[1]}."
        if gap
        else f"{name}: its paths filter does not match it. Add it to that paths filter."
        for name, gap in gaps
    )
    return f"{head}, so a later change to it alone will run it nowhere. {each}"


def warnings_for(
    added: Iterable[str],
    legs: dict[str, Counts],
    workflows: dict[str, Workflow],
    missing: Iterable[str] = (),
) -> list[tuple[str, str]]:
    """``(file, message)`` for each added file that no check on the change runs."""
    listed = sorted(w.name for w in workflows.values() if w.selectors or w.node_ids)
    missing = list(missing)
    out = []
    for path in added:
        if not ran_nothing(path, legs):
            continue
        running = [w for w in workflows.values() if w.runs(path)]
        if running:
            # Run here only because this pull request changes other files its
            # list workflow's paths filter matches: the next change to this file
            # alone runs it nowhere. A whole-suite run of it also runs nightly;
            # a whole-suite step that leaves it out does not (issue #1874).
            late = [
                w
                for w in running
                if not any(c.whole and c._runs(path) for c in w.commands or [w])
                and not w.fires_for(path)
            ]
            if len(late) == len(running):
                out.append((path, _late_message(path, legs, late, missing)))
            continue
        first = f"{path} is new, and {_what_ran(path, legs)}"
        if missing:
            first += f" (no report was read from {', '.join(missing)})"
        parts = [first + ".", "No workflow that runs on this pull request runs it."]
        parts += [n for n in (_note(w, path) for w in workflows.values()) if n]
        if listed:
            parts.append(
                "If it needs what one of these workflows builds, add it to that workflow's "
                f"pytest list and paths filter: {', '.join(listed)}."
            )
        out.append((path, " ".join(parts)))
    return out


def _data(text: str) -> str:
    """A workflow command's message, escaped as GitHub reads it: a newline
    would end the command."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _prop(text: str) -> str:
    """A workflow command's property value (``file=``), escaped as GitHub reads it."""
    return _data(text).replace(":", "%3A").replace(",", "%2C")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reports", type=Path, required=True, help="the legs' shard artifacts")
    ap.add_argument("--base", required=True, help="the commit the change is measured from")
    ap.add_argument("--head", default="HEAD")
    a = ap.parse_args(argv)

    try:
        changed = changed_files(a.base, a.head)
    except (subprocess.CalledProcessError, OSError) as e:
        why = e.stderr.decode("utf-8", "replace").strip() if getattr(e, "stderr", None) else str(e)
        why = (why.splitlines() or [str(e)])[0]  # git's first line says what failed
        msg = f"the files this change touches could not be read ({why}); none checked"
        print(f"::warning::{_data(msg)}")
        return 0
    added = added_tests(changed)
    legs, unread = read_reports(a.reports)
    for shard, why in unread:
        print(
            f"::warning::{_data(f'the python-tests report of {shard} could not be read: {why}')}"
        )
    if not legs:
        print(f"::warning::{_data(f'no python-tests reports under {a.reports}; nothing checked')}")
        return 0
    suite = WORKFLOWS / SUITE_WORKFLOW
    text = suite.read_text(encoding="utf-8", errors="replace") if suite.is_file() else ""
    expected = expected_shards(text) if text else set()
    missing = missing_shards(a.reports, expected, (s for s, _ in unread))
    if missing:
        print(
            f"::warning::no python-tests report was read from {', '.join(missing)}; "
            "a new file in those shards may be warned about wrongly"
        )
    workflows = read_workflows([f for _, f in changed])
    found = warnings_for(added, legs, workflows, missing)
    unrun = sum(1 for f, _ in found if not any(w.runs(f) for w in workflows.values()))
    late = len(found) - unrun
    also = f"; {late} that a check runs only for this change's other files" if late else ""
    print(f"{len(added)} test file(s) added; {unrun} that no check on this change runs{also}")
    for path, msg in found:
        print(f"::warning file={_prop(path)}::{_data(msg)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
