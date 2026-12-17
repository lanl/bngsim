"""Antimony's layout statements, left out of the text libantimony reads (issue #1951).

A layout statement in an Antimony model (``model.layout = on``, one
``S1.position = {70, 30}``, a ``species.color`` default) turns on libantimony's
autolayout. Its cost grows with the square of the model's size, and libantimony
pays it twice, once to read the text and again to write the SBML
(sys-bio/antimony#191). The Antimony that libantimony writes from an SBML file
with a layout carries such statements: von Dassow et al. 2000
(BIOMD0000001065, 480 reactions) took 95 s to load as Antimony, and 0.8 s as
SBML. bngsim builds no layout, so the Antimony loaders read the text with those
statements blanked out (each character but a line end made a space, so
libantimony's line numbers stay those of the text as written).

A statement is left out where its form makes it layout and nothing else:

* ``model.layout = ...``, ``model.layout.W = ...`` and
  ``model.autolayout.W = ...``;
* a dotted name, one of whose parts after the first is a layout word
  (``position``, ``size``, ``color``, ``fontSize`` and the rest of
  libantimony's list, or one with an alias number, ``position2``) or a part of
  a reaction arc (``b1``, ``species_end``, ``arc2``), set to a number, a
  vector, a quoted text or a word, or given a display name. The defaults for
  every element of a kind (``species.color = "red"``) take this form too.

The last form is layout only where the first part is no submodule: in a model
built from submodules, ``A.x = 5`` sets parameter ``x`` of submodule ``A``.
:func:`one_module` tells the loader whether libantimony read the text as one
module; where it did not, the loader reads the text as written.

libantimony makes an element where the text first names it, and a layout
statement names one too. Leaving out a layout statement that names an element
first would move that element later in the model's species, compartments or
reactions, so :func:`without_layout` rewrites a text only where every element
a layout statement names was named before it.

A layout statement that libantimony would refuse (``model.layout = off``, a
position on a parameter) is left out too: bngsim neither builds nor checks a
layout.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

# libantimony's layout words (typex.cpp, LayoutStringToType), read without
# regard to case, as it reads them.
_LAYOUT_WORDS = frozenset(
    {
        "position",
        "pos",
        "x",
        "y",
        "size",
        "height",
        "width",
        "color",
        "fillcolor",
        "font",
        "fontsize",
        "fontcolor",
        "fontweight",
        "fontstyle",
        "linethickness",
        "linewidth",
        "strokewidth",
        "borderwidth",
        "linecolor",
        "shape",
    }
)
# The parts of a reaction arc's name after the species (layoutWrapper.cpp,
# setArcType, setArcNumber, setSegmentNumber).
_ARC_PART = re.compile(r"species_end|rxn_end|b1|b2|arc[0-9]+|seg[0-9]+", re.IGNORECASE)
# A layout word with an alias number (typex.cpp, GetLayoutTypeAndNumFromString).
_ALIAS = re.compile(r"([A-Za-z_]*)[0-9]+")

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_NUM = r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
_TEXT = r'"(?:[^"\\\r\n]|\\.)*"'
_VALUE = (
    rf"(?:{_NUM}|{_TEXT}|{_IDENT}"
    rf"|\{{\s*{_NUM}(?:\s*,\s*{_NUM})*\s*\}}"
    rf"|\{{\s*{_IDENT}(?:\s*,\s*{_IDENT})*\s*\}})"
)
_DOT = r"\s*\.\s*"
_MODEL_LAYOUT = re.compile(rf"model{_DOT}(?i:layout|autolayout)(?:{_DOT}{_IDENT})?\s*=\s*{_VALUE}")
_ELEMENT = re.compile(
    rf"({_IDENT}(?:{_DOT}(?:{_IDENT}|-{{2,}}))+)(?:\s*=\s*{_VALUE}|\s+is\s+{_TEXT})"
)
# A cheap first look: no statement is layout in a text where none of these is.
_MAYBE = re.compile(
    r"\bmodel\s*\.|\.\s*(?:"
    + "|".join(sorted(_LAYOUT_WORDS))
    + r"|species_end|rxn_end|b[12]|arc[0-9]|seg[0-9])",
    re.IGNORECASE,
)
_IMPORT = re.compile(r"import\b")
_NAME = re.compile(_IDENT)
# Quoted text and notes, which name no element.
_QUOTED = re.compile(rf"```.*?```|{_TEXT}", re.DOTALL)
# The first part of a default for every element of a kind, which is no element.
_KINDS = frozenset({"species", "reaction", "compartment"})
_SPECIAL = re.compile(r'[;\r\n\\/#"`]')


def _statements(text: str) -> Iterator[tuple[int, int, str]]:
    """Each statement of Antimony *text*, as ``(start, end, code)``.

    A statement ends at a ``;`` or at a line end, as libantimony's lexer ends
    one (antimony.ypp, ``antimony_yylex``): a ``\\`` before spaces and line
    ends joins the lines. ``text[start:end]`` is the statement as written, its
    comments included; *code* is the statement without them. Comments
    (``//`` and ``#`` to the line end, ``/* */``) and texts (``"..."`` within
    a line, a block between three backticks) are read as the lexer reads them,
    so a ``;`` or a line end inside one ends no statement.
    """
    n = len(text)
    i = start = 0
    code: list[str] = []
    while True:
        m = _SPECIAL.search(text, i)
        if m is None:
            code.append(text[i:])
            break
        j = m.start()
        code.append(text[i:j])
        c = text[j]
        if c in ";\r\n":
            yield start, j, "".join(code)
            code = []
            i = start = j + 1
        elif c == "\\" and text[j + 1 : j + 2] in (" ", "\r", "\n"):
            i = j + 1
            while i < n and text[i] in " \r\n":
                i += 1
            code.append(" ")
        elif c == "#" or text.startswith("//", j):
            i = j
            while i < n and text[i] not in "\r\n":
                i += 1
        elif text.startswith("/*", j):
            close = text.find("*/", j + 2)
            i = n if close < 0 else close + 2
            code.append(" ")
        elif text.startswith("```", j):
            close = text.find("```", j + 3)
            i = n if close < 0 else close + 3
            code.append(text[j:i])
        elif c == '"':
            k = j + 1
            while k < n and text[k] not in '"\r\n':
                k += 2 if text[k] == "\\" else 1
            # A quote with no partner on its line is a character to the lexer.
            i = k + 1 if k < n and text[k] == '"' else j + 1
            code.append(text[j:i])
        else:
            code.append(c)
            i = j + 1
    yield start, n, "".join(code)


def _layout_part(part: str) -> bool:
    """Whether a part of a dotted name, after its first, names layout."""
    low = part.lower()
    if low in _LAYOUT_WORDS or _ARC_PART.fullmatch(low):
        return True
    alias = _ALIAS.fullmatch(low)
    return alias is not None and alias.group(1) in _LAYOUT_WORDS


def _layout_names(code: str) -> frozenset[str] | None:
    """The elements a layout statement names, or None where *code* (a statement
    without its comments) is no layout statement.

    ``J1.S1.b1`` names reaction ``J1`` and species ``S1``;
    ``species.color`` and ``model.layout`` name none.
    """
    code = code.strip()
    if _MODEL_LAYOUT.fullmatch(code):
        return frozenset()
    m = _ELEMENT.fullmatch(code)
    if m is None:
        return None
    first, *rest = (p.strip() for p in m.group(1).split("."))
    if not any(_layout_part(p) for p in rest):
        return None
    names = {p for p in rest if not p.startswith("-") and not _layout_part(p)}
    if first not in _KINDS:
        names.add(first)
    return frozenset(names)


def is_layout(code: str) -> bool:
    """Whether a statement (its code, without comments) is layout and nothing else."""
    return _layout_names(code) is not None


def without_layout(text: str, *, from_file: bool = False) -> str | None:
    """*text* with its layout statements blanked, or None where it has none.

    Each character of a layout statement but a line end becomes a space, so
    every other statement keeps its line and column. A text where a layout
    statement names an element before any other statement does gives None:
    without that statement, the element would come later in the model. With
    *from_file*, a text
    that imports another file gives None too: libantimony finds the imported
    file from the folder of the file that imports it, and a text read from a
    string has no folder.
    """
    if not _MAYBE.search(text):
        return None
    spans = []
    named: set[str] = set()
    for start, end, code in _statements(text):
        if from_file and _IMPORT.match(code.lstrip()):
            return None
        names = _layout_names(code)
        if names is None:
            named.update(_NAME.findall(_QUOTED.sub(" ", code)))
            continue
        if not names <= named:
            return None
        # The ';' that ends the statement goes with it.
        spans.append((start, end + 1 if text.startswith(";", end) else end))
    if not spans:
        return None
    pieces = []
    last = 0
    for start, end in spans:
        pieces.append(text[last:start])
        pieces.append(re.sub(r"[^\r\n]", " ", text[start:end]))
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


def one_module(ant) -> bool:
    """Whether libantimony read the text it last loaded as one module.

    A dotted name with a layout word is layout only where its first part is
    no submodule, and there is no submodule where there is one module: only the
    top level (``__main``), or one model with nothing outside it that makes
    the top level the main module.
    """
    others = [name for name in ant.getModuleNames() if name != "__main"]
    return not others or (len(others) == 1 and ant.getMainModuleName() != "__main")
