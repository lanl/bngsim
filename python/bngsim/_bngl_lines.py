"""BNGL text read into lines as BNG2.pl reads it.

BNG2.pl's ``readFile`` takes a file's lines with ``<FILE>``, which ends a line
at ``\\n`` and nowhere else. Python's ``str.splitlines()`` also ends one at
``\\v``, ``\\f``, ``\\x1c``-``\\x1e``, ``\\x85``, U+2028 and U+2029, and
``Path.read_text`` turns a lone ``\\r`` into ``\\n``. Read either way, the text
after such a character in a ``#`` comment is a line of its own: a parameter
BNG2.pl never defines, or a commented-out action that takes effect.

Every reader of BNGL text in the package takes its text and its lines here, so
they agree with BNG2.pl and with each other on where a line ends. A character
BNG2.pl does not end a line at stays in its line: in a comment it is part of
the comment, and outside one BNG2.pl accepts it (``\\v``, ``\\f`` and a lone
``\\r`` are white space to it) or refuses the line itself.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["BLANKS", "bare_cr_hint", "bngl_lines", "read_bngl_text"]

# What BNG2.pl reads as white space: perl's \s over the file's bytes. Python's
# str.strip() and \s (without re.ASCII) also take \x1c-\x1f, \x85, U+2028 and
# the like for blanks, which BNG2.pl reads as part of the line.
BLANKS = " \t\n\r\f\v"


def read_bngl_text(path: str | Path, errors: str) -> str:
    """The text of the BNGL file at *path*, decoded as UTF-8 with *errors* for a
    byte that is not, and with no newline translation but ``\\r\\n`` to
    ``\\n``: a file with Windows line endings reads as it always has, and a
    lone ``\\r`` stays where it is."""
    return Path(path).read_bytes().decode("utf-8", errors).replace("\r\n", "\n")


def bngl_lines(text: str) -> list[str]:
    """The lines of BNGL *text*, ended at ``\\n`` only, as BNG2.pl ends them.
    A ``\\r`` before the ``\\n`` goes with it, as :func:`read_bngl_text` takes
    it from a file. Like ``str.splitlines()``, a final ``\\n`` does not begin
    an empty last line, and empty text has no lines."""
    if not text:
        return []
    lines = text.replace("\r\n", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def bare_cr_hint(text: str) -> str:
    """A sentence for the refusal of BNGL *text* that holds a carriage return
    not followed by a newline, or ``""`` where it holds none. BNG2.pl reads
    one as a blank inside its line, so a file whose lines end in a bare CR
    (classic Mac OS) is one line to it, and everything after the first ``#``
    is a comment. Not every refusal of such a file comes of the CR, so the
    sentence says what one does, not that this one did."""
    if "\r" not in text.replace("\r\n", "\n"):
        return ""
    return (
        "\nThe file holds a carriage return that is not followed by a newline. "
        "BioNetGen reads one as a blank inside its line rather than as a line end, so "
        "where one stands in place of a newline the lines on either side of it are one "
        "line; save the file with LF or CRLF line endings."
    )
