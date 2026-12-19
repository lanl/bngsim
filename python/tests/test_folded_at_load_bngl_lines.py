"""A ``folded_at_load=`` comment in a ``.bngl`` is read off the declaration
BNG2.pl reads, not off the physical line (issue #1994).

``Model.from_bngl`` lists in ``frozen_params`` a parameter whose line carries a
``folded_at_load=`` comment (#1792). The reader took each line of the
parameters block for one declaration, and the first blank-separated word after
an index and a label for its name. BNG2.pl reads two kinds of line otherwise:

* a line whose code ends in ``\\`` is joined with the next (``get_line`` in
  ``BNGModel.pm``), so ``f \\`` then ``k  # folded_at_load=...`` declares
  ``f = k``. The reader froze ``k``, which the file says nothing about, and
  left ``f`` writable; with the comment on the second line and a number there,
  it froze nothing;
* ``ParamList::readString`` takes the name as the identifier that starts the
  declaration, so ``f(2.0)``, ``f(k+1)`` and ``f-2.0`` declare ``f``. The
  reader froze nothing.

Oracle: the parameters of the network BNG2.pl generates from each form (the
same in 2.5.1 through 2.9.5; ``readString`` and ``get_line`` are the same text
in each), and which write the loaded model refuses. BioNetGen 2.9.6 wants a
blank between a parameter's name and its value, and refuses the forms with
none, so against it those cases check that the load fails with BNG2.pl's
reason, and the text reader keeps reading them as 2.9.5 did.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import warnings
from pathlib import Path

import bngsim
import pytest
from bngsim import ParameterError
from bngsim._model import _folded_at_load_in
from bngsim.convert._bng2 import find_bng2

_FOUND = find_bng2()
HAS_BNG2 = bool(_FOUND) and Path(_FOUND).is_file() and bool(shutil.which("perl"))
needs_bng2 = pytest.mark.skipif(not HAS_BNG2, reason="BNG2.pl not found")


def _bng2_version() -> tuple[int, ...]:
    """The found BNG2.pl's version, or () where it cannot be told."""
    if not HAS_BNG2:
        return ()
    out = subprocess.run(
        [shutil.which("perl") or "perl", str(_FOUND), "-v"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    m = re.search(r"BioNetGen version (\d+(?:\.\d+)+)", out.stdout + out.stderr)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


# BioNetGen 2.9.6 refuses a declaration with no blank between name and value.
WANTS_A_BLANK = _bng2_version() >= (2, 9, 6)
REFUSED = "Invalid parameter declaration"

MARK = "# folded_at_load=by hand"

# (label, the declaration of f as written, BNG2.pl's f in the network it generates)
FORMS = [
    ("one line", f"  f 2.0  {MARK}", "2.0"),
    ("continued, mark on the first line", f"  f \\  {MARK}\n    2.0", "2.0"),
    ("continued, number and mark on the second", f"  f \\\n    2.0  {MARK}", "2.0"),
    ("continued, a name and the mark on the second", f"  f \\\n    k  {MARK}", "k"),
    ("continued, an expression and the mark on the second", f"  f \\\n    k * 2  {MARK}", "k*2"),
    ("no blank: f(2.0)", f"  f(2.0)  {MARK}", "2.0"),
    ("no blank: f(k+1)", f"  f(k+1)  {MARK}", "k+1"),
    ("no blank: f-2.0", f"  f-2.0  {MARK}", "-2.0"),
    ("index, label, three lines", f"  3 lbl : \\\n  f \\  # another\n  2.0  {MARK}", "2.0"),
]
# Nothing goes between two joined lines: `g\` then `2.0` declares g2 = .0.
JOINED = ("no blank before the backslash", f"  g\\\n2.0  {MARK}\n  f 1.0")

BNGL = """begin model
begin parameters
  k 1.0
{line}
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 1
end seed species
begin reaction rules
  A() -> B() k*f
end reaction rules
end model
generate_network({{overwrite=>1}})
"""


def _block(line: str) -> str:
    return f"begin parameters\n  k 1.0\n{line}\nend parameters\n"


@pytest.mark.parametrize(("label", "line", "value"), FORMS, ids=[f[0] for f in FORMS])
def test_the_mark_is_read_for_the_parameter_the_declaration_declares(label, line, value):
    assert _folded_at_load_in(_block(line), bngl=True) == [("f", "by hand")]


def test_a_continued_line_is_joined_as_bng2pl_joins_it():
    # Nothing goes between the two lines: `f\` then `2.0` is `f2.0`, the
    # parameter `f2` (= .0) to BNG2.pl.
    assert _folded_at_load_in(_block(f"  f\\\n2.0  {MARK}"), bngl=True) == [("f2", "by hand")]
    # A carriage return before the newline is a blank after the backslash.
    crlf = _block(f"  f \\\r\n    k  {MARK}\r").replace("\n", "\r\n")
    assert _folded_at_load_in(crlf, bngl=True) == [("f", "by hand")]
    # The first mark among the joined lines is the declaration's.
    two = _block("  f \\  # folded_at_load=first\n    2.0  # folded_at_load=second")
    assert _folded_at_load_in(two, bngl=True) == [("f", "first")]
    # A backslash in a comment continues nothing: it is the comment's, on a
    # line with code before it or on a line that is all comment.
    assert _folded_at_load_in(_block(f"  f 2.0  {MARK} \\\n  g 3.0"), bngl=True) == [
        ("f", "by hand \\")
    ]
    assert _folded_at_load_in(_block(f"  # \\\n  f 2.0  {MARK}"), bngl=True) == [("f", "by hand")]


def test_a_mark_on_what_declares_no_parameter_names_none():
    # What BNG2.pl refuses as a declaration: no name, a name that starts with
    # a digit, a label and nothing after it, a colon with no label.
    for line in ("  =  ", "  2f 1.0  ", "  3 4 1.0  ", "  other:  ", "  : f 2  "):
        assert _folded_at_load_in(_block(line + MARK), bngl=True) == [], line


def test_a_net_is_read_one_line_to_a_declaration_as_its_loader_reads_it():
    # bngsim's .net loader joins no lines, so neither does the .net reading.
    net = _block(f"  1 f \\\n  2 k 1.0  {MARK}")
    assert _folded_at_load_in(net) == [("k", "by hand")]
    assert _folded_at_load_in(net, bngl=True) == [("f", "by hand")]


@needs_bng2
@pytest.mark.parametrize(("label", "line", "value"), FORMS, ids=[f[0] for f in FORMS])
def test_from_bngl_freezes_the_parameter_bng2pl_declares(tmp_path, label, line, value):
    bngl, net = tmp_path / "m.bngl", tmp_path / "m.net"
    bngl.write_text(BNGL.format(line=line), encoding="utf-8")
    if WANTS_A_BLANK and label.startswith("no blank"):
        with pytest.raises(bngsim.ModelError, match=REFUSED):
            bngsim.Model.from_bngl(str(bngl), cache=False, net_out=str(net))
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_bngl(str(bngl), cache=False, net_out=str(net))
    block = net.read_text(encoding="utf-8").split("begin parameters")[1].split("end parameters")[0]
    declared = {
        words[1]: " ".join(words[2:])
        for words in (row.split("#")[0].split() for row in block.splitlines())
        if len(words) >= 3
    }
    assert declared["f"] == value and declared["k"] == "1.0"
    assert model.frozen_params == ["f"]
    with pytest.raises(ParameterError, match="by hand, as the file's folded_at_load comment"):
        model.clone().set_param("f", 5.0)
    taken = model.clone()
    taken.set_param("k", 5.0)
    assert taken.get_param("k") == 5.0


@needs_bng2
def test_from_bngl_joins_two_lines_with_nothing_between_as_bng2pl_does(tmp_path):
    bngl, net = tmp_path / "m.bngl", tmp_path / "m.net"
    bngl.write_text(BNGL.format(line=JOINED[1]), encoding="utf-8")
    if WANTS_A_BLANK:
        # g2.0 has no blank between g2 and .0.
        with pytest.raises(bngsim.ModelError, match=REFUSED):
            bngsim.Model.from_bngl(str(bngl), cache=False, net_out=str(net))
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_bngl(str(bngl), cache=False, net_out=str(net))
    generated = net.read_text(encoding="utf-8")
    assert " g2 " in generated and " g " not in generated
    assert model.frozen_params == ["g2"]
    with pytest.raises(ParameterError):
        model.clone().set_param("g2", 5.0)


def test_the_block_is_found_as_bng2pl_finds_it():
    # `begin` and the block's name need no blank between them; `end` needs one.
    text = f"beginparameters\n  f 2.0  {MARK}\nend   parameters\n  g 1.0  {MARK}\n"
    assert _folded_at_load_in(text, bngl=True) == [("f", "by hand")]
    # A block of another name is not read, whatever its spelling.
    other = f"begin   seed   species\n  f 2.0  {MARK}\nend seed species\n"
    assert _folded_at_load_in(other, bngl=True) == []


def test_blanks_and_labels_are_read_as_perl_reads_them():
    # A label that starts with a digit is refused by BNG2.pl, so names nothing.
    assert _folded_at_load_in(_block(f"  3abc: f 2  {MARK}"), bngl=True) == []
    # Perl's \s is ASCII in BNG2.pl: a no-break space after the backslash is no
    # blank, so the line is not continued (and BNG2.pl refuses the file).
    nbsp = _block(f"  f \\ \n    k  {MARK}")
    assert _folded_at_load_in(nbsp, bngl=True) == [("k", "by hand")]
