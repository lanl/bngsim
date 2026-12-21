"""ExprTk's own statements are refused on the paths the printer does not read (issue #2338).

Under Python, bngsim's expression printer reads a function before the engine
does, and refuses whatever is ExprTk's language and not BNGL. Two paths compile
a text without it: NFsim's vendored shim, for a BioNetGen XML function under
``method="nf"``, and the host's evaluator when bngsim runs without Python. Both
turned off ExprTk's loops, ``switch`` and ``return``, for which it has parser
settings, and compiled the statements it has no setting for: a ``~`` block, a
``[*]`` multi-switch, a ``var`` declaration, ``null``, ``assert``, the statement
form of ``if``. On the host's path an assignment compiled too, and ``k := 5``
wrote 5 into the model's ``k`` every time the function was evaluated; so did
more than one statement, of which ExprTk keeps the last one's value. With a
vector declared in a ``~`` block, an index past its end read whatever memory was
there.

Each path now refuses these, naming the form, through
``bngsim::expr_compat::statement_form``, which reads the text with ExprTk's own
lexer. Oracles: the printer, which refuses every text refused here (RuleMonkey's
functions go through it, so ``method="rm"`` is the printer's answer on the same
file); and for what stays accepted, the value the text has. The host's path
without Python is reached here by turning the printer off, as
test_expr_tree.py does; tests/test_bngsim.cpp's test_statement_forms_refused
covers it from C++.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

import bngsim
import pytest
from bngsim import _bngsim_core

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_exprtk_control_structures_refused as harness  # noqa: E402

# The form each refusal names, with a text that spells it. Each is one
# statement to ExprTk and compiles, so nothing else on either path refused it.
STATEMENTS = [
    ("ExprTk's multi-statement block '~'", "~{1; 2}"),
    ("ExprTk's multi-statement block '~'", "~(1, 2)"),
    ("ExprTk's multi-statement block '~'", "~{var x := 2; x}"),
    ("ExprTk's multi-switch '[*]'", "[*] { case 1 > 0 : 2; }"),
    ("ExprTk's multi-switch '[*]'", "[ * ] { case 1 > 0 : 2; }"),
    ("ExprTk's if statement", "if (1 > 0) 2; else 3;"),
    ("ExprTk's if statement", "if ((1 > 0)) 2; else 3;"),
    ("ExprTk's if statement", "1 + if (min(1, 2) > 0) 2; else 3;"),
    ("ExprTk's null statement", "null"),
    ("ExprTk's null statement", "1 + null"),
    ("ExprTk's assert statement", "assert(1 > 0)"),
    ("ExprTk's special function '$f00'", "$f00(1, 2, 3)"),
    ("ExprTk's shift operator 'shl'", "shl(1, 2)"),
    ("ExprTk's shift operator 'shr'", "shr(1, 2)"),
    ("a statement separator ';'", "1;"),
    ("a statement separator ';'", "true ? 2 : 3;"),
]

# What the host's path compiled besides. NFsim's shim refused these as more
# than one statement, or because its one-function file has no k to write: it
# did compile an assignment to a name the function references (WRITES below).
HOST_ONLY = [
    ("ExprTk's const declaration", "const var x := 2; x"),
    ("ExprTk's if statement", "if (1 > 0) 2"),
    ("ExprTk's variable declaration", "var x := 2; x"),
    ("ExprTk's assignment ':='", "k := 5"),
    ("ExprTk's assignment ':='", "k : = 5"),
    ("ExprTk's assignment '+='", "k += 1"),
    ("ExprTk's assignment '-='", "k -= 1"),
    ("ExprTk's assignment '*='", "k *= 2"),
    ("ExprTk's assignment '/='", "k /= 2"),
    ("ExprTk's assignment '%='", "k %= 2"),
    ("ExprTk's multi-statement block '~'", "~{k := 7; k}"),
    ("ExprTk's swap '<=>', an assignment", "k <=> j"),
    ("ExprTk's swap, an assignment", "swap(k, j)"),
    ("a statement separator ';'", "1; 2"),
    ("is more than one statement to ExprTk", "(1)(2) true"),
    ("is more than one statement to ExprTk", "1 if(1 > 0, 2, 3)"),
]

# One expression to ExprTk and to BNGL (or to the printer, which reads ExprTk's
# brackets and implicit products as the engine does), with its value.
ACCEPTED = [
    ("{1}", 1.0),
    ("[1]", 1.0),
    ("1 > 0 ? 2 : 3", 2.0),
    ("if(1 > 0, 2, 3)", 2.0),
    ("if (1 > 0, 2, 3)", 2.0),
    ("if((1 > 0), 2, 3)", 2.0),
    ("if(min(1, 2) > 0, 2, 3)", 2.0),
    ("if (1 > 0, 2, 3) 5", 10.0),
    ("2 (3)", 6.0),
    ("1 < = 2", 1.0),
]

# A comment is no part of the text to ExprTk's lexer, so what it holds is not
# read. (The printer refuses a comment; the engine's own reading never did.)
COMMENTED = [
    ("2 /* ; ~ null := */ + 1", 3.0),
    ("2 # var x := 1;", 2.0),
    ("2 // if (1) 2", 2.0),
]

NF = pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
RM = pytest.mark.skipif(not bngsim.HAS_RULEMONKEY, reason="RuleMonkey not compiled in")


# ─── NFsim's shim ─────────────────────────────────────────────────────────────


@NF
@pytest.mark.parametrize(("form", "expr"), STATEMENTS, ids=[e for _, e in STATEMENTS])
def test_nfsim_refuses_a_statement_form(tmp_path, data_dir, form, expr):
    """Refused naming the form and quoting the function as written; each of
    these ran before, and read 2, 0, NaN or 1."""
    out = harness._run(tmp_path, data_dir, "nf", expr)
    assert out.startswith("REFUSED"), out
    assert f"{form} is not part of a BNGL expression" in out, out
    assert f"Expression '{expr}'" in out, out


@RM
@pytest.mark.parametrize(("form", "expr"), STATEMENTS, ids=[e for _, e in STATEMENTS])
def test_the_printer_refuses_the_same_file(tmp_path, data_dir, form, expr):
    """The oracle: RuleMonkey's function goes through the printer, which
    refuses every text NFsim's shim now refuses."""
    out = harness._run(tmp_path, data_dir, "rm", expr)
    assert out.startswith("REFUSED"), out


@NF
@pytest.mark.parametrize(
    ("expr", "value"), ACCEPTED + COMMENTED, ids=[e for e, _ in ACCEPTED + COMMENTED]
)
def test_nfsim_still_runs_an_expression(tmp_path, data_dir, expr, value):
    out = harness._run(tmp_path, data_dir, "nf", expr)
    assert out == f"RAN {value}", out


@NF
@pytest.mark.parametrize("index", ["Atot - 7", "Atot - 6", "Atot * 1e8"])
def test_nfsim_reads_no_vector_out_of_bounds(tmp_path, data_dir, monkeypatch, index):
    """The function reads the observable Atot, which is 10. The first index is
    3, the vector's last element; the second is 4, one past its end, and read
    whatever lay there; the third ended the process with a bus error. With the
    block refused no vector is declared: each is refused, and the child exits
    0 (``_run`` asserts it)."""
    reading_atot = harness.XML.replace(
        "<ListOfReferences>\n",
        '<ListOfReferences>\n          <Reference name="Atot" type="Observable"/>\n',
    )
    assert reading_atot != harness.XML
    monkeypatch.setattr(harness, "XML", reading_atot)
    assert harness._run(tmp_path, data_dir, "nf", "Atot + 1") == "RAN 11.0"
    out = harness._run(tmp_path, data_dir, "nf", f"~{{var v[4] := {{1, 2, 3, 4}}; v[{index}]}}")
    assert out.startswith("REFUSED"), out
    assert "ExprTk's multi-statement block '~' is not part of a BNGL expression" in out, out


@NF
@pytest.mark.parametrize(
    ("form", "expr"),
    [("ExprTk's assignment '+='", "Atot += 1"), ("ExprTk's assignment ':='", "Atot := 5")],
)
def test_nfsim_refuses_a_write_to_what_the_function_reads(
    tmp_path, data_dir, monkeypatch, form, expr
):
    """The shim registers what a function references as plain variables, so an
    assignment to one compiled: ``Atot += 1`` read 12 with Atot at 10, having
    written the observable's count at each evaluation."""
    reading_atot = harness.XML.replace(
        "<ListOfReferences>\n",
        '<ListOfReferences>\n          <Reference name="Atot" type="Observable"/>\n',
    )
    monkeypatch.setattr(harness, "XML", reading_atot)
    out = harness._run(tmp_path, data_dir, "nf", expr)
    assert out.startswith("REFUSED"), out
    assert f"{form} is not part of a BNGL expression" in out, out


# ─── The host's evaluator, as it reads a text without Python ─────────────────


@pytest.fixture
def engine(tmp_path):
    """A model with parameters k = 3 and j = 4, and the engine's own reading of
    a function's text in place of the printer's."""
    net = tmp_path / "probe.net"
    net.write_text(
        "begin parameters\n    1 k 3.0\n    2 j 4.0\nend parameters\n"
        "begin observables\n    1 Molecules zz_obs A\nend observables\n"
        "begin functions\n    1 zz_f0() 0\nend functions\n"
        "begin species\n    1 A() 1.0\nend species\n"
        "begin reactions\n    1 1 0 zz_f0 #_R1\nend reactions\n"
        "begin groups\n    1 zz_obs 1\nend groups\n"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        core = bngsim.Model.from_net(str(net))._core
    was = _bngsim_core._print_through_tree(False)
    yield core
    _bngsim_core._print_through_tree(was)


def _value(core, text: str) -> float:
    with contextlib.redirect_stderr(io.StringIO()):
        core.set_function_eval_expression("zz_f0", text)
        return core._eval_functions(0.0, [1.0])["zz_f0"]


@pytest.mark.parametrize(
    ("form", "expr"), STATEMENTS + HOST_ONLY, ids=[e for _, e in STATEMENTS + HOST_ONLY]
)
def test_the_host_refuses_a_statement_form(engine, form, expr):
    """Refused naming the form; no refused text has written a parameter (the
    assignments wrote k, at every evaluation)."""
    with pytest.raises(Exception, match=re.escape(form)) as raised:
        _value(engine, expr)
    assert f"Expression '{expr}'" in str(raised.value)
    assert engine.get_param("k") == 3.0
    assert engine.get_param("j") == 4.0
    # The function is left as it was, and the evaluator takes the next text.
    assert _value(engine, "k * j") == 12.0


@pytest.mark.parametrize(
    ("form", "expr"), STATEMENTS + HOST_ONLY, ids=[e for _, e in STATEMENTS + HOST_ONLY]
)
def test_the_printer_refuses_what_the_host_refuses(engine, form, expr):
    """The oracle for the host's path: the same text through the printer."""
    _bngsim_core._print_through_tree(True)
    with pytest.raises(Exception, match="did not compile"):
        _value(engine, expr)


@pytest.mark.parametrize(
    ("expr", "value"), ACCEPTED + COMMENTED, ids=[e for e, _ in ACCEPTED + COMMENTED]
)
def test_the_host_still_reads_an_expression(engine, expr, value):
    assert _value(engine, expr) == value


@pytest.mark.parametrize(("expr", "value"), ACCEPTED, ids=[e for e, _ in ACCEPTED])
def test_the_printer_reads_the_same_value(engine, expr, value):
    """What the host's own reading accepts of these, the printer accepts, with
    the same value: the refusal took nothing the printer reads."""
    _bngsim_core._print_through_tree(True)
    assert _value(engine, expr) == value


def test_a_parameter_named_for_a_statement_is_read(tmp_path):
    """A model's own ``var`` and ``null`` are registered under other keys, and
    the text is read after that remap: they are names, not statements."""
    net = tmp_path / "named.net"
    net.write_text(
        "begin parameters\n    1 var 2.0\n    2 null 5.0\nend parameters\n"
        "begin observables\n    1 Molecules zz_obs A\nend observables\n"
        "begin functions\n    1 zz_f0() var + null\nend functions\n"
        "begin species\n    1 A() 1.0\nend species\n"
        "begin reactions\n    1 1 0 zz_f0 #_R1\nend reactions\n"
        "begin groups\n    1 zz_obs 1\nend groups\n"
    )
    was = _bngsim_core._print_through_tree(False)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            core = bngsim.Model.from_net(str(net))._core
            assert core._eval_functions(0.0, [1.0])["zz_f0"] == 7.0
            core.set_function_eval_expression("zz_f0", "var * null")
            assert core._eval_functions(0.0, [1.0])["zz_f0"] == 10.0
    finally:
        _bngsim_core._print_through_tree(was)


def test_exprtk_still_names_what_it_refuses(engine):
    """A text ExprTk itself refuses is reported by ExprTk, as before: the loop
    that is turned off is named, not the declaration inside it."""
    with pytest.raises(Exception, match="reserved symbol 'for'"):
        _value(engine, "for (var i := 0; i < 1; i += 1) { 1 }")


# ExprTk's reserved words, as the printer lists them from exprtk.hpp, each in
# the places a keyword compiles: alone, called, before an operand, between
# two, and opening a declaration.
_PLACES = (
    "W",
    "W(1)",
    "W(1, 2)",
    "W(1, 2, 3)",
    "W(k, j)",
    "W 1",
    "1 W 2",
    "W x := 1; x",
    "W (1) 2",
    "W[1, 2]",
)


def test_no_reserved_word_compiles_where_the_printer_refuses_it(engine):
    """A keyword an ExprTk refresh adds is on the printer's list (it is read
    off the vendored header) before anyone names it in statement_form(): a
    text built on one that the host's own reading compiles, the printer must
    read too."""
    from bngsim._expr_tree import _RESERVED_WORDS

    assert {"var", "null", "assert", "const", "swap", "if"} <= set(_RESERVED_WORDS)
    compiled = 0
    for word in sorted(_RESERVED_WORDS):
        for place in _PLACES:
            text = place.replace("W", word)
            _bngsim_core._print_through_tree(False)
            try:
                own = _value(engine, text)
            except Exception:  # noqa: BLE001 - refused is the usual answer
                continue
            compiled += 1
            _bngsim_core._print_through_tree(True)
            # Raises where the printer refuses the text.
            assert _value(engine, text) == pytest.approx(own, nan_ok=True), text
    assert compiled > 10  # true, if(), min(1, 2), not(1), 1 and 2, ...
