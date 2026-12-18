"""Issue #2318: BNGL text is read into lines where BNG2.pl ends them.

``generation_source`` split a file with ``str.splitlines()``, which ends a line
at ``\\v``, ``\\f``, ``\\x1c``-``\\x1e``, ``\\x85``, U+2028 and U+2029 as well
as at ``\\n``, and the file was read with universal newlines, which makes a
line break of a lone ``\\r``. BNG2.pl ends a line at ``\\n`` only. So the text
after one of these characters in a ``#`` comment was handed to BNG2.pl as a line
of the model: ``k2 5  # from the paper<U+2028>see 3`` defined a parameter
``see``, and ``# no change here<U+2028>setParameter("k1", 50)`` set k1 to 50,
where BNG2.pl reading the same file does neither.

Every BNGL reader now takes its lines from ``bngsim._bngl_lines``. The oracle
for the loads is BNG2.pl's own reading of the same bytes.
"""

from __future__ import annotations

import inspect
import subprocess

import bngsim
import pytest
from bngsim import _bngl_lines, _bngl_loader, convert
from bngsim._bngpath import resolve_bng
from bngsim.convert import _protocol

_BNG = resolve_bng()
needs_bng2 = pytest.mark.skipif(not _BNG.ok, reason=f"BNG2.pl unavailable: {_BNG.why_not()}")

# What str.splitlines() ends a line at and BNG2.pl does not, and a lone \r,
# which universal newlines made a line break of.
CHARS = {
    "VT": "\v",
    "FF": "\f",
    "FS": "\x1c",
    "GS": "\x1d",
    "RS": "\x1e",
    "NEL": "\x85",
    "LS": " ",
    "PS": " ",
    "CR": "\r",
}
each_char = pytest.mark.parametrize("c", list(CHARS.values()), ids=list(CHARS))

MODEL = """\
begin model
begin parameters
  k1 1.0
{param}
end parameters
begin species
  A() 100
end species
begin reaction rules
  A() -> 0 k1
end reaction rules
end model
{action}
generate_network({{overwrite=>1}})
"""


def _text(param: str = "  k2 5", action: str = "") -> str:
    return MODEL.format(param=param, action=action)


def _bng2_parameters(tmp_path, text: str) -> dict[str, float] | None:
    """The parameters of the network BNG2.pl writes for *text*, read from the
    file's own bytes; ``None`` where BNG2.pl refuses it."""
    work = tmp_path / "bng2"
    work.mkdir()
    (work / "m.bngl").write_bytes(text.encode("utf-8"))
    done = subprocess.run(
        ["perl", str(_BNG.bng2_pl), "m.bngl"], cwd=work, capture_output=True, check=False
    )
    net = work / "m.net"
    if done.returncode or not net.exists():
        return None
    block = net.read_bytes().decode("utf-8").split("begin parameters")[1]
    out = {}
    for line in block.split("end parameters")[0].split("\n"):
        fields = line.split("#")[0].split()
        if len(fields) >= 3:
            out[fields[1]] = float(fields[2])
    return out


def _loaded_parameters(tmp_path, text: str) -> dict[str, float]:
    path = tmp_path / "m.bngl"
    path.write_bytes(text.encode("utf-8"))
    model = bngsim.Model.from_bngl(str(path), cache=False)
    return {name: float(model.get_param(name)) for name in model.param_names}


# ── the lines themselves ─────────────────────────────────────────────────────


@each_char
def test_a_line_ends_at_a_newline_only(c):
    assert _bngl_lines.bngl_lines(f"a{c}b\nc") == [f"a{c}b", "c"]


def test_lines_are_split_as_splitlines_splits_at_newlines():
    """Where the text holds only \\n and \\r\\n endings, the lines are the ones
    str.splitlines() gives: no empty last line after a final newline, none for
    empty text, an empty one for a blank line."""
    for text in ("", "a", "a\n", "a\nb", "a\n\nb\n", "\n", "a\r\nb\r\n", "\r\n"):
        assert _bngl_lines.bngl_lines(text) == text.splitlines(), repr(text)


def test_a_file_with_windows_line_endings_reads_as_the_unix_file(tmp_path):
    unix = _text()
    (tmp_path / "u.bngl").write_bytes(unix.encode("utf-8"))
    (tmp_path / "w.bngl").write_bytes(unix.replace("\n", "\r\n").encode("utf-8"))
    read = _bngl_lines.read_bngl_text
    assert read(tmp_path / "w.bngl", "strict") == read(tmp_path / "u.bngl", "strict") == unix


def test_a_lone_carriage_return_is_read_as_it_is(tmp_path):
    """No line break is made of it: BNG2.pl makes none."""
    path = tmp_path / "m.bngl"
    path.write_bytes(b"k2 5 # a\rsee 3\n")
    assert _bngl_lines.read_bngl_text(path, "strict") == "k2 5 # a\rsee 3\n"


def test_a_byte_that_is_not_utf8_is_read_as_the_caller_asks(tmp_path):
    path = tmp_path / "m.bngl"
    path.write_bytes(b"k 1 # caf\xe9\n")
    kept = _bngl_lines.read_bngl_text(path, "surrogateescape")
    assert kept.encode("utf-8", "surrogateescape") == b"k 1 # caf\xe9\n"
    assert _bngl_lines.read_bngl_text(path, "replace") == "k 1 # caf�\n"


# ── what BNG2.pl is handed ───────────────────────────────────────────────────


@each_char
def test_text_after_the_character_in_a_comment_stays_in_the_comment(c):
    """The issue's two cases, as the text BNG2.pl is given: the parameter line
    and the commented-out action each stay one line."""
    param = f"  k2 5  # from the paper{c}see 3"
    kept = _bngl_loader.generation_source(_text(param=param))
    assert param + "\n" in kept
    assert "\nsee 3" not in kept

    action = f'# no change here{c}setParameter("k1", 50)'
    kept = _bngl_loader.generation_source(_text(action=action))
    assert "setParameter" not in kept


def test_an_action_on_a_line_of_its_own_is_still_kept():
    """The control for the case above: the same action, uncommented, is part of
    what BNG2.pl generates from."""
    kept = _bngl_loader.generation_source(_text(action='setParameter("k1", 50)'))
    assert '\nsetParameter("k1", 50)\n' in kept


@each_char
def test_a_commented_out_read_does_not_turn_the_cache_off(c):
    kept = _bngl_loader.generation_source(_text(param=f'  k2 5 # was{c}readFile({{file=>"p"}})'))
    assert not _bngl_loader._reads_other_files(kept)
    assert _bngl_loader._reads_other_files(kept + 'readFile({file=>"p"})\n')


@each_char
def test_a_commented_out_table_in_the_parameters_block_is_not_refused(tmp_path, c):
    path = tmp_path / "m.bngl"
    path.write_bytes(_text(param=f'  k2 5 # was{c}kt tfun("f.tfun", time)').encode("utf-8"))
    _bngl_loader._refuse_tables_in_parameters(path, tmp_path)
    path.write_bytes(_text(param='  kt tfun("f.tfun", time)').encode("utf-8"))
    with pytest.raises(bngsim.ModelError, match="declares a table in its parameters block"):
        _bngl_loader._refuse_tables_in_parameters(path, tmp_path)


# ── the readers in convert ───────────────────────────────────────────────────


@each_char
def test_a_commented_out_action_is_not_part_of_the_protocol(c):
    text = _text() + f'# not run{c}simulate({{method=>"ode",t_end=>10,n_steps=>5}})\n'
    verbs = [verb for verb, _args in _protocol._iter_action_calls(text)]
    assert verbs == ["generate_network"]
    verbs = [verb for verb, _args in _protocol._iter_action_calls(text.replace(c, "\n"))]
    assert verbs == ["generate_network", "simulate"]


@each_char
def test_a_commented_out_parameter_is_not_declared(c):
    declared = convert._declared(_text(param=f"  k2 5  # from the paper{c}see 3"))
    assert declared is not None
    assert [name for name, _value in declared[0]] == ["k1", "k2"]


def test_a_protocol_file_with_a_lone_carriage_return_keeps_it(tmp_path):
    path = tmp_path / "m.bngl"
    path.write_bytes(_text(action="# a\rsimulate({t_end=>1})").encode("utf-8"))
    assert "# a\rsimulate" in _protocol._read_text(path)
    assert "# a\rsimulate" in _protocol._read_text(str(path))


def test_no_reader_of_bngl_text_splits_with_splitlines():
    """The readers the issue lists, and the ones that read the file: none
    calls str.splitlines() or reads with universal newlines."""
    readers = (
        _bngl_loader.generation_source,
        _bngl_loader._reads_other_files,
        _bngl_loader._refuse_tables_in_parameters,
        _bngl_loader.bngl_to_net,
        convert._declared,
        convert._not_as_generated,
        _protocol._logical_lines,
        _protocol._read_text,
    )
    for reader in readers:
        source = inspect.getsource(reader)
        assert ".splitlines(" not in source, reader.__name__
        assert ".read_text(" not in source, reader.__name__


# ── the loads, against BNG2.pl's reading of the same bytes ───────────────────


@needs_bng2
@each_char
def test_a_parameter_in_a_comment_is_not_defined(tmp_path, c):
    text = _text(param=f"  k2 5  # from the paper{c}see 3")
    want = _bng2_parameters(tmp_path, text)
    assert want == {"k1": 1.0, "k2": 5.0}
    assert _loaded_parameters(tmp_path, text) == want


@needs_bng2
@each_char
def test_a_commented_out_action_does_not_take_effect(tmp_path, c):
    text = _text(action=f'# no change here{c}setParameter("k1", 50)')
    want = _bng2_parameters(tmp_path, text)
    assert want == {"k1": 1.0, "k2": 5.0}
    assert _loaded_parameters(tmp_path, text) == want


@needs_bng2
@each_char
def test_outside_a_comment_the_line_is_bng2s_to_accept_or_refuse(tmp_path, c):
    """``k2 5<c>k3 6`` is one line to BNG2.pl, which refuses it for each of
    these characters; it was two parameters here. ``<c>k2 5`` it accepts where
    the character is white space to it, and refuses otherwise."""
    for n, param in enumerate((f"  k2 5{c}k3 6", f"  {c}k2 5", f"  k2 5{c}")):
        text = _text(param=param)
        work = tmp_path / str(n)
        work.mkdir()
        want = _bng2_parameters(work, text)
        if want is None:
            with pytest.raises(bngsim.ModelError, match="BNG2.pl failed"):
                _loaded_parameters(work, text)
        else:
            assert _loaded_parameters(work, text) == want


@needs_bng2
def test_a_file_with_windows_line_endings_loads_as_it_did(tmp_path):
    text = _text(action='setParameter("k1", 50)')
    want = _bng2_parameters(tmp_path, text)
    assert want == {"k1": 50.0, "k2": 5.0}
    assert _loaded_parameters(tmp_path, text.replace("\n", "\r\n")) == want
