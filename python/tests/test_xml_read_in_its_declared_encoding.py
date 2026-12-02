"""A SED-ML document, its SBML and an OMEX manifest are read in the encoding XML names.

Issue #1881: ``read_sedml_protocol`` decoded a SED-ML file, and the SBML beside it
that a change reads, as strict UTF-8, and so did the OMEX manifest reader and the
converter's check of the SBML it wrote. XML names its own encoding (a byte-order
mark, or the XML declaration, or else UTF-8), so a file declared and saved in
ISO-8859-1 or UTF-16 is valid XML, which libSBML reads; these reads raised a bare
``UnicodeDecodeError`` naming neither the file nor the encoding.
"""

from __future__ import annotations

import codecs
import re
import warnings
import zipfile

import bngsim
import pytest
from bngsim import ConversionError
from bngsim._xml_text import read_xml_text, xml_codec, xml_text
from bngsim.convert import read_omex, read_sedml_protocol

SBML_NS = "http://www.sbml.org/sbml/level3/version2/core"
SEDML_NS = "http://sed-ml.org/sed-ml/level1/version3"

# A -> B, k = 1, A(0) = 100, in a compartment of size 2; a comment holds a
# letter outside ASCII, so the encoding decides its bytes.
SBML = (
    f'<sbml xmlns="{SBML_NS}" level="3" version="2"><model id="m"><!-- cafè -->'
    '<listOfCompartments><compartment id="C" spatialDimensions="3" size="2" constant="true"/>'
    "</listOfCompartments><listOfSpecies>"
    '<species id="A" compartment="C" initialConcentration="100"'
    ' hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
    '<species id="B" compartment="C" initialConcentration="0" hasOnlySubstanceUnits="false"'
    ' boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters>'
    '<parameter id="k" value="1" constant="true"/></listOfParameters></model></sbml>'
)

# One step of a model whose A starts at an amount of 60, which needs the SBML's
# compartment size to read as a concentration (30).
CHANGE = (
    '<changeAttribute target="/sbml:sbml/sbml:model/sbml:listOfSpecies/'
    'sbml:species[@id=\'A\']/@initialAmount" newValue="60"/>'
)
SEDML = (
    f'<sedML xmlns="{SEDML_NS}" xmlns:sbml="{SBML_NS}" level="1" version="3"><!-- café -->'
    '<listOfSimulations><uniformTimeCourse id="s" initialTime="0" outputStartTime="0" '
    'outputEndTime="1" numberOfPoints="10"><algorithm kisaoID="KISAO:0000019"/>'
    "</uniformTimeCourse></listOfSimulations><listOfModels>"
    f'<model id="m" language="urn:sedml:language:sbml" source="model.xml"><listOfChanges>{CHANGE}'
    "</listOfChanges></model></listOfModels><listOfTasks>"
    '<task id="t" modelReference="m" simulationReference="s"/></listOfTasks>'
    '<listOfDataGenerators><dataGenerator id="dg_A"><listOfVariables>'
    '<variable id="A" target="/sbml:sbml/sbml:model/sbml:listOfSpecies/sbml:species[@id=\'A\']"'
    ' taskReference="t"/></listOfVariables><math xmlns="http://www.w3.org/1998/Math/MathML">'
    "<ci>A</ci></math></dataGenerator></listOfDataGenerators></sedML>"
)

# (Python codec, the name the declaration gives, a byte-order mark to put first)
ENCODINGS = {
    "utf-8": ("utf-8", "UTF-8", b""),
    "iso-8859-1": ("latin-1", "ISO-8859-1", b""),
    "utf-16": ("utf-16", "UTF-16", b""),  # Python's utf-16 writes its own mark
    "utf-16-le-no-mark": ("utf-16-le", "UTF-16", b""),
    "utf-16-be-no-mark": ("utf-16-be", "UTF-16", b""),
    "utf-8-with-mark": ("utf-8", "UTF-8", b"\xef\xbb\xbf"),
    "utf-32": ("utf-32", "UTF-32", b""),  # its mark begins with UTF-16-LE's
    "utf-32-le-no-mark": ("utf-32-le", "UTF-32", b""),
    "utf-32-be-no-mark": ("utf-32-be", "UTF-32", b""),
}


def _saved(tmp_path, name, body, key):
    codec, declared, mark = ENCODINGS[key]
    path = tmp_path / name
    path.write_bytes(mark + (f'<?xml version="1.0" encoding="{declared}"?>' + body).encode(codec))
    return path


def _read(sedml, sbml=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_sedml_protocol(sedml, sbml=sbml)


def _steps(spec):
    return [(getattr(s, "kind", None), getattr(s, "value", None)) for s in spec.steps]


# ─── the SED-ML itself ──────────────────────────────────────────────────────


@pytest.mark.parametrize("key", sorted(ENCODINGS))
@pytest.mark.parametrize("as_str", [False, True], ids=["Path", "str"])
def test_a_sedml_file_reads_in_the_encoding_it_declares(tmp_path, key, as_str):
    path = _saved(tmp_path, f"{key}.sedml", SEDML, key)
    want = _steps(_read(_saved(tmp_path, "utf8.sedml", SEDML, "utf-8")))
    assert _steps(_read(str(path) if as_str else path)) == want


# ─── the SBML a change reads ────────────────────────────────────────────────


@pytest.mark.parametrize("key", sorted(ENCODINGS))
def test_the_sbml_beside_it_reads_in_the_encoding_it_declares(tmp_path, key):
    # The initialAmount needs the SBML's compartment size: 60 in C = 2 is a
    # concentration of 30. Read from a file in another encoding, it was a bare
    # UnicodeDecodeError; Model.from_sbml loads the same file.
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    sbml = _saved(tmp_path, f"{key}.xml", SBML, key)
    spec = _read(sedml, sbml=sbml)
    set_a = [s for s in spec.steps if getattr(s, "kind", None) == "set_concentration"]
    assert [(s.value) for s in set_a] == [30.0]
    assert _read(sedml, sbml=str(sbml)).steps == spec.steps
    if not key.startswith("utf-32"):  # libSBML's reader has no UTF-32
        bngsim.Model.from_sbml(str(sbml))  # libSBML reads it too


# ─── the OMEX manifest ──────────────────────────────────────────────────────


@pytest.mark.parametrize("key", ["iso-8859-1", "utf-16"])
def test_an_omex_manifest_reads_in_the_encoding_it_declares(tmp_path, key):
    codec, declared, _mark = ENCODINGS[key]
    manifest = (
        f'<?xml version="1.0" encoding="{declared}"?>'
        '<omexManifest xmlns="http://identifiers.org/combine.specifications/omex-manifest">'
        "<!-- café -->"
        '<content location="." format="http://identifiers.org/combine.specifications/omex"/>'
        '<content location="./model.xml" format="http://identifiers.org/combine.specifications/'
        'sbml" master="true"/></omexManifest>'
    ).encode(codec)
    archive = tmp_path / "a.omex"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.xml", manifest)
        zf.writestr("model.xml", ('<?xml version="1.0" encoding="UTF-8"?>' + SBML).encode())
    arch = read_omex(archive, extract_dir=tmp_path / "ex")
    assert [e.location for e in arch.entries if e.location.endswith("model.xml")] == [
        "./model.xml"
    ]


# ─── what cannot be read says why ───────────────────────────────────────────


def test_a_file_that_is_not_in_its_declared_encoding_names_both(tmp_path):
    # Declared UTF-8, saved as ISO-8859-1: not valid XML, and said so by name.
    path = tmp_path / "liar.sedml"
    path.write_bytes(('<?xml version="1.0" encoding="UTF-8"?>' + SEDML).encode("latin-1"))
    with pytest.raises(ConversionError, match=r"liar\.sedml is not valid UTF-8, read as its XML"):
        _read(path)


def test_an_encoding_python_does_not_know_is_named(tmp_path):
    path = tmp_path / "odd.sedml"
    path.write_bytes(
        ('<?xml version="1.0" encoding="X-NO-SUCH"?>' + SEDML).encode("ascii", "replace")
    )
    with pytest.raises(ConversionError, match=r"odd\.sedml is in the encoding 'X-NO-SUCH'"):
        _read(path)


@pytest.mark.parametrize("wide", ["UTF-16", "UTF-32"])
def test_a_declared_wide_encoding_on_8_bit_bytes_is_refused_not_misread(tmp_path, wide):
    # Declared UTF-16 or UTF-32 and saved as ASCII: read so it is characters the
    # file does not hold, and the parse error after would name no encoding.
    path = tmp_path / "narrow.sedml"
    path.write_bytes((f'<?xml version="1.0" encoding="{wide}"?>' + SEDML).encode("utf-8"))
    with pytest.raises(ConversionError, match=rf"narrow\.sedml declares '{wide}' but has no byte"):
        _read(path)


def test_an_encoding_that_cannot_read_its_own_declaration_is_refused():
    # cp037 (EBCDIC) declared on ASCII bytes decodes without error, to nothing
    # the file says.
    data = b'<?xml version="1.0" encoding="cp037"?><a/>'
    with pytest.raises(ConversionError, match="does not read back its own declaration"):
        read_xml_text(data, "f")


@pytest.mark.parametrize("codec", ["unicode_escape", "hex"])
def test_a_codec_no_document_is_written_in_is_refused(tmp_path, codec):
    # unicode_escape would turn the text \x41 into A; hex is not text at all.
    path = tmp_path / "odd.sedml"
    path.write_bytes(f'<?xml version="1.0" encoding="{codec}"?>{SEDML}'.encode())
    with pytest.raises(ConversionError, match=rf"odd\.sedml names '{codec}'.*no XML document"):
        _read(path)


def test_an_inline_document_with_a_mark_is_a_document_not_a_path():
    # A string read from a file with its mark kept: it was taken for a path.
    text = "\ufeff" + '<?xml version="1.0" encoding="UTF-16"?>' + SEDML
    want = _steps(_read('<?xml version="1.0" encoding="UTF-8"?>' + SEDML))
    assert _steps(_read(text)) == want


# ─── the SBML loader's own reading ──────────────────────────────────────────


def test_the_text_a_refusal_quotes_is_decoded_as_declared(tmp_path):
    # The loader's own reading of a file, for the excerpt an error quotes.
    from bngsim._sbml_loader import _document_text

    path = tmp_path / "m.xml"
    path.write_bytes(('<?xml version="1.0" encoding="ISO-8859-1"?>' + SBML).encode("latin-1"))
    assert "caf\u00e8" in _document_text(path)


# ─── SBML handed over as a string ───────────────────────────────────────────


@pytest.mark.parametrize("declared", ["ISO-8859-1", "UTF-16"])
def test_an_sbml_string_declaring_another_encoding_is_read_as_its_characters(declared):
    # libSBML reads a string as UTF-8 bytes; with the declaration left as given
    # it read them as ISO-8859-1 ("AnÃ©") or as UTF-16 (no model at all).
    text = f'<?xml version="1.0" encoding="{declared}"?>' + SBML.replace(
        'species id="A"', 'species id="A" name="An\u00e9"'
    )
    described = str(bngsim.Model.from_sbml_string("\ufeff" + text).describe())
    assert 'A "An\u00e9"' in described


def test_an_sbml_file_beside_that_does_not_decode_is_refused_by_name(tmp_path):
    # Declared windows-1252, holding byte 0x81, which it lacks: the targets the
    # SBML gives cannot be read, and saying so beats reading on without them.
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    sbml = tmp_path / "m.xml"
    sbml.write_bytes(
        b'<?xml version="1.0" encoding="windows-1252"?>'
        + SBML.encode("ascii", "replace").replace(b"<model ", b"<model name='\x81' ", 1)
    )
    with pytest.raises(ConversionError, match=r"m\.xml is not valid windows-1252"):
        _read(sedml, sbml=sbml)


def _zipped(body: bytes) -> bytes:
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("m.xml", body)
    return buf.getvalue()


@pytest.mark.parametrize("suffix", [".xml.gz", ".xml.bz2", ".xml.zip", ".xml"])
def test_a_compressed_sbml_file_beside_is_refused_by_name(tmp_path, suffix):
    # Read as text, it raised a bare UnicodeDecodeError; it is said to be
    # compressed, whole, cut short or with bytes after it, whatever its name.
    import bz2
    import gzip

    body = ('<?xml version="1.0" encoding="UTF-8"?>' + SBML).encode()
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    for data in (
        gzip.compress(body),
        gzip.compress(body)[:40],
        gzip.compress(body) + b"GARBAGE",
        bz2.compress(body),
        _zipped(body),
        _zipped(body)[:30],
    ):
        sbml = tmp_path / f"m{suffix}"
        sbml.write_bytes(data)
        with pytest.raises(ConversionError, match=rf"m{re.escape(suffix)} is compressed"):
            _read(sedml, sbml=sbml)


def test_an_sbml_file_named_bz2_that_is_not_compressed_reads_as_before(tmp_path):
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    sbml = tmp_path / "m.xml.bz2"
    sbml.write_bytes(('<?xml version="1.0" encoding="UTF-8"?>' + SBML).encode())
    spec = _read(sedml, sbml=sbml)
    assert [s.value for s in spec.steps if getattr(s, "kind", None) == "set_concentration"] == [
        30.0
    ]


def test_a_net_source_is_skipped_by_the_sbml_reader_not_refused(tmp_path):
    # write_sedml reads a spec's model source for its SBML targets; a .net with a
    # Latin-1 comment is not SBML, and is skipped as one that does not parse is.
    from bngsim.convert._sedml import _sbml_text

    net = tmp_path / "m.net"
    net.write_bytes("# Mod\u00e8le\nbegin parameters\nend parameters\n".encode("latin-1"))
    assert _sbml_text(net) is None
    assert _sbml_text(str(net)) is None


# ─── the decoder ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("data", "codec"),
    [
        (b"\xef\xbb\xbf<a/>", "utf-8-sig"),
        (b"\xff\xfe<\x00a\x00/\x00>\x00", "utf-16"),
        ('<?xml version="1.0"?><a/>'.encode("utf-16-le"), "utf-16-le"),
        ('<?xml version="1.0"?><a/>'.encode("utf-16-be"), "utf-16-be"),
        (b"<?xml version='1.0' encoding = 'ISO-8859-1'?><a/>", "ISO-8859-1"),
        (b"<a/>", "utf-8"),
        ("<a/>".encode("utf-32"), "utf-32"),
        ('<?xml version="1.0"?><a/>'.encode("utf-32-le"), "utf-32-le"),
        ('<?xml version="1.0"?><a/>'.encode("utf-32-be"), "utf-32-be"),
        (b'<?xml-stylesheet href="s" encoding="utf-16"?><a/>', "utf-8"),
        ("<sbml/>".encode("utf-16-le"), "utf-16-le"),
        ("  <sbml/>".encode("utf-16-be"), "utf-16-be"),
        ('\n<?xml version="1.0"?><a/>'.encode("utf-32-le"), "utf-32-le"),
        ("\n<a/>".encode("utf-32-be"), "utf-32-be"),
    ],
    ids=[
        "utf-8-mark",
        "utf-16-mark",
        "utf-16-le",
        "utf-16-be",
        "declared",
        "none",
        "utf-32-mark",
        "utf-32-le",
        "utf-32-be",
        "stylesheet-is-no-declaration",
        "utf-16-le-no-declaration",
        "utf-16-be-whitespace-first",
        "utf-32-le-whitespace-first",
        "utf-32-be-whitespace-first",
    ],
)
def test_the_codec_is_xml_s(data, codec):
    assert xml_codec(data)[0] == codec


def test_the_declaration_then_names_utf8_as_libsbml_is_handed_it():
    # libSBML reads a Python string as UTF-8 bytes: a declaration still saying
    # UTF-16 would send it to read them as UTF-16.
    text = xml_text('<?xml version="1.0" encoding="UTF-16"?><a>é</a>'.encode("utf-16"))
    assert text == '<?xml version="1.0" encoding="UTF-8"?><a>é</a>'
    assert read_xml_text(
        b"<a>\xe9</a>".replace(b"<a>", b'<?xml version="1.0" encoding="latin-1"?><a>'), "x"
    ) == ('<?xml version="1.0" encoding="UTF-8"?><a>é</a>')


def test_bytes_that_do_not_decode_give_none_where_a_check_wants_none():
    assert xml_text(b'<?xml version="1.0" encoding="UTF-8"?><a>\xe9</a>') is None


def test_the_declaration_decides_bytes_that_utf8_would_also_read():
    # C3 A9 is "é" in UTF-8 and "Ã©" in ISO-8859-1: declared ISO-8859-1, XML
    # reads the latter, as libSBML does. The BioModels fetch read UTF-8 first.
    data = b'<?xml version="1.0" encoding="ISO-8859-1"?><a>\xc3\xa9</a>'
    assert read_xml_text(data, "f").endswith("<a>\u00c3\u00a9</a>")


def test_a_bad_byte_is_counted_from_the_file_s_start_past_a_mark():
    with pytest.raises(ConversionError, match=r"byte 0x80 at 6\)"):
        read_xml_text(b"\xef\xbb\xbf<a>\x80</a>", "f")


def test_utf7_is_refused_as_rewriting_the_text():
    data = b'<?xml version="1.0" encoding="utf-7"?><a>+AGEAYgBj-</a>'
    with pytest.raises(ConversionError, match="no XML document is written in"):
        read_xml_text(data, "f")


def test_an_omex_stores_a_string_s_declaration_as_utf8(tmp_path):
    # Issue #1881: a string payload is stored as UTF-8 bytes; left declaring
    # ISO-8859-1, a reader decoded them as that ("ModÃ¨le").
    from bngsim.convert import write_omex

    body = SBML.replace('species id="A"', 'species id="A" name="Mod\u00e8le"')
    out = tmp_path / "a.omex"
    write_omex(out, sbml='<?xml version="1.0" encoding="ISO-8859-1"?>' + body)
    with zipfile.ZipFile(out) as zf:
        stored = zf.read("model.xml")
    assert stored.startswith(b'<?xml version="1.0" encoding="UTF-8"?>')
    assert "Mod\u00e8le" in xml_text(stored)


def test_a_mark_that_disagrees_with_the_declaration_is_refused():
    # XML 1.0, Appendix F: a UTF-8 mark beside encoding="UTF-16" is an error.
    data = b'\xef\xbb\xbf<?xml version="1.0" encoding="UTF-16"?><a/>'
    with pytest.raises(
        ConversionError, match="UTF-8 by its byte-order mark but declares 'UTF-16'"
    ):
        read_xml_text(data, "f")
    # A mark beside a declaration of its own family is read.
    assert xml_text(b'\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?><a/>') is not None


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be", "utf-32-le"])
def test_wide_text_with_no_mark_that_declares_another_encoding_is_refused(codec):
    # Told by its first bytes, as a mark tells it: a declaration of another
    # encoding contradicts them.
    data = '<?xml version="1.0" encoding="ISO-8859-1"?><a>\u00e9</a>'.encode(codec)
    with pytest.raises(ConversionError, match="by its first bytes but declares 'ISO-8859-1'"):
        read_xml_text(data, "f")


def test_ascii_declared_behind_a_utf8_mark_is_read():
    # ASCII is UTF-8's own subset: no contradiction.
    assert xml_text(b'\xef\xbb\xbf<?xml version="1.0" encoding="US-ASCII"?><a/>') is not None


def test_hz_is_refused_as_rewriting_the_text():
    data = b'<?xml version="1.0" encoding="hz"?><a>~{</a>'
    with pytest.raises(ConversionError, match="no XML document is written in"):
        read_xml_text(data, "f")


def test_a_declaration_longer_than_200_bytes_is_read_to_its_end():
    data = b'<?xml version="1.0"' + b" " * 220 + b'encoding="ISO-8859-1"?><a>\xe9</a>'
    assert read_xml_text(data, "f").endswith("<a>\u00e9</a>")


def test_an_sbml_file_named_zip_that_is_not_an_archive_reads_as_before(tmp_path):
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    sbml = tmp_path / "m.xml.zip"
    sbml.write_bytes(('<?xml version="1.0" encoding="UTF-8"?>' + SBML).encode())
    spec = _read(sedml, sbml=sbml)
    assert [s.value for s in spec.steps if getattr(s, "kind", None) == "set_concentration"] == [
        30.0
    ]


def test_a_recorded_model_that_does_not_decode_is_a_model_error(monkeypatch):
    # A rebuild reads a recorded BioModels file's bytes as the load did, and a
    # model that cannot be read is a ModelError, as the load says.
    import hashlib

    from bngsim import _rerun

    bad = b'<?xml version="1.0" encoding="windows-1252"?><sbml>\x81</sbml>'
    monkeypatch.setattr(_rerun, "source_text", lambda result: bad)
    source = {"format": "sbml", "sha256": hashlib.sha256(bad).hexdigest()}
    with pytest.raises(bngsim.ModelError, match="is not valid windows-1252"):
        _rerun.build_model(object(), source)


@pytest.mark.parametrize(
    ("declared", "codec"),
    [("ISO-10646-UCS-2", "utf-16"), ("ISO-10646-UCS-4", "utf-32")],
)
def test_xml_s_own_names_for_utf16_and_utf32_are_no_contradiction(declared, codec):
    # XML 1.0 (4.3.3) names them so; Python knows neither name.
    data = f'<?xml version="1.0" encoding="{declared}"?><a>\u00e9</a>'.encode(codec)
    assert read_xml_text(data, "f").endswith("<a>\u00e9</a>")


def test_a_binary_file_is_not_taken_for_utf16():
    # One NUL in two bytes is UTF-16 only where the other is "<" or white space.
    assert xml_codec(b"\x01\x00\x02\x03binary")[0] == "utf-8"


def test_a_long_declaration_behind_a_mark_is_still_checked():
    data = ('<?xml version="1.0"' + " " * 1100 + ' encoding="ISO-8859-1"?><a/>').encode("utf-32")
    with pytest.raises(ConversionError, match="declares 'ISO-8859-1'"):
        read_xml_text(data, "f")


def test_binary_bytes_are_not_taken_for_utf32():
    assert xml_codec(b"\x01\x00\x00\x00\xd8\x00\x00\x00")[0] == "utf-8"
    assert xml_codec(b"\x00\x00\x00\x01binary")[0] == "utf-8"


def test_utf8_declared_us_ascii_reads_as_before():
    # UTF-8 is ASCII's superset, and these files were read as UTF-8: a "Café"
    # in a file declared US-ASCII still reads, as it did.
    data = '<?xml version="1.0" encoding="US-ASCII"?><a>Caf\u00e9</a>'.encode()
    assert read_xml_text(data, "f").endswith("<a>Caf\u00e9</a>")


def test_an_sbml_file_declared_us_ascii_holding_utf8_beside_reads(tmp_path):
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    sbml = tmp_path / "m.xml"
    sbml.write_bytes(
        ('<?xml version="1.0" encoding="US-ASCII"?><!-- Caf\u00e9 -->' + SBML).encode()
    )
    spec = _read(sedml, sbml=sbml)
    assert [s.value for s in spec.steps if getattr(s, "kind", None) == "set_concentration"] == [
        30.0
    ]


@pytest.mark.parametrize(
    "head",
    [
        b"\x00\x00\x00\x20ftypisom\x00\x00",
        b"\x20\x00\x00\x00ftyp\x00\x00",
        b"\n\x00\x00\x00\x00\x00\x11\x00",  # white space, then a NUL unit
    ],
)
def test_a_binary_header_whose_first_unit_looks_wide_is_not_taken_for_it(head):
    # An MP4 opens 00 00 00 20 "ftyp": its first unit is UTF-32 white space,
    # its second is not UTF-32 at all.
    assert xml_codec(head) == ("utf-8", "with no mark or declaration to say otherwise")


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
def test_wide_text_with_no_mark_is_still_told_by_its_first_bytes(codec):
    for doc in (" <a/>", '<?xml version="1.0"?><a/>'):
        assert xml_codec(doc.encode(codec)) == (codec, "as its first bytes say")


def test_a_declaration_past_the_first_kilobyte_is_read():
    data = b'<?xml version="1.0"' + b" " * 1100 + b'encoding="ISO-8859-1"?><a>\xe9</a>'
    assert read_xml_text(data, "f").endswith("<a>\u00e9</a>")


@pytest.mark.parametrize(
    ("mark", "codec", "declared"),
    [
        (codecs.BOM_UTF16_LE, "utf-16-le", "UTF-16BE"),
        (codecs.BOM_UTF16_BE, "utf-16-be", "UTF-16LE"),
        (codecs.BOM_UTF32_LE, "utf-32-le", "UTF-32BE"),
        (b"", "utf-16-le", "UTF-16BE"),
        (b"", "utf-32-be", "UTF-32LE"),
    ],
)
def test_a_byte_order_the_declaration_contradicts_is_refused(mark, codec, declared):
    data = mark + f'<?xml version="1.0" encoding="{declared}"?><a/>'.encode(codec)
    with pytest.raises(ConversionError, match=f"but declares '{declared}'"):
        read_xml_text(data, "f")


@pytest.mark.parametrize(
    ("codec", "declared"),
    [
        ("utf-16-le", "UTF-16LE"),
        ("utf-16-be", "UTF-16BE"),
        ("utf-32-be", "UTF-32BE"),
        ("utf-32-le", "UTF-32LE"),
    ],
)
def test_a_byte_order_the_declaration_agrees_with_reads(codec, declared):
    data = f'<?xml version="1.0" encoding="{declared}"?><a/>'.encode(codec)
    assert read_xml_text(data, "f").endswith("<a/>")


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
@pytest.mark.parametrize("doc", ["<\u540d\u524d/>", "<\u03b1>x</\u03b1>", "\n<\U0001f600/>"])
def test_unmarked_wide_text_whose_second_character_is_not_latin1_is_read(codec, doc):
    # The second code unit says only "not NUL" (and, in UTF-32, a character):
    # a name in Greek or CJK is read, as the first unit says.
    assert read_xml_text(doc.encode(codec), "f") == doc


def test_an_ascii_declaration_s_error_names_the_declared_encoding():
    data = b'<?xml version="1.0" encoding="US-ASCII"?><a>\xe9</a>'
    with pytest.raises(ConversionError, match=r"f is not valid US-ASCII, read as"):
        read_xml_text(data, "f")


@pytest.mark.parametrize("head", [b"<\x00\x01\x02bin", b"\n\x00\x00\xd8\x00\x00"])
def test_bytes_that_only_look_wide_and_do_not_decode_are_not_xml(tmp_path, head):
    # Their first unit is "<" or white space, so they look like UTF-16; they do
    # not decode as it (a cut-short unit, a lone surrogate), so they are not
    # XML: skipped beside a SED-ML file, as a .net source is, not refused.
    from bngsim._xml_text import looks_like_xml
    from bngsim.convert._sedml import _sbml_file_text

    assert xml_codec(head)[1] == "as its first bytes say"
    assert not looks_like_xml(head)
    path = tmp_path / "m.bin"
    path.write_bytes(head)
    assert _sbml_file_text(path, "m.bin") is None


def test_a_binary_main_file_that_only_looks_wide_is_not_sbml():
    from bngsim._biomodels import _is_sbml

    assert _is_sbml(b"<\x00\x01\x02bin", "main.bin", {}) is False


@pytest.mark.parametrize(
    "tail",
    [b"\n", b"\x00\xd8<\x00/\x00a\x00>\x00"],  # an odd byte; a lone surrogate
)
def test_unmarked_wide_sbml_damaged_past_its_head_is_refused_not_skipped(tmp_path, tail):
    # Its head is UTF-16, so it is XML; the damage is its own, and the read
    # says so, naming the file (main raised too), rather than skipping it.
    sedml = _saved(tmp_path, "doc.sedml", SEDML, "utf-8")
    sbml = tmp_path / "m.xml"
    sbml.write_bytes(('<?xml version="1.0" encoding="UTF-16"?>' + SBML).encode("utf-16-le") + tail)
    with pytest.raises(ConversionError, match=r"m\.xml is not valid utf-16-le"):
        _read(sedml, sbml=sbml)


def test_a_wide_head_that_cuts_a_surrogate_pair_is_still_xml():
    # Byte 64 falls inside the emoji's surrogate pair: the head ends mid-unit,
    # which is no error in a file that goes on.
    from bngsim._xml_text import looks_like_xml

    doc = "<a>" + "x" * 28 + "\U0001f600</a>" + "y" * 40
    data = doc.encode("utf-16-le")
    assert data[62:64] == "\U0001f600".encode("utf-16-le")[:2]
    assert looks_like_xml(data)
    assert read_xml_text(data, "f") == doc
