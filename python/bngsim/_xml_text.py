"""An XML document's bytes as text, decoded as XML says (issue #1881).

XML names its own encoding (XML 1.0, Appendix F): a byte-order mark; else, for
UTF-16 or UTF-32 with no mark, the pattern of its first bytes; else the encoding
the XML declaration names; else UTF-8. A file saved in ISO-8859-1 or UTF-16 and
declared so is valid XML, and libSBML reads it; read as strict UTF-8 it raised a
bare ``UnicodeDecodeError`` naming neither the file nor the encoding.

The text returned has its declaration rewritten to name UTF-8, as the text
libSBML is handed must: libSBML reads a Python string as UTF-8 bytes, so a
declaration still naming UTF-16 would be read as UTF-16. ElementTree reads a
string whatever its declaration says.
"""

from __future__ import annotations

import codecs
import re
from typing import Literal

# The XML declaration: "<?xml" and then whitespace, so a processing instruction
# such as <?xml-stylesheet ... encoding="..."?> is not read as one.
_XML_ENCODING = re.compile(
    r"""\A\s*<\?xml\s[^>]*?encoding\s*=\s*["']([A-Za-z][A-Za-z0-9._-]*)["']"""
)

# Codecs Python counts as text encodings that do not read a document's
# characters as characters: they would rewrite its content (unicode_escape turns
# the text \x41 into A), or are not encodings at all.
_NOT_DOCUMENT_ENCODINGS = {
    "unicode-escape",
    "raw-unicode-escape",
    "utf-7",  # rewrites ASCII too: "+AGEAYgBj-" reads as "abc"
    "hz",  # and so does HZ: "~{" opens GB2312
    "idna",
    "punycode",
    "undefined",
}

# (byte-order mark, codec), the four-byte marks first: UTF-32-LE's mark begins
# with UTF-16-LE's.
_MARKS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
# "<" with no mark, in UTF-32. UTF-16 with no mark is told by a NUL in its
# first two bytes, below.
_UNMARKED = (
    (b"\x00\x00\x00<", "utf-32-be"),
    (b"<\x00\x00\x00", "utf-32-le"),
)


# How far into a file its declaration is looked for.
_DECLARATION_WINDOW = 16384


class _Unreadable(Exception):
    """Why a document's bytes cannot be read as text, as a sentence's end."""


def xml_codec(data: bytes) -> tuple[str, str]:
    """The codec XML reads *data* in, and why, as a phrase: ``"as its
    byte-order mark says"``, ``"as its first bytes say"`` (UTF-16 or UTF-32
    with no mark), ``"as its XML declaration says"``, or ``"with no mark or
    declaration to say otherwise"`` (UTF-8)."""
    for mark, name in _MARKS:
        if data.startswith(mark):
            return name, "as its byte-order mark says"
    for start, name in _UNMARKED:
        if data.startswith(start):
            return name, "as its first bytes say"
    if (
        len(data) >= 8
        and data[1:4] == b"\x00\x00\x00"
        and data[0] in _FIRST
        and _unit(data[4:8], "little")
    ):
        return "utf-32-le", "as its first bytes say"  # whitespace or "<" first
    if (
        len(data) >= 8
        and data[:3] == b"\x00\x00\x00"
        and data[3] in _FIRST
        and _unit(data[4:8], "big")
    ):
        return "utf-32-be", "as its first bytes say"
    if len(data) >= 4 and _wide_first_unit(data[:4]):
        # UTF-16 with no mark ("<?", "<sbml", or whitespace first): an XML
        # document holds no NUL, so one of its first two bytes says which order.
        return ("utf-16-le" if data[1] == 0 else "utf-16-be"), "as its first bytes say"
    # With no mark, the declaration is ASCII in any encoding it can name; it
    # ends at the first "?>", read within the first 16 KB, as behind a mark.
    head = data[:_DECLARATION_WINDOW]
    end = head.find(b"?>")
    m = _XML_ENCODING.match(head[: end + 2 if end >= 0 else len(head)].decode("latin-1"))
    if m:
        return m.group(1), "as its XML declaration says"
    return "utf-8", "with no mark or declaration to say otherwise"


def _codec_name(codec: str) -> str:
    try:
        return codecs.lookup(codec).name
    except LookupError:
        return codec


# XML 1.0 (4.3.3) names UTF-16 and UTF-32 so too; Python knows neither name.
_UCS_FAMILIES = {
    "iso-10646-ucs-2": "UTF-16",
    "ucs-2": "UTF-16",
    "csunicode": "UTF-16",
    "iso-10646-ucs-4": "UTF-32",
    "ucs-4": "UTF-32",
    "csucs4": "UTF-32",
}


def _utf_family(codec: str) -> str | None:
    """``"UTF-8"``, ``"UTF-16"`` or ``"UTF-32"`` for a codec of that family, else ``None``."""
    if codec.lower() in _UCS_FAMILIES:
        return _UCS_FAMILIES[codec.lower()]
    try:
        name = codecs.lookup(codec).name
    except LookupError:
        return None
    for family in ("utf-8", "utf-16", "utf-32"):
        if name == family or name.startswith(family + "-"):
            return family.upper()
    return None


# What an XML document's first character is: "<", or white space.
_FIRST = b"< \t\r\n"


def _unit(four: bytes, order: Literal["little", "big"]) -> bool:
    """*four* is a UTF-32 code unit an XML document can hold: a character, not
    NUL. A binary header's next four bytes (MP4's "ftyp") are past U+10FFFF."""
    return 0 < int.from_bytes(four, order) <= 0x10FFFF


def _wide_first_unit(head: bytes) -> bool:
    """*head*'s first UTF-16 code unit is "<" or white space, in one byte order,
    and its second is not NUL: an XML document starts so, and holds no NUL."""
    return head[2:4] != b"\x00\x00" and any(
        head[z] == 0 and head[o] in _FIRST for z, o in ((1, 0), (0, 1))
    )


def _order(codec: str) -> str | None:
    """``"le"`` or ``"be"`` where *codec* names a byte order, else ``None``."""
    name = _codec_name(codec)
    return name[-2:] if name.endswith(("-le", "-be")) else None


def _read_order(data: bytes) -> str:
    """The byte order a UTF-16 or UTF-32 mark, or first bytes, say *data* is in."""
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF16_LE)):
        return "le"
    if data.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF16_BE)):
        return "be"
    return "be" if data[:1] == b"\x00" else "le"  # the high byte, NUL, first


def _named_utf8(text: str) -> str:
    m = _XML_ENCODING.match(text)
    if m:
        text = text[: m.start(1)] + "UTF-8" + text[m.end(1) :]
    return text


def _decode(data: bytes) -> str:
    codec, why = xml_codec(data)
    try:
        info = codecs.lookup(codec)
    except LookupError:
        raise _Unreadable(
            f"is in the encoding {codec!r}, {why}, which Python does not know"
        ) from None
    if not getattr(info, "_is_text_encoding", True) or info.name in _NOT_DOCUMENT_ENCODINGS:
        raise _Unreadable(f"names {codec!r}, {why}, which no XML document is written in")
    if why in ("as its byte-order mark says", "as its first bytes say"):
        # A prefix, decoded for the declaration only: the file is decoded once below.
        declared = _XML_ENCODING.match(data[:_DECLARATION_WINDOW].decode(codec, "replace"))
        named = declared.group(1) if declared else None
        ascii_in_utf8 = _utf_family(codec) == "UTF-8" and named and _codec_name(named) == "ascii"
        if (
            named
            and not ascii_in_utf8
            and (
                _utf_family(named) != _utf_family(codec)
                or _order(named) not in (None, _read_order(data))
            )
        ):
            # XML 1.0, Appendix F: a mark and a declaration that disagree.
            said = "byte-order mark" if why == "as its byte-order mark says" else "first bytes"
            raise _Unreadable(f"is {_utf_family(codec)} by its {said} but declares {named!r}")
    if why == "as its XML declaration says" and info.name.startswith(("utf-16", "utf-32")):
        # Bytes of 8-bit text (no mark, no wide "<") that name a wide
        # encoding: read so, they are characters the file does not hold.
        raise _Unreadable(
            f"declares {codec!r} but has no byte-order mark and begins as 8-bit text, "
            "which that encoding cannot"
        )
    declared_name, shown = info.name, codec
    if info.name == "ascii":
        # UTF-8 is ASCII's superset, and these files were read as UTF-8: one
        # declared ASCII that holds UTF-8 (a "Café" in a note) still reads.
        codec, info = "utf-8", codecs.lookup("utf-8")
    try:
        text = data.decode(codec)
    except UnicodeDecodeError as exc:
        # utf-8-sig decodes the bytes after its mark: count from the file's start.
        at = len(data) - len(exc.object) + exc.start
        raise _Unreadable(
            f"is not valid {shown}, read {why} (byte {exc.object[exc.start]:#04x} at {at})"
        ) from None
    if why == "as its XML declaration says":
        # An encoding that is not ASCII where a declaration is (EBCDIC's cp037)
        # does not read back the declaration that named it.
        m = _XML_ENCODING.match(text)
        if m is None or codecs.lookup(m.group(1)).name != declared_name:
            raise _Unreadable(f"declares {codec!r}, which does not read back its own declaration")
    return _named_utf8(text)


def looks_like_xml(data: bytes) -> bool:
    """Whether *data* is to be read as an XML document, so that one that does
    not decode says why: a byte-order mark or declaration says it is; a first
    "<"; or wide first bytes whose head decodes as the encoding they suggest.
    A head that only looks wide and does not decode (a binary header) is not
    XML; damage past the head is the document's, and its read says so."""
    codec, why = xml_codec(data)
    if why == "with no mark or declaration to say otherwise":
        return data.lstrip().startswith(b"<")
    if why == "as its first bytes say":
        head = data[:_HEAD]
        try:
            # A unit the head's end cuts is no error, unless the file ends there.
            codecs.getincrementaldecoder(codec)().decode(head, final=len(data) <= _HEAD)
        except UnicodeDecodeError:
            return False
    return True


# The bytes looks_like_xml decodes to tell a wide document from a binary header.
_HEAD = 64


def xml_text(data: bytes) -> str | None:
    """*data* as text, decoded as XML says (UTF-8 where nothing says otherwise),
    the declaration then naming UTF-8, as the text libSBML is handed is;
    ``None`` where it cannot be read so."""
    try:
        return _decode(data)
    except _Unreadable:
        return None


def read_xml_text(data: bytes, name: str) -> str:
    """:func:`xml_text` of *data*, the file or member called *name*, or a
    :class:`~bngsim.ConversionError` naming it and why it cannot be read."""
    from bngsim._exceptions import ConversionError

    try:
        return _decode(data)
    except _Unreadable as exc:
        raise ConversionError(f"{name} {exc}, so it cannot be read") from None


def xml_str(text: str) -> str:
    """A document given as a string, as :func:`xml_text` gives one read from a
    file: a leading byte-order mark dropped, the declaration naming UTF-8."""
    return _named_utf8(text.removeprefix("\ufeff"))
