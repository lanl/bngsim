"""Fast vendoring guardrails for the checked-in ExprTk header.

These checks are intentionally file-based rather than behavioral: they make
manual edits to `third_party/exprtk/exprtk.hpp` or stale vendoring metadata
fail fast before they turn into harder-to-debug parser/runtime regressions.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

BNGSIM_ROOT = Path(__file__).resolve().parents[2]
EXPRTK_DIR = BNGSIM_ROOT / "third_party" / "exprtk"
EXPRTK_HEADER = EXPRTK_DIR / "exprtk.hpp"
EXPRTK_VENDOR_METADATA = EXPRTK_DIR / "VENDOR.json"
EXPECTED_REQUIRED_TOKENS = [
    "static const std::string reserved_words[]",
    "static const std::string reserved_symbols[]",
    "#ifndef exprtk_disable_caseinsensitivity",
    "#ifndef exprtk_disable_string_capabilities",
    "#ifndef exprtk_disable_rtl_io_file",
    "#ifndef exprtk_disable_rtl_vecops",
    "class ifunction : public function_traits",
    "allow_zero_parameters()",
    "set_max_stack_depth",
]
EXPECTED_WRAPPER_ALIASES = ["ln", "rint", "sign", "mratio", "time"]


def _extract_string_array(header_text: str, array_name: str) -> list[str]:
    pattern = re.compile(
        rf"static const std::string {re.escape(array_name)}\[\]\s*=\s*\{{(?P<body>.*?)\n\s*\}};",
        re.DOTALL,
    )
    match = pattern.search(header_text)
    assert match, f"Could not extract ExprTk array '{array_name}' from exprtk.hpp"
    return re.findall(r'"([^"]+)"', match.group("body"))


def test_exprtk_vendor_metadata_matches_header():
    metadata = json.loads(EXPRTK_VENDOR_METADATA.read_text())
    header_bytes = EXPRTK_HEADER.read_bytes()
    header_text = header_bytes.decode("utf-8")

    assert (
        metadata["source"]["authoritative_remote"] == "https://github.com/ArashPartow/exprtk.git"
    )
    assert metadata["source"]["authoritative_branch"] == "master"
    assert metadata["source"]["official_project_homepage"] == (
        "https://www.partow.net/programming/exprtk/index.html"
    )
    assert (
        metadata["source"]["official_project_download"]
        == "https://www.partow.net/downloads/exprtk.zip"
    )

    assert metadata["files"]["header"]["path"] == "bngsim/third_party/exprtk/exprtk.hpp"
    assert metadata["files"]["header"]["sha256"] == hashlib.sha256(header_bytes).hexdigest()
    assert metadata["files"]["header"]["bytes"] == len(header_bytes)

    assert metadata["guardrails"]["reserved_words"] == _extract_string_array(
        header_text, "reserved_words"
    )
    assert metadata["guardrails"]["reserved_symbols"] == _extract_string_array(
        header_text, "reserved_symbols"
    )
    assert metadata["guardrails"]["required_header_tokens"] == EXPECTED_REQUIRED_TOKENS
    assert metadata["guardrails"]["bngsim_wrapper_aliases"] == EXPECTED_WRAPPER_ALIASES
    assert metadata["local_carries"] == []

    missing = [token for token in EXPECTED_REQUIRED_TOKENS if token not in header_text]
    assert missing == []


AS_WRITTEN = BNGSIM_ROOT / "include" / "bngsim" / "exprtk_as_written.hpp"


def test_the_wrappers_three_operand_table_is_exprtks_less_one_entry():
    """``exprtk_as_written.hpp`` fills ExprTk's table of three-operand forms
    itself, to leave out the entry that reads ``(a-b)-c`` as ``a-(b+c)``. A
    refresh that adds a form, or another entry of that kind, has to be
    followed there."""
    header = EXPRTK_HEADER.read_text(encoding="utf-8")
    start = header.index("inline void load_sf3_map(sf3_map_t& sf3_map)")
    body = header[start : header.index("inline void load_sf4_map", start)]
    exprtks = re.findall(r"register_sf3\((\d+)\)", body)
    assert len(exprtks) > 20
    assert re.findall(r"register_sf3_extid\((\"[^)]*\)[^,]*,\d+)\)", body) == ['"(t-t)-t",23']
    assert (
        re.findall(r"^ *BNGSIM_SF3\((\d+)\);", AS_WRITTEN.read_text(encoding="utf-8"), re.M)
        == exprtks
    )


def test_exprtks_node_tests_are_asked_only_where_it_regroups():
    """The wrapper has these four answer no for every node. That turns off the
    regroupings behind them and nothing else, as long as nothing else asks: a
    refresh that changes a count needs the new place read."""
    header = EXPRTK_HEADER.read_text(encoding="utf-8")
    asked = {
        name: len(re.findall(rf"\b{name}\s*\(", header)) - 1  # less its definition
        for name in ("is_cob_node", "is_boc_node", "is_uv_node", "is_neg_unary_node")
    }
    assert asked == {
        "is_cob_node": 5,
        "is_boc_node": 5,
        "is_uv_node": 4,
        "is_neg_unary_node": 3,
    }


def test_exprtk_is_included_through_the_wrapper_alone():
    """A file that compiles ``exprtk.hpp`` without the wrapper's specializations
    gives the program a second definition of ExprTk's templates, and the linker
    keeps either."""
    roots = [BNGSIM_ROOT / d for d in ("include", "src", "tests", "third_party/nfsim/src")]
    sources = [
        p for r in roots for p in sorted(r.rglob("*")) if p.suffix in (".h", ".hpp", ".cpp", ".cc")
    ]
    assert len(sources) > 100
    direct = [
        p.relative_to(BNGSIM_ROOT).as_posix()
        for p in sources
        if re.search(
            r"^\s*#\s*include\s*[<\"][^>\"]*\bexprtk\.hpp",
            p.read_text(encoding="utf-8", errors="replace"),
            re.M,
        )
    ]
    assert direct == ["include/bngsim/exprtk_as_written.hpp"]
