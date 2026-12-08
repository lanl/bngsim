"""Fast vendoring guardrails for the checked-in ExprTk header.

These checks are intentionally file-based rather than behavioral: they make
manual edits to `third_party/exprtk/exprtk.hpp` or stale vendoring metadata
fail fast before they turn into harder-to-debug parser/runtime regressions.
The header is upstream's with the patches of VENDOR.json's `local_carries`
applied (`scripts/exprtk_vendor_patches/`); taking them back out must give
upstream's header, byte for byte.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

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
    carries = metadata["local_carries"]
    assert [c["patch"] for c in carries] == [
        "bngsim/scripts/exprtk_vendor_patches/0001-bngsim-compute-a-constant-zero-operand.patch"
    ]
    for carry in carries:
        patch = BNGSIM_ROOT / carry["patch"].removeprefix("bngsim/")
        assert patch.is_file(), carry["patch"]
        assert carry["patch_sha256"] == hashlib.sha256(patch.read_bytes()).hexdigest()
        assert carry["marker"] in header_text, carry["marker"]
        assert carry["issue"].startswith("https://github.com/lanl/bngsim/issues/")
        assert carry["summary"] and carry["reapply"] and carry["upstream_status"]
    # A marker in the header that no carry lists is an edit nothing records.
    listed = {re.match(r"BNGSIM LOCAL CARRY \d{4}", c["marker"]).group(0) for c in carries}
    assert set(re.findall(r"BNGSIM LOCAL CARRY \d{4}", header_text)) == listed
    # Carry 0001 edits eleven synthesize_*_expression sites, each one marked:
    # six folds of a constant 0 operand, and five regroups by a shared constant.
    assert header_text.count(carries[0]["marker"]) == 11

    missing = [token for token in EXPECTED_REQUIRED_TOKENS if token not in header_text]
    assert missing == []


def _upstream_header(tmp_path: Path) -> bytes:
    """The vendored header with each carry reverse-applied, last first."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not on PATH")
    metadata = json.loads(EXPRTK_VENDOR_METADATA.read_text())
    work = tmp_path / "tree"
    work.mkdir()
    shutil.copyfile(EXPRTK_HEADER, work / "exprtk.hpp")
    # git apply outside a repository applies to the files in the directory; a
    # GIT_DIR exported by a hook would aim it at a repository instead.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path)
    for carry in reversed(metadata["local_carries"]):
        patch = BNGSIM_ROOT / carry["patch"].removeprefix("bngsim/")
        done = subprocess.run(
            [git, "apply", "-R", "--whitespace=nowarn", str(patch)],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, f"{carry['patch']} does not come back out: {done.stderr}"
    return (work / "exprtk.hpp").read_bytes()


def _vendor_script():
    spec = importlib.util.spec_from_file_location(
        "_vendor_exprtk_under_test", BNGSIM_ROOT / "scripts" / "vendor_exprtk.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_taking_the_local_carries_out_gives_upstream_s_header(tmp_path):
    """What is left once the carries come out must be upstream's header at the
    pinned commit, as VENDOR.json records it. Offline: no upstream checkout."""
    header = json.loads(EXPRTK_VENDOR_METADATA.read_text())["files"]["header"]
    stock = _upstream_header(tmp_path)
    assert len(stock) == header["upstream_bytes"]
    assert hashlib.sha256(stock).hexdigest() == header["upstream_sha256"]
    assert "BNGSIM LOCAL CARRY" not in stock.decode("utf-8")


def test_the_refresh_rebuilds_the_vendored_header_and_its_record(tmp_path):
    """vendor_exprtk.py, given upstream's header, writes back the vendored one
    byte for byte, and finds no drift in VENDOR.json: the script's carry table
    and the checked-in record agree."""
    vendor = _vendor_script()
    stock = _upstream_header(tmp_path)
    carried = vendor.apply_local_carries(stock, "the pinned commit")
    assert carried == EXPRTK_HEADER.read_bytes()
    metadata = vendor.read_vendor_metadata()
    drift = vendor.metadata_drift(
        metadata, metadata["source"]["commit"], vendor.extract_header_metadata(carried), stock
    )
    assert drift == []
    # The same check sees a record that names another upstream header.
    tampered = json.loads(json.dumps(metadata))
    tampered["files"]["header"]["upstream_sha256"] = "0" * 64
    drift = vendor.metadata_drift(
        tampered, metadata["source"]["commit"], vendor.extract_header_metadata(carried), stock
    )
    assert [d.split(":")[0] for d in drift] == ["files.header.upstream_sha256"]


def test_a_carry_that_leaves_no_marker_stops_the_refresh(tmp_path, monkeypatch):
    vendor = _vendor_script()
    stock = _upstream_header(tmp_path)
    carry = dict(vendor.LOCAL_CARRIES[0], marker="BNGSIM LOCAL CARRY 9999 (no such marker)")
    monkeypatch.setattr(vendor, "LOCAL_CARRIES", (carry,))
    with pytest.raises(RuntimeError, match="left no"):
        vendor.apply_local_carries(stock, "the pinned commit")


def test_a_carry_that_no_longer_applies_stops_the_refresh(tmp_path):
    vendor = _vendor_script()
    stock = _upstream_header(tmp_path)
    # An upstream that has rewritten a line the patch deletes.
    moved = stock.replace(
        b"if (std::equal_to<T>()(T(0),c) && (details::e_mul == operation))",
        b"if (details::is_true(T(0) == c) && (details::e_mul == operation))",
        1,
    )
    assert moved != stock
    with pytest.raises(RuntimeError, match="0001-bngsim-compute-a-constant-zero-operand"):
        vendor.apply_local_carries(moved, "a moved upstream")
