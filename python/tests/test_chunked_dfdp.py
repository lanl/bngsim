"""Issue #2191: on a chunked model, ``bngsim_dfdp`` and its term scale are split
into NOINLINE shard blocks, as ``bngsim_jac_vec`` is, and give the flat switch's
numbers to the bit.

Flat, the switch over parameters was one function holding every reaction's
term for every parameter, compiled serially in the driver at -O2 while the
shards waited: fceri_gamma's was 12.7 MB of C, which clang 21 took 8 minutes
over and GCC more than 30. A block holds ``_chunk_block_size()`` reactions' terms
in the flat switch's order, under their own cases of a switch on ``iP``, and the
function calls, for each case, the blocks that hold its terms, in that order.
So a case bigger than a block spans blocks, and a block holds many small cases.

The network here gives one parameter most of the reactions (a case of many
blocks), gives the rest one or two each (cases that share a block), derives one
rate constant from two others (chain-rule terms in the cases of both), and fixes
a species (a row the function zeroes after the switch).
"""

from __future__ import annotations

import ctypes
import hashlib
import random
import re

import bngsim
import pytest
from bngsim import _codegen as cg

N_SP = 12
N_RXN = 60


def _net() -> str:
    rng = random.Random(2191)
    params = ["1 k0 0.7"] + [f"{i + 1} k{i} {0.1 + 0.05 * i:.2f}" for i in range(1, 12)]
    params.append("13 kd 2*k1*k2")
    species = [f"{i + 1} S{i}() {1.0 + 0.25 * i:.2f}" for i in range(N_SP - 1)]
    species.append(f"{N_SP} $S{N_SP - 1}() 3.0")
    rxns = []
    for r in range(N_RXN):
        k = "k0" if r % 3 else f"k{1 + r % 11}"
        if r == 7:
            k = "kd"
        a, b, c = rng.randrange(N_SP), rng.randrange(N_SP), rng.randrange(N_SP - 1)
        reactants = f"{a + 1},{b + 1}" if r % 2 else f"{a + 1}"
        rxns.append(f"{r + 1} {reactants} {c + 1} {k} #_R{r + 1}")
    return "\n".join(
        ["begin parameters", *params, "end parameters"]
        + ["begin species", *species, "end species"]
        + ["begin reactions", *rxns, "end reactions"]
        + ["begin groups", "end groups", ""]
    )


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "m.net"
    path.write_text(_net())
    return bngsim.Model.load(str(path))


def _sens_source(model, monkeypatch, chunked: bool) -> str:
    if chunked:
        monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
        monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "4")
    else:
        monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "off")
    src = cg.generate_sens_from_model(model, functional=True, emit_term_scale=True)
    assert src is not None
    return src


def _function(src: str, name: str) -> str:
    start = src.index(f"static void {name}(int iP")
    return src[start : src.index("\n}\n", start)]


class TestTheShape:
    def test_no_term_is_left_in_either_function(self, model, monkeypatch):
        src = _sens_source(model, monkeypatch, chunked=True)
        for name, prefix in (
            ("bngsim_dfdp", "dfdp_blk"),
            ("bngsim_dfdp_term_scale", "dfdp_ts_blk"),
        ):
            switch = _function(src, name).split("switch (iP) {", 1)[1]
            switch = switch.split("/* Zero fixed species */", 1)[0]
            assert " v = " not in switch and "_out[" not in switch
            assert f"{prefix}_000(" in switch

    def test_a_big_case_spans_blocks_and_a_block_holds_small_cases(self, model, monkeypatch):
        src = _sens_source(model, monkeypatch, chunked=True)
        body = _function(src, "bngsim_dfdp")
        cases = re.split(r"\n    case (\d+):\n", body.split("switch (iP) {", 1)[1])[1:]
        calls = {
            int(k): re.findall(r"(dfdp_blk_\d+)\(", v)
            for k, v in zip(cases[::2], cases[1::2], strict=True)
        }
        assert len(calls[0]) >= 4  # k0 has two reactions in three: several blocks
        blocks = [b for bs in calls.values() for b in bs]
        assert len(set(blocks)) < len(blocks)  # some block serves more than one case

    def test_every_block_is_a_shard(self, model, monkeypatch):
        monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
        monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "4")
        # What a sensitivity run sets on the model, so the term scale is emitted.
        monkeypatch.setattr(model, "_want_output_sens", True)
        combined, has_sens = cg.generate_combined_from_model(model, emit_output_sens=True)
        assert has_sens
        driver, units = cg._split_sharded_source(combined)
        defined = "\n".join(units)
        for prefix in ("dfdp_blk", "dfdp_ts_blk"):
            assert f"BNGSIM_NOINLINE void {prefix}_000(" in defined
            assert f"BNGSIM_NOINLINE void {prefix}_" not in driver
            assert f"void {prefix}_000(" in driver  # its prototype, beside the call

    def test_below_the_threshold_nothing_changes(self, model, monkeypatch):
        src = _sens_source(model, monkeypatch, chunked=False)
        assert "dfdp_blk" not in src and "dfdp_ts_blk" not in src


class _SensUserData(ctypes.Structure):
    _fields_ = [
        ("param_values", ctypes.POINTER(ctypes.c_double)),
        ("plist", ctypes.POINTER(ctypes.c_int)),
        ("n_sens", ctypes.c_int),
    ]


class _Library:
    """A built sensitivity source: ∂f/∂p and its term scale for one parameter."""

    def __init__(self, model, chunked: bool, tmp_path, monkeypatch, jobs: str):
        tmp_path.mkdir()
        monkeypatch.setattr(cg, "CACHE_DIR", tmp_path)
        monkeypatch.setenv("BNGSIM_CODEGEN_JOBS", jobs)
        src = _sens_source(model, monkeypatch, chunked)
        self.src = cg.generate_rhs_from_model(model) + "\n" + src
        full = self.src
        so = cg.compile_rhs(full, hashlib.sha256(full.encode()).hexdigest()[:16])
        self.lib = ctypes.CDLL(str(so))
        dp = ctypes.POINTER(ctypes.c_double)
        self.lib.bngsim_codegen_sens_rhs.restype = ctypes.c_int
        self.lib.bngsim_codegen_sens_rhs.argtypes = [
            ctypes.c_int, ctypes.c_double, dp, dp, ctypes.c_int, dp, dp,
            ctypes.c_void_p, dp, dp,
        ]  # fmt: skip
        self.lib.bngsim_codegen_sens_term_scale.restype = ctypes.c_int
        self.lib.bngsim_codegen_sens_term_scale.argtypes = [
            ctypes.c_int, ctypes.c_double, dp, ctypes.c_int, dp, ctypes.c_void_p,
        ]  # fmt: skip
        self.n_par = len(model._core.codegen_data()["parameters"])

    def _ud(self, p, iP):
        self._p = (ctypes.c_double * self.n_par)(*p)
        return _SensUserData(param_values=self._p, plist=(ctypes.c_int * 1)(iP), n_sens=1)

    def dfdp(self, y, p, iP):
        """An all-zero ``yS`` leaves ``ySdot`` the bare ∂f/∂p column."""
        ud = self._ud(p, iP)
        out = (ctypes.c_double * N_SP)()
        scratch = [(ctypes.c_double * N_SP)() for _ in range(4)]
        assert self.lib.bngsim_codegen_sens_rhs(
            1, 0.5, (ctypes.c_double * N_SP)(*y), scratch[0], 0, scratch[1], out,
            ctypes.byref(ud), scratch[2], scratch[3],
        ) == 0  # fmt: skip
        return list(out)

    def term_scale(self, y, p, iP):
        ud = self._ud(p, iP)
        out = (ctypes.c_double * N_SP)()
        assert self.lib.bngsim_codegen_sens_term_scale(
            1, 0.5, (ctypes.c_double * N_SP)(*y), 0, out, ctypes.byref(ud)
        ) == 0  # fmt: skip
        return list(out)


def _has_cc() -> bool:
    try:
        cg._find_c_compiler()
        return True
    except Exception:  # noqa: BLE001 - no compiler is a skip, not an error
        return False


@pytest.mark.skipif(not _has_cc(), reason="no C compiler")
@pytest.mark.parametrize("jobs", ["1", "2"], ids=["serial", "sharded"])
def test_the_chunked_switch_gives_the_flat_ones_numbers(model, tmp_path, monkeypatch, jobs):
    flat = _Library(model, False, tmp_path / "flat", monkeypatch, "1")
    chunked = _Library(model, True, tmp_path / "chunked", monkeypatch, jobs)
    assert "dfdp_blk_" in chunked.src and "dfdp_blk_" not in flat.src
    rng = random.Random(7)
    seen = 0
    for _ in range(3):
        y = [rng.uniform(0.1, 3.0) for _ in range(N_SP)]
        p = [rng.uniform(0.05, 2.0) for _ in range(flat.n_par)]
        for iP in range(flat.n_par):
            column = flat.dfdp(y, p, iP)
            assert chunked.dfdp(y, p, iP) == column
            assert chunked.term_scale(y, p, iP) == flat.term_scale(y, p, iP)
            seen += any(column)
    assert seen  # the comparison is of columns that are not all zero
