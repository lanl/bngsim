"""Issue #2191: every gcc/clang compile of generated C turns off the warnings
that cost compile time and can never fire on it.

GCC 12 and later run an "access analysis" pass for ``-Wfree-nonheap-object``,
which is on by default. On four BioModels with 1.3-2.2 MB sources (BIOMD0000000457,
505, 506 and 835) GCC 12 to 15 spent minutes in it, at every ``-O`` level, where
GCC 8.5 and 11 compile them in seconds. ``-Wno-free-nonheap-object`` skips the
pass; ``-w`` does not. The pass also runs for ``-Wmismatched-dealloc`` and
``-Wmismatched-new-delete``, which ``-Wall`` turns on, so a ``CC`` that carries
``-Wall`` brought it back; ``-Wno-all`` after it turns them off. That also turns
off the error GCC 14 and Clang 16 give for a call to an undeclared function, so
``-Werror=implicit`` follows. GCC and Clang know all three options, so the
command is the same whichever one ``cc`` is.

A fake compiler that says it is GCC or Clang, as ``cc -dM -E`` says, and whose
``CC`` carries ``-Wall``, records what bngsim asks of it through ``compile_rhs``:
the serial build, the sharded build and the toolchain probe. The compiler on the
machine, where there is one, is asked to take the flags without a word, to refuse
a call to an undeclared function, and, where it is GCC 12 or later, to say the
pass is off under them.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from bngsim import Model
from bngsim import _codegen as cg
from bngsim import _codegen_toolchain as toolchain
from bngsim._exceptions import CodegenBuildError

FLAGS = ("-Wno-free-nonheap-object", "-Wno-all", "-Werror=implicit")

_FAKE_CC = """\
import json, os, sys
log, kind, args = sys.argv[1], sys.argv[2], sys.argv[3:]
if "-dM" in args:
    print("#define __clang__ 1" if kind == "clang" else "#define __GNUC__ 15")
    sys.exit(0)
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps({"cwd": os.getcwd(), "args": args}) + "\\n")
if "-o" in args:
    open(args[args.index("-o") + 1], "wb").close()
"""

#: A small mass-action network; chunked one reaction per block, it splits into
#: a driver and two shard units.
_NET = """\
begin parameters
1 k1 0.5
2 k2 0.25
3 k3 1.5
end parameters
begin species
1 A() 10
2 B() 0
3 C() 0
end species
begin reactions
1 1 2 k1 #_R1
2 2 3 k2 #_R2
3 3 1 k3 #_R3
4 1,2 3 k1 #_R4
5 2,3 1 k2 #_R5
6 1,3 2 k3 #_R6
7 2 1 k1 #_R7
8 3 2 k2 #_R8
9 1 3 k3 #_R9
end reactions
begin groups
end groups
"""

unix_only = pytest.mark.skipif(
    platform.system() == "Windows",
    reason="POSIX-specific: CC is one path on Windows, not a command line with words of its own",
)


def _carries_flags(cmd: list[str]) -> bool:
    """The flags are there, and among the compile options: after the -O level,
    before ``-shared``/``-c`` and the file names, after a ``-Wall`` that ``CC``
    carries, which ``-Wno-all`` has to follow to undo, and in their order, since
    ``-Werror=implicit`` has to follow ``-Wno-all`` for Clang."""
    opt = next(i for i, tok in enumerate(cmd) if tok.startswith("-O"))
    end = next(i for i, tok in enumerate(cmd) if tok in ("-shared", "-c", "-fPIC"))
    if not all(flag in cmd[opt:end] for flag in FLAGS):
        return False
    at = [cmd.index(flag) for flag in FLAGS]
    after = cmd.index("-Wall") if "-Wall" in cmd else -1
    return at == sorted(at) and at[0] > after


@pytest.fixture
def fake_cc(tmp_path, monkeypatch):
    """Point CC at a fake compiler of the kind asked for, with a private cache.
    Returns a reader of the compile commands it was given (not ``-dM -E``)."""

    def make(kind: str):
        script = tmp_path / "fakecc.py"
        script.write_text(_FAKE_CC, encoding="utf-8")
        log = tmp_path / f"{kind}.log"
        monkeypatch.setenv(
            "CC", shlex.join([sys.executable, str(script), str(log), kind, "-Wall"])
        )
        monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(exist_ok=True)
        monkeypatch.delenv("BNGSIM_CODEGEN_OPT", raising=False)
        assert toolchain.is_clang(cg._find_c_compiler()) is (kind == "clang")

        def commands() -> list[list[str]]:
            if not log.exists():
                return []
            cmds = [json.loads(line)["args"] for line in log.read_text().splitlines()]
            assert all(cmd[0] == "-Wall" for cmd in cmds)  # CC's own word comes first
            return cmds

        return commands

    return make


def _chunked_source(tmp_path, monkeypatch) -> str:
    net = tmp_path / "m.net"
    net.write_text(_NET)
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on")
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "1")
    src, _ = cg.generate_combined_from_model(Model.from_net(str(net)))
    assert cg._CHUNK_MARKER in src[:512]
    return src


def test_the_flags():
    assert cg._CODEGEN_WARNING_FLAGS == FLAGS


@unix_only
@pytest.mark.parametrize("kind", ["gcc", "clang"])
class TestEveryCompileCarriesThem:
    def test_the_serial_build(self, kind, fake_cc, tmp_path, monkeypatch):
        commands = fake_cc(kind)
        monkeypatch.setenv("BNGSIM_CODEGEN_JOBS", "1")
        cg.compile_rhs(_chunked_source(tmp_path, monkeypatch), f"serial_{kind}")
        builds = [cmd for cmd in commands() if "-shared" in cmd]
        assert len(builds) == 1
        assert _carries_flags(builds[0])

    def test_the_sharded_build(self, kind, fake_cc, tmp_path, monkeypatch):
        commands = fake_cc(kind)
        monkeypatch.setenv("BNGSIM_CODEGEN_JOBS", "2")
        src = _chunked_source(tmp_path, monkeypatch)
        _, units = cg._split_sharded_source(src)
        assert len(units) >= 2
        cg.compile_rhs(src, f"sharded_{kind}")
        objects = [cmd for cmd in commands() if "-c" in cmd]
        # The driver and every unit.
        assert len(objects) == len(units) + 1
        assert all(_carries_flags(cmd) for cmd in objects)

    def test_the_toolchain_probe(self, kind, fake_cc):
        """The probe that tells a broken toolchain from a model's failure builds
        with the command every library is built with (issue #1544)."""
        commands = fake_cc(kind)
        assert toolchain._probe(cg._find_c_compiler()) == (True, "")
        (probe,) = commands()
        assert _carries_flags(probe)

    def test_beside_clangs_bracket_depth(self, kind, fake_cc, tmp_path, monkeypatch):
        """A source nested past clang's bracket limit gets ``-fbracket-depth``
        from clang (issue #1814) and the warning flags from either."""
        commands = fake_cc(kind)
        deep = "(" * 300 + "1.0" + ")" * 300
        src = f"double bngsim_deep(void) {{ return {deep}; }}\n"
        cg.compile_rhs(src, f"deep_{kind}")
        build = [cmd for cmd in commands() if "-shared" in cmd][-1]
        assert _carries_flags(build)
        assert any(tok.startswith("-fbracket-depth=") for tok in build) is (kind == "clang")


def test_gcc_and_clang_commands_carry_them_and_msvcs_does_not(tmp_path):
    """By the command bngsim builds, whatever the compiler is called; ``cl``
    takes none of them."""
    c_path, so_path = tmp_path / "a.c", tmp_path / "a.so"
    for compiler in (["cc"], ["gcc"], ["clang"], ["x86_64-conda-linux-gnu-cc", "-Wall"]):
        cmd = cg._build_compile_cmd(c_path, so_path, "-O1", compiler)
        assert cmd[: len(compiler)] == compiler
        assert _carries_flags(cmd), cmd
    cmd = cg._build_compile_cmd(c_path, tmp_path / "a.dll", "/O2", ["cl"])
    assert not set(FLAGS) & set(cmd)


def _compiler() -> list[str] | None:
    try:
        return cg._find_c_compiler()
    except Exception:  # noqa: BLE001 - no compiler is a skip, not an error
        return None


_CC = _compiler()


@pytest.mark.skipif(
    _CC is None or Path(_CC[0]).stem.lower() == "cl",
    reason="no C compiler" if _CC is None else "gcc/clang only",
)
def test_the_compiler_here_takes_them_without_a_word(tmp_path):
    """Clang warns about a warning option it does not know, whatever else it
    prints; GCC names one it does not know only when it prints another
    diagnostic. The ``#warning`` makes GCC print one, so either would say."""
    c_path = tmp_path / "w.c"
    c_path.write_text('#warning "bngsim issue 2191"\ndouble bngsim_w(double x) { return x; }\n')
    cmd = cg._build_compile_cmd(c_path, tmp_path / f"w{cg._shared_lib_suffix()}", "-O1", _CC)
    assert _carries_flags(cmd)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "bngsim issue 2191" in result.stderr
    said = result.stderr.lower()
    for flag in FLAGS:
        assert flag.lower() not in said, result.stderr


@unix_only
@pytest.mark.skipif(
    _CC is None or Path(_CC[0]).stem.lower() == "cl",
    reason="no C compiler" if _CC is None else "gcc/clang only",
)
def test_a_call_to_an_undeclared_function_does_not_build(tmp_path, monkeypatch):
    """``-Wno-all`` would let it build on GCC 14 and Clang 16, which refuse it by
    default, and older compilers only warn; the library would then fail to load.
    ``-Werror=implicit`` makes it a failed build on every compiler, also with
    ``-Wall`` in ``CC``."""
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("BNGSIM_CODEGEN_JOBS", "1")
    monkeypatch.setenv("CC", shlex.join([*_CC, "-Wall"]))
    src = "double bngsim_u(double x) { return bngsim_never_declared(x); }\n"
    with pytest.raises(CodegenBuildError, match="bngsim_never_declared"):
        cg.compile_rhs(src, "undeclared")
    assert not list(tmp_path.glob(f"*{cg._shared_lib_suffix()}"))


#: What a ``CC`` may carry: nothing, ``-Wall``, ``-Wall -Wextra``, and the
#: warning set of a strict CFLAGS.
_CC_WARNINGS = {
    "bare": [],
    "Wall": ["-Wall"],
    "Wall-Wextra": ["-Wall", "-Wextra"],
    "strict": ["-Wall", "-Wextra", "-Wpedantic", "-Wformat=2", "-Wshadow", "-Wconversion"],
}


def _gcc_major(compiler: list[str]) -> int:
    """``__GNUC__`` as ``compiler`` defines it (Clang says 4)."""
    result = subprocess.run(
        [*compiler, "-dM", "-E", "-x", "c", os.devnull], capture_output=True, text=True, timeout=60
    )
    match = re.search(r"^#define __GNUC__ (\d+)$", result.stdout, re.M)
    assert match, result.stdout + result.stderr
    return int(match.group(1))


def _access_pass(cmd: list[str]) -> set[str]:
    """``ON``/``OFF`` of each GCC access-analysis pass (``tree-waccess1`` ...) in
    ``cmd``, as ``-fdump-passes`` lists them; empty where the compiler has none."""
    result = subprocess.run([*cmd, "-fdump-passes"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return {line.split()[-1] for line in result.stderr.splitlines() if "waccess" in line}


@pytest.mark.skipif(
    _CC is None or Path(_CC[0]).stem.lower() == "cl",
    reason="no C compiler" if _CC is None else "gcc/clang only",
)
@pytest.mark.parametrize("words", list(_CC_WARNINGS.values()), ids=list(_CC_WARNINGS))
def test_the_access_pass_is_off_whatever_cc_carries(tmp_path, words):
    """GCC runs the pass while ``-Wfree-nonheap-object``, ``-Wmismatched-dealloc``
    or ``-Wmismatched-new-delete`` is on. ``-Wall`` turns on the last two, in C
    too, and C has no ``-Wno-mismatched-new-delete``, so only ``-Wno-all`` turns
    it off. Without the flags the pass is on, so this fails where they are not
    there, and on a GCC that no longer lists the pass, where the test needs a
    look."""
    if toolchain.is_clang(_CC):
        pytest.skip("has no access-analysis pass: the compiler is clang")
    if _gcc_major(_CC) < 12:
        pytest.skip("has no access-analysis pass: GCC before 12")
    c_path = tmp_path / "a.c"
    c_path.write_text("double bngsim_a(double x) { return x; }\n")
    so_path = tmp_path / f"a{cg._shared_lib_suffix()}"
    cmd = cg._build_compile_cmd(c_path, so_path, "-O1", [*_CC, *words])
    assert _access_pass([tok for tok in cmd if tok not in FLAGS]) == {"ON"}
    assert _access_pass(cmd) == {"OFF"}
