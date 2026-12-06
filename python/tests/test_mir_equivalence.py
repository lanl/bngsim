"""MIR micro-JIT codegen backend — equivalence with the default cc backend (GH #2).

The MIR backend (``BNGSIM_ENABLE_MIR=ON``, runtime ``BNGSIM_CODEGEN_JIT=mir``)
JIT-compiles *the same* code-generated C RHS source that the default backend
hands to ``cc`` + ``dlopen``. Only the header preamble differs (system
``#include``s stripped, libc/libm forward-declared and resolved via the import
resolver); the RHS body that determines the numerics is byte-identical. So a
correct MIR build must produce results bit-identical to the cc path.

This module is the CI assertion of that equivalence (issue #2). It is skipped
entirely on builds without the MIR backend, so it is a no-op on the default
wheels and only exercises anything on a ``-DBNGSIM_ENABLE_MIR=ON`` build run
under the MIR CI job.
"""

import ast
import errno
import json
import os
import platform
import shutil
import subprocess
import sys

import bngsim
import numpy as np
import pytest
from bngsim._bngsim_core import (
    CvodeSimulator,
    NetworkModel,
    SolverOptions,
    TimeSpec,
    _mir_jit_compile,
)
from bngsim._codegen import prepare_model_codegen, prepare_model_codegen_source

# Skip the whole module unless this extension actually embeds MIR.
pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_MIR", False),
    reason="bngsim built without the MIR backend (configure with -DBNGSIM_ENABLE_MIR=ON)",
)

_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
needs_cc = pytest.mark.skipif(_CC is None, reason="no C compiler on PATH for the cc baseline")

# Honor BNGSIM_TEST_DATA (run_tests.sh copies tests to a temp dir, breaking the
# __file__-relative path) exactly as test_codegen.py does.
DATA = os.environ.get("BNGSIM_TEST_DATA") or os.path.join(
    os.path.dirname(__file__), "..", "..", "tests", "data"
)

# (net file, t_end, n_points) — the same well-characterized models the cc codegen
# suite pins, spanning linear decay, reversible mass action, an MM/QSSA rate law,
# and derived-parameter rate constants.
MODELS = [
    ("simple_decay.net", 50.0, 51),
    ("two_species_reversible.net", 1000.0, 101),
    ("mm_tqssa.net", 20.0, 41),
    ("derived_rate_const.net", 10.0, 50),
]


def _timespec(t_end, n_points):
    ts = TimeSpec()
    ts.t_start = 0.0
    ts.t_end = t_end
    ts.n_points = n_points
    return ts


def _run_cc(net_path, ts):
    """Default backend: compile the codegen C source with cc, dlopen, integrate."""
    so = str(prepare_model_codegen(bngsim.Model.from_net(net_path)))
    m = NetworkModel.from_net(net_path)
    s = CvodeSimulator(m)
    opts = SolverOptions()
    opts.codegen_so_path = so
    return s.run(ts, opts)


def _run_mir(net_path, ts):
    """MIR backend: JIT the same codegen C source in-process (codegen_c_source)."""
    src = prepare_model_codegen_source(bngsim.Model.from_net(net_path))
    assert src, "prepare_model_codegen_source returned empty C source"
    m = NetworkModel.from_net(net_path)
    s = CvodeSimulator(m)
    opts = SolverOptions()
    opts.codegen_c_source = src
    return s.run(ts, opts)


def _run_exprtk(net_path, ts):
    """Compiler-free baseline: the ExprTk-interpreted RHS (no codegen at all)."""
    m = NetworkModel.from_net(net_path)
    s = CvodeSimulator(m)
    return s.run(ts, SolverOptions())


@needs_cc
@pytest.mark.parametrize("net,t_end,n_points", MODELS, ids=[m[0] for m in MODELS])
def test_mir_matches_cc(net, t_end, n_points):
    """MIR JITs the identical C source cc compiles → trajectories must agree.

    Because both backends compile the *same* generated RHS, they are typically
    bit-identical (they are on x86_64). The residual is sub-ULP and purely a
    compiler codegen choice: clang at -O3 contracts multiply-adds into FMA
    instructions (aggressively on aarch64, where FMA is baseline), while MIR_gen
    does not fuse the same way — so on arm64 the two agree to ~1e-13 rather than
    bitwise. That is a rounding difference, not a numerical disagreement, so we
    assert equivalence to a tolerance far tighter than the solver's own.
    """
    path = os.path.join(DATA, net)
    ts = _timespec(t_end, n_points)
    r_cc = _run_cc(path, ts)
    r_mir = _run_mir(path, ts)

    sp_cc = np.array(r_cc.species_data)
    sp_mir = np.array(r_mir.species_data)
    assert sp_cc.shape == sp_mir.shape
    assert np.allclose(sp_cc, sp_mir, rtol=1e-9, atol=1e-12), (
        f"{net}: cc vs MIR max abs diff {np.max(np.abs(sp_cc - sp_mir)):.3e}"
    )
    # The near-identical RHS drives the adaptive integrator down the same step
    # sequence (the FMA residual is far below the step-size controller's floor).
    assert r_cc.solver_stats.n_steps == r_mir.solver_stats.n_steps


@pytest.mark.parametrize("net,t_end,n_points", MODELS, ids=[m[0] for m in MODELS])
def test_mir_matches_exprtk_to_tolerance(net, t_end, n_points):
    """MIR RHS matches the interpreted ExprTk RHS to solver tolerance (no cc needed).

    This is the assertion that survives on a compiler-free machine — the whole
    reason the MIR backend exists — so it does not carry the ``needs_cc`` mark.
    """
    path = os.path.join(DATA, net)
    ts = _timespec(t_end, n_points)
    r_ref = _run_exprtk(path, ts)
    r_mir = _run_mir(path, ts)

    sp_ref = np.array(r_ref.species_data)
    sp_mir = np.array(r_mir.species_data)
    assert sp_ref.shape == sp_mir.shape
    assert np.allclose(sp_ref, sp_mir, rtol=1e-6, atol=1e-9), (
        f"{net}: MIR vs ExprTk max abs diff {np.max(np.abs(sp_ref - sp_mir)):.3e}"
    )


def test_capabilities_reports_mir():
    """The public capability surface agrees this build has MIR."""
    assert bngsim.HAS_MIR is True
    assert bngsim.capabilities()["features"]["mir"] is True


# ── Issue #1215: the address space each MIR context reserves for its code ────
# third_party/mir/README.md.bngsim says why CMake sets 32 MB.
_RESERVE_PROBE = """
import os, subprocess, sys
import bngsim

def vsize_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    return int(line.split()[1])
    except OSError:
        pass
    out = subprocess.run(["ps", "-o", "vsz=", "-p", str(os.getpid())],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])

def live():
    sim = bngsim.Simulator(bngsim.Model.from_net(sys.argv[1]), method="ode", codegen=True)
    sim.run(t_span=(0.0, 1.0), n_points=2)
    assert sim.codegen_backend == "mir", sim.codegen_backend
    return sim

keep = [live() for _ in range(3)]
before = vsize_kb()
keep += [live() for _ in range(int(sys.argv[2]))]
print((vsize_kb() - before) / 1024 / int(sys.argv[2]))
"""


def test_a_live_mir_model_holds_far_less_than_upstreams_reservation():
    """Address space, not memory: 100 live MIR-JIT'd models of a two-species
    network. With upstream's 128 MB reservation each held 128 MB; with the
    default 32 MB, a little over 32. The bound catches a fall back to
    upstream's size, not the exact setting: a build configured at 0 passes too."""
    if sys.platform == "win32":
        pytest.skip("POSIX-specific: MIR reserves no address space for its code on Windows")
    net = os.path.join(DATA, "simple_decay.net")
    # The cache of MIR builds off (issue #2190), so that each Simulator compiles
    # a context of its own, as this measures, rather than sharing the first's.
    env = {**os.environ, "BNGSIM_CODEGEN_JIT": "mir", "BNGSIM_MIR_CACHE_MB": "0"}
    done = subprocess.run(
        [sys.executable, "-c", _RESERVE_PROBE, str(net), "100"],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    per_model_mb = float(done.stdout.strip().splitlines()[-1])
    # Measured on macOS arm64: 32.1 MB a model at the default 32, 128.1 at
    # upstream's 128 and 0.1 at 0, so a model's other mappings come to about
    # 0.1 MB. The growth is the whole address space's, though, and that holds
    # the heap too, about 1.1 MB a live model, which the macos-14 and -15
    # runners map in regions of up to 128 MB, 128-512 MB for 300 MB of
    # mallocs (#1402). Two taken among 20 models read as 45.65 MB a model
    # against a bound of 40. Over 100, 512 MB is 5.1 MB a model, and 64,
    # halfway to upstream's 128 by ratio, leaves room for it, while upstream's
    # 128 still fails it by a factor of two.
    assert per_model_mb <= 64.0, per_model_mb


# ── Issue #1215: running out is a RuntimeError, not the end of the process ───
# MIR answered a failed allocation or code mapping by ending the process: exit(1)
# from its error function and from its growable arrays, or a write through the
# NULL code address a failed mapping returned. MirJit now hands each context an
# allocator, a code allocator and an error function that return to it, and
# raises. _mir_jit_compile fails one allocation or code mapping of a compile, so
# these fail each in turn, in a child process: a crash is a failed test there,
# not a lost worker.
_SWEEP_PROBE = """
import sys
from bngsim._bngsim_core import _mir_jit_compile

src = open(sys.argv[1]).read()
kind = sys.argv[2]
expected = "(out of memory)" if kind == "allocation" else "(no address space to map code)"
wrong = []
for k in map(int, sys.argv[3:]):
    try:
        if kind == "allocation":
            _mir_jit_compile(src, k)
        else:
            _mir_jit_compile(src, -1, k)
        wrong.append((k, "no exception"))
    except RuntimeError as e:
        if expected not in str(e):
            wrong.append((k, str(e)))
# The thread compiles once the failures stop. (Not checked against the clean
# allocation count: under ASan one compile once took one allocation fewer.)
_mir_jit_compile(src)
print(wrong[:5])
"""

# A compile MIR failed in keeps its heap (see MirJit::throw_mir_failure), up to
# about 2 MB on simple_decay, so no child fails more than this many.
_FAILURES_PER_CHILD = 200


def _sweep(tmp_path, net, kind, step):
    src = tmp_path / "model.c"
    src.write_text(prepare_model_codegen_source(bngsim.Model.from_net(os.path.join(DATA, net))))
    allocations, _ = _mir_jit_compile(src.read_text())
    _, mappings = _mir_jit_compile(src.read_text(), -1, 1 << 40)  # the reservation refused
    n = allocations if kind == "allocation" else mappings
    points = sorted(set(range(min(n, 300))) | set(range(0, n, step)) | {n - 1})
    for i in range(0, len(points), _FAILURES_PER_CHILD):
        chunk = [str(k) for k in points[i : i + _FAILURES_PER_CHILD]]
        done = subprocess.run(
            [sys.executable, "-c", _SWEEP_PROBE, str(src), kind, *chunk],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, (chunk[0], done.returncode, done.stderr[-2000:])
        assert done.stdout.strip().splitlines()[-1] == "[]", done.stdout
    return n


def test_every_allocation_mir_makes_can_fail_into_a_runtime_error(tmp_path):
    """35,028 allocations compile simple_decay; each of the first 300 (MIR_init2,
    c2mir_init and the start of c2mir) and every 23rd after is failed in turn.
    On main the first ended the process with "Not enough memory for ctx" and a
    later one in a write through freed or uninitialized MIR state."""
    n = _sweep(tmp_path, "simple_decay.net", "allocation", 23)
    assert n > 1000, n


def test_a_mapping_refused_for_another_reason_is_not_called_running_out():
    """A refusal other than ENOMEM is a policy against executable memory (SELinux
    deny_execmem, a hardened runtime without the JIT entitlement), which no cap
    on the address space explains: it is reported as what it is."""
    src = prepare_model_codegen_source(
        bngsim.Model.from_net(os.path.join(DATA, "simple_decay.net"))
    )
    with pytest.raises(RuntimeError) as refused:
        _mir_jit_compile(src, -1, 0, errno.EACCES)
    assert "cannot map executable memory for code: " in str(refused.value)
    assert "ran out of memory" not in str(refused.value)
    with pytest.raises(RuntimeError, match=r"ran out of memory or address space"):
        _mir_jit_compile(src, -1, 0, errno.ENOMEM)


def test_every_code_mapping_mir_makes_can_fail_into_a_runtime_error(tmp_path):
    """With the reservation refused MIR maps its code a page at a time, first in
    MIR_init2 (the wrapper-end thunk) and then per function it generates. Each
    mapping is failed in turn; on main a failed one came back as a NULL code
    address that MIR wrote through."""
    for net in ("simple_decay.net", "egfr_simple_seed.net"):
        assert _sweep(tmp_path, net, "mapping", 1) >= 1, net


_ABANDON_PROBE = """
import os, subprocess, sys
from bngsim._bngsim_core import _mir_jit_compile

def vsize_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    return int(line.split()[1])
    except OSError:
        pass
    out = subprocess.run(["ps", "-o", "vsz=", "-p", str(os.getpid())],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])

src = open(sys.argv[1]).read()
n = int(sys.argv[2])
# Nine tenths of the way: the reservation is MIR_init2's first mapping, so it
# is long mapped, and every compile gets there. Not the last allocation: on
# arm64 a compile now and then makes fewer than the first did, and finishes.
# Late in a compile a failure keeps less heap than midway, 0.8 MB against 2.
late = _mir_jit_compile(src)[0] * 9 // 10

def fail():
    try:
        _mir_jit_compile(src, late)
    except RuntimeError:
        return
    raise AssertionError("the injected failure did not raise")

for _ in range(3):
    fail()
before = vsize_kb()
for _ in range(n):
    fail()
print((vsize_kb() - before) / 1024 / n)
"""


def test_a_compile_that_runs_out_gives_back_its_address_space(tmp_path):
    """MIR cannot finish a context it failed in, so MirJit abandons it, but it
    unmaps the context's code first: the reservation is what a cap on the
    address space counts. Failing an allocation late in a compile leaves the
    reservation mapped; 100 such failures keep about nothing of it each."""
    if sys.platform == "win32":
        pytest.skip("POSIX-specific: MIR reserves no address space for its code on Windows")
    src = tmp_path / "model.c"
    src.write_text(
        prepare_model_codegen_source(bngsim.Model.from_net(os.path.join(DATA, "simple_decay.net")))
    )
    done = subprocess.run(
        [sys.executable, "-c", _ABANDON_PROBE, str(src), "100"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    per_failure_mb = float(done.stdout.strip().splitlines()[-1])
    # A failure that kept its reservation keeps all 32 MB of it. What else
    # grows is the heap an abandoned context keeps, about 1 MB a failure, and
    # macOS maps a heap in regions of up to 128 MB on arm64 that its own
    # malloc statistics leave out: one taken among 20 failures read as 6.8-7.25
    # MB a failure on the macos-14 runners (issue #1402). Over 100 failures,
    # 0.8 MB a failure on macOS x86_64; three such regions on top of that
    # would read under 5. A kept reservation reads 32, four times the bound.
    assert per_failure_mb <= 8.0, per_failure_mb


_CAP_PROBE = """
import resource, sys
from bngsim._bngsim_core import _mir_jit_compile

def vsize_bytes():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024

src = open(sys.argv[1]).read()
_mir_jit_compile(src)
_, hard = resource.getrlimit(resource.RLIMIT_AS)
outcomes = []
for headroom_kb in (0, 64, 256, 1024, 4096, 16384, 65536):
    resource.setrlimit(resource.RLIMIT_AS, (vsize_bytes() + headroom_kb * 1024, hard))
    try:
        _mir_jit_compile(src)
        outcome = "compiled"
    except RuntimeError as e:
        outcome = "RuntimeError" if "MIR ran out of memory" in str(e) else "other: " + str(e)
    except MemoryError:
        outcome = "MemoryError"
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    outcomes.append(outcome)
print(outcomes)
"""


def test_a_compile_at_a_cap_on_the_address_space_raises(tmp_path):
    """The issue's own setting, without the rest of a run: MIR compiles a model
    under a cap on the address space a little above the process's size, from
    nothing to 64 MB, the cap lifted between tries. Each compile that does not
    fit used to end the process; now it raises, and one with room compiles."""
    if not sys.platform.startswith("linux"):
        pytest.skip("needs RLIMIT_AS, which only Linux enforces")
    src = tmp_path / "model.c"
    src.write_text(
        prepare_model_codegen_source(bngsim.Model.from_net(os.path.join(DATA, "simple_decay.net")))
    )
    done = subprocess.run(
        [sys.executable, "-c", _CAP_PROBE, str(src)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, (done.returncode, done.stdout[-1000:], done.stderr[-2000:])
    outcomes = ast.literal_eval(done.stdout.strip().splitlines()[-1])
    assert set(outcomes) <= {"compiled", "RuntimeError", "MemoryError"}, outcomes
    assert "RuntimeError" in outcomes, outcomes
    assert outcomes[-1] == "compiled", outcomes


# ── Issue #1575: a branch more than a megabyte of code from its label ────────
# MIR's aarch64 backend encoded each branch in one pass and masked its offset to
# the instruction's field: 19 bits of words for b.cond, cbz and cbnz (±1 MiB),
# 26 for b (±128 MiB). A conditional branch over more than a megabyte of code
# went to some other address. BIOMD0000000471's sensitivity run died there with
# a bus error; where the address fell inside the function, the function carried
# on from the middle of its code and returned a wrong number. The local carry in
# third_party/mir/mir-gen-aarch64.c relaxes such a branch into the opposite
# condition over a b, and refuses by name an insn that even so cannot reach.
#
# BIG is n statements r = r * 0.9999 + x: 24 bytes of code each at MIR levels
# 0 and 1, so 80,000 come to 1,920,000 bytes (1.83 MiB). That is the premise of the
# branch test, and the address-taken label test checks it: its label sits past
# the same BIG, and it is refused only when that is more than a megabyte away.
# Level 2 compiles a function that size in about a minute, and emits the same
# branches. Oracle: the closed form, bit for bit: the result says which path
# ran, and how many times. Each probe runs in a child, where a wild branch is a
# failed test, not a lost worker.
_FAR_BRANCH_STATEMENTS = 80_000

_FAR_BRANCH_PROBE = r"""
import ctypes, json, math, operator, sys
from bngsim._bngsim_core import _MirJit

level, n = int(sys.argv[1]), int(sys.argv[2])
# Each condition as C and as Python, and whether it takes NaN. An unsigned
# operand goes through long first: a negative double converted straight to an
# unsigned type is undefined behaviour.
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
       "<=": operator.le, ">": operator.gt, ">=": operator.ge}
TYPES = {
    "int": ("", int),
    "unsigned": ("(long) ", lambda v: int(v) % 2**32),
    "long": ("", int),
    "unsigned long": ("(long) ", lambda v: int(v) % 2**64),
    "float": ("", float),
    "double": ("", float),
}
CONDS = []
for t, (via, conv) in TYPES.items():
    for op, fn in OPS.items():
        CONDS.append((f"(({t}) {via}a {op} ({t}) {via}b)",
                      lambda a, b, conv=conv, fn=fn: fn(conv(a), conv(b)),
                      t in ("float", "double")))
CONDS.append(("((long) a)", lambda a, b: int(a) != 0, False))  # cbz, cbnz
CONDS.append(("((int) a)", lambda a, b: int(a) != 0, False))

# far_forward: with k == i, every test but the i-th passes on k, so BIG runs
# exactly when condition i holds; each test's branch past BIG is far.
# far_backward: BIG runs once, and again when condition k holds; each
# condition's branch back to the top is far.
BIG = "".join("    r = r * 0.9999 + x;\n" for _ in range(n))
fwd = "".join(f"  if (k != {i} || {c})\n" for i, (c, _, _) in enumerate(CONDS))
back = " || ".join(f"(k == {i} && {c})" for i, (c, _, _) in enumerate(CONDS))
SOURCE = f'''
double far_forward(double x, double a, double b, double kd) {{
  long k = (long) kd;
  double r = 1.0;
{fwd}  {{
{BIG}  }}
  return r;
}}
double far_backward(double x, double a, double b, double kd) {{
  long k = (long) kd;
  double r = 1.0;
  int i = 0;
  do {{
{BIG}  }} while (++i < 2 && ({back}));
  return r;
}}
'''
once = 1.0
for _ in range(n):
    once = once * 0.9999 + 0.5
twice = once
for _ in range(n):
    twice = twice * 0.9999 + 0.5

jit = _MirJit(SOURCE, level)
sig = ctypes.CFUNCTYPE(ctypes.c_double, *[ctypes.c_double] * 4)
forward = sig(jit.address("far_forward"))
backward = sig(jit.address("far_backward"))
wrong, calls = [], 0
values = [-1.0, 0.0, 1.0, 2.0]
for k, (c, holds, takes_nan) in enumerate(CONDS):
    pairs = [(a, b) for a in values for b in values]
    if takes_nan:
        pairs += [(math.nan, 1.0), (1.0, math.nan), (math.nan, math.nan)]
    for a, b in pairs:
        h = holds(a, b)
        for name, fn, want in (("forward", forward, once if h else 1.0),
                               ("backward", backward, twice if h else once)):
            got = fn(0.5, a, b, float(k))
            calls += 1
            if got != want:
                wrong.append((name, c, a, b, got, want))
print(json.dumps({"calls": calls, "wrong": wrong[:10], "n_wrong": len(wrong)}))
"""

_AARCH64 = platform.machine().lower() in ("arm64", "aarch64")


@pytest.mark.parametrize("level", [0, 1])
def test_a_conditional_branch_over_more_than_a_megabyte_of_code_reaches_its_label(level):
    """Every comparison C has (==, !=, <, <=, >, >= on int, unsigned, long,
    unsigned long, float and double, NaN included) and a bare test of a value,
    as a branch more than a megabyte of code forward and backward of its label:
    all ten b.cond conditions MIR emits from C, cbz and cbnz. On main the first
    call at either level died with SIGILL; a lone if (p) over 100,000 statements
    returned 4999.2 for p == 0 (the digits depend on where the wrapped offset
    lands), which must skip them and return 1."""
    done = subprocess.run(
        [sys.executable, "-c", _FAR_BRANCH_PROBE, str(level), str(_FAR_BRANCH_STATEMENTS)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["n_wrong"] == 0, out["wrong"]
    assert out["calls"] == 2 * (24 * 16 + 12 * 19 + 2 * 16), out["calls"]


_FAR_LABEL_PROBE = r"""
import ctypes, json, sys
from bngsim._bngsim_core import _MirJit

level, n = int(sys.argv[1]), int(sys.argv[2])
BIG = "".join("    r = r * 0.9999 + x;\n" for _ in range(n))
SOURCE = (
    "double f(double x, double p) {\n  void *done_at = &&done;\n  double r = 1.0;\n"
    "  if (p != 0.0) goto *done_at;\n" + BIG + "done:\n  return r;\n}\n"
)
sig = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_double)
out = {}
try:
    jit = _MirJit(SOURCE, level)
    f = sig(jit.address("f"))
    out["values"] = [f(0.5, 0.0), f(0.5, 1.0)]
except RuntimeError as e:
    out["refused"] = str(e)
# The thread compiles again after a refusal.
small = _MirJit("double g(double x) { return 2.0 * x; }", 0)
out["after"] = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)(small.address("g"))(1.5)
print(json.dumps(out))
"""


@pytest.mark.parametrize("level", [0, 1])
def test_an_address_taken_label_out_of_adr_reach_is_refused_by_name(level):
    """&&label is an adr on aarch64, a 19-bit offset with no longer form, so a
    label more than a megabyte of code away cannot be reached: MIR refuses the
    function through its error function and MirJit raises. On main the compile
    succeeded and the goto went to a wrong address. Where an address-taken
    label is within reach of the target's code (x86-64's ±2 GiB), it runs.

    The refusal is also the premise of the branch test above: the same BIG, at
    the same level, is more than a megabyte of code."""
    n = _FAR_BRANCH_STATEMENTS
    done = subprocess.run(
        [sys.executable, "-c", _FAR_LABEL_PROBE, str(level), str(n)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["after"] == 3.0, out
    if _AARCH64:
        assert "values" not in out, out
        assert "function f is too large for aarch64" in out["refused"], out
        assert "cannot reach its label" in out["refused"], out
    else:
        once = 1.0
        for _ in range(n):
            once = once * 0.9999 + 0.5
        assert out == {"values": [once, 1.0], "after": 3.0}, out


# A branch that reaches its label in the first translation can be pushed out of
# reach in the second, by the branches relaxed between it and its label. Each
# adds 4 bytes, and a jump table, which MIR aligns to 8, can add 4 more past it.
# A sparse switch's compares come before its cases, so an early compare's
# branch to case 2 has a later compare's branch to case 3 inside it, and case
# 1's body (a dense switch's table, then n one-insn statements) sets how far
# case 2 is. With n = 262,093 (MIR level 0 at 439a90a2, 4 bytes a statement)
# the branch to case 2 is 8 bytes short of 1 MiB and the table's padding flips:
# a margin of 4 bytes a relaxed branch refused the function ("cannot reach its
# label 1048576 bytes away"). The window around it covers a few bytes of drift.
_CROSSING_PROBE = r"""
import ctypes, json, sys
from bngsim._bngsim_core import _MirJit

sig = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_int)
body2 = "".join("      r = r + x;\n" for _ in range(2000))
out = []
for n in map(int, sys.argv[1:]):
    fill = "".join("      r = r + x;\n" for _ in range(n))
    source = f'''double f(double x, int p) {{
  double r = 1.0;
  long t = p;
  switch (p) {{
    case 1:
      switch (t) {{
        case 0: r += 1; break; case 1: r += 2; break; case 2: r += 3; break;
        case 3: r += 4; break; case 4: r += 5; break; case 5: r += 6; break;
      }}
{fill}      break;
    case 2:
      r = -2.0;
{body2}      break;
    case 3:
      r = -3.0;
      break;
  }}
  return r;
}}
'''
    try:
        jit = _MirJit(source, 0)
    except RuntimeError as e:
        out.append((n, str(e)))
        continue
    f = sig(jit.address("f"))
    got = [f(0.5, p) for p in (0, 1, 2, 3)]
    if got != [1.0, 3.0 + 0.5 * n, 998.0, -3.0]:
        out.append((n, got))
print(json.dumps(out))
"""


def test_a_branch_the_relaxed_ones_push_toward_its_reach_still_reaches():
    """The second translation's margin covers a jump table's alignment: every
    layout in the window compiles and gives the closed form, where a margin of 4
    bytes a relaxed branch refused n = 262,093."""
    if not _AARCH64:
        pytest.skip("aarch64 only: the layout is placed in its code, and x86-64 relaxes no branch")
    done = subprocess.run(
        [sys.executable, "-c", _CROSSING_PROBE, *map(str, range(262_090, 262_097))],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


# The codegen path itself. bngsim_dfdp is a switch over the parameters with a
# case for each one a rate law reads, compiled to a jump table; a parameter with
# no case takes the switch's range check to the end of the function. In a model
# of 9,000 reactions that is more than a megabyte away (the source is over 4 MB,
# so MIR level 0), and on main a sensitivity to such a parameter died with
# SIGSEGV; at 16,000 reactions it returned 72.4 where 0 is exact, with no error.
# BIOMD0000000471 took the same branch: its switch starts at case 2, and its
# first parameter, `cell`, has no case. Every kinetic law there is cell * v(...),
# which the division by the compartment's volume cancels, so 0 is right there
# too (libRoadRunner's central difference through init(cell): at most 6e-11).
_UNUSED_PARAMETER_PROBE = r"""
import json, random, sys
import numpy as np
from bngsim import Model, Simulator

path = sys.argv[1]
rng = random.Random(1575)
n_species, n_reactions, n_rates = 200, 9000, 4
lines = ["begin parameters"]
for p in range(n_rates):
    lines.append(f"  {p + 1} k{p} {rng.uniform(0.0005, 0.005):.6g}")
lines.append(f"  {n_rates + 1} k_unused 0.3")
lines.append("end parameters\nbegin species")
for s in range(n_species):
    lines.append(f"  {s + 1} S{s}() {rng.uniform(0.5, 2.0):.6g}")
lines.append("end species\nbegin reactions")
seen, r = set(), 0
while r < n_reactions:
    a, b = rng.randrange(n_species), rng.randrange(n_species)
    reactants = f"{a + 1}" if rng.random() < 0.5 else f"{a + 1},{rng.randrange(n_species) + 1}"
    key = (reactants, b, rng.randrange(n_rates))
    if key in seen:
        continue
    seen.add(key)
    r += 1
    lines.append(f"  {r} {reactants} {b + 1} k{key[2]}")
lines.append("end reactions\nbegin groups\n  1 S0_tot 1\nend groups")
open(path, "w").write("\n".join(lines) + "\n")

m = Model.from_net(path)
sim = Simulator(m, method="ode", sensitivity_params=list(m.primary_param_names))
res = sim.run(t_span=(0, 20), n_points=5)
sens = np.asarray(res.sensitivities)
print(json.dumps({
    "backend": sim.codegen_backend,
    "params": list(res.sensitivity_params),
    "unused": float(np.abs(sens[:, :, -1]).max()),
    "used": float(np.abs(sens[:, :, :-1]).max()),
    "finite": bool(np.isfinite(sens).all()),
}))
"""


def test_a_sensitivity_to_a_parameter_without_a_dfdp_case_is_zero_under_mir(tmp_path):
    """Forward sensitivity under BNGSIM_CODEGEN_JIT=mir to a parameter no rate
    law reads: exactly 0, the closed form. On main the run died with SIGSEGV.
    (The cc backend gives the same numbers bit for bit, but compiling this
    source takes it half a minute.)"""
    env = {**os.environ, "BNGSIM_CODEGEN_JIT": "mir"}
    done = subprocess.run(
        [sys.executable, "-c", _UNUSED_PARAMETER_PROBE, str(tmp_path / "unused.net")],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["backend"] == "mir", out
    assert out["params"][-1] == "k_unused", out
    assert out["finite"], out
    assert out["unused"] == 0.0, out
    assert out["used"] > 1.0, out  # the run computed real sensitivities


# Found in #1575's review, and fixed beside it. MIR's aarch64 register
# allocator may give x30, the link register, to a value: it is caller-saved,
# and the prologue saves it and the epilogue restores it. But a leaf function
# that needs neither a callee-saved register nor a stack slot gets no prologue,
# so with x30 allocated it returned to whatever value x30 held last (SIGBUS on
# main). It takes integer values that fill every caller-saved register, x30
# included, without needing a callee-saved one: on macOS the probe's 14 do (16
# live longs and a compare constant), 15 bring in x19 and the prologue with it,
# and Linux, where x18 is not reserved, needs one more. And
# at levels 2 and 3 the compared constants must be ones no compare immediate can
# hold, or combine folds them and x30 is never written. So N sweeps 12 to 20.
_LEAF_LINK_REGISTER_PROBE = r"""
import ctypes, json, sys
from bngsim._bngsim_core import _MirJit

def source(n):
    return (
        "double f(double pd) {\n  long ip = (long) pd;\n"
        + "".join(f"  long a{i} = ip * {i + 3} + {i};\n" for i in range(n))
        + "  long k = 0;\n"
        + "".join(f"  if (ip > {123457 + 1000 * i}) k += a{i};\n" for i in range(n))
        + "  k += " + " ^ ".join(f"a{i}" for i in range(n)) + ";\n  return (double) k;\n}\n"
    )

def want(n, ip):
    a = [ip * (i + 3) + i for i in range(n)]
    k = sum(a[i] for i in range(n) if ip > 123457 + 1000 * i)
    x = 0
    for v in a:
        x ^= v
    return float(k + x)

out = []
for level in map(int, sys.argv[1:]):
    for n in range(12, 21):
        print(json.dumps(["at level, n", level, n]), flush=True)  # names a crash
        jit = _MirJit(source(n), level)
        f = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)(jit.address("f"))
        for ip in (-3, 0, 5, 130000, 200000):
            got = f(float(ip))
            if got != want(n, ip):
                out.append((level, n, ip, got, want(n, ip)))
print(json.dumps(out))
"""


def test_a_leaf_function_that_uses_the_link_register_returns_to_its_caller():
    """x30 in a leaf function: every call returns, with the closed form, at
    MIR levels 0 to 3. On main the first such call at each level died with
    SIGBUS."""
    done = subprocess.run(
        [sys.executable, "-c", _LEAF_LINK_REGISTER_PROBE, "0", "1", "2", "3"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, (done.returncode, done.stdout[-200:], done.stderr[-2000:])
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


# ── Issue #2106: on Windows, a MIR context gives its code memory back ────────
# MIR's default code allocator releases a code mapping with VirtualFree (addr,
# len, MEM_RELEASE), and VirtualFree accepts only a length of 0 with MEM_RELEASE
# and fails otherwise (vnmakarov/mir#496). MirJit releases code through it in
# two places: MIR_finish, for a context it finishes, and MirCodeMaps::unmap_all,
# for one it abandons after a failure. The probe asks Windows with VirtualQuery,
# in a child process, so that the executable memory it counts is its own.
_CODE_RELEASE_PROBE = r"""
import ctypes, gc, json
from ctypes import wintypes
from bngsim._bngsim_core import _MirJit, _mir_jit_compile

class MBI(ctypes.Structure):  # MEMORY_BASIC_INFORMATION
    _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                ("AllocationProtect", wintypes.DWORD), ("RegionSize", ctypes.c_size_t),
                ("State", wintypes.DWORD),
                ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD)]

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(MBI), ctypes.c_size_t]
kernel32.VirtualQuery.restype = ctypes.c_size_t
MEM_COMMIT, MEM_PRIVATE = 0x1000, 0x20000
EXECUTE = 0x10 | 0x20 | 0x40 | 0x80  # PAGE_EXECUTE, _READ, _READWRITE, _WRITECOPY

def region(addr):  # the region holding addr, or None past the last one
    mbi = MBI()
    n = kernel32.VirtualQuery(ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi))
    return mbi if n else None

def query(addr):
    mbi = region(addr)
    if mbi is None:
        raise OSError(ctypes.get_last_error(), "VirtualQuery")
    return mbi

def executable(mbi):
    return mbi.State == MEM_COMMIT and mbi.Type == MEM_PRIVATE and bool(mbi.Protect & EXECUTE)

def executable_bytes():
    # Committed private executable memory in the whole process: MIR's code.
    total, addr = 0, 0
    while True:
        mbi = region(addr)
        if mbi is None:
            return total
        if executable(mbi):
            total += mbi.RegionSize
        addr = (mbi.BaseAddress or 0) + mbi.RegionSize

SOURCE = "double f (double x) { return x * x + 1.0; }\n"
N = 20
allocations, mappings = _mir_jit_compile(SOURCE)  # also the first compile, done before counting
out = {"allocations": allocations, "mappings": mappings}
# Control for the abandoned leg: refusing code mapping 0 as well as failing the last
# allocation reports the mapping, so a mapping is made before that allocation and an
# abandoned context has code to give back.
try:
    _mir_jit_compile(SOURCE, allocations - 1, 0)
    out["mapping_before_last_allocation"] = False
except RuntimeError as e:
    out["mapping_before_last_allocation"] = "no address space to map code" in str(e)

# A finished context: the code of f is executable while its MirJit lives, and
# not once it is gone.
base = executable_bytes()
jit = _MirJit(SOURCE, 1)
f = jit.address("f")
out["f_executable_alive"] = executable(query(f))
out["bytes_alive"] = executable_bytes() - base
del jit
gc.collect()
out["f_executable_after"] = executable(query(f))

# Many finished contexts, then many abandoned ones (a late allocation fails, after
# the code mappings are made): the executable memory comes back each time.
base = executable_bytes()
for _ in range(N):
    _mir_jit_compile(SOURCE)
out["bytes_after_finished"] = executable_bytes() - base
base = executable_bytes()
out["abandoned"] = 0
for _ in range(N):
    try:
        _mir_jit_compile(SOURCE, allocations - 1)
    except RuntimeError:
        out["abandoned"] += 1
out["bytes_after_abandoned"] = executable_bytes() - base
print(json.dumps(out))
"""


@pytest.mark.skipif(
    sys.platform != "win32", reason="VirtualFree and VirtualQuery are Windows' (#2106)"
)
def test_a_finished_or_abandoned_mir_context_gives_its_code_memory_back():
    """While a MirJit lives, its function's code is committed executable memory;
    once it is gone, it is not. Twenty finished contexts and twenty abandoned
    after a failed allocation leave the process's committed private executable
    memory where it was. Before the fix, VirtualFree failed for every code
    mapping, so all of it stayed committed (issue #2106)."""
    done = subprocess.run(
        [sys.executable, "-c", _CODE_RELEASE_PROBE],
        capture_output=True,
        text=True,
        timeout=600,
        env=dict(os.environ, PYTHON_JIT="0"),  # CPython's JIT maps executable memory too
    )
    assert done.returncode == 0, (done.returncode, done.stdout[-200:], done.stderr[-2000:])
    got = json.loads(done.stdout.strip().splitlines()[-1])
    shown = json.dumps(got)  # a str, so pytest does not shorten it
    # Controls: the probe sees MIR's code, and the failures happened.
    assert got["mappings"] >= 1 and got["f_executable_alive"] and got["bytes_alive"] > 0, shown
    assert got["mapping_before_last_allocation"], shown
    assert got["abandoned"] == 20, shown
    assert not got["f_executable_after"], shown
    assert got["bytes_after_finished"] == 0, shown
    assert got["bytes_after_abandoned"] == 0, shown
