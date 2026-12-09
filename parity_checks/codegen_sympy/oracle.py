#!/usr/bin/env python3
"""SymPy-from-tree oracle (#2047): compares the analytic Jacobian and
sensitivity RHS built from ``bngsim._expr_sympy`` / ``bngsim._expr_tree``
against the deleted string translators at ``--old-ref``.

Three phases:

1. **Sweep** (``--out``). For every corpus model (``.net`` and SBML ``.xml``,
   deduplicated by content SHA-256), runs both this checkout and an isolated
   archive of ``--old-ref`` (default: ``origin/main`` before #2047). Each side
   builds the combined C source (``generate_combined_from_model(...,
   emit_output_sens=True)``) and prepares the interpreted analytic Jacobian
   (``model.prepare_analytical_jacobian()``), recording:

   - every C derivative emitted by ``emit_sympy_c`` / ``sympy_to_c`` and
     ``_saturable_jacobian.emit_c``,
   - every ExprTk derivative emitted by ``emit_sympy_exprtk`` /
     ``sympy_to_exprtk`` and ``_saturable_jacobian.emit_exprtk``,
   - whether the combined C source is byte-identical, and whether any
     differing line is unexplained by the recorded C derivative pairs.

2. **Compile** (``--compile``). Compiles every distinct ``(old_c, new_c)``
   derivative pair side by side with ``-O2 -ffp-contract=off`` and evaluates
   each pair at 32 sampled states (16 moderate, 16 with IEEE 754 edge values).
   Checks bit-identical IEEE 754 doubles (any NaN matching any NaN) twice:
   once with ``bngsim_max``/``bngsim_min`` aliased to ``fmax``/``fmin`` (the
   refactor alone), and once as printed (verifying any further difference is
   solely ``bngsim_max``/``bngsim_min`` on NaN / signed-zero arguments, #660).
   Also parses every changed ExprTk derivative pair through ``_expr_tree`` +
   ``_expr_c.to_c`` and compiles those pairs side by side at 32 states.

3. **Central-difference check** (``--fd``). Compiles a corpus model's
   generated combined C source with an appended C driver that calls
   ``bngsim_codegen_rhs``, ``bngsim_codegen_jac``, and
   ``bngsim_codegen_sens_rhs`` (with ``yS = 0`` to isolate ``df/dp``) at a
   positive state, comparing every analytic Jacobian entry ``J[i, j]`` and
   every analytic sensitivity entry ``dfdp[i, k]`` against central finite
   differences of ``bngsim_codegen_rhs``.

Usage::

    python parity_checks/codegen_sympy/oracle.py --out runs/codegen_sympy.jsonl --workers 8 \\
        --net tests/data --net benchmarks/models --net benchmarks/suites --net parity_checks \\
        --sbml parity_checks/rr_parity/models --sbml tests/data
    python parity_checks/codegen_sympy/oracle.py --compile runs/codegen_sympy.jsonl --workers 8
    python parity_checks/codegen_sympy/oracle.py --fd runs/codegen_sympy.jsonl --workers 8
    python parity_checks/codegen_sympy/oracle.py --summary runs/codegen_sympy.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import difflib
import hashlib
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_KEEP = 20
_STATES = 32
_BATCH = 400
# Positive control: flips Neg -> identity in _expr_sympy.from_sympy on the new
# side, which both --compile (bit-identity) and --fd (central-difference) must
# catch immediately.
_CONTROL_ENV = "BNGSIM_CODEGEN_SYMPY_ORACLE_CONTROL"
# origin/main commit immediately preceding #2047.
_OLD_REF_DEFAULT = "3c81861a"


@contextlib.contextmanager
def _quiet_fd2():
    """Suppress C++ stderr warnings during bulk corpus loading."""
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _load(path: Path):
    import bngsim

    with _quiet_fd2(), contextlib.redirect_stderr(open(os.devnull, "w")):
        if path.suffix == ".net":
            return bngsim.Model.from_net(str(path))
        return bngsim.Model.from_sbml(str(path))


def _materialize_old_pkg(ref: str, target_dir: Path) -> Path:
    """Export ``python/bngsim`` at ``ref`` into ``target_dir/bngsim`` and
    symlink the built ``_bngsim_core`` extension alongside it."""
    import bngsim._bngsim_core as core_mod

    pkg_root = target_dir / "old_pkg"
    if pkg_root.exists():
        shutil.rmtree(pkg_root)
    pkg_root.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", ref, "python/bngsim"],
        cwd=REPO,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["tar", "-x", "-C", str(pkg_root)],
        input=archive.stdout,
        check=True,
    )
    old_bngsim = pkg_root / "python" / "bngsim"
    core_so = Path(core_mod.__file__)
    (old_bngsim / core_so.name).symlink_to(core_so)
    return pkg_root / "python"


# ─── Single-side execution (--side new / --side old) ─────────────────────────


def _run_side(path: Path, side: str, old_pkg: Path | None = None) -> dict:
    """Run one side ('new' or 'old') in the current process and emit a JSON
    payload with combined source hash/text, Jacobian status, and every emitted
    C / ExprTk derivative expression."""
    if side == "old" and old_pkg is not None:
        sys.path.insert(0, str(old_pkg))
        # Bypass scikit-build-core's editable meta_path finder so the exported
        # old_pkg/bngsim package is imported instead of the working tree.
        sys.meta_path[:] = [
            f
            for f in sys.meta_path
            if "bngsim" not in type(f).__module__.lower()
            and "scikitbuild" not in type(f).__name__.lower()
        ]
    out: dict = {"side": side, "file": str(path)}
    try:
        model = _load(path)
    except Exception as e:
        out["load_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return out

    import bngsim._codegen as cg
    import bngsim._jacobian as jac
    import bngsim._saturable_jacobian as sj

    if side == "new" and os.environ.get(_CONTROL_ENV):
        import bngsim._expr_sympy as es
        import bngsim._expr_tree as et

        real_from = es.from_sympy

        def sabotaged(expr, *, target="c", rewrites=True):
            tree = real_from(expr, target=target, rewrites=rewrites)
            # Flip binary '-' to '+' on the top-level or inside one node to
            # guarantee a subtle mathematical discrepancy.
            if isinstance(tree, et.Neg):
                return tree.operand
            if isinstance(tree, et.Arith) and tree.op == "-":
                return et.Arith("+", tree.left, tree.right)
            return tree

        es.from_sympy = sabotaged

    c_calls: list[list] = []
    etk_calls: list[list] = []

    if side == "new":
        import bngsim._expr_sympy as es

        real_c = es.emit_sympy_c
        real_etk = es.emit_sympy_exprtk

        def rec_c(*args, **kwargs):
            res = real_c(*args, **kwargs)
            c_calls.append(["sympy", res])
            return res

        def rec_etk(*args, **kwargs):
            res = real_etk(*args, **kwargs)
            etk_calls.append(["sympy", res])
            return res

        es.emit_sympy_c = rec_c
        es.emit_sympy_exprtk = rec_etk
        jac.emit_sympy_c = rec_c
        jac.emit_sympy_exprtk = rec_etk
    else:
        real_c = jac.sympy_to_c
        real_etk = jac.sympy_to_exprtk

        def rec_c(*args, **kwargs):
            res = real_c(*args, **kwargs)
            c_calls.append(["sympy", res])
            return res

        def rec_etk(*args, **kwargs):
            res = real_etk(*args, **kwargs)
            etk_calls.append(["sympy", res])
            return res

        jac.sympy_to_c = rec_c
        jac.sympy_to_exprtk = rec_etk

    real_sj_c = sj.emit_c
    real_sj_etk = sj.emit_exprtk

    def rec_sj_c(node, resolve_symbol):
        res = real_sj_c(node, resolve_symbol)
        c_calls.append(["sat", res])
        return res

    def rec_sj_etk(node):
        res = real_sj_etk(node)
        etk_calls.append(["sat", res])
        return res

    sj.emit_c = rec_sj_c
    sj.emit_exprtk = rec_sj_etk

    cuts_before = jac._budget_cuts()
    try:
        with _quiet_fd2():
            source, has_sens = cg.generate_combined_from_model(model, emit_output_sens=True)
        build_err = None
    except Exception as e:
        source, has_sens, build_err = None, False, f"{type(e).__name__}: {str(e)[:300]}"
    budget_cut = jac._budget_cuts() != cuts_before

    # Interpreted ExprTk analytic Jacobian
    try:
        with _quiet_fd2():
            jac_ok = bool(model.prepare_analytical_jacobian())
        jac_err = None
    except Exception as e:
        jac_ok, jac_err = False, f"{type(e).__name__}: {str(e)[:300]}"

    out.update(
        build_err=build_err,
        has_sens=bool(has_sens),
        budget_cut=budget_cut,
        jac_ok=jac_ok,
        jac_err=jac_err,
        source=source,
        c_calls=c_calls,
        etk_calls=etk_calls,
    )
    return out


# ─── Explaining differing source lines ───────────────────────────────────────


def _explain(old_src: str, new_src: str, pairs: set[tuple[str, str]]) -> tuple[int, list]:
    """Return ``(differing_lines, unexplained_lines)`` where a line is
    explained if substituting one or more recorded ``(old_c, new_c)`` pairs
    turns the old line into the new line."""
    a, b = old_src.splitlines(), new_src.splitlines()
    differing: list[tuple[str | None, str | None]] = []
    if len(a) == len(b):
        differing = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    else:
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace" and i2 - i1 == j2 - j1:
                differing += list(zip(a[i1:i2], b[j1:j2], strict=True))
            else:
                differing += [(x, None) for x in a[i1:i2]] + [(None, y) for y in b[j1:j2]]

    # Longest old strings first so multi-occurrence replacements work cleanly.
    ordered_pairs = sorted(pairs, key=lambda kv: -len(kv[0]))
    unexplained: list = []
    for x, y in differing:
        if x is not None and y is not None:
            if any(o in x and x.replace(o, n, 1) == y for o, n in ordered_pairs):
                continue
            # Multiple derivative terms on one line (e.g. a * (b) + c).
            cur = x
            for o, n in ordered_pairs:
                if o in cur and n in y:
                    cur = cur.replace(o, n)
                    if cur == y:
                        break
            if cur == y:
                continue
        unexplained.append([x, y])
    return len(differing), unexplained


def _exprtk_pair_to_c(old_etk: str, new_etk: str) -> tuple[str, str] | None:
    """Convert a changed ExprTk derivative pair into C via ``_expr_tree`` +
    ``_expr_c`` using synthetic ``p[i]`` references so the compile phase can
    compare them bit-for-bit at 32 states."""
    from bngsim._expr_c import to_c
    from bngsim._expr_sympy import parse_for_sympy
    from bngsim._expr_tree import Call, Sym, walk

    try:
        t_old = parse_for_sympy(old_etk)
        t_new = parse_for_sympy(new_etk)
        names = sorted(
            {
                n.name
                for tree in (t_old, t_new)
                for n in walk(tree)
                if isinstance(n, Sym) or (isinstance(n, Call) and not n.args)
            }
        )
        refs = {nm: f"p[{i}]" for i, nm in enumerate(names)}
        return to_c(t_old, refs), to_c(t_new, refs)
    except Exception:
        return None


def _invoke_side(path: Path, side: str, old_pkg: Path | None, timeout: float) -> dict:
    cmd = [sys.executable, __file__, "--side", side, "--file", str(path)]
    if side == "old":
        assert old_pkg is not None
        cmd += ["--old-pkg", str(old_pkg)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-3:]
        return {"error": f"{side} exit {done.returncode}: {' | '.join(tail)[:400]}"}
    return json.loads(done.stdout.strip().splitlines()[-1])


def compare_one(path: Path, old_pkg: Path, timeout: float) -> dict:
    t0 = time.monotonic()
    row: dict = {"file": str(path)}
    try:
        new_res = _invoke_side(path, "new", None, timeout)
        if "error" in new_res:
            row["error"] = new_res["error"]
            return row
        if "load_error" in new_res:
            row["load_error"] = new_res["load_error"]
            return row
        old_res = _invoke_side(path, "old", old_pkg, timeout)
        if "error" in old_res:
            row["error"] = old_res["error"]
            return row
        if "load_error" in old_res:
            row["load_error"] = old_res["load_error"]
            return row
    except subprocess.TimeoutExpired:
        row["error"] = f"timed out after {timeout:.0f} s"
        return row

    row.update(
        build_new=new_res["build_err"],
        build_old=old_res["build_err"],
        has_sens_new=new_res["has_sens"],
        has_sens_old=old_res["has_sens"],
        jac_ok_new=new_res["jac_ok"],
        jac_ok_old=old_res["jac_ok"],
        budget_cut=bool(new_res["budget_cut"] or old_res["budget_cut"]),
        seconds=round(time.monotonic() - t0, 2),
    )
    if (
        new_res["build_err"] != old_res["build_err"]
        or new_res["has_sens"] != old_res["has_sens"]
        or new_res["jac_ok"] != old_res["jac_ok"]
    ):
        row["outcome_differs"] = True

    def tally(new_list, old_list):
        same = 0
        declines = {"both": 0, "old_only": 0, "new_only": 0}
        pairs: dict[tuple[str, str], None] = {}
        misaligned = abs(len(new_list) - len(old_list))
        for (nk, nv), (ok, ov) in zip(new_list, old_list, strict=False):
            if nk != ok:
                misaligned += 1
                continue
            if nv is None or ov is None:
                kind = (
                    "both"
                    if (nv is None and ov is None)
                    else ("new_only" if nv is None else "old_only")
                )
                declines[kind] += 1
                continue
            if nv == ov:
                same += 1
            else:
                pairs[(ov, nv)] = None
        return same, declines, list(pairs), misaligned

    c_same, c_decl, c_pairs, c_mis = tally(new_res["c_calls"], old_res["c_calls"])
    e_same, e_decl, e_pairs, e_mis = tally(new_res["etk_calls"], old_res["etk_calls"])

    # Also convert changed ExprTk pairs to C for bit-identical evaluation.
    etk_c_pairs: list[list[str]] = []
    etk_unparsed = 0
    for oe, ne in e_pairs:
        converted = _exprtk_pair_to_c(oe, ne)
        if converted is None:
            etk_unparsed += 1
        elif converted[0] != converted[1]:
            etk_c_pairs.append([converted[0], converted[1]])

    row.update(
        n_c=len(new_res["c_calls"]),
        n_c_old=len(old_res["c_calls"]),
        n_c_same=c_same,
        n_c_diff=len(c_pairs),
        c_declines=c_decl,
        c_misaligned=c_mis,
        c_pairs=[list(p) for p in c_pairs],
        n_etk=len(new_res["etk_calls"]),
        n_etk_old=len(old_res["etk_calls"]),
        n_etk_same=e_same,
        n_etk_diff=len(e_pairs),
        etk_declines=e_decl,
        etk_misaligned=e_mis,
        etk_c_pairs=etk_c_pairs,
        etk_unparsed=etk_unparsed,
    )

    old_src, new_src = old_res["source"], new_res["source"]
    if old_src is not None and new_src is not None:
        row["source_byte_identical"] = old_src == new_src
        if old_src != new_src:
            n_lines, unexplained = _explain(old_src, new_src, set(c_pairs))
            row.update(
                lines_differing=n_lines,
                n_unexplained=len(unexplained),
                unexplained=unexplained[:_KEEP],
            )
    return row


# ─── Corpus discovery ────────────────────────────────────────────────────────


def _is_sbml(path: Path) -> bool:
    data = path.read_bytes()
    return b"<sbml" in data and b"ListOfMoleculeTypes" not in data


def _files(args) -> list[Path]:
    found: list[Path] = []
    for d in args.net or ():
        found += sorted(
            p for p in Path(d).expanduser().rglob("*.net") if "discontinuity" not in p.parts
        )
    for d in args.sbml or ():
        found += sorted(
            p
            for p in Path(d).expanduser().rglob("*.xml")
            if "discontinuity" not in p.parts and _is_sbml(p)
        )
    files: list[Path] = []
    digests: set[str] = set()
    for p in found:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest not in digests:
            digests.add(digest)
            files.append(p)
    if args.limit:
        files = files[: args.limit]
    return files


def sweep(args) -> None:
    files = _files(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if out.exists() and args.resume:
        seen = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    todo = [p for p in files if str(p) not in seen]
    print(f"{len(files)} files, {len(todo)} to run", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="codegen_sympy_old_") as tmp:
        old_pkg = _materialize_old_pkg(args.old_ref, Path(tmp))
        with open(out, "a") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(compare_one, p, old_pkg, args.timeout) for p in todo]
            for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                fh.write(json.dumps(fut.result()) + "\n")
                fh.flush()
                if k % 50 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)}", file=sys.stderr)


# ─── Phase 2: Compile bit-identity check ─────────────────────────────────────

_REF = re.compile(r"\b(p|y|obs|func|current_derivs)\[(\d+)\]")
_ARRAYS = ("p", "y", "obs", "func", "current_derivs")
_EDGES = (
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.5,
    0.5,
    3.0,
    7.25,
    100.0,
    1e-12,
    1e12,
    1e-300,
    -1e-300,
    5e-324,
    1e300,
    -1e300,
    1.7976931348623157e308,
    float("inf"),
    float("-inf"),
    float("nan"),
)
_TIMES = (0.0, 0.5, 1.0, 7.25, 100.0, 1e-9, 1e6, 3.0)


def _states(sizes: dict[str, int], seed: int) -> list[dict[str, list[float]]]:
    rng = random.Random(seed)

    def tame() -> float:
        r = rng.random()
        if r < 0.25:
            return float(rng.choice((0, 1, 2, 3)))
        v = rng.lognormvariate(0.0, 1.5)
        return -v if r > 0.9 else v

    out = []
    for k in range(_STATES):
        edge = k >= _STATES // 2
        state = {
            a: [rng.choice(_EDGES) if edge and rng.random() < 0.3 else tame() for _ in range(n)]
            for a, n in sizes.items()
        }
        state["t"] = [_TIMES[k % len(_TIMES)]]
        out.append(state)
    return out


_HEAD = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define ARGS const double *p, const double *y, const double *obs, const double *func, \
    const double *current_derivs, double t
#define UNUSED (void)p; (void)y; (void)obs; (void)func; (void)current_derivs; (void)t;
typedef double (*F)(ARGS);
"""

_MAIN = r"""
static int same(double a, double b) {
    uint64_t x, y;
    if (a != a && b != b) return 1;
    memcpy(&x, &a, 8); memcpy(&y, &b, 8);
    return x == y;
}
int main(int argc, char **argv) {
    FILE *fh = fopen(argv[1], "rb");
    int32_t n[6];
    if (!fh || fread(n, 4, 6, fh) != 6) return 2;
    size_t per = (size_t)n[0] + n[1] + n[2] + n[3] + n[4] + 1;
    double *all = malloc(sizeof(double) * per * n[5] + 8);
    if (fread(all, sizeof(double), per * n[5], fh) != per * n[5]) return 2;
    for (int i = 0; i < N_PAIRS; ++i) {
        for (int k = 0; k < n[5]; ++k) {
            const double *s = all + per * k;
            const double *p = s, *y = p + n[0], *obs = y + n[1], *func = obs + n[2];
            const double *cd = func + n[3];
            double t = cd[n[4]];
            double a = OLD[i](p, y, obs, func, cd, t);
            double b = NEW[i](p, y, obs, func, cd, t);
            if (!same(a, b)) printf("%d %d %a %a\n", i, k, a, b);
        }
    }
    return 0;
}
"""


def _program(
    pairs: list[tuple[str, str]], skip: set[int], compat_macros: bool
) -> tuple[str, dict[int, tuple[int, str]]]:
    import bngsim._codegen as cg

    lines = (
        _HEAD.strip().splitlines()
        + list(cg._MATH_CONSTANT_DEFINES)
        + list(cg._CODEGEN_PRELUDE_LINES)
    )
    if compat_macros:
        lines.append("#define bngsim_max fmax")
        lines.append("#define bngsim_min fmin")
    owner: dict[int, tuple[int, str]] = {}
    kept = [i for i in range(len(pairs)) if i not in skip]
    for j, i in enumerate(kept):
        for side, text in (("old", pairs[i][0]), ("new", pairs[i][1])):
            start = len(lines) + 1
            lines += [f"double {side}_{j}(ARGS) {{ UNUSED", f"return {text};", "}"]
            for ln in range(start, len(lines) + 1):
                owner[ln] = (i, side)
    lines.append(f"#define N_PAIRS {len(kept)}")
    for side, table in (("old", "OLD"), ("new", "NEW")):
        fns = "".join(f"{side}_{j}, " for j in range(len(kept)))
        lines.append(f"static const F {table}[] = {{{fns}0}};")
    return "\n".join(lines) + "\n" + _MAIN, owner


def _compile_batch(pairs: list[tuple[str, str]], seed: int, work: Path) -> dict:
    import bngsim._codegen as cg

    cc = cg._find_c_compiler()
    is_clang = (
        "clang"
        in subprocess.run(cc + ["--version"], capture_output=True, text=True).stdout.lower()
    )
    sizes = {a: 1 for a in _ARRAYS}
    for o, n in pairs:
        for m in _REF.finditer(o + " " + n):
            sizes[m.group(1)] = max(sizes[m.group(1)], int(m.group(2)) + 1)
    states = _states(sizes, seed)
    blob = struct.pack("<6i", *(sizes[a] for a in _ARRAYS), len(states))
    for s in states:
        vals = [v for a in _ARRAYS for v in s[a]] + s["t"]
        blob += struct.pack(f"<{len(vals)}d", *vals)
    states_path = work / f"states_{seed}.bin"
    states_path.write_bytes(blob)
    skip: dict[int, str] = {}
    flags = ["-O2", "-ffp-contract=off", "-w"] + (["-fbracket-depth=8192"] if is_clang else [])
    c_path = work / f"batch_{seed}.c"
    for _attempt in range(50):
        src, owner = _program(pairs, set(skip), compat_macros=True)
        exe = work / f"batch_{seed}"
        c_path.write_text(src)
        done = subprocess.run(
            cc + flags + [str(c_path), "-o", str(exe), "-lm"], capture_output=True, text=True
        )
        if done.returncode == 0:
            break
        error_at = re.compile(rf"{re.escape(c_path.name)}:(\d+):\d+: (?:fatal )?error: (.*)")
        bad = False
        for m in error_at.finditer(done.stderr):
            where = owner.get(int(m.group(1)))
            if where is None:
                return {"batch": seed, "error": done.stderr[:2000]}
            i, side = where
            skip.setdefault(i, f"{side}: {m.group(2)[:200]}")
            bad = True
        if not bad:
            return {"batch": seed, "error": done.stderr[:2000]}
    else:
        return {"batch": seed, "error": "did not compile after 50 rounds"}

    kept = [i for i in range(len(pairs)) if i not in skip]
    found: list[list[dict]] = []
    for compat_macros in (True, False):
        if not compat_macros:
            exe = work / f"batch_{seed}_exact"
            c_path.write_text(_program(pairs, set(skip), compat_macros=False)[0])
            done = subprocess.run(
                cc + flags + [str(c_path), "-o", str(exe), "-lm"], capture_output=True, text=True
            )
            if done.returncode != 0:
                return {"batch": seed, "error": done.stderr[:2000]}
        run = subprocess.run([str(exe), str(states_path)], capture_output=True, text=True)
        if run.returncode != 0:
            return {"batch": seed, "error": f"run exit {run.returncode}: {run.stderr[:500]}"}
        found.append([])
        for line in run.stdout.splitlines():
            j, k, a, b = line.split()
            found[-1].append(
                {"pair": list(pairs[kept[int(j)]]), "state": int(k), "old": a, "new": b}
            )
    refactor = {(tuple(d["pair"]), d["state"]) for d in found[0]}
    return {
        "batch": seed,
        "n_pairs": len(pairs),
        "n_compared": len(kept),
        "compile_failures": [[list(pairs[i]), why] for i, why in skip.items()],
        "differences": found[0],
        "minmax_differences": [
            d for d in found[1] if (tuple(d["pair"]), d["state"]) not in refactor
        ],
    }


def compile_all(args) -> None:
    rows = [
        json.loads(line) for line in Path(args.compile).read_text().splitlines() if line.strip()
    ]
    pairs: dict[tuple[str, str], tuple[str, str]] = {}
    for r in rows:
        for o, n in r.get("c_pairs", ()):
            pairs.setdefault((o, n), (r["file"], "c"))
        for o, n in r.get("etk_c_pairs", ()):
            pairs.setdefault((o, n), (r["file"], "exprtk"))
    unique = list(pairs)
    print(f"{len(unique)} distinct pairs of different derivative C", file=sys.stderr)
    batches = [unique[i : i + _BATCH] for i in range(0, len(unique), _BATCH)]
    out = Path(args.compile).with_suffix(".compiled.jsonl")
    with (
        tempfile.TemporaryDirectory(prefix="codegen_sympy_compile_") as tmp,
        open(out, "w") as fh,
        concurrent.futures.ThreadPoolExecutor(args.workers) as pool,
    ):
        futures = [pool.submit(_compile_batch, b, i, Path(tmp)) for i, b in enumerate(batches)]
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            result = fut.result()
            for d in [*result.get("differences", ()), *result.get("minmax_differences", ())]:
                f, kind = pairs[tuple(d["pair"])]
                d["file"] = f
                d["kind"] = kind
            for c in result.get("compile_failures", ()):
                f, kind = pairs[tuple(c[0])]
                c.extend([f, kind])
            fh.write(json.dumps(result) + "\n")
            fh.flush()
            print(f"  batch {k}/{len(batches)}", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)


# ─── Phase 3: Central-difference check against RHS ───────────────────────────

_FD_DRIVER = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int approx_ok(double a, double fd) {
    if (!isfinite(a) || !isfinite(fd)) return 1; /* skip singular/non-finite probes */
    double diff = fabs(a - fd);
    double scale = fmax(fabs(a), fabs(fd));
    return diff <= 1e-4 * scale + 1e-6;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *fh = fopen(argv[1], "rb");
    if (!fh) return 2;
    int32_t hdr[3]; /* n_species, n_params, n_prim */
    if (fread(hdr, 4, 3, fh) != 3) return 2;
    int ns = hdr[0], np = hdr[1], nprim = hdr[2];
    double *y = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *p = (double*)calloc((size_t)np + 1, sizeof(double));
    int32_t *prim = (int32_t*)calloc((size_t)nprim + 1, sizeof(int32_t));
    int32_t *fixed = (int32_t*)calloc((size_t)ns + 1, sizeof(int32_t));
    if (fread(y, sizeof(double), (size_t)ns, fh) != (size_t)ns) return 2;
    if (fread(p, sizeof(double), (size_t)np, fh) != (size_t)np) return 2;
    if (nprim > 0 && fread(prim, sizeof(int32_t), (size_t)nprim, fh) != (size_t)nprim) return 2;
    if (fread(fixed, sizeof(int32_t), (size_t)ns, fh) != (size_t)ns) return 2;
    fclose(fh);

    double t = 0.73;
    double *ydot = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *yp = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *ym = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *yp2 = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *ym2 = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *y_work = (double*)calloc((size_t)ns + 1, sizeof(double));
    double *p_work = (double*)calloc((size_t)np + 1, sizeof(double));
    memcpy(y_work, y, sizeof(double) * (size_t)ns);
    memcpy(p_work, p, sizeof(double) * (size_t)np);

    CodegenUserData ud;
    memset(&ud, 0, sizeof(ud));
    ud.param_values = p_work;

    /* 1. Check Jacobian J[:, j] against central difference of RHS w.r.t. y[j].
       Uses bngsim_codegen_jac if emitted, otherwise extracts J[:, j] from
       bngsim_codegen_sens_rhs(yS=e_j) - bngsim_codegen_sens_rhs(yS=0). */
    int jac_checked = 0, jac_bad = 0;
    double jac_max_err = 0.0;
#if CHECK_JAC || CHECK_SENS_JAC
    double *jac = (double*)calloc((size_t)ns * (size_t)ns + 1, sizeof(double));
#if CHECK_JAC
    bngsim_codegen_jac(t, y_work, jac, &ud);
#else
    {
        double *yS0 = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *ySj = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *base_dot = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *col_dot = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *tmp1 = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *tmp2 = (double*)calloc((size_t)ns + 1, sizeof(double));
        int32_t p0_idx = 0;
        CodegenSensUserData sud;
        memset(&sud, 0, sizeof(sud));
        sud.param_values = p_work;
        sud.plist = &p0_idx;
        sud.n_sens = 1;
        bngsim_codegen_rhs(t, y_work, ydot, &ud);
        bngsim_codegen_sens_rhs(1, t, y_work, ydot, 0, yS0, base_dot, &sud, tmp1, tmp2);
        for (int j = 0; j < ns; ++j) {
            if (fixed[j]) continue;
            ySj[j] = 1.0;
            memset(col_dot, 0, sizeof(double) * (size_t)ns);
            bngsim_codegen_sens_rhs(1, t, y_work, ydot, 0, ySj, col_dot, &sud, tmp1, tmp2);
            ySj[j] = 0.0;
            for (int i = 0; i < ns; ++i) {
                jac[(size_t)j * (size_t)ns + (size_t)i] = col_dot[i] - base_dot[i];
            }
        }
        free(yS0); free(ySj); free(base_dot); free(col_dot); free(tmp1); free(tmp2);
    }
#endif
    for (int j = 0; j < ns; ++j) {
        if (fixed[j]) continue;
        double base = y[j];
        double h1 = 1e-6 * (fabs(base) > 1e-12 ? fabs(base) : 1.0);
        double h2 = 1e-7 * (fabs(base) > 1e-12 ? fabs(base) : 1.0);
        y_work[j] = base + h1; bngsim_codegen_rhs(t, y_work, yp, &ud);
        y_work[j] = base - h1; bngsim_codegen_rhs(t, y_work, ym, &ud);
        y_work[j] = base + h2; bngsim_codegen_rhs(t, y_work, yp2, &ud);
        y_work[j] = base - h2; bngsim_codegen_rhs(t, y_work, ym2, &ud);
        y_work[j] = base;
        for (int i = 0; i < ns; ++i) {
            if (fixed[i]) continue;
            double a = jac[(size_t)j * (size_t)ns + (size_t)i];
            double fd1 = (yp[i] - ym[i]) / (2.0 * h1);
            double fd2 = (yp2[i] - ym2[i]) / (2.0 * h2);
            if (!isfinite(a) || !isfinite(fd1) || !isfinite(fd2)) continue;
            /* Skip discontinuous jump points where h1 and h2 themselves disagree wildly */
            if (!approx_ok(fd1, fd2) && fabs(fd1 - fd2) > 1e-2 * fmax(1.0, fmax(fabs(fd1), fabs(fd2)))) continue;
            jac_checked++;
            double err = fmin(
                fabs(a - fd1) / fmax(1.0, fmax(fabs(a), fabs(fd1))),
                fabs(a - fd2) / fmax(1.0, fmax(fabs(a), fabs(fd2)))
            );
            if (err > jac_max_err) jac_max_err = err;
            if (!approx_ok(a, fd1) && !approx_ok(a, fd2)) jac_bad++;
        }
    }
    free(jac);
#endif

    /* 2. Check sensitivity RHS df/dp[:, k] (with yS = 0) against central FD */
    int sens_checked = 0, sens_bad = 0;
    double sens_max_err = 0.0;
#if CHECK_SENS
    if (nprim > 0) {
        double *yS = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *ySdot = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *tmp1 = (double*)calloc((size_t)ns + 1, sizeof(double));
        double *tmp2 = (double*)calloc((size_t)ns + 1, sizeof(double));
        CodegenSensUserData sud;
        memset(&sud, 0, sizeof(sud));
        sud.param_values = p_work;
        sud.plist = prim;
        sud.n_sens = nprim;
        bngsim_codegen_rhs(t, y_work, ydot, &ud);
        for (int k = 0; k < nprim; ++k) {
            int p_idx = prim[k];
            memset(ySdot, 0, sizeof(double) * (size_t)ns);
            bngsim_codegen_sens_rhs(nprim, t, y_work, ydot, k, yS, ySdot, &sud, tmp1, tmp2);
            double base = p[p_idx];
            double h1 = 1e-6 * (fabs(base) > 1e-12 ? fabs(base) : 1.0);
            double h2 = 1e-7 * (fabs(base) > 1e-12 ? fabs(base) : 1.0);
            p_work[p_idx] = base + h1; bngsim_codegen_rhs(t, y_work, yp, &ud);
            p_work[p_idx] = base - h1; bngsim_codegen_rhs(t, y_work, ym, &ud);
            p_work[p_idx] = base + h2; bngsim_codegen_rhs(t, y_work, yp2, &ud);
            p_work[p_idx] = base - h2; bngsim_codegen_rhs(t, y_work, ym2, &ud);
            p_work[p_idx] = base;
            for (int i = 0; i < ns; ++i) {
                if (fixed[i]) continue;
                double a = ySdot[i];
                double fd1 = (yp[i] - ym[i]) / (2.0 * h1);
                double fd2 = (yp2[i] - ym2[i]) / (2.0 * h2);
                if (!isfinite(a) || !isfinite(fd1) || !isfinite(fd2)) continue;
                if (!approx_ok(fd1, fd2) && fabs(fd1 - fd2) > 1e-2 * fmax(1.0, fmax(fabs(fd1), fabs(fd2)))) continue;
                sens_checked++;
                double err = fmin(
                    fabs(a - fd1) / fmax(1.0, fmax(fabs(a), fabs(fd1))),
                    fabs(a - fd2) / fmax(1.0, fmax(fabs(a), fabs(fd2)))
                );
                if (err > sens_max_err) sens_max_err = err;
                if (!approx_ok(a, fd1) && !approx_ok(a, fd2)) sens_bad++;
            }
        }
        free(yS); free(ySdot); free(tmp1); free(tmp2);
    }
#endif

    printf("%d %d %.3e %d %d %.3e\n",
           jac_checked, jac_bad, jac_max_err,
           sens_checked, sens_bad, sens_max_err);
    free(y); free(p); free(prim); free(fixed); free(ydot); free(yp); free(ym); free(yp2); free(ym2); free(y_work); free(p_work);
    return 0;
}
"""


def _fd_check_one(path: Path, work: Path) -> dict:
    """Compile the model's generated combined C with the central-difference
    driver and verify J and df/dp against finite differences of RHS."""
    import bngsim._codegen as cg

    row: dict = {"file": str(path)}
    try:
        model = _load(path)
        data = model._core.codegen_data()
        species = data["species"]
        params = data["parameters"]
        ns = len(species)
        np_ = len(params)
        if ns == 0 or ns > 80:
            row["skipped"] = f"n_species={ns}"
            return row
        has_derived = any(bool(p.get("expression")) for p in params)
        if data.get("table_functions") or data.get("rateof_nesting", 0) > 0:
            row["skipped"] = "tfun/rateof"
            return row
        with _quiet_fd2():
            src, has_sens = cg.generate_combined_from_model(model, emit_output_sens=False)
        has_jac_fn = "bngsim_codegen_jac(" in src
        has_sens_fn = bool(has_sens and "bngsim_codegen_sens_rhs(" in src)
        if not has_jac_fn and not has_sens_fn:
            row["skipped"] = "no dense C jac or sens_rhs"
            return row
        # Skip df/dp finite difference when derived parameters exist (raw p[]
        # perturbation doesn't re-evaluate derived expressions); still check J!
        check_sens = bool(has_sens_fn and not has_derived)
        # Well-conditioned positive probe state in [0.4, 2.5] so every smooth
        # derivative is O(1) and central differences suffer no cancellation.
        rng = random.Random(hashlib.sha256(str(path).encode()).digest()[:8])
        y0 = [0.5 + 1.5 * rng.random() for _ in range(ns)]
        p0 = [0.4 + 2.0 * rng.random() for _ in range(np_)]
        vol_params = {
            int(s["volume_param_idx0"])
            for s in species
            if int(s.get("volume_param_idx0", -1)) >= 0
        }
        prim = (
            [i for i in range(np_) if i not in vol_params and params[i].get("is_const", True)][:40]
            if check_sens
            else []
        )
        tag = hashlib.sha256(str(path).encode()).hexdigest()[:12]
        c_path = work / f"fd_{tag}.c"
        exe = work / f"fd_{tag}"
        bin_path = work / f"fd_{tag}.bin"
        driver = (
            f"\n#define CHECK_JAC {1 if has_jac_fn else 0}"
            f"\n#define CHECK_SENS_JAC {1 if (not has_jac_fn and has_sens_fn and np_ > 0) else 0}"
            f"\n#define CHECK_SENS {1 if check_sens else 0}\n" + _FD_DRIVER
        )
        c_path.write_text(src + driver)
        blob = struct.pack("<3i", ns, np_, len(prim))
        blob += struct.pack(f"<{ns}d", *y0)
        blob += struct.pack(f"<{np_}d", *p0)
        if prim:
            blob += struct.pack(f"<{len(prim)}i", *prim)
        fixed_flags = [1 if s.get("fixed") else 0 for s in species]
        blob += struct.pack(f"<{ns}i", *fixed_flags)
        bin_path.write_bytes(blob)
        cc = cg._find_c_compiler()
        done = subprocess.run(
            cc + ["-O2", "-ffp-contract=off", "-w", str(c_path), "-o", str(exe), "-lm"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if done.returncode != 0:
            row["compile_error"] = done.stderr[:400]
            return row
        run = subprocess.run([str(exe), str(bin_path)], capture_output=True, text=True, timeout=30)
        if run.returncode != 0:
            row["run_error"] = f"exit {run.returncode}: {run.stderr[:300]}"
            return row
        parts = run.stdout.strip().split()
        row.update(
            jac_checked=int(parts[0]),
            jac_bad=int(parts[1]),
            jac_max_err=float(parts[2]),
            sens_checked=int(parts[3]),
            sens_bad=int(parts[4]),
            sens_max_err=float(parts[5]),
        )
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return row


def fd_all(args) -> None:
    if os.environ.get(_CONTROL_ENV):
        import bngsim._expr_sympy as es
        import bngsim._expr_tree as et

        real_from = es.from_sympy

        def sabotaged(expr, *, target="c", rewrites=True):
            tree = real_from(expr, target=target, rewrites=rewrites)
            if isinstance(tree, et.Neg):
                return tree.operand
            if isinstance(tree, et.Arith) and tree.op == "-":
                return et.Arith("+", tree.left, tree.right)
            return tree

        es.from_sympy = sabotaged

    rows = [json.loads(line) for line in Path(args.fd).read_text().splitlines() if line.strip()]
    # Pick models that actually exercised SymPy or saturable differentiation.
    candidates = [
        Path(r["file"])
        for r in rows
        if (r.get("n_c", 0) > 0 or r.get("n_etk", 0) > 0) and r.get("build_new") is None
    ]
    if args.limit:
        candidates = candidates[: args.limit]
    print(f"{len(candidates)} differentiated models for central-difference check", file=sys.stderr)
    out = Path(args.fd).with_suffix(".fd.jsonl")
    with (
        tempfile.TemporaryDirectory(prefix="codegen_sympy_fd_") as tmp,
        open(out, "w") as fh,
        concurrent.futures.ThreadPoolExecutor(args.workers) as pool,
    ):
        futures = [pool.submit(_fd_check_one, p, Path(tmp)) for p in candidates]
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 50 == 0 or k == len(candidates):
                print(f"  fd {k}/{len(candidates)}", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)


# ─── Summary ─────────────────────────────────────────────────────────────────


def summary(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    built = [r for r in rows if "n_c" in r]
    total = lambda key: sum(r.get(key, 0) for r in built)  # noqa: E731
    c_decl = {k: sum(r["c_declines"][k] for r in built) for k in ("both", "old_only", "new_only")}
    e_decl = {
        k: sum(r["etk_declines"][k] for r in built) for k in ("both", "old_only", "new_only")
    }
    compared = [r for r in built if "source_byte_identical" in r]
    byte_id = sum(1 for r in compared if r["source_byte_identical"])
    print(
        f"files: {len(rows)}; built both sides: {len(built)}; load refused: "
        f"{sum('load_error' in r for r in rows)}; child errors: {sum('error' in r for r in rows)}"
    )
    print(
        f"sources compared: {len(compared)}; byte-identical: {byte_id}; "
        f"differing lines: {total('lines_differing')}; "
        f"unexplained lines: {total('n_unexplained')}; "
        f"outcome differs: {sum(bool(r.get('outcome_differs')) for r in built)}; "
        f"budget cut: {sum(bool(r.get('budget_cut')) for r in built)}"
    )
    print(
        f"C derivatives: {total('n_c')} (old {total('n_c_old')}); same: {total('n_c_same')}; "
        f"distinct differing pairs: {len({tuple(p) for r in built for p in r['c_pairs']})}; "
        f"declines: {c_decl}; misaligned: {total('c_misaligned')}"
    )
    print(
        f"ExprTk derivatives: {total('n_etk')} (old {total('n_etk_old')}); "
        f"same: {total('n_etk_same')}; "
        f"distinct differing C-converted pairs: "
        f"{len({tuple(p) for r in built for p in r['etk_c_pairs']})}; "
        f"declines: {e_decl}; misaligned: {total('etk_misaligned')}; "
        f"unparsed: {total('etk_unparsed')}"
    )
    for r in rows:
        bad = {
            k: r[k]
            for k in ("error", "outcome_differs", "unexplained", "c_misaligned", "etk_misaligned")
            if r.get(k)
        }
        if bad:
            if "outcome_differs" in bad:
                bad["outcomes"] = {
                    "build": [r.get("build_old"), r.get("build_new")],
                    "has_sens": [r.get("has_sens_old"), r.get("has_sens_new")],
                    "jac_ok": [r.get("jac_ok_old"), r.get("jac_ok_new")],
                }
            print(json.dumps({"file": r["file"], **bad})[:1500])

    compiled = Path(path).with_suffix(".compiled.jsonl")
    if compiled.exists():
        res = [json.loads(line) for line in compiled.read_text().splitlines() if line.strip()]
        print(
            f"compiled: {sum(r.get('n_pairs', 0) for r in res)} pairs in {len(res)} batches; "
            f"compared: {sum(r.get('n_compared', 0) for r in res)} at {_STATES} states each; "
            f"refactor value differences: {sum(len(r.get('differences', ())) for r in res)}; "
            f"bngsim_min/max NaN/0 differences: "
            f"{sum(len(r.get('minmax_differences', ())) for r in res)}; "
            f"compile failures: {sum(len(r.get('compile_failures', ())) for r in res)}; "
            f"batch errors: {sum('error' in r for r in res)}"
        )
        for r in res:
            for c in r.get("compile_failures", ())[:_KEEP]:
                print(json.dumps({"compile_failure": c})[:1000])
            for d in r.get("differences", ())[:_KEEP]:
                print(json.dumps({"difference": d})[:1000])
            for d in r.get("minmax_differences", ())[:5]:
                print(json.dumps({"minmax_difference": d})[:1000])
            if "error" in r:
                print(json.dumps({"batch_error": r["error"]})[:1500])

    fd_path = Path(path).with_suffix(".fd.jsonl")
    if fd_path.exists():
        frows = [json.loads(line) for line in fd_path.read_text().splitlines() if line.strip()]
        checked = [r for r in frows if "jac_checked" in r]
        print(
            f"central-difference: {len(checked)} models verified "
            f"({sum('skipped' in r for r in frows)} skipped, "
            f"{sum('error' in r or 'compile_error' in r or 'run_error' in r for r in frows)} errors); "
            f"J entries checked: {sum(r['jac_checked'] for r in checked)}, "
            f"mismatches: {sum(r['jac_bad'] for r in checked)}; "
            f"df/dp entries checked: {sum(r['sens_checked'] for r in checked)}, "
            f"mismatches: {sum(r['sens_bad'] for r in checked)}"
        )
        for r in frows:
            if (
                r.get("jac_bad")
                or r.get("sens_bad")
                or r.get("compile_error")
                or r.get("run_error")
            ):
                print(json.dumps(r)[:1000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--net", action="append", help="a directory of .net files (recursive)")
    ap.add_argument("--sbml", action="append", help="a directory of SBML .xml files (recursive)")
    ap.add_argument("--out", help="JSON-lines file to write sweep rows to")
    ap.add_argument("--old-ref", default=_OLD_REF_DEFAULT, help="git ref for the old code")
    ap.add_argument("--resume", action="store_true", help="skip files already in --out")
    ap.add_argument("--limit", type=int, default=0, help="first N files only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--compile", help="compile differing pairs from a sweep JSON-lines file")
    ap.add_argument(
        "--fd", help="central-difference check against RHS for a sweep JSON-lines file"
    )
    ap.add_argument("--summary", help="summarize sweep, compile, and central-difference results")
    ap.add_argument("--side", choices=("new", "old"), help=argparse.SUPPRESS)
    ap.add_argument("--file", help=argparse.SUPPRESS)
    ap.add_argument("--old-pkg", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.side:
        old_pkg = Path(args.old_pkg) if args.old_pkg else None
        print(json.dumps(_run_side(Path(args.file), args.side, old_pkg=old_pkg)))
    elif args.compile:
        compile_all(args)
    elif args.fd:
        fd_all(args)
    elif args.summary:
        summary(args.summary)
    elif args.out:
        sweep(args)
    else:
        ap.error("give --out with --net/--sbml, --compile, --fd, or --summary")


if __name__ == "__main__":
    main()
