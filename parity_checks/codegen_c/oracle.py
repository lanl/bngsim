#!/usr/bin/env python3
"""The generated C from the expression tree, against the string translator it
replaced (#1919).

#1919 moved the generated C onto the expression tree (``bngsim._expr_c``) and
deleted the string translator (``_translate_expr_to_c`` and its passes). This
checks the two against each other over every model on hand, in two phases.

1. **Sweep** (``--out``). Each model runs in its own process with a time limit.
   The process loads the model, and builds its combined source twice, as a
   sensitivity run asks for it (right-hand side, sensitivity right-hand side,
   Jacobian, outputs, output sensitivities): once with this checkout's
   ``_codegen`` and once with the old one (``_codegen.py`` at ``--old-ref``,
   loaded beside it). Every text either one hands its translator is recorded
   with the C it got back, or the reason it was declined; a declined text is
   given ``0.0`` so the build goes on and every text is seen. A row says how
   many texts there were, how many came back the same, which came back
   different, and which either one declined. It also says whether the two
   sources differ anywhere but in the C of those texts.
2. **Compile** (``--compile``). Every pair of different C texts, from every
   row, is compiled side by side into one program, as generated C is compiled
   (``-ffp-contract=off``), and evaluated at 32 sampled states read from a
   file at run time, so the compiler can fold nothing. Every value must be the
   same double, any NaN matching any NaN.

A text the two print alike needs no compiling. The old C for a text was
compiled as the model's source was, so a text whose old C does not compile is
one the old translator wrote and the build then refused.

Usage::

    python parity_checks/codegen_c/oracle.py --out runs/codegen_c.jsonl --workers 6 \\
        --net ~/.cache/bngsim/networks --net tests/data \\
        --sbml parity_checks/rr_parity/models
    python parity_checks/codegen_c/oracle.py --compile runs/codegen_c.jsonl --workers 6
    python parity_checks/codegen_c/oracle.py --summary runs/codegen_c.jsonl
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
import struct
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# A row keeps at most this many examples of each kind of finding.
_KEEP = 20
# The states every pair of C texts is evaluated at.
_STATES = 32
# Pairs of C texts per compiled program.
_BATCH = 400
# The control: a printer that reads `+` below `-` and `*` below `/`, so it
# writes `a+(b-c)` as `a+b-c` and `a*(b/c)` as `a*b/c`, each of which rounds
# differently. The compile phase must see it.
_CONTROL_ENV = "BNGSIM_CODEGEN_C_ORACLE_CONTROL"


# ─── One model, in its own process ────────────────────────────────────────────


@contextlib.contextmanager
def _quiet_fd2():
    """The engine's warnings go to file descriptor 2 from C++."""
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


def _old_codegen(old_source: Path) -> types.ModuleType:
    """The old ``_codegen``, as a module of its own beside this checkout's. Its
    ``__file__`` is this checkout's, so what it reads beside itself is found."""
    import bngsim._codegen as new

    mod = types.ModuleType("bngsim._codegen_old")
    mod.__file__ = new.__file__
    mod.__package__ = "bngsim"
    sys.modules[mod.__name__] = mod
    exec(compile(old_source.read_text(), str(old_source), "exec"), mod.__dict__)
    return mod


def _recorder(mod: types.ModuleType, name: str, calls: list) -> None:
    """Record every call of ``mod.name`` as (text, C or None, decline or None),
    and give a declined text ``0.0`` so the build goes on."""
    real = getattr(mod, name)

    def recorded(expr, names):
        try:
            c = real(expr, names)
        except Exception as e:  # the decline is the finding
            calls.append((expr, None, f"{type(e).__name__}: {e}"))
            return "0.0"
        calls.append((expr, c, None))
        return c

    setattr(mod, name, recorded)


def _build(mod: types.ModuleType, model) -> tuple[str | None, str | None, bool]:
    """(source, error, whether a derivation ran out of its time budget)."""
    from bngsim._jacobian import _budget_cuts

    cuts = _budget_cuts()
    try:
        with _quiet_fd2():
            source, _ = mod.generate_combined_from_model(model, emit_output_sens=True)
        error = None
    except Exception as e:
        source, error = None, f"{type(e).__name__}: {str(e)[:300]}"
    return source, error, _budget_cuts() != cuts


_FUNC_LINE = re.compile(r"^(\s*func\[\d+\] = )(.*)(;  /\* .* \*/)$")


def _explain(old_src: str, new_src: str, pairs: set[tuple[str, str]]) -> tuple[int, list]:
    """(lines that differ, those not explained by a pair of C texts)."""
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
    unexplained = []
    for x, y in differing:
        if x is not None and y is not None:
            mx, my = _FUNC_LINE.match(x), _FUNC_LINE.match(y)
            if (
                mx
                and my
                and mx.group(1) == my.group(1)
                and mx.group(3) == my.group(3)
                and (mx.group(2), my.group(2)) in pairs
            ):
                continue
            if any(o in x and x.replace(o, n, 1) == y for o, n in pairs):
                continue
        unexplained.append([x, y])
    return len(differing), unexplained


def check_one(path: Path, old_source: Path) -> dict:
    row: dict = {"file": str(path)}
    try:
        model = _load(path)
    except Exception as e:
        row["load_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return row
    import bngsim._codegen as new

    if os.environ.get(_CONTROL_ENV):
        import bngsim._expr_c as expr_c

        expr_c._C_LEVEL["+"] = 6
        expr_c._C_LEVEL["/"] = 11
    old = _old_codegen(old_source)
    new_calls: list = []
    old_calls: list = []
    _recorder(new, "_rate_law_c", new_calls)
    _recorder(old, "_translate_expr_to_c", old_calls)
    new_src, new_err, new_cut = _build(new, model)
    old_src, old_err, old_cut = _build(old, model)
    row.update(
        n_texts=len(new_calls),
        n_texts_old=len(old_calls),
        build_new=new_err,
        build_old=old_err,
        budget_cut=new_cut or old_cut,
    )
    if new_err != old_err:
        row["build_differs"] = True
    misaligned = 0
    same = 0
    pairs: dict[tuple[str, str], None] = {}
    declines = {"both": 0, "old_only": 0, "new_only": 0}
    decline_examples: list = []
    for (text, new_c, new_why), (old_text, old_c, old_why) in zip(
        new_calls, old_calls, strict=False
    ):
        if text != old_text:
            misaligned += 1
            continue
        if new_why or old_why:
            kind = "both" if new_why and old_why else ("new_only" if new_why else "old_only")
            declines[kind] += 1
            if kind != "both" and len(decline_examples) < _KEEP:
                decline_examples.append([text[:500], old_c, old_why, new_c, new_why])
            continue
        if new_c == old_c:
            same += 1
        else:
            pairs[(old_c, new_c)] = None
    row.update(
        n_same=same,
        n_different=len(new_calls) - same - sum(declines.values()) - misaligned,
        misaligned=misaligned + abs(len(new_calls) - len(old_calls)),
        declines=declines,
        decline_examples=decline_examples,
        pairs=[list(p) for p in pairs],
    )
    if new_src is not None and old_src is not None and new_src != old_src:
        placeholders = {
            (o if o is not None else "0.0", n if n is not None else "0.0")
            for (_, n, _), (_, o, _) in zip(new_calls, old_calls, strict=False)
        }
        n_lines, unexplained = _explain(old_src, new_src, set(pairs) | placeholders)
        row.update(
            lines_differing=n_lines,
            n_unexplained=len(unexplained),
            unexplained=unexplained[:_KEEP],
        )
    return row


# ─── The sweep ────────────────────────────────────────────────────────────────


def _is_sbml(path: Path) -> bool:
    """SBML, not the BioNetGen XML NFsim reads, whose root is also <sbml>."""
    data = path.read_bytes()
    return b"<sbml" in data and b"ListOfMoleculeTypes" not in data


def _files(args) -> list[Path]:
    """The files under the directories given, once each by content."""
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


def _old_source(ref: str, out: Path) -> Path:
    text = subprocess.run(
        ["git", "show", f"{ref}:python/bngsim/_codegen.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    path = out.with_name(out.stem + ".old_codegen.py")
    path.write_text(text)
    return path


def _run_child(path: Path, old_source: Path, timeout: float) -> dict:
    cmd = [sys.executable, __file__, "--one", str(path), "--old-source", str(old_source)]
    t0 = time.monotonic()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"file": str(path), "error": f"timed out after {timeout:.0f} s"}
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-3:]
        return {"file": str(path), "error": f"exit {done.returncode}: {' | '.join(tail)[:500]}"}
    row = json.loads(done.stdout.strip().splitlines()[-1])
    row["seconds"] = round(time.monotonic() - t0, 2)
    return row


def sweep(args) -> None:
    files = _files(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old_source = _old_source(args.old_ref, out)
    seen: set[str] = set()
    if out.exists() and args.resume:
        seen = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    todo = [p for p in files if str(p) not in seen]
    print(f"{len(files)} files, {len(todo)} to run", file=sys.stderr)
    with open(out, "a") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_run_child, p, old_source, args.timeout) for p in todo]
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", file=sys.stderr)


# ─── The compile phase ───────────────────────────────────────────────────────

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
    """Half tame (moderate values, small integers, exact zeros), half with the
    edges of the doubles among them."""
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
typedef double (*TfunEvalFn)(int tf_id, double x, void* ctx);
typedef struct { TfunEvalFn tfun_eval; void* tfun_ctx; } D;
static double stub_tfun(int id, double x, void* ctx) { (void)ctx; return 0.75 * x + id; }
#define ARGS const double *p, const double *y, const double *obs, const double *func, \
    const double *current_derivs, double t, const D *data
#define UNUSED (void)p; (void)y; (void)obs; (void)func; (void)current_derivs; (void)t; \
    (void)data;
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
    D data = {stub_tfun, NULL};
    for (int i = 0; i < N_PAIRS; ++i) {
        for (int k = 0; k < n[5]; ++k) {
            const double *s = all + per * k;
            const double *p = s, *y = p + n[0], *obs = y + n[1], *func = obs + n[2];
            const double *cd = func + n[3];
            double t = cd[n[4]];
            double a = OLD[i](p, y, obs, func, cd, t, &data);
            double b = NEW[i](p, y, obs, func, cd, t, &data);
            if (!same(a, b)) printf("%d %d %a %a\n", i, k, a, b);
        }
    }
    return 0;
}
"""


def _program(
    pairs: list[tuple[str, str]], skip: set[int], abs_as_fabs: bool
) -> tuple[str, dict[int, tuple[int, str]]]:
    """The C of one batch, and the pair and side ("old" or "new") each line of
    a pair's function belongs to. With ``abs_as_fabs`` the new C's
    ``bngsim_abs`` is the old C's ``fabs``: what the printer writes but for the
    one change it makes on purpose (ExprTk's ``abs`` keeps the sign of -0.0)."""
    import bngsim._codegen as cg

    # M_PI and M_E defined as a generated source defines them, whatever <math.h> does.
    lines = (
        _HEAD.strip().splitlines()
        + list(cg._MATH_CONSTANT_DEFINES)
        + list(cg._CODEGEN_PRELUDE_LINES)
    )
    if abs_as_fabs:
        lines.append("#define bngsim_abs fabs")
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
    """Compile and run one batch: the pairs whose old or new C does not
    compile, every value that differs with the new ``abs`` read as the old
    ``fabs``, and every further value that differs as the new C is printed."""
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
        src, owner = _program(pairs, set(skip), abs_as_fabs=True)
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
    for abs_as_fabs in (True, False):
        if not abs_as_fabs:
            exe = work / f"batch_{seed}_abs"
            c_path.write_text(_program(pairs, set(skip), abs_as_fabs=False)[0])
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
        "abs_differences": [d for d in found[1] if (tuple(d["pair"]), d["state"]) not in refactor],
    }


def compile_all(args) -> None:
    rows = [
        json.loads(line) for line in Path(args.compile).read_text().splitlines() if line.strip()
    ]
    pairs: dict[tuple[str, str], str] = {}
    for r in rows:
        for o, n in r.get("pairs", ()):
            pairs.setdefault((o, n), r["file"])
    unique = list(pairs)
    print(f"{len(unique)} distinct pairs of different C", file=sys.stderr)
    batches = [unique[i : i + _BATCH] for i in range(0, len(unique), _BATCH)]
    out = Path(args.compile).with_suffix(".compiled.jsonl")
    with (
        tempfile.TemporaryDirectory(prefix="codegen_c_oracle_") as tmp,
        open(out, "w") as fh,
        concurrent.futures.ThreadPoolExecutor(args.workers) as pool,
    ):
        futures = [pool.submit(_compile_batch, b, i, Path(tmp)) for i, b in enumerate(batches)]
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            result = fut.result()
            for d in [*result.get("differences", ()), *result.get("abs_differences", ())]:
                d["file"] = pairs[tuple(d["pair"])]
            for c in result.get("compile_failures", ()):
                c.append(pairs[tuple(c[0])])
            fh.write(json.dumps(result) + "\n")
            fh.flush()
            print(f"  batch {k}/{len(batches)}", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)


# ─── Summary ─────────────────────────────────────────────────────────────────


def summary(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    built = [r for r in rows if "n_texts" in r]
    total = lambda key: sum(r.get(key, 0) for r in built)  # noqa: E731
    declines = {k: sum(r["declines"][k] for r in built) for k in ("both", "old_only", "new_only")}
    print(
        f"files: {len(rows)}; loaded and built: {len(built)}; load refused: "
        f"{sum('load_error' in r for r in rows)}; child errors: {sum('error' in r for r in rows)}"
    )
    print(
        f"texts: {total('n_texts')} (old {total('n_texts_old')}); the same C: {total('n_same')}; "
        f"different C: {total('n_different')}; misaligned: {total('misaligned')}"
    )
    print(f"distinct pairs of different C: {len({tuple(p) for r in built for p in r['pairs']})}")
    print(f"declined: {declines}")
    print(f"builds that differ in outcome: {sum(bool(r.get('build_differs')) for r in built)}")
    # A line of the new source's prelude that the old one lacks (bngsim_abs) is
    # the prelude's change, not a text's.
    import bngsim._codegen as cg

    prelude = set(cg._CODEGEN_PRELUDE_LINES)
    in_prelude = 0
    for r in built:
        rest = [u for u in r.get("unexplained", ()) if not (u[0] is None and u[1] in prelude)]
        if r.get("n_unexplained", 0) <= _KEEP:
            in_prelude += r.get("n_unexplained", 0) - len(rest)
            r["unexplained"] = rest
    print(
        f"sources compared: {sum(r['build_new'] is None and r['build_old'] is None for r in built)}; "
        f"differing lines: {total('lines_differing')}; lines of the new prelude the old source "
        f"lacks: {in_prelude}; any other line not explained by the texts' C: "
        f"{total('n_unexplained') - in_prelude}; derivations cut by the time budget: "
        f"{sum(bool(r.get('budget_cut')) for r in built)}"
    )
    for r in rows:
        bad = {
            k: r[k]
            for k in ("error", "build_differs", "decline_examples", "unexplained", "misaligned")
            if r.get(k)
        }
        if bad:
            if "build_differs" in bad:
                bad["builds"] = [r.get("build_old"), r.get("build_new")]
            print(json.dumps({"file": r["file"], **bad})[:2000])
    compiled = Path(path).with_suffix(".compiled.jsonl")
    if compiled.exists():
        res = [json.loads(line) for line in compiled.read_text().splitlines() if line.strip()]
        print(
            f"compiled: {sum(r.get('n_pairs', 0) for r in res)} pairs in {len(res)} programs; "
            f"compared: {sum(r.get('n_compared', 0) for r in res)} at {_STATES} states each; "
            f"value differences: {sum(len(r.get('differences', ())) for r in res)}; "
            f"pairs that did not compile: {sum(len(r.get('compile_failures', ())) for r in res)}; "
            f"programs in error: {sum('error' in r for r in res)}"
        )
        by_abs = [d for r in res for d in r.get("abs_differences", ())]
        kinds: dict[str, int] = {}
        for d in by_abs:
            kind = f"{d['old']} -> {d['new']}"
            kinds[kind] = kinds.get(kind, 0) + 1
        print(
            f"further value differences of ExprTk's abs for fabs: {len(by_abs)}, in "
            f"{len({tuple(d['pair']) for d in by_abs})} pairs, "
            f"{sum('bngsim_abs(' not in d['pair'][1] for d in by_abs)} of them in a pair with no "
            f"abs; old -> new: {dict(sorted(kinds.items(), key=lambda kv: -kv[1]))}"
        )
        for r in res:
            for c in r.get("compile_failures", ())[:_KEEP]:
                print(json.dumps({"compile_failure": c})[:1000])
            for d in r.get("differences", ())[:_KEEP]:
                print(json.dumps({"difference": d})[:1000])
            for d in r.get("abs_differences", ())[:3]:
                print(json.dumps({"abs_difference": d})[:1000])
            if "error" in r:
                print(json.dumps({"program_error": r["error"]})[:2000])


# Main's last commit with the string translator, before #1919: its
# _codegen.py is the one this checks the printer against.
_LAST_TRANSLATOR = "d34ddfb8ebb2f5a613976e48658187be72962a41"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--net", action="append", help="a directory of .net files (recursive)")
    ap.add_argument("--sbml", action="append", help="a directory of SBML .xml files (recursive)")
    ap.add_argument("--out", help="the JSON-lines file to append rows to")
    ap.add_argument(
        "--old-ref",
        default=_LAST_TRANSLATOR,
        help="the commit whose _codegen is the old (default: main's last with the translator)",
    )
    ap.add_argument("--resume", action="store_true", help="skip files --out already has")
    ap.add_argument("--limit", type=int, default=0, help="the first N files only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per model")
    ap.add_argument("--compile", help="compile the pairs a sweep's JSON-lines file holds")
    ap.add_argument("--summary", help="print the totals of a sweep (and its compile phase)")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--old-source", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(check_one(Path(args.one), Path(args.old_source))))
    elif args.compile:
        compile_all(args)
    elif args.summary:
        summary(args.summary)
    elif args.out:
        sweep(args)
    else:
        ap.error("give --out with --net/--sbml, --compile, or --summary")


if __name__ == "__main__":
    main()
