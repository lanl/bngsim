#!/usr/bin/env python3
"""The switch table against what today's code handles, over the corpora (#1922).

For each model file it builds :func:`bngsim._switch_table.switch_table` and
compares its surfaces with the ones today's engine stops or roots at:

* :meth:`bngsim.Model.time_discontinuity_conditions`, the stops a run places
  (with the SBML loader's registered roots among them);
* :meth:`bngsim.Model.state_switch_root_conditions`, the state roots a plain
  run gives CVODE;
* every event's trigger, which the engine roots on as a whole;
* :meth:`bngsim.Model.table_function_breaks`, the knots of a table read at
  time, or at a unit-rate counter, that a run stops at.

Today's lists hold texts, some rewritten: a ``floor(u)`` as
``sin(pi*(u))<0``, a ``round`` as the ``cos`` form, a ``mod(a, b)`` as
``sin(pi*(a)/(b))<0``, ``min`` and ``max`` as each pair of their arguments, a
kink inside a comparison as its edges (each ``abs(u)`` as ``u`` and ``-u``).
Each text is read back to the surfaces it stands for, and a surface is keyed by
its residual up to a factor of a number and parameters, functions followed. A
switch of the table matches today's code where one of its keys is one of
today's: the key of its own residual, or, where the residual holds a kink, of
one of its edges.

A row says what matched, every switch the table has that today's code does
not (each with the reason the summary sorts it by), every surface today's code
has that the table does not, what each matched switch reads beside the list
today's code puts it on, and every D8 mark.

Each model runs in its own process, with a time limit, so a slow or crashing
load costs one row. ``--summary`` prints the totals, every difference by
reason, and every mark.

Usage::

    python parity_checks/switch_table/oracle.py --out runs/switch_table.jsonl \\
        --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models \\
        --net parity_checks --sbml parity_checks/rr_parity/models \\
        --sbml benchmarks/suites/biomodels/data/sbml_downloads --sbml tests/data \\
        --workers 6
    python parity_checks/switch_table/oracle.py --summary runs/switch_table.jsonl
    python parity_checks/switch_table/oracle.py --suite
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
# A row keeps at most this many examples of each kind of difference.
_KEEP = 40


# ─── Keys ─────────────────────────────────────────────────────────────────────


def _exact_key(g: dict) -> tuple:
    """A key for the surfaces at each integer of ``g``, which a factor moves:
    ``g`` itself, up to its sign."""
    if not g:
        return ()
    items = sorted(g.items())
    sign = 1.0 if min(g.items())[1] > 0 else -1.0
    return tuple((m, float(f"{sign * c:.12g}")) for m, c in items)


class _Keys:
    """Surface keys in one model's terms."""

    def __init__(self, st, text):
        self.st = st
        self.model = st._Model(text)
        st._recognize_clocks(self.model)
        self.constant = self.model.constant

    def poly(self, tree, switched=None) -> dict:
        return self.model.poly(tree, switched)

    def kinks(self, tree) -> list:
        """The kinks (``abs``, ``max``, ``min``, ``clamp``) in ``tree`` and in
        the functions and derived parameters it reads, each with its sides."""
        st = self.st
        out = []
        seen: set[str] = set()
        todo = [tree]
        while todo:
            for n in st._walk(todo.pop()):
                if isinstance(n, st.Func) and n.name == "abs" and len(n.args) == 1:
                    out.append((n, (n.args[0], st.Neg(n.args[0]))))
                elif isinstance(n, st.Func) and n.name in ("max", "min", "clamp"):
                    out.append((n, tuple(n.args)))
                elif st._is_name(n) and n.name not in seen and self.model.has_body(n.name):
                    seen.add(n.name)
                    body = self.model.body(n.name)
                    if body is not None:
                        todo.append(body)
        return out

    def zero(self, g: dict) -> tuple:
        return ("zero", self.st._poly_key(g, self.constant))

    def residual_keys(self, tree, surfaces="zero", knots=()) -> set:
        """The key of a residual's own surfaces, and of each edge where it
        holds a kink (``abs``, ``max``, ``min``): the residual with the kink
        put as each of its sides, every combination up to 16."""
        st = self.st
        kinks = self.kinks(tree)
        variants = [self.poly(tree)]
        if kinks and math.prod(len(s) for _, s in kinks) <= 16:
            switched = {id(n): ("k", i) for i, (n, _) in enumerate(kinks)}
            g = self.poly(tree, switched)
            variants = [g]
            for i, (_, sides) in enumerate(kinks):
                nxt = []
                for v in variants:
                    for side in sides:
                        sub = st._substitute(v, ("k", i), self.poly(side, switched))
                        if sub is not None:
                            nxt.append(sub)
                variants = nxt or variants
            variants.append(self.poly(tree))
        out = set()
        for v in variants:
            if surfaces == "zero":
                out.add(self.zero(v))
            else:
                out.add((surfaces, _exact_key(v), tuple(knots)))
        return out

    def switch_keys(self, s) -> set:
        keys = self.residual_keys(s.residual, s.surfaces, s.knots)
        if s.construct == "table":
            # Today stops at a table's knots by what it is read at.
            index = s.residual
            if isinstance(index, self.st.Time):
                keys.add(("table", "time"))
            elif getattr(index, "name", None):
                keys.add(("table", index.name))
        return keys

    def today_keys(self, text: str) -> tuple[set, str]:
        """The keys of one of today's entries, and how it was read: a
        comparison (``compare``), one of today's rewritten step forms
        (``step``), or a call whose every switch is a stop (``call``)."""
        st = self.st
        tree = self.model.parse(text)
        compares = []
        stack = [tree]
        while stack:
            n = stack.pop()
            if isinstance(n, st.Logic):
                stack.extend(n.children)
            elif isinstance(n, st.Compare):
                compares.append(n)
        if not compares:
            keys = set()
            for site in st._sites(tree, "today", "today", self.model):
                keys |= self.residual_keys(site.residual, site.surfaces, site.knots)
            return keys, "call"
        keys = set()
        how = "compare"
        for c in compares:
            step = self._step_form(c)
            if step is not None:
                keys.add(step)
                how = "step"
            else:
                keys |= self.residual_keys(st._minus(c.left, c.right))
        return keys, how

    def _step_form(self, c) -> tuple | None:
        """Today's ``sin(pi*(u))<0`` (each integer of u) or ``cos(pi*(u))<0``
        (each half-integer), read back: exactly the text
        ``_switch_sensitivity._turn_atoms`` writes, pi as
        ``repr(math.pi)`` leading the product, so that a model's own
        ``sin(100*t) > 0`` is read as the comparison it is."""
        st = self.st
        side = c.left
        if not (
            c.op == "<"
            and isinstance(c.right, st.Num)
            and c.right.value == 0
            and isinstance(side, st.Func)
            and side.name in ("sin", "cos")
            and len(side.args) == 1
        ):
            return None
        lead = side.args[0]
        while isinstance(lead, st.Arith) and lead.op in ("*", "/"):
            lead = lead.left
        if not (isinstance(lead, st.Num) and lead.text == repr(math.pi)):
            return None
        arg = self.poly(side.args[0])
        scaled = {m: v / math.pi for m, v in arg.items()}
        surfaces = "integers" if side.name == "sin" else "half-integers"
        return (surfaces, _exact_key(scaled), ())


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

    # The loaders' warnings (a rewritten rate law, a unit) are no part of a row.
    with (
        _quiet_fd2(),
        contextlib.redirect_stderr(open(os.devnull, "w")),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        if path.suffix == ".net":
            return bngsim.Model.from_net(str(path))
        return bngsim.Model.from_sbml(str(path))


def _nested(s, tree, st) -> bool:
    """Whether a switch sits inside another switch's condition: a proper
    ancestor on its path is a comparison or a step or kink call."""
    node = tree
    for i in s.path:
        if isinstance(node, (st.Compare,)) or (
            isinstance(node, st.Func)
            and node.name in ("floor", "ceil", "trunc", "frac", "round", "rint", "mod", "abs",
                              "max", "min", "sgn", "sign", "roundn", "clamp", "iclamp", "inrange")
        ) or (isinstance(node, st.Arith) and node.op == "%"):  # fmt: skip
            return True
        node = node.children[i]
    return False


def _reason(s, trees, st) -> str:
    """Why a switch of the table has no surface in today's lists."""
    if s.where in ("event assignment", "event delay", "event priority"):
        return "event expression, read only when its event fires"
    if s.where == "algebraic":
        return "algebraic equation"
    if s.reads == "parameter":
        return "reads parameters only: no crossing in a run"
    if s.construct == "truth":
        return "a value read as a truth value (true where not 0)"
    if s.holds in ("==", "!="):
        return "an equality"
    if not s.in_rhs and s.where != "event trigger":
        return "in an expression no rate law reads"
    if s.construct == "table":
        if isinstance(s.residual, st.Time):
            return "a table read at time whose knots today skips: samples of a smooth signal"
        return "a table read at what is not a unit-rate counter: no stop today (#1657)"
    if _nested(s, trees[(s.where, s.owner)], st):
        return "inside another switch's condition"
    if s.where == "parameter":
        return "in a derived parameter"
    return "unexplained"


def check_one(path: Path) -> dict:
    from bngsim import _switch_table as st
    from bngsim._expr_tree import ExpressionSyntaxError
    from bngsim._switch_sensitivity import switch_condition_scope

    row: dict = {"file": str(path), "kind": path.suffix.lstrip(".")}
    try:
        model = _load(path)
    except Exception as e:  # noqa: BLE001 - a load the engine refuses is a row
        row["load_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
        return row

    t0 = time.perf_counter()
    try:
        text = st.ModelText.of(model)
        table = st.read_switches(text)
    except Exception as e:  # noqa: BLE001 - a table the pass cannot build is a row
        row["table_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return row
    row["seconds_table"] = round(time.perf_counter() - t0, 3)
    keys = _Keys(st, text)

    # Today's lists.
    today: list[tuple[str, str]] = []
    with _quiet_fd2():
        try:
            time_list = list(model.time_discontinuity_conditions())
            state_list = list(model.state_switch_root_conditions())
        except Exception as e:  # noqa: BLE001
            row["today_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            time_list, state_list = [], []
    registered = set(getattr(model, "_time_disc_conditions", ()) or ())
    for c in time_list:
        today.append(("registered" if c in registered else "time", c))
    for c in state_list:
        today.append(("state", c))
    today_keys: list[tuple[str, str, set, str]] = []
    unread: list[dict] = []
    for source, c in today:
        try:
            k, how = keys.today_keys(c)
        except ExpressionSyntaxError as e:
            unread.append({"source": source, "text": c[:300], "error": str(e)[:200]})
            continue
        today_keys.append((source, c, k, how))
    # A table's knots, where today stops at them: a table read at time, or
    # at an observable that is a unit-rate counter (table_function_stops).
    with _quiet_fd2():
        try:
            breaks = model.table_function_breaks()
            counters = set(switch_condition_scope(model._core).clocks) if breaks else set()
        except Exception as e:  # noqa: BLE001
            row["today_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            breaks, counters = [], set()
    for kind, obs_idx, _, _ in breaks:
        index = "time" if kind == "time" else text.observables[obs_idx][0]
        if index == "time" or index in counters:
            today_keys.append(("table", f"table read at {index}", {("table", index)}, "table"))
    event_keys: set = set()
    for e in text.events:
        if e.trigger:
            for site in st._sites(keys.model.parse(e.trigger), "event", e.id, keys.model):
                event_keys |= keys.residual_keys(site.residual, site.surfaces, site.knots)

    all_today = set().union(event_keys, *(k for _, _, k, _ in today_keys))
    trees = {(where, owner): tree for where, owner, tree in st._expressions(st._Model(text))}

    switch_keys = [keys.switch_keys(s) for s in table]
    all_here = set().union(*switch_keys) if switch_keys else set()

    reasons = collections.Counter()
    here_only: list[dict] = []
    classes = collections.Counter()
    matched = 0
    for s, k in zip(table, switch_keys, strict=True):
        hit = k & all_today
        if hit:
            matched += 1
            lists = sorted(
                {src for src, _, tk, _ in today_keys if tk & k}
                | ({"event"} if k & event_keys else set())
            )
            classes[f"{s.reads} | {'+'.join(lists)}"] += 1
            continue
        why = _reason(s, trees, st)
        reasons[why] += 1
        if len(here_only) < _KEEP or why == "unexplained":
            here_only.append({"switch": repr(s), "why": why})
    today_only = [
        {"source": src, "text": c[:300], "read_as": how}
        for src, c, k, how in today_keys
        if not (k & all_here)
    ]
    row.update(
        n_switches=len(table),
        n_surfaces=len({s.surface for s in table}),
        by_reads=dict(collections.Counter(s.reads for s in table)),
        by_kind=dict(collections.Counter(s.kind for s in table)),
        by_where=dict(collections.Counter(s.where for s in table)),
        n_clocks=len(table.clocks),
        n_clocks_made=sum(c.made for c in table.clocks),
        n_delayed=sum(s.delayed for s in table),
        n_today=len(today),
        n_events=len(text.events),
        matched=matched,
        here_only_reasons=dict(reasons),
        here_only=here_only,
        today_only=today_only,
        today_unread=unread,
        classes=dict(classes),
        marks=[
            {
                "switch": repr(table[m.switch]),
                "side": m.side,
                "op": m.op,
                "owner": m.owner,
                "text": m.text[:200],
                "on_surface": m.on_surface,
            }
            for m in table.marks
        ],
        unresolved=sorted(table.unresolved),
    )
    return row


# ─── The suite's declarations ─────────────────────────────────────────────────

#: The cases whose declarations the table does not match, each with what the
#: table has and why. The suite declares a case's surfaces as a run meets
#: them; the table lists one switch per comparison or kink, and a switch's
#: surface is the zero set of its residual, which can have more than one part.
_SUITE_KNOWN: dict[str, tuple[dict[tuple[str, str], int], str]] = {
    "table_index_function": (
        {("time", "jump"): 1},
        "one table, one switch: its knots are its surfaces, two of them changing its value",
    ),
    "triangle_time": (
        {("time", "bend"): 2},
        "max(0, 1 - abs(u)): the abs is one surface, the max's residual has two zeros",
    ),
    "triangle_clock": ({("state", "bend"): 2}, "as triangle_time, at a clock"),
    "clock_triangle_weak": ({("state", "bend"): 2}, "as triangle_time, at a clock"),
    "coupling_triangle": ({("state", "bend"): 2}, "as triangle_time, at a clock"),
    "event_unlisted_value": (
        {("state", "jump"): 2, ("time", "jump"): 2},
        "y is a clock at rate 0 that an event sets, read as state; the floor inside "
        "the comparison is a switch of its own; the two triggers are switches too",
    ),
    "event_double_apart": (
        {("time", "jump"): 3},
        "time()==0.3 and time()>=0.3 share one surface",
    ),
    "event_trigger_step": (
        {("state", "jump"): 1, ("time", "jump"): 1},
        "the trigger holds an if over time, a switch of its own",
    ),
    "counter_onset_sbml": (
        {("state", "jump"): 1, ("state", "bend"): 1},
        "the onset is continuous only where a parameter is above 1, so it is listed as a jump",
    ),
    "mod_state": (
        {("state", "jump"): 2},
        "the mod's jumps at integers are inside the comparison, a switch of their own",
    ),
}


def suite() -> int:
    """The table against each discontinuity-suite case's declared switches:
    one per surface, its kind, and what it reads (a clock declared ``state``,
    as the suite declares every clock switch). Prints every case that
    differs, and returns how many differ other than as :data:`_SUITE_KNOWN`
    says."""
    sys.path.insert(0, str(_REPO / "parity_checks" / "discontinuity"))
    import _cases  # noqa: PLC0415
    import _sweep  # noqa: PLC0415
    from bngsim._switch_table import switch_table

    differ = known = 0
    for case in _cases.CASES:
        with _quiet_fd2():
            table = switch_table(_sweep.load(case))
        # One entry per surface the right-hand side or an event trigger has:
        # a jump where any switch on it jumps.
        surfaces: dict[int, tuple[str, str]] = {}
        for s in table:
            if not (s.in_rhs or s.where == "event trigger"):
                continue
            reads = "state" if s.reads == "clock" else s.reads
            kind = surfaces.get(s.surface, (reads, s.kind))[1]
            surfaces[s.surface] = (reads, "jump" if "jump" in (kind, s.kind) else "bend")
        got = collections.Counter(surfaces.values())
        want = collections.Counter((w.reads, w.effect) for w in case.switches)
        if got == want:
            continue
        expected, why = _SUITE_KNOWN.get(case.name, (None, ""))
        if got == collections.Counter(expected or {}):
            known += 1
            print(f"{case.name}: declared {dict(want)}, table {dict(got)}: known, {why}")
            continue
        differ += 1
        print(f"{case.name}: declared {dict(want)}, table {dict(got)}: NOT KNOWN")
        for s in table:
            print(f"    {s!r}{'' if s.in_rhs else '  (no rate law reads it)'}")
    print(f"{len(_cases.CASES)} cases: {known} differ as known, {differ} otherwise")
    return differ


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
    return files


def _run_child(path: Path, timeout: float) -> dict:
    cmd = [sys.executable, __file__, "--one", str(path)]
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
    seen: set[str] = set()
    if out.exists() and args.resume:
        seen = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    todo = [p for p in files if str(p) not in seen]
    print(f"{len(files)} files, {len(todo)} to run", file=sys.stderr)
    with open(out, "a") as fh, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_run_child, p, args.timeout): p for p in todo}
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", file=sys.stderr)


def summary(path: str, show: int) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    built = [r for r in rows if "n_switches" in r]
    print(
        f"files: {len(rows)}; tables built: {len(built)}; load refused: "
        f"{sum('load_error' in r for r in rows)}; table errors: "
        f"{sum('table_error' in r for r in rows)}; today's lists failed: "
        f"{sum('today_error' in r for r in rows)}; child errors: "
        f"{sum('error' in r for r in rows)}"
    )
    with_switches = [r for r in built if r["n_switches"]]
    total = collections.Counter()
    for key in ("by_reads", "by_kind", "by_where", "here_only_reasons", "classes"):
        c = collections.Counter()
        for r in built:
            c.update(r.get(key, {}))
        total[key] = sum(c.values())
        print(f"{key}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    print(
        f"models with switches: {len(with_switches)}; switches: "
        f"{sum(r['n_switches'] for r in built)}; surfaces: "
        f"{sum(r['n_surfaces'] for r in built)}; matched today's: "
        f"{sum(r['matched'] for r in built)}; clocks: {sum(r['n_clocks'] for r in built)} "
        f"({sum(r['n_clocks_made'] for r in built)} made by a reaction); switches reading a "
        f"delayed value: {sum(r['n_delayed'] for r in built)}"
    )
    print(
        f"today's entries: {sum(r['n_today'] for r in built)}; not in the table: "
        f"{sum(len(r['today_only']) for r in built)}; not read back: "
        f"{sum(len(r['today_unread']) for r in built)}"
    )
    slow = sorted(built, key=lambda r: -r.get("seconds_table", 0))[:5]
    print(
        "slowest tables: "
        + ", ".join(f"{Path(r['file']).name} {r['seconds_table']} s" for r in slow)
    )
    names = collections.Counter(n for r in built for n in r.get("unresolved", ()))
    if names:
        print(f"unresolved names: {dict(names.most_common(20))}")
    print("\n## Today's, not the table's")
    for r in built:
        for d in r["today_only"] + r["today_unread"]:
            print(json.dumps({"file": r["file"], **d})[:600])
    print("\n## The table's, not today's: unexplained")
    for r in built:
        for d in r["here_only"]:
            if d["why"] == "unexplained":
                print(json.dumps({"file": r["file"], **d})[:600])
    print(f"\n## The table's, not today's: up to {show} of each reason")
    shown = collections.Counter()
    for r in built:
        for d in r["here_only"]:
            if d["why"] != "unexplained" and shown[d["why"]] < show:
                shown[d["why"]] += 1
                print(json.dumps({"file": r["file"], **d})[:600])
    print("\n## D8 marks")
    for r in built:
        for m in r["marks"]:
            print(json.dumps({"file": r["file"], **m})[:600])
    print("\n## Errors")
    for r in rows:
        for k in ("error", "table_error", "today_error"):
            if k in r:
                print(json.dumps({"file": r["file"], k: r[k]})[:600])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--net", action="append", help="a directory of .net files (recursive)")
    ap.add_argument("--sbml", action="append", help="a directory of SBML .xml files (recursive)")
    ap.add_argument("--out", help="the JSON-lines file to append rows to")
    ap.add_argument("--resume", action="store_true", help="skip files --out already has")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per model")
    ap.add_argument("--summary", help="print the totals of a JSON-lines file")
    ap.add_argument("--show", type=int, default=5, help="examples of each reason --summary shows")
    ap.add_argument("--suite", action="store_true", help="check the suite's declared switches")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(check_one(Path(args.one))))
    elif args.summary:
        summary(args.summary, args.show)
    elif args.suite:
        sys.exit(1 if suite() else 0)
    elif args.out:
        sweep(args)
    else:
        ap.error("give --out with --net/--sbml, --summary, or --suite")


if __name__ == "__main__":
    main()
