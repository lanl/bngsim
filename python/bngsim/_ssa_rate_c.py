"""Compiled SSA propensities for models whose rates read functions (issue #2349).

The exact SSA recomputes a firing's affected propensities. For a Functional
rate law the interpreter first refreshes the observables and functions the rate
reads (a read plan), then reads the function's value from its parameter. This
module writes the same arithmetic as C, one ``case`` per reaction:

    double bngsim_ssa_propensity(int r, const double* x, const double* p)
    const unsigned char bngsim_ssa_propensity_serves[]

``serves[r]`` says which reactions have a case (a dilution term that only an
ODE run integrates has one that returns zero). Past ``_MAX_MASS_ACTION_NR``
reactions only the rates that read functions have one, and the engine computes
mass action itself, as it does without the kernel: a case for each of 60,000
mass-action reactions made 8 MB of C that compiled in 12 s, for no gain a
firing. A law the C does not cover (Michaelis-Menten) has a case only where it
reads a function, where the writer declines it.

``x`` is the SSA's stored state and ``p`` the engine's parameter snapshot: the
model's parameters, then each species' volume factor (``p[NP + i]``), which is
what the interpreter reads a stored value's amount by. Each case computes the
observables its rate reads, then its functions in the order the interpreter
evaluates them, then the rate in ``compute_rxn_rate``'s order of operations
(``src/model.cpp``). A function that reads no species and not the clock keeps
its value through the firings, so the case reads it from ``p``, as the
interpreter reads its parameter; the engine takes the snapshot after every
full refresh. The one place the C parts from the interpreter's arithmetic is a
power whose exponent is no constant (``bngsim_rpow``, below), which can differ
from it in the last bit.

The engine calls the kernel for the propensities a firing affects, in the
events-free loop of a small model and in the dependency-graph loop, after
holding it to the interpreter at two states (``src/ssa_simulator.cpp``).

What the C does not cover, it declines, and the interpreter runs the model:
table functions, cycles of functions, a function that reads the clock, a rate
whose reads are undecided, a Michaelis-Menten law in a rate it serves, live
compartment volumes, rate rules, any text the C printer has no C for, and rates
whose cases would do more work than the interpreter (:func:`kernel_cost`).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from bngsim._expr_c import NoCForm, to_c
from bngsim._expr_tree import ExpressionSyntaxError, parse

# This module's source, in the kernel's cache key: the key is the model's
# structure, so an edit here must move it (issue #2349).
try:
    SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:  # pragma: no cover - a .pyc-only install
    SOURCE_DIGEST = ""

# The symbols the engine looks up in the library (src/ssa_simulator.cpp).
RATE_SYMBOL = "bngsim_ssa_propensity"
SHAPE_SYMBOL = "bngsim_ssa_propensity_shape"
SERVES_SYMBOL = "bngsim_ssa_propensity_serves"


class Declined(Exception):
    """Why a model's rates stay interpreted."""


def _lit(x: float) -> str:
    """A double as C that reads back as the same double."""
    v = float(x)
    if v != v or v in (float("inf"), float("-inf")):
        raise Declined(f"a non-finite constant {v!r} in a rate")
    s = repr(v)
    return s if any(c in s for c in ".en") else s + ".0"


def _volume_ref(sp: dict, i: int, np_: int) -> str:
    """What the interpreter reads a species' volume factor as: the live field,
    which follows its compartment's parameter where one is named."""
    return f"p[{np_ + i}]" if sp["volume_param_idx0"] >= 0 else _lit(sp["volume_factor"])


# What the kernel's cases and the interpreter each do for a sweep over the
# rates, in units of one term of a sum (issue #2349): a case recomputes every
# observable and function its rate reads, where the interpreter refreshes each
# once and then reads its value for every rate. A function's node costs the
# interpreter (ExprTk) several times what it costs in C, and so does a rate.
_COMPILED_PER_RATE = 2
_INTERPRETED_PER_RATE = 6
_INTERPRETED_PER_NODE = 6
# Past this many terms the source takes seconds to compile (issue #2349).
_MAX_KERNEL_TERMS = 1_000_000
# Past this many reactions, mass action is left to the engine (issue #2349): one
# switch over every reaction compiles superlinearly, as the ODE RHS does past
# _codegen._DEFAULT_CHUNK_THRESHOLD, the same 2,000.
_MAX_MASS_ACTION_NR = 2000
_NODE = re.compile(r"[A-Za-z_]\w*|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+|[-+*/^<>=!&|]")


def kernel_cost(data: dict, plan: dict) -> tuple[int, int]:
    """The terms the kernel's cases take for one sweep over the rates that read
    functions, and the terms the interpreter takes for the same sweep: a
    measure of which is cheaper per firing. A case pays for each observable
    and function it reads; the interpreter pays for each once, and for each
    rate a few terms more."""
    observables = data["observables"]
    functions = data["functions"]
    groups = plan["groups"]
    width = [len(ob["entries"]) for ob in observables]
    size: dict[int, int] = {}

    def nodes(f: int) -> int:
        if f not in size:
            fn = functions[f]
            size[f] = max(1, len(_NODE.findall(fn.get("eval_expression") or fn["expression"])))
        return size[f]

    compiled = interpreted = 0
    read_obs: set[int] = set()
    read_fns: set[int] = set()
    for rx, rp in zip(data["reactions"], plan["reactions"], strict=True):
        if rx["ode_only"] or not rp["reads_functions"]:
            continue
        compiled += _COMPILED_PER_RATE
        interpreted += _INTERPRETED_PER_RATE
        for o in rp["observables"]:
            compiled += width[o]
            read_obs.add(o)
        for g in rp["groups"]:
            grp = groups[g]
            if not grp["reads_species"] and not grp["clock"]:
                continue  # read from p
            for f in grp["functions"]:
                compiled += nodes(f)
                read_fns.add(f)
    interpreted += sum(width[o] for o in read_obs)
    interpreted += _INTERPRETED_PER_NODE * sum(nodes(f) for f in read_fns)
    return compiled, interpreted


def emit(core: Any) -> str:
    """The C source of the per-reaction propensity kernel for ``core``'s model.

    Raises :class:`Declined` with the reason where the model's rates stay
    interpreted.
    """
    from bngsim._bngsim_core import ssa_propensity_plan

    data = core.codegen_data()
    plan = ssa_propensity_plan(core)
    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    reactions = data["reactions"]
    np_, ns, nr = len(params), len(species), len(reactions)
    if data["table_functions"]:
        raise Declined("a table function")
    groups = plan["groups"]
    rplans = plan["reactions"]
    if len(rplans) != nr:
        raise Declined("the plan does not cover every reaction")
    # Many rates over one wide observable (a total over a network's species):
    # each case would sum it again, where the interpreter sums it once a firing.
    compiled, interpreted = kernel_cost(data, plan)
    if compiled > interpreted:
        raise Declined(
            f"the cases would recompute {compiled} terms a sweep, the interpreter {interpreted}"
        )
    if compiled > _MAX_KERNEL_TERMS:
        raise Declined(f"a kernel of {compiled} terms")

    def constant(g: int) -> bool:
        return not groups[g]["reads_species"] and not groups[g]["clock"]

    # Each name a body reads, as C. Later maps win, as the engine resolves a
    # name: parameter < species < observable < function.
    refs: dict[str, str] = {}
    for k, prm in enumerate(params):
        refs[prm["name"]] = f"p[{k}]"
    for i, sp in enumerate(species):
        refs[sp["name"]] = f"x[{i}]"
    for o, ob in enumerate(observables):
        refs[ob["name"]] = f"o{o}"
    group_of: dict[int, int] = {}
    for g, grp in enumerate(groups):
        for f, k in zip(grp["functions"], grp["params"], strict=True):
            group_of[f] = g
            refs[functions[f]["name"]] = f"p[{k}]" if constant(g) else f"f{f}"
    scalars = frozenset(refs)
    writer_of = {k: f for f, k in enumerate(plan["function_param"]) if k >= 0 and f in group_of}

    body_c: dict[int, str] = {}

    def function_c(f: int) -> str:
        if f not in body_c:
            fn = functions[f]
            text = fn.get("eval_expression") or fn["expression"]
            try:
                body_c[f] = to_c(
                    parse(text, symbols=scalars), refs, time_ref=None, runtime_power="bngsim_rpow"
                )
            except (ExpressionSyntaxError, NoCForm) as e:
                raise Declined(f"no C for the function {fn['name']!r}: {e}") from None
        return body_c[f]

    def observable_c(o: int) -> str:
        terms = []
        for i, factor in observables[o]["entries"]:
            if not 0 <= i < ns:  # observable_total skips an entry out of range
                continue
            v = f"x[{i}]"
            if species[i]["amount_valued"]:
                v = f"({v} * {_volume_ref(species[i], i, np_)})"
            terms.append(f" + {_lit(factor)} * {v}")
        return "0.0" + "".join(terms)

    for rx in reactions:
        if rx["is_rate_rule_ode"]:
            raise Declined("a rate rule")
        if (rx["ssa_live_volume_idx0"] >= 0 and rx["ssa_live_volume_exp"] != 0.0) or any(
            t["exp"] != 0.0 for t in rx["ssa_live_volume_terms"]
        ):
            raise Declined("a live compartment volume")
    cases: list[str] = []
    serves = [0] * nr
    reads_functions = False
    mass_action = nr <= _MAX_MASS_ACTION_NR
    for r, (rx, rp) in enumerate(zip(reactions, rplans, strict=True)):
        if rx["ode_only"]:  # never fired: a dilution an ODE run integrates
            serves[r] = 1
            cases.append(f"    case {r}: return 0.0;")
            continue
        covered = rx["type"] in ("elementary", "functional")
        if rp["reads_functions"]:
            if not covered:
                raise Declined(f"a {rx['type']} rate law")
            if rp["full"] or not rp["decided"]:
                raise Declined(f"what reaction {r}'s rate reads is undecided")
            reads_functions = True
        elif not (mass_action and covered):
            continue  # the engine computes it
        serves[r] = 1
        k = rp["rate_param_idx0"]
        if not 0 <= k < np_:
            raise Declined(f"reaction {r} has no rate parameter")
        lines = [f"    case {r}: {{"]
        if rp["reads_functions"]:
            for o in rp["observables"]:
                lines.append(f"        const double o{o} = {observable_c(o)};")
            for g in rp["groups"]:  # ascending: the order the engine evaluates them
                if constant(g):
                    continue
                if groups[g]["clock"]:
                    raise Declined("a rate reads the clock")
                if len(groups[g]["functions"]) != 1:
                    raise Declined("a cycle of functions")
                f = groups[g]["functions"][0]
                if functions[f]["deferred"]:
                    raise Declined(f"the deferred function {functions[f]['name']!r}")
                lines.append(f"        const double f{f} = {function_c(f)};")
        # compute_rxn_rate, Elementary/Functional, discrete: the rate
        # parameter's value, as the engine holds it (a function's, where one
        # writes it), times the statistical factor ...
        writer = writer_of.get(k)
        rate = f"f{writer}" if writer is not None and not constant(group_of[writer]) else f"p[{k}]"
        lines.append(f"        double rate = {rate} * {_lit(rx['stat_factor'])};")
        # ... times the species factor (compute_species_factor_ssa) ...
        if rx["apply_species_factor"]:
            terms = []
            for si, count in rp["multiplicities"]:
                vf = _volume_ref(species[si], si, np_)
                for m in range(count):
                    t = f"x[{si}]" if m == 0 else f"(x[{si}] - {m}.0 / {vf})"
                    if species[si]["amount_valued"]:
                        t = f"({t} * {vf})"
                    terms.append(t)
            sf = " * ".join(["1.0", *terms])
            lines.append(f"        rate *= ({sf});")
        # ... times the propensity volume ...
        vol_k = rx.get("ssa_volume_param_idx0", -1)
        vol = f"p[{vol_k}]" if 0 <= vol_k < np_ else _lit(rx["ssa_volume_factor"])
        lines.append(f"        rate *= {vol};")
        # ... and the falling factorial of a law that reads a species m times.
        for si, m in rx.get("ssa_falling_factorial", []):
            vf = _volume_ref(species[si], si, np_)
            lines.append(f"        {{ const double c = x[{si}]; if (c != 0.0) {{")
            for j in range(1, m):
                lines.append(f"            if (rate != 0.0) rate *= (c - {j}.0 / {vf}) / c;")
            lines.append("        } }")
        lines.append("        return rate;")
        lines.append("    }")
        cases.append("\n".join(lines))

    if not reads_functions:
        raise Declined("no rate reads a function")
    return "\n".join(
        [
            "/* Auto-generated by bngsim._ssa_rate_c - DO NOT EDIT (issue #2349) */",
            "#include <math.h>",
            "#if defined(_WIN32)",
            "#define BNGSIM_EXPORT __declspec(dllexport)",
            "#else",
            "#define BNGSIM_EXPORT",
            "#endif",
            *_prelude(),
            # One more than nr, so a model of no reactions is still an array.
            f"BNGSIM_EXPORT const unsigned char {SERVES_SYMBOL}[{nr + 1}] = {{"
            + ",".join(map(str, [*serves, 0]))
            + "};",
            f"BNGSIM_EXPORT int {SHAPE_SYMBOL}(int which) {{",
            f"    return which == 0 ? {np_} : which == 1 ? {ns} : {nr};",
            "}",
            f"BNGSIM_EXPORT double {RATE_SYMBOL}(int r, const double* x, const double* p) {{",
            "    switch (r) {",
            *cases,
            "    default: return 0.0;",
            "    }",
            "}",
            "",
        ]
    )


def _prelude() -> tuple[str, ...]:
    """The helpers the C printer's output may call (bngsim_max, bngsim_ipow, ...)
    and the math constants it may name, as every generated source has them."""
    from bngsim import _codegen

    return (*_codegen._MATH_CONSTANT_DEFINES, *_codegen._CODEGEN_PRELUDE_LINES, *_RPOW_LINES)


# A power whose exponent is no constant, a Hill coefficient in a parameter say:
# a whole exponent of at most 60 either way by ExprTk's multiplications, as
# x^n is computed with that n written in (bngsim_ipow), and any other by pow.
# The interpreter raises it with std::pow, which macOS's libm rounds apart from
# x*x at 0.13% of x: a seeded trajectory may part from the interpreted one in
# its last bits, and the run is no less exact. pow was a third of the
# repressilator's firing (issue #2349).
_RPOW_LINES = (
    "static double bngsim_rpow(double x, double e) {",
    "    if (e >= -60.0 && e <= 60.0 && e == (double)(int)e) {",
    "        const int n = (int)e;",
    "        if (n == 0) return 1.0;",
    "        return n > 0 ? bngsim_ipow(x, n) : 1.0 / bngsim_ipow(x, -n);",
    "    }",
    "    return pow(x, e);",
    "}",
)
