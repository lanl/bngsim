"""bngsim.convert._net_writer — serialize an in-memory model to BioNetGen ``.net``.

The reverse of :mod:`bngsim._net_reader`: take a loaded :class:`bngsim.Model`
(typically produced by ``Model.from_sbml``) and emit the text ``.net`` network
format that ``Model.from_net`` reads back. Drives off
``model._core.codegen_data()`` (the authoritative in-memory schema — see
``bngsim/src/_bngsim_core.cpp``) plus ``model.get_state()`` (species initial
values, which ``codegen_data`` omits).

Scope is the **network channel** only — species, reactions, parameters,
observables, functions. The plain ``.net`` text format is strictly less
expressive than the in-memory ``NetworkModel`` (no compartment-volume table, no
per-species ``volume_factor``/``amount_valued``, no events). Constructs that
cannot be represented faithfully are surfaced via :func:`capability_report` and
raise :class:`bngsim.ConversionError` (or warn under ``strict=False``); ``<event>``
elements are dropped with a :class:`bngsim.ConversionWarning` because they belong
to the simulation-protocol channel (a SED-ML sidecar), not the network. A species
an assignment rule sets is written so that bngsim reads it back exactly and
BioNetGen's ``run_network`` does not: that is warned, never refused (issue #1274).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Container, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bngsim._exceptions import ConversionError, ConversionWarning
from bngsim._expr_tree import ExpressionSyntaxError, parse
from bngsim.convert import _frozen
from bngsim.convert._sbml_writer import _LOG_TOKEN
from bngsim.convert._undefined import inline_undefined

if TYPE_CHECKING:
    from bngsim._model import Model

# Names we synthesize must not collide with model symbols. The .net builder
# auto-creates a shadow parameter per function, so every synthesized helper is
# both a function and a parameter on reload — the L1 check filters this prefix
# out of its counts (the helpers are encoding overhead, not model structure).
SYNTHETIC_PREFIX = "__s2n_"
_WRAPPER_PREFIX = f"{SYNTHETIC_PREFIX}rxn"
# Per-species signed-flux helper functions (``__flux{n}_{k}``) synthesized by
# _expand_functional_reactions. Format-neutral (both the .net and cBNGL writers
# emit them), so *not* under SYNTHETIC_PREFIX; carried as its own prefix so the
# structural checks filter their shadow parameters and fold the fragments back to
# their source reaction ``n``. Every helper name matches ``FLUX_HELPER_PREFIX + f"{n}_{k}"``.
FLUX_HELPER_PREFIX = "__flux"


def _fmt(x: float) -> str:
    """Render a float so ``float()`` round-trips it exactly (net_reader parses
    every value field with ``float()``)."""
    return repr(float(x))


# ─── Capability analysis ──────────────────────────────────────────────────


def _rateof_refs(data: dict[str, Any]) -> list[str]:
    """Return sorted ``rate_of_*`` symbols a function references but nothing defines.

    A ``rateOf`` csymbol (SBML ``<csymbol ...rateOf>``) is wired to a reaction's
    derivative at run time; the SBML loader names it ``rate_of__<species>`` and it
    is **not** a species/parameter/observable/function — so neither the flat
    ``.net`` text nor cBNGL can carry it. ExprTk fails to compile the reloaded
    function (``Undefined symbol: 'rate_of__x8'``). Detect it up front so both
    capability reports can refuse fail-loud instead of crashing on reload.
    """
    funcs = data.get("functions", [])
    defined = {f["name"] for f in funcs}
    refs: set[str] = set()
    for f in funcs:
        for tok in re.findall(r"\brate_of_\w+", f.get("expression", "")):
            if tok not in defined:
                refs.add(tok)
    return sorted(refs)


def _psvs_needs_per_species_divide(rxn: dict[str, Any], species: list[dict[str, Any]]) -> bool:
    """True iff a ``per_species_volume_scaling`` reaction really needs one divisor
    PER SPECIES — which is what plain ``.net`` cannot store.

    The flag alone stopped being that question at #192. It used to be set only when
    a reaction's species spanned compartments of *differing* size; the equal-size
    case took a single representative divide baked into the rate
    (``_vd_<rid>_unified``), which this writer carried without noticing. #192 routes
    the equal-size case here too — correctly, because a live model can have one of
    those sizes written and pull the volumes apart. **A ``.net`` cannot**: its
    volumes are frozen at export, so one shared divisor stays shared, and
    :func:`_expand_functional_reactions` folds it into the per-species rate exactly.
    Refusing those was a regression against the pre-#192 writer on 77 rr_parity
    models, and this note's own wording — "with differing volumes" — already
    described the narrower thing.

    So this relaxes for exactly the shape #192 creates and nothing else. Kept
    lossy, as before:

    * a **rate-rule ODE** emission (``is_rate_rule_ode``, ``asf=True``, no
      reactants). It wears the same flag for an unrelated reason, and measuring
      rather than assuming is what caught it: relaxing for these admitted five
      corpus models, of which ``BIOMD0000000006`` reloads to a trajectory **31%**
      off while ``rhs_faithful`` still reports True — the pointwise probe is blind
      to it, exactly as in GH #18. They were refused before #192 and stay refused.
    * **differing** divisors — the case this note was always about.
    * a **live** (time-varying) volume, since equal at export does not stay equal.
      That earns its own note above; this is the belt to its braces.
    * a shared non-unit divisor on a reaction the expansion will not touch, where
      the ordinary path would drop the divide. (A shared divisor of exactly 1.0
      needs no divide at all and is safe either way.)
    """
    if not rxn.get("per_species_volume_scaling", False):
        return False
    if rxn.get("is_rate_rule_ode", False) or bool(rxn.get("apply_species_factor", False)):
        return True
    touched = set(rxn.get("reactants", ())) | set(rxn.get("products", ()))
    if not touched:
        return False
    if any(int(species[i].get("ode_live_volume_idx0", -1)) >= 0 for i in touched):
        return True
    divisors = {float(species[i].get("volume_factor", 1.0)) for i in touched}
    if len(divisors) > 1:
        return True
    return next(iter(divisors)) != 1.0 and not _flux_expandable(rxn)


def capability_report(
    model: Model, *, read_by_actions: Iterable[str] = ()
) -> dict[str, list[str]]:
    """Inspect a model for constructs the plain ``.net`` text format cannot carry.

    Returns ``{"dropped": [...], "lossy": [...], "bngsim_only": [...]}`` of
    plain-English notes. ``dropped`` is non-fatal (the network is still emitted);
    ``lossy`` is fatal under ``strict=True``; ``bngsim_only`` is what bngsim's own
    reader reproduces and BioNetGen's ``run_network`` does not, which is warned and
    never fatal (the file is exact for bngsim). Pure; performs no I/O and emits no
    warnings.
    """
    core = model._core
    data, undefined, undefined_in_parameters = inline_undefined(core.codegen_data(), core)
    species = data["species"]
    reactions = data["reactions"]

    dropped: list[str] = []
    lossy: list[str] = []

    def _eg(names: list[str]) -> str:
        head = ", ".join(repr(n) for n in names[:3])
        return head + (", …" if len(names) > 3 else "")

    n_events = int(getattr(core, "n_events", 0) or 0)
    if n_events:
        dropped.append(
            f"{n_events} event(s) — events define simulation protocol, not the "
            "network channel; bngsim.convert.sbml_to_bngl carries the ones that fire "
            "at fixed times, as BNGL actions"
        )

    # Aggregate per category so a 200-species model yields one readable note, not 200.
    amt_vol = [
        s["name"]
        for s in species
        if s.get("amount_valued", False) and float(s.get("volume_factor", 1.0)) != 1.0
    ]
    if amt_vol:
        lossy.append(
            f"{len(amt_vol)} amount-valued species in a compartment whose volume is "
            f"not 1 (e.g. {_eg(amt_vol)}) — plain .net cannot store a per-species "
            "volume factor; the reloaded network would mis-scale these amounts"
        )

    # A parameter whose expression reads an SBML piecewise with no otherwise
    # where none of its pieces holds (issue #2114): undefined, which a .net can
    # write only inside a function (see bngsim.convert._undefined).
    if undefined_in_parameters:
        lossy.append(
            f"{len(undefined_in_parameters)} parameter(s) (e.g. "
            f"{_eg(undefined_in_parameters)}) read an SBML piecewise with no otherwise, "
            "undefined where none of its pieces holds; BNG2.pl evaluates a parameter as a "
            "number and has no NaN, so the value would be written as 0"
        )

    live_vol = [s["name"] for s in species if int(s.get("ode_live_volume_idx0", -1)) >= 0]
    if live_vol:
        lossy.append(
            f"{len(live_vol)} species use a live (time-varying) compartment volume "
            f"(e.g. {_eg(live_vol)}) — not representable without a volume table"
        )

    n_mm = sum(1 for r in reactions if r.get("type") == "mm")
    if n_mm:
        lossy.append(
            f"{n_mm} reaction(s) use a Michaelis–Menten rate-law type, which the .net "
            "text format does not carry"
        )

    n_xcomp = sum(1 for r in reactions if _psvs_needs_per_species_divide(r, species))
    if n_xcomp:
        lossy.append(
            f"{n_xcomp} cross-compartment reaction(s) with differing volumes need "
            "per-species volume scaling — not representable in plain .net"
        )

    # Species whose *reported* value is corrected at run time for a live or
    # assignment-rule compartment volume (the SBML loader records these in its
    # _varvol_* maps; see _model.py). The correction is a Python-side report
    # transform Simulator.run applies — it is not stored in the model graph, so a
    # reloaded .net silently loses it and mis-scales those species. High-precision
    # signal: every model carrying such a map diverges numerically when round-
    # tripped through plain .net.
    n_varvol = (
        len(getattr(model, "_varvol_conc_map", {}) or {})
        + len(getattr(model, "_varvol_amount_map", {}) or {})
        + len(getattr(model, "_varvol_ar_conc_map", {}) or {})
        + len(getattr(model, "_varvol_event_resize_map", {}) or {})
    )
    if n_varvol:
        lossy.append(
            f"{n_varvol} species report a concentration corrected for a live or "
            "assignment-rule compartment volume — this run-time report transform "
            "is not stored in the .net graph; the reloaded network would mis-scale "
            "these species"
        )

    rateof = _rateof_refs(data)
    if rateof:
        lossy.append(
            f"{len(rateof)} function(s) reference a rateOf csymbol (e.g. "
            f"{_eg(rateof)}) — a reaction-derivative wired at run time, not a "
            "species/parameter the flat .net can carry; the reloaded function "
            "would fail to compile (undefined symbol)"
        )

    unjoined = [
        f"{where}: {why}"
        for where, expr in _expressions_written(data)
        if (why := _one_token(expr)[1]) is not None
    ]
    if unjoined:
        lossy.append(
            f"{len(unjoined)} expression(s) cannot be written as one .net field (e.g. "
            f"{'; '.join(unjoined[:3])}{'; …' if len(unjoined) > 3 else ''}) — joined, "
            "two words would be one name, and spaced, run_network refuses the "
            "parameters block or runs the function as its first word"
        )

    # A species an assignment rule sets is written `$`-fixed, beside the
    # observable or function that holds its rule under the species' own name.
    # bngsim's reader takes the pair as the rule (_ar_report_map_from_net, #515);
    # run_network holds the species at its initial value for the whole run. Its
    # rate laws read the name, which is the observable or the function, so they
    # read the rule and only the species' own column can be wrong there (#1274:
    # BIOMD0000000144's $Wee1Pc ends at 0.8001 in run_network, 0.7803 in bngsim,
    # and every other species agrees to 5e-8). The reader's own rule, read off
    # the model being written, names exactly those species.
    from bngsim._model import _ar_report_map_from_net

    bngsim_only: list[str] = []
    rule_species = sorted(_ar_report_map_from_net(core, data))
    if rule_species:
        bngsim_only.append(
            f"{len(rule_species)} species set by an assignment rule (e.g. "
            f"{_eg(rule_species)}) are written $-fixed beside the observable or function "
            "of the same name: bngsim reads the pair as the rule, but BioNetGen's "
            "run_network holds each at its initial value for the whole run. Its rate "
            "laws read the rule through that observable or function, so only those "
            "species' own columns can be wrong there"
        )

    # Issue #1792: a parameter folded at load is left out where nothing in the
    # network reads it, and marked for bngsim's reader where something does.
    left_out, marked = _folded_parameters(model, read_by_actions)
    gone, kept = _frozen.notes(left_out, marked, model)
    dropped += gone
    bngsim_only += kept

    return {"dropped": dropped, "lossy": lossy, "bngsim_only": bngsim_only}


def _folded_parameters(
    model: Model, read_by_actions: Iterable[str] = ()
) -> tuple[list[str], list[str]]:
    """The frozen parameters and refused compartment sizes (issue #1992)
    :func:`write_net` leaves out, and the ones it
    marks, read off the text it writes (:mod:`bngsim.convert._frozen`).
    *read_by_actions* names what actions run on the network read, which
    stays."""
    if not _frozen.has_folded(model):
        return [], []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the writer's own, said when it writes
            text = "\n".join(_net_lines(model, None, "model"))
    except Exception:  # whatever stops the writer stops it at the write, in its words
        return [], []
    return _frozen.fold(model, text, read_by_actions)[1:]


def _apply_capability_policy(
    report: dict[str, list[str]], *, strict: bool, model_name: str
) -> None:
    """Warn on dropped constructs; raise (strict) or warn (lenient) on lossy ones;
    warn, whatever ``strict`` is, on what only bngsim's reader reproduces of a
    file that is written (not before a refusal, where no file is)."""
    for note in report["dropped"]:
        warnings.warn(f"{model_name}: dropping {note}", ConversionWarning, stacklevel=3)
    if report["lossy"]:
        joined = "; ".join(report["lossy"])
        if strict:
            raise ConversionError(
                f"{model_name}: cannot convert faithfully to .net — {joined}. "
                "Pass strict=False (--allow-lossy) to emit a best-effort network anyway."
            )
        for note in report["lossy"]:
            warnings.warn(
                f"{model_name}: lossy conversion — {note}", ConversionWarning, stacklevel=3
            )
    for note in report.get("bngsim_only", []):
        warnings.warn(
            f"{model_name}: a network only bngsim reads as written — {note}",
            ConversionWarning,
            stacklevel=3,
        )


# ─── Expressions as one token ─────────────────────────────────────────────
#
# BioNetGen's run_network reads a .net line as whitespace-separated fields, so
# an expression must be one of them (issue #1249). A spaced parameter
# expression it refuses ("parameters list not read because of errors"); a
# spaced function it reads up to the first space and runs that, with no
# message. Whitespace between operators carries no meaning in either reader and
# is removed. Between two words or numbers it does: joined, `a and b` is a name
# (#498). ExprTk's `and` and `or` are written `&&` and `||`, which bngsim and
# run_network both read with that meaning and C's precedence, as ExprTk gives
# `and` and `or`; any other operator spelled as a word there (`xor`, `nand`,
# `nor`) has no such spelling, and capability_report names the expression as
# lossy, so strict refuses it as it does any other construct the .net cannot carry.

# One token of an ExprTk expression: whitespace, a name, a number (with an
# exponent), a two-character operator, or any one other character.
_EXPR_TOKEN = re.compile(
    r"\s+|[A-Za-z_][A-Za-z0-9_]*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|&&|\|\||[<>!=]=|."
)
_WORD_OPERATORS = {"and": "&&", "or": "||"}


def _is_word(token: str) -> bool:
    return bool(token) and (token[0].isalnum() or token[0] in "_.")


def _one_token(expr: str) -> tuple[str, str | None]:
    """*expr* written as one whitespace-free token, and None; or *expr* as it
    is and why it cannot be."""
    out: list[str] = []
    spaced = False
    for token in _EXPR_TOKEN.findall(expr):
        if token.isspace():
            spaced = True
            continue
        token = _WORD_OPERATORS.get(token, token)
        if spaced and out and _is_word(out[-1]) and _is_word(token):
            return expr, f"`{out[-1]} {token}` is two words a space separates"
        out.append(token)
        spaced = False
    return "".join(out), None


def _expressions_written(data: dict[str, Any]) -> list[tuple[str, str]]:
    """``(where, expression)`` for each of the model's own expressions write_net
    writes: a non-constant parameter's, and each function's. A parameter that
    holds a function's value is not written (see write_net)."""
    func_names = {f["name"] for f in data["functions"]}
    return [
        (f"parameter {p['name']}", p["expression"])
        for p in data["parameters"]
        if not p.get("is_const", True) and p.get("expression") and p["name"] not in func_names
    ] + [(f"function {f['name']}()", f["expression"]) for f in data["functions"]]


#: One token of an expression for :func:`_bracket_for_bng2`: also a quoted file
#: name, and a name with a point in it.
_GROUPED_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|[A-Za-z_][A-Za-z0-9_.]*|" + _EXPR_TOKEN.pattern)
_OPENING = frozenset("([{")
_CLOSING = frozenset(")]}")
_OPERATOR_WORDS = frozenset({"and", "or", "not", "xor", "nand", "nor", "xnor"})
#: What ends the right-hand side of an ``||``.
_ENDS_AN_OR = _CLOSING | {"", "||", "or", "|", "xor", "nor", "xnor", "?", ":", ",", ";"}


def _bracket_for_bng2(expr: str, symbols: Container[str]) -> str:
    """*expr* with brackets where BNG2.pl groups an expression otherwise than the
    engine: ``-(2^k)`` for ``-2^k``, which is ``(-2)^k`` to BNG2.pl; ``a^(b^c)``
    for ``a^b^c``, which is ``(a^b)^c``; and ``a||(b&&c)`` for ``a||b&&c``, which
    is ``(a||b)&&c``. ``Model.from_net`` refuses the bare ``-2^k``: BNG2.pl 2.9.3
    writes ``(-2)^k`` so.

    The brackets change nothing for the engine. Where its reading of the two texts
    (:func:`bngsim._expr_tree.parse`, with the model's *symbols*) is not one tree,
    *expr* is returned as it is."""
    tokens = _GROUPED_TOKEN.findall(expr)
    at = [i for i, token in enumerate(tokens) if not token.isspace()]

    def text(k: int) -> str:
        return tokens[at[k]] if 0 <= k < len(at) else ""

    def past_brackets(k: int) -> int:
        depth = 0
        while k < len(at):
            depth += (text(k) in _OPENING) - (text(k) in _CLOSING)
            k += 1
            if depth == 0:
                break
        return k

    def past_operand(k: int) -> int:
        while text(k) in ("+", "-"):
            k += 1
        word = text(k)
        if not _is_word(word):
            return past_brackets(k) if word in _OPENING else k
        # A number or a model's symbol before a bracket is multiplied by it.
        called = text(k + 1) == "(" and not word[0].isdigit() and word not in symbols
        return past_brackets(k + 1) if called else k + 1

    before = [""] * len(tokens)
    after = [""] * len(tokens)

    def bracket(first: int, end: int) -> None:
        before[at[first]] += "("
        after[at[end - 1]] += ")"

    signs = False  # whether a run of signs that ends here has a minus or is an exponent's
    for k in range(len(at)):
        token, left = text(k), text(k - 1)
        if token in ("||", "or"):
            end, both = k + 1, False
            while text(end) not in _ENDS_AN_OR:
                both |= text(end) in ("&&", "and")
                end = past_brackets(end) if text(end) in _OPENING else end + 1
            if both:
                bracket(k + 1, end)
        operand = left in _CLOSING or (_is_word(left) and left not in _OPERATOR_WORDS)
        sign = token in ("+", "-") and not operand
        signs = sign and (signs or token == "-" or left == "^")
        # A run of signs is bracketed after its last one.
        if text(k + 1) in ("+", "-") or not (token == "^" or signs):
            continue
        end = past_operand(k + 1)
        if text(end) != "^":
            continue
        while text(end) == "^":
            end = past_operand(end + 1)
        bracket(k + 1, end)
    if not any(before):
        return expr
    out = "".join(b + t + a for b, t, a in zip(before, tokens, after, strict=True))
    try:
        same = parse(expr, symbols=symbols) == parse(out, symbols=symbols)
    except ExpressionSyntaxError:
        return expr
    return out if same else expr


def _symbols(data: dict[str, Any]) -> frozenset[str]:
    """The names an expression of the model can read as a number."""
    kinds = ("parameters", "species", "observables", "functions")
    return frozenset(entry["name"] for kind in kinds for entry in data[kind])


def _written(expr: str, symbols: Container[str]) -> str:
    """*expr* as the .net writes it: one token, or, where it cannot be, as it is.
    capability_report names the second as lossy, so strict has refused it.

    Either way its natural logarithm is spelled ``ln`` (issue #1273): run_network
    has no ``log`` and refuses the file, and ``ln`` is the name BNGL and
    run_network give it. bngsim's reader computes the same value from it, to the
    bit; its ``ln`` is bngsim's own adapter, which also reports a logarithm of a
    value that is not positive, where ExprTk's ``log`` says nothing.
    ``_LOG_TOKEN`` is the cBNGL and SBML writers' own: not ``log10`` or ``log2``,
    which run_network has, nor a name that holds ``log``. What BNG2.pl would
    group otherwise has its brackets (see :func:`_bracket_for_bng2`)."""
    return _LOG_TOKEN.sub("ln(", _bracket_for_bng2(_one_token(expr)[0], symbols))


# ─── Rate-token construction ──────────────────────────────────────────────


def _rate_token(
    rxn: dict[str, Any],
    idx: int | str,
    species_names: list[str],
    func_names: set[str],
    wrappers: list[tuple[str, str]],
) -> str:
    """Return the ``.net`` rate token for one reaction, appending any synthesized
    wrapper function to ``wrappers``.

    The text ``.net`` reader always applies the reactant species factor to a
    functional reaction (there is no ``apply_species_factor=False`` knob), and
    ignores per-reaction ``stat_factor``. We reproduce the model's exact
    propensity by emitting a tiny wrapper function when either of those needs
    compensating — otherwise we hand back a bare parameter/function name.
    """
    typ = rxn["type"]
    fname = rxn["function_name"]
    sf = float(rxn["stat_factor"])
    asf = bool(rxn["apply_species_factor"])
    reactants = list(rxn["reactants"])

    if typ == "elementary":
        if sf == 1.0:
            return fname  # truly Elementary: net_reader applies the species factor
        # Bake the statistical factor; net_reader still multiplies reactant amounts.
        wname = f"{_WRAPPER_PREFIX}{idx}"
        wrappers.append((wname, f"({_fmt(sf)} * {fname})"))
        return wname

    # Functional (Functions win name lookups over params/species, so referencing
    # ``fname`` is unambiguous even when a placeholder parameter shares the name).
    expr = fname
    needs_wrapper = False

    if not asf and reactants:
        # Divide the reactant amounts back out so net_reader's re-multiplication
        # cancels, leaving the complete propensity ``fname``.
        guard_names = [species_names[i] for i in reactants]
        collide = [g for g in guard_names if g in func_names]
        if collide:
            loc = idx + 1 if isinstance(idx, int) else idx
            raise ConversionError(
                f"reaction #{loc}: reactant species name(s) {collide} also name "
                "a function, so the .net reactant-factor cancellation would be "
                "ambiguous; rename the species or function in the source model"
            )
        guard = " * ".join(guard_names)
        expr = f"if(({guard}) > 1e-300, ({fname}) / ({guard}), 0)"
        needs_wrapper = True

    if sf != 1.0:
        expr = f"({_fmt(sf)} * ({expr}))"
        needs_wrapper = True

    if not needs_wrapper:
        return fname

    wname = f"{_WRAPPER_PREFIX}{idx}"
    wrappers.append((wname, expr))
    return wname


# ─── Per-species signed-flux expansion ────────────────────────────────────


def _flux_expandable(rxn: dict[str, Any]) -> bool:
    """True iff a reaction is a *functional, no-applied-species-factor* law whose
    stored function value *is* the whole propensity ``P`` (a unit statistical
    factor, and either no applied reactant factor or no reactants at all).

    These cannot be carried by the ordinary ``reactants -> products`` emission:
    the ``.net`` reader re-multiplies a functional rate by the reactant amounts,
    so :func:`_rate_token` divides them back out with ``if(r>1e-300, P/r, 0)`` —
    which silently **zeroes** the propensity whenever a reactant is momentarily
    zero. That is wrong for any ``P`` not proportional to the reactants (a
    constant influx, a saturable/Hill law, a reversible flux): the source RHS is
    nonzero there. Such reactions are instead emitted as per-species signed-flux
    reactions (:func:`_expand_functional_reactions`). Elementary / ``asf=True``
    laws are genuine mass-action (rate ∝ reactant amounts) and keep the ordinary
    path, where the re-multiplication is exactly what's wanted.
    """
    return (
        rxn["type"] == "functional"
        and float(rxn["stat_factor"]) == 1.0
        and ((not bool(rxn["apply_species_factor"])) or not rxn["reactants"])
    )


def _expand_functional_reactions(
    reactions: list[dict[str, Any]],
    species: list[dict[str, Any]],
    *,
    expand_psvs: bool = True,
    only_indices: set[int] | None = None,
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, str]]]:
    """Rewrite ``asf=False`` functional reactions as per-species signed-flux
    reactions, so the flat ``.net`` round-trip reproduces the source ODE exactly.

    For such a reaction the source contributes ``d[cᵢ]/dt += sᵢ·P/Vᵢ`` to each
    affected species — ``P`` the stored function value (the *whole* propensity),
    ``sᵢ`` species *i*'s net stoichiometry, ``Vᵢ`` its compartment volume when the
    reaction is per-species-volume-scaled (transport), else 1 (a within-
    compartment law already folds volume into ``P``). We emit one **pure-flux**
    reaction per affected species, ``0 -> Molᵢ()`` with rate function ``(sᵢ/Vᵢ)·P``.

    The zero-reactant form is the crux: it carries the whole flux faithfully for
    any ``P`` and any reactant value (the ``.net`` reader multiplies a zero-
    reactant functional rate by an empty product = 1), where the old reactant-
    guard zeroed reactant-independent / saturable / reversible laws at a zero
    reactant.

    ``expand_psvs`` controls per-species-volume-scaled (cross-compartment
    transport) reactions: cBNGL expands them (``True``); the flat ``.net`` writer
    refuses them at the capability gate, so it passes ``False`` to leave them on
    the ordinary path. ``only_indices``, when given, restricts the rewrite to that
    set of reaction indices; ``None`` (both the flat ``.net`` and cBNGL writers)
    rewrites *every* expandable reaction — the reactant-division guard is unsafe
    for any reactant that reaches zero or goes negative (GH #18), a whole-trajectory
    property no writer-time probe can decide, so it is never used. Returns
    ``(labeled_reactions, helper_functions)``; a reaction kept on the ordinary path
    passes through as ``(str(index), rxn)``.
    """
    out: list[tuple[str, dict[str, Any]]] = []
    helpers: list[tuple[str, str]] = []

    def _vol(i: int) -> float:
        return float(species[i].get("volume_factor", 1.0))

    for n, r in enumerate(reactions):
        psvs = bool(r.get("per_species_volume_scaling", False))
        # (#192) `expand_psvs=False` (the flat .net writer) declines only the
        # reactions the capability gate actually refuses — those needing a divisor
        # PER SPECIES. A cross-compartment reaction whose species share ONE static
        # volume reaches this flag now too, and its single divisor is folded into
        # the per-species rate below exactly as `_vd_<rid>_unified` used to fold it
        # at load. Declining those would drop the divide on the ordinary path.
        _psvs_declined = psvs and not expand_psvs and _psvs_needs_per_species_divide(r, species)
        if (
            not _flux_expandable(r)
            or _psvs_declined
            or (only_indices is not None and not psvs and n not in only_indices)
        ):
            out.append((str(n), r))
            continue

        base = r["function_name"]  # asf=False functional ⇒ this value IS P
        net: dict[int, int] = {}
        for i in r["reactants"]:
            net[i] = net.get(i, 0) - 1
        for i in r["products"]:
            net[i] = net.get(i, 0) + 1

        for k, (i, s_i) in enumerate(net.items()):
            if s_i == 0:  # a catalyst nets to zero — no ODE contribution
                continue
            factor = (s_i / _vol(i)) if psvs else float(s_i)
            fname = f"{FLUX_HELPER_PREFIX}{n}_{k}"
            helpers.append((fname, f"{_fmt(factor)} * ({base})"))
            out.append(
                (
                    f"{n}_{k}",
                    {
                        "type": "functional",
                        "function_name": fname,
                        "stat_factor": 1.0,
                        "apply_species_factor": False,
                        "per_species_volume_scaling": False,
                        "reactants": [],
                        "products": [i],
                    },
                )
            )

    return out, helpers


# ─── Writer ───────────────────────────────────────────────────────────────


# A name as the engine's own dependency sort reads one (``for_each_identifier``
# in src/model_builder.cpp): ASCII letters, digits and ``_``, so ``R1.k`` reads
# ``R1`` and ``k``; and a number read whole, digits and dots and a well-formed
# exponent, so that ``2e5`` is no name ``e5``. The writer orders by the reads
# the engine orders by.
_READ_TOKEN = re.compile(r"(?:\d[\d.]*|\.\d[\d.]*)(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*")


def _components(edges: list[set[int]]) -> list[list[int]]:
    """The strongly connected components of the graph ``i -> edges[i]``, each in
    ascending order, by Tarjan's algorithm, iterative: a model may have 12,800
    functions, past Python's recursion limit."""
    n = len(edges)
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    out: list[list[int]] = []
    counter = 0
    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, iter(sorted(edges[root])))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            v, it = work[-1]
            for w in it:
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, iter(sorted(edges[w]))))
                    break
                if on_stack[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    out.append(sorted(comp))
    return out


def _warn_function_cycles(named: list[str], model_name: str) -> None:
    """Say that *named* read each other, or themselves: run_network refuses them."""
    from bngsim._simulator import _stacklevel_outside_bngsim

    shown = ", ".join(named[:6]) + (" ..." if len(named) > 6 else "")
    warnings.warn(
        f"{model_name}: {len(named)} function(s) read each other, or themselves "
        f"({shown}); each such group is written together, as declared. bngsim reads "
        "the file, but BioNetGen's run_network refuses a function read before it is "
        "defined.",
        ConversionWarning,
        stacklevel=_stacklevel_outside_bngsim(),
    )


def _functions_in_dependency_order(functions: list, *, model_name: str = "model") -> list:
    """*functions*, ``(name, expression)`` pairs, each after the ones it reads
    (issue #1791).

    BioNetGen's ``run_network`` reads a ``.net`` functions block top to bottom
    and refuses a function that reads one defined below it ("Could not find
    variable"). The model holds its functions in declaration order, which for
    an SBML model is its assignment rules' order, and a rule may read one listed
    after it. bngsim reads such a file, sorting on load, so its own reload could
    not see this.

    A function reads the functions whose names its written expression holds,
    read as tokens (:data:`_READ_TOKEN`). Functions that read each other, a cycle
    or a function that reads itself, have no order among themselves: each such
    group is kept together, in declaration order, and placed as one function
    would be, with a warning, since ``run_network`` refuses it though bngsim
    reads it. The sort is stable: of the groups whose reads are all placed, the
    one declared first goes next, so a block already in order is written as it
    was, line for line.
    """
    import heapq

    index: dict[str, int] = {}
    for i, (name, _) in enumerate(functions):
        # A name written twice (a model loaded from a .net that repeats one, or
        # the SBML loader's `_vd_` copies before #2077) is read as its first copy.
        index.setdefault(name, i)
    reads = [
        {index[t] for t in _READ_TOKEN.findall(str(expr)) if t in index} for _, expr in functions
    ]
    # No read of a function below it: nothing to move, and no cycle either (a
    # cycle needs a read upward). The block is written as it is; most are.
    # Only a function reading itself is left to say.
    if not any(j > i for i, deps in enumerate(reads) for j in deps):
        own = [functions[i][0] for i, deps in enumerate(reads) if i in deps]
        if own:
            _warn_function_cycles(own, model_name)
        return list(functions)
    groups = _components(reads)
    group_of = {i: g for g, members in enumerate(groups) for i in members}
    cyclic = [members for members in groups if len(members) > 1 or members[0] in reads[members[0]]]
    if cyclic:
        _warn_function_cycles([functions[i][0] for m in cyclic for i in m], model_name)
    needs = [
        {group_of[j] for i in members for j in reads[i]} - {g} for g, members in enumerate(groups)
    ]
    readers: list[list[int]] = [[] for _ in groups]
    for g, deps in enumerate(needs):
        for d in deps:
            readers[d].append(g)
    waiting = [len(deps) for deps in needs]
    ready = [(groups[g][0], g) for g, n in enumerate(waiting) if n == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        _, g = heapq.heappop(ready)
        order.extend(groups[g])
        for r in readers[g]:
            waiting[r] -= 1
            if waiting[r] == 0:
                heapq.heappush(ready, (groups[r][0], r))
    return [functions[i] for i in order]


def write_net(
    model: Model,
    out_path: str | Path | None = None,
    *,
    strict: bool = True,
    header: str | None = None,
    model_name: str | None = None,
    read_by_actions: Iterable[str] = (),
) -> str:
    """Serialize ``model`` to BioNetGen ``.net`` text.

    Parameters
    ----------
    model : bngsim.Model
        A loaded model (e.g. from ``Model.from_sbml``).
    out_path : str | Path | None
        If given, the ``.net`` text is also written here.
    strict : bool
        When True (default), raise :class:`bngsim.ConversionError` on constructs
        that cannot be represented faithfully. When False, downgrade to a
        :class:`bngsim.ConversionWarning` and emit a best-effort network.
    header : str | None
        Optional comment text placed at the top of the file (each line is
        prefixed with ``# ``).
    read_by_actions : iterable of str
        Names that actions to be run on the network read in a value to
        evaluate (:func:`bngsim.convert._frozen.names_read` of the protocol);
        a ``str`` is taken as one name.
        A parameter folded at load (``Model.frozen_params``), or a compartment
        size the model refuses to change
        (``Model.unwritable_compartment_size_params``, issue #1992), that
        nothing in the network reads is left out of it, unless it is among
        these: then it stays, marked, so that the actions find it (issue
        #1792).

    Returns
    -------
    str
        The ``.net`` text.
    """
    name = model_name or getattr(model, "name", None) or "model"
    read_by_actions = _frozen.as_names(read_by_actions)  # used twice below
    _apply_capability_policy(
        capability_report(model, read_by_actions=read_by_actions),
        strict=strict,
        model_name=str(name),
    )
    # Issue #1792: the parameters folded at load, left out or marked.
    lines = _net_lines(model, header, str(name))
    text = _frozen.fold(model, "\n".join(lines), read_by_actions)[0]
    if out_path is not None:
        # UTF-8, which the loader reads, whatever the locale: in the locale's
        # encoding a Latin-1 or cp1252 locale (Windows) wrote `Aµ()` as a byte
        # the loader refuses, and could not write `AΩ()` at all (issue #1653).
        Path(out_path).write_text(text, encoding="utf-8")
    return text


def _net_lines(model: Model, header: str | None, name: str) -> list[str]:
    """The lines of the ``.net`` for *model*, every parameter written."""
    core = model._core
    data, undefined, undefined_in_parameters = inline_undefined(core.codegen_data(), core)
    params = data["parameters"]
    params_by_name = {p["name"]: p for p in params}
    species = data["species"]
    observables = data["observables"]
    functions = data["functions"]
    reactions = data["reactions"]

    species_names = [s["name"] for s in species]
    func_names = {f["name"] for f in functions}
    symbols = _symbols(data)
    init_state = list(model.get_state())

    lines: list[str] = []
    if header:
        for hl in str(header).splitlines():
            lines.append(f"# {hl}")
    else:
        lines.append("# Generated by bngsim.convert.sbml_to_net")
        lines.append(
            "# Network channel only (species/reactions/parameters/observables/functions)."
        )
    lines.append("")

    # Rewrite *every* within-compartment asf=False functional reaction as
    # per-species signed-flux reactions, so they survive the round-trip. The
    # reader multiplies a functional rate by the reactant amounts, so the only
    # alternative — the reactant-division guard ``if(r>1e-300, P/r, 0)`` — cancels
    # that re-multiplication only while every reactant stays strictly positive.
    # It silently zeroes the flux the instant a reactant reaches zero *or goes
    # negative* (rate/assignment-driven pseudo-species legitimately do — GH #18),
    # and whether a reactant ever does so is a whole-trajectory property no
    # writer-time probe can decide. The zero-reactant signed-flux form needs no
    # such cancellation and is RHS-identical for any P and any reactant value, so
    # we always use it. Cross-compartment (per-species-volume-scaled) reactions
    # are refused at the capability gate (expand_psvs=False).
    #
    # The functions the writer emits, its own helpers and wrappers among them,
    # are known before the parameters are written, which leave their values
    # out (below). Building the reactions here appends nothing to the text.
    labeled_reactions, flux_helpers = _expand_functional_reactions(
        reactions,
        species,
        expand_psvs=False,
        only_indices=None,
    )
    func_names_all = func_names | {h for h, _ in flux_helpers}
    wrappers: list[tuple[str, str]] = []
    rxn_lines: list[str] = []
    for n, (label, r) in enumerate(labeled_reactions):
        token = _rate_token(r, label, species_names, func_names_all, wrappers)
        rs = ",".join(str(i + 1) for i in r["reactants"]) or "0"
        ps = ",".join(str(i + 1) for i in r["products"]) or "0"
        rxn_lines.append(f"    {n + 1} {rs} {ps} {token}")
    # The undefined-piecewise parameter is written inline, not as a row.
    called = frozenset(func_names_all | {w for w, _ in wrappers} | undefined)

    # parameters — a literal is exact and avoids re-evaluation hazards, so it
    # stays the default. A non-constant parameter is not a constant expression
    # though: a synthesized _rateLaw_* refers to the model parameters it was
    # built from, and folding it to a number drops that reference. The
    # parameter is still declared, so nothing downstream objects, but the ODE
    # right-hand side no longer mentions the model parameter and a forward
    # sensitivity with respect to it comes back identically zero. Keep the
    # expression for those. codegen_data lists parameters in dependency order,
    # so anything an expression refers to is already declared above it.
    #
    # Each expression is one field (issue #1249, see _one_token).
    #
    # A function's value is held in a parameter of its name, which bngsim's
    # reader makes again from the function. Written, it shadowed the function
    # in run_network, which read the parameter's number (0, or the value at
    # load) wherever the function was meant (issue #1249).
    lines.append("begin parameters")
    i = 0
    for p in params:
        if p["name"] in called:
            continue
        i += 1
        expression = p.get("expression")
        if not p.get("is_const", True) and expression:
            lines.append(f"    {i} {p['name']} {_written(expression, symbols)}")
        else:
            lines.append(f"    {i} {p['name']} {_fmt(p['value'])}")
    lines.append("end parameters")
    lines.append("")

    # species — value is the stored initial state (concentration space). A
    # species whose initial condition *is* a parameter — an SBML
    # ``initialAssignment`` naming one, or a compound parameter-only initial
    # condition the loader lowered to a derived ``_ic_<species>`` — is written as
    # that parameter's name. The reader resolves the name to the same number and
    # records the reference, which is what seeds ``∂y(0)/∂p`` for a forward
    # sensitivity; folded to a literal, the sensitivity with respect to that
    # parameter came back identically zero (#514). The one reference the flat
    # ``.net`` cannot carry is an amount-valued species in a compartment whose
    # volume is not 1: the stored value is ``amount/V`` and the reader has no
    # volume to divide by, so that species keeps its literal (the capability
    # report already flags the class). A reference whose parameter no longer
    # matches the stored state (the state was written after load) keeps the
    # literal too — the number is what the caller has.
    ic_param_name: dict[int, str] = {}
    divisors = list(core.species_ic_param_ref_divisors)
    for k, (sp_i, p_i) in enumerate(core.species_ic_param_refs):
        divisor = divisors[k] if k < len(divisors) else 1.0
        if divisor == 1.0 and 0 <= p_i < len(params) and params[p_i]["name"] not in called:
            ic_param_name[sp_i] = params[p_i]["name"]
    # A species an assignment took off its condition keeps its literal where a
    # set_param has since moved the condition onto it (issue #2120): written as
    # the parameter, a reload would give it the condition back.
    superseded = set(core.ic_superseded_species.tolist())
    lines.append("begin species")
    for i, s in enumerate(species, 1):
        nm = s["name"]
        marker = "$" if s.get("fixed", False) else ""
        val = init_state[i - 1] if i - 1 < len(init_state) else 0.0
        ref = ic_param_name.get(i - 1)
        if (
            ref is not None
            and (i - 1) not in superseded
            and float(params_by_name[ref]["value"]) == float(val)
        ):
            lines.append(f"    {i} {marker}{nm} {ref}")
        else:
            lines.append(f"    {i} {marker}{nm} {_fmt(val)}")
    lines.append("end species")
    lines.append("")

    # groups (observables)
    lines.append("begin groups")
    for j, o in enumerate(observables, 1):
        toks = []
        for idx0, factor in o["entries"]:
            idx1 = int(idx0) + 1
            toks.append(f"{idx1}" if float(factor) == 1.0 else f"{_fmt(factor)}*{idx1}")
        entry_str = (",".join(toks)) if toks else ""
        lines.append(f"    {j} {o['name']} {entry_str}".rstrip())
    lines.append("end groups")
    lines.append("")

    # functions — the originals, the per-species flux helpers and any synthesized
    # reaction wrappers, each after the functions it reads (issue #1791), each
    # expression one field
    if functions or flux_helpers or wrappers:
        lines.append("begin functions")
        # The helpers and wrappers read the model's functions; sorted with them,
        # each still follows what it reads, wherever that is.
        ordered = _functions_in_dependency_order(
            [*((f["name"], f["expression"]) for f in functions), *flux_helpers, *wrappers],
            model_name=str(name),
        )
        for k, (fname, fexpr) in enumerate(ordered, 1):
            lines.append(f"    {k} {fname}() {_written(fexpr, symbols)}")
        lines.append("end functions")
        lines.append("")

    lines.append("begin reactions")
    lines.extend(rxn_lines)
    lines.append("end reactions")
    lines.append("")
    return lines
