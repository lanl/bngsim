"""bngsim.convert._bngl_writer — serialize an in-memory model to cBNGL (GH #224).

Emit a **compartmental BNGL** (``.bngl``) model block from a loaded
:class:`bngsim.Model` (typically one produced by ``Model.from_sbml``). Unlike the
flat, unit-volume ``.net`` text format (:mod:`bngsim.convert._net_writer`), cBNGL
carries **static compartment volumes** natively, so a model whose species sit in
non-unit compartments — the dominant SBML→net refusal class — round-trips
faithfully through ``BNG2.pl generate_network`` → ``bngsim.Model.from_net``.

This is **deliverable 1** of the #224 epic: recover the *static* compartment set.
Events→actions (the protocol channel, #222) and the cross-compartment /
amount-valued / time-varying-volume cases are deferred; they are refused
fail-loud here (see :func:`bngl_capability_report`).

The round-trip math (why the rates look pre-scaled)
---------------------------------------------------
The validation pipeline is ``.bngl → BNG2.pl → .net → from_net``. Two transforms
sit between the cBNGL rate we write and the propensity ``from_net`` finally
computes, and the writer composes both so the *source* propensity is reproduced:

* **BNG bake.** For a rule with ``n`` reactant molecules in a compartment of
  volume ``V``, ``BNG2.pl`` multiplies the rate by ``unit_conversion = V**(1-n)``
  (synthesis ``n=0`` → ``×V``; unimolecular ``n=1`` → ``×1``; bimolecular ``n=2``
  → ``×1/V`` …) and by a statistical factor ``1/∏(mⱼ!)`` for identical-reactant
  multiplicities ``mⱼ``.
* **``.net`` reader quirk.** ``from_net`` always re-multiplies a *functional*
  reaction's rate by the reactant-species product (it treats any ``coeff*name``
  rate as a synthesized functional). :func:`bngsim.convert._net_writer._rate_token`
  already targets this quirk exactly (baking ``stat_factor`` and dividing the
  reactants back out for ``apply_species_factor=False`` rate laws), so we *reuse*
  it to get the ``.net``-correct rate token ``R``.

We then emit the BNGL reaction rate as ``R × V**(n-1) × ∏(mⱼ!)``. BNG's bake
cancels that compensation exactly, leaving ``R`` in the generated ``.net`` — which
``from_net`` reads back to the source propensity. Compartment topology is flat
(one ``name 3 V`` per distinct volume, no synthesized surfaces); rule patterns are
fully compartment-qualified so BNG maps them to the declared species rather than
spawning phantoms.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Container, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bngsim._exceptions import ConversionError, ConversionWarning
from bngsim.convert import _frozen
from bngsim.convert._net_writer import (
    _bracket_for_bng2,
    _expand_functional_reactions,
    _flux_expandable,
    _rate_token,
    _rateof_refs,
    _symbols,
)
from bngsim.convert._sbml_writer import (
    _E_TOKEN,
    _LOG1P_TOKEN,
    _LOG2_TOKEN,
    _LOG_TOKEN,
    _PI_TOKEN,
    _dedup_functions,
    _rewrite_unary_call,
)
from bngsim.convert._undefined import inline_undefined

if TYPE_CHECKING:
    from bngsim._model import Model


# ─── BNGL identifier sanitization ──────────────────────────────────────────

_ID_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ID_BAD = re.compile(r"[^A-Za-z0-9_]")


def _sanitize(name: str, used: set[str], *, fallback: str) -> str:
    """Return a valid, unique BNGL identifier derived from ``name``.

    BNGL molecule/parameter/observable/function names are
    ``[A-Za-z_][A-Za-z0-9_]*``. Pattern characters (``() ~ , . !`` …) become
    ``_``; a name starting with a digit (or emptying out) is prefixed with
    ``fallback``; collisions get ``_2``, ``_3``, … appended.
    """
    base = _ID_BAD.sub("_", name).strip("_")
    if not base or (not base[0].isalpha() and base[0] != "_"):
        base = f"{fallback}{base}" if base else fallback
    if not _ID_OK.match(base):
        base = fallback
    out = base
    n = 2
    while out in used:
        out = f"{base}_{n}"
        n += 1
    used.add(out)
    return out


# The engine's logical not, which is also what a .net's `!x` and `~x` are loaded as.
_NOT_TOKEN = re.compile(r"(?<![A-Za-z0-9_])not\s*\(")


def _normalize_bngl_expr(expr: str, symbols: Container[str] = frozenset()) -> str:
    """ExprTk function body → BNGL-parseable infix (pure string transforms).

    BNG's function parser is ExprTk-like but stricter on a few spellings the engine
    stores: the boolean keyword operators ``and``/``or`` must be the symbolic
    ``&&``/``||`` (BNG rejects the barewords with a misleading "missing parenthesis"),
    natural log ``log(`` must be ``ln(`` (BNG has no bareword ``log``), and base-2 /
    ``log1p`` (no BNG primitive) reduce to their exact ``ln`` identities. The
    constants ``_pi`` and ``_e`` are reserved in BNG2.pl, which reads only their
    call form (``_pi()``) and aborts at network generation on the bare name,
    whether left bare *or* declared as a parameter; the engine takes both forms.
    Each is folded to its numeric literal, bare or called (issue #1741: the
    call's ``()`` was left behind the number, and ``_e`` was not folded).
    BNG has no ``not(x)`` and reads the name as a parameter's. It becomes
    ``((x)==0)``, not BNG's own ``!(x)``, which BNG copies into the ``.net`` and
    its ``run_network`` then refuses. Where BNG groups otherwise than the engine, as
    ``-x^2``, ``x^y^z`` and ``a||b&&c``, brackets go in.
    ``if(…)``, ``time()``, ``^`` and ``log10`` are
    accepted verbatim. Word-boundary anchored so ``ligand``/``factor``/``nand`` are
    untouched.
    """
    expr = _PI_TOKEN.sub(repr(math.pi), expr)
    expr = _E_TOKEN.sub(repr(math.e), expr)
    out = re.sub(r"(?<![A-Za-z0-9_])and(?![A-Za-z0-9_])", "&&", expr)
    out = re.sub(r"(?<![A-Za-z0-9_])or(?![A-Za-z0-9_])", "||", out)
    out = _rewrite_unary_call(out, _NOT_TOKEN, lambda a: f"(({a})==0)")
    out = _rewrite_unary_call(out, _LOG2_TOKEN, lambda a: f"(ln({a}) / ln(2))")
    out = _rewrite_unary_call(out, _LOG1P_TOKEN, lambda a: f"ln(1 + ({a}))")
    out = re.sub(r"(?<![A-Za-z0-9_])log10\s*\(", "__LOG10__(", out)
    out = _LOG_TOKEN.sub("ln(", out)
    out = out.replace("__LOG10__(", "log10(")
    return _bracket_for_bng2(out, symbols)


# The molecule-name prefix of a species an assignment rule sets (issue #1400):
# `__ar_<rule>` names the function or observable that carries its rule, so a
# reader of the .net BNG2.pl writes from this file can pair them. A BNGL species
# name is a pattern (`@comp1::$B()`), which never equals the rule's name, so the
# pair is not found by name as the flat .net writer's is (#515).
AR_MOLECULE_PREFIX = "__ar_"


def _rule_species_carriers(model: Any, species: list[dict[str, Any]]) -> dict[int, str]:
    """Species index -> the name of the function or observable carrying the
    assignment rule that sets it, for each such species the writer can mark: a
    rule name that is a plain identifier, so the mark spells it back."""
    amap = getattr(model, "_ar_report_map", None) or {}
    index = {s["name"]: i for i, s in enumerate(species)}
    out: dict[int, str] = {}
    for name, entry in amap.items():
        carrier = entry[1] if len(entry) > 1 else None
        if name in index and isinstance(carrier, str) and _ID_OK.match(carrier):
            out[index[name]] = carrier
    return out


def _molecule_names(
    species: list[dict[str, Any]],
    params: list[dict[str, Any]],
    functions: list[dict[str, Any]],
    shadow: set[str],
    carriers: dict[int, str] | None = None,
) -> tuple[set[str], list[str]]:
    """Allocate one structureless-molecule name per species.

    Molecule names are sanitized from the species name so ``from_net``'s reloaded
    ``@C::Mol()`` strips back to the source species name for name-aligned
    trajectory comparison. The live parameter/function namespace is reserved first
    so a molecule never shadows a scalar a rate references; *observable* names are
    deliberately **not** reserved — BNG allows a molecule and an observable to
    share a name, which is exactly the per-species observable case (and keeps the
    molecule name equal to the species name). Returns ``(used_ids, mol_names)``;
    the test harness imports this to reproduce the mapping exactly.
    """
    used: set[str] = {p["name"] for p in params if p["name"] not in shadow}
    used |= {f["name"] for f in functions}
    mol_names = [_sanitize(s["name"], used, fallback=f"S{i + 1}") for i, s in enumerate(species)]
    # ``carriers`` (issue #1400): a species an assignment rule sets is named by
    # its rule's carrier instead, marked, where the mark is free.
    for i, carrier in sorted((carriers or {}).items()):
        mark = AR_MOLECULE_PREFIX + carrier
        if mark not in used and mark not in mol_names:
            mol_names[i] = mark
            used.add(mark)
    return used, mol_names


# ─── Capability analysis ───────────────────────────────────────────────────


def _reactant_volumes(rxn: dict[str, Any], species: list[dict[str, Any]]) -> set[float]:
    """Distinct compartment volumes of a reaction's reactant species."""
    return {float(species[i].get("volume_factor", 1.0)) for i in rxn["reactants"]}


def _dynamic_volumes(rxn: dict[str, Any], species: list[dict[str, Any]]) -> set[float]:
    """Distinct volumes of a reaction's *dynamic* (non-fixed) species (reactants ∪
    products).

    A reaction is single-compartment iff this set has ≤1 element. A fixed (``$``)
    species carries no ODE derivative, so it does not constrain the volume scaling
    (it enters the law as a constant). Used to refuse cross-compartment reactions
    — including **transport** (reactant and product in different volumes), where
    the source ODE's per-species ``1/Vᵢ`` factor makes the two sides asymmetric in
    a way the flat, unit-volume ``.net`` round-trip cannot reproduce (deferred to
    #224 deliverable 1b).
    """
    return {
        float(species[i].get("volume_factor", 1.0))
        for i in list(rxn["reactants"]) + list(rxn["products"])
        if not bool(species[i].get("fixed", False))
    }


_EVENT_GENERIC = object()  # sentinel: caller did not classify the events


def bngl_capability_report(
    model: Model, *, event_override: Any = _EVENT_GENERIC, read_by_actions: Iterable[str] = ()
) -> dict[str, list[str]]:
    """Inspect a model for constructs the cBNGL writer (deliverable 1) cannot carry.

    Returns ``{"dropped": [...], "lossy": [...], "bngsim_only": [...]}`` of
    plain-English notes: ``lossy`` is fatal under ``strict=True``, and
    ``bngsim_only`` is what only bngsim's own reader reproduces of the written
    model (warned, never fatal; issue #1400).
    ``dropped`` is non-fatal; ``lossy`` is fatal under ``strict=True``. The
    recovered class is **static compartment volumes** (incl. the unit-volume
    baseline). Refused fail-loud (each a ``lossy`` note):

    * **events** — by default a generic "events define the protocol, not the
      network" refusal (the no-SBML, direct-``write_bngl`` path). The
      SBML-aware orchestrator classifies them first (see
      :func:`bngsim.convert._events.sbml_events_to_protocol`) and passes
      ``event_override``: an empty list when every event is a fixed-time event it
      translated into a BNGL actions block (#224 phase 2), or specific notes for
      the state-triggered / non-constant events that have no actions form;
    * **live / time-varying compartment volumes** (the ``_varvol_*`` maps and any
      ``ode_live_volume`` species) — cBNGL compartments are static;
    * **cross-compartment reactions** (dynamic species span more than one
      compartment volume — including *transport*, reactant and product in
      different volumes) — the source ODE's per-species ``1/Vᵢ`` scaling makes the
      two sides asymmetric, which the flat unit-volume ``.net`` round-trip cannot
      reproduce (deferred to deliverable 1b);
    * **Michaelis–Menten reactions** — the ``mm`` closed form cannot cross the
      ``.net`` channel the round-trip validates through;
    * **amount-valued species in a non-unit compartment** — the writer keeps the
      concentration-space semantics ``from_net`` reads back, so a per-species
      amount factor would mis-scale;
    * **a model with no reactions** — BNG2.pl's ``generate_network`` aborts on
      one;
    * **an assignment-rule species the writer cannot mark** — a marked one is a
      ``bngsim_only`` note instead (issue #1400).

    Pure; no I/O, no warnings.
    """
    core = model._core
    data = _codegen_data(core)
    species = data["species"]
    reactions = data["reactions"]

    dropped: list[str] = []
    lossy: list[str] = []

    def _eg(names: list[Any]) -> str:
        head = ", ".join(repr(n) for n in names[:3])
        return head + (", …" if len(names) > 3 else "")

    # BNG2.pl's generate_network aborts on a model with no reaction rules
    # ("Nothing to do: no reaction rules defined"). Such a model was refused
    # for its assignment-rule species before #1400 carried them; BIOMD0000000566
    # and 567 are rule species alone.
    if not reactions:
        lossy.append(
            "no reactions — BNG2.pl's generate_network aborts on a model with no "
            "reaction rules, so the cBNGL would not build a network"
        )

    n_events = int(getattr(core, "n_events", 0) or 0)
    if n_events:
        if event_override is _EVENT_GENERIC:
            lossy.append(
                f"{n_events} event(s) — fixed-time events translate to a BNGL actions "
                "block; state-triggered events have no actions form. "
                "Convert via sbml_to_bngl (which reads the source SBML to classify "
                "them) or emit a SED-ML sidecar"
            )
        else:
            # The orchestrator classified the events: empty → all fixed-time and
            # carried into the actions block; otherwise the specific refusals.
            lossy.extend(event_override)

    # A species an assignment rule sets (``_ar_report_map``): the rule itself
    # is carried, as the function or observable of the species' own name that
    # every rate law reads, so the other species' dynamics are exact (issue
    # #1400: 2.6e-13 through BNG2.pl, 0 through bngsim's reload). Only the
    # species' own column is at stake. It is written $-fixed, and BNG2.pl's own
    # run holds it at its initial value. BNG2.pl's .net names the species as a
    # pattern (`@comp1::$B()`), which never equals its rule's name, so the
    # writer marks it (AR_MOLECULE_PREFIX) and bngsim's reader pairs the mark
    # with its rule (_ar_report_map_from_net) and reports the column. That is a
    # bngsim-only note, as the .net writer's is (#1274), and the bng2 gate
    # checks the column, which the right-hand side cannot show (dy/dt = 0 on
    # both sides). A species the writer cannot mark would be held by both
    # readers, so it is refused.
    bngsim_only: list[str] = []
    ar = sorted((getattr(model, "_ar_report_map", None) or {}).keys())
    if ar:
        carriers = _rule_species_carriers(model, species)
        params = data["parameters"]
        functions = data["functions"]
        shadow = {f["name"] for f in functions} | {o["name"] for o in data["observables"]}
        _, mol_names = _molecule_names(species, params, functions, shadow, carriers)
        marked = sorted(
            species[i]["name"]
            for i in carriers
            if mol_names[i] == AR_MOLECULE_PREFIX + carriers[i]
        )
        unmarked = [n for n in ar if n not in marked]
        if marked:
            bngsim_only.append(
                f"{len(marked)} assignment-rule species (e.g. {_eg(marked)}) are written "
                f"$-fixed as {AR_MOLECULE_PREFIX}<rule> beside the function or observable "
                "that carries their rule: bngsim reads the pair as the rule, but BNG2.pl "
                "holds each species' own column at its initial value (its rate laws read "
                "the rule, so only those columns differ there)"
            )
        if unmarked:
            lossy.append(
                f"{len(unmarked)} assignment-rule species (e.g. {_eg(unmarked)}): the rule "
                "is carried, as the function or observable its rate laws read, but the "
                "species cannot be marked for bngsim's reader, so BNG2.pl, and bngsim "
                "reloading BNG2.pl's .net, hold its own column at its initial value"
            )

    # Live / time-varying compartment volumes — cBNGL volumes are static.
    for attr, why in (
        ("_varvol_conc_map", "report a concentration corrected for a time-varying volume"),
        ("_varvol_amount_map", "report an amount corrected for a time-varying volume"),
        ("_varvol_ar_conc_map", "sit in an assignment-rule compartment"),
        ("_varvol_event_resize_map", "sit in an event-resized compartment"),
    ):
        names = sorted((getattr(model, attr, None) or {}).keys())
        if names:
            lossy.append(
                f"{len(names)} species {why} (e.g. {_eg(names)}) — cBNGL carries "
                "static compartment volumes only, not a volume that moves in time"
            )
    live_vol = [s["name"] for s in species if int(s.get("ode_live_volume_idx0", -1)) >= 0]
    if live_vol and not any("time-varying" in n or "static compartment" in n for n in lossy):
        lossy.append(
            f"{len(live_vol)} species use a live (time-varying) compartment volume "
            f"(e.g. {_eg(live_vol)}) — cBNGL emits static compartments only"
        )

    # Cross-compartment reactions. Any reaction whose dynamic species span more
    # than one compartment volume — product-cross-compartment transport AND
    # reactant-cross-compartment (reactants themselves in different volumes) — is
    # RECOVERED via the per-species signed-flux split (deliverable 1b; see
    # _expand_functional_reactions): each affected species gets a 0 -> Molᵢ() flux
    # at rate (sᵢ/Vᵢ)·P, dividing by that species' *own* volume, so an arbitrary
    # spread of reactant/product compartments round-trips faithfully. The split
    # requires a plain functional propensity whose value *is* the amount propensity
    # P (asf=False, unit statistical factor — _handled_transport). Still refused:
    # the rare exotic transport rate kinds (elementary, an applied reactant factor
    # with reactants, or a non-unit statistical factor) the split cannot carry.
    exotic = [
        n + 1
        for n, r in enumerate(reactions)
        if len(_dynamic_volumes(r, species)) > 1 and not _handled_transport(r)
    ]
    if exotic:
        lossy.append(
            f"{len(exotic)} cross-compartment reaction(s) (e.g. #{exotic[0]}) use a "
            "transport rate the per-species flux split cannot carry faithfully "
            "(non-functional, an applied reactant factor with reactants, or a "
            "non-unit statistical factor)"
        )

    # Functions using a call BNG2.pl's parser does not provide (e.g. ceil/floor):
    # BNG silently reads `ceil(x)` as the product `ceil*(x)` and then aborts on the
    # undefined `ceil`, so the emitted .bngl would not build. Refuse fail-loud.
    _UNSUPPORTED_FUNCS = ("ceil", "floor")
    bad_funcs = sorted(
        {
            fn
            for f in data["functions"]
            for fn in _UNSUPPORTED_FUNCS
            if re.search(rf"(?<![A-Za-z0-9_]){fn}\s*\(", f["expression"])
        }
    )
    if bad_funcs:
        lossy.append(
            f"{len(bad_funcs)} function call(s) BNG2.pl does not provide "
            f"({', '.join(bad_funcs)}) — the generated .bngl would not build "
            "(BNG has no ceil/floor primitive)"
        )

    rateof = _rateof_refs(data)
    if rateof:
        lossy.append(
            f"{len(rateof)} function(s) reference a rateOf csymbol (e.g. "
            f"{_eg(rateof)}) — a reaction-derivative wired at run time, not a "
            "species/parameter cBNGL can carry; the generated .bngl would not build"
        )

    # The not-equal operator `!=`: BNG2.pl's function parser does not provide it
    # (it reads the bare `!` as logical-not and aborts on the trailing `=…`), so a
    # function carrying `!=` would not build. The .net/ExprTk channel accepts it, so
    # this is a cBNGL-only refusal. (`==`, `>=`, `<=`, `>`, `<` and `&&`/`||` —
    # the latter via _normalize_bngl_expr — are all fine.)
    ne_funcs = sorted({f["name"] for f in data["functions"] if "!=" in f["expression"]})
    if ne_funcs:
        lossy.append(
            f"{len(ne_funcs)} function(s) (e.g. {_eg(ne_funcs)}) use the not-equal "
            "operator '!=', which BNG2.pl's parser does not provide — the generated "
            ".bngl would not build"
        )

    # A parameter whose expression reads an SBML piecewise with no otherwise
    # where none of its pieces holds (issue #2114): undefined, which BNG2.pl
    # can write only inside a function.
    if data.get("undefined_in_parameters"):
        names = data["undefined_in_parameters"]
        lossy.append(
            f"{len(names)} parameter(s) (e.g. {_eg(names)}) read an SBML piecewise with no "
            "otherwise, undefined where none of its pieces holds; BNG2.pl evaluates a "
            "parameter as a number and has no NaN, so the value would be written as 0"
        )

    # Non-finite parameter values (±inf / nan — e.g. FBA flux bounds `_lp_*`): BNG2.pl
    # has no `inf` literal and reads the token as an undefined parameter, aborting at
    # network generation. The .net/ExprTk channel carries them, so cBNGL-only.
    nonfinite = sorted(
        p["name"]
        for p in data["parameters"]
        if not p.get("expression")
        and not math.isfinite(float(p["value"]))
        and p["name"] not in data.get("undefined_names", ())
    )
    if nonfinite:
        lossy.append(
            f"{len(nonfinite)} parameter(s) (e.g. {_eg(nonfinite)}) have a non-finite "
            "value (±inf / nan) — BNG2.pl has no such literal and aborts on it"
        )

    n_mm = sum(1 for r in reactions if r.get("type") == "mm")
    if n_mm:
        lossy.append(
            f"{n_mm} reaction(s) use a Michaelis–Menten rate-law type, which cannot "
            "cross the .net channel the BNG2.pl round-trip validates through"
        )

    amt_vol = [
        s["name"]
        for s in species
        if s.get("amount_valued", False) and float(s.get("volume_factor", 1.0)) != 1.0
    ]
    if amt_vol:
        lossy.append(
            f"{len(amt_vol)} amount-valued species in a non-unit compartment "
            f"(e.g. {_eg(amt_vol)}) — the writer keeps the concentration-space "
            "semantics from_net reads back; a per-species amount factor would mis-scale"
        )

    # Issue #1792: a parameter folded at load is left out where nothing in the
    # model block reads it, and marked for bngsim's reader where something does.
    left_out, marked = _folded_parameters(model, read_by_actions)
    gone, kept = _frozen.notes(left_out, marked, model)
    dropped += gone
    bngsim_only += kept

    return {"dropped": dropped, "lossy": lossy, "bngsim_only": bngsim_only}


def _folded_parameters(
    model: Model, read_by_actions: Iterable[str] = ()
) -> tuple[list[str], list[str]]:
    """The frozen parameters and refused compartment sizes (issue #1992)
    :func:`write_bngl` leaves out, and the ones it
    marks, read off the model block it writes (:mod:`bngsim.convert._frozen`).
    *read_by_actions* names what the actions after the block read, which
    stays."""
    if not _frozen.has_folded(model):
        return [], []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the writer's own, said when it writes
            block = _bngl_text(model, "model", None)[0]
    except Exception:  # whatever stops the writer stops it at the write, in its words
        return [], []
    return _frozen.fold(model, block, read_by_actions)[1:]


def _apply_capability_policy(
    report: dict[str, list[str]], *, strict: bool, model_name: str
) -> None:
    """Warn on dropped constructs; raise (strict) or warn (lenient) on lossy ones."""
    for note in report["dropped"]:
        warnings.warn(f"{model_name}: dropping {note}", ConversionWarning, stacklevel=3)
    if report["lossy"]:
        joined = "; ".join(report["lossy"])
        if strict:
            raise ConversionError(
                f"{model_name}: cannot convert faithfully to cBNGL — {joined}. "
                "Pass strict=False (--allow-lossy) to emit a best-effort model anyway."
            )
        for note in report["lossy"]:
            warnings.warn(
                f"{model_name}: lossy conversion — {note}", ConversionWarning, stacklevel=3
            )
    for note in report.get("bngsim_only", []):
        warnings.warn(
            f"{model_name}: a model only bngsim reads back as written — {note}",
            ConversionWarning,
            stacklevel=3,
        )


# ─── Rate compensation ─────────────────────────────────────────────────────


def _fmt(x: float) -> str:
    """Render a float so ``float()`` round-trips it (BNG re-parses every value)."""
    return repr(float(x))


def _factorial(n: int) -> int:
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def _bng_stat_factor(reactants: list[int], products: list[int]) -> int:
    """BNG's reaction-symmetry divisor — ``∏ⱼ pⱼ!·(mⱼ−pⱼ)!`` over each reactant
    species *j*, where ``mⱼ`` is its reactant multiplicity and ``pⱼ = min(mⱼ,
    productⱼ)`` the count BNG carries through unchanged. We multiply the emitted
    rate by it so BNG2.pl's division cancels.

    The divisor is **not** ``∏(mⱼ!)``: BNG only treats two identical reactant
    molecules as interchangeable when the reaction acts on them the same way.
    For a catalytic transform like ``X + X -> X + Y`` BNG preserves one X (mapped
    to the product X) and consumes the other, so the two X's are *distinguishable*
    and the factor is ``1!·1! = 1``, not ``2!``. A symmetric ``X + X -> Y`` (both
    consumed) keeps ``0!·2! = 2``; ``X + X -> X + X`` (both preserved) keeps
    ``2!·0! = 2``. Using ``∏mⱼ!`` here doubled the rate of every species-preserving
    identical-reactant reaction (the GH #224 BIOMD0000000233 mismatch). Verified
    against BNG2.pl 2.9.3 over 1-, 2- and 3-body reactant groups.
    """
    rcount: dict[int, int] = {}
    for i in reactants:
        rcount[i] = rcount.get(i, 0) + 1
    pcount: dict[int, int] = {}
    for i in products:
        pcount[i] = pcount.get(i, 0) + 1
    out = 1
    for i, m in rcount.items():
        p = min(m, pcount.get(i, 0))
        out *= _factorial(p) * _factorial(m - p)
    return out


def _reaction_volume(rxn: dict[str, Any], species: list[dict[str, Any]]) -> float:
    """The volume BNG uses for a reaction's ``unit_conversion`` (its compartment).

    For ``n ≥ 1`` reactants (all in one compartment — cross-compartment is refused
    up front) that is the reactant volume. For a synthesis (``n = 0``) the reaction
    occurs in the product compartment, so we use the product volume (a non-unit
    synthesis target still needs the ``×V`` compensation). Falls back to ``1.0``.
    """
    if rxn["reactants"]:
        return next(iter(_reactant_volumes(rxn, species)))
    for i in rxn["products"]:
        return float(species[i].get("volume_factor", 1.0))
    return 1.0


# ─── Cross-compartment transport (deliverable 1b) ──────────────────────────


def _handled_transport(rxn: dict[str, Any]) -> bool:
    """True iff a transport (``per_species_volume_scaling``) reaction is one the
    per-species flux split can carry — i.e. it is :func:`_flux_expandable` (a plain
    functional propensity whose value *is* the amount propensity ``P``, unit
    statistical factor, no applied reactant factor unless it has no reactants). The
    dominant transport shape (functional, asf=False, stat=1) qualifies; exotic
    combinations (elementary, an applied factor with reactants, non-unit stat) are
    refused by the capability report.
    """
    return bool(rxn.get("per_species_volume_scaling", False)) and _flux_expandable(rxn)


# ─── Writer ────────────────────────────────────────────────────────────────


def write_bngl(
    model: Model,
    out_path: str | Path | None = None,
    *,
    strict: bool = True,
    model_name: str | None = None,
    protocol: Any = None,
    event_override: Any = _EVENT_GENERIC,
) -> str:
    """Serialize ``model`` to a compartmental BNGL (``.bngl``) model block.

    Parameters
    ----------
    model : bngsim.Model
        A loaded model (e.g. from ``Model.from_sbml``).
    out_path : str | Path | None
        If given, the BNGL text is also written here.
    strict : bool
        When True (default), raise :class:`bngsim.ConversionError` on constructs
        deliverable 1 cannot carry (see :func:`bngl_capability_report`). When
        False, downgrade to a :class:`bngsim.ConversionWarning` and emit anyway.
    model_name : str | None
        Optional label placed in the header comment.
    protocol : ProtocolSpec | None
        When given (the SBML-event→actions translation, #224 phase 2), a
        ``begin actions`` block is appended after ``end model``:
        ``generate_network`` then the protocol's ``simulate`` phases and
        ``setConcentration`` state changes. Its ``StateChange.target`` is a
        *codegen species name*, which this writer translates to the
        compartment-qualified pattern (``@comp:Mol()``) the model declares.
        A parameter folded at load, or a compartment size the model refuses
        to change (issue #1992), is left out or marked by what the model
        block reads and by what the actions read in a value to evaluate
        (``setConcentration("A()", "f*0.5")`` keeps ``f``, marked; issue
        #1792). What an action sets is no read: a ``setParameter`` on a
        parameter that is left out names one the block does not declare, and
        BNG2.pl aborts on it, as ``set_param`` on the source model refuses a
        write that changes it.
    event_override : list[str] | sentinel
        Forwarded to :func:`bngl_capability_report` — the orchestrator's event
        classification (empty list = all fixed-time, carried into ``protocol``).

    Returns
    -------
    str
        The BNGL text — a ``begin model`` … ``end model`` block, optionally
        followed by a ``begin actions`` block when ``protocol`` is given. Without
        actions, append a ``generate_network`` action to run it through ``BNG2.pl``.
    """
    name = model_name or getattr(model, "name", None) or "model"
    reads = _frozen.names_read(protocol)
    _apply_capability_policy(
        bngl_capability_report(model, event_override=event_override, read_by_actions=reads),
        strict=strict,
        model_name=str(name),
    )
    block, actions = _bngl_text(model, str(name), protocol)
    # Issue #1792: the parameters folded at load, left out or marked.
    text = _frozen.fold(model, block, reads)[0] + actions
    if out_path is not None:
        Path(out_path).write_text(text, encoding="utf-8")
    return text


def _codegen_data(core: Any) -> dict:
    """``core.codegen_data()``, the SBML loader's undefined-piecewise parameter
    (issue #2114) written as ``(0/0)`` where a function reads it, as BNG2.pl
    reads it (see :mod:`bngsim.convert._undefined`); its names under
    ``"undefined_names"``, left out of the parameters block, and the parameters
    whose own expression reads it under ``"undefined_in_parameters"``."""
    data, names, unwritable = inline_undefined(core.codegen_data(), core)
    data["undefined_names"] = names
    data["undefined_in_parameters"] = unwritable
    return data


def _bngl_text(model: Model, name: str, protocol: Any) -> tuple[str, str]:
    """The model block for *model*, every parameter written, and the actions
    that follow it (empty without a protocol)."""
    core = model._core
    data = _codegen_data(core)
    params = data["parameters"]
    species = data["species"]
    observables = data["observables"]
    # A model can carry the same function many times (a .net that repeats one;
    # the SBML loader's ``_vd_`` copies before #2077); BNG keys functions by
    # name, so emitting each repeat would "match a previously defined variable".
    functions = _dedup_functions(data["functions"])
    reactions = data["reactions"]

    init_state = list(model.get_state())
    func_names = {f["name"] for f in functions}
    obs_names = {o["name"] for o in observables}
    # The .net builder adds a constant *shadow parameter* per function/observable;
    # drop those so the BNGL symbol namespace stays single-valued (the function /
    # observable definition is the live one).
    shadow = func_names | obs_names | set(data["undefined_names"])

    # ── molecule names (one structureless molecule per species) ────────────
    used_ids, mol_names = _molecule_names(
        species, params, functions, shadow, _rule_species_carriers(model, species)
    )
    # Per-species observable used inside rate-law guards (apply_species_factor=False
    # divides the reactant amounts back out). Distinct prefix → never collides.
    sp_obs = [f"__sp{i + 1}" for i in range(len(species))]

    # ── compartments (one per distinct static volume; flat, no surfaces) ───
    vol_to_comp: dict[float, str] = {}
    comp_lines: list[str] = []

    def _comp_for(vol: float) -> str:
        key = float(vol)
        if key not in vol_to_comp:
            cid = _sanitize(f"comp{len(vol_to_comp) + 1}", used_ids, fallback="comp")
            vol_to_comp[key] = cid
            comp_lines.append(f"    {cid} 3 {_fmt(key)}")
        return vol_to_comp[key]

    species_comp = [_comp_for(float(s.get("volume_factor", 1.0))) for s in species]

    # ── expand asf=False functional reactions into per-species flux (1b) ───
    # Each emitted flux reaction is an ordinary reaction the machinery below
    # handles; its helper function ((sᵢ/Vᵢ)·P) joins the functions block.
    # func_names is extended so _rate_token treats a helper (used as a rate) as a
    # function. This also fixes transport (per-species 1/V asymmetry, deliverable
    # 1b) and any reactant-independent / reversible functional law.
    labeled_reactions, flux_helpers = _expand_functional_reactions(reactions, species)
    func_names = func_names | {h for h, _ in flux_helpers}

    # ── reaction rates (reuse _net_writer token, then add BNG compensation) ─
    # _rate_token references species by the names we hand it; pass the per-species
    # observables so its apply_species_factor=False guards resolve in BNGL.
    wrappers: list[tuple[str, str]] = []
    rxn_rate_funcs: list[tuple[str, str]] = []  # (funcname, expr) compensation wrappers
    rxn_rate_tokens: list[str] = []  # rate spelling used in each rule
    for label, r in labeled_reactions:
        token = _rate_token(r, label, sp_obs, func_names, wrappers)
        n_react = len(r["reactants"])
        vol = _reaction_volume(r, species)
        comp = (vol ** (n_react - 1)) * _bng_stat_factor(r["reactants"], r["products"])
        if comp == 1.0:
            rxn_rate_tokens.append(token)
        else:
            fn = f"__rxnrate{label}"
            rxn_rate_funcs.append((fn, f"({token}) * {_fmt(comp)}"))
            rxn_rate_tokens.append(fn)

    # ── assemble text ──────────────────────────────────────────────────────
    lines: list[str] = []
    lines.append(f"# Generated by bngsim.convert.sbml_to_bngl from {name}")
    lines.append("# Compartmental BNGL (cBNGL): static compartment volumes recovered (GH #224).")
    lines.append("begin model")
    lines.append("")

    # parameters — a literal is exact and avoids re-evaluation hazards, so it
    # stays the default. A parameter that is not constant is written as its
    # expression instead: a synthesized ``_rateLaw_*`` refers to the model
    # parameters it was built from, and folding it to a number drops that
    # reference. The parameter is still declared, so BNG2.pl and the reload
    # accept the file, but a forward sensitivity with respect to the model
    # parameter comes back identically zero (#513 — the ``.bngl`` side of #496).
    # The expression takes the same ExprTk→BNGL normalization as the functions
    # block. ``codegen_data`` lists parameters in dependency order, so anything
    # an expression refers to is already declared above it.
    derived = _derived_parameters(data)
    symbols = _symbols(data)
    lines.append("begin parameters")
    k = 0
    for p in params:
        if p["name"] in shadow:
            continue
        k += 1
        if p["name"] in derived:
            lines.append(
                f"    {k} {p['name']} {_normalize_bngl_expr(derived[p['name']], symbols)}"
            )
        else:
            lines.append(f"    {k} {p['name']} {_fmt(p['value'])}")
    lines.append("end parameters")
    lines.append("")

    lines.append("begin compartments")
    lines.extend(comp_lines)
    lines.append("end compartments")
    lines.append("")

    lines.append("begin molecule types")
    for mn in mol_names:
        lines.append(f"    {mn}()")
    lines.append("end molecule types")
    lines.append("")

    # observables: per-species probes (for rate guards + name-aligned reporting)
    # then the source observables (single namespace; referenced by function bodies).
    # A ``Molecules`` observable can only *sum* unit-weight patterns, so a weighted
    # or empty observable is emitted as a function instead (over the per-species
    # probes) — exact, and still referenced by bareword from function bodies.
    obs_as_funcs: list[tuple[str, str]] = []
    obs_lines: list[str] = []
    for o in observables:
        entries = o["entries"]
        if entries and all(float(f) == 1.0 for _, f in entries):
            pats = " ".join(mol_names[int(idx0)] + "()" for idx0, _ in entries)
            obs_lines.append(f"    Molecules {o['name']} {pats}")
        else:
            terms = [f"{_fmt(float(f))}*{sp_obs[int(idx0)]}" for idx0, f in entries]
            obs_as_funcs.append((o["name"], " + ".join(terms) if terms else "0"))

    lines.append("begin observables")
    for i, mn in enumerate(mol_names):
        lines.append(f"    Molecules {sp_obs[i]} {mn}()")
    lines.extend(obs_lines)
    lines.append("end observables")
    lines.append("")

    # functions: weighted/empty observables, then source functions (incl. _vd_
    # volume wrappers) verbatim, then the per-species flux helpers (referencing the
    # source functions), then the per-reaction rate-compensation wrappers and
    # _rate_token's reactant wrappers.
    if functions or wrappers or rxn_rate_funcs or obs_as_funcs or flux_helpers:
        lines.append("begin functions")
        # `name() = expr`, with the `=`: a line without one has its first `=`
        # taken by BNG2.pl as the definition's, the `=` of a `>=`, `<=` or
        # `==` in the expression, so `time() >= 5` was read as `time() > 5`.
        for oname, oexpr in obs_as_funcs:
            lines.append(f"    {oname}() = {oexpr}")
        for f in functions:
            lines.append(f"    {f['name']}() = {_normalize_bngl_expr(f['expression'], symbols)}")
        for hname, hexpr in flux_helpers:
            lines.append(f"    {hname}() = {hexpr}")
        for wname, wexpr in wrappers:
            lines.append(f"    {wname}() = {wexpr}")
        for fn, expr in rxn_rate_funcs:
            lines.append(f"    {fn}() = {expr}")
        lines.append("end functions")
        lines.append("")

    # species — value is the stored initial state (concentration space). A
    # species whose initial condition *is* a parameter — an SBML
    # ``initialAssignment`` naming one, or a compound parameter-only initial
    # condition the loader lowered to a derived ``_ic_<species>`` — is written as
    # that parameter's name (#521, the ``.bngl`` side of #514). BNG2.pl carries
    # the name into its ``.net`` and the reader records the reference, which is
    # what seeds ``∂y(0)/∂p`` for a forward sensitivity; folded to a literal, the
    # sensitivity with respect to that parameter came back identically zero. An
    # amount-valued species in a compartment whose volume is not 1 stores
    # ``amount / V``; the flat ``.net`` has to leave that one as a literal
    # (#517), but this channel can say the division, ``name / V`` — BNG2.pl
    # lifts the expression into a derived ``_InitialConc*`` parameter and the
    # reload reaches the model parameter through it. A reference whose
    # parameter no longer matches the stored state (the state was written after
    # load) keeps the literal — the number is what the caller has — and so does
    # one to a shadow name, which this file does not declare.
    ic_value: dict[int, str] = {}
    divisors = list(core.species_ic_param_ref_divisors)
    # A species an assignment took off its condition keeps its literal where a
    # set_param has since moved the condition onto it (issue #2120).
    superseded = set(core.ic_superseded_species.tolist())
    for k, (sp_i, p_i) in enumerate(core.species_ic_param_refs):
        if not (0 <= p_i < len(params) and 0 <= sp_i < len(init_state)):
            continue
        if sp_i in superseded:
            continue
        pname = params[p_i]["name"]
        if pname in shadow:
            continue
        divisor = divisors[k] if k < len(divisors) else 1.0
        pval = float(params[p_i]["value"])
        stored = float(init_state[sp_i])
        if divisor in (0.0, 1.0):
            if pval == stored:
                ic_value[sp_i] = pname
        elif pval / divisor == stored:
            ic_value[sp_i] = f"{pname} / {_fmt(divisor)}"
    lines.append("begin species")
    for i, s in enumerate(species):
        marker = "$" if s.get("fixed", False) else ""
        val = init_state[i] if i < len(init_state) else 0.0
        value = ic_value.get(i, _fmt(val))
        lines.append(f"    @{species_comp[i]}:{marker}{mol_names[i]}() {value}")
    lines.append("end species")
    lines.append("")

    # reaction rules: fully compartment-qualified ground patterns (one reaction
    # each; transport reactions appear as their volume-scaled consumption/synthesis
    # halves).
    lines.append("begin reaction rules")
    for i, (_label, r) in enumerate(labeled_reactions):
        rs = _pattern_side(r["reactants"], mol_names, species_comp)
        ps = _pattern_side(r["products"], mol_names, species_comp)
        lines.append(f"    {rs} -> {ps} {rxn_rate_tokens[i]}")
    lines.append("end reaction rules")
    lines.append("")
    lines.append("end model")
    block = "\n".join(lines) + "\n"

    # ── actions (SBML events → BNGL protocol, #224 phase 2) ────────────────
    actions = ""
    if protocol is not None and not protocol.is_empty:
        # The model's derived parameters, so a warning follows a change made
        # through one (kd = A0: a species set to kd*2 follows A0).
        actions = "\n" + _actions_block(protocol, mol_names, species_comp, species, derived) + "\n"
    return block, actions


def _derived_parameters(data: dict[str, Any]) -> dict[str, str]:
    """A model's derived parameters, name to expression, from its ``codegen_data``:
    the ones the parameters block writes as an expression, which BNG2.pl
    recomputes when a parameter read there changes. The actions block's warnings
    follow a change through each (issue #1737); :func:`write_bngl` and
    ``omex_to_net`` both take the rule from here, so the two read one rule."""
    return {
        p["name"]: p["expression"]
        for p in data["parameters"]
        if p.get("expression") and not p.get("is_const", True)
    }


def _actions_block(
    protocol: Any,
    mol_names: list[str],
    species_comp: list[str],
    species: list[dict[str, Any]],
    derived: dict[str, str] | None = None,
) -> str:
    """Serialize ``protocol`` to a ``begin actions`` block with ``setConcentration``
    targets translated from codegen species names to ``@comp:Mol()`` patterns.

    ``generate_network`` is prepended so the action sequence materializes the
    network before the ``simulate`` phases run.
    """
    from bngsim.convert._protocol import StateChange, write_bngl_protocol

    name_to_idx = {s["name"]: i for i, s in enumerate(species)}

    def _retarget(step: object) -> object:
        if isinstance(step, StateChange) and step.kind in (
            "set_concentration",
            "add_concentration",
        ):
            idx = name_to_idx.get(step.target or "")
            if idx is not None:
                pattern = f"@{species_comp[idx]}:{mol_names[idx]}()"
                return StateChange(
                    kind=step.kind,
                    target=pattern,
                    value=step.value,
                    value_expr=step.value_expr,
                    evaluated_once=step.evaluated_once,
                )
        return step

    translated = type(protocol)(
        steps=tuple(_retarget(s) for s in protocol.steps),
        source=protocol.source,
        dropped=protocol.dropped,
        lossy=protocol.lossy,
        network_gen=protocol.network_gen,
        generation_step=protocol.generation_step,
        lossy_before_generation=protocol.lossy_before_generation,
        dropped_before_generation=protocol.dropped_before_generation,
    )
    block = write_bngl_protocol(translated, derived=derived)
    if translated.generation_step:
        return block  # it generates the network where the protocol did
    # Materialize the network before simulating (generate_network is a build
    # directive parse_bngl_protocol drops, so the serializer never emits it). Honor the
    # source's call that builds the network verbatim when there is one -- it may hold a
    # finiteness cap (max_stoich / max_agg / max_iter) that keeps a rule-based network
    # finite (lanl/PyBNF #485) -- else prepend the bare default: no source call builds
    # it (SBML/SED-ML, or a .bngl whose network BNG2.pl generates with its defaults).
    # overwrite=>1 is ensured either way, since the network is (re)built into a fresh
    # path each run.
    return block.replace(
        "begin actions\n",
        f"begin actions\n\n{_generate_network_line(protocol.network_gen)}\n",
        1,
    )


def _generate_network_line(network_gen: str | None) -> str:
    """The ``generate_network`` action to materialize the network before simulating.

    ``network_gen`` is the source model's own call, captured verbatim by
    :func:`~bngsim.convert._protocol.parse_bngl_protocol` (carrying any ``max_stoich`` /
    ``max_agg`` / ``max_iter`` cap), or ``None`` when no source call builds the network:
    SBML/SED-ML, or a ``.bngl`` whose network BNG2.pl generates with its defaults.
    The default is the bare ``generate_network({overwrite=>1})``; a captured call is
    honored as-is, with ``overwrite=>1`` ensured because the network is rebuilt into a
    fresh path each run. A call that is not the ``({...})`` hash form (bare/positional)
    falls back to the safe default rather than risk a no-overwrite re-run.
    """
    default = "generate_network({overwrite=>1})"
    if not network_gen:
        return default
    if re.search(r"\boverwrite\s*=>", network_gen, re.IGNORECASE):
        return network_gen
    m = re.match(r"(?is)(generate_network\s*\(\s*\{)(.*?)(\}\s*\)\s*)\Z", network_gen)
    if not m:
        return default
    inner = m.group(2).strip()
    sep = "," if inner else ""
    return f"{m.group(1)}overwrite=>1{sep}{inner}{m.group(3)}".rstrip()


def _pattern_side(indices: list[int], mol_names: list[str], species_comp: list[str]) -> str:
    """Render one side of a reaction rule as compartment-qualified ground patterns.

    An empty side (synthesis / degradation) is BNG's ``0``. Repeated indices
    become repeated patterns (stoichiometry > 1).
    """
    if not indices:
        return "0"
    return " + ".join(f"@{species_comp[i]}:{mol_names[i]}()" for i in indices)
