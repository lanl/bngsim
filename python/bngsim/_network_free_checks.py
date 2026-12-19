"""Checks a BNG XML must pass before a network-free backend is handed it.

Issue #862: NFsim cannot prepare a function that reads ``time()`` and fails at
setup with ``Error preparing function f in class GlobalFunction``, which names
neither the cause nor an alternative. It is refused here, before the backend is
built, naming the functions. The clock is read under either spelling,
``time()`` or a bare ``time``, and both are refused.

RuleMonkey runs such a function since 3.11.0, which integrates a rate that reads
the clock between events (richardposner/RuleMonkey#86), and it runs on absolute
model time (issue #1022). So does a table function indexed by time
(``type="TFUN"`` with a clock ``ctrName``), which keeps its clock in an
attribute while its ``<Expression>`` reads a placeholder. NFsim runs one on
elapsed time, BNG2.pl's simulate_nf semantics, and reads it again at each of
its x values whether or not a reaction fires, which is exact for a step table
(issue #892). Where a linear one ramps between them, NFsim places each firing
where the propensity integrated from the last one reaches an exponential draw
(issue #1179), so neither kind is refused.

A RuleMonkey session uses :func:`clock_readers` to refuse a segment whose labels
are not the clock the model reads.

An Arrhenius (energy-based) rate law is refused on NFsim (issue #854's review).
Upstream fixed the defects it was first refused for (RuleWorld/nfsim#102: an
``RT`` BioNetGen does not apply, one-way and state-change rules), but on
1c45c85 its energy rules still ran at rates BioNetGen does not give, with no
error (RuleWorld/nfsim#183, issue #519). It dropped a rule's own reactant
context and fired a ring-opening rule where it split a complex instead; in an
energy pattern it ignored a free site or the partner's type, dropped a pattern
that names a state, and counted no energy on a molecule with two sites of one
name. Even the plain cooperativity model settled at the wrong equilibrium, and
a ``set_param`` of ``phi``, ``Ea0`` or an energy after ``initialize()`` changed
no rate. The vendored v2.0.2 carries upstream's fix for #183, and
``test_with_the_refusal_lifted_nfsim_reads_these_contexts_as_bng_does`` checks
the cases above it covers; drop this refusal once NFsim agrees with every
network of ``tests/data/nfsim/arrhenius`` and takes such a write
(``scripts/NFSIM_VENDORING.md``). Energy patterns alone change no rate, so only
the rate law is refused. So is a rate-law type
NFsim does not implement: BNG2.pl writes ``Hill`` into the XML, and NFsim drops
such a rule with a message only its captured log holds, so the rule never fires.

A compartment model is refused on NFsim (issues #1067 and #519). The vendored
NFsim carries upstream's fixes for the faults it was first refused for
(RuleWorld/nfsim#106, #108, #109, #110: pattern compartments, volume factors,
created molecules, seed complexes, compartment adjacency and MoveConnected), and
BioNetGen 2.9.4 writes NumberPerQuantityUnit into the XML
(RuleWorld/bionetgen#348), so every case in #1067's table now agrees with
BioNetGen's network. On 1c45c85 NFsim still ran other compartment models wrong
with no error. It read a species-level compartment on a pattern (``@PM:``) as
the compartment of every molecule, so on a complex that spans a membrane it
counted the wrong species, and a rule written with such a prefix on that
complex never fired. Species transport (``@PM:R() -> @EM:R()``) left a bound
partner in the old compartment, and molecule transport moved a molecule bound
to one in a compartment its new one does not touch, where BioNetGen makes no
reaction. It multiplied zero-order synthesis by NumberPerQuantityUnit, which
BioNetGen does not, and gave zero-order synthesis into two compartments one
compartment's volume, where BioNetGen applies none (RuleWorld/nfsim#184,
RuleWorld/nfsim#185). The vendored v2.0.2 carries upstream's fixes for those,
and ``test_with_the_refusal_lifted_nfsim_runs_these_as_bng_does`` checks them.
A narrower envelope kept missing cases before, so every compartment model stays
refused until the lift ``scripts/NFSIM_VENDORING.md`` lists is done.

A local function tagged on a molecule the rule does not change is refused on
both engines where the molecules the rule changes do not fix which molecule the
tag lands on (:func:`context_tags_on_two_molecules`). BioNetGen's network makes
one reaction there, and NFsim and RuleMonkey count one per tagged molecule, so
``A(b!1,s~0).B%x(a!1)`` on an A that carries two B's ran at twice the rate.
RuleMonkey documents that counting as its reading (docs/model_semantics.md).
NFsim reads a tag on a whole pattern (``%x:``) on the pattern's first molecule,
so there that molecule must be fixed too; and it enumerates a pattern from its
first molecule that carries a tag or a change, so an unchanged tagged molecule
written there must fix every changed one.

A local function, or a product of two, read on one reactant beside another the
rule does not change is refused on NFsim where that reactant's pattern may match
one complex twice (:func:`local_functions_beside_a_context_reactant`, issue
#1955). BioNetGen counts a reactant a rule does not change once per complex, and
NFsim on 1c45c85 counted this one once per match (RuleWorld/nfsim#156), so a
homodimer catalyst ran the rule at 2k. The vendored v2.0.2 counts it per
complex (``test_with_the_check_lifted_nfsim_runs_them_as_the_network_does``);
drop this refusal in a change of its own.

A component with two bonds (``A(b!1!2)``), which BioNetGen allows, is refused
on NFsim (:func:`components_with_two_bonds`). NFsim 2.0.1 and 2.0.2 cannot
read one in a species, an observable or a rule pattern: depending on where it
sits they end the host process (with exit code 1), drop the rule with a message
only the log holds, or fail to load the model. They also make no bond where a
rule binds a component that is bound when it fires: one written ``A(b!?)`` or
``A(b!+)`` where it is bound already, where the network gives the component a
second bond, and one bound to a molecule the rule deletes (``DeleteMolecules``),
where the network deletes that molecule and makes the bond. RuleMonkey 3.14.1
refuses such a species or pattern when it reads the XML, stops the run at a
firing that makes a second bond, and runs the deletion.

A rule of two reactants is refused on RuleMonkey where one of them is a pattern
the rule does not change whose molecules no bond of the pattern joins
(``A(s~0) + F().G() -> A(s~1) + F().G()``, :func:`unbonded_context_reactants`).
RuleMonkey 3.14.1 never fires such a rule and says nothing, where BioNetGen's
network and NFsim run it once per complex that holds the pattern. The same
pattern runs where the rule changes it or deletes its whole species, where a
bond of the pattern joins its molecules, and as the only reactant. A rule of
three or more reactants with such a pattern, changed or not, RuleMonkey refuses
itself. Drop this refusal when the vendored RuleMonkey fires every rule of the
refused fixture.

A rate law of two local-function tags (``f(x,y)``, and ``fA(x)*fB(y)``,
which BNG2.pl writes the same way) is not checked here. RuleMonkey 3.14.1
splits one into a factor for each place a tag sits and runs it at the
network's rate, and refuses at load one it cannot split; 3.14.0 ran these at
about half the network's rate, and bngsim refused them then.

A ``traversal_limit`` (NFsim's ``-utl``) below the limit NFsim's command line
sets for the model is refused on NFsim and ``NfsimSession``
(:func:`set_nfsim_traversal_limit`), and so is any limit where it sets none.
After a firing, NFsim looks for the matches it may have changed only within the
limit less one bonds of the molecules it changed, and leaves the rest out of
date, so the counts come out wrong with no error.
"""

from __future__ import annotations

import decimal
import numbers
import operator
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from bngsim._error_codes import pass_argument
from bngsim._exceptions import ArgumentTypeError, BngsimError, ModelError, UsageError

# `time()` or a bare `time`: the engine binds the clock under both spellings.
_TIME_REF = re.compile(r"(?<![A-Za-z0-9_])time(?![A-Za-z0-9_])")

# The counter names RuleMonkey reads as the clock for a table function, checked
# before any parameter or observable of that name (resolve_tfun_counter in
# third_party/rulemonkey/cpp/rulemonkey/simulator.cpp).
_RULEMONKEY_CLOCK_COUNTERS = frozenset({"time", "t", "time()", "t()"})

_BACKENDS = {
    "nfsim": (
        "NFsim (method='nf' / 'nf_reject')",
        "NFsim cannot prepare a function that reads time() and fails at setup",
    ),
}


def _function_elements(root: ET.Element) -> list[ET.Element]:
    return [
        el
        for el in root.iter()
        if el.tag.endswith("Function") and not el.tag.endswith("ListOfFunctions")
    ]


def _functions(xml_path: str | Path) -> list[ET.Element] | None:
    """Every ``<Function>`` element in *xml_path*, or ``None`` when the file
    cannot be parsed: the backend then reports its own parse error, which is
    more specific than anything these checks could say."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (ET.ParseError, OSError):
        return None
    return _function_elements(root)


def _reads_time(func: ET.Element, clock: re.Pattern[str] = _TIME_REF) -> bool:
    return any(expr.tag.endswith("Expression") and clock.search(expr.text or "") for expr in func)


def rulemonkey_symbols(root: ET.Element) -> set[str]:
    """The names RuleMonkey binds in an expression ahead of its clock:
    parameters and functions by id, observables by name (init_eval_layout in
    third_party/rulemonkey/cpp/rulemonkey/engine.cpp)."""
    names: set[str] = set()
    for el in root.iter():
        tag = _local(el.tag)
        if tag in ("Parameter", "Function"):
            names.add(el.get("id", ""))
        elif tag == "Observable":
            names.add(el.get("name", ""))
    return names


def rulemonkey_clock_ref(symbols: set[str]) -> re.Pattern[str]:
    """The clock as RuleMonkey reads it in an expression of a model with these
    *symbols* (init_eval_layout and strip_layout_call_args in engine.cpp, issue
    #87 there): ``time()`` always; a bare or spaced ``time``, and the alias
    ``t`` or ``t()``, unless the model has a symbol of that name, which RuleMonkey
    reads instead. BNG2.pl writes an observable named ``time`` but never the
    alias, which only hand-written XML has."""
    clock = [r"time\(\)"]
    if "time" not in symbols:
        clock.append(r"time(?:\s*\(\s*\))?")
    if "t" not in symbols:
        clock.append(r"t(?:\s*\(\s*\))?")
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{'|'.join(clock)})(?![A-Za-z0-9_(])")


def _indexed_by_time(func: ET.Element) -> bool:
    return (func.get("type") or "").lower() == "tfun" and (
        (func.get("ctrName") or "").strip() in _RULEMONKEY_CLOCK_COUNTERS
    )


def time_reading_functions(xml_path: str | Path) -> list[str]:
    """The ids of the functions in *xml_path* whose expression reads the clock,
    as ``time()`` or as a bare ``time``. Empty when the file cannot be parsed."""
    return [f.get("id", "?") for f in _functions(xml_path) or () if _reads_time(f)]


def time_indexed_table_functions(xml_path: str | Path) -> list[str]:
    """The ids of the table functions in *xml_path* whose counter RuleMonkey
    reads as the clock. Empty when the file cannot be parsed."""
    return [f.get("id", "?") for f in _functions(xml_path) or () if _indexed_by_time(f)]


def clock_readers(xml_path: str | Path) -> list[str]:
    """The ids of the functions in *xml_path* that read the clock as RuleMonkey
    does (:func:`rulemonkey_clock_ref`), or through a table indexed by time.
    Empty when the file cannot be parsed."""
    return rulemonkey_clock(xml_path)[0]


def rulemonkey_clock(xml_path: str | Path) -> tuple[list[str], list[str]]:
    """:func:`clock_readers` of *xml_path*, and the ids of those that are
    tables indexed by time, from one parse."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (ET.ParseError, OSError):
        return [], []
    clock = rulemonkey_clock_ref(rulemonkey_symbols(root))
    functions = _function_elements(root)
    return (
        [f.get("id", "?") for f in functions if _reads_time(f, clock) or _indexed_by_time(f)],
        [f.get("id", "?") for f in functions if _indexed_by_time(f)],
    )


# The rate-law types the vendored NFsim implements (NFinput.cpp,
# initReactionRulePermutation). BNG2.pl writes three more: Arrhenius, refused
# below for its own reasons; Sat, which NFsim refuses at load; and Hill, which
# NFsim announces only in a log bngsim captures and then drops the rule, so it
# never fires. An unknown type takes the same path as Hill.
_NFSIM_RATE_LAWS = frozenset({"Ele", "Function", "FunctionProduct", "MM"})


def _rate_law_functions(xml_path: str | Path) -> list[tuple[str, str, str]]:
    """``(rule name, rate-law type, rate-law name attribute)`` for every rule."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (ET.ParseError, OSError):
        return []
    return [
        (rule.get("name") or rule.get("id") or "?", law.get("type") or "", law.get("name") or "")
        for rule in root.iter()
        if rule.tag.endswith("ReactionRule")
        for law in rule
        if law.tag.endswith("RateLaw")
    ]


def _rate_laws(xml_path: str | Path) -> list[tuple[str, str]]:
    """``(rule name, rate-law type)`` for every reaction rule in *xml_path*.
    Empty when the file cannot be parsed."""
    return [(rule, kind) for rule, kind, _ in _rate_law_functions(xml_path)]


def arrhenius_rules(xml_path: str | Path) -> list[str]:
    """The names of the reaction rules in *xml_path* whose rate law is
    ``Arrhenius``. Empty when the file cannot be parsed."""
    return [name for name, kind in _rate_laws(xml_path) if kind == "Arrhenius"]


def nfsim_unimplemented_rate_laws(xml_path: str | Path) -> list[tuple[str, str]]:
    """``(rule name, rate-law type)`` for each rule whose rate law the vendored
    NFsim does not implement, Arrhenius aside. Empty when the file cannot be parsed."""
    return [
        (name, kind)
        for name, kind in _rate_laws(xml_path)
        if kind != "Arrhenius" and kind not in _NFSIM_RATE_LAWS
    ]


def _truthy_flag(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true")


def _bondable_sites(root: ET.Element) -> tuple[dict[str, set[str]], dict[str, dict[str, int]]]:
    """``(bondable, counts)``: for each molecule type, the names of its
    components some bond in the model touches (one in a seed species or a
    pattern, or one a rule adds), and the most components of each name any one
    molecule of the type lists."""
    owner: dict[str, tuple[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    for mol in root.iter():
        if _local(mol.tag) != "Molecule" or not mol.get("name"):
            continue
        mtype = mol.get("name") or ""
        seen: dict[str, int] = {}
        for lst in _children(mol, "ListOfComponents"):
            for comp in _children(lst, "Component"):
                name = comp.get("name") or ""
                seen[name] = seen.get(name, 0) + 1
                if comp.get("id"):
                    owner[comp.get("id") or ""] = (mtype, name)
        most = counts.setdefault(mtype, {})
        for name, n in seen.items():
            most[name] = max(most.get(name, 0), n)
    bondable: dict[str, set[str]] = {}
    for el in root.iter():
        if _local(el.tag) in ("Bond", "AddBond"):
            for site in (el.get("site1"), el.get("site2")):
                if site in owner:
                    mtype, name = owner[site]
                    bondable.setdefault(mtype, set()).add(name)
    return bondable, counts


def _a_complex_of_its_own(
    molecule: ET.Element, bondable: dict[str, set[str]], counts: dict[str, dict[str, int]]
) -> bool:
    """Whether a one-molecule pattern only ever matches a molecule bound to
    nothing: it lists free (``numberOfBonds="0"``) every component of its type
    that some bond touches, as many of each as a molecule of the type has. A type
    no bond touches is always a complex of its own."""
    mtype = molecule.get("name") or ""
    free: dict[str, int] = {}
    for lst in _children(molecule, "ListOfComponents"):
        for comp in _children(lst, "Component"):
            if comp.get("numberOfBonds") == "0":
                name = comp.get("name") or ""
                free[name] = free.get(name, 0) + 1
    most = counts.get(mtype, {})
    return all(free.get(name, 0) >= most.get(name, 1) for name in bondable.get(mtype, set()))


def _two_matches_on_one_molecule(molecule: ET.Element, counts: dict[str, dict[str, int]]) -> bool:
    """Whether one molecule can match a pattern molecule twice, at different
    copies of a component its type repeats: the pattern names fewer copies than a
    molecule has (``S(p~u)`` on ``S(p,p)``: ``S(p~u,p~u)`` matches at either p),
    or names them all but not all alike (``S(p~u,p)``). One that names every copy
    alike (``S(p~u,p~u)``) matches a molecule once."""
    most = counts.get(molecule.get("name") or "", {})
    named: dict[str, list[tuple[str | None, str | None]]] = {}
    for lst in _children(molecule, "ListOfComponents"):
        for comp in _children(lst, "Component"):
            named.setdefault(comp.get("name") or "", []).append(
                (comp.get("state"), comp.get("numberOfBonds"))
            )
    return any(
        most.get(name, 1) > 1 and (len(copies) < most[name] or len(set(copies)) > 1)
        for name, copies in named.items()
    )


def _per_complex_reactants(
    root: ET.Element, *, matches_in_one_molecule: bool = False
) -> list[tuple[ET.Element, ET.Element, str]]:
    """``(rule, reactant pattern, kind)`` for each reactant BioNetGen counts once
    per complex, ``kind`` ``"deleted"`` (the rule deletes its whole complex, no
    DeleteMolecules) or ``"MatchOnce"``, where that complex may hold two matches
    of the pattern: any pattern but one molecule that is a complex of its own
    (:func:`_a_complex_of_its_own`). With *matches_in_one_molecule*, also one
    such molecule that one molecule can match twice
    (:func:`_two_matches_on_one_molecule`).

    NFsim counts such a reactant once per match and thins it back to once per
    complex as the rule fires (issue #1525)."""
    bondable, counts = _bondable_sites(root)
    out = []
    for rule in root.iter():
        if _local(rule.tag) != "ReactionRule":
            continue
        deleted = {
            op.get("id")
            for ops in _children(rule, "ListOfOperations")
            for op in _children(ops, "Delete")
            if op.get("DeleteMolecules", "0") in ("0", "")
        }
        rule_once = _truthy_flag(rule.get("matchOnce"))
        for lst in _children(rule, "ListOfReactantPatterns"):
            for pattern in _children(lst, "ReactantPattern"):
                if pattern.get("id") in deleted:
                    kind = "deleted"
                elif rule_once or _truthy_flag(pattern.get("matchOnce")):
                    kind = "MatchOnce"
                else:
                    continue
                molecules = [
                    m
                    for ml in _children(pattern, "ListOfMolecules")
                    for m in _children(ml, "Molecule")
                ]
                if (
                    len(molecules) == 1
                    and _a_complex_of_its_own(molecules[0], bondable, counts)
                    and not (
                        matches_in_one_molecule
                        and _two_matches_on_one_molecule(molecules[0], counts)
                    )
                ):
                    continue
                out.append((rule, pattern, kind))
    return out


def _parse(xml_path: str | Path) -> ET.Element | None:
    try:
        return ET.parse(str(xml_path)).getroot()
    except (ET.ParseError, OSError):
        return None


def _rule_name(rule: ET.Element) -> str:
    return rule.get("name") or rule.get("id") or "?"


def _unique(names: list[str]) -> list[str]:
    return list(dict.fromkeys(names))


def mm_rules_counted_per_complex(xml_path: str | Path) -> list[str]:
    """The names of the Michaelis-Menten rules in *xml_path* with a reactant
    counted once per complex whose complex may hold two matches
    (:func:`_per_complex_reactants`). The law is not linear in its counts, so a
    complex holding two matches enters the total twice and no thinning undoes
    that; NFsim stops the run where it picks one (issue #519). Two matches on one
    molecule count: ``{MatchOnce}S(p~u)`` on ``S(p~u,p~u)``, but not
    ``{MatchOnce}S(p~u,p~u)``, which names both p. Empty when the file cannot be
    parsed."""
    root = _parse(xml_path)
    if root is None:
        return []
    return _unique(
        [
            _rule_name(rule)
            for rule, _, _ in _per_complex_reactants(root, matches_in_one_molecule=True)
            if any(law.get("type") == "MM" for law in _children(rule, "RateLaw"))
        ]
    )


def local_functions_on_one_match(xml_path: str | Path) -> list[str]:
    """The names of the rules in *xml_path* whose local-function rate reads one
    molecule (``A%x()``) of a reactant counted once per complex whose complex may
    hold two matches. The value can differ between the matches in a complex:
    BioNetGen's network takes it at its first embedding, and NFsim, thinning the
    matches to one, at their mean (issue #1525). One read on the whole species
    (``%x:A()``) has a single value per complex. Empty when the file cannot be
    parsed."""
    root = _parse(xml_path)
    if root is None:
        return []
    out = []
    for rule, pattern, _ in _per_complex_reactants(root):
        prefix = f"{pattern.get('id')}_M"
        for law in _children(rule, "RateLaw"):
            for args in _children(law, "ListOfArguments"):
                for arg in _children(args, "Argument"):
                    if (arg.get("value") or "").startswith(prefix):
                        out.append(_rule_name(rule))
    return _unique(out)


def _matches_a_complex_once(
    pattern: ET.Element, bondable: dict[str, set[str]], counts: dict[str, dict[str, int]]
) -> bool:
    """Whether *pattern* matches no complex twice, read off the pattern and the
    molecule types alone: it is the whole of the complex it matches, and no two
    of its parts can change places.

    The whole: every molecule lists each component of its type that some bond
    touches, free (``numberOfBonds="0"``) or on a bond to another molecule of
    the pattern. A site left out, or bound to anything (``!+``, ``!?``), lets
    the complex hold more than the pattern, and a second match with it.

    No two parts change places: the molecules are of different types, and no
    type has two components of one name. Two molecules of one type match the
    two ways round, and so do two components of one name."""
    molecules = [
        m for ml in _children(pattern, "ListOfMolecules") for m in _children(ml, "Molecule")
    ]
    types = [m.get("name") or "" for m in molecules]
    if not molecules or len(set(types)) != len(types):
        return False
    bonded = {
        bond.get(end) or ""
        for bl in _children(pattern, "ListOfBonds")
        for bond in _children(bl, "Bond")
        for end in ("site1", "site2")
    }
    for mol, mtype in zip(molecules, types, strict=True):
        if any(n > 1 for n in counts.get(mtype, {}).values()):
            return False
        placed = set()
        for lst in _children(mol, "ListOfComponents"):
            for comp in _children(lst, "Component"):
                if comp.get("numberOfBonds") == "0" or (comp.get("id") or "") in bonded:
                    placed.add(comp.get("name") or "")
        if not bondable.get(mtype, set()) <= placed:
            return False
    return True


def _local_function_reads(rule: ET.Element) -> set[str]:
    """The ids a ``Function`` or ``FunctionProduct`` rate law of *rule* is read
    on: a reactant pattern (``%x:A()``) or a molecule of one (``A%x()``). BNG2.pl
    writes a function's tags in ``ListOfArguments`` and a product's in
    ``ListOfArguments1`` and ``ListOfArguments2``. Empty for a function of no
    argument, which is one value for the whole system."""
    return {
        arg.get("value") or ""
        for law in _children(rule, "RateLaw")
        if (law.get("type") or "").startswith("Function")
        for args in law
        if _local(args.tag).startswith("ListOfArguments")
        for arg in _children(args, "Argument")
        if arg.get("value")
    }


def local_functions_beside_a_context_reactant(xml_path: str | Path) -> list[str]:
    """The names of the rules in *xml_path* whose rate is a local function read
    on one reactant, beside another reactant the rule does not change whose
    pattern may match one complex twice (not :func:`_matches_a_complex_once`).

    BioNetGen counts a reactant a rule does not change once per complex. NFsim
    does too on an elementary rule, and on a local-function rule for the reactant
    the function is read on. On 1c45c85 the reactant beside it was counted once
    per match (RuleWorld/nfsim#156, fixed in v2.0.2), so ``%x:A(s~0) +
    E(d!1).E(d!1) -> A(s~1) + E(d!1).E(d!1) f(x)`` ran at 2k on homodimers and
    at 3k on a ring of three. So did a product of two local functions beside a
    third reactant. Empty when the file cannot be parsed."""
    root = _parse(xml_path)
    if root is None:
        return []
    bondable, counts = _bondable_sites(root)
    out = []
    for rule in root.iter():
        if _local(rule.tag) != "ReactionRule":
            continue
        patterns = [
            pattern
            for lst in _children(rule, "ListOfReactantPatterns")
            for pattern in _children(lst, "ReactantPattern")
        ]
        reads = _local_function_reads(rule)
        read_on = [p for p in patterns if _names(reads, p.get("id") or "")]
        if not read_on:
            continue
        operated = _operated_ids(rule)
        for pattern in patterns:
            if any(pattern is r for r in read_on) or _names(operated, pattern.get("id") or ""):
                continue
            if not _matches_a_complex_once(pattern, bondable, counts):
                out.append(_rule_name(rule))
    return _unique(out)


def refuse_nfsim_rate_laws(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* has a rule NFsim would run wrong or
    not at all: an Arrhenius rate law (RuleWorld/nfsim#183), a type NFsim does
    not implement, a reactant counted once per complex whose complex may hold
    two matches of its pattern, under a Michaelis-Menten law or a local function
    read on one molecule (issue #1525), or a local function read on one reactant
    beside an unchanged one that may match a complex twice (issue #1955)."""
    arrhenius = arrhenius_rules(xml_path)
    other = nfsim_unimplemented_rate_laws(xml_path)
    mm_per_complex = mm_rules_counted_per_complex(xml_path)
    one_match = local_functions_on_one_match(xml_path)
    beside = local_functions_beside_a_context_reactant(xml_path)
    if not arrhenius and not other and not mm_per_complex and not one_match and not beside:
        return
    label, _ = _BACKENDS["nfsim"]
    parts = []
    if arrhenius:
        parts.append(
            "Arrhenius (energy-based) rate laws: rules "
            + ", ".join(f"'{n}'" for n in arrhenius)
            + ". NFsim's expansion of energy rules gives rates BioNetGen does not, with "
            "no error: it drops a rule's own reactant context, fires a ring-opening rule "
            "where it splits a complex instead, ignores a free site or the partner's type "
            "in an energy pattern, drops a pattern that names a state, counts no energy "
            "on a molecule with two sites of one name, and ignores a set_param() of phi, "
            "Ea0 or an energy after initialize(). method='rm' runs "
            "most energy rules at BioNetGen's rates"
        )
    if other:
        parts.append(
            "rate laws NFsim does not implement: "
            + ", ".join(f"rule '{n}' ({kind or 'no type'})" for n, kind in other)
            + ". NFsim implements Ele, MM and function rate laws, and drops a rule of "
            "any other type without an error (Hill) or stops the load (Sat)"
        )
    if mm_per_complex:
        parts.append(
            "Michaelis-Menten rules with a reactant counted once per complex (a whole "
            "complex the rule deletes, or MatchOnce) whose complex may hold two matches "
            "of its pattern: rules "
            + ", ".join(f"'{n}'" for n in mm_per_complex)
            + ". NFsim counts each match, so such a complex enters the law's total "
            "once per match, where BioNetGen counts it once; the law is not linear in "
            "that total, so it cannot be corrected as the rule fires. A "
            "reactant of one molecule whose bond sites the pattern lists free runs, "
            "unless one molecule can match it twice: it names fewer copies of a "
            "component than the molecule has, or names them all but not all alike"
        )
    if one_match:
        parts.append(
            "local functions read on one molecule of a reactant counted once per complex "
            "(a whole complex the rule deletes, or MatchOnce) whose complex may hold two "
            "matches: rules "
            + ", ".join(f"'{n}'" for n in one_match)
            + ". The value can differ between the matches in a complex, and BioNetGen "
            "takes it at its first embedding where NFsim would take their mean. A function "
            "read on the whole species (%x: before the pattern) runs"
        )
    if beside:
        parts.append(
            "local functions read on one reactant beside another the rule does not "
            "change, whose pattern may match one complex twice: rules "
            + ", ".join(f"'{n}'" for n in beside)
            + ". BioNetGen counts that reactant once per complex, and NFsim, under a "
            "local function read on another reactant, once per match, so the rule runs "
            "that many times too fast. A reactant written as its whole complex, with "
            "molecules of different types and every bond site listed, runs; so does the "
            "function read on that reactant, and an elementary rate"
        )
    raise ModelError(
        f"{label} cannot run a model with {'; and with '.join(parts)}. Simulate it with "
        "method='ode' or method='ssa' on the network BNG2.pl generates."
    )


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def compartments(xml_path: str | Path) -> list[str]:
    """The ids of the compartments *xml_path* declares. Empty when the file
    cannot be parsed."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except (ET.ParseError, OSError):
        return []
    return [
        c.get("id") or "?"
        for lst in root.iter()
        if _local(lst.tag) == "ListOfCompartments"
        for c in lst
        if _local(c.tag).lower() == "compartment"
    ]


def fixed_species(xml_path: str | Path) -> dict[str, str]:
    """The fixed (``$``) seed species of *xml_path*: each one's ``<Species
    id=>``, and its name without the ``$``. Empty when the file cannot be
    parsed."""
    root = _parse(xml_path)
    if root is None:
        return {}
    return {
        sp.get("id") or "": (sp.get("name") or "").lstrip("$")
        for lst in root.iter()
        if _local(lst.tag) == "ListOfSpecies"
        for sp in _children(lst, "Species")
        if _truthy_flag(sp.get("Fixed"))
    }


def refuse_rulemonkey_compartments(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* declares compartments.

    RuleMonkey does not scale rates by compartment volume or keep molecules in
    their compartments. Up to 3.13.0 its own load-time check looked for
    ``<Compartment>`` where BNG2 writes ``<compartment>``, so it ran such a
    model with the wrong rates and no error (issue #1022). 3.14.0 refuses it at
    load too; this check stays so that the refusal is a ModelError that names
    the compartments.
    """
    found = compartments(xml_path)
    if not found:
        return
    raise ModelError(
        "RuleMonkey (method='rm' / 'nf_exact') cannot run a model with compartments: "
        + ", ".join(f"'{n}'" for n in found)
        + ". It does not scale rates by compartment volume or keep molecules in their "
        "compartments, so the rates would be wrong. Simulate it with method='ode' or "
        "method='ssa' on the generated network."
    )


def _joined_by_its_bonds(pattern: ET.Element) -> bool:
    """Whether the bonds *pattern* names join its molecules into one piece. A
    site bound to anything (``!+``) is no bond of the pattern."""
    molecules = [
        m for ml in _children(pattern, "ListOfMolecules") for m in _children(ml, "Molecule")
    ]
    owner = {}
    for index, mol in enumerate(molecules):
        for el in mol.iter():
            if el.get("id"):
                owner[el.get("id")] = index
    count = len(molecules)
    piece = list(range(count))

    def find(i: int) -> int:
        while piece[i] != i:
            i = piece[i]
        return i

    for bl in _children(pattern, "ListOfBonds"):
        for bond in _children(bl, "Bond"):
            ends = [owner.get(bond.get(end) or "") for end in ("site1", "site2")]
            if ends[0] is not None and ends[1] is not None:
                piece[find(ends[0])] = find(ends[1])
    return len({find(i) for i in range(count)}) <= 1


def unbonded_context_reactants(xml_path: str | Path) -> list[str]:
    """The names of the rules in *xml_path* with two reactants, one of them a
    pattern the rule does not change whose molecules no bond of the pattern
    joins: ``F().G()``, ``F(d!+).G()``, or two bonded pairs with a dot between
    them. RuleMonkey 3.14.1 never fires such a rule. One reactant runs, and with
    three or more RuleMonkey refuses a pattern in pieces itself. Empty when the
    file cannot be parsed."""
    root = _parse(xml_path)
    if root is None:
        return []
    out = []
    for rule in root.iter():
        if _local(rule.tag) != "ReactionRule":
            continue
        patterns = [
            pattern
            for lst in _children(rule, "ListOfReactantPatterns")
            for pattern in _children(lst, "ReactantPattern")
        ]
        if len(patterns) != 2:
            continue
        operated = _operated_ids(rule)
        if any(
            not _names(operated, pattern.get("id") or "") and not _joined_by_its_bonds(pattern)
            for pattern in patterns
        ):
            out.append(_rule_name(rule))
    return _unique(out)


def refuse_rulemonkey_unbonded_context(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* has a rule RuleMonkey would never
    fire (:func:`unbonded_context_reactants`)."""
    found = unbonded_context_reactants(xml_path)
    if not found:
        return
    raise ModelError(
        "RuleMonkey (method='rm' / 'nf_exact') cannot run a rule of two reactants where "
        "one is a pattern the rule does not change whose molecules no bond of the pattern "
        "joins, such as F().G(): rules "
        + ", ".join(f"'{n}'" for n in found)
        + ". RuleMonkey never fires such a rule, where BioNetGen runs it once per complex "
        "that holds the pattern. The rule as written runs on method='nf', 'ode' or 'ssa'. "
        "A bond written between the molecules (F(d!1).G(d!1)) runs on RuleMonkey, and is "
        "the same rule only where that bond is the one way the molecules are joined."
    )


def refuse_nfsim_compartments(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* declares compartments. NFsim only:
    it still runs compartment models wrong in ways a narrower check kept missing
    (issue #519)."""
    comps = compartments(xml_path)
    if not comps:
        return
    label, _ = _BACKENDS["nfsim"]
    raise ModelError(
        f"{label} cannot run a compartment model (compartments "
        + ", ".join(f"'{c}'" for c in comps)
        + "). NFsim still runs such models wrong without an error: it reads a "
        "species-level compartment on a pattern (@PM:L().R()) as the compartment of "
        "every molecule, so on a complex that spans a membrane it counts the wrong "
        "species, and a rule written with such a prefix on that complex never fires; "
        "species transport (@PM:R() -> @EM:R()) leaves a bound partner in the old "
        "compartment; molecule transport moves a molecule bound to one in a compartment "
        "its new one does not touch, where BioNetGen makes no reaction; it multiplies "
        "zero-order synthesis by NumberPerQuantityUnit, which BioNetGen does not; and it "
        "gives zero-order synthesis into two compartments one compartment's volume, "
        "where BioNetGen applies none. "
        "Simulate the network BNG2.pl generates with method='ode' or method='ssa'."
    )


def refuse_time_dependent_rate_laws(xml_path: str | Path, backend: str) -> None:
    """Raise :class:`ModelError` if *xml_path* has a function reading the clock.

    *backend* is ``"nfsim"``, the one network-free backend that cannot run one.
    """
    reads = time_reading_functions(xml_path)
    if not reads:
        return
    label, why = _BACKENDS[backend]
    raise ModelError(
        f"{label} cannot run a model whose functions read time(): "
        + ", ".join(f"'{n}'" for n in reads)
        + f". {why}. Simulate it with method='rm', or with method='ode' or "
        "method='ssa' on the generated network, which read time() as the model "
        "time."
    )


_TAG_ENGINES = {
    "nfsim": ("NFsim (method='nf' / 'nf_reject')", "NFsim"),
    "rulemonkey": ("RuleMonkey (method='rm' / 'nf_exact')", "RuleMonkey"),
}


def _declared_components(root: ET.Element) -> dict[str, dict[str, int]]:
    """For each molecule type, how many components of each name it declares."""
    out: dict[str, dict[str, int]] = {}
    for mt in root.iter():
        if _local(mt.tag) != "MoleculeType" or not mt.get("id"):
            continue
        seen = out.setdefault(mt.get("id") or "", {})
        for lst in _children(mt, "ListOfComponentTypes"):
            for ct in _children(lst, "ComponentType"):
                name = ct.get("id") or ""
                seen[name] = seen.get(name, 0) + 1
    return out


def _operated_ids(rule: ET.Element) -> set[str]:
    """Every id an operation of *rule* names: patterns, molecules, components."""
    return {
        value
        for ops in _children(rule, "ListOfOperations")
        for op in ops.iter()
        for value in op.attrib.values()
    }


def _names(ids: set[str], eid: str) -> bool:
    """Whether *ids* holds *eid* or an id inside it (``<eid>_...``)."""
    return any(v == eid or v.startswith(eid + "_") for v in ids)


def _fixed_molecules(
    pattern: ET.Element,
    molecules: dict[str, ET.Element],
    seeds: set[str],
    declared: dict[str, dict[str, int]],
    known: set[str],
) -> set[str]:
    """The molecules of *pattern* whose match is fixed once the *seeds*' matches
    and the matches of the components in *known* are.

    A component's match is fixed when it is in *known*, when its bond partner's
    is, or when its molecule's is and the pattern lists every copy of its name
    on that molecule, all but this one free (``numberOfBonds="0"``) or fixed; a
    component its molecule type does not declare is never fixed that way. A
    molecule's match is fixed when it is a seed or one of its components' is."""
    owner: dict[str, str] = {}
    copies: dict[str, dict[str, list[str]]] = {}  # molecule -> name -> its listed copies
    free: set[str] = set()
    for mid, mol in molecules.items():
        copies[mid] = {}
        for cl in _children(mol, "ListOfComponents"):
            for comp in _children(cl, "Component"):
                cid = comp.get("id") or ""
                owner[cid] = mid
                copies[mid].setdefault(comp.get("name") or "", []).append(cid)
                if comp.get("numberOfBonds") == "0":
                    free.add(cid)
    partner: dict[str, str] = {}
    for bl in _children(pattern, "ListOfBonds"):
        for bond in _children(bl, "Bond"):
            one, two = (bond.get(s) or "" for s in ("site1", "site2"))
            if one in owner and two in owner:
                partner[one], partner[two] = two, one
    fixed, comps = set(seeds), {c for c in owner if c in known}
    grew = True
    while grew:
        size = (len(fixed), len(comps))
        comps |= {partner[c] for c in comps if c in partner}
        fixed |= {owner[c] for c in comps}
        for mid in fixed:
            types = declared.get(molecules[mid].get("name") or "", {})
            for name, ids in copies[mid].items():
                open_ = [c for c in ids if c not in free and c not in comps]
                declared_n = types.get(name)  # unknown: never fixed this way
                if len(open_) == 1 and declared_n is not None and len(ids) >= declared_n:
                    comps.add(open_[0])
        grew = (len(fixed), len(comps)) != size
    return fixed


def _rate_law_tags(rule: ET.Element) -> list[tuple[str, str]]:
    """``(tag, id it is on)`` for each local-function argument of *rule*'s rate
    law. A FunctionProduct writes its two lists as ``ListOfArguments1`` and
    ``ListOfArguments2``."""
    return [
        (arg.get("id") or "?", arg.get("value") or "")
        for law in _children(rule, "RateLaw")
        for args in law
        if _local(args.tag).startswith("ListOfArguments")
        for arg in _children(args, "Argument")
    ]


def context_tags_on_two_molecules(
    xml_path: str | Path, backend: str
) -> list[tuple[str, str, str, bool, bool]]:
    """``(rule name, tag, molecule type, whole pattern, written ahead)`` for each
    local-function tag that *backend* (``"nfsim"`` or ``"rulemonkey"``) counts
    or prices otherwise than BioNetGen's network. Empty when the file cannot be
    parsed.

    BioNetGen's network makes one reaction for each place a rule acts (the
    molecules and components it changes), however many ways the rest of the
    pattern matches there, and prices it at the tag of the first match. NFsim
    and RuleMonkey count each molecule the tag can land on, so
    ``A(b!1,s~0).B%x(a!1)`` acts twice on ``A(b!1,b!2,s~0).B(a!1).B(a!2)``: 630
    against the network's 393.5 in 1,000 such complexes at k = 1 and t = 0.5.
    So a tag on a molecule the rule does not change, in a reactant pattern it
    does change, is reported unless the changed molecules fix it
    (:func:`_fixed_molecules`, from the changed molecules and the components
    the rule operates on). That passes a single component (``A(c!1,s~0).B%x(a!1)``),
    the other copies listed free (``A(b!1,b,s~0).B%x(a!1)``), and the other
    copy in a bond the rule breaks (``R%x(s!1).L(s!1,s!2).T(s!2)``), and reports
    a bond from a component declared twice, a molecule joined only by ``.``, a
    wildcard bond. A tag in a reactant the rule does not change is counted once
    per complex by both engines and is not reported.

    A tag on a whole pattern (``%x:``) reads one value per complex, and
    RuleMonkey counts it once per place. NFsim keeps only a pattern's first
    molecule as its template (NFinput.cpp, "only the first reactant molecule is
    sent back as a template") and reads the tag there, so for ``"nfsim"`` that
    first molecule must be fixed too (*whole pattern* true):
    ``%x:B(a!1).A(b!1,s~0)`` ran at 633 where the network gives 393.5.

    NFsim also enumerates a pattern from its first molecule that carries a tag
    or a change. Where that molecule is one the rule does not change, it finds
    one place where the changed molecules sit behind a doubled component further
    on: ``A%x(c!1).D(a!1,b!2).B(a!2,s~0)`` on an A whose D holds two B's changed
    246 B's where the network changes 393.5. So for ``"nfsim"`` such a molecule
    must fix every changed one, counting its own components as fixed, since
    NFsim tries each of them (*written ahead* true):
    ``H%x(b!1).Q(a!1,s~0)`` on an H that holds two Q's on its doubled b runs as
    the network does."""
    root = _parse(xml_path)
    if root is None:
        return []
    declared = _declared_components(root)
    out: list[tuple[str, str, str, bool, bool]] = []
    for rule in root.iter():
        if _local(rule.tag) != "ReactionRule":
            continue
        operated = _operated_ids(rule)
        tags = _rate_law_tags(rule)
        for lst in _children(rule, "ListOfReactantPatterns"):
            for pattern in _children(lst, "ReactantPattern"):
                pid = pattern.get("id") or ""
                molecules = {
                    m.get("id") or "": m
                    for ml in _children(pattern, "ListOfMolecules")
                    for m in _children(ml, "Molecule")
                }
                tagged = [(tag, mid, False) for tag, mid in tags if mid in molecules]
                if backend == "nfsim" and molecules:  # NFsim's template: the first molecule
                    first = next(iter(molecules))
                    tagged += [(tag, first, True) for tag, value in tags if value == pid]
                if not tagged or not _names(operated, pid):
                    continue
                if pid in operated:  # the rule acts on the whole complex
                    changed = set(molecules)
                else:
                    changed = {mid for mid in molecules if _names(operated, mid)}
                fixed = _fixed_molecules(pattern, molecules, changed, declared, operated)
                head = next(
                    (m for m in molecules if m in changed or any(m == t for _, t, _ in tagged)),
                    None,
                )
                for tag, mid, whole in tagged:
                    name = molecules[mid].get("name") or "?"
                    if mid not in fixed:
                        out.append((_rule_name(rule), tag, name, whole, False))
                    elif backend == "nfsim" and mid == head and mid not in changed:
                        own = {
                            c.get("id") or ""
                            for cl in _children(molecules[mid], "ListOfComponents")
                            for c in _children(cl, "Component")
                        }
                        if not changed <= _fixed_molecules(
                            pattern, molecules, {mid}, declared, own
                        ):
                            out.append((_rule_name(rule), tag, name, whole, True))
    return list(dict.fromkeys(out))


def refuse_context_tags(xml_path: str | Path, backend: str) -> None:
    """Raise :class:`ModelError` if *xml_path* has a rule
    :func:`context_tags_on_two_molecules` reports for *backend*, ``"nfsim"`` or
    ``"rulemonkey"``."""
    found = context_tags_on_two_molecules(xml_path, backend)
    if not found:
        return
    label, engine = _TAG_ENGINES[backend]

    def item(r: str, t: str, m: str, whole: bool, ahead: bool) -> str:
        what = f"%{t}: on a pattern whose first molecule is {m}" if whole else f"{m}%{t}"
        return f"rule '{r}' ({what}" + (
            ", written ahead of the molecules it changes)" if ahead else ")"
        )

    nfsim = (
        " NFsim reads a tag on a whole pattern (%x:) on the pattern's first molecule, and "
        "enumerates a pattern from its first molecule that carries a tag or a change; "
        "where that molecule is one the rule does not change, it must fix every changed "
        "one in the same way. Writing a changed molecule first does both."
        if any(whole or ahead for *_, whole, ahead in found)
        else ""
    )
    whole_pattern = " or on a whole pattern" if any(w for *_, w, _ in found) else ""
    raise ModelError(
        f"{label} cannot run a rule whose rate law is a local function tagged on a "
        f"molecule the rule does not change{whole_pattern}, where it counts or prices the "
        "places the rule acts otherwise than BioNetGen's network: "
        + ", ".join(item(*f) for f in found)
        + f". The network makes one reaction for each place such a rule acts and prices "
        f"it at one match of the tag; {engine} counts and prices each match, so the rule "
        "runs at the wrong rate where the molecules the rule changes do not fix the tagged "
        "one. The tag is fixed when a chain of the pattern's bonds reaches the tagged "
        "molecule from a changed one, each bond leaving a component its molecule type "
        "declares once, a component the rule changes, or one whose other copies the "
        f"pattern lists free or fixes in the same way.{nfsim} Rewrite the pattern that "
        "way, or simulate the model with method='ode' or method='ssa' on the network "
        "BNG2.pl generates."
    )


def _two_bond_ends(el: ET.Element) -> list[str]:
    """The ids of the components that two or more bonds in *el* end on."""
    ends: dict[str, int] = {}
    for bond in el.iter():
        if _local(bond.tag) == "Bond":
            for site in (bond.get("site1") or "", bond.get("site2") or ""):
                ends[site] = ends.get(site, 0) + 1
    return [site for site, n in ends.items() if n > 1]


def components_with_two_bonds(xml_path: str | Path) -> list[str]:
    """Each place in *xml_path* that gives one component two or more bonds
    (``A(b!1!2)``), or makes a bond at a component that is bound when the rule
    fires: a species, an observable pattern, a rule pattern, a rule that makes
    a bond at a reactant component written bound (``A(b!+)``, which BNG2.pl
    2.9.5 will not write but other XML may hold) or as either (``A(b!?)``),
    where BioNetGen's network gives the component a second bond if it is bound
    already, and a rule that makes a bond at a reactant
    component bound to a molecule the rule deletes (``DeleteMolecules``).
    Empty when the file cannot be parsed."""
    root = _parse(xml_path)
    if root is None:
        return []
    found: list[str] = []
    for el in root.iter():
        tag = _local(el.tag)
        if tag == "Species" and _two_bond_ends(el):
            found.append(f"species {el.get('name') or el.get('id') or '?'}")
        elif tag == "Observable" and _two_bond_ends(el):
            found.append(f"observable '{el.get('name') or el.get('id') or '?'}'")
        elif tag == "ReactionRule":
            found += [f"rule '{_rule_name(el)}', which {what}" for what in _two_bond_rule(el)]
    return _unique(found)


def _two_bond_rule(rule: ET.Element) -> list[str]:
    """How *rule* gives one component two bonds, or makes a bond where one is,
    for :func:`components_with_two_bonds`."""
    out: list[str] = []
    written: dict[str, str] = {}
    text_of: dict[str, str] = {}
    molecule_of: dict[str, tuple[str, str]] = {}
    partners: dict[str, list[str]] = {}
    for kind in ("Reactant", "Product"):
        for lst in _children(rule, f"ListOf{kind}Patterns"):
            for pattern in _children(lst, f"{kind}Pattern"):
                doubled = set(_two_bond_ends(pattern))
                for ml in _children(pattern, "ListOfMolecules"):
                    for mol in _children(ml, "Molecule"):
                        for cl in _children(mol, "ListOfComponents"):
                            for comp in _children(cl, "Component"):
                                text = f"{mol.get('name')}({comp.get('name')}"
                                if comp.get("id") in doubled:
                                    out.append(f"writes two bonds on {text})")
                                if kind != "Reactant":
                                    continue
                                cid = comp.get("id") or ""
                                text_of[cid] = text
                                molecule_of[cid] = (mol.get("id") or "", mol.get("name") or "")
                                bonds = comp.get("numberOfBonds")
                                if bonds in ("+", "?"):
                                    written[cid] = f"{text}!{bonds})"
                if kind == "Reactant":
                    for bond in pattern.iter():
                        if _local(bond.tag) == "Bond":
                            one, two = bond.get("site1") or "", bond.get("site2") or ""
                            partners.setdefault(one, []).append(two)
                            partners.setdefault(two, []).append(one)
    for ops in _children(rule, "ListOfOperations"):
        # NFsim fails to load a rule that deletes a molecule from a complex
        # without DeleteMolecules, so only the keyword's deletions are listed.
        deleted = {
            op.get("id") for op in _children(ops, "Delete") if op.get("DeleteMolecules") == "1"
        }
        for op in _children(ops, "AddBond"):
            for site in (op.get("site1") or "", op.get("site2") or ""):
                if site in written:
                    out.append(f"binds {written[site]}")
                for partner in partners.get(site, []):
                    mol_id, mol_name = molecule_of.get(partner, ("", ""))
                    if mol_id in deleted:
                        out.append(
                            f"binds {text_of[site]}) where it deletes the {mol_name} bound there"
                        )
    return out


def refuse_nfsim_two_bonds(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* has a species or rule
    :func:`components_with_two_bonds` reports. NFsim only."""
    found = components_with_two_bonds(xml_path)
    if not found:
        return
    label, _ = _BACKENDS["nfsim"]
    raise ModelError(
        f"{label} cannot run a component with two bonds (A(b!1!2) in BNGL): "
        + "; ".join(found)
        + ". NFsim cannot run any of these. It ends the Python process, drops the "
        "rule with a message only its log holds, or fails to load the model. Where a "
        "rule makes a bond at a component that is bound when the rule fires, NFsim "
        "makes no bond; BioNetGen's network gives the component a second bond, or "
        "deletes the molecule bound there first. Give the molecule one component for "
        "each bond (A(b1,b2) or A(b,b)), write a component a rule binds free on its "
        "reactant (A(b)) to bind only a free one, or simulate the network BNG2.pl "
        "generates with method='ode' or method='ssa'."
    )


# The engines take a molecule limit and a traversal limit as a C++ int.
_C_INT_MIN = -(2**31)
_C_INT_MAX = 2**31 - 1


def int_argument(argument: str, value: object) -> int:
    """*value*, an argument the NFsim or RuleMonkey engine takes as a C++ int
    (a molecule limit, a traversal limit), as an int: refused by name where it
    is not a whole number in that int's range.

    These were taken with ``int()``, which dropped a fraction
    (``traversal_limit=4.9`` was refused as 4, and 5.9 ran as 5), read a string
    (``"6"``), and passed a value past the int to the bindings, where pybind11
    raised its ``TypeError: incompatible function arguments``. A float, a
    ``Fraction`` or a ``Decimal`` that is a whole number (``gml=1e6``) is taken
    as that number, and so is a 0-d array or an object with ``__index__``.
    Wholeness is decided exactly, not after a round to a float:
    ``Decimal("4.9999999999999999999")`` is refused, not taken as 5.
    """

    def wrong_type() -> ArgumentTypeError:
        return ArgumentTypeError(
            f"{argument} takes a whole number, not {type(value).__name__} {value!r}.",
            details={"argument": argument},
        )

    def refused(number: int | None = None) -> UsageError:
        shown: object = number if number is not None else str(value)
        return UsageError(
            f"{argument} must be a whole number from {_C_INT_MIN} to {_C_INT_MAX}, "
            f"got {number if number is not None else repr(value)}.",
            code="usage.invalid_argument",
            details={"argument": argument, "value": shown},
        )

    # A 0-d array (``np.asarray(5)``, an xarray ``.values``) holds one number.
    # Only a number's: ``.item()`` of a datetime or timedelta in ns is an int.
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise wrong_type()
        value = value.item()
    # A timedelta64 registers as Integral; in ns it would pass as its count.
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise wrong_type()
    if isinstance(value, numbers.Integral) or (
        not isinstance(value, (numbers.Real, decimal.Decimal))
        and hasattr(type(value), "__index__")
    ):
        try:
            number = operator.index(value)  # type: ignore[arg-type]
        except TypeError:
            raise wrong_type() from None
    elif isinstance(value, (numbers.Real, decimal.Decimal)):
        # The range first, so a huge Decimal is never expanded to its digits.
        # A NaN compares False, or raises for a Decimal.
        try:
            in_range = _C_INT_MIN <= value <= _C_INT_MAX  # type: ignore[operator]
        except (ArithmeticError, TypeError):
            in_range = False
        if not in_range:
            raise refused()
        if isinstance(value, decimal.Decimal):
            # Exact, and quick: as_integer_ratio() of 1E-100000000 would build
            # its 10**100000000 denominator.
            if value != value.to_integral_value():
                raise refused()
            numerator, denominator = int(value), 1
        else:
            try:
                numerator, denominator = value.as_integer_ratio()  # type: ignore[attr-defined]
            except AttributeError:  # a Real with no exact ratio of its own
                numerator, denominator = float(value).as_integer_ratio()
        if denominator != 1:
            raise refused()
        number = int(numerator)
    else:
        raise wrong_type()
    if not _C_INT_MIN <= number <= _C_INT_MAX:
        raise refused(number)
    return number


def set_nfsim_traversal_limit(core: Any, traversal_limit: int) -> None:
    """Set *traversal_limit* (NFsim's ``-utl``) on *core*, an ``NfsimSimulator``,
    and raise :class:`~bngsim.UsageError` now if the model refuses it.

    The engine refuses a limit below the one NFsim's command line sets, one more
    than the molecules in the model's largest pattern, and any limit where NFsim
    sets none because a rule or a Molecules observable has a pattern that joins
    molecules with '.' and no bond (``A().B()``), which can match molecules any
    distance apart in a complex. After a firing, NFsim looks for the matches it
    may have changed only within the limit less one bonds of the molecules it
    changed, and leaves the rest out of date: with A and B six bonds apart, a
    rule on ``A(s~U).B(t~0)`` held A(s~P) near 9 where the network gives 60
    under every limit up to 6, and so did the rule written through the bonds of
    A-C-C-B under limits up to 3.

    The engine makes the check wherever it loads the model, so no run starts
    under a refused limit. ``core.check_traversal_limit()`` loads it here, a
    cost paid only where a limit is passed, so the refusal comes from the
    constructor. A model that does not load as it stands (a molecule limit
    below its seed counts, which ``set_molecule_limit()`` may raise before the
    run) fails at its first run or ``initialize()`` as it did before, and that
    load makes the check.
    """
    limit = int_argument("traversal_limit", traversal_limit)
    if limit < 1:
        raise UsageError(
            f"traversal_limit must be 1 or more, got {limit}. Leave it out for the limit "
            "NFsim's command line sets without -utl.",
            code="usage.invalid_argument",
            details={"argument": "traversal_limit", "value": limit},
            remedies=[pass_argument("traversal_limit", None)],
        )
    core.set_traversal_limit(limit)
    try:
        core.check_traversal_limit()
    except BngsimError:
        raise  # the refusal, a UsageError; BngsimError is a RuntimeError too
    except RuntimeError:
        pass  # a load failure waits for the run that loads the model again
