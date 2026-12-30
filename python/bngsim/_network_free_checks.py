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

An Arrhenius (energy-based) rate law runs on NFsim. It was refused from issue
#854's review until the vendored NFsim carried upstream's fixes for the faults
it was refused for (RuleWorld/nfsim#102 and #183, in v2.0.2): an ``RT``
BioNetGen does not apply, a rule's own reactant context dropped, a ring opened
where a complex should split, and energy patterns misread, so that even the
plain cooperativity model settled at the wrong equilibrium, and a
``set_param`` of ``phi``, ``Ea0`` or an energy after ``initialize()`` changed no
rate. ``test_nfsim_arrhenius.py`` holds every model of
``tests/data/nfsim/arrhenius`` that runs to its network's SSA, and writes of
each kind to the network given the same write. NFsim refuses at load, when
the run starts, an energy rule its expansion cannot represent: one that adds
or deletes a molecule, makes or breaks two bonds, or closes a ring; an energy
pattern more than one bond from the reaction center;
and, beside a binding rule, an energy pattern whose molecules are joined only
by ``.``, which the expansion would leave out of the rule's energy change. A
rate-law type NFsim does not implement is refused here: BNG2.pl writes ``Hill``
into the XML, and NFsim drops such a rule with a message only its captured log
holds, so the rule never fires.

A compartment model runs on NFsim. It was refused (issues #1067 and #519) until
the vendored NFsim carried upstream's fixes for the faults it was refused for
(RuleWorld/nfsim#106, #108, #109, #110, #184 and #185, the last two in v2.0.2):
pattern compartments, volume factors, created molecules, seed complexes,
compartment adjacency, MoveConnected, a species-level compartment on a complex
that spans a membrane, species and molecule transport of bound molecules, and
zero-order synthesis, and BioNetGen 2.9.4 writes NumberPerQuantityUnit into the
XML (RuleWorld/bionetgen#348). Since v2.0.3 NFsim joins two molecules only where
their compartments touch, as BioNetGen does. ``test_nfsim_compartments.py``
holds a model of each kind against BioNetGen's network.

A parameter write on a compartment model is refused on NFsim
(:func:`refuse_nfsim_compartment_param_writes`). BioNetGen 2.9.5 writes each
compartment's size into the XML as a number, so neither NFsim nor bngsim can
tell which parameter a size was given by, and a write to it would leave the
size, and every volume factor NFsim takes from it, where they were. BioNetGen
2.9.6 writes the parameter (``sizeParameter``) or expression
(``sizeExpression``) beside the size; with XML from it the refusal could be
narrowed to the parameters a size reads. NFsim itself refuses, at load, a
binding rule that writes no compartment unless every compartment has size 1
and NumberPerQuantityUnit is unset or 1.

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

A rate law of two local-function tags (``f(x,y)``, and ``fA(x)*fB(y)``,
which BNG2.pl writes the same way) is not checked here. RuleMonkey 3.14.1
splits one into a factor for each place a tag sits and runs it at the
network's rate, and refuses at load one it cannot split; 3.14.0 ran these at
about half the network's rate, and bngsim refused them then.

A table function that BNG2.pl wrote with a table missing or misplaced is
refused (:func:`refuse_lost_tables`). BNG2.pl 2.9.5 to 2.9.7 write the first
``tfun()`` call's table alone into the XML and the same placeholder for every
call, so NFsim read the first table for each: ``2*(tfun(a) + tfun(b))`` with
values 5 and 50 ran at 20 for 110, with no message
(:func:`repeated_table_lookups`). The XML of two calls on one table is the same
text, so that is refused too. RuleMonkey 3.15.1 refuses both when it reads the
XML. A second call that does not sit beside the first is written ``0.0``, and
so is a ``0.0`` of the model's own, which may have traded places with the table
(:func:`tables_beside_zero_point_zero`); and a ``tfun()`` written as a rule's
rate with no function around it becomes a parameter of value 0
(:func:`table_rate_parameters`). Both engines ran those on the wrong values
with no message, and both refuse them.

A ``traversal_limit`` (NFsim's ``-utl``) below the limit NFsim's command line
sets for the model is refused on NFsim and ``NfsimSession``
(:func:`set_nfsim_traversal_limit`), and so is any limit where it sets none.
After a firing, NFsim looks for the matches it may have changed only within the
limit less one bonds of the molecules it changed, and leaves the rest out of
date, so the counts come out wrong with no error.
"""

from __future__ import annotations

import decimal
import html
import io
import numbers
import operator
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from bngsim._error_codes import pass_argument
from bngsim._exceptions import (
    ArgumentTypeError,
    BngsimError,
    ModelError,
    ParameterError,
    UsageError,
)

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
    root = _parse(xml_path)
    return None if root is None else _function_elements(root)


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
    tables indexed by time, from one parse. A file Python cannot parse is left
    to RuleMonkey, which refuses it too, a bare ``&`` included."""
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
# initReactionRulePermutation). BNG2.pl writes three more: Arrhenius, which
# NFsim expands into rules of its own; Sat, which NFsim refuses at load; and Hill, which
# NFsim announces only in a log bngsim captures and then drops the rule, so it
# never fires. An unknown type takes the same path as Hill.
_NFSIM_RATE_LAWS = frozenset({"Ele", "Function", "FunctionProduct", "MM"})


def _rate_law_functions(xml_path: str | Path) -> list[tuple[str, str, str]]:
    """``(rule name, rate-law type, rate-law name attribute)`` for every rule."""
    root = _parse(xml_path)
    if root is None:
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


# An & that begins none of XML's own entities and no character reference.
_BARE_AMPERSAND = re.compile(rb"&(?!(?:amp|lt|gt|quot|apos|#[0-9]+|#x[0-9A-Fa-f]+);)")


def _parse(xml_path: str | Path) -> ET.Element | None:
    """The root of *xml_path*, or ``None`` when the file cannot be read or
    parsed. BNG2.pl writes the model's file name into the XML as it is, and NFsim
    reads the ``<model id="r&d">`` that Python's parser refuses, so a bare ``&``
    is read as the character: a check that gave up there would let the model run
    unchecked."""
    try:
        raw = Path(xml_path).read_bytes()
    except OSError:
        return None
    try:
        return ET.parse(io.BytesIO(raw)).getroot()
    except ET.ParseError:
        pass
    try:
        return ET.parse(io.BytesIO(_BARE_AMPERSAND.sub(b"&amp;", raw))).getroot()
    except ET.ParseError:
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


_REACTANT_FILTERS = ("ListOfIncludeReactants", "ListOfExcludeReactants")
_PRODUCT_FILTERS = ("ListOfIncludeProducts", "ListOfExcludeProducts")


def _filtered_rules(root: ET.Element | None, filters: tuple[str, ...], law: str) -> list[str]:
    """The names of the rules with one of *filters* whose rate law is of type
    *law*, or, for ``"TotalRate"``, carries that flag."""
    if root is None:
        return []

    def is_law(element: ET.Element) -> bool:
        if law == "TotalRate":
            return _truthy_flag(element.get("totalrate"))
        return element.get("type") == law

    return _unique(
        [
            _rule_name(rule)
            for rule in root.iter()
            if _local(rule.tag) == "ReactionRule"
            and any(is_law(element) for element in _children(rule, "RateLaw"))
            and any(_children(rule, name) for name in filters)
        ]
    )


_WRITE_THE_FILTER_AS_A_PATTERN = (
    "Write what the filter asks for in the rule's reactant patterns where they can say it "
    "(S(e,q~0) for S(e) with exclude_reactants(2,S(q~1)))"
)


def _filtered_rate_laws(root: ET.Element | None, backend: str) -> list[str]:
    """The ``include_reactants``, ``exclude_reactants``, ``include_products`` and
    ``exclude_products`` filters in *root* that would give their rule a wrong
    rate on *backend* (``"nfsim"`` or ``"rulemonkey"``), one text for a message
    for each kind of rate law.

    Both engines pick reactants by the rule's rate and drop the firing if a
    filter excludes it. That is the network's rate where the rate is
    proportional to the reactants' counts, and these are not:

    - A Michaelis-Menten law saturates on every match, those the filter excludes
      too. With 100 S that pass, 100 that do not and Km = 50, the rule ran at 60%
      of its rate on either engine.
    - A ``TotalRate`` law is the rule's whole rate, and a dropped firing is lost
      from it. NFsim picks reactants its reactant filters let react, so only its
      product filters do this; RuleMonkey's all do.

    NFsim v2.0.3 also runs an energy rule as if it had no product filter: it
    splits the rule by context and copies only the reactant filters to the parts.
    RuleMonkey refuses such a rule itself."""
    engine = "NFsim" if backend == "nfsim" else "RuleMonkey"
    every = _REACTANT_FILTERS + _PRODUCT_FILTERS
    out = []
    if rules := _filtered_rules(root, every, "MM"):
        out.append(
            "an include or exclude filter on a Michaelis-Menten rule: "
            + ", ".join(f"'{n}'" for n in rules)
            + f". {engine} counts the molecules the filter excludes in the law, so they "
            "saturate the enzyme and the rule runs too slowly"
        )
    total = _PRODUCT_FILTERS if backend == "nfsim" else every
    if rules := _filtered_rules(root, total, "TotalRate"):
        which = (
            "include_products or exclude_products" if backend == "nfsim" else "include or exclude"
        )
        out.append(
            f"an {which} filter on a TotalRate rule: "
            + ", ".join(f"'{n}'" for n in rules)
            + f". {engine} drops a firing the filter excludes, so the rule would run below "
            "the rate it states. A network run is no way round it: BNG2.pl writes the law of "
            "a TotalRate rule into a network as an ordinary rate constant"
        )
    if backend == "nfsim" and (rules := _filtered_rules(root, _PRODUCT_FILTERS, "Arrhenius")):
        out.append(
            "an include_products or exclude_products filter on an Arrhenius (energy) rule: "
            + ", ".join(f"'{n}'" for n in rules)
            + ". NFsim would run the rule as if it had no such filter"
        )
    return out


_USE_THE_NETWORK = (
    " Or simulate it with method='ode' or method='ssa' on the network BNG2.pl generates."
)


def _filtered_total_rate(wrong: list[str]) -> bool:
    """Whether *wrong* (:func:`_filtered_rate_laws`) names a ``TotalRate`` rule,
    for which a network run is not the same model."""
    return any("filter on a TotalRate rule" in text for text in wrong)


def refuse_rulemonkey_filtered_rates(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* has a filter on a rule whose rate
    RuleMonkey would get wrong for it (:func:`_filtered_rate_laws`)."""
    wrong = _filtered_rate_laws(_parse(xml_path), "rulemonkey")
    if wrong:
        raise ModelError(
            "RuleMonkey (method='rm' / 'nf_exact') cannot run a model with "
            f"{'; and with '.join(wrong)}. {_WRITE_THE_FILTER_AS_A_PATTERN}."
            + ("" if _filtered_total_rate(wrong) else _USE_THE_NETWORK)
        )


def refuse_nfsim_rate_laws(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` if *xml_path* has a rule NFsim would run wrong or
    not at all: a rate-law type NFsim does not implement, a reactant counted
    once per complex whose complex may hold two matches of its pattern, under a
    Michaelis-Menten law or a local function read on one molecule (issue #1525),
    or an include or exclude filter on a rate law NFsim would run wrong with one
    (:func:`_filtered_rate_laws`)."""
    other = nfsim_unimplemented_rate_laws(xml_path)
    mm_per_complex = mm_rules_counted_per_complex(xml_path)
    one_match = local_functions_on_one_match(xml_path)
    filtered = _filtered_rate_laws(_parse(xml_path), "nfsim")
    if not (other or mm_per_complex or one_match or filtered):
        return
    label, _ = _BACKENDS["nfsim"]
    parts = []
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
    if filtered:
        filtered[-1] += f". {_WRITE_THE_FILTER_AS_A_PATTERN}"
        parts += filtered
    raise ModelError(
        f"{label} cannot run a model with {'; and with '.join(parts)}."
        + (
            ""
            if _filtered_total_rate(filtered)
            else " Simulate it with method='ode' or method='ssa' on the network BNG2.pl generates."
        )
    )


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def compartments(xml_path: str | Path) -> list[str]:
    """The ids of the compartments *xml_path* declares. Empty when the file
    cannot be parsed."""
    return declared_compartments(xml_path) or []


def declared_compartments(xml_path: str | Path) -> list[str] | None:
    """:func:`compartments`, or ``None`` when the file cannot be parsed
    (:func:`refuse_nfsim_compartment_param_writes` then refuses every write)."""
    root = _parse(xml_path)
    if root is None:
        return None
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


def refuse_nfsim_compartment_param_writes(compartment_ids: list[str] | None, names: Any) -> None:
    """Raise :class:`ParameterError` when *names* is not empty and the model
    declares compartments, or *compartment_ids* is ``None`` (the XML could not
    be read to find out). NFsim only: BioNetGen writes each compartment's size
    into the XML as a number, so a write to the parameter a size was given by
    would not reach the size or the volume factors NFsim takes from it, and the
    XML does not say which parameter that is."""
    written = sorted(names)
    if not written:
        return
    if compartment_ids is None:
        raise ParameterError(
            f"NFsim cannot take a new value of {', '.join(repr(n) for n in written)}: the "
            "XML could not be read to find whether the model declares compartments, "
            "where a new parameter value would not reach a compartment's size."
        )
    if not compartment_ids:
        return
    label, _ = _BACKENDS["nfsim"]
    raise ParameterError(
        f"{label} cannot take a new parameter value for a compartment model "
        f"(compartments {', '.join(repr(c) for c in compartment_ids)}; parameters "
        f"{', '.join(repr(n) for n in written)}). BioNetGen writes each compartment's "
        "size into the XML as a number, so NFsim cannot tell which parameter a size "
        "was given by, and a new value of that parameter would leave the size, and "
        "the volume factors NFsim takes from it, where they were. Write the value "
        "into the BNGL and generate the XML again, or simulate the generated "
        "network with method='ode' or method='ssa'."
    )


#: The comment BioNetGen writes near the top of its XML
#: (``<!-- Created by BioNetGen 2.9.5  -->``).
_BIONETGEN_STAMP = re.compile(r"<!--\s*Created by BioNetGen\s+(\d+(?:\.\d+)+)")


def bionetgen_version(xml_path: str | Path) -> tuple[int, ...] | None:
    """The version of the BioNetGen that wrote *xml_path*, from the comment it
    writes near the top, or ``None`` where there is none (XML written by hand or
    by another tool) or the file cannot be read."""
    try:
        with open(xml_path, encoding="utf-8", errors="replace") as fh:
            head = fh.read(1024)
    except OSError:
        return None
    found = _BIONETGEN_STAMP.search(head)
    return tuple(int(x) for x in found.group(1).split(".")) if found else None


def _compartment_dimensions(root: ET.Element) -> dict[str, int]:
    """Each declared compartment's spatial dimensions, read as NFsim reads them:
    ``spatialDimensions``, else ``dimension``, else 3. A value that is not a
    number counts as a surface."""
    dims: dict[str, int] = {}
    for lst in root.iter():
        if _local(lst.tag) != "ListOfCompartments":
            continue
        for c in lst:
            if _local(c.tag).lower() == "compartment" and c.get("id"):
                written = c.get("spatialDimensions")
                if written is None:
                    written = c.get("dimension")
                try:
                    dims[c.get("id") or ""] = int(float(written if written is not None else 3))
                except ValueError:
                    dims[c.get("id") or ""] = 2
    return dims


def _compartment_sizes(root: ET.Element) -> dict[str, float | None]:
    """Each declared compartment's size (``None`` where it is not a number)."""
    sizes: dict[str, float | None] = {}
    for el in root.iter():
        if _local(el.tag).lower() == "compartment" and el.get("id"):
            try:
                sizes[el.get("id") or ""] = float(el.get("size") or "")
            except ValueError:
                sizes[el.get("id") or ""] = None
    return sizes


def _written_volumes(pattern: ET.Element, dims: dict[str, int]) -> set[str]:
    """The volume compartments *pattern* writes, on itself or its molecules."""
    return {
        c
        for el in [pattern, *(m for m in pattern.iter() if _local(m.tag) == "Molecule")]
        for c in [el.get("compartment")]
        if c is not None and dims.get(c, 3) != 2
    }


def _every_volume_factor_is_one(root: ET.Element) -> bool:
    """Whether every compartment has size 1 and NumberPerQuantityUnit is unset
    or 1, so no volume factor NFsim or BioNetGen applies differs from 1."""
    for el in root.iter():
        tag = _local(el.tag)
        if tag == "model" and el.get("NumberPerQuantityUnit") is not None:
            try:
                if float(el.get("NumberPerQuantityUnit") or "") != 1.0:
                    return False
            except ValueError:
                return False
        if tag.lower() == "compartment" and el.get("id"):
            try:
                if float(el.get("size") or "") != 1.0:
                    return False
            except ValueError:
                return False
    return True


def _every_size_is_the_same(root: ET.Element) -> bool:
    """Whether every compartment has the same size, so every volume factor
    BioNetGen or NFsim applies to two or more reactants is the same whichever
    compartments they are in."""
    sizes: set[float] = set()
    for el in root.iter():
        if _local(el.tag).lower() == "compartment" and el.get("id"):
            try:
                sizes.add(float(el.get("size") or ""))
            except ValueError:
                return False
    return len(sizes) <= 1


#: Elements that hold molecules: a species, a rule's patterns, an observable's.
_MOLECULE_HOLDERS = ("Species", "ReactantPattern", "ProductPattern", "Pattern")


def _types_that_can_be_on_a_surface(root: ET.Element, dims: dict[str, int]) -> set[str]:
    """The molecule types a molecule on a surface compartment can have: one
    written on a surface anywhere, one with no compartment of its own in a
    species or pattern on a surface, and one a rule creates with no compartment
    written (it takes the reaction's). A rule that moves one molecule writes
    where it goes; one that moves a species, or moves with MoveConnected, is
    refused (nfsim_compartment_faults)."""
    out: set[str] = set()
    created = {
        op.get("id") or ""
        for ops in root.iter()
        if _local(ops.tag) == "ListOfOperations"
        for op in ops
        if _local(op.tag) == "Add"
    }
    for holder in root.iter():
        if _local(holder.tag) not in _MOLECULE_HOLDERS:
            continue
        on_surface = dims.get(holder.get("compartment") or "", 3) == 2
        for mol in holder.iter():
            if _local(mol.tag) != "Molecule" or not mol.get("name"):
                continue
            own = mol.get("compartment")
            if (
                (own is not None and dims.get(own, 3) == 2)
                or (own is None and on_surface)
                or (own is None and holder.get("compartment") is None and mol.get("id") in created)
            ):
                out.add(mol.get("name") or "")
    return out


def _type_bonds(root: ET.Element) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """For each ``(molecule type, component name)``, the ``(type, component)``
    ends a bond can join it to. Every bond in a run starts as one in a seed
    species or one a rule adds; the bonds patterns name are included too."""
    owner: dict[str, tuple[str, str]] = {}
    for mol in root.iter():
        if _local(mol.tag) != "Molecule" or not mol.get("name"):
            continue
        for lst in _children(mol, "ListOfComponents"):
            for comp in _children(lst, "Component"):
                if comp.get("id"):
                    owner[comp.get("id") or ""] = (mol.get("name") or "", comp.get("name") or "")
    edges: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for el in root.iter():
        if _local(el.tag) not in ("Bond", "AddBond"):
            continue
        a, b = owner.get(el.get("site1") or ""), owner.get(el.get("site2") or "")
        if a and b:
            edges.setdefault(a, set()).add(b)
            edges.setdefault(b, set()).add(a)
    return edges


def _reaches_a_surface_type(
    pattern: ET.Element,
    declared: dict[str, dict[str, int]],
    edges: dict[tuple[str, str], set[tuple[str, str]]],
    surface_types: set[str],
) -> str | None:
    """A molecule of *pattern* (one that writes no surface compartment and no
    species compartment) through which a matched complex can hold a molecule
    on a surface, or ``None``. A molecule with no compartment of its own counts
    when its type can be on a surface; so does one with a component the pattern
    leaves open (not written free and not bound inside the pattern) where a
    bond can lead, through any chain of types, to a type that can be on a
    surface. A molecule a bond reaches at one component goes on through its
    others: every component of its type but one copy of that one."""
    inside = {
        site
        for lst in _children(pattern, "ListOfBonds")
        for bond in _children(lst, "Bond")
        for site in (bond.get("site1"), bond.get("site2"))
        if site
    }
    for mol in pattern.iter():
        if _local(mol.tag) != "Molecule" or not mol.get("name"):
            continue
        mtype = mol.get("name") or ""
        if mol.get("compartment") is None and mtype in surface_types:
            return mtype
        closed: dict[str, int] = {}
        for lst in _children(mol, "ListOfComponents"):
            for comp in _children(lst, "Component"):
                if comp.get("numberOfBonds") == "0" or (comp.get("id") or "") in inside:
                    name = comp.get("name") or ""
                    closed[name] = closed.get(name, 0) + 1
        frontier = [
            end
            for name in _component_names(mtype, declared, edges)
            if closed.get(name, 0) < declared.get(mtype, {}).get(name, 1)
            for end in edges.get((mtype, name), set())
        ]
        seen: set[tuple[str, str]] = set()
        while frontier:
            end = frontier.pop()
            if end in seen:
                continue
            seen.add(end)
            t, entered = end
            if t in surface_types:
                return mtype
            for name in _component_names(t, declared, edges):
                if name == entered and declared.get(t, {}).get(name, 1) < 2:
                    continue
                frontier.extend(edges.get((t, name), set()))
    return None


def _component_names(
    mtype: str,
    declared: dict[str, dict[str, int]],
    edges: dict[tuple[str, str], set[tuple[str, str]]],
) -> set[str]:
    """The component names of *mtype*: those it declares and any a bond names."""
    return set(declared.get(mtype, {})) | {c for (t, c) in edges if t == mtype}


def nfsim_compartment_faults(xml_path: str | Path) -> list[str]:
    """The shapes of a compartment model NFsim v2.0.2 runs otherwise than
    BioNetGen's network, each naming its rule; empty for a model without
    compartments or a file that cannot be parsed.

    - A rule that moves a whole species (``@PM:R.R -> @EM:R.R``): NFsim moves it
      once for each way the pattern matches the species, BioNetGen once.
    - ``MoveConnected``: NFsim moves every molecule of the complex in the
      compartment, BioNetGen only those joined to the moved one through it.
    - An ``Arrhenius`` rule: NFsim leaves out the volume factor of one whose
      reactants write no compartment.
    - A rule that creates a molecule with no compartment written, bound to one
      with a compartment written or one the rule did not create: BioNetGen has
      no such reaction, NFsim places it in the reaction's compartment.
    - A reactant of a rule with two or more, with no species compartment, that
      writes no compartment, or writes only volumes but can sit in a complex on
      a surface: NFsim takes the volume factor from the compartments the pattern
      writes, BioNetGen from the reactant species, which is then the surface.
      A reactant that writes no compartment is let through where every volume
      factor is 1. One that writes only volumes is let through where every
      compartment has the same size, and beside reactants in volumes only,
      where it is listed first or the volumes the rule writes have one size.
    """
    root = _parse(xml_path)
    if root is None:
        return []
    dims = _compartment_dimensions(root)
    if not dims:
        return []
    found: list[str] = []
    for name in arrhenius_rules(xml_path):
        found.append(f"rule '{name}' has an Arrhenius rate law")
    unit = _every_volume_factor_is_one(root)
    same_size = _every_size_is_the_same(root)
    sizes = _compartment_sizes(root)
    declared = _declared_components(root)
    edges = _type_bonds(root)
    surface_types = _types_that_can_be_on_a_surface(root, dims)
    for rule in root.iter():
        if _local(rule.tag) != "ReactionRule":
            continue
        name = _rule_name(rule)
        reactants = [
            rp
            for lst in _children(rule, "ListOfReactantPatterns")
            for rp in _children(lst, "ReactantPattern")
        ]
        reactant_ids = {rp.get("id") for rp in reactants}
        products = {
            mol.get("id"): (pp, mol)
            for lst in _children(rule, "ListOfProductPatterns")
            for pp in _children(lst, "ProductPattern")
            for mol in pp.iter()
            if _local(mol.tag) == "Molecule"
        }
        bonds = [
            (el.get("site1") or "", el.get("site2") or "")
            for el in rule.iter()
            if _local(el.tag) in ("Bond", "AddBond")
        ]
        created = {
            op.get("id")
            for ops in _children(rule, "ListOfOperations")
            for op in ops
            if _local(op.tag) == "Add"
        }
        for ops in _children(rule, "ListOfOperations"):
            for op in ops:
                tag = _local(op.tag)
                if tag == "ChangeCompartment" and op.get("id") in reactant_ids:
                    found.append(f"rule '{name}' moves a whole species")
                elif tag == "ChangeCompartment" and _truthy_flag(op.get("moveConnected")):
                    found.append(f"rule '{name}' moves a complex with MoveConnected")
                elif tag == "Add" and op.get("id") in products:
                    pp, mol = products[op.get("id")]
                    mid = op.get("id") or ""
                    partners = {
                        _site_molecule(other)
                        for a, b in bonds
                        for site, other in ((a, b), (b, a))
                        if _site_molecule(site) == mid
                    }
                    # BioNetGen places such a molecule, and a complex of them,
                    # in the reaction's compartment, but rejects one bound to a
                    # molecule the rule did not create or that has a compartment
                    # written; NFsim makes it.
                    if (
                        mol.get("compartment") is None
                        and pp.get("compartment") is None
                        and any(
                            p not in created
                            or p not in products
                            or products[p][1].get("compartment") is not None
                            for p in partners
                        )
                    ):
                        found.append(
                            f"rule '{name}' creates molecule {mol.get('name')} with no "
                            "compartment written, bound to one that has a compartment "
                            "written or that the rule did not create"
                        )
        if len(reactants) < 2 or unit:
            continue
        # How each reactant's volume factor reads: "surface" or "volume" where
        # NFsim and BioNetGen agree, "unwritten", or "either" (the pattern writes
        # only volumes, which NFsim goes by, but the species can be on a surface).
        kinds: list[str] = []
        for i, rp in enumerate(reactants, 1):
            if rp.get("compartment") is not None:
                kinds.append(
                    "surface" if dims.get(rp.get("compartment") or "", 3) == 2 else "volume"
                )
                continue
            written = [
                m.get("compartment")
                for m in rp.iter()
                if _local(m.tag) == "Molecule" and m.get("compartment") is not None
            ]
            if any(dims.get(c or "", 3) == 2 for c in written):
                kinds.append("surface")
            elif not written:
                kinds.append("unwritten")
                found.append(f"rule '{name}' writes no compartment for reactant {i}")
            elif _reaches_a_surface_type(rp, declared, edges, surface_types) is not None:
                kinds.append("either")
            else:
                kinds.append("volume")
        # BioNetGen anchors a reaction in a reactant species of the fewest
        # dimensions and divides by the compartment of each other one. NFsim does
        # the same from the compartments the patterns write, anchoring the first
        # surface written, else the first volume (NFinput.cpp). An "either"
        # reactant beside volume ones only: BioNetGen anchors it (on a surface)
        # and divides by the others' volumes; so does NFsim where the either
        # reactant comes first, but otherwise it anchors the first reactant's
        # volume and divides by the either reactant's own, which is the same
        # factor only where the volumes have one size. Beside a surface, another
        # either reactant or an unwritten one: refused. Where every compartment
        # has the same size, every factor is the same.
        rule_sizes = {sizes.get(c) for rp in reactants for c in _written_volumes(rp, dims)}
        one_size = len(rule_sizes) <= 1 and None not in rule_sizes
        for i, kind in enumerate(kinds):
            if kind != "either" or same_size:
                continue
            others = kinds[:i] + kinds[i + 1 :]
            via = _reaches_a_surface_type(reactants[i], declared, edges, surface_types)
            if any(k != "volume" for k in others):
                found.append(
                    f"rule '{name}' writes only a volume for reactant {i + 1}, whose {via} can "
                    "sit in a complex on a surface"
                )
            elif i > 0 and not one_size:
                found.append(
                    f"rule '{name}' writes only a volume for reactant {i + 1}, whose {via} can "
                    "sit in a complex on a surface, after a reactant in a volume of another size"
                )
    return _unique(found)


def _site_molecule(site: str) -> str:
    """The molecule id a component id belongs to (``RR1_PP1_M2_C1`` ->
    ``RR1_PP1_M2``)."""
    return site.rsplit("_C", 1)[0]


def refuse_nfsim_compartment_models(xml_path: str | Path) -> None:
    """Raise :class:`ModelError` for a compartment model NFsim would run
    otherwise than BioNetGen's network: XML from a BioNetGen older than 2.9.4,
    or a shape :func:`nfsim_compartment_faults` reports. NFsim only. XML that
    declares compartments but that Python's parser rejects is refused too:
    NFsim's reader takes some text Python's does not, and such a model could
    not be checked."""
    label, _ = _BACKENDS["nfsim"]
    root = _parse(xml_path)
    if root is None:
        if _declares_compartments(xml_path):
            raise ModelError(
                f"{label} cannot run this compartment model: its XML does not parse as "
                "XML here, so it cannot be checked for the shapes NFsim runs otherwise "
                "than BioNetGen. Generate the XML again with BNG2.pl (writeXML), or "
                "simulate the network with method='ode' or method='ssa'."
            )
        return
    if not _compartment_dimensions(root):
        return
    version = bionetgen_version(xml_path)
    if version is not None and version < (2, 9, 4):
        raise ModelError(
            f"{label} cannot run a compartment model from XML that BioNetGen "
            f"{'.'.join(str(v) for v in version)} wrote: BioNetGen older than 2.9.4 leaves "
            "NumberPerQuantityUnit out of the XML, so where the model sets it, NFsim "
            "would run every reaction of two or more reactants in a compartment that many "
            "times too fast. Generate the XML again with BioNetGen 2.9.4 or later (point "
            "$BNGPATH at it), or simulate the network with method='ode' or method='ssa'."
        )
    found = nfsim_compartment_faults(xml_path)
    if not found:
        return
    raise ModelError(
        f"{label} cannot run this compartment model as BioNetGen does: "
        + "; ".join(found)
        + ". NFsim moves a whole species once for each way its pattern matches it, "
        "moves every molecule of a complex in the compartment under MoveConnected, "
        "leaves out the volume factor of some Arrhenius rules, places a created molecule "
        "BioNetGen rejects, and takes a reactant's volume factor from the compartments "
        "its pattern writes where BioNetGen takes it from the species: a reactant that "
        "can sit in a complex on a surface needs its species compartment written "
        "(@PM:L(r)) or a molecule on the surface in its pattern, or, beside a reactant "
        "in a volume, to be listed first. Simulate the network BNG2.pl generates with "
        "method='ode' or method='ssa'."
    )


#: A compartment declared in text Python's XML parser rejects.
_DECLARED_COMPARTMENT = re.compile(
    r"<\s*ListOfCompartments\b(?:(?!</\s*ListOfCompartments).)*?<\s*[Cc]ompartment\b",
    re.DOTALL,
)


def _declares_compartments(xml_path: str | Path) -> bool:
    """Whether the text of *xml_path* declares a compartment, read without an
    XML parser (``False`` where the file cannot be read)."""
    try:
        with open(xml_path, encoding="utf-8", errors="replace") as fh:
            return _DECLARED_COMPARTMENT.search(fh.read()) is not None
    except OSError:
        return False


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


# The two spellings of the placeholder for a table's value, the current one
# first. NFsim reads the first that the expression holds and refuses both at
# once; RuleMonkey reads both.
_TFUN_PLACEHOLDERS = tuple(
    re.compile(rf"(?<![A-Za-z0-9_]){name}(?![A-Za-z0-9_])")
    for name in ("__TFUN_VAL__", "__TFUN__VAL__")
)
# A 0.0 as BNG2.pl writes one: its stand-in for a tfun() while it reads the
# expression, and what a 0.0 of the model's own looks like (_bngl_loader.py).
_ZERO_POINT_ZERO = re.compile(r"(?<!\w)0\.0(?!\w)")


def _table_functions(root: ET.Element | None, backend: str) -> list[tuple[ET.Element, str]]:
    """Each table function under *root* with its expression, as *backend*
    reads one: a ``<Function>`` of type ``TFUN`` (NFsim takes that spelling
    alone, RuleMonkey any case) and its first ``<Expression>`` child."""
    out: list[tuple[ET.Element, str]] = []
    for func in _function_elements(root) if root is not None else ():
        kind = func.get("type") or ""
        if kind != "TFUN" and not (backend == "rulemonkey" and kind.lower() == "tfun"):
            continue
        expression = next((el for el in func if _local(el.tag) == "Expression"), None)
        out.append((func, (expression.text or "") if expression is not None else ""))
    return out


def _lookups(text: str) -> int:
    """How many times *text* reads its table's value: the occurrences of the
    first placeholder spelling it holds."""
    for placeholder in _TFUN_PLACEHOLDERS:
        count = len(placeholder.findall(text))
        if count:
            return count
    return 0


def _repeated_table_lookups(root: ET.Element | None) -> list[tuple[str, int]]:
    counted = ((f.get("id", "?"), _lookups(text)) for f, text in _table_functions(root, "nfsim"))
    return [(name, count) for name, count in counted if count > 1]


def repeated_table_lookups(xml_path: str | Path) -> list[tuple[str, int]]:
    """The table functions in *xml_path* whose expression reads the table's
    value more than once, each with how many times. Empty when the file cannot
    be parsed.

    Read as NFsim reads one. It binds the placeholder to the one table the
    element's attributes describe, so every occurrence reads that table.
    """
    return _repeated_table_lookups(_parse(xml_path))


def _tables_beside_zero_point_zero(
    root: ET.Element | None, backend: str, version: tuple[int, ...] | None
) -> list[str]:
    if version is not None and version >= (2, 9, 7):
        return []
    return [
        func.get("id", "?")
        for func, text in _table_functions(root, backend)
        # The spelling BNG2.pl has written since 2.9.5, with the tfun() syntax
        # and its 0.0 stand-in. 2.9.3's __TFUN__VAL__ is written where the
        # table stands, so a 0.0 beside one is the model's.
        if _TFUN_PLACEHOLDERS[0].search(text) and _ZERO_POINT_ZERO.search(text)
    ]


def tables_beside_zero_point_zero(xml_path: str | Path, backend: str = "nfsim") -> list[str]:
    """The table functions in *xml_path* whose expression holds a ``0.0``
    beside the table's value. Empty when the file cannot be parsed.

    BNG2.pl 2.9.5 and 2.9.6 read each ``tfun()`` as ``0.0`` and write the
    placeholder back over the first ``0.0`` of the expression. A second
    ``tfun()`` that the first does not sit beside stays ``0.0``:
    ``if(c, tfun(a), tfun(b))`` is written ``if(c,__TFUN_VAL__,0.0)``. A
    ``0.0`` of the model's own that comes first takes the table's place:
    ``max(0.0, tfun(a) - 15)`` is written ``max(__TFUN_VAL__,(0.0-15))``. The
    file does not say which ``0.0`` is which. BNG2.pl 2.9.7 writes a placeholder
    for each ``tfun()`` where it stands, so nothing is reported in a file that
    says 2.9.7 or later wrote it.

    The older ``TFUN(counter, "file")`` is written where it stands, but a
    ``0.0`` beside one is reported all the same: a ``tfun()`` in the same
    function is lost as above, and BNG2.pl writes the element as the older
    syntax's, so ``if(c, TFUN(x, "a.tfun"), tfun(b))`` and
    ``if(c, TFUN(x, "a.tfun"), 0.0)`` are one text. BioNetGen 2.9.3, which had
    no ``tfun()`` and no stand-in, wrote the placeholder ``__TFUN__VAL__``; a
    ``0.0`` beside that spelling is the model's and is not reported.
    """
    return _tables_beside_zero_point_zero(_parse(xml_path), backend, bionetgen_version(xml_path))


def _table_parameters(root: ET.Element | None) -> list[str]:
    if root is None:
        return []
    return [
        el.get("id", "?")
        for el in root.iter()
        if _local(el.tag) == "Parameter"
        and any(p.search(el.get("expr") or "") for p in _TFUN_PLACEHOLDERS)
    ]


def table_rate_parameters(xml_path: str | Path) -> list[str]:
    """The parameters in *xml_path* whose expression reads a table's value.
    Empty when the file cannot be parsed.

    A ``tfun()`` written as a rule's rate or as a seed species' amount, with no
    function around it, is written by BNG2.pl 2.9.5 and 2.9.6 as a parameter of
    value 0 whose ``expr`` holds the placeholder (``<Parameter id="_rateLaw1"
    value="0" expr="2*__TFUN_VAL__"/>``, ``_InitialConc1`` for an amount). No
    table is in the file, and both engines read the 0. BNG2.pl 2.9.7 writes a
    function in its place, which a rate reads (:func:`function_seed_amounts` for
    an amount).
    """
    return _table_parameters(_parse(xml_path))


def _function_seed_amounts(root: ET.Element | None) -> list[str]:
    if root is None:
        return []
    functions = {f.get("id") for f in root.iter() if _local(f.tag) == "Function"}
    return [
        sp.get("name") or "?"
        for sp in root.iter()
        if _local(sp.tag) == "Species" and sp.get("concentration") in functions
    ]


def function_seed_amounts(xml_path: str | Path) -> list[str]:
    """The seed species in *xml_path* whose amount is a function. Empty when the
    file cannot be parsed.

    BNG2.pl 2.9.7 writes ``A() 2*tfun(...)`` as ``concentration="_InitialConc1"``
    with a function of that name. Neither engine reads one: NFsim stopped with
    "Could not find parameter", and RuleMonkey with an undefined symbol.
    """
    return _function_seed_amounts(_parse(xml_path))


_ONE_TABLE_EACH = (
    "Give each tfun() a function of its own and combine those "
    "(fa() = tfun(...), fb() = tfun(...), f() = fa() + fb())"
)


_LOOSE_COMMENT = re.compile(r"<!--.*?-->", re.S)
# A tag's attributes: a > inside a quoted value does not end the tag.
_LOOSE_ATTRIBUTES = r"""((?:[^>"']|"[^"]*"|'[^']*')*)>"""
_LOOSE_FUNCTION = re.compile(r"<Function\b" + _LOOSE_ATTRIBUTES)
_LOOSE_EXPRESSION = re.compile(r"<Expression\b[^>]*>(.*?)</Expression\s*>", re.S)
_LOOSE_PARAMETER = re.compile(r"<Parameter\b" + _LOOSE_ATTRIBUTES)
_LOOSE_SPECIES = re.compile(r"<Species\b" + _LOOSE_ATTRIBUTES)
_LOOSE_ATTRIBUTE = re.compile(r"""([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")


def _loose_attributes(text: str) -> dict[str, str]:
    return {
        name: html.unescape(double or single or bare.rstrip("/"))
        for name, double, single, bare in _LOOSE_ATTRIBUTE.findall(text)
    }


def _read_loosely(raw: bytes) -> ET.Element:
    """The functions, parameters and seed species of a file Python's parser
    refuses, read from its text. NFsim's TinyXML takes files that are not well-formed (an
    ``&`` in the model's name, which BNG2.pl writes as it is; an unquoted
    attribute), so the engine may run what Python cannot read."""
    text = _LOOSE_COMMENT.sub("", raw.decode("utf-8", "replace"))
    root = ET.Element("sbml")
    for opened in _LOOSE_FUNCTION.finditer(text):
        attributes = opened.group(1)
        function = ET.SubElement(root, "Function", _loose_attributes(attributes))
        if attributes.rstrip().endswith("/"):  # <Function id="g"/>: no body
            continue
        end = text.find("</Function", opened.end())
        body = text[opened.end() : end if end >= 0 else len(text)]
        expression = _LOOSE_EXPRESSION.search(body)
        if expression is not None:
            ET.SubElement(function, "Expression").text = html.unescape(expression.group(1))
    for attributes in _LOOSE_PARAMETER.findall(text):
        ET.SubElement(root, "Parameter", _loose_attributes(attributes))
    for attributes in _LOOSE_SPECIES.findall(text):
        ET.SubElement(root, "Species", _loose_attributes(attributes))
    return root


def refuse_lost_tables(xml_path: str | Path, backend: str) -> None:
    """Raise :class:`ModelError` if *xml_path* holds a table function BNG2.pl
    wrote with a table missing or misplaced, which *backend* (``"nfsim"`` or
    ``"rulemonkey"``) would run on wrong values with no error.

    :func:`repeated_table_lookups` on NFsim alone, since RuleMonkey refuses
    those itself; :func:`tables_beside_zero_point_zero` and
    :func:`table_rate_parameters` on both.

    Each fault shows a placeholder, so a file whose bytes hold none is not
    parsed: most models have no table, and the parse is a tenth of what NFsim
    takes to build a large one. A file that holds one and that Python cannot
    parse is read from its text (:func:`_read_loosely`), since the engine's
    own reader may take it: BNG2.pl writes the model's file name into the XML
    unescaped, and NFsim read ``r&d.xml`` and ran the two-call function on
    one table.
    """
    try:
        raw = Path(xml_path).read_bytes()
    except OSError:
        return
    # A character reference may spell the placeholder (&#95;_TFUN_VAL__), and
    # both parsers decode one. BNG2.pl writes none.
    if b"__TFUN" not in raw and b"&#" not in raw:
        return
    label = _BACKENDS["nfsim"][0] if backend == "nfsim" else _TAG_ENGINES["rulemonkey"][0]
    try:
        root = ET.parse(io.BytesIO(raw)).getroot()
    except ET.ParseError:
        root = _read_loosely(raw)
    repeated = _repeated_table_lookups(root) if backend == "nfsim" else []
    if repeated:
        raise ModelError(
            f"{label} cannot run a function with more than one tfun() call: "
            + ", ".join(f"'{name}' ({count} calls)" for name, count in repeated)
            + ". BNG2.pl writes only the first call's table into the XML, so NFsim would "
            f"read that table for every call, with no error. {_ONE_TABLE_EACH}, which "
            "NFsim runs."
        )
    beside = _tables_beside_zero_point_zero(root, backend, bionetgen_version(xml_path))
    if beside:
        raise ModelError(
            f"{label} cannot run a table function whose expression holds a 0.0 beside "
            "the table: "
            + ", ".join(f"'{name}'" for name in beside)
            + ". BioNetGen 2.9.5 and 2.9.6 write a tfun() as 0.0 while they read an "
            "expression and put the table back over the first 0.0, so this 0.0 may be a "
            "second tfun() "
            "whose table is not in the XML (if(c, tfun(a), tfun(b)) is written "
            "if(c,__TFUN_VAL__,0.0)), or a 0.0 of the model's that has traded places "
            "with the table. Write the XML with BioNetGen 2.9.7, or keep this version: "
            f"{_ONE_TABLE_EACH[0].lower()}{_ONE_TABLE_EACH[1:]}, and write 0 for a 0.0 of "
            "the model's own, which BNG2.pl writes as given."
            + (
                " On NFsim a function that calls another cannot also read an "
                "observable, so put an observable such a function reads in a function "
                "too (fc() = A_n; f() = if(fc()>500, fa(), fb()))."
                if backend == "nfsim"
                else ""
            )
        )
    outside = _table_parameters(root)
    if outside:
        raise ModelError(
            f"{label} cannot run a model with a tfun() outside a function: BNG2.pl "
            "wrote it as a parameter with no table ("
            + ", ".join(f"'{name}'" for name in outside)
            + "), and the engine would read the parameter's number, with no error: a "
            "rule whose rate it is would never fire, and a species whose amount it is "
            "would start at 0. For a rate, put the expression in a function, "
            "f() = 2*tfun(...), and give the rule f(). A seed species' amount cannot "
            "read a table on a network-free run: give it a number."
        )
    amounts = _function_seed_amounts(root)
    if amounts:
        raise ModelError(
            f"{label} cannot start a seed species at the value of a function or a table: "
            + ", ".join(f"'{name}'" for name in amounts)
            + ". Give it a number or a parameter."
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
