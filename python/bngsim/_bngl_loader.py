"""Load a BNGL model by flattening it to a ``.net`` with BNG2.pl (GH #162).

BNGsim has no BNGL parser and does not want one: BNGL is a *rule* language, and
turning rules into the species-and-reactions network BNGsim simulates is network
generation — BNG2.pl's job, and a re-implementation of it would be a second
BioNetGen rather than a reader. So :meth:`bngsim.Model.from_bngl` shells out:
write the model block to a scratch directory, run ``generate_network``, and load
the emitted ``.net`` through the reader that already exists. Same shape as
``bngsim.convert._bng2``, which validates the *writer* through the same oracle.

Three details that are easy to get wrong, and are the reason this is a module
rather than four lines inside ``_model.py``:

**The experiment is stripped before BNG2.pl sees the file, and only the
experiment.** A ``.bngl`` in the wild ends in ``simulate({...})``,
``parameter_scan({...})``, ``writeSBML()`` — and BNG2.pl executes whatever it is
handed. Running the file as written would mean running the author's whole
numerical experiment (minutes to hours, plus ``.cdat``/``.gdat`` spatter) to
obtain a network that ``generate_network`` alone produces in seconds. But
dropping *every* action is the opposite mistake: a ``setOption`` above the model
block configures the generation itself, and losing one silently rescales the
network's rate constants. :func:`generation_source` draws that line, and
``from_bngl(..., protocol=True)`` hands the experiment back as a
:class:`~bngsim.convert.ProtocolSpec` so it is recovered rather than lost.

**The source's own ``generate_network`` options are kept.** ``max_iter``,
``max_agg`` and ``max_stoich`` are how a rule set with an unbounded network is
made finite; a model that says ``generate_network({max_iter=>3})`` means it, and
regenerating with the defaults yields a *different model* (or no termination).
:func:`generate_network_call` recovers those options and forces only
``overwrite``, which is vacuous in a fresh scratch directory anyway.

**The generated ``.net`` outlives the call.** ``Model.from_net`` stashes the
path in ``_net_path``, and deleting the scratch directory would leave every
``from_bngl`` model's ``_net_path`` dangling. Until #803 that was a hard failure:
codegen, and then ``jacobian="jax"``, re-read the file. Nothing does now -- every
backend reads the in-memory model -- but a provenance path that names a missing
file is still a trap for anyone who follows it. So networks land in a
content-addressed cache beside the codegen one, which makes the answer to
"cache it?" a side effect of getting the lifetime right: reloading unchanged
BNGL skips network generation entirely.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from bngsim._bngl_lines import bare_cr_hint, bngl_lines, read_bngl_text
from bngsim._exceptions import MissingFileError, ModelError

#: BNG2.pl is a network generator, not a solver, but a combinatorial rule set can
#: still keep it busy indefinitely. Ten minutes is long enough for every model in
#: ``benchmarks/models/bngl/`` and short enough that a runaway is reported rather
#: than waited on.
DEFAULT_TIMEOUT = 600


def _default_cache_dir() -> Path:
    """Resolve the generated-network cache, honoring ``BNGSIM_BNGL_CACHE_DIR``.

    Same shape and the same reasons as ``_codegen.CACHE_DIR``: content-addressed,
    so it is shared across processes and can never go stale (a model that reads
    another file is not cached, issue #1494), and overridable so a
    cluster job can point it at node-local scratch. Networks are small text
    files; like the codegen cache this one is not pruned.
    """
    env = os.environ.get("BNGSIM_BNGL_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "bngsim" / "networks"


CACHE_DIR = _default_cache_dir()

#: Fallback root for when the cache directory is unwritable and no ``net_out``
#: was given. Per-process and removed at exit — long enough for ``_net_path`` to
#: stay valid for every model this process loads, which is the invariant that
#: matters; the cross-process reuse is what is given up.
_SESSION_DIR: Path | None = None


def _session_dir() -> Path:
    global _SESSION_DIR
    if _SESSION_DIR is None:
        from bngsim import _phases

        # A command's --deadline ends with os._exit, which runs no atexit: its
        # removal is registered with the folder's making, as one step (#2016).
        _SESSION_DIR = Path(
            _phases.made_for_the_process(lambda: tempfile.mkdtemp(prefix="bngsim-networks-"))
        )
        atexit.register(shutil.rmtree, _SESSION_DIR, True)
    return _SESSION_DIR


# Verbs BNG2.pl must NOT see, even when they precede ``generate_network``.
#
# Everything else at action scope before the source's own generation call is
# *kept*, and that default is the important half. The first cut here dropped
# every action, which silently changed the model: ``benchmarks/models/bngl/ode/
# catalysis.bngl`` opens with ``setOption("NumberPerQuantityUnit",6.0221e23)``
# above its ``begin model``, and without it BNG2.pl generated the same topology
# with every bimolecular rate constant off by that factor — 1e12 where the
# reference network says 1.66e-12. (``convert._protocol`` classifies that same
# option as result-changing for the same reason.) A build directive is not
# something to strip on the way past; only the author's *experiment* is.
#
# So the drop list is exactly the verbs that would run that experiment, write an
# artifact nobody asked for (``writeNET`` would land on top of the network we are
# about to read), redirect the output away from ``--outdir``, or stop BNG2.pl
# before it reaches our appended call.
_EXPERIMENT_VERBS = frozenset(
    {
        "simulate",
        "simulate_ode",
        "simulate_ssa",
        "simulate_nf",
        "simulate_pla",
        "simulate_psa",
        "simulate_protocol",
        "parameter_scan",
        "bifurcate",
    }
)
_GENERATE_VERBS = frozenset({"generate_network", "generate_hybrid_model"})
_ARTIFACT_VERBS = frozenset(
    {
        "writesbml",
        "writemodel",
        "writexml",
        "writemexfile",
        "writemfile",
        "writematlab",
        "writenet",
        "writemdl",
        "writenetwork",
        "writebngl",
        "savemodel",
        "visualize",
        "setoutputdir",
        "quit",
        # It runs ODE simulations of copies read from a .net and writes their
        # output beside it (BNGAction.pm): an experiment, but on other models, so
        # it is dropped without the cut a run makes.
        "linearparametersensitivity",
    }
)
_DROPPED_VERBS = _EXPERIMENT_VERBS | _GENERATE_VERBS | _ARTIFACT_VERBS

# The actions that read another file into the model: ``readFile`` and the
# ``readModel``/``readNetwork``/``readSBML`` that go through it, and
# ``readNFspecies``. They are kept (a parameter file read before
# ``generate_network`` is part of the model), so the network depends on a file
# the cache key cannot see, and a load that keeps one is not cached (issue #1494).
# Matched anywhere in the kept text, not by statement: BNG2.pl runs a call it
# meets inside ``begin model`` as an action too, and an action's arguments are
# Perl, so one statement can make another call. A match that is not a call only
# costs a cache miss.
_READ_CALL_RE = re.compile(
    r"\b(?:readFile|readModel|readNetwork|readSBML|readNFspecies)\s*\(", re.IGNORECASE
)


_CONTINUED_RE = re.compile(r"\\\s*$")


def _reads_other_files(kept: str) -> bool:
    """Whether the BNGL BNG2.pl is handed, *kept*, calls an action that reads
    another file. Lines are joined as BNG2.pl's ``get_line`` joins them: each
    loses its comment, and one that ends in a backslash takes the next."""
    lines = iter(bngl_lines(kept))
    for line in lines:
        line = line.split("#", 1)[0]
        while _CONTINUED_RE.search(line):
            nxt = next(lines, None)
            line = _CONTINUED_RE.sub("", line)
            if nxt is None:
                break
            line += nxt.split("#", 1)[0]
        if _READ_CALL_RE.search(line):
            return True
    return False


_VERB_RE = re.compile(r"^([A-Za-z_]\w*)\s*\(")


def _verb_of(statement: str) -> str | None:
    """The lowercased action verb of ``statement``, or ``None`` if it is not a call."""
    m = _VERB_RE.match(statement.strip())
    return m.group(1).lower() if m else None


def generation_source(text: str) -> str:
    """``text`` reduced to what BNG2.pl needs in order to generate the network.

    The model blocks are passed through untouched. At *action scope* — outside
    ``begin model … end model``, or inside an explicit ``begin actions … end
    actions``, which is how :func:`bngsim.convert._protocol._iter_action_calls`
    defines it — statements are kept only if they precede the source's own
    ``generate_network`` and are not in :data:`_DROPPED_VERBS`. Anything at or
    after that call is the author's experiment and goes. A file with no
    ``generate_network`` before its first run is cut at that run, the state it
    starts from (BNG2.pl generates the network there for a network method): a
    ``setParameter`` between two of its runs is a later phase, not part of the
    model.

    Statements are classified whole, so a backslash-continued or multi-line
    action is kept or dropped in one piece rather than leaving a dangling
    ``t_end=>10})`` for BNG2.pl to blame on the model.
    """
    kept: list[str] = []
    stack: list[str] = []
    pending: list[str] = []  # physical lines of an in-progress action statement
    buf = ""  # ...and its comment-stripped text, for classification
    seen_generate = False

    def flush() -> None:
        nonlocal pending, buf, seen_generate
        verb = _verb_of(buf)
        if verb in _GENERATE_VERBS or verb in _EXPERIMENT_VERBS:
            seen_generate = True
        elif verb is not None and not seen_generate and verb not in _DROPPED_VERBS:
            kept.extend(pending)
        pending, buf = [], ""

    # Lines end where BNG2.pl ends them: text after a U+2028 in a
    # comment is still the comment, not a line of the model.
    for physical in bngl_lines(text):
        code = physical.split("#", 1)[0].strip()
        low = code.lower()
        if not pending:  # not mid-statement: block delimiters and model bodies
            if low.startswith("begin "):
                block = low.split(None, 1)[1].strip()
                stack.append(block)
                if block != "actions":
                    kept.append(physical)
                continue
            if low.startswith("end "):
                closed = stack.pop() if stack else low.split(None, 1)[1].strip()
                if closed != "actions":
                    kept.append(physical)
                continue
            if stack and stack[-1] != "actions":
                kept.append(physical)
                continue
            if not code:  # blank or comment-only, at action scope
                continue
        pending.append(physical)
        continued = code.endswith("\\")
        buf += code[:-1] if continued else code
        # Complete when nothing is continued and no parenthesis is still open —
        # BNGL actions wrap across lines with and without the backslash.
        if not continued and buf.count("(") <= buf.count(")"):
            flush()
    if pending:
        flush()
    return "\n".join(kept) + "\n"


# The actions after ``generate_network`` that change the state a run starts
# from, which :func:`generation_source` drops with the rest of the experiment
# (issue #1366). Saved and reset as BNG2.pl does, so the no-op
# ``saveConcentrations(); resetConcentrations()`` a file puts before its only
# ``simulate`` changes nothing. Every experiment verb is a run, ``bifurcate``
# too: ``toggle.bngl``'s only run is one.
_SPECIES_SETS = frozenset({"setconcentration", "addconcentration"})
_PARAMETER_SETS = frozenset({"setparameter"})
_SAVES = {"saveconcentrations": "species", "saveparameters": "params"}
_RESETS = {"resetconcentrations": "species", "resetparameters": "params"}


def state_changes_before_first_run(text: str) -> list[tuple[str, list[str]]]:
    """The actions after the source's ``generate_network`` that set the state
    its first run (``simulate``, ``parameter_scan`` or ``bifurcate``) starts
    from, as ``(verb, arguments)`` in source order, each argument unquoted.

    Empty when that run starts from the model as loaded: no generation call
    before it (:func:`generation_source` cuts at the run), no run after it, no
    change before the
    run, or only changes undone by a
    ``resetConcentrations``/``resetParameters`` to a state saved before them.
    A reset that undoes a change made *before* the generation call, which the
    loaded network holds, is one of the actions returned.
    """
    from bngsim.convert._protocol import _iter_action_calls, _split_top_level

    calls = [
        (verb, [a.strip().strip("\"'") for a in _split_top_level(args)])
        for verb, args in _iter_action_calls(text)
    ]
    # Where generation_source cuts: the first generation call, or a run before one.
    cut = _GENERATE_VERBS | _EXPERIMENT_VERBS
    first = next((i for i, (verb, _) in enumerate(calls) if verb.lower() in cut), None)
    if first is None or calls[first][0].lower() in _EXPERIMENT_VERBS:
        return []
    # Each kind of state: the changes in effect since the model as declared (by
    # index into *calls*), and those saved under each label, as BNG2.pl keeps
    # them. A reset to a label never saved puts back the model as declared: it
    # does for the unlabeled default, and any other is an error that stops the
    # file before its run.
    state: dict[str, list[int]] = {"species": [], "params": []}
    saved: dict[str, dict[str, list[int]]] = {"species": {}, "params": {}}
    loaded: dict[str, list[int]] = {}  # what generation_source applies
    last_reset: dict[str, int] = {}
    for i, (verb, args) in enumerate(calls):
        low = verb.lower()
        label = args[0] if args else "DEFAULT"
        if i == first:
            loaded = {kind: list(changes) for kind, changes in state.items()}
        elif i > first and low in _EXPERIMENT_VERBS:
            out: list[int] = []
            for kind, changes in state.items():
                out += [c for c in changes if c not in loaded[kind]]
                if any(c not in changes for c in loaded[kind]):
                    out.append(last_reset[kind])
            return [calls[c] for c in sorted(out)]
        elif low in _SPECIES_SETS:
            state["species"].append(i)
        elif low in _PARAMETER_SETS:
            state["params"].append(i)
        elif low in _SAVES:
            saved[_SAVES[low]][label] = list(state[_SAVES[low]])
        elif low in _RESETS:
            state[_RESETS[low]] = list(saved[_RESETS[low]].get(label, []))
            last_reset[_RESETS[low]] = i
    return []


def _value(model, text: str) -> float | None:
    """*text* evaluated in the model's arithmetic, with its parameters as loaded."""
    try:
        return float(model._core.evaluate_over_times(text, [0.0])[0])
    except Exception:
        pass
    # "inf", "nan" and "infinity" (any case, under a sign) are the model's
    # parameters where it has them, read above. Where it has none they are the
    # numbers float() reads them as, which an action that sets one always was.
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return None if math.isfinite(number) else number


def _network_spelling(pattern: str) -> str:
    """A one-compartment species pattern as the network spells it. BNGL actions
    write ``@c:A()`` or ``A()@c``; BNG2.pl's network, and the names a model loads
    from it, write ``@c::A()``."""
    m = re.fullmatch(r"\s*@(\w+)::?(.*)", pattern, re.S)
    if m is not None:
        return f"@{m.group(1)}::{m.group(2).strip()}"
    # A()@c, or a complex whose molecules all carry the one suffix: A(b!1)@c.B(a!1)@c
    parts = [re.fullmatch(r"\s*([^@]*?)\s*@(\w+)\s*", part, re.S) for part in pattern.split(".")]
    if all(parts) and len({m.group(2) for m in parts if m}) == 1:
        compartment = parts[0].group(2) if parts[0] else ""
        return f"@{compartment}::" + ".".join(m.group(1) for m in parts if m)
    return pattern.strip()


def _molecule_key(pattern: str) -> tuple[str | None, str, tuple[str, ...]] | None:
    """A one-molecule pattern's compartment, name and sorted components: the
    network names a species with its components in canonical order,
    ``LPS(CD14,LPS,MD2,TLR4)`` for an action's ``LPS(MD2,TLR4,CD14,LPS)``. A
    fixed species' ``$`` is not part of it."""
    text = _network_spelling(pattern)
    compartment = None
    m = re.fullmatch(r"@(\w+)::(.*)", text, re.S)
    if m is not None:
        compartment, text = m.group(1), m.group(2)
    m = re.fullmatch(r"\s*\$?\s*([A-Za-z_]\w*)\s*(?:\((.*)\))?\s*", text, re.S)
    if m is None or "." in text:
        return None
    parts = [c.strip() for c in (m.group(2) or "").split(",") if c.strip()]
    return compartment, m.group(1), tuple(sorted(parts))


def _species_name(model, pattern: str) -> str | None:
    """The network's name for the species *pattern* names, or ``None`` if the
    network has no such species: the one :meth:`~bngsim.Model.get_concentration`
    reads for it, which is the pattern itself, with or without a fixed species'
    ``$``, or the species it spells another way (components or molecules in
    another order, other bond labels, a compartment as ``@c:A()`` or ``A()@c``),
    as BNG2.pl's ``setConcentration`` finds it. Or else, on a model whose
    species are SBML ids, the one whose id is the molecule's name: the SBML
    bngsim writes for a network names ``A()`` ``A``, and an archive's protocol
    still says ``A()``. Raises :class:`~bngsim.ModelError`
    (``species.search_limit``) for a spelling whose lookup ran out of work."""
    try:
        return model._species_call(pattern, model._core.get_concentration)[0]
    except ModelError as e:
        if e.code == "species.search_limit":
            raise  # not looked for to the end: nothing says the network has none
    key = _molecule_key(pattern)
    if key is not None:
        for name in model.species_names:
            if "(" not in name and _molecule_key(name) == key:
                return name
    return None


def _target(model, verb: str, args: list[str]) -> tuple[str, str] | None:
    """What a ``set*``/``add*`` action writes in *model*, ``("param", name)`` or
    ``("species", the network's name)``, or ``None`` if that cannot be read."""
    if len(args) != 2:
        return None
    if verb.lower() in _PARAMETER_SETS:
        return ("param", args[0]) if args[0] in model.param_names else None
    try:
        name = _species_name(model, args[0])
    except ModelError:
        return None  # a lookup out of work: the target is not read
    return None if name is None else ("species", name)


def _keeps_loaded_value(model, target: tuple[str, str], actions) -> bool:
    """Whether *actions*, the last set of *target* and the adds after it, leave
    it at the value *model* holds."""
    kind, name = target
    held = float(model.get_param(name) if kind == "param" else model.get_concentration(name))
    value = held
    for verb, (_, text) in actions:
        new = _value(model, text)
        if new is None:
            return False
        value = value + new if verb.lower() == "addconcentration" else new
    return value == held


def dropped_state_changes(model, text: str) -> list[str]:
    """The actions of :func:`state_changes_before_first_run` that would start the
    first run somewhere other than *model*, loaded without them, starts: each
    written as in the source, in source order. They are judged by target, as
    the run meets them: a parameter's last ``setParameter``, and a species' last
    ``setConcentration`` with the ``addConcentration`` calls after it, are named
    only if they leave a value other than the loaded one. One whose effect
    cannot be read (a pattern the network does not name, a value that does not
    evaluate, a reset) counts as a change.
    """
    changes = state_changes_before_first_run(text)
    # Each target's actions in effect at the run, by index into *changes*.
    in_effect: dict[tuple[str, str], list[int]] = {}
    named: list[int] = []
    for i, (verb, args) in enumerate(changes):
        target = _target(model, verb, args)
        if target is None:
            named.append(i)
        elif verb.lower() == "addconcentration":
            in_effect.setdefault(target, []).append(i)
        else:
            in_effect[target] = [i]
    for target, indices in in_effect.items():
        if not _keeps_loaded_value(model, target, [changes[i] for i in indices]):
            named += indices
    return [
        f"{verb}({', '.join(repr(a) for a in args)})"
        for verb, args in (changes[i] for i in sorted(named))
    ]


def generate_network_call(text: str) -> str:
    """The ``generate_network`` action to run, honoring the source's own options.

    Returns the source's first ``generate_network(...)`` with ``overwrite=>1``
    appended (appended, not prepended, so it wins a duplicate key under Perl's
    last-one-wins hash semantics). When a run with a network method (ode, ssa,
    pla, psa) comes before it, or another action that generates the network
    (``writeMDL``, a ``reaction_network`` ``visualize``), the bare default is used:
    BNG2.pl generates the network there with its defaults (issue #1480), so a
    later call's ``max_iter`` does not bound it. A network-free run generates
    nothing, and the search reads past it
    (:func:`~bngsim.convert._protocol._network_generation_call`). Only that
    one call runs: BNG2.pl continues the network at a later ``generate_network``
    with ``overwrite=>1``, and the loaded network does not have what that adds.
    For a file with none at all — a network-free model that only ever calls
    ``simulate_nf``, say — the caller's timeout is what bounds an unbounded rule
    set.
    """
    from bngsim.convert._protocol import _network_generation_call

    call = _network_generation_call(text)
    args = "" if call is None else call[1].strip()

    if args.startswith("{") and args.endswith("}"):
        inner = args[1:-1].strip().rstrip(",")
        return "generate_network({" + (f"{inner},overwrite=>1" if inner else "overwrite=>1") + "})"
    # Empty, or the rarely-seen positional form — neither carries options worth
    # forwarding, so fall back to the default rather than guess at a rewrite.
    return "generate_network({overwrite=>1})"


def resolve_bng2(explicit: str | Path | None = None) -> Path:
    """BNG2.pl for a BNGL load, or :class:`~bngsim.ModelError` naming the trail.

    Not an ``ImportError``: BNG2.pl arrives from ``$BNG2_PL``/``$BNGPATH`` just as
    legitimately as from an installed PyBioNetGen, so "the ``bngl`` extra is not
    installed" is one cause among several rather than the diagnosis. The message
    lists every mechanism consulted (and names the extra among the fixes), which
    is the difference between "you have no BioNetGen" and "it is somewhere I did
    not look".
    """
    from bngsim._bngpath import resolve_bng

    r = resolve_bng(explicit)
    if not r.ok:
        raise ModelError(f"cannot load BNGL: {r.why_not()}")
    assert r.bng2_pl is not None  # implied by r.ok; for type narrowing
    return r.bng2_pl


def _bng2_library_root(bng2: Path, env: dict[str, str] | None = None) -> Path:
    """The directory BNG2.pl loads its ``Perl2`` modules and ``VERSION`` from.

    BNG2.pl's ``use lib`` takes ``$BNGPATH`` when it is set, else
    ``$BioNetGenRoot``, else the script's own directory with links resolved, and
    the subprocess inherits this environment (:func:`_bng2_env`). So a
    ``$BNGPATH`` that names another install swaps the generator under a BNG2.pl
    resolved some other way.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    for var in ("BNGPATH", "BioNetGenRoot"):
        if var in source:  # Perl's ``exists``: set, even to "", counts
            return Path(source[var] or os.sep)
    return bng2.resolve().parent


def _bng2_env() -> dict[str, str]:
    """The environment BNG2.pl runs in: this one, with a relative ``$BNGPATH`` or
    ``$BioNetGenRoot`` made absolute against this process's directory, where
    :func:`~bngsim._bngpath.resolve_bng` found BNG2.pl through it. BNG2.pl runs
    from the model's directory (issue #1494), where a relative one names
    something else.

    The working directory is read only where a relative value needs it: the
    resolver's perl check reads this environment too (issue #1761), and a process
    whose directory has been removed must still get an answer from
    ``bngsim.HAS_BNGL`` and ``capabilities()``."""
    env = dict(os.environ)
    for var in ("BNGPATH", "BioNetGenRoot"):
        value = env.get(var)
        if value and not os.path.isabs(value):
            # Joined, not normalized: ``link/..`` is the link target's parent,
            # which only the filesystem knows.
            env[var] = os.path.join(os.getcwd(), value)
    return env


#: What the cache key starts with, raised when the networks the cache holds can
#: no longer be trusted. 2: before it, a network from a BNG2.pl that failed (cut
#: short, a print_iter snapshot, one an earlier generate_network wrote) was
#: cached as the model's, so every entry is made again once (issue #2016).
_CACHE_GENERATION = b"bngsim-bngl-cache-2\0"


def _cache_key(effective_bngl: str, bng2: Path, env: dict[str, str] | None = None) -> str:
    """Digest of everything that determines the generated network.

    The flattened BNGL *and* the generator: two BioNetGen releases do not have to
    agree on what a rule set expands to, so an upgrade — in place or to a
    different install — must not be served a network the previous one produced.
    The generator is BNG2.pl together with the ``Perl2`` library and ``VERSION``
    it loads, which need not sit beside it (:func:`_bng2_library_root`), and which
    a BioNetGen checkout edits in place (issue #1494).
    """
    h = hashlib.sha256()
    h.update(_CACHE_GENERATION)
    h.update(effective_bngl.encode("utf-8", "surrogateescape"))
    h.update(b"\0")
    h.update(str(bng2).encode())
    try:
        st = bng2.stat()
        h.update(f"\0{st.st_size}\0{st.st_mtime_ns}".encode())
    except OSError:  # pragma: no cover - the file was just resolved
        pass
    root = str(_bng2_library_root(bng2, env))
    files = ["VERSION"]  # relative to root, which is not hashed: a copy keys alike
    for d, dirs, names in os.walk(os.path.join(root, "Perl2")):  # 3x Path.rglob's speed
        dirs.sort()
        rel = d[len(root) :].lstrip(os.sep)
        files.extend(os.path.join(rel, n) for n in sorted(names) if n.endswith(".pm"))
    for f in files:
        try:
            st = os.stat(os.path.join(root, f))
        except OSError:
            continue
        h.update(f"\0{f}\0{st.st_size}\0{st.st_mtime_ns}".encode())
    return h.hexdigest()[:32]


def _publish(src: Path, dest: Path) -> Path:
    """Move ``src`` onto ``dest`` atomically, as the codegen cache does.

    Concurrent loads of the same model race on the same destination; each writes
    a uniquely named neighbour and ``os.replace()``s it into place, so a reader
    can never observe a half-written network. The token covers threads as well as
    processes — a parallel fitting run fans out both ways.
    """
    from bngsim import _phases

    dest.parent.mkdir(parents=True, exist_ok=True)

    def stage() -> str:
        name = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:12]}.tmp")
        name.touch(exist_ok=False)
        return str(name)

    # Registered, so a command's --deadline removes it too (#2016).
    with _phases.made(stage) as staged:
        staging = Path(staged)
        try:
            shutil.copyfile(src, staging)
            os.replace(staging, dest)
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    return dest


def bngl_to_net(
    path: str | Path,
    *,
    bng2_pl: str | Path | None = None,
    net_out: str | Path | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    cache: bool = True,
) -> Path:
    """Flatten a ``.bngl`` to a ``.net`` with ``BNG2.pl generate_network``.

    Returns the path of the generated network, which persists (see the module
    docstring on ``_net_path``): ``net_out`` when given, else the content-
    addressed entry under :data:`CACHE_DIR`, else — when that is unwritable or
    ``cache=False`` — a per-process directory removed at interpreter exit.
    """
    path = Path(path)
    if not path.exists():
        raise MissingFileError(f"BNGL file not found: {path}", path)
    # Absolute, and the environment fixed once, for the key and the run alike:
    # BNG2.pl runs from the model's directory, where a path found relative to
    # this process's names nothing (issue #1494).
    env = _bng2_env()
    bng2 = Path(resolve_bng2(bng2_pl)).absolute()
    # UTF-8, with any byte that is not passed through as it is (issue #1665):
    # BNG2.pl reads the file as bytes, so a Latin-1 comment is its to accept.
    source = read_bngl_text(path, "surrogateescape")
    effective = generation_source(source) + "\n" + generate_network_call(source) + "\n"
    # The network depends on a file the model reads, which the key cannot see:
    # an edited parameter file was served the first network (issue #1494).
    reads = _reads_other_files(effective)
    if reads:
        cache = False

    stem = path.stem or "model"
    key = _cache_key(effective, bng2, env)
    cached = CACHE_DIR / f"{stem}_{key}.net"
    if cache and cached.is_file():
        # A cache hit still serves a net_out= caller: they asked for the network
        # at a path of their choosing, not for it to be regenerated.
        return cached if net_out is None else _publish(cached, Path(net_out))

    from bngsim import _phases

    # Made and registered as one step, so a command's --deadline, which runs no
    # finally, removes it too, and none is made once it has fired (#2016).
    with _phases.made(lambda: tempfile.mkdtemp(prefix="bngsim-bngl-")) as made:
        workdir = Path(made)
        return _generate_in(
            workdir,
            path,
            stem,
            effective,
            bng2,
            env,
            timeout,
            net_out,
            cache,
            cached,
            reads,
            key,
            bare_cr_hint(source),
        )


def _generate_in(
    workdir: Path,
    path: Path,
    stem: str,
    effective: str,
    bng2: Path,
    env: dict[str, str],
    timeout: int,
    net_out: str | Path | None,
    cache: bool,
    cached: Path,
    reads: bool,
    key: str,
    hint: str = "",
) -> Path:
    """:func:`bngl_to_net` past its cache: run BNG2.pl in ``workdir``, which it
    removes, and publish the network."""
    try:
        scratch = workdir / f"{stem}.bngl"
        scratch.write_text(effective, encoding="utf-8", errors="surrogateescape")
        # BNG2.pl joins a relative prefix=> to --outdir, so prefix=>"../x"
        # climbs out of it. The output folder sits as many levels inside the
        # work folder as any prefix climbs, so the network stays this load's
        # own: beside the work folder, another load's could take its place.
        outdir = workdir.joinpath(*(["out"] * (_prefix_climb(effective) + 1)))
        outdir.mkdir(parents=True)
        try:
            net = _run_bng2(
                bng2,
                scratch,
                outdir,
                timeout=timeout,
                source_name=path.name,
                # A relative readFile() path resolves as it does for BNG2.pl run
                # from the model's own directory (issue #1494).
                cwd=path.absolute().parent,
                env=env,
                confine=workdir,
            )
        except ModelError as refused:
            # A file with a bare carriage return is one line to BNG2.pl where
            # the CR stands for a newline; its refusal says so.
            said = refused.args[0] if refused.args else None
            if hint and isinstance(said, str) and said.startswith(_BNG2_REFUSALS):
                refused.args = (said + hint, *refused.args[1:])
            raise

        if net_out is not None:
            # Populate the cache too, so a later plain load reuses this run.
            if cache:
                with contextlib.suppress(OSError):
                    _publish(net, cached)
            return _publish(net, Path(net_out))
        if cache:
            try:
                return _publish(net, cached)
            except OSError:
                # An unwritable cache is a degradation, not a failure: fall back
                # to the per-process directory so the load still succeeds and
                # _net_path still points at a real file.
                pass
        # The key cannot tell two read models' networks apart either, so each
        # directory's gets its own file: two loads of one driver in different
        # directories wrote the same path (issue #1494). One per directory,
        # where one per load left a file for every load of a reloaded model.
        where = ""
        if reads:
            where = "_" + hashlib.sha256(str(path.absolute().parent).encode()).hexdigest()[:12]
        return _publish(net, _session_dir() / f"{stem}_{key}{where}.net")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# How _run_bng2's messages begin where BNG2.pl itself stopped or wrote nothing:
# the refusals a bare carriage return can be behind, as a timeout is not.
_BNG2_REFUSALS = ("BNG2.pl failed on ", "BNG2.pl generated no network from ")


def _run_bng2(
    bng2: Path,
    scratch: Path,
    workdir: Path,
    *,
    timeout: int,
    source_name: str,
    cwd: Path,
    env: dict[str, str],
    confine: Path | None = None,
) -> Path:
    """Run ``BNG2.pl`` on ``scratch`` from ``cwd`` and return the ``.net`` it wrote.

    Its output goes to ``--outdir``, so ``cwd`` decides only how a relative path
    the model reads (``readFile``) resolves. With ``confine``, a network that
    BNG2.pl wrote outside that folder is refused: a path other loads share
    (an absolute ``prefix=>``) may hold another load's network by the time it
    is read, or one being written again.
    """
    from bngsim import _phases

    # Kept in this process's group, so a caller that kills the group stops it
    # too. A command's --deadline (issue #2016) kills it, and where ps can list
    # them, anything it started (a perl wrapper's own perl).
    try:
        with _phases.phase("generate"):

            def start() -> subprocess.Popen[str]:
                return subprocess.Popen(
                    ["perl", str(bng2), "--outdir", str(workdir), str(scratch)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    cwd=str(cwd),
                    env=env,
                    # Every byte kept, so a path BNG2.pl prints names the file it
                    # wrote (printed_paths); its messages are shown with
                    # shown(), as "replace" showed them.
                    encoding="utf-8",
                    errors="surrogateescape",
                )

            with _phases.started(start, lambda p: p.kill()) as child:
                try:
                    out, err = child.communicate(timeout=timeout)
                except BaseException:
                    # As subprocess.run does on POSIX: wait for BNG2.pl, not for
                    # its pipes, which a process it started may hold open.
                    child.kill()
                    child.wait()
                    for pipe in (child.stdout, child.stderr):
                        if pipe is not None:
                            with contextlib.suppress(OSError):
                                pipe.close()
                    raise
        proc: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
            child.args, child.returncode, out, err
        )
    except subprocess.TimeoutExpired as e:
        raise ModelError(
            f"BNG2.pl generate_network timed out after {timeout}s on {source_name} — "
            "the rule set may generate an unbounded network. Bound it in the "
            "source (max_iter/max_agg/max_stoich on a generate_network before any "
            "run with a network method, which from_bngl forwards), raise timeout=, "
            "or simulate it network-free with NFsim instead."
        ) from e

    if proc.returncode != 0:
        # BNG2.pl stopped on an error, or was killed. Nothing is run after the
        # generate_network the loader appends, so the run did not reach it, and
        # any network there is a cut-short file, a print_iter snapshot, or one an
        # earlier generate_network wrote, before the actions that change it (a
        # read file's own setParameter): never taken, and never cached
        # (issue #2016 review). validate="bng2" runs actions after its network
        # and takes one BNG2.pl said it wrote (convert/_bng2.py).
        tail = shown((proc.stdout or "")[-1200:] + (proc.stderr or "")[-600:]).strip()
        raise ModelError(
            f"BNG2.pl failed on {source_name} (exit {proc.returncode}), so no network it "
            f"may have written is used. BNG2.pl said:\n{tail}{_tfun_hint(proc, bng2)}"
        )

    # The network is the last one BNG2.pl says it wrote: the generate_network
    # the loader appends runs last, after any a read file holds, whose network
    # (written before the setParameter after it) is not the model, and after
    # every print_iter snapshot (issue #2016 review; main took the first). It
    # is taken where BNG2.pl says, a prefix=> that names another folder too.
    # Where the path it printed names no file (perl encoded its output, or
    # printed another code page, and no reading of it is a file there), the
    # network is found as main found it, but only where every .net BNG2.pl
    # wrote was that one file: an earlier one is never stood in for the last.
    # Where BNG2.pl says nothing, the expected name, or the one .net there.
    said = last_network(proc.stdout)
    if said is not None:
        for name in printed_paths(said):
            net = Path(name) if os.path.isabs(name) else cwd / name
            if net.is_file():
                if confine is not None and not _inside(net, confine):
                    raise ModelError(
                        f"BNG2.pl wrote the network of {source_name} to {shown(said)}, "
                        "outside the loader's own folder (an absolute prefix=>), where "
                        "another load may write the same file, so it is not used. "
                        "Drop the prefix=> option, or make it a relative one."
                    )
                return net
        if len(set(net_files_written(proc.stdout))) > 1:
            raise ModelError(
                f"BNG2.pl said it wrote the network of {source_name} to {shown(said)}, and "
                "no file is there by that name, so no other network it wrote is used"
            )
    net = workdir / f"{scratch.stem}.net"
    if not net.is_file():
        found = sorted(workdir.glob("*.net"))
        if len(found) == 1:
            net = found[0]
    if not net.is_file():
        tail = shown((proc.stdout or "")[-1200:] + (proc.stderr or "")[-600:]).strip()
        raise ModelError(
            f"BNG2.pl generated no network from {source_name} (exit {proc.returncode}). "
            f"BNG2.pl said:\n{tail}{_tfun_hint(proc, bng2)}"
        )
    return net


def _tfun_hint(proc: subprocess.CompletedProcess[str], bng2: Path) -> str:
    """Where BNG2.pl aborted on a tfun() it is too old to read, a line saying
    so, for the error it ends with; else nothing. BioNetGen 2.9.3 and earlier
    read no tfun() in a BNGL file (issue #1674); 2.9.5 says the same of a
    tfun() it cannot parse, so its version, from its banner, decides."""
    banner = re.search(r"BioNetGen version (\d+(?:\.\d+)+)", proc.stdout or "")
    if (
        banner is not None
        and tuple(int(x) for x in banner.group(1).split(".")) < (2, 9, 5)
        and re.search(
            r"Expecting operator argument in [^\n]*(?<![\w.])tfun\s*\(",
            (proc.stdout or "") + (proc.stderr or ""),
        )
    ):
        return (
            f"\ntfun() in a BNGL file needs BioNetGen 2.9.5 or later, and {bng2} is "
            f"BioNetGen {banner.group(1)}: point $BNGPATH at BioNetGen 2.9.7."
        )
    return ""


#: A prefix=> option's value, quoted either way.
_PREFIX = re.compile(r"""\bprefix\s*=>\s*(["'])(.*?)\1""")


def _prefix_climb(text: str) -> int:
    """How many folders up any ``prefix=>`` in *text* can reach from
    ``--outdir``: the most ``..`` parts in one value (an upper bound on how
    far each climbs)."""
    return max(
        (
            sum(part == ".." for part in re.split(r"[\\/]", value))
            for _, value in _PREFIX.findall(text)
        ),
        default=0,
    )


def _inside(path: Path, folder: Path) -> bool:
    """Whether *path*, its links followed, lies in *folder*."""
    real, top = os.path.realpath(path), os.path.realpath(folder)
    return os.path.commonpath([real, top]) == top


_WROTE = "Wrote network in net format to "

#: Every .net BNG2.pl writes, it writes in writeFile, which says so once the
#: file is whole: "Wrote network in net format to F." (generate_network,
#: writeNetwork), "Wrote model and network ..." or "Wrote model ..." (writeFile
#: of format net with the model).
_NET_WRITE = re.compile(r"Wrote (?:model and network|network|model) in net format to (.*)\.")


def last_network(stdout: str | None) -> str | None:
    """The path of the last network BNG2.pl said it wrote, as it said it
    ("Wrote network in net format to /out/m.net."), if any."""
    last = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if line.startswith(_WROTE):
            last = line[len(_WROTE) :].rstrip(".")
    return last


def net_files_written(stdout: str | None) -> list[str]:
    """Every .net file BNG2.pl said it wrote, as it said it, in order."""
    found: list[str] = []
    for line in (stdout or "").splitlines():
        match = _NET_WRITE.fullmatch(line.strip())
        if match:
            found.append(match.group(1))
    return found


def printed_paths(said: str) -> list[str]:
    """The paths a path BNG2.pl printed may be, read from its output as UTF-8
    with every other byte kept (``surrogateescape``): the bytes it printed, as
    this system names files; those bytes where perl encoded its output
    (``PERL_UNICODE``, ``-C``), which writes each byte of a path it was given
    as a character of its own, in UTF-8; and on Windows, each of those read
    in the ANSI code page, which perl prints a path in. A path BNG2.pl wrote
    is one of them; one that names no file is not taken for another."""
    printed = said.encode("utf-8", "surrogateescape")
    raws = [printed]
    with contextlib.suppress(UnicodeError):
        raws.append(said.encode("latin-1"))  # perl's encoding undone
    decoders: list[Callable[[bytes], str]] = [os.fsdecode]
    if os.name == "nt":
        decoders.append(lambda raw: raw.decode("mbcs"))
    paths: list[str] = []
    for raw in raws:
        for decode in decoders:
            with contextlib.suppress(UnicodeError):
                path = decode(raw)
                if path not in paths:
                    paths.append(path)
    return paths


def shown(text: str) -> str:
    """BNG2.pl's output, read with every byte kept, as a message shows it: a
    byte that is not UTF-8 as U+FFFD."""
    return text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def finished_network(stdout: str | None, name: str) -> bool:
    """Whether BNG2.pl's last ``generate_network`` finished writing the network
    *name*: the last network it says it wrote after the last
    ``ACTION: generate_network`` it began is that file (by name: a print_iter
    snapshot is m_1.net, not m.net, read as :func:`printed_paths` reads it).
    A later action that fails leaves that network as it was; a generate_network
    begun again and stopped before it said so leaves one that may be cut
    short."""
    done: str | None = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if line.startswith("ACTION: generate_network"):
            done = None
        elif line.startswith(_WROTE):
            done = line[len(_WROTE) :].rstrip(".")
    return done is not None and any(os.path.basename(path) == name for path in printed_paths(done))


_TFUN_CALL_RE = re.compile(r"(?<![\w.])tfun\(")
_NUMBER_RE = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_NAME_RE = re.compile(r"[A-Za-z_]\w*")
# A 0.0 as BioNetGen's `s/\b0\.0\b/tfun(...)/` finds one.
_ZERO_POINT_ZERO_RE = re.compile(r"(?<!\w)0\.0(?!\w)")


def _strip_net_comment(text: str) -> str:
    """``text`` up to its first ``#`` outside quotes: BNG2.pl's ``# Constant``."""
    quote = ""
    for i, c in enumerate(text):
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == "#":
            return text[:i].strip()
    return text.strip()


def _outside_tfun(expr: str, mark: str) -> str:
    """``expr`` with each ``tfun(...)`` call replaced by ``mark``."""
    out: list[str] = []
    i = 0
    while (m := _TFUN_CALL_RE.search(expr, i)) is not None:
        out += [expr[i : m.start()], mark]
        j, depth, quote = m.end(), 1, ""
        while j < len(expr) and depth:
            c = expr[j]
            if quote:
                quote = "" if c == quote else quote
            elif c in "'\"":
                quote = c
            elif c in "([":
                depth += 1
            elif c in ")]":
                depth -= 1
            j += 1
        i = j
    out.append(expr[i:])
    return "".join(out)


_QUOTED_RE = re.compile(r"('[^']*'|\"[^\"]*\")")


def _by_value(expr: str) -> str:
    """``expr`` with its numbers written by value, as BioNetGen compares them,
    outside quotes: ``'1.tfun'`` and ``'01.tfun'`` are two files."""
    parts = _QUOTED_RE.split(expr)
    return "".join(
        part if i % 2 else _NUMBER_RE.sub(lambda n: repr(float(n.group())), part)
        for i, part in enumerate(parts)
    )


def _as_bng2_compares(expr: str) -> str:
    """``expr`` as BioNetGen 2.9.5 and 2.9.6 compare two functions: each ``tfun(...)``
    call read as the number 0, since it parses a table into a ``0.0``
    placeholder and keeps the table apart, and numbers by value."""
    return _by_value(_outside_tfun(expr, "0"))


#: The comment on the first line of a network (``# Created by BioNetGen 2.9.7``).
_NET_STAMP_RE = re.compile(r"#\s*Created by BioNetGen\s+(\d+(?:\.\d+)+)")


def _refuse_bng2_table_faults(net: Path, source_name: str) -> None:
    """Refuse a network into which BioNetGen 2.9.5 or 2.9.6 wrote a table wrongly
    (issue #1674 review). BNG2.pl's own simulate runs the same wrong network.
    BioNetGen 2.9.7 writes each of these shapes as the model has it, so a network
    that says 2.9.7 or later wrote it is not looked at.

    - **A table where the model's 0.0 was.** BioNetGen 2.9.5 and 2.9.6 parse a
      ``tfun()`` into a ``0.0`` placeholder and write the table back over the first
      ``0.0`` in the expression, so ``max(0.0, tfun("f.tfun", time) - 15)`` is
      written ``max(tfun('f.tfun',time),(0.0-15))``. An expression with a
      ``tfun()`` and a ``0.0`` of its own is refused; ``0`` is written as given.
    - **Two rules' tables as one.** BNG2.pl merges the reactions two rules make
      when their rate laws are equivalent, and BioNetGen 2.9.5 and 2.9.6 compare
      functions with each ``tfun()`` read as 0: ``f1() = tfun("a.tfun", time)``
      and ``f2() = tfun("b.tfun", time)`` are one function to it, so the
      reaction both rules make runs ``2*f1`` and ``f2``'s table is lost, with
      only a "Duplicate of rxn" warning. The rules a reaction stands for are in
      its comment, ``#_R1,_R2``; the rate laws they had are not in the network,
      so a reaction of more than one rule whose function has such a twin is
      refused.
    """
    functions: dict[str, str] = {}
    tables: dict[str, str] = {}
    block = ""
    merged: list[tuple[str, str, list[str]]] = []
    with open(net, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not block and (stamp := _NET_STAMP_RE.match(line)):
                if tuple(int(x) for x in stamp.group(1).split(".")) >= (2, 9, 7):
                    return
                continue
            words = line.split()
            if len(words) == 2 and words[0] in ("begin", "end"):
                block = words[1] if words[0] == "begin" else ""
                # BNG2.pl writes the parameters and functions before the
                # species and reactions, and only a table is written wrongly.
                if block in ("species", "reactions") and not tables:
                    return
                continue
            if not words or words[0].startswith("#"):
                continue
            if block in ("parameters", "functions") and len(words) >= 3:
                # The whole expression: a file name may hold a blank.
                expr = _strip_net_comment(line.split(None, 2)[2])
                name = words[1].split("(", 1)[0]
                if block == "functions":
                    functions[name] = expr
                if _TFUN_CALL_RE.search(expr):
                    tables[name] = expr
            elif block == "reactions" and len(words) >= 5 and words[4].startswith("#"):
                rules = list(dict.fromkeys(words[4][1:].split(",")))
                if len(rules) > 1:
                    merged.append((words[0], words[3], rules))
    for name, expr in tables.items():
        if len(_TFUN_CALL_RE.findall(expr)) > 1:
            raise ModelError(
                f"BNG2.pl wrote {name} = {expr} into the network of {source_name}: more "
                "than one tfun() in one expression, and BioNetGen 2.9.5 and 2.9.6 may "
                "write them in each other's places ((tfun(B)+1)/(tfun(A)+1) is written "
                "(tfun(A)+1)/(tfun(B)+1)). BNGsim refuses the network rather than run it. "
                "BioNetGen 2.9.7 writes them right. Or put each table in a function of "
                "its own, fa() = tfun(...), and combine the functions: (fb()+1)/(fa()+1).",
                code="model.unsupported_construct",
                details={"constructs": [{"construct": f"{name} = {expr}", "where": "tfun()"}]},
            )
        if _ZERO_POINT_ZERO_RE.search(_outside_tfun(expr, "tfun()")):
            raise ModelError(
                f"BNG2.pl wrote {name} = {expr} into the network of {source_name}, and "
                "BioNetGen 2.9.5 and 2.9.6 write a table where the expression's first "
                "0.0 is: with a 0.0 of the model's own beside tfun(), the table and the "
                "0.0 may have traded places (max(0.0, tfun(...) - 15) is written "
                "max(tfun(...),(0.0-15))). BNGsim refuses the network rather than run it. "
                "Write 0 for 0.0 in the model, which BNG2.pl writes as given, or use "
                "BioNetGen 2.9.7.",
                code="model.unsupported_construct",
                details={"constructs": [{"construct": f"{name} = {expr}", "where": "0.0"}]},
            )
    if not merged:
        return
    # Functions BioNetGen 2.9.5 and 2.9.6 take for one, by how it compares them: a
    # group of more than one written form holds twins.
    compared = {name: _as_bng2_compares(e) for name, e in functions.items()}
    forms: dict[str, set[str]] = {}
    for name, e in functions.items():
        forms.setdefault(compared[name], set()).add(_by_value(e))
    for index, rate, rules in merged:
        for f in dict.fromkeys(_NAME_RE.findall(rate)):
            if f not in functions or len(forms[compared[f]]) < 2:
                continue
            twins = [
                g
                for g in functions
                if compared[g] == compared[f]
                and _by_value(functions[g]) != _by_value(functions[f])
            ]
            g = twins[0]
            raise ModelError(
                f"BNG2.pl made reaction {index} of {source_name}, rate {rate}, from rules "
                f"{', '.join(rules)}, and it may have run them all with {f}() where a rule "
                f"gave {', '.join(t + '()' for t in twins)}. BioNetGen 2.9.5 and 2.9.6 take "
                f"functions that differ only inside tfun() for one function, so it reads "
                f"{f}() = {functions[f]} and {g}() = {functions[g]} as the same and keeps one "
                "rate for the reaction the rules share. BNGsim refuses the network rather "
                "than run it with one table where the model has two. BioNetGen 2.9.7 keeps "
                "them apart. Or write each of these functions so it differs from the others "
                f"outside tfun(), for example {g}() = 1*{functions[g]}.",
                code="model.unsupported_construct",
                details={
                    "constructs": [
                        {
                            "construct": f"reaction {index} ({rate}) of rules {', '.join(rules)}",
                            "where": f"functions {', '.join([f, *twins])}",
                        }
                    ]
                },
            )


_PARAMETERS_BLOCK_RE = re.compile(
    r"^[ \t\r\f\v]*begin[ \t\r\f\v]+parameters\b(.*?)^[ \t\r\f\v]*end[ \t\r\f\v]+parameters\b",
    re.M | re.S,
)
_ANY_TFUN_RE = re.compile(r"(?<![\w.])tfun\s*\(")
_READ_FILE_ARG_RE = re.compile(
    r"\breadFile\s*\(\s*\{[^}]*?\bfile\s*=>\s*(['\"])(.*?)\1", re.IGNORECASE | re.S
)


def _refuse_tables_in_parameters(path: Path, cwd: Path, seen: set[Path] | None = None) -> None:
    """Refuse a model that declares a table in its parameters block (issue #1674
    review): BioNetGen 2.9.5 and 2.9.6 write ``kt tfun("f.tfun", time)`` into the network
    as ``kt 0.0``, and ``1 + tfun(...)`` as ``1+0.0``, with nothing said; 2.9.7
    aborts. The files a driver reads with ``readFile`` are read too, from ``cwd``, where
    BNG2.pl runs."""
    seen = set() if seen is None else seen
    path = path.absolute()
    if path in seen:
        return
    seen.add(path)
    try:
        text = read_bngl_text(path, "surrogateescape")
    except OSError:
        return
    if not _ANY_TFUN_RE.search(text) and not _READ_FILE_ARG_RE.search(text):
        return
    text = "\n".join(line.split("#", 1)[0] for line in bngl_lines(text))
    for block in _PARAMETERS_BLOCK_RE.findall(text):
        for line in bngl_lines(block):
            if _ANY_TFUN_RE.search(line):
                raise ModelError(
                    f"{path.name} declares a table in its parameters block: "
                    f"{line.strip()}. BioNetGen 2.9.5 and 2.9.6 write a tfun() there into the "
                    "network as 0.0, with nothing said, and later versions stop at it. "
                    "Declare the table in the functions block, as F() = tfun(...), and use "
                    "F() where the parameter was.",
                    code="model.unsupported_construct",
                    details={"constructs": [{"construct": line.strip(), "where": str(path)}]},
                )
    for _, name in _READ_FILE_ARG_RE.findall(text):
        _refuse_tables_in_parameters(cwd / name, cwd, seen)


def load_bngl(
    path: str | Path,
    *,
    bng2_pl: str | Path | None = None,
    net_out: str | Path | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    cache: bool = True,
    defer_jacobian: bool | None = None,
):
    """Generate the network for ``path`` and load it through ``Model.from_net``."""
    from bngsim._model import (
        Model,
        _file_text,
        _folded_at_load,
        _folded_at_load_in,
        _record_source,
    )

    _refuse_tables_in_parameters(Path(path), Path(path).absolute().parent)
    net = bngl_to_net(path, bng2_pl=bng2_pl, net_out=net_out, timeout=timeout, cache=cache)
    _refuse_bng2_table_faults(net, Path(path).name)
    # BNG2.pl reads a relative tfun('file') from the directory it runs in, the
    # model's, and writes the name as the model gave it; the network is loaded
    # from the cache or net_out, so its table files are read from the model's
    # directory too (issue #1674).
    model = Model.from_net(
        net,
        defer_jacobian=defer_jacobian,
        table_dir=os.path.dirname(os.path.abspath(os.fspath(path))),
    )
    # Issue #1792: a parameter folded when an SBML model was loaded is marked in
    # a comment on its line, which BNG2.pl does not carry into its network.
    model._frozen_params.update(
        _folded_at_load(_folded_at_load_in(_file_text(path), bngl=True), model._core)
    )
    # Issue #1705: the model came from the .bngl, by way of the network BNG2.pl wrote.
    _record_source(model, "bngl", path=path, network=os.path.abspath(os.fspath(net)))
    return model
