#!/usr/bin/env python3
"""Refresh or summarize the vendored NFsim tree from a local NFsim Git checkout."""

from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# The bngsim checkout itself: scripts/ sits directly under it. Derive it from
# this file, not as <parent>/bngsim, which names a missing directory in a
# checkout called anything else and the other checkout in a clone beside one
# (GH #864).
BNGSIM_ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = BNGSIM_ROOT / "third_party" / "nfsim"
PATCHES_DIR = BNGSIM_ROOT / "scripts" / "nfsim_vendor_patches"
METADATA_NAME = "VENDOR.json"
DEFAULT_NFSIM_REPO = Path("/tmp/nfsim-vendor-candidate")
DEFAULT_VENDOR_REF = "bngsim/vendor"
DEFAULT_UPSTREAM_REMOTE = "https://github.com/RuleWorld/nfsim.git"
DEFAULT_UPSTREAM_BASE_REF = "origin/master"
TRIPWIRE_REMEDIATION = (
    "Direct edits to bngsim/third_party/nfsim/ are not supported. "
    "Apply changes via bngsim/scripts/vendor_nfsim.py instead:\n"
    "  1. Land the change on the NFsim-side `bngsim/vendor` branch.\n"
    "  2. Re-export the patch series under "
    "bngsim/scripts/nfsim_vendor_patches/.\n"
    "  3. Update CARRY_QUEUE in this script if a new topic is needed.\n"
    "  4. Run `vendor_nfsim.py --ref bngsim/vendor` to refresh the tree.\n"
    "See bngsim/scripts/NFSIM_VENDORING.md for the full workflow."
)

INCLUDED_PATHS = (
    "CMakeLists.txt",
    "LICENSE.txt",
    "README.md",
    "src",
)

PRUNED_PATHS = (
    "src/NFtest",
    "src/NFfunction/muParser",
    "src/NFfunction/exprtk",
    "src/NFutil/MTrand/mttest.cpp",
)

CARRY_QUEUE = (
    {
        "topic": "bngsim/carry-v1143-compat",
        "kind": "local",
        "status": (
            "BNGsim selector compatibility toggle for same-seed parity with NFsim v1.14.3 CLI "
            "behavior."
        ),
        "commits": [
            {
                "commit": "c582a1889d78b22bea4d1e5702127b814628af5e",
                "summary": "bngsim: add NFsim v1.14.3 selector compat toggle",
            },
        ],
    },
    {
        "topic": "bngsim/carry-exception-safety",
        "kind": "local",
        "status": "Raise an exception instead of terminating when the global molecule limit is exceeded.",
        "commits": [
            {
                "commit": "4a663609551b13b636ded5a2347e341fd9a2c765",
                "summary": "bngsim: throw when molecule limit is exceeded",
            },
        ],
    },
    {
        "topic": "bngsim/carry-subproject-macos-arch",
        "kind": "local",
        "status": (
            "Do not force universal macOS architectures inside vendored NFsim subprojects; the "
            "embedding build owns target-architecture choice."
        ),
        "commits": [
            {
                "commit": "35a4dd4a3b5da1a7f110a2d0717c4af5b543a57d",
                "summary": "bngsim: don't force universal macOS arch in subprojects",
            },
        ],
    },
    {
        "topic": "bngsim/carry-exit-to-exception",
        "kind": "local",
        "status": (
            "Convert exit(1) calls to throw std::runtime_error across six NFsim files so malformed "
            "input and other fatal-error paths raise exceptions instead of killing the embedding "
            "host. Originally landed as PyBNF-Private bngsim 9c77d2ec (Session 29, Feb 22 2026) "
            "but written directly into bngsim/third_party/nfsim and silently reverted by 008529a7 "
            "on May 15 2026; now staged here so future vendor_nfsim.py refreshes preserve it."
        ),
        "commits": [
            {
                "commit": "9089c7ddf9200e08ed8f3e6f8eea74a68eaa5faf",
                "summary": "bngsim: convert exit(1) calls to throw std::runtime_error",
            },
        ],
    },
    {
        "topic": "bngsim/carry-shim-host-compat",
        "kind": "local",
        "status": (
            "Forward the mu::Parser ExprTk shim's BNG compatibility to the host's single source, "
            "bngsim::expr_compat, linked into the vendored NFsim target through bngsim::expression "
            "(GH #49): the leading-underscore remap and reserved-symbol mangle (DefineFun "
            "registers through them too), mratio() (which upstream's shim lacks), rint() (GH "
            "#771), literals read with the locale-independent strtod and a subnormal literal "
            "respelled (GH #1013, #1235), a bracket after a call refused with the host's "
            "message (GH #1415), and ExprTk's loops, switch and return turned off through the "
            "host's disable_non_bngl_control_structures() (GH #1489: ExprTk 1e4a80b frees a "
            "break or continue in a loop body twice). Upstream's copies (6347f13, 5a84aa3, "
            "1a40608) go; its "
            "one-statement check (9e41755, RuleWorld/nfsim#155) is kept after the host's. On the "
            "9b00d42 base this was six carries (reserved-symbol-remap, mratio-builtin, "
            "shim-rint-single-source, shim-exact-literals, shim-bracket-after-call, "
            "exprtk-definefun); upstream's own fixes conflicted with each, so they are one carry "
            "from the refresh to 1c45c85. Keep it while the host owns these."
        ),
        "commits": [
            {
                "commit": "e6b9ad1dda389349537b366d9960cb6267e0bf74",
                "summary": "bngsim: forward the ExprTk shim's BNG compatibility to the host single source",
            },
        ],
    },
    {
        "topic": "bngsim/carry-products-selector-hard-stop",
        "kind": "local",
        "status": (
            "Restore the pre-PR-85 hard load failure for include_products()/exclude_products(). "
            "Upstream origin/master now parses product-side selector blocks, but BNGsim's "
            "regression contract is still to fail loudly rather than silently change semantics "
            "mid-refresh; keep the clear 'not yet enforced in NFsim' abort until the products-side "
            "selector implementation is finished and validated deliberately."
        ),
        "commits": [
            {
                "commit": "e1669cc4faa2930a896abe147f17e437c6d7e7b4",
                "summary": "bngsim: restore hard stop for include_products/exclude_products",
            },
        ],
    },
    {
        "topic": "bngsim/carry-prune-nftest-facade",
        "kind": "local",
        "status": (
            "Prune NFtest-only headers from NFsim.hh in the vendored facade. The generated vendor "
            "export still omits src/NFtest/, but upstream NFsim.hh includes those test harness "
            "headers directly; without this carry, embedding/library builds fail on missing NFtest "
            "paths even when NFSIM_BUILD_EXECUTABLE is off."
        ),
        "commits": [
            {
                "commit": "e965945dfba579d7c01ac437c6c23cc19fa6bee6",
                "summary": "bngsim: prune NFtest headers from vendored facade",
            },
        ],
    },
    {
        "topic": "bngsim/carry-library-only-cli-trim",
        "kind": "local",
        "status": (
            "Trim standalone CLI and NFtest-only sources from NFsim's current top-level CMake "
            "build when BNGsim builds the vendored library with NFSIM_BUILD_LIBRARY=ON and "
            "NFSIM_BUILD_EXECUTABLE=OFF. The vendor export omits src/NFtest, so library-only "
            "builds must not compile NFsim.cpp, Scheduler.cpp, or the NFtest harness sources."
        ),
        "commits": [
            {
                "commit": "4eac6f50c26a7d38459070f3cc3628789cf9f194",
                "summary": "bngsim: trim CLI sources from library-only NFsim build",
            },
        ],
    },
    {
        "topic": "bngsim/carry-step-to-cache-hook",
        "kind": "local",
        "status": (
            "Restore the public System::invalidateStepToCache() compatibility hook that bngsim's "
            "session wrapper uses after parameter and species mutations. Upstream NFsim still "
            "keeps the pending stepTo() cache internally, but the method is protected again; "
            "expose the existing cache reset logic so the host build and runtime stay compatible. "
            "At 1c45c85 the public hook also clears the pending step hazard that upstream's "
            "protected copy clears."
        ),
        "commits": [
            {
                "commit": "dce3d3f9b5991a186c1d1688e4eefdb840e64b31",
                "summary": "bngsim: restore stepTo cache compatibility hook",
            },
        ],
    },
    {
        "topic": "bngsim/carry-function-build-exit-to-exception",
        "kind": "local",
        "status": (
            "Throw std::runtime_error instead of calling exit(1) where NFsim cannot build a "
            "BNG-written function or a rule that reads one: DORRxnClass/DOR2RxnClass, "
            "Observable/SpeciesObservable, LocalFunction's constructor and prepareForSimulation(), "
            "and createCompositeFunction. A local-function rate law reading both reactants, a "
            "local function reading a Species observable, a two-argument local function, or a "
            "composite function reading an observable killed the host process with no message; "
            "NFinput now fails the load and the host reports it. Same conversion as "
            "bngsim/carry-exit-to-exception, for files it left out. See bngsim GH #854's review."
        ),
        "commits": [
            {
                "commit": "a99ed34ccf4189a89c89b88a15f957984b015933",
                "summary": "bngsim: throw instead of exit(1) where a BNG-written function cannot be built",
            },
        ],
    },
    {
        "topic": "bngsim/carry-exact-total-propensity",
        "kind": "local",
        "status": (
            "Keep a total propensity that is not finite for the host to report. Upstream's "
            "DirectSelector (RuleWorld/nfsim#128 and #131, in v2.0.0) sums the running total "
            "afresh when it falls below 2^-10 of its peak, falls below 0, or has taken 4096 "
            "updates, which is what this carry did on the 9b00d42 base (GH #1666, #1672, "
            "RuleWorld/nfsim#123, #130). Summed afresh on the count, a total that is not finite (a "
            "rate law of sqrt(-1), or one that divides by an observable at 0) can be finite again "
            "before the host reads it after the step, and the run goes on with no error (GH #1818, "
            "#1788). getCheckedAtot() returns such a total as it is. The rest of the old carry is "
            "upstream's now; the peak kept at every update, the test before a pick, and stepTo's "
            "and sim's redraw on an empty pick went in the refresh to 1c45c85 (reasons in the "
            "commit). Fixtures under tests/data/nfsim/ (slow_channel_beside_fast, "
            "tiny_total_propensity, nan_once_the_fast_channel_empties, drifting_flip)."
        ),
        "commits": [
            {
                "commit": "7d92061cb67ce88e66b44d3eaa852c18db8c3b30",
                "summary": "bngsim: keep a total propensity that is not finite for the host to report",
            },
        ],
    },
    {
        "topic": "bngsim/carry-fixed-species-in-firing",
        "kind": "local",
        "status": (
            "Put a fixed species back at its count inside a firing, before the firing computes the "
            "rates it held. System::replenishFixedSpecies() ran after ReactionClass::fire() "
            "returned, so a rate that reads a fixed species was computed one short of its count: "
            "B() -> 0 at kb*(A - 50) with $A() 50, 0 for the whole run, was refused at the first "
            "A() -> 0 (GH #2256). fire() calls replenishFixedSpeciesInFiring() now, and the four "
            "call sites only sum the propensities afresh (after refreshing the local functions "
            "that read a system observable) when it changed something. The Species-observable "
            "counting this carry also did on the 9b00d42 base is upstream's at 1c45c85 (afad408; "
            "783d09e, RuleWorld/nfsim#163). Upstream's replenishing looks up each molecule's "
            "complex even when the System keeps none (complex bookkeeping off and no Species "
            "observable), and throws std::out_of_range at the first molecule put back: upstream's "
            "own program at 1c45c85 aborts with -no-bscb on any model with a fixed species "
            "(RuleWorld/nfsim#178). The carry counts complexes into the Species observables only "
            "when the System keeps them, as bngsim's session edits do. Keep it until upstream "
            "replenishes inside a firing."
        ),
        "commits": [
            {
                "commit": "e4a8b54d55964cdc24869485464cf1263bf3bc34",
                "summary": "bngsim: put a fixed species back inside a firing",
            },
        ],
    },
    {
        "topic": "bngsim/carry-evaluate-molecule-scope-on-every-molecule",
        "kind": "local",
        "status": (
            "Evaluate a local function no rule reads with species scope on every molecule of a "
            "complex where NFsim refreshes local functions by evaluating one molecule: "
            "System::evaluateAllLocalFunctions(), at the end of setup and after a parameter "
            "changes, and ReactionClass::fire() without complex bookkeeping. For a function read "
            "with molecule scope only, that updated the one molecule's rates and no other. The "
            "marking that RuleWorld/nfsim#173 fixes (bngsim/carry-species-scope-marking until "
            "upstream's #174) marked nearly every function as read with species scope, which hid "
            "this on main; with that carry alone, set_param('k') on a molecule-scope homodimer "
            "left D00 11 standard errors high, a factor reading an observable no rule changes "
            "halved the rule, and a B flip without complex bookkeeping left the A that reads it "
            "stale (373 A's left where the network leaves 228; GH #519). Upstream master (1c45c85) "
            "refreshes the same way; keep it on a refresh until upstream changes that."
        ),
        "commits": [
            {
                "commit": "83d3a6caf3dd90c6d8cb789218896563e4eae95e",
                "summary": "bngsim: evaluate a molecule-scope function on every molecule of a complex",
            },
        ],
    },
    {
        "topic": "bngsim/carry-system-name-at-file",
        "kind": "local",
        "status": (
            "Check the System name where NFsim builds a file name from it (the command-line "
            "program's default output file and the propensity dump), not in the System "
            "constructors. Upstream 3527edb throws 'Path traversal detected in System name.' when "
            "a System is built with a name holding '..', '/', '\\' or ':', and NFinput names it "
            "for the model's id, which BioNetGen writes from the model's file name: "
            "egfr.v1..2.bngl did not load (GH #519). bngsim never writes a file named for the "
            "System. v2.0.1 and master (1c45c85) still check in the constructors; keep it until "
            "upstream moves the check."
        ),
        "commits": [
            {
                "commit": "cf9542f01ae64af6ffb40f381564bddb48375883",
                "summary": (
                    "bngsim: check the System name where it names a file, not when the System is "
                    "built"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-compare-profiler-scopes",
        "kind": "local",
        "status": (
            "Open no profiler scope in TemplateMolecule::compare(), the innermost, recursive "
            "matching call. The two scopes upstream opens there (35c7b88, 8c737fb, "
            "RuleWorld/nfsim#93) cost about a tenth of a run with profiling off: on RuleMonkey's "
            "rm_tlbr.bngl at 1c45c85 with LTO off, 50.3 s to 45.0 s and 10% fewer instructions, "
            "output byte-identical. bngsim never turns NFsim's profiler on. Reported as "
            "RuleWorld/nfsim#177; drop it when upstream gates or removes the scopes."
        ),
        "commits": [
            {
                "commit": "8f768cb59d2d477915f2aa194fa77488a74ae61e",
                "summary": "bngsim: open no profiler scope in TemplateMolecule::compare()",
            },
        ],
    },
    {
        "topic": "bngsim/carry-run-exit-to-exception",
        "kind": "local",
        "status": (
            "Throw std::runtime_error instead of calling exit(1) at the three sites upstream added "
            "between 9b00d42 and 1c45c85 that a model can reach during a run: "
            "ReactionClass::fire's stop where a Michaelis-Menten rule counted once per complex "
            "picks a complex holding two or more matches (RuleWorld/nfsim#149; bngsim refuses such "
            "a rule when the model is loaded, and this stop is what one the refusal misses meets), "
            "and the two stops in System's integration of a rate law that reads a table function "
            "of time (RuleWorld/nfsim#143). Same conversion as bngsim/carry-exit-to-exception and "
            "bngsim/carry-function-build-exit-to-exception."
        ),
        "commits": [
            {
                "commit": "08ee1795417b91e8e2316361cf1d755b150eef38",
                "summary": "bngsim: throw instead of exit(1) where a firing or a time table cannot go on",
            },
        ],
    },
    {
        "topic": "bngsim/carry-product-side-whatever-bookkeeping",
        "kind": "local",
        "status": (
            "Run the product-side tests whatever complex bookkeeping says: a rule whose products "
            "are written apart (A.B -> A + B) fires only where the molecules it acts on end up in "
            "different complexes, one whose products are written joined only where they stay in "
            "one, and one whose product pattern is never joined by a bond not at all, as "
            "BioNetGen's network applies them. Upstream runs them only under complex bookkeeping "
            "(RuleWorld/nfsim#103, #138, #139), so -no-bscb, which is "
            "block_same_complex_binding=False, turns them off with the reactant-side test, and a "
            "dissociation rule breaks a bond inside a ring with no error: seven tests in "
            "test_nfsim_molecularity.py fail at 1c45c85 with False and pass with True. bngsim "
            "documents False as letting a binding rule close a ring inside a complex and nothing "
            "more, so checkMolecularity() runs deletedBondsMatchProducts() and the cannot-form "
            "refusal however bookkeeping is set; the reactant-side test still follows it. The test "
            "walks bonds only and reads no complex. For a rule that deletes a bond or a molecule, "
            "the loader also places a reactant pattern the rule leaves whole, which without "
            "bookkeeping may be bonded to the others; finalize() maps it through that reactant's "
            "first transformation, adding no mapping. On the 9b00d42 base this was "
            "bngsim/carry-product-molecularity, bngsim's own test; upstream's covers every one of "
            "its cases with bookkeeping on (GH #519). Keep it while bngsim offers "
            "block_same_complex_binding=False for NFsim."
        ),
        "commits": [
            {
                "commit": "3f95aad93242e3c21081bfec9cc664c8fd2d86ee",
                "summary": (
                    "bngsim: test the products as the rule writes them whatever complex "
                    "bookkeeping says"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-negative-rate-constant",
        "kind": "local",
        "status": (
            "Refuse a negative rate constant at load and when a setParameter refreshes it, and one "
            "that is not a number at load. Upstream leaves a rule at a negative rate out at load "
            "as if its rate were zero, where a later setParameter that raises it never reaches it, "
            "and keeps one written negative after load, whose negative propensity lowers the total "
            "every other rule is drawn from. A rate law that is a function is already refused when "
            "it is negative. One made not a number after load is stored, as before, for the host "
            "to report after the step. Reported as RuleWorld/nfsim#181; drop it when upstream "
            "refuses a negative rate constant."
        ),
        "commits": [
            {
                "commit": "afc4a3e8ce668f3e2816e5199919c8933339296b",
                "summary": "bngsim: refuse a rate constant that is negative or not a number",
            },
        ],
    },
    {
        "topic": "bngsim/carry-local-function-refresh",
        "kind": "local",
        "status": (
            "Refresh a local function's value on every molecule that holds it: walk the type I "
            "molecules, not the type II ones, and mark the local functions of a composite rate law "
            "that reads a global function or a table counter that can change. "
            "ruleworld/nfsim#104's fix left both stale: a function tagged on a type its "
            "observables do not count, and fB(x)*g() or fB(x)*tfun(..., MAB). Lets bngsim run a "
            "local function that reads a changing observable outside its argument (#1062)."
        ),
        "commits": [
            {
                "commit": "6b13c1293761365b9a053ce928040afe6b56a01b",
                "summary": "bngsim: refresh every molecule that holds a local function's value",
            },
        ],
    },
    {
        "topic": "bngsim/carry-local-function-refresh-trigger",
        "kind": "local",
        "status": (
            "Walk the local functions that read a count outside their argument only when a count "
            "such a function depends on (read directly, or through the global functions and table "
            "counter of a composite rate law) moved since the last refresh, or changed after a "
            "value that reads one was taken, as a firing takes rates before it puts a fixed "
            "species back at its count; setup, and with it a snapshot restore, takes the counts "
            "again. ruleworld/nfsim#104's fix walked every molecule at every firing, since a "
            "firing takes each molecule it changes out of every observable and counts it back: a "
            "local function that read a constant total took 125 s with 10000 A and B, where it "
            "took 0.06 s before the refresh."
        ),
        "commits": [
            {
                "commit": "ba634971358787a570ac62702d88904b451c44a4",
                "summary": "bngsim: refresh local functions only when a count they read changes",
            },
        ],
    },
    {
        "topic": "bngsim/carry-new-molecule-local-functions",
        "kind": "local",
        "status": (
            "Evaluate the local functions a molecule holds when it is added after setup: by a rule "
            "that creates it, by the fixed-species top-up, or by an embedding program (bngsim's "
            "session edits call System::evaluateLocalFunctionsOnNewComplex). Without it a rule "
            "whose rate reads one never fired on such a molecule: with 0 -> C(s~0) and %x:C(s~0) "
            "-> C(s~1) fC(x), C(s~1) stayed at 0 where the network gives 21.8 at t = 10."
        ),
        "commits": [
            {
                "commit": "1017964136bdb98343a076119fe41799f3578969",
                "summary": "bngsim: give a molecule added to a running system its local-function values",
            },
        ],
    },
    {
        "topic": "bngsim/carry-negative-local-rate",
        "kind": "local",
        "status": (
            "Refuse a rate factor a local function gives a reactant that makes the rule's "
            "propensity negative, as a negative rate law that is a global function is refused. It "
            "went into the rule's sum as it was, and once the total propensity fell to zero or "
            "below the run jumped to its end with no error. Keep it until upstream refuses one."
        ),
        "commits": [
            {
                "commit": "cf7a4fd732fbbb4be94ce88c42e70579ade76056",
                "summary": "bngsim: refuse a local function that gives a reactant a negative rate",
            },
        ],
    },
    {
        "topic": "bngsim/carry-fixed-species-by-species",
        "kind": "local",
        "status": (
            "Hold a fixed ($) species as a species: the free molecules of its type in its "
            "states, made in those states and taken out only when over its count, several per "
            "type. NFsim held the type, counting a free molecule in any state, and kept one "
            "count per type: with $C(s~0) 100 and C(s~0) -> C(s~1), C(s~0) fell to 61.1 at "
            "t = 10 where the network holds it at 100, and a seeded C(s~1) beside it was taken "
            "out at the first firing. The top-up also made molecules in the states of one a "
            "rule had taken out. A fixed species with a bond, or of a population type, is "
            "refused at load. holdFixedSpeciesAtTheirCounts() lets bngsim's session edits and "
            "restores set the count held, as the network keeps a fixed species at a count an "
            "action sets. Keep it until upstream holds a fixed species by its states."
        ),
        "commits": [
            {
                "commit": "89e246ce11a701b234ed6d2929626bbae50e0b49",
                "summary": "bngsim: hold a fixed species as a species, not by its molecule type",
            },
        ],
    },
    {
        "topic": "bngsim/carry-dor2-second-flags",
        "kind": "local",
        "status": (
            "Clear a DOR2 reaction's flags for its second function-read reactant over that "
            "reactant's transformation count, not the first's. DOR2RxnClass's constructor "
            "allocates them for the second and cleared them over the first, so a FunctionProduct "
            "rule whose first reactant has more transformations wrote past the array, and one "
            "whose first has fewer read flags never set. AddressSanitizer stopped every load of "
            "a rule with a state change on the first reactant and none on the second "
            "(heap-buffer-overflow, WRITE of size 1, in DOR2RxnClass::DOR2RxnClass); a build "
            "without it wrote a byte of heap padding and ran on. Upstream master (1c45c85) has "
            "the same loop; keep it until upstream fixes it."
        ),
        "commits": [
            {
                "commit": "f3f4a284bd386bf5631c6996f48cf194ef5ecbb4",
                "summary": "bngsim: clear a DOR2 reaction's second flags over its own count",
            },
        ],
    },
    {
        "topic": "bngsim/carry-firing-without-allocation",
        "kind": "local",
        "status": (
            "Fire a reaction without allocating on the heap. Each firing listed its products "
            "in a std::list and asked whether a molecule, complex or molecule type was listed "
            "through a std::unordered_set made for it, the walk over a complex queued in a "
            "std::queue, and the pattern matcher made a std::list per walk; the allocator took "
            "about a third of an embedded run on early_fceri (GH #1810). The lists are now "
            "vectors kept from call to call, by the reaction class, transformation set or "
            "pattern, and those that can hold a whole complex (the walks, the matcher's lists "
            "and a firing's products) by the process, one of each; a pass marks the molecules "
            "and complexes it lists in place of a hash set. Two Molecule fields moved so that "
            "the mark fits where padding was, so a run takes no more memory. Every list keeps "
            "its order: each corpus model and fixture gives the "
            "same output at seed 1, complex bookkeeping on and off. Keep it until upstream "
            "drops the allocations."
        ),
        "commits": [
            {
                "commit": "541e5a4593424db648b701b81b15e938d4ef9f7e",
                "summary": "bngsim: fire a reaction without allocating on the heap",
            },
        ],
    },
    {
        "topic": "bngsim/carry-zero-rate-rule-asleep",
        "kind": "local",
        "status": (
            "List no matches for a rule while its rate is 0. bngsim hands NFsim every parameter "
            "as changeable, so NFsim keeps a rule whose rate is 0 at load, and that rule kept "
            "its reactant lists up to date at every firing though it could not fire; on "
            "blbr_heterogeneity it took a fifth of a run (GH #2357). A plain rule (BasicRxnClass, "
            "not a subclass) at rate 0 is asleep: setup and the molecule types leave it out, "
            "and tryToAdd() and remove() do nothing. updateSystemWithNewParameters() lists "
            "every match, in the order setup counts the molecules, when a rule's rate leaves 0, "
            "and lets every match go when it comes back to 0. A rate switched on before the "
            "first step gives the trajectory of a rule on at load, and each corpus model and "
            "fixture gives the same output at seed 1, complex bookkeeping on and off. Upstream "
            "keeps such a rule only when an RNF script may set its rate (#140), and then keeps "
            "its lists too; keep the carry until upstream lets a rule at rate 0 sleep."
        ),
        "commits": [
            {
                "commit": "a9ef62d261995f9d353df7be160ca387ab5b7744",
                "summary": "bngsim: list no matches for a rule while its rate is 0",
            },
        ],
    },
)

# The exit() calls left in the vendored tree, counted per file (GH #519).
# NFsim reports most errors by printing a message and calling exit(1), and that
# ends the Python process bngsim runs in. The exit-to-exception carries turn the
# calls a model can reach into throws. The calls counted here are the ones left.
# Upstream adds calls of its own (168 at 1a54f387, 174 at 9b00d42, 183 at
# 4041fbd and at 1c45c85, counted the way this check counts them over the files
# vendored here), so a refresh can bring one back where no carry covers it, and
# the byte-match check would not notice. `--verify-clean` fails
# when a file's count changes either way. A new call is turned into a throw in
# a carry, or, if bngsim cannot reach it, recorded here with the reason in the
# pull request. A call that went away is recorded here too, so the count stays
# exact.
EXIT_CALL_COUNTS: dict[str, int] = {
    "src/NFcore/NFcore.hh": 3,
    "src/NFcore/molecule.cpp": 5,
    "src/NFcore/moleculeLists/moleculeList.cpp": 1,
    "src/NFcore/reactionClass.cpp": 1,
    "src/NFcore/reactionSelector/logClassSelector.cpp": 1,
    "src/NFcore/system.cpp": 1,
    "src/NFcore/templateMolecule.cpp": 4,
    "src/NFfunction/compositeFunction.cpp": 7,
    "src/NFfunction/funcParser.cpp": 8,
    "src/NFfunction/function.cpp": 6,
    "src/NFfunction/localFunction.cpp": 6,
    "src/NFinput/parseSymRxns.cpp": 1,
    "src/NFreactions/mappings/mapping.cpp": 1,
    "src/NFreactions/mappings/mappingSet.cpp": 1,
    "src/NFreactions/reactantLists/reactantList.cpp": 3,
    "src/NFreactions/reactantLists/reactantTree.cpp": 5,
    "src/NFreactions/transformations/moleculeCreator.cpp": 2,
    "src/NFreactions/transformations/speciesCreator.cpp": 2,
    "src/NFreactions/transformations/transformation.hh": 1,
    "src/NFreactions/transformations/transformationSet.cpp": 19,
    "src/NFscheduler/Scheduler.cpp": 1,
    "src/NFsim.cpp": 1,
    "src/NFutil/conversion.cpp": 2,
    "src/nauty24/nausparse.c": 7,
    "src/nauty24/nautil.c": 5,
    "src/nauty24/nauty.c": 6,
}

EXIT_CALL_SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"})

# `exit(` and `std::exit(`, not `_exit(` or `on_exit(`: no word character before it.
EXIT_CALL_PATTERN = re.compile(r"(?<!\w)exit\s*\(")

EXIT_CALL_REMEDIATION = (
    "Each exit() call ends the Python process that runs NFsim. For a new call, "
    "either turn it into a throw in a carry (as bngsim/carry-exit-to-exception "
    "does), or, if bngsim cannot reach it, update EXIT_CALL_COUNTS in "
    "bngsim/scripts/vendor_nfsim.py and give the reason in the pull request. "
    "When a call went away, update the count. "
    "See bngsim/scripts/NFSIM_VENDORING.md, Tripwire."
)

SUMMARY_PREVIEW_LIMIT = 12


def display_path(path: Path) -> str:
    """``path`` as ``bngsim/<path under the checkout>``, whatever the checkout's name.

    The form messages and VENDOR.json use, so the recorded metadata does not
    depend on where the checkout lives (GH #864).
    """
    return f"bngsim/{path.relative_to(BNGSIM_ROOT).as_posix()}"


def run(cmd: list[str], cwd: Path | None = None, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=text,
    )


def git(nfsim_repo: Path, args: list[str]) -> str:
    return run(["git", "-C", str(nfsim_repo), *args]).stdout.strip()


def ordered_remotes(nfsim_repo: Path) -> list[str]:
    try:
        remotes = [remote for remote in git(nfsim_repo, ["remote"]).splitlines() if remote]
    except subprocess.CalledProcessError:
        return []

    ordered: list[str] = []
    for preferred in ("fork", "origin"):
        if preferred in remotes:
            ordered.append(preferred)
    for remote in remotes:
        if remote not in ordered:
            ordered.append(remote)
    return ordered


def ref_candidates(nfsim_repo: Path, ref: str) -> list[str]:
    candidates = [ref]
    if ref.startswith("refs/"):
        return candidates

    remotes = ordered_remotes(nfsim_repo)
    if not remotes:
        return candidates

    ref_prefix = ref.split("/", 1)[0]
    if ref_prefix in remotes:
        return candidates

    for remote in remotes:
        candidate = f"{remote}/{ref}"
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def resolve_ref(nfsim_repo: Path, ref: str) -> tuple[str, str]:
    attempted: list[str] = []
    for candidate in ref_candidates(nfsim_repo, ref):
        try:
            commit = git(nfsim_repo, ["rev-parse", "--verify", f"{candidate}^{{commit}}"])
            return candidate, commit
        except subprocess.CalledProcessError:
            attempted.append(candidate)

    attempted_text = ", ".join(attempted) if attempted else ref
    raise RuntimeError(f"Could not resolve NFsim ref '{ref}'. Tried: {attempted_text}")


def safe_extract_tar(data: bytes, destination: Path) -> None:
    archive_path = destination / "nfsim.tar"
    archive_path.write_bytes(data)
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            member_path = destination / member.name
            try:
                member_path.resolve().relative_to(destination.resolve())
            except ValueError as exc:
                raise RuntimeError(f"Refusing unsafe archive path: {member.name}") from exc
        archive.extractall(destination)
    archive_path.unlink()


def export_nfsim_tree(nfsim_repo: Path, commit: str, destination: Path) -> Path:
    source_dir = destination / "source"
    source_dir.mkdir()
    archive = subprocess.run(
        ["git", "-C", str(nfsim_repo), "archive", "--format=tar", commit, *INCLUDED_PATHS],
        check=True,
        capture_output=True,
    )
    safe_extract_tar(archive.stdout, source_dir)

    for rel_path in PRUNED_PATHS:
        target = source_dir / rel_path
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    return source_dir


def ensure_clean_destination(force: bool) -> None:
    # Query git from BNGSIM_ROOT, the checkout itself, never its parent: the
    # parent is not a work tree in a standalone clone -- `git -C <parent>
    # status` then exits 128 and this guard aborts the whole refresh instead
    # of checking anything, pushing everyone to --force, which skips the check
    # outright.
    if force:
        return
    rel_vendor = VENDOR_DIR.relative_to(BNGSIM_ROOT)
    status = run(["git", "status", "--porcelain", "--", str(rel_vendor)], cwd=BNGSIM_ROOT).stdout
    if status.strip():
        raise RuntimeError(
            f"{display_path(VENDOR_DIR)} has uncommitted changes. "
            "Commit/stash them or rerun with --force."
        )


def remove_children(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def copy_tree(source: Path, destination: Path) -> None:
    # shutil.copy, not copy2: `git archive` stamps every file with the commit's
    # time, and keeping that stamp makes a file older than an existing build
    # whenever the commit is, so an incremental build skips it and the old code
    # stays compiled with no warning. A copy written now is always rebuilt.
    remove_children(destination)
    for child in source.iterdir():
        target = destination / child.name
        if child.is_dir():
            shutil.copytree(child, target, copy_function=shutil.copy)
        else:
            shutil.copy(child, target)


def remote_url(nfsim_repo: Path, remote: str) -> str | None:
    try:
        return git(nfsim_repo, ["remote", "get-url", remote])
    except subprocess.CalledProcessError:
        return None


def canonical_upstream_remote(nfsim_repo: Path) -> str:
    for remote in ("upstream", "origin"):
        url = remote_url(nfsim_repo, remote)
        if url and "RuleWorld/nfsim" in url:
            return url
    return DEFAULT_UPSTREAM_REMOTE


def upstream_base_metadata(nfsim_repo: Path, commit: str) -> tuple[str, str | None]:
    try:
        resolved_base_ref, _ = resolve_ref(nfsim_repo, DEFAULT_UPSTREAM_BASE_REF)
    except RuntimeError:
        return DEFAULT_UPSTREAM_BASE_REF, None

    try:
        base_commit = git_merge_base(nfsim_repo, resolved_base_ref, commit)
    except subprocess.CalledProcessError:
        return resolved_base_ref, None

    return resolved_base_ref, base_commit


def metadata(nfsim_repo: Path, ref: str, commit: str) -> dict:
    base_ref, base_commit = upstream_base_metadata(nfsim_repo, commit)
    return {
        "name": "NFsim",
        "vendored_path": "bngsim/third_party/nfsim",
        "source": {
            "local_checkout": str(nfsim_repo),
            "upstream_remote": canonical_upstream_remote(nfsim_repo),
            "local_origin_remote": remote_url(nfsim_repo, "origin"),
            "fork_remote": remote_url(nfsim_repo, "fork"),
            "branch_or_ref": ref,
            "commit": commit,
            "base_ref": base_ref,
            "base_commit": base_commit,
        },
        "imported_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "pruning": {
            "included_paths": list(INCLUDED_PATHS),
            "excluded_paths": list(PRUNED_PATHS),
        },
        "carry_queue": list(CARRY_QUEUE),
    }


def write_metadata(nfsim_repo: Path, ref: str, commit: str) -> None:
    data = metadata(nfsim_repo, ref, commit)
    metadata_path = VENDOR_DIR / METADATA_NAME
    metadata_path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")


def load_vendor_metadata() -> dict | None:
    metadata_path = VENDOR_DIR / METADATA_NAME
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Could not parse {metadata_path}: {exc}") from exc


def files_differ(left: Path, right: Path) -> bool:
    if left.is_dir() != right.is_dir():
        return True
    if left.is_dir():
        return False
    return not filecmp.cmp(left, right, shallow=False)


def compare_trees(expected: Path, actual: Path) -> list[str]:
    differences: list[str] = []
    expected_paths = {
        path.relative_to(expected) for path in expected.rglob("*") if path.name != METADATA_NAME
    }
    actual_paths = {
        path.relative_to(actual) for path in actual.rglob("*") if path.name != METADATA_NAME
    }
    for rel_path in sorted(expected_paths | actual_paths):
        expected_path = expected / rel_path
        actual_path = actual / rel_path
        if rel_path not in expected_paths:
            differences.append(f"extra: {rel_path}")
        elif rel_path not in actual_paths:
            differences.append(f"missing: {rel_path}")
        elif files_differ(expected_path, actual_path):
            differences.append(f"changed: {rel_path}")
    return differences


def difference_counts(differences: list[str]) -> dict[str, int]:
    counts = {"changed": 0, "missing": 0, "extra": 0}
    for diff in differences:
        status, _, _ = diff.partition(":")
        counts[status] = counts.get(status, 0) + 1
    return counts


def path_in_scope(rel_path: str, prefixes: tuple[str, ...]) -> bool:
    return any(rel_path == prefix or rel_path.startswith(f"{prefix}/") for prefix in prefixes)


def is_vendored_surface_path(rel_path: str) -> bool:
    return path_in_scope(rel_path, INCLUDED_PATHS) and not path_in_scope(rel_path, PRUNED_PATHS)


def git_lines(nfsim_repo: Path, args: list[str]) -> list[str]:
    output = git(nfsim_repo, args)
    return [line for line in output.splitlines() if line]


def git_merge_base(nfsim_repo: Path, left: str, right: str) -> str:
    return git(nfsim_repo, ["merge-base", left, right])


def git_ahead_behind_counts(nfsim_repo: Path, left: str, right: str) -> tuple[int, int]:
    output = git(nfsim_repo, ["rev-list", "--left-right", "--count", f"{left}...{right}"])
    left_count, right_count = output.split()
    return int(left_count), int(right_count)


def git_changed_paths(nfsim_repo: Path, left: str, right: str) -> list[str]:
    return git_lines(nfsim_repo, ["diff", "--name-only", f"{left}...{right}"])


def format_resolved_ref(requested_ref: str | None, resolved_ref: str, commit: str) -> str:
    if requested_ref and requested_ref != resolved_ref:
        return f"{resolved_ref} (resolved from {requested_ref}) @ {commit}"
    return f"{resolved_ref} @ {commit}"


def default_summary_baseline() -> tuple[str, str, str | None] | None:
    current_metadata = load_vendor_metadata()
    if not current_metadata:
        return None

    source = current_metadata.get("source", {})
    commit = source.get("commit")
    if not commit:
        return None

    label = source.get("branch_or_ref") or commit
    base_commit = source.get("base_commit")
    return label, commit, base_commit


def print_preview(header: str, items: list[str], limit: int = SUMMARY_PREVIEW_LIMIT) -> None:
    if not items:
        return
    preview = items[:limit]
    print(f"{header} ({len(preview)} of {len(items)}):")
    for item in preview:
        print(f"  {item}")


def print_summary(
    nfsim_repo: Path,
    requested_ref: str,
    resolved_ref: str,
    commit: str,
    differences: list[str],
    compare_ref: str | None,
) -> None:
    print("NFsim vendoring summary")
    print(f"Candidate ref: {format_resolved_ref(requested_ref, resolved_ref, commit)}")

    baseline = default_summary_baseline()
    if baseline is None:
        print(f"Current vendored source: unavailable (missing {METADATA_NAME})")
    else:
        current_label, current_commit, current_base_commit = baseline
        print(f"Current vendored source: {current_label} @ {current_commit}")
        if current_base_commit:
            print(f"Current vendored base commit: {current_base_commit}")

    print()
    print(f"Tree delta vs {display_path(VENDOR_DIR)}:")
    counts = difference_counts(differences)
    print(f"  total differences: {len(differences)}")
    print(f"  changed: {counts.get('changed', 0)}")
    print(f"  missing: {counts.get('missing', 0)}")
    print(f"  extra: {counts.get('extra', 0)}")
    if differences:
        print_preview("Sample tree differences", differences)
    else:
        print("  no differences")

    compare_label: str | None = None
    compare_commit: str | None = None
    compare_requested = compare_ref
    if compare_ref:
        compare_label, compare_commit = resolve_ref(nfsim_repo, compare_ref)
    elif baseline is not None:
        compare_label, compare_commit, _ = baseline

    if compare_label is None or compare_commit is None:
        return

    changed_paths = sorted(git_changed_paths(nfsim_repo, compare_commit, commit))
    vendored_paths = [path for path in changed_paths if is_vendored_surface_path(path)]
    left_count, right_count = git_ahead_behind_counts(nfsim_repo, compare_commit, commit)
    merge_base = git_merge_base(nfsim_repo, compare_commit, commit)

    print()
    print("Git range impact:")
    print(
        f"  compare ref: {format_resolved_ref(compare_requested, compare_label, compare_commit)}"
    )
    print(f"  merge base: {merge_base}")
    print(f"  compare-only commits: {left_count}")
    print(f"  candidate-only commits: {right_count}")
    print(f"  files changed: {len(changed_paths)}")
    print(f"  vendored-surface files changed: {len(vendored_paths)}")
    if vendored_paths:
        print_preview("Sample vendored-surface paths", vendored_paths)


def expected_carry_commit_count() -> int:
    return sum(len(topic["commits"]) for topic in CARRY_QUEUE)


def patch_series_files() -> list[Path]:
    return sorted(PATCHES_DIR.glob("*.patch"))


def patch_series_summaries() -> list[str]:
    summaries: list[str] = []
    for path in patch_series_files():
        with path.open() as fh:
            subject_parts: list[str] = []
            for line in fh:
                if line.startswith("Subject:"):
                    subject = line[len("Subject:") :].strip()
                    subject = re.sub(r"^\[PATCH[^\]]*\]\s*", "", subject)
                    subject_parts.append(subject)
                    continue
                if subject_parts:
                    if line.startswith(" "):
                        subject_parts.append(line.strip())
                        continue
                    break
        summaries.append(" ".join(subject_parts))
    return summaries


def verify_carry_queue_matches_patches() -> list[str]:
    """Cross-check CARRY_QUEUE against bngsim/scripts/nfsim_vendor_patches/.

    Returns a list of human-readable problems (empty if consistent).
    """
    problems: list[str] = []
    patches = patch_series_files()
    expected_n = expected_carry_commit_count()
    if len(patches) != expected_n:
        problems.append(
            f"patch series has {len(patches)} *.patch files but CARRY_QUEUE "
            f"lists {expected_n} commits — they must match"
        )

    patch_summaries = patch_series_summaries()
    patch_summary_set = {s for s in patch_summaries if s}
    for topic in CARRY_QUEUE:
        for entry in topic["commits"]:
            summary = entry.get("summary", "")
            if summary and summary not in patch_summary_set:
                problems.append(
                    f"CARRY_QUEUE topic {topic['topic']!r} references commit "
                    f"summary {summary!r}, but no patch in the series has that "
                    f"Subject line — has the patch been re-exported after a "
                    f"summary change?"
                )
    return problems


def blank_comments_and_literals(text: str) -> str:
    """C or C++ source with the insides of comments and literals made blank.

    Every newline is kept, so a match's line number is its line in the file.
    A string or character literal still open at the end of a line ends there,
    so a stray quote (an apostrophe in a ``#warning``) cannot blank the rest of
    the file. Not recognized, since neither the vendored tree nor upstream has
    any: raw string literals, digit separators (``1'000`` opens a character
    literal that blanks the rest of its line), and a ``//`` comment continued
    onto the next line by a trailing backslash.
    """
    out: list[str] = []
    state = "code"  # or "line", "block", or the quote that opened a literal
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt in ("/", "*"):
                state = "line" if nxt == "/" else "block"
                out.append("  ")
                i += 2
                continue
            if c in "\"'":
                state = c
            out.append(c)
        elif state == "line":
            if c == "\n":
                state = "code"
            out.append(c if c == "\n" else " ")
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
                continue
            out.append(c if c == "\n" else " ")
        else:
            if c == "\\" and nxt:
                out.append(" " + ("\n" if nxt == "\n" else " "))
                i += 2
                continue
            if c in (state, "\n"):
                state = "code"
                out.append(c)
            else:
                out.append(" ")
        i += 1
    return "".join(out)


def exit_call_lines(root: Path) -> dict[str, list[int]]:
    """The line of every exit() call under ``root/src``, keyed by path from ``root``."""
    calls: dict[str, list[int]] = {}
    src = root / "src"
    if not src.is_dir():
        return calls
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.suffix not in EXIT_CALL_SOURCE_SUFFIXES:
            continue
        code = blank_comments_and_literals(path.read_text(encoding="utf-8", errors="replace"))
        lines = [code.count("\n", 0, m.start()) + 1 for m in EXIT_CALL_PATTERN.finditer(code)]
        if lines:
            calls[path.relative_to(root).as_posix()] = lines
    return calls


def verify_exit_call_counts(root: Path | None = None) -> list[str]:
    """Each file whose exit() calls no longer number what EXIT_CALL_COUNTS says.

    ``root`` defaults to the vendored tree.
    """
    found = exit_call_lines(VENDOR_DIR if root is None else root)
    problems: list[str] = []
    for rel in sorted(set(found) | set(EXIT_CALL_COUNTS)):
        lines = found.get(rel, [])
        expected = EXIT_CALL_COUNTS.get(rel, 0)
        if len(lines) != expected:
            where = f" (line {', '.join(map(str, lines))})" if lines else ""
            problems.append(
                f"{rel}: {len(lines)} exit() calls{where}; EXIT_CALL_COUNTS says {expected}"
            )
    return problems


def rebuild_candidate_from_patches(nfsim_repo: Path) -> tuple[Path, str]:
    """Replay the patch series on top of origin/master in a temp checkout.

    Returns the temp checkout path and the resulting commit hash.
    """
    base_ref, base_commit = upstream_base_metadata(nfsim_repo, "HEAD")
    if base_commit is None:
        raise RuntimeError(
            f"Could not resolve upstream base ref {base_ref!r} in {nfsim_repo}. "
            "Ensure the canonical RuleWorld remote is configured and fetched."
        )

    tmp_dir = tempfile.mkdtemp(prefix="vendor-nfsim-strict-")
    tmp_repo = Path(tmp_dir) / "nfsim"
    run(["git", "clone", "--quiet", str(nfsim_repo), str(tmp_repo)])
    run(["git", "-C", str(tmp_repo), "checkout", "--quiet", "-B", "bngsim/vendor", base_commit])
    patches = patch_series_files()
    if not patches:
        raise RuntimeError(f"No *.patch files found in {PATCHES_DIR}")
    am_cmd = ["git", "-C", str(tmp_repo), "am", "--quiet", *[str(p) for p in patches]]
    completed = subprocess.run(am_cmd, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        subprocess.run(["git", "-C", str(tmp_repo), "am", "--abort"], check=False)
        raise RuntimeError(
            "Patch series did not apply cleanly on top of "
            f"{base_ref} @ {base_commit}:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    tip = git(tmp_repo, ["rev-parse", "HEAD"])
    return tmp_repo, tip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nfsim-repo",
        type=Path,
        default=DEFAULT_NFSIM_REPO,
        help="Local NFsim Git checkout to vendor from (default: /tmp/nfsim-vendor-candidate).",
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_VENDOR_REF,
        help=(
            "NFsim branch, tag, or commit to vendor. If a local branch is missing, "
            "remote-tracking refs (prefer fork/, then origin/) are tried automatically."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the generated tree with the current vendored tree without writing.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Report tree and git-range impact without writing.",
    )
    parser.add_argument(
        "--compare-ref",
        help=(
            "NFsim ref used as the git-range baseline in summary output. "
            f"Defaults to the current vendored source recorded in {METADATA_NAME}."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Refresh even when the vendored tree has uncommitted changes.",
    )
    parser.add_argument(
        "--verify-clean",
        action="store_true",
        help=(
            "Tripwire mode: byte-compare bngsim/third_party/nfsim/ against the "
            "tree the carry queue produces, plus cross-check that "
            "bngsim/scripts/nfsim_vendor_patches/ matches CARRY_QUEUE. "
            "Exits non-zero on any drift — direct edits to the vendored tree "
            "are not allowed. Intended for CI."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "When combined with --verify-clean, also rebuild the candidate "
            "from origin/master + the patch series in a temp checkout and "
            "confirm the resulting tree matches the live candidate's "
            "bngsim/vendor tip. Verifies that the patch series is "
            "self-contained and reproducible."
        ),
    )
    args = parser.parse_args()
    if args.compare_ref:
        args.summary = True
    if args.strict and not args.verify_clean:
        parser.error("--strict requires --verify-clean")
    return args


def run_verify_clean(args: argparse.Namespace) -> int:
    nfsim_repo = args.nfsim_repo.expanduser().resolve()
    if not nfsim_repo.exists():
        print(
            f"NFsim checkout does not exist: {nfsim_repo}\n"
            f"Rebuild via the recipe in bngsim/scripts/NFSIM_VENDORING.md "
            '("Rebuild The Candidate Checkout"). Without it the tripwire '
            "cannot confirm what the carry queue would produce.",
            file=sys.stderr,
        )
        return 1

    resolved_ref, commit = resolve_ref(nfsim_repo, args.ref)
    rel_vendor = display_path(VENDOR_DIR)
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vendor-nfsim-verify-") as tmp:
        source = export_nfsim_tree(nfsim_repo, commit, Path(tmp))
        differences = compare_trees(source, VENDOR_DIR)
        if differences:
            lines = [f"DIRECT EDIT DETECTED in {rel_vendor}:"]
            for diff in differences[:80]:
                lines.append(f"  {diff}")
            if len(differences) > 80:
                lines.append(f"  ... {len(differences) - 80} more")
            lines.append("")
            lines.append(TRIPWIRE_REMEDIATION)
            failures.append("\n".join(lines))

    carry_problems = verify_carry_queue_matches_patches()
    if carry_problems:
        lines = ["CARRY_QUEUE inconsistent with patch series:"]
        for problem in carry_problems:
            lines.append(f"  - {problem}")
        failures.append("\n".join(lines))

    exit_problems = verify_exit_call_counts()
    if exit_problems:
        lines = [f"exit() CALLS CHANGED in {rel_vendor}:"]
        for problem in exit_problems:
            lines.append(f"  - {problem}")
        lines.append("")
        lines.append(EXIT_CALL_REMEDIATION)
        failures.append("\n".join(lines))

    if args.strict:
        try:
            tmp_repo, rebuilt_tip = rebuild_candidate_from_patches(nfsim_repo)
        except RuntimeError as exc:
            failures.append(f"--strict reproducibility check failed: {exc}")
        else:
            try:
                with tempfile.TemporaryDirectory(prefix="vendor-nfsim-rebuilt-") as tmp:
                    rebuilt_source = export_nfsim_tree(tmp_repo, rebuilt_tip, Path(tmp))
                    diff = compare_trees(rebuilt_source, VENDOR_DIR)
                    if diff:
                        lines = [
                            "PATCH SERIES NOT REPRODUCIBLE: replaying the patch "
                            "series against origin/master produces a tree that "
                            f"does not match {rel_vendor}:"
                        ]
                        for d in diff[:40]:
                            lines.append(f"  {d}")
                        if len(diff) > 40:
                            lines.append(f"  ... {len(diff) - 40} more")
                        failures.append("\n".join(lines))
            finally:
                shutil.rmtree(tmp_repo.parent, ignore_errors=True)

    if failures:
        for block in failures:
            print(block, file=sys.stderr)
            print("", file=sys.stderr)
        return 1

    n_patches = len(patch_series_files())
    msg = (
        f"{rel_vendor} matches {resolved_ref} @ {commit}; "
        f"CARRY_QUEUE consistent with {n_patches} *.patch files; "
        f"{sum(EXIT_CALL_COUNTS.values())} exit() calls where EXIT_CALL_COUNTS puts them"
    )
    if args.strict:
        msg += "; patch series reproduces from origin/master"
    print(msg)
    return 0


def main() -> int:
    args = parse_args()
    if args.verify_clean:
        return run_verify_clean(args)

    nfsim_repo = args.nfsim_repo.expanduser().resolve()
    if not nfsim_repo.exists():
        raise RuntimeError(f"NFsim checkout does not exist: {nfsim_repo}")

    resolved_ref, commit = resolve_ref(nfsim_repo, args.ref)
    resolution_note = f" (resolved from {args.ref})" if resolved_ref != args.ref else ""

    with tempfile.TemporaryDirectory(prefix="vendor-nfsim-") as tmp:
        source = export_nfsim_tree(nfsim_repo, commit, Path(tmp))
        differences = compare_trees(source, VENDOR_DIR) if (args.check or args.summary) else []
        if args.summary:
            print_summary(
                nfsim_repo, args.ref, resolved_ref, commit, differences, args.compare_ref
            )
            if not args.check:
                return 0
        if args.check:
            if differences:
                print(
                    f"{display_path(VENDOR_DIR)} differs from "
                    f"{resolved_ref}{resolution_note} @ {commit}:"
                )
                for diff in differences[:80]:
                    print(f"  {diff}")
                if len(differences) > 80:
                    print(f"  ... {len(differences) - 80} more")
                return 1
            print(f"{display_path(VENDOR_DIR)} matches {resolved_ref}{resolution_note} @ {commit}")
            return 0

        ensure_clean_destination(args.force)
        copy_tree(source, VENDOR_DIR)
        write_metadata(nfsim_repo, resolved_ref, commit)
        print(
            f"Refreshed {display_path(VENDOR_DIR)} from {resolved_ref}{resolution_note} @ {commit}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"vendor_nfsim.py: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
