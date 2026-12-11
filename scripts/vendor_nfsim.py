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
            "BNGsim selector compatibility toggle for same-seed parity with "
            "NFsim v1.14.3 CLI behavior."
        ),
        "commits": [
            {
                "commit": "2bb642dffb5685443b204a41bfa2addbff7dda60",
                "summary": "bngsim: add NFsim v1.14.3 selector compat toggle",
            },
        ],
    },
    {
        "topic": "bngsim/carry-exception-safety",
        "kind": "local",
        "status": (
            "Raise an exception instead of terminating when the global molecule limit is exceeded."
        ),
        "commits": [
            {
                "commit": "8c7bd13f52070d4898b505faed91b6ff214d9c27",
                "summary": "bngsim: throw when molecule limit is exceeded",
            },
        ],
    },
    {
        "topic": "bngsim/carry-tfun-comments",
        "kind": "local",
        "status": "Ignore comment lines in TFUN data files used by BNG fixtures.",
        "commits": [
            {
                "commit": "dfc58c1fe2a28a304ba94d14c980263f15e74cc3",
                "summary": "bngsim: ignore comments in TFUN data files",
            },
        ],
    },
    {
        "topic": "bngsim/carry-subproject-macos-arch",
        "kind": "local",
        "status": (
            "Do not force universal macOS architectures inside vendored NFsim "
            "subprojects; the embedding build owns target-architecture choice."
        ),
        "commits": [
            {
                "commit": "bf2b8a9c9f9cffaa8225e002c85958cad0200d3d",
                "summary": "bngsim: don't force universal macOS arch in subprojects",
            },
        ],
    },
    {
        "topic": "bngsim/carry-exit-to-exception",
        "kind": "local",
        "status": (
            "Convert exit(1) calls to throw std::runtime_error across six "
            "NFsim files so malformed input and other fatal-error paths "
            "raise exceptions instead of killing the embedding host. "
            "Originally landed as PyBNF-Private bngsim 9c77d2ec (Session 29, "
            "Feb 22 2026) but written directly into bngsim/third_party/nfsim "
            "and silently reverted by 008529a7 on May 15 2026; now staged "
            "here so future vendor_nfsim.py refreshes preserve it."
        ),
        "commits": [
            {
                "commit": "2db4bc5032fe56e4a6d9ac262014a5a7e8a0d8ac",
                "summary": "bngsim: convert exit(1) calls to throw std::runtime_error",
            },
        ],
    },
    {
        "topic": "bngsim/carry-reserved-symbol-remap",
        "kind": "local",
        "status": (
            "Forward the mu::Parser ExprTk shim's BNG identifier -> ExprTk "
            "symbol mapping (the unconditional leading-underscore remap and the "
            "conditional reserved-symbol mangle, nfsim_funcparser.h) to the host "
            "single source bngsim::expr_compat (compute_registration_name + "
            "remap_name, exposed via <bngsim/expr_compat.hpp> and linked into the "
            "vendored NFsim target through bngsim::expression). Previously this "
            "logic was hand-ported into the shim alongside the same code in "
            "bngsim/src/expression.cpp; that dual ownership is the drift risk "
            "issue #49 flags. The shim now keeps only the thin mu::Parser "
            "adapter state (the per-parser mangled-name map and the call-form "
            "ambiguity check). The host reserved set is a superset of the shim's "
            "former one (it also guards the `time` alias and the u_* constant "
            "keys from GH #90); the extra names only add internally-consistent "
            "mangling, so behavior is unchanged on the full suite. Closes the "
            "reserved-symbol half of the BNG-compatibility split "
            "(internal#49, originally #64)."
        ),
        "commits": [
            {
                "commit": "011c9636c29effe26104759934719e009ec319b2",
                "summary": "bngsim: forward mu::Parser reserved-symbol remap to host expr_compat",
            },
        ],
    },
    {
        "topic": "bngsim/carry-mratio-builtin",
        "kind": "local",
        "status": (
            "Forward the NFsim ExprTk mu::Parser shim's mratio(a,b,z) built-in — "
            "confluent hypergeometric ratio M(a+1,b+1,z)/M(a,b,z), BNG2.pl "
            "Perl2/Expression.pm — to the host single source "
            "bngsim::expr_compat::mratio (nfsim_funcparser.h). The modified-Lentz "
            "continued-fraction implementation was previously ported verbatim "
            "from bngsim/src/expression.cpp into the shim; now both the NFsim "
            "shim and the ODE/SSA engine evaluate it from one definition. The "
            "shim still registers `mratio` as a 3-arg ExprTk function; only the "
            "adapter body changes. Closes the mratio half of the "
            "BNG-compatibility split (internal#49, originally #64)."
        ),
        "commits": [
            {
                "commit": "3f4677dbcc87c32e7d0fcc12b5fc75a082e53d66",
                "summary": "bngsim: forward mu::Parser mratio() built-in to host expr_compat",
            },
        ],
    },
    {
        "topic": "bngsim/carry-reactant-count-composite-guard",
        "kind": "local",
        "status": (
            "Guard CompositeFunction::evaluateOn against a missing reactant-count "
            "context when a composite depends on reactant_N(). bngsim probes "
            "composites scope-free to discover scalar output columns; without "
            "this guard, reactant-count-only composites dereference a NULL count "
            "buffer and segfault during initialize() instead of being skipped as "
            "non-scalar output functions (GH #116)."
        ),
        "commits": [
            {
                "commit": "be573b60c41366de69c15823ecb592e39e84c9c7",
                "summary": "bngsim: guard reactant-count composite scope-free eval",
            },
        ],
    },
    {
        "topic": "bngsim/carry-products-selector-hard-stop",
        "kind": "local",
        "status": (
            "Restore the pre-PR-85 hard load failure for include_products()/"
            "exclude_products(). Upstream origin/master now parses product-side "
            "selector blocks, but BNGsim's regression contract is still to fail "
            "loudly rather than silently change semantics mid-refresh; keep the "
            "clear 'not yet enforced in NFsim' abort until the products-side "
            "selector implementation is finished and validated deliberately."
        ),
        "commits": [
            {
                "commit": "4e0864a935b8976e125a2e78225428e763f03f43",
                "summary": "bngsim: restore hard stop for include_products/exclude_products",
            },
        ],
    },
    {
        "topic": "bngsim/carry-prune-nftest-facade",
        "kind": "local",
        "status": (
            "Prune NFtest-only headers from NFsim.hh in the vendored facade. "
            "The generated vendor export still omits src/NFtest/, but upstream "
            "NFsim.hh includes those test harness headers directly; without this "
            "carry, embedding/library builds fail on missing NFtest paths even "
            "when NFSIM_BUILD_EXECUTABLE is off."
        ),
        "commits": [
            {
                "commit": "4c88e90a508885b089ba6edbae6feefd82b85a2f",
                "summary": "bngsim: prune NFtest headers from vendored facade",
            },
        ],
    },
    {
        "topic": "bngsim/carry-library-only-cli-trim",
        "kind": "local",
        "status": (
            "Trim standalone CLI and NFtest-only sources from NFsim's current "
            "top-level CMake build when BNGsim builds the vendored library with "
            "NFSIM_BUILD_LIBRARY=ON and NFSIM_BUILD_EXECUTABLE=OFF. The vendor "
            "export omits src/NFtest, so library-only builds must not compile "
            "NFsim.cpp, Scheduler.cpp, or the NFtest harness sources."
        ),
        "commits": [
            {
                "commit": "6bc16a235c8276ff34adf0f42a4395fd06c06db9",
                "summary": "bngsim: trim CLI sources from library-only NFsim build",
            },
        ],
    },
    {
        "topic": "bngsim/carry-step-to-cache-hook",
        "kind": "local",
        "status": (
            "Restore the public System::invalidateStepToCache() compatibility "
            "hook that bngsim's session wrapper uses after parameter and "
            "species mutations. Upstream NFsim still keeps the pending stepTo() "
            "cache internally, but the method is protected again; expose the "
            "existing cache reset logic so the host build and runtime stay "
            "compatible."
        ),
        "commits": [
            {
                "commit": "1496ad7e029f1c4dd368c179caeb5c0e0892e2da",
                "summary": "bngsim: restore stepTo cache compatibility hook",
            },
        ],
    },
    {
        "topic": "bngsim/carry-keep-zero-rate-reactions",
        "kind": "local",
        "status": (
            "Keep reaction rules whose base rate is exactly zero at parse time "
            "in the System instead of dropping them, gated behind an opt-in "
            "System::keepZeroRateReactions flag threaded through "
            "initializeFromXML. bngsim's stateful session API changes a rate "
            "after initialize() (equilibrate, then switch a rate on); a dropped "
            "zero-rate rule can never be resurrected by a later setParameter(). "
            "A kept rule has zero propensity, so trajectories are unchanged; the "
            "default (off) preserves upstream behavior. See bngsim GH #44."
        ),
        "commits": [
            {
                "commit": "9773f47e75b4d4af611bfa23fa3eedf929e87a13",
                "summary": (
                    "bngsim: keep zero-base-rate reactions so post-init "
                    "set_param can activate them"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-shim-rint-single-source",
        "kind": "local",
        "status": (
            "Forward the NFsim ExprTk mu::Parser shim's rint(x) built-in to the "
            "host single source bngsim::expr_compat::rint (nfsim_funcparser.h), "
            "the same way mratio() is forwarded (internal#49). The shim used "
            "std::round, which rounds a half away from zero; BNG2.pl's rint is "
            "floor(x + 0.5), so every negative half came out one lower than "
            "BNG's and than the host evaluator's. See bngsim GH #771."
        ),
        "commits": [
            {
                "commit": "6fcdf3929555dc440c54f47066dd9cecbc2d0230",
                "summary": "bngsim: forward mu::Parser rint() built-in to host expr_compat",
            },
        ],
    },
    {
        "topic": "bngsim/carry-shim-exact-literals",
        "kind": "local",
        "status": (
            "Pass the NFsim ExprTk mu::Parser shim's remapped expression through the "
            "host single source bngsim::expr_compat::exact_literals "
            "(nfsim_funcparser.h), so a numeric literal reads as strtod reads it. "
            "ExprTk's own number parser is not correctly rounded (7.77e-05 read as "
            "7.769999999999999e-05, 0.49999999999999997 as 0.5), where muParser and "
            "the host evaluator read the correctly rounded double."
        ),
        "commits": [
            {
                "commit": "e2125b4140e6fffdf2134202fa62bc0ec66a17db",
                "summary": "bngsim: read mu::Parser literals as strtod does via host expr_compat",
            },
        ],
    },
    {
        "topic": "bngsim/carry-zero-order-rate-refresh",
        "kind": "local",
        "status": (
            "Keep a zero-order rule's rate parameter name when NFinput folds the rule's "
            "volume conversion into its base rate, and reapply the conversion in "
            "resetBaseRateFromSystemParamter(). NFinput re-set the rate with an empty name, "
            "so a setParameter() after load (bngsim's post-init set_param) skipped the rule "
            "and it kept producing at its old rate, silently. The fold scales the rate in "
            "place (ReactionClass::scaleBaseRate) rather than through setBaseRate(), which "
            "applied the symmetry factor a second time. See bngsim GH #854."
        ),
        "commits": [
            {
                "commit": "b18ee550ab1aa488fd0d170763973d0af2f1584e",
                "summary": "bngsim: keep a zero-order rule's rate parameter through its volume conversion",
            },
            {
                "commit": "9a70fb7e277922126ba6de88f3b2588a0f8e344f",
                "summary": (
                    "bngsim: fold a zero-order volume conversion without reapplying the "
                    "symmetry factor"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-mm-rate-refresh",
        "kind": "local",
        "status": (
            "Refresh a Michaelis-Menten rule's kcat and Km from their parameters in "
            "resetBaseRateFromSystemParamter() (now virtual). MMRxnClass held both as numbers "
            "with no parameter name, so a setParameter() after load (bngsim's post-init "
            "set_param) left the rule at its old kcat and Km, silently. See bngsim GH #854."
        ),
        "commits": [
            {
                "commit": "e722d500ffc598ccfc4182c5dfff6d819a337d14",
                "summary": "bngsim: refresh a Michaelis-Menten rule's kcat and Km on setParameter",
            },
        ],
    },
    {
        "topic": "bngsim/carry-function-build-exit-to-exception",
        "kind": "local",
        "status": (
            "Throw std::runtime_error instead of calling exit(1) where NFsim cannot build a "
            "BNG-written function or a rule that reads one: DORRxnClass/DOR2RxnClass, "
            "Observable/SpeciesObservable, LocalFunction's constructor and "
            "prepareForSimulation(), and createCompositeFunction. A local-function rate law "
            "reading both reactants, a local function reading a Species observable, a "
            "two-argument local function, or a composite function reading an observable "
            "killed the host process with no message; NFinput now fails the load and the "
            "host reports it. Same conversion as bngsim/carry-exit-to-exception, for files it "
            "left out. See bngsim GH #854's review."
        ),
        "commits": [
            {
                "commit": "54fe9bb0d937265cff365390a6222edbc66050e6",
                "summary": (
                    "bngsim: throw instead of exit(1) where a BNG-written function cannot be built"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-step-to-time-table-breakpoints",
        "kind": "local",
        "status": (
            "Read every table function indexed by the time at each of its breakpoints in "
            "stepTo(), whether or not a reaction has fired: a waiting-time draw that passes "
            "the next breakpoint is dropped there and drawn again, and a total propensity of "
            "0 advances to the next breakpoint rather than the stopping time. A rate that is "
            "0 until a later breakpoint never turned on. Exact for a step table. A table "
            "listed in decreasing time is read one ulp past each x, where its new value "
            "holds. Where a linear table ramps between its breakpoints, the next firing is "
            "where the propensity integrated over error-controlled Gauss-Lobatto panels "
            "reaches an Exp(1) draw, the scheme bngsim's SSA and RuleMonkey use; a held "
            "value had lagged the ramp. See bngsim GH #892 and #1179."
        ),
        "commits": [
            {
                "commit": "dfe9802269e09d985bd9d9f6c1baf1b41a266b4e",
                "summary": "bngsim: read time-indexed tables at their breakpoints in stepTo",
            },
        ],
    },
    {
        "topic": "bngsim/carry-shim-bracket-after-call",
        "kind": "local",
        "status": (
            "Refuse, in the NFsim ExprTk mu::Parser shim (nfsim_funcparser.h), an "
            "expression with a bracket right after a call, as the host evaluator refuses "
            "it: ExprTk reads k*exp(0)(2) as two statements and keeps the last, so a "
            "hand-written XML function 3*exp(0)(2) gave 2 for 6. The check and its message "
            "are the host single source's, bngsim::expr_compat::call_before_bracket and "
            "bracket_after_call_error. It landed in bngsim GH #1419 as a direct edit to "
            "the vendored tree, which the next refresh would have reverted. See bngsim GH "
            "#1415."
        ),
        "commits": [
            {
                "commit": "40798ca77f930e85efe2d9f4ac8c8a14cfebc26e",
                "summary": "bngsim: refuse a bracket after a call in mu::Parser as the host does",
            },
        ],
    },
    {
        "topic": "bngsim/carry-whole-complex-once",
        "kind": "local",
        "status": (
            "Fire a rule that deletes a whole species (no DeleteMolecules), or a "
            "MatchOnce reactant, once per complex rather than once per match: fire() "
            "accepts such a pick with probability 1/m, m the reactant's mapping sets "
            "rooted in the picked complex, counted by bond traversal. NFsim fired a "
            "homodimer deletion at 2k and a 4-ring's at 4k where BioNetGen's network "
            "gives each complex k, and MatchOnce's per-complex count never took "
            "effect (NFinput dropped it on a DOR rule outright; it is applied there "
            "too). Not under a total rate, nor for a reactant already counted per "
            "complex; draws only where a complex holds two or more matches, and "
            "counts over the complex's member list where complexes are tracked. See "
            "bngsim GH #1525."
        ),
        "commits": [
            {
                "commit": "773172c548cb65c9ead1e1ca6892a3ca4d7589ba",
                "summary": (
                    "bngsim: count a whole-complex deletion and a MatchOnce reactant "
                    "once per complex"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-checkbonds-partner-type",
        "kind": "local",
        "status": (
            "Reject a bond partner of the wrong molecule type before indexing its "
            "component arrays. checkBonds and checkSymmetricComponents index the "
            "partner molecule with a component index belonging to the PARTNER "
            "TEMPLATE's type -- bondPartnerCompIndex[b] and symBondPartnerCompIndex[c] "
            "in their normal branches, and tryToMap's equivalency-class indices in "
            "their symmetric ones -- and the only check that the molecule is of that "
            "type sits in compare, reached after those reads. A shorter partner is "
            "read out of bounds (tcr.bngl: a ZAP70 bound to a LAT, 2 components, read "
            "at LCP2's index 3). Results are unaffected -- the match is rejected a "
            "few lines later either way -- but the read is undefined behavior and "
            "faults when the array ends at an unmapped page, which SIGSEGV'd a "
            "210-model network-free run. A guard sits above each branch dispatch, "
            "covering all four sites. All four are reachable and fault under "
            "AddressSanitizer. The three beyond checkBonds' normal branch each need a "
            "symmetric component off the reaction center, on a side that differs by "
            "site: the partner's for checkBonds' tryToMap branch, the matched "
            "molecule's own for checkSymmetricComponents' normal branch, and both "
            "for checkSymmetricComponents' tryToMap branch (own-side symmetry is "
            "what reaches that function at all, since its loop runs over the matched "
            "template's own symmetric components). Nothing in a 54-model corpus "
            "sweep has that, so the sweep reaches only the first site. A fixture per "
            "site is committed under tests/data/nfsim/, plus a positive one holding "
            "the csc guard to `continue` rather than `return false`. Submitted "
            "upstream as RuleWorld/nfsim#113, open at the time of writing; see "
            "bngsim GH #1543."
        ),
        "commits": [
            {
                "commit": "a6861e0239670fc2641d50734bac76498cc14169",
                "summary": (
                    "bngsim: reject a bond partner of the wrong molecule type before indexing it"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-product-molecularity",
        "kind": "local",
        "status": (
            "Test product molecularity as BioNetGen does. A rule whose products "
            "are written apart (A.B -> A + B) fires only where they end up in "
            "different complexes. Upstream's test (issue #48) ran for "
            "one-reactant rules only, only under complex bookkeeping, and only "
            "between the ends of each deleted bond, all of which had to separate: "
            "without -cb, 100 four-member rings all opened (BNG2.pl keeps 100); a "
            "bimolecular split on a ring bound every C and a three-product split "
            "broke every ring (BNG2.pl generates no reaction); a rule deleting a "
            "bond inside one product pattern, or a molecule bridging its products, "
            "never fired. The loader records each reactant molecule's product "
            "pattern from the rule's Map; finalize() records the molecules a rule "
            "acts on and the molecules it deletes; productsSeparate requires every "
            "pair of acted-on molecules in different patterns to be disconnected "
            "with deleted bonds and molecules gone (added bonds join one pattern), "
            "for any reactant count, searching from both ends without allocating. "
            "Without -cb, getListOfProducts also listed molecules two reactants' "
            "neighborhoods share twice, adding them to the Molecules observables "
            "twice (a conserved 30 read 84-98); each is listed once now. Not "
            "tested yet: a product held apart only by a deleted molecule or tied "
            "to its pattern only by '.', and "
            "ensureConnected. Fixtures under tests/data/nfsim/ (ring_close_open, "
            "ring_bimolecular_split, intra_pattern_bond_split, "
            "split_rejoined_by_added_bond, ring_large_singlebond, "
            "three_product_ring, deleted_bridge_ring, "
            "deleted_bridge_ring_bimolecular, created_bridge_same_complex, "
            "untouched_reactant_same_complex)."
        ),
        "commits": [
            {
                "commit": "0b02bd749af3b7ecbf6c80e81263f192e85a04fc",
                "summary": (
                    "bngsim: test product molecularity as BioNetGen does, and list each "
                    "product molecule once"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-hold-observable-rates",
        "kind": "local",
        "status": (
            "Hold a rate that reads an observable until a firing is done. A firing "
            "takes its product molecules out of their observables, transforms "
            "them, puts them back, and then puts them back in their reactions one "
            "at a time; a rate law read in between is read at a state the system "
            "is never in. With one X, kgap*(1+9*Xp/Xtot) was 0/0 there, the NaN "
            "stayed in the running total, and the run froze at the first X firing "
            "with no error (GH #1818). This is RuleWorld/nfsim#117, merged "
            "upstream as a0bf9134: upstream's own source diff, less one line from a "
            "later upstream change (markGlobalLocalFunctionsDirty), which 9b00d42 "
            "does not have. One change from upstream: "
            "System::endDeferredFiringPropensityUpdates() gives the held reactions "
            "to selector->update one at a time, as the carry on the older base "
            "(1a54f387) did, not to selector->updateBatch, so the total sums in the "
            "same order and a seeded run did not move with the base. Drop it when "
            "the base moves past a0bf9134 (GH #519). Fixtures under tests/data/nfsim/ "
            "(rate_divides_by_emptied_observable, rate_divides_and_firing_deletes, "
            "rate_negative_mid_firing, total_rate_divides_by_emptied_observable, "
            "total_rate_divides_two_reactants, rate_only_the_held_update_refreshes)."
        ),
        "commits": [
            {
                "commit": "55f3f8048fcdf978d7944afc3cc91bfc18d8cb6f",
                "summary": ("bngsim: hold a rate that reads an observable until a firing is done"),
            },
        ],
    },
    {
        "topic": "bngsim/carry-exact-total-propensity",
        "kind": "local",
        "status": (
            "Keep the selector's running total propensity, Atot - oldA + newA, from "
            "drifting off the propensities' sum, and fire at any total above 0. A "
            "propensity added to a large total was rounded to its spacing and not given "
            "back when the large term was taken off: a slow channel at 1e-6 beside a "
            "fast one at 1e11 was lost once the fast one was 0, and beside one at 1e10 "
            "fired at 1.9 times its rate (GH #1666). The sum also drifts without a fall "
            "where the roundings fall the same way every time, and the reaction listed "
            "last loses what it has lost. DirectSelector now sums Atot from each "
            "reaction's get_a() once it has fallen below 2^-10 of the largest value it "
            "has held since it was last summed, or below 0, or has taken 2^12 updates "
            "since then (RuleMonkey's interval), which holds it within about 2^-40 of "
            "its peak: well below the 2^-32 a pick is drawn to near the peak, 2^-30 of "
            "a total at 2^-10 of it. update() only counts and keeps that peak; the "
            "tests are made where the total is read, before a waiting time is drawn "
            "(ReactionSelector::getAtotForDraw(), getAtot() by default) and before a "
            "pick, so a total that dips and comes back within a firing costs no pass "
            "over the reactions. On the 9b00d42 base DirectSelector also keeps a sum "
            "per block of 16 reactions, which a pick walks when every reaction "
            "supports sparse selection (compact EnergyPattern rules), and a copy of "
            "each propensity; a sum afresh rebuilds the block sums too, from what a "
            "pick reads (that copy on the sparse path, get_a() otherwise), and "
            "update(), updateBatch(), updateCompactPartnerPoolBatch() and "
            "applyCompactPoolGroupSize() each count an update and keep the peak. "
            "Each sum is a pass over all N reactions, so a model "
            "whose total keeps falling 1024-fold slows at least in proportion to N, and "
            "more once the reactions no longer fit in cache: one A flipping at 1e6 and "
            "back at 1e-3 beside 10,000 births at 1e-9 ran 17 to 28 times as long, on "
            "two machines. A total that is not finite is kept, for the host to report. "
            "System::getNextRxn takes a_tot from the selector after each pick, so a "
            "pick that ran past the last reaction and summed afresh no longer leaves a "
            "stale a_tot. stepTo, sim and singleStep fired nothing at a total of 1e-9 "
            "or less (ATOT_TOLERANCE), a rate in the model's own time unit (GH #1672); "
            "they test a_tot > 0 now, and the selector picks nothing from a total that "
            "is not above 0, where random(0) picked the first reaction whatever its "
            "propensity. This is RuleWorld/nfsim#123, fixed upstream by "
            "RuleWorld/nfsim#128, merged as 7501f675, after the base. "
            "Upstream makes the same test of the fall (2^-10 of the peak, or below 0) "
            "before a waiting time is drawn, sums from the cached propensities, removes "
            "ATOT_TOLERANCE, picks nothing from a total not above 0 and reads a_tot "
            "back after a pick. This carry diverges: it also sums every 4096 updates, "
            "which upstream lacks and RuleWorld/nfsim#130 asks it for (at 7501f675 "
            "drifting_flip still loses 2.2e-16 a cycle and its last reaction is lost); "
            "it keeps the peak at every update and also tests before a pick; and on an "
            "empty pick stepTo draws again rather than stopping, as "
            "bngsim/carry-step-to-time-table-breakpoints needs, and sim draws again "
            "where upstream lets the time pass. When the base moves past 7501f675, "
            "reduce it to the count, moving stepTo's redraw on an empty pick into "
            "bngsim/carry-step-to-time-table-breakpoints (upstream's stepTo goes to the "
            "stopping time there), and drop it only once RuleWorld/nfsim#130 is fixed "
            "upstream (GH #519). Fixtures under tests/data/nfsim/ "
            "(slow_channel_beside_fast, tiny_total_propensity, "
            "nan_once_the_fast_channel_empties, drifting_flip)."
        ),
        "commits": [
            {
                "commit": "7204bf79db417eeb7dea18034af868b0b04734fd",
                "summary": (
                    "bngsim: sum the total propensity afresh once it falls far, and fire above 0"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-picks-from-system-rng",
        "kind": "local",
        "status": (
            "Draw every reactant pick from the owning System's NfsimRNG, the stream the "
            "waiting time and the choice of reaction draw from: ReactantList::pickRandom "
            "and pickRandomFromPopulation, the RuleMonkey pair pick in "
            "BasicRxnClass::pickRuleMonkeyMappingSets, and the whole-complex and "
            "MatchOnce thinning draw in ReactionClass::fire. They drew from NFutil's "
            "process-wide Mersenne Twister, which the host reseeded at every prepare, "
            "so preparing one session moved another's picks; and seeded with the same "
            "value as the System's stream, it ran in step with it, so a pick reused the "
            "number that had chosen the reaction (GH #1438; RuleWorld/nfsim#124, #125). "
            "A seeded trajectory changes wherever a reaction picks a reactant, and the "
            "v1.14.3 compatibility mode draws in 1.14.3's order again; it matches "
            "1.14.3's trajectories exactly where nothing else has changed since "
            "1.14.3 (a population pick takes a draw now and took none in 1.14.3). "
            "This is "
            "upstream 9a2b938, in v2.0.0, after the base; upstream's "
            "whole-complex fix (#149) draws the thinning from the System's stream too. "
            "Drop it when the base moves past v2.0.0 (GH #519)."
        ),
        "commits": [
            {
                "commit": "837bacc50ab2c10087c1d070aa48460e87c926d9",
                "summary": "bngsim: draw reactant picks from the System's generator",
            },
        ],
    },
    {
        "topic": "bngsim/carry-setup-held-rates",
        "kind": "local",
        "status": (
            "Hold the update of a rate that reads an observable while setup counts the "
            "seed molecules into the observables one at a time, and while a restore "
            "takes every molecule out of them one at a time before setup counts the "
            "saved ones back, as bngsim/carry-hold-observable-rates holds it while a "
            "firing is applied. Setup computes every rate from the counted state "
            "(recompute_A_tot), so its hold ends without computing what it held. "
            "Before, B() -> 0 at kb*(A - thr) with A = 100 and thr = 50, +5 for the "
            "whole run, was refused at setup, where it was checked at A = 1 (-4.9), "
            "and a restore was refused wherever the rate is negative at a smaller "
            "count than the state restored (GH #2236; RuleWorld/nfsim#162, filed with "
            "a standalone reproduction). Drop it when the base takes upstream's fix."
        ),
        "commits": [
            {
                "commit": "777cd3758fc932930e949259fe02765226317beb",
                "summary": (
                    "bngsim: hold a rate that reads an observable while setup counts molecules"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-fixed-species-in-firing",
        "kind": "local",
        "status": (
            "Put a fixed species back at its count inside a firing, before the firing "
            "computes the rates it held (bngsim/carry-hold-observable-rates), and count "
            "Species observables into the rates that read them. "
            "System::replenishFixedSpecies() ran after ReactionClass::fire() returned, "
            "so a rate that reads a fixed species was computed one short of its count: "
            "B() -> 0 at kb*(A - 50) with $A() 50, 0 for the whole run, was refused at "
            "the first A() -> 0 (GH #2256). fire() replenishes now, and the four call "
            "sites only sum the propensities afresh when it changed something, with no "
            "second scan of the molecules. A firing counted a Species observable with "
            "straightAdd()/straightSubtract(), which update no rate, so B() -> 0 at "
            "kb*(100 - A) with Species A A() and A() -> 0 never fired; it uses "
            "add()/subtract() now, as upstream does since afad408, which the 9b00d42 "
            "base has, so the carry no longer changes those lines. "
            "Replenishing counted Molecules observables only; "
            "System::addComplexToSpeciesObservables() and "
            "removeComplexFromSpeciesObservables() count a complex in and out, and the "
            "host's session edits use them too. Keep it on a refresh: v2.0.1 and "
            "master (d45b7d9) still replenish after fire() returns."
        ),
        "commits": [
            {
                "commit": "6360615bc357ec0f52e774d277961cc5d3dd4b60",
                "summary": (
                    "bngsim: put a fixed species back inside a firing; "
                    "Species observables update rates"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-evaluate-molecule-scope-on-every-molecule",
        "kind": "local",
        "status": (
            "Evaluate a local function no rule reads with species scope on every "
            "molecule of a complex where NFsim refreshes local functions by evaluating "
            "one molecule: System::evaluateAllLocalFunctions(), at the end of setup and "
            "after a parameter changes, and ReactionClass::fire() without complex "
            "bookkeeping. For a function read with molecule scope only, that updated "
            "the one molecule's rates and no other. The marking that "
            "bngsim/carry-species-scope-marking fixes marked nearly every function as "
            "read with species scope, which hid this on main; with that carry alone, "
            "set_param('k') on a molecule-scope homodimer left D00 11 standard errors "
            "high, a factor reading an observable no rule changes halved the rule, and a "
            "B flip without complex bookkeeping left the A that reads it stale (373 A's "
            "left where the network leaves 228; GH #519). Upstream master (1c45c85) "
            "refreshes the same way; keep it on a refresh until upstream changes that."
        ),
        "commits": [
            {
                "commit": "6d0a18a004c34ddeba2080ba9f0dc6f2212e203d",
                "summary": (
                    "bngsim: evaluate a molecule-scope function on every molecule of a complex"
                ),
            },
        ],
    },
    {
        "topic": "bngsim/carry-species-scope-marking",
        "kind": "local",
        "status": (
            "Mark each local function a rate law reads with species scope, so NFsim "
            "keeps its value current on its species. "
            "CompositeFunction::addTypeIMoleculeDependency marked the function read "
            "at argument 0, since it took refLfScopes[r], the index of the argument "
            "reference r reads, for a scope. A rate law that read one function with "
            "species scope and one with molecule scope, the molecule-scope argument "
            "first, as in %x::R(a!1).C(r!1,p~u)%y -> ... f(x)*g(y), went stale and "
            "fired at a fraction of its rate with no error (GH #519; "
            "RuleWorld/nfsim#173). Ported from upstream e4afcfe (RuleWorld/nfsim#174), "
            "which does not apply to this base as it stands. Drop it when the base "
            "reaches e4afcfe."
        ),
        "commits": [
            {
                "commit": "da226c08ae78b274244c87584fc9b3fa7bba4ae6",
                "summary": "bngsim: mark the local function a rate law reads with species scope",
            },
        ],
    },
    {
        "topic": "bngsim/carry-exprtk-definefun",
        "kind": "local",
        "status": (
            "Give the ExprTk backend's mu::Parser a DefineFun() for a function of no "
            "arguments, which FuncFactory::test()'s seventh case calls since "
            "RuleWorld/nfsim#447; without it funcParser.cpp does not compile with "
            "NFSIM_USE_EXPRTK on, which bngsim sets. The shim half of upstream 1a40608 "
            "(in v2.0.1), keyed through registerName() as DefineVar() and DefineConst() "
            "are here. Only the command-line program runs the test. Drop it when the "
            "base reaches 1a40608."
        ),
        "commits": [
            {
                "commit": "be71b778a0b53d1177dfadc040f696b4e5d46c0a",
                "summary": "bngsim: give the ExprTk shim DefineFun for the FuncFactory self-test",
            },
        ],
    },
    {
        "topic": "bngsim/carry-system-name-at-file",
        "kind": "local",
        "status": (
            "Check the System name where NFsim builds a file name from it (the "
            "command-line program's default output file and the propensity dump), "
            "not in the System constructors. Upstream 3527edb throws 'Path traversal "
            "detected in System name.' when a System is built with a name holding "
            "'..', '/', '\\' or ':', and NFinput names it for the model's id, which "
            "BioNetGen writes from the model's file name: egfr.v1..2.bngl did not "
            "load (GH #519). bngsim never writes a file named for the System. "
            "v2.0.1 and master (1c45c85) still check in the constructors; keep it "
            "until upstream moves the check."
        ),
        "commits": [
            {
                "commit": "ac85f027f230021e7d1176b0a148b0448f0737d3",
                "summary": (
                    "bngsim: check the System name where it names a file, "
                    "not when the System is built"
                ),
            },
        ],
    },
)

# The exit() calls left in the vendored tree, counted per file (GH #519).
# NFsim reports most errors by printing a message and calling exit(1), and that
# ends the Python process bngsim runs in. The exit-to-exception carries turn the
# calls a model can reach into throws. The calls counted here are the ones left.
# Upstream adds calls of its own (168 at 1a54f387, 174 at 9b00d42, 183 at
# 4041fbd, counted the way this check counts them over the files vendored here),
# so a refresh can bring one back where no carry
# covers it, and the byte-match check would not notice. `--verify-clean` fails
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
    "src/NFfunction/funcParser.cpp": 5,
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
    "src/NFreactions/transformations/transformationSet.cpp": 17,
    "src/NFscheduler/Scheduler.cpp": 1,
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
    remove_children(destination)
    for child in source.iterdir():
        target = destination / child.name
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)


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
