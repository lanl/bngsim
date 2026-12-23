#!/usr/bin/env python3
"""bngsim vs the legacy BNG stack — stochastic (SSA / NF) timing + parity (bng_parity).

The stochastic sibling of ``bng_ode_run.py``: same ``jobs.json`` corpus, same
shared ``_core`` machinery and process-isolation scheduler, but the regime is an
N-replicate ensemble compared on the OBSERVABLES (by name) rather than a single
deterministic trajectory. One runner, two tracks (``--track ssa|nf``):

  * **SSA** — bngsim ``method="ssa"`` vs the legacy ``run_network -p ssa`` binary,
    both on the SAME BNG2.pl ``.net`` (``generate_network`` is the shared build
    prefix, attributed to neither engine).
  * **NF** (network-free) — bngsim's ``NfsimSession`` vs the legacy ``NFsim``
    application, both on the SAME BNG-XML (``writeXML`` is the shared build prefix;
    a network-free model has no ``.net``).

Each track runs every model through a three-step pipeline in its own spawned
worker: build the shared artifact, run both engines' N-replicate ensembles
(seeds ``seed_base, …, seed_base+n_rep-1``), then compare via the shared
``_core.differ.ensemble_verdict`` (a per-cell K-sigma frac-pass test on the
ensemble means). Failure is attributed per-engine, exactly as in the ODE track:

  * both ensembles agree (frac_pass >= PASS_FRAC) -> PASS
  * both ran, disagree                            -> DIFF
  * bngsim raised, legacy ran                      -> EXCEPTION (actionable bngsim bug)
  * bngsim ran, legacy raised                      -> REFERENCE_FAILED (no oracle)
  * bngsim cleanly refused (validate_for_ssa)      -> UNSUPPORTED
  * bngsim hit the per-replicate wall cap          -> TIMEOUT (a tight clock, not a bug)
  * build (netgen/writeXML) failed / both raised   -> BAD_TEST
  * no resolvable stochastic horizon               -> SKIP
  * scheduler per-job wall-cap overrun             -> TIMEOUT

NF: both engines run the same model semantics (issue #1549). bngsim blocks a
bimolecular rule from binding two sites of one complex, and checks a rule's ``+``
and ``.`` against its products (``block_same_complex_binding=True``, its default),
as BNG2.pl's network does. The legacy NFsim is NFsim 2 (BioNetGen 2.9.4 and later
bundle 2.0.1), which makes those checks by default: ``-cb`` and ``-bscb`` change
nothing there, and ``-no-bscb`` turns both off. So the legacy run gets no flag when
bngsim blocks and ``-no-bscb`` when it does not (:func:`legacy_nf_flags`, #2173).
That second call is no match: bngsim's ``False`` keeps the product check, and NFsim 2
has no flag that does, so ``--nf-bscb off`` is for timing, not parity.
NFsim 1.14.3 (BioNetGen 2.9.3) blocked only under ``-cb``, so an NFsim before 2 is
refused (:func:`_bng_common.nfsim_version`). The legacy run also reads the seed
counts bngsim does: NFsim truncates a fractional count and bngsim rounds it half-up
(GH #51), so the legacy run reads an XML with those counts already rounded
(:func:`_bng_common.seed_rounded_xml`). A multi-segment run's native BNG2.pl
protocol gets ``-cb`` from BNG2.pl, which restates NFsim 2's default, but reads its
XML unrounded. Before #1549 the legacy run neither blocked (unless a Species
observable forced ``-cb``) nor read rounded counts, and 14 of the 15 unexplained
DIFFs in 0.17.0's sweep were these two differences, not bngsim's.

A model the legacy NFsim still gets wrong is tagged from ``NF_KNOWN_REF`` (and an
SSA one from ``SSA_KNOWN_DISPOSITION``): the row keeps its honest DIFF, with
``subclass="ref_bscb"`` / ``"known_artifact"``, so the matrix renders it KNOWN REF /
KNOWN ARTIFACT — non-scoring, not a bngsim bug. Each entry names the independent
oracle that shows the reference is the outlier (BNG2.pl's network, RuleMonkey,
COPASI, an analytic answer). See GH #183 / #118 / #69 / #1549. A model whose legacy
reference cannot be compared against at all, with no oracle that fits the budget,
is in ``NF_INVALID_REF``: neither engine runs, and the row is REFERENCE_FAILED with
``reference_refusal="known_invalid"`` (#1818). A model whose legacy reference is
valid but does not finish within the nightly's budget is in ``NF_OVER_BUDGET``:
neither engine runs either, and the row's ``reference_refusal`` is ``"over_budget"``
(#2173).

Usage
-----
    export BNGPATH=/path/to/BioNetGen-2.9.6   # BNG2.pl + bin/run_network + bin/NFsim
    python bng_stoch_run.py --track ssa --workers 4 --limit 20
    python bng_stoch_run.py --track nf  --workers 4 --limit 20
    python generate_bng_matrix.py runs/report_ssa.json
    open runs/bng_matrix_ssa.html
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # so `from _core import ...` resolves

import _bng_common as bc  # noqa: E402
import net_gillespie as ng  # noqa: E402
import net_roadrunner as nrr  # noqa: E402
from _core import (  # noqa: E402
    JobResult,
    Outcome,
    differ,
    oracles,
    read_manifest,
    require_bng,
    tally,
    versions,
    write_report,
)
from _core.versions import git_rev  # noqa: E402

JOBS = HERE / "jobs.json"
# Per-job wall cap: build prefix + both engines' N-replicate ensembles. Stochastic
# ensembles (esp. NF / population-heavy SSA) are slower than a single ODE solve, so
# this is larger than the ODE track's cap.
DEFAULT_STOCH_TIMEOUT = 1800.0  # raised for 100-rep ensembles: the BNG2.pl reference
# (one run_network subprocess per seed) is the bottleneck on heavy rule-networks
# (~5s/rep => ~500s for 100 reps), so the per-job wall must clear that (GH #190).
DEFAULT_N_REP = 10  # manifest base ensemble; DIFFs can escalate to 30/100 below.
# The agreement gate auto-scales by sqrt(N/10) (differ.ensemble_k_for), so an explicit
# larger --n-rep sharpens precision without tightening the meaningful-difference
# threshold. Keep the default aligned with build_jobs.py/jobs.json.
DEFAULT_SEED_BASE = 1

# RoadRunner second-engine oracle: horizon cap for its comparison grid. RR's exact
# Gillespie cost scales with the simulated time (event count), so on a large network
# at a long horizon it is impractical — prion's 2809-reaction net at t=300 is ~40 min
# for a 20-rep RR ensemble and blows net_roadrunner's wall budget → the model stayed
# unscored. SSA is causal, so bngsim's leading grid slice IS a shorter-horizon
# ensemble: when a model's grid exceeds this many points, the RR means-check runs over
# the first RR_ORACLE_MAX_POINTS samples (the tractable early horizon) and bngsim's
# ensemble is truncated to match. For prion (step 0.01) 1001 points → t≤10, matching
# the psa benchmark's prion horizon; RR completes in ~90s. Means-gated only — but the
# second-moment residual once seen over this window (lanl/bngsim#9) was resolved as
# finite-N estimator scatter on heavy-tailed polymer counts, NOT a translation defect:
# net_to_sbml preserves propensity, stoichiometry AND event granularity (e.g. prion's
# {MatchOnce} whole-chain deletion and its symmetric 2k→k+k fragmentation), so both
# engines run the identical CTMC. At N=400 the per-observable variance ratios collapse
# into the equal-variance F-CI and sit within bngsim's own split-half scatter. #9 also
# hardened net_roadrunner against the ONE construct whose SBML is ODE-faithful yet not
# propensity-faithful — homo-oligomerization (repeated reactant); prion has none.
RR_ORACLE_MAX_POINTS = 1001

# Seed-escalation oracle (GH #69, direction-of-change discriminator GH #185). A
# DIFF at the base replicate count can be finite-N sampling noise: at N=10 the
# per-cell std estimate that sets the K-sigma bar is itself unreliable, so a
# correct model borderline-fails the 0.99 frac_pass threshold. We ACCUMULATE
# replicates up a geometric ladder (base -> 30 -> 100, reusing the seeds already
# run — N=30 is a strict superset of N=10) and read the DIRECTION of change rather
# than gate on a fixed frac_pass floor. A fixed floor cannot separate noise from a
# real divergence because the two OVERLAP in frac_pass space (noise can sit at 0.75
# while a genuine -bscb divergence sits at 0.66 — GH #185), so no single threshold
# is correct: a 0.95 floor left converging-noise models (m02_logistic 0.75,
# S1987_B1_lotka_volterra 0.94 at N=10, both -> 1.0 at N=100) as false DIFFs.
# Instead escalate ANY DIFF one rung; if agreement IMPROVES it is finite-N noise
# (keep climbing to convergence), if it STALLS or worsens it is a real
# disagreement (stop early — more replicates only reconfirm it). This is both
# cheaper (clearly-real diffs early-exit instead of grinding to N=100) and strictly
# more correct (it catches noise regardless of its starting frac_pass). Geometric
# (~3x) rungs because precision scales as sqrt(N): additive rungs (50, 70) buy
# diminishing tightening.
ESCALATION_RUNGS = (30, 100)  # cumulative replicate counts above the base
ESCALATE_IMPROVE_EPS = 1e-9  # frac_pass must RISE by more than this for a rung to
#   count as "improving" (noise -> keep escalating). frac_pass moves in steps of
#   1/n_cells, far larger than this, so any real gain of even one cell continues;
#   an exactly-flat or falling frac_pass is a stall and stops escalation.

# Per-track reference engine: which legacy binary, where it lives under <BNGPATH>,
# and the regime/labels stamped into the report.
TRACKS = {
    "ssa": {"legacy_label": "run_network", "legacy_rel": ("bin", "run_network"), "regime": "ssa"},
    "nf": {"legacy_label": "NFsim", "legacy_rel": ("bin", "NFsim"), "regime": "nf"},
}


# --------------------------------------------------------------------------- #
# Tool resolution
# --------------------------------------------------------------------------- #
# The legacy NF call is written for NFsim 2's defaults (legacy_nf_flags), so the NF
# track refuses an older NFsim.
NFSIM_MIN_MAJOR = 2


def _resolve_bng_tools(track: str) -> tuple[str, str]:
    """(BNG2.pl, legacy_bin) via the shared resolver; never hardcoded.

    ``_core.require_bng`` takes ``$BNG2_PL`` / ``$BNGPATH`` first (either the
    BioNetGen folder or a direct BNG2.pl path) and falls back to the copy
    PyBioNetGen bundles, reporting every place it looked if none works. The
    legacy binary is ``run_network`` (SSA) or ``NFsim`` (NF), under ``<root>/bin/``.
    """
    r = require_bng(
        "the reference stack (BNG2.pl netgen + the legacy stochastic binary) must "
        "be resolvable to run this matrix."
    )
    root = r.root
    bng2_pl = str(r.bng2_pl)
    legacy = str(root.joinpath(*TRACKS[track]["legacy_rel"]))
    if not Path(legacy).exists():
        sys.exit(
            f"ABORT: {TRACKS[track]['legacy_label']} not found at {legacy} "
            "(expected under <BNGPATH>/bin/)"
        )
    if track == "nf":
        ver = bc.nfsim_version(legacy)
        if ver is None or int(ver.split(".")[0]) < NFSIM_MIN_MAJOR:
            sys.exit(
                f"ABORT: {legacy} is NFsim {ver or 'of unknown version'}; this track calls "
                f"NFsim {NFSIM_MIN_MAJOR} or later (BioNetGen 2.9.4 or later), which checks "
                "a rule's + and . by default. NFsim 1 blocks same-complex binding only "
                "under -cb, so it would not run the model bngsim runs (#2173)."
            )
    return bng2_pl, legacy


def legacy_nf_flags(nf_bscb: bool) -> list[str]:
    """The flags the legacy NFsim run gets for bngsim's binding mode (#1549, #2173).

    NFsim 2 checks a rule's ``+`` and ``.`` by default, as bngsim does under
    ``block_same_complex_binding=True`` and BNG2.pl's network does: two reactant
    patterns joined by ``+`` match two complexes, and a rule that breaks a bond
    leaves its products apart (``+``) or joined (``.``) as written. ``-cb`` and
    ``-bscb`` only restate that default, and a Species observable turns on NFsim 2's
    complex tracking by itself, so a blocking run gets no flag.

    Off mode has no matching call. Under ``block_same_complex_binding=False`` bngsim
    lets a bimolecular rule bind two molecules of one complex and still checks the
    products: a rule written ``A.B -> A + B`` does not fire where A and B would stay
    in one complex. NFsim 2's ``-no-bscb`` turns off both checks, so there such a
    rule breaks a bond inside a ring, and NFsim 2 has no flag that unblocks binding
    but keeps the product check. ``-no-bscb`` is the nearest call, so an off-mode row
    on a model with such a rule (overlap_rules2, for one) compares two engines
    running different dynamics: off mode is for timing, not parity.
    """
    return [] if nf_bscb else ["-no-bscb"]


def nf_run_settings(sspec: dict, nf_bscb: bool) -> dict:
    """Set an NF job's run spec in place, for both engines, and return it.

    NFsim has no t_start offset (it always simulates [0, t_end]), so the bngsim side
    starts at 0 too and the two grids coincide; the corpus has no t_start>0 NF
    action, so this only guards a future one. bngsim blocks same-complex binding
    per ``nf_bscb``, and the legacy run gets :func:`legacy_nf_flags`.
    """
    sspec["t_start"] = 0.0
    sspec["nf_bscb"] = bool(nf_bscb)
    sspec["nf_flags"] = legacy_nf_flags(nf_bscb)
    return sspec


# --------------------------------------------------------------------------- #
# Known reference-side NF divergences
# --------------------------------------------------------------------------- #
# A network-free (NF) DIFF on one of these models is a known LEGACY-NFsim bug, not a
# bngsim defect: the legacy run, given bngsim's binding mode and seed counts as every
# job is (#1549, #2173), still disagrees with an INDEPENDENT oracle that bngsim agrees
# with — BNG2.pl's own reaction network run by an SSA (bngsim's and ``run_network``'s),
# an ODE network, bngsim's RuleMonkey engine (an independent network-free
# implementation), or the model's documented analytic answer. That is what
# attributes the divergence to the reference. This track keeps the honest DIFF but
# tags the row ``subclass="ref_bscb"`` (a historical name) so the matrix renders it
# KNOWN REF (non-scoring). Keyed by the model-id stem; an entry gives the ``issue``
# and the ``reason``, with the oracle's numbers.
#
# None is known against NFsim 2.0.1 (#2173). The ten entries this held against NFsim
# 1.14.3 were its faults, which NFsim 2 fixed: a bond inside a ring broken by a rule
# written A.B -> A + B (ode_vs_nf_discrepancy, debug, debug_v3, overlap_rules2,
# testrings_wsh; upstream #48 and #51), a traversal limit one hop short of a bond made
# or broken beside a match (blbr_rings_posner1995, bench_blbr_rings_posner1995,
# ft_cooperative_binding; #52), a $-clamped species left unclamped
# (ft_clamped_species_strict; #60), and a homodimer deleted whole fired once per match
# (error; #148). Against NFsim 2.0.1 each passes at 10 replicates, with seeded
# trajectories equal to bngsim-NF's.
NF_KNOWN_REF: dict[str, dict] = {}


# NF models whose legacy NFsim reference cannot be compared against at all, and
# that no independent oracle runs within the nightly's budget. NF_KNOWN_REF keeps
# an honest DIFF that a run of both engines produces. Here bngsim would need a
# raised time limit to finish, only to give a DIFF against a wrong reference,
# and every DIFF escalates to 30 replicates. So neither engine runs: the row is
# REFERENCE_FAILED with reference_refusal "known_invalid" and the reason.
#
# None is known against NFsim 2.0.1 (#2173). The one entry this held against NFsim
# 1.14.3, AMPK_MTORC1_ULK1_v2, runs right in NFsim 2.0.1 and is in NF_OVER_BUDGET.
#
# A record night writes no archive entry for such a model, so the next archive
# also leaves it out of differential_nf, which builds its NFsim-RuleMonkey jobs
# from the bng_nf archive (differential_run.nf_jobs). An entry comes out when a
# valid reference for the model exists.
NF_INVALID_REF: dict[str, dict] = {}


# NF models whose legacy NFsim reference is valid, but whose replicates take longer
# in one engine or both than the nightly's per-replicate cap (``--rep-timeout``, by default
# (``--timeout`` - 30 s) / 2 n_rep, 88.5 s at the nightly's 1,800 s) and per-job cap
# (``--timeout``) allow, so a run could only time out, after taking a worker for the
# whole cap on every live night. So neither engine runs: the row is REFERENCE_FAILED
# with reference_refusal "over_budget", which names the budget, not the reference,
# as what stops the comparison, and the reason gives each engine's measured time.
# The entry applies whatever caps a run sets; to run such a model under larger
# ones, take it out. As for NF_INVALID_REF, a record night writes no archive entry
# for such a model, which also leaves it out of differential_nf. An entry comes out
# when the model fits the budget.
NF_OVER_BUDGET = {
    "AMPK_MTORC1_ULK1_v2": {
        "issue": "#2173",
        "reason": "NFsim 2.0.1 no longer freezes on this model: at seeds 1-3 it runs to "
        "t = 10,800 at about 11 million firings per replicate, and its trajectories equal "
        "bngsim-NF's at every point. A replicate takes about 190 s in bngsim-NF and 180 s "
        "in NFsim on a Xeon E5-2695 v3, so the 10 replicates fit neither the nightly's "
        "88.5 s per-replicate cap nor its 1,800 s per-job cap. The NFsim-RuleMonkey "
        "comparison (differential_nf) timed out on this model at its 3,000 s cap every "
        "night. Until #2173 the model was in NF_INVALID_REF (#1818): legacy NFsim v1.14.3 "
        "stopped firing partway through every run and repeated that state to t = 10,800, "
        "from a rate law read while a firing has its molecules out of the observables "
        "(RuleWorld/nfsim#115; AMPK_boost_factor() = 1+9*TSC2_S1387_P/TSC2tot is such a "
        "rate). bngsim-NF froze the same way until #1821 carried the upstream change, so "
        "the row's old PASS compared two frozen ensembles.",
    },
    # Both below are over budget in the legacy NFsim only. NFsim 2.0.2, which BioNetGen
    # 2.9.6 bundles, walks a molecule's whole complex in getSpeciesCompartment() each
    # time checkMolecularity() tries a rule with two reactant patterns, so a run slows
    # as its largest complex grows. bngsim's vendored NFsim carries the fix
    # (bngsim/carry-species-compartment-without-a-walk) and runs both in seconds.
    "nfsim_aggregation_gelation": {
        "issue": "#2135",
        "reason": "A gelling aggregation model. NFsim 2.0.1 (BioNetGen 2.9.5) ran a "
        "replicate to t = 50 in 0.74 s on the v10 record night. NFsim 2.0.2 (BioNetGen "
        "2.9.6) took 1.4 s to t = 0.05, 5.4 s to t = 0.2 and 13.5 s to t = 0.5, slowing "
        "as the gel grows, and no replicate reached t = 50 within 270 s (macOS x86_64). "
        "Nearly all of its time is in Molecule::getSpeciesCompartment(), which walks "
        "the gel on each try to fire a two-reactant rule. The v11 record night timed "
        "the job out at its 1,800 s cap. bngsim-NF, whose NFsim carries the fix, runs "
        "a replicate in about 1 s, and on the v10 record night its 10-replicate "
        "ensemble was 0 sigma from NFsim 2.0.1's at every point. Reported upstream as "
        "RuleWorld/nfsim#213; the entry comes out once the reference NFsim has the fix.",
    },
    "Model_ZAP": {
        "issue": "#2135",
        "reason": "NFsim 2.0.1 (BioNetGen 2.9.5) ran a replicate to t = 241 in 4.5 s on "
        "the v10 record night. NFsim 2.0.2 (BioNetGen 2.9.6) took 61 s to reach "
        "t = 24.1, a tenth of the horizon, where NFsim 2.0.1 took 3.5 s on the same "
        "machine (macOS x86_64), and the v11 record night timed the job out at its "
        "1,800 s cap. The cause is the complex walk that slows nfsim_aggregation_gelation. "
        "bngsim-NF, whose NFsim carries the fix, runs a replicate in about 4.4 s, and "
        "on the v10 record night its 10-replicate ensemble was 0 sigma from NFsim "
        "2.0.1's at every point. Reported upstream as RuleWorld/nfsim#213; the entry "
        "comes out once the reference NFsim has the fix.",
    },
}

# Each table whose models run neither engine: (table, its name, the row's
# reference_refusal, what the row's note says, what its comment says).
_NOT_RUN = (
    (
        NF_INVALID_REF,
        "NF_INVALID_REF",
        "known_invalid",
        "the nightly has no usable legacy NFsim reference for this model",
        "The legacy NFsim reference is not usable for this model",
    ),
    (
        NF_OVER_BUDGET,
        "NF_OVER_BUDGET",
        "over_budget",
        "the legacy NFsim reference for this model is valid but does not fit the nightly's budget",
        "The legacy NFsim reference for this model does not fit the nightly's budget",
    ),
)


def not_run_reference(track: str, stem: str) -> dict | None:
    """The row of a model catalogued to run neither engine, or None.

    On the nf track a model in ``NF_INVALID_REF`` gets ``status="reference_failed"``
    and ``reference_refusal="known_invalid"`` (no usable legacy reference), and one in
    ``NF_OVER_BUDGET`` gets ``reference_refusal="over_budget"`` (a valid reference
    the nightly's budget does not fit). The caller runs neither engine. The exception
    text, which a verdict file keeps as the row's note, says so first.
    """
    if track != "nf":
        return None
    for table, name, refusal, what, why in _NOT_RUN:
        art = table.get(stem)
        if art is not None:
            return {
                "status": "reference_failed",
                "reference_refusal": refusal,
                "value": None,
                "exception": (
                    f"NFsim (legacy): {refusal}: {what} ({art['issue']}); see {name}. "
                    "Neither engine ran."
                ),
                "comment": f"{why}: {art['reason']} Neither engine ran; unscored.",
            }
    return None


# SSA dispositions folded from parity_diff.py's KNOWN_STOCHASTIC_ARTIFACTS (GH #69),
# restricted to the models that still DIFF in the current full sweep. Two kinds:
#   ``ref_bscb``      -> KNOWN REF: an independent oracle shows bngsim is the accurate
#                        side and the legacy engine is the outlier (GH #118: a
#                        .net-faithful Gillespie sampler + COPASI's direct-method
#                        Gillespie both track bngsim).
#   ``known_artifact``-> KNOWN ARTIFACT: a benign sampling artifact both engines agree
#                        on (ensemble means match; the residual is finite-N phase scatter).
SSA_KNOWN_DISPOSITION = {
    "Kholodenko2000": {
        "subclass": "ref_bscb",
        "issue": "GH #118",
        "reason": "MAPK cascade with observable-dependent functional propensities. bngsim-SSA "
        "and legacy-SSA disagree on Obs_MAPK; two independent oracles — a .net-faithful "
        "Gillespie sampler and COPASI's direct-method Gillespie — both track bngsim, while "
        "legacy is the outlier. bngsim is the accurate side.",
    },
    "V2005_bistable_gene": {
        "subclass": "ref_bscb",
        "issue": "GH #118",
        "reason": "Bistable gene circuit (Hill induction + fractional-power kinetics). An "
        "independent .net-faithful Gillespie oracle finds bngsim at least as accurate as "
        "legacy (mean rel 0.10 vs 0.18); the residual is intrinsic bistable basin-occupancy "
        "variance, not a bngsim defect.",
    },
    "Krishna2006": {
        "subclass": "known_artifact",
        "issue": "benign finite-N phase scatter",
        "reason": "NF-κB spiky oscillator. bngsim-SSA and legacy-SSA ensemble means agree to "
        "~2%; the sub-threshold per-cell agreement is genuine phase scatter on a spiky "
        "oscillator — both engines agree, neither is wrong.",
    },
}


def annotate_ref_bscb(res: dict, status: str, track: str, stem: str) -> dict:
    """Tag a known reference-side NF DIFF in place and return ``res`` (GH #183/#69).

    A DIFF on a catalogued NF model (``NF_KNOWN_REF``) is a known legacy-NFsim bug, not a
    bngsim defect: we keep the honest ``status="diff"`` but set ``res["subclass"]="ref_bscb"``
    and rewrite the comment so the matrix renders it KNOWN REF (non-scoring). A no-op for any
    other (status, track, stem) — only an nf-track DIFF on a catalogued model is tagged.
    """
    if status != "diff" or track != "nf":
        return res
    art = NF_KNOWN_REF.get(stem)
    if art is None:
        return res
    res["subclass"] = "ref_bscb"
    res["comment"] = (
        f"Known legacy NFsim limitation, not a bngsim error: {art['reason']} bngsim is correct "
        f"here → non-scoring. (Raw: {res.get('comment', '')})"
    )
    return res


def annotate_ssa_known(res: dict, status: str, track: str, stem: str) -> dict:
    """Tag a known SSA disposition in place and return ``res`` (GH #69, from parity_diff).

    A no-op unless an ssa-track DIFF on a catalogued model. ``ref_bscb`` renders KNOWN REF
    (legacy is the outlier, bngsim confirmed by an independent oracle); ``known_artifact``
    renders KNOWN ARTIFACT (a benign sampling artifact both engines agree on). Both
    non-scoring.
    """
    if status != "diff" or track != "ssa":
        return res
    art = SSA_KNOWN_DISPOSITION.get(stem)
    if art is None:
        return res
    res["subclass"] = art["subclass"]
    if art["subclass"] == "ref_bscb":
        res["comment"] = (
            f"Known reference-engine divergence, not a bngsim error ({art['issue']}): "
            f"{art['reason']} (Raw: {res.get('comment', '')})"
        )
    else:
        res["comment"] = (
            f"Known benign stochastic artifact ({art['issue']}): {art['reason']} "
            f"(Raw: {res.get('comment', '')})"
        )
    return res


def reference_failure_comment(track: str, legacy_label: str, leg_exc: str) -> str:
    """Human attribution for known legacy-reference failure modes."""
    if track == "ssa" and "edgepop:" in leg_exc:
        return (
            "The reference engine failed while evaluating a molecule/edge-population "
            "observable (run_network 'edgepop' error) — no reference ensemble to compare. "
            "bngsim ran fine; unscored."
        )
    if track == "nf" and "NO_STATE" in leg_exc:
        return (
            "The reference NFsim engine failed while evaluating a ring/bond observable "
            "(NO_STATE in the legacy output) — no reference ensemble to compare. "
            "bngsim ran fine; unscored."
        )
    return (
        f"The reference engine ({legacy_label}) failed here — no reference ensemble to "
        "compare against. bngsim ran fine; unscored."
    )


# --------------------------------------------------------------------------- #
# Comparison (shared _core ensemble oracle over the observables, by name)
# --------------------------------------------------------------------------- #
def _score_fallback_oracles(
    res, track, legacy_label, leg_exc, bn, ng_outcome, bn_rr, rr_oracle, rr_capped_tend
) -> None:
    """Score a row whose legacy reference failed against the fallback oracles.

    ``ng_outcome`` is :func:`net_gillespie.run_net_gillespie`'s outcome (``None`` off
    the SSA track); ``rr_oracle`` is RoadRunner's ensemble or ``None``. Fills
    ``res`` in place.

    Which oracle scores a row must not depend on the runner's speed (issue #881).
    net_gillespie's support is decided by its gate and its deterministic event caps,
    which read the same on every machine, so RoadRunner takes over only where one of
    those says no. When net_gillespie supports the ``.net`` but its wall-clock
    safety stop fires, the row is REFERENCE_FAILED and says so, rather than being
    scored against a different oracle than the one a faster runner used. Whatever
    the reason net_gillespie produced nothing, the comment names it.
    """
    ng_oracle = ng_outcome.values if ng_outcome is not None else None
    if ng_oracle is not None:
        # Primary verdict from the fully-independent .net Gillespie. When
        # RoadRunner also ran, fold its agreement in as corroboration (a
        # second engine confirming the same .net), without changing the
        # scored verdict.
        o_status, o_value, o_comment, o_metric, o_tol = _compare_stoch(bn, ng_oracle)
        res["status"], res["value"] = o_status, o_value
        res["metric"], res["tol"] = o_metric, o_tol
        res["subclass"] = "oracle_net_gillespie"
        res["exception"] = leg_exc  # keep legacy failure as detail
        corrob = ""
        if rr_oracle is not None:
            # Second-engine cross-check (scored against bn_rr, the horizon-
            # matched slice). JobResult carries no structured corroboration
            # field, so the verdict rides in the (persisted) comment.
            try:
                c_status, c_value, *_ = _compare_stoch(bn_rr, rr_oracle)
                horizon = f" over t≤{rr_capped_tend:g}" if rr_capped_tend is not None else ""
                corrob = (
                    f" Corroborated by a SECOND engine (RoadRunner on bngsim's "
                    f".net→SBML){horizon}: {c_status.upper()} at {c_value * 100:.1f}%."
                )
            except Exception:
                pass
        res["comment"] = (
            f"Legacy reference ({legacy_label}) failed here, so bngsim was "
            f"scored against an INDEPENDENT .net Gillespie oracle instead (reads the "
            f".net groups block, so it sidesteps the run_network observable crash). "
            f"{o_comment}{corrob}"
        )
        return
    why = f" The .net Gillespie oracle {ng_outcome.describe()}." if ng_outcome is not None else ""
    if ng_outcome is not None and ng_outcome.reason == "wall_budget":
        res["status"], res["exception"] = "reference_failed", leg_exc
        res["subclass"] = "oracle_net_gillespie_budget"
        res["comment"] = (
            f"Legacy reference ({legacy_label}) failed here, and the .net Gillespie "
            f"oracle, which supports this .net, did not finish:{why} The row is left "
            f"unscored rather than scored against RoadRunner, since a faster runner "
            f"would have scored it against net_gillespie (issue #881)."
        )
        return
    if rr_oracle is not None:
        # net_gillespie refused this .net (functional/time-dependent/
        # concentration net beyond its gate, or past its event caps) but
        # RoadRunner scored it — the second engine EXTENDS coverage past what
        # the primary oracle reaches. Scored against bn_rr (the horizon-matched
        # slice; == bn unless capped).
        o_status, o_value, o_comment, o_metric, o_tol = _compare_stoch(bn_rr, rr_oracle)
        res["status"], res["value"] = o_status, o_value
        res["metric"], res["tol"] = o_metric, o_tol
        res["subclass"] = "oracle_roadrunner"
        res["exception"] = leg_exc  # keep legacy failure as detail
        horizon = (
            f" The full horizon is too costly for RoadRunner's Gillespie on this "
            f"network, so the means were validated over the early t≤{rr_capped_tend:g} "
            f"window (means-gated; second-moment fidelity tracked separately)."
            if rr_capped_tend is not None
            else ""
        )
        res["comment"] = (
            f"Legacy reference ({legacy_label}) failed here and the .net Gillespie "
            f"oracle produced no ensemble, so bngsim's SSA was scored against an "
            f"INDEPENDENT engine — libRoadRunner's Gillespie on bngsim's faithful "
            f".net→SBML export (assignment-rule observables sidestep the run_network "
            f"crash).{why} {o_comment}{horizon}"
        )
        return
    res["status"], res["exception"] = "reference_failed", leg_exc
    res["comment"] = reference_failure_comment(track, legacy_label, leg_exc) + why


def _compare_stoch(bn, leg) -> tuple[str, float, str, str, float]:
    """(status, value, comment, metric, tol) for one stochastic job.

    ``bn``/``leg`` are ``(time, obs[n_rep,n_time,n_obs], obs_names)``. We align the
    two ensembles on the shared observable names, reduce each to per-cell
    ``(mean, sem)`` and its counts of non-finite replicates
    (:func:`_core.oracles.ensemble_stats_finite`), and apply
    ``ensemble_verdict`` (K-sigma frac-pass). metric = ``ensemble_frac_pass`` (higher
    is better; PASS iff >= ENSEMBLE_PASS_FRAC), the realized oracle the bng_parity
    correctness suite also records.
    """
    bn_t, bn_v, bn_n = bn
    leg_t, leg_v, leg_n = leg
    metric, tol = "ensemble_frac_pass", differ.ENSEMBLE_PASS_FRAC
    aligned = bc.align_observables_by_name(bn_n, bn_v, leg_n, leg_v)
    if aligned is None:
        return ("diff", 0.0, "Disjoint observables — nothing in common to compare.", metric, tol)
    bn_a, leg_a, common = aligned
    bn_mean, bn_sem, bn_counts = oracles.ensemble_stats_finite(bn_a)
    leg_mean, leg_sem, leg_counts = oracles.ensemble_stats_finite(leg_a)
    # Effect-size-preserving gate: scale the per-cell sigma threshold by sqrt(N/10)
    # so a larger ensemble tightens the statistical *precision* without mechanically
    # shrinking the *meaningful* difference the gate flags (GH #190; mirrors rr_parity).
    k = differ.ensemble_k_for(bn_a.shape[0])
    v = differ.ensemble_verdict(
        bn_mean, bn_sem, leg_mean, leg_sem, k=k, counts_a=bn_counts, counts_b=leg_counts
    )
    status = "pass" if v["passed"] else "diff"
    pct = round(v["frac_pass"] * 100, 1)
    comment = (
        f"Ensemble means ({bn_a.shape[0]} replicates/engine) agree within tolerance at {pct}% of "
        f"points across {len(common)} observables; worst point {v['max_z']:.0f}σ apart "
        f"(gate {k:.1f}σ, scaled √(N/10))."
    )
    if v["n_nonfinite_diff"]:
        comment += (
            f" {v['n_nonfinite_diff']} point(s) disagree on how many replicates are not "
            "finite, each counted as a point outside tolerance (issues #2304, #2314)."
        )
    return status, float(v["frac_pass"]), comment, metric, tol


def _run_escalation(
    bn,
    leg,
    status,
    value,
    comment,
    metric,
    m_tol,
    *,
    n_rep_base,
    seed_base,
    compare,
    escalate,
):
    """Direction-of-change seed-escalation (GH #69 oracle, GH #185 discriminator).

    Starting from the base verdict ``(status, value, comment, metric, m_tol)`` over
    ensembles ``bn``/``leg`` (each ``(time, obs[n_rep,n_time,n_obs], names)``),
    accumulate replicates up :data:`ESCALATION_RUNGS` while a DIFF keeps IMPROVING
    (finite-N noise converging) and stop as soon as it stalls or worsens (a real
    divergence). ``compare(bn, leg) -> (status, value, comment, metric, tol)``
    re-runs the verdict; ``escalate(delta, seed_base, rung) -> (add_bn, add_leg)``
    runs ``delta`` more replicates of each engine to pool on. The discriminator is
    pure w.r.t. those two callables, so it is unit-testable without an engine.

    Returns ``(status, value, comment, metric, m_tol, prog, escalation_stalled)``:
    ``prog`` is the ``[(n_rep, round(frac_pass, 4)), ...]`` rungs walked, and
    ``escalation_stalled`` is True iff escalation stopped on a non-improving DIFF
    (vs. clearing to PASS, running out of rungs, or a build/grid error). When more
    than the base rung was walked, the returned ``comment`` is prefixed with a
    plain-English lead describing the trajectory (noise-converged / real-divergence
    / narrowing-but-unresolved).
    """
    cur_n_rep = int(n_rep_base)
    prog = [(cur_n_rep, round(float(value), 4))]
    # GH #185 direction-of-change: escalate ANY DIFF (no fixed floor) and let the
    # trend decide. prev_value is the frac_pass at the start of the current rung;
    # escalation_stalled records that we stopped because agreement did not improve
    # (a real divergence) rather than because we ran out of rungs.
    prev_value = float(value)
    escalation_stalled = False
    for target in ESCALATION_RUNGS:
        if status != "diff" or target <= cur_n_rep:
            break
        try:
            add_bn, add_leg = escalate(target - cur_n_rep, seed_base + cur_n_rep, target)
        except ArchiveMiss:
            raise
        except Exception as exc:
            comment += f" | escalation to N={target} aborted: {type(exc).__name__}"
            break
        if add_bn[1].shape[1:] != bn[1].shape[1:] or add_leg[1].shape[1:] != leg[1].shape[1:]:
            comment += f" | escalation to N={target} skipped (grid mismatch)"
            break
        bn = (bn[0], np.concatenate([bn[1], add_bn[1]], axis=0), bn[2])
        leg = (leg[0], np.concatenate([leg[1], add_leg[1]], axis=0), leg[2])
        cur_n_rep = target
        status, value, comment, metric, m_tol = compare(bn, leg)
        prog.append((target, round(float(value), 4)))
        # Stop early on a real divergence: still a DIFF and agreement did not improve
        # over the previous rung. Noise instead climbs and falls through to the next
        # rung (or clears the bar to PASS).
        if status == "diff" and float(value) <= prev_value + ESCALATE_IMPROVE_EPS:
            escalation_stalled = True
            break
        prev_value = float(value)

    if len(prog) > 1:
        first_n, final_n = prog[0][0], prog[-1][0]
        if status == "pass":
            lead = (
                f"Borderline at {first_n} replicates (within finite-sample scatter); "
                f"agreement converged by {final_n} replicates/engine — sampling noise, not "
                f"a real divergence."
            )
        elif escalation_stalled:
            lead = (
                f"Disagreement does not close from {first_n} to {final_n} replicates/engine "
                f"(agreement stalled or worsened as replicates grew) — a real divergence, "
                f"not sampling noise."
            )
        else:
            lead = (
                f"Agreement narrowed from {first_n} to {final_n} replicates/engine but stayed "
                f"below tolerance at the replicate ceiling — still divergent, not positively "
                f"resolved as noise."
            )
        detail = ", ".join(f"{round(fp * 100)}% at {n}" for n, fp in prog)
        comment = f"{lead} (Agreement: {detail}.) " + comment

    return status, value, comment, metric, m_tol, prog, escalation_stalled


# --------------------------------------------------------------------------- #
# Worker (module-level so it is picklable under the 'spawn' start method)
# --------------------------------------------------------------------------- #
# ─── The reference archive (issue #805) ─────────────────────────────────────
#
# A live run can record, per job, everything the legacy stack produced: the
# artifact BNG2.pl built (the .net or BNG-XML, or the build failure) and every
# reference ensemble the job ran — the legacy ensemble, the native BNG2.pl
# protocol of a carry-over model, each seed-escalation rung, and the RoadRunner
# fallback oracle — each keyed by what it was asked for. A later run replays from
# that record with neither BNG2.pl nor the legacy binary installed. An entry whose
# inputs no longer match the job (the BNGL's and any injected action block's
# sha256, replicates, seed base, NF binding mode, how NFsim is called, the
# BioNetGen that made it) or whose derived run (interval, steps, molecule limit,
# segment mode) differs is stale (``archive_stale``); one
# that cannot be read at all is ``archive_unreadable``. A replay that asks for an
# ensemble the recorded run never ran, or for a failure recorded under a shorter
# timeout than the replay allows (given longer, the legacy run might have
# finished), is ``archive_unreplayable``. None is compared: all are
# REFERENCE_FAILED. The identity's ``reference_version`` is BioNetGen's: a
# recording writes the version it ran, and a replay asks for
# ``_bng_common.REFERENCE_BNG_VERSION``, the nightly's pin, so a move of the pin
# makes the archive stale by itself. Beside the identity, an entry records the
# harness's git revision; a replayed row reports the archived version as the
# reference's. Recording never changes a live
# verdict: an entry that cannot be written is reported on stderr, and the row is
# what the live run made it.
# 2: the file name carries a hash of the key, so two keys that sanitize alike
# no longer share a file. 3 (#2173): BioNetGen 2.9.5 (NFsim 2.0.1) replaced 2.9.3
# (NFsim 1.14.3) as the reference, so an older entry's .net or BNG-XML and its
# ensembles are another BioNetGen's. Since then the identity names the BioNetGen
# too, so a later move of the pin needs no new format.
ARCHIVE_FORMAT = 3
# How this runner calls the legacy NFsim, part of an NF entry's identity. An entry
# without it (absent, 1) was recorded with ``-cb`` only for a model with a Species
# observable, on the raw XML. 2 (#1549): ``-cb`` whenever bngsim blocks same-complex
# binding, on an XML whose fractional seed counts are rounded half-up. 3 (#2173):
# NFsim 2's call, no flag when bngsim blocks and ``-no-bscb`` when it does not
# (legacy_nf_flags), on the rounded XML. A replay of an older entry is
# ``archive_stale`` until the archive is re-recorded.
NF_REFERENCE_CALL = 3


class ArchiveMiss(Exception):
    """A replay needed a reference result the archive does not hold."""


def _archive_file(directory, key: str) -> Path:
    # The readable part is sanitized, so the hash keeps keys such as a/b and a_b apart.
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return Path(directory) / f"{re.sub(r'[^A-Za-z0-9._-]', '_', key)}-{digest}.npz"


def _sha256(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode()).hexdigest()


def _json_bytes(obj) -> np.ndarray:
    return np.frombuffer(json.dumps(obj).encode(), dtype=np.uint8)


def archive_identity(spec: dict, bngl_text: str) -> dict:
    """The job's inputs an archived reference is valid for, with the BioNetGen it
    comes from: the one that runs, or on a replay the nightly's
    (:func:`_bng_common.archive_reference_version`)."""
    return {
        "format": ARCHIVE_FORMAT,
        "model_id": spec["model_id"],
        "track": spec["track"],
        "bngl_sha256": _sha256(bngl_text),
        "inject_sha256": _sha256(spec.get("inject")),
        "n_rep": int(spec["n_rep"]),
        "seed_base": int(spec["seed_base"]),
        "nf_bscb": bool(spec["nf_bscb"]) if spec["track"] == "nf" else None,
        "nf_reference_call": NF_REFERENCE_CALL if spec["track"] == "nf" else None,
        "reference_version": spec.get("archive_bng_version"),
    }


def run_identity(sspec: dict, multiseg: bool) -> dict:
    """The run the reference was made for, as derived from the built artifact."""
    return {
        "t_start": float(sspec["t_start"]),
        "t_end": float(sspec["t_end"]),
        "n_steps": int(sspec["n_steps"]),
        "gml": sspec.get("gml"),
        "mode": "multi_segment" if multiseg else "single_segment",
    }


class Legacy:
    """The legacy side of one job: live, live and recorded, or replayed.

    :meth:`build` stands in for the artifact build and :meth:`call` for any
    reference ensemble, keyed by what it was asked for. Recording rewrites the
    job's entry after every call, so a worker killed mid-escalation still leaves
    what it ran. Replaying raises :class:`ArchiveMiss` for anything the entry
    does not hold. With neither, both pass straight through, holding nothing."""

    def __init__(self, spec: dict, bngl_text: str, *, replay=None, record_to=None):
        self.spec, self.replay, self.record_to = spec, replay, record_to
        self.identity = archive_identity(spec, bngl_text)
        self.meta = {**self.identity, "calls": {}}
        if replay:
            # The identity holds the BioNetGen a replay asks for. The row reports the
            # one the entry recorded, which _load brings with the entry, and none
            # where there is no usable entry.
            self.meta["reference_version"] = None
        if record_to:
            self.meta["harness_git_rev"] = git_rev(str(HERE))
        self.arrays: dict[str, tuple] = {}
        self.stale = ""
        self.refusal = ""  # archive_stale / archive_unreadable, where self.stale says why
        self.write_error = ""
        self.last_wall = 0.0
        if replay:
            self._load()

    @property
    def reference_version(self) -> str | None:
        return self.meta.get("reference_version")

    def _refuse(self, refusal: str, why: str) -> None:
        self.refusal, self.stale = refusal, why

    def _unreplayable_failure(self, what: str, recorded_timeout) -> None:
        """A failure recorded under a shorter timeout than this run allows is no
        record of what this run would do: given longer, it might have finished."""
        now = self.spec.get("sub_timeout")
        if recorded_timeout is not None and now is not None and now > recorded_timeout:
            raise ArchiveMiss(
                f"the recorded {what} failed under a {recorded_timeout:g}s timeout, and this "
                f"run allows {now:g}s"
            )

    def build(self, build, workdir: Path, suffix: str):
        """``(artifact, build_sec, build_err)`` as ``build()`` returns them."""
        if self.replay:
            if self.stale:
                raise ArchiveMiss(self.stale)
            b = self.meta.get("build")
            if b is None:
                raise ArchiveMiss("the recorded run never built this model")
            artifact = None
            if b.get("artifact_text") is not None:
                artifact = workdir / f"model{suffix}"
                artifact.write_text(b["artifact_text"])
            else:
                self._unreplayable_failure("build", b.get("sub_timeout"))
            return artifact, b["build_sec"], b.get("build_err", "")
        artifact, build_sec, build_err = build()
        if self.record_to:
            self.meta["build"] = {
                "build_sec": build_sec,
                "build_err": build_err,
                "artifact_text": None if artifact is None else Path(artifact).read_text(),
                "sub_timeout": self.spec.get("sub_timeout"),
            }
            self._save()
        return artifact, build_sec, build_err

    def check_run(self, sspec: dict, multiseg: bool) -> None:
        want = run_identity(sspec, multiseg)
        if not self.replay:
            if self.record_to:
                self.meta["run"] = want
                self._save()
            return
        got = self.meta.get("run") or {}
        changed = [k for k in want if got.get(k) != want[k]]
        if changed:
            self._refuse("archive_stale", f"the run's {', '.join(changed)} changed")
            raise ArchiveMiss(self.stale)

    def call(self, key: str, fn, *args, **kwargs):
        """``fn(*args, **kwargs)``, recorded or replayed under ``key``. ``fn``
        returns ``(time, obs, names[, timing])`` or ``None``."""
        if self.replay:
            c = self.meta["calls"].get(key)
            if c is None:
                raise ArchiveMiss(
                    f"the replay needs the {key} ensemble, which the recorded run never ran"
                )
            self.last_wall = c.get("wall_sec", 0.0)
            if "error" in c:
                self._unreplayable_failure(f"{key} ensemble", c.get("sub_timeout"))
                raise type(c["error_type"], (RuntimeError,), {})(c["error"])
            if c.get("none"):
                return None
            t, v, n = self.arrays[key]
            if c.get("timing") is not None:
                return (
                    t,
                    v,
                    n,
                    {
                        **c["timing"],
                        "replayed_from_archive": True,
                        "reference_version": self.reference_version,
                    },
                )
            return t, v, n
        if not self.record_to:
            return fn(*args, **kwargs)
        t0 = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:
            self.meta["calls"][key] = {
                "error": str(exc),
                "error_type": type(exc).__name__,
                "sub_timeout": self.spec.get("sub_timeout"),
            }
            self._save()
            raise
        c = {"wall_sec": round(time.perf_counter() - t0, 6)}
        if out is None:
            c["none"] = True
        else:
            self.arrays[key] = tuple(out[:3])
            if len(out) > 3:
                c["timing"] = out[3]
        self.meta["calls"][key] = c
        self._save()
        return out

    def _save(self) -> None:
        """Rewrite the job's entry. A write that fails is the archive's problem,
        never the legacy run's: it must not reach a caller that would read it as
        the legacy ensemble failing, so it is reported and the run goes on (a
        later save rewrites the whole entry, and clears it)."""
        try:
            out = _archive_file(self.record_to, self.spec["key"])
            out.parent.mkdir(parents=True, exist_ok=True)
            arrays = {}
            keys = list(self.meta["calls"])
            for key, (t, v, n) in self.arrays.items():
                i = keys.index(key)
                arrays[f"time_{i}"] = np.asarray(t, dtype=float)
                arrays[f"obs_{i}"] = np.asarray(v, dtype=float)
                arrays[f"names_{i}"] = _json_bytes(list(n))
            tmp = out.with_name(out.name + ".tmp.npz")
            np.savez_compressed(tmp, meta=_json_bytes(self.meta), **arrays)
            tmp.replace(out)
        except Exception as exc:
            if not self.write_error:
                print(
                    f"  [archive] {self.spec['key']}: entry not written: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
            self.write_error = f"{type(exc).__name__}: {exc}"
        else:
            self.write_error = ""

    def _load(self) -> None:
        path = _archive_file(self.replay, self.spec["key"])
        if not path.is_file():
            self._refuse("archive_stale", "no entry for this job")
            return
        try:
            with np.load(path, allow_pickle=False) as z:
                got = json.loads(bytes(z["meta"]).decode())
                changed = [k for k in self.identity if got.get(k) != self.identity[k]]
                if changed:
                    self._refuse(
                        "archive_stale",
                        f"the job's {', '.join(changed)} changed"
                        + bc.reference_version_change(got, self.identity),
                    )
                    return
                arrays = {}
                for i, key in enumerate(got["calls"]):
                    if f"obs_{i}" in z:
                        arrays[key] = (
                            np.array(z[f"time_{i}"]),
                            np.array(z[f"obs_{i}"]),
                            json.loads(bytes(z[f"names_{i}"]).decode()),
                        )
        except Exception as exc:  # a corrupt or foreign file: the archive's fault
            self._refuse("archive_unreadable", f"{type(exc).__name__}: {exc}"[:300])
            return
        self.meta, self.arrays = got, arrays


def _not_from_archive(res: dict, legacy: Legacy, miss: ArchiveMiss, label: str) -> dict:
    """Stamp a replay that could not use the archive. Never compared."""
    kind = legacy.refusal or "archive_unreplayable"
    for k in ("value", "escalation", "subclass"):
        res.pop(k, None)
    res["value"] = None
    res["status"] = "reference_failed"
    res["reference_refusal"] = kind
    res["exception"] = f"{label} (archive): {kind}: {miss}"
    res["comment"] = (
        "The reference archive cannot stand in for the legacy stack here; "
        "run live or re-record it."
    )
    return res


def _bn_stoch_ensemble(track, artifact, spec, n_rep, seed_base, rep_timeout):
    """Run the bngsim N-replicate ensemble for ``track`` over the built artifact.
    Returns ``(time, obs, names, timing)``. Raises on a genuine bngsim failure."""
    if track == "ssa":
        return bc.bn_ssa_net(
            artifact,
            spec["t_start"],
            spec["t_end"],
            int(spec["n_steps"]) + 1,
            n_rep,
            seed_base,
            rep_timeout=rep_timeout,
        )
    return bc.bn_nf_xml(
        artifact,
        spec["t_start"],
        spec["t_end"],
        int(spec["n_steps"]) + 1,
        n_rep,
        seed_base,
        block_same_complex_binding=spec["nf_bscb"],
        molecule_limit=spec.get("gml"),
        rep_timeout=rep_timeout,
    )


def _legacy_stoch_ensemble(
    track, artifact, spec, legacy_bin, n_rep, seed_base, out_prefix, timeout
):
    """Run the legacy N-replicate ensemble for ``track``. Returns
    ``(time, obs, names, timing)``. Raises RuntimeError on a legacy failure."""
    if track == "ssa":
        return bc.run_network_ssa(
            artifact,
            legacy_bin,
            t_start=spec["t_start"],
            t_end=spec["t_end"],
            n_steps=int(spec["n_steps"]),
            n_rep=n_rep,
            seed_base=seed_base,
            out_prefix=out_prefix,
            timeout=timeout,
        )
    return bc.nfsim_run(
        artifact,
        legacy_bin,
        t_end=spec["t_end"],
        n_steps=int(spec["n_steps"]),
        n_rep=n_rep,
        seed_base=seed_base,
        out_prefix=out_prefix,
        timeout=timeout,
        gml=spec.get("gml"),
        flags=spec.get("nf_flags", ()),
        round_seeds=True,
    )


def _worker(spec: dict, q) -> None:
    """Run the build → bngsim ensemble → legacy ensemble pipeline for one job.

    Status is derived from per-engine outcome (the legacy stack is the existence
    proof). A build failure (netgen/writeXML) is BAD_TEST; no resolvable horizon is
    SKIP; a clean bngsim SSA refusal (validate_for_ssa) is UNSUPPORTED.
    """
    track = spec["track"]
    # A replay from a reference archive needs neither BNG2.pl nor the legacy
    # binary (issue #805).
    replay = spec.get("reference_archive")
    warmup = bc.measure_stoch_warmup(
        None if replay else spec.get("legacy_bin"), legacy_label=spec["legacy_label"]
    )

    res = {k: spec[k] for k in ("key", "model_id", "method")}
    res.update(
        {
            "metric": spec["metric"],
            "tol": spec["tol"],
            "value": None,
            "comment": "",
            "exception": "",
        }
    )

    def _with_settings(timing: dict) -> dict:
        settings = spec.get("settings")
        if settings:
            timing["settings"] = settings
        return timing

    bngl_path = Path(spec["bngl"])
    try:
        bngl_text = bngl_path.read_text(errors="replace")
    except Exception as exc:
        res["status"] = "bad_test"
        res["comment"] = "BNGL file could not be read."
        res["exception"] = f"unreadable BNGL: {type(exc).__name__}: {exc}"[:300]
        q.put(res)
        return

    # A catalogued unusable reference (NF_INVALID_REF), or one the budget does not
    # fit (NF_OVER_BUDGET): nothing to compare, so neither engine runs and no
    # archive entry is read or written (which also leaves the model out of the
    # next archive's differential_nf jobs).
    not_run = not_run_reference(track, bngl_path.stem)
    if not_run is not None:
        res.update(not_run)
        res["timing"] = _with_settings({"warmup": warmup})
        q.put(res)
        return

    legacy = Legacy(spec, bngl_text, replay=replay, record_to=spec.get("write_reference_archive"))
    if replay:
        res["reference_version"] = legacy.reference_version
    # An injected-action fixture (rehab/action_inject) REPLACES a dud model's
    # actions, so it — not the raw BNGL — is the source of both the SSA netgen caps
    # and the simulate horizon. Non-injected SSA jobs preserve the model's own
    # generate_network(...) call when it carries caps such as max_stoich/max_agg; NF
    # builds XML directly (network-free), so its fixture carries no generate_network.
    inject = spec.get("inject")
    horizon_text = inject or bngl_text
    gen_network = bc.injected_gen_network(inject) or (
        None if inject is not None else bc._model_gen_network(bngl_text)
    )
    # GH #177/#179: pre-representative state. A dirty_carryover model is driven through
    # the FULL protocol (multi_segment) on BOTH engines; a single-phase model bakes the
    # prefix into the shared artifact (option-1). multiseg is gated on the protocol being
    # session-replayable by ONE engine — a cross-engine ode/ssa->nf carry-over is not, so
    # it (and an injected fixture) keeps the single-segment ensemble. The replayability
    # probe uses simulate METHODS only (no .net needed yet), so it precedes the build.
    state_prefix, prefix_info = bc.state_setup_prefix(horizon_text, track=track)
    steps_probe, rep_probe = bc.parse_protocol(
        horizon_text, methods=bc._TRACK_METHODS[track], default_method=track, net_params={}
    )
    multiseg = (
        prefix_info["dirty_carryover"]
        and inject is None
        and rep_probe is not None
        and bc.protocol_session_replayable(steps_probe, track)
    )

    workdir = Path(tempfile.mkdtemp(prefix=f"bng_{track}_"))
    try:
        # 1. Build the shared artifact. A multiseg replay starts from the DECLARED IC
        #    (CLEAN artifact); a single-segment run bakes the state prefix.
        art_prefix = "" if multiseg else state_prefix
        if track == "ssa":
            artifact, build_sec, build_err = legacy.build(
                lambda: bc.generate_network(
                    bngl_text,
                    spec["bng2_pl"],
                    workdir,
                    timeout=spec["sub_timeout"],
                    gen_network=gen_network,
                    state_prefix=art_prefix,
                ),
                workdir,
                ".net",
            )
        else:
            artifact, build_sec, build_err = legacy.build(
                lambda: bc.generate_xml(
                    bngl_text,
                    spec["bng2_pl"],
                    workdir,
                    timeout=spec["sub_timeout"],
                    state_prefix=art_prefix,
                ),
                workdir,
                ".xml",
            )
        build_key = "netgen_sec" if track == "ssa" else "writexml_sec"
        if artifact is None:
            res["status"] = "bad_test"
            res["comment"] = (
                "Could not build this model to run (network/model generation failed) — a model "
                "problem, not bngsim."
            )
            res["exception"] = build_err
            res["timing"] = _with_settings(
                {"build": {build_key: round(build_sec, 6)}, "warmup": warmup}
            )
            q.put(res)
            return

        # 2. Continuation-aware representative spec (GH #179: fixes the t_start=0 secondary
        #    bug). For SSA tokens resolve against the .net parameter table; NF has no .net
        #    (numeric only). Injected fixtures / bare-action text fall back to the raw-text
        #    scanner (always single-segment). Unresolvable horizon -> SKIP.
        net_params = bc.read_net_parameters(artifact) if track == "ssa" else {}
        sspec = bc.representative_spec(horizon_text, track=track, net_params=net_params)
        if sspec is None:
            o = bc.parse_stoch_spec(horizon_text, net_params, track=track)
            if o is None:
                res["status"] = "skip"
                res["comment"] = (
                    f"No runnable {track.upper()} time-course (no simulate with a numeric t_end) "
                    "— nothing to compare."
                )
                res["timing"] = _with_settings(
                    {"build": {build_key: round(build_sec, 6)}, "warmup": warmup}
                )
                q.put(res)
                return
            sspec = {
                **o,
                "dirty_carryover": False,
                "steps": None,
                "rep_index": None,
                "rep_stmt_idx": None,
            }
            multiseg = False
        if sspec.get("steps") is None:
            multiseg = False
        if track == "nf":
            nf_run_settings(sspec, spec["nf_bscb"])
        rep_timeout = spec["rep_timeout"]
        legacy.check_run(sspec, multiseg)

        bn = bn_timing = None
        bn_exc = ""
        bn_unsupported = False
        bn_rep_timeout = False
        bn_wall = 0.0
        leg = leg_timing = None
        leg_exc = ""
        leg_wall = 0.0

        if multiseg:
            # GH #179: full-protocol carry-over ENSEMBLE — bngsim replay (per seed) vs
            # native BNG2.pl protocol (per seed), both reduced to the representative
            # segment. Any replay failure (a refusal, a SimulationTimeout, an
            # unresolvable species pattern, or a native-oracle error) FALLS BACK to the
            # single-segment ensemble below — the honest baseline; a genuine bngsim bug
            # still surfaces there, classified normally.
            try:
                t0 = time.perf_counter()
                bn = bc.bn_stoch_multiseg_ensemble(
                    artifact,
                    sspec,
                    track=track,
                    n_rep=spec["n_rep"],
                    seed_base=spec["seed_base"],
                    rep_timeout=rep_timeout,
                    block_same_complex_binding=(sspec["nf_bscb"] if track == "nf" else True),
                )
                bn_wall = time.perf_counter() - t0
                t0 = time.perf_counter()
                leg = legacy.call(
                    f"native:{spec['n_rep']}:{spec['seed_base']}",
                    bc.native_stoch_ensemble,
                    horizon_text,
                    spec["bng2_pl"],
                    workdir / "native",
                    track=track,
                    rep_stmt_idx=sspec["rep_stmt_idx"],
                    n_rep=spec["n_rep"],
                    seed_base=spec["seed_base"],
                    timeout=spec["sub_timeout"],
                    target_time=bn[0],
                )
                leg_wall = legacy.last_wall if replay else time.perf_counter() - t0
                # The multiseg ensemble runners return only (time, obs, names) — no
                # per-rep timing breakdown — but we DID measure the full N-replicate
                # WORKFLOW wall for each engine. Record it so multi-phase models appear
                # in the ensemble (WORKFLOW) figure instead of "produced no ensemble".
                # The harness-stripped ENGINE numbers (warm trajectory / propagation
                # CPU) are not available for a multi-segment protocol, so they stay
                # absent and these models simply don't enter the ENGINE comparison.
                _nrep = max(int(spec["n_rep"]), 1)
                bn_timing = {
                    "load_sec": None,
                    "ensemble_sec": round(bn_wall, 6),
                    "rep_median_sec": round(bn_wall / _nrep, 6),
                    "n_rep": int(spec["n_rep"]),
                    "multi_segment": True,
                    "config": {
                        "method": "Gillespie SSA (exact)" if track == "ssa" else "NFsim",
                        "rhs": "multi-phase protocol replay (per-segment)",
                        "codegen": None,
                    },
                }
                leg_timing = {
                    "ensemble_sec": round(leg_wall, 6),
                    "rep_median_sec": round(leg_wall / _nrep, 6),
                    "n_rep": int(spec["n_rep"]),
                    "n_calls": int(spec["n_rep"]),
                    "multi_segment": True,
                    "config": {
                        "method": f"{spec['legacy_label']} protocol",
                        "codegen": "multi-phase",
                    },
                }
            except ArchiveMiss:
                raise
            except Exception:
                multiseg = False
                bn = leg = None
                bn_wall = leg_wall = 0.0
                bn_timing = leg_timing = None

        if not multiseg:
            # 3a. bngsim single-segment ensemble (record status; do not short-circuit).
            try:
                t0 = time.perf_counter()
                t, v, n, bn_timing = _bn_stoch_ensemble(
                    track, artifact, sspec, spec["n_rep"], spec["seed_base"], rep_timeout
                )
                bn_wall = time.perf_counter() - t0
                bn = (t, v, n)
            except Exception as exc:
                # A clean validate_for_ssa refusal is UNSUPPORTED (an expected,
                # documented non-run), not an actionable EXCEPTION.
                if track == "ssa" and type(exc).__name__ == "SsaValidationError":
                    bn_unsupported = True
                    bn_exc = f"bngsim refused (validate_for_ssa): {exc}"[:400]
                elif type(exc).__name__ == "SimulationTimeout":
                    # A per-replicate wall-cap timeout is a TIMEOUT, not an actionable
                    # bngsim bug: bngsim is handed a tighter clock than the legacy
                    # reference (rep_timeout vs the full sub_timeout the legacy ensemble
                    # gets), so a heavy-but-correct model trips it while the reference
                    # finishes. Bucket it as TIMEOUT so it does not inflate EXCEPTION.
                    bn_rep_timeout = True
                    bn_exc = f"bngsim: SimulationTimeout: {exc}"[:400]
                else:
                    bn_exc = f"bngsim: {type(exc).__name__}: {exc}"[:400]

            # 3b. legacy single-segment ensemble (the reference; always run).
            try:
                t0 = time.perf_counter()
                t, v, n, leg_timing = legacy.call(
                    f"legacy:{spec['n_rep']}:{spec['seed_base']}",
                    _legacy_stoch_ensemble,
                    track,
                    artifact,
                    sspec,
                    spec["legacy_bin"],
                    spec["n_rep"],
                    spec["seed_base"],
                    str(workdir / "leg"),
                    spec["sub_timeout"],
                )
                leg_wall = legacy.last_wall if replay else time.perf_counter() - t0
                leg = (t, v, n)
            except ArchiveMiss:
                raise
            except Exception as exc:
                leg_exc = f"{spec['legacy_label']}: {type(exc).__name__}: {exc}"[:400]

        res["wall_sec"] = round(build_sec + bn_wall + leg_wall, 3)
        if leg is not None:
            res["leg_finite"] = bool(np.isfinite(leg[1]).all())

        n_obs = 0
        if bn is not None:
            n_obs = int(bn[1].shape[2]) if bn[1].ndim == 3 else 0
        elif leg is not None:
            n_obs = int(leg[1].shape[2]) if leg[1].ndim == 3 else 0
        timing: dict = {"build": {build_key: round(build_sec, 6)}}
        timing["spec"] = {
            "t_start": sspec["t_start"],
            "t_end": sspec["t_end"],
            "n_steps": int(sspec["n_steps"]),
            "n_rep": int(spec["n_rep"]),
            "seed_base": int(spec["seed_base"]),
            "n_obs": n_obs,
            "gml": sspec.get("gml"),
            # GH #179: dirty_carryover -> full-protocol replay vs native BNG2.pl protocol.
            "mode": "multi_segment" if multiseg else "single_segment",
        }
        if bn_timing:
            timing["bngsim"] = bn_timing
        if leg_timing:
            timing["legacy"] = (
                {
                    **leg_timing,
                    "replayed_from_archive": True,
                    "reference_version": legacy.reference_version,
                }
                if replay
                else leg_timing
            )
        timing["warmup"] = warmup
        res["timing"] = _with_settings(timing)

        # 4. Classify from per-engine status. The plain-English ``comment`` is the
        #    headline; the raw engine error stays in ``exception`` as a muted detail.
        if bn_unsupported:
            # bngsim cleanly refused. UNSUPPORTED regardless of the legacy outcome
            # (no bngsim trajectory to compare); keep the legacy timing for the row.
            res["status"] = "unsupported"
            res["comment"] = (
                "bngsim declines this model under this method (documented limitation) — no "
                "result to compare."
            )
            res["exception"] = bn_exc
            q.put(res)
            return
        if bn_rep_timeout:
            # bngsim hit the per-replicate wall cap. TIMEOUT regardless of the legacy
            # outcome (no completed bngsim ensemble to compare); keep legacy timing.
            res["status"] = "rep_timeout"
            res["comment"] = (
                f"A bngsim replicate exceeded the {rep_timeout:g}s cap; comparison stopped."
            )
            res["exception"] = bn_exc
            q.put(res)
            return
        if bn_exc or leg_exc:
            if bn_exc and leg_exc:
                res["status"], res["exception"] = "bad_test", f"{leg_exc} || {bn_exc}"
                res["comment"] = (
                    "Neither engine could run this model — a model/setup problem, not bngsim."
                )
            elif leg_exc:
                # SECOND-ORACLE ladder: the legacy reference (run_network) failed — most
                # often the 'edgepop' molecule/edge-population crash — so there is no
                # primary oracle. bngsim ran, so try to SCORE it against an INDEPENDENT
                # engine on the SAME .net. Two engines, both sidestepping edgepop:
                #   1. net_gillespie — a from-scratch .net Gillespie (own parser/RNG,
                #      shares NO bngsim code) reading the .net's pre-resolved groups block.
                #      FULLY independent, but supports only elementary constant-rate
                #      mass-action count-based nets. This is the PRIMARY oracle.
                #   2. net_roadrunner — libRoadRunner's Gillespie on bngsim's faithful
                #      .net→SBML export (observables become assignment-rule params → no
                #      pattern matching). Validates bngsim's SSA ENGINE against a second
                #      solver and reaches functional/concentration nets net_gillespie
                #      refuses; skips cleanly when libroadrunner is absent. SECOND engine.
                ng_outcome = rr_oracle = None
                # bn_rr is the bngsim ensemble the RR oracle is scored against — the
                # SAME as bn unless the horizon is capped (below), where it is bn's
                # leading slice so the two ensembles share a grid.
                bn_rr = bn
                rr_capped_tend = None
                if track == "ssa" and bn is not None:
                    ng_outcome = ng.run_net_gillespie(
                        artifact,
                        bn[0],
                        n_rep=int(spec["n_rep"]),
                        seed_base=int(spec["seed_base"]),
                    )
                    # When net_gillespie's safety stop fires nothing scores the row
                    # (see _score_fallback_oracles), so RoadRunner would only spend
                    # the rest of the job's wall.
                    if ng_outcome.reason != "wall_budget":
                        # RoadRunner's Gillespie cost grows with the horizon; cap it to
                        # the first RR_ORACLE_MAX_POINTS samples so a long/expensive net
                        # (prion) is still means-validated over its tractable early
                        # horizon rather than left unscored. SSA is causal → bn's
                        # leading slice is exactly that shorter-horizon ensemble.
                        k = min(len(bn[0]), RR_ORACLE_MAX_POINTS)
                        if k < len(bn[0]):
                            bn_rr = (bn[0][:k], bn[1][:, :k, :], bn[2])
                            rr_capped_tend = float(bn[0][k - 1])
                        try:
                            rr_oracle = legacy.call(
                                f"roadrunner:{len(bn_rr[0])}:{spec['n_rep']}:{spec['seed_base']}",
                                nrr.net_roadrunner_ensemble,
                                artifact,
                                bn_rr[0],
                                n_rep=int(spec["n_rep"]),
                                seed_base=int(spec["seed_base"]),
                                obs_names=list(bn[2]),
                            )
                        except ArchiveMiss:
                            raise
                        except Exception:
                            rr_oracle = None
                _score_fallback_oracles(
                    res,
                    track,
                    spec["legacy_label"],
                    leg_exc,
                    bn,
                    ng_outcome,
                    bn_rr,
                    rr_oracle,
                    rr_capped_tend,
                )
            else:
                res["status"], res["exception"] = "exception", bn_exc
                res["comment"] = (
                    "bngsim errored while the reference engine succeeded — an actionable bngsim issue."
                )
            q.put(res)
            return

        def _escalate_pair(delta, seed_base, rung):
            """Run ``delta`` MORE replicates of BOTH engines at ``seed_base`` (the same
            multiseg/single-segment path that produced the base ensembles), into
            rung-unique scratch dirs so successive rungs never collide. Returns the new
            ``(bn, leg)`` slices to pool onto the running ensembles."""
            if multiseg:
                b = bc.bn_stoch_multiseg_ensemble(
                    artifact,
                    sspec,
                    track=track,
                    n_rep=delta,
                    seed_base=seed_base,
                    rep_timeout=rep_timeout,
                    block_same_complex_binding=(sspec["nf_bscb"] if track == "nf" else True),
                )
                leg = legacy.call(
                    f"native:{delta}:{seed_base}",
                    bc.native_stoch_ensemble,
                    horizon_text,
                    spec["bng2_pl"],
                    workdir / f"native_n{rung}",
                    track=track,
                    rep_stmt_idx=sspec["rep_stmt_idx"],
                    n_rep=delta,
                    seed_base=seed_base,
                    timeout=spec["sub_timeout"],
                    target_time=b[0],
                )
            else:
                t, v, n, _tm = _bn_stoch_ensemble(
                    track, artifact, sspec, delta, seed_base, rep_timeout
                )
                b = (t, v, n)
                t, v, n, _tm = legacy.call(
                    f"legacy:{delta}:{seed_base}",
                    _legacy_stoch_ensemble,
                    track,
                    artifact,
                    sspec,
                    spec["legacy_bin"],
                    delta,
                    seed_base,
                    str(workdir / f"leg_n{rung}"),
                    spec["sub_timeout"],
                )
                leg = (t, v, n)
            return b, leg

        try:
            status, value, comment, metric, m_tol = _compare_stoch(bn, leg)
            # GH #69 seed-escalation oracle / GH #185 direction-of-change discriminator:
            # a BORDERLINE diff accumulates replicates up ESCALATION_RUNGS and is judged
            # by whether agreement IMPROVES (finite-N noise -> converges to PASS) or
            # stalls/worsens (a real disagreement -> stop early). The pooled ensemble at
            # each rung is the prior one plus the seeds in the next disjoint block, so
            # seeds are never recomputed. _run_escalation is pure w.r.t. its two
            # callables (unit-tested in tests/test_escalation.py).
            status, value, comment, metric, m_tol, prog, _stalled = _run_escalation(
                bn,
                leg,
                status,
                value,
                comment,
                metric,
                m_tol,
                n_rep_base=int(spec["n_rep"]),
                seed_base=spec["seed_base"],
                compare=_compare_stoch,
                escalate=_escalate_pair,
            )
            if len(prog) > 1:
                res["escalation"] = prog
            res["status"], res["value"], res["comment"] = status, value, comment
            res["metric"], res["tol"] = metric, m_tol
            # GH #183/#69: a DIFF on a known reference-side NF bug (legacy NFsim) or a
            # catalogued SSA disposition (legacy outlier / benign artifact) is not a bngsim
            # bug. Keep the honest DIFF but tag it so the matrix renders it non-scoring
            # (KNOWN REF / KNOWN ARTIFACT); the verdict is unchanged.
            annotate_ref_bscb(res, status, track, bngl_path.stem)
            annotate_ssa_known(res, status, track, bngl_path.stem)
        except ArchiveMiss:
            raise
        except Exception as exc:
            res["status"] = "exception"
            res["exception"] = f"compare: {type(exc).__name__}: {exc}"[:400]
        q.put(res)
    except ArchiveMiss as miss:
        q.put(_not_from_archive(res, legacy, miss, spec["legacy_label"]))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# Worker status -> _core Outcome (timeout/dead synthesized by the scheduler).
_OUTCOME = {
    "pass": Outcome.PASS,
    "diff": Outcome.DIFF,
    "exception": Outcome.EXCEPTION,
    "reference_failed": Outcome.REFERENCE_FAILED,
    "unsupported": Outcome.UNSUPPORTED,
    "bad_test": Outcome.BAD_TEST,
    "skip": Outcome.SKIP,
    "timeout": Outcome.TIMEOUT,  # scheduler hard per-job wall cap
    "rep_timeout": Outcome.TIMEOUT,  # bngsim per-replicate wall cap (in-worker)
    "dead": Outcome.EXCEPTION,
}


def _filter_jobs(jobs, args, track):
    """Jobs of the stochastic regime whose ``params.methods`` includes the track."""
    out = [
        j for j in jobs if j.method == "stochastic" and track in (j.params.get("methods") or [])
    ]
    if args.models:
        wanted = {x.strip() for x in args.models.split(",") if x.strip()}
        out = [j for j in out if j.model_id in wanted]
    if args.include:
        out = [j for j in out if args.include in j.model]
    if args.exclude:
        out = [j for j in out if args.exclude not in j.model]
    if args.tier:
        tiers = {x.strip() for x in args.tier.split(",") if x.strip()}
        out = [j for j in out if j.params.get("tier") in tiers]
    if args.limit:
        out = out[: args.limit]
    return out


def _job_timeout_override(job) -> dict | None:
    """The per-job wall-clock cap override, when no global ``--timeout`` is forced.

    An override extends the default cap and never cuts it: one at or below
    ``DEFAULT_STOCH_TIMEOUT`` is ignored. mlnr's 300 s, written when the default was
    180 s, cut its cap from 1800 s once the default rose, and the job timed out
    (#1549).
    """
    for ov in job.overrides:
        if ov.field == "timeout":
            try:
                cap = float(ov.value)
            except (ValueError, TypeError):
                return None
            return {"timeout": cap, "reason": ov.reason} if cap > DEFAULT_STOCH_TIMEOUT else None
    return None


def _override_summary(jobs) -> tuple[list[dict], dict[str, int]]:
    records: list[dict] = []
    counts: dict[str, int] = {}
    for j in jobs:
        for ov in j.overrides:
            counts[ov.field] = counts.get(ov.field, 0) + 1
            records.append(
                {
                    "model_id": j.model_id,
                    "field": ov.field,
                    "value": ov.value,
                    "reason": ov.reason,
                }
            )
    return records, counts


def _make_progress():
    def _cb(done: int, total: int, res: dict) -> None:
        if done % 10 == 0 or done == total:
            st = res.get("status", "?")
            print(f"  [{done}/{total}] {st:16s} {res.get('model_id', '')}", flush=True)

    return _cb


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--track", choices=["ssa", "nf"], required=True, help="Stochastic track.")
    ap.add_argument("--jobs", default=str(JOBS), help="_core manifest (default jobs.json)")
    ap.add_argument("--out", default="", help="report path (default runs/report_<track>.json)")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent job subprocesses.")
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Per-job wall cap (s); defaults to {DEFAULT_STOCH_TIMEOUT}s.",
    )
    ap.add_argument(
        "--n-rep",
        type=int,
        default=DEFAULT_N_REP,
        help=f"Replicates per engine (default {DEFAULT_N_REP}; the corpus' modeler n_rep).",
    )
    ap.add_argument(
        "--seed-base", type=int, default=DEFAULT_SEED_BASE, help="First ensemble seed."
    )
    ap.add_argument(
        "--rep-timeout",
        type=float,
        default=None,
        help="Per-replicate wall cap (s) bounding each bngsim trajectory (a runtime "
        "sign-indefinite SSA model can fire unboundedly). Default: sub_timeout/(2·n_rep).",
    )
    ap.add_argument(
        "--nf-bscb",
        choices=["on", "off"],
        default="on",
        help="NF only: bngsim block_same_complex_binding (default on, bngsim's default and "
        "BNG2.pl's network semantics; the legacy NFsim 2 then gets no flag, since it blocks "
        "the same way by default). 'off' is for timing only, not a parity check: bngsim "
        "then lets a bimolecular rule bind within one complex but still refuses a firing "
        "of A.B -> A + B that leaves A and B in one complex, while the legacy NFsim gets "
        "-no-bscb, which turns off both of its checks. NFsim 2 has no call that matches "
        "bngsim's off mode, so on a model where such a rule can break a bond inside a "
        "ring (overlap_rules2, for one) the two engines run different dynamics.",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max jobs after filtering (0=all).")
    ap.add_argument("--models", default="", help="Comma-separated model_id filter.")
    ap.add_argument("--include", default="", help="Substring filter on the model path.")
    ap.add_argument("--exclude", default="", help="Substring filter — drop matching model paths.")
    ap.add_argument(
        "--tier", default="", help="Comma-separated tier filter (original/slow/glacial)."
    )
    ap.add_argument(
        "--write-reference-archive",
        default="",
        metavar="DIR",
        help="Also record the legacy side of each job to DIR (one .npz per job, issue "
        "#805), for a later --reference-archive run.",
    )
    ap.add_argument(
        "--reference-archive",
        default="",
        metavar="DIR",
        help="Replay the legacy side from DIR; needs neither BNG2.pl nor the legacy "
        "binary. A job whose entry no longer matches it (archive_stale), or that needs "
        "an ensemble the recorded run never ran (archive_unreplayable), is not compared.",
    )
    args = ap.parse_args()
    if args.reference_archive and args.write_reference_archive:
        ap.error("--reference-archive replays an archive; --write-reference-archive records one")

    track = args.track
    bng2_pl, legacy_bin = (None, None) if args.reference_archive else _resolve_bng_tools(track)
    # The BioNetGen an archive entry names: the one that runs, or on a replay the
    # nightly's pin, so an entry another BioNetGen recorded is stale.
    archive_bng_version = bc.archive_reference_version(
        bng2_pl, replay=bool(args.reference_archive)
    )
    legacy_label = TRACKS[track]["legacy_label"]

    jobs_path = Path(args.jobs).resolve()
    if not jobs_path.exists():
        sys.exit(f"missing {jobs_path}")
    models_root = (jobs_path.parent / "models").resolve()
    _meta, alljobs = read_manifest(jobs_path)
    jobs = _filter_jobs(alljobs, args, track)
    if not jobs:
        sys.exit(f"no {track} jobs after filtering.")

    missing = [j.model_id for j in jobs if not (models_root / j.model).exists()]
    if missing:
        sys.exit(
            f"{len(missing)} job(s) have no vendored BNGL (e.g. {missing[:3]}). "
            "Run `python vendor_corpus.py` to materialize the model tree."
        )

    default_cap = args.timeout if args.timeout is not None else DEFAULT_STOCH_TIMEOUT
    default_timeout_source = "cli" if args.timeout is not None else "default"
    nf_bscb = args.nf_bscb == "on"

    n_timeout_ov = 0
    override_records, override_counts = _override_summary(jobs)
    specs = []
    for j in jobs:
        timeout_ov = None if args.timeout is not None else _job_timeout_override(j)
        if timeout_ov:
            cap = timeout_ov["timeout"]
            timeout_source = "job_override"
            timeout_reason = timeout_ov["reason"]
            n_timeout_ov += 1
        else:
            cap = default_cap
            timeout_source = default_timeout_source
            timeout_reason = None
        sub_timeout = max(15.0, cap - 30.0)
        rep_timeout = (
            args.rep_timeout
            if args.rep_timeout is not None
            else sub_timeout / (2 * max(args.n_rep, 1))
        )
        settings = {
            "timeout_sec": float(cap),
            "subprocess_timeout_sec": float(sub_timeout),
            "rep_timeout_sec": float(rep_timeout),
            "timeout_source": timeout_source,
            "timeout_reason": timeout_reason,
            "rep_timeout_source": "cli" if args.rep_timeout is not None else "derived",
            "n_rep": int(args.n_rep),
            "seed_base": int(args.seed_base),
            "nf_block_same_complex_binding": nf_bscb if track == "nf" else None,
            "non_default": (
                timeout_source != "default"
                or args.rep_timeout is not None
                or args.n_rep != DEFAULT_N_REP
                or args.seed_base != DEFAULT_SEED_BASE
                or (track == "nf" and args.nf_bscb != "on")
            ),
        }
        specs.append(
            {
                "key": f"{j.model_id}:{track}",
                "model_id": j.model_id,
                "method": j.method,
                "track": track,
                "metric": j.oracle.metric,
                "tol": j.oracle.tol,
                "bngl": str(models_root / j.model),
                "n_rep": int(args.n_rep),
                "seed_base": int(args.seed_base),
                "rep_timeout": float(rep_timeout),
                "nf_bscb": nf_bscb,
                "cap": float(cap),
                "sub_timeout": float(sub_timeout),
                "settings": settings,
                "bng2_pl": bng2_pl,
                "legacy_bin": legacy_bin,
                "legacy_label": legacy_label,
                "inject": bc.injected_action_block(j.overrides),
                "reference_archive": args.reference_archive or None,
                "write_reference_archive": args.write_reference_archive or None,
                "archive_bng_version": archive_bng_version,
            }
        )

    ver = versions.stamp("bng")
    print("=" * 72)
    print(f"  bngsim vs {legacy_label} — BNGL {track.upper()} parity + timing (bng_parity)")
    print("=" * 72)
    print(f"  jobs: {len(specs)}   workers: {args.workers}   track: {track}")
    bng_label = (
        f"from archive {args.reference_archive}"
        if args.reference_archive
        else f"{ver.get('bng')}   {legacy_label}: {legacy_bin}"
    )
    print(f"  bngsim {ver['bngsim']}   BNG {bng_label}")
    print(
        f"  ensemble: n_rep={args.n_rep} seed_base={args.seed_base}   "
        f"oracle: _core.differ.ensemble_verdict (K={differ.ensemble_k_for(args.n_rep):.2f} "
        f"= 3.0·√(N/10), frac>={differ.ENSEMBLE_PASS_FRAC})"
    )
    if track == "nf":
        print(f"  NF block_same_complex_binding (bngsim): {'on' if nf_bscb else 'off'}")
    print()

    t0 = time.perf_counter()
    raw = bc.schedule(
        specs,
        _worker,
        workers=args.workers,
        timeout_of=lambda s: s["cap"],
        on_done=_make_progress(),
    )
    elapsed = time.perf_counter() - t0

    now = _dt.datetime.now().isoformat(timespec="seconds")
    results = []
    for r in raw:
        outcome = _OUTCOME.get(r.get("status"), Outcome.EXCEPTION)
        comment = r.get("comment", "")
        if r.get("status") == "timeout":
            comment = f"Exceeded the {r.get('cap')}s wall limit; stopped."
        elif r.get("status") == "dead":
            comment = "Worker process crashed before completion."
        wall = r.get("wall_sec") or 0.0
        timing = r.get("timing")
        if not timing and r.get("settings"):
            timing = {"settings": r.get("settings")}
        results.append(
            JobResult(
                model_id=r["model_id"],
                method=r.get("method", "stochastic"),
                reference_engine="bng",
                outcome=str(outcome),
                metric=r.get("metric"),
                value=r.get("value"),
                tol=r.get("tol"),
                exception=r.get("exception", ""),
                wall_sec=round(wall, 3) if wall else None,
                timestamp=now,
                # A replayed row's reference is the archived engine, not a local
                # one: on a replay every row reports the archived version, None
                # where the entry recorded none or the row has no entry.
                versions={**ver, "bng": r.get("reference_version")}
                if args.reference_archive
                else ver,
                comment=comment,
                reference_refusal=r.get("reference_refusal"),
                subclass=r.get("subclass"),
                timing=timing,
            )
        )

    results.sort(key=lambda x: x.model_id)
    counts = tally(r.outcome for r in results)
    default_out = HERE / "runs" / f"report_{track}.json"
    out_path = Path(args.out).resolve() if args.out else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reference_archive:
        # The report's header names the BioNetGen the archive entries recorded
        # (issue #805), every distinct one where they differ.
        recorded = sorted({v for r in raw if (v := r.get("reference_version"))})
        ver["bng"] = " / ".join(recorded) or None
    meta = {
        "suite": "bng_parity",
        "reference_engine": "bng",
        "reference_label": legacy_label,
        "regime": TRACKS[track]["regime"],
        "git_rev": git_rev(str(HERE)),
        "bngpath": os.environ.get("BNGPATH"),
        "legacy_bin": legacy_bin,
        "versions": ver,
        "tally": counts,
        "n_jobs": len(results),
        "elapsed_sec": round(elapsed, 2),
        "hardware": bc.hardware_info(),
        "concurrency": {"workers": args.workers, "mode": "process-parallel"},
        "config": {
            "track": track,
            "bngsim_method": "ssa" if track == "ssa" else "nf",
            "n_rep": args.n_rep,
            "seed_base": args.seed_base,
            "rep_timeout_sec": None if args.rep_timeout is None else round(args.rep_timeout, 3),
            "rep_timeout_source": "derived per job" if args.rep_timeout is None else "cli",
            "nf_block_same_complex_binding": nf_bscb if track == "nf" else None,
            "timeout_overridden_jobs": n_timeout_ov,
            "reference_source": (
                f"archive:{args.reference_archive}" if args.reference_archive else "bng (live)"
            ),
        },
        "runtime": {
            "default_timeout_sec": DEFAULT_STOCH_TIMEOUT,
            "global_timeout_sec": default_cap,
            "global_timeout_source": default_timeout_source,
            "subprocess_timeout_rule": "max(15, timeout_sec - 30)",
            "rep_timeout_rule": "cli --rep-timeout, else subprocess_timeout_sec / (2 * n_rep)",
            "timeout_overridden_jobs": n_timeout_ov,
        },
        "overrides": {
            "counts_by_field": override_counts,
            "jobs": override_records,
            "note": (
                "Overrides are read from Job.overrides, baked by build_jobs.py from "
                "overrides.py. A timeout override applies only when no global --timeout "
                "is supplied, and only above the default cap. An action_inject override "
                "replaces the model's actions. t_end_cap and n_scan_pts are not applied "
                "here (parity_sweep.py applies them): this runner runs each model's own "
                "horizon. Resolved settings are echoed in timing.settings so regenerated "
                "matrices retain provenance."
            ),
        },
        "ensemble": {
            "k_sigma": round(differ.ensemble_k_for(args.n_rep), 4),
            "k_sigma_base": differ.ENSEMBLE_K,
            "k_sigma_scaling": "3.0·√(N/10) — effect-size-preserving (GH #190)",
            "pass_frac": differ.ENSEMBLE_PASS_FRAC,
            "metric": "ensemble_frac_pass",
        },
        "oracle_basis": (
            "Cross-engine STOCHASTIC tolerance via the shared _core ensemble oracle "
            "— the same protocol the bng_parity correctness suite uses. BNG2.pl "
            f"produces the shared artifact ONCE per model ({'reaction-network .net' if track == 'ssa' else 'BNG-XML'}); "
            f"BNGsim runs it in-process ({'method=ssa' if track == 'ssa' else 'NfsimSession'}) and the legacy "
            f"{legacy_label} runs the SAME artifact as a subprocess, each an "
            f"N={args.n_rep}-replicate ensemble on an identical seed schedule "
            f"(seed_base={args.seed_base}). The two ensembles are reduced to per-cell "
            "(mean, sem) over the observables (.gdat, aligned BY NAME — the uniform "
            "axis: NF has no species) and compared with ensemble_verdict: a per-cell "
            f"K={differ.ensemble_k_for(args.n_rep):.2f}-sigma (= 3.0·√(N/10), effect-size-"
            "preserving so a larger N sharpens precision without flagging tinier diffs) test "
            "on the difference of means with a "
            "relative-agreement escape hatch and a near-zero skip; PASS iff "
            f">= {differ.ENSEMBLE_PASS_FRAC} of cells pass. metric=ensemble_frac_pass. "
            "Failure is attributed per-engine: bngsim raised + legacy ran -> EXCEPTION "
            "(actionable bngsim bug); bngsim ran + legacy raised -> REFERENCE_FAILED "
            "(non-scoring); a clean validate_for_ssa refusal -> UNSUPPORTED; "
            "build (netgen/writeXML) failed or both raised -> BAD_TEST; no resolvable "
            "horizon -> SKIP; wall-cap overrun -> TIMEOUT. "
            + (
                "NF: bngsim runs at block_same_complex_binding="
                + (
                    "True (its default, BNG2.pl's network semantics), and the legacy "
                    "NFsim 2 blocks same-complex binding the same way by default "
                    "(#1549, #2173). The legacy run reads the XML with fractional seed "
                    "counts rounded half-up, as bngsim's engines read it (GH #51). Models "
                    "where legacy NFsim is still the outlier against an independent oracle "
                    "are tagged KNOWN REF (NF_KNOWN_REF)."
                    if nf_bscb
                    else "False, and the legacy NFsim runs with -no-bscb, which also drops the "
                    "product check bngsim keeps: off mode is for timing only, not a parity "
                    "check (legacy_nf_flags)."
                )
                if track == "nf"
                else ""
            )
        ),
    }
    write_report(out_path, results, meta=meta)

    print()
    print("=" * 72)
    print(
        "  "
        + "  ".join(f"{k}: {v}" for k, v in counts.items() if v)
        + f"   elapsed {elapsed:.1f}s"
    )
    if n_timeout_ov:
        print(f"  overrides: {n_timeout_ov} timeout-overridden")
    print(f"  report: {out_path}")
    print("=" * 72)
    from _core.taxonomy import FAILING

    n_fail = sum(counts.get(o.value, 0) for o in FAILING)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
