# `_core` — shared parity contracts

Machinery only; **no models**. Every suite and every downstream consumer that
regenerates our golden references imports from here so reports stay comparable.

## The contracts

| module | what it pins |
|---|---|
| `taxonomy.py` | the one outcome set: `PASS / DIFF / EXCEPTION / TIMEOUT / UNSUPPORTED / SKIP` (`Outcome`), plus `CLEAN`/`FAILING` sets and `tally()`. |
| `schema.py` | the **spec** (`Job`, `Oracle`, `Override`) and **results** (`JobResult`) and **golden** (`Golden`) records, with compact JSON I/O (`write_manifest`/`read_manifest`, `write_report`/`read_report`, `write_golden`/`read_golden`). |
| `oracles.py` | cross-engine comparison **metrics** (single scalars): `max_rel_err` (ODE), `mean_zscore` (SSA/NF), `ensemble_stats`, and `ensemble_stats_finite` (the same over each cell's finite replicates, with the count of those that are NaN, `+inf` and `-inf`). Registry: `oracles.METRICS`. |
| `differ.py` | the cross-engine **pass/fail protocol** the suites gate on (lifted from bng_parity's tuned `parity_diff.py`): `deterministic_verdict` (combined abs+rel per-cell tol + fail-fraction budget + hard ceilings) and `ensemble_verdict` (K-sigma frac-pass; given `ensemble_stats_finite`'s counts, a cell some of whose replicates are not finite is decided by `nonfinite_share_z`, the two-proportion z between the ensembles' shares of such replicates, against `ENSEMBLE_SHARE_K`, which does not grow with the replicate count; then by the finite replicates' means, where each side has at least `ENSEMBLE_K_BASE_N` of them). Use this for the verdict; `oracles` for a headline scalar. |
| `fingerprint.py` | golden tooling: `checksum` (byte-identity within a pinned cell), `fingerprint` (cross-platform numeric fallback), `fingerprint_distance` (the mixed `rtol·|y| + atol` comparison the golden gate runs, issue #582), `fingerprint_max_rel` (purely relative). |
| `versions.py` | best-effort version probes (`bngsim`, `roadrunner`, `amici`, `libsbml`, legacy `bng`) and `stamp(reference_engine)` for report provenance. |

## Three-file separation (settled principle)

- **manifest** = the spec. Committed, stable, one job per line. Unit of work is
  `model × method × reference_engine`. Carries `params` (suite-specific run
  config) and `overrides` (each with a mandatory `reason`).
- **report** = one run's results. Regenerated every run, never hand-edited.
  Stamps observed engine versions per job.
- **golden** = per-job `checksum` + numeric `fingerprint`; full trajectories
  only for a representative subset. What consumers regenerate through their own
  bridge (so they need only a pinned bngsim, no RR/BNG/AMICI install).

## Two comparison modes

- **Cross-engine, here**: always a numeric `tol` (engines never go byte-identical).
- **Consumer regeneration**: byte-identical `checksum` within a pinned
  `(version, platform, seed)` cell; `fingerprint_distance` is the cross-platform
  fallback when checksums legitimately differ (BLAS/rounding). It is mixed,
  `|x - y| <= rtol·|y| + atol`, because `fingerprint_max_rel` alone reads
  noise on a species resting near zero as large relative drift.

Both are asked about a run that already disagrees, so a **blow-up** gets the
same treatment `differ.deterministic_verdict` gives a non-finite disagreement
(issue #2304) — never forgiven (issue #572). The three modes hash to three different `checksum`s (`+inf`,
`-inf` and `NaN` are three different outcomes, not one), and a stat that is
non-finite on exactly one side, or a *different* non-finite on each side,
scores `inf` from `fingerprint_distance` and `fingerprint_max_rel` — above
any tolerance a caller could pick. Only the same blow-up on both sides is agreement. That holds for the
stats a fingerprint keeps: min/max/mean skip non-finite cells and `last` is
one row, so a NaN mid-trajectory reaches none of them, and only a full
trajectory (the golden gate reads the committed one) shows it.
