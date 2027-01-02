# RuleMonkey Vendoring

## Goal

BNGsim vendors RuleMonkey from `richardposner/RuleMonkey` `main` with no
BNGsim carry queue. `bngsim/scripts/vendor_rulemonkey.py` is the only
supported path that writes `bngsim/third_party/rulemonkey`.

This doc is BNGsim-specific. The tree under `bngsim/third_party/rulemonkey`
is generated source. If a change needs to survive the next vendor refresh,
land it upstream in RuleMonkey first and then re-run `vendor_rulemonkey.py`.

## Current Baseline

- `bngsim/third_party/rulemonkey/VENDOR.json` currently records authoritative
  branch `main`, resolved source ref `v3.17.0`, and commit
  `3404ea36f74c6be2eca3e806a88396158d771627`: the RuleMonkey 3.17.0 release
  tag, vendored with `--ref v3.17.0`. Its ExprTk sync pin is bngsim `af65a60`,
  and it matched this tree.
- **Refreshing this pin can be a two-repo, ordered job.** The `EXPRTK_SYNC_FILES`
  guard compares RuleMonkey's standalone `third_party/bngsim_expr` copy against
  this tree's `expression.cpp` and friends, and it fails closed. So when
  bngsim's expression layer has moved, run RuleMonkey's *own*
  `scripts/vendor_exprtk.py --bngsim-repo <bngsim>` in the candidate checkout,
  land that upstream, and only then vendor here. No RuleMonkey release tag is
  needed in between: the pin `1d14160` was itself such a refresh commit rather
  than a `chore(release):` one. It is only required when bngsim's expression
  layer has actually moved since RuleMonkey's copy was last synced — check the
  `ExprTk sync pin` line that `--summary` prints. The 3.10.0 → 3.10.1 and
  3.10.1 → 3.11.0 refreshes needed no such step, because the pin already
  matched this tree. 3.11.0 → 3.12.0 did: this tree's `expression.hpp` and
  `expression.cpp` had moved past 3.11.0's pin (`6ce2276`), so
  richardposner/RuleMonkey#120 re-synced RuleMonkey's copy to bngsim
  `4361958` before the release was cut. 3.12.0 → 3.13.0 did too, after the
  release: 3.13.0 still carried `4361958`, so richardposner/RuleMonkey#144
  re-synced the copy to bngsim `e527f6c`, and this tree vendors that merge
  rather than the `v3.13.0` tag. It also grew the copy from four files to
  eight, because `expression.cpp` had come to include four more bngsim
  headers (below). 3.13.0 → 3.14.0 needed no such step: the pin `b0f0c4e`
  matched this tree. 3.14.0 → 3.14.1 did, after the release:
  richardposner/RuleMonkey#188 re-synced the copy to bngsim `c420b55`, and
  this tree vendored that merge (`6f50c5d`). 3.14.1 → 3.14.2 did, before the
  release: GH #2339 refreshed ExprTk and turned off its loops, `switch` and
  `return`, and richardposner/RuleMonkey#197 re-synced the copy to `a4f20e2`,
  so the `v3.14.2` tag itself matched. 3.14.2 → 3.14.3 did too, twice, before
  the release: GH #2356 and GH #2364 each moved `expression.cpp`, and
  richardposner/RuleMonkey#200 and richardposner/RuleMonkey#201 re-synced the
  copy to `9c7c0d0` and then `3ba0551`, so the `v3.14.3` tag itself matched.
  3.14.3 → 3.15.0 did, before the release: GH #2449 moved `expression.cpp`,
  and richardposner/RuleMonkey#254 re-synced the copy to `006ce23`, so the
  `v3.15.0` tag itself matched. 3.15.0 → 3.15.1 and 3.15.1 → 3.16.0 needed no
  such step. 3.16.0 → 3.17.0 did, before the release: GH #2554 had ExprTk
  compute arithmetic as written, through a new header, `exprtk_as_written.hpp`,
  and richardposner/RuleMonkey#280 re-synced the copy to `af65a60` and added the
  header to it, so the `v3.17.0` tag itself matched.
- Vendoring metadata records canonical upstream remote
  `https://github.com/richardposner/RuleMonkey.git`.
- The preferred disposable checkout is `/tmp/rulemonkey-vendor-candidate`.
- If this doc and `VENDOR.json` disagree, trust `VENDOR.json`.

## Source Of Truth

- Authoritative repo: `https://github.com/richardposner/RuleMonkey.git`
- Authoritative branch: `main`
- `bngsim/scripts/vendor_rulemonkey.py`: only supported exporter into
  `bngsim/third_party/rulemonkey`
- `bngsim/third_party/rulemonkey/VENDOR.json`: authoritative record of the
  vendored commit, canonical upstream, and ExprTk sync metadata
- Local checkout paths are transport only. A local cache or clone is never
  authoritative by itself.

## Safe Workspace Policy

- Prefer `/tmp/rulemonkey-vendor-candidate` for vendoring work.
- Prefer cloning directly from GitHub.
- If you bootstrap the candidate from a local cache checkout, treat that cache
  as transport only.
- Immediately reset the candidate checkout's `origin` remote to
  `https://github.com/richardposner/RuleMonkey.git`, then `fetch --prune`,
  before running `vendor_rulemonkey.py`.
- Do not vendor from a dirty RuleMonkey checkout.
- Do not treat a found build tree as proof. Validate through the repo-supported
  flows below.

## Rebuild The Candidate Checkout

Fresh clone from canonical upstream:

```sh
git clone --branch main --single-branch https://github.com/richardposner/RuleMonkey.git /tmp/rulemonkey-vendor-candidate
git -C /tmp/rulemonkey-vendor-candidate remote -v
git -C /tmp/rulemonkey-vendor-candidate status --short --branch
git -C /tmp/rulemonkey-vendor-candidate rev-parse HEAD
```

Optional bootstrap from a local cache checkout:

```sh
git clone /path/to/RuleMonkey-cache /tmp/rulemonkey-vendor-candidate
git -C /tmp/rulemonkey-vendor-candidate remote set-url origin https://github.com/richardposner/RuleMonkey.git
git -C /tmp/rulemonkey-vendor-candidate fetch origin --prune
git -C /tmp/rulemonkey-vendor-candidate checkout -B main origin/main
git -C /tmp/rulemonkey-vendor-candidate status --short --branch
```

Refresh an existing candidate checkout safely:

```sh
git -C /tmp/rulemonkey-vendor-candidate fetch origin --prune
git -C /tmp/rulemonkey-vendor-candidate checkout main
git -C /tmp/rulemonkey-vendor-candidate pull --ff-only origin main
git -C /tmp/rulemonkey-vendor-candidate status --short --branch
```

## Standard Refresh Workflow

### 1. Preview Before Writing

From the PyBNF repo root. In a standalone checkout, run from inside it and drop
the `bngsim/` prefix: from the directory above a checkout with another name,
`bngsim/scripts/...` is some other checkout's script, and it would act on that
checkout (GH #864).

```sh
python3 bngsim/scripts/vendor_rulemonkey.py \
  --rulemonkey-repo /tmp/rulemonkey-vendor-candidate \
  --ref main \
  --summary

python3 bngsim/scripts/vendor_rulemonkey.py \
  --rulemonkey-repo /tmp/rulemonkey-vendor-candidate \
  --ref main \
  --check
```

The summary output verifies:

- canonical remote / candidate HEAD
- resolved source ref and commit
- current vendored baseline from `VENDOR.json`
- tree delta versus `bngsim/third_party/rulemonkey`
- git-range impact on the vendored surface
- RuleMonkey's standalone `third_party/bngsim_expr` pin still matches this
  BNGsim tree

If the summary unexpectedly shows `third_party/` export, missing
`bngsim::expression` handoff logic, or ExprTk drift, stop and fix upstream /
guardrails before writing.

### 2. Refresh `bngsim/third_party/rulemonkey`

```sh
python3 bngsim/scripts/vendor_rulemonkey.py \
  --rulemonkey-repo /tmp/rulemonkey-vendor-candidate \
  --ref main
```

This updates:

- `bngsim/third_party/rulemonkey`
- `bngsim/third_party/rulemonkey/VENDOR.json`

### 3. Validate Inside BNGsim

Use the repo-supported flows:

```sh
uv run --directory bngsim python -m pytest python/tests/test_rulemonkey.py
uv run --directory bngsim python -m pytest python/tests/test_timeout.py -k rulemonkey
uv run python bngsim/scripts/local_ci.py wheel --python 3.12
```

Editable-build reminder:

- `uv run --directory bngsim python -m pytest ...` uses the editable
  environment.
- If Python results disagree with the current C++ source tree, rebuild or
  re-install before trusting the failure.
- `vendor_rulemonkey.py` writes every file with the current time. It used to
  keep the time `git archive` gives it, the commit's, so a refresh to a commit
  older than the last build left the old sources compiled, with no warning
  from the build or bngsim's stale-core guard.
- Prefer the wheel smoke above as the packaging truth because it exercises the
  packaged `RuleMonkeySession` flow.

Refusals that wait on an upstream fix. bngsim refuses, by name, rules the
vendored RuleMonkey runs wrong, in `python/bngsim/_network_free_checks.py`. Give
each one a test that fails once RuleMonkey runs the rule right, which is when to
drop the refusal, and list it here. None waits now: the one for `F().G()` (a
rule of two reactants, one of them a pattern the rule does not change whose
molecules no bond of the pattern joins, GH #2290) went with 3.15.0, which runs
all seven rules of `rm_dot_context_reactant.bngl` as the network does.

## Duplication Guardrails

- `third_party/` is intentionally excluded from the vendored export.
  `vendor_rulemonkey.py` fails if the export surface ever includes it.
- `vendor_rulemonkey.py` verifies upstream RuleMonkey CMake still contains the
  `if(TARGET bngsim::expression)` host-target handoff before writing.
- `vendor_rulemonkey.py` strips RuleMonkey's unconditional
  `third_party/bngsim_expr` include from the main `rulemonkey` target when
  exporting into BNGsim, because BNGsim does not vendor RuleMonkey's
  `third_party/` tree.
- `vendor_rulemonkey.py` checks that RuleMonkey's standalone
  `third_party/bngsim_expr` / `third_party/exprtk` copies, as the commit being
  vendored has them (not as the candidate checkout has them), still match
  BNGsim's current `expression.cpp` and every bngsim file it reaches by
  `#include`:
  `exprtk.hpp`, `expression.hpp`, `expr_compat.hpp`, `exprtk_as_written.hpp`,
  `dual.hpp`, `c_locale_numbers.hpp`, `exprtk_dual_pre.hpp` and
  `exprtk_dual.hpp` (the `EXPRTK_SYNC_FILES` set). A file left out would pass the guard while
  RuleMonkey's copy of it kept old text: `expr_compat.hpp` was added after
  GH #49, the last four after GH #1330 and GH #1235, and
  `exprtk_as_written.hpp` with GH #2554. RuleMonkey's own `FILES` table has all
  nine since 3.17.0.
  `python/tests/test_rulemonkey_exprtk_sync_closure.py` walks the includes and
  fails when the set is not exactly what they reach, so a new include in
  `expression.cpp` names the file to add here and to the `FILES` table of
  RuleMonkey's `scripts/vendor_exprtk.py`.
- `bngsim/CMakeLists.txt` must declare `bngsim::expression` before
  `add_subdirectory(third_party/rulemonkey)` and fails configure if vendored
  RuleMonkey stops linking that host target.

## Vendoring Commands

Refresh from the candidate checkout:

```sh
python3 bngsim/scripts/vendor_rulemonkey.py \
  --rulemonkey-repo /tmp/rulemonkey-vendor-candidate \
  --ref main
```

Verify the vendored files without writing:

```sh
python3 bngsim/scripts/vendor_rulemonkey.py \
  --rulemonkey-repo /tmp/rulemonkey-vendor-candidate \
  --ref main \
  --check
```

Preview the impact without writing:

```sh
python3 bngsim/scripts/vendor_rulemonkey.py \
  --rulemonkey-repo /tmp/rulemonkey-vendor-candidate \
  --ref main \
  --summary
```

The no-argument form assumes `/tmp/rulemonkey-vendor-candidate` at upstream
`main`:

```sh
python3 bngsim/scripts/vendor_rulemonkey.py
```

If you need to bypass automatic ref resolution, an explicit fully-qualified
ref also works:

```sh
python3 bngsim/scripts/vendor_rulemonkey.py --ref refs/remotes/origin/main
```

## Pruning Rules

The vendored import includes:

- `CMakeLists.txt`
- `LICENSE`
- `README.md`
- `CHANGELOG.md`
- `cmake/`
- `cpp/`
- `docs/`
- `include/`

The vendored import excludes:

- `cpp/cli`
- `third_party/` — deliberately, do not add it. RuleMonkey's standalone
  `third_party/exprtk/` and `third_party/bngsim_expr/` copies are for
  standalone RuleMonkey builds only. Vendoring them into BNGsim would
  recompile `bngsim::ExprTkEvaluator` and reopen duplicate-symbol / ODR risk.
  Inside a BNGsim build, RuleMonkey must reuse the host
  `bngsim::expression` target instead.

These rules are encoded in `bngsim/scripts/vendor_rulemonkey.py` and should be
changed there first if the vendor surface changes.
