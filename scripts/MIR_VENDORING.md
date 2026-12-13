# MIR Vendoring

## Goal

BNGsim vendors a pruned copy of [MIR](https://github.com/vnmakarov/mir) (Vladimir
Makarov's lightweight JIT) as source under `bngsim/third_party/mir`. MIR ships
**c2mir**, a C11 frontend, so the *same C source `bngsim._codegen` already emits*
for the ODE RHS can be JIT-compiled in-process in ~1–2 ms instead of shelling out
to `cc -O3` + `dlopen` (~80 ms–seconds). It is a single ~1 MB C library — no LLVM,
no Rust toolchain — targeting x86-64 and aarch64 (Apple Silicon), so it adds no new
build dependency to the wheel pipeline (GH #78).

`bngsim/scripts/vendor_mir.py` is the supported path that prunes the tree and
re-anchors `bngsim/third_party/mir/VENDOR.json`. If this doc and `VENDOR.json`
disagree, trust `VENDOR.json`.

## Status And Scope

- The MIR backend is a **prototype**, gated behind the `BNGSIM_ENABLE_MIR` CMake
  option (**default OFF**). When MIR is off, the `cc`-subprocess + `dlopen`
  codegen backend and the ExprTk fallback are unchanged — nothing in a default
  build links or reads the MIR tree.
- MIR is scoped to **compiler-less distribution** (GH #142/#146): wherever a host
  C compiler exists, the `cc` codegen path wins end-to-end, so MIR stays opt-in
  and is not a default. The pin is immutable and refreshed deliberately, not
  routinely.

## Current Baseline

- `bngsim/third_party/mir/VENDOR.json` records the pinned upstream commit
  `b1360f38e4e041b3f79a34e4ddee965214b5eace`, canonical remote
  `https://github.com/vnmakarov/mir.git`, branch `master`, the MIT license, the
  three built translation units, the prune set, the per-file SHA256 anchors, and
  the wrapper guardrails.
- The pin moved from `439a90a2` to `dc2c763f` on 2026-11-30 (issue #1490), ahead
  of MIR going into the published wheels (issue #1852). Upstream's 45 commits in
  between include aarch64 and x86-64 code-generation fixes. Each of the five
  carries re-applied as its own diff against `439a90a2`, with no conflict and no
  fuzz (at offsets of 3 to 71 lines).
- The pin moved from `dc2c763f` to `b1360f38` on 2026-12-03. Upstream's 14
  commits in between touch four vendored files. Three are fixes BNGsim carried,
  so those carries went (see "Past carries"): the x86-64 loop-padding NOPs
  (vnmakarov/mir#497), every c2mir allocation through the context's allocator
  (vnmakarov/mir#501) and the aarch64 link register in leaf functions
  (vnmakarov/mir#499). The fourth is two fixes to MIR_gen's -O2 passes: GVN's
  `mem_av_trans_func` now checks every store of a block, not only those still
  available at its end, so a load is no longer reused past a store that may
  alias it (vnmakarov/mir#491), and `transform_addrs` keeps an `addr` whose
  pseudo a narrower store reaches (vnmakarov/mir#492). Neither reaches the C
  BNGsim generates, which has no `char`, `short` or `union` and no store
  narrower than its variable: on macOS arm64 the machine code of 12,321
  generated functions (ODE right-hand sides, Jacobians and sensitivity
  right-hand sides of the in-repo corpus, at the automatic level and at
  level 2) is the same on both pins, while upstream's two regression sources
  give a wrong answer on the old pin and the right one on the new. `mir.c` did
  not change, so its carry re-applied verbatim, and the far-branch carry
  re-applied with no conflict.
- `bngsim/third_party/mir/README.md.bngsim` is the BNGsim-specific note that lives
  alongside the tree (why it's here, what is built, the header-free-source rule).
  MIR's own upstream `README.md` is preserved next to it.
- The preferred disposable checkout is `/tmp/mir-vendor-candidate`.

## Source Of Truth

- Authoritative repository: `https://github.com/vnmakarov/mir.git`
- Authoritative branch: `master`
- Pinned commit: `b1360f38e4e041b3f79a34e4ddee965214b5eace`
- `bngsim/scripts/vendor_mir.py`: only supported exporter into
  `bngsim/third_party/mir`
- `bngsim/third_party/mir/VENDOR.json`: authoritative record of the vendored
  commit, prune set, per-file checksums, and guardrails
- `bngsim/include/bngsim/mir_jit.hpp`: the `MirJit` shim that consumes MIR
- `bngsim/CMakeLists.txt`: the `BNGSIM_ENABLE_MIR` build wiring
- Local checkout paths are transport only. A local cache or clone is never
  authoritative by itself.

BNGsim pins an immutable upstream commit rather than a moving `master` because MIR
is effectively single-maintainer; vendoring must be restartable, reviewable, and
machine-independent.

## Safe Workspace Policy

- Prefer `/tmp/mir-vendor-candidate` for vendoring work.
- Prefer cloning directly from `https://github.com/vnmakarov/mir.git`.
- If you bootstrap the candidate from a local cache checkout, treat that cache as
  transport only and reset `origin` to the canonical remote before relying on it.
- Do not vendor from a dirty MIR checkout — `vendor_mir.py` refuses a checkout
  with local changes.
- Do not treat a found build tree as proof. Validate through the repo-supported
  build/test flows below.

## Rebuild The Candidate Checkout

Fresh clone, then check out the pinned commit from `VENDOR.json`:

```sh
git clone https://github.com/vnmakarov/mir.git /tmp/mir-vendor-candidate
git -C /tmp/mir-vendor-candidate checkout b1360f38e4e041b3f79a34e4ddee965214b5eace
git -C /tmp/mir-vendor-candidate remote -v
git -C /tmp/mir-vendor-candidate rev-parse HEAD
```

To move the pin to a newer commit, check out (or fetch) the new ref deliberately
and pass it to `--ref` below; record it in `VENDOR.json` only after the
validation passes.

## Standard Refresh Workflow

### 1. Preview Before Writing

From the PyBNF repo root. In a standalone checkout, run from inside it and drop
the `bngsim/` prefix: from the directory above a checkout with another name,
`bngsim/scripts/...` is some other checkout's script, and it would act on that
checkout (GH #864).

```sh
python3 bngsim/scripts/vendor_mir.py \
  --mir-repo /tmp/mir-vendor-candidate \
  --ref master \
  --summary
```

The summary verifies:

- canonical remote / candidate HEAD
- resolved source ref and commit
- the pinned baseline commit and whether this refresh moves the pin
- upstream file count, kept-after-prune count vs the current vendored tree
- which of the anchored files would change

`--check` is the offline tripwire — it needs no MIR checkout and verifies the
*checked-in* tree still matches `VENDOR.json` and the prune invariants:

```sh
python3 bngsim/scripts/vendor_mir.py --check
```

(`python/tests/test_mir_vendoring.py` runs the same checks inside the suite.)

### 2. Refresh `bngsim/third_party/mir`

```sh
python3 bngsim/scripts/vendor_mir.py \
  --mir-repo /tmp/mir-vendor-candidate \
  --ref master
```

This re-prunes the tree from the resolved commit and updates the *dynamic*
`VENDOR.json` fields (`source.branch_or_ref`, `source.commit`, `imported_at_utc`,
and the `files{}` checksums). The hand-authored `purpose` / `build` / `guardrails`
/ `pruning` / `notes` are preserved, as is `README.md.bngsim`.

### 3. Validate Inside BNGsim

MIR is off by default, so validation means building it on and exercising the JIT
codegen path. The backend is selected by `-DBNGSIM_ENABLE_MIR=ON`; pass it through
`CMAKE_ARGS`, which both the editable install and a packaged wheel honor:

```sh
CMAKE_ARGS="-DBNGSIM_ENABLE_MIR=ON" uv pip install --no-deps -e bngsim
```

The in-repo `scripts/rebuild_editable.py` is a convenience wrapper that reads the
`BNGSIM_ENABLE_MIR=1` env var and adds the same define:

```sh
BNGSIM_ENABLE_MIR=1 uv run --no-sync --directory bngsim python scripts/rebuild_editable.py
```

A successful configure prints `Building vendored MIR micro-JIT from:
third_party/mir/`. Without the define the C++ side compiles `mir_jit.hpp` to an
inert stub and the codegen dispatch never takes the JIT branch.

Then select the JIT backend at runtime with `BNGSIM_CODEGEN_JIT=mir` and run the
codegen-sensitive tests, plus the vendoring guardrail:

```sh
uv run --directory bngsim python -m pytest python/tests/test_mir_vendoring.py

BNGSIM_CODEGEN_JIT=mir uv run --directory bngsim python -m pytest \
  python/tests/test_codegen.py \
  python/tests/test_codegen_jacobian.py
```

The codegen tests must agree numerically with the default `cc` backend
(`BNGSIM_CODEGEN_JIT` unset). If editable Python results disagree with the current
C++/MIR source tree, rebuild before trusting the failure.

## Pruning Rules

The prune is a **denylist** encoded in `vendor_mir.py` (`is_vendored_path`) and
mirrored in `VENDOR.json` → `pruning`. Every upstream file is vendored except:

- whole subtrees: `.github`, `adt-tests`, `c-benchmarks`, `c-tests`, `llvm2mir`,
  `mir2c`, `mir-tests`, `mir-utils`
- standalone CLI/test drivers: `sieve.c`, `mir-bin-driver.c`, `mir-bin-run.c`,
  `mir-gen-stub.c`, `c2mir/c2mir-driver.c`
- build files (`CMakeLists.txt`, `GNUmakefile`), dotfiles (`.clang-format`,
  `.gitignore`), CI/shell scripts (`*.yml`, `*.yaml`, `*.sh`), images (`*.svg`),
  and docs (`*.md`) other than `README.md`

**All target backends are kept** (`mir-x86_64.*`, `mir-aarch64.*`, `mir-ppc64.*`,
`mir-riscv64.*`, `mir-s390x.*`, and the matching `mir-gen-<arch>.c` and
`c2mir/<arch>/`), so the same tree builds on every host arch without per-arch
pruning. The denylist is validated to reproduce the checked-in tree exactly: a
no-op re-vendor of the pinned commit changes no source file (only the dynamic
`VENDOR.json` fields) other than those with a local carry, which it reverts to
upstream's and then exits nonzero (see "Local Carries").

Change the prune in `vendor_mir.py` first if the vendor surface ever changes.

## Upgrade Guardrails

These behaviors are required by `mir_jit.hpp` and recorded under
`VENDOR.json` → `guardrails`; re-verify them on any pin bump:

- **Header-free JIT source.** c2mir's bundled preprocessor cannot parse the
  platform SDK `<math.h>` / `<stdlib.h>` (compiler-specific extensions; on macOS
  it reports *"Unsupported compiler detected"*). Because BNGsim *generates* the C
  it JITs, the JIT path strips system `#include`s and prepends `extern`
  declarations for the libc/libm symbols the RHS can call (`pow`, `exp`, `sqrt`,
  `log`, `fabs`, `fmax`, `fmin`, `memset`, …). MIR resolves those externals at
  link time via the import resolver (`dlsym(RTLD_DEFAULT, name)`).
- **Imports are limited to the prelude.** c2mir accepts a call to an undeclared
  function as an implicit `int name()` where `cc` refuses it, so a bare call the
  emitter has no C for reaches `MIR_link` as an import. MIR reports an unresolved
  import by `exit()`ing the process, and `dlsym` binds any name a loaded library
  happens to export (on macOS a private framework loaded into the Python process
  has an `equal`). `MirJit` refuses every import outside the prelude's table
  before linking; re-check on a pin bump that `MIR_link` still resolves imports
  only through the resolver.
- **Find the JIT'd function by iteration.** `MirJit` locates the function by
  scanning `module->items` for the matching `MIR_func_item` (the version-stable
  approach `c2mir-driver` uses). `MIR_get_global_item`, declared but not defined
  at `439a90a2`, is defined from `dc2c763f` on, but it matches an item of any kind by
  name (an import or an export too), so the scan stays.
- **Single-maintainer upstream.** MIR is effectively single-maintainer and pinned
  to an immutable commit. Refresh deliberately.
- **Local carries: three** (see "Current carries" below): one for issue
  #1215, `mir.c`'s accessor for the default code allocator, one for issue
  #1575, `mir-gen-aarch64.c`'s branches to labels out of reach, and one for
  issue #2319, `c2mir.c`'s reading of the clock. `VENDOR.json` →
  `local_carries` records each deliberate BNGsim edit, and both
  `vendor_mir.py --check` and `test_mir_vendoring.py` verify every recorded
  carry is *still applied* — see "Local Carries" below.
- **Code release on Windows (issue #2106).** MIR's default `mem_unmap` on
  Windows passes a mapping's length to `VirtualFree` with `MEM_RELEASE`, which
  fails for any length but 0 (vnmakarov/mir#496). `mir_release_code` in
  `mir_jit.hpp` therefore releases MIR's code itself on Windows, with a length
  of 0. On a refresh, check whether upstream has fixed #496, in which case
  `mir_release_code` can call the default again, and whether `default_mem_map`
  still makes one `VirtualAlloc` per mapping, which a length of 0 relies on.

## Local Carries

A carry is a deliberate BNGsim edit to upstream MIR source. Prefer landing a fix
upstream; carry one only when waiting is not an option.

A carry cannot be policed by the SHA256 anchors. A refresh rewrites the file from
upstream **and re-anchors its checksum**, so a dropped carry leaves a tree that
matches its own metadata perfectly. Each entry therefore names a `marker` — a
comment string the patch itself carries — and `--check` greps the file for it.
That is the one tripwire a re-vendor cannot satisfy by accident, and it is why
`do_write` exits nonzero (after writing) when a refresh loses a carry.

Each entry records:

| field | meaning |
|---|---|
| `file` | vendored path the carry edits |
| `marker` | comment string the patch carries; `--check` greps for it |
| `issue` | the BNGsim issue that motivated it |
| `upstream_status` | reported / merged / absent, and as of when |
| `summary` | what the upstream code does wrong and what the carry does instead |
| `reapply` | what to do when a refresh drops it |

Those six are required — `--check` reports an entry missing any of them. An entry
may carry more; the #413 carry added `function` and `upstream_file_sha256` (the
hash of the file *before* the carry, so a refresh can tell "upstream unchanged,
re-apply verbatim" from "upstream rewrote this, read it first"). Note that
`files{}` is rebuilt wholesale on every refresh, so a per-file extra key there
would not survive — carry-adjacent facts belong in the carry entry.

### Current carries

The first is issue #1215's, which made running out of memory or address space
a `RuntimeError` from `MirJit` instead of the end of the process, marked
`BNGsim local carry (lanl/bngsim#1215)`. It was reported upstream on 2026-10-29
as [vnmakarov/mir#493](https://github.com/vnmakarov/mir/issues/493), open as of
2026-12-03, and upstream master `b1360f38`, the pin, still has the code it
replaces.

- **`mir.c` — `_MIR_get_default_code_alloc`.** MirJit hands each context a code
  allocator that wraps MIR's default one, so that a failed mapping is reported
  instead of coming back as a NULL code address MIR writes through. The default
  is static in `mir.c`; the carry adds a one-line accessor for it, so MirJit
  wraps it rather than copying its platform code. A refresh that drops it fails
  to link.

The second is issue #1575's, marked `BNGsim local carry (lanl/bngsim#1575)`.

- **`mir-gen-aarch64.c` — branches to labels out of reach (issue #1575),
  carried from 2026-11-09.** `target_translate` encodes each function in one
  pass and masks each label offset to its insn's field: 19 bits of words for
  `b.cond`, `cbz`, `cbnz` and `adr` (±1 MiB), 26 for `b` (±128 MiB). A
  conditional branch over more than a megabyte of code went to some other
  address. BIOMD0000000471's forward-sensitivity run, whose `bngsim_dfdp` is
  25.8 MB of C at MIR level 0, died with a bus error; an `if` over 100,000
  statements skipped to the middle of them and returned a wrong number without
  an error. The carry translates a second time when a short branch is that far,
  emitting each such branch as the opposite condition over a `b`. It also
  relaxes each branch that their growth could push out of reach, allowing 8
  bytes per relaxed branch: its extra insn, plus up to 4 bytes of a jump
  table's 8-byte alignment. A counting pass finds that set in linear time. A
  function under a megabyte of code translates once, as before. Then it checks every label offset against its
  insn's reach and reports one still out of it (an `adr`, which has no longer
  form, or a `b` past 128 MiB) through MIR's error function, which `MirJit`
  turns into a `RuntimeError`. x86-64 needs nothing: it picks a short or a
  32-bit jump from a size estimate. Upstream master (`b1360f38`) still masks the
  offsets. The fix is proposed upstream as
  [vnmakarov/mir#503](https://github.com/vnmakarov/mir/pull/503) (2026-12-01,
  open as of 2026-12-03), which at its head, 84005827, emits the same code as
  the carry; if upstream merges it, drop the carry at the next refresh and keep
  the tests below.
  `test_mir_equivalence.py`'s #1575 tests check every condition C has, forward
  and backward, against the closed form on the macOS arm64 MIR leg, and
  `test_mir_vendoring.py::test_mir_aarch64_label_insns_are_ones_the_far_branch_carry_handles`
  fails if a refresh encodes a label on an insn the carry does not know.

The third is issue #2319's, marked `BNGsim local carry (lanl/bngsim#2319)`.

- **`c2mir/c2mir.c` — `pre_init` reads no clock (issue #2319), carried from
  2026-12-13.** `pre_init` reads the local time at the start of every
  `c2mir_compile`, for `__DATE__` and `__TIME__`. On macOS `localtime_r` holds
  the time zone's lock, and a process forked while another of its threads
  held it never gets it back: a child of a process whose threads were
  compiling waited for it forever in its own first compile, which is how
  `test_mir_build_cache.py`'s forked-child test hung now and then on the macOS
  arm64 leg. The carry leaves `tm` NULL, so the two macros read `"Unknown
  date"` and `"Unknown time"`, c2mir's own answer when the clock cannot be
  read; BNGsim's generated C uses neither. It was reported upstream on
  2026-12-13 as [vnmakarov/mir#504](https://github.com/vnmakarov/mir/issues/504),
  suggesting c2mir read the clock only when one of the macros is first
  expanded; if upstream does, drop the carry at the next refresh and keep
  the test.
  `test_a_child_forked_while_a_thread_reads_the_clock_compiles` in the same
  file fails on macOS while a compile reads the clock. The rest of the issue
  is BNGsim's own: `MirJit` opens and closes c2mir's message stream
  (`open_memstream`, `fclose`, which take macOS's lock on its list of
  `FILE`s) under a lock that a fork waits for, and a forked child makes its
  own "C" locale for the numbers c2mir reads (`strtod` locks the locale
  object; `include/bngsim/c_locale_numbers.hpp`).

### Past carries

- **`c2mir/c2mir.c` — `new_macro`, `new_macro_call`, `new_ifstate` (issue
  #1215), carried 2026-10-29 to 2026-12-03.** c2mir's preprocessor allocated
  these records with plain `malloc` and wrote through the result unchecked, out
  of reach of the allocator MirJit hands MIR, and it freed blocks it got from
  `MIR_malloc` with plain `free` (vnmakarov/mir#494). The carry checked the
  three and reported a null through MIR's error function. Upstream took every
  allocation and free in c2mir through the context's allocator
  ([vnmakarov/mir#501](https://github.com/vnmakarov/mir/pull/501), merged
  2026-12-02), so a failure now reaches MirJit's allocator, which reports it
  before c2mir sees the null, and the carry was dropped when the pin moved to
  `b1360f38`.
  `test_mir_vendoring.py::test_c2mir_allocates_only_through_the_contexts_allocator`
  fails if a refresh brings back a plain `malloc`, `calloc`, `realloc` or
  `free`, and the #1215 tests in `test_mir_equivalence.py`, which fail each
  allocation of a compile in turn, now reach c2mir's records too.
- **`mir-gen-x86_64.c` — the 3- and 4-byte loop-padding NOPs (issue #1216),
  carried 2026-10-27 to 2026-12-03.** From -O2, `target_translate` pads the
  head of each innermost loop to 8 bytes from `nop_pats`, whose 3- and 4-byte
  entries were the register forms `0F 1F C0` and `48 0F 1F C0`. Rosetta 2
  raises SIGILL on both, so an x86_64 Python on Apple Silicon died the first
  time it ran such a pad. The carry used the memory forms Intel recommends,
  `0F 1F 00` and `0F 1F 40 00`. Upstream merged the same two entries
  ([vnmakarov/mir#497](https://github.com/vnmakarov/mir/pull/497), 2026-12-02),
  and the carry was dropped when the pin moved to `b1360f38`.
  `test_mir_vendoring.py::test_mir_x86_64_loop_padding_is_intels_recommended_nops`
  still holds the table to Intel's list.
- **`mir-gen-aarch64.c` — the link register in leaf functions (found in issue
  #1575's review), carried 2026-11-09 to 2026-12-03.** The register allocator
  may give x30 to a value, but `target_make_prolog_epilog` skipped the prologue
  and epilogue, which save and restore it, for a leaf function that needs no
  callee-saved register and no stack slot, so such a function returned to
  whatever x30 held last (SIGBUS, at every MIR level). The carry kept them when
  x30 is used. Another contributor found the same bug and proposed the same
  test ([vnmakarov/mir#499](https://github.com/vnmakarov/mir/pull/499), merged
  2026-12-02), and the carry was dropped when the pin moved to `b1360f38`.
  `test_mir_equivalence.py::test_a_leaf_function_that_uses_the_link_register_returns_to_its_caller`
  still holds it at levels 0 to 3.
- **`mir-gen.c` — `try_spilled_reg_mem` bounds check (issue #413), carried
  2026-08-18 to 2026-10-22.** MIR_gen's register allocator rewrites every operand
  naming one spilled register into a memory operand and records the rewritten
  indices in `op_nums[MAX_INSN_RELOAD_MEM_OPS]`. Upstream sized that table at 2
  and bounded it with `gen_assert` alone, which `-DNDEBUG` deletes from every
  release build; `x = x * x` reaches the allocator as the three-operand
  `dmul r, r, r`, so the third store landed past the array (glibc:
  `*** stack smashing detected ***`). The carry raised the table to 3 and added a
  runtime check that undoes the rewrites and declines. Upstream merged the same
  code as [vnmakarov/mir#468](https://github.com/vnmakarov/mir/pull/468), and the
  carry was dropped when the pin moved to `439a90a2`, which includes it.
  `test_mir_vendoring.py::test_mir_gen_spill_reload_table_is_bounds_checked`
  now guards upstream's copy against a regression, and
  `python/tests/test_codegen_jit_self_multiply.py` is still the end-to-end test.
  The minimal reproducer is two lines of C, JIT'd at -O2: a call, then
  `o[0] = t*t` (the call spills `t`; the square makes all three operands of one
  insn name it).

## Build Wiring (for reference)

`bngsim/CMakeLists.txt` compiles three translation units into a static
`bngsim_mir` library when `BNGSIM_ENABLE_MIR` is ON:

- `mir.c` — MIR core (loader, linker, interpreter; `#include`s the host target
  backend, e.g. `mir-x86_64.c` / `mir-aarch64.c`, under a target-macro guard)
- `mir-gen.c` — the optimizing JIT code generator
- `c2mir/c2mir.c` — the C11 → MIR frontend

`bngsim_mir` is linked `PRIVATE` into `bngsim` (and `_bngsim_core`) with
`BNGSIM_HAS_MIR=1`, so MIR's headers never leak into BNGsim's public ABI. The
include dirs are this directory and `c2mir/`. `C2MIR_PARALLEL` is intentionally
left undefined (single-threaded gen, no pthread dependency).

## Notes

- `bngsim/third_party/mir` stores vendored source, not metadata — refreshing it
  rewrites C/H files, not just a pin.
- The first `vendor_mir.py` refresh of the hand-authored `VENDOR.json` normalizes
  its formatting (standard 2-space `json.dumps`); the per-file checksums and
  content are unchanged.
