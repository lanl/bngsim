# `codegen_c` — the generated C from the expression tree, against the translator it replaced

The check behind #1919's oracle (phase 2.2 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). Since #1919 the C of every
rate law and function body is printed from the expression tree
(`bngsim._expr_c`), and the string translator that wrote it before
(`_translate_expr_to_c` and its passes over the text) is deleted. The C text
changes: the tree keeps no bracket that changes nothing, and spells `pow()`,
`fmod()` and the engine's functions its own way. This suite checks that the
values do not, over every model on hand, and that the same texts are declined.
[The expression tree](../../docs/development/expression-tree.md#the-generated-c)
says what the printer does.

[`oracle.py`](oracle.py) works in two phases.

1. **Sweep.** Each model runs in its own process with a time limit. The process
   loads the model and builds its combined source twice, as a sensitivity run
   asks for it (right-hand side, sensitivity right-hand side, Jacobian,
   outputs, output sensitivities): once with this checkout's `_codegen`, and
   once with `_codegen.py` as it was at `--old-ref` (main before #1919), loaded
   beside it. Every text either one hands its translator is recorded with the C
   it got back, or the reason it was declined. A declined text is given `0.0`
   so that the build goes on and every text is seen. The row says how many
   texts there were, how many came back as the same C, which came back
   different, and which either one declined. It also says whether the two
   sources differ anywhere but in the C of those texts.
2. **Compile.** Every pair of different C texts, from every row, is compiled
   side by side into one program, as the generated C is compiled
   (`-ffp-contract=off`, `-O2`), with the generated source's prelude. Each
   pair is evaluated at 32 states, read from a file when the program runs so
   that the compiler can fold nothing: half with moderate values, small
   integers and exact zeros, half with the edges of the doubles among them
   (±0, ±inf, NaN, subnormals, ±1e300). Every value must be the same double,
   any NaN matching any NaN.

   #1919 changes one value on purpose: `abs` is ExprTk's (`bngsim_abs`), which
   keeps the sign of `-0.0`, where the old C's `fabs` did not. So each program
   is compiled twice. Once with `bngsim_abs` read as `fabs`, which is the
   refactor alone and must show no difference. Then as printed, where every
   further difference must be in a pair that holds `abs`, at a state with a
   `-0.0` argument.

   Since #1802 a second change is made on purpose, after the run below: a
   constant integer power of at most 60 either way over a base that is not a
   constant is ExprTk's repeated multiplication (`bngsim_ipow`). The old C
   called `pow()` for it in a rate law, and in a derivative multiplied out up
   to the 4th power (the 4th in another order) and called `pow()` past that.
   No macro reads `bngsim_ipow` as both, so a run past #1802 sees such pairs
   differ in the refactor-alone program too: a difference there is the
   refactor's only in a pair that holds no `bngsim_ipow`.

A text both print alike needs no compiling. A text whose old C does not compile
is one the old translator wrote and the build then refused.

A positive control: a printer that reads `+` below `-` and `*` below `/`, so
that it writes `a+(b-c)` as `a+b-c` and `a*(b/c)` as `a*b/c`
(`BNGSIM_CODEGEN_C_ORACLE_CONTROL=1`), changes 640 values in 104 of the 345
pairs of the first 40 `rr_parity` models by file name: 585 of them by one unit
in the last place, 14 by ten or more.

## Running it

```bash
.venv/bin/python parity_checks/codegen_c/oracle.py --out runs/codegen_c.jsonl --workers 6 \
    --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml tests/data
.venv/bin/python parity_checks/codegen_c/oracle.py --compile runs/codegen_c.jsonl --workers 6
.venv/bin/python parity_checks/codegen_c/oracle.py --summary runs/codegen_c.jsonl
```

`--old-ref` names the commit whose `_codegen.py` is the old one: by default
`d34ddfb8`, main's last commit with the string translator. `--resume` skips the
files a run already has, and `--timeout` (600 s) bounds each model. Files are
taken once each by content. `~/.cache/bngsim/networks` holds the `.net` files
BNG2.pl wrote for every BNGL model `Model.from_bngl` has loaded on this
machine; the SBML is materialized locally (`rr_parity/materialize.py`). It runs
in no CI leg. `python/tests/test_expr_c.py` holds the printer to ExprTk itself
over the texts the tree is tested with.

## The last run

2026-12-04, #1919's branch against `origin/main` at `d34ddfb8`, on macOS
x86_64 (Apple clang 17), with the directories under [Running it](#running-it).

- **Files:** 3,626. 3,582 loaded and built both ways. The loader refused 32,
  before any C was written. 12 large models timed out at 600 s while the
  machine was running the test suite too. The two SBML among them
  (`MODEL1504130000`, `MODEL1603150001`) were run again alone, with an hour
  each: 100,268 texts, every one the same C, and no other line differs but
  `bngsim_abs`'s. The other ten are BNGL networks (`p8` to `p48`, `graded`,
  `wL5`, `wL7`, `fceri_gamma`) whose smaller kin in the sweep hand the
  translator 0 to 4 texts each, all the same C; they were not run again.
- **Texts:** 298,736 on each side, aligned one to one. 167,709 came back as the
  same C, and 131,027 as different C, in 30,328 distinct pairs.
- **Declines:** no text was declined, on either side. One model is declined by
  both, before any text: its functions read each other in a ring.
- **Sources:** of the 3,581 compared, 119,758 lines differ. Each one is the C
  of a text that came back different, or the new `bngsim_abs` line of a
  prelude (7,093 of them). No other line differs. 13 builds had a derivation
  cut by the time budget, alike on both sides.
- **Values:** the 30,328 pairs, in 76 programs at 32 states each. With
  `bngsim_abs` read as `fabs`, no value differs, and every pair compiled. As
  printed, one value differs: `fabs(current_derivs[7])` against
  `bngsim_abs(current_derivs[7])` in `BIOMD0000000696`, at the state whose
  argument is `-0.0`, +0.0 then and -0.0 now.
- **Control:** rerun with this oracle, as above: 640 values in 104 pairs.
