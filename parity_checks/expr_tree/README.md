# `expr_tree` — every rate law through the expression tree and back

The check behind #1918's "the round trip passes over the corpus" (phase 2.1 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). `bngsim._expr_tree` is the
one reading of rate-law text the later phases move every backend onto; this
suite checks that it reads every expression of every model on hand as the
engine's ExprTk does. [The expression tree](../../docs/development/expression-tree.md)
says what the tree is and why.

For each model, [`roundtrip.py`](roundtrip.py):

1. **Text.** Parses every expression the model holds, with the model's
   symbols, and prints the tree twice: as the printer writes it, and with every
   operator bracketed. Each print must parse back as the same tree, and
   printing the first again must give the same text. The expressions are the
   loaded model's (function bodies, the `#333` guard's evaluation texts, derived
   parameters, event triggers and assignments), and for a `.net` also the
   file's own (function bodies with their `tfun(...)`, parameter expressions,
   reaction rates). A `.net` expression with an operator the loader rewrites
   (`**`, `!x`, `~x`, `~=`) is checked in the loaded model's form, and the tree
   must refuse it as the file writes it.
2. **Values.** Evaluates the model's functions at sampled states (the initial
   state and six draws around it, with exact zeros, at four times). Then it
   points each function's value at one print and then the other, with
   `NetworkModel.set_function_eval_expression` (ExprTk compiling it through the
   engine's own preprocessing, which `_print_through_tree(False)` selects since
   #1921), and evaluates again each time. Every value must
   be the same double, any NaN matching any NaN. The bracketed print's shape
   does not rest on the precedence table the parser and printer share, so a
   level both have wrong still shows.

The reference is ExprTk itself, so the check reads nothing of the tree's own
grammar. A positive control: a parser that reads `a-b-c` as `a-(b-c)`, and
prints it so that it reads back (`_BINARY`'s `"+"` and `"-"` set to `(7, 7)`),
changes 880 values in 13 of 100 corpus models, in each of which the round trip
of step 1 passed. The 100 were the first 60 BNGL networks of
`~/.cache/bngsim/networks` and the first 40 `BIOMD00000000*` models of
`rr_parity/models`, by file name.

## Running it

```bash
.venv/bin/python parity_checks/expr_tree/roundtrip.py --out runs/roundtrip.jsonl --workers 6 \
    --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml benchmarks/suites/biomodels/data/sbml_downloads \
    --sbml tests/data
.venv/bin/python parity_checks/expr_tree/roundtrip.py --summary runs/roundtrip.jsonl
```

Each model runs in its own process with a time limit (`--timeout`, 300 s), so a
slow or crashing load costs one row; `--resume` skips the files a run already
has. Files are taken once each by content: rr_parity's models and the BioModels
downloads overlap. `~/.cache/bngsim/networks` holds the `.net` files BNG2.pl
wrote for every BNGL model `Model.from_bngl` has loaded on this machine; the
SBML directories are materialized locally (`rr_parity/materialize.py`,
`benchmarks/suites/biomodels/fetch.py`). It runs in no CI leg.
`python/tests/test_expr_tree.py` runs the same check over the models the
repository holds.

## The last run

At 5325344c on main at ba9ae3c4, 2026-11-29. 3,872 files, each once by
content: 1,556 `.net` (1,428 that BNG2.pl wrote for BNGL models, and 128 in the
repository) and 2,316 SBML. 3,834 loaded. The engine refused the other 38: 34
SBML models (26 under-specified, 7 with constructs that need a delay or
algebraic solver, 1 reading a symbol it never declares), two networks whose functions take arguments, and
two whose text ExprTk refuses (`if((!(time()<t0)),kin,0)`, and a parameter
named `tgamma` used as a rate). The tree refuses those two texts as well.
The branch's last code change, 52f87509, changes only what `parse()` does
given an empty set of symbols, which only a model with no parameter, observable
or function has.

| | |
|---|---|
| expressions read, printed twice and read again | 987,274 |
| ... whose round trip changed a tree or a text | 0 |
| ... that the tree refused, in a model that loads | 0 |
| functions whose value was pointed at each print in turn | 192,089 |
| values compared, bit for bit | 10,756,984 |
| ... that differed | 0 |
| prints ExprTk refused | 0 |

## The interpreter reads the tree's print (#1921)

Since #1921 the interpreter's ExprTk compiles what the tree prints
(`bngsim._expr_engine`), not the engine's own reading of the text. A program
without Python keeps that reading, and `_bngsim_core._print_through_tree(False)`
selects it in this one, so [`interpreter.py`](interpreter.py) can hold the two
to each other in one build, and a build with the change to one without it.

`record` loads each file under one reading, in its own process with a time
limit, and keeps: whether it loads (and the message where it does not); every
text ExprTk compiled, at load and during the runs; the bits of every
parameter's value and of every function's value at 20 sampled states and times;
and a digest of each run's arrays, and the arrays (`--arrays`). The runs are an
interpreted ODE run (`codegen=False`) over (0, 10) at 21 points; with
`--default-ode`, the default ODE run, whose right-hand side is compiled but
whose parameters, outputs and events are interpreted; and for a network, an SSA
run over (0, 1) at 11 points, seed 7. Each run has a wall-clock limit
(`--run-timeout`, 120 s). `--reading engine` and `--reading tree` record a build
with this change under each reading; `--reading main` records a build without
it, as it is. `compare A B` holds two records to each other, bit for bit, and
lists every difference; with `--texts` it also counts the texts the two
readings compiled alike. A run that reaches its wall-clock limit on either side
is listed apart: the machine's load decides it, not the reading.

```bash
python parity_checks/expr_tree/interpreter.py record runs/tree.jsonl --reading tree --default-ode \
    --net ~/.cache/bngsim/networks --net tests/data --net benchmarks/models --net parity_checks \
    --sbml parity_checks/rr_parity/models --sbml tests/data --workers 24 --arrays runs/arrays
python parity_checks/expr_tree/interpreter.py record runs/engine.jsonl --reading engine ...
/path/to/main/venv/bin/python parity_checks/expr_tree/interpreter.py record runs/main.jsonl \
    --reading main --default-ode ...
python parity_checks/expr_tree/interpreter.py compare runs/engine.jsonl runs/tree.jsonl --texts
python parity_checks/expr_tree/interpreter.py compare runs/main.jsonl runs/tree.jsonl
```

`python/tests/test_interpreter_reads_the_tree.py` does the same over the models
the repository holds.

### The last run

The tree's reading at 242df825 and the engine's own at f39f5b0e (no commit
between changes it), against main at 59dbae30 built the same way,
2026-12-06, on one Linux node (Xeon E5-2695 v4, conda-forge GCC 15.3). 2,614
files, each once by content: 1,098 `.net` (961 that BNG2.pl wrote for BNGL
models, and the repository's) and 1,516 SBML (the rr_parity corpus, and
BioModels downloads). The 37 files with a run past its limit were run again
with longer limits (`--timeout 7200 --run-timeout 1800 --ssa-t-end 0.001`).

| | engine's own reading against the tree's | main against this PR |
|---|---|---|
| files that load | 2,564 on both sides | 2,564 on both sides |
| refused on both sides, with the same message | 48 | 48 |
| parameters, bit for bit | 326,572, none different | 326,572, none different |
| function values, bit for bit | 2,216,560, none different | 2,216,560, none different |
| interpreted ODE runs bit-identical / failing alike | 2,543 / 21 | 2,543 / 21 |
| default ODE runs bit-identical / failing alike | | 2,543 / 21 |
| SSA runs bit-identical / failing alike | 1,077 / 6 | 1,077 / 6 |
| SSA runs past 1,800 s on both sides | 12 | 12 |
| files past 7,200 s | 2 (`e7`, BIOMD0000000988) | 2 |
| texts ExprTk compiled at load / spelled alike | 135,673 / 77,404 | |
| texts compiled during the runs / spelled alike | 114,194 / 9,968 | |

Every text the two readings spelled differently differs only in brackets and
white space, but two, where the lexer joins a sign (`- -3.4e-05` and
`+3.4e-05`).
