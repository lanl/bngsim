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
   reaction rates).
2. **Values.** Evaluates the model's functions at sampled states (the initial
   state and six draws around it, with exact zeros, at four times). Then it
   points each function's value at one print and then the other, with
   `NetworkModel.set_function_eval_expression` (ExprTk compiling it through the
   engine's own preprocessing), and evaluates again each time. Every value must
   be the same double, any NaN matching any NaN. The bracketed print's shape
   does not rest on the precedence table the parser and printer share, so a
   level both have wrong still shows.

The reference is ExprTk itself, so the check reads nothing of the tree's own
grammar. A positive control: a parser that reads `a-b-c` as `a-(b-c)` and
prints it consistently changes 440 values in 13 of 100 corpus models.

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

main at ba9ae3c4 with this branch, 2026-11-29: 4,007 files (2,146 BNGL networks
and 1,861 others), of which 3,834 loaded. The 173 the engine refused to load are
SBML with constructs it refuses, and two networks whose text ExprTk refuses
(`if((!(time()<t0)),kin,0)`, and a parameter named `tgamma`); the tree refuses
those two texts as well.

| | |
|---|---|
| expressions read, printed and read again | 987,274 |
| ... of which a round trip changed the tree or the text | 0 |
| ... of which the tree refused, in a model that loads | 0 |
| functions whose value was pointed at the printed text | 192,089 |
| values compared, bit for bit | 5,475,876 |
| ... that differed | 0 |
| printed texts ExprTk refused | 0 |
