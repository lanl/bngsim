---
summary: "For contributors: the one representation of a rate law, a tree with one parser and a printer back to ExprTk text, that every backend of #1781's phase 2 moves onto; why it is in Python, what it reads and refuses, and how it is checked against ExprTk (#1918)."
---

# The expression tree

`bngsim._expr_tree` reads rate-law text into a tree and prints a tree back to
ExprTk text (#1918, phase 2.1 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). It is the one reading of
rate-law text that the rest of phase 2 moves every backend onto: the generated C
(#1919), JAX (#1920), the interpreter (#1921) and SymPy (#2047). #1922's
[switch table](switch-table.md) is a pass over it. **Nothing a run does reads
either yet.**

## Why one tree

Rate-law text is read today by a string translator per backend, each with its
own grammar. #579 counted six and the bugs that came of their disagreeing
(`^` read three ways, an n-ary `max` that did not compile, `ln` and `log10`
missing from JAX). #579's follow-ups added equivalence tests, not one
representation. A census for this page (main at ba9ae3c4) found more than the
six: about 25 hand-written readers besides the translators #1918 names. They are
listed [below](#the-readers-today), with the child of #1781 that moves each.

Phase 3 needs one reading. The integrator's contract (G1, G12) has every path
read one branch vector, and a branch variable can only replace a live comparison
in every backend at once if every backend reads the same comparison from the
same tree.

## Where it lives: Python

#1918 asks for the decision, Python or C++ with a Python view, and why.

**Python**, for these reasons:

- **Every backend phase 2 moves but one is already Python.** The C generator,
  the JAX generator, the SymPy translation and #1922's pass are Python, and so
  is everything they hand off. Each becomes a printer, a pass over the tree in
  the same language. Phase 3's engine reads #1922's table as data, and compiled
  code or ExprTk text, never the tree itself.
- **The interpreter stays ExprTk, reading text the tree printed** (#1921's first
  option). The interpreted and compiled right-hand sides agree to the bit today
  because both read one text: ExprTk and a C compiler given `-ffp-contract=off`.
  ExprTk also carries bngsim's instrumented `ln` (a non-finite warning) and its
  dual-number twin for derivatives. A C++ evaluator of the tree would be a
  second interpreter, to be kept bit-identical with both.
- **A C++ tree with a Python view costs every emitter.** Each node would cross
  into C++, each grammar change would need a rebuild, and the tree would be
  harder to test the way this page does, against thousands of generated texts.

What a C++ tree would buy, a `.net` model built without Python, is not lost:
#1921 can print the text at load as the `#333` zero-base logarithm guard already
rewrites rate laws (`set_function_eval_expression`). The parse is cheap beside
what codegen does today: a sum of 20,000 terms reads in about 0.14 s.

## What it reads

The text ExprTk compiles: a rate law, a function body, a derived parameter, an
event's trigger or assignment, as the loaders hand it to the engine, and the
`tfun(...)` form a `.net` functions block writes. The tree is **ExprTk's reading
of that text**, not a cleaned-up one, because each backend that later prints it
must mean what the interpreter means today. Each rule below is ExprTk's, read
from the vendored `exprtk.hpp` and checked against the engine:

| text | is read as | from |
|---|---|---|
| `a or b and c` | `a or (b and c)`: `or` (with `xor`, `nor`, `xnor`) is loosest, then `and` (and `nand`) | `parse_expression`'s levels |
| `a < b < c`, `a == b < 1` | `(a < b) < c`, `(a == b) < 1`: the six comparisons are one left-associative level (#734) | |
| `a - b - c`, `2^3^2` | `(a - b) - c`; `2^(3^2)`: every level is left-associative but `^` | |
| `-x^2`, `-a*b`, `2^-x^2` | `-(x^2)`, `(-a)*b`, `2^(-(x^2))`: a unary minus takes the power to its right and nothing looser | `parse_branch` |
| `+x` | `x`: a unary plus is nothing, and the tree keeps none | |
| `a--b`, `--x`, `---x` | `a+b`, `x`, `-x`: `- -` is joined into `+`, `+ -` and `- +` into `-`, in one pass, over white space (BNG2.pl writes `time()--10`) | `operator_joiner` |
| `a< =b`, `a=b`, `a<>b`, `a < == b` | `a<=b`, `a==b`, `a!=b`, `a<=b`: the joiner compares token types, and `=` and `==` are one | `operator_joiner`, `scan_operator` |
| `2x`, `2(x)`, `x 2`, `(x)y`, `(a)(b)`, `x y` | products; a reserved word is never multiplied | `commutative_inserter`, `post_bracket_process` |
| `k(3)`, `k[3]`, `2^k(3)`, where `k` is a symbol of the model | `k*3`, `k*3`, `(2^k)*3`: a symbol before a bracket is multiplied by it, at `*`'s level | `post_variable_process` |
| `k()`, where `k` is a symbol | `k`, which the tree keeps as `k()`: the engine drops the brackets | `strip_empty_parens` |
| `[x]`, `{x}` | `(x)` | |
| `c ? a : b` | `if(c, a, b)` | |
| `&&`, `||` | `and`, `or` (the engine turns them into the keywords before ExprTk sees them) | `expression.cpp` |
| `&`, `|` | ExprTk's short-circuit `and` and `or`, kept apart from `and` and `or`: the value is the same, but ExprTk folds constants through them differently, and a zero can take the other sign (`150 % (b \| 2) * k` is `0` at `k = -2`; with `\|\|` it is `-0`) | |

Three readings turn on what the model's names are, and `parse(text,
symbols=...)` takes them (its parameters, observables and functions' values): a
symbol before a bracket is the product above; a symbol named as one of ExprTk's
words (a parameter named `and`, read in `k*and`) is the symbol; and `time()` is
the clock even where a model has a symbol named `time` (#776), while a bare
`time` is the symbol. Without the symbols, `name(...)` is a call.

## The nodes

| node | holds | text |
|---|---|---|
| `Num` | the literal as written (`1`, `2.0`, `1e-3`, `.5`), so a printer can reproduce it; `value` is its double | `2.0` |
| `Const` | `true`, `false`, and the engine's `_pi`, `_e`, `_NA`, `_kB`, `_R`, `_h`, `_F` | `_pi` |
| `Sym` | a name the model resolves: parameter, observable, species, a function's value | `k1` |
| `Time` | the clock | `time()` |
| `Neg` | unary minus | `-x` |
| `Arith` | `+ - * / % ^` (`%` is C's `fmod`) | `a^b` |
| `Compare` | `< <= > >= == !=`, 1 or 0 | `a<=b` |
| `Logic` | `and or xor nand nor xnor`, and ExprTk's `&` and `\|` | `a&&b` |
| `If` | condition, then, otherwise | `if(c,a,b)` |
| `Func` | a built-in function, by name from the closed table `BUILTIN_FUNCTIONS`, with its arity: `max` and `min` n-ary, `abs`, `floor`, `%`'s `mod`, `ln`, `log`, `log10`, ... | `max(a,b,c)` |
| `Call` | a call to a function the model defines or registers (a table's `tfun_<name>()`); with no arguments it may be a scalar written as a call | `f()` |
| `TableFunction` | a table function as a `.net` writes it: inline data or a file, its index, its method | `tfun([0,10],[0,1],time)` |
| `Delay` | `delay(x, τ)`: no engine evaluates one (#525, #505), and ExprTk refuses it as an undefined name | `delay(x,tau)` |
| `AlgebraicEquation` | beside the rate laws, not inside one: `0 = residual`, for SBML's `AlgebraicRule` and S-system recasts (#2032, #2033) | its residual |

`Func` is one class for every built-in, keyed by its name, rather than a class
per function: an emitter dispatches on the name, and a name the table does not
hold is a `Call`. A test reads the table back against `exprtk.hpp`'s
`base_function_list` and the engine's registrations in `expression.cpp`, and
checks each function's arity in the engine.

Equality and hashing are structural. Nothing recurses, the parser included,
since BNG2.pl nests `if` hundreds deep and a sum of thousands of terms is as deep
as it is long: each keeps explicit stacks, and Python's recursion limit is left
alone.

## What the tree does not decide

Past the three readings above, what a name means is the model's, not the
text's. `x` may be a parameter, an observable or a function's value, and `f()` a
symbol or a registered function such as a table's `tfun_<name>()`. The tree
keeps each as written, for a pass with the model in hand to resolve.

## What it refuses

Text the engine compiles but that is no rate law is refused by name with an
`ExpressionSyntaxError`: ExprTk's assignments (`:=`, `+=`, `<=>`, `swap`), its
statements (`;`, `var`, loops, `switch`, `return`, the `if (c) x; else y;`
form), its string operators (`in`, `like`, `ilike`), shifts, and comments.

It refuses what the engine refuses of a rate law's own text, with the
engine's reason: a bracket right after a call (`sin(a)(b)`, which ExprTk would
read as a second statement, #1415), a symbol the engine reserves called as a
function (`exp(a)` in a model with a parameter `exp`; the reserved names include
`u_pi` and the others bngsim's constants are registered under), and a name
starting with `_` written against a digit (`2_pi`). It also refuses three kinds
the engine takes:

- a name or a number written against a symbol's empty brackets (`x()k`), which
  the engine reads as the one name `xk` once it drops the brackets: a refusal,
  or another symbol's value where the model has one named `xk`;
- a text ExprTk reads as two statements, keeping the second (`a true`,
  `a if(b,1,2)`), the hazard #1415 refused for brackets;
- comments (`//`, `/* */`, `#`).

It takes two kinds ExprTk refuses:

- a few runs of signs ExprTk's sequence check refuses (`a+++b`), read as their
  signs multiply;
- a literal past ExprTk's range (`1e400`; ExprTk takes `2e308` as infinity).

Without the model's symbols, it reads `k(3)` and `2x()` as calls, where the
engine reads a product or refuses, and it refuses any empty call written against
a name (`f()k`), since `f` may be a symbol. A model with a symbol named `if`
reads every printed `if(...)` as that symbol called, and the engine refuses it:
such a model can be given no printed conditional.

## How it is checked

- **Against ExprTk itself.** For every text in the tests, ExprTk evaluates two
  prints of the tree to the same double as the text, any NaN matching any NaN:
  the printer's, and one with every operator bracketed, whose shape does not
  rest on the precedence table the parser and the printer share (with the
  printer's alone, a wrong level for `%` went unseen). The texts are a table of
  each rule above, every expression string of the expression tests (#579's
  corpus, #464's conditions, the codegen tables: 528 different strings), and
  2,100 texts a seeded generator writes, 700 from each of three seeds. A longer
  run, 40,000 generated texts (random white space, sign runs, juxtapositions,
  symbols before brackets, every operator spelling) and 45,000 random strings of
  tokens, found no value that differs. Where the engine took a text the tree
  refused, the text held a comment, ExprTk's `if` statement or an assignment.
  Where it refused a generated text the tree read, the text held a run of signs;
  the token strings it so refused named a variable the test model lacks (`ak`,
  two names the string builder ran together).
- **Round trip.** Parse, print and parse again gives the same tree and the same
  text, for those texts, for random trees, and for every expression of every
  model in `tests/data`, `benchmarks/models/net`, `parity_checks/fd_sens` and
  the examples, whose functions are also evaluated before and after their values
  are pointed at the printed text.
- **Over the corpora**, `parity_checks/expr_tree/roundtrip.py` does the same for
  every BNGL network and BioModels model on hand; its
  [README](https://github.com/lanl/bngsim/blob/main/parity_checks/expr_tree/README.md)
  has the last run.

## The readers today

What reads rate-law text now, and the child of #1781 that moves it onto the
tree. Names are functions; the census was taken at ba9ae3c4.

| reader | what it reads | moves in |
|---|---|---|
| `_codegen`: `_expr_to_c`, `_translate_expr_to_c`, `_replace_power_op`, `_normalize_exprtk_operators`, `_insert_implicit_products`, `_floatify_int_literals`, `_replace_if_calls`, `_replace_engine_calls`, `_double_valued_logic`, `_spell_mod`, their bracket matchers | ExprTk to C | #1919 |
| `_jax_rhs`: `_translate_expr_jax`, `_fold_minmax`, `_split_top_level_ops`, `_regroup_for_python`, `_flatten_if_chains`, `_booleans_as_doubles` | ExprTk to JAX | #1920 |
| `src/expression.cpp`: `strip_empty_parens`, `remap_expression`, `replace_logical_operators`, `exact_literals`, `call_before_bracket`, the residuals' `GroupSharer`; `net_file_loader.cpp`'s `tfun(...)` reader | the interpreter's text | #1921 |
| `_jacobian`: `_preprocess_exprtk`, `_exprtk_to_sympy`, `sympy_to_exprtk`, `sympy_to_c`, `_inline_functions`; `_codegen`: `_rewrite_logicals`, `_translate_bngl_if_to_piecewise`, `_preprocess_derived_expr`, `_prepare_derived_expr`; `_saturable_jacobian`'s parser and `emit_exprtk` | ExprTk to and from SymPy | #2047 |
| `_switch_sensitivity`'s condition scanners (about 30), `_clock_scan`, `_parameter_kinks`, `_smooth_pulses` | conditions, clocks, kinks | #1922's [switch table](switch-table.md) lists the switches off the tree; phase 3 reads it in their place, and phase 5 deletes the crossing solvers |
| `_sbml_loader`: `_ast_to_exprtk_recursive` and its helpers | MathML to ExprTk | no child yet; #1921 leaves it to a later one |
| `convert/`: the SBML, BNGL, `.net` and SED-ML writers' readers | ExprTk to other formats | no child |
| name scans: `_model._names_in`, `_simulator`, `_protocol_run`, `_sbml_loader._replace_exprtk_symbols`, `_network_free_checks`, `_rulemonkey_clock` | the names a text reads | no child |
