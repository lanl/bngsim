---
summary: "For contributors: the one representation of a rate law, a tree with one parser and a printer back to ExprTk text, that every backend of #1781's phase 2 moves onto; why it is in Python, what it reads and refuses, and how it is checked against ExprTk (#1918); the generated C, printed from it since #1919; JAX, printed from it since #1920; the interpreter, which compiles its print since #1921; and SymPy translation, moved onto it in #2047."
---

# The expression tree

`bngsim._expr_tree` reads rate-law text into a tree and prints a tree back to
ExprTk text (#1918, phase 2.1 of
[#1781](https://github.com/lanl/bngsim/issues/1781)). It is the one reading of
rate-law text that the rest of phase 2 moves every backend onto: the generated C
(#1919), JAX (#1920), the interpreter (#1921) and SymPy (#2047). #1922's
[switch table](switch-table.md) is a pass over it. **The generated C**
(#1919, [below](#the-generated-c)), **JAX** (#1920), **the interpreter** (#1921,
[below](#the-interpreter)) **and SymPy** (#2047, [below](#sympy)) **all read
it.**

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
  option, done [below](#the-interpreter)). The interpreter and the
  compiled code give an expression the same value, to the bit, because both read
  one text: ExprTk, with its regrouping of the arithmetic turned off, and a C
  compiler given `-ffp-contract=off` (but for the two exceptions named
  [below](#the-generated-c)). A mass-action rate is no expression: the engine
  multiplies `k` by the statistical factor and then by the product of the
  reactants, and the C multiplies them one after another, so those rates, and
  the derivatives summed from them, can part in the last bits.
  ExprTk also carries bngsim's instrumented `ln` (a non-finite warning) and its
  dual-number twin for derivatives. A C++ evaluator of the tree would be a
  second interpreter, to be kept bit-identical with both.
- **A C++ tree with a Python view costs every emitter.** Each node would cross
  into C++, each grammar change would need a rebuild, and the tree would be
  harder to test the way this page does, against thousands of generated texts.

What a C++ tree would buy, a `.net` model built without Python, is not lost:
a program with no Python (the C API, the native tests) keeps the engine's own
reading of the text, [below](#the-interpreter). The parse is cheap beside what
codegen does: a sum of 20,000 terms reads in about 0.14 s.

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
| `2time`, `2u_pi`, `2sin(x)`, where `time`, `u_pi` and `sin` are symbols | the clock, the constant `_pi` and the function `sin`, times 2: the engine renames a symbol that it registers under another key (a name ExprTk reserves, or `time`) only at a word boundary, so against a number's digit ExprTk reads its own word. Past a boundary, `2 time` is the symbol. Where ExprTk's word has no place there (`2sin`, `2true`), the text is refused | `remap_expression` |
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
ExprTk would take, which the engine took before #1921 and refuses since, at
load, naming the text:

- a name or a number written against a symbol's empty brackets (`x()k`), which
  the engine read as the one name `xk` once it dropped the brackets: a refusal,
  or another symbol's value where the model has one named `xk`;
- a text ExprTk reads as two statements, keeping the second (`a true`,
  `a if(b,1,2)`), the hazard #1415 refused for brackets;
- comments (`//`, `/* */`, `#`).

It takes two kinds ExprTk refuses:

- a few runs of signs ExprTk's sequence check refuses (`a+++b`), read as their
  signs multiply. The interpreter takes them since #1921, as its print has
  none (`a+b`);
- a literal past ExprTk's range (`1e400`; ExprTk takes `2e308` as infinity).
  The print keeps the literal, so the interpreter still refuses it.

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

## The generated C

Since #1919 the C of every rate law and function body is printed from the tree
by `bngsim._expr_c.to_c`; codegen's `_rate_law_c` parses the text with the
model's names and hands the tree to it. The string translator it replaced
(`_translate_expr_to_c` and its passes over the text: `^`, `if`, the engine's
functions, integer literals, comparisons read as numbers) is gone. The names are
built once per emitter, and the parse copies none of them per body, which kept
the GH #161 quadratic away.

The C computes what the old C did, operation for operation, but for two changes
made on purpose: `abs` is ExprTk's, and an integer power multiplies as ExprTk's
does (both below). The printer carries what C reads differently from ExprTk:

- **Integer literals** are written as doubles (`2` is `2.0`), so no division is
  an integer one.
- **A comparison or `and`/`or` is an `int` in C.** Where arithmetic reads one,
  it is written `((...) ? 1.0 : 0.0)` (#1495); where a condition reads one, as
  it is. C puts `==` and `!=` below the other comparisons, where ExprTk has one
  level for all six, so a comparison or logical operator under another is
  always bracketed (#734).
- **`^` is `pow(a, b)`**, but where ExprTk multiplies instead (#1802). ExprTk
  raises a base that is not a constant to a constant integer power of at most
  60 either way by repeated multiplication, in its `fast_exp` order: `x^4` is
  `(x*x)*(x*x)`, `x^-2` is `1/(x*x)`, and `x^0` is 1 whatever `x` is. `pow()`
  parts from that in the last bit at some `x` (for `x^3`, at 20 to 50% of the
  `x` tried), which once
  sent a compiled run and the interpreter's residual to opposite sides of the
  switch `if(Aobs^3 > c, kb, 0)`. So the C writes `bngsim_ipow(x, n)`, the
  generated source's transcription of `fast_exp`, and `1.0 / bngsim_ipow(x, n)`
  for a negative `n`, for `x^n` and `pow(x, n)` alike. Whether the exponent is
  such a constant, and which, is what ExprTk folds it to when it parses:
  `_expr_c.folded` follows its folds (`x^(1+2)` and `x^if(1,3,y)` are
  `x^3`; `x^rint(3)` is not, since ExprTk never folds a function the engine
  registers). A constant base, as `2^3` or `_pi^3`, ExprTk folds with
  `std::pow`, and the C's `pow()` is that. So is a base or an exponent that a
  constant zero times or over a name or a call makes constant (#1514's folds):
  `(0*y+1.1)^7` is `std::pow`'s and `x^(0*y+3)` is `x^3`, though the C still
  computes the zero as written. The derivatives' printers (SymPy's and the
  saturable family's) print through `_expr_tree` and `_expr_c` since #2047,
  so they write their powers the same way (`bngsim_ipow` for constant integer
  powers of non-constant bases) and the compiled and interpreted Jacobians
  agree too. `%` is `fmod`. A bracket that changes
  the order of two operations is kept (`a-(b-c)`, `a*(b/c)`), and the others
  are dropped.
- **An `if` that is all of another's false branch continues one `?:` chain**
  (#1814), so a table of 340 days nests no deeper than two `if`s and clang's
  limit of 256 brackets is not reached.
- **`max` and `min` of three or more** are grouped as ExprTk groups them (four
  and five in pairs, #1507), each pair `bngsim_max(a, b)`.
- **The engine's functions** are `<math.h>`'s where they mean the same thing,
  one line of C where they are that short, and the generated source's own
  `bngsim_*` functions otherwise, each transcribed from exprtk.hpp (#1212).
  `abs` is one since #1919: ExprTk's keeps the sign of `-0.0`, where `fabs`
  does not, so `1/abs(x)` at `x = -0.0` was `+inf` compiled and `-inf`
  interpreted. The derivatives' C reads it too.

**The order of the operations is the text's, in the interpreter as in the C.**
As it ships, ExprTk regroups the arithmetic when it parses: `(a/b)/c` is
`a/(b*c)` and `(c0*v)*c1` is `(c0*c1)*v`, among about a hundred rules. `a/3/7`
then parts from the C in the last bit, and `y/b/a` can be finite interpreted
and `inf` compiled. The engine turns all of them off
(`include/bngsim/exprtk_as_written.hpp`), without a change to `exprtk.hpp`:

- `disable_strength_reduction()`, ExprTk's own setting, for most of the rules;
- four of its tests on nodes (`is_cob_node`, `is_boc_node`, `is_uv_node` and
  `is_neg_unary_node`), specialized to answer no, for the ones it does not
  gate: a constant beside a node of a constant and a branch, and sums and
  differences of negations;
- its table of three-operand forms (`parser::load_sf3_map`), specialized to
  leave out the one entry that reads `(a-b)-c` as `a-(b+c)`.

A specialization has to be seen before the class is used, so **every file that
compiles ExprTk includes `exprtk_as_written.hpp`, never `exprtk.hpp` alone**, and
calls `compute_as_written()` on each parser. NFsim's shim does. RuleMonkey
evaluates through the engine's evaluator.

The interpreter and the C can still part in two places. ExprTk folds a literal
zero operand (`0*x` is 0 and `x/0` NaN whatever `x` is), where the C computes
it (#1514); a power over such a fold follows ExprTk (above), but where only
ExprTk's forms of three operands fold it (`0*(y+1+z)`) it does not. And clang
replaces some calls to `pow()` at `-O1` and above: `pow(x, 0.5)` by `sqrt(x)`,
and `pow(2.0, x)` and `pow(10.0, x)` by functions of their own, which part from
`pow()` in the last bit at a few `x` in a thousand.

It declines, while the expression is in hand, what the old translator
declined (and a few texts the old one wrote as C that did not build, such as a
comment or a second statement): a name that is neither the model's nor a function the C has; the
engine's `xor`, `nand`, `nor` and `xnor`, and `true` and `false`; a call with
arguments, for which the C defines no function; a delay; and an algebraic
equation. The interpreted engine then runs the model. A table function reaches
the printer as the name of its table, which the emitter maps to the call.

**How it is checked.** `python/tests/test_expr_c.py` compiles every text the
tree is checked against ExprTk with (above) and holds its C to ExprTk, bit for
bit, letting pass only a difference in the shape of #1514. Those points seldom
part a regrouped text from the text as written, so the shapes ExprTk regroups,
and generated arithmetic, are held to the C at points of their own, and a few
to Python's floats. It also holds every integer
power ExprTk multiplies out, and #1802's switch, to the engine at points where
`pow()` parts from it, the derivatives' printers likewise, and
`folded_value` to the value the engine folds each function and operator on
constants to. The codegen tests do the same at the level of a compiled model.
`parity_checks/codegen_c/oracle.py` checks it against the translator it
replaced, over the corpora: every text either one translated, in every source a
sensitivity run builds, and every pair of C texts that differ compiled side by
side and compared at sampled states; its
[README](https://github.com/lanl/bngsim/blob/main/parity_checks/codegen_c/README.md)
has the last run.

## The interpreter

Since #1921 the engine's ExprTk compiles only text the tree printed.
`ExprTkEvaluator::compile()` hands every text it is given to the printer that
`bngsim`'s compiled module installs when it loads, `bngsim._expr_engine.engine_print`,
with a view of the names the evaluator holds at that moment, and compiles what it
returns as it is. It keeps each print, for the process, with the answers about
names the print rests on (whether each name is a scalar, its key, whether it
is a function), and compiles it again with no Python for the same text in any
evaluator whose names give the same answers: a clone, a batch's row, NFsim's
evaluator for a run's parameters, a model loaded again. A build prints its
parameters' and functions' texts before it compiles them (`print_ahead`), so
what the printer keeps is allocated apart from the nodes ExprTk allocates for
each text, which a run reads together: printed between compiles, it spread
them, and a warm interpreted run of BIOMD0000000574 took 22% more cycles for
the same instructions. Every text the interpreter reads passes there: a loader's
function bodies, derived parameters, event triggers, assignments, delays and
priorities, and what is compiled later, such as the conditions a sensitivity run
roots on, the Jacobian's derivatives and the texts a scan evaluates. A text the
tree refuses is refused where it is compiled, and the message quotes it: `x()k`,
`a true`, a comment, a statement or an assignment (`x:=1`, which set the
parameter `x` each time the rate law was read).

The print is `to_exprtk`'s, but for what the engine's symbol table needs, which
the engine used to write into the text itself before ExprTk read it:

- a name is written as the key it is registered under: `_pi` as `u_pi`, and a
  symbol named as one of ExprTk's words (`const`) as `r_const`
  (`remap_expression`);
- a scalar written as a call, `obs()`, is written as the name alone
  (`strip_empty_parens`);
- `and` and `or` are written as ExprTk's words, not `&&` and `||`
  (`replace_logical_operators`);
- a literal ExprTk would read a unit in the last place off is spelled so that it
  reads as the double `strtod` gives (`exact_literals`, which the printer asks of
  each literal).

The tree already refuses a bracket after a call (`call_before_bracket`, #1415)
and a symbol the engine reserves called as a function. The names view says
whether a name is a scalar of the model now, so a text compiled before a name is
registered reads it as no scalar, as the engine's own reading did.

ExprTk computes what it computed from the engine's own reading of the text: the
tree is that reading, and the print keeps every bracket that changes the order of
the operations. `parity_checks/expr_tree/interpreter.py` holds the two readings
to each other over the corpora, and the branch to main; its
[README](https://github.com/lanl/bngsim/blob/main/parity_checks/expr_tree/README.md)
has the last run. `python/tests/test_interpreter_reads_the_tree.py` does the
same over the repository's models.

**What is not the text's.** An exception the printer meets that is no
refusal, and that the printer's own code did not raise with a message (Ctrl-C,
one a signal handler raised, one another thread raised in this one), is raised
again when the engine returns to Python, and the text is read with the
engine's own reading meanwhile, as is every text compiled before then. Taken
for a refusal, it would fail the load, or be kept where a failed compile is
kept (a state switch's lazy compile keeps it for the model's life).

**Without Python.** A program with no Python, the C API and the native tests,
has no tree. There `compile()` reads the text with the engine's own rules, as it
did before #1921, and refuses `x()k` as well.
`_bngsim_core._print_through_tree(False)` selects that reading in a Python
process, for the oracle and the tests that compare the two.

**What still writes ExprTk text from text the tree printed.** None of these
reads a name or an operator again; each is left to the step that replaces it.

- An event trigger's or a state switch's residual, `(lhs)-(rhs)`, is cut from
  the printed comparison (`model.cpp`'s `trigger_residual_source`), and the
  groups it repeats are computed once by `GroupSharer`'s program (#1669). Phase
  3 reads each switch's residual from #1922's table instead (#2051).
- The builder drops a function's brackets where another function's body calls
  it (`g()` becomes `g`) before anything reads the bodies, so every backend
  reads them so. It refuses `g()k` since #1921. It stays until the other readers
  of those bodies (codegen's names, JAX, SymPy, the switch scanners) read `g()`
  through the tree.
- A `.net` file's `tfun(...)`: the loader cuts the table out of the function
  body and writes `tfun_<name>()` in its place before the tree reads the body.
- The vendored NFsim's function parser reads BNG-XML text into an ExprTk of its
  own, with the engine's rules (`expr_compat`), for network-free runs.

## SymPy

Since #2047 SymPy translation goes through `bngsim._expr_sympy`, both ways,
so the analytic Jacobian (interpreted ExprTk and compiled C), the analytic
sensitivity right-hand side (`∂f/∂p`, derived-parameter chain rules, output
sensitivities, comoving frames and counter powers), smooth-pulse and
parameter-kink scans, and SBML rule differentiation all read and write through
the one expression tree. The string preprocessors and SymPy printers they
replaced (`_preprocess_exprtk`, `_exprtk_to_sympy`, `sympy_to_exprtk`,
`sympy_to_c`, `_make_printer`, `_make_c_printer`, `_rewrite_logicals`,
`_translate_bngl_if_to_piecewise`, `_coerce_booleans_used_as_numbers`,
`_preprocess_derived_expr`, `sympy_parse`, `_expr_c.folded_text_value`) are
deleted, and `_saturable_jacobian` parses via `_expr_tree.parse` and emits via
`to_expr_tree` → `_expr_tree.to_exprtk` / `_expr_c.to_c` (still importing no
SymPy).

Both directions are iterative (explicit stacks, no Python recursion):

- **Tree → SymPy (`to_sympy` / `parse_to_sympy`)** folds `bngsim._expr_tree.Node`
  directly into SymPy without passing text through `parse_expr` or Python's
  parser (so 340-link `if()` chains no longer hit Python's 200-bracket limit).
  It preserves right-nested `Piecewise` (#1814), ExprTk boolean-as-number
  coercions (#467, #754, #824), C `fmod` semantics for `%` (or `sp.Mod` in
  `clock_mode=True`), Python-keyword symbol aliasing, and model-symbol-aware
  parsing (`symbols=...`, without copying the caller's symbol table, #2099).
  Constructs with no safe SymPy spelling (`xor`, `nand`, `nor`, `xnor`,
  `true`/`false`, `trunc`, `TableFunction`, `Delay`) raise `NoSymPyForm` and
  decline cleanly.
- **SymPy → Tree (`from_sympy` / `emit_sympy_exprtk` / `emit_sympy_c`)** runs
  the derivative rewrites (`_emitter_rewrites`, unless `rewrites=False`),
  orders `Add`, `Mul`, `And`, `Or`, `Min` and `Max` via `bngsim._term_order`
  for `PYTHONHASHSEED`-independent output (#550) while preserving unevaluated
  `Mul` factor order, flattens right-nested `Piecewise` into right-nested `If`
  nodes (which `_expr_c` prints as a single flat `?:` chain of bracket depth 1,
  #1814), and emits through `_expr_tree.to_exprtk` or `_expr_c.to_c` (with
  `DERIVATIVE_C_CALLS = {"mratio_dz": "bngsim_mratio_dz"}` passed only on the
  derivative C path so normal rate laws never admit `mratio_dz`).

Two intentional improvements come with printing derivatives through `_expr_c`:
`Min`/`Max` emit `bngsim_min`/`bngsim_max` instead of `fmin`/`fmax` (matching
ExprTk's `std::min`/`std::max` NaN semantics, #660), and `_expr_c` keeps
explicit brackets around division factors inside products (`a*(b/c)` where the
old printers dropped them and changed rounding by 1 ULP).

**How it is checked.** `python/tests/test_expr_sympy.py` tests both directions,
iterative depth safety, refusal contracts, and central-difference agreement;
`test_emitter_target_acceptance.py` compiles every emitted construct against
ExprTk and `<math.h>`. `parity_checks/codegen_sympy/oracle.py` checks the new
path against the deleted string translators across the `.net` and SBML corpora
(byte-identity, bit-identical evaluation of every changed derivative at 32
states, and central-difference agreement against the RHS); its
[README](https://github.com/lanl/bngsim/blob/main/parity_checks/codegen_sympy/README.md)
has the last run.

## The readers today

What reads rate-law text now, and the child of #1781 that moves it onto the
tree. Names are functions; the census was taken at ba9ae3c4, and the first four
rows have moved since.

| reader | what it reads | moves in |
|---|---|---|
| `_codegen`: `_translate_expr_to_c`, `_replace_power_op`, `_floatify_int_literals`, `_replace_if_calls`, `_replace_engine_calls`, `_double_valued_logic`, their bracket matchers | ExprTk to C | moved in #1919: `_expr_c` prints the C from the tree, and these are deleted |
| `_jax_rhs`: `_translate_expr_jax`, `_fold_minmax`, `_split_top_level_ops`, `_regroup_for_python`, `_flatten_if_chains`, `_booleans_as_doubles` | ExprTk to JAX | moved in #1920: `_expr_jax` prints the JAX Python from the tree, and these are deleted |
| `src/expression.cpp`: `strip_empty_parens`, `remap_expression`, `replace_logical_operators`, `exact_literals`, `call_before_bracket`, the residuals' `GroupSharer`; `net_file_loader.cpp`'s `tfun(...)` reader | the interpreter's text | moved in #1921: ExprTk compiles what `_expr_engine` prints, and the first five are the reading of a program without Python only; the residuals, `GroupSharer` and the `tfun(...)` reader read printed text ([above](#the-interpreter)) |
| `_jacobian`: `_preprocess_exprtk`, `_exprtk_to_sympy`, `sympy_to_exprtk`, `sympy_to_c`, `_inline_functions`; `_codegen`: `_rewrite_logicals`, `_translate_bngl_if_to_piecewise`, `_preprocess_derived_expr`, `_prepare_derived_expr`, and the passes they share with the JAX side and the SBML writer (`_normalize_exprtk_operators`, `_insert_implicit_products`, `_spell_mod`); `_saturable_jacobian`'s parser and `emit_exprtk` | ExprTk to and from SymPy | moved in #2047: `_expr_sympy` translates both ways through the tree, `_saturable_jacobian` parses and emits through the tree, and the SymPy string translators are deleted (`_normalize_exprtk_operators`, `_insert_implicit_products` and `_spell_mod` remain only for `convert/_sbml_writer` and switch/kink helpers) |
| `_switch_sensitivity`'s condition scanners (about 30), `_clock_scan`, `_parameter_kinks`, `_smooth_pulses` | conditions, clocks, kinks | #1922's [switch table](switch-table.md) lists the switches off the tree; phase 3 reads it in their place, and phase 5 deletes the crossing solvers |
| `_sbml_loader`: `_ast_to_exprtk_recursive` and its helpers | MathML to ExprTk | no child yet; #1921 leaves it to a later one |
| `convert/`: the SBML, BNGL, `.net` and SED-ML writers' readers | ExprTk to other formats | no child |
| name scans: `_model._names_in`, `_simulator`, `_protocol_run`, `_sbml_loader._replace_exprtk_symbols`, `_network_free_checks`, `_rulemonkey_clock` | the names a text reads | no child |
