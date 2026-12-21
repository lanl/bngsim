// bngsim/include/bngsim/expr_compat.hpp — BNG ↔ ExprTk compatibility primitives
//
// Single source of truth for the BNG-compatibility logic shared by the two
// ExprTk-backed expression layers in BNGsim:
//
//   * the host evaluator  — bngsim::ExprTkEvaluator (src/expression.cpp), used
//     by the ODE/SSA engines and NfsimSimulator::evaluate_expression; and
//   * the vendored NFsim mu::Parser shim (third_party/nfsim/src/NFfunction/
//     nfsim_funcparser.h), which evaluates NFsim function columns in-process.
//
// Both layers must agree on (a) the BNGL built-in mratio(), and (b) how a model
// identifier is mapped onto an ExprTk-legal symbol name (the unconditional
// leading-underscore remap and the conditional reserved-symbol mangle). Before
// issue #49 each feature was hand-ported into both layers and kept in sync by
// guard tests; the shim now forwards to these definitions instead, so the logic
// lives in exactly one place (the bngsim::expression static archive that the
// vendored NFsim target links). See issue #49 and bngsim ADR-005
// (bngsim/dev/adr/ADR-005-nfsim-exprtk-shim-single-source.md).
//
// The declarations here are deliberately free of any ExprTk dependency: the
// reserved-symbol set is built from exprtk.hpp inside the single translation
// unit that defines is_exprtk_reserved(), so neither the host call sites nor
// the NFsim shim need to include the 1.6 MB ExprTk header to call these.
#pragma once

#include <cstddef>
#include <functional>
#include <string>

namespace bngsim {
namespace expr_compat {

// mratio(a, b, z): the BNGL built-in confluent-hypergeometric ratio
// M(a+1, b+1, z) / M(a, b, z), evaluated by Gauss's continued fraction with the
// modified-Lentz method so it stays finite on BNG's large-|z| range (issue #42).
double mratio(double a, double b, double z);

// d/dz mratio(a, b, z), as the compiled code's bngsim_mratio_dz computes it
// (python/bngsim/_codegen.py; issue #457): R·((a+1)/(b+1)·R(a+1,b+1,z) − (a/b)·R),
// and where mratio refuses the shifted call, Kummer's contiguous relation
// (b − (b−z)·R)/z − (a/b)·R². Neither a nor b has a derivative of this kind.
double mratio_dz(double a, double b, double z);

// rint(x): BNG's round-to-nearest, floor(x + 0.5) — the definition BNG2.pl's
// run_network evaluates (muParser's Rint). A half rounds up, toward +inf, so
// rint(-2.5) is -2 and rint(-0.5) is 0 (issue #771). This is NOT C's rint
// (half to even under the default rounding mode), std::round (half away from
// zero) or ExprTk's round (away from zero below 0); all four agree except at
// halves and where x +/- 0.5 itself rounds. Written as the literal expression,
// so such an argument (0.49999999999999994 -> 1) gives what run_network gives.
double rint(double x);

// `expr` with every numeric literal ExprTk would misread respelled so that it
// reads as the double strtod gives — what a C compiler gives the generated
// code. ExprTk's own number parser is not correctly rounded: it sums digits in
// a double and scales by powers of ten, so 7.77e-05 came back
// 7.769999999999999e-05 and 0.49999999999999997 came back 0.5, against
// codegen's 7.77e-05 and 0.49999999999999994. A literal ExprTk reads right is
// left as written, and so is anything that is not a literal.
std::string exact_literals(const std::string &expr);

// Issue #1415: the first call in `expr` that a bracket follows, as the call's
// text, or "" where there is none. ExprTk multiplies a variable, or a
// bracketed group, against a bracket after it: `A(B)` and `(A)(B)` are A·B.
// After a call it does not. The bracket opens a second statement, and the
// expression's value is the last statement's: `k*exp(-A)(B)` came back B, and
// a rate law written so ran as its last factor. BNG2.pl rejects the same text
// as a syntax error.
//
// A call is what ExprTk's parser calls: one of its built-in functions
// (`mand` and `mor` among them), `if`, `not`, or a name `is_function` says the
// caller's symbol table holds as a function. Any other name before a bracket
// is left to ExprTk: a variable is multiplied, a word operator joins, and an
// unknown name is ExprTk's error to report. Names and numbers are read as
// ExprTk's lexer reads them, so `k.g(B)(C)` is the variable `k.g`, and
// `1e1(B)` is a number.
std::string call_before_bracket(const std::string &expr,
                                const std::function<bool(const std::string &)> &is_function);

// The refusal for `call`, found by call_before_bracket() in `expr`.
std::string bracket_after_call_error(const std::string &expr, const std::string &call);

// Whether the character at `at` in `expr` starts a name or a number written
// against what ends just before it: a letter, a digit, '_', or a '.' before a
// digit. After a scalar's empty brackets, `x()k`, dropping the brackets would
// read the two as one name, `xk` (issue #1921).
bool starts_a_word_at(const std::string &expr, std::size_t at);

// The refusal for `expr`, where a name or number is written against the empty
// brackets of `name()`.
std::string written_against_empty_call_error(const std::string &expr, const std::string &name);

// Unconditional leading-underscore remap: "_X" → "u_X" (ExprTk rejects an
// identifier starting with '_'). Identity for any name not starting with '_'.
// No ExprTk built-in starts with '_', so this rewrite is always safe to apply
// token-by-token to an expression string.
std::string remap_name(const std::string &name);

// True if `name`, registered as an ExprTk variable, would collide with a name
// the symbol table already owns: an ExprTk reserved word/symbol, a bngsim
// function alias (ln/rint/sign/mratio/time), or one of the "u_*" keys the
// built-in constants occupy after the underscore remap (GH #90).
bool is_exprtk_reserved(const std::string &name);

// Symbol-table key for `name` at registration time: the unconditional
// underscore remap first, then the conditional reserved-symbol mangle
// ("X" → "r_X"). Identity if neither applies.
std::string compute_registration_name(const std::string &name);

// Turns off the ExprTk control structures a BNG expression has no use for: for,
// while and repeat loops, switch, and return. An expression that spells one is
// then refused, with `while` (say) a reserved symbol used as a name. `if` stays
// on, since it is BNGL's if(). BNG2.pl's grammar has none of these, and under
// Python bngsim's expression printer refuses them before ExprTk sees a text, but
// text the printer does not read first was compiled with all of them on: a
// BioNetGen XML function in NFsim's shim, or any text when bngsim runs without
// Python. ExprTk 1e4a80b frees a break or continue used as an operand
// inside a loop body twice (`while (1 < 0) { -break }` aborts the process,
// issue #1489); with loops off, no break or continue node is ever built, since
// one outside a loop is refused as it was. ExprTk has no setting for its `[*]`
// multi-switch or its `~` statement blocks; statement_form() below names those in
// a text, for the caller to refuse. Every ExprTk parser bngsim builds,
// the host's and the vendored NFsim shim's, goes through this. A template, so
// this header still need not include exprtk.hpp: `Parser` is exprtk::parser<T>.
template <class Parser> void disable_non_bngl_control_structures(Parser &parser) {
    using settings_t = typename Parser::settings_t;
    parser.settings()
        .disable_control_structure(settings_t::e_ctrl_for_loop)
        .disable_control_structure(settings_t::e_ctrl_while_loop)
        .disable_control_structure(settings_t::e_ctrl_repeat_loop)
        .disable_control_structure(settings_t::e_ctrl_switch)
        .disable_control_structure(settings_t::e_ctrl_return);
}

// What in `expr` is one of ExprTk's statements and no part of a BNGL expression,
// named for an error ("ExprTk's variable declaration"), or "" where there is
// none. ExprTk compiles all of these, and has no setting that turns them off
// for one text and leaves them on for the host's own programs (the shared groups
// of a state switch's residual are `var` declarations):
//
//   - an assignment (`:=`, `+=`, `-=`, `*=`, `/=`, `%=`) or a swap (`<=>`,
//     `swap`): `k := 5` wrote 5 into the model's parameter k at every evaluation;
//   - a statement separator `;`, a `~` block (`~{1; 2}`, `~(1, 2)`) or a `[*]`
//     multi-switch, each of which keeps one statement's value of several;
//   - a `var` or `const` declaration: `~{var v[4] := {1, 2, 3, 4}; v[n - 6]}`
//     read outside the vector, since no parser here registers a vector access
//     check;
//   - `null` and `assert`, which read NaN;
//   - a special function, `$f00(x, y, z)` and its like, and a shift called as
//     a function, `shl(x, n)` or `shr(x, n)`: no statements, but ExprTk's
//     alone, and named here with them;
//   - the statement form of if, `if (c) x; else y;` or `if (c) x`. BNGL's if()
//     is the call with three arguments, which is not named here.
//
// The text is read with ExprTk's own lexer and its operator joiners, as its
// parser reads it: a comment is no part of it, `k : = 5` is the assignment, and
// `[ * ]` the multi-switch. Give it the text ExprTk is to compile, after the
// reserved-name remap, so that a model's own `var` or `null` (by then `r_var`,
// `r_null`) is not named. Text ExprTk's lexer refuses reads "": the compile
// reports that. Under Python bngsim's expression printer refuses every one of
// these before ExprTk sees a text; this is for the texts the printer does not
// read first, a BioNetGen XML function in NFsim's shim and any text when bngsim
// runs without Python.
std::string statement_form(const std::string &expr);

// The error for an expression `expr` (as written) in which statement_form()
// named `form`.
std::string statement_form_error(const std::string &expr, const std::string &form);

} // namespace expr_compat
} // namespace bngsim
