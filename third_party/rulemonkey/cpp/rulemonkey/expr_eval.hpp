#pragma once

#include <functional>
#include <string>
#include <vector>

// BNGL math-expression support for RuleMonkey.
//
// As of issue #6 the actual parsing + evaluation of rate-law / function /
// parameter expressions is done by `bngsim::ExprTkEvaluator` (vendored
// ExprTk wrapper — see third_party/bngsim_expr/ and
// dev/exprtk_swap_plan_2026_05_16.md).  The hand-rolled recursive-descent
// parser + tree-walking evaluator that used to live here is gone.
//
// The one piece RM still needs in its own namespace is a lightweight
// dependency scanner: ExprTk compiles an expression against a fixed
// symbol table, but RM has to know which parameters / observables /
// functions an expression references *before* it can build that table
// and decide function settle order / rate-dependent-observable marking.

namespace rulemonkey::expr {

// Return the identifier tokens referenced by a BNGL math expression, in
// first-seen order, de-duplicated.
//
// Used only for dependency ordering — never for evaluation.  The scan is
// deliberately permissive: it returns every maximal
// `[A-Za-z_][A-Za-z0-9_]*` run that is not part of a numeric literal.
// Builtin / function names (`sin`, `exp`, `if`, `time`, …) and
// local-function arguments may appear in the result; that is harmless,
// because callers only ever *match* these tokens against known
// parameter / observable / function names — an unmatched token
// contributes nothing to the dependency graph.  The contract that
// matters is the converse: every genuine parameter / observable /
// function reference IS returned.
std::vector<std::string> collect_variables(const std::string& expr);

// Identifiers of a BNGL expression split by whether they are written
// applied to one of `tag_names`.  Each list is de-duplicated and in
// first-seen order; a name written both ways appears in BOTH.
struct TagScopedNames {
  std::vector<std::string> tag_applied; // occurs at least once as `Name(tag)`
  std::vector<std::string> bare;        // occurs at least once in any other form
};

// Classify every identifier in `expr` by tag application: `Name(tag)`,
// with `tag` (trimmed) one of `tag_names`, is tag-applied; every other
// occurrence — bare `Name`, or `Name(something_else)` — is bare.
//
// This is what separates a local function's locally-evaluated observables
// from the global ones it also references (issue #38).  BNG2 emits both
// kinds identically in `<ListOfReferences>` —
//
//     <Reference name="Cnt_Wz"  type="Observable"/>   <!-- local  -->
//     <Reference name="Obs_Src" type="Observable"/>   <!-- global -->
//
// — so the only surviving evidence is the expression itself:
//
//     (kcat*Obs_Src)+(0*Cnt_Wz(x))
//
// with `x` the function's own `<Argument id=>`.  Pass that function's own
// argument names as `tag_names`: in a chain of local functions each callee
// is tagged with its OWN parameter, so the classification is per function.
//
// Like collect_variables the scan is deliberately permissive — called
// functions (`flipUp(x)`), constants and builtins all come back too.
// Callers match the result against a known name set, so the extra tokens
// contribute nothing.
TagScopedNames classify_by_tag_application(const std::string& expr,
                                           const std::vector<std::string>& tag_names);

// The text the engine's evaluator compiles for a BNGL expression: every
// `name(...)` reduced to `name` when `is_slot(name)` holds, the balanced
// argument list dropped whole.  Anything else is copied as written.
//
// BNG2 writes an observable read at a local function's tag, and a call to
// another function, in call form: `M_on(z)`, `frac_P()`, `f(x)`.  RM reads
// each as the current value of the slot of that name; the argument list
// is never evaluated.  ExprTk has no such notion: `M_on` is a scalar
// variable, so `M_on(z)` would be misparsed as the implicit product
// `M_on * (z)`.  Dropping the argument list reproduces the slot-value
// semantics exactly.  Builtin calls (`exp`, `if`, `time`, ...) are not
// slot names, so they pass through untouched, and `time()` -- however its
// empty argument list is spaced, `time( )` too -- stays the clock even
// beside a model symbol named `time` (issue #87).
//
// The engine passes its eval-layout names (Engine::Impl::init_eval_layout);
// the loader's dependency walk passes the same set, so that what it
// decides an expression reads is what the evaluator will read.
std::string strip_slot_call_args(const std::string& expr,
                                 const std::function<bool(const std::string&)>& is_slot);

// Whether `compiled` -- an expression as strip_slot_call_args leaves it --
// reads the clock when the evaluator runs it.  Three forms do:
//
//   - a call of `time`, `time()`, which is always the clock (issue #87);
//   - a bare `t`, the evaluator's alias for the clock, when
//     `bare_t_is_clock`: that is, when no parameter, observable or
//     function takes the name, since a model symbol named `t` wins the
//     slot (issue #87);
//   - a bare `time`, when `bare_time_is_clock`: with no model symbol of
//     that name, `time` is ExprTk's zero-argument built-in, which ExprTk
//     calls without parentheses as well.  BNG2 refuses that form, but a
//     hand-written XML reaches the evaluator with it.  So, beside a symbol
//     of that name too, does a `time` written directly after a number,
//     ExprTk's implicit product `2time`: the evaluator's renaming of model
//     symbols skips a name glued to a digit.
//
// Numeric literals are read whole, as ExprTk reads them, so `1e0t` is the
// product of `1e0` and `t`, not a name `e0t`.
//
// An identifier inside an argument list strip_slot_call_args dropped is
// not read at all: the tag `t` in a local function `f(t) = k*Obs(t)`
// names a molecule, not the time, and reading it as the clock put every
// such rule on the clock-driven path, with a full rescan at every
// integration node.
bool reads_clock(const std::string& compiled, bool bare_t_is_clock, bool bare_time_is_clock);

} // namespace rulemonkey::expr
