// bngsim/include/bngsim/expression.hpp — Pluggable expression evaluator interface
//
// Defines the expression-evaluator interface and the default ExprTk backend.

#pragma once

#include "bngsim/dual.hpp"

#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace bngsim {

// ─── Abstract expression evaluator interface ─────────────────────────────────
class ExpressionEvaluator {
  public:
    virtual ~ExpressionEvaluator() = default;

    // Bind a named variable to a memory location (updated externally)
    virtual void define_variable(const std::string &name, double *addr) = 0;

    // As define_variable, but a name that cannot be registered (one already
    // registered, or not a valid symbol, like a .net species name `A()`) is
    // refused by returning false instead of throwing. For the callers that skip
    // such a name: a thrown and caught exception for each one cost a clone of a
    // 300-species .net model 2 ms (issue #919).
    virtual bool try_define_variable(const std::string &name, double *addr) = 0;

    // Define a named constant
    virtual void define_constant(const std::string &name, double value) = 0;

    // Register a user function with 0-3 args
    using Func0 = std::function<double()>;
    using Func1 = std::function<double(double)>;
    using Func2 = std::function<double(double, double)>;
    using Func3 = std::function<double(double, double, double)>;

    virtual void define_function(const std::string &name, Func0 fn) = 0;
    virtual void define_function(const std::string &name, Func1 fn) = 0;
    virtual void define_function(const std::string &name, Func2 fn) = 0;
    virtual void define_function(const std::string &name, Func3 fn) = 0;

    // Compile an expression string, as the printer prints it (see
    // ExpressionPrinter below). Returns an ID for later evaluation.
    // Throws std::runtime_error on parse failure.
    //
    // ExprTkEvaluator keeps each print, process-wide, with the answers about
    // names it rests on, and compiles it again for the same text in any
    // evaluator whose names give the same answers, without asking the printer:
    // a clone, a batch's rows, NFsim's evaluator for each run's parameters, a
    // model loaded again, models that share a rate law.
    virtual int compile(const std::string &expr) = 0;

    // Evaluate a previously compiled expression by ID.
    virtual double evaluate(int expr_id) = 0;

    // Return the addresses of the bound model variables (species
    // concentrations / parameter values registered via define_variable) that a
    // compiled expression references. Used to classify event triggers for
    // forward-sensitivity support (GH #212): a trigger referencing a species is
    // state-dependent, and one referencing a requested sensitivity parameter
    // has a parameter-dependent crossing time — both are beyond Phase-1
    // (fixed-time) event sensitivity and keep raising. Constants and built-in
    // functions (e.g. time()) are not variables and are not reported.
    // An empty result means the expression reads no model variable. Constants
    // (including built-in physical constants) and built-in functions are
    // excluded even if the evaluator stores them in the symbol table. When the
    // set cannot be determined, this throws std::runtime_error rather than
    // return an empty one (issue #779).
    virtual std::vector<const double *> referenced_variable_addresses(int expr_id) const = 0;
};

// ─── The printer: what ExprTk compiles (issue #1921) ─────────────────────────
//
// ExprTkEvaluator::compile() does not read rate-law text itself. It hands the
// text to the process's printer, with the evaluator's names, and compiles what
// the printer returns as it is. bngsim's Python module installs the expression
// tree's printer (bngsim._expr_engine): the tree reads the text as the engine
// means it and prints it in ExprTk's own spelling, so ExprTk parses only text
// the tree printed. A text the tree refuses, such as `x()k`, is refused here.
//
// A program with no printer installed (the C API and the native tests, which
// run without Python) gets the reading the engine had before the tree: see
// compile().

// The names an evaluator holds, for the printer.
class ExpressionNames {
  public:
    virtual ~ExpressionNames() = default;
    // Whether the model has a scalar so named (a parameter, observable,
    // species, function value or constant), by the model's own name.
    virtual bool is_scalar(const std::string &name) const = 0;
    // The symbol-table key a name is registered under: "_X" is "u_X", and a
    // scalar named as an ExprTk word ("const") is "r_const". Other names are
    // their own keys.
    virtual std::string key(const std::string &name) const = 0;
    // Whether a function is registered under `name` (a table's tfun_<name>,
    // the engine's ln, rint, time, ...).
    virtual bool is_function(const std::string &name) const = 0;
};

// What a printer throws where it cannot print now, as when Python's interrupt
// arrives while it runs: compile() then reads the text with the engine's own
// reading, which compiles every text the tree reads to the same program.
class ExpressionPrinterUnavailable : public std::exception {
  public:
    const char *what() const noexcept override { return "the expression printer cannot print now"; }
};

// One answer the printer had from ExpressionNames while it printed: `what` is
// 's' (is_scalar), 'k' (key) or 'f' (is_function), `answer` the key, or "1"
// or "0".
struct ExpressionNameAnswer {
    char what;
    std::string name;
    std::string answer;
};

// What a printer gives for a text: the text ExprTk compiles, and every answer
// about names the print rests on.
struct ExpressionPrint {
    std::string text;
    std::vector<ExpressionNameAnswer> answers;
};

// The text ExprTk compiles for `text`, with the answers it rests on, or an
// exception naming what in `text` is no rate law.
using ExpressionPrinter =
    std::function<ExpressionPrint(const std::string &text, const ExpressionNames &names)>;

// Install the process's printer. Called once, before any compile; not
// synchronized with compiles on other threads.
void set_expression_printer(ExpressionPrinter printer);

// Whether a printer is installed.
bool has_expression_printer();

// ─── ExprTk-based implementation ─────────────────────────────────────────────
//
// Registers BNG-compatible aliases:
//   ln → log, sign → sgn, rint → floor(x + 0.5) (BNG's rint, which is not
//   ExprTk's round below zero; see expr_compat::rint)
// Registers built-in constants:
//   _pi, _e, _kB, _NA, _R, _h, _F
// Registers built-in functions:
//   if(cond, true_val, false_val), mratio(a, b, z), time(),
//   round(x) as C's round in place of ExprTk's (issue #684)
// Note: `t` is intentionally NOT registered (BNG2.pl uses time() only),
// leaving `t` free as a model identifier.
//
// ─── THREAD SAFETY (issues #201, #257) ───────────────────────────────────────
//
// An ExprTkEvaluator owns ALL of its ExprTk state and shares NONE of it with any
// other evaluator — parser, symbol table, expression list, function adapters.
// That is a deliberate design decision, not an accident of implementation, and
// `parser_identity()` exists so it can be asserted rather than merely believed.
//
// The evaluator itself is *not* internally synchronized: it is per-model-instance
// state, and a NetworkModel is not thread-safe (every fan-out clones — see the
// THREAD SAFETY note in model.cpp and
// python/tests/test_parallel_workers_clone_the_model.py). One thread per
// evaluator is the contract; concurrent compile()/evaluate() on ONE evaluator is
// a caller bug that no lock in here would make correct anyway, because
// compile() grows `expressions` under an evaluate() that is reading it.
//
// What made the shared parser unsalvageable rather than merely lock-hungry:
// exprtk::parser::compile() ends with
//     symtab_store_.symtab_list_ = expr.get_symbol_table_list();
// and never clears it, so a parser keeps a *strong handle* on the symbol table of
// the last expression compiled through it — and exprtk's symbol_table refcount is
// a plain std::size_t. With one parser behind two evaluators, thread B's next
// compile drops thread A's symbol table while thread A is still incrementing and
// decrementing that same counter outside any lock (register_symbol_table, growth
// of the expression vector, destruction). A lost update frees the symbol table's
// data underneath the variable pointers already baked into A's compiled nodes.
// #201's mutex serialized compile() and could not have covered that, which is why
// the regression test it added stayed ~10% flaky until #257.
class ExprTkEvaluator : public ExpressionEvaluator {
  public:
    ExprTkEvaluator();
    ~ExprTkEvaluator() override;

    // Non-copyable, movable
    ExprTkEvaluator(const ExprTkEvaluator &) = delete;
    ExprTkEvaluator &operator=(const ExprTkEvaluator &) = delete;
    ExprTkEvaluator(ExprTkEvaluator &&) noexcept;
    ExprTkEvaluator &operator=(ExprTkEvaluator &&) noexcept;

    void define_variable(const std::string &name, double *addr) override;
    bool try_define_variable(const std::string &name, double *addr) override;
    void define_constant(const std::string &name, double value) override;

    void define_function(const std::string &name, Func0 fn) override;
    void define_function(const std::string &name, Func1 fn) override;
    void define_function(const std::string &name, Func2 fn) override;
    void define_function(const std::string &name, Func3 fn) override;

    int compile(const std::string &expr) override;
    double evaluate(int expr_id) override;
    std::vector<const double *> referenced_variable_addresses(int expr_id) const override;

    // Bind the time() and t() functions to a double* that tracks simulation time.
    // Must be called after construction, before compiling time-dependent expressions.
    void set_time_ptr(double *time_addr);

    // ─── Draws (issue #2351) ─────────────────────────────────────────────
    //
    // The SBML distrib functions, `distrib_normal(mean, stdev)` and the eleven
    // others (expression.cpp, "SBML distrib draws"), draw from the stream a run
    // keeps for its events. compile() refuses a call of one: only an event
    // assignment, compiled with compile_event_assignment(), may draw, because
    // only there does a run evaluate the expression once per firing with that
    // stream at hand.
    int compile_event_assignment(const std::string &expr);

    // Whether compiled expression `expr_id` calls a `distrib_*` function. Read
    // from the cached text, so a clone answers as the original does.
    bool draws(int expr_id) const;

    // The stream a draw takes its numbers from: a simulator's event stream for
    // the length of a run, and nullptr outside one, where a draw throws.
    void set_event_rng(std::mt19937_64 *rng);

    // Stop (or resume) reporting a builtin's non-finite value on stderr. Set
    // around evaluations at times the caller chose rather than the run reached.
    void set_nonfinite_warnings_muted(bool muted);

    // ─── Clone support ───────────────────────────────────────────────────
    //
    // clone_empty() creates a new evaluator that shares NOTHING with this one:
    // its own parser, symbol table, expression list and function adapters. The
    // caller must register variables and compile expressions on the returned
    // evaluator (NetworkModel::clone() does, from the cached preprocessed
    // strings this one exposes via preprocessed_expr()).
    //
    // It used to hand the new evaluator this one's exprtk::parser<double>, to
    // save re-constructing the ~100KB template object per model clone. Issue
    // #257 retired that: the parser retains a strong handle on the last symbol
    // table compiled through it (see the class comment), so sharing it couples
    // the lifetime of one evaluator's symbol table to another evaluator's next
    // compile, across threads, through a non-atomic refcount.
    //
    // The saving was illusory in any case. `NetworkModel copy;` default-
    // constructs an evaluator before clone() overwrites it, so the "avoided"
    // parser construction was being paid and thrown away on every clone. The
    // parser is now built lazily on first compile, which means that discarded
    // evaluator never builds one: measured, a clone pays the same single ~51 µs
    // parser construction it always did, and a model with no expressions at all
    // now pays none.
    std::unique_ptr<ExprTkEvaluator> clone_empty() const;

    // compile_preprocessed() compiles text ExprTk reads as it is: what
    // compile() compiled before (preprocessed_expr), or text built from it.
    // It asks no printer. `allow_draws` compiles it as an event assignment
    // (issue #2351): NetworkModel::clone() passes draws() of the original.
    int compile_preprocessed(const std::string &preprocessed_expr, bool allow_draws = false);

    // compile_preprocessed(), but where the text computes one parenthesised
    // subexpression in more than one place, it is computed once (issue
    // #1669): the expression compiled is shared_program() of the text. The
    // text kept for preprocessed_expr() and referenced_variable_addresses() is
    // the one given. The value is the same arithmetic, rounded as ExprTk's
    // nodes for the program round it: to the last bit as a rule, a few units
    // in the last place off where a shared group changes which node computes
    // it. Where the text is not plain arithmetic, or shares nothing, it
    // compiles as it is.
    int compile_preprocessed_shared(const std::string &preprocessed_expr);

    // The program compile_preprocessed_shared() compiled for `expr_id`: the
    // repeated subexpressions as local variables, then the expression over
    // them. Empty where it compiled the text as it is.
    std::string shared_program(int expr_id) const;

    // Return the cached preprocessed string for a compiled expression.
    // Useful for model clone: cache strings at build time, re-compile
    // from cached strings on clone.
    const std::string &preprocessed_expr(int expr_id) const;

    // Number of compiled expressions.
    int n_expressions() const;

    // Print `texts` now, as compile() would, and keep the prints for the
    // compiles that follow, until forget_ahead() or a name is registered
    // (ModelBuilder::build, around its loops). The prints are allocated here
    // rather than among the nodes ExprTk allocates as each text compiles,
    // which a run then reads together: printed one at a time between
    // compiles, they spread a model's nodes, and a warm run of
    // BIOMD0000000574 took 22% more cycles for the same instructions. It stops
    // at a text that is refused, which the compile then meets and reports.
    void print_ahead(const std::vector<const std::string *> &texts);
    void forget_ahead();

    // Identity of this evaluator's exprtk::parser, or nullptr if it has not
    // compiled anything yet (the parser is constructed lazily on first
    // compile). Two distinct evaluators must never report the same non-null
    // value — that is the whole of the issue #257 invariant, and this accessor
    // is what makes it testable instead of merely documented. Not for
    // dereferencing: the value is an identity, and the type says so.
    const void *parser_identity() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ─── The same expressions on dual numbers (issue #1330) ──────────────────────
//
// ExprTk compiled on bngsim::Dual (bngsim/dual.hpp), so that an expression the
// model evaluates gives its derivative along a seeded direction as well as its
// value. It compiles the text an ExprTkEvaluator compiled, as that evaluator
// cached it (preprocessed_expr), against a symbol table registered under the
// same keys, with the same built-ins: what it differentiates is what the
// interpreter computes. NetworkModel builds one on demand (model_dual.cpp).
//
// Nothing is shared with any other evaluator, as for ExprTkEvaluator, and one
// thread uses it at a time.
//
// A template over the dual it evaluates on, D, for the two there are: a Dual
// (ExprTkDualEvaluator), and a LeadDual, which holds a leading term as well
// (ExprTkLeadDualEvaluator, issue #2279).
template <class D> class BasicExprTkDualEvaluator {
  public:
    BasicExprTkDualEvaluator();
    ~BasicExprTkDualEvaluator();
    BasicExprTkDualEvaluator(const BasicExprTkDualEvaluator &) = delete;
    BasicExprTkDualEvaluator &operator=(const BasicExprTkDualEvaluator &) = delete;

    // Bind `name` to `addr`, under the key ExprTkEvaluator::try_define_variable
    // registers it with. False where that key is taken or no symbol, as there.
    bool try_define_variable(const std::string &name, D *addr);

    // A zero-argument function, as ExprTkEvaluator::define_function registers
    // a table's `tfun_<name>`. False where the name is taken.
    bool define_function(const std::string &name, std::function<D()> fn);

    // Compile text an ExprTkEvaluator preprocessed. Throws std::runtime_error
    // where it does not compile here (a name this evaluator was not given).
    int compile_preprocessed(const std::string &preprocessed_expr);

    D evaluate(int expr_id);

    // time() reads this, with the derivative it holds.
    void set_time_ptr(D *time_addr);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The members, for each of the two: specializations, defined in expression.cpp
// as ordinary functions (see there for why they are not instantiated).
#define BNGSIM_DUAL_EVALUATOR(D)                                                                   \
    template <> BasicExprTkDualEvaluator<D>::BasicExprTkDualEvaluator();                           \
    template <> BasicExprTkDualEvaluator<D>::~BasicExprTkDualEvaluator();                          \
    template <>                                                                                    \
    bool BasicExprTkDualEvaluator<D>::try_define_variable(const std::string &name, D *addr);       \
    template <>                                                                                    \
    bool BasicExprTkDualEvaluator<D>::define_function(const std::string &name,                     \
                                                      std::function<D()> fn);                      \
    template <>                                                                                    \
    int BasicExprTkDualEvaluator<D>::compile_preprocessed(const std::string &preprocessed_expr);   \
    template <> D BasicExprTkDualEvaluator<D>::evaluate(int expr_id);                              \
    template <> void BasicExprTkDualEvaluator<D>::set_time_ptr(D *time_addr);
BNGSIM_DUAL_EVALUATOR(Dual)
BNGSIM_DUAL_EVALUATOR(LeadDual)
#undef BNGSIM_DUAL_EVALUATOR
using ExprTkDualEvaluator = BasicExprTkDualEvaluator<Dual>;
using ExprTkLeadDualEvaluator = BasicExprTkDualEvaluator<LeadDual>;

// ─── Reserved names introspection ────────────────────────────────────────────
struct ReservedNames {
    std::vector<std::string> constants;
    std::vector<std::string> functions;
};

ReservedNames reserved_names();

} // namespace bngsim
