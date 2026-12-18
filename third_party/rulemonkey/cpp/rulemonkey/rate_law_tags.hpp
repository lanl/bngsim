#pragma once

// Which tags a local rate law reads, and the rate law taken apart into one
// factor per reactant pattern (issue #183).
//
// BNG2 reads each tag of a rule's rate law where the tag sits: an observable
// applied to a molecule tag counts at that molecule, one applied to a
// pattern tag over the reactant's complex (Observable::evaluate).  A rate law
// may read several tags -- `fA(x)*fB(y)`, which BNG2 writes as one Function
// of two arguments, a user function `fAB(x,y)`, a FunctionProduct factor
// `hAB(x,y)` -- and BNG2 binds each where it sits.  It binds a called
// function's arguments by position, each in the called function's own
// list, where it hides a name an enclosing list binds
// (Function::evaluate_local, BioNetGen 2.9.6): inside a rate law of the
// tags x and y, `fx(y)` for `fx(x)` reads y.  These routines bind the same
// way.  BioNetGen 2.9.5 and earlier kept a binding a call on the way had
// made, so `fx(y)` read x (RuleWorld/bionetgen#376).
//
// RM prices a local rate law as one factor per reactant pattern, read at one
// molecule or complex of that pattern's match: a unimolecular rule's
// propensity is the sum of its factor over the matches, a bimolecular one's
// the product of its two factors' sums (NFsim's DOR and DOR2).  So a rate law
// that reads tags in two places runs right only when it is a product of one
// factor per place, each place in a reactant pattern of its own.  The loader
// uses these routines to find the places each part of a rate law reads, take
// it apart into such factors where it is a product of them, and refuse it
// where it is not.

#include "expr_eval.hpp"
#include "model.hpp"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace rulemonkey {

// What one tag of a rule's rate law names: a molecule of a reactant pattern
// or, for a pattern tag, the reactant pattern itself.
struct TagTarget {
  int pattern = -1;  // the reactant pattern, 0-based; -1 for nothing
  int molecule = -1; // the molecule's offset in Rule::reactant_pattern; -1 for a pattern tag

  bool operator==(const TagTarget& o) const {
    return pattern == o.pattern && molecule == o.molecule;
  }
  bool operator!=(const TagTarget& o) const { return !(*this == o); }
  bool operator<(const TagTarget& o) const {
    return std::tie(pattern, molecule) < std::tie(o.pattern, o.molecule);
  }
};

// A call of a function as a rate law makes it: <RateLaw type="Function"> is
// one, a FunctionProduct two, each with its list of Arguments.  `args` maps
// an Argument's id, which is the function's own name for that argument, to
// what its value names.  An Argument whose value names nothing is left out.
struct TaggedCall {
  std::string function;
  std::map<std::string, TagTarget> args;
};

// The places `call` reads: those of its arguments its function applies an
// observable to, directly or through the local functions it calls, each
// binding its arguments as BNG2 does.  An argument the function never
// applies an observable to is not read, and nor is a name a function
// applies an observable to that is not one of its own arguments, since RM
// evaluates that observable system-wide (expr::classify_by_tag_application).
std::set<TagTarget> tags_read(const Model& model, const TaggedCall& call);

// An observable a function `call` reaches applies to one of that function's
// own arguments where the argument names no place: it was passed a number,
// a parameter or another expression, which BNG2 reads as an index into its
// species list; or nothing binds it, for which BNG2 stops; or it is bound
// to a name that names none where it is read.  RM has no place to read the
// observable at.  `read` is the call as the function writes it, `SA(x)`,
// and `function` that function's name (empty for the rate law's own call).
struct UntaggedRead {
  std::string read;
  std::string function;
};

// The first such read in `call`, in the order tags_read walks it.
std::optional<UntaggedRead> untagged_read(const Model& model, const TaggedCall& call);

// A rate law -- the product of `calls` -- taken apart into one factor per
// place it reads.
struct RateLawFactors {
  struct Factor {
    TagTarget target; // the one place the factor reads; pattern -1 when no part reads any
    std::string tag;  // the rule's name for that place, the Argument id that binds it
    // The parts whose product is the factor, each as the function it comes
    // from writes it, with every argument of that function naming `target`
    // renamed `tag`.  A part that reads no place goes on the first factor,
    // and so does a -1 where the signs written on the parts' operands do
    // not cancel.
    std::vector<expr::ProductFactor> parts;
  };
  std::vector<Factor> factors; // by place, so by reactant pattern

  // When the rate law cannot be taken apart into one factor per place: the
  // two places that would have to share a factor, the rule's names for
  // them, and, if it is one part that reads both, that part's text, as the
  // function it is in writes it, and that function's name (empty for the
  // rate law's own call).
  bool separable = true;
  TagTarget first, second;
  std::string first_tag, second_tag;
  std::string unseparable_part;
  std::string unseparable_function;
};

// The rate law that multiplies `calls` together, taken apart at its `*` and
// `/`, and inside the local functions it calls where a part reads two
// places, down to parts that are no product and read one place at most, the
// parts then grouped by place.  A unary minus written on an operand is taken
// off it, so a sign written on each of two operands makes neither factor
// negative; a factor negative by its value stays negative.  It is separable
// when every part reads one place at most and no two places it reads lie in
// one reactant pattern.
RateLawFactors factor_rate_law(const Model& model, const std::vector<TaggedCall>& calls);

} // namespace rulemonkey
