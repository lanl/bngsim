#include "rate_law_tags.hpp"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <utility>

namespace rulemonkey {

namespace {

// Deeper than any chain of local functions a model writes.
constexpr std::size_t kMaxDepth = 64;

// The local functions whose expressions are being read, outermost first.  A
// function already on the path calls itself, which the engine refuses at
// init (BNG2 refuses it in the model); it is not read again, since reading a
// function that calls itself twice again and again would take 2^depth
// steps.
using CallPath = std::vector<std::string>;

// `gf` read from `path`: neither too deep nor a function on the path.
bool enters(const CallPath& path, const GlobalFunction& gf) {
  return path.size() < kMaxDepth && std::find(path.begin(), path.end(), gf.name) == path.end();
}

// What a name a call on the way bound stands for: a place; another name,
// which BNG2 looks up again where the argument is read (see callee_scope);
// or, with neither, a value that is not a tag (a number, a parameter, an
// expression).
struct Binding {
  std::optional<TagTarget> place;
  std::string alias;
};

// Where a function's expression is read, what its names mean.  `names` holds
// every name a call on the way there bound.  `own` holds the function's own
// arguments: RM evaluates an observable at a tag only where it is applied to
// one of them (expr::classify_by_tag_application), so only those read a
// place.
struct Scope {
  std::map<std::string, Binding> names;
  std::set<std::string> own;

  // The place `n` names read here.  A name bound to another name reads that
  // one, looked up here too, as BNG2 evaluates the name it kept in the list
  // of the function that reads it.  A name bound in a circle names none.
  std::optional<TagTarget> place_of(std::string n) const {
    for (std::size_t hop = 0; hop <= names.size(); ++hop) {
      auto const it = names.find(n);
      if (it == names.end())
        return std::nullopt;
      if (it->second.alias.empty())
        return it->second.place;
      n = it->second.alias;
    }
    return std::nullopt;
  }

  // The function's own arguments that name a place, with that place.
  std::map<std::string, TagTarget> places() const {
    std::map<std::string, TagTarget> out;
    for (const auto& n : own)
      if (auto const t = place_of(n))
        out[n] = *t;
    return out;
  }
};

bool is_name(const std::string& s) {
  auto const alpha = [](char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; };
  auto const alnum = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
  return !s.empty() && (alpha(s[0]) || s[0] == '_') &&
         std::all_of(s.begin(), s.end(), [&](char c) { return alnum(c) || c == '_'; });
}

const GlobalFunction* local_function(const Model& model, const std::string& name) {
  auto const it = model.function_index.find(name);
  if (it == model.function_index.end())
    return nullptr;
  const GlobalFunction& gf = model.functions[it->second];
  return gf.is_local() ? &gf : nullptr;
}

// The scope `gf`'s expression is read in when `scope` calls it with `args`.
// BNG2 (Function::evaluate_local) makes a child of the caller's ParamList and
// sets each argument there by position, in the child alone, so an argument
// hides a name an enclosing list binds: `fx(x)*fx(y)` read inside a rate law
// of the tags x and y reads fx at x, then at y.  BioNetGen 2.9.5 and earlier
// looked the name up through every enclosing list first and kept a binding a
// call on the way had made, so they read fx at x both times
// (RuleWorld/bionetgen#376, fixed in 2.9.6).  An argument the call does not
// pass is not set at all, in either release, so its name still reads what an
// enclosing list binds: BNG2 takes `fa()` for `fa(x)`, declared after the
// function that calls it, and inside a rate law of the tag x reads fa at x.
// A name passed that no enclosing list binds, such as an argument of the
// caller that its own caller did not pass, is set as the name itself, and
// BNG2 looks it up where the argument is read: `F1()` with `F1(p,x) =
// F2(x,p)` sets F2's x to the name p, which is F2's own p, the place F1's x
// names.  A number, a parameter or another expression names no place.
Scope callee_scope(const Model& model, const GlobalFunction& gf,
                   const std::vector<std::string>& args, const Scope& scope) {
  Scope sub;
  sub.names = scope.names;
  for (std::size_t k = 0; k < gf.argument_names.size(); ++k) {
    const std::string& name = gf.argument_names[k];
    sub.own.insert(name);
    if (k >= args.size())
      continue;
    Binding value;
    const std::string& arg = args[k];
    if (auto const it = scope.names.find(arg); it != scope.names.end())
      value = it->second;
    else if (is_name(arg) && model.parameters.count(arg) == 0U &&
             model.observable_index.count(arg) == 0U && model.function_index.count(arg) == 0U)
      value.alias = arg;
    sub.names[name] = value;
  }
  return sub;
}

void collect_reads(const Model& model, const std::string& text, const Scope& scope, CallPath& path,
                   std::set<TagTarget>& out) {
  auto const places = scope.places();
  for (const auto& call : expr::calls_in(text)) {
    if (model.observable_index.count(call.name) != 0U) {
      for (const auto& a : call.args) {
        auto const it = places.find(a);
        if (it != places.end())
          out.insert(it->second);
      }
    } else if (const GlobalFunction* gf = local_function(model, call.name);
               gf != nullptr && enters(path, *gf)) {
      path.push_back(gf->name);
      collect_reads(model, gf->expression_text, callee_scope(model, *gf, call.args, scope), path,
                    out);
      path.pop_back();
    }
  }
}

std::set<TagTarget> reads(const Model& model, const std::string& text, const Scope& scope,
                          CallPath& path) {
  std::set<TagTarget> out;
  collect_reads(model, text, scope, path, out);
  return out;
}

// The first observable `text` applies to an argument of the function it is
// in that names no place, as untagged_read gives it.
void find_untagged(const Model& model, const std::string& text, const Scope& scope, CallPath& path,
                   std::optional<UntaggedRead>& found) {
  auto const places = scope.places();
  for (const auto& call : expr::calls_in(text)) {
    if (found)
      return;
    if (model.observable_index.count(call.name) != 0U) {
      for (const auto& a : call.args)
        if (scope.own.count(a) != 0U && places.count(a) == 0U) {
          found = UntaggedRead{call.name + "(" + a + ")", path.empty() ? "" : path.back()};
          return;
        }
    } else if (const GlobalFunction* gf = local_function(model, call.name);
               gf != nullptr && enters(path, *gf)) {
      path.push_back(gf->name);
      find_untagged(model, gf->expression_text, callee_scope(model, *gf, call.args, scope), path,
                    found);
      path.pop_back();
    }
  }
}

// The scope a rate law's call is read in, and its text: `F(a,b)` for F of
// the arguments a and b, which BNG2 lists by those names.
std::pair<Scope, std::string> top_level(const Model& model, const TaggedCall& call) {
  Scope scope;
  for (const auto& [name, target] : call.args) {
    scope.names[name] = Binding{target, {}};
    scope.own.insert(name);
  }
  std::string text = call.function + "(";
  auto const it = model.function_index.find(call.function);
  if (it != model.function_index.end()) {
    const auto& names = model.functions[it->second].argument_names;
    for (std::size_t k = 0; k < names.size(); ++k)
      text += (k > 0 ? "," : "") + names[k];
  }
  return {std::move(scope), text + ")"};
}

struct Part {
  std::string text;
  bool divides = false;
  std::map<std::string, TagTarget> places; // own arguments naming a place
  std::set<TagTarget> reads;
};

class Splitter {
public:
  Splitter(const Model& model, std::map<TagTarget, std::string> rule_names, RateLawFactors& out)
      : model_(&model), rule_names_(std::move(rule_names)), out_(&out) {}

  // Take `text`, the expression of `function` or, where that is empty, the
  // rate law's own call, apart at its `*` and `/`, and inside the local
  // functions it calls where one part reads two places, down to parts that
  // are not a product and read one place at most.  False, with `out_` saying
  // why, when a part that reads two cannot be taken apart.
  bool split(const std::string& text, const Scope& scope, bool divides,
             const std::string& function) {
    std::string t = text;
    // A sign written on an operand is the rate law's, not the factor's: a
    // law that is not negative may have negative operands, `-k*f(x)*-g(y)`.
    while (auto inner = expr::negated(t)) {
      t = *inner;
      negative = !negative;
    }
    auto const factors = expr::split_product(t);
    if (factors.size() > 1)
      return std::all_of(factors.begin(), factors.end(), [&](const expr::ProductFactor& f) {
        return split(f.text, scope, divides != f.divides, function);
      });
    std::set<TagTarget> r = reads(*model_, t, scope, path_);
    if (r.size() <= 1) {
      parts.push_back({t, divides, scope.places(), std::move(r)});
      return true;
    }
    if (auto const call = expr::whole_call(t)) {
      if (const GlobalFunction* gf = local_function(*model_, call->name);
          gf != nullptr && enters(path_, *gf)) {
        path_.push_back(gf->name);
        bool const ok = split(gf->expression_text, callee_scope(*model_, *gf, call->args, scope),
                              divides, gf->name);
        path_.pop_back();
        return ok;
      }
    }
    auto it = r.begin();
    out_->separable = false;
    out_->first = *it;
    out_->second = *++it;
    out_->first_tag = rule_name(out_->first);
    out_->second_tag = rule_name(out_->second);
    out_->unseparable_part = factors.front().text;
    out_->unseparable_function = function;
    return false;
  }

  // The rule's name for `t`: the id of the Argument that binds it.
  std::string rule_name(const TagTarget& t) const {
    auto const it = rule_names_.find(t);
    return it == rule_names_.end() ? "?" : it->second;
  }

  std::vector<Part> parts;
  bool negative = false;

private:
  CallPath path_;
  const Model* model_;
  std::map<TagTarget, std::string> rule_names_;
  RateLawFactors* out_;
};

} // namespace

std::set<TagTarget> tags_read(const Model& model, const TaggedCall& call) {
  auto const [scope, text] = top_level(model, call);
  CallPath path;
  return reads(model, text, scope, path);
}

std::optional<UntaggedRead> untagged_read(const Model& model, const TaggedCall& call) {
  auto const [scope, text] = top_level(model, call);
  CallPath path;
  std::optional<UntaggedRead> found;
  find_untagged(model, text, scope, path, found);
  return found;
}

RateLawFactors factor_rate_law(const Model& model, const std::vector<TaggedCall>& calls) {
  RateLawFactors out;
  // Each place by the first name the rate law's Arguments give it.
  std::map<TagTarget, std::string> rule_names;
  for (const auto& call : calls)
    for (const auto& [name, target] : call.args)
      rule_names.emplace(target, name);
  Splitter splitter(model, rule_names, out);
  for (const auto& call : calls) {
    auto const [scope, text] = top_level(model, call);
    if (!splitter.split(text, scope, false, ""))
      return out;
  }

  // One factor per place, in place order, named as the rule names the place.
  std::map<TagTarget, std::size_t> factor_of;
  for (const auto& p : splitter.parts)
    for (const auto& t : p.reads)
      factor_of.emplace(t, 0);
  for (const auto& entry : factor_of) {
    RateLawFactors::Factor f;
    f.target = entry.first;
    f.tag = splitter.rule_name(entry.first);
    out.factors.push_back(std::move(f));
  }
  for (std::size_t i = 0; i < out.factors.size(); ++i) {
    factor_of[out.factors[i].target] = i;
    if (i > 0 && out.factors[i].target.pattern == out.factors[i - 1].target.pattern) {
      out.separable = false;
      out.first = out.factors[i - 1].target;
      out.second = out.factors[i].target;
      out.first_tag = out.factors[i - 1].tag;
      out.second_tag = out.factors[i].tag;
      out.factors.clear();
      return out;
    }
  }
  if (out.factors.empty()) {
    // No part reads a place: one factor, of the first name the rate law has.
    RateLawFactors::Factor f;
    if (!rule_names.empty())
      f.tag = rule_names.begin()->second;
    out.factors.push_back(std::move(f));
  }

  // Each part on its place's factor, with the names its function gives that
  // place written as the factor's.  Only the arguments of observables and
  // local functions name a place; the arguments of a built-in are
  // expressions.
  auto const names_places = [&model](const std::string& name) {
    return model.observable_index.count(name) != 0U || local_function(model, name) != nullptr;
  };
  for (const auto& p : splitter.parts) {
    RateLawFactors::Factor& f = out.factors[p.reads.empty() ? 0 : factor_of.at(*p.reads.begin())];
    std::unordered_map<std::string, std::string> rename;
    for (const auto& [name, t] : p.places)
      if (t == f.target && name != f.tag)
        rename[name] = f.tag;
    f.parts.push_back(
        {rename.empty() ? p.text : expr::rename_call_args(p.text, names_places, rename),
         p.divides});
  }
  if (splitter.negative)
    out.factors.front().parts.push_back({"-1", false});
  return out;
}

} // namespace rulemonkey
