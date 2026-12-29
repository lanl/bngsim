#include "rulemonkey/simulator.hpp"

#include "c_number.hpp"
#include "energy_expand.hpp"
#include "engine.hpp"
#include "ensemble.hpp"
#include "expr_eval.hpp"
#include "model.hpp"
#include "pattern_parser.hpp"
#include "rate_law_tags.hpp"
#include "table_function.hpp"

#include "bngsim/expression.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rulemonkey {

// ===========================================================================
// String helpers
// ===========================================================================

namespace {

std::string trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])))
    ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
    --b;
  return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

// ===========================================================================
// XML parser
// ===========================================================================

// Append the UTF-8 encoding of a Unicode code point to `out`.  Used by
// decode_xml_entities for `&#NNN;` and `&#xHH;` numeric character refs.
// Throws on values outside the valid Unicode range or on surrogate halves.
void append_utf8(std::string& out, uint32_t cp) {
  if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
    throw std::runtime_error("XML: numeric entity out of range or surrogate half: U+" +
                             std::to_string(cp));
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

std::string decode_xml_entities(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  size_t i = 0;
  while (i < input.size()) {
    if (input[i] != '&') {
      out.push_back(input[i]);
      ++i;
      continue;
    }
    auto sc = input.find(';', i + 1);
    if (sc == std::string_view::npos)
      throw std::runtime_error("XML: unterminated entity");
    auto ent = input.substr(i + 1, sc - i - 1);
    if (ent == "amp")
      out.push_back('&');
    else if (ent == "lt")
      out.push_back('<');
    else if (ent == "gt")
      out.push_back('>');
    else if (ent == "apos")
      out.push_back('\'');
    else if (ent == "quot")
      out.push_back('"');
    else if (!ent.empty() && ent[0] == '#') {
      // Numeric character reference: &#NNN; (decimal) or &#xHH; (hex).
      // BNG2 doesn't currently emit these, but third-party XML
      // pipelines do (e.g. SBML output from non-BNG tools), so the
      // parser may as well handle them rather than throwing.
      if (ent.size() < 2)
        throw std::runtime_error("XML: empty numeric entity '&;'");
      uint32_t cp = 0;
      bool const hex = (ent[1] == 'x' || ent[1] == 'X');
      auto digits = ent.substr(hex ? 2 : 1);
      if (digits.empty())
        throw std::runtime_error("XML: empty numeric entity '&" + std::string(ent) + ";'");
      for (char const c : digits) {
        uint32_t d = 0;
        if (c >= '0' && c <= '9')
          d = static_cast<uint32_t>(c - '0');
        else if (hex && c >= 'a' && c <= 'f')
          d = 10 + static_cast<uint32_t>(c - 'a');
        else if (hex && c >= 'A' && c <= 'F')
          d = 10 + static_cast<uint32_t>(c - 'A');
        else
          throw std::runtime_error("XML: malformed numeric entity '&" + std::string(ent) + ";'");
        // Multiply-and-add with overflow guard so a pathological 32-digit
        // hex entity can't silently wrap.
        uint64_t const next = (static_cast<uint64_t>(cp) * (hex ? 16ULL : 10ULL)) + d;
        if (next > 0x10FFFF)
          throw std::runtime_error("XML: numeric entity out of Unicode range: '&" +
                                   std::string(ent) + ";'");
        cp = static_cast<uint32_t>(next);
      }
      append_utf8(out, cp);
    } else
      throw std::runtime_error("XML: unsupported entity '&" + std::string(ent) + ";'");
    i = sc + 1;
  }
  return out;
}

struct XmlNode {
  std::string name;
  std::unordered_map<std::string, std::string> attributes;
  std::vector<XmlNode> children;
  std::string text;
};

class XmlParser {
public:
  explicit XmlParser(std::string src) : src_(std::move(src)) {}

  XmlNode parse_document() {
    skip_prolog();
    if (done())
      fail("empty document");
    auto root = parse_element();
    skip_prolog();
    if (!done())
      fail("trailing content");
    return root;
  }

private:
  bool done() const { return pos_ >= src_.size(); }
  bool starts_with(std::string_view sv) const {
    return pos_ + sv.size() <= src_.size() && std::string_view(src_).substr(pos_, sv.size()) == sv;
  }
  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error("XML parse error: " + msg + " (offset " + std::to_string(pos_) + ")");
  }
  void skip_ws() {
    while (!done() && std::isspace(static_cast<unsigned char>(src_[pos_])))
      ++pos_;
  }
  void skip_pi() {
    auto e = src_.find("?>", pos_ + 2);
    if (e == std::string::npos)
      fail("unterminated PI");
    pos_ = e + 2;
  }
  void skip_comment() {
    auto e = src_.find("-->", pos_ + 4);
    if (e == std::string::npos)
      fail("unterminated comment");
    pos_ = e + 3;
  }
  void skip_doctype() {
    auto e = src_.find('>', pos_ + 2);
    if (e == std::string::npos)
      fail("unterminated DOCTYPE");
    pos_ = e + 1;
  }
  void skip_prolog() {
    for (;;) {
      skip_ws();
      if (starts_with("<?")) {
        skip_pi();
        continue;
      }
      if (starts_with("<!--")) {
        skip_comment();
        continue;
      }
      if (starts_with("<!DOCTYPE")) {
        skip_doctype();
        continue;
      }
      break;
    }
  }
  static bool is_name_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_' || c == ':';
  }
  static bool is_name_char(char c) {
    return is_name_start(c) || std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '.';
  }
  std::string parse_name() {
    if (done() || !is_name_start(src_[pos_]))
      fail("expected name");
    auto s = pos_++;
    while (!done() && is_name_char(src_[pos_]))
      ++pos_;
    return src_.substr(s, pos_ - s);
  }
  std::string parse_attr_val() {
    if (done())
      fail("expected attribute value");
    char const q = src_[pos_];
    if (q != '"' && q != '\'')
      fail("attribute value must be quoted");
    ++pos_;
    auto s = pos_;
    while (!done() && src_[pos_] != q)
      ++pos_;
    if (done())
      fail("unterminated attribute value");
    auto raw = src_.substr(s, pos_ - s);
    ++pos_;
    return decode_xml_entities(raw);
  }
  std::string parse_text() {
    auto s = pos_;
    while (!done() && src_[pos_] != '<')
      ++pos_;
    return decode_xml_entities(std::string_view(src_).substr(s, pos_ - s));
  }
  std::string parse_cdata() {
    pos_ += 9; // skip <![CDATA[
    auto e = src_.find("]]>", pos_);
    if (e == std::string::npos)
      fail("unterminated CDATA");
    auto val = src_.substr(pos_, e - pos_);
    pos_ = e + 3;
    return val;
  }

  XmlNode parse_element() {
    if (done() || src_[pos_] != '<')
      fail("expected '<'");
    ++pos_;
    XmlNode nd;
    nd.name = parse_name();
    for (;;) {
      skip_ws();
      if (done())
        fail("unterminated tag '" + nd.name + "'");
      if (starts_with("/>")) {
        pos_ += 2;
        return nd;
      }
      if (src_[pos_] == '>') {
        ++pos_;
        break;
      }
      auto an = parse_name();
      skip_ws();
      if (done() || src_[pos_] != '=')
        fail("expected '=' after attr");
      ++pos_;
      skip_ws();
      nd.attributes[an] = parse_attr_val();
    }
    for (;;) {
      if (done())
        fail("unterminated element '" + nd.name + "'");
      if (starts_with("</")) {
        pos_ += 2;
        auto en = parse_name();
        skip_ws();
        if (done() || src_[pos_] != '>')
          fail("expected '>'");
        ++pos_;
        if (en != nd.name)
          fail("mismatched tag: expected </" + nd.name + "> got </" + en + ">");
        nd.text = trim(nd.text);
        return nd;
      }
      if (starts_with("<!--")) {
        skip_comment();
        continue;
      }
      if (starts_with("<?")) {
        skip_pi();
        continue;
      }
      if (starts_with("<![CDATA[")) {
        nd.text += parse_cdata();
        continue;
      }
      if (src_[pos_] == '<') {
        nd.children.push_back(parse_element());
        continue;
      }
      nd.text += parse_text();
    }
  }

  std::string src_;
  size_t pos_ = 0;
};

// XML helpers
const XmlNode* find_child(const XmlNode& p, const std::string& name) {
  for (auto& c : p.children)
    if (c.name == name)
      return &c;
  return nullptr;
}
std::string need_attr(const XmlNode& n, const std::string& a) {
  auto it = n.attributes.find(a);
  if (it == n.attributes.end() || it->second.empty())
    throw std::runtime_error("XML: missing attr '" + a + "' on <" + n.name + ">");
  return it->second;
}
std::string opt_attr(const XmlNode& n, const std::string& a) {
  auto it = n.attributes.find(a);
  return (it != n.attributes.end()) ? it->second : std::string{};
}

// Forward declaration for unsupported-feature scanner (defined below load_model)
std::vector<UnsupportedFeature> scan_unsupported(const XmlNode& model_node);

// ===========================================================================
// BNG XML → Model parsing
// ===========================================================================

// Resolve a parameter-derived numeric expression against an ExprTk
// evaluator, memoizing the compiled-expression id.
//
// `s` is the symbolic source captured from XML.  `ev` must already have
// every parameter the expression can reference bound as a variable
// (see Impl::build_param_evaluator and load_model's parameter loop).
// `id_cache` maps the raw expression string to its compiled id, so a
// caller re-resolving the same expression (parameter cascade,
// apply_overrides) pays the ExprTk compile cost only once.
//
// Compiled expressions are immutable; only the bound parameter values
// change.  set_param mutates those values but does NOT invalidate the
// cache — re-evaluating a compiled id picks up the new values.
//
// Throws std::runtime_error if `ev.compile()` rejects `s` (genuine
// syntax error / unknown identifier), or if `s` holds a number it would take
// for a product (expr::refuse_bng2_numbers).  load_model refuses a parameter
// value that does, and the set_param cascade an override that reaches one
// (Impl::cascade_overrides).
int compile_cached(const std::string& s, bngsim::ExprTkEvaluator& ev,
                   std::unordered_map<std::string, int>& id_cache) {
  auto it = id_cache.find(s);
  if (it != id_cache.end())
    return it->second;
  expr::refuse_bng2_numbers(s);
  int const id = ev.compile(s);
  id_cache.emplace(s, id);
  return id;
}

double resolve_cached(const std::string& s, bngsim::ExprTkEvaluator& ev,
                      std::unordered_map<std::string, int>& id_cache) {
  if (s.empty())
    return 0.0;
  return ev.evaluate(compile_cached(s, ev, id_cache));
}

// Whether `value`, a value the loader resolves, reads the clock (issue #204).
// The loader resolves a parameter's value, a seed amount, an energy pattern's
// energy and an Ele, MM or Arrhenius rate constant once, in an evaluator with
// no clock, where time() reads 0; the set_param cascade resolves them, and a
// parameter's `expr`, the same way.  So a value that read time() ran as its
// value at t = 0 for the whole run, without a word.  BNG2.pl refuses time()
// in a parameter and written into a rate law: a rate that changes with time
// is a function, which BNG2 writes as a Function rate law and the run
// evaluates on the clock.  The loader refuses such a value with
// clock_read_error.
//
// The load evaluator does not register `t`, so a bare `t` is the clock only
// in a rate law, never here.  A bare `time` is ExprTk's zero-argument
// built-in unless a parameter takes the name (expr::reads_clock).
bool reads_load_clock(const std::string& value, const Model& model) {
  bool const bare_time_is_clock = model.parameters.count("time") == 0;
  return expr::reads_clock(value, /*bare_t_is_clock=*/false, bare_time_is_clock);
}

// The refusal of `value`, which the XML gives `subject`, for reading the
// clock (reads_load_clock).
std::runtime_error clock_read_error(const std::string& subject, const std::string& value) {
  std::string msg = subject;
  msg += " (";
  msg += value;
  msg += ") reads time(), but RuleMonkey fixes this value when it loads the model, as if time() "
         "were 0: to make a rate change with time, write it as a function, such as "
         "f() = k*(1+time())";
  return std::runtime_error(msg);
}

// `text`, which the XML gives `subject`, for the evaluator to read as BNG2
// means it, or refused where that cannot be.  A negative number that it raises
// to a power is put in parentheses: BNG2 2.9.3 writes (-2)^k as `-2^k`, which
// the evaluator reads as -(2^k) (issue #261).  A number such as `1D3`, which
// the evaluator reads as 1*D3, is refused.  Only a function's body and an
// energy pattern's energy reach RuleMonkey as such a text: BNG2 makes
// parameters of rate constants and seed amounts, whose `value` is a number.
std::string evaluator_text(const std::string& subject, const std::string& text) {
  try {
    expr::refuse_bng2_numbers(text);
    return expr::respell_negative_bases(text);
  } catch (const std::runtime_error& e) {
    std::string msg = subject;
    msg += " (";
    msg += text;
    msg += ") cannot be evaluated: ";
    msg += e.what();
    throw std::runtime_error(msg);
  }
}

// Whether a parameter resolution pass left a value where it was.  NaN never
// equals itself, so with `!=` a parameter that resolves to NaN (`sqrt(k)` at
// k < 0) counted as moved on every pass: the fixed-point loops ran to their
// cap and reported a dependency cycle that wasn't there (issue #146).
bool same_parameter_value(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

// Whether `a` is within `tolerance` of `b`, relative to `b`.  Nothing is near
// an infinity but itself, and nothing is near NaN.
bool near_parameter_value(double a, double b, double tolerance) {
  return a == b || (std::isfinite(b) && std::abs(a - b) <= tolerance * std::abs(b));
}

// The value of a `<Parameter value=>` that spells NaN or an infinity, or
// nullopt.  BNG2.pl writes a parameter that evaluates to one as Perl prints
// it: `k^0.5` at k = -1 as value="NaN", `10^400` as value="Inf".  ExprTk
// reads those as undefined symbols, so RuleMonkey loaded them as 0 with a
// "could not be resolved" warning (issue #146).  Older Perls print "nan"
// and "inf", so case is ignored.
std::optional<double> nonfinite_literal(std::string_view s) {
  bool negative = false;
  if (!s.empty() && (s.front() == '-' || s.front() == '+')) {
    negative = s.front() == '-';
    s.remove_prefix(1);
  }
  auto const is = [&](std::string_view word) {
    return s.size() == word.size() &&
           std::equal(s.begin(), s.end(), word.begin(), [](char a, char b) {
             return std::tolower(static_cast<unsigned char>(a)) == b;
           });
  };
  if (is("nan"))
    return std::numeric_limits<double>::quiet_NaN();
  if (is("inf") || is("infinity"))
    return negative ? -std::numeric_limits<double>::infinity()
                    : std::numeric_limits<double>::infinity();
  return std::nullopt;
}

// Refuse a model whose parameters include one that evaluates to NaN (issue
// #146), naming the first and what produced it: "set to NaN" for an
// override, else the `expr` attribute where there is one (the model's own
// expression; BNG2 writes `value` as the number it collapses to), and the
// `value` attribute otherwise.  A NaN parameter is a malformed model.
// BNG2.pl refuses one it can catch (`d sqrt(k)` at k = -1: "Can't take
// sqrt of -1"; a division by zero), and NFsim 2.0.1 refuses the XML BNG2.pl
// writes for the rest (`k^0.5` at k = -1, written value="NaN").  The
// parameter loops used to report one as "a dependency cycle is likely".
void refuse_nan_parameters(const Model& model,
                           const std::unordered_map<std::string, double>& overrides) {
  for (const auto& name : model.parameter_names_ordered) {
    auto const pit = model.parameters.find(name);
    if (pit == model.parameters.end() || !std::isnan(pit->second))
      continue;
    std::string source = "set to NaN";
    if (overrides.count(name) == 0) {
      auto const eit = model.parameter_expr_attrs.find(name);
      auto const vit = model.parameter_value_attrs.find(name);
      if (eit != model.parameter_expr_attrs.end())
        source = eit->second;
      else if (vit != model.parameter_value_attrs.end())
        source = vit->second;
    }
    std::string msg = "parameter '";
    msg += name;
    msg += "' (";
    msg += source;
    msg += ") evaluates to NaN";
    throw std::runtime_error(msg);
  }
}

// How a load message names an element of the XML: "rule 'RR1'", with the
// element's name after it when it has one other than its id.
std::string xml_owner(const char* kind, const std::string& id, const std::string& name) {
  std::string out = kind;
  out += " '";
  out += id;
  out += '\'';
  if (!name.empty() && name != id) {
    out += " (";
    out += name;
    out += ')';
  }
  return out;
}

// Refuse a molecule of a seed species that names a component its type does
// not declare, or gives a component a state the type does not declare for it
// (issue #209).  Seeding used to drop either without a word, so the molecule
// was made in the component's first state, not in the one the XML gives.  A
// name the molecule repeats more often than its type declares it is refused
// too: the N-th `b` of the species is the N-th `b` of the type
// (seed_component_mapping), so an extra one has no component to be.  BNG2
// writes no such species.  `owner` names the species for the message, and
// `mol_xml_id` the molecule.
void check_seed_components(const MoleculeType& mtype, const SpeciesInitMol& sim,
                           const std::string& owner, const std::string& mol_xml_id) {
  auto const cmap = seed_component_mapping(sim, mtype);
  for (size_t i = 0; i < sim.comp_states.size(); ++i) {
    const auto& [cname, cstate] = sim.comp_states[i];
    std::string why;
    if (cmap[i] < 0) {
      int const declared = declared_components(mtype, cname);
      if (declared == 0) {
        why = "has a component '";
        why += cname;
        why += "', which molecule type '";
        why += mtype.name;
        why += "' does not declare";
      } else {
        int written = 0;
        for (const auto& cs : sim.comp_states)
          if (cs.first == cname)
            ++written;
        why = "has ";
        why += std::to_string(written);
        why += " components named '";
        why += cname;
        why += "', but molecule type '";
        why += mtype.name;
        why += "' declares ";
        why += std::to_string(declared);
      }
    } else if (!cstate.empty() && mtype.state_index(cmap[i], cstate) < 0) {
      const auto& allowed = mtype.components[cmap[i]].allowed_states;
      why = "gives component '";
      why += cname;
      why += "' the state '";
      why += cstate;
      why += "', but molecule type '";
      why += mtype.name;
      if (allowed.empty()) {
        why += "' declares no states for it";
      } else {
        why += "' declares only ";
        why += cname;
        for (const auto& s : allowed) {
          why += '~';
          why += s;
        }
      }
    }
    if (why.empty())
      continue;
    std::string msg = "XML: ";
    msg += owner;
    msg += ": molecule '";
    msg += mol_xml_id;
    msg += "' ";
    msg += why;
    throw std::runtime_error(msg);
  }
}

// The two ends of a <Bond> of a pattern or species, each as (molecule,
// component), from `ids`: the XML ids of that pattern's or species' own
// molecules (as (molecule, -1)) and components.  BNG2 names a bond's sites
// by the ids of two distinct components of its own pattern or species, so a
// site that names anything else, a molecule included, or a component bonded
// to itself, is malformed XML (issue #169), refused like a missing
// attribute.  The loader used to drop a bond whose site it could not find,
// so the pattern matched without it or the species was made without it,
// and to take a molecule's id as component -1.  `owner` names the pattern's
// or species' element for the message, and `holder` is what holds the ids:
// "pattern" or "species".
//
// `bonded` holds the ends of the pattern's or species' earlier bonds, and
// receives this one's.  A component one of them already bonds is refused
// as unsupported (issue #171): BNGL lets a component hold more than one
// bond (A(b!1!2)), and BNG2 writes it as two <Bond> on one site, but RM
// gives a component one bond, so the second used to overwrite the first
// without a word.  `component_text` names an end as BNGL, A(b), for that
// message.
std::array<std::pair<int, int>, 2>
bond_ends(const XmlNode& bn, const std::unordered_map<std::string, std::pair<int, int>>& ids,
          const std::string& owner, const char* holder, std::set<std::pair<int, int>>& bonded,
          const std::function<std::string(std::pair<int, int>)>& component_text) {
  std::string const s1 = need_attr(bn, "site1");
  std::string const s2 = need_attr(bn, "site2");
  auto refuse = [&](const std::string& attrs, const std::string& why) {
    std::string msg = "XML: ";
    msg += owner;
    msg += ": <Bond";
    if (auto id = opt_attr(bn, "id"); !id.empty()) {
      msg += " id=\"";
      msg += id;
      msg += '"';
    }
    msg += ' ';
    msg += attrs;
    msg += "> ";
    msg += why;
    return std::runtime_error(msg);
  };
  auto end = [&](const char* attr, const std::string& site) {
    auto const it = ids.find(site);
    if (it == ids.end() || it->second.second < 0) {
      std::string attrs = attr;
      attrs += "=\"";
      attrs += site;
      attrs += '"';
      std::string why = "names no component of its ";
      why += holder;
      throw refuse(attrs, why);
    }
    return it->second;
  };
  std::array<std::pair<int, int>, 2> const ends = {end("site1", s1), end("site2", s2)};
  if (ends[0] == ends[1]) {
    std::string attrs = "site1=\"";
    attrs += s1;
    attrs += "\" site2=\"";
    attrs += s2;
    attrs += '"';
    throw refuse(attrs, "bonds a component to itself");
  }
  for (int i = 0; i < 2; ++i) {
    if (bonded.count(ends[i]) == 0)
      continue;
    std::string attrs = i == 0 ? "site1=\"" : "site2=\"";
    attrs += i == 0 ? s1 : s2;
    attrs += '"';
    std::string why = "bonds ";
    why += component_text(ends[i]);
    why += ", which an earlier <Bond> of the ";
    why += holder;
    why += " already bonds: a component with more than one bond (A(b!1!2) in BNGL) is not "
           "supported";
    throw refuse(attrs, why);
  }
  bonded.insert(ends[0]);
  bonded.insert(ends[1]);
  return ends;
}

// Parse a pattern (reactant, product, observable, constraint or energy)
// from XML.  `id_to_flat` receives the ids of the pattern's molecules and
// components; its bonds resolve through them (see bond_ends).  `owner`
// names the element the pattern belongs to, for a message.
Pattern parse_pattern(const XmlNode& pat_node, const Model& model,
                      std::unordered_map<std::string, std::pair<int, int>>& id_to_flat,
                      const std::string& owner) {
  Pattern pat;

  // Molecules
  auto* mol_list = find_child(pat_node, "ListOfMolecules");
  if (mol_list) {
    for (auto& mn : mol_list->children) {
      if (mn.name != "Molecule")
        continue;
      PatternMolecule pm;
      pm.xml_id = need_attr(mn, "id");
      pm.type_name = need_attr(mn, "name");
      pm.type_index = model.mol_type_index(pm.type_name);
      if (pm.type_index < 0)
        throw std::runtime_error("XML: " + owner + ": molecule '" + pm.xml_id + "' is of type '" +
                                 pm.type_name + "', which the model does not declare");

      auto& mtype = model.molecule_types[pm.type_index];
      auto* comp_list = find_child(mn, "ListOfComponents");
      if (comp_list) {
        for (auto& cn : comp_list->children) {
          if (cn.name != "Component")
            continue;
          PatternComponent pc;
          pc.name = need_attr(cn, "name");
          pc.comp_type_index = mtype.pattern_component_index(pc.name);

          // State
          auto state = opt_attr(cn, "state");
          if (!state.empty()) {
            pc.required_state = state;
            if (pc.comp_type_index >= 0)
              pc.required_state_index = mtype.state_index(pc.comp_type_index, state);
          }

          // Bond constraint
          auto bonds = opt_attr(cn, "numberOfBonds");
          if (bonds == "0") {
            pc.bond_constraint = BondConstraint::Free;
          } else if (bonds == "+" || bonds == "?") {
            pc.bond_constraint = (bonds == "+") ? BondConstraint::Bound : BondConstraint::Wildcard;
          } else if (!bonds.empty()) {
            // Specific bond count — treat as Bound
            pc.bond_constraint = BondConstraint::Bound;
          }

          // Register xml_id -> flat index
          auto comp_id = opt_attr(cn, "id");
          if (!comp_id.empty()) {
            int const mol_idx = static_cast<int>(pat.molecules.size());
            int const comp_idx = static_cast<int>(pm.components.size());
            id_to_flat[comp_id] = {mol_idx, comp_idx};
          }

          pm.components.push_back(std::move(pc));
        }
      }

      // Register molecule xml_id
      id_to_flat[pm.xml_id] = {static_cast<int>(pat.molecules.size()), -1};

      pat.molecules.push_back(std::move(pm));
    }
  }

  // Bonds
  auto* bond_list = find_child(pat_node, "ListOfBonds");
  if (bond_list) {
    std::set<std::pair<int, int>> bonded;
    auto const component_text = [&](std::pair<int, int> end) {
      const auto& pm = pat.molecules[end.first];
      return pm.type_name + "(" + pm.components[end.second].name + ")";
    };
    for (auto& bn : bond_list->children) {
      if (bn.name != "Bond")
        continue;
      auto const [e1, e2] = bond_ends(bn, id_to_flat, owner, "pattern", bonded, component_text);
      PatternBond pb;
      pb.comp_flat_a = pat.flat_index(e1.first, e1.second);
      pb.comp_flat_b = pat.flat_index(e2.first, e2.second);
      pat.bonds.push_back(pb);

      // Mark components as BoundTo
      auto& c1 = pat.molecules[e1.first].components[e1.second];
      auto& c2 = pat.molecules[e2.first].components[e2.second];
      int const label = static_cast<int>(pat.bonds.size()) - 1;
      c1.bond_constraint = BondConstraint::BoundTo;
      c1.bond_label = label;
      c2.bond_constraint = BondConstraint::BoundTo;
      c2.bond_label = label;
    }
  }

  return pat;
}

// ---- MatchOnce on a transformed reactant (issue #153) ----------------------

// A matchOnce attribute's value: "1" or "true" in any case, space trimmed.
// NFsim reads "1", "true" and "True"; BNG2 writes only "1".
bool xml_flag_set(const std::string& value) {
  std::string v = trim(value);
  std::transform(v.begin(), v.end(), v.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return v == "1" || v == "true";
}

// Pattern molecules [start, end) as BNGL, for a message.
std::string pattern_bngl(const Pattern& pat, int start, int end) {
  std::string out;
  std::unordered_map<int, int> label; // bond label -> its number in the text
  for (int mi = start; mi < end; ++mi) {
    const auto& pm = pat.molecules[mi];
    if (mi > start)
      out += '.';
    out += pm.type_name + '(';
    for (size_t ci = 0; ci < pm.components.size(); ++ci) {
      const auto& pc = pm.components[ci];
      if (ci > 0)
        out += ',';
      out += pc.name;
      if (!pc.required_state.empty())
        out += '~' + pc.required_state;
      switch (pc.bond_constraint) {
      case BondConstraint::Free:
        break;
      case BondConstraint::Bound:
        out += "!+";
        break;
      case BondConstraint::Wildcard:
        out += "!?";
        break;
      case BondConstraint::BoundTo: {
        auto const it = label.emplace(pc.bond_label, static_cast<int>(label.size()) + 1).first;
        out += '!' + std::to_string(it->second);
        break;
      }
      }
    }
    out += ')';
  }
  return out;
}

// Pattern molecule `mi` of `pat` as a molecule the walk of
// match_once_reason starts from, or nothing if its type does not resolve.
std::optional<MatchOnceSlot::CenterMolecule> center_molecule(const Pattern& pat, int mi,
                                                             const Model& model) {
  int const t = pat.molecules[mi].type_index;
  if (t < 0 || t >= static_cast<int>(model.molecule_types.size()))
    return std::nullopt;
  const MoleculeType& mt = model.molecule_types[t];
  MatchOnceSlot::CenterMolecule center;
  center.type_index = t;
  center.pattern_molecule = mi;
  for (const auto& pc : pat.molecules[mi].components)
    if (pc.bond_constraint == BondConstraint::Free)
      center.free_names.push_back(
          (pc.comp_type_index >= 0 && pc.comp_type_index < static_cast<int>(mt.components.size()))
              ? mt.components[pc.comp_type_index].name
              : type_component_name(mt, pc.name));
  return center;
}

// Record each MatchOnce reactant pattern of `rule` that the rule transforms
// short of deleting its whole species (MatchOnceSlot).  `match_once` holds
// one flag per reactant pattern.
void record_match_once_slots(const Rule& rule, const std::vector<char>& match_once, Model& model) {
  ReactantTransforms const rt = reactant_pattern_transforms(rule);
  const Pattern& pat = rule.reactant_pattern;
  int const n_rp = static_cast<int>(rule.reactant_pattern_starts.size());
  int const n_mols = static_cast<int>(pat.molecules.size());
  for (int p = 0; p < n_rp && p < static_cast<int>(match_once.size()); ++p) {
    if (match_once[p] == 0 || rt.is_context(p) || rt.deletes_species(p))
      continue;
    int const start = rule.reactant_pattern_starts[p];
    int const end = (p + 1 < n_rp) ? rule.reactant_pattern_starts[p + 1] : n_mols;
    MatchOnceSlot slot;
    slot.rule_id = rule.id;
    slot.rule_name = rule.name;
    slot.pattern_text = pattern_bngl(pat, start, end);
    slot.pattern_index = p;
    if (!rt.resolvable) {
      slot.always = "an operation of the rule did not resolve to a reactant component, so RM "
                    "cannot tell what the rule changes";
      model.match_once_slots.push_back(std::move(slot));
      continue;
    }
    // The pattern's molecules that hold part of the reaction center: those
    // with a component whose state or bond the rule changes, and those the
    // rule deletes.  A changed component the type declares twice can be
    // placed on either copy, two reactions in one molecule.
    std::vector<char> in_center(static_cast<size_t>(end - start), 0);
    auto molecule_type = [&](int mi) -> const MoleculeType* {
      int const t = pat.molecules[mi].type_index;
      return (t >= 0 && t < static_cast<int>(model.molecule_types.size()))
                 ? &model.molecule_types[t]
                 : nullptr;
    };
    auto touch = [&](int flat) {
      if (flat < 0 || !slot.always.empty())
        return;
      int const mi = pat.mol_of_flat(flat);
      if (mi < start || mi >= end)
        return;
      in_center[static_cast<size_t>(mi - start)] = 1;
      const MoleculeType* mt = molecule_type(mi);
      const PatternComponent& pc = pat.molecules[mi].components[flat - pat.flat_index(mi, 0)];
      if (mt == nullptr || pc.comp_type_index < 0 ||
          pc.comp_type_index >= static_cast<int>(mt->components.size())) {
        slot.always = "a component the rule changes did not resolve to one its molecule type "
                      "declares";
        return;
      }
      std::string const& name = mt->components[pc.comp_type_index].name;
      int const n = declared_components(*mt, name);
      if (n > 1)
        slot.always = "the rule changes " + mt->name + "(" + name + "), which " + mt->name +
                      " declares " + std::to_string(n) +
                      " times, so one molecule holds a match on each";
    };
    for (const auto& op : rule.operations) {
      if (op.type == OpType::StateChange) {
        touch(op.comp_flat);
      } else if (op.type == OpType::AddBond || op.type == OpType::DeleteBond) {
        touch(op.comp_flat_a);
        touch(op.comp_flat_b);
      } else if (op.type == OpType::DeleteMolecule && op.delete_pattern_mol_idx >= start &&
                 op.delete_pattern_mol_idx < end) {
        in_center[static_cast<size_t>(op.delete_pattern_mol_idx - start)] = 1;
      }
    }
    for (int mi = start; mi < end && slot.always.empty(); ++mi) {
      if (in_center[static_cast<size_t>(mi - start)] == 0)
        continue;
      auto center = center_molecule(pat, mi, model);
      if (!center) {
        slot.always = "the pattern's molecule type did not resolve";
        break;
      }
      slot.centers.push_back(std::move(*center));
    }
    model.match_once_slots.push_back(std::move(slot));
  }
}

// Split the observables `gf` references by scope (issue #38).  An
// observable is local iff the expression applies it to one of THIS
// function's own arguments; a bare reference is the global, system-wide
// count and must keep reading its global value.  BNG2 states the same split
// in the network it generates for the model, folding the bare observable
// into the rate expression and resolving only the tagged one per instance:
//
//     1 _R_local1() ((kc*Obs_Src)*1)
//
// Before this split RM localized every referenced observable, so a bare one
// evaluated at the tagged molecule, read 0 whenever its pattern was absent
// from that molecule's complex — which for a system-wide quantity is
// essentially always — and zeroed the propensity.  The rule then never
// fired, silently.
//
// Written BOTH ways in one function (`O + O(x)`) the observable wants two
// values out of one eval-layout slot, which RM cannot express.  The tagged
// reading wins — it is the one that needs the local machinery — and, where
// `mixed` is given, the model is flagged rather than quietly mis-evaluated:
// the observable is recorded with the function, which a message calls
// `where`, or "function 'NAME'" where that is empty.
struct MixedScope {
  std::string observable;
  std::string function;
  std::string where;
};

void split_observable_scope(GlobalFunction& gf, const std::vector<std::string>& referenced,
                            std::vector<MixedScope>* mixed, const std::string& where = "") {
  if (!gf.is_local())
    return;
  auto const scoped = expr::classify_by_tag_application(gf.expression_text, gf.argument_names);
  auto const& tagged = scoped.tag_applied;
  for (const auto& obs_name : referenced) {
    if (std::find(tagged.begin(), tagged.end(), obs_name) == tagged.end()) {
      gf.global_observable_names.push_back(obs_name);
      continue;
    }
    gf.local_observable_names.push_back(obs_name);
    if (mixed != nullptr &&
        std::find(scoped.bare.begin(), scoped.bare.end(), obs_name) != scoped.bare.end())
      mixed->push_back({obs_name, gf.name, where.empty() ? "function '" + gf.name + "'" : where});
  }
}

// `base`, or `base` with underscores after it, whichever no parameter,
// observable or function of the model is called.
std::string unused_symbol(const Model& model, std::string base) {
  while (model.parameters.count(base) != 0U || model.observable_index.count(base) != 0U ||
         model.function_index.count(base) != 0U)
    base += '_';
  return base;
}

// Add a local function of the one argument `tag` to the model, recording in
// `mixed` an observable it reads both at the tag and bare, as `where`.
void add_local_function(Model& model, const std::string& name, const std::string& tag,
                        const std::string& expression, std::vector<MixedScope>& mixed,
                        const std::string& where) {
  GlobalFunction gf;
  gf.name = name;
  gf.expression_text = expression;
  gf.argument_names = {tag};
  std::vector<std::string> referenced;
  for (const auto& tok : expr::collect_variables(expression))
    if (model.observable_index.count(tok) != 0U)
      referenced.push_back(tok);
  split_observable_scope(gf, referenced, &mixed, where);
  model.function_index[name] = static_cast<int>(model.functions.size());
  model.functions.push_back(std::move(gf));
}

// Where a rate law's tag sits, for a message: "the tag x on A in reactant
// pattern 1", or "the tag x on reactant pattern 2" for a pattern tag.
std::string describe_tag(const Rule& rule, const Model& model, const TagTarget& t,
                         const std::string& tag) {
  std::string out = "the tag " + tag + " on ";
  if (t.molecule >= 0 && t.molecule < static_cast<int>(rule.reactant_pattern.molecules.size())) {
    int const type = rule.reactant_pattern.molecules[t.molecule].type_index;
    out += (type >= 0 && type < static_cast<int>(model.molecule_types.size()))
               ? model.molecule_types[type].name
               : rule.reactant_pattern.molecules[t.molecule].type_name;
    out += " in ";
  }
  return out + "reactant pattern " + std::to_string(t.pattern + 1);
}

// What taking rate laws apart leaves for the rest of the load to report: the
// rate laws refused, the observables a function made for a factor reads both
// at its tag and bare, and the functions a rate law taken apart called,
// which the engine evaluates only if something else still calls them.
struct RateLawRewrites {
  std::vector<UnsupportedFeature> refused;
  std::vector<MixedScope> mixed;
  std::set<std::string> replaced;
};

// Read each tag of a local rate law where it sits, as BNG2 does (issue
// #183).  `calls` is the rate law as the XML makes it, one call for a
// Function and two for a FunctionProduct, and the loader has already read it
// the way RM always has: the whole rate law evaluated at one molecule, for a
// Function the one its last-listed Argument names, and for a FunctionProduct
// each factor at the one its first Argument names, the factors placed on the
// A and B sides by reactant pattern.  That is exact where each call reads one
// place, and for a FunctionProduct each factor reads one and the two places
// lie in different reactant patterns; the branch that read the call has then
// bound it to the place its function reads.
//
// Anywhere else the rate law is taken apart into one factor per place
// (factor_rate_law) and each factor becomes a local function of its own,
// added to the model: two places in two reactant patterns make the rule a
// FunctionProduct of the two, and one place, a FunctionProduct whose factors
// both read the same molecule among them, or one of whose factors reads no
// tag, a Function of one.  A rate law that cannot be taken apart so is
// refused, and keeps the reading it had.
void take_rate_law_apart(Rule& rule, const std::vector<TaggedCall>& calls,
                         const std::string& rl_type, Model& model, int& local_arg_rp_idx,
                         RateLawRewrites& rewrites) {
  int const n_rp = static_cast<int>(rule.reactant_pattern_starts.size());
  // A local rate law on three or more reactant patterns is refused by the
  // engine (nary_shape_supported).
  if (calls.empty() || n_rp > 2)
    return;
  // A function the model wrote, not one BNG2 wrote for the rate law.
  auto const model_wrote = [](const std::string& fn) {
    return !fn.empty() && fn.rfind("_rateLaw", 0) != 0 && fn.rfind("_localFunc", 0) != 0;
  };
  for (const auto& c : calls) {
    auto const untagged = untagged_read(model, c);
    if (!untagged)
      continue;
    std::string msg =
        "Rule '" + rule.id + "' (" + rule.name + ") has a rate law that reads " + untagged->read;
    if (model_wrote(untagged->function))
      msg += " in function '" + untagged->function + "'";
    msg += ", whose argument names no tag. BNG2 reads an observable applied to an argument "
           "passed a number, a parameter or an expression in the species of its network "
           "that the value indexes, and stops at an argument that nothing binds. RM reads an "
           "observable applied to an argument only at a tag. Pass --ignore-unsupported to run "
           "anyway, with the observable read where the rest of the rate law reads, at a rate "
           "BNG2 does not give the rule.";
    rewrites.refused.push_back({Severity::Error, "RateLaw@type=" + rl_type, msg});
    return;
  }
  bool const product = calls.size() == 2;
  bool split = false;
  std::vector<std::set<TagTarget>> read;
  for (const auto& c : calls) {
    read.push_back(tags_read(model, c));
    split = split || read.back().size() > 1;
  }
  // A FunctionProduct on one reactant pattern has no B side to put its
  // second factor on, and one whose factors read the same pattern would put
  // both on one side.  One with a factor that reads no tag would put the
  // other by the pattern the first Argument of the one that reads none
  // names, which may be the other pattern.  Each way the factors are one
  // factor, read where the one that reads does.
  bool const one_reads_none = product && read[0].empty() != read[1].empty();
  if (product && (n_rp < 2 || one_reads_none ||
                  (!read[0].empty() && !read[1].empty() &&
                   read[0].begin()->pattern == read[1].begin()->pattern)))
    split = true;
  if (!split)
    return;

  RateLawFactors const parts = factor_rate_law(model, calls);
  if (!parts.separable) {
    std::string msg = "Rule '" + rule.id + "' (" + rule.name + ") has a rate law that reads " +
                      describe_tag(rule, model, parts.first, parts.first_tag) + " and " +
                      describe_tag(rule, model, parts.second, parts.second_tag);
    if (!parts.unseparable_part.empty()) {
      msg += ", both in " + parts.unseparable_part;
      if (model_wrote(parts.unseparable_function))
        msg += " in function '" + parts.unseparable_function + "'";
    }
    msg += ". BNG2 reads each tag at the molecule or complex it sits on. RM prices a local "
           "rate law as one factor for each reactant pattern, read at one molecule or over one "
           "complex, so it runs a rate law that reads tags in two places only where the law "
           "is a product, written with * and /, of a factor for each place, and the two "
           "places are in different reactant patterns. Pass --ignore-unsupported to run "
           "anyway, with the rate law read at one molecule, at a rate BNG2 does not give "
           "the rule.";
    rewrites.refused.push_back({Severity::Error, "RateLaw@type=" + rl_type, msg});
    return;
  }
  for (const auto& c : calls)
    rewrites.replaced.insert(c.function);
  std::string const where =
      "the rate law of rule '" + rule.id + "' (" + rule.name + "), as RM takes it apart,";

  // Each factor becomes a function of its place's tag.  A part that is a
  // call of an observable or of a function goes into it as written, and so
  // does one that reads no observable; any other part becomes a function of
  // its own, so that an observable it reads bare keeps that scope beside a
  // part that applies the same observable to the tag.
  std::string id;
  for (char const c : rule.id)
    id += std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '_';
  int n_parts = 0;
  std::vector<std::string> names;
  for (const auto& f : parts.factors) {
    std::string num;
    std::string den;
    for (const auto& part : f.parts) {
      auto const call = expr::whole_call(part.text);
      auto const names_used = expr::collect_variables(part.text);
      bool const as_written =
          (call && (model.observable_index.count(call->name) != 0U ||
                    model.function_index.count(call->name) != 0U)) ||
          std::none_of(names_used.begin(), names_used.end(), [&](const std::string& tok) {
            return model.observable_index.count(tok) != 0U;
          });
      std::string term = "(" + part.text + ")";
      if (!as_written) {
        std::string const name =
            unused_symbol(model, "__rm_" + id + "_part" + std::to_string(++n_parts));
        add_local_function(model, name, f.tag, part.text, rewrites.mixed, where);
        term = name + "(" + f.tag + ")";
      }
      std::string& side = part.divides ? den : num;
      side += (side.empty() ? "" : "*") + term;
    }
    std::string expression = num.empty() ? "1" : num;
    if (!den.empty())
      expression.insert(0, "(").append(")/(").append(den).append(")");
    std::string const name = unused_symbol(
        model, "__rm_" + id + "_rp" + std::to_string(std::max(f.target.pattern, 0) + 1));
    add_local_function(model, name, f.tag, expression, rewrites.mixed, where);
    names.push_back(name);
  }

  RateLaw& rl = rule.rate_law;
  auto const bind = [](const TagTarget& t, bool& per_mol, int& tag_mol) {
    per_mol = t.molecule >= 0;
    tag_mol = t.molecule;
  };
  rl.is_local = true;
  rl.function_name = names[0];
  if (parts.factors.size() == 1) {
    // One place: a Function, which the DOR1 normalization below puts on the
    // side of the pattern it reads when the rule has two.  A rate law that
    // reads no tag at all keeps the binding it was read with.
    rl.type = RateLawType::Function;
    TagTarget const& t = parts.factors[0].target;
    if (t.pattern >= 0) {
      bind(t, rl.local_arg_is_molecule, rl.local_tag_mol);
      local_arg_rp_idx = t.pattern;
    }
    rl.function_name_b.clear();
    rl.is_local_b = false;
    rl.local_arg_is_molecule_b = false;
    rl.local_tag_mol_b = -1;
  } else {
    // Two places, sorted by pattern, so pattern 0 and pattern 1.
    rl.type = RateLawType::FunctionProduct;
    bind(parts.factors[0].target, rl.local_arg_is_molecule, rl.local_tag_mol);
    rl.function_name_b = names[1];
    rl.is_local_b = true;
    bind(parts.factors[1].target, rl.local_arg_is_molecule_b, rl.local_tag_mol_b);
  }
}

// Add to the slots `rule` recorded from `first` on the molecule its rate
// law's local function is tagged on, per molecule, where that molecule is
// in the slot's pattern and not already a center molecule.  RM prices each
// instance at the tagged molecule and counts one instance per tagged
// molecule a placement reaches (docs/model_semantics.md, "A per-molecule
// tag on any molecule of a pattern"), so a complex holding a second
// molecule of the tagged one's type holds a second instance, even where
// the rule changes neither.  Called once the rate law is read, which is
// after record_match_once_slots.
void add_rate_tag_centers(const Rule& rule, std::size_t first, Model& model) {
  const RateLaw& rl = rule.rate_law;
  std::vector<int> tags;
  if (rl.local_arg_is_molecule && rl.local_tag_mol >= 0)
    tags.push_back(rl.local_tag_mol);
  if (rl.local_arg_is_molecule_b && rl.local_tag_mol_b >= 0)
    tags.push_back(rl.local_tag_mol_b);
  const Pattern& pat = rule.reactant_pattern;
  int const n_rp = static_cast<int>(rule.reactant_pattern_starts.size());
  int const n_mols = static_cast<int>(pat.molecules.size());
  for (std::size_t i = first; i < model.match_once_slots.size(); ++i) {
    MatchOnceSlot& slot = model.match_once_slots[i];
    int const p = slot.pattern_index;
    if (!slot.always.empty() || p < 0 || p >= n_rp)
      continue;
    int const start = rule.reactant_pattern_starts[p];
    int const end = (p + 1 < n_rp) ? rule.reactant_pattern_starts[p + 1] : n_mols;
    for (int const mi : tags) {
      if (mi < start || mi >= end ||
          std::any_of(slot.centers.begin(), slot.centers.end(),
                      [&](const auto& c) { return c.pattern_molecule == mi; }))
        continue;
      auto center = center_molecule(pat, mi, model);
      if (!center) {
        slot.always = "the pattern's molecule type did not resolve";
        break;
      }
      center->rate_tag = true;
      slot.centers.push_back(std::move(*center));
    }
  }
}

// The site of `type`'s component `comp` (its index in the type), or nothing
// when either does not resolve.
std::optional<BondSite> bond_site(const Model& model, int type, int comp) {
  if (type < 0 || type >= static_cast<int>(model.molecule_types.size()))
    return std::nullopt;
  const auto& mt = model.molecule_types[type];
  if (comp < 0 || comp >= static_cast<int>(mt.components.size()))
    return std::nullopt;
  return BondSite{type, mt.components[comp].name};
}

// Add a bond between `a` and `b` to `graph`, both ways; true if it was new.
bool add_bond_edge(BondGraph& graph, const BondSite& a, const BondSite& b) {
  bool const grew = graph.edges[a].insert(b).second;
  graph.edges[b].insert(a);
  return grew;
}

// The bonds between molecules that `model` as loaded can make: every bond a
// seed species holds between two of its molecules, and every AddBond of a
// rule between two.  BNG2 writes an AddBond for every bond a rule makes, a
// synthesized molecule's included, so a complex the model makes from its
// seeds holds no other kind of bond.
BondGraph model_bond_graph(const Model& model) {
  BondGraph graph;
  // Seed bonds, resolved as the engine resolves them when it builds the
  // seeds (Engine::Impl::resolve_seed_template): a component by its name's
  // occurrence in the type, an index past the species' own list as the
  // type's.  A bond the engine drops is not made, so it is left out here
  // too.
  for (const auto& sp : model.initial_species) {
    std::vector<std::vector<int>> maps;
    maps.reserve(sp.molecules.size());
    for (const auto& m : sp.molecules)
      maps.push_back(m.type_index >= 0 &&
                             m.type_index < static_cast<int>(model.molecule_types.size())
                         ? seed_component_mapping(m, model.molecule_types[m.type_index])
                         : std::vector<int>{});
    auto end = [&](int mi, int ci) -> std::optional<BondSite> {
      if (mi < 0 || mi >= static_cast<int>(sp.molecules.size()) || ci < 0)
        return std::nullopt;
      int const local = ci < static_cast<int>(maps[mi].size()) ? maps[mi][ci] : ci;
      return bond_site(model, sp.molecules[mi].type_index, local);
    };
    for (const auto& b : sp.bonds) {
      if (b.mol_a == b.mol_b)
        continue; // a bond within one molecule joins no second one
      auto a = end(b.mol_a, b.comp_a);
      auto c = end(b.mol_b, b.comp_b);
      if (a && c)
        add_bond_edge(graph, *a, *c);
    }
  }
  for (const auto& rule : model.rules) {
    // One end of an AddBond: which molecule it is on (a reactant pattern
    // molecule, or a product molecule the rule adds) and its site.
    using End = std::pair<std::pair<int, int>, std::optional<BondSite>>;
    auto end = [&](int flat, int product_mol, int product_comp) -> End {
      if (flat >= 0) {
        int const mi = rule.reactant_pattern.mol_of_flat(flat);
        if (mi < 0)
          return {{0, -1}, std::nullopt};
        const auto& pm = rule.reactant_pattern.molecules[mi];
        const auto& pc = pm.components[flat - rule.reactant_pattern.flat_index(mi, 0)];
        return {{0, mi}, bond_site(model, pm.type_index, pc.comp_type_index)};
      }
      if (product_mol < 0 || product_mol >= static_cast<int>(rule.product_pattern.molecules.size()))
        return {{1, -1}, std::nullopt};
      return {
          {1, product_mol},
          bond_site(model, rule.product_pattern.molecules[product_mol].type_index, product_comp)};
    };
    for (const auto& op : rule.operations) {
      if (op.type != OpType::AddBond)
        continue;
      End const a = end(op.comp_flat_a, op.product_mol_a, op.product_comp_a);
      End const b = end(op.comp_flat_b, op.product_mol_b, op.product_comp_b);
      if (!a.second || !b.second) {
        if (graph.unresolved.empty())
          graph.unresolved = "rule '" + rule.id +
                             "' makes a bond RM could not place on two "
                             "components, so RM cannot tell which molecules it joins";
        continue;
      }
      if (a.first != b.first) // a bond within one molecule joins no second one
        add_bond_edge(graph, *a.second, *b.second);
    }
  }
  return graph;
}

// 'id' (name) of a MatchOnce slot's rule, or 'id' where the two are one.
std::string rule_label(const MatchOnceSlot& slot) {
  std::string out = "'" + slot.rule_id + "'";
  if (!slot.rule_name.empty() && slot.rule_name != slot.rule_id)
    out += " (" + slot.rule_name + ")";
  return out;
}

// A bond between molecules a session brings in, as two sites.
using BondEdge = std::pair<BondSite, BondSite>;

// `graph` grown by the bonds `extra`, or nothing when they add no kind of
// bond it lacks.  Throws if the grown graph would let a complex hold two
// matches of a MatchOnce reactant `graph` does not (#153): one RM ran at
// load because no complex could.  `what` names the call, for the message.
//
// `graph` is what the session can already make: the model's own bonds and
// every kind a species added before brought in.  Checking against the model
// alone would miss two species that are each harmless but that a rule's
// bond can join into a chain from one match to a second.
std::optional<BondGraph> admit_match_once_bonds(const Model& model, const BondGraph& graph,
                                                const std::vector<BondEdge>& extra,
                                                const std::string& what) {
  if (model.match_once_slots.empty() || extra.empty())
    return std::nullopt;
  BondGraph more = graph;
  bool grew = false;
  for (const auto& [a, b] : extra)
    grew |= add_bond_edge(more, a, b);
  if (!grew)
    return std::nullopt;
  std::string found;
  for (const auto& slot : model.match_once_slots) {
    if (!match_once_reason(model.molecule_types, slot, graph).empty())
      continue; // refused at load already
    std::string const why = match_once_reason(model.molecule_types, slot, more);
    if (!why.empty())
      found += (found.empty() ? "" : "; ") + ("rule " + rule_label(slot) + ", MatchOnce reactant " +
                                              slot.pattern_text + ": " + why);
  }
  if (!found.empty())
    throw std::runtime_error(
        what +
        " holds a kind of bond between two molecules that no seed species or rule of the "
        "model makes, and no species added earlier in the session holds, so a complex could "
        "then hold two placements of a MatchOnce reactant's reaction center, where BNG2 makes "
        "one reaction per species and RM would count one per placement: " +
        found);
  return more;
}

// The bonds between two molecules of the species pattern `pat`.
std::vector<BondEdge> pattern_bond_edges(const Model& model, const Pattern& pat) {
  std::vector<BondEdge> out;
  auto site = [&](int flat) -> std::optional<BondSite> {
    int const mi = pat.mol_of_flat(flat);
    if (mi < 0)
      return std::nullopt;
    const auto& pm = pat.molecules[mi];
    return bond_site(model, pm.type_index,
                     pm.components[flat - pat.flat_index(mi, 0)].comp_type_index);
  };
  for (const auto& b : pat.bonds) {
    if (pat.mol_of_flat(b.comp_flat_a) == pat.mol_of_flat(b.comp_flat_b))
      continue;
    auto a = site(b.comp_flat_a);
    auto c = site(b.comp_flat_b);
    if (a && c)
      out.emplace_back(*a, *c);
  }
  return out;
}

// ---- eBNGL energy-rule expansion helpers ----------------------------------
// Support for `Arrhenius` energy rate laws: at model load, each energy rule
// is expanded into a finite set of conventional rules with pre-computed rate
// constants (Sekar 2015, ported from NFsim — see energy_expand.hpp).  These
// helpers convert parsed energy patterns and synthesize the expanded binding
// / unbinding Rule structs.  The SSA loop is untouched.

// Convert a parsed RM Pattern (from an <EnergyPattern>) into the lightweight
// EnergyPatternInfo the expansion analysis consumes.
EnergyPatternInfo pattern_to_energy_info(const std::string& id, const std::string& text,
                                         double energy, const std::string& energy_expr,
                                         const Pattern& pat) {
  EnergyPatternInfo ep;
  ep.id = id;
  ep.text = text;
  ep.energy_value = energy;
  ep.energy_expr = energy_expr;
  for (const auto& pm : pat.molecules) {
    EpMolecule m;
    m.type_name = pm.type_name;
    for (const auto& pc : pm.components) {
      EpComponent c;
      c.name = pc.name;
      // A component is "bound" for expansion purposes if the pattern pins it
      // to a specific partner (BoundTo) or to any partner (Bound / `!+`).
      c.is_bound = (pc.bond_constraint == BondConstraint::Bound ||
                    pc.bond_constraint == BondConstraint::BoundTo);
      c.is_free = (pc.bond_constraint == BondConstraint::Free);
      c.state_constraint = pc.required_state;
      m.components.push_back(std::move(c));
    }
    ep.molecules.push_back(std::move(m));
  }
  auto locate = [&pat](int flat, int& mol, int& comp) {
    int running = 0;
    for (int mi = 0; mi < static_cast<int>(pat.molecules.size()); ++mi) {
      int const nc = static_cast<int>(pat.molecules[mi].components.size());
      if (flat >= running && flat < running + nc) {
        mol = mi;
        comp = flat - running;
        return;
      }
      running += nc;
    }
    mol = -1;
    comp = -1;
  };
  for (const auto& b : pat.bonds) {
    EnergyPatternInfo::Bond eb;
    locate(b.comp_flat_a, eb.mol1, eb.comp1);
    locate(b.comp_flat_b, eb.mol2, eb.comp2);
    if (eb.mol1 >= 0 && eb.mol2 >= 0)
      ep.bonds.push_back(eb);
  }
  return ep;
}

// The component names the exact Arrhenius path matches by (energy_match.hpp),
// interned: every molecule type's, and each type's slots as those names.
int intern_name(Model& model, std::unordered_map<std::string, int>& ids, const std::string& name) {
  auto [it, fresh] = ids.emplace(name, static_cast<int>(model.arrhenius.names.size()));
  if (fresh)
    model.arrhenius.names.push_back(name);
  return it->second;
}

void intern_slot_names(Model& model, std::unordered_map<std::string, int>& ids) {
  model.arrhenius.slot_names.assign(model.molecule_types.size(), {});
  for (std::size_t t = 0; t < model.molecule_types.size(); ++t)
    for (const auto& c : model.molecule_types[t].components)
      model.arrhenius.slot_names[t].push_back(intern_name(model, ids, c.name));
}

// An energy pattern as the exact Arrhenius path matches it: each component's
// interned name, required state, and bond, an explicit bond pointing at the
// pattern component at its other end.
EmPattern compile_energy_pattern(const Pattern& pat, const std::string& text, double energy,
                                 const std::string& energy_expr, Model& model,
                                 std::unordered_map<std::string, int>& ids) {
  EmPattern ep;
  ep.text = text;
  ep.energy = energy;
  ep.energy_expr = energy_expr;
  for (const auto& pm : pat.molecules) {
    EmMolecule mol;
    mol.type = pm.type_index;
    for (const auto& pc : pm.components) {
      EmComponent ec;
      ec.name = intern_name(model, ids, pc.name);
      ec.state = pc.required_state.empty()  ? -1
                 : pc.required_state == "?" ? kEmAnyState
                                            : pc.required_state_index;
      switch (pc.bond_constraint) {
      case BondConstraint::Free:
        ec.bond = EmComponent::Bond::Free;
        break;
      case BondConstraint::Bound:
      case BondConstraint::BoundTo: // made explicit from the bond list below
        ec.bond = EmComponent::Bond::Bound;
        break;
      case BondConstraint::Wildcard:
        ec.bond = EmComponent::Bond::Any;
        break;
      }
      mol.comps.push_back(ec);
    }
    ep.mols.push_back(std::move(mol));
  }
  for (const auto& b : pat.bonds) {
    int const ma = pat.mol_of_flat(b.comp_flat_a);
    int const mb = pat.mol_of_flat(b.comp_flat_b);
    if (ma < 0 || mb < 0)
      continue;
    int const ca = b.comp_flat_a - pat.flat_index(ma, 0);
    int const cb = b.comp_flat_b - pat.flat_index(mb, 0);
    EmComponent& ea = ep.mols[ma].comps[ca];
    EmComponent& eb = ep.mols[mb].comps[cb];
    ea.bond = eb.bond = EmComponent::Bond::To;
    ea.to_mol = mb;
    ea.to_comp = cb;
    eb.to_mol = ma;
    eb.to_comp = ca;
  }
  // The matcher reaches a pattern's molecules by its bonds, so only a
  // connected pattern is counted; the exact path refuses the rest.
  if (em_connected(ep))
    ep.automorphisms = em_automorphisms(ep);
  return ep;
}

// Build one PatternComponent with resolved type/state indices.
PatternComponent make_energy_component(const Model& model, int type_index, const std::string& cname,
                                       BondConstraint bc, int bond_label) {
  PatternComponent pc;
  pc.name = cname;
  pc.comp_type_index =
      (type_index >= 0) ? model.molecule_types[type_index].pattern_component_index(cname) : -1;
  pc.bond_constraint = bc;
  pc.bond_label = bond_label;
  return pc;
}

// Append this variant's context components (bound-to-anything or free) for
// reactant `reactant_idx` onto `mol`.  Binding and unbinding builds add the
// same context on both reactant and product sides so the reactant→product
// map stays the identity.
void add_energy_context(const Model& model, int type_index, int reactant_idx,
                        const std::vector<EnergyContextConstraint>& constraints,
                        PatternMolecule& mol) {
  for (const auto& cc : constraints) {
    if (cc.reactant_idx != reactant_idx)
      continue;
    mol.components.push_back(
        make_energy_component(model, type_index, cc.comp_name,
                              cc.must_be_bound ? BondConstraint::Bound : BondConstraint::Free, -1));
  }
}

// Synthesize the binding conventional rule for one expanded variant:
// molType1(site1) + molType2(site2) -> molType1(site1!1).molType2(site2!1)
// with the variant's context constraints and the given rate.
Rule build_energy_binding_rule(const Model& model, const std::string& name,
                               const std::string& t1_name, const std::string& site1,
                               const std::string& t2_name, const std::string& site2,
                               const EnergyExpandedVariant& v, double rate,
                               const std::string& rate_expr) {
  Rule r;
  r.name = name;
  r.id = name;
  int const t1 = model.mol_type_index(t1_name);
  int const t2 = model.mol_type_index(t2_name);

  // Reactant side: two separate single-molecule patterns, binding site free.
  PatternMolecule m0;
  m0.type_name = t1_name;
  m0.type_index = t1;
  m0.components.push_back(make_energy_component(model, t1, site1, BondConstraint::Free, -1));
  add_energy_context(model, t1, 0, v.constraints, m0);
  int const site2_flat = static_cast<int>(m0.components.size()); // first comp of m1
  PatternMolecule m1;
  m1.type_name = t2_name;
  m1.type_index = t2;
  m1.components.push_back(make_energy_component(model, t2, site2, BondConstraint::Free, -1));
  add_energy_context(model, t2, 1, v.constraints, m1);
  r.reactant_pattern.molecules.push_back(std::move(m0));
  r.reactant_pattern.molecules.push_back(std::move(m1));
  r.reactant_pattern_starts = {0, 1};
  r.molecularity = 2;

  // Product side: one complex, the two molecules bonded.
  PatternMolecule pm0;
  pm0.type_name = t1_name;
  pm0.type_index = t1;
  pm0.components.push_back(make_energy_component(model, t1, site1, BondConstraint::BoundTo, 0));
  add_energy_context(model, t1, 0, v.constraints, pm0);
  PatternMolecule pm1;
  pm1.type_name = t2_name;
  pm1.type_index = t2;
  pm1.components.push_back(make_energy_component(model, t2, site2, BondConstraint::BoundTo, 0));
  add_energy_context(model, t2, 1, v.constraints, pm1);
  r.product_pattern.molecules.push_back(std::move(pm0));
  r.product_pattern.molecules.push_back(std::move(pm1));
  PatternBond pb;
  pb.comp_flat_a = 0;          // site1 on product molecule 0
  pb.comp_flat_b = site2_flat; // site2 on product molecule 1
  r.product_pattern.bonds.push_back(pb);
  r.product_pattern_starts = {0};
  r.n_product_patterns = 1;

  RuleOp op;
  op.type = OpType::AddBond;
  op.comp_flat_a = 0;
  op.comp_flat_b = site2_flat;
  r.operations.push_back(op);

  // Identity reactant→product map (layouts match component-for-component).
  int const n = r.reactant_pattern.flat_comp_count();
  r.reactant_to_product_map.assign(n, -1);
  for (int i = 0; i < n; ++i)
    r.reactant_to_product_map[i] = i;
  r.reactant_mol_to_product_mol = {0, 1};

  r.same_components = (t1_name == t2_name && site1 == site2);
  r.rate_law.type = RateLawType::Ele;
  r.rate_law.rate_value = rate;
  r.rate_law.rate_expr = rate_expr; // re-resolved on set_param of an energy param
  return r;
}

// Synthesize the unbinding conventional rule for one expanded variant:
// molType1(site1!1).molType2(site2!1) -> molType1(site1) + molType2(site2).
Rule build_energy_unbinding_rule(const Model& model, const std::string& name,
                                 const std::string& t1_name, const std::string& site1,
                                 const std::string& t2_name, const std::string& site2,
                                 const EnergyExpandedVariant& v, double rate,
                                 const std::string& rate_expr) {
  Rule r;
  r.name = name;
  r.id = name;
  int const t1 = model.mol_type_index(t1_name);
  int const t2 = model.mol_type_index(t2_name);

  // Reactant side: one complex with the two molecules bonded.
  PatternMolecule m0;
  m0.type_name = t1_name;
  m0.type_index = t1;
  m0.components.push_back(make_energy_component(model, t1, site1, BondConstraint::BoundTo, 0));
  add_energy_context(model, t1, 0, v.constraints, m0);
  int const site2_flat = static_cast<int>(m0.components.size());
  PatternMolecule m1;
  m1.type_name = t2_name;
  m1.type_index = t2;
  m1.components.push_back(make_energy_component(model, t2, site2, BondConstraint::BoundTo, 0));
  add_energy_context(model, t2, 1, v.constraints, m1);
  r.reactant_pattern.molecules.push_back(std::move(m0));
  r.reactant_pattern.molecules.push_back(std::move(m1));
  PatternBond pb;
  pb.comp_flat_a = 0;
  pb.comp_flat_b = site2_flat;
  r.reactant_pattern.bonds.push_back(pb);
  r.reactant_pattern_starts = {0};
  r.molecularity = 1;

  // Product side: two separate single-molecule patterns, binding site free.
  PatternMolecule pm0;
  pm0.type_name = t1_name;
  pm0.type_index = t1;
  pm0.components.push_back(make_energy_component(model, t1, site1, BondConstraint::Free, -1));
  add_energy_context(model, t1, 0, v.constraints, pm0);
  PatternMolecule pm1;
  pm1.type_name = t2_name;
  pm1.type_index = t2;
  pm1.components.push_back(make_energy_component(model, t2, site2, BondConstraint::Free, -1));
  add_energy_context(model, t2, 1, v.constraints, pm1);
  r.product_pattern.molecules.push_back(std::move(pm0));
  r.product_pattern.molecules.push_back(std::move(pm1));
  r.product_pattern_starts = {0, 1};
  r.n_product_patterns = 2;

  RuleOp op;
  op.type = OpType::DeleteBond;
  op.comp_flat_a = 0;
  op.comp_flat_b = site2_flat;
  r.operations.push_back(op);

  int const n = r.reactant_pattern.flat_comp_count();
  r.reactant_to_product_map.assign(n, -1);
  for (int i = 0; i < n; ++i)
    r.reactant_to_product_map[i] = i;
  r.reactant_mol_to_product_mol = {0, 1};

  r.same_components = (t1_name == t2_name && site1 == site2);
  r.rate_law.type = RateLawType::Ele;
  r.rate_law.rate_value = rate;
  r.rate_law.rate_expr = rate_expr; // re-resolved on set_param of an energy param
  return r;
}

// The sites each site can be bonded to, and the repeated site names, that the
// Arrhenius exactness gate reads (EnergyFunction::inexact_reason, issue #109).
// A bond in a run is in a seed species or made by a rule, so the bonds of the
// seed species and of every rule's patterns (reactant patterns included, which
// only adds bonds that exist anyway) cover every bond a run can hold.  Read
// straight off the XML, before the rules are converted, because the gate runs
// while they are: BNG2 ids each component uniquely across the document, and a
// <Bond> names its two components by id.
void collect_sites_and_bonds(const XmlNode& n, const std::string& mol,
                             std::unordered_map<std::string, SiteKey>& site_of_id,
                             std::vector<std::pair<std::string, std::string>>& bonds) {
  std::string const here = n.name == "Molecule" ? opt_attr(n, "name") : mol;
  if (n.name == "Component" && !here.empty())
    site_of_id[opt_attr(n, "id")] = {here, opt_attr(n, "name")};
  else if (n.name == "Bond")
    bonds.emplace_back(opt_attr(n, "site1"), opt_attr(n, "site2"));
  for (const auto& c : n.children)
    collect_sites_and_bonds(c, here, site_of_id, bonds);
}

SiteGraph collect_site_graph(const XmlNode& model_node, const Model& model) {
  SiteGraph g;
  for (const auto& mt : model.molecule_types) {
    std::map<std::string, int> uses;
    for (const auto& c : mt.components)
      ++uses[c.name];
    for (const auto& [name, n] : uses)
      if (n > 1)
        g.repeated[{mt.name, name}] = n;
  }

  std::unordered_map<std::string, SiteKey> site_of_id;
  std::vector<std::pair<std::string, std::string>> bonds;
  for (const char* list : {"ListOfSpecies", "ListOfReactionRules"})
    if (const XmlNode* l = find_child(model_node, list))
      collect_sites_and_bonds(*l, "", site_of_id, bonds);
  for (const auto& [id1, id2] : bonds) {
    auto it1 = site_of_id.find(id1);
    auto it2 = site_of_id.find(id2);
    if (it1 == site_of_id.end() || it2 == site_of_id.end())
      continue;
    g.partners[it1->second].insert(it2->second);
    g.partners[it2->second].insert(it1->second);
  }
  return g;
}

// The Arrhenius rules that are the reverse half of a reversible rule.  BNG2
// writes the reverse half of rule X as a rule named `_reverse_X`, with X's
// rate constants and the mirror image of X's operation, and the name is the
// only mark it carries (issue #109).  So a rule named `_reverse_X` is read as
// a reverse half only if the model also has an Arrhenius rule X with the same
// rate constants whose one operation is the opposite bond operation on the
// same two sites.  A rule the modeler labels `_reverse_X` without such an X
// is a rule as written.  Two unidirectional rules, X and `_reverse_X`, that
// mirror each other and name the same parameters for phi and Ea0 write the
// same XML as one reversible rule, so RM, which reads only the XML, reads
// them as one.  (Given numbers rather than parameters, BNG2 writes each rule
// its own `_Aphi_N` and `_AEact0_N`, and the two are told apart.)
std::unordered_set<std::string> arrhenius_reverse_halves(const XmlNode* rr_list) {
  std::unordered_set<std::string> halves;
  if (rr_list == nullptr)
    return halves;
  std::unordered_map<std::string, SiteKey> site_of_id;
  std::vector<std::pair<std::string, std::string>> bonds_unused;
  collect_sites_and_bonds(*rr_list, "", site_of_id, bonds_unused);

  // Every Arrhenius rule whose whole operation is one bond made or broken.
  struct BondRule {
    std::vector<std::string> constants;
    bool adds = false;
    std::pair<SiteKey, SiteKey> sites;
  };
  std::unordered_map<std::string, BondRule> bond_rules;
  for (const auto& rrn : rr_list->children) {
    if (rrn.name != "ReactionRule")
      continue;
    const XmlNode* rl = find_child(rrn, "RateLaw");
    const XmlNode* ops = find_child(rrn, "ListOfOperations");
    if (rl == nullptr || opt_attr(*rl, "type") != "Arrhenius" || ops == nullptr ||
        ops->children.size() != 1)
      continue;
    const XmlNode& op = ops->children.front();
    auto it1 = site_of_id.find(opt_attr(op, "site1"));
    auto it2 = site_of_id.find(opt_attr(op, "site2"));
    if ((op.name != "AddBond" && op.name != "DeleteBond") || it1 == site_of_id.end() ||
        it2 == site_of_id.end())
      continue;
    BondRule br;
    if (const XmlNode* rcs = find_child(*rl, "ListOfRateConstants"))
      for (const auto& rc : rcs->children)
        if (rc.name == "RateConstant")
          br.constants.push_back(opt_attr(rc, "value"));
    br.adds = op.name == "AddBond";
    br.sites = std::minmax(it1->second, it2->second);
    std::string const nm = opt_attr(rrn, "name");
    bond_rules[nm.empty() ? need_attr(rrn, "id") : nm] = std::move(br);
  }
  std::string const prefix = "_reverse_";
  for (const auto& [name, br] : bond_rules) {
    if (name.rfind(prefix, 0) != 0)
      continue;
    auto fwd = bond_rules.find(name.substr(prefix.size()));
    if (fwd != bond_rules.end() && fwd->second.constants == br.constants &&
        fwd->second.adds != br.adds && fwd->second.sites == br.sites)
      halves.insert(name);
  }
  return halves;
}

// An Arrhenius rule load_model refuses to expand, and why.
struct ArrheniusRefusal {
  std::string rule;
  std::string reason;
};

// How try_expand_arrhenius disposed of an Arrhenius rule.
enum class ArrheniusPath {
  Consumed, // expanded into conventional rules, or refused: the caller skips it
  Exact,    // left as itself, priced at each firing: the caller finalizes it
};

// Handle a ReactionRule that carries a `RateLaw type="Arrhenius"` (eBNGL).
//
// Each XML rule is handled in the direction it writes: an AddBond rule makes
// its bond, a DeleteBond rule breaks it.  BNG2 writes a reversible rule as two
// ReactionRules, the second named `_reverse_` followed by the first's name, so
// a reversible rule comes out as both directions and a unidirectional one as
// one.  Each is priced as BNG2's network prices it (issue #107): phi on the dG
// of the reaction the XML rule writes, 1-phi on it for a reverse half, and no
// RT.  The name is the only mark BNG2's XML puts on a reverse half: its rate
// law repeats the forward rule's phi and Ea0.  `reverse_halves` holds the rules
// that name reads as reverse halves (arrhenius_reverse_halves); a rule the
// modeler labelled `_reverse_X` without the rule X that name implies is a rule
// as written, and BNG2 gives it phi (issue #109).
//
// Two paths (issue #109).  Where the load-time expansion prices the rule
// exactly (inexact_reason, and a reactant pattern naming only the two bond
// sites), the rule is expanded into conventional rules with fixed rates, one
// per context.  Anywhere else it runs as itself on the exact path: the rule
// keeps its own patterns and gets a local rate law whose per-molecule weights
// bound BNG2's rate, and the engine counts dG at each firing and keeps the
// firing with probability rate / bound (RateLaw::arrhenius, ArrheniusExact).
//
// Shapes neither path handles are refused: the rule and the reason are
// appended to `refused` so load_model raises a Tier-0 error, and no rule is
// emitted.  Those are any coupled operation (state change, molecule
// add/delete, or a mixed bond op), an intramolecular / ring-closure bond, a
// same-type homodimer (the context reactant attribution and molecularity-1
// symmetry factor are not handled for automorphic reactants), rules carrying
// exclude/include constraints, and, off the expansion, a model with an energy
// pattern whose molecules are joined only by `.`, whose count any bond can
// change.
ArrheniusPath
try_expand_arrhenius(Rule& base, const XmlNode& rl_node, const EnergyFunction& efn,
                     const SiteGraph& sites, const std::unordered_set<std::string>& reverse_halves,
                     Model& model, bngsim::ExprTkEvaluator& ev,
                     std::unordered_map<std::string, int>& ev_ids,
                     std::vector<ArrheniusRefusal>& refused, std::vector<ArrheniusRefusal>& slow,
                     std::vector<std::shared_ptr<const ArrheniusExact>>& more_classes) {
  auto refuse = [&](const std::string& reason) {
    refused.push_back({base.name.empty() ? base.id : base.name, reason});
    return ArrheniusPath::Consumed;
  };

  // The only supported shapes are a pure binding (a single AddBond) or a pure
  // unbinding (a single DeleteBond) — nothing else in the operation list.
  const RuleOp* add_bond = nullptr;
  const RuleOp* delete_bond = nullptr;
  int n_add = 0;
  int n_delete = 0;
  int n_other = 0;
  for (const auto& op : base.operations) {
    if (op.type == OpType::AddBond) {
      ++n_add;
      add_bond = &op;
    } else if (op.type == OpType::DeleteBond) {
      ++n_delete;
      delete_bond = &op;
    } else {
      ++n_other;
    }
  }
  if (n_add + n_delete == 0)
    return refuse(n_other != 0 ? "it changes a state or adds or deletes a molecule, and makes or "
                                 "breaks no bond"
                               : "it makes or breaks no bond");
  if (n_other != 0)
    return refuse("it does more than make or break a bond (a state change, or a molecule "
                  "added or deleted)");
  if (n_add + n_delete > 1)
    return refuse("it makes or breaks more than one bond");
  if (!base.constraints.empty())
    return refuse("it carries include/exclude constraints");

  bool const is_forward = (add_bond != nullptr);
  const RuleOp* bond_op = is_forward ? add_bond : delete_bond;
  if (bond_op->comp_flat_a < 0 || bond_op->comp_flat_b < 0)
    return refuse("its bond sites could not be resolved");

  // Resolve each bond endpoint to (molecule type, site, reactant-pattern
  // index, pattern molecule).
  auto locate = [&base](int flat, std::string& mtype, std::string& site, int& rp,
                        int& mol) -> bool {
    int running = 0;
    for (int mi = 0; mi < static_cast<int>(base.reactant_pattern.molecules.size()); ++mi) {
      const auto& pm = base.reactant_pattern.molecules[mi];
      int const nc = static_cast<int>(pm.components.size());
      if (flat >= running && flat < running + nc) {
        mtype = pm.type_name;
        site = pm.components[flat - running].name;
        mol = mi;
        rp = 0;
        for (int k = 0; k < static_cast<int>(base.reactant_pattern_starts.size()); ++k)
          if (base.reactant_pattern_starts[k] <= mi)
            rp = k;
        return true;
      }
      running += nc;
    }
    return false;
  };
  std::string t1;
  std::string s1;
  std::string t2;
  std::string s2;
  int rp1 = -1;
  int rp2 = -1;
  int mol1 = -1;
  int mol2 = -1;
  if (!locate(bond_op->comp_flat_a, t1, s1, rp1, mol1) ||
      !locate(bond_op->comp_flat_b, t2, s2, rp2, mol2))
    return refuse("its bond sites could not be resolved");

  if (is_forward) {
    // A binding rule joins two distinct reactant complexes.
    if (base.molecularity != 2 || rp1 == rp2)
      return refuse("it does not bind two reactant patterns to each other");
  } else if (base.molecularity != 1) {
    // An unbinding rule breaks a bond inside a single reactant complex.
    return refuse("it breaks a bond but has more than one reactant pattern");
  }
  if (t1 == t2)
    return refuse("its bond joins two molecules of one type"); // same-type homodimer — deferred

  // Arrhenius(phi, Ea0): capture both the resolved value (for the baked rate)
  // and the raw source string (for a set_param-re-resolvable symbolic rate).
  double phi = 1.0;
  double ea0 = 0.0;
  std::string phi_expr = "1";
  std::string ea0_expr = "0";
  if (auto* rc_list = find_child(rl_node, "ListOfRateConstants")) {
    int idx = 0;
    for (const auto& rcn : rc_list->children) {
      if (rcn.name != "RateConstant")
        continue;
      auto val = need_attr(rcn, "value");
      if (reads_load_clock(val, model))
        throw clock_read_error("XML: " + xml_owner("rule", base.id, base.name) + ": rate constant",
                               val);
      double const resolved = resolve_cached(val, ev, ev_ids);
      if (idx == 0) {
        phi = resolved;
        phi_expr = val;
      } else if (idx == 1) {
        ea0 = resolved;
        ea0_expr = val;
      }
      ++idx;
    }
  }
  bool const reverse_half = reverse_halves.count(base.name) != 0;

  // The expansion builds its rules from the two bond sites alone, so it
  // serves only a rule whose reactant pattern names nothing else: no third
  // molecule, no state, and no bond requirement but on the two sites, which
  // must be free to bind and bonded to each other to unbind.  A component
  // listed with neither (`!?`) asks nothing.  Its unbinding rules write `+`
  // between their products, as BNG2 reads `A(b!1).B(a!1) -> A(b) + B(a)`:
  // they fire only where the bond parts the complex.
  const Pattern& rp = base.reactant_pattern;
  bool bare = rp.molecules.size() == 2 && (is_forward || base.n_product_patterns == 2);
  for (int mi = 0; bare && mi < static_cast<int>(rp.molecules.size()); ++mi) {
    const PatternMolecule& pm = rp.molecules[mi];
    for (int ci = 0; bare && ci < static_cast<int>(pm.components.size()); ++ci) {
      const PatternComponent& pc = pm.components[ci];
      int const flat = rp.flat_index(mi, ci);
      bool const is_site = flat == bond_op->comp_flat_a || flat == bond_op->comp_flat_b;
      BondConstraint const want = !is_site     ? BondConstraint::Wildcard
                                  : is_forward ? BondConstraint::Free
                                               : BondConstraint::BoundTo;
      bare = pc.required_state.empty() && pc.bond_constraint == want;
    }
  }

  if (!bare || !efn.inexact_reason(t1, s1, t2, s2, sites).empty()) {
    // The exact path counts dG from the matches the bond itself changes,
    // which holds for a connected energy pattern.  One joined only by `.` is
    // counted per complex, so joining or parting two complexes can change it,
    // and so can the bond's two sites going from bound to free or back.  It
    // cannot change if it names a molecule type no bond can ever bring into
    // a complex with either of the rule's two (judged from every bond the
    // model holds), nor, under a rule that never joins or parts complexes
    // (an unbinding written with `.`), if it asks nothing of the bond's two
    // sites.
    std::set<std::string> reach{t1, t2};
    for (bool grew = true; grew;) {
      grew = false;
      for (const auto& [site, partners] : sites.partners)
        if (reach.count(site.first) != 0)
          for (const auto& p : partners)
            grew = reach.insert(p.first).second || grew;
    }
    bool const parts_or_joins = is_forward || base.n_product_patterns != 1;
    auto asks_of_site = [&](const EmPattern& p) {
      for (const auto& mol : p.mols)
        for (const auto& ec : mol.comps) {
          const std::string& type = model.molecule_types[mol.type].name;
          const std::string& name = model.arrhenius.names[ec.name];
          bool const site = (type == t1 && name == s1) || (type == t2 && name == s2);
          if (site && ec.bond != EmComponent::Bond::Any)
            return true;
        }
      return false;
    };
    for (const EmPattern& p : model.arrhenius.patterns) {
      if (em_connected(p) || (!parts_or_joins && !asks_of_site(p)))
        continue;
      bool reachable = true;
      for (const auto& mol : p.mols)
        reachable = reachable && reach.count(model.molecule_types[mol.type].name) != 0;
      if (reachable)
        return refuse("energy pattern " + p.text +
                      (parts_or_joins ? " is not connected, so joining or parting two complexes "
                                        "can change its count"
                                      : " is not connected and asks something of a site the "
                                        "rule frees, which can change its count"));
    }
    auto ax = std::make_shared<ArrheniusExact>();
    ax->binding = is_forward;
    ax->reverse_half = reverse_half;
    // End 0 is the binding rule's reactant pattern 0, or the unbinding rule's
    // first bond site; the local rate law's A side is kept on its molecule.
    bool const swap = is_forward && rp1 != 0;
    int const flat[2] = {swap ? bond_op->comp_flat_b : bond_op->comp_flat_a,
                         swap ? bond_op->comp_flat_a : bond_op->comp_flat_b};
    int const mol[2] = {swap ? mol2 : mol1, swap ? mol1 : mol2};
    std::string const site[2] = {swap ? s2 : s1, swap ? s1 : s2};
    const ArrheniusModel& am = model.arrhenius;
    for (int e = 0; e < 2; ++e) {
      ax->flat[e] = flat[e];
      ax->type[e] = rp.molecules[mol[e]].type_index;
      auto const it = std::find(am.names.begin(), am.names.end(), site[e]);
      ax->name[e] = it == am.names.end() ? -1 : static_cast<int>(it - am.names.begin());
    }
    // The patterns the bond can change: those that can put a component on
    // one of its two sites.
    for (int pi = 0; pi < static_cast<int>(am.patterns.size()); ++pi) {
      bool touches = false;
      for (const auto& em : am.patterns[pi].mols)
        for (const auto& ec : em.comps)
          for (int e = 0; e < 2; ++e)
            touches = touches || (em.type == ax->type[e] && ec.name == ax->name[e]);
      if (touches)
        ax->patterns.push_back(pi);
    }
    // A binding rule's weights bound the matches through the new bond from
    // each pattern bond of its kind, cut in two (ArrheniusExact::Cut).
    if (is_forward) {
      for (int const pi : ax->patterns) {
        const EmPattern& p = am.patterns[pi];
        for (int pm = 0; pm < static_cast<int>(p.mols.size()); ++pm) {
          for (int pc = 0; pc < static_cast<int>(p.mols[pm].comps.size()); ++pc) {
            const EmComponent& ec = p.mols[pm].comps[pc];
            if (ec.bond != EmComponent::Bond::To || p.mols[pm].type != ax->type[0] ||
                ec.name != ax->name[0])
              continue;
            const EmMolecule& other = p.mols[ec.to_mol];
            if (other.type != ax->type[1] || other.comps[ec.to_comp].name != ax->name[1])
              continue;
            ArrheniusExact::Cut cut;
            cut.pattern = pi;
            int root_mol1 = -1;
            int root_comp1 = -1;
            if (!em_cut(p, pm, pc, cut.side0, cut.root_mol0, cut.root_comp0, cut.side1, root_mol1,
                        root_comp1))
              continue; // on a cycle: binding two complexes cannot close it
            cut.root_mol1 = root_mol1;
            cut.root_comp1 = root_comp1;
            cut.single0 = em_single_site(cut.side0);
            cut.single1 = em_single_site(cut.side1);
            cut.bound1 = em_rooted_bound(cut.side1, root_mol1, root_comp1, am);
            ax->cuts.push_back(std::move(cut));
          }
        }
      }
    }
    // A cut with context on both sides is bounded: its product enters the
    // end-0 weight at side 1's most matches, so a pair can be drawn up to
    // e^(c |G| L R) times more often than it fires, c = phi or 1-phi, L and
    // R the two sides' most matches.  Where that factor is large the rule is
    // split instead, by how many ways side 1 matches (ArrheniusExact::split),
    // one rule per combination, which prices each pair exactly but costs the
    // weights once per rule.  Splitting pays only for a large factor, so the
    // cuts above e are split, largest first, while the rules stay few; one
    // left over is reported.
    constexpr double kSplitAbove = 1.0; // ln of the factor
    constexpr double kMaxClasses = 8;
    double const c = reverse_half ? 1.0 - phi : phi;
    std::vector<std::pair<double, int>> worth; // (ln factor, cut)
    for (int i = 0; i < static_cast<int>(ax->cuts.size()); ++i) {
      const ArrheniusExact::Cut& cut = ax->cuts[i];
      if (cut.single0 || cut.single1)
        continue;
      const EmPattern& p = am.patterns[cut.pattern];
      double const left_most = em_rooted_bound(cut.side0, cut.root_mol0, cut.root_comp0, am);
      double const ln_factor = std::abs(c * p.energy / p.automorphisms) * left_most * cut.bound1;
      if (ln_factor > kSplitAbove)
        worth.emplace_back(ln_factor, i);
    }
    std::sort(worth.rbegin(), worth.rend());
    std::vector<int> split;
    int bounded = -1; // a cut left bounded, for the warning
    double classes = 1;
    for (const auto& [ln_factor, i] : worth) {
      if (classes * (ax->cuts[i].bound1 + 1) <= kMaxClasses) {
        classes *= ax->cuts[i].bound1 + 1;
        split.push_back(i);
      } else if (bounded < 0) {
        bounded = i;
      }
    }
    if (bounded >= 0)
      slow.push_back({base.name.empty() ? base.id : base.name,
                      "energy pattern " + am.patterns[ax->cuts[bounded].pattern].text +
                          " has context on both sides of the bond, and RM bounds its rate, so "
                          "many draws may be thinned away, which can make the run slow"});
    std::vector<std::shared_ptr<const ArrheniusExact>> per_class;
    std::vector<int> cls(split.size(), 0);
    while (true) {
      auto c = std::make_shared<ArrheniusExact>(*ax);
      c->split = split;
      c->split_class = cls;
      per_class.push_back(std::move(c));
      std::size_t k = 0;
      for (; k < cls.size(); ++k) {
        if (++cls[k] <= static_cast<int>(ax->cuts[split[k]].bound1))
          break;
        cls[k] = 0;
      }
      if (k == cls.size())
        break;
    }
    more_classes.assign(per_class.begin() + 1, per_class.end());

    RateLaw& rl = base.rate_law;
    rl.type = is_forward ? RateLawType::FunctionProduct : RateLawType::Function;
    rl.is_local = true;
    rl.local_arg_is_molecule = true;
    rl.local_tag_mol = mol[0];
    if (is_forward) {
      rl.is_local_b = true;
      rl.local_arg_is_molecule_b = true;
      rl.local_tag_mol_b = mol[1];
    }
    rl.arr_phi = phi;
    rl.arr_ea0 = ea0;
    rl.arr_phi_expr = phi_expr;
    rl.arr_ea0_expr = ea0_expr;
    rl.arrhenius = std::move(per_class.front());
    return ArrheniusPath::Exact;
  }

  // The rate, and the same rate as an expression of the model's parameters,
  // so that set_param on phi, Ea0, an energy parameter or anything they are
  // written in terms of re-resolves it.  dG is the reaction's this XML rule
  // writes: the binding dG for an AddBond rule, its negative for a DeleteBond
  // rule.
  std::string const coeff_expr = reverse_half ? ("(1-(" + phi_expr + "))") : ("(" + phi_expr + ")");
  auto rate_expr = [&](const std::string& dg_bind) -> std::string {
    std::string const dg = is_forward ? ("(" + dg_bind + ")") : ("(-(" + dg_bind + "))");
    return "exp(-((" + ea0_expr + ")+(" + coeff_expr + "*" + dg + ")))";
  };

  auto variants = efn.expand_binding(t1, s1, t2, s2);
  for (std::size_t i = 0; i < variants.size(); ++i) {
    std::string const nm = base.name + "_arr_v" + std::to_string(i);
    double const dg = is_forward ? variants[i].delta_g : -variants[i].delta_g;
    double const rate = arrhenius_rate(ea0, phi, dg, reverse_half);
    std::string const expr = rate_expr(variants[i].delta_g_expr);
    if (is_forward)
      model.rules.push_back(
          build_energy_binding_rule(model, nm + "_fwd", t1, s1, t2, s2, variants[i], rate, expr));
    else
      model.rules.push_back(
          build_energy_unbinding_rule(model, nm + "_rev", t1, s1, t2, s2, variants[i], rate, expr));
    model.rules.back().rate_law.from_energies = true;
  }
  return ArrheniusPath::Consumed;
}

// Parse TFUN CSV values, in the "C" locale whatever the host's (issue #122).
std::vector<double> parse_csv_doubles(const std::string& s, const std::string& ctx) {
  std::vector<double> vals;
  std::istringstream iss(s);
  std::string tok;
  while (std::getline(iss, tok, ',')) {
    tok = trim(tok);
    if (tok.empty())
      throw std::runtime_error(ctx + ": empty value in CSV");
    vals.push_back(parse_c_double(tok, ctx));
  }
  return vals;
}

TfunMethod parse_tfun_method(const std::string& s) {
  auto lo = to_lower(trim(s.empty() ? "linear" : s));
  if (lo == "linear")
    return TfunMethod::Linear;
  if (lo == "step")
    return TfunMethod::Step;
  throw std::runtime_error("Unknown TFUN method '" + s + "'");
}

// The product pattern a reactant-pattern component lands in, through the
// rule's map, or -1 when the map does not carry it there (its molecule is
// deleted, or the XML has no Map).
int product_pattern_of(const Rule& rule, int reactant_flat) {
  if (reactant_flat < 0 || reactant_flat >= static_cast<int>(rule.reactant_to_product_map.size()))
    return -1;
  return rule.product_pattern_of_mol(
      rule.product_pattern.mol_of_flat(rule.reactant_to_product_map[reactant_flat]));
}

// Settle Rule::products_never_join, products_never_split and
// checks_product_split (issues #104, #105).  BNG2 applies all of a rule's
// operations, then splits the result into connected components
// (SpeciesGraph::splitConnectedComponents, RxnRule::apply_rule).  A
// component may not hold molecules of two product patterns (the `+`), a
// product pattern may not lie in two components (the `.`), and a component
// holding none of the molecules the rule names is allowed only under
// DeleteMolecules.
//
// Under -bscb each reactant pattern starts in a complex of its own, and only
// a bond the rule adds joins two of them.  So the reactant patterns, and the
// molecules the rule adds, fall into groups joined by the added bonds, and
// each group ends up in one complex unless the rule deletes a bond or a
// molecule in it.  A product pattern spread over two groups can never form.
// A group the rule writes into two product patterns, and deletes nothing
// in, can never come apart.  Everything else is decided per event.  The
// bond-by-bond checks decide it exactly when every reactant pattern is held
// together by its own bonds, its deleted bonds cut it into at most two
// pieces, and the rule deletes no molecule out of a complex: each piece is
// then one product pattern's, and testing the bonds between the two pieces
// tests the pieces.  Otherwise the engine splits the whole post-reaction
// graph.  A rule the Map does not fully resolve gets no static verdict.
void classify_product_split(Rule& rule) {
  // A molecule deleted without the keyword may leave a species the rule does
  // not write, whatever the rest of the rule, so it always takes the split.
  rule.checks_product_split =
      std::any_of(rule.operations.begin(), rule.operations.end(), [](const RuleOp& op) {
        return op.type == OpType::DeleteMolecule && op.delete_requires_product_count;
      });
  auto const& rp = rule.reactant_pattern;
  auto const& pp = rule.product_pattern;
  int const n_rp = static_cast<int>(rule.reactant_pattern_starts.size());
  int const n_rmol = static_cast<int>(rp.molecules.size());
  int const n_pmol = static_cast<int>(pp.molecules.size());
  int const n_pp = rule.n_product_patterns;
  if (static_cast<int>(rule.reactant_mol_to_product_mol.size()) != n_rmol ||
      static_cast<int>(rule.product_pattern_starts.size()) != n_pp)
    return;
  auto rp_of = [&](int mi) {
    int r = -1;
    for (int i = 0; i < n_rp; ++i)
      if (rule.reactant_pattern_starts[i] <= mi)
        r = i;
    return r;
  };
  auto find = [](std::vector<int>& parent, int x) {
    while (parent[x] != x)
      x = parent[x] = parent[parent[x]];
    return x;
  };
  auto fresh = [](int n) {
    std::vector<int> parent(n);
    for (int i = 0; i < n; ++i)
      parent[i] = i;
    return parent;
  };

  // The molecules the rule deletes, and whether it deletes one out of a
  // complex rather than the whole species.
  std::vector<char> deleted(n_rmol, 0);
  bool deletes_from_complex = false;
  for (const auto& op : rule.operations) {
    if (op.type != OpType::DeleteMolecule)
      continue;
    int const mi = op.delete_pattern_mol_idx;
    if (mi < 0 || mi >= n_rmol)
      return;
    if (op.delete_connected) {
      for (int m = 0; m < n_rmol; ++m)
        if (rp_of(m) == rp_of(mi))
          deleted[m] = 1;
    } else {
      deleted[mi] = 1;
      deletes_from_complex = true;
    }
  }

  // Group nodes: one per reactant pattern, then one per product molecule
  // (used only for the ones the rule adds).
  int const n_nodes = n_rp + n_pmol;
  std::vector<int> node_of(n_pmol, -1);
  for (int mi = 0; mi < n_rmol; ++mi) {
    int const pm = rule.reactant_mol_to_product_mol[mi];
    if (pm >= 0 && pm < n_pmol)
      node_of[pm] = rp_of(mi);
    else if (deleted[mi] == 0)
      return; // the Map places this molecule nowhere
  }
  for (const auto& op : rule.operations)
    if (op.type == OpType::AddMolecule && op.add_product_mol_idx >= 0 &&
        op.add_product_mol_idx < n_pmol)
      node_of[op.add_product_mol_idx] = n_rp + op.add_product_mol_idx;
  for (int const node : node_of)
    if (node < 0)
      return; // a product molecule that comes from nowhere

  std::vector<int> group = fresh(n_nodes);
  auto end_node = [&](int flat, int product_mol) {
    if (flat >= 0) {
      int const mi = rp.mol_of_flat(flat);
      return mi >= 0 ? rp_of(mi) : -1;
    }
    return (product_mol >= 0 && product_mol < n_pmol) ? node_of[product_mol] : -1;
  };
  for (const auto& op : rule.operations) {
    if (op.type != OpType::AddBond)
      continue;
    int const a = end_node(op.comp_flat_a, op.product_mol_a);
    int const b = end_node(op.comp_flat_b, op.product_mol_b);
    if (a < 0 || b < 0)
      return;
    group[find(group, a)] = find(group, b);
  }
  std::vector<char> cut(n_nodes, 0); // by group root
  for (const auto& op : rule.operations) {
    if (op.type == OpType::DeleteBond) {
      for (int const flat : {op.comp_flat_a, op.comp_flat_b}) {
        int const mi = rp.mol_of_flat(flat);
        if (mi >= 0)
          cut[find(group, rp_of(mi))] = 1;
      }
    } else if (op.type == OpType::DeleteMolecule) {
      cut[find(group, rp_of(op.delete_pattern_mol_idx))] = 1;
    }
  }

  // Each product pattern's group, and each group's product pattern (-2 for
  // two or more).
  std::vector<int> group_of_pattern(n_pp, -1);
  std::vector<int> pattern_of_group(n_nodes, -1);
  bool never_join = false;
  for (int pm = 0; pm < n_pmol; ++pm) {
    int const p = rule.product_pattern_of_mol(pm);
    if (p < 0)
      return;
    int const g = find(group, node_of[pm]);
    if (group_of_pattern[p] < 0)
      group_of_pattern[p] = g;
    else if (group_of_pattern[p] != g)
      never_join = true;
    if (pattern_of_group[g] == -1)
      pattern_of_group[g] = p;
    else if (pattern_of_group[g] != p)
      pattern_of_group[g] = -2;
  }
  bool never_split = false;
  bool plus_open = false; // a `+` some event could break
  for (int g = 0; g < n_nodes; ++g) {
    if (pattern_of_group[g] != -2)
      continue;
    if (cut[g] != 0)
      plus_open = true;
    else
      never_split = true;
  }

  // A `.` some event could break: a product pattern its own bonds do not
  // hold together, in a group the rule cuts.
  std::vector<int> held = fresh(n_pmol);
  for (const auto& b : pp.bonds) {
    int const a = pp.mol_of_flat(b.comp_flat_a);
    int const c = pp.mol_of_flat(b.comp_flat_b);
    if (a >= 0 && c >= 0)
      held[find(held, a)] = find(held, c);
  }
  bool dot_open = false;
  for (int pm = 0; pm < n_pmol; ++pm) {
    int const p = rule.product_pattern_of_mol(pm);
    int const first = rule.product_pattern_starts[p];
    if (find(held, pm) != find(held, first) && cut[group_of_pattern[p]] != 0)
      dot_open = true;
  }

  // Can the bond-by-bond checks decide the rule?  Each reactant pattern must
  // be held together by its own bonds and cut by its deleted bonds into at
  // most two pieces.
  bool by_bond = !deletes_from_complex;
  std::vector<int> whole = fresh(n_rmol);
  std::vector<int> after = fresh(n_rmol);
  for (const auto& b : rp.bonds) {
    int const a = rp.mol_of_flat(b.comp_flat_a);
    int const c = rp.mol_of_flat(b.comp_flat_b);
    if (a < 0 || c < 0)
      continue;
    whole[find(whole, a)] = find(whole, c);
    bool const broken =
        std::any_of(rule.operations.begin(), rule.operations.end(), [&](const RuleOp& op) {
          return op.type == OpType::DeleteBond &&
                 ((op.comp_flat_a == b.comp_flat_a && op.comp_flat_b == b.comp_flat_b) ||
                  (op.comp_flat_a == b.comp_flat_b && op.comp_flat_b == b.comp_flat_a));
        });
    if (!broken)
      after[find(after, a)] = find(after, c);
  }
  for (int r = 0; r < n_rp && by_bond; ++r) {
    std::set<int> wholes;
    std::set<int> pieces;
    for (int mi = 0; mi < n_rmol; ++mi) {
      if (rp_of(mi) != r || deleted[mi] != 0)
        continue;
      wholes.insert(find(whole, mi));
      pieces.insert(find(after, mi));
    }
    by_bond = wholes.size() <= 1 && pieces.size() <= 2;
  }

  rule.products_never_join = never_join;
  rule.products_never_split = never_split;
  rule.checks_product_split = rule.checks_product_split || ((plus_open || dot_open) && !by_bond);
}

// Resolve TFUN counter source
TfunCounterSource resolve_tfun_counter(const std::string& ctr_name,
                                       const std::unordered_map<std::string, double>& params,
                                       const std::unordered_set<std::string>& obs_names,
                                       const std::unordered_map<std::string, int>& func_index) {
  if (ctr_name == "time" || ctr_name == "t" || ctr_name == "time()" || ctr_name == "t()")
    return TfunCounterSource::Time;
  if (params.count(ctr_name))
    return TfunCounterSource::Parameter;
  if (obs_names.count(ctr_name))
    return TfunCounterSource::Observable;
  if (func_index.count(ctr_name))
    return TfunCounterSource::Function;
  throw std::runtime_error("TFUN counter '" + ctr_name +
                           "' does not resolve to time, parameter, observable, or function");
}

// The order RM keeps a component's states in: numeric states by value and
// before any other, the others by string, so that index-based
// increment/decrement follows the natural ordering.
bool state_order_less(const std::string& a, const std::string& b) {
  // Try numeric comparison first.  clang-analyzer's path-sensitive checker
  // occasionally flags `a.c_str()` / `b.c_str()` here as use-after-move via
  // std::sort's swap path, but the comparator only reads the operands.
  // `strtol`'s endptr parameter is `char**`, so these cannot be
  // `const char*` however read-only they are here — misc-const-correctness
  // does not model the out-param's type requirement.
  char* ea = nullptr; // NOLINT(misc-const-correctness)
  char* eb = nullptr; // NOLINT(misc-const-correctness)
  // NOLINTBEGIN(clang-analyzer-cplusplus.Move)
  long const va = std::strtol(a.c_str(), &ea, 10);
  long const vb = std::strtol(b.c_str(), &eb, 10);
  // NOLINTEND(clang-analyzer-cplusplus.Move)
  bool const a_num = (ea != a.c_str() && *ea == '\0');
  bool const b_num = (eb != b.c_str() && *eb == '\0');
  if (a_num && b_num)
    return va < vb;
  if (a_num)
    return true; // numbers before non-numbers
  if (b_num)
    return false;
  return a < b;
}

// Gives every component of a set of equivalent (same-named) components the
// union of the set's states, in state_order_less order.
//
// RM reads a state index against two lists: a rule or observable pattern
// resolves its state against the first component of the name
// (MoleculeType::comp_index_by_name), and a seed species, and the Fixed
// species clamp, against the component's own.  They agree only when every
// component of a set lists the same states.  A declared molecule type does:
// BNG2.pl refuses `C(s~0~1,s~a~b)`, and writes `C(s~0~1,s~1~0)` with one
// list.  A type BNG2.pl infers, from a model with no `molecule types` block,
// need not: with the seed `C(s~1,s~0)` and rules that move either `s`, it
// lists the states each position is written with, `0 1` and `1`, and the
// seed's `s~1` was read as `s~0` by every pattern.  BioNetGen's equivalent
// components are interchangeable, so any state of the set can sit on any of
// them, and the union is the type's state list.
void unify_equivalent_state_lists(MoleculeType& mt) {
  auto& comps = mt.components;
  for (std::size_t i = 0; i < comps.size(); ++i) {
    bool first_of_name = true;
    for (std::size_t j = 0; j < i; ++j) {
      if (comps[j].name == comps[i].name) {
        first_of_name = false;
        break;
      }
    }
    if (!first_of_name)
      continue;
    std::vector<std::string> states = comps[i].allowed_states;
    bool differ = false;
    for (std::size_t j = i + 1; j < comps.size(); ++j) {
      if (comps[j].name != comps[i].name || comps[j].allowed_states == comps[i].allowed_states)
        continue;
      differ = true;
      for (const auto& st : comps[j].allowed_states)
        if (std::find(states.begin(), states.end(), st) == states.end())
          states.push_back(st);
    }
    if (!differ)
      continue;
    std::sort(states.begin(), states.end(), state_order_less);
    for (std::size_t j = i; j < comps.size(); ++j)
      if (comps[j].name == comps[i].name)
        comps[j].allowed_states = states;
  }
}

// Compile every pattern the engine matches (compile_components): the
// reactant patterns, the include / exclude lists and the observables.  Run
// last, on the finished model, and here rather than on first use because
// replicates on several threads read one Model.  Product patterns are not
// matched, and energy patterns have a matcher of their own.
void compile_patterns(Model& model) {
  auto compile = [&](Pattern& pat) {
    for (auto& pm : pat.molecules)
      if (pm.type_index >= 0)
        compile_components(model.molecule_types[pm.type_index], pm);
  };
  for (auto& rule : model.rules) {
    compile(rule.reactant_pattern);
    for (auto& constraint : rule.constraints)
      for (auto& pat : constraint.patterns)
        compile(pat);
  }
  for (auto& obs : model.observables)
    for (auto& pat : obs.patterns)
      compile(pat);
}

// Whether the comment BNG2 heads its XML with names 2.9.4 or 2.9.5 (see
// Model::and_gives_last): `<!-- Created by BioNetGen 2.9.5  -->`.
bool from_bng2_294_or_295(const std::string& xml_text) {
  std::string const lead = "<!-- Created by BioNetGen ";
  auto const at = xml_text.find(lead);
  if (at == std::string::npos || at > xml_text.find("<model"))
    return false;
  auto const from = at + lead.size();
  auto const version = xml_text.substr(from, xml_text.find(' ', from) - from);
  return version == "2.9.4" || version == "2.9.5";
}

// Main model loading function
Model load_model(const std::string& xml_path,
                 std::vector<UnsupportedFeature>* unsupported_out = nullptr) {
  // Read XML file
  std::ifstream in(xml_path);
  if (!in.is_open())
    throw std::runtime_error("Cannot open XML file '" + xml_path + "'");
  std::string xml_text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();

  bool const and_gives_last = from_bng2_294_or_295(xml_text);
  XmlParser parser(std::move(xml_text));
  XmlNode const root = parser.parse_document();

  // Navigate to <model>
  const XmlNode* model_node = nullptr;
  if (root.name == "model") {
    model_node = &root;
  } else {
    // SBML wrapper: <sbml><model>...</model></sbml>
    model_node = find_child(root, "model");
    if (!model_node)
      throw std::runtime_error("XML: cannot find <model> element");
  }

  Model model;
  model.xml_path = xml_path;
  model.and_gives_last = and_gives_last;
  auto xml_dir = std::filesystem::path(xml_path).parent_path();

  // Load-time ExprTk evaluator.  Used for the parameter cascade below
  // and, further down, for Ele/MM rate constants and initial-species
  // concentrations.  Its variables are bound by address into
  // model.parameters; that map is fully populated (every parameter
  // seeded to 0) before any expression is compiled, so no binding goes
  // stale.  This evaluator is LOCAL to load_model: the returned Model
  // is move-constructed by the caller, which relocates model.parameters,
  // so the simulator's Impl builds its own param_eval_ afterwards (see
  // Impl::build_param_evaluator).
  bngsim::ExprTkEvaluator load_eval;
  std::unordered_map<std::string, int> load_eval_ids;

  // ---- 1. Parameters ----
  auto* param_list = find_child(*model_node, "ListOfParameters");
  if (param_list) {
    // Phase 1: register every parameter (value seeded to 0) so the
    // evaluator has all variables bound before any expression compiles.
    for (auto& pn : param_list->children) {
      if (pn.name != "Parameter")
        continue;
      auto id = need_attr(pn, "id");
      auto val_str = need_attr(pn, "value");
      if (model.parameters.find(id) == model.parameters.end()) {
        model.parameters[id] = 0.0;
        model.parameter_names_ordered.push_back(id);
        load_eval.define_variable(id, &model.parameters[id]);
      }
      model.parameter_value_attrs[id] = val_str;
      // The symbolic twin, kept for the set_param cascade only (issue #23).
      // Load-time resolution below stays on `value` for NFsim parity.
      auto expr_str = opt_attr(pn, "expr");
      if (!expr_str.empty())
        model.parameter_expr_attrs[id] = expr_str;
    }
    // Phase 2: compile each value and note the parameters it reads.  A
    // value that does not compile (an undefined symbol, a distrib_* draw,
    // a syntax error) is refused: it used to be warned about and loaded as
    // 0.  BNG2.pl 2.9.5 refuses one in BNGL ("Parameter 'foo' is referenced
    // but not defined"), and NFsim 2.0.1 refuses any value in the XML that
    // is not a number ("I couldn't understand your parameter").  A value
    // BNG2 wrote as "NaN" or "Inf" is that number, unless a parameter
    // carries the name.
    std::unordered_map<const double*, const std::string*> name_at;
    for (const auto& name : model.parameter_names_ordered)
      name_at.emplace(&model.parameters.at(name), &name);
    std::unordered_map<std::string, std::optional<double>> literal_of;
    std::unordered_map<std::string, int> value_id;
    std::unordered_map<std::string, std::vector<const std::string*>> reads;
    for (const auto& name : model.parameter_names_ordered) {
      const auto& val_str = model.parameter_value_attrs.at(name);
      // A value or expr that reads time() is refused (issue #204): neither
      // load nor the set_param cascade has a clock to give it.
      if (reads_load_clock(val_str, model))
        throw clock_read_error("parameter '" + name + "'", val_str);
      if (auto const eit = model.parameter_expr_attrs.find(name);
          eit != model.parameter_expr_attrs.end() && reads_load_clock(eit->second, model))
        throw clock_read_error("parameter '" + name + "' expr", eit->second);
      if (model.parameters.count(val_str) == 0) {
        if (auto const literal = nonfinite_literal(val_str)) {
          literal_of.emplace(name, literal);
          continue;
        }
      }
      try {
        int const id = compile_cached(val_str, load_eval, load_eval_ids);
        value_id.emplace(name, id);
        auto& deps = reads[name];
        for (const double* addr : load_eval.referenced_variable_addresses(id))
          if (auto const nit = name_at.find(addr); nit != name_at.end())
            deps.push_back(nit->second);
      } catch (const std::exception& e) {
        std::string msg = "parameter '";
        msg += name;
        msg += "' (";
        msg += val_str;
        msg += ") cannot be evaluated: ";
        msg += e.what();
        throw std::runtime_error(msg);
      }
    }
    // Phase 3: order the parameters so each comes after those it reads,
    // which settles forward references and chains declared in any order
    // (`P3 = 2*P2; P2 = P1; P1 = 1`), and refuse a dependency cycle.  A
    // cycle used to be warned about only when the fixed-point passes that
    // stood here failed to settle (`a = b+1; b = a+1`); one that settled
    // (`a = b; b = a`, or `a = 2*a`) loaded as 0 without a word.  BNG2.pl
    // 2.9.5 refuses both ("Function dependency cycle: b -> a -> b",
    // "Parameter a is defined recursively").
    enum class Visit : unsigned char { kOpen, kDone };
    std::unordered_map<std::string, Visit> visit;
    std::vector<std::string> eval_order;
    std::vector<std::string> path;
    std::function<void(const std::string&)> const order_from = [&](const std::string& name) {
      if (auto const vit = visit.find(name); vit != visit.end()) {
        if (vit->second == Visit::kDone)
          return;
        std::string msg = "parameter '";
        msg += name;
        msg += "' (";
        msg += model.parameter_value_attrs.at(name);
        msg += ") depends on itself: ";
        for (auto it = std::find(path.begin(), path.end(), name); it != path.end(); ++it) {
          msg += *it;
          msg += " -> ";
        }
        msg += name;
        throw std::runtime_error(msg);
      }
      visit[name] = Visit::kOpen;
      path.push_back(name);
      if (auto const rit = reads.find(name); rit != reads.end())
        for (const std::string* dep : rit->second)
          order_from(*dep);
      path.pop_back();
      visit[name] = Visit::kDone;
      eval_order.push_back(name);
    };
    for (const auto& name : model.parameter_names_ordered)
      order_from(name);
    for (const auto& name : eval_order) {
      auto const lit = literal_of.find(name);
      model.parameters.at(name) =
          lit != literal_of.end() ? *lit->second : load_eval.evaluate(value_id.at(name));
    }
    refuse_nan_parameters(model, {});
  }

  // ---- 2. MoleculeTypes ----
  auto* mt_list = find_child(*model_node, "ListOfMoleculeTypes");
  if (mt_list) {
    for (auto& mtn : mt_list->children) {
      if (mtn.name != "MoleculeType")
        continue;
      MoleculeType mt;
      mt.id = need_attr(mtn, "id");
      mt.name = mt.id;

      auto* ct_list = find_child(mtn, "ListOfComponentTypes");
      if (ct_list) {
        for (auto& ctn : ct_list->children) {
          if (ctn.name != "ComponentType")
            continue;
          MoleculeTypeComponent comp;
          comp.name = need_attr(ctn, "id");
          auto* states = find_child(ctn, "ListOfAllowedStates");
          if (states) {
            for (auto& sn : states->children) {
              if (sn.name != "AllowedState")
                continue;
              auto sid = need_attr(sn, "id");
              // PLUS/MINUS are pseudo-states for increment/decrement operations
              if (sid == "PLUS" || sid == "MINUS")
                continue;
              comp.allowed_states.push_back(sid);
            }
            // Sort states so that index-based increment/decrement follows the
            // natural ordering.
            std::sort(comp.allowed_states.begin(), comp.allowed_states.end(), state_order_less);
          }
          mt.components.push_back(std::move(comp));
        }
      }
      unify_equivalent_state_lists(mt);

      model.molecule_type_index[mt.name] = static_cast<int>(model.molecule_types.size());
      model.molecule_types.push_back(std::move(mt));
    }
  }

  // ---- 3. Species (seed) ----
  auto* sp_list = find_child(*model_node, "ListOfSpecies");
  if (sp_list) {
    for (auto& spn : sp_list->children) {
      if (spn.name != "Species")
        continue;
      SpeciesInit si;
      si.id = need_attr(spn, "id");
      si.name = opt_attr(spn, "name");
      auto conc_str = opt_attr(spn, "concentration");
      if (conc_str.empty())
        conc_str = opt_attr(spn, "count");
      si.concentration_expr = conc_str;
      if (reads_load_clock(conc_str, model))
        throw clock_read_error("XML: " + xml_owner("species", si.id, si.name) + ": amount",
                               conc_str);
      si.concentration = resolve_cached(conc_str, load_eval, load_eval_ids);

      // Map XML IDs to (mol_idx, comp_idx) within this species
      std::unordered_map<std::string, std::pair<int, int>> id_map;

      auto* mol_list = find_child(spn, "ListOfMolecules");
      if (mol_list) {
        for (auto& mn : mol_list->children) {
          if (mn.name != "Molecule")
            continue;
          SpeciesInitMol sim;
          sim.type_name = need_attr(mn, "name");
          sim.type_index = model.mol_type_index(sim.type_name);

          auto mol_xml_id = need_attr(mn, "id");
          // A type the model does not declare would leave type_index at -1,
          // which seeding reads as an index (issue #205).  BNG2 never writes
          // such a species: it refuses one at parse.
          if (sim.type_index < 0)
            throw std::runtime_error("XML: " + xml_owner("species", si.id, si.name) +
                                     ": molecule '" + mol_xml_id + "' is of type '" +
                                     sim.type_name + "', which the model does not declare");
          int const mol_idx = static_cast<int>(si.molecules.size());
          id_map[mol_xml_id] = {mol_idx, -1};

          auto* cl = find_child(mn, "ListOfComponents");
          if (cl) {
            for (auto& cn : cl->children) {
              if (cn.name != "Component")
                continue;
              auto cname = need_attr(cn, "name");
              auto cstate = opt_attr(cn, "state");
              auto comp_xml_id = opt_attr(cn, "id");

              int const comp_idx = static_cast<int>(sim.comp_states.size());
              if (!comp_xml_id.empty())
                id_map[comp_xml_id] = {mol_idx, comp_idx};

              sim.comp_states.emplace_back(cname, cstate);
            }
          }
          check_seed_components(model.molecule_types[sim.type_index], sim,
                                xml_owner("species", si.id, si.name), mol_xml_id);
          si.molecules.push_back(std::move(sim));
        }
      }

      // Bonds in species.  Sometimes nested under <ListOfMolecules>
      // (older BNG2 emit shape).  Guard the fallback against a missing
      // <ListOfMolecules>: a degenerate <Species> without one would
      // null-deref `*mol_list`.  BNG2 doesn't emit such species, but
      // hand-crafted XML might.
      auto* bl = find_child(spn, "ListOfBonds");
      if (!bl && mol_list)
        bl = find_child(*mol_list, "ListOfBonds");
      if (bl) {
        std::string const owner = xml_owner("species", si.id, si.name);
        std::set<std::pair<int, int>> bonded;
        auto const component_text = [&](std::pair<int, int> end) {
          const auto& mol = si.molecules[end.first];
          return mol.type_name + "(" + mol.comp_states[end.second].first + ")";
        };
        for (auto& bn : bl->children) {
          if (bn.name != "Bond")
            continue;
          auto const [e1, e2] = bond_ends(bn, id_map, owner, "species", bonded, component_text);
          SpeciesInitBond bond;
          bond.mol_a = e1.first;
          bond.comp_a = e1.second;
          bond.mol_b = e2.first;
          bond.comp_b = e2.second;
          si.bonds.push_back(bond);
        }
      }

      // Fixed="1" attribute: build a FixedSpecies descriptor for the
      // engine's replenish_fixed_species path.  Currently-implemented
      // scope (see FixedSpecies comment in model.hpp): single
      // molecule, no bonds, at most one Fixed per MoleculeType.  Scope violations are
      // surfaced separately by scan_unsupported() as Error-level
      // warnings; we silently skip building the descriptor here so
      // --ignore-unsupported can degrade to a no-replenish fallback
      // (loud wrong rather than Tier-0 refused).
      int const init_idx = static_cast<int>(model.initial_species.size());
      bool const is_fixed = (opt_attr(spn, "Fixed") == "1");
      if (is_fixed && si.molecules.size() == 1 && si.bonds.empty()) {
        int const mt_idx = si.molecules[0].type_index;
        bool duplicate = false;
        for (auto& existing : model.fixed_species) {
          if (existing.mol_type_idx == mt_idx) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate && mt_idx >= 0) {
          FixedSpecies fs;
          fs.source_init_idx = init_idx;
          fs.mol_type_idx = mt_idx;
          fs.target_count = seed_copies(si.concentration, si.name);
          const auto& mtype = model.molecule_types[mt_idx];
          // The states a copy holds, mapped as seeding maps them
          // (seed_component_mapping).  A stated component the seed gives no
          // state is seeded in its first state, as AgentPool::add_molecule
          // leaves it (BNG2.pl writes no such seed), so that is the state
          // the clamp holds it in.  Only a component with no states is left
          // at -1.  A state the type does not declare was refused above
          // (check_seed_components, issue #209).
          int const n_comps = static_cast<int>(mtype.components.size());
          fs.required_comp_state.assign(n_comps, -1);
          for (int ci = 0; ci < n_comps; ++ci)
            if (!mtype.components[ci].allowed_states.empty())
              fs.required_comp_state[ci] = 0;
          auto const cmap = seed_component_mapping(si.molecules[0], mtype);
          for (size_t i = 0; i < si.molecules[0].comp_states.size(); ++i) {
            const auto& cstate = si.molecules[0].comp_states[i].second;
            int const actual_ci = cmap[i];
            if (actual_ci < 0 || cstate.empty())
              continue;
            int const sidx = mtype.state_index(actual_ci, cstate);
            if (sidx >= 0)
              fs.required_comp_state[actual_ci] = sidx;
          }
          // Group the components into sets of equivalent (same-named)
          // components and sort each set's states (issue #191): the clamp
          // compares a set's states as a multiset, not in written order.
          // unify_equivalent_state_lists gave a set's components one state
          // list, so a set is all stated (kept) or all stateless (nothing
          // to compare, dropped).  Sets of one component go first: they
          // are the cheap test, and reject most molecules that are not
          // copies before a larger set is sorted.
          for (int ci = 0; ci < n_comps; ++ci) {
            const auto& cname = mtype.components[ci].name;
            bool seen = false;
            for (int cj = 0; cj < ci; ++cj) {
              if (mtype.components[cj].name == cname) {
                seen = true;
                break;
              }
            }
            if (seen || mtype.components[ci].allowed_states.empty())
              continue;
            FixedSpecies::EquivalentComponents set;
            for (int cj = ci; cj < n_comps; ++cj) {
              if (mtype.components[cj].name != cname)
                continue;
              set.comps.push_back(cj);
              set.states.push_back(fs.required_comp_state[cj]);
            }
            std::sort(set.states.begin(), set.states.end());
            fs.match_sets.push_back(std::move(set));
          }
          std::stable_partition(fs.match_sets.begin(), fs.match_sets.end(),
                                [](const auto& set) { return set.comps.size() == 1; });
          model.fixed_species.push_back(std::move(fs));
        }
      }

      model.initial_species.push_back(std::move(si));
    }
  }

  // ---- 4. Observables (must be before rules) ----
  std::unordered_set<std::string> obs_name_set;
  auto* obs_list = find_child(*model_node, "ListOfObservables");
  if (obs_list) {
    for (auto& on : obs_list->children) {
      if (on.name != "Observable")
        continue;
      Observable obs;
      obs.id = need_attr(on, "id");
      obs.name = need_attr(on, "name");
      obs.type = need_attr(on, "type");

      auto* pat_list = find_child(on, "ListOfPatterns");
      if (pat_list) {
        std::string const owner = xml_owner("observable", obs.id, obs.name);
        for (auto& pn : pat_list->children) {
          if (pn.name != "Pattern")
            continue;
          std::unordered_map<std::string, std::pair<int, int>> id_flat;
          auto pat = parse_pattern(pn, model, id_flat, owner);

          // Species observable quantifier.  BNG2 writes one on a
          // Molecules pattern too, but its Observable::match never reads
          // it there: `Molecules M {MatchOnce}R()<2` counts every species
          // with an R.  Dropped, so the engine, which counts a {MatchOnce}
          // pattern per complex as it does a Species one, cannot apply it
          // (issue #218).
          auto rel = opt_attr(pn, "relation");
          auto qty = opt_attr(pn, "quantity");
          if (obs.type == "Species") {
            // The five relations BNG2 writes to XML (BNGL's `=` comes as
            // `==`).  Any other would count nothing at all, so it is refused.
            if (!rel.empty() && rel != "==" && rel != "<" && rel != "<=" && rel != ">" &&
                rel != ">=") {
              std::string msg = "XML: " + owner;
              msg += ": unknown quantity relation '";
              msg += rel;
              msg += '\'';
              throw std::runtime_error(msg);
            }
            if (!rel.empty())
              pat.relation = rel;
            if (!qty.empty())
              pat.quantity = std::stoi(qty);
          }

          // `{MatchOnce}` (issue #165).
          pat.match_once = xml_flag_set(opt_attr(pn, "matchOnce"));

          obs.patterns.push_back(std::move(pat));
        }
      }

      obs_name_set.insert(obs.name);
      model.observable_names_ordered.push_back(obs.name);
      model.observable_index[obs.name] = static_cast<int>(model.observables.size());
      model.observables.push_back(std::move(obs));
    }
  }

  // ---- 5. Functions ----
  // Observables a local function references both tagged and bare — RM
  // resolves them as tagged and warns (see the split below).
  std::vector<MixedScope> mixed_scope_observables;
  auto* func_list = find_child(*model_node, "ListOfFunctions");
  if (func_list) {
    for (auto& fn : func_list->children) {
      if (fn.name != "Function")
        continue;
      GlobalFunction gf;
      gf.name = need_attr(fn, "id");

      auto type_attr = opt_attr(fn, "type");

      // Parse arguments (local function support)
      auto* arg_list_fn = find_child(fn, "ListOfArguments");
      if (arg_list_fn) {
        for (auto& an : arg_list_fn->children) {
          if (an.name != "Argument")
            continue;
          gf.argument_names.push_back(need_attr(an, "id"));
        }
      }

      // Collect the observables this function references.  Which of them
      // are evaluated locally is decided further down, once the
      // expression text is in hand — `<ListOfReferences>` cannot answer it
      // (issue #38).
      std::vector<std::string> referenced_observables;
      auto* ref_list = find_child(fn, "ListOfReferences");
      if (ref_list) {
        for (auto& rn : ref_list->children) {
          if (rn.name != "Reference")
            continue;
          auto rtype = opt_attr(rn, "type");
          if (rtype == "Observable") {
            referenced_observables.push_back(need_attr(rn, "name"));
          }
        }
      }

      if (to_lower(type_attr) == "tfun") {
        // TFUN function
        gf.is_tfun = true;
        gf.tfun_counter_name = trim(opt_attr(fn, "ctrName"));
        auto method = parse_tfun_method(opt_attr(fn, "method"));

        auto file_attr = trim(opt_attr(fn, "file"));
        auto x_attr = opt_attr(fn, "xData");
        auto y_attr = opt_attr(fn, "yData");

        if (!file_attr.empty()) {
          // Search order for the .tfun data file, in priority order:
          //   1. <xml_dir>/<file>           — typical: BNG2 ran in-place on the BNGL,
          //                                    leaving XML and .tfun side by side.
          //   2. <xml_dir>/../<file>        — typical for our test harness: XML is
          //                                    generated to tests/.../xml/ but the
          //                                    .tfun lives next to the BNGL one
          //                                    directory up.
          // (Absolute file_attr paths bypass both searches via filesystem rules.)
          auto candidate1 = (xml_dir / file_attr).lexically_normal();
          auto candidate2 = (xml_dir / ".." / file_attr).lexically_normal();
          std::string tfun_path;
          std::error_code ec;
          // The two assignment targets look textually similar but
          // resolve to distinct paths (xml_dir/<file> vs xml_dir/../<file>);
          // the chain isn't a clone.
          // NOLINTNEXTLINE(bugprone-branch-clone)
          if (std::filesystem::exists(candidate1, ec)) {
            tfun_path = candidate1.string();
          } else if (std::filesystem::exists(candidate2, ec)) {
            tfun_path = candidate2.string();
          } else {
            tfun_path = candidate1.string(); // let from_file() raise the canonical error
          }
          gf.tfun = std::make_shared<TableFunction>(
              TableFunction::from_file(gf.name, tfun_path, gf.tfun_counter_name, method));
        } else {
          auto xs = parse_csv_doubles(x_attr, gf.name);
          auto ys = parse_csv_doubles(y_attr, gf.name);
          gf.tfun = std::make_shared<TableFunction>(gf.name, std::move(xs), std::move(ys),
                                                    gf.tfun_counter_name, method);
        }

        // Capture the wrapper expression (may contain __TFUN__VAL__).
        // Actual compilation happens at engine init (ExprTk), which refuses
        // an expression that won't compile, as for any function.
        auto* expr_node = find_child(fn, "Expression");
        if (expr_node && !expr_node->text.empty()) {
          gf.expression_text = trim(expr_node->text);
          // Replace __TFUN__VAL__ with the magic __tfun_NAME__ slot name.
          auto& et = gf.expression_text;
          // Two BNG2 emit conventions for the lookup-result sentinel:
          //   - BNG2 2.9.3 (uppercase TFUN()):   "__TFUN__VAL__" (13 chars)
          //   - BNG2 2.9.5, and the dev branch fix-tfun-has-tfuns-reset it
          //     came from (lowercase tfun()):    "__TFUN_VAL__"  (12 chars)
          // Neither form contains the other.
          std::string const slot = "__tfun_" + gf.name + "__";
          int n_lookups = 0;
          for (const auto& [sentinel, slen] :
               std::initializer_list<std::pair<const char*, std::size_t>>{
                   {"__TFUN__VAL__", 13},
                   {"__TFUN_VAL__", 12},
               }) {
            for (auto pos = et.find(sentinel); pos != std::string::npos;
                 pos = et.find(sentinel, pos + slot.size())) {
              et.replace(pos, slen, slot);
              ++n_lookups;
            }
          }
          // BNG2 writes the first table alone into the XML of a function
          // that reads several, so two lookups may be of one table or of
          // two, and the text is the same (issue #263).
          if (n_lookups > 1)
            throw std::runtime_error(
                "function '" + gf.name + "' has " + std::to_string(n_lookups) +
                " tfun() calls in one expression.  BNG2 writes only the first one's table into the "
                "XML, so what the others read is not known.  Give each tfun() a function of its "
                "own, and use those functions here");
        }
      } else {
        // Regular function — capture the expression source; the engine
        // compiles it (and surfaces any syntax error) at init time.
        auto* expr_node = find_child(fn, "Expression");
        if (expr_node && !expr_node->text.empty())
          gf.expression_text = trim(expr_node->text);
      }
      gf.expression_text = evaluator_text("function '" + gf.name + "'", gf.expression_text);

      // `reactant_N()` placeholder (see GlobalFunction::reactant_count_index).
      // Recognized by shape alone, since that is all BNG2 emits: the name
      // `reactant_` plus a single digit 1-9, no arguments, and no expression
      // body.  A function that has a body of its own is an ordinary function
      // whatever it is called, so the model keeps whatever it wrote.
      if (gf.expression_text.empty() && gf.argument_names.empty() && !gf.is_tfun &&
          gf.name.size() == 10 && gf.name.compare(0, 9, "reactant_") == 0 && gf.name[9] >= '1' &&
          gf.name[9] <= '9')
        gf.reactant_count_index = gf.name[9] - '0';

      split_observable_scope(gf, referenced_observables, &mixed_scope_observables);

      model.function_index[gf.name] = static_cast<int>(model.functions.size());
      model.functions.push_back(std::move(gf));
    }
  }

  // Resolve TFUN counter sources
  for (auto& gf : model.functions) {
    if (!gf.is_tfun)
      continue;
    gf.tfun_counter_source = resolve_tfun_counter(gf.tfun_counter_name, model.parameters,
                                                  obs_name_set, model.function_index);
  }

  // ---- 5b. EnergyPatterns (eBNGL) ----
  // Parse <ListOfEnergyPatterns> into an EnergyFunction so that any
  // `Arrhenius` energy rules can be expanded into conventional rules in the
  // ReactionRules loop below (Sekar load-time expansion — see
  // energy_expand.hpp).  A bare energy-pattern block paired with
  // Function-type rate laws (which inline the Boltzmann factors) needs no
  // expansion and is unaffected: the function is only consulted when a rule
  // declares RateLaw type="Arrhenius".
  EnergyFunction energy_fn;
  // Arrhenius energy rules whose shape RM does not expand (see
  // try_expand_arrhenius); surfaced as Tier-0 errors below.  And rules on
  // the exact path whose rate stays bounded, surfaced as warnings.
  std::vector<ArrheniusRefusal> refused_arrhenius;
  // Local rate laws RM cannot read each tag of where it sits (issue #183).
  RateLawRewrites rate_law_rewrites;
  std::vector<ArrheniusRefusal> slow_arrhenius;
  // The exact Arrhenius path reads molecules through these names whether or
  // not the model has energy patterns (an Arrhenius rule may carry only
  // reactant context).
  std::unordered_map<std::string, int> name_ids;
  intern_slot_names(model, name_ids);
  if (auto* ep_list = find_child(*model_node, "ListOfEnergyPatterns")) {
    for (auto& epn : ep_list->children) {
      if (epn.name != "EnergyPattern")
        continue;
      auto ep_id = opt_attr(epn, "id");
      auto ep_expr = opt_attr(epn, "expression");
      std::string const ep_energy =
          "XML: " + xml_owner("energy pattern", ep_id, opt_attr(epn, "pattern")) + ": energy";
      if (reads_load_clock(ep_expr, model))
        throw clock_read_error(ep_energy, ep_expr);
      ep_expr = evaluator_text(ep_energy, ep_expr);
      double const energy = resolve_cached(ep_expr, load_eval, load_eval_ids);
      // The graph lives under a <Pattern> child (BNG 2.9.3 and 2.9.5) or, in
      // older emit conventions, directly as <ListOfMolecules>/<ListOfBonds>.
      auto* pat_node = find_child(epn, "Pattern");
      std::unordered_map<std::string, std::pair<int, int>> ep_id_map;
      std::string const text = opt_attr(epn, "pattern");
      const Pattern pat = parse_pattern(pat_node != nullptr ? *pat_node : epn, model, ep_id_map,
                                        xml_owner("energy pattern", ep_id, text));
      energy_fn.add_pattern(pattern_to_energy_info(ep_id, text, energy, ep_expr, pat));
      model.arrhenius.patterns.push_back(compile_energy_pattern(pat, text.empty() ? ep_id : text,
                                                                energy, ep_expr, model, name_ids));
    }
  }
  SiteGraph const arrhenius_sites =
      energy_fn.empty() ? SiteGraph{} : collect_site_graph(*model_node, model);

  // ---- 6. ReactionRules ----
  auto* rr_list = find_child(*model_node, "ListOfReactionRules");
  std::unordered_set<std::string> const arrhenius_reverse = arrhenius_reverse_halves(rr_list);
  if (rr_list) {
    for (auto& rrn : rr_list->children) {
      if (rrn.name != "ReactionRule")
        continue;
      Rule rule;
      // The further rules an Arrhenius rule split by class becomes, if any.
      std::vector<std::shared_ptr<const ArrheniusExact>> arrhenius_classes;
      rule.id = need_attr(rrn, "id");
      rule.name = opt_attr(rrn, "name");
      if (rule.name.empty())
        rule.name = rule.id;
      std::string const rule_owner = xml_owner("rule", rule.id, rule.name);

      auto sym = trim(opt_attr(rrn, "symmetry_factor"));
      if (!sym.empty())
        rule.symmetry_factor = parse_c_double(sym, "Rule '" + rule.id + "' symmetry_factor");

      // ID map for component resolution across patterns
      std::unordered_map<std::string, std::pair<int, int>> reactant_id_map;
      std::unordered_set<std::string> reactant_pattern_ids; // IDs that are ReactantPattern-level
      std::vector<std::string> rp_id_list; // ReactantPattern IDs in order (for constraint matching)

      // Reactant patterns
      auto* rp_list = find_child(rrn, "ListOfReactantPatterns");
      int rp_count = 0;
      // One flag per reactant pattern: 1 = MatchOnce.  BNG2 writes the
      // attribute on the ReactantPattern; NFsim also reads it on the
      // ReactionRule, as a default each pattern's own attribute overrides.
      std::vector<char> rp_match_once;
      bool const rule_match_once = xml_flag_set(opt_attr(rrn, "matchOnce"));
      if (rp_list) {
        for (auto& rpn : rp_list->children) {
          if (rpn.name != "ReactantPattern")
            continue;
          int const mol_offset = static_cast<int>(rule.reactant_pattern.molecules.size());
          rule.reactant_pattern_starts.push_back(mol_offset);

          // Register ReactantPattern ID → first molecule in this pattern
          std::string const rp_match_once_attr = opt_attr(rpn, "matchOnce");
          rp_match_once.push_back(
              (rp_match_once_attr.empty() ? rule_match_once : xml_flag_set(rp_match_once_attr))
                  ? 1
                  : 0);

          auto rp_id = opt_attr(rpn, "id");
          if (!rp_id.empty()) {
            reactant_id_map[rp_id] = {mol_offset, -1};
            reactant_pattern_ids.insert(rp_id);
            rp_id_list.push_back(rp_id);
          }

          // Parse sub-pattern; its mol indices start from 0
          std::unordered_map<std::string, std::pair<int, int>> sub_id_map;
          auto sub = parse_pattern(rpn, model, sub_id_map, rule_owner);

          // Merge sub_id_map into reactant_id_map with offset
          for (auto& [id, pos] : sub_id_map)
            reactant_id_map[id] = {pos.first + mol_offset, pos.second};

          // Also adjust bond flat indices
          int const comp_offset = rule.reactant_pattern.flat_comp_count();
          for (auto& mol : sub.molecules)
            rule.reactant_pattern.molecules.push_back(std::move(mol));
          for (auto& b : sub.bonds) {
            b.comp_flat_a += comp_offset;
            b.comp_flat_b += comp_offset;
            rule.reactant_pattern.bonds.push_back(b);
          }

          ++rp_count;
        }
      }
      rule.molecularity = rp_count;

      // Product patterns
      std::unordered_map<std::string, std::pair<int, int>> product_id_map;
      std::vector<std::string> pp_id_list; // ProductPattern IDs in order
      auto* pp_list = find_child(rrn, "ListOfProductPatterns");
      rule.n_product_patterns = 0;
      if (pp_list) {
        for (auto& ppn : pp_list->children) {
          if (ppn.name != "ProductPattern")
            continue;
          auto pp_id = opt_attr(ppn, "id");
          if (!pp_id.empty())
            pp_id_list.push_back(pp_id);
          ++rule.n_product_patterns;
          int const mol_offset = static_cast<int>(rule.product_pattern.molecules.size());
          rule.product_pattern_starts.push_back(mol_offset);
          std::unordered_map<std::string, std::pair<int, int>> sub_id_map;
          auto sub = parse_pattern(ppn, model, sub_id_map, rule_owner);
          for (auto& [id, pos] : sub_id_map)
            product_id_map[id] = {pos.first + mol_offset, pos.second};
          int const comp_offset = rule.product_pattern.flat_comp_count();
          for (auto& mol : sub.molecules)
            rule.product_pattern.molecules.push_back(std::move(mol));
          for (auto& b : sub.bonds) {
            b.comp_flat_a += comp_offset;
            b.comp_flat_b += comp_offset;
            rule.product_pattern.bonds.push_back(b);
          }
        }
      }

      // Map: reactant -> product component mapping
      auto* map_node = find_child(rrn, "Map");
      int const n_rcomp = rule.reactant_pattern.flat_comp_count();
      int const n_rmol = static_cast<int>(rule.reactant_pattern.molecules.size());
      rule.reactant_to_product_map.assign(n_rcomp, -1);
      rule.reactant_mol_to_product_mol.assign(n_rmol, -1);
      if (map_node) {
        for (auto& mi : map_node->children) {
          if (mi.name != "MapItem")
            continue;
          auto src = need_attr(mi, "sourceID");
          auto tgt = opt_attr(mi, "targetID");
          if (tgt.empty())
            continue; // unmapped (deleted) component
          auto sit = reactant_id_map.find(src);
          auto tit = product_id_map.find(tgt);
          if (sit != reactant_id_map.end() && tit != product_id_map.end()) {
            if (sit->second.second >= 0 && tit->second.second >= 0) {
              int const src_flat =
                  rule.reactant_pattern.flat_index(sit->second.first, sit->second.second);
              int const tgt_flat =
                  rule.product_pattern.flat_index(tit->second.first, tit->second.second);
              if (src_flat >= 0 && src_flat < n_rcomp)
                rule.reactant_to_product_map[src_flat] = tgt_flat;
            } else if (sit->second.second < 0 && tit->second.second < 0 &&
                       reactant_pattern_ids.count(src) == 0 && sit->second.first < n_rmol) {
              rule.reactant_mol_to_product_mol[sit->second.first] = tit->second.first;
            }
          }
        }
      }
      // A Map that names only components still places their molecules.
      for (int flat = 0; flat < n_rcomp; ++flat) {
        int const mi = rule.reactant_pattern.mol_of_flat(flat);
        int const pm = rule.product_pattern.mol_of_flat(rule.reactant_to_product_map[flat]);
        if (mi >= 0 && pm >= 0 && rule.reactant_mol_to_product_mol[mi] < 0)
          rule.reactant_mol_to_product_mol[mi] = pm;
      }

      // Operations
      auto* ops_node = find_child(rrn, "ListOfOperations");
      if (ops_node) {
        // An operation that names nothing its rule holds would be dropped,
        // in whole or in part, and the rule would run doing other than the
        // XML says, so it is malformed XML, refused like a missing
        // attribute.  BNG2 never writes one, except the state "?" below.
        auto attr = [](const std::string& name, const std::string& value) {
          std::string out = name;
          out += "=\"";
          out += value;
          out += '"';
          return out;
        };
        auto bad_op = [&](const XmlNode& opn, const std::string& attrs, const std::string& why) {
          std::string msg = "XML: rule '";
          msg += rule.id;
          msg += '\'';
          if (rule.name != rule.id) {
            msg += " (";
            msg += rule.name;
            msg += ')';
          }
          msg += ": <";
          msg += opn.name;
          if (!attrs.empty()) {
            msg += ' ';
            msg += attrs;
          }
          msg += "> ";
          msg += why;
          return std::runtime_error(msg);
        };
        // The component a reactant id names, or nothing: the id may name a
        // molecule or a pattern, or nothing in the rule at all.
        auto reactant_component = [&](const std::string& id) -> const std::pair<int, int>* {
          auto it = reactant_id_map.find(id);
          return it != reactant_id_map.end() && it->second.second >= 0 ? &it->second : nullptr;
        };
        auto product_component = [&](const std::string& id) -> const std::pair<int, int>* {
          auto it = product_id_map.find(id);
          return it != product_id_map.end() && it->second.second >= 0 ? &it->second : nullptr;
        };
        // The product molecules the <Add> operations read so far make: the
        // only ones an AddBond may name by a product id, since the engine
        // resolves such an end through an Add that has already run.  BNG2
        // writes every Add before every AddBond.
        std::set<int> added;
        // Why an AddBond end that names product component `comp` of product
        // molecule `mol`, which no earlier Add makes, is malformed.
        auto product_end_problem = [&](int mol, int comp) {
          const auto& pm = rule.product_pattern.molecules[mol];
          int const flat = rule.product_pattern.flat_index(mol, comp);
          if (std::find(rule.reactant_to_product_map.begin(), rule.reactant_to_product_map.end(),
                        flat) != rule.reactant_to_product_map.end())
            return std::string("names a product component the rule maps from a reactant, which "
                               "BNG2 names by its reactant id");
          if (std::find(rule.reactant_mol_to_product_mol.begin(),
                        rule.reactant_mol_to_product_mol.end(),
                        mol) != rule.reactant_mol_to_product_mol.end())
            // BNG2 writes this for `A%1(x) + B(a) -> A%1(x,y!1).B(a!1)`, and
            // its network binds A(x), the component the reactant names
            // (RuleWorld/bionetgen#369).
            return "names " + pm.type_name + "(" + pm.components[comp].name +
                   "), which the product lists and its labeled reactant does not (or lists "
                   "fewer of): BNG2 writes this for a rule such as A%1(x) + B(a) -> "
                   "A%1(x,y!1).B(a!1), and its network then does not make the bond the rule "
                   "writes. List the component on the reactant too";
          return std::string("names a component of a product molecule no earlier <Add> of the "
                             "rule makes");
        };
        for (auto& opn : ops_node->children) {
          RuleOp op;

          if (opn.name == "StateChange") {
            op.type = OpType::StateChange;
            auto site = need_attr(opn, "site");
            const auto* at = reactant_component(site);
            if (at == nullptr)
              throw bad_op(opn, attr("site", site),
                           "names no component of the rule's reactant patterns");
            op.comp_flat = rule.reactant_pattern.flat_index(at->first, at->second);
            op.new_state = need_attr(opn, "finalState");
            const auto& pm = rule.reactant_pattern.molecules[at->first];
            const auto& pc = pm.components[at->second];
            std::string const comp_text = pm.type_name + "(" + pc.name + ")";
            std::string const attrs = attr("site", site) + " " + attr("finalState", op.new_state);
            int declared_states = 0;
            if (pm.type_index >= 0 && pc.comp_type_index >= 0)
              declared_states = static_cast<int>(model.molecule_types[pm.type_index]
                                                     .components[pc.comp_type_index]
                                                     .allowed_states.size());
            if (op.new_state == "PLUS" || op.new_state == "MINUS") {
              // NFsim's increment and decrement, through the declared states.
              if (declared_states == 0)
                throw bad_op(opn, attrs,
                             "steps the state of " + comp_text +
                                 ", which declares no states to step through (RM reads PLUS and "
                                 "MINUS as the steps, as NFsim does)");
              (op.new_state == "PLUS" ? op.is_increment : op.is_decrement) = true;
              op.new_state = "";
            } else if (op.new_state == "?") {
              // BNG2 writes this for a product component written `s~?` where
              // the reactant writes `s` or `s~u`, not `s~?`, and its network
              // then holds species whose component is in the state "?",
              // which the type does not declare (RuleWorld/bionetgen#368).
              throw bad_op(opn, attrs,
                           "sets " + comp_text +
                               " to no declared state: BNG2 writes this for a product "
                               "component written ~? where the reactant gives it no ~?, and "
                               "makes species in a state \"?\" the type does not declare. "
                               "Write the product component as the reactant writes it, or give "
                               "it one of the states its type declares");
            } else {
              if (pm.type_index >= 0 && pc.comp_type_index >= 0)
                op.new_state_index = model.molecule_types[pm.type_index].state_index(
                    pc.comp_type_index, op.new_state);
              if (op.new_state_index < 0)
                throw bad_op(opn, attrs,
                             "names a state the component " + comp_text + " does not declare");
            }
            rule.operations.push_back(std::move(op));

          } else if (opn.name == "AddBond") {
            op.type = OpType::AddBond;
            auto s1 = need_attr(opn, "site1");
            auto s2 = need_attr(opn, "site2");
            if (s1 == s2)
              throw bad_op(opn, attr("site1", s1) + " " + attr("site2", s2),
                           "bonds a component to itself");
            // Try reactant pattern first, then product pattern
            if (const auto* at = reactant_component(s1))
              op.comp_flat_a = rule.reactant_pattern.flat_index(at->first, at->second);
            if (const auto* at = reactant_component(s2))
              op.comp_flat_b = rule.reactant_pattern.flat_index(at->first, at->second);
            // If a site is on a product-pattern molecule (newly added),
            // store the product mol index and the molecule-TYPE component
            // index (not the pattern-local index) for fire-time resolution.
            if (op.comp_flat_a < 0) {
              const auto* at = product_component(s1);
              if (at == nullptr)
                throw bad_op(opn, attr("site1", s1), "names no component of the rule's patterns");
              if (added.count(at->first) == 0)
                throw bad_op(opn, attr("site1", s1), product_end_problem(at->first, at->second));
              op.product_mol_a = at->first;
              // The type component the <Add> made it (issue #223)
              op.product_comp_a =
                  rule.product_pattern.molecules[at->first].components[at->second].comp_type_index;
            }
            if (op.comp_flat_b < 0) {
              const auto* at = product_component(s2);
              if (at == nullptr)
                throw bad_op(opn, attr("site2", s2), "names no component of the rule's patterns");
              if (added.count(at->first) == 0)
                throw bad_op(opn, attr("site2", s2), product_end_problem(at->first, at->second));
              op.product_mol_b = at->first;
              op.product_comp_b =
                  rule.product_pattern.molecules[at->first].components[at->second].comp_type_index;
            }
            rule.operations.push_back(std::move(op));

          } else if (opn.name == "DeleteBond") {
            op.type = OpType::DeleteBond;
            auto s1 = need_attr(opn, "site1");
            auto s2 = need_attr(opn, "site2");
            const auto* at1 = reactant_component(s1);
            if (at1 == nullptr)
              throw bad_op(opn, attr("site1", s1),
                           "names no component of the rule's reactant patterns");
            const auto* at2 = reactant_component(s2);
            if (at2 == nullptr)
              throw bad_op(opn, attr("site2", s2),
                           "names no component of the rule's reactant patterns");
            op.comp_flat_a = rule.reactant_pattern.flat_index(at1->first, at1->second);
            op.comp_flat_b = rule.reactant_pattern.flat_index(at2->first, at2->second);
            // The engine breaks whatever bond site1 holds, so a pair the
            // pattern does not bond would break some other bond.
            if (std::none_of(
                    rule.reactant_pattern.bonds.begin(), rule.reactant_pattern.bonds.end(),
                    [&](const PatternBond& b) {
                      return (b.comp_flat_a == op.comp_flat_a && b.comp_flat_b == op.comp_flat_b) ||
                             (b.comp_flat_a == op.comp_flat_b && b.comp_flat_b == op.comp_flat_a);
                    }))
              throw bad_op(opn, attr("site1", s1) + " " + attr("site2", s2),
                           "names two components the rule's reactant pattern does not bond to "
                           "each other");
            // Parse ensureConnected: when "1", the bond break must leave
            // both molecules in the same complex (ring-bond-only unbinding).
            auto ec = opn.attributes.find("ensureConnected");
            if (ec != opn.attributes.end() && ec->second == "1")
              op.ensure_connected = true;
            rule.operations.push_back(std::move(op));

          } else if (opn.name == "Add") {
            op.type = OpType::AddMolecule;
            auto add_id = need_attr(opn, "id");
            // Find the molecule in product pattern
            auto pit = product_id_map.find(add_id);
            if (pit == product_id_map.end() || pit->second.second >= 0)
              throw bad_op(opn, attr("id", add_id),
                           "names no molecule of the rule's product patterns");
            if (std::find(rule.reactant_mol_to_product_mol.begin(),
                          rule.reactant_mol_to_product_mol.end(),
                          pit->second.first) != rule.reactant_mol_to_product_mol.end())
              throw bad_op(opn, attr("id", add_id),
                           "names a product molecule the rule maps from a reactant, not one it "
                           "makes");
            if (!added.insert(pit->second.first).second)
              throw bad_op(opn, attr("id", add_id),
                           "adds a product molecule an earlier <Add> of the rule adds");
            op.add_product_mol_idx = pit->second.first;
            auto& prod_mol = rule.product_pattern.molecules[pit->second.first];
            op.add_spec.type_index = prod_mol.type_index;
            const auto& mtype = model.molecule_types[prod_mol.type_index];
            // The molecule is made, not matched, so each component the
            // product lists is one component of it: the k-th of a name is
            // the type's k-th of that name, as a seed species' are
            // (seed_component_mapping).  parse_pattern resolved each to the
            // first of its name, which put every state and bond on that one
            // (issue #223).  The AddBonds after this <Add> in the rule's
            // operations read the index set here.
            std::vector<char> taken(mtype.components.size(), 0);
            for (auto& pc : prod_mol.components) {
              // A component its type does not declare would leave an
              // AddBond to it at type component -1.
              if (pc.comp_type_index < 0)
                throw bad_op(opn, attr("id", add_id),
                             "makes " + prod_mol.type_name + " with a component " +
                                 prod_mol.type_name + "(" + pc.name +
                                 ") its type does not declare");
              std::string const& cname = mtype.components[pc.comp_type_index].name;
              int ci = 0;
              while (ci < static_cast<int>(mtype.components.size()) &&
                     (taken[ci] != 0 || mtype.components[ci].name != cname))
                ++ci;
              if (ci == static_cast<int>(mtype.components.size())) {
                int listed = 0;
                for (const auto& other : prod_mol.components)
                  if (other.comp_type_index >= 0 &&
                      mtype.components[other.comp_type_index].name == cname)
                    ++listed;
                throw bad_op(opn, attr("id", add_id),
                             "makes " + prod_mol.type_name + " with " + std::to_string(listed) +
                                 " components " + prod_mol.type_name + "(" + cname +
                                 "), and its type declares " +
                                 std::to_string(declared_components(mtype, cname)));
              }
              taken[ci] = 1;
              // Its state index stands: components of one name share one
              // list of states (unify_equivalent_state_lists).
              pc.comp_type_index = ci;
              // BNG2 refuses to make a molecule in a wildcard or undeclared
              // state ("May not use wildcard for component state in species").
              if (!pc.required_state.empty() && pc.required_state_index < 0)
                throw bad_op(opn, attr("id", add_id),
                             "makes " + prod_mol.type_name + " with " + prod_mol.type_name + "(" +
                                 pc.name + ") in the state \"" + pc.required_state +
                                 "\", which its type does not declare");
              if (!pc.required_state.empty() && pc.required_state_index >= 0)
                op.add_spec.comp_states.emplace_back(ci, pc.required_state_index);
            }
            rule.operations.push_back(std::move(op));

          } else if (opn.name == "Delete") {
            op.type = OpType::DeleteMolecule;
            auto del_id = need_attr(opn, "id");
            auto del_mols = opt_attr(opn, "DeleteMolecules");
            // The id says what goes.  BNG2 names the ReactantPattern when the
            // rule drops every molecule of it without the DeleteMolecules
            // keyword, and then the whole species goes (RxnRule's MolDel gets
            // the pattern).  Otherwise it names each dropped molecule, and
            // only those go — with the keyword or without it, so a "0" on a
            // molecule id is not a whole-species delete: `C(x!1).D(x!1) ->
            // D(x)` keeps the D.  Reading every "0" as whole-species, as RM
            // did, deleted the D too.  Without the keyword BNG2 further
            // requires the remainder to form exactly the product patterns.
            bool const names_pattern = reactant_pattern_ids.count(del_id) != 0;
            op.delete_connected = names_pattern && del_mols != "1";
            op.delete_requires_product_count = !names_pattern && del_mols != "1";
            auto dit = reactant_id_map.find(del_id);
            if (dit == reactant_id_map.end() || dit->second.second >= 0)
              throw bad_op(opn, attr("id", del_id),
                           "names no molecule or pattern of the rule's reactant patterns");
            op.delete_pattern_mol_idx = dit->second.first;
            rule.operations.push_back(std::move(op));
          } else if (opn.name != "ChangeCompartment") {
            // ChangeCompartment needs compartments, which RM reports as
            // unsupported on their own.
            throw bad_op(opn, "",
                         "is not an operation RM knows: BNG2 writes StateChange, AddBond, "
                         "DeleteBond, Add, Delete and ChangeCompartment");
          }
        }
      }

      // Exclude/Include Reactants/Products constraints
      {
        struct ConstraintListDef {
          const char* element;
          bool is_exclude;
          bool is_product;
          const std::vector<std::string>* id_list;
        };
        ConstraintListDef cdefs[] = {
            {"ListOfExcludeReactants", true, false, &rp_id_list},
            {"ListOfIncludeReactants", false, false, &rp_id_list},
            {"ListOfExcludeProducts", true, true, &pp_id_list},
            {"ListOfIncludeProducts", false, true, &pp_id_list},
        };
        for (auto& cd : cdefs) {
          for (auto& child : rrn.children) {
            if (child.name != cd.element)
              continue;
            // The id attribute matches a ReactantPattern/ProductPattern id
            auto list_id = opt_attr(child, "id");
            int pat_idx = -1;
            for (int i = 0; i < static_cast<int>(cd.id_list->size()); ++i) {
              if ((*cd.id_list)[i] == list_id) {
                pat_idx = i;
                break;
              }
            }
            if (pat_idx < 0) {
              std::fprintf(stderr,
                           "Warning: %s id='%s' in rule '%s' does not "
                           "match any %s\n",
                           cd.element, list_id.c_str(), rule.name.c_str(),
                           cd.is_product ? "ProductPattern" : "ReactantPattern");
              continue;
            }
            // One constraint per list: its patterns are alternatives, OR'd
            // (Rule::Constraint).  Each pattern gets its own id map, which
            // parse_pattern resolves the pattern's bonds through.
            Rule::Constraint c;
            c.pattern_idx = pat_idx;
            c.is_exclude = cd.is_exclude;
            c.is_product = cd.is_product;
            for (auto& pn : child.children) {
              if (pn.name != "Pattern")
                continue;
              std::unordered_map<std::string, std::pair<int, int>> cpat_ids;
              c.patterns.push_back(parse_pattern(pn, model, cpat_ids, rule_owner));
            }
            if (!c.patterns.empty())
              rule.constraints.push_back(std::move(c));
          }
        }
      }

      // Before the rate law: an Arrhenius rule leaves the loop there.
      std::size_t const first_match_once_slot = model.match_once_slots.size();
      record_match_once_slots(rule, rp_match_once, model);

      // Rate law
      auto* rl_node = find_child(rrn, "RateLaw");
      if (rl_node) {
        auto rl_type = opt_attr(*rl_node, "type");
        auto totalrate = opt_attr(*rl_node, "totalrate");
        rule.rate_law.is_total_rate = (totalrate == "1");

        if (rl_type == "Arrhenius") {
          // eBNGL energy rule: either expand this direction into conventional
          // rules with pre-computed rates, pushed directly, or refuse it
          // (refused_arrhenius, surfaced as Tier-0 errors); either way the
          // rule itself is skipped.  On the exact path the rule stays itself,
          // with the local rate law try_expand_arrhenius gave it, and is
          // finalized below like any other.
          if (try_expand_arrhenius(rule, *rl_node, energy_fn, arrhenius_sites, arrhenius_reverse,
                                   model, load_eval, load_eval_ids, refused_arrhenius,
                                   slow_arrhenius, arrhenius_classes) == ArrheniusPath::Consumed)
            continue;
        }

        // Reactant pattern the single local-function argument is tagged on,
        // -1 until resolved.  Only consulted for the DOR1 normalization below.
        int local_arg_rp_idx = -1;

        // The local rate law as the XML makes it: one call for a Function,
        // two for a FunctionProduct, each Argument bound to what its value
        // names (issue #183).
        std::vector<TaggedCall> calls;
        auto const tag_target = [&](const std::string& argval) -> std::optional<TagTarget> {
          auto const it = reactant_id_map.find(argval);
          if (it == reactant_id_map.end())
            return std::nullopt;
          TagTarget t;
          int const mol_off = it->second.first;
          for (int k = 0; k < static_cast<int>(rule.reactant_pattern_starts.size()); ++k) {
            if (rule.reactant_pattern_starts[k] <= mol_off)
              t.pattern = k;
          }
          if (reactant_pattern_ids.count(argval) == 0U)
            t.molecule = mol_off;
          return t;
        };
        auto const tagged_call = [&](const std::string& fn, const XmlNode* list) {
          TaggedCall c;
          c.function = fn;
          if (list != nullptr) {
            for (const auto& an : list->children) {
              if (an.name != "Argument")
                continue;
              if (auto const t = tag_target(opt_attr(an, "value")))
                c.args[opt_attr(an, "id")] = *t;
            }
          }
          return c;
        };

        if (rl_type == "Ele") {
          rule.rate_law.type = RateLawType::Ele;
          auto* rc_list = find_child(*rl_node, "ListOfRateConstants");
          if (rc_list) {
            for (auto& rcn : rc_list->children) {
              if (rcn.name != "RateConstant")
                continue;
              auto val = need_attr(rcn, "value");
              if (reads_load_clock(val, model))
                throw clock_read_error("XML: " + rule_owner + ": rate constant", val);
              rule.rate_law.rate_expr = val;
              rule.rate_law.rate_value = resolve_cached(val, load_eval, load_eval_ids);
              break;
            }
          }
        } else if (rl_type == "Function") {
          rule.rate_law.type = RateLawType::Function;
          rule.rate_law.is_dynamic = true;
          rule.rate_law.function_name = opt_attr(*rl_node, "name");

          // Check for arguments (local function)
          auto* arg_list = find_child(*rl_node, "ListOfArguments");
          if (arg_list && !arg_list->children.empty()) {
            rule.rate_law.is_local = true;
            // Determine if the argument is bound to a molecule or a pattern.
            // Molecule IDs (e.g. "RR7_RP1_M1") are in reactant_id_map but
            // NOT in reactant_pattern_ids. Pattern IDs (e.g. "RR9_RP1") are
            // in both. Both have comp_index == -1 so we cannot distinguish
            // them by comp_index alone.
            for (auto& an : arg_list->children) {
              auto argval = opt_attr(an, "value");
              if (!argval.empty()) {
                auto rit = reactant_id_map.find(argval);
                if (rit != reactant_id_map.end() &&
                    reactant_pattern_ids.find(argval) == reactant_pattern_ids.end()) {
                  rule.rate_law.local_arg_is_molecule = true;
                  rule.rate_law.local_tag_mol = rit->second.first;
                } else if (rit == reactant_id_map.end()) {
                  std::fprintf(stderr,
                               "Warning: local function arg '%s' in "
                               "rule '%s' not found in reactant_id_map; defaulting to "
                               "complex-wide scope\n",
                               argval.c_str(), rule.name.c_str());
                }
                // Which reactant pattern carries the tag?  Irrelevant for a
                // unimolecular rule (there is only one) but load-bearing for
                // the DOR1 normalization below, which has to know whether the
                // per-instance factor belongs on the A or the B sampler slot.
                if (rit != reactant_id_map.end()) {
                  int const mol_off = rit->second.first;
                  for (int k = 0; k < static_cast<int>(rule.reactant_pattern_starts.size()); ++k) {
                    if (rule.reactant_pattern_starts[k] <= mol_off)
                      local_arg_rp_idx = k;
                  }
                }
              }
            }
            // The loop leaves the last Argument's binding, which is the
            // right one only when that is the tag the function reads.  A
            // function of several arguments that reads one of them is
            // bound to that one (issue #183); one that reads several is
            // taken apart below.
            calls.push_back(tagged_call(rule.rate_law.function_name, arg_list));
            if (auto const read = tags_read(model, calls[0]); read.size() == 1) {
              TagTarget const t = *read.begin();
              rule.rate_law.local_arg_is_molecule = t.molecule >= 0;
              rule.rate_law.local_tag_mol = t.molecule;
              local_arg_rp_idx = t.pattern;
            }
          }
        } else if (rl_type == "FunctionProduct") {
          // NFsim's DOR2: two per-reactant local-function factors, multiplied.
          // <RateLaw type="FunctionProduct" name1=".." name2="..">
          //   <ListOfArguments1><Argument id=".." value="<reactant>"/></..>
          //   <ListOfArguments2><Argument id=".." value="<reactant>"/></..>
          // Each factor's argument `value` points at a ReactantPattern (id in
          // reactant_pattern_ids -> complex-wide scope) or a tagged molecule
          // inside one (-> per-molecule scope), exactly like a single local
          // Function.  We map whichever factor references reactant pattern 0
          // to the A-side fields and the one referencing pattern 1 to the
          // B-side fields so the engine's fixed A/B sampler slots line up.
          rule.rate_law.type = RateLawType::FunctionProduct;
          rule.rate_law.is_dynamic = true;

          // Resolve an Argument `value` to (reactant-pattern-index, per_mol,
          // tagged pattern molecule).
          auto resolve_factor = [&](const std::string& argval, int& out_rp_idx, bool& out_per_mol,
                                    int& out_tag_mol) {
            out_rp_idx = -1;
            out_per_mol = false;
            out_tag_mol = -1;
            // Direct ReactantPattern-id match -> complex-wide scope.
            for (int k = 0; k < static_cast<int>(rp_id_list.size()); ++k) {
              if (rp_id_list[k] == argval) {
                out_rp_idx = k;
                out_per_mol = false;
                return;
              }
            }
            // Otherwise a tagged molecule id -> per-molecule scope; locate its
            // owning reactant pattern by molecule offset.
            auto it = reactant_id_map.find(argval);
            if (it != reactant_id_map.end()) {
              int const mol_off = it->second.first;
              for (int k = 0; k < static_cast<int>(rule.reactant_pattern_starts.size()); ++k) {
                if (rule.reactant_pattern_starts[k] <= mol_off)
                  out_rp_idx = k;
              }
              out_per_mol = (reactant_pattern_ids.find(argval) == reactant_pattern_ids.end());
              if (out_per_mol)
                out_tag_mol = mol_off;
            }
          };

          auto first_arg_value = [&](const char* list_name) -> std::string {
            auto* al = find_child(*rl_node, list_name);
            if (al) {
              for (auto& an : al->children) {
                if (an.name == "Argument")
                  return opt_attr(an, "value");
              }
            }
            return "";
          };

          struct Factor {
            std::string fn;
            int rp_idx = -1;
            bool per_mol = false;
            int tag_mol = -1;
          };
          std::array<Factor, 2> factors;
          factors[0].fn = opt_attr(*rl_node, "name1");
          factors[1].fn = opt_attr(*rl_node, "name2");
          resolve_factor(first_arg_value("ListOfArguments1"), factors[0].rp_idx, factors[0].per_mol,
                         factors[0].tag_mol);
          resolve_factor(first_arg_value("ListOfArguments2"), factors[1].rp_idx, factors[1].per_mol,
                         factors[1].tag_mol);
          // A factor that reads one tag is bound to that one, whichever
          // Argument BNG2 listed first, which it does in no fixed order
          // (issue #183).  One that reads several is taken apart below.
          calls.push_back(tagged_call(factors[0].fn, find_child(*rl_node, "ListOfArguments1")));
          calls.push_back(tagged_call(factors[1].fn, find_child(*rl_node, "ListOfArguments2")));
          for (int i = 0; i < 2; ++i) {
            if (auto const read = tags_read(model, calls[i]); read.size() == 1) {
              TagTarget const t = *read.begin();
              factors[i].rp_idx = t.pattern;
              factors[i].per_mol = t.molecule >= 0;
              factors[i].tag_mol = t.molecule;
            }
          }

          // Assign the pattern-0 factor to the A-side and pattern-1 to the
          // B-side.  Default to declaration order if a reference can't be
          // resolved (single-reactant edge cases).
          int a_factor = 0, b_factor = 1;
          if (factors[0].rp_idx == 1 || factors[1].rp_idx == 0) {
            a_factor = 1;
            b_factor = 0;
          }
          rule.rate_law.function_name = factors[a_factor].fn;
          rule.rate_law.is_local = true;
          rule.rate_law.local_arg_is_molecule = factors[a_factor].per_mol;
          rule.rate_law.local_tag_mol = factors[a_factor].tag_mol;
          rule.rate_law.function_name_b = factors[b_factor].fn;
          rule.rate_law.is_local_b = true;
          rule.rate_law.local_arg_is_molecule_b = factors[b_factor].per_mol;
          rule.rate_law.local_tag_mol_b = factors[b_factor].tag_mol;
        } else if (rl_type == "MM") {
          rule.rate_law.type = RateLawType::MM;
          auto* rc_list = find_child(*rl_node, "ListOfRateConstants");
          if (rc_list) {
            int idx = 0;
            for (auto& rcn : rc_list->children) {
              if (rcn.name != "RateConstant")
                continue;
              auto val = need_attr(rcn, "value");
              if (reads_load_clock(val, model))
                throw clock_read_error("XML: " + rule_owner + ": rate constant", val);
              if (idx == 0) {
                rule.rate_law.mm_kcat_expr = val;
                rule.rate_law.mm_kcat = resolve_cached(val, load_eval, load_eval_ids);
              } else if (idx == 1) {
                rule.rate_law.mm_Km_expr = val;
                rule.rate_law.mm_Km = resolve_cached(val, load_eval, load_eval_ids);
              }
              ++idx;
            }
          }
        }

        // A rate law that reads tags in more than one place, taken apart
        // into one factor per place, or refused (issue #183).
        take_rate_law_apart(rule, calls, rl_type, model, local_arg_rp_idx, rate_law_rewrites);

        // NFsim DOR1 — a bimolecular rule with ONE tagged reactant, e.g.
        //   R: S(s~0) + E()%x -> S(s~1) + E()%x   lf(x)
        // The per-instance factor applies to the tagged reactant only; the
        // untagged one contributes its plain embedding count, so the rule is
        // a FunctionProduct whose other factor is the constant 1.  Normalizing
        // it here means the engine's DOR2 propensity, incremental update and
        // sampler cover it unchanged — the alternative was a fourth
        // propensity branch duplicating all three.
        //
        // Without this the rule kept RateLawType::Function with molecularity
        // 2, which no branch of recompute_rule_state handled: it fell through
        // to the mass-action path with the local function evaluated on no
        // molecule at all, leaving rs.local_propensity_total at 0 while
        // has_local_rates stayed true.  The first incremental_update then read
        // that never-populated accumulator as the propensity and the rule went
        // inert after a single firing (issue #34).
        if (rule.rate_law.type == RateLawType::Function && rule.rate_law.is_local &&
            rule.molecularity == 2) {
          rule.rate_law.type = RateLawType::FunctionProduct;
          rule.rate_law.is_local_b = true;
          if (local_arg_rp_idx == 1) {
            // Tag on reactant pattern 1 — move the factor to the B slot.
            rule.rate_law.function_name_b = rule.rate_law.function_name;
            rule.rate_law.local_arg_is_molecule_b = rule.rate_law.local_arg_is_molecule;
            rule.rate_law.local_tag_mol_b = rule.rate_law.local_tag_mol;
            rule.rate_law.local_tag_mol = -1;
            rule.rate_law.function_name.clear();
            rule.rate_law.unity_factor_a = true;
            // Per-molecule scope on the unity side skips the per-complex
            // rate cache, which would only churn to memoize the constant 1.
            rule.rate_law.local_arg_is_molecule = true;
          } else {
            rule.rate_law.function_name_b.clear();
            rule.rate_law.unity_factor_b = true;
            rule.rate_law.local_arg_is_molecule_b = true;
          }
        }
      }

      // Detect same_components
      rule.same_components = false;
      if (rule.molecularity == 2) {
        for (auto& op : rule.operations) {
          if (op.type == OpType::AddBond && op.comp_flat_a >= 0 && op.comp_flat_b >= 0) {
            // Walk reactant-pattern molecules to find which one each
            // bond endpoint lives in.
            int const flat_a = op.comp_flat_a, flat_b = op.comp_flat_b;
            int mol_a = -1, local_a = -1, mol_b = -1, local_b = -1;
            int running = 0;
            for (int mi = 0; mi < static_cast<int>(rule.reactant_pattern.molecules.size()); ++mi) {
              int const nc =
                  static_cast<int>(rule.reactant_pattern.molecules[mi].components.size());
              if (flat_a >= running && flat_a < running + nc) {
                mol_a = mi;
                local_a = flat_a - running;
              }
              if (flat_b >= running && flat_b < running + nc) {
                mol_b = mi;
                local_b = flat_b - running;
              }
              running += nc;
            }

            // The bond must join the two reactant patterns.  The same-site
            // propensity takes off Σ count_a·count_b, the pairs in which one
            // molecule would be both reactants (issue #215).  That is right
            // only when both counts are per molecule.  A bond made inside one
            // pattern, with a same-type pure-context reactant on the other
            // side, counts that reactant per complex, and the subtraction
            // then gives a negative or dead rule.  Such rules take the
            // a·b·sf path, which pays null events for those pairs instead.
            int const second_start = rule.reactant_pattern_starts.size() > 1
                                         ? rule.reactant_pattern_starts[1]
                                         : static_cast<int>(rule.reactant_pattern.molecules.size());
            bool const joins_patterns = (mol_a < second_start) != (mol_b < second_start);
            if (mol_a >= 0 && mol_b >= 0 && joins_patterns) {
              auto& ma = rule.reactant_pattern.molecules[mol_a];
              auto& mb = rule.reactant_pattern.molecules[mol_b];
              if (ma.type_name == mb.type_name && local_a >= 0 && local_b >= 0) {
                auto& ca = ma.components[local_a];
                auto& cb = mb.components[local_b];
                if (ca.name == cb.name)
                  rule.same_components = true;
              }
            }
            break; // only check first AddBond
          }
        }
      }

      // Do NOT modify rate by symmetry_factor during parsing.
      // Instead, symmetry_factor is applied in compute_propensity:
      //   - Unimolecular: propensity = a_total * rate * sf
      //     (sf corrects for pattern automorphisms like swapping identical
      //     molecules in M(a!1).M(a!1), where a_total=2 per dimer)
      //   - Bimolecular: propensity = a_total * b_total * rate * sf, less
      //     the pairs in which one molecule would be both reactants for a
      //     same_components rule (issue #215)
      //   - MM(kcat,Km): sf scales the count of the reactant the rule
      //     transforms, *inside* the law rather than on the finished
      //     propensity, since the law is not linear in it (issue #37)

      add_rate_tag_centers(rule, first_match_once_slot, model);
      model.rules.push_back(std::move(rule));
      // An Arrhenius rule on the exact path split by class runs as one rule
      // per class (ArrheniusExact::split), each the rule itself.
      if (!arrhenius_classes.empty()) {
        Rule const first = model.rules.back();
        for (std::size_t k = 0; k <= arrhenius_classes.size(); ++k) {
          Rule copy = first;
          if (k > 0)
            copy.rate_law.arrhenius = arrhenius_classes[k - 1];
          copy.name = first.name + "_arr_c" + std::to_string(k);
          copy.id = first.id + "_arr_c" + std::to_string(k);
          if (k == 0)
            model.rules.back() = std::move(copy);
          else
            model.rules.push_back(std::move(copy));
        }
      }
    }
  }

  // ---- DeleteBonds the `+` between product patterns separates (#102) ----
  // BNG2 rejects a reaction that leaves connected two molecules the rule maps
  // into different product patterns (SpeciesGraph::splitConnectedComponents,
  // "Connected molecules mapped to different patterns"), whatever the rule's
  // molecularity.  Mark each bond whose ends the map sends apart, so the
  // engine checks those and only those.  The energy-expanded rules above
  // carry an identity map and their own product_pattern_starts, so they are
  // marked the same way.
  // The rest of the `+` and `.` is settled per rule (#104, #105).
  for (auto& rule : model.rules) {
    for (auto& op : rule.operations)
      if (op.type == OpType::DeleteBond) {
        int const pa = product_pattern_of(rule, op.comp_flat_a);
        int const pb = product_pattern_of(rule, op.comp_flat_b);
        op.separates_products = pa >= 0 && pb >= 0 && pa != pb;
      }
    classify_product_split(rule);
  }

  // ---- Mark rate-dependent observables ----
  // An observable is rate-dependent only if it is transitively reachable
  // from a rate law.  Output-only functions that reference observables
  // do NOT make those observables rate-dependent.
  {
    // Build a dependency graph: function name -> set of names it references
    // (parameters, observables, or other functions).
    std::unordered_map<std::string, std::vector<std::string>> func_deps;
    for (auto& gf : model.functions) {
      std::vector<std::string> deps = expr::collect_variables(gf.expression_text);
      if (gf.is_tfun && gf.tfun_counter_source == TfunCounterSource::Observable)
        deps.push_back(gf.tfun_counter_name);
      if (gf.is_tfun && gf.tfun_counter_source == TfunCounterSource::Function)
        deps.push_back(gf.tfun_counter_name);
      func_deps[gf.name] = std::move(deps);
    }

    // Seed: collect names directly referenced by rate laws
    std::unordered_set<std::string> seeds;
    for (auto& rule : model.rules) {
      if (!rule.rate_law.function_name.empty())
        seeds.insert(rule.rate_law.function_name);
      if (!rule.rate_law.function_name_b.empty())
        seeds.insert(rule.rate_law.function_name_b);
      if (rule.rate_law.uses_tfun &&
          rule.rate_law.tfun_counter_source == TfunCounterSource::Observable)
        seeds.insert(rule.rate_law.tfun_counter_name);
      if (rule.rate_law.uses_tfun &&
          rule.rate_law.tfun_counter_source == TfunCounterSource::Function)
        seeds.insert(rule.rate_law.tfun_counter_name);
    }

    // Transitive closure: expand seeds through function dependencies.
    // For local functions, observables in their local_observable_names are
    // evaluated per-molecule (in evaluate_local_rate), not globally — so
    // they don't need global recomputation and should not be marked
    // rate_dependent.  If an observable is ALSO reachable via a global
    // path, the global path will add it normally.
    //
    // That list is the TAGGED observables only (issue #38).  A bare
    // observable inside a local function keeps its global value, so it
    // falls through to the worklist here and is marked rate_dependent —
    // which is what keeps it refreshed after every event rather than only
    // at sample points.  Misclassifying it as local would have skipped
    // that refresh too, so a fix to the local-scope override alone could
    // still have read a stale global value.
    std::unordered_set<std::string> rate_vars;
    std::vector<std::string> worklist(seeds.begin(), seeds.end());
    while (!worklist.empty()) {
      std::string const name = std::move(worklist.back());
      worklist.pop_back();
      if (!rate_vars.insert(name).second)
        continue; // already visited
      auto it = func_deps.find(name);
      if (it != func_deps.end()) {
        // Check if this is a local function — if so, skip its
        // locally-evaluated observable dependencies.
        std::unordered_set<std::string> local_obs_set;
        auto fi = model.function_index.find(name);
        if (fi != model.function_index.end()) {
          auto& gf = model.functions[fi->second];
          if (gf.is_local()) {
            for (auto& on : gf.local_observable_names)
              local_obs_set.insert(on);
          }
        }
        for (auto& dep : it->second) {
          if (!local_obs_set.empty() && local_obs_set.count(dep))
            continue; // locally evaluated — skip
          worklist.push_back(dep);
        }
      }
    }

    // Mark observables
    for (auto& obs : model.observables) {
      if (rate_vars.count(obs.name))
        obs.rate_dependent = true;
    }
  }

  // ---- 8b. Local rates that track a moving global (issue #38, #40) ----
  //
  // A local function built only from tagged observables and constants has
  // a per-instance value that can only change when that instance's own
  // neighbourhood changes — which is exactly what the engine's
  // affected-molecule delta path already covers.  Let a bare observable in
  // (or `time`, or a global function over either) and that stops holding:
  // every instance's rate moves at once, with no molecule marked affected.
  // Flag those rules so the engine rescans them after each event instead.
  //
  // Marking is deliberately narrow.  Every model in the three corpora
  // takes the constant-and-tagged-only shape, so none of them acquires a
  // per-event rescan from this.
  //
  // The walk also records WHAT the chain reads, not just that it reads
  // something (issue #40).  "Could this rule read a moving global?" is the
  // right question for choosing the rescan path and the wrong one for
  // running it every event: a bare observable is usually a volume proxy or
  // a total that never moves, and then every one of those O(N) rescans
  // recomputes rates that cannot have changed.  The engine compares these
  // resolved values against the previous rescan's and skips when they
  // agree — which is why the list is collected here, where the walk
  // already visits exactly those tokens.
  //
  // The same walk answers a second question for every dynamic rate law,
  // local or not (issue #86): can the propensity move with the clock
  // alone?  One that reads `time` can change between two events, so the
  // engine has to integrate it to place the next one rather than hold it
  // at the value the last event left.  An unenumerable dependency is
  // counted as reading the clock, as it is counted as moving above: the
  // integration costs time, and leaving out a rate that does move costs
  // the answer.  And how: a rate that moves along a line, as `k*time()` does,
  // needs none of the short steps that a pulse does (issue #222).
  {
    // What a function's evaluation consults that a reaction event can
    // move.  `obs` are observable slots read at system scope; `time`
    // advances every event, and `opaque` marks a dependency this walk
    // cannot name — both mean "assume moved", i.e. rescan unconditionally.
    struct GlobalDeps {
      std::vector<int> obs;
      bool time = false;
      bool opaque = false;
      expr::ClockShape shape = expr::ClockShape::Constant; // with the clock alone
      bool any() const { return !obs.empty() || time || opaque; }
      void merge(const GlobalDeps& o) {
        obs.insert(obs.end(), o.obs.begin(), o.obs.end());
        time = time || o.time;
        opaque = opaque || o.opaque;
      }
    };

    // Memoized and cycle-safe.  Re-entering a function still being walked
    // is a reference cycle, whose dependency set cannot be enumerated by
    // this walk (it would need its own fixed point) — so answer `opaque`
    // and let the engine rescan unconditionally.  The pre-#40 walk broke
    // the same cycle with a provisional `false`, which was safe when the
    // verdict only chose a path and is not safe now that a missing
    // observable would suppress a rescan.  Nothing in the corpora writes
    // one: a cyclic function chain has no value to evaluate at all.
    // The model symbols the engine's evaluator gives a slot of their own
    // (Engine::Impl::init_eval_layout): every parameter, observable and
    // function.  A call of one of these is that slot's value, its argument
    // list unread (expr::strip_slot_call_args).  The evaluator's layout
    // also holds the clock alias `t` and each TFUN's `__tfun_NAME__`; the
    // walk can leave both out, since the loader writes the TFUN name bare,
    // never called, and `t(...)` reads the clock whether or not its
    // argument list is dropped.  A model symbol named `t` takes the alias's
    // slot, and the bare word is then that symbol rather than the clock;
    // one named `time` likewise takes the bare `time`, which is otherwise
    // the evaluator's zero-argument built-in, the clock again.
    std::unordered_set<std::string> slot_names(model.parameter_names_ordered.begin(),
                                               model.parameter_names_ordered.end());
    for (const auto& obs : model.observables)
      slot_names.insert(obs.name);
    for (const auto& gf : model.functions)
      slot_names.insert(gf.name);
    bool const bare_t_is_clock = slot_names.count("t") == 0;
    bool const bare_time_is_clock = slot_names.count("time") == 0;
    auto const is_slot = [&slot_names](const std::string& ident) {
      return slot_names.count(ident) != 0;
    };

    std::unordered_map<std::string, GlobalDeps> fn_deps;
    std::unordered_set<std::string> in_progress;
    auto global_deps = [&](const std::string& fname, auto&& self) -> GlobalDeps {
      auto fi = model.function_index.find(fname);
      if (fi == model.function_index.end())
        return {};
      if (auto memo = fn_deps.find(fname); memo != fn_deps.end())
        return memo->second;
      if (!in_progress.insert(fname).second) {
        GlobalDeps cyclic;
        cyclic.opaque = true;
        return cyclic;
      }
      const auto& gf = model.functions[fi->second];

      GlobalDeps deps;

      // A TFUN's counter is a time / observable / function value unless it
      // is a plain parameter, and the table turns it into a moving rate.
      // The table itself is fixed, so the counter's own dependencies are
      // the TFUN's: a table read at an unchanged counter returns an
      // unchanged value.
      if (gf.is_tfun && gf.tfun_counter_source != TfunCounterSource::Parameter) {
        switch (gf.tfun_counter_source) {
        case TfunCounterSource::Time:
          deps.time = true;
          deps.shape = expr::ClockShape::Other;
          break;
        case TfunCounterSource::Observable: {
          auto oi = model.observable_index.find(gf.tfun_counter_name);
          if (oi != model.observable_index.end())
            deps.obs.push_back(oi->second);
          else
            deps.opaque = true; // counter names an observable that isn't there
          break;
        }
        case TfunCounterSource::Function: {
          // Engine::get_tfun_counter_value reads this one's settled global
          // value; a local callee has no tag there, so don't pretend to
          // know what it reads.
          auto ci = model.function_index.find(gf.tfun_counter_name);
          if (ci == model.function_index.end() || model.functions[ci->second].is_local())
            deps.opaque = true;
          else
            deps.merge(self(gf.tfun_counter_name, self));
          if (deps.time)
            deps.shape = expr::ClockShape::Other;
          break;
        }
        default:
          deps.opaque = true; // is_tfun with no counter source RM can read
          break;
        }
      }

      // The clock is read where the evaluator reads it, in the text it
      // compiles: a tag inside an argument list the evaluator drops is not
      // a reference to anything, so a local function tagged `t` -- `f(t) =
      // k*Obs(t)` -- does not read the time, and a `t` that a model symbol
      // owns is that symbol.  Matching tokens by name alone took both for
      // the clock, and the rule then paid a full rescan at every event and
      // at every node of the hazard integration that places the next one.
      std::string const compiled = expr::strip_slot_call_args(gf.expression_text, is_slot);
      if (expr::reads_clock(compiled, bare_t_is_clock, bare_time_is_clock))
        deps.time = true;

      for (const auto& tok : expr::collect_variables(gf.expression_text)) {
        // An observable tagged inside THIS function is per-instance and
        // already covered by the affected-molecule path; any other
        // observable reference is the system-wide count.  A parameter or
        // a builtin name matches none of the three and is constant.
        auto const oi = model.observable_index.find(tok);
        bool const is_global_obs =
            oi != model.observable_index.end() &&
            std::find(gf.local_observable_names.begin(), gf.local_observable_names.end(), tok) ==
                gf.local_observable_names.end();
        if (is_global_obs)
          deps.obs.push_back(oi->second);
        if (model.function_index.count(tok) != 0U)
          deps.merge(self(tok, self));
      }

      auto const shape_of = [&](const std::string& name) {
        if ((name == "t" && bare_t_is_clock) || (name == "time" && bare_time_is_clock))
          return expr::ClockShape::Affine;
        if (model.function_index.count(name) != 0U) {
          GlobalDeps const callee = self(name, self);
          return callee.opaque ? expr::ClockShape::Other : callee.shape;
        }
        return expr::ClockShape::Constant;
      };
      if (deps.time && deps.shape != expr::ClockShape::Other)
        deps.shape = expr::clock_shape(compiled, shape_of);

      std::sort(deps.obs.begin(), deps.obs.end());
      deps.obs.erase(std::unique(deps.obs.begin(), deps.obs.end()), deps.obs.end());
      in_progress.erase(fname);
      fn_deps[fname] = deps;
      return deps;
    };

    // The DOR1 normalization clears the name on whichever side it turned
    // into the constant 1, so an empty name is exactly "no factor here".
    for (auto& rule : model.rules) {
      auto& rl = rule.rate_law;
      if (!rl.is_dynamic)
        continue;
      GlobalDeps deps;
      auto shape = expr::ClockShape::Constant;
      for (const std::string& fname : {rl.function_name, rl.function_name_b}) {
        if (fname.empty())
          continue;
        auto const factor = global_deps(fname, global_deps);
        deps.merge(factor);
        // The propensity has the two functions as factors.
        shape = shape == expr::ClockShape::Constant || factor.shape == expr::ClockShape::Constant
                    ? std::max(shape, factor.shape)
                    : expr::ClockShape::Other;
      }
      rl.rate_tracks_time = deps.time || deps.opaque;
      rl.rate_affine_in_time = shape == expr::ClockShape::Affine && !deps.opaque;
      if (!rl.is_local && rl.type != RateLawType::FunctionProduct)
        continue;
      std::sort(deps.obs.begin(), deps.obs.end());
      deps.obs.erase(std::unique(deps.obs.begin(), deps.obs.end()), deps.obs.end());

      rl.local_rate_tracks_global = deps.any();
      rl.global_dep_observables = std::move(deps.obs);
      rl.global_dep_time = deps.time;
      rl.global_dep_opaque = deps.opaque;
    }
  }

  // ---- 8c. Rate laws that read `reactant_N()` (issue #59) ----
  //
  // The placeholder has no value of its own; it stands for the match count
  // of the rule's Nth reactant pattern, so it can only be resolved once we
  // know which rule is asking.  Record per rule the largest N its rate-law
  // function chain reads, which is what the engine needs to bind the slots
  // before evaluating the rate, and what the refusal below needs to check
  // that the rule actually has that many reactant patterns.
  //
  // The walk follows function references, a TFUN's function counter among
  // them, so a rate law that reaches the placeholder through a helper
  // function is found as well as the direct `reactant_1()*reactant_2()*f()`
  // that BNG2 writes for the idiom.  Finding it is half the job: the helper
  // has a slot of its own, so the engine re-evaluates the chain of helpers
  // against the rule's counts each time it evaluates the rate
  // (Engine::Impl::evaluate_against_rule).
  {
    std::unordered_map<std::string, int> fn_max;
    std::unordered_set<std::string> in_progress;
    auto max_index = [&](const std::string& fname, auto&& self) -> int {
      auto fi = model.function_index.find(fname);
      if (fi == model.function_index.end())
        return 0;
      if (auto memo = fn_max.find(fname); memo != fn_max.end())
        return memo->second;
      if (!in_progress.insert(fname).second)
        return 0; // reference cycle: nothing more to learn down this arm
      const auto& gf = model.functions[fi->second];
      int best = gf.reactant_count_index;
      for (const auto& tok : expr::collect_variables(gf.expression_text))
        best = std::max(best, self(tok, self));
      if (gf.is_tfun && gf.tfun_counter_source == TfunCounterSource::Function)
        best = std::max(best, self(gf.tfun_counter_name, self));
      in_progress.erase(fname);
      fn_max[fname] = best;
      return best;
    };

    for (auto& rule : model.rules) {
      auto& rl = rule.rate_law;
      int best = 0;
      if (!rl.function_name.empty())
        best = std::max(best, max_index(rl.function_name, max_index));
      if (!rl.function_name_b.empty())
        best = std::max(best, max_index(rl.function_name_b, max_index));
      rl.max_reactant_count_index = best;
    }
  }

  // Scan for unsupported features if requested
  if (unsupported_out) {
    *unsupported_out = scan_unsupported(*model_node);
    // Arrhenius energy rules whose shape RM does not expand (recorded by
    // try_expand_arrhenius above): the rule was silently NOT expanded, so
    // refuse the model rather than run it missing that reaction.
    for (const auto& r : slow_arrhenius)
      unsupported_out->push_back({Severity::Warn, "RateLaw@type=Arrhenius",
                                  "Arrhenius energy rule '" + r.rule + "': " + r.reason + "."});
    for (const auto& r : refused_arrhenius)
      unsupported_out->push_back(
          {Severity::Error, "RateLaw@type=Arrhenius",
           "Arrhenius energy rule '" + r.rule + "' is outside the shapes RM runs: " + r.reason +
               ". RM runs an Arrhenius rule that makes one bond between two reactant "
               "patterns, or breaks one within one, between molecules of two types, with "
               "no other operation and no include/exclude constraint. It expands such a "
               "rule at load where that is exact, and otherwise counts its dG at each "
               "firing, which needs every energy pattern to be connected. The rule would "
               "be silently dropped. Pass --ignore-unsupported to run anyway without that "
               "rule."});
    // A local rate law whose tags RM cannot read where they sit (#183).
    unsupported_out->insert(unsupported_out->end(), rate_law_rewrites.refused.begin(),
                            rate_law_rewrites.refused.end());
    // MatchOnce on a transformed reactant a complex can hold twice (#153).
    BondGraph const bond_graph = model_bond_graph(model);
    for (const auto& slot : model.match_once_slots) {
      std::string const why = match_once_reason(model.molecule_types, slot, bond_graph);
      if (why.empty())
        continue;
      unsupported_out->push_back(
          {Severity::Error, "ReactantPattern@matchOnce",
           "Rule " + rule_label(slot) + " marks its reactant " + slot.pattern_text +
               " MatchOnce, where RM may count two reactions on one complex: " + why +
               ". BNG2 makes one reaction per species from such a reactant, at the first "
               "match it finds, which depends on how BNG2 orders the species' molecules "
               "and components; RM counts one per placement of the rule's reaction center "
               "(and per molecule its rate law tags), so it would fire the rule faster on a "
               "complex that holds two. RM runs MatchOnce on a reactant the rule leaves "
               "unchanged or deletes whole, and on one where the rule changes no component a "
               "type declares twice and no chain of the bonds the model can make leads from a "
               "component the pattern does not list free to a second molecule of the type of "
               "any molecule of the pattern the rule changes or its rate law tags. Pass "
               "--ignore-unsupported to run anyway, counting each placement."});
    }
    // A function that only rate laws RM took apart called is no longer
    // evaluated, and its observables are read in the functions made for the
    // factors, flagged on their own (issue #183).
    // The functions `roots` call, themselves included, through every call.
    auto const called_from = [&model](std::vector<std::string> todo) {
      std::set<std::string> out;
      while (!todo.empty()) {
        std::string const name = todo.back();
        todo.pop_back();
        auto const it = model.function_index.find(name);
        if (it == model.function_index.end() || !out.insert(name).second)
          continue;
        for (const auto& c : expr::calls_in(model.functions[it->second].expression_text))
          todo.push_back(c.name);
      }
      return out;
    };
    std::vector<std::string> rate_law_functions;
    for (const auto& r : model.rules)
      for (const auto* fn : {&r.rate_law.function_name, &r.rate_law.function_name_b})
        if (!fn->empty())
          rate_law_functions.push_back(*fn);
    std::set<std::string> const evaluated = called_from(rate_law_functions);
    std::set<std::string> const replaced =
        called_from({rate_law_rewrites.replaced.begin(), rate_law_rewrites.replaced.end()});
    mixed_scope_observables.insert(mixed_scope_observables.end(), rate_law_rewrites.mixed.begin(),
                                   rate_law_rewrites.mixed.end());
    for (const auto& mixed : mixed_scope_observables) {
      if (replaced.count(mixed.function) != 0U && evaluated.count(mixed.function) == 0U)
        continue;
      unsupported_out->push_back(
          {Severity::Warn, "Function/Expression",
           "Observable '" + mixed.observable + "' in " + mixed.where +
               " is referenced both applied to the function's tag and bare, i.e. "
               "at local and at global scope in one expression. RM evaluates it "
               "at local scope throughout; the bare reference reads the local "
               "value rather than the system-wide count."});
    }
    // ERROR-level: a negative Michaelis constant (issue #46).  The law's
    // sFree is the positive root of a quadratic whose discriminant is
    // (S-Km-E)^2 + 4*Km*S; with Km < 0 that can go negative, and where it
    // does not the expression still yields a finite but meaningless rate, so
    // the rule would run on a number that means nothing.  Refuse rather than
    // simulate it.  Km is resolved through the parameter cascade here, so
    // this catches a constant and a derived parameter alike; a value that
    // arrives later through set_param / parameter_scan cannot be caught at
    // load, and is clamped to zero with a warning by set_rule_propensity.
    // `!(Km > 0) && Km != 0` refuses a negative Km and a NaN one (a parameter
    // expression can evaluate to NaN) while leaving Km == 0 alone — that one
    // is a removable singularity the engine reads as kcat*min(S,E).
    for (const auto& rule : model.rules) {
      double const km = rule.rate_law.mm_Km;
      if (rule.rate_law.type != RateLawType::MM || km == 0 || km > 0)
        continue;
      unsupported_out->push_back(
          {Severity::Error, "RateLaw@type=MM",
           "Rule '" + rule.id + "' (" + rule.name +
               ") has a Michaelis constant Km=" + std::to_string(km) +
               " — MM(kcat,Km) requires Km > 0, and a negative Km puts the rate law "
               "outside its domain (the rate is NaN wherever the discriminant goes "
               "negative, and meaningless where it does not). Fix the parameter. Pass "
               "--ignore-unsupported to run anyway; the rule's propensity is clamped "
               "to zero, so it will not fire."});
    }
    // WARN-level: a rule whose products can never be what it writes (issue
    // #105, and its mirror image; see classify_product_split).  BNG2 accepts
    // the model and generates no reaction for the rule, so the model has a
    // definite meaning, the rule contributing nothing, and RM runs it that
    // way rather than refuse what BNG2 runs.  Such a rule is almost surely a
    // mistake, so say so.
    for (const auto& rule : model.rules) {
      if (rule.products_never_join)
        unsupported_out->push_back(
            {Severity::Warn, "ReactionRule",
             "Rule '" + rule.id + "' (" + rule.name +
                 ") writes molecules into one product pattern that nothing in the rule "
                 "brings into one complex: they come from different reactant patterns, "
                 "or the rule creates one of them, and no bond the rule adds joins them. "
                 "BioNetGen generates no reaction for such a rule, and RM never fires it. "
                 "Bond the molecules, or write a + between them."});
      if (rule.products_never_split)
        unsupported_out->push_back(
            {Severity::Warn, "ReactionRule",
             "Rule '" + rule.id + "' (" + rule.name +
                 ") writes molecules that start in one complex into different product "
                 "patterns, and deletes no bond or molecule that could part them. "
                 "BioNetGen generates no reaction for such a rule, and RM never fires it "
                 "while block_same_complex_binding (the default) enforces the + between "
                 "product patterns. Delete the bond that holds them together, or write a "
                 ". between them."});
    }

    // The `TotalRate` keyword.  BNG2.pl does not implement it for network
    // simulations — RxnRule.pm carries the TODO saying it is "currently
    // implemented only for XML network-free output" — and generate_network
    // duly writes the rate law into the .net as an ordinary rate constant,
    // so the ODE integrates plain mass action and the observable crashes to
    // zero where NFsim holds it flat.  There is no BNG2 result to check a
    // TotalRate model against, which leaves NFsim as the only implementation.
    //
    // On most rules RM and NFsim agree, and RM reads the keyword the way
    // BNG2 documents it in RateLaw.pm ("If true, this ratelaw specifies the
    // Total reaction rate"): the propensity IS the rate law's value.  Those
    // rules warn, because nothing can verify them against the reference RM is
    // written against, but they run and they agree.
    //
    // They stop agreeing when a reactant pattern can match one molecule more
    // than once.  NFsim expands such a rule into one independent reaction
    // class per permutation (`_R1_sym1`, `_R1_sym2`, ...; see
    // NFinput.cpp::generateRxnPermutations).  For an ordinary rate law that
    // is correct — the matches partition across the classes and sum back —
    // but under TotalRate every class returns the WHOLE total rate, so the
    // rule runs at
    //
    //     rate x #{permutations whose reactant lists are all non-empty}
    //
    // Measured against `C(s) + D(t)` at kf: one free site 1.00x, two 2.02x,
    // three 2.98x, and 1.00x again when every C has the same slot pre-bound
    // (only one permutation populated).  That factor counts NFsim's internal
    // reaction classes rather than anything in the model — it is capped by
    // the permutation count no matter how many molecules exist, and it steps
    // down discretely as classes empty.  BNG2's network expansion, which
    // writes the statistical factor per SPECIES and live (`3*_rateLaw1`,
    // `2*_rateLaw1`, `_rateLaw1`), implies a third number again.  Three
    // readings, no oracle: RM refuses those rather than pick one silently.
    //
    // The test is structural and deliberately conservative: the rule is
    // refused when any reactant pattern touches a component whose molecule
    // type declares two or more of that name.  That is what lets a pattern
    // component land on more than one of the molecule's slots, which is
    // exactly the condition NFsim permutes over.  A refusal only has to
    // cover the divergence, so covering slightly more is safe; what it must
    // not do is fire on the ordinary shapes, and it does not — every
    // TotalRate rule in the NFsim validation models (v21-v26), in oscSystem,
    // and in the RuleHub examples names its components distinctly.
    for (const auto& rule : model.rules) {
      if (!rule.rate_law.is_total_rate)
        continue;

      std::string ambiguous;
      for (const auto& pm : rule.reactant_pattern.molecules) {
        if (pm.type_index < 0 || pm.type_index >= static_cast<int>(model.molecule_types.size()))
          continue;
        const auto& mt = model.molecule_types[pm.type_index];
        for (const auto& pc : pm.components) {
          // Count the slots the matcher can send pc to (pattern_component_fits).
          int declared = 0;
          for (int ci = 0; ci < static_cast<int>(mt.components.size()); ++ci)
            if (pattern_component_fits(mt, pc, ci))
              ++declared;
          if (declared >= 2) {
            ambiguous = pm.type_name + "(" + pc.name + ")";
            break;
          }
        }
        if (!ambiguous.empty())
          break;
      }

      if (!ambiguous.empty()) {
        unsupported_out->push_back(
            {Severity::Error, "RateLaw@totalrate",
             "Rule '" + rule.id + "' (" + rule.name +
                 ") uses the TotalRate keyword, and its reactant pattern " + ambiguous +
                 " can match one molecule in more than one way because the molecule type "
                 "declares several components of that name. RM and NFsim disagree on what "
                 "the rule's rate then is: NFsim expands the rule into one reaction per "
                 "symmetry permutation and gives each the whole total rate, so the rule "
                 "runs faster in proportion to the number of populated permutations, while "
                 "RM takes the rate law as the whole propensity. BioNetGen cannot settle it "
                 "-- it does not implement TotalRate for network simulations at all. Name "
                 "the components distinctly, or drop TotalRate and fold the reactant counts "
                 "into the rate law. Pass --ignore-unsupported to run anyway, on RM's "
                 "reading."});
        continue;
      }

      unsupported_out->push_back(
          {Severity::Warn, "RateLaw@totalrate",
           "Rule '" + rule.id + "' (" + rule.name +
               ") uses the TotalRate keyword. BioNetGen does not implement TotalRate for "
               "network simulations, only for the network-free XML it writes, so a model "
               "using it cannot be checked against BioNetGen's own result. RM reads the "
               "rate law as the whole propensity, which is what BioNetGen documents the "
               "keyword to mean and what NFsim also computes for this rule."});
    }

    // `reactant_N()` in a rate law (issue #59): two shapes RM cannot resolve,
    // and one it resolves in a way that is easy to write by accident.
    for (const auto& rule : model.rules) {
      int const n = rule.rate_law.max_reactant_count_index;
      if (n == 0)
        continue;

      // ERROR-level.  Both of these would leave the rule reading a
      // placeholder that never gets a value, i.e. a rate of zero and a rule
      // that never fires, which is the silent no-op this construct was
      // reported for in the first place.
      std::string reason;
      if (n > rule.molecularity) {
        reason = "reads reactant_" + std::to_string(n) + "(), but the rule has " +
                 std::to_string(rule.molecularity) +
                 " reactant pattern(s), so there is no such reactant to count";
      } else if (rule.rate_law.is_local || rule.rate_law.is_local_b) {
        reason = "reads reactant_" + std::to_string(n) +
                 "() from a rate law that is also a local (per-instance) function. "
                 "RM resolves reactant counts for whole-rule rate functions only";
      }
      if (!reason.empty()) {
        unsupported_out->push_back({Severity::Error, "RateLaw@type=Function",
                                    "Rule '" + rule.id + "' (" + rule.name + ") " + reason +
                                        ". Pass --ignore-unsupported to run anyway; the "
                                        "placeholder reads zero, so the rule will not fire."});
        continue;
      }

      // WARN-level: the counts land on the propensity twice.  A rate law
      // that is not a total rate states the rate PER set of reactants, so
      // the propensity is that value times the reactant match counts — and
      // `reactant_N()` supplies those same counts a second time, inside the
      // rate.  A bimolecular rule written `reactant_1()*reactant_2()*k` is
      // therefore priced at `(N1*N2)^2 * k`, not `N1*N2*k`.
      //
      // This is not a divergence: NFsim multiplies by the counts after
      // evaluating the rate function too, and RM matches it, which is why
      // this warns rather than refusing.  What it buys is that a reading
      // most people would not predict from the BNGL source is named at load
      // instead of found by wondering why a rate constant is off by orders
      // of magnitude.  `TotalRate` is the shape where the construct means
      // what it looks like, and it is silent there.
      if (!rule.rate_law.is_total_rate)
        unsupported_out->push_back(
            {Severity::Warn, "RateLaw@type=Function",
             "Rule '" + rule.id + "' (" + rule.name +
                 ") uses reactant_N() in its rate law and is not marked TotalRate. The "
                 "value of a rate function is multiplied by the rule's reactant match "
                 "counts to get the propensity, so the counts reactant_N() supplies are "
                 "applied a second time: this rule's propensity grows with the square of "
                 "each reactant count rather than in proportion to it. NFsim reads the "
                 "same model the same way, so RM is not diverging from it here. If the "
                 "rate law was meant to give the whole propensity on its own, mark the "
                 "rule TotalRate."});
    }

    // WARN-level: MM constructs where RM cannot reproduce BNG2 (issue #45).
    // BNG2.pl is the reference RM is written against, so both entries below
    // are divergences from it and both say so.  They warn rather than refuse
    // because the constructs are idiomatic BNGL — refusing would put a large
    // share of real MM models out of reach — and because RM's own reading is
    // well defined.  What the warning buys is that the divergence is named at
    // load rather than discovered by diffing trajectories.
    for (const auto& rule : model.rules) {
      if (rule.rate_law.type != RateLawType::MM)
        continue;

      // (a) A reactant pattern that can match more than one species.  BNG2's
      // network expansion emits one MM reaction per matching (substrate,
      // enzyme) species PAIR, each evaluating the law on that pair's own
      // counts, while RM applies one law to the summed match counts.
      // Measured: a substrate pattern matching two species runs 2.00x faster
      // under BNG2 in saturation (the factor is the number of matching
      // substrate species), and an ENZYME pattern matching two species runs
      // 1.81x faster with the enzyme in excess, since the law is not linear
      // in the enzyme count either.  Both axes vanish where the law is
      // linear.
      //
      // Matching BNG2 would need a live map from species canonical form to
      // match count on each slot, maintained per event so the law could be
      // evaluated once per species pair.  That is species-level bookkeeping
      // of the kind a network-free engine exists to avoid, and it costs most
      // on the very models that carry this construct: CaMKII_holo in the
      // reference corpus leaves six of seven components open on its
      // substrate pattern and has large complexes to canonicalize.  RM keeps
      // the pooled reading and names the divergence.
      //
      // BNG2 warns about the substrate axis at rule-read time via
      // checkSpeciesGraph(..., IsSpecies => 1) and the warning does not
      // survive into the XML, so RM recomputes the predicate: a pattern
      // matches at most one species iff every molecule specifies every
      // component its type declares, each with a definite state and a
      // definite bond status.  BNG2 runs that check on the substrate only,
      // so the enzyme axis is silent in BNG2 as well; RM checks both slots.
      {
        auto multi_species_reason = [&](int start, int end) -> std::string {
          for (int mi = start; mi < end; ++mi) {
            const auto& pm = rule.reactant_pattern.molecules[mi];
            if (pm.type_index < 0 || pm.type_index >= static_cast<int>(model.molecule_types.size()))
              continue;
            const auto& mt = model.molecule_types[pm.type_index];
            if (pm.components.size() < mt.components.size())
              return "molecule " + pm.type_name + " leaves " +
                     std::to_string(mt.components.size() - pm.components.size()) +
                     " of its components unspecified";
            for (const auto& pc : pm.components) {
              bool const stateful = pc.comp_type_index >= 0 &&
                                    pc.comp_type_index < static_cast<int>(mt.components.size()) &&
                                    mt.components[pc.comp_type_index].allowed_states.size() > 1;
              if (stateful && pc.required_state_index < 0)
                return "component " + pm.type_name + "." + pc.name + " has no definite state";
              if (pc.bond_constraint == BondConstraint::Wildcard ||
                  pc.bond_constraint == BondConstraint::Bound)
                return "component " + pm.type_name + "." + pc.name + " has no definite bond status";
            }
          }
          return {};
        };

        int const n_mols = static_cast<int>(rule.reactant_pattern.molecules.size());
        int const n_rp = static_cast<int>(rule.reactant_pattern_starts.size());
        for (int slot = 0; slot < n_rp && slot < 2; ++slot) {
          int const start = rule.reactant_pattern_starts[slot];
          int const end = (slot + 1 < n_rp) ? rule.reactant_pattern_starts[slot + 1] : n_mols;
          std::string const why = multi_species_reason(start, end);
          if (why.empty())
            continue;
          const char* const which = (slot == 0) ? "substrate" : "enzyme";
          unsupported_out->push_back(
              {Severity::Warn, "RateLaw@type=MM",
               "Rule '" + rule.id + "' (" + rule.name + ") has an MM(kcat,Km) rate law whose " +
                   which + " pattern can match more than one species (" + why +
                   "). BNG2 expands this into one MM reaction per matching species pair, each "
                   "evaluating the law on that pair's own counts, so its ODE/SSA runs faster "
                   "than RM (measured 2.00x for a two-species substrate in saturation, 1.81x "
                   "for a two-species enzyme with the enzyme in excess). RM applies one "
                   "Michaelis-Menten law to the summed match counts, since matching BNG2 would "
                   "require tracking the matching species individually. Enumerate them in "
                   "separate rules to get BNG2's reading, or write the enzyme mechanism "
                   "explicitly (S + E <-> SE -> P + E), which both engines agree on."});
        }
      }

      // (b) A symmetry_factor that cannot be attributed.  It belongs to the
      // reactant pattern the rule transforms (issue #37); when the rule
      // transforms BOTH, the scalar is a product of the two patterns' factors
      // and the XML gives one number with no way to split it.  RM applies the
      // whole factor to the substrate, which is right for the canonical shape
      // and exact wherever the law is linear (the rate goes as S*E there), but
      // up to 2x off in saturation if the symmetry was the enzyme slot's.
      if (rule.symmetry_factor != 1.0) {
        ReactantTransforms const rt = reactant_pattern_transforms(rule);
        // A whole species the rule deletes contributes 1 to the factor, as
        // context does (see ReactantTransforms::species_deleted).
        auto carries_symmetry = [&](size_t i) {
          return rt.transformed[i] != 0 && rt.species_deleted[i] == 0;
        };
        bool const both_transformed = rt.resolvable && rt.transformed.size() > 1 &&
                                      carries_symmetry(0) && carries_symmetry(1);
        if (both_transformed)
          unsupported_out->push_back(
              {Severity::Warn, "ReactionRule@symmetry_factor",
               "Rule '" + rule.id + "' (" + rule.name +
                   ") has symmetry_factor=" + std::to_string(rule.symmetry_factor) +
                   " on an MM(kcat,Km) rate law and transforms both of its reactant "
                   "patterns, so the factor cannot be attributed to one of them from "
                   "the XML, the scalar being a product of both patterns\' factors. "
                   "RM applies it to the substrate count, which reproduces BNG2 for "
                   "the ordinary shape where the enzyme is a catalyst and anywhere "
                   "the law is linear. If the symmetry is the enzyme pattern\'s, RM "
                   "runs up to 2x fast against BNG2 in saturation."});
      }
    }
  }

  compile_patterns(model);
  return model;
}

// ---------------------------------------------------------------------------
// Unsupported-feature scanner
// ---------------------------------------------------------------------------

bool has_child(const XmlNode& parent, const std::string& name) {
  return find_child(parent, name) != nullptr;
}

// Are the molecules of one <ReactantPattern> tied together by that pattern's
// own bonds?  A `.`-joined reactant whose molecules share no bond —
// `A(x).B(y)`, meaning "these molecules, anywhere in the same complex" — is a
// shape the n-ary sampler cannot place, since it reaches a pattern's non-seed
// molecules by following bonds out of the seed.  Mirrors nary_slot_connected()
// in engine.cpp.  A single-molecule pattern is trivially connected.
bool reactant_pattern_connected(const XmlNode& rp) {
  std::vector<std::string> mol_ids;
  if (auto* ml = find_child(rp, "ListOfMolecules")) {
    for (auto& mn : ml->children)
      if (mn.name == "Molecule")
        mol_ids.push_back(opt_attr(mn, "id"));
  }
  int const n = static_cast<int>(mol_ids.size());
  if (n <= 1)
    return true;

  // A component id is "<molecule id>_C<k>", so a bond endpoint belongs to the
  // longest molecule id it starts with (on an underscore boundary).
  auto mol_of_site = [&](const std::string& site) {
    int best = -1;
    for (int mi = 0; mi < n; ++mi) {
      const std::string& mid = mol_ids[mi];
      if (mid.empty() || site.size() <= mid.size())
        continue;
      if (site.compare(0, mid.size(), mid) != 0 || site[mid.size()] != '_')
        continue;
      if (best < 0 || mid.size() > mol_ids[best].size())
        best = mi;
    }
    return best;
  };

  std::vector<std::vector<int>> adj(n);
  if (auto* bl = find_child(rp, "ListOfBonds")) {
    for (auto& bn : bl->children) {
      if (bn.name != "Bond")
        continue;
      int const a = mol_of_site(opt_attr(bn, "site1"));
      int const b = mol_of_site(opt_attr(bn, "site2"));
      if (a >= 0 && b >= 0 && a != b) {
        adj[a].push_back(b);
        adj[b].push_back(a);
      }
    }
  }

  std::vector<char> seen(n, 0);
  std::vector<int> stack{0};
  seen[0] = 1;
  int reached = 1;
  while (!stack.empty()) {
    int const cur = stack.back();
    stack.pop_back();
    for (int const nb : adj[cur]) {
      if (seen[nb] != 0)
        continue;
      seen[nb] = 1;
      ++reached;
      stack.push_back(nb);
    }
  }
  return reached == n;
}

// Check if any ReactionRule has a non-empty attribute.
bool any_rule_has_attr(const XmlNode& model_node, const std::string& attr_name) {
  auto* rr_list = find_child(model_node, "ListOfReactionRules");
  if (!rr_list)
    return false;
  // The continue-then-test loop reads more clearly than std::any_of with
  // a multi-condition lambda predicate.  NOLINT(readability-use-anyofallof)
  for (auto& rr : rr_list->children) { // NOLINT(readability-use-anyofallof)
    if (rr.name != "ReactionRule")
      continue;
    auto it = rr.attributes.find(attr_name);
    if (it != rr.attributes.end() && !it->second.empty() && it->second != "0")
      return true;
  }
  return false;
}

// Check if any element in the tree has MoveConnected="1" attribute.
bool any_has_move_connected(const XmlNode& node) {
  auto it = node.attributes.find("MoveConnected");
  if (it != node.attributes.end() && it->second == "1")
    return true;
  // Recursive descent — std::any_of with a recursive lambda is awkward
  // and hides the call site.  NOLINT(readability-use-anyofallof)
  for (auto& child : node.children) { // NOLINT(readability-use-anyofallof)
    if (any_has_move_connected(child))
      return true;
  }
  return false;
}

// Find the first rule using a rate law of the given type.  Returns the
// rule id if found, empty string otherwise.  Used by scan_unsupported to
// flag the specific offending rule when refusing a model.
std::string first_rule_with_ratelaw_type(const XmlNode& model_node, const std::string& type_name) {
  auto* rr_list = find_child(model_node, "ListOfReactionRules");
  if (!rr_list)
    return "";
  for (auto& rr : rr_list->children) {
    if (rr.name != "ReactionRule")
      continue;
    auto* rl = find_child(rr, "RateLaw");
    if (!rl)
      continue;
    auto it = rl->attributes.find("type");
    if (it != rl->attributes.end() && it->second == type_name)
      return opt_attr(rr, "id");
  }
  return "";
}

std::vector<UnsupportedFeature> scan_unsupported(const XmlNode& model_node) {
  std::vector<UnsupportedFeature> warnings;

  // (exclude/include reactants/products are now supported — no error needed)

  // ERROR-level: compartments declared but RM does not implement
  // volume-based rate scaling.  Running such a model would silently
  // produce simulation output with incorrect bimolecular rates.
  if (has_child(model_node, "ListOfCompartments")) {
    auto* comp_list = find_child(model_node, "ListOfCompartments");
    bool has_compartments = false;
    if (comp_list) {
      for (auto& c : comp_list->children) {
        // BNG2 writes the element lowercase; RM used to look only for
        // "Compartment", so it ran BNG2's compartment models with no error.
        if (c.name == "compartment" || c.name == "Compartment") {
          has_compartments = true;
          break;
        }
      }
    }
    if (has_compartments)
      warnings.push_back({Severity::Error, "ListOfCompartments",
                          "Compartments declared — RM does not implement "
                          "compartment volume scaling; bimolecular reaction "
                          "rates would be silently incorrect. Pass "
                          "--ignore-unsupported to run anyway with a "
                          "well-mixed (volume=1) interpretation."});
  }

  // NOTE: eBNGL Arrhenius energy rules are handled in load_model, not here.
  // Supported 2-reactant binding rules are expanded (Sekar load-time
  // expansion — see energy_expand.hpp / try_expand_arrhenius); any shape RM
  // does not expand is recorded there and surfaced as a Tier-0 error, because
  // deciding support needs the fully-parsed rule (operation set, molecule
  // types, reactant-pattern membership) rather than a raw XML scan.  A bare
  // <ListOfEnergyPatterns> with `Function`-type rate laws (e.g.
  // isingspin_localfcn, feature_coverage/ft_energy_patterns) is not a trigger.

  // ERROR-level: legacy/unimplemented rate-law types.  BNG2 still parses
  // these but RM's rule loader (cpp/rulemonkey/simulator.cpp:~1157)
  // recognises only Ele, Function, MM, and FunctionProduct.  Anything else
  // falls through to the default rate_law (type=Ele, rate_value=0.0), so the
  // rule never fires — silently producing wrong trajectories.
  //
  //   Sat:             NFsim itself rejects this type explicitly with
  //                    "use MM instead"; we follow that policy.
  //   Hill:            no NFsim handler at all; only ODE/SSA networks.
  //   (FunctionProduct is now implemented — see RateLawType::FunctionProduct.)
  for (const auto& [type_name, advice] : std::initializer_list<std::pair<const char*, const char*>>{
           {"Sat", "Sat() is deprecated; rewrite the rule to use MM(kcat,Km) — "
                   "NFsim itself rejects Sat with the same recommendation."},
           {"Hill", "Hill() rate laws are network-only (no NFsim handler); "
                    "use generate_network() + simulate({method=>\"ode\"}) instead "
                    "of network-free simulation."}}) {
    auto rule_id = first_rule_with_ratelaw_type(model_node, type_name);
    if (!rule_id.empty()) {
      std::string const msg = "Rate law type '" + std::string(type_name) + "' on rule '" + rule_id +
                              "' — RM does not implement it; the rule would silently "
                              "have zero propensity. " +
                              advice +
                              " Pass --ignore-unsupported to run anyway (rule will not fire).";
      warnings.push_back({Severity::Error, "RateLaw@type=" + std::string(type_name), msg});
    }
  }

  // ERROR-level: an n-ary rule (>= 3 ReactantPatterns) in a shape the
  // engine's n-ary path does not implement (issues #24, #26).
  //
  // Rules of three or more reactant patterns are simulated when every
  // pattern is one connected piece — a single molecule or a bonded complex —
  // and the rate law is elementary; see the NaryState comment in engine.cpp
  // for the propensity and sampler.  The shapes below fall outside that and
  // would otherwise hit the two-slot machinery, whose slot B swallows
  // patterns 2..n into one bond-free pattern that scores zero embeddings for
  // free reactants.  The rule would then hold zero propensity and never
  // fire, with mass still conserved, so the trajectory looks valid unless
  // compared against another engine.
  //
  // This mirrors nary_shape_supported() in engine.cpp; the two must agree,
  // or a rule rejected there and not refused here goes silently inert again.
  constexpr int kMaxNaryPatterns = 6; // == engine.cpp's kMaxNarySlots
  if (auto* rr_list = find_child(model_node, "ListOfReactionRules")) {
    for (auto& rr : rr_list->children) {
      if (rr.name != "ReactionRule")
        continue;
      auto* rp_list = find_child(rr, "ListOfReactantPatterns");
      if (!rp_list)
        continue;

      int rp_count = 0;
      bool all_connected = true;
      for (auto& rpn : rp_list->children) {
        if (rpn.name != "ReactantPattern")
          continue;
        ++rp_count;
        if (!reactant_pattern_connected(rpn))
          all_connected = false;
      }
      if (rp_count < 3)
        continue;

      std::string rate_type = "Ele";
      if (auto* rl = find_child(rr, "RateLaw")) {
        auto it = rl->attributes.find("type");
        if (it != rl->attributes.end())
          rate_type = it->second;
      }

      // Each reason completes "Rule 'r' has N reactant patterns, ...".
      std::string reason;
      if (rp_count > kMaxNaryPatterns) {
        reason = "past the engine's n-ary limit of " + std::to_string(kMaxNaryPatterns);
      } else if (!all_connected) {
        reason = "one of them a disconnected complex — the n-ary path places a "
                 "pattern's non-seed molecules by following its bonds, so the "
                 "molecules of a `.`-joined reactant must be bonded to each other";
      } else if (rate_type != "Ele") {
        // Reachable in practice for `Function` (a local or global rate
        // function on a multi-reactant rule).  `MM` cannot get this far —
        // BNG2 itself refuses to write XML for it: "Michaelis-Menton type
        // ratelaw require exactly 2 reactants".
        reason = "under a '" + rate_type +
                 "' rate law — the n-ary path implements elementary "
                 "(mass-action) rates only";
      } else {
        continue; // supported — the engine simulates this rule
      }

      auto rule_name = opt_attr(rr, "name");
      if (rule_name.empty())
        rule_name = opt_attr(rr, "id");
      std::string msg = "Rule '";
      msg += rule_name;
      msg += "' has ";
      msg += std::to_string(rp_count);
      msg += " reactant patterns, ";
      msg += reason;
      msg += ". The rule would silently have zero propensity and never fire, while "
             "the rest of the model simulates normally. Rewrite it as a sequence of "
             "at most bimolecular steps (e.g. A + A -> A2 followed by A2 + A -> P). "
             "Pass --ignore-unsupported to run anyway (this rule will not fire).";
      warnings.push_back({Severity::Error, "ListOfReactantPatterns", msg});
    }
  }

  // ERROR-level: BNGL `population` keyword (hybrid particle-population SSA,
  // Hogg 2013).  NFsim treats `population`-typed molecule types as bulk
  // counters rather than tracked individuals, with restricted semantics
  // (one molecule per species, populations cannot bind to particles).
  // RM has no equivalent — the keyword shows up as `population="1"` on
  // the MoleculeType XML element and would be silently ignored, causing
  // RM to instantiate population types as ordinary particles. For models
  // with high population counts this both blows up memory and produces
  // trajectories that don't match NFsim's bulk-counter semantics.
  if (auto* mt_list = find_child(model_node, "ListOfMoleculeTypes")) {
    for (auto& mt : mt_list->children) {
      if (mt.name != "MoleculeType")
        continue;
      auto it = mt.attributes.find("population");
      if (it != mt.attributes.end() && it->second == "1") {
        std::string const mt_name = opt_attr(mt, "id");
        warnings.push_back({Severity::Error, "MoleculeType@population",
                            "MoleculeType '" + mt_name +
                                "' declared with `population` keyword — RM does not "
                                "implement hybrid particle-population SSA; this molecule "
                                "type would be silently treated as ordinary particles, "
                                "producing trajectories that diverge from NFsim's "
                                "bulk-counter semantics. Pass --ignore-unsupported to "
                                "run anyway with the population type treated as "
                                "particles (slow on high counts; trajectory will differ)."});
      }
    }
  }

  // ERROR-level: Fixed species ($-prefixed seed species) outside the
  // currently-implemented scope: single-molecule pattern, no bonds,
  // at most one Fixed per MoleculeType.  Anything outside that scope
  // (complex-fixed with bonds, duplicate-type Fixed) would require
  // pattern-based re-instantiation that RM does not currently
  // implement.
  if (auto* sp_list = find_child(model_node, "ListOfSpecies")) {
    std::unordered_map<std::string, int> fixed_type_counts;
    for (auto& spn : sp_list->children) {
      if (spn.name != "Species")
        continue;
      auto it = spn.attributes.find("Fixed");
      if (it == spn.attributes.end() || it->second != "1")
        continue;
      auto sp_name = opt_attr(spn, "name");

      // Count molecules and bonds inside this fixed species.
      int n_mol = 0, n_bond = 0;
      std::string mol_type_name;
      if (auto* ml = find_child(spn, "ListOfMolecules")) {
        for (auto& mn : ml->children) {
          if (mn.name != "Molecule")
            continue;
          ++n_mol;
          if (n_mol == 1)
            mol_type_name = opt_attr(mn, "name");
        }
      }
      if (auto* bl = find_child(spn, "ListOfBonds")) {
        for (auto& bn : bl->children) {
          if (bn.name == "Bond")
            ++n_bond;
        }
      }

      if (n_mol != 1 || n_bond != 0) {
        std::string const msg = "Fixed species '" + sp_name +
                                "' is multi-molecule or bonded (mols=" + std::to_string(n_mol) +
                                ", bonds=" + std::to_string(n_bond) +
                                ") — RM currently "
                                "supports only single-molecule Fixed species with no bonds. Pass "
                                "--ignore-unsupported to run with Fixed enforcement DISABLED "
                                "(this species would behave as if the `$` were absent, which "
                                "silently diverges from BNG2 ODE semantics).";
        warnings.push_back({Severity::Error, "Species@Fixed", msg});
        continue;
      }
      if (++fixed_type_counts[mol_type_name] > 1) {
        std::string const msg = "Multiple Fixed species declared for "
                                "MoleculeType '" +
                                mol_type_name +
                                "' — RM currently allows at "
                                "most one Fixed species per MoleculeType to avoid "
                                "matching overlap. Pass --ignore-unsupported to run with "
                                "Fixed enforcement DISABLED for the duplicate declarations.";
        warnings.push_back({Severity::Error, "Species@Fixed", msg});
      }
    }
  }

  if (any_has_move_connected(model_node))
    warnings.push_back(
        {Severity::Warn, "MoveConnected", "MoveConnected keyword — requires compartments"});

  if (any_rule_has_attr(model_node, "priority"))
    warnings.push_back(
        {Severity::Warn, "priority", "Rule priority modifier — execution order ignored"});

  return warnings;
}

// ---------------------------------------------------------------------------
// parameter_scan / bifurcate helpers
// ---------------------------------------------------------------------------

// Validates the non-range parts of a ScanSpec common to parameter_scan and
// bifurcate.  `who` names the caller for the error text.  Range validation
// (par_min/par_max/n_points/log_scale) lives in build_scan_values.
void validate_scan_spec(const ScanSpec& spec, bool session_active,
                        const std::unordered_map<std::string, double>& base_parameters,
                        const char* who) {
  if (session_active)
    throw std::runtime_error(std::string("Cannot ") + who + " during active session");
  if (spec.parameter.empty())
    throw std::runtime_error(std::string(who) + ": spec.parameter is empty");
  if (!base_parameters.count(spec.parameter))
    throw std::runtime_error(std::string(who) + ": unknown parameter '" + spec.parameter +
                             "' (must be a parameter declared in the loaded XML)");
  if (spec.per_point.n_points < 1)
    throw std::runtime_error(std::string(who) +
                             ": per_point.n_points must be >= 1 (need at least one "
                             "sampled segment to record an endpoint)");
  if (spec.per_point.t_end < spec.per_point.t_start)
    throw std::runtime_error(std::string(who) + ": per_point.t_end (" +
                             std::to_string(spec.per_point.t_end) + ") is earlier than t_start (" +
                             std::to_string(spec.per_point.t_start) + ")");
}

// Resolves a ScanSpec's swept-parameter values.  An explicit `values` list
// takes precedence; otherwise a range is generated from par_min/par_max/
// n_points with optional geometric (log) spacing.  Mirrors BNG's
// par_scan_vals vs par_min/par_max/n_scan_pts precedence and validation.
std::vector<double> build_scan_values(const ScanSpec& spec) {
  if (!spec.values.empty())
    return spec.values;

  if (spec.n_points < 1)
    throw std::runtime_error("parameter_scan: n_points must be >= 1 when no explicit "
                             "value list is given");
  const bool degenerate = (spec.par_min == spec.par_max);
  if (!degenerate && spec.n_points < 2)
    throw std::runtime_error("parameter_scan: n_points must be > 1 when par_min != par_max");
  if (spec.log_scale && (spec.par_min <= 0.0 || spec.par_max <= 0.0))
    throw std::runtime_error("parameter_scan: log_scale requires par_min and par_max > 0");

  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(spec.n_points));
  if (spec.n_points == 1 || degenerate) {
    // A single point (or a zero-width range) is just par_min repeated;
    // sidesteps the (n_points - 1) division below.
    for (int k = 0; k < spec.n_points; ++k)
      values.push_back(spec.par_min);
    return values;
  }

  const double lo = spec.log_scale ? std::log(spec.par_min) : spec.par_min;
  const double hi = spec.log_scale ? std::log(spec.par_max) : spec.par_max;
  const double delta = (hi - lo) / (spec.n_points - 1);
  for (int k = 0; k < spec.n_points; ++k) {
    const double x = lo + (k * delta);
    values.push_back(spec.log_scale ? std::exp(x) : x);
  }
  return values;
}

} // anonymous namespace

// ===========================================================================
// RuleMonkeySimulator pImpl
// ===========================================================================

struct RuleMonkeySimulator::Impl {
  Model model;
  Method method = Method::NfExact;
  std::string xml_path_str;
  std::unordered_map<std::string, double> param_overrides;
  // Direct seed-species amount overrides, keyed by index into
  // `model.initial_species` (issue #23).  Applied by apply_overrides
  // after the concentration-expression walk, so they take precedence
  // over whatever a parameter override derives for the same species.
  std::map<int, double> initial_amount_overrides;
  // True while apply_overrides has left overridden numbers baked into
  // the parsed model, so a later apply with no overrides still knows it
  // must run one restoring pass.
  bool overrides_applied_ = false;
  int molecule_limit = -1;
  double max_clock_step = 0; // 0: the engine's own

  std::unique_ptr<Engine> session;
  // The bonds between molecules the session can make (model_bond_graph,
  // and each kind a species added at run time or a loaded state brought
  // in), against which add_species, set_species_count and load_state
  // refuse a species that would let a complex hold two matches of a
  // MatchOnce reactant (#153).  Empty while the model has none.
  BondGraph match_once_bonds;

  std::vector<std::string> obs_names;
  std::vector<std::string> param_names;
  std::vector<std::string> func_names; // global (non-local) function names
  std::vector<UnsupportedFeature> unsupported_features;

  // Keep a clean copy of parameters for override/restore
  std::unordered_map<std::string, double> base_parameters;

  // ExprTk evaluator for the parameter cascade + Ele/MM rate constants +
  // initial-species concentrations (issue #6).  Its variables are bound
  // by address into `model.parameters` (see build_param_evaluator), so
  // model.parameters keys must never be inserted/erased/whole-map-
  // reassigned after build_param_evaluator() runs — sync_parameters
  // mutates values in place for exactly this reason.  `param_eval_ids_`
  // memoizes compiled-expression ids keyed by the raw expression string.
  bngsim::ExprTkEvaluator param_eval_;
  std::unordered_map<std::string, int> param_eval_ids_;

  // Bind every model parameter into `param_eval_` by address.  Idempotent:
  // re-initialize replaces `model`, so the evaluator is rebuilt from
  // scratch each call (a fresh ExprTkEvaluator drops all prior bindings).
  void build_param_evaluator() {
    param_eval_ = bngsim::ExprTkEvaluator{};
    param_eval_ids_.clear();
    for (auto& name : model.parameter_names_ordered)
      param_eval_.define_variable(name, &model.parameters[name]);
  }

  // How BNG2.pl read the `<Parameter expr=>` of each parameter that has one, as
  // a text for the evaluator.  BNG2 writes its own operators there (`k**2`,
  // `~(k==1)`), which ExprTk refuses or misreads, and it takes a zero written
  // `0.0` for true, so the text is respelled.  Of the ways the versions of BNG2
  // read one (expr::bng2_readings), this is the one that gives the parameter's
  // own `value`.  No entry for a text that cannot be respelled.
  std::unordered_map<std::string, expr::Bng2Reading> param_readings_;

  // The parameters that may hold a zero that BNG2 counts as true (`x 0.0`,
  // `y x`, `z if(c,x,1)`), each with the name of its variable in `param_eval_`.
  // `truths_` has those variables: what a condition makes of the parameter now,
  // 1 or 0.  `full_truths_` is the same with no overrides in force.
  std::unordered_map<std::string, std::string> truth_names_;
  std::unordered_map<std::string, double> truths_;
  std::unordered_map<std::string, double> full_truths_;

  // The value of the `<Parameter expr=>` of `name` at the current parameters.
  // Throws where it does not compile or has no value.
  double resolve_param_expr(const std::string& name) {
    auto const it = param_readings_.find(name);
    return resolve_cached(it != param_readings_.end()
                              ? it->second.value
                              : expr::respell_bng2_operators(model.parameter_expr_attrs.at(name)),
                          param_eval_, param_eval_ids_);
  }

  // Fill `truth_names_` and give each its variable.
  void find_truths() {
    for (bool grew = true; grew;) {
      grew = false;
      for (const auto& name : model.parameter_names_ordered) {
        auto const eit = model.parameter_expr_attrs.find(name);
        if (eit == model.parameter_expr_attrs.end() || truth_names_.count(name) != 0 ||
            !expr::may_be_true_zero(eit->second, truth_names_))
          continue;
        std::string variable = name + "_truth";
        while (model.parameters.count(variable) != 0)
          variable += '_';
        truth_names_[name] = variable;
        param_eval_.define_variable(variable, &truths_[name]);
        grew = true;
      }
    }
  }

  // Work out what a condition makes of `name`, which no override sets, now that
  // it has its value.  Returns whether that has changed.
  bool settle_truth(const std::string& name) {
    auto const it = truths_.find(name);
    if (it == truths_.end())
      return false;
    bool truth = model.parameters.at(name) != 0;
    auto const rit = param_readings_.find(name);
    if (!truth && rit != param_readings_.end() && !rit->second.truth.empty() &&
        disagreements_.count(name) == 0)
      truth = resolve_cached(rit->second.truth, param_eval_, param_eval_ids_) != 0;
    bool const changed = it->second != static_cast<double>(truth);
    it->second = truth ? 1 : 0;
    return changed;
  }

  // Whether `text` reads a parameter that the overrides have moved, or whose
  // zero they have made true or false.  For the cascade, which has the full
  // values in place.
  bool reads_moved_parameter(const std::string& text) const {
    auto const names = expr::collect_variables(text);
    return std::any_of(names.begin(), names.end(), [this](const std::string& name) {
      auto const it = model.parameters.find(name);
      auto const tit = truths_.find(name);
      return (it != model.parameters.end() &&
              !same_parameter_value(it->second, full_values_.at(name))) ||
             (tit != truths_.end() && tit->second != full_truths_.at(name));
    });
  }

  // The value of each parameter with no overrides in force, in full.  The XML
  // has eight digits of it (`value="0.33333333"`), and BNG2.pl works a derived
  // parameter out from all of them (`expr="1/3"`).  The cascade does the same:
  // from the eight digits, `1+(third-2*sixth)*big` is -9 at big = 1e9, for 1
  // (issue #267).  A parameter no override reaches still keeps its loaded
  // `value`; its full value only feeds the parameters, functions and energy
  // patterns that read it.
  //
  // Worked out from the `<Parameter expr=>` texts, once, at load: it
  // depends only on the parsed model.  Where RuleMonkey cannot work one out
  // (`disagreements_`, or no value), this is the loaded value.
  std::unordered_map<std::string, double> full_values_;

  // What each parameter's `expr` gives at the full values.  A parameter whose
  // expr does not compile, or has no value there, gets no entry (see
  // cascade_overrides).
  //
  // This is the gate that lets sync_parameters re-derive from `expr`
  // without perturbing anything an override does not actually touch: a
  // parameter whose expr-resolved value is unmoved from this baseline
  // keeps its loaded `value`, digit for digit.  Without it, merely
  // calling set_param on an unrelated parameter would silently re-round
  // every derived quantity in the model to expr precision (issue #23).
  std::unordered_map<std::string, double> symbolic_base_;

  // The parameters whose `<Parameter expr=>` does not give their own
  // `value=` with no overrides in force, and what it gives instead.  The
  // cascade cannot tell what an override makes of one, so it refuses an
  // override that reaches one (issue #258).
  std::unordered_map<std::string, double> disagreements_;

  // Set every parameter to its loaded value.  IN PLACE: `param_eval_` binds
  // its variables by address into `model.parameters`, so the map's nodes must
  // not be relocated, and a whole-map `model.parameters = base_parameters`
  // could do exactly that.  The two maps carry the identical key set
  // (parameters are never added or removed after load).
  void reset_to_loaded_values() {
    for (auto& [name, val] : model.parameters) {
      auto bit = base_parameters.find(name);
      if (bit != base_parameters.end())
        val = bit->second;
    }
  }

  // How far the last digits of a double could move the `<Parameter expr=>` text
  // `text` at the current parameters.  BNG2.pl works in doubles too, but not
  // always in the same steps (it raises to a power where ExprTk multiplies),
  // and `1-f^2-2*f*(1-f)-(1-f)^2` keeps nothing but the difference: 0 for one,
  // 1e-16 for the other.  Taken from how far each number and name in the text
  // moves it when scaled by itself, so it is in proportion to the terms.  Two
  // scaled values are compared, and not one with the value itself, so that a
  // condition the scaling turns over, `if(b==2,p,1e30)`, does not count.
  double arithmetic_noise(const std::string& text) {
    constexpr double kLastDigits = 1e-14;
    auto const once = expr::scale_each_operand(text, "1.001");
    auto const twice = expr::scale_each_operand(text, "1.002");
    double noise = 0.0;
    for (std::size_t i = 0; i < once.size(); ++i) {
      try {
        double const moved = std::abs(resolve_cached(twice[i], param_eval_, param_eval_ids_) -
                                      resolve_cached(once[i], param_eval_, param_eval_ids_));
        if (std::isfinite(moved))
          noise += moved;
      } catch (const std::exception&) { // NOLINT(bugprone-empty-catch)
        // No value there, so this operand says nothing.
      }
    }
    return noise / 0.001 * kLastDigits;
  }

  // The full value of `name`, worked out from the values the parameters hold
  // now, or nullopt where its eight digits are all RuleMonkey knows of it.
  // `readings` are those of its `expr`, and `rounded` has the parameters of
  // which only the eight digits are known.  Notes the reading that gives the
  // parameter's `value` in `param_readings_`, and what it gives in
  // `symbolic_base_`; where none does, what the first gives in
  // `disagreements_`.
  //
  // BNG2.pl worked each `value` out from the full values of the others and
  // wrote eight digits of it (%.8g).  Done the same way here, an expression
  // read alike gives those eight digits: all 39,580 parameters in the 1,589
  // BNG2 models this was measured on do, to the 5e-8 that %.8g rounds by.  One
  // that does not has a `value` edited by hand, or hangs on the last digit of a
  // double (`if(x/6*6==x,1,2)`).
  //
  // A parameter that reads one of those is worked out from its eight digits,
  // and has to agree to 1 part in 10,000 only, since a power or a difference
  // magnifies the rounding.
  std::optional<double> full_value(const std::string& name,
                                   const std::vector<expr::Bng2Reading>& readings,
                                   const std::unordered_set<std::string>& rounded) {
    constexpr double kWrittenDigits = 1e-7;
    constexpr double kRoundedInputs = 1e-4;
    symbolic_base_.erase(name);
    disagreements_.erase(name);
    auto const value_of = [&](const std::string& text) -> std::optional<double> {
      try {
        return resolve_cached(text, param_eval_, param_eval_ids_);
      } catch (const std::exception&) {
        // No value.  The loaded one stands until an override moves something
        // the text reads, and the cascade tries it again then and refuses the
        // override if it still has none.
        return std::nullopt;
      }
    };
    auto const eit = model.parameter_expr_attrs.find(name);
    if (eit == model.parameter_expr_attrs.end())
      return value_of(model.parameter_value_attrs.at(name));

    auto const names = expr::collect_variables(eit->second);
    bool const reads_rounded = std::any_of(
        names.begin(), names.end(), [&](const std::string& n) { return rounded.count(n) != 0; });
    double const loaded = base_parameters.at(name);
    std::optional<double> given;
    for (const auto& reading : readings) {
      auto const value = value_of(reading.value);
      if (!value)
        continue;
      bool const agrees =
          near_parameter_value(*value, loaded, reads_rounded ? kRoundedInputs : kWrittenDigits);
      if (agrees || std::abs(*value - loaded) <= arithmetic_noise(reading.value)) {
        param_readings_[name] = reading;
        symbolic_base_[name] = *value;
        // Within the noise, both are what the terms left over, and BNG2.pl's is
        // the one that those that read it were worked out from.
        if (!agrees)
          return loaded;
        return reads_rounded ? std::nullopt : value;
      }
      if (!given)
        given = value;
    }
    if (!readings.empty())
      param_readings_[name] = readings.front();
    if (given)
      disagreements_[name] = *given;
    return std::nullopt;
  }

  // Populate `full_values_`, `full_truths_`, `symbolic_base_` and
  // `disagreements_`.  MUST be
  // called with model.parameters holding the loaded values, which is exactly
  // the state sync_parameters is in right after it resets them, and leaves
  // them so.
  //
  // All of it is judged at the loaded values.  Where two readings of a text
  // agree there, the first counts: how the BNG2 that wrote the XML reads it, or
  // 2.9.7 if the XML does not say.
  void build_symbolic_baseline() {
    find_truths();
    std::unordered_map<std::string, std::vector<expr::Bng2Reading>> readings;
    for (const auto& [name, text] : model.parameter_expr_attrs) {
      try {
        readings[name] = expr::bng2_readings(text, truth_names_, model.and_gives_last);
      } catch (const std::runtime_error&) {
        // Not respelled, so it has no value: resolve_param_expr says why.
        readings[name].clear();
      }
    }
    std::vector<expr::Bng2Reading> const none;
    std::unordered_set<std::string> rounded;
    // Each pass settles the parameters whose inputs the last one settled.
    std::size_t const max_passes = model.parameter_names_ordered.size() + 1;
    bool changed = true;
    for (std::size_t pass = 0; changed && pass < max_passes; ++pass) {
      changed = false;
      for (const auto& name : model.parameter_names_ordered) {
        auto const rit = readings.find(name);
        auto const full = full_value(name, rit != readings.end() ? rit->second : none, rounded);
        bool const newly_rounded = !full && rounded.insert(name).second;
        bool const no_longer = full && rounded.erase(name) != 0;
        double const value = full.value_or(base_parameters.at(name));
        double& current = model.parameters.at(name);
        changed = changed || newly_rounded || no_longer || !same_parameter_value(value, current);
        current = value;
        changed = settle_truth(name) || changed;
      }
    }
    full_values_.insert(model.parameters.begin(), model.parameters.end());
    full_truths_ = truths_;
    reset_to_loaded_values();
  }

  // Rebuild model.parameters from base_parameters + param_overrides,
  // cascading derived parameter expressions so an override on a base
  // parameter propagates to any parameter that references it
  // (e.g., `B = 2*A` recomputes when A is overridden).
  //
  // Cheap enough to call from set_param / clear_param_overrides so
  // get_parameter() returns a coherent view between runs without
  // requiring a full apply_overrides() rate-law / species walk.
  void sync_parameters() {
    reset_to_loaded_values();
    if (!param_overrides.empty()) {
      // The cascade works from the full values.  An override to the loaded
      // value moves nothing: 0.33333333 is how the XML writes 1/3.
      for (auto& [name, val] : model.parameters) {
        auto const oit = param_overrides.find(name);
        bool const moved = oit != param_overrides.end() &&
                           !same_parameter_value(oit->second, base_parameters.at(name));
        val = moved ? oit->second : full_values_.at(name);
        if (auto const tit = truths_.find(name); tit != truths_.end())
          tit->second = moved ? static_cast<double>(val != 0) : full_truths_.at(name);
      }
      cascade_overrides();
      // Functions and energy patterns read these (issue #269).
      model.function_parameters = model.parameters;
      // What no override moved has its loaded `value`.
      for (auto& [name, val] : model.parameters)
        if (same_parameter_value(val, full_values_.at(name)))
          val = base_parameters.at(name);
      for (const auto& [name, val] : param_overrides)
        if (auto const it = model.parameters.find(name); it != model.parameters.end())
          it->second = val;
    } else {
      model.function_parameters = full_values_;
    }

    // Throws, leaving the parameters as resolved; set_param and the scan
    // chain then restore the overrides and sync again.
    refuse_nan_parameters(model, param_overrides);
    sync_initial_amounts();
  }

  // Re-cascade in declaration order, from the full values, which
  // sync_parameters has put in place: a parameter not directly
  // overridden re-resolves its parsed expression against the
  // current (overridden) map.  Overridden parameters keep their
  // override regardless of expression.
  //
  // Two sources are in play per parameter.  `<Parameter expr=>` is the
  // symbolic derivation and is the only one that can propagate an
  // override; `<Parameter value=>` is BNG2's already-collapsed number,
  // which re-resolves to itself and therefore cannot.  Prefer `expr`,
  // but only where it moves the parameter off its symbolic baseline —
  // i.e. where the override genuinely reaches it.  Everything else
  // keeps the loaded `value` byte for byte, so a model simulated with
  // an override on parameter X is numerically identical to the
  // un-overridden model everywhere X does not reach (issue #23).
  //
  // Throws where an override reaches a parameter whose expression has no
  // value: it does not compile, or a function it calls refuses its
  // arguments (mratio).  Such a parameter used to keep the value it was
  // loaded with, without a word.  So did one whose expression did not give
  // its own `value` at load (`disagreements_`), and that is refused too.
  //
  // Iterate to fixed point so a chain `C = 2*B; B = 2*A; A = ...`
  // declared in NON-dependency order still settles after a
  // set_param("A", x), as load_model's dependency-ordered resolution
  // does at parse time.  BNG2 emits parameters in dependency order so a
  // single pass settles in practice, but hand-crafted XML or a
  // future emitter shouldn't silently produce a stale derived
  // value.  Cap at param_count + 4 to bound the work and bail on
  // dependency cycles (which can't resolve regardless).
  void cascade_overrides() {
    // Why each parameter that has no value has none, as of its last pass: a
    // pass can meet a parameter before those it reads have settled.
    std::unordered_map<std::string, std::string> failures;
    const int max_passes = static_cast<int>(model.parameter_names_ordered.size()) + 4;
    bool hit_cap = false;
    for (int pass = 0; pass < max_passes; ++pass) {
      bool changed = false;
      for (auto& name : model.parameter_names_ordered) {
        if (param_overrides.count(name) != 0 || disagreements_.count(name) != 0)
          continue;
        try {
          double resolved = 0.0;
          auto const eit = model.parameter_expr_attrs.find(name);
          auto const sit = symbolic_base_.find(name);
          bool const has_baseline = sit != symbolic_base_.end();
          if (has_baseline ||
              (eit != model.parameter_expr_attrs.end() && reads_moved_parameter(eit->second))) {
            const double from_expr = resolve_param_expr(name);
            // Unmoved from baseline => no override reaches this
            // parameter => sync_parameters gives it its loaded `value`,
            // not the expr re-rounding of it.
            resolved = has_baseline && from_expr == sit->second ? full_values_.at(name) : from_expr;
          } else {
            resolved =
                resolve_cached(model.parameter_value_attrs.at(name), param_eval_, param_eval_ids_);
          }
          failures.erase(name);
          if (!same_parameter_value(resolved, model.parameters[name])) {
            model.parameters[name] = resolved;
            changed = true;
          }
          changed = settle_truth(name) || changed;
        } catch (const std::exception& e) {
          failures[name] = e.what();
        }
      }
      if (!changed) {
        break;
      }
      if (pass == max_passes - 1) {
        hit_cap = true;
      }
    }
    if (hit_cap) {
      std::fprintf(stderr,
                   "Warning: parameter override cascade did not converge after %d passes "
                   "(parameter count = %zu); a dependency cycle is likely. "
                   "Stale parameter values may be used.\n",
                   max_passes, model.parameter_names_ordered.size());
    }
    refuse_underivable_parameter(failures);
  }

  // Refuse the overrides if one of them reaches a parameter in `failures` or
  // `disagreements_`, naming the first in declaration order.  One that reads
  // nothing that has moved keeps its loaded value, which is right: BNG2's
  // `value="Inf"`, which ExprTk does not read, is one.
  void
  refuse_underivable_parameter(const std::unordered_map<std::string, std::string>& failures) const {
    for (const auto& name : model.parameter_names_ordered) {
      if (param_overrides.count(name) != 0)
        continue;
      auto const fit = failures.find(name);
      auto const dit = disagreements_.find(name);
      if (fit == failures.end() && dit == disagreements_.end())
        continue;
      auto const eit = model.parameter_expr_attrs.find(name);
      const std::string& source = eit != model.parameter_expr_attrs.end()
                                      ? eit->second
                                      : model.parameter_value_attrs.at(name);
      if (!reads_moved_parameter(source))
        continue;
      std::string msg = "parameter '";
      msg += name;
      msg += "' (";
      msg += source;
      msg += ") depends on an overridden parameter and cannot be ";
      if (dit != disagreements_.end()) {
        std::array<char, 32> given{};
        std::snprintf(given.data(), given.size(), "%.8g", dit->second);
        msg += "worked out: at the loaded parameters its expression gives ";
        msg += given.data();
        msg += " in RuleMonkey, and the XML has value=\"";
        msg += model.parameter_value_attrs.at(name);
        msg += "\" (override it as well to say what it is)";
      } else {
        msg += "evaluated: ";
        msg += fit->second;
      }
      throw std::runtime_error(msg);
    }
  }

  // Re-resolve every seed-species amount against the current parameter
  // map, then re-apply the direct pins on top.  Called from
  // sync_parameters so `SpeciesInit::concentration` stays coherent with
  // `model.parameters` between runs, the same contract get_parameter()
  // already offers for parameters — which is what lets initial_species()
  // and get_initial_amount() answer without a run in between.
  void sync_initial_amounts() {
    for (auto& si : model.initial_species) {
      if (!si.concentration_expr.empty())
        si.concentration = resolve_cached(si.concentration_expr, param_eval_, param_eval_ids_);
    }
    // Direct seed-amount overrides win over the re-resolved expression:
    // set_initial_amount is the escape hatch for amounts that no
    // parameter drives (a literal `concentration="1000"`), so it must not
    // be undone by the walk above (issue #23).
    for (const auto& [idx, amount] : initial_amount_overrides)
      model.initial_species[idx].concentration = amount;
  }

  // Resolve a caller-supplied seed-species key to an index into
  // `model.initial_species`.  Matches the BNGL `<Species name=>` pattern
  // first — that is what initial_species() reports and what a modeller
  // recognises — then falls back to the XML `<Species id=>` ("S1").
  int resolve_initial_species(const std::string& key, const char* caller) const {
    int by_name = -1;
    for (int i = 0; i < static_cast<int>(model.initial_species.size()); ++i) {
      if (model.initial_species[i].name != key)
        continue;
      if (by_name >= 0)
        throw std::runtime_error(std::string(caller) + ": seed species name '" + key +
                                 "' is declared more than once; use the XML <Species id=> instead");
      by_name = i;
    }
    if (by_name >= 0)
      return by_name;
    for (int i = 0; i < static_cast<int>(model.initial_species.size()); ++i) {
      if (model.initial_species[i].id == key)
        return i;
    }
    throw std::runtime_error(std::string(caller) + ": '" + key +
                             "' is not a seed species of the loaded XML (expected a <Species "
                             "name=> BNGL pattern or a <Species id=>)");
  }

  // `call` on the active session, which ends if the engine stopped part-way
  // through an event or an edit of the molecules (issues #147, #256): what is
  // left is half applied.  Every call that changes the session comes through
  // here.
  template <typename F> auto on_session(F call) {
    try {
      return call(*session);
    } catch (...) {
      if (session->refused())
        session.reset();
      throw;
    }
  }

  // One segment of the session.  A run refused mid-event (a rate that
  // evaluates negative or NaN, issue #147) leaves the engine's state half
  // updated, so the session ends with it: the caller must initialize again.
  // Any other exception (a cancellation, a refused TimeSpec) leaves it live.
  Result run_session(const TimeSpec& ts, const CancelCallback& should_continue) {
    return on_session([&](Engine& engine) { return engine.run(ts, should_continue); });
  }

  // Work the Arrhenius rates, and the energies they are counted from, out from
  // the full values (issue #269).
  void resolve_energies() {
    if (std::none_of(model.rules.begin(), model.rules.end(), [](const Rule& rule) {
          return rule.rate_law.from_energies || rule.rate_law.arrhenius;
        }))
      return;
    // The evaluator reads `model.parameters` in place, so lend that the full
    // values.
    std::unordered_map<std::string, double> const shown = model.parameters;
    auto const put = [&](const std::unordered_map<std::string, double>& from) {
      for (auto& [name, val] : model.parameters)
        val = from.at(name);
    };
    put(model.function_parameters);
    try {
      for (auto& rule : model.rules) {
        auto& rl = rule.rate_law;
        if (rl.from_energies)
          rl.rate_value = resolve_cached(rl.rate_expr, param_eval_, param_eval_ids_);
        // An Arrhenius rule on the exact path counts its rate at each firing
        // from phi, Ea0 and the energy patterns' energies (issue #109).
        if (rl.arrhenius) {
          rl.arr_phi = resolve_cached(rl.arr_phi_expr, param_eval_, param_eval_ids_);
          rl.arr_ea0 = resolve_cached(rl.arr_ea0_expr, param_eval_, param_eval_ids_);
        }
      }
      for (auto& ep : model.arrhenius.patterns)
        if (!ep.energy_expr.empty())
          ep.energy = resolve_cached(ep.energy_expr, param_eval_, param_eval_ids_);
    } catch (...) {
      put(shown);
      throw;
    }
    put(shown);
  }

  // Full override application: parameter cascade + re-resolve every
  // parsed-at-load-time numeric field that the engine reads directly
  // (Ele rate constants, MM kcat/Km, initial species concentrations,
  // Fixed-species target counts).  Called by run / initialize /
  // load_state immediately before the Engine snapshot is taken.
  void apply_overrides() {
    sync_parameters();

    const bool have_overrides = !param_overrides.empty() || !initial_amount_overrides.empty();

    // No overrides → no re-resolution to do.  `load_model`'s parse-time
    // cascade already resolved every Ele/MM rate value and initial-species
    // concentration against `base_parameters`, and `base_parameters ==
    // model.parameters` when `param_overrides.empty()` (sync_parameters is
    // called from set_param / clear_param_overrides to maintain that
    // invariant), so the walk below would just rewrite the same values.
    //
    // The `overrides_applied_` latch is what makes clearing an override
    // actually take effect: the walk below MUTATES the parsed model in
    // place, so if a prior apply wrote overridden numbers into
    // `rate_value` / `concentration`, skipping the walk now would leave
    // those stale — the run would keep simulating the cleared override
    // even though get_parameter() reports the restored value.  One more
    // pass against the (already restored) parameter map puts them back.
    if (!have_overrides && !overrides_applied_)
      return;
    overrides_applied_ = have_overrides;

    // Ele/MM rate values are baked from `model.parameters` at parse time.
    // Re-resolve them here so set_param overrides actually reach Engine
    // (which reads `rate_value` / `mm_kcat` / `mm_Km` directly for the
    // non-dynamic paths). Function rate laws evaluate against eval_vars
    // built live from `model.function_parameters`, so they need no fix-up.
    for (auto& rule : model.rules) {
      auto& rl = rule.rate_law;
      if (rl.type == RateLawType::Ele && !rl.rate_expr.empty() && !rl.from_energies)
        rl.rate_value = resolve_cached(rl.rate_expr, param_eval_, param_eval_ids_);
      else if (rl.type == RateLawType::MM) {
        if (!rl.mm_kcat_expr.empty())
          rl.mm_kcat = resolve_cached(rl.mm_kcat_expr, param_eval_, param_eval_ids_);
        if (!rl.mm_Km_expr.empty())
          rl.mm_Km = resolve_cached(rl.mm_Km_expr, param_eval_, param_eval_ids_);
      }
    }
    resolve_energies();

    // Initial species concentrations are likewise baked at parse time
    // (Engine reads SpeciesInit::concentration during init_species), but
    // sync_parameters above already refreshed them via
    // sync_initial_amounts.  FixedSpecies::target_count is derived from
    // the same value during parse, so refresh it here from the
    // (possibly re-resolved) source.
    for (auto& fs : model.fixed_species) {
      if (fs.source_init_idx >= 0 &&
          fs.source_init_idx < static_cast<int>(model.initial_species.size())) {
        const auto& si = model.initial_species[fs.source_init_idx];
        fs.target_count = seed_copies(si.concentration, si.name);
      }
    }
  }

  // Endpoint observable / global-function values for one chain of scan
  // points.  Both matrices are row-major: `obs[point_idx][obs_idx]`.
  struct ScanChainEndpoints {
    std::vector<std::vector<double>> obs;
    std::vector<std::vector<double>> fun;
  };

  // Runs an ordered sequence of `(parameter = value)` scan points and
  // returns the endpoint (last sample row) of each point's trajectory.
  //
  // `reset_conc == true`: every point is an independent run() from the
  // model's seed species — the dose-response case.  `reset_conc == false`:
  // every point continues from the prior point's final molecular state,
  // threaded through an in-memory copy of the state file, so the sweep is
  // one continuous-time trajectory sharing a single RNG stream.
  //
  // The swept override is restored to its pre-call state on the way out
  // (including the exception path), leaving the simulator exactly as the
  // caller configured it.  Assumes no session is active on entry.
  ScanChainEndpoints run_scan_chain(const std::string& parameter, const std::vector<double>& values,
                                    const TimeSpec& per_point, bool reset_conc,
                                    std::uint64_t seed) {
    // Snapshot the swept parameter's prior override so the chain is
    // side-effect free regardless of how it exits.
    const bool had_override = param_overrides.count(parameter) != 0;
    const double prior_value = had_override ? param_overrides.at(parameter) : 0.0;
    auto restore_override = [&]() {
      if (had_override)
        param_overrides[parameter] = prior_value;
      else
        param_overrides.erase(parameter);
      sync_parameters();
    };

    // A carry-over point ends by saving the session, and the next point,
    // whose Engine is built from the re-resolved parameters, loads it.  The
    // state stays in memory (issue #92).  It used to go through
    // rm_scan_<n>.rmstate in the temp directory, with n from a counter that
    // restarted at 0 in every process, so two processes running chains at
    // once wrote and read the same file: a failed load, a runaway one, or a
    // silent continuation from the other process's pool, clock and RNG.
    std::string carried_state;
    const double duration = per_point.t_end - per_point.t_start;

    ScanChainEndpoints out;
    out.obs.reserve(values.size());
    out.fun.reserve(values.size());

    try {
      for (std::size_t k = 0; k < values.size(); ++k) {
        param_overrides[parameter] = values[k];
        sync_parameters();
        apply_overrides();

        Result r;
        if (reset_conc) {
          // Fresh, independent run from seed species at per_point.t_start.
          // Every point uses the same seed: as in BNG, the seed is
          // run-level, not per-point, so points share a random stream.
          Engine engine(model, seed, molecule_limit, max_clock_step);
          r = engine.run(TimeSpec{per_point.t_start, per_point.t_end, per_point.n_points, {}});
        } else {
          // Carry-over chain: point 0 starts from seed species at
          // per_point.t_start, as a fresh point does (issue #98); every
          // later point resumes the prior point's pool + RNG state, and its
          // clock.
          if (k == 0) {
            session = std::make_unique<Engine>(model, seed, molecule_limit, max_clock_step);
            session->initialize(per_point.t_start);
          } else {
            session = std::make_unique<Engine>(model, 0, molecule_limit, max_clock_step);
            std::istringstream is(carried_state);
            session->load_state(is);
          }
          const double t0 = session->current_time();
          r = session->run(TimeSpec{t0, t0 + duration, per_point.n_points, {}});
          if (k + 1 < values.size()) {
            std::ostringstream os;
            session->save_state(os);
            carried_state = os.str();
          }
          session.reset();
        }

        // Endpoint = the last sample row (the values at t_end).
        if (r.n_times() == 0)
          throw std::runtime_error("run_scan_chain: point produced no samples");
        std::vector<double> obs_row(r.n_observables());
        for (std::size_t o = 0; o < r.n_observables(); ++o)
          obs_row[o] = r.observable_data[o].back();
        std::vector<double> fun_row(r.n_functions());
        for (std::size_t f = 0; f < r.n_functions(); ++f)
          fun_row[f] = r.function_data[f].back();
        out.obs.push_back(std::move(obs_row));
        out.fun.push_back(std::move(fun_row));
      }
    } catch (...) {
      session.reset();
      restore_override();
      throw;
    }

    restore_override();
    return out;
  }
};

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

RuleMonkeySimulator::RuleMonkeySimulator(const std::string& xml_path, Method method) {
  if (xml_path.empty())
    throw std::runtime_error("XML path must not be empty");
  impl_ = std::make_unique<Impl>();
  impl_->method = method;
  impl_->xml_path_str = xml_path;
  impl_->model = load_model(xml_path, &impl_->unsupported_features);
  // Bind the parameter cascade evaluator onto the now-final model.
  // load_model resolved every parameter / Ele / MM / concentration once
  // already (its own load-time evaluator); param_eval_ takes over for
  // set_param re-resolution (sync_parameters / apply_overrides).
  impl_->build_param_evaluator();
  impl_->base_parameters = impl_->model.parameters;
  // load_model worked with the eight digits of each `value`.
  impl_->build_symbolic_baseline();
  impl_->model.function_parameters = impl_->full_values_;
  impl_->resolve_energies();
  impl_->obs_names = impl_->model.observable_names_ordered;
  impl_->param_names = impl_->model.parameter_names_ordered;
  // Global (non-local) functions only, and not the `reactant_N()`
  // placeholders, which have a value only inside a rule (issue #59) — must
  // use the same filter and declaration order as
  // Engine::output_function_names so the simulator's function_names()
  // agrees with a Result's function_names.
  for (const auto& gf : impl_->model.functions) {
    if (!gf.is_local() && gf.reactant_count_index == 0)
      impl_->func_names.push_back(gf.name);
  }
}

RuleMonkeySimulator::~RuleMonkeySimulator() = default;
RuleMonkeySimulator::RuleMonkeySimulator(RuleMonkeySimulator&&) noexcept = default;
RuleMonkeySimulator& RuleMonkeySimulator::operator=(RuleMonkeySimulator&&) noexcept = default;

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

std::vector<std::string> RuleMonkeySimulator::observable_names() const { return impl_->obs_names; }

std::vector<std::string> RuleMonkeySimulator::function_names() const { return impl_->func_names; }

std::vector<std::string> RuleMonkeySimulator::parameter_names() const { return impl_->param_names; }

const std::string& RuleMonkeySimulator::xml_path() const { return impl_->xml_path_str; }

Method RuleMonkeySimulator::method() const { return impl_->method; }

const std::vector<UnsupportedFeature>& RuleMonkeySimulator::unsupported_features() const {
  return impl_->unsupported_features;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

void RuleMonkeySimulator::set_param(const std::string& name, double value) {
  if (impl_->session)
    throw std::runtime_error("Cannot set_param during active session");
  if (!impl_->base_parameters.count(name))
    throw std::runtime_error("Unknown parameter '" + name +
                             "' (set_param only accepts names declared in the loaded XML)");
  if (std::isnan(value))
    throw std::runtime_error("set_param: value for '" + name + "' is NaN");
  // A value that makes a derived parameter NaN is refused, and leaves the
  // overrides as they were (issue #146).
  auto prior = impl_->param_overrides;
  impl_->param_overrides[name] = value;
  try {
    impl_->sync_parameters();
  } catch (...) {
    impl_->param_overrides = std::move(prior);
    impl_->sync_parameters();
    throw;
  }
}

void RuleMonkeySimulator::set_params(const std::vector<std::pair<std::string, double>>& values) {
  if (impl_->session)
    throw std::runtime_error("Cannot set_params during active session");
  for (const auto& [name, value] : values) {
    if (!impl_->base_parameters.count(name))
      throw std::runtime_error("Unknown parameter '" + name +
                               "' (set_params only accepts names declared in the loaded XML)");
    if (std::isnan(value))
      throw std::runtime_error("set_params: value for '" + name + "' is NaN");
  }
  // One change: the derived parameters are checked once, on the result, so a
  // point that set_param could reach only through a NaN is taken (issue #159).
  // A refusal leaves the overrides as they were.
  auto prior = impl_->param_overrides;
  for (const auto& [name, value] : values)
    impl_->param_overrides[name] = value;
  try {
    impl_->sync_parameters();
  } catch (...) {
    impl_->param_overrides = std::move(prior);
    impl_->sync_parameters();
    throw;
  }
}

void RuleMonkeySimulator::clear_param_overrides() {
  if (impl_->session)
    throw std::runtime_error("Cannot clear_param_overrides during active session");
  impl_->param_overrides.clear();
  impl_->sync_parameters();
}

std::vector<InitialSpeciesRow> RuleMonkeySimulator::initial_species() const {
  std::vector<InitialSpeciesRow> rows;
  rows.reserve(impl_->model.initial_species.size());
  for (int i = 0; i < static_cast<int>(impl_->model.initial_species.size()); ++i) {
    const auto& si = impl_->model.initial_species[i];
    InitialSpeciesRow row;
    row.id = si.id;
    row.name = si.name;
    row.concentration_expr = si.concentration_expr;
    row.amount = si.concentration;
    row.overridden = impl_->initial_amount_overrides.count(i) != 0;
    rows.push_back(std::move(row));
  }
  return rows;
}

double RuleMonkeySimulator::get_initial_amount(const std::string& key) const {
  int const idx = impl_->resolve_initial_species(key, "get_initial_amount");
  return impl_->model.initial_species[idx].concentration;
}

void RuleMonkeySimulator::set_initial_amount(const std::string& key, double amount) {
  if (impl_->session)
    throw std::runtime_error("Cannot set_initial_amount during active session");
  if (!std::isfinite(amount) || amount < 0.0)
    throw std::runtime_error("set_initial_amount: amount for '" + key +
                             "' must be a finite, non-negative molecule count");
  int const idx = impl_->resolve_initial_species(key, "set_initial_amount");
  impl_->initial_amount_overrides[idx] = amount;
  impl_->sync_parameters();
}

void RuleMonkeySimulator::clear_initial_amount_overrides() {
  if (impl_->session)
    throw std::runtime_error("Cannot clear_initial_amount_overrides during active session");
  impl_->initial_amount_overrides.clear();
  impl_->sync_parameters();
}

void RuleMonkeySimulator::set_molecule_limit(int limit) {
  if (impl_->session)
    throw std::runtime_error("Cannot set_molecule_limit during active session");
  impl_->molecule_limit = limit;
}

void RuleMonkeySimulator::set_max_clock_step(double dt) {
  if (impl_->session)
    throw std::runtime_error("Cannot set_max_clock_step during active session");
  bool const usable = std::isfinite(dt) && dt >= 0; // false for NaN too
  if (!usable) {
    std::ostringstream msg;
    msg << "set_max_clock_step: the step must be finite and not negative, got " << dt;
    throw std::runtime_error(msg.str());
  }
  impl_->max_clock_step = dt;
}

void RuleMonkeySimulator::set_block_same_complex_binding(bool value) {
  if (impl_->session)
    throw std::runtime_error("Cannot set_block_same_complex_binding during active session");
  // `false` is deprecated, and the method goes in 4.0 (issue #139).  Say so
  // once per process: a host that builds many simulators, such as a fitting
  // loop, would otherwise repeat the line for every one.
  if (!value) {
    static std::once_flag warned;
    std::call_once(warned, [] {
      std::fprintf(stderr,
                   "Warning: set_block_same_complex_binding(false) (-no-bscb) is deprecated and "
                   "will be removed in RuleMonkey 4.0. It runs NFsim's loose mode without "
                   "complex bookkeeping, which is not a BNGL semantics: a bimolecular rule may "
                   "take both reactants from one complex, and a rule's products need not come "
                   "apart. See issue #139.\n");
    });
  }
  impl_->model.block_same_complex_binding = value;
}

// ---------------------------------------------------------------------------
// One-shot simulation
// ---------------------------------------------------------------------------

Result RuleMonkeySimulator::run(const TimeSpec& ts, std::uint64_t seed,
                                const CancelCallback& should_continue) {
  // A reversed window runs nothing and labels the seed state with every
  // sample time, as simulate() and parameter_scan already refuse to.
  if (ts.t_end < ts.t_start)
    throw std::runtime_error("run: t_end (" + std::to_string(ts.t_end) +
                             ") is earlier than t_start (" + std::to_string(ts.t_start) + ")");
  impl_->apply_overrides();
  Engine engine(impl_->model, seed, impl_->molecule_limit, impl_->max_clock_step);
  return engine.run(ts, should_continue);
}

// ---------------------------------------------------------------------------
// Replicate ensembles (issue #113)
// ---------------------------------------------------------------------------

namespace {

// Running mean and sum of squared deviations (Welford) for one
// [column][time] block.  add() must be fed replicates in replicate order:
// that order, not the order workers finish in, is what makes the
// statistics bit-identical across thread counts.
struct WelfordBlock {
  std::vector<std::vector<double>> mean;
  std::vector<std::vector<double>> m2;

  void add(const std::vector<std::vector<double>>& x, int k) {
    if (k == 1) {
      mean = x;
      m2.assign(x.size(), {});
      for (std::size_t c = 0; c < x.size(); ++c)
        m2[c].assign(x[c].size(), 0.0);
      return;
    }
    for (std::size_t c = 0; c < x.size(); ++c)
      for (std::size_t t = 0; t < x[c].size(); ++t) {
        double const delta = x[c][t] - mean[c][t];
        mean[c][t] += delta / k;
        m2[c][t] += delta * (x[c][t] - mean[c][t]);
      }
  }

  // Sample standard deviation; 0 for a single replicate.
  std::vector<std::vector<double>> sd(int n) const {
    std::vector<std::vector<double>> out(m2.size());
    for (std::size_t c = 0; c < m2.size(); ++c) {
      out[c].resize(m2[c].size(), 0.0);
      if (n > 1)
        for (std::size_t t = 0; t < m2[c].size(); ++t)
          out[c][t] = std::sqrt(m2[c][t] / (n - 1));
    }
    return out;
  }
};

} // namespace

EnsembleResult RuleMonkeySimulator::run_ensemble(const TimeSpec& ts, const EnsembleSpec& spec,
                                                 std::uint64_t base_seed,
                                                 const CancelCallback& should_continue) {
  if (spec.n_reps < 1)
    throw std::runtime_error("run_ensemble: n_reps must be >= 1 (got " +
                             std::to_string(spec.n_reps) + ")");
  if (spec.n_threads < 0)
    throw std::runtime_error("run_ensemble: n_threads must be >= 0 (got " +
                             std::to_string(spec.n_threads) + ")");
  if (ts.t_end < ts.t_start)
    throw std::runtime_error("run_ensemble: t_end (" + std::to_string(ts.t_end) +
                             ") is earlier than t_start (" + std::to_string(ts.t_start) + ")");

  // The one write to shared state, done before any worker exists.  From
  // here on the model is only read: each Engine copies it at construction.
  // An active session is untouched, as by run(): its engine has its own copy.
  impl_->apply_overrides();
  const Model& model = impl_->model;
  int const molecule_limit = impl_->molecule_limit;
  double const max_clock_step = impl_->max_clock_step;
  int const n_reps = spec.n_reps;

  EnsembleResult out;
  out.n_reps = n_reps;
  out.base_seed = base_seed;
  WelfordBlock obs_stats;
  WelfordBlock fn_stats;
  int folded = 0;

  detail::run_replicates(
      n_reps, spec.n_threads, should_continue,
      [&](int i, const CancelCallback& poll) {
        Engine engine(model, base_seed + static_cast<std::uint64_t>(i), molecule_limit,
                      max_clock_step);
        return engine.run(ts, poll);
      },
      [&](Result&& r) {
        if (++folded == 1) {
          out.time = r.time;
          out.observable_names = r.observable_names;
          out.function_names = r.function_names;
        }
        obs_stats.add(r.observable_data, folded);
        fn_stats.add(r.function_data, folded);
        out.event_count += r.event_count;
        if (spec.keep_trajectories)
          out.trajectories.push_back(std::move(r));
      });

  out.observable_mean = std::move(obs_stats.mean);
  out.observable_sd = obs_stats.sd(n_reps);
  out.function_mean = std::move(fn_stats.mean);
  out.function_sd = fn_stats.sd(n_reps);
  return out;
}

// ---------------------------------------------------------------------------
// Parameter sweeps
// ---------------------------------------------------------------------------

ScanResult RuleMonkeySimulator::parameter_scan(const ScanSpec& spec, std::uint64_t seed) {
  validate_scan_spec(spec, impl_->session != nullptr, impl_->base_parameters, "parameter_scan");
  const std::vector<double> values = build_scan_values(spec);

  auto ep = impl_->run_scan_chain(spec.parameter, values, spec.per_point, spec.reset_conc, seed);

  ScanResult res;
  res.parameter = spec.parameter;
  res.param_values = values;
  res.observable_names = impl_->obs_names;
  res.function_names = impl_->func_names;
  res.observable_endpoints = std::move(ep.obs);
  res.function_endpoints = std::move(ep.fun);
  return res;
}

BifurcateResult RuleMonkeySimulator::bifurcate(const ScanSpec& spec, std::uint64_t seed) {
  validate_scan_spec(spec, impl_->session != nullptr, impl_->base_parameters, "bifurcate");
  const std::vector<double> ascending = build_scan_values(spec);
  const std::size_t n = ascending.size();

  // One continuous trajectory: the ascending forward sweep immediately
  // followed by the descending backward sweep.  The backward sweep's
  // first point repeats par_max, exactly as BNG's bifurcate re-runs the
  // endpoint without resetting concentrations.
  std::vector<double> sequence = ascending;
  sequence.reserve(2 * n);
  for (std::size_t i = n; i-- > 0;)
    sequence.push_back(ascending[i]);

  // Carry-over is intrinsic to a bifurcation sweep; spec.reset_conc is
  // ignored.
  auto ep =
      impl_->run_scan_chain(spec.parameter, sequence, spec.per_point, /*reset_conc=*/false, seed);

  BifurcateResult out;
  for (ScanResult* branch : {&out.forward, &out.backward}) {
    branch->parameter = spec.parameter;
    branch->param_values = ascending;
    branch->observable_names = impl_->obs_names;
    branch->function_names = impl_->func_names;
    branch->observable_endpoints.resize(n);
    branch->function_endpoints.resize(n);
  }
  for (std::size_t i = 0; i < n; ++i) {
    out.forward.observable_endpoints[i] = std::move(ep.obs[i]);
    out.forward.function_endpoints[i] = std::move(ep.fun[i]);
    // Backward run order is sequence[n .. 2n-1] = par_max .. par_min;
    // re-index to the same ascending axis as forward.
    out.backward.observable_endpoints[i] = std::move(ep.obs[(2 * n) - 1 - i]);
    out.backward.function_endpoints[i] = std::move(ep.fun[(2 * n) - 1 - i]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Session API
// ---------------------------------------------------------------------------

void RuleMonkeySimulator::initialize(std::uint64_t seed, double t_start) {
  impl_->apply_overrides();
  // Published only once initialized: an engine left behind by a throw here
  // would initialize itself lazily at the next simulate()'s t_start.
  impl_->session.reset();
  auto session =
      std::make_unique<Engine>(impl_->model, seed, impl_->molecule_limit, impl_->max_clock_step);
  session->initialize(t_start);
  impl_->session = std::move(session);
  impl_->match_once_bonds =
      impl_->model.match_once_slots.empty() ? BondGraph{} : model_bond_graph(impl_->model);
}

void RuleMonkeySimulator::step_to(double time, const CancelCallback& should_continue) {
  if (!impl_->session)
    throw std::runtime_error("No active session (call initialize first)");
  TimeSpec ts;
  ts.t_start = impl_->session->current_time();
  ts.t_end = time;
  ts.n_points = 0;
  // step_to advances without sampling output — just run the SSA
  (void)impl_->run_session(ts, should_continue);
}

Result RuleMonkeySimulator::simulate(double t_start, double t_end, int n_points,
                                     const CancelCallback& should_continue) {
  if (!impl_->session)
    throw std::runtime_error("No active session (call initialize first)");

  // The session has its own current_time (advanced by initialize, prior
  // simulate() / step_to(), or load_state).  The contract is that the
  // segment starts there; a caller passing a t_start that disagrees has
  // a bug — going backwards is meaningless, and a forward gap silently
  // discards the burn-in window.  Throw rather than produce a degenerate
  // trajectory.
  const double session_t = impl_->session->current_time();
  const double tol = 1e-9 * std::max(1.0, std::fabs(session_t));
  // Written so a NaN t_start fails it too; it used to pass and label the
  // first row NaN.
  if (!(std::fabs(t_start - session_t) <= tol)) {
    std::ostringstream msg;
    msg << "simulate(t_start=" << t_start << ", t_end=" << t_end
        << "): t_start disagrees with current session time " << session_t
        << "; pass t_start = sim.current_time() (or call initialize(seed, t_start)"
           " to restart there)";
    throw std::runtime_error(msg.str());
  }
  if (t_end < session_t)
    throw std::runtime_error("simulate: t_end (" + std::to_string(t_end) +
                             ") is earlier than current session time (" +
                             std::to_string(session_t) + ")");

  TimeSpec ts;
  ts.t_start = t_start;
  ts.t_end = t_end;
  ts.n_points = n_points;
  return impl_->run_session(ts, should_continue);
}

Result RuleMonkeySimulator::simulate(const TimeSpec& ts, const CancelCallback& should_continue) {
  if (!impl_->session)
    throw std::runtime_error("No active session (call initialize first)");

  // Like the (t_start, t_end, n_points) overload, the segment must start at
  // the current session time -- a disagreeing start is a caller bug (going
  // backwards is meaningless; a forward gap silently discards a burn-in
  // window).  With explicit ts.sample_times the segment start is the first
  // requested instant; otherwise it is ts.t_start.  The engine's run_ssa
  // honors ts.sample_times directly (records at exactly those sorted instants
  // in one pass), so no extra sampling logic is needed here.
  const double seg_start = ts.sample_times.empty() ? ts.t_start : ts.sample_times.front();
  const double session_t = impl_->session->current_time();
  const double tol = 1e-9 * std::max(1.0, std::fabs(session_t));
  if (!(std::fabs(seg_start - session_t) <= tol)) { // NaN fails too
    std::ostringstream msg;
    msg << "simulate(TimeSpec): segment start " << seg_start
        << " disagrees with current session time " << session_t
        << "; pass the current session time as t_start / sample_times[0]"
           " (or initialize(seed, t_start) to restart there)";
    throw std::runtime_error(msg.str());
  }
  const double seg_end = ts.sample_times.empty() ? ts.t_end : ts.sample_times.back();
  if (seg_end < session_t)
    throw std::runtime_error("simulate(TimeSpec): segment end (" + std::to_string(seg_end) +
                             ") is earlier than current session time (" +
                             std::to_string(session_t) + ")");
  // `ts.t_end` bounds the run whatever the samples are.  One before the
  // session's time ran nothing and labelled the session's state with the
  // later sample times; run() refuses the same TimeSpec.
  if (ts.t_end < session_t)
    throw std::runtime_error("simulate(TimeSpec): t_end (" + std::to_string(ts.t_end) +
                             ") is earlier than current session time (" +
                             std::to_string(session_t) + ")");

  return impl_->run_session(ts, should_continue);
}

void RuleMonkeySimulator::save_state(const std::string& path) const {
  if (!impl_->session)
    throw std::runtime_error("No active session (call initialize first)");
  impl_->session->save_state(path);
}

void RuleMonkeySimulator::load_state(const std::string& path) {
  impl_->apply_overrides();
  // Create engine with seed=0 (will be overwritten by loaded RNG state).
  // It becomes the session only once loaded: a refused rate (issue #147)
  // throws from load_state.
  impl_->session.reset();
  auto session =
      std::make_unique<Engine>(impl_->model, 0, impl_->molecule_limit, impl_->max_clock_step);
  session->load_state(path);
  BondGraph base;
  std::optional<BondGraph> grown;
  if (!impl_->model.match_once_slots.empty()) {
    base = model_bond_graph(impl_->model);
    std::vector<BondEdge> bonds;
    for (auto [type_a, comp_a, type_b, comp_b] : session->intermolecular_bonds()) {
      auto a = bond_site(impl_->model, type_a, comp_a);
      auto b = bond_site(impl_->model, type_b, comp_b);
      if (!a || !b)
        throw std::runtime_error("load_state('" + path +
                                 "'): the saved state bonds a component its molecule type "
                                 "does not declare");
      bonds.emplace_back(*a, *b);
    }
    grown = admit_match_once_bonds(impl_->model, base, bonds,
                                   "load_state('" + path + "'): the saved state");
  }
  impl_->session = std::move(session);
  impl_->match_once_bonds = grown ? std::move(*grown) : std::move(base);
}

bool RuleMonkeySimulator::has_session() const { return impl_->session != nullptr; }

double RuleMonkeySimulator::current_time() const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->current_time();
}

void RuleMonkeySimulator::destroy_session() { impl_->session.reset(); }

// ---------------------------------------------------------------------------
// Session queries
// ---------------------------------------------------------------------------

std::vector<double> RuleMonkeySimulator::get_observable_values() {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->get_observable_values();
}

std::vector<double> RuleMonkeySimulator::get_function_values() {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->get_function_values();
}

double
RuleMonkeySimulator::evaluate_expression(const std::string& expr,
                                         const std::unordered_map<std::string, double>& extra) {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->evaluate_expression(expr, extra);
}

double RuleMonkeySimulator::get_parameter(const std::string& name) const {
  auto it = impl_->model.parameters.find(name);
  if (it == impl_->model.parameters.end())
    throw std::runtime_error("Unknown parameter '" + name + "'");
  return it->second;
}

int RuleMonkeySimulator::get_molecule_count(const std::string& type_name) const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->get_molecule_count(type_name);
}

void RuleMonkeySimulator::add_molecules(const std::string& type_name, int count) {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  impl_->on_session([&](Engine& engine) { engine.add_molecules(type_name, count); });
}

std::vector<SpeciesRow> RuleMonkeySimulator::enumerate_species() const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->enumerate_species();
}

void RuleMonkeySimulator::write_species_file(const std::string& path) const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  impl_->session->write_species_file(path);
}

long RuleMonkeySimulator::species_count(const std::string& canonical_species) const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->species_count(canonical_species);
}

long RuleMonkeySimulator::total_complex_count() const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  return impl_->session->total_complex_count();
}

// ---------------------------------------------------------------------------
// Pattern-keyed species methods (issue #9 §1)
// ---------------------------------------------------------------------------
// Each parses the runtime pattern string against the loaded molecule
// types — parse_species_pattern throws on a malformed / under-specified
// / wildcard pattern — then delegates the resolved Pattern to the
// engine.  The model the parser resolves against is the simulator's own
// copy; the engine holds an index-identical snapshot, so the resolved
// Pattern's type indices line up on both sides.

int RuleMonkeySimulator::get_species_count(const std::string& pattern) const {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  const Pattern pat = parse_species_pattern(pattern, impl_->model);
  return static_cast<int>(impl_->session->get_species_count(pat));
}

void RuleMonkeySimulator::add_species(const std::string& pattern, int count) {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  const Pattern pat = parse_species_pattern(pattern, impl_->model);
  std::optional<BondGraph> grown;
  if (count > 0)
    grown = admit_match_once_bonds(impl_->model, impl_->match_once_bonds,
                                   pattern_bond_edges(impl_->model, pat),
                                   "add_species('" + pattern + "')");
  impl_->on_session([&](Engine& engine) { engine.add_species(pat, count); });
  if (grown)
    impl_->match_once_bonds = std::move(*grown);
}

void RuleMonkeySimulator::remove_species(const std::string& pattern, int count) {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  const Pattern pat = parse_species_pattern(pattern, impl_->model);
  impl_->on_session([&](Engine& engine) { engine.remove_species(pat, count); });
}

void RuleMonkeySimulator::set_species_count(const std::string& pattern, int count) {
  if (!impl_->session)
    throw std::runtime_error("No active session");
  const Pattern pat = parse_species_pattern(pattern, impl_->model);
  std::optional<BondGraph> grown;
  if (count > 0)
    grown = admit_match_once_bonds(impl_->model, impl_->match_once_bonds,
                                   pattern_bond_edges(impl_->model, pat),
                                   "set_species_count('" + pattern + "')");
  impl_->on_session([&](Engine& engine) { engine.set_species_count(pat, count); });
  if (grown)
    impl_->match_once_bonds = std::move(*grown);
}

} // namespace rulemonkey
