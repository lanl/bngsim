#include "expr_eval.hpp"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace rulemonkey::expr {

std::vector<std::string> collect_variables(const std::string& expr) {
  std::vector<std::string> out;
  const size_t n = expr.size();
  size_t i = 0;
  while (i < n) {
    auto const c = static_cast<unsigned char>(expr[i]);

    // Numeric literal: a run of digits / '.', plus an optional exponent
    // (`e`/`E` followed by an optional sign and at least one digit).
    // Consumed whole so the exponent marker is never mistaken for an
    // identifier — `1e-5` must NOT yield a spurious variable named `e`.
    if (std::isdigit(c) ||
        (c == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(expr[i + 1])))) {
      ++i;
      while (i < n && (std::isdigit(static_cast<unsigned char>(expr[i])) || expr[i] == '.'))
        ++i;
      if (i < n && (expr[i] == 'e' || expr[i] == 'E')) {
        size_t j = i + 1;
        if (j < n && (expr[j] == '+' || expr[j] == '-'))
          ++j;
        if (j < n && std::isdigit(static_cast<unsigned char>(expr[j]))) {
          i = j;
          while (i < n && std::isdigit(static_cast<unsigned char>(expr[i])))
            ++i;
        }
      }
      continue;
    }

    // Identifier: [A-Za-z_][A-Za-z0-9_]*
    if (std::isalpha(c) || c == '_') {
      size_t const start = i;
      ++i;
      while (i < n && (std::isalnum(static_cast<unsigned char>(expr[i])) || expr[i] == '_'))
        ++i;
      std::string ident = expr.substr(start, i - start);
      if (std::find(out.begin(), out.end(), ident) == out.end())
        out.push_back(std::move(ident));
      continue;
    }

    ++i; // operator / paren / whitespace — skip
  }
  return out;
}

TagScopedNames classify_by_tag_application(const std::string& expr,
                                           const std::vector<std::string>& tag_names) {
  TagScopedNames out;
  auto record = [](std::vector<std::string>& bucket, const std::string& name) {
    if (std::find(bucket.begin(), bucket.end(), name) == bucket.end())
      bucket.push_back(name);
  };

  const size_t n = expr.size();
  size_t i = 0;
  while (i < n) {
    auto const c = static_cast<unsigned char>(expr[i]);

    // Identifier: [A-Za-z_][A-Za-z0-9_]*.  Anything else is skipped a
    // character at a time, so unlike collect_variables this scan does not
    // consume numeric literals whole and `1e-5` contributes a spurious
    // bare `e`.  Harmless: callers only test membership of names they
    // already know, and no exponent fragment can be followed by `(tag)`,
    // so nothing spurious can reach the tag_applied bucket.
    if (std::isalpha(c) == 0 && c != '_') {
      ++i;
      continue;
    }
    size_t const start = i;
    ++i;
    while (i < n && (std::isalnum(static_cast<unsigned char>(expr[i])) || expr[i] == '_'))
      ++i;
    std::string const ident = expr.substr(start, i - start);

    // Applied form?  `Name (`, allowing whitespace before the paren.
    // Anything else is a bare occurrence.
    size_t j = i;
    while (j < n && std::isspace(static_cast<unsigned char>(expr[j])))
      ++j;
    if (j >= n || expr[j] != '(') {
      record(out.bare, ident);
      continue;
    }

    // Take the balanced argument list and test it against the tags.
    // Resuming the outer scan from just after the identifier, rather than
    // past the argument list, is deliberate: a nested `f(g(x))` must
    // still see `g` applied to `x`.
    size_t const open = j;
    int depth = 0;
    size_t close = std::string::npos;
    for (; j < n; ++j) {
      if (expr[j] == '(') {
        ++depth;
      } else if (expr[j] == ')') {
        if (--depth == 0) {
          close = j;
          break;
        }
      }
    }
    if (close == std::string::npos) {
      // Unbalanced — leave the diagnosis to the ExprTk compile.
      record(out.bare, ident);
      continue;
    }

    std::string arg = expr.substr(open + 1, close - open - 1);
    auto const first = arg.find_first_not_of(" \t\n\r");
    auto const last = arg.find_last_not_of(" \t\n\r");
    if (first != std::string::npos)
      arg = arg.substr(first, last - first + 1);
    else
      arg.clear();

    record(std::find(tag_names.begin(), tag_names.end(), arg) != tag_names.end() ? out.tag_applied
                                                                                 : out.bare,
           ident);
  }
  return out;
}

std::string strip_slot_call_args(const std::string& expr,
                                 const std::function<bool(const std::string&)>& is_slot) {
  std::string out;
  out.reserve(expr.size());
  size_t i = 0;
  const size_t n = expr.size();
  while (i < n) {
    const bool at_boundary =
        (i == 0) || (!std::isalnum(static_cast<unsigned char>(expr[i - 1])) && expr[i - 1] != '_');
    const bool ident_start = std::isalpha(static_cast<unsigned char>(expr[i])) || expr[i] == '_';
    if (at_boundary && ident_start) {
      size_t const start = i;
      ++i;
      while (i < n && (std::isalnum(static_cast<unsigned char>(expr[i])) || expr[i] == '_'))
        ++i;
      std::string const ident = expr.substr(start, i - start);
      out += ident;
      // `time()` is the clock however its empty argument list is spaced,
      // as BNG2 and the evaluator read it, beside a symbol named `time` too.
      bool clock_call = false;
      if (ident == "time" && i < n && expr[i] == '(') {
        size_t j = i + 1;
        while (j < n && std::isspace(static_cast<unsigned char>(expr[j])))
          ++j;
        clock_call = j < n && expr[j] == ')';
      }
      if (i < n && expr[i] == '(' && !clock_call && is_slot(ident)) {
        int depth = 0;
        for (; i < n; ++i) {
          if (expr[i] == '(') {
            ++depth;
          } else if (expr[i] == ')') {
            --depth;
            if (depth == 0) {
              ++i;
              break;
            }
          }
        }
      }
      continue;
    }
    out += expr[i];
    ++i;
  }
  return out;
}

bool reads_clock(const std::string& compiled, bool bare_t_is_clock, bool bare_time_is_clock) {
  auto const digit = [&compiled](size_t k) {
    return std::isdigit(static_cast<unsigned char>(compiled[k])) != 0;
  };
  const size_t n = compiled.size();
  size_t i = 0;
  // A name written directly after a numeric literal is ExprTk's implicit
  // product: `2t` is 2*t, and `1e0t` is 1e0*t, not a name `e0t`.  bngsim's
  // renaming of model symbols (remap_expression) skips a name glued to a
  // digit, as strip_slot_call_args does, so a `time` there is the built-in
  // clock even beside a symbol named `time`.  BNG2 never writes the form.
  bool after_literal = false;
  while (i < n) {
    auto const c = static_cast<unsigned char>(compiled[i]);

    // A numeric literal, as ExprTk scans one: digits, a fraction, an
    // exponent.  A signed exponent needs no case of its own: the scan
    // resumes at its digits, a literal again, so `1e-5t` reads as `5t`.
    if (digit(i) || (c == '.' && i + 1 < n && digit(i + 1))) {
      while (i < n && digit(i))
        ++i;
      if (i < n && compiled[i] == '.') {
        ++i;
        while (i < n && digit(i))
          ++i;
      }
      if (i + 1 < n && (compiled[i] == 'e' || compiled[i] == 'E') && digit(i + 1)) {
        i += 2;
        while (i < n && digit(i))
          ++i;
      }
      after_literal = true;
      continue;
    }
    // Anything else but a name, a character at a time.
    if (std::isalpha(c) == 0 && c != '_') {
      after_literal = false;
      ++i;
      continue;
    }
    size_t const start = i;
    ++i;
    while (i < n && (std::isalnum(static_cast<unsigned char>(compiled[i])) || compiled[i] == '_'))
      ++i;
    std::string_view const ident(compiled.data() + start, i - start);
    if (ident == "t" && bare_t_is_clock)
      return true;
    if (ident == "time") {
      if (bare_time_is_clock || after_literal)
        return true;
      size_t j = i;
      while (j < n && std::isspace(static_cast<unsigned char>(compiled[j])))
        ++j;
      if (j < n && compiled[j] == '(')
        return true;
    }
  }
  return false;
}

} // namespace rulemonkey::expr
