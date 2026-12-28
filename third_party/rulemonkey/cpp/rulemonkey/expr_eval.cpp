#include "expr_eval.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string_view>
#include <utility>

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

namespace {

bool is_space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }
bool is_digit(char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }
bool is_name_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_'; }
bool is_name_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

bool starts_number(const std::string& s, size_t i) {
  return is_digit(s[i]) || (s[i] == '.' && i + 1 < s.size() && is_digit(s[i + 1]));
}

// Past the numeric literal at `i`, read as collect_variables reads one.
size_t skip_number(const std::string& s, size_t i) {
  size_t const n = s.size();
  while (i < n && (is_digit(s[i]) || s[i] == '.'))
    ++i;
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    size_t j = i + 1;
    if (j < n && (s[j] == '+' || s[j] == '-'))
      ++j;
    if (j < n && is_digit(s[j])) {
      i = j;
      while (i < n && is_digit(s[i]))
        ++i;
    }
  }
  return i;
}

size_t skip_name(const std::string& s, size_t i) {
  while (i < s.size() && is_name_char(s[i]))
    ++i;
  return i;
}

// The `(` at or after `i` past white space, or npos when something else comes first.
size_t open_paren_at(const std::string& s, size_t i) {
  while (i < s.size() && is_space(s[i]))
    ++i;
  return i < s.size() && s[i] == '(' ? i : std::string::npos;
}

// The `)` that closes the `(` at `open`, or npos.
size_t matching_paren(const std::string& s, size_t open) {
  int depth = 0;
  for (size_t i = open; i < s.size(); ++i) {
    if (s[i] == '(') {
      ++depth;
    } else if (s[i] == ')' && --depth == 0) {
      return i;
    }
  }
  return std::string::npos;
}

std::string trimmed(const std::string& s) {
  auto const first = s.find_first_not_of(" \t\n\r");
  if (first == std::string::npos)
    return "";
  auto const last = s.find_last_not_of(" \t\n\r");
  return s.substr(first, last - first + 1);
}

// `s` trimmed, without the parentheses that enclose all of it.
std::string unwrapped(const std::string& s) {
  std::string t = trimmed(s);
  while (t.size() >= 2 && t.front() == '(' && matching_paren(t, 0) == t.size() - 1)
    t = trimmed(t.substr(1, t.size() - 2));
  return t;
}

// The arguments between the `(` at `open` and the `)` at `close`, split at
// the commas between them and trimmed.  None for `()`.
std::vector<std::string> call_args(const std::string& s, size_t open, size_t close) {
  std::vector<std::string> out;
  int depth = 0;
  size_t start = open + 1;
  for (size_t i = open + 1; i < close; ++i) {
    if (s[i] == '(') {
      ++depth;
    } else if (s[i] == ')') {
      --depth;
    } else if (s[i] == ',' && depth == 0) {
      out.push_back(trimmed(s.substr(start, i - start)));
      start = i + 1;
    }
  }
  std::string last = trimmed(s.substr(start, close - start));
  if (!out.empty() || !last.empty())
    out.push_back(std::move(last));
  return out;
}

} // namespace

std::vector<ProductFactor> split_product(const std::string& expr) {
  std::string const s = unwrapped(expr);
  // A copy for each return: the one-operand answer.
  auto const whole = [&s] { return std::vector<ProductFactor>{{s, false}}; };
  std::vector<ProductFactor> out;
  size_t const n = s.size();
  size_t start = 0;
  bool divides = false;
  bool has_operand = false;
  size_t i = 0;
  while (i < n) {
    char const c = s[i];
    bool const starts_operand = starts_number(s, i) || is_name_start(c) || c == '(';
    // An operand right after an operand is a word operator, `a and b`.
    if (starts_operand && has_operand)
      return whole();
    // White space, or a sign, part of the operand it starts.
    if (is_space(c) || ((c == '+' || c == '-') && !has_operand)) {
      ++i;
      continue;
    }
    if (starts_number(s, i)) {
      i = skip_number(s, i);
    } else if (is_name_start(c) || c == '(') {
      size_t const open = c == '(' ? i : open_paren_at(s, skip_name(s, i));
      i = c == '(' ? i : skip_name(s, i);
      if (open != std::string::npos) {
        size_t const close = matching_paren(s, open);
        if (close == std::string::npos)
          return whole();
        i = close + 1;
      }
    } else if ((c == '*' || c == '/') && has_operand) {
      if (c == '*' && i + 1 < n && s[i + 1] == '*')
        return whole(); // `**`, a power
      out.push_back({trimmed(s.substr(start, i - start)), divides});
      divides = c == '/';
      start = ++i;
      has_operand = false;
      continue;
    } else {
      return whole(); // any other operator, or a `)` that closes nothing
    }
    has_operand = true;
  }
  if (out.empty() || !has_operand)
    return whole();
  out.push_back({trimmed(s.substr(start)), divides});
  return out;
}

std::optional<Call> whole_call(const std::string& expr) {
  std::string const s = unwrapped(expr);
  if (s.empty() || !is_name_start(s[0]))
    return std::nullopt;
  size_t const name_end = skip_name(s, 0);
  size_t const open = open_paren_at(s, name_end);
  if (open == std::string::npos || matching_paren(s, open) != s.size() - 1)
    return std::nullopt;
  return Call{s.substr(0, name_end), call_args(s, open, s.size() - 1)};
}

std::optional<std::string> negated(const std::string& expr) {
  std::string const s = unwrapped(expr);
  if (s.empty() || s[0] != '-')
    return std::nullopt;
  std::string rest = trimmed(s.substr(1));
  if (rest.empty())
    return std::nullopt;
  size_t end = 0;
  if (starts_number(rest, 0)) {
    end = skip_number(rest, 0);
  } else if (is_name_start(rest[0])) {
    end = skip_name(rest, 0);
    if (size_t const open = open_paren_at(rest, end); open != std::string::npos) {
      size_t const close = matching_paren(rest, open);
      end = close == std::string::npos ? 0 : close + 1;
    }
  } else if (rest[0] == '(') {
    size_t const close = matching_paren(rest, 0);
    end = close == std::string::npos ? 0 : close + 1;
  }
  if (end == 0 || end != rest.size())
    return std::nullopt;
  return rest;
}

std::vector<Call> calls_in(const std::string& expr) {
  std::vector<Call> out;
  size_t i = 0;
  while (i < expr.size()) {
    if (starts_number(expr, i)) {
      i = skip_number(expr, i);
      continue;
    }
    if (!is_name_start(expr[i])) {
      ++i;
      continue;
    }
    size_t const name_end = skip_name(expr, i);
    size_t const open = open_paren_at(expr, name_end);
    if (open != std::string::npos) {
      size_t const close = matching_paren(expr, open);
      if (close != std::string::npos)
        out.push_back({expr.substr(i, name_end - i), call_args(expr, open, close)});
    }
    i = name_end; // calls inside the arguments are found on the way through
  }
  return out;
}

std::string rename_call_args(const std::string& expr,
                             const std::function<bool(const std::string&)>& renames_args,
                             const std::unordered_map<std::string, std::string>& rename) {
  std::string out;
  out.reserve(expr.size());
  size_t i = 0;
  while (i < expr.size()) {
    if (starts_number(expr, i)) {
      size_t const end = skip_number(expr, i);
      out.append(expr, i, end - i);
      i = end;
      continue;
    }
    if (!is_name_start(expr[i])) {
      out += expr[i++];
      continue;
    }
    size_t const name_end = skip_name(expr, i);
    std::string const name = expr.substr(i, name_end - i);
    out += name;
    i = name_end;
    size_t const open = open_paren_at(expr, name_end);
    if (open == std::string::npos || !renames_args(name))
      continue;
    size_t const close = matching_paren(expr, open);
    if (close == std::string::npos)
      continue;
    out += '(';
    auto const args = call_args(expr, open, close);
    for (size_t k = 0; k < args.size(); ++k) {
      if (k > 0)
        out += ',';
      auto const it = rename.find(args[k]);
      out += it != rename.end() ? it->second : args[k];
    }
    out += ')';
    i = close + 1;
  }
  return out;
}

namespace {

// Reads a text by the grammar of BNG2's expressions and writes it back with
// the operators respelled (see respell_bng2_operators).  Everything else,
// white space included, is copied.
class Bng2Respeller {
public:
  explicit Bng2Respeller(std::string text) : s_(std::move(text)) {}

  // Throws std::runtime_error where the text leaves the grammar.
  std::string run() {
    std::string out = sequence();
    if (i_ != s_.size())
      fail();
    return out;
  }

  // Whether anything had to be respelled.
  bool respelled() const { return respelled_; }
  // Whether what run() threw on is a number such as `1D3`.
  bool stopped_at_number() const { return stopped_at_number_; }

private:
  [[noreturn]] void fail() const {
    if (i_ >= s_.size())
      throw std::runtime_error("the expression ends too soon");
    throw std::runtime_error("unexpected '" + s_.substr(i_, 1) + "' at character " +
                             std::to_string(i_ + 1));
  }

  std::string spaces() {
    size_t const start = i_;
    while (i_ < s_.size() && is_space(s_[i_]))
      ++i_;
    return s_.substr(start, i_ - start);
  }

  // The binary operator at the cursor, or "" when none is there.  BNG2 writes
  // `&&` and `||` into XML as `and` and `or`.
  std::string binary_operator() const {
    for (std::string_view const op :
         {"**", "~=", "!=", "==", ">=", "<=", "&&", "||", "^", "*", "/", "+", "-", "<", ">"})
      if (s_.compare(i_, op.size(), op) == 0)
        return std::string(op);
    for (std::string_view const word : {"and", "or"})
      if (skip_name(s_, i_) - i_ == word.size() && s_.compare(i_, word.size(), word) == 0)
        return std::string(word);
    return "";
  }

  // Operands and the operators between them, up to the end of the text or to
  // a `)` or `,` of the caller's.
  std::string sequence() {
    std::string out;
    for (;;) {
      out += spaces();
      out += power_chain();
      out += spaces();
      std::string const op = binary_operator();
      if (op.empty())
        return out;
      i_ += op.size();
      out += op == "~=" ? "!=" : op;
      respelled_ = respelled_ || op == "~=";
    }
  }

  // An operand and the powers it is raised to.
  std::string power_chain() {
    bool const signed_base = s_[i_] == '-' || s_[i_] == '+';
    // Only `**` and a negative number as the base mark a chain as BNG2's.
    bool bng2_chain = s_[i_] == '-' && i_ + 1 < s_.size() && starts_number(s_, i_ + 1);
    std::vector<std::string> operands{operand()};
    for (;;) {
      size_t const end = i_;
      spaces();
      std::string const op = binary_operator();
      if (op != "^" && op != "**") {
        i_ = end;
        break;
      }
      i_ += op.size();
      spaces();
      bng2_chain = bng2_chain || op == "**";
      operands.push_back(operand());
    }
    std::string out = operands.front();
    if (operands.size() == 1)
      return out;
    respelled_ = respelled_ || bng2_chain;
    if (bng2_chain && signed_base)
      out = "(" + out + ")";
    for (size_t k = 1; k < operands.size(); ++k) {
      if (bng2_chain && k > 1) {
        out.insert(0, 1, '(');
        out += ')';
      }
      out += '^';
      out += operands[k];
    }
    return out;
  }

  // A number, a name, a call or an expression in parentheses, with any unary
  // operator before it.
  std::string operand() {
    char const c = s_[i_]; // '\0' at the end of the text
    if (c == '-' || c == '+') {
      ++i_;
      std::string const gap = spaces();
      return c + gap + operand();
    }
    if (c == '!' || c == '~') {
      ++i_;
      spaces();
      respelled_ = true;
      // `if` tests for exactly 0, as BNG2's `!` does.
      return "if(" + operand() + ",0,1)";
    }
    size_t const start = i_;
    if (starts_number(s_, i_)) {
      i_ = skip_number(s_, i_);
      refuse_exponent_marker(start);
      return s_.substr(start, i_ - start);
    }
    if (is_name_start(c)) {
      i_ = skip_name(s_, i_);
      size_t const open = open_paren_at(s_, i_);
      if (open == std::string::npos)
        return s_.substr(start, i_ - start);
      i_ = open;
      std::string const callee = s_.substr(start, open - start);
      return callee + in_parentheses(/*is_call=*/true);
    }
    if (c == '(')
      return in_parentheses(/*is_call=*/false);
    fail();
  }

  // BNG2 takes D, F and G for the exponent marker too, and ExprTk does not.
  void refuse_exponent_marker(size_t start) {
    if (i_ >= s_.size() || std::string_view("dDfFgG").find(s_[i_]) == std::string_view::npos)
      return;
    size_t const digits = i_ + 1 < s_.size() && (s_[i_ + 1] == '+' || s_[i_ + 1] == '-') ? 2 : 1;
    if (i_ + digits >= s_.size() || !is_digit(s_[i_ + digits]))
      return;
    stopped_at_number_ = true;
    throw std::runtime_error("the exponent of the number '" +
                             s_.substr(start, skip_name(s_, i_ + digits) - start) +
                             "' is not marked by e or E");
  }

  // `(` to the `)` that closes it: one sequence, or a call's, any number.
  std::string in_parentheses(bool is_call) {
    ++i_;
    std::string out = "(";
    size_t const start = i_;
    std::string const gap = spaces();
    if (is_call && s_[i_] == ')') {
      ++i_;
      return out + gap + ")";
    }
    i_ = start;
    for (;;) {
      out += sequence();
      char const end = s_[i_];
      if (end != ')' && (end != ',' || !is_call))
        fail();
      ++i_;
      out += end;
      if (end == ')')
        return out;
    }
  }

  std::string s_;
  size_t i_ = 0;
  bool respelled_ = false;
  bool stopped_at_number_ = false;
};

// Whether `expr` holds an operator ExprTk has no reading of, or a wrong one.
bool has_bng2_operator(const std::string& expr) {
  for (size_t i = 0; i < expr.size(); ++i) {
    char const next = i + 1 < expr.size() ? expr[i + 1] : '\0';
    if (expr[i] == '~' || (expr[i] == '!' && next != '=') || (expr[i] == '*' && next == '*'))
      return true;
  }
  return false;
}

// Whether `expr` holds a `-`, a number right after it and a `^`: `-2^k`, or
// the `k-2^n` that respell_bng2_operators tells from it.
bool may_raise_negative_number(const std::string& expr) {
  for (size_t i = expr.find('-'); i != std::string::npos; i = expr.find('-', i + 1)) {
    if (i + 1 == expr.size() || !starts_number(expr, i + 1))
      continue;
    size_t end = skip_number(expr, i + 1);
    while (end < expr.size() && is_space(expr[end]))
      ++end;
    if (end < expr.size() && expr[end] == '^')
      return true;
  }
  return false;
}

} // namespace

std::string respell_bng2_operators(const std::string& expr) {
  Bng2Respeller respeller(expr);
  try {
    std::string const out = respeller.run();
    return respeller.respelled() ? out : expr;
  } catch (const std::runtime_error&) {
    // Not BNG2's grammar.  With nothing of BNG2's in it to misread, the text
    // is ExprTk's to take or refuse, as a hand-written `2k` or `a%b` is.
    if (respeller.stopped_at_number() || has_bng2_operator(expr))
      throw;
    return expr;
  }
}

std::string respell_negative_bases(const std::string& expr) {
  if (!may_raise_negative_number(expr) || has_bng2_operator(expr))
    return expr;
  return respell_bng2_operators(expr);
}

} // namespace rulemonkey::expr
